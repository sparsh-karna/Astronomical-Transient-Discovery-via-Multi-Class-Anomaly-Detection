#!/usr/bin/env python3
"""
Inference microservice for GRU + calibrated MCIF + uncertainty fusion.

Endpoint:
  POST /score
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


PASSBAND_WAVELENGTH = {
    0: 3671 / 10000,
    1: 4827 / 10000,
    2: 6223 / 10000,
    3: 7546 / 10000,
    4: 8691 / 10000,
    5: 9710 / 10000,
}


class GRUClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        ctx_size: int = 103,
        latent_dim: int = 100,
        num_classes: int = 7,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.latent = nn.Sequential(
            nn.Linear(hidden_size + ctx_size, latent_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, h_n = self.gru(x)
        h_last = h_n[-1]
        z = self.latent(torch.cat([h_last, ctx], dim=-1))
        logits = self.classifier(z)
        return logits, z


class Observation(BaseModel):
    mjd: float
    passband: int
    flux: float
    flux_err: float
    detected: int | None = 1


class ScoreRequest(BaseModel):
    object_id: int
    observations: list[Observation] = Field(min_length=1)


@dataclass
class ServiceState:
    model: GRUClassifier
    device: torch.device
    feat_df: pd.DataFrame
    feat_cols: list[str]
    forests: dict[int, IsolationForest]
    calibration_tables: dict[int, np.ndarray]
    mcif_ref_scores: np.ndarray
    unc_ref_scores: np.ndarray
    label_encoder: LabelEncoder
    alpha: float
    nt: int


class InferenceEngine:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.state = self._load_state()

    def _preprocess_lc(self, obs_df: pd.DataFrame) -> np.ndarray:
        df = obs_df.sort_values("mjd").reset_index(drop=True)

        t = df["mjd"].values.astype(np.float32)
        t_range = t.max() - t.min()
        scaled_time = (t - t.min()) / t_range if t_range > 0 else np.zeros_like(t)

        flux = df["flux"].values.astype(np.float32)
        flux_std = flux.std()
        scaled_flux = flux / flux_std if flux_std > 0 else flux

        flux_err = df["flux_err"].values.astype(np.float32)
        scaled_flux_err = flux_err / flux_std if flux_std > 0 else flux_err

        wavelength = np.array(
            [PASSBAND_WAVELENGTH[int(p)] for p in df["passband"].values],
            dtype=np.float32,
        )

        lc = np.column_stack([scaled_flux, scaled_flux_err, scaled_time, wavelength])

        if lc.shape[0] >= self.state.nt:
            return lc[: self.state.nt]

        pad = np.zeros((self.state.nt - lc.shape[0], lc.shape[1]), dtype=np.float32)
        return np.vstack([lc, pad])

    def _get_context(self, object_id: int) -> np.ndarray:
        if object_id not in self.state.feat_df.index:
            raise KeyError(f"object_id {object_id} not found in feature table")

        ctx = self.state.feat_df.loc[object_id, self.state.feat_cols]
        return ctx.values.astype(np.float32)

    def _stack_raw_scores(self, Z: np.ndarray) -> np.ndarray:
        return np.column_stack([
            -self.state.forests[c].score_samples(Z)
            for c in sorted(self.state.forests)
        ])

    @staticmethod
    def _ecdf_percentile(scores: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
        ranks = np.searchsorted(ref_sorted, scores, side="right")
        return ranks / len(ref_sorted)

    @staticmethod
    def _robust_unit_scale(values: np.ndarray, ref: np.ndarray, q_low: float = 5.0, q_high: float = 95.0) -> np.ndarray:
        lo, hi = np.percentile(ref, [q_low, q_high])
        if hi <= lo:
            return np.zeros_like(values, dtype=np.float32)
        return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    def score(self, object_id: int, observations: list[dict]) -> dict:
        obs_df = pd.DataFrame(observations)
        needed = {"mjd", "passband", "flux", "flux_err"}
        if not needed.issubset(obs_df.columns):
            raise ValueError(f"missing observation keys: {sorted(needed - set(obs_df.columns))}")

        lc = self._preprocess_lc(obs_df)
        ctx = self._get_context(object_id)

        x_t = torch.tensor(lc[None, ...], dtype=torch.float32, device=self.state.device)
        ctx_t = torch.tensor(ctx[None, ...], dtype=torch.float32, device=self.state.device)

        with torch.no_grad():
            logits, z = self.state.model(x_t, ctx_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            uncertainty = float(1.0 - probs.max())
            latent = z.cpu().numpy()

        all_raw = self._stack_raw_scores(latent)
        all_cal = np.column_stack([
            self._ecdf_percentile(all_raw[:, i], self.state.calibration_tables[c])
            for i, c in enumerate(sorted(self.state.forests))
        ])
        mcif_cal = float(all_cal.min(axis=1)[0])

        mcif_scaled = float(self._robust_unit_scale(np.array([mcif_cal]), self.state.mcif_ref_scores)[0])
        unc_scaled = float(self._robust_unit_scale(np.array([uncertainty]), self.state.unc_ref_scores)[0])

        fused = self.state.alpha * mcif_scaled + (1.0 - self.state.alpha) * unc_scaled

        pred_enc = int(np.argmax(probs))
        pred_raw = int(self.state.label_encoder.classes_[pred_enc])

        return {
            "object_id": int(object_id),
            "predicted_class_id": pred_raw,
            "predicted_class_prob": float(probs[pred_enc]),
            "uncertainty": uncertainty,
            "mcif_calibrated": mcif_cal,
            "fused_anomaly_score": float(fused),
            "n_observations": int(len(observations)),
        }

    def _load_state(self) -> ServiceState:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        X_common = np.load(self.args.x_common)
        ctx_common = np.load(self.args.ctx_common)
        y_common = np.load(self.args.y_common)

        feat_df = pd.read_csv(self.args.features_csv).set_index("object_id")
        feat_cols = [c for c in feat_df.columns if c != "target"]

        le = LabelEncoder()
        y_enc = le.fit_transform(y_common)

        model = GRUClassifier(
            input_size=4,
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            ctx_size=len(feat_cols),
            latent_dim=100,
            num_classes=len(le.classes_),
        ).to(device)

        model.load_state_dict(torch.load(self.args.model_path, map_location=device))
        model.eval()

        def get_latent_unc(X_arr: np.ndarray, ctx_arr: np.ndarray, bs: int = 256) -> tuple[np.ndarray, np.ndarray]:
            z_parts = []
            u_parts = []
            with torch.no_grad():
                for i in range(0, len(X_arr), bs):
                    xb = torch.tensor(X_arr[i : i + bs], dtype=torch.float32, device=device)
                    cb = torch.tensor(ctx_arr[i : i + bs], dtype=torch.float32, device=device)
                    logits, z = model(xb, cb)
                    probs = torch.softmax(logits, dim=1)
                    unc = 1.0 - probs.max(dim=1).values
                    z_parts.append(z.cpu().numpy())
                    u_parts.append(unc.cpu().numpy())
            return np.vstack(z_parts), np.concatenate(u_parts)

        Z_common, unc_common = get_latent_unc(X_common, ctx_common)

        all_idx = np.arange(len(X_common))
        _, val_idx = train_test_split(all_idx, test_size=0.2, random_state=42, stratify=y_enc)
        val_idx = np.array(val_idx)

        forests: dict[int, IsolationForest] = {}
        for enc_cls in np.unique(y_enc):
            mask = y_enc == enc_cls
            iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
            iso.fit(Z_common[mask])
            forests[int(enc_cls)] = iso

        Z_cal_ref = Z_common[val_idx]
        unc_ref = unc_common[val_idx]

        calibration_tables: dict[int, np.ndarray] = {}
        for c in sorted(forests):
            ref_scores = -forests[c].score_samples(Z_cal_ref)
            calibration_tables[c] = np.sort(ref_scores.astype(np.float32))

        all_raw_ref = np.column_stack([
            -forests[c].score_samples(Z_cal_ref)
            for c in sorted(forests)
        ])
        all_cal_ref = np.column_stack([
            self._ecdf_percentile(all_raw_ref[:, i], calibration_tables[c])
            for i, c in enumerate(sorted(forests))
        ])
        mcif_ref = all_cal_ref.min(axis=1)

        print("Inference engine ready:")
        print(f"  device={device}")
        print(f"  common_samples={len(X_common):,}")
        print(f"  calibration_samples={len(Z_cal_ref):,}")
        print(f"  n_forests={len(forests)}")
        print(f"  alpha={self.args.alpha:.2f}")

        return ServiceState(
            model=model,
            device=device,
            feat_df=feat_df,
            feat_cols=feat_cols,
            forests=forests,
            calibration_tables=calibration_tables,
            mcif_ref_scores=mcif_ref,
            unc_ref_scores=unc_ref,
            label_encoder=le,
            alpha=self.args.alpha,
            nt=self.args.nt,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GRU + MCIF scoring microservice")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--alpha", type=float, default=0.80, help="Fusion weight for calibrated MCIF")
    parser.add_argument("--nt", type=int, default=256, help="Sequence length for GRU input")

    parser.add_argument("--features-csv", default="features_engineered_imputed.csv")
    parser.add_argument("--model-path", default="gru_classifier_common.pth")
    parser.add_argument("--x-common", default="X_common.npy")
    parser.add_argument("--ctx-common", default="ctx_common.npy")
    parser.add_argument("--y-common", default="y_common.npy")
    return parser


def create_app(engine: InferenceEngine) -> FastAPI:
    app = FastAPI(title="PLAsTiCC Inference Service", version="1.0.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/score")
    def score(req: ScoreRequest) -> dict:
        try:
            return engine.score(req.object_id, [o.model_dump() for o in req.observations])
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"scoring failed: {exc}") from exc

    return app


def main() -> None:
    import uvicorn

    args = build_parser().parse_args()
    engine = InferenceEngine(args)
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
