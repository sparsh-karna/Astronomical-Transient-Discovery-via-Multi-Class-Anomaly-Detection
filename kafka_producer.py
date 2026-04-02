#!/usr/bin/env python3
"""
Kafka producer that simulates an alert stream from PLAsTiCC light curves.

Each Kafka message contains one full object's light curve as JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import pandas as pd
from kafka import KafkaProducer


ALERT_TOPIC_DEFAULT = "ztf-alerts"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stream PLAsTiCC objects into Kafka")
    parser.add_argument("--bootstrap-servers", default="localhost:9092", help="Kafka bootstrap servers")
    parser.add_argument("--topic", default=ALERT_TOPIC_DEFAULT, help="Kafka topic for raw alerts")
    parser.add_argument("--training-csv", default="training_set.csv", help="Path to PLAsTiCC training_set.csv")
    parser.add_argument("--metadata-csv", default="training_set_metadata.csv", help="Path to PLAsTiCC metadata CSV")
    parser.add_argument("--objects-per-second", type=float, default=10.0, help="Streaming rate in objects/sec")
    parser.add_argument("--max-objects", type=int, default=0, help="Optional cap on number of streamed objects (0 = all)")
    return parser


def to_alert_payload(object_id: int, obj_df: pd.DataFrame, target: int | None) -> dict:
    observations = [
        {
            "mjd": float(row.mjd),
            "passband": int(row.passband),
            "flux": float(row.flux),
            "flux_err": float(row.flux_err),
            "detected": int(row.detected),
        }
        for row in obj_df.itertuples(index=False)
    ]

    return {
        "object_id": int(object_id),
        "target": int(target) if target is not None else None,
        "ingest_ts": datetime.now(timezone.utc).isoformat(),
        "n_obs": int(len(observations)),
        "observations": observations,
    }


def main() -> None:
    args = build_parser().parse_args()

    if args.objects_per_second <= 0:
        raise ValueError("--objects-per-second must be > 0")

    training = pd.read_csv(args.training_csv)
    metadata = pd.read_csv(args.metadata_csv).set_index("object_id")

    required_cols = {"object_id", "mjd", "passband", "flux", "flux_err", "detected"}
    missing_cols = required_cols - set(training.columns)
    if missing_cols:
        raise ValueError(f"training csv missing columns: {sorted(missing_cols)}")

    training = training.sort_values(["object_id", "mjd"])
    grouped = training.groupby("object_id", sort=True)

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: str(k).encode("utf-8"),
        linger_ms=20,
    )

    interval_s = 1.0 / args.objects_per_second
    total = grouped.ngroups
    max_objects = args.max_objects if args.max_objects > 0 else total

    print(f"Streaming up to {max_objects:,}/{total:,} objects to topic '{args.topic}' at {args.objects_per_second:.2f} obj/s")

    sent = 0
    start = time.time()

    try:
        for object_id, obj_df in grouped:
            if sent >= max_objects:
                break

            target = None
            if object_id in metadata.index and "target" in metadata.columns:
                target = int(metadata.loc[object_id, "target"])

            payload = to_alert_payload(object_id, obj_df, target)
            producer.send(args.topic, key=object_id, value=payload)

            sent += 1
            if sent % 100 == 0:
                elapsed = max(time.time() - start, 1e-6)
                rate = sent / elapsed
                print(f"Sent {sent:,} alerts | avg_rate={rate:.2f} obj/s")

            time.sleep(interval_s)

        producer.flush()
    finally:
        producer.close()

    elapsed = max(time.time() - start, 1e-6)
    print(f"Done. Sent {sent:,} alerts in {elapsed:.2f}s ({sent / elapsed:.2f} obj/s)")


if __name__ == "__main__":
    main()
