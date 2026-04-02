#!/usr/bin/env python3
"""
Spark Structured Streaming consumer:
- reads raw alerts from Kafka
- calls inference microservice per object
- writes scored output to Kafka topic "anomaly-scores"
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
import requests
from pyspark.sql import SparkSession


RAW_TOPIC_DEFAULT = "ztf-alerts"
SCORED_TOPIC_DEFAULT = "anomaly-scores"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Spark streaming consumer for anomaly scoring")
    parser.add_argument("--bootstrap-servers", default="localhost:9092", help="Kafka bootstrap servers")
    parser.add_argument("--input-topic", default=RAW_TOPIC_DEFAULT)
    parser.add_argument("--output-topic", default=SCORED_TOPIC_DEFAULT)
    parser.add_argument("--checkpoint", default="/tmp/spark-checkpoints/plasticc-scoring")
    parser.add_argument("--inference-url", default="http://localhost:8000/score")
    parser.add_argument("--request-timeout", type=float, default=20.0)
    parser.add_argument("--max-per-batch", type=int, default=2000, help="Safety cap on objects processed per micro-batch")
    parser.add_argument(
        "--spark-kafka-package",
        default="org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1",
        help="Spark Kafka connector package",
    )
    return parser


def score_payload(payload: dict, inference_url: str, timeout_s: float) -> dict:
    # Strip to only what the inference service expects
    clean = {
        "object_id": payload["object_id"],
        "observations": payload["observations"],
    }
    resp = requests.post(inference_url, json=clean, timeout=timeout_s)
    resp.raise_for_status()
    score = resp.json()
    # Carry ground-truth label through for evaluation
    score["true_class"] = payload.get("target")
    return {
        "object_id":           int(score["object_id"]),
        "fused_anomaly_score": float(score["fused_anomaly_score"]),
        "mcif_calibrated":     float(score["mcif_calibrated"]),
        "uncertainty":         float(score["uncertainty"]),
        "predicted_class_id":  int(score["predicted_class_id"]),
        "predicted_class_prob":float(score["predicted_class_prob"]),
        "n_observations":      int(score["n_observations"]),
        "true_class":          score.get("true_class"),
    }


def main() -> None:
    args = build_parser().parse_args()

    spark = (
        SparkSession.builder.appName("plasticc-anomaly-scoring")
        .master("local[*]")
        .config("spark.jars.packages", args.spark_kafka_package)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap_servers)
        .option("subscribe", args.input_topic)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .option("kafka.metadata.max.age.ms", "1000")   # add this
        .load()
        .selectExpr("CAST(value AS STRING) AS value_json")
    )

    def process_batch(batch_df, batch_id: int) -> None:
        if batch_df.rdd.isEmpty():
            return

        rows = batch_df.limit(args.max_per_batch).toPandas()["value_json"].tolist()

        scored_rows = []
        failures = 0

        for raw_json in rows:
            try:
                payload = json.loads(raw_json)
                score = score_payload(payload, args.inference_url, args.request_timeout)
                scored_rows.append(score)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[batch={batch_id}] scoring failed: {exc}")

        if not scored_rows:
            print(f"[batch={batch_id}] no successful rows, failures={failures}")
            return

        scored_pdf = pd.DataFrame(scored_rows)
        out_pdf = pd.DataFrame(
            {
                "key": scored_pdf["object_id"].astype(str),
                "value": scored_pdf.apply(lambda r: json.dumps(r.to_dict()), axis=1),
            }
        )

        out_df = spark.createDataFrame(out_pdf)
        (
            out_df.selectExpr("CAST(key AS STRING)", "CAST(value AS STRING)")
            .write.format("kafka")
            .option("kafka.bootstrap.servers", args.bootstrap_servers)
            .option("topic", args.output_topic)
            .save()
        )

        print(
            f"[batch={batch_id}] in={len(rows)} ok={len(scored_rows)} failed={failures} "
            f"max_score={max(s['fused_anomaly_score'] for s in scored_rows):.4f}"
        )

    query = (
        raw_stream.writeStream.foreachBatch(process_batch)
        .outputMode("update")
        .option("checkpointLocation", args.checkpoint)
        .start()
    )

    print("Spark consumer started")
    print(f"  input_topic={args.input_topic}")
    print(f"  output_topic={args.output_topic}")
    print(f"  inference_url={args.inference_url}")

    query.awaitTermination()


if __name__ == "__main__":
    main()
