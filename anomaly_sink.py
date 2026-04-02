#!/usr/bin/env python3
"""
Consume anomaly scores and maintain a live top-K leaderboard.
"""

from __future__ import annotations

import argparse
import json
from heapq import heappush, heappushpop

from kafka import KafkaConsumer


SCORED_TOPIC_DEFAULT = "anomaly-scores"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Consume anomaly scores and print leaderboard")
    parser.add_argument("--bootstrap-servers", default="localhost:9092", help="Kafka bootstrap servers")
    parser.add_argument("--topic", default=SCORED_TOPIC_DEFAULT)
    parser.add_argument("--group-id", default="anomaly-sink")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--print-every", type=int, default=50, help="Refresh leaderboard after this many messages")
    return parser


def print_leaderboard(heap: list[tuple[float, int, dict]], top_k: int, seen: int) -> None:
    ranked = sorted(heap, key=lambda t: t[0], reverse=True)
    print("\n" + "=" * 88)
    print(f"LIVE TOP-{top_k} ANOMALY CANDIDATES  |  seen={seen:,}")
    print("=" * 88)
    print(f"{'rank':>4}  {'object_id':>10}  {'fused':>8}  {'mcif':>8}  {'unc':>8}  {'pred_cls':>8}  {'p_max':>8}")

    for i, (_, object_id, row) in enumerate(ranked, start=1):
        print(
            f"{i:>4}  "
            f"{object_id:>10}  "
            f"{row.get('fused_anomaly_score', 0.0):>8.4f}  "
            f"{row.get('mcif_calibrated', 0.0):>8.4f}  "
            f"{row.get('uncertainty', 0.0):>8.4f}  "
            f"{row.get('predicted_class_id', -1):>8}  "
            f"{row.get('predicted_class_prob', 0.0):>8.4f}"
        )


def main() -> None:
    args = build_parser().parse_args()

    consumer = KafkaConsumer(
        args.topic,
        bootstrap_servers=args.bootstrap_servers,
        group_id=args.group_id,
        auto_offset_reset="latest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda k: k.decode("utf-8") if k else None,
        enable_auto_commit=True,
    )

    heap: list[tuple[float, int, dict]] = []
    seen = 0

    print(f"Listening on topic '{args.topic}' ...")

    try:
        for msg in consumer:
            row = msg.value
            seen += 1

            object_id = int(row["object_id"])
            fused = float(row.get("fused_anomaly_score", 0.0))
            item = (fused, object_id, row)

            if len(heap) < args.top_k:
                heappush(heap, item)
            else:
                heappushpop(heap, item)

            if seen % args.print_every == 0:
                print_leaderboard(heap, args.top_k, seen)
    except KeyboardInterrupt:
        print("\nStopping sink ...")
    finally:
        consumer.close()
        if heap:
            print_leaderboard(heap, args.top_k, seen)


if __name__ == "__main__":
    main()
