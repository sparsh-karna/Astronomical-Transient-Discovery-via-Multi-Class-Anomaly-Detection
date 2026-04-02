# PLAsTiCC Streaming Demo (Kafka + Spark + GRU/MCIF)

This adds a local streaming architecture on top of the anomaly detection pipeline:

PLAsTiCC CSV -> Kafka producer (`ztf-alerts`) -> Spark consumer -> Inference service (GRU + MCIF) -> Kafka (`anomaly-scores`) -> Sink leaderboard

## Files

- `kafka_producer.py`: streams one object per message to `ztf-alerts`
- `spark_consumer.py`: Spark Structured Streaming consumer; calls inference microservice and writes to `anomaly-scores`
- `inference_service.py`: FastAPI service hosting GRU + calibrated MCIF + fused score
- `anomaly_sink.py`: reads `anomaly-scores` and prints live top-K anomalies
- `docker-compose.yml`: local Kafka + Zookeeper
- `requirements-streaming.txt`: Python dependencies for the streaming components

## 1. Start Kafka locally

```bash
docker compose up -d
```

## 2. Install dependencies

```bash
pip install -r requirements-streaming.txt
```

## 3. Start inference microservice

```bash
python inference_service.py --alpha 0.80
```

Health check:

```bash
curl http://localhost:8000/health
```

## 4. Start Spark consumer

```bash
python spark_consumer.py \
  --bootstrap-servers localhost:9092 \
  --input-topic ztf-alerts \
  --output-topic anomaly-scores \
  --inference-url http://localhost:8000/score
```

## 5. Start score sink

```bash
python anomaly_sink.py --bootstrap-servers localhost:9092 --topic anomaly-scores --top-k 20
```

## 6. Start producer

```bash
python kafka_producer.py \
  --bootstrap-servers localhost:9092 \
  --topic ztf-alerts \
  --objects-per-second 10
```

Optional: for a short demo run use `--max-objects 1000`.

## Notes

- The inference service loads your existing artifacts (`gru_classifier_common.pth`, `X_common.npy`, `ctx_common.npy`, `y_common.npy`, `features_engineered_imputed.csv`).
- Spark here uses `foreachBatch` and microservice calls for reliability in course demos (instead of direct PyTorch UDF in executors).
- Kafka topics auto-create by default in the provided compose setup.
