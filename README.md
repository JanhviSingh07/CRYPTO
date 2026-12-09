# Early Detection of Cryptocurrency Pump-and-Dump Schemes: A Hybrid Unsupervised-Supervised Approach with Real-Time Monitoring

This project detects suspicious activity using closed, one-minute Binance Spot candles. The FastAPI and React dashboard supports historical XGBoost replay, TreeSHAP explanations for recorded alerts, and experimental live BTC/USDT scoring.

On the chronological test, reference XGBoost detected 28 of 61 documented events at least one minute before the observed peak (45.9% event recall). Among the 35 events with a scoreable candle at that lead time, it detected 28 (80.0%). Live BTC/USDT performance remains unvalidated. In one local run of 10 closed candles, median close-to-backend-score time was 1.96 seconds.

## Run the dashboard

Use Python 3.12 and Node.js 24. With the project virtual environment active, run these commands from the repository root:

```bash
python -m pip install -r backend/requirements-dashboard.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.replay_api:app
```

In Windows PowerShell, use `npm.cmd` for both npm commands if script execution is restricted. Open the [local dashboard](http://127.0.0.1:8000/).

### Dashboard inputs

Use the processed files and frozen reference model from an existing benchmark run. Keep these relative paths under `data/processed/`:

| Path | Used by |
| --- | --- |
| `reference_models/xgboost.json` and `reference_models/model_policy.json` | Historical replay and live scores |
| `binance_event_splits.csv`, `baseline_rows.csv`, and `reference_models/model_alerts.csv` | Historical replay |
| `post_alert_study/test_chronological/post_alert_price_path.png` | Optional post-alert chart |

Live candles require outbound access to the public Binance Spot REST and WebSocket feeds. The dashboard uses the historical XGBoost validation threshold for the live demo.

### Run the dashboard in Docker

With the processed files in place and Docker running, start the dashboard service:

```bash
docker compose up --build dashboard
```

Compose mounts `data/processed` read-only and publishes the dashboard at [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The image builds the React frontend and serves it with FastAPI. The processed data and model artifacts are supplied through the volume at runtime. Use **Historical replay → Jump to first alert** to verify the explanation panel. In **Live candles**, wait for the next finalized candle to verify live scoring.

## Run the offline starter demo

From the extracted project directory, use Python 3.12.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run:

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
```

The offline demo writes fixture candles, feature rows and an event manifest under `data/processed/demo/`. Docker users can also run `docker compose run --rm starter`.

## Days 1–3

| Day | Command and output |
| --- | --- |
| 1 | Collect one-minute Binance Spot OHLCV, trade count and taker-buy volumes. Audit missing minutes and preserve the requested pair and UTC range. |
| 2 | Build 14 features using current and past closed candles. The 5-, 15- and 30-minute windows reset at gaps and symbol changes. Rows with insufficient history have `feature_ready=False`. |
| 3 | Inject one seeded simulated event in a copied dataset, then recompute the same features. Store its metadata separately and exclude synthetic metadata from model inputs. |

### Day 1 · Historical candles

```bash
python -m src.ingestion.historical_loader BTCUSDT 2025-01-01T00:00Z 2025-01-02T00:00Z --out data/raw/btcusdt.csv
```

This BTCUSDT example verifies connectivity and schema. The range is inclusive of start and exclusive of end. API keys are unnecessary. If a delisted historical pair is absent from REST, fetch the corresponding ZIPs from the [Binance Spot archive](https://data.binance.vision/?prefix=data/spot/monthly/klines/) and use `--archive`. Both millisecond and microsecond archive times are supported. The REST endpoint is documented under [Binance Spot market data](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints).

```bash
python -m src.ingestion.historical_loader BTCUSDT 2025-01-01T00:00Z 2025-01-02T00:00Z --archive data/raw/BTCUSDT-1m-2025-01.zip --out data/raw/btcusdt.csv
```

### Day 2 · Causal features

```bash
python -m src.features.engineering data/raw/btcusdt.csv --out data/processed/btcusdt_features.csv
```

`FEATURE_COLUMNS` is the feature allowlist. The features are candle range fraction, taker-buy base volume fraction, and four measures at each of 5, 15 and 30 minutes. Those measures are log return, return volatility, log-volume surprise and log-trade-count surprise. Score timestamps use candle close, plus measured processing latency for the live path.

### Day 3 · Synthetic event

```bash
python -m src.synthetic.inject_pump_dump data/raw/btcusdt.csv --symbol BTCUSDT --onset 2025-01-01T01:00Z --seed 42 --out data/processed/btcusdt_synthetic.csv --events data/processed/synthetic_events.csv
python -m src.features.engineering data/processed/btcusdt_synthetic.csv --out data/processed/btcusdt_synthetic_features.csv
```

The simulator imposes a seeded price-and-activity shock and records the rise and recovery intervals. It is a controlled stress test. Split original bars first, preserve their source IDs, and keep every derived variant with its source split. Run it on background data outside real-event windows. The timing used in this command is a demonstration.

## Repository map

- `src/ingestion/` and `src/features/` prepare historical candles and causal feature rows.
- `src/models/` and `src/evaluation/` train the reference and hybrid models, evaluate alerts, and run robustness checks.
- `backend/` and `frontend/` serve the replay and live dashboard.
- `tests/` checks pagination, archive parsing, feature causality, gaps and deterministic injection.
