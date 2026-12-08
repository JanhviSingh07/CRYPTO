# Early Detection of Cryptocurrency Pump-and-Dump Schemes: A Hybrid Unsupervised-Supervised Approach with Real-Time Monitoring

**Day 1–3 starter** for a 30-day academic project. The working pipeline collects closed Binance Spot candles, computes causal features, and injects reproducible synthetic events into a copy of the candles. The final system will compare three base models and a hybrid, then expose alert monitoring through FastAPI and React.

The project defines **early** as an alert emitted before the observed event peak. Pre-announcement alerts are tracked separately. See the [submission blueprint](reports/submission-blueprint.md) for label provenance, leakage controls, metrics and the day-by-day plan.

## Run locally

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

`src/ingestion/`, `src/features/` and `src/synthetic/` contain the starter. `tests/` checks pagination, archive parsing, feature causality, gaps and deterministic injection. `reports/` contains the [submission blueprint](reports/submission-blueprint.md) and [resume copy](reports/resume-bullets.md). `notebooks/`, `src/models/`, `src/evaluation/`, `src/explain/`, `backend/` and `frontend/` reserve the requested paths for later milestones.
