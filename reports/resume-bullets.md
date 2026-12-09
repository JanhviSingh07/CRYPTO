# Crypto Pump-and-Dump Detection System

## Use after the Day 1–3 starter

**Crypto Pump-and-Dump Detection System (in progress)** | Python, pandas, Binance Spot API

- Built a historical market-data pipeline for paginated Binance Spot candle collection and archive ingestion, with UTC normalization and coverage checks.
- Engineered 14 causal price, volume, volatility and trade-activity features across 5-, 15- and 30-minute windows. Added reproducible synthetic event injection with separate event metadata.

## Use after the final implementation and evaluation

**Crypto Pump-and-Dump Detection System** | Python, XGBoost, PyTorch, FastAPI, React, Binance Spot API | [GitHub URL]

- Built a Binance Spot monitoring pipeline that used Isolation Forest and LSTM autoencoder anomaly scores alongside 14 causal market features in a hybrid XGBoost detector.
- Implemented a seeded synthetic pump-and-dump simulator and evaluated documented and simulated events separately with chronological splits and held-out coins.
- Achieved **[AP] average precision** on **[N] documented events** and detected **[R]%** at least **[K] minutes** before the observed price peak. The median lead among **[M] detected events** was **[L] minutes**.
- Built a React and FastAPI dashboard with live Binance candle ingestion, historical replay, and SHAP explanations for alerts.

Add the asset holdout result as a separate bullet if it is a stronger result. Include the metric, event count and held-out coin count. Replace each bracket with a value traceable to the saved results. Change “built” to “deployed” only after verifying that the dashboard is deployed.
