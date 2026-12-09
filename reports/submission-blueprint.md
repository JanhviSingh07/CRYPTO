# Early Detection of Cryptocurrency Pump-and-Dump Schemes: A Hybrid Unsupervised-Supervised Approach with Real-Time Monitoring

**30-day project submission blueprint**

## Chapter 1 · Problem, research question and literature

Can a hybrid of market-data anomaly scores and a supervised classifier flag documented cryptocurrency pump events before the observed price peak, at a manageable false-alert rate, including on held-out coins?

The system assesses closed Binance Spot one-minute candles. It produces anomaly alerts for review. OHLCV behavior alone cannot establish coordination or intent. A successful alert can occur after the public announcement and still precede the observed peak. Measure how often this happens and report advance-of-announcement alerts separately.

| Paper | What it contributes to this project |
| --- | --- |
| Kamps & Kleinberg (2018), [To the Moon](https://doi.org/10.1186/s40163-018-0093-5) | Defines trade-data signals for detecting pump-and-dumps. Motivates a transparent price-and-volume threshold baseline. |
| Xu & Livshits (2019), [The Anatomy of a Cryptocurrency Pump-and-Dump Scheme](https://www.usenix.org/conference/usenixsecurity19/presentation/xu-jiahua) | Uses announcement-linked events and studies predictability. Timestamp the announcement independently of the outcome and distinguish target prediction from market-data alerting. |
| La Morgia et al. (2020), [Pump and Dumps in the Bitcoin Era](https://doi.org/10.1109/ICCCN49398.2020.9209660) | Studies real-time detection and provides the starting point for the real-event manifest. Align exchange, pair and UTC timestamp with candles. |
| Mirtaheri et al. (2021), [Identifying and Analyzing Cryptocurrency Manipulations in Social Media](https://doi.org/10.1109/TCSS.2021.3059286) | Studies social-media signals. Use external annotations for evaluation and keep announcement content out of the market-only features. |
| Hamrick et al. (2021), [An Examination of the Cryptocurrency Pump-and-Dump Ecosystem](https://doi.org/10.1016/j.ipm.2021.102506) | Documents differences by coin popularity and channel behavior. Describe event and liquidity coverage when reporting results. |
| Dhawan & Putniņš (2023), [A New Wolf in Town?](https://doi.org/10.1093/rof/rfac051) | Documents price distortions, unusual volume and participant behavior. Use price and activity jointly while keeping market anomalies distinct from evidence of intent. |
| La Morgia et al. (2023), [The Doge of Wall Street](https://doi.org/10.1145/3561300) | Distinguishes organized pump-and-dumps from crowd pumps. Keep the event taxonomy explicit and avoid double-counting overlapping published annotations. |
| Li, Shin & Wang (2025), [Cryptocurrency Pump-and-Dump Schemes](https://doi.org/10.1017/S0022109025000201) | Documents short-lived surges in price, volume and volatility and rapid reversals. Motivates latency-aware detection and an event-level peak benchmark. |
| Chen & Guestrin (2016), [XGBoost](https://doi.org/10.1145/2939672.2939785) | Provides the supervised baseline for engineered features and the proposed hybrid classifier. |
| Lundberg & Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html) | Motivates additive feature attributions for the fitted tree score. Report the exact score space and feature values shown. |

The first three papers establish that detection itself is an existing research problem. Frame this project’s contribution around a reproducible comparison of hybrid versus individual models with minute-close timing, held-out assets and a clear accounting of reliance on simulated versus documented events. Treat published timing figures as context because the data resolution, event definition and score timing can differ.

## Chapter 2 · Data, labels and splits

1. Freeze a copy of the [SystemsLab-Sapienza event catalog](https://github.com/SystemsLab-Sapienza/pump-and-dump-dataset) by commit hash. Filter to events explicitly mapped to Binance and resolve the source coin to the exact historical **SYM/BTC** pair. Parse the source UTC date and time using observed precision. Preserve the original values and exclude ambiguous pair or timestamp matches with a recorded reason.
2. Build an event manifest with event ID, source and source revision, exchange, pair, base asset, label type, announcement UTC timestamp, timestamp precision, archive or REST coverage, and exclusion reason. Deduplicate same-pair duplicate announcements and cluster overlapping windows before splitting. Keep an audit table with totals at each filtering step, plus observed coin and liquidity coverage.
3. Use exact-pair Binance candles. For delisted pairs, look for matching [public archive files](https://github.com/binance/binance-public-data). Record checksums, retrieval dates and candle gaps. Keep the BTCUSDT connectivity sample separate from the real event benchmark. Require complete peak and warm-up coverage for the primary result and report lost event counts.
4. Assign chronological train, validation and test blocks on the remaining coins. Group by event and purge rows whose input windows or label horizons cross a boundary. For the unseen-coin panel, reserve entire base assets across all pairs from training and validation and evaluate them in the same later time block. Fit scalers, models, thresholds, anomaly-score transforms and any calibration on the corresponding development partitions only.
5. Include realistic background, including volatile unannotated periods, using the same collection and eligibility rules. Call those rows *unannotated background* because the catalog cannot guarantee all negatives. Report the background sampling policy and positive prevalence. Keep all synthetic variants with their original background block and give them independent event IDs. Separate real-only evaluation from synthetic-only evaluation. In the training ablation, compare real-only versus real-plus-synthetic training on the **same held-out real** test.

## Chapter 3 · Features, models and explainability

- Use the 14 starter features for comparable tabular inputs. The LSTM autoencoder receives sequences of those same features ending at the scoring candle. Define the sequence length in config and use its full warm-up span in the split purge.
- Fit Isolation Forest and the LSTM autoencoder on eligible training background. Rank anomaly scores consistently with higher meaning more unusual. Train plain XGBoost on the feature allowlist and candidate labels available for training. A threshold on price and volume gives a simple reference point.
- Train the hybrid XGBoost on tabular features plus the two anomaly scores. Generate anomaly channels for hybrid training via expanding-time out-of-fold fits, with the warm-up and gap rules applied to each fold. Refit anomaly models on training only for validation and test scoring. Apply the same seed and fixed split manifest across model comparisons.
- Explain hybrid tree outputs with TreeSHAP. Show the largest directional drivers, feature values, and an explicit output scale such as model margin. Treat each anomaly score as a separate SHAP input and give it a readable name. Publish one annotated true alert and one unexplained-by-catalog alert in the report.

## Chapter 4 · Evaluation and ablation

For each real event, set **event start** to the recorded public announcement and pre-register a **15-minute peak-search horizon**. Define the observed peak as the earliest candle with maximal **close** among candles whose close timestamps lie from start through start + 15 minutes. Using close gives an observable one-minute reference. Use the first emitted alert on the same pair between start and peak. Match at most one alert to each event and avoid overlapping event windows. For synthetic events use injection onset as start and the same evaluation horizon, recomputing the peak from resulting closes. Repeat as sensitivity analysis with 5- and 30-minute peak horizons.

| Metric | Definition |
| --- | --- |
| PR-AUC | Report average precision (AP, non-interpolated) and explicitly name the convention. Use scoring rows from start up to but excluding peak as positives and eligible unannotated background as negatives. Exclude post-peak recovery windows from this primary row-level metric. Report row counts and prevalence. |
| Recall at lead time | For each of 0, 1, 3 and 5 minutes, divide events with a matching alert strictly before peak and with at least that much lead by **all evaluable events**. Count missed and late events as failures. Show the numerator and denominator for every cutoff. |
| Lead-time distribution | Compute peak close time minus alert emission time. For backtest, use candle close time as the zero-processing-delay proxy. Report median, interquartile range, mean and number of matched events. For live or replay measurement report actual emission latency and clock assumptions separately. |
| Unmatched alerts per coin-day | Divide deduplicated alerts outside known event and recovery windows by eligible monitored coin-days. An unannotated alert may be a legitimate anomaly. Use a fixed cooldown and choose score thresholds on validation under a stated alert budget. |
| Unseen-coin generalization | Repeat the same metric table on the later held-out base assets, with event counts, coins and prevalence. Use separate panels for documented and simulated events. |

Pre-register the exact threshold-selection budget and recovery exclusion window after the label coverage audit and before test scoring. Show confidence intervals when sample size permits, with resampling at event or suitable grouped time-block level to preserve dependence. Record the same policy for denominators, missing data and matching under every model.

| Comparison on identical split and alert policy | AP | Recall ≥1 min | Recall ≥3 min | Median lead | Unmatched alerts / coin-day |
| --- | --- | --- | --- | --- | --- |
| Price + volume rule | TBD | TBD | TBD | TBD | TBD |
| Isolation Forest | TBD | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD | TBD |
| LSTM autoencoder | TBD | TBD | TBD | TBD | TBD |
| Hybrid | TBD | TBD | TBD | TBD | TBD |
| Hybrid without Isolation Forest score | TBD | TBD | TBD | TBD | TBD |
| Hybrid without LSTM score | TBD | TBD | TBD | TBD | TBD |

Duplicate the table for chronological real, unseen-coin real and synthetic stress tests. Add the real-only versus real-plus-synthetic training comparison on one frozen real test set. Include a precision–recall curve, recall versus lead-time curve, event timeline with alert and peak, and a SHAP panel. If a slice has too few usable events, report the coverage and mark interpretation accordingly.

## Chapter 5 · Monitoring and demonstration

Feed closed Binance Spot kline events through the same feature code used for offline replay. Backfill gaps after reconnect, deduplicate on pair and candle open time, and expose the time of the most recent processed candle. Use a persistent alert store and a per-pair cooldown. Give live and replay sessions distinct source labels in the dashboard. [Binance Spot WebSocket streams](https://developers.binance.com/docs/binance-spot-api-docs/web-socket-streams)

| Interface | Contract |
| --- | --- |
| `POST /score` | Return model version, event-time and score from a validated trailing window of closed candles. |
| `GET /alerts` | Paginate persisted alerts by symbol and UTC range. Include score, threshold, attribution summary and candle/emit timestamps. |
| `GET /history` | Return chart-ready candles and scores for a selected pair and time range. |
| `GET /ws` | Stream candle, alert and feed-status messages with source mode. |
| React dashboard | Display pair, candle chart, alert markers, alert detail with SHAP drivers, feed freshness and live/replay mode. |

Demo sequence for review: start in deterministic replay, display a scored event with announcement, alert and peak markers, open its SHAP panel, then switch to the Binance feed and verify freshness. Capture the exact run configuration used to produce figures. If no live alert fires during the demo, show normal live ingestion and the replay alert as separate evidence.

## 30-day milestones

| Days | Evidence to produce |
| --- | --- |
| 1–3 | REST/archive collector, feature table, synthetic event manifest and reproducibility checks. |
| 4–7 | Literature chapter, exact-pair event coverage audit, EDA, split manifest, metric definitions and threshold rule baseline. Surface any real-label coverage problem here. |
| 8–12 | Isolation Forest and XGBoost trained on the frozen development split. Record baseline results and seeds. |
| 13–17 | LSTM autoencoder, out-of-fold anomaly features, hybrid model and SHAP output. |
| 18–21 | Freeze threshold/cooldown, run chronological and held-out coin benchmarks, complete ablations and coverage summaries. |
| 22–26 | Build FastAPI and React, wire Binance closed-candle stream and replay, verify live/history parity and reconnect behavior. |
| 27–30 | Reproduce results from a clean setup, render report figures, record demo, finalize report and update resume with measured results. |

## Final submission and publication path

Submit the report with an abstract, introduction and related work, data and methods, evaluation, monitoring architecture, limitations and conclusion. Attach the repository, setup commands, frozen configs, split and label manifests, dependency locks, saved predictions and metric outputs, plus demo recording or screenshots. Record code revision and data source checksums with the experiment artifacts.

**Abstract draft.** This project evaluates whether price and trading-activity anomalies can provide early warning of documented cryptocurrency pump events using one-minute Binance Spot data. It compares Isolation Forest, XGBoost and an LSTM autoencoder against a hybrid classifier that incorporates both anomaly scores. The evaluation measures average precision, recall at fixed lead times, and performance on previously unseen assets. Documented events and seeded simulations are assessed separately. A FastAPI and React monitoring system is designed to replay historical alerts and score closed live candles with feature attributions. Insert measured results and confirmed deployment status after verification.

Consider a later paper only after validating real-event coverage and reproducing the results. A temporal GNN, a dedicated wash-trading benchmark and a multi-exchange external validation are follow-up work. The saved experimental evidence can support a workshop submission once those claims have appropriate results.
