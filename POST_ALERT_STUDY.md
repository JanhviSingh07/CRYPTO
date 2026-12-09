# Post-alert price path

This historical event study compares two groups from the frozen chronological test. The first group contains XGBoost alerts matched to a documented event. The second contains alerts emitted by the same model on the sampled quiet pair-days from the Day 13–14 robustness run. The script recovers those quiet alert timestamps with the saved model, validation cutoff and daily cooldown policy. It checks that the recovered count agrees with each saved day count.

## Run the analysis

Merge the ZIP folders into your Day 14 project, beside its existing README. The bundle updates the Day 14 backend file and two frontend source files. Preserve any custom changes when merging. The evaluation script uses the existing Binance ZIPs, frozen event manifest, reference-model output and completed robustness run.

In VS Code PowerShell at the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.8
.\.venv\Scripts\python.exe -m src.evaluation.post_alert_study
```

Results are in `data/processed/post_alert_study/test_chronological/`. Run with `--split test_unseen_coin` for an exploratory separate panel.

| File | What it contains |
|---|---|
| `post_alert_price_path.png` | Report figure with the median return, pointwise 95% intervals and usable alert counts |
| `post_alert_summary.csv` | Cohort and horizon medians, interval endpoints, alert counts and cluster counts |
| `alert_returns.csv` | Alert and horizon closes, per-alert returns and a status for each horizon |
| `alert_timestamps.csv` | Matched event alert timestamps and reproduced quiet-day alert timestamps |

For each alert, return is the close exactly 1, 5 or 15 minutes later divided by the alert-time close, minus 1. CSV returns and interval endpoints are fractions. The figure and terminal express them as percentages. Missing exact closes are recorded in the audit CSV. A quiet observation is excluded at a horizon if its path touches a known event or recovery window.

The confidence intervals use 5,000 bootstrap draws. The resampling units are the existing event clusters for matched alerts and pair-days for quiet alerts. A horizon needs at least two contributing clusters for an interval. Alert counts can differ by horizon. The quiet sample is restricted to catalog-unannotated days in the selected historical months. This is a descriptive comparison for these observed cohorts.

## See the chart in replay

Stop the old Uvicorn process with Ctrl+C if it is running. Then rebuild and restart from the project root:

```powershell
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.replay_api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and scroll below the replay chart to **Post-alert price path**. The panel shows the same chronological figure as the report. It summarizes the full historical cohort independently of the selected replay event.

## Report framing

Use the event study as a descriptive figure in the results section. Include the test panel, the population of emitted alerts and sample counts at each horizon. Report the observed direction and magnitude after the run.

**Future Work.** Post-alert price-drop estimation, evaluated against a base-rate baseline.
