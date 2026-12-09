"""Build expanding-time Isolation Forest and LSTM scores for hybrid training."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest

from src.evaluation.prepare_baseline_rows import RECOVERY, VALIDATION_START
from src.features.engineering import FEATURE_COLUMNS
from src.models.train_lstm_autoencoder import (
    FEATURE_WARMUP, MINUTE, ROW_KEYS, SEED, SEQUENCE_LENGTH,
    fit_autoencoder, load_rows, score_windows, sequence_endpoints, window_view,
)

FOLD_BOUNDARIES = (
    pd.Timestamp("2019-01-01", tz="UTC"),
    pd.Timestamp("2019-05-01", tz="UTC"),
    pd.Timestamp("2019-09-01", tz="UTC"),
    VALIDATION_START,
)


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cluster_windows(events):
    """Cover the sequence lookback, the event window and its recovery."""
    train = events.loc[events["split"].eq("train")].copy()
    for name in ("event_time_utc", "peak_close_time_utc", "window_end_exclusive_utc"):
        train[name] = pd.to_datetime(train[name], utc=True, format="ISO8601")
    if train[["pair", "cluster_id", "event_time_utc",
              "peak_close_time_utc", "window_end_exclusive_utc"]].isna().any().any():
        raise ValueError("Each training event needs a pair, cluster, event time and peak.")
    lookback = (FEATURE_WARMUP + SEQUENCE_LENGTH - 1) * MINUTE
    train["protected_start"] = train["event_time_utc"] - lookback
    recovery_end = train["peak_close_time_utc"] + RECOVERY
    train["protected_end"] = train["window_end_exclusive_utc"].where(
        train["window_end_exclusive_utc"].ge(recovery_end), recovery_end
    )
    return train.groupby(["pair", "cluster_id"], as_index=False).agg(
        start=("protected_start", "min"), end=("protected_end", "max")
    )


def fold_rows(train, clusters, start, end):
    """Choose past fitting rows and the next scoring block with boundary purges."""
    crossing = clusters.loc[
        (clusters["start"].lt(start) & clusters["end"].gt(start))
        | (clusters["start"].lt(end) & clusters["end"].gt(end))
    ]
    excluded = pd.Series(False, index=train.index)
    for cluster in crossing.itertuples(index=False):
        excluded |= train["pair"].eq(cluster.pair) & train["open_time"].between(
            cluster.start, cluster.end, inclusive="left"
        )
    past = train["open_time"].lt(start)
    within = train["open_time"].ge(start) & train["open_time"].lt(end)
    # Feature vectors in the scoring block must start with their full rolling history.
    ready = train["open_time"].ge(start + FEATURE_WARMUP * MINUTE)
    fit = train.loc[past & ~excluded].reset_index(drop=True)
    score = train.loc[within & ready & ~excluded].reset_index(drop=True)
    audit = {
        "prior_rows": int(past.sum()),
        "purged_fit_rows": int((past & excluded).sum()),
        "block_rows": int(within.sum()),
        "purged_scoring_rows": int((within & (excluded | ~ready)).sum()),
        "crossing_event_clusters": len(crossing),
    }
    return fit, score, audit


def score_fold(fit, score, epochs, threads):
    fit_features = fit[list(FEATURE_COLUMNS)]
    background = fit["row_label"].eq("background")
    if not background.any():
        raise ValueError("A fold has no prior background rows for Isolation Forest.")
    forest = IsolationForest(
        n_estimators=200, max_samples=min(1024, int(background.sum())),
        random_state=SEED, n_jobs=threads,
    ).fit(fit_features.loc[background])

    model, mean, scale, diag = fit_autoencoder(
        fit, fit_features.to_numpy(dtype=np.float32), sequence_endpoints(fit), epochs
    )
    ends = sequence_endpoints(score)
    if not len(ends):
        raise ValueError("A scoring block has no complete 30-candle sequences.")
    features = score[list(FEATURE_COLUMNS)]
    windows = window_view(features.to_numpy(dtype=np.float32), mean, scale)
    result = score.iloc[ends][list(ROW_KEYS)].copy()
    result["if_anomaly_score"] = -forest.score_samples(features.iloc[ends])
    result["lstm_reconstruction_mse"] = score_windows(model, windows, ends)
    audit = {
        "fit_background_rows": int(background.sum()),
        "lstm_eligible_windows": diag["eligible_background_windows"],
        "lstm_used_windows": diag["used_background_windows"],
        "scored_rows": len(result),
        "scored_pre_peak_rows": int(result["row_label"].eq("pre_peak").sum()),
        "scored_background_rows": int(result["row_label"].eq("background").sum()),
    }
    return result, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/processed/baseline_rows.csv"))
    parser.add_argument("--events", type=Path, default=Path("data/processed/binance_event_splits.csv"))
    parser.add_argument("--lstm-config", type=Path, default=Path(
        "data/processed/lstm_autoencoder/lstm_config.json"
    ))
    parser.add_argument("--out", type=Path, default=Path("data/processed/hybrid_oof"))
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    config = json.loads(args.lstm_config.read_text(encoding="utf-8"))
    rows_hash = checksum(args.rows)
    if config["baseline_rows_sha256"] != rows_hash:
        parser.error("Day 15 was trained on a different baseline rows file.")
    if config["sequence_length"] != SEQUENCE_LENGTH or config["feature_order"] != list(FEATURE_COLUMNS):
        parser.error("Day 15 sequence length or feature order differs from this code.")
    epochs = int(config["epochs"])
    if epochs < 1:
        parser.error("Day 15 epoch count must be positive.")
    all_rows = load_rows(args.rows)
    train = all_rows.loc[all_rows["split"].eq("train")]
    events = pd.read_csv(args.events)
    clusters = cluster_windows(events)
    records, audits = [], []
    for fold, (start, end) in enumerate(zip(FOLD_BOUNDARIES[:-1], FOLD_BOUNDARIES[1:]), 1):
        print(f"\nFold {fold}/3 — fit before {start.date()}, score until {end.date()} (exclusive)", flush=True)
        fit, score, day_audit = fold_rows(train, clusters, start, end)
        result, model_audit = score_fold(fit, score, epochs, args.threads)
        result["oof_fold"] = fold
        records.append(result)
        audits.append({
            "fold": fold, "score_start_utc": start.isoformat(), "score_end_utc": end.isoformat(),
            "fit_last_close_utc": fit["close_time"].max().isoformat(),
            "score_first_close_utc": result["close_time"].min().isoformat(),
            **day_audit, **model_audit,
        })

    oof = pd.concat(records, ignore_index=True).sort_values(["close_time", "pair"])
    if oof.duplicated(["pair", "open_time"]).any():
        raise ValueError("A candle received more than one out-of-fold score.")
    labels = oof.loc[oof["row_label"].isin(["background", "pre_peak"]), "row_label"]
    if labels.nunique() != 2:
        raise ValueError("Hybrid training needs both background and pre-peak OOF rows.")
    audit = pd.DataFrame(audits)
    args.out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.out / "oof_anomaly_scores.csv", index=False)
    audit.to_csv(args.out / "oof_fold_coverage.csv", index=False)
    metadata = {
        "seed": SEED, "epochs_per_fold": epochs, "sequence_length": SEQUENCE_LENGTH,
        "feature_warmup": FEATURE_WARMUP, "feature_order": list(FEATURE_COLUMNS),
        "rows_sha256": rows_hash, "events_sha256": checksum(args.events),
        "lstm_config_sha256": checksum(args.lstm_config),
        "score_columns": ["if_anomaly_score", "lstm_reconstruction_mse"],
        "base_period": "training rows before 2019-01-01 UTC are initial fit history",
    }
    (args.out / "oof_policy.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    columns = ["fold", "fit_background_rows", "lstm_used_windows", "scored_rows",
               "scored_pre_peak_rows", "purged_scoring_rows", "crossing_event_clusters"]
    print("\nOut-of-fold coverage:")
    print(audit[columns].to_string(index=False))
    print(f"\nSaved {len(oof):,} out-of-fold rows to {args.out}")


if __name__ == "__main__":
    main()
