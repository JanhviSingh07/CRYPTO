"""Train the Day 15 CPU LSTM autoencoder and save clean holdout scores."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features.engineering import FEATURE_COLUMNS, WINDOWS

SEQUENCE_LENGTH = 30
FEATURE_WARMUP = max(WINDOWS)
HIDDEN_SIZE = 32
LATENT_SIZE = 12
SEED = 42
TRAIN_STRIDE = 5
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MINUTE = pd.Timedelta(minutes=1)
SPLITS = ("train", "validation", "test_chronological", "test_unseen_coin")
ROW_KEYS = ("pair", "open_time", "close_time", "split", "row_label")


class CandleAutoencoder(nn.Module):
    def __init__(self, number_of_features):
        super().__init__()
        self.encoder = nn.LSTM(number_of_features, HIDDEN_SIZE, batch_first=True)
        self.bottleneck = nn.Linear(HIDDEN_SIZE, LATENT_SIZE)
        self.decoder = nn.LSTM(LATENT_SIZE, HIDDEN_SIZE, batch_first=True)
        self.output = nn.Linear(HIDDEN_SIZE, number_of_features)

    def forward(self, window):
        _, (hidden, _) = self.encoder(window)
        latent = self.bottleneck(hidden[-1])
        repeated = latent.unsqueeze(1).expand(-1, window.shape[1], -1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


def load_rows(path):
    rows = pd.read_csv(path, usecols=[*ROW_KEYS, *FEATURE_COLUMNS])
    for name in ("open_time", "close_time"):
        rows[name] = pd.to_datetime(rows[name], utc=True, format="ISO8601")
    if rows[list(ROW_KEYS)].isna().any().any():
        raise ValueError("Rows must have a pair, timestamps, split and label.")
    if rows.duplicated(["pair", "open_time"]).any():
        raise ValueError("Duplicate pair/open-time candle.")
    if not rows["split"].isin(SPLITS).all():
        raise ValueError("Unexpected split in the candle rows.")
    if not np.isfinite(rows[list(FEATURE_COLUMNS)].to_numpy()).all():
        raise ValueError("The candle feature matrix contains missing or non-finite values.")
    return rows.sort_values(["pair", "open_time"]).reset_index(drop=True)


def sequence_endpoints(rows, sequence_length=SEQUENCE_LENGTH):
    """Find each last row of a consecutive, same-pair, same-split sequence."""
    if sequence_length < 2:
        raise ValueError("Sequence length must be at least two candles.")
    if len(rows) < sequence_length:
        return np.empty(0, dtype=int)
    boundary = (
        rows["pair"].ne(rows["pair"].shift())
        | rows["split"].ne(rows["split"].shift())
        | rows["open_time"].diff().ne(MINUTE)
    )
    run = boundary.cumsum().to_numpy()
    length_before = sequence_length - 1
    return np.flatnonzero(run[length_before:] == run[:-length_before]) + length_before


def background_endpoints(rows, endpoints, sequence_length=SEQUENCE_LENGTH):
    # A training window and the history behind its rolling features must both be background.
    span = sequence_length + FEATURE_WARMUP
    contiguous = sequence_endpoints(rows, span)
    eligible = np.intersect1d(endpoints, contiguous, assume_unique=True)
    pure = rows["split"].eq("train") & rows["row_label"].eq("background")
    bad_count = np.r_[0, np.cumsum(~pure.to_numpy())]
    starts = eligible - span + 1
    return eligible[bad_count[eligible + 1] == bad_count[starts]]


def fit_scaler(matrix, endpoints, sequence_length):
    # Mark unique rows in at least one selected training window.
    change = np.zeros(len(matrix) + 1, dtype=np.int32)
    np.add.at(change, endpoints - sequence_length + 1, 1)
    np.add.at(change, endpoints + 1, -1)
    used = matrix[np.cumsum(change[:-1]) > 0]
    mean = used.mean(axis=0, dtype=np.float64)
    scale = used.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.0
    return mean, scale


def window_view(matrix, mean, scale, sequence_length=SEQUENCE_LENGTH):
    standardized = np.asarray((matrix - mean) / scale, dtype=np.float32)
    if not np.isfinite(standardized).all():
        raise ValueError("Standardized features contain non-finite values.")
    return np.lib.stride_tricks.sliding_window_view(
        standardized, sequence_length, axis=0
    ).swapaxes(1, 2)


def batch_windows(windows, endpoints, length):
    # Advanced indexing gathers only the current mini-batch.
    return torch.from_numpy(windows[endpoints - length + 1])


def fit_autoencoder(rows, matrix, endpoints, epochs, seed=SEED, stride=TRAIN_STRIDE):
    """Fit the scaler and LSTM exclusively on selected train-background windows."""
    eligible = background_endpoints(rows, endpoints)
    selected = eligible[::stride]
    if not len(selected):
        raise ValueError("There are no complete 30-candle background windows in train.")
    mean, scale = fit_scaler(matrix, selected, SEQUENCE_LENGTH)
    windows = window_view(matrix, mean, scale)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CandleAutoencoder(matrix.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    losses = []

    print(f"Train background windows: {len(eligible):,} eligible, {len(selected):,} used.", flush=True)
    for epoch in range(epochs):
        total = 0.0
        order = rng.permutation(selected)
        model.train()
        for start in range(0, len(order), BATCH_SIZE):
            batch = batch_windows(windows, order[start:start + BATCH_SIZE], SEQUENCE_LENGTH)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(batch)
        mean_loss = total / len(selected)
        if not np.isfinite(mean_loss):
            raise RuntimeError("Training reconstruction loss is not finite.")
        losses.append(mean_loss)
        print(f"Epoch {epoch + 1}/{epochs} — train reconstruction MSE: {mean_loss:.6f}", flush=True)
    return model, mean, scale, {
        "eligible_background_windows": len(eligible),
        "used_background_windows": len(selected),
        "epoch_training_mse": losses,
    }


@torch.inference_mode()
def score_windows(model, windows, endpoints, sequence_length=SEQUENCE_LENGTH):
    model.eval()
    scores = np.empty(len(endpoints), dtype=np.float32)
    for start in range(0, len(endpoints), BATCH_SIZE):
        batch = batch_windows(windows, endpoints[start:start + BATCH_SIZE], sequence_length)
        scores[start:start + len(batch)] = (model(batch) - batch).square().mean(dim=(1, 2)).numpy()
    if not np.isfinite(scores).all():
        raise RuntimeError("Anomaly scores are not finite.")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/processed/baseline_rows.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/lstm_autoencoder"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    rows = load_rows(args.rows)
    matrix = rows[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    endpoints = sequence_endpoints(rows)
    counts = rows.groupby("split").size().rename("source_rows").to_frame()
    counts["scoreable_sequences"] = rows.iloc[endpoints].groupby("split").size()
    counts = counts.fillna(0).astype(int).reindex(SPLITS, fill_value=0)
    counts["rows_without_full_sequence"] = counts["source_rows"] - counts["scoreable_sequences"]

    model, mean, scale, diagnostics = fit_autoencoder(rows, matrix, endpoints, args.epochs)
    windows = window_view(matrix, mean, scale)
    held_out = endpoints[rows.iloc[endpoints]["split"].ne("train").to_numpy()]
    if not len(held_out):
        raise ValueError("There are no validation or test sequences to score.")
    scores = rows.iloc[held_out][list(ROW_KEYS)].copy()
    scores["lstm_reconstruction_mse"] = score_windows(model, windows, held_out)

    args.out.mkdir(parents=True, exist_ok=True)
    with args.rows.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    policy = {
        "seed": SEED, "epochs": args.epochs, "training_stride": TRAIN_STRIDE,
        "sequence_length": SEQUENCE_LENGTH, "feature_warmup": FEATURE_WARMUP,
        "hidden_size": HIDDEN_SIZE,
        "latent_size": LATENT_SIZE, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "feature_order": list(FEATURE_COLUMNS), "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(), "training": diagnostics,
        "torch_version": str(torch.__version__), "baseline_rows_sha256": source_sha256,
    }
    torch.save(model.state_dict(), args.out / "lstm_autoencoder.pt")
    (args.out / "lstm_config.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    counts.to_csv(args.out / "sequence_coverage.csv")
    scores.to_csv(args.out / "lstm_scores.csv", index=False)
    print("\nSequence coverage by split:\n" + counts.to_string())
    print(f"\nSaved trained model, coverage and {len(scores):,} validation/test scores to {args.out}")


if __name__ == "__main__":
    main()
