"""Evaluate the best checkpoint on the validation window.

Reports MAE / RMSE / MAPE / R² in real units (predictions are inverted from
centered-log space via the per-series means) side by side with a
seasonal-naive baseline (sales 7 days ago), writes plots (prediction vs
actual, residuals, loss curves, forecast overlays, interactive Plotly
forecast) and saves everything the API's /metrics endpoint serves to
outputs/metrics.json.

Run:
    python -m src.evaluate [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from torch.utils.data import DataLoader

from src.dataset import WindowedSalesDataset, build_datasets
from src.model import build_model
from src.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def compute_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE (on non-zero actuals) and R², all in real units."""
    err = actual - pred
    nonzero = actual > 0
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "mape": float((np.abs(err[nonzero]) / actual[nonzero]).mean() * 100),
        "r2": float(1 - (err**2).sum() / ss_tot),
    }


@torch.no_grad()
def predict_dataset(
    model: torch.nn.Module, dataset: WindowedSalesDataset, device: torch.device, batch_size: int
) -> np.ndarray:
    """Model predictions (centered log space) for every window, in order."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = [
        model(x_num.to(device), x_cat.to(device)).cpu().numpy()
        for x_num, x_cat, _ in loader
    ]
    return np.concatenate(preds)


def plot_loss_curves(history: list[dict[str, float]], out: Path) -> None:
    """Train/val loss per epoch from the trainer's history."""
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax.plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax.set(xlabel="epoch", ylabel="MSE (centered log space)", title="Training curves")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_pred_vs_actual(actual: np.ndarray, pred: np.ndarray, out: Path, n: int = 5000) -> None:
    """Scatter of predicted vs actual units on symlog axes."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(actual), size=min(n, len(actual)), replace=False)
    lim = max(actual[idx].max(), pred[idx].max()) * 1.05
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(actual[idx], pred[idx], s=4, alpha=0.25)
    ax.plot([0, lim], [0, lim], "r--", lw=1, label="perfect")
    ax.set(xscale="symlog", yscale="symlog", xlim=(0, lim), ylim=(0, lim),
           xlabel="actual units", ylabel="predicted units", title="Prediction vs actual (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_residuals(actual: np.ndarray, pred: np.ndarray, out: Path, n: int = 5000) -> None:
    """Residuals against predicted value."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(actual), size=min(n, len(actual)), replace=False)
    res = actual[idx] - pred[idx]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred[idx], res, s=4, alpha=0.25)
    ax.axhline(0, color="r", lw=1)
    ax.set(xscale="symlog", xlabel="predicted units", ylabel="residual (actual - predicted)",
           title="Residuals (validation)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_forecasts(
    df: pd.DataFrame,
    meta: dict[str, Any],
    val_rows: np.ndarray,
    pred_units: np.ndarray,
    plots_dir: Path,
    n_series: int = 3,
    days_context: int = 120,
) -> None:
    """Actual vs predicted overlays for the highest-volume validation series."""
    series_id, starts = meta["series_id"], meta["series_start_rows"]
    ends = np.r_[starts[1:], len(df)]
    volume = np.bincount(series_id[val_rows], weights=meta["units"][val_rows],
                         minlength=len(starts))
    top = np.argsort(volume)[::-1][:n_series]

    fig, axes = plt.subplots(len(top), 1, figsize=(11, 3.2 * len(top)), sharex=True)
    pfig = go.Figure()
    for ax, s in zip(np.atleast_1d(axes), top):
        rows = slice(max(starts[s], ends[s] - days_context), ends[s])
        label = f"store {df['store_nbr'].iloc[starts[s]]} / item {df['item_nbr'].iloc[starts[s]]}"
        in_series = series_id[val_rows] == s
        val_dates = meta["dates"].iloc[val_rows[in_series]]

        ax.plot(meta["dates"].iloc[rows], meta["units"][rows], lw=1, label="actual")
        ax.plot(val_dates, pred_units[in_series], lw=1.5, label="predicted")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        pfig.add_trace(go.Scatter(x=meta["dates"].iloc[rows], y=meta["units"][rows],
                                  name=f"{label} actual", mode="lines"))
        pfig.add_trace(go.Scatter(x=val_dates, y=pred_units[in_series],
                                  name=f"{label} predicted", mode="lines"))
    fig.suptitle("Validation forecasts — highest-volume series")
    fig.tight_layout()
    fig.savefig(plots_dir / "forecast_examples.png", dpi=120)
    plt.close(fig)
    pfig.update_layout(title="Validation forecasts (interactive)", hovermode="x unified")
    pfig.write_html(plots_dir / "forecast_interactive.html", include_plotlyjs="cdn")


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """Score the best checkpoint; write metrics.json and all plots."""
    device = torch.device("cpu")  # full-val inference is cheap; avoids MPS quirks
    models_dir = resolve_path(config["paths"]["models_dir"])
    plots_dir = resolve_path(config["paths"]["plots_dir"], mkdir=True)

    artifacts = json.loads((models_dir / "artifacts.json").read_text())
    checkpoint = torch.load(models_dir / "best_model.pt", map_location=device, weights_only=False)
    model = build_model(checkpoint["config"], artifacts)
    model.load_state_dict(checkpoint["model_state"])

    df = pd.read_parquet(resolve_path(config["data"]["processed_dir"]) / "features.parquet")
    _, val_ds, meta = build_datasets(df, checkpoint["config"], artifacts)

    pred_centered = predict_dataset(model, val_ds, device, int(config["training"]["batch_size"]) * 2)
    val_rows = val_ds.target_rows
    means = df[artifacts["series_mean_col"]].to_numpy(np.float32)
    pred_units = np.expm1(pred_centered + means[val_rows]).clip(min=0)
    actual_units = meta["units"][val_rows]
    # seasonal-naive baseline: sales 7 days earlier (window eligibility
    # guarantees row-7 exists within the same series)
    naive_units = meta["units"][val_rows - 7]

    model_metrics = compute_metrics(actual_units, pred_units)
    naive_metrics = compute_metrics(actual_units, naive_units)
    logger.info("model : %s", {k: round(v, 3) for k, v in model_metrics.items()})
    logger.info("naive7: %s", {k: round(v, 3) for k, v in naive_metrics.items()})

    history = json.loads((models_dir / "history.json").read_text())
    plot_loss_curves(history, plots_dir / "loss_curves.png")
    plot_pred_vs_actual(actual_units, pred_units, plots_dir / "pred_vs_actual.png")
    plot_residuals(actual_units, pred_units, plots_dir / "residuals.png")
    plot_forecasts(df, meta, val_rows, pred_units, plots_dir)

    val_dates = meta["dates"].iloc[val_rows]
    results = {
        "model": model_metrics,
        "seasonal_naive_baseline": naive_metrics,
        "val_window": {
            "start": str(val_dates.min().date()),
            "end": str(val_dates.max().date()),
            "n_predictions": int(len(val_rows)),
        },
        "checkpoint": {"epoch": checkpoint["epoch"], "val_loss_log_space": checkpoint["val_loss"]},
    }
    metrics_path = resolve_path("outputs/metrics.json")
    metrics_path.write_text(json.dumps(results, indent=2))
    logger.info("wrote %s and plots to %s", metrics_path, plots_dir)
    return results


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate the trained model")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    args = parser.parse_args()
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
