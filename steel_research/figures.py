"""Render figures from archived observations and held-out predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def regression_figure(predictions: pd.DataFrame, model: str, path: Path) -> None:
    """Plot measured versus held-out predictions and residuals."""
    observed = predictions["observed"]
    predicted = predictions[model]
    lower = min(observed.min(), predicted.min())
    upper = max(observed.max(), predicted.max())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    axes[0].plot([lower, upper], [lower, upper], color="#b25335", linewidth=1)
    axes[0].scatter(observed, predicted, s=9, alpha=0.48, color="#246682", edgecolors="none")
    axes[0].set(xlabel="Observed Texp", ylabel="Held-out prediction", aspect="equal")
    axes[0].set(xlim=(lower - 15, upper + 15), ylim=(lower - 15, upper + 15))
    axes[1].axhline(0, color="#b25335", linewidth=1)
    axes[1].scatter(predicted, observed - predicted, s=9, alpha=0.48,
                    color="#246682", edgecolors="none")
    axes[1].set(xlabel="Held-out prediction", ylabel="Observed − predicted Texp")
    fig.suptitle(f"{model} · predictions for held-out steels", fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)
