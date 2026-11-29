"""Cluster bootstrap intervals conditional on held-out predictions."""

import numpy as np
import pandas as pd


def bootstrap_errors(
    predictions: pd.DataFrame, models: list[str], reference: str = "OLS",
    *, replicates: int = 5000, seed: int = 42,
) -> pd.DataFrame:
    """Return percentile intervals for errors and paired RMSE differences.

    Each replicate samples the observed number of steel IDs with replacement
    and keeps all observations for each selected ID. Predictions stay fixed.
    """
    groups = predictions["Steel"]
    if groups.isna().any() or groups.nunique() < 2 or not models or reference not in models:
        raise ValueError("Provide at least two steel groups and include the reference model")
    if replicates < 2:
        raise ValueError("Provide at least two bootstrap replicates")
    errors = predictions[models].sub(predictions["observed"], axis=0)
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Observed and predicted values must be finite")
    row_counts = groups.groupby(groups, sort=True).size().to_numpy()
    absolute = errors.abs().groupby(groups, sort=True).sum().to_numpy()
    squared = errors.pow(2).groupby(groups, sort=True).sum().to_numpy()
    probabilities = np.full(len(row_counts), 1 / len(row_counts))
    draws = np.random.default_rng(seed).multinomial(len(row_counts), probabilities, size=replicates)
    sampled_rows = (draws @ row_counts)[:, None]
    mae = (draws @ absolute) / sampled_rows
    rmse = np.sqrt((draws @ squared) / sampled_rows)
    paired = rmse - rmse[:, [models.index(reference)]]
    bounds = {}
    for label, statistic in (("MAE", mae), ("RMSE", rmse), (f"Delta_RMSE_vs_{reference}", paired)):
        low, high = np.quantile(statistic, (0.025, 0.975), axis=0)
        bounds[f"{label}_lower_95"] = low
        bounds[f"{label}_upper_95"] = high
    return pd.DataFrame(bounds, index=pd.Index(models, name="model"))
