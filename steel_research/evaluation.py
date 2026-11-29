"""Grouped model selection and out-of-fold regression evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from .data import TARGET


@dataclass(frozen=True)
class ModelSpec:
    """Estimator and optional hyperparameters for inner group CV."""

    estimator: BaseEstimator
    grid: dict[str, list[float | int]] | None = None
    uses_groups: bool = False


def evaluate(
    data: pd.DataFrame, features: tuple[str, ...], models: dict[str, ModelSpec]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict each observation once using models that never trained on its steel."""
    predictors = data.loc[:, list(features)]
    target = data[TARGET]
    groups = data["Steel"]
    records = pd.DataFrame({"Steel": groups, "observed": target})
    records["fold"] = 0
    for name in models:
        records[name] = np.nan
    for fold, (train, test) in enumerate(GroupKFold(5).split(predictors, target, groups), 1):
        records.iloc[test, records.columns.get_loc("fold")] = fold
        for name, spec in models.items():
            estimator = clone(spec.estimator)
            if spec.grid is not None:
                estimator = GridSearchCV(estimator, spec.grid, cv=GroupKFold(4),
                                         scoring="neg_root_mean_squared_error", error_score="raise")
            fit_kwargs = {"groups": groups.iloc[train]} if spec.grid is not None or spec.uses_groups else {}
            estimator.fit(predictors.iloc[train], target.iloc[train], **fit_kwargs)
            records.iloc[test, records.columns.get_loc(name)] = np.ravel(
                estimator.predict(predictors.iloc[test])
            )
    scores = pd.DataFrame([
        {"model": name, "MAE": mean_absolute_error(target, records[name]),
         "RMSE": np.sqrt(mean_squared_error(target, records[name])),
         "R2": r2_score(target, records[name])}
        for name in models
    ]).set_index("model")
    return scores, records
