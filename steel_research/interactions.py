"""Exploratory conditional slopes with within-steel dependence accounted for."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import PROCESS_FEATURES, TARGET


def carbon_slope(data: pd.DataFrame) -> pd.DataFrame:
    """Estimate the conditional carbon slope over central observed Mn values."""
    design = data.loc[:, list(PROCESS_FEATURES)].copy()
    design["C_x_Mn"] = design["C"] * design["Mn"]
    fit = sm.OLS(data[TARGET], sm.add_constant(design, has_constant="add")).fit(
        cov_type="cluster", cov_kwds={"groups": data["Steel"]}, use_t=True
    )
    manganese = np.linspace(*data["Mn"].quantile([0.05, 0.95]), 101)
    contrasts = np.zeros((len(manganese), len(fit.params)))
    contrasts[:, fit.params.index.get_loc("C")] = 1
    contrasts[:, fit.params.index.get_loc("C_x_Mn")] = manganese
    slopes = fit.t_test(contrasts)
    lower, upper = slopes.conf_int().T
    return pd.DataFrame({"Mn": manganese, "slope": slopes.effect, "lower_95": lower,
                         "upper_95": upper})


def export_carbon_slope(data: pd.DataFrame, output: Path) -> None:
    """Write estimates and a plot with pointwise intervals."""
    slopes = carbon_slope(data)
    slopes.to_csv(output / "start_carbon_slope.csv", index=False, float_format="%.6f")
    fig, axis = plt.subplots(figsize=(6.8, 4), layout="constrained")
    axis.axhline(0, color="#b25335", linewidth=1)
    axis.fill_between(slopes["Mn"], slopes["lower_95"], slopes["upper_95"],
                      color="#246682", alpha=0.18, label="95% pointwise interval")
    axis.plot(slopes["Mn"], slopes["slope"], color="#246682", label="Conditional slope")
    axis.set(xlabel="Mn (archive units)", ylabel="Texp change per unit of C",
             title="Ferrite start · carbon slope across manganese")
    axis.legend(frameon=False)
    fig.savefig(output / "start_carbon_slope.png", dpi=180)
    plt.close(fig)
