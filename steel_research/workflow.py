"""Compare latent-variable and regularized models of transformation temperature."""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .data import CHEMISTRY, PROCESS_FEATURES, TARGET, load_cct
from .evaluation import ModelSpec, evaluate
from .figures import regression_figure
from .uncertainty import bootstrap_errors
from .interactions import export_carbon_slope

DATA = Path(__file__).resolve().parents[1] / "FERRITE"
TABLES = {"start": DATA / "CCT-TFS syyskuu Henry.csv", "TPS": DATA / "CCT-TPS syyskuu.DAT"}


def model_specs() -> dict[str, ModelSpec]:
    """Build baseline, regularized, interaction and latent-variable candidates."""
    return {
        "Training mean": ModelSpec(DummyRegressor()),
        "OLS": ModelSpec(LinearRegression()),
        "Ridge": ModelSpec(make_pipeline(StandardScaler(), Ridge()),
                           {"ridge__alpha": [0.1, 1, 10, 100]}),
        "Lasso": ModelSpec(make_pipeline(StandardScaler(), Lasso(max_iter=20_000)),
                           {"lasso__alpha": [0.05, 0.5, 2, 8]}),
        "Elastic net": ModelSpec(make_pipeline(StandardScaler(), ElasticNet(max_iter=20_000)),
                                 {"elasticnet__alpha": [0.05, 0.5, 2, 8],
                                  "elasticnet__l1_ratio": [0.25, 0.75]}),
        "Interaction ridge": ModelSpec(
            make_pipeline(StandardScaler(), PolynomialFeatures(2, interaction_only=True,
                                                                 include_bias=False),
                          StandardScaler(), Ridge()),
            {"ridge__alpha": [1, 10, 100, 1000]},
        ),
        "PCR": ModelSpec(make_pipeline(StandardScaler(), PCA(svd_solver="full"), LinearRegression()),
                         {"pca__n_components": [2, 4, 6, 8, 0.95, 0.99]}),
        "PLS": ModelSpec(PLSRegression(), {"n_components": [1, 2, 4, 6, 8]}),
    }


def run(output: Path) -> None:
    """Evaluate each endpoint separately and export metrics and figures."""
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for (label, source), axis in zip(TABLES.items(), axes):
        data = load_cct(source)
        if label == "start":
            export_carbon_slope(data, output)
        axis.scatter(data["Rc"], data[TARGET], s=8, color="#246682", alpha=0.45,
                     edgecolors="none")
        axis.set(xscale="log", xlabel="Cooling rate Rc (archive units)",
                 title=f"{label} table · {len(data):,} observations")
        for scenario, features in {"chemistry": CHEMISTRY, "process": PROCESS_FEATURES}.items():
            scores, predictions = evaluate(data, features, model_specs())
            stem = f"{label}_{scenario}"
            scores.to_csv(output / f"{stem}_metrics.csv", float_format="%.6f")
            bootstrap_errors(predictions, scores.index.tolist()).to_csv(
                output / f"{stem}_uncertainty.csv", float_format="%.6f"
            )
            predictions.to_csv(output / f"{stem}_predictions.csv", index=False)
            if label == "start" and scenario == "process":
                regression_figure(predictions, "PLS", output / "held_out_pls.png")
    axes[0].set_ylabel("Experimental transformation temperature Texp")
    fig.savefig(output / "cooling_temperature.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    matplotlib.use("Agg")
    run(parser.parse_args().output)
