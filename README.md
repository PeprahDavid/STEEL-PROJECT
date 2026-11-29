# Steel transformation temperatures under continuous cooling

**Original research and repository author — David Kofi Peprah ([PeprahDavid](https://github.com/PeprahDavid)).**

This project studies how steel composition and processing conditions relate to experimental transformation temperature. The modern analysis compares predictions for unseen steels under two information scenarios and examines how the estimated carbon slope varies with manganese. The original thesis notebooks and their saved figures remain in `FERRITE/` and `PCA-PLS-CCA/`.

![Temperature versus cooling rate for the two archived tables](docs/results/cooling_temperature.png)

## Data and prediction scenarios

| Archived input | Observations | Steel IDs after case normalization |
| --- | ---: | ---: |
| [Ferrite-start CSV](FERRITE/CCT-TFS%20syyskuu%20Henry.csv) | 1,272 | 403 |
| [TPS DAT](FERRITE/CCT-TPS%20syyskuu.DAT) | 860 | 283 |

The historical notebooks describe the TPS table as ferrite finish. The column `Texp` is the response. The chemistry-only model uses C, Si, Mn, Cr, Mo, Ni, Al, Cu and ppmB. The process model adds the archived `Pa` descriptor and the natural logarithm of the positive cooling rate `Rc`. It assumes both process predictors are available before prediction. Values and errors are reported in archived units. The repository does not establish a complete data dictionary, measurement protocol or independent specimen identifiers beyond the steel labels.

## Methods

- **Prediction.** The training mean and ordinary least squares (OLS) are baselines. Ridge, lasso and elastic net add L2, L1 and mixed penalties, respectively. Interaction ridge adds all distinct pairwise products while retaining main effects. Principal component regression (PCR) regresses temperature on components of standardized predictors. Partial least squares (PLS) uses the temperature response to construct latent predictor scores.
- **Validation.** Each table and predictor scenario is evaluated separately. Five outer group folds assign all rows of each normalized steel ID to one held-out fold. Four inner group folds tune regularization and component count by RMSE, refitting transformations on each training partition. Out-of-fold MAE, RMSE and R² pool rows across outer folds, giving steels with more observations more influence.
- **Interaction analysis.** An exploratory OLS model adds a C × Mn term to the process predictors. The estimated conditional carbon slope at manganese value (m) is `β_C + m × β_C×Mn`. The figure uses steel-clustered covariance for pointwise 95% intervals between the observed 5th and 95th manganese percentiles. These intervals describe an archived-data association under the fitted model. They do not establish a causal effect or provide simultaneous coverage.

## Newly calculated results

The generated [metrics and figures](docs/results/) come from the modern workflow. Ferrite-start OLS RMSE decreased from **30.16** with chemistry alone to **23.62** with process variables. For TPS it decreased from **30.59** to **22.87**. These are internal held-out-steel estimates from the archived tables. Similar model scores and the lack of external validation limit model-ranking and transfer claims.

![Ferrite-start process PLS predictions and residuals for held-out steels](docs/results/held_out_pls.png)

![Exploratory conditional carbon slope across manganese](docs/results/start_carbon_slope.png)

### Uncertainty in held-out regression errors

The workflow resamples complete normalized steel groups with replacement (5,000 replicates, seed 42) and recomputes row-weighted MAE and RMSE. The 2.5th and 97.5th percentiles form pointwise 95% intervals. Each replicate uses the same groups for every model, so the paired RMSE differences against OLS retain within-steel and within-comparison dependence. Models and predictions stay fixed across replicates. These intervals describe uncertainty from the composition of the evaluated steels, conditional on the fitted folds. They exclude model refitting and tuning variability, depend on the archived steel IDs approximating independent groups, and are neither simultaneous comparisons nor prediction intervals.

For the ferrite-start process model, OLS RMSE was **23.62** (95% interval **21.56–26.03**). See the [uncertainty table](docs/results/start_process_uncertainty.csv).

## Reproduce

Run from the repository root with Python 3.12. The workflow reads the archived files in place and writes figures, metrics and row-level out-of-fold predictions to `results/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m steel_research.workflow --output results
python -m pytest -q
```

The [reproduction notebook](notebooks/reproduce.ipynb) calls the same workflow. To run it interactively, open it in a Jupyter frontend with an `ipykernel` using the environment above. The tracked result snapshots omit row-level predictions. The CLI regenerates them locally.

## Repository guide

| Path | Contents |
| --- | --- |
| `steel_research/` | Validated data loader, grouped evaluation, interaction inference, cluster bootstrap and plotting |
| `notebooks/` | Executable reproduction notebook |
| `tests/` | Data, fold isolation and interaction checks |
| `FERRITE/`, `PCA-PLS-CCA/` | Historical notebooks, saved outputs and datasets |
| `docs/` | Audit, data provenance review and result snapshots |

The historical CCA analyses paired rows by position after truncation. A verified observation key is required before rerunning CCA. See the [modernization audit](docs/audit.md) and [historical inventory](docs/historical-inventory.md) for compatibility issues, other deferred analyses, data fingerprints and licensing findings.

## AI-assisted modernization

AI assistance was used to refactor historical analyses into the current Python workflow and to draft tests and documentation. The archived notebooks and data preserve the original research record. The repository identifies results calculated by the modern workflow.
