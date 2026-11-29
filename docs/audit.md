# Modernization audit

Original work by David Kofi Peprah. The baseline is commit `8c45fac`. The [inventory](historical-inventory.md) includes all 27 historical notebooks and checkpoints. They retain their original cells and saved outputs.

| Historical issue | Modern treatment |
| --- | --- |
| Scaling and model selection could use the full table or repeatedly inspect the test set | Pipeline transforms fit on training data and model selection uses a separate inner group CV loop |
| Row splits could place the same steel on both sides | Group labels normalize case and whitespace before any split |
| Positional ferrite/TPS pairing for CCA | Only 68 of the 860 row positions have the same case-normalized steel label after truncation. The tables share 237 labels, often with multiple measurements. CCA and the subsequent clustering are deferred until specimen and condition pairing is validated |
| Hand-written RMSE depended on global lasso predictions and the current alpha | Score each model from aligned out-of-fold observations and predictions with standard metric functions |
| Deprecated KMeans keywords, pandas axis options and duplicated notebook imports | The executable workflows use supported APIs and scoped imports. Positional CCA and downstream KMeans are outside the executable analysis |
| Moderation samples and data-selected interaction terms were difficult to interpret | Refit an explicitly documented illustrative C × Mn model and report steel-clustered pointwise slope intervals |

The modern analysis covers temperature regression, interaction regularization, PCR, PLS and exploratory conditional slopes. Historical Johnson–Neyman significance regions, point-pair distance calculations, standalone lasso coefficient paths, CCA and clustering remain archival. The conditional slope figure is a new analysis. The group key is an archived label, and differences in label spelling beyond case and whitespace or shared experimental sources could affect group independence.

## Data ownership and attribution

Git history attributes the original repository to PeprahDavid. Byte hashes confirm that the table copies within this repository match and that the ferrite-start CSV is the same file used in MACHINE-LEARNING. The archive lacks a data-owner statement, a formal source citation, a full data dictionary and explicit redistribution terms for these tables. The historical lasso-path notebook contains a code example crediting Alexandre Gramfort and marking that snippet BSD 3-clause. Its notice applies to the example. The project has no new license grant for source code or data. The result snapshots contain aggregates and plots built from files already present in the archive.

## Verification

The CLI and automated tests ran with Python 3.12 and the versions in `requirements.txt`. The reproduction notebook was validated and its cells executed in-process with IPython. The managed environment denied sockets for a separate Jupyter kernel. Saved historical tracebacks and compatibility markers are catalogued in the inventory.
