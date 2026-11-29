from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from steel_research.data import CHEMISTRY, load_cct
from steel_research.evaluation import ModelSpec, evaluate


def test_rate_and_steel_normalization(tmp_path: Path) -> None:
    path = tmp_path / "test.csv"
    row = {name: 0.0 for name in CHEMISTRY}
    pd.DataFrame([dict(row, Steel="Ga01 ", Pa=1000, Rc=2, Texp=700)]).to_csv(path, index=False)
    data = load_cct(path)
    assert data.at[0, "Steel"] == "GA01"
    assert data.at[0, "lnRc"] == pytest.approx(np.log(2))
    data.assign(lnRc=0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="disagrees"):
        load_cct(path)
    data.assign(Rc=0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="positive"):
        load_cct(path)


def test_grouped_predictions_use_only_training_data() -> None:
    data = pd.DataFrame({"Steel": np.repeat(list("ABCDE"), 2),
                         "C": np.arange(10), "Texp": np.arange(10) * 10})
    scores, predictions = evaluate(data, ("C",), {"mean": ModelSpec(DummyRegressor())})
    assert predictions.groupby("Steel")["fold"].nunique().eq(1).all()
    for _, held_out in predictions.groupby("fold"):
        training_target = data.loc[~data["Steel"].isin(held_out["Steel"]), "Texp"]
        np.testing.assert_allclose(held_out["mean"], training_target.mean())
    assert np.isfinite(scores.to_numpy()).all()
