import numpy as np

from steel_research.data import load_cct
from steel_research.interactions import carbon_slope
from steel_research.workflow import TABLES


def test_archived_tables() -> None:
    assert load_cct(TABLES["start"]).shape == (1272, 14)
    assert load_cct(TABLES["TPS"]).shape == (860, 14)


def test_interaction_intervals() -> None:
    slopes = carbon_slope(load_cct(TABLES["start"]))
    assert np.isfinite(slopes.to_numpy()).all()
    assert slopes["slope"].between(slopes["lower_95"], slopes["upper_95"]).all()
