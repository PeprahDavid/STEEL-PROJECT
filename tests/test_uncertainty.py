import pandas as pd
import pytest

from steel_research.uncertainty import bootstrap_errors


def test_bootstrap_resamples_whole_steels_and_pairs_models() -> None:
    data = pd.DataFrame({"Steel": ["A", "A", "B"], "observed": [0, 0, 0],
                         "OLS": [1, 3, 4], "Zero": [0, 0, 0]})
    result = bootstrap_errors(data, ["OLS", "Zero"], replicates=1000)
    assert result.loc["OLS", "RMSE_lower_95"] == pytest.approx(5 ** 0.5)
    assert result.loc["OLS", "RMSE_upper_95"] == 4
    assert result.loc["OLS", "Delta_RMSE_vs_OLS_lower_95"] == 0
    assert result.loc["Zero", "Delta_RMSE_vs_OLS_lower_95"] == -4
    pd.testing.assert_frame_equal(result, bootstrap_errors(data, ["OLS", "Zero"], replicates=1000))
