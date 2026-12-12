import numpy as np
import pandas as pd
import pytest

from lapse.data import DEFAULT_RAW_PATH, check_no_leakage, parse_power_band, prepare


def _toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lapse": [0, 1, 0],
            "age": [30, 45, 60],
            "region": pd.Categorical(["a", "b", "a"]),
            "prem_last": [100.0, 200.0, 400.0],
            "prem_final": [110.0, 200.0, 300.0],
            "prem_market": [100.0, 250.0, 300.0],
        }
    )


def test_dP_and_shapes():
    d = prepare(_toy(), numeric=["age"], categorical=["region"])
    np.testing.assert_allclose(d.dP, [0.10, 0.0, -0.25])
    np.testing.assert_array_equal(d.y, [0, 1, 0])
    assert list(d.X.columns) == ["age", "log_prem_last", "region_b"]
    np.testing.assert_allclose(d.extra["market_ratio"], [1.10, 0.80, 1.0])


def test_prem_final_never_in_X():
    d = prepare(_toy(), numeric=["age"], categorical=["region"])
    assert not any("prem_final" in c for c in d.X.columns)
    with pytest.raises(ValueError, match="recover dP"):
        prepare(_toy(), numeric=["age", "prem_final"], categorical=[])


def test_check_no_leakage():
    check_no_leakage(["age", "prem_last"], forbidden=["prem_final"])
    with pytest.raises(ValueError):
        check_no_leakage(["dP"], forbidden=["dP"])


def test_parse_power_band():
    s = pd.Series(["100 kW", "125-300 kW", "25-50 kW"])
    np.testing.assert_allclose(parse_power_band(s), [100.0, 212.5, 37.5])


@pytest.mark.skipif(not DEFAULT_RAW_PATH.exists(), reason="eudirectlapse.rda not exported")
def test_eudirectlapse_loads():
    from lapse.data import load_eudirectlapse

    d = prepare(load_eudirectlapse())
    assert len(d) == 23_060
    assert np.isfinite(d.X.to_numpy()).all()
    assert 0.10 < d.y.mean() < 0.15
