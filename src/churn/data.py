"""Loading renewal data and building (X, dP, y), where y = 1 means the policy
churned (was not renewed).

The column names are parameters so the same pipeline works on any portfolio;
the defaults match ``eudirectlapse`` from the R package CASdatasets.

Leakage rule (see APPROACH.md): the price change dP must not be recoverable
from X. X may contain at most one premium *level* (prem_last by default) and
never the new premium (prem_final), or anything computed from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "eudirectlapse.rda"

EUDIRECT_NUMERIC = [
    "polholder_age",
    "policy_age",
    "policy_nbcontract",
    "vehicl_age",
    "vehicl_agepurchase",
    "vehicl_powerkw",  # parsed from its "100 kW" / "125-300 kW" bands
]
EUDIRECT_CATEGORICAL = [
    "polholder_BMCevol",
    "polholder_diffdriver",
    "polholder_gender",
    "polholder_job",
    "policy_caruse",
    "prem_freqperyear",
    "vehicl_garage",
    "vehicl_region",
]


@dataclass
class ChurnData:
    """Model inputs. ``X`` holds features only: no dP, no prem_final."""

    X: pd.DataFrame
    dP: np.ndarray
    y: np.ndarray
    # Kept out of X: needed for diagnostics, debiasing and profit calculations.
    extra: pd.DataFrame = field(repr=False)

    def __len__(self) -> int:
        return len(self.y)


def load_eudirectlapse(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Read the raw ``eudirectlapse`` table from the .rda exported from R:

        data(eudirectlapse, package = "CASdatasets")
        save(eudirectlapse, file = "data/raw/eudirectlapse.rda")
    """
    import pyreadr

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Export it from R with:\n"
            '  data(eudirectlapse, package = "CASdatasets")\n'
            f'  save(eudirectlapse, file = "{path}")'
        )
    return pyreadr.read_r(str(path))["eudirectlapse"]


def parse_power_band(s: pd.Series) -> pd.Series:
    """'100 kW' -> 100, '125-300 kW' -> 212.5 (midpoint of a range)."""

    def one(v: str) -> float:
        nums = [float(p) for p in str(v).replace("kW", "").strip().split("-")]
        return float(np.mean(nums))

    return s.astype(str).map(one)


def check_no_leakage(feature_cols, forbidden) -> None:
    """Raise if any forbidden column (new premium, dP, ...) is used as a feature."""
    bad = sorted(set(feature_cols) & set(forbidden))
    if bad:
        raise ValueError(
            f"Columns {bad} would let the model recover dP from X and break "
            "monotonicity. Keep them out of the features."
        )


def prepare(
    df: pd.DataFrame,
    *,
    target: str = "lapse",  # eudirectlapse's name for the 0/1 churn indicator
    prem_last: str = "prem_last",
    prem_final: str = "prem_final",
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    extra_cols: tuple[str, ...] = ("prem_last", "prem_final", "prem_market", "prem_pure"),
    include_log_prem_last: bool = True,
    one_hot: bool = True,
) -> ChurnData:
    """Build (X, dP, y) from a renewal table.

    dP = prem_final / prem_last - 1. With ``one_hot=False``, categorical
    columns stay pandas categoricals (for LightGBM); otherwise they are
    one-hot encoded with the first level dropped (for the GLM and network).
    """
    numeric = list(EUDIRECT_NUMERIC if numeric is None else numeric)
    categorical = list(EUDIRECT_CATEGORICAL if categorical is None else categorical)
    check_no_leakage(numeric + categorical, forbidden=[prem_final, target, "dP"])

    if (df[prem_last] <= 0).any():
        raise ValueError(f"{prem_last} must be positive to compute a relative price change.")
    dP = (df[prem_final] / df[prem_last] - 1.0).to_numpy(dtype=np.float64)
    y = df[target].to_numpy(dtype=np.int64)

    X = pd.DataFrame(index=df.index)
    for c in numeric:
        X[c] = parse_power_band(df[c]) if c == "vehicl_powerkw" else df[c].astype(np.float64)
    if include_log_prem_last:
        X["log_prem_last"] = np.log(df[prem_last].astype(np.float64))
    for c in categorical:
        X[c] = df[c].astype("category")
    if one_hot and categorical:
        X = pd.get_dummies(X, columns=categorical, drop_first=True, dtype=np.float64)

    extra = df[[c for c in extra_cols if c in df.columns]].copy()
    if prem_final in extra and "prem_market" in extra:
        extra["market_ratio"] = extra[prem_final] / extra["prem_market"]

    return ChurnData(X=X.reset_index(drop=True), dP=dP, y=y, extra=extra.reset_index(drop=True))
