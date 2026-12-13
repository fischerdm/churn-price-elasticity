"""Run work in a fresh Python process.

On Intel macOS, the pinned PyTorch build ships Intel's OpenMP runtime, which
clashes with the one LightGBM (and XGBoost) loads: the two must never be loaded
in the same process (it hangs or segfaults). Fitting each model in its own
process avoids that on every platform, with one code path.

LightGBM models import lightgbm only inside ``fit``/``predict``, so importing
their classes is safe anywhere; only fitting needs isolation.

Functions and arguments sent to a worker must be picklable: module-level
functions, classes and ``functools.partial`` work, lambdas do not.
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LazyFactory:
    """A picklable model factory that imports its class only when called.

    ``LazyFactory("churn.models.alpha_beta_net:AlphaBetaModel", {"max_epochs": 5})``

    A 'spawn' worker re-imports the parent's main script, so a script must not
    import PyTorch at module level; with lazy factories, each worker imports
    only the model it fits.
    """

    target: str  # "package.module:ClassName"
    kwargs: dict = field(default_factory=dict)

    def __call__(self):
        module, name = self.target.split(":")
        return getattr(importlib.import_module(module), name)(**self.kwargs)


def new_worker() -> ProcessPoolExecutor:
    """A single-process pool started with 'spawn', so it inherits no loaded libraries."""
    return ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))


def run_isolated(fn, /, *args, **kwargs):
    """Run ``fn(*args, **kwargs)`` in a fresh process and return its result.

    Exceptions raised in the worker (including failed assertions) are re-raised here.
    """
    with new_worker() as ex:
        return ex.submit(fn, *args, **kwargs).result()
