"""matplotlib is optional (infer-ci[plot]): importing infer_ci must not need it,
and plot=True without it must say how to install it."""
import subprocess
import sys

import numpy as np
import pytest

from infer_ci import mae


def test_import_does_not_load_matplotlib():
    code = "import sys, infer_ci; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_plot_without_matplotlib_explains_the_extra(monkeypatch):
    # None in sys.modules makes "import matplotlib.pyplot" raise ImportError.
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=30)
    y_pred = y_true + rng.normal(scale=0.1, size=30)
    with pytest.raises(ImportError, match=r'pip install "infer-ci\[plot\]"'):
        mae(y_true, y_pred, method="bootstrap_percentile", n_resamples=50, plot=True)
