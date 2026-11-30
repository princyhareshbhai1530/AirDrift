"""The post-freeze residual-target wrapper: fits the change and adds the persistence input back."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.exploratory import ResidualOnPersistence


def test_residual_wrapper_predicts_offset_plus_change():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"PM2.5__t0": rng.uniform(10, 200, 500), "x": rng.normal(size=500)})
    y = X["PM2.5__t0"] + 3.0 * X["x"] + 1.0            # change = 3x + 1
    m = ResidualOnPersistence(LinearRegression(), offset="PM2.5__t0").fit(X, y)
    assert np.allclose(m.base_.coef_, [0.0, 3.0], atol=1e-8) and np.isclose(m.base_.intercept_, 1.0)
    assert np.allclose(m.predict(X), y)
