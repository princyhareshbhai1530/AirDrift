"""H2-B2 cell matching yields identical station x month x 6-hour-block composition; reporting never
invents numbers."""
from __future__ import annotations

import pandas as pd

from src.experiments_h2 import b2_cell_quota, draw_cells
from src.reporting import render_methods


def test_b2_samples_have_identical_cell_counts(real_table):
    e = real_table[real_table["ok_primary"] & (real_table["partition"] == "development")]
    older = e[(e.target_time >= "2013-03-01") & (e.target_time < "2014-03-01")]
    newer = e[(e.target_time >= "2015-01-01") & (e.target_time < "2015-12-30 23:00")]
    cells = ["station", "month", "block6h"]
    q = b2_cell_quota({"older": older, "newer": newer}, cells, 35)
    assert len(q) == 576 and (q["quota"] <= 35).all()
    oi = draw_cells(older, cells, q["quota"], seed=7)
    ni = draw_cells(newer, cells, q["quota"], seed=8)
    assert len(oi) == len(ni) == int(q["quota"].sum())
    co = e.loc[oi].groupby(cells).size().sort_index()
    cn = e.loc[ni].groupby(cells).size().sort_index()
    pd.testing.assert_series_equal(co, cn, check_names=False)
    assert (e.loc[oi, "target_time"] < "2014-03-01").all() and (e.loc[ni, "target_time"] >= "2015-01-01").all()
    assert (draw_cells(older, cells, q["quota"], seed=7) == oi).all()


def test_methods_draft_marks_missing_results_pending(tmp_cfg):
    from src.utils import PROJECT_ROOT
    tmp_cfg["_root"] = str(PROJECT_ROOT)  # template from the repo, results from an empty temp dir
    text, pending = render_methods(tmp_cfg)
    assert "[PENDING: results/REAL_UCI/data_audit.json]" in text
    assert "data_audit.json" in pending and "h1_selections.csv" in pending
