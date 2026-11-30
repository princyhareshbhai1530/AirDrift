"""Split/purge correctness, training-only preprocessing, and the locked-test guard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src import splits as S
from src.locked_test_guard import LockedTestAccessError, assert_test_access_allowed
from src.models import build_estimator
from tests.conftest import synthetic_raw, write_freeze

H = pd.Timedelta(hours=1)


def _no_overlap(df, split, hours):
    tr = df.loc[split.train_idx, "target_time"]
    assert len(np.intersect1d(split.train_idx, split.val_idx)) == 0
    for a, b in split.val_blocks:
        # every training target is > `hours` before the block start or >= hours after its end
        bad = (tr >= a - hours * H) & (tr < b + hours * H)
        assert not bad.any(), (a, b, int(bad.sum()))


@pytest.fixture(scope="module")
def dev(real_table):
    e = F.eligible(real_table, "primary")
    return e[e["partition"] == "development"]


def test_chronological_split_purge(dev, real_cfg):
    from src.utils import interval
    tr, va = interval(real_cfg["tuning"]["inner_train"]), interval(real_cfg["tuning"]["inner_validation"])
    sp = S.chronological_split(dev, tr, va, real_cfg["purge_hours"])
    _no_overlap(dev, sp, real_cfg["purge_hours"])
    assert sp.info["purged_rows"] > 0
    assert dev.loc[sp.train_idx, "target_time"].max() < va[0] - real_cfg["purge_hours"] * H + H


def test_protocol_c_all_training_precedes_validation(dev, real_cfg):
    pool = (pd.Timestamp("2013-03-01"), pd.Timestamp("2015-01-01") - 25 * H)
    sp = S.protocol_c_split(dev, pool, 4, 25)
    _no_overlap(dev, sp, 25)
    assert dev.loc[sp.train_idx, "target_time"].max() < sp.info["val_start"]
    assert dev.loc[sp.val_idx, "target_time"].max() < pool[1]


def test_protocol_r_purges_both_sides_and_uses_complete_weeks(dev):
    pool = (pd.Timestamp("2013-03-01"), pd.Timestamp("2015-01-01") - 25 * H)
    sp = S.protocol_r_split(dev, pool, 4, 25, seed=11)
    _no_overlap(dev, sp, 25)
    for a, b in sp.val_blocks:
        assert a.weekday() == 0 and a == a.normalize() and b - a == pd.Timedelta(days=7)
    # training may include dates later than a validation week (historical interpolation)
    assert dev.loc[sp.train_idx, "target_time"].max() > min(a for a, _ in sp.val_blocks)
    sp2 = S.protocol_r_split(dev, pool, 4, 25, seed=11)
    assert np.array_equal(sp.val_idx, sp2.val_idx)  # fixed seed => identical weeks


def test_purge_same_calendar_times_all_stations(dev):
    start = pd.Timestamp("2015-07-01")
    m = S.purge_before_mask(dev, start, 25)
    times = dev.loc[m].groupby("station")["target_time"].agg(["min", "max"])
    assert times["min"].min() >= start - 25 * H and times["max"].max() < start
    assert dev.loc[m, "station"].nunique() == 12


def test_nested_subsets_are_nested():
    idx = np.arange(1000)
    subs = S.nested_subsets(idx, [10, 50, 200], seed=3)
    assert set(subs[10]) <= set(subs[50]) <= set(subs[200])


def test_pipeline_statistics_come_from_training_rows_only(dev, real_cfg):
    tr_df = dev[(dev.target_time < pd.Timestamp("2014-01-01"))].sample(3000, random_state=1)
    other = dev[(dev.target_time >= pd.Timestamp("2015-01-01"))]
    cols = F.feature_columns(real_cfg, "primary")["numeric"]
    st_med = tr_df.groupby("station")[cols].median()
    imputed = tr_df[cols].copy()
    for c in cols:
        imputed[c] = imputed[c].fillna(tr_df["station"].map(st_med[c])).fillna(tr_df[c].median())
    for model, params in (("ridge", {"alpha": 1.0}), ("knn", {"n_neighbors": 5, "weights": "uniform"})):
        est = build_estimator(real_cfg, "primary", model, params).fit(tr_df, tr_df["y"])
        imp = est.named_steps["impute"]
        pd.testing.assert_frame_equal(imp.station_medians_, st_med)          # per-station TRAINING medians
        scale = est.named_steps["pre"].named_transformers_["num"]
        assert np.allclose(scale.mean_, imputed.mean().to_numpy())          # TRAINING means
        assert not np.allclose(scale.mean_, other[cols].mean().to_numpy())


def test_station_median_imputer_fills_from_same_station():
    from src.models import StationMedianImputer
    tr = pd.DataFrame({"station": ["A", "A", "B", "B"], "x": [1.0, 3.0, 10.0, 30.0]})
    te = pd.DataFrame({"station": ["A", "B", "C"], "x": [np.nan, np.nan, np.nan]})
    out = StationMedianImputer(columns=["x"]).fit(tr).transform(te)
    assert out["x"].tolist() == [2.0, 20.0, 6.5]  # C unseen -> global training median


def test_wind_direction_encoded_as_compass_angle(real_table):
    r = real_table.dropna(subset=["wd__t0"]).sample(500, random_state=3)
    ang = np.deg2rad(r["wd__t0"].map(F.COMPASS_DEG).astype(float))
    assert np.allclose(r["wd_sin__t0"], np.sin(ang)) and np.allclose(r["wd_cos__t0"], np.cos(ang))
    north = real_table[real_table["wd__t0"] == "N"].iloc[0]
    assert abs(north["wd_sin__t0"]) < 1e-12 and abs(north["wd_cos__t0"] - 1) < 1e-12


def test_usable_rows_need_target_and_all_pm25_inputs(real_table, real_cfg):
    for setting in ("primary", "strict_latency"):
        cols = F.feature_columns(real_cfg, setting)
        ok = real_table[F.eligibility_col(setting)]
        assert real_table.loc[ok, ["y", *cols["required_pm25"]]].notna().all().all()
        assert not (real_table.loc[~ok, ["y", *cols["required_pm25"]]].notna().all(axis=1)).any()


def test_station_balanced_sample_exact_and_balanced(dev):
    idx = S.station_balanced_idx(dev, dev.index.to_numpy(), 28000, seed=0)
    assert len(idx) == 28000 and len(set(idx)) == 28000
    counts = dev.loc[idx, "station"].value_counts()
    assert counts.max() - counts.min() <= 1
    assert np.array_equal(idx, S.station_balanced_idx(dev, dev.index.to_numpy(), 28000, seed=0))


def test_tie_break_prefers_simpler_setting():
    from src.models import select_best
    d = pd.DataFrame({"model": ["ridge", "ridge", "tree", "tree", "knn", "knn"],
                      "params": ['{"alpha": 0.01}', '{"alpha": 10}',
                                 '{"max_depth": 18, "min_samples_leaf": 20}', '{"max_depth": 6, "min_samples_leaf": 80}',
                                 '{"n_neighbors": 5, "weights": "distance"}', '{"n_neighbors": 50, "weights": "uniform"}'],
                      "mae": [1.0] * 6})
    for m, want in (("ridge", 1), ("tree", 3), ("knn", 5)):
        sub = d[d.model == m]
        assert select_best(sub, "mae") == want
    assert select_best(d.assign(mae=[2, 2, 1.5, 1.5, 3, 3]), "mae") == 3  # lower score always wins first


def test_persistence_predicts_current_pm25(dev, real_cfg):
    s = dev.sample(500, random_state=2)
    p = build_estimator(real_cfg, "primary", "persistence", {}).fit(s).predict(s)
    assert np.array_equal(p, s["PM2.5__t0"].to_numpy(float))
    p2 = build_estimator(real_cfg, "strict_latency", "persistence", {}).fit(s).predict(s.dropna(subset=["PM2.5__t-1"]))
    assert np.array_equal(p2, s.dropna(subset=["PM2.5__t-1"])["PM2.5__t-1"].to_numpy(float))


# ---------------------------------------------------------------- locked-test guard
def test_guard_raises_without_freeze(tmp_cfg):
    with pytest.raises(LockedTestAccessError):
        assert_test_access_allowed(F.path(tmp_cfg, "freeze_file"), final_test=True)


def test_guard_raises_with_partial_signature(tmp_cfg):
    fp = F.path(tmp_cfg, "freeze_file")
    write_freeze(fp, ["Princy"])
    with pytest.raises(LockedTestAccessError):
        assert_test_access_allowed(fp, final_test=True)
    write_freeze(fp, [])
    with pytest.raises(LockedTestAccessError):
        assert_test_access_allowed(fp, final_test=True)


def test_guard_raises_without_final_test_flag_even_if_signed(tmp_cfg):
    fp = F.path(tmp_cfg, "freeze_file")
    write_freeze(fp, ["Princy", "Vagdevi"])
    with pytest.raises(LockedTestAccessError):
        assert_test_access_allowed(fp, final_test=False)
    assert_test_access_allowed(fp, final_test=True)  # both conditions met -> allowed


def test_guard_on_malformed_freeze(tmp_cfg):
    fp = F.path(tmp_cfg, "freeze_file")
    fp.write_text("{not json", encoding="utf-8")
    with pytest.raises(LockedTestAccessError):
        assert_test_access_allowed(fp, final_test=True)


def test_test_table_and_raw_loader_are_guarded(tmp_cfg):
    with pytest.raises(LockedTestAccessError):
        F.build_test_table(tmp_cfg, final_test=True)
    with pytest.raises(LockedTestAccessError):
        F.load_raw(tmp_cfg, include_test=True, final_test=False)


def test_real_freeze_is_not_signed_yet(real_cfg):
    """The repository's real freeze must not be signed by code; this keeps the locked test closed."""
    from src.locked_test_guard import freeze_status
    ok, _ = freeze_status(F.path(real_cfg, "freeze_file"))
    if ok:
        pytest.skip("freeze has been signed by the team")
    with pytest.raises(LockedTestAccessError):
        F.build_test_table(real_cfg, final_test=True)


def test_default_raw_loader_excludes_test_period(real_cfg):
    if not F.station_files(real_cfg):
        pytest.skip("raw data not downloaded")
    raw = F.load_raw(real_cfg)
    assert raw["time"].max() < pd.Timestamp(real_cfg["partitions"]["locked_test"][0])
