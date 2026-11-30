"""Locked-test runner safety: refuses without signed freeze/flag, refuses reruns, rejects TODO freezes.
None of these tests opens real locked-test rows."""
from __future__ import annotations

import json

import pytest

from src import final_test as FT
from src.locked_test_guard import LockedTestAccessError
from src.utils import path, read_json
from tests.conftest import write_freeze


def test_runner_refuses_without_freeze(tmp_cfg):
    with pytest.raises(LockedTestAccessError):
        FT.run_final_test(tmp_cfg, final_test=True)


def test_runner_refuses_without_flag_even_if_signed(tmp_cfg):
    write_freeze(path(tmp_cfg, "freeze_file"), ["Princy", "Vagdevi"])
    with pytest.raises(LockedTestAccessError):
        FT.run_final_test(tmp_cfg, final_test=False)


def test_runner_rejects_signed_freeze_with_todo_values(tmp_cfg):
    doc = FT.freeze_document(tmp_cfg, selected=None, signed=["Princy", "Vagdevi"])
    path(tmp_cfg, "freeze_file").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not runnable"):
        FT.run_final_test(tmp_cfg, final_test=True)


def test_runner_rejects_config_change_after_freeze(tmp_cfg):
    sel = {"primary": {"persistence": {}}}
    doc = FT.freeze_document(tmp_cfg, selected=sel, signed=["Princy", "Vagdevi"])
    doc["training_window_rule"]["window_months"] = "full"
    doc["config_sha256"] = "0" * 64
    path(tmp_cfg, "freeze_file").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256"):
        FT.run_final_test(tmp_cfg, final_test=True)


def test_second_run_refused_and_override_logged(tmp_path):
    man, log = tmp_path / "final_test_manifest.json", tmp_path / "rerun.json"
    FT.check_rerun(man, log, None)  # first run allowed
    man.write_text(json.dumps({"utc_start": "x"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="already ran"):
        FT.check_rerun(man, log, None)
    FT.check_rerun(man, log, "corrupted output file, rerun approved by both")
    entries = read_json(log)
    assert len(entries) == 1 and entries[0]["reason"].startswith("corrupted")


def test_template_is_unsigned_and_complete(real_cfg):
    from pathlib import Path
    p = Path(real_cfg["_root"]) / "configs" / "experiment_freeze.template.json"
    t = read_json(p)
    assert t["signed_off_by"] == []
    for k in ("features", "split_rules", "model_grids", "final_models", "training_window_rule", "seeds",
              "metrics", "subgroups", "bootstrap", "sample_rows", "git_commit", "config_sha256"):
        assert k in t, k


def test_freeze_draft_is_runnable_but_unsigned(real_cfg):
    """The generated draft resolves every TODO (validate_freeze passes) yet stays locked: unsigned."""
    from pathlib import Path
    from src.locked_test_guard import freeze_status
    p = Path(real_cfg["_root"]) / "configs" / "experiment_freeze.draft.json"
    if not p.exists():
        pytest.skip("draft not generated")
    d = read_json(p)
    assert d["signed_off_by"] == []
    FT.validate_freeze(d, real_cfg)          # complete: no TODO left, config hash matches
    ok, _ = freeze_status(p)
    assert not ok                            # but the guard would refuse it
