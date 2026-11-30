"""Guard protecting the locked test period (Jul 2016 - Feb 2017).

Any code path that would load test-period rows must call `assert_test_access_allowed`.
Access is allowed only if ALL of the following hold:
  1. configs/experiment_freeze.json exists and parses as JSON;
  2. its "signed_off_by" list contains both "Princy" and "Vagdevi";
  3. the caller passes final_test=True (set only by `--final-test` on the command line).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REQUIRED_SIGNERS = ("Princy", "Vagdevi")


class LockedTestAccessError(PermissionError):
    """Raised when locked-test rows are requested without a signed freeze and --final-test."""


def freeze_status(freeze_path: Path) -> tuple[bool, str]:
    if not Path(freeze_path).exists():
        return False, f"freeze file not found: {freeze_path}"
    try:
        with open(freeze_path, "r", encoding="utf-8") as fh:
            freeze = json.load(fh)
    except Exception as exc:  # malformed file counts as unsigned
        return False, f"freeze file unreadable: {exc}"
    signers = freeze.get("signed_off_by") or []
    if not isinstance(signers, list):
        return False, "signed_off_by must be a list"
    missing = [s for s in REQUIRED_SIGNERS if s not in signers]
    if missing:
        return False, f"freeze file not signed by: {missing}"
    return True, "signed"


def assert_test_access_allowed(freeze_path: Path, final_test: bool) -> None:
    ok, why = freeze_status(freeze_path)
    if not final_test:
        raise LockedTestAccessError(
            "Locked-test rows requested without --final-test. The locked test (Jul 2016-Feb 2017) "
            f"may only be opened by `python -m src.final_test --final-test` ({why}).")
    if not ok:
        raise LockedTestAccessError(
            f"Locked-test access refused: {why}. Create configs/experiment_freeze.json from the "
            "template and have both Princy and Vagdevi add their names to signed_off_by.")


def test_start(cfg: dict) -> pd.Timestamp:
    return pd.Timestamp(cfg["partitions"]["locked_test"][0])


def guard_frame(df: pd.DataFrame, time_col: str, cfg: dict, freeze_path: Path, final_test: bool) -> None:
    """Raise if df contains any locked-test timestamps and access is not allowed."""
    if len(df) and (pd.to_datetime(df[time_col]) >= test_start(cfg)).any():
        assert_test_access_allowed(freeze_path, final_test)
