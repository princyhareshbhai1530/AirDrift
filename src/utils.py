"""Shared helpers: config loading, paths, seeding, timing, JSON/CSV output, git metadata."""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

log = logging.getLogger("airdrift")


def setup_logging(level: int = logging.INFO) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                            datefmt="%H:%M:%S")


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load YAML config; resolve relative paths against the project root."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = deep_update(cfg, overrides)
    root = Path(cfg.get("_root", PROJECT_ROOT))
    cfg["_root"] = str(root)
    cfg["_config_path"] = str(path)
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def path(cfg: dict, key: str) -> Path:
    """Absolute path for cfg['paths'][key]."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def results_dir(cfg: dict) -> Path:
    p = path(cfg, "results_dir")
    p.mkdir(parents=True, exist_ok=True)
    return p


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def interval(pair) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(pair[0]), pd.Timestamp(pair[1])


def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    return np.random.default_rng(seed)


def derived_seed(*parts: Any) -> int:
    """Deterministic seed from arbitrary parts (stable across runs/platforms)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


@contextlib.contextmanager
def timer() -> Iterator[dict]:
    rec: dict = {}
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        rec["seconds"] = time.perf_counter() - t0


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp, dt.datetime, dt.date)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(obj: Any, p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
        fh.write("\n")
    return p


def read_json(p: Path) -> Any:
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(df: pd.DataFrame, p: Path, **kw) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, **kw)
    return p


def git_commit_hash(root: str | Path | None = None) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root or PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover
        return None


def git_is_dirty(root: str | Path | None = None) -> bool | None:
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                             cwd=root or PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        return bool(out.stdout.strip())
    except Exception:  # pragma: no cover
        return None


def environment_info() -> dict:
    import sklearn
    import scipy
    import matplotlib
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "cpu_count": os.cpu_count(),
    }


def run_metadata(cfg: dict, step: str) -> dict:
    return {
        "step": step,
        "utc_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(cfg["_root"]),
        "git_dirty": git_is_dirty(cfg["_root"]),
        "config": cfg["_config_path"],
        "env": environment_info(),
    }


def season_of_month(month: pd.Series | np.ndarray, cfg: dict) -> pd.Series:
    lut = {m: s for s, months in cfg["seasons"].items() for m in months}
    return pd.Series(month).map(lut)


def pm25_category(y: pd.Series, cfg: dict) -> pd.Series:
    edges = list(cfg["pm25_categories"]["edges"]) + [np.inf]
    labels = cfg["pm25_categories"]["labels"]
    return pd.cut(y, bins=edges, labels=labels, right=False, include_lowest=True)


def append_experiment_log(cfg: dict, entries: list[dict]) -> None:
    """Append rows to docs/EXPERIMENT_LOG.md (one row per run/stage)."""
    p = path(cfg, "experiment_log")
    p.parent.mkdir(parents=True, exist_ok=True)
    header = ("| Run ID | UTC time | Step | Period | Model | Params | Seed(s) | Outputs | Note | Reviewer |\n"
              "|---|---|---|---|---|---|---|---|---|---|\n")
    if not p.exists():
        p.write_text("# AirDrift experiment log\n\nOne row per run/stage, appended automatically by the "
                     "pipeline. Per-candidate scores live in `results/REAL_UCI/tuning_log.csv` and the "
                     "experiment CSVs. `Reviewer` is left blank for Vagdevi.\n\n" + header, encoding="utf-8")
    text = p.read_text(encoding="utf-8")
    if "| Run ID |" not in text:
        text += "\n" + header
    rows = []
    for e in entries:
        cells = [str(e.get(k, "")).replace("|", "/").replace("\n", " ") for k in
                 ("run_id", "utc_time", "step", "period", "model", "params", "seeds", "outputs", "note")]
        rows.append("| " + " | ".join(cells) + " |  |\n")
    p.write_text(text + "".join(rows), encoding="utf-8")


def new_run_id(step: str) -> str:
    return f"{step}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
