"""Split generators and purge rules. All splits use the TARGET timestamp.

Purge rule (docs/DECISIONS.md D2): for an evaluation block with target times [S, E),
training rows with target in [S - h, S) are removed, and for blocks held out *inside*
history (training also after the block) rows with target in [E, E + h) are removed.
Purges are calendar-time rules, so they apply to all stations at the same times.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
WEEK = pd.Timedelta(days=7)


def in_interval(df: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp, col: str = "target_time") -> pd.Series:
    return (df[col] >= a) & (df[col] < b)


def purge_before_mask(df: pd.DataFrame, start: pd.Timestamp, hours: int, col: str = "target_time") -> pd.Series:
    """True for rows that must be purged because their target is within `hours` before `start`."""
    return (df[col] >= start - hours * HOUR) & (df[col] < start)


def purge_after_mask(df: pd.DataFrame, end: pd.Timestamp, hours: int, col: str = "target_time") -> pd.Series:
    """True for rows with target in [end, end + hours) (block end `end` is exclusive)."""
    return (df[col] >= end) & (df[col] < end + hours * HOUR)


def purge_around_blocks_mask(df: pd.DataFrame, blocks: list[tuple[pd.Timestamp, pd.Timestamp]],
                             hours: int, col: str = "target_time") -> pd.Series:
    m = pd.Series(False, index=df.index)
    for a, b in blocks:
        m |= purge_before_mask(df, a, hours, col) | purge_after_mask(df, b, hours, col)
    return m


@dataclass
class Split:
    """Index-based split with an audit trail."""
    train_idx: np.ndarray
    val_idx: np.ndarray
    val_blocks: list[tuple[pd.Timestamp, pd.Timestamp]]
    info: dict = field(default_factory=dict)


def chronological_split(df: pd.DataFrame, train: tuple, val: tuple, hours: int) -> Split:
    """Train on [train), validate on [val); purge training rows within `hours` before val start
    (and after val end if any training row lies after the validation block)."""
    tr = in_interval(df, *train)
    va = in_interval(df, *val)
    p = tr & purge_around_blocks_mask(df, [val], hours)
    return Split(df.index[tr & ~p].to_numpy(), df.index[va].to_numpy(), [val],
                 {"purged_rows": int(p.sum()), "train_rows_before_purge": int(tr.sum())})


def complete_weeks(pool_start: pd.Timestamp, pool_end: pd.Timestamp) -> list[pd.Timestamp]:
    """Start (Monday 00:00) of every complete Mon-Sun calendar week of TARGET times inside
    [pool_start, pool_end)."""
    first = pool_start.normalize() + pd.Timedelta(days=(7 - pool_start.weekday()) % 7)
    if first < pool_start:
        first += WEEK
    out = []
    w = first
    while w + WEEK <= pool_end:
        out.append(w)
        w += WEEK
    return out


def protocol_c_split(df: pd.DataFrame, pool: tuple, n_weeks: int, hours: int,
                     week_range: tuple | None = None) -> Split:
    """Protocol C: hold out the latest n complete calendar weeks inside `week_range` (default:
    the pool; H1 uses [first target, origin) as in docs/h1_spec.md). Validation rows are the pool
    rows inside those weeks; training = pool rows before the first validation week minus the purge.
    purged_rows = pool rows that are neither training nor validation."""
    weeks = complete_weeks(*(week_range or pool))
    if len(weeks) < n_weeks + 1:
        raise ValueError("not enough complete weeks for protocol C")
    vs, ve = weeks[-n_weeks], weeks[-1] + WEEK
    inpool = in_interval(df, *pool)
    va = in_interval(df, vs, ve) & inpool
    tr = inpool & (df["target_time"] < vs - hours * HOUR)
    return Split(df.index[tr].to_numpy(), df.index[va].to_numpy(), [(vs, ve)],
                 {"protocol": "C", "val_start": vs, "val_end": ve,
                  "val_weeks": weeks[-n_weeks:], "purged_rows": int((inpool & ~va & ~tr).sum())})


def protocol_r_split(df: pd.DataFrame, pool: tuple, n_weeks: int, hours: int, seed: int,
                     week_range: tuple | None = None) -> Split:
    """Protocol R: hold out n complete calendar weeks drawn with numpy default_rng(seed) from all
    complete weeks in `week_range`; training = remaining pool rows (may be later than validation
    weeks) minus purges of `hours` before and after every validation week."""
    weeks = complete_weeks(*(week_range or pool))
    if len(weeks) < n_weeks + 1:
        raise ValueError("not enough complete weeks for protocol R")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(weeks), size=n_weeks, replace=False).tolist())
    blocks = [(weeks[i], weeks[i] + WEEK) for i in chosen]
    inpool = in_interval(df, *pool)
    va = pd.Series(False, index=df.index)
    for a, b in blocks:
        va |= in_interval(df, a, b)
    va &= inpool
    tr = inpool & ~purge_around_blocks_mask(df, blocks, hours) & ~va
    return Split(df.index[tr].to_numpy(), df.index[va].to_numpy(), blocks,
                 {"protocol": "R", "val_weeks": [a for a, _ in blocks],
                  "purged_rows": int((inpool & ~va & ~tr).sum())})


def station_balanced_idx(df: pd.DataFrame, idx: np.ndarray, n: int | None, seed: int,
                         station_col: str = "station") -> np.ndarray:
    """Seeded sample of exactly n rows from `idx`, as equal as possible across stations
    (n // S each, the remainder spread over randomly ordered stations; a station short of its
    quota gives all its rows and the shortfall is redistributed). n=None -> all rows."""
    idx = np.asarray(idx)
    if n is None or n >= len(idx):
        return np.sort(idx)
    rng = np.random.default_rng(seed)
    st = df.loc[idx, station_col].to_numpy()
    groups = {s: idx[st == s] for s in sorted(set(st))}
    order = list(groups)
    rng.shuffle(order)
    quota = {s: n // len(order) for s in order}
    for s in order[: n - sum(quota.values())]:
        quota[s] += 1
    while True:  # redistribute shortfalls
        short = {s: quota[s] - len(groups[s]) for s in order if quota[s] > len(groups[s])}
        if not short:
            break
        extra = sum(short.values())
        for s in short:
            quota[s] = len(groups[s])
        room = [s for s in order if quota[s] < len(groups[s])]
        for i in range(extra):
            quota[room[i % len(room)]] += 1
    out = [rng.choice(groups[s], size=quota[s], replace=False) for s in order]
    return np.sort(np.concatenate(out))


def sample_idx(idx: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Seeded sample without replacement (all rows if n is None or >= len)."""
    idx = np.asarray(idx)
    if n is None or n >= len(idx):
        return np.sort(idx)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=n, replace=False))


def nested_subsets(idx: np.ndarray, sizes: list[int], seed: int) -> dict[int, np.ndarray]:
    """Draw the largest subset, then each smaller one as a prefix of a random permutation of it,
    so subsets are nested (5k within 20k within ...)."""
    rng = np.random.default_rng(seed)
    big = max(sizes)
    if big > len(idx):
        raise ValueError(f"requested {big} rows but only {len(idx)} available")
    perm = rng.permutation(np.asarray(idx))[:big]
    return {s: np.sort(perm[:s]) for s in sorted(sizes)}
