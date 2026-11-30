"""AirDrift - distribution shift diagnostics (owner: Vagdevi).

Describes how pollution and weather change over time, so that model errors can
later be compared with these changes. It answers:
  * Does the same season look different in different years?
    (January-June of 2014, 2015 and 2016: same months, different years)
  * Do the two full years used in H2-B2 differ?
    (older: Mar 2013-Feb 2014, newer: Jan-Dec 2015)
  * How does monthly average PM2.5 move from March 2013 to June 2016?

Shift size is measured with the Wasserstein distance (the average amount each
value has to "move" to turn one distribution into the other), computed from
1,000 quantiles. It is also divided by the reference period's standard
deviation, so variables with different units can be compared.

The locked test period (July 2016 - February 2017) is EXCLUDED.

Usage (from the repository root):
    python -m src.distribution_shift      (ported into the shared pipeline: data come from the
                                           guarded loader in src/features.py; outputs go to
                                           results/REAL_UCI/)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write image files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import load_raw as _shared_load_raw
from .utils import load_config, results_dir


def load_raw(cfg: dict) -> pd.DataFrame:
    """Shared guarded loader (pre-test rows only), with Vagdevi's column name `timestamp`."""
    return _shared_load_raw(cfg).rename(columns={"time": "timestamp"})

VARIABLES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
TEST_START = pd.Timestamp("2016-07-01")

# Same calendar months in different years: removes the seasonal explanation.
SAME_SEASON = {
    "Jan-Jun 2014": ("2014-01-01", "2014-06-30 23:00"),
    "Jan-Jun 2015": ("2015-01-01", "2015-06-30 23:00"),
    "Jan-Jun 2016 (validation)": ("2016-01-01", "2016-06-30 23:00"),
}
# The two full years compared in H2-B2.
FULL_YEARS = {
    "older year (Mar 2013-Feb 2014)": ("2013-03-01", "2014-02-28 23:00"),
    "newer year (Jan-Dec 2015)": ("2015-01-01", "2015-12-31 23:00"),
}


def wasserstein(a: np.ndarray, b: np.ndarray, n_quantiles: int = 1000) -> float:
    """1-D Wasserstein distance approximated by matching quantiles."""
    q = (np.arange(n_quantiles) + 0.5) / n_quantiles
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def select(data: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    return data[(data["timestamp"] >= lo) & (data["timestamp"] <= hi)]


def describe_periods(data: pd.DataFrame, periods: dict, group: str) -> pd.DataFrame:
    rows = []
    for name, (lo, hi) in periods.items():
        part = select(data, lo, hi)
        for var in VARIABLES:
            x = part[var].dropna()
            row = {"comparison": group, "period": name, "variable": var, "n": len(x),
                   "mean": x.mean(), "median": x.median(),
                   "p10": x.quantile(0.10), "p90": x.quantile(0.90), "p99": x.quantile(0.99),
                   "std": x.std()}
            if var == "PM2.5":
                row["share_ge_150"] = (x >= 150).mean()
                row["share_ge_250"] = (x >= 250).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def compare_to_reference(data: pd.DataFrame, periods: dict, reference: str, group: str) -> pd.DataFrame:
    ref = select(data, *periods[reference])
    rows = []
    for name, (lo, hi) in periods.items():
        if name == reference:
            continue
        part = select(data, lo, hi)
        for var in VARIABLES:
            a, b = ref[var].dropna().to_numpy(), part[var].dropna().to_numpy()
            w = wasserstein(a, b)
            rows.append({"comparison": group, "reference": reference, "period": name,
                         "variable": var, "wasserstein": w,
                         "wasserstein_in_ref_std": w / a.std() if a.std() > 0 else np.nan,
                         "mean_difference": b.mean() - a.mean()})
    return pd.DataFrame(rows)


def plot_monthly_pm25(data: pd.DataFrame, path: Path) -> None:
    monthly = data.set_index("timestamp")["PM2.5"].resample("MS").agg(["mean", "median"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(monthly.index, monthly["mean"], marker="o", ms=3, label="monthly mean")
    ax.plot(monthly.index, monthly["median"], marker="s", ms=3, alpha=0.7, label="monthly median")
    for lo, hi, colour, label in [("2013-03-01", "2015-12-31", "#d4e5f2", "development"),
                                  ("2016-01-01", "2016-06-30", "#f7dccb", "validation")]:
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color=colour, alpha=0.5, label=label)
    ax.set(xlabel="month", ylabel="PM2.5 (µg/m³), all stations",
           title="Monthly PM2.5, March 2013 - June 2016 (locked test not shown)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_same_season_ecdf(data: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, (lo, hi) in SAME_SEASON.items():
        x = np.sort(select(data, lo, hi)["PM2.5"].dropna().to_numpy())
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=name)
    ax.axvline(150, color="grey", ls="--", lw=1)
    ax.text(155, 0.05, "150 = heavy", fontsize=8, color="grey")
    ax.set(xscale="log", xlabel="PM2.5 (µg/m³, log scale)", ylabel="share of hours at or below",
           title="Same months (Jan-Jun), different years")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heavy_share(stats: pd.DataFrame, path: Path) -> None:
    pm = stats[stats["variable"] == "PM2.5"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(pm["period"], 100 * pm["share_ge_150"], color="#0072B2")
    for i, v in enumerate(100 * pm["share_ge_150"]):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set(ylabel="% of hours with PM2.5 >= 150", title="Share of heavily polluted hours")
    ax.tick_params(axis="x", labelsize=8, rotation=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AirDrift distribution shift diagnostics")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    args.out_dir = results_dir(cfg)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = load_raw(cfg)
    data = data[data["timestamp"] < TEST_START]          # keep the test locked

    stats = pd.concat([describe_periods(data, SAME_SEASON, "same season"),
                       describe_periods(data, FULL_YEARS, "H2-B2 full years")], ignore_index=True)
    shift = pd.concat([
        compare_to_reference(data, SAME_SEASON, "Jan-Jun 2016 (validation)", "same season"),
        compare_to_reference(data, FULL_YEARS, "older year (Mar 2013-Feb 2014)", "H2-B2 full years"),
    ], ignore_index=True)

    stats.round(4).to_csv(args.out_dir / "shift_summary_stats.csv", index=False)
    shift.round(4).to_csv(args.out_dir / "shift_wasserstein.csv", index=False)
    plot_monthly_pm25(data, fig_dir / "shift_pm25_monthly.png")
    plot_same_season_ecdf(data, fig_dir / "shift_pm25_same_season_ecdf.png")
    plot_heavy_share(stats, fig_dir / "shift_heavy_share.png")

    pd.set_option("display.width", 200)
    pm = stats[stats["variable"] == "PM2.5"]
    print("\n=== PM2.5 by period ===")
    print(pm[["comparison", "period", "n", "mean", "median", "p90", "p99",
              "share_ge_150", "share_ge_250"]].round(3).to_string(index=False))
    print("\n=== Shift relative to the reference period (in reference standard deviations) ===")
    table = shift.pivot_table(index="variable", columns="period",
                              values="wasserstein_in_ref_std").round(3)
    print(table.loc[VARIABLES].to_string())
    print(f"\nSaved 2 CSV files to {args.out_dir.resolve()} and 3 figures to {fig_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
