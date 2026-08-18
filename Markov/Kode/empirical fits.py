"""
empirical_fits.py
=================
Estimate the SMDP primitives from the CPH operational dataset.

Pipeline
--------
1. Load Trafik_KoebenhavnLufthavn.xlsx and restrict to Pier D events.
2. Build the arrival-event stream (one row per ARR with AIBT) and the
   turnaround-time sample (AOBT_DEP - AIBT_ARR matched on gate).
3. Fit:
     - lambda  : arrival rate, by MLE on inter-arrival times
     - mu_short: turnaround service rate for the short class
     - mu_long : turnaround service rate for the long class
     - alpha   : probability that an arrival is short class
4. Run a KS test on inter-arrivals against the fitted exponential.
5. Save a parameters.json the SMDP solver can import.
6. Produce three thesis-ready figures.

Notes
-----
- Median split on observed turnarounds defines short vs long. Within each
  class we MLE-fit an exponential rate (mu = 1 / mean).
- alpha is taken as the observed proportion of short-class flights.
- All times in minutes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path("Trafik_KøbenhavnLufthavn.xlsx")
OUT_DIR = Path("output")
FIG_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

PIER = "D"                # restrict to Pier D
N_GATES_PIER_D = 8        # D1-D4 and D101-D104
ACTIVE_TURNAROUND_CAP_MIN = 240.0   # 4 h. Above this we treat the event as
                                    # overnight parking, not an active
                                    # turnaround. See Ch.5, sec:data-cph.

# Plot style: keep it clean and thesis-friendly (no aggressive colours).
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


@dataclass
class FittedParameters:
    """Container for the parameters consumed by the SMDP solver."""
    lambda_arr_per_min: float        # arrivals per minute
    mu_short_per_min: float          # short-class service rate per minute
    mu_long_per_min: float           # long-class service rate per minute
    alpha_short: float               # probability an arrival is short class
    n_gates: int                     # number of gates in the modelled pier
    median_turnaround_min: float     # threshold separating short and long
    mean_turnaround_short_min: float
    mean_turnaround_long_min: float
    n_arrivals: int
    n_turnarounds_total: int         # all matched ARR-DEP pairs
    n_turnarounds_active: int        # those <= cap, used for fits
    n_turnarounds_overnight: int     # those > cap, excluded
    active_cap_min: float
    ks_statistic: float
    ks_pvalue: float
    pier: str
    horizon_days: int


# ---------------------------------------------------------------------------
# Step 1: load and filter
# ---------------------------------------------------------------------------
def load_pier_data(path: Path, pier: str) -> pd.DataFrame:
    """Load the CPH dataset and restrict to gates on the requested pier."""
    df = pd.read_excel(path, sheet_name="Export")
    df = df.rename(columns={"SOBT/SIBT": "scheduled", "AOBT/AIBT": "actual"})
    df["scheduled"] = pd.to_datetime(df["scheduled"])
    df["actual"] = pd.to_datetime(df["actual"])
    df["Gate"] = df["Gate"].astype(str)
    df = df[df["Gate"].str.startswith(pier)].copy()
    df = df.sort_values("actual").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Step 2: derived samples
# ---------------------------------------------------------------------------
def arrival_inter_arrival_times(df: pd.DataFrame) -> np.ndarray:
    """Return inter-arrival times in minutes between consecutive ARR events."""
    arr = df[df["Direction"] == "ARR"].sort_values("actual")
    times = arr["actual"].values
    diffs = np.diff(times).astype("timedelta64[s]").astype(float) / 60.0
    # Drop zero/negative gaps (simultaneous events) to avoid degenerate fits.
    return diffs[diffs > 0.0]


def matched_turnarounds(df: pd.DataFrame) -> np.ndarray:
    """Match each ARR with the next DEP from the same gate. Return durations
    in minutes. Pairs we cannot match (last ARR of the week without a
    following DEP) are dropped. The hard 10-minute floor and 24-hour ceiling
    here are sanity guards against data artefacts; the operational split
    between active turnarounds and overnight parking is applied in main().
    """
    arr = df[df["Direction"] == "ARR"].sort_values("actual")
    dep = df[df["Direction"] == "DEP"].sort_values("actual")
    durations = []
    for gate, arr_g in arr.groupby("Gate"):
        dep_g = dep[dep["Gate"] == gate].sort_values("actual")
        dep_times = dep_g["actual"].values
        for t_arr in arr_g["actual"].values:
            after = dep_times[dep_times > t_arr]
            if len(after) == 0:
                continue
            t_dep = after[0]
            d = (t_dep - t_arr) / np.timedelta64(1, "m")
            # Filter sanity: ignore turnarounds < 10 min (taxi/towing artefacts)
            # or > 24 h (overnight parking that would distort the tail).
            if 10.0 <= d <= 24 * 60.0:
                durations.append(d)
    return np.array(durations)


# ---------------------------------------------------------------------------
# Step 3: fits
# ---------------------------------------------------------------------------
def fit_exponential_rate(samples: np.ndarray) -> float:
    """MLE for an exponential rate: rate_hat = 1 / sample_mean."""
    return 1.0 / float(np.mean(samples))


def split_by_median(samples: np.ndarray):
    """Median split into short-class and long-class samples."""
    median = float(np.median(samples))
    short = samples[samples <= median]
    long_ = samples[samples > median]
    return median, short, long_


# ---------------------------------------------------------------------------
# Step 4: KS test
# ---------------------------------------------------------------------------
def ks_against_exponential(samples: np.ndarray, rate: float):
    """KS test of samples against Exp(rate); returns (statistic, p-value)."""
    return stats.kstest(samples, "expon", args=(0.0, 1.0 / rate))


# ---------------------------------------------------------------------------
# Step 5: figures
# ---------------------------------------------------------------------------
def figure_inter_arrivals(samples: np.ndarray, rate: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.hist(samples, bins=40, density=True, alpha=0.55,
            color="#5b8def", edgecolor="white", label="empirical")
    grid = np.linspace(0, samples.max(), 400)
    ax.plot(grid, rate * np.exp(-rate * grid),
            color="#222222", linewidth=1.6,
            label=fr"Exp($\hat\lambda$={rate:.4f}/min)")
    ax.set_xlabel("Inter-arrival time (minutes)")
    ax.set_ylabel("Density")
    ax.set_title("Inter-arrival times at Pier D, fitted exponential")
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def figure_turnarounds(samples: np.ndarray, median: float,
                       mu_short: float, mu_long: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.hist(samples, bins=40, density=True, alpha=0.55,
            color="#7ec27a", edgecolor="white", label="empirical")
    ax.axvline(median, color="#b13c3c", linewidth=1.4, linestyle="--",
               label=f"median split = {median:.0f} min")
    ax.set_xlabel("Turnaround duration (minutes)")
    ax.set_ylabel("Density")
    ax.set_title(
        f"Turnaround durations at Pier D\n"
        fr"$\hat\mu_S$={mu_short:.4f}/min, $\hat\mu_L$={mu_long:.4f}/min"
    )
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def figure_hourly_rate(df: pd.DataFrame, path: Path) -> None:
    arr = df[df["Direction"] == "ARR"].copy()
    arr["hour"] = arr["actual"].dt.hour
    n_days = (arr["actual"].dt.normalize().nunique())
    counts = arr.groupby("hour").size() / n_days
    full_hours = pd.Series(0.0, index=range(24))
    full_hours.update(counts)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.bar(full_hours.index, full_hours.values,
           color="#5b8def", edgecolor="white")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean arrivals per hour")
    ax.set_title("Hourly arrival profile at Pier D")
    ax.set_xticks(range(0, 24, 2))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> FittedParameters:
    df = load_pier_data(DATA_PATH, PIER)
    horizon_days = (df["actual"].max() - df["actual"].min()).days + 1

    inter = arrival_inter_arrival_times(df)
    turn_all = matched_turnarounds(df)
    turn = turn_all[turn_all <= ACTIVE_TURNAROUND_CAP_MIN]
    n_overnight = int(len(turn_all) - len(turn))

    lam = fit_exponential_rate(inter)
    median, short, long_ = split_by_median(turn)
    mu_short = fit_exponential_rate(short)
    mu_long = fit_exponential_rate(long_)
    alpha = float(len(short) / len(turn))

    ks_stat, ks_p = ks_against_exponential(inter, lam)

    params = FittedParameters(
        lambda_arr_per_min=lam,
        mu_short_per_min=mu_short,
        mu_long_per_min=mu_long,
        alpha_short=alpha,
        n_gates=N_GATES_PIER_D,
        median_turnaround_min=median,
        mean_turnaround_short_min=float(np.mean(short)),
        mean_turnaround_long_min=float(np.mean(long_)),
        n_arrivals=int(len(inter) + 1),
        n_turnarounds_total=int(len(turn_all)),
        n_turnarounds_active=int(len(turn)),
        n_turnarounds_overnight=n_overnight,
        active_cap_min=ACTIVE_TURNAROUND_CAP_MIN,
        ks_statistic=float(ks_stat),
        ks_pvalue=float(ks_p),
        pier=PIER,
        horizon_days=int(horizon_days),
    )

    with open(OUT_DIR / "parameters.json", "w") as f:
        json.dump(asdict(params), f, indent=2)

    figure_inter_arrivals(inter, lam, FIG_DIR / "fig_inter_arrivals.pdf")
    figure_turnarounds(turn, median, mu_short, mu_long,
                       FIG_DIR / "fig_turnarounds.pdf")
    figure_hourly_rate(df, FIG_DIR / "fig_hourly_rate.pdf")

    print("=" * 60)
    print("Empirical fits (Pier D, CPH)")
    print("=" * 60)
    for k, v in asdict(params).items():
        if isinstance(v, float):
            print(f"  {k:32s} = {v:.6f}")
        else:
            print(f"  {k:32s} = {v}")
    print("-" * 60)
    print(f"Mean inter-arrival   : {1/lam:7.2f} min  -> lambda = {lam:.5f}/min")
    print(f"Mean short turnaround: {1/mu_short:7.2f} min  -> mu_S   = {mu_short:.5f}/min")
    print(f"Mean long  turnaround: {1/mu_long:7.2f} min  -> mu_L   = {mu_long:.5f}/min")
    print(f"alpha (short share)  : {alpha:.3f}")
    print(f"KS vs Exp({lam:.4f}): D = {ks_stat:.4f}, p = {ks_p:.4g}")
    print("=" * 60)
    return params


if __name__ == "__main__":
    main()