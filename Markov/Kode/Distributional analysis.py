"""
distributional_analysis.py
==========================
Standalone diagnostic analysis to complement empirical_fits.py.

This script does NOT modify parameters.json or any file used by the SMDP
pipeline. It produces only diagnostic material for the thesis's
empirical-foundation section (Chapter 5):

  1. Per-pier (A-F) distributional fits and KS goodness-of-fit tests
       - inter-arrivals vs Exp
       - short / long turnarounds vs Exp
       - short / long turnarounds vs LogNormal
  2. Q-Q point pairs (20 quantiles per fit) for plotting
  3. Q-Q figure for pier D (the modelled pier)
  4. Nonparametric bootstrap 95% CIs for pier D rates (lambda, mu_S, mu_L)
       and the implied CIs for q_S, q_L (the conflict probabilities)

The pipeline mirrors empirical_fits.py exactly:
  - sanity floor 10 min, ceiling 24 h on matched turnarounds
  - active cap 240 min
  - per-pier median split for short/long classes
  - MLE = 1 / sample mean for exponential rates

Outputs (in ./output/ and ./figures/):
  - per_pier_distributional.txt    human-readable table
  - per_pier_distributional.json   full numerical results
  - qq_points.json                 Q-Q point pairs for plotting
  - bootstrap_pier_d.json          CIs and bounds for pier D rates
  - figures/fig_qq_pier_d.pdf      2x2 Q-Q plot for pier D

Run
---
  python distributional_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration  (kept consistent with empirical_fits.py)
# ---------------------------------------------------------------------------
DATA_PATH = Path("Trafik_KøbenhavnLufthavn.xlsx")
OUT_DIR = Path("output")
FIG_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

ACTIVE_TURNAROUND_CAP_MIN = 240.0
TURNAROUND_MIN_FLOOR = 10.0
TURNAROUND_MAX_CEILING = 24 * 60.0
N_BOOTSTRAP = 2000
N_QQ_POINTS = 20
RNG_SEED = 20260512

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


# ---------------------------------------------------------------------------
# Data loading and per-pier preparation
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH, sheet_name="Export")
    df = df.rename(columns={"SOBT/SIBT": "scheduled", "AOBT/AIBT": "actual"})
    df["scheduled"] = pd.to_datetime(df["scheduled"])
    df["actual"] = pd.to_datetime(df["actual"])
    df["Gate"] = df["Gate"].astype(str)
    df["pier"] = df["Gate"].str[0]
    df = df.sort_values("actual").reset_index(drop=True)
    return df


def prepare_pier(df: pd.DataFrame, pier: str) -> dict:
    """Inter-arrivals and matched turnarounds for one pier, using the
    same filtering convention as empirical_fits.py."""
    sub = df[df["pier"] == pier].copy()
    n_arr_total = int((sub["Direction"] == "ARR").sum())
    n_dep_total = int((sub["Direction"] == "DEP").sum())

    arr = sub[sub["Direction"] == "ARR"].sort_values("actual")
    times = arr["actual"].values
    if len(times) < 2:
        inter = np.array([])
    else:
        diffs = np.diff(times).astype("timedelta64[s]").astype(float) / 60.0
        inter = diffs[diffs > 0.0]

    dep = sub[sub["Direction"] == "DEP"].sort_values("actual")
    durations = []
    for gate, arr_g in arr.groupby("Gate"):
        dep_g = dep[dep["Gate"] == gate].sort_values("actual")
        dep_times = dep_g["actual"].values
        for t_arr in arr_g["actual"].values:
            after = dep_times[dep_times > t_arr]
            if len(after) == 0:
                continue
            d = (after[0] - t_arr) / np.timedelta64(1, "m")
            if TURNAROUND_MIN_FLOOR <= d <= TURNAROUND_MAX_CEILING:
                durations.append(float(d))
    durations = np.array(durations)
    n_total_matched = int(len(durations))
    active = durations[durations <= ACTIVE_TURNAROUND_CAP_MIN]
    n_overnight = int(n_total_matched - len(active))

    if len(active) == 0:
        median = float("nan")
        short = np.array([])
        long = np.array([])
    else:
        median = float(np.median(active))
        short = active[active <= median]
        long = active[active > median]

    return {
        "pier": pier,
        "n_arr_total": n_arr_total,
        "n_dep_total": n_dep_total,
        "n_total_matched": n_total_matched,
        "n_active": int(len(active)),
        "n_overnight": n_overnight,
        "median": median,
        "inter": inter,
        "short": short,
        "long": long,
    }


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def mle_exponential_rate(sample: np.ndarray) -> float:
    if len(sample) == 0:
        return float("nan")
    return 1.0 / float(np.mean(sample))


def ks_vs_exponential(sample: np.ndarray, rate: float):
    if len(sample) < 5 or not np.isfinite(rate) or rate <= 0:
        return float("nan"), float("nan")
    res = stats.kstest(sample, "expon", args=(0.0, 1.0 / rate))
    return float(res.statistic), float(res.pvalue)


def ks_vs_lognormal(sample: np.ndarray):
    """Fit LogNormal by MLE with loc fixed at 0, then KS-test."""
    if len(sample) < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    shape, _, scale = stats.lognorm.fit(sample, floc=0.0)
    res = stats.kstest(sample, "lognorm", args=(shape, 0.0, scale))
    return float(res.statistic), float(res.pvalue), float(shape), float(scale)


def qq_pairs_exponential(sample: np.ndarray, rate: float,
                         n_points: int = N_QQ_POINTS):
    if len(sample) < 5 or not np.isfinite(rate) or rate <= 0:
        return []
    probs = (np.arange(1, n_points + 1) - 0.5) / n_points
    emp = np.quantile(sample, probs)
    theo = stats.expon.ppf(probs, scale=1.0 / rate)
    return [(float(t), float(e)) for t, e in zip(theo, emp)]


def qq_pairs_lognormal(sample: np.ndarray, shape: float, scale: float,
                       n_points: int = N_QQ_POINTS):
    if len(sample) < 5 or not np.isfinite(shape):
        return []
    probs = (np.arange(1, n_points + 1) - 0.5) / n_points
    emp = np.quantile(sample, probs)
    theo = stats.lognorm.ppf(probs, shape, loc=0.0, scale=scale)
    return [(float(t), float(e)) for t, e in zip(theo, emp)]


def bootstrap_rate_ci(sample: np.ndarray, n_boot: int = N_BOOTSTRAP,
                      seed: int = RNG_SEED):
    """Nonparametric bootstrap 95% percentile CI for the MLE exponential rate."""
    if len(sample) < 5:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(sample)
    rates = np.empty(n_boot)
    for b in range(n_boot):
        resample = rng.choice(sample, size=n, replace=True)
        rates[b] = 1.0 / np.mean(resample)
    point = 1.0 / float(np.mean(sample))
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return point, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Per-pier analysis
# ---------------------------------------------------------------------------
def analyse_pier(prep: dict) -> dict:
    pier = prep["pier"]
    inter = prep["inter"]
    short = prep["short"]
    long = prep["long"]

    lam = mle_exponential_rate(inter)
    muS = mle_exponential_rate(short)
    muL = mle_exponential_rate(long)

    ks_i_s, ks_i_p = ks_vs_exponential(inter, lam)
    ks_s_s, ks_s_p = ks_vs_exponential(short, muS)
    ks_l_s, ks_l_p = ks_vs_exponential(long, muL)
    ks_sln_s, ks_sln_p, ln_s_shape, ln_s_scale = ks_vs_lognormal(short)
    ks_lln_s, ks_lln_p, ln_l_shape, ln_l_scale = ks_vs_lognormal(long)

    qq_inter = qq_pairs_exponential(inter, lam)
    qq_short_exp = qq_pairs_exponential(short, muS)
    qq_long_exp = qq_pairs_exponential(long, muL)
    qq_short_ln = qq_pairs_lognormal(short, ln_s_shape, ln_s_scale)
    qq_long_ln = qq_pairs_lognormal(long, ln_l_shape, ln_l_scale)

    q_S = lam / (lam + muS) if np.isfinite(lam) and np.isfinite(muS) else float("nan")
    q_L = lam / (lam + muL) if np.isfinite(lam) and np.isfinite(muL) else float("nan")

    print(f"\n--- Pier {pier} ---")
    print(f"  n_arr={prep['n_arr_total']}, n_dep={prep['n_dep_total']}, "
          f"n_active={prep['n_active']}, n_overnight={prep['n_overnight']}")
    print(f"  lambda  = {lam:.5f}/min   KS vs Exp: D={ks_i_s:.3f}, p={ks_i_p:.4f}")
    print(f"  mu_S    = {muS:.5f}/min   KS vs Exp: D={ks_s_s:.3f}, p={ks_s_p:.4f}"
          f" | LogN p={ks_sln_p:.4f}")
    print(f"  mu_L    = {muL:.5f}/min   KS vs Exp: D={ks_l_s:.3f}, p={ks_l_p:.4f}"
          f" | LogN p={ks_lln_p:.4f}")
    print(f"  q_S = {q_S:.4f}, q_L = {q_L:.4f}")

    return {
        "pier": pier,
        "n_arrivals_total": prep["n_arr_total"],
        "n_departures_total": prep["n_dep_total"],
        "n_inter_arrivals": int(len(inter)),
        "n_matched_turnarounds": prep["n_total_matched"],
        "n_active_turnarounds": prep["n_active"],
        "n_overnight_turnarounds": prep["n_overnight"],
        "n_short": int(len(short)),
        "n_long": int(len(long)),
        "median_turnaround_min": prep["median"],
        "lambda_hat": lam,
        "mu_S_hat": muS,
        "mu_L_hat": muL,
        "q_S": q_S,
        "q_L": q_L,
        "ks_inter_arrival_vs_exp_stat": ks_i_s,
        "ks_inter_arrival_vs_exp_p": ks_i_p,
        "ks_short_vs_exp_stat": ks_s_s,
        "ks_short_vs_exp_p": ks_s_p,
        "ks_long_vs_exp_stat": ks_l_s,
        "ks_long_vs_exp_p": ks_l_p,
        "ks_short_vs_lognorm_stat": ks_sln_s,
        "ks_short_vs_lognorm_p": ks_sln_p,
        "ks_long_vs_lognorm_stat": ks_lln_s,
        "ks_long_vs_lognorm_p": ks_lln_p,
        "lognorm_short_shape": ln_s_shape,
        "lognorm_short_scale": ln_s_scale,
        "lognorm_long_shape": ln_l_shape,
        "lognorm_long_scale": ln_l_scale,
        "qq": {
            "inter_arrivals_vs_exp": qq_inter,
            "short_turns_vs_exp": qq_short_exp,
            "long_turns_vs_exp": qq_long_exp,
            "short_turns_vs_lognorm": qq_short_ln,
            "long_turns_vs_lognorm": qq_long_ln,
        },
    }


# ---------------------------------------------------------------------------
# Pier D bootstrap (with joint resampling for q_S, q_L)
# ---------------------------------------------------------------------------
def bootstrap_pier_d(prep: dict) -> dict:
    print(f"\n--- Bootstrap CIs for pier D ({N_BOOTSTRAP} resamples) ---")

    lam, lam_lo, lam_hi = bootstrap_rate_ci(prep["inter"])
    muS, muS_lo, muS_hi = bootstrap_rate_ci(prep["short"], seed=RNG_SEED + 1)
    muL, muL_lo, muL_hi = bootstrap_rate_ci(prep["long"], seed=RNG_SEED + 2)

    # Joint bootstrap for q_S, q_L (correctly handles correlation through lambda)
    rng = np.random.default_rng(RNG_SEED + 100)
    nI = len(prep["inter"])
    nS = len(prep["short"])
    nL = len(prep["long"])
    q_S_boot = np.empty(N_BOOTSTRAP)
    q_L_boot = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        l_b = 1.0 / np.mean(rng.choice(prep["inter"], size=nI, replace=True))
        s_b = 1.0 / np.mean(rng.choice(prep["short"], size=nS, replace=True))
        L_b = 1.0 / np.mean(rng.choice(prep["long"], size=nL, replace=True))
        q_S_boot[b] = l_b / (l_b + s_b)
        q_L_boot[b] = l_b / (l_b + L_b)
    q_S_point = lam / (lam + muS)
    q_L_point = lam / (lam + muL)
    q_S_lo, q_S_hi = np.percentile(q_S_boot, [2.5, 97.5])
    q_L_lo, q_L_hi = np.percentile(q_L_boot, [2.5, 97.5])

    print(f"  lambda = {lam:.5f}   95% CI [{lam_lo:.5f}, {lam_hi:.5f}]")
    print(f"  mu_S   = {muS:.5f}   95% CI [{muS_lo:.5f}, {muS_hi:.5f}]")
    print(f"  mu_L   = {muL:.5f}   95% CI [{muL_lo:.5f}, {muL_hi:.5f}]")
    print(f"  q_S    = {q_S_point:.4f}  95% CI [{q_S_lo:.4f}, {q_S_hi:.4f}]")
    print(f"  q_L    = {q_L_point:.4f}  95% CI [{q_L_lo:.4f}, {q_L_hi:.4f}]")

    return {
        "n_bootstrap": N_BOOTSTRAP,
        "lambda": {"point": lam, "ci_low": lam_lo, "ci_high": lam_hi,
                   "n_sample": nI},
        "mu_S":   {"point": muS, "ci_low": muS_lo, "ci_high": muS_hi,
                   "n_sample": nS},
        "mu_L":   {"point": muL, "ci_low": muL_lo, "ci_high": muL_hi,
                   "n_sample": nL},
        "q_S":    {"point": q_S_point, "ci_low": float(q_S_lo),
                   "ci_high": float(q_S_hi)},
        "q_L":    {"point": q_L_point, "ci_low": float(q_L_lo),
                   "ci_high": float(q_L_hi)},
    }


# ---------------------------------------------------------------------------
# Q-Q plot for pier D
# ---------------------------------------------------------------------------
def figure_qq_pier_d(results: list[dict], path: Path) -> None:
    pier_d = next((r for r in results if r["pier"] == "D"), None)
    if pier_d is None:
        return

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.4))

    def plot_qq(ax, pts, title):
        if not pts:
            ax.set_title(title + " (no data)")
            return
        theo = np.array([p[0] for p in pts])
        emp = np.array([p[1] for p in pts])
        lo = min(theo.min(), emp.min())
        hi = max(theo.max(), emp.max())
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                "k--", linewidth=1, label=r"$y=x$")
        ax.scatter(theo, emp, s=28, color="#5b8def",
                   edgecolor="black", linewidth=0.6, zorder=3)
        ax.set_xlabel("Theoretical quantile (min)")
        ax.set_ylabel("Empirical quantile (min)")
        ax.set_title(title)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc="upper left")

    plot_qq(axes[0, 0], pier_d["qq"]["inter_arrivals_vs_exp"],
            r"Inter-arrivals vs Exp$(\hat\lambda)$")
    plot_qq(axes[0, 1], pier_d["qq"]["short_turns_vs_exp"],
            r"Short turnarounds vs Exp$(\hat\mu_S)$")
    plot_qq(axes[1, 0], pier_d["qq"]["long_turns_vs_exp"],
            r"Long turnarounds vs Exp$(\hat\mu_L)$")
    plot_qq(axes[1, 1], pier_d["qq"]["short_turns_vs_lognorm"],
            r"Short turnarounds vs LogNormal (MLE)")

    fig.suptitle("Q-Q plots for Pier D fitted distributions",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  Wrote {path}")


# ---------------------------------------------------------------------------
# Pretty table
# ---------------------------------------------------------------------------
def write_table(results: list[dict]) -> str:
    L = []
    L.append("Per-pier distributional analysis (CPH, 30 Mar - 5 Apr 2026)")
    L.append("=" * 112)
    L.append(
        f"{'pier':<5}{'n_arr':>7}{'n_act':>7}{'lambda':>11}"
        f"{'mu_S':>11}{'mu_L':>11}{'q_S':>9}{'q_L':>9}"
        f"{'KS_i':>9}{'KS_S':>9}{'KS_L':>9}{'LN_S':>9}{'LN_L':>9}"
    )
    L.append(
        f"{'':<5}{'':>7}{'':>7}{'/min':>11}"
        f"{'/min':>11}{'/min':>11}{'':>9}{'':>9}"
        f"{'p':>9}{'p':>9}{'p':>9}{'p':>9}{'p':>9}"
    )
    L.append("-" * 112)
    for r in results:
        def fmt(x, w, d):
            if not np.isfinite(x):
                return f"{'nan':>{w}}"
            return f"{x:>{w}.{d}f}"
        L.append(
            f"{r['pier']:<5}"
            f"{r['n_arrivals_total']:>7d}"
            f"{r['n_active_turnarounds']:>7d}"
            + fmt(r['lambda_hat'], 11, 5)
            + fmt(r['mu_S_hat'], 11, 5)
            + fmt(r['mu_L_hat'], 11, 5)
            + fmt(r['q_S'], 9, 4)
            + fmt(r['q_L'], 9, 4)
            + fmt(r['ks_inter_arrival_vs_exp_p'], 9, 4)
            + fmt(r['ks_short_vs_exp_p'], 9, 4)
            + fmt(r['ks_long_vs_exp_p'], 9, 4)
            + fmt(r['ks_short_vs_lognorm_p'], 9, 4)
            + fmt(r['ks_long_vs_lognorm_p'], 9, 4)
        )
    L.append("=" * 112)
    L.append("Column legend:")
    L.append("  n_arr  = total ARR events at the pier")
    L.append("  n_act  = active turnarounds (matched ARR-DEP, 10 min <= d <= 240 min)")
    L.append("  lambda = inter-arrival rate (MLE = 1/mean), per minute")
    L.append("  mu_S, mu_L = per-class turnaround rates (MLE), per minute")
    L.append("  q_S = lambda/(lambda + mu_S),  q_L = lambda/(lambda + mu_L)")
    L.append("  KS_i / KS_S / KS_L = KS p-value vs fitted Exp for inter-arrivals,")
    L.append("                       short turnarounds, long turnarounds")
    L.append("  LN_S / LN_L = KS p-value vs fitted LogNormal for short / long turnarounds")
    L.append("p < 0.05 = model rejected at the 5% level.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading data...")
    df = load_data()
    print(f"  {len(df)} events, {df['pier'].nunique()} piers")
    print(f"  date range: {df['actual'].min().date()} to {df['actual'].max().date()}")

    piers = sorted(df["pier"].unique())
    print(f"  piers: {piers}")

    preps = {p: prepare_pier(df, p) for p in piers}
    results = [analyse_pier(preps[p]) for p in piers]

    boot = bootstrap_pier_d(preps["D"])

    print("\nGenerating Q-Q plot for pier D...")
    figure_qq_pier_d(results, FIG_DIR / "fig_qq_pier_d.pdf")

    table_txt = write_table(results)
    print("\n" + table_txt)

    with open(OUT_DIR / "per_pier_distributional.txt", "w") as f:
        f.write(table_txt + "\n")
    compact = [{k: v for k, v in r.items() if k != "qq"} for r in results]
    with open(OUT_DIR / "per_pier_distributional.json", "w") as f:
        json.dump(compact, f, indent=2)
    with open(OUT_DIR / "qq_points.json", "w") as f:
        json.dump({r["pier"]: r["qq"] for r in results}, f, indent=2)
    with open(OUT_DIR / "bootstrap_pier_d.json", "w") as f:
        json.dump(boot, f, indent=2)

    print(f"\nWrote:")
    print(f"  {OUT_DIR}/per_pier_distributional.txt")
    print(f"  {OUT_DIR}/per_pier_distributional.json")
    print(f"  {OUT_DIR}/qq_points.json")
    print(f"  {OUT_DIR}/bootstrap_pier_d.json")
    print(f"  {FIG_DIR}/fig_qq_pier_d.pdf")


if __name__ == "__main__":
    main()