"""
sweep.py
========
Two sensitivity sweeps for Chapter 6:

  (1) c_bus sweep
      Re-solve the SMDP at c_bus in {0.1, 0.2, 0.3, 0.4, 0.5} and replay
      the seven days under the resulting optimal policies. Also replay
      FCFS-no-bus and historical at each c_bus for comparison.

  (2) rate sensitivity
      Re-solve the SMDP at the baseline c_bus = 0.3 with each of lambda,
      mu_S, mu_L scaled by {0.8, 1.0, 1.2} (one parameter at a time).
      Report g* and the optimal-policy bus share for each combination.

Layout
------
Place this next to the same files as simulator.py:
  - Trafik_KøbenhavnLufthavn.xlsx
  - smdp_solver.py
  - simulator.py
  - output/parameters.json

Run
---
  python sweep.py

Outputs
-------
  output/sweep_cbus.txt        - human-readable c_bus sweep table
  output/sweep_cbus.json       - machine-readable
  output/sweep_rates.txt       - human-readable rate-sensitivity table
  output/sweep_rates.json      - machine-readable

Runtime
-------
~5-7 minutes total (5 c_bus values + 9 rate combos = 14 policy iterations,
~20s each, plus simulator replays which are fast).
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from smdp_solver import (
    SMDPConfig, policy_iteration, EVT_DEP,
)
from simulator import (
    load_pier_d_events, simulate,
    policy_fcfs_no_bus, policy_smdp, policy_historical,
)

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def policy_bus_share(pi: np.ndarray, n_gates: int) -> float:
    """Fraction of arrival states where the optimal action is bus stand."""
    arrivals = pi[(np.arange(len(pi)) % 3) != EVT_DEP]
    return float((arrivals == n_gates).mean())


def threshold_class_breakdown(pi: np.ndarray, n_gates: int) -> dict:
    """Decompose bus-stand uses by occupancy pattern.

    Returns {'all_short': bool, 'all_long': bool, 'mixed_with_long': int, ...}
    summarizing in which kinds of saturated states the policy buses.
    """
    from smdp_solver import OCC_S, OCC_L, FREE
    bus_action = n_gates
    breakdown = {
        "n_arrival_states": 0,
        "n_bus_states": 0,
        "n_bus_when_any_free": 0,        # never expected
        "n_bus_when_all_short": 0,
        "n_bus_when_all_long": 0,
        "n_bus_when_mixed_full": 0,
        "n_full_states": 0,
        "bus_share_of_full_states": 0.0,
    }
    for s in range(len(pi)):
        evt = s % 3
        if evt == 2:  # DEP
            continue
        breakdown["n_arrival_states"] += 1
        occ_idx = s // 3
        # decode base-3
        occ = []
        x = occ_idx
        for _ in range(n_gates):
            occ.append(x % 3); x //= 3
        occ = occ[::-1]
        n_free = sum(1 for c in occ if c == FREE)
        n_short = sum(1 for c in occ if c == OCC_S)
        n_long = sum(1 for c in occ if c == OCC_L)
        is_full = n_free == 0
        if is_full:
            breakdown["n_full_states"] += 1
        if pi[s] == bus_action:
            breakdown["n_bus_states"] += 1
            if n_free > 0:
                breakdown["n_bus_when_any_free"] += 1
            elif n_long == n_gates:
                breakdown["n_bus_when_all_long"] += 1
            elif n_short == n_gates:
                breakdown["n_bus_when_all_short"] += 1
            else:
                breakdown["n_bus_when_mixed_full"] += 1
    if breakdown["n_full_states"] > 0:
        breakdown["bus_share_of_full_states"] = (
            breakdown["n_bus_states"] / breakdown["n_full_states"]
        )
    return breakdown


def run_simulator_three_policies(events, gate_list, pi, c_bus: float,
                                  semantics: str = "bus") -> dict:
    """Run all three baseline policies through the simulator at this c_bus."""
    out = {}
    for policy_name, fn in [
        ("fcfs_no_bus", lambda o, c, n: policy_fcfs_no_bus(o, c, n)),
        ("smdp",        lambda o, c, n: policy_smdp(o, c, n, pi=pi)),
        ("historical",  lambda o, c, n, gl, ga: policy_historical(o, c, n, gl, ga)),
    ]:
        r = simulate(events, gate_list, fn, policy_name, semantics,
                     c_bus=c_bus, c_conf=1.0)
        out[policy_name] = asdict(r)
    return out


# ---------------------------------------------------------------------------
# Sweep 1: c_bus
# ---------------------------------------------------------------------------
def sweep_cbus(events, gate_list) -> list[dict]:
    print("\n" + "=" * 70)
    print("SWEEP 1: c_bus over {0.1, 0.2, 0.3, 0.4, 0.5}")
    print("=" * 70)

    rows: list[dict] = []
    for c_bus in [0.1, 0.2, 0.3, 0.4, 0.5]:
        print(f"\n--- c_bus = {c_bus} ---")
        cfg = SMDPConfig.from_parameters_json(
            OUT_DIR / "parameters.json", c_bus=c_bus
        )
        cfg.max_iter = 20
        t0 = time.time()
        res = policy_iteration(cfg, verbose=False)
        t = time.time() - t0
        pi = res["pi"]
        g_star = res["g_star"]
        bus_share = policy_bus_share(pi, cfg.n_gates)
        breakdown = threshold_class_breakdown(pi, cfg.n_gates)
        sim = run_simulator_three_policies(events, gate_list, pi, c_bus,
                                            semantics="bus")

        row = {
            "c_bus": c_bus,
            "g_star_per_min": g_star,
            "iterations": len(res["history"]),
            "solver_time_sec": t,
            "policy_bus_share": bus_share,
            "threshold_breakdown": breakdown,
            "simulator": sim,
        }
        rows.append(row)
        print(f"  g* = {g_star:.6e} per min")
        print(f"  policy bus share = {bus_share*100:.2f}% "
              f"(of {breakdown['n_arrival_states']} arrival states)")
        print(f"  buses on full-states: all-short={breakdown['n_bus_when_all_short']}, "
              f"all-long={breakdown['n_bus_when_all_long']}, "
              f"mixed-full={breakdown['n_bus_when_mixed_full']}")
        print(f"  simulator (mean cost / arrival):")
        for p in ("fcfs_no_bus", "smdp", "historical"):
            print(f"    {p:<14}: {sim[p]['mean_cost']:.4f} "
                  f"(conflicts={sim[p]['n_conflicts']}, bus={sim[p]['n_bus']})")
    return rows


# ---------------------------------------------------------------------------
# Sweep 2: rate sensitivity (one-at-a-time)
# ---------------------------------------------------------------------------
def sweep_rates(events, gate_list) -> list[dict]:
    print("\n" + "=" * 70)
    print("SWEEP 2: rate sensitivity (one-at-a-time, c_bus = 0.3)")
    print("=" * 70)

    base_cfg = SMDPConfig.from_parameters_json(
        OUT_DIR / "parameters.json", c_bus=0.3
    )

    rows: list[dict] = []
    # Each entry is (which_param, scale, label_for_table)
    sweeps = [
        ("baseline", 1.00, "baseline"),
        ("lam",      0.80, "lambda x 0.8"),
        ("lam",      1.20, "lambda x 1.2"),
        ("mu_short", 0.80, "mu_S x 0.8"),
        ("mu_short", 1.20, "mu_S x 1.2"),
        ("mu_long",  0.80, "mu_L x 0.8"),
        ("mu_long",  1.20, "mu_L x 1.2"),
    ]
    seen_baseline = False
    for which, scale, label in sweeps:
        if which == "baseline" and seen_baseline:
            continue
        if which == "baseline":
            seen_baseline = True
        print(f"\n--- {label} ---")
        cfg = deepcopy(base_cfg)
        if which == "lam":
            cfg.lam = base_cfg.lam * scale
        elif which == "mu_short":
            cfg.mu_short = base_cfg.mu_short * scale
        elif which == "mu_long":
            cfg.mu_long = base_cfg.mu_long * scale
        cfg.max_iter = 20

        t0 = time.time()
        res = policy_iteration(cfg, verbose=False)
        t = time.time() - t0
        pi = res["pi"]
        g_star = res["g_star"]
        bus_share = policy_bus_share(pi, cfg.n_gates)
        breakdown = threshold_class_breakdown(pi, cfg.n_gates)
        sim = run_simulator_three_policies(events, gate_list, pi, cfg.c_bus,
                                            semantics="bus")

        row = {
            "label": label,
            "which": which,
            "scale": scale,
            "lam_used": cfg.lam,
            "mu_short_used": cfg.mu_short,
            "mu_long_used": cfg.mu_long,
            "g_star_per_min": g_star,
            "policy_bus_share": bus_share,
            "threshold_breakdown": breakdown,
            "smdp_sim": sim["smdp"],
        }
        rows.append(row)
        print(f"  g* = {g_star:.6e} per min")
        print(f"  policy bus share = {bus_share*100:.2f}%")
        print(f"  SMDP sim mean cost = {sim['smdp']['mean_cost']:.4f} "
              f"(conflicts={sim['smdp']['n_conflicts']}, bus={sim['smdp']['n_bus']})")
    return rows


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------
def write_cbus_table(rows: list[dict]) -> str:
    lines = []
    lines.append("c_bus sweep: solver + simulator (semantics='bus') on 114 active arrivals")
    lines.append("=" * 100)
    lines.append(f"{'c_bus':>6}{'g*/min':>14}{'pol_bus%':>10}"
                 f"{'fcfs_mean':>11}{'smdp_mean':>11}{'hist_mean':>11}"
                 f"{'fcfs_conf':>10}{'smdp_conf':>10}{'hist_conf':>10}")
    lines.append("-" * 100)
    for r in rows:
        s = r["simulator"]
        lines.append(
            f"{r['c_bus']:>6.2f}"
            f"{r['g_star_per_min']:>14.6e}"
            f"{r['policy_bus_share']*100:>9.2f}%"
            f"{s['fcfs_no_bus']['mean_cost']:>11.4f}"
            f"{s['smdp']['mean_cost']:>11.4f}"
            f"{s['historical']['mean_cost']:>11.4f}"
            f"{s['fcfs_no_bus']['n_conflicts']:>10d}"
            f"{s['smdp']['n_conflicts']:>10d}"
            f"{s['historical']['n_conflicts']:>10d}"
        )
    lines.append("=" * 100)
    lines.append("Threshold breakdown per c_bus (where the SMDP buses):")
    lines.append("-" * 100)
    lines.append(f"{'c_bus':>6}{'all_short':>12}{'all_long':>12}"
                 f"{'mixed_full':>12}{'full_states':>14}{'bus_share_full':>16}")
    for r in rows:
        b = r["threshold_breakdown"]
        lines.append(
            f"{r['c_bus']:>6.2f}"
            f"{b['n_bus_when_all_short']:>12d}"
            f"{b['n_bus_when_all_long']:>12d}"
            f"{b['n_bus_when_mixed_full']:>12d}"
            f"{b['n_full_states']:>14d}"
            f"{b['bus_share_of_full_states']*100:>15.1f}%"
        )
    return "\n".join(lines)


def write_rates_table(rows: list[dict]) -> str:
    lines = []
    lines.append("Rate sensitivity (c_bus = 0.3 throughout). Baseline is row 1.")
    lines.append("=" * 100)
    lines.append(f"{'config':<18}{'lam':>9}{'mu_S':>9}{'mu_L':>9}"
                 f"{'g*/min':>14}{'pol_bus%':>10}"
                 f"{'sim_mean':>11}{'sim_conf':>10}{'sim_bus':>9}")
    lines.append("-" * 100)
    for r in rows:
        s = r["smdp_sim"]
        lines.append(
            f"{r['label']:<18}"
            f"{r['lam_used']:>9.5f}"
            f"{r['mu_short_used']:>9.5f}"
            f"{r['mu_long_used']:>9.5f}"
            f"{r['g_star_per_min']:>14.6e}"
            f"{r['policy_bus_share']*100:>9.2f}%"
            f"{s['mean_cost']:>11.4f}"
            f"{s['n_conflicts']:>10d}"
            f"{s['n_bus']:>9d}"
        )
    lines.append("=" * 100)
    return "\n".join(lines)


def main() -> None:
    print("Loading event stream...")
    events, gate_list = load_pier_d_events()
    print(f"  {len(events)} events, gates = {gate_list}")

    cbus_rows = sweep_cbus(events, gate_list)
    rates_rows = sweep_rates(events, gate_list)

    cbus_txt = write_cbus_table(cbus_rows)
    rates_txt = write_rates_table(rates_rows)

    with open(OUT_DIR / "sweep_cbus.txt", "w") as f:
        f.write(cbus_txt + "\n")
    with open(OUT_DIR / "sweep_cbus.json", "w") as f:
        json.dump(cbus_rows, f, indent=2)
    with open(OUT_DIR / "sweep_rates.txt", "w") as f:
        f.write(rates_txt + "\n")
    with open(OUT_DIR / "sweep_rates.json", "w") as f:
        json.dump(rates_rows, f, indent=2)

    print("\n" + "=" * 70)
    print("Wrote:")
    print(f"  {OUT_DIR}/sweep_cbus.txt  ({len(cbus_rows)} rows)")
    print(f"  {OUT_DIR}/sweep_cbus.json")
    print(f"  {OUT_DIR}/sweep_rates.txt ({len(rates_rows)} rows)")
    print(f"  {OUT_DIR}/sweep_rates.json")
    print("=" * 70)
    print()
    print("=" * 70)
    print("c_bus sweep table (paste this back to Claude):")
    print("=" * 70)
    print(cbus_txt)
    print()
    print("=" * 70)
    print("Rate sensitivity table (paste this back to Claude):")
    print("=" * 70)
    print(rates_txt)


if __name__ == "__main__":
    main()