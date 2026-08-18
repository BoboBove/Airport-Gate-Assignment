"""
monte_carlo.py
==============
Monte Carlo validation of the SMDP-optimal policy.

Instead of replaying the single realized seven-day history, this script
draws N_REP synthetic arrival sequences from the fitted exponential model
(competing exponentials for inter-arrival times and turnaround durations)
and evaluates each under the SMDP-optimal and FCFS-no-bus policies.

Because departures depend on which gates a policy occupies, event
generation and policy application are integrated: we simulate the full
competing-exponentials process with the policy applied online.

The output is a distributional summary: mean, 5th and 95th percentiles
of per-arrival cost, conflict count, and bus count across replications.

Layout
------
Place next to:
  - smdp_solver.py
  - output/policy.npy
  - output/parameters.json

Run
---
  python monte_carlo.py

Outputs
-------
  output/monte_carlo_results.json
  output/monte_carlo_results.txt
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from smdp_solver import (
    SMDPConfig, FREE, OCC_S, OCC_L,
    EVT_ARR_S, EVT_ARR_L,
    occupancy_to_index,
)

OUT_DIR = Path("output")

# Simulation parameters
N_REP = 1000           # number of replications
N_ARRIVALS = 114       # arrivals per replication (match historical count)
C_BUS = 0.3
C_CONF = 1.0
SEED = 42


# ---------------------------------------------------------------------------
# Policy functions
# ---------------------------------------------------------------------------
def policy_fcfs_no_bus(occupancy: np.ndarray, arr_class: int,
                       n_gates: int, pi: np.ndarray = None) -> int:
    """Lowest-indexed free gate; if none, lowest-indexed gate (conflict)."""
    free = np.where(occupancy == FREE)[0]
    if len(free) > 0:
        return int(free[0])
    return 0


def policy_smdp(occupancy: np.ndarray, arr_class: int,
                n_gates: int, pi: np.ndarray = None) -> int:
    """Look up SMDP-optimal action."""
    occ_idx = occupancy_to_index(occupancy)
    evt = EVT_ARR_S if arr_class == OCC_S else EVT_ARR_L
    s = occ_idx * 3 + evt
    return int(pi[s])


# ---------------------------------------------------------------------------
# Integrated simulate-and-generate
# ---------------------------------------------------------------------------
@dataclass
class RepResult:
    n_arrivals: int
    n_conflicts: int
    n_bus: int
    total_cost: float
    mean_cost: float


def simulate_replication(
    n_arrivals: int, n_gates: int,
    lam: float, mu_s: float, mu_l: float, alpha: float,
    policy_fn, c_bus: float, c_conf: float,
    rng: np.random.Generator,
    pi: np.ndarray = None,
) -> RepResult:
    """Simulate the competing-exponentials process with online policy.

    At each epoch we draw the next event (arrival or departure from a
    specific gate) from the competing exponentials. If the event is an
    arrival, the policy chooses a gate or bus stand, and occupancy is
    updated accordingly. If the event is a departure, the gate is freed.

    We stop after n_arrivals arrivals have been processed.
    """
    occupancy = np.zeros(n_gates, dtype=np.int8)
    arr_count = 0
    n_conflicts = 0
    n_bus = 0
    total_cost = 0.0

    while arr_count < n_arrivals:
        # Build the rate vector: arrival rate + one rate per occupied gate.
        rates = [lam]  # index 0 = arrival
        gate_indices = [-1]  # -1 = arrival event
        for k in range(n_gates):
            if occupancy[k] == OCC_S:
                rates.append(mu_s)
                gate_indices.append(k)
            elif occupancy[k] == OCC_L:
                rates.append(mu_l)
                gate_indices.append(k)

        total_rate = sum(rates)
        # Draw time to next event (not needed for cost, but conceptually
        # correct; we skip storing it since we only need counts and costs).
        # t_next = rng.exponential(1.0 / total_rate)

        # Draw which event fires.
        probs = np.array(rates) / total_rate
        event_idx = rng.choice(len(rates), p=probs)

        if gate_indices[event_idx] == -1:
            # Arrival event.
            arr_count += 1
            cls = OCC_S if rng.random() < alpha else OCC_L

            action = policy_fn(occupancy, cls, n_gates, pi)

            if action == n_gates:
                # Bus stand.
                n_bus += 1
                total_cost += c_bus
            elif occupancy[action] == FREE:
                # Take the gate.
                occupancy[action] = cls
            else:
                # Conflict: gate occupied.
                n_conflicts += 1
                n_bus += 1
                total_cost += c_conf + c_bus
        else:
            # Departure: free the gate.
            dep_gate = gate_indices[event_idx]
            occupancy[dep_gate] = FREE

    mean_cost = total_cost / n_arrivals if n_arrivals > 0 else 0.0
    return RepResult(n_arrivals, n_conflicts, n_bus, total_cost, mean_cost)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading SMDP policy and parameters...")
    pi = np.load(OUT_DIR / "policy.npy")
    cfg = SMDPConfig.from_parameters_json(OUT_DIR / "parameters.json", c_bus=C_BUS)

    rng = np.random.default_rng(SEED)
    rep_seeds = rng.integers(0, 2**62, size=N_REP)

    policies = {
        "SMDP": policy_smdp,
        "FCFS": policy_fcfs_no_bus,
    }

    results: dict[str, list[RepResult]] = {name: [] for name in policies}

    print(f"Running {N_REP} replications, {N_ARRIVALS} arrivals each...")
    for rep in range(N_REP):
        if (rep + 1) % 200 == 0:
            print(f"  replication {rep + 1}/{N_REP}")

        for name, fn in policies.items():
            # Each policy gets its own RNG seeded identically so that the
            # *arrival* draws (class, which-event-fires) start from the
            # same seed. Note: because policies produce different occupancy
            # states, the departure clocks differ, so the sequences diverge
            # after the first policy-dependent action. This is correct —
            # it reflects the genuine stochastic coupling between policy
            # and process.
            rep_rng = np.random.default_rng(rep_seeds[rep])
            r = simulate_replication(
                n_arrivals=N_ARRIVALS, n_gates=cfg.n_gates,
                lam=cfg.lam, mu_s=cfg.mu_short, mu_l=cfg.mu_long,
                alpha=cfg.alpha, policy_fn=fn,
                c_bus=C_BUS, c_conf=C_CONF, rng=rep_rng, pi=pi,
            )
            results[name].append(r)

    # Summarize
    print("\n" + "=" * 70)
    print(f"Monte Carlo results: {N_REP} replications, {N_ARRIVALS} arrivals each")
    print(f"c_bus = {C_BUS}, c_conf = {C_CONF}")
    print("=" * 70)

    summary = {}
    for name in policies:
        costs = np.array([r.mean_cost for r in results[name]])
        conflicts = np.array([r.n_conflicts for r in results[name]])
        buses = np.array([r.n_bus for r in results[name]])

        s = {
            "mean_cost_mean": round(float(np.mean(costs)), 4),
            "mean_cost_p5":   round(float(np.percentile(costs, 5)), 4),
            "mean_cost_p95":  round(float(np.percentile(costs, 95)), 4),
            "mean_cost_std":  round(float(np.std(costs)), 4),
            "conflicts_mean": round(float(np.mean(conflicts)), 1),
            "conflicts_p5":   round(float(np.percentile(conflicts, 5)), 0),
            "conflicts_p95":  round(float(np.percentile(conflicts, 95)), 0),
            "bus_mean":       round(float(np.mean(buses)), 1),
            "bus_p5":         round(float(np.percentile(buses, 5)), 0),
            "bus_p95":        round(float(np.percentile(buses, 95)), 0),
        }
        summary[name] = s

        print(f"\n{name}:")
        print(f"  Mean cost/arrival:  {s['mean_cost_mean']:.4f}  "
              f"90% interval [{s['mean_cost_p5']:.4f}, {s['mean_cost_p95']:.4f}]")
        print(f"  Conflicts:          {s['conflicts_mean']:.1f}  "
              f"[{s['conflicts_p5']:.0f}, {s['conflicts_p95']:.0f}]")
        print(f"  Bus assignments:    {s['bus_mean']:.1f}  "
              f"[{s['bus_p5']:.0f}, {s['bus_p95']:.0f}]")

    # Save
    with open(OUT_DIR / "monte_carlo_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(OUT_DIR / "monte_carlo_results.txt", "w") as f:
        f.write(f"Monte Carlo: {N_REP} reps, {N_ARRIVALS} arrivals, "
                f"c_bus={C_BUS}, c_conf={C_CONF}\n\n")
        for name, s in summary.items():
            f.write(f"{name}:\n")
            f.write(f"  mean_cost: {s['mean_cost_mean']:.4f} "
                    f"[{s['mean_cost_p5']:.4f}, {s['mean_cost_p95']:.4f}]\n")
            f.write(f"  conflicts: {s['conflicts_mean']:.1f} "
                    f"[{s['conflicts_p5']:.0f}, {s['conflicts_p95']:.0f}]\n")
            f.write(f"  bus:       {s['bus_mean']:.1f} "
                    f"[{s['bus_p5']:.0f}, {s['bus_p95']:.0f}]\n\n")

    print(f"\nWrote {OUT_DIR}/monte_carlo_results.json")
    print(f"Wrote {OUT_DIR}/monte_carlo_results.txt")


if __name__ == "__main__":
    main()