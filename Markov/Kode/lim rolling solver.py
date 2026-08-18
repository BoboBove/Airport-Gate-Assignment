"""
lim_rolling_solver.py
=====================
Rolling-horizon variant of Lim & Wang (2005). At each arrival epoch,
re-solve the static IP/heuristic using the realized state at that moment
plus all flights scheduled to arrive within the next H minutes.

This addresses the structural weakness of the static Lim formulation
identified in Chapter 7 of the thesis: the static plan cannot react to
realized delays because the policy is computed once before the day
begins. The rolling-horizon variant retains Lim's pairwise-estimation-
function structure (the SAME f(g) = exp(-mu*g) as the static IP) but
re-optimizes at each event with current information.

The comparison this enables is what the thesis is really about:
    - Lim static     : Lim's idea + no reaction to realized delays
    - Lim rolling    : Lim's idea + dynamic re-optimization
    - SMDP / Aoun    : dynamic re-optimization + Markovian framework
This separates "dynamic vs static" from "Lim-style overlap pricing vs
SMDP-style competing exponentials". The expectation is that rolling-
horizon Lim closes most of the gap to the SMDP (because the dominant
advantage is the dynamic re-optimization, not the SMDP framework), and
the residual gap is what the SMDP's q_k formulation buys.

Algorithm
---------
For each arrival event (in chronological order):
  1. Look up the current occupancy on each contact gate.
  2. Look up which gates are "blocked" until what time, based on
     committed-but-not-yet-departed flights from earlier in the run.
  3. Build a lookahead set: this arrival plus all arrivals with
     t_arr_sched in (now, now + H].
  4. Build per-gate "earliest-available" times from the current state.
  5. Solve a small sequential-greedy assignment for the lookahead set,
     where the conflict probability for placing arrival i on gate k is
     exp(-mu * (t_arr_sched_i - max(t_dep_sched_of_blocker_on_k, ...))).
     If the gate is currently occupied by a flight whose committed
     departure (its t_dep_sched) lies in the future, that gate's
     "earliest-free-scheduled" time is t_dep_sched, otherwise the gate
     is free.
  6. Commit only the FIRST flight's assignment (the current arrival);
     the rest of the lookahead set is a tie-break heuristic only.
  7. Move to the next arrival event.

This is the standard rolling-horizon pattern from operations research:
solve a small problem over a lookahead window, commit only the imminent
decision, repeat.

Run
---
    python lim_rolling_solver.py

Outputs
-------
  - output/lim_rolling_results.json : per-horizon results
  - output/lim_rolling_results.txt  : human-readable table
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smdp_solver import FREE, OCC_S, OCC_L
from simulator import load_pier_d_events, ACTIVE_TURNAROUND_CAP_MIN
from lim_solver import load_active_arrivals

DATA_PATH = Path("Trafik_KøbenhavnLufthavn.xlsx")
OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Rolling-horizon Lim
# ---------------------------------------------------------------------------
def rolling_lim(arrivals: pd.DataFrame, gate_list: list[str],
                mu_short: float, mu_long: float, c_bus: float,
                horizon_min: float) -> dict:
    """Replay arrivals chronologically. At each arrival event, re-solve
    a small Lim-style assignment over the lookahead window [now, now+H]
    using the current state, and commit only the current arrival's
    decision.

    Returns
    -------
    result : dict with conflicts, buses, total_cost, mean_cost,
             and the full per-flight assignment.
    """
    n_g = len(gate_list)
    bus_action = n_g

    # State carried across arrivals:
    #   gate_free_at[k] = the t_dep_actual of the flight currently parked
    #                    on gate k (None if gate is free). We use ACTUAL
    #                    departure times so that the simulator's occupancy
    #                    matches reality.
    gate_free_at: list[float | None] = [None] * n_g
    # gate_class[k] = OCC_S or OCC_L of the current occupant (for conflict
    #                  semantics in the replay). None if free.
    gate_class: list[int | None] = [None] * n_g

    arr_sorted = arrivals.sort_values("t_arr_actual").reset_index(drop=True)
    n_f = len(arr_sorted)

    s_arr = arr_sorted["t_arr_sched"].to_numpy()
    t_arr_act = arr_sorted["t_arr_actual"].to_numpy()
    t_dep_act = arr_sorted["t_dep_actual"].to_numpy()
    t_dep_sched = arr_sorted["t_dep_sched"].to_numpy()
    classes = arr_sorted["class"].to_numpy()

    assignment = [None] * n_f
    n_conflicts = 0
    n_bus = 0
    total_cost = 0.0

    for i in range(n_f):
        t_now_actual = t_arr_act[i]
        t_now_sched = s_arr[i]
        cls_i = classes[i]
        mu_i = mu_short if cls_i == OCC_S else mu_long

        # Step A: update gate state to "now". Any gate whose committed
        # occupant has actually departed by t_now_actual is free again.
        for k in range(n_g):
            if gate_free_at[k] is not None and gate_free_at[k] <= t_now_actual:
                gate_free_at[k] = None
                gate_class[k] = None

        # Step B: build the lookahead set of flights scheduled within H.
        lookahead_idx = [i]
        for j in range(i + 1, n_f):
            if s_arr[j] - t_now_sched <= horizon_min:
                lookahead_idx.append(j)
            else:
                break

        # Step C: for each gate, compute the "earliest scheduled departure
        # of current occupant" used by the estimation function. If the
        # gate is currently occupied, the time the next flight would
        # collide with is the current occupant's t_dep_sched (scheduled
        # off-block of the parked flight). Lim's estimation function
        # f = exp(-mu * (s_new - s_parked_arrival)) is the probability
        # that the parked flight's turnaround extends past the new
        # flight's scheduled in-block. We use the parked flight's
        # scheduled in-block and class.
        gate_blocker_t_arr_sched: list[float | None] = [None] * n_g
        gate_blocker_class: list[int | None] = [None] * n_g
        # We need to remember, for the currently parked flight on each
        # gate, its scheduled in-block time and class. We have that
        # information through previous assignments: scan back to find
        # the most recent flight assigned to each gate that has not yet
        # departed by t_now_actual.
        for prev in range(i):
            a_prev = assignment[prev]
            if a_prev is None or a_prev == bus_action:
                continue
            if t_dep_act[prev] <= t_now_actual:
                continue  # already departed
            k = a_prev
            # Most recent overrides (last-write-wins).
            gate_blocker_t_arr_sched[k] = s_arr[prev]
            gate_blocker_class[k] = classes[prev]

        # Step D: sequential greedy on the lookahead set. Sort by
        # scheduled in-block; assign each flight to the gate with
        # smallest added expected conflict; fall back to bus if every
        # gate's added cost exceeds c_bus.
        # We temporarily extend gate_blocker with hypothetical
        # commitments inside the loop, so a later lookahead flight sees
        # earlier-committed lookahead flights too.
        local_blocker_t = list(gate_blocker_t_arr_sched)
        local_blocker_c = list(gate_blocker_class)

        lookahead_order = sorted(lookahead_idx, key=lambda x: s_arr[x])
        local_decisions: dict[int, int] = {}

        for idx in lookahead_order:
            s_idx = s_arr[idx]
            cls_idx = classes[idx]
            mu_idx = mu_short if cls_idx == OCC_S else mu_long

            best_gate, best_cost = None, float("inf")
            for k in range(n_g):
                if local_blocker_t[k] is None:
                    added = 0.0
                else:
                    s_b = local_blocker_t[k]
                    cls_b = local_blocker_c[k]
                    mu_b = mu_short if cls_b == OCC_S else mu_long
                    if s_idx > s_b:
                        added = float(np.exp(-mu_b * (s_idx - s_b)))
                    else:
                        added = float(np.exp(-mu_idx * (s_b - s_idx)))
                if added < best_cost:
                    best_cost = added
                    best_gate = k

            if best_cost <= c_bus:
                local_decisions[idx] = best_gate
                local_blocker_t[best_gate] = s_idx
                local_blocker_c[best_gate] = cls_idx
            else:
                local_decisions[idx] = bus_action

        # Step E: commit ONLY the current arrival's decision.
        action = local_decisions[i]
        assignment[i] = action

        # Step F: realize the action. Update occupancy & cost.
        if action == bus_action:
            n_bus += 1
            total_cost += c_bus
        else:
            if gate_free_at[action] is None:
                # Gate genuinely free at t_now_actual: take it.
                gate_free_at[action] = t_dep_act[i]
                gate_class[action] = cls_i
            else:
                # Gate occupied (the rolling Lim model predicted bus or
                # accepted the risk that the occupant's turnaround is
                # still running). Pay conflict + divert to bus (matching
                # simulator's 'bus' semantics).
                n_conflicts += 1
                total_cost += 1.0
                n_bus += 1
                total_cost += c_bus

    return {
        "horizon_min": horizon_min,
        "n_arrivals": n_f,
        "n_conflicts": n_conflicts,
        "n_bus": n_bus,
        "total_cost": total_cost,
        "mean_cost": total_cost / max(n_f, 1),
        "assignment": assignment,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(c_bus: float = 0.3) -> None:
    print("Rolling-horizon Lim & Wang (2005) at pier D")
    print("=" * 72)

    arrivals = load_active_arrivals()
    print(f"  active arrivals: {len(arrivals)}")

    with open(OUT_DIR / "parameters.json") as f:
        p = json.load(f)
    mu_short = p["mu_short_per_min"]
    mu_long = p["mu_long_per_min"]
    print(f"  mu_S = {mu_short:.5f}/min, mu_L = {mu_long:.5f}/min")

    events, gate_list = load_pier_d_events()
    print(f"  gates: {gate_list}")

    horizons = [60.0, 180.0, 360.0]
    results: list[dict] = []
    for H in horizons:
        print(f"\n--- horizon = {H:.0f} min ---")
        t0 = time.time()
        r = rolling_lim(arrivals, gate_list, mu_short, mu_long, c_bus, H)
        runtime = time.time() - t0
        r["runtime_sec"] = runtime
        results.append(r)
        print(f"  runtime: {runtime:.3f}s")
        print(f"  conflicts: {r['n_conflicts']}, buses: {r['n_bus']}, "
              f"mean cost: {r['mean_cost']:.4f}")

    # Table
    print()
    print("Rolling-horizon Lim summary (c_bus = {:.2f}, c_conf = 1.0):".format(c_bus))
    print("=" * 80)
    print(f"{'horizon':>10}{'arrivals':>10}{'conflicts':>11}{'bus':>6}"
          f"{'total_cost':>13}{'mean_cost':>11}")
    print("-" * 80)
    for r in results:
        print(f"{r['horizon_min']:>9.0f}m{r['n_arrivals']:>10}"
              f"{r['n_conflicts']:>11}{r['n_bus']:>6}"
              f"{r['total_cost']:>13.4f}{r['mean_cost']:>11.4f}")
    print("=" * 80)

    # Save
    with open(OUT_DIR / "lim_rolling_results.json", "w") as f:
        # Strip the assignment lists to keep the file small; keep one
        # representative assignment for inspection.
        compact = []
        for r in results:
            cr = {k: v for k, v in r.items() if k != "assignment"}
            cr["assignment_first10"] = r["assignment"][:10]
            compact.append(cr)
        json.dump({
            "c_bus": c_bus,
            "mu_short": mu_short,
            "mu_long": mu_long,
            "n_arrivals": len(arrivals),
            "results": compact,
        }, f, indent=2)

    with open(OUT_DIR / "lim_rolling_results.txt", "w") as f:
        f.write(f"Rolling-horizon Lim at pier D, c_bus = {c_bus}\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'horizon':>10}{'arrivals':>10}{'conflicts':>11}{'bus':>6}"
                f"{'total_cost':>13}{'mean_cost':>11}\n")
        f.write("-" * 80 + "\n")
        for r in results:
            f.write(f"{r['horizon_min']:>9.0f}m{r['n_arrivals']:>10}"
                    f"{r['n_conflicts']:>11}{r['n_bus']:>6}"
                    f"{r['total_cost']:>13.4f}{r['mean_cost']:>11.4f}\n")
        f.write("=" * 80 + "\n")

    print(f"\nWrote {OUT_DIR}/lim_rolling_results.txt")
    print(f"Wrote {OUT_DIR}/lim_rolling_results.json")


if __name__ == "__main__":
    main(c_bus=0.3)