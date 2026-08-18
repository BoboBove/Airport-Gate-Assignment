"""
lim_solver.py
=============
Static integer program in the spirit of Lim and Wang (2005), "Robust
Airport Gate Assignment". Assigns all 114 active arrivals at pier D to
contact gates (or the bus stand) before the seven-day window begins,
using the full SCHEDULED block-time information that the SMDP cannot
see.

Lim and Wang's idea
-------------------
Their formulation is a nonlinear IP that minimizes expected schedule
overlaps, with the overlap probability given by an "estimation function"
f(t_gap) that decreases in the scheduled gap between two flights at the
same gate. Lim and Wang propose several candidate decreasing functions.

What we do
----------
We follow the same skeleton (static, full-schedule-visibility, pairwise
overlap probabilities) but derive the estimation function from our own
fitted distributions rather than picking one from a candidate family.
This is more principled than the original paper for our setting.

Estimation function
-------------------
For two consecutive flights A -> B at the same contact gate, the
scheduled gap between A's scheduled off-block (SOBT_A) and B's scheduled
in-block (SIBT_B) is g_AB. The overlap probability is the probability
that the realized turnaround of A and the realized arrival timing of B
combine to make B's AIBT fall before A's AOBT.

Under our exponential turnaround model, A's actual departure occurs at
SIBT_A + T_A where T_A ~ Exp(mu_A) (class-dependent rate). Similarly,
B's actual arrival is approximately SIBT_B + delta_B for small delay
delta_B. Treating the arrival noise as small relative to the turnaround
variance (consistent with our SMDP framing), the overlap probability is

    f(g_AB) = P(T_A > g_AB + (SIBT_A - SIBT_B + g_AB))
            = P(T_A > scheduled_turnaround_A + g_AB)
            = exp(-mu_A * (scheduled_turnaround_A + g_AB))

Wait. Let me redo this more carefully.

Let:
  s_A = SIBT_A    (A scheduled in-block)
  d_A = SOBT_A    (A scheduled off-block)
  T_A = realized turnaround of A, exponential with rate mu_A
  realized_AOBT_A = s_A + T_A  (actual departure)
  s_B = SIBT_B    (B scheduled in-block, > d_A)
  realized_AIBT_B = s_B + epsilon_B (small arrival noise; ignore)

Conflict iff realized_AOBT_A > realized_AIBT_B
       iff s_A + T_A > s_B
       iff T_A > s_B - s_A
       iff T_A > scheduled_turnaround_A + g_AB
where scheduled_turnaround_A = d_A - s_A and g_AB = s_B - d_A.

So:
    f_AB = P(T_A > (d_A - s_A) + (s_B - d_A))
         = P(T_A > s_B - s_A)
         = exp(-mu_A * (s_B - s_A))

This is the estimation function: probability of conflict between A and
B at the same gate given their scheduled in-block times. Decreases
exponentially in the gap, exactly the qualitative shape Lim and Wang
prescribe.

For B's class we don't need it (B's turnaround starts only after B
arrives; if A is still there, B takes the conflict regardless of B's
own duration).

The IP
------
Decision variables:
    x[i,k] = 1 if flight i assigned to contact gate k
    x[i,bus] = 1 if flight i assigned to the bus stand
Each flight assigned to exactly one place: sum_k x[i,k] + x[i,bus] = 1.
Objective:
    minimize sum over pairs (i,j) at the same contact gate of f_ij * x[i,k] * x[j,k]
           + c_bus * sum over i of x[i,bus]
Linearization: introduce y[i,j,k] = x[i,k] AND x[j,k] for each ordered
pair on the same gate. Standard linearization with three constraints
per (i,j,k):
    y <= x[i,k], y <= x[j,k], y >= x[i,k] + x[j,k] - 1
For our problem size (114 flights x 8 gates) this is small for Gurobi.

Output
------
- output/policy_lim.json: the assignment {flight_index: gate_or_bus}
- prints the simulator-style table comparing FCFS / Aoun / SMDP / Lim / historical
"""

from __future__ import annotations

import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

try:
    from gurobipy import Model, GRB, quicksum
    HAVE_GUROBI = True
except ImportError:
    HAVE_GUROBI = False

from smdp_solver import FREE, OCC_S, OCC_L
from simulator import (
    load_pier_d_events, ACTIVE_TURNAROUND_CAP_MIN, simulate,
    policy_fcfs_no_bus, policy_smdp, policy_historical,
)

DATA_PATH = Path("Trafik_KøbenhavnLufthavn.xlsx")
OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1: build the active-arrival table with scheduled and class info
# ---------------------------------------------------------------------------
def load_active_arrivals():
    """Return a DataFrame of the 114 active arrivals at pier D, with
    scheduled and actual block times, gate (historical) and class.

    Mirrors the active-turnaround filter in simulator.py / empirical_fits.py.
    """
    df = pd.read_excel(DATA_PATH, sheet_name="Export")
    df = df.rename(columns={"SOBT/SIBT": "scheduled", "AOBT/AIBT": "actual"})
    df["scheduled"] = pd.to_datetime(df["scheduled"])
    df["actual"] = pd.to_datetime(df["actual"])
    df["Gate"] = df["Gate"].astype(str)
    df = df[df["Gate"].str.startswith("D")].copy()
    df = df.sort_values("actual").reset_index(drop=True)

    t0 = df["actual"].min()
    df["t_actual_min"] = (df["actual"] - t0).dt.total_seconds() / 60.0
    df["t_sched_min"] = (df["scheduled"] - t0).dt.total_seconds() / 60.0

    # Match each ARR with the next DEP at the same gate.
    arr = df[df["Direction"] == "ARR"].copy()
    dep = df[df["Direction"] == "DEP"].copy()

    rows = []
    for gate, arr_g in arr.groupby("Gate"):
        dep_g = dep[dep["Gate"] == gate].sort_values("actual")
        for idx, row in arr_g.iterrows():
            after = dep_g[dep_g["t_actual_min"] > row["t_actual_min"]]
            if len(after) == 0:
                continue
            d_row = after.iloc[0]
            duration = d_row["t_actual_min"] - row["t_actual_min"]
            if duration > ACTIVE_TURNAROUND_CAP_MIN:
                continue
            cls = OCC_S if duration <= 61.608 else OCC_L
            rows.append({
                "arr_idx": int(idx),
                "gate_actual": gate,
                "t_arr_actual": float(row["t_actual_min"]),
                "t_arr_sched": float(row["t_sched_min"]),
                "t_dep_actual": float(d_row["t_actual_min"]),
                "t_dep_sched": float(d_row["t_sched_min"]),
                "class": cls,
                "duration_actual": float(duration),
                "duration_sched": float(d_row["t_sched_min"] - row["t_sched_min"]),
            })
    out = pd.DataFrame(rows).sort_values("t_arr_actual").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Step 2: estimation function (exp tail of turnaround)
# ---------------------------------------------------------------------------
def estimation_f(arr_a, arr_b, mu_short: float, mu_long: float) -> float:
    """Probability that flight A's turnaround extends past flight B's
    scheduled in-block, given they share a contact gate and B is
    scheduled after A.

    f_AB = exp(-mu_A * (s_B - s_A))
    where s = scheduled in-block time and mu_A is determined by A's class.
    """
    if arr_b["t_arr_sched"] <= arr_a["t_arr_sched"]:
        return 0.0   # B not after A; no overlap risk in this direction.
    mu = mu_short if arr_a["class"] == OCC_S else mu_long
    gap_sched = arr_b["t_arr_sched"] - arr_a["t_arr_sched"]
    return float(np.exp(-mu * gap_sched))


# ---------------------------------------------------------------------------
# Step 3: solve the static IP with Gurobi
# ---------------------------------------------------------------------------
def lim_greedy_heuristic(arrivals: pd.DataFrame, mu_short: float,
                          mu_long: float, c_bus: float,
                          gate_list: list[str]) -> tuple[list[int], float]:
    """Sequential greedy assignment in the spirit of Lim and Wang (2005).

    Sort flights by scheduled in-block time. For each flight in turn,
    compute the expected added conflict cost of assigning it to each
    contact gate (sum of estimation-function values against flights
    already on that gate, in either direction). Assign to whichever
    contact gate has the smallest added cost; if every gate's added
    cost exceeds c_bus, assign to the bus stand instead.

    The estimation function is the same exp(-mu_A * (s_B - s_A)) used in
    the IP formulation. Lim and Wang's original paper uses tabu search
    over similar local moves; this heuristic captures the static,
    full-schedule-visibility character of their approach without
    claiming global optimality.

    Returns
    -------
    assignment : list of length n_flights, with values in {0..n_gates-1, n_gates}.
                 Indexed by the original DataFrame row order (not by sorted order).
    objective  : total expected conflict cost + c_bus * (n bus assignments)
    """
    n_f = len(arrivals)
    n_g = len(gate_list)
    bus_action = n_g

    s_arr = arrivals["t_arr_sched"].to_numpy()
    classes = arrivals["class"].to_numpy()

    # Process flights in order of scheduled in-block time.
    order = np.argsort(s_arr, kind="stable")

    # gate_contents[k] = list of flight indices (original) assigned to gate k.
    gate_contents: list[list[int]] = [[] for _ in range(n_g)]
    assignment = [None] * n_f

    objective = 0.0

    for i in order:
        s_i = s_arr[i]
        cls_i = classes[i]
        mu_i = mu_short if cls_i == OCC_S else mu_long

        # Compute added cost of putting i on each contact gate.
        best_gate, best_cost = None, float("inf")
        for k in range(n_g):
            added = 0.0
            for j in gate_contents[k]:
                s_j = s_arr[j]
                cls_j = classes[j]
                # Both directions: i could conflict with j and vice versa.
                if s_i > s_j:
                    mu_j = mu_short if cls_j == OCC_S else mu_long
                    added += float(np.exp(-mu_j * (s_i - s_j)))
                elif s_j > s_i:
                    added += float(np.exp(-mu_i * (s_j - s_i)))
            if added < best_cost:
                best_cost = added
                best_gate = k

        # Assign to best gate if added cost < c_bus, else bus.
        if best_cost <= c_bus:
            assignment[i] = best_gate
            gate_contents[best_gate].append(i)
            objective += best_cost
        else:
            assignment[i] = bus_action
            objective += c_bus

    return assignment, objective


def solve_lim_ip(arrivals: pd.DataFrame, mu_short: float, mu_long: float,
                 c_bus: float, gate_list: list[str],
                 warm_start: list[int] | None = None,
                 time_limit_sec: float = 1800.0):
    """Solve Lim's static IP for the active arrivals, exact within the
    time limit. Returns the assignment as a list of action indices.

    Formulation: binary quadratic IP. The objective
        sum over pairs (i,j) and gates k of f_ij * x[i,k] * x[j,k]
            + c_bus * sum over i of x[i, bus]
    is quadratic in the binary x's; Gurobi handles it natively. We seed
    the solver with the heuristic solution (warm_start) when provided,
    which is critical for getting a small optimality gap in reasonable
    time on this dense quadratic instance.
    """
    if not HAVE_GUROBI:
        raise RuntimeError("Gurobi not available. Install gurobipy with a license.")

    n_f = len(arrivals)
    n_g = len(gate_list)
    bus_action = n_g

    s_arr = arrivals["t_arr_sched"].to_numpy()
    classes = arrivals["class"].to_numpy()

    # Pairs whose estimation-function value is non-negligible.
    max_gap = 12.0 * (1.0 / mu_long)
    overlap_probs: dict[tuple[int, int], float] = {}
    for i in range(n_f):
        for j in range(n_f):
            if i == j:
                continue
            gap = s_arr[j] - s_arr[i]
            if gap <= 0.0 or gap > max_gap:
                continue
            mu = mu_short if classes[i] == OCC_S else mu_long
            f = float(np.exp(-mu * gap))
            if f > 1e-6:
                overlap_probs[(i, j)] = f
    print(f"  IP: pairs with f > 1e-6: {len(overlap_probs)}")

    m = Model("lim_static")
    m.setParam("OutputFlag", 1)
    m.setParam("TimeLimit", time_limit_sec)
    m.setParam("MIPFocus", 1)            # focus on finding good feasible solutions
    m.setParam("Cuts", 2)                # aggressive cut generation
    m.setParam("Heuristics", 0.2)        # spend more time on heuristics

    x = m.addVars(n_f, n_g + 1, vtype=GRB.BINARY, name="x")
    for i in range(n_f):
        m.addConstr(quicksum(x[i, k] for k in range(n_g + 1)) == 1)

    # Warm-start with the heuristic if provided.
    if warm_start is not None:
        for i, k in enumerate(warm_start):
            for kk in range(n_g + 1):
                x[i, kk].Start = 1.0 if kk == k else 0.0

    quad = 0
    for (i, j), f in overlap_probs.items():
        for k in range(n_g):
            quad += f * x[i, k] * x[j, k]
    bus_cost = c_bus * quicksum(x[i, bus_action] for i in range(n_f))

    m.setObjective(quad + bus_cost, GRB.MINIMIZE)
    m.optimize()

    if m.status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
        raise RuntimeError(f"Gurobi did not reach optimum or time limit: status={m.status}")
    final_gap = m.MIPGap if m.status == GRB.TIME_LIMIT else 0.0
    if m.status == GRB.TIME_LIMIT:
        print(f"  IP: hit {time_limit_sec}s time limit; gap = {final_gap:.4f}")
    else:
        print(f"  IP: solved to optimality")

    assignment = []
    for i in range(n_f):
        choice = None
        for k in range(n_g + 1):
            if x[i, k].X > 0.5:
                choice = k; break
        assignment.append(choice)

    return assignment, m.ObjVal, final_gap
    """Solve Lim's static IP for the active arrivals. Returns the
    assignment as a list of action indices (0..n_gates-1 for contact
    gates, n_gates for bus stand), one per flight.

    Formulation: binary quadratic IP. The objective
        sum over pairs (i,j) and gates k of f_ij * x[i,k] * x[j,k]
            + c_bus * sum over i of x[i, bus]
    is quadratic in the binary x's. Gurobi handles binary quadratic
    objectives directly; we do not linearize.
    """
    if not HAVE_GUROBI:
        raise RuntimeError("Gurobi not available. Install gurobipy with a license.")

    n_f = len(arrivals)
    n_g = len(gate_list)
    bus_action = n_g

    # Pre-compute schedule and class arrays for fast access.
    s_arr = arrivals["t_arr_sched"].to_numpy()
    classes = arrivals["class"].to_numpy()

    # Build pairwise overlap probabilities. Exploit the exponential decay:
    # f(gap) = exp(-mu_A * gap), so for gap > 12*mean_turnaround the
    # contribution is below 1e-6 even for the slow class. Only consider
    # pairs whose scheduled gap is plausibly conflicting.
    max_gap = 12.0 * (1.0 / mu_long)   # ~25 hours; well past all relevant gaps
    overlap_probs: dict[tuple[int, int], float] = {}
    for i in range(n_f):
        for j in range(n_f):
            if i == j:
                continue
            gap = s_arr[j] - s_arr[i]
            if gap <= 0.0 or gap > max_gap:
                continue
            mu = mu_short if classes[i] == OCC_S else mu_long
            f = float(np.exp(-mu * gap))
            if f > 1e-6:
                overlap_probs[(i, j)] = f

    print(f"  pairs with f > 1e-6: {len(overlap_probs)}")

    m = Model("lim_static")
    m.setParam("OutputFlag", 0)
    m.setParam("TimeLimit", 120)   # 2-minute cap

    # x[i, k] = 1 if flight i goes to location k (gates 0..n_g-1, or bus = n_g).
    x = m.addVars(n_f, n_g + 1, vtype=GRB.BINARY, name="x")

    # Each flight to exactly one location.
    for i in range(n_f):
        m.addConstr(quicksum(x[i, k] for k in range(n_g + 1)) == 1)

    # Quadratic objective: pairwise overlap on each gate + bus cost.
    # Build the QuadExpr term by term.
    quad = 0
    for (i, j), f in overlap_probs.items():
        for k in range(n_g):
            quad += f * x[i, k] * x[j, k]
    bus_cost = c_bus * quicksum(x[i, bus_action] for i in range(n_f))

    m.setObjective(quad + bus_cost, GRB.MINIMIZE)
    m.optimize()

    if m.status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
        raise RuntimeError(f"Gurobi did not reach optimum or time limit: status={m.status}")
    if m.status == GRB.TIME_LIMIT:
        print(f"  WARN: Gurobi hit 120s time limit; using best found solution "
              f"(gap={m.MIPGap:.4f})")

    assignment = []
    for i in range(n_f):
        choice = None
        for k in range(n_g + 1):
            if x[i, k].X > 0.5:
                choice = k; break
        assignment.append(choice)

    return assignment, m.ObjVal


# ---------------------------------------------------------------------------
# Step 4: simulator adapter for Lim's static assignment
# ---------------------------------------------------------------------------
def lim_policy_factory(arrivals: pd.DataFrame, assignment: list[int]):
    """Return a closure that the simulator can call. The assignment is
    keyed by the flight's actual arrival time, so we look up by t_arr.
    """
    by_time = {round(arrivals.iloc[i]["t_arr_actual"], 4): assignment[i]
               for i in range(len(arrivals))}

    def fn(occupancy, arr_class, n_gates, t_arr_actual):
        key = round(t_arr_actual, 4)
        return by_time.get(key, n_gates)  # default to bus if unmatched
    return fn


def simulate_lim(events, gate_list, arrivals, assignment, c_bus):
    """Replay events under Lim's static assignment. The Lim policy
    ignores the live occupancy and uses its precomputed assignment.
    Conflict and bus accounting matches simulator.simulate() with bus
    semantics (occupied gate = pay conflict cost AND divert to bus).
    """
    n_g = len(gate_list)
    occupancy = np.zeros(n_g, dtype=np.int8)

    # Index assignment by flight's actual arrival time.
    by_time = {round(arrivals.iloc[i]["t_arr_actual"], 4): assignment[i]
               for i in range(len(arrivals))}

    n_arr = 0
    n_conflicts = 0
    n_bus = 0
    total_cost = 0.0

    # Build early-free schedule (= AOBT events; PRE_AOBT_BUFFER = 0 here).
    early_frees = sorted(
        [(ev.time, ev.gate_actual) for ev in events if ev.kind == "DEP"]
    )
    ef_idx = 0

    for ev in events:
        while ef_idx < len(early_frees) and early_frees[ef_idx][0] <= ev.time:
            _, g_name = early_frees[ef_idx]
            g = gate_list.index(g_name)
            occupancy[g] = FREE
            ef_idx += 1

        if ev.kind == "DEP":
            g = gate_list.index(ev.gate_actual)
            occupancy[g] = FREE
            continue

        n_arr += 1
        action = by_time.get(round(ev.time, 4))
        if action is None:
            # Flight not in active-arrival sample (e.g. overnight stays).
            # Skip: we only score on the 114 active arrivals.
            n_arr -= 1
            continue

        if action == n_g:
            n_bus += 1
            total_cost += c_bus
        elif 0 <= action < n_g:
            if occupancy[action] == FREE:
                occupancy[action] = ev.arr_class
            else:
                n_conflicts += 1
                total_cost += 1.0
                n_bus += 1
                total_cost += c_bus
        else:
            raise RuntimeError(f"Bad action {action}")

    return {
        "policy": "lim",
        "n_arrivals": n_arr,
        "n_conflicts": n_conflicts,
        "n_bus": n_bus,
        "total_cost": total_cost,
        "mean_cost": total_cost / max(n_arr, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(c_bus: float = 0.3, run_ip: bool = True,
         ip_time_limit_sec: float = 1800.0) -> None:
    print(f"Lim static assignment at pier D, c_bus = {c_bus}")
    print("=" * 72)

    arrivals = load_active_arrivals()
    print(f"  active arrivals: {len(arrivals)}")
    with open(OUT_DIR / "parameters.json") as f:
        p = json.load(f)
    mu_short = p["mu_short_per_min"]
    mu_long = p["mu_long_per_min"]
    print(f"  mu_S = {mu_short:.5f}/min, mu_L = {mu_long:.5f}/min")

    events, gate_list = load_pier_d_events()

    # Step 1: heuristic. Sub-second.
    print("\n--- Lim sequential greedy heuristic ---")
    import time
    t0 = time.time()
    h_assignment, h_obj = lim_greedy_heuristic(
        arrivals, mu_short, mu_long, c_bus, gate_list
    )
    print(f"  runtime: {time.time()-t0:.3f}s")
    print(f"  heuristic objective: {h_obj:.4f}")
    n_bus_h = sum(1 for a in h_assignment if a == len(gate_list))
    print(f"  heuristic plan: {n_bus_h} bus + "
          f"{len(arrivals) - n_bus_h} contact-gate assignments")

    # Step 2: IP, warm-started. Long runtime tolerated.
    ip_assignment = None
    ip_gap = None
    if run_ip and HAVE_GUROBI:
        print(f"\n--- Lim IP (warm-started, time limit {ip_time_limit_sec:.0f}s) ---")
        t0 = time.time()
        ip_assignment, ip_obj, ip_gap = solve_lim_ip(
            arrivals, mu_short, mu_long, c_bus, gate_list,
            warm_start=h_assignment, time_limit_sec=ip_time_limit_sec,
        )
        print(f"  runtime: {time.time()-t0:.1f}s")
        print(f"  IP objective: {ip_obj:.4f} (gap {ip_gap:.4%})")
        n_bus_ip = sum(1 for a in ip_assignment if a == len(gate_list))
        print(f"  IP plan: {n_bus_ip} bus + "
              f"{len(arrivals) - n_bus_ip} contact-gate assignments")
        if ip_obj > h_obj * 1.001:
            print(f"  WARN: IP objective {ip_obj:.4f} > heuristic {h_obj:.4f}; "
                  "warm-start should have prevented this.")

    # Persist both assignments.
    with open(OUT_DIR / "policy_lim.json", "w") as f:
        json.dump({
            "c_bus": c_bus,
            "heuristic": {
                "objective": h_obj,
                "assignment": h_assignment,
                "n_bus": n_bus_h,
            },
            "ip": None if ip_assignment is None else {
                "objective": ip_obj,
                "gap": ip_gap,
                "assignment": ip_assignment,
                "n_bus": sum(1 for a in ip_assignment if a == len(gate_list)),
            },
            "gate_list": gate_list,
        }, f, indent=2)

    # Pick which Lim assignment to use for the simulator: the IP if it's
    # better than the heuristic, else the heuristic.
    if ip_assignment is not None:
        lim_choice_label = "lim_ip" if ip_obj <= h_obj else "lim_heur"
        lim_assignment = ip_assignment if ip_obj <= h_obj else h_assignment
    else:
        lim_choice_label = "lim_heur"
        lim_assignment = h_assignment

    # Replay all policies for the comparison table.
    pi_smdp = np.load(OUT_DIR / "policy.npy")
    try:
        pi_aoun = np.load(OUT_DIR / "policy_aoun.npy")
        have_aoun = True
    except FileNotFoundError:
        have_aoun = False

    print()
    print("Simulator (semantics='bus'), 7 days:")
    print("=" * 80)
    print(f"{'policy':<14}{'arrivals':>10}{'conflicts':>11}"
          f"{'bus':>6}{'total_cost':>12}{'mean_cost':>11}")
    print("-" * 80)

    for name, fn in [
        ("fcfs_no_bus", lambda o, c, n: policy_fcfs_no_bus(o, c, n)),
        ("smdp",        lambda o, c, n: policy_smdp(o, c, n, pi=pi_smdp)),
    ]:
        r = simulate(events, gate_list, fn, name, "bus", c_bus, 1.0)
        print(f"{r.policy:<14}{r.n_arrivals:>10}{r.n_conflicts:>11}"
              f"{r.n_bus:>6}{r.total_cost:>12.4f}{r.mean_cost:>11.4f}")

    if have_aoun:
        from aoun_solver import aoun_policy_lookup_factory
        aoun_fn = aoun_policy_lookup_factory(pi_aoun, len(gate_list))
        r = simulate(events, gate_list, aoun_fn, "aoun_mdp", "bus", c_bus, 1.0)
        print(f"{r.policy:<14}{r.n_arrivals:>10}{r.n_conflicts:>11}"
              f"{r.n_bus:>6}{r.total_cost:>12.4f}{r.mean_cost:>11.4f}")

    # Lim heuristic
    rh = simulate_lim(events, gate_list, arrivals, h_assignment, c_bus)
    print(f"{'lim_heur':<14}{rh['n_arrivals']:>10}{rh['n_conflicts']:>11}"
          f"{rh['n_bus']:>6}{rh['total_cost']:>12.4f}{rh['mean_cost']:>11.4f}")

    # Lim IP (if run)
    if ip_assignment is not None:
        rip = simulate_lim(events, gate_list, arrivals, ip_assignment, c_bus)
        print(f"{'lim_ip':<14}{rip['n_arrivals']:>10}{rip['n_conflicts']:>11}"
              f"{rip['n_bus']:>6}{rip['total_cost']:>12.4f}{rip['mean_cost']:>11.4f}")

    r = simulate(events, gate_list, policy_historical, "historical", "bus",
                 c_bus, 1.0)
    print(f"{r.policy:<14}{r.n_arrivals:>10}{r.n_conflicts:>11}"
          f"{r.n_bus:>6}{r.total_cost:>12.4f}{r.mean_cost:>11.4f}")

    print("=" * 80)


if __name__ == "__main__":
    # run_ip=True will run the IP for up to 30 minutes. Set to False to
    # skip the IP and use the heuristic only (sub-second).
    main(c_bus=0.3, run_ip=True, ip_time_limit_sec=1800.0)