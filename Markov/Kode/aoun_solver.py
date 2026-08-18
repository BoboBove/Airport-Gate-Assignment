"""
aoun_solver.py
==============
Discrete-time MDP for stochastic gate assignment, in the spirit of
Aoun and El Afia (2014). The model differs from our SMDP in three ways
that match Aoun's formulation:

  1. Decision epochs are equally spaced clock ticks (TICK_MIN minutes
     apart), not flight events. Sojourn between decisions is constant.
  2. State carries gate occupancy and an indicator of whether an arrival
     is awaiting a decision in the current tick. No turnaround-class
     ageing within a tick.
  3. Per-tick conflict probability is computed from the rates over the
     tick window: in a tick of length tau, the probability that a gate
     in class k clears is 1 - exp(-mu_k * tau), and the probability that
     an arrival lands is 1 - exp(-lambda * tau).

Cost structure mirrors our SMDP (Section 4.6) so that the comparison
with the SMDP-optimal policy in Chapter 6 is on identical units:
    c_conf = 1 if assigned to occupied gate, c_bus = c_bus if to g0.

State space
-----------
  o in {0,1,2}^|G| occupancy
  a_pending in {none, ARR-S, ARR-L} : whether an arrival arrived in the
    previous tick and now needs assignment.
Total |S| = 3^|G| * 3 = 19683 for |G| = 8, identical to our SMDP. This
is deliberate: holding the state space fixed isolates the impact of
discrete-time vs semi-Markov dynamics.

Algorithm
---------
Policy iteration (Tijms 2003, Section 6.2): same engine as smdp_solver.py
but with constant tau and per-tick transition kernel.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from smdp_solver import (
    FREE, OCC_S, OCC_L,
    occupancy_to_index, enumerate_occupancies,
)

# In Aoun's discrete model, "event" indicates whether an arrival is pending
# at the current tick. We encode it identically to the SMDP: 0 = ARR-S
# pending, 1 = ARR-L pending, 2 = no arrival pending (analogue of DEP/idle).
EVT_ARR_S, EVT_ARR_L, EVT_IDLE = 0, 1, 2

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)
TICK_MIN = 15.0    # discretization granularity in minutes (Aoun-style)


@dataclass
class AounConfig:
    n_gates: int
    lam: float
    mu_short: float
    mu_long: float
    alpha: float
    c_bus: float
    c_conf: float = 1.0
    tick_min: float = TICK_MIN
    max_iter: int = 50

    @classmethod
    def from_parameters_json(cls, path: Path, c_bus: float = 0.3,
                             tick_min: float = TICK_MIN) -> "AounConfig":
        with open(path) as f:
            p = json.load(f)
        return cls(
            n_gates=int(p["n_gates"]),
            lam=float(p["lambda_arr_per_min"]),
            mu_short=float(p["mu_short_per_min"]),
            mu_long=float(p["mu_long_per_min"]),
            alpha=float(p["alpha_short"]),
            c_bus=c_bus,
            tick_min=tick_min,
        )


def mu_of(c: int, cfg: AounConfig) -> float:
    if c == OCC_S: return cfg.mu_short
    if c == OCC_L: return cfg.mu_long
    return 0.0


def state_index(occ_idx: int, evt: int) -> int:
    return occ_idx * 3 + evt


def actions_at(evt: int, n_gates: int) -> list[int]:
    """Action set: when an arrival is pending, choose any gate or g0."""
    if evt == EVT_IDLE:
        return [n_gates]   # dummy 'wait', encoded as the bus action index
    return list(range(n_gates + 1))


def transitions_for(o: np.ndarray, evt: int, action: int,
                    cfg: AounConfig) -> tuple[float, list[tuple[int, float]]]:
    """One-step cost and next-state distribution under Aoun discretization.

    Mechanics within a tick:
      1. Apply the action: if evt indicates a pending arrival, the
         dispatcher commits to a contact gate or to g0. Pay conflict cost
         if assigned to an occupied gate; pay bus cost if to g0.
      2. Advance one tick: each occupied gate frees independently with
         probability p_free_k = 1 - exp(-mu_k * tau). The arrival counter
         updates: a new arrival lands with probability p_arr = 1 - exp(-lambda * tau),
         and is short with probability alpha, long with probability 1-alpha.

    Aoun simplification: gates do not age within a tick. Conflict
    probability for assigning to occupied gate k is just 1 (the gate is
    occupied at the moment of assignment). The Aoun model trades the
    SMDP's lambda/(lambda+mu_k) racing logic for a simpler decision-time
    rule.
    """
    n_g = cfg.n_gates
    tau = cfg.tick_min

    # Step 1: cost of action.
    cost = 0.0
    o_after_action = o.copy()
    if evt == EVT_IDLE:
        # No pending arrival; action is dummy. No cost.
        pass
    elif action < n_g:
        if o[action] == FREE:
            arrival_class = OCC_S if evt == EVT_ARR_S else OCC_L
            o_after_action[action] = arrival_class
        else:
            cost += cfg.c_conf
            # Aoun: stack semantics, occupancy unchanged.
    else:
        # Bus stand.
        cost += cfg.c_bus

    # Step 2: advance one tick. Compute per-gate clearing probabilities.
    p_free = np.zeros(n_g)
    for k in range(n_g):
        c = int(o_after_action[k])
        if c == FREE:
            p_free[k] = 0.0
        else:
            p_free[k] = 1.0 - np.exp(-mu_of(c, cfg) * tau)
    p_arr = 1.0 - np.exp(-cfg.lam * tau)

    # Enumerate joint outcomes: each occupied gate independently frees
    # with prob p_free[k]; arrival with prob p_arr (class drawn alpha/(1-alpha)).
    # |occupied gates| <= 8 -> at most 256 joint clearing outcomes per state.
    occupied = [k for k in range(n_g) if o_after_action[k] != FREE]
    transitions: list[tuple[int, float]] = []

    # Iterate over subsets of occupied gates that free this tick.
    n_occ = len(occupied)
    for mask in range(1 << n_occ):
        # Probability of this specific clearing pattern.
        p_clear = 1.0
        o_next = o_after_action.copy()
        for j, k in enumerate(occupied):
            if mask & (1 << j):
                p_clear *= p_free[k]
                o_next[k] = FREE
            else:
                p_clear *= (1.0 - p_free[k])
        if p_clear < 1e-15:
            continue
        # Three sub-outcomes: arrival short / long / no arrival.
        occ_next_idx = occupancy_to_index(o_next)
        # arrival short
        p = p_clear * p_arr * cfg.alpha
        if p > 0.0:
            transitions.append((state_index(occ_next_idx, EVT_ARR_S), p))
        # arrival long
        p = p_clear * p_arr * (1.0 - cfg.alpha)
        if p > 0.0:
            transitions.append((state_index(occ_next_idx, EVT_ARR_L), p))
        # no arrival -> idle
        p = p_clear * (1.0 - p_arr)
        if p > 0.0:
            transitions.append((state_index(occ_next_idx, EVT_IDLE), p))

    return cost, transitions


def build_aoun(cfg: AounConfig):
    """Enumerate states and per-state-action primitives for the Aoun MDP."""
    n_g = cfg.n_gates
    occs = enumerate_occupancies(n_g)
    n_states = 3 ** n_g * 3
    n_actions = n_g + 1
    cost = np.zeros((n_states, n_actions))
    valid = np.zeros((n_states, n_actions), dtype=bool)
    transitions: list[list[list[tuple[int, float]]]] = [
        [[] for _ in range(n_actions)] for _ in range(n_states)
    ]
    for occ_idx in range(len(occs)):
        o = occs[occ_idx]
        for evt in (EVT_ARR_S, EVT_ARR_L, EVT_IDLE):
            s = state_index(occ_idx, evt)
            for a in actions_at(evt, n_g):
                c, tr = transitions_for(o, evt, a, cfg)
                cost[s, a] = c
                transitions[s][a] = tr
                valid[s, a] = True
    return n_states, cost, valid, transitions


def evaluate_policy(pi, cost, transitions, n_states, tau, anchor=0):
    """Discrete-time average-cost relative-value system (Tijms 6.2):
        V(i) - sum_j p_ij V(j) + g * tau = c(i, pi(i))     all i
        V(anchor) = 0
    Note: in discrete time tau is constant, but we keep it in the equation
    so g is interpretable per minute (consistent with smdp_solver.py).
    """
    rows, cols, data = [], [], []
    rhs = np.zeros(n_states + 1)
    g_col = n_states
    anchor_row = n_states
    for i in range(n_states):
        a = pi[i]
        rows.append(i); cols.append(i); data.append(1.0)
        for j, p in transitions[i][a]:
            rows.append(i); cols.append(j); data.append(-p)
        rows.append(i); cols.append(g_col); data.append(tau)
        rhs[i] = cost[i, a]
    rows.append(anchor_row); cols.append(anchor); data.append(1.0)
    rhs[anchor_row] = 0.0
    A = sp.coo_matrix((data, (rows, cols)),
                      shape=(n_states + 1, n_states + 1)).tocsc()
    sol = spla.spsolve(A, rhs)
    return float(sol[n_states]), sol[:n_states]


def improve_policy(V, g, cost, valid, transitions, n_states, n_actions, tau,
                   tol=1e-9):
    """Greedy improvement with deterministic lex tie-breaking on action index."""
    pi_new = np.zeros(n_states, dtype=np.int32)
    for i in range(n_states):
        best_q = np.inf
        best_a = 0
        for a in range(n_actions):
            if not valid[i, a]:
                continue
            q = cost[i, a] - g * tau
            for j, p in transitions[i][a]:
                q += p * V[j]
            if q < best_q - tol:
                best_q = q
                best_a = a
        pi_new[i] = best_a
    return pi_new


def policy_iteration_aoun(cfg: AounConfig, verbose=True):
    t0 = time.time()
    n_states, cost, valid, transitions = build_aoun(cfg)
    n_actions = cfg.n_gates + 1
    if verbose:
        print(f"[aoun build] |S|={n_states}, tick={cfg.tick_min}min, "
              f"build={time.time()-t0:.1f}s")

    # Initial: bus when arrival pending, dummy when idle.
    pi = np.zeros(n_states, dtype=np.int32)
    for i in range(n_states):
        evt = i % 3
        pi[i] = cfg.n_gates  # action n_gates = bus or 'wait' depending on evt

    history = []
    for it in range(cfg.max_iter):
        t1 = time.time()
        g, V = evaluate_policy(pi, cost, transitions, n_states, cfg.tick_min)
        t2 = time.time()
        pi_new = improve_policy(V, g, cost, valid, transitions,
                                n_states, n_actions, cfg.tick_min)
        t3 = time.time()
        n_changes = int(np.sum(pi_new != pi))
        history.append({"iter": it, "g": g, "n_changes": n_changes})
        if verbose:
            print(f"[aoun pi] iter {it:2d}: g={g:.6e} per min, "
                  f"changes={n_changes}, eval={t2-t1:.1f}s, imp={t3-t2:.1f}s")
        if n_changes == 0:
            pi = pi_new
            break
        pi = pi_new
    return {"pi": pi, "V": V, "g_star": g, "history": history,
            "n_states": n_states, "cfg": cfg}


# ---------------------------------------------------------------------------
# Aoun policy adapter for the simulator
# ---------------------------------------------------------------------------
def aoun_policy_lookup_factory(pi_aoun: np.ndarray, n_gates: int):
    """Wrap the Aoun policy so simulator.simulate() can call it like an
    SMDP policy. The simulator's interface gives us (occupancy, arr_class,
    n_gates) at the moment a flight arrives. We pretend it's the start of
    a new tick with that arrival pending and look up the action."""
    def fn(occ: np.ndarray, arr_class: int, n_g: int) -> int:
        from smdp_solver import occupancy_to_index
        evt = EVT_ARR_S if arr_class == OCC_S else EVT_ARR_L
        s = occupancy_to_index(occ) * 3 + evt
        return int(pi_aoun[s])
    return fn


# ---------------------------------------------------------------------------
# Main: solve Aoun + run simulator + print Ch.6 row
# ---------------------------------------------------------------------------
def main(c_bus: float = 0.3, tick_min: float = TICK_MIN) -> None:
    cfg = AounConfig.from_parameters_json(
        OUT_DIR / "parameters.json", c_bus=c_bus, tick_min=tick_min,
    )
    print(f"Aoun MDP: tick={tick_min} min, c_bus={c_bus}, "
          f"lambda={cfg.lam:.5f}, mu_S={cfg.mu_short:.5f}, "
          f"mu_L={cfg.mu_long:.5f}")

    res = policy_iteration_aoun(cfg, verbose=True)
    pi_aoun = res["pi"]

    # Bus share (over arrival states only).
    arr_states = (np.arange(res["n_states"]) % 3) != EVT_IDLE
    bus_share = float((pi_aoun[arr_states] == cfg.n_gates).mean())
    print(f"Aoun bus share over arrival states = {bus_share*100:.2f}%")

    # Run simulator.
    from simulator import (
        load_pier_d_events, simulate,
        policy_fcfs_no_bus, policy_smdp, policy_historical,
    )

    events, gate_list = load_pier_d_events()

    # Need our SMDP policy too for side-by-side.
    pi_smdp = np.load(OUT_DIR / "policy.npy")

    aoun_fn = aoun_policy_lookup_factory(pi_aoun, cfg.n_gates)

    print("\nSimulator: replay 7 days under each policy (semantics='bus')")
    print("=" * 80)
    print(f"{'policy':<14}{'arrivals':>10}{'conflicts':>11}"
          f"{'bus':>6}{'total_cost':>12}{'mean_cost':>11}")
    print("-" * 80)
    for name, fn in [
        ("fcfs_no_bus", lambda o, c, n: policy_fcfs_no_bus(o, c, n)),
        ("aoun_mdp",    aoun_fn),
        ("smdp",        lambda o, c, n: policy_smdp(o, c, n, pi=pi_smdp)),
        ("historical",  lambda o, c, n, gl, ga: policy_historical(o, c, n, gl, ga)),
    ]:
        r = simulate(events, gate_list, fn, name, "bus",
                     c_bus=c_bus, c_conf=1.0)
        print(f"{r.policy:<14}{r.n_arrivals:>10}{r.n_conflicts:>11}"
              f"{r.n_bus:>6}{r.total_cost:>12.4f}{r.mean_cost:>11.4f}")

    print("=" * 80)
    print(f"Aoun g* = {res['g_star']:.6e} per min "
          f"(SMDP g* was 2.575321e-06 at the same c_bus)")

    # Save artefacts.
    np.save(OUT_DIR / "policy_aoun.npy", pi_aoun)
    with open(OUT_DIR / "g_star_aoun.txt", "w") as f:
        f.write(f"{res['g_star']:.10e}\n")


if __name__ == "__main__":
    main(c_bus=0.3, tick_min=TICK_MIN)