"""
smdp_solver.py
==============
Build the SMDP for stochastic gate assignment at Pier D and solve it for
the average-cost optimal policy via policy iteration.

The model follows Chapter 4 of the thesis (post-patch):
- State i = (o, e), o in {0,1,2}^|G| occupancy, e in {ARR-S, ARR-L, DEP}.
- Action set: at an arrival, A(i) = G u {g0}; at a departure, empty.
- Conflict probability for assigning to gate k:
      q_k(o) = 0                      if o_k = free,
             = lambda/(lambda + mu_k(o_k))  if occupied.
- Post-action occupancy o': occupied gates "stack" (occupancy unchanged
  when assigning to an occupied gate); free gates take the new arrival's
  class.
- Sojourn after action: tau = 1/Lambda(o') with Lambda summing the arrival
  rate and the turnaround rates of all currently occupied gates.
- Next event: arrival w.p. lambda/Lambda, turnaround completion at gate k
  w.p. mu_k(o'_k)/Lambda. If arrival, class is ARR-S w.p. alpha, else ARR-L.

Algorithm: policy iteration for the average-cost SMDP per Tijms (2003)
Chapter 7. Value determination solves
      V_pi(i) - sum_j p_ij(pi(i)) V_pi(j) = c_i(pi(i)) - g * tau_i(pi(i))
together with V_pi(s_0) = 0 (state s_0 is fixed by convention to a state
with V == 0). Policy improvement:
      pi'(i) = argmin_a { c_i(a) - g tau_i(a) + sum_j p_ij(a) V_pi(j) }.
Iterate until pi stabilizes.

Outputs
-------
- output/policy.npy : array of length |S|, action index per state.
- output/value.npy  : array of length |S|, relative value per state.
- output/g_star.txt : average cost per unit time (minute).
- output/solver_summary.txt : human-readable summary.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------------------------------------------------------------------
# Constants and configuration
# ---------------------------------------------------------------------------
FREE, OCC_S, OCC_L = 0, 1, 2          # occupancy codes
EVT_ARR_S, EVT_ARR_L, EVT_DEP = 0, 1, 2  # event codes

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


@dataclass
class SMDPConfig:
    n_gates: int
    lam: float                # arrival rate (per minute)
    mu_short: float           # short-class turnaround rate
    mu_long: float            # long-class turnaround rate
    alpha: float              # P(next arrival is short class)
    c_bus: float              # bus-stand cost (C_conf normalized to 1)
    c_conf: float = 1.0       # conflict cost reference
    max_iter: int = 50        # policy iteration cap
    g0_action_index: int = -1 # set in build_actions; bus stand is last action

    @classmethod
    def from_parameters_json(cls, path: Path, c_bus: float = 0.3) -> "SMDPConfig":
        with open(path) as f:
            p = json.load(f)
        return cls(
            n_gates=int(p["n_gates"]),
            lam=float(p["lambda_arr_per_min"]),
            mu_short=float(p["mu_short_per_min"]),
            mu_long=float(p["mu_long_per_min"]),
            alpha=float(p["alpha_short"]),
            c_bus=c_bus,
        )


# ---------------------------------------------------------------------------
# State indexing
# ---------------------------------------------------------------------------
def enumerate_occupancies(n_gates: int) -> np.ndarray:
    """Return all 3^n_gates occupancy vectors as an (M, n_gates) int8 array."""
    M = 3 ** n_gates
    out = np.zeros((M, n_gates), dtype=np.int8)
    for idx, vec in enumerate(product((FREE, OCC_S, OCC_L), repeat=n_gates)):
        out[idx] = vec
    return out


def occupancy_to_index(o: np.ndarray) -> int:
    """Pack an occupancy vector to its index in base-3 (gate 0 = most significant)."""
    idx = 0
    for v in o:
        idx = 3 * idx + int(v)
    return idx


def state_index(occ_idx: int, evt: int, n_occ: int) -> int:
    """Combine occupancy index and event into a single state index."""
    return occ_idx * 3 + evt


# ---------------------------------------------------------------------------
# Per-state primitives
# ---------------------------------------------------------------------------
def mu_of(class_code: int, cfg: SMDPConfig) -> float:
    """Turnaround rate for occupancy class code."""
    if class_code == OCC_S:
        return cfg.mu_short
    if class_code == OCC_L:
        return cfg.mu_long
    return 0.0


def total_event_rate(o: np.ndarray, cfg: SMDPConfig) -> float:
    """Lambda(o) = lambda + sum over occupied gates of mu_k(o_k)."""
    rate = cfg.lam
    for v in o:
        rate += mu_of(int(v), cfg)
    return rate


def departure_target_occupancy(o: np.ndarray, k: int) -> np.ndarray:
    """Occupancy after gate k frees (class -> free)."""
    o2 = o.copy()
    o2[k] = FREE
    return o2


def arrival_assignment_occupancy(
    o: np.ndarray, k: int, arrival_class: int
) -> np.ndarray:
    """Post-action occupancy when assigning the new arrival to gate k.

    Stack semantics: if gate k was occupied, occupancy stays as is (the new
    flight is queued, not yet physically there). If it was free, gate k
    takes on the new arrival's class.
    """
    o2 = o.copy()
    if o[k] == FREE:
        o2[k] = arrival_class
    return o2


# ---------------------------------------------------------------------------
# Action sets
# ---------------------------------------------------------------------------
def actions_at_state(evt: int, n_gates: int) -> list[int]:
    """Return list of action indices.

    Convention: actions 0..n_gates-1 are 'assign to contact gate k',
    action n_gates is the bus stand g_0. At a DEP epoch the action set is
    empty; we encode this by returning [] (a single dummy action is added
    later when assembling the policy, since policy iteration needs a valid
    integer for every state).
    """
    if evt == EVT_DEP:
        return []
    return list(range(n_gates + 1))   # 0..n_gates-1 = gates, n_gates = g_0


# ---------------------------------------------------------------------------
# Transition kernel for a fixed state and action
# ---------------------------------------------------------------------------
def state_action_transitions(
    o: np.ndarray, evt: int, action: int, occ_to_idx: dict,
    cfg: SMDPConfig
) -> tuple[float, float, list[tuple[int, float]]]:
    """Compute (immediate cost, sojourn time, list of (next_state, prob)).

    Parameters
    ----------
    o : current occupancy vector.
    evt : current event code.
    action : action index. Ignored if evt == EVT_DEP.
    occ_to_idx : map from packed occupancy index to state-index helper.
    cfg : model config.

    Returns
    -------
    cost : c_i(a)
    tau : tau_i(a) = 1 / Lambda(o')
    transitions : [(j, p_ij), ...] summing to 1.
    """
    n_g = cfg.n_gates

    if evt == EVT_DEP:
        # Departure: deterministic gate-frees, no cost, no action chosen.
        # We need a gate to free. The departing gate is the one whose
        # turnaround "won the race" leading to this DEP epoch. By the
        # time we observe DEP we know which gate it was; we encode this
        # by sampling proportional to the turnaround rates of currently
        # occupied gates. But: under our SMDP, the DEP state is reached
        # by transitions FROM other states, and at THAT moment the gate
        # identity is known and o is updated to reflect the freeing.
        # So in a well-formed reachable DEP state, exactly one gate that
        # was occupied is the "just freed" one... but our state encoding
        # doesn't carry which gate just freed. Resolution: at a DEP
        # state we treat it as a no-op pass-through to the post-DEP
        # occupancy, which is just o (already updated by the transition
        # that brought us here). The next event is sampled from current o.
        cost = 0.0
        o_post = o
    else:
        if action < n_g:
            # Assign to contact gate `action`.
            arrival_class = OCC_S if evt == EVT_ARR_S else OCC_L
            o_post = arrival_assignment_occupancy(o, action, arrival_class)
            mu_k = mu_of(int(o[action]), cfg)
            q_k = 0.0 if o[action] == FREE else cfg.lam / (cfg.lam + mu_k)
            cost = cfg.c_conf * q_k
        else:
            # Bus stand g_0: occupancy unchanged, flat cost.
            o_post = o
            cost = cfg.c_bus

    # Sojourn and next-event distribution from o_post.
    Lam = total_event_rate(o_post, cfg)
    tau = 1.0 / Lam
    transitions: list[tuple[int, float]] = []

    # Next event = arrival, with class drawn by alpha.
    p_arr = cfg.lam / Lam
    occ_idx_post = occupancy_to_index(o_post)
    j_arr_s = state_index(occ_idx_post, EVT_ARR_S, 0)
    j_arr_l = state_index(occ_idx_post, EVT_ARR_L, 0)
    transitions.append((j_arr_s, p_arr * cfg.alpha))
    transitions.append((j_arr_l, p_arr * (1.0 - cfg.alpha)))

    # Next event = departure from gate k (for each occupied gate). The
    # post-event occupancy has gate k freed.
    for k in range(n_g):
        cls = int(o_post[k])
        if cls == FREE:
            continue
        rate = mu_of(cls, cfg)
        p_dep_k = rate / Lam
        o_after_dep = departure_target_occupancy(o_post, k)
        j_dep = state_index(occupancy_to_index(o_after_dep), EVT_DEP, 0)
        transitions.append((j_dep, p_dep_k))

    return cost, tau, transitions


# ---------------------------------------------------------------------------
# Build the full SMDP arrays
# ---------------------------------------------------------------------------
def build_smdp(cfg: SMDPConfig):
    """Enumerate all states, build per-state primitives.

    Returns
    -------
    occs : (M, n_gates) array of occupancies, M = 3^n_gates.
    n_states : 3 * M.
    For each (state, action) we cache:
      cost[s, a], tau[s, a], transitions[s][a] = list of (j, p).
    For DEP states a single dummy 'pass' action is stored at index 0.
    """
    n_g = cfg.n_gates
    occs = enumerate_occupancies(n_g)
    M = occs.shape[0]
    n_states = 3 * M

    n_actions = n_g + 1
    cost = np.zeros((n_states, n_actions), dtype=np.float64)
    tau = np.zeros((n_states, n_actions), dtype=np.float64)
    valid = np.zeros((n_states, n_actions), dtype=bool)
    transitions: list[list[list[tuple[int, float]]]] = [
        [[] for _ in range(n_actions)] for _ in range(n_states)
    ]

    occ_to_idx = {tuple(o): i for i, o in enumerate(occs)}

    for occ_idx in range(M):
        o = occs[occ_idx]
        for evt in (EVT_ARR_S, EVT_ARR_L, EVT_DEP):
            s = state_index(occ_idx, evt, 0)
            if evt == EVT_DEP:
                # Single dummy action at index 0 (bookkeeping pass-through).
                c, t, tr = state_action_transitions(o, evt, 0, occ_to_idx, cfg)
                cost[s, 0] = c
                tau[s, 0] = t
                transitions[s][0] = tr
                valid[s, 0] = True
            else:
                for a in range(n_actions):
                    c, t, tr = state_action_transitions(o, evt, a, occ_to_idx, cfg)
                    cost[s, a] = c
                    tau[s, a] = t
                    transitions[s][a] = tr
                    valid[s, a] = True

    return occs, n_states, cost, tau, valid, transitions


# ---------------------------------------------------------------------------
# Policy evaluation (linear solve)
# ---------------------------------------------------------------------------
def evaluate_policy(
    pi: np.ndarray, cost: np.ndarray, tau: np.ndarray,
    transitions: list[list[list[tuple[int, float]]]],
    n_states: int, anchor: int = 0,
) -> tuple[float, np.ndarray]:
    """Solve the average-cost relative-value system for policy pi.

    Per Tijms (2003) Theorem 7.2.3, for any reference state s_0 the system
        V(i) - sum_j p_ij(pi_i) V(j) + g * tau_i(pi_i) = c_i(pi_i) for all i,
        V(s_0) = 0
    is a square linear system in (V_0, ..., V_{n-1}, g) with n+1 equations
    and n+1 unknowns, and has a unique solution under standard ergodicity
    conditions. We build it as a sparse system of size (n+1) x (n+1) and
    solve with a sparse LU factorization.

    Returns (g, V).
    """
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = np.zeros(n_states + 1, dtype=np.float64)

    g_col = n_states                # g is the (n_states)-th unknown.
    anchor_row = n_states           # extra row pinning V(anchor) = 0.

    # Row i (0..n_states-1): V(i) - sum_j p_ij V(j) + g * tau_i = c_i.
    for i in range(n_states):
        a = pi[i]
        rows.append(i); cols.append(i); data.append(1.0)
        for j, p in transitions[i][a]:
            # Combine on diagonal if j == i; otherwise add a separate entry.
            rows.append(i); cols.append(j); data.append(-p)
        rows.append(i); cols.append(g_col); data.append(tau[i, a])
        rhs[i] = cost[i, a]

    # Anchor row: V(anchor) = 0.
    rows.append(anchor_row); cols.append(anchor); data.append(1.0)
    rhs[anchor_row] = 0.0

    A = sp.coo_matrix(
        (data, (rows, cols)), shape=(n_states + 1, n_states + 1)
    ).tocsc()
    sol = spla.spsolve(A, rhs)
    V = sol[:n_states]
    g = float(sol[n_states])
    return g, V


# ---------------------------------------------------------------------------
# Policy improvement
# ---------------------------------------------------------------------------
def improve_policy(
    V: np.ndarray, g: float, cost: np.ndarray, tau: np.ndarray,
    valid: np.ndarray, transitions: list[list[list[tuple[int, float]]]],
    n_states: int, n_actions: int, pi_current: np.ndarray | None = None,
    tol: float = 1e-9,
) -> np.ndarray:
    """Greedy policy improvement: pi'(i) = argmin_a Q(i, a)
    where Q(i, a) = c(i,a) - g*tau(i,a) + sum_j p_ij(a) V(j).

    Tie-breaking is deterministic and lexicographic on action index: among
    actions whose Q-values are within `tol` of the minimum, pick the
    lowest-indexed action. This is essential for convergence when the
    symmetry of free gates produces large families of equally-good actions
    (any free gate gives the same one-step cost of zero, so the choice is
    pinned only by downstream value differences which often cancel).
    """
    pi_new = np.zeros(n_states, dtype=np.int32)
    for i in range(n_states):
        best_q = np.inf
        best_a = 0
        for a in range(n_actions):
            if not valid[i, a]:
                continue
            q = cost[i, a] - g * tau[i, a]
            for j, p in transitions[i][a]:
                q += p * V[j]
            # Strict less-than with tolerance: equal-within-tol leaves
            # best_a alone, so the lowest index wins.
            if q < best_q - tol:
                best_q = q
                best_a = a
        pi_new[i] = best_a
    return pi_new


# ---------------------------------------------------------------------------
# Policy iteration driver
# ---------------------------------------------------------------------------
def policy_iteration(cfg: SMDPConfig, verbose: bool = True):
    t0 = time.time()
    occs, n_states, cost, tau, valid, transitions = build_smdp(cfg)
    n_actions = cfg.n_gates + 1
    if verbose:
        print(f"[build] |S| = {n_states}, |A| = {n_actions}, "
              f"build time = {time.time()-t0:.2f}s")

    # Initial policy: bus stand at every arrival, dummy 0 at every DEP.
    pi = np.zeros(n_states, dtype=np.int32)
    for i in range(n_states):
        evt = i % 3
        if evt in (EVT_ARR_S, EVT_ARR_L):
            pi[i] = cfg.n_gates  # g_0 index
        else:
            pi[i] = 0

    history = []
    for it in range(cfg.max_iter):
        t1 = time.time()
        g, V = evaluate_policy(pi, cost, tau, transitions, n_states, anchor=0)
        t2 = time.time()
        pi_new = improve_policy(V, g, cost, tau, valid, transitions,
                                n_states, n_actions, pi_current=pi)
        t3 = time.time()
        n_changes = int(np.sum(pi_new != pi))
        history.append({
            "iter": it, "g": g, "n_changes": n_changes,
            "t_eval": t2 - t1, "t_improve": t3 - t2,
        })
        if verbose:
            print(f"[pi] iter {it:2d}: g* = {g:.6f}, "
                  f"changes = {n_changes}, "
                  f"eval = {t2-t1:.2f}s, improve = {t3-t2:.2f}s")
        if n_changes == 0:
            pi = pi_new
            break
        pi = pi_new

    total = time.time() - t0
    if verbose:
        print(f"[done] total = {total:.2f}s, final g* = {g:.6f}")
    return {
        "pi": pi, "V": V, "g_star": g, "history": history,
        "occs": occs, "n_states": n_states, "cfg": cfg,
        "total_time_sec": total,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(c_bus: float = 0.3) -> None:
    cfg = SMDPConfig.from_parameters_json(OUT_DIR / "parameters.json", c_bus=c_bus)
    print(f"Config: lambda={cfg.lam:.5f}, mu_S={cfg.mu_short:.5f}, "
          f"mu_L={cfg.mu_long:.5f}, alpha={cfg.alpha:.3f}, "
          f"c_bus={cfg.c_bus}, n_gates={cfg.n_gates}")

    res = policy_iteration(cfg, verbose=True)
    np.save(OUT_DIR / "policy.npy", res["pi"])
    np.save(OUT_DIR / "value.npy", res["V"])
    with open(OUT_DIR / "g_star.txt", "w") as f:
        f.write(f"{res['g_star']:.10f}\n")

    # Quick policy summary: action distribution.
    pi = res["pi"]
    n_g = cfg.n_gates
    arrivals = pi[(np.arange(res["n_states"]) % 3) != EVT_DEP]
    bus_share = float(np.mean(arrivals == n_g))
    gate_share = float(np.mean(arrivals < n_g))
    summary = (
        f"SMDP solver summary\n"
        f"===================\n"
        f"|S| = {res['n_states']}, |A| (arrival) = {n_g + 1}\n"
        f"Iterations to convergence: {len(res['history'])}\n"
        f"Total wall time: {res['total_time_sec']:.2f}s\n"
        f"Average cost g*: {res['g_star']:.6f} (per minute)\n"
        f"\n"
        f"Optimal arrival policy: bus_stand={bus_share*100:.1f}% "
        f"contact_gate={gate_share*100:.1f}%\n"
    )
    with open(OUT_DIR / "solver_summary.txt", "w") as f:
        f.write(summary)
    print()
    print(summary)


if __name__ == "__main__":
    main(c_bus=0.3)