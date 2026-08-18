"""
simulator_buffered.py
=====================
Same simulator as simulator.py, but with an additional pre-AOBT buffer:
gates are treated as physically free PRE_AOBT_BUFFER_MIN minutes before
AOBT, to reflect the pre-pushback interval during which the gate is
operationally usable even though the data still records "occupied".

Run as a sweep over PRE_AOBT_BUFFER_MIN values to see how the historical
conflict count drops with the buffer; this tests the hypothesis in §5.3
that the 14 historical conflicts are an artefact of binary occupancy
modelling rather than dispatcher mistakes.

Usage
-----
  python simulator_buffered.py

Outputs
-------
  output/simulator_buffered_results.txt  - one block per buffer value tested
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

# Re-use helpers from smdp_solver.py so the simulator's state encoding
# matches the solver's exactly.
from smdp_solver import (
    SMDPConfig, FREE, OCC_S, OCC_L,
    EVT_ARR_S, EVT_ARR_L, EVT_DEP,
    occupancy_to_index,
)

DATA_PATH = Path("Trafik_KøbenhavnLufthavn.xlsx")
OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)
ACTIVE_TURNAROUND_CAP_MIN = 240.0   # match empirical_fits.py

# Treat a gate as physically free a few minutes before AOBT, to reflect
# the pre-pushback interval during which the gate is operationally usable
# even though the data still says occupied. Set to 0.0 to disable.
PRE_AOBT_BUFFER_MIN = 5.0


# ---------------------------------------------------------------------------
# Event stream construction
# ---------------------------------------------------------------------------
@dataclass
class Event:
    time: float          # minutes since start of week
    kind: str            # 'ARR' or 'DEP'
    gate_actual: str     # historical gate code (e.g. 'D102')
    arr_class: int       # OCC_S or OCC_L for ARR; -1 for DEP
    paired_dep_time: float  # for ARR only: matching DEP time, else nan


def load_pier_d_events() -> tuple[list[Event], list[str]]:
    """Build a chronological event stream for pier D.

    Returns (events, gate_list). gate_list is the canonical ordering of
    pier D gates we use to index the occupancy vector.
    """
    df = pd.read_excel(DATA_PATH, sheet_name="Export")
    df = df.rename(columns={"SOBT/SIBT": "scheduled", "AOBT/AIBT": "actual"})
    df["actual"] = pd.to_datetime(df["actual"])
    df["Gate"] = df["Gate"].astype(str)
    df = df[df["Gate"].str.startswith("D")].copy()
    df = df.sort_values("actual").reset_index(drop=True)

    gate_list = sorted(df["Gate"].unique())
    if len(gate_list) != 8:
        raise RuntimeError(f"Expected 8 pier D gates, got {len(gate_list)}: {gate_list}")

    t0 = df["actual"].min()
    df["t_min"] = (df["actual"] - t0).dt.total_seconds() / 60.0

    # Match each ARR with the next DEP at the same gate.
    arr = df[df["Direction"] == "ARR"].copy()
    dep = df[df["Direction"] == "DEP"].copy()
    arr_paired_dep_time = {}
    arr_class = {}
    for gate, arr_g in arr.groupby("Gate"):
        dep_g = dep[dep["Gate"] == gate].sort_values("actual")
        dep_times = dep_g["t_min"].values
        for idx, row in arr_g.iterrows():
            after = dep_times[dep_times > row["t_min"]]
            if len(after) == 0:
                arr_paired_dep_time[idx] = np.nan
                arr_class[idx] = OCC_S  # default; will be filtered out
                continue
            pair_dep = float(after[0])
            duration = pair_dep - row["t_min"]
            arr_paired_dep_time[idx] = pair_dep
            # Use the active-cap and median-split from empirical_fits.
            # If duration > cap -> overnight -> drop (mark with nan to filter)
            if duration > ACTIVE_TURNAROUND_CAP_MIN:
                arr_paired_dep_time[idx] = np.nan
            else:
                # Class by median split. Median = 61.6 min from parameters.json.
                arr_class[idx] = OCC_S if duration <= 61.608 else OCC_L

    # Build event list. Drop ARRs without a usable paired DEP, and drop DEPs
    # whose matching ARR was dropped (since the gate would never get marked
    # as occupied in the simulation).
    valid_arr_idx = {i for i, t in arr_paired_dep_time.items() if not np.isnan(t)}
    valid_dep_times = {arr_paired_dep_time[i] for i in valid_arr_idx}

    events: list[Event] = []
    for idx, row in df.iterrows():
        t = float(row["t_min"])
        if row["Direction"] == "ARR":
            if idx not in valid_arr_idx:
                continue
            events.append(Event(
                time=t, kind="ARR", gate_actual=row["Gate"],
                arr_class=arr_class[idx],
                paired_dep_time=arr_paired_dep_time[idx],
            ))
        else:  # DEP
            if t not in valid_dep_times:
                continue
            events.append(Event(
                time=t, kind="DEP", gate_actual=row["Gate"],
                arr_class=-1, paired_dep_time=np.nan,
            ))
    events.sort(key=lambda e: e.time)
    return events, gate_list


# ---------------------------------------------------------------------------
# Policy interfaces
# ---------------------------------------------------------------------------
def policy_fcfs_no_bus(occupancy: np.ndarray, arr_class: int,
                       n_gates: int) -> int:
    """Lowest-indexed gate, free or not. No bus stand."""
    free = np.where(occupancy == FREE)[0]
    if len(free) > 0:
        return int(free[0])
    # All occupied: take lowest-indexed (forces a conflict).
    return 0


def policy_smdp(occupancy: np.ndarray, arr_class: int, n_gates: int,
                pi: np.ndarray) -> int:
    """Look up the SMDP-optimal action for the current state."""
    occ_idx = occupancy_to_index(occupancy)
    evt = EVT_ARR_S if arr_class == OCC_S else EVT_ARR_L
    s = occ_idx * 3 + evt
    return int(pi[s])


def policy_historical(occupancy: np.ndarray, arr_class: int, n_gates: int,
                      gate_list: list[str], gate_actual: str) -> int:
    """Assign to whatever gate the airport actually used."""
    return gate_list.index(gate_actual)


# ---------------------------------------------------------------------------
# Simulation core
# ---------------------------------------------------------------------------
@dataclass
class SimResult:
    policy: str
    semantics: str             # 'stack' or 'bus'
    n_arrivals: int
    n_conflicts: int           # arrival to occupied gate
    n_bus: int                 # arrival to bus stand
    mean_cost: float           # mean per-arrival cost
    total_cost: float


def simulate(events: list[Event], gate_list: list[str],
             policy_fn, policy_name: str, semantics: str,
             c_bus: float, c_conf: float = 1.0) -> SimResult:
    """Replay the event stream under a given policy and conflict semantics.

    Parameters
    ----------
    semantics : 'stack' or 'bus'
        'stack' = if assigned to occupied gate, count conflict, gate stays as is.
                  Track the assignment so the gate transitions when it eventually
                  frees, but the 'new' flight is invisible (model-mirror).
        'bus'   = if assigned to occupied gate, count conflict AND divert to bus
                  (additional bus cost charged on top of the conflict cost).
    """
    n_g = len(gate_list)
    occupancy = np.zeros(n_g, dtype=np.int8)
    # Track which DEP times correspond to which gate, so we can free
    # gates correctly. Simpler: when we see a DEP at gate g at time t,
    # set occupancy[g] = FREE.

    # In 'stack' semantics, when an arrival is assigned to an occupied
    # gate, the new flight's class is NOT recorded; gate keeps the old
    # class until the old DEP comes through. The new flight's matching
    # DEP just frees the gate (which is fine, freeing FREE = noop).

    # We also need to know what class a gate was assigned to, to update
    # occupancy correctly when the gate is FIRST taken. We track via the
    # ARR event's arr_class.

    n_arr = 0
    n_conflicts = 0
    n_bus = 0
    total_cost = 0.0
    arr_class_at_gate = [None] * n_g   # class currently parked at each gate

    # Build the early-free schedule: each DEP fires its "physically free"
    # event PRE_AOBT_BUFFER_MIN minutes before AOBT. With buffer=0 this
    # collapses to firing at AOBT exactly.
    early_frees = sorted(
        [(ev.time - PRE_AOBT_BUFFER_MIN, ev.gate_actual)
         for ev in events if ev.kind == "DEP"]
    )
    ef_idx = 0

    for ev in events:
        # Process all early-frees that occur before or at this event's time.
        while ef_idx < len(early_frees) and early_frees[ef_idx][0] <= ev.time:
            _, g_name = early_frees[ef_idx]
            g = gate_list.index(g_name)
            occupancy[g] = FREE
            arr_class_at_gate[g] = None
            ef_idx += 1

        if ev.kind == "DEP":
            # The early-free above has already done the work for this gate
            # if buffer > 0. If buffer == 0, redundant assignment is fine.
            g = gate_list.index(ev.gate_actual)
            occupancy[g] = FREE
            arr_class_at_gate[g] = None
            continue

        # ARR
        n_arr += 1
        if policy_name == "historical":
            action = policy_fn(occupancy, ev.arr_class, n_g,
                               gate_list, ev.gate_actual)
        else:
            action = policy_fn(occupancy, ev.arr_class, n_g)

        if action == n_g:
            # Bus stand (only SMDP can produce this, since FCFS-no-bus
            # never returns it and historical never does either).
            n_bus += 1
            total_cost += c_bus
            continue

        if 0 <= action < n_g:
            if occupancy[action] == FREE:
                # Take it.
                occupancy[action] = ev.arr_class
                arr_class_at_gate[action] = ev.arr_class
                # No cost.
            else:
                # Occupied gate -> conflict.
                n_conflicts += 1
                total_cost += c_conf
                if semantics == "bus":
                    # Divert: also charge the bus cost.
                    n_bus += 1
                    total_cost += c_bus
                # Under 'stack' semantics: do nothing else (gate stays in
                # current state; new flight is invisible to occupancy
                # tracking).
                # Under 'bus' semantics: same, gate stays as is (the new
                # flight went to the bus stand, not this gate).
        else:
            raise RuntimeError(f"Unexpected action {action}")

    mean_cost = total_cost / n_arr if n_arr > 0 else 0.0
    return SimResult(
        policy=policy_name, semantics=semantics,
        n_arrivals=n_arr, n_conflicts=n_conflicts, n_bus=n_bus,
        mean_cost=mean_cost, total_cost=total_cost,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(c_bus: float = 0.3) -> None:
    global PRE_AOBT_BUFFER_MIN

    print("Loading event stream...")
    events, gate_list = load_pier_d_events()
    arrivals = [e for e in events if e.kind == "ARR"]
    print(f"  {len(events)} events, {len(arrivals)} usable arrivals on pier D")

    pi = np.load(OUT_DIR / "policy.npy")
    cfg = SMDPConfig.from_parameters_json(OUT_DIR / "parameters.json", c_bus=c_bus)

    policies = [
        ("fcfs_no_bus", lambda o, c, n: policy_fcfs_no_bus(o, c, n)),
        ("smdp",        lambda o, c, n: policy_smdp(o, c, n, pi=pi)),
        ("historical",  lambda o, c, n, gl, ga: policy_historical(o, c, n, gl, ga)),
    ]

    out_lines: list[str] = []
    for buffer_val in [0.0, 2.0, 5.0, 10.0]:
        PRE_AOBT_BUFFER_MIN = buffer_val
        header = f"\nBUFFER = {buffer_val:.1f} min  (c_bus = {c_bus}, c_conf = 1.0)"
        print(header)
        out_lines.append(header)
        line = ("=" * 78)
        print(line); out_lines.append(line)
        line = (f"{'policy':<14}{'semantics':<10}{'arrivals':>10}"
                f"{'conflicts':>11}{'bus':>6}{'total_cost':>12}{'mean_cost':>11}")
        print(line); out_lines.append(line)
        line = "-" * 78
        print(line); out_lines.append(line)
        for policy_name, fn in policies:
            for sem in ("stack", "bus"):
                r = simulate(events, gate_list, fn, policy_name, sem,
                             c_bus=c_bus, c_conf=cfg.c_conf)
                line = (f"{r.policy:<14}{r.semantics:<10}{r.n_arrivals:>10}"
                        f"{r.n_conflicts:>11}{r.n_bus:>6}"
                        f"{r.total_cost:>12.4f}{r.mean_cost:>11.4f}")
                print(line); out_lines.append(line)

    with open(OUT_DIR / "simulator_buffered_results.txt", "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"\nWrote {OUT_DIR}/simulator_buffered_results.txt")


if __name__ == "__main__":
    main(c_bus=0.3)