# Airport Gate Assignment Optimizer

A Markov Decision Process (MDP) model for sequential aircraft-to-gate assignment under uncertainty, using real traffic data from Copenhagen Airport.

Final-semester project for *Markov Decision Theory*, Aarhus University (Spring 2026).

## The Problem

Airports must assign arriving aircraft to gates in real time without full knowledge of future arrivals. Assignments affect passenger walking distances, gate utilization, and operational efficiency. The uncertainty in arrival and departure times makes this a natural fit for a stochastic decision model.

## The Approach

The gate assignment problem is modelled as a semi-Markov Decision Process (SMDP). The project includes:

- **Distributional analysis** of real arrival/departure data from Copenhagen Airport to fit stochastic service time distributions
- **Multiple solver implementations** exploring different formulations and solution methods
- **Monte Carlo simulation** to evaluate policies under realistic traffic conditions
- **Policy comparison** between optimal MDP policies and heuristic strategies

## Repository Structure

```
Markov/
├── Data/
│   └── Trafik_KøbenhavnLufthavn.xlsx   # Real traffic data from CPH
├── Kilder/                               # Academic references (not included)
├── Kode/
│   ├── Distributional analysis.py        # Fit distributions to arrival data
│   ├── empirical fits.py                 # Empirical distribution fitting
│   ├── aoun_solver.py                    # Solver based on Aoun et al. (2014)
│   ├── lim_solver.py                     # Solver based on Lim et al.
│   ├── lim rolling solver.py             # Rolling horizon variant
│   ├── smdp_solver.py                    # Semi-MDP solver
│   ├── simulator.py                      # Gate assignment simulator
│   ├── simulator_buffered.py             # Simulator with buffer zones
│   ├── monte carlo.py                    # Monte Carlo policy evaluation
│   ├── monte carlo peak.py              # MC evaluation under peak traffic
│   ├── sweep.py                          # Parameter sweep analysis
│   ├── Trafik_KøbenhavnLufthavn.xlsx    # Local data copy
│   ├── figures/                          # Generated plots
│   └── output/                           # Solver output
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
```

1. Run `Distributional analysis.py` to analyze the traffic data
2. Run a solver (e.g. `smdp_solver.py`) to compute optimal policies
3. Run `monte carlo.py` to evaluate policies via simulation

## Key Takeaway

Simple heuristics performed well in low-traffic scenarios, but the optimal SMDP policy showed clear gains when gate utilization was high and arrival uncertainty increased. The project highlights when it pays to invest in a full decision-theoretic model versus relying on rules of thumb.

## Tools

Python, NumPy, SciPy, Pandas, Matplotlib
