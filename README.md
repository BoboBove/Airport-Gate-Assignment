# Airport Gate Assignment Optimizer

A Markov Decision Process (MDP) model for sequential aircraft-to-gate assignment under uncertainty, solved via dynamic programming.

Built as a final-semester project for the course *Markov Decision Theory* at Aarhus University (Spring 2026).

## The Problem

Airports must assign arriving aircraft to gates in real time, without full knowledge of future arrivals. Assignments affect passenger walking distances, gate utilization, and operational efficiency. The sequential nature of the problem and the uncertainty in arrival times make it a natural fit for an MDP framework.

## The Approach

The gate assignment problem is modelled as a finite-horizon MDP with:
- **States** representing current gate occupancy and aircraft queue
- **Actions** corresponding to feasible gate assignments
- **Transition probabilities** capturing uncertainty in arrival times and gate availability
- **Rewards** based on assignment quality (walking distance, gate compatibility)

Optimal policies are derived using backward induction (dynamic programming). The model also evaluates simple threshold-based heuristics and compares them against the optimal policy to assess when the added complexity of the full MDP solution is justified.

## Repository Structure

```
├── src/                # Python source code
│   ├── mdp.py          # MDP model definition
│   ├── solve.py        # Dynamic programming solver
│   └── evaluate.py     # Policy comparison and analysis
├── report/             # Project report (PDF)
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/solve.py
```

## Key Takeaway

Simple heuristics performed surprisingly well in low-traffic scenarios, but the optimal MDP policy showed clear gains when gate utilization was high and arrival uncertainty increased. The project highlights when it pays to invest in a full decision-theoretic model versus relying on rules of thumb.

## Tools

Python · NumPy · Matplotlib
