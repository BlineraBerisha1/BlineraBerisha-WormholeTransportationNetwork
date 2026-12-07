
<div align="center">

# Wormhole Transportation Network

### ESA SpOC2 — Design and Analysis of Algorithms

**Optimizing spaceship routes using graph algorithms and heuristic search**

</div>

---

## About the Project

This project is based on the **ESA SpOC2 Wormhole Transportation Network Challenge**.

The task is to find efficient routes for 12 spaceships travelling through
a directed network of black holes connected by wormholes.

Each spaceship must reach the same destination while respecting
origin, path, jump and arrival-time constraints.

### Objective Function

The main objective is to minimize the maximum accumulated variance
among all 12 spaceships, including penalties for repeated node visits.

$$
\min_x J =
\min_x \left(
10^4 \cdot \max_i
\sum_k 10^{\min(s_k(t)-1,10)} \nu_{i,k}
\right)
$$

Where:

- $x$ represents the decision vector containing all spaceship routes.
- $\nu_{i,k}$ represents the variance of wormhole $k$ along the route of spaceship $i$.
- $s_k(t)$ represents the visit count of the source node at the time of traversal.
- $10^4$ is the official fitness scaling factor.

### Arrival-Time Constraint

The expected arrival time of each spaceship is:

$$
T_i = D_i + \sum_k \mu_{i,k}
$$

All spaceships must arrive within the allowed temporal window:

$$
\max_{i,j}|T_i-T_j| \leq 1
$$

Where $D_i$ is the initial delay and $\mu_{i,k}$ is the mean
temporal offset of each traversed wormhole.

This makes the problem a constrained minimax optimization problem
rather than a standard shortest-path problem.

Source: [Official ESA SpOC2 Challenge](https://optimize.esa.int/challenge/spoc-2-wormhole-transportation-network/About)

---

## The Network

| Property | Value |
|:---|---:|
| Black holes (nodes) | 10,000 |
| Wormholes (directed edges) | 1,998,600 |
| Spaceships | 12 |
| Common destination | Node 105 |
| Maximum jumps per ship | 500 |
| Arrival window | 1.0 |
| Solution vector | 6,000 integers |

Each wormhole contains two important values:

- **Mean:** Expected travel time.
- **Variance:** Travel uncertainty contributing to the route cost.

A valid solution must respect:

- Allowed starting nodes.
- Existing directed connections.
- Maximum number of jumps.
- The common destination.
- The shared arrival-time window.

---

## My Approach

I approached the problem using graph algorithms, heuristic search
and iterative optimization.

### 1. Graph Representation

First, I represented the wormhole network as a directed weighted
graph using Compressed Sparse Row (CSR). This allows efficient
access to outgoing edges while reducing memory usage.

### 2. Heuristic Route Construction

I used a greedy construction approach combined with a
Lagrangian-inspired scoring function and discounted graph lookahead.

The algorithm considers variance, travel time, arrival constraints
and node occupancy when constructing routes for the 12 spaceships.

### 3. Large Neighborhood Search (ALNS)

To improve the initial solutions, I implemented an ALNS-inspired
approach that focuses on the most expensive spaceship routes.

The main operations include:
- Variable-length segment replacement.
- Complete route reconstruction.
- Bottleneck-focused optimization.
- Restarts using different arrival windows.

### 4. Short-Segment Optimization (DFS)

I used bounded Depth-First Search to find lower-cost replacements
for short route segments.

Cost pruning, depth limits and occupancy checks reduce unnecessary
exploration while maintaining route constraints.

### 5. Resource-Constrained Beam Search

Finally, I implemented beam search to explore multiple promising
partial routes simultaneously instead of selecting only one path
at each step.

The algorithm ranks candidates based on variance, travel time
and graph lookahead while respecting the problem constraints.

All promising solutions are checked using the original ESA evaluator.
The best verified solution is saved automatically.

### 6. Verification and Saving

Candidate solutions are first evaluated using a faster internal evaluator.

Promising candidates are then checked using the original ESA evaluation function.

The solver saves officially feasible improvements and may also accept equal-fitness candidates that reduce the total internal route cost.

The original ESA evaluator and network database remain unchanged.

---

## Algorithm Workflow

```mermaid
flowchart TD
    A[Load network database] --> B[Build sparse graph]
    B --> C[Load and verify feasible starting solution]
    C --> D[Select optimization mode]

    D --> E[Route construction and ALNS]
    D --> F[Short-segment DFS polishing]
    D --> P[Resource-constrained Beam Search]

    E --> G[Generate candidate solution]
    F --> G
    P --> G

    G --> H[Fast candidate evaluation]
    H --> I{Promising candidate?}

    I -->|Yes| J[Original ESA evaluation]
    I -->|No| M{Stopping condition reached?}

    J --> K{Feasible improvement or accepted tie?}

    K -->|Yes| L[Save best checkpoint]
    K -->|No| M
    L --> M

    M -->|No| N[Continue selected optimization mode]
    N --> G

    M -->|Yes| O[Final official verification]
    O --> Q[Export solution and verification reports]
```

## Project Structure

```text
WormholeTransportationNetwork/
│
├── data/
│   ├── database.npz
│   └── example.npy
│
├── solver/
│   ├── competitive.py
│   ├── optimize.py
│   ├── paths.py
│   │
│   ├── data/
│   ├── model/
│   ├── evaluation/
│   ├── heuristics/
│   │
│   ├── search/
│   │   ├── alns.py
│   │   ├── moves.py
│   │   ├── polish.py
│   │   └── beam_search.py
|   |   
|   ├── output/
│   │
│   └── tests/
│       ├── test_competitive.py
│       ├── test_final_solution.py
│       ├── test_polish.py
│       └── test_beam_search.py
│
├── checkpoints/
│   └── polished_308.npy
│
├── results/
│   ├── best_solution.npy
│   ├── best_metrics.json
│   ├── submission.json
│   ├── decision_vector.json
│   ├── verification_report.json
│   ├── competition_history.json
│   └── fitness_summary.txt
│
├── run_competitive.py
├── verify.py
├── SpOC2_independent_audit.py
├── wormhole_udp.py
├── requirements.txt
└── README.md
```

### Important Files

| File | Purpose |
|:---|:---|
| `run_competitive.py` | Entry point for the competitive solver |
| `solver/competitive.py` | Command-line configuration |
| `solver/search/alns.py` | Main optimization and candidate acceptance |
| `solver/search/moves.py` | Route reconstruction operations |
| `solver/search/polish.py` | Short-segment DFS optimization |
| `solver/search/beam_search.py` | Resource-constrained beam search |
| `checkpoints/polished_308.npy` | Previous verified checkpoint for reproducing the beam-search improvement |
| `solver/evaluation/fast.py` | Fast candidate evaluation |
| `verify.py` | Official solution verification |
| `SpOC2_independent_audit.py` | Independent solution audit |
| `wormhole_udp.py` | Original ESA evaluator |
| `results/` | Final solution and verification reports |

---

## Installation & Usage

### 1. Clone the Repository

```powershell
git clone https://github.com/BlineraBerisha1/BlineraBerisha-WormholeTransportationNetwork.git
cd BlineraBerisha-WormholeTransportationNetwork
```

### 2. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Verify the Existing Solution

```powershell
python verify.py
```

This evaluates the saved solution using the original ESA evaluator.

### 4. Run the Main Optimization

```powershell
python run_competitive.py --minutes 10 --resume results/best_solution.npy --output-dir optimization_results
```

Continues optimization from the saved solution using heuristic route
construction and large neighborhood search.

### 5. Start from the Official ESA Example

```powershell
python -m solver.competitive --from-example --output-dir fresh_results --minutes 10 --seed 20261115
```

Runs the optimization from the original ESA example, independently
of previously optimized solutions.

### 6. Run Short-Segment Optimization

```powershell
python -m solver.competitive --resume results/best_solution.npy --output-dir polish_results --polish-only --minutes 2 --seed 701
```

Uses bounded DFS to search for lower-cost replacements of short
route segments.

### 7. Reproduce the Final Solution Using Beam Search

The included checkpoint and fixed random seeds allow the final
beam-search optimization to be reproduced.

```powershell
python -m solver.search.beam_search --resume checkpoints/polished_308.npy --output-dir reproduce_beam_1 --minutes 10 --width 96 --seed 112 --target 299.99 --iterations 3

python -m solver.search.beam_search --resume reproduce_beam_1/best_solution.npy --output-dir reproduce_beam_2 --minutes 10 --width 192 --seed 123 --target 270 --iterations 42

python verify.py --solution reproduce_beam_2/best_solution.npy --output-dir verified_294
```

**Expected final fitness: 294.27482356**

Use new output directories when running optimization experiments
to preserve the original saved solution. Results may vary depending
on execution time, hardware and dependency versions.

### 8. Run Automated Tests

```powershell
python -m pytest solver/tests -q
```

Expected result:

```text
10 passed
```

### 9. Independent Audit

```powershell
python SpOC2_independent_audit.py
```

The audit independently checks the challenge files, graph connections, route constraints and calculated costs.

---

## Final Results

The final solution was verified using the original ESA SpOC2
evaluation function.

| Metric | Result |
|:---|---:|
| **Best Verified Fitness** | **294.27482356** |
| Feasible Solution | Yes |
| Origin Violations | 0 |
| Path Violations | 0 |
| Window Violation | -0.00069451 |
| Bottleneck Ship | 1 |
| Automated Tests | 10/10 Passed |
| Independent Audit | Passed |

### Fitness Improvement

| Solution | Fitness |
|:---|---:|
| Official ESA example | 1243.89051172 |
| Final optimized solution | **294.27482356** |
| Overall reduction | **76.34%** |

The final solution satisfies all challenge constraints and achieves
a fitness reduction of approximately 76.34% compared to the
official starting example.

The saved solution and verification reports are available in the
[`results/`](results/) directory.

### Reproducibility

The solver supports configurable random seeds, execution-time
limits and separate output directories.

Since the optimization process is heuristic and stochastic,
results may vary depending on the execution time, random seed
and hardware.

The saved final solution can be verified independently without
rerunning the optimization.

---

## Time & Space Complexity

Let:

- `n` = Number of nodes.
- `m` = Number of directed edges.
- `L` = Maximum route length.
- `d` = Maximum outgoing node degree.
- `s` = Number of spaceships.
- `I` = Number of graph lookahead iterations.
- `T` = Number of construction trials.
- `h` = Maximum DFS repair depth.
- `B` = Beam width (maximum retained partial paths).
- `R` = Number of beam-search trials.

### Time Complexity

| Operation | Complexity |
|:---|:---|
| Reading the network | O(n + m) |
| Sorting graph edges | O(m log m) |
| CSR construction after sorting | O(n + m) |
| One graph lookahead calculation | O(I × (n + m)) |
| Constructing one trial route | O(n + L × d) |
| Multiple route construction trials | O(T × (n + L × d)) |
| Sorting visits for fast evaluation | O(sL log(sL)) |
| Short-segment DFS repair, theoretical worst case | O(h × d^h) |
| One beam-search trial (including lookahead) | O(I(n + m) + L(Bd + n log n + B(n + L))) |
| R beam-search trials | O(R × (I(n + m) + L(Bd + n log n + B(n + L)))) |

The graph preprocessing complexity is:

**O(m log m + n)**

For a dense graph, where m = O(n²), this becomes:

**O(n² log n)**

The theoretical complexity of Depth-First Search increases exponentially with the search depth.

However, the polishing implementation limits the depth to six jumps and uses cost pruning and an expansion limit to reduce the practical search effort.

At every beam-search depth, up to B paths expand up to d outgoing edges, the n node ranks are sorted, and the retained paths and visited-node arrays are copied. This accounts for the beam-search time bound above. Candidate evaluation and checkpoint writing add further work.

The total optimization complexity also depends on the number of construction trials, cached lookahead calculations, evaluated candidates and the configured execution-time budget.

The solver uses heuristic optimization to find high-quality feasible
solutions within a limited execution time. Although global optimality
is not guaranteed, every accepted solution is validated using the
original ESA evaluator.

### Space Complexity

The CSR graph representation requires:

**O(n + m)**

Additional memory is required for:

| Component | Space Complexity |
|:---|:---|
| Sparse graph storage | O(n + m) |
| Spaceship routes | O(sL) |
| Visited nodes and occupancy | O(n) |
| One graph lookahead vector | O(n) |
| DFS repair state | O(h) |
| Sorted edge indices for polishing | O(m) |
| Beam paths and visited-node arrays | O(B(L + n)) |
| Beam node ranks and parent labels | O(n) |

For a fixed number of cached vectors, excluding output history, the dominant working-memory complexity is:

**O(n + m + sL + B(n + L))**

Additional memory is used for cached endpoint information, optimization history and official evaluation structures.

For a dense graph, the graph storage alone has a worst-case complexity of O(n²).

---

## Technologies Used

| Technology | Purpose |
|:---|:---|
| Python | Main implementation |
| NumPy | Numerical operations and route representation |
| Numba | Accelerated route construction, DFS and beam search |
| NetworkX | Graph operations in the official evaluator |
| pytest | Automated testing |
| Git & GitHub | Version control |

---

## References

- [ESA SpOC2 Wormhole Transportation Network Challenge](https://optimise.esa.int/challenge/spoc-2-wormhole-transportation-network/About)
- [ESA GECCO Competition](https://www.esa.int/gsp/ACT/projects/gecco-2023-competition/)

---

<div align="center">

**Design and Analysis of Algorithms Project**

University of Prishtina — FIEK

Made with Python

**Blinera Berisha**

</div>
