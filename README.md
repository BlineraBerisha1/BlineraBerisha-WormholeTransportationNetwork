
<div align="center">

# Wormhole Transportation Network

### ESA SpOC2 — Design and Analysis of Algorithms

**Optimizing spaceship routes using graph algorithms and heuristic search**

</div>

---

## About the Project

This project is based on the **ESA SpOC2 Wormhole Transportation Network Challenge**.

The task is to find efficient routes for 12 spaceships traveling through a large network of black holes connected by wormholes.

Each spaceship must reach the same destination while respecting path and arrival-time constraints.

The main objective is to **minimize the maximum accumulated variance cost among all 12 spaceships**.

This is not a simple shortest-path problem because the routes must also satisfy timing requirements and account for penalties caused by repeated node visits.

The optimization objective can be expressed as:

$$
\min_{P_1,\ldots,P_{12}} \max_{1 \leq i \leq 12} C(P_i)
$$

where $P_i$ represents the route of spaceship $i$ and $C(P_i)$
represents its accumulated variance cost, including node-visit penalties.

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

I approached the problem using **graph-based heuristics and iterative optimization**.

Instead of exploring every possible combination of routes, I used efficient data structures and search strategies to construct and improve promising solutions.

### 1. Graph Representation

The wormhole network is represented as a directed weighted graph.

The competitive solver uses a **Compressed Sparse Row (CSR)** representation, allowing efficient access to outgoing edges without storing a large adjacency matrix.

### 2. Route Construction

Candidate routes are constructed using a heuristic that considers:

- Wormhole variance.
- Expected travel time.
- Allowed starting nodes.
- Arrival-time constraints.
- Repeated node usage.

A Lagrangian-inspired scoring function balances the variance cost and required travel time.

The construction process also uses discounted graph lookahead to identify promising future connections.

### 3. Coordinating the Spaceships

The routes cannot be optimized independently.

All 12 spaceships must arrive within the same allowed time window. Therefore, the solver constructs and adjusts routes while considering the arrival times and node usage of the other ships.

Occupancy penalties discourage multiple spaceships from visiting the same nodes.

### 4. Large Neighborhood Search

The optimization objective depends on the spaceship with the highest accumulated cost.

The solver focuses on expensive routes using an ALNS-inspired large neighborhood search approach.

The main improvement operations are:

- Variable-length segment replacement.
- Complete route reconstruction.
- Bottleneck-focused optimization.
- Construction restarts using shifted arrival windows.

These operations explore alternative route structures while attempting to preserve feasibility.

### 5. Short-Segment Polishing

An additional optimization phase was introduced to improve the existing solution after the main search reached a plateau.

This phase uses **bounded Depth-First Search (DFS)** to find lower-cost replacements for short route segments.

The algorithm:

- Dynamically selects the two most expensive spaceship routes.
- Selects segments containing 2–6 jumps.
- Searches for alternative directed connections.
- Prioritizes edges with lower variance.
- Prunes paths that cannot improve the original segment cost.
- Avoids occupied nodes and repeated visits within the replacement.
- Respects the remaining arrival-time and jump constraints.

Candidate solutions are accepted only after official feasibility
verification and satisfaction of the solver's improvement criteria.

This additional phase improved the previous fitness of **309.92642697** to **308.05865136**.

### 6. Resource-Constrained Beam Search

The greedy route constructor chooses one next node at a time. Beam search instead maintains up to **B** promising partial paths at each depth.

For each candidate extension, the ranking combines:

- Accumulated variance (lower is better).
- Signed progress toward the required arrival time, weighted by a Lagrange price.
- Discounted graph lookahead.
- Optional random noise for exploration.

The algorithm keeps the best candidate for each end node, then selects the best B candidates overall. It avoids repeated nodes and source nodes occupied by other ships, and tests whether a route can reach the destination within the arrival interval and 500-jump limit. Each trial targets the most expensive ship. The official evaluator decides whether to accept the new solution.

Two runs with beam widths 96 and 192 improved the score from **308.05865136** to **297.59382591**, then to **294.27482356**.

### 7. Verification and Saving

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
python run_competitive.py --minutes 10
```

By default, the solver starts from an available feasible checkpoint and attempts to improve it.

### 5. Start from the Official ESA Example

```powershell
python -m solver.competitive --from-example --output-dir fresh_results --minutes 10 --seed 20261115
```

This starts exclusively from the original ESA example rather than the previously optimized solution.

The generated results are saved separately, preserving the final submitted solution.

### 6. Run Short-Segment Polishing

```powershell
python -m solver.competitive --resume results/best_solution.npy --output-dir polish_results --polish-only --minutes 2 --seed 701
```

This runs the additional polishing phase using an existing feasible checkpoint.

The output directory must not already contain a saved solution.

### 7. Reproduce the Beam Search Improvement

The previous verified checkpoint is included separately, so the improvement can be reproduced without overwriting the final result. Run from the repository root using new output directories:

```powershell
python -m solver.search.beam_search --resume checkpoints/polished_308.npy --output-dir reproduce_beam_1 --minutes 10 --width 96 --seed 112 --target 299.99 --iterations 3
python -m solver.search.beam_search --resume reproduce_beam_1/best_solution.npy --output-dir reproduce_beam_2 --minutes 10 --width 192 --seed 123 --target 270 --iterations 42
python verify.py --solution reproduce_beam_2/best_solution.npy --output-dir verified_294
```

Expected scores: approximately 297.593826 and 294.274824, respectively. The iteration limit and random seed improve reproducibility; results may vary between dependency versions and platforms.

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

The final saved solution was evaluated using the original ESA SpOC2 evaluation function.

| Metric | Result |
|:---|---:|
| **Best Verified Fitness Found** | **294.27482356** |
| Feasible Solution | Yes |
| Origin Violations | 0 |
| Path Violations | 0 |
| Window Violation | -0.00069451 |
| Bottleneck Ship | 1 |
| Automated Tests | 10/10 Passed |
| Independent Audit | Passed |

### Fitness Improvement

| Optimization Stage | Fitness |
|:---|---:|
| Official ESA example | 1243.89051172 |
| Previous optimized solution | 309.92642697 |
| Short-segment polishing | 308.05865136 |
| Beam search (width 96) | 297.59382591 |
| Final beam search (width 192) | **294.27482356** |

The final solution achieves an approximately **76.34% reduction in fitness** compared to the official starting example.

The beam-search phase improves the polished checkpoint by approximately **4.47%**. Ships 1 and 12 improved from 308.05105029 and 308.05865136 to 294.27482356 and 287.46547643; the other ten routes remained unchanged.

A lower fitness value represents a better solution.

The negative window violation confirms that the arrival-time constraint is satisfied.

The saved solution and verification reports are available in the [`results/`](results/) directory.

### Reproducibility

The solver supports configurable random seeds and separate output directories.

The improvement from 309.92642697 to 308.05865136 was reproduced using the previous optimized checkpoint, seed 701 and a two-minute polishing budget.

The beam-search improvement was reproduced independently using the two fixed-seed commands above. The search is stochastic and time-limited. Results from fresh runs may vary depending on the random seed, available execution time and hardware.

The saved final solution can be verified independently without rerunning the optimization.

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
- `C` = Number of evaluated candidates.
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
