# XCO · model-tree-v1

[Launch and reproduce](README.md) · [Trainer](../src/xco/tree.py) · [Study plan](study.py)

This matrix describes the frozen design, not an outcome table. `RESULTS.md`
is generated from the completed campaign. [Earlier measurements](HISTORICAL.md)
use other protocols and are never inputs to this one.

| Property | TSP | CVRP | VRPTW |
|---|---|---|---|
| Main model | Adaptive model tree | Adaptive model tree | Adaptive model tree |
| Linear leaves | 2–7 | 2–7 | 2–7 |
| Initial context | Progress ≤ 0.5 | Opening a route? | Opening a route? |
| Scored concepts | 12 | 21 | 39 |
| Start state | City 0 and its farthest neighbour | Empty | Empty |
| Training sample | Uniform, 50 cities | Uniform, 50 customers, Q=40 | Solomon-inspired, 50 customers |
| Objective | Tour distance | Total distance | Fleet, then distance |
| Removed concept group | Regret | Mutual preference | Seven temporal impact features |
| Synthetic test cases | 128 × 2 sizes | 128 × 2 sizes | 128 × 2 sizes |
| Published cases | TSPLIB 20 | CVRPLIB A/B/X 60 | Solomon 56 + Homberger 60 |
| Fits | 140 | 140 | 140 |
| Scored test solutions incl. controls | 39,192 | 44,872 | 52,824 |

Every task has the same two optimizers, paired DFO and CMA-ES, the same ten
seeds (6–15), zero initialization, and 128,000 training constructions per fit,
including the cost of testing decision-tree branches. No existing rule is loaded.

| Arm | What changes relative to the main model? |
|---|---|
| `full` | Main result: common two-leaf initialization, up to five accepted branches |
| `linear` | One affine scorer, no branch |
| `fixed2` | Only the initial context |
| `fixed4` | Four prespecified leaves |
| `fixed7` | Seven prespecified leaves |
| `independent` | Adaptive tree, no shared component in the perturbations |
| `no_regret` / `no_mutual` / `no_impact` | Retrain without the task-specific concepts listed above |

The campaign fits **420 rules**, evaluates **136,888 test solutions** (including
1,928 deterministic controls), and explains all **134,960 learned predictions**.
The two standalone controls are farthest and regret insertion. Each is evaluated
once per case, not once per optimizer. Every policy returns the state after the
last insertion. Neither vehicle problem uses a giant tour or Prins' Split.

**Limits.** Capacity and time windows are checked. The constructors do not
guarantee a prescribed fleet size. The reports count failures and never use an
invalid solution to claim a distance improvement. Published panels have been
examined before. A smoke run only checks the pipeline.

```bash
python3 packages/xco/paper/status.py                    # progress of the default run
cat outputs/xco-paper/model-tree-v1/paper/both/RESULTS.md  # after completion
```
