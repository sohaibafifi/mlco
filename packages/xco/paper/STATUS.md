# XCO · residual-v2

[Reproduction](README.md) · [Common trainer](../src/xco/tree.py) · [Fit matrix](study.py) · [Controls](controls.py)

This is the design, not a result table. The runner writes measured values to
`RESULTS.md`. Revision `1d04545` preserves the earlier zero-initialized
`model-tree-v1` study. Its fits and the [historical reports](HISTORICAL.md)
are never used as training inputs.

| Property | TSP | CVRP | VRPTW |
|---|---|---|---|
| Main model | Residual model tree | Residual model tree | Residual model tree |
| Affine leaves | 2 → 7 | 2 → 7 | 2 → 7 |
| Root | Progress ≤ 0.5 | Opening a route? | Opening a route? |
| Parent → final concepts | 11 → 12 | 15 → 21 | 32 → 39 |
| Initial state | City 0 and its farthest neighbour | Empty | Empty |
| Training sample | Uniform, 50 cities | Uniform, 50 customers, Q=40 | Solomon-inspired, 50 customers |
| Objective | Tour distance | Total distance | Fleet, then distance |
| Feature ablation | `no_regret` | `no_mutual` | `no_impact` |
| Published cases | TSPLIB 20 | CVRPLIB A/B/X 60 | Solomon 56 + Homberger 60 |
| Synthetic test cases | 128 × 2 sizes | 128 × 2 sizes | 128 × 2 sizes |
| Controls beyond farthest and regret insertion | None | Clarke–Wright, Generalized Savings | Parallel regret-3 |
| Main fits + ablations | 20 + 140 | 20 + 140 | 20 + 140 |
| Standard test solutions incl. controls | 44,712 | 51,824 | 60,636 |

| Component | Python backend (default) | [Native backend](README.md#native-inference) |
|---|---|---|
| Training constructions, all problems | C++ | C++ |
| Paired DFO, CMA-ES and tree growth | Python with native batch evaluation | Same |
| JSON rule loading and greedy inference | Python | C++ |
| Farthest, regret, both savings and parallel regret-3 | Python | C++ |
| Confirmation panels | C++ rules, Python savings | C++ rules and savings |
| Timed route validation | Python | C++ |
| Independent replay, explanations and tables | Python | Python |

The native executable also runs outside the paper runner. Keep backend results
separate: TSP edge ranking and savings arithmetic can affect equal-cost choices.

Every arm uses both optimizers and all ten seeds (6–15). Each fit spends
256,000 constructions on the parent and 256,000 on residuals. The cost of
learning the five branch conditions varies and is reported separately.

| Arm | Change relative to `full` |
|---|---|
| `full` | Geometric initialization, five learned predicates, shared and regularized leaf corrections |
| `linear` | One affine scorer throughout |
| `fixed2` | Only the initial context |
| `fixed4` | Two prespecified extra predicates |
| `fixed7` | Five prespecified extra predicates |
| `independent` | Remove the shared residual, retain inheritance and individual shrinkage |
| `zero` | Start all parent coefficients at zero |
| Task-specific feature ablation | Omit regret, reciprocal preference or seven temporal impact features, respectively |

The standard panel yields **157,172 solutions** including 2,932 control runs.
The interpreter replays all 154,240 learned constructions. The additional
CVRP50 comparison evaluates the 20 full rules and two savings controls on
two disjoint streams of 10,000 cases each (440,000 constructions). Read
`cvrp/confirmation/comparisons.csv` for that comparison. Only `holdout` is new.

XCO returns the last insertion state unchanged. No model selection, restart,
giant tour, route repair or local search. Fixed-fleet feasibility is measured,
not guaranteed. Compare distance on common feasible cases only.

```bash
python3 packages/xco/paper/status.py
cat outputs/xco-paper/residual-v2/paper/both/RESULTS.md
```

### Separate TSP study

[Impact scoring and training distributions](TSP_IMPACT.md) compares the
12-concept reference with two 14-concept trees, their common untrained prior,
Farthest and Regret. Run `bash packages/xco/paper/run.sh tsp-impact paper`.
The study has its own output directory and does not enter the totals above.
