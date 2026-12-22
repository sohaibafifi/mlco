# XCO

XCO constructs a routing solution one move at a time. At each step it scores
feasible moves using named concepts such as insertion cost, regret and remaining
capacity. A rule is either a linear scorer or a decision tree with a linear
scorer in each leaf. Rules are plain JSON and run on CPU with NumPy and SciPy.

## Install

From the repository root, install just this package in a Python 3.11 or 3.12
environment:

```bash
python -m pip install ./packages/xco
```

For imitation learning and fitting tree splits, use
`python -m pip install './packages/xco[train]'`. This adds scikit-learn.
Linear policy optimization and inference need only the base installation.

## Train a rule and solve an instance

```bash
xco train --problem tsp --size 10 --instances 32 --iters 2 \
  --concepts delta regret edge_len --seed 0 --out rule.json

echo '{"problem":"tsp","coords":[[0,0],[1,0],[1,1],[0,1],[0.2,0.5]]}' > case.json
xco solve case.json --rule rule.json --explain
xco benchmark case.json --rule rule.json
```

This small run checks the pipeline. `--instances` sets the number of synthetic
reference solutions used to estimate feature scales and fit splits. `--iters 0`
fits the expert action labels directly. Positive values train the logits by
trust region policy optimization (TRPO) from a uniform policy. `--kind
mtree_linear` learns splits from the reference labels and keeps them fixed
during TRPO. With few examples the tree may have only one leaf.

`benchmark` accepts several JSON paths for the same problem. It prints each
objective and their arithmetic mean. All costs include the return to node zero.

## Python

```python
import xco

rule = xco.load_rule("rule.json")
print(rule.describe())
case = {"problem": "tsp", "coords": [[0, 0], [1, 0], [1, 1], [0, 1], [0.2, 0.5]]}
result = xco.solve(case, rule, explain=True)
print(result.routes, result.objective, result.explanations)
```

`solve` accepts a JSON path, a mapping or a validated instance. It checks every
route before returning. Routes contain customer indices only. For example,
`[[1, 2], [3]]` means `0 → 1 → 2 → 0` and `0 → 3 → 0`.

Each explanation compares the chosen move to the runner-up. The tuple gives
the positive and negative term counts in a minimal sufficient explanation and
its kind (`msx`, `dominance`, `tie` or `single`). For the signed values, call
`rule.contributions(X)` with columns in `rule.names` order. The last column
is the intercept. Terms sum to the logit, even for probability-scored rules.

## Constructions

| `--problem` / rule construction | JSON `problem` | Move |
| --- | --- | --- |
| `tsp` | `tsp` | Insert a city into a partial cycle |
| `tsp_append` | `tsp` | Append a city to the current path |
| `cvrp` | `cvrp` | Insert a customer or open a route |
| `cvrp_merge` | `cvrp` | Join two compatible route ends |
| `cvrptw` | `cvrptw` | Insert while respecting service windows |

Every instance supplies `coords` as pairs, starting with node zero. Distances
are Euclidean by default. Set `distance_convention` to `euc_2d` for rounded
distances, or `explicit` with a symmetric `cost_matrix`.

Vehicle routing requires `capacity` and `demand` with zero demand at the depot.
For time windows, supply `[earliest, latest]` pairs in `time_windows` and
optional durations in `service_time`, both including the depot. Travel time
equals distance. Each customer must be feasible on a route of its own.

```json
{"problem":"cvrp","coords":[[0,0],[1,0],[1,1],[0,1]],"demand":[0,1,1,2],"capacity":2}
```

For custom reference solutions, `xco.dataset` returns the concept rows, binary
expert labels and decision IDs. `xco.Linear` and `xco.ModelTree` fit those
rows. `xco.XCOPolicy` binds a scorer to a construction for greedy or multi-start
solving. Export a fitted scorer with `xco.save_rule(path, construction, model)`.
The on-disk schema remains `neuro-co-xco/v1` for existing linear and tree rules.
