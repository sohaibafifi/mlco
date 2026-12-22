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

## Paper experiments

From the repository root, `bash packages/xco/paper/run.sh smoke` trains and
checks TSP, CVRP and VRPTW on CPU. The [study protocol](paper/README.md)
documents the ten-seed run, literature downloads, matched ablations and reports.

## CVRP50: one construction from an empty depot

The `cvrp_empty` rule chooses the first customer. At each subsequent step it
chooses a customer, a route and an insertion position together. Opening a route
is an insertion on the depot self-loop. A CVRP50 solution takes 50 decisions,
with no restarts, local search or choice among completed solutions.

Try the archived rule without compiling anything. Run these commands from the
repository root:

```bash
examples=packages/xco/examples
xco solve "$examples/cvrp50.json" --rule "$examples/cvrp50-21-seed6.json" --explain
xco solve "$examples/cvrp50.json" --rule "$examples/cvrp50-20-seed6.json"
```

The rules are the final moving averages for seed 6, the first of the ten
training seeds (6–15). Both trees have seven linear leaves. Only the 21-concept
version uses `gs_mutual`, a reciprocal rank for pairs of customers that could
share a vehicle. Both rules measure the cost of blocking future insertions and
losing promising partners. The example is the first instance of the independent
CVRP50 panel (seed 15207050). Node zero is the depot and capacity is 40.

### Reproduce training

The optional batch evaluator uses a C++17 compiler at installation time. The
trainer uses paired perturbations on synthetic instances and needs no expert
solutions, scikit-learn, PyTorch or external solver.

```bash
python -m pip install ./packages/xco/native
xco train-insertion --width 21 --seed 6 --updates 4000 --batch 64 --workers 5 \
    --out outputs/cvrp50.json
xco solve packages/xco/examples/cvrp50.json --rule outputs/cvrp50.json
```

The equivalent Python call is `rule = xco.train_insertion(width=21, seed=6)`.
Pass that rule to `xco.solve` or save it with
`xco.save_rule("rule.json", rule.construction, rule)`. Use `width=20` for the
other configuration. Set `--workers` to adjust CPU parallelism.

1. The first 2,000 updates learn separate linear scores for existing routes and
   new routes. Each pair of opposite perturbations sees the same instance.
2. The trainer proposes five splits using the four highest-ranked actions at
   each decision. It compares the splits by completed route distance on fresh
   training cases, then discards the temporary intercept shifts.
3. The next 2,000 updates introduce the splits at steps 1, 301, 601, 901 and
   1,201. Each child inherits the parent score before learning its own correction.
   Only the final moving average is exported. There is no checkpoint selection.

The `cvrp` construction below still starts with the farthest customer. Its
`xco train` command uses a different training objective.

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
| `cvrp` | `cvrp` | Insert a customer or open a route, farthest customer first |
| `cvrp_empty` | `cvrp` | Learn every insertion from the first customer (`train-insertion`) |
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
