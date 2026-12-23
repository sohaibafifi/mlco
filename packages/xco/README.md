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

Paired DFO and inference work with the base installation. For CMA-ES, install
`python -m pip install './packages/xco[cma]'`. The `train` extra includes both
`cma` and scikit-learn for the separate labeled-data utilities.

For the three paper constructions and their classical controls, the
[C++17 solver](native/README.md) also runs without a Python interpreter.
Install it with `python -m pip install ./packages/xco/native`. Use `xco-native`
for standalone inference, or pass `--backend native` to `xco solve`,
`xco benchmark` or the paper runner. Python remains the default.

## Paper experiments: residual-v2

Run one command from the repository root with `uv` and a C++17 compiler:

```bash
bash packages/xco/paper/run.sh smoke --parallel 4  # end-to-end installation check
bash packages/xco/paper/run.sh paper --parallel 4  # complete campaign
```

[Protocol and reproduction](paper/README.md) · [Study matrix](paper/STATUS.md)

The common trainer is `xco.train_tree("tsp", seed=6)` (also `"cvrp"` and
`"vrptw"`). It requires `xco-native` and, for CMA-ES, `xco[cma]`. The main models
start with geometric coefficients, learn a two-leaf parent and specialize it
progressively to seven leaves. No saved rule enters training. `train-insertion`
uses this same loop for CVRP50. `train` and `train-vrptw` are separate tools,
not paper stages.

## Historical CVRP50: one construction from an empty depot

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
trainer defaults to paired perturbations on synthetic instances and needs no
expert solutions, scikit-learn, PyTorch or external solver.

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

For CMA-ES use `xco train-insertion --optimizer cma-es --batch 8 --out tree.json`.
It uses 16 candidates on eight shared instances per generation. At each split,
both children inherit the parent's score and covariance adaptation restarts in
the expanded space. This variant exports the last distribution mean. Only the
paired-DFO defaults reproduce the archived rules. The generic `cvrp`
construction below instead starts with the farthest customer.

## Historical CVRPTW50: empty-start insertion with time windows

`cvrptw_empty` ranks all time- and capacity-feasible customer insertions at each
step. A customer may start a route only if it cannot enter an existing route.
The scorer still considers the cost of serving that customer alone when it
computes regret. The tree root separates these two types of action.

```bash
examples=packages/xco/examples
xco solve "$examples/vrptw50.json" --rule "$examples/vrptw50-39-dfo-seed6.json" --explain
python -m pip install './packages/xco[cma]' ./packages/xco/native
xco train-vrptw --optimizer paired-dfo --seed 6 --out outputs/dfo.json
xco train-vrptw --optimizer cma-es --seed 6 --out outputs/cma.json
xco train-vrptw --cold-start --width 32 --out outputs/cold-32.json
```

`xco.train_vrptw()` and `train-vrptw` reproduce the **historical warm start** by
default. For seeds 6–15, `vrptw_starts.json` holds the average archived 32-concept
leaf coefficients on each side of the `new_route` split, with the original
parent file hashes. All seven impact coefficients start at zero. No test cases
or final policy weights enter training. Set `cold_start=True` (`--cold-start`)
for zero initialization. The paper uses geometric initialization except in the
`zero` ablation. The examples are the two historical seed-6 final policies and a
synthetic instance generated by `CVRPTW(50,40).sample(np.random.default_rng(491726))`.

Both optimizers use synthetic 50-customer instances (`--distribution solomon`
for the Solomon-inspired mixture, or `original`). Paired DFO has 600 steps of
16 opposite pairs, CMA-ES has 150 generations of 16 candidates on eight shared
cases. Both minimize fleet first and export the final moving average. `--steps`
changes this schedule. `--adaptive` screens up to eight additional splits on
separate training batches. A split needs a paired gain above one estimated
standard error without increasing the total fleet. The full adaptive schedule
costs 7,760 extra constructions. The fixed two-leaf model is the default.

## Train a rule and solve an instance

```bash
xco train --problem tsp --size 10 --instances 32 --iters 2 \
  --concepts delta regret edge_len --seed 0 --out rule.json

echo '{"problem":"tsp","coords":[[0,0],[1,0],[1,1],[0,1],[0.2,0.5]]}' > case.json
xco solve case.json --rule rule.json --explain
xco benchmark case.json --rule rule.json
```

All three trainers accept `--optimizer paired-dfo` (the
default) or `--optimizer cma-es`. The same `optimizer=` names work in Python.

```bash
xco train --problem cvrptw --optimizer paired-dfo --iters 300 --batch 8 --out paired.json
xco train --problem cvrptw --optimizer cma-es --iters 300 --batch 1 --out cma.json
```

`--instances` sets the number of baseline rollouts for feature scaling. No
expert labels enter the updates. `--iters` must be positive. With `--kind
mtree_linear`, the selected `new_route` and `progress` features split the
candidate space at 0.5. If neither is selected the model has a single leaf.
Only the coefficients and leaf intercepts are optimized. VRPTW prioritizes
vehicle count, breaking ties by distance. The other tasks minimize distance.

### Where to find the optimizers

- [`optim.py`](src/xco/optim.py): `paired_dfo` evaluates opposite directions
  on matched cases. `cma_mean` wraps pycma's `CMAEvolutionStrategy.ask/tell`.
- [`train.py`](src/xco/train.py): `train` scores complete single-start routes,
  compares each pair or ranks the shared CMA-ES batch, then installs the weights.
- [`tree.py`](src/xco/tree.py): `_warm_start` and `_specialize` implement
  the two phases for both optimizers on all three tasks. [`insertion.py`](src/xco/insertion.py)
  discovers predicates on training instances and exposes `train_insertion`.
- [`vrptw.py`](src/xco/vrptw.py): `_Search.paired` and `_Search.generation`
  fit the time-window rule. `vrptw_data.py` defines the synthetic distributions.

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

## Measure interpretability

```bash
rule=packages/xco/examples/vrptw50-39-dfo-seed6.json
xco interpret --rule "$rule"                           # model structure
xco interpret packages/xco/examples/vrptw50.json --rule "$rule"  # decisions too
```

In Python, `xco.model_complexity(rule)` accepts a fitted scorer or a JSON path.
`profile = xco.interpret(case, rule)` returns the original solution, structural
metrics, and counts of supporting and opposing terms by concept. Use
`profile.summary()` for the combined measures. [Metric definitions](paper/README.md#interpretability)
explain the denominators and how the runner handles ties and intercepts.

## Constructions

| `--problem` / rule construction | JSON `problem` | Move |
| --- | --- | --- |
| `tsp` | `tsp` | Insert a city into a partial cycle |
| `tsp_append` | `tsp` | Append a city to the current path |
| `cvrp` | `cvrp` | Insert a customer or open a route, farthest customer first |
| `cvrp_empty` | `cvrp` | Learn every insertion from the first customer (`train-insertion`) |
| `cvrp_merge` | `cvrp` | Join two compatible route ends |
| `cvrptw` | `cvrptw` | Insert while respecting service windows |
| `cvrptw_empty` | `cvrptw` | Start empty, open a route only when needed (`train-vrptw`) |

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
