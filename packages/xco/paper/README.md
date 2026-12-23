# XCO paper protocol · residual-v2

[One-page study matrix](STATUS.md) · [Training code](../src/xco/tree.py) · [Task adapters](../src/xco/tree_data.py)

## Run the campaign

From the repository root with Bash, `uv`, a C++17 compiler and internet for the
first download:

```bash
bash packages/xco/paper/run.sh paper --parallel 4
```

This creates a Python 3.12 environment from `uv.lock`, builds the three native
training kernels, checks the datasets, trains both optimizers on all three
problems, reloads the JSON rules, runs inference and controls, validates the
predictions and computes interpretability. Results go to
`outputs/xco-paper/residual-v2/paper/both/`. The command uses CPU only.
`--parallel` counts simultaneous jobs. `--workers` counts native threads per
job (default one). Keep their product below your available CPU count. Inference
timings from concurrent jobs describe that workload, not isolated latency.

```bash
# Installation check, separate outputs. Never report these scores as paper results.
bash packages/xco/paper/run.sh smoke --parallel 4
# Follow an active paper run without starting another writer.
python3 packages/xco/paper/status.py
```

A complete run produces four top-level files:

| File | Contents |
|---|---|
| `RESULTS.md` | Main results and ablation tables for all tasks |
| `results.csv` | Quality, compliance, inference times, sparsity, depth and explanation sizes |
| `contrasts.csv` | Paired differences, case counts and descriptive 95% intervals |
| `training.csv` | Rule hashes, training time, final leaves and measured budget per fit |

### Resume or run in stages

Repeat the same command after interruption. Completed rules, prediction files
and interpretation records are reused. An incomplete fit starts again. The
manifest rejects changed inputs, sources, dependencies or budgets. Use a new
`--out` for an independent campaign. Never start concurrent writers in one run.

```bash
run=packages/xco/paper/run.sh
bash "$run" paper --stage fetch
for stage in train confirm infer report interpret; do
  bash "$run" paper --offline --stage "$stage" --parallel 4 --out outputs/study-02 || break
done
python3 packages/xco/paper/status.py outputs/study-02
```

`--offline` requires the dataset cache at `outputs/xco-paper/data` or `--cache`.
Set `UV_OFFLINE=1` if build dependencies are already cached and the machine has
no network. For a diagnostic subset use `--problems tsp`, `--optimizer cma-es`
or `--synthetic-only` with its own `--out`, consistently across stages.
The smoke profile uses one training seed, 1,792 fitting constructions per
model, short screening rounds, one case per published panel and two per
synthetic size. Skip the `confirm` stage for studies excluding CVRP.

## One training loop

[Paired DFO: exact update, citations and BibTeX](DFO.md) · [Separate TSP impact experiment](TSP_IMPACT.md)

`xco.train_tree` fits a binary model tree with affine leaves. Each task uses
its own concepts, feasible actions and synthetic generator. The same code fits
all three trees from scratch. No expert labels, saved parameters, validation
selection or benchmark instances enter training. All ten seeds (6–15) count.

1. Fit a two-leaf parent on 50-node TSP or 50-customer vehicle instances for
   2,000 updates. TSP branches on `progress <= 0.5`; both initial scores are
   `3 * tour_dist - 2 * delta`. Both vehicle tasks branch on `new_route <= 0.5`.
   The initial score is `3 * depot_dist - 2 * delta` for an existing route and
   `depot_dist` for opening one. Only the `zero` arm starts from all zeros.
2. Expand the parent from 11 to 12, 15 to 21, or 32 to 39 concepts. Retain the
   exact parent score: the additional regret, partner or impact slopes start at
   zero. In a feature ablation the omitted columns cannot score or branch.
3. Learn five predicates, alternating the two root subtrees. For each, observe
   the four highest-ranked actions per step on 24 training cases. Propose
   thresholds near the 20th, 50th and 80th percentiles within each eligible
   leaf. Compare signed intercept shifts of 0.25 or 1 on fresh rounds of 32,
   128, 512 and 1,024 cases. Each round keeps the top eighth (at least two,
   when available). Rank by total distance, or by total vehicles then distance
   for VRPTW. Keep the winning predicate, discard all probe shifts before
   fitting. There is no immediate-gain gate and no choice among fitted rules.
4. Fit residuals for 2,000 updates, introducing a branch at steps 1, 301, 601,
   901 and 1,201. Both children inherit their parent's current parameters and
   moving average. Each leaf adds the scaled sum of a shared correction for
   its root subtree and a local correction, with factors `sqrt(1 - 0.45²)` and
   `0.45`. Shrink the local parameters by division by `1 + 2 * rate * 0.05`.
   `independent` uses only the local correction with unit factor.

Each optimizer spends **512,000 constructions on coefficients**: 4,000
updates × 128. Paired DFO compares 64 opposite pairs per update, one fresh
case per pair, and exports the final moving average. CMA-ES evaluates 16
candidates on eight shared cases, restarts covariance adaptation when the
dimension changes, and exports the final regularized centre. These are equal
fitting budgets, not equal numbers of unique instances or equal total compute.
`training.csv` separates fitting, branch screening (including probes), total
constructions and elapsed time. `rules/*.meta.json` records both phases,
branch conditions, screening counts and growth steps.

The five additional predicates are learned in `full`, `independent`, `zero`
and the feature ablation. The fixed controls use the same insertion schedule
but no screening. `fixed2` keeps only the context root. `fixed4` additionally
uses `isolation <= 1` in each half. `fixed7` also tests `tour_dist <= 2` (TSP)
or `depot_dist <= 2` (vehicle tasks) in the first three of those four leaves.
`linear` uses a single leaf throughout. The CVRP paired-DFO path also backs
`train-insertion` and reproduces the historical 21- and 20-concept recipes.

## Large CVRP50 comparison

`all` fits the 60 full models first, then compares the 20 full CVRP models
against Clarke–Wright and Generalized Savings **before** fitting the 420
ablations. The plan is fixed for the entire run. The two CVRP50 streams use
`CVRP(50, 40).sample` with NumPy seeds 15207050 (`replication`, examined in
previous studies) and 261223505 (`holdout`, newly reserved). Each contains
10,000 instances. The smoke profile uses two cases on different streams.

`cvrp/confirmation/` contains the rule hashes, packed routes, case costs and
`comparisons.csv`. The native batch decoder runs each full rule once. Python
checks coverage, capacity, depot returns and distance on every route. The two
controls rank pairs once by `saving = d(0,i) + d(0,j) - d(i,j)` or by
`saving - 0.4 * d(i,j) + 0.4 * abs(d(0,i) - d(0,j))` respectively. They merge
compatible route ends in that order. Neither modifies an XCO solution.

The primary recovery check is paired DFO vs Generalized Savings on `holdout`.
`delta` is mean XCO distance minus mean control distance. `delta_pct` divides
that difference by mean control distance and multiplies by 100. `lo95` and
`hi95` bound the **absolute** difference: percentile intervals from 2,000
crossed bootstrap draws of training seeds and case IDs with replacement.
Each sampled instance stays paired across methods. These intervals are
approximate, especially with ten seeds. Secondary contrasts are descriptive.
An interval containing zero does not establish superiority.

## Inference

Each model makes one deterministic greedy construction. TSP starts with city
zero and its farthest neighbour. Vehicle routing starts empty and inserts one
customer at a time. In VRPTW a customer can open a route only if it cannot be
inserted in an existing one. The final state is validated as constructed, with
no restart, repair, route partitioning, augmentation or local search. Separate
farthest and regret insertion controls use no learned rule. For CVRP, we also
run the two savings policies above. For VRPTW, parallel regret-3 starts from
a greedy clique of incompatible customers, adding distant customers up to
the capacity lower bound. It compares the best three route options per
customer, including penalized unused vehicles. It does not seed XCO.

```bash
outputs/xco-paper/venv/bin/xco solve packages/xco/examples/cvrp50.json \
  --rule outputs/xco-paper/residual-v2/paper/both/cvrp/rules/paired-dfo.full-6.json --explain
```

### Native inference

```bash
bash packages/xco/paper/run.sh smoke --backend native --parallel 4
bash packages/xco/paper/run.sh paper --backend native --parallel 1
```

`--backend native` runs the three XCO insertion policies and every control in
[C++17](../native/README.md). It also runs both savings controls in C++ on
the two large confirmation panels. Training uses the same native batch kernels
with either backend. Python handles the optimizers, independent solution
checks, explanation replay and statistics.

Use the same backend for every stage. Native outputs default to
`outputs/xco-paper/residual-v2/<profile>/<optimizer>-native/`. The manifest
and prediction records identify the backend. A different backend cannot
resume in the same folder. The timer starts after loading the rule and
preparing the input matrix. It includes the call, construction and native
validation, and stops before copying the returned routes to Python. Use one
process for latency measurements.

Two numerical conventions matter on rounded instances:

* Native TSP assigns equal insertion costs an edge rank in tour order, as in
  the training kernel. The Python interpreter uses a stable sort for this
  replay. The original Python backend keeps NumPy's default sort.
* Both savings controls retain the original normalization. Native inference
  sums the distance matrix in row order and evaluates the Generalized Savings
  formula left to right with floating-point contraction disabled. The original
  backend uses NumPy's mean and a BLAS dot product. Near ties can change order.

These choices can change routes and costs. Compare quality and runtime from
one backend at a time. Never attach native timings to archived Python costs.
`--backend python` remains the default for the original protocol.

## Held-out data and scoring

Every problem uses 128 synthetic test cases per size (20 and 50).
The test RNG streams are separate from training and identical across arms and
seeds. The external test inputs and references are fixed in `references.csv`;
`panels.py` pins the SINTEF archive hashes. Files are fetched from the original
hosts and verified on every read. No archive from a previous experiment is
required. Do not tune on these panels. Cases examined in earlier research
should be described as retrospective benchmarks, not unseen holdouts.

| External panel | Instances | Objective and reference |
| --- | ---: | --- |
| [TSPLIB](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html) | 20 named symmetric EUC_2D cases, 51–150 cities | Rounded tour distance vs optimum |
| [CVRPLIB](https://galgos.inf.puc-rio.br/cvrplib/en/cvrp/instances) | Augerat A (27), B (23), ten smallest Uchoa X | Rounded distance vs published reference. Require exactly `k` routes for A/B; X has no imposed fleet size. |
| [Solomon](https://www.sintef.no/projectweb/top/vrptw/100-customers/) | 56 × 100 customers | Fleet first, then unrounded Euclidean distance |
| [Gehring & Homberger](https://www.sintef.no/projectweb/top/vrptw/200-customers/) | 60 × 200 customers | Same hierarchy, capacity, service and depot-return constraints |

For EUC_2D both the policy and scorer use `floor(d + 0.5)` per edge. A fleet
violation is recorded as invalid, never as a competitive gap. Report compliance
and denominators alongside distance. For VRPTW, distinguish the input fleet
limit from the reference vehicle count. Compare distances only at equal fleet
size. A gap to a reference is `100 * (distance / reference - 1)`.

## Read the results

Each of `tsp/`, `cvrp/` and `vrptw/` contains the following files.

* `manifest.json`, `rules/*.json`, `rules/*.meta.json`: protocol, revision,
  source hashes, fitted parameters, training seconds and rule checksums.
* `predictions/*.jsonl` and `cases.csv`: routes, case IDs, feasibility,
  reference gaps and elapsed time. Timing includes construction and solution
  validation, not dataset loading or checkpoint I/O. The report replays every
  saved route, verifies the recorded cost and requires a complete case list.
* `by_seed.csv` and `summary.csv`: per-panel seed means, counts and seed-level
  estimates. `total_vehicles` requires the entire panel to be valid. The
  `mean_distance` column describes valid cases, not a paired comparison.
* `paired_by_seed.csv` and `comparisons.csv`: the full rule vs its own ablations and controls, plus paired DFO full vs CMA-ES full.
  Positive `compliance_delta_pp` favours full. Negative `vehicles_delta` or
  `distance_delta_pct` favours full. Distance is the mean of per-case
  `100 * (full / control - 1)` over mutually valid cases, restricted to equal
  vehicles on VRPTW. Read `common_valid` and `distance_pairs` first.

Intervals are descriptive 95% Student-t intervals across training seeds on
the fixed panel. They do not measure uncertainty over new instances or adjust
for multiple comparisons. Missing seed statistics suppress the aggregate;
`available` and `runs` show why. Deterministic heuristics have no seed interval.

## Interpretability

`--stage all` includes interpretation. `--stage interpret` reads an existing run
with the same protocol and source hashes. It profiles learned rules only, after
timed inference. A replay must return the exact saved routes, even when two
routes cost the same. A mismatch stops the report. Replay never replaces a
solution, searches for another route or changes the performance measurements.
`profiles/` caches the counts for each rule against the predictions checksum.

* `interpretability.md` displays the full and ablated rules side by side by
  panel. `interpretability_cases.csv` includes the validity flag for each case.
  All constructed routes contribute to interpretability, including fleet violations.
* `interpretability_by_seed.csv` pools counts within each panel and seed.
  `interpretability.csv` gives each seed equal weight and uses the same interval
  calculation and missing-value policy as the performance report.
* `concept_usage.csv` counts appearances on each side of the explanation for
  every named concept, including unused ones. `appearance_pct` divides the sum
  of the two counts by the number of trade-offs. Several concepts can appear in
  one explanation, so concept percentages need not sum to 100.

The comparison is local to the winner and runner-up. For a strict trade-off,
`msx` selects the fewest positive logit contributions needed to outweigh all
negative contributions, then the negative terms that make the last positive
term necessary. `mean_msx_size` counts both sides including any intercept
contribution. `mean_msx_concepts` omits the intercept. Branch tests are counted
separately. Forced moves (`single`), numerical ties (`tie`) and decisions with no
opposing terms (`dominance`) count toward total decisions and coverage but do
not enter either mean. Without a trade-off, the size is undefined, not zero.

A concept is **unused** if no split tests it and its slope equals zero in every
leaf. `concept_sparsity_pct` measures that fraction of the rule vocabulary.
`slope_sparsity_pct` counts exact zero slopes across all leaf–concept pairs,
excluding intercepts. Small nonzero coefficients count as active. Depth counts
split tests, with zero for a linear rule. `mean_leaf_depth` weights leaves equally;
`mean_winner_depth` weights them by how often a winning move reached them.
These are properties of the model and its decisions, not a human comprehension test.
