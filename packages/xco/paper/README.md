# XCO paper protocol · model-tree-v1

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
`outputs/xco-paper/model-tree-v1/paper/both/`. The command uses CPU only.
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
for stage in train infer report interpret; do
  bash "$run" paper --offline --stage "$stage" --parallel 4 --out outputs/study-02 || break
done
python3 packages/xco/paper/status.py outputs/study-02
```

`--offline` requires the dataset cache at `outputs/xco-paper/data` or `--cache`.
Set `UV_OFFLINE=1` if build dependencies are already cached and the machine has
no network. For a diagnostic subset use `--problems tsp`, `--optimizer cma-es`
or `--synthetic-only` with its own `--out`, consistently across stages.
The smoke profile uses one seed, 384 constructions per fit, one growth attempt,
one case per published panel and two per synthetic size.

## One training loop

The main model is a binary **model tree with affine leaves**. The initial
question separates the two stages of TSP insertion (`progress <= 0.5`) or
existing-route versus new-route actions in CVRP and VRPTW (`new_route <= 0.5`).
A threshold is a question about a candidate action, never a way to partition
a tour. All coefficients start at zero. The task adapters define concept units,
scales, constant opening features, feasible actions and the synthetic generator.

For each problem, seed 6–15, optimizer and [arm](STATUS.md), call
`xco.train_tree`. Each arm starts from scratch. No expert, historical weights,
validation selection or literature case enters the fit. Use the same tasks and
seeds in every comparison. Paired DFO and CMA-ES both score exactly **128,000
complete constructions** per fit, divided into six stages. This matches the
number of scored solutions, not distinct instances, wall time or optimizer steps.

1. One block costs 128 constructions: four paired DFO updates with 16 opposite
   perturbations each, or one CMA-ES generation with 16 candidates on eight
   shared cases. Both use fresh synthetic batches. Within each stage, offsets
   start at zero around the inherited rule. Paired DFO exports its moving average;
   CMA-ES exports the final distribution mean. Neither picks the best sample.
2. In `full`, `independent` and the feature ablation, reserve 1,024 constructions
   at each of the first five boundaries. Observe the four top moves per step on
   16 cases. Propose cut points near the 20th, 50th and 80th percentiles within
   a leaf. Test 64 signed intercept shifts on eight cases, then the best six on
   32 fresh cases. Compare one child and the parent on 152 further cases.
   This is 16 + 64×8 + 6×32 + 2×152 = 1,024. The remaining 122,880 calls fit
   coefficients. Fixed trees and the linear ablation use all 128,000 for fitting.
3. Accept a branch only if the mean paired gain exceeds its standard error
   without increasing total vehicles on VRPTW. Use the fleet difference when
   nonzero, otherwise the distance difference divided by the summed distances.
   This is a training heuristic, not a significance claim. Discard the temporary
   intercept shifts: both child leaves inherit the same parent coefficients.
4. For each coefficient, leaves in a root branch share a perturbation with a
   local component of scale 0.45. `independent` removes the shared component,
   keeping inheritance. If a tree stays at two leaves, the two arms can coincide.
   The final leaf count and each branch decision are recorded in the rule metadata.

The fixed controls use the context root, then `isolation <= 1` in each half for
four leaves. The seven-leaf control additionally tests `tour_dist <= 2` (TSP)
or `depot_dist <= 2` (CVRP and VRPTW) in the first three of those four leaves.
The feature ablation removes the selected columns from both branches and slopes.
Time-window feasibility stays active even when the impact concepts are absent.

## Inference

Each model makes one deterministic greedy construction. TSP starts with city
zero and its farthest neighbour. Vehicle routing starts empty and inserts one
customer at a time. In VRPTW a customer can open a route only if it cannot be
inserted in an existing one. The final state is validated as constructed, with
no restart, repair, route partitioning, augmentation or local search. Separate
farthest and regret insertion controls use no learned rule.

```bash
outputs/xco-paper/venv/bin/xco solve packages/xco/examples/cvrp50.json \
  --rule outputs/xco-paper/model-tree-v1/paper/both/cvrp/rules/paired-dfo.full-6.json --explain
```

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
