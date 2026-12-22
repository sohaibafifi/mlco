# XCO insertion experiments

[Implementation matrix, measured results and outstanding experiments](STATUS.md)

Run from the root of a Git checkout with Bash, [uv](https://docs.astral.sh/uv/)
and a C++17 compiler. The launcher creates `outputs/xco-paper/venv` with Python
3.12 and the workspace lockfile, then builds `packages/xco/native` for CVRP
and VRPTW training. It uses CPU only. The default study starts from scratch. It needs no
external solvers, Torch or `neuro_co` packages.

```bash
run=packages/xco/paper/run.sh
bash "$run" smoke                       # paired DFO by default
bash "$run" smoke --optimizer cma-es    # independent CMA-ES output directory
bash "$run" paper --stage fetch         # verify all 196 published inputs
bash "$run" paper --offline             # train, infer and report, using cached data
```

`bash packages/xco/paper/run.sh paper` also works from an empty directory of
outputs. It fetches missing data as it goes. The **smoke** profile runs one seed,
one instance per external panel and two per synthetic size. It reduces training
to one update for TSP and 14 for CVRP (16 scored constructions per update).
VRPTW scores 128 constructions in four paired steps or one CMA generation. It checks the code
path, not solution quality. Do not mix its numbers with the paper results.

## Run in stages

Each optimizer’s full profile trains 60 models, then evaluates two deterministic heuristics
and 20 trained rules per problem. To run it in stages instead of all at once:

```bash
run=packages/xco/paper/run.sh
out=outputs/study-01
bash "$run" paper --stage fetch
bash "$run" paper --out "$out" --stage train
bash "$run" paper --out "$out" --stage infer --offline
bash "$run" paper --out "$out" --stage report --offline
bash "$run" paper --out "$out" --stage interpret --offline
```

Pass `--optimizer paired-dfo` or `--optimizer cma-es` consistently at each
stage. The default destination is `outputs/xco-paper/OPTIMIZER/PROFILE/`.
A custom `--out` must be unique to each optimizer. Use a new `--out` for a fresh fit. Repeat the same command after interruption:
training resumes at completed rule files and inference at completed prediction
files. The manifest rejects changes to the protocol, source hashes and recorded
environment. Do not run two writers against the same directory. To split work,
pass e.g. `--problems cvrp` or `--problems tsp vrptw`. `--workers 5` controls
CVRP and VRPTW training threads. Keep it fixed across stages. For a synthetic-only run,
pass `--synthetic-only` in every stage and skip `fetch`.

The shared download cache is `outputs/xco-paper/data` (`--cache` overrides it).
`--offline` prevents dataset downloads. On a disconnected machine also set
`UV_OFFLINE=1` after priming the uv cache, or use the prepared interpreter:

```bash
outputs/xco-paper/venv/bin/python -m packages.xco.paper paper --stage report --offline
```

To solve a single JSON instance with an exported rule:

```bash
outputs/xco-paper/venv/bin/xco solve packages/xco/examples/cvrp50.json \
    --rule outputs/xco-paper/paired-dfo/paper/cvrp/rules/full-6.json --explain
```

## Training and controls

Every trained arm uses **all seeds 6–15**, synthetic training instances only,
and the final rule. There is no ranking of checkpoints or seeds. Each ablation
is a fresh fit under the same seed and update budget. `study.py` defines the
arms and `manifest.json` records their exact arguments.

| Problem | Full arm | Retrained ablation |
| --- | --- | --- |
| TSP | 12 insertion concepts, linear scorer | `no_regret`: omit the second-best edge gap |
| CVRP | 21 concepts, seven-leaf residual tree | `no_mutual`: omit the reciprocal customer-pair rank |
| VRPTW | 39 insertion concepts, two linear leaves | `no_impact`: omit the last seven impact concepts; keep scheduling, time features and feasibility checks |

TSP trains on size 20, with 128 baseline rollouts to standardize concepts and
300 updates to minimize distance. VRPTW trains on a synthetic Solomon-inspired
mixture of 50-customer instances. Both VRPTW arms use the same fixed
`new_route` split. They minimize vehicles, breaking fleet ties by distance.
The extra seven concepts measure waiting beyond the ready time, external time
margins, incompatibility, average detour, average downstream delay, time-aware
regret and lost predecessor slack.

`--vrptw-init cold` (default) starts all coefficients at zero. To reproduce
the earlier **fine-tuning** experiment, use the bundled seed-specific parent
averages. Use a separate directory and the same options for all its stages:

```bash
bash packages/xco/paper/run.sh paper --problems vrptw --optimizer paired-dfo \
  --vrptw-init historical --out outputs/historical-dfo
bash packages/xco/paper/run.sh paper --problems vrptw --optimizer cma-es \
  --vrptw-init historical --out outputs/historical-cma
```

The manifest records the initialization and hashes the parent vectors when
used. `cma==4.4.0` matches the original optimizer. The two-leaf VRPTW policies
export the final moving average. Each full VRPTW arm scores 19,200 constructions:
600 paired updates of 16 pairs, or 150 CMA generations of 16 candidates on eight
shared cases. The separate `xco train-vrptw --adaptive` experiment is not in this matrix.

CVRP uses the empty-start CVRP50 trainer (capacity 40), with 2,000 warm-up
and 2,000 specialization updates. Split screening uses additional cases whose
count depends on the available predicates. Both optimizers start the children
at their parent's score. CMA-ES restarts adaptation when the tree expands.

| Full profile | Paired DFO pairs | CMA-ES population × shared cases | Constructions/update |
| --- | ---: | ---: | ---: |
| TSP | 8 | 16 × 1 | 16 |
| CVRP | 64 | 16 × 8 | 128 |
| VRPTW | 16 | 16 × 8 | 32 paired / 128 CMA |

These budgets match the number of scored training routes per fit, not the
number of distinct instances, screening work, or wall time. Every candidate
gets one greedy start per case. Paired DFO exports its moving average.
CMA-ES exports its final distribution mean on TSP and CVRP. Neither picks the best sampled rule.
The [optimizer code](../src/xco/optim.py) is shared by the standalone CLI and
this runner. The [CVRP50 trainer](../src/xco/insertion.py) retains its own
paired update for exact replay of the archived rules.

Inference reloads each JSON rule and makes **one greedy construction** per
case, with no augmentation, restart, route repair or local search. TSP starts
with node zero and its farthest neighbour. Both trained vehicle routing policies start empty. The package's farthest-insertion and regret
heuristics run once on each case and are shared across paired comparisons.
These are constructive controls, not state-of-the-art search baselines.

## Held-out data and scoring

Synthetic panels use 128 cases per size (TSP and VRPTW: 20 and 50; CVRP: 50).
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

Each problem writes to `outputs/xco-paper/OPTIMIZER/{smoke,paper}/{tsp,cvrp,vrptw}`
or its subdirectory under `--out`.

* `manifest.json`, `rules/*.json`, `rules/*.meta.json`: protocol, revision,
  source hashes, fitted parameters, training seconds and rule checksums.
* `predictions/*.jsonl` and `cases.csv`: routes, case IDs, feasibility,
  reference gaps and elapsed time. Timing includes construction and solution
  validation, not dataset loading or checkpoint I/O. The report replays every
  saved route, verifies the recorded cost and requires a complete case list.
* `by_seed.csv` and `summary.csv`: per-panel seed means, counts and seed-level
  estimates. `total_vehicles` requires the entire panel to be valid. The
  `mean_distance` column describes valid cases, not a paired comparison.
* `paired_by_seed.csv` and `comparisons.csv`: full vs ablated or heuristic.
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
