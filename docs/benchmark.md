# Comparing routing methods

`neuroco benchmark` runs each selected method on every supplied instance.
It keeps the source distances, independently validates solutions and writes
a [common solve result](solving.md) per attempt. It requires no training run.

## Quick start

For a CVRP directory and the capacity-40 [pretrained model](models.md):

```bash
uv sync --all-packages --extra cp --extra report
uv run --no-sync neuroco benchmark instances/ \
  --methods neural,nearest_neighbour,pyvrp,ortools \
  --model cvrp50-aet --max-runtime 5 --seed 42 \
  --out-dir outputs/cvrp-benchmark
```

Open `outputs/cvrp-benchmark/report.html` in a browser. Use an empty output
directory outside the corpus. To run without classical solvers, omit
`--methods`. With a checkpoint or model the default is nearest neighbour and
neural inference. Without weights the default is nearest neighbour alone.

To reproduce a comparison from the [smoke experiment](experiments.md):

```bash
uv run --no-sync neuroco experiment recipes/smoke.yaml
uv run --no-sync neuroco benchmark experiments/smoke/datasets/tsp_seed0.npz \
  --problem tsp --ckpt experiments/smoke/runs/tsp/train_seed0/best.pt \
  --out-dir outputs/tsp-benchmark
```

## Corpus and methods

A file or directory can contain JSON, NPZ, TSPLIB `.tsp` and CVRPLIB `.vrp`
files in the [supported formats](solving.md). Directories are searched recursively
in sorted path order. Only put instance files and their references there.
Keep checkpoints, the model cache and benchmark outputs separate.

| Problem | Available methods |
|---|---|
| TSP | `nearest_neighbour`, `neural` |
| CVRP | `nearest_neighbour`, `neural`, `pyvrp`, `ortools` |
| CVRPTW | `nearest_neighbour`, `pyvrp`, `cpsat` |

`nn` aliases `nearest_neighbour`. Classical CVRPTW adapters require
`euc_2d`. Neural policies require coordinates and reject explicit cost matrices.
All selected methods must support all cases. A campaign accepts one neural
checkpoint via `--ckpt` or one catalogue entry via `--model`. Use
`--backend jax` for local JAX weights. Catalogue entries select the backend.
A single `--seed` applies to the whole campaign, with default 0.

A batched NPZ stores `coords` as `(B, N, 2)`. For CVRP, `N` includes the depot,
`demand` is `(B, N)` with a zero at the depot and `capacity` can be a scalar
or a vector of length `B`. Use `--problem` for archives without a problem label
and `--capacity` for missing vehicle capacity. For example, a CVRP test set
from `experiment` needs `--problem cvrp --capacity 50` if its recipe used 50.
Explicit flags must agree with values already supplied in the data.

### Best-known solutions

Pass `--bks references.json` with a JSON object mapping names to positive costs.
Names are paths relative to the corpus, including the extension. Batched NPZ
names include the zero-based row index after `#`. For a single input file use
its basename. A partial mapping is allowed.

```json
{
  "A/A-n32-k5.vrp": 784,
  "batch.npz#0": 12.5
}
```

A sibling `.sol` for a `.vrp` file can also supply a `Cost` line. When
`Route #1: ...` lines are present the loader checks the listed routes and
recalculates the cost. Customer indices start at 1 after the implicit depot.
Conflicting references, duplicate keys and unknown case names are rejected.

`gap_bks_pct` is 100 times (validated cost minus reference) divided by the
reference. A negative value means an improvement on the supplied reference.
Ensure the same units, fleet assumptions and rounding have been used. A BKS
carries no proof of optimality. The separate `bound` and `gap` columns retain
the solver's certified bound and relative gap where available.

## Time, memory and comparisons

Runs are sequential. `--max-runtime` gives each heuristic or classical search
a fresh budget in seconds (default 5). Neural greedy decoding runs to completion.
Measured latency includes the whole solver call, setup and validation. Corpus
loading, model download and report generation happen outside that timer.
Search limits can be exceeded by setup, cleanup and backend stopping granularity.

The first neural call loads the weights and can compile JAX code. Consecutive
calls with the same problem, size and capacity reuse the decoder and create
fresh input states. A shape or capacity change reloads it. The report separates
initial calls from subsequent calls, including after a resumed process starts.
RSS measures the whole process in decimal MB at the start, every 10 ms and
at the end. It includes libraries and memory retained by earlier calls.
Short allocation peaks may be missed. GPU memory is outside this measurement.

The report counts every status, including `unknown`, in the feasibility
denominator. Quality statistics use validated solutions. Absolute comparisons
group cases by problem, distance convention, size and capacity. Supply comparable
units within each group. Each pair uses the same case name, input hash and seed
with two validated costs. The signed difference is A minus B, so a negative
difference favors A. The cross-size comparison uses 100 times (A minus B)
divided by B for positive B. The 95% percentile bootstrap intervals use 2,000
paired resamples with seed 0. One pair yields no interval. Distinct filenames or
rows count as distinct observations, so remove repeated cases before interpreting
an interval. Review the paired sample size alongside the status counts.

## Outputs and recovery

- `manifest.json` stores the campaign plan, fingerprints, package versions,
  backend, device, budget and status.
- `runs/<index>/<method>/solution.json` and `run.json` retain the solution,
  checks, provenance and metrics. These runs also work with `neuroco results`.
- `results.csv` contains one row per attempt. `results.parquet` is generated
  when PyArrow is installed. Use `--parquet` to require it or `--no-parquet`
  to disable it. The `report` extra includes PyArrow.
- `summary.json` and the self-contained `report.html` provide the aggregate
  and paired comparisons. The CLI prints the summary to stdout and progress
  to stderr.

Repeat the same command with `--resume` after an interruption. The runner
checks the corpus, weights and configuration, validates completed result
checksums and receipts, and regenerates the reports. Missing attempts and
`error` or `invalid` attempts are retried. A completed `unknown` or proven
`infeasible` outcome is retained. A different budget, seed, method list or
environment needs its own output directory. Time-limited search can vary across
runs even with the same seed.

Exit code 0 means the campaign completed without invalid results or solver
errors. Code 1 means some attempts failed and their details are in the report.
Code 2 indicates a configuration, input, dependency or output error.
