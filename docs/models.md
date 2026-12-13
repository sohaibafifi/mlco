# Pretrained model catalogue

`neuroco models list` and `info` read the index shipped with the CLI.
They work offline without weights, solver extras or JAX.

```bash
uv run --no-sync neuroco models list
uv run --no-sync neuroco models list --problem cvrp --solve-only
uv run --no-sync neuroco models info cvrp50-aet --json
uv run --no-sync neuroco models download cvrp50-aet --cache-dir outputs/models
```

All three commands accept `--json`. Use `--backend torch`, `--backend jax`
or `--backend scale` to filter the list. The default download output is the
absolute path to the selected checkpoint. The whole archive is cached together
with its license, examples, configurations and validation records.

## Solve the included example

The pack includes a CVRP instance with 50 customers and capacity 40. Run the
download above first, then use the same cache for subsequent commands.

```bash
example=outputs/models/mlco-checkpoints-v0.2.0-cvrp50-aet/examples/cvrp50-capacity40.json
uv run --no-sync neuroco solve "$example" --model cvrp50-aet \
  --cache-dir outputs/models --out outputs/solution.json
uv run --no-sync neuroco benchmark "$example" --model cvrp50-aet \
  --cache-dir outputs/models --out-dir outputs/model-comparison
```

The [benchmark](benchmark.md) compares the model with nearest neighbour by
default. Open `outputs/model-comparison/report.html` to inspect the result.
A single instance checks the installation. Use a held-out corpus to estimate quality.

## Model selection

The `checkpoints-v0.2.0` index contains 34 models from four
[checkpoint packs](checkpoints.md). Ten support [neural solve](solving.md).
The other entries are available for their respective task-specific workflows.

| Alias | Runtime | Training problem | Training capacity | Training seed |
|---|---|---|---:|---:|
| `tsp20` | Torch | TSP20 | n/a | 42 |
| `tsp20-jax` | JAX | TSP20 | n/a | 42 |
| `cvrp20` | Torch | CVRP20 | 50 | 42 |
| `cvrp20-jax` | JAX | CVRP20 | 50 | 42 |
| `cvrp50-aet` | Torch | CVRP50 | 40 | 1 |
| `cvrp50-aet-seed1` through `cvrp50-aet-seed6` | Torch | CVRP50 | 40 | 1 through 6 |

`cvrp50-aet` and `cvrp50-aet-seed1` refer to the same checkpoint.
`models info` shows the canonical ID, aliases, architecture, training summary,
archive hash, weight hash and eligibility for `solve`. `--seed` on a solve or
benchmark controls solver randomness. Select a different trained model by ID.

Use either `--model NAME` or `--ckpt PATH`. Named models select their backend
automatically. Install the JAX extras to run JAX checkpoints. The CLI checks
the problem, backend and capacity before installing a named model. A different
number of customers is allowed. To study generalization across capacities, add
`--allow-capacity-mismatch`. The solver always uses the supplied instance's
capacity and records the training capacity separately. Input coordinates and
demand stay in the original units. Inspect the distribution and distance
convention before comparing costs.

## Downloads and cache

1. An existing cache entry is verified against the bundled index on each use.
2. On a cache miss, `--source DIR` reads a local archive from the specified
   directory. Use it for offline installation. Without this option, the CLI
   looks in `dist/checkpoints-v0.2.0/` under the current directory and otherwise
   downloads the pinned archive from the project's GitHub release.
3. The CLI checks the archive size and SHA-256, extracts regular files in a
   temporary directory, verifies the pinned checksum list and file digests,
   then installs the pack by renaming the directory. A corrupt cache entry
   raises an error and stays intact. Use a new cache directory to reinstall.

The default location is `$XDG_CACHE_HOME/neuroco/models` or
`~/.cache/neuroco/models`. `--cache-dir` overrides that location on
`models download`, `solve` and `benchmark`. All three also accept `--source`.

```bash
uv run --no-sync neuroco models download tsp20 --source dist/checkpoints-v0.2.0
```

## Python

```python
from neuro_co.cli.models import model_info, resolve_model
from neuro_co.problems import load_instance, solve

instance = load_instance("instance.vrp")
info = model_info("cvrp50-aet")
if (instance.problem, instance.capacity) != (info.problem, info.capacity):
    raise ValueError("Check the problem and vehicle capacity before evaluating this model")
model = resolve_model(info.name)
result = solve(instance, checkpoint=model.checkpoint, backend=model.backend)
```

`resolve_model` checks whether the model supports neural solving and verifies
the files. Python callers choose their own policy for out-of-distribution inputs.
Use `download_model` to install models for other workflows.

For maintainers, regenerate the index only from reviewed release metadata and
archives with `python scripts/build_model_catalog.py dist/checkpoints-v0.2.0`.
Review the aliases and hashes before distributing an updated CLI.
