# MLCO

Python packages for neural combinatorial optimization: routing and scheduling
policies, energy accounting and explanation methods.

## Install

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sohaibafifi/mlco.git
cd mlco
uv sync --all-packages
```

## Train and evaluate

```bash
uv run --no-sync neuroco train --problem cvrp --algo pomo --size 20 \
  --epochs 1 --steps-per-epoch 2 --batch-size 8 --device cpu \
  --out-dir outputs/cvrp
uv run --no-sync neuroco eval --problem cvrp --algo pomo --size 20 \
  --ckpt-path outputs/cvrp/best.pt --device cpu
```

Training writes checkpoints and metrics to `--out-dir`. See
[training](docs/training.md) for Mamba and JAX, and
[getting started](docs/getting-started.md) for installation options.

For a complete CPU experiment, including a classical baseline, evaluation,
explanation, and a report:

```bash
uv sync --all-packages --extra report
uv run --no-sync neuroco experiment recipes/smoke.yaml
```

See [experiments](docs/experiments.md) for isolated campaigns, retries, and results.

To solve supplied routing data and export a validated solution:

```bash
uv run --no-sync neuroco solve instance.vrp --ckpt outputs/cvrp/best.pt --out solution.json
```

The [solve API and command](docs/solving.md) also support reference heuristics and
optional classical backends, with a common result and explicit solver status.

Compare a pretrained model with nearest neighbour on a CVRP corpus with capacity 40:

```bash
uv run --no-sync neuroco models list --solve-only
uv run --no-sync neuroco models info cvrp50-aet
uv run --no-sync neuroco benchmark instances/ --model cvrp50-aet --out-dir outputs/benchmark
```

See the [model catalogue](docs/models.md) for a runnable example using the
included data and [benchmarking](docs/benchmark.md) for paired comparisons,
time budgets and resumption. Pretrained checkpoint packs are documented in
[checkpoint releases](docs/checkpoints.md).

## Packages

| Package | Purpose |
|---|---|
| [core](packages/neuro-co-core/README.md) | Environment interfaces and registry, policies, training algorithms, and optional backends |
| [cli](packages/neuro-co-cli/README.md) | Training, evaluation, explanation, and experiment commands |
| [scale](packages/neuro-co-scale/README.md) | Partitioning and hierarchical policies for large routing instances |
| [aet](packages/neuro-co-aet/README.md) | Energy measurement and Amortized Efficiency Threshold analysis |
| [attr](packages/neuro-co-attr/README.md) | Action attribution, faithfulness checks, and stability |
| [probe](packages/neuro-co-probe/README.md) | Encoder probes and embedding analysis |
| [cax](packages/neuro-co-cax/README.md) | Constraint-based explanation methods |
| [dual](packages/neuro-co-dual/README.md) | Multiplier-based cost shaping and policy conditioning |
| [problems](packages/neuro-co-problems/README.md) | Torch/JAX environments, problem concepts, and optional classical solvers |
| [xai](packages/neuro-co-xai/README.md) | Convenience imports for the explanation packages |
| [xco](packages/xco/README.md) | Standalone explainable routing rules, training and CPU inference |

[Documentation](docs/index.md) covers usage and development.
The code is licensed under [MIT](LICENSE).
