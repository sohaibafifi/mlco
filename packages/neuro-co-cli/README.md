# neuro-co-cli

The `neuroco` command trains, evaluates and explains core policies. It also solves supplied instances and compares methods on routing datasets.

```bash
uv run --no-sync neuroco train --problem cvrp --algo pomo --size 20 \
  --epochs 1 --steps-per-epoch 2 --batch-size 8 --out-dir outputs/cvrp
uv run --no-sync neuroco eval --problem cvrp --algo pomo --size 20 \
  --ckpt-path outputs/cvrp/best.pt
uv run --no-sync neuroco explain --problem cvrp --size 20 \
  --ckpt-path outputs/cvrp/best.pt --out-dir outputs/cvrp-explain
```

Training writes `best.pt`, `latest.pt`, and `metrics.json` under `--out-dir`.
Use matching problem, size, and algorithm settings when evaluating.
`neuroco probe`, `results`, `stats`, `figures`, `experiment`, and `budget` have their own
`--help` pages. Energy reports use the separate `neuroco-aet-report` command.

See [training](../../docs/training.md) for backbones and JAX.

`neuroco solve instance.vrp --ckpt outputs/cvrp/best.pt --out solution.json`
solves supplied data and exports a common result with independent routing checks.
Without a checkpoint, the default is the nearest-neighbour reference heuristic.
See [solving instances](../../docs/solving.md) for formats, status, and solver options.

## Pretrained policies and benchmarks

```bash
neuroco models list --solve-only
neuroco models info cvrp50-aet
neuroco models download cvrp50-aet
neuroco solve case.json --model cvrp50-aet --out solution.json
neuroco benchmark instances/ --methods neural,nearest_neighbour \
  --model cvrp50-aet --out-dir outputs/benchmark
```

The example uses CVRP with capacity 40. Use `--ckpt PATH` for local weights.
See the [model catalogue](../../docs/models.md) for aliases and cache settings,
and [benchmarking](../../docs/benchmark.md) for best-known costs, paired
comparisons, optional Parquet export and safe resumption.
