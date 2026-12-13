# Versioned checkpoint archives

Checkpoint releases have their own tags, starting with `checkpoints-v0.2.0`.
Package versions stay at 0.2.0. The first prepared release uses compatible loader
commit `04bdb26e315d85b73fe260b271b2182c58556da5`.

## Prepared assets

The local output directory is `dist/checkpoints-v0.2.0/`.

| Archive suffix | Models | Coverage |
| --- | ---: | --- |
| `torch.tar.gz` | 14 | TSP20, CVRP20, CVRPTW50, OP50, PDP50, FJSP10 |
| `jax.tar.gz` | 2 | TSP20 and CVRP20 |
| `cvrp50-aet.tar.gz` | 6 | CVRP50, capacity 40, seeds 1 through 6 |
| `scale.tar.gz` | 12 | Corrected S1/Q30, S2/Q30, S3/Q30 and S3/Q250 |

Full asset names start with `mlco-checkpoints-v0.2.0-`. Each archive contains one
versioned top-level directory, an MIT license, usage instructions, model configs,
training summaries, source checkpoint hashes, CPU validation reports, a manifest
and SHA256SUMS. The output also contains `release-assets.json`, outer checksums,
`release-notes.md` and `PUBLISH.md` with the exact draft-release command.

Torch and scale exports preserve every model tensor and remove training state.
Matched Torch exports retain step and epoch metadata for correct CLI evaluation.
JAX files remain unchanged because the current loader needs the full saved tree,
including optimizer arrays. These packs support inference; exact training resume
is not part of their contract.

CVRP50 AET models were trained with capacity 40. Use their included example or a
matching supplied instance with `neuroco solve`. Generic legacy `neuroco eval`
uses capacity 50 and does not reproduce that distribution.

## Build and verify

The preparation recipe reads the audited local import at
`checkpoints/manifest-2026-11-10.json` and its checkpoint files. Those local inputs
are intentionally excluded from Git. A source checkout by itself cannot rebuild
the trained weights. The public archives carry the exported bytes and their
provenance, so consumers do not need the original training workspace.

```bash
uv run --no-sync python scripts/prepare_checkpoint_release.py \
  --version 0.2.0 --out-dir dist/checkpoints-v0.2.0
```

Use an absent or empty output directory. This recipe does not overwrite an
existing release. It checks source hashes, exports identical weight tensors,
validates all 34 models on CPU and builds deterministic archives with normalized
order, ownership, permissions and timestamps. It reopens every generated archive
and checks member names and checksums. Files must be smaller than 2 GiB.

For a downloaded release, from the asset directory:

```bash
shasum -a 256 -c SHA256SUMS
tar -xzf mlco-checkpoints-v0.2.0-torch.tar.gz
cd mlco-checkpoints-v0.2.0-torch
shasum -a 256 -c SHA256SUMS
```

Run `scripts/verify_checkpoint_release.py --payload-root <directory>` in the
compatible MLCO environment to repeat functional checks on extracted packs. It
finds `<directory>/*/models/*/release.json`. Install the JAX extra to verify JAX.
The small CPU checks establish loading and basic feasibility. Scale checks use
size 20; training completion records cover 2,000 updates at size 1,000. These
checks do not establish convergence, quality bounds or accelerator performance.

Focused archive-builder tests run with:

```bash
uv run --no-sync python -m pytest packages/neuro-co-cli/tests/test_checkpoint_release_builder.py
```

## Publish when ready

The preparation command creates local files. It does not push commits, create a
tag, upload assets or publish a release. Review the prepared `release-notes.md`
and `PUBLISH.md` before running their commands.

The compatible code commit must exist on GitHub before the draft can target it.
At preparation time GitHub did not contain `04bdb26`, and the local release branch
had two existing commits ahead of its origin tracking ref. The publishing
instructions include pushing this exact compatible commit before creating the
draft. Avoid targeting a moving default branch. Keep published versioned assets
unchanged; prepare a new checkpoint version for changed model files.

Research formats requiring absent owning code, older scale snapshots with an
unproven training budget, and historical local wheels are outside this first
checkpoint release.
