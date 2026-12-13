"""Prepare versioned public checkpoint packs from an audited local import.

Run with the MLCO workspace environment. This exports weights, performs CPU
inference checks, and builds archives; it does not create a GitHub release.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from pathlib import Path

REPOSITORY = "https://github.com/sohaibafifi/mlco"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def tensor_digest(state: dict) -> str:
    result = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        result.update(json.dumps([name, str(cpu.dtype), list(cpu.shape)]).encode())
        result.update(cpu.numpy().tobytes())
    return result.hexdigest()


def export_torch(
    path: Path, state: dict, config: dict, scale: bool = False, progress: dict | None = None
) -> str:
    import torch

    state = {key: value.detach().cpu().clone() for key, value in state.items()}
    for name, tensor in state.items():
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Non-finite weights: {name}")
    payload = {"state_dict": state, "config": config} if scale else {"model": state, "arch": config}
    if progress:
        payload.update(progress)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    path.write_bytes(buffer.getvalue())
    saved = torch.load(path, map_location="cpu", weights_only=True)
    exported = saved["state_dict" if scale else "model"]
    expected = tensor_digest(state)
    if tensor_digest(exported) != expected:
        raise RuntimeError("Export changed model tensors")
    return expected


def example(path: Path, problem: str, size: int, capacity: float | None = None) -> None:
    import numpy as np

    rng = np.random.default_rng(20261110)
    count = size + (problem == "cvrp")
    value = {
        "schema": "neuro-co-instance/v1",
        "problem": problem,
        "coords": rng.random((count, 2)).tolist(),
    }
    if capacity is not None:
        demands = rng.integers(1, 10, count)
        demands[0] = 0
        value.update(demand=demands.tolist(), capacity=capacity)
    write_json(path, value)


def bundle_readme(bundle: str, version: str, commit: str) -> str:
    common = f"""# MLCO checkpoints v{version}: {bundle}

Compatible code: [{commit}]({REPOSITORY}/tree/{commit}), package version 0.2.0,
Python 3.11 or 3.12. Checkpoint release tag: `checkpoints-v{version}`.
The code and these MLCO-trained weights are distributed under the included MIT license.

Install the compatible source with `git clone {REPOSITORY}.git`, enter the checkout,
run `git checkout {commit}`, then `uv sync --all-packages --extra jax`.
Pass checkpoint paths from this extracted archive to commands run in that checkout.
The examples below assume this archive is the current directory and the checkout's
`neuroco` and `neuroco-scale` commands are on PATH.

Run `shasum -a 256 -c SHA256SUMS` from this extracted directory before use.
Each model includes its configuration, training summary, source checkpoint hash,
and CPU smoke validation. The manifest describes exported file bytes; source
checkpoint hashes identify the unchanged input artifacts. Torch exports retain
identical model tensor values while omitting optimizer and random-generator state.
These are inference packs. JAX retains its original complete checkpoint because
its current loader requires optimizer arrays; exact training resume is not promised.

The CPU checks cover basic loading and inference. They do not establish convergence,
a quality guarantee, or accelerator behavior. Training and test distributions and
checkpoint selection rules are recorded per model. Keep published versions immutable.

"""
    if bundle == "torch":
        return (
            common
            + """## Models and use

14 best checkpoints: TSP20 and CVRP20 at seed 42; CVRPTW50, OP50, PDP50 and
FJSP10 at seeds 0, 1 and 2. AM/POMO throughout. The matched TSP/CVRP models
use 10 epochs of 100 updates and one training seed. Historical training results
and the fresh CPU smoke checks have separate files and scopes.

```bash
neuroco solve examples/tsp20.json --ckpt models/tsp20-am-pomo-seed42/best.pt --device cpu --out tsp-solution.json
neuroco solve examples/cvrp20-capacity50.json --ckpt models/cvrp20-am-pomo-seed42/best.pt --device cpu --out cvrp-solution.json
neuroco eval --problem op --algo pomo --size 50 --seed 0 --ckpt-path models/op50-am-pomo-seed0/best.pt --device cpu
neuroco eval --problem cvrptw --algo pomo --size 50 --seed 0 --ckpt-path models/cvrptw50-am-pomo-seed0/best.pt --device cpu
neuroco eval --problem fjsp --algo pomo --size 10 --seed 0 --ckpt-path models/fjsp10-am-pomo-seed0/best.pt --device cpu
```

The legacy Torch evaluation path needs the saved size, seed and algorithm.
Environment conventions: CVRPTW capacity 50, horizon 10, window width 2;
OP budget 3; FJSP three operations per job and five machines.
Neural `solve` supports TSP and CVRP. Other problems use `eval` or their package APIs.
"""
        )
    if bundle == "jax":
        return (
            common
            + """## Models and use

Two best checkpoints: TSP20 and CVRP20, AM/POMO, seed 42, 10 epochs of 100 updates.
Both keep the original NPZ file and shared-protocol configuration. Standalone eval
uses the original 512-instance test set and writes a fresh evaluation file.

```bash
neuroco eval --backend jax --problem tsp --ckpt-path models/tsp20-am-pomo-seed42/best.npz --device cpu
neuroco eval --backend jax --problem cvrp --ckpt-path models/cvrp20-am-pomo-seed42/best.npz --device cpu
neuroco solve examples/cvrp20-capacity50.json --backend jax --ckpt models/cvrp20-am-pomo-seed42/best.npz --device cpu --out solution.json
```
"""
        )
    if bundle == "cvrp50-aet":
        return (
            common
            + """## Models and use

Six final checkpoints: CVRP50, capacity **40**, maximum demand 9, AM/POMO,
seeds 1 through 6. Each completed 40 epochs, 800,000 training instances and
3,160 optimizer updates. These are final-epoch models, without validation-based
best-checkpoint selection. Architecture metadata was normalized for the generic
Torch loader; every model tensor remains equal to the source checkpoint.

```bash
neuroco solve examples/cvrp50-capacity40.json --ckpt models/cvrp50-q40-am-pomo-seed1/final.pt --device cpu --out solution.json
```

Use supplied instances with depot-first demands, unit-square coordinates and
capacity 40 to match training. The generic legacy `neuroco eval` command assumes
capacity 50 and does not faithfully reproduce this training distribution.
No energy or AET break-even claim is made for these quality-training checkpoints.
"""
        )
    return (
        common
        + """## Models and use

12 corrected hierarchical CVRP checkpoints: S1/Q30, S2/Q30, S3/Q30 and S3/Q250,
seeds 0, 1 and 2. Each completed 2,000 training updates at size 1,000. The policy
configuration is preserved, including partitioning, neighbor span, reanchoring
and capacity. The pack contains model weights and configuration, without training state.

```bash
# Small CPU smoke example; remove --size 20 to use the trained size 1000.
neuroco-scale eval --ckpt models/s1-q30-seed0/checkpoint.pt --device cpu --eval-instances 1 --size 20
```

The included fresh checks run at size 20 and do not repeat full-size performance
experiments. Training completion is verified separately from inference feasibility.
"""
    )


def prepare(repo: Path, payload: Path, version: str) -> tuple[str, list[dict]]:
    import torch

    from neuro_co.cli.runners import _env_kwargs

    audited = json.loads((repo / "checkpoints/manifest-2026-11-10.json").read_text())
    files = {entry["destination"]: entry for entry in audited["files"]}
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    license_text = (repo / "LICENSE").read_text()
    records = []
    matched_provenance = json.loads(
        (repo / "checkpoints/provenance/metal-20261105/provenance.json").read_text()
    )
    supported = {
        "core": "torch",
        "torch-metal": "torch",
        "jax-metal": "jax",
        "aet-cvrp50": "cvrp50-aet",
        "scale-corrected": "scale",
    }
    for group in audited["groups"]:
        family = group["family"]
        if family not in supported:
            continue
        bundle = supported[family]
        checkpoint = next(
            (
                p
                for p in group["checkpoints"]
                if Path(p).name in ("best.pt", "best.npz", "latest.pt", "checkpoint.pt")
            ),
            None,
        )
        if checkpoint is None:
            raise ValueError(f"No canonical selection: {group}")
        source = repo / checkpoint
        entry = files[checkpoint]
        if digest(source) != entry["sha256"]:
            raise ValueError(f"Imported source changed: {checkpoint}")
        raw = (
            torch.load(source, map_location="cpu", weights_only=True)
            if family != "jax-metal"
            else None
        )
        training_commit = None
        evaluation = None
        if family == "core":
            metrics = json.loads((source.parent / "metrics.json").read_text())
            args = metrics["args"]
            problem, size, seed = args["problem"], args["size"], args["seed"]
            architecture = raw["arch"]
            environment = _env_kwargs(problem)
            config = {
                "backend": "torch",
                "training": {k: v for k, v in args.items() if k not in ("device", "out_dir")},
            }
            config["training"].update(environment)
            training = {
                "epochs": args["epochs"],
                "steps_per_epoch": args["steps_per_epoch"],
                "completed_epochs": len(metrics["history"]),
                "selection": "best validation reward",
                "best_reward": metrics["best_reward"],
                "selected_epoch_zero_based": raw.get("epoch"),
            }
            model_id = f"{problem}{size}-am-pomo-seed{seed}"
            filename = "best.pt"
            history = metrics["history"]
        elif family in ("torch-metal", "jax-metal"):
            config = json.loads((source.parent / "config.json").read_text())
            metrics = json.loads((source.parent / "metrics.json").read_text())
            args = config["training"]
            problem, size, seed = args["problem"], args["size"], args["seed"]
            architecture = {
                k: args[k] for k in ("backbone", "hidden_dim", "num_layers", "num_heads")
            }
            environment = (
                {"capacity": args["capacity"], "max_demand": args["max_demand"]}
                if problem == "cvrp"
                else {}
            )
            training = {
                "epochs": args["epochs"],
                "steps_per_epoch": args["steps_per_epoch"],
                "completed_epochs": len(metrics["history"]),
                "selection": "lowest validation cost",
                "best_step": metrics["best_step"],
                "protocol": metrics["protocol"],
            }
            original_eval = json.loads((source.parent / "evaluation.json").read_text())
            evaluation = {
                k: original_eval[k]
                for k in ("problem", "step", "num_instances", "greedy_tour_length", "test_sha256")
            }
            evaluation["scope"] = (
                "Historical saved test result, not a rerun during archive preparation."
            )
            training_commit = matched_provenance["source_commit"]
            model_id = f"{problem}{size}-am-pomo-seed{seed}"
            filename = "best.npz" if family == "jax-metal" else "best.pt"
            history = metrics["history"]
        elif family == "aet-cvrp50":
            problem, size, seed = raw["problem"], raw["size"], raw["training"]["seed"]
            environment = {"capacity": raw["capacity"], "max_demand": raw["max_demand"]}
            architecture = {
                "backbone": "am",
                **{k: raw["architecture"][k] for k in ("hidden_dim", "num_layers", "num_heads")},
            }
            config = {
                "backend": "torch",
                "training": {
                    "problem": problem,
                    "size": size,
                    "seed": seed,
                    **architecture,
                    **environment,
                },
                "evaluation": "Use solve on a supplied capacity-40 instance. Legacy CLI eval defaults to capacity 50.",
            }
            training = {
                k: raw[k] for k in ("completed_epochs", "items_processed", "optimizer_steps")
            }
            training.update(
                configuration=raw["training"], selection="final epoch; no best-checkpoint selection"
            )
            training_commit = raw["git_sha"]
            model_id = f"cvrp50-q40-am-pomo-seed{seed}"
            filename = "final.pt"
            history = None
        else:
            cfg = raw["config"]
            status = json.loads((source.parent / "status.json").read_text())
            if not status["complete"] or status["completed_step"] != status["total_steps"]:
                raise ValueError(f"Incomplete scale training: {checkpoint}")
            problem, size, seed = cfg["problem"], cfg["size"], status["job"]["seed"]
            architecture = None
            environment = {"capacity": cfg["capacity"]}
            config = cfg
            training = {
                "completed_step": status["completed_step"],
                "total_steps": status["total_steps"],
                "job": status["job"],
                "source_component_sha256": raw.get("source_sha256", {}),
                "selection": "final training checkpoint",
            }
            model_id = status["job"]["id"].lower()
            filename = "checkpoint.pt"
            history = None
        model = payload / bundle / "models" / model_id
        model.mkdir(parents=True, exist_ok=False)
        record = {
            "schema": "mlco-released-model/v1",
            "id": model_id,
            "kind": "scale" if bundle == "scale" else "jax" if bundle == "jax" else "torch",
            "problem": problem,
            "size": size,
            "seed": seed,
            "environment": environment,
            "architecture": architecture,
            "checkpoint": filename,
            "selection": training["selection"],
            "training_commit": training_commit,
            "compatible_mlco_version": "0.2.0",
            "compatible_code_commit": commit,
            "license": "MIT",
            "source": {
                "file": entry["source"].split("/outputs/", 1)[-1]
                if entry["source"].startswith(".worktrees/")
                else entry["source"],
                "sha256": entry["sha256"],
            },
            "inference_only": family != "jax-metal",
        }
        if family in ("torch-metal", "jax-metal"):
            record["selected_step"] = metrics["best_step"]
        if bundle == "scale":
            record["smoke_size"] = 20
            record["expected_tensor_sha256"] = export_torch(
                model / filename, raw["state_dict"], cfg, scale=True
            )
        elif bundle == "jax":
            shutil.copyfile(source, model / filename)
            if digest(model / filename) != entry["sha256"]:
                raise RuntimeError("JAX checkpoint bytes changed")
        else:
            before = tensor_digest(raw["model"])
            record["expected_tensor_sha256"] = export_torch(
                model / filename,
                raw["model"],
                architecture,
                progress={key: raw[key] for key in ("step", "epoch") if key in raw},
            )
            if record["expected_tensor_sha256"] != before:
                raise RuntimeError("Export changed source model tensors")
        write_json(model / "config.json", config)
        write_json(model / "training.json", training)
        write_json(model / "release.json", record)
        if history is not None:
            write_json(model / "history.json", history)
        if evaluation is not None:
            write_json(model / "historical-evaluation.json", evaluation)
        records.append({"bundle": bundle, **record})
    expected_counts = {"torch": 14, "jax": 2, "cvrp50-aet": 6, "scale": 12}
    if dict(Counter(record["bundle"] for record in records)) != expected_counts:
        raise ValueError("Incomplete model selection; expected 14 Torch, 2 JAX, 6 AET and 12 scale")
    for bundle in sorted(set(supported.values())):
        root = payload / bundle
        (root / "LICENSE").write_text(license_text)
        (root / "README.md").write_text(bundle_readme(bundle, version, commit))
        if bundle in ("torch", "jax"):
            example(root / "examples/tsp20.json", "tsp", 20)
            example(root / "examples/cvrp20-capacity50.json", "cvrp", 20, 50.0)
        elif bundle == "cvrp50-aet":
            example(root / "examples/cvrp50-capacity40.json", "cvrp", 50, 40.0)
    return commit, records


def finalize(payload: Path, version: str, commit: str) -> None:
    for bundle in sorted(payload.iterdir()):
        entries = [
            {
                "path": str(path.relative_to(bundle)),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for path in sorted(bundle.rglob("*"))
            if path.is_file()
        ]
        models = [json.loads(p.read_text()) for p in sorted(bundle.glob("models/*/release.json"))]
        write_json(
            bundle / "manifest.json",
            {
                "schema": "mlco-checkpoint-bundle/v1",
                "version": version,
                "tag": f"checkpoints-v{version}",
                "bundle": bundle.name,
                "repository": REPOSITORY,
                "compatible_code_commit": commit,
                "compatible_mlco_version": "0.2.0",
                "license": "MIT",
                "model_count": len(models),
                "models": models,
                "files": entries,
            },
        )
        paths = sorted([*(bundle / item["path"] for item in entries), bundle / "manifest.json"])
        (bundle / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.relative_to(bundle)}\n" for p in paths)
        )
        # Public JSON/text files must not contain local host or filesystem provenance.
        for path in paths:
            if path.suffix in (".json", ".md"):
                value = path.read_text()
                if any(
                    token in value
                    for token in (
                        "/Users/",
                        "/home/",
                        "/nfs/",
                        "192.168.",
                        "MBP-de-",
                        '.local"',
                        "\u2014",
                    )
                ):
                    raise ValueError(
                        f"Unexpected private provenance or typography in {path.relative_to(payload)}"
                    )


def release_notes(version: str, commit: str) -> str:
    return f"""# MLCO checkpoints v{version}

34 trained models for MLCO 0.2.0, compatible with source commit `{commit}`.
The checkpoint tag is `checkpoints-v{version}`; this release does not change package versions.

| Asset suffix | Models | Contents |
| --- | ---: | --- |
| `torch.tar.gz` | 14 | TSP20, CVRP20, CVRPTW50, OP50, PDP50 and FJSP10 |
| `jax.tar.gz` | 2 | TSP20 and CVRP20, original JAX checkpoints |
| `cvrp50-aet.tar.gz` | 6 | CVRP50 AM/POMO final models, capacity 40, seeds 1 through 6 |
| `scale.tar.gz` | 12 | Corrected hierarchical CVRP S1/Q30, S2/Q30, S3/Q30 and S3/Q250 |

Each archive contains MIT LICENSE, usage examples, configuration, training evidence,
source checkpoint hashes, CPU smoke validation, a machine-readable manifest and SHA256SUMS.
Archive extraction creates one versioned top-level directory. Verify downloaded assets
with `shasum -a 256 -c SHA256SUMS`, then verify the internal SHA256SUMS after extraction.

Torch and scale inference exports preserve every model tensor and omit optimizer state.
JAX NPZ files are unchanged because its current loader also requires optimizer arrays.
These artifacts do not promise exact optimizer-state resume. Research-only formats and
older scale snapshots with unproven training budgets are outside this release.

All models passed fresh CPU loading and inference checks before packaging. TSP/CVRP
solutions also passed independent route validation. These are basic compatibility checks;
they do not provide a convergence or solution-quality guarantee. Matched TSP20/CVRP20
runs use one training seed and 1,000 updates. Scale smoke checks use size 20, while
training completion records cover 2,000 updates at size 1,000.

CVRP50 AET models use capacity 40. Use their provided example or a matching supplied
instance with `neuroco solve`; legacy `neuroco eval` assumes capacity 50.

Install from [{commit}]({REPOSITORY}/tree/{commit}), using Python 3.11 or 3.12:

```bash
git clone {REPOSITORY}.git
cd mlco
git checkout {commit}
uv sync --all-packages --extra jax
```

The release assets contain model checkpoints only; historical wheels in local `dist/`
are not included. No additional training was required to prepare these packs.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--version", default="0.2.0")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", args.version):
        parser.error("--version must be X.Y.Z")
    repo = args.repo_root.resolve()
    installed_version = tomllib.loads((repo / "packages/neuro-co-core/pyproject.toml").read_text())[
        "project"
    ]["version"]
    if installed_version != "0.2.0":
        parser.error(
            "Review loader compatibility before using this recipe with a new package version"
        )
    output = (args.out_dir or repo / "dist" / f"checkpoints-v{args.version}").resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output must be absent or empty; published versions must remain immutable")
    script_root = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mlco-checkpoint-release-") as temporary:
        payload = Path(temporary) / "payload"
        payload.mkdir()
        commit, models = prepare(repo, payload, args.version)
        subprocess.run(
            [
                sys.executable,
                str(script_root / "verify_checkpoint_release.py"),
                "--payload-root",
                str(payload),
                "--write",
            ],
            check=True,
        )
        finalize(payload, args.version, commit)
        subprocess.run(
            [
                sys.executable,
                str(script_root / "package_checkpoints.py"),
                "--payload-root",
                str(payload),
                "--out-dir",
                str(output),
                "--version",
                args.version,
            ],
            check=True,
        )
        notes = release_notes(args.version, commit)
        (output / "release-notes.md").write_text(notes)
        names = [
            f"mlco-checkpoints-v{args.version}-{name}.tar.gz"
            for name in ("torch", "jax", "cvrp50-aet", "scale")
        ]
        assets = " \\\n  ".join([*names, "release-assets.json", "SHA256SUMS"])
        publish = f"""# Prepared GitHub Release

Tag: `checkpoints-v{args.version}`. Compatible source: `{commit}`.
This directory contains the prepared assets; no remote release has been created.
At preparation time GitHub did not contain the compatible code commit. From its
local source checkout, review and push the two existing code commits first:

```bash
git log --oneline origin/main..{commit}
git push origin {commit}:refs/heads/main
```

Then run from this asset directory to create a draft for review:

```bash
gh release create checkpoints-v{args.version} \\\n  --repo sohaibafifi/mlco \\\n  --target {commit} \\\n  --title "MLCO checkpoints v{args.version}" \\\n  --notes-file release-notes.md --draft --latest=false \\\n  {assets}
```

After reviewing the uploaded draft, publish it from GitHub. Its tag pins the
compatible loader commit rather than whichever commit main contains at upload time.
Before upload, run `shasum -a 256 -c SHA256SUMS`. Keep these versioned assets unchanged.
"""
        (output / "PUBLISH.md").write_text(publish)
        print(
            json.dumps(
                {
                    "version": args.version,
                    "tag": f"checkpoints-v{args.version}",
                    "model_count": len(models),
                    "compatible_code_commit": commit,
                    "output": str(output),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
