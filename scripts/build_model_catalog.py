"""Generate the CLI's offline index from trusted, local checkpoint release assets.

Run after reviewing release-assets.json and its checksums. No weights are loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

DEFAULT_INDEX = (
    Path(__file__).resolve().parents[1]
    / "packages/neuro-co-cli/src/neuro_co/cli/model_catalog.json"
)


def _read(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    if not member.isfile() or member.size > 2**20:
        raise ValueError(f"Expected a small metadata file: {name}")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"Missing file: {name}")
    with stream:
        return stream.read()


def _aliases(bundle: str, record: dict[str, Any]) -> list[str]:
    if bundle == "cvrp50-aet":
        seed = record["seed"]
        return [f"cvrp50-aet-seed{seed}", record["id"]] + (["cvrp50-aet"] if seed == 1 else [])
    if bundle in {"torch", "jax"} and record["problem"] in {"tsp", "cvrp"}:
        short = f"{record['problem']}{record['size']}"
        return [f"{short}-{bundle}"] + ([short] if bundle == "torch" else [])
    return [record["id"]]


def build_catalog(directory: Path) -> dict[str, Any]:
    release = json.loads((directory / "release-assets.json").read_text(encoding="utf-8"))
    if release["schema"] != "mlco-checkpoint-release/v1":
        raise ValueError("Unsupported release schema")
    tag = release["tag"]
    assets = {}
    names: set[str] = set()
    for asset in release["assets"]:
        bundle = asset["bundle"]
        stem = f"mlco-{tag}-{bundle}"
        if asset["name"] != f"{stem}.tar.gz" or Path(stem).name != stem or bundle in assets:
            raise ValueError(f"Invalid or duplicate archive: {stem}")
        path = directory / asset["name"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != asset["bytes"] or digest != asset["sha256"]:
            raise ValueError(f"Archive size or SHA256 mismatch: {path}")
        with tarfile.open(path, "r:gz") as archive:
            checksums = _read(archive, f"{stem}/SHA256SUMS")
            manifest = json.loads(_read(archive, f"{stem}/manifest.json"))
            if (
                manifest["schema"] != "mlco-checkpoint-bundle/v1"
                or manifest["tag"] != tag
                or manifest["bundle"] != bundle
                or len(manifest["models"]) != manifest["model_count"]
            ):
                raise ValueError(f"Inconsistent bundle manifest: {path}")
            files = {item["path"]: item["sha256"] for item in manifest["files"]}
            models = []
            for record in manifest["models"]:
                folder = f"models/{record['id']}"
                training = json.loads(_read(archive, f"{stem}/{folder}/training.json"))
                name = f"{record['kind']}-{record['id']}"
                aliases = _aliases(bundle, record)
                for key in [name, *aliases]:
                    if key in names:
                        raise ValueError(f"Ambiguous model name: {key}")
                    names.add(key)
                models.append(
                    {
                        "name": name,
                        "aliases": aliases,
                        "backend": record["kind"],
                        "problem": record["problem"],
                        "size": record["size"],
                        "seed": record["seed"],
                        "environment": record["environment"],
                        "architecture": record["architecture"],
                        "selection": record["selection"],
                        "training": {
                            k: training[k]
                            for k in (
                                "completed_epochs",
                                "steps_per_epoch",
                                "completed_step",
                                "optimizer_steps",
                                "items_processed",
                                "best_step",
                            )
                            if k in training
                        },
                        "filename": f"{folder}/{record['checkpoint']}",
                        "sha256": files[f"{folder}/{record['checkpoint']}"],
                    }
                )
            assets[bundle] = {
                "archive": asset["name"],
                "archive_sha256": digest,
                "archive_bytes": asset["bytes"],
                "uncompressed_bytes": asset["uncompressed_bytes"],
                "checksums_sha256": hashlib.sha256(checksums).hexdigest(),
                "compatible_mlco_version": manifest["compatible_mlco_version"],
                "license": manifest["license"],
                "models": models,
            }
    return {"schema": "neuro-co-models/v1", "tag": tag, "assets": assets}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory holding release-assets.json and archives."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    index = build_catalog(args.directory)
    args.out.write_text(
        json.dumps(index, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
