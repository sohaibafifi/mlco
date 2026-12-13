"""List pretrained models, inspect their training settings and install verified packs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import asdict, dataclass
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

_RELEASES = "https://github.com/sohaibafifi/mlco/releases/download"


@dataclass(frozen=True)
class ModelInfo:
    name: str
    aliases: tuple[str, ...]
    problem: str
    backend: str
    size: int
    seed: int
    environment: dict[str, Any]
    architecture: dict[str, Any] | None
    training: dict[str, Any]
    selection: str
    filename: str
    sha256: str
    bundle: str
    tag: str
    license: str
    compatible_mlco_version: str
    archive: str
    archive_sha256: str
    archive_bytes: int
    uncompressed_bytes: int
    checksums_sha256: str

    @property
    def capacity(self) -> float | None:
        return self.environment.get("capacity")

    @property
    def solve_supported(self) -> bool:
        return self.backend in {"torch", "jax"} and self.problem in {"tsp", "cvrp"}

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "capacity": self.capacity,
            "solve_supported": self.solve_supported,
        }


@dataclass(frozen=True)
class ResolvedModel(ModelInfo):
    checkpoint: Path

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "checkpoint": str(self.checkpoint)}


def list_models() -> tuple[ModelInfo, ...]:
    """Read the offline catalogue shipped with the CLI, without importing ML backends."""
    index = json.loads(files("neuro_co.cli").joinpath("model_catalog.json").read_text("utf-8"))
    models = []
    for bundle, asset in index["assets"].items():
        for record in asset.pop("models"):
            record["aliases"] = tuple(record["aliases"])
            models.append(ModelInfo(tag=index["tag"], bundle=bundle, **asset, **record))
    return tuple(sorted(models, key=lambda model: model.name))


def model_info(name: str) -> ModelInfo:
    """Resolve a stable, backend-qualified name or a documented alias offline."""
    for model in list_models():
        if name == model.name or name in model.aliases:
            return model
    raise ValueError(f"Unknown model {name!r}. Run 'neuroco models list' to see available names.")


def _cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "neuroco" / "models"


def _fetch(model: ModelInfo, source: Path | None, archive: Path) -> None:
    """Stage an exact, pinned archive before any decompression."""
    local = Path("dist") / model.tag
    if source is None and (local / model.archive).is_file():
        source = local
    url = f"{_RELEASES}/{model.tag}/{model.archive}"
    digest = hashlib.sha256()
    size = 0
    try:
        if source is None:
            incoming = urllib.request.urlopen(url, timeout=60)
        else:
            incoming = (source / model.archive).open("rb")
        with incoming, archive.open("xb") as output:
            while chunk := incoming.read(1024 * 1024):
                size += len(chunk)
                if size > model.archive_bytes:
                    raise ValueError(f"Archive exceeds expected size: {model.archive}")
                digest.update(chunk)
                output.write(chunk)
    except (OSError, HTTPException) as error:
        if source is not None:
            raise
        raise OSError(
            f"Cannot download {url}: {error}. Use --source DIR with local release archives."
        ) from error
    if size != model.archive_bytes or digest.hexdigest() != model.archive_sha256:
        raise ValueError(f"Archive size or SHA256 mismatch: {model.archive}")


def _relative(value: str) -> Path:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or "\\" in value
        or ":" in value
    ):
        raise ValueError(f"Unsafe archive path: {value!r}")
    return Path(*path.parts)


def _unpack(archive: Path, target: Path, model: ModelInfo) -> None:
    """Copy regular files only, never trusting tar ownership, mode, or links."""
    remaining = model.uncompressed_bytes
    with tarfile.open(archive, mode="r|gz") as package:
        for member in package:
            path = _relative(member.name)
            if path.parts[0] != target.name:
                raise ValueError(f"Unexpected archive root: {member.name}")
            if member.isdir():
                continue
            if not member.isfile() or len(path.parts) < 2 or not 0 <= member.size <= remaining:
                raise ValueError(f"Invalid archive entry: {member.name}")
            remaining -= member.size
            destination = target.parent / path
            destination.parent.mkdir(exist_ok=True, parents=True)
            data = package.extractfile(member)
            if data is None:
                raise ValueError(f"Missing file data: {member.name}")
            with data, destination.open("xb") as output:
                shutil.copyfileobj(data, output)
    if remaining:
        raise ValueError(f"Incomplete archive: {model.archive}")


def _verify(root: Path, model: ModelInfo) -> None:
    """Check all pack files, including loader metadata, against a pinned digest list."""
    checksums = root / "SHA256SUMS"
    if (
        root.is_symlink()
        or checksums.is_symlink()
        or not checksums.is_file()
        or checksums.stat().st_size > 2**20
    ):
        raise ValueError(f"Invalid model cache at {root}. Choose a new --cache-dir.")
    raw = checksums.read_bytes()
    if hashlib.sha256(raw).hexdigest() != model.checksums_sha256:
        raise ValueError(f"SHA256 mismatch for {checksums}. Choose a new --cache-dir.")
    verified = False
    for line in raw.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = root
        for part in _relative(name).parts:
            path /= part
            if path.is_symlink():
                raise ValueError(f"Symlink in model cache: {path}")
        if not path.is_file():
            raise ValueError(f"Missing cached file {path}. Choose a new --cache-dir.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA256 mismatch for {path}. Choose a new --cache-dir.")
        if name == model.filename and digest == model.sha256:
            verified = True
    if not verified:
        raise ValueError(f"Checkpoint absent or inconsistent with catalogue: {model.name}")


def download_model(
    name: str, *, cache_dir: Path | None = None, source: Path | None = None
) -> ResolvedModel:
    """Install a full release pack atomically, or verify its cached contents."""
    model = model_info(name)
    cache = (cache_dir or _cache_root()).expanduser().resolve()
    root = cache / model.archive.removesuffix(".tar.gz")
    if not (root.is_symlink() or root.exists()):
        cache.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix=".install-", dir=cache) as temporary:
            archive = Path(temporary) / model.archive
            staged = Path(temporary) / root.name
            _fetch(model, source, archive)
            try:
                _unpack(archive, staged, model)
            except (tarfile.TarError, EOFError) as error:
                raise ValueError(f"Invalid archive {model.archive}: {error}") from error
            _verify(staged, model)
            try:
                staged.rename(root)
            except OSError:
                # A concurrent installer may have finished the same pack first.
                if not root.is_dir():
                    raise
    _verify(root, model)
    return ResolvedModel(**asdict(model), checkpoint=root / _relative(model.filename))


def resolve_model(
    name: str, *, cache_dir: Path | None = None, source: Path | None = None
) -> ResolvedModel:
    """Resolve a checkpoint for neural solve. Fail before download on unsupported families."""
    model = model_info(name)
    if not model.solve_supported:
        raise ValueError(
            f"{model.name} does not support neural solve. Use 'neuroco models list --solve-only'."
        )
    return download_model(name, cache_dir=cache_dir, source=source)


def main_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neuroco models", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List models offline.")
    listing.add_argument("--problem")
    listing.add_argument("--backend", choices=["torch", "jax", "scale"])
    listing.add_argument("--solve-only", action="store_true", help="Only models accepted by solve.")
    info = commands.add_parser("info", help="Inspect training metadata and SHA256 hashes offline.")
    download = commands.add_parser("download", help="Install or verify a release pack.")
    for command in [info, download]:
        command.add_argument("name", help="Model name or alias.")
    for command in [listing, info, download]:
        command.add_argument("--json", action="store_true", help="Print JSON.")
    download.add_argument(
        "--source", type=Path, help="Local directory containing release archives."
    )
    download.add_argument("--cache-dir", type=Path, help="Override the model cache root.")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            all_models = list_models()
            matches = [
                m
                for m in all_models
                if (not args.problem or args.problem == m.problem)
                and (not args.backend or args.backend == m.backend)
                and (not args.solve_only or m.solve_supported)
            ]
            if args.json:
                print(
                    json.dumps({"tag": all_models[0].tag, "models": [m.to_dict() for m in matches]})
                )
            else:
                print("NAME\tPROBLEM\tSIZE\tCAPACITY\tSEED\tSOLVE\tALIASES")
                for m in matches:
                    print(
                        m.name,
                        m.problem,
                        m.size,
                        m.capacity or "-",
                        m.seed,
                        "yes" if m.solve_supported else "no",
                        ", ".join(m.aliases),
                        sep="\t",
                    )
        elif args.command == "info":
            model = model_info(args.name)
            if args.json:
                print(json.dumps(model.to_dict(), indent=2))
            else:
                for key, value in model.to_dict().items():
                    print(
                        f"{key}: {json.dumps(value) if isinstance(value, dict | tuple) else value}"
                    )
        else:
            resolved = download_model(args.name, cache_dir=args.cache_dir, source=args.source)
            print(json.dumps(resolved.to_dict(), indent=2) if args.json else resolved.checkpoint)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
