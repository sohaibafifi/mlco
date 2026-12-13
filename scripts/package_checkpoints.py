#!/usr/bin/env python3
"""Build reproducible, verified GitHub Release assets from prepared bundles.

Each immediate subdirectory of --payload-root is one bundle. Every bundle must
contain LICENSE, README.md, manifest.json and SHA256SUMS. The manifest's ``files``
list contains objects with ``path``, ``sha256`` and ``bytes`` for every payload
file except manifest.json and SHA256SUMS. SHA256SUMS covers every file except
itself, including manifest.json, using ``<sha256>  <relative POSIX path>`` lines.

The builder copies no external files, converts no weights, and publishes nothing.
Use a separate output directory for each version. Existing identical assets are
accepted; replacing different assets requires --overwrite.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import stat
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

MAX_ASSET_BYTES = 2 * 1024**3
_REQUIRED = {"LICENSE", "README.md", "manifest.json", "SHA256SUMS"}
_BUNDLE_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")
_VERSION = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?\Z"
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative_path(value: Any) -> str:
    """Accept one normalized, nonempty relative POSIX path."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid relative path: {value!r}")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"Control character in path: {value!r}")
    path = PurePosixPath(value)
    if (
        value == "."
        or path.is_absolute()
        or str(path) != value
        or any(part in {".", ".."} for part in path.parts)
    ):
        raise ValueError(f"Unsafe or non-normalized relative path: {value!r}")
    return value


def inventory(bundle: Path) -> dict[str, dict[str, Any]]:
    """Inventory regular files, rejecting links and special filesystem entries."""
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError(f"Bundle must be a real directory: {bundle}")
    files: dict[str, dict[str, Any]] = {}

    def visit(directory: Path) -> None:
        for path in sorted(directory.iterdir(), key=lambda item: item.name):
            relative = safe_relative_path(path.relative_to(bundle).as_posix())
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlinks are not permitted: {path}")
            if stat.S_ISDIR(mode):
                visit(path)
            elif stat.S_ISREG(mode):
                files[relative] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
            else:
                raise ValueError(f"Special files are not permitted: {path}")

    visit(bundle)
    if missing := _REQUIRED - files.keys():
        raise ValueError(f"{bundle.name}: missing required files: {sorted(missing)}")
    return files


def validate_bundle(bundle: Path) -> dict[str, dict[str, Any]]:
    files = inventory(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError(f"{bundle.name}: manifest.json must contain a files list")
    declared: dict[str, dict[str, Any]] = {}
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ValueError(f"{bundle.name}: invalid manifest file record")
        name = safe_relative_path(entry.get("path"))
        digest = entry.get("sha256")
        size = entry.get("bytes")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"{bundle.name}: invalid SHA256 for {name}")
        if type(size) is not int or size < 0:
            raise ValueError(f"{bundle.name}: invalid byte size for {name}")
        if name in declared:
            raise ValueError(f"{bundle.name}: duplicate manifest path: {name}")
        declared[name] = {"bytes": size, "sha256": digest}
    expected = {
        name: info for name, info in files.items() if name not in {"manifest.json", "SHA256SUMS"}
    }
    if declared != expected:
        raise ValueError(f"{bundle.name}: manifest does not match payload files, sizes or hashes")
    checksums: dict[str, str] = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if len(line) < 67 or line[64:66] != "  " or not _SHA256.fullmatch(line[:64]):
            raise ValueError(f"{bundle.name}: invalid SHA256SUMS line")
        name = safe_relative_path(line[66:])
        if name in checksums:
            raise ValueError(f"{bundle.name}: duplicate checksum path: {name}")
        checksums[name] = line[:64]
    if checksums != {name: info["sha256"] for name, info in files.items() if name != "SHA256SUMS"}:
        raise ValueError(f"{bundle.name}: SHA256SUMS does not cover the exact payload")
    return files


def tar_info(name: str, *, size: int = 0, directory: bool = False) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
    info.mode = 0o755 if directory else 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.pax_headers = {}
    return info


def write_archive(bundle: Path, archive: Path, stem: str, files: dict[str, dict[str, Any]]) -> None:
    directories = {""}
    for name in files:
        directories.update(
            str(parent) for parent in PurePosixPath(name).parents if str(parent) != "."
        )
    entries = [(f"{stem}/{name}" if name else stem, True, name) for name in directories]
    entries.extend((f"{stem}/{name}", False, name) for name in files)
    with (
        archive.open("wb") as output,
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=6, mtime=0, fileobj=output
        ) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for archive_name, directory, relative in sorted(entries):
            if directory:
                tar.addfile(tar_info(archive_name, directory=True))
            else:
                with (bundle / relative).open("rb") as stream:
                    tar.addfile(tar_info(archive_name, size=files[relative]["bytes"]), stream)
    if archive.stat().st_size >= MAX_ASSET_BYTES:
        raise ValueError(f"Asset must be strictly smaller than 2 GiB: {archive.name}")


def verify_archive(archive: Path, stem: str, files: dict[str, dict[str, Any]]) -> None:
    """Stream-check exact content and archive metadata without extracting."""
    seen = set()
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            name = safe_relative_path(member.name)
            if name != stem and not name.startswith(f"{stem}/"):
                raise ValueError(f"Unexpected archive root: {name}")
            if (
                member.uid != 0
                or member.gid != 0
                or member.uname
                or member.gname
                or member.mtime != 0
            ):
                raise ValueError(f"Noncanonical archive metadata: {name}")
            if member.isdir():
                if member.mode != 0o755:
                    raise ValueError(f"Noncanonical directory mode: {name}")
                continue
            if not member.isfile() or member.mode != 0o644:
                raise ValueError(f"Unsafe archive entry: {name}")
            relative = safe_relative_path(name[len(stem) + 1 :])
            if relative not in files or relative in seen or member.size != files[relative]["bytes"]:
                raise ValueError(f"Unexpected, duplicate or resized archive file: {name}")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f"Cannot read archive file: {name}")
            digest = hashlib.sha256()
            with stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != files[relative]["sha256"]:
                raise ValueError(f"Archive content differs from payload: {name}")
            seen.add(relative)
    if seen != files.keys():
        raise ValueError(f"Archive omits payload files: {sorted(files.keys() - seen)}")


def build_release(
    payload_root: Path, out_dir: Path, version: str, *, overwrite: bool = False
) -> dict[str, Any]:
    if not _VERSION.fullmatch(version):
        raise ValueError("Version must be a semantic version without the leading v, such as 0.2.0")
    if payload_root.is_symlink() or not payload_root.is_dir():
        raise ValueError("Payload root must be a real directory")
    payload_root = payload_root.resolve()
    out_dir = out_dir.resolve()
    if out_dir == payload_root or payload_root in out_dir.parents:
        raise ValueError("Output directory must be outside the payload root")
    bundles = sorted(payload_root.iterdir(), key=lambda path: path.name)
    if not bundles:
        raise ValueError("Payload root contains no bundles")
    validated = []
    for bundle in bundles:
        if not _BUNDLE_NAME.fullmatch(bundle.name):
            raise ValueError(f"Invalid bundle name: {bundle.name}")
        validated.append((bundle, validate_bundle(bundle)))
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = []
    with tempfile.TemporaryDirectory(prefix=".checkpoint-build-", dir=out_dir) as temporary:
        temporary_root = Path(temporary)
        for bundle, files in validated:
            stem = f"mlco-checkpoints-v{version}-{bundle.name}"
            name = f"{stem}.tar.gz"
            archive = temporary_root / name
            write_archive(bundle, archive, stem, files)
            verify_archive(archive, stem, files)
            assets.append(
                {
                    "name": name,
                    "bundle": bundle.name,
                    "sha256": sha256(archive),
                    "bytes": archive.stat().st_size,
                    "files": len(files),
                    "uncompressed_bytes": sum(info["bytes"] for info in files.values()),
                }
            )
        release = {
            "schema": "mlco-checkpoint-release/v1",
            "version": version,
            "tag": f"checkpoints-v{version}",
            "assets": assets,
        }
        release_path = temporary_root / "release-assets.json"
        release_path.write_text(
            json.dumps(release, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        checksum_names = sorted([item["name"] for item in assets] + ["release-assets.json"])
        (temporary_root / "SHA256SUMS").write_text(
            "".join(f"{sha256(temporary_root / name)}  {name}\n" for name in checksum_names),
            encoding="utf-8",
        )
        candidates = sorted(temporary_root.iterdir(), key=lambda path: path.name)
        # Check every conflict before replacing or installing the first asset.
        for candidate in candidates:
            target = out_dir / candidate.name
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError(f"Output asset is not a regular file: {target}")
            if target.exists() and sha256(target) != sha256(candidate) and not overwrite:
                raise FileExistsError(
                    f"Refusing to replace different release asset: {target}; choose a new output directory or use --overwrite"
                )
        for candidate in candidates:
            target = out_dir / candidate.name
            if not target.exists() or sha256(target) != sha256(candidate):
                os.replace(candidate, target)
    return release


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--payload-root",
        required=True,
        type=Path,
        help="Directory containing one prepared subdirectory per bundle",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Release asset directory, outside --payload-root",
    )
    parser.add_argument(
        "--version", required=True, help="Checkpoint release semantic version without leading v"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Explicitly replace conflicting release assets"
    )
    args = parser.parse_args()
    try:
        release = build_release(
            args.payload_root, args.out_dir, args.version, overwrite=args.overwrite
        )
    except (ValueError, OSError, tarfile.TarError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(release, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
