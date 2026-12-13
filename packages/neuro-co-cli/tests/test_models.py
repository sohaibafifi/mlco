"""Offline model discovery and verified installation, without real weights or network."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from neuro_co.cli import models


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def test_index_is_offline_complete_and_unambiguous(monkeypatch, capsys):
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    assert models.main_cli(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tag"] == "checkpoints-v0.2.0"
    records = payload["models"]
    assert Counter(row["bundle"] for row in records) == {
        "torch": 14,
        "jax": 2,
        "cvrp50-aet": 6,
        "scale": 12,
    }
    names = [name for row in records for name in [row["name"], *row["aliases"]]]
    assert len(set(names)) == len(names)
    assert sum(row["solve_supported"] for row in records) == 10
    assert len({row["sha256"] for row in records}) == 34
    assert models.main_cli(["list", "--problem", "cvrp", "--solve-only", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["models"]) == 8
    assert models.main_cli(["list", "--backend", "jax"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3
    assert models.main_cli(["info", "cvrp50-aet", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["seed"] == 1
    assert info["name"] == "torch-cvrp50-q40-am-pomo-seed1"
    assert info["capacity"] == 40
    assert info["training"]["optimizer_steps"] == 3160
    assert models.model_info("cvrp20").capacity == 50
    assert models.model_info("cvrp50-aet-seed6").seed == 6
    assert models.model_info("tsp20-jax").backend == "jax"
    assert models.model_info("tsp20").backend == "torch"


@pytest.mark.parametrize("name", ["missing", "s1-q30-seed0", "op50-am-pomo-seed0"])
def test_solve_rejection_before_cache_or_download(name, tmp_path):
    with pytest.raises(ValueError, match=r"Unknown model|does not support"):
        models.resolve_model(name, cache_dir=tmp_path / "cache", source=tmp_path)
    assert not list(tmp_path.iterdir())


def _bundle(tmp_path, monkeypatch, *, extra=None):
    """Pin a tiny synthetic archive with the same layout as a released pack."""
    info = models.model_info("tsp20")
    stem = info.archive.removesuffix(".tar.gz")
    directory = tmp_path / "source"
    directory.mkdir()
    contents = {
        info.filename: b"mock checkpoint",
        str(Path(info.filename).with_name("config.json").as_posix()): b'{"backend":"torch"}',
        "LICENSE": b"MIT",
    }
    contents["SHA256SUMS"] = "".join(
        f"{_sha(data)}  {name}\n" for name, data in contents.items()
    ).encode()
    archive = directory / info.archive
    with tarfile.open(archive, "w:gz") as package:
        for name, data in contents.items():
            item = tarfile.TarInfo(f"{stem}/{name}")
            item.size = len(data)
            package.addfile(item, io.BytesIO(data))
        if extra is not None:
            item = tarfile.TarInfo(f"{stem}/{extra}")
            if extra == "link":
                item.type = tarfile.SYMTYPE
                item.linkname = "/outside"
            package.addfile(item, io.BytesIO())
    model = replace(
        info,
        sha256=_sha(contents[info.filename]),
        checksums_sha256=_sha(contents["SHA256SUMS"]),
        archive_sha256=_sha(archive.read_bytes()),
        archive_bytes=archive.stat().st_size,
        uncompressed_bytes=sum(len(data) for data in contents.values()),
    )
    monkeypatch.setattr(models, "list_models", lambda: (model,))
    return archive


def test_local_install_and_offline_cache_reuse(tmp_path, monkeypatch, capsys):
    archive = _bundle(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    args = ["download", "tsp20", "--cache-dir", str(cache)]
    assert models.main_cli([*args, "--source", str(archive.parent), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    checkpoint = Path(record["checkpoint"])
    assert checkpoint.is_relative_to(cache)
    assert _sha(checkpoint.read_bytes()) == record["sha256"]
    assert checkpoint.with_name("config.json").exists()
    assert (checkpoint.parents[2] / "LICENSE").exists()
    assert len(list(cache.iterdir())) == 1
    archive.unlink()
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    assert models.main_cli(args) == 0
    assert capsys.readouterr().out.strip() == str(checkpoint)
    assert models.resolve_model(record["name"], cache_dir=cache).checkpoint == checkpoint


def test_default_local_archive_and_xdg_cache(tmp_path, monkeypatch):
    archive = _bundle(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    local = Path("dist") / "checkpoints-v0.2.0"
    local.mkdir(parents=True)
    archive.rename(local / archive.name)
    result = models.resolve_model("tsp20")
    assert result.checkpoint.is_relative_to(tmp_path / "xdg" / "neuroco" / "models")


def test_pinned_release_url_and_streamed_data(tmp_path, monkeypatch):
    archive = _bundle(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)

    def serve(url, timeout):
        expected = "https://github.com/sohaibafifi/mlco/releases/download/checkpoints-v0.2.0/"
        assert url == expected + archive.name
        assert timeout > 0
        return io.BytesIO(archive.read_bytes())

    monkeypatch.setattr(models.urllib.request, "urlopen", serve)
    resolved = models.resolve_model("tsp20", cache_dir=tmp_path / "cache")
    assert resolved.checkpoint.read_bytes() == b"mock checkpoint"


@pytest.mark.parametrize("extra", ["../outside", "link", "C:/bad", r"..\outside"])
def test_reject_unsafe_tar_even_with_expected_hash(extra, tmp_path, monkeypatch):
    archive = _bundle(tmp_path, monkeypatch, extra=extra)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=r"Unsafe archive path|Invalid archive entry"):
        models.download_model("tsp20", cache_dir=cache, source=archive.parent)
    assert not list(cache.iterdir())
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("change", ["oversize", "digest", "truncated"])
def test_bad_archive_never_enters_cache(change, tmp_path, monkeypatch):
    archive = _bundle(tmp_path, monkeypatch)
    data = archive.read_bytes()
    if change == "oversize":
        archive.write_bytes(data + b"x")
    elif change == "digest":
        archive.write_bytes(bytes(len(data)))
    else:
        archive.write_bytes(data[:50])
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=r"SHA256|size"):
        models.download_model("tsp20", cache_dir=cache, source=archive.parent)
    assert not list(cache.iterdir())


@pytest.mark.parametrize("file", ["weights", "config", "checksums", "link"])
def test_invalid_cache_fails_closed_without_overwrite(file, tmp_path, monkeypatch):
    archive = _bundle(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    checkpoint = models.resolve_model("tsp20", cache_dir=cache, source=archive.parent).checkpoint
    bad_file = {
        "weights": checkpoint,
        "config": checkpoint.with_name("config.json"),
        "checksums": checkpoint.parents[2] / "SHA256SUMS",
        "link": checkpoint,
    }[file]
    if file == "link":
        outside = tmp_path / "outside"
        bad_file.rename(outside)
        bad_file.symlink_to(outside)
    else:
        bad_file.write_bytes(b"edited")
    with pytest.raises(ValueError, match=r"SHA256|Symlink"):
        models.resolve_model("tsp20", cache_dir=cache, source=archive.parent)
    assert bad_file.is_symlink() if file == "link" else bad_file.read_bytes() == b"edited"
