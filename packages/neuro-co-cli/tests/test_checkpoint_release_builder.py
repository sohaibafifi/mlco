"""Focused release-builder checks, using only the Python standard library."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "package_checkpoints.py"
SPEC = importlib.util.spec_from_file_location("package_checkpoints", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class ReleaseBuilderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.payload = self.root / "payload"
        self.bundle = self.payload / "core"
        self.bundle.mkdir(parents=True)
        (self.bundle / "LICENSE").write_text("Test license\n")
        (self.bundle / "README.md").write_text("Test checkpoint\n")
        (self.bundle / "models").mkdir()
        (self.bundle / "models" / "best.pt").write_bytes(bytes(range(256)) * 20)
        self.refresh()

    def tearDown(self):
        self.temporary.cleanup()

    def refresh(self):
        paths = sorted(
            p
            for p in self.bundle.rglob("*")
            if p.is_file() and p.name not in {"manifest.json", "SHA256SUMS"}
        )
        files = [
            {
                "path": p.relative_to(self.bundle).as_posix(),
                "sha256": builder.sha256(p),
                "bytes": p.stat().st_size,
            }
            for p in paths
        ]
        (self.bundle / "manifest.json").write_text(json.dumps({"files": files}) + "\n")
        paths.append(self.bundle / "manifest.json")
        (self.bundle / "SHA256SUMS").write_text(
            "".join(
                f"{builder.sha256(p)}  {p.relative_to(self.bundle).as_posix()}\n"
                for p in sorted(paths)
            )
        )

    def test_reproducible_across_modes_and_mtimes(self):
        first = self.root / "one"
        second = self.root / "two"
        release = builder.build_release(self.payload, first, "0.2.0")
        import os

        for path in self.bundle.rglob("*"):
            os.utime(path, (10000, 10000))
            if path.is_file():
                path.chmod(0o600)
        repeated = builder.build_release(self.payload, second, "0.2.0")
        self.assertEqual(release, repeated)
        for path in first.iterdir():
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
        self.assertEqual(release, builder.build_release(self.payload, first, "0.2.0"))
        checksums = (first / "SHA256SUMS").read_text()
        self.assertIn("release-assets.json", checksums)
        self.assertNotIn("  SHA256SUMS", checksums)

    def test_conflicting_release_requires_explicit_overwrite(self):
        output = self.root / "out"
        builder.build_release(self.payload, output, "0.2.0")
        archive = next(output.glob("*.tar.gz"))
        archive.write_bytes(b"keep existing different bytes")
        with self.assertRaises(FileExistsError):
            builder.build_release(self.payload, output, "0.2.0")
        self.assertEqual(archive.read_bytes(), b"keep existing different bytes")
        builder.build_release(self.payload, output, "0.2.0", overwrite=True)
        self.assertNotEqual(archive.read_bytes(), b"keep existing different bytes")

    def test_tampered_payload_is_rejected_before_archive(self):
        (self.bundle / "models" / "best.pt").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "manifest does not match"):
            builder.build_release(self.payload, self.root / "out", "0.2.0")

    def test_unlisted_file_is_rejected(self):
        (self.bundle / "extra").write_text("unexpected")
        with self.assertRaisesRegex(ValueError, "manifest does not match"):
            builder.build_release(self.payload, self.root / "out", "0.2.0")

    def test_symlink_is_rejected(self):
        (self.bundle / "outside").symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "Symlinks"):
            builder.build_release(self.payload, self.root / "out", "0.2.0")

    def test_unsafe_manifest_path_is_rejected(self):
        manifest = json.loads((self.bundle / "manifest.json").read_text())
        manifest["files"][0]["path"] = "../outside"
        (self.bundle / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            builder.build_release(self.payload, self.root / "out", "0.2.0")

    def test_nested_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            builder.build_release(self.payload, self.payload / "out", "0.2.0")

    def test_asset_size_limit_is_enforced(self):
        old_limit = builder.MAX_ASSET_BYTES
        builder.MAX_ASSET_BYTES = 1
        try:
            with self.assertRaisesRegex(ValueError, "strictly smaller"):
                builder.build_release(self.payload, self.root / "out", "0.2.0")
        finally:
            builder.MAX_ASSET_BYTES = old_limit


if __name__ == "__main__":
    unittest.main()
