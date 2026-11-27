"""Synthetic tests for source-cache placement and non-destructive staging."""

import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from collect_kimi3 import Collector, json_bytes, verify
from evidence_layout import Evidence, checked_path, source_path
from stage_kimi3 import stage


class EvidenceLayoutTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.original = self.base / "original"
        self.sources = self.base / "sources"
        self.receipt = self.base / "receipt"
        collector = Collector(self.original)
        files = [collector.save(path, b"{}", "https://example.invalid/public") for path in (
            "model/config.json", "headers/part.safetensors.header", "runtime/vllm/model.py",
            "runtime/tree.json", "discovery.json", "model_metadata.json",
        )]
        self.manifest = {
            "model": "moonshotai/Kimi-K3", "model_commit": "a" * 40,
            "runtime_commit": "b" * 40, "weight_payload_downloaded": False,
            "failures": [], "files": files,
        }
        self.save_manifest()

    def save_manifest(self):
        (self.original / "manifest.json").write_bytes(json_bytes(self.manifest))

    def stage(self):
        with contextlib.redirect_stdout(io.StringIO()):
            stage(self.original, self.sources, self.receipt)

    def test_model_runtime_and_metadata_are_separate(self):
        model = self.sources / "models/moonshotai/Kimi-K3" / ("a" * 40)
        runtime = self.sources / "runtimes/vllm" / ("b" * 40)
        expected = {
            "model/config.json": model / "config.json",
            "headers/part.safetensors.header": model / "headers/part.safetensors.header",
            "runtime/vllm/model.py": runtime / "vllm/model.py",
            "runtime/tree.json": runtime / "metadata/git-tree.json",
            "discovery.json": model / "metadata/discovery.json",
            "model_metadata.json": model / "metadata/model_metadata.json",
        }
        for logical, target in expected.items():
            with self.subTest(logical=logical):
                self.assertEqual(source_path(self.sources, self.manifest, logical), target)

    def test_stage_preserves_original_receipt_and_is_repeatable(self):
        self.stage()
        before = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in self.sources.rglob("*") if p.is_file()}
        self.stage()
        for path, (mtime, digest) in before.items():
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        self.assertEqual((self.original / "manifest.json").read_bytes(),
                         (self.receipt / "manifest.json").read_bytes())
        for record in self.manifest["files"]:
            self.assertEqual(Evidence(self.original).path(record["path"]).read_bytes(),
                             Evidence(self.receipt, self.sources).path(record["path"]).read_bytes())

    def test_unlisted_files_are_not_copied(self):
        (self.original / "extra.txt").write_text("unrelated scratch file")
        self.stage()
        self.assertEqual(sum(p.is_file() for p in self.sources.rglob("*")), 6)
        self.assertTrue((self.original / "extra.txt").exists())

    def test_conflict_is_detected_before_any_copy(self):
        target = source_path(self.sources, self.manifest, "runtime/vllm/model.py")
        target.parent.mkdir(parents=True)
        target.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.stage()
        self.assertFalse(self.receipt.exists())
        self.assertFalse((self.sources / "models").exists())
        self.assertEqual(target.read_bytes(), b"different")

    def test_corrupt_original_is_not_copied(self):
        (self.original / "model/config.json").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.stage()
        self.assertFalse(self.sources.exists())

    def test_missing_source_is_rejected(self):
        self.manifest["files"][0]["path"] = "model/missing.json"
        self.save_manifest()
        with self.assertRaises(FileNotFoundError):
            self.stage()
        self.assertFalse(self.sources.exists())

    def test_incomplete_receipt_is_rejected(self):
        self.manifest["failures"] = [{"path": "model/missing.json"}]
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "complete"):
            self.stage()

    def test_payload_receipt_is_rejected(self):
        self.manifest["weight_payload_downloaded"] = True
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "payloads"):
            self.stage()

    def test_changed_staged_evidence_fails_verification(self):
        self.stage()
        source_path(self.sources, self.manifest, "model/config.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(str(self.receipt), self.sources)

    def test_traversal_and_unknown_categories_are_rejected(self):
        for logical in ("../secret", "/etc/passwd", "model/../secret", "model//config.json",
                        "model\\config.json", "audit/report.json"):
            with self.subTest(logical=logical), self.assertRaises(ValueError):
                source_path(self.sources, self.manifest, logical)

    def test_mutable_revision_is_rejected(self):
        self.manifest["model_commit"] = "main"
        with self.assertRaisesRegex(ValueError, "immutable"):
            source_path(self.sources, self.manifest, "model/config.json")

    def test_symlink_destination_and_source_are_rejected(self):
        outside = self.base / "outside"
        outside.mkdir()
        self.sources.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            self.stage()
        self.assertEqual(list(outside.iterdir()), [])
        link = self.original / "model/link.json"
        link.symlink_to(outside / "file.json")
        with self.assertRaisesRegex(ValueError, "Symlink"):
            checked_path(self.original, "model/link.json")


if __name__ == "__main__":
    unittest.main()
