import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("artifact_compaction", Path(__file__).with_name("compact_artifacts.py"))
compaction = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compaction)


class CompactionChecks(unittest.TestCase):
    def test_roundtrip_and_module_removal_only(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp, patch.object(compaction, "BUILD", Path(tmp)):
            root = Path(tmp) / "old"
            root.mkdir()
            source = root / "ast-0.stdout"
            source.write_bytes(b"01234567" * (1024**2))
            code = root / "keep.cpp"
            code.write_text("uncommitted source\n")
            (root / "modules").mkdir()
            binary = root / "modules/kernel.so"
            binary.write_bytes(b"old module")
            items = compaction.scan([root])
            self.assertEqual(len(items), 2)
            compaction.apply(items, Path(tmp) / "actions.jsonl")
            self.assertFalse(source.exists())
            self.assertFalse(binary.exists())
            self.assertEqual(code.read_text(), "uncommitted source\n")
            archive = Path(str(source) + ".zst")
            self.assertEqual(compaction.archive_digest(archive), next(x["sha256"] for x in items if x["path"] == str(source)))
            self.assertTrue(all(x["status"] in ("verified-before-unlink", "original-removed")
                                for x in map(json.loads, (Path(tmp) / "actions.jsonl").read_text().splitlines())))
            compaction.apply(items, Path(tmp) / "retry.jsonl")
            self.assertTrue(all(x["status"] == "already-complete"
                                for x in map(json.loads, (Path(tmp) / "retry.jsonl").read_text().splitlines())))

    def test_changed_source_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp, patch.object(compaction, "BUILD", Path(tmp)):
            root = Path(tmp) / "old"
            (root / "modules").mkdir(parents=True)
            binary = root / "modules/kernel.o"
            binary.write_bytes(b"old")
            items = compaction.scan([root])
            binary.write_bytes(b"new")
            with self.assertRaises(ValueError):
                compaction.apply(items, Path(tmp) / "actions.jsonl")
            self.assertEqual(binary.read_bytes(), b"new")
            alias = root / "alias"
            alias.symlink_to(binary)
            with self.assertRaises(ValueError):
                compaction.checked(alias)
            with self.assertRaises(ValueError):
                compaction.checked(Path(tmp).parent / "outside")
            with self.assertRaises(ValueError):
                compaction.scan([Path(tmp)])


if __name__ == "__main__":
    unittest.main()
