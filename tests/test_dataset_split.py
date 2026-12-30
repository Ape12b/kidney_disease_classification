"""Data-free tests of the CT holdout and model-manifest guard."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cnnClassifier.components.dataset_split import build_manifest, load_verified_manifest, save_training_manifest


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "images"
        for cls in ["a", "b"]:
            folder = self.root / cls
            folder.mkdir(parents=True)
            for i in range(12):
                (folder / f"{i}.jpg").write_bytes(f"{cls}-{i}".encode())

    def test_disjoint_reproducible_hash_split(self):
        # Synthetic file bytes suffice for manifest behavior; no patient data.
        (self.root / "a" / "copy.jpg").write_bytes(b"a-0")
        manifest = build_manifest(self.root)
        self.assertEqual(manifest, build_manifest(self.root))
        groups = [{r["sha256"] for r in manifest[k]} for k in ("train", "validation", "test")]
        self.assertTrue(all(groups))
        self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
        self.assertEqual(len(set.union(*groups)), 24)
        self.assertEqual(len(manifest["duplicates"]), 1)
        for k in ("train", "validation", "test"):
            self.assertEqual({r["label"] for r in manifest[k]}, {0, 1})

    def test_conflicting_duplicate_rejected(self):
        (self.root / "b" / "bad.jpg").write_bytes(b"a-0")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            build_manifest(self.root)

    def test_existing_model_requires_matching_inventory_and_bytes(self):
        model = Path(self.tmp.name) / "model.h5"
        model.write_bytes(b"test model")
        with self.assertRaisesRegex(ValueError, "Missing"):
            load_verified_manifest(self.root, model)
        original = build_manifest(self.root)
        save_training_manifest(model, original)
        self.assertEqual(load_verified_manifest(self.root, model), original)
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Model bytes"):
            load_verified_manifest(self.root, model)
        model.write_bytes(b"test model")
        (self.root / "a" / "new.jpg").write_bytes(b"new image")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            load_verified_manifest(self.root, model)


if __name__ == "__main__":
    unittest.main()
