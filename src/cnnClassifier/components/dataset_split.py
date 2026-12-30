"""Deterministic image-hash holdout for the two-class CT demo.

This prevents identical file bytes crossing splits. It cannot separate
images of the same patient without reliable patient/study identifiers.
"""
import hashlib
import json
import random
from pathlib import Path

EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


def sha256_file(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def build_manifest(root, seed=123):
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    manifest = {"version": 1, "seed": seed, "classes": classes,
                "train": [], "validation": [], "test": [], "duplicates": []}
    if len(classes) != 2:
        raise ValueError("Expected exactly two class subdirectories")
    seen = {}
    for class_id, name in enumerate(classes):
        records = []
        for path in sorted((root / name).rglob("*")):
            if path.suffix.lower() not in EXTENSIONS or not path.is_file() or path.is_symlink():
                continue
            digest = sha256_file(path)
            record = {"path": path.relative_to(root).as_posix(), "label": class_id, "sha256": digest}
            if digest in seen:
                if seen[digest]["label"] != class_id:
                    raise ValueError("Identical image bytes have conflicting class labels")
                manifest["duplicates"].append(record)
                continue
            seen[digest] = record
            records.append(record)

        if len(records) < 3:
            raise ValueError(f"Class {name!r} needs at least three distinct images")
        # Shuffle each deterministic, sorted class inventory once. Each class
        # contributes at least one image to validation and one to test.
        random.Random(seed + class_id).shuffle(records)
        n_hold = max(1, int(len(records) * 0.15))
        manifest["test"].extend(records[:n_hold])
        manifest["validation"].extend(records[n_hold:2 * n_hold])
        manifest["train"].extend(records[2 * n_hold:])
    return manifest


def manifest_path(model_path):
    return Path(model_path).with_suffix(".split.json")


def save_training_manifest(model_path, manifest):
    # Bind the split to the actual trained artifact; stale models/metadata
    # cannot be used together silently.
    info = {"dataset": manifest, "model_sha256": sha256_file(model_path)}
    manifest_path(model_path).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def load_verified_manifest(root, model_path):
    try:
        metadata = json.loads(manifest_path(model_path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("Missing training split manifest: retrain this model with the audited split") from exc
    if metadata["model_sha256"] != sha256_file(model_path):
        raise ValueError("Model bytes changed since the recorded training split")
    current = build_manifest(root, seed=metadata["dataset"]["seed"])
    if metadata["dataset"] != current:
        raise ValueError("Image inventory changed; rebuild and retrain before evaluation")
    return current


def make_dataset(root, manifest, split, image_size, batch_size, shuffle=False):
    """Build a Keras-format dataset for an already audited split."""
    import tensorflow as tf

    records = manifest[split]
    paths = [str(Path(root) / row["path"]) for row in records]
    labels = [row["label"] for row in records]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(records), seed=manifest["seed"], reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        return tf.image.resize(image, image_size), label

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
