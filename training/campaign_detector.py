"""Materialize A1 with unique examples and field calibration, never test images."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from training.audit_campaign import check_groups, protected_days
from training.build_field_det_dataset import _cub_replay, _write_label, yolo_line
from training.eval_field import validate_manifest_records
from training.label_eyes.serve import load_jsonl, validate_label


def balanced(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    if len(rows) < count:
        raise ValueError(f"need {count} distinct frames, have {len(rows)}")
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < count:
        pool = [group for group in groups.values() if group]
        rng.shuffle(pool)
        chosen.extend(group.pop() for group in pool[:count-len(chosen)])
    return chosen


def build(packet, cub, out, held, units=100, seed=42):
    if units < 1:
        raise ValueError("one unit is 20 images")
    train = load_jsonl(packet / "train.jsonl")
    field = load_jsonl(packet / "field.jsonl")
    validate_manifest_records(field)
    check_groups(train + field, held)
    for key in ("image_id", "source_sha256", "rendition_sha256"):
        if len({r[key] for r in train + field}) != len(train + field):
            raise ValueError(f"duplicate {key}")
    for row in train:
        label = row["label"]
        if (row["split"] != "train" or row["kind"] != "blind" or label.get("reviewed") is not True
                or label.get("excluded") or validate_label(label, {row["image_id"]: row})):
            raise ValueError("invalid training label")
        row["birds"] = label["birds"]
    val = [r for r in field if r["split"] == "calibration"]
    if {bool(r["birds"]) for r in val} != {True, False}:
        raise ValueError("field calibration needs positives and negatives")
    rng = random.Random(seed)
    pos = balanced([r for r in train if r["birds"]], 7*units, rng)
    neg = balanced([r for r in train if not r["birds"]], 3*units, rng)
    out.mkdir(parents=True, exist_ok=False)
    listed = _cub_replay(cub, "train", 10*units, out, rng)
    if len(listed) != 10*units:
        raise ValueError("insufficient CUB replay")
    for split, rows, paths in (("train", pos + neg, listed), ("val", val, [])):
        for i, r in enumerate(rows):
            data = Path(r["image_path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != r["rendition_sha256"]:
                raise ValueError("rendition changed")
            dst = out / "images" / split / f"{i}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            _write_label(out / "labels" / split / f"{i}.txt",
                         [yolo_line(b["bbox"], r["width"], r["height"]) for b in r["birds"]])
            paths.append(dst.resolve().as_posix())
        rng.shuffle(paths)
        (out / f"{split}.txt").write_text("\n".join(paths)+"\n", encoding="utf-8")
    summary = dict(seed=seed, cub=10*units, positives=len(pos), negatives=len(neg),
                   calibration=len(val), selected=[r["image_id"] for r in pos + neg + val])
    (out / "build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {json.dumps(out.resolve().as_posix())}\ntrain: train.txt\nval: val.txt\nnames:\n  0: bird\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--promotion", required=True)
    parser.add_argument("--cub", type=Path, default=Path("data/cub_bird15"))
    a = parser.parse_args()
    build(a.packet, a.cub, a.out, protected_days(a.promotion))
