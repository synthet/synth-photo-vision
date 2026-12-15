"""Export reviewed, private human-box diagnostics. Never train or alter production scores."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from eye_quality.scoring.heuristics import noise_corrected_sharpness
from training.audit_campaign import audit, protected_days
from training.eval_field import validate_manifest_records
from training.label_eyes.serve import load_jsonl, write_jsonl_atomic


def relative_focus(gray, bird):
    """Human head and eye crops are an upper-bound diagnostic, with explicit missing data."""
    head = bird.get("head")
    if not head:
        return {}
    x, y, r, b = map(round, head)
    if min(r-x, b-y) < 16:
        return {}
    reference = float(noise_corrected_sharpness(gray[y:b, x:r]))
    if reference <= 0:
        return {}
    half = max(8, round(.175 * (r-x)))
    result = {}
    for eye in bird["eyes"]:
        if eye["state"] != "visible" or eye.get("closed"):
            continue
        cx, cy = round(eye["x"]), round(eye["y"])
        if not (x <= cx < r and y <= cy < b):
            continue
        if min(cx, cy, gray.shape[1]-cx, gray.shape[0]-cy) < half:
            continue
        patch = gray[cy-half:cy+half, cx-half:cx+half]
        result[eye["side"]] = float(noise_corrected_sharpness(patch)) / reference
    return result


def field_row(m, label):
    birds = []
    for bird in label["birds"]:
        eyes = {e["side"]: {k: e[k] for k in ("state", "x", "y") if k in e} for e in bird["eyes"]}
        birds.append(dict(id=bird["id"], bbox=bird["bbox"], eyes=eyes))
    return dict(m, schema_version=1, pixel_space="display_oriented", reviewed=True, birds=birds)


def export(sample, out, held):
    coverage = audit(sample, held)
    if any(coverage[k]["missing"] for k in ("labels", "second")):
        raise ValueError("incomplete review")
    labels = {r["image_id"]: r for r in load_jsonl(sample / "labels.jsonl")}
    second = {r["image_id"]: r for r in load_jsonl(sample / "second.jsonl")}
    decisions = {r["image_id"]: r for r in load_jsonl(sample / "adjudication.jsonl")}
    field, focus, train = [], [], []
    for m in load_jsonl(sample / "manifest.jsonl"):
        key = m["image_id"]
        label = labels[key]
        if key in second and second[key] != label:
            decision = decisions.get(key, {})
            if not decision.get("reason") or decision.get("choice") not in ("primary", "second"):
                raise ValueError(f"unresolved second review for {key}")
            if decision["choice"] == "second":
                label = second[key]
        if label.get("excluded"):
            continue
        if m["split"] == "train":
            train.append(dict(m, label=label))
        else:
            field.append(field_row(m, label))
        if m.get("burst_id") and m["split"] != "test":
            with Image.open(m["image_path"]) as image:
                gray = np.asarray(image.convert("L"))
            features = {b["id"]: relative_focus(gray, b) for b in label["birds"]}
            focus.append(dict(image_id=key, group_id=m["group_id"], burst_id=m["burst_id"],
                              split=m["split"], sharpness=label["sharpness"], keeper=label["keeper"],
                              relative_focus=features))
    if field:
        validate_manifest_records(field)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("train", train), ("field", field), ("focus", focus)):
        write_jsonl_atomic(out / (name + ".jsonl"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--promotion", required=True)
    args = parser.parse_args()
    held = protected_days(args.promotion)
    export(args.sample, args.out, held)
