"""Paired crop-path diagnostics. Cluster by shooting day. No model loading or promotion."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from training.build_field_det_dataset import shooting_date
from training.eval_eye_benchmark import field_frames, frame_records, match_birds
from training.label_eyes.serve import load_jsonl


def index(path):
    rows = load_jsonl(path)
    indexed = {r["image_id"]: r for r in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f"missing or duplicate records in {path}")
    return indexed


def counts(frame, pred, iou):
    boxes = [b["bbox"] for b in frame["birds"]]
    dets = [d for d in pred["detections"] if d["confidence"] >= .25]
    hits = match_birds(boxes, [d["bbox"] for d in dets], iou)
    small = {i for i, (x, y, r, b) in enumerate(boxes)
             if (r-x)*(b-y) < .04*frame["width"]*frame["height"]}
    rec = frame_records(frame, pred, .8, .25, iou_thr=iou)
    eyes = rec["eyes"]
    correct = sum(e["error"] is not None and e["error"] <= .05 for e in eyes)
    return set(hits), [
        (len(hits), len(boxes)), (len(small.intersection(hits)), len(small)),
        (correct, len(eyes)), (int(rec["negative_false_eyes"] > 0), int(not boxes)),
        (rec["false_eyes_on_hidden"], rec["hidden_slots"]),
    ]


def compare(sample, base, candidate, iou=.5):
    manifest = index(sample / "manifest.jsonl")
    if len({r.get("split") for r in manifest.values()}) != 1 or (sample / "second.jsonl").exists():
        raise ValueError("use adjudicated field evaluation for split or double-reviewed samples")
    arms = [index(folder / "P_crop.predictions.jsonl") for folder in (base, candidate)]
    legacy = (sample / "subjects.jsonl").exists()
    frames = field_frames(sample, birds_only=legacy)
    if not frames or any(set(a) != {f["image_id"] for f in frames} for a in arms):
        raise ValueError("prediction coverage differs from the reviewed sample")
    groups = defaultdict(lambda: np.zeros((2, 5, 2)))
    lost = retained = 0
    for f in frames:
        key = f["image_id"]
        day = shooting_date(manifest[key]["source_path"])
        if not day:
            raise ValueError("missing shooting day")
        (b, bc), (c, cc) = [counts(f, a[key], iou) for a in arms]
        groups[day] += np.array([bc, cc])
        lost += len(b - c)
        retained += len(b & c)
    values = np.stack(list(groups.values()))
    rng = np.random.default_rng(42)
    n = len(values)
    draws = rng.multinomial(n, np.full(n, 1/n), size=2000)
    totals = values.sum(axis=0)
    report = dict(days=n, frames=len(frames), iou=iou, lost=lost, retained=retained,
                  loss_fraction=lost/(lost+retained) if lost+retained else None)
    for j, name in enumerate(("recall", "small_recall", "pck05", "negative_false_eye", "hidden_false_eye")):
        denom = totals[0, j, 1]
        if not denom:
            report[name] = None
            continue
        b, c = totals[:, j, 0] / denom
        den = draws @ values[:, 0, j, 1]
        diff = draws @ (values[:, 1, j, 0] - values[:, 0, j, 0])
        ci = np.quantile(diff[den > 0] / den[den > 0], [.025, .975]).tolist() if n > 1 else None
        report[name] = dict(n=int(denom), base=b, candidate=c, delta=c-b, ci95=ci)
    report["recall_guard"] = bool(report["loss_fraction"] is not None and report["loss_fraction"] < .02
                                  and all(report[k] and report[k]["delta"] >= -.02
                                          for k in ("small_recall", "pck05")))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sample", "base", "candidate"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--iou", type=float, choices=(.3, .5), default=.5)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
