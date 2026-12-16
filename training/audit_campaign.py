"""Check private campaign inputs and report human review coverage without training."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from training.build_field_det_dataset import shooting_date
from training.label_eyes.serve import load_jsonl, validate_label
from training.sample_field_eyes import source_fingerprint


def protected_days(promotion):
    with Path(promotion).open(encoding="utf-8-sig", newline="") as source:
        days = {shooting_date(r["file_path"]) for r in csv.DictReader(source)}
    if not days:
        raise ValueError("empty promotion cohort")
    for suffix in ("v1", "confirm_v1", "calib_v1"):
        path = Path(f"data/field_eye_{suffix}/manifest.jsonl")
        rows = load_jsonl(path)
        if not rows:
            raise ValueError(f"missing protected manifest {path}")
        days.update(shooting_date(r["source_path"]) for r in rows)
    if None in days:
        raise ValueError("missing date in protected records")
    return days


def check_groups(rows, held):
    owners = {}
    for row in rows:
        day = shooting_date(row["source_path"])
        split = row["split"]
        if not day or split not in ("train", "calibration", "test") or day in held:
            raise ValueError("invalid split, missing date or protected shoot")
        for key in ("group_id", "burst_id", "source_sha256", "rendition_sha256", "duplicate_family"):
            value = row.get(key)
            if not value and key in ("burst_id", "duplicate_family"):
                continue
            if not value or owners.setdefault((key, value), split) != split:
                raise ValueError(f"missing or shared {key}")
        if owners.setdefault(("day", day), split) != split:
            raise ValueError("shared shooting day")


def audit(sample, held):
    rows = load_jsonl(sample / "manifest.jsonl")
    manifest = {r["image_id"]: r for r in rows}
    if not rows or len(manifest) != len(rows):
        raise ValueError("empty or duplicate manifest")
    check_groups(rows, held)
    for key in ("source_sha256", "rendition_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"duplicate {key}")
    for row in rows:
        src = Path(row["source_path"])
        if any(row[k] != v for k, v in source_fingerprint(src).items()):
            raise ValueError("source changed")
        if hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest() != row["rendition_sha256"]:
            raise ValueError("rendition changed")
    counts = Counter(r["burst_id"] for r in rows if r.get("burst_id"))
    if any(n < 2 for n in counts.values()):
        raise ValueError("singleton burst")
    result = dict(frames=len(rows), bursts=len(counts), singles=len(rows)-sum(counts.values()),
                  days=len({shooting_date(r["source_path"]) for r in rows}),
                  cameras=Counter(r["body"] for r in rows))
    for name in ("labels", "second"):
        required = {k for k, r in manifest.items() if name == "labels" or r["double_review"]}
        seen = set()
        excluded = 0
        for label in load_jsonl(sample / (name + ".jsonl")):
            ident = label["image_id"]
            if ident not in required or ident in seen or label.get("reviewed") is not True:
                raise ValueError("unexpected, duplicate or unreviewed label")
            error = validate_label(label, manifest)
            if error:
                raise ValueError(error)
            seen.add(ident)
            excluded += bool(label.get("excluded"))
        result[name] = dict(reviewed=len(seen), excluded=excluded, missing=len(required - seen))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--promotion", required=True)
    parser.add_argument("--require-reviewed", action="store_true")
    args = parser.parse_args()
    held = protected_days(args.promotion)
    result = audit(args.sample, held)
    print(json.dumps(result, indent=2))
    if args.require_reviewed and any(result[k]["missing"] for k in ("labels", "second")):
        raise SystemExit("human review incomplete")


if __name__ == "__main__":
    main()
