"""Export only consensus positives to an isolated detector and masked pose packet.

Not for training: AI labels are evaluation evidence only. See docs/guides/TEACHER_PSEUDO_LABELS.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

from training.ai_judges import SCHEMA, consensus, photo, valid_vote
from training.audit_campaign import check_groups, protected_days
from training.build_field_det_dataset import yolo_line
from training.label_eyes.serve import load_jsonl, write_jsonl_atomic
from training.judge_ledger import Ledger


def pose_target(bird):
    """Six-point order, pixel coordinates. Missing supervision has a separate mask."""
    points = [[0, 0, 0] for _ in range(6)]
    known = [False] * 6
    for idx, eye in enumerate(bird["eyes"], 1):
        if eye["state"] == "visible":
            points[idx] = [eye["x"], eye["y"], 2]
            known[idx] = True
        elif eye["state"] == "hidden":
            known[idx] = True
    return dict(bbox=bird["bbox"], keypoints=points, annotation_known=known)


def verified(row, report, contract):
    if (report["image_id"] != row["image_id"] or report["rendition_sha256"] != row["rendition_sha256"]
            or report.get("origin") != "ai_panel" or report.get("reviewed") is not False
            or report["width"] != row["width"] or report["height"] != row["height"]):
        raise ValueError("panel provenance mismatch")
    if report["status"] == "abstain":
        return []
    evidence = report["evidence"]
    if contract["jev"] and not .85 <= evidence["jev"]["support"] <= 1:
        raise ValueError("missing Jev support")
    votes = {}
    for judge in contract["judges"]:
        entry = evidence[judge]
        if "failure" in entry:
            continue
        vote = entry["value"]
        if not valid_vote(vote, entry["expected_code"]):
            raise ValueError("invalid vote")
        votes[judge] = vote
    result = consensus(votes, contract["judges"], row)
    if result["status"] != "pseudo" or result["birds"] != report["birds"]:
        raise ValueError("panel consensus mismatch")
    return result["birds"]


def export(sample, panel, out, held):
    contract = json.loads((panel/"contract.json").read_bytes())
    manifest = sample/"manifest.jsonl"
    if (contract.get("benchmark") is not False or contract["schema"] != SCHEMA
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != contract["manifest_sha256"]):
        raise ValueError("expected current training contract")
    start = contract["start"]
    rows = load_jsonl(manifest)[start:start+contract["limit"]]
    reports = load_jsonl(panel/"panel.jsonl")
    if not rows or len(reports) != len(rows) or not (panel/"pseudo.jsonl").is_file():
        raise ValueError("incomplete run")
    check_groups(rows, held)
    for field in ("image_id", "source_sha256", "rendition_sha256"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError("duplicate training identity")
    selected = []
    ledger = Ledger(panel, contract, True)
    try:
        for row, report in zip(rows, reports):
            if row.get("split") != "train" or row.get("kind") != "blind":
                raise ValueError("training-only sample required")
            ledger.verify(row["image_id"], report["evidence"])
            birds = verified(row, report, contract)
            if birds:
                selected.append((row, birds))
    finally:
        ledger.close()
    if not selected:
        raise ValueError("no positive consensus")
    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    (out/"labels").mkdir()
    targets = []
    for index, (row, birds) in enumerate(selected):
        photo(row, sample)
        data = Path(row["image_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["rendition_sha256"]:
            raise ValueError("rendition changed during export")
        image = out / "images" / f"{index}.jpg"
        image.write_bytes(data)
        boxes = [yolo_line(b["bbox"], row["width"], row["height"]) for b in birds]
        (out/"labels"/f"{index}.txt").write_text("\n".join(boxes)+"\n", encoding="utf-8")
        targets.append(dict(row, image_path=image.resolve().as_posix(), origin="ai_panel", reviewed=False,
                            targets=[pose_target(b) for b in birds]))
    write_jsonl_atomic(out/"partial_pose.jsonl", targets)
    (out/"train.txt").write_text("".join(t["image_path"]+"\n" for t in targets), encoding="utf-8")
    (out/"provenance.json").write_text(json.dumps(dict(
        contract_sha256=hashlib.sha256((panel/"contract.json").read_bytes()).hexdigest(),
        panel_sha256=hashlib.sha256((panel/"panel.jsonl").read_bytes()).hexdigest(),
        positive_frames=len(targets), frames=len(rows))), encoding="utf-8")
    return len(targets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sample", "panel", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--promotion", required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("data").resolve()):
        parser.error("output must be under data/")
    print(export(args.sample, args.panel, args.out, protected_days(args.promotion)))
