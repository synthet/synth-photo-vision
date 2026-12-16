"""Export frames where Claude and Codex fully agree to an isolated detector and masked pose packet.

Only this judge pair may label training data. See docs/guides/TEACHER_PSEUDO_LABELS.md#rules.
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


TRAINING_JUDGES = ["claude", "codex"]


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
    """Return the agreed birds, an empty list for an agreed bird-free frame, or None without agreement."""
    if (report["image_id"] != row["image_id"] or report["rendition_sha256"] != row["rendition_sha256"]
            or report.get("origin") != "ai_panel" or report.get("reviewed") is not False
            or report["width"] != row["width"] or report["height"] != row["height"]):
        raise ValueError("panel provenance mismatch")
    evidence = report["evidence"]
    abstained = report["status"] == "abstain"
    supported = not contract["jev"] or .85 <= evidence.get("jev", {}).get("support", 0) <= 1
    if not abstained and not supported:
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
    if abstained:
        if result["status"] == "pseudo" and supported:
            raise ValueError("panel consensus mismatch")
        return None
    if any(result.get(key) != report.get(key) for key in ("status", "presence", "support", "birds")):
        raise ValueError("panel consensus mismatch")
    if result["support"] != len(TRAINING_JUDGES):
        raise ValueError("both judges must agree")
    return result["birds"]


def export(sample, panel, out, held):
    contract = json.loads((panel/"contract.json").read_bytes())
    manifest = sample/"manifest.jsonl"
    if (contract.get("benchmark") is not False or contract["schema"] != SCHEMA
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != contract["manifest_sha256"]):
        raise ValueError("expected current training contract")
    if sorted(contract["judges"]) != TRAINING_JUDGES:
        raise ValueError("training labels need exactly the claude and codex judges")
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
            if birds is not None:
                selected.append((row, birds))
    finally:
        ledger.close()
    if not selected:
        raise ValueError("no agreed frames")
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
        (out/"labels"/f"{index}.txt").write_text("".join(b+"\n" for b in boxes), encoding="utf-8")
        targets.append(dict(row, image_path=image.resolve().as_posix(), origin="ai_panel", reviewed=False,
                            permitted_use="training", judges=TRAINING_JUDGES,
                            targets=[pose_target(b) for b in birds]))
    write_jsonl_atomic(out/"partial_pose.jsonl", targets)
    (out/"train.txt").write_text("".join(t["image_path"]+"\n" for t in targets), encoding="utf-8")
    (out/"provenance.json").write_text(json.dumps(dict(
        contract_sha256=hashlib.sha256((panel/"contract.json").read_bytes()).hexdigest(),
        panel_sha256=hashlib.sha256((panel/"panel.jsonl").read_bytes()).hexdigest(),
        positive_frames=sum(bool(t["targets"]) for t in targets),
        negative_frames=sum(not t["targets"] for t in targets), frames=len(rows))), encoding="utf-8")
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
