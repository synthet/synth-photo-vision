import hashlib
from pathlib import Path

import pytest
import numpy as np

from training.audit_campaign import audit, check_groups
from training.campaign_compare import compare
from training.campaign_detector import build
from training.campaign_evidence import export, field_row, relative_focus
from training.label_eyes.serve import validate_label, write_jsonl_atomic


def frame(tmp_path):
    image = tmp_path / "preview.jpg"
    image.write_bytes(b"fixture")
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    return dict(image_id="a", kind="blind", width=100, height=100, body="camera",
                source_path=str(image), source_sha256=digest, image_path=str(image),
                source_mtime_ns=image.stat().st_mtime_ns, source_size_bytes=image.stat().st_size,
                rendition_sha256=digest, group_id="day1", double_review=True, split="train")


def label(m):
    return dict(image_id="a", rendition_sha256=m["rendition_sha256"], reviewed=True, no_bird=True, birds=[])


def test_blind_review_requires_explicit_negative_and_both_ratings(tmp_path):
    m = frame(tmp_path)
    manifest = {"a": m}
    row = label(m)
    assert not validate_label(row, manifest)
    assert validate_label(dict(row, no_bird=False), manifest)
    m["burst_id"] = "burst"
    assert validate_label(row, manifest)
    assert validate_label(dict(row, sharpness="1"), manifest)
    assert not validate_label(dict(row, sharpness="unknown", keeper="5"), manifest)


def test_side_head_and_eye_bounds(tmp_path):
    m = frame(tmp_path)
    bird = dict(id="one", bbox=[1, 1, 12, 12], head=[1, 1, 5, 5], eyes=[
        dict(side="left", state="visible", x=2, y=2), dict(side="right", state="hidden")])
    row = dict(label(m), birds=[bird], no_bird=False)
    assert not validate_label(row, {"a": m})
    bird["eyes"].reverse()
    assert validate_label(row, {"a": m})
    bird["eyes"].reverse()
    bird["head"][2] = 101
    assert validate_label(row, {"a": m})
    bird["head"] = None
    bird["eyes"][0]["x"] = -1
    assert validate_label(row, {"a": m})


@pytest.mark.parametrize("key", ["group_id", "burst_id", "source_sha256", "rendition_sha256", "duplicate_family"])
def test_leakage(tmp_path, key):
    a = dict(frame(tmp_path), source_path="2025-11-01/a.nef", burst_id="1", duplicate_family="A")
    b = dict(a, source_path="2025-11-02/b.nef", split="test", group_id="day2",
             source_sha256="other", rendition_sha256="other", burst_id="2", duplicate_family="B")
    check_groups([a, b], set())
    with pytest.raises(ValueError):
        check_groups([a, b], {"2025-11-02"})
    with pytest.raises(ValueError):
        check_groups([a, dict(b, source_path="2025-11-01/b.nef")], set())
    b[key] = a[key]
    with pytest.raises(ValueError):
        check_groups([a, b], set())


def test_review_is_independent_and_tamper_evident(tmp_path):
    folder = tmp_path / "2025-11-01"
    folder.mkdir()
    m = frame(folder)
    write_jsonl_atomic(folder / "manifest.jsonl", [m])
    write_jsonl_atomic(folder / "labels.jsonl", [label(m)])
    report = audit(folder, set())
    assert report["labels"]["missing"] == 0
    assert report["second"]["missing"] == 1
    Path(m["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        audit(folder, set())


def test_lost_small_bird_counts_as_missed_eye(tmp_path):
    m = dict(frame(tmp_path), source_path="2025-11-01/a.nef")
    bird = dict(id="bird", bbox=[1, 1, 12, 12], eyes=[
        dict(side="left", state="visible", x=2, y=2), dict(side="right", state="hidden")])
    write_jsonl_atomic(tmp_path / "manifest.jsonl", [m])
    write_jsonl_atomic(tmp_path / "labels.jsonl", [dict(label(m), birds=[bird], no_bird=False)])
    det = dict(bbox=bird["bbox"], confidence=.9, eyes=[dict(x=2, y=2, confidence=.9)])
    for name, detections in [("base", [det]), ("candidate", [])]:
        (tmp_path / name).mkdir()
        write_jsonl_atomic(tmp_path / name / "P_crop.predictions.jsonl",
                           [dict(image_id="a", detections=detections)])
    result = compare(tmp_path, tmp_path / "base", tmp_path / "candidate")
    assert result["small_recall"]["delta"] == result["pck05"]["delta"] == -1
    assert result["lost"] == 1 and not result["recall_guard"]
    assert result["recall"]["ci95"] is None


def test_review_gate_and_adjudication(tmp_path):
    sample = tmp_path / "2025-11-01"
    sample.mkdir()
    m = frame(sample)
    out = tmp_path / "result"
    write_jsonl_atomic(sample / "manifest.jsonl", [m])
    write_jsonl_atomic(sample / "labels.jsonl", [label(m)])
    with pytest.raises(ValueError, match="incomplete"):
        export(sample, out, set())
    write_jsonl_atomic(sample / "second.jsonl", [dict(label(m), excluded=True)])
    with pytest.raises(ValueError, match="unresolved"):
        export(sample, out, set())
    write_jsonl_atomic(sample / "adjudication.jsonl",
                       [dict(image_id="a", choice="primary", reason="verified original")])
    export(sample, out, set())
    assert (out / "train.jsonl").stat().st_size
    assert not (out / "field.jsonl").stat().st_size
    with pytest.raises(FileExistsError):
        export(sample, out, set())


def test_relative_focus_missing_is_not_zero():
    gray = np.zeros((64, 64), dtype=np.uint8)
    bird = dict(head=[4, 4, 60, 60], eyes=[dict(side="left", state="visible", x=32, y=32)])
    assert relative_focus(gray, bird) == {}
    gray[32:, :] = 255
    assert relative_focus(gray, bird)["left"] > 0
    bird["eyes"][0]["closed"] = True
    assert relative_focus(gray, bird) == {}


def test_a1_counts_and_no_test_images(tmp_path):
    train, field = [], []
    for i in range(13):
        folder = tmp_path / f"2025-11-{i+1:02}"
        folder.mkdir()
        m = frame(folder)
        data = str(i).encode()
        Path(m["image_path"]).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        m.update(image_id=str(i), source_sha256=digest, rendition_sha256=digest, group_id=str(i))
        row = label(m)
        row["image_id"] = str(i)
        if i < 7 or i == 10:
            row.update(no_bird=False, birds=[dict(id="one", bbox=[1,1,9,9],
                       eyes=[dict(side=s, state="unknown") for s in ("left", "right")])])
        if i < 10:
            train.append(dict(m, label=row))
        else:
            m["split"] = "calibration" if i < 12 else "test"
            field.append(field_row(m, row))
    write_jsonl_atomic(tmp_path / "train.jsonl", train)
    write_jsonl_atomic(tmp_path / "field.jsonl", field)
    for category in ("images", "labels"):
        folder = tmp_path / category / "train"
        folder.mkdir(parents=True)
        for i in range(10):
            suffix = "jpg" if category == "images" else "txt"
            (folder / f"{i}.{suffix}").write_bytes(b"0 .5 .5 .1 .1")
    out = tmp_path / "out"
    build(tmp_path, tmp_path, out, set(), units=1)
    assert len((out / "train.txt").read_text().splitlines()) == 20
    assert len((out / "val.txt").read_text().splitlines()) == 2
    assert sum(bool(p.read_bytes()) for p in (out / "labels/train").iterdir()) == 7
    assert b"12" not in [p.read_bytes() for p in (out / "images").rglob("*.jpg")]
