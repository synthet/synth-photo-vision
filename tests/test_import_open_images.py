import csv
import hashlib
import io
import json
from pathlib import Path
import re

from PIL import Image
import pytest

from training import import_open_images as oi
from training.label_eyes.serve import load_jsonl

CC = "https://creativecommons.org/licenses/by/2.0/"


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def box(image, label="bird", size=.1, **flags):
    return dict(dict(ImageID=image, Source="xclick", LabelName=label, XMin=.1, XMax=.1+size, YMin=.2, YMax=.2+size,
                     IsGroupOf=0, IsDepiction=0, IsInside=0), **flags)


def info(image, **changes):
    return dict(dict(ImageID=image, License=CC, Author="Ann", AuthorProfileURL="https://people/"+image,
                     Title="t", OriginalLandingURL="https://photo/"+image, Rotation="0.0"), **changes)


@pytest.fixture
def meta(tmp_path):
    (tmp_path/"hierarchy.json").write_text(json.dumps(dict(LabelName="root", Subcategory=[
        dict(LabelName="animal", Subcategory=[dict(LabelName="bird", Subcategory=[dict(LabelName="duck")]),
                                              dict(LabelName="cat")]), dict(LabelName="car")])), encoding="utf-8")
    (tmp_path/"classes.csv").write_text("bird,Bird\nduck,Duck\ncat,Cat\nanimal,Animal\ncar,Car\n", encoding="utf-8")
    table(tmp_path/"bbox.csv", [
        box("small"), box("small", XMin=.5, XMax=.6), box("middle", size=.3), box("large", size=.5),
        box("group"), box("group", IsGroupOf=1), box("drawing", IsDepiction=1), box("inside", IsInside=1),
        box("machine", Source="activemil"), box("tiny", size=.01), box("duckonly", "duck"),
        box("rotated"), box("unknown"), box("licence"), box("cat", "cat"), box("catbird", "cat"), box("car", "car"),
        box("someanimal", "animal"), box("someanimal", "cat"), box("dropped", "cat")])
    table(tmp_path/"images.csv", [info(i) for i in (
        "small", "middle", "large", "group", "drawing", "inside", "machine", "tiny", "duckonly", "cat", "car", "catbird",
        "ducklabel", "unverified", "someanimal", "animallabel", "dropped")]
        + [info("rotated", Rotation="90.0"), info("unknown", Rotation=""), info("licence", License="other")])
    table(tmp_path/"labels.csv", [dict(ImageID=i, Source="verification", LabelName=n, Confidence=c) for i, n, c in (
        ("small", "bird", 1), ("cat", "bird", "0.0"), ("car", "bird", 0), ("catbird", "bird", 1),
        ("ducklabel", "bird", "0.0"), ("ducklabel", "duck", "1.0"), ("group", "bird", 0),
        ("cat", "animal", 1), ("someanimal", "bird", 0), ("dropped", "bird", 0),
        ("animallabel", "bird", 0), ("animallabel", "animal", 1))])
    return tmp_path


def test_only_complete_licensed_upright_photos_are_candidates(meta):
    birds, empty = oi.candidates(meta)
    assert {r["image_id"]: r["stratum"] for r in birds} == dict(small="small", middle="medium", large="large")
    assert len(birds[0]["boxes"]) == 2
    assert {r["image_id"]: r["stratum"] for r in empty} == dict(
        cat="other_animal", dropped="other_animal", car="no_animal")


def test_import_writes_boxes_licence_and_hashes(meta, tmp_path, monkeypatch):
    def fetch(image_id):
        out = io.BytesIO()
        Image.new("RGB", (200, 100), tuple(hashlib.md5(image_id.encode()).digest()[:3])).save(out, "JPEG")
        return out.getvalue()
    monkeypatch.setattr(oi, "fetch", fetch)
    counts = dict(small=1, medium=1, large=1, other_animal=2, no_animal=1)
    out = tmp_path/"out"
    with pytest.raises(ValueError, match="not in the chosen set"):
        oi.build(meta, out, counts, drop={"mistyped"})
    summary = oi.build(meta, out, counts, drop={"dropped"})
    assert (summary["bird_photos"], summary["birds"], summary["empty_photos"]) == (3, 4, 2)
    rows = {r["image_id"]: r for r in load_jsonl(out/"manifest.jsonl")}
    assert rows["oi_small"]["birds"] == [dict(bbox=[20, 20, 40, 30]), dict(bbox=[100, 20, 120, 30])]
    assert rows["oi_cat"]["birds"] == []
    for row in rows.values():
        assert row["license"] == CC and row["author"] == "Ann" and row["landing_url"] and row["author_url"]
        assert row["origin"] == "open_images_v7" and row["permitted_use"] == "training" and row["split"] == "train"
        assert hashlib.sha256(open(row["image_path"], "rb").read()).hexdigest() == row["rendition_sha256"]
    with pytest.raises(FileExistsError):
        oi.build(meta, out, counts)


def test_drop_list_gives_one_id_per_line():
    path = Path(oi.__file__).with_name("open_images_drop.txt")
    lines = path.read_text(encoding="utf-8").splitlines()
    drop = oi.read_drop(path)
    assert len(drop) == len(lines) and all(re.fullmatch("[0-9a-f]{16}", i) for i in drop)


def test_rotated_or_repeated_photo_stops_the_import(meta, tmp_path, monkeypatch):
    def picture(orientation):
        out, exif = io.BytesIO(), Image.Exif()
        exif[274] = orientation
        Image.new("RGB", (200, 100)).save(out, "JPEG", exif=exif)
        return out.getvalue()
    monkeypatch.setattr(oi, "fetch", lambda image_id: picture(6))
    with pytest.raises(ValueError, match="rotated"):
        oi.build(meta, tmp_path/"a", dict(small=1))
    monkeypatch.setattr(oi, "fetch", lambda image_id: picture(1))
    with pytest.raises(ValueError, match="duplicate"):
        oi.build(meta, tmp_path/"b", dict(small=1, medium=1))
    assert not (tmp_path/"b/manifest.jsonl").exists()
