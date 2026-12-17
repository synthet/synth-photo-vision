"""Import a licensed bird subset of Open Images V7 for detector training. Only the chosen photos are downloaded.

Put these files in one folder first (about 5.6 GB), from https://storage.googleapis.com/openimages/:
bbox.csv (v6/oidv6-train-annotations-bbox.csv), labels.csv (v7/oidv7-train-annotations-human-imagelabels.csv),
images.csv (2018_04/train/train-images-boxable-with-rotation.csv), classes.csv (v7/oidv7-class-descriptions-boxable.csv)
and hierarchy.json (2018_04/bbox_labels_600_hierarchy.json).

    python -m training.import_open_images data/open_images_v7/meta data/open_images_v7/birds \
        --drop training/open_images_drop.txt

open_images_drop.txt lists photos that Claude rejected after viewing all 3,800, mostly as thumbnails. Each line is a
photo id and the reason. The list fits seed 42 only. Reasons for a "bird-free" photo: a real, pictured or toy bird
(real, pictured, figure), raw poultry, or unclear. Reasons for a bird photo: a box on something else (notbird), on a
picture, figure or bird remains (pictured, figure, dead), around a whole flock or brood (group), or on something
unclear; or a prominent bird without a box (missing). Small errors may remain, such as a tiny bird without a box.

Annotations are CC BY 4.0 and photos are listed as CC BY 2.0. The manifest keeps every photo's author, licence and
link. Credit them if a model trained on this set is ever published.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen

from PIL import Image

from training.campaign_detector import balanced
from training.label_eyes.serve import write_jsonl_atomic

LICENSE = "https://creativecommons.org/licenses/by/2.0/"
PHOTO = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
MIN_AREA = .0005  # Smaller birds are a few pixels wide at 640 px.
# Nearly all small and medium photos that pass the filters. CUB already supplies large single birds.
COUNTS = dict(small=940, medium=860, large=700, other_animal=1000, no_animal=300)


def subtree(node, root, inside=False):
    inside = inside or node["LabelName"] == root
    found = {node["LabelName"]} if inside else set()
    for child in node.get("Subcategory", []):
        found |= subtree(child, root, inside)
    return found


def table(path):
    with path.open(encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def candidates(meta):
    """Return photos with every bird boxed by hand, and photos a person checked as having no bird.

    "No bird" is sometimes wrong where the animal was left unnamed, so a bird-free photo with one is refused.
    """
    with (meta/"classes.csv").open(encoding="utf-8", newline="") as fh:
        ids = {name: label for label, name in csv.reader(fh)}
    tree = json.loads((meta/"hierarchy.json").read_text(encoding="utf-8"))
    birds = subtree(tree, ids["Bird"])
    animals = subtree(tree, ids["Animal"]) - birds
    boxes, rejected, boxed, other, unnamed = defaultdict(list), set(), set(), set(), set()
    for row in table(meta/"bbox.csv"):
        image, label = row["ImageID"], row["LabelName"]
        if label == ids["Animal"]:
            unnamed.add(image)
        elif label in animals:
            other.add(image)
        if label not in birds:
            continue
        boxed.add(image)
        box = [float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax")]
        # Sub-classes such as Chicken and Turkey include cooked food, so only plain Bird photos count.
        if (label != ids["Bird"] or row["Source"] != "xclick" or (box[2]-box[0])*(box[3]-box[1]) < MIN_AREA
                or any(row[k] != "0" for k in ("IsGroupOf", "IsDepiction", "IsInside"))):
            rejected.add(image)
        boxes[image].append(box)
    absent, present, animal = set(), set(), set()
    for row in table(meta/"labels.csv"):
        if row["LabelName"] in birds and float(row["Confidence"]) > 0:
            present.add(row["ImageID"])
        elif row["LabelName"] == ids["Bird"]:
            absent.add(row["ImageID"])
        elif row["LabelName"] == ids["Animal"] and float(row["Confidence"]) > 0:
            animal.add(row["ImageID"])
    absent -= present | boxed | unnamed | (animal - other)
    positive, negative = [], []
    for row in table(meta/"images.csv"):
        image = row["ImageID"]
        if row["License"] != LICENSE or row["Rotation"] not in ("0", "0.0"):
            continue
        record = dict(image_id=image, license=row["License"], author=row["Author"], author_url=row["AuthorProfileURL"],
                      title=row["Title"], landing_url=row["OriginalLandingURL"], group_id=row["AuthorProfileURL"])
        if image in boxes and image not in rejected:
            area = max((b[2]-b[0])*(b[3]-b[1]) for b in boxes[image])
            stratum = "small" if area < .04 else "medium" if area < .15 else "large"
            positive.append(dict(record, boxes=boxes[image], stratum=stratum))
        elif image in absent:
            negative.append(dict(record, boxes=[], stratum="other_animal" if image in other else "no_animal"))
    return positive, negative


def read_drop(path):
    return frozenset(line.split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def fetch(image_id):
    for attempt in range(4):
        try:
            with urlopen(PHOTO.format(image_id), timeout=60) as reply:
                return reply.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def build(meta, out, counts, seed=42, drop=frozenset()):
    rng = random.Random(seed)
    positive, negative = candidates(meta)
    chosen = []
    for stratum, count in counts.items():
        # Cycling through photographers keeps one person's series from dominating.
        chosen += balanced([r for r in positive + negative if r["stratum"] == stratum], count, rng)
    # Dropped after choosing and not replaced, so a review never swaps in unreviewed photos.
    missing = drop - {r["image_id"] for r in chosen}
    if missing:
        raise ValueError(f"{len(missing)} dropped ids are not in the chosen set")
    chosen = [r for r in chosen if r["image_id"] not in drop]
    (out/"images").mkdir(parents=True)

    def save(row):
        data = fetch(row["image_id"])
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"rotated photo {row['image_id']}")
        path = out/"images"/f"{row['image_id']}.jpg"
        path.write_bytes(data)
        birds = [dict(bbox=[round(v*s, 2) for v, s in zip(b, (width, height)*2)]) for b in row["boxes"]]
        return dict({k: v for k, v in row.items() if k != "boxes"}, image_id="oi_"+row["image_id"], split="train",
                    image_path=path.resolve().as_posix(), width=width, height=height, birds=birds,
                    rendition_sha256=hashlib.sha256(data).hexdigest(), origin="open_images_v7",
                    permitted_use="training")
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(save, chosen))
    if len({r["rendition_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate photo")
    write_jsonl_atomic(out/"manifest.jsonl", rows)
    summary = dict(seed=seed, dropped=len(drop), strata=Counter(r["stratum"] for r in rows),
                   bird_photos=sum(bool(r["birds"]) for r in rows),
                   birds=sum(len(r["birds"]) for r in rows), empty_photos=sum(not r["birds"] for r in rows),
                   photographers=len({r["group_id"] for r in rows}),
                   available=Counter(r["stratum"] for r in positive + negative))
    (out/"build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meta", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop", type=Path, help="text file of photos found wrong on review, one id and reason per line")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("data").resolve()):
        parser.error("output must be under data/")
    drop = read_drop(args.drop) if args.drop else frozenset()
    print(json.dumps(build(args.meta, args.out, COUNTS, args.seed, drop), indent=2))
