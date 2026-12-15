"""Draw blind, training-only NEF samples and timestamp-confirmed burst candidates."""
import argparse
import hashlib
import io
import random
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from training.build_eye_dataset import extract_full_preview
from training.audit_campaign import protected_days
from training.build_field_det_dataset import shooting_date
from training.label_eyes.serve import write_jsonl_atomic
from training.sample_field_eyes import leaf_folders, save_rendition, source_fingerprint


def metadata(path):
    with path.open("rb") as stream:
        exif = Image.Exif()
        exif.load_from_fp(stream)
        stamp = exif.get_ifd(34665).get(36867)
        return datetime.strptime(str(stamp), "%Y:%m:%d %H:%M:%S"), exif.get(274, 1)


def draw(root, held, rng, burst, used):
    folders = sorted(leaf_folders(root, ["Z8", "Z6ii", "D90", "D300"]))
    rng.shuffle(folders)
    for body, folder, names in (folders if burst else folders * 2):
        day = shooting_date(str(folder / names[0]))
        if not day or day in held:
            continue
        files = [folder / n for n in names if n.lower().endswith(".nef")]
        count = 3 if burst else 1
        starts = list(range(len(files) - count + 1))
        rng.shuffle(starts)
        for start in starts[:40 if burst else 3]:
            paths = files[start:start + count]
            if used.intersection(paths):
                continue
            try:
                meta = [metadata(p) for p in paths]
            except (ValueError, OSError, SyntaxError):
                continue
            times = [t for t, _ in meta]
            if any(t.date().isoformat() != day for t in times):
                continue
            if times != sorted(times) or (times[-1] - times[0]).total_seconds() > 2:
                continue
            yield body, day, paths, meta
            if used.intersection(paths):
                break


def prepare(path, orientation):
    before = source_fingerprint(path)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    digest = sha.hexdigest()
    preview = extract_full_preview(path)
    if not preview or before != source_fingerprint(path):
        raise ValueError("missing preview or changed source")
    im = Image.open(io.BytesIO(preview[0]))
    im.draft("RGB", (2048, 1365))
    im.getexif()[274] = orientation
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    return im, dict(before, source_sha256=digest, source_path=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--promotion", required=True)
    parser.add_argument("--seed", default="pilot-v2")
    args = parser.parse_args()
    held = protected_days(args.promotion)
    if not held or not args.root.is_dir():
        raise SystemExit("missing exclusions or library")
    args.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    used, hashes, rows = set(), set(), []
    for burst, target in [(True, 30), (False, 200)]:
        done = 0
        for body, day, paths, meta in draw(args.root, held, rng, burst, used):
            try:
                frames = [prepare(p, o) for p, (_, o) in zip(paths, meta)]
            except (OSError, ValueError):
                continue
            keys = {info["source_sha256"] for _, info in frames}
            if len(keys) != len(paths) or keys & hashes:
                continue
            hashes.update(keys)
            used.update(paths)
            group = f"burst{done+1:03}" if burst else None
            for (im, info), (stamp, _) in zip(frames, meta):
                ident = f"p{len(rows)+1:04}"
                image, sha = save_rendition(im, args.out, ident)
                rows.append(dict(info, image_id=ident, image_path=image, rendition_sha256=sha,
                                 width=im.width, height=im.height, body=body, year=day[:4],
                                 kind="blind", size_stratum=None, detector_boxes=[], group_id=day,
                                 captured=stamp.isoformat(), burst_id=group, split="train",
                                 seed=args.seed, double_review=done % 10 == 0))
            done += 1
            if done == target:
                break
        print("bursts" if burst else "singles", done, "/", target, flush=True)
        write_jsonl_atomic(args.out / "manifest.jsonl", rows)
    if len(rows) != 290:
        raise SystemExit("incomplete draw, inspect counts")


if __name__ == "__main__":
    main()
