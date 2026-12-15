"""Paired detector resolution diagnostic with frozen fleet pose and historical frames."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

from training.campaign_compare import compare, index
from training.eval_eye_benchmark import PipelineCropAdapter, field_frames


class DetectorSize:
    def __init__(self, detector, size):
        self.detector = detector
        self.size = size

    def predict(self, image, **settings):
        settings["imgsz"] = self.size
        return self.detector.predict(image, **settings)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(out):
    import torch
    import ultralytics

    source = Path("data/field_eye_confirm_v1")
    frames = field_frames(source, birds_only=True)
    manifest = index(source/"manifest.jsonl")
    if len(frames) != 96:
        raise ValueError("confirmation set changed")
    for frame in frames:
        if digest(frame["image_path"]) != manifest[frame["image_id"]]["rendition_sha256"]:
            raise ValueError("rendition mismatch")
    files = [source/name for name in ("manifest.jsonl", "labels.jsonl", "subjects.jsonl")]
    files.extend(map(Path, ["models/bird_detect_v1.pt", "models/eye_pose_v0.pt",
                            "training/eval_eye_benchmark.py", "training/campaign_compare.py",
                            "training/resolution_probe.py"]))
    out.mkdir(parents=True, exist_ok=False)
    config = dict(hashes={str(p): digest(p) for p in files}, torch=torch.__version__,
                  ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0),
                  eye_floor=.8, detector_floor=.25, iou=.5, pose_size=640, sizes=[640, 960])
    (out/"contract.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pipeline = PipelineCropAdapter({}, 0)
    detector = pipeline.det
    timing = {}
    for size in config["sizes"]:
        folder = out/str(size)
        folder.mkdir()
        pipeline.det = DetectorSize(detector, size)
        elapsed = []
        torch.cuda.reset_peak_memory_stats()
        with (folder/"P_crop.predictions.jsonl").open("x", encoding="utf-8") as stream:
            for frame in frames:
                with Image.open(frame["image_path"]) as src:
                    im = ImageOps.exif_transpose(src).convert("RGB")
                rgb = np.asarray(im)
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = pipeline(im, rgb, frame)
                torch.cuda.synchronize()
                elapsed.append(1000*(time.perf_counter()-start))
                stream.write(json.dumps(dict(image_id=frame["image_id"], **result))+"\n")
        timing[size] = dict(median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated())
    report = dict(compare(source, out/"640", out/"960"), timing=timing)
    if any(digest(p) != config["hashes"][str(p)] for p in files):
        raise ValueError("inputs changed during run")
    (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("data").resolve()):
        parser.error("use a new directory under data/")
    run(args.out)
