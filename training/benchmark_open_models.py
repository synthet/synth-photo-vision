"""Test open local models as bird judges on the labelled field samples. No photo leaves this PC.

    python -m training.benchmark_open_models detector data/open_model_bench
    python -m training.benchmark_open_models llmdet data/open_model_bench

Run "detector" first: it must find the birds the current fleet detector is known to find, which proves that the samples
and the scoring are right. Each model then picks its prompt and score threshold on the calibration sample. The choice is
saved in choice.json before the other two samples are opened, and report.json is written once. Repeat a command to
continue an interrupted run. Weights live under data/open_models, and every model runs under training.memory_guard.
"""
import argparse
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from training.benchmark_judges import measure
from training.eval_eye_benchmark import field_frames
from training.label_eyes.serve import load_jsonl
from training.memory_guard import cap_torch, guard

TUNE = "field_eye_calib_v1"
TEST = ("field_eye_confirm_v1", "field_eye_v1")
REFERENCE = (136, 193)  # birds the fleet detector finds, and all birds, over the three samples
PASS = dict(bird_precision=.95, bird_recall=.90, clean_empty=.95)
HOME = Path("data/open_models")
LLAMA = HOME/"llama_b13394/llama-server.exe"
GROUNDING = [["bird"], ["bird", "mammal", "insect", "person", "plant", "rock"]]
LOCATE = 'Locate every bird. Output JSON: [{"bbox_2d":[x1,y1,x2,y2],"label":"bird"}]. If none, output [].'
VISION = [LOCATE, "Many of these photos show no bird at all: only plants, water, insects, mammals or empty branches. "
          "Report a bird only when you can see its shape. Small and partly hidden birds count. " + LOCATE]
MODELS = dict(detector=[], llmdet=["llmdet_large/model.safetensors"], mm_gdino=["mm_gdino_large/model.safetensors"],
              qwen35=["qwen35_9b/Qwen3.5-9B-Q4_K_M.gguf", "qwen35_9b/mmproj-F16.gguf"],
              qwen3vl=["qwen3vl_8b/Qwen3VL-8B-Instruct-Q4_K_M.gguf", "qwen3vl_8b/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"])


@contextlib.contextmanager
def fleet():
    import numpy as np
    from training.eval_eye_benchmark import PipelineCropAdapter

    cap_torch()
    pipeline = PipelineCropAdapter({}, 0)

    def predict(image, prompt, frame):
        return [(d["bbox"], d["confidence"]) for d in pipeline(image, np.asarray(image), frame)["detections"]]
    yield predict


def in_slices(forward, size=4096):
    """The same attention, computed for a few queries at a time. All at once needs more memory than the GPU has."""
    import torch

    def sliced(value, shapes, shape_list, level_start, locations, weights, step):
        return torch.cat([forward(value, shapes, shape_list, level_start, part, weight, step)
                          for part, weight in zip(locations.split(size, 1), weights.split(size, 1))], 1)
    return sliced


@contextlib.contextmanager
def grounding(weights):
    import torch
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    cap_torch()
    folder = weights[0].parent
    processor = AutoProcessor.from_pretrained(folder)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(folder, use_kernels=False).cuda().eval()
    attention = [m for m in model.modules() if type(m).__name__ == "MultiScaleDeformableAttention"]
    if not attention:
        raise RuntimeError("the attention layers have another name in this transformers version")
    for module in attention:
        module.forward = in_slices(module.forward)

    def predict(image, prompt, frame):
        inputs = processor(images=image, text=[GROUNDING[prompt]], return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            outputs = model(**inputs)
        found = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=.1, text_threshold=.1, target_sizes=[(image.height, image.width)])[0]
        mine = [i for i, label in enumerate(found["text_labels"]) if label.split()[:1] == ["bird"]]
        boxes, scores = found["boxes"][mine].float().cpu(), found["scores"][mine].float().cpu()
        return [(boxes[i].tolist(), scores[i].item()) for i in nms(boxes, scores, .7).tolist()]
    yield predict


def read_boxes(text, width, height):
    """Boxes from a reply such as [{"bbox_2d": [x1, y1, x2, y2], "label": "bird"}] in thousandths of the photo."""
    try:
        boxes = [b["bbox_2d"] for b in json.loads(re.sub(r"^```(json)?|```$", "", text.strip()))]
        if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000) for b in boxes):
            return None
    except (ValueError, TypeError, KeyError):
        return None
    return [([b[0]*width/1000, b[1]*height/1000, b[2]*width/1000, b[3]*height/1000], 1.0) for b in boxes]


@contextlib.contextmanager
def vision(weights, log):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with log.open("ab") as stream:
        server = subprocess.Popen([str(LLAMA), "-m", str(weights[0]), "--mmproj", str(weights[1]), "--host",
                                   "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", "6144", "-np", "1",
                                   "--no-webui", "--cache-ram", "0"], stdout=stream, stderr=stream)

    def predict(image, prompt, frame):
        small = ImageOps.contain(image, (1536, 1536)) if max(image.size) > 1536 else image
        data = io.BytesIO()
        small.save(data, "JPEG", quality=95)
        photo = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()
        body = dict(temperature=0, seed=42, max_tokens=700, chat_template_kwargs=dict(enable_thinking=False),
                    messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=photo)),
                                                         dict(type="text", text=VISION[prompt])])])
        request = Request(url+"/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as reply:
            return read_boxes(json.load(reply)["choices"][0]["message"]["content"], image.width, image.height)
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError(f"llama-server stopped while loading; see {log}")
            with contextlib.suppress(OSError), urlopen(url+"/health", timeout=5) as reply:
                if reply.status == 200:
                    break
            time.sleep(1)
        else:
            raise RuntimeError(f"llama-server did not start; see {log}")
        yield predict
    finally:
        server.terminate()
        server.wait()


def runner(name, folder):
    weights = [HOME/f for f in MODELS[name]]
    if name == "detector":
        return fleet()
    return vision(weights, folder/"server.log") if name.startswith("qwen") else grounding(weights)


def score(frames, rows, threshold):
    """Birds found, boxes right, and bird-free photos reported bird-free. An unreadable reply is never clean."""
    results = {k: dict(status="abstain" if r["birds"] is None else "pseudo", birds=[
        dict(bbox=box, eyes=[]) for box, confidence in r["birds"] or [] if confidence >= threshold])
        for k, r in rows.items()}
    empty = [results[f["image_id"]] for f in frames if not f["birds"]]
    clean = sum(r["status"] == "pseudo" and not r["birds"] for r in empty)
    found = measure(frames, results)
    keep = ("frames", "abstained", "birds", "proposed_birds", "bird_precision", "bird_recall")
    return dict({k: found[k] for k in keep}, found=round((found["bird_recall"] or 0)*found["birds"]),
                empty=len(empty), clean=clean, clean_empty=clean/len(empty) if empty else None)


def margin(metrics):
    """Distance to the pass mark on the weakest measure. Zero or more passes."""
    return min((metrics[k] or 0) - v for k, v in PASS.items())


def frames_of(sample):
    return [dict(f, image_id=f"{sample}/{f['image_id']}") for f in field_frames(Path("data")/sample, birds_only=True)]


def predict_all(predict, prompt, frames, path):
    done = {r["image_id"]: r for r in load_jsonl(path)} if path.is_file() else {}
    with path.open("a", encoding="utf-8") as stream:
        for frame in frames:
            if frame["image_id"] in done:
                continue
            with Image.open(frame["image_path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            start = time.perf_counter()
            birds = predict(image, prompt, frame)
            row = dict(image_id=frame["image_id"], birds=birds, seconds=round(time.perf_counter()-start, 3))
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            done[frame["image_id"]] = row
    return done


def freeze(path, value):
    """Write the file once. A later run must arrive at the same content."""
    text = json.dumps(value, indent=2)
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != text:
        raise ValueError(f"{path.name} is frozen and no longer matches; use a new output folder")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(name, out):
    folder = out/name
    if (folder/"report.json").exists():
        raise FileExistsError("already scored; the test samples are scored once per model")
    if name != "detector" and not (out/"detector/report.json").exists():
        raise FileNotFoundError("run the detector first; it checks the samples and the scoring")
    guard()
    folder.mkdir(parents=True, exist_ok=True)
    prompts = ["none"] if name == "detector" else VISION if name.startswith("qwen") else GROUNDING
    files = [HOME/f for f in MODELS[name]] or ["models/bird_detect_v1.pt"]
    files += [f"data/{s}/{f}.jsonl" for s in (TUNE, *TEST) for f in ("manifest", "labels", "subjects")]
    freeze(folder/"contract.json", dict(model=name, prompts=prompts, pass_mark=PASS, script=digest(__file__),
                                        files={Path(f).as_posix(): digest(f) for f in files}))
    grid = [.25] if name == "detector" else [0] if name.startswith("qwen") else [t/100 for t in range(10, 95, 5)]
    with runner(name, folder) as predict:
        tune = frames_of(TUNE)
        options = []
        for prompt in range(len(prompts)):
            tuned = predict_all(predict, prompt, tune, folder/f"tune_{prompt}.jsonl")
            options += [dict(prompt=prompt, threshold=t, metrics=score(tune, tuned, t)) for t in grid]
        choice = max(options, key=lambda o: margin(o["metrics"]))
        freeze(folder/"choice.json", choice)
        frames, rows, samples = [], {}, {}
        for sample in TEST:
            part = frames_of(sample)
            found = predict_all(predict, choice["prompt"], part, folder/f"{sample}.jsonl")
            samples[sample] = score(part, found, choice["threshold"])
            frames += part
            rows.update(found)
    if name == "detector":
        every = score(tune+frames, {**tuned, **rows}, .25)
        if (every["found"], every["birds"]) != REFERENCE:
            raise ValueError(f"the detector finds {every['found']} of {every['birds']} birds, expected {REFERENCE}")
    total = score(frames, rows, choice["threshold"])
    seconds = sorted(r["seconds"] for r in rows.values())
    report = dict(model=name, choice=choice, test=total, passed=margin(total) >= 0, samples=samples,
                  median_seconds=seconds[len(seconds)//2])
    freeze(folder/"report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("data").resolve()):
        parser.error("output must be under data/")
    print(json.dumps(run(args.model, args.out), indent=2))
