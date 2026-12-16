"""Compare a complete historical panel against reviewed birds, including abstentions."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from training.eval_eye_benchmark import field_frames, match_eyes
from training.eval_field import _match
from training.label_eyes.serve import load_jsonl


def measure(frames, results):
    tp = predicted = actual = located = visible = proposed = abstained = 0
    errors = []
    for truth in frames:
        result = results[truth["image_id"]]
        birds = truth["birds"]
        if result["status"] == "abstain":
            abstained += 1
            guesses = []
        else:
            guesses = result["birds"]
        # Consensus boxes are unranked. Equal priorities keep the original order.
        matches = _match([dict(b, confidence=1) for b in guesses], birds, .5)
        tp += len(matches)
        predicted += len(guesses)
        actual += len(birds)

        def points(b):
            return [(e["x"], e["y"]) for e in b["eyes"] if e["state"] == "visible"]

        visible += sum(len(points(b)) for b in birds)
        proposed += sum(len(points(b)) for b in guesses)
        for guess, target in matches.items():
            bird = birds[target]
            box = bird["bbox"]
            for _, _, distance in match_eyes(points(bird), points(guesses[guess])):
                error = distance / math.dist(box[:2], box[2:])
                errors.append(error)
                located += int(error <= .05)

    def fraction(n, d):
        return n / d if d else None

    return dict(frames=len(frames), abstained=abstained, abstention_rate=fraction(abstained, len(frames)),
                birds=actual, proposed_birds=predicted, bird_precision=fraction(tp, predicted),
                bird_recall=fraction(tp, actual), visible_eyes=visible, proposed_eyes=proposed,
                eye_precision=fraction(located, proposed), pck05=fraction(located, visible),
                median_eye_error_fraction=statistics.median(errors) if errors else None)


def benchmark(sample, folder):
    config = json.loads((folder/"contract.json").read_bytes())
    manifest = sample/"manifest.jsonl"
    if config.get("benchmark") is not True or hashlib.sha256(manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("expected a matching benchmark contract")
    start = config["start"]
    batch = load_jsonl(manifest)[start:start+config["limit"]]
    rows = load_jsonl(folder/"panel.jsonl")
    expected = [(r["image_id"], r["rendition_sha256"]) for r in batch]
    if not rows or [(r["image_id"], r["rendition_sha256"]) for r in rows] != expected:
        raise ValueError("incomplete or mismatched benchmark")
    panel = {r["image_id"]: r for r in rows}
    frames = [f for f in field_frames(sample, birds_only=True) if f["image_id"] in panel]
    return dict(measure(frames, panel), excluded_from_bird_review=len(panel)-len(frames))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("folder", type=Path)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
