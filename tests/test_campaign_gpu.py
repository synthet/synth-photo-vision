"""Exercise both fleet models using the local CUB bird15 fixtures, when available."""
from pathlib import Path

import pytest


@pytest.mark.gpu
def test_campaign_crop_inference():
    import torch
    from PIL import Image
    from training.eval_eye_benchmark import PipelineCropAdapter

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not all(Path("models", p).is_file() for p in ("bird_detect_v1.pt", "eye_pose_v0.pt")):
        pytest.skip("missing fleet weights")
    images = sorted(Path("data/cub_bird15/images/val").glob("*.jpg"))
    if not images:
        pytest.skip("no CUB bird15 validation images")
    adapter = PipelineCropAdapter({}, 0)
    for path in images[:5]:
        with Image.open(path) as source:
            image = source.convert("RGB")
        detections = adapter(image, None, {})["detections"]
        eyes = [eye for det in detections for eye in det["eyes"]]
        if eyes:
            assert all(0 <= e["confidence"] <= 1 for e in eyes)
            assert all(0 <= e["x"] <= image.width and 0 <= e["y"] <= image.height for e in eyes)
            return
    pytest.fail("no crop produced eye keypoints on the five CUB fixtures")
