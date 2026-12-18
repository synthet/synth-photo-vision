import contextlib

from PIL import Image
import pytest

from training import benchmark_open_models as bench

BOX = [10, 10, 50, 50]


@pytest.fixture
def samples(monkeypatch, tmp_path):
    """Three samples of two photos each: one bird and one bird-free. Records the order in which things happen."""
    Image.new("RGB", (100, 100)).save(tmp_path/"p.jpg")
    events = []

    def frames_of(sample):
        events.append(sample)
        return [dict(image_id=f"{sample}/{n}", image_path=tmp_path/"p.jpg", width=100, height=100, birds=birds)
                for n, birds in (("bird", [dict(bbox=BOX, eyes=[])]), ("empty", []))]

    @contextlib.contextmanager
    def runner(name, folder):
        events.append("load")
        yield lambda image, prompt, frame: [(BOX, .9)] if "bird" in frame["image_id"] else [(BOX, .3)]*(1-prompt)
    monkeypatch.setattr(bench, "frames_of", frames_of)
    monkeypatch.setattr(bench, "runner", runner)
    monkeypatch.setattr(bench, "guard", lambda: events.append("guard"))
    monkeypatch.setattr(bench, "digest", lambda path: "same")
    monkeypatch.setattr(bench, "REFERENCE", (3, 3))
    return events


def test_the_detector_must_reproduce_its_known_result_first(samples, monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match="detector first"):
        bench.run("llmdet", tmp_path)
    assert samples == []
    monkeypatch.setattr(bench, "REFERENCE", (2, 3))
    with pytest.raises(ValueError, match="finds 3 of 3"):
        bench.run("detector", tmp_path)
    assert not (tmp_path/"detector/report.json").exists()


def test_settings_are_frozen_before_the_test_samples_are_opened(samples, monkeypatch, tmp_path):
    bench.run("detector", tmp_path)
    samples.clear()
    original = bench.freeze
    monkeypatch.setattr(bench, "freeze", lambda path, value: (samples.append(path.name), original(path, value)))
    report = bench.run("llmdet", tmp_path)
    assert samples == ["guard", "contract.json", "load", bench.TUNE, "choice.json", *bench.TEST, "report.json"]
    assert report["choice"]["threshold"] == .35 and report["passed"]
    with pytest.raises(FileExistsError, match="scored once"):
        bench.run("llmdet", tmp_path)


def test_a_changed_input_stops_a_continued_run(samples, monkeypatch, tmp_path):
    bench.run("detector", tmp_path)
    (tmp_path/"detector/report.json").unlink()
    monkeypatch.setattr(bench, "digest", lambda path: "changed")
    with pytest.raises(ValueError, match="contract.json is frozen"):
        bench.run("detector", tmp_path)


def test_unreadable_reply_is_not_a_clean_photo():
    frames = [dict(image_id="a", birds=[]), dict(image_id="b", birds=[])]
    result = bench.score(frames, dict(a=dict(birds=None), b=dict(birds=[])), 0)
    assert (result["clean"], result["empty"], result["abstained"]) == (1, 2, 1)


@pytest.mark.parametrize("text, boxes", [
    ('```json\n[\n\t{"bbox_2d": [100, 200, 300, 400], "label": "bird"}\n]\n```', [([20, 20, 60, 40], 1.0)]),
    ("[]", []), ("There is no bird.", None), ('[{"bbox_2d": [300, 200, 100, 400]}]', None),
    ('[{"bbox_2d": [1, 2, 3]}]', None), ('[{"label": "bird"}]', None), ("7", None),
    ('[{"bbox_2d": ["a", 2, 3, 4]}]', None)])
def test_read_boxes(text, boxes):
    assert bench.read_boxes(text, 200, 100) == boxes


def test_slices_give_the_same_result():
    torch = pytest.importorskip("torch")

    def forward(value, shapes, shape_list, level_start, locations, weights, step):
        return locations.sum((2, 3)) * weights.sum((2, 3)).unsqueeze(-1) + value.sum()
    inputs = (torch.rand(1, 4), None, None, None, torch.rand(1, 10, 2, 3, 2), torch.rand(1, 10, 2, 3), 64)
    assert torch.equal(forward(*inputs), bench.in_slices(forward, 4)(*inputs))
