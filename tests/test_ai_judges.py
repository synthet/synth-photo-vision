import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import pytest

from training import ai_judges as ai
from training.machine_training import export
from training.benchmark_judges import benchmark, measure


def vote(code="123456", shift=0):
    bird = dict(box=[100+shift, 100, 600+shift, 600], head=[150, 150, 300, 300],
                left=dict(x=200+shift, y=200, state="visible"), right=dict(x=0, y=0, state="hidden"))
    return dict(code=code, presence="bird", birds=[bird], sharpness=3, keeper=5)


JUDGES = ["claude", "codex", "agy"]
ROW = dict(width=1000, height=500, burst_id="a")


def test_geometry_and_side_abstention():
    assert ai.valid_vote(vote(), "123456")
    assert not ai.valid_vote(vote(), "123457")
    assert not ai.valid_vote(vote(shift=80), "123456")
    votes = dict(claude=vote(), codex=vote(shift=2))
    result = ai.consensus(votes, JUDGES, ROW)
    assert result["birds"][0]["eyes"][0]["x"] == 201
    assert result["birds"][0]["bbox"] == [101, 50, 601, 300]
    assert result["ratings"] == dict(sharpness=3, keeper=5)
    votes["codex"]["birds"][0]["left"]["x"] = 230
    assert ai.consensus(votes, JUDGES, ROW)["birds"][0]["eyes"][0]["state"] == "unknown"


def test_no_quorum_or_duplicate_provider():
    for other in ("anthropic", "claude:acp"):
        with pytest.raises(ValueError):
            ai.roster(["claude", other])
    absent = dict(vote(), birds=[], presence="absent")
    for panel in (dict(claude=vote()), dict(claude=absent, codex=vote()),
                  dict(claude=vote(), codex=vote(shift=200))):
        assert ai.consensus(panel, JUDGES, ROW)["status"] == "abstain"
    assert ai.consensus(dict(claude=absent, codex=absent), JUDGES, ROW)["presence"] == "absent"


def test_real_swarm_validator(tmp_path):
    dist = Path("../synthet-agent-swarm/agent-orchestrator/dist").resolve()
    if not shutil.which("node") or not (dist/"services/structuredOutput.js").exists():
        pytest.skip("requires adjacent built swarm")
    check = lambda v: ai.bridge(dist, tmp_path, "codex", "validate", value=v)
    assert check(vote())["value"] == vote()
    for bad in [dict(vote(), extra=True), dict(vote(), keeper=10), dict(vote(), birds=[{}])]:
        assert check(bad)["failure"] == "schema"


def test_unattended_run_isolated_and_veto(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sample = Path("data/sample")
    (sample/"renditions").mkdir(parents=True)
    path = sample/"renditions/private.jpg"
    Image.new("RGB", (800, 400)).save(path)
    row = dict(image_id="case", width=800, height=400, kind="blind", split="train",
               image_path=str(path), rendition_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    row.update(burst_id="sequence", group_id="day")
    row.update(source_path="2024-01-04/image.nef", source_sha256="b" * 64)
    outside = dict(row, image_id="outside", image_path="must-not-open.jpg")
    ai.write_jsonl_atomic(sample/"manifest.jsonl", [row, outside])
    (sample/"labels.jsonl").write_text("protected", encoding="utf-8")
    Path("agent-orchestrator/dist").mkdir(parents=True)
    calls = []

    def simulated(dist, folder, judge, action, model=None):
        calls.append(action)
        assert {p.name for p in Path(folder).iterdir()} == {".git", "frame.jpg"}
        with Image.open(Path(folder)/"frame.jpg") as im:
            assert not im.getexif()
            if action == "authorized":
                assert im.size == (800, 496)  # No peer strip beyond the authorized range.
        return dict(value=vote())
    monkeypatch.setattr(ai, "bridge", simulated)
    monkeypatch.setattr(ai.secrets, "randbelow", lambda n: 123456)
    monkeypatch.setattr(sys, "argv", ["judges", str(sample), "--swarm", "."])
    ai.main()
    assert calls == ["probe"] * 3
    sys.argv.extend(["--authorized-export-and-cost", "--out", "data/first"])
    ai.main()
    result = json.loads(Path("data/first/pseudo.jsonl").read_text())
    assert result["origin"] == "ai_panel" and not result["reviewed"] and result["yolo_boxes"]
    assert result["ratings"] == {}
    with pytest.raises(ValueError, match="protected"):
        export(sample, Path("data/first"), Path("data/bad"), {"2024-01-04"})
    assert export(sample, Path("data/first"), Path("data/train"), set()) == 1
    target = ai.load_jsonl(Path("data/train/partial_pose.jsonl"))[0]
    assert target["reviewed"] is False
    assert target["targets"][0]["annotation_known"] == [False, True, True, False, False, False]
    assert target["targets"][0]["keypoints"][2] == [0, 0, 0]
    assert Path("data/train/labels/0.txt").read_text().strip() == result["yolo_boxes"][0]
    result["evidence"]["codex"]["packet_sha256"] = "0"*64
    ai.write_jsonl_atomic(Path("data/first/panel.jsonl"), [result])
    with pytest.raises(ValueError, match="ledger"):
        export(sample, Path("data/first"), Path("data/tampered"), set())
    assert "private.jpg" not in str(result)
    with pytest.raises(FileExistsError):
        ai.main()
    before = calls.copy()
    sys.argv.append("--resume")
    ai.main()
    assert calls == before
    assert len(ai.load_jsonl(Path("data/first/panel.jsonl"))) == 1
    sys.argv.pop()
    sys.argv[-1] = "data/second"
    sys.argv.extend(["--jev-home", "."])
    monkeypatch.setattr(ai, "jev", lambda *args: dict(support=.5))
    ai.main()
    assert json.loads(Path("data/second/panel.jsonl").read_text())["reason"] == "jev_veto"
    assert Path("data/second/pseudo.jsonl").read_bytes() == b""
    assert (sample/"labels.jsonl").read_text() == "protected"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        ai.photo(row, sample)



@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_api_with_fake_fetch(provider, tmp_path, monkeypatch):
    dist = Path("../synthet-agent-swarm/agent-orchestrator/dist").resolve()
    if not shutil.which("node") or not (dist/"services/structuredOutput.js").exists():
        pytest.skip("requires adjacent built swarm")
    mock = tmp_path / "mock.mjs"
    mock.write_text("""
import assert from 'node:assert/strict';
globalThis.fetch = async (url, opts) => {
  const body = JSON.parse(opts.body);
  const openai = url.includes("openai.com");
  const format = openai ? body.response_format.json_schema : body.output_config.format;
  assert.equal(format.schema.additionalProperties, false);
  assert.equal(body.model, 'fixture');
  assert.equal(opts.redirect, 'error');
  const items = body.messages[0].content;
  const image = openai ? items[1].image_url.url.split(',')[1] : items[0].source.data;
  assert.equal(image, 'YWJj');
  assert.ok((openai ? body.max_completion_tokens : body.max_tokens) >= 8192);
  const text = JSON.stringify({code:'123456',presence:'absent',birds:[],sharpness:0,keeper:0});
  return {ok:true, json: async () => openai
    ? {choices:[{finish_reason:'stop',message:{content:text}}]}
    : {stop_reason:'end_turn',content:[{type:'thinking',thinking:'',signature:'s'},{type:'text',text}]}};
};
""", encoding="utf-8")
    (tmp_path/"frame.jpg").write_bytes(b"abc")
    monkeypatch.setenv("NODE_OPTIONS", "--import=" + mock.as_uri())
    monkeypatch.setenv(provider.upper()+"_API_KEY", "test-only")
    result = ai.bridge(dist, tmp_path, provider, "authorized", "fixture")
    assert result["value"]["presence"] == "absent"


def test_dissent_prevents_negative_label():
    absent = dict(vote(), presence="absent", birds=[])
    panel = dict(codex=absent, claude=absent, agy=vote())
    assert ai.consensus(panel, JUDGES, ROW)["status"] == "abstain"


def test_disputed_extra_bird_is_never_background():
    panel = {j: vote() for j in JUDGES}
    panel["agy"]["birds"].append(vote()["birds"][0])
    assert ai.consensus(panel, JUDGES, ROW)["reason"] == "possible_missed_bird"


def test_machine_provenance_cannot_be_upgraded():
    from training.label_eyes.serve import validate_label
    row = dict(image_id="a", rendition_sha256="h", birds=[], origin="ai_panel", reviewed=True)
    assert validate_label(row, {"a": {"rendition_sha256": "h"}})


def test_retry_budget_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("training.judge_ledger.time.sleep", lambda _: None)
    contract = dict(max_calls=2, retries=1)
    ledger = ai.Ledger(tmp_path, contract, False)
    replies = iter([dict(failure="rate_limited"), dict(costUsd=.04)])
    assert ledger.call("f", "claude", lambda: next(replies))["costUsd"] == .04
    ledger.close()
    ledger = ai.Ledger(tmp_path, contract, True)
    assert ledger.call("f", "claude", lambda: next(replies))["costUsd"] == .04
    assert ledger.summary() == dict(calls=2, reported_usd=.04, unpriced_calls=1)
    with pytest.raises(RuntimeError, match="limit"):
        ledger.call("f", "codex", lambda: next(replies))
    ledger.close()


def test_uncertain_charge_is_never_reissued(tmp_path):
    ledger = ai.Ledger(tmp_path, dict(max_calls=3, retries=1), False)
    with pytest.raises(ValueError, match="string"):
        ledger.call(1, "codex", lambda: {})
    with pytest.raises(ZeroDivisionError):
        ledger.call("f", "claude", lambda: 1/0)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        ledger.call("f", "claude", lambda: {})
    ledger.close()


def test_benchmark_includes_abstentions_in_recall():
    bird = dict(bbox=[1, 2, 100, 200], eyes=[dict(x=50, y=60, state="visible")])
    frames = [dict(image_id=i, birds=[bird]) for i in range(2)]
    result = measure(frames, {0: dict(status="pseudo", birds=[bird]), 1: dict(status="abstain")})
    assert result["bird_recall"] == result["pck05"] == result["abstention_rate"] == .5
    assert result["eye_precision"] == result["bird_precision"] == 1


def batch_run(tmp_path, monkeypatch, reply, evaluation=False):
    """Four one-bird frames and three fake judges. reply(call number) supplies each answer."""
    monkeypatch.chdir(tmp_path)
    sample = Path("data/field_eye_v1" if evaluation else "data/sample")
    (sample/"renditions").mkdir(parents=True)
    Path("agent-orchestrator/dist").mkdir(parents=True)
    rows, labels = [], []
    for i in range(4):
        path = sample/f"renditions/{i}.jpg"
        Image.new("RGB", (800, 400), (60*i, 0, 0)).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(dict(image_id=f"f{i}", width=800, height=400, kind="bird" if evaluation else "blind",
                         split="train", image_path=str(path), rendition_sha256=digest, group_id=f"day{i}",
                         source_path=f"2024-01-0{i+1}/image.nef", source_sha256=str(i)*64))
        labels.append(dict(image_id=f"f{i}", rendition_sha256=digest, reviewed=True, birds=[
            dict(id="one", bbox=[80, 40, 480, 240], eyes=[dict(state="visible", x=160, y=80), dict(state="hidden")])]))
    ai.write_jsonl_atomic(sample/"manifest.jsonl", rows)
    ai.write_jsonl_atomic(sample/"labels.jsonl", labels)
    ai.write_jsonl_atomic(sample/"subjects.jsonl", [dict(image_id=r["image_id"], bird_index=0, subject="bird") for r in rows])
    calls = []

    def simulated(*args, **kwargs):
        calls.append(args[2])
        return reply(len(calls))
    monkeypatch.setattr(ai, "bridge", simulated)
    monkeypatch.setattr(ai.secrets, "randbelow", lambda n: 123456)
    argv = ["judges", str(sample), "--swarm", ".", "--limit", "4", "--retries", "1",
            "--authorized-export-and-cost", "--out", "data/panel"]
    monkeypatch.setattr(sys, "argv", argv + ["--benchmark"] * evaluation)
    return sample, Path("data/panel"), calls


@pytest.mark.parametrize("evaluation", [True, False])
def test_interrupted_call_is_not_repeated_and_run_completes(tmp_path, monkeypatch, evaluation):
    def reply(number):
        if number == 5:
            raise KeyboardInterrupt
        return dict(value=vote())
    sample, panel, calls = batch_run(tmp_path, monkeypatch, reply, evaluation)
    with pytest.raises(KeyboardInterrupt):
        ai.main()
    sys.argv.append("--resume")
    ai.main()
    assert calls == JUDGES * 4
    reports = ai.load_jsonl(panel/"panel.jsonl")
    assert [r["status"] for r in reports] == ["pseudo"] * 4
    assert reports[1]["evidence"]["codex"] == dict(failure="unconfirmed")
    assert json.loads((panel/"usage.json").read_text())["calls"] == 12
    if evaluation:
        assert benchmark(sample, panel)["bird_recall"] == 1
    else:
        assert export(sample, panel, Path("data/train"), set()) == 4


def test_frame_without_votes_abstains_and_batch_continues(tmp_path, monkeypatch):
    silent = dict(failure="access_or_geometry")
    _, panel, calls = batch_run(tmp_path, monkeypatch, lambda n: silent if 4 <= n <= 6 else dict(value=vote()))
    ai.main()
    assert len(calls) == 12
    assert [r["status"] for r in ai.load_jsonl(panel/"panel.jsonl")] == ["pseudo", "abstain", "pseudo", "pseudo"]


def test_outage_stops_the_batch_and_resume_moves_past_it(tmp_path, monkeypatch):
    silent = dict(failure="harness_failed")
    _, panel, calls = batch_run(tmp_path, monkeypatch, lambda n: silent if n <= 9 else dict(value=vote()))
    with pytest.raises(SystemExit, match="claude failed on 3 frames in a row"):
        ai.main()
    assert len(calls) == 9
    sys.argv.append("--resume")
    ai.main()
    assert len(calls) == 12
    assert [r["status"] for r in ai.load_jsonl(panel/"panel.jsonl")] == ["abstain"] * 3 + ["pseudo"]


def test_only_the_runner_closes_an_open_call(tmp_path):
    contract = dict(max_calls=3, retries=1)
    ledger = ai.Ledger(tmp_path, contract, False)
    with pytest.raises(ZeroDivisionError):
        ledger.call("f", "claude", lambda: 1/0)
    ledger.close()
    ledger = ai.Ledger(tmp_path, contract, True)
    with pytest.raises(ValueError, match="unfinished"):
        ledger.verify("f", {})
    ledger.settle()
    assert ledger.call("f", "claude", lambda: pytest.fail("sent twice")) == dict(failure="unconfirmed")
    assert ledger.summary()["calls"] == 1
    ledger.close()


def test_one_broken_judge_stops_the_batch(tmp_path, monkeypatch):
    broken = dict(failure="harness_unavailable")
    _, panel, calls = batch_run(tmp_path, monkeypatch, lambda n: broken if n % 3 == 2 else dict(value=vote()))
    with pytest.raises(SystemExit, match="codex failed on 3 frames in a row"):
        ai.main()
    assert len(calls) == 9
    assert [r["status"] for r in ai.load_jsonl(panel/"panel.jsonl")] == ["pseudo"] * 3
    sys.argv.append("--resume")
    ai.main()
    assert len(calls) == 12


def test_scattered_failures_do_not_stop_the_batch(tmp_path, monkeypatch):
    broken = dict(failure="timeout")
    _, panel, calls = batch_run(tmp_path, monkeypatch, lambda n: broken if n in (2, 5, 11) else dict(value=vote()))
    ai.main()
    assert len(calls) == 12
    assert len(ai.load_jsonl(panel/"panel.jsonl")) == 4


@pytest.mark.parametrize("live", [True, False])
def test_judges_run_in_their_own_git_folder(tmp_path, monkeypatch, live):
    """codex exec refuses a folder that is not inside a git repository."""
    roots = []

    def simulated(dist, folder, *args, **kwargs):
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=folder, capture_output=True, text=True)
        roots.append(top.returncode == 0 and Path(top.stdout.strip()).samefile(folder))
        return dict(value=vote())
    batch_run(tmp_path, monkeypatch, None)
    monkeypatch.setattr(ai, "bridge", simulated)
    if not live:
        sys.argv.remove("--authorized-export-and-cost")
    ai.main()
    assert roots and all(roots)


VALID = json.dumps(vote())


@pytest.mark.skipif(not shutil.which("node"), reason="requires node")
@pytest.mark.parametrize("reply,accepted", [
    (VALID, True),
    (f"```json\n{VALID}\n```\n", True),
    (f"```\n{VALID}\n```", True),
    (f"Here is the answer:\n```json\n{VALID}\n```", False),
    (f"```json\n{VALID}\n```\n```json\n{VALID}\n```", False),
    ('```json\n{"presence": "maybe"}\n```', False),
])
def test_cli_reply_in_one_code_block_is_accepted(tmp_path, monkeypatch, reply, accepted):
    """A stand-in swarm returns the reply text and reports the time limit it was given."""
    dist = tmp_path/"dist"
    (dist/"services").mkdir(parents=True)
    (dist/"tools").mkdir()
    (dist/"package.json").write_text('{"type":"module"}')
    (dist/"services/structuredOutput.js").write_text("""
export const validatePortableSchema = () => [], providerSchema = s => s, schemaHash = () => "d";
export const validateAgainst = (schema, v) => schema.properties.presence.enum.includes(v.presence) ? [] : ["presence"];
""")
    (dist/"tools/swarmRun.js").write_text("""
export const swarmRunInputSchema = {parse: x => x};
export const swarmRunRequest = async r => ({ok: true, reply: %s,
  harnesses: [{id: r.harnesses[0], transport: r.transport, ok: true, costUsd: r.timeoutMs / 1000}]});
""" % json.dumps(reply))
    limits = []
    real = subprocess.run
    monkeypatch.setattr(ai.subprocess, "run", lambda *a, **k: limits.append(k["timeout"]) or real(*a, **k))
    result = ai.bridge(dist, tmp_path, "claude", "authorized")
    assert result.get("value") == (vote() if accepted else None)
    assert ("failure" in result) is not accepted
    assert result["costUsd"] == 240 < limits[0]
