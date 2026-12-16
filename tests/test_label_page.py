"""Run the label page's own script against a stub DOM. No browser or server."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from training.label_eyes.serve import validate_label

PAGE = Path(__file__).resolve().parents[1] / "training/label_eyes/index.html"
STUB = """
const on = {}, posts = [];
const stub = new Proxy(function () {}, {
  get: (t, k) => k === Symbol.toPrimitive ? () => 0 : stub, set: () => true, apply: () => stub});
const element = new Proxy({}, {set: () => true, get: (t, k) =>
  k === "addEventListener" ? (name, fn) => { on[name] = fn; } :
  k === "getBoundingClientRect" ? () => ({left: 0, top: 0}) : stub});
globalThis.document = {getElementById: () => element, documentElement: {}, createElement: () => element};
globalThis.window = element;
globalThis.getComputedStyle = () => stub;
globalThis.Image = class { complete = true; width = 100; height = 50; };
const frame = {image_id: "a", rendition_sha256: "h", kind: "blind", width: 100, height: 50, detector_boxes: []};
globalThis.fetch = async (url, options) => {
  if (options) posts.push(JSON.parse(options.body));
  return {ok: true, json: async () => options ? {labelled: 1} : {images: [frame], labels: {}}};
};
"""
ACTIONS = """
await new Promise(done => setTimeout(done));
const key = k => on.keydown({key: k, target: {}, preventDefault() {}});
const drag = (x0, y0, x1, y1) => {
  on.mousedown({button: 0, clientX: x0, clientY: y0});
  on.mousemove({clientX: x1, clientY: y1});
  on.mouseup();
};
for (const x of [5, 50]) { key("b"); drag(x, 5, x + 40, 45); key("h"); key("h"); }
sel = 0; key("delete");
key("b"); drag(5, 5, 45, 45); key("h"); key("h");
key("j"); drag(20, 20, 150, -10);
const clamped = [...state.birds[sel].head];
key("j"); drag(120, 60, 150, 90);
await save(false);
console.log(JSON.stringify({clamped, row: posts[0]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="requires node")
def test_edge_head_box_and_redrawn_bird_can_be_saved(tmp_path):
    script = re.search(r"<script>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S).group(1)
    path = tmp_path / "page.mjs"
    path.write_text(STUB + script + ACTIONS, encoding="utf-8")
    proc = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    row = result["row"]
    ids = [b["id"] for b in row["birds"]]
    assert len(ids) == len(set(ids)) == 2
    assert result["clamped"] == row["birds"][1]["head"] == [20, 0, 100, 20]
    manifest = {"a": dict(rendition_sha256="h", kind="blind", width=100, height=50)}
    assert validate_label(row, manifest) is None
