#!/usr/bin/env python3
"""Local eye-labelling page for a field sample (see training/sample_field_eyes.py).

Serves index.html, the manifest, the renditions it lists and a label API on 127.0.0.1 only. Labels are kept
in <sample>/labels.jsonl (one row per image, rewritten atomically on every save). Source photos are never
touched: the page only reads the renditions the sampler wrote.

    python -m training.label_eyes.serve data/field_eye_v1 --port 8765
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".labels-", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def validate_label(row: dict, manifest: dict[str, dict]) -> str | None:
    if row.get("origin") == "ai_panel" or "evidence" in row or row.get("reviewed") is False:
        return "Machine evidence cannot be submitted as reviewed labels"
    m = manifest.get(row.get("image_id"))
    if m is None:
        return "unknown image_id"
    if row.get("rendition_sha256") != m["rendition_sha256"]:
        return "rendition hash mismatch"
    if row.get("excluded"):
        return None
    blind = m.get("kind") == "blind"
    if blind:
        birds = row.get("birds")
        if not isinstance(birds, list) or row.get("no_bird") is not (not birds):
            return "Confirm bird absence with X or draw all birds"
        if m.get("burst_id"):
            for key in ("sharpness", "keeper"):
                if row.get(key) not in ("1", "2", "3", "4", "5", "unknown", "unusable"):
                    return f"Rate {key} or mark unknown"
        ids = [b.get("id") for b in birds]
        if not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != len(ids):
            return "Give each bird a unique subject ID"
    for bird in row.get("birds", []):
        x1, y1, x2, y2 = bird.get("bbox", [0, 0, 0, 0])
        if not (0 <= x1 < x2 <= m["width"] and 0 <= y1 < y2 <= m["height"]):
            return f"bird {bird.get('id')}: bbox outside the image"
        eyes = bird.get("eyes", [])
        if len(eyes) != 2:
            return f"bird {bird.get('id')}: needs exactly two eye slots"
        if blind:
            if [e.get("side") for e in eyes] != ["left", "right"]:
                return "Label anatomical left then right"
            head = bird.get("head")
            if head is not None:
                if len(head) != 4 or not (0 <= head[0] < head[2] <= m["width"]
                                          and 0 <= head[1] < head[3] <= m["height"]):
                    return "Invalid head box"
            for eye in eyes:
                if eye.get("state") == "visible" and not (
                    0 <= eye.get("x", -1) < m["width"] and 0 <= eye.get("y", -1) < m["height"]
                ):
                    return "Eye outside rendition"
        for e in eyes:
            if e.get("state") not in ("visible", "hidden", "unresolvable", "unknown"):
                return f"bird {bird.get('id')}: eye state missing"
            if e["state"] == "visible" and not ("x" in e and "y" in e):
                return f"bird {bird.get('id')}: visible eye without a point"
    return None


def make_handler(sample: Path, manifest_rows: list[dict], review=False):
    manifest = {r["image_id"]: r for r in manifest_rows}
    labels_path = sample / ("second.jsonl" if review else "labels.jsonl")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002 - quiet; signature matches the base class
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/manifest":
                public = [{k: r[k] for k in ("image_id", "kind", "body", "year", "size_stratum", "width", "height",
                                             "rendition_sha256", "detector_boxes", "burst_id") if k in r}
                          for r in manifest_rows]
                with LOCK:
                    labels = {r["image_id"]: r for r in load_jsonl(labels_path)}
                self._json(200, {"images": public, "labels": labels})
            elif self.path.startswith("/img/"):
                m = manifest.get(self.path[len("/img/"):])
                if m is None:
                    self._json(404, {"error": "not found"})
                    return
                self._send(200, Path(m["image_path"]).read_bytes(), "image/jpeg")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/label":
                self._json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            try:
                row = json.loads(self.rfile.read(n))
            except json.JSONDecodeError:
                self._json(400, {"error": "bad json"})
                return
            try:
                err = validate_label(row, manifest)
            except (AttributeError, TypeError, ValueError, KeyError):
                err = "Malformed label"
            if err:
                self._json(400, {"error": err})
                return
            row["schema_version"] = 1
            row["reviewed"] = True
            with LOCK:
                rows = {r["image_id"]: r for r in load_jsonl(labels_path)}
                rows[row["image_id"]] = row
                order = [r["image_id"] for r in manifest_rows if r["image_id"] in rows]
                write_jsonl_atomic(labels_path, [rows[i] for i in order])
            self._json(200, {"ok": True, "labelled": len(order)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sample", help="Sample folder holding manifest.jsonl")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--second-review", action="store_true")
    a = ap.parse_args()
    sample = Path(a.sample)
    rows = load_jsonl(sample / "manifest.jsonl")
    if a.second_review:
        rows = [r for r in rows if r.get("double_review")]
    if not rows:
        raise SystemExit(f"no manifest rows in {sample}")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(sample, rows, a.second_review))
    print(f"Labelling {len(rows)} images: http://127.0.0.1:{server.server_port}/  (Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
