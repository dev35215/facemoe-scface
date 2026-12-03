#!/usr/bin/env python
"""Live recognition server for the web app: serves webapp/ and a small JSON API.

    python webapp/server.py            # then open http://127.0.0.1:8765/#live

Faces are found with OpenCV's YuNet detector (box + eye landmarks), aligned with
the same eye-based similarity transform used for SCface (run_stage0.align_face),
embedded by FaceMoE and matched to the enrolled watchlist by cosine similarity.
The watchlist lives in memory only; restarting the server clears it.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_stage0 import align_face  # noqa: E402  (eye-based alignment used to build SCface crops)
from src.evaluation import build_transform  # noqa: E402
from src.model_loading import build_model, fetch_checkpoint, load_backbone, resolve_device  # noqa: E402
from src.paths import get_paths  # noqa: E402

MAX_BODY = 20 * 1024 * 1024
# Open-set rejection: below this cosine a face is "Unknown". Calibrated on the Dev split
# (Stage 0): rejects 98.3% of strangers, accepts 92.7% of enrolled faces at 1.0 m (30.9% at 4.2 m).
THRESHOLD = 0.38
MAX_GALLERY = 500
YUNET = HERE.parent / "project" / "weights" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
TRANSFORM = build_transform()


def decode_image(data_url: str) -> np.ndarray:
    """data:image/...;base64,... -> RGB array. Raises ValueError on anything else."""
    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("expected a base64 data URL")
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=False)
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("not a readable image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_data_url(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def find_faces(rgb: np.ndarray, detector) -> list[dict]:
    """Every face as {box, crop}: box in source pixels, crop aligned 120x120 RGB."""
    h, w = rgb.shape[:2]
    detector.setInputSize((w, h))
    _, found = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    faces = []
    for row in (found if found is not None else []):
        x, y, bw, bh = row[:4]
        eyes = sorted([tuple(row[4:6]), tuple(row[6:8])])  # image-left eye first, as align_face expects
        faces.append(dict(box=[int(x), int(y), int(bw), int(bh)], crop=align_face(rgb, eyes)))
    if not faces and max(h, w) <= 200:
        # Already a face crop (e.g. a 120x120 SCface image): use it as is.
        faces.append(dict(box=[0, 0, w, h], crop=cv2.resize(rgb, (120, 120))))
    return faces


class Engine:
    """Holds the model, the current stage and the watchlist. One lock around all of it."""

    def __init__(self, device: str):
        self.paths = get_paths()
        self.device = resolve_device(device)
        self.checkpoints = {"stage0": fetch_checkpoint(self.paths, "tinyface")}
        s2 = self.paths.checkpoints / "stage2_seed0" / "checkpoint_gpu_0.pt"
        if s2.is_file():
            self.checkpoints["stage2"] = s2
        self.model = build_model(self.paths, self.device)
        self.stage = None
        self.gallery: list[dict] = []  # {id, name, crop, emb}
        self.next_id = 1
        self.lock = threading.Lock()
        if not YUNET.is_file():
            raise SystemExit(f"Face detector missing. Download it once (about 230 KB):\n  {YUNET_URL}\n  -> {YUNET}")
        self.detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), score_threshold=0.7)
        self.use("stage0")

    def use(self, stage: str):
        if stage not in self.checkpoints:
            raise ValueError(f"stage {stage!r} not available")
        if stage == self.stage:
            return
        load_backbone(self.model, self.checkpoints[stage], strict=True)
        self.stage = stage
        if self.gallery:  # embeddings depend on the weights: re-embed the watchlist
            embs = self.embed([g["crop"] for g in self.gallery])
            for g, e in zip(self.gallery, embs):
                g["emb"] = e

    @torch.inference_mode()
    def embed(self, crops: list[np.ndarray]) -> torch.Tensor:
        from PIL import Image
        x = torch.stack([TRANSFORM(Image.fromarray(c)) for c in crops]).to(self.device)
        out = self.model(x)
        out = out[0] if isinstance(out, (tuple, list)) else out
        return F.normalize(out.float(), dim=1).cpu()

    def status(self) -> dict:
        people = {}
        for g in self.gallery:
            p = people.setdefault(g["name"], dict(name=g["name"], ids=[], thumb=to_data_url(g["crop"])))
            p["ids"].append(g["id"])
        return dict(stage=self.stage, stages=list(self.checkpoints), device=str(self.device), threshold=THRESHOLD,
                    people=list(people.values()), images=len(self.gallery))

    def enroll(self, name: str, crops: list[np.ndarray]):
        if len(self.gallery) + len(crops) > MAX_GALLERY:
            raise ValueError(f"watchlist is limited to {MAX_GALLERY} images")
        for crop, emb in zip(crops, self.embed(crops)):
            self.gallery.append(dict(id=self.next_id, name=name, crop=crop, emb=emb))
            self.next_id += 1

    def recognize(self, rgb: np.ndarray) -> list[dict]:
        faces = find_faces(rgb, self.detector)
        if not faces:
            return []
        embs = self.embed([f["crop"] for f in faces])
        out = []
        for f, e in zip(faces, embs):
            ranked = []
            if self.gallery:
                sims = torch.stack([g["emb"] for g in self.gallery]) @ e
                best = {}  # best score per person, a person may have several photos
                for g, s in zip(self.gallery, sims.tolist()):
                    best[g["name"]] = max(best.get(g["name"], -1.0), s)
                ranked = sorted(best.items(), key=lambda kv: -kv[1])[:5]  # top-5, as in Rank-5
            out.append(dict(box=f["box"], crop=to_data_url(f["crop"]),
                            matches=[dict(name=n, score=round(s, 4)) for n, s in ranked]))
        return out


class Handler(SimpleHTTPRequestHandler):
    engine: Engine

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, fmt, *args):  # keep the console quiet except for API calls
        if self.path.startswith("/api/"):
            super().log_message(fmt, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # always serve the current page files
        super().end_headers()

    def send_json(self, code: int, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            with self.engine.lock:
                return self.send_json(200, self.engine.status())
        return super().do_GET()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BODY:
            return self.send_json(413, dict(error=f"request body must be 1 byte to {MAX_BODY // 2**20} MB"))
        try:
            req = json.loads(self.rfile.read(n))
            e = self.engine
            with e.lock:
                if self.path == "/api/stage":
                    e.use(str(req.get("stage")))
                    return self.send_json(200, e.status())
                if self.path == "/api/enroll":
                    name = str(req.get("name", "")).strip()[:60]
                    if not name:
                        raise ValueError("a name is required")
                    crops, skipped = [], 0
                    for img in req.get("images", [])[:20]:
                        faces = find_faces(decode_image(img), e.detector)
                        if faces:  # the largest face in an enrolment photo is the person
                            crops.append(max(faces, key=lambda f: f["box"][2] * f["box"][3])["crop"])
                        else:
                            skipped += 1
                    if not crops:
                        raise ValueError("no face found in the uploaded photo(s)")
                    e.enroll(name, crops)
                    return self.send_json(200, dict(e.status(), skipped=skipped))
                if self.path == "/api/enroll-scface":
                    demo = json.loads((HERE / "data" / "demo.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
                    have = {g["name"] for g in e.gallery}
                    todo = [g for g in demo["gallery"] if f"SCface {g['id']:03d}" not in have]
                    for g in todo:
                        crop = cv2.cvtColor(cv2.imread(str(HERE / g["img"])), cv2.COLOR_BGR2RGB)
                        e.enroll(f"SCface {g['id']:03d}", [crop])
                    return self.send_json(200, e.status())
                if self.path == "/api/remove":
                    e.gallery = [g for g in e.gallery if g["name"] != req.get("name")]
                    return self.send_json(200, e.status())
                if self.path == "/api/recognize":
                    if req.get("stage"):
                        e.use(str(req["stage"]))
                    return self.send_json(200, dict(stage=e.stage, threshold=THRESHOLD, faces=e.recognize(decode_image(req.get("image")))))
            return self.send_json(404, dict(error="unknown endpoint"))
        except (ValueError, KeyError, json.JSONDecodeError) as err:
            return self.send_json(400, dict(error=str(err)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    print("Loading FaceMoE ...")
    Handler.engine = Engine(args.device)
    print(f"Stages: {list(Handler.engine.checkpoints)} on {Handler.engine.device}")
    # 127.0.0.1 only: uploaded faces never leave this machine
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}/#live")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
