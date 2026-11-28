"""Live SAM 3 segmentation of the station camera + "policy view" with distractors removed.

    python tools/sam3_live.py --target soft_ball            # wrist cam, keep only the ball
    python tools/sam3_live.py --camera overview-cam --target cap
    -> open http://localhost:8766

Left: every object SAM 3 finds, colored + labelled. Right: what a single-object policy would
see: every non-target object painted table-white. Timings per stage are shown on the frame
and printed. A few frames are saved to runs/<time>-sam3/.

Needs SAM 3 on this PC (see --sam3-python / --sam3-model, or env SAM3_PYTHON / SAM3_MODEL).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orchestrator.config import Settings  # noqa: E402
from orchestrator.runlog import RunLog  # noqa: E402
from orchestrator.station import VLAStation  # noqa: E402

DEFAULT_PY = os.getenv("SAM3_PYTHON", str(ROOT / ".venv-sam3" / "Scripts" / "python.exe"))
DEFAULT_MODEL = os.getenv("SAM3_MODEL", str(ROOT / "models" / "sam3"))

# object id -> SAM 3 phrasings, tried in order until one is confident. Short noun phrases work best.
# Several per object so it is still found rotated, flipped, folded, partly hidden or moved.
PROMPTS = {
    "soft_ball": ["black ball", "ball", "black sphere", "round black object", "stress ball"],
    "cap": ["black cap", "black hat", "baseball cap", "hat", "cap", "black visor cap", "upside down hat"],
    "tshirt": ["black t-shirt", "black shirt", "folded black cloth", "black fabric", "black clothing",
               "t-shirt"],
    "charger_box": ["small white box", "white box", "white rectangular box", "small white carton",
                    "white cuboid", "box"],
    "pouch": ["white pouch", "white bag", "white packet", "pouch with logo", "white plastic bag",
              "white envelope"],
}
COLORS = {"soft_ball": (0, 200, 255), "cap": (255, 80, 80), "tshirt": (80, 220, 80),
          "charger_box": (200, 80, 255), "pouch": (0, 140, 255)}
TABLE_FILL = (238, 238, 238)  # BGR, roughly the white table

latest: dict[str, bytes] = {}


class Sam3Worker:
    def __init__(self, python: str, model: str):
        self.proc = subprocess.Popen(
            [python, str(ROOT / "tools" / "sam3_worker.py"), "--model", model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1)
        hello = json.loads(self.proc.stdout.readline() or '{"ready": false}')
        if not hello.get("ready"):
            raise RuntimeError("SAM 3 worker failed to start")
        print(f"SAM 3 ready on {hello['device']} {hello.get('gpu', '')} (load {hello['load_s']} s)")

    def segment(self, image_path: str, objects: list, out: str, threshold: float, confident: float) -> dict:
        self.proc.stdin.write(json.dumps({"image": image_path, "objects": objects, "out": out,
                                          "threshold": threshold, "confident": confident}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self) -> None:
        self.proc.terminate()


def render(bgr: np.ndarray, labels: np.ndarray, ids: list[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    seg = bgr.copy()
    overlay = bgr.copy()
    for k, oid in enumerate(ids, start=1):
        m = labels == k
        if not m.any():
            continue
        overlay[m] = COLORS[oid]
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(seg, cnts, -1, COLORS[oid], 2)
        ys, xs = np.nonzero(m)
        cv2.putText(seg, oid, (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3)
        cv2.putText(seg, oid, (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    COLORS[oid], 1)
    seg = cv2.addWeighted(overlay, 0.35, seg, 0.65, 0)

    # policy view: paint every non-target object table-white (slightly dilated to catch edges/shadows)
    policy = bgr.copy()
    tk = ids.index(target) + 1 if target in ids else -1
    distract = ((labels > 0) & (labels != tk)).astype(np.uint8)
    if distract.any():
        distract = cv2.dilate(distract, np.ones((9, 9), np.uint8))
        if tk > 0:  # never paint over the target itself
            distract[labels == tk] = 0
        policy[distract > 0] = TABLE_FILL
    return seg, policy


def put_header(img: np.ndarray, text: str) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


async def loop(args, worker: Sam3Worker, log: RunLog) -> None:
    station = VLAStation(Settings())
    await station.connect()
    ids = list(PROMPTS)
    objects = [[i, PROMPTS[i]] for i in ids]
    tmp = Path(tempfile.mkdtemp(prefix="sam3live-"))
    n, saved = 0, 0

    async def grab():
        t = time.perf_counter()
        try:
            data, _ = await asyncio.wait_for(station.snapshot(args.camera), timeout=10)
        except Exception as e:  # station link drops: report and let the loop reconnect
            print(f"frame grab failed: {type(e).__name__}: {e}", flush=True)
            return None, 0.0
        return data, (time.perf_counter() - t) * 1000

    async def reconnect():
        nonlocal station
        try:
            await station.close()
        except Exception:
            pass
        station = VLAStation(Settings())
        await station.connect()
        print("reconnected", flush=True)

    next_frame = asyncio.create_task(grab())
    try:
        while True:
            t0 = time.perf_counter()
            data, t_grab = await next_frame
            if data is None:
                await reconnect()
                next_frame = asyncio.create_task(grab())
                continue
            next_frame = asyncio.create_task(grab())  # fetch the next frame while SAM 3 works on this one
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            img_path, out_path = str(tmp / "frame.png"), str(tmp / "labels.npy")
            cv2.imwrite(img_path, bgr)

            t1 = time.perf_counter()
            res = await asyncio.to_thread(worker.segment, img_path, objects, out_path,
                                          args.threshold, args.confident)
            t_sam = (time.perf_counter() - t1) * 1000
            if not res.get("ok"):
                print("SAM 3 error:", res.get("error"))
                continue
            labels = np.load(out_path)

            t2 = time.perf_counter()
            seg, policy = render(bgr, labels, ids, args.target)
            t_render = (time.perf_counter() - t2) * 1000
            fps = 1000 / ((time.perf_counter() - t0) * 1000)
            put_header(seg, f"SAM3 {res['ms'].get('encode', 0):.0f}+{res['ms'].get('prompts', 0):.0f} ms | "
                            f"grab {t_grab:.0f} ms | {fps:.1f} fps")
            put_header(policy, f"policy view: only '{args.target}' kept")
            both = np.hstack([seg, policy])
            ok, jpg = cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                latest["frame"] = jpg.tobytes()
                (log.dir / "latest.jpg").write_bytes(latest["frame"])
            n += 1
            found = ", ".join(f"{f['object']}({f['prompt']})={f['score']}" for f in res["found"]) or "nothing"
            missing = [i for i in ids if i not in {f["object"] for f in res["found"]}]
            print(f"#{n:4d} grab {t_grab:5.0f} | sam3 encode {res['ms'].get('encode', 0):5.0f} "
                  f"+ {res.get('tried', 0)} prompts {res['ms'].get('prompts', 0):5.0f} (call {t_sam:5.0f}) | "
                  f"{fps:4.1f} fps | {found}" + (f" | MISSING {missing}" if missing else ""), flush=True)
            if saved < args.save and n % 3 == 1:
                log.save_image(jpg.tobytes(), "image/jpeg", f"sam3-{n:04d}")
                log("sam3_frame", n=n, grab_ms=round(t_grab), sam_ms=res["ms"], found=res["found"])
                saved += 1
    finally:
        await station.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            body = (b"<!doctype html><title>SAM3 live</title><body style='margin:0;background:#111'>"
                    b"<img src='/stream.mjpg' style='width:100%;max-width:1400px;display:block;margin:auto'>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            last = None
            try:
                while True:
                    f = latest.get("frame")
                    if f is not None and f is not last:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(f)).encode() + b"\r\n\r\n" + f + b"\r\n")
                        last = f
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        else:
            self.send_error(404)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam")
    p.add_argument("--target", default="soft_ball", choices=list(PROMPTS))
    p.add_argument("--threshold", type=float, default=0.35, help="min score for a candidate mask")
    p.add_argument("--confident", type=float, default=0.75,
                   help="stop trying more phrasings for an object once one scores this high")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--save", type=int, default=6, help="how many annotated frames to save to runs/")
    p.add_argument("--sam3-python", default=DEFAULT_PY)
    p.add_argument("--sam3-model", default=DEFAULT_MODEL)
    args = p.parse_args()

    worker = Sam3Worker(args.sam3_python, args.sam3_model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"open http://localhost:{args.port}")
    log = RunLog("sam3", quiet=True)
    try:
        asyncio.run(loop(args, worker, log))
    except KeyboardInterrupt:
        pass
    finally:
        worker.close()
        log.close()
        print(f"saved frames: {log.dir}")


if __name__ == "__main__":
    main()
