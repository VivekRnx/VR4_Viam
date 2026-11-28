"""Collect camera frames for the fast object-segmentation model.

    python tools/collect_frames.py --session s01_singles
    python tools/collect_frames.py --session s05_clutter --cams cam overview-cam --fps 3

Saves JPEGs to datasets/seg/raw/<session>/<camera>/<n>.jpg. A frame is only kept when the
picture actually changed (mean pixel difference vs the last kept frame), so a static scene
doesn't fill the dataset with copies. Ctrl-C to stop; run again with a new --session for the
next scenario (sessions are what we hold out for validation, so keep them meaningful).
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orchestrator.config import Settings  # noqa: E402
from orchestrator.station import VLAStation  # noqa: E402

DATA = ROOT / "datasets" / "seg" / "raw"


def changed(a: np.ndarray | None, b: np.ndarray, min_diff: float) -> bool:
    if a is None:
        return True
    small_a = cv2.resize(a, (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
    small_b = cv2.resize(b, (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.abs(small_a - small_b).mean()) >= min_diff


async def main_async(args) -> None:
    out = {cam: DATA / args.session / cam for cam in args.cams}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    counts = {cam: len(list(d.glob("*.jpg"))) for cam, d in out.items()}
    last: dict[str, np.ndarray | None] = {cam: None for cam in args.cams}

    station = VLAStation(Settings())
    await station.connect()
    print(f"recording session '{args.session}' from {args.cams} - Ctrl-C to stop", flush=True)
    period = 1.0 / args.fps
    try:
        while True:
            t0 = time.perf_counter()
            for cam in args.cams:
                try:
                    data, _ = await asyncio.wait_for(station.snapshot(cam), timeout=5)
                except Exception as e:
                    print(f"{cam}: grab failed ({type(e).__name__}), retrying", flush=True)
                    continue
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None or not changed(last[cam], img, args.min_diff):
                    continue
                counts[cam] += 1
                cv2.imwrite(str(out[cam] / f"{counts[cam]:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                last[cam] = img
            total = sum(counts.values())
            print(f"\r  saved: " + "  ".join(f"{c}={n}" for c, n in counts.items()) + f"  (total {total})   ",
                  end="", flush=True)
            await asyncio.sleep(max(0.0, period - (time.perf_counter() - t0)))
    finally:
        print()
        await station.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True, help="scenario name, e.g. s01_singles")
    p.add_argument("--cams", nargs="+", default=["cam", "overview-cam"])
    p.add_argument("--fps", type=float, default=2.0, help="how often to try a frame (per camera)")
    p.add_argument("--min-diff", type=float, default=4.0, help="min mean pixel change to keep a frame")
    args = p.parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
