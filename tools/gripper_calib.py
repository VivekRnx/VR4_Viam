"""Record exact gripper-finger masks for every opening (wrist camera), for the masked policy view.

    python tools/gripper_calib.py record      # then sweep the gripper open <-> closed slowly
    python tools/gripper_calib.py build       # -> datasets/gripper/finger_masks.npz
    python tools/gripper_calib.py show        # contact sheet of the masks

Setup for `record`: keep the table under the gripper (bottom of the wrist view) CLEAR and white,
arm still. Squeeze the leader gripper slowly from fully open to fully closed and back, 2-3 times.
The camera is rigid on the arm, so a finger mask depends only on the gripper opening `pos`.
Frames are saved whenever `pos` changes by >= POS_STEP.

`build`: in each frame the fingers are the dark pixels in the bottom band (white table elsewhere).
Masks are grouped into `pos` bins and merged; finger_mask_for(pos) then picks the nearest bin.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "datasets" / "gripper"
RAW = OUT / "sweep"
POS_STEP = 8          # save a frame when the opening changed this much (range 0..850)
BIN = 20              # pos bin width for the lookup table
BAND_TOP = 0.80       # fingers only ever appear in the bottom 20% of the wrist frame
DARK = 90             # grey level below which a pixel counts as finger (table is ~200+)


async def record(seconds: float) -> None:
    from viam.components.camera import Camera
    from viam.components.gripper import Gripper

    from orchestrator.config import Settings
    from orchestrator.station import VLAStation

    RAW.mkdir(parents=True, exist_ok=True)
    st = VLAStation(Settings())
    await st.connect()
    cam = await st._from_robot(Camera, "cam")
    grip = await st._from_robot(Gripper, "gripper")
    last, n, t_end = None, len(list(RAW.glob("*.jpg"))), time.monotonic() + seconds
    print(f"recording for {seconds:.0f}s - sweep the gripper open <-> closed slowly", flush=True)
    try:
        while time.monotonic() < t_end:
            pos_r, (imgs, _) = await asyncio.gather(grip.do_command({"get": True}), cam.get_images())
            pos = float(pos_r["pos"])
            color = next(i for i in imgs if str(i.mime_type) == "image/jpeg")
            if last is None or abs(pos - last) >= POS_STEP:
                n += 1
                (RAW / f"{n:05d}_pos{pos:05.0f}.jpg").write_bytes(color.data)
                last = pos
                print(f"\r  saved {n} frames, pos {pos:5.0f}   ", end="", flush=True)
            await asyncio.sleep(0.05)
    finally:
        print()
        await st.close()


def finger_pixels(bgr: np.ndarray) -> np.ndarray:
    """Dark pixels in the bottom band, cleaned up. White table everywhere else (calibration setup)."""
    h, w = bgr.shape[:2]
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = np.zeros((h, w), np.uint8)
    top = int(h * BAND_TOP)
    m[top:] = (grey[top:] < DARK).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # keep only blobs touching the bottom edge (the fingers come in from below)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if y + bh >= h - 2 and area >= 30:
            keep[lab == i] = 1
    return keep.astype(bool)


def build() -> None:
    files = sorted(RAW.glob("*_pos*.jpg"))
    if not files:
        raise SystemExit(f"no frames in {RAW} - run `record` first")
    bins: dict[int, list[np.ndarray]] = {}
    for f in files:
        pos = float(f.stem.split("_pos")[1])
        bgr = cv2.imread(str(f))
        bins.setdefault(int(round(pos / BIN)) * BIN, []).append(finger_pixels(bgr))
    keys = sorted(bins)
    # a pixel is finger in a bin if it is finger in at least half that bin's frames (removes noise)
    masks = np.stack([np.mean(bins[k], axis=0) >= 0.5 for k in keys])
    # grow by 3 px so finger edges / motion blur are never cut off
    masks = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) for m in masks])
    np.savez_compressed(OUT / "finger_masks.npz", pos=np.array(keys, np.float32), masks=masks)
    meta = {"bins": keys, "frames": len(files), "pixels_per_bin": [int(m.sum()) for m in masks]}
    (OUT / "finger_masks.json").write_text(json.dumps(meta, indent=1))
    print(f"built {len(keys)} bins from {len(files)} frames: pos {keys[0]}..{keys[-1]} -> {OUT / 'finger_masks.npz'}")


def show() -> None:
    d = np.load(OUT / "finger_masks.npz")
    tiles = []
    for p, m in zip(d["pos"], d["masks"]):
        t = np.full((*m.shape, 3), 128, np.uint8)
        t[m] = (0, 255, 255)
        t = cv2.resize(t[int(m.shape[0] * 0.75):], (320, 60), interpolation=cv2.INTER_NEAREST)
        cv2.putText(t, f"pos {p:.0f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(t)
    cv2.imwrite(str(OUT / "finger_masks_sheet.jpg"), np.vstack(tiles))
    print(OUT / "finger_masks_sheet.jpg")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["record", "build", "show"])
    p.add_argument("--seconds", type=float, default=60)
    a = p.parse_args()
    if a.cmd == "record":
        asyncio.run(record(a.seconds))
    elif a.cmd == "build":
        build()
    else:
        show()


if __name__ == "__main__":
    main()
