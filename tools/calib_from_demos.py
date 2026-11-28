"""Wrist-camera -> table calibration from the recorded demos (no arm motion needed).

    python tools/calib_from_demos.py [round dirs...]        (default: every datasets/train/*/ with episodes)

Every demo starts at the home pose with the object in view, and ends with the gripper closed ON the
object. So each demo gives one correspondence:
    object's mask centre in the HOME view (pixel)   <->   gripper tip (x, y) at the moment it closed
                                                           (forward kinematics of the recorded joints)
A RANSAC homography over all demos maps any home-view pixel to a table point (mm, robot base frame).
Accuracy is limited by where people grabbed (rim vs centre) - expect ~1-3 cm. Output: config/home_calib.yaml
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from viewer import GRIPPER_OFFSET_Z, URDF, Robot  # noqa: E402

HOME = np.array(yaml.safe_load((ROOT / "config" / "poses.yaml").read_text())["home"], float)
BG = 128


def mask_centre(img: np.ndarray) -> tuple[float, float] | None:
    """Centre of the non-grey (object) pixels, ignoring the finger tips at the bottom."""
    diff = np.abs(img.astype(int) - BG).max(axis=2) > 18
    diff[430:, :] = False
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    if diff.sum() < 200:
        return None
    ys, xs = np.nonzero(diff)
    return float(xs.mean()), float(ys.mean())


def main() -> None:
    dirs = [Path(d) for d in sys.argv[1:]] or [d for d in (ROOT / "datasets" / "train").iterdir()
                                              if (d / "episodes").exists()]
    robot = Robot(URDF)
    tip_link = robot.joints[-1]["child"]
    pairs, seen = [], set()
    for d in dirs:
        tab_file = d / "tabular_data_raw.parquet" if (d / "tabular_data_raw.parquet").exists() else d / "tabular_data.parquet"
        if not tab_file.exists():
            continue
        tab = pq.read_table(tab_file).to_pylist()
        for ep in sorted((d / "episodes").iterdir()):
            if ep.name in seen or not (ep / "masks.json").exists():
                continue
            rows = sorted((r for r in tab if r["sequence_id"] == ep.name), key=lambda r: r["timestamp"])
            arm = [json.loads(r["payload"])["positions"]["values"] for r in rows if r["component_name"] == "arm"]
            grip = [float(json.loads(r["payload"])["docommand_output"]["pos"]) for r in rows
                    if r["component_name"] == "gripper"]
            if not arm or not grip:
                continue
            if np.abs(np.array(arm[0]) - HOME).max() > 3.0:
                print(f"  skip {ep.name[:8]}: does not start at home")
                continue
            close = next((i for i, g in enumerate(grip) if g < 0.5 * grip[0]), None)
            if close is None:
                continue
            frames = sorted((ep / "masked").iterdir())
            c = mask_centre(cv2.imread(str(frames[0])))
            if c is None:
                continue
            T = robot.fk(arm[min(close, len(arm) - 1)])[tip_link]
            tip = (T @ np.array([0, 0, GRIPPER_OFFSET_Z, 1.0]))[:3]
            target = json.loads((ep / "masks.json").read_text())["target"]
            pairs.append((c, tip, target, ep.name[:8]))
            seen.add(ep.name)
    print(f"{len(pairs)} demos with a home start and a grasp")
    if len(pairs) < 6:
        sys.exit("not enough demos")
    px = np.array([p[0] for p in pairs], np.float32)
    xy = np.array([p[1][:2] for p in pairs], np.float32)
    H, inl = cv2.findHomography(px, xy, cv2.RANSAC, 30.0)
    pred = cv2.perspectiveTransform(px[None], H)[0]
    err = np.linalg.norm(pred - xy, axis=1)
    inl = inl.ravel().astype(bool)
    for (c, tip, tgt, name), e, ok in zip(pairs, err, inl):
        print(f"  {name} {tgt:12s} pixel ({c[0]:5.0f},{c[1]:5.0f}) -> grasp ({tip[0]:6.0f},{tip[1]:6.0f},{tip[2]:5.0f}) mm"
              f"  error {e:5.1f} mm {'' if ok else '(outlier)'}")
    print(f"inliers {inl.sum()}/{len(pairs)} | median error {np.median(err[inl]):.1f} mm, max {err[inl].max():.1f} mm")
    out = ROOT / "config" / "home_calib.yaml"
    out.write_text(yaml.safe_dump({
        "note": "home-pose wrist camera pixel (640x480) -> table x,y mm (robot base frame); tools/calib_from_demos.py",
        "homography": H.tolist(), "inliers": int(inl.sum()), "median_error_mm": float(np.median(err[inl])),
        "grasp_z_mm_by_object": {t: float(np.median([p[1][2] for p, ok in zip(pairs, inl) if ok and p[2] == t]))
                                 for t in {p[2] for p in pairs}}}))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
