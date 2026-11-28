"""Mask a recorded episode with SAM 3 VIDEO tracking (text prompt once, masks propagated by memory).

Run with the SAM 3 python (CUDA), after tools/fetch_episode.py:
    "<sam3 venv>/python.exe" tools/sam3_video_episode.py datasets/episodes/<session> [--target soft_ball]

Outputs in the episode folder:
    masked/*.jpg      policy view per frame: grey except the target object + gripper fingers
    review.mp4        original | tracked mask overlay | policy view   (10 fps)
    masks.json        per frame: tracked score, mask area, gripper pos (for spotting tracking loss)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sam3_station import BG_GREY, COLORS, PROMPTS, finger_mask  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
# SAM 3 weights are local and excluded from Git.
DEFAULT_MODEL = os.getenv("SAM3_MODEL", str(_REPO / "models" / "sam3"))
TASK_TO_TARGET = {"ball": "soft_ball", "box": "charger_box", "pouch": "pouch", "shirt": "tshirt",
                  "t-shirt": "tshirt", "cap": "cap", "hat": "cap"}


def target_from_tasks(tasks: list[str]) -> str:
    for t in tasks:
        for word, oid in TASK_TO_TARGET.items():
            if word in t.lower():
                return oid
    raise SystemExit(f"can't infer target from tasks {tasks}; pass --target")


def fill_holes(m: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """Holes SAM 3 leaves in the object (e.g. a label/sticker on the cap):
    - fully enclosed by the object -> always filled;
    - open to the frame edge (object cut off by the image border) -> filled when small (< 25% of the
      object) and the previous frame's mask already covered most of it (>= 60%), i.e. it was part of
      the object a moment ago;
    - or a small notch (< 8% of the object) wrapped by the object: its frame-edge side is less than
      half as long as its border with the object (a label entering the view from the bottom)."""
    h, w = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    out = m.copy()
    obj_area = int(m.sum())
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area >= obj_area:
            continue  # the background itself
        comp = lab == k
        at_edge = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not at_edge:
            out |= comp
        elif prev is not None and area < 0.25 * obj_area and (prev & comp).sum() >= 0.6 * area:
            out |= comp
        elif area < 0.08 * obj_area:
            # a notch cut into the object at the frame edge: short frame-edge side, long object side
            edge_len = int(comp[0].sum() + comp[-1].sum() + comp[:, 0].sum() + comp[:, -1].sum())
            ring = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            contact = int((ring & m).sum())
            if edge_len < 0.5 * contact:
                out |= comp
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--target", choices=list(PROMPTS))
    ap.add_argument("--prompt", help="override the text prompt (default: the target's main phrase)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-gripper", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    ep = Path(a.episode)
    meta = json.loads((ep / "meta.json").read_text())
    target = a.target or target_from_tasks(meta.get("tasks", []))
    prompt = a.prompt or PROMPTS[target][0]
    frames_bgr = [cv2.imread(str(ep / meta["component"] / f["file"])) for f in meta["frames"]]
    h, w = frames_bgr[0].shape[:2]
    print(f"{len(frames_bgr)} frames {w}x{h} | target {target} | prompt '{prompt}'", flush=True)

    dev, dtype = "cuda", torch.bfloat16
    t = time.perf_counter()
    model = Sam3VideoModel.from_pretrained(a.model, local_files_only=True).to(dev, dtype=dtype).eval()
    proc = Sam3VideoProcessor.from_pretrained(a.model, local_files_only=True)
    print(f"video model loaded in {time.perf_counter() - t:.1f}s", flush=True)

    t = time.perf_counter()
    # Smaller GPUs (e.g. 8 GB): keep the preprocessed video frames in CPU RAM, only the model on the GPU.
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    storage = "cpu" if gpu_gb < 12 else dev
    print(f"GPU {torch.cuda.get_device_name(0)} {gpu_gb:.0f} GB -> video frames on {storage}", flush=True)
    session = proc.init_video_session(video=[f[..., ::-1].copy() for f in frames_bgr], inference_device=dev,
                                      video_storage_device=storage, dtype=dtype)
    proc.add_text_prompt(session, prompt)
    per_frame: dict[int, dict] = {}
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(session):
            res = proc.postprocess_outputs(session, out)
            ids = res["object_ids"].tolist()
            per_frame[out.frame_idx] = {
                oid: (float(s), m.detach().cpu().numpy().astype(bool))
                for oid, s, m in zip(ids, res["scores"].float().tolist(), res["masks"])}
    dt = time.perf_counter() - t
    print(f"tracked {len(per_frame)} frames in {dt:.1f}s ({len(per_frame) / dt:.1f} fps)", flush=True)

    # one object for the whole clip: the tracked id with the highest summed score
    totals: dict[int, float] = {}
    for objs in per_frame.values():
        for oid, (s, _) in objs.items():
            totals[oid] = totals.get(oid, 0.0) + s
    if not totals:
        raise SystemExit("SAM 3 found nothing for that prompt in any frame")
    best = max(totals, key=totals.get)
    print(f"objects tracked: { {k: round(v, 1) for k, v in totals.items()} } -> using id {best}", flush=True)

    # SAM 3 often drops the object when its appearance changes a lot (close-up side view at grasp
    # time) and re-detects it under a NEW object id. One prompt = one target, so when the main id is
    # missing in a frame, take that frame's most confident other detection instead of calling it lost.
    relabeled = 0
    for i, objs in per_frame.items():
        main = objs.get(best)
        if main is not None and main[1].any():
            continue
        others = [(s, m) for oid, (s, m) in objs.items() if oid != best and m.any() and s >= 0.3]
        if others:
            per_frame[i][best] = max(others, key=lambda sm: sm[0])
            relabeled += 1
    if relabeled:
        print(f"re-detected under another id in {relabeled} frames -> kept as the target", flush=True)

    # Temporal clean-up: SAM 3 sometimes adds disconnected slivers (e.g. a strip along the frame edge)
    # to the tracked object. Keep only the pieces that continue the previous frame's object; with no
    # history yet (or nothing overlapping), keep the largest piece.
    prev = None
    cleaned_px = filled_px = 0
    for i in range(len(frames_bgr)):
        if i not in per_frame or best not in per_frame[i]:
            continue
        s, m = per_frame[i][best]
        if not m.any():
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        clean = m
        if n > 2:
            pieces = range(1, n)
            if prev is not None:
                near = cv2.dilate(prev.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                keep = [k for k in pieces if (near & (lab == k)).any()]
            else:
                keep = []
            if not keep:
                keep = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
            clean = np.isin(lab, keep)
            cleaned_px += int(m.sum() - clean.sum())
        filled = fill_holes(clean, prev)
        filled_px += int(filled.sum() - clean.sum())
        per_frame[i][best] = (s, filled)
        prev = filled
    print(f"temporal clean-up removed {cleaned_px} stray mask pixels, filled {filled_px} hole pixels",
          flush=True)

    out_dir = ep / "masked"
    out_dir.mkdir(exist_ok=True)
    vw = cv2.VideoWriter(str(ep / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w * 3, h))
    log = []
    for i, (bgr, fr) in enumerate(zip(frames_bgr, meta["frames"])):
        score, mask = per_frame.get(i, {}).get(best, (0.0, np.zeros((h, w), bool)))
        pos = fr.get("gripper_pos")
        fingers = None if a.no_gripper else finger_mask(h, w, pos)
        keep = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if fingers is not None:
            keep |= fingers
        policy = np.empty_like(bgr)
        policy[:] = BG_GREY
        policy[keep] = bgr[keep]
        cv2.imwrite(str(out_dir / fr["file"]), policy, [cv2.IMWRITE_JPEG_QUALITY, 95])

        overlay = bgr.copy()
        overlay[mask] = COLORS[target]
        ov = cv2.addWeighted(overlay, 0.45, bgr, 0.55, 0)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, COLORS[target], 2)
        if fingers is not None:
            fc, _ = cv2.findContours(fingers.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, fc, -1, (0, 255, 255), 1)
        for img, text in ((bgr, f"#{i} original"), (ov, f"tracked {target} {score:.2f}" if mask.any() else "LOST"),
                          (policy, f"policy view | gripper {pos}")):
            cv2.rectangle(img, (0, 0), (w, 22), (0, 0, 0), cv2.FILLED)
            cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255) if text == "LOST" else (255, 255, 255), 1)
        vw.write(np.hstack([bgr, ov, policy]))
        log.append({"frame": i, "file": fr["file"], "score": round(score, 3), "area": int(mask.sum()),
                    "gripper_pos": pos})
    vw.release()
    (ep / "masks.json").write_text(json.dumps({"target": target, "prompt": prompt, "object_id": best,
                                               "frames": log}, indent=1))
    lost = [r["frame"] for r in log if r["area"] == 0]
    print(f"done: {len(log)} frames, lost in {len(lost)} {lost[:20]} -> {ep / 'review.mp4'}", flush=True)


if __name__ == "__main__":
    main()
