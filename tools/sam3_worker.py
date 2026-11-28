"""SAM 3 worker process: JSON lines in, JSON lines out. Keeps the model loaded on the GPU.

Runs with the Python that has SAM 3 (torch + transformers >= 5.x), NOT the repo venv:
    "<sam3 env>/python.exe" tools/sam3_worker.py --model "<dir with model.safetensors>"
It is started for you by tools/sam3_live.py.

Request (one line on stdin):
  {"image": "<path>", "out": "<labels.npy>",
   "objects": [["soft_ball", ["black ball", "ball", ...]], ["cap", [...]], ...],
   "threshold": 0.35,      # minimum score for a candidate mask
   "confident": 0.75}      # stop trying more phrasings for an object once one scores this high
Response (one line on stdout):
  {"ok": true, "ms": {...}, "found": [{"object", "prompt", "score", "area"}], "tried": N}
The .npy is a uint8 label map, same size as the image: 0 = background, k = objects[k-1].

Robustness: each object has several phrasings (rotated / flipped / partly hidden objects match
different words). Every phrasing's candidates go into one pool, then masks are assigned greedily
by score with ONE mask per object and no mask shared by two objects - so "hat" grabbing the
t-shirt can't steal it from "black t-shirt" if that scored higher.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

OVERLAP_CONFLICT = 0.5  # two masks are "the same thing" if they share >= 50% of the smaller one


def emit(obj: dict) -> None:
    sys.__stdout__.write(json.dumps(obj) + "\n")
    sys.__stdout__.flush()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    args = p.parse_args()
    sys.stdout = sys.stderr  # anything libraries print must not corrupt the protocol

    import numpy as np
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    t = time.perf_counter()
    processor = Sam3Processor.from_pretrained(args.model, local_files_only=True)
    model = Sam3Model.from_pretrained(args.model, local_files_only=True, dtype=dtype).to(device).eval()
    emit({"ready": True, "device": device,
          "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "",
          "load_s": round(time.perf_counter() - t, 1)})

    text_cache: dict[str, object] = {}  # prompt -> tokenized inputs on the GPU

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    autocast = (lambda: torch.autocast("cuda", dtype=dtype)) if device == "cuda" else contextlib.nullcontext
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            image = Image.open(req["image"]).convert("RGB")
            thr = float(req.get("threshold", 0.35))
            confident = float(req.get("confident", 0.75))
            objects = req["objects"]
            ms: dict[str, float] = {}
            pool = []  # (score, object_index, prompt, mask)
            tried = 0
            with torch.inference_mode(), autocast():
                t0 = time.perf_counter()
                vin = processor(images=image, return_tensors="pt").to(device)
                vision = model.get_vision_features(vin.pixel_values.to(dtype))  # encode once per frame
                sizes = vin["original_sizes"].tolist()
                sync()
                ms["encode"] = (time.perf_counter() - t0) * 1000

                t1 = time.perf_counter()
                for k, (_oid, prompts) in enumerate(objects, start=1):
                    best_here = 0.0
                    for prompt in prompts:
                        if best_here >= confident:
                            break  # already sure about this object; skip the other phrasings
                        if prompt not in text_cache:
                            text_cache[prompt] = processor(text=prompt, return_tensors="pt").to(device)
                        out = model(vision_embeds=vision, **text_cache[prompt])
                        res = processor.post_process_instance_segmentation(
                            out, threshold=thr, mask_threshold=0.5, target_sizes=sizes)[0]
                        tried += 1
                        for s, m in zip(res["scores"].tolist(), res["masks"]):
                            mask = m.detach().float().cpu().numpy().squeeze() > 0
                            if mask.any():
                                pool.append((float(s), k, prompt, mask))
                                best_here = max(best_here, float(s))
                sync()
                ms["prompts"] = (time.perf_counter() - t1) * 1000

            # greedy assignment: highest score first, one mask per object, no shared masks
            labels = np.zeros((image.height, image.width), np.uint8)
            taken: list[np.ndarray] = []
            assigned: set[int] = set()
            found = []
            for score, k, prompt, mask in sorted(pool, key=lambda c: -c[0]):
                if k in assigned:
                    continue
                area = int(mask.sum())
                if any((mask & t).sum() >= OVERLAP_CONFLICT * min(area, int(t.sum())) for t in taken):
                    continue
                assigned.add(k)
                taken.append(mask)
                labels[mask & (labels == 0)] = k
                found.append({"object": objects[k - 1][0], "prompt": prompt, "score": round(score, 3),
                              "area": area})
            np.save(req["out"], labels)
            emit({"ok": True, "ms": {k: round(v, 1) for k, v in ms.items()}, "found": found, "tried": tried})
        except Exception as e:  # keep the worker alive; report the error to the caller
            emit({"ok": False, "error": repr(e)})


if __name__ == "__main__":
    main()
