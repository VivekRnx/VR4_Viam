"""Export SAM 3's image encoder to OpenVINO IR (the 500 ms part on the station's Arc GPU).

    .venv-train/Scripts/python tools/sam3_to_openvino.py --model <sam3 dir> --out <dir>

Exports only what tools/sam3_station.py's fast path uses: FPN feature levels 0..2 for a fixed
1008x1008 input. Position encodings are constant for a fixed size, so they are not exported
(the station computes them once at startup). Weights are stored as FP16.
Then checks the IR against PyTorch on a real frame.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part", choices=["fpn3", "backbone"], default="fpn3",
                   help="fpn3: FPN levels 0..2 (image model, sam3_station.py). backbone: the ViT's "
                        "last_hidden_state only (video model / memory tracker, masked_camera.py --tracker)")
    p.add_argument("--image", default=str(Path(__file__).resolve().parent.parent / "tests/data/wrist_all_objects.png"))
    a = p.parse_args()

    import numpy as np
    import openvino as ov
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    proc = Sam3Processor.from_pretrained(a.model, local_files_only=True)
    model = Sam3Model.from_pretrained(a.model, local_files_only=True, dtype=torch.float32).eval()

    class Encoder(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            if a.part == "backbone":
                return self.m.vision_encoder.backbone(pixel_values).last_hidden_state
            o = self.m.get_vision_features(pixel_values)
            return tuple(o.fpn_hidden_states[:3])

    enc = Encoder(model).eval()
    px = proc(images=Image.open(a.image).convert("RGB"), return_tensors="pt").pixel_values
    print("input", tuple(px.shape))
    with torch.inference_mode():
        t = time.perf_counter()
        ref = enc(px)
        ref = ref if isinstance(ref, tuple) else (ref,)
        print(f"pytorch fp32 cpu: {(time.perf_counter() - t) * 1000:.0f} ms, outputs {[tuple(r.shape) for r in ref]}")
        t = time.perf_counter()
        ovm = ov.convert_model(enc, example_input=px)
    print(f"converted in {time.perf_counter() - t:.0f}s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    xml = out / ("sam3_vision_fpn3.xml" if a.part == "fpn3" else "sam3_backbone.xml")
    ov.save_model(ovm, xml, compress_to_fp16=True)
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"saved {xml} ({size:.0f} MB)")

    core = ov.Core()
    for dev in [d for d in ("CPU",) if d in core.available_devices]:
        cm = core.compile_model(xml, dev)
        res = cm(px.numpy())
        res = cm(px.numpy())
        t = time.perf_counter()
        res = cm(px.numpy())
        dt = (time.perf_counter() - t) * 1000
        errs = [float(np.abs(res[i] - ref[i].numpy()).mean() / (np.abs(ref[i].numpy()).mean() + 1e-9))
                for i in range(len(ref))]
        print(f"openvino {dev}: {dt:.0f} ms, relative error per level {[round(e, 4) for e in errs]}")


if __name__ == "__main__":
    main()
