"""Live SAM 3 segmentation running ON the station (Intel Arc GPU via PyTorch XPU).

Frames come from the local viam-server (no internet hop), SAM 3 runs on the station's GPU, and
the result is served as MJPEG to ONE allowed viewer IP on the LAN.

On the station (inside /opt/vr4-sam3, with its venv):
    .venv/bin/python sam3_station.py --viewer <laptop LAN ip> [--camera cam] [--target soft_ball]
Then open http://<station LAN ip>:8766 on the laptop.

Credentials come from /opt/vr4-sam3/.env (VIAM_MACHINE_ADDRESS, VIAM_API_KEY_ID, VIAM_API_KEY).
Self-contained on purpose: the station has no copy of the repo.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent

PROMPTS = {
    "soft_ball": ["black ball", "ball", "black sphere", "round black object", "stress ball"],
    "cap": ["black cap", "black hat", "baseball cap", "hat", "cap", "black visor cap", "upside down hat"],
    "tshirt": ["black cloth", "black t-shirt", "black shirt", "folded black cloth", "black fabric", "black clothing",
               "t-shirt"],
    "charger_box": ["small white box", "white box", "white rectangular box", "small white carton",
                    "white cuboid", "box"],
    "pouch": ["white pouch", "white bag", "white packet", "pouch with logo", "white plastic bag",
              "white envelope"],
}
COLORS = {"soft_ball": (0, 200, 255), "cap": (255, 80, 80), "tshirt": (80, 220, 80),
          "charger_box": (200, 80, 255), "pouch": (0, 140, 255)}
TABLE_FILL = (238, 238, 238)
OVERLAP_CONFLICT = 0.5

latest: dict[str, bytes] = {}
stats: dict[str, str] = {"line": "starting"}


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


class Segmenter:
    def __init__(self, model_dir: str, device: str):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        if device == "auto":
            device = "xpu" if torch.xpu.is_available() else "cpu"
        self.device = device
        self.dtype = torch.bfloat16 if device != "cpu" else torch.float32
        t = time.perf_counter()
        self.processor = Sam3Processor.from_pretrained(model_dir, local_files_only=True)
        self.model = Sam3Model.from_pretrained(model_dir, local_files_only=True,
                                               dtype=self.dtype).to(device).eval()
        self.text_cache: dict[str, tuple] = {}  # phrase -> (projected text features, attention mask)
        self.ov_encoder = None
        self.keep_gripper = False
        self.gripper_mask = None
        name = torch.xpu.get_device_name(0) if device == "xpu" else device
        print(f"SAM 3 loaded on {name} in {time.perf_counter() - t:.1f}s", flush=True)

    def cache_text(self, phrases: list[str]) -> None:
        """Run the 353M-param text encoder ONCE per phrase; frames then only run the small decoders."""
        torch = self.torch
        todo = [p for p in dict.fromkeys(phrases) if p not in self.text_cache]
        if not todo:
            return
        with torch.inference_mode(), torch.autocast(self.device, dtype=self.dtype, enabled=self.device != "cpu"):
            tok = self.processor(text=todo, padding="max_length", max_length=32, return_tensors="pt").to(self.device)
            feats = self.model.get_text_features(**tok, return_dict=True).pooler_output
        for i, p in enumerate(todo):
            self.text_cache[p] = (feats[i:i + 1], tok["attention_mask"][i:i + 1])

    def use_openvino_encoder(self, xml: str, ov_device: str = "GPU") -> None:
        """Swap the PyTorch image encoder for an OpenVINO-compiled one (tools/sam3_to_openvino.py).

        The IR outputs FPN levels 0..2 only (all the fast path needs). Position encodings depend
        only on the input size, so they are taken once from a PyTorch pass and reused."""
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor, ResizeAlgorithm
        torch = self.torch
        t = time.perf_counter()
        core = ov.Core()
        model = core.read_model(xml)
        model.reshape({model.inputs[0]: ov.PartialShape([1, 3, 1008, 1008])})  # resize step needs static dims
        # Preprocessing runs INSIDE OpenVINO on the GPU: raw camera BGR uint8 (any size) ->
        # RGB -> bilinear resize to 1008x1008 -> (x - 127.5) / 127.5, exactly SAM 3's processor
        # (rescale 1/255, mean 0.5, std 0.5). Outputs come back as FP16 to halve the copy.
        ppp = PrePostProcessor(model)
        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")) \
            .set_color_format(ColorFormat.BGR).set_spatial_dynamic_shape()
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        ppp.input().preprocess().convert_color(ColorFormat.RGB).convert_element_type(ov.Type.f32) \
            .resize(ResizeAlgorithm.RESIZE_LINEAR).mean(127.5).scale(127.5)
        for i in range(len(model.outputs)):
            ppp.output(i).tensor().set_element_type(ov.Type.f16)
        self.ov_encoder = core.compile_model(ppp.build(), ov_device, {"PERFORMANCE_HINT": "LATENCY"})
        dummy = torch.zeros(1, 3, 1008, 1008, device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            pos = self.model.get_vision_features(dummy).fpn_position_encoding
        self.pos_cache = tuple(pos)
        self.ov_encoder(np.zeros((1, 480, 640, 3), np.uint8))  # warm-up (first GPU run compiles kernels)
        print(f"image encoder: OpenVINO on {ov_device} with on-GPU preprocessing "
              f"(ready in {time.perf_counter() - t:.1f}s)", flush=True)

    def encode_bgr(self, bgr: np.ndarray):
        """Camera frame (BGR uint8) -> vision features. OpenVINO path does its own preprocessing."""
        torch = self.torch
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput
        if self.ov_encoder is None:
            from PIL import Image
            vin = self.processor(images=Image.fromarray(bgr[..., ::-1]), return_tensors="pt").to(self.device)
            return self.model.get_vision_features(vin.pixel_values.to(self.dtype))
        res = self.ov_encoder(np.ascontiguousarray(bgr)[None])
        fpn = [torch.from_numpy(res[i]).to(self.device).to(self.dtype) for i in range(3)]
        return Sam3VisionEncoderOutput(last_hidden_state=None, fpn_hidden_states=(*fpn, None),
                                       fpn_position_encoding=self.pos_cache)

    def segment_target(self, bgr: np.ndarray, phrases: list[str], thr: float, confident: float,
                       max_alt: int = 1):
        """Find ONLY the target object. Main phrasing first; alternative phrasings (rotating across
        frames) only if the main one isn't confident. Returns (mask or None, score, phrase, ms, tried)."""
        torch = self.torch
        self.cache_text(phrases)
        if not hasattr(self, "target_alt"):
            self.target_alt = 0
        h, w = bgr.shape[:2]
        ms = {}
        with torch.inference_mode(), torch.autocast(self.device, dtype=self.dtype, enabled=self.device != "cpu"):
            t0 = time.perf_counter()
            vision = self.encode_bgr(bgr)
            self.sync()
            ms["encode"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            batch = [phrases[0]]
            res = self.fast_batch(vision, [(h, w)], batch, thr, topk=1)
            best = (float(res[0]["scores"][0]) if len(res[0]["scores"]) else 0.0, phrases[0], res[0])
            # Gripper: only the two finger tips show in the wrist camera, and SAM 3 can't recognise tips
            # as "a gripper". Their position follows the gripper opening, so they come from
            # finger_mask(pos) - see run(), which reads pos each frame.
            tried = len(batch)
            alts = phrases[1:]
            for _ in range(max_alt if best[0] < confident and alts else 0):
                p = alts[self.target_alt % len(alts)]
                self.target_alt += 1
                r = self.fast_batch(vision, [(h, w)], [p], thr, topk=1)[0]
                tried += 1
                if len(r["scores"]) and float(r["scores"][0]) > best[0]:
                    best = (float(r["scores"][0]), p, r)
            self.sync()
            ms["prompts"] = (time.perf_counter() - t1) * 1000
        score, phrase, r = best
        mask = r["masks"][0].cpu().numpy() if len(r["scores"]) else None
        return mask, score, phrase, ms, tried

    def encode(self, pixel_values):
        torch = self.torch
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput
        if self.ov_encoder is None:
            return self.model.get_vision_features(pixel_values.to(self.dtype))
        res = self.ov_encoder(pixel_values.float().cpu().numpy())
        fpn = [torch.from_numpy(res[i]).to(self.device, self.dtype) for i in range(3)]
        # fast_batch uses levels [:-1]; the 4th slot is a placeholder
        return Sam3VisionEncoderOutput(last_hidden_state=None, fpn_hidden_states=(*fpn, None),
                                       fpn_position_encoding=self.pos_cache)

    def run_batch(self, vision, sizes, prompts: list[str], thr: float):
        """All prompts in ONE decoder pass. Returns a list of (scores, masks) per prompt."""
        from types import SimpleNamespace

        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput
        torch = self.torch
        n = len(prompts)
        feats = torch.cat([self.text_cache[p][0] for p in prompts])
        mask = torch.cat([self.text_cache[p][1] for p in prompts])
        vis_n = Sam3VisionEncoderOutput(  # expand = a view, no copy of the image features
            last_hidden_state=vision.last_hidden_state.expand(n, -1, -1),
            fpn_hidden_states=tuple(x.expand(n, -1, -1, -1) for x in vision.fpn_hidden_states),
            fpn_position_encoding=tuple(x.expand(n, -1, -1, -1) for x in vision.fpn_position_encoding))
        out = self.model(vision_embeds=vis_n, text_embeds=SimpleNamespace(pooler_output=feats), attention_mask=mask)
        return self.processor.post_process_instance_segmentation(
            out, threshold=thr, mask_threshold=0.5, target_sizes=sizes * n)

    def sync(self):
        if self.device == "xpu":
            self.torch.xpu.synchronize()
        elif self.device == "cuda":
            self.torch.cuda.synchronize()

    def fast_batch(self, vision, sizes, prompts: list[str], thr: float, topk: int = 3):
        """Same maths as Sam3Model.forward (text-only path) + post_process_instance_segmentation, but
        masks are drawn only for the top-k scoring queries instead of all 200. The final
        200 x 288 x 288 mask product was the biggest cost after the image encoder.
        Returns a list (per prompt) of {"scores": (m,), "masks": (m, H, W) bool}."""
        torch = self.torch
        F = torch.nn.functional
        m = self.model
        n = len(prompts)
        feats = torch.cat([self.text_cache[p][0] for p in prompts])
        tmask = torch.cat([self.text_cache[p][1] for p in prompts]).bool()
        fpn = tuple(x.expand(n, -1, -1, -1) for x in vision.fpn_hidden_states[:-1])
        pos = tuple(x.expand(n, -1, -1, -1) for x in vision.fpn_position_encoding[:-1])

        enc = m.detr_encoder(vision_features=[fpn[-1]], text_features=feats,
                             vision_pos_embeds=[pos[-1]], text_mask=tmask)
        dec = m.detr_decoder(vision_features=enc.last_hidden_state, text_features=enc.text_features,
                             vision_pos_encoding=enc.pos_embeds_flattened, text_mask=tmask,
                             spatial_shapes=enc.spatial_shapes)
        logits = m.dot_product_scoring(decoder_hidden_states=dec.intermediate_hidden_states,
                                       text_features=enc.text_features, text_mask=tmask).squeeze(-1)[-1]
        scores = logits.sigmoid() * dec.presence_logits[-1].sigmoid()  # (n, 200), same as the processor
        k = min(topk, scores.shape[1])
        top_s, top_i = scores.topk(k, dim=1)
        q = dec.intermediate_hidden_states[-1]
        q_top = torch.gather(q, 1, top_i[..., None].expand(-1, -1, q.shape[-1]))
        masks = m.mask_decoder(decoder_queries=q_top, backbone_features=list(fpn),
                               encoder_hidden_states=enc.last_hidden_state,
                               prompt_features=feats, prompt_mask=tmask).pred_masks  # (n, k, 288, 288)
        out = []
        for i in range(n):
            keep = top_s[i] > thr
            s, mk = top_s[i][keep], masks[i][keep]
            if len(mk):
                mk = F.interpolate(mk.float().sigmoid()[None], size=sizes[i] if i < len(sizes) else sizes[0],
                                   mode="bilinear", align_corners=False)[0] > 0.5
            out.append({"scores": s.float(), "masks": mk})
        return out

    def segment(self, rgb: np.ndarray, objects: list[tuple[str, list[str]]], thr: float, confident: float,
                max_extra: int = 2):
        """Main phrasing for every object, then at most `max_extra` alternative phrasings for objects
        that weren't found confidently. Alternatives rotate across frames (self.alt_idx), so over a
        few frames every phrasing gets tried while each frame stays cheap."""
        from PIL import Image
        torch = self.torch
        image = Image.fromarray(rgb)
        ms, pool, tried = {}, [], 0
        if not hasattr(self, "alt_idx"):
            self.alt_idx = {oid: 0 for oid, _ in objects}

        self.cache_text([p for _, ps in objects for p in ps])

        def run(batch: list[tuple[int, str]]) -> dict[int, float]:
            """batch: (object index, phrase). One decoder pass. Returns best score per object index."""
            best: dict[int, float] = {}
            results = self.fast_batch(vision, sizes * len(batch), [p for _, p in batch], thr)
            for (k, prompt), res in zip(batch, results):
                for s, m in zip(res["scores"].tolist(), res["masks"]):
                    mask = m.detach().float().cpu().numpy().squeeze() > 0
                    if mask.any():
                        pool.append((float(s), k, prompt, mask))
                        best[k] = max(best.get(k, 0.0), float(s))
            return best

        with torch.inference_mode(), torch.autocast(self.device, dtype=self.dtype, enabled=self.device != "cpu"):
            t0 = time.perf_counter()
            vision = self.encode_bgr(np.ascontiguousarray(rgb[..., ::-1]))
            sizes = [list(rgb.shape[:2])]
            self.sync()
            ms["encode"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            # pass 1: every object's main phrasing, all in one batch
            first = [(k, ps[0]) for k, (_, ps) in enumerate(objects, start=1)]
            best = run(first)
            tried += len(first)
            # pass 2: up to max_extra alternative phrasings for objects not found confidently (one batch)
            weak = [(k, oid, ps) for k, (oid, ps) in enumerate(objects, start=1)
                    if best.get(k, 0.0) < confident and len(ps) > 1][:max_extra]
            if weak:
                second = []
                for k, oid, ps in weak:
                    alts = ps[1:]
                    second.append((k, alts[self.alt_idx[oid] % len(alts)]))
                    self.alt_idx[oid] += 1
                run(second)
                tried += len(second)
            self.sync()
            ms["prompts"] = (time.perf_counter() - t1) * 1000

        labels = np.zeros(rgb.shape[:2], np.uint8)
        taken, assigned, found = [], set(), []
        for score, k, prompt, mask in sorted(pool, key=lambda c: -c[0]):
            if k in assigned:
                continue
            area = int(mask.sum())
            if any((mask & t).sum() >= OVERLAP_CONFLICT * min(area, int(t.sum())) for t in taken):
                continue
            assigned.add(k)
            taken.append(mask)
            labels[mask & (labels == 0)] = k
            found.append((objects[k - 1][0], prompt, round(score, 3)))
        return labels, found, ms, tried


def render(bgr, labels, ids, target):
    seg, overlay = bgr.copy(), bgr.copy()
    for k, oid in enumerate(ids, start=1):
        m = labels == k
        if not m.any():
            continue
        overlay[m] = COLORS[oid]
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(seg, cnts, -1, COLORS[oid], 2)
        ys, xs = np.nonzero(m)
        for color, w in (((0, 0, 0), 3), (COLORS[oid], 1)):
            cv2.putText(seg, oid, (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, w)
    seg = cv2.addWeighted(overlay, 0.35, seg, 0.65, 0)
    policy = bgr.copy()
    tk = ids.index(target) + 1
    distract = ((labels > 0) & (labels != tk)).astype(np.uint8)
    if distract.any():
        distract = cv2.dilate(distract, np.ones((9, 9), np.uint8))
        distract[labels == tk] = 0
        policy[distract > 0] = TABLE_FILL
    return seg, policy


BG_GREY = (128, 128, 128)
# Gripper finger tips in the wrist camera. The camera is rigid on the arm, so the tips are always
# in the same place for a given opening: measured on example station (640x480 frames) fully closed (pos 0,
# datasets/gripper/closed.jpg) and fully open (pos 838, datasets/gripper/open.jpg). Any opening in
# between is a linear interpolation. Boxes are (x0, y0, x1, y1) in pixels: left tip, right tip.
CALIB_SIZE = (640, 480)
FINGERS_CLOSED = [(428, 443, 470, 480), (478, 443, 528, 480)]
FINGERS_OPEN = [(262, 462, 295, 480), (648, 462, 698, 480)]  # right tip leaves the frame when open
POS_CLOSED, POS_OPEN = 0.0, 838.0
FINGER_MARGIN = 6


FINGER_TABLE = None  # (pos array, masks array) from tools/gripper_calib.py, if present
_table_file = HERE / "finger_masks.npz"
if _table_file.exists():
    _d = np.load(_table_file)
    FINGER_TABLE = (_d["pos"], _d["masks"])


def finger_mask(h: int, w: int, pos: float | None) -> np.ndarray:
    """Pixels of the two finger tips for gripper opening `pos` (0 closed .. 838 open).

    With a recorded sweep (finger_masks.npz): the exact mask of the nearest recorded opening,
    merged with its neighbour bins so it's never too small. Otherwise: boxes interpolated
    between the closed and open calibration. pos None -> the whole sweep, to be safe."""
    if FINGER_TABLE is not None:
        ps, ms = FINGER_TABLE
        if pos is None:
            m = ms.any(axis=0)
        else:
            i = int(np.abs(ps - pos).argmin())
            m = ms[max(0, i - 1):i + 2].any(axis=0)
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return m
    m = np.zeros((h, w), bool)
    sx, sy = w / CALIB_SIZE[0], h / CALIB_SIZE[1]
    ts = [0.0, 1.0] if pos is None else [min(1.0, max(0.0, (pos - POS_CLOSED) / (POS_OPEN - POS_CLOSED)))]
    for c, o in zip(FINGERS_CLOSED, FINGERS_OPEN):
        boxes = [[ci + (oi - ci) * t for ci, oi in zip(c, o)] for t in ts]
        if pos is None:  # union of the sweep
            boxes = [[min(boxes[0][0], boxes[1][0]), min(boxes[0][1], boxes[1][1]),
                      max(boxes[0][2], boxes[1][2]), max(boxes[0][3], boxes[1][3])]]
        for x0, y0, x1, y1 in boxes:
            x0, x1 = int((x0 - FINGER_MARGIN) * sx), int((x1 + FINGER_MARGIN) * sx)
            y0, y1 = int((y0 - FINGER_MARGIN) * sy), int((y1 + FINGER_MARGIN) * sy)
            m[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True
    return m


def render_target(bgr: np.ndarray, mask: np.ndarray | None, target: str, keep_bottom: int = 0,
                  grow_px: int = 6, gripper: np.ndarray | None = None):
    """Left: the target's mask on the frame. Right (policy view): everything grey except the target
    (mask grown by a few px so its edges aren't clipped). keep_bottom > 0 also keeps that many
    pixel rows at the bottom visible, e.g. so the policy still sees the gripper fingers."""
    seg = bgr.copy()
    keep = np.zeros(bgr.shape[:2], np.uint8)
    if mask is not None and mask.any():
        m = mask.astype(np.uint8)
        overlay = seg.copy()
        overlay[mask] = COLORS[target]
        seg = cv2.addWeighted(overlay, 0.4, seg, 0.6, 0)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(seg, cnts, -1, COLORS[target], 2)
        keep = cv2.dilate(m, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8))
    if gripper is not None:
        g = gripper.astype(np.uint8)
        keep |= g
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(seg, cnts, -1, (0, 255, 255), 1)  # yellow = always-visible gripper region
    if keep_bottom > 0:
        keep[-keep_bottom:, :] = 1
    policy = np.empty_like(bgr)
    policy[:] = BG_GREY
    policy[keep > 0] = bgr[keep > 0]
    return seg, policy


def header(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


async def run(args, seg: Segmenter) -> None:
    from viam.components.camera import Camera
    from viam.robot.client import RobotClient

    opts = RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"],
                                            api_key_id=os.environ["VIAM_API_KEY_ID"])
    opts.refresh_interval = 5
    robot = await RobotClient.at_address(os.environ["VIAM_MACHINE_ADDRESS"], opts)
    try:
        await robot.refresh()
        cam = Camera.from_robot(robot, args.camera)
        gripper = None

        async def gripper_pos() -> float | None:
            nonlocal gripper
            if not seg.keep_gripper:
                return None
            try:
                if gripper is None:  # looked up lazily: right after connecting it may not be registered yet
                    from viam.components.gripper import Gripper
                    try:
                        gripper = Gripper.from_robot(robot, "gripper")
                    except Exception:
                        await robot.refresh()
                        gripper = Gripper.from_robot(robot, "gripper")
                return float((await gripper.do_command({"get": True}))["pos"])
            except Exception:
                return None  # unknown -> finger_mask keeps the whole sweep visible
        ids = list(PROMPTS)
        objects = [(i, PROMPTS[i]) for i in ids]
        n = 0
        while True:
            t0 = time.perf_counter()
            pos_task = asyncio.create_task(gripper_pos())  # read the opening while the frame is fetched
            images, _ = await cam.get_images()
            pos = await pos_task
            img = next((i for i in images if str(i.mime_type) in ("image/jpeg", "image/png")), None)
            if img is None:
                await asyncio.sleep(0.2)
                continue
            bgr = cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
            t_grab = (time.perf_counter() - t0) * 1000
            if args.mode == "target":
                mask, score, phrase, ms, tried = await asyncio.to_thread(
                    seg.segment_target, bgr, PROMPTS[args.target], args.threshold, args.confident, args.max_alt)
                t_r = time.perf_counter()
                fingers = finger_mask(*bgr.shape[:2], pos) if seg.keep_gripper else None
                a, b = render_target(bgr, mask, args.target, args.keep_bottom, gripper=fingers)
                t_render = (time.perf_counter() - t_r) * 1000
                total = (time.perf_counter() - t0) * 1000
                header(a, f"ON STATION: SAM3 {ms['encode']:.0f}+{ms['prompts']:.0f} ms ({tried} prompt) | "
                          f"grab {t_grab:.0f} | total {total:.0f} ms | {1000 / total:.1f} fps")
                header(b, f"policy view: '{args.target}' only" + (f" ({phrase} {score:.2f})" if mask is not None
                                                                 else " - NOT FOUND"))
                ok, jpg = cv2.imencode(".jpg", np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    latest["frame"] = jpg.tobytes()
                n += 1
                stats["line"] = (f"#{n} grab {t_grab:.0f} | encode {ms['encode']:.0f} + {tried} prompt "
                                 f"{ms['prompts']:.0f} | render {t_render:.0f} | total {total:.0f} ms "
                                 f"({1000 / total:.2f} fps) | gripper pos {pos} | {args.target}: "
                                 + (f"{score:.3f} via '{phrase}'" if mask is not None else "NOT FOUND"))
                print(stats["line"], flush=True)
                continue
            labels, found, ms, tried = await asyncio.to_thread(
                seg.segment, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), objects, args.threshold, args.confident,
                args.max_extra)
            a, b = render(bgr, labels, ids, args.target)
            fps = 1000 / ((time.perf_counter() - t0) * 1000)
            header(a, f"ON STATION {seg.device}: SAM3 {ms['encode']:.0f}+{ms['prompts']:.0f} ms ({tried} prompts) | "
                      f"grab {t_grab:.0f} ms | {fps:.1f} fps")
            header(b, f"policy view: only '{args.target}' kept")
            ok, jpg = cv2.imencode(".jpg", np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                latest["frame"] = jpg.tobytes()
            n += 1
            missing = [i for i in ids if i not in {f[0] for f in found}]
            stats["line"] = (f"#{n} grab {t_grab:.0f} | encode {ms['encode']:.0f} + {tried} prompts "
                             f"{ms['prompts']:.0f} ms | {fps:.2f} fps | "
                             + ", ".join(f"{o}={s}" for o, _, s in found)
                             + (f" | MISSING {missing}" if missing else ""))
            print(stats["line"], flush=True)
    finally:
        await robot.close()


def make_handler(viewer_ip: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.client_address[0] not in (viewer_ip, "127.0.0.1"):
                self.send_error(403)
                return
            if self.path == "/":
                body = (b"<!doctype html><title>SAM3 on station</title><body style='margin:0;background:#111'>"
                        b"<img src='/stream.mjpg' style='width:100%;max-width:1400px;display:block;margin:auto'>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stats":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(stats["line"].encode())
            elif self.path == "/latest.jpg" and "frame" in latest:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(latest["frame"])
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
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--viewer", required=True, help="the only LAN IP allowed to view the stream")
    p.add_argument("--camera", default="cam")
    p.add_argument("--target", default="soft_ball", choices=list(PROMPTS))
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--confident", type=float, default=0.75)
    p.add_argument("--mode", choices=["target", "all"], default="target",
                   help="target: find only the target, grey out everything else (fast). "
                        "all: segment all 5 objects, paint distractors white")
    p.add_argument("--max-alt", type=int, default=1,
                   help="target mode: extra phrasings to try when the main one isn't confident")
    p.add_argument("--no-gripper", action="store_true",
                   help="target mode: grey out the gripper too (default: gripper stays visible)")
    p.add_argument("--keep-bottom", type=int, default=0,
                   help="target mode: keep this many bottom pixel rows unmasked (gripper fingers)")
    p.add_argument("--max-extra", type=int, default=2,
                   help="max alternative phrasings per frame for objects not found confidently")
    p.add_argument("--device", default="auto", help="xpu | cpu | auto")
    p.add_argument("--ov-encoder", default="", help="OpenVINO IR (.xml) of the image encoder; empty = PyTorch")
    p.add_argument("--ov-device", default="GPU", help="OpenVINO device for the encoder: GPU | NPU | CPU")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--model", default=str(HERE / "model"))
    args = p.parse_args()
    load_env(HERE / ".env")

    seg = Segmenter(args.model, args.device)
    seg.keep_gripper = args.mode == "target" and not args.no_gripper
    if args.ov_encoder:
        seg.use_openvino_encoder(args.ov_encoder, args.ov_device)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(args.viewer))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"serving on :{args.port} for {args.viewer}", flush=True)
    asyncio.run(run(args, seg))


if __name__ == "__main__":
    main()
