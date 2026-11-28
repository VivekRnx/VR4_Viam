"""Viam camera module `vr4:sam3:masked-camera` - the policy's view at inference time.

Runs on the station (Intel Arc GPU, OpenVINO SAM 3 encoder). Wraps the wrist camera and returns the
SAME view the policies were trained on (tools/sam3_video_episode.py): grey everywhere except the
target object (mask grown 7x7, enclosed holes filled) and the gripper finger tips (finger_mask(pos)).

A background loop keeps segmenting the newest frame (~2.9 fps); get_images returns the latest masked
frame instantly. With n_action_steps=10 at 10 fps the policy asks for a new frame once a second, so
that rate is enough. If the target is not found, the frame is grey + fingers - as in training.

Config (machine JSON):
  modules:    {"type": "local", "name": "vr4-masked-cam", "executable_path": "/opt/vr4-sam3/run_masked_camera.sh"}
  components: {"name": "cam-masked", "api": "rdk:component:camera", "model": "vr4:sam3:masked-camera",
               "attributes": {"camera": "cam", "gripper": "gripper", "target": "cap"}}
Switch the target at run time (the brain does this before starting a skill):
  DoCommand {"target": "soft_ball" | "cap" | "tshirt" | "charger_box" | "pouch"}   (or a task name,
  e.g. "pick up ball");  DoCommand {"status": true} -> target, fps, last score, frames.
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from viam.components.camera import Camera  # noqa: E402
from viam.components.gripper import Gripper  # noqa: E402
from viam.logging import getLogger  # noqa: E402
from viam.media.video import CameraMimeType, NamedImage  # noqa: E402
from viam.module.module import Module  # noqa: E402
from viam.proto.app.robot import ComponentConfig  # noqa: E402
from viam.proto.common import ResponseMetadata  # noqa: E402
from viam.resource.base import ResourceBase  # noqa: E402
from viam.resource.easy_resource import EasyResource  # noqa: E402
from viam.resource.types import Model, ModelFamily, ResourceName  # noqa: E402
from viam.utils import ValueTypes, struct_to_dict  # noqa: E402

from sam3_station import BG_GREY, PROMPTS, Segmenter, finger_mask  # noqa: E402

LOG = getLogger(__name__)
TASK_TO_TARGET = {"ball": "soft_ball", "box": "charger_box", "pouch": "pouch", "shirt": "tshirt",
                  "t-shirt": "tshirt", "cap": "cap", "hat": "cap"}
MODEL_DIR = os.getenv("SAM3_MODEL_DIR", str(HERE / "model"))
OV_XML = os.getenv("SAM3_OV_XML", str(HERE / "sam3_vision_fpn3.xml"))
BACKBONE_XML = os.getenv("SAM3_BACKBONE_XML", str(HERE / "sam3_backbone.xml"))


def to_target(name: str) -> str:
    if name in PROMPTS:
        return name
    for word, oid in TASK_TO_TARGET.items():
        if word in name.lower():
            return oid
    raise ValueError(f"unknown target {name!r}; use one of {list(PROMPTS)} or a task like 'pick up ball'")


def fill_enclosed(m: np.ndarray) -> np.ndarray:
    """Fill holes fully enclosed by the object (as in training; edge notches need the video history)."""
    h, w = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    out = m.copy()
    for k in range(1, n):
        x, y, bw, bh, _ = stats[k]
        if not (x == 0 or y == 0 or x + bw == w or y + bh == h):
            out |= lab == k
    return out


def keep_largest_near(m: np.ndarray, prev: Optional[np.ndarray]) -> np.ndarray:
    """Drop stray disconnected pieces (training's temporal clean-up, one frame of history)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n <= 2:
        return m
    keep = []
    if prev is not None:
        near = cv2.dilate(prev.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        keep = [k for k in range(1, n) if (near & (lab == k)).any()]
    if not keep:
        keep = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return np.isin(lab, keep)


class VideoTracker:
    """SAM 3 VIDEO model in streaming mode: text prompt once, then each frame is tracked with SAM 3's
    memory - the same kind of masks the training data got (tools/sam3_video_episode.py), so the object
    doesn't flicker in and out when it fills the view at grasp time.

    The heavy ViT backbone runs as OpenVINO IR (tools/sam3_to_openvino.py --part backbone); the
    detector/tracker necks, heads and memory run in PyTorch."""

    MAX_FRAMES = 400  # new session after this many frames (bounded memory)

    def __init__(self, model_dir: str, backbone_xml: str, ov_device: str = "GPU"):
        import torch
        from transformers import Sam3VideoModel, Sam3VideoProcessor
        self.torch = torch
        self.dev = "xpu" if torch.xpu.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.dev != "cpu" else torch.float32
        t = time.perf_counter()
        self.proc = Sam3VideoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = Sam3VideoModel.from_pretrained(model_dir, local_files_only=True,
                                                    dtype=self.dtype).to(self.dev).eval()
        if backbone_xml and Path(backbone_xml).exists():
            import openvino as ov
            core = ov.Core()
            m = core.read_model(backbone_xml)
            m.reshape({m.inputs[0]: ov.PartialShape([1, 3, 1008, 1008])})
            compiled = core.compile_model(m, ov_device, {"PERFORMANCE_HINT": "LATENCY"})
            outer = self

            class OVBackbone(torch.nn.Module):
                def forward(self, pixel_values, **kw):
                    from types import SimpleNamespace
                    x = pixel_values.detach().to("cpu", torch.float32).numpy()
                    h = torch.from_numpy(compiled(x)[0]).to(outer.dev, outer.dtype)
                    # transformers >= 5.23 also reads hidden_states / attentions off the backbone output
                    return SimpleNamespace(last_hidden_state=h, hidden_states=None, attentions=None)

            self.model.detector_model.vision_encoder.backbone = OVBackbone()
            LOG.info(f"video tracker: backbone on OpenVINO {ov_device}")
        self.session = None
        self.prompt = None
        self.obj_id = None
        LOG.info(f"video tracker loaded on {self.dev} in {time.perf_counter() - t:.1f}s")

    def reset(self, prompt: str) -> None:
        self.session = self.proc.init_video_session(inference_device=self.dev, processing_device="cpu",
                                                    video_storage_device="cpu", dtype=self.dtype)
        self.proc.add_text_prompt(self.session, prompt)
        self.prompt, self.obj_id, self.n = prompt, None, 0

    def track(self, bgr: np.ndarray, prompt: str):
        """-> (mask bool HxW or None, score)"""
        torch = self.torch
        if self.session is None or prompt != self.prompt or self.n >= self.MAX_FRAMES:
            self.reset(prompt)
        rgb = bgr[..., ::-1].copy()
        with torch.inference_mode():
            inputs = self.proc(images=rgb, device=self.dev, return_tensors="pt")
            out = self.model(inference_session=self.session, frame=inputs.pixel_values[0].to(self.dtype))
            res = self.proc.postprocess_outputs(self.session, out, original_sizes=inputs.original_sizes)
        self.n += 1
        ids = res["object_ids"].tolist()
        if not ids:
            return None, 0.0
        scores = res["scores"].float().tolist()
        if self.obj_id not in ids:  # first detection, or our object was dropped: take the best one
            self.obj_id = ids[int(np.argmax(scores))]
        k = ids.index(self.obj_id)
        return res["masks"][k].detach().cpu().numpy().astype(bool), float(scores[k])


class MaskedCamera(Camera, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("vr4", "sam3"), "masked-camera")

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        deps = [str(attrs.get("camera", "cam"))]
        opt = [str(attrs.get("gripper", "gripper"))]
        if "target" in attrs:
            to_target(str(attrs["target"]))
        return deps, opt

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        self = cls(config.name)  # SDK 0.85's EasyResource.new does not call reconfigure itself
        self.reconfigure(config, dependencies)
        return self

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        cam_name = str(attrs.get("camera", "cam"))
        grip_name = str(attrs.get("gripper", "gripper"))
        self.source = dependencies[Camera.get_resource_name(cam_name)]
        self.gripper = dependencies.get(Gripper.get_resource_name(grip_name))
        self.target = to_target(str(attrs.get("target", "cap")))
        self.threshold = float(attrs.get("threshold", 0.35))
        self.confident = float(attrs.get("confident", 0.75))
        self.ov_device = str(attrs.get("ov_device", "GPU"))
        self.hold_s = float(attrs.get("hold_s", 3.0))  # keep the last good mask this long when SAM misses
        if not hasattr(self, "use_tracker"):
            self.use_tracker = bool(attrs.get("tracker", False))  # SAM 3 video memory (needs restart to change)
            self.tracker = None
        if not hasattr(self, "latest"):
            self.latest: Optional[bytes] = None
            self.status: dict[str, Any] = {"state": "loading SAM 3", "frames": 0}
            self.prev: Optional[np.ndarray] = None
            self.seg: Optional[Segmenter] = None
            self._lock = threading.Lock()
            # SAM 3 takes ~40 s to load + compile: do it in the background so the module starts fast
            threading.Thread(target=self._load, daemon=True).start()
            self._task = asyncio.get_event_loop().create_task(self._loop())

    def _load(self) -> None:
        if self.use_tracker:
            try:
                self.tracker = VideoTracker(MODEL_DIR, BACKBONE_XML, self.ov_device)
                self.seg = self.tracker  # marks "ready" for the loop
                self.status["state"] = "running (video tracker)"
                return
            except Exception as e:
                LOG.error(f"video tracker failed, falling back to per-frame SAM 3: {e}")
                self.status["tracker_error"] = str(e)
                self.use_tracker = False
        try:
            seg = Segmenter(MODEL_DIR, "auto")
            seg.keep_gripper = True
            if Path(OV_XML).exists():
                seg.use_openvino_encoder(OV_XML, self.ov_device)
            for phrases in PROMPTS.values():
                seg.cache_text(phrases)
            self.seg = seg
            self.status["state"] = "running"
            LOG.info("SAM 3 ready")
        except Exception as e:  # keep the module alive; status shows the error
            self.status["state"] = f"load failed: {e}"
            LOG.error(f"SAM 3 load failed: {e}")

    async def _gripper_pos(self) -> Optional[float]:
        if self.gripper is None:
            return None
        try:
            return float((await self.gripper.do_command({"get": True}))["pos"])
        except Exception:
            return None

    async def _loop(self) -> None:
        while True:
            try:
                if self.seg is None:
                    await asyncio.sleep(0.5)
                    continue
                t0 = time.perf_counter()
                pos_task = asyncio.create_task(self._gripper_pos())
                images, _ = await self.source.get_images()
                pos = await pos_task
                img = next((i for i in images if str(i.mime_type) in ("image/jpeg", "image/png")), None)
                if img is None:
                    await asyncio.sleep(0.1)
                    continue
                bgr = cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
                target = self.target
                if self.use_tracker:
                    mask, score = await asyncio.to_thread(self.tracker.track, bgr, PROMPTS[target][0])
                else:
                    mask, score, phrase, _, _ = await asyncio.to_thread(
                        self.seg.segment_target, bgr, PROMPTS[target], self.threshold, self.confident, 1)
                h, w = bgr.shape[:2]
                keep = np.zeros((h, w), bool)
                now = time.time()
                held = False
                if mask is not None and mask.any():
                    m = fill_enclosed(keep_largest_near(mask.astype(bool), self.prev))
                    self.prev, self.last_good = m, now
                elif self.prev is not None and now - getattr(self, "last_good", 0) < self.hold_s:
                    # Missed this frame (e.g. object filling the view at grasp time): keep the last
                    # good mask. Per-frame dropouts made the policy's input flicker between the
                    # object and all-grey -> jerky motion. Training masks (video tracking) never drop.
                    m, held, score = self.prev, True, 0.0
                else:
                    m, score = None, 0.0
                if m is not None:
                    keep = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                keep |= finger_mask(h, w, pos)
                policy = np.empty_like(bgr)
                policy[:] = BG_GREY
                policy[keep] = bgr[keep]
                ok, jpg = cv2.imencode(".jpg", policy, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if ok:
                    self.latest = jpg.tobytes()
                dt = time.perf_counter() - t0
                self.status.update(target=target, score=round(float(score), 3), found=bool(score > 0), held=held,
                                   fps=round(1 / dt, 2), gripper_pos=pos, frames=self.status["frames"] + 1)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.status["last_error"] = str(e)
                LOG.warning(f"masking loop: {e}")
                await asyncio.sleep(0.5)

    async def get_images(self, *, filter_source_names: Optional[Sequence[str]] = None,
                         extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None,
                         **kwargs) -> Tuple[Sequence[NamedImage], ResponseMetadata]:
        for _ in range(100):  # first frames: wait up to ~10 s for SAM 3
            if self.latest is not None:
                break
            await asyncio.sleep(0.1)
        if self.latest is None:
            raise RuntimeError(f"no masked frame yet ({self.status.get('state')})")
        return [NamedImage(self.name, self.latest, CameraMimeType.JPEG)], ResponseMetadata()

    async def get_point_cloud(self, *, extra=None, timeout=None, **kwargs):
        raise NotImplementedError("masked camera has no point cloud")

    async def get_properties(self, *, timeout=None, **kwargs) -> Camera.Properties:
        return Camera.Properties(supports_pcd=False)

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None,
                         **kwargs) -> Mapping[str, ValueTypes]:
        if "target" in command:
            new = to_target(str(command["target"]))
            if new != self.target:
                self.target, self.prev, self.latest = new, None, None  # never serve the old target's view
            return {"target": self.target}
        return dict(self.status)

    async def close(self) -> None:
        if getattr(self, "_task", None):
            self._task.cancel()


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
