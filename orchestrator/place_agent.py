"""PlaceAgent: put the confirmed, held object into its designated slot and return home.

Execution, from the ACTUAL arm configuration (wherever the inspection left it):
    approach   above the object's slot (approach height by object ID)       move_gripper
    descend    straight down to the release height (rim level)               move_gripper, linear
    release    open the gripper - ONLY after descend succeeded - and wait     gripper set + read back
               until the read-back confirms it is open
    retreat    straight back up                                             move_gripper, linear
    home       planned move to the recorded home gripper pose, then a joint move to the exact
               saved home joints, verified within home_tolerance_deg
Any failed step stops the placement: no later step runs (a failed descent never releases; a failed
release never retreats), the item is not marked complete, and nothing else starts automatically.

Before each move a read-only `plan` from the live state checks feasibility (gripper theta 0, then 90;
approach height stepping down like the simulator). No trajectory is ever replayed from a file.

Box geometry (v1): `FixedBoxGeometry` uses the fixed physical box from config/placement.json. The
overhead box/flap detection is received and logged with every placement, but pixel contours are not a
calibrated 3D pose and one image does not give flap angles, so flap obstacles come from the explicit
`placement.flap_assumption` in config/mission.yaml. Swap the adapter when a calibrated box frame exists.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2

from .boxdetect import detect_bytes, draw
from .config import MissionConfig
from .motion_gate import MissionAborted, MotionGate
from .place_layout import Layout


@dataclass
class BoxObservation:
    found: bool
    summary: str
    mode: str = ""
    rim: list | None = None
    base: list | None = None
    flaps_found: list[str] = field(default_factory=list)
    flaps: dict[str, list] = field(default_factory=dict)
    image: str = ""
    annotated: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def observe_box(station, camera: str, log) -> BoxObservation:
    """Fresh raw overview-cam frame -> existing box/flap detector (calibrated fixed-base mode when
    config/box.yaml exists). Logs the `box` event the dashboard shows."""
    if hasattr(log, "camera"):
        log.camera = camera
    data, mime = await station.snapshot(camera)
    raw_path = log.save_image(data, mime, "box-raw")
    try:
        det, bgr = detect_bytes(data)
    except Exception as e:
        obs = BoxObservation(False, f"box not found (detector error: {e})", image=raw_path, error=str(e))
        log("box", summary=obs.summary, found=False, image=raw_path)
        return obs
    ok, png = cv2.imencode(".png", draw(bgr, det))
    annotated = log.save_image(png.tobytes(), "image/png", "box-detected") if ok else ""
    obs = BoxObservation(
        found=det.found, summary=det.summary(), mode=det.mode,
        rim=det.rim.polygon if det.rim else None, base=det.base.polygon if det.base else None,
        flaps_found=[n for n, r in det.flaps.items() if r.found],
        flaps={n: r.polygon for n, r in det.flaps.items() if r.found},
        image=raw_path, annotated=annotated)
    log("box", summary=obs.summary, found=obs.found, base=obs.base, rim=obs.rim, flaps=obs.flaps,
        image=raw_path, annotated=annotated)
    return obs


class FixedBoxGeometry:
    """Box/flap geometry adapter for the first version: the fixed physical layout + an explicit flap
    assumption + selected workcell obstacles. The observation is recorded, not turned into 3D."""

    name = "fixed-box-v1"

    def __init__(self, layout: Layout, cfg: MissionConfig):
        self.layout = layout
        self.flaps = cfg.flap_assumption
        self.workcell = list(cfg.workcell_obstacles)

    def obstacles(self, obs: BoxObservation | None) -> list[dict]:
        return self.layout.box_obstacles(self.flaps) + self.layout.workcell(self.workcell)

    def describe(self, obs: BoxObservation | None) -> dict[str, Any]:
        L = self.layout
        return {"adapter": self.name, "box_near_corner": [L.box_x0, L.y_sign * L.box_y0],
                "box_size": [L.box_lx, L.box_ly, L.box_h], "y_sign": L.y_sign, "table_top": L.table_top,
                "flap_assumption": self.flaps, "workcell": self.workcell,
                "observation_used_for": "logging only (pixel contours are not a calibrated 3D pose)",
                "observed_flaps": obs.flaps_found if obs else None}


@dataclass
class PlaceStep:
    name: str
    ok: bool
    seconds: float
    detail: str = ""


@dataclass
class PlaceResult:
    object_id: str
    slot: int | None
    ok: bool = False
    theta: float | None = None
    approach_height: float | None = None
    steps: list[PlaceStep] = field(default_factory=list)
    failed_step: str = ""
    error: str = ""
    released: bool = False      # release command was sent
    home: bool = False          # ended at the exact saved home joints

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlacementFailed(RuntimeError):
    def __init__(self, step: str, detail: str):
        super().__init__(f"{step}: {detail}")
        self.step, self.detail = step, detail


class PlaceAgent:
    def __init__(self, gate: MotionGate, layout: Layout, cfg: MissionConfig, log, home: list[float],
                 home_pose: dict | None = None, geometry: FixedBoxGeometry | None = None):
        self.gate = gate
        self.layout = layout
        self.cfg = cfg
        self.log = log
        self.home = list(home)
        self.home_pose = home_pose
        self.geometry = geometry or FixedBoxGeometry(layout, cfg)

    def _linear(self) -> dict:
        return {"line_tolerance_mm": self.cfg.linear_line_tolerance_mm,
                "orientation_tolerance_deg": self.cfg.linear_orientation_tolerance_deg}

    async def place(self, object_id: str, obs: BoxObservation | None) -> PlaceResult:
        slot = self.layout.slots.get(object_id)
        res = PlaceResult(object_id, slot.slot if slot else None)
        try:
            if slot is None:
                raise PlacementFailed("plan", f"no slot for {object_id!r} in {self.layout.source}")
            obstacles = self.geometry.obstacles(obs)
            offset = tuple(self.cfg.grasp_offset_mm.get(object_id, (0.0, 0.0, 0.0)))
            start = await self.gate.joints()
            self.log("place_plan", object=object_id, slot=slot.slot, start_joints=[round(j, 3) for j in start],
                     target=self.layout.slot_target(object_id, grasp_offset=offset),
                     heights=self.layout.approach_heights(object_id), thetas=self.layout.thetas,
                     grasp_offset=list(offset), geometry=self.geometry.describe(obs),
                     box_observation=obs.to_dict() if obs else None,
                     obstacles=[o["label"] for o in obstacles])
            theta, h = await self._choose_approach(object_id, offset, obstacles)
            res.theta, res.approach_height = theta, h
            tg = self.layout.slot_target(object_id, approach_height=h, grasp_offset=offset)
            down = self.layout.down(theta)
            above, release = {**tg["above"], **down}, {**tg["release"], **down}

            await self._move(res, "approach", above, obstacles, linear=False)
            await self._move(res, "descend", release, obstacles, linear=True)
            await self._release(res)
            await self._move(res, "retreat", above, obstacles, linear=True)
            await self._return_home(res, obstacles)
            res.ok = True
        except PlacementFailed as e:
            res.failed_step, res.error = e.step, e.detail
        finally:
            self.log("place_result", **{k: v for k, v in res.to_dict().items() if k != "steps"},
                     steps=[asdict(s) for s in res.steps])
        return res

    async def _choose_approach(self, object_id: str, offset, obstacles) -> tuple[float, float]:
        thetas, heights = self.layout.thetas, self.layout.approach_heights(object_id)
        if not self.cfg.plan_check:
            return thetas[0], heights[0]
        tried = []
        for theta in thetas:
            for h in heights:
                tg = self.layout.slot_target(object_id, approach_height=h, grasp_offset=offset)
                r = await self.gate.plan_gripper({**tg["above"], **self.layout.down(theta)}, obstacles, None,
                                                 timeout=self.cfg.plan_timeout_s, label="approach")
                tried.append({"theta": theta, "height": h, "ok": r.get("ok"), "error": r.get("error")})
                if r.get("ok"):
                    self.log("place_approach_chosen", object=object_id, theta=theta, approach_height=h,
                             tried=len(tried))
                    return theta, h
        self.log("place_approach_infeasible", object=object_id, tried=tried[-6:])
        raise PlacementFailed("approach", f"no feasible approach over slot (tried {len(tried)} theta/height pairs)")

    async def _move(self, res: PlaceResult, name: str, pose: dict, obstacles: list[dict], linear: bool) -> None:
        t0 = time.monotonic()
        lin = self._linear() if linear else None
        if linear and self.cfg.plan_check:
            r = await self.gate.plan_gripper(pose, obstacles, lin, timeout=self.cfg.plan_timeout_s, label=name)
            if not r.get("ok"):
                if not self.cfg.allow_unconstrained_fallback:
                    self._step(res, name, False, t0, f"no straight-line plan: {r.get('error')}")
                    raise PlacementFailed(name, f"no straight-line plan ({r.get('error')})")
                r2 = await self.gate.plan_gripper(pose, obstacles, None, timeout=self.cfg.plan_timeout_s, label=name)
                if not r2.get("ok"):
                    self._step(res, name, False, t0, f"no plan: {r2.get('error')}")
                    raise PlacementFailed(name, f"no plan ({r2.get('error')})")
                lin = None
                self.log("place_linear_fallback", step=name)
        try:
            ok = await self.gate.move_gripper(pose, obstacles, lin, timeout=self.cfg.move_timeout_s, label=name)
        except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted):
            raise
        except Exception as e:
            self._step(res, name, False, t0, f"{type(e).__name__}: {e}")
            raise PlacementFailed(name, f"{type(e).__name__}: {e}") from e
        self._step(res, name, ok, t0, "straight line" if lin else "")
        if not ok:
            raise PlacementFailed(name, "motion service reported failure")

    async def _release(self, res: PlaceResult) -> None:
        t0 = time.monotonic()
        self.log("place_release_start", object=res.object_id)
        try:
            await self.gate.gripper_set(self.cfg.gripper_open_value)
            res.released = True
            deadline = time.monotonic() + self.cfg.gripper_release_timeout_s
            pos = None
            while True:
                pos = (await self.gate.gripper_get()).get(self.cfg.gripper_read_key)
                if pos is not None and float(pos) >= self.cfg.gripper_open_reached:
                    break
                if time.monotonic() > deadline:
                    raise PlacementFailed("release", f"gripper read {pos} after "
                                          f"{self.cfg.gripper_release_timeout_s:.0f}s, open needs >= "
                                          f"{self.cfg.gripper_open_reached:g}")
                await asyncio.sleep(0.25)
        except PlacementFailed as e:
            self._step(res, "release", False, t0, e.detail)
            raise
        except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted):
            raise
        except Exception as e:
            self._step(res, "release", False, t0, f"{type(e).__name__}: {e}")
            raise PlacementFailed("release", f"{type(e).__name__}: {e}") from e
        self._step(res, "release", True, t0, f"gripper {pos}")

    async def _return_home(self, res: PlaceResult, obstacles: list[dict]) -> None:
        t0 = time.monotonic()
        try:
            if self.home_pose:
                ok = await self.gate.move_gripper(self.home_pose, obstacles, None,
                                                  timeout=self.cfg.move_timeout_s, label="home")
                if not ok:
                    raise PlacementFailed("home", "planned move toward home failed")
            await self.gate.move_joints(self.home)
            j = await self.gate.joints()
            off = max(abs(a - b) for a, b in zip(j, self.home))
            if off > self.layout.home_tol_deg:
                raise PlacementFailed("home", f"arm {off:.2f} deg from the saved home joints")
        except PlacementFailed as e:
            self._step(res, "home", False, t0, e.detail)
            raise
        except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted):
            raise
        except Exception as e:
            self._step(res, "home", False, t0, f"{type(e).__name__}: {e}")
            raise PlacementFailed("home", f"{type(e).__name__}: {e}") from e
        res.home = True
        self._step(res, "home", True, t0, "exact home joints")

    def _step(self, res: PlaceResult, name: str, ok: bool, t0: float, detail: str = "") -> None:
        st = PlaceStep(name, bool(ok), round(time.monotonic() - t0, 2), detail)
        res.steps.append(st)
        self.log("place_step", object=res.object_id, slot=res.slot, step=name, ok=st.ok, seconds=st.seconds,
                 detail=detail)
