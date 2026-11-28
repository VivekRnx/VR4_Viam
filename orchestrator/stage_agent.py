"""StageAgent: owns one pack mission from the user's order to the final home pose.

    order -> preflight (config + read-only live checks; no motion)
          -> HOME (exact saved joints)
          -> loop while requested items are unfinished:
               OBSERVE   fresh raw wrist frame (cam) from home -> brain scene (structured, catalog ids)
                         -> next requested, unfinished, visible object (revalidated against the order)
               PICK      that object's registered controller: camera target/view + fresh frame,
                         start -> terminal state -> stop -> quiescent
                           missed/timeout     -> home, retry the same object (within its budget)
               TRANSIT   home (grasp held - no gripper command) -> saved INSPECTION pose
               INSPECT   fresh raw overview-cam frame -> near-camera visibility {"picked": bool}
                           false              -> home, retry the same object (within its budget)
               BOX       fresh overview-cam frame -> existing box/flap detector
               PLACE     PlaceAgent: object's slot, approach -> descend -> release -> retreat -> home
               item completed only after placement execution AND the exact home return
          -> DONE when every requested item is completed and the arm is at the saved home joints

Deterministic transitions; the LLM only reports what it sees (catalog ids) and answers the binary
grasp question. It never produces joint angles, poses or commands. Failure (execution error, retries
exhausted, preflight), incomplete (requested items not visible, time budget) and aborted (operator)
are distinct outcomes, and none of them reports the order as complete.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from .brain import GraspCheckError
from .config import (MissionConfig, Settings, Skill, load_mission_config, load_pose, pick_objects)
from .mission import ItemState, ItemStatus, MissionResult, MissionState, MissionStatus, Stage
from .motion_gate import MissionAborted, MissionBusy, MotionGate, mission_lock
from .order import parse_order
from .lid_agent import LidAgent
from .pick_runner import CameraNotReady, End, PickRunner
from .place_agent import PlaceAgent, observe_box
from .place_layout import Layout, load_layout
from .station import _is_running


class MissionFailed(RuntimeError):
    pass


class MissionIncomplete(RuntimeError):
    pass


def max_joint_offset(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def config_problems(requested: list[str], skills: dict[str, Skill], layout: Layout, cfg: MissionConfig,
                    home: list[float] | None, inspect: list[float] | None,
                    require_inspect: bool = True, require_pick: bool = True) -> list[str]:
    """Everything that blocks this order, from configuration alone (no robot calls)."""
    p: list[str] = []
    objects = pick_objects(skills)
    for oid in requested:
        s = objects.get(oid)
        if s is None:
            p.append(f"{oid}: not a pick object in config/skills.yaml")
            continue
        if require_pick and not s.deployed:
            why = s.unavailable_reason or "policy/controller binding is empty in config/skills.yaml"
            p.append(f"{oid}: no deployed pick policy ({why})")
        if require_pick and s.deployed and not s.masked_camera:
            p.append(f"{oid}: no masked_camera configured for its policy")
        if oid not in layout.slots:
            p.append(f"{oid}: no placement slot in {layout.source}")
    if home is None:
        p.append("home pose not set in config/poses.yaml (python -m orchestrator save-pose home)")
    if require_inspect and inspect is None:
        p.append("inspection pose not recorded: put the gripper where overview-cam sees it, then "
                 "`python -m orchestrator save-pose inspect` (config/poses.yaml `inspect`)")
    elif require_inspect and home is not None and max_joint_offset(home, inspect) < 1.0:
        p.append("inspection pose equals home: home does not show the gripper to overview-cam")
    p += [f"placement layout: {e}" for e in layout.validate()]
    p += [f"config/mission.yaml: {e}" for e in cfg.problems()]
    return p


class StageAgent:
    def __init__(self, station, brain, settings: Settings, skills: dict[str, Skill], log, *,
                 mission_cfg: MissionConfig | None = None, layout: Layout | None = None,
                 home: list[float] | None = None, inspect: list[float] | None = None,
                 mission_id: str = "", inspect_note: str = ""):
        self.station = station
        self.brain = brain
        self.s = settings
        self.skills = skills
        self.objects = pick_objects(skills)
        self.log = log
        self.cfg = mission_cfg or load_mission_config()
        self.layout = layout or load_layout()
        self.home = home if home is not None else load_pose("home")
        self.inspect = inspect if inspect is not None else load_pose("inspect")
        self.inspect_note = inspect_note
        self.gate = MotionGate(station)
        self.runner = PickRunner(self.gate, self.cfg, log)
        self.mission_id = mission_id or time.strftime("m%H%M%S")
        self.state: MissionState | None = None
        self.home_pose: dict | None = None
        self._deadline = 0.0

    # ------------------------------------------------------------------ public
    def request_abort(self, reason: str = "operator abort") -> None:
        """Synchronous: from this moment no motion, gripper write or controller start is accepted."""
        self.gate.close(reason)
        self.log("mission_abort_requested", reason=reason)

    async def run(self, order: str) -> MissionResult:
        lock = mission_lock(self.station)
        if lock.locked():
            raise MissionBusy("another mission is running on this station")
        async with lock:
            return await self._run(order)

    # ------------------------------------------------------------------ mission
    async def _run(self, order: str) -> MissionResult:
        st = self.state = MissionState(order, mission_id=self.mission_id)
        self._deadline = time.monotonic() + self.cfg.time_budget_s
        req = parse_order(order, self.objects)
        st.requested = list(req.requested)
        st.close_lid = req.close_lid
        for oid in st.requested:
            sk, slot = self.objects[oid], self.layout.slots.get(oid)
            st.items[oid] = ItemState(oid, sk.item or oid, slot.slot if slot else None,
                                      controller=sk.controller, policy=sk.policy)
        self.log("mission_start", mission=self.mission_id, order=order, requested=st.requested,
                 close_lid=st.close_lid,
                 workflow='inspect_place' if req.inspect_place else ('close_only' if req.close_only else 'pack'),
                 budget_s=self.cfg.time_budget_s, layout=self.layout.source, mission_config=self.cfg.source,
                 brain_model=getattr(self.s, "model", ""), grasp_model=getattr(self.s, "fast_model", ""),
                 note=self.inspect_note or None)
        self._publish()
        try:
            await self._preflight(req)
            await self._home("mission start")
            try:
                self.home_pose = await self.gate.gripper_pose()
            except Exception as e:  # placement then returns with the joint move only
                self.log("home_pose_unavailable", error=repr(e)[:200])
            self.placer = PlaceAgent(self.gate, self.layout, self.cfg, self.log, self.home, self.home_pose)
            if req.inspect_place:
                await self._inspect_and_place(st.requested[0], retry_pick=False)
            else:
                while st.pending():
                    await self._one_item()
            if req.close_only:
                self._stage(Stage.BOX)
                obs = await observe_box(self.gate, self.s.scene_cam, self.log)
                if not obs.found and self.cfg.box_require_found:
                    raise MissionFailed('box observation failed; lid closing not started')
            if st.close_lid:
                await self._close_lid()
            st.stage = Stage.FINISHED
            await self._verify_home("final")
            return self._finish(MissionStatus.DONE, "lid closing routine completed" if req.close_only else "all requested items placed")
        except MissionIncomplete as e:
            return self._finish(MissionStatus.INCOMPLETE, str(e))
        except MissionFailed as e:
            self.gate.close(f"failed: {e}")
            return self._finish(MissionStatus.FAILED, str(e))
        except MissionAborted as e:
            await self._stop_everything()
            return self._finish(MissionStatus.ABORTED, str(e))
        except asyncio.CancelledError:
            self.gate.close("cancelled")
            await asyncio.shield(self._stop_everything())
            self._finish(MissionStatus.ABORTED, "cancelled by the operator")
            raise
        except Exception as e:
            self.gate.close(f"error: {e!r}")
            await asyncio.shield(self._stop_everything())
            self.log("mission_error", error=repr(e)[:400], stage=st.stage.value)
            return self._finish(MissionStatus.FAILED, f"{type(e).__name__} during {st.stage.value}: {e}"[:300])

    async def _preflight(self, req) -> None:
        st = self.state
        self._stage(Stage.PREFLIGHT)
        problems = list(req.rejected)
        if not req.requested and not req.close_only:
            problems.append("no catalog object recognised in the order")
        problems += config_problems(req.requested, self.skills, self.layout, self.cfg, self.home, self.inspect,
                                    require_inspect=not req.close_only, require_pick=not req.inspect_place)
        if req.close_lid and not self.layout.lid:
            problems.append(f"lid closing requested but {self.layout.source} has no `lid` section")
        if not problems:
            problems += await self._live_checks([] if req.inspect_place else req.requested)
            if req.close_only or req.inspect_place:
                names = {r['name'] for r in await self.station.resource_names()}
                for name in (self.s.arm, self.s.gripper, self.s.motion, self.s.scene_cam):
                    if name not in names:
                        problems.append(f'{name}: required for this operation but not found')
                for name in sorted(n for n in names if n.startswith('controller')):
                    if _is_running(await self.station.status(name)):
                        problems.append(f'{name}: already running; operation refused')
                if await self.station.arm_is_moving():
                    problems.append('arm is already moving; operation refused')
        self.log("preflight", ok=not problems, problems=problems, requested=st.requested)
        if problems:
            raise MissionFailed("preflight: " + "; ".join(problems))

    async def _live_checks(self, requested: list[str]) -> list[str]:
        """Read-only: the requested objects' policy/controller services exist and their policies are loaded."""
        p = []
        try:
            names = {r["name"] for r in await self.station.resource_names()}
        except Exception as e:
            return [f"could not list station resources: {e!r}"[:200]]
        for oid in requested:
            sk = self.objects[oid]
            for svc in (sk.policy, sk.controller, sk.masked_camera):
                if svc and svc not in names:
                    p.append(f"{oid}: resource {svc!r} not found on the station")
            if sk.policy in names:
                try:
                    ps = await self.station.status(sk.policy)
                    if str(ps.get("state", "")).lower() != "ready":
                        p.append(f"{oid}: {sk.policy} state={ps.get('state')!r} error={ps.get('error')!r}")
                except Exception as e:
                    p.append(f"{oid}: {sk.policy} status failed: {e!r}"[:200])
            if sk.controller in names:
                try:
                    if _is_running(await self.station.status(sk.controller)):
                        p.append(f"{oid}: {sk.controller} is already running")
                except Exception as e:
                    p.append(f"{oid}: {sk.controller} status failed: {e!r}"[:200])
        return p

    async def _one_item(self) -> None:
        st = self.state
        if self._remaining() < self.cfg.min_attempt_s:
            raise MissionIncomplete(f"mission time budget ({self.cfg.time_budget_s:.0f}s) left "
                                    f"{self._remaining():.0f}s - not starting another pick")
        oid = await self._observe_and_select()
        item, sk = st.items[oid], self.objects[oid]
        item.status, item.attempts, st.current = ItemStatus.CURRENT, item.attempts + 1, oid
        self.log("item_selected", object=oid, attempt=item.attempts, policy_attempts=item.policy_attempts,
                 controller=sk.controller, policy=sk.policy, slot=item.slot,
                 remaining=[i for i in st.pending() if i != oid])
        self._publish()

        # ---------------- pick
        self._stage(Stage.PICK)
        await self._at_home_for_pick()
        try:
            cam = await self.runner.prepare_camera(sk)
        except CameraNotReady as e:
            raise MissionFailed(f"{oid}: policy camera not ready: {e}")
        self.log("camera_ready", object=oid, **cam)
        budget = min(sk.max_seconds, max(5.0, self._remaining()))
        out = await self.runner.run(sk, budget, attempt=item.attempts)
        item.policy_attempts += out.policy_attempts
        item.last_controller_end = out.end.value
        self._publish()
        if not out.quiescent:
            raise MissionFailed(f"{oid}: {sk.controller} did not stop cleanly ({out.detail}); no further motion")
        if out.end == End.CANCELLED:
            raise MissionAborted("cancelled during the pick")
        if out.retryable:
            self.log("pick_missed", object=oid, end=out.end.value, detail=out.detail)
            await self._retry_or_fail(item, sk, f"controller {out.end.value} ({out.detail})")
            return
        if not out.clean:
            item.status, item.failure = ItemStatus.FAILED, f"{out.end.value}: {out.detail}"
            raise MissionFailed(f"{oid}: {sk.controller} {out.end.value}: {out.detail}")

        await self._inspect_and_place(oid, retry_pick=True)

    async def _inspect_and_place(self, oid: str, retry_pick: bool) -> None:
        st = self.state
        item, sk = st.items[oid], self.objects[oid]
        item.status, st.current = ItemStatus.CURRENT, oid
        self._publish()
        # No gripper command on transit; preserve the existing grasp.
        self._stage(Stage.TRANSIT)
        await self._goto("home", self.home, reason=f"carry {oid} (grasp held)")
        await self._goto("inspect", self.inspect, reason=f"show {oid} to overview-cam")
        self._stage(Stage.INSPECT)
        await asyncio.sleep(self.cfg.inspection_settle_s)
        picked = await self._grasp_check(sk, item)
        if not picked:
            item.status = ItemStatus.PENDING
            if not retry_pick:
                raise MissionFailed(f'{oid}: not visible close to the inspection camera; placement not started')
            await self._retry_or_fail(item, sk, "object not visible close to the inspection camera")
            return

        # ---------------- box + placement
        self._stage(Stage.BOX)
        if self.cfg.box_capture_from == "home":
            await self._goto("home", self.home, reason="clear overview-cam for the box image")
        obs = await observe_box(self.gate, self.s.scene_cam, self.log)
        if not obs.found and self.cfg.box_require_found:
            item.failure = f"box not found in overview-cam ({obs.summary})"
            raise MissionFailed(f"{oid}: {item.failure}; the object is still held, nothing was released")
        self._stage(Stage.PLACE)
        res = await self.placer.place(oid, obs)
        item.placement = res.to_dict()
        self._publish()
        if not res.ok:
            item.status, item.failure = ItemStatus.FAILED, f"placement {res.failed_step}: {res.error}"
            raise MissionFailed(f"{oid}: placement failed at {res.failed_step} ({res.error}); "
                                f"{'released' if res.released else 'not released'}; no automatic recovery")
        item.status, st.current = ItemStatus.COMPLETED, None
        st.home_verified = res.home
        self.log("item_completed", object=oid, slot=item.slot, attempts=item.attempts,
                 policy_attempts=item.policy_attempts, completed=st.completed(), remaining=st.pending())
        self._publish()

    async def _close_lid(self) -> None:
        """All requested items are placed and the arm is home: push the four flaps shut, then home."""
        st = self.state
        self._stage(Stage.LID)
        await self._verify_home("before closing the lid")
        res = await LidAgent(self.gate, self.layout, self.cfg, self.log, self.home, self.home_pose).close()
        st.lid = res.to_dict()
        self._publish()
        if not res.ok:
            raise MissionFailed(f"lid closing stopped at {res.failed_flap} '{res.failed_leg}': {res.error}; "
                                f"items placed: {', '.join(st.completed())}; arm left where it stopped")

    async def _observe_and_select(self) -> str:
        st = self.state
        self._stage(Stage.OBSERVE)
        await self._verify_home("observe")
        data, mime, path = await self._snap(self.s.wrist_cam, "scene")
        self.log("frame", camera=self.s.wrist_cam, image=path)
        scene = await self.brain.analyze_scene(st.order, data, mime, self.objects)
        pending = st.pending()   # unfinished requested ids, in the order the customer named them
        # revalidate against the catalog, the original order and the unfinished set; the customer's sequence
        # decides what comes next ("the pouch first, then the ball"), the scene only says what is visible
        seen = set(scene.targets) | set(scene.visible)
        visible_pending = [i for i in pending if i in seen]
        self.log("scene", visible=scene.visible, targets=scene.targets, missing=scene.missing, notes=scene.notes,
                 pending=pending, selectable=visible_pending, image=path)
        if not visible_pending:
            raise MissionIncomplete(f"requested item(s) not visible on the table: {', '.join(pending)}")
        return visible_pending[0]

    async def _grasp_check(self, sk: Skill, item: ItemState) -> bool:
        data, mime, path = await self._snap(self.s.scene_cam, f"{sk.id}-inspect-{item.attempts}")
        try:
            picked = await self.brain.grasp_check(data, mime, sk)
        except GraspCheckError as e:
            self.log("grasp_check_error", object=sk.id, attempt=item.attempts, error=str(e), image=path)
            item.failure = f"grasp check error: {e}"
            raise MissionFailed(f"{sk.id}: grasp check could not run ({e}); object may be held at the inspection pose")
        item.last_verdict = bool(picked)
        self.log("grasp_check", object=sk.id, attempt=item.attempts, picked=bool(picked), camera=self.s.scene_cam,
                 criterion='near_camera_visibility',
                 image=path, model=getattr(self.s, "fast_model", ""), pose="inspect")
        self._publish()
        return bool(picked)

    async def _retry_or_fail(self, item: ItemState, sk: Skill, why: str) -> None:
        item.status = ItemStatus.PENDING
        self.state.current = None
        can = item.policy_attempts + max(1, sk.inner_attempts) <= sk.total_policy_attempts
        self.log("pick_retry" if can else "pick_retries_exhausted", object=item.object_id, reason=why,
                 attempts=item.attempts, policy_attempts=item.policy_attempts,
                 max_policy_attempts=sk.total_policy_attempts)
        await self._goto("home", self.home, reason=f"retry {item.object_id}" if can else "after the last attempt")
        if not can:
            item.status, item.failure = ItemStatus.FAILED, why
            raise MissionFailed(f"{item.object_id}: not picked after {item.attempts} attempt(s) / "
                                f"{item.policy_attempts} policy run(s); last: {why}")
        self._publish()

    # ------------------------------------------------------------------ helpers
    def _remaining(self) -> float:
        return self._deadline - time.monotonic()

    def _stage(self, stage: Stage) -> None:
        self.state.stage = stage
        self.log("stage", stage=stage.value, object=self.state.current)
        self._publish()

    def _publish(self) -> None:
        if self.state:
            self.log("mission_state", **self.state.to_dict())

    async def _snap(self, camera: str, label: str) -> tuple[bytes, str, str]:
        if hasattr(self.log, "camera"):
            self.log.camera = camera
        data, mime = await self.gate.snapshot(camera)
        return data, mime, self.log.save_image(data, mime, label)

    async def _goto(self, name: str, joints: list[float] | None, reason: str = "") -> None:
        if not joints:
            raise MissionFailed(f"pose {name!r} is not set in config/poses.yaml")
        self.log("goto", pose=name, reason=reason)
        await self.gate.move_joints(joints)
        if name == "home":
            await self._verify_home(reason or "home")

    async def _home(self, reason: str) -> None:
        self._stage(Stage.HOME)
        try:
            await self.gate.stop_teleop()
        except MissionAborted:
            raise
        except Exception:
            pass
        await self._goto("home", self.home, reason=reason)

    async def _verify_home(self, why: str) -> None:
        j = await self.gate.joints()
        off = max_joint_offset(j, self.home)
        self.state.home_verified = off <= self.layout.home_tol_deg
        if not self.state.home_verified:
            raise MissionFailed(f"arm is {off:.2f} deg from the saved home joints ({why}); "
                                f"tolerance {self.layout.home_tol_deg} deg")

    async def _at_home_for_pick(self) -> None:
        j = await self.gate.joints()
        off = max_joint_offset(j, self.home)
        if off > self.cfg.start_tolerance_deg:
            raise MissionFailed(f"arm is {off:.2f} deg from home before the pick (limit "
                                f"{self.cfg.start_tolerance_deg} deg; controllers refuse > 15 deg)")

    async def _stop_everything(self) -> None:
        """Stop controllers this mission started and the arm. No homing, no gripper command."""
        for ctl in list(self.gate.active_controllers):
            try:
                await self.gate.stop_controller(ctl)
            except Exception:
                pass
        try:
            await self.station.stop_arm()
        except Exception:
            pass

    def _finish(self, status: MissionStatus, reason: str) -> MissionResult:
        st = self.state
        st.status, st.reason = status, reason
        if status != MissionStatus.DONE:
            for it in st.items.values():
                if it.status == ItemStatus.CURRENT:
                    it.status = ItemStatus.PENDING
        log_dir = ""
        if getattr(self.log, "dir", None) is not None:
            log_dir = str(self.log.dir)
        res = MissionResult(status, st.order, list(st.requested), st.completed(), st.remaining(), reason,
                            st.home_verified, st.elapsed(), [st.items[i].to_dict() for i in st.requested], log_dir,
                            lid_closed=bool(st.lid and st.lid.get("ok")))
        self._publish()
        self.log("mission_end", **{k: v for k, v in res.to_dict().items() if k != "items"})
        return res


def describe_result(res: MissionResult) -> dict[str, Any]:
    return res.to_dict()
