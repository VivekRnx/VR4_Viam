"""One pick: prepare the policy camera, run the object's controller, and shut it down safely.

Camera:  set the registered target + training view on cam-masked, then wait for a NEW frame that
         reports that target and view (switching resets the camera's cached frame).
Controller lifecycle (both implementations):
  pre-status (refuse to start a controller that is already running - it may be a teammate's run)
  -> start (ok:false or an exception = start rejected)
  -> poll until a terminal state that belongs to THIS run:
       vr4   state done + result picked            -> PICKED      (clean: go inspect)
             state done + result missed:*          -> MISSED      (retryable; no inspection)
             state error / done+stopped / stopped  -> ERROR / EXTERNAL_STOP
             our time budget                       -> TIMEOUT     (retryable)
       stock running -> not running                -> ENDED       (clean)
             our time budget (normal end)          -> BUDGET      (clean)
             error field                           -> ERROR
       never started within startup_timeout_s      -> STARTUP_TIMEOUT
  -> the terminal status is kept BEFORE stop changes it
  -> stop, then confirm: controller not running and arm not moving. Not quiescent = failure.
A stopped/idle state alone is never a successful pick.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .config import MissionConfig, Skill
from .motion_gate import MotionGate
from .station import _is_running


class End(str, Enum):
    PICKED = "picked"
    ENDED = "ended"
    BUDGET = "budget_elapsed"
    MISSED = "missed"
    TIMEOUT = "timeout"
    START_REJECTED = "start_rejected"
    STARTUP_TIMEOUT = "startup_timeout"
    ERROR = "controller_error"
    EXTERNAL_STOP = "external_stop"
    CANCELLED = "cancelled"


CLEAN = {End.PICKED, End.ENDED, End.BUDGET}
RETRYABLE = {End.MISSED, End.TIMEOUT}


class CameraNotReady(RuntimeError):
    pass


@dataclass
class ControllerOutcome:
    end: End
    controller: str
    task: str
    seconds: float = 0.0
    detail: str = ""
    start_response: dict[str, Any] = field(default_factory=dict)
    terminal_status: dict[str, Any] = field(default_factory=dict)   # captured before stop
    stop_status: dict[str, Any] = field(default_factory=dict)
    quiescent: bool = True
    policy_attempts: int = 0

    @property
    def clean(self) -> bool:
        return self.end in CLEAN

    @property
    def retryable(self) -> bool:
        return self.end in RETRYABLE

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["end"] = self.end.value
        return d


def _strip(st: dict[str, Any]) -> dict[str, Any]:
    """Status without the noisy event list (kept for the log, compared for freshness)."""
    return {k: v for k, v in st.items() if k not in ("events", "measured_fps")}


class PickRunner:
    def __init__(self, gate: MotionGate, cfg: MissionConfig, log):
        self.gate = gate
        self.cfg = cfg
        self.log = log

    # ------------------------------------------------------------------ camera
    async def prepare_camera(self, skill: Skill) -> dict[str, Any]:
        """Select the object's mask target + training view and wait for a fresh matching frame."""
        cam, target, view = skill.masked_camera, skill.target, skill.camera_view
        if not cam:
            return {"camera": None, "note": "skill has no masked camera"}
        cmd: dict[str, Any] = {"target": target}
        if view:
            cmd["view"] = view
        try:
            resp = await self.gate.camera_command(cam, cmd)
        except Exception as e:
            raise CameraNotReady(f"{cam}: switching to {cmd} failed: {e}") from e
        if resp.get("target") != target or (view and resp.get("view") != view):
            raise CameraNotReady(f"{cam} reports target={resp.get('target')!r} view={resp.get('view')!r}, "
                                 f"wanted {target!r}/{view or 'any'!r} (deployed camera too old?)")
        first = await self.gate.camera_status(cam)
        frames0 = int(first.get("frames") or 0)
        deadline = time.monotonic() + self.cfg.fresh_frame_timeout_s
        while True:
            st = await self.gate.camera_status(cam)
            if (st.get("target") == target and (not view or st.get("view") == view)
                    and int(st.get("frames") or 0) > frames0):
                return {"camera": cam, "target": target, "view": st.get("view"), "frames": st.get("frames"),
                        "fps": st.get("fps"), "found": st.get("found")}
            if time.monotonic() > deadline:
                raise CameraNotReady(f"{cam}: no fresh {target}/{view or '-'} frame within "
                                     f"{self.cfg.fresh_frame_timeout_s:.0f}s (status {_strip(st)})")
            await asyncio.sleep(min(self.cfg.poll_s, 0.25))

    # ------------------------------------------------------------------ controller
    async def run(self, skill: Skill, max_seconds: float, attempt: int = 1) -> ControllerOutcome:
        ctl, task, kind = skill.controller, skill.task, skill.controller_kind
        out = ControllerOutcome(End.ERROR, ctl, task)
        pre = await self.gate.status(ctl)
        if _is_running(pre):
            out.end, out.detail = End.START_REJECTED, f"{ctl} is already running (not started, not stopped)"
            out.terminal_status = _strip(pre)
            return out
        self.log("pick_start", object=skill.id, controller=ctl, controller_kind=kind, policy=skill.policy,
                 task=task, attempt=attempt, budget_s=round(max_seconds, 1))
        t0 = time.monotonic()
        started = False
        try:
            try:
                resp = await self.gate.start_controller(ctl, task)
                started = True
            except Exception as e:
                # unknown whether it started: report a rejection, but still stop + confirm below
                out.start_response = {"exception": f"{type(e).__name__}: {e}"}
                out.end, out.detail = End.START_REJECTED, f"start raised {type(e).__name__}: {e}"
                started = True
                return out
            out.start_response = dict(resp)
            if resp.get("ok") is False or resp.get("error"):
                # explicit rejection: nothing of ours is running - don't stop (it may be someone else's run)
                out.end, out.detail = End.START_REJECTED, str(resp.get("error") or "start returned ok:false")
                started = False
                self.gate.controller_quiescent(ctl)
                return out
            await self._wait_terminal(skill, out, pre, t0, max_seconds)
            return out
        except asyncio.CancelledError:
            out.end, out.detail = End.CANCELLED, "cancelled by the operator"
            raise
        finally:
            out.seconds = round(time.monotonic() - t0, 2)
            if started:
                await asyncio.shield(self._shutdown(ctl, out))
            out.policy_attempts = self._attempts_used(skill, out)
            self.log("pick_end", object=skill.id, controller=ctl, end=out.end.value, detail=out.detail,
                     seconds=out.seconds, quiescent=out.quiescent, policy_attempts=out.policy_attempts,
                     terminal_status=out.terminal_status, status_raw=out.stop_status)

    async def _wait_terminal(self, skill: Skill, out: ControllerOutcome, pre: dict, t0: float,
                             max_seconds: float) -> None:
        kind, ctl = skill.controller_kind, skill.controller
        pre_s = _strip(pre)
        seen_running = False
        while True:
            if self.gate.closed:
                out.end, out.detail = End.CANCELLED, f"mission stopped ({self.gate.closed_reason})"
                return
            st = await self.gate.status(ctl)
            elapsed = time.monotonic() - t0
            running = _is_running(st)
            seen_running |= running
            fresh = seen_running or _strip(st) != pre_s
            state = str(st.get("state", "")).lower()
            if not running and fresh:
                if state == "error" or (kind == "stock" and st.get("error")):
                    out.end, out.detail = End.ERROR, str(st.get("last_error") or st.get("error") or "error")
                    out.terminal_status = _strip(st)
                    return
                if kind == "vr4" and state == "done":
                    result = str(st.get("result") or "")
                    out.terminal_status = _strip(st)
                    if result == "picked":
                        out.end, out.detail = End.PICKED, "controller reports picked"
                    elif result.startswith("missed"):
                        out.end, out.detail = End.MISSED, result
                    elif result == "stopped":
                        out.end, out.detail = End.EXTERNAL_STOP, "controller run was stopped by someone else"
                    else:
                        out.end, out.detail = End.ERROR, f"unknown terminal result {result!r}"
                    return
                if kind == "vr4" and state == "stopped":
                    out.end, out.detail = End.EXTERNAL_STOP, "controller stopped without our stop command"
                    out.terminal_status = _strip(st)
                    return
                if kind == "stock" and seen_running:
                    out.end, out.detail = End.ENDED, "controller stopped by itself"
                    out.terminal_status = _strip(st)
                    return
            if not seen_running and elapsed > self.cfg.startup_timeout_s:
                out.end, out.detail = End.STARTUP_TIMEOUT, f"no sign of the run after {elapsed:.1f}s"
                out.terminal_status = _strip(st)
                return
            if elapsed > max_seconds:
                out.terminal_status = _strip(st)
                if kind == "stock":
                    out.end, out.detail = End.BUDGET, f"time budget {max_seconds:.0f}s reached (normal end)"
                else:
                    out.end, out.detail = End.TIMEOUT, f"no terminal state within {max_seconds:.0f}s"
                return
            await asyncio.sleep(self.cfg.poll_s)

    async def _shutdown(self, ctl: str, out: ControllerOutcome) -> None:
        """Stop the controller and confirm it and the arm are quiescent before anything else moves."""
        try:
            out.stop_status = dict(await self.gate.stop_controller(ctl))
        except Exception as e:
            out.stop_status = {"stop_error": f"{type(e).__name__}: {e}"}
        deadline = time.monotonic() + self.cfg.stop_timeout_s
        quiet = False
        while time.monotonic() < deadline:
            try:
                if not _is_running(await self.gate.status(ctl)):
                    quiet = True
                    break
            except Exception:
                pass
            await asyncio.sleep(min(self.cfg.poll_s, 0.25))
        if quiet:
            deadline = time.monotonic() + self.cfg.arm_settle_timeout_s
            quiet = False
            while time.monotonic() < deadline:
                try:
                    if not await self.gate.arm_is_moving():
                        quiet = True
                        break
                except Exception:
                    quiet = True  # no is_moving support: the controller already confirmed it stopped
                    break
                await asyncio.sleep(min(self.cfg.poll_s, 0.25))
        out.quiescent = quiet
        if quiet:
            self.gate.controller_quiescent(ctl)

    @staticmethod
    def _attempts_used(skill: Skill, out: ControllerOutcome) -> int:
        if out.end in (End.START_REJECTED,):
            return 0
        if skill.controller_kind == "vr4":
            n = out.terminal_status.get("attempt")
            try:
                return max(1, int(n)) if n else max(1, skill.inner_attempts)
            except (TypeError, ValueError):
                return max(1, skill.inner_attempts)
        return 1
