"""Run one skill (one trained policy + one task string) safely, with verify + retry.

Lifecycle of one attempt:
  home (optional) -> controller.start(task) -> poll status until
  (controller stops by itself | verifier says done | time budget hit) -> controller.stop
  -> snapshot overview-cam -> verifier -> success? else retry.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import Settings, Skill
from .runlog import RunLog
from .station import Station

POLL_S = 0.5
START_GRACE_S = 5.0  # the controller may take a moment to report "running" after start


@dataclass
class SkillResult:
    skill_id: str
    success: bool
    attempts: int
    end_reason: str
    seconds: float
    observation: str = ""
    confidence: float = 0.0
    last_status: dict[str, Any] = field(default_factory=dict)
    snapshot: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Executor:
    def __init__(self, station: Station, brain, settings: Settings, log: RunLog,
                 home: list[float] | None, verify: bool = True, verify_every_s: float | None = None):
        self.station = station
        self.brain = brain
        self.s = settings
        self.log = log
        self.home = home
        self.verify = verify
        self.verify_every_s = verify_every_s
        self.last_image: tuple[bytes, str] | None = None

    async def go_home(self) -> None:
        await self.go_pose("home", self.home)

    async def go_pose(self, name: str, joints: list[float] | None) -> bool:
        """Move the arm to a fixed pose. Returns False (and logs) while the pose is a placeholder."""
        if not joints:
            self.log("pose_skipped", pose=name, reason="placeholder in config/poses.yaml - fill it in")
            return False
        self.log("goto", pose=name)
        await self.station.move_joints(joints)
        return True

    async def look(self, camera: str | None = None, label: str = "look") -> tuple[bytes, str, str]:
        data, mime = await self.station.snapshot(camera or self.s.scene_cam)
        path = self.log.save_image(data, mime, label)
        self.last_image = (data, mime)
        return data, mime, path

    async def _check(self, skill: Skill, label: str):
        data, mime, path = await self.look(label=label)
        if not (self.verify and skill.success_check):
            return None, path
        verdict = await self.brain.verify(data, mime, skill.success_check)
        self.log("verify", skill=skill.id, done=verdict.done, confidence=verdict.confidence,
                 observation=verdict.observation, image=path)
        return verdict, path

    async def run(self, skill: Skill, retries: int | None = None) -> SkillResult:
        retries = skill.retries if retries is None else retries
        result = SkillResult(skill.id, False, 0, "not_started", 0.0)
        for attempt in range(1, retries + 2):
            result = await self._attempt(skill, attempt)
            if result.success:
                break
            self.log("skill_retry" if attempt <= retries else "skill_failed", skill=skill.id,
                     attempt=attempt, reason=result.end_reason)
        return result

    async def run_policy(self, skill: Skill, attempt: int = 1,
                         mid_check: bool = False) -> tuple[str, float, dict[str, Any]]:
        """Start the skill's policy, wait until it ends, stop it. No homing, no final check.

        Ends when the controller stops by itself, the time budget runs out, or (mid_check and
        verify_every_s set) the overview verifier says the skill is done.
        Returns (end_reason, seconds, last controller status)."""
        await self.station.stop_teleop()
        self.log("skill_start", skill=skill.id, task=skill.task, controller=skill.controller, attempt=attempt)
        t0 = self.log.elapsed()
        resp = await self.station.start_skill(skill.controller, skill.task)
        self.log("controller_start", response=resp)
        if resp.get("ok") is False or resp.get("error"):  # rejected: nothing started, nothing to stop
            self.log("skill_end", skill=skill.id, reason="start_rejected", seconds=0.0, status_raw=resp)
            return "start_rejected", 0.0, dict(resp)

        end_reason, status, seen_running = "timeout", {}, False
        last_verify = t0
        try:
            while (elapsed := self.log.elapsed() - t0) < skill.max_seconds:
                running, status = await self.station.is_running(skill.controller)
                seen_running |= running
                if not running and (seen_running or elapsed > START_GRACE_S):
                    end_reason = "controller_stopped"
                    break
                if mid_check and self.verify_every_s and self.log.elapsed() - last_verify >= self.verify_every_s:
                    last_verify = self.log.elapsed()
                    verdict, _ = await self._check(skill, f"{skill.id}-mid")
                    if verdict and verdict.done and verdict.confidence >= 0.7:
                        end_reason = "verified_early"
                        break
                await asyncio.sleep(POLL_S)
        finally:
            await self.station.stop_skill(skill.controller)

        seconds = self.log.elapsed() - t0
        self.log("skill_end", skill=skill.id, reason=end_reason, seconds=round(seconds, 1), status_raw=status)
        if status.get("error") or status.get("last_error"):
            self.log("controller_error", error=status.get("error") or status.get("last_error"))
        return end_reason, seconds, status

    async def _attempt(self, skill: Skill, attempt: int) -> SkillResult:
        if skill.home_before:
            await self.go_home()
        end_reason, seconds, status = await self.run_policy(skill, attempt, mid_check=True)
        if end_reason == "start_rejected" or status.get("state") == "error":
            return SkillResult(skill.id, False, attempt, end_reason if end_reason == "start_rejected"
                               else "controller_error", seconds, "", 0.0, status)

        await asyncio.sleep(skill.settle_seconds)  # let the scene settle (cardboard lids spring back)
        verdict, path = await self._check(skill, f"{skill.id}-after")
        if verdict is None:  # verification off: trust the clock
            return SkillResult(skill.id, True, attempt, end_reason, seconds, "unverified", 0.0, status, path)
        return SkillResult(skill.id, verdict.done, attempt, end_reason, seconds,
                           verdict.observation, verdict.confidence, status, path)
