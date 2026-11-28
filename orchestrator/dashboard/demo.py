"""Rehearsal mode for the dashboard (--dry-run): no robot, no Claude calls, but realistic.

DemoStation   FakeStation with real timing: joint moves take ~60 deg/s like the xArm, a policy
              "runs" for a few seconds while the joints wiggle, and snapshots are real frames
              from tests/data (wrist cam before/after a pick, the overview cam with the box).
              Placement moves and gripper writes take real-ish time too.
DemoBrain     FakeBrain that understands everyday wording ("the ball and the cap") and takes a
              moment to "think", so the stages are visible on the dashboard. Grasp checks say "held".
"""
from __future__ import annotations

import asyncio
import math
import random
import time
from typing import Any

from ..brain import FakeBrain, GraspCheckError, PickCheck, Plan, Scene, Verdict
from ..config import ROOT, Skill
from ..order import item_words, mentioned  # noqa: F401  (re-exported: dashboard tests import them here)
from ..station import FakeStation

DATA = ROOT / "tests" / "data"
ARM_DEG_S = 60.0  # the arm's own moves run at 60 deg/s (reference sheet)


class DemoStation(FakeStation):
    def __init__(self, run_seconds: float = 7.0, pace: float = 1.0):
        super().__init__(run_seconds=run_seconds * pace)
        self.pace = pace  # 1.0 = real-ish timing; tests use ~0.02
        self._joints = [0.0, -20.0, -60.0, 0.0, 80.0, 0.0]
        self._picked = False
        self._wiggle_until = 0.0

    async def resources(self) -> list[str]:
        return [f"{n}  (demo {api})" for n, api in self.res]

    async def move_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 60.0, label: str = "") -> bool:
        """Placement moves: no kinematics in the demo, just the time a real move takes."""
        ok = await super().move_gripper(pose, obstacles, linear, timeout, label)
        self._wiggle_until = time.monotonic() + 1.4 * self.pace
        await asyncio.sleep(1.4 * self.pace)
        self._wiggle_until = 0.0
        return ok

    async def plan_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 30.0, label: str = "") -> dict:
        await asyncio.sleep(0.3 * self.pace)
        return await super().plan_gripper(pose, obstacles, linear, timeout, label)

    async def gripper_set(self, raw: float) -> dict:
        await asyncio.sleep(0.8 * self.pace)
        return await super().gripper_set(raw)

    async def move_joints(self, joints_deg: list[float]) -> None:
        self.calls.append(("move", tuple(joints_deg)))
        start = list(self._joints)
        dist = max(abs(a - b) for a, b in zip(start, joints_deg))
        dur = max(0.8, dist / ARM_DEG_S) * self.pace
        t0 = time.monotonic()
        while (f := (time.monotonic() - t0) / dur) < 1:
            e = 0.5 - 0.5 * math.cos(math.pi * f)
            self._joints = [a + (b - a) * e for a, b in zip(start, joints_deg)]
            await asyncio.sleep(0.05 * self.pace)
        self._joints = list(joints_deg)

    async def joints(self) -> list[float]:
        if time.monotonic() < self._wiggle_until:  # the "policy" is driving the arm
            t = time.monotonic()
            self._joints = [j + 0.6 * math.sin(t * (1.3 + i * 0.4) + i) for i, j in enumerate(self._joints)]
        return list(self._joints)

    async def start_skill(self, controller: str, task: str) -> dict[str, Any]:
        self._wiggle_until = time.monotonic() + self.run_seconds
        return await super().start_skill(controller, task)

    async def stop_skill(self, controller: str) -> dict[str, Any]:
        if controller in self._run or self._ctl_state.get(controller, {}).get("result") == "picked":
            self._picked = True
        self._wiggle_until = 0.0
        return await super().stop_skill(controller)

    async def status(self, service: str) -> dict[str, Any]:
        st = await super().status(service)
        if st["state"] == "running":
            st["measured_fps"] = round(random.uniform(9.6, 10.1), 1)
        st["running"] = st["state"] == "running"
        return st

    async def snapshot(self, camera: str) -> tuple[bytes, str]:
        await asyncio.sleep(0.25 * self.pace)
        if camera == "cam":
            name = "wrist_after_pick.png" if self._picked else "wrist_all_objects.png"
        else:
            name = "overview_v3.jpg"
        path = DATA / name
        return path.read_bytes(), "image/png" if name.endswith(".png") else "image/jpeg"

    async def emergency_stop(self) -> None:
        self._wiggle_until = 0.0
        await super().emergency_stop()

    def reset_scene(self) -> None:
        self._picked = False


class DemoBrain(FakeBrain):
    def __init__(self, pace: float = 1.0):
        super().__init__()
        self.pace = pace

    def _think(self, call: str, phase: str, thinking: str = "", answer: str = "") -> None:
        if self.on_thought:
            self.on_thought({"call": call, "model": "demo brain", "phase": phase, "thinking": thinking,
                             "answer": answer, "tools": [], "stop_reason": "end_turn" if phase == "done" else ""})

    async def analyze_scene(self, order: str, image: bytes, mime: str, objects: dict[str, Skill]) -> Scene:
        self._think("scene", "start")
        await asyncio.sleep(1.8 * self.pace)
        wanted = mentioned(order, objects)
        self._think("scene", "done",
                    f"The order asks for {', '.join(wanted) or 'nothing I know'}. Looking at the wrist frame, every "
                    "catalog object is on the table and none overlap, so I'll take them in the order named.",
                    f'{{"targets": {wanted}, "missing": []}}')
        return Scene(list(objects), wanted, [],
                     "demo brain: every catalog object is on the table, nothing overlapping")

    async def picked_check(self, before, after, obj: Skill) -> PickCheck:
        await asyncio.sleep(1.0 * self.pace)
        return PickCheck(False, 0.93, f"The {obj.item} is no longer on the table; the gripper is holding it.")

    async def grasp_check(self, image: bytes | None, mime: str, obj: Skill) -> bool:
        self._think("grasp_check", "start")
        await asyncio.sleep(1.0 * self.pace)
        if not image:
            raise GraspCheckError("no inspection image")
        self._think("grasp_check", "done", f"The {obj.item or obj.id} is visible close to the overview camera.", '{"picked": true}')
        return True

    async def verify(self, image: bytes, mime: str, check: str) -> Verdict:
        await asyncio.sleep(0.9 * self.pace)
        return Verdict(True, 0.9, f"Looks right: {check}")

    async def plan(self, order: str, skills: dict[str, Skill], image: bytes | None, mime: str = "") -> Plan:
        await asyncio.sleep(1.8 * self.pace)
        ids = mentioned(order, {k: v for k, v in skills.items() if v.kind != "lid"})
        return Plan(ids, [], "demo planner: the items named in the order, in the order they were named")
