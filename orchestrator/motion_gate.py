"""The single owner of arm, gripper, camera-switch and controller commands during a mission.

Every command that changes the robot goes through one MotionGate:
  * a lock, so two commands can never overlap;
  * no arm/gripper command while a policy controller is active (the controller streams the arm);
  * once closed (operator abort, cancellation, unrecoverable error) it refuses every further motion,
    gripper write and controller start - so nothing after an abort can release the gripper, home the
    arm or start the next object, even if some code path swallowed the cancellation.
Stops (controller stop, arm stop, emergency stop) are always allowed.
"""
from __future__ import annotations

import asyncio
import weakref
from typing import Any


class MissionAborted(RuntimeError):
    pass


class MotionConflict(RuntimeError):
    pass


class MissionBusy(RuntimeError):
    pass


_STATION_LOCKS: "weakref.WeakKeyDictionary[Any, asyncio.Lock]" = weakref.WeakKeyDictionary()


def mission_lock(station) -> asyncio.Lock:
    """One mission at a time per station object (CLI and dashboard share StageAgent)."""
    lock = _STATION_LOCKS.get(station)
    if lock is None:
        lock = _STATION_LOCKS[station] = asyncio.Lock()
    return lock


class MotionGate:
    def __init__(self, station):
        self.station = station
        self._lock = asyncio.Lock()
        self.closed_reason = ""
        self.active_controllers: set[str] = set()

    @property
    def closed(self) -> bool:
        return bool(self.closed_reason)

    def close(self, reason: str) -> None:
        if not self.closed_reason:
            self.closed_reason = reason or "closed"

    def _check(self, what: str, needs_idle: bool = True) -> None:
        if self.closed:
            raise MissionAborted(f"{what} refused: mission stopped ({self.closed_reason})")
        if needs_idle and self.active_controllers:
            raise MotionConflict(f"{what} refused: controller {sorted(self.active_controllers)} is still active")

    # ------------------------------------------------------------------ commands (gated)
    async def move_joints(self, joints: list[float]) -> None:
        async with self._lock:
            self._check("arm joint move")
            await self.station.move_joints(joints)

    async def move_through_joints(self, path: list[list[float]], max_vel_deg_s: float | None = None) -> None:
        async with self._lock:
            self._check("taught path replay")
            await self.station.move_through_joints(path, max_vel_deg_s)

    async def move_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None, timeout: float,
                           label: str) -> bool:
        async with self._lock:
            self._check(f"gripper move ({label})")
            return await self.station.move_gripper(pose, obstacles, linear, timeout=timeout, label=label)

    async def gripper_set(self, raw: float) -> dict[str, Any]:
        async with self._lock:
            self._check("gripper write")
            return await self.station.gripper_set(raw)

    async def camera_command(self, camera: str, command: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            self._check("camera switch")
            return await self.station.camera_command(camera, command)

    async def start_controller(self, controller: str, task: str) -> dict[str, Any]:
        async with self._lock:
            self._check("controller start")
            # marked active BEFORE the call: if it raises, the caller still stops it before anything moves
            self.active_controllers.add(controller)
            return await self.station.start_skill(controller, task)

    async def stop_teleop(self) -> None:
        async with self._lock:
            self._check("teleop stop")
            await self.station.stop_teleop()

    # ------------------------------------------------------------------ stops (always allowed)
    async def stop_controller(self, controller: str) -> dict[str, Any]:
        return await self.station.stop_skill(controller)

    def controller_quiescent(self, controller: str) -> None:
        self.active_controllers.discard(controller)

    async def emergency_stop(self) -> None:
        await self.station.emergency_stop()

    # ------------------------------------------------------------------ reads
    def __getattr__(self, name: str):
        if name in {"joints", "status", "is_running", "snapshot", "camera_status", "gripper_get",
                    "gripper_pose", "plan_gripper", "arm_is_moving", "resources", "resource_names"}:
            return getattr(self.station, name)
        raise AttributeError(name)
