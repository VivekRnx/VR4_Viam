"""Typed mission state and results for the StageAgent (orchestrator/stage_agent.py).

The whole state is logged (event `mission_state`) after every transition, so the run log and the
dashboard always show the same order, queue, attempts, verdicts, slots and failure reason.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Stage(str, Enum):
    PREFLIGHT = "preflight"
    HOME = "home"
    OBSERVE = "observe"
    PICK = "pick"
    TRANSIT = "transit"          # home with the grasp held, then to the inspection pose
    INSPECT = "inspect"          # overview-cam image + near-camera object visibility check
    BOX = "box"                  # overview-cam box/flap detection
    PLACE = "place"              # approach -> descend -> release -> retreat -> home
    LID = "lid"                  # push the four flaps shut (only when the order asks for it)
    FINISHED = "finished"


class ItemStatus(str, Enum):
    PENDING = "pending"
    CURRENT = "current"
    COMPLETED = "completed"
    FAILED = "failed"


class MissionStatus(str, Enum):
    RUNNING = "running"
    DONE = "done"              # every requested item placed and the arm is at the exact home joints
    INCOMPLETE = "incomplete"  # stopped cleanly with items left (not visible, time budget)
    FAILED = "failed"          # preflight problem, execution error, retries exhausted
    ABORTED = "aborted"        # operator stop / cancellation


@dataclass
class ItemState:
    object_id: str
    item: str
    slot: int | None = None
    status: ItemStatus = ItemStatus.PENDING
    attempts: int = 0                  # outer (mission) pick attempts
    policy_attempts: int = 0           # policy runs incl. the controller's own internal retries
    controller: str = ""
    policy: str = ""
    last_controller_end: str = ""
    last_verdict: bool | None = None   # binary grasp check: True / False / None (not checked)
    placement: dict[str, Any] | None = None
    failure: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class MissionState:
    order: str
    mission_id: str = ""
    requested: list[str] = field(default_factory=list)
    items: dict[str, ItemState] = field(default_factory=dict)
    stage: Stage = Stage.PREFLIGHT
    status: MissionStatus = MissionStatus.RUNNING
    current: str | None = None
    reason: str = ""
    home_verified: bool = False
    close_lid: bool = False
    lid: dict[str, Any] | None = None
    t0: float = field(default_factory=time.monotonic)

    def pending(self) -> list[str]:
        return [i for i in self.requested if self.items[i].status in (ItemStatus.PENDING, ItemStatus.CURRENT)]

    def completed(self) -> list[str]:
        return [i for i in self.requested if self.items[i].status == ItemStatus.COMPLETED]

    def remaining(self) -> list[str]:
        return [i for i in self.requested if self.items[i].status != ItemStatus.COMPLETED]

    def elapsed(self) -> float:
        return round(time.monotonic() - self.t0, 2)

    def to_dict(self) -> dict[str, Any]:
        return {"mission_id": self.mission_id, "order": self.order, "requested": list(self.requested),
                "stage": self.stage.value, "status": self.status.value, "current": self.current,
                "pending": self.pending(), "completed": self.completed(), "remaining": self.remaining(),
                "items": [self.items[i].to_dict() for i in self.requested], "reason": self.reason,
                "home_verified": self.home_verified, "close_lid": self.close_lid, "lid": self.lid,
                "elapsed": self.elapsed()}


@dataclass
class MissionResult:
    status: MissionStatus
    order: str
    requested: list[str]
    completed: list[str]
    remaining: list[str]
    reason: str
    home_verified: bool
    seconds: float
    items: list[dict[str, Any]] = field(default_factory=list)
    log_dir: str = ""
    lid_closed: bool = False

    @property
    def done(self) -> bool:
        return self.status == MissionStatus.DONE

    def summary(self) -> str:
        if self.status == MissionStatus.DONE:
            if not self.requested and self.lid_closed:
                return (f'box-closing routine complete in {self.seconds:.0f} s; arm at home '
                        '(execution confirmed, closure not visually verified)')
            lid = "; flaps pushed shut (execution confirmed)" if self.lid_closed else ""
            return (f"order complete: placed {', '.join(self.completed)}{lid} in {self.seconds:.0f} s; "
                    "arm at home (placement execution confirmed, not visually verified)")
        left = f"; remaining: {', '.join(self.remaining)}" if self.remaining else ""
        done = f"; placed: {', '.join(self.completed)}" if self.completed else ""
        return f"{self.status.value}: {self.reason}{done}{left}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["summary"] = self.summary()
        return d
