"""Compatibility shim for the old pick pipeline.

The pick-only pipeline (first target only, wrist-camera "is it gone from the table" check, stop before
placing) was replaced by the full pack mission in orchestrator/stage_agent.py: binary grasp check on an
overview-cam frame at the inspection pose, box detection, placement in the object's slot, every requested
item, final home. `PickPipeline` remains for old callers and simply runs that mission.
"""
from __future__ import annotations

from .config import Settings, Skill
from .executor import Executor
from .mission import MissionResult
from .place_agent import BoxObservation, observe_box


class PickPipeline:
    def __init__(self, ex: Executor, brain, settings: Settings, skills: dict[str, Skill]):
        self.ex, self.brain, self.s, self.skills = ex, brain, settings, skills

    async def run(self, order: str) -> MissionResult:
        from .stage_agent import StageAgent
        return await StageAgent(self.ex.station, self.brain, self.s, self.skills, self.ex.log).run(order)

    async def find_box(self) -> BoxObservation:
        return await observe_box(self.ex.station, self.s.scene_cam, self.ex.log)
