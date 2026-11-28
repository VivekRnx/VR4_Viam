"""Offline tests: no robot, no API. Run with `pytest -q`."""
import asyncio

import pytest

from orchestrator.brain import FakeBrain, Verdict
from orchestrator.config import Settings, load_skills
from orchestrator.executor import Executor
from orchestrator.runlog import RunLog
from orchestrator.station import FakeStation, _is_running


def test_skills_registry_loads():
    skills = load_skills()
    assert skills, "config/skills.yaml has no skills"
    for s in skills.values():
        assert s.task.strip() == s.task and s.task, f"{s.id}: task string must be exact (no stray spaces)"
        assert s.max_seconds > 0


@pytest.mark.parametrize("status,expected", [
    ({"state": "running"}, True), ({"state": "idle"}, False), ({"running": True}, True), ({}, False),
])
def test_is_running(status, expected):
    assert _is_running(status) is expected


def _executor(station, brain):
    return Executor(station, brain, Settings(), RunLog("test", quiet=True), home=[0, 1, 2, 3, 4, 5])


def test_skill_runs_homes_and_stops():
    st = FakeStation(run_seconds=0.6)
    skill = next(iter(load_skills().values()))
    r = asyncio.run(_executor(st, FakeBrain()).run(skill))
    assert r.success and r.end_reason == "controller_stopped"
    kinds = [c[0] for c in st.calls]
    assert kinds.index("move_joints") < kinds.index("start") < kinds.index("stop")


class NeverDone(FakeBrain):
    async def verify(self, image, mime, check):
        return Verdict(False, 0.9, "item still in bin")


def test_failed_verify_retries_then_fails():
    st = FakeStation(run_seconds=0.6)
    skill = next(iter(load_skills().values()))
    skill = load_skills()["baseline_black_hat"]  # has an overview success_check to fail
    r = asyncio.run(_executor(st, NeverDone()).run(skill, retries=1))
    assert not r.success and r.attempts == 2
    assert [c[0] for c in st.calls].count("start") == 2


def test_fake_plan_only_packs_ordered_items():
    skills = load_skills()
    plan = asyncio.run(FakeBrain().plan("please pack the black hat", skills, None))
    assert plan.skill_ids == ["baseline_black_hat"]
    assert asyncio.run(FakeBrain().plan("a red mug", skills, None)).skill_ids == []
