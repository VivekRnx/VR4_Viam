"""Offline inspection-only recovery: named object required, never starts a pick policy."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from orchestrator.brain import FakeBrain, grasp_question
from orchestrator.config import Settings, load_skills, load_mission_config, pick_objects
from orchestrator.dashboard.intent import interpret
from orchestrator.dashboard.server import Dashboard
from orchestrator.mission import MissionStatus
from orchestrator.order import parse_order
from orchestrator.runlog import RunLog
from orchestrator.stage_agent import StageAgent
from orchestrator.station import FakeStation


def execute(visible=True):
    station=FakeStation(run_seconds=.01)
    skills=load_skills()
    # This operation must work even if the named object's pickup policy is unavailable.
    skills['cap']=replace(skills['cap'],policy='',controller='',masked_camera='')
    cfg=load_mission_config()
    cfg.inspection_settle_s=0
    brain=FakeBrain()
    async def check(*args):return visible
    async def scene(*args):raise AssertionError('Must not select objects on the table')
    brain.grasp_check=check
    brain.analyze_scene=scene
    log=RunLog('test-inspect-place',quiet=True)
    try:
        agent=StageAgent(station,brain,Settings(),skills,log,mission_cfg=cfg,
                         home=[-5.12,-32.597,-69.202,6.894,95.364,-7.116],
                         inspect=[-43.805,6.25,-104.856,-106.215,121.206,22.464])
        result=asyncio.run(agent.run('inspect the cap and place it in the box'))
        return station,result
    finally:log.close()


def test_visible_object_is_placed_without_pick_policy_or_flap_closure():
    station,result=execute(True)
    assert result.done,result.summary()
    assert result.completed==['cap'] and result.home_verified and not result.lid_closed
    assert result.items[0]['policy_attempts']==0
    assert not any(c[0] in ('start','camera_command') for c in station.calls)
    grip=[c for c in station.calls if c[0]=='gripper_set']
    assert len(grip)==1 and grip[0][1]==load_mission_config().gripper_open_value
    assert any(c[0]=='snapshot' and c[1]=='overview-cam' for c in station.calls)


def test_invisible_object_stops_without_release_or_retry_pick():
    station,result=execute(False)
    assert result.status==MissionStatus.FAILED
    assert 'not visible close' in result.reason
    assert not any(c[0] in ('start','camera_command','gripper_set','move_gripper') for c in station.calls)


@pytest.mark.parametrize('text',['inspect and place in box','inspect the cap and ball and place in box',
                               'inspect cap and place in box and close the box',
                               'do not inspect cap and place it in the box'])
def test_ambiguous_or_unsupported_recovery_commands_are_rejected(text):
    assert not parse_order(text,pick_objects(load_skills())).ok
    with pytest.raises(ValueError):
        asyncio.run(interpret(text,SimpleNamespace(client=object()),load_skills(),'unused'))


def test_explicit_inspection_command_preserves_workflow_without_language_model():
    text=asyncio.run(interpret('Hey robot, inspect cap and place in box',
                              SimpleNamespace(client=object()),load_skills(),'unused'))
    assert parse_order(text,pick_objects(load_skills())).inspect_place


def test_missing_name_is_clarified_before_dashboard_motion():
    async def go():
        d=Dashboard(True,False)
        await d.connect()
        response=await d.order('inspect and place in box')
        assert not response['ok'] and response['clarification']
        assert d.task is None
        assert not d.station.calls
    asyncio.run(go())


def test_inspection_prompt_is_visibility_not_grasp_verification():
    text=grasp_question(load_skills()['cap'])
    assert 'is the cap visible close to the camera?' in text
    assert 'Do not require visible gripper fingers' in text
    assert 'not verification that the object is securely held' in text
