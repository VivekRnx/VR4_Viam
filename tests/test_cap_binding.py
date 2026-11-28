"""Offline checks for the selected cap and shirt controllers; never connects to the robot."""
import asyncio
import pytest

from orchestrator.brain import FakeBrain
from orchestrator.config import Settings, load_mission_config, load_skills
from orchestrator.runlog import RunLog
from orchestrator.stage_agent import StageAgent
from orchestrator.station import FakeStation


def agent(station, log):
    cfg = load_mission_config()
    cfg.poll_s=.01
    cfg.startup_timeout_s=.4
    cfg.stop_timeout_s=.4
    cfg.fresh_frame_timeout_s=.4
    cfg.inspection_settle_s=0
    cfg.min_attempt_s=0
    return StageAgent(station, FakeBrain(), Settings(), load_skills(), log,
                      mission_cfg=cfg, home=[-5.12,-32.597,-69.202,6.894,95.364,-7.116],
                      inspect=[-5,-20,-45,0,30,-7])


@pytest.mark.parametrize('item,target,controller', [
    ('cap','cap','controller-smolvla-cap-n20'),
    ('shirt','tshirt','controller-smolvla-shirt-n20'),
])
def test_object_selects_smolvla_controller_and_table_camera(item,target,controller):
    station=FakeStation(run_seconds=.01)
    with_log=RunLog('test-cap-binding',quiet=True)
    try:
        result=asyncio.run(agent(station,with_log).run(f'place the {item} in the box'))
        assert result.done, result.summary()
        starts=[c for c in station.calls if c[0]=='start']
        assert starts and all(c[1]==controller for c in starts)
        assert any(c[0]=='camera_command' and c[2].get('target')==target
                   and c[2].get('view')=='table' for c in station.calls)
    finally:with_log.close()


@pytest.mark.parametrize('item',['cap','shirt'])
def test_object_checks_new_policy_readiness_before_any_motion(item):
    station=FakeStation()
    station.policy_state['policy-smolvla-n20']={'state':'loading','error':''}
    log=RunLog('test-cap-readiness',quiet=True)
    try:
        result=asyncio.run(agent(station,log).run(f'place the {item}'))
        assert not result.done
        assert 'policy-smolvla-n20' in result.reason
        assert not any(c[0] in ('move_joints','move_gripper','gripper_set','start','camera_command')
                       for c in station.calls)
    finally:log.close()
