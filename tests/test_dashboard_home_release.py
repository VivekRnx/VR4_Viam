import asyncio

from orchestrator.config import load_mission_config, load_pose
from orchestrator.dashboard.server import Dashboard, create_app


async def dashboard(pace=.001):
    d=Dashboard(True,False)
    d.demo_pace=pace
    await d.connect()
    return d


def test_home_then_open_and_confirm_with_no_policy_start():
    async def go():
        d=await dashboard()
        assert (await d.home_release())['ok']
        assert not (await d.home_release())['ok']
        assert not (await d.order('pack ball'))['ok']
        await asyncio.wait_for(d.task,10)
        assert d.manual['status']=='done'
        calls=d.station.calls
        move=next(i for i,c in enumerate(calls) if c[0]=='move')
        release=next(i for i,c in enumerate(calls) if c[0]=='gripper_set')
        assert move < release
        assert calls[move][1]==tuple(load_pose('home'))
        assert calls[release][1]==load_mission_config().gripper_open_value
        assert not any(c[0]=='start' for c in calls)
    asyncio.run(go())


def test_failed_home_feedback_never_releases_gripper():
    async def go():
        d=await dashboard()
        async def wrong_joints():return [0.0]*6
        d.station.joints=wrong_joints
        await d.home_release()
        await asyncio.wait_for(d.task,10)
        assert d.manual['status']=='failed'
        assert not any(c[0]=='gripper_set' for c in d.station.calls)
    asyncio.run(go())


def test_abort_during_home_prevents_release():
    async def go():
        d=await dashboard(pace=2)
        await d.home_release()
        await asyncio.sleep(.04)
        await d.abort()
        assert d.manual['status']=='aborted'
        assert not any(c[0]=='gripper_set' for c in d.station.calls)
    asyncio.run(go())


def test_abort_before_manual_task_starts_clears_busy_state():
    async def go():
        d=await dashboard()
        await d.home_release()
        await d.abort()
        assert not d.busy() and d.manual['status']=='aborted'
        assert not any(c[0] in ('move','gripper_set') for c in d.station.calls)
    asyncio.run(go())


def test_external_controller_and_offline_station_refuse_manual_move():
    async def go():
        d=await dashboard()
        async def running(controller):return {'state':'running','running':True}
        d.station.status=running
        await d.home_release()
        await asyncio.wait_for(d.task,10)
        assert d.manual['status']=='failed'
        assert not any(c[0] in ('move','gripper_set','estop') for c in d.station.calls)
        d.station=None
        assert not (await d.home_release())['ok']
    asyncio.run(go())


def test_manual_endpoint_is_available():
    from fastapi.testclient import TestClient
    d=Dashboard(True,False)
    d.demo_pace=.001
    with TestClient(create_app(d)) as c:
        assert 'Home &amp; release' in c.get('/').text
        for _ in range(100):
            if c.get('/api/state').json()['link']['state']=='online':break
        assert c.post('/api/home-release').status_code==202
        c.post('/api/abort')
