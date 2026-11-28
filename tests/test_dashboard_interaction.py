import asyncio
from types import SimpleNamespace

import pytest

from orchestrator.config import load_skills, pick_objects
from orchestrator.order import parse_order
from orchestrator.dashboard.server import Dashboard
from orchestrator.dashboard.intent import interpret


def test_pack_it_means_close_but_place_alone_does_not():
    objects = pick_objects(load_skills())
    assert parse_order('place the ball in the box and pack it', objects).close_lid
    assert not parse_order('place the ball in the box', objects).close_lid


@pytest.mark.parametrize('text', ['close the box', 'close box', 'shut the lid', 'fold the flaps',
                                 'please close the box', 'Hey robot, close the box'])
def test_direct_closure_is_valid_without_objects_or_language_model(text):
    request = parse_order(text, pick_objects(load_skills()))
    assert request.ok and request.close_only and request.requested == []
    brain = SimpleNamespace(client=object())  # No model call needed for this explicit command.
    assert asyncio.run(interpret(text,brain,load_skills(),'unused')) == 'close the box'


@pytest.mark.parametrize('text', ['pack the banana', 'pack it', 'do not close the box',
                                 'close the box and dance'])
def test_unsupported_empty_orders_do_not_become_close_only(text):
    assert not parse_order(text,pick_objects(load_skills())).ok


def test_standalone_closure_rehearsal_skips_picking_and_placing():
    async def go():
        d=Dashboard(True,False)
        d.demo_pace=.001
        await d.connect()
        async def no_pick(*args,**kwargs):
            raise AssertionError('Close-only must not use pickup vision')
        d.brain.analyze_scene=d.brain.grasp_check=no_pick
        await d.order('close the box')
        await asyncio.wait_for(d.task,30)
        return d
    d=asyncio.run(go())
    assert d.current['status']=='done',d.current['summary']
    assert 'box-closing routine complete' in d.current['summary']
    events=[m['event'] for m in d.hub.history if m['kind']=='event']
    assert 'lid_start' in events and 'lid_result' in events
    assert not {'pick_start','place_release_start','place_plan','grasp_check'} & set(events)
    final=d.snapshot()['latest']['state']['state']
    assert final['requested']==[] and final['stage']=='finished'
    assert final['lid']['ok'] and final['home_verified']


@pytest.mark.parametrize('status', ['failed', 'incomplete'])
def test_failure_speech_is_brief_and_details_remain_visible(status):
    from orchestrator.dashboard.presentation import transition
    message = transition('dashboard_end', {'status':status, 'summary':'Detailed controller error'})
    assert message['speech'] == 'Process failed.'
    assert 'Detailed controller error' in message['text']


@pytest.mark.parametrize('wording', ['pack the ball', 'pack ball', 'please pack the cap',
                                    'Hey robot, pack the ball', 'pack the ball and cap'])
def test_pack_object_always_includes_box_closure(wording):
    assert parse_order(wording, pick_objects(load_skills())).close_lid


@pytest.mark.parametrize('wording', ['place the ball in the box', 'put the cap in the box',
                                    'pack the ball but leave the box open'])
def test_placement_or_explicit_open_request_does_not_close_box(wording):
    assert not parse_order(wording, pick_objects(load_skills())).close_lid


def test_complete_rehearsal_has_ordered_camera_and_speech_transitions():
    async def go():
        d = Dashboard(True, False)
        d.demo_pace = .001
        await d.connect()
        q = asyncio.Queue()
        d.hub.clients.add(q)
        first = await d.order('pack the ball', 'same-command')
        assert await d.order('pack the ball', 'same-command') == first
        assert d.mission_id == 1
        await asyncio.wait_for(d.task, 30)
        messages = []
        while not q.empty(): messages.append(q.get_nowait())
        return d, messages
    d, messages = asyncio.run(go())
    assert d.current['status'] == 'done'
    p = [m for m in messages if m['kind'] == 'presentation']
    stages = [m['stage'] for m in p]
    expected = ['pick','transit','inspect','confirmed','box','place','release','lid','done']
    assert [s for s in stages if s in expected] == expected
    assert next(m for m in p if m['stage'] == 'pick')['view'] == 'pick'
    assert all(m['view'] == 'overview' for m in p if m['stage'] in ('inspect','release','lid'))
    assert len({m['id'] for m in p}) == len(p)
    assert 'Dropping ball' in next(m for m in p if m['stage'] == 'release')['text']
    assert d.snapshot()['latest']['presentation']['terminal']


def test_intent_rejects_clarification_and_invalid_catalog_ids():
    class Messages:
        result = None
        async def create(self, **kwargs):
            import json
            return SimpleNamespace(stop_reason='end_turn',content=[SimpleNamespace(type='text',text=json.dumps(self.result))])
    messages = Messages()
    brain = SimpleNamespace(client=SimpleNamespace(messages=messages))
    async def go():
        messages.result = {'objects':['soft_ball'],'close_box':True,'clarification':''}
        assert 'close the box' in await interpret('hey robot, place ball and pack it',brain,load_skills(),'demo')
        messages.result['close_box'] = False
        assert 'close the box' in await interpret('pack the ball',brain,load_skills(),'demo')
        assert 'close the box' not in await interpret('place the ball',brain,load_skills(),'demo')
        for result in [dict(objects=['banana'],close_box=False,clarification=''),
                       dict(objects=['soft_ball'],close_box=False,clarification='Which ball?')]:
            messages.result = result
            with pytest.raises(ValueError): await interpret('ambiguous',brain,load_skills(),'demo')
    asyncio.run(go())


def test_abort_during_language_planning_never_starts_mission(monkeypatch):
    async def go():
        d = Dashboard(True, False)
        await d.connect()
        d.dry_run = False
        entered, resume = asyncio.Event(), asyncio.Event()
        async def planner(*args):
            entered.set()
            await resume.wait()
            return 'place ball'
        monkeypatch.setattr('orchestrator.dashboard.intent.interpret', planner)
        task = asyncio.create_task(d.order('place ball'))
        await entered.wait()
        await d.abort()
        resume.set()
        result = await task
        assert not result['ok'] and d.task is None and d.mission_id == 0
    asyncio.run(go())


def test_failed_grasp_never_reaches_release_or_lid():
    async def go():
        d = Dashboard(True, False)
        d.demo_pace = .001
        await d.connect()
        async def no_grasp(*args): return False
        d.brain.grasp_check = no_grasp
        await d.order('place ball in box and pack it')
        await asyncio.wait_for(d.task, 30)
        return d
    d = asyncio.run(go())
    events = [m['event'] for m in d.hub.history if m['kind'] == 'event']
    assert d.current['status'] == 'failed'
    assert 'place_release_start' not in events and 'lid_start' not in events
