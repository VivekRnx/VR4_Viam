"""Offline tests for the dashboard (orchestrator/dashboard): demo station + demo brain, no robot, no API."""
import asyncio

import pytest

from orchestrator.config import load_skills
from orchestrator.dashboard.demo import mentioned
from orchestrator.dashboard.server import Dashboard

MOTION = ("move", "move_joints", "start", "move_gripper", "gripper_set")


@pytest.mark.parametrize("order,expected", [
    ("place the ball and the cap", ["soft_ball", "cap"]),
    ("put the ball in the box", ["soft_ball"]),            # "box" alone is not the charger box
    ("pack the charger box, then the pouch", ["charger_box", "pouch"]),
    ("pick up the hat", ["cap"]),
])
def test_order_wording_maps_to_objects(order, expected):
    objects = {k: v for k, v in load_skills().items() if v.kind == "pick"}
    assert mentioned(order, objects) == expected


def _dash(pace: float = 0.02) -> Dashboard:
    d = Dashboard(dry_run=True, fake_brain=False)
    d.demo_pace = pace
    return d


async def _run(text: str) -> tuple[Dashboard, list[dict]]:
    d = _dash()
    await d.connect()
    q: asyncio.Queue = asyncio.Queue()
    d.hub.clients.add(q)
    res = await d.order(text)
    assert res["ok"], res
    await asyncio.wait_for(d.task, 30)
    msgs = []
    while not q.empty():
        msgs.append(q.get_nowait())
    return d, msgs


def test_order_runs_pack_mission_and_streams_stages_and_thoughts():
    d, msgs = asyncio.run(_run("place the ball and the cap"))
    assert d.current["status"] == "done" and not d.busy()
    stages = {m["data"]["stage"] for m in msgs if m["kind"] == "event" and m["event"] == "stage"}
    assert {"preflight", "observe", "pick", "inspect", "place"} <= stages
    thoughts = [m for m in msgs if m["kind"] == "thought"]
    assert {t["call"] for t in thoughts} >= {"scene", "grasp_check"}
    assert any(t["phase"] == "done" and t["thinking"] for t in thoughts)
    final = [m for m in msgs if m["kind"] == "state"][-1]["state"]
    assert final["completed"] == ["soft_ball", "cap"] and final["stage"] == "finished"
    assert any(m["kind"] == "image" for m in msgs)


def test_second_order_is_refused_while_busy_and_abort_stops_motion():
    async def go():
        d = _dash(pace=1.0)   # slow enough to abort mid-run
        await d.connect()
        first = await d.order("pick up the pouch")
        await asyncio.sleep(1.5)
        second = await d.order("pick up the cap")
        await d.abort()
        return d, first, second

    d, first, second = asyncio.run(go())
    assert first["ok"] and not second["ok"]
    assert d.current["status"] == "aborted"
    i = d.station.calls.index(("estop",))
    assert not [c for c in d.station.calls[i:] if c[0] in MOTION]


def test_order_without_known_objects_is_refused_without_moving():
    d, _ = asyncio.run(_run("pack the banana"))
    assert d.current["status"] == "failed"
    assert not [c for c in d.station.calls if c[0] in MOTION]


def test_dashboard_and_cli_share_the_stage_agent():
    import inspect

    from orchestrator import __main__ as cli
    from orchestrator.dashboard import server
    assert "StageAgent" in inspect.getsource(cli.run_pack)
    assert "StageAgent" in inspect.getsource(server.Dashboard._run)


def test_http_api():
    from fastapi.testclient import TestClient

    from orchestrator.dashboard.server import create_app
    d = _dash()
    with TestClient(create_app(d)) as client:
        assert "VR4 Orchestrator" in client.get("/").text
        snap = client.get("/api/state").json()
        assert snap["stages"][0] == "preflight" and snap["brain"] == "demo brain"
        from orchestrator.dashboard.server import SOURCE_REVISION
        health = client.get('/api/health').json()
        assert health['service'] == 'vr4-dashboard' and health['revision'] == SOURCE_REVISION
        assert health['mode'] == 'dry-run' and health['busy'] is False
        assert client.post("/api/order", json={"text": "  "}).status_code == 409


def test_live_cameras_are_read_only_and_cached():
    from fastapi.testclient import TestClient
    from orchestrator.dashboard.server import create_app
    d = _dash()
    with TestClient(create_app(d)) as client:
        for _ in range(100):
            if client.get('/api/state').json()['link']['state'] == 'online':
                break
        frame = client.get('/api/camera/cam')
        assert frame.status_code == 200 and frame.headers['content-type'] == 'image/png'
        assert frame.content.startswith(b'\x89PNG')
        calls = len([c for c in d.station.calls if c[0] == 'snapshot'])
        assert client.get('/api/camera/cam').content == frame.content
        assert len([c for c in d.station.calls if c[0] == 'snapshot']) == calls
        overview = client.get('/api/camera/overview-cam')
        assert overview.status_code == 200 and overview.headers['content-type'] == 'image/jpeg'
        assert overview.content.startswith(b'\xff\xd8')
        assert client.get('/api/state').json()['cameras'] == ['overview-cam', 'cam']
        assert client.get('/api/camera/not-a-camera').status_code == 404
        assert not [c for c in d.station.calls if c[0] in MOTION]



def test_speech_is_opt_in_and_audio_errors_leave_typed_run_available(monkeypatch):
    from fastapi.testclient import TestClient
    from orchestrator.dashboard.server import create_app
    from orchestrator.dashboard.speech import SpeechStatus
    loaded = []

    class LocalSpeech:
        def __init__(self):
            self.status = SpeechStatus(stt='ready', tts='ready')

        def load_async(self):
            loaded.append(True)

        def transcribe_wav(self, wav):
            if wav != b'valid recording':
                raise ValueError('invalid WAV')
            return 'place the ball'

        def synthesize(self, text):
            return b'RIFF local audio'

    monkeypatch.setattr('orchestrator.dashboard.speech.Speech', LocalSpeech)
    d = _dash()
    with TestClient(create_app(d)) as client:
        assert d.speech is None and not loaded
        assert client.get('/api/speech').json()['stt'] == 'off'
        assert client.post('/api/speech/transcribe', content=b'audio').status_code == 503
        assert client.post('/api/speech/synthesize', json={'text':'hello'}).status_code == 503
        assert client.post('/api/speech/enable').json()['stt'] == 'ready'
        client.post('/api/speech/enable')
        assert loaded == [True]
        assert client.post('/api/speech/transcribe', content=b'valid recording').json()['text'] == 'place the ball'
        assert d.current is None  # browser submits recognized tasks through the existing Run endpoint
        assert client.post('/api/speech/transcribe', content=b'broken').status_code == 422
        assert client.post('/api/speech/transcribe', content=b'x' * 4_000_001).status_code == 413
        audio = client.post('/api/speech/synthesize', json={'text':'hello'})
        assert audio.headers['content-type'] == 'audio/wav' and audio.content.startswith(b'RIFF')
        assert client.post('/api/speech/synthesize', json={'text':'x'*401}).status_code == 422
        assert client.post('/api/order', json={'text':'place the ball'}).json()['ok']
        client.post('/api/abort')


def test_missing_local_models_fail_without_downloads(tmp_path, monkeypatch):
    from orchestrator.dashboard import speech
    monkeypatch.setattr(speech, 'MODELS', tmp_path)
    local = speech.Speech()
    local._load_stt()
    local._load_tts()
    assert local.status.stt == local.status.tts == 'error'
    assert not list(tmp_path.iterdir())



def test_flap_outlines_use_current_frame_and_leave_unseen_flaps_unknown():
    import base64
    import cv2
    import numpy as np
    from orchestrator.config import ROOT
    from orchestrator.dashboard.flaps import track_frame
    frame = (ROOT / 'tests/data/overview_v3.jpg').read_bytes()
    tracked = track_frame(frame)
    assert set(tracked['flaps']) == {'up', 'down', 'left', 'right'}
    assert any(f['state'] == 'candidate' and f['polygon'] for f in tracked['flaps'].values())
    overlay = cv2.imdecode(np.frombuffer(base64.b64decode(tracked['image'].split(',')[1]), np.uint8), 1)
    assert overlay.shape == cv2.imdecode(np.frombuffer(frame, np.uint8), 1).shape
    ok, blank = cv2.imencode('.jpg', np.zeros_like(overlay))
    assert ok
    unseen = track_frame(blank.tobytes())
    assert all(f['state'] == 'unknown' and not f['polygon'] for f in unseen['flaps'].values())
