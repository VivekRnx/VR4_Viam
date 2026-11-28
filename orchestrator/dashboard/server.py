"""VR4 dashboard: type an order, watch the orchestrator's stage and thinking live.

    python -m orchestrator.dashboard              live station + Claude brain   http://localhost:8770
    python -m orchestrator.dashboard --dry-run    rehearsal: demo station + demo brain (no robot, no API)
    python -m orchestrator.dashboard --fake-brain live station, no Claude calls

An order runs the same StageAgent as `python -m orchestrator pack "<order>"`. Every run-log event, every
saved frame and every brain call (summarized thinking + answer) streams to the browser over a WebSocket,
and is written to runs/<time>-dashboard/log.jsonl like the CLI.

Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import RUNS_DIR, Settings, load_pose, load_skills
from ..mission import Stage
from ..runlog import RunLog

HERE = Path(__file__).parent
STAGES = [s.value for s in Stage]
SOURCE_REVISION = hashlib.sha256(b"".join(
    p.read_bytes() for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".html", ".js")
)).hexdigest()[:16]


def jsonable(d: Any) -> Any:
    return json.loads(json.dumps(d, default=str))


class Hub:
    """Fan-out of JSON messages to every open browser tab, with a short history for late joiners."""

    def __init__(self) -> None:
        self.clients: set[asyncio.Queue] = set()
        self.history: list[dict] = []
        self.latest: dict[str, dict] = {}

    def publish(self, msg: dict) -> None:
        msg = jsonable(msg)
        msg.setdefault("ts", time.time())
        if msg['kind'] in ('presentation', 'state'):
            self.latest[msg['kind']] = msg
        if msg["kind"] in ("event", "thought", "image"):
            self.history.append(msg)
            del self.history[:-400]
        for q in list(self.clients):
            if q.qsize() < 2000:
                q.put_nowait(msg)


class BroadcastLog(RunLog):
    """RunLog that also streams every event and saved frame to the dashboard."""

    def __init__(self, name: str, hub: Hub, mission: int):
        super().__init__(name)
        self.hub, self.mission = hub, mission
        self.presentation_seq = 0

    def __call__(self, event: str, **data: Any) -> None:
        super().__call__(event, **data)
        t = round(self.elapsed(), 2)
        if event == "brain_thought":
            self.hub.publish({"kind": "thought", "mission": self.mission, "t": t, **data})
        else:
            self.hub.publish({"kind": "event", "mission": self.mission, "t": t, "event": event, "data": data})
        if event == "mission_state":
            self.hub.publish({"kind": "state", "mission": self.mission, "state": data})
        from .presentation import transition
        presentation = transition(event, data)
        if presentation:
            self.presentation_seq += 1
            self.hub.publish({'kind':'presentation', 'mission':self.mission,
                              'id':f'{self.mission}:{self.presentation_seq}', **presentation})

    def save_image(self, data: bytes, mime: str, label: str) -> str:
        rel = super().save_image(data, mime, label)
        self.hub.publish({"kind": "image", "mission": self.mission, "t": round(self.elapsed(), 2),
                          "url": "/" + rel.replace("\\", "/"), "label": label})
        return rel


class Dashboard:
    def __init__(self, dry_run: bool, fake_brain: bool):
        self.dry_run, self.fake_brain = dry_run, fake_brain
        self.s = Settings()
        self.hub = Hub()
        self.station = None
        self.brain = None
        self.link = {"state": "connecting", "error": ""}
        self.task: asyncio.Task | None = None
        self.agent = None
        self.mission_id = 0
        self.current: dict[str, Any] | None = None   # {id, order, status, summary, log_dir, state}
        self.demo_pace = 1.0
        self.speech = None  # optional: load local models only after Enable voice
        self.read_locks: dict[str, asyncio.Lock] = {}
        self.read_cache: dict[str, tuple[float, Any]] = {}
        self.order_lock = asyncio.Lock()
        self.accepted: dict[str, dict] = {}
        self.command_generation = 0
        self.manual = None
        self.manual_gate = None

    async def read_cached(self, key: str, read, ttl: float):
        async with self.read_locks.setdefault(key, asyncio.Lock()):
            cached = self.read_cache.get(key)
            if cached and time.monotonic() - cached[0] < ttl:
                return cached[1]
            if self.station is None:
                raise RuntimeError("station offline")
            value = await asyncio.wait_for(read(), timeout=4)
            self.read_cache[key] = (time.monotonic(), value)
            return value

    def brain_label(self) -> str:
        if self.dry_run:
            return "demo brain"
        if self.fake_brain:
            return "fake brain (no Claude calls)"
        return f"{self.s.model} (fast checks: {self.s.fast_model}, effort {self.s.effort})"

    def snapshot(self) -> dict:
        return {"kind": "snapshot", "stages": STAGES, "link": self.link, "brain": self.brain_label(),
                "mode": "dry-run" if self.dry_run else ("fake-brain" if self.fake_brain else "live"),
                "machine": self.s.address.split(".")[0] if (self.s.address and not self.dry_run) else "demo station",
                "busy": self.busy(), "mission": self.current, "history": self.hub.history[-300:],
                "cameras": [self.s.scene_cam, self.s.wrist_cam],
                "latest": self.hub.latest, "manual": self.manual}

    def busy(self) -> bool:
        return self.task is not None and not self.task.done()

    def _push_mission(self) -> None:
        self.hub.publish({"kind": "mission", "mission": self.current, "busy": self.busy()})

    async def connect(self) -> None:
        self.read_cache.clear()
        self.link = {"state": "connecting", "error": ""}
        self.hub.publish({"kind": "link", "link": self.link})
        try:
            if self.dry_run:
                from .demo import DemoBrain, DemoStation
                self.station, self.brain = DemoStation(pace=self.demo_pace), DemoBrain(pace=self.demo_pace)
            else:
                from ..station import VLAStation
                self.station = VLAStation(self.s)
                if self.fake_brain:
                    from ..brain import FakeBrain
                    self.brain = FakeBrain()
                else:
                    from ..brain import ClaudeBrain
                    self.brain = ClaudeBrain(self.s)
            await self.station.connect()
            self.link = {"state": "online", "error": ""}
        except Exception as e:
            self.link = {"state": "offline", "error": repr(e)[:300]}
            self.station = None
        self.hub.publish({"kind": "link", "link": self.link})

    async def order(self, text: str, request_id: str = '') -> dict:
        if request_id and request_id in self.accepted:
            return self.accepted[request_id]
        if self.order_lock.locked():
            return {'ok':False, 'error':'Another command is being interpreted.'}
        async with self.order_lock:
            result = await self._order(text)
            if result.get('ok') and request_id:
                self.accepted[request_id] = result
                if len(self.accepted) > 100: self.accepted.pop(next(iter(self.accepted)))
            return result

    async def _order(self, text: str) -> dict:
        text = text.strip()
        if not text:
            return {"ok": False, "error": "empty order"}
        if self.busy():
            return {"ok": False, "error": "a mission is running - abort it first"}
        if self.station is None:
            return {"ok": False, "error": "station offline"}
        # Rehearsal keeps its existing deterministic parser. Live language planning
        # produces only a canonical request consumed by the same guarded StageAgent.
        original = text
        generation = self.command_generation
        if not self.dry_run or re.search(r'\binspect\b', text, re.I):
            from .intent import interpret
            try:
                text = await interpret(text, self.brain, load_skills(), self.s.model)
            except Exception as e:
                return {'ok':False, 'error':str(e), 'clarification':True}
        if generation != self.command_generation:
            return {'ok':False, 'error':'Command cancelled by operator.'}
        self.mission_id += 1
        self.current = {"id": self.mission_id, "order": text, "status": "running", "summary": "",
                        "log_dir": "", "started": time.time(), 'spoken_order': original}
        if hasattr(self.station, "reset_scene"):
            self.station.reset_scene()
        self.task = asyncio.create_task(self._run(self.current))
        self._push_mission()
        return {"ok": True, "mission": self.mission_id}

    async def _run(self, m: dict) -> None:
        from ..stage_agent import StageAgent
        log = BroadcastLog("dashboard", self.hub, m["id"])
        m["log_dir"] = str(log.dir.relative_to(RUNS_DIR.parent)).replace("\\", "/")
        self._push_mission()
        self.brain.on_thought = lambda d: log("brain_thought", **d)
        status, summary = "failed", ""
        try:
            skills = load_skills()   # pick up registry edits without a restart
            inspect, note = load_pose("inspect"), ""
            if self.dry_run and inspect is None:
                from ..config import DRY_RUN_INSPECT
                inspect, note = list(DRY_RUN_INSPECT), "dry-run placeholder inspection pose"
            self.agent = StageAgent(self.station, self.brain, self.s, skills, log, inspect=inspect,
                                    mission_id=f"dashboard-{m['id']}", inspect_note=note)
            res = await self.agent.run(m["order"])
            status, summary = res.status.value, res.summary()
        except asyncio.CancelledError:
            status, summary = "aborted", "stopped by operator"
            if self.agent:
                self.agent.request_abort("operator abort")
            await self._estop()
        except Exception as e:
            status, summary = "failed", f"{type(e).__name__}: {e}"[:300]
            log("dashboard_error", error=repr(e))
            await self._estop()
        finally:
            self.agent = None
            self.brain.on_thought = None
            log("dashboard_end", status=status, summary=summary)
            log.close()
            m["status"], m["summary"] = status, summary
            self.task = None
            self._push_mission()

    async def _estop(self) -> None:
        try:
            await asyncio.wait_for(asyncio.shield(self.station.emergency_stop()), 10)
        except Exception:
            pass

    async def home_release(self) -> dict:
        if self.order_lock.locked() or self.busy():
            return {'ok':False, 'error':'Robot busy. Finish or abort the current operation first.'}
        if self.station is None or self.link['state'] != 'online':
            return {'ok':False, 'error':'Station offline.'}
        async with self.order_lock:
            from ..config import load_mission_config
            home = load_pose('home')
            if home is None:
                return {'ok':False, 'error':'Home pose is not configured.'}
            cfg = load_mission_config()
            self.manual = {'status':'running', 'message':'Moving home, then fully opening the gripper.'}
            self.task = asyncio.create_task(self._home_release(home, cfg))
            self.hub.publish({'kind':'manual', 'manual':self.manual, 'busy':True})
            return {'ok':True}

    async def _home_release(self, home, cfg) -> None:
        import math
        from ..motion_gate import MotionGate, mission_lock
        from ..place_layout import load_layout
        from ..station import _is_running
        gate = self.manual_gate = MotionGate(self.station)
        motion_started = False
        status, message = 'failed', 'Home and release failed.'
        log = None
        try:
            log = RunLog('home-release')
            lock = mission_lock(self.station)
            if lock.locked():
                raise RuntimeError('Another mission owns the robot.')
            async with lock:
                if len(home) != 6 or not all(math.isfinite(x) for x in home):
                    raise ValueError('Invalid saved home pose.')
                # Also refuse controllers started outside this dashboard.
                resources = await asyncio.wait_for(self.station.resource_names(), 5)
                controllers = {r['name'] for r in resources if r['name'].startswith('controller')}
                for controller in controllers:
                    state = await asyncio.wait_for(self.station.status(controller), 3)
                    if _is_running(state):
                        raise RuntimeError(f'{controller} is running; home and release refused.')
                if await asyncio.wait_for(self.station.arm_is_moving(), 3):
                    raise RuntimeError('Arm is already moving; home and release refused.')
                await gate.stop_teleop()
                log('manual_home_start', home=home)
                motion_started = True
                await asyncio.wait_for(gate.move_joints(home), cfg.move_timeout_s)
                measured = await asyncio.wait_for(self.station.joints(), 3)
                if len(measured) != 6 or not all(math.isfinite(x) for x in measured):
                    raise RuntimeError('Invalid home position feedback; gripper stays closed.')
                if max(abs(a-b) for a,b in zip(home,measured)) > load_layout().home_tol_deg:
                    raise RuntimeError('Home position not reached; gripper stays closed.')
                if await asyncio.wait_for(self.station.arm_is_moving(), 3):
                    raise RuntimeError('Arm has not stopped at home; gripper stays closed.')
                log('manual_home_verified')
                self.manual = {'status':'running','message':'At home. Fully opening the gripper.'}
                self.hub.publish({'kind':'manual','manual':self.manual,'busy':True})
                await asyncio.wait_for(gate.gripper_set(cfg.gripper_open_value), cfg.gripper_release_timeout_s)
                deadline = time.monotonic() + cfg.gripper_release_timeout_s
                while True:
                    gate._check('verify release')
                    feedback = await asyncio.wait_for(self.station.gripper_get(), 3)
                    pos = feedback.get(cfg.gripper_read_key)
                    if isinstance(pos, (float,int)) and math.isfinite(pos) and pos >= cfg.gripper_open_reached:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Gripper opening could not be confirmed.')
                    await asyncio.sleep(.25)
                status, message = 'done', 'Robot is home and gripper is fully open.'
        except asyncio.CancelledError:
            gate.close('operator abort')
            await self._estop()
            status, message = 'aborted', 'Home and release aborted.'
        except Exception as e:
            gate.close(str(e))
            if motion_started:
                await self._estop()
            message = str(e) or type(e).__name__
        finally:
            if log:
                log('manual_home_release_end', status=status, message=message)
                log.close()
            self.manual_gate = None
            self.task = None
            self.manual = {'status':status,'message':message}
            self.read_cache.clear()
            self.hub.publish({'kind':'manual','manual':self.manual,'busy':False})

    async def abort(self) -> None:
        self.command_generation += 1
        if self.manual_gate:
            self.manual_gate.close('operator abort')
        if self.busy():
            if self.agent:   # first refuse any further motion, then cancel
                self.agent.request_abort("operator abort")
            self.task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self.task), 12)
            except BaseException:
                pass
            # Cancellation can arrive before the manual task executes its first line.
            if self.manual and self.manual['status'] == 'running' and self.manual_gate is None:
                self.task = None
                self.manual = {'status':'aborted','message':'Home and release aborted.'}
                self.hub.publish({'kind':'manual','manual':self.manual,'busy':False})
        elif self.station:
            await self._estop()


def create_app(d: Dashboard) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        connect = asyncio.create_task(d.connect())
        yield
        connect.cancel()
        if d.busy():
            await d.abort()
        if d.station:
            try:
                await d.station.close()
            except Exception:
                pass

    app = FastAPI(title="VR4 Dashboard", lifespan=lifespan)
    RUNS_DIR.mkdir(exist_ok=True)
    app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")

    @app.get("/")
    async def index():
        return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    async def state():
        return jsonable(d.snapshot())

    @app.get("/api/health")
    async def health():
        return {"service": "vr4-dashboard", "revision": SOURCE_REVISION,
                "mode": "dry-run" if d.dry_run else ("fake-brain" if d.fake_brain else "live"),
                "station": d.link["state"], "busy": d.busy()}

    @app.get("/dashboard.js")
    async def dashboard_script():
        return FileResponse(HERE / "dashboard.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get('/interaction.js')
    async def interaction_script():
        return FileResponse(HERE / 'interaction.js', media_type='text/javascript', headers={'Cache-Control':'no-store'})

    @app.get("/api/camera/{camera}")
    async def camera(camera: str):
        masked = {s.masked_camera for s in load_skills().values() if s.masked_camera}
        if camera not in {d.s.wrist_cam, d.s.scene_cam} | masked:
            return JSONResponse({"error": "unknown camera"}, status_code=404)
        try:
            data, mime = await d.read_cached("camera:" + camera, lambda: d.station.snapshot(camera), 0.4)
            return Response(data, media_type=mime, headers={"Cache-Control": "no-store"})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=503)

    @app.get('/api/policy-view')
    async def policy_view():
        state = d.agent.state if d.agent else None
        skill = load_skills().get(state.current) if state and state.current else None
        if not skill or state.stage.value != 'pick':
            return JSONResponse({'error':'No active pickup policy'}, status_code=409)
        try:
            status = await d.read_cached('mask-status', lambda: d.station.camera_status(skill.masked_camera), .4)
            if status.get('target') != skill.target or (skill.camera_view and status.get('view') != skill.camera_view):
                raise ValueError('Waiting for the active policy target/view')
            return {'camera':skill.masked_camera, 'target':skill.target, 'view':skill.camera_view,
                    'demo':d.dry_run}
        except Exception as e:
            return JSONResponse({'error':str(e)}, status_code=503)

    @app.get("/api/flaps")
    async def flaps():
        from .flaps import track_frame
        try:
            data, _ = await d.read_cached("camera:" + d.s.scene_cam,
                                        lambda: d.station.snapshot(d.s.scene_cam), 0.4)
            result = await asyncio.to_thread(track_frame, data)
            return {"ok": True, "demo": d.dry_run, "ts": time.time(), **result}
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e) or type(e).__name__}, status_code=503)

    @app.get("/api/speech")
    async def speech_status():
        return d.speech.status.to_dict() if d.speech else {"stt": "off", "tts": "off"}

    @app.post("/api/speech/enable")
    async def speech_enable():
        if d.speech is None:
            from .speech import Speech
            d.speech = Speech()
            d.speech.load_async()
        return d.speech.status.to_dict()

    @app.post("/api/speech/transcribe")
    async def transcribe(req: Request):
        if d.speech is None or d.speech.status.stt != "ready":
            return JSONResponse({"error": "Local speech recognition is not ready"}, status_code=503)
        audio = bytearray()
        async for chunk in req.stream():
            audio.extend(chunk)
            if len(audio) > 4_000_000:
                return JSONResponse({"error": "Recording too long (maximum 4 MB)"}, status_code=413)
        try:
            text = await asyncio.to_thread(d.speech.transcribe_wav, bytes(audio))
            return {"text": text}
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=422)

    @app.post("/api/speech/synthesize")
    async def synthesize(req: Request):
        if d.speech is None or d.speech.status.tts != "ready":
            return JSONResponse({"error": "Local voice is not ready"}, status_code=503)
        body = await req.json()
        text = str(body.get("text", "")).strip()
        if not text or len(text) > 400:
            return JSONResponse({"error": "Supply 1 to 400 characters"}, status_code=422)
        try:
            data = await asyncio.to_thread(d.speech.synthesize, text)
            return Response(data, media_type="audio/wav", headers={"Cache-Control": "no-store"})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=503)

    @app.post("/api/order")
    async def order(req: Request):
        body = await req.json()
        res = await d.order(str(body.get("text", "")), str(body.get('request_id',''))[:120])
        return res if res["ok"] else JSONResponse(res, status_code=409)

    @app.post("/api/abort")
    async def abort():
        await d.abort()
        return {"ok": True}

    @app.post('/api/home-release')
    async def home_release():
        result = await d.home_release()
        return JSONResponse(result, status_code=202 if result['ok'] else 409)

    @app.post("/api/reconnect")
    async def reconnect():
        if d.busy():
            return JSONResponse({"ok": False, "error": "mission running"}, status_code=409)
        if d.station:
            try:
                await d.station.close()
            except Exception:
                pass
        await d.connect()
        return {"ok": d.link["state"] == "online", "link": d.link}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue()
        d.hub.clients.add(q)
        try:
            await sock.send_json(jsonable(d.snapshot()))
            while True:
                await sock.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            d.hub.clients.discard(q)

    return app


def main(argv: list[str] | None = None) -> None:
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(prog="python -m orchestrator.dashboard", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="demo station + demo brain: no robot, no API")
    p.add_argument("--fake-brain", action="store_true", help="real station, no Claude calls")
    p.add_argument("--port", type=int, default=8770)
    args = p.parse_args(argv)
    d = Dashboard(args.dry_run, args.fake_brain)
    print(f"VR4 dashboard: http://localhost:{args.port}   "
          f"({'DRY RUN' if args.dry_run else 'LIVE station'}; brain: {d.brain_label()}; Ctrl-C to quit)")
    uvicorn.run(create_app(d), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
