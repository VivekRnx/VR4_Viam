"""Hardware layer: everything the brain does to the robot goes through here.

`VLAStation` talks to the real armfarm machine through the Viam Python SDK.
`FakeStation` has the same interface, so the brain can be developed and tested
without the arm (`--dry-run`). `ReadOnlyStation` wraps either one and refuses every
command that could move the arm, write the gripper, switch a camera or start/stop a policy
(used by the readiness report).

What we rely on (verified read-only on example station):
  controller (viam-labs:vla:controller or vr4:vla:controller) DoCommand:
      {"command": "start", "task": "<task>"} -> {"ok": true} | {"ok": false, "error": "already running"}
      {"command": "stop"}      -> arm stays where it is
      {"command": "status"}    -> stock: running flag; vr4: state idle|running|stopped|error|done,
                                  phase, attempt, result picked|missed:empty|missed:timeout|stopped, last_error
  policy (viam-labs:openvino-physicalai:policy) DoCommand: {"command": "status"} -> {"state": "ready", "error": ""}
  cam-masked (vr4:sam3:masked-camera) DoCommand: {"status": true} | {"target": id, "view": v} -> target/view/frames
  gripper DoCommand: {"get": true} -> {"pos": raw}; {"set": raw}
  motion `builtin`: move(gripper, PoseInFrame, world_state, constraints) (awaited execution);
                    do_command({"plan": MoveRequest json}) plans from the live state without moving.
  teleop DoCommand: {"command": "stop"}   (must be stopped before a policy run)
"""
from __future__ import annotations

import asyncio
import base64
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import ROOT, Settings


class Station(Protocol):
    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def resources(self) -> list[str]: ...
    async def resource_names(self) -> list[dict[str, str]]: ...
    async def refresh(self) -> None: ...
    async def status(self, service: str) -> dict[str, Any]: ...
    async def start_skill(self, controller: str, task: str) -> dict[str, Any]: ...
    async def stop_skill(self, controller: str) -> dict[str, Any]: ...
    async def is_running(self, controller: str) -> tuple[bool, dict[str, Any]]: ...
    async def snapshot(self, camera: str) -> tuple[bytes, str]: ...
    async def camera_status(self, camera: str) -> dict[str, Any]: ...
    async def camera_command(self, camera: str, command: dict[str, Any]) -> dict[str, Any]: ...
    async def joints(self) -> list[float]: ...
    async def move_joints(self, joints_deg: list[float]) -> None: ...
    async def move_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 60.0, label: str = "") -> bool: ...
    async def plan_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 30.0, label: str = "") -> dict[str, Any]: ...
    async def gripper_pose(self) -> dict[str, float]: ...
    async def gripper_get(self) -> dict[str, Any]: ...
    async def gripper_set(self, raw: float) -> dict[str, Any]: ...
    async def arm_is_moving(self) -> bool: ...
    async def stop_arm(self) -> None: ...
    async def stop_teleop(self) -> None: ...
    async def emergency_stop(self) -> None: ...


def _is_running(status: dict[str, Any]) -> bool:
    for key in ("running", "is_running"):
        if isinstance(status.get(key), bool):
            return status[key]
    state = str(status.get("state", "")).lower()
    return state in {"running", "active", "started"}


def world_state(obstacles: list[dict]):
    """place_layout obstacle dicts (label, center, dims, ov) -> Viam WorldState in the world frame."""
    from viam.proto.common import Geometry, GeometriesInFrame, Pose, RectangularPrism, Vector3, WorldState
    geoms = []
    for o in obstacles:
        (x, y, z), (dx, dy, dz), (ox, oy, oz, th) = o["center"], o["dims"], o["ov"]
        geoms.append(Geometry(center=Pose(x=x, y=y, z=z, o_x=ox, o_y=oy, o_z=oz, theta=th),
                              box=RectangularPrism(dims_mm=Vector3(x=dx, y=dy, z=dz)), label=o["label"]))
    return WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=geoms)])


class VLAStation:
    def __init__(self, settings: Settings):
        self.s = settings
        self.robot = None
        self._cache: dict[str, Any] = {}
        self._active: set[str] = set()

    async def connect(self) -> None:
        from viam.robot.client import RobotClient

        if not (self.s.address and self.s.api_key and self.s.api_key_id):
            raise RuntimeError("Set VIAM_MACHINE_ADDRESS, VIAM_API_KEY_ID, VIAM_API_KEY in .env")
        opts = RobotClient.Options.with_api_key(api_key=self.s.api_key, api_key_id=self.s.api_key_id)
        # Re-read the resource list every 5 s: teammates edit the machine config while we're connected,
        # and by default the client never notices new/restarted resources.
        opts.refresh_interval = 5
        for attempt in range(1, 5):  # the station drops connections while teammates restart modules
            try:
                self.robot = await RobotClient.at_address(self.s.address, opts)
                # Right after connecting the client can list a resource without having registered
                # its client yet (ResourceNotFoundError on from_robot). One refresh fixes that.
                await self.robot.refresh()
                return
            except ConnectionError:
                if attempt == 4:
                    raise
                print(f"connect to {self.s.address} failed (attempt {attempt}/4), retrying in {2 * attempt}s")
                await asyncio.sleep(2 * attempt)

    async def close(self) -> None:
        if self.robot:
            await self.robot.close()

    async def refresh(self) -> None:
        """Re-read the machine's resources now (a newly deployed policy shows up without a restart)."""
        await self.robot.refresh()
        self._cache = {k: v for k, v in self._cache.items()
                       if k.split(":", 1)[1] in {r.name for r in self.robot.resource_names}}

    async def resources(self) -> list[str]:
        return sorted(
            f"{r.name}  ({r.namespace}:{r.type}:{r.subtype})" for r in self.robot.resource_names
        )

    async def resource_names(self) -> list[dict[str, str]]:
        return sorted(({"name": r.name, "api": f"{r.namespace}:{r.type}:{r.subtype}"}
                       for r in self.robot.resource_names), key=lambda d: (d["api"], d["name"]))

    def _client(self, cls, name: str):
        """Client for resource `name` of type `cls` (Arm, Camera, Gripper, Generic, ...).

        cls.from_robot only finds resources the SDK registered after connecting, and on this
        station that step sometimes registers nothing at all (all resources listed and READY,
        yet ResourceNotFoundError). Then the client is built straight from the SDK registry on
        the open channel - the same object from_robot would have returned."""
        key = f"{cls.__name__}:{name}"
        if key not in self._cache:
            from viam.errors import ResourceNotFoundError
            from viam.resource.registry import Registry
            try:
                self._cache[key] = cls.from_robot(self.robot, name)
            except ResourceNotFoundError:
                if name not in {r.name for r in self.robot.resource_names}:
                    raise
                self._cache[key] = Registry.lookup_api(cls.API).create_rpc_client(name, self.robot._channel)
        return self._cache[key]

    def _service(self, name: str):
        """DoCommand client for a generic service (controller, policy, teleop)."""
        from viam.services.generic import Generic
        return self._client(Generic, name)

    async def status(self, service: str) -> dict[str, Any]:
        return dict(await self._service(service).do_command({"command": "status"}))

    async def start_skill(self, controller: str, task: str) -> dict[str, Any]:
        self._active.add(controller)
        return dict(await self._service(controller).do_command({"command": "start", "task": task}))

    async def stop_skill(self, controller: str) -> dict[str, Any]:
        result = dict(await self._service(controller).do_command({"command": "stop"}))
        self._active.discard(controller)
        return result

    async def is_running(self, controller: str) -> tuple[bool, dict[str, Any]]:
        st = await self.status(controller)
        return _is_running(st), st

    async def _from_robot(self, cls, name: str):
        """Kept for callers in tools/: same as _client."""
        return self._client(cls, name)

    async def snapshot(self, camera: str) -> tuple[bytes, str]:
        from viam.components.camera import Camera

        cam = self._client(Camera, camera)
        images, _ = await cam.get_images()
        # RealSense / Astra return color + depth; pick the color frame.
        for img in images:
            mime = str(img.mime_type)
            if mime in ("image/jpeg", "image/png"):
                return img.data, mime
        raise RuntimeError(f"{camera}: no jpeg/png frame in {[str(i.mime_type) for i in images]}")

    async def camera_command(self, camera: str, command: dict[str, Any]) -> dict[str, Any]:
        from viam.components.camera import Camera
        return dict(await self._client(Camera, camera).do_command(command))

    async def camera_status(self, camera: str) -> dict[str, Any]:
        return await self.camera_command(camera, {"status": True})

    def _arm(self):
        from viam.components.arm import Arm
        return self._client(Arm, self.s.arm)

    def _gripper(self):
        from viam.components.gripper import Gripper
        return self._client(Gripper, self.s.gripper)

    def _motion(self):
        from viam.services.motion import MotionClient
        return self._client(MotionClient, self.s.motion)

    async def joints(self) -> list[float]:
        return list((await self._arm().get_joint_positions()).values)

    async def move_joints(self, joints_deg: list[float]) -> None:
        from viam.proto.component.arm import JointPositions

        await self._arm().move_to_joint_positions(JointPositions(values=joints_deg))

    async def move_through_joints(self, path: list[list[float]], max_vel_deg_s: float | None = None,
                                  max_acc_deg_s2: float | None = None) -> None:
        """Joint-space replay of a taught path (degrees), awaited, with optional speed/acceleration caps."""
        from viam.proto.component.arm import JointPositions, MoveOptions
        opts = None
        if max_vel_deg_s:
            opts = MoveOptions(max_vel_degs_per_sec=float(max_vel_deg_s),
                               max_acc_degs_per_sec2=float(max_acc_deg_s2 or 2 * max_vel_deg_s))
        await self._arm().move_through_joint_positions([JointPositions(values=list(p)) for p in path], opts)

    def _move_request_parts(self, pose: dict, linear: dict | None):
        from viam.proto.common import Pose, PoseInFrame
        from viam.proto.service.motion import Constraints, LinearConstraint
        dest = PoseInFrame(reference_frame="world", pose=Pose(**pose))
        cons = None
        if linear:
            cons = Constraints(linear_constraint=[LinearConstraint(
                line_tolerance_mm=float(linear["line_tolerance_mm"]),
                orientation_tolerance_degs=float(linear["orientation_tolerance_deg"]))])
        return dest, cons

    async def move_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 60.0, label: str = "") -> bool:
        """Plan from the LIVE arm state and execute (awaited) with the builtin motion service."""
        dest, cons = self._move_request_parts(pose, linear)
        ok = await self._motion().move(self.s.gripper, dest, world_state=world_state(obstacles),
                                       constraints=cons, timeout=timeout)
        return bool(ok)

    async def plan_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 30.0, label: str = "") -> dict[str, Any]:
        """Read-only feasibility check: the motion service's "plan" DoCommand plans from the live arm state
        and returns the joint path WITHOUT executing it. Never raises; {"ok": False, "error"} on failure."""
        from google.protobuf.json_format import MessageToJson
        from viam.proto.service.motion import MoveRequest
        dest, cons = self._move_request_parts(pose, linear)
        req = MoveRequest(name=self.s.motion, component_name=self.s.gripper, destination=dest,
                          world_state=world_state(obstacles))
        if cons is not None:
            req.constraints.CopyFrom(cons)
        t = time.perf_counter()
        try:
            out = await asyncio.wait_for(self._motion().do_command({"plan": MessageToJson(req)}), timeout)
            return {"ok": True, "waypoints": len(out.get("plan") or []), "seconds": round(time.perf_counter() - t, 2)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:400], "seconds": round(time.perf_counter() - t, 2)}

    async def gripper_pose(self) -> dict[str, float]:
        p = (await self._motion().get_pose(self.s.gripper, "world")).pose
        return dict(x=p.x, y=p.y, z=p.z, o_x=p.o_x, o_y=p.o_y, o_z=p.o_z, theta=p.theta)

    async def gripper_get(self) -> dict[str, Any]:
        return dict(await self._gripper().do_command({"get": True}))

    async def gripper_set(self, raw: float) -> dict[str, Any]:
        return dict(await self._gripper().do_command({"set": raw}))

    async def arm_is_moving(self) -> bool:
        return bool(await self._arm().is_moving())

    async def stop_arm(self) -> None:
        await self._arm().stop()

    async def stop_teleop(self) -> None:
        try:
            await self._service(self.s.teleop).do_command({"command": "stop"})
        except Exception:
            pass  # not running / not configured

    async def emergency_stop(self) -> None:
        """Software stop. Not a replacement for the red E-stop on the controller box."""
        for name in list(self._active):
            try:
                await self.stop_skill(name)
            except Exception:
                pass
        try:
            await self._arm().stop()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Read-only guard (readiness report, diagnostics)
# --------------------------------------------------------------------------

class ReadOnlyViolation(PermissionError):
    pass


class ReadOnlyStation:
    """Exposes only reads. Any motion, gripper write, camera switch or controller start/stop raises."""

    READ = {"connect", "close", "resources", "resource_names", "refresh", "status", "is_running", "snapshot",
            "camera_status", "joints", "gripper_get", "gripper_pose", "arm_is_moving", "s"}

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name: str):
        if name in self.READ:
            return getattr(self._inner, name)
        raise ReadOnlyViolation(f"{name!r} is not allowed in read-only mode")


# --------------------------------------------------------------------------
# Fake station for --dry-run and tests
# --------------------------------------------------------------------------

def _gray_png(w: int = 64, h: int = 48) -> bytes:
    raw = b"".join(b"\x00" + b"\x80" * w for _ in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


DATA = ROOT / "tests" / "data"
FAKE_RESOURCES = [
    ("arm", "rdk:component:arm"), ("gripper", "rdk:component:gripper"), ("ceiling", "rdk:component:gripper"),
    ("cam", "rdk:component:camera"), ("overview-cam", "rdk:component:camera"), ("cam-masked", "rdk:component:camera"),
    ("builtin", "rdk:service:motion"), ("teleop", "rdk:service:generic"),
    ("policy-ball", "rdk:service:generic"), ("policy-box", "rdk:service:generic"),
    ("policy-cap", "rdk:service:generic"), ("policy-pouch", "rdk:service:generic"),
    ("controller-ball", "rdk:service:generic"), ("controller-box", "rdk:service:generic"),
    ("controller-cap", "rdk:service:generic"), ("controller-pouch", "rdk:service:generic"),
    ("policy-cap-15k", "rdk:service:generic"), ("controller-cap-15k", "rdk:service:generic"),
    ("policy-smolvla-n20", "rdk:service:generic"), ("controller-smolvla-cap-n20", "rdk:service:generic"),
    ("policy-shirt-15k", "rdk:service:generic"), ("controller-shirt-15k", "rdk:service:generic"),
    ("controller-smolvla-shirt-n20", "rdk:service:generic"),
]


@dataclass
class FakeController:
    """One scripted controller run. Times are seconds after `start`."""
    start_response: dict = field(default_factory=lambda: {"ok": True})
    startup_s: float = 0.0          # status still shows the previous state for this long
    run_s: float | None = None      # None = the station's run_seconds
    result: str = "picked"          # vr4 terminal result: picked | missed:empty | missed:timeout | stopped
    error: str = ""                 # non-empty -> terminal state "error" with this last_error
    attempts_used: int = 1
    never_ends: bool = False        # keeps running until stopped (stock controller behaviour)
    ignore_stop: bool = False       # stop does not take effect (not quiescent)


class FakeStation:
    """No hardware. Controllers follow FakeController scripts (default: run `run_seconds`, then
    done/picked); every command is recorded in `calls` so tests can assert what happened in which order."""

    def __init__(self, run_seconds: float = 1.0, resources: list[tuple[str, str]] | None = None):
        self.run_seconds = run_seconds
        self.calls: list[tuple] = []
        self._joints = [0.0] * 6
        self.res = list(resources or FAKE_RESOURCES)
        self.policy_state: dict[str, dict] = {}
        self.script: dict[str, list[FakeController]] = {}     # controller -> runs, consumed per start
        self._run: dict[str, tuple[FakeController, float]] = {}  # controller -> (script, start time)
        self._ctl_state: dict[str, dict] = {}                   # last status when not running a script
        self.cam = {"state": "running", "target": "cap", "view": "grey", "frames": 0, "fps": 2.0,
                    "score": 0.9, "found": True, "held": False}
        self.camera_fails = False
        self.gripper_pos = 840.0
        self.gripper_stuck = False      # set -> the gripper never reaches the commanded value
        self.fail_moves: set[str] = set()   # move_gripper labels that return False
        self.fail_plans: set[str] = set()   # plan_gripper labels that are infeasible
        self.move_joint_error: Exception | None = None
        self.images: dict[str, tuple[bytes, str]] = {}

    async def connect(self) -> None: ...
    async def close(self) -> None: ...
    async def refresh(self) -> None:
        self.calls.append(("refresh",))

    async def resources(self) -> list[str]:
        return [f"{n}  (fake {api})" for n, api in self.res]

    async def resource_names(self) -> list[dict[str, str]]:
        return [{"name": n, "api": api} for n, api in self.res]

    # ------------------------------------------------------------------ controllers / policies
    def _ctl_status(self, name: str) -> dict[str, Any]:
        if name not in self._run:
            return dict(self._ctl_state.get(name, {"state": "idle", "running": False, "phase": "idle",
                                                   "result": None, "attempt": 0, "last_error": None}))
        sc, t0 = self._run[name]
        t = time.monotonic() - t0
        run_s = self.run_seconds if sc.run_s is None else sc.run_s
        if t < sc.startup_s:
            return dict(self._ctl_state.get(name, {"state": "idle", "running": False}))
        if sc.never_ends or t < sc.startup_s + run_s:
            return {"state": "running", "running": True, "phase": "running", "attempt": 1, "result": None,
                    "last_error": None, "measured_fps": 10.0}
        if sc.error:
            st = {"state": "error", "running": False, "last_error": sc.error, "phase": "running", "result": None}
        else:
            st = {"state": "done", "running": False, "phase": "done", "result": sc.result,
                  "attempt": sc.attempts_used, "last_error": None}
        self._ctl_state[name] = st
        del self._run[name]
        return dict(st)

    async def status(self, service: str) -> dict[str, Any]:
        self.calls.append(("status", service))
        if service.startswith("policy"):
            return dict(self.policy_state.get(service, {"state": "ready", "error": ""}))
        return self._ctl_status(service)

    async def start_skill(self, controller: str, task: str) -> dict[str, Any]:
        self.calls.append(("start", controller, task))
        runs = self.script.get(controller)
        sc = runs.pop(0) if runs else FakeController()
        if sc.start_response.get("ok") is False:
            return dict(sc.start_response)
        self._run[controller] = (sc, time.monotonic())
        return dict(sc.start_response)

    async def stop_skill(self, controller: str) -> dict[str, Any]:
        self.calls.append(("stop", controller))
        if controller in self._run:
            sc, _ = self._run[controller]
            if sc.ignore_stop:
                return {"ok": True}
            del self._run[controller]
        prev = self._ctl_state.get(controller, {})
        self._ctl_state[controller] = {**prev, "state": "stopped" if prev.get("state") != "idle" else "idle",
                                       "running": False}
        return {"ok": True}

    async def is_running(self, controller: str) -> tuple[bool, dict[str, Any]]:
        st = await self.status(controller)
        return _is_running(st), st

    # ------------------------------------------------------------------ cameras
    async def snapshot(self, camera: str) -> tuple[bytes, str]:
        self.calls.append(("snapshot", camera))
        if camera in self.images:
            return self.images[camera]
        name = {"overview-cam": "overview_v3.jpg", "cam": "wrist_all_objects.png"}.get(camera)
        if name and (DATA / name).exists():
            return (DATA / name).read_bytes(), "image/png" if name.endswith(".png") else "image/jpeg"
        return _gray_png(), "image/png"

    async def camera_status(self, camera: str) -> dict[str, Any]:
        self.calls.append(("camera_status", camera))
        if self.camera_fails:
            raise RuntimeError(f"{camera}: not available")
        self.cam["frames"] += 1   # a new frame arrives between reads
        return dict(self.cam)

    async def camera_command(self, camera: str, command: dict[str, Any]) -> dict[str, Any]:
        if set(command) <= {"status"}:
            return await self.camera_status(camera)
        self.calls.append(("camera_command", camera, dict(command)))
        if self.camera_fails:
            raise RuntimeError(f"{camera}: not available")
        if "target" in command:
            self.cam["target"] = str(command["target"])
        if "view" in command:
            self.cam["view"] = str(command["view"])
        return {"target": self.cam["target"], "view": self.cam["view"]}

    # ------------------------------------------------------------------ arm / gripper / motion
    async def joints(self) -> list[float]:
        return list(self._joints)

    async def move_joints(self, joints_deg: list[float]) -> None:
        self.calls.append(("move_joints", tuple(joints_deg)))
        await asyncio.sleep(0)
        if self.move_joint_error:
            raise self.move_joint_error
        self._joints = list(joints_deg)

    async def move_through_joints(self, path: list[list[float]], max_vel_deg_s: float | None = None,
                                  max_acc_deg_s2: float | None = None) -> None:
        self.calls.append(("move_through_joints", len(path), max_vel_deg_s))
        await asyncio.sleep(0)
        if path:
            self._joints = list(path[-1])

    async def move_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 60.0, label: str = "") -> bool:
        self.calls.append(("move_gripper", label, dict(pose), bool(linear)))
        await asyncio.sleep(0)
        return label not in self.fail_moves

    async def plan_gripper(self, pose: dict, obstacles: list[dict], linear: dict | None = None,
                           timeout: float = 30.0, label: str = "") -> dict[str, Any]:
        self.calls.append(("plan_gripper", label, dict(pose), bool(linear)))
        if label in self.fail_plans:
            return {"ok": False, "error": "fake: no plan"}
        return {"ok": True, "waypoints": 5}

    async def gripper_pose(self) -> dict[str, float]:
        return dict(x=300.0, y=0.0, z=400.0, o_x=0.0, o_y=0.0, o_z=-1.0, theta=0.0)

    async def gripper_get(self) -> dict[str, Any]:
        return {"pos": self.gripper_pos}

    async def gripper_set(self, raw: float) -> dict[str, Any]:
        self.calls.append(("gripper_set", float(raw)))
        if not self.gripper_stuck:
            self.gripper_pos = float(raw)
        return {}

    async def arm_is_moving(self) -> bool:
        return False

    async def stop_arm(self) -> None:
        self.calls.append(("stop_arm",))

    async def stop_teleop(self) -> None:
        self.calls.append(("stop_teleop",))

    async def emergency_stop(self) -> None:
        self.calls.append(("estop",))
        self._run.clear()


def b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")
