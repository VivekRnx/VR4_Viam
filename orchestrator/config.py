"""Settings (.env), the skills registry (config/skills.yaml), named poses and mission settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
RUNS_DIR = ROOT / "runs"

load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    address: str = os.getenv("VIAM_MACHINE_ADDRESS", "")
    api_key_id: str = os.getenv("VIAM_API_KEY_ID", "")
    api_key: str = os.getenv("VIAM_API_KEY", "")
    model: str = os.getenv("BRAIN_MODEL", "claude-haiku-5-5")
    effort: str = os.getenv("BRAIN_EFFORT", "medium")
    # Fast yes/no checks (is the gripper holding the item?) - latency matters more than depth
    fast_model: str = os.getenv("FAST_MODEL", "claude-haiku-5-5")
    # Resource names on the station (reference sheet, "Your station")
    arm: str = "arm"
    gripper: str = "gripper"          # gripper component AND the motion frame placed by PlaceAgent
    wrist_cam: str = "cam"            # raw wrist camera: scene analysis
    scene_cam: str = "overview-cam"   # raw overhead camera: grasp inspection + box detection
    masked_cam: str = "cam-masked"    # the policies' masked view (vr4:sam3:masked-camera)
    motion: str = "builtin"
    teleop: str = "teleop"


@dataclass
class Skill:
    id: str
    task: str
    controller: str
    max_seconds: float
    home_before: bool
    retries: int
    success_check: str = ""
    item: str = ""
    owner: str = ""
    kind: str = "pick"           # pick | pick_and_place | lid
    description: str = ""        # what the object looks like (used by the vision prompts)
    settle_seconds: float = 0.5  # wait before the final check (lids spring back!)
    # ---- deployment binding of a pick policy (see config/skills.yaml) ----
    policy: str = ""             # policy service (model package) behind the controller
    controller_kind: str = "stock"   # vr4 (vr4:vla:controller, ends by itself) | stock (viam-labs:vla:controller)
    masked_camera: str = ""      # policy camera (cam-masked) whose target/view the orchestrator sets
    camera_view: str = ""        # the view this policy was trained on: grey | silhouette | table
    mask_target: str = ""        # masked-camera target (default: the object id)
    inner_attempts: int = 1      # pick tries the controller makes by itself per start (vr4: `attempts`)
    max_policy_attempts: int = 0 # total policy tries per object incl. inner retries (0 = retries + 1)
    unavailable_reason: str = "" # why a pick object has no deployed binding yet
    extra: dict = field(default_factory=dict)

    def describe(self) -> str:
        what = f"item={self.item!r}, " if self.item else ""
        look = f"looks like: {self.description}; " if self.description else ""
        return f"{self.id}: {what}{look}task={self.task!r}, budget={self.max_seconds:.0f}s"

    @property
    def deployed(self) -> bool:
        """Has a configured policy + controller binding (whether it is actually up is a live check)."""
        return bool(self.controller and self.policy)

    @property
    def total_policy_attempts(self) -> int:
        return self.max_policy_attempts or (self.retries + 1) * max(1, self.inner_attempts)

    @property
    def target(self) -> str:
        return self.mask_target or self.id


KNOWN_SKILL_KEYS = {"id", "task", "controller", "max_seconds", "home_before", "retries", "success_check",
                    "item", "owner", "kind", "description", "settle_seconds", "policy", "controller_kind",
                    "masked_camera", "camera_view", "mask_target", "inner_attempts", "max_policy_attempts",
                    "unavailable_reason"}


def load_skills(path: Path | None = None) -> dict[str, Skill]:
    path = path or CONFIG_DIR / "skills.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defaults = data.get("defaults", {})
    skills: dict[str, Skill] = {}
    for raw in data.get("skills") or []:
        merged = {**defaults, **raw}
        if merged["id"] in skills:
            raise ValueError(f"duplicate skill id {merged['id']!r} in {path}")
        kind = merged.get("controller_kind") or "stock"
        if kind not in ("vr4", "stock"):
            raise ValueError(f"{merged['id']}: controller_kind must be vr4 or stock, got {kind!r}")
        skills[merged["id"]] = Skill(
            id=merged["id"],
            task=merged["task"],
            controller=merged.get("controller") or "",
            max_seconds=float(merged.get("max_seconds", 60)),
            home_before=bool(merged.get("home_before", True)),
            retries=int(merged.get("retries", 1)),
            success_check=merged.get("success_check", ""),
            item=merged.get("item", ""),
            owner=merged.get("owner", ""),
            kind=merged.get("kind", "pick"),
            description=merged.get("description", ""),
            settle_seconds=float(merged.get("settle_seconds", 0.5)),
            policy=merged.get("policy") or "",
            controller_kind=kind,
            masked_camera=merged.get("masked_camera") or "",
            camera_view=merged.get("camera_view") or "",
            mask_target=merged.get("mask_target") or "",
            inner_attempts=int(merged.get("inner_attempts", 1)),
            max_policy_attempts=int(merged.get("max_policy_attempts", 0)),
            unavailable_reason=merged.get("unavailable_reason") or "",
            extra={k: v for k, v in merged.items() if k not in KNOWN_SKILL_KEYS},
        )
    return skills


def pick_objects(skills: dict[str, Skill]) -> dict[str, Skill]:
    """The packable catalog: one pick skill per object."""
    return {k: v for k, v in skills.items() if v.kind == "pick"}


POSES_FILE = CONFIG_DIR / "poses.yaml"


def load_pose(name: str, path: Path | None = None) -> list[float] | None:
    """Joint angles (degrees) for a named pose in config/poses.yaml.

    A pose may alias another by name (checkpoint: home). Returns None while the
    pose is still a placeholder."""
    data = yaml.safe_load((path or POSES_FILE).read_text(encoding="utf-8")) or {}
    value, seen = data.get(name), {name}
    while isinstance(value, str):
        if value in seen:
            raise ValueError(f"pose alias loop at {value!r}")
        seen.add(value)
        value = data.get(value)
    if value is None:
        return None
    joints = [float(j) for j in value]
    if len(joints) != 6:
        raise ValueError(f"pose {name!r} needs 6 joint angles, got {len(joints)}")
    return joints


# Dry-run ONLY (fake station): the rehearsal needs SOME inspection joints while config/poses.yaml `inspect`
# is unrecorded. Never used with the real arm; the mission log says when it is used.
DRY_RUN_INSPECT = [-5.0, -20.0, -45.0, 0.0, 30.0, -7.0]


def load_home() -> list[float] | None:
    return load_pose("home")


def save_pose(name: str, joints: list[float], path: Path | None = None) -> None:
    """Write one named pose (6 joints, degrees), keeping the rest of poses.yaml (comments included)."""
    if not name.isidentifier():
        raise ValueError(f"pose name must be a plain identifier, got {name!r}")
    if len(joints) != 6:
        raise ValueError(f"pose {name!r} needs 6 joint angles, got {len(joints)}")
    path = path or POSES_FILE
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    value = "[" + ", ".join(f"{float(j):.3f}" for j in joints) + "]"
    lines, replaced = [], False
    for ln in text.splitlines():
        if ln.split("#")[0].strip().startswith(f"{name}:"):
            lines.append(f"{name}: {value}")
            replaced = True
        else:
            lines.append(ln)
    if not replaced:
        lines.append(f"{name}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_home(joints: list[float]) -> None:
    save_pose("home", joints)


# ---------------------------------------------------------------- mission settings (config/mission.yaml)

MISSION_FILE = CONFIG_DIR / "mission.yaml"


@dataclass
class MissionConfig:
    time_budget_s: float = 600.0          # a judged run is ten minutes
    min_attempt_s: float = 45.0           # don't start a new pick attempt with less time left than this
    # pick / controller lifecycle
    poll_s: float = 0.5
    startup_timeout_s: float = 8.0        # controller must show it started within this
    stop_timeout_s: float = 10.0          # ...and be quiescent within this after stop
    arm_settle_timeout_s: float = 5.0
    fresh_frame_timeout_s: float = 15.0   # masked camera must serve a new frame of the target/view
    start_tolerance_deg: float = 2.0      # arm this close to the saved home before a pick
    # inspection
    inspection_settle_s: float = 0.5
    # box
    box_capture_from: str = "current"     # current (inspection pose) | home
    box_require_found: bool = True
    # gripper (raw values of the deployed gripper do_command)
    gripper_open_value: float = 840.0
    gripper_closed_value: float = 2.0
    gripper_read_key: str = "pos"
    gripper_open_reached: float = 800.0
    gripper_release_timeout_s: float = 12.0  # gripper moves stall the arm up to ~10 s on this station
    # placement execution
    flap_assumption: str = "135"          # none | flat | upright | closed | <degrees open>
    workcell_obstacles: list[str] = field(default_factory=lambda: ["table", "wall-front", "wall-side"])
    linear_line_tolerance_mm: float = 5.0
    linear_orientation_tolerance_deg: float = 5.0
    plan_check: bool = True
    allow_unconstrained_fallback: bool = False
    move_timeout_s: float = 60.0
    plan_timeout_s: float = 30.0
    grasp_offset_mm: dict[str, list[float]] = field(default_factory=dict)
    # lid closing (orchestrator/lid_agent.py)
    lid_flap_angle_deg: float = 180.0     # assumed opening of every flap (0 shut, 90 upright, 180 flat outward)
    lid_gripper_closed_reached: float = 100.0  # gripper read <= this = closed (pushes are made with it closed)
    lid_taught_dir: str = "config/taught"      # <flap label>.json from tools/record_joints.py replaces planning
    lid_replay_max_vel_deg_s: float = 30.0     # joint speed cap for taught-path replay
    lid_replay_min_step_deg: float = 1.0       # keep a recorded sample when any joint moved this much
    lid_press_extra_down_mm: float = 0.0       # planned flaps: end the push-down this much lower than the sim
    source: str = ""

    def problems(self) -> list[str]:
        p = []
        if not self.gripper_open_value > self.gripper_open_reached > self.gripper_closed_value:
            p.append("gripper values must satisfy open_value > open_reached > closed_value")
        if self.box_capture_from not in ("current", "home"):
            p.append(f"box.capture_from must be current or home, got {self.box_capture_from!r}")
        if self.flap_assumption not in ("none", "flat", "upright", "closed"):
            try:
                float(self.flap_assumption)
            except ValueError:
                p.append(f"placement.flap_assumption {self.flap_assumption!r} is not a mode or an angle")
        for oid, off in self.grasp_offset_mm.items():
            if len(off) != 3:
                p.append(f"grasp_offset_mm.{oid} needs [dx, dy, dz]")
        if self.time_budget_s <= 0:
            p.append("time_budget_s must be positive")
        return p


def load_mission_config(path: Path | None = None) -> MissionConfig:
    path = path or MISSION_FILE
    if not path.exists():
        return MissionConfig(source="defaults")
    d: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    pick, insp, box = d.get("pick") or {}, d.get("inspection") or {}, d.get("box") or {}
    grip, place = d.get("gripper") or {}, d.get("placement") or {}
    c = MissionConfig(source=str(path))
    c.time_budget_s = float(d.get("time_budget_s", c.time_budget_s))
    c.min_attempt_s = float(d.get("min_attempt_s", c.min_attempt_s))
    for k in ("poll_s", "startup_timeout_s", "stop_timeout_s", "arm_settle_timeout_s",
              "fresh_frame_timeout_s", "start_tolerance_deg"):
        if k in pick:
            setattr(c, k, float(pick[k]))
    c.inspection_settle_s = float(insp.get("settle_s", c.inspection_settle_s))
    c.box_capture_from = str(box.get("capture_from", c.box_capture_from))
    c.box_require_found = bool(box.get("require_found", c.box_require_found))
    c.gripper_open_value = float(grip.get("open_value", c.gripper_open_value))
    c.gripper_closed_value = float(grip.get("closed_value", c.gripper_closed_value))
    c.gripper_read_key = str(grip.get("read_key", c.gripper_read_key))
    c.gripper_open_reached = float(grip.get("open_reached", c.gripper_open_reached))
    c.gripper_release_timeout_s = float(grip.get("release_timeout_s", c.gripper_release_timeout_s))
    c.flap_assumption = str(place.get("flap_assumption", c.flap_assumption))
    c.workcell_obstacles = list(place.get("workcell_obstacles", c.workcell_obstacles))
    for k in ("linear_line_tolerance_mm", "linear_orientation_tolerance_deg", "move_timeout_s", "plan_timeout_s"):
        if k in place:
            setattr(c, k, float(place[k]))
    c.plan_check = bool(place.get("plan_check", c.plan_check))
    c.allow_unconstrained_fallback = bool(place.get("allow_unconstrained_fallback", c.allow_unconstrained_fallback))
    c.grasp_offset_mm = {k: [float(x) for x in v] for k, v in (place.get("grasp_offset_mm") or {}).items()}
    lid = d.get("lid") or {}
    c.lid_flap_angle_deg = float(lid.get("flap_angle_deg", c.lid_flap_angle_deg))
    c.lid_gripper_closed_reached = float(lid.get("gripper_closed_reached", c.lid_gripper_closed_reached))
    c.lid_taught_dir = str(lid.get("taught_dir", c.lid_taught_dir))
    c.lid_replay_max_vel_deg_s = float(lid.get("replay_max_vel_deg_s", c.lid_replay_max_vel_deg_s))
    c.lid_replay_min_step_deg = float(lid.get("replay_min_step_deg", c.lid_replay_min_step_deg))
    c.lid_press_extra_down_mm = float(lid.get("press_extra_down_mm", c.lid_press_extra_down_mm))
    return c
