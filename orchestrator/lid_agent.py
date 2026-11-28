"""LidAgent: push the four box flaps shut after every requested item is placed (simulator design).

Per flap, in placement.json lid.close_order (the opposite x pair first, then the y pair), with the
gripper closed:
    normal approach (gripper pointing down):
        above the start -> down to the start (outside the flap, below the rim)       planned, then straight
        push up over the fold -> push down to shut (one flap length inward, rim level)  straight lines
        back up                                                                          straight
    side approach (gripper horizontal, sliding under the flap) when the start can't be reached from above.
Every leg is planned read-only from the LIVE arm state first (motion-service "plan"), then executed with
an awaited move. Obstacles: the box, the workcell, and the flaps still open - not the flap being pushed and
not flaps already shut (as in the simulator). Unlike the simulator there is NO fallback that lets the
gripper touch a wall: a leg that can't be planned stops the lid step with the arm where it is.

Flap angles are not measured (one overhead image does not give them): the explicit assumption in
config/mission.yaml (lid.flap_angle_deg, default 180 = folded flat outward) sets where each push starts.
A flap that is less open than assumed is reached from further out, which is the safe side.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import json
from pathlib import Path

from .config import ROOT, MissionConfig
from .motion_gate import MissionAborted, MotionGate
from .place_layout import Layout


@dataclass
class LidResult:
    ok: bool = False
    flaps: list[dict] = field(default_factory=list)   # per flap: label, approach, travel_up, legs
    failed_flap: str = ""
    failed_leg: str = ""
    error: str = ""
    home: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LidFailed(RuntimeError):
    def __init__(self, flap: str, leg: str, detail: str):
        super().__init__(f"{flap} {leg}: {detail}")
        self.flap, self.leg, self.detail = flap, leg, detail


class LidAgent:
    def __init__(self, gate: MotionGate, layout: Layout, cfg: MissionConfig, log, home: list[float],
                 home_pose: dict | None = None):
        self.gate, self.layout, self.cfg, self.log = gate, layout, cfg, log
        self.home, self.home_pose = list(home), home_pose

    def _linear(self) -> dict:
        return {"line_tolerance_mm": self.cfg.linear_line_tolerance_mm,
                "orientation_tolerance_deg": self.cfg.linear_orientation_tolerance_deg}

    def _obstacles(self, state: dict[str, float], skip: tuple = ()) -> list[dict]:
        shut = tuple(lb for lb, a in state.items() if a <= 0.0)
        return (self.layout.box_obstacles("none", state, skip=shut + tuple(skip))
                + self.layout.workcell(self.cfg.workcell_obstacles))

    def _down(self, pt: dict, theta: float) -> dict:
        return dict(x=pt["x"], y=pt["y"], z=pt["z"] + self.layout.gripper_tip, o_x=0.0, o_y=0.0, o_z=-1.0,
                    theta=theta)

    async def close(self) -> LidResult:
        res = LidResult()
        state = {lb: float(self.cfg.lid_flap_angle_deg) for lb in self.layout.lid["close_order"]}
        self.log("lid_start", flap_angles=state, order=self.layout.lid["close_order"],
                 assumption="flap angles are configured (lid.flap_angle_deg), not measured")
        try:
            try:
                await self._close_gripper()
            except LidFailed:
                raise
            except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted):
                raise
            except Exception as e:  # e.g. the xArm reports its E-stop pressed
                raise LidFailed("-", "close gripper", f"{type(e).__name__}: {e}") from e
            for label in self.layout.lid["close_order"]:
                flap = await self._close_flap(label, state)
                res.flaps.append(flap)
                state[label] = 0.0
            await self._home(res)
            res.ok = True
        except LidFailed as e:
            res.failed_flap, res.failed_leg, res.error = e.flap, e.leg, e.detail
        finally:
            self.log("lid_result", **res.to_dict())
        return res

    async def _close_gripper(self) -> None:
        await self.gate.gripper_set(self.cfg.gripper_closed_value)
        deadline = time.monotonic() + self.cfg.gripper_release_timeout_s
        while True:
            pos = (await self.gate.gripper_get()).get(self.cfg.gripper_read_key)
            if pos is not None and float(pos) <= self.cfg.lid_gripper_closed_reached:
                self.log("lid_gripper_closed", pos=pos)
                return
            if time.monotonic() > deadline:
                raise LidFailed("-", "close gripper", f"gripper read {pos}, needs <= {self.cfg.lid_gripper_closed_reached:g}")
            await asyncio.sleep(0.25)

    def taught_path(self, label: str) -> list[list[float]] | None:
        """A hand-guided recording for this flap (tools/record_joints.py), thinned to the samples where a joint
        moved at least lid_replay_min_step_deg (first and last kept)."""
        f = Path(self.cfg.lid_taught_dir)
        f = (f if f.is_absolute() else ROOT / f) / f"{label}.json"
        if not f.exists():
            return None
        J = json.loads(f.read_text(encoding="utf-8"))["joints_deg"]
        out = [J[0]]
        for j in J[1:]:
            if max(abs(a - b) for a, b in zip(j, out[-1])) >= self.cfg.lid_replay_min_step_deg:
                out.append(j)
        if out[-1] != J[-1]:
            out.append(J[-1])
        return out

    async def _replay(self, label: str, path: list[list[float]]) -> dict:
        """Taught flap: home (planned), check the arm is at the recording's start, replay it, check the end."""
        await self._home(LidResult())
        j = await self.gate.joints()
        off = max(abs(a - b) for a, b in zip(j, path[0]))
        if off > self.cfg.start_tolerance_deg:
            raise LidFailed(label, "taught start", f"arm {off:.1f} deg from the recording start pose")
        self.log("lid_flap_plan", flap=label, approach="taught (free-drive recording)", waypoints=len(path),
                 max_vel_deg_s=self.cfg.lid_replay_max_vel_deg_s)
        t0 = time.monotonic()
        try:
            await self.gate.move_through_joints(path, self.cfg.lid_replay_max_vel_deg_s)
        except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted):
            raise
        except Exception as e:
            self.log("lid_leg", flap=label, leg="taught replay", ok=False, detail=f"{type(e).__name__}: {e}")
            raise LidFailed(label, "taught replay", f"{type(e).__name__}: {e}") from e
        j = await self.gate.joints()
        off = max(abs(a - b) for a, b in zip(j, path[-1]))
        self.log("lid_leg", flap=label, leg="taught replay", ok=off <= 2.0, seconds=round(time.monotonic() - t0, 2),
                 detail=f"ended {off:.2f} deg from the recording end")
        if off > 2.0:
            raise LidFailed(label, "taught replay", f"ended {off:.1f} deg from the recording end")
        self.log("lid_flap_closed", flap=label, approach="taught")
        return {"flap": label, "approach": "taught", "waypoints": len(path)}

    async def _close_flap(self, label: str, state: dict[str, float]) -> dict:
        L = self.layout
        taught = self.taught_path(label)
        if taught:
            return await self._replay(label, taught)
        with_flap, without = self._obstacles(state), self._obstacles(state, skip=(label,))
        angle = state[label]
        # 1) normal approach from above, highest travel height that plans; 2) side approach
        for travel_up in L.lid_travel_ups():
            wp = L.close_waypoints(label, angle, travel_up)
            th = wp["theta"]
            r = await self.gate.plan_gripper(self._down(wp["start_above"], th), with_flap, None,
                                             timeout=self.cfg.plan_timeout_s, label=f"{label} start")
            if r.get("ok"):
                legs = [("to above the start", self._down(wp["start_above"], th), False, with_flap),
                        ("down to the start", self._down(wp["start"], th), True, with_flap),
                        ("push up over the fold", self._down(wp["peak"], th), True, without),
                        ("push down to shut", self._down({**wp["end"], "z": wp["end"]["z"] - self.cfg.lid_press_extra_down_mm}, th),
                         True, without),
                        ("back up", self._down(wp["end_above"], th), True, without)]
                approach = "from above"
                break
        else:
            for travel_up in L.lid_travel_ups():
                sw = L.side_waypoints(label, travel_up)
                r = await self.gate.plan_gripper(sw["start_above"], with_flap, None,
                                                 timeout=self.cfg.plan_timeout_s, label=f"{label} side start")
                if r.get("ok"):
                    legs = [("to above the side start", sw["start_above"], False, with_flap),
                            ("down beside the box", sw["beside"], True, with_flap),
                            ("slide in under the flap", sw["start"], True, with_flap),
                            ("lift the flap", sw["lift"], True, without),
                            ("over the fold", sw["peak"], True, without),
                            ("push down to shut", sw["end"], True, without),
                            ("back up", sw["end_above"], True, without)]
                    approach = "side (gripper horizontal)"
                    break
            else:
                raise LidFailed(label, "start", "no reachable start from above or from the side")
        self.log("lid_flap_plan", flap=label, angle=angle, approach=approach, travel_up=travel_up,
                 legs=[n for n, *_ in legs])
        for name, pose, linear, obstacles in legs:
            await self._leg(label, name, pose, linear, obstacles)
        self.log("lid_flap_closed", flap=label, approach=approach)
        return {"flap": label, "approach": approach, "travel_up": travel_up, "legs": [n for n, *_ in legs]}

    async def _leg(self, flap: str, name: str, pose: dict, linear: bool, obstacles: list[dict]) -> None:
        t0 = time.monotonic()
        lin = self._linear() if linear else None
        if self.cfg.plan_check:
            r = await self.gate.plan_gripper(pose, obstacles, lin, timeout=self.cfg.plan_timeout_s, label=f"{flap} {name}")
            if not r.get("ok"):
                self.log("lid_leg", flap=flap, leg=name, ok=False, detail=f"no plan: {r.get('error')}")
                raise LidFailed(flap, name, f"no {'straight-line ' if linear else ''}plan ({r.get('error')})")
        try:
            ok = await self.gate.move_gripper(pose, obstacles, lin, timeout=self.cfg.move_timeout_s, label=f"{flap} {name}")
        except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted):
            raise
        except Exception as e:
            self.log("lid_leg", flap=flap, leg=name, ok=False, detail=f"{type(e).__name__}: {e}")
            raise LidFailed(flap, name, f"{type(e).__name__}: {e}") from e
        self.log("lid_leg", flap=flap, leg=name, ok=bool(ok), seconds=round(time.monotonic() - t0, 2),
                 straight=bool(lin))
        if not ok:
            raise LidFailed(flap, name, "motion service reported failure")

    async def _home(self, res: LidResult) -> None:
        try:
            if self.home_pose:
                ok = await self.gate.move_gripper(self.home_pose, self.layout.box_obstacles("none")
                                                  + self.layout.workcell(self.cfg.workcell_obstacles), None,
                                                  timeout=self.cfg.move_timeout_s, label="lid home")
                if not ok:
                    raise LidFailed("-", "home", "planned move toward home failed")
            await self.gate.move_joints(self.home)
            j = await self.gate.joints()
            off = max(abs(a - b) for a, b in zip(j, self.home))
            if off > self.layout.home_tol_deg:
                raise LidFailed("-", "home", f"arm {off:.2f} deg from home")
            res.home = True
            self.log("lid_home", ok=True)
        except (asyncio.CancelledError, KeyboardInterrupt, MissionAborted, LidFailed):
            raise
        except Exception as e:
            raise LidFailed("-", "home", f"{type(e).__name__}: {e}") from e
