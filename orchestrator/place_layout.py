"""Shared placement layout: box, slots, tool offset and obstacle geometry (stdlib only).

Used by the production PlaceAgent (orchestrator/place_agent.py) to resolve object slots.
This module has no package-relative imports and no third-party dependencies: on the station it
can be used independently with placement.json.

Data lives in config/placement.json (see its _about notes). Coordinates: mm, Viam world frame.

Slot math (each transform applied exactly once):
    fx, fy        raw fractions of the box from its own near corner (placement.json "slots")
    fy -> 1 - fy  if mirror_spots_y (mirrors the spots INSIDE the box)
    x = x0 + fx*Lx,  y = y_sign * (y0 + fy*Ly)   (y_sign mirrors the whole layout across y = 0)
Poses are for the Viam `gripper` frame pointing straight down: z = claw-tip height + gripper_tip_mm.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FLAP_LABELS = ["flap-near-x", "flap-far-x", "flap-near-y", "flap-far-y"]
DOWN = {"o_x": 0.0, "o_y": 0.0, "o_z": -1.0}
ENV_VAR = "VR4_PLACEMENT_FILE"


def find_layout_file() -> Path:
    """$VR4_PLACEMENT_FILE, else placement.json next to this module (station copy), else the repo config."""
    env = os.getenv(ENV_VAR)
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for cand in (here / "placement.json", here.parent / "config" / "placement.json"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"placement.json not found next to {here} or in {here.parent / 'config'}")


def load_layout(path: str | Path | None = None) -> "Layout":
    p = Path(path) if path else find_layout_file()
    return Layout(json.loads(p.read_text(encoding="utf-8")), str(p))


@dataclass(frozen=True)
class Slot:
    object_id: str
    slot: int
    fx: float
    fy: float


def box_geom(label, cx, cy, cz, dx, dy, dz, rot_y_deg=0.0, rot_x_deg=0.0) -> dict:
    """Axis-aligned box, optionally tilted about x or y - ov orientation (Viam orientation vector)."""
    ox, oy, oz, th = 0.0, 0.0, 1.0, 0.0
    if rot_y_deg:  # tilt about +y: the box's z axis leans toward +x
        r = math.radians(rot_y_deg)
        ox, oy, oz = math.sin(r), 0.0, math.cos(r)
    if rot_x_deg:  # tilt about +x: z leans toward -y
        r = math.radians(rot_x_deg)
        ox, oy, oz = 0.0, -math.sin(r), math.cos(r)
    return {"label": label, "center": [cx, cy, cz], "dims": [dx, dy, dz], "ov": [ox, oy, oz, th]}


def flap_angle(flaps: str) -> float | None:
    """'135' -> 135.0 (degrees open: 0 = shut, 90 = upright, 180 = flat outward). Named modes -> None."""
    try:
        return float(flaps)
    except (TypeError, ValueError):
        return None


class Layout:
    def __init__(self, data: dict[str, Any], source: str = "<dict>"):
        self.data = data
        self.source = source
        b = data["box"]
        self.table_top = float(data["table_top_z"])
        self.box_x0, self.box_y0 = float(b["near_corner_x"]), float(b["near_corner_y"])
        self.box_lx, self.box_ly, self.box_h = float(b["length_x"]), float(b["length_y"]), float(b["height"])
        self.wall_t = float(b["wall_thickness"])
        self.y_sign = float(data["y_sign"])
        self.mirror_spots_y = bool(data["mirror_spots_y"])
        self.gripper_tip = float(data["gripper_tip_mm"])
        self.thetas = [float(t) for t in data.get("gripper_thetas_deg", [0.0])]
        self.approach_height = float(data["approach_height_mm"])
        self.approach_height_for = {k: float(v) for k, v in (data.get("approach_height_for") or {}).items()
                                    if not k.startswith("_")}
        self.approach_step = float(data.get("approach_step_down_mm", 10.0))
        self.release_above_rim = float(data["release_above_rim_mm"])
        self.home_tol_deg = float(data["home_tolerance_deg"])
        self.flap_len = min(self.box_lx, self.box_ly) / 2  # standard box: flaps = half the shorter side
        self.slots: dict[str, Slot] = {}
        for oid, s in (data.get("slots") or {}).items():
            if oid.startswith("_"):
                continue
            fx, fy = s["fraction"]
            self.slots[oid] = Slot(oid, int(s["slot"]), float(fx), float(fy))
        self.workcell_obstacles = [dict(o) for o in data.get("workcell", [])]

    # ------------------------------------------------------------------ derived values
    @property
    def rim_z(self) -> float:
        return self.table_top + self.box_h

    def ordered_slots(self) -> list[Slot]:
        return sorted(self.slots.values(), key=lambda s: s.slot)

    def validate(self) -> list[str]:
        errs = []
        nums = [s.slot for s in self.slots.values()]
        if len(nums) != len(set(nums)):
            errs.append("slot numbers are not unique")
        for s in self.slots.values():
            if not (0.0 <= s.fx <= 1.0 and 0.0 <= s.fy <= 1.0):
                errs.append(f"{s.object_id}: slot fraction {s.fx, s.fy} outside the box (0..1)")
        if self.y_sign not in (1.0, -1.0):
            errs.append(f"y_sign must be +1 or -1, got {self.y_sign}")
        if min(self.box_lx, self.box_ly, self.box_h) <= 0:
            errs.append("box dimensions must be positive")
        if self.approach_height <= self.box_h + self.release_above_rim:
            errs.append("approach height must be above the release height")
        if not self.thetas:
            errs.append("gripper_thetas_deg is empty")
        for oid in self.approach_height_for:
            if oid not in self.slots:
                errs.append(f"approach override for {oid!r}, which has no slot")
        return errs

    def slot(self, object_id: str) -> Slot:
        if object_id not in self.slots:
            raise KeyError(f"no placement slot for object {object_id!r} in {self.source}")
        return self.slots[object_id]

    def effective_fraction(self, object_id: str) -> tuple[float, float]:
        s = self.slot(object_id)
        return s.fx, (1.0 - s.fy if self.mirror_spots_y else s.fy)

    def slot_xy(self, object_id: str) -> tuple[float, float]:
        fx, fy = self.effective_fraction(object_id)
        return self.box_x0 + fx * self.box_lx, self.y_sign * (self.box_y0 + fy * self.box_ly)

    def approach_height_of(self, object_id: str) -> float:
        return self.approach_height_for.get(object_id, self.approach_height)

    def approach_heights(self, object_id: str) -> list[float]:
        """The object's approach height, then step_down steps to the default height (as the simulator
        does when a high approach is out of reach)."""
        h = self.approach_height_of(object_id)
        out = [h]
        step = self.approach_step if self.approach_step > 0 else 10.0
        out += [float(v) for v in range(int(h) - int(step), int(self.approach_height) - 1, -int(step))]
        return out

    def slot_target(self, object_id: str, approach_height: float | None = None,
                    grasp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
        """Gripper-frame points (claw tips + gripper_tip) above the slot and at the release height.
        `grasp_offset` (mm) shifts both points: the adapter hook for future per-object grasp offsets."""
        s = self.slot(object_id)
        x, y = self.slot_xy(object_id)
        dx, dy, dz = (float(v) for v in grasp_offset)
        h = self.approach_height_of(object_id) if approach_height is None else float(approach_height)
        fx, fy = self.effective_fraction(object_id)
        return {"object_id": object_id, "slot": s.slot, "fraction": [s.fx, s.fy], "fraction_effective": [fx, fy],
                "approach_height": h,
                "above": {"x": x + dx, "y": y + dy, "z": self.table_top + h + self.gripper_tip + dz},
                "release": {"x": x + dx, "y": y + dy,
                            "z": self.rim_z + self.release_above_rim + self.gripper_tip + dz}}

    @staticmethod
    def down(theta: float) -> dict:
        return {**DOWN, "theta": float(theta)}

    # ------------------------------------------------------------------ obstacle geometry
    def mirror_y(self, o: dict) -> dict:
        """Apply y_sign to an obstacle built in the unmirrored layout (boxes are symmetric, so mirroring =
        flip the centre's y, the orientation vector's y and theta)."""
        if self.y_sign > 0:
            return o
        (x, y, z), (ox, oy, oz, th) = o["center"], o["ov"]
        return {**o, "center": [x, -y, z], "ov": [ox, -oy, oz, -th if th else 0.0]}

    def flap_specs(self) -> dict[str, dict]:
        """Hinge model of each flap in WORLD coordinates (y_sign applied): hinge = midpoint of the fold line
        (wall centreline, rim height), out = horizontal unit vector away from the box, width = fold-line
        length. The y-side flaps hinge one cardboard thickness higher so that, closed, they lie on top of
        the x-side ones (the x pair is closed first)."""
        x0, y0, t = self.box_x0, self.box_y0, self.wall_t
        x1, y1 = x0 + self.box_lx, y0 + self.box_ly
        cx, cy, z1 = (x0 + x1) / 2, (y0 + y1) / 2, self.table_top + self.box_h
        raw = {"flap-near-x": ((x0 + t / 2, cy, z1), (-1.0, 0.0), self.box_ly),
               "flap-far-x": ((x1 - t / 2, cy, z1), (1.0, 0.0), self.box_ly),
               "flap-near-y": ((cx, y0 + t / 2, z1 + t), (0.0, -1.0), self.box_lx),
               "flap-far-y": ((cx, y1 - t / 2, z1 + t), (0.0, 1.0), self.box_lx)}
        return {label: {"hinge": [hx, self.y_sign * hy, hz], "out": [ux, self.y_sign * uy], "width": w,
                        "length": self.flap_len, "thickness": t}
                for label, ((hx, hy, hz), (ux, uy), w) in raw.items()}

    def flap_geom(self, label: str, angle_deg: float) -> dict:
        """The flap as an obstacle at `angle_deg` open (0 = shut, 90 = upright, 180 = flat outward;
        negative = pressed past shut). A wall_t plate: local z from the hinge to the free edge, local y
        along the hinge, local x the thickness."""
        s = self.flap_specs()[label]
        (hx, hy, hz), (ux, uy), L = s["hinge"], s["out"], s["length"]
        phi = math.radians(angle_deg - 90.0)
        d = (ux * math.sin(phi), uy * math.sin(phi), math.cos(phi))  # hinge -> free edge
        # Viam orientation vector = local z. With theta 0 the local y axis ends up perpendicular to d's
        # horizontal part, i.e. along the hinge (RDK: R = Rz(lon) Ry(lat) Rz(theta)). When the flap is
        # exactly vertical lon is undefined (taken as 0, local y = world y), so y-side flaps (hinge
        # along x) get theta 90 then.
        th = 90.0 if abs(math.sin(phi)) < 1e-6 and uy else 0.0
        return {"label": label, "center": [hx + d[0] * L / 2, hy + d[1] * L / 2, hz + d[2] * L / 2],
                "dims": [s["thickness"], s["width"], L], "ov": [d[0], d[1], d[2], th]}

    def box_obstacles(self, flaps: str, angles: dict[str, float] | None = None, skip: tuple = ()) -> list[dict]:
        """Box walls + floor, plus flaps: a named mode (flat/upright/closed/none), one angle for all four
        ('135'), or per-flap `angles` {label: degrees open}. Flaps in `skip` are left out."""
        x0, y0 = self.box_x0, self.box_y0
        x1, y1 = x0 + self.box_lx, y0 + self.box_ly
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        z0, z1 = self.table_top, self.table_top + self.box_h
        zc = (z0 + z1) / 2
        t, LX, LY, H = self.wall_t, self.box_lx, self.box_ly, self.box_h
        g = [
            box_geom("box-floor", cx, cy, z0 + t / 2, LX, LY, t),
            box_geom("box-wall-near-x", x0 + t / 2, cy, zc, t, LY, H),   # wall closest to the arm (x0)
            box_geom("box-wall-far-x", x1 - t / 2, cy, zc, t, LY, H),
            box_geom("box-wall-near-y", cx, y0 + t / 2, zc, LX, t, H),
            box_geom("box-wall-far-y", cx, y1 - t / 2, zc, LX, t, H),
        ]
        L = self.flap_len
        if flaps == "flat":      # folded out flat, lying at rim height, pointing away from the box
            g += [box_geom("flap-near-x", x0 - L / 2, cy, z1, L, LY, t),
                  box_geom("flap-far-x", x1 + L / 2, cy, z1, L, LY, t),
                  box_geom("flap-near-y", cx, y0 - L / 2, z1, LX, L, t),
                  box_geom("flap-far-y", cx, y1 + L / 2, z1, LX, L, t)]
        elif flaps == "upright":  # standing straight up from the rim
            g += [box_geom("flap-near-x", x0 + t / 2, cy, z1 + L / 2, t, LY, L),
                  box_geom("flap-far-x", x1 - t / 2, cy, z1 + L / 2, t, LY, L),
                  box_geom("flap-near-y", cx, y0 + t / 2, z1 + L / 2, LX, t, L),
                  box_geom("flap-far-y", cx, y1 - t / 2, z1 + L / 2, LX, t, L)]
        elif flaps == "closed":   # folded shut over the opening
            g += [box_geom("flap-closed", cx, cy, z1 + t / 2, LX, LY, t)]
        g = [self.mirror_y(o) for o in g]
        if angles is None and flap_angle(flaps) is not None:  # all 4 flaps hinged open to the same angle
            angles = {label: flap_angle(flaps) for label in FLAP_LABELS}
        if angles:
            g += [self.flap_geom(label, a) for label, a in angles.items() if label not in skip]
        return g

    def workcell(self, labels: list[str] | None = None) -> list[dict]:
        """Workcell obstacles (table, walls, ceiling) as box_geom dicts; `labels` selects a subset."""
        out = []
        for o in self.workcell_obstacles:
            if labels is not None and o["label"] not in labels:
                continue
            (cx, cy, cz), (dx, dy, dz) = o["center"], o["dims"]
            out.append(box_geom(o["label"], float(cx), float(cy), float(cz), float(dx), float(dy), float(dz)))
        return out

    def workcell_value(self, label: str, axis: int) -> float:
        o = next(o for o in self.workcell_obstacles if o["label"] == label)
        return float(o["center"][axis])

    # ------------------------------------------------------------------ lid closing (sim close_sequence)
    @property
    def lid(self) -> dict:
        return self.data.get("lid") or {}

    def lid_travel_ups(self) -> list[float]:
        return [self.flap_len + float(self.lid["travel_up_extra_mm"])] + [float(v) for v in self.lid["travel_fallback_mm"]]

    def close_waypoints(self, label: str, angle: float, travel_up: float | None = None) -> dict:
        """Claw-tip points for pushing one flap shut from `angle` degrees open (same math as the simulator)."""
        c = self.lid
        travel_up = self.lid_travel_ups()[0] if travel_up is None else travel_up
        s = self.flap_specs()[label]
        h, (ux, uy), L, t = s["hinge"], s["out"], s["length"], s["thickness"]
        rim = self.rim_z
        outer = max(0.0, L * math.sin(math.radians(angle - 90.0))) + t / 2  # outermost point of the flap

        def at(off: float, z: float) -> dict:  # `off` mm outward of the fold line, z above the table origin
            return dict(x=h[0] + ux * off, y=h[1] + uy * off, z=z)

        return {"start_above": at(outer + c["close_out_mm"], rim + travel_up),
                "start": at(outer + c["close_out_mm"], rim - c["close_below_rim_mm"]),
                "peak": at(0.0, rim + c["apex_up_frac"] * L),
                "end": at(-L, rim - c["close_end_below_rim_mm"]),
                "end_above": at(-L, rim + self.lid_travel_ups()[0]),
                "theta": 0.0 if ux else 90.0}

    def side_waypoints(self, label: str, travel_up: float | None = None) -> dict:
        """Full gripper poses for the side approach (tool axis horizontal along the fold line, from the flap
        end nearest the arm base; theta 0 = the closed fingers' 32 mm side vertical)."""
        c = self.lid
        travel_up = self.lid_travel_ups()[0] if travel_up is None else travel_up
        s = self.flap_specs()[label]
        h, (ux, uy), L, W = s["hinge"], s["out"], s["length"], s["width"]
        ax = (-uy, ux)
        ends = [(+1, (h[0] + ax[0] * W / 2, h[1] + ax[1] * W / 2)), (-1, (h[0] - ax[0] * W / 2, h[1] - ax[1] * W / 2))]
        sign = min(ends, key=lambda e: math.hypot(*e[1]))[0]
        d = (-sign * ax[0], -sign * ax[1])
        rim, tip = self.rim_z, self.gripper_tip

        def pose(w: float, out: float, z: float) -> dict:
            tx, ty = h[0] + ax[0] * w + ux * out, h[1] + ax[1] * w + uy * out
            return dict(x=tx - d[0] * tip, y=ty - d[1] * tip, z=z, o_x=d[0], o_y=d[1], o_z=0.0, theta=0.0)

        w_out, w_in = sign * (W / 2 + c["side_out_clear_mm"]), sign * (W / 2 - c["side_reach_in_mm"])
        uo = c["side_under_out_mm"]
        return {"start_above": pose(w_out, uo, rim + travel_up),
                "beside": pose(w_out, uo, rim + c["side_under_z_mm"]),
                "start": pose(w_in, uo, rim + c["side_under_z_mm"]),
                "lift": pose(w_in, uo, rim + c["side_lift_z_mm"]),
                "peak": pose(w_in, 0.0, rim + c["apex_up_frac"] * L),
                "end": pose(w_in, -L, rim + c["side_end_z_mm"]),
                "end_above": pose(w_in, -L, rim + travel_up)}
