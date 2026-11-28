"""Read-only readiness report: what is configured, what is deployed, what is loaded.

    python -m orchestrator readiness                       # every object
    python -m orchestrator readiness "place the ball and the cap"   # + whether THIS order can run

Never moves, homes, opens/closes the gripper, switches a camera, or starts/stops anything: the station
is wrapped in ReadOnlyStation, which raises on any such call. Errors are reported, never escalated to
an emergency stop. It re-reads config files and refreshes the resource list on every call, so a newly
deployed policy shows up without restarting anything.

Three separate levels, never merged into one "ready":
  software    configuration valid (bindings, poses, slots, mission settings)
  deployment  the requested objects' policy/controller/camera resources exist on the station
  model load  their policy services report state "ready" (loaded - NOT a validated pick)
  physical    not checked here: grasp/inspection/placement accuracy is validated by a live order
"""
from __future__ import annotations

from typing import Any

from .config import (MissionConfig, Settings, Skill, load_mission_config, load_pose, load_skills, pick_objects)
from .order import parse_order
from .place_layout import Layout, load_layout
from .stage_agent import config_problems, max_joint_offset
from .station import ReadOnlyStation, _is_running


# Object word in deployed service names (controller-<word>[-variant]) -> catalog id. Used only to REPORT
# deployments that are not bound in config/skills.yaml; nothing is ever bound automatically.
NAME_WORDS = {"ball": "soft_ball", "box": "charger_box", "charger": "charger_box", "pouch": "pouch",
              "cap": "cap", "hat": "cap", "shirt": "tshirt", "tshirt": "tshirt"}


def _object_of(service: str) -> str | None:
    parts = service.split("-")
    return NAME_WORDS.get(parts[1]) if len(parts) > 1 else None


async def readiness_report(station, settings: Settings, order: str | None = None,
                           skills: dict[str, Skill] | None = None, layout: Layout | None = None,
                           cfg: MissionConfig | None = None) -> dict[str, Any]:
    ro = station if isinstance(station, ReadOnlyStation) else ReadOnlyStation(station)
    skills = skills if skills is not None else load_skills()
    layout = layout or load_layout()
    cfg = cfg or load_mission_config()
    objects = pick_objects(skills)
    home, inspect = load_pose("home"), load_pose("inspect")
    rep: dict[str, Any] = {"errors": []}

    # ---------------- resources (fresh)
    try:
        await ro.refresh()
    except Exception as e:
        rep["errors"].append(f"resource refresh failed: {e!r}"[:200])
    try:
        res = await ro.resource_names()
    except Exception as e:
        res = []
        rep["errors"].append(f"resource listing failed: {e!r}"[:200])
    names = {r["name"] for r in res}
    rep["resources"] = {"count": len(res),
                        "policies": sorted(n for n in names if n.startswith("policy")),
                        "controllers": sorted(n for n in names if n.startswith("controller")),
                        "cameras": sorted(r["name"] for r in res if r["api"].endswith(":camera")),
                        "motion": sorted(r["name"] for r in res if r["api"].endswith(":motion"))}

    # ---------------- per object
    rows = []
    for oid, s in objects.items():
        row: dict[str, Any] = {"id": oid, "item": s.item, "task": s.task, "policy": s.policy or None,
                               "controller": s.controller or None, "controller_kind": s.controller_kind,
                               "camera_view": s.camera_view or None,
                               "slot": layout.slots[oid].slot if oid in layout.slots else None,
                               # deployed on the station for this object but NOT the registered binding
                               "unbound_controllers": sorted(n for n in rep["resources"]["controllers"]
                                                             if _object_of(n) == oid and n != s.controller)}
        if not s.deployed:
            row["verdict"] = "unavailable"
            row["detail"] = s.unavailable_reason or "no policy/controller binding in config/skills.yaml"
            rows.append(row)
            continue
        missing = [n for n in (s.policy, s.controller) if n not in names]
        row["policy_status"] = row["controller_status"] = None
        if s.policy in names:
            try:
                ps = await ro.status(s.policy)
                row["policy_status"] = {"state": ps.get("state"), "error": ps.get("error") or ""}
            except Exception as e:
                row["policy_status"] = {"state": "unreachable", "error": repr(e)[:160]}
        if s.controller in names:
            try:
                cs = await ro.status(s.controller)
                row["controller_status"] = {"running": _is_running(cs), "state": cs.get("state"),
                                            "result": cs.get("result"),
                                            "error": cs.get("last_error") or cs.get("error") or ""}
            except Exception as e:
                row["controller_status"] = {"running": None, "error": repr(e)[:160]}
        if missing:
            row["verdict"], row["detail"] = "not deployed", f"missing on station: {', '.join(missing)}"
        elif (row["policy_status"] or {}).get("state") != "ready":
            row["verdict"], row["detail"] = "not loaded", f"policy state {(row['policy_status'] or {}).get('state')!r}"
        elif (row["controller_status"] or {}).get("running"):
            row["verdict"], row["detail"] = "busy", "controller is running"
        else:
            row["verdict"], row["detail"] = "loaded", "policy ready, controller idle (physical pick not validated)"
        rows.append(row)
    rep["objects"] = rows

    # ---------------- cameras
    cams: dict[str, Any] = {}
    for cam in (settings.wrist_cam, settings.scene_cam):
        cams[cam] = {"present": cam in names}
    try:
        ms = await ro.camera_status(settings.masked_cam)
        cams[settings.masked_cam] = {"present": True, **{k: ms.get(k) for k in
                                                          ("state", "target", "view", "frames", "fps", "found")}}
    except Exception as e:
        cams[settings.masked_cam] = {"present": settings.masked_cam in names, "error": repr(e)[:160]}
    rep["cameras"] = cams

    # ---------------- poses
    joints = None
    try:
        joints = [round(j, 3) for j in await ro.joints()]
    except Exception as e:
        rep["errors"].append(f"joint read failed: {e!r}"[:200])
    rep["poses"] = {"home": home, "inspect": inspect,
                    "inspect_status": ("missing - record with `python -m orchestrator save-pose inspect`"
                                       if inspect is None else "recorded (visibility not validated)"),
                    "current_joints": joints,
                    "current_from_home_deg": round(max_joint_offset(joints, home), 3) if joints and home else None}

    # ---------------- placement / mission configuration
    rep["placement"] = {"source": layout.source, "errors": layout.validate(),
                        "slots": {s.object_id: {"slot": s.slot, "raw": [s.fx, s.fy],
                                                "xy_mm": [round(v, 1) for v in layout.slot_xy(s.object_id)],
                                                "approach_mm": layout.approach_height_of(s.object_id)}
                                  for s in layout.ordered_slots()}}
    rep["mission_config"] = {"source": cfg.source, "errors": cfg.problems(), "time_budget_s": cfg.time_budget_s,
                             "flap_assumption": cfg.flap_assumption, "plan_check": cfg.plan_check}

    # ---------------- the order (optional)
    if order is not None:
        req = parse_order(order, objects)
        blocking = list(req.rejected) + ([] if req.requested else ["no catalog object recognised"])
        blocking += config_problems(req.requested, skills, layout, cfg, home, inspect)
        by_id = {r["id"]: r for r in rows}
        for oid in req.requested:
            v = by_id.get(oid, {}).get("verdict")
            if v not in ("loaded",):
                blocking.append(f"{oid}: {v} ({by_id.get(oid, {}).get('detail')})")
        rep["order"] = {"text": order, "requested": req.requested, "blocking": list(dict.fromkeys(blocking)),
                        "can_start": not blocking}

    sw = not (layout.validate() or cfg.problems() or home is None or inspect is None)
    rep["levels"] = {
        "software": "ok" if sw else "incomplete configuration",
        "deployment": {r["id"]: r["verdict"] for r in rows},
        "model_load": {r["id"]: (r.get("policy_status") or {}).get("state", "n/a") for r in rows},
        "physical": "not validated by this report - run a live order with the operator at the E-stop",
    }
    return rep


def format_report(rep: dict[str, Any]) -> str:
    L = []
    r = rep["resources"]
    L.append(f"Resources: {r['count']}  policies={r['policies']}  controllers={r['controllers']}")
    L.append(f"           cameras={r['cameras']}  motion={r['motion']}")
    L.append("")
    L.append(f"{'object':<12} {'slot':<4} {'policy':<13} {'controller':<17} {'kind':<5} {'view':<10} verdict")
    for o in rep["objects"]:
        L.append(f"{o['id']:<12} {str(o['slot']):<4} {str(o['policy']):<13} {str(o['controller']):<17} "
                 f"{o['controller_kind']:<5} {str(o['camera_view']):<10} {o['verdict']}: {o['detail']}")
    unbound = [(o["id"], o["unbound_controllers"]) for o in rep["objects"] if o.get("unbound_controllers")]
    if unbound:
        L.append("also deployed, NOT bound (choose explicitly in config/skills.yaml; never used automatically):")
        for oid, names in unbound:
            L.append(f"   {oid:<12} {', '.join(names)}")
    L.append("")
    for cam, c in rep["cameras"].items():
        L.append(f"camera {cam}: {c}")
    p = rep["poses"]
    L.append(f"home:    {p['home']}")
    L.append(f"inspect: {p['inspect']}  ({p['inspect_status']})")
    L.append(f"current joints: {p['current_joints']}  (max {p['current_from_home_deg']} deg from home)")
    pl = rep["placement"]
    L.append(f"placement layout {pl['source']}: {'OK' if not pl['errors'] else pl['errors']}")
    for oid, s in pl["slots"].items():
        L.append(f"   slot {s['slot']}: {oid:<12} raw {s['raw']} -> xy {s['xy_mm']} mm, approach {s['approach_mm']:g} mm")
    mc = rep["mission_config"]
    L.append(f"mission config {mc['source']}: {'OK' if not mc['errors'] else mc['errors']}; budget "
             f"{mc['time_budget_s']:.0f}s; flaps assumed {mc['flap_assumption']}; plan check {mc['plan_check']}")
    L.append("")
    lv = rep["levels"]
    L.append(f"software:   {lv['software']}")
    L.append(f"deployment: {lv['deployment']}")
    L.append(f"model load: {lv['model_load']}")
    L.append(f"physical:   {lv['physical']}")
    if "order" in rep:
        o = rep["order"]
        L.append("")
        L.append(f"order {o['text']!r} -> {o['requested']}: {'CAN START' if o['can_start'] else 'BLOCKED'}")
        for b in o["blocking"]:
            L.append(f"   - {b}")
    for e in rep["errors"]:
        L.append(f"ERROR: {e}")
    return "\n".join(L)
