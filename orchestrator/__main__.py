"""CLI.  python -m orchestrator <command> [--dry-run]

  pack "<order>"        THE MISSION (StageAgent, same code as the dashboard): home -> for each requested
                        object: wrist frame -> its pick policy -> home -> inspection pose -> binary grasp
                        check (overview-cam) -> box detection -> place in its slot -> home
  pick "<order>"        compatibility alias for `pack` (the old pick-only pipeline was replaced)

  readiness ["<order>"] READ-ONLY report: resources, per-object policy/controller binding + status, cameras,
                        home/inspection poses, slots; with an order: can it start, and what blocks it
  check                 same as `readiness` (read-only)
  status <service>      raw DoCommand status of any generic service (controller-ball, policy-cap, ...)
  snap [camera]         save a camera image to runs/
  save-pose <name>      record the arm's CURRENT joints as a named pose (no motion), e.g. `save-pose inspect`
  save-home             same as `save-pose home`
  goto <pose>           move the arm to a pose from config/poses.yaml (home, inspect)
  skills                list skills and their deployment bindings
  box [--image FILE]    detect box + flaps on overview-cam (or a saved image); no motion

  scene "<order>"       homes the arm, then only the look-and-decide step (no policy runs)
  skill <id>            legacy: run one skill with verify + retry
  plan "<order>"        legacy: Claude plans a skill sequence from the order; code executes it
  agent "<order>"       legacy: Claude drives the whole run with tools (adaptive)

--dry-run uses the fake station + fake brain: no robot connection, no hardware calls, no API calls.
Ctrl-C during a motion command stops the controller(s) and the arm. The red E-stop is still the real stop.
Read-only commands never send stop commands.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .config import DRY_RUN_INSPECT, Settings, load_home, load_pose, load_skills, save_pose
from .executor import Executor
from .runlog import RunLog
from .station import FakeStation, VLAStation

READ_ONLY = {"check", "readiness", "status", "snap", "skills", "save-home", "save-pose", "box", "box-calib"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m orchestrator", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="fake station + fake brain, no hardware, no API")
    p.add_argument("--fake-brain", action="store_true", help="real station, but no Claude calls")
    p.add_argument("--no-verify", action="store_true", help="legacy skill/plan modes: skip the vision check")
    p.add_argument("--verify-every", type=float, default=None,
                   help="legacy skill mode: also check mid-skill every N seconds and stop early when done")
    p.add_argument("--json", action="store_true", help="readiness/pack: print the result as JSON")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("readiness"); s.add_argument("order", nargs="?")
    sub.add_parser("skills")
    sub.add_parser("save-home")
    s = sub.add_parser("save-pose"); s.add_argument("name")
    s = sub.add_parser("status"); s.add_argument("service")
    s = sub.add_parser("snap"); s.add_argument("camera", nargs="?", default="overview-cam")
    s = sub.add_parser("pack"); s.add_argument("order")
    s = sub.add_parser("pick"); s.add_argument("order")
    sub.add_parser("close-lid", help="only push the four box flaps shut (config/placement.json lid; taught "
                                     "flaps from config/taught/), starting and ending at home")
    s = sub.add_parser("skill"); s.add_argument("skill_id"); s.add_argument("--retries", type=int)
    s = sub.add_parser("plan"); s.add_argument("order"); s.add_argument("--yes", action="store_true",
                                                                       help="don't ask before executing")
    s = sub.add_parser("agent"); s.add_argument("order"); s.add_argument("--max-turns", type=int, default=40)
    s = sub.add_parser("scene"); s.add_argument("order")
    s = sub.add_parser("box"); s.add_argument("--image", help="run on a saved image instead of the live camera")
    s = sub.add_parser("goto"); s.add_argument("pose")
    sub.add_parser("box-calib", help="save the current overview frame as the empty-box reference")
    return p


def box_offline(image: str) -> int:
    """`box --image`: no robot connection needed."""
    from pathlib import Path

    import cv2

    from .boxdetect import detect_bytes, draw
    det, bgr = detect_bytes(Path(image).read_bytes())
    log = RunLog("box")
    log("box", summary=det.summary(), base=det.base.polygon if det.base else None,
        flaps={n: r.polygon for n, r in det.flaps.items() if r.found})
    ok, png = cv2.imencode(".png", draw(bgr, det))
    if ok:
        print("annotated:", log.save_image(png.tobytes(), "image/png", "box-detected"))
    log.close()
    return 0 if det.found else 1


def make_station(args, settings: Settings):
    return FakeStation() if args.dry_run else VLAStation(settings)


def make_brain(args, settings: Settings):
    if args.dry_run or args.fake_brain:
        from .brain import FakeBrain
        return FakeBrain()
    from .brain import ClaudeBrain
    return ClaudeBrain(settings)


async def run_pack(order: str, station, brain, settings: Settings, log, dry_run: bool):
    """The one pack entry point for the CLI (the dashboard builds the same StageAgent)."""
    from .stage_agent import StageAgent
    inspect = load_pose("inspect")
    note = ""
    if dry_run and inspect is None:
        inspect, note = list(DRY_RUN_INSPECT), "dry-run placeholder inspection pose (config/poses.yaml inspect is not set)"
    agent = StageAgent(station, brain, settings, load_skills(), log, inspect=inspect, inspect_note=note)
    return await agent.run(order)


async def run_close_lid(station, settings: Settings, log):
    """Lid step on its own: home (if not already), close the flaps, home."""
    from .config import load_mission_config
    from .lid_agent import LidAgent
    from .motion_gate import MotionGate
    from .place_layout import load_layout
    gate, home, cfg = MotionGate(station), load_home(), load_mission_config()
    j = await gate.joints()
    if max(abs(a - b) for a, b in zip(j, home)) > cfg.start_tolerance_deg:
        log("goto", pose="home", reason="before closing the lid")
        await gate.move_joints(home)
    home_pose = await gate.gripper_pose()
    return await LidAgent(gate, load_layout(), cfg, log, home, home_pose).close()


async def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    skills = load_skills()

    if args.cmd == "skills":
        for s in skills.values():
            bind = (f"policy={s.policy} controller={s.controller} ({s.controller_kind}) view={s.camera_view or '-'}"
                    if s.deployed else f"NOT DEPLOYED ({s.unavailable_reason or 'no binding'})")
            print(f"[{s.kind}] {s.describe()}  {bind}  owner={s.owner}")
        return 0
    if args.cmd == "box" and args.image:
        return box_offline(args.image)
    if args.cmd in READ_ONLY:
        return await main_read_only(args, settings)
    return await main_motion(args, settings, skills)


async def main_read_only(args, settings: Settings) -> int:
    """Commands that never move the robot. Errors are reported; no stop command is ever sent."""
    from .station import ReadOnlyStation
    station = make_station(args, settings)
    try:
        await station.connect()
        ro = ReadOnlyStation(station)
        if args.cmd in ("check", "readiness"):
            from .readiness import format_report, readiness_report
            rep = await readiness_report(ro, settings, getattr(args, "order", None))
            print(json.dumps(rep, indent=2, default=str) if args.json else format_report(rep))
            return 0 if not rep["errors"] and (rep.get("order", {}).get("can_start", True)) else 1
        if args.cmd == "status":
            print(json.dumps(await ro.status(args.service), indent=2, default=str))
        elif args.cmd == "snap":
            data, mime = await ro.snapshot(args.camera)
            log = RunLog("snap")
            print(f"saved {log.save_image(data, mime, args.camera)}")
            log.close()
        elif args.cmd in ("save-home", "save-pose"):
            name = "home" if args.cmd == "save-home" else args.name
            joints = await ro.joints()   # read only: the arm is not moved
            save_pose(name, joints)
            print(f"{name} = {[round(j, 3) for j in joints]}  (written to config/poses.yaml; arm not moved)")
        elif args.cmd == "box":
            from .place_agent import observe_box
            log = RunLog("box")
            obs = await observe_box(ro, settings.scene_cam, log)
            print(obs.summary, "\nannotated:", obs.annotated)
            log.close()
            return 0 if obs.found else 1
        elif args.cmd == "box-calib":
            import cv2
            import numpy as np

            from .boxdetect import load_calibration
            from .config import CONFIG_DIR
            data, _ = await ro.snapshot(settings.scene_cam)
            (CONFIG_DIR / "box_reference.jpg").write_bytes(data)
            cal = load_calibration()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if cal is not None:
                cv2.polylines(img, [cal.scaled_base(img.shape[1], img.shape[0]).astype(np.int32)], True, (0, 200, 0), 2)
            ok, png = cv2.imencode(".png", img)
            log = RunLog("box-calib")
            path = log.save_image(png.tobytes(), "image/png", "box-calib-check")
            log.close()
            print("saved config/box_reference.jpg (EMPTY box!).\n"
                  f"Check the green base outline in {path}; if the camera or box moved, edit `base` "
                  "corners in config/box.yaml (clockwise from back-left) to the rim of the opening.")
        return 0
    except Exception as e:
        print(f"{args.cmd} failed (read-only, nothing was stopped or moved): {type(e).__name__}: {e}")
        return 1
    finally:
        try:
            await station.close()
        except Exception:
            pass


async def main_motion(args, settings: Settings, skills) -> int:
    station = make_station(args, settings)
    brain = make_brain(args, settings)
    await station.connect()
    log = RunLog(args.cmd, quiet=args.json)
    ex = Executor(station, brain, settings, log, load_home(),
                  verify=not args.no_verify, verify_every_s=args.verify_every)
    try:
        if args.cmd in ("pack", "pick"):
            if args.cmd == "pick":
                print("note: `pick` is now an alias for `pack` (full mission with placement)")
            res = await run_pack(args.order, station, brain, settings, log, args.dry_run)
            print(json.dumps(res.to_dict(), indent=2, default=str) if args.json else f"\nRESULT: {res.summary()}")
            print(f"\nlog: {log.dir}")
            return 0 if res.done else 1
        if args.cmd == "close-lid":
            res = await run_close_lid(station, settings, log)
            outcome = ("closed (execution confirmed)" if res.ok
                       else f"STOPPED at {res.failed_flap} {res.failed_leg!r}: {res.error}")
            print()
            print(f"LID: {outcome}")
            print(f"log: {log.dir}")
            return 0 if res.ok else 1
        if args.cmd == "skill":
            r = await ex.run(skills[args.skill_id], retries=args.retries)
            log("result", **r.to_dict())
        elif args.cmd == "plan":
            data, mime, _ = await ex.look(label="start")
            plan = await brain.plan(args.order, skills, data, mime)
            log("plan", skills=plan.skill_ids, skipped=plan.skipped_items, reasoning=plan.reasoning)
            if not args.yes and not args.dry_run and input("Execute? [y/N] ").strip().lower() != "y":
                return 0
            for sid in plan.skill_ids:
                r = await ex.run(skills[sid])
                log("result", **{k: v for k, v in r.to_dict().items() if k != "last_status"})
            if ex.home:
                await ex.go_home()
        elif args.cmd == "scene":
            from .config import pick_objects
            await ex.go_pose("home", load_home())
            data, mime, path = await ex.look(settings.wrist_cam, label="home")
            sc = await brain.analyze_scene(args.order, data, mime, pick_objects(skills))
            log("scene", visible=sc.visible, targets=sc.targets, missing=sc.missing, notes=sc.notes, image=path)
        elif args.cmd == "goto":
            if not await ex.go_pose(args.pose, load_pose(args.pose)):
                return 1
        elif args.cmd == "agent":
            from .agent import run_agent
            if args.dry_run or args.fake_brain:
                print("agent mode needs the real Claude brain (drop --dry-run/--fake-brain)")
                return 2
            summary = await run_agent(args.order, skills, brain, ex, max_turns=args.max_turns)
            print(f"\nSUMMARY: {summary}")
        print(f"\nlog: {log.dir}")
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nInterrupted - stopping controller(s) and arm")
        await station.emergency_stop()
        return 130
    except Exception:
        await station.emergency_stop()
        raise
    finally:
        log.close()
        await station.close()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(sys.argv[1:])))
    except KeyboardInterrupt:
        sys.exit(130)
