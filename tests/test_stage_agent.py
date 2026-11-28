"""Offline tests for the full pack mission (StageAgent): no robot, no API, no GPU, no speech models.

FakeStation scripts controllers, the masked camera, the gripper and motion; FakeBrain scripts the scene
and the binary grasp verdicts. Every hardware-facing call is recorded in station.calls.
"""
import asyncio
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from orchestrator.brain import FakeBrain, GraspCheckError
from orchestrator.config import Settings, load_mission_config, load_skills
from orchestrator.mission import MissionStatus
from orchestrator.motion_gate import MissionBusy
from orchestrator.place_layout import load_layout
from orchestrator.runlog import RunLog
from orchestrator.stage_agent import StageAgent
from orchestrator.station import FakeController, FakeStation

ROOT = Path(__file__).resolve().parent.parent
HOME = [-5.12, -32.597, -69.202, 6.894, 95.364, -7.116]
INSP = [-5.0, -20.0, -45.0, 0.0, 30.0, -7.0]
MOTION = ("move_joints", "move_gripper", "gripper_set", "start", "camera_command")


def fast_cfg(**kw):
    cfg = load_mission_config()
    cfg.poll_s, cfg.startup_timeout_s, cfg.stop_timeout_s = 0.01, 0.4, 0.4
    cfg.arm_settle_timeout_s, cfg.fresh_frame_timeout_s, cfg.inspection_settle_s = 0.2, 0.4, 0.0
    cfg.min_attempt_s = 0.0
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def make(brain=None, station=None, skills=None, inspect=INSP, home=HOME, cfg=None):
    st = station or FakeStation(run_seconds=0.05)
    brain = brain or FakeBrain()
    agent = StageAgent(st, brain, Settings(), skills or load_skills(), RunLog("test", quiet=True),
                       mission_cfg=cfg or fast_cfg(), home=home, inspect=inspect)
    return st, brain, agent


def run(agent, order):
    return asyncio.run(agent.run(order))


def kinds(st, *names):
    return [c for c in st.calls if c[0] in names]


def starts(st):
    return [c[1] for c in st.calls if c[0] == "start"]


def placed_slots(st, layout=None):
    """(x, y) of every release (descend) move."""
    return [(round(c[2]["x"], 2), round(c[2]["y"], 2)) for c in st.calls if c[0] == "move_gripper" and c[1] == "descend"]


# ---------------------------------------------------------------- the whole cycle

def test_two_objects_complete_the_full_cycle_and_are_not_picked_again():
    st, brain, agent = make()
    res = run(agent, "place the ball and the cap")
    assert res.status == MissionStatus.DONE and res.done
    assert res.completed == ["soft_ball", "cap"] and res.remaining == [] and res.home_verified
    assert starts(st) == ["controller-ball", "controller-cap"]           # each picked exactly once
    assert brain.grasp_calls == ["soft_ball", "cap"]
    # per object: pick -> home -> inspect -> overview frame -> approach -> descend -> release -> retreat -> home
    seq = [c[0] if c[0] != "move_gripper" else c[1] for c in st.calls
           if c[0] in ("start", "move_joints", "move_gripper", "gripper_set")]
    one = ["start", "move_joints", "move_joints", "approach", "descend", "gripper_set", "retreat", "home", "move_joints"]
    assert seq == ["move_joints"] + one + one
    assert tuple(INSP) in [c[1] for c in kinds(st, "move_joints")]
    assert st._joints == HOME


def test_scene_reporting_completed_objects_does_not_requeue_them():
    # FakeBrain reports every catalog object visible every time (completed ones included)
    st, _, agent = make()
    res = run(agent, "pack the pouch, the charger box and the ball")
    assert res.done and res.completed == ["pouch", "charger_box", "soft_ball"]
    assert starts(st) == ["controller-pouch", "controller-box", "controller-ball"]


# ---------------------------------------------------------------- binary grasp check

def test_picked_false_retries_the_same_object_and_never_places():
    st, brain, agent = make(brain=FakeBrain(grasp_answers=[False, True]))
    res = run(agent, "pick up the cap")
    assert res.done
    assert starts(st) == ["controller-cap", "controller-cap"]
    # exactly one release, after the second (positive) check
    assert len(kinds(st, "gripper_set")) == 1
    i_false = next(i for i, c in enumerate(st.calls) if c[0] == "start")
    i_second = [i for i, c in enumerate(st.calls) if c[0] == "start"][1]
    assert not [c for c in st.calls[i_false:i_second] if c[0] in ("move_gripper", "gripper_set")]


def test_grasp_retry_limit_terminates_clearly_without_placement():
    st, _, agent = make(brain=FakeBrain(grasp_answers=[False] * 10))
    res = run(agent, "pick up the cap")       # cap: stock controller, 3 policy attempts in total
    assert res.status == MissionStatus.FAILED and not res.done
    assert "not picked after 3 attempt(s)" in res.reason and res.remaining == ["cap"]
    assert starts(st) == ["controller-cap"] * 3
    assert not kinds(st, "move_gripper", "gripper_set")
    assert st._joints == HOME                  # back home after the last negative check


def test_true_check_uses_a_fresh_overview_frame_at_the_inspection_pose():
    seen = []

    class Spy(FakeBrain):
        async def grasp_check(self, image, mime, obj):
            seen.append((image, mime, obj.id))
            return True

    st, _, agent = make(brain=Spy())
    assert run(agent, "pick up the ball").done
    i_insp = st.calls.index(("move_joints", tuple(INSP)))
    snaps_after = [c for c in st.calls[i_insp:] if c[0] == "snapshot"]
    assert snaps_after and snaps_after[0] == ("snapshot", "overview-cam")
    assert seen and seen[0][0] == (ROOT / "tests/data/overview_v3.jpg").read_bytes() and seen[0][2] == "soft_ball"


def test_grasp_check_error_is_not_a_negative_verdict():
    st, _, agent = make(brain=FakeBrain(grasp_answers=[GraspCheckError("invalid JSON")]))
    res = run(agent, "pick up the ball")
    assert res.status == MissionStatus.FAILED and "grasp check could not run" in res.reason
    assert starts(st) == ["controller-ball"]   # no retry as if it were picked:false
    assert not kinds(st, "move_gripper", "gripper_set")


# ---------------------------------------------------------------- controller + camera selection

def test_controller_and_camera_view_follow_the_registration():
    st, _, agent = make()
    assert run(agent, "the cap and the ball").done
    cmds = [c[2] for c in kinds(st, "camera_command")]
    assert cmds == [{"target": "cap", "view": "grey"}, {"target": "soft_ball", "view": "silhouette"}]
    assert [c[1:] for c in kinds(st, "start")] == [("controller-cap", "pick up cap"), ("controller-ball", "pick up ball")]
    # the camera was switched, then confirmed with a NEW frame, before each start
    for ctl, target in (("controller-cap", "cap"), ("controller-ball", "soft_ball")):
        i_start = st.calls.index(("start", ctl, load_skills()[target].task))
        i_switch = max(i for i, c in enumerate(st.calls[:i_start]) if c[0] == "camera_command")
        assert len([c for c in st.calls[i_switch:i_start] if c[0] == "camera_status"]) >= 2


class StaleCamera(FakeStation):
    async def camera_status(self, camera):
        self.calls.append(("camera_status", camera))
        return dict(self.cam)                      # frames never advance


def test_no_fresh_policy_frame_means_no_pick():
    st, _, agent = make(station=StaleCamera(run_seconds=0.05))
    res = run(agent, "pick up the ball")
    assert res.status == MissionStatus.FAILED and "no fresh" in res.reason
    assert not starts(st)


# ---------------------------------------------------------------- controller lifecycle

def test_start_rejection_is_a_failure_and_is_not_stopped():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-ball"] = [FakeController(start_response={"ok": False, "error": "already running"})]
    _, _, agent = make(station=st)
    res = run(agent, "pick up the ball")
    assert res.status == MissionStatus.FAILED and "already running" in res.reason
    assert not kinds(st, "stop") and not kinds(st, "move_gripper", "gripper_set")
    assert len(kinds(st, "move_joints")) == 1      # only the initial home


def test_delayed_startup_is_waited_for():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-ball"] = [FakeController(startup_s=0.2)]
    _, _, agent = make(station=st)
    assert run(agent, "pick up the ball").done


def test_never_starting_controller_times_out_and_is_stopped():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-ball"] = [FakeController(startup_s=60)]
    _, _, agent = make(station=st)
    res = run(agent, "pick up the ball")
    assert res.status == MissionStatus.FAILED and "startup_timeout" in res.reason
    assert ("stop", "controller-ball") in st.calls and not kinds(st, "move_gripper", "gripper_set")


def test_stale_terminal_status_of_a_previous_run_is_not_success():
    st = FakeStation(run_seconds=0.05)
    st._ctl_state["controller-ball"] = {"state": "done", "running": False, "phase": "done", "result": "picked",
                                        "attempt": 1, "last_error": None}
    st.script["controller-ball"] = [FakeController(startup_s=0.15, result="missed:empty", attempts_used=3),
                                    FakeController(result="missed:empty", attempts_used=3)]
    _, brain, agent = make(station=st)
    res = run(agent, "pick up the ball")
    assert res.status == MissionStatus.FAILED and brain.grasp_calls == []   # never treated as picked


def test_terminal_controller_error_is_a_failure():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-ball"] = [FakeController(error="SafetyError: first action is 20.0 deg from the arm")]
    _, brain, agent = make(station=st)
    res = run(agent, "pick up the ball")
    assert res.status == MissionStatus.FAILED and "SafetyError" in res.reason
    assert brain.grasp_calls == [] and not kinds(st, "move_gripper", "gripper_set")


def test_external_stop_is_not_success():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-box"] = [FakeController(result="stopped")]
    _, brain, agent = make(station=st)
    res = run(agent, "the charger box")
    assert res.status == MissionStatus.FAILED and brain.grasp_calls == []


def test_controller_that_does_not_stop_blocks_all_further_motion():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-cap"] = [FakeController(never_ends=True, ignore_stop=True)]
    skills = load_skills()
    skills["cap"] = replace(skills["cap"], max_seconds=0.2)
    _, _, agent = make(station=st, skills=skills)
    res = run(agent, "the cap")
    assert res.status == MissionStatus.FAILED and "did not stop cleanly" in res.reason
    i = st.calls.index(("start", "controller-cap", "pick up cap"))
    assert not [c for c in st.calls[i + 1:] if c[0] in ("move_joints", "move_gripper", "gripper_set")]


def test_stock_controller_runs_until_its_budget_then_is_inspected():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-cap"] = [FakeController(never_ends=True)]
    skills = load_skills()
    skills["cap"] = replace(skills["cap"], max_seconds=0.2)
    _, brain, agent = make(station=st, skills=skills)
    assert run(agent, "the cap").done and brain.grasp_calls == ["cap"]


def test_vr4_inner_retries_and_outer_attempts_share_one_budget():
    st = FakeStation(run_seconds=0.05)
    # each start uses all 3 inner attempts and misses: 6 policy attempts in total = 2 starts, not more
    st.script["controller-pouch"] = [FakeController(result="missed:empty", attempts_used=3) for _ in range(5)]
    _, brain, agent = make(station=st)
    res = run(agent, "the pouch")
    assert res.status == MissionStatus.FAILED and "6 policy run(s)" in res.reason
    assert starts(st) == ["controller-pouch", "controller-pouch"] and brain.grasp_calls == []
    assert res.items[0]["policy_attempts"] == 6


def test_vr4_pick_after_one_inner_attempt_leaves_room_for_an_outer_retry():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-ball"] = [FakeController(result="picked", attempts_used=1),
                                    FakeController(result="picked", attempts_used=2)]
    _, _, agent = make(station=st, brain=FakeBrain(grasp_answers=[False, True]))
    res = run(agent, "the ball")
    assert res.done and res.items[0]["policy_attempts"] == 3 and starts(st) == ["controller-ball"] * 2


# ---------------------------------------------------------------- slots

def test_slots_are_bound_to_object_id_not_order_position():
    layout = load_layout()
    ball, cap = layout.slot_xy("soft_ball"), layout.slot_xy("cap")
    # raw (0.50, 0.50) and (0.50, 0.65); mirror_spots_y -> 0.50 / 0.35; y_sign -1 -> negative y. Once each.
    assert ball == pytest.approx((75 + 0.5 * 304.8, -(127 + 0.50 * 254)))
    assert cap == pytest.approx((75 + 0.5 * 304.8, -(127 + 0.35 * 254)))
    st, _, agent = make()
    assert run(agent, "just the ball").done
    assert placed_slots(st) == [tuple(round(v, 2) for v in ball)]
    st, _, agent = make()
    assert run(agent, "the cap, then the ball").done
    assert placed_slots(st) == [tuple(round(v, 2) for v in cap), tuple(round(v, 2) for v in ball)]


def test_mirroring_and_y_sign_each_apply_once_and_approach_override_is_by_id():
    L = load_layout()
    tg = L.slot_target("tshirt")
    assert tg["slot"] == 1 and tg["fraction_effective"] == [0.5, 0.75]        # 0.25 mirrored once
    assert tg["above"]["y"] == pytest.approx(-(127 + 0.75 * 254))            # y_sign once
    assert tg["approach_height"] == 540 and tg["above"]["z"] == pytest.approx(-23 + 540 + 62)
    assert L.slot_target("cap")["approach_height"] == 400
    assert tg["release"]["z"] == pytest.approx(-23 + 127 + 0 + 62)            # rim level + tool offset
    assert L.approach_heights("tshirt")[:3] == [540, 530, 520] and L.approach_heights("tshirt")[-1] == 400
    assert not L.validate()


def test_simulator_uses_the_same_shared_layout():
    spec = importlib.util.spec_from_file_location("plan_tests_shared", ROOT / "sim" / "plan_tests.py")
    sim = importlib.util.module_from_spec(spec)
    sys.modules["plan_tests_shared"] = sim
    spec.loader.exec_module(sim)
    L = load_layout()
    for i, (t, s) in enumerate(zip(sim.place_targets(), L.ordered_slots()), 1):
        tg = L.slot_target(s.object_id)
        assert s.slot == i and t["above"] == pytest.approx(tg["above"]) and t["release"] == pytest.approx(tg["release"])
    assert sim.APPROACH_HEIGHT_FOR == {1: 540.0} and sim.MIRROR_SPOTS_Y is True and sim.Y_SIGN == -1.0
    assert sim.GRIPPER_TIP == 62.0 and sim.box_obstacles("135") == L.box_obstacles("135")


def test_place_layout_module_is_dependency_free():
    import ast
    tree = ast.parse((ROOT / "orchestrator" / "place_layout.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= {"__future__", "json", "math", "os", "dataclasses", "pathlib", "typing"}
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree))


# ---------------------------------------------------------------- placement execution

def test_release_happens_after_descent_and_before_retreat():
    st, _, agent = make()
    assert run(agent, "the ball").done
    seq = [(c[1] if c[0] == "move_gripper" else c[0]) for c in st.calls if c[0] in ("move_gripper", "gripper_set")]
    assert seq == ["approach", "descend", "gripper_set", "retreat", "home"]
    assert kinds(st, "gripper_set") == [("gripper_set", 840.0)]
    descend = next(c for c in st.calls if c[0] == "move_gripper" and c[1] == "descend")
    assert descend[3] is True                          # straight-line constraint


def test_failed_descent_never_releases():
    st = FakeStation(run_seconds=0.05)
    st.fail_moves = {"descend"}
    _, _, agent = make(station=st)
    res = run(agent, "the ball")
    assert res.status == MissionStatus.FAILED and "descend" in res.reason and "not released" in res.reason
    assert not kinds(st, "gripper_set") and res.completed == []
    assert not [c for c in st.calls if c[0] == "move_gripper" and c[1] in ("retreat", "home")]


def test_infeasible_straight_descent_fails_before_moving_down():
    st = FakeStation(run_seconds=0.05)
    st.fail_plans = {"descend"}
    _, _, agent = make(station=st)
    res = run(agent, "the ball")
    assert res.status == MissionStatus.FAILED
    assert [c[1] for c in kinds(st, "move_gripper")] == ["approach"] and not kinds(st, "gripper_set")


def test_unconfirmed_release_stops_before_retreat():
    st = FakeStation(run_seconds=0.05)
    st.gripper_pos, st.gripper_stuck = 2.0, True
    cfg = fast_cfg(gripper_release_timeout_s=0.2)
    _, _, agent = make(station=st, cfg=cfg)
    res = run(agent, "the ball")
    assert res.status == MissionStatus.FAILED and "release" in res.reason
    assert not [c for c in st.calls if c[0] == "move_gripper" and c[1] == "retreat"]


def test_home_failure_after_placement_is_not_completion():
    st = FakeStation(run_seconds=0.05)
    st.fail_moves = {"home"}
    _, _, agent = make(station=st)
    res = run(agent, "the ball and the cap")
    assert res.status == MissionStatus.FAILED and res.completed == [] and "home" in res.reason
    assert starts(st) == ["controller-ball"]           # the next object is not started


def test_no_box_observation_means_no_release():
    # (with config/box.yaml the calibrated fixed-box detector always reports the box; a frame the detector
    #  cannot use is the failure case that remains)
    st = FakeStation(run_seconds=0.05)
    st.images["overview-cam"] = (b"not an image", "image/jpeg")
    _, _, agent = make(station=st)
    res = run(agent, "the ball")
    assert res.status == MissionStatus.FAILED and "box not found" in res.reason
    assert not kinds(st, "move_gripper", "gripper_set")


# ---------------------------------------------------------------- blocked orders

def _no_motion(st):
    return not kinds(st, *MOTION)


def test_requested_object_without_a_deployed_policy_is_refused_not_skipped():
    st, _, agent = make()
    res = run(agent, "pack the t-shirt and the ball")
    assert res.status == MissionStatus.FAILED and "tshirt" in res.reason and _no_motion(st)
    assert res.remaining == ["tshirt", "soft_ball"]


def test_missing_policy_for_an_unrequested_object_does_not_block():
    st, _, agent = make()      # tshirt has no binding, ball does
    assert run(agent, "the ball").done


def test_policy_not_loaded_or_missing_on_station_blocks_before_motion():
    st = FakeStation(run_seconds=0.05)
    st.policy_state["policy-cap"] = {"state": "loading", "error": ""}
    _, _, agent = make(station=st)
    res = run(agent, "the cap")
    assert res.status == MissionStatus.FAILED and "policy-cap" in res.reason and _no_motion(st)
    st = FakeStation(run_seconds=0.05, resources=[r for r in __import__("orchestrator.station", fromlist=["x"]).FAKE_RESOURCES
                                                  if r[0] != "controller-box"])
    _, _, agent = make(station=st)
    res = run(agent, "the charger box")
    assert res.status == MissionStatus.FAILED and "controller-box" in res.reason and _no_motion(st)


def test_missing_or_invalid_inspection_pose_blocks_before_motion():
    st, _, agent = make(inspect=None)
    res = run(agent, "the ball")
    assert res.status == MissionStatus.FAILED and "inspection pose not recorded" in res.reason and _no_motion(st)
    st, _, agent = make(inspect=list(HOME))
    res = run(agent, "the ball")
    assert res.status == MissionStatus.FAILED and "equals home" in res.reason and _no_motion(st)


def test_unseen_requested_item_leaves_the_mission_incomplete():
    st, _, agent = make(brain=FakeBrain(visible=["soft_ball", "pouch"]))
    res = run(agent, "the ball and the cap")
    assert res.status == MissionStatus.INCOMPLETE and not res.done
    assert res.completed == ["soft_ball"] and res.remaining == ["cap"] and "not visible" in res.reason


def test_unsupported_quantity_and_unknown_orders_are_rejected():
    st, _, agent = make()
    res = run(agent, "pack two balls")
    assert res.status == MissionStatus.FAILED and "at most one" in res.reason and _no_motion(st)
    st, _, agent = make()
    res = run(agent, "a red mug please")
    assert res.status == MissionStatus.FAILED and "no catalog object" in res.reason and _no_motion(st)


def test_time_budget_stops_cleanly_between_items():
    st, _, agent = make(cfg=fast_cfg(time_budget_s=0.05, min_attempt_s=1.0))
    res = run(agent, "the ball")
    assert res.status == MissionStatus.INCOMPLETE and "time budget" in res.reason and not starts(st)


def test_only_one_mission_per_station():
    async def go():
        st = FakeStation(run_seconds=0.3)
        _, _, a1 = make(station=st)
        _, _, a2 = make(station=st)
        t1 = asyncio.create_task(a1.run("the ball"))
        await asyncio.sleep(0.05)
        with pytest.raises(MissionBusy):
            await a2.run("the cap")
        return await t1
    assert asyncio.run(go()).done


# ---------------------------------------------------------------- cancellation

async def _cancel_when(agent, order, cond, timeout=5.0):
    task = asyncio.create_task(agent.run(order))
    for _ in range(int(timeout / 0.01)):
        if cond():
            break
        await asyncio.sleep(0.01)
    n = len(agent.station.calls)
    agent.request_abort("test abort")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return n


def _moves_after(st, n):
    return [c for c in st.calls[n:] if c[0] in ("move_joints", "move_gripper", "gripper_set", "start")]


def test_cancel_during_pick_stops_controller_and_nothing_moves_after():
    st = FakeStation(run_seconds=0.05)
    st.script["controller-cap"] = [FakeController(never_ends=True)]
    _, _, agent = make(station=st)
    n = asyncio.run(_cancel_when(agent, "the cap", lambda: bool(starts(st))))
    assert ("stop", "controller-cap") in st.calls[n:] and not _moves_after(st, n)
    assert agent.state.status == MissionStatus.ABORTED


def test_cancel_during_inspection_prevents_placement():
    class SlowCheck(FakeBrain):
        async def grasp_check(self, image, mime, obj):
            await asyncio.sleep(5)
            return True

    st, brain, agent = make(brain=SlowCheck())
    n = asyncio.run(_cancel_when(agent, "the ball", lambda: bool(kinds(st, "snapshot")) and
                                 st.calls[-1] == ("snapshot", "overview-cam")))
    assert not _moves_after(st, n) and not kinds(st, "gripper_set")


class SlowDescent(FakeStation):
    async def move_gripper(self, pose, obstacles, linear=None, timeout=60.0, label=""):
        r = await super().move_gripper(pose, obstacles, linear, timeout, label)
        if label == "descend":
            await asyncio.sleep(5)
        return r


def test_cancel_during_placement_never_releases():
    st, _, agent = make(station=SlowDescent(run_seconds=0.05))
    n = asyncio.run(_cancel_when(agent, "the ball and the cap",
                                 lambda: any(c[0] == "move_gripper" and c[1] == "descend" for c in st.calls)))
    assert not kinds(st, "gripper_set") and not _moves_after(st, n)
    assert starts(st) == ["controller-ball"]


def test_abort_request_alone_blocks_every_later_command():
    async def go():
        st = FakeStation(run_seconds=0.05)
        st.script["controller-ball"] = [FakeController(run_s=0.3)]
        _, _, agent = make(station=st)
        task = asyncio.create_task(agent.run("the ball"))
        while not starts(st):
            await asyncio.sleep(0.01)
        n = len(st.calls)
        agent.request_abort("operator")                 # no cancel: the gate alone must hold
        return await task, st, n
    res, st, n = asyncio.run(go())
    assert res.status == MissionStatus.ABORTED and not _moves_after(st, n)
    assert ("stop", "controller-ball") in st.calls[n:]


# ---------------------------------------------------------------- new deployments need config only

def test_binding_a_new_policy_in_config_is_enough_to_pack_it():
    from orchestrator.station import FAKE_RESOURCES
    st = FakeStation(run_seconds=0.05, resources=FAKE_RESOURCES + [("policy-shirt", "rdk:service:generic"),
                                                                  ("controller-shirt", "rdk:service:generic")])
    skills = load_skills()
    skills["tshirt"] = replace(skills["tshirt"], policy="policy-shirt", controller="controller-shirt",
                               controller_kind="vr4", inner_attempts=3, camera_view="silhouette",
                               max_policy_attempts=6, unavailable_reason="")
    _, _, agent = make(station=st, skills=skills)
    res = run(agent, "pack the t-shirt")
    assert res.done and starts(st) == ["controller-shirt"]
    approach = next(c for c in st.calls if c[0] == "move_gripper" and c[1] == "approach")
    assert approach[2]["z"] == pytest.approx(-23 + 540 + 62)        # t-shirt's own approach height
    assert placed_slots(st) == [(227.4, -317.5)]                       # slot 1, mirrored once


def test_objects_are_picked_in_the_order_the_customer_named_them():
    class ReversedScene(FakeBrain):        # the scene suggests the opposite order
        async def analyze_scene(self, order, image, mime, objects):
            sc = await super().analyze_scene(order, image, mime, objects)
            sc.targets = list(reversed(sc.targets))
            return sc
    st, _, agent = make(brain=ReversedScene())
    res = run(agent, "pick up the pouch first, then the ball")
    assert res.done and starts(st) == ["controller-pouch", "controller-ball"]
    layout = load_layout()
    assert placed_slots(st) == [tuple(round(v, 2) for v in layout.slot_xy(i)) for i in ("pouch", "soft_ball")]
