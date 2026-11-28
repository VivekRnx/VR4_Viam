"""Offline tests: order parsing, the binary grasp-check contract, read-only readiness, the CLI."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from orchestrator import __main__ as cli
from orchestrator.brain import GRASP_SCHEMA, ClaudeBrain, GraspCheckError, parse_grasp_verdict
from orchestrator.config import Settings, load_skills, pick_objects, save_pose
from orchestrator.order import parse_order
from orchestrator.readiness import readiness_report
from orchestrator.station import FakeStation, ReadOnlyStation, ReadOnlyViolation

OBJ = pick_objects(load_skills())
WRITES = ("move", "move_joints", "move_gripper", "gripper_set", "start", "stop", "estop", "camera_command",
          "stop_arm", "stop_teleop")


# ---------------------------------------------------------------- order wording

@pytest.mark.parametrize("order,expected", [
    ("place the ball and the cap", ["soft_ball", "cap"]),
    ("put the soft ball in the box", ["soft_ball"]),           # "box" = the destination, not the charger box
    ("pick up the hat", ["cap"]),
    ("pack the charger box", ["charger_box"]),
    ("both the pouch and the tee shirt", ["pouch", "tshirt"]),
    ("everything", list(OBJ)),
])
def test_order_aliases(order, expected):
    req = parse_order(order, OBJ)
    assert req.requested == expected and not req.rejected


@pytest.mark.parametrize("order", ["two balls", "pack 2 caps", "a pair of pouches", "3 x charger box"])
def test_more_than_one_of_an_object_is_rejected(order):
    assert parse_order(order, OBJ).rejected


def test_one_of_an_object_is_fine():
    assert parse_order("one ball and a single cap", OBJ).ok


# ---------------------------------------------------------------- binary grasp check contract

def test_grasp_schema_is_exactly_one_boolean():
    assert GRASP_SCHEMA == {"type": "object", "properties": {"picked": {"type": "boolean"}},
                            "required": ["picked"], "additionalProperties": False}


@pytest.mark.parametrize("text,ok", [('{"picked": true}', True), ('{"picked": false}', False)])
def test_valid_verdicts(text, ok):
    assert parse_grasp_verdict(text) is ok


@pytest.mark.parametrize("text", ["", "yes", '{"picked": "true"}', '{"picked": true, "confidence": 0.9}',
                                  '{"held": true}', "[true]", None])
def test_anything_else_is_an_error_not_a_verdict(text):
    with pytest.raises(GraspCheckError):
        parse_grasp_verdict(text)


class _FakeMessages:
    def __init__(self, text="", stop="end_turn", exc=None):
        self.text, self.stop, self.exc, self.kw = text, stop, exc, None

    async def create(self, **kw):
        self.kw = kw
        if self.exc:
            raise self.exc
        return SimpleNamespace(stop_reason=self.stop, content=[SimpleNamespace(type="text", text=self.text)])


def _brain(msgs):
    b = ClaudeBrain.__new__(ClaudeBrain)
    b.s = Settings()
    b.client = SimpleNamespace(messages=msgs)
    return b


def test_claude_grasp_check_request_and_parsing():
    msgs = _FakeMessages('{"picked": false}')
    cap = OBJ["cap"]
    assert asyncio.run(_brain(msgs).grasp_check(b"jpeg", "image/jpeg", cap)) is False
    kw = msgs.kw
    assert kw["model"] == Settings().fast_model
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": GRASP_SCHEMA}
    question = kw["messages"][0]["content"][1]["text"]
    assert "cap" in question and cap.description in question and "visible close to the camera" in question
    assert "not verification that the object is securely held" in question
    assert "missing" in question  # an object merely absent from the table does not count
    assert kw["messages"][0]["content"][0]["type"] == "image"


def test_claude_grasp_check_errors():
    import anthropic
    for msgs in (_FakeMessages("", stop="refusal"), _FakeMessages('{"picked": 1}'),
                 _FakeMessages(exc=anthropic.APIConnectionError(request=None))):
        with pytest.raises(GraspCheckError):
            asyncio.run(_brain(msgs).grasp_check(b"jpeg", "image/jpeg", OBJ["cap"]))
    with pytest.raises(GraspCheckError):
        asyncio.run(_brain(_FakeMessages('{"picked": true}')).grasp_check(b"", "image/jpeg", OBJ["cap"]))


# ---------------------------------------------------------------- readiness (read-only)

def test_readiness_never_writes_and_reports_each_level():
    st = FakeStation()
    rep = asyncio.run(readiness_report(st, Settings(), "place the ball and the t-shirt"))
    assert not [c for c in st.calls if c[0] in WRITES]
    rows = {r["id"]: r for r in rep["objects"]}
    assert rows["soft_ball"]["verdict"] == "loaded" and rows["tshirt"]["verdict"] == "unavailable"
    assert rows["cap"]["controller"] == "controller-cap" and rows["cap"]["camera_view"] == "grey"
    assert rep["order"]["requested"] == ["soft_ball", "tshirt"] and not rep["order"]["can_start"]
    assert any("tshirt" in b for b in rep["order"]["blocking"])
    assert set(rep["levels"]) == {"software", "deployment", "model_load", "physical"}
    assert rep["placement"]["slots"]["soft_ball"]["slot"] == 4


def test_readiness_notices_newly_deployed_policies(tmp_path, monkeypatch):
    st = FakeStation()
    st.policy_state["policy-cap"] = {"state": "loading", "error": ""}
    rep1 = asyncio.run(readiness_report(st, Settings()))
    st.policy_state["policy-cap"] = {"state": "ready", "error": ""}
    rep2 = asyncio.run(readiness_report(st, Settings()))
    v = lambda rep: {r["id"]: r["verdict"] for r in rep["objects"]}["cap"]  # noqa: E731
    assert v(rep1) == "not loaded" and v(rep2) == "loaded"
    assert ("refresh",) in st.calls


def test_read_only_station_refuses_every_write():
    ro = ReadOnlyStation(FakeStation())
    for name in ("move_joints", "move_gripper", "gripper_set", "start_skill", "stop_skill", "camera_command",
                 "emergency_stop", "stop_arm", "stop_teleop"):
        with pytest.raises(ReadOnlyViolation):
            getattr(ro, name)


# ---------------------------------------------------------------- CLI

class _Recorder(FakeStation):
    made: list = []

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        _Recorder.made.append(self)


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    def no_live(*a, **kw):
        raise AssertionError("dry-run/readiness must not create a live station")
    _Recorder.made = []
    monkeypatch.setattr(cli, "VLAStation", no_live)
    monkeypatch.setattr(cli, "FakeStation", _Recorder)
    return _Recorder


def test_cli_dry_run_pack_runs_the_full_order_without_hardware(cli_env, capsys):
    code = asyncio.run(cli.main(["--dry-run", "--json", "pack", "place the ball and the cap"]))
    out = capsys.readouterr().out
    res = json.loads(out[out.index("{"):out.rindex("}") + 1])
    assert code == 0 and res["status"] == "done" and res["completed"] == ["soft_ball", "cap"]
    st = cli_env.made[0]
    assert [c[1] for c in st.calls if c[0] == "start"] == ["controller-ball", "controller-cap"]


def test_cli_pick_is_an_alias_for_pack(cli_env, capsys):
    assert asyncio.run(cli.main(["--dry-run", "pick", "the pouch"])) == 0
    assert "alias" in capsys.readouterr().out


def test_cli_readiness_is_read_only(cli_env, capsys):
    import orchestrator.config as config
    asyncio.run(cli.main(["--dry-run", "readiness", "the ball"]))
    st = cli_env.made[0]
    assert not [c for c in st.calls if c[0] in WRITES]
    out = capsys.readouterr().out
    if config.load_pose("inspect") is None:   # the repo's real state until the pose is recorded
        assert "BLOCKED" in out and "inspection pose not recorded" in out
    else:
        assert "CAN START" in out


def test_cli_read_only_failure_never_sends_a_stop(cli_env, monkeypatch, capsys):
    async def boom(self, service):
        raise RuntimeError("station hiccup")
    monkeypatch.setattr(_Recorder, "status", boom)
    assert asyncio.run(cli.main(["--dry-run", "status", "controller-ball"])) == 1
    assert "nothing was stopped" in capsys.readouterr().out
    assert not [c for c in cli_env.made[0].calls if c[0] in WRITES]


def test_save_pose_records_current_joints_without_moving(cli_env, monkeypatch, tmp_path):
    import orchestrator.config as config
    poses = tmp_path / "poses.yaml"
    poses.write_text("home: [1, 2, 3, 4, 5, 6]\ncheckpoint: home\ninspect: null\n", encoding="utf-8")
    monkeypatch.setattr(config, "POSES_FILE", poses)
    assert asyncio.run(cli.main(["--dry-run", "save-pose", "inspect"])) == 0
    assert config.load_pose("inspect", poses) == [0.0] * 6 and config.load_pose("home", poses) == [1, 2, 3, 4, 5, 6]
    assert not [c for c in cli_env.made[0].calls if c[0] in WRITES]


def test_save_pose_appends_a_new_name(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("# comment\nhome: [1, 2, 3, 4, 5, 6]\n", encoding="utf-8")
    save_pose("inspect", [1.5] * 6, f)
    assert "# comment" in f.read_text() and "inspect: [1.500" in f.read_text()


def test_readiness_lists_deployed_but_unbound_controllers_without_using_them():
    from orchestrator.readiness import format_report
    from orchestrator.station import FAKE_RESOURCES
    st = FakeStation(resources=FAKE_RESOURCES + [("controller-shirt", "rdk:service:generic"),
                                                 ("controller-shirt-15k", "rdk:service:generic"),
                                                 ("controller-cap-final", "rdk:service:generic")])
    rep = asyncio.run(readiness_report(st, Settings(), "the t-shirt"))
    rows = {r["id"]: r for r in rep["objects"]}
    assert rows["tshirt"]["unbound_controllers"] == ["controller-shirt", "controller-shirt-15k"]
    assert rows["tshirt"]["verdict"] == "unavailable" and not rep["order"]["can_start"]
    assert rows["cap"]["unbound_controllers"] == ["controller-cap-final"] and rows["cap"]["controller"] == "controller-cap"
    assert "NOT bound" in format_report(rep)
    assert not [c for c in st.calls if c[0] in WRITES]
