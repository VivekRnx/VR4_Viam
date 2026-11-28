"""LLM pieces: a vision verifier and an order planner (Claude).

`ClaudeBrain` calls the Claude API (Claude Haiku 5.5 by default, see config.Settings). `FakeBrain` needs no
API key (used for --dry-run / tests). On models that support it (Opus / Sonnet / Fable), server-side refusal
fallbacks are on (`fallbacks="default"`); Haiku has no server-side fallback, so a refusal is an error.

Every call reports what the model thought (summarized thinking) and answered to `brain.on_thought`, if set:
the dashboard streams those to the browser and writes them to the run log as `brain_thought` events.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import anthropic

from .config import Settings, Skill
from .station import b64

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Verdict:
    done: bool
    confidence: float
    observation: str


@dataclass
class Plan:
    skill_ids: list[str]
    skipped_items: list[str]
    reasoning: str


@dataclass
class Scene:
    visible: list[str]      # object (skill) ids seen on the table
    targets: list[str]      # ordered objects that are visible, in the order to pick them
    missing: list[str]      # ordered objects NOT visible
    notes: str


@dataclass
class PickCheck:
    still_on_table: bool    # False = the object is gone from where it was = picked
    confidence: float
    observation: str


WRIST_VIEW = ("The image comes from a camera on the robot's wrist, looking down at the table from the "
              "robot's fixed home pose. The two gripper fingers may show at the very bottom edge.")


def image_block(data: bytes, mime: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64(data)}}


VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean"},
        "confidence": {"type": "number"},
        "observation": {"type": "string"},
    },
    "required": ["done", "confidence", "observation"],
    "additionalProperties": False,
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "skill_ids": {"type": "array", "items": {"type": "string"}},
        "skipped_items": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
    },
    "required": ["skill_ids", "skipped_items", "reasoning"],
    "additionalProperties": False,
}


def _scene_schema(ids: list[str]) -> dict:
    items = {"type": "array", "items": {"type": "string", "enum": ids}}
    return {
        "type": "object",
        "properties": {"visible": items, "targets": items, "missing": items, "notes": {"type": "string"}},
        "required": ["visible", "targets", "missing", "notes"],
        "additionalProperties": False,
    }


PICK_CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "still_on_table": {"type": "boolean"},
        "confidence": {"type": "number"},
        "observation": {"type": "string"},
    },
    "required": ["still_on_table", "confidence", "observation"],
    "additionalProperties": False,
}


# Binary grasp check: exactly one boolean, nothing else. No confidence, no third outcome.
GRASP_SCHEMA = {
    "type": "object",
    "properties": {"picked": {"type": "boolean"}},
    "required": ["picked"],
    "additionalProperties": False,
}

INSPECT_VIEW = ("The image comes from a fixed overhead camera (overview-cam) above a robot packing table. "
                "The robot arm has just been moved to an inspection pose so that its two-finger gripper "
                "faces this camera.")


class GraspCheckError(RuntimeError):
    """The grasp check could not produce a valid verdict (missing image, API error, refusal, invalid JSON).
    This is an execution error - never treated as picked:false or picked:true."""


def parse_grasp_verdict(text: str | None) -> bool:
    """Strict parse of {"picked": <bool>} - any other shape is a GraspCheckError."""
    if not text:
        raise GraspCheckError("grasp check returned no text")
    try:
        d = json.loads(text)
    except (TypeError, ValueError) as e:
        raise GraspCheckError(f"grasp check returned invalid JSON: {text[:120]!r}") from e
    if not isinstance(d, dict) or set(d) != {"picked"} or not isinstance(d["picked"], bool):
        raise GraspCheckError(f"grasp check returned {d!r}, expected exactly {{\"picked\": true|false}}")
    return d["picked"]


def grasp_question(obj: Skill) -> str:
    look = f" ({obj.description})" if obj.description else ""
    return (f"Desired object: the {obj.item or obj.id}{look}.\n"
            f"Question: is the {obj.item or obj.id} visible close to the camera?\n"
            "Look for the requested object in the foreground, close to the overview camera at the robot's "
            "inspection pose. Soft objects may be folded or crumpled and their logo may be hidden. "
            "Do not require visible gripper fingers, contact with the jaws, or proof of a secure grasp. "
            "Answer picked=true when the requested object is visible close to the camera. "
            "Answer picked=false when it is not visible close to the camera, is only in the background "
            "on the table or in the box, or a different object is visible instead. "
            "An object merely missing from the table is not sufficient. This is a near-camera visibility "
            "check, not verification that the object is securely held.\n"
            'Reply with JSON only: {"picked": true} or {"picked": false}.')


class ClaudeBrain:
    def __init__(self, settings: Settings):
        self.s = settings
        self.client = anthropic.AsyncAnthropic()
        self.on_thought: Callable[[dict], None] | None = None   # set by the dashboard

    def _emit(self, call: str, model: str, phase: str, resp: Any = None, error: str = "") -> None:
        hook = getattr(self, "on_thought", None)
        if not hook:
            return
        d: dict[str, Any] = {"call": call, "model": model, "phase": phase}
        if resp is not None:
            d["thinking"] = "\n".join(b.thinking for b in resp.content
                                      if b.type == "thinking" and getattr(b, "thinking", "")).strip()
            d["answer"] = "\n".join(b.text for b in resp.content if b.type == "text").strip()[:2000]
            d["tools"] = [{"name": b.name, "input": b.input} for b in resp.content if b.type == "tool_use"]
            d["stop_reason"] = resp.stop_reason
        if error:
            d["error"] = error
        try:
            hook(d)
        except Exception:
            pass   # a dashboard problem must never break the mission

    async def grasp_check(self, image: bytes | None, mime: str, obj: Skill) -> bool:
        """Near-camera object visibility on a fresh inspection frame; picked is the legacy JSON key."""
        if not image:
            raise GraspCheckError("no inspection image")
        kw: dict[str, Any] = {}
        if "haiku" in self.s.fast_model:   # Haiku: no thinking (latency); Opus/Sonnet 5.5 reject "disabled"
            kw["thinking"] = {"type": "disabled"}
        self._emit("grasp_check", self.s.fast_model, "start")
        try:
            # NB: no "between the fingers" in the system prompt - with it, Haiku answered false for a crumpled
            # pouch that clearly hung from the jaws (live run 2026-11-14 11:15, 3/3 repeats).
            resp = await self.client.messages.create(
                model=self.s.fast_model,
                max_tokens=256 if "haiku" in self.s.fast_model else 2000,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": GRASP_SCHEMA}},
                system=INSPECT_VIEW + " Answer strictly from what is visible.",
                messages=[{"role": "user", "content": [image_block(image, mime),
                                                       {"type": "text", "text": grasp_question(obj)}]}],
                **kw,
            )
        except anthropic.APIError as e:
            self._emit("grasp_check", self.s.fast_model, "error", error=f"{type(e).__name__}: {e}")
            raise GraspCheckError(f"grasp check API error: {type(e).__name__}: {e}") from e
        self._emit("grasp_check", self.s.fast_model, "done", resp)
        if resp.stop_reason == "refusal":
            raise GraspCheckError("fast model declined the grasp check")
        if resp.stop_reason == "max_tokens":
            raise GraspCheckError("grasp check reply was cut off")
        return parse_grasp_verdict(next((b.text for b in resp.content if b.type == "text"), None))

    async def analyze_scene(self, order: str, image: bytes, mime: str, objects: dict[str, Skill]) -> Scene:
        """Which known objects are on the table, and which of them the order wants picked (in order)."""
        catalog = "\n".join(f"- {o.id}: {o.description or o.item}" for o in objects.values())
        resp = await self.create(
            call="scene",
            fmt=_scene_schema(list(objects)),
            system=WRIST_VIEW + " Identify objects only from this catalog:\n" + catalog,
            messages=[{"role": "user", "content": [
                image_block(image, mime),
                {"type": "text", "text": (
                    f"Customer order: \"{order}\"\n"
                    "visible: catalog ids of every object you can see lying on the table.\n"
                    "targets: ids that are on the order AND visible, in the order the robot should pick "
                    "them (unobstructed objects before ones that are underneath or touching others).\n"
                    "missing: ids on the order that you cannot see.\n"
                    "notes: one or two short sentences on anything that could affect picking (overlap, "
                    "edge of frame, unknown objects).")},
            ]}],
        )
        d = self._json(resp)
        return Scene(d["visible"], d["targets"], d["missing"], d["notes"])

    async def picked_check(self, before: tuple[bytes, str], after: tuple[bytes, str], obj: Skill) -> PickCheck:
        """Fast check (FAST_MODEL, no thinking) from the same pose: is the object still on the table?"""
        self._emit("picked_check", self.s.fast_model, "start")
        resp = await self.client.messages.create(
            model=self.s.fast_model,
            max_tokens=300,
            thinking={"type": "disabled"},
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": PICK_CHECK_SCHEMA}},
            system=WRIST_VIEW + " Both images are taken from the exact same pose.",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "BEFORE the pick attempt:"},
                image_block(*before),
                {"type": "text", "text": "AFTER the pick attempt:"},
                image_block(*after),
                {"type": "text", "text": (
                    f"Object: {obj.item} ({obj.description}). In the AFTER image, is this object still "
                    "lying on the table (where it was, or anywhere else on the table)? If the gripper is "
                    "holding it, it is NOT on the table. observation: one short sentence.")},
            ]}],
        )
        self._emit("picked_check", self.s.fast_model, "done", resp)
        if resp.stop_reason == "refusal":
            raise RuntimeError("fast model declined the pick check")
        d = self._json(resp)
        return PickCheck(bool(d["still_on_table"]), float(d["confidence"]), d["observation"])

    async def create(self, *, effort: str | None = None, fmt: dict | None = None, call: str = "agent", **kw) -> Any:
        model = self.s.model
        output_config: dict[str, Any] = {"effort": effort or self.s.effort}
        if fmt:
            output_config["format"] = {"type": "json_schema", "schema": fmt}
        req = dict(model=model, max_tokens=kw.pop("max_tokens", 16000),
                   thinking={"type": "adaptive", "display": "summarized"},   # summaries feed the dashboard
                   output_config=output_config, **kw)
        self._emit(call, model, "start")
        try:
            if "haiku" in model:   # Haiku: no server-side refusal fallback
                resp = await self.client.messages.create(**req)
            else:
                resp = await self.client.beta.messages.create(**req, betas=[FALLBACK_BETA], fallbacks="default")
        except anthropic.APIError as e:
            self._emit(call, model, "error", error=f"{type(e).__name__}: {e}")
            raise
        self._emit(call, model, "done", resp)
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model declined: {getattr(resp, 'stop_details', None)}")
        return resp

    @staticmethod
    def _json(resp: Any) -> dict:
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("model reply was cut off (max_tokens)")
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)

    async def verify(self, image: bytes, mime: str, check: str) -> Verdict:
        resp = await self.create(
            call="verify",
            effort="low",  # a yes/no visual check; keep it fast
            fmt=VERDICT_SCHEMA,
            max_tokens=4000,
            system=("You check a robot packing station from a fixed scene camera. Answer strictly from "
                    "what is visible. If you cannot tell, done=false with low confidence."),
            messages=[{"role": "user", "content": [
                image_block(image, mime),
                {"type": "text", "text": f"Is this true right now? \"{check}\"\n"
                                         "confidence is 0..1. observation: one short sentence."},
            ]}],
        )
        d = self._json(resp)
        return Verdict(bool(d["done"]), float(d["confidence"]), d["observation"])

    async def plan(self, order: str, skills: dict[str, Skill], image: bytes | None, mime: str = "") -> Plan:
        catalog = "\n".join(f"- {s.describe()}" for s in skills.values())
        content: list[dict] = []
        if image:
            content.append(image_block(image, mime))
        content.append({"type": "text", "text": (
            f"Customer order: \"{order}\"\n\nSkills the robot has (only these exist):\n{catalog}\n\n"
            "Return the skill ids to run, in order, to fulfil the order. Rules: only pack items that are "
            "on the order; never pack an item that is not on it; put fragile/awkward items where they fit "
            "best (usually last before the lid); if a lid-closing skill exists and the order is complete, "
            "end with it. List ordered items with no matching skill in skipped_items."
        )})
        resp = await self.create(call="plan", fmt=PLAN_SCHEMA, messages=[{"role": "user", "content": content}])
        d = self._json(resp)
        valid = [i for i in d["skill_ids"] if i in skills]
        return Plan(valid, d["skipped_items"], d["reasoning"])


class FakeBrain:
    """No-API stand-in: every check passes, the plan is 'every skill whose item is named in the order'.

    Tests can script it: `visible` limits what the scene reports, `grasp_answers` is consumed one
    verdict per grasp check (True/False, or an Exception instance to raise); empty -> True."""

    def __init__(self, visible: list[str] | None = None, grasp_answers: list | None = None):
        self.visible = visible
        self.grasp_answers = list(grasp_answers or [])
        self.grasp_calls: list[str] = []
        self.on_thought: Callable[[dict], None] | None = None

    async def analyze_scene(self, order: str, image: bytes, mime: str, objects: dict[str, Skill]) -> Scene:
        from .order import mentioned
        visible = [i for i in objects if self.visible is None or i in self.visible]
        wanted = mentioned(order, objects)
        return Scene(visible, [w for w in wanted if w in visible], [w for w in wanted if w not in visible],
                     "fake brain")

    async def grasp_check(self, image: bytes | None, mime: str, obj: Skill) -> bool:
        self.grasp_calls.append(obj.id)
        if not image:
            raise GraspCheckError("no inspection image")
        ans = self.grasp_answers.pop(0) if self.grasp_answers else True
        if isinstance(ans, BaseException):
            raise ans
        return bool(ans)

    async def picked_check(self, before, after, obj: Skill) -> PickCheck:
        return PickCheck(False, 1.0, "fake brain: object gone")

    async def verify(self, image: bytes, mime: str, check: str) -> Verdict:
        return Verdict(True, 1.0, "fake verifier: assumed done")

    async def plan(self, order: str, skills: dict[str, Skill], image: bytes | None, mime: str = "") -> Plan:
        o = order.lower()
        ids = [s.id for s in skills.values() if s.item and s.item.lower() in o]
        return Plan(ids, [], "fake planner: substring match on item names")
