"""Agent mode: Claude drives the run with tools (run_skill / look / home / finish).

Use this for things a fixed plan can't do: re-plan after a judge moves an item,
retry differently, skip items that aren't reachable, explain itself. For the
most reliable tier-1/2 scoring, `plan` mode (planner + deterministic executor)
is the safer default.
"""
from __future__ import annotations

import json
from typing import Any

from .brain import ClaudeBrain, image_block
from .config import Skill
from .executor import Executor

RUN_BUDGET_S = 600  # judged run is ten minutes

SYSTEM = """You are the orchestrator ("brain") of a robot arm packing station.
A bin holds mixed items; an open cardboard shipping box sits next to it.
You cannot move the arm directly. You can only run SKILLS: each skill is a trained
visuomotor policy that performs one task (for example "put the black hat in the cardboard box").
Policies are imperfect: always check the scene after a skill and retry or adapt if it failed.

Scoring rules you must respect:
- Pack every item on the customer's order. NEVER pack an item that is not on the order (penalty).
- A judge may move items or add distractors mid-run: look again and re-plan instead of assuming.
- Close the lid at the end only if a lid skill exists and the order is complete.
- The whole run has a 10 minute budget; each skill takes up to ~1 minute. Don't waste runs.
- Gripper changes stall the arm for up to 10 s; that is normal, not a failure.

Work loop: look -> decide which skill (if any) moves the order forward -> run_skill -> read the
result and the after-image -> repeat. Call finish when the order is done or nothing useful is left."""


def _tools(skills: dict[str, Skill]) -> list[dict[str, Any]]:
    return [
        {
            "name": "run_skill",
            "description": "Run one trained skill on the arm and wait until it ends. Returns the outcome, "
                           "the verifier's reading of the scene, and an after-image from the scene camera.",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "skill_id": {"type": "string", "enum": list(skills)},
                    "why": {"type": "string", "description": "One line: why this skill now."},
                },
                "required": ["skill_id", "why"],
                "additionalProperties": False,
            },
        },
        {
            "name": "look",
            "description": "Get a fresh image. 'overview-cam' = fixed scene camera, 'cam' = wrist camera.",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {"camera": {"type": "string", "enum": ["overview-cam", "cam"]}},
                "required": ["camera"],
                "additionalProperties": False,
            },
        },
        {
            "name": "home",
            "description": "Move the arm to its home pose (where every skill expects to start).",
            "strict": True,
            "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
        {
            "name": "finish",
            "description": "End the run with a short report of what was packed and what was not.",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    ]


async def run_agent(order: str, skills: dict[str, Skill], brain: ClaudeBrain, ex: Executor,
                    max_turns: int = 40) -> str:
    log = ex.log
    catalog = "\n".join(f"- {s.describe()}" for s in skills.values())
    data, mime, _ = await ex.look(label="start")
    messages: list[dict[str, Any]] = [{"role": "user", "content": [
        {"type": "text", "text": f"Customer order: \"{order}\"\n\nAvailable skills:\n{catalog}\n\n"
                                 "Here is the scene right now."},
        image_block(data, mime),
    ]}]
    tools = _tools(skills)

    for turn in range(max_turns):
        resp = await brain.create(system=SYSTEM, tools=tools, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        for b in resp.content:
            if b.type == "text" and b.text.strip():
                log("agent_says", text=b.text.strip())

        calls = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason == "pause_turn":
            continue
        if not calls:
            return "agent stopped without calling finish"

        results = []
        for call in calls:
            remaining = RUN_BUDGET_S - log.elapsed()
            log("agent_tool", tool=call.name, input=call.input, remaining_s=round(remaining))
            try:
                if call.name == "finish":
                    log("agent_finish", summary=call.input["summary"])
                    return call.input["summary"]
                if call.name == "run_skill":
                    r = await ex.run(skills[call.input["skill_id"]], retries=0)
                    img = ex.last_image
                    content = [{"type": "text", "text": json.dumps(
                        {**{k: v for k, v in r.to_dict().items() if k != "last_status"},
                         "time_left_s": round(RUN_BUDGET_S - log.elapsed())})}]
                    if img:
                        content.append(image_block(*img))
                elif call.name == "look":
                    d, m, _ = await ex.look(call.input["camera"], label="agent-look")
                    content = [{"type": "text", "text": f"time_left_s={round(RUN_BUDGET_S - log.elapsed())}"},
                               image_block(d, m)]
                elif call.name == "home":
                    await ex.go_home()
                    content = "arm is home"
                else:
                    content = f"unknown tool {call.name}"
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": content})
            except Exception as e:  # report the failure to the model instead of crashing the run
                log("agent_tool_error", tool=call.name, error=repr(e))
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": f"Error: {e!r}", "is_error": True})
        messages.append({"role": "user", "content": results})
    return "max turns reached"
