"""Order wording -> requested catalog object IDs (deterministic; no LLM).

Shared by the StageAgent (CLI `pack` and the dashboard) and the dashboard demo brain. Aliases:
"hat" -> cap, "ball"/"soft ball" -> soft_ball, "shirt"/"tee shirt" -> tshirt, "charger" -> charger_box.
The word "box" alone is the DESTINATION cardboard box, never the charger box ("put the ball in the box").

This version packs at most one of each catalog object; an order that asks for more than one of an
object ("two balls", "3 caps", "a pair of pouches") is rejected, not silently reduced to one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Skill

GENERIC = {"the", "a", "an", "and", "soft", "black", "white", "small", "box", "up", "pick", "of"}
EVERYTHING_RE = re.compile(r"\b(everything|all (the )?items|all of them|all objects)\b", re.I)
NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "pair": 2, "couple": 2, "several": 3, "multiple": 2}
# ("both the ball and the cap" is two different objects, so "both" is not a quantity word)
LID_RE = re.compile(r"\b(close|shut|seal|fold)\b[\w\s]{0,20}?\b(lids?|box|flaps?|top)\b", re.I)
PACK_RE = re.compile(r"\bpack\b", re.I)
LEAVE_OPEN_RE = re.compile(
    r"\bwithout\s+(?:closing|sealing|shutting)\b|"
    r"\b(?:leave|keep)\b[^.!?]{0,30}\bopen\b|"
    r"\b(?:don't|do not|never)\s+(?:close|seal|shut|fold|pack)\b", re.I)
FILLER = {"the", "of", "soft", "black", "white", "small", "little", "big", "folded", "baseball", "a", "x"}


def item_words(s: Skill) -> set[str]:
    """Words that identify an item in an order. 'charger box' -> {'charger'}; 't-shirt' -> {'shirt', ...}."""
    words = {w for w in re.split(r"[\s_]+", f"{s.item} {s.id}".lower()) if w and w not in GENERIC}
    if any("shirt" in w for w in words):
        words |= {"shirt", "t-shirt", "tshirt"}
    if "cap" in words:
        words |= {"hat"}
    return words


def _hits(order: str, skills: dict[str, Skill]) -> list[tuple[int, str, int, int]]:
    """(position, skill id, match start, match end) of the first mention of each item."""
    o = order.lower()
    hits = []
    for sid, s in skills.items():
        found = [(m.start(), m.end()) for w in item_words(s) for m in re.finditer(rf"\b{re.escape(w)}(?:e?s)?\b", o)]
        if found:
            start, end = min(found)
            hits.append((start, sid, start, end))
    return sorted(hits)


def mentioned(order: str, skills: dict[str, Skill]) -> list[str]:
    """Skill ids whose item the order mentions, in the order they're mentioned."""
    if EVERYTHING_RE.search(order):
        return list(skills)
    return [sid for _, sid, _, _ in _hits(order, skills)]


def _quantity_before(order: str, start: int) -> int | None:
    """An explicit quantity just before an item mention: 'two soft balls' -> 2, 'one ball' -> 1."""
    words = re.findall(r"[a-z0-9]+", order[:start].lower())[-4:]
    for w in reversed(words):
        if w.isdigit():
            return int(w)
        if w in NUMBER_WORDS:
            return NUMBER_WORDS[w]
        if w in ("one", "single"):
            return 1
        if w not in FILLER:
            return None
    return None


@dataclass
class OrderRequest:
    text: str
    requested: list[str] = field(default_factory=list)   # catalog ids, in the order they were mentioned
    rejected: list[str] = field(default_factory=list)    # reasons the order cannot be accepted as written
    close_lid: bool = False                               # "... and close the lid / box / flaps"
    inspect_place: bool = False                           # inspect already-held, named object; no pickup

    @property
    def ok(self) -> bool:
        return bool(self.requested or self.close_only) and not self.rejected

    @property
    def close_only(self) -> bool:
        return not self.requested and self.close_lid and is_close_only_order(self.text)


def parse_order(order: str, objects: dict[str, Skill]) -> OrderRequest:
    """Requested pick objects + any reason to reject the order (unsupported quantities)."""
    req = OrderRequest(order, mentioned(order, objects), close_lid=requests_box_closure(order))
    if re.search(r'\binspect\b', order, re.I):
        req.inspect_place = bool(re.search(r'\b(place|put)\b', order, re.I) and re.search(r'\bbox\b', order, re.I))
        if not req.inspect_place:
            req.rejected.append('Use: inspect the <object> and place it in the box.')
        if len(req.requested) != 1:
            req.rejected.append('Name exactly one object: inspect the cap and place it in the box.')
        if req.close_lid:
            req.rejected.append('Inspection-and-placement does not include flap closure. Use close the box afterward.')
        if re.search(r"\b(?:don't|do not|never)\s+(?:inspect|place|put)\b", order, re.I):
            req.rejected.append('Please give an affirmative inspection-and-placement command.')
    if EVERYTHING_RE.search(order):
        return req
    for _, sid, start, _ in _hits(order, objects):
        q = _quantity_before(order, start)
        if q is not None and q > 1:
            item = objects[sid].item or sid
            req.rejected.append(f"{q} x {item} requested: this version packs at most one of each object")
    return req


def requests_box_closure(order: str) -> bool:
    """Packing includes closure; an explicit request to leave it open takes precedence."""
    return not LEAVE_OPEN_RE.search(order) and bool(LID_RE.search(order) or PACK_RE.search(order))


def is_close_only_order(order: str) -> bool:
    """Explicit standalone closure, not an unknown-object packing request."""
    return bool(re.fullmatch(
        r"\s*(?:hey[ ,]+robot[ ,.!:]*\s*)?"
        r"(?:(?:please|can you|could you|would you|i want you to)\s+)?"
        r"(?:just\s+)?(?:close|shut|seal|fold)\s+(?:the\s+)?"
        r"(?:box|lid|flaps|box flaps)(?:\s+(?:now|please))?[.!?]*\s*", order, re.I))
