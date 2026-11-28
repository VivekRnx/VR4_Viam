"""Sanity-check a masked training round before trusting a policy trained on it.

    python tools/check_episodes.py datasets/train/vr4-act-cap-v1

Per episode: frames, seconds, frames where the target was lost, gripper opening at start / minimum /
end (did it actually grasp and keep holding?), mask area trend. Flags episodes that look wrong.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for ep in sorted((root / "episodes").iterdir()):
    mj = ep / "masks.json"
    if not mj.exists():
        rows.append((ep.name[:8], None, "NOT MASKED"))
        continue
    fr = json.loads(mj.read_text())["frames"]
    g = [f["gripper_pos"] for f in fr if f.get("gripper_pos") is not None]
    lost = sum(1 for f in fr if f["area"] == 0)
    low = sum(1 for f in fr if f["score"] < 0.5)
    rows.append((ep.name[:8], dict(n=len(fr), lost=lost, low=low,
                                   g0=g[0] if g else None, gmin=min(g) if g else None, gend=g[-1] if g else None), ""))

ns = [r[1]["n"] for r in rows if r[1]]
med = statistics.median(ns) if ns else 0
print(f"{'episode':9} {'frames':>6} {'sec':>5} {'lost':>4} {'low':>4} {'grip start':>10} {'min':>5} {'end':>5}  flags")
bad = 0
for name, r, note in rows:
    if r is None:
        print(f"{name:9} {note}")
        bad += 1
        continue
    flags = []
    if r["lost"]:
        flags.append(f"target lost in {r['lost']} frames")
    if r["low"] > 0.2 * r["n"]:
        flags.append("low tracking score")
    if r["gmin"] is not None and r["g0"] is not None and r["gmin"] > 0.7 * r["g0"]:
        flags.append("gripper never really closed")
    if r["gend"] is not None and r["gmin"] is not None and r["gend"] > r["gmin"] + 0.5 * (r["g0"] - r["gmin"]):
        flags.append("gripper re-opened at the end (dropped?)")
    if r["n"] < 0.5 * med or r["n"] > 2 * med:
        flags.append("unusual length")
    bad += bool(flags)
    fmt = lambda v: "-" if v is None else f"{v:.0f}"
    print(f"{name:9} {r['n']:6d} {r['n'] / 10:5.1f} {r['lost']:4d} {r['low']:4d} {fmt(r['g0']):>10} "
          f"{fmt(r['gmin']):>5} {fmt(r['gend']):>5}  {'; '.join(flags)}")
print(f"\n{len(rows)} episodes, {sum(ns)} frames, {bad} flagged")
