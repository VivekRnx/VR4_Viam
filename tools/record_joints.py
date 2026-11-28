"""Record a hand-guided (free-drive) arm motion as joint angles. READ-ONLY: never commands the robot.

    python tools/record_joints.py config/taught/flap-far-y.json [--hz 10] [--still-s 5] [--max-s 240]

Waits until the arm starts moving (> 1 deg on any joint), records joints (deg) + gripper position at --hz,
and stops once the arm has been still for --still-s seconds after moving (or after --max-s). Free drive
itself is switched on by the operator (xArm button / teach mode), not by this script.
Writes {"joints_deg": [[6]...], "gripper": [...], "t": [...], "hz": ...}.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchestrator.config import Settings  # noqa: E402
from orchestrator.station import ReadOnlyStation, VLAStation  # noqa: E402


async def main(a) -> None:
    st = VLAStation(Settings())
    await st.connect()
    ro = ReadOnlyStation(st)
    try:
        start = await ro.joints()
        print(f"READY - waiting for the arm to move (start joints {[round(j, 1) for j in start]})", flush=True)
        t_wait = time.monotonic()
        while max(abs(x - y) for x, y in zip(await ro.joints(), start)) < 1.0:
            if time.monotonic() - t_wait > a.wait_s:
                print("NO MOTION within the wait time - nothing recorded", flush=True)
                return
            await asyncio.sleep(0.1)
        print("RECORDING - motion detected", flush=True)
        js, gs, ts = [list(start)], [], [0.0]
        try:
            gs.append((await ro.gripper_get()).get("pos"))
        except Exception:
            gs.append(None)
        t0, last_move, last_report = time.monotonic(), time.monotonic(), time.monotonic()
        prev = start
        while True:
            j = await ro.joints()
            now = time.monotonic()
            if max(abs(x - y) for x, y in zip(j, prev)) > 0.2:
                last_move = now
            prev = j
            try:
                g = (await ro.gripper_get()).get("pos")
            except Exception:
                g = None
            js.append(list(j)); gs.append(g); ts.append(round(now - t0, 2))
            if now - last_report > 5:
                print(f"  {now - t0:5.1f}s  joints {[round(x, 1) for x in j]}  gripper {g}", flush=True)
                last_report = now
            if now - last_move > a.still_s or now - t0 > a.max_s:
                break
            await asyncio.sleep(max(0.0, 1.0 / a.hz - (time.monotonic() - now)))
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"joints_deg": js, "gripper": gs, "t": ts, "hz": a.hz,
                                   "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
        print(f"DONE - {len(js)} samples over {ts[-1]:.1f}s -> {out}  end joints {[round(x, 1) for x in js[-1]]}",
              flush=True)
    finally:
        await st.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--hz", type=float, default=10.0)
    p.add_argument("--still-s", type=float, default=5.0)
    p.add_argument("--max-s", type=float, default=240.0)
    p.add_argument("--wait-s", type=float, default=600.0)
    asyncio.run(main(p.parse_args()))
