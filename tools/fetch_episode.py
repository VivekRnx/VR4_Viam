"""Download one recorded episode (Viam data, session tag) for offline processing.

    python tools/fetch_episode.py 95345ce9            # session id (from the capture webapp / DATA tab)
    -> datasets/episodes/<id>/cam/*.jpg  (wrist colour frames, time-ordered)
       datasets/episodes/<id>/meta.json  (frame times, tags, gripper opening per frame)

Depth frames are skipped. The gripper opening comes from the data manager's DoCommand {"get": true}
captures (pos 0 closed .. ~850 open) and is matched to each frame by nearest timestamp.
"""
from __future__ import annotations

import asyncio
import bisect
import datetime as dt
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
BATCH = 40


async def fetch(session: str, component: str = "cam") -> Path:
    from viam.app.viam_client import ViamClient
    from viam.proto.app.data import Filter, TagsFilter
    from viam.rpc.dial import DialOptions

    e = dotenv_values(ROOT / ".env")
    part = os.getenv("VIAM_PART_ID") or e.get("VIAM_PART_ID")
    if not part:
        raise ValueError("Set VIAM_PART_ID in the environment or .env")
    out = ROOT / "datasets" / "episodes" / session
    (out / component).mkdir(parents=True, exist_ok=True)
    vc = await ViamClient.create_from_dial_options(DialOptions.with_api_key(e["VIAM_API_KEY"], e["VIAM_API_KEY_ID"]))
    try:
        dc = vc.data_client
        f = Filter(part_id=part, component_name=component, tags_filter=TagsFilter(tags=[f"session:{session}"]))
        metas, last = [], None
        while True:  # 1) metadata only (fast, 200 per page)
            items, _, last = await dc.binary_data_by_filter(f, limit=200, last=last, include_binary_data=False)
            metas += [b.metadata for b in items]
            if not items or not last:
                break
        print(f"{len(metas)} captures (colour + depth) in session {session}", flush=True)
        frames = []
        ids = [m.binary_data_id for m in metas]
        by_id = {m.binary_data_id: m for m in metas}
        for i in range(0, len(ids), BATCH):  # 2) image bytes in batches by id
            for b in await dc.binary_data_by_ids(ids[i:i + BATCH], include_binary_data=True):
                if b.binary[:2] != b"\xff\xd8":       # JPEG colour only; depth is skipped
                    continue
                md = by_id.get(b.metadata.binary_data_id, b.metadata)
                t = md.time_requested.ToDatetime().replace(tzinfo=dt.timezone.utc)
                name = f"{t:%H%M%S_%f}.jpg"
                (out / component / name).write_bytes(b.binary)
                frames.append({"file": name, "t": t.isoformat(), "tags": list(md.capture_metadata.tags)})
            print(f"\r  downloaded {len(frames)} colour frames", end="", flush=True)
        print()
        frames.sort(key=lambda x: x["t"])
        t0 = dt.datetime.fromisoformat(frames[0]["t"]) - dt.timedelta(seconds=2)
        t1 = dt.datetime.fromisoformat(frames[-1]["t"]) + dt.timedelta(seconds=2)
        grip = []
        try:
            for p in await dc.export_tabular_data(part, "gripper", "rdk:component:gripper", "DoCommand",
                                                  start_time=t0, end_time=t1):
                pay = p.payload
                pos = None
                if isinstance(pay, dict):
                    inner = pay.get("docommand_output", pay)
                    pos = inner.get("pos") if isinstance(inner, dict) else None
                if pos is not None:
                    grip.append((p.time_captured.replace(tzinfo=dt.timezone.utc), float(pos)))
        except Exception as ex:
            print("gripper positions unavailable:", type(ex).__name__, str(ex)[:160])
        grip.sort()
        gts = [g[0] for g in grip]
        for fr in frames:  # nearest gripper reading per frame
            if not grip:
                fr["gripper_pos"] = None
                continue
            t = dt.datetime.fromisoformat(fr["t"])
            j = bisect.bisect_left(gts, t)
            cands = [k for k in (j - 1, j) if 0 <= k < len(grip)]
            k = min(cands, key=lambda k: abs((gts[k] - t).total_seconds()))
            fr["gripper_pos"] = grip[k][1]
        meta = {"session": session, "component": component, "frames": frames,
                "gripper_readings": len(grip), "tasks": sorted({x for fr in frames for x in fr["tags"] if x.startswith("task:")})}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        span = (dt.datetime.fromisoformat(frames[-1]["t"]) - dt.datetime.fromisoformat(frames[0]["t"])).total_seconds()
        print(f"{len(frames)} frames over {span:.1f}s, {len(grip)} gripper readings, tasks {meta['tasks']} -> {out}")
        return out
    finally:
        vc.close()


if __name__ == "__main__":
    asyncio.run(fetch(sys.argv[1] if len(sys.argv) > 1 else "95345ce9"))
