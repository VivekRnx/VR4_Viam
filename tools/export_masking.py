"""Mask a `viam dataset export` (sequence dataset) in place, for training on the masked view.

    python tools/export_masking.py prepare <export_dir>     # repo .venv (needs pyarrow)
    "<sam3 python>" tools/sam3_video_episode.py <export_dir>/episodes/<sequence_id>   # each (or: run_all)
    python tools/export_masking.py apply <export_dir>       # masked frames -> binary_data/ (originals kept)

`prepare` turns every sequence in the export into an episode folder that tools/sam3_video_episode.py
reads (time-ordered wrist frames, gripper opening per frame from the export's gripper DoCommand
readings, task from the sequence tags). `apply` copies each masked frame over the image the
training script will read, after moving the original to binary_data_raw/ (same relative path), so
`apply` can be undone and is safe to run twice.
"""
from __future__ import annotations

import bisect
import json
import shutil
import sys
from pathlib import Path

CAMERA = "cam"
GRIPPER = "gripper"


def _rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def _pos(payload) -> float | None:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if isinstance(payload, dict):
        for k in ("docommand_output", "doCommandOutput", "result"):
            if isinstance(payload.get(k), dict):
                payload = payload[k]
                break
        v = payload.get("pos")
        return float(v) if isinstance(v, (int, float)) else None
    return None


def prepare(export: Path) -> None:
    seqs = {r["sequence_id"]: r for r in _rows(export / "sequences.parquet")}
    images = [r for r in _rows(export / "binary_data.parquet") if r["component_name"] == CAMERA]
    grips = [r for r in _rows(export / "tabular_data.parquet")
             if r["component_name"] == GRIPPER and r["method_name"] == "DoCommand"]
    out_root = export / "episodes"
    for sid, seq in seqs.items():
        frames = sorted((r for r in images if r["sequence_id"] == sid), key=lambda r: r["timestamp"])
        if not frames:
            print(f"{sid}: no {CAMERA} frames, skipped")
            continue
        g = sorted(((r["timestamp"], _pos(r["payload"])) for r in grips if r["sequence_id"] == sid),
                   key=lambda x: x[0])
        g = [x for x in g if x[1] is not None]
        gts = [x[0] for x in g]
        ep = out_root / sid
        (ep / CAMERA).mkdir(parents=True, exist_ok=True)
        meta_frames = []
        for i, r in enumerate(frames):
            src = Path(r["path"])
            src = src if src.is_absolute() else export / src
            name = f"{i:05d}{src.suffix or '.jpg'}"
            shutil.copyfile(src, ep / CAMERA / name)
            pos = None
            if g:
                j = bisect.bisect_left(gts, r["timestamp"])
                k = min((k for k in (j - 1, j) if 0 <= k < len(g)),
                        key=lambda k: abs((gts[k] - r["timestamp"]).total_seconds()))
                pos = g[k][1]
            meta_frames.append({"file": name, "t": str(r["timestamp"]), "export_path": r["path"], "gripper_pos": pos})
        tags = list(seq.get("tags") or [])
        meta = {"session": sid, "component": CAMERA, "frames": meta_frames,
                "tasks": sorted(t for t in tags if t.startswith("task:")), "gripper_readings": len(g)}
        (ep / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{sid}: {len(frames)} frames, {len(g)} gripper readings, tasks {meta['tasks']}")
    print(f"episodes in {out_root}")


def apply(export: Path) -> None:
    raw_root = export / "binary_data_raw"
    done = missing = 0
    for ep in sorted((export / "episodes").iterdir()):
        meta = json.loads((ep / "meta.json").read_text())
        for f in meta["frames"]:
            masked = ep / "masked" / f["file"]
            if not masked.exists():
                missing += 1
                continue
            rel = Path(f["export_path"])
            target = rel if rel.is_absolute() else export / rel
            backup = raw_root / (rel.relative_to(rel.anchor) if rel.is_absolute() else rel)
            if not backup.exists():  # first apply: keep the original
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, backup)
            shutil.copyfile(masked, target)
            done += 1
    print(f"masked frames applied: {done}" + (f" | {missing} frames had no masked version (left raw!)" if missing else ""))
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "apply"):
        sys.exit(__doc__)
    (prepare if sys.argv[1] == "prepare" else apply)(Path(sys.argv[2]))
