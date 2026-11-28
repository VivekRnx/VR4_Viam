"""Repair or drop demos where SAM 3 lost the object, before training.

    python tools/fix_lost_masks.py <round or export dir> [--sam3-python PATH] [--drop-frac 0.2] [--min-lost 5]

For each episode with more than --min-lost frames lost: re-run SAM 3 video tracking with the target's
alternative prompts (sam3_station.PROMPTS, in order) and keep the best result. Episodes still losing
the object in more than --drop-frac of their frames are removed from <dir>/sequences.parquet (a backup
is kept as sequences_all.parquet), so training never sees a view where the object vanishes mid-grasp.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from sam3_station import PROMPTS  # noqa: E402


def lost_frac(ep: Path) -> tuple[int, int]:
    fr = json.loads((ep / "masks.json").read_text())["frames"]
    return sum(1 for f in fr if f["area"] == 0), len(fr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--sam3-python", default=os.getenv("SAM3_PYTHON", str(ROOT / ".venv-sam3" / "Scripts" / "python.exe")))
    ap.add_argument("--drop-frac", type=float, default=0.2)
    ap.add_argument("--min-lost", type=int, default=5)
    a = ap.parse_args()
    drop = []
    for ep in sorted((a.dir / "episodes").iterdir()):
        if not (ep / "masks.json").exists():
            continue
        lost, n = lost_frac(ep)
        if lost <= a.min_lost:
            continue
        target = json.loads((ep / "masks.json").read_text())["target"]
        best = (lost, None)
        print(f"{ep.name[:8]} {target}: lost {lost}/{n} - trying other prompts", flush=True)
        backup = ep.parent / (ep.name + ".best")
        shutil.copytree(ep, backup, dirs_exist_ok=True)
        for prompt in PROMPTS[target][1:4]:
            subprocess.run([a.sam3_python, "-u", str(ROOT / "tools" / "sam3_video_episode.py"), str(ep),
                            "--target", target, "--prompt", prompt], capture_output=True)
            l2, _ = lost_frac(ep)
            print(f"   '{prompt}': lost {l2}/{n}", flush=True)
            if l2 < best[0]:
                best = (l2, prompt)
                shutil.copytree(ep, backup, dirs_exist_ok=True)
            if l2 <= a.min_lost:
                break
        shutil.rmtree(ep)
        backup.rename(ep)  # keep the best attempt (or the original)
        if best[0] > a.drop_frac * n:
            drop.append(ep.name)
            print(f"   -> DROP (still lost {best[0]}/{n})", flush=True)
        else:
            print(f"   -> fixed with '{best[1]}' (lost {best[0]}/{n})" if best[1] else "   -> kept original", flush=True)
    if drop:
        seq = a.dir / "sequences.parquet"
        allp = a.dir / "sequences_all.parquet"
        if not allp.exists():
            shutil.copy2(seq, allp)
        t = pq.read_table(allp)
        col = "id" if "id" in t.column_names else t.column_names[0]
        keep = [i for i, s in enumerate(t.column(col).to_pylist()) if s not in set(drop)]
        pq.write_table(t.take(keep), seq)
        print(f"dropped {len(drop)} episodes from training: {[d[:8] for d in drop]}", flush=True)
    print("lost-mask check done", flush=True)


if __name__ == "__main__":
    main()
