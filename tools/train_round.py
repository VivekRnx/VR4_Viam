"""One training round, locally on this laptop's GPU, on the MASKED view.

    python tools/train_round.py --dataset-id <viam sequence dataset> --name vr4-act-ball --version 1 \
        [--epochs 30] [--batch-size 8] [--image-size 224] [--chunk-size 30] [--n-action-steps 10] [--no-upload]

Steps (each skipped if already done, so a failed round can just be re-run):
  1. export   `viam dataset export` -> datasets/train/<name>-v<version>/          (Parquet + images)
  2. prepare  tools/export_masking.py prepare  (episodes per sequence, gripper opening per frame)
  3. mask     tools/sam3_video_episode.py on every episode (SAM 3 video tracking, RTX 5080)
  4. apply    masked frames written over the export's images (originals -> binary_data_raw/)
  5. train    Viam's own training script (physical-ai-studio v9) with physicalai 0.3.0, locally
  6. upload   the output folder as an ml_model package in the hackathons org
Then it prints the packages/policy config to point the station at the new version.

ACT ignores the task text, so one dataset = one object = one policy (the script warns otherwise).

SmolVLA (--policy smolvla) is conditioned on the task text ("pick up ball", ...), so ONE dataset with
every object's demos trains one policy for all of them (16 GB GPU recommended; it downloads
lerobot/smolvla_base once):
    python tools/train_round.py --policy smolvla --dataset-id <all objects> --name vr4-smolvla --version 1
Masking still picks each episode's own target from its task tag - leave out sequences with two tasks.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIAM = ROOT / ".tools" / "viam.exe"
VENV = ROOT / ".venv" / "Scripts" / "python.exe"
ACT_PY = ROOT / ".venv-act" / "Scripts" / "python.exe"
import os  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
ORG = os.getenv("VIAM_ORG_ID", "")

# Optional local SAM 3 environment and training-source override.
SAM3_PY = Path(os.getenv("SAM3_PYTHON", str(ROOT / ".venv-sam3" / "Scripts" / "python.exe")))
TRAIN_SRC = Path(os.getenv("PHYSICAL_AI_STUDIO_SOURCE", str(ROOT / "physical-ai-studio")))

# The vla controller feeds the policy the gripper as a NORMALIZED value, 0 = fully open .. 1 = closed:
#   v = (open - pos) / (open - closed), clamped to 0..1   (vla/controller/gripper.py, DoCommandGripper)
# and maps the policy's gripper output back the same way. Viam's v9 training script stores the raw
# DoCommand value (0..~850), so without this step the policy sees a gripper state it never trained on.
# Keep these equal to the controller config's gripper.open_value / closed_value.
GRIPPER_OPEN, GRIPPER_CLOSED = 840.0, 2.0


def normalize_gripper(work: Path) -> None:
    import json
    import shutil as sh

    import pyarrow as pa
    import pyarrow.parquet as pq
    src = work / "tabular_data.parquet"
    raw = work / "tabular_data_raw.parquet"
    if raw.exists():
        return  # already done
    sh.copy2(src, raw)
    t = pq.read_table(raw)
    rows = t.to_pylist()
    n = 0
    for r in rows:
        if r["component_name"] == "gripper" and r["method_name"] == "DoCommand":
            p = json.loads(r["payload"])
            pos = float(p["docommand_output"]["pos"])
            v = (GRIPPER_OPEN - pos) / (GRIPPER_OPEN - GRIPPER_CLOSED)
            p["docommand_output"]["pos"] = min(1.0, max(0.0, v))
            r["payload"] = json.dumps(p)
            n += 1
    pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), src)
    print(f"gripper normalized in {n} rows (0 = open .. 1 = closed), raw kept in {raw.name}", flush=True)


def run(cmd: list, cwd: Path | None = None, env: dict | None = None) -> None:
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    t = time.perf_counter()
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, env={**os.environ, **(env or {})})
    print(f"  ({time.perf_counter() - t:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-id", required=True)
    ap.add_argument("--name", required=True, help="model package name, e.g. vr4-act-ball")
    ap.add_argument("--version", required=True, help="new package version (must not exist yet)")
    ap.add_argument("--policy", choices=["act", "smolvla"], default="act")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--chunk-size", type=int, default=30, help="ACT only (SmolVLA's comes from its checkpoint)")
    ap.add_argument("--num-steps", type=int, default=10, help="SmolVLA only: denoising steps per inference")
    ap.add_argument("--n-action-steps", type=int, default=10,
                    help="actions executed per inference before re-planning (team decision: 10 = 1 s at 10 fps)")
    ap.add_argument("--val-split", type=float, default=0.0,
                    help="fraction of episodes held out for val/loss after every epoch (at least 1); 0 = none")
    ap.add_argument("--resume", action="store_true", help="continue training from <work>/checkpoints/last.ckpt")
    ap.add_argument("--raw", action="store_true", help="train on the raw (unmasked) frames")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="also export a runnable OpenVINO checkpoint every N epochs to <round>/checkpoints/epochNNN "
                         "(not uploaded; the final model is)")
    ap.add_argument("--reuse-masks", type=Path, nargs="*", default=None,
                    help="earlier round folder (e.g. datasets/train/vr4-act-cap-v2): copy its masks for episodes "
                         "that are in both, so only NEW demos go through SAM 3")
    a = ap.parse_args()

    if not a.no_upload and not ORG:
        ap.error("Set VIAM_ORG_ID before uploading (or use --no-upload)")
    t0 = time.perf_counter()
    work = ROOT / "datasets" / "train" / f"{a.name}-v{a.version}"
    work.mkdir(parents=True, exist_ok=True)

    if not (work / "binary_data.parquet").exists():                                   # 1 export
        run([VIAM, "dataset", "export", "--dataset-id", a.dataset_id, "--destination", work])
        for z in work.glob("*.zip"):
            import zipfile
            zipfile.ZipFile(z).extractall(work)
    if not a.raw:
        if not (work / "episodes").exists():                                          # 2 prepare
            run([VENV, ROOT / "tools" / "export_masking.py", "prepare", work])
        if a.reuse_masks:
            import shutil as sh
            reused = 0
            for ep in sorted((work / "episodes").iterdir()):
                for src in a.reuse_masks:
                    old = src / "episodes" / ep.name
                    if not (ep / "masks.json").exists() and (old / "masks.json").exists():
                        sh.copytree(old / "masked", ep / "masked", dirs_exist_ok=True)
                        sh.copy2(old / "masks.json", ep / "masks.json")
                        reused += 1
            print(f"reused masks for {reused} episodes from {a.reuse_masks}", flush=True)
        for ep in sorted((work / "episodes").iterdir()):                               # 3 mask
            if not (ep / "masks.json").exists():
                run([SAM3_PY, "-u", ROOT / "tools" / "sam3_video_episode.py", ep])
        run([VENV, ROOT / "tools" / "export_masking.py", "apply", work])               # 4 apply

    normalize_gripper(work)                                                            # 4b gripper units
    out = work / "model"                                                               # 5 train
    if not (out / "viam.json").exists():
        # tools/act_train_local.py runs Viam's script unchanged, minus its Linux-only /dev/shm check
        cmd = [ACT_PY, ROOT / "tools" / "act_train_local.py",
               "--binary_data_file", work / "binary_data.parquet",
               "--tabular_data_file", work / "tabular_data.parquet",
               "--sequences_file", work / "sequences.parquet",
               "--model_output_directory", out,
               f"--policy={a.policy}", "--arm=arm", "--grippers=gripper", "--gripper_key=pos", "--cameras=cam",
               "--fps=10", f"--image_size={a.image_size}", f"--max_epochs={a.epochs}",
               f"--batch_size={a.batch_size}", "--devices=1"]
        cmd.append(f"--chunk_size={a.chunk_size}" if a.policy == "act" else f"--num_steps={a.num_steps}")
        if a.n_action_steps:
            cmd.append(f"--n_action_steps={a.n_action_steps}")
        # Gripper already normalized in step 4b, so no --gripper_open here (that would scale it twice).
        # Wrapper flags (tools/act_train_local.py): checkpoints kept outside the script's temp dir
        cmd += ["--checkpoint_dir", work / "checkpoints"]
        if a.val_split > 0:
            cmd.append(f"--val_split={a.val_split}")
        if a.resume:
            cmd.append("--resume")
        if not (TRAIN_SRC / "model" / "training.py").exists():
            sys.exit(f"Viam's training script missing at {TRAIN_SRC} - see scripts/setup_gpu_worker.ps1 'Next' step 2")
        # Parallel data loading (benchmarked clean on Windows, ~10% faster). Batch stays 8: at equal epochs
        # batch 32 ends with ~1.6x the loss (4x fewer optimizer steps), so it is not faster to a good model.
        env = {"ACT_WORKERS": os.getenv("ACT_WORKERS", "1")}
        if a.ckpt_every:
            env |= {"CKPT_EVERY": str(a.ckpt_every), "CKPT_DIR": str(work / "checkpoints")}
        run(cmd, env=env)
    print(f"\ntrained: {out}  (round so far {time.perf_counter() - t0:.0f}s)")
    ck = work / "checkpoints"                       # make every checkpoint a complete Viam package folder
    if ck.exists() and (out / "viam.json").exists():
        import shutil as sh
        for d in sorted(p for p in ck.iterdir() if p.is_dir()):
            for f in ("viam.json", "manifest.json"):
                if not (d / f).exists() and (out / f).exists():
                    sh.copy2(out / f, d / f)
        print(f"checkpoints: {[d.name for d in sorted(ck.iterdir()) if d.is_dir()]} + final ({a.epochs} epochs) in {out}")

    if a.no_upload:
        return
    tgz = work / f"{a.name}-v{a.version}.tar.gz"                                       # 6 upload
    with tarfile.open(tgz, "w:gz") as tf:
        for p in out.rglob("*"):
            if p.is_file() and "tmp" not in p.relative_to(out).parts:
                tf.add(p, arcname=str(p.relative_to(out)))
    run([VIAM, "packages", "upload", "--org-id", ORG, "--name", a.name, "--version", a.version,
         "--type", "ml_model", "--model-framework", "unspecified", "--model-type", "robot_policy",
         "--path", tgz])
    print(f"\nDONE in {time.perf_counter() - t0:.0f}s. Point the station at it (CONFIGURE, JSON):\n"
          f'  packages: {{"name": "{a.name}", "package": "{ORG}/{a.name}", "type": "ml_model", '
          f'"version": "{a.version}"}}\n'
          f'  policy service: "model_path": "${{packages.ml_model.{a.name}}}"'
          + ("" if a.raw else "\n  controller cameras: {\"images\": \"cam-masked\"}  <- the policy was trained on masked frames"))


if __name__ == "__main__":
    main()
