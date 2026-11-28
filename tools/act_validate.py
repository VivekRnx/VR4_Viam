"""Validation run: does the policy overfit, and how many epochs should the real run train?

    .venv-act\\Scripts\\python.exe tools/act_validate.py <round dir> [--epochs 80] [--val 0.2] [--every 10]
        [--policy act] [--chunk-size 30] [--n-action-steps 10] [--batch-size 8] [--image-size 224]

<round dir> is a finished or partly finished train_round folder (export already masked), e.g.
datasets/train/vr4-act-cap-v1. Viam's training script runs unchanged, except:
  - a fixed random 20% of the episodes is held out (val_split, seed 0) and never trained on;
  - after every epoch, the loss on those held-out episodes is computed (val/loss and val/l1);
  - every --every epochs, and at the best val/l1, a checkpoint is saved to <round dir>/val/checkpoints.
Outputs in <round dir>/val/: metrics.csv (epoch, train loss, val loss, val L1), curve.png, checkpoints/,
and a model export of the last epoch (not for the robot: it saw only 80% of the data).

How to read it: train loss keeps falling. When val L1 bottoms out and starts rising, the policy is
memorising the training demos. The real run should train on ALL episodes for about that many epochs
(train_round.py --epochs N).
"""
from __future__ import annotations

import argparse
import csv
import os
import runpy
import shutil
import sys
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(os.getenv("PHYSICAL_AI_STUDIO_SOURCE", str(Path(__file__).resolve().parent.parent / "physical-ai-studio")))
_Usage = namedtuple("usage", "total used free")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("round_dir", type=Path)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--val", type=float, default=0.2, help="fraction of episodes held out")
    ap.add_argument("--every", type=int, default=10, help="checkpoint every N epochs")
    ap.add_argument("--policy", default="act")
    ap.add_argument("--chunk-size", type=int, default=30)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=224)
    a = ap.parse_args()

    work = a.round_dir.resolve()
    out = work / "val"
    ckpt_dir = out / "checkpoints"
    if out.exists():
        shutil.rmtree(out)
    ckpt_dir.mkdir(parents=True)

    import lightning.pytorch as pl
    import physicalai.data
    import physicalai.train
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from physicalai.policies.act.policy import ACT

    # 1) hold out episodes: inject val_split into the data module the script builds
    DM = physicalai.data.LeRobotDataModule

    class ValDataModule(DM):
        def __init__(self, *args, **kw):
            kw.setdefault("val_split", a.val)
            kw.setdefault("val_split_seed", 0)
            super().__init__(*args, **kw)

    physicalai.data.LeRobotDataModule = ValDataModule

    # 2) also log the pure action error (L1) on the held-out episodes, not only L1 + KL
    orig_val = ACT.compute_val_loss

    def compute_val_loss(self, batch):
        loss, d = orig_val(self, batch)
        if "l1_loss" in d:
            self.log("val/l1", d["l1_loss"], on_step=False, on_epoch=True, sync_dist=True)
        return loss, d

    ACT.compute_val_loss = compute_val_loss

    # 3) per-epoch metrics CSV + checkpoints
    rows: list[dict] = []

    class EpochLog(Callback):
        def __init__(self):
            self.losses: list[float] = []

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            v = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if v is not None:
                self.losses.append(float(v))

        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            m = trainer.callback_metrics
            row = {"epoch": trainer.current_epoch + 1,
                   "train_loss": round(sum(self.losses) / max(1, len(self.losses)), 4),
                   "val_loss": round(float(m["val/loss"]), 4) if "val/loss" in m else "",
                   "val_l1": round(float(m["val/l1"]), 4) if "val/l1" in m else ""}
            self.losses = []
            rows.append(row)
            with open(out / "metrics.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(rows)
            print(f"VAL epoch {row['epoch']:3d}  train {row['train_loss']:.4f}  val {row['val_loss']}  "
                  f"val_l1 {row['val_l1']}", flush=True)

    T = physicalai.train.Trainer

    class ValTrainer(T):
        def __init__(self, *args, callbacks=None, **kw):
            callbacks = list(callbacks or []) + [
                EpochLog(),
                ModelCheckpoint(dirpath=ckpt_dir, filename="epoch{epoch:03d}", auto_insert_metric_name=False,
                                every_n_epochs=a.every, save_top_k=-1),
                ModelCheckpoint(dirpath=ckpt_dir, filename="best-epoch{epoch:03d}-l1{val/l1:.4f}",
                                auto_insert_metric_name=False, monitor="val/l1", mode="min", save_top_k=1),
            ]
            kw["check_val_every_n_epoch"] = 1
            kw["num_sanity_val_steps"] = 0
            super().__init__(*args, callbacks=callbacks, **kw)

    physicalai.train.Trainer = ValTrainer

    # 4) Windows: no /dev/shm (see act_train_local.py). Default: load data in the main process -
    # validation re-spawns loader workers every epoch, and each one loads torch again (ran out of the
    # Windows paging file while SAM 3 was running). ACT_WORKERS=1 for parallel loading.
    shm = (8 << 30) if os.getenv("ACT_WORKERS", "0") not in ("0", "") else (64 << 20)
    real = shutil.disk_usage
    shutil.disk_usage = lambda p: _Usage(shm, 0, shm) if str(p).replace("\\", "/") == "/dev/shm" else real(p)

    sys.path.insert(0, str(SCRIPT_DIR))
    sys.argv = ["model.training",
                "--binary_data_file", str(work / "binary_data.parquet"),
                "--tabular_data_file", str(work / "tabular_data.parquet"),
                "--sequences_file", str(work / "sequences.parquet"),
                "--model_output_directory", str(out / "model"),
                f"--policy={a.policy}", "--arm=arm", "--grippers=gripper", "--gripper_key=pos", "--cameras=cam",
                "--fps=10", f"--image_size={a.image_size}", f"--max_epochs={a.epochs}",
                f"--batch_size={a.batch_size}", "--devices=1", f"--n_action_steps={a.n_action_steps}"]
    if a.policy == "act":
        sys.argv.append(f"--chunk_size={a.chunk_size}")
    try:
        runpy.run_module("model.training", run_name="__main__", alter_sys=True)
    finally:
        plot(out, rows)


def plot(out: Path, rows: list[dict]) -> None:
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep, [r["train_loss"] for r in rows], label="train loss (L1 + KL)")
    if rows[0]["val_loss"] != "":
        ax.plot(ep, [r["val_loss"] for r in rows], label="held-out loss (L1 + KL)")
    if rows[0]["val_l1"] != "":
        l1 = [r["val_l1"] for r in rows]
        ax.plot(ep, l1, label="held-out action error (L1)", linewidth=2.5)
        best = min(range(len(l1)), key=l1.__getitem__)
        ax.axvline(ep[best], color="grey", linestyle="--")
        ax.annotate(f"best held-out L1 at epoch {ep[best]}", (ep[best], l1[best]),
                    textcoords="offset points", xytext=(8, 20))
    ax.set_xlabel("epoch")
    ax.set_yscale("log")
    ax.set_title(out.parent.name)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=110)
    print(f"curve: {out / 'curve.png'}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
