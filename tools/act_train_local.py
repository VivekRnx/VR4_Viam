"""Run Viam's physical-ai-studio training script unchanged on Windows (or any machine without /dev/shm).

    <.venv-act python> tools/act_train_local.py <same arguments as `python -m model.training`>
        [--val_split 0.12] [--checkpoint_dir DIR] [--resume]

Everything below is applied from outside; Viam's code runs as published:

* /dev/shm: the script sizes its DataLoader workers from /dev/shm (Docker's shared memory) - a
  Linux-only path, so on Windows shutil.disk_usage("/dev/shm") raises. Here that one call reports a
  small /dev/shm (num_workers=0, always safe) or, with ACT_WORKERS=1, a big one (parallel decoding).
* Symlinks: the script links Parquet files into its temp dir. Windows refuses symlinks without admin
  rights or Developer Mode (WinError 1314), so a refused link becomes a file copy.
* --val_split F: hold out that fraction of EPISODES (at least 1, fixed seed) and log val/loss after
  every epoch (physicalai's eval-loss validation). 0 = train on every episode, no validation.
* --checkpoint_dir DIR: Lightning checkpoints go to DIR instead of the script's temp dir (deleted at
  the end): last.ckpt every epoch, plus the 2 lowest-val/loss epochs when validating.
* --resume: continue from DIR/last.ckpt (same data and arguments) after a crash.
The exported model is always the LAST epoch, as in Viam's script; the best checkpoints are kept
alongside for comparison.
"""
from __future__ import annotations

import logging
import os
import pathlib
import runpy
import shutil
import sys
from collections import namedtuple
from pathlib import Path

SCRIPT_DIR = Path(os.getenv("PHYSICAL_AI_STUDIO_SOURCE", str(Path(__file__).resolve().parent.parent / "physical-ai-studio")))
log = logging.getLogger("physical-ai-studio")

_real_disk_usage = shutil.disk_usage
_Usage = namedtuple("usage", "total used free")
_BIG_SHM = os.getenv("ACT_WORKERS", "0") not in ("0", "")


def _disk_usage(path):
    if str(path).replace("\\", "/") == "/dev/shm":
        size = (8 << 30) if _BIG_SHM else (64 << 20)
        return _Usage(size, 0, size)
    return _real_disk_usage(path)


_real_symlink_to = pathlib.Path.symlink_to


def _symlink_or_copy(self, target, target_is_directory=False):
    try:
        _real_symlink_to(self, target, target_is_directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:  # 1314 = symlink privilege not held
            raise
        (shutil.copytree if Path(target).is_dir() else shutil.copyfile)(target, self)


def _pop_own_args(argv: list[str]) -> tuple[list[str], float, Path | None, bool]:
    """Take this wrapper's flags out of argv; Viam's parser rejects unknown ones."""
    val_split, ckpt_dir, resume, rest = 0.0, None, False, []
    it = iter(argv)
    for arg in it:
        name, eq, value = arg.partition("=")
        if name in ("--val_split", "--checkpoint_dir"):
            value = value if eq else next(it)
            if name == "--val_split":
                val_split = float(value)
            else:
                ckpt_dir = Path(value)
        elif arg == "--resume":
            resume = True
        else:
            rest.append(arg)
    return rest, val_split, ckpt_dir, resume


def _install_training_hooks(val_split: float, ckpt_dir: Path | None, resume: bool) -> None:
    import physicalai.data
    import physicalai.train
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint

    base_dm, base_trainer = physicalai.data.LeRobotDataModule, physicalai.train.Trainer

    class DataModule(base_dm):
        def __init__(self, *args, **kwargs):
            if val_split > 0:
                kwargs.setdefault("val_split", val_split)
                kwargs.setdefault("val_split_seed", 0)
            super().__init__(*args, **kwargs)

    class ValReport(Callback):
        """One log line per validation pass, with the best so far."""

        best = None

        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking or not trainer.is_global_zero:
                return
            val = trainer.callback_metrics.get("val/loss")
            if val is None:
                return
            val = float(val)
            mark = ""
            if self.best is None or val < self.best[1]:
                self.best, mark = (trainer.current_epoch, val), "  <- best"
            log.info("Epoch %d validation: val/loss %.4f (best %.4f at epoch %d)%s",
                     trainer.current_epoch, val, self.best[1], self.best[0], mark)

    class Trainer(base_trainer):
        def __init__(self, *args, **kwargs):
            callbacks = list(kwargs.pop("callbacks", None) or [])
            if ckpt_dir is not None:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if val_split > 0:
                    callbacks.append(ModelCheckpoint(
                        dirpath=ckpt_dir, monitor="val/loss", mode="min", save_top_k=2, save_last=True,
                        filename="epoch{epoch:02d}-val{val/loss:.4f}", auto_insert_metric_name=False))
                else:
                    callbacks.append(ModelCheckpoint(dirpath=ckpt_dir, save_top_k=0, save_last=True))
            if val_split > 0:
                callbacks.append(ValReport())
                kwargs.setdefault("check_val_every_n_epoch", 1)
            super().__init__(*args, callbacks=callbacks, **kwargs)

        def fit(self, *args, **kwargs):
            last = ckpt_dir / "last.ckpt" if ckpt_dir else None
            if resume and last and last.exists():
                log.info("Resuming from %s", last)
                kwargs.setdefault("ckpt_path", str(last))
            elif resume:
                log.warning("--resume: no last.ckpt in %s, starting from scratch", ckpt_dir)
            return super().fit(*args, **kwargs)

    physicalai.data.LeRobotDataModule = DataModule
    physicalai.train.Trainer = Trainer


def _add_checkpoint_exports() -> None:
    """CKPT_EVERY=N, CKPT_DIR=<dir>: every N epochs, export the policy being trained (Viam's own
    policy.export, OpenVINO) to <dir>/epochNNN/, then keep training. Gives runnable checkpoints."""
    every = int(os.getenv("CKPT_EVERY", "0") or 0)
    ckpt_dir = os.getenv("CKPT_DIR")
    if every <= 0 or not ckpt_dir:
        return
    import physicalai.train
    from lightning.pytorch.callbacks import Callback

    class ExportEvery(Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch + 1
            if epoch % every or epoch >= trainer.max_epochs or not trainer.is_global_zero:
                return
            out = Path(ckpt_dir) / f"epoch{epoch:03d}"
            was_training = pl_module.training
            try:
                pl_module.export(out, backend="openvino")
                print(f"CHECKPOINT exported epoch {epoch} -> {out}", flush=True)
            except Exception as e:  # never kill the run over a checkpoint
                print(f"CHECKPOINT export failed at epoch {epoch}: {e}", flush=True)
            finally:
                pl_module.train(was_training)

    base = physicalai.train.Trainer

    class TrainerWithCheckpoints(base):
        def __init__(self, *args, callbacks=None, **kw):
            super().__init__(*args, callbacks=list(callbacks or []) + [ExportEvery()], **kw)

    physicalai.train.Trainer = TrainerWithCheckpoints


if __name__ == "__main__":
    argv, val_split, ckpt_dir, resume = _pop_own_args(sys.argv[1:])
    # Before physicalai/lightning are imported: they add root log handlers, which turns the script's
    # own logging.basicConfig into a no-op and hides its INFO lines (epoch losses, validation).
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    shutil.disk_usage = _disk_usage
    pathlib.Path.symlink_to = _symlink_or_copy
    _install_training_hooks(val_split, ckpt_dir, resume)
    _add_checkpoint_exports()   # after: subclasses the Trainer the hooks installed, so both apply
    sys.path.insert(0, str(SCRIPT_DIR))
    sys.argv = ["model.training", *argv]
    runpy.run_module("model.training", run_name="__main__", alter_sys=True)
