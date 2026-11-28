# Training notes

Training is optional and separate from the offline dashboard. Supply your own demonstrations, model weights, GPU environment, and Viam access. Large outputs stay in ignored `datasets/`, `models/`, and `checkpoints/` directories.

## Local workflow

The Windows helper `scripts/setup_gpu_worker.ps1` prepares separate ACT and SAM 3 environments. Review its dependencies before running it. The normal application requirements do not install the GPU training stack.

```bash
python tools/train_round.py --dataset-id <dataset-id> --name my-act-ball --version 1 --no-upload
python tools/train_round.py --policy smolvla --dataset-id <dataset-id> --name my-smolvla --version 1 --no-upload
```

Each round exports sequence data, prepares episodes, optionally masks images with SAM 3, normalizes gripper state, and trains a model. Omit `--no-upload` only when you intend to publish the model package to your configured organization.

Set `VIAM_ORG_ID` in `.env` or the process environment before uploading. Set `VIAM_PART_ID` for `tools/fetch_episode.py`. Override `SAM3_PYTHON` and `SAM3_MODEL` for your local segmentation environment and weights. Training wrappers use the single source copy in `physical-ai-studio/`; `PHYSICAL_AI_STUDIO_SOURCE` can point to another compatible source directory.

Use `--val-split` to hold out episodes and `--resume` to continue from a checkpoint. Split by episode, rather than adjacent frames, to avoid leaking nearly identical observations into validation.

## Remote training

`scripts/train.sh <act|smolvla|pi05> <dataset-id> <model-name> <new-version>` submits a registry training job through the authenticated Viam CLI. Export these settings in the shell first (the shell script does not read `.env`):

- `VIAM_ORG_ID`: destination organization.
- `VIAM_TRAINING_SCRIPT`: authorized registry training script, in `org-id:script-name` form.
- `VIAM_TRAINING_CONTAINER_ID`: your training container.

Review the pinned script version and arguments for your deployment. Use a new model version for each upload. Keep task labels, normalized gripper values, camera keys, image size, and frame rate aligned with the controller configuration.
