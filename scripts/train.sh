#!/usr/bin/env bash
# Submit an ACT / SmolVLA / pi0.5 training job (Track 1 reference-sheet command).
#
# Usage:
#   scripts/train.sh <act|smolvla|pi05> <dataset-id> <model-name> <model-version>
# Example (first job, on the kit dataset):
#   scripts/train.sh act <dataset-id> vr4-act 1
#
# Needs the Viam CLI logged in:  viam login
# Every --model-version must be NEW. Retrain = bump the version.
set -euo pipefail

if [[ $# -lt 4 ]]; then
  sed -n '2,10p' "$0"; exit 1
fi

POLICY="$1"; DATASET_ID="$2"; MODEL_NAME="$3"; MODEL_VERSION="$4"
EXTRA_ARGS="${EXTRA_ARGS:-}"   # e.g. EXTRA_ARGS=",n_action_steps=20" (leading comma)

ORG_ID="${VIAM_ORG_ID:?Set VIAM_ORG_ID}"
SCRIPT="${VIAM_TRAINING_SCRIPT:?Set VIAM_TRAINING_SCRIPT to org-id:script-name}"
SCRIPT_VERSION=9
CONTAINER_ID="${VIAM_TRAINING_CONTAINER_ID:?Set VIAM_TRAINING_CONTAINER_ID}"

case "$POLICY" in act|smolvla|pi05) ;; *) echo "policy must be act, smolvla or pi05"; exit 1;; esac

set -x
viam train submit custom from-registry \
  --org-id="$ORG_ID" \
  --dataset-id="$DATASET_ID" \
  --model-name="$MODEL_NAME" --model-version="$MODEL_VERSION" \
  --script-name="$SCRIPT" --version="$SCRIPT_VERSION" \
  --container-id="$CONTAINER_ID" \
  --args=policy="$POLICY",arm=arm,grippers=gripper,gripper_key=pos,gripper_open=840,cameras="'overview-cam cam'",fps=10,image_size=224${EXTRA_ARGS}
set +x

echo
echo "Follow progress with:  viam train logs --job-id=<id printed above>"
echo "Then: bump the package version in the machine config to $MODEL_VERSION, and update config/skills.yaml."
