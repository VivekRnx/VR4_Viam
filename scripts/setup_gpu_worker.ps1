# One-time setup of a Windows GPU PC as a training worker (SAM 3 masking + local ACT training).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_worker.ps1
#
# Creates, inside the repo (all git-ignored):
#   .venv-sam3   CUDA PyTorch + Transformers 5.20.2 + OpenCV   (tools\sam3_video_episode.py)
#   .venv-act    CUDA PyTorch + physicalai 0.3.0 + physicalai-train 0.3.0 + viam-sequence-to-lerobot
#   .venv        repo tools (orchestrator, export_masking)
#   .tools\viam.exe                Viam CLI (then run: .tools\viam.exe login)
# The SAM 3 weights (3.4 GB, gated on Hugging Face) go in models\sam3 - copied from a teammate over
# the LAN:  python tools\lan_recv.py models\sam3   (then they run tools\lan_send.py to your IP)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$TorchIndex = "https://download.pytorch.org/whl/cu128"

function NewVenv($name) {
    if (-not (Test-Path "$name\Scripts\python.exe")) { python -m venv $name }
    & "$name\Scripts\python.exe" -m pip install -q --upgrade pip
}

Write-Host "== .venv (repo tools)"
NewVenv ".venv"
& .venv\Scripts\python.exe -m pip install -q -r requirements.txt pyarrow tzdata

Write-Host "== .venv-sam3 (SAM 3 masking)"
NewVenv ".venv-sam3"
& .venv-sam3\Scripts\python.exe -m pip install -q torch torchvision --index-url $TorchIndex
& .venv-sam3\Scripts\python.exe -m pip install -q "transformers==5.20.2" opencv-python-headless numpy pillow pyyaml accelerate

Write-Host "== .venv-act (ACT training, Viam's physical-ai-studio script)"
NewVenv ".venv-act"
& .venv-act\Scripts\python.exe -m pip install -q torch torchvision --index-url $TorchIndex
& .venv-act\Scripts\python.exe -m pip install -q "physicalai==0.3.0" "physicalai-train==0.3.0" `
    "git+https://github.com/viam-labs/viam-sequence-to-lerobot" pyarrow tzdata
# Windows: torchcodec needs separate FFmpeg DLLs and fails to load; without it LeRobot decodes video
# with PyAV (FFmpeg bundled), which works.
& .venv-act\Scripts\python.exe -m pip uninstall -y -q torchcodec

Write-Host "== Viam CLI"
New-Item -ItemType Directory -Force .tools | Out-Null
if (-not (Test-Path .tools\viam.exe)) {
    Invoke-WebRequest -Uri "https://storage.googleapis.com/packages.viam.com/apps/viam-cli/viam-cli-stable-windows-amd64.exe" -OutFile .tools\viam.exe
}
if (-not (Test-Path ".tools\train_script\9\src\physical-ai-studio\model\training.py")) {
    Write-Host "   (after login) fetching Viam's training script..."
}

Write-Host "== checks"
& .venv-sam3\Scripts\python.exe -c "import torch, transformers; print('sam3 env: torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', '| transformers', transformers.__version__)"
& .venv-act\Scripts\python.exe -c "import torch, physicalai, lerobot, viam_sequence_to_lerobot; print('act env: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
Write-Host ""
Write-Host "Next:"
Write-Host "  1. .tools\viam.exe login"
Write-Host "  2. .tools\viam.exe packages export --org-id <training-script-org-id> --name physical-ai-studio --version 9 --type unspecified --destination .tools\train_script"
Write-Host "     then extract: tar xzf .tools\train_script\9\physical-ai-studio.tar.gz -C .tools\train_script\9\src  (mkdir src first)"
Write-Host "  3. SAM 3 weights:  .venv\Scripts\python.exe tools\lan_recv.py models\sam3   (teammate sends them)"
Write-Host "  4. A round:  .venv\Scripts\python.exe tools\train_round.py --dataset-id <id> --name vr4-act-<object> --version <n>"
