# VR4: Teach it by showing

**A robot packing assistant that combines learned manipulation with language and vision.**

Built for the **Edge of Intelligence hackathon (Viam x Intel, November 2026)**. VR4 turns instructions such as "place the ball and the cap" into a sequence of learned pickups, visual inspections, and controlled placements. A local dashboard exposes the mission state, camera feeds, decisions, and abort controls.

## See it work

https://github.com/user-attachments/assets/a2382439-332a-4946-97db-511aa8bfccf1

The full demo plays above. [Download the original recording](Viam.mp4) for the full-resolution video.

## What it does

- **Understands packing requests.** Selects objects from a configured catalog: soft ball, cap, T-shirt, charger box, and pouch.
- **Runs learned skills.** Connects object-specific ACT / SmolVLA policies to Viam controllers through an explicit skills registry.
- **Checks the result.** Uses Claude vision to observe the scene and check whether the requested object is visible at the inspection pose, with bounded retries.
- **Places and closes.** Moves each object to its assigned box slot and supports a separate flap-closing routine.
- **Makes execution visible.** Streams stages, camera snapshots, model decisions, and events to a FastAPI dashboard. Optional local speech adds voice input and narration.
- **Runs offline.** A fake station and demo brain let you explore the workflow without robot hardware or API credentials.

## How it works

```text
Typed / spoken instruction
          |
          v
  Order interpretation --> Readiness checks
                                  |
                                  v
                       StageAgent mission runner
                                  |
              Observe -> Pick -> Inspect -> Place
                          |          |        |
                     Viam policy   Claude   Assigned
                     controller    vision   box slot
                                  |
                       Optional flap closing
                                  |
                          Return home + log
```

The CLI and dashboard use the same mission runner. The model helps interpret requests and images; the Python agents own motion sequencing, retry budgets, release conditions, and abort handling.

## Quick start: offline demo

Use **Python 3.11 or 3.12**. Run these commands from the repository root.

**Windows / PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m orchestrator.dashboard --dry-run
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m orchestrator.dashboard --dry-run
```

Open **http://127.0.0.1:8770**, enter `place the ball and the cap`, and select **Run**. Demo mode uses sample camera images and simulated mission responses; it makes no robot or model API calls.

To try the CLI:

```bash
python -m orchestrator --dry-run pack "place the ball and the cap"
python -m orchestrator --dry-run readiness
python -m orchestrator skills
```

On Windows, `scripts\dashboard.ps1 -DryRun` also launches the offline dashboard and opens the browser. The double-click launcher, `run-dashboard.cmd`, starts **live mode**.

## Connect your own robot

The reference setup uses an **xArm6**, gripper, wrist camera, overview camera, and Viam policy/controller services. Trained weights, datasets, and machine credentials are supplied separately.

1. Copy `.env.example` to `.env` and fill in `VIAM_MACHINE_ADDRESS`, `VIAM_API_KEY_ID`, `VIAM_API_KEY`, and `ANTHROPIC_API_KEY`. Optionally set `BRAIN_MODEL` and `FAST_MODEL` to model IDs available to your account.
2. Configure your Viam resources and deployed policy/controller names in [config/skills.yaml](config/skills.yaml). [This configuration fragment](config/viam/policy-and-controller.json) illustrates a policy/controller binding; replace its placeholders.
3. Calibrate [poses](config/poses.yaml), [placement geometry](config/placement.json), [mission settings](config/mission.yaml), and [box detection](config/box.yaml) for your workcell. Included values are examples from the original setup, not portable robot calibration. Re-teach flap trajectories for your station.
4. Check the deployment before running a mission:

   ```bash
   python -m orchestrator readiness "place the ball and the cap"
   ```

5. With a trained operator at the physical emergency stop, start the live dashboard:

   ```bash
   python -m orchestrator.dashboard
   ```

The dashboard binds to localhost. Live mode can move hardware. **Abort**, **Escape**, and **Ctrl-C** request software stops; the physical emergency stop remains essential. Vision inspection checks near-camera object visibility, not a certified secure grasp. A completed lid routine reports execution completion, not visual proof that the box is closed.

## Useful commands

| Command | Purpose |
| --- | --- |
| `python -m orchestrator readiness` | Inspect bindings, policies, cameras, poses, and placement slots without motion |
| `python -m orchestrator snap overview-cam` | Save a camera snapshot |
| `python -m orchestrator save-pose inspect` | Record current joints without moving the arm |
| `python -m orchestrator pack "place the ball"` | Run a live packing mission |
| `python -m orchestrator close-lid` | Run the live flap-closing routine |
| `python -m orchestrator --help` | List commands and options |

Dashboard requests also support `close the box` and `inspect the cap and place it in the box`. Inspection-and-placement skips pickup for an object already held. `pack the ball` requests placement followed by closure; `place the ball` requests placement alone.

## Optional local voice

Install the additional dependencies:

```bash
python -m pip install -r requirements-speech.txt
```

Provide the models locally:

```text
models/
  stt/nemo-parakeet-tdt-0.6b-v2/    # ONNX speech-recognition model
  voice/kokoro-v1.0.int8.onnx
  voice/voices-v1.0.bin
```

Enable voice in the dashboard and allow microphone access. Say "Hey robot" followed by a task, review the transcript, then select **Done** to submit. Speech recognition and synthesis run locally; live language interpretation and vision use the configured Claude API. Typed commands work without speech models.

## Repository map

| Path | Contents |
| --- | --- |
| [orchestrator/](orchestrator/) | Mission runner, robot adapter, vision checks, placement, flap closing, and dashboard |
| [config/](config/) | Example skill bindings, poses, workcell geometry, and taught trajectories |
| [tools/](tools/) | Dataset export, segmentation, calibration, and training utilities |
| [physical-ai-studio/](physical-ai-studio/) | Training implementation used by the local wrappers |
| [scripts/](scripts/) | Setup, dashboard launcher, and training helpers |
| [tests/](tests/) | Offline regression tests and camera fixtures |
| [docs/](docs/) | Policy workflow, training notes, and calibration guidance |
| `runs/` | Local logs and snapshots; contents excluded from Git |

The standalone simulator, generated planning results, model weights, datasets, and duplicate vendor source are excluded. Small camera fixtures remain because the offline demo and tests use them. `Viam.mp4` is the intentional video exception.

## Development

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q -p no:cacheprovider --basetemp runs/pytest-local
node tests/test_interaction_client.cjs
```

The Python suite uses fake stations and brains. The Node check exercises browser interaction logic with synthetic audio and DOM objects; it requires Node.js. Neither check needs a live robot. See the [policy guide](docs/POLICY_TEAM.md), [training notes](docs/TRAINING_PLAN.md), and [calibration notes](docs/CALIBRATION_NOTES.md) for extension points.

Keep credentials in `.env`, keep recordings and training outputs in ignored directories, and check the staged diff before sharing changes.
