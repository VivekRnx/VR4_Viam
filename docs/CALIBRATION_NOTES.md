# Workcell calibration

The committed configuration records the original demonstration workcell. It is example data and must be measured again before running on another station.

| File | Calibrate |
| --- | --- |
| `config/poses.yaml` | Six joint angles in degrees for home and inspection |
| `config/placement.json` | Box dimensions, frame conventions, object slots, approach/release heights, flap geometry |
| `config/box.yaml` | Overview image calibration and box/flap detection thresholds |
| `config/home_calib.yaml` | Home-view pixel-to-table mapping |
| `config/mission.yaml` | Gripper feedback endpoints, motion budgets, tolerances, and closure assumptions |
| `config/taught/` | Station-specific recorded flap trajectories |

`python -m orchestrator save-pose home` and `save-pose inspect` record the current joints without moving the arm. Jog the arm through your normal supervised robot controls first. Confirm that the held object is close to and visible in the overview camera at inspection.

Use `tools/calib_record.py` and `tools/calib_from_demos.py` for calibration recordings and fitting. Measurements and camera frames belong in ignored local data directories. Check coordinate frames, units, reachability, and collision geometry before supervised motion; a successful offline test does not validate physical calibration.
