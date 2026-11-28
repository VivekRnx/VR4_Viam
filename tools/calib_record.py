"""Record a calibration stream from the station (read-only): wrist colour + depth + arm joints + gripper.

    python tools/calib_record.py [minutes=15] [period_s=1.0]
-> datasets/calib_stream/<HHMMSS>/{NNNN_color.jpg, NNNN_depth.dep, log.jsonl}
Used for camera-to-flange (hand-eye) calibration: the camera moves over a still table, depth +
forward kinematics constrain where the camera sits on the wrist.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchestrator.config import Settings  # noqa: E402
from orchestrator.station import VLAStation  # noqa: E402


async def main(minutes: float, period: float) -> None:
    from viam.components.arm import Arm
    from viam.components.camera import Camera
    from viam.components.gripper import Gripper
    out = Path("datasets/calib_stream") / time.strftime("%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    st = VLAStation(Settings())
    await st.connect()
    cam, arm, grip = st._client(Camera, "cam"), st._client(Arm, "arm"), st._client(Gripper, "gripper")
    t_end, n = time.time() + minutes * 60, 0
    with open(out / "log.jsonl", "a") as log:
        while time.time() < t_end:
            t0 = time.time()
            try:
                (imgs, _), joints, g = await asyncio.gather(cam.get_images(), arm.get_joint_positions(),
                                                            grip.do_command({"get": True}))
                for i in imgs:
                    ext = "dep" if "dep" in str(i.mime_type) else "jpg"
                    (out / f"{n:04d}_{'depth' if ext == 'dep' else 'color'}.{ext}").write_bytes(i.data)
                log.write(json.dumps({"i": n, "t": t0, "joints": list(joints.values), "gripper": g.get("pos")}) + "\n")
                log.flush()
                n += 1
            except Exception as e:  # keep going through link hiccups
                print("err", e, flush=True)
            await asyncio.sleep(max(0.0, period - (time.time() - t0)))
    await st.robot.close()
    print(f"recorded {n} samples -> {out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else 15, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0))
