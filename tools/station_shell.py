"""Run shell commands on the station through its Viam shell service (ViamShellDanger).

    python tools/station_shell.py "uname -a; free -h"
    python tools/station_shell.py --timeout 120 "long command"

Runs as root on the station. Prints combined output. For long jobs, start them with nohup and a
log file, then poll the log - the station's link drops now and then and takes the session with it.
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchestrator.config import Settings  # noqa: E402
from orchestrator.station import VLAStation  # noqa: E402

SHELL_SERVICE = "ViamShellDanger"
START = "__VR4_START__"
END = "__VR4_DONE__"
ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07")


async def run(commands: str, timeout: float = 60.0) -> str:
    from viam.gen.service.shell.v1.shell_grpc import ShellServiceStub
    from viam.gen.service.shell.v1.shell_pb2 import ShellRequest

    station = VLAStation(Settings())
    await station.connect()
    out = ""
    try:
        stub = ShellServiceStub(station.robot._channel)
        async with stub.Shell.open() as stream:
            # The terminal echoes what we send, so the markers are split in the command
            # ("__VR4_""DONE__") and only the real output contains them joined up.
            s, e = START.split("_S"), END.split("_D")
            script = (f"echo \"{s[0]}_\"\"S{s[1]}\"; {{ {commands.strip()}\n}} 2>&1; "
                      f"echo \"{e[0]}_\"\"D{e[1]}\"; exit\n")
            await stream.send_message(ShellRequest(name=SHELL_SERVICE, data_in=script))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while END not in out:
                left = deadline - loop.time()
                if left <= 0:
                    out += f"\n[timed out after {timeout:.0f}s]"
                    break
                try:
                    msg = await asyncio.wait_for(stream.recv_message(), timeout=left)
                except asyncio.TimeoutError:
                    continue
                if msg is None:
                    break
                out += msg.data_out + msg.data_err
                if msg.eof:
                    break
            try:
                await stream.end()
            except Exception:
                pass
    except Exception as e:
        if END not in out:
            out += f"\n[shell error: {type(e).__name__}: {e}]"
    finally:
        await station.close()
    out = ANSI.sub("", out).replace("\r", "")
    body = out.split(START, 1)[-1].split(END, 1)[0]
    return body.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("commands")
    p.add_argument("--timeout", type=float, default=60)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    print(asyncio.run(run(a.commands, a.timeout)))


if __name__ == "__main__":
    main()
