"""Copy files from this PC to the station through the Viam shell service. Resumable.

    python tools/station_copy.py <local file or dir> <remote dir>

Big files go over as 200 MB parts (<name>.partNNN). Parts already on the station with the right
size are skipped, so just re-run after a dropped connection. When all parts are there they are
joined and the SHA-256 is checked against the local file.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orchestrator.config import Settings  # noqa: E402
from orchestrator.station import VLAStation  # noqa: E402
from tools.station_shell import SHELL_SERVICE, run as shell  # noqa: E402

PART = 200 * 1024 * 1024
MSG = 1024 * 1024  # bytes per gRPC message (limit is 4 MB)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * MSG), b""):
            h.update(block)
    return h.hexdigest()


async def send(items: list[tuple[str, Path, int, int]], remote_dir: str) -> None:
    """items: (remote name, local path, offset, length). One stream, one file per item."""
    from viam.gen.service.shell.v1.shell_grpc import ShellServiceStub
    from viam.gen.service.shell.v1.shell_pb2 import (COPY_FILES_SOURCE_TYPE_MULTIPLE_FILES, CopyFilesToMachineRequest,
                                                     CopyFilesToMachineRequestMetadata, FileData)

    station = VLAStation(Settings())
    await station.connect()
    try:
        stub = ShellServiceStub(station.robot._channel)
        async with stub.CopyFilesToMachine.open() as stream:
            await stream.send_message(CopyFilesToMachineRequest(metadata=CopyFilesToMachineRequestMetadata(
                name=SHELL_SERVICE, source_type=COPY_FILES_SOURCE_TYPE_MULTIPLE_FILES, destination=remote_dir)))
            for name, path, offset, length in items:
                t0, sent = time.perf_counter(), 0
                with path.open("rb") as f:
                    f.seek(offset)
                    first = True
                    while sent < length:
                        chunk = f.read(min(MSG, length - sent))
                        fd = FileData(name=name, size=length, is_dir=False, data=chunk, eof=False) if first \
                            else FileData(data=chunk, eof=False)
                        await stream.send_message(CopyFilesToMachineRequest(file_data=fd))
                        sent += len(chunk)
                        first = False
                if first:  # empty file still needs its header
                    await stream.send_message(CopyFilesToMachineRequest(
                        file_data=FileData(name=name, size=0, is_dir=False, data=b"", eof=False)))
                await stream.send_message(CopyFilesToMachineRequest(file_data=FileData(data=b"", eof=True)))
                await stream.recv_message()  # ack after every file
                dt = time.perf_counter() - t0
                print(f"  {name}: {length / 1e6:.1f} MB in {dt:.1f}s ({length / 1e6 / max(dt, 1e-6):.1f} MB/s)",
                      flush=True)
            await stream.end()
    finally:
        await station.close()


async def remote_sizes(remote_dir: str) -> dict[str, int]:
    out = await shell(f"mkdir -p '{remote_dir}' && cd '{remote_dir}' && "
                      f"find . -maxdepth 1 -type f -printf '%f %s\\n'")
    sizes = {}
    for line in out.splitlines():
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit():
            sizes[parts[0]] = int(parts[1])
    return sizes


async def copy(local: Path, remote_dir: str) -> None:
    files = sorted(p for p in local.iterdir() if p.is_file()) if local.is_dir() else [local]
    have = await remote_sizes(remote_dir)
    for path in files:
        size = path.stat().st_size
        if have.get(path.name) == size:
            print(f"skip {path.name} (already there)")
            continue
        if size <= PART:
            print(f"copy {path.name}")
            await send([(path.name, path, 0, size)], remote_dir)
            continue
        # big file: parts, resumable
        n = (size + PART - 1) // PART
        print(f"copy {path.name} as {n} parts")
        for i in range(n):
            name, off = f"{path.name}.part{i:03d}", i * PART
            length = min(PART, size - off)
            if have.get(name) == length:
                print(f"  skip {name}")
                continue
            for attempt in range(1, 6):
                try:
                    await send([(name, path, off, length)], remote_dir)
                    break
                except Exception as e:
                    print(f"  {name} failed ({type(e).__name__}), retry {attempt}/5", flush=True)
                    await asyncio.sleep(3 * attempt)
            else:
                raise SystemExit(f"giving up on {name}; re-run to resume")
        print(f"join + verify {path.name}")
        want = sha256(path)
        out = await shell(f"cd '{remote_dir}' && cat {path.name}.part* > {path.name}.tmp && "
                          f"sha256sum {path.name}.tmp | cut -d' ' -f1", timeout=300)
        got = out.strip().splitlines()[-1] if out.strip() else ""
        if got != want:
            raise SystemExit(f"CHECKSUM MISMATCH for {path.name}: {got} != {want} (parts kept; re-run)")
        await shell(f"cd '{remote_dir}' && mv {path.name}.tmp {path.name} && rm -f {path.name}.part*")
        print(f"  {path.name} OK (sha256 {want[:16]}...)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("local")
    p.add_argument("remote_dir")
    a = p.parse_args()
    asyncio.run(copy(Path(a.local), a.remote_dir))
    print("done")


if __name__ == "__main__":
    main()
