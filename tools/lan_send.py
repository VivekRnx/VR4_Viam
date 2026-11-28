"""Stream a folder to the station over the LAN (much faster than the Viam cloud relay).

The station side is a one-shot receiver (tools/station_shell.py starts it):
  python3 /opt/vr4-sam3/recv.py <this PC's IP>   -> unpacks a tar stream into the target dir

    python tools/lan_send.py <folder> <station LAN ip> [port]
"""
from __future__ import annotations

import socket
import sys
import tarfile
import time
from pathlib import Path


class Progress:
    def __init__(self, sock: socket.socket, total: int):
        self.sock, self.total, self.sent = sock, total, 0
        self.t0 = self.last = time.perf_counter()

    def write(self, data: bytes) -> int:
        self.sock.sendall(data)
        self.sent += len(data)
        now = time.perf_counter()
        if now - self.last > 3:
            rate = self.sent / 1e6 / (now - self.t0)
            print(f"  {self.sent / 1e9:5.2f} / {self.total / 1e9:.2f} GB  {rate:6.1f} MB/s  "
                  f"eta {(self.total - self.sent) / 1e6 / max(rate, 0.01):5.0f}s", flush=True)
            self.last = now
        return len(data)


def main() -> None:
    folder, host = Path(sys.argv[1]), sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 9100
    files = sorted(p for p in folder.iterdir() if p.is_file())
    total = sum(p.stat().st_size for p in files)
    print(f"sending {len(files)} files, {total / 1e9:.2f} GB to {host}:{port}")
    with socket.create_connection((host, port), timeout=30) as sock:
        sock.settimeout(None)
        out = Progress(sock, total)
        with tarfile.open(fileobj=out, mode="w|") as tar:
            for p in files:
                tar.add(p, arcname=p.name)
        sock.shutdown(socket.SHUT_WR)
        dt = time.perf_counter() - out.t0
    print(f"sent {total / 1e9:.2f} GB in {dt:.0f}s ({total / 1e6 / dt:.1f} MB/s)")


if __name__ == "__main__":
    main()
