"""Receive a folder from a teammate over the LAN (pairs with tools/lan_send.py). One-shot.

    python tools/lan_recv.py models/sam3 [--from <sender ip>] [--port 9100]

Prints this PC's LAN addresses, accepts ONE connection (only from --from if given), unpacks the
tar stream into the target folder, exits. Windows may ask to allow Python through the firewall
for this - allow it on private networks, then it closes again when the transfer is done.
"""
from __future__ import annotations

import argparse
import socket
import tarfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--from", dest="sender", default=None)
    ap.add_argument("--port", type=int, default=9100)
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    ips = sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
    print(f"waiting on port {a.port}; this PC's addresses: {', '.join(ips)}", flush=True)
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", a.port))
    s.listen(1)
    while True:
        c, addr = s.accept()
        if a.sender and addr[0] != a.sender:
            print("rejected", addr)
            c.close()
            continue
        break
    print("receiving from", addr, flush=True)
    with c, c.makefile("rb") as f, tarfile.open(fileobj=f, mode="r|") as t:
        t.extractall(dest, filter="data")
    s.close()
    files = list(dest.iterdir())
    print(f"done: {len(files)} files in {dest} ({sum(p.stat().st_size for p in files if p.is_file()) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
