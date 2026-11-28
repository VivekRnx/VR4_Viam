"""Live camera viewer (real WebRTC video, same as the Viam app's CONTROL tab).

    python -m orchestrator.viewer            ->  http://localhost:8765
    python -m orchestrator.viewer --cams overview-cam cam

How it works: this script serves one local page. The page loads Viam's
TypeScript SDK and opens a WebRTC connection straight from your browser to the
station, then plays each camera's video track in a <video> element. No
snapshots, so it's smooth and low-latency.

The page gets the machine API key from .env. The server binds to 127.0.0.1
only, so the key never leaves your PC. Read-only: it only opens video streams.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import Settings

SDK_URL = "https://cdn.jsdelivr.net/npm/@viamrobotics/sdk@0.78.0/dist/main.es.js"

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VR4 Live Cameras</title>
<style>
  :root { --bg:#0f1115; --panel:#181b22; --text:#e6e6e6; --muted:#8a8f98; --ok:#3fb950; --warn:#d29922; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; padding:16px; background:var(--bg); color:var(--text); font:14px system-ui,sans-serif; }
  header { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }
  h1 { font-size:16px; margin:0; }
  #conn { color:var(--muted); }
  button { background:var(--panel); color:var(--text); border:1px solid #333; border-radius:6px; padding:4px 10px; cursor:pointer; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr)); gap:12px; }
  figure { margin:0; background:var(--panel); border-radius:8px; overflow:hidden; }
  figcaption { display:flex; justify-content:space-between; padding:6px 10px; color:var(--muted); }
  video { display:block; width:100%; aspect-ratio:4/3; background:#000; object-fit:contain; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; background:var(--warn); }
  .ok .dot { background:var(--ok); } .bad .dot { background:var(--bad); }
</style></head>
<body>
<header><h1>__MACHINE__</h1><span id="conn">connecting…</span>
  <button id="full" title="Fullscreen the first camera">Fullscreen</button></header>
<div class="grid" id="grid"></div>
<script type="module">
import * as VIAM from "__SDK__";
const CFG = __CFG__;
const grid = document.getElementById("grid");
const conn = document.getElementById("conn");
const tiles = {};

for (const name of CFG.cams) {
  const fig = document.createElement("figure");
  fig.innerHTML = `<figcaption><span class="st"><span class="dot"></span>${name}</span><span class="info">waiting</span></figcaption>
                   <video autoplay muted playsinline></video>`;
  grid.appendChild(fig);
  tiles[name] = { fig, video: fig.querySelector("video"), info: fig.querySelector(".info"), st: fig.querySelector(".st") };
}
document.getElementById("full").onclick = () => tiles[CFG.cams[0]]?.video.requestFullscreen();

function setState(name, cls, text) {
  const t = tiles[name]; t.st.className = "st " + cls; t.info.textContent = text;
}

async function attach(streams, name) {
  try {
    setState(name, "", "opening stream…");
    const ms = await streams.getStream(name);
    const v = tiles[name].video;
    v.srcObject = ms;
    await v.play().catch(() => {});
    setState(name, "ok", "live");
    // show real resolution + fps measured from decoded frames
    let last = performance.now(), frames = 0;
    const tick = () => {
      frames++;
      const now = performance.now();
      if (now - last >= 1000) {
        setState(name, "ok", `live · ${v.videoWidth}×${v.videoHeight} · ${(frames * 1000 / (now - last)).toFixed(0)} fps`);
        frames = 0; last = now;
      }
      v.requestVideoFrameCallback(tick);
    };
    if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(tick);
  } catch (e) {
    console.error(name, e);
    setState(name, "bad", "no stream: " + (e?.message ?? e) + " (retrying)");
    setTimeout(() => attach(streams, name), 3000);
  }
}

async function main() {
  try {
    const machine = await VIAM.createRobotClient({
      host: CFG.host,
      credentials: { type: "api-key", authEntity: CFG.keyId, payload: CFG.key },
      signalingAddress: "https://app.viam.com:443",
    });
    conn.textContent = "connected (WebRTC)";
    const streams = new VIAM.StreamClient(machine);
    await Promise.all(CFG.cams.map((n) => attach(streams, n)));
  } catch (e) {
    console.error(e);
    conn.textContent = "connection failed: " + (e?.message ?? e) + " — retrying in 5 s";
    setTimeout(main, 5000);
  }
}
main();
</script></body></html>"""


def build_page(settings: Settings, cams: list[str]) -> bytes:
    cfg = {"host": settings.address, "keyId": settings.api_key_id, "key": settings.api_key, "cams": cams}
    machine = settings.address.split(".")[0] or "machine"
    return (PAGE.replace("__SDK__", SDK_URL)
                .replace("__CFG__", json.dumps(cfg))
                .replace("__MACHINE__", machine)).encode()


def main() -> None:
    p = argparse.ArgumentParser(description="Live WebRTC camera viewer")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cams", nargs="+", default=["overview-cam", "cam"])
    args = p.parse_args()

    settings = Settings()
    if not (settings.address and settings.api_key and settings.api_key_id):
        raise SystemExit("Set VIAM_MACHINE_ADDRESS, VIAM_API_KEY_ID, VIAM_API_KEY in .env")
    page = build_page(settings, args.cams)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)  # localhost only: page holds the key
    print(f"Live viewer: http://localhost:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
