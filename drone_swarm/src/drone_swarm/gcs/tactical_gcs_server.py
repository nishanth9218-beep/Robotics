"""Live Tactical Ground-Control Interface (GCS) HTTP Server.

Runs the GPS-denied drone swarm in an independent background thread so killing
or disconnecting the GCS server does NOT interrupt autonomous swarm exploration,
Raft consensus, or corner Relay positioning.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from drone_swarm.sim.tactical_swarm_sim import TacticalSwarmEngine


class TacticalC2Runtime:
    def __init__(self, num_drones: int = 8) -> None:
        self.engine = TacticalSwarmEngine(num_drones=num_drones)
        self.lock = threading.Lock()
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self.running:
            with self.lock:
                self.engine.step(dt=0.05)
            time.sleep(0.05)

    def stop(self) -> None:
        self.running = False


def make_handler(runtime: TacticalC2Runtime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, obj: dict, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/state":
                with runtime.lock:
                    snap = runtime.engine.snapshot()
                    payload = {
                        "time_s": snap.time_s,
                        "gcs_connected": snap.gcs_connected,
                        "raft_leader_id": snap.raft_leader_id,
                        "raft_term": snap.raft_term,
                        "voxel_explored_pct": snap.voxel_explored_pct,
                        "min_sep_m": snap.min_sep_m,
                        "jammer_active": snap.jammer_active,
                        "drones": snap.drones,
                        "links": snap.links,
                        "events": snap.events,
                    }
                self._send_json(payload)
                return

            html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Live Tactical GCS</title>
<style>body{font-family:monospace;background:#050814;color:#e2e8f0;padding:18px;}
button{background:#dc2626;color:#fff;border:none;padding:8px 12px;margin-right:8px;border-radius:4px;cursor:pointer;font-weight:700;}
button.alt{background:#0284c7;} pre{background:#0b1224;padding:12px;border-radius:6px;border:1px solid #1e293b;}</style></head>
<body>
<h2>LIVE TACTICAL C2 — P2P ZENOH/RAFT DRONE SWARM</h2>
<div style="margin-bottom:12px;">
  <button onclick="act('/api/kill/0')">Kill Drone 0</button>
  <button onclick="act('/api/kill/1')">Kill Drone 1</button>
  <button onclick="act('/api/kill/2')">Kill Drone 2</button>
  <button class="alt" onclick="act('/api/jammer')">Toggle RF Jammer</button>
  <button onclick="act('/api/kill_gcs')">Kill Ground Station (Detach)</button>
</div>
<pre id="out">Connecting...</pre>
<script>
async function act(p){ await fetch(p, {method:'POST'}); }
setInterval(async ()=>{
  const r = await fetch('/api/state'); const j = await r.json();
  document.getElementById('out').textContent = JSON.stringify(j, null, 2);
}, 300);
</script></body></html>"""
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            with runtime.lock:
                if self.path.startswith("/api/kill/"):
                    did = int(self.path.rsplit("/", 1)[-1])
                    runtime.engine.kill_drone(did)
                elif self.path == "/api/jammer":
                    runtime.engine.toggle_jammer()
                elif self.path == "/api/kill_gcs":
                    runtime.engine.kill_ground_station()
            self._send_json({"ok": True})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Tactical Ground-Control Interface")
    parser.add_argument("--num-drones", type=int, default=8)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    runtime = TacticalC2Runtime(num_drones=args.num_drones)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runtime))
    print(f"Tactical GCS running at http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
