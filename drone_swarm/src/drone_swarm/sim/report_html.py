"""Self-contained interactive HTML5 Canvas swarm replay & telemetry report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .orchestrator import SimulationResult
from .world import SwarmWorld


def generate_html_report(
    result: SimulationResult,
    world: SwarmWorld,
    output_path: Union[str, Path],
) -> Path:
    """Write an interactive browser replay HTML file with play/pause/scrub & metrics."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": result.mode.value,
        "num_drones": result.num_drones,
        "duration_s": result.duration_s,
        "bounds": {
            "x_min": world.bounds.x_min,
            "x_max": world.bounds.x_max,
            "y_min": world.bounds.y_min,
            "y_max": world.bounds.y_max,
        },
        "obstacles": [
            {
                "id": o.obstacle_id,
                "x": o.center_xy[0],
                "y": o.center_xy[1],
                "r": o.radius_m,
            }
            for o in world.obstacles
        ],
        "metrics": {
            "min_sep_m": round(result.metrics.min_inter_drone_dist_m, 2),
            "collisions": result.metrics.collision_count,
            "coverage_pct": result.metrics.area_coverage_pct,
            "mean_cekf_err_m": result.metrics.mean_tracking_error_m,
            "mav_tx": result.metrics.mavlink_packets_sent,
            "mav_rx": result.metrics.mavlink_packets_received,
            "mav_drop": result.metrics.mavlink_packets_dropped,
            "fault_latencies": result.metrics.fault_detection_latencies_s,
        },
        "faults": [
            {
                "t": f.trigger_time_s,
                "drone_id": f.drone_id,
                "type": f.fault_type.value,
            }
            for f in result.fault_events
        ],
        "frames": [
            {
                "t": s.time_s,
                "drones": s.drones,
                "target": s.target_xy,
                "cov": s.coverage_pct,
                "sep": s.min_sep_m,
                "err": s.mean_cekf_err_m,
            }
            for s in result.snapshots
        ],
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Multi-Drone Swarm Replay ({result.mode.value.upper()})</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; background:#0b1020; color:#e5e7eb; margin:0; padding:20px; }}
  .wrap {{ max-width:1100px; margin:0 auto; display:grid; grid-template-columns: 640px 1fr; gap:20px; }}
  canvas {{ background:#111827; border:1px solid #374151; border-radius:10px; }}
  .panel {{ background:#111827; border:1px solid #374151; border-radius:10px; padding:16px; }}
  h1 {{ margin:0 0 12px 0; font-size:20px; color:#60a5fa; }}
  .stat {{ display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid #1f2937; font-size:14px; }}
  .controls {{ margin-top:12px; display:flex; gap:10px; align-items:center; }}
  button {{ background:#2563eb; color:#fff; border:none; padding:8px 14px; border-radius:6px; cursor:pointer; font-weight:600; }}
  input[type=range] {{ flex:1; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }}
  .ok {{ background:#065f46; color:#6ee7b7; }}
  .bad {{ background:#7f1d1d; color:#fca5a5; }}
</style>
</head>
<body>
<h1>PX4/Gazebo Multi-Drone Swarm — {result.mode.value.title()} &amp; Fault Tolerance Replay</h1>
<div class="wrap">
  <div>
    <canvas id="arena" width="640" height="640"></canvas>
    <div class="controls">
      <button id="playBtn">Pause</button>
      <input id="scrubber" type="range" min="0" max="0" value="0" />
      <span id="timeLabel">t = 0.0s</span>
    </div>
  </div>
  <div class="panel">
    <div class="stat"><span>Mission Mode</span><strong>{result.mode.value.upper()}</strong></div>
    <div class="stat"><span>Swarm Size</span><strong>{result.num_drones} Quadcopters</strong></div>
    <div class="stat"><span>Min Separation</span><strong id="mSep">{round(result.metrics.min_inter_drone_dist_m, 2)} m</strong></div>
    <div class="stat"><span>Collisions</span><span class="badge {'ok' if result.metrics.collision_count == 0 else 'bad'}">{result.metrics.collision_count}</span></div>
    <div class="stat"><span>Area Coverage</span><strong id="mCov">{result.metrics.area_coverage_pct}%</strong></div>
    <div class="stat"><span>Mean CEKF Error</span><strong id="mErr">{result.metrics.mean_tracking_error_m} m</strong></div>
    <div class="stat"><span>MAVLink TX / RX</span><strong>{result.metrics.mavlink_packets_sent} / {result.metrics.mavlink_packets_received}</strong></div>
    <div class="stat"><span>Fault Detection Latency</span><strong>{result.metrics.fault_detection_latencies_s}</strong></div>
    <h3 style="margin-top:18px;font-size:15px;color:#93c5fd;">Active Drone Roster</h3>
    <div id="roster"></div>
  </div>
</div>
<script>
const DATA = {json.dumps(payload)};
const canvas = document.getElementById('arena');
const ctx = canvas.getContext('2d');
const scrubber = document.getElementById('scrubber');
const playBtn = document.getElementById('playBtn');
const timeLabel = document.getElementById('timeLabel');
const roster = document.getElementById('roster');
scrubber.max = Math.max(0, DATA.frames.length - 1);

const COLORS = ['#38bdf8','#34d399','#fbbf24','#a78bfa','#f472b6','#fb7185','#2dd4bf','#f97316','#818cf8','#a3e635'];
let idx = 0, playing = true;

function toPx(x, y) {{
  const b = DATA.bounds;
  return [((x - b.x_min)/(b.x_max - b.x_min))*canvas.width, canvas.height - ((y - b.y_min)/(b.y_max - b.y_min))*canvas.height];
}}

function render() {{
  if (!DATA.frames.length) return;
  const f = DATA.frames[idx];
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Grid
  ctx.strokeStyle = '#1f2937'; ctx.lineWidth = 1;
  for (let g = -40; g <= 40; g += 20) {{
    const [gx] = toPx(g, 0), [, gy] = toPx(0, g);
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
  }}

  // Obstacles
  for (const o of DATA.obstacles) {{
    const [ox, oy] = toPx(o.x, o.y);
    const pr = (o.r / (DATA.bounds.x_max - DATA.bounds.x_min)) * canvas.width;
    ctx.fillStyle = '#334155'; ctx.strokeStyle = '#64748b';
    ctx.beginPath(); ctx.arc(ox, oy, pr, 0, Math.PI*2); ctx.fill(); ctx.stroke();
  }}

  // Target
  if (DATA.mode === 'tracking') {{
    const [tx, ty] = toPx(f.target[0], f.target[1]);
    ctx.fillStyle = '#ef4444';
    ctx.beginPath(); ctx.arc(tx, ty, 7, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = 'rgba(239,68,68,0.4)';
    ctx.beginPath(); ctx.arc(tx, ty, (12/(DATA.bounds.x_max - DATA.bounds.x_min))*canvas.width, 0, Math.PI*2); ctx.stroke();
  }}

  // Trails & drones
  let rosterHtml = '';
  for (const [did, st] of Object.entries(f.drones)) {{
    const [x, y, z, health, task] = st;
    const color = COLORS[Number(did) % COLORS.length];
    ctx.strokeStyle = color + '55'; ctx.lineWidth = 2; ctx.beginPath();
    for (let k = Math.max(0, idx - 25); k <= idx; k++) {{
      const p = DATA.frames[k].drones[did];
      const [px, py] = toPx(p[0], p[1]);
      if (k === Math.max(0, idx - 25)) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();

    const [dx, dy] = toPx(x, y);
    ctx.fillStyle = health === 'ALIVE' ? color : '#dc2626';
    ctx.beginPath(); ctx.arc(dx, dy, health === 'ALIVE' ? 6 : 5, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#f9fafb'; ctx.font = '11px monospace';
    ctx.fillText('D' + did + (health !== 'ALIVE' ? ' [OFF]' : ''), dx + 8, dy - 6);
    rosterHtml += `<div class="stat"><span>Drone ${{did}} (${{task || 'idle'}})</span><span class="badge ${{health==='ALIVE'?'ok':'bad'}}">${{health}}</span></div>`;
  }}
  roster.innerHTML = rosterHtml;
  timeLabel.textContent = `t = ${{f.t.toFixed(1)}}s`;
  document.getElementById('mCov').textContent = f.cov + '%';
  document.getElementById('mErr').textContent = f.err + ' m';
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; }};
scrubber.oninput = (e) => {{ idx = Number(e.target.value); render(); }};
setInterval(() => {{
  if (playing && DATA.frames.length) {{
    idx = (idx + 1) % DATA.frames.length;
    scrubber.value = idx;
    render();
  }}
}}, 120);
render();
</script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out
