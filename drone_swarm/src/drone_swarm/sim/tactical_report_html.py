"""Tactical C2 HTML5 replay & live UI generator (GPS-denied 3D Voxels, RF Mesh & SE(3) Slalom)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from .tactical_swarm_sim import TacticalSwarmEngine


def generate_tactical_html_report(
    engine: TacticalSwarmEngine,
    output_path: Union[str, Path],
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "bounds": {
            "x_min": engine.world.bounds.x_min,
            "x_max": engine.world.bounds.x_max,
            "y_min": engine.world.bounds.y_min,
            "y_max": engine.world.bounds.y_max,
        },
        "walls": [
            {
                "id": w.wall_id,
                "x0": w.x_min,
                "x1": w.x_max,
                "y0": w.y_min,
                "y1": w.y_max,
                "db": w.rf_attenuation_db,
            }
            for w in engine.world.walls
        ],
        "windows": [
            {"id": w.window_id, "x": w.center.x, "y": w.center.y, "w": w.width_m}
            for w in engine.world.windows
        ],
        "jammers": [
            {"id": j.jammer_id, "x": j.center.x, "y": j.center.y, "r": j.radius_m}
            for j in engine.world.jammers
        ],
        "frames": [
            {
                "t": s.time_s,
                "gcs": s.gcs_connected,
                "leader": s.raft_leader_id,
                "term": s.raft_term,
                "drones": s.drones,
                "links": s.links,
                "cov": s.voxel_explored_pct,
                "sep": s.min_sep_m,
                "jam": s.jammer_active,
                "events": s.events,
            }
            for s in engine.snapshots
        ],
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Tactical C2 — GPS-Denied P2P Drone Swarm</title>
<style>
  body {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:#050814; color:#e2e8f0; margin:0; padding:18px; }}
  .grid {{ max-width:1180px; margin:0 auto; display:grid; grid-template-columns:640px 1fr; gap:18px; }}
  canvas {{ background:#0b1224; border:1px solid #1e293b; border-radius:8px; }}
  .card {{ background:#0b1224; border:1px solid #1e293b; border-radius:8px; padding:14px; }}
  h1 {{ margin:0 0 10px 0; font-size:18px; color:#38bdf8; letter-spacing:0.5px; }}
  .row {{ display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px solid #162033; font-size:13px; }}
  .pill {{ padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; }}
  .ok {{ background:#064e3b; color:#6ee7b7; }}
  .warn {{ background:#78350f; color:#fcd34d; }}
  .bad {{ background:#7f1d1d; color:#fca5a5; }}
  .controls {{ display:flex; gap:10px; margin-top:10px; align-items:center; }}
  button {{ background:#0284c7; color:#fff; border:none; padding:7px 14px; border-radius:5px; cursor:pointer; font-weight:700; }}
  input[type=range] {{ flex:1; }}
</style>
</head>
<body>
<h1>TACTICAL C2 // GPS-DENIED P2P ZENOH+RAFT SWARM ({engine.num_drones} QUADCOPTERS)</h1>
<div class="grid">
  <div>
    <canvas id="c" width="640" height="640"></canvas>
    <div class="controls">
      <button id="playBtn">Pause</button>
      <input id="scrub" type="range" min="0" max="0" value="0" />
      <span id="tLbl">0.0s</span>
    </div>
  </div>
  <div class="card">
    <div class="row"><span>Ground Station (C2)</span><span id="gcsStatus" class="pill ok">CONNECTED</span></div>
    <div class="row"><span>Raft Consensus Leader</span><strong id="raftLbl">-</strong></div>
    <div class="row"><span>3D Voxel Coverage</span><strong id="covLbl">0%</strong></div>
    <div class="row"><span>Min Separation</span><strong id="sepLbl">-</strong></div>
    <div class="row"><span>RF Jammer</span><span id="jamLbl" class="pill ok">CLEAR</span></div>
    <h3 style="color:#7dd3fc;font-size:13px;margin:12px 0 6px;">SWARM ROSTER (ROLE / SE(3) ROLL / RAFT)</h3>
    <div id="roster"></div>
    <h3 style="color:#7dd3fc;font-size:13px;margin:12px 0 6px;">FAULT &amp; CONSENSUS LOG</h3>
    <div id="evLog" style="font-size:11px;color:#94a3b8;line-height:1.45;"></div>
  </div>
</div>
<script>
const D = {json.dumps(data)};
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const scrub = document.getElementById('scrub'), playBtn = document.getElementById('playBtn');
scrub.max = Math.max(0, D.frames.length - 1);
let idx = 0, playing = true;

function px(x, y) {{
  const b = D.bounds;
  return [((x - b.x_min)/(b.x_max - b.x_min))*cv.width, cv.height - ((y - b.y_min)/(b.y_max - b.y_min))*cv.height];
}}

function draw() {{
  if (!D.frames.length) return;
  const f = D.frames[idx];
  ctx.clearRect(0, 0, cv.width, cv.height);

  // Jammer zone
  if (f.jam) {{
    for (const j of D.jammers) {{
      const [jx, jy] = px(j.x, j.y);
      const jr = (j.r / (D.bounds.x_max - D.bounds.x_min))*cv.width;
      ctx.fillStyle = 'rgba(239,68,68,0.16)';
      ctx.strokeStyle = '#ef4444';
      ctx.beginPath(); ctx.arc(jx, jy, jr, 0, Math.PI*2); ctx.fill(); ctx.stroke();
    }}
  }}

  // Concrete RF-attenuating walls
  for (const w of D.walls) {{
    const [x0, y1] = px(w.x0, w.y0);
    const [x1, y0] = px(w.x1, w.y1);
    ctx.fillStyle = '#334155';
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  }}

  // Narrow SE(3) windows
  for (const wn of D.windows) {{
    const [wx, wy] = px(wn.x, wn.y);
    ctx.fillStyle = '#22d3ee';
    ctx.fillRect(wx - 4, wy - 4, 8, 8);
  }}

  // RF Mesh links colored by RSSI
  for (const l of f.links) {{
    const da = f.drones[l.a], db = f.drones[l.b];
    if (!da || !db) continue;
    const [ax, ay] = px(da.x, da.y), [bx, by] = px(db.x, db.y);
    ctx.strokeStyle = l.rssi > -68 ? 'rgba(34,197,94,0.35)' : 'rgba(245,158,11,0.45)';
    ctx.lineWidth = l.walls > 0 ? 1 : 1.8;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  }}

  // Drones
  let rHtml = '';
  for (const [did, st] of Object.entries(f.drones)) {{
    const [dx, dy] = px(st.x, st.y);
    let col = '#38bdf8';
    if (st.role === 'RELAY') col = '#f59e0b';
    if (st.role === 'SLALOM') col = '#c084fc';
    if (st.health === 'OFFLINE') col = '#ef4444';
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(dx, dy, st.health === 'OFFLINE' ? 5 : 7, 0, Math.PI*2); ctx.fill();
    if (Number(did) === f.leader) {{
      ctx.strokeStyle = '#fde047'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(dx, dy, 10, 0, Math.PI*2); ctx.stroke();
    }}
    ctx.fillStyle = '#f8fafc'; ctx.font = '11px monospace';
    ctx.fillText('D' + did + ' [' + st.role + ']', dx + 9, dy - 4);
    const badgeCls = st.health === 'OFFLINE' ? 'bad' : (st.role === 'RELAY' ? 'warn' : 'ok');
    rHtml += `<div class="row"><span>D${{did}} (${{st.raft_role}})</span><span>roll=${{st.roll_deg}}&deg;</span><span class="pill ${{badgeCls}}">${{st.role}}</span></div>`;
  }}

  document.getElementById('roster').innerHTML = rHtml;
  document.getElementById('tLbl').textContent = f.t.toFixed(1) + 's';
  document.getElementById('raftLbl').textContent = f.leader !== null ? `D${{f.leader}} (Term ${{f.term}})` : `ELECTION (T${{f.term}})`;
  document.getElementById('covLbl').textContent = f.cov + '%';
  document.getElementById('sepLbl').textContent = f.sep + ' m';
  const gcs = document.getElementById('gcsStatus');
  gcs.textContent = f.gcs ? 'CONNECTED' : 'GCS KILLED (AUTONOMOUS)';
  gcs.className = 'pill ' + (f.gcs ? 'ok' : 'bad');
  const jam = document.getElementById('jamLbl');
  jam.textContent = f.jam ? 'JAMMING ACTIVE' : 'CLEAR';
  jam.className = 'pill ' + (f.jam ? 'bad' : 'ok');
  document.getElementById('evLog').innerHTML = f.events.map(e => `<div>${{e}}</div>`).join('');
}}

playBtn.onclick = () => {{ playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; }};
scrub.oninput = (e) => {{ idx = Number(e.target.value); draw(); }};
setInterval(() => {{
  if (playing && D.frames.length) {{
    idx = (idx + 1) % D.frames.length;
    scrub.value = idx;
    draw();
  }}
}}, 140);
draw();
</script>
</body>
</html>"""
    out.write_text(html, encoding="utf-8")
    return out
