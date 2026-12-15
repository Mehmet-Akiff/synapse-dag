"""Standalone self-contained HTML execution-graph trace exporter."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .graph import DAG
from .store import CheckpointRecord, SQLiteWALStore

_STATUS_COLORS: dict[str, tuple[str, str]] = {
    "EXECUTED": ("#10b981", "rgba(16, 185, 129, 0.16)"),
    "CACHE_HIT": ("#22d3ee", "rgba(34, 211, 238, 0.16)"),
    "REPLAYED_CACHED": ("#a855f7", "rgba(168, 85, 247, 0.18)"),
    "FAILED": ("#f43f5e", "rgba(244, 63, 94, 0.18)"),
    "TIMED_OUT": ("#f59e0b", "rgba(245, 158, 11, 0.18)"),
    "TRIPPED_BUDGET": ("#fb923c", "rgba(249, 115, 22, 0.18)"),
    "NOT_RUN": ("#64748b", "rgba(100, 116, 139, 0.15)"),
}


def export_trace_html(
    store: SQLiteWALStore,
    run_id: str,
    *,
    dag: DAG | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Render a self-contained interactive HTML SVG DAG & JSON inspector trace."""
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(f"Unknown run_id {run_id!r}")
    checkpoints = store.get_checkpoints(run_id)

    if dag is not None:
        layers = dag.topological_layers()
        deps_map = {nid: list(spec.deps) for nid, spec in dag.nodes.items()}
    else:
        node_ids = list(checkpoints.keys())
        layers = [[nid] for nid in node_ids]
        deps_map = {nid: [] for nid in node_ids}

    node_w = 210
    node_h = 84
    col_gap = 70
    row_gap = 28
    pad_x = 36
    pad_y = 36

    max_rows = max((len(layer) for layer in layers), default=1)
    svg_w = max(620, pad_x * 2 + len(layers) * node_w + max(0, len(layers) - 1) * col_gap)
    svg_h = max(260, pad_y * 2 + max_rows * node_h + max(0, max_rows - 1) * row_gap)

    positions: dict[str, tuple[int, int]] = {}
    for col_idx, layer in enumerate(layers):
        x = pad_x + col_idx * (node_w + col_gap)
        layer_h = len(layer) * node_h + max(0, len(layer) - 1) * row_gap
        start_y = (svg_h - layer_h) // 2
        for row_idx, nid in enumerate(layer):
            y = start_y + row_idx * (node_h + row_gap)
            positions[nid] = (x, y)

    edges_svg: list[str] = []
    for nid, deps in deps_map.items():
        if nid not in positions:
            continue
        tx, ty = positions[nid]
        ty_mid = ty + node_h / 2
        for dep in deps:
            if dep not in positions:
                continue
            sx, sy = positions[dep]
            sx_end = sx + node_w
            sy_mid = sy + node_h / 2
            cx1 = sx_end + col_gap * 0.45
            cx2 = tx - col_gap * 0.45
            edges_svg.append(
                f'<path d="M {sx_end} {sy_mid} C {cx1} {sy_mid}, {cx2} {ty_mid}, {tx} {ty_mid}" '
                f'fill="none" stroke="rgba(34,211,238,0.45)" stroke-width="2" marker-end="url(#arrow)" />'
            )

    nodes_svg: list[str] = []
    inspector_data: dict[str, Any] = {}

    for nid, (x, y) in positions.items():
        cp: CheckpointRecord | None = checkpoints.get(nid)
        status = cp.status if cp is not None else "NOT_RUN"
        stroke, fill = _STATUS_COLORS.get(status, _STATUS_COLORS["NOT_RUN"])
        dur_str = f"{cp.duration_ms:.1f}ms" if cp is not None else "-"
        tok_str = f"{cp.tokens} tok" if cp is not None else "0 tok"
        cost_str = f"${cp.cost_usd:.4f}" if cp is not None else "$0.0000"

        inspector_data[nid] = {
            "node_id": nid,
            "status": status,
            "cache_key": cp.cache_key if cp else None,
            "inputs_hash": cp.inputs_hash if cp else None,
            "code_hash": cp.code_hash if cp else None,
            "schema_version": cp.schema_version if cp else None,
            "duration_ms": cp.duration_ms if cp else 0.0,
            "tokens": cp.tokens if cp else 0,
            "cost_usd": cp.cost_usd if cp else 0.0,
            "attempt": cp.attempt if cp else 0,
            "error": cp.error if cp else None,
            "output": cp.output if cp else None,
        }

        escaped_id = html.escape(nid)
        nodes_svg.append(
            f'<g class="dag-node" data-node="{escaped_id}" onclick="selectNode(\'{escaped_id}\')" style="cursor:pointer;">'
            f'<rect x="{x}" y="{y}" width="{node_w}" height="{node_h}" rx="10" '
            f'fill="#0d1424" stroke="{stroke}" stroke-width="1.8" />'
            f'<rect x="{x + 8}" y="{y + 8}" width="118" height="18" rx="9" fill="{fill}" />'
            f'<text x="{x + 15}" y="{y + 20}" fill="{stroke}" font-size="10" font-family="ui-monospace, monospace" font-weight="700">{html.escape(status)}</text>'
            f'<text x="{x + 12}" y="{y + 45}" fill="#e2e8f0" font-size="13" font-family="system-ui, sans-serif" font-weight="700">{escaped_id}</text>'
            f'<text x="{x + 12}" y="{y + 66}" fill="#94a3b8" font-size="11" font-family="ui-monospace, monospace">{dur_str} · {tok_str} · {cost_str}</text>'
            f"</g>"
        )

    safe_json = json.dumps(inspector_data, indent=2, ensure_ascii=False).replace("</", "<\\/")
    parent_str = html.escape(run.parent_run_id) if run.parent_run_id else "None"

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Synapse DAG Trace — {html.escape(run.run_id)}</title>
<style>
  :root {{
    --bg: #070b14; --surface: #0d1424; --border: rgba(34,211,238,0.2);
    --text: #e2e8f0; --muted: #94a3b8; --cyan: #22d3ee;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, sans-serif;
  }}
  .header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 16px;
  }}
  .meta {{ font-family: ui-monospace, monospace; font-size: 0.82rem; color: var(--muted); }}
  .layout {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 16px; }}
  @media (max-width: 960px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px; overflow: auto;
  }}
  .panel h2 {{
    margin: 0 0 10px; font-size: 0.8rem; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--cyan); font-family: ui-monospace, monospace;
  }}
  pre {{
    margin: 0; background: #050810; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; font-family: ui-monospace, monospace; font-size: 0.78rem;
    color: #cffafe; overflow: auto; max-height: 520px;
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1 style="margin:0;font-size:1.3rem;">Synapse DAG Execution Trace</h1>
      <div class="meta">Run: {html.escape(run.run_id)} | Parent: {parent_str} | Status: {html.escape(run.status)}</div>
    </div>
    <div class="meta">Total Tokens: {run.total_tokens} | Total Cost: ${run.total_cost_usd:.4f}</div>
  </div>
  <div class="layout">
    <div class="panel">
      <h2>Topological Execution Graph (Click Node to Inspect)</h2>
      <svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="rgba(34,211,238,0.75)" />
          </marker>
        </defs>
        {''.join(edges_svg)}
        {''.join(nodes_svg)}
      </svg>
    </div>
    <div class="panel">
      <h2>Checkpoint &amp; Artifact JSON Inspector</h2>
      <pre id="inspector">Click any node in the graph to inspect its cache key, hashes, and output payload.</pre>
    </div>
  </div>
  <script>
    const DATA = {safe_json};
    function selectNode(nodeId) {{
      const el = document.getElementById("inspector");
      el.textContent = JSON.stringify(DATA[nodeId] || {{}}, null, 2);
    }}
    const keys = Object.keys(DATA);
    if (keys.length > 0) selectNode(keys[0]);
  </script>
</body>
</html>
"""

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc
