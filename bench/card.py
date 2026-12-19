"""Render a 1200x1500 (4:5) share image: recall@10 against p50 latency, plus build/size tiles.

    uv run python -m bench.card

Writes results/share_card.html and assets/pgvector-vs-pg-vectorsearch-card.png (2x, headless Chrome).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import subprocess
from pathlib import Path

from bench.common import RESULTS, ROOT

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
CARD_W, CARD_H = 1200, 1500
ORDER = ["hnsw", "hnsw_halfvec", "ivfflat", "prism_on_pgvector", "prism_native"]
NAMES = {
    "hnsw": "pgvector HNSW",
    "hnsw_halfvec": "pgvector HNSW (halfvec)",
    "ivfflat": "pgvector IVFFlat",
    "prism_on_pgvector": "pgvector + PRISM",
    "prism_native": "pg_vectorsearch PRISM",
}
COLORS = {"hnsw": "#257de0", "hnsw_halfvec": "#8e5cd9", "ivfflat": "#9aa5b1", "prism_on_pgvector": "#f47230", "prism_native": "#00b894"}
RECALL_TARGET = 0.95
REPO_URL = "github.com/basaranbaran/pgvector-vs-pg-vectorsearch"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t < hi + step * 0.999:
        ticks.append(round(t, 10))
        t += step
    return ticks


def at_target(sweep: list[dict], target: float = RECALL_TARGET) -> dict | None:
    """Cheapest sweep point that reaches the recall target."""
    ok = [p for p in sweep if p["recall_at_10"] >= target]
    return min(ok, key=lambda p: p["p50_ms"]) if ok else None


def chart_svg(cfgs: dict, width: int, height: int) -> str:
    m_left, m_right, m_top, m_bottom = 96, 40, 30, 76
    pts = [p for k in ORDER if k in cfgs for p in cfgs[k]["sweep"]]
    steps = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
    x_lo = 1.0
    x_hi = float(next(t for t in steps if t >= max(p["p50_ms"] for p in pts)))
    x_ticks = [t for t in steps if x_lo <= t <= x_hi]
    y_lo = min(0.80, min(p["recall_at_10"] for p in pts))
    y_ticks = nice_ticks(math.floor(y_lo * 20) / 20, 1.0)
    y_min, y_max = y_ticks[0], 1.0

    def sx(v: float) -> float:
        frac = (math.log10(max(v, x_lo)) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo))
        return m_left + frac * (width - m_left - m_right)

    def sy(v: float) -> float:
        return height - m_bottom - (max(v, y_min) - y_min) / (y_max - y_min) * (height - m_top - m_bottom)

    parts: list[str] = []
    for t in y_ticks:
        if t > 1.0:
            continue
        parts.append(f'<line x1="{m_left}" x2="{width - m_right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#e7e7e7" stroke-width="1.5"/>')
        parts.append(f'<text x="{m_left - 14}" y="{sy(t) + 7:.1f}" text-anchor="end" class="tick">{t:.2f}</text>')
    parts.append(f'<line x1="{m_left}" x2="{width - m_right}" y1="{sy(RECALL_TARGET):.1f}" y2="{sy(RECALL_TARGET):.1f}" stroke="#191919" stroke-width="1.5" stroke-dasharray="6 6"/>')
    parts.append(f'<text x="{width - m_right}" y="{sy(RECALL_TARGET) - 10:.1f}" text-anchor="end" class="tick">recall 0.95</text>')
    parts.append(f'<line x1="{m_left}" x2="{width - m_right}" y1="{height - m_bottom}" y2="{height - m_bottom}" stroke="#c2c2c2" stroke-width="1.5"/>')
    for t in x_ticks:
        parts.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{m_top}" y2="{height - m_bottom}" stroke="#f2f2f2" stroke-width="1.5"/>')
        parts.append(f'<text x="{sx(t):.1f}" y="{height - m_bottom + 32}" text-anchor="middle" class="tick">{t:g}</text>')
    parts.append(f'<text x="{(m_left + width - m_right) / 2:.1f}" y="{height - 10}" text-anchor="middle" class="axis">Median query latency (ms, log scale), lower is faster</text>')
    parts.append(f'<text transform="rotate(-90)" x="{-(m_top + (height - m_top - m_bottom) / 2):.1f}" y="22" text-anchor="middle" class="axis">Recall@10, higher is better</text>')
    for key in ORDER:
        if key not in cfgs:
            continue
        sweep = sorted(cfgs[key]["sweep"], key=lambda p: p["p50_ms"])
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(p['p50_ms']):.1f},{sy(p['recall_at_10']):.1f}" for i, p in enumerate(sweep))
        c = COLORS[key]
        parts.append(f'<path d="{path}" fill="none" stroke="{c}" stroke-width="4" stroke-linejoin="round"/>')
        for p in sweep:
            parts.append(f'<circle cx="{sx(p["p50_ms"]):.1f}" cy="{sy(p["recall_at_10"]):.1f}" r="6.5" fill="{c}" stroke="#fff" stroke-width="2"/>')
    return f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Recall against latency">{"".join(parts)}</svg>'


def gib(b: int) -> str:
    return f"{b / 2**30:.1f} GB" if b >= 2**30 else f"{b / 2**20:.0f} MB"


def duration(s: float) -> str:
    m, sec = divmod(round(s), 60)
    return f"{m} min {sec:02d} s" if m else f"{sec} s"


def table_html(cfgs: dict) -> str:
    rows = []
    for key in ORDER:
        if key not in cfgs:
            continue
        c = cfgs[key]
        best = at_target(c["sweep"])
        lat = f"{best['p50_ms']:.1f} ms" if best else "not reached"
        rows.append(
            f'<tr><td><span class="name"><i style="background:{COLORS[key]}"></i>{html.escape(NAMES[key])}</span></td>'
            f"<td>{duration(c['build_s'])}</td><td>{gib(c['index_bytes'])}</td><td>{lat}</td></tr>"
        )
    return ("<table><thead><tr><th>Setup</th><th>Index build</th><th>Index size</th>"
            "<th>p50 at recall 0.95</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def card_html(res: dict, repo_link: bool = True) -> str:
    """repo_link=False drops the repo line and gives the chart its height back (the LinkedIn image)."""
    cfgs, env, ds = res["configs"], res["environment"], res["dataset"]
    chart_h = 600 if repo_link else 640
    repo_html = f"<span><b>{REPO_URL}</b></span>" if repo_link else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>pgvector vs pg_vectorsearch</title>
<style>
  * {{ box-sizing: border-box; margin: 0; }}
  html, body {{ width: {CARD_W}px; height: {CARD_H}px; }}
  body {{ background: #fff; color: #191919; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; padding: 72px 72px 56px; display: flex; flex-direction: column; }}
  .eyebrow {{ font-size: 22px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #666; }}
  h1 {{ font-size: 64px; line-height: 1.04; letter-spacing: -0.025em; font-weight: 700; margin-top: 14px; }}
  .sub {{ font-size: 24px; line-height: 1.4; color: #666; margin-top: 16px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px 30px; margin-top: 26px; font-size: 22px; color: #444; }}
  .legend span, .name {{ display: inline-flex; align-items: center; gap: 10px; }}
  i {{ width: 14px; height: 14px; border-radius: 50%; display: inline-block; flex: none; }}
  .chart {{ margin-top: 10px; }}
  .tick {{ font-size: 20px; fill: #666; font-variant-numeric: tabular-nums; }}
  .axis {{ font-size: 20px; fill: #666; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 23px; font-variant-numeric: tabular-nums; margin-top: 6px; }}
  th {{ text-align: left; font-size: 18px; font-weight: 600; color: #666; text-transform: uppercase; letter-spacing: 0.04em; padding: 0 0 12px; }}
  td {{ padding: 15px 0; border-top: 1.5px solid #ececec; }}
  th:not(:first-child), td:not(:first-child) {{ text-align: right; }}
  td:first-child {{ font-weight: 600; }}
  .foot {{ margin-top: auto; padding-top: 20px; display: flex; flex-direction: column; gap: 10px; font-size: 19px; line-height: 1.4; color: #666; }}
  .foot b {{ color: #191919; font-weight: 600; white-space: nowrap; }}
</style></head>
<body>
  <div class="eyebrow">Vector search inside PostgreSQL {html.escape(env['postgres'].split()[0])} · Apple M5</div>
  <h1>pgvector vs pg_vectorsearch</h1>
  <p class="sub">{ds['base_rows']:,} OpenAI text-embedding-3-large vectors (1536 dims), {ds['queries']:,} held-out queries, cosine, top 10. Each curve sweeps the index's main search knob.</p>
  <div class="legend">{"".join(f'<span><i style="background:{COLORS[k]}"></i>{NAMES[k]}</span>' for k in ORDER if k in cfgs)}</div>
  <div class="chart">{chart_svg(cfgs, CARD_W - 144, chart_h)}</div>
  {table_html(cfgs)}
  <div class="foot"><span>pgvector {html.escape(env['extensions'].get('vector', '?'))}, pg_vectorsearch {html.escape(env['extensions'].get('pg_vectorsearch', '?'))} (alpha). Docker, {env['docker_cpus']} CPUs, {env['docker_mem_gib']:g} GB RAM. One client, warm cache, latency measured at the client. HNSW is partly memory-bound here: even with the 1.9 GB halfvec index, about 8% of the pages a query touches come from outside the 1.5 GB shared_buffers. PRISM reads none.</span>{repo_html}</div>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-repo-link", action="store_true", help="omit the repo line (LinkedIn image)")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "pgvector-vs-pg-vectorsearch-card.png")
    args = ap.parse_args()
    res = json.loads((RESULTS / "results.json").read_text())
    html_path = RESULTS / ("share_card_no_link.html" if args.no_repo_link else "share_card.html")
    html_path.write_text(card_html(res, repo_link=not args.no_repo_link))
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
         f"--window-size={CARD_W},{CARD_H}", f"--screenshot={out}", html_path.as_uri()],
        check=True, capture_output=True,
    )
    print(f"{html_path}\n{out}")


if __name__ == "__main__":
    main()
