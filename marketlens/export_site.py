"""Export a static, read-only MarketLens.ai showcase site (for Vercel or any static host).

    python -m marketlens export-site            -> site/index.html + site/img/*

The site is a snapshot of real pipeline outputs: rendered order-book frames,
model comparison, backtest equity, the Red Team verdict and the Post-mortem
review. It has no controls, so publishing it cannot approve anything or touch
the kill switch. LLM-written text is HTML-escaped before it goes in the page.
"""
from __future__ import annotations

import html
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .agents import approvals
from .backtest.runner import list_runs
from .config import ROOT, get, resolve
from .data.store import dataset_summary, load_book, load_trades
from .models.train import make_builder
from .vision.events import detect_in_clip
from .vision.heatmap import render, save_png

REPO_URL = "https://github.com/syedsaqlainhusain-hash/marketlens.ai"
# Reference palette, categorical slots in fixed order; each model keeps its colour.
COLORS = {"convlstm": "#257de0", "deeplob": "#f47230", "vit": "#00b894"}
NAMES = {"convlstm": "ConvLSTM (heatmap video)", "deeplob": "DeepLOB (baseline, top-10 levels)",
         "vit": "Video transformer (heatmap video)"}

esc = html.escape


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _fmt(x, nd=2, pct=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.0%}" if pct else f"{x:,.{nd}f}"


# ------------------------------------------------------------------ frames

def _frames(cfg: dict, img: Path) -> list[dict]:
    out = []
    demo = resolve(cfg["data_dir"]) / "synthetic" / "demo"
    if (demo / "events.parquet").exists():
        book, trades = load_book(demo), load_trades(demo)
        b = make_builder(cfg, book, trades)
        ev = pd.read_parquet(demo / "events.parquet")
        picks = [("spoof", "A spoof: a big bid wall that was pulled without trading",
                  "The model learns that walls which vanish untouched are not real support."),
                 ("absorb", "Absorption: a wall eaten by aggressive trades",
                  "Prints pile up at the wall until it breaks, then price runs through it.")]
        for kind, title, note in picks:
            rows = ev[ev["kind"] == kind]
            for _, e in rows.iterrows():
                i = int(np.searchsorted(book.ts, e["ts_end"])) + 4
                if b.min_index <= i < len(book):
                    raw = b.raw_clip(i)
                    boxes = detect_in_clip(raw)
                    if any(x["kind"] in ("pulled", "absorbed") for x in boxes):
                        p = save_png(render(raw, b.mid_rows(i), scale=6, boxes=boxes), img / f"frame_{kind}.png")
                        out.append({"src": f"img/{p.name}", "title": title, "note": note, "tag": "synthetic"})
                        break
    raw_ds = resolve(cfg["data_dir"]) / "raw"
    for d in sorted(raw_ds.glob("*")) if raw_ds.exists() else []:
        if not list(d.glob("snapshots_*.parquet")):
            continue
        s = dataset_summary(d)
        book = load_book(d, t0=s["end_ms"] - 30 * 60_000)
        trades = load_trades(d, t0=s["end_ms"] - 31 * 60_000)
        b = make_builder(cfg, book, trades)
        if len(book) > b.min_index:
            i = len(book) - 1
            raw = b.raw_clip(i)
            # a real book has resting size at many levels: only mark events, not every wall
            boxes = [x for x in detect_in_clip(raw) if x["kind"] in ("pulled", "absorbed", "thin")]
            p = save_png(render(raw, b.mid_rows(i), scale=6, boxes=boxes), img / f"frame_live_{d.name}.png")
            when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(book.ts[i] / 1000))
            out.insert(0, {"src": f"img/{p.name}", "title": f"Live {d.name.replace('_', ' ')} order book",
                           "note": f"64 seconds of the real book recorded from the exchange's public feed, {when}.",
                           "tag": "real data"})
            break
    return out


# ------------------------------------------------------------------ charts

def _equity_chart(runs: list[Path]) -> str:
    fig = go.Figure()
    last = []
    for rd in runs:
        p = rd / "backtest" / "equity.parquet"
        arch = _json(rd / "metrics.json").get("arch", rd.name)
        if not p.exists():
            continue
        eq = pd.read_parquet(p)
        t = pd.to_datetime(eq["ts"], unit="ms")
        col = COLORS.get(arch, "#666666")
        fig.add_trace(go.Scatter(x=t, y=eq["equity"], mode="lines", name=NAMES.get(arch, arch),
                                 line=dict(width=2, color=col),
                                 hovertemplate="%{y:.2f}<extra>" + esc(arch) + "</extra>"))
        last.append((t.iloc[-1], float(eq["equity"].iloc[-1]), arch, col))
    # direct labels at line ends (text in ink, colour on the marker), nudged apart so they never collide
    ys = [v for _, v, _, _ in last] or [0.0]
    placed: list[float] = []
    for x, y, arch, col in sorted(last, key=lambda t: t[1]):
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=8, color=col,
                                 line=dict(width=2, color="#ffffff")), showlegend=False, hoverinfo="skip"))
        shift = 0
        for k, other in enumerate(placed):
            if abs(other - y) < (max(ys) - min(ys) + 1) * 0.06:
                shift = 14 * (k + 1)
        placed.append(y)
        fig.add_annotation(x=x, y=y, text=f"{arch} {y:+.1f}", showarrow=False, xanchor="left", xshift=10,
                           yshift=shift, font=dict(color="#191919", size=12))
    fig.add_hline(y=0, line_width=1, line_color="rgba(0,0,0,0.35)")
    fig.update_layout(height=360, margin=dict(l=10, r=110, t=10, b=10), hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12, x=0), font=dict(color="#191919"),
                      yaxis_title="PnL after fees (USDT, 0.01 BTC per trade)")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0.08)", zeroline=False)
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


# ------------------------------------------------------------------ sections

def _models_table(runs: list[Path]) -> str:
    rows = []
    for rd in runs:
        m, bt = _json(rd / "metrics.json"), _json(rd / "backtest" / "metrics.json")
        arch = m.get("arch", rd.name)
        t = m.get("test", {})
        rows.append(f"""<tr><td><span class="sw" style="background:{COLORS.get(arch, '#666')}"></span>{esc(NAMES.get(arch, arch))}</td>
<td class="n">{_fmt(t.get('accuracy'), pct=True)}</td><td class="n">{_fmt(t.get('majority_baseline'), pct=True)}</td>
<td class="n">{_fmt(t.get('macro_f1'))}</td><td class="n">{bt.get('trades', '–')}</td>
<td class="n">{_fmt(bt.get('gross_pnl'))}</td><td class="n">{_fmt(bt.get('fees'))}</td>
<td class="n {'neg' if (bt.get('net_pnl') or 0) < 0 else 'pos'}">{_fmt(bt.get('net_pnl'))}</td></tr>""")
    return ("<table><thead><tr><th>Model</th><th class=n>Test accuracy</th><th class=n>Majority baseline</th>"
            "<th class=n>Macro F1</th><th class=n>Trades</th><th class=n>Gross PnL</th><th class=n>Fees</th>"
            "<th class=n>Net PnL</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def _redteam(runs: list[Path]) -> str:
    rt_runs = [r for r in runs if (r / "redteam.json").exists()]
    if not rt_runs:
        return "<p>No Red Team report yet.</p>"
    rd = rt_runs[-1]
    rt = _json(rd / "redteam.json")
    v = rt["verdict"]
    badge = ('<span class="badge pass">✔ PASS: promotion proposed</span>' if v["passed"]
             else '<span class="badge fail">✖ FAIL: promotion refused</span>')
    rows = "".join(
        f"<tr><td>{esc(r['scenario'])}</td><td class=n>{r.get('trades', '–')}</td>"
        f"<td class='n {'neg' if (r.get('net_pnl') or 0) < 0 else 'pos'}'>{_fmt(r.get('net_pnl'))}</td>"
        f"<td class=n>{_fmt(r.get('max_drawdown'))}</td><td class=n>{_fmt(r.get('win_rate'), pct=True)}</td>"
        f"<td class=n>{r.get('regime_skips', '–')}</td></tr>" for r in rt["results"] if not r.get("error"))
    failed = "".join(f"<li>{esc(c['scenario'])}: {esc(c['check'])} (got {esc(str(c['detail']))})</li>"
                     for c in v["failed"])
    return f"""<p>Model under test: <b>{esc(rd.name)}</b> {badge}</p>
<table><thead><tr><th>Scenario</th><th class=n>Trades</th><th class=n>Net PnL</th><th class=n>Max drawdown</th>
<th class=n>Win rate</th><th class=n>Regime skips</th></tr></thead><tbody>{rows}</tbody></table>
{'<p class="small"><b>Failed checks</b></p><ul class="small">' + failed + '</ul>' if failed else ''}"""


def _postmortem(runs: list[Path], img: Path, max_frames: int = 6) -> str:
    pm_runs = [r for r in runs if (r / "postmortem" / "reviews.json").exists()]
    if not pm_runs:
        return "<p>No post-mortem yet.</p>"
    rd = pm_runs[-1]
    reviews = json.loads((rd / "postmortem" / "reviews.json").read_text(encoding="utf-8"))
    losers = [r for r in reviews if r["group"] == "loser"][:max_frames]
    cards = []
    for k, r in enumerate(losers):
        src = Path(r["png"])
        if not src.exists():
            continue
        dst = img / f"pm_{k:02d}.png"
        shutil.copyfile(src, dst)
        rv = r.get("review", {})
        who = {"llm-vision": "qwen3.5:4b looked at the frame", "llm": "qwen3.5:4b (text)",
               "rules": "rule-based fallback"}.get(r.get("review_source"), r.get("review_source", ""))
        cards.append(f"""<figure class="card"><img src="img/{dst.name}" alt="Heatmap frame that triggered a losing {esc(r['side'])} trade" loading="lazy">
<figcaption><b>{esc(r['side'])} · PnL {r['pnl']:+.2f} · price moved {r['fwd_move_bps']:+.1f} bps</b><br>
<span class="tag">{esc(rv.get('pattern', ''))}</span> {esc(rv.get('what_happened', ''))}
<br><span class="small muted">{esc(rv.get('likely_cause', ''))}. Reviewed by: {esc(who)}</span></figcaption></figure>""")
    stats = ""
    try:
        er = {}
        for k in ("pulled", "absorbed", "thin"):
            L = [r for r in reviews if r["group"] == "loser"]
            W = [r for r in reviews if r["group"] == "winner"]
            er[k] = (np.mean([x["events"][k] > 0 for x in L]) if L else 0, np.mean([x["events"][k] > 0 for x in W]) if W else 0)
        stats = ("<table class='narrow'><thead><tr><th>Event in the frame</th><th class=n>Losing trades</th>"
                 "<th class=n>Winning trades</th></tr></thead><tbody>" + "".join(
                     f"<tr><td>{k}</td><td class=n>{a:.0%}</td><td class=n>{b:.0%}</td></tr>" for k, (a, b) in er.items())
                 + "</tbody></table>")
    except Exception:
        pass
    return stats + '<div class="grid">' + "".join(cards) + "</div>"


def _proposals(cfg: dict) -> str:
    try:
        ps = approvals.list_proposals(cfg)
    except Exception:
        ps = []
    if not ps:
        return "<p>No proposals.</p>"
    li = "".join(f"<li><span class='tag'>{esc(p['status'])}</span> <b>#{p['id']}</b> from the {esc(p['source'])} agent: "
                 f"{esc(p['title'])}<br><span class='small muted'>{esc(p['rationale'][:300])}</span></li>" for p in ps[:8])
    return f"<ul class='plain'>{li}</ul>"


CSS = """
:root{color-scheme:light;--ink:#191919;--ink2:#555;--line:#e4e4e4;--bg:#fafaf8;--card:#fff;--accent:#257de0;
--good:#0a7d2c;--bad:#c62828}
*{box-sizing:border-box}body{margin:0;font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1080px;margin:0 auto;padding:0 20px 60px}header.hero{padding:56px 0 28px;border-bottom:1px solid var(--line)}
h1{font-size:44px;line-height:1.1;margin:0 0 10px;letter-spacing:-.02em}h1 span{color:var(--accent)}
h2{font-size:26px;margin:48px 0 6px;letter-spacing:-.01em}.lede{font-size:20px;color:var(--ink2);max-width:760px;margin:0 0 18px}
.pills span{display:inline-block;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:3px 12px;margin:0 6px 6px 0;font-size:14px}
.sub{color:var(--ink2);max-width:780px;margin:0 0 18px}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.step{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.step b{display:block;margin-bottom:4px}.step .num{color:var(--accent);font-weight:700;font-size:13px;letter-spacing:.05em}
.frames{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
figure{margin:0}.frames figure,.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
figure img{width:100%;display:block;image-rendering:pixelated;background:#000}
figcaption{padding:10px 12px;font-size:14px}.tag{display:inline-block;font-size:12px;background:#eef3fb;color:#1d5fa8;border-radius:4px;padding:1px 6px;margin-right:4px}
.legend{font-size:14px;color:var(--ink2);margin-top:10px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:baseline}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:15px;margin:8px 0}
table.narrow{width:auto;min-width:420px}th,td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:left}th{font-weight:600;background:#f4f4f2}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.neg{color:var(--bad)}.pos{color:var(--good)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:8px}
.chart{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 8px 0;margin:12px 0}
.callout{background:#fff8e6;border:1px solid #f2d48a;border-radius:10px;padding:14px 16px;margin:14px 0}
.badge{display:inline-block;border-radius:6px;padding:2px 10px;font-weight:600;font-size:14px;margin-left:8px}
.badge.pass{background:#e6f4ea;color:var(--good)}.badge.fail{background:#fdecea;color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:14px}
.small{font-size:14px}.muted{color:var(--ink2)}ul.plain{list-style:none;padding:0}ul.plain li{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:8px 0}
.rails{columns:2;gap:28px}.rails li{margin:0 0 8px;break-inside:avoid}
footer{border-top:1px solid var(--line);margin-top:56px;padding:20px 0;color:var(--ink2);font-size:14px}
a{color:var(--accent)}details{margin:8px 0}
@media (max-width:860px){.steps,.frames,.grid{grid-template-columns:1fr 1fr}.rails{columns:1}h1{font-size:34px}}
@media (max-width:560px){.steps,.frames,.grid{grid-template-columns:1fr}}
"""


def export_site(cfg: dict, out: str | Path = "site") -> Path:
    out = Path(out)
    out = out if out.is_absolute() else ROOT / out
    img = out / "img"
    if img.exists():
        shutil.rmtree(img)
    img.mkdir(parents=True)
    runs = list_runs(cfg)
    order = {"convlstm": 0, "deeplob": 1, "vit": 2}
    runs.sort(key=lambda r: order.get(_json(r / "metrics.json").get("arch"), 9))
    frames = _frames(cfg, img)
    frame_html = "".join(
        f"""<figure><img src="{f['src']}" alt="{esc(f['title'])}"><figcaption><span class="tag">{esc(f['tag'])}</span>
<b>{esc(f['title'])}</b><br><span class="small muted">{esc(f['note'])}</span></figcaption></figure>""" for f in frames)
    best = None
    for r in runs:
        bt = _json(r / "backtest" / "metrics.json")
        if bt and (best is None or bt.get("gross_pnl", -1e9) > best[1].get("gross_pnl", -1e9)):
            best = (r, bt)
    cost_note = ""
    if best:
        bt = best[1]
        cost_note = (f"<div class='callout'><b>The honest result.</b> The best model made "
                     f"{bt['avg_gross_bps']:+.1f} bps per trade before costs, but fees and slippage cost "
                     f"{bt['avg_cost_bps']:.1f} bps per trade, so it lost money overall. Short-horizon edges usually "
                     "die on costs. MarketLens.ai measures this up front instead of hiding it, and the Red Team will "
                     "not promote a model that loses money after costs.</div>")
    generated = time.strftime("%d %b %Y", time.gmtime())
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MarketLens.ai: trading from a video of the order book</title>
<meta name="description" content="Vision models read the live order book as a heatmap video; local LLM agents supervise risk, stress tests and post-mortems. Open source, paper trading only.">
<style>{CSS}</style>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
</head><body><main>
<header class="hero">
<h1>Market<span>Lens</span>.ai</h1>
<p class="lede">Trading from a <b>video of the order book</b> instead of price charts. Vision models read where liquidity sits and how it moves; LLM agents never predict prices, they supervise.</p>
<div class="pills"><span>Paper trading only</span><span>100% open source</span><span>Local LLMs (qwen3.5:4b via Ollama)</span><span>Human approves every change</span></div>
</header>

<h2>How it works</h2>
<div class="steps">
<div class="step"><span class="num">1 · RECORD</span><b>Live order book</b>The full Binance BTC/USDT book from the free public WebSocket, one snapshot a second, stored as Parquet.</div>
<div class="step"><span class="num">2 · SEE</span><b>Heatmap video</b>Price × time × resting size, plus trade prints. OpenCV finds walls and labels them pulled or absorbed.</div>
<div class="step"><span class="num">3 · PREDICT</span><b>Vision models</b>A ConvLSTM and a video transformer predict the next 30 s, benchmarked against the DeepLOB baseline.</div>
<div class="step"><span class="num">4 · SUPERVISE</span><b>LangGraph agents</b>Regime, Risk, Execution, Red Team and Post-mortem agents. Hard-coded risk rules the LLM cannot override.</div>
</div>

<h2>The order book as video</h2>
<p class="sub">Each frame is 64 seconds (left to right) by 64 price levels (high at the top). A resting order is a horizontal streak; the white line is the mid price.</p>
<div class="frames">{frame_html}</div>
<p class="legend"><i style="background:#2ecc40"></i>bids <i style="background:#e8423c"></i>asks <i style="background:#f2d400"></i>taker buys
<i style="background:#e040e0"></i>taker sells · boxes: <i style="background:#ff8000"></i>pulled <i style="background:#00c8ff"></i>absorbed <i style="background:#c8c8c8"></i>wall</p>

<h2>Does seeing the whole book help?</h2>
<p class="sub">Three models trained on the same 8-hour synthetic market with labelled spoofing, absorption and liquidity vacuums, scored on an untouched, time-ordered test split.</p>
{_models_table(runs)}
<div class="chart">{_equity_chart(runs)}</div>
{cost_note}

<h2>Red Team: trying to break the model</h2>
<p class="sub">Before any model can trade, the Red Team agent replays flash crashes, pumps, spoofing storms with fake walls, choppy and illiquid markets, and the worst hour of the real recording. Pass/fail is decided by code, not by the LLM.</p>
{_redteam(runs)}

<h2>Post-mortem: why did it lose?</h2>
<p class="sub">For every losing trade, the Post-mortem agent rebuilds the exact frame the model saw, marks liquidity events with computer vision, and has a local vision LLM explain the loss.</p>
{_postmortem(runs, img)}

<h2>What the agents asked for</h2>
<p class="sub">Agents can only propose. Nothing changes until a human approves it.</p>
{_proposals(cfg)}

<h2>Guard rails, by construction</h2>
<ul class="rails">
<li>The risk engine contains no LLM code; the LLM's explanations are logged, never read back.</li>
<li>The Regime agent's LLM can switch the model off, never on when the rules say off.</li>
<li>Position cap, daily loss cap with kill switch, trade-rate, spread and stale-data limits.</li>
<li>Config keys agents may touch are whitelisted, and every change waits for approval.</li>
<li>Chronological train/validation/test split with a purge gap; backtests use only the test split.</li>
<li>Taker fees on both sides, latency, and fills that walk the recorded book.</li>
</ul>
<div class="callout"><b>Caveats.</b> The synthetic market exists to test the pipeline end to end; its edge is planted and says nothing about real markets. Real-data results need weeks of recordings. Nothing here is investment advice, and MarketLens.ai never sends orders to an exchange.</div>

<footer>Snapshot generated {generated} by <code>python -m marketlens export-site</code>. Read-only.
Source: <a href="{REPO_URL}">{REPO_URL.replace('https://', '')}</a>.
Built with PyTorch, OpenCV, LangGraph, Ollama, DuckDB, ccxt and Plotly.</footer>
</main></body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    return out
