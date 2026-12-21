"""MarketLens.ai dashboard (Streamlit, Apache 2.0).

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from marketlens.agents import approvals  # noqa: E402
from marketlens.agents.llm import LLM  # noqa: E402
from marketlens.backtest.runner import list_runs  # noqa: E402
from marketlens.config import get, load_config, resolve  # noqa: E402
from marketlens.data.store import dataset_summary, load_book, load_trades  # noqa: E402
from marketlens.models.train import make_builder  # noqa: E402
from marketlens.vision.events import detect_in_clip  # noqa: E402
from marketlens.vision.heatmap import render  # noqa: E402

st.set_page_config(page_title="MarketLens.ai", layout="wide")
cfg = load_config()

# Reference palette, categorical slots in fixed order (validated light + dark).
SERIES = ["#257de0", "#f47230", "#00b894"]


def style(fig: go.Figure, height: int = 320, y_title: str = "") -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0), yaxis_title=y_title)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zerolinecolor="rgba(128,128,128,0.4)")
    return fig


def line(df: pd.DataFrame, x: str, ys: list[str], names: list[str] | None = None, y_title: str = "") -> go.Figure:
    fig = go.Figure()
    for k, y in enumerate(ys):
        fig.add_trace(go.Scatter(x=df[x], y=df[y], mode="lines", name=(names or ys)[k],
                                 line=dict(width=2, color=SERIES[k % len(SERIES)])))
    fig.update_layout(showlegend=len(ys) > 1)
    return style(fig, y_title=y_title)


def datasets() -> list[Path]:
    base = resolve(cfg["data_dir"])
    return sorted([p for p in base.glob("*/*") if list(p.glob("snapshots_*.parquet"))])


@st.cache_data(ttl=30, show_spinner=False)
def load_recent(path: str, hours: float, nfiles: int):
    s = dataset_summary(path)
    t0 = s["end_ms"] - int(hours * 3.6e6) if s["snapshots"] else None
    return load_book(path, t0=t0), load_trades(path, t0=t0 - 60_000 if t0 else None)


def db_frame(sql: str) -> pd.DataFrame:
    p = approvals.db_path(cfg)
    if not p.exists():
        return pd.DataFrame()
    with approvals.connect(cfg) as con:
        return pd.read_sql_query(sql, con)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("MarketLens.ai")
    st.caption(f"{cfg['exchange']} · {cfg['symbol']} · paper trading only")
    llm = LLM(cfg)
    st.markdown(f"**Local LLM:** {llm.status()}")
    st.markdown(f"**Promoted model:** {approvals.live_run(cfg) or 'none'}")
    kill = resolve(get(cfg, "risk.kill_switch_file", "data/KILL"))
    if kill.exists():
        st.error("Kill switch ON: no new positions")
        if st.button("Turn kill switch off"):
            kill.unlink(missing_ok=True)
            st.rerun()
    else:
        st.success("Kill switch off")
        if st.button("Engage kill switch", type="primary"):
            kill.parent.mkdir(parents=True, exist_ok=True)
            kill.write_text("engaged from dashboard\n")
            st.rerun()
    pending = approvals.list_proposals(cfg, "pending")
    st.markdown(f"**Pending approvals:** {len(pending)}")
    st.markdown("**Datasets**")
    for d in datasets():
        s = dataset_summary(d)
        st.caption(f"{d.parent.name}/{d.name}: {s['hours']:.1f} h, {s['snapshots']:,} snapshots")

tabs = st.tabs(["Order-book video", "Models & backtests", "Red Team", "Post-mortems", "Approvals",
                "Paper trading", "Agent log"])

# ------------------------------------------------------------------ order book video
with tabs[0]:
    ds = datasets()
    if not ds:
        st.info("No data yet. Run `python -m marketlens record` or `python -m marketlens synth`.")
    else:
        c1, c2 = st.columns([3, 1])
        choice = c1.selectbox("Dataset", ds, format_func=lambda p: f"{p.parent.name}/{p.name}")
        hours = c2.number_input("Hours to load", 0.1, 24.0, 1.0, 0.5)
        book, trades = load_recent(str(choice), hours, len(list(choice.glob("snapshots_*.parquet"))))
        b = make_builder(cfg, book, trades)
        if len(book) <= b.min_index:
            st.warning(f"Need at least {b.min_index + 1} snapshots; have {len(book)}.")
        else:
            i = st.slider("Decision snapshot", b.min_index, len(book) - 1, len(book) - 1)
            raw = b.raw_clip(i)
            boxes = detect_in_clip(raw)
            img = render(raw, b.mid_rows(i), scale=7, boxes=boxes)
            l, r = st.columns([1, 1])
            l.image(img[:, :, ::-1], caption="Price up, time right. Green = bids, red = asks, yellow = taker buys, "
                    "magenta = taker sells, white = mid. Boxes: orange pulled, cyan absorbed, grey wall, "
                    "pink thin zone.")
            r.markdown("**Detected in this frame**")
            r.dataframe(pd.DataFrame(boxes) if boxes else pd.DataFrame({"result": ["nothing detected"]}),
                        hide_index=True, width="stretch")
            m = pd.DataFrame({"time": pd.to_datetime(book.ts, unit="ms"), "mid": book.mid})
            fig = line(m, "time", ["mid"], y_title="mid price")
            fig.add_vline(x=m["time"].iloc[i], line_width=1, line_dash="dot", line_color="gray")
            r.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ models
with tabs[1]:
    runs = list_runs(cfg)
    if not runs:
        st.info("No trained models. Run `python -m marketlens demo` or `python -m marketlens train`.")
    else:
        rows = []
        for rd in runs:
            m = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
            bt_p = rd / "backtest" / "metrics.json"
            bt = json.loads(bt_p.read_text()) if bt_p.exists() else {}
            rows.append({"run": rd.name, "arch": m.get("arch"), "test acc": m.get("test", {}).get("accuracy"),
                         "majority": m.get("test", {}).get("majority_baseline"),
                         "macro F1": m.get("test", {}).get("macro_f1"), "trades": bt.get("trades"),
                         "gross PnL": bt.get("gross_pnl"), "fees": bt.get("fees"), "net PnL": bt.get("net_pnl"),
                         "gross bps/trade": bt.get("avg_gross_bps"), "cost bps/trade": bt.get("avg_cost_bps"),
                         "max DD": bt.get("max_drawdown")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        sel = st.selectbox("Run", [r.name for r in runs], index=len(runs) - 1)
        rd = resolve(cfg["runs_dir"]) / sel
        eq_p = rd / "backtest" / "equity.parquet"
        if eq_p.exists():
            eq = pd.read_parquet(eq_p)
            eq["time"] = pd.to_datetime(eq["ts"], unit="ms")
            st.markdown("**Backtest equity, net of fees and slippage (quote currency)**")
            st.plotly_chart(line(eq, "time", ["equity"], y_title="PnL"), width="stretch")
            tr = pd.read_parquet(rd / "backtest" / "trades.parquet")
            with st.expander(f"{len(tr)} trades"):
                st.dataframe(tr, hide_index=True, width="stretch")
        else:
            st.caption(f"Not backtested yet: `python -m marketlens backtest --run {sel}`")
        mp = rd / "metrics.json"
        if mp.exists():
            h = pd.DataFrame(json.loads(mp.read_text())["history"])
            st.markdown("**Training curve**")
            st.plotly_chart(line(h, "epoch", ["train_loss", "val_loss"], ["train loss", "validation loss"],
                                 y_title="cross-entropy"), width="stretch")

# ------------------------------------------------------------------ red team
with tabs[2]:
    reps = [r for r in list_runs(cfg) if (r / "redteam.md").exists()]
    if not reps:
        st.info("No red-team reports. Run `python -m marketlens redteam --run <run>`.")
    for rd in reversed(reps):
        with st.expander(rd.name, expanded=rd == reps[-1]):
            st.markdown((rd / "redteam.md").read_text(encoding="utf-8"))

# ------------------------------------------------------------------ post-mortems
with tabs[3]:
    pms = [r for r in list_runs(cfg) if (r / "postmortem.md").exists()]
    if not pms:
        st.info("No post-mortems. Run `python -m marketlens postmortem --run <run>`.")
    for rd in reversed(pms):
        with st.expander(rd.name, expanded=rd == pms[-1]):
            st.markdown((rd / "postmortem.md").read_text(encoding="utf-8"))
            imgs = sorted((rd / "postmortem").glob("loser_*.png"))
            cols = st.columns(4)
            for k, im in enumerate(imgs):
                cols[k % 4].image(str(im), caption=im.name)

# ------------------------------------------------------------------ approvals
with tabs[4]:
    st.caption("Agents can only propose. Nothing changes until you approve it here or with "
               "`python -m marketlens approve <id>`.")
    pend = approvals.list_proposals(cfg, "pending")
    if not pend:
        st.success("Nothing waiting for approval.")
    for p in pend:
        with st.container(border=True):
            st.markdown(f"**#{p['id']} · {p['title']}**  \n_from {p['source']} agent_")
            st.code(json.dumps(p["change"], indent=2), language="json")
            st.write(p["rationale"])
            a, r, _ = st.columns([1, 1, 6])
            if a.button("Approve", key=f"a{p['id']}", type="primary"):
                approvals.decide(cfg, p["id"], True, by="dashboard")
                st.rerun()
            if r.button("Reject", key=f"r{p['id']}"):
                approvals.decide(cfg, p["id"], False, by="dashboard")
                st.rerun()
    hist = [p for p in approvals.list_proposals(cfg) if p["status"] != "pending"]
    if hist:
        st.markdown("**History**")
        st.dataframe(pd.DataFrame(hist)[["id", "status", "source", "title", "decided_by"]], hide_index=True,
                     width="stretch")

# ------------------------------------------------------------------ paper trading
with tabs[5]:
    fills = db_frame("SELECT * FROM paper_fills ORDER BY ts")
    dec = db_frame("SELECT * FROM paper_decisions ORDER BY ts DESC LIMIT 2000")
    if fills.empty and dec.empty:
        st.info("No paper trading yet. Run `python -m marketlens paper` after promoting a model.")
    else:
        sessions = sorted(set(dec.get("session", pd.Series(dtype=str))) | set(fills.get("session", pd.Series(dtype=str))))
        sess = st.selectbox("Session", sessions, index=len(sessions) - 1)
        f = fills[fills["session"] == sess].copy() if not fills.empty else fills
        d = dec[dec["session"] == sess].sort_values("ts").copy() if not dec.empty else dec
        c = st.columns(4)
        c[0].metric("Fills", len(f))
        c[1].metric("Realized PnL", f"{f['realized_pnl'].sum():.2f}" if len(f) else "0.00")
        c[2].metric("Avg slippage (bps)", f"{f['slippage_bps'].mean():.2f}" if len(f) else "-")
        c[3].metric("Blocked by risk", int(d["action"].str.contains("blocked").sum()) if len(d) else 0)
        if len(f):
            f["time"] = pd.to_datetime(f["ts"], unit="ms")
            f["cum_pnl"] = f["realized_pnl"].cumsum()
            st.markdown("**Cumulative realized PnL (paper)**")
            st.plotly_chart(line(f, "time", ["cum_pnl"], y_title="PnL"), width="stretch")
        if len(d):
            d["time"] = pd.to_datetime(d["ts"], unit="ms")
            st.markdown("**Model probabilities**")
            st.plotly_chart(line(d.dropna(subset=["p_up"]), "time", ["p_down", "p_flat", "p_up"],
                                 ["down", "flat", "up"], y_title="probability"), width="stretch")
            st.dataframe(d.sort_values("ts", ascending=False).head(200), hide_index=True, width="stretch")

# ------------------------------------------------------------------ agent log
with tabs[6]:
    log_df = db_frame("SELECT ts, agent, kind, message, payload FROM agent_log ORDER BY id DESC LIMIT 500")
    if log_df.empty:
        st.info("No agent activity yet.")
    else:
        log_df["ts"] = pd.to_datetime(log_df["ts"], unit="s")
        st.dataframe(log_df, hide_index=True, width="stretch")
