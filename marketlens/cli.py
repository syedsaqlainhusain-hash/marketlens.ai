"""MarketLens.ai command line.

  python -m marketlens record   [--minutes N]            record the live order book (runs 24/7 if no limit)
  python -m marketlens synth    [--hours H --scenario S]  generate a synthetic dataset
  python -m marketlens events   --data DIR                detect pulled / absorbed walls
  python -m marketlens render   --data DIR --index I      render one heatmap frame to PNG
  python -m marketlens train    --data DIR --arch A       train deeplob | convlstm | vit
  python -m marketlens backtest --run RUN [--data DIR] [--execution maker]
                                                          backtest on the untouched test split
  python -m marketlens compare                            table of all runs
  python -m marketlens redteam  --run RUN                 stress-test a model (Red Team agent)
  python -m marketlens postmortem --run RUN               review losing trades (Post-mortem agent)
  python -m marketlens proposals [--all]                  list pending approvals
  python -m marketlens approve ID | reject ID             decide a proposal
  python -m marketlens paper    [--run RUN --minutes N]   live paper trading with the agent graph
  python -m marketlens kill on|off                        manual kill switch
  python -m marketlens llm                                check the local LLM server
  python -m marketlens export-web [--run RUN]             model (ONNX) + research data for the web app (Vercel)
  python -m marketlens refresh-site [--paper-minutes N] [--push]
                                                          run the agents, export, optionally push to redeploy
  python -m marketlens demo                               synth -> train x3 -> backtest -> red team -> post-mortem
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import deep_merge, get, load_config, resolve


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "ccxt", "asyncio", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _run_dir(cfg: dict, run: str) -> Path:
    p = Path(run)
    if p.exists():
        return p
    p = resolve(cfg["runs_dir"]) / run
    if not p.exists():
        if run == "latest":
            from .backtest.runner import list_runs
            runs = list_runs(cfg)
            if not runs:
                raise SystemExit("no runs yet: train a model first")
            return runs[-1]
        raise SystemExit(f"run {run!r} not found in {resolve(cfg['runs_dir'])}")
    return p


def cmd_record(cfg, a):
    from .data.recorder import record, run_async
    if a.exchange:
        cfg["exchange"] = a.exchange
    if a.symbol:
        cfg["symbol"] = a.symbol
    try:
        out = run_async(record(cfg, a.minutes))
    except KeyboardInterrupt:
        return print("stopped")
    print(f"recorded to {out}")


def cmd_synth(cfg, a):
    from .data import synthetic
    p = synthetic.make_params(a.scenario, hours=a.hours, seed=a.seed)
    res = synthetic.simulate(p)
    out = resolve(cfg["data_dir"]) / "synthetic" / (a.name or f"{a.scenario}_s{a.seed}")
    synthetic.save(res, out)
    from collections import Counter
    print(f"{len(res.book)} snapshots, {len(res.trades)} trades, events {dict(Counter(e['kind'] for e in res.events))}"
          f" -> {out}")


def cmd_events(cfg, a):
    from .data.store import load_book, load_trades
    from .vision.events import detect_walls, events_frame
    book, trades = load_book(a.data), load_trades(a.data)
    df = events_frame(detect_walls(book, trades))
    out = Path(a.data) / "detected_events.parquet"
    if len(df):
        df.to_parquet(out)
        print(df.groupby(["kind", "side"]).size().to_string())
        print(f"-> {out}")
    else:
        print("no walls detected")


def cmd_render(cfg, a):
    from .data.store import load_book, load_trades
    from .models.train import make_builder
    from .vision.events import detect_in_clip
    from .vision.heatmap import render, save_png
    book, trades = load_book(a.data), load_trades(a.data)
    b = make_builder(cfg, book, trades)
    i = a.index if a.index >= 0 else len(book) + a.index
    i = max(i, b.min_index)
    raw = b.raw_clip(i)
    boxes = detect_in_clip(raw)
    out = save_png(render(raw, b.mid_rows(i), boxes=boxes, title=f"{Path(a.data).name} i={i}"),
                   a.out or resolve(cfg["data_dir"]) / "frames" / f"{Path(a.data).name}_{i}.png")
    print(f"{[(x['kind'], x['side']) for x in boxes]} -> {out}")


def cmd_train(cfg, a):
    from .models.train import train
    run = train(cfg, a.data, arch=a.arch, run_name=a.name, epochs=a.epochs)
    m = json.loads((run / "metrics.json").read_text())
    print(json.dumps({"run": run.name, "test": {k: m["test"][k] for k in
                                                ("accuracy", "macro_f1", "majority_baseline", "directional_precision")}},
                     indent=2))


def cmd_backtest(cfg, a):
    from .backtest.runner import backtest_run
    if a.execution:
        cfg = deep_merge(cfg, {"backtest": {"execution": a.execution}})
    m = backtest_run(cfg, _run_dir(cfg, a.run), a.data)
    keys = ["execution", "trades", "net_pnl", "gross_pnl", "fees", "win_rate", "avg_gross_bps", "avg_cost_bps",
            "avg_net_bps", "max_drawdown", "sharpe_per_trade", "regime_skips", "risk_rejections", "test_split_only",
            "maker_posted", "maker_unfilled", "exit_taker_fallbacks", "maker_fill_rate"]
    m = {k: m[k] for k in keys if k in m}
    print(json.dumps(m, indent=2))


def cmd_compare(cfg, a):
    import pandas as pd
    from .backtest.runner import list_runs
    rows = []
    for r in list_runs(cfg):
        m = json.loads((r / "metrics.json").read_text()) if (r / "metrics.json").exists() else {}
        bt = json.loads((r / "backtest" / "metrics.json").read_text()) if (r / "backtest" / "metrics.json").exists() else {}
        rows.append({"run": r.name, "arch": m.get("arch"), "test_acc": m.get("test", {}).get("accuracy"),
                     "majority": m.get("test", {}).get("majority_baseline"),
                     "macro_f1": m.get("test", {}).get("macro_f1"), "bt_trades": bt.get("trades"),
                     "gross": bt.get("gross_pnl"), "net": bt.get("net_pnl"), "max_dd": bt.get("max_drawdown"),
                     "redteam": "PASS" if (r / "redteam.json").exists() and json.loads(
                         (r / "redteam.json").read_text())["verdict"]["passed"] else
                     ("FAIL" if (r / "redteam.json").exists() else "-")})
    if not rows:
        return print("no runs")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(pd.DataFrame(rows).to_string(index=False))


def cmd_redteam(cfg, a):
    from .agents import redteam
    out = redteam.run(cfg, _run_dir(cfg, a.run))
    print(out["report"])
    if out.get("proposal_id"):
        print(f"\nPromotion proposal #{out['proposal_id']} awaits approval: python -m marketlens approve "
              f"{out['proposal_id']}")


def cmd_postmortem(cfg, a):
    from .agents import postmortem
    out = postmortem.run(cfg, _run_dir(cfg, a.run), a.max_losers)
    print(out["report"])


def cmd_proposals(cfg, a):
    from .agents.approvals import list_proposals
    rows = list_proposals(cfg, None if a.all else "pending")
    if not rows:
        return print("no pending proposals")
    for r in rows:
        print(f"#{r['id']} [{r['status']}] from {r['source']}: {r['title']}\n    change: {r['change']}\n"
              f"    why: {r['rationale']}\n")


def cmd_decide(cfg, a, approve: bool):
    from .agents.approvals import decide
    print(decide(cfg, a.id, approve, by=a.by, note=a.note or ""))


def cmd_paper(cfg, a):
    from .data.recorder import run_async
    from .live.paper import paper_trade
    try:
        print(run_async(paper_trade(cfg, a.run, a.minutes)))
    except KeyboardInterrupt:
        print("stopped")


def cmd_kill(cfg, a):
    p = resolve(get(cfg, "risk.kill_switch_file", "data/KILL"))
    if a.state == "on":
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("manual kill switch\n")
        print(f"kill switch ON ({p}): no new positions will be opened")
    else:
        p.unlink(missing_ok=True)
        print("kill switch OFF")


def cmd_llm(cfg, a):
    from .agents.llm import LLM
    llm = LLM(cfg)
    print("status:", llm.status())
    if llm.available():
        print("reply:", llm.chat("Reply with one short sentence.", "Say hello to the MarketLens.ai operator."))
    else:
        print("Agents will use their deterministic fallbacks. To enable: install Ollama, then "
              f"`ollama pull {llm.model}`" + (f" and `ollama pull {llm.vision_model}`" if llm.vision_model else ""))


def cmd_export_web(cfg, a):
    from .web_export import export_web
    r = export_web(cfg, a.run)
    print(f"web/public updated: model {r['model']['run_id']} (ONNX), {r['models']} models in research.json, "
          f"{r['images']} images.\nCheck the browser port: cd web; npm run check. Preview: npm run build; npm start")


def cmd_refresh_site(cfg, a):
    from .refresh import refresh_site
    out = refresh_site(cfg, a.run, a.paper_minutes, a.skip_agents, a.push)
    print(f"refreshed from {out['run']} in {out['minutes']} min")
    for step in out["steps"]:
        print("  " + step)
    if "git" in out:
        print(out["git"])
    else:
        print("Review web/public, then: python -m marketlens refresh-site --skip-agents --push  (or commit it yourself)")


def cmd_demo(cfg, a):
    """End-to-end on synthetic data, so the whole system can be seen working today."""
    from .agents import postmortem, redteam
    from .backtest.runner import backtest_run
    from .data import synthetic
    from .models.train import train
    ds = resolve(cfg["data_dir"]) / "synthetic" / "demo"
    if not (ds / "snapshots_000.parquet").exists() or a.fresh:
        print(f"[1/5] simulating {a.hours} h of synthetic order book ...")
        synthetic.save(synthetic.simulate(synthetic.make_params("baseline", hours=a.hours, seed=a.seed)), ds)
    results = {}
    for arch in a.archs.split(","):
        print(f"[2/5] training {arch} ...")
        run = train(cfg, ds, arch=arch, run_name=f"demo_{arch}", epochs=a.epochs)
        print(f"[3/5] backtesting {arch} on the untouched test split ...")
        results[arch] = (run, backtest_run(cfg, run))
    best_arch = max(results, key=lambda k: results[k][1]["net_pnl"])
    best = results[best_arch][0]
    print(f"[4/5] red team on best model ({best_arch}) ...")
    rt = redteam.run(cfg, best)
    print(f"[5/5] post-mortem on {best_arch} ...")
    postmortem.run(cfg, best)
    cmd_compare(cfg, a)
    print("\n" + rt["report"].split("## Analysis")[0])
    cmd_proposals(cfg, argparse.Namespace(all=False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="marketlens", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("record"); s.add_argument("--minutes", type=float); s.add_argument("--exchange"); s.add_argument("--symbol")
    s = sub.add_parser("synth"); s.add_argument("--hours", type=float, default=6.0); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--scenario", default="baseline"); s.add_argument("--name")
    s = sub.add_parser("events"); s.add_argument("--data", required=True)
    s = sub.add_parser("render"); s.add_argument("--data", required=True); s.add_argument("--index", type=int, default=-1)
    s.add_argument("--out")
    s = sub.add_parser("train"); s.add_argument("--data", required=True); s.add_argument("--arch")
    s.add_argument("--name"); s.add_argument("--epochs", type=int)
    s = sub.add_parser("backtest"); s.add_argument("--run", default="latest"); s.add_argument("--data")
    s.add_argument("--execution", choices=["taker", "maker"], help="override backtest.execution for this run")
    sub.add_parser("compare")
    s = sub.add_parser("redteam"); s.add_argument("--run", default="latest")
    s = sub.add_parser("postmortem"); s.add_argument("--run", default="latest"); s.add_argument("--max-losers", type=int, default=12)
    s = sub.add_parser("proposals"); s.add_argument("--all", action="store_true")
    for name in ("approve", "reject"):
        s = sub.add_parser(name); s.add_argument("id", type=int); s.add_argument("--by", default="human")
        s.add_argument("--note")
    s = sub.add_parser("paper"); s.add_argument("--run"); s.add_argument("--minutes", type=float)
    s = sub.add_parser("kill"); s.add_argument("state", choices=["on", "off"])
    sub.add_parser("llm")
    s = sub.add_parser("export-web"); s.add_argument("--run")
    s = sub.add_parser("refresh-site"); s.add_argument("--run")
    s.add_argument("--paper-minutes", type=float, default=0.0, help="also run a live paper session first")
    s.add_argument("--skip-agents", action="store_true", help="only re-export (no Red Team / Post-mortem)")
    s.add_argument("--push", action="store_true", help="commit web/public only and git push")
    s = sub.add_parser("demo"); s.add_argument("--hours", type=float, default=8.0); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--epochs", type=int); s.add_argument("--archs", default="deeplob,convlstm,vit")
    s.add_argument("--fresh", action="store_true")

    a = ap.parse_args(argv)
    # LLM replies contain characters the Windows console code page cannot print (e.g. non-breaking hyphens)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    _setup_logging(a.verbose)
    cfg = load_config(a.config)
    handlers = {"record": cmd_record, "synth": cmd_synth, "events": cmd_events, "render": cmd_render,
                "train": cmd_train, "backtest": cmd_backtest, "compare": cmd_compare, "redteam": cmd_redteam,
                "postmortem": cmd_postmortem, "proposals": cmd_proposals, "paper": cmd_paper, "kill": cmd_kill,
                "llm": cmd_llm, "demo": cmd_demo, "export-web": cmd_export_web, "refresh-site": cmd_refresh_site,
                "approve": lambda c, x: cmd_decide(c, x, True), "reject": lambda c, x: cmd_decide(c, x, False)}
    handlers[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())
