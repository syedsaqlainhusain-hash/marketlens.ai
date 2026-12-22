from __future__ import annotations

import numpy as np
import pytest
import torch

from marketlens.agents import approvals
from marketlens.agents.trading import CycleContext, PaperBroker, build_graph, run_cycle
from marketlens.backtest.engine import run_backtest, taker_fill
from marketlens.config import deep_merge, load_config
from marketlens.data import store, synthetic
from marketlens.models import nets
from marketlens.models.dataset import chrono_split, make_labels
from marketlens.regime import classify, regime_metrics
from marketlens.risk.rules import OrderIntent, RiskEngine, RiskLimits
from marketlens.vision.events import detect_in_clip, detect_walls
from marketlens.vision.heatmap import ClipBuilder, render


@pytest.fixture(scope="module")
def sim():
    return synthetic.simulate(synthetic.make_params("baseline", hours=1.0, seed=11))


@pytest.fixture()
def cfg(tmp_path):
    c = load_config(overrides=None)
    c["db_path"] = str(tmp_path / "t.sqlite")
    c["runs_dir"] = str(tmp_path / "runs")
    c["risk"]["kill_switch_file"] = str(tmp_path / "KILL")
    c["llm"]["enabled"] = False
    # tests never depend on the operator's .env endpoints
    c["llm"]["base_url"] = "http://localhost:11434/v1"
    c["llm"].pop("vision_base_url", None)
    return c


# ---------------------------------------------------------------- data
def test_parquet_roundtrip(sim, tmp_path):
    synthetic.save(sim, tmp_path / "ds")
    b = store.load_book(tmp_path / "ds")
    t = store.load_trades(tmp_path / "ds")
    assert np.allclose(b.mid, sim.book.mid)
    assert b.bid_bins.shape == sim.book.bid_bins.shape
    assert len(t) == len(sim.trades)
    assert store.dataset_summary(tmp_path / "ds")["snapshots"] == len(sim.book)


def test_nice_bin_size():
    assert store.nice_bin_size(100_000, 1.0) == 10.0
    assert store.nice_bin_size(44_980, 1.0) == 4.5


# ---------------------------------------------------------------- vision
def test_clip_shapes(sim):
    cb = ClipBuilder(sim.book, sim.trades)
    i = 1000
    assert cb.video(i).shape == (8, 4, 64, 8)
    assert cb.lob_features(i).shape == (64, 40)
    assert np.isfinite(cb.video(i)).all()
    img = render(cb.raw_clip(i), cb.mid_rows(i), boxes=detect_in_clip(cb.raw_clip(i)))
    assert img.ndim == 3 and img.dtype == np.uint8


def test_clip_uses_no_future_data(sim):
    cb = ClipBuilder(sim.book, sim.trades)
    i = 1500
    before = cb.raw_clip(i).copy()
    b2 = sim.book.slice(0, i + 1)
    cb2 = ClipBuilder(b2, sim.trades.between(-1, int(b2.ts[-1])))
    assert np.allclose(before, cb2.raw_clip(i))


def test_wall_detector_matches_ground_truth(sim):
    ev = detect_walls(sim.book, sim.trades)
    bs = sim.book.bin_size[0]
    spoofs = [e for e in sim.events if e["kind"] == "spoof"]
    hits = sum(any(abs(d.price - g["price"]) <= bs * 1.01 and abs(d.ts_end - g["ts_end"]) <= 5000
                   and d.kind == "pulled" for d in ev) for g in spoofs)
    assert spoofs and hits / len(spoofs) >= 0.7


# ---------------------------------------------------------------- models / labels
@pytest.mark.parametrize("arch", ["deeplob", "convlstm", "vit"])
def test_models_forward(arch, cfg):
    m = nets.build(arch, cfg)
    x = torch.randn(4, 64, 40) if m.input_kind == "lob" else torch.randn(4, 8, 4, 64, 8)
    assert m(x).shape == (4, 3)


def test_chrono_split_has_no_overlap():
    idx = np.arange(100, 5000, 2)
    tr, va, te = chrono_split(idx, 0.2, 0.2, purge=94)
    assert tr.max() < va.min() - 94 and va.max() < te.min() - 94


def test_labels():
    assert make_labels(np.array([-5.0, 0.0, 5.0]), 3.0).tolist() == [0, 1, 2]


# ---------------------------------------------------------------- risk
def limits(tmp_path, **kw):
    base = dict(max_position=0.02, max_daily_loss=50.0, max_trades_per_hour=3, max_spread_bps=5.0,
                max_data_age_s=5.0, kill_switch_file=str(tmp_path / "KILL"))
    return RiskLimits(**{**base, **kw})


def test_risk_position_limit_clips_and_blocks(tmp_path):
    r = RiskEngine(limits(tmp_path))
    d = r.check(OrderIntent(1, 0.05), 0, 1.0)
    assert d.approved and d.qty == pytest.approx(0.02)
    r.on_fill(0, 0.02)
    d = r.check(OrderIntent(1, 0.01), 1, 1.0)
    assert not d.approved and "position_limit" in d.reasons


def test_risk_closing_always_allowed_even_when_killed(tmp_path):
    r = RiskEngine(limits(tmp_path))
    r.on_fill(0, 0.02)
    (tmp_path / "KILL").write_text("x")
    r.trip("manual")
    assert not r.check(OrderIntent(1, 0.01), 1, 1.0).approved
    d = r.check(OrderIntent(-1, 0.05), 1, 99.0, data_age_s=99)
    assert d.approved and d.closing and d.qty == pytest.approx(0.02)


def test_risk_daily_loss_trips_and_resets_next_day(tmp_path):
    r = RiskEngine(limits(tmp_path))
    r.roll_day(0)
    assert r.mark(-60.0)
    assert not r.check(OrderIntent(1, 0.01), 10, 1.0).approved
    r.mark(0.0)
    r.roll_day(86_400_000 + 5)
    assert r.check(OrderIntent(1, 0.01), 86_400_000 + 10, 1.0).approved


def test_risk_spread_stale_and_rate(tmp_path):
    r = RiskEngine(limits(tmp_path))
    assert "spread_too_wide" in r.check(OrderIntent(1, 0.01), 0, 9.0).reasons
    assert "stale_data" in r.check(OrderIntent(1, 0.01), 0, 1.0, data_age_s=10).reasons
    for k in range(3):
        r.on_fill(k, 0.001)
        r.on_fill(k, -0.001)  # exits do not count toward the rate limit
    assert "trade_rate_limit" in r.check(OrderIntent(1, 0.001), 10, 1.0).reasons
    assert r.check(OrderIntent(1, 0.001), 3_600_000 + 10, 1.0).approved


# ---------------------------------------------------------------- backtest
def test_taker_fill_walks_book(sim):
    b = sim.book
    px = taker_fill(b, 100, 1, 1e-6)
    assert px == pytest.approx(b.top_ask_px[100, 0])
    big = taker_fill(b, 100, 1, float(b.top_ask_sz[100].sum()) * 2)
    assert big > b.top_ask_px[100, -1]


def test_backtest_costs_are_charged(sim, cfg):
    b = sim.book
    idx = np.arange(400, len(b) - 100, 5)
    fwd = b.mid[idx + 30] / b.mid[idx] - 1
    oracle = np.zeros((len(idx), 3))
    oracle[fwd > 0, 2] = 1
    oracle[fwd <= 0, 0] = 1
    c = deep_merge(cfg, {"risk": {"max_daily_loss": 1e9, "max_trades_per_hour": 10_000}})
    res = run_backtest(c, b, idx, oracle)
    m = res.metrics
    assert m["trades"] > 10 and m["gross_pnl"] > 0
    assert m["net_pnl"] == pytest.approx(m["gross_pnl"] - m["fees"], rel=1e-6)
    assert (res.trades["qty"] <= c["risk"]["max_position"] + 1e-12).all()


def test_regime_flags_crash():
    res = synthetic.simulate(synthetic.make_params("flash_crash", hours=0.5, seed=1))
    k = int(0.5 * len(res.book)) + 20
    assert classify(regime_metrics(res.book.mid[k - 300:k + 1]), load_config(overrides=None)) == "news"


# ---------------------------------------------------------------- approvals & agents
def test_proposals_need_approval(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(approvals, "OVERRIDES", tmp_path / "overrides.yaml")
    pid = approvals.propose(cfg, "test", "raise edge", {"type": "config", "set": {"backtest.entry_edge": 0.3}}, "why")
    assert not (tmp_path / "overrides.yaml").exists()
    approvals.decide(cfg, pid, True)
    assert "entry_edge: 0.3" in (tmp_path / "overrides.yaml").read_text()
    with pytest.raises(ValueError):
        approvals.decide(cfg, pid, False)
    with pytest.raises(ValueError):
        approvals.propose(cfg, "test", "bad", {"type": "config", "set": {"exchange": "x"}}, "why")


def test_trading_graph_cycle(cfg, sim):
    b = sim.book
    risk = RiskEngine(RiskLimits.from_cfg(cfg))
    ctx = CycleContext(cfg, risk, PaperBroker(5.0))
    g = build_graph()
    lv = {"ask_px": b.top_ask_px[500], "ask_sz": b.top_ask_sz[500], "bid_px": b.top_bid_px[500],
          "bid_sz": b.top_bid_sz[500]}
    ctx.update(b.mid[200:500], np.array([0.05, 0.15, 0.80]), lv)
    out = run_cycle(g, ctx, int(b.ts[500]), float(b.mid[500]), 0.5, 0.0)
    assert out["fill"]["side"] == 1 and ctx.broker.position == pytest.approx(0.01)
    # still inside the hold window: no new order
    out = run_cycle(g, ctx, int(b.ts[505]), float(b.mid[505]), 0.5, 0.0)
    assert out.get("intent") is None
    # after the hold window the position is closed
    out = run_cycle(g, ctx, int(b.ts[500]) + 31_000, float(b.mid[531]), 0.5, 0.0)
    assert out["fill"]["reason"] == "time" and ctx.broker.position == 0.0
    # spread too wide: blocked by hard rules, never executed
    out = run_cycle(g, ctx, int(b.ts[600]), float(b.mid[600]), 50.0, 0.0)
    assert out["decision"]["approved"] is False and "fill" not in out


def test_dotenv_loads_without_overriding_real_env(tmp_path, monkeypatch):
    from marketlens.config import load_dotenv
    env = tmp_path / ".env"
    env.write_text('# comment\nML_TEST_A="from-file"\nexport ML_TEST_B=file\nML_TEST_C=\n', encoding="utf-8")
    monkeypatch.delenv("ML_TEST_A", raising=False)
    monkeypatch.setenv("ML_TEST_B", "real")
    load_dotenv(env)
    import os
    assert os.environ["ML_TEST_A"] == "from-file"
    assert os.environ["ML_TEST_B"] == "real"  # a real env var always wins
    monkeypatch.delenv("ML_TEST_A"); monkeypatch.delenv("ML_TEST_C", raising=False)


def test_llm_sends_key_only_when_set(cfg, monkeypatch):
    from marketlens.agents.llm import LLM
    monkeypatch.delenv("MARKETLENS_LLM_KEY", raising=False)
    assert LLM(cfg).headers == {}
    monkeypatch.setenv("MARKETLENS_LLM_KEY", "test-key")
    assert LLM(cfg).headers == {"Authorization": "Bearer test-key"}


def test_maker_fill_needs_trade_through(sim):
    from marketlens.backtest.engine import maker_fill
    b = sim.book
    i0 = 200
    bid = float(b.top_bid_px[i0, 0])
    j = maker_fill(b, i0, 1, bid, timeout=600)
    if j is not None:  # filled only once the best bid went strictly below our buy limit
        assert b.top_bid_px[j, 0] < bid
        assert all(b.top_bid_px[k, 0] >= bid for k in range(i0 + 1, j))
    # a buy limit far below the market never fills within the timeout
    assert maker_fill(b, i0, 1, bid * 0.5, timeout=60) is None


def test_maker_execution_charges_maker_fees_and_reports_fills(sim, cfg):
    b = sim.book
    idx = np.arange(400, len(b) - 100, 5)
    fwd = b.mid[idx + 30] / b.mid[idx] - 1
    oracle = np.zeros((len(idx), 3))
    oracle[fwd > 0, 2] = 1
    oracle[fwd <= 0, 0] = 1
    c = deep_merge(cfg, {"risk": {"max_daily_loss": 1e9, "max_trades_per_hour": 10_000},
                         "backtest": {"execution": "maker", "maker_fee_bps": 2.0}})
    m = run_backtest(c, b, idx, oracle).metrics
    assert m["execution"] == "maker" and m["maker_posted"] > 0
    assert 0.0 <= m["maker_fill_rate"] <= 1.0
    assert m["net_pnl"] == pytest.approx(m["gross_pnl"] - m["fees"], rel=1e-6)
    # cheaper than taker on every fill: at most 2 bps (maker) + 5 bps (taker fallback) per round trip
    assert m["avg_cost_bps"] <= 7.0 + 1e-6


def test_llm_vision_endpoint_uses_its_own_key(cfg, monkeypatch):
    from marketlens.agents.llm import LLM
    monkeypatch.setenv("MARKETLENS_LLM_KEY", "text-key")
    monkeypatch.delenv("MARKETLENS_LLM_VISION_KEY", raising=False)
    same = LLM(cfg)  # no separate vision server: reuse the text key
    assert same._endpoint(True) == (same.base_url, {"Authorization": "Bearer text-key"})
    c = deep_merge(cfg, {"llm": {"vision_base_url": "https://vision.example/v1/"}})
    other = LLM(c)  # another server and no key of its own: never leak the text key to it
    assert other._endpoint(True) == ("https://vision.example/v1", {})
    monkeypatch.setenv("MARKETLENS_LLM_VISION_KEY", "vision-key")
    assert LLM(c)._endpoint(True)[1] == {"Authorization": "Bearer vision-key"}
    assert LLM(c)._endpoint(False)[1] == {"Authorization": "Bearer text-key"}


def test_llm_retries_overloaded_server(cfg, monkeypatch):
    import httpx
    from marketlens.agents.llm import LLM
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(url)
        code = 503 if len(calls) == 1 else 200
        return httpx.Response(code, json={"choices": [{"message": {"content": "ok"}}]},
                              request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", fake_post)
    llm = LLM(cfg)
    llm.RETRY_WAIT_S = (0.0, 0.0)
    r = llm._post("http://x/v1", {}, {})
    assert r.status_code == 200 and len(calls) == 2


def test_web_export_names_providers_without_leaking_keys(cfg, monkeypatch):
    import json
    from marketlens.web_export import _provider, llm_info
    assert _provider("https://api.groq.com/openai/v1") == "Groq"
    assert _provider("https://generativelanguage.googleapis.com/v1beta/openai") == "Gemini API"
    assert _provider("http://localhost:11434/v1") == "Ollama (local)"
    assert _provider("https://llm.example.org/v1") == "llm.example.org"
    monkeypatch.setenv("MARKETLENS_LLM_KEY", "secret-text-key")
    monkeypatch.setenv("MARKETLENS_LLM_VISION_KEY", "secret-vision-key")
    c = deep_merge(cfg, {"llm": {"base_url": "https://api.groq.com/openai/v1", "model": "m1",
                                 "vision_base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                                 "vision_model": "m2"}})
    info = llm_info(c)
    assert info == {"text_model": "m1", "text_provider": "Groq", "vision_model": "m2", "vision_provider": "Gemini API"}
    dumped = json.dumps(info)
    assert "secret" not in dumped and "http" not in dumped


def test_web_export_turns_llm_markdown_into_plain_lines(tmp_path):
    from marketlens.web_export import _md_lines, postmortem_summary
    md = "## Heading\n**Bold** start.\n\n*   first point\n- second `code`\n1. numbered\n"
    assert _md_lines(md) == ["Bold start.", "- first point", "- second code", "- numbered"]
    run = tmp_path / "run"
    run.mkdir()
    assert postmortem_summary(run) == []
    (run / "postmortem.md").write_text("# PM\n## Summary\nCosts dominate.\n* trade less\n\nProposals filed for approval: [1]\n",
                                       encoding="utf-8")
    assert postmortem_summary(run) == ["Costs dominate.", "- trade less"]


def test_web_export_summarises_the_latest_paper_session(cfg):
    from marketlens.web_export import paper_summary
    assert paper_summary(cfg) is None  # no database yet
    dec = [(1000, "s1", "choppy", 1), (6000, "s1", "news", 0), (11000, "s1", "choppy", 0), (16000, "s1", "-", 0)]
    fills = [(2000, "s1", "r", 1, 0.01, 100.0, 0.05, 0.01, -0.05, "model"),
             (7000, "s1", "r", -1, 0.01, 101.0, 0.05, 0.0, -0.04, "time")]
    with approvals.connect(cfg) as con:
        con.executemany("INSERT INTO paper_decisions (ts, session, regime, model_on) VALUES (?,?,?,?)", dec)
        con.executemany("INSERT INTO paper_fills (ts, session, run_id, side, qty, price, fee, position_after,"
                        " realized_pnl, reason) VALUES (?,?,?,?,?,?,?,?,?,?)", fills)
    p = paper_summary(cfg)
    assert p["session"] == "s1" and p["decisions"] == 4 and p["model_on"] == 1
    assert p["off_by_rules"] == 1 and p["off_by_llm"] == 1  # news = rules; choppy but off = the Regime LLM
    assert p["round_trips"] == 1 and p["exit_reasons"] == {"time": 1}
    assert p["realized_pnl"] == pytest.approx(-0.09) and p["fees"] == pytest.approx(0.10)
    assert p["equity"] == [[2000, -0.05], [7000, -0.09]]


def test_refresh_push_commits_only_website_data(tmp_path, monkeypatch):
    import subprocess
    from marketlens import refresh
    repo = tmp_path / "repo"
    (repo / "web" / "public").mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True)  # noqa: E731
    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    git("config", "commit.gpgsign", "false")
    (repo / "web" / "public" / "data.json").write_text("{}", encoding="utf-8")
    (repo / "secret.txt").write_text("staged but unrelated", encoding="utf-8")
    git("add", "secret.txt")
    monkeypatch.setattr(refresh, "ROOT", repo)
    with pytest.raises(SystemExit, match="push failed"):  # no remote in the test repo
        refresh.push_public("Refresh website data")
    files = git("show", "--name-only", "--format=", "HEAD").stdout.split()
    assert files == ["web/public/data.json"]
    assert "secret.txt" in git("diff", "--cached", "--name-only").stdout  # still staged, not committed
    assert refresh.push_public("again") == "website data unchanged: nothing to push"
