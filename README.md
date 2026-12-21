# MarketLens.ai

Trading from a *video* of the order book instead of price charts.

MarketLens.ai turns the live limit order book into a heatmap video (price × time, brightness = resting size,
plus taker buy/sell prints). A vision model predicts the next 30 s direction from those clips. LLM agents
never predict prices: they supervise (regime switch, risk explanations, stress tests, post-mortems), and
every change they want goes through a human approval queue.

**Paper trading only.** No code path sends an order to an exchange. In India, live API algos have needed
exchange approval through your broker under SEBI's retail algo framework since 1 April 2026. Keep this to
paper trading until it holds up after costs for at least a month.

Everything is open source and runs locally. No paid APIs.

## Layout

```
config.yaml                 all parameters (approved agent changes go to config.overrides.yaml)
marketlens/
  data/recorder.py          ccxt.pro WebSocket -> 1 s snapshots -> Parquet (binned absolute price grid)
  data/synthetic.py         LOB simulator with labelled spoofs, absorptions, thin zones and crash scenarios
  data/store.py             Parquet + DuckDB storage
  vision/heatmap.py         clips (K frames x 4 channels x 64 price bins x 8 steps), OpenCV rendering
  vision/events.py          pulled vs absorbed wall detection (episode tracker + OpenCV connected components)
  models/nets.py            DeepLOB baseline, ConvLSTM, small video transformer (PyTorch, from scratch)
  models/train.py           chronological purged split, class weights, hard-example / event oversampling
  backtest/engine.py        event-driven backtest: latency, book-walking taker fills, fees, hard risk rules
  risk/rules.py             hard-coded risk engine: position cap, daily loss cap + kill switch, rate, spread, stale data
  regime.py                 trending / choppy / news classifier
  agents/trading.py         LangGraph: Regime -> signal -> Risk -> Execution (paper)
  agents/redteam.py         LangGraph: plan -> attack -> judge -> report -> propose promotion
  agents/postmortem.py      LangGraph: collect losers -> inspect frames (CV + vision LLM) -> aggregate -> suggest
  agents/approvals.py       SQLite approval queue, ntfy push, config overrides, model promotion
  agents/llm.py             OpenAI-compatible client for Ollama / vLLM / llama.cpp, with deterministic fallbacks
  live/paper.py             live paper-trading loop
dashboard/app.py            Streamlit dashboard
tests/                      pytest suite
```

## Quick start (Windows, this machine)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt

.\.venv\Scripts\python -m pytest                       # 19 tests
.\.venv\Scripts\python -m marketlens record            # start collecting real data NOW (leave it running)
.\.venv\Scripts\python -m marketlens demo              # synthetic end-to-end: ~30-45 min on a laptop CPU
.\.venv\Scripts\streamlit run dashboard\app.py         # http://localhost:8501
```

## Daily workflow

```powershell
python -m marketlens record                               # 24/7, writes data/raw/binance_BTCUSDT/
python -m marketlens events --data data/raw/binance_BTCUSDT   # label pulled / absorbed walls
python -m marketlens train --data data/raw/binance_BTCUSDT --arch convlstm
python -m marketlens backtest --run latest                # untouched test split, with fees + slippage
python -m marketlens compare                              # beat DeepLOB or don't ship
python -m marketlens redteam --run latest                 # stress tests; files a promotion proposal if it passes
python -m marketlens postmortem --run latest              # losing trades vs their frames -> proposals
python -m marketlens proposals                            # what the agents want
python -m marketlens approve 3                            # you decide
python -m marketlens paper --minutes 60                   # live paper trading with the promoted model
python -m marketlens kill on                              # manual kill switch (also in the dashboard)
```

## Public showcase site (Vercel)

The Streamlit dashboard needs a long-running server, so it cannot run on Vercel. Instead,
`export-site` writes a static, read-only snapshot of real pipeline outputs (frames, model comparison,
equity curves, Red Team verdict, Post-mortem reviews) to `site/`. It has no controls, so publishing it
cannot approve anything.

```powershell
python -m marketlens export-site          # regenerate site/ after new runs
python -m http.server -d site 8000        # preview at http://localhost:8000
git add site; git commit -m "Update showcase"; git push
```

Deploy once: on vercel.com choose **Add New → Project**, import this GitHub repo, keep the settings
(`vercel.json` serves `site/` with no build step) and press **Deploy**. Every push to `main` then
redeploys. Or, from this folder: `npx vercel` (preview) and `npx vercel --prod`.

## Local LLM (optional, recommended)

The agents work without an LLM: each has a deterministic fallback. With one, the Regime agent can relabel
or switch the model off, the Risk agent explains blocks, the Red Team designs extra scenarios (within
validated bounds), and the Post-mortem agent looks at the actual frames.

This laptop has 15 GB RAM and no discrete GPU, so use small models on CPU:

```powershell
winget install Ollama.Ollama
ollama pull qwen3.5:4b        # agents + frame review: reads images (Apache 2.0)
python -m marketlens llm      # check
```

On a 16 GB+ GPU, switch `llm.model` in config.yaml to a bigger open-weight model, served by vLLM or
llama.cpp (same API).

## Guard rails (by construction)

* The RiskEngine has no LLM code. The LLM's explanation text is logged and never read back.
* The Regime agent's LLM can switch the model **off**, never on when the rules say off.
* Agents can only *propose*. Config keys are whitelisted, and nothing changes until a human approves.
* Only a model a human promoted (runs/LIVE) paper-trades, unless you pass `--run` yourself.
* Red Team pass needs: positive net PnL after costs on baseline, drawdown cap, position cap and loss cap in every scenario.
* Train/val/test splits are chronological with a purge gap, and the backtest uses only the test split.

## Honest caveats

* The synthetic market exists to test the pipeline end to end. Its edge is planted. Results on it say
  nothing about real markets.
* Short-horizon edges usually vanish after fees (5 bps taker per side here) and slippage. The backtest
  prints gross vs cost vs net per trade so you can see this directly.
* You need weeks of recorded data before training on real data means much.
* For queue-aware fills on L2/L3 data, port the strategy to hftbacktest. For exchange testnets, use
  NautilusTrader adapters. Both are listed as next steps, not wired in.
