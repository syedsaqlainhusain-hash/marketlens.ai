# MarketLens.ai

[![Python tests](https://github.com/syedsaqlainhusain-hash/marketlens.ai/actions/workflows/python.yml/badge.svg)](https://github.com/syedsaqlainhusain-hash/marketlens.ai/actions/workflows/python.yml)
[![Web app](https://github.com/syedsaqlainhusain-hash/marketlens.ai/actions/workflows/web.yml/badge.svg)](https://github.com/syedsaqlainhusain-hash/marketlens.ai/actions/workflows/web.yml)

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
  web_export.py             ONNX export of the best heatmap model + research data for the web app
dashboard/app.py            Streamlit dashboard (private: has the approve buttons)
web/                        public Next.js app for Vercel: live heatmap + in-browser model, research page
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
python -m marketlens backtest --run latest --execution maker   # what-if: limit orders (fill on trade-through)
python -m marketlens compare                              # beat DeepLOB or don't ship
python -m marketlens redteam --run latest                 # stress tests; files a promotion proposal if it passes
python -m marketlens postmortem --run latest              # losing trades vs their frames -> proposals
python -m marketlens proposals                            # what the agents want
python -m marketlens approve 3                            # you decide
python -m marketlens paper --minutes 60                   # live paper trading with the promoted model
python -m marketlens kill on                              # manual kill switch (also in the dashboard)
```

Why the backtests lose money: the fee is small (0.05% per side as a futures taker), but the move the model
catches is just as small. `export-web` replays the saved test signals at other fee levels and puts the
table on the Research page, with the break-even fee (about 0.025% per side for the demo ConvLSTM).
Limit orders pay less but only fill when price trades through them, so they also give up part of the gross
profit. The fix is a bigger edge per trade, not a smaller fee: the backtest never assumes fees you cannot get.

## Public web app (Vercel)

The Streamlit dashboard needs a long-running server and can approve changes, so it stays private.
The public site is the Next.js app in `web/`, and it needs no server of its own:

- **Live**: pick a market (BTC, ETH, SOL, BNB or XRP against USDT). Each visitor's browser opens
  Binance's public market-data WebSocket, builds the same 64 s heatmap clip as the Python code, draws it,
  finds pulled/absorbed walls, and runs the ConvLSTM with ONNX Runtime Web (WASM). Every prediction is
  scored 30 s later against the real price. No API keys, no account, no orders. The demo model was
  trained on synthetic Bitcoin-like data, so expect it to be weak, and weaker still on other coins.
- **Research**: model comparison, equity curves, what fees and order type do to the result, Red Team
  verdict, Post-mortem frames and pending proposals, exported from your local runs.

Markets live in `web/lib/markets.ts`. Forex is not offered: it has no public central order book, and
free forex feeds give quotes, not depth.

`web/tests/check-port.ts` checks that the TypeScript clip builder, detector and ONNX model match
the Python/PyTorch originals on an exported fixture.

```powershell
python -m marketlens export-web           # after new runs: web/public/models + data + img
cd web
npm install
npm run check                             # TypeScript port == Python
npm run dev                               # http://localhost:3000
git add web; git commit -m "Update web snapshot"; git push
```

Deploy once: on vercel.com choose **Add New → Project**, import this GitHub repo, set
**Root Directory** to `web` (the Next.js preset is detected) and press **Deploy**. Every push to
`main` then redeploys. Node 22 is pinned in `web/package.json`; no environment variables are needed. The page's CSP only allows connections to
`data-api.binance.vision` and `data-stream.binance.vision`.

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

### Hosted free tier instead (Groq or OpenRouter)

No GPU and Ollama too slow? The same client talks to any OpenAI-compatible API, so a free hosted tier
of open-weight models works too. Copy `.env.example` to `.env` (gitignored) and fill it in:

```ini
MARKETLENS_LLM_URL=https://api.groq.com/openai/v1     # or https://openrouter.ai/api/v1
MARKETLENS_LLM_MODEL=qwen/qwen3-32b                   # any model id from the provider's list
MARKETLENS_LLM_KEY=...                                # from the provider's console; never commit it
```

`python -m marketlens llm` checks the connection. The key is read only from the environment, never
from config files. Free tiers have rate limits and may log prompts; only market data is sent.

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
