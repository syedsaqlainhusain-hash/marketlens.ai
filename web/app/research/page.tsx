import type { Metadata } from "next";
import EquityChart, { type Series } from "@/components/EquityChart";
import data from "@/public/data/research.json";

export const metadata: Metadata = { title: "Research · MarketLens.ai" };

// Fixed colour per model (reference palette slots 1-3), never by rank.
const COLOR: Record<string, string> = { convlstm: "#257de0", deeplob: "#f47230", vit: "#00b894" };

type Num = number | null | undefined;
const f2 = (v: Num) => (v === null || v === undefined ? "–" : v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
const pct = (v: Num) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);
const sign = (v: Num) => (v === null || v === undefined ? "" : v < 0 ? "neg" : "pos");

type CostRow = { fee_bps: number; trades: Num; gross_pnl: Num; fees: Num; net_pnl: Num; win_rate: Num };

const FEE_NOTE: Record<number, string> = {
  0: "no fees (not available anywhere)",
  2: "the limit-order fee rate, but with market-order fills: too optimistic",
  5: "≈ futures taker fee (used above)",
  7.5: "≈ spot, fees paid in BNB",
  10: "≈ spot taker fee",
};

type Research = {
  generated: string;
  llm: string;
  llms?: { text_model: string; text_provider: string; vision_model: string | null; vision_provider: string };
  paper?: null | {
    session: string; run: string | null; symbol: string; start: number; end: number;
    decisions: number; model_on: number; off_by_rules: number; off_by_llm: number;
    fills: number; round_trips: number; exit_reasons: Record<string, number>;
    fees: number; realized_pnl: number; order_size: number; equity: [number, number][];
  };
  models: {
    run: string; arch: string; name: string;
    test: { accuracy: Num; majority_baseline: Num; macro_f1: Num };
    backtest: { trades: Num; gross_pnl: Num; fees: Num; net_pnl: Num; avg_gross_bps: Num; avg_cost_bps: Num };
    equity: [number, number][];
    costs: null | {
      taker: CostRow[];
      maker: null | (CostRow & { fill_rate: Num });
      breakeven_fee_bps: number;
    };
  }[];
  redteam: null | {
    run: string; passed: boolean;
    failed: { scenario: string; check: string; detail: unknown }[];
    results: { scenario: string; trades: Num; net_pnl: Num; max_drawdown: Num; win_rate: Num; regime_skips: Num; error?: string | null }[];
  };
  postmortem: null | {
    run: string;
    event_rates: Record<string, { losers: number; winners: number }>;
    cards: { img: string; side: string; pnl: number; move_bps: number; regime: string; source: string;
             model?: string | null; review: { what_happened?: string; likely_cause?: string; pattern?: string } }[];
    review_counts?: Record<string, number>;
    summary?: string[];
  };
  proposals: { id: number; status: string; source: string; title: string; rationale: string }[];
  frames: { src: string; title: string; note: string }[];
};

export default function ResearchPage() {
  const d = data as unknown as Research;
  const series: Series[] = d.models
    .filter((m) => m.equity.length)
    .map((m) => ({ key: m.arch, name: m.name, color: COLOR[m.arch] ?? "#666", points: m.equity }));
  const best = [...d.models].sort((a, b) => (b.backtest.gross_pnl ?? -1e9) - (a.backtest.gross_pnl ?? -1e9))[0];
  const reviewer = (source: string, model?: string | null) =>
    source === "llm-vision" ? `${model ?? "vision LLM"}, looking at the frame`
      : source === "llm" ? `${model ?? "LLM"}, from the trade facts only (image model unavailable)`
        : "rule-based fallback (no LLM answered)";
  const EXIT: Record<string, string> = {
    signal_flip: "model changed its mind", time: "30 s holding time up", session_end: "session ended",
    kill_switch: "kill switch",
  };

  return (
    <>
      <h1>Research</h1>
      <p className="lede">
        How the vision models did, how the Red Team agent tried to break them, and what the Post-mortem agent found in
        the frames behind losing trades. Snapshot exported {d.generated.slice(0, 10)}.
      </p>
      {d.llms && (
        <div className="card agents">
          <div>
            <h3>The agents</h3>
            Regime, Risk, Execution, Red Team and Post-mortem, built with LangGraph. They run on the operator&apos;s
            machine; this page shows their latest results. They can only propose changes: a human approves every one,
            and the risk rules are code the LLMs cannot override.
          </div>
          <div>
            <h3>The models behind them</h3>
            <span className="tag">text</span>{d.llms.text_model} <span className="muted">via {d.llms.text_provider}</span>
            <br />
            {d.llms.vision_model && (
              <>
                <span className="tag">images</span>{d.llms.vision_model}{" "}
                <span className="muted">via {d.llms.vision_provider}</span>
                <br />
              </>
            )}
            <span className="small muted">Open-weight models on free API tiers. Only market data is sent to them.</span>
          </div>
        </div>
      )}

      <h2>Liquidity events, labelled by computer vision</h2>
      <div className="frames">
        {d.frames.map((fr) => (
          <figure key={fr.src}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={fr.src} alt={fr.title} loading="lazy" />
            <figcaption><b>{fr.title}</b><br /><span className="muted">{fr.note}</span></figcaption>
          </figure>
        ))}
      </div>

      <h2>Does seeing the whole book help?</h2>
      <p className="sub">
        Three models trained on the same 8-hour synthetic market with labelled spoofing, absorption and liquidity
        vacuums, scored on an untouched, time-ordered test split. Backtests charge taker fees on both sides and walk
        the recorded book.
      </p>
      <table>
        <thead>
          <tr>
            <th>Model</th><th className="n">Test accuracy</th><th className="n">Majority baseline</th>
            <th className="n">Macro F1</th><th className="n">Trades</th><th className="n">Gross PnL</th>
            <th className="n">Fees</th><th className="n">Net PnL</th>
          </tr>
        </thead>
        <tbody>
          {d.models.map((m) => (
            <tr key={m.run}>
              <td><span className="sw" style={{ background: COLOR[m.arch] ?? "#666" }} />{m.name}</td>
              <td className="n">{pct(m.test.accuracy)}</td>
              <td className="n">{pct(m.test.majority_baseline)}</td>
              <td className="n">{f2(m.test.macro_f1)}</td>
              <td className="n">{m.backtest.trades ?? "–"}</td>
              <td className="n">{f2(m.backtest.gross_pnl)}</td>
              <td className="n">{f2(m.backtest.fees)}</td>
              <td className={`n ${sign(m.backtest.net_pnl)}`}>{f2(m.backtest.net_pnl)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {series.length > 0 && <EquityChart series={series} yLabel="PnL after fees (USDT)" />}
      {best && (
        <div className="callout">
          <b>The honest result.</b> The best model made {f2(best.backtest.avg_gross_bps)} bps per trade before costs,
          but fees and slippage cost {f2(best.backtest.avg_cost_bps)} bps per trade, so every model lost money overall.
          Short-horizon edges usually die on costs. MarketLens.ai measures this up front, and the Red Team will not
          promote a model that loses money after costs.
        </div>
      )}

      {best?.costs && (
        <>
          <h2>Are the fees too high?</h2>
          <p className="sub">
            The fee is small, about 0.05% of each trade on the way in and again on the way out. The trouble is that
            the move the model catches is just as small. Here is the {best.name} on the same test trades, replayed
            with other fee levels. Only costs change, never the predictions.
          </p>
          <table>
            <thead>
              <tr>
                <th>Execution</th><th className="n">Fee per side</th><th className="n">Trades</th>
                <th className="n">Gross PnL</th><th className="n">Fees</th><th className="n">Net PnL</th>
              </tr>
            </thead>
            <tbody>
              {best.costs.taker.map((r) => (
                <tr key={r.fee_bps} style={r.fee_bps === 5 ? { fontWeight: 600 } : undefined}>
                  <td>Market orders <span className="muted small">{FEE_NOTE[r.fee_bps] ?? ""}</span></td>
                  <td className="n">{(r.fee_bps / 100).toFixed(3)}%</td>
                  <td className="n">{r.trades ?? "–"}</td>
                  <td className="n">{f2(r.gross_pnl)}</td>
                  <td className="n">{f2(r.fees)}</td>
                  <td className={`n ${sign(r.net_pnl)}`}>{f2(r.net_pnl)}</td>
                </tr>
              ))}
              {best.costs.maker && (
                <tr>
                  <td>
                    Limit orders{" "}
                    <span className="muted small">
                      filled {pct(best.costs.maker.fill_rate)} of the time; exits that do not fill become market orders
                    </span>
                  </td>
                  <td className="n">{(best.costs.maker.fee_bps / 100).toFixed(3)}%</td>
                  <td className="n">{best.costs.maker.trades ?? "–"}</td>
                  <td className="n">{f2(best.costs.maker.gross_pnl)}</td>
                  <td className="n">{f2(best.costs.maker.fees)}</td>
                  <td className={`n ${sign(best.costs.maker.net_pnl)}`}>{f2(best.costs.maker.net_pnl)}</td>
                </tr>
              )}
            </tbody>
          </table>
          <p className="small muted">
            At higher fees there are fewer trades: the hard-coded daily loss limit stops trading for the day.
          </p>
          <div className="callout">
            <b>Break-even fee: about {(best.costs.breakeven_fee_bps / 100).toFixed(3)}% per side.</b> Below that the
            model makes money; real market-order fees are higher. Limit orders pay less, but they only fill when the
            price comes to you, which is usually when it is about to move against you, so the gross profit shrinks
            too.{" "}
            {best.costs.maker &&
              (best.costs.maker.gross_pnl ?? 0) < (best.costs.taker.find((t) => t.fee_bps === 5)?.gross_pnl ?? 0) &&
              `Here it fell from ${f2(best.costs.taker.find((t) => t.fee_bps === 5)?.gross_pnl)} to ${f2(best.costs.maker.gross_pnl)}.`}{" "}
            The real fix is a bigger edge per trade, not a smaller fee.
          </div>
        </>
      )}

      {d.redteam && (
        <>
          <h2>Red Team: trying to break the model</h2>
          <p className="sub">
            Flash crash, pump, a storm of fake spoof walls, choppy and illiquid markets, and the worst hour of real
            recorded data, plus scenarios the LLM designs itself within fixed limits. Pass or fail is decided by
            code, not by the LLM.
          </p>
          <p>
            Model under test: <b>{d.redteam.run}</b>
            <span className={`badge ${d.redteam.passed ? "pass" : "fail"}`}>
              {d.redteam.passed ? "✔ PASS: promotion proposed" : "✖ FAIL: promotion refused"}
            </span>
          </p>
          <table>
            <thead>
              <tr>
                <th>Scenario</th><th className="n">Trades</th><th className="n">Net PnL</th>
                <th className="n">Max drawdown</th><th className="n">Win rate</th><th className="n">Regime skips</th>
              </tr>
            </thead>
            <tbody>
              {d.redteam.results.filter((r) => !r.error).map((r) => (
                <tr key={r.scenario}>
                  <td>
                    {r.scenario.startsWith("llm_")
                      ? <>{r.scenario.slice(4).replace(/_\d+$/, "").replaceAll("_", " ")} <span className="tag">designed by the LLM</span></>
                      : r.scenario.replaceAll("_", " ")}
                  </td>
                  <td className="n">{r.trades ?? "–"}</td>
                  <td className={`n ${sign(r.net_pnl)}`}>{f2(r.net_pnl)}</td>
                  <td className="n">{f2(r.max_drawdown)}</td>
                  <td className="n">{pct(r.win_rate)}</td>
                  <td className="n">{r.regime_skips ?? "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {d.redteam.failed.length > 0 && (
            <p className="small">
              <b>Failed:</b>{" "}
              {d.redteam.failed.map((c) => `${c.scenario}: ${c.check} (got ${String(c.detail)})`).join("; ")}
            </p>
          )}
        </>
      )}

      {d.postmortem && (
        <>
          <h2>Post-mortem: why did it lose?</h2>
          <p className="sub">
            For each losing trade the Post-mortem agent rebuilds the exact frame the model saw, marks liquidity events
            with computer vision, and has a vision LLM explain the loss from the image. LLMs can sound sure and still be
            wrong: these notes are leads for a human, not conclusions.
          </p>
          {d.postmortem.review_counts && (
            <p className="small">
              Of the {Object.values(d.postmortem.review_counts).reduce((a, b) => a + b, 0)} losing trades reviewed:{" "}
              {d.postmortem.review_counts["llm-vision"] ?? 0} by the vision model looking at the frame,{" "}
              {d.postmortem.review_counts["llm"] ?? 0} by the text model from the facts only (the image model was
              busy), {d.postmortem.review_counts["rules"] ?? 0} by the rule-based fallback.
            </p>
          )}
          <table style={{ width: "auto", minWidth: 420 }}>
            <thead><tr><th>Event in the frame</th><th className="n">Losing trades</th><th className="n">Winning trades</th></tr></thead>
            <tbody>
              {Object.entries(d.postmortem.event_rates).map(([k, v]) => (
                <tr key={k}><td>{k}</td><td className="n">{pct(v.losers)}</td><td className="n">{pct(v.winners)}</td></tr>
              ))}
            </tbody>
          </table>
          <div className="grid" style={{ marginTop: 14 }}>
            {d.postmortem.cards.map((c) => (
              <figure key={c.img}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={c.img} alt={`Frame behind a losing ${c.side} trade`} loading="lazy" />
                <figcaption>
                  <b>{c.side} · PnL {c.pnl >= 0 ? "+" : ""}{c.pnl.toFixed(2)} · price moved {c.move_bps >= 0 ? "+" : ""}{c.move_bps.toFixed(1)} bps</b>
                  <br />
                  {c.review.pattern && <span className="tag">{c.review.pattern}</span>}
                  {c.review.what_happened}
                  <br />
                  <span className="small muted">{c.review.likely_cause}{c.review.likely_cause && !/[.!?]$/.test(c.review.likely_cause.trim()) ? "." : ""}{" "}
                    Reviewed by: {reviewer(c.source, c.model)}.</span>
                </figcaption>
              </figure>
            ))}
          </div>
          {d.postmortem.summary && d.postmortem.summary.length > 0 && (
            <div className="card" style={{ marginTop: 16 }}>
              <h3>The Post-mortem agent&apos;s summary {d.llms && <span className="muted small">({d.llms.text_model})</span>}</h3>
              {d.postmortem.summary.map((line, i) =>
                line.startsWith("- ")
                  ? <div key={i} className="small" style={{ paddingLeft: 16 }}>• {line.slice(2)}</div>
                  : <p key={i} className="small" style={{ margin: "8px 0 4px" }}>{line}</p>)}
            </div>
          )}
        </>
      )}

      {d.paper && (
        <>
          <h2>Live paper trading: the agents on the real market</h2>
          <p className="sub">
            {Math.round((d.paper.end - d.paper.start) / 60000)} minutes on live {d.paper.symbol} with {d.paper.run}.
            Every 5 seconds the agent graph ran Regime → model → Risk → Execution, with simulated fills on the real
            order book. No real orders, no account.
          </p>
          <div className="kpis" style={{ maxWidth: 760 }}>
            <div className="card kpi"><div className={`v ${sign(d.paper.realized_pnl)}`}>{f2(d.paper.realized_pnl)}</div>
              <div className="l">USDT result ({d.paper.order_size} BTC per trade)</div></div>
            <div className="card kpi"><div className="v">{d.paper.round_trips}</div><div className="l">round trips</div></div>
            <div className="card kpi"><div className="v">{f2(d.paper.fees)}</div><div className="l">USDT paid in fees</div></div>
          </div>
          {d.paper.equity.length > 1 && (
            <EquityChart series={[{ key: "paper", name: "Paper session", color: COLOR.convlstm, points: d.paper.equity }]}
                         yLabel="USDT after fees (UTC time)" />
          )}
          <table style={{ width: "auto", minWidth: 520 }}>
            <thead><tr><th>Of {d.paper.decisions} decisions</th><th className="n">Count</th></tr></thead>
            <tbody>
              <tr><td>model allowed to trade</td><td className="n">{d.paper.model_on}</td></tr>
              <tr><td>model switched off by the rules (news-like volatility)</td><td className="n">{d.paper.off_by_rules}</td></tr>
              <tr><td>model switched off by the Regime agent (LLM judgement)</td><td className="n">{d.paper.off_by_llm}</td></tr>
            </tbody>
          </table>
          <p className="small muted">
            Why trades closed:{" "}
            {Object.entries(d.paper.exit_reasons).map(([k, v]) => `${EXIT[k] ?? k} ${v}×`).join(", ")}. The LLM can
            only switch the model off, never on. Fees were {f2(d.paper.fees)} of the {f2(-d.paper.realized_pnl)} lost.
          </p>
        </>
      )}

      <h2>What the agents asked for</h2>
      <p className="sub">Agents can only propose. Nothing changes until a human approves it.</p>
      <ul className="plain">
        {d.proposals.map((p) => (
          <li key={p.id}>
            <span className="tag">{p.status}</span> <b>#{p.id}</b> from the {p.source} agent: {p.title}
            <br />
            <span className="small muted">{p.rationale}</span>
          </li>
        ))}
      </ul>

      <div className="callout">
        <b>Caveats.</b> The synthetic market exists to test the pipeline end to end; its edge is planted and says
        nothing about real markets. Results on real data need weeks of recordings.
      </div>
    </>
  );
}
