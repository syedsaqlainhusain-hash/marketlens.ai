"use client";

import { useEffect, useRef, useState } from "react";
import type * as OrtTypes from "onnxruntime-web";
import { LiveBook, type Status } from "@/lib/binance";
import { N_BINS, binLevels, midRows, niceBinSize, normalise, rawClip, softmax, toVideo, type Snap } from "@/lib/clip";
import { detectInClip } from "@/lib/detect";
import { drawClip } from "@/lib/render";
import { findMarket, fmtPrice } from "@/lib/markets";

type ModelSpec = {
  run_id: string;
  frames: number;
  frame_width: number;
  levels: number;
  bin_bps: number;
  horizon_s: number;
  threshold_bps: number;
  entry_edge: number;
  test_accuracy: number;
};
type Pred = { ts: number; mid: number; probs: number[]; resolved?: boolean };
type Event = { ts: number; kind: "pulled" | "absorbed"; side: "bid" | "ask"; price: number };
type Score = { n: number; correct: number; calls: number; callsCorrect: number; flatCorrect: number };

const SCALE = 7;
const LABELS = ["down", "flat", "up"] as const;
const COLORS = ["var(--down)", "var(--flat)", "var(--up)"];

export default function LiveLens({ symbol = "BTCUSDT", paused = false }: { symbol?: string; paused?: boolean }) {
  const market = findMarket(symbol);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState<Status>("connecting");
  const [mid, setMid] = useState<number | null>(null);
  const [spread, setSpread] = useState<number | null>(null);
  const [binSize, setBinSize] = useState<number | null>(null);
  const [warm, setWarm] = useState(0);
  const [spec, setSpec] = useState<ModelSpec | null>(null);
  const [modelState, setModelState] = useState<"loading" | "ready" | "error">("loading");
  const [probs, setProbs] = useState<number[] | null>(null);
  const [events, setEvents] = useState<Event[]>([]);
  const [score, setScore] = useState<Score>({ n: 0, correct: 0, calls: 0, callsCorrect: 0, flatCorrect: 0 });

  useEffect(() => {
    if (paused) return; // wait until the market is known: never open a connection we will drop
    let alive = true;
    let session: OrtTypes.InferenceSession | null = null;
    let ort: typeof OrtTypes | null = null;
    let modelSpec: ModelSpec | null = null;
    let bs: number | null = null;
    let tick = 0;
    let busy = false;
    const snaps: Snap[] = [];
    const preds: Pred[] = [];
    const book = new LiveBook(market.symbol, (s) => alive && setStatus(s));

    (async () => {
      try {
        modelSpec = (await (await fetch("/models/model.json")).json()) as ModelSpec;
        if (!alive) return;
        setSpec(modelSpec);
        ort = await import("onnxruntime-web/wasm");
        ort.env.wasm.wasmPaths = "/ort/";
        ort.env.wasm.numThreads = 1; // no cross-origin isolation needed
        session = await ort.InferenceSession.create("/models/model.onnx", { executionProviders: ["wasm"] });
        if (alive) setModelState("ready");
      } catch (e) {
        console.error(e);
        if (alive) setModelState("error");
      }
    })();
    book.start();

    const timer = setInterval(async () => {
      const best = book.best();
      const sp = modelSpec;
      if (!best || !sp) return;
      const now = Date.now();
      const m = (best.bid + best.ask) / 2;
      if (bs === null) {
        bs = niceBinSize(m, sp.bin_bps);
        setBinSize(bs);
      }
      // a gap (e.g. the tab was in the background) breaks the video: start a new one
      if (snaps.length && now - snaps[snaps.length - 1].ts > 3000) snaps.length = 0;
      const binLo = Math.floor(m / bs) - N_BINS / 2;
      const buy = new Float32Array(N_BINS);
      const sell = new Float32Array(N_BINS);
      for (const t of book.drainTrades()) {
        const i = Math.floor(t.price / bs) - binLo;
        if (i >= 0 && i < N_BINS) (t.takerBuy ? buy : sell)[i] += t.qty;
      }
      snaps.push({ ts: now, mid: m, binSize: bs, binLo, bid: binLevels(book.bids, bs, binLo),
                   ask: binLevels(book.asks, bs, binLo), buy, sell });
      if (snaps.length > 400) snaps.splice(0, snaps.length - 400);
      if (++tick % 30 === 0) book.prune(m);
      setMid(m);
      setSpread(((best.ask - best.bid) / m) * 1e4);

      const T = sp.frames * sp.frame_width;
      const L = sp.levels;
      setWarm(Math.min(snaps.length, T));

      // score predictions whose horizon has passed, against what the price actually did
      for (const p of preds) {
        if (p.resolved || now - p.ts < sp.horizon_s * 1000) continue;
        const later = snaps.find((s) => s.ts >= p.ts + sp.horizon_s * 1000);
        if (!later) continue;
        p.resolved = true;
        const bps = (later.mid / p.mid - 1) * 1e4;
        const truth = bps > sp.threshold_bps ? 2 : bps < -sp.threshold_bps ? 0 : 1;
        const call = p.probs.indexOf(Math.max(...p.probs));
        setScore((s) => ({
          n: s.n + 1,
          correct: s.correct + (call === truth ? 1 : 0),
          calls: s.calls + (call !== 1 ? 1 : 0),
          callsCorrect: s.callsCorrect + (call !== 1 && call === truth ? 1 : 0),
          flatCorrect: s.flatCorrect + (truth === 1 ? 1 : 0),
        }));
      }
      while (preds.length && preds[0].resolved) preds.shift();
      if (snaps.length < T) return;

      const raw = rawClip(snaps, sp);
      const boxes = detectInClip(raw, L, T);
      const ctx = canvas.current?.getContext("2d");
      if (ctx) drawClip(ctx, raw, L, T, midRows(snaps, sp), boxes, SCALE);
      // report a pulled/absorbed wall once, in the second after it disappears
      const viewLo = Math.floor(m / bs) - Math.floor(L / 2);
      const fresh = boxes.filter((b) => (b.kind === "pulled" || b.kind === "absorbed") && b.t1 === T - 2);
      if (fresh.length)
        setEvents((ev) => [
          ...fresh.map((b) => ({ ts: now, kind: b.kind as Event["kind"], side: b.side,
                                 price: (viewLo + (b.row_lo + b.row_hi) / 2 + 0.5) * (bs as number) })),
          ...ev,
        ].slice(0, 50));

      if (session && ort && !busy && tick % 5 === 0) {
        busy = true;
        try {
          const video = toVideo(normalise(raw, sp), sp);
          const input = new ort.Tensor("float32", video, [1, sp.frames, 4, L, sp.frame_width]);
          const out = await session.run({ clip: input });
          const pr = softmax(out.logits.data as Float32Array);
          setProbs(pr);
          preds.push({ ts: now, mid: m, probs: pr });
        } finally {
          busy = false;
        }
      }
    }, 1000);

    return () => {
      alive = false;
      clearInterval(timer);
      book.stop();
    };
  }, [market.symbol, paused]);

  const T = spec ? spec.frames * spec.frame_width : 64;
  const edge = probs ? probs[2] - probs[0] : 0;
  const signal = !spec || !probs ? "–" : edge > spec.entry_edge ? "LONG" : -edge > spec.entry_edge ? "SHORT" : "NO TRADE";
  const pct = (a: number, b: number) => (b ? `${Math.round((100 * a) / b)}%` : "–");

  return (
    <>
      <div className="statusbar">
        <span>
          <span className={`dot ${status === "live" ? "live" : status === "error" ? "error" : ""}`} />
          Binance {market.label} · {status}
        </span>
        <span>Mid <b>{mid ? fmtPrice(mid) : "–"}</b></span>
        <span>Spread <b>{spread !== null ? `${spread.toFixed(3)} bps` : "–"}</b></span>
        <span>Price bin <b>{binSize ? `$${Number(binSize.toPrecision(2))}` : "–"}</b></span>
        <span className="muted small">Your browser connects to Binance directly. No account, no orders.</span>
      </div>
      {market.tracks && (
        <div className="callout small" style={{ marginTop: 0 }}>
          <b>{market.label} tracks {market.tracks}.</b> {market.note}. The price follows the real market, but this
          order book belongs to crypto-exchange traders and is far smaller than the real {market.tracks} market.
          It trades around the clock, even when the real market is closed at weekends.
        </div>
      )}

      <div className="livegrid">
        <div>
          <div className="heat">
            <canvas ref={canvas} width={T * SCALE} height={(spec?.levels ?? 64) * SCALE} aria-label="Live order-book heatmap" />
            {warm < T && (
              <div className="overlay">
                {status === "live"
                  ? `Recording the order book… ${warm}/${T} seconds`
                  : status === "error" || status === "reconnecting"
                    ? "Can't reach Binance's public market data from this network right now. Some countries and " +
                      "workplace networks block it. Retrying automatically…"
                    : `Connecting to Binance (${status})…`}
              </div>
            )}
          </div>
          <div className="legend">
            <div>
              <i style={{ background: "#2ecc40" }} />bids <i style={{ background: "#e8423c" }} />asks
              <i style={{ background: "#f2d400" }} />taker buys <i style={{ background: "#e040e0" }} />taker sells
              <i style={{ background: "#fff", border: "1px solid #999" }} />mid price
            </div>
            <div>
              Boxes: <i style={{ background: "#ff8000" }} />wall pulled <i style={{ background: "#00c8ff" }} />wall absorbed
              by trades
            </div>
            <div>Last {T} seconds, left to right; {spec?.levels ?? 64} price bins, higher prices at the top.</div>
          </div>
        </div>

        <div className="side">
          <div className="card">
            <h3>
              Model in your browser: next {spec?.horizon_s ?? 30} s{" "}
              <span className="muted small">
                ({modelState === "ready" ? "ConvLSTM, ONNX Runtime Web" : modelState === "error" ? "failed to load" : "loading…"})
              </span>
            </h3>
            {LABELS.map((l, i) => (
              <div className="bar" key={l}>
                <span>{l}</span>
                <div className="track">
                  <div className="fill" style={{ width: `${((probs?.[i] ?? 0) * 100).toFixed(1)}%`, background: COLORS[i] }} />
                </div>
                <span className="num">{probs ? `${(probs[i] * 100).toFixed(0)}%` : "–"}</span>
              </div>
            ))}
            <p style={{ margin: "10px 0 0" }}>
              Paper signal: <span className="signal">{signal}</span>{" "}
              <span className="muted small">(needs p(up) − p(down) beyond ±{spec?.entry_edge ?? 0.2})</span>
            </p>
            {modelState === "error" && (
              <p className="small" style={{ margin: "8px 0 0", color: "var(--bad)" }}>
                This browser could not run the model (it needs WebAssembly). The heatmap and the wall detection
                still work; try a recent Chrome, Edge, Firefox or Safari for predictions.
              </p>
            )}
          </div>

          <div className="card">
            <h3>Live scorecard, this session</h3>
            <div className="kpis">
              <div className="kpi"><div className="v">{score.n}</div><div className="l">predictions scored</div></div>
              <div className="kpi"><div className="v">{pct(score.correct, score.n)}</div><div className="l">model accuracy</div></div>
              <div className="kpi"><div className="v">{pct(score.flatCorrect, score.n)}</div><div className="l">always-&quot;flat&quot; baseline</div></div>
            </div>
            <p className="small muted" style={{ marginBottom: 0 }}>
              Each prediction is checked {spec?.horizon_s ?? 30} s later against the real price. Directional calls right:{" "}
              {pct(score.callsCorrect, score.calls)} of {score.calls}. This demo model was trained only on synthetic,
              Bitcoin-like data (test accuracy {spec ? Math.round(spec.test_accuracy * 100) : "–"}% there), so expect it
              to be weak on the real market{market.symbol !== "BTCUSDT" ? `, and weaker still on ${market.label}` : ""}.
              That&apos;s what this scorecard is for.
            </p>
          </div>

          <div className="card">
            <h3>Liquidity events seen by computer vision</h3>
            {events.length === 0 ? (
              <p className="small muted" style={{ margin: 0 }}>
                Watching for large orders that vanish (pulled) or get eaten by trades (absorbed)…
              </p>
            ) : (
              <ul className="feed">
                {events.map((e, i) => (
                  <li key={`${e.ts}-${i}`}>
                    <span className={`tag ${e.kind}`}>{e.kind}</span>
                    {e.side} wall at ${fmtPrice(e.price)}{" "}
                    <span className="muted">· {new Date(e.ts).toLocaleTimeString()}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
