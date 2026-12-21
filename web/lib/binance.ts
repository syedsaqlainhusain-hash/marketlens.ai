// Live Binance order book in the browser, from the public market-data endpoints
// (no API key, CORS open). Follows Binance's documented sync procedure:
// buffer the diff stream, fetch a REST snapshot, apply only events that follow
// on without a gap, and resync on any gap.

const REST = "https://data-api.binance.vision/api/v3/depth";
const WS = "wss://data-stream.binance.vision/stream";

type DepthEvent = { U: number; u: number; b: [string, string][]; a: [string, string][] };
type AggTrade = { p: string; q: string; m: boolean; T: number };

export type Trade = { price: number; qty: number; takerBuy: boolean };
export type Status = "connecting" | "syncing" | "live" | "reconnecting" | "error";

export class LiveBook {
  bids = new Map<number, number>();
  asks = new Map<number, number>();
  private lastU = 0;
  private synced = false;
  private resyncing = false;
  private buffer: DepthEvent[] = [];
  private ws?: WebSocket;
  private trades: Trade[] = [];
  private stopped = false;
  private retry = 1000;
  status: Status = "connecting";
  lastEventMs = 0;

  constructor(private symbol = "BTCUSDT", private onStatus?: (s: Status) => void) {}

  start() {
    this.stopped = false;
    this.connect();
  }

  stop() {
    this.stopped = true;
    this.ws?.close();
  }

  /** Taker trades since the last call (consumed once per snapshot). */
  drainTrades(): Trade[] {
    const t = this.trades;
    this.trades = [];
    return t;
  }

  best(): { bid: number; ask: number } | null {
    if (!this.synced || this.bids.size === 0 || this.asks.size === 0) return null;
    let bid = -Infinity;
    let ask = Infinity;
    for (const p of this.bids.keys()) if (p > bid) bid = p;
    for (const p of this.asks.keys()) if (p < ask) ask = p;
    return bid < ask ? { bid, ask } : null;
  }

  /** Drop levels far from the mid so memory stays flat over long sessions. */
  prune(mid: number, frac = 0.03) {
    for (const p of this.bids.keys()) if (p < mid * (1 - frac)) this.bids.delete(p);
    for (const p of this.asks.keys()) if (p > mid * (1 + frac)) this.asks.delete(p);
  }

  private setStatus(s: Status) {
    this.status = s;
    this.onStatus?.(s);
  }

  private connect() {
    const s = this.symbol.toLowerCase();
    this.synced = false;
    this.buffer = [];
    this.setStatus("connecting");
    const ws = new WebSocket(`${WS}?streams=${s}@depth@100ms/${s}@aggTrade`);
    this.ws = ws;
    ws.onopen = () => {
      this.retry = 1000;
      this.resync();
    };
    ws.onmessage = (msg) => {
      const { stream, data } = JSON.parse(msg.data as string);
      this.lastEventMs = Date.now();
      if (stream.endsWith("@aggTrade")) {
        const t = data as AggTrade;
        // m = buyer is the maker, so the aggressor (taker) sold
        this.trades.push({ price: +t.p, qty: +t.q, takerBuy: !t.m });
        if (this.trades.length > 50_000) this.trades.splice(0, 25_000);
      } else {
        this.onDepth(data as DepthEvent);
      }
    };
    ws.onclose = () => {
      if (this.stopped) return;
      this.setStatus("reconnecting");
      setTimeout(() => this.connect(), this.retry);
      this.retry = Math.min(this.retry * 2, 30_000);
    };
    ws.onerror = () => ws.close();
  }

  private onDepth(ev: DepthEvent) {
    if (!this.synced) {
      this.buffer.push(ev);
      if (this.buffer.length > 5000) this.buffer.splice(0, 2500);
      return;
    }
    this.apply(ev);
  }

  private apply(ev: DepthEvent) {
    if (ev.u <= this.lastU) return; // already in the snapshot
    if (ev.U > this.lastU + 1) {
      // gap: our book is no longer exact. Start buffering and resync on the next tick.
      this.synced = false;
      this.buffer = [];
      setTimeout(() => this.resync(), 0);
      return;
    }
    for (const [p, q] of ev.b) {
      const qty = +q;
      if (qty === 0) this.bids.delete(+p);
      else this.bids.set(+p, qty);
    }
    for (const [p, q] of ev.a) {
      const qty = +q;
      if (qty === 0) this.asks.delete(+p);
      else this.asks.set(+p, qty);
    }
    this.lastU = ev.u;
  }

  private async resync() {
    if (this.resyncing || this.stopped) return;
    this.resyncing = true;
    this.synced = false;
    this.setStatus("syncing");
    try {
      const r = await fetch(`${REST}?symbol=${this.symbol}&limit=1000`);
      if (!r.ok) throw new Error(`depth snapshot HTTP ${r.status}`);
      const snap = (await r.json()) as { lastUpdateId: number; bids: [string, string][]; asks: [string, string][] };
      this.bids = new Map(snap.bids.map(([p, q]) => [+p, +q]));
      this.asks = new Map(snap.asks.map(([p, q]) => [+p, +q]));
      this.lastU = snap.lastUpdateId;
      this.synced = true;
      const pending = this.buffer;
      this.buffer = [];
      for (const ev of pending) {
        if (!this.synced) break; // a gap inside the buffer: another resync is scheduled
        this.apply(ev);
      }
      if (this.synced) this.setStatus("live");
    } catch {
      this.setStatus("error");
      setTimeout(() => {
        this.resyncing = false;
        this.resync();
      }, 3000);
      return;
    }
    this.resyncing = false;
  }
}
