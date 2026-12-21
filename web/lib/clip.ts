// TypeScript port of marketlens/data/store.py (binning) and
// marketlens/vision/heatmap.py (ClipBuilder). Must match Python number for
// number: tests/check-port.ts compares it against a PyTorch fixture.

export const N_BINS = 128;

export type Snap = {
  ts: number;
  mid: number;
  binSize: number;
  binLo: number; // absolute bin index of element 0
  bid: Float32Array; // N_BINS
  ask: Float32Array;
  buy: Float32Array; // taker buys since the previous snapshot
  sell: Float32Array;
};

export type Spec = { levels: number; frames: number; frame_width: number };

/** mid * bps / 1e4 rounded to 2 significant figures (e.g. 4.5 for BTC at 45,000). */
export function niceBinSize(mid: number, bps: number): number {
  const raw = (mid * bps) / 1e4;
  const exp = Math.floor(Math.log10(raw));
  const unit = 10 ** (exp - 1);
  return Math.round(raw / unit) * unit;
}

export function binLevels(levels: Map<number, number>, binSize: number, binLo: number): Float32Array {
  const out = new Float32Array(N_BINS);
  for (const [p, q] of levels) {
    const i = Math.floor(p / binSize) - binLo;
    if (i >= 0 && i < N_BINS) out[i] += q;
  }
  return out;
}

/** (4, L, T) flattened as [c][l][t]: un-normalised sizes for the last T snapshots. */
export function rawClip(snaps: Snap[], spec: Spec): Float32Array {
  const L = spec.levels;
  const T = spec.frames * spec.frame_width;
  const last = snaps[snaps.length - 1];
  const viewLo = Math.floor(last.mid / last.binSize) - Math.floor(L / 2);
  const out = new Float32Array(4 * L * T);
  for (let t = 0; t < T; t++) {
    const s = snaps[snaps.length - T + t];
    const chans = [s.bid, s.ask, s.buy, s.sell];
    for (let l = 0; l < L; l++) {
      const idx = viewLo + l - s.binLo;
      if (idx < 0 || idx >= N_BINS) continue;
      for (let c = 0; c < 4; c++) out[(c * L + l) * T + t] = chans[c][idx];
    }
  }
  return out;
}

/** Mid price row per column, relative to the view (for drawing the mid line). */
export function midRows(snaps: Snap[], spec: Spec): number[] {
  const L = spec.levels;
  const T = spec.frames * spec.frame_width;
  const last = snaps[snaps.length - 1];
  const viewLo = Math.floor(last.mid / last.binSize) - Math.floor(L / 2);
  const rows: number[] = [];
  for (let t = 0; t < T; t++) {
    const s = snaps[snaps.length - T + t];
    rows.push(Math.floor(s.mid / s.binSize) - viewLo);
  }
  return rows;
}

function meanPositive(a: Float32Array, from: number, to: number): number {
  let sum = 0;
  let n = 0;
  for (let i = from; i < to; i++) {
    if (a[i] > 0) {
      sum += a[i];
      n++;
    }
  }
  return n ? sum / n : 1;
}

/** ClipBuilder.normalise: log1p(x / mean of positive values), book and trades scaled separately. */
export function normalise(raw: Float32Array, spec: Spec): Float32Array {
  const plane = spec.levels * spec.frames * spec.frame_width;
  const x = new Float32Array(raw.length);
  // compute in float32 like numpy does on a float32 array
  const bookScale = Math.fround(meanPositive(raw, 0, 2 * plane));
  const tradeScale = Math.fround(meanPositive(raw, 2 * plane, 4 * plane));
  for (let i = 0; i < raw.length; i++) {
    const scale = i < 2 * plane ? bookScale : tradeScale;
    x[i] = Math.log1p(Math.fround(raw[i] / scale));
  }
  return x;
}

/** (K, C, L, W) model input: the clip cut into K consecutive frames. */
export function toVideo(norm: Float32Array, spec: Spec): Float32Array {
  const { levels: L, frames: K, frame_width: W } = spec;
  const T = K * W;
  const out = new Float32Array(K * 4 * L * W);
  let o = 0;
  for (let k = 0; k < K; k++)
    for (let c = 0; c < 4; c++)
      for (let l = 0; l < L; l++)
        for (let w = 0; w < W; w++) out[o++] = norm[(c * L + l) * T + k * W + w];
  return out;
}

export function softmax(logits: ArrayLike<number>): number[] {
  const m = Math.max(...Array.from(logits));
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
