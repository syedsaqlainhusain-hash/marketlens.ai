// Canvas port of marketlens/vision/heatmap.py render(): bids green, asks red,
// taker buys yellow, taker sells magenta, mid white, high prices at the top.
import type { Box } from "./detect";

function percentile(values: number[], q: number): number {
  if (!values.length) return 1;
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export const BOX_COLORS: Record<Box["kind"], string> = {
  pulled: "#ff8000",
  absorbed: "#00c8ff",
  wall: "#c8c8c8",
  thin: "#ff00ff",
};

export function drawClip(ctx: CanvasRenderingContext2D, raw: Float32Array, L: number, T: number,
                         midRows: number[], boxes: Box[], scale: number) {
  const plane = L * T;
  const book: number[] = [];
  const trades: number[] = [];
  for (let i = 0; i < 2 * plane; i++) if (raw[i] > 0) book.push(raw[i]);
  for (let i = 2 * plane; i < 4 * plane; i++) if (raw[i] > 0) trades.push(raw[i]);
  const m = percentile(book, 0.995) || 1;
  const tm = percentile(trades, 0.95) || 1;
  const img = new ImageData(T, L);
  const g = (v: number) => Math.round(Math.sqrt(Math.min(1, Math.max(0, v))) * 255);
  for (let l = 0; l < L; l++) {
    const y = L - 1 - l; // high prices at the top
    for (let t = 0; t < T; t++) {
      const i = l * T + t;
      let r = raw[plane + i] / m;
      let gr = raw[i] / m;
      let b = 0;
      const buy = raw[2 * plane + i] > 0 ? 0.5 + Math.min(1, raw[2 * plane + i] / tm) / 2 : 0;
      const sell = raw[3 * plane + i] > 0 ? 0.5 + Math.min(1, raw[3 * plane + i] / tm) / 2 : 0;
      gr = Math.max(gr, buy);
      r = Math.max(r, buy, sell);
      b = Math.max(b, sell);
      const o = (y * T + t) * 4;
      img.data[o] = g(r);
      img.data[o + 1] = g(gr);
      img.data[o + 2] = g(b);
      img.data[o + 3] = 255;
    }
  }
  midRows.forEach((row, t) => {
    if (row < 0 || row >= L) return;
    const o = ((L - 1 - row) * T + t) * 4;
    img.data[o] = img.data[o + 1] = img.data[o + 2] = 255;
  });
  const off = new OffscreenCanvas(T, L);
  off.getContext("2d")!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, T * scale, L * scale);
  ctx.drawImage(off, 0, 0, T * scale, L * scale);
  ctx.lineWidth = 1.5;
  ctx.font = "11px system-ui, sans-serif";
  for (const bx of boxes) {
    if (bx.kind === "wall") continue; // a real book has walls everywhere: mark events only
    const y0 = (L - 1 - bx.row_hi) * scale;
    const y1 = (L - bx.row_lo) * scale;
    ctx.strokeStyle = ctx.fillStyle = BOX_COLORS[bx.kind];
    ctx.strokeRect(bx.t0 * scale + 0.5, y0 + 0.5, (bx.t1 - bx.t0 + 1) * scale - 1, y1 - y0 - 1);
    ctx.fillText(bx.kind, bx.t0 * scale + 2, Math.max(11, y0 - 3));
  }
}
