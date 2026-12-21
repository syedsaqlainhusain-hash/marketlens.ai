// TypeScript port of marketlens/vision/events.py detect_in_clip: walls are bins
// k times brighter than their price neighbours; connected streaks that end
// inside the clip were PULLED (little trading at their price) or ABSORBED.

export type Box = {
  kind: "wall" | "pulled" | "absorbed" | "thin";
  side: "bid" | "ask";
  row_lo: number;
  row_hi: number;
  t0: number;
  t1: number;
};

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[(n - 1) >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** For each (l, t): median of the 9 neighbouring price bins (edge-replicated), ignoring empty bins. */
function localRef(ch: Float32Array, L: number, T: number, w = 9): Float64Array {
  const half = w >> 1;
  const pos: number[] = [];
  for (let i = 0; i < ch.length; i++) if (ch[i] > 0) pos.push(ch[i]);
  const fallback = pos.length ? median(pos) : 1;
  const ref = new Float64Array(L * T);
  const win: number[] = [];
  for (let t = 0; t < T; t++) {
    for (let l = 0; l < L; l++) {
      win.length = 0;
      for (let o = -half; o <= half; o++) {
        const r = Math.min(L - 1, Math.max(0, l + o));
        const v = ch[r * T + t];
        if (v > 0) win.push(v);
      }
      ref[l * T + t] = win.length ? median(win) : fallback;
    }
  }
  return ref;
}

/** 8-connected components of a binary (L x T) mask: bounding boxes like cv2's stats. */
function components(mask: Uint8Array, L: number, T: number) {
  const label = new Int32Array(L * T);
  const boxes: { x: number; y: number; w: number; h: number }[] = [];
  let next = 0;
  for (let y = 0; y < L; y++)
    for (let x = 0; x < T; x++) {
      const i = y * T + x;
      if (!mask[i] || label[i]) continue;
      next++;
      let x0 = x, x1 = x, y0 = y, y1 = y;
      const stack = [i];
      label[i] = next;
      while (stack.length) {
        const j = stack.pop()!;
        const jy = Math.floor(j / T), jx = j % T;
        x0 = Math.min(x0, jx); x1 = Math.max(x1, jx); y0 = Math.min(y0, jy); y1 = Math.max(y1, jy);
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const ny = jy + dy, nx = jx + dx;
            if (ny < 0 || ny >= L || nx < 0 || nx >= T) continue;
            const n = ny * T + nx;
            if (mask[n] && !label[n]) {
              label[n] = next;
              stack.push(n);
            }
          }
      }
      boxes.push({ x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 });
    }
  return boxes;
}

export function detectInClip(raw: Float32Array, L: number, T: number, k = 5, minWidth = 3, maxHeight = 3,
                             absorbFrac = 0.4): Box[] {
  const plane = L * T;
  const out: Box[] = [];
  for (const [c, side] of [[0, "bid"], [1, "ask"]] as const) {
    const ch = raw.subarray(c * plane, (c + 1) * plane);
    let nPos = 0;
    for (let i = 0; i < plane; i++) if (ch[i] > 0) nPos++;
    if (nPos < 10) continue;
    const ref = localRef(ch, L, T);
    const mask = new Uint8Array(plane);
    for (let i = 0; i < plane; i++) mask[i] = ch[i] > k * ref[i] ? 1 : 0;
    // sells hit bids, buys lift asks
    const tr = raw.subarray((side === "bid" ? 3 : 2) * plane, (side === "bid" ? 4 : 3) * plane);
    for (const b of components(mask, L, T)) {
      if (b.w < minWidth || b.h > maxHeight) continue;
      const t0 = b.x, t1 = b.x + b.w - 1, r0 = b.y, r1 = b.y + b.h - 1;
      let peak = 0;
      for (let r = r0; r <= r1; r++) for (let t = t0; t <= t1; t++) peak = Math.max(peak, ch[r * T + t]);
      let kind: Box["kind"] = "wall";
      if (t1 < T - 1) {
        let traded = 0;
        for (let r = r0; r <= r1; r++) for (let t = t0; t < Math.min(T, t1 + 2); t++) traded += tr[r * T + t];
        kind = traded >= absorbFrac * peak ? "absorbed" : "pulled";
      }
      out.push({ kind, side, row_lo: r0, row_hi: r1, t0, t1 });
    }
  }
  // thin zone: >= 3 near-empty bins right next to the mid in the latest column
  const last: number[] = [];
  for (let l = 0; l < L; l++) last.push(raw[l * T + T - 1] + raw[(L + l) * T + T - 1]);
  const pos = last.filter((v) => v > 0);
  if (pos.length > 10) {
    const med = median(pos);
    const mid = L >> 1;
    for (const [dir, side] of [[1, "ask"], [-1, "bid"]] as const) {
      let run = 0;
      for (let d = 1; d < 12; d++) {
        const r = mid + dir * d;
        if (r < 0 || r >= L) break;
        run = last[r] < 0.15 * med ? run + 1 : 0;
        if (run >= 3) {
          const a = r, b = r - dir * (run - 1);
          out.push({ kind: "thin", side, row_lo: Math.min(a, b), row_hi: Math.max(a, b), t0: T - 1, t1: T - 1 });
          break;
        }
      }
    }
  }
  return out;
}
