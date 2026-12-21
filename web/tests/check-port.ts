// Checks the TypeScript port against PyTorch/OpenCV on a real clip exported by
// `python -m marketlens export-web` (tests/fixture.json). Run: npm run check
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { normalise, toVideo, type Spec } from "../lib/clip";
import { detectInClip } from "../lib/detect";

const fx = JSON.parse(readFileSync(join(__dirname, "fixture.json"), "utf8"));
const spec: Spec = JSON.parse(readFileSync(join(__dirname, "..", "public", "models", "model.json"), "utf8"));
const raw3: number[][][] = fx.raw; // (4, L, T)
const L = spec.levels;
const T = spec.frames * spec.frame_width;
const raw = new Float32Array(4 * L * T);
raw3.forEach((ch, c) => ch.forEach((row, l) => row.forEach((v, t) => (raw[(c * L + l) * T + t] = v))));

let failures = 0;
const check = (name: string, ok: boolean, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  " + detail : ""}`);
  if (!ok) failures++;
};

const video = toVideo(normalise(raw, spec), spec);
const sum = video.reduce((a, b) => a + b, 0);
check("video sum", Math.abs(sum - fx.video_sum) / Math.abs(fx.video_sum) < 1e-4, `${sum.toFixed(3)} vs ${fx.video_sum.toFixed(3)}`);
const maxErr = (got: ArrayLike<number>, want: number[], stride: number) =>
  want.reduce((m, v, i) => Math.max(m, Math.abs(got[i * stride] - v)), 0);
check("first 64 values", maxErr(video, fx.video_first, 1) < 1e-4, `max err ${maxErr(video, fx.video_first, 1).toExponential(2)}`);
const se = maxErr(video, fx.video_strided, 97);
check(`every 97th value (${fx.video_strided.length})`, se < 1e-4, `max err ${se.toExponential(2)}`);

const key = (b: { kind: string; side: string; row_lo: number; row_hi: number; t0: number; t1: number }) =>
  `${b.kind}/${b.side}/${b.row_lo}-${b.row_hi}/${b.t0}-${b.t1}`;
const toFlat = (r3: number[][][]) => {
  const a = new Float32Array(4 * L * T);
  r3.forEach((ch, c) => ch.forEach((row, l) => row.forEach((v, t) => (a[(c * L + l) * T + t] = v))));
  return a;
};
for (const [name, r3, boxes] of [["quiet clip", fx.raw, fx.boxes], ["clip with liquidity events", fx.events_raw, fx.events_boxes]] as const) {
  if (!r3) continue;
  const got = detectInClip(toFlat(r3), L, T).map(key).sort();
  const want = (boxes as Parameters<typeof key>[0][]).map(key).sort();
  check(`wall detection, ${name}`, JSON.stringify(got) === JSON.stringify(want), `${got.length} vs ${want.length}: ${got.join(", ")}`);
}

if (failures) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
console.log("TypeScript port matches Python.");
