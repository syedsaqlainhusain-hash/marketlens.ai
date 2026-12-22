"use client";

import { useMemo, useRef, useState } from "react";

export type Series = { key: string; name: string; color: string; points: [number, number][] };

const W = 960;
const H = 340;
const PAD = { l: 56, r: 120, t: 12, b: 34 };

const fmtTime = (ms: number) => new Date(ms).toISOString().slice(11, 16);

/** Line chart with one y-axis, a crosshair tooltip and labels at the line ends. */
export default function EquityChart({ series, yLabel }: { series: Series[]; yLabel: string }) {
  const box = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<{ x: number; px: number } | null>(null);

  const { x0, x1, y0, y1, ticksY, ticksX } = useMemo(() => {
    const xs = series.flatMap((s) => s.points.map((p) => p[0]));
    const ys = series.flatMap((s) => s.points.map((p) => p[1])).concat(0);
    const lo = Math.min(...ys), hi = Math.max(...ys);
    const step = niceStep((hi - lo) / 5);
    const yLo = Math.floor(lo / step) * step, yHi = Math.ceil(hi / step) * step;
    const ty: number[] = [];
    for (let v = yLo; v <= yHi + 1e-9; v += step) ty.push(+v.toFixed(6));
    const a = Math.min(...xs), b = Math.max(...xs);
    const tx = Array.from({ length: 6 }, (_, i) => a + ((b - a) * i) / 5);
    return { x0: a, x1: b, y0: yLo, y1: yHi, ticksY: ty, ticksX: tx };
  }, [series]);

  const sx = (x: number) => PAD.l + ((x - x0) / (x1 - x0 || 1)) * (W - PAD.l - PAD.r);
  const sy = (y: number) => PAD.t + (1 - (y - y0) / (y1 - y0 || 1)) * (H - PAD.t - PAD.b);

  // end labels, nudged apart so they never overlap
  const ends = series
    .filter((s) => s.points.length)
    .map((s) => ({ s, y: sy(s.points[s.points.length - 1][1]), v: s.points[s.points.length - 1][1] }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;

  const nearest = (pts: [number, number][], x: number) => {
    let lo = 0, hi = pts.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (pts[m][0] < x) lo = m;
      else hi = m;
    }
    return Math.abs(pts[lo][0] - x) < Math.abs(pts[hi][0] - x) ? pts[lo] : pts[hi];
  };

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const vx = ((e.clientX - r.left) / r.width) * W;
    if (vx < PAD.l || vx > W - PAD.r) return setHover(null);
    const x = x0 + ((vx - PAD.l) / (W - PAD.l - PAD.r)) * (x1 - x0);
    setHover({ x, px: e.clientX - (box.current?.getBoundingClientRect().left ?? 0) });
  };

  return (
    <div className="chart" ref={box}>
      {series.length > 1 && <div className="chart-legend">
        {series.map((s) => (
          <span key={s.key}>
            <span className="sw" style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </div>}
      <svg viewBox={`0 0 ${W} ${H}`} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img"
           aria-label={`${yLabel} over time`}>
        {ticksY.map((v) => (
          <g key={v}>
            <line x1={PAD.l} x2={W - PAD.r} y1={sy(v)} y2={sy(v)} stroke={v === 0 ? "rgba(0,0,0,0.35)" : "rgba(0,0,0,0.07)"} />
            <text x={PAD.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="12" fill="#5c5c5c">{v}</text>
          </g>
        ))}
        {ticksX.map((v) => (
          <text key={v} x={sx(v)} y={H - 10} textAnchor="middle" fontSize="12" fill="#5c5c5c">{fmtTime(v)}</text>
        ))}
        <text x={14} y={PAD.t + (H - PAD.t - PAD.b) / 2} fontSize="12" fill="#5c5c5c" textAnchor="middle"
              transform={`rotate(-90 14 ${PAD.t + (H - PAD.t - PAD.b) / 2})`}>{yLabel}</text>
        {series.map((s) => (
          <polyline key={s.key} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round"
                    points={s.points.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")} />
        ))}
        {ends.map(({ s, y, v }) => (
          <g key={s.key}>
            <circle cx={sx(s.points[s.points.length - 1][0])} cy={sy(v)} r={4} fill={s.color} stroke="#fff" strokeWidth={2} />
            <text x={sx(s.points[s.points.length - 1][0]) + 10} y={y + 4} fontSize="12" fill="#191919">
              {s.key} {v >= 0 ? "+" : ""}{v.toFixed(1)}
            </text>
          </g>
        ))}
        {hover && (
          <g>
            <line x1={sx(hover.x)} x2={sx(hover.x)} y1={PAD.t} y2={H - PAD.b} stroke="rgba(0,0,0,0.3)" />
            {series.map((s) => {
              const p = nearest(s.points, hover.x);
              return <circle key={s.key} cx={sx(p[0])} cy={sy(p[1])} r={4} fill={s.color} stroke="#fff" strokeWidth={2} />;
            })}
          </g>
        )}
      </svg>
      {hover && (
        <div className="tip" style={{ left: Math.min(hover.px + 12, (box.current?.clientWidth ?? 600) - 200), top: 40 }}>
          <b>{fmtTime(hover.x)}</b>
          {series.map((s) => (
            <div key={s.key}>
              <span className="sw" style={{ background: s.color }} />
              {s.key}: {nearest(s.points, hover.x)[1].toFixed(2)}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function niceStep(raw: number) {
  const e = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const f = raw / e;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * e;
}
