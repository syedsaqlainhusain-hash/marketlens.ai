"use client";

import { useEffect, useState } from "react";
import LiveLens from "@/components/LiveLens";
import { DEFAULT_MARKET, MARKETS, findMarket, type Market } from "@/lib/markets";

const GROUPS: { id: Market["group"]; label: string }[] = [
  { id: "crypto", label: "Crypto" },
  { id: "proxy", label: "Gold & forex (proxies)" },
];

/** Market picker above the live view. Switching markets starts a fresh session
 *  (new connection, empty heatmap, new scorecard), because a clip or a score
 *  must never mix two markets. */
export default function LiveSection() {
  const [symbol, setSymbol] = useState(DEFAULT_MARKET.symbol);
  const [ready, setReady] = useState(false);

  // shareable links: /#XAUTUSDT opens that market (read after mount, so the static HTML stays identical)
  useEffect(() => {
    const fromHash = () => {
      const m = findMarket(window.location.hash.slice(1).toUpperCase());
      setSymbol(m.symbol);
    };
    fromHash();
    setReady(true);
    window.addEventListener("hashchange", fromHash);
    return () => window.removeEventListener("hashchange", fromHash);
  }, []);

  const choose = (s: string) => {
    setSymbol(s);
    window.history.replaceState(null, "", s === DEFAULT_MARKET.symbol ? window.location.pathname : `#${s}`);
  };
  return (
    <>
      <div className="pickers">
        {GROUPS.map((g) => (
          <div key={g.id} className="picker" role="group" aria-label={g.label}>
            <span className="picker-label">{g.label}</span>
            {MARKETS.filter((m) => m.group === g.id).map((m) => (
              <button key={m.symbol} type="button" aria-pressed={m.symbol === symbol}
                      className={m.symbol === symbol ? "on" : ""} onClick={() => choose(m.symbol)}
                      title={m.tracks ? `Tracks ${m.tracks}. ${m.note ?? ""}` : undefined}>
                {m.label}
                {m.tracks && <span className="tracks"> ≈ {m.tracks}</span>}
              </button>
            ))}
          </div>
        ))}
      </div>
      <LiveLens key={symbol} symbol={symbol} paused={!ready} />
    </>
  );
}
