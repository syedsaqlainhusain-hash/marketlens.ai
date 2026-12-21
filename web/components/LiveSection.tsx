"use client";

import { useState } from "react";
import LiveLens from "@/components/LiveLens";
import { DEFAULT_MARKET, MARKETS } from "@/lib/markets";

/** Market picker above the live view. Switching markets starts a fresh session
 *  (new connection, empty heatmap, new scorecard), because a clip or a score
 *  must never mix two markets. */
export default function LiveSection() {
  const [symbol, setSymbol] = useState(DEFAULT_MARKET.symbol);
  return (
    <>
      <div className="picker" role="group" aria-label="Market">
        {MARKETS.map((m) => (
          <button key={m.symbol} type="button" aria-pressed={m.symbol === symbol}
                  className={m.symbol === symbol ? "on" : ""} onClick={() => setSymbol(m.symbol)}>
            {m.label}
          </button>
        ))}
      </div>
      <LiveLens key={symbol} symbol={symbol} />
    </>
  );
}
