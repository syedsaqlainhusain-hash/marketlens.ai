// Binance spot pairs the live page can show. All use the same free, keyless
// public market-data feed; the heatmap bins are 1 bps wide, so any price level works.

export type Market = { symbol: string; label: string };

export const MARKETS: Market[] = [
  { symbol: "BTCUSDT", label: "BTC/USDT" },
  { symbol: "ETHUSDT", label: "ETH/USDT" },
  { symbol: "SOLUSDT", label: "SOL/USDT" },
  { symbol: "BNBUSDT", label: "BNB/USDT" },
  { symbol: "XRPUSDT", label: "XRP/USDT" },
];

export const DEFAULT_MARKET = MARKETS[0];

export function findMarket(symbol: string | null | undefined): Market {
  return MARKETS.find((m) => m.symbol === symbol) ?? DEFAULT_MARKET;
}

/** Enough decimals to see a 1 bps move at any price. */
export function fmtPrice(p: number): string {
  const d = p >= 1000 ? 2 : p >= 10 ? 3 : p >= 1 ? 4 : 6;
  return p.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
}
