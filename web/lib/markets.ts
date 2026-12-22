// Binance spot pairs the live page can show. All use the same free, keyless
// public market-data feed; the heatmap bins are 1 bps wide, so any price level works.
//
// Real XAUUSD and EURUSD trade between banks and brokers with no public order
// book, so the live page uses tokens that track them on Binance instead. Their
// prices follow gold and the euro, but their order books belong to crypto-exchange
// traders and are far smaller than the real markets.

export type Market = {
  symbol: string;
  label: string;
  group: "crypto" | "proxy";
  /** For proxies: the real market the token tracks. */
  tracks?: string;
  note?: string;
};

export const MARKETS: Market[] = [
  { symbol: "BTCUSDT", label: "BTC/USDT", group: "crypto" },
  { symbol: "ETHUSDT", label: "ETH/USDT", group: "crypto" },
  { symbol: "SOLUSDT", label: "SOL/USDT", group: "crypto" },
  { symbol: "BNBUSDT", label: "BNB/USDT", group: "crypto" },
  { symbol: "XRPUSDT", label: "XRP/USDT", group: "crypto" },
  { symbol: "XAUTUSDT", label: "XAUT/USDT", group: "proxy", tracks: "XAUUSD",
    note: "Tether Gold: one token per troy ounce of gold" },
  { symbol: "PAXGUSDT", label: "PAXG/USDT", group: "proxy", tracks: "XAUUSD",
    note: "Pax Gold: one token per troy ounce of gold" },
  { symbol: "EURUSDT", label: "EUR/USDT", group: "proxy", tracks: "EURUSD",
    note: "Euro against USDT, a dollar stablecoin" },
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
