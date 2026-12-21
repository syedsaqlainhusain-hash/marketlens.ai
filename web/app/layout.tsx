import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "MarketLens.ai: trading from a video of the order book",
  description:
    "Watch the live Bitcoin order book as a heatmap video, with computer vision and a neural network running in your browser. Open source, paper trading only.",
};

const REPO = "https://github.com/syedsaqlainhusain-hash/marketlens.ai";

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <nav className="nav">
          <Link href="/" className="brand">
            Market<span>Lens</span>.ai
          </Link>
          <div className="links">
            <Link href="/">Live</Link>
            <Link href="/research">Research</Link>
            <a href={REPO} target="_blank" rel="noreferrer">
              GitHub
            </a>
          </div>
        </nav>
        <main>{children}</main>
        <footer>
          Open source. Paper trading only, never connected to a trading account. Nothing here is investment advice.{" "}
          <a href={REPO} target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
          .
        </footer>
      </body>
    </html>
  );
}
