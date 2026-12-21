import Link from "next/link";
import LiveSection from "@/components/LiveSection";

export default function Home() {
  return (
    <>
      <h1>Watch the order book like a video</h1>
      <p className="lede">
        This is a live crypto order book as a heatmap: every resting order is a streak of light, every trade a flash.
        Computer vision spots walls that get pulled or absorbed, and a neural network reads the last 64 seconds to
        guess the next 30. All of it runs in your browser.
      </p>
      <div className="pills">
        <span>Live Binance data</span>
        <span>Vision model running in your browser</span>
        <span>Open source</span>
        <span>Paper trading only</span>
      </div>

      <h2>Live</h2>
      <LiveSection />

      <h2>How MarketLens.ai works</h2>
      <div className="steps">
        <div className="card step">
          <div className="n">1 · RECORD</div>
          <h3>Live order book</h3>
          The full book from the exchange&apos;s free public feed, one snapshot a second.
        </div>
        <div className="card step">
          <div className="n">2 · SEE</div>
          <h3>Heatmap video</h3>
          Price × time × resting size, plus trade prints. Computer vision labels walls as pulled or absorbed.
        </div>
        <div className="card step">
          <div className="n">3 · PREDICT</div>
          <h3>Vision models</h3>
          A ConvLSTM and a video transformer predict the next 30 s, benchmarked against DeepLOB.
        </div>
        <div className="card step">
          <div className="n">4 · SUPERVISE</div>
          <h3>Local LLM agents</h3>
          Regime, Risk, Red Team and Post-mortem agents on a local Qwen model. A human approves every change.
        </div>
      </div>
      <p className="sub" style={{ marginTop: 16 }}>
        Training, backtesting and the agents run on the operator&apos;s own machine. See how the models did, and how the
        agents stress-tested them, on the <Link href="/research">Research</Link> page.
      </p>
    </>
  );
}
