"""Hard-coded risk rules.

This module is deliberately free of any LLM code. The Risk agent may *explain*
a RiskDecision in plain English, but nothing an LLM produces is ever passed
back into RiskEngine. Limits come from config.yaml and changing them requires
an approved proposal.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ..config import get, resolve


@dataclass(frozen=True)
class RiskLimits:
    max_position: float
    max_daily_loss: float
    max_trades_per_hour: int
    max_spread_bps: float
    max_data_age_s: float
    kill_switch_file: str

    @classmethod
    def from_cfg(cls, cfg: dict) -> "RiskLimits":
        return cls(
            max_position=float(get(cfg, "risk.max_position", 0.02)),
            max_daily_loss=float(get(cfg, "risk.max_daily_loss", 50.0)),
            max_trades_per_hour=int(get(cfg, "risk.max_trades_per_hour", 40)),
            max_spread_bps=float(get(cfg, "risk.max_spread_bps", 5.0)),
            max_data_age_s=float(get(cfg, "risk.max_data_age_s", 5.0)),
            kill_switch_file=str(get(cfg, "risk.kill_switch_file", "data/KILL")),
        )


@dataclass(frozen=True)
class OrderIntent:
    side: int          # +1 buy, -1 sell
    qty: float         # positive base units
    reason: str = ""


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    qty: float
    closing: bool
    reasons: tuple[str, ...] = ()


@dataclass
class RiskState:
    position: float = 0.0
    realized_today: float = 0.0
    unrealized: float = 0.0
    day: int | None = None
    killed: bool = False
    kill_reason: str = ""
    trade_times: deque = field(default_factory=deque)

    @property
    def daily_pnl(self) -> float:
        return self.realized_today + self.unrealized


class RiskEngine:
    def __init__(self, limits: RiskLimits, check_kill_file: bool = True):
        self.limits = limits
        self.state = RiskState()
        self.check_kill_file = check_kill_file

    # -- bookkeeping -------------------------------------------------------
    def roll_day(self, ts_ms: int) -> None:
        day = int(ts_ms // 86_400_000)
        if self.state.day != day:
            self.state.day = day
            self.state.realized_today = 0.0
            if self.state.killed and self.state.kill_reason == "daily_loss":
                self.state.killed, self.state.kill_reason = False, ""  # new day, new budget

    def mark(self, unrealized: float) -> bool:
        """Update unrealized PnL; returns True if the kill switch just tripped."""
        self.state.unrealized = unrealized
        if not self.state.killed and self.state.daily_pnl <= -self.limits.max_daily_loss:
            self.trip("daily_loss")
            return True
        return False

    def trip(self, reason: str) -> None:
        self.state.killed, self.state.kill_reason = True, reason

    def kill_file_present(self) -> bool:
        return self.check_kill_file and Path(resolve(self.limits.kill_switch_file)).exists()

    def on_fill(self, ts_ms: int, signed_qty: float, realized: float = 0.0) -> None:
        if abs(self.state.position + signed_qty) > abs(self.state.position):  # count entries, not exits
            self.state.trade_times.append(ts_ms)
        self.state.position += signed_qty
        if abs(self.state.position) < 1e-12:
            self.state.position = 0.0
        self.state.realized_today += realized

    # -- the rules ---------------------------------------------------------
    def check(self, intent: OrderIntent, ts_ms: int, spread_bps: float, data_age_s: float = 0.0) -> RiskDecision:
        L, S = self.limits, self.state
        pos = S.position
        closing = pos != 0 and intent.side == -1 * (1 if pos > 0 else -1)
        if closing:  # reducing risk is always allowed, up to flat
            return RiskDecision(True, min(intent.qty, abs(pos)), True, ("closing",))

        reasons = []
        if self.kill_file_present():
            reasons.append("kill_switch_file")
        if S.killed:
            reasons.append(f"killed:{S.kill_reason}")
        if S.daily_pnl <= -L.max_daily_loss:
            self.trip("daily_loss")
            reasons.append("daily_loss_cap")
        if data_age_s > L.max_data_age_s:
            reasons.append("stale_data")
        if spread_bps > L.max_spread_bps:
            reasons.append("spread_too_wide")
        while S.trade_times and S.trade_times[0] < ts_ms - 3_600_000:
            S.trade_times.popleft()
        if len(S.trade_times) >= L.max_trades_per_hour:
            reasons.append("trade_rate_limit")
        room = L.max_position - abs(pos)  # not closing, so pos is flat or on the same side
        qty = min(intent.qty, max(room, 0.0))
        if qty <= 1e-12:
            reasons.append("position_limit")
        if reasons:
            return RiskDecision(False, 0.0, False, tuple(reasons))
        return RiskDecision(True, qty, False, ("ok",) if qty == intent.qty else ("clipped_to_limit",))


def wall_time_ms() -> int:
    return int(time.time() * 1000)
