"""Cross-sectional momentum + flow, gated by TAO regime.

Port of a validated futures-book satellite (cross-sectional index momentum)
to the alpha-token cross-section, with the one correction that survived
out-of-sample there: the edge is long-beta, so it only runs when TAO itself
is in an up-regime; otherwise it exits everything and sits in TAO.

Entry universe each tick: subnets seen in the last 2h with pool depth >=
MIN_DEPTH_TAO. Rank by blended momentum (0.5*7d + 0.3*72h + 0.2*24h),
require positive 7d stake velocity (flow confirms price), hold the top
TOP_N. Exit on regime-off, on falling out of the top 2*TOP_N buffer after
a minimum hold, or on a hard 24h reversal.

Friction note (AMM): per-side slippage ~= size / pool_depth. At weekly-ish
turnover this book tolerates ~1% of pool depth per position; the runner's
sizing should stay at or under that.
"""

from __future__ import annotations

import time
from typing import Optional

from ..models import (
    Direction,
    Features,
    Position,
    Signal,
    Snapshot,
    StrategyName,
)
from . import register_strategy
from .base import Strategy


@register_strategy("xsec_regime_momentum", source="external")
class XsecRegimeMomentumStrategy(Strategy):
    """TAO-regime-gated cross-sectional momentum with flow confirmation."""

    MIN_DEPTH_TAO = 2000.0        # eligibility floor (slippage + junk filter)
    TOP_N = 5                     # held names
    BUFFER_MULT = 2               # exit only below rank TOP_N * BUFFER_MULT
    MIN_HOLD_HOURS = 24.0         # no rank-churn exits before this
    HARD_REVERSAL_24H = -0.08     # panic exit regardless of hold time
    REGIME_LEN = 240              # ~5d of 30m TAO closes for the regime SMA
    FRESH_SECONDS = 2 * 3600      # peers count if seen within this window

    def __init__(self, config):
        super().__init__(config)
        self._peers: dict[int, tuple[float, float]] = {}   # netuid -> (score, seen_ts)
        self._tao_hist: list[float] = []                   # TAO usd closes (dedup by block)
        self._last_block: int = -1

    def name(self) -> StrategyName:
        return StrategyName.EXTERNAL

    # ------------------------------------------------------------------ internals
    def _update_tao_regime(self, snapshot: Snapshot) -> bool:
        """True = up-regime (TAO above its rolling mean). Causal: uses closes
        up to and including the current block, mirroring the futures rule
        (prior close vs 5d SMA) at snapshot granularity."""
        if snapshot.block != self._last_block:
            self._last_block = snapshot.block
            self._tao_hist.append(snapshot.tao_price_usd)
            if len(self._tao_hist) > self.REGIME_LEN + 8:
                del self._tao_hist[: len(self._tao_hist) - self.REGIME_LEN - 8]
        if len(self._tao_hist) < self.REGIME_LEN // 4:
            return False                                    # warmup: stand down
        window = self._tao_hist[-self.REGIME_LEN:]
        sma = sum(window) / len(window)
        return snapshot.tao_price_usd > sma

    @staticmethod
    def _blend(features: Features) -> Optional[float]:
        p7, p72, p24 = (features.price_momentum_7d,
                        features.price_momentum_72h,
                        features.price_momentum_24h)
        if p7 is None or p72 is None or p24 is None:
            return None
        return 0.5 * p7 + 0.3 * p72 + 0.2 * p24

    def _rank_of(self, netuid: int, now_ts: float) -> tuple[Optional[int], int]:
        fresh = [(uid, s) for uid, (s, ts) in self._peers.items()
                 if now_ts - ts <= self.FRESH_SECONDS]
        fresh.sort(key=lambda x: x[1], reverse=True)
        for i, (uid, _) in enumerate(fresh):
            if uid == netuid:
                return i + 1, len(fresh)
        return None, len(fresh)

    # ------------------------------------------------------------------ interface
    def generate_entry_signal(
        self, netuid: int, features: Features, snapshot: Snapshot
    ) -> Optional[Signal]:
        up = self._update_tao_regime(snapshot)
        score = self._blend(features)
        now_ts = time.time()
        if score is not None and (features.pool_depth_tao or 0) >= self.MIN_DEPTH_TAO:
            self._peers[netuid] = (score, now_ts)
        if not up or score is None or score <= 0:
            return None
        sv7 = features.stake_velocity_7d
        if sv7 is None or sv7 <= 0:
            return None                                     # flow must confirm
        if (features.pool_depth_tao or 0) < self.MIN_DEPTH_TAO:
            return None
        rank, n_peers = self._rank_of(netuid, now_ts)
        if rank is None or n_peers < self.TOP_N or rank > self.TOP_N:
            return None
        strength = max(0.2, 1.0 - (rank - 1) / self.TOP_N)
        return Signal(
            timestamp=snapshot.timestamp,
            netuid=netuid,
            direction=Direction.BUY,
            strategy=self.name(),
            strength=strength,
            reason=(f"xsec momentum: SN{netuid} rank {rank}/{n_peers}, "
                    f"blend {score*100:.1f}%, sv7 {sv7*100:.1f}%, TAO regime UP"),
            features=features.to_dict(),
        )

    def generate_exit_signal(
        self, netuid: int, features: Features, snapshot: Snapshot, position: Position
    ) -> Optional[Signal]:
        up = self._update_tao_regime(snapshot)
        if not up:
            return Signal(
                timestamp=snapshot.timestamp, netuid=netuid, direction=Direction.SELL,
                strategy=self.name(), strength=1.0,
                reason=f"TAO regime OFF: exit SN{netuid} (hold only in up-regime)",
                features=features.to_dict(),
            )
        pm24 = features.price_momentum_24h
        if pm24 is not None and pm24 <= self.HARD_REVERSAL_24H:
            return Signal(
                timestamp=snapshot.timestamp, netuid=netuid, direction=Direction.SELL,
                strategy=self.name(), strength=1.0,
                reason=f"hard 24h reversal {pm24*100:.1f}% on SN{netuid}",
                features=features.to_dict(),
            )
        if position.hold_duration_hours(snapshot.timestamp) < self.MIN_HOLD_HOURS:
            return None
        score = self._blend(features)
        if score is not None:
            self._peers[netuid] = (score, time.time())
        rank, n_peers = self._rank_of(netuid, time.time())
        if rank is not None and rank > self.TOP_N * self.BUFFER_MULT:
            return Signal(
                timestamp=snapshot.timestamp, netuid=netuid, direction=Direction.SELL,
                strategy=self.name(), strength=0.7,
                reason=f"rank decay: SN{netuid} rank {rank}/{n_peers} below buffer",
                features=features.to_dict(),
            )
        return None
