"""Level-flow absorption fade, ported from a validated futures mechanism.

The original edge (NQ futures, 2.3y three-period validation; the same
mechanism independently measured ~3bps/trade on 7.5y of BTC): fade at a
structural level ONLY when visible opposing flow is being absorbed. On an
order-book market the gate is book imbalance + trade delta; on an AMM the
analog is exact on-chain flow: heavy unstaking pressing a support level
while price refuses to follow (velocity_price_divergence) = sellers being
absorbed -> buy the level.

Levels: swing pivots (3 snapshots each side) over ~7d of 30m closes,
merged within half a 24h sigma, plus the rolling 24h low. Long-only by
design: alpha tokens cannot be shorted via staking.

Bracket (in price terms, evaluated on later snapshots): stop below the
level by 0.6 * sigma24; target = entry + 2 * risk; timeout 48h. The
bracket is checked causally on each exit call.

Friction note (AMM): per-side slippage ~= size / pool_depth. This is an
hourly-cadence strategy; keep size <= 0.1% of pool tao_in (~10bp/side).
DEEP_POOL_TAO enforces the deep-pool floor.
"""

from __future__ import annotations

from collections import deque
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

SNAPS_7D = 336          # 7d of 30m snapshots
SNAPS_24H = 48
PIVOT_K = 3             # swing pivot strength (snapshots each side)


@register_strategy("level_flow_absorption", source="external")
class LevelFlowAbsorptionStrategy(Strategy):
    """Buy support levels when unstake pressure is being absorbed."""

    DEEP_POOL_TAO = 5000.0      # deep pools only (slippage discipline)
    UNSTAKE_MIN = -0.02         # stake_velocity_24h <= -2% = real selling pressure
    DIVERGENCE_MIN = 0.015      # price must outrun flow by >= 1.5% (absorption)
    STABILIZE_MIN = -0.005      # 90m momentum not still collapsing
    BAND_SIGMA = 0.35           # level proximity band, in sigma24
    STOP_SIGMA = 0.60           # stop distance below the level, in sigma24
    TARGET_R = 2.0
    TIMEOUT_HOURS = 48.0
    COOLDOWN_SNAPS = 6          # ~3h between signals on the same subnet

    def __init__(self, config):
        super().__init__(config)
        self._hist: dict[int, deque] = {}          # netuid -> deque[(block, close)]
        self._cooldown: dict[int, int] = {}        # netuid -> snapshots since last signal
        self._bracket: dict[int, tuple[float, float]] = {}   # netuid -> (stop, target)

    def name(self) -> StrategyName:
        return StrategyName.EXTERNAL

    # ------------------------------------------------------------------ internals
    def _push(self, netuid: int, snapshot: Snapshot) -> deque:
        h = self._hist.setdefault(netuid, deque(maxlen=SNAPS_7D))
        if not h or h[-1][0] != snapshot.block:
            h.append((snapshot.block, snapshot.alpha_price_tao))
            self._cooldown[netuid] = self._cooldown.get(netuid, 99) + 1
        return h

    @staticmethod
    def _sigma24(closes: list[float]) -> Optional[float]:
        w = closes[-SNAPS_24H:]
        if len(w) < SNAPS_24H // 2:
            return None
        m = sum(w) / len(w)
        var = sum((x - m) ** 2 for x in w) / len(w)
        return var ** 0.5

    def _support_levels(self, closes: list[float], sigma: float) -> list[float]:
        """Swing-low pivots over the history + rolling 24h low, merged."""
        levels: list[float] = []
        n = len(closes)
        for i in range(PIVOT_K, n - PIVOT_K):
            c = closes[i]
            if all(closes[i - k] > c and closes[i + k] > c for k in range(1, PIVOT_K + 1)):
                if all(abs(c - lv) > 0.5 * sigma for lv in levels):
                    levels.append(c)
        lo24 = min(closes[-SNAPS_24H:]) if len(closes) >= SNAPS_24H else None
        if lo24 is not None and all(abs(lo24 - lv) > 0.5 * sigma for lv in levels):
            levels.append(lo24)
        return levels

    # ------------------------------------------------------------------ interface
    def generate_entry_signal(
        self, netuid: int, features: Features, snapshot: Snapshot
    ) -> Optional[Signal]:
        h = self._push(netuid, snapshot)
        closes = [c for _, c in h]
        if len(closes) < SNAPS_24H:
            return None
        if (features.pool_depth_tao or 0) < self.DEEP_POOL_TAO:
            return None
        if self._cooldown.get(netuid, 99) < self.COOLDOWN_SNAPS:
            return None
        sigma = self._sigma24(closes)
        price = snapshot.alpha_price_tao
        if sigma is None or sigma <= 0 or price <= 0:
            return None

        # absorption gate: heavy unstake, price refusing to follow, stabilizing
        sv24 = features.stake_velocity_24h
        div = features.velocity_price_divergence   # velocity - price momentum
        pm90 = features.price_momentum_90m
        if sv24 is None or div is None:
            return None
        if sv24 > self.UNSTAKE_MIN:
            return None
        if -div < self.DIVERGENCE_MIN:             # need price_momentum - velocity >= min
            return None
        if pm90 is not None and pm90 < self.STABILIZE_MIN:
            return None

        # at a support level: price within the band ABOVE a level
        levels = self._support_levels(closes[:-1], sigma)   # exclude current close
        near = [lv for lv in levels
                if 0 <= price - lv <= self.BAND_SIGMA * sigma]
        if not near:
            return None
        level = max(near)
        stop = level - self.STOP_SIGMA * sigma
        risk = price - stop
        if risk <= 0 or risk > 3 * sigma:
            return None
        target = price + self.TARGET_R * risk
        self._bracket[netuid] = (stop, target)
        self._cooldown[netuid] = 0
        strength = min(1.0, (-sv24) / 0.05)
        return Signal(
            timestamp=snapshot.timestamp,
            netuid=netuid,
            direction=Direction.BUY,
            strategy=self.name(),
            strength=max(0.2, strength),
            reason=(f"absorption at support on SN{netuid}: level {level:.6g}, "
                    f"unstake {sv24*100:.1f}%/24h absorbed (div {div*100:.1f}%), "
                    f"stop {stop:.6g} target {target:.6g}"),
            features=features.to_dict(),
        )

    def generate_exit_signal(
        self, netuid: int, features: Features, snapshot: Snapshot, position: Position
    ) -> Optional[Signal]:
        self._push(netuid, snapshot)
        price = snapshot.alpha_price_tao
        stop_target = self._bracket.get(netuid)
        if stop_target is None and position.entry_price:
            # bracket lost (restart): rebuild a conservative one from entry
            closes = [c for _, c in self._hist.get(netuid, [])]
            sigma = self._sigma24(closes) if closes else None
            if sigma:
                stop = position.entry_price - self.STOP_SIGMA * sigma
                stop_target = (stop, position.entry_price
                               + self.TARGET_R * (position.entry_price - stop))
                self._bracket[netuid] = stop_target
        if stop_target is not None:
            stop, target = stop_target
            if price <= stop:
                self._bracket.pop(netuid, None)
                return Signal(
                    timestamp=snapshot.timestamp, netuid=netuid, direction=Direction.SELL,
                    strategy=self.name(), strength=1.0,
                    reason=f"stop on SN{netuid}: {price:.6g} <= {stop:.6g} (level broke)",
                    features=features.to_dict(),
                )
            if price >= target:
                self._bracket.pop(netuid, None)
                return Signal(
                    timestamp=snapshot.timestamp, netuid=netuid, direction=Direction.SELL,
                    strategy=self.name(), strength=1.0,
                    reason=f"target on SN{netuid}: {price:.6g} >= {target:.6g} (2R)",
                    features=features.to_dict(),
                )
        if position.hold_duration_hours(snapshot.timestamp) >= self.TIMEOUT_HOURS:
            self._bracket.pop(netuid, None)
            return Signal(
                timestamp=snapshot.timestamp, netuid=netuid, direction=Direction.SELL,
                strategy=self.name(), strength=0.8,
                reason=f"timeout ({self.TIMEOUT_HOURS:.0f}h) on SN{netuid}",
                features=features.to_dict(),
            )
        return None
