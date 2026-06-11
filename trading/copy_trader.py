"""Copy trading: mirror one coldkey's on-chain stake events.

The leader is watched through OpenTaoAPI's stake-event ledger
(``/api/v1/traders/{coldkey}/events``), which decodes actual
StakeAdded/StakeRemoved events from chain. Each cycle the copier pulls
events newer than the last one it processed and mirrors them:

  - Leader buys netuid N with X TAO: we buy ``X * copy_scale``, capped
    by the risk manager (pool depth, slippage, concentration, reserve).
  - Leader sells a fraction of their N position: we sell the same
    fraction of ours. The feed annotates each sell with
    ``fraction_of_position`` so partial exits mirror correctly.

What copy trading is NOT: front-running. Events are visible only after
the block executes (and intra-block ordering is randomized on
Bittensor), so the copier always pays a later price than the leader.
The bet is that good traders' entries precede further drift, not that
you can capture their fill.

Honest failure modes to expect: latency drag (you enter after the move
the leader caused), rate-limit drops (your hotkey is cooling down when
the leader trades), and leaders whose edge IS the latency (arb bots
that close in the same block cannot be copied profitably; check the
leaderboard's hold pattern before following someone).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from .config import TradingConfig
from .models import Direction, Signal, Snapshot, StrategyName
from .paper_trader import PaperTrader
from .portfolio import PortfolioTracker

logger = logging.getLogger(__name__)


class CopyTrader(PaperTrader):
    """Event-driven mirror of a leader coldkey. Reuses PaperTrader's
    execution hooks, persistence, and risk manager; replaces the
    signal-scan cycle with an event-replay cycle."""

    def __init__(
        self,
        portfolio_id: int,
        config: TradingConfig,
        portfolio: PortfolioTracker,
        api_client,
        database,
        last_copied_block: int = 0,
    ):
        super().__init__(
            portfolio_id=portfolio_id,
            config=config,
            portfolio=portfolio,
            api_client=api_client,
            database=database,
        )
        if not config.copy_coldkey:
            raise ValueError("CopyTrader requires config.copy_coldkey")
        self.leader = config.copy_coldkey
        self.last_copied_block = last_copied_block

    def _init_strategies(self) -> None:
        # No signal strategies; trades come from the leader's events.
        self.strategies = []
        self.drain_detector = None
        logger.info(
            "Copy portfolio %d follows %s (scale %.2fx)",
            self.portfolio_id, self.config.copy_coldkey, self.config.copy_scale,
        )

    async def run_once(self) -> dict:
        stale, detail = await self.api_client.is_stale()
        if stale:
            logger.info("Copy: skipping cycle, upstream API stale: %s", detail)
            return {"skipped": "upstream_stale"}

        try:
            events = await self.api_client.get_trader_events(
                self.leader, since_block=self.last_copied_block + 1
            )
        except Exception:
            logger.exception("Copy: leader event fetch failed")
            return {"skipped": "event_fetch_failed"}

        history = await self._load_history()
        current_snaps: dict[int, Snapshot] = {
            n: buf[-1] for n, buf in history.items() if buf
        }

        now = datetime.now(timezone.utc)
        executed = []
        mirrored = skipped = 0

        for ev in events:
            netuid = int(ev["netuid"])
            block = int(ev["block"])
            if netuid in self.config.exclude_netuids:
                self.last_copied_block = max(self.last_copied_block, block)
                continue
            snap = current_snaps.get(netuid)
            if snap is None:
                logger.info("Copy: no snapshot for SN%d, skipping event", netuid)
                self.last_copied_block = max(self.last_copied_block, block)
                skipped += 1
                continue

            if ev["action"] == "add":
                trade, meta = await self._mirror_buy(ev, snap, current_snaps, now)
            else:
                trade, meta = await self._mirror_sell(ev, snap)

            if trade is not None:
                executed.append((trade, meta))
                mirrored += 1
            else:
                skipped += 1
            self.last_copied_block = max(self.last_copied_block, block)

        state = self.portfolio.get_state(now, current_snaps)

        for trade, meta in executed:
            await self.database.insert_paper_trade(
                self.portfolio_id, trade,
                extrinsic_hash=meta.get("extrinsic_hash"),
                executed_block=meta.get("executed_block"),
            )
        await self.database.replace_paper_positions(
            self.portfolio_id, self.portfolio.positions
        )
        await self.database.insert_paper_value_history(
            self.portfolio_id,
            timestamp=now.isoformat(),
            free_tao=state.free_tao,
            total_value_tao=state.total_value_tao,
            total_pnl_tao=state.total_pnl_tao,
            drawdown_pct=state.drawdown_pct,
            num_open_positions=len(state.positions),
        )
        await self.database.update_paper_portfolio_runtime(
            self.portfolio_id,
            peak_value=self.portfolio.peak_value,
            free_tao=self.portfolio.free_tao,
            hotkey_cooldowns=self.portfolio.hotkey_cooldowns,
            last_cycle_at=now.isoformat(),
            last_copied_block=self.last_copied_block,
        )

        return {
            "leader_events": len(events),
            "mirrored": mirrored,
            "skipped": skipped,
            "open_positions": len(self.portfolio.positions),
            "value_tao": state.total_value_tao,
            "pnl_pct": state.total_pnl_pct,
        }

    async def _mirror_buy(self, ev, snap, current_snaps, now):
        netuid = int(ev["netuid"])
        if netuid in self.portfolio.positions:
            # The leader added to an existing position; v1 keeps one lot
            # per subnet, so we hold what we have.
            logger.info("Copy: already hold SN%d, not adding", netuid)
            return None, {}

        desired = float(ev["tao_amount"]) * self.config.copy_scale
        sig = Signal(
            timestamp=now,
            netuid=netuid,
            direction=Direction.BUY,
            strategy=StrategyName.EXTERNAL,
            strength=1.0,
            reason=(
                f"copy {self.leader[:8]}: bought {ev['tao_amount']:.2f} TAO "
                f"of SN{netuid} at block {ev['block']}"
            ),
            features={},
        )
        state = self.portfolio.get_state(now, current_snaps)
        allowed, reason, amount = self.risk.check_entry(sig, state, snap)
        if not allowed:
            logger.info("Copy: risk rejected SN%d buy (%s)", netuid, reason)
            return None, {}
        amount = min(amount, desired)
        if amount < 0.01:
            logger.info("Copy: SN%d mirror size %.4f TAO too small", netuid, amount)
            return None, {}
        hotkey = self.portfolio.get_available_hotkey(snap.block)
        if hotkey is None:
            logger.info("Copy: no hotkey off cooldown for SN%d buy", netuid)
            return None, {}
        return await self._execute_buy(sig, amount, snap, hotkey)

    async def _mirror_sell(self, ev, snap):
        netuid = int(ev["netuid"])
        position = self.portfolio.positions.get(netuid)
        if position is None:
            return None, {}
        cooldown_end = (
            self.portfolio.hotkey_cooldowns.get(position.hotkey_id, 0)
            + self.config.blocks_per_cooldown
        )
        if snap.block < cooldown_end:
            logger.info("Copy: hotkey cooling down, cannot mirror SN%d sell", netuid)
            return None, {}
        fraction = ev.get("fraction_of_position") or 1.0
        reason = (
            f"copy {self.leader[:8]}: sold {fraction:.0%} of SN{netuid} "
            f"at block {ev['block']}"
        )
        return await self._execute_sell(
            netuid, snap, reason, StrategyName.EXTERNAL, fraction=fraction
        )
