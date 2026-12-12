"""Binance spot entity: SimpleSpotExchange with an explicit ``price`` field.

The original ``BasisTradingStrategy`` reads ``spot.global_state.price`` for
sizing rebalances. ``SimpleSpotExchangeGlobalState`` carries an OHLCV bar
(trades execute at ``close``) but has no ``price`` alias, which is why the
first draft mistakenly plugged in ``UniswapV3SpotEntity`` (a CEX-style price
entity with different fee semantics).

``BinanceSpotEntity`` keeps the honest Binance spot mechanics of
``SimpleSpotExchange`` (taker fee charged on the received asset, execution at
the hourly close) and only extends the global state with a ``price`` field
mirroring ``close`` so the strategy API is satisfied.
"""
from dataclasses import dataclass

from fractal.core.entities.simple.spot import (
    SimpleSpotExchange, SimpleSpotExchangeGlobalState, SimpleSpotExchangeInternalState,
)


@dataclass
class BinanceSpotGlobalState(SimpleSpotExchangeGlobalState):
    """OHLCV bar from Binance spot klines plus a ``price`` alias of ``close``."""
    price: float = 0.0


class BinanceSpotEntity(SimpleSpotExchange):
    """Binance spot exchange entity driven by OHLCV bars."""

    _internal_state: SimpleSpotExchangeInternalState
    _global_state: BinanceSpotGlobalState

    def _initialize_states(self) -> None:
        self._global_state = BinanceSpotGlobalState()
        self._internal_state = SimpleSpotExchangeInternalState()

    def update_state(self, state: BinanceSpotGlobalState) -> None:
        # Keep price and close in sync if callers set only one of them.
        if state.price == 0.0 and state.close != 0.0:
            state.price = state.close
        elif state.close == 0.0 and state.price != 0.0:
            state.close = state.price
        self._global_state = state
