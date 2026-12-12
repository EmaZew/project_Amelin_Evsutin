"""Fixed and rolling-volatility GBM collateral controllers for Fractal."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from fractal.strategies.basis_trading_strategy import (
    BasisTradingStrategy, BasisTradingStrategyHyperparams,
)
from collateral import collateral_band, estimate_parameters


@dataclass
class GBMParams(BasisTradingStrategyHyperparams):
    THETA: float = 0.05
    VENUE_MAX_LEVERAGE: float = 20.0
    WARMUP_HOURS: int = 4344
    WINDOW: int = 168
    UPDATE_INTERVAL: int = 1
    BETWEEN_UPDATES: str = "hold"  # "hold" or "fixed" (historical sensitivity runs)
    FUNDING_H: int = 168
    COST_FRACTION: float = 0.0002
    ADAPTIVE: bool = True


class GBMBasisStrategy(BasisTradingStrategy):
    _hyperparams = GBMParams

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prices = deque(maxlen=self._params.WINDOW + 1)
        self._train_prices = []
        self._train_funding = []
        self._mu = None
        self._sigma = None
        self._funding = None
        self._fixed_band = None
        self._current_sigma = None
        self._current_band = None
        if self._params.UPDATE_INTERVAL < 1:
            raise ValueError("UPDATE_INTERVAL must be positive")
        if self._params.BETWEEN_UPDATES not in ("hold", "fixed"):
            raise ValueError("BETWEEN_UPDATES must be hold or fixed")
        self._bar = 0
        self.band_trace = []
        self.liquidations = 0
        self.rebalances = 0

    def _band(self, sigma):
        p = self._params
        return collateral_band(p.THETA, self._mu, sigma, self._funding,
                               p.COST_FRACTION, 0.95 * p.VENUE_MAX_LEVERAGE)

    def predict(self):
        hedge = self.get_entity('HEDGE')
        spot = self.get_entity('SPOT')
        price = float(hedge.global_state.mark_price)
        p = self._params
        equity = hedge.balance + spot.balance
        alpha = hedge.balance / equity if equity > 0 else np.nan
        liquidated = self._bar > 0 and hedge.balance == 0 and spot.balance > 0
        if liquidated:
            self.liquidations += 1

        if self._bar < p.WARMUP_HOURS:
            # Both strategies run the original fixed 1x/2x/3x policy in H1.
            actions = super().predict()
            self._train_prices.append(price)
            self._train_funding.append(float(hedge.global_state.funding_rate))
            lower, target, upper = 1/4, 1/3, 1/2
            sigma = np.nan
        else:
            if self._mu is None:
                self._mu, self._sigma = estimate_parameters(self._train_prices)
                self._funding = float(np.mean(self._train_funding) * p.FUNDING_H)
                self._fixed_band = self._band(self._sigma)
            if p.ADAPTIVE:
                update = (self._current_band is None or
                          (self._bar - p.WARMUP_HOURS) % p.UPDATE_INTERVAL == 0)
                if update:
                    self._current_sigma = estimate_parameters(list(self._prices))[1]
                    self._current_band = self._band(self._current_sigma)
                if update or p.BETWEEN_UPDATES == "hold":
                    sigma = self._current_sigma
                    lower, target, upper = self._current_band
                else:
                    sigma = self._sigma
                    lower, target, upper = self._fixed_band
            else:
                sigma = self._sigma
                lower, target, upper = self._fixed_band
            # Test the actual collateral share: spot and perp prices may differ.
            p.TARGET_LEVERAGE = (1 - target) / target
            if liquidated or equity <= 0:
                actions = super().predict()
            elif alpha < lower or alpha > upper:
                actions = self._rebalance()
            else:
                actions = []

        if self._bar > 0 and actions:
            self.rebalances += 1
        self.band_trace.append((self._bar, sigma, alpha, lower, target, upper,
                                int(bool(actions) and self._bar > 0), int(liquidated)))
        # Append current price AFTER the decision; both estimates are lagged.
        self._prices.append(price)
        self._bar += 1
        return actions
