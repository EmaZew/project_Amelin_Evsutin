"""Adaptive basis trading strategy with volatility-thresholded collateral.

Improvement over the original ``BasisTradingStrategy``: instead of a fixed
target leverage band (MIN/TARGET/MAX), the target leverage is chosen each
hour from an EWMA estimate of realized volatility:

    sigma_t^2 = (1 - lambda) * r_t^2 + lambda * sigma_{t-1}^2,  r_t = log(P_t / P_{t-1})

Rule (threshold policy, calibrated on a warm-up window):
    if sigma_t > tau_high: target leverage = LEV_HIGH_VOL  (de-risk, e.g. 1)
    if sigma_t < tau_low:  target leverage = LEV_LOW_VOL   (re-risk, e.g. 3)
    else: keep the previous target.

Thresholds ``tau_low`` / ``tau_high`` are the ``TAU_LOW_Q`` / ``TAU_HIGH_Q``
percentiles of the EWMA volatility path over the calibration (warm-up)
window. Rebalancing then happens whenever realized leverage leaves
``[target - REBALANCE_BAND, target + REBALANCE_BAND]``, reusing the parent
rebalancing mechanics unchanged.

No look-ahead: at bar ``t`` the decision is made from the EWMA estimate
built on returns ``r_1..r_{t-1}`` only — the current bar's return ``r_t`` is
absorbed into the estimate *after* this bar's actions have been determined.
The framework executes ``predict()`` actions at the current bar's close, so
conditioning the decision on ``r_t`` would trade on information that is only
complete at the very moment of execution (flagged in review). The signal is
therefore lagged by one bar.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from fractal.strategies.basis_trading_strategy import (
    BasisTradingStrategy, BasisTradingStrategyHyperparams,
)


@dataclass
class AdaptiveBasisHyperparams(BasisTradingStrategyHyperparams):
    LEV_LOW_VOL: float = 3.0   # target leverage in calm regime
    LEV_HIGH_VOL: float = 1.0  # target leverage in stressed regime
    VOL_LAMBDA: float = 0.94   # EWMA decay (RiskMetrics)
    WARMUP_HOURS: int = 24 * 90  # calibration window length in bars
    TAU_LOW_Q: float = 0.40    # low-vol threshold quantile of warm-up EWMA vol
    TAU_HIGH_Q: float = 0.70   # high-vol threshold quantile
    REBALANCE_BAND: float = 1.0  # allowed deviation of realized leverage from target


class AdaptiveBasisStrategy(BasisTradingStrategy):
    """Basis trading with adaptive collateral management via EWMA volatility."""

    _hyperparams = AdaptiveBasisHyperparams

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._returns: deque = deque(maxlen=100000)
        self._prev_price: float | None = None
        self._ewma_var: float | None = None
        self._tau_low: float | None = None
        self._tau_high: float | None = None
        self._current_target: float = self._params.TARGET_LEVERAGE
        self._vol_trace: list = []

    @property
    def ewma_vol(self) -> float:
        return float(np.sqrt(self._ewma_var)) if self._ewma_var is not None else float('nan')

    def vol_trace(self):
        """Per-bar (timestamp, ewma_vol, target) trace for diagnostics."""
        return self._vol_trace

    def _update_vol(self) -> None:
        price = self.get_entity('HEDGE').global_state.mark_price
        if self._prev_price is not None and self._prev_price > 0 and price > 0:
            r = float(np.log(price / self._prev_price))
            self._returns.append(r)
            lam = self._params.VOL_LAMBDA
            if self._ewma_var is None:
                self._ewma_var = r * r
            else:
                self._ewma_var = (1 - lam) * r * r + lam * self._ewma_var
        self._prev_price = price

    def _maybe_calibrate(self, bar_index: int) -> None:
        # Calibrate thresholds once at the end of the warm-up window.
        if (self._tau_low is None and self._ewma_var is not None
                and bar_index >= self._params.WARMUP_HOURS and len(self._returns) >= self._params.WARMUP_HOURS):
            # Recompute the EWMA-vol path over the warm-up window.
            lam = self._params.VOL_LAMBDA
            var = None
            path = []
            for r in list(self._returns)[-self._params.WARMUP_HOURS:]:
                var = r * r if var is None else (1 - lam) * r * r + lam * var
                path.append(float(np.sqrt(var)))
            self._tau_low = float(np.quantile(path, self._params.TAU_LOW_Q))
            self._tau_high = float(np.quantile(path, self._params.TAU_HIGH_Q))

    def predict(self) -> list:
        # ``self._returns`` holds r_1..r_{t-1} at this point: the estimate and
        # thresholds below use only information available BEFORE the current
        # bar closes (one-bar lag, see module docstring).
        bar_index = len(self._returns)
        self._maybe_calibrate(bar_index)

        hedge = self.get_entity('HEDGE')

        if hedge.balance == 0 and self.get_entity('SPOT').balance == 0:
            # Initial deposit handled by the parent; record vol trace and pass through.
            self._vol_trace.append((bar_index, self.ewma_vol, self._current_target))
            actions = super().predict()
            self._update_vol()  # absorb r_t only after this bar's actions are set
            return actions

        # Choose target leverage from the EWMA-vol regime (lagged estimate).
        if self._tau_high is not None and self.ewma_vol > self._tau_high:
            self._current_target = self._params.LEV_HIGH_VOL
        elif self._tau_low is not None and self.ewma_vol < self._tau_low:
            self._current_target = self._params.LEV_LOW_VOL
        # else: keep previous target (hysteresis band)

        self._vol_trace.append((bar_index, self.ewma_vol, self._current_target))

        # Delegate to the parent band-rebalancing logic with the adaptive band.
        self._params.TARGET_LEVERAGE = self._current_target
        self._params.MIN_LEVERAGE = max(0.5, self._current_target - self._params.REBALANCE_BAND)
        self._params.MAX_LEVERAGE = self._current_target + self._params.REBALANCE_BAND
        actions = super().predict()
        self._update_vol()  # absorb r_t only after this bar's actions are set
        return actions
