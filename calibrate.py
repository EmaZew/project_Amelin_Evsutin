"""Calibration grid for the adaptive EWMA basis strategy.

Protocol: parameters are selected on the in-sample period (H1 2025,
Jan-Jun) by Sharpe ratio, then evaluated out-of-sample (H2 2025, Jul-Dec).
Results for the full year are also recorded.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_experiments import (  # noqa: E402
    FIGURES, INITIAL_BALANCE, IS_OOS_SPLIT, PERP_FEE, PERP_MAX_LEVERAGE,
    RESULTS, SPOT_FEE, build_observations, load_data, safe_sharpe,
)
from strategies.adaptive_basis import AdaptiveBasisHyperparams, AdaptiveBasisStrategy  # noqa: E402
from strategies.binance_spot import BinanceSpotEntity  # noqa: E402

from fractal.core.base import NamedEntity
from fractal.core.entities import SimplePerpEntity


def run_once(obs, params) -> dict:
    class _R(AdaptiveBasisStrategy):
        def set_up(self):
            self.register_entity(NamedEntity('HEDGE', SimplePerpEntity(
                trading_fee=PERP_FEE, max_leverage=PERP_MAX_LEVERAGE)))
            self.register_entity(NamedEntity('SPOT', BinanceSpotEntity(trading_fee=SPOT_FEE)))
            super().set_up()

    s = _R(debug=False, params=params)
    result = s.run(obs)
    df = result.to_dataframe()
    df.index = pd.to_datetime(df['timestamp'], utc=True)  # time-indexed for IS/OOS split
    df['total'] = df['SPOT_balance'] + df['HEDGE_balance']
    rets = df['total'].pct_change().dropna()
    hp = 24 * 365
    # Same strict split as run_experiments: the 2025-07-01 00:00 bar belongs
    # to OOS only (no overlap between the two samples).
    rets_is = rets[rets.index < IS_OOS_SPLIT]
    rets_oos = rets[rets.index >= IS_OOS_SPLIT]
    sharpe_is = safe_sharpe(rets_is)
    sharpe_oos = safe_sharpe(rets_oos)
    sharpe_full = safe_sharpe(rets)
    acc = df['total'].iloc[-1] / INITIAL_BALANCE - 1
    return {
        'LEV_LOW_VOL': params.LEV_LOW_VOL, 'LEV_HIGH_VOL': params.LEV_HIGH_VOL,
        'VOL_LAMBDA': params.VOL_LAMBDA, 'TAU_LOW_Q': params.TAU_LOW_Q,
        'TAU_HIGH_Q': params.TAU_HIGH_Q, 'REBALANCE_BAND': params.REBALANCE_BAND,
        'sharpe_is': sharpe_is, 'sharpe_oos': sharpe_oos, 'sharpe_full': sharpe_full,
        'acc_return': acc, 'fees': result.get_default_metrics().fees_paid,
        'turnover': result.get_default_metrics().turnover,
    }


def params_from_row(row: pd.Series) -> AdaptiveBasisHyperparams:
    """Rebuild the hyperparams of a grid row (for follow-up IS-only runs)."""
    return AdaptiveBasisHyperparams(
        MIN_LEVERAGE=1.0, TARGET_LEVERAGE=2.0, MAX_LEVERAGE=3.0,
        INITIAL_BALANCE=INITIAL_BALANCE,
        LEV_LOW_VOL=float(row['LEV_LOW_VOL']), LEV_HIGH_VOL=float(row['LEV_HIGH_VOL']),
        VOL_LAMBDA=float(row['VOL_LAMBDA']), WARMUP_HOURS=24 * 90,
        TAU_LOW_Q=float(row['TAU_LOW_Q']), TAU_HIGH_Q=float(row['TAU_HIGH_Q']),
        REBALANCE_BAND=float(row['REBALANCE_BAND']))


def main():
    df = load_data()
    obs = build_observations(df)
    grid = []
    for lev_low in (2.0, 3.0):
        for band in (0.5, 1.0, 1.5):
            for lam in (0.94, 0.97):
                for q_low, q_high in ((0.40, 0.70), (0.30, 0.80)):
                    p = AdaptiveBasisHyperparams(
                        MIN_LEVERAGE=1.0, TARGET_LEVERAGE=2.0, MAX_LEVERAGE=3.0,
                        INITIAL_BALANCE=INITIAL_BALANCE,
                        LEV_LOW_VOL=lev_low, LEV_HIGH_VOL=1.0,
                        VOL_LAMBDA=lam, WARMUP_HOURS=24 * 90,
                        TAU_LOW_Q=q_low, TAU_HIGH_Q=q_high, REBALANCE_BAND=band)
                    row = run_once(obs, p)
                    grid.append(row)
                    print(row)
    g = pd.DataFrame(grid)
    # Deterministic, leakage-free selection (fixed in review): several grid
    # points share the top in-sample Sharpe, so row order must not decide the
    # winner. Among configurations with IS Sharpe equal up to TIE_TOL we prefer
    # the cheaper one. IMPORTANT: fees/turnover of the full-year runs include
    # OOS trades, so the tie-break compares fees/turnover from SEPARATE
    # in-sample-only runs (Jan-Jun, 'fees_is'/'turnover_is') - the OOS data is
    # never touched during selection. OOS stays a pure diagnostic metric.
    TIE_TOL = 1e-9
    best_is = g['sharpe_is'].max()
    tied = g[g['sharpe_is'] >= best_is - TIE_TOL]
    if len(tied) > 1:
        obs_is = [o for o in obs if getattr(o, 'timestamp') < IS_OOS_SPLIT]
        print(f'\n{len(tied)} configurations tie at IS Sharpe ({best_is:.6f}, '
              f'tol {TIE_TOL}); running IS-only backtests for a leakage-free tie-break...')
        fees_is, turnover_is = [], []
        for _, row in tied.iterrows():
            is_row = run_once(obs_is, params_from_row(row))
            fees_is.append(is_row['fees'])
            turnover_is.append(is_row['turnover'])
        tied = tied.assign(fees_is=fees_is, turnover_is=turnover_is)
        best = tied.sort_values(['fees_is', 'turnover_is'], ascending=True,
                                kind='mergesort').iloc[0]
        tie_note = 'tie-break on IS-period fees, then IS-period turnover'
    else:
        best = tied.iloc[0]
        tie_note = 'unique maximum, no tie-break needed'
    g.to_csv(RESULTS / 'metrics_grid.csv', index=False)
    print('\nBEST by in-sample Sharpe:', tie_note)
    print(best)


if __name__ == '__main__':
    main()
