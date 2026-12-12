"""Run all experiments: lending baselines (historical Aave + constant 5%),
static basis (1x and 2x, no rebalancing), dynamic basis (original fractal
BasisTradingStrategy), the adaptive EWMA strategy and the GBM
collateral controllers (teammate module: fixed, adaptive 168h, adaptive 336h).

Outputs:
  results/<name>.csv       per-hour balances / states
  results/metrics_<name>.csv  per-strategy summary
  results/metrics.csv      combined summary table (all strategies)

The GBM strategies are executed inside this scenario (run_gbm.run_one /
run_gbm_extended.run_one) so that the stale-metrics cleanup below can never
wipe their results, and so that "one command reproduces everything":

    python run_experiments.py          # all 13 configurations + metrics.csv
    python build_metrics.py            # unified human-readable summary
    python plots.py                    # all figures

Canonical returns (accumulated_return / apy / cagr) are computed from the
realised balance path (final/initial - 1), NOT from fractal's internal
accumulated_return, which uses a slightly different annualisation convention
(fixed per teammate review). Fractal's own metric fields are kept for
reference in the per-strategy CSVs under their original names.

To add a new strategy (e.g. the GBM-collateral variant): register it in
BASIS_STRATEGIES (or write a custom runner like the adaptive one and call
finalize_result) — metrics.csv and plots.py pick it up automatically.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fractal.core.base import NamedEntity, Observation
from fractal.core.entities import SimplePerpEntity
from fractal.core.entities.simple.perp import SimplePerpGlobalState
from fractal.strategies.basis_trading_strategy import BasisTradingStrategy, BasisTradingStrategyHyperparams

sys.path.insert(0, str(Path(__file__).parent))
from strategies.adaptive_basis import AdaptiveBasisHyperparams, AdaptiveBasisStrategy  # noqa: E402
from strategies.binance_spot import BinanceSpotEntity, BinanceSpotGlobalState  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

START = datetime(2025, 1, 1, tzinfo=timezone.utc)

# Backtest protocol parameters (documented in README)
INITIAL_BALANCE = 1_000_000.0
SPOT_FEE = 0.0010          # Binance spot taker fee 0.1%
PERP_FEE = 0.0005          # Binance USDT-M taker fee 0.05%
PERP_MAX_LEVERAGE = 20.0   # exchange max leverage for ETHUSDT (MMR = 5%)
LENDING_APY = 0.05         # constant 5% APY lending benchmark (assumption, kept as reference)
HOURS_PER_YEAR = 365 * 24

# Data window: calendar year 2025, hourly bars 2025-01-01 00:00 .. 2025-12-31 23:00.
END_EXCL = pd.Timestamp('2026-01-01', tz='UTC')

# Calibrated parameters (see calibrate.py; selected by in-sample Sharpe on
# H1 2025, tie-break by lower IS-period fees then turnover; H2 2025 untouched)
BEST = dict(LEV_LOW_VOL=2.0, LEV_HIGH_VOL=1.0, VOL_LAMBDA=0.97,
            TAU_LOW_Q=0.30, TAU_HIGH_Q=0.80, REBALANCE_BAND=1.5)


def safe_sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe; NaN for degenerate input (constant returns)."""
    std = returns.std()
    if len(returns) < 2 or std < 1e-10:
        return float('nan')
    return float(returns.mean() / std * np.sqrt(HOURS_PER_YEAR))


# IS/OOS split: the observation at 2025-07-01 00:00 belongs to OOS only.
# Using ``< split`` / ``>= split`` avoids the double counting of the July 1st
# bar that ``loc[:'2025-07-01']`` / ``loc['2025-07-01':]`` produced (review).
IS_OOS_SPLIT = pd.Timestamp('2025-07-01', tz='UTC')


def is_oos_sharpe(bal: pd.Series) -> tuple[float, float, float]:
    if not isinstance(bal.index, pd.DatetimeIndex):
        raise ValueError('balance series must be indexed by timestamp')
    rets = bal.pct_change().dropna()
    return (safe_sharpe(rets[rets.index < IS_OOS_SPLIT]),
            safe_sharpe(rets[rets.index >= IS_OOS_SPLIT]),
            safe_sharpe(rets))


# ---------------------------------------------------------------- data
def load_data():
    spot = pd.read_csv(DATA / 'ethusdt_spot_1h_2025.csv', parse_dates=['openTime'])
    perp = pd.read_csv(DATA / 'ethusdt_perp_1h_2025.csv', parse_dates=['openTime'])
    fund = pd.read_csv(DATA / 'ethusdt_funding_2025.csv', parse_dates=['fundingTime'])

    spot = spot.set_index('openTime').sort_index()
    perp = perp.set_index('openTime').sort_index()
    df = spot.join(perp, suffixes=('', '_perp'), how='inner')
    df = df.rename(columns={'close': 'spot_close', 'close_perp': 'perp_close'})
    # Strict calendar-2025 window: drop the final bar stamped 2026-01-01 00:00
    # so the series holds exactly 8,760 hourly intervals.
    df = df[df.index < END_EXCL]

    # Hourly funding: each 8h funding event is spread evenly over the next 8 hourly bars.
    idx = df.index
    hourly_rate = pd.Series(0.0, index=idx)
    for _, row in fund.iterrows():
        t0 = row['fundingTime']
        if t0 not in idx:
            continue
        pos = idx.get_loc(t0)
        for k in range(8):
            if pos + k < len(idx):
                hourly_rate.iloc[pos + k] += row['fundingRate'] / 8.0
    df['funding_hourly'] = hourly_rate
    return df


def build_observations(df: pd.DataFrame) -> list[Observation]:
    obs = []
    for ts, row in df.iterrows():
        obs.append(Observation(
            timestamp=ts,
            states={
                'SPOT': BinanceSpotGlobalState(
                    open=row['open'], high=row['high'], low=row['low'],
                    close=row['spot_close'], volume=row['volume'], price=row['spot_close']),
                'HEDGE': SimplePerpGlobalState(
                    mark_price=row['perp_close'], funding_rate=row['funding_hourly']),
            }
        ))
    return obs


# ------------------------------------------------------------- strategies
def make_basis_strategy(params):
    """Build a BasisTradingStrategy with SimpleSpot + SimplePerp entities."""

    class _RunnableBasis(BasisTradingStrategy):
        def set_up(self):
            self.register_entity(NamedEntity('HEDGE', SimplePerpEntity(
                trading_fee=PERP_FEE, max_leverage=PERP_MAX_LEVERAGE)))
            self.register_entity(NamedEntity('SPOT', BinanceSpotEntity(trading_fee=SPOT_FEE)))
            super().set_up()

    strategy = _RunnableBasis(debug=False, params=params)
    return strategy


# Registry of parent-strategy baselines. A new variant (e.g. the GBM-collateral
# strategy if it reuses the parent mechanics) can be added here as one entry;
# metrics.csv and plots.py will pick it up automatically.
BASIS_STRATEGIES = {
    # 1x spot + 1x short perp opened once, never rebalanced
    'static_basis': BasisTradingStrategyHyperparams(
        MIN_LEVERAGE=0.0, TARGET_LEVERAGE=1.0, MAX_LEVERAGE=1e9,
        INITIAL_BALANCE=INITIAL_BALANCE),
    # opened at 2x hedge leverage, never rebalanced (teammate review request)
    'static_basis_2x': BasisTradingStrategyHyperparams(
        MIN_LEVERAGE=0.0, TARGET_LEVERAGE=2.0, MAX_LEVERAGE=1e9,
        INITIAL_BALANCE=INITIAL_BALANCE),
    # original dynamic strategy (fractal BasisTradingStrategy)
    'dynamic_basis': BasisTradingStrategyHyperparams(
        MIN_LEVERAGE=1.0, TARGET_LEVERAGE=2.0, MAX_LEVERAGE=3.0,
        INITIAL_BALANCE=INITIAL_BALANCE),
}


# ------------------------------------------------------------- reporting
def position_accounting(df: pd.DataFrame, static: bool = False) -> dict:
    """Unified per-strategy action accounting from the raw per-hour frame.

    rebalances          strategy-initiated position changes (HEDGE_size moves
                        after the open; static configs never trade)
    forced_deleveraging exchange-forced size reductions: for a static config
                        ANY post-open size change is forced (there is no
                        strategy logic that could have moved it)
    liquidations        bars where the perp margin was wiped (HEDGE_balance==0
                        while SPOT_balance>0)
    mean_alpha_oos      mean collateral share HEDGE/total over OOS
    """
    out = {'rebalances': 0, 'forced_deleveraging': 0, 'liquidations': 0,
           'mean_alpha_oos': float('nan')}
    if 'HEDGE_size' not in df.columns:
        return out
    changed = (df['HEDGE_size'].diff().abs() > 1e-9)
    changed.iloc[0] = False  # the initial open is not a rebalance
    if static:
        out['forced_deleveraging'] = int(changed.sum())
    else:
        out['rebalances'] = int(changed.sum())
    out['liquidations'] = int(((df['HEDGE_balance'] == 0)
                               & (df['SPOT_balance'] > 0)).sum())
    equity = df['total_balance'].replace(0, np.nan)
    alpha = df['HEDGE_balance'] / equity
    out['mean_alpha_oos'] = float(alpha.loc[alpha.index >= IS_OOS_SPLIT].mean())
    return out


def balance_metrics(bal: pd.Series) -> dict:
    """Canonical return metrics from the realised balance path (vs $1M initial)."""
    acc = float(bal.iloc[-1] / INITIAL_BALANCE - 1)
    years = len(bal) / HOURS_PER_YEAR
    return {'accumulated_return': acc, 'apy': acc / years,
            'cagr': (1 + acc) ** (1 / years) - 1}


def finalize_result(name: str, result, df: pd.DataFrame,
                    static: bool = False) -> pd.DataFrame:
    """Compute canonical metrics, persist per-hour path and summary CSV."""
    bal = df['total_balance']
    m = result.get_default_metrics()
    s_is, s_oos, s_full = is_oos_sharpe(bal)
    row = {**vars(m), **balance_metrics(bal),
           'sharpe_is': s_is, 'sharpe_oos': s_oos, 'sharpe_full': s_full,
           'oos_return': float(bal.iloc[-1]
                               / bal.loc[bal.index < IS_OOS_SPLIT].iloc[-1] - 1),
           **position_accounting(df, static=static),
           'strategy': name}
    pd.DataFrame([row]).to_csv(RESULTS / f'metrics_{name}.csv', index=False)
    df.to_csv(RESULTS / f'{name}.csv')
    print(f'{name}: return={row["accumulated_return"]*100:.2f}% '
          f'sharpe={row["sharpe"]:.3f} mdd={row["max_drawdown"]:.4f} '
          f'fees={row["fees_paid"]:.1f} turnover={row["turnover"]:.2f}')
    return df


def run_basis(name: str, params, obs) -> pd.DataFrame:
    strategy = make_basis_strategy(params)
    result = strategy.run(obs)
    df = result.to_dataframe()
    df.index = pd.to_datetime(df['timestamp'], utc=True)  # time-indexed for IS/OOS split
    df['total_balance'] = df['SPOT_balance'] + df['HEDGE_balance']
    return finalize_result(name, result, df, static=name.startswith('static'))


# ------------------------------------------------------------- lending
def _run_lending(name: str, df: pd.DataFrame, hourly_factor: pd.Series) -> pd.DataFrame:
    bal = INITIAL_BALANCE * hourly_factor.cumprod()
    out = pd.DataFrame({'total_balance': bal}, index=df.index)
    acc = bal.iloc[-1] / INITIAL_BALANCE - 1
    mdd = float((bal / bal.cummax() - 1).min())
    # Sharpe is meaningless for a (near-)deterministic risk-free stream:
    # report N/A regardless of the tiny day-boundary return variance.
    summary = pd.DataFrame([{
        'strategy': name,
        **balance_metrics(out['total_balance']),
        'sharpe': float('nan'), 'sharpe_is': float('nan'),
        'sharpe_oos': float('nan'), 'sharpe_full': float('nan'),
        'max_drawdown': mdd, 'fees_paid': 0.0, 'turnover': 0.0,
    }])
    summary.to_csv(RESULTS / f'metrics_{name}.csv', index=False)
    out.to_csv(RESULTS / f'{name}.csv')
    print(f'{name}: return={acc*100:.2f}% mdd={mdd:.4f}')
    return out


def lending_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Constant 5% APY lending benchmark (assumed rate, kept as a reference)."""
    rate_h = (1 + LENDING_APY) ** (1 / HOURS_PER_YEAR) - 1
    # constant per-hour growth factor; _run_lending compounds it cumulatively
    factor = pd.Series(1 + rate_h, index=df.index)
    return _run_lending('lending_constant_5pct_apy', df, factor)


def lending_aave_historical(df: pd.DataFrame) -> pd.DataFrame:
    """Historical Aave V3 Ethereum USDT supply APY (apyBase, DeFiLlama).

    Daily APY is converted to an hourly compounding factor:
    over a day with rate r the balance grows by (1 + r) ** (24 / 8760).
    """
    apy = pd.read_csv(DATA / 'aave_v3_usdt_apy_2025.csv')
    # match by date STRING to avoid tz-naive/tz-aware index mismatch
    rate_by_day = dict(zip(apy['date'].astype(str), apy['apyBase'] / 100.0))
    daily_rate = pd.Series([rate_by_day.get(ts.strftime('%Y-%m-%d')) for ts in df.index],
                           index=df.index, dtype=float)
    if daily_rate.isna().any():
        n_missing = int(daily_rate.isna().sum())
        print(f'warning: {n_missing} hours without Aave rate -> forward fill')
        daily_rate = daily_rate.ffill().bfill()
    # hourly factor: (1 + r) ** (1 / 8760); over 24 hours -> (1 + r) ** (1/365)
    factor = (1 + daily_rate) ** (1 / HOURS_PER_YEAR)
    return _run_lending('lending_aave_historical', df, factor)


# ---------------------------------------------------------------- main
def main():
    df = load_data()
    print(f'data: {len(df)} hourly bars, {df.index[0]} .. {df.index[-1]}')
    obs = build_observations(df)

    # Remove stale per-strategy outputs from previous runs so the combined
    # table never mixes old and new results (e.g. renamed lending baseline).
    canonical = ('lending_aave_historical', 'lending_constant_5pct_apy',
                 'static_basis', 'static_basis_2x', 'dynamic_basis', 'adaptive',
                 'gbm_fixed', 'gbm_adaptive', 'gbm_adaptive_w336',
                 'gbm_adaptive_w168_u3', 'gbm_adaptive_w168_u6',
                 'gbm_adaptive_w336_u6', 'gbm_adaptive_w336_u12')
    for name in canonical:
        (RESULTS / f'metrics_{name}.csv').unlink(missing_ok=True)
    (RESULTS / 'metrics_summary.csv').unlink(missing_ok=True)
    for legacy in ('lending.csv',):
        (RESULTS / legacy).unlink(missing_ok=True)

    # Baselines: lending (historical Aave V3 USDT + constant 5% reference)
    lending_aave_historical(df)
    lending_baseline(df)

    # Basis baselines from the registry (static 1x, static 2x, dynamic)
    for name, params in BASIS_STRATEGIES.items():
        run_basis(name, params, obs)

    # Proposed: adaptive EWMA-volatility collateral management (calibrated params)
    ad_params = AdaptiveBasisHyperparams(
        MIN_LEVERAGE=1.0, TARGET_LEVERAGE=2.0, MAX_LEVERAGE=3.0,
        INITIAL_BALANCE=INITIAL_BALANCE,
        WARMUP_HOURS=24 * 90, **BEST)

    class _RunnableAdaptive(AdaptiveBasisStrategy):
        def set_up(self):
            self.register_entity(NamedEntity('HEDGE', SimplePerpEntity(
                trading_fee=PERP_FEE, max_leverage=PERP_MAX_LEVERAGE)))
            self.register_entity(NamedEntity('SPOT', BinanceSpotEntity(trading_fee=SPOT_FEE)))
            super().set_up()

    strat = _RunnableAdaptive(debug=False, params=ad_params)
    result = strat.run(obs)
    adf = result.to_dataframe()
    adf.index = pd.to_datetime(adf['timestamp'], utc=True)  # time-indexed for IS/OOS split
    adf['total_balance'] = adf['SPOT_balance'] + adf['HEDGE_balance']
    finalize_result('adaptive', result, adf)
    # Volatility regime trace for diagnostics
    pd.DataFrame(strat._vol_trace, columns=['bar', 'ewma_vol', 'target_leverage']).to_csv(
        RESULTS / 'adaptive_vol_trace.csv', index=False)

    # GBM collateral controllers (teammate module). Deferred import: run_gbm
    # imports run_experiments, so the import must happen after this module is
    # fully loaded. Warmup = all IS bars -> mu/sigma/funding estimated on H1
    # only; rolling OOS volatility uses strictly past prices.
    import run_gbm
    import run_gbm_extended
    run_gbm.run_one('gbm_fixed', False, df)
    run_gbm.run_one('gbm_adaptive', True, df)
    run_gbm_extended.run_one('gbm_adaptive_w336', True, df)
    from run_gbm_sensitivity import run_sensitivity
    run_sensitivity(df)

    # Save combined metrics table (every metrics_<name>.csv, any strategy count)
    frames = [pd.read_csv(p) for p in sorted(RESULTS.glob('metrics_*.csv'))
              if p.name not in ('metrics_grid.csv', 'metrics_summary.csv')]
    all_m = pd.concat(frames, ignore_index=True)
    cols = ['strategy', 'accumulated_return', 'cagr', 'oos_return', 'sharpe',
            'sharpe_is', 'sharpe_oos', 'sharpe_full', 'max_drawdown',
            'fees_paid', 'turnover', 'rebalances', 'forced_deleveraging',
            'liquidations', 'mean_alpha_oos']
    for c in cols:
        if c not in all_m.columns:
            all_m[c] = float('nan')
    # lending baselines have no rebalancing/liquidations and no perp collateral;
    # GBM metrics files carry their own rebalance/liquidation counters but no
    # forced_deleveraging flag (their strategy logic never trades there)
    is_lending = all_m['strategy'].str.startswith('lending')
    for c in ('rebalances', 'liquidations'):
        all_m.loc[is_lending & all_m[c].isna(), c] = 0
    all_m['forced_deleveraging'] = all_m.get('forced_deleveraging', 0)
    all_m['forced_deleveraging'] = all_m['forced_deleveraging'].fillna(0)
    all_m[cols].to_csv(RESULTS / 'metrics.csv', index=False)
    print(all_m[cols].to_string(index=False))


if __name__ == '__main__':
    main()
