"""Run the two GBM controllers using the existing project's data and Fractal."""
import numpy as np
import pandas as pd
from fractal.core.base import NamedEntity
from fractal.core.entities import SimplePerpEntity
from strategies.binance_spot import BinanceSpotEntity
from strategies.gbm_basis import GBMParams, GBMBasisStrategy
from run_experiments import (
    load_data, build_observations, is_oos_sharpe, IS_OOS_SPLIT,
    INITIAL_BALANCE, SPOT_FEE, PERP_FEE, PERP_MAX_LEVERAGE, RESULTS,
)


class RunnableGBM(GBMBasisStrategy):
    def set_up(self):
        self.register_entity(NamedEntity('HEDGE', SimplePerpEntity(
            trading_fee=PERP_FEE, max_leverage=PERP_MAX_LEVERAGE)))
        self.register_entity(NamedEntity('SPOT', BinanceSpotEntity(trading_fee=SPOT_FEE)))
        super().set_up()


def run_one(name, adaptive, data, window=168, update_interval=1, between_updates="hold"):
    warmup = int((data.index < IS_OOS_SPLIT).sum())
    params = GBMParams(
        MIN_LEVERAGE=1.0, TARGET_LEVERAGE=2.0, MAX_LEVERAGE=3.0,
        INITIAL_BALANCE=INITIAL_BALANCE,
        THETA=1/PERP_MAX_LEVERAGE, VENUE_MAX_LEVERAGE=PERP_MAX_LEVERAGE,
        WARMUP_HOURS=warmup, ADAPTIVE=adaptive, WINDOW=window,
        UPDATE_INTERVAL=update_interval, BETWEEN_UPDATES=between_updates,
    )
    strategy = RunnableGBM(debug=False, params=params)
    result = strategy.run(build_observations(data))
    df = result.to_dataframe()
    df.index = pd.to_datetime(df['timestamp'], utc=True)
    df['total_balance'] = df['SPOT_balance'] + df['HEDGE_balance']
    df.to_csv(RESULTS / f'{name}.csv')
    trace = pd.DataFrame(strategy.band_trace, columns=[
        'bar','sigma','alpha_before','lower','target','upper','rebalance','liquidation'])
    trace.to_csv(RESULTS / f'{name}_band_trace.csv', index=False)
    m = result.get_default_metrics()
    s_is, s_oos, s_full = is_oos_sharpe(df['total_balance'])
    bal = df['total_balance']
    acc = float(bal.iloc[-1]/INITIAL_BALANCE - 1)
    oos_return = float(bal.iloc[-1]/bal.loc[bal.index < IS_OOS_SPLIT].iloc[-1] - 1)
    years = len(df)/(365*24)
    risk = df['HEDGE_balance']/df['total_balance'].replace(0, np.nan)
    summary = {**vars(m), 'strategy': name, 'accumulated_return': acc,
               'cagr': (1+acc)**(1/years)-1, 'apy': (1+acc)**(1/years)-1,
               'sharpe_is': s_is, 'sharpe_oos': s_oos, 'sharpe_full': s_full,
               'oos_return': oos_return, 'liquidations': strategy.liquidations,
               'rebalances': strategy.rebalances,
               'mean_alpha_oos': float(risk.loc[risk.index >= IS_OOS_SPLIT].mean()),
               'window': window, 'update_interval': update_interval,
               'between_updates': between_updates}
    pd.DataFrame([summary]).to_csv(RESULTS / f'metrics_{name}.csv', index=False)
    print(name, 'window=', window, 'update_interval=', update_interval,
          'between_updates=', between_updates, 'mu=', strategy._mu, 'sigma_IS=', strategy._sigma,
          'funding_h=', strategy._funding, 'fixed_band=', strategy._fixed_band)
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == '__main__':
    data = load_data()
    run_one('gbm_fixed', False, data)
    run_one('gbm_adaptive', True, data)
