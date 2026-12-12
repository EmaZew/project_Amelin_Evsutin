"""Hyperliquid fee sensitivity: Fixed GBM vs Adaptive GBM 720/3.
Same data and GBM parameters as run_hyperliquid.py. No existing results overwritten.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'hyperliquid'
START = pd.Timestamp('2025-07-01', tz='UTC')
SPLIT = pd.Timestamp('2026-01-01', tz='UTC')
END = pd.Timestamp('2026-07-01', tz='UTC')
HOURS = 8760
SPOT_FEE = .0007
PERP_FEE = .00045
MAX_LEVERAGE = 25.0
# Same conservative SimplePerp proxy convention as the existing project.
# Venue's documented first-tier maintenance rate is 0.02, not 0.04.
THETA = 1 / MAX_LEVERAGE
WINDOWS = (72, 168, 336, 720)
INTERVALS = (1, 3, 6, 12)


def load_data():
    expected = pd.date_range(START, END, freq='h', inclusive='left')
    def read(name, time):
        d = pd.read_csv(DATA / name)
        d[time] = pd.to_datetime(d[time], utc=True, format='mixed')
        d = d.set_index(time).sort_index()
        if not d.index.equals(expected):
            raise ValueError(f'{name}: incorrect hourly coverage or duplicate rows')
        return d
    s = read('spot_1h.csv', 'openTime')
    p = read('perp_1h.csv', 'openTime')
    f = read('funding_1h.csv', 'fundingTime')
    for name, d in [('spot', s), ('perp', p)]:
        values = d[['open','high','low','close']].to_numpy()
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f'{name}: invalid OHLC')
        if ((d.high < d[['open','close','low']].max(axis=1)) |
            (d.low > d[['open','close','high']].min(axis=1))).any():
            raise ValueError(f'{name}: inconsistent OHLC')
    raw = pd.to_datetime(f.rawFundingTime, utc=True, format='mixed')
    delta = (raw - f.index).dt.total_seconds()
    if not np.isfinite(f.fundingRate).all() or (delta.abs() >= 3600).any():
        raise ValueError('invalid funding rate or timestamp offset')
    # Observation index is bar OPEN label. Execution/valuation is bar CLOSE.
    # Funding during that interval is applied at close to pre-existing position
    # by the simplified entity. Even the two delayed events lie within the bar.
    # No spreading over 8h and no data from the next candle.
    if (delta < 0).any():
        raise ValueError('funding before bar start: revise bucket convention')
    d = s.add_prefix('spot_').join(p.add_prefix('perp_'))
    d['funding_hourly'] = f.fundingRate
    a = pd.read_csv(DATA / 'aave_v3_usdc_apy.csv')
    a.index = pd.to_datetime(a.date, utc=True)
    days = pd.date_range(START, END, freq='D', inclusive='left')
    if not a.index.equals(days) or not np.isfinite(a.apyBase).all() or (a.apyBase <= -100).any():
        raise ValueError('invalid Aave coverage or APY')
    d['aave_apy'] = a.apyBase.reindex(d.index.normalize()).to_numpy() / 100
    return d


def sharpe(r):
    return float(np.sqrt(HOURS)*r.mean()/r.std()) if len(r)>1 and r.std()>1e-10 else np.nan


def metrics(bal, capital, lending=False):
    r = bal.pct_change().dropna()
    is_bal = bal.loc[bal.index < SPLIT]
    oos = bal.loc[bal.index >= SPLIT]
    # Include last IS equity as the OOS starting point for drawdown.
    oos_path = pd.concat([is_bal.iloc[-1:], oos]) if len(oos) else is_bal.iloc[-1:]
    return dict(accumulated_return=float(bal.iloc[-1]/capital-1),
                oos_return=float(oos.iloc[-1]/is_bal.iloc[-1]-1) if len(oos) else np.nan,
                sharpe_is=np.nan if lending else sharpe(r.loc[r.index<SPLIT]),
                sharpe_oos=np.nan if lending else sharpe(r.loc[r.index>=SPLIT]),
                sharpe_full=np.nan if lending else sharpe(r),
                max_drawdown=float((bal/bal.cummax()-1).min()),
                oos_max_drawdown=float((oos_path/oos_path.cummax()-1).min()))


def audit(d):
    report = dict(rows=len(d), is_rows=int((d.index<SPLIT).sum()),
                  oos_rows=int((d.index>=SPLIT).sum()),
                  funding_apr=float(d.funding_hourly.mean()*HOURS),
                  funding_apr_is=float(d.loc[d.index<SPLIT,'funding_hourly'].mean()*HOURS),
                  funding_apr_oos=float(d.loc[d.index>=SPLIT,'funding_hourly'].mean()*HOURS),
                  negative_funding_fraction=float((d.funding_hourly<0).mean()),
                  mean_aave_apy=float(d.aave_apy.mean()),
                  median_spot_hourly_notional_proxy=float((d.spot_volume*d.spot_close).median()))
    print(json.dumps(report,indent=2),flush=True)
    return report


def runner(d, capital, output, multiplier):
    spot_fee = SPOT_FEE * multiplier
    perp_fee = PERP_FEE * multiplier
    # Lazy import so --audit works without Fractal.
    from fractal.core.base import NamedEntity, Observation
    from fractal.core.entities import SimplePerpEntity
    from fractal.core.entities.simple.perp import SimplePerpGlobalState
    from strategies.binance_spot import BinanceSpotEntity, BinanceSpotGlobalState
    from strategies.gbm_basis import GBMParams, GBMBasisStrategy
    output.mkdir(parents=True,exist_ok=True)
    report = audit(d)
    (output/'protocol.json').write_text(json.dumps({**report, 'capital':capital,
        'spot_fee':spot_fee,'perp_fee':perp_fee,'fee_multiplier':multiplier,'max_leverage':MAX_LEVERAGE,
        'theta_proxy':THETA,'venue_documented_theta':.02,
        'price':'hourly closes, perp close proxy for mark',
        'timestamp':'bar open label; execution at close',
        'funding':'hourly event in bar, applied at close by SimplePerpEntity',
        'between_updates':'hold'},indent=2),encoding='utf-8')
    def observations(frame):
        # Fresh objects for each strategy (no shared mutable state).
        return [Observation(timestamp=ts, states={
            'SPOT': BinanceSpotGlobalState(open=row.spot_open,high=row.spot_high,
                low=row.spot_low,close=row.spot_close,volume=row.spot_volume,price=row.spot_close),
            'HEDGE': SimplePerpGlobalState(mark_price=row.perp_close,funding_rate=row.funding_hourly)})
            for ts,row in frame.iterrows()]
    def execute(cls, params, frame):
        class Runnable(cls):
            def set_up(self):
                self.register_entity(NamedEntity('HEDGE',SimplePerpEntity(trading_fee=perp_fee,max_leverage=MAX_LEVERAGE)))
                # Generic OHLCV spot adapter; historical class name only.
                self.register_entity(NamedEntity('SPOT',BinanceSpotEntity(trading_fee=spot_fee)))
                super().set_up()
        strat = Runnable(debug=False,params=params)
        result = strat.run(observations(frame))
        path = result.to_dataframe()
        path.index = pd.to_datetime(path.timestamp,utc=True)
        if not path.index.equals(frame.index):
            raise ValueError('Fractal output index differs from observations')
        path['total_balance'] = path.SPOT_balance + path.HEDGE_balance
        if not np.isfinite(path.total_balance).all():
            raise ValueError('nonfinite balance')
        m = result.get_default_metrics()
        return strat,path,m
    rows=[]
    def save(name, cls, params, extra=None):
        strat,path,m=execute(cls,params,d)
        bal=path.total_balance
        changed=path.HEDGE_size.diff().abs().gt(1e-9)
        changed.iloc[0]=False
        static=name.startswith('static')
        wiped=(path.HEDGE_balance==0)&(path.SPOT_balance>0)
        row=dict(strategy=name,**metrics(bal,capital),fees_paid=float(m.fees_paid),
                 turnover=float(m.turnover),
                 rebalances=int(getattr(strat,'rebalances',0 if static else changed.sum())),
                 rebalances_oos=np.nan,
                 forced_size_changes=int(changed.sum()) if static else np.nan,
                 zero_margin_bars=int(wiped.sum()),
                 mean_alpha_oos=float((path.HEDGE_balance/bal.replace(0,np.nan)).loc[bal.index>=SPLIT].mean()))
        if isinstance(strat, GBMBasisStrategy):
            trace=pd.DataFrame(strat.band_trace,columns=['bar','sigma','alpha_before','lower','target','upper','rebalance','liquidation'])
            trace.to_csv(output/f'{name}_band_trace.csv',index=False)
            row['rebalances_oos']=int(trace.loc[trace.bar>=report['is_rows'],'rebalance'].sum())
            row.update(mu=strat._mu,sigma_is=strat._sigma,funding_h=strat._funding,
                       alpha_lower=strat._fixed_band[0],alpha_target=strat._fixed_band[1],alpha_upper=strat._fixed_band[2])
        elif not static:
            row['rebalances_oos']=int(changed.loc[changed.index>=SPLIT].sum())
        if extra: row.update(extra)
        path.to_csv(output/f'{name}.csv')
        pd.DataFrame([row]).to_csv(output/f'metrics_{name}.csv',index=False)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output/'metrics_summary.csv',index=False)
        print(name, {k:round(row[k],6) for k in ['accumulated_return','sharpe_oos','fees_paid','rebalances']},flush=True)
    def base(minimum=1.,target=2.,maximum=3.):
        return dict(MIN_LEVERAGE=minimum,TARGET_LEVERAGE=target,MAX_LEVERAGE=maximum,INITIAL_BALANCE=capital)
    def gbm(adaptive,w=168,u=1):
        return GBMParams(**base(),THETA=THETA,VENUE_MAX_LEVERAGE=MAX_LEVERAGE,
            WARMUP_HOURS=report['is_rows'],ADAPTIVE=adaptive,WINDOW=w,UPDATE_INTERVAL=u,BETWEEN_UPDATES='hold')
    save('gbm_fixed',GBMBasisStrategy,gbm(False))
    save('gbm_adaptive_w720_u3',GBMBasisStrategy,gbm(True,720,3),dict(window=720,update_interval=3))
    result = pd.DataFrame(rows)
    result.insert(0,'fee_multiplier',multiplier)
    result.insert(1,'spot_fee',spot_fee)
    result.insert(2,'perp_fee',perp_fee)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capital',type=float,default=10_000.)
    p.add_argument('--multipliers',nargs='+',type=float,default=[0,.5,1,1.5,2,3])
    args=p.parse_args()
    if not np.isfinite(args.capital) or args.capital<=0: p.error('capital must be positive')
    if any(not np.isfinite(k) or k<0 for k in args.multipliers): p.error('fee multipliers must be finite and nonnegative')
    if len(set(args.multipliers))!=len(args.multipliers): p.error('duplicate multipliers')
    out=ROOT/'results_hyperliquid_fees'
    out.mkdir(exist_ok=True)
    d=load_data()
    results=[]; comparison=[]
    for k in args.multipliers:
        print(f'Fee multiplier {k:g}',flush=True)
        result=runner(d,args.capital,out/f'k_{k:g}',k)
        results.append(result)
        fixed,adaptive=result.iloc[0],result.iloc[1]
        row={'fee_multiplier':k,'spot_fee':SPOT_FEE*k,'perp_fee':PERP_FEE*k}
        for col in ['accumulated_return','oos_return','sharpe_oos','fees_paid','rebalances_oos','mean_alpha_oos','oos_max_drawdown']:
            row[f'fixed_{col}']=fixed[col]
            row[f'adaptive_{col}']=adaptive[col]
            row[f'delta_{col}']=adaptive[col]-fixed[col]
        comparison.append(row)
        pd.concat(results,ignore_index=True).to_csv(out/'fee_sensitivity_full.csv',index=False)
        pd.DataFrame(comparison).to_csv(out/'fee_comparison.csv',index=False)
    print(pd.DataFrame(comparison)[['fee_multiplier','delta_accumulated_return','delta_oos_return','delta_sharpe_oos','delta_fees_paid']].to_string(index=False),flush=True)
    print('Completed. Results:',out,flush=True)

if __name__=='__main__': main()
