"""Reproduce exploratory configurations; historical runs used fixed fallback.
Use --hold for a separate, genuinely held adaptive band experiment.
"""
import argparse
from run_gbm import load_data, run_one

CONFIGS = ((168, 3), (168, 6), (336, 6), (336, 12))


def run_sensitivity(data, configs=CONFIGS, hold=False):
    for window, interval in configs:
        name = f'gbm_adaptive_w{window}_u{interval}' + ('_hold' if hold else '')
        run_one(name, True, data, window=window, update_interval=interval,
                between_updates='hold' if hold else 'fixed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs=2, type=int, metavar=('WINDOW', 'INTERVAL'))
    parser.add_argument('--hold', action='store_true')
    args = parser.parse_args()
    configs = (tuple(args.only),) if args.only else CONFIGS
    if any(w < 2 or u < 1 for w, u in configs):
        parser.error('WINDOW must be >= 2 and INTERVAL >= 1')
    run_sensitivity(load_data(), configs, args.hold)
