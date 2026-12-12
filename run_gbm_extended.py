"""Reproduce the original 336-hour GBM experiment."""
from run_gbm import load_data, run_one as _run_one


def run_one(name, adaptive, data):
    return _run_one(name, adaptive, data, window=336)


if __name__ == '__main__':
    run_one('gbm_adaptive_w336', True, load_data())
