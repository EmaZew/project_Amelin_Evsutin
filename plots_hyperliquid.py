"""Generate the three publication figures for the Hyperliquid experiments.

Run from any working directory with: python plots_hyperliquid.py
Inputs are the result CSVs already included in results_hyperliquid/ and
results_hyperliquid_fees/. Outputs are written to figures_hyperliquid/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_hyperliquid"
FEES = ROOT / "results_hyperliquid_fees"
FIGURES = ROOT / "figures_hyperliquid"
FIGURES.mkdir(parents=True, exist_ok=True)

INITIAL_CAPITAL = 10_000.0
OOS_START = pd.Timestamp("2026-01-01", tz="UTC")

STRATEGIES = [
    ("lending_aave_historical", "Aave V3 USDC"),
    ("lending_constant_5pct_apy", "Lending 5% APY"),
    ("static_basis", "Static 1×"),
    ("static_basis_2x", "Static 2×"),
    ("dynamic_basis", "Dynamic Basis"),
    ("adaptive_ewma", "Adaptive EWMA"),
    ("gbm_fixed", "Fixed GBM"),
    ("gbm_adaptive_w720_u3", "Adaptive GBM 720/3"),
]


def read_equity(name: str) -> pd.DataFrame:
    path = RESULTS / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required Hyperliquid result is missing: {path}")
    df = pd.read_csv(path)
    time_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    df["time"] = pd.to_datetime(df[time_col], utc=True)
    if "total_balance" not in df.columns:
        raise ValueError(f"{path} has no total_balance column")
    return df.sort_values("time").set_index("time")


def save_both(fig, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_oos_equity() -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    plotted = 0
    for filename, label in STRATEGIES:
        df = read_equity(filename)
        oos = df.loc[df.index >= OOS_START, "total_balance"].dropna()
        if oos.empty:
            continue
        # Rebase every strategy to its own first OOS observation.
        ax.plot(oos.index, oos / oos.iloc[0], label=label, linewidth=1.35)
        plotted += 1
    if not plotted:
        raise RuntimeError("No OOS observations found in Hyperliquid strategy files")
    ax.axhline(1.0, color="black", linewidth=0.8, alpha=0.55)
    ax.set_title("Hyperliquid: out-of-sample equity curves")
    ax.set_ylabel("Equity (rebased to 1.0 at OOS start)")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, ncols=2)
    fig.autofmt_xdate()
    save_both(fig, "equity_curves_oos")


def plot_adaptive_corridor() -> None:
    name = "gbm_adaptive_w720_u3"
    equity = read_equity(name)
    trace_path = RESULTS / f"{name}_band_trace.csv"
    if not trace_path.is_file():
        raise FileNotFoundError(f"Required collateral trace is missing: {trace_path}")
    trace = pd.read_csv(trace_path)
    if len(trace) != len(equity):
        raise ValueError(
            f"Trace/equity length mismatch: {len(trace)} vs {len(equity)} rows"
        )
    trace["time"] = equity.index.to_numpy()
    trace = trace.set_index("time")

    required = {"lower", "target", "upper", "alpha_before", "rebalance"}
    missing = required.difference(trace.columns)
    if missing:
        raise ValueError(f"Collateral trace is missing columns: {sorted(missing)}")

    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.fill_between(trace.index, trace["lower"], trace["upper"],
                    alpha=0.16, label="Adaptive GBM corridor")
    ax.plot(trace.index, trace["lower"], linewidth=0.9, label="Lower bound")
    ax.plot(trace.index, trace["target"], linewidth=1.0, linestyle="--", label="Target")
    ax.plot(trace.index, trace["upper"], linewidth=0.9, label="Upper bound")
    ax.plot(trace.index, trace["alpha_before"], linewidth=0.75,
            alpha=0.8, label="Collateral share before decision")

    rebalance = trace["rebalance"].fillna(0).astype(bool)
    if rebalance.any():
        ax.scatter(trace.index[rebalance], trace.loc[rebalance, "alpha_before"],
                   s=15, marker="o", zorder=4, label="Rebalance")
    ax.set_title("Adaptive GBM (720h window / 3h updates): collateral corridor")
    ax.set_ylabel("Collateral share, α")
    ax.set_xlabel("Date")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, ncols=2)
    fig.autofmt_xdate()
    save_both(fig, "adaptive_gbm_band_720_3")


def plot_fee_delta() -> None:
    path = FEES / "fee_comparison.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Required fee comparison is missing: {path}")
    df = pd.read_csv(path).sort_values("fee_multiplier")
    required = {"fee_multiplier", "delta_accumulated_return"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Fee comparison is missing columns: {sorted(missing)}")

    x = df["fee_multiplier"].astype(float)
    y = 100 * df["delta_accumulated_return"].astype(float)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(x, y, marker="o", linewidth=1.5,
            label="Adaptive GBM − Fixed GBM")
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.7)
    ax.set_title("Adaptive GBM advantage under transaction-fee stress")
    ax.set_xlabel("Fee multiplier (1.0 = baseline Hyperliquid fees)")
    ax.set_ylabel("Difference in cumulative return, percentage points")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    save_both(fig, "fee_delta")


def main() -> None:
    plot_oos_equity()
    plot_adaptive_corridor()
    plot_fee_delta()
    print(f"Saved six figure files (PNG + PDF) to {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
