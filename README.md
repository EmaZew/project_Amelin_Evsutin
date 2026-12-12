# Adaptive Collateral Management for Spot–Perpetual Basis Trading on Hyperliquid

**DeFi Strategy Research Project**  
**Authors:** Konstantin Amelin and Daniil Evsyutin  
**Repository:** <https://github.com/EmaZew/project_Amelin_Evsutin>

## Project overview

This project studies collateral allocation for a spot–perpetual basis portfolio on Hyperliquid. It compares static and dynamic collateral rules with volatility-adaptive and probabilistic GBM-based collateral corridors. The primary research contribution is the comparison of Fixed GBM and Adaptive GBM, including rolling-window / update-interval sensitivity and transaction-fee stress tests.

The spot leg uses UETH/USDC hourly candles and the hedge leg uses ETH perpetual data. The backtest is implemented with `fractal-defi` 1.4.0. The historical class name `BinanceSpotEntity` is retained in the code as a generic OHLCV adapter; the main Hyperliquid experiments use Hyperliquid data, not Binance market data.

## Strategies and benchmarks

The main Hyperliquid experiment compares:

- **Static Basis 1× and 2×:** fixed initial hedge leverage without voluntary rebalancing.
- **Dynamic Basis:** fixed leverage corridor with minimum / target / maximum leverage of 1× / 2× / 3×.
- **Adaptive EWMA:** collateral management using exponentially weighted volatility estimates.
- **Fixed GBM:** a probabilistic collateral corridor calibrated on the in-sample period and held fixed.
- **Adaptive GBM:** the GBM corridor is recalculated from rolling volatility estimates. The tested grid is `W ∈ {72, 168, 336, 720}` hours and `U ∈ {1, 3, 6, 12}` hours; the latest corridor is held between updates.
- **Lending references:** historical Aave V3 Ethereum USDC supply APY and a constant 5% APY reference. These are benchmarks, not spot–perpetual strategies.

The separate legacy Binance/CEX experiments are retained in their own scripts and folders. They are not the primary dataset or results discussed in the Hyperliquid whitepaper.

## Data sources and sample

The primary sample covers **2025-07-01 00:00 UTC through 2026-06-30 23:00 UTC** (the exclusive end timestamp is 2026-07-01 00:00 UTC).

| Series | Source | Frequency | Observations |
|---|---|---:|---:|
| UETH/USDC spot candles | Ironflow `hyperliquid-candles-1h` | Hourly | 8,760 |
| ETH perpetual candles | Ironflow `hyperliquid-candles-1h` | Hourly | 8,760 |
| ETH perpetual funding | Ironflow `hyperliquid-funding` | Hourly buckets | 8,760 |
| Aave V3 Ethereum USDC `apyBase` | DeFiLlama Yields API | Daily | 365 |
| Mark / oracle diagnostic series | Ironflow `hyperliquid-open-interest` | Hourly | 8,760 |

Dataset repositories: [Ironflow Hyperliquid candles](https://huggingface.co/datasets/ironflow/hyperliquid-candles-1h), [Ironflow funding](https://huggingface.co/datasets/ironflow/hyperliquid-funding), and [Ironflow open-interest / mark data](https://huggingface.co/datasets/ironflow/hyperliquid-open-interest). Aave lending rates are retrieved from the [DeFiLlama Yields API](https://yields.llama.fi/), pool ID `aa70268e-4b52-42bf-a116-608b370f9501`.

The supplied data audit reports 8,760 rows for each hourly primary series with no missing, duplicate, or off-grid observations. Two funding timestamps differ from the hourly bucket by more than 60 seconds but remain within their assigned hour. The auxiliary mark/oracle series contains 41 invalid price records; the simulation consistently uses the perpetual close as a mark-price proxy instead.

**Ironflow dataset licence:** the downloader identifies the Ironflow data as **CC BY-NC 4.0**. Retain dataset attribution and review the non-commercial terms before redistributing the raw data.

### In-sample / out-of-sample split

| Partition | Dates (UTC) | Hours |
|---|---|---:|
| IS | 2025-07-01 through 2025-12-31 | 4,416 |
| OOS | 2026-01-01 through 2026-06-30 | 4,344 |

The IS period is used to estimate fixed GBM parameters and calibrate the EWMA configuration. OOS is used for subsequent evaluation. Adaptive GBM rolling volatility uses only already observed returns, with the current bar incorporated after the decision (one-bar lag).

## Backtest conventions and limitations

- Initial capital: **10,000 USDC**.
- Execution and valuation: hourly candle closes; the perpetual close is used as the mark-price proxy.
- Trading fees in the base Hyperliquid simulation: **0.07% spot** and **0.045% perpetual**.
- Maximum simulated leverage: **25×**. The analytical model uses `theta = 1/25 = 0.04` as a conservative proxy; this is not an exact reproduction of the venue's 2% maintenance-margin rate cited for the studied ETH tier.
- Funding is applied by the simplified entity on the corresponding hourly bar. Aave daily `apyBase` is compounded hourly in the benchmark path.
- Additional slippage, gas costs, execution delays, and intra-hour price paths are not modelled.
- The GBM model is a simplified first-passage approximation. The one-year, one-asset backtest does not establish statistical significance or guarantee future performance. Lending-specific protocol, stablecoin, and liquidity risks are outside the simulated accrual benchmark.

See the whitepaper for the full model, equations, reported results, fee sensitivity, and further limitations.

## Installation

The tested environment is **Python 3.12** with `fractal-defi` **1.4.0**, pinned to commit `5a2812054f9fba669c6c829f9d8b4b9ed7cc0586`.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The historical CSV files used by the paper are included under `data/hyperliquid/` and do not need to be downloaded again to reproduce the saved sample. The downloader additionally requires `huggingface_hub` and `pyarrow`; these are included in `requirements.txt`.

## Reproducing the Hyperliquid experiments

Run commands from the repository root.

### 1. Audit the included dataset

```bash
python run_hyperliquid.py --audit
```

### 2. Run the full strategy comparison and 16 Adaptive GBM configurations

```bash
python run_hyperliquid.py
```

This writes the main results to `results_hyperliquid/`. A quicker integration check is available with:

```bash
python run_hyperliquid.py --smoke
```

The smoke run writes to `results_hyperliquid_smoke/` and is not a replacement for the full experiment.

### 3. Run transaction-fee sensitivity

The paper's fee table includes multipliers from 0 through 15. Reproduce the full grid with:

```bash
python run_hyperliquid_fee_sensitivity.py --multipliers 0 0.5 1 1.5 2 3 5 10 15
```

Results are written to `results_hyperliquid_fees/`.

### 4. Re-download the source data (optional)

The default dates match the paper; the end date is exclusive:

```bash
python download_hyperliquid.py
```

To also download the auxiliary mark/oracle series:

```bash
python download_hyperliquid.py --mark
```

The downloader writes to `data/hyperliquid/`. Do not overwrite or mix these files with the legacy Binance data under `data/`.

### 5. Legacy CEX experiments (supplementary)

The earlier Binance experiments are separate from the primary DEX research. Their scripts and outputs are retained for reference. For example:

```bash
python run_experiments.py
python build_metrics.py
python plots.py
```

These commands operate on the legacy Binance project paths and should not be confused with `run_hyperliquid.py`.

## Results and figures

- `results_hyperliquid/metrics_summary.csv` — main strategy comparison.
- `results_hyperliquid/sensitivity_table.csv` and `sensitivity_full.csv` — Adaptive GBM window / update-interval sensitivity.
- `results_hyperliquid_fees/fee_comparison.csv` and `fee_sensitivity_full.csv` — fee stress tests.
- `figures/` — supplementary figures from the legacy Binance experiments.
- `figures_hyperliquid/` — figures for the main Hyperliquid research: OOS equity curves, the Adaptive GBM 720h/3h collateral corridor, and fee-sensitivity advantage. Each figure is saved as both PNG and PDF.
- `data/hyperliquid/coverage.json` — source-data coverage and quality audit.
- `results_hyperliquid/protocol.json` — run conventions and data summary.

To regenerate the Hyperliquid figures from the included result CSVs (no backtest rerun or data download required), run from the repository root:

```bash
python plots_hyperliquid.py
```

This writes the six files in `figures_hyperliquid/`. The legacy `plots.py` command continues to generate supplementary Binance figures in `figures/`.

## Whitepaper

The accompanying research paper is included at [`docs/whitepaper.pdf`](docs/whitepaper.pdf).

## LLM-assisted development and transcript

LLMs were used as development and research assistants. The shared conversation records project planning, implementation and debugging discussions, experiment interpretation, and preparation of the research report:

[Open the ChatGPT conversation transcript](https://chatgpt.com/share/6b1d7132-2bb4-83eb-ab16-2c9e40fdbf03).

The transcript is linked externally; it is not embedded as a local export in this repository. `docs/llm_transcripts/README.md` records this location and can be extended with additional exported dialogues if required by the course.

## Repository

[GitHub — project_Amelin_Evsutin](https://github.com/EmaZew/project_Amelin_Evsutin)
