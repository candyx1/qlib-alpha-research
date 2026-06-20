# Qlib Alpha Research Pipeline

An end-to-end quantitative research framework for daily-frequency Chinese equity data. The project covers time-aware data alignment, feature engineering, Alpha factor mining, GRU and Fusion GRU prediction, portfolio construction, transaction-cost backtesting, and strategy diagnostics.

> **Disclaimer:** All reported metrics are historical backtest results under specific date ranges, stock universes, benchmarks, and transaction-cost assumptions. They are not investment advice and do not represent future or live-trading performance.

## Research Questions

The project investigates three main questions:

1. Can daily price-volume, fundamental, money-flow, and mined factors provide stable cross-sectional ranking signals?
2. How do return, drawdown, turnover, and transaction cost change under different portfolio construction methods?
3. Do neutralization, sector constraints, risk control, and lower turnover always improve net performance?

The project retains negative and ablation results instead of reporting only the best-performing configuration.

## Pipeline

```text
Raw daily data
  -> as-of alignment and universe filtering
  -> feature engineering and factor mining
  -> time-ordered train / validation / test split
  -> GRU / Fusion GRU / baseline models
  -> cross-sectional prediction scores
  -> TopK / score-weighted / CVaR-WCVaR portfolios
  -> transaction-cost backtest
  -> attribution and diagnostic reports
```

## Main Components

### 1. Data Processing and Leakage Control

- Uses time-ordered training, validation, and test periods instead of random splitting.
- Uses next-trading-day close-to-close return as the default supervised label.
- Includes as-of checks for feature timestamps to reduce future-information leakage.
- Supports dynamic stock-universe construction and optional exclusion of ST and Beijing Stock Exchange securities.

### 2. Feature Engineering

- Returns, moving-average ratios, volatility, volume changes, RSI, and MACD.
- Valuation, market-capitalization, turnover, and money-flow features.
- Rolling-window sequence construction.
- Cross-sectional normalization.
- Optional news Alpha and diagnostic modules.

### 3. Factor Mining

`src/factor_mining/` includes:

- AutoAlpha-inspired and genetic-programming-style expression search;
- factor operators and a formula tokenizer;
- Rank IC, ICIR, coverage, and correlation-based redundancy filtering;
- SFT and preference-dataset construction;
- Hugging Face and LoRA-based formula generation experiments;
- mature factor libraries and multi-source factor blending.

### 4. Prediction Models

- MLP, LSTM, and GRU baselines;
- Fusion GRU models;
- Ridge and lightweight factor-combination models;
- Qlib workflow adapters.

### 5. Portfolio Construction

- **TopK Dropout:** selects high-score stocks while limiting daily replacements.
- **Score Weighted:** assigns weights according to model scores.
- **CVaR/WCVaR:** incorporates historical tail risk, turnover, and concentration.
- **Full Portfolio:** supports single-stock limits, sector exposure, neutralization, and configurable risk objectives.

The general portfolio objective is:

```text
maximize:
    weighted Alpha score
  - tail-risk penalty
  - turnover penalty
  - concentration penalty
```

## Repository Layout

```text
.
├── config.yaml
├── requirements.txt
├── src/
│   ├── dataset.py
│   ├── features.py
│   ├── train.py
│   ├── factor_mining/
│   ├── models/
│   ├── qlib_adapter/
│   ├── qlib_models/
│   └── rl/
├── experiments/
└── scripts/
```

The following are intentionally excluded:

```text
raw market data
news corpora
model checkpoints
prediction files
backtest artifacts
MLflow records
Qlib binary databases
broker or mock-trading credentials
```

## Environment

Recommended environment:

- Python 3.10 or 3.11
- Linux or WSL
- CUDA GPU for deep models
- CPU for small baselines and lightweight backtests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Layout

The original dataset is not redistributed. Prepare legally obtained data locally:

```text
data/
├── daily/
├── metric/
├── moneyflow/
├── news/
└── basic.csv
```

Expected core columns include:

```text
trade_date, ts_code, open, high, low, close, vol, amount
```

Optional feature columns are configured in `config.yaml`.

## Quick Start

Set the project root on `PYTHONPATH`:

```bash
export PYTHONPATH=.
```

Train a local baseline:

```bash
python -m src.train --config config.yaml
```

Generate predictions:

```bash
python -m src.predict --config config.yaml
```

Run the local backtest:

```bash
python -m src.backtest --config config.yaml
```

Export data to Qlib and run a workflow:

```bash
bash experiments/run_qlib.sh
```

`run_qlib.sh` expects either an installed Qlib command-line environment or a local Qlib checkout. Adjust the binary-dump command for your installation.

## Experiment Scripts

The `experiments/` directory contains entry points for:

- GRU and mined-factor fusion;
- TopK dropout sweeps;
- strategy comparison;
- core ablation;
- mature-factor frameworks;
- model-generated factors;
- SFT and DPO formula-generation experiments;
- news Alpha;
- prediction ensembles;
- daily model updates.

Some scripts were originally written for a remote research environment. Review data paths, model paths, and compute settings before use.

## Historical Results

Under the original experimental configuration:

| Model / Strategy | With-cost Annualized Excess Return | Information Ratio | Maximum Drawdown |
|---|---:|---:|---:|
| GRU baseline | 51.25% | 2.86 | -14.41% |
| Fusion GRU + TopK Dropout | 62.00% | 2.94 | -12.39% |
| Score Weighted | 61.71% | 2.66 | -16.77% |
| CVaR/WCVaR prototype | 55.27% | 2.49 | -21.02% |

Important observations:

- Score weighting improved pre-cost return but suffered from high turnover.
- Excessively strong neutralization removed useful Alpha exposure.
- Lower turnover did not automatically produce better net performance.
- Transaction cost must be treated as part of strategy design rather than as a final reporting adjustment.

These values are comparable only when the dataset, date range, stock universe, benchmark, and cost model are fixed.

## Reproducibility Checklist

- [ ] Fix the training, validation, and test dates.
- [ ] Record the exact stock universe.
- [ ] Record Qlib, PyTorch, and dependency versions.
- [ ] Save the complete configuration for every run.
- [ ] Report both pre-cost and post-cost results.
- [ ] Audit feature timestamps and label horizons.
- [ ] Repeat stochastic experiments with multiple seeds.

## Known Limitations

- Public sample data is not included.
- The repository does not yet provide a complete CI test suite.
- Advanced experiments can require significant compute.
- News and generated-factor modules depend on external datasets or models.
- Historical results may be sensitive to market regime, survivorship rules, and data quality.

## License

Code in this cleaned repository is released under the MIT License. Third-party libraries and datasets remain subject to their own licenses.

