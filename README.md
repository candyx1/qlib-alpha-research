# Qlib Alpha Research

**Qlib Alpha Research ranks Chinese A-shares from daily market data and tests how portfolio decisions affect returns after trading costs.** It uses a language model to propose factors, a multi-source GRU in PyTorch to rank stocks, and Qlib to simulate trades.

A stock can slip from 20th to 21st in a model’s ranking by a fraction of a point. Is that enough reason to sell it? Using the same Fusion GRU predictions, a limit on daily replacements brought average turnover down from **108.67% to 29.74%** and raised the information ratio from **2.66 to 2.94**.

[Core implementation](src/qlib_models/) · [Results](#results) · [Quick start](#quick-start) · [Compare portfolios](#compare-portfolios)

## One forecast, two portfolios

Imagine a portfolio of 20 stocks. Six new names enter the top 20 overnight. The model gives both strategies the same scores, but each translates those scores into a different set of trades.

| Strategy | How it uses the scores | What happens today |
| --- | --- | --- |
| Score weighting | Recompute target weights for the highest-scoring stocks, subject to position limits. | All six newcomers can enter, and existing positions can change size. |
| TopK Dropout | Rank the candidates and replace up to three holdings per day. | At least 17 current holdings stay in the portfolio. |

The difference matters when rankings change again the next day. A stock that briefly leaves the top 20 can return before the portfolio ever needs to sell it. Saving one set of predictions makes it possible to measure the cost of those round trips without retraining the model.

## How the research pipeline works

1. **Align the data.** Join prices, volume, valuation, and money flow by stock and trading date. The Fusion GRU workflow trains on **2019–2023**, validates on **2024**, and starts its out-of-sample backtest in **January 2025**.
2. **Generate and screen factors.** A formula such as `rank((vol div mean(vol, 20)))` ranks stocks by volume relative to their own 20-day average. The pipeline parses each candidate, checks how often the data is available, and measures how well the factor ranks subsequent returns on the validation set. A correlation filter removes redundant signals.
3. **Combine two views of each stock.** A GRU reads 20 days of 20 selected Alpha158 features. A second network encodes eight current measures of valuation, size, turnover, and money flow. The [mined-factor workflow](src/qlib_adapter/generate_mined_fusion_workflow.py) adds selected formulas to this second branch. A learned gate blends the two representations into a single score per stock.
4. **Replay the rankings.** Qlib saves daily scores in `pred.pkl`. Each strategy trades from the prior session’s scores, applies transaction costs, and records positions, turnover, and performance against the CSI 300.

## Results

The out-of-sample backtest ran from **January 2025 through May 2026**. The [Fusion GRU configuration](src/qlib_adapter/workflow_config_fusion_gru.yaml) uses a CNY 1 million account, closing prices, and trading costs of 0.03% on purchases and 0.13% on sales, with a CNY 5 minimum per order.

| Fusion GRU portfolio | Average daily turnover | Annualized excess return after costs | Information ratio | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Score weighting | 108.67% | 61.71% | 2.66 | −16.77% |
| **TopK Dropout** | **29.74%** | **62.00%** | **2.94** | **−12.39%** |

### What changed with the same predictions?

- **Less trading.** Limiting replacements cut average daily turnover by **72.6%** relative to score weighting.
- **More consistent excess returns.** The two strategies finished within **0.29 percentage points** of each other in annualized excess return after costs. TopK Dropout earned a higher information ratio and reduced the depth of the maximum drawdown by **4.38 percentage points**.

The broader backtest also included a standalone GRU baseline and a portfolio optimizer that penalizes large losses in adverse scenarios.

| Additional experiment | Annualized excess return after costs | Information ratio | Max drawdown |
| --- | ---: | ---: | ---: |
| GRU baseline | 51.25% | 2.86 | −14.41% |
| CVaR / WCVaR portfolio | 55.27% | 2.49 | −21.02% |

## Quick start

From the repository root, use Python 3.11 to check the training and evaluation dates. This step runs on CPU with the included workflow file and requires no market data.

```bash
python -m pip install pandas pyyaml
python -m src.qlib_adapter.asof_guard \
  --workflow-path src/qlib_adapter/workflow_config_fusion_gru.yaml \
  --train-end 2023-12-31 --valid-end 2024-12-31 --test-start 2025-01-01
```

To train Fusion GRU, install the project dependencies and use a Qlib data directory at `qlib_data/aifinal_cn` with the `a_stock` universe and `SH000300` benchmark.

```bash
python -m pip install -r requirements.txt "pyqlib==0.9.7" "pandas<3" "numpy<2"
export PYTHONPATH="$PWD"
export MLFLOW_ALLOW_FILE_STORE=true
qrun src/qlib_adapter/workflow_config_fusion_gru.yaml
```

<details>
<summary>Start from daily CSV files</summary>

Place the stock list in `data/basic.csv`. Use matching `YYYYMMDD.csv` files under `data/daily/`, `data/metric/`, and `data/moneyflow/`. The [data loader](src/data_panel.py) joins them on `ts_code` and `trade_date`. Daily bars use `open`, `high`, `low`, `close`, `vol`, `amount`, and `vwap`. Supply the CSI 300 history in `data/market/000300.SH.csv`.

With Qlib’s `scripts/dump_bin.py` available at `qlib/scripts/dump_bin.py`, the following command exports the data, builds the stock universe, and runs the Fusion GRU workflow.

```bash
WORKFLOW=src/qlib_adapter/workflow_config_fusion_gru.yaml bash experiments/run_qlib.sh
```

</details>

## Compare portfolios

Set `PRED` to the `pred.pkl` artifact from the Fusion GRU run. Both backtests read that same file. The final command writes a CSV and a Markdown report to `outputs/compare/_compare/`.

```bash
PRED=/path/to/artifacts/pred.pkl
for strategy in score_weighted topk_dropout; do
  python -m src.qlib_adapter.backtest_from_pred \
    --pred "$PRED" --strategy "$strategy" --topk 20 --n-drop 3 \
    --output-dir "outputs/compare/$strategy"
done
python -m src.qlib_adapter.compare_strategy_results \
  --root outputs/compare --strategies score_weighted topk_dropout
```

## Core modules

| Module | Role |
| --- | --- |
| [Data preparation](src/data_panel.py) and [date checks](src/qlib_adapter/asof_guard.py) | Align daily observations and check fitting, factor selection, and backtest windows |
| [Formula generation](src/factor_mining/sample_hf_formula_generator.py) and [screening](src/factor_mining/postprocess_genetic.py) | Generate candidate expressions and select complementary signals |
| [Feature handler](src/qlib_models/fusion_handler.py) and [Fusion GRU](src/qlib_models/fusion_model.py) | Build model inputs and learn cross-sectional return rankings |
| [Portfolio strategies](src/qlib_models/strategy.py) and [backtests](src/qlib_adapter/backtest_from_pred.py) | Turn saved scores into trades and measure performance after costs |
| [Attribution](src/qlib_adapter/attribution_diagnostics.py) and [trade plans](src/qlib_adapter/export_trade_plan.py) | Inspect holdings and sector exposures, then export orders for paper trading |

Released under the [MIT License](LICENSE).
