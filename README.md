# Qlib Alpha Research Pipeline

一个面向 A 股日频数据的端到端量化研究框架，覆盖数据对齐、特征工程、Alpha 因子挖掘、GRU/Fusion GRU 预测、组合构建、交易成本回测和策略诊断。

> 免责声明：仓库中的指标均为特定历史区间、股票池和成本假设下的回测结果，不构成投资建议，也不代表未来或实盘收益。

## Research Questions

本项目围绕三个问题展开：

1. 日频量价、基本面、资金流与挖掘因子能否形成稳定的横截面排序信号？
2. 预测分数经过不同组合构建方式后，收益、回撤、换手和交易成本如何变化？
3. 中性化、行业暴露、风险约束和低换手是否一定能改善组合？

项目并不只保留最优策略，而是通过消融实验分析 Alpha 在什么条件下被保留或被约束抹去。

## Pipeline

```text
Raw daily data
  -> as-of alignment and universe filtering
  -> feature engineering / factor mining
  -> time-ordered train / validation / test split
  -> GRU / Fusion GRU / baseline models
  -> cross-sectional scores
  -> TopK / score weighted / CVaR-WCVaR portfolio
  -> transaction-cost backtest
  -> attribution and diagnostic reports
```

## Main Components

### 1. Data and leakage control

- 按交易日期进行时间顺序切分，不随机打乱训练、验证和测试区间。
- 监督标签默认为下一交易日 close-to-close return。
- 使用 as-of guard 检查特征时间戳，降低未来信息泄漏风险。
- 支持 ST、北交所等股票过滤及动态股票池构造。

### 2. Feature engineering

- 收益、均线、波动率、成交量变化、RSI、MACD 等技术指标。
- 估值、规模、换手与资金流特征。
- 横截面标准化与时间窗口序列构造。
- 可选新闻 Alpha 与诊断模块。

### 3. Factor mining

`src/factor_mining/` 包含：

- AutoAlpha/遗传算法风格表达式搜索；
- 因子算子与公式 tokenizer；
- Rank IC、ICIR、coverage、相关性去冗余；
- SFT / preference dataset 构造；
- Hugging Face / LoRA 公式生成实验；
- 成熟因子库与多来源因子融合。

### 4. Prediction models

- MLP / LSTM / GRU baseline；
- Fusion GRU；
- Ridge 或轻量因子组合模型；
- Qlib workflow adapter。

### 5. Portfolio construction

- **TopK Dropout**：选取高分股票并控制每日替换数量。
- **Score Weighted**：按照预测分数分配权重。
- **CVaR/WCVaR**：综合历史尾部风险、换手和集中度。
- **Full Portfolio**：支持单股上限、行业暴露、中性化和风险目标。

组合目标可以概括为：

```text
maximize:
  weighted alpha score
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
│   ├── dataset.py / features.py / train.py
│   ├── factor_mining/
│   ├── models/
│   ├── qlib_adapter/
│   ├── qlib_models/
│   └── rl/
├── experiments/            # reproducible experiment scripts
└── scripts/                # plotting and report helpers
```

The following are intentionally excluded:

```text
data/ data_new/ outputs/ mlruns/ qlib_data/
model checkpoints, predictions, news corpora,
broker/mock-trading sessions and cookie files
```

## Environment

Recommended:

- Python 3.10 or 3.11
- Linux / WSL
- CUDA GPU for deep models; CPU is sufficient for small baselines

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Layout

The raw dataset is not redistributed. Prepare legally obtained data locally:

```text
data/
├── daily/       # OHLCV and amount
├── metric/      # valuation/fundamental fields
├── moneyflow/   # optional money-flow fields
├── news/        # optional news text
└── basic.csv    # stock metadata
```

Expected key columns include:

```text
trade_date, ts_code, open, high, low, close, vol, amount
```

Optional columns are configured in `config.yaml`.

## Quick Start

Set the source root:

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

`run_qlib.sh` expects either an installed Qlib command-line environment or a local Qlib checkout. Adjust the dump command to your Qlib installation.

## Experiment Scripts

The `experiments/` directory includes reproducible entry points for:

- GRU and mined-factor fusion;
- TopK dropout sweeps;
- strategy comparison;
- core ablation;
- mature-factor framework;
- model-generated factor experiments;
- SFT/DPO factor formula experiments;
- news Alpha;
- prediction ensemble and daily update.

Some scripts were originally written for a remote research environment. Review paths and resource parameters before running.

## Historical Results

Under the original experiment configuration:

| Model / strategy | With-cost annualized excess return | Information ratio | Max drawdown |
|---|---:|---:|---:|
| GRU baseline | 51.25% | 2.86 | -14.41% |
| Fusion GRU + TopK Dropout | 62.00% | 2.94 | -12.39% |
| Score Weighted | 61.71% | 2.66 | -16.77% |
| CVaR/WCVaR prototype | 55.27% | 2.49 | -21.02% |

The important experimental observations were:

- score weighting improved pre-cost return but suffered from high turnover;
- overly strong neutralization suppressed useful Alpha exposure;
- simply reducing turnover did not guarantee better net performance;
- transaction cost must be treated as part of the strategy rather than a final cosmetic adjustment.

These numbers should only be compared after fixing the dataset, date range, universe, benchmark and cost model.

## Reproducibility Checklist

- [ ] Fix train/validation/test dates.
- [ ] Record the exact stock universe.
- [ ] Record the Qlib and PyTorch versions.
- [ ] Save the full configuration with every run.
- [ ] Report both pre-cost and post-cost results.
- [ ] Audit feature timestamps and label horizon.
- [ ] Repeat stochastic experiments with multiple seeds.

## Known Limitations

- Public sample data is not included.
- The current repository does not provide a full CI test suite.
- Some advanced experiment scripts require significant compute.
- News and generated-factor modules depend on external datasets/models.
- Historical backtest results may be sensitive to market regime and data quality.

## License

Code in this cleaned repository is released under the MIT License. Third-party libraries and datasets remain subject to their own licenses.

