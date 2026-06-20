#!/usr/bin/env bash
set -euo pipefail

# Supplementary experiments for the final report:
# 1) rolling new-heavy daily update validation
# 2) generated-factor source ablation with the same Ridge combiner + TopK backtest
# 3) exploratory RL rebalance policy train/eval with formal local metrics

RUN_ROLLING_NEWHEAVY=${RUN_ROLLING_NEWHEAVY:-${RUN_ROLLING_NEWHAVY:-1}}
RUN_FACTOR_SOURCE_ABLATION=${RUN_FACTOR_SOURCE_ABLATION:-1}
RUN_RL_FORMAL_EVAL=${RUN_RL_FORMAL_EVAL:-1}
EXPERIMENT_SCALE=${EXPERIMENT_SCALE:-fast_90min}

case "$EXPERIMENT_SCALE" in
  fast_90min)
    DEFAULT_TOP_FACTOR_K=30
    DEFAULT_NEWHEAVY_BLEND_LAMBDAS="0.90,0.95"
    DEFAULT_ROLLING_MONTHS="2026-05-early:2026-05-06:2026-05-13 2026-05-late:2026-05-14:2026-05-21"
    DEFAULT_FACTOR_SOURCES="dpo_model_generator=outputs/factors/model_generator/postprocess/selected_expressions.json genetic_postprocess=outputs/factors/genetic_postprocess/selected_expressions.json"
    ;;
  full)
    DEFAULT_TOP_FACTOR_K=50
    DEFAULT_NEWHEAVY_BLEND_LAMBDAS="0.80,0.90,0.95"
    DEFAULT_ROLLING_MONTHS="2026-03:2026-03-02:2026-03-31 2026-04:2026-04-01:2026-04-30 2026-05:2026-05-01:2026-05-21"
    DEFAULT_FACTOR_SOURCES="dpo_model_generator=outputs/factors/model_generator/postprocess/selected_expressions.json sft_samples=outputs/from_scratch_formula_generator_20260530_130815/samples/generated_candidates.json from_scratch_mature=outputs/from_scratch_mature_framework_20260530_130815/library/selected_expressions.json genetic_postprocess=outputs/factors/genetic_postprocess/selected_expressions.json"
    ;;
  *)
    echo "Unknown EXPERIMENT_SCALE=$EXPERIMENT_SCALE. Use fast_90min or full." >&2
    exit 1
    ;;
esac

STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/report_supplement_experiments_$STAMP}

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
BENCHMARK=${BENCHMARK:-SH000300}
ACCOUNT=${ACCOUNT:-1000000}
N_JOBS=${N_JOBS:-18}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-8}

DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}

TOPK=${TOPK:-10}
N_DROP=${N_DROP:-1}

# Required for rolling new-heavy blend. This should be the stable pre-May old pred.
OLD_PRED=${OLD_PRED:-mlruns/385054946652796176/1476bdecb7c645b1bd7b10e69f623b7b/artifacts/pred.pkl}

MATURE_LIBRARY=${MATURE_LIBRARY:-outputs/from_scratch_mature_framework_20260530_130815/library/selected_expressions.json}
TOP_FACTOR_K=${TOP_FACTOR_K:-$DEFAULT_TOP_FACTOR_K}
RIDGE_ALPHA=${RIDGE_ALPHA:-100}
HALF_LIFE_DAYS=${HALF_LIFE_DAYS:-180}
TRAIN_WINDOW_DAYS=${TRAIN_WINDOW_DAYS:-0}

# Lambda is the weight of the new daily signal:
# score_blend = (1 - lambda) * old + lambda * new
NEWHEAVY_BLEND_LAMBDAS=${NEWHEAVY_BLEND_LAMBDAS:-${NEWHY_BLEND_LAMBDAS:-$DEFAULT_NEWHEAVY_BLEND_LAMBDAS}}

# Format: label:start:end, separated by spaces.
ROLLING_MONTHS=${ROLLING_MONTHS:-$DEFAULT_ROLLING_MONTHS}

# Format: name=path, separated by spaces. Missing paths are skipped unless REQUIRE_ALL_FACTOR_SOURCES=1.
FACTOR_SOURCES=${FACTOR_SOURCES:-$DEFAULT_FACTOR_SOURCES}
REQUIRE_ALL_FACTOR_SOURCES=${REQUIRE_ALL_FACTOR_SOURCES:-0}

FACTOR_TRAIN_END=${FACTOR_TRAIN_END:-2024-09-30}
FACTOR_VALID_START=${FACTOR_VALID_START:-2024-10-01}
FACTOR_VALID_END=${FACTOR_VALID_END:-2024-12-31}
FACTOR_PRED_START=${FACTOR_PRED_START:-2025-01-01}
FACTOR_PRED_END=${FACTOR_PRED_END:-2026-05-22}
FACTOR_BACKTEST_START=${FACTOR_BACKTEST_START:-2025-01-01}
FACTOR_BACKTEST_END=${FACTOR_BACKTEST_END:-2026-05-21}

RL_TRAIN_START=${RL_TRAIN_START:-2025-01-01}
RL_TRAIN_END=${RL_TRAIN_END:-2025-12-31}
RL_EVAL_START=${RL_EVAL_START:-2026-01-01}
RL_EVAL_END=${RL_EVAL_END:-2026-05-22}
RL_SCORES=${RL_SCORES:-}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

cat >"$OUTPUT_ROOT/run_manifest.txt" <<EOF
output_root=$OUTPUT_ROOT
experiment_scale=$EXPERIMENT_SCALE
run_rolling_newheavy=$RUN_ROLLING_NEWHEAVY
run_factor_source_ablation=$RUN_FACTOR_SOURCE_ABLATION
run_rl_formal_eval=$RUN_RL_FORMAL_EVAL
provider_uri=$PROVIDER_URI
old_pred=$OLD_PRED
mature_library=$MATURE_LIBRARY
top_factor_k=$TOP_FACTOR_K
ridge_alpha=$RIDGE_ALPHA
half_life_days=$HALF_LIFE_DAYS
train_window_days=$TRAIN_WINDOW_DAYS
newheavy_blend_lambdas=$NEWHEAVY_BLEND_LAMBDAS
rolling_months=$ROLLING_MONTHS
factor_sources=$FACTOR_SOURCES
n_jobs=$N_JOBS
diagnostics_n_jobs=$DIAGNOSTICS_N_JOBS
topk=$TOPK
n_drop=$N_DROP
rl_train=$RL_TRAIN_START,$RL_TRAIN_END
rl_eval=$RL_EVAL_START,$RL_EVAL_END
EOF

sanitize() {
  echo "$1" | tr '/:.' '___' | tr -cd 'A-Za-z0-9_-'
}

require_file_or_skip() {
  local path="$1"
  local label="$2"
  if [ -f "$path" ]; then
    return 0
  fi
  if [ "$REQUIRE_ALL_FACTOR_SOURCES" = "1" ]; then
    echo "Missing required file for $label: $path" >&2
    exit 1
  fi
  echo "==> Skip $label because file is missing: $path" >&2
  return 1
}

run_rolling_newheavy() {
  if [ ! -f "$OLD_PRED" ]; then
    echo "OLD_PRED does not exist: $OLD_PRED" >&2
    exit 1
  fi
  if [ ! -f "$MATURE_LIBRARY" ]; then
    echo "MATURE_LIBRARY does not exist: $MATURE_LIBRARY" >&2
    exit 1
  fi

  local root="$OUTPUT_ROOT/rolling_newheavy"
  mkdir -p "$root"

  for spec in $ROLLING_MONTHS; do
    IFS=: read -r label start end <<<"$spec"
    local out="$root/$label"
    echo "==> Rolling new-heavy month=$label start=$start end=$end"
    OUTPUT_ROOT="$out" \
    PROVIDER_URI="$PROVIDER_URI" \
    BENCHMARK="$BENCHMARK" \
    OLD_PRED="$OLD_PRED" \
    LIBRARY="$MATURE_LIBRARY" \
    DATA_START="$DATA_START" \
    DATA_END="$DATA_END" \
    TRAIN_START="$TRAIN_START" \
    UPDATE_START="$start" \
    UPDATE_END="$end" \
    BACKTEST_START="$start" \
    BACKTEST_END="$end" \
    TOP_FACTOR_K="$TOP_FACTOR_K" \
    TRAIN_WINDOW_DAYS="$TRAIN_WINDOW_DAYS" \
    HALF_LIFE_DAYS="$HALF_LIFE_DAYS" \
    RIDGE_ALPHA="$RIDGE_ALPHA" \
    BLEND_LAMBDAS="$NEWHEAVY_BLEND_LAMBDAS" \
    TOPK="$TOPK" \
    N_DROP="$N_DROP" \
    ACCOUNT="$ACCOUNT" \
    N_JOBS="$N_JOBS" \
    DIAGNOSTICS_N_JOBS="$DIAGNOSTICS_N_JOBS" \
    RUN_BACKTEST=1 \
    bash run_daily_update_new_pred_backtest.sh
  done

  python - <<'PY' "$root"
from pathlib import Path
import pandas as pd
import sys

root = Path(sys.argv[1])
rows = []
for summary in root.glob("*/backtests/summary.csv"):
    month = summary.parents[1].name
    df = pd.read_csv(summary)
    df.insert(0, "month", month)
    rows.append(df)
if rows:
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(root / "rolling_newheavy_summary.csv", index=False)
    print(out.sort_values(["month", "net_excess_ann"], ascending=[True, False]).to_string(index=False))
else:
    print("No rolling summary.csv files found.")
PY
}

run_factor_source_ablation() {
  local root="$OUTPUT_ROOT/factor_source_ablation"
  mkdir -p "$root"

  for spec in $FACTOR_SOURCES; do
    local name="${spec%%=*}"
    local path="${spec#*=}"
    require_file_or_skip "$path" "$name" || continue
    local safe_name
    safe_name=$(sanitize "$name")
    local out="$root/$safe_name"
    mkdir -p "$out"

    echo "==> Factor source ablation: $name library=$path"
    python -m src.factor_mining.factor_combiner \
      --config config.yaml \
      --library "$path" \
      --top-k "$TOP_FACTOR_K" \
      --data-start "$DATA_START" \
      --data-end "$DATA_END" \
      --train-start "$TRAIN_START" \
      --train-end "$FACTOR_TRAIN_END" \
      --valid-start "$FACTOR_VALID_START" \
      --valid-end "$FACTOR_VALID_END" \
      --pred-start "$FACTOR_PRED_START" \
      --pred-end "$FACTOR_PRED_END" \
      --ridge-alpha "$RIDGE_ALPHA" \
      --n-jobs "$N_JOBS" \
      --output-dir "$out/combiner"

    python -m src.qlib_adapter.backtest_from_pred \
      --provider-uri "$PROVIDER_URI" \
      --pred "$out/combiner/new_pred.pkl" \
      --output-dir "$out/backtest_topk${TOPK}_drop${N_DROP}" \
      --start "$FACTOR_BACKTEST_START" \
      --end "$FACTOR_BACKTEST_END" \
      --benchmark "$BENCHMARK" \
      --account "$ACCOUNT" \
      --strategy topk_dropout \
      --topk "$TOPK" \
      --n-drop "$N_DROP" \
      --neutralize none \
      --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
  done

  python - <<'PY' "$root" "$TOPK" "$N_DROP"
from pathlib import Path
import pandas as pd
import sys

root = Path(sys.argv[1])
topk, n_drop = sys.argv[2], sys.argv[3]
metric_rows = []
combiner_rows = []

from src.qlib_adapter.summarize_backtest_matrix import summarize_one

for source_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    metrics = source_dir / "combiner" / "combiner_metrics.csv"
    if metrics.exists():
        m = pd.read_csv(metrics)
        m.insert(0, "source", source_dir.name)
        m.to_csv(source_dir / "combiner_metrics_with_source.csv", index=False)
        combiner_rows.append(m)

    bt = source_dir / f"backtest_topk{topk}_drop{n_drop}"
    if (bt / "port_analysis_1day.pkl").exists():
        row = summarize_one(bt)
        row["source"] = source_dir.name
        row["experiment"] = source_dir.name
        metric_rows.append(row)

if metric_rows:
    summary = pd.DataFrame(metric_rows).sort_values(["net_excess_ann", "net_ir"], ascending=False)
    summary.to_csv(root / "summary.csv", index=False)
    print(summary.to_string(index=False))
else:
    print("No factor-source backtest metrics found under", root)

if combiner_rows:
    combiner = pd.concat(combiner_rows, ignore_index=True)
    combiner.to_csv(root / "combiner_metrics_summary.csv", index=False)
PY
}

run_rl_formal_eval() {
  local root="$OUTPUT_ROOT/rl_formal_eval"
  mkdir -p "$root"

  echo "==> Train RL policy train=$RL_TRAIN_START..$RL_TRAIN_END"
  python -m src.rl.train_rebalance_q \
    --start "$RL_TRAIN_START" \
    --end "$RL_TRAIN_END" \
    --scores "${RL_SCORES:-}" \
    --output-dir "$root/policy"

  echo "==> Evaluate greedy RL policy eval=$RL_EVAL_START..$RL_EVAL_END"
  python - <<'PY' "$root/policy/q_policy.json" "$root/eval" "$RL_EVAL_START" "$RL_EVAL_END" "${RL_SCORES:-}"
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.ops import add_forward_label
from src.rl.rebalance_env import RebalanceEnv
from src.simulate_history import factor_score
from src.utils import ensure_dir

policy_path = Path(sys.argv[1])
output_dir = ensure_dir(resolve_path(sys.argv[2]))
start, end = sys.argv[3], sys.argv[4]
scores_path = sys.argv[5] or ""

config = load_config("config.yaml")
panel = load_panel(config["data"].get("root", "data"), start=start, end=end)
panel = add_forward_label(panel, int(config["features"]["label_horizon"]))
panel["raw_close"] = panel["close"]

if scores_path:
    obj = pd.read_pickle(resolve_path(scores_path)) if scores_path.endswith(".pkl") else pd.read_csv(resolve_path(scores_path))
    if isinstance(obj, pd.Series):
        frame = obj.rename("score").reset_index()
        frame.columns = ["trade_date", "ts_code", "score"]
        scores = frame
    elif isinstance(obj, pd.DataFrame):
        if "score" not in obj.columns:
            obj = obj.reset_index()
            obj = obj.rename(columns={obj.columns[-1]: "score"})
        scores = obj
    else:
        raise TypeError(f"Unsupported score object: {type(obj)}")
    scores["trade_date"] = pd.to_datetime(scores["trade_date"])
    scores = scores.loc[(scores["trade_date"] >= pd.Timestamp(start)) & (scores["trade_date"] <= pd.Timestamp(end))]
else:
    scores = factor_score(panel, config["factor_mining"]["level2_output"])

policy = json.loads(policy_path.read_text(encoding="utf-8"))
actions = [int(x) for x in policy["actions"]]
q_table = {tuple(int(x) for x in key.split("|")): np.array(value, dtype=float) for key, value in policy["q_table"].items()}

env = RebalanceEnv(
    scores=scores,
    prices=panel,
    hold_count=int(config["backtest"]["hold_count"]),
    actions=actions,
    fee_rate=float(config["backtest"]["fee_rate"]),
    risk_penalty=float(config["rl"]["risk_penalty"]),
)

state = env.reset()
equity = float(config["backtest"]["initial_cash"])
rows = []
action_rows = []
while True:
    values = q_table.get(tuple(state))
    if values is None:
        action_index = 0
    else:
        action_index = int(np.argmax(values))
    next_state, reward, done, info = env.step(action_index)
    turnover = float(env.prev_turnover)
    gross_ret = float(info["return"])
    cost = float(config["backtest"]["fee_rate"]) * turnover
    net_ret = gross_ret - cost
    equity *= 1.0 + net_ret
    rows.append(
        {
            "trade_date": pd.Timestamp(info["date"]).date().isoformat(),
            "equity": equity,
            "gross_return": gross_ret,
            "cost": cost,
            "net_return": net_ret,
            "turnover": turnover,
            "reward": float(reward),
        }
    )
    action_rows.append(
        {
            "trade_date": pd.Timestamp(info["date"]).date().isoformat(),
            "state": "|".join(map(str, state)),
            "replace_count": int(info["replace_count"]),
            "known_state": tuple(state) in q_table,
        }
    )
    state = next_state
    if done:
        break

equity_frame = pd.DataFrame(rows)
actions_frame = pd.DataFrame(action_rows)
equity_frame.to_csv(output_dir / "rl_equity_curve.csv", index=False)
actions_frame.to_csv(output_dir / "rl_actions.csv", index=False)

rets = equity_frame["net_return"].astype(float)
curve = equity_frame["equity"].astype(float)
running_max = curve.cummax()
drawdown = curve / running_max - 1.0
n = len(rets)
total_return = float(curve.iloc[-1] / curve.iloc[0] - 1.0) if n else 0.0
ann_return = float((1.0 + total_return) ** (252.0 / max(n, 1)) - 1.0) if total_return > -1 else -1.0
ann_vol = float(rets.std(ddof=1) * math.sqrt(252.0)) if n > 1 else float("nan")
sharpe = float(rets.mean() / rets.std(ddof=1) * math.sqrt(252.0)) if n > 1 and rets.std(ddof=1) else float("nan")
summary = pd.DataFrame(
    [
        {
            "eval_start": start,
            "eval_end": end,
            "days": n,
            "total_return": total_return,
            "annual_return": ann_return,
            "annual_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": float(drawdown.min()) if n else float("nan"),
            "avg_daily_turnover": float(equity_frame["turnover"].mean()) if n else float("nan"),
            "avg_replace_count": float(actions_frame["replace_count"].mean()) if n else float("nan"),
            "unknown_state_ratio": float((~actions_frame["known_state"]).mean()) if n else float("nan"),
        }
    ]
)
summary.to_csv(output_dir / "rl_eval_summary.csv", index=False)
print(summary.to_string(index=False))
PY
}

if [ "$RUN_ROLLING_NEWHEAVY" = "1" ]; then
  run_rolling_newheavy
fi

if [ "$RUN_FACTOR_SOURCE_ABLATION" = "1" ]; then
  run_factor_source_ablation
fi

if [ "$RUN_RL_FORMAL_EVAL" = "1" ]; then
  run_rl_formal_eval
fi

echo "Done. Supplementary experiment outputs are under: $OUTPUT_ROOT"
