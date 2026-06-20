#!/usr/bin/env bash
set -euo pipefail

# Daily update experiment for the final pre-contest setting.
# It keeps OLD_PRED fixed for compatibility, but only updates the mature-factor
# new_pred combiner day by day. For each as-of date T, labels are trained only
# through T-label_horizon, then the score for T is produced for next-day use.

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
BENCHMARK=${BENCHMARK:-SH000300}
OLD_PRED=${OLD_PRED:-}
LIBRARY=${LIBRARY:-outputs/from_scratch_mature_framework_20260530_130815/library/selected_expressions.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/daily_update_new_pred_may2026}

RUN_OLD_FINETUNE=${RUN_OLD_FINETUNE:-0}
OLD_INIT_CHECKPOINT=${OLD_INIT_CHECKPOINT:-}
OLD_FINETUNE_OUTPUT_ROOT=${OLD_FINETUNE_OUTPUT_ROOT:-$OUTPUT_ROOT/old_pred_finetune}
OLD_FINETUNE_WORKFLOW=${OLD_FINETUNE_WORKFLOW:-$OLD_FINETUNE_OUTPUT_ROOT/workflow_old_pred_finetune.yaml}
OLD_MINED_FACTORS=${OLD_MINED_FACTORS:-outputs/factors/genetic_postprocess/selected_expressions.json}
OLD_ALPHA158_FEATURES_FILE=${OLD_ALPHA158_FEATURES_FILE:-outputs/factors/alpha158_selection/selected_alpha158_features.json}
OLD_FINETUNE_MODE=${OLD_FINETUNE_MODE:-head_gate}
OLD_FINETUNE_LR=${OLD_FINETUNE_LR:-0.0001}
OLD_FINETUNE_EPOCHS=${OLD_FINETUNE_EPOCHS:-5}
OLD_FINETUNE_EARLY_STOP=${OLD_FINETUNE_EARLY_STOP:-2}
OLD_FINETUNE_MINED_TOP_K=${OLD_FINETUNE_MINED_TOP_K:-40}
OLD_FINETUNE_ALPHA158_TOP_K=${OLD_FINETUNE_ALPHA158_TOP_K:-60}

DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}
UPDATE_START=${UPDATE_START:-2026-05-01}
UPDATE_END=${UPDATE_END:-2026-05-21}
BACKTEST_START=${BACKTEST_START:-$UPDATE_START}
BACKTEST_END=${BACKTEST_END:-$UPDATE_END}
OLD_FINETUNE_TRAIN_START=${OLD_FINETUNE_TRAIN_START:-$TRAIN_START}
OLD_FINETUNE_TRAIN_END=${OLD_FINETUNE_TRAIN_END:-}
OLD_FINETUNE_VALID_START=${OLD_FINETUNE_VALID_START:-}
OLD_FINETUNE_VALID_END=${OLD_FINETUNE_VALID_END:-}
OLD_FINETUNE_TEST_START=${OLD_FINETUNE_TEST_START:-$UPDATE_START}
OLD_FINETUNE_BACKTEST_END=${OLD_FINETUNE_BACKTEST_END:-$UPDATE_END}

TOP_FACTOR_K=${TOP_FACTOR_K:-50}
TRAIN_WINDOW_DAYS=${TRAIN_WINDOW_DAYS:-0}
HALF_LIFE_DAYS=${HALF_LIFE_DAYS:-180}
RIDGE_ALPHA=${RIDGE_ALPHA:-100}
BLEND_LAMBDAS=${BLEND_LAMBDAS:-0.08,0.10,0.12,0.14,0.16}

TOPK=${TOPK:-10}
N_DROP=${N_DROP:-1}
ACCOUNT=${ACCOUNT:-1000000}
N_JOBS=${N_JOBS:-16}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-8}
RUN_BACKTEST=${RUN_BACKTEST:-1}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

if [ ! -f "$LIBRARY" ]; then
  echo "LIBRARY does not exist: $LIBRARY" >&2
  exit 1
fi

if [ -n "$OLD_PRED" ] && [ ! -f "$OLD_PRED" ]; then
  echo "OLD_PRED does not exist: $OLD_PRED" >&2
  exit 1
fi

latest_pred() {
  python - <<'PY'
from pathlib import Path
paths = list(Path("mlruns").glob("*/*/artifacts/pred.pkl"))
if not paths:
    raise SystemExit("No pred.pkl found under mlruns/*/*/artifacts")
print(max(paths, key=lambda p: p.stat().st_mtime))
PY
}

log_time() {
  local stage="$1"
  local start_ts="$2"
  local end_ts
  end_ts=$(date +%s)
  echo "$stage,$start_ts,$end_ts,$((end_ts - start_ts))" >> "$OUTPUT_ROOT/timings.csv"
}

echo "stage,start_ts,end_ts,seconds" > "$OUTPUT_ROOT/timings.csv"
TOTAL_START=$(date +%s)

if [ "$RUN_OLD_FINETUNE" = "1" ]; then
  echo "==> Optional OLD_PRED fine-tune is enabled"
  if [ -z "$OLD_INIT_CHECKPOINT" ]; then
    echo "RUN_OLD_FINETUNE=1 requires OLD_INIT_CHECKPOINT=/path/to/params.pkl or state_dict checkpoint." >&2
    exit 1
  fi
  if [ ! -f "$OLD_INIT_CHECKPOINT" ]; then
    echo "OLD_INIT_CHECKPOINT does not exist: $OLD_INIT_CHECKPOINT" >&2
    exit 1
  fi
  if [ ! -f "$OLD_MINED_FACTORS" ]; then
    echo "OLD_MINED_FACTORS does not exist: $OLD_MINED_FACTORS" >&2
    exit 1
  fi
  if [ ! -f "$OLD_ALPHA158_FEATURES_FILE" ]; then
    echo "OLD_ALPHA158_FEATURES_FILE does not exist: $OLD_ALPHA158_FEATURES_FILE" >&2
    exit 1
  fi
  if [ -z "$OLD_FINETUNE_TRAIN_END" ] || [ -z "$OLD_FINETUNE_VALID_START" ] || [ -z "$OLD_FINETUNE_VALID_END" ]; then
    echo "RUN_OLD_FINETUNE=1 requires OLD_FINETUNE_TRAIN_END, OLD_FINETUNE_VALID_START, OLD_FINETUNE_VALID_END." >&2
    echo "For unbiased May backtests keep RUN_OLD_FINETUNE=0. Use this switch mainly for the final contest model." >&2
    exit 1
  fi

  STAGE_START=$(date +%s)
  mkdir -p "$OLD_FINETUNE_OUTPUT_ROOT"
  RUN_MINING=0 \
  RUN_POSTPROCESS=0 \
  RUN_ALPHA158_SELECT=0 \
  RUN_QRUN=1 \
  PARALLEL_BACKTEST=0 \
  PROVIDER_URI="$PROVIDER_URI" \
  BENCHMARK="$BENCHMARK" \
  MINED_FACTORS="$OLD_MINED_FACTORS" \
  ALPHA158_FEATURES_FILE="$OLD_ALPHA158_FEATURES_FILE" \
  WORKFLOW="$OLD_FINETUNE_WORKFLOW" \
  OUTPUT_ROOT="$OLD_FINETUNE_OUTPUT_ROOT" \
  DATA_START="$DATA_START" \
  DATA_END="$DATA_END" \
  TRAIN_START="$OLD_FINETUNE_TRAIN_START" \
  TRAIN_END="$OLD_FINETUNE_TRAIN_END" \
  VALID_START="$OLD_FINETUNE_VALID_START" \
  VALID_END="$OLD_FINETUNE_VALID_END" \
  TEST_START="$OLD_FINETUNE_TEST_START" \
  BACKTEST_END="$OLD_FINETUNE_BACKTEST_END" \
  MINED_TOP_K="$OLD_FINETUNE_MINED_TOP_K" \
  ALPHA158_TOP_K="$OLD_FINETUNE_ALPHA158_TOP_K" \
  N_EPOCHS="$OLD_FINETUNE_EPOCHS" \
  EARLY_STOP="$OLD_FINETUNE_EARLY_STOP" \
  LR="$OLD_FINETUNE_LR" \
  INIT_CHECKPOINT="$OLD_INIT_CHECKPOINT" \
  FINETUNE_MODE="$OLD_FINETUNE_MODE" \
  TOPK="$TOPK" \
  N_DROP="$N_DROP" \
  N_JOBS="$N_JOBS" \
  DIAGNOSTICS_N_JOBS="$DIAGNOSTICS_N_JOBS" \
  bash run_alpha_first_mined_fusion.sh
  OLD_PRED=$(latest_pred)
  echo "==> Fine-tuned OLD_PRED=$OLD_PRED"
  log_time "old_pred_finetune" "$STAGE_START"
elif [ -z "$OLD_PRED" ]; then
  echo "==> OLD_PRED is empty and RUN_OLD_FINETUNE=0; daily blend will be skipped, daily_new_pred only."
fi

echo "==> Daily update mature-factor combiner"
STAGE_START=$(date +%s)
UPDATE_ARGS=(
  --config config.yaml
  --library "$LIBRARY"
  --top-k "$TOP_FACTOR_K"
  --data-start "$DATA_START"
  --data-end "$DATA_END"
  --train-start "$TRAIN_START"
  --update-start "$UPDATE_START"
  --update-end "$UPDATE_END"
  --train-window-days "$TRAIN_WINDOW_DAYS"
  --half-life-days "$HALF_LIFE_DAYS"
  --ridge-alpha "$RIDGE_ALPHA"
  --blend-lambdas "$BLEND_LAMBDAS"
  --n-jobs "$N_JOBS"
  --output-dir "$OUTPUT_ROOT/update"
)
if [ -n "$OLD_PRED" ]; then
  UPDATE_ARGS+=(--old-pred "$OLD_PRED")
fi
python -m src.factor_mining.daily_update_combiner "${UPDATE_ARGS[@]}"
log_time "daily_update_combiner" "$STAGE_START"

if [ "$RUN_BACKTEST" = "1" ]; then
  echo "==> Backtest daily_new_pred"
  STAGE_START=$(date +%s)
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$OUTPUT_ROOT/update/daily_new_pred.pkl" \
    --output-dir "$OUTPUT_ROOT/backtests/daily_new_pred_topk${TOPK}_drop${N_DROP}" \
    --start "$BACKTEST_START" \
    --end "$BACKTEST_END" \
    --benchmark "$BENCHMARK" \
    --account "$ACCOUNT" \
    --strategy topk_dropout \
    --topk "$TOPK" \
    --n-drop "$N_DROP" \
    --neutralize none \
    --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
  log_time "backtest_daily_new_pred" "$STAGE_START"

  if [ -f "$OUTPUT_ROOT/update/blends/daily_blend_summary.csv" ]; then
    echo "==> Backtest daily blends"
    STAGE_START=$(date +%s)
    tail -n +2 "$OUTPUT_ROOT/update/blends/daily_blend_summary.csv" | while IFS=, read -r lambda path corr rows; do
      name=$(printf "daily_blend_%s_topk%s_drop%s" "$lambda" "$TOPK" "$N_DROP" | tr '.' '_')
      python -m src.qlib_adapter.backtest_from_pred \
        --provider-uri "$PROVIDER_URI" \
        --pred "$path" \
        --output-dir "$OUTPUT_ROOT/backtests/$name" \
        --start "$BACKTEST_START" \
        --end "$BACKTEST_END" \
        --benchmark "$BENCHMARK" \
        --account "$ACCOUNT" \
        --strategy topk_dropout \
        --topk "$TOPK" \
        --n-drop "$N_DROP" \
        --neutralize none \
        --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
    done
    log_time "backtest_daily_blends" "$STAGE_START"
  fi

  python -m src.qlib_adapter.summarize_backtest_matrix \
    --root "$OUTPUT_ROOT/backtests" \
    --n-jobs "$DIAGNOSTICS_N_JOBS"
fi

log_time "total" "$TOTAL_START"
echo "Done. Outputs are under: $OUTPUT_ROOT"
