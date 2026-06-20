#!/usr/bin/env bash
set -euo pipefail

# Mature factor generation MVP:
#   candidates -> mature evaluator/reward -> factor library -> Ridge combiner
#   -> new_pred.pkl -> optional old/new blend -> TopkDropout backtest.

CONFIG=${CONFIG:-config.yaml}
PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
BENCHMARK=${BENCHMARK:-SH000300}

CANDIDATES=${CANDIDATES:-outputs/factors/model_generator/model_generated_expressions.json}
OLD_PRED=${OLD_PRED:-}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/mature_factor_framework}
RUN_INITIAL_POOL=${RUN_INITIAL_POOL:-0}
INITIAL_INCLUDE=${INITIAL_INCLUDE:-}
INITIAL_RANDOM_COUNT=${INITIAL_RANDOM_COUNT:-2000}
START_STAGE=${START_STAGE:-initial}
STOP_STAGE=${STOP_STAGE:-backtest}

DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}
TRAIN_END=${TRAIN_END:-2024-09-30}
VALID_START=${VALID_START:-2024-10-01}
VALID_END=${VALID_END:-2024-12-31}
TEST_START=${TEST_START:-2025-01-01}
BACKTEST_END=${BACKTEST_END:-2026-05-21}

N_JOBS=${N_JOBS:-8}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-1}
CANDIDATE_TOP_K=${CANDIDATE_TOP_K:-1000}
TOPK_EVAL=${TOPK_EVAL:-20}
MIN_COVERAGE=${MIN_COVERAGE:-0.85}
MIN_ABS_RANK_IC=${MIN_ABS_RANK_IC:-0.01}
LIBRARY_ADD_PER_ROUND=${LIBRARY_ADD_PER_ROUND:-50}
MAX_ABS_CORR=${MAX_ABS_CORR:-0.70}
CATEGORY_QUOTA=${CATEGORY_QUOTA:-0}
RIDGE_ALPHA=${RIDGE_ALPHA:-100.0}
COMBINER_TOP_K=${COMBINER_TOP_K:-50}
BLEND_LAMBDAS=${BLEND_LAMBDAS:-"0.05,0.10,0.20,0.30,0.50"}

EXEC_TOPK=${EXEC_TOPK:-10}
EXEC_N_DROP=${EXEC_N_DROP:-1}
PARALLEL_BACKTEST=${PARALLEL_BACKTEST:-1}
BACKTEST_N_JOBS=${BACKTEST_N_JOBS:-$N_JOBS}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

EVAL_DIR="$OUTPUT_ROOT/evaluator"
LIB_DIR="$OUTPUT_ROOT/library"
COMBINER_DIR="$OUTPUT_ROOT/combiner"
BLEND_DIR="$OUTPUT_ROOT/blends"
BT_DIR="$OUTPUT_ROOT/backtests"

stage_rank() {
  case "$1" in
    initial) echo 0 ;;
    evaluator) echo 1 ;;
    library) echo 2 ;;
    combiner) echo 3 ;;
    blend) echo 4 ;;
    backtest) echo 5 ;;
    summary) echo 6 ;;
    *) echo "unknown stage: $1" >&2; exit 1 ;;
  esac
}

should_run_stage() {
  local stage="$1"
  local rank start stop
  rank=$(stage_rank "$stage")
  start=$(stage_rank "$START_STAGE")
  stop=$(stage_rank "$STOP_STAGE")
  [ "$rank" -ge "$start" ] && [ "$rank" -le "$stop" ]
}

stop_after_stage() {
  local stage="$1"
  if [ "$STOP_STAGE" = "$stage" ]; then
    echo "==> Stopped after stage: $stage"
    exit 0
  fi
}

echo "==> Stage range: $START_STAGE -> $STOP_STAGE"

if should_run_stage initial && [ "$RUN_INITIAL_POOL" = "1" ]; then
  echo "==> Initial formula pool"
  INCLUDE_ARGS=()
  for item in $INITIAL_INCLUDE; do
    INCLUDE_ARGS+=("$item")
  done
  python -m src.factor_mining.initial_pool \
    --include "${INCLUDE_ARGS[@]}" \
    --random-count "$INITIAL_RANDOM_COUNT" \
    --n-jobs "$N_JOBS" \
    --output "$OUTPUT_ROOT/initial_pool/candidates.csv" \
    --top-output "$OUTPUT_ROOT/initial_pool/candidates.json"
  CANDIDATES="$OUTPUT_ROOT/initial_pool/candidates.json"
fi
stop_after_stage initial

if should_run_stage evaluator && [ ! -f "$CANDIDATES" ]; then
  echo "CANDIDATES does not exist: $CANDIDATES" >&2
  exit 1
fi

if should_run_stage evaluator; then
  echo "==> Mature evaluator"
  python -m src.factor_mining.mature_evaluator \
    --config "$CONFIG" \
    --candidates "$CANDIDATES" \
    --candidate-top-k "$CANDIDATE_TOP_K" \
    --data-start "$DATA_START" \
    --data-end "$DATA_END" \
    --train-start "$TRAIN_START" \
    --train-end "$TRAIN_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --test-start "$TEST_START" \
    --test-end "$DATA_END" \
    --topk-eval "$TOPK_EVAL" \
    --min-coverage "$MIN_COVERAGE" \
    --min-abs-rank-ic "$MIN_ABS_RANK_IC" \
    --n-jobs "$N_JOBS" \
    --output-dir "$EVAL_DIR"
fi
stop_after_stage evaluator

if should_run_stage library; then
  if [ ! -f "$EVAL_DIR/filtered_factors.csv" ]; then
    echo "Missing evaluator output: $EVAL_DIR/filtered_factors.csv" >&2
    echo "Run with START_STAGE=evaluator first, or set OUTPUT_ROOT to an existing run." >&2
    exit 1
  fi
  echo "==> Factor library"
  python -m src.factor_mining.factor_library \
    --config "$CONFIG" \
    --evaluated "$EVAL_DIR/filtered_factors.csv" \
    --data-start "$DATA_START" \
    --data-end "$DATA_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --add-per-round "$LIBRARY_ADD_PER_ROUND" \
    --max-abs-corr "$MAX_ABS_CORR" \
    --category-quota "$CATEGORY_QUOTA" \
    --n-jobs "$N_JOBS" \
    --output-dir "$LIB_DIR"
fi
stop_after_stage library

if should_run_stage combiner; then
  if [ ! -f "$LIB_DIR/selected_expressions.json" ]; then
    echo "Missing library output: $LIB_DIR/selected_expressions.json" >&2
    echo "Run with START_STAGE=library first, or set OUTPUT_ROOT to an existing run." >&2
    exit 1
  fi
  echo "==> Ridge factor combiner"
  python -m src.factor_mining.factor_combiner \
    --config "$CONFIG" \
    --library "$LIB_DIR/selected_expressions.json" \
    --top-k "$COMBINER_TOP_K" \
    --data-start "$DATA_START" \
    --data-end "$DATA_END" \
    --train-start "$TRAIN_START" \
    --train-end "$TRAIN_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --pred-start "$TEST_START" \
    --pred-end "$DATA_END" \
    --ridge-alpha "$RIDGE_ALPHA" \
    --n-jobs "$N_JOBS" \
    --output-dir "$COMBINER_DIR"
fi
stop_after_stage combiner

run_backtest() {
  local name="$1"
  local pred="$2"
  echo "==> Backtest $name"
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$pred" \
    --output-dir "$BT_DIR/$name" \
    --start "$TEST_START" \
    --end "$BACKTEST_END" \
    --benchmark "$BENCHMARK" \
    --strategy topk_dropout \
    --topk "$EXEC_TOPK" \
    --n-drop "$EXEC_N_DROP" \
    --neutralize none \
    --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
}

wait_for_backtest_slot() {
  if [ "$PARALLEL_BACKTEST" != "1" ]; then
    return
  fi
  while [ "$(jobs -pr | wc -l)" -ge "$BACKTEST_N_JOBS" ]; do
    wait -n
  done
}

mkdir -p "$BT_DIR"
if should_run_stage backtest; then
  if [ ! -f "$COMBINER_DIR/new_pred.pkl" ]; then
    echo "Missing combiner output: $COMBINER_DIR/new_pred.pkl" >&2
    echo "Run with START_STAGE=combiner first, or set OUTPUT_ROOT to an existing run." >&2
    exit 1
  fi
  run_backtest "new_pred_topk${EXEC_TOPK}_drop${EXEC_N_DROP}" "$COMBINER_DIR/new_pred.pkl"
fi

if should_run_stage blend && [ -n "$OLD_PRED" ]; then
  if [ ! -f "$COMBINER_DIR/new_pred.pkl" ]; then
    echo "Missing combiner output: $COMBINER_DIR/new_pred.pkl" >&2
    echo "Run with START_STAGE=combiner first, or set OUTPUT_ROOT to an existing run." >&2
    exit 1
  fi
  echo "==> Blend old/new pred"
  python -m src.qlib_adapter.blend_pred \
    --old-pred "$OLD_PRED" \
    --new-pred "$COMBINER_DIR/new_pred.pkl" \
    --lambdas "$BLEND_LAMBDAS" \
    --output-dir "$BLEND_DIR"

  while IFS=, read -r lambda path _; do
    if [ "$lambda" = "lambda" ]; then
      continue
    fi
    name="blend_${lambda}_topk${EXEC_TOPK}_drop${EXEC_N_DROP}"
    if [ "$PARALLEL_BACKTEST" = "1" ]; then
      wait_for_backtest_slot
      run_backtest "$name" "$path" &
    else
      run_backtest "$name" "$path"
    fi
  done < "$BLEND_DIR/blend_summary.csv"
  if [ "$PARALLEL_BACKTEST" = "1" ]; then
    wait
  fi
fi
stop_after_stage blend

if should_run_stage summary; then
  python -m src.qlib_adapter.summarize_backtest_matrix --root "$BT_DIR" --n-jobs "$DIAGNOSTICS_N_JOBS"
elif should_run_stage backtest; then
  python -m src.qlib_adapter.summarize_backtest_matrix --root "$BT_DIR" --n-jobs "$DIAGNOSTICS_N_JOBS"
fi
echo "Done. Results are under: $OUTPUT_ROOT"
