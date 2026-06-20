#!/usr/bin/env bash
set -euo pipefail

# Compare portfolio construction strategies with the same prediction file.
# Default experiment target is our custom fusion model:
#   MODEL=fusion_gru or MODEL=fusion_transformer
# This script does not retrain. It reuses one fusion pred.pkl and isolates the
# effect of strategy construction.

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
PRED=${PRED:-}
MODEL=${MODEL:-fusion_gru}
START=${START:-2025-01-01}
END=${END:-2026-05-21}
BENCHMARK=${BENCHMARK:-SH000300}
TOPK=${TOPK:-20}
N_DROP=${N_DROP:-3}
ACCOUNT=${ACCOUNT:-1000000}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/strategy_compare}
ANALYZE=${ANALYZE:-1}
PARALLEL=${PARALLEL:-1}

WEIGHT_METHOD=${WEIGHT_METHOD:-softmax}
TEMPERATURE=${TEMPERATURE:-1.0}
MAX_WEIGHT=${MAX_WEIGHT:-0.05}
MIN_WEIGHT=${MIN_WEIGHT:-0.005}
SCORE_CLIP=${SCORE_CLIP:-3.0}

CANDIDATE_POOL=${CANDIDATE_POOL:-100}
TARGET_POSITIONS=${TARGET_POSITIONS:-50}
MIN_POSITIONS=${MIN_POSITIONS:-30}
MAX_POSITIONS=${MAX_POSITIONS:-80}
RISK_DEGREE=${RISK_DEGREE:-0.95}
MIN_RISK_DEGREE=${MIN_RISK_DEGREE:-0.80}
MAX_RISK_DEGREE=${MAX_RISK_DEGREE:-0.98}
RISK_WINDOW=${RISK_WINDOW:-60}
CVAR_ALPHA=${CVAR_ALPHA:-0.95}
RISK_AVERSION=${RISK_AVERSION:-4.0}
CVAR_AVERSION=${CVAR_AVERSION:-2.0}
VARIANCE_AVERSION=${VARIANCE_AVERSION:-0.40}
TURNOVER_PENALTY=${TURNOVER_PENALTY:-0.10}
FULL_TURNOVER_PENALTY=${FULL_TURNOVER_PENALTY:-0.20}
CONCENTRATION_PENALTY=${CONCENTRATION_PENALTY:-0.05}
EXPOSURE_PENALTY=${EXPOSURE_PENALTY:-0.10}
MAX_DAILY_TURNOVER=${MAX_DAILY_TURNOVER:-0.30}
COVARIANCE_SHRINKAGE=${COVARIANCE_SHRINKAGE:-0.35}
OPTIMIZER_STEPS=${OPTIMIZER_STEPS:-120}
SEARCH_ROUNDS=${SEARCH_ROUNDS:-400}
STEP_SIZE=${STEP_SIZE:-0.08}
HOLD_KEEP_RANK=${HOLD_KEEP_RANK:-150}
REBALANCE_THRESHOLD=${REBALANCE_THRESHOLD:-0.005}
PREFILTER_POOL=${PREFILTER_POOL:-0}
MIN_PRICE=${MIN_PRICE:-2.0}
MIN_LIQUIDITY_QUANTILE=${MIN_LIQUIDITY_QUANTILE:-0.20}
MIN_HISTORY_COVERAGE=${MIN_HISTORY_COVERAGE:-0.80}
RANK_WEIGHT=${RANK_WEIGHT:-0.50}
NEUTRALIZE=${NEUTRALIZE:-default}
NEUTRALIZE_EXPOSURES=${NEUTRALIZE_EXPOSURES:-$NEUTRALIZE}
RISK_OBJECTIVE=${RISK_OBJECTIVE:-empirical_cvar}
WCVAR_AVERSION=${WCVAR_AVERSION:-0.0}
WCVAR_EPSILON=${WCVAR_EPSILON:-0.05}
PARAMETER_MODEL_CHECKPOINT=${PARAMETER_MODEL_CHECKPOINT:-}
PARAMETER_MODEL_HIDDEN_SIZE=${PARAMETER_MODEL_HIDDEN_SIZE:-32}
PARAMETER_MODEL_DEVICE=${PARAMETER_MODEL_DEVICE:-cpu}
SECTOR_FILTER=${SECTOR_FILTER:-0}
SECTOR_MAP_PATH=${SECTOR_MAP_PATH:-data/basic.csv}
TOP_SECTORS=${TOP_SECTORS:-5}
SECTOR_MIN_SIZE=${SECTOR_MIN_SIZE:-20}
SECTOR_MIN_KEEP_STOCKS=${SECTOR_MIN_KEEP_STOCKS:-80}
SECTOR_MAX_KEEP_STOCKS=${SECTOR_MAX_KEEP_STOCKS:-300}
SECTOR_SCORE_WEIGHT=${SECTOR_SCORE_WEIGHT:-0.35}
SECTOR_TOP_SCORE_WEIGHT=${SECTOR_TOP_SCORE_WEIGHT:-0.10}
SECTOR_MOMENTUM_5_WEIGHT=${SECTOR_MOMENTUM_5_WEIGHT:-0.15}
SECTOR_MOMENTUM_20_WEIGHT=${SECTOR_MOMENTUM_20_WEIGHT:-0.20}
SECTOR_VOLATILITY_WEIGHT=${SECTOR_VOLATILITY_WEIGHT:-0.35}
SECTOR_BREADTH_WEIGHT=${SECTOR_BREADTH_WEIGHT:-0.10}
SECTOR_LIQUIDITY_WEIGHT=${SECTOR_LIQUIDITY_WEIGHT:-0.05}
SECTOR_DOWNSIDE_PENALTY=${SECTOR_DOWNSIDE_PENALTY:-0.10}
SECTOR_EXTREME_VOL_PENALTY=${SECTOR_EXTREME_VOL_PENALTY:-0.08}
SECTOR_VOL_TARGET=${SECTOR_VOL_TARGET:-0.020}

if [ -z "$PRED" ]; then
  echo "Please set PRED to the fusion model pred.pkl path." >&2
  echo "Example:" >&2
  echo "  PRED=mlruns/<experiment>/<recorder>/artifacts/pred.pkl bash run_strategy_compare.sh" >&2
  exit 1
fi

if [ ! -f "$PRED" ]; then
  echo "PRED does not exist: $PRED" >&2
  exit 1
fi

case "$MODEL" in
  fusion_gru|fusion_transformer) ;;
  *)
    echo "MODEL should be fusion_gru or fusion_transformer, got: $MODEL" >&2
    exit 1
    ;;
esac

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"

RUN_ARTIFACTS=${RUN_ARTIFACTS:-$(dirname "$PRED")}
BASE_ARGS=(
  --provider-uri "$PROVIDER_URI"
  --pred "$PRED"
  --start "$START"
  --end "$END"
  --benchmark "$BENCHMARK"
  --topk "$TOPK"
  --account "$ACCOUNT"
)

PARAMETER_MODEL_ARGS=()
if [ -n "$PARAMETER_MODEL_CHECKPOINT" ]; then
  PARAMETER_MODEL_ARGS=(
    --parameter-model-checkpoint "$PARAMETER_MODEL_CHECKPOINT"
    --parameter-model-hidden-size "$PARAMETER_MODEL_HIDDEN_SIZE"
    --parameter-model-device "$PARAMETER_MODEL_DEVICE"
  )
fi

SECTOR_ARGS=()
if [ "$SECTOR_FILTER" = "1" ]; then
  SECTOR_ARGS=(
    --sector-filter
    --sector-map-path "$SECTOR_MAP_PATH"
    --top-sectors "$TOP_SECTORS"
    --sector-min-size "$SECTOR_MIN_SIZE"
    --sector-min-keep-stocks "$SECTOR_MIN_KEEP_STOCKS"
    --sector-max-keep-stocks "$SECTOR_MAX_KEEP_STOCKS"
    --sector-score-weight "$SECTOR_SCORE_WEIGHT"
    --sector-top-score-weight "$SECTOR_TOP_SCORE_WEIGHT"
    --sector-momentum-5-weight "$SECTOR_MOMENTUM_5_WEIGHT"
    --sector-momentum-20-weight "$SECTOR_MOMENTUM_20_WEIGHT"
    --sector-volatility-weight "$SECTOR_VOLATILITY_WEIGHT"
    --sector-breadth-weight "$SECTOR_BREADTH_WEIGHT"
    --sector-liquidity-weight "$SECTOR_LIQUIDITY_WEIGHT"
    --sector-downside-penalty "$SECTOR_DOWNSIDE_PENALTY"
    --sector-extreme-vol-penalty "$SECTOR_EXTREME_VOL_PENALTY"
    --sector-vol-target "$SECTOR_VOL_TARGET"
  )
fi

run_backtest() {
  local name=$1
  shift
  local out_dir="$OUTPUT_ROOT/$MODEL/$name"
  echo "==> [$MODEL] Backtest strategy: $name"
  python -m src.qlib_adapter.backtest_from_pred \
    "${BASE_ARGS[@]}" \
    --output-dir "$out_dir" \
    "$@"

  if [ "$ANALYZE" = "1" ]; then
    echo "==> [$MODEL] Analyze strategy: $name"
    python -m src.qlib_adapter.analyze_backtest \
      --bt-dir "$out_dir" \
      --run-artifacts "$RUN_ARTIFACTS" \
      --output-dir "$out_dir/analysis" || true
  fi
}

if [ "$PARALLEL" = "1" ]; then
  log_dir="$OUTPUT_ROOT/$MODEL/_logs"
  mkdir -p "$log_dir"
  pids=()
  names=()

  echo "==> [$MODEL] Running strategy compare in parallel. Logs: $log_dir"

  (
    run_backtest topk_dropout \
      --strategy topk_dropout \
      --n-drop "$N_DROP"
  ) >"$log_dir/topk_dropout.log" 2>&1 &
  pids+=("$!")
  names+=("topk_dropout")

  (
    run_backtest score_weighted \
      --strategy score_weighted \
      --weight-method "$WEIGHT_METHOD" \
      --temperature "$TEMPERATURE" \
      --max-weight "$MAX_WEIGHT" \
      --min-weight "$MIN_WEIGHT" \
      --score-clip "$SCORE_CLIP" \
      --neutralize "$NEUTRALIZE_EXPOSURES"
  ) >"$log_dir/score_weighted.log" 2>&1 &
  pids+=("$!")
  names+=("score_weighted")

  (
    run_backtest wcvar \
      --strategy wcvar \
      --candidate-pool "$CANDIDATE_POOL" \
      --risk-window "$RISK_WINDOW" \
      --cvar-alpha "$CVAR_ALPHA" \
      --risk-aversion "$RISK_AVERSION" \
      --turnover-penalty "$TURNOVER_PENALTY" \
      --concentration-penalty "$CONCENTRATION_PENALTY" \
      --search-rounds "$SEARCH_ROUNDS" \
      --step-size "$STEP_SIZE" \
      --max-weight "$MAX_WEIGHT" \
      --min-weight "$MIN_WEIGHT" \
      --score-clip "$SCORE_CLIP" \
      --neutralize "$NEUTRALIZE_EXPOSURES"
  ) >"$log_dir/wcvar.log" 2>&1 &
  pids+=("$!")
  names+=("wcvar")

  (
    run_backtest full_portfolio \
      --strategy full_portfolio \
      --candidate-pool "$CANDIDATE_POOL" \
      --target-positions "$TARGET_POSITIONS" \
      --min-positions "$MIN_POSITIONS" \
      --max-positions "$MAX_POSITIONS" \
      --risk-degree "$RISK_DEGREE" \
      --min-risk-degree "$MIN_RISK_DEGREE" \
      --max-risk-degree "$MAX_RISK_DEGREE" \
      --risk-window "$RISK_WINDOW" \
      --cvar-alpha "$CVAR_ALPHA" \
      --variance-aversion "$VARIANCE_AVERSION" \
      --cvar-aversion "$CVAR_AVERSION" \
      --turnover-penalty "$FULL_TURNOVER_PENALTY" \
      --concentration-penalty "$CONCENTRATION_PENALTY" \
      --exposure-penalty "$EXPOSURE_PENALTY" \
      --max-daily-turnover "$MAX_DAILY_TURNOVER" \
      --covariance-shrinkage "$COVARIANCE_SHRINKAGE" \
      --optimizer-steps "$OPTIMIZER_STEPS" \
      --step-size "$STEP_SIZE" \
      --hold-keep-rank "$HOLD_KEEP_RANK" \
      --rebalance-threshold "$REBALANCE_THRESHOLD" \
      --prefilter-pool "$PREFILTER_POOL" \
      --min-price "$MIN_PRICE" \
      --min-liquidity-quantile "$MIN_LIQUIDITY_QUANTILE" \
      --min-history-coverage "$MIN_HISTORY_COVERAGE" \
      --rank-weight "$RANK_WEIGHT" \
      --neutralize "$NEUTRALIZE_EXPOSURES" \
      --risk-objective "$RISK_OBJECTIVE" \
      --wcvar-aversion "$WCVAR_AVERSION" \
      --wcvar-epsilon "$WCVAR_EPSILON" \
      --max-weight "$MAX_WEIGHT" \
      --min-weight "$MIN_WEIGHT" \
      --score-clip "$SCORE_CLIP" \
      "${PARAMETER_MODEL_ARGS[@]}" \
      "${SECTOR_ARGS[@]}"
  ) >"$log_dir/full_portfolio.log" 2>&1 &
  pids+=("$!")
  names+=("full_portfolio")

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "==> [$MODEL] ${names[$i]} done"
    else
      echo "==> [$MODEL] ${names[$i]} failed. Log: $log_dir/${names[$i]}.log" >&2
      tail -n 80 "$log_dir/${names[$i]}.log" >&2 || true
      failed=1
    fi
  done
  if [ "$failed" != "0" ]; then
    exit 1
  fi
else
  run_backtest topk_dropout \
    --strategy topk_dropout \
    --n-drop "$N_DROP"

  run_backtest score_weighted \
    --strategy score_weighted \
    --weight-method "$WEIGHT_METHOD" \
    --temperature "$TEMPERATURE" \
    --max-weight "$MAX_WEIGHT" \
    --min-weight "$MIN_WEIGHT" \
    --score-clip "$SCORE_CLIP" \
    --neutralize "$NEUTRALIZE_EXPOSURES"

  run_backtest wcvar \
    --strategy wcvar \
    --candidate-pool "$CANDIDATE_POOL" \
    --risk-window "$RISK_WINDOW" \
    --cvar-alpha "$CVAR_ALPHA" \
    --risk-aversion "$RISK_AVERSION" \
    --turnover-penalty "$TURNOVER_PENALTY" \
    --concentration-penalty "$CONCENTRATION_PENALTY" \
    --search-rounds "$SEARCH_ROUNDS" \
    --step-size "$STEP_SIZE" \
    --max-weight "$MAX_WEIGHT" \
    --min-weight "$MIN_WEIGHT" \
    --score-clip "$SCORE_CLIP" \
    --neutralize "$NEUTRALIZE_EXPOSURES"

  run_backtest full_portfolio \
    --strategy full_portfolio \
    --candidate-pool "$CANDIDATE_POOL" \
    --target-positions "$TARGET_POSITIONS" \
    --min-positions "$MIN_POSITIONS" \
    --max-positions "$MAX_POSITIONS" \
    --risk-degree "$RISK_DEGREE" \
    --min-risk-degree "$MIN_RISK_DEGREE" \
    --max-risk-degree "$MAX_RISK_DEGREE" \
    --risk-window "$RISK_WINDOW" \
    --cvar-alpha "$CVAR_ALPHA" \
    --variance-aversion "$VARIANCE_AVERSION" \
    --cvar-aversion "$CVAR_AVERSION" \
    --turnover-penalty "$FULL_TURNOVER_PENALTY" \
    --concentration-penalty "$CONCENTRATION_PENALTY" \
    --exposure-penalty "$EXPOSURE_PENALTY" \
    --max-daily-turnover "$MAX_DAILY_TURNOVER" \
    --covariance-shrinkage "$COVARIANCE_SHRINKAGE" \
    --optimizer-steps "$OPTIMIZER_STEPS" \
    --step-size "$STEP_SIZE" \
    --hold-keep-rank "$HOLD_KEEP_RANK" \
    --rebalance-threshold "$REBALANCE_THRESHOLD" \
    --prefilter-pool "$PREFILTER_POOL" \
    --min-price "$MIN_PRICE" \
    --min-liquidity-quantile "$MIN_LIQUIDITY_QUANTILE" \
    --min-history-coverage "$MIN_HISTORY_COVERAGE" \
    --rank-weight "$RANK_WEIGHT" \
    --neutralize "$NEUTRALIZE_EXPOSURES" \
    --risk-objective "$RISK_OBJECTIVE" \
    --wcvar-aversion "$WCVAR_AVERSION" \
    --wcvar-epsilon "$WCVAR_EPSILON" \
    --max-weight "$MAX_WEIGHT" \
    --min-weight "$MIN_WEIGHT" \
    --score-clip "$SCORE_CLIP" \
    "${PARAMETER_MODEL_ARGS[@]}" \
    "${SECTOR_ARGS[@]}"
fi

echo "Done. Results are under: $OUTPUT_ROOT/$MODEL"
