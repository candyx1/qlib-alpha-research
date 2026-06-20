#!/usr/bin/env bash
set -euo pipefail

# Core ablation with a fixed pred.pkl.
# Questions:
#   1. With neutralization disabled, does SectorSelector help?
#   2. Do full_portfolio / wcvar beat the simple topk baseline?
#   3. Does full_portfolio improve when the explicit risk layer is disabled?
#   4. Does full_portfolio improve when all alpha-opposing soft penalties are disabled?
#
# Usage:
#   PRED=mlruns/<experiment>/<recorder>/artifacts/pred.pkl bash run_core_ablation.sh

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
PRED=${PRED:-}
START=${START:-2025-01-01}
END=${END:-2026-05-21}
BENCHMARK=${BENCHMARK:-SH000300}
ACCOUNT=${ACCOUNT:-1000000}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/core_ablation}
PARALLEL=${PARALLEL:-0}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-1}

TOPK=${TOPK:-20}
N_DROP=${N_DROP:-3}

NEUTRALIZE=${NEUTRALIZE:-none}
PREFILTER_POOL=${PREFILTER_POOL:-300}
CANDIDATE_POOL=${CANDIDATE_POOL:-60}
TARGET_POSITIONS=${TARGET_POSITIONS:-40}
MIN_POSITIONS=${MIN_POSITIONS:-20}
MAX_POSITIONS=${MAX_POSITIONS:-60}
RISK_WINDOW=${RISK_WINDOW:-40}
RISK_DEGREE=${RISK_DEGREE:-0.95}
MIN_RISK_DEGREE=${MIN_RISK_DEGREE:-0.80}
MAX_RISK_DEGREE=${MAX_RISK_DEGREE:-0.98}
MAX_DAILY_TURNOVER=${MAX_DAILY_TURNOVER:-0.40}
HOLD_KEEP_RANK=${HOLD_KEEP_RANK:-120}
OPTIMIZER_STEPS=${OPTIMIZER_STEPS:-50}
STEP_SIZE=${STEP_SIZE:-0.08}
RANK_WEIGHT=${RANK_WEIGHT:-0.50}
MAX_WEIGHT=${MAX_WEIGHT:-0.05}
MIN_WEIGHT=${MIN_WEIGHT:-0.005}
SCORE_CLIP=${SCORE_CLIP:-3.0}

CVAR_ALPHA=${CVAR_ALPHA:-0.95}
RISK_AVERSION=${RISK_AVERSION:-4.0}
VARIANCE_AVERSION=${VARIANCE_AVERSION:-0.20}
CVAR_AVERSION=${CVAR_AVERSION:-0.0}
WCVAR_AVERSION=${WCVAR_AVERSION:-0.50}
WCVAR_EPSILON=${WCVAR_EPSILON:-0.05}
TURNOVER_PENALTY=${TURNOVER_PENALTY:-0.15}
WCV_TURNOVER_PENALTY=${WCV_TURNOVER_PENALTY:-0.10}
CONCENTRATION_PENALTY=${CONCENTRATION_PENALTY:-0.05}
EXPOSURE_PENALTY=${EXPOSURE_PENALTY:-0.10}
COVARIANCE_SHRINKAGE=${COVARIANCE_SHRINKAGE:-0.35}

TOP_SECTORS=${TOP_SECTORS:-5}
SECTOR_MIN_SIZE=${SECTOR_MIN_SIZE:-20}
SECTOR_MIN_KEEP_STOCKS=${SECTOR_MIN_KEEP_STOCKS:-80}
SECTOR_MAX_KEEP_STOCKS=${SECTOR_MAX_KEEP_STOCKS:-300}

if [ -z "$PRED" ]; then
  echo "Please set PRED to the fixed fusion pred.pkl path." >&2
  echo "Example: PRED=mlruns/<experiment>/<recorder>/artifacts/pred.pkl bash run_core_ablation.sh" >&2
  exit 1
fi

if [ ! -f "$PRED" ]; then
  echo "PRED does not exist: $PRED" >&2
  exit 1
fi

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

BASE_ARGS=(
  --provider-uri "$PROVIDER_URI"
  --pred "$PRED"
  --start "$START"
  --end "$END"
  --benchmark "$BENCHMARK"
  --account "$ACCOUNT"
  --topk "$TOPK"
  --max-weight "$MAX_WEIGHT"
  --min-weight "$MIN_WEIGHT"
  --score-clip "$SCORE_CLIP"
  --neutralize "$NEUTRALIZE"
  --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
)

run_case() {
  local name="$1"
  shift
  echo "==> Running $name"
  python src/qlib_adapter/backtest_from_pred.py \
    "${BASE_ARGS[@]}" \
    --output-dir "$OUTPUT_ROOT/$name" \
    "$@"
}

TOPK_CASE=(
  --strategy topk_dropout
  --n-drop "$N_DROP"
)

WCVAR_CASE=(
  --strategy wcvar
  --candidate-pool "$CANDIDATE_POOL"
  --risk-window "$RISK_WINDOW"
  --cvar-alpha "$CVAR_ALPHA"
  --risk-aversion "$RISK_AVERSION"
  --turnover-penalty "$WCV_TURNOVER_PENALTY"
  --concentration-penalty "$CONCENTRATION_PENALTY"
  --search-rounds 400
  --step-size 0.03
)

FULL_COMMON=(
  --strategy full_portfolio
  --prefilter-pool "$PREFILTER_POOL"
  --candidate-pool "$CANDIDATE_POOL"
  --target-positions "$TARGET_POSITIONS"
  --min-positions "$MIN_POSITIONS"
  --max-positions "$MAX_POSITIONS"
  --risk-degree "$RISK_DEGREE"
  --min-risk-degree "$MIN_RISK_DEGREE"
  --max-risk-degree "$MAX_RISK_DEGREE"
  --risk-window "$RISK_WINDOW"
  --risk-objective wcvar
  --variance-aversion "$VARIANCE_AVERSION"
  --cvar-aversion "$CVAR_AVERSION"
  --wcvar-aversion "$WCVAR_AVERSION"
  --wcvar-epsilon "$WCVAR_EPSILON"
  --cvar-alpha "$CVAR_ALPHA"
  --turnover-penalty "$TURNOVER_PENALTY"
  --concentration-penalty "$CONCENTRATION_PENALTY"
  --exposure-penalty "$EXPOSURE_PENALTY"
  --max-daily-turnover "$MAX_DAILY_TURNOVER"
  --covariance-shrinkage "$COVARIANCE_SHRINKAGE"
  --optimizer-steps "$OPTIMIZER_STEPS"
  --step-size "$STEP_SIZE"
  --hold-keep-rank "$HOLD_KEEP_RANK"
  --rebalance-threshold 0.005
  --rank-weight "$RANK_WEIGHT"
)

FULL_SELECTOR=(
  "${FULL_COMMON[@]}"
  --sector-filter
  --top-sectors "$TOP_SECTORS"
  --sector-min-size "$SECTOR_MIN_SIZE"
  --sector-min-keep-stocks "$SECTOR_MIN_KEEP_STOCKS"
  --sector-max-keep-stocks "$SECTOR_MAX_KEEP_STOCKS"
)

FULL_RISK_OFF_COMMON=(
  "${FULL_COMMON[@]}"
  --min-risk-degree "$RISK_DEGREE"
  --max-risk-degree "$RISK_DEGREE"
  --variance-aversion 0.0
  --cvar-aversion 0.0
  --wcvar-aversion 0.0
  --exposure-penalty 0.0
)

FULL_RISK_OFF_SELECTOR=(
  "${FULL_RISK_OFF_COMMON[@]}"
  --sector-filter
  --top-sectors "$TOP_SECTORS"
  --sector-min-size "$SECTOR_MIN_SIZE"
  --sector-min-keep-stocks "$SECTOR_MIN_KEEP_STOCKS"
  --sector-max-keep-stocks "$SECTOR_MAX_KEEP_STOCKS"
)

FULL_ALPHA_ONLY_COMMON=(
  "${FULL_RISK_OFF_COMMON[@]}"
  --turnover-penalty 0.0
  --concentration-penalty 0.0
)

FULL_ALPHA_ONLY_SELECTOR=(
  "${FULL_ALPHA_ONLY_COMMON[@]}"
  --sector-filter
  --top-sectors "$TOP_SECTORS"
  --sector-min-size "$SECTOR_MIN_SIZE"
  --sector-min-keep-stocks "$SECTOR_MIN_KEEP_STOCKS"
  --sector-max-keep-stocks "$SECTOR_MAX_KEEP_STOCKS"
)

if [ "$PARALLEL" = "1" ]; then
  run_case "topk_dropout_neut_none" "${TOPK_CASE[@]}" &
  run_case "wcvar_neut_none" "${WCVAR_CASE[@]}" &
  run_case "full_portfolio_no_selector_neut_none" "${FULL_COMMON[@]}" &
  run_case "full_portfolio_selector_neut_none" "${FULL_SELECTOR[@]}" &
  run_case "full_portfolio_risk_off_no_selector_neut_none" "${FULL_RISK_OFF_COMMON[@]}" &
  run_case "full_portfolio_risk_off_selector_neut_none" "${FULL_RISK_OFF_SELECTOR[@]}" &
  run_case "full_portfolio_alpha_only_no_selector_neut_none" "${FULL_ALPHA_ONLY_COMMON[@]}" &
  run_case "full_portfolio_alpha_only_selector_neut_none" "${FULL_ALPHA_ONLY_SELECTOR[@]}" &
  wait
else
  run_case "topk_dropout_neut_none" "${TOPK_CASE[@]}"
  run_case "wcvar_neut_none" "${WCVAR_CASE[@]}"
  run_case "full_portfolio_no_selector_neut_none" "${FULL_COMMON[@]}"
  run_case "full_portfolio_selector_neut_none" "${FULL_SELECTOR[@]}"
  run_case "full_portfolio_risk_off_no_selector_neut_none" "${FULL_RISK_OFF_COMMON[@]}"
  run_case "full_portfolio_risk_off_selector_neut_none" "${FULL_RISK_OFF_SELECTOR[@]}"
  run_case "full_portfolio_alpha_only_no_selector_neut_none" "${FULL_ALPHA_ONLY_COMMON[@]}"
  run_case "full_portfolio_alpha_only_selector_neut_none" "${FULL_ALPHA_ONLY_SELECTOR[@]}"
fi

python src/qlib_adapter/summarize_backtest_matrix.py --root "$OUTPUT_ROOT" --n-jobs "$DIAGNOSTICS_N_JOBS"
