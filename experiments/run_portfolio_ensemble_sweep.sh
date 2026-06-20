#!/usr/bin/env bash
set -euo pipefail

# Sweep portfolio-level ensemble of two pred.pkl files.
# Primary and secondary signals each form their own TopK book first; holdings
# are merged at portfolio construction time instead of blending scores first.
#
# Usage:
#   PRIMARY_PRED=mlruns/.../artifacts/pred.pkl \
#   SECONDARY_PRED=outputs/.../combiner/new_pred.pkl \
#   bash run_portfolio_ensemble_sweep.sh

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
PRIMARY_PRED=${PRIMARY_PRED:-${OLD_PRED:-}}
SECONDARY_PRED=${SECONDARY_PRED:-${NEW_PRED:-}}
START=${START:-2025-01-01}
END=${END:-2026-05-21}
BENCHMARK=${BENCHMARK:-SH000300}
ACCOUNT=${ACCOUNT:-1000000}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/portfolio_ensemble_sweep}
PARALLEL=${PARALLEL:-1}
N_JOBS=${N_JOBS:-4}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-1}

PRIMARY_TOPK=${PRIMARY_TOPK:-10}
SECONDARY_TOPK=${SECONDARY_TOPK:-10}
TARGET_TOPK_LIST=${TARGET_TOPK_LIST:-"15 20"}
N_DROP=${N_DROP:-1}
RISK_DEGREE=${RISK_DEGREE:-1.0}
MAX_WEIGHT=${MAX_WEIGHT:-0.08}
SCORE_CLIP=${SCORE_CLIP:-3.0}
WEIGHT_METHOD_LIST=${WEIGHT_METHOD_LIST:-"source_equal equal score"}
SOURCE_WEIGHT_LIST=${SOURCE_WEIGHT_LIST:-"0.50:0.50 0.60:0.40 0.40:0.60"}

if [ -z "$PRIMARY_PRED" ]; then
  echo "Please set PRIMARY_PRED or OLD_PRED to the old/primary pred.pkl path." >&2
  exit 1
fi

if [ -z "$SECONDARY_PRED" ]; then
  echo "Please set SECONDARY_PRED or NEW_PRED to the generated/secondary pred.pkl path." >&2
  exit 1
fi

if [ ! -f "$PRIMARY_PRED" ]; then
  echo "PRIMARY_PRED does not exist: $PRIMARY_PRED" >&2
  exit 1
fi

if [ ! -f "$SECONDARY_PRED" ]; then
  echo "SECONDARY_PRED does not exist: $SECONDARY_PRED" >&2
  exit 1
fi

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

run_case() {
  local target_topk="$1"
  local weight_method="$2"
  local source_weights="$3"
  local primary_weight="${source_weights%%:*}"
  local secondary_weight="${source_weights##*:}"
  local name="ensemble_p${PRIMARY_TOPK}_s${SECONDARY_TOPK}_t${target_topk}_${weight_method}_pw${primary_weight}_sw${secondary_weight}_drop${N_DROP}"
  echo "==> Running $name"
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$PRIMARY_PRED" \
    --secondary-pred "$SECONDARY_PRED" \
    --output-dir "$OUTPUT_ROOT/$name" \
    --start "$START" \
    --end "$END" \
    --benchmark "$BENCHMARK" \
    --account "$ACCOUNT" \
    --strategy portfolio_ensemble \
    --ensemble-primary-topk "$PRIMARY_TOPK" \
    --ensemble-secondary-topk "$SECONDARY_TOPK" \
    --ensemble-target-topk "$target_topk" \
    --ensemble-primary-weight "$primary_weight" \
    --ensemble-secondary-weight "$secondary_weight" \
    --ensemble-weight-method "$weight_method" \
    --n-drop "$N_DROP" \
    --risk-degree "$RISK_DEGREE" \
    --max-weight "$MAX_WEIGHT" \
    --score-clip "$SCORE_CLIP" \
    --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
}

wait_for_slot() {
  if [ "$PARALLEL" != "1" ]; then
    return
  fi
  while [ "$(jobs -pr | wc -l)" -ge "$N_JOBS" ]; do
    wait -n
  done
}

for target_topk in $TARGET_TOPK_LIST; do
  for weight_method in $WEIGHT_METHOD_LIST; do
    for source_weights in $SOURCE_WEIGHT_LIST; do
      if [ "$PARALLEL" = "1" ]; then
        wait_for_slot
        run_case "$target_topk" "$weight_method" "$source_weights" &
      else
        run_case "$target_topk" "$weight_method" "$source_weights"
      fi
    done
  done
done

if [ "$PARALLEL" = "1" ]; then
  wait
fi

python -m src.qlib_adapter.summarize_backtest_matrix --root "$OUTPUT_ROOT" --n-jobs "$DIAGNOSTICS_N_JOBS"
echo "Done. Results are under: $OUTPUT_ROOT"
