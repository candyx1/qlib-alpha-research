#!/usr/bin/env bash
set -euo pipefail

# Sweep Qlib TopkDropoutStrategy on a fixed pred.pkl.
# This isolates the post-pred trading rule from factor/model training.
#
# Usage:
#   PRED=mlruns/<experiment>/<recorder>/artifacts/pred.pkl bash run_topk_dropout_sweep.sh

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
PRED=${PRED:-}
START=${START:-2025-01-01}
END=${END:-2026-05-21}
BENCHMARK=${BENCHMARK:-SH000300}
ACCOUNT=${ACCOUNT:-1000000}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/topk_dropout_sweep}
PARALLEL=${PARALLEL:-1}
N_JOBS=${N_JOBS:-4}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-1}

TOPK_LIST=${TOPK_LIST:-"10 20 30 50"}
N_DROP_LIST=${N_DROP_LIST:-"1 3 5 10"}
NEUTRALIZE=${NEUTRALIZE:-none}

if [ -z "$PRED" ]; then
  echo "Please set PRED to the fixed pred.pkl path." >&2
  echo "Example: PRED=mlruns/<experiment>/<recorder>/artifacts/pred.pkl bash run_topk_dropout_sweep.sh" >&2
  exit 1
fi

if [ ! -f "$PRED" ]; then
  echo "PRED does not exist: $PRED" >&2
  exit 1
fi

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

run_case() {
  local topk="$1"
  local n_drop="$2"
  local name="topk${topk}_drop${n_drop}_neut_${NEUTRALIZE}"
  echo "==> Running $name"
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$PRED" \
    --output-dir "$OUTPUT_ROOT/$name" \
    --start "$START" \
    --end "$END" \
    --benchmark "$BENCHMARK" \
    --account "$ACCOUNT" \
    --strategy topk_dropout \
    --topk "$topk" \
    --n-drop "$n_drop" \
    --neutralize "$NEUTRALIZE" \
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

for topk in $TOPK_LIST; do
  for n_drop in $N_DROP_LIST; do
    if [ "$n_drop" -gt "$topk" ]; then
      echo "skip topk=$topk n_drop=$n_drop because n_drop > topk"
      continue
    fi
    if [ "$PARALLEL" = "1" ]; then
      wait_for_slot
      run_case "$topk" "$n_drop" &
    else
      run_case "$topk" "$n_drop"
    fi
  done
done

if [ "$PARALLEL" = "1" ]; then
  wait
fi

python -m src.qlib_adapter.summarize_backtest_matrix --root "$OUTPUT_ROOT" --n-jobs "$DIAGNOSTICS_N_JOBS"
echo "Done. Results are under: $OUTPUT_ROOT"
