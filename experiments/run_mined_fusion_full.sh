#!/usr/bin/env bash
set -euo pipefail

# Full rerun after genetic factor postprocess:
#   selected_expressions.json -> mined fusion workflow -> qrun train/predict
#   -> compare topk_dropout / score_weighted / wcvar with the new pred.pkl.
#
# Default MODELS runs both custom fusion models:
#   fusion_gru:         Alpha158 sequence branch uses GRU
#   fusion_transformer: Alpha158 sequence branch uses Transformer

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MODELS=${MODELS:-"fusion_gru fusion_transformer"}
MINED_FACTORS=${MINED_FACTORS:-outputs/factors/genetic_postprocess/selected_expressions.json}
MINED_TOP_K=${MINED_TOP_K:-30}
PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
WORKFLOW_DIR=${WORKFLOW_DIR:-outputs/qlib_workflows}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/strategy_compare_mined}

DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}
TRAIN_END=${TRAIN_END:-2023-12-31}
VALID_START=${VALID_START:-2024-01-01}
VALID_END=${VALID_END:-2024-12-31}
TEST_START=${TEST_START:-2025-01-01}
BACKTEST_END=${BACKTEST_END:-2026-05-21}

STEP_LEN=${STEP_LEN:-60}
HIDDEN_SIZE=${HIDDEN_SIZE:-192}
NUM_LAYERS=${NUM_LAYERS:-3}
DROPOUT=${DROPOUT:-0.15}
N_EPOCHS=${N_EPOCHS:-30}
LR=${LR:-0.0007}
EARLY_STOP=${EARLY_STOP:-6}
BATCH_SIZE=${BATCH_SIZE:-4096}
OPTIMIZER=${OPTIMIZER:-adamw}
N_JOBS=${N_JOBS:-8}
GPU=${GPU:-0}

TOPK=${TOPK:-20}
N_DROP=${N_DROP:-3}
ANALYZE=${ANALYZE:-1}

if [ ! -f "$MINED_FACTORS" ]; then
  echo "MINED_FACTORS does not exist: $MINED_FACTORS" >&2
  echo "Run postprocess_genetic first, or set MINED_FACTORS=/path/to/selected_expressions.json" >&2
  exit 1
fi

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"

latest_pred() {
  python - <<'PY'
from pathlib import Path
paths = list(Path("mlruns").glob("*/*/artifacts/pred.pkl"))
if not paths:
    raise SystemExit("No pred.pkl found under mlruns/*/*/artifacts")
print(max(paths, key=lambda p: p.stat().st_mtime))
PY
}

for model in $MODELS; do
  case "$model" in
    fusion_gru) encoder=gru ;;
    fusion_transformer) encoder=transformer ;;
    *)
      echo "Unknown model: $model. Use fusion_gru or fusion_transformer." >&2
      exit 1
      ;;
  esac

  workflow="$WORKFLOW_DIR/workflow_config_mined_${model}.yaml"
  echo "==> Generate mined fusion workflow: $model"
  python -m src.qlib_adapter.generate_mined_fusion_workflow \
    --encoder "$encoder" \
    --mined-factors "$MINED_FACTORS" \
    --mined-top-k "$MINED_TOP_K" \
    --provider-uri "$PROVIDER_URI" \
    --data-start "$DATA_START" \
    --data-end "$DATA_END" \
    --train-start "$TRAIN_START" \
    --train-end "$TRAIN_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --test-start "$TEST_START" \
    --backtest-end "$BACKTEST_END" \
    --step-len "$STEP_LEN" \
    --hidden-size "$HIDDEN_SIZE" \
    --num-layers "$NUM_LAYERS" \
    --dropout "$DROPOUT" \
    --n-epochs "$N_EPOCHS" \
    --lr "$LR" \
    --early-stop "$EARLY_STOP" \
    --batch-size "$BATCH_SIZE" \
    --optimizer "$OPTIMIZER" \
    --n-jobs "$N_JOBS" \
    --gpu "$GPU" \
    --topk "$TOPK" \
    --n-drop "$N_DROP" \
    --output "$workflow"

  echo "==> qrun mined fusion model: $model"
  qrun "$workflow"

  pred=$(latest_pred)
  echo "==> Latest pred for $model: $pred"

  echo "==> Strategy compare for $model"
  PRED="$pred" \
  MODEL="$model" \
  OUTPUT_ROOT="$OUTPUT_ROOT" \
  PROVIDER_URI="$PROVIDER_URI" \
  START="$TEST_START" \
  END="$BACKTEST_END" \
  TOPK="$TOPK" \
  N_DROP="$N_DROP" \
  ANALYZE="$ANALYZE" \
  bash "$SCRIPT_DIR/run_strategy_compare.sh"
done

echo "Done. Mined fusion strategy comparisons are under: $OUTPUT_ROOT"
