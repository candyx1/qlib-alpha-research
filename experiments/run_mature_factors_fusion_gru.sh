#!/usr/bin/env bash
set -euo pipefail

# Feature-level fusion experiment:
#   selected Alpha158 features + mature-framework generated factors
#   -> MultiSourceFusionModel(GRU)
#   -> pred.pkl
#   -> TopK backtest
#
# This does not blend pred.pkl files. Mature factors are added to the model
# feature space through MultiSourceAlpha158Handler.mined_factor_path.
#
# Usage:
#   MATURE_FACTORS=outputs/from_scratch_mature_framework_20260530_130815/library/selected_expressions.json \
#   bash run_mature_factors_fusion_gru.sh

STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
BENCHMARK=${BENCHMARK:-SH000300}
MARKET=${MARKET:-a_stock}

MATURE_FACTORS=${MATURE_FACTORS:-outputs/from_scratch_mature_framework_20260530_130815/library/selected_expressions.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/mature_factors_fusion_gru_$STAMP}
ALPHA158_DIR=${ALPHA158_DIR:-$OUTPUT_ROOT/alpha158_selection}
ALPHA158_FEATURES_FILE=${ALPHA158_FEATURES_FILE:-$ALPHA158_DIR/selected_alpha158_features.json}
WORKFLOW=${WORKFLOW:-$OUTPUT_ROOT/workflow_config_mature_factors_fusion_gru.yaml}

RUN_ALPHA158_SELECT=${RUN_ALPHA158_SELECT:-1}
RUN_QRUN=${RUN_QRUN:-1}
RUN_BACKTEST=${RUN_BACKTEST:-1}

N_JOBS=${N_JOBS:-16}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-8}
GPU=${GPU:-0}

DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}
TRAIN_END=${TRAIN_END:-2023-12-31}
VALID_START=${VALID_START:-2024-01-01}
VALID_END=${VALID_END:-2024-12-31}
TEST_START=${TEST_START:-2025-01-01}
BACKTEST_END=${BACKTEST_END:-2026-05-21}

ALPHA158_TOP_K=${ALPHA158_TOP_K:-60}
MATURE_TOP_K=${MATURE_TOP_K:-50}
MINED_PREFIX=${MINED_PREFIX:-MATURE}

STEP_LEN=${STEP_LEN:-60}
HIDDEN_SIZE=${HIDDEN_SIZE:-256}
NUM_LAYERS=${NUM_LAYERS:-4}
DROPOUT=${DROPOUT:-0.15}
N_EPOCHS=${N_EPOCHS:-30}
LR=${LR:-0.0007}
EARLY_STOP=${EARLY_STOP:-6}
BATCH_SIZE=${BATCH_SIZE:-4096}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-2}
OPTIMIZER=${OPTIMIZER:-adamw}

TOPK=${TOPK:-10}
N_DROP=${N_DROP:-1}
ACCOUNT=${ACCOUNT:-1000000}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -f "$MATURE_FACTORS" ]; then
  echo "MATURE_FACTORS does not exist: $MATURE_FACTORS" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

latest_pred() {
  python - <<'PY'
from pathlib import Path
paths = list(Path("mlruns").glob("*/*/artifacts/pred.pkl"))
if not paths:
    raise SystemExit("No pred.pkl found under mlruns/*/*/artifacts")
print(max(paths, key=lambda p: p.stat().st_mtime))
PY
}

echo "==> AsOfGuard: research windows"
python -m src.qlib_adapter.asof_guard \
  --train-end "$TRAIN_END" \
  --valid-end "$VALID_END" \
  --test-start "$TEST_START" \
  --postprocess-data-end "$DATA_END" \
  --output "$OUTPUT_ROOT/asof_guard_research.json"

if [ "$RUN_ALPHA158_SELECT" = "1" ]; then
  echo "==> Select Alpha158 TopK features for current train/valid window"
  python -m src.qlib_adapter.select_alpha158_features \
    --provider-uri "$PROVIDER_URI" \
    --market "$MARKET" \
    --data-start "$DATA_START" \
    --data-end "$VALID_END" \
    --train-start "$TRAIN_START" \
    --train-end "$TRAIN_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --top-k "$ALPHA158_TOP_K" \
    --n-jobs "$N_JOBS" \
    --output-dir "$ALPHA158_DIR"
fi

echo "==> Generate Fusion GRU workflow with mature factors as model features"
python -m src.qlib_adapter.generate_mined_fusion_workflow \
  --encoder gru \
  --mined-factors "$MATURE_FACTORS" \
  --mined-top-k "$MATURE_TOP_K" \
  --mined-prefix "$MINED_PREFIX" \
  --alpha-features-file "$ALPHA158_FEATURES_FILE" \
  --provider-uri "$PROVIDER_URI" \
  --market "$MARKET" \
  --benchmark "$BENCHMARK" \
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
  --prefetch-factor "$PREFETCH_FACTOR" \
  --gpu "$GPU" \
  --topk "$TOPK" \
  --n-drop "$N_DROP" \
  --output "$WORKFLOW"

python - <<PY
import yaml
from pathlib import Path

workflow = Path("$WORKFLOW")
config = yaml.safe_load(workflow.read_text(encoding="utf-8"))
model = config["task"]["model"]["kwargs"]
handler = config["task"]["dataset"]["kwargs"]["handler"]["kwargs"]
print(
    "==> Workflow sanity: "
    f"seq_feature_dim={model['seq_feature_dim']} "
    f"static_feature_dim={model['static_feature_dim']} "
    f"mature_top_k={handler['mined_top_k']}"
)
PY

if [ "$RUN_QRUN" = "1" ]; then
  echo "==> qrun Fusion GRU with mature feature set"
  python -m src.qlib_adapter.asof_guard \
    --workflow-path "$WORKFLOW" \
    --train-end "$TRAIN_END" \
    --valid-end "$VALID_END" \
    --test-start "$TEST_START" \
    --output "$OUTPUT_ROOT/asof_guard_workflow.json"
  qrun "$WORKFLOW"
  PRED=$(latest_pred)
else
  PRED=${PRED:-}
  if [ -z "$PRED" ]; then
    echo "RUN_QRUN=0 requires PRED=/path/to/pred.pkl" >&2
    exit 1
  fi
fi

echo "==> Using pred: $PRED"

if [ "$RUN_BACKTEST" = "1" ]; then
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$PRED" \
    --output-dir "$OUTPUT_ROOT/backtests/topk${TOPK}_drop${N_DROP}" \
    --start "$TEST_START" \
    --end "$BACKTEST_END" \
    --benchmark "$BENCHMARK" \
    --account "$ACCOUNT" \
    --strategy topk_dropout \
    --topk "$TOPK" \
    --n-drop "$N_DROP" \
    --neutralize none \
    --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"

  python -m src.qlib_adapter.summarize_backtest_matrix \
    --root "$OUTPUT_ROOT/backtests" \
    --n-jobs "$DIAGNOSTICS_N_JOBS"
fi

echo "Done. Results are under: $OUTPUT_ROOT"
