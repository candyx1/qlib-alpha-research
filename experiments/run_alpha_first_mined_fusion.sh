#!/usr/bin/env bash
set -euo pipefail

# Alpha-first end-to-end experiment:
#   genetic factor mining -> postprocess factors -> train larger mined fusion GRU
#   -> compare naked top-k equal weight vs SectorSelector + top-k equal weight.
#
# The post-pred portfolio stage deliberately disables neutralization, risk model,
# dynamic parameter model, and optimizer penalties. It answers one clean question:
#   does SectorSelector improve a pure alpha top-k equal-weight policy?

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
BENCHMARK=${BENCHMARK:-SH000300}
MARKET=${MARKET:-a_stock}

RUN_MINING=${RUN_MINING:-1}
RUN_POSTPROCESS=${RUN_POSTPROCESS:-1}
RUN_ALPHA158_SELECT=${RUN_ALPHA158_SELECT:-1}
RUN_QRUN=${RUN_QRUN:-1}
PARALLEL_BACKTEST=${PARALLEL_BACKTEST:-1}

N_JOBS=${N_JOBS:-8}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-8}
GPU=${GPU:-0}

GENETIC_START=${GENETIC_START:-2020-01-01}
GENETIC_END=${GENETIC_END:-2024-12-31}
POPULATION=${POPULATION:-80}
GENERATIONS=${GENERATIONS:-12}
ELITE_SIZE=${ELITE_SIZE:-10}
MAX_DEPTH=${MAX_DEPTH:-4}
GENETIC_TOP_K=${GENETIC_TOP_K:-300}
GENETIC_OUTPUT=${GENETIC_OUTPUT:-outputs/factors/genetic_factors.csv}
GENETIC_TOP_OUTPUT=${GENETIC_TOP_OUTPUT:-outputs/factors/genetic_top_expressions.json}

POSTPROCESS_DIR=${POSTPROCESS_DIR:-outputs/factors/genetic_postprocess}
SELECT_TOP_K=${SELECT_TOP_K:-40}
MAX_ABS_CORR=${MAX_ABS_CORR:-0.70}
ALPHA158_DIR=${ALPHA158_DIR:-outputs/factors/alpha158_selection}
ALPHA158_TOP_K=${ALPHA158_TOP_K:-60}
ALPHA158_FEATURES_FILE=${ALPHA158_FEATURES_FILE:-$ALPHA158_DIR/selected_alpha158_features.json}

MINED_FACTORS=${MINED_FACTORS:-$POSTPROCESS_DIR/selected_expressions.json}
WORKFLOW=${WORKFLOW:-outputs/qlib_workflows/workflow_config_alpha_first_mined_fusion_gru.yaml}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/alpha_first_mined_fusion}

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
PREFETCH_FACTOR=${PREFETCH_FACTOR:-2}
OPTIMIZER=${OPTIMIZER:-adamw}
MINED_TOP_K=${MINED_TOP_K:-40}
INIT_CHECKPOINT=${INIT_CHECKPOINT:-}
FINETUNE_MODE=${FINETUNE_MODE:-all}

TOPK=${TOPK:-20}
RISK_DEGREE=${RISK_DEGREE:-1.0}
TOP_SECTORS=${TOP_SECTORS:-5}
SECTOR_MIN_SIZE=${SECTOR_MIN_SIZE:-20}
SECTOR_MIN_KEEP_STOCKS=${SECTOR_MIN_KEEP_STOCKS:-80}
SECTOR_MAX_KEEP_STOCKS=${SECTOR_MAX_KEEP_STOCKS:-300}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "==> AsOfGuard: research windows"
python -m src.qlib_adapter.asof_guard \
  --train-end "$TRAIN_END" \
  --valid-end "$VALID_END" \
  --test-start "$TEST_START" \
  --mining-start "$GENETIC_START" \
  --mining-end "$GENETIC_END" \
  --postprocess-data-end "$DATA_END" \
  --output "$OUTPUT_ROOT/asof_guard_research.json"

latest_pred() {
  python - <<'PY'
from pathlib import Path
paths = list(Path("mlruns").glob("*/*/artifacts/pred.pkl"))
if not paths:
    raise SystemExit("No pred.pkl found under mlruns/*/*/artifacts")
print(max(paths, key=lambda p: p.stat().st_mtime))
PY
}

run_backtest() {
  local name="$1"
  shift
  echo "==> Backtest $name"
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$PRED" \
    --output-dir "$OUTPUT_ROOT/$name" \
    --start "$TEST_START" \
    --end "$BACKTEST_END" \
    --benchmark "$BENCHMARK" \
    --strategy topk_equal \
    --topk "$TOPK" \
    --risk-degree "$RISK_DEGREE" \
    --neutralize none \
    --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS" \
    "$@"
}

if [ "$RUN_MINING" = "1" ]; then
  echo "==> Genetic factor mining"
  python -m src.factor_mining.genetic \
    --config config.yaml \
    --start "$GENETIC_START" \
    --end "$GENETIC_END" \
    --population "$POPULATION" \
    --generations "$GENERATIONS" \
    --elite-size "$ELITE_SIZE" \
    --max-depth "$MAX_DEPTH" \
    --top-k "$GENETIC_TOP_K" \
    --n-jobs "$N_JOBS" \
    --output "$GENETIC_OUTPUT" \
    --top-output "$GENETIC_TOP_OUTPUT"
fi

if [ "$RUN_POSTPROCESS" = "1" ]; then
  echo "==> Genetic factor postprocess"
  python -m src.factor_mining.postprocess_genetic \
    --config config.yaml \
    --candidates "$GENETIC_TOP_OUTPUT" \
    --data-start "$DATA_START" \
    --data-end "$DATA_END" \
    --train-start "$TRAIN_START" \
    --train-end "$TRAIN_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --test-start "$TEST_START" \
    --test-end "$DATA_END" \
    --candidate-top-k "$GENETIC_TOP_K" \
    --select-top-k "$SELECT_TOP_K" \
    --max-abs-corr "$MAX_ABS_CORR" \
    --n-jobs "$N_JOBS" \
    --output-dir "$POSTPROCESS_DIR"
fi

if [ ! -f "$MINED_FACTORS" ]; then
  echo "MINED_FACTORS does not exist: $MINED_FACTORS" >&2
  exit 1
fi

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

echo "==> Generate larger mined fusion GRU workflow"
INIT_ARGS=()
if [ -n "$INIT_CHECKPOINT" ]; then
  INIT_ARGS=(--init-checkpoint "$INIT_CHECKPOINT")
fi
python -m src.qlib_adapter.generate_mined_fusion_workflow \
  --encoder gru \
  --mined-factors "$MINED_FACTORS" \
  --mined-top-k "$MINED_TOP_K" \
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
  --output "$WORKFLOW" \
  "${INIT_ARGS[@]}" \
  --finetune-mode "$FINETUNE_MODE"

python - <<PY
import yaml
from pathlib import Path

workflow = Path("$WORKFLOW")
expected = int("$ALPHA158_TOP_K")
config = yaml.safe_load(workflow.read_text(encoding="utf-8"))
actual = int(config["task"]["model"]["kwargs"]["seq_feature_dim"])
alpha_features = config["task"]["dataset"]["kwargs"]["handler"]["kwargs"]["alpha_features"]
if actual != len(alpha_features):
    raise SystemExit(f"seq_feature_dim={actual} but alpha_features has {len(alpha_features)} entries in {workflow}")
if actual != expected:
    raise SystemExit(
        f"Alpha158 TopK mismatch: workflow seq_feature_dim={actual}, expected ALPHA158_TOP_K={expected}. "
        f"Delete/regenerate {workflow} and make sure selected_alpha158_features.json exists."
    )
print(f"==> Workflow sanity: seq_feature_dim={actual}, static_feature_dim={config['task']['model']['kwargs']['static_feature_dim']}")
PY

if [ "$RUN_QRUN" = "1" ]; then
  echo "==> qrun larger mined fusion GRU"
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

python -m src.qlib_adapter.asof_guard \
  --pred-path "$PRED" \
  --backtest-start "$TEST_START" \
  --backtest-end "$BACKTEST_END" \
  --test-start "$TEST_START" \
  --output "$OUTPUT_ROOT/asof_guard_pred.json"

mkdir -p "$OUTPUT_ROOT"
if [ "$PARALLEL_BACKTEST" = "1" ]; then
  run_backtest "topk_equal_bare" &
  run_backtest "topk_equal_selector" \
    --sector-filter \
    --top-sectors "$TOP_SECTORS" \
    --sector-min-size "$SECTOR_MIN_SIZE" \
    --sector-min-keep-stocks "$SECTOR_MIN_KEEP_STOCKS" \
    --sector-max-keep-stocks "$SECTOR_MAX_KEEP_STOCKS" &
  wait
else
  run_backtest "topk_equal_bare"
  run_backtest "topk_equal_selector" \
    --sector-filter \
    --top-sectors "$TOP_SECTORS" \
    --sector-min-size "$SECTOR_MIN_SIZE" \
    --sector-min-keep-stocks "$SECTOR_MIN_KEEP_STOCKS" \
    --sector-max-keep-stocks "$SECTOR_MAX_KEEP_STOCKS"
fi

python -m src.qlib_adapter.summarize_backtest_matrix --root "$OUTPUT_ROOT" --n-jobs "$DIAGNOSTICS_N_JOBS"
echo "Done. Results are under: $OUTPUT_ROOT"
