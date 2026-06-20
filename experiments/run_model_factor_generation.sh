#!/usr/bin/env bash
set -euo pipefail

# Train a lightweight AST production generator from existing high-quality factor
# formulas, preference-weight it with validation/postprocess metrics, then feed
# the generated formulas into the existing factor evaluator/library selector.

PROVIDER_CONFIG=${PROVIDER_CONFIG:-config.yaml}

DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}
TRAIN_END=${TRAIN_END:-2023-12-31}
VALID_START=${VALID_START:-2024-01-01}
VALID_END=${VALID_END:-2024-12-31}
TEST_START=${TEST_START:-2025-01-01}

N_JOBS=${N_JOBS:-8}
SEED_EXPRESSIONS=${SEED_EXPRESSIONS:-outputs/factors/genetic_postprocess/selected_expressions.json}
FEEDBACK_CSV=${FEEDBACK_CSV:-outputs/factors/genetic_postprocess/filtered_factors.csv}

MODEL_FACTOR_DIR=${MODEL_FACTOR_DIR:-outputs/factors/model_generator}
MODEL_GENERATED_CSV=${MODEL_GENERATED_CSV:-$MODEL_FACTOR_DIR/model_generated_factors.csv}
MODEL_GENERATED_JSON=${MODEL_GENERATED_JSON:-$MODEL_FACTOR_DIR/model_generated_expressions.json}
POSTPROCESS_DIR=${POSTPROCESS_DIR:-$MODEL_FACTOR_DIR/postprocess}

NUM_SAMPLES=${NUM_SAMPLES:-800}
MAX_DEPTH=${MAX_DEPTH:-4}
MAX_COMPLEXITY=${MAX_COMPLEXITY:-24}
TEMPERATURE=${TEMPERATURE:-0.85}
SELECT_TOP_K=${SELECT_TOP_K:-40}
MAX_ABS_CORR=${MAX_ABS_CORR:-0.70}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Model factor generator: SFT + preference-weighted sampling"
python -m src.factor_mining.model_generator \
  --seed-expressions "$SEED_EXPRESSIONS" \
  --feedback-csv "$FEEDBACK_CSV" \
  --num-samples "$NUM_SAMPLES" \
  --max-depth "$MAX_DEPTH" \
  --max-complexity "$MAX_COMPLEXITY" \
  --temperature "$TEMPERATURE" \
  --output "$MODEL_GENERATED_CSV" \
  --top-output "$MODEL_GENERATED_JSON"

echo "==> Evaluate and decorrelate model-generated factors"
python -m src.factor_mining.postprocess_genetic \
  --config "$PROVIDER_CONFIG" \
  --candidates "$MODEL_GENERATED_JSON" \
  --data-start "$DATA_START" \
  --data-end "$DATA_END" \
  --train-start "$TRAIN_START" \
  --train-end "$TRAIN_END" \
  --valid-start "$VALID_START" \
  --valid-end "$VALID_END" \
  --test-start "$TEST_START" \
  --test-end "$DATA_END" \
  --candidate-top-k "$NUM_SAMPLES" \
  --select-top-k "$SELECT_TOP_K" \
  --max-abs-corr "$MAX_ABS_CORR" \
  --n-jobs "$N_JOBS" \
  --output-dir "$POSTPROCESS_DIR"

echo "==> Done"
echo "Use MINED_FACTORS=$POSTPROCESS_DIR/selected_expressions.json with run_alpha_first_mined_fusion.sh"
