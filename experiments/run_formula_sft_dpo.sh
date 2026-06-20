#!/usr/bin/env bash
set -euo pipefail

# Formula generator training pipeline:
#   evaluated factors -> SFT dataset -> SFT checkpoint
#   evaluated factors -> preference pairs -> DPO checkpoint
#   DPO/SFT checkpoint -> generated formula candidates.

EVALUATED=${EVALUATED:-outputs/mature_factor_framework/evaluator/evaluated_factors.csv}
FILTERED=${FILTERED:-outputs/mature_factor_framework/evaluator/filtered_factors.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/formula_generator}
GENERATOR_BACKEND=${GENERATOR_BACKEND:-hf}
HF_MODEL=${HF_MODEL:-distilgpt2}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-0}
USE_LORA=${USE_LORA:-0}
LOAD_IN_4BIT=${LOAD_IN_4BIT:-0}
LOAD_IN_8BIT=${LOAD_IN_8BIT:-0}
DEVICE_MAP=${DEVICE_MAP:-auto}
BNB_4BIT_COMPUTE_DTYPE=${BNB_4BIT_COMPUTE_DTYPE:-bfloat16}
BNB_4BIT_QUANT_TYPE=${BNB_4BIT_QUANT_TYPE:-nf4}
BNB_4BIT_USE_DOUBLE_QUANT=${BNB_4BIT_USE_DOUBLE_QUANT:-1}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}

RUN_BUILD_SFT=${RUN_BUILD_SFT:-1}
RUN_TRAIN_SFT=${RUN_TRAIN_SFT:-1}
RUN_BUILD_PREF=${RUN_BUILD_PREF:-1}
RUN_TRAIN_DPO=${RUN_TRAIN_DPO:-1}
RUN_SAMPLE=${RUN_SAMPLE:-1}

N_JOBS=${N_JOBS:-4}
DEVICE=${DEVICE:-auto}
CUDA_VISIBLE_DEVICES_VALUE=${CUDA_VISIBLE_DEVICES_VALUE:-}

SFT_TOP_K=${SFT_TOP_K:-5000}
SFT_EPOCHS=${SFT_EPOCHS:-3}
DPO_EPOCHS=${DPO_EPOCHS:-2}
BATCH_SIZE=${BATCH_SIZE:-8}
LR=${LR:-0.00005}
DPO_LR=${DPO_LR:-0.00002}
BETA=${BETA:-0.1}
MAX_LEN=${MAX_LEN:-192}
D_MODEL=${D_MODEL:-192}
NHEAD=${NHEAD:-6}
NUM_LAYERS=${NUM_LAYERS:-4}

PAIRS_PER_CATEGORY=${PAIRS_PER_CATEGORY:-2000}
MIN_REWARD_GAP=${MIN_REWARD_GAP:-0.5}

SAMPLE_CHECKPOINT=${SAMPLE_CHECKPOINT:-}
NUM_SAMPLES=${NUM_SAMPLES:-2000}
SAMPLE_WORKERS=${SAMPLE_WORKERS:-1}
SAMPLE_BATCH_SIZE=${SAMPLE_BATCH_SIZE:-1}
SAMPLE_PROGRESS_EVERY=${SAMPLE_PROGRESS_EVERY:-25}
SAMPLE_DEBUG_INVALID=${SAMPLE_DEBUG_INVALID:-3}
SAMPLE_MAX_NEW_TOKENS=${SAMPLE_MAX_NEW_TOKENS:-96}
SAMPLE_PROMPT_MODE=${SAMPLE_PROMPT_MODE:-raw}
SAMPLE_REPETITION_PENALTY=${SAMPLE_REPETITION_PENALTY:-1.15}
SAMPLE_NO_REPEAT_NGRAM_SIZE=${SAMPLE_NO_REPEAT_NGRAM_SIZE:-4}
TEMPERATURE=${TEMPERATURE:-0.9}
SAMPLE_TOP_K=${SAMPLE_TOP_K:-20}
SAMPLE_TOP_P=${SAMPLE_TOP_P:-0.95}
SAMPLE_PROMPTS=${SAMPLE_PROMPTS:-}

SFT_DATA_DIR="$OUTPUT_ROOT/sft_data"
PREF_DATA_DIR="$OUTPUT_ROOT/pref_data"
CKPT_DIR="$OUTPUT_ROOT/checkpoints"
SAMPLE_DIR="$OUTPUT_ROOT/samples"
TRUST_ARGS=()
if [ "$TRUST_REMOTE_CODE" = "1" ]; then
  TRUST_ARGS=(--trust-remote-code)
fi
PEFT_ARGS=()
QUANT_ARGS=()
if [ "$USE_LORA" = "1" ]; then
  PEFT_ARGS+=(--use-lora --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lora-dropout "$LORA_DROPOUT" --lora-target-modules "$LORA_TARGET_MODULES")
fi
if [ "$LOAD_IN_4BIT" = "1" ]; then
  PEFT_ARGS+=(--load-in-4bit)
  QUANT_ARGS+=(--load-in-4bit)
fi
if [ "$LOAD_IN_8BIT" = "1" ]; then
  PEFT_ARGS+=(--load-in-8bit)
  QUANT_ARGS+=(--load-in-8bit)
fi
if [ "$BNB_4BIT_USE_DOUBLE_QUANT" = "1" ]; then
  PEFT_ARGS+=(--bnb-4bit-use-double-quant)
  QUANT_ARGS+=(--bnb-4bit-use-double-quant)
fi
PEFT_ARGS+=(--device-map "$DEVICE_MAP" --bnb-4bit-compute-dtype "$BNB_4BIT_COMPUTE_DTYPE" --bnb-4bit-quant-type "$BNB_4BIT_QUANT_TYPE")
QUANT_ARGS+=(--device-map "$DEVICE_MAP" --bnb-4bit-compute-dtype "$BNB_4BIT_COMPUTE_DTYPE" --bnb-4bit-quant-type "$BNB_4BIT_QUANT_TYPE")

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [ -n "$CUDA_VISIBLE_DEVICES_VALUE" ]; then
  export CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES_VALUE"
fi
mkdir -p "$OUTPUT_ROOT"

if [ "$RUN_BUILD_SFT" = "1" ]; then
  echo "==> Build SFT dataset"
  python -m src.factor_mining.build_sft_dataset \
    --input "$FILTERED" \
    --top-k "$SFT_TOP_K" \
    --output-dir "$SFT_DATA_DIR"
fi

if [ "$RUN_TRAIN_SFT" = "1" ]; then
  echo "==> Train SFT formula generator"
  if [ "$GENERATOR_BACKEND" = "hf" ]; then
    python -m src.factor_mining.train_hf_formula_generator \
      --mode sft \
      --model-name-or-path "$HF_MODEL" \
      --sft-data "$SFT_DATA_DIR/sft.jsonl" \
      --output-dir "$CKPT_DIR/hf_sft" \
      --epochs "$SFT_EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --lr "$LR" \
      --max-len "$MAX_LEN" \
      --n-jobs "$N_JOBS" \
      --device "$DEVICE" \
      "${PEFT_ARGS[@]}" \
      "${TRUST_ARGS[@]}"
  else
    python -m src.factor_mining.train_formula_generator \
      --mode sft \
      --sft-data "$SFT_DATA_DIR/sft.jsonl" \
      --tokenizer "$SFT_DATA_DIR/tokenizer.json" \
      --output-dir "$CKPT_DIR/sft" \
      --epochs "$SFT_EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --lr "$LR" \
      --max-len "$MAX_LEN" \
      --d-model "$D_MODEL" \
      --nhead "$NHEAD" \
      --num-layers "$NUM_LAYERS" \
      --n-jobs "$N_JOBS" \
      --device "$DEVICE"
  fi
fi

if [ "$RUN_BUILD_PREF" = "1" ]; then
  echo "==> Build preference dataset"
  python -m src.factor_mining.build_preference_dataset \
    --input "$EVALUATED" \
    --pairs-per-category "$PAIRS_PER_CATEGORY" \
    --min-reward-gap "$MIN_REWARD_GAP" \
    --output-dir "$PREF_DATA_DIR"
fi

if [ "$RUN_TRAIN_DPO" = "1" ]; then
  echo "==> Train DPO formula generator"
  if [ "$GENERATOR_BACKEND" = "hf" ]; then
    python -m src.factor_mining.train_hf_formula_generator \
      --mode dpo \
      --model-name-or-path "$HF_MODEL" \
      --init-adapter "$CKPT_DIR/hf_sft/sft_best" \
      --reference-adapter "$CKPT_DIR/hf_sft/sft_best" \
      --preference-data "$PREF_DATA_DIR/preference.jsonl" \
      --output-dir "$CKPT_DIR/hf_dpo" \
      --epochs "$DPO_EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --lr "$DPO_LR" \
      --max-len "$MAX_LEN" \
      --beta "$BETA" \
      --n-jobs "$N_JOBS" \
      --device "$DEVICE" \
      "${PEFT_ARGS[@]}" \
      "${TRUST_ARGS[@]}"
  else
    python -m src.factor_mining.train_formula_generator \
      --mode dpo \
      --preference-data "$PREF_DATA_DIR/preference.jsonl" \
      --init-checkpoint "$CKPT_DIR/sft/sft_best.pt" \
      --reference-checkpoint "$CKPT_DIR/sft/sft_best.pt" \
      --output-dir "$CKPT_DIR/dpo" \
      --epochs "$DPO_EPOCHS" \
      --batch-size "$BATCH_SIZE" \
      --lr "$DPO_LR" \
      --max-len "$MAX_LEN" \
      --beta "$BETA" \
      --n-jobs "$N_JOBS" \
      --device "$DEVICE"
  fi
fi

if [ "$RUN_SAMPLE" = "1" ]; then
  if [ -z "$SAMPLE_CHECKPOINT" ]; then
    if [ "$GENERATOR_BACKEND" = "hf" ]; then
      if [ "$RUN_TRAIN_DPO" = "1" ] || [ -d "$CKPT_DIR/hf_dpo/dpo_best" ]; then
        SAMPLE_CHECKPOINT="$CKPT_DIR/hf_dpo/dpo_best"
      else
        SAMPLE_CHECKPOINT="$CKPT_DIR/hf_sft/sft_best"
      fi
    elif [ "$RUN_TRAIN_DPO" = "1" ] || [ -f "$CKPT_DIR/dpo/dpo_best.pt" ]; then
      SAMPLE_CHECKPOINT="$CKPT_DIR/dpo/dpo_best.pt"
    else
      SAMPLE_CHECKPOINT="$CKPT_DIR/sft/sft_best.pt"
    fi
  fi
  echo "==> Sample generated formulas from $SAMPLE_CHECKPOINT"
  if [ "$GENERATOR_BACKEND" = "hf" ]; then
    if [ "$SAMPLE_WORKERS" -gt 1 ]; then
      mkdir -p "$SAMPLE_DIR/parts"
      IFS=',' read -r -a SAMPLE_DEVICES <<< "$CUDA_VISIBLE_DEVICES_VALUE"
      PIDS=()
      PART_CSVS=()
      SAMPLE_PROMPT_ARGS=()
      if [ -n "$SAMPLE_PROMPTS" ]; then
        SAMPLE_PROMPT_ARGS=(--prompts "$SAMPLE_PROMPTS")
      fi
      for ((i=0; i<SAMPLE_WORKERS; i++)); do
        PART_SAMPLES=$((NUM_SAMPLES / SAMPLE_WORKERS))
        if [ "$i" -lt $((NUM_SAMPLES % SAMPLE_WORKERS)) ]; then
          PART_SAMPLES=$((PART_SAMPLES + 1))
        fi
        PART_CSV="$SAMPLE_DIR/parts/generated_candidates_part_${i}.csv"
        PART_JSON="$SAMPLE_DIR/parts/generated_candidates_part_${i}.json"
        PART_CSVS+=("$PART_CSV")
        (
          if [ "${#SAMPLE_DEVICES[@]}" -gt 0 ] && [ -n "${SAMPLE_DEVICES[$((i % ${#SAMPLE_DEVICES[@]}))]}" ]; then
            export CUDA_VISIBLE_DEVICES="${SAMPLE_DEVICES[$((i % ${#SAMPLE_DEVICES[@]}))]}"
          fi
          python -m src.factor_mining.sample_hf_formula_generator \
            --model-name-or-path "$HF_MODEL" \
            --adapter "$SAMPLE_CHECKPOINT" \
            --num-samples "$PART_SAMPLES" \
            --sample-batch-size "$SAMPLE_BATCH_SIZE" \
            --max-new-tokens "$SAMPLE_MAX_NEW_TOKENS" \
            --progress-every "$SAMPLE_PROGRESS_EVERY" \
            --debug-invalid-samples "$SAMPLE_DEBUG_INVALID" \
            --worker-name "sample_worker_${i}" \
            --prompt-mode "$SAMPLE_PROMPT_MODE" \
            --seed "$((42 + i * 9973))" \
            --temperature "$TEMPERATURE" \
            --top-k "$SAMPLE_TOP_K" \
            --top-p "$SAMPLE_TOP_P" \
            --repetition-penalty "$SAMPLE_REPETITION_PENALTY" \
            --no-repeat-ngram-size "$SAMPLE_NO_REPEAT_NGRAM_SIZE" \
            --output "$PART_CSV" \
            --top-output "$PART_JSON" \
            --device "$DEVICE" \
            "${SAMPLE_PROMPT_ARGS[@]}" \
            "${QUANT_ARGS[@]}" \
            "${TRUST_ARGS[@]}"
        ) &
        PIDS+=("$!")
      done
      for PID in "${PIDS[@]}"; do
        wait "$PID"
      done
      python -m src.factor_mining.merge_formula_candidates \
        --inputs "${PART_CSVS[@]}" \
        --output "$SAMPLE_DIR/generated_candidates.csv" \
        --top-output "$SAMPLE_DIR/generated_candidates.json" \
        --limit "$NUM_SAMPLES"
    else
      SAMPLE_PROMPT_ARGS=()
      if [ -n "$SAMPLE_PROMPTS" ]; then
        SAMPLE_PROMPT_ARGS=(--prompts "$SAMPLE_PROMPTS")
      fi
      python -m src.factor_mining.sample_hf_formula_generator \
        --model-name-or-path "$HF_MODEL" \
        --adapter "$SAMPLE_CHECKPOINT" \
        --num-samples "$NUM_SAMPLES" \
        --sample-batch-size "$SAMPLE_BATCH_SIZE" \
        --max-new-tokens "$SAMPLE_MAX_NEW_TOKENS" \
        --progress-every "$SAMPLE_PROGRESS_EVERY" \
        --debug-invalid-samples "$SAMPLE_DEBUG_INVALID" \
        --prompt-mode "$SAMPLE_PROMPT_MODE" \
        --temperature "$TEMPERATURE" \
        --top-k "$SAMPLE_TOP_K" \
        --top-p "$SAMPLE_TOP_P" \
        --repetition-penalty "$SAMPLE_REPETITION_PENALTY" \
        --no-repeat-ngram-size "$SAMPLE_NO_REPEAT_NGRAM_SIZE" \
        --output "$SAMPLE_DIR/generated_candidates.csv" \
        --top-output "$SAMPLE_DIR/generated_candidates.json" \
        --device "$DEVICE" \
        "${SAMPLE_PROMPT_ARGS[@]}" \
        "${QUANT_ARGS[@]}" \
        "${TRUST_ARGS[@]}"
    fi
  else
    python -m src.factor_mining.sample_formula_generator \
      --checkpoint "$SAMPLE_CHECKPOINT" \
      --num-samples "$NUM_SAMPLES" \
      --temperature "$TEMPERATURE" \
      --top-k "$SAMPLE_TOP_K" \
      --output "$SAMPLE_DIR/generated_candidates.csv" \
      --top-output "$SAMPLE_DIR/generated_candidates.json" \
      --device "$DEVICE"
  fi
fi

echo "Done. Generated candidates, if sampled, are under: $SAMPLE_DIR"
