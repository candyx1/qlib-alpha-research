#!/usr/bin/env bash
set -euo pipefail

# Run the remaining report-oriented experiments:
# 1) Alpha158 standard baselines that are still missing: MLP / LSTM
# 2) Optional historical fusion encoder comparison, disabled by default
# 3) Optional rebalance-intensity sweep from an existing prediction file
# Optional: exploratory tabular-Q rebalance policy

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/report_missing_experiments_${STAMP}}
PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
GPU=${GPU:-0}

RUN_ALPHA158=${RUN_ALPHA158:-1}
RUN_FUSION_ENCODER=${RUN_FUSION_ENCODER:-0}
RUN_REBALANCE_SWEEP=${RUN_REBALANCE_SWEEP:-0}
RUN_RL_EXPLORATORY=${RUN_RL_EXPLORATORY:-0}
ALPHA158_MODELS=${ALPHA158_MODELS:-"mlp lstm"}
ALPHA158_PARALLEL=${ALPHA158_PARALLEL:-0}
ALPHA158_GPUS=${ALPHA158_GPUS:-"$GPU"}
ALPHA158_N_JOBS=${ALPHA158_N_JOBS:-18}

TEST_START=${TEST_START:-2025-01-01}
BACKTEST_END=${BACKTEST_END:-2026-05-21}
BENCHMARK=${BENCHMARK:-SH000300}
ACCOUNT=${ACCOUNT:-1000000}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUTPUT_ROOT"

require_file() {
  local path=$1
  local hint=$2
  if [ ! -e "$path" ]; then
    echo "Missing: $path" >&2
    echo "$hint" >&2
    exit 1
  fi
}

require_command() {
  local cmd=$1
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing command: $cmd" >&2
    exit 1
  fi
}

latest_pred() {
  python - "$1" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
paths = list(root.glob("*/*/artifacts/pred.pkl"))
if not paths:
    raise SystemExit(f"No pred.pkl found under {root}")
print(max(paths, key=lambda p: p.stat().st_mtime))
PY
}

latest_artifact_dir() {
  dirname "$(latest_pred "${1:-mlruns}")"
}

latest_artifact_dir_since() {
  local root=${1:-mlruns}
  local since_epoch=$2
  python - "$root" "$since_epoch" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
since = float(sys.argv[2])
paths = [p for p in root.glob("*/*/artifacts/pred.pkl") if p.stat().st_mtime >= since]
if not paths:
    raise SystemExit(f"No pred.pkl modified after {since} under {root}")
print(max(paths, key=lambda p: p.stat().st_mtime).parent)
PY
}

copy_and_analyze_artifacts() {
  local name=$1
  local artifact_dir=$2
  local out_dir=$3

  if [ -z "$artifact_dir" ] || [ "$artifact_dir" = "." ] || [ ! -d "$artifact_dir" ]; then
    echo "Invalid artifact_dir for $name: ${artifact_dir:-<empty>}" >&2
    return 1
  fi
  if [ "$(cd "$artifact_dir" && pwd)" = "$(cd "$out_dir" 2>/dev/null && pwd 2>/dev/null || echo __missing__)" ]; then
    echo "Refuse to copy artifact directory into itself: $artifact_dir" >&2
    return 1
  fi

  mkdir -p "$out_dir"
  mkdir -p "$out_dir/artifacts"
  echo "==> Collect artifacts for $name: $artifact_dir"
  cp -a "$artifact_dir/." "$out_dir/artifacts/"

  local bt_dir
  bt_dir=$(find "$artifact_dir" -type f -name port_analysis_1day.pkl -printf '%h\n' | head -n 1 || true)
  if [ -n "$bt_dir" ] && [ -f "$bt_dir/report_normal_1day.pkl" ]; then
    cp -a "$bt_dir/." "$out_dir/"
    python -m src.qlib_adapter.analyze_backtest \
      --bt-dir "$out_dir" \
      --run-artifacts "$artifact_dir" \
      --output-dir "$out_dir/analysis" || true
  else
    echo "WARN: no complete portfolio analysis found for $name under $artifact_dir" >&2
  fi
}

resolve_mined_factors() {
  if [ "${MINED_FACTORS:-}" != "" ]; then
    require_file "$MINED_FACTORS" "Set MINED_FACTORS to a valid selected_expressions.json."
    echo "$MINED_FACTORS"
    return
  fi

  local candidates=(
    outputs/factors/genetic_postprocess/selected_expressions.json
    outputs/from_scratch_mature_framework_20260530_130815/library/selected_expressions.json
    outputs/from_scratch_formula_generator_20260530_130815/library/selected_expressions.json
    outputs_remote_report_subset/factors/genetic_postprocess/selected_expressions.json
  )
  for candidate in "${candidates[@]}"; do
    if [ -f "$candidate" ]; then
      echo "$candidate"
      return
    fi
  done

  echo "No selected_expressions.json found. Set MINED_FACTORS=/path/to/selected_expressions.json." >&2
  exit 1
}

summarize_strategy_root() {
  local root=$1
  for model_dir in "$root"/*; do
    [ -d "$model_dir" ] || continue
    python -m src.qlib_adapter.compare_strategy_results \
      --root "$model_dir" \
      --output-dir "$model_dir/_compare" || true
  done
}

run_alpha158_baselines() {
  require_command qrun
  require_file "$PROVIDER_URI" "Run the Qlib data preparation first, or set PROVIDER_URI."

  local baseline_root="$OUTPUT_ROOT/alpha158_baselines"
  mkdir -p "$baseline_root"

  declare -A workflows=(
    [mlp]=src/qlib_adapter/workflow_config_mlp.yaml
    [gru]=src/qlib_adapter/workflow_config_gru.yaml
    [lstm]=src/qlib_adapter/workflow_config_lstm.yaml
  )

  run_one_alpha158() {
    local name=$1
    local model_gpu=$2
    case "$name" in
      mlp|gru|lstm) ;;
      *)
        echo "Unknown Alpha158 model: $name. Use any of: mlp gru lstm." >&2
        exit 1
        ;;
    esac
    local workflow=${workflows[$name]}
    require_file "$workflow" "Missing Alpha158 workflow."
    local run_workflow="$OUTPUT_ROOT/workflows/workflow_config_alpha158_${name}.yaml"
    local model_mlruns="$OUTPUT_ROOT/mlruns_alpha158_${name}"
    mkdir -p "$(dirname "$run_workflow")"
    mkdir -p "$model_mlruns"
    sed \
      -e "s/GPU: 0/GPU: ${model_gpu}/g" \
      -e "s/n_jobs: [0-9][0-9]*/n_jobs: ${ALPHA158_N_JOBS}/g" \
      "$workflow" > "$run_workflow"
    echo "==> Run Alpha158 baseline: $name on GPU $model_gpu"
    local start_epoch
    start_epoch=$(python - <<'PY'
import time
print(time.time())
PY
)
    MLFLOW_TRACKING_URI="file:$PWD/$model_mlruns" qrun "$run_workflow"
    local artifact_dir
    artifact_dir=$(latest_artifact_dir_since "$model_mlruns" "$start_epoch" 2>/dev/null || true)
    if [ -z "$artifact_dir" ]; then
      echo "WARN: no pred.pkl found under $model_mlruns; falling back to default mlruns." >&2
      artifact_dir=$(latest_artifact_dir_since mlruns "$start_epoch")
    fi
    copy_and_analyze_artifacts "alpha158_$name" "$artifact_dir" "$baseline_root/$name"
  }
  export -f latest_pred latest_artifact_dir latest_artifact_dir_since copy_and_analyze_artifacts 2>/dev/null || true

  if [ "$ALPHA158_PARALLEL" = "1" ]; then
    read -r -a gpu_list <<<"$ALPHA158_GPUS"
    if [ "${#gpu_list[@]}" -lt 2 ]; then
      echo "ALPHA158_PARALLEL=1 needs at least two GPU ids, e.g. ALPHA158_GPUS=\"0 1\"." >&2
      echo "Falling back to sequential mode on GPU $GPU." >&2
      for name in $ALPHA158_MODELS; do
        run_one_alpha158 "$name" "$GPU"
      done
    else
      pids=()
      names=()
      idx=0
      for name in $ALPHA158_MODELS; do
        model_gpu=${gpu_list[$((idx % ${#gpu_list[@]}))]}
        (
          run_one_alpha158 "$name" "$model_gpu"
        ) >"$baseline_root/${name}.log" 2>&1 &
        pids+=("$!")
        names+=("$name")
        idx=$((idx + 1))
      done

      failed=0
      for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then
          echo "==> Alpha158 ${names[$i]} done"
        else
          echo "==> Alpha158 ${names[$i]} failed. Log: $baseline_root/${names[$i]}.log" >&2
          tail -n 80 "$baseline_root/${names[$i]}.log" >&2 || true
          failed=1
        fi
      done
      if [ "$failed" != "0" ]; then
        exit 1
      fi
    fi
  else
    for name in $ALPHA158_MODELS; do
      run_one_alpha158 "$name" "$GPU"
    done
  fi

  python -m src.qlib_adapter.summarize_backtest_matrix \
    --root "$baseline_root" \
    --output "$baseline_root/summary.csv" || true
}

run_fusion_encoder_compare() {
  require_command qrun
  require_file "$PROVIDER_URI" "Run the Qlib data preparation first, or set PROVIDER_URI."

  local mined_factors
  mined_factors=$(resolve_mined_factors)
  local fusion_root="$OUTPUT_ROOT/fusion_encoder_compare"

  echo "==> Run Fusion encoder comparison with mined factors: $mined_factors"
  MODELS="${FUSION_MODELS:-fusion_gru}" \
  MINED_FACTORS="$mined_factors" \
  PROVIDER_URI="$PROVIDER_URI" \
  WORKFLOW_DIR="$OUTPUT_ROOT/workflows" \
  OUTPUT_ROOT="$fusion_root" \
  GPU="$GPU" \
  TOPK="${FUSION_TOPK:-20}" \
  N_DROP="${FUSION_N_DROP:-3}" \
  N_EPOCHS="${FUSION_N_EPOCHS:-30}" \
  HIDDEN_SIZE="${FUSION_HIDDEN_SIZE:-192}" \
  NUM_LAYERS="${FUSION_NUM_LAYERS:-3}" \
  BATCH_SIZE="${FUSION_BATCH_SIZE:-4096}" \
  N_JOBS="${FUSION_N_JOBS:-8}" \
  bash run_mined_fusion_full.sh

  summarize_strategy_root "$fusion_root"
}

choose_rebalance_pred() {
  if [ "${PRED_FOR_REBALANCE:-}" != "" ]; then
    require_file "$PRED_FOR_REBALANCE" "Set PRED_FOR_REBALANCE to an existing pred.pkl."
    echo "$PRED_FOR_REBALANCE"
    return
  fi

  local pred=""
  pred=$(find "$OUTPUT_ROOT/fusion_encoder_compare" -type f -path '*/artifacts/pred.pkl' 2>/dev/null | head -n 1 || true)
  if [ -z "$pred" ]; then
    pred=$(latest_pred mlruns 2>/dev/null || true)
  fi
  if [ -z "$pred" ]; then
    echo "No prediction file found. Set PRED_FOR_REBALANCE=/path/to/pred.pkl." >&2
    exit 1
  fi
  echo "$pred"
}

run_rebalance_sweep() {
  require_file "$PROVIDER_URI" "Run the Qlib data preparation first, or set PROVIDER_URI."

  local pred
  pred=$(choose_rebalance_pred)
  local sweep_root="$OUTPUT_ROOT/rebalance_intensity_sweep"
  mkdir -p "$sweep_root"
  echo "==> Run rebalance-intensity sweep from prediction: $pred"

  for n_drop in 0 1 3 5 10; do
    local out_dir="$sweep_root/topk20_drop${n_drop}"
    python -m src.qlib_adapter.backtest_from_pred \
      --provider-uri "$PROVIDER_URI" \
      --pred "$pred" \
      --start "$TEST_START" \
      --end "$BACKTEST_END" \
      --benchmark "$BENCHMARK" \
      --account "$ACCOUNT" \
      --strategy topk_dropout \
      --topk 20 \
      --n-drop "$n_drop" \
      --output-dir "$out_dir"
    python -m src.qlib_adapter.analyze_backtest \
      --bt-dir "$out_dir" \
      --run-artifacts "$(dirname "$pred")" \
      --output-dir "$out_dir/analysis" || true
  done

  for max_turnover in 0.10 0.20 0.30 0.40; do
    for turnover_penalty in 0.00 0.10 0.20; do
      local tag
      tag=$(printf "full_turnover_%s_penalty_%s" "$max_turnover" "$turnover_penalty" | tr '.' '_')
      local out_dir="$sweep_root/$tag"
      python -m src.qlib_adapter.backtest_from_pred \
        --provider-uri "$PROVIDER_URI" \
        --pred "$pred" \
        --start "$TEST_START" \
        --end "$BACKTEST_END" \
        --benchmark "$BENCHMARK" \
        --account "$ACCOUNT" \
        --strategy full_portfolio \
        --candidate-pool 100 \
        --target-positions 50 \
        --min-positions 30 \
        --max-positions 80 \
        --risk-degree 0.95 \
        --risk-window 60 \
        --cvar-alpha 0.95 \
        --variance-aversion 0.40 \
        --cvar-aversion 2.0 \
        --turnover-penalty "$turnover_penalty" \
        --concentration-penalty 0.05 \
        --exposure-penalty 0.10 \
        --max-daily-turnover "$max_turnover" \
        --covariance-shrinkage 0.35 \
        --optimizer-steps 120 \
        --step-size 0.08 \
        --hold-keep-rank 150 \
        --rebalance-threshold 0.005 \
        --neutralize default \
        --output-dir "$out_dir"
      python -m src.qlib_adapter.analyze_backtest \
        --bt-dir "$out_dir" \
        --run-artifacts "$(dirname "$pred")" \
        --output-dir "$out_dir/analysis" || true
    done
  done

  python -m src.qlib_adapter.summarize_backtest_matrix \
    --root "$sweep_root" \
    --output "$sweep_root/summary.csv" || true
}

run_rl_exploratory() {
  echo "==> Run exploratory tabular-Q rebalance policy"
  python -m src.rl.train_rebalance_q \
    --output-dir "$OUTPUT_ROOT/rl_rebalance_policy"
}

cat >"$OUTPUT_ROOT/run_manifest.txt" <<EOF
output_root=$OUTPUT_ROOT
provider_uri=$PROVIDER_URI
gpu=$GPU
alpha158_models=$ALPHA158_MODELS
alpha158_parallel=$ALPHA158_PARALLEL
alpha158_gpus=$ALPHA158_GPUS
alpha158_n_jobs=$ALPHA158_N_JOBS
test_start=$TEST_START
backtest_end=$BACKTEST_END
run_alpha158=$RUN_ALPHA158
run_fusion_encoder=$RUN_FUSION_ENCODER
run_rebalance_sweep=$RUN_REBALANCE_SWEEP
run_rl_exploratory=$RUN_RL_EXPLORATORY
EOF

if [ "$RUN_ALPHA158" = "1" ]; then
  run_alpha158_baselines
fi

if [ "$RUN_FUSION_ENCODER" = "1" ]; then
  run_fusion_encoder_compare
fi

if [ "$RUN_REBALANCE_SWEEP" = "1" ]; then
  run_rebalance_sweep
fi

if [ "$RUN_RL_EXPLORATORY" = "1" ]; then
  run_rl_exploratory
fi

echo "Done. Results are under: $OUTPUT_ROOT"
