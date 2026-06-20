#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-config.yaml}
PROVIDER_URI=${PROVIDER_URI:-qlib_data/aifinal_cn}
BENCHMARK=${BENCHMARK:-SH000300}

OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/news_alpha}
DATA_START=${DATA_START:-2019-01-01}
DATA_END=${DATA_END:-2026-05-22}
TRAIN_START=${TRAIN_START:-2019-01-01}
TRAIN_END=${TRAIN_END:-2024-09-30}
VALID_START=${VALID_START:-2024-10-01}
VALID_END=${VALID_END:-2024-12-31}
PRED_START=${PRED_START:-2025-01-01}
PRED_END=${PRED_END:-2026-05-22}
BACKTEST_END=${BACKTEST_END:-2026-05-21}

RIDGE_ALPHA=${RIDGE_ALPHA:-50.0}
DECAY_LAMBDA=${DECAY_LAMBDA:-0.7}
MAX_STOCKS_PER_NEWS=${MAX_STOCKS_PER_NEWS:-8}
NEWS_ALIAS_FILE=${NEWS_ALIAS_FILE:-}
KEEP_BROAD_NEWS=${KEEP_BROAD_NEWS:-0}
NEWS_LABEL_HORIZON=${NEWS_LABEL_HORIZON:-1}
NEWS_LABEL_MODE=${NEWS_LABEL_MODE:-return}
N_JOBS=${N_JOBS:-8}

RUN_NEWS_MODEL=${RUN_NEWS_MODEL:-1}
RUN_BACKTEST=${RUN_BACKTEST:-1}
RUN_GUARD_RERANK=${RUN_GUARD_RERANK:-1}
RUN_NEWS_DIAGNOSTICS=${RUN_NEWS_DIAGNOSTICS:-1}
OLD_PRED=${OLD_PRED:-}
GEN_PRED=${GEN_PRED:-}
GEN_LAMBDA=${GEN_LAMBDA:-0.28}
NEWS_WEIGHTS=${NEWS_WEIGHTS:-"0.02,0.05,0.10"}
NEWS_CANDIDATE_POOLS=${NEWS_CANDIDATE_POOLS:-"50,100,200"}
NEWS_BETAS=${NEWS_BETAS:-"0.02,0.05,0.10"}
NEWS_NEG_BETAS=${NEWS_NEG_BETAS:-"0.05,0.10,0.20"}
EXEC_TOPK=${EXEC_TOPK:-10}
EXEC_N_DROP=${EXEC_N_DROP:-1}
DIAGNOSTICS_N_JOBS=${DIAGNOSTICS_N_JOBS:-1}

export PYTHONPATH="$PWD/qlib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUTPUT_ROOT"

if [ "$RUN_NEWS_MODEL" = "1" ]; then
  echo "==> Build News Alpha Framework"
  NEWS_ALIAS_ARGS=()
  if [ -n "$NEWS_ALIAS_FILE" ]; then
    NEWS_ALIAS_ARGS=(--alias-file "$NEWS_ALIAS_FILE")
  fi
  if [ "$KEEP_BROAD_NEWS" = "1" ]; then
    NEWS_ALIAS_ARGS+=(--keep-broad-news)
  fi
  python -m src.news_alpha \
    --config "$CONFIG" \
    --data-start "$DATA_START" \
    --data-end "$DATA_END" \
    --train-start "$TRAIN_START" \
    --train-end "$TRAIN_END" \
    --valid-start "$VALID_START" \
    --valid-end "$VALID_END" \
    --pred-start "$PRED_START" \
    --pred-end "$PRED_END" \
    --label-horizon "$NEWS_LABEL_HORIZON" \
    --label-mode "$NEWS_LABEL_MODE" \
    --ridge-alpha "$RIDGE_ALPHA" \
    --decay-lambda "$DECAY_LAMBDA" \
    --max-stocks-per-news "$MAX_STOCKS_PER_NEWS" \
    "${NEWS_ALIAS_ARGS[@]}" \
    --n-jobs "$N_JOBS" \
    --output-dir "$OUTPUT_ROOT/model"
fi

run_bt() {
  local name="$1"
  local pred="$2"
  echo "==> Backtest $name"
  python -m src.qlib_adapter.backtest_from_pred \
    --provider-uri "$PROVIDER_URI" \
    --pred "$pred" \
    --output-dir "$OUTPUT_ROOT/backtests/$name" \
    --start "$PRED_START" \
    --end "$BACKTEST_END" \
    --benchmark "$BENCHMARK" \
    --strategy topk_dropout \
    --topk "$EXEC_TOPK" \
    --n-drop "$EXEC_N_DROP" \
    --neutralize none \
    --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
}

NEWS_PRED="$OUTPUT_ROOT/model/news_pred.pkl"
if [ "$RUN_BACKTEST" = "1" ]; then
  if [ ! -f "$NEWS_PRED" ]; then
    echo "Missing news pred: $NEWS_PRED" >&2
    exit 1
  fi
  mkdir -p "$OUTPUT_ROOT/blends" "$OUTPUT_ROOT/backtests"
  run_bt "news_only_topk${EXEC_TOPK}_drop${EXEC_N_DROP}" "$NEWS_PRED"

  if [ -n "$OLD_PRED" ]; then
    for W in ${NEWS_WEIGHTS//,/ }; do
      OLD_W=$(python - <<PY
w=float("$W")
print(f"{1.0-w:.10g}")
PY
)
      OUT="$OUTPUT_ROOT/blends/old_news_${W}.pkl"
      python -m src.qlib_adapter.blend_multi_pred \
        --weights "old:${OLD_W}:${OLD_PRED},news:${W}:${NEWS_PRED}" \
        --output "$OUT"
      run_bt "old_news_${W}_topk${EXEC_TOPK}_drop${EXEC_N_DROP}" "$OUT"
    done
  fi

  if [ -n "$OLD_PRED" ] && [ -n "$GEN_PRED" ]; then
    BASE_PRED="$OUTPUT_ROOT/blends/base_old_gen_${GEN_LAMBDA}.pkl"
    OLD_BASE_W=$(python - <<PY
lam=float("$GEN_LAMBDA")
print(f"{1.0-lam:.10g}")
PY
)
    python -m src.qlib_adapter.blend_multi_pred \
      --weights "old:${OLD_BASE_W}:${OLD_PRED},gen:${GEN_LAMBDA}:${GEN_PRED}" \
      --output "$BASE_PRED"
    if [ "$RUN_NEWS_DIAGNOSTICS" = "1" ]; then
      python -m src.news_alpha_diagnostics \
        --features "$OUTPUT_ROOT/model/news_features.parquet" \
        --base-pred "$BASE_PRED" \
        --output-dir "$OUTPUT_ROOT/diagnostics"
    fi
    for W in ${NEWS_WEIGHTS//,/ }; do
      GEN_W="$GEN_LAMBDA"
      OLD_W=$(python - <<PY
w=float("$W")
g=float("$GEN_LAMBDA")
print(f"{1.0-g-w:.10g}")
PY
)
      OUT="$OUTPUT_ROOT/blends/old_gen_news_${W}.pkl"
      python -m src.qlib_adapter.blend_multi_pred \
        --weights "old:${OLD_W}:${OLD_PRED},gen:${GEN_W}:${GEN_PRED},news:${W}:${NEWS_PRED}" \
        --output "$OUT"
      run_bt "old_gen_news_${W}_topk${EXEC_TOPK}_drop${EXEC_N_DROP}" "$OUT"
    done

    if [ "$RUN_GUARD_RERANK" = "1" ]; then
      NEWS_FEATURE_PATH="$OUTPUT_ROOT/model/news_features.parquet"
      if [ ! -f "$NEWS_FEATURE_PATH" ]; then
        echo "Missing news feature path: $NEWS_FEATURE_PATH" >&2
        exit 1
      fi

      echo "==> News negative guard experiments"
      for RULE in neg_count_1d neg_count_3d neg_sent_min_3d negative_event; do
        python -m src.qlib_adapter.backtest_from_pred \
          --provider-uri "$PROVIDER_URI" \
          --pred "$BASE_PRED" \
          --output-dir "$OUTPUT_ROOT/backtests/news_guard_${RULE}_topk${EXEC_TOPK}_drop${EXEC_N_DROP}" \
          --start "$PRED_START" \
          --end "$BACKTEST_END" \
          --benchmark "$BENCHMARK" \
          --strategy news_guard_rerank \
          --topk "$EXEC_TOPK" \
          --n-drop "$EXEC_N_DROP" \
          --risk-degree 1.0 \
          --news-feature-path "$NEWS_FEATURE_PATH" \
          --news-candidate-pool 100 \
          --news-block-rule "$RULE" \
          --news-beta 0.0 \
          --news-neg-beta 0.10 \
          --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
      done

      echo "==> News candidate rerank experiments"
      for POOL in ${NEWS_CANDIDATE_POOLS//,/ }; do
        for NB in ${NEWS_BETAS//,/ }; do
          for NEGB in ${NEWS_NEG_BETAS//,/ }; do
            python -m src.qlib_adapter.backtest_from_pred \
              --provider-uri "$PROVIDER_URI" \
              --pred "$BASE_PRED" \
              --output-dir "$OUTPUT_ROOT/backtests/news_rerank_top${POOL}_pos${NB}_neg${NEGB}_topk${EXEC_TOPK}_drop${EXEC_N_DROP}" \
              --start "$PRED_START" \
              --end "$BACKTEST_END" \
              --benchmark "$BENCHMARK" \
              --strategy news_guard_rerank \
              --topk "$EXEC_TOPK" \
              --n-drop "$EXEC_N_DROP" \
              --risk-degree 1.0 \
              --news-feature-path "$NEWS_FEATURE_PATH" \
              --news-candidate-pool "$POOL" \
              --news-block-rule none \
              --news-beta "$NB" \
              --news-neg-beta "$NEGB" \
              --news-event-pos-beta "$NB" \
              --news-event-neg-beta "$NEGB" \
              --diagnostics-n-jobs "$DIAGNOSTICS_N_JOBS"
          done
        done
      done
    fi
  fi

  python -m src.qlib_adapter.summarize_backtest_matrix --root "$OUTPUT_ROOT/backtests" --n-jobs "$DIAGNOSTICS_N_JOBS"
fi

echo "Done. Results are under: $OUTPUT_ROOT"
