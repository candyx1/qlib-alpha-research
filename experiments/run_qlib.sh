#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-config.yaml}
START=${START:-2019-01-01}
END=${END:-2026-05-22}
QLIB_CSV_DIR=${QLIB_CSV_DIR:-outputs/qlib_csv}
QLIB_BIN_DIR=${QLIB_BIN_DIR:-qlib_data/aifinal_cn}
WORKFLOW=${WORKFLOW:-src/qlib_adapter/workflow_config_gru.yaml}

echo "[1/3] Export course data to Qlib CSV..."
python -m src.qlib_adapter.export_to_qlib \
  --config "$CONFIG" \
  --start "$START" \
  --end "$END" \
  --output "$QLIB_CSV_DIR"

if ! find "$QLIB_CSV_DIR" -maxdepth 1 -name "*.csv" -print -quit | grep -q .; then
  echo "No CSV files were exported under $QLIB_CSV_DIR" >&2
  exit 1
fi

echo "[2/3] Dump Qlib binary data..."
python qlib/scripts/dump_bin.py dump_all \
  --data_path "$QLIB_CSV_DIR" \
  --qlib_dir "$QLIB_BIN_DIR" \
  --freq day \
  --date_field_name date \
  --symbol_field_name symbol \
  --include_fields open,high,low,close,volume,money,vwap,factor,turnover_rate,volume_ratio,pe_ttm,pb,ps_ttm,total_mv,circ_mv,net_mf_amount

if [ ! -f "$QLIB_BIN_DIR/instruments/all.txt" ]; then
  echo "Qlib dump did not create $QLIB_BIN_DIR/instruments/all.txt" >&2
  exit 1
fi

echo "[2.5/3] Create stock-only instrument pool..."
python -m src.qlib_adapter.create_stock_pool \
  --qlib-dir "$QLIB_BIN_DIR" \
  --source all \
  --target a_stock

echo "[3/3] Run Qlib workflow..."
qrun "$WORKFLOW"
