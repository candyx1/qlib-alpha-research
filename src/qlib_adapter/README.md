# Qlib Adapter

Export course data into per-instrument CSV files:

```bash
python -m src.qlib_adapter.export_to_qlib --config config.yaml --start 2019-01-01 --end 2026-05-22
```

Then convert CSV files into Qlib binary format with Qlib's `dump_bin.py`.
Depending on how Qlib is installed, the command is typically:

```bash
python qlib/scripts/dump_bin.py dump_all \
  --data_path outputs/qlib_csv \
  --qlib_dir qlib_data/aifinal_cn \
  --freq day \
  --date_field_name date \
  --symbol_field_name symbol \
  --include_fields open,high,low,close,volume,money,vwap,factor,turnover_rate,volume_ratio,pe_ttm,pb,ps_ttm,total_mv,circ_mv,net_mf_amount
```

After dumping, Qlib benchmark configs for MLP/LSTM/GRU are in this folder.
