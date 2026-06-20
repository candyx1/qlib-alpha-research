from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.data_panel import export_market_csv, export_symbol_csv, load_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-market", action="store_true", help="Do not export benchmark index CSV files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    root = config["data"].get("root", "data")
    start = args.start or config["data"].get("start_date")
    end = args.end or config["data"].get("end_date")
    output = args.output or config.get("qlib", {}).get("csv_dir", "outputs/qlib_csv")
    panel = load_panel(root=root, start=start, end=end)
    out_dir = export_symbol_csv(panel, output)
    if not args.no_market:
        export_market_csv(root, out_dir)
    print(f"Exported {panel['ts_code'].nunique()} instruments and {len(panel)} rows to {Path(out_dir)}")
    print("Next step: run Qlib's dump_bin.py on this CSV directory.")


if __name__ == "__main__":
    main()
