from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import resolve_path
from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def read_input(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        return pd.DataFrame(rows)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main() -> None:
    args = parse_args()
    frames = [read_input(resolve_path(path)) for path in args.inputs]
    frames = [frame for frame in frames if not frame.empty]
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if "expression" in merged.columns:
        merged = merged.drop_duplicates(subset=["expression"], keep="first")
    if args.limit is not None:
        merged = merged.head(args.limit)
    output = resolve_path(args.output)
    top_output = resolve_path(args.top_output)
    ensure_dir(output.parent)
    ensure_dir(top_output.parent)
    merged.to_csv(output, index=False)
    top_output.write_text(json.dumps(merged.to_dict("records"), indent=2), encoding="utf-8")
    print(f"Merged {len(merged)} formula candidates to {output}", flush=True)
    print(f"Merged formula candidate JSON to {top_output}", flush=True)


if __name__ == "__main__":
    main()
