from __future__ import annotations

import argparse
from pathlib import Path


INDEX_SYMBOLS = {"SH000001", "SH000300", "SZ399006"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qlib-dir", default="qlib_data/aifinal_cn")
    parser.add_argument("--source", default="all")
    parser.add_argument("--target", default="a_stock")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inst_dir = Path(args.qlib_dir) / "instruments"
    source = inst_dir / f"{args.source}.txt"
    target = inst_dir / f"{args.target}.txt"
    if not source.exists():
        raise FileNotFoundError(source)

    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        symbol = line.split("\t", 1)[0].upper()
        if symbol in INDEX_SYMBOLS or symbol.startswith("BJ"):
            continue
        rows.append(line)

    target.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} stock instruments to {target}")


if __name__ == "__main__":
    main()

