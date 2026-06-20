from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from pathlib import Path

import pandas as pd

from src.config import resolve_path
from src.factor_mining.genetic import BASE_FEATURES, Expr, WINDOWS, random_expr, simplify_expr
from src.utils import ensure_dir


CLASSIC_EXPRESSIONS = [
    "rank(delta(close,5))",
    "neg(rank(delta(close,20)))",
    "rank(std(close,20))",
    "neg(rank(std(close,20)))",
    "(mean(vol,5) div mean(vol,20))",
    "rank((mean(vol,5) div mean(vol,20)))",
    "rank(delta(vwap,10))",
    "rank((close div mean(close,20)))",
    "neg(rank((close div mean(close,20))))",
    "rank((amount div mean(amount,20)))",
    "rank(volume_ratio)",
    "rank(turnover_rate)",
    "neg(rank(total_mv))",
    "neg(rank(circ_mv))",
    "neg(rank(pb))",
    "neg(rank(pe_ttm))",
    "rank(net_mf_amount)",
    "(net_mf_amount div amount)",
    "mean(rank(net_mf_amount),5)",
]


def load_external(path: str | Path) -> list[dict]:
    path = resolve_path(path)
    if not path.exists():
        return []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        frame = pd.DataFrame(data)
    else:
        frame = pd.read_csv(path)
    rows = []
    for _, row in frame.iterrows():
        expr = row.get("deploy_expression") or row.get("expression")
        if pd.notna(expr) and str(expr).strip():
            rows.append({"expression": str(expr), "source": path.name})
    return rows


def parse_csv_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def generate_random_rows(args_tuple: tuple[int, int, list[str], list[int], int]) -> list[dict]:
    count, seed, features, windows, max_depth = args_tuple
    rng = random.Random(seed)
    original_windows = list(WINDOWS)
    rows = []
    try:
        WINDOWS[:] = windows
        for _ in range(count):
            expr: Expr = simplify_expr(random_expr(rng, features, max_depth))
            rows.append({"expression": str(expr), "source": "random_ast"})
    finally:
        WINDOWS[:] = original_windows
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include", nargs="*", default=[])
    parser.add_argument("--random-count", type=int, default=1000)
    parser.add_argument("--features", default=",".join(BASE_FEATURES))
    parser.add_argument("--windows", default=",".join(str(x) for x in WINDOWS))
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output", default="outputs/factors/initial_pool/candidates.csv")
    parser.add_argument("--top-output", default="outputs/factors/initial_pool/candidates.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [{"expression": expr, "source": "classic"} for expr in CLASSIC_EXPRESSIONS]
    for path in args.include:
        rows.extend(load_external(path))

    features = parse_csv_list(args.features)
    windows = parse_int_list(args.windows)
    n_jobs = max(1, int(args.n_jobs))
    if args.random_count > 0:
        if n_jobs <= 1:
            chunks = [(args.random_count, args.seed, features, windows, args.max_depth)]
            generated = [generate_random_rows(chunks[0])]
        else:
            base = args.random_count // n_jobs
            rem = args.random_count % n_jobs
            chunks = [
                (base + (1 if i < rem else 0), args.seed + i * 1009, features, windows, args.max_depth)
                for i in range(n_jobs)
                if base + (1 if i < rem else 0) > 0
            ]
            ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
            ctx = mp.get_context(ctx_name)
            with ctx.Pool(processes=len(chunks)) as pool:
                generated = pool.map(generate_random_rows, chunks)
        for part in generated:
            rows.extend(part)

    frame = pd.DataFrame(rows).drop_duplicates("expression").reset_index(drop=True)
    output = resolve_path(args.output)
    ensure_dir(output.parent)
    frame.to_csv(output, index=False)
    top_output = resolve_path(args.top_output)
    ensure_dir(top_output.parent)
    top_output.write_text(json.dumps(frame.to_dict("records"), indent=2), encoding="utf-8")
    print(f"Saved {len(frame)} initial candidates to {output}")
    print(f"Saved initial candidate JSON to {top_output}")


if __name__ == "__main__":
    main()
