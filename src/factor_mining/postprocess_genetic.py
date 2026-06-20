from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.genetic import Expr, evaluate_expr, expr_complexity, parse_expr, simplify_expr
from src.factor_mining.ops import add_forward_label, factor_summary
from src.utils import ensure_dir


_WORKER_PANEL: pd.DataFrame | None = None
_WORKER_EXPOSURE_COLS: list[str] | None = None
_WORKER_SPLIT_INDEXES: dict[str, pd.Index] | None = None
_WORKER_VALID_INDEX: pd.Index | None = None
_WORKER_MIN_NEUTRAL_OBS: int | None = None
_WORKER_COMPLEXITY_PENALTY: float | None = None


def load_candidates(path: str | Path, top_k: int | None) -> pd.DataFrame:
    path = resolve_path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        frame = pd.DataFrame(data)
    else:
        frame = pd.read_csv(path)
    if "expression" not in frame.columns:
        raise ValueError(f"{path} must contain an 'expression' column.")
    frame = frame.dropna(subset=["expression"]).drop_duplicates("expression")
    if top_k is not None:
        frame = frame.head(top_k)
    return frame.reset_index(drop=True)


def add_neutral_exposures(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    exposure_cols = []

    for source, target in [
        ("total_mv", "log_total_mv"),
        ("circ_mv", "log_circ_mv"),
        ("amount", "log_amount"),
    ]:
        if source in out.columns:
            out[target] = np.log1p(out[source].clip(lower=0).astype(float))
            exposure_cols.append(target)

    for col in ["turnover_rate", "volume_ratio"]:
        if col in out.columns:
            exposure_cols.append(col)

    return out, exposure_cols


def _zscore(values: pd.Series) -> pd.Series:
    std = values.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.nan, index=values.index)
    return (values - values.mean()) / std


def neutralize_by_date(
    frame: pd.DataFrame,
    values: pd.Series,
    exposure_cols: list[str],
    min_obs: int,
) -> pd.Series:
    if not exposure_cols:
        return values.copy()

    work = frame[["trade_date", *exposure_cols]].copy()
    work["factor"] = values
    residual = pd.Series(np.nan, index=frame.index, dtype=float)

    for _, group in work.groupby("trade_date", sort=False):
        cols = ["factor", *exposure_cols]
        sub = group[cols].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sub) < max(min_obs, len(exposure_cols) + 2) or sub["factor"].nunique() <= 1:
            continue

        y = sub["factor"].astype(float)
        x_parts = []
        for col in exposure_cols:
            x_col = _zscore(sub[col].astype(float))
            if x_col.notna().any():
                x_parts.append(x_col)
        if not x_parts:
            continue

        x = pd.concat(x_parts, axis=1).dropna()
        aligned = y.loc[x.index]
        if len(aligned) < max(min_obs, x.shape[1] + 2):
            continue

        design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
        beta, *_ = np.linalg.lstsq(design, aligned.to_numpy(dtype=float), rcond=None)
        residual.loc[x.index] = aligned.to_numpy(dtype=float) - design @ beta

    return residual


def summarize_values(frame: pd.DataFrame, values: pd.Series, name: str) -> dict[str, float]:
    tmp = frame[["ts_code", "trade_date", "label"]].copy()
    tmp[name] = values
    summary = factor_summary(tmp, [name]).iloc[0]
    return {
        "coverage": float(summary["coverage"]),
        "rank_ic": float(summary["ic_mean"]) if pd.notna(summary["ic_mean"]) else np.nan,
        "rank_icir": float(summary["icir"]) if pd.notna(summary["icir"]) else np.nan,
    }


def split_frame(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    date = pd.to_datetime(frame["trade_date"])
    return frame.loc[(date >= pd.Timestamp(start)) & (date <= pd.Timestamp(end))]


def validation_score(row: pd.Series, complexity_penalty: float) -> float:
    ic = row["valid_neutral_rank_ic"]
    icir = row["valid_neutral_rank_icir"]
    coverage = row["valid_neutral_coverage"]
    if not np.isfinite(ic) or not np.isfinite(icir) or not np.isfinite(coverage):
        return -1e9
    return abs(icir) * math.sqrt(max(float(coverage), 1e-6)) + abs(ic) * 5.0 - complexity_penalty * row["complexity"]


def signs_match(left: float, right: float) -> bool:
    if not np.isfinite(left) or not np.isfinite(right):
        return False
    return left == 0 or right == 0 or np.sign(left) == np.sign(right)


def select_decorrelated(
    table: pd.DataFrame,
    neutral_valid_values: dict[str, pd.Series],
    top_k: int,
    max_abs_corr: float,
) -> pd.DataFrame:
    selected = []
    selected_series = []
    for _, row in table.sort_values("select_score", ascending=False).iterrows():
        expression = row["expression"]
        values = neutral_valid_values[expression] * row["direction"]
        values = values.replace([np.inf, -np.inf], np.nan)
        if not selected_series:
            selected.append(row)
            selected_series.append(values)
        else:
            keep = True
            for existing in selected_series:
                sample = pd.concat([values, existing], axis=1).dropna()
                if len(sample) < 100:
                    continue
                corr = sample.iloc[:, 0].corr(sample.iloc[:, 1], method="spearman")
                if pd.notna(corr) and abs(corr) > max_abs_corr:
                    keep = False
                    break
            if keep:
                selected.append(row)
                selected_series.append(values)
        if len(selected) >= top_k:
            break
    if not selected:
        return table.head(0)
    return pd.DataFrame(selected).reset_index(drop=True)


def expr_with_direction(expr: Expr, direction: int) -> Expr:
    if direction >= 0:
        return expr
    return simplify_expr(Expr("neg", (expr,)))


def write_json(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def evaluate_candidate(
    raw_text: str,
    panel: pd.DataFrame,
    exposure_cols: list[str],
    split_indexes: dict[str, pd.Index],
    valid_index: pd.Index,
    min_neutral_obs: int,
    complexity_penalty: float,
) -> tuple[dict[str, float | int | str], pd.Series]:
    expr = simplify_expr(parse_expr(raw_text))
    expression = str(expr)
    values = evaluate_expr(expr, panel, {})
    neutral = neutralize_by_date(panel, values, exposure_cols, min_obs=min_neutral_obs)

    row: dict[str, float | int | str] = {
        "expression": expression,
        "source_expression": raw_text,
        "complexity": expr_complexity(expr),
    }
    for split_name, index in split_indexes.items():
        raw_summary = summarize_values(panel.loc[index], values.loc[index], "factor")
        neutral_summary = summarize_values(panel.loc[index], neutral.loc[index], "factor")
        for key, value in raw_summary.items():
            row[f"{split_name}_{key}"] = value
        for key, value in neutral_summary.items():
            row[f"{split_name}_neutral_{key}"] = value

    direction = 1 if row["valid_neutral_rank_ic"] >= 0 else -1
    row["direction"] = direction
    row["deploy_expression"] = str(expr_with_direction(expr, direction))
    row["select_score"] = validation_score(pd.Series(row), complexity_penalty)
    return row, neutral.loc[valid_index]


def _init_worker(
    panel: pd.DataFrame,
    exposure_cols: list[str],
    split_indexes: dict[str, pd.Index],
    valid_index: pd.Index,
    min_neutral_obs: int,
    complexity_penalty: float,
) -> None:
    global _WORKER_PANEL
    global _WORKER_EXPOSURE_COLS
    global _WORKER_SPLIT_INDEXES
    global _WORKER_VALID_INDEX
    global _WORKER_MIN_NEUTRAL_OBS
    global _WORKER_COMPLEXITY_PENALTY
    _WORKER_PANEL = panel
    _WORKER_EXPOSURE_COLS = exposure_cols
    _WORKER_SPLIT_INDEXES = split_indexes
    _WORKER_VALID_INDEX = valid_index
    _WORKER_MIN_NEUTRAL_OBS = min_neutral_obs
    _WORKER_COMPLEXITY_PENALTY = complexity_penalty


def _evaluate_worker(item: tuple[int, str]) -> tuple[int, dict[str, float | int | str] | None, pd.Series | None, str | None]:
    index, raw_text = item
    if (
        _WORKER_PANEL is None
        or _WORKER_EXPOSURE_COLS is None
        or _WORKER_SPLIT_INDEXES is None
        or _WORKER_VALID_INDEX is None
        or _WORKER_MIN_NEUTRAL_OBS is None
        or _WORKER_COMPLEXITY_PENALTY is None
    ):
        raise RuntimeError("Worker state is not initialized.")
    try:
        row, neutral_valid = evaluate_candidate(
            raw_text,
            _WORKER_PANEL,
            _WORKER_EXPOSURE_COLS,
            _WORKER_SPLIT_INDEXES,
            _WORKER_VALID_INDEX,
            _WORKER_MIN_NEUTRAL_OBS,
            _WORKER_COMPLEXITY_PENALTY,
        )
        return index, row, neutral_valid, None
    except Exception as exc:
        return index, None, None, f"skip expression={raw_text} error={exc}"


def evaluate_candidates(
    candidates: pd.DataFrame,
    panel: pd.DataFrame,
    exposure_cols: list[str],
    split_indexes: dict[str, pd.Index],
    valid_index: pd.Index,
    min_neutral_obs: int,
    complexity_penalty: float,
    n_jobs: int,
) -> tuple[list[dict[str, float | int | str]], dict[str, pd.Series]]:
    rows = []
    neutral_valid_values = {}
    tasks = [(i, str(candidate["expression"])) for i, candidate in candidates.iterrows()]

    if n_jobs <= 1:
        for index, raw_text in tasks:
            try:
                row, neutral_valid = evaluate_candidate(
                    raw_text,
                    panel,
                    exposure_cols,
                    split_indexes,
                    valid_index,
                    min_neutral_obs,
                    complexity_penalty,
                )
            except Exception as exc:
                print(f"skip expression={raw_text} error={exc}")
                continue
            rows.append(row)
            neutral_valid_values[str(row["expression"])] = neutral_valid
            print(f"[{index + 1}/{len(tasks)}] valid_neutral_ic={row['valid_neutral_rank_ic']:.4f} expr={row['expression']}")
        return rows, neutral_valid_values

    ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(ctx_name)
    with ctx.Pool(
        processes=n_jobs,
        initializer=_init_worker,
        initargs=(panel, exposure_cols, split_indexes, valid_index, min_neutral_obs, complexity_penalty),
    ) as pool:
        for index, row, neutral_valid, error in pool.imap_unordered(_evaluate_worker, tasks):
            if error is not None:
                print(error)
                continue
            assert row is not None
            assert neutral_valid is not None
            rows.append(row)
            neutral_valid_values[str(row["expression"])] = neutral_valid
            print(f"[{index + 1}/{len(tasks)}] valid_neutral_ic={row['valid_neutral_rank_ic']:.4f} expr={row['expression']}")
    return rows, neutral_valid_values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--candidates", default="outputs/factors/genetic_top_expressions.json")
    parser.add_argument("--data-start", default="2020-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--train-start", default="2020-01-01")
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--valid-start", default="2024-01-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--test-end", default="2026-05-22")
    parser.add_argument("--candidate-top-k", type=int, default=200)
    parser.add_argument("--select-top-k", type=int, default=30)
    parser.add_argument("--min-coverage", type=float, default=0.6)
    parser.add_argument("--min-abs-valid-ic", type=float, default=0.01)
    parser.add_argument("--max-abs-corr", type=float, default=0.7)
    parser.add_argument("--min-neutral-obs", type=int, default=50)
    parser.add_argument("--complexity-penalty", type=float, default=0.01)
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel worker processes for candidate validation.")
    parser.add_argument("--require-sign-consistency", action="store_true")
    parser.add_argument("--output-dir", default="outputs/factors/genetic_postprocess")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    candidates = load_candidates(args.candidates, args.candidate_top_k)

    panel = load_panel(root=config["data"].get("root", "data"), start=args.data_start, end=args.data_end)
    panel = add_forward_label(panel, horizon=int(config["features"]["label_horizon"]))
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    panel, exposure_cols = add_neutral_exposures(panel)

    train = split_frame(panel, args.train_start, args.train_end)
    valid = split_frame(panel, args.valid_start, args.valid_end)
    test = split_frame(panel, args.test_start, args.test_end)
    split_indexes = {"train": train.index, "valid": valid.index, "test": test.index}

    print(f"Neutral exposures: {exposure_cols or 'none'}")
    rows, neutral_valid_values = evaluate_candidates(
        candidates,
        panel=panel,
        exposure_cols=exposure_cols,
        split_indexes=split_indexes,
        valid_index=valid.index,
        min_neutral_obs=args.min_neutral_obs,
        complexity_penalty=args.complexity_penalty,
        n_jobs=args.n_jobs,
    )

    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError("No valid expressions were evaluated.")

    mask = table["valid_neutral_coverage"] >= args.min_coverage
    mask &= table["valid_neutral_rank_ic"].abs() >= args.min_abs_valid_ic
    mask &= np.isfinite(table["select_score"])
    if args.require_sign_consistency:
        mask &= table.apply(lambda row: signs_match(row["train_neutral_rank_ic"], row["valid_neutral_rank_ic"]), axis=1)
    filtered = table.loc[mask].copy()
    filtered = filtered.sort_values("select_score", ascending=False).drop_duplicates("expression")

    selected = select_decorrelated(
        filtered,
        neutral_valid_values=neutral_valid_values,
        top_k=args.select_top_k,
        max_abs_corr=args.max_abs_corr,
    )

    output_dir = ensure_dir(resolve_path(args.output_dir))
    table.sort_values("select_score", ascending=False).to_csv(output_dir / "all_validated_factors.csv", index=False)
    filtered.to_csv(output_dir / "filtered_factors.csv", index=False)
    selected.to_csv(output_dir / "selected_factors.csv", index=False)
    write_json(
        output_dir / "selected_expressions.json",
        selected[
            [
                "deploy_expression",
                "expression",
                "direction",
                "select_score",
                "complexity",
                "valid_neutral_rank_ic",
                "valid_neutral_rank_icir",
                "test_neutral_rank_ic",
                "test_neutral_rank_icir",
            ]
        ].to_dict("records"),
    )

    print(f"Saved all validation rows to {output_dir / 'all_validated_factors.csv'}")
    print(f"Saved filtered rows to {output_dir / 'filtered_factors.csv'}")
    print(f"Saved decorrelated selected factors to {output_dir / 'selected_factors.csv'}")
    print(f"Saved deploy expressions to {output_dir / 'selected_expressions.json'}")


if __name__ == "__main__":
    main()
