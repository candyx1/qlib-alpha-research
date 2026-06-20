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
from src.factor_mining.ops import add_forward_label
from src.factor_mining.postprocess_genetic import add_neutral_exposures, neutralize_by_date
from src.utils import ensure_dir


_WORKER_PANEL: pd.DataFrame | None = None
_WORKER_SPLITS: dict[str, pd.Index] | None = None
_WORKER_EXPOSURES: list[str] | None = None
_WORKER_ARGS: dict | None = None


def load_candidates(path: str | Path, top_k: int | None = None) -> pd.DataFrame:
    path = resolve_path(path)
    if path.suffix.lower() == ".json":
        frame = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    else:
        frame = pd.read_csv(path)
    if "expression" not in frame.columns and "deploy_expression" not in frame.columns:
        raise ValueError(f"{path} must contain expression or deploy_expression.")
    expr = frame.get("deploy_expression")
    if expr is None:
        expr = frame["expression"]
    frame["expression"] = expr.fillna(frame.get("expression", "")).astype(str)
    frame = frame.loc[frame["expression"].str.strip().ne("")]
    frame = frame.drop_duplicates("expression").reset_index(drop=True)
    if top_k is not None:
        frame = frame.head(top_k)
    return frame


def split_index(frame: pd.DataFrame, start: str, end: str) -> pd.Index:
    dates = pd.to_datetime(frame["trade_date"])
    return frame.index[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def rank_ic_series(frame: pd.DataFrame, values: pd.Series, label_col: str = "label") -> pd.Series:
    work = frame[["trade_date", label_col]].copy()
    work["factor"] = values
    out = {}
    for date, group in work.dropna().groupby("trade_date", sort=False):
        if len(group) < 20 or group["factor"].nunique() <= 1 or group[label_col].nunique() <= 1:
            continue
        out[date] = group["factor"].corr(group[label_col], method="spearman")
    return pd.Series(out, dtype=float).dropna()


def topk_stats(frame: pd.DataFrame, values: pd.Series, topk: int) -> dict[str, float]:
    work = frame[["trade_date", "ts_code", "label"]].copy()
    work["factor"] = values
    rets = []
    spreads = []
    memberships = []
    for _, group in work.dropna().groupby("trade_date", sort=False):
        if len(group) < topk * 2:
            continue
        ordered = group.sort_values("factor", ascending=False)
        top = ordered.head(topk)
        bottom = ordered.tail(topk)
        rets.append(float(top["label"].mean()))
        spreads.append(float(top["label"].mean() - bottom["label"].mean()))
        memberships.append(set(top["ts_code"].astype(str)))

    turnover = []
    for prev, cur in zip(memberships, memberships[1:]):
        turnover.append(1.0 - len(prev & cur) / max(topk, 1))

    ret_s = pd.Series(rets, dtype=float)
    if ret_s.empty:
        return {
            "topk_return": np.nan,
            "topk_return_ann": np.nan,
            "top_bottom_spread": np.nan,
            "topk_turnover": np.nan,
            "single_factor_max_drawdown": np.nan,
        }
    equity = (1.0 + ret_s.fillna(0.0)).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return {
        "topk_return": float(ret_s.mean()),
        "topk_return_ann": float(ret_s.mean() * 252),
        "top_bottom_spread": float(np.nanmean(spreads)) if spreads else np.nan,
        "topk_turnover": float(np.nanmean(turnover)) if turnover else np.nan,
        "single_factor_max_drawdown": float(drawdown.min()) if not drawdown.empty else np.nan,
    }


def summarize_split(frame: pd.DataFrame, values: pd.Series, topk: int) -> dict[str, float]:
    ic = rank_ic_series(frame, values)
    coverage = float(values.reindex(frame.index).replace([np.inf, -np.inf], np.nan).notna().mean())
    stats = topk_stats(frame, values.reindex(frame.index), topk)
    if ic.empty:
        return {
            "coverage": coverage,
            "rank_ic": np.nan,
            "rank_icir": np.nan,
            "hit_rate": np.nan,
            **stats,
        }
    std = ic.std(ddof=1)
    return {
        "coverage": coverage,
        "rank_ic": float(ic.mean()),
        "rank_icir": float(ic.mean() / std) if std and np.isfinite(std) else np.nan,
        "hit_rate": float((ic > 0).mean()),
        **stats,
    }


def expr_with_direction(expr: Expr, direction: int) -> Expr:
    if direction >= 0:
        return expr
    return simplify_expr(Expr("neg", (expr,)))


def robust_zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    median = values.median()
    mad = (values - median).abs().median()
    if not np.isfinite(mad) or mad == 0:
        std = values.std(ddof=0)
        if not np.isfinite(std) or std == 0:
            return pd.Series(0.0, index=series.index)
        return (values - values.mean()) / std
    return (values - median) / (1.4826 * mad + 1e-12)


def add_reward(table: pd.DataFrame, prefix: str = "valid") -> pd.DataFrame:
    out = table.copy()
    components = {
        f"{prefix}_rank_ic_abs": out[f"{prefix}_rank_ic"].abs(),
        f"{prefix}_rank_icir_abs": out[f"{prefix}_rank_icir"].abs(),
        f"{prefix}_topk_return_ann": out[f"{prefix}_topk_return_ann"],
        f"{prefix}_top_bottom_spread": out[f"{prefix}_top_bottom_spread"],
        f"{prefix}_coverage": out[f"{prefix}_coverage"],
        f"{prefix}_topk_turnover_neg": -out[f"{prefix}_topk_turnover"],
        "complexity_neg": -out["complexity"],
        f"{prefix}_drawdown": out[f"{prefix}_single_factor_max_drawdown"],
    }
    weights = {
        f"{prefix}_rank_ic_abs": 2.0,
        f"{prefix}_rank_icir_abs": 1.0,
        f"{prefix}_topk_return_ann": 0.8,
        f"{prefix}_top_bottom_spread": 0.4,
        f"{prefix}_coverage": 0.3,
        f"{prefix}_topk_turnover_neg": 0.5,
        "complexity_neg": 0.1,
        f"{prefix}_drawdown": 0.5,
    }
    reward = pd.Series(0.0, index=out.index)
    for name, values in components.items():
        out[f"z_{name}"] = robust_zscore(values).clip(-5, 5)
        reward += weights[name] * out[f"z_{name}"].fillna(0.0)
    out["reward"] = reward
    return out


def classify_expr(expr: Expr) -> str:
    text = str(expr)
    if any(name in text for name in ["turnover_rate", "volume_ratio", "amount", "vol", "vwap"]):
        if "corr" in text:
            return "price_volume_corr"
        return "liquidity_volume"
    if any(name in text for name in ["total_mv", "circ_mv"]):
        return "size"
    if any(name in text for name in ["pb", "pe_ttm", "ps_ttm"]):
        return "valuation"
    if any(op in text for op in ["std", "tsrank"]):
        return "volatility"
    if "delta" in text:
        return "momentum_reversal"
    return "other"


def evaluate_one(raw_text: str) -> dict[str, float | int | str]:
    if _WORKER_PANEL is None or _WORKER_SPLITS is None or _WORKER_EXPOSURES is None or _WORKER_ARGS is None:
        raise RuntimeError("Worker is not initialized.")
    panel = _WORKER_PANEL
    args = _WORKER_ARGS
    expr = simplify_expr(parse_expr(raw_text))
    values = evaluate_expr(expr, panel, {}).replace([np.inf, -np.inf], np.nan)
    neutral = neutralize_by_date(panel, values, _WORKER_EXPOSURES, int(args["min_neutral_obs"]))
    row: dict[str, float | int | str] = {
        "expression": str(expr),
        "source_expression": raw_text,
        "category": classify_expr(expr),
        "complexity": expr_complexity(expr),
    }
    for split, index in _WORKER_SPLITS.items():
        raw = summarize_split(panel.loc[index], values.loc[index], int(args["topk_eval"]))
        neut = summarize_split(panel.loc[index], neutral.loc[index], int(args["topk_eval"]))
        for key, value in raw.items():
            row[f"{split}_{key}"] = value
        for key, value in neut.items():
            row[f"{split}_neutral_{key}"] = value
    direction = 1 if float(row.get("valid_rank_ic", np.nan)) >= 0 else -1
    row["direction"] = direction
    row["deploy_expression"] = str(expr_with_direction(expr, direction))
    return row


def _init_worker(panel, splits, exposures, args):
    global _WORKER_PANEL, _WORKER_SPLITS, _WORKER_EXPOSURES, _WORKER_ARGS
    _WORKER_PANEL = panel
    _WORKER_SPLITS = splits
    _WORKER_EXPOSURES = exposures
    _WORKER_ARGS = args


def evaluate_candidates(candidates: pd.DataFrame, panel: pd.DataFrame, splits: dict[str, pd.Index], exposures: list[str], args: argparse.Namespace) -> pd.DataFrame:
    texts = candidates["expression"].astype(str).tolist()
    worker_args = {
        "topk_eval": args.topk_eval,
        "min_neutral_obs": args.min_neutral_obs,
    }
    if args.n_jobs <= 1:
        _init_worker(panel, splits, exposures, worker_args)
        rows = []
        for i, text in enumerate(texts, start=1):
            try:
                rows.append(evaluate_one(text))
            except Exception as exc:
                print(f"skip [{i}/{len(texts)}] expr={text} error={exc}")
    else:
        ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(ctx_name)
        with ctx.Pool(processes=args.n_jobs, initializer=_init_worker, initargs=(panel, splits, exposures, worker_args)) as pool:
            rows = []
            for i, result in enumerate(pool.imap_unordered(_safe_evaluate_worker, texts), start=1):
                if result is not None:
                    rows.append(result)
                if i % 100 == 0:
                    print(f"evaluated {i}/{len(texts)}")
    return pd.DataFrame(rows)


def _safe_evaluate_worker(text: str):
    try:
        return evaluate_one(text)
    except Exception as exc:
        return {"expression": text, "error": str(exc), "reward": -1e9}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--candidate-top-k", type=int, default=None)
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2024-09-30")
    parser.add_argument("--valid-start", default="2024-10-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--test-end", default="2026-05-22")
    parser.add_argument("--topk-eval", type=int, default=20)
    parser.add_argument("--min-coverage", type=float, default=0.85)
    parser.add_argument("--min-abs-rank-ic", type=float, default=0.01)
    parser.add_argument("--min-neutral-obs", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/factors/mature_evaluator")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    candidates = load_candidates(args.candidates, args.candidate_top_k)
    panel = load_panel(config["data"].get("root", "data"), start=args.data_start, end=args.data_end)
    panel = add_forward_label(panel, horizon=int(config["features"]["label_horizon"]))
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    panel, exposures = add_neutral_exposures(panel)
    splits = {
        "train": split_index(panel, args.train_start, args.train_end),
        "valid": split_index(panel, args.valid_start, args.valid_end),
        "test": split_index(panel, args.test_start, args.test_end),
    }
    table = evaluate_candidates(candidates, panel, splits, exposures, args)
    if table.empty:
        raise RuntimeError("No valid candidates were evaluated.")
    table = add_reward(table, "valid").sort_values("reward", ascending=False)
    mask = table["valid_coverage"].fillna(0) >= args.min_coverage
    mask &= table["valid_rank_ic"].abs().fillna(0) >= args.min_abs_rank_ic
    mask &= np.isfinite(table["reward"])
    filtered = table.loc[mask].copy()

    output_dir = ensure_dir(resolve_path(args.output_dir))
    table.to_csv(output_dir / "evaluated_factors.csv", index=False)
    filtered.to_csv(output_dir / "filtered_factors.csv", index=False)
    print(f"Saved evaluated factors to {output_dir / 'evaluated_factors.csv'}")
    print(f"Saved filtered factors to {output_dir / 'filtered_factors.csv'}")


if __name__ == "__main__":
    main()
