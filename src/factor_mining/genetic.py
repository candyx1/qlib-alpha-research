from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_panel import load_panel
from src.factor_mining.ops import add_forward_label, factor_summary
from src.utils import ensure_dir


BASE_FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "vol",
    "amount",
    "vwap",
    "turnover_rate",
    "volume_ratio",
    "pb",
    "pe_ttm",
    "ps_ttm",
    "total_mv",
    "circ_mv",
    "net_mf_amount",
]
WINDOWS = [3, 5, 10, 20, 60]
UNARY_OPS = ["neg", "abs", "logabs", "rank", "zscore", "mean", "std", "delta", "tsrank"]
BINARY_OPS = ["add", "sub", "mul", "div"]
_WORKER_DF: pd.DataFrame | None = None


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple

    def __str__(self) -> str:
        if self.op == "var":
            return self.args[0]
        if self.op in {"mean", "std", "delta", "tsrank"}:
            return f"{self.op}({self.args[0]},{self.args[1]})"
        if self.op in UNARY_OPS:
            return f"{self.op}({self.args[0]})"
        return f"({self.args[0]} {self.op} {self.args[1]})"


class ExprParser:
    def __init__(self, text: str):
        self.text = text.strip()
        self.pos = 0

    def parse(self) -> Expr:
        expr = self._parse_expr()
        self._skip_ws()
        if self.pos != len(self.text):
            raise ValueError(f"Unexpected token at position {self.pos}: {self.text[self.pos:]}")
        return expr

    def _parse_expr(self) -> Expr:
        self._skip_ws()
        if self._peek() == "(":
            return self._parse_binary()

        name = self._parse_name()
        self._skip_ws()
        if self._peek() != "(":
            return Expr("var", (name,))

        self._expect("(")
        child = self._parse_expr()
        self._skip_ws()
        if name in {"mean", "std", "delta", "tsrank"}:
            self._expect(",")
            window = int(self._parse_name())
            self._expect(")")
            return Expr(name, (child, window))
        self._expect(")")
        return Expr(name, (child,))

    def _parse_binary(self) -> Expr:
        self._expect("(")
        left = self._parse_expr()
        self._skip_ws()
        op = self._parse_name()
        if op not in BINARY_OPS:
            raise ValueError(f"Unknown binary op at position {self.pos}: {op}")
        right = self._parse_expr()
        self._skip_ws()
        self._expect(")")
        return Expr(op, (left, right))

    def _parse_name(self) -> str:
        self._skip_ws()
        start = self.pos
        while self.pos < len(self.text) and (self.text[self.pos].isalnum() or self.text[self.pos] == "_"):
            self.pos += 1
        if start == self.pos:
            raise ValueError(f"Expected name at position {self.pos}: {self.text[self.pos:]}")
        return self.text[start:self.pos]

    def _peek(self) -> str | None:
        self._skip_ws()
        if self.pos >= len(self.text):
            return None
        return self.text[self.pos]

    def _expect(self, token: str) -> None:
        self._skip_ws()
        if not self.text.startswith(token, self.pos):
            raise ValueError(f"Expected {token!r} at position {self.pos}: {self.text[self.pos:]}")
        self.pos += len(token)

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1


def parse_expr(text: str) -> Expr:
    return ExprParser(text).parse()


def expr_complexity(expr: Expr) -> int:
    return 1 + sum(expr_complexity(arg) for arg in expr.args if isinstance(arg, Expr))


def simplify_expr(expr: Expr) -> Expr:
    args = tuple(simplify_expr(arg) if isinstance(arg, Expr) else arg for arg in expr.args)
    expr = Expr(expr.op, args)

    if expr.op == "neg" and isinstance(expr.args[0], Expr) and expr.args[0].op == "neg":
        return expr.args[0].args[0]
    if expr.op in {"abs", "rank", "zscore"} and isinstance(expr.args[0], Expr) and expr.args[0].op == expr.op:
        return expr.args[0]
    if expr.op in {"add", "mul"}:
        left, right = expr.args
        if str(right) < str(left):
            return Expr(expr.op, (right, left))
    return expr


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def cs_rank(df: pd.DataFrame, values: pd.Series) -> pd.Series:
    tmp = pd.DataFrame({"trade_date": df["trade_date"], "value": values})
    return tmp.groupby("trade_date")["value"].rank(pct=True)


def cs_zscore(df: pd.DataFrame, values: pd.Series) -> pd.Series:
    tmp = pd.DataFrame({"trade_date": df["trade_date"], "value": values})
    grouped = tmp.groupby("trade_date")["value"]
    return (tmp["value"] - grouped.transform("mean")) / grouped.transform("std").replace(0, np.nan)


def ts_mean(df: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    tmp = pd.DataFrame({"ts_code": df["ts_code"], "value": values})
    return tmp.groupby("ts_code", sort=False)["value"].transform(lambda s: s.rolling(window, min_periods=window).mean())


def ts_std(df: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    tmp = pd.DataFrame({"ts_code": df["ts_code"], "value": values})
    return tmp.groupby("ts_code", sort=False)["value"].transform(lambda s: s.rolling(window, min_periods=window).std())


def ts_delta(df: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    tmp = pd.DataFrame({"ts_code": df["ts_code"], "value": values})
    return tmp["value"] - tmp.groupby("ts_code", sort=False)["value"].shift(window)


def ts_rank(df: pd.DataFrame, values: pd.Series, window: int) -> pd.Series:
    tmp = pd.DataFrame({"ts_code": df["ts_code"], "value": values})
    return tmp.groupby("ts_code", sort=False)["value"].transform(
        lambda s: s.rolling(window, min_periods=window).apply(
            lambda x: float(np.sum(x <= x[-1])) / len(x),
            raw=True,
        )
    )


def evaluate_expr(expr: Expr, df: pd.DataFrame, cache: dict[str, pd.Series]) -> pd.Series:
    key = str(expr)
    if key in cache:
        return cache[key]

    if expr.op == "var":
        values = df[expr.args[0]].astype(float)
    elif expr.op == "neg":
        values = -evaluate_expr(expr.args[0], df, cache)
    elif expr.op == "abs":
        values = evaluate_expr(expr.args[0], df, cache).abs()
    elif expr.op == "logabs":
        values = np.log1p(evaluate_expr(expr.args[0], df, cache).abs())
    elif expr.op == "rank":
        values = cs_rank(df, evaluate_expr(expr.args[0], df, cache))
    elif expr.op == "zscore":
        values = cs_zscore(df, evaluate_expr(expr.args[0], df, cache))
    elif expr.op == "mean":
        values = ts_mean(df, evaluate_expr(expr.args[0], df, cache), int(expr.args[1]))
    elif expr.op == "std":
        values = ts_std(df, evaluate_expr(expr.args[0], df, cache), int(expr.args[1]))
    elif expr.op == "delta":
        values = ts_delta(df, evaluate_expr(expr.args[0], df, cache), int(expr.args[1]))
    elif expr.op == "tsrank":
        values = ts_rank(df, evaluate_expr(expr.args[0], df, cache), int(expr.args[1]))
    else:
        left = evaluate_expr(expr.args[0], df, cache)
        right = evaluate_expr(expr.args[1], df, cache)
        if expr.op == "add":
            values = left + right
        elif expr.op == "sub":
            values = left - right
        elif expr.op == "mul":
            values = left * right
        elif expr.op == "div":
            values = safe_div(left, right)
        else:
            raise ValueError(f"Unknown op: {expr.op}")

    values = values.replace([np.inf, -np.inf], np.nan)
    cache[key] = values
    return values


def random_expr(rng: random.Random, features: list[str], max_depth: int) -> Expr:
    if max_depth <= 0 or rng.random() < 0.35:
        return Expr("var", (rng.choice(features),))

    if rng.random() < 0.55:
        op = rng.choice(UNARY_OPS)
        child = random_expr(rng, features, max_depth - 1)
        if op in {"mean", "std", "delta", "tsrank"}:
            return Expr(op, (child, rng.choice(WINDOWS)))
        return Expr(op, (child,))

    op = rng.choice(BINARY_OPS)
    return Expr(op, (random_expr(rng, features, max_depth - 1), random_expr(rng, features, max_depth - 1)))


def nodes(expr: Expr) -> list[Expr]:
    out = [expr]
    for arg in expr.args:
        if isinstance(arg, Expr):
            out.extend(nodes(arg))
    return out


def replace_node(expr: Expr, target: Expr, replacement: Expr) -> Expr:
    if expr == target:
        return replacement
    new_args = []
    for arg in expr.args:
        if isinstance(arg, Expr):
            new_args.append(replace_node(arg, target, replacement))
        else:
            new_args.append(arg)
    return Expr(expr.op, tuple(new_args))


def crossover(a: Expr, b: Expr, rng: random.Random) -> Expr:
    target = rng.choice(nodes(a))
    donor = rng.choice(nodes(b))
    return replace_node(a, target, donor)


def mutate(expr: Expr, rng: random.Random, features: list[str], max_depth: int) -> Expr:
    target = rng.choice(nodes(expr))
    replacement = random_expr(rng, features, max_depth=max(1, max_depth // 2))
    return replace_node(expr, target, replacement)


def factor_fitness(df: pd.DataFrame, expr: Expr, cache: dict[str, pd.Series]) -> dict:
    values = evaluate_expr(expr, df, cache)
    name = "candidate"
    tmp = df[["ts_code", "trade_date", "label"]].copy()
    tmp[name] = values
    tmp = tmp.replace([np.inf, -np.inf], np.nan)
    coverage = float(tmp[name].notna().mean())
    if coverage < 0.3 or tmp[name].nunique(dropna=True) < 20:
        return {"fitness": -1e9, "coverage": coverage, "rank_ic": np.nan, "rank_icir": np.nan}

    summary = factor_summary(tmp, [name]).iloc[0]
    rank_ic = float(summary["ic_mean"]) if not pd.isna(summary["ic_mean"]) else np.nan
    rank_icir = float(summary["icir"]) if not pd.isna(summary["icir"]) else np.nan
    if pd.isna(rank_ic) or pd.isna(rank_icir):
        fitness = -1e9
    else:
        # Reward stable signal and coverage; penalize very sparse formulas.
        fitness = abs(rank_icir) * math.sqrt(max(coverage, 1e-6)) + abs(rank_ic) * 5.0
    return {"fitness": fitness, "coverage": coverage, "rank_ic": rank_ic, "rank_icir": rank_icir}


def _init_worker(df: pd.DataFrame) -> None:
    global _WORKER_DF
    _WORKER_DF = df


def _score_worker(expr: Expr) -> tuple[Expr, dict]:
    if _WORKER_DF is None:
        raise RuntimeError("Worker dataframe is not initialized.")
    return expr, factor_fitness(_WORKER_DF, expr, {})


def score_population(
    df: pd.DataFrame,
    population: list[Expr],
    cache: dict[str, pd.Series],
    n_jobs: int,
) -> list[tuple[Expr, dict]]:
    if n_jobs <= 1:
        return [(expr, factor_fitness(df, expr, cache)) for expr in population]

    unique_exprs = list(dict.fromkeys(population))
    ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(ctx_name)
    with ctx.Pool(processes=n_jobs, initializer=_init_worker, initargs=(df,)) as pool:
        scored_unique = pool.map(_score_worker, unique_exprs)
    score_map = {expr: metrics for expr, metrics in scored_unique}
    return [(expr, score_map[expr]) for expr in population]


def tournament(population: list[tuple[Expr, dict]], rng: random.Random, k: int = 3) -> Expr:
    contestants = rng.sample(population, k=min(k, len(population)))
    contestants.sort(key=lambda item: item[1]["fitness"], reverse=True)
    return contestants[0][0]


def evolve(
    df: pd.DataFrame,
    features: list[str],
    population_size: int,
    generations: int,
    elite_size: int,
    mutation_rate: float,
    crossover_rate: float,
    max_depth: int,
    seed: int,
    n_jobs: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    cache: dict[str, pd.Series] = {}
    population = [random_expr(rng, features, max_depth) for _ in range(population_size)]
    seen: set[str] = set()
    history = []

    for generation in range(generations):
        scored = score_population(df, population, cache, n_jobs)
        for expr, metrics in scored:
            text = str(expr)
            history.append({"generation": generation, "expression": text, **metrics})
            seen.add(text)
        scored.sort(key=lambda item: item[1]["fitness"], reverse=True)

        next_population = [expr for expr, _ in scored[:elite_size]]
        while len(next_population) < population_size:
            if rng.random() < crossover_rate:
                child = crossover(tournament(scored, rng), tournament(scored, rng), rng)
            else:
                child = tournament(scored, rng)
            if rng.random() < mutation_rate:
                child = mutate(child, rng, features, max_depth)
            if str(child) in seen and rng.random() < 0.7:
                child = random_expr(rng, features, max_depth)
            next_population.append(child)
        population = next_population
        best = scored[0]
        print(
            f"generation={generation} best_fitness={best[1]['fitness']:.4f} "
            f"rank_ic={best[1]['rank_ic']:.4f} rank_icir={best[1]['rank_icir']:.4f} expr={best[0]}"
        )

    result = pd.DataFrame(history)
    result = result.drop_duplicates("expression").sort_values("fitness", ascending=False)
    return result


def available_features(df: pd.DataFrame, requested: Iterable[str] | None = None) -> list[str]:
    candidates = list(requested) if requested else BASE_FEATURES
    return [col for col in candidates if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--elite-size", type=int, default=6)
    parser.add_argument("--mutation-rate", type=float, default=0.35)
    parser.add_argument("--crossover-rate", type=float, default=0.65)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/factors/genetic_factors.csv")
    parser.add_argument("--top-output", default="outputs/factors/genetic_top_expressions.json")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel worker processes for expression evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    panel = load_panel(root=config["data"].get("root", "data"), start=args.start, end=args.end)
    panel = add_forward_label(panel, horizon=int(config["features"]["label_horizon"]))
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    features = available_features(panel)
    if not features:
        raise RuntimeError("No numeric base features are available for genetic mining.")
    print(f"Using base features: {features}")

    result = evolve(
        panel,
        features=features,
        population_size=args.population,
        generations=args.generations,
        elite_size=args.elite_size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        max_depth=args.max_depth,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )

    output = resolve_path(args.output)
    ensure_dir(output.parent)
    result.to_csv(output, index=False)
    top = result.head(args.top_k)[["expression", "fitness", "coverage", "rank_ic", "rank_icir"]].to_dict("records")
    top_output = resolve_path(args.top_output)
    ensure_dir(top_output.parent)
    top_output.write_text(json.dumps(top, indent=2), encoding="utf-8")
    print(f"Saved genetic factor table to {output}")
    print(f"Saved top expressions to {top_output}")


if __name__ == "__main__":
    main()
