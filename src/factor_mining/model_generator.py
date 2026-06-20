from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import resolve_path
from src.factor_mining.genetic import BASE_FEATURES, BINARY_OPS, Expr, UNARY_OPS, WINDOWS, expr_complexity, parse_expr, simplify_expr
from src.utils import ensure_dir


WINDOW_OPS = {"mean", "std", "delta", "tsrank"}
PLAIN_UNARY_OPS = [op for op in UNARY_OPS if op not in WINDOW_OPS]
DEFAULT_SCORE_COLUMNS = [
    "select_score",
    "valid_neutral_rank_icir",
    "valid_rank_icir",
    "rank_icir",
    "fitness",
    "annualized_return_with_cost",
    "information_ratio_with_cost",
]


@dataclass
class ExpressionRecord:
    expression: str
    weight: float = 1.0
    source: str = "seed"


def _positive_score(row: pd.Series, score_columns: Iterable[str]) -> float:
    values = []
    for col in score_columns:
        if col in row and pd.notna(row[col]):
            value = float(row[col])
            if math.isfinite(value):
                values.append(abs(value))
    if not values:
        return 1.0
    return max(values)


def load_expression_records(paths: list[str], score_columns: list[str]) -> list[ExpressionRecord]:
    records: list[ExpressionRecord] = []
    for path_text in paths:
        path = resolve_path(path_text)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() == ".json":
            frame = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        else:
            frame = pd.read_csv(path)
        if "expression" not in frame.columns and "deploy_expression" not in frame.columns:
            raise ValueError(f"{path} must contain expression or deploy_expression.")
        for _, row in frame.iterrows():
            expr = row.get("deploy_expression")
            if pd.isna(expr) or not str(expr).strip():
                expr = row.get("expression")
            if pd.isna(expr) or not str(expr).strip():
                continue
            records.append(
                ExpressionRecord(
                    expression=str(expr),
                    weight=max(0.1, _positive_score(row, score_columns)),
                    source=path.name,
                )
            )
    return records


def ast_depth(expr: Expr) -> int:
    child_depths = [ast_depth(arg) for arg in expr.args if isinstance(arg, Expr)]
    return 1 + (max(child_depths) if child_depths else 0)


def walk(expr: Expr) -> Iterable[Expr]:
    yield expr
    for arg in expr.args:
        if isinstance(arg, Expr):
            yield from walk(arg)


class WeightedChoice:
    def __init__(self, counts: Counter):
        total = float(sum(max(value, 0.0) for value in counts.values()))
        if total <= 0:
            raise ValueError("WeightedChoice needs positive counts.")
        self.items = []
        running = 0.0
        for item, value in sorted(counts.items(), key=lambda kv: str(kv[0])):
            running += max(float(value), 0.0) / total
            self.items.append((running, item))
        self.items[-1] = (1.0, self.items[-1][1])

    def sample(self, rng: random.Random):
        x = rng.random()
        for threshold, item in self.items:
            if x <= threshold:
                return item
        return self.items[-1][1]


class ASTProductionModel:
    def __init__(
        self,
        features: list[str],
        windows: list[int],
        temperature: float = 1.0,
        alpha: float = 0.2,
    ):
        self.features = features
        self.windows = windows
        self.temperature = max(0.05, float(temperature))
        self.alpha = max(0.0, float(alpha))
        self.root_ops = Counter()
        self.node_ops = Counter()
        self.features_seen = Counter()
        self.windows_seen = Counter()
        self.left_ops_by_parent: dict[str, Counter] = {}
        self.right_ops_by_parent: dict[str, Counter] = {}
        self.child_ops_by_parent: dict[str, Counter] = {}

    def _add(self, counter: Counter, key, weight: float) -> None:
        counter[key] += float(weight)

    def fit(self, records: list[ExpressionRecord]) -> None:
        for record in records:
            try:
                expr = simplify_expr(parse_expr(record.expression))
            except Exception:
                continue
            weight = max(0.1, float(record.weight))
            self._add(self.root_ops, expr.op, weight)
            for node in walk(expr):
                self._add(self.node_ops, node.op, weight)
                if node.op == "var":
                    self._add(self.features_seen, node.args[0], weight)
                elif node.op in WINDOW_OPS:
                    child = node.args[0]
                    self._add(self.windows_seen, int(node.args[1]), weight)
                    if isinstance(child, Expr):
                        self.child_ops_by_parent.setdefault(node.op, Counter())[child.op] += weight
                elif node.op in PLAIN_UNARY_OPS:
                    child = node.args[0]
                    if isinstance(child, Expr):
                        self.child_ops_by_parent.setdefault(node.op, Counter())[child.op] += weight
                elif node.op in BINARY_OPS:
                    left, right = node.args
                    if isinstance(left, Expr):
                        self.left_ops_by_parent.setdefault(node.op, Counter())[left.op] += weight
                    if isinstance(right, Expr):
                        self.right_ops_by_parent.setdefault(node.op, Counter())[right.op] += weight

    def _choice(self, counts: Counter, fallback: list) -> WeightedChoice:
        merged = Counter({item: self.alpha for item in fallback})
        for item, value in counts.items():
            merged[item] += math.pow(max(float(value), 0.0), 1.0 / self.temperature)
        return WeightedChoice(merged)

    def _sample_op(self, rng: random.Random, max_depth: int, counts: Counter | None = None) -> str:
        if max_depth <= 0:
            return "var"
        fallback = ["var", *PLAIN_UNARY_OPS, *WINDOW_OPS, *BINARY_OPS]
        op = self._choice(counts or self.node_ops, fallback).sample(rng)
        if max_depth <= 1 and op != "var" and rng.random() < 0.7:
            return "var"
        return op

    def sample_expr(self, rng: random.Random, max_depth: int, parent: str | None = None, side: str | None = None) -> Expr:
        counts = None
        if parent and side == "child":
            counts = self.child_ops_by_parent.get(parent)
        elif parent and side == "left":
            counts = self.left_ops_by_parent.get(parent)
        elif parent and side == "right":
            counts = self.right_ops_by_parent.get(parent)
        op = self._sample_op(rng, max_depth=max_depth, counts=counts)

        if op == "var":
            return Expr("var", (self._choice(self.features_seen, self.features).sample(rng),))
        if op in WINDOW_OPS:
            child = self.sample_expr(rng, max_depth - 1, parent=op, side="child")
            window = int(self._choice(self.windows_seen, self.windows).sample(rng))
            return Expr(op, (child, window))
        if op in PLAIN_UNARY_OPS:
            child = self.sample_expr(rng, max_depth - 1, parent=op, side="child")
            return Expr(op, (child,))
        if op in BINARY_OPS:
            left = self.sample_expr(rng, max_depth - 1, parent=op, side="left")
            right = self.sample_expr(rng, max_depth - 1, parent=op, side="right")
            return Expr(op, (left, right))
        return Expr("var", (self._choice(self.features_seen, self.features).sample(rng),))


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_str_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def validate_expression(text: str, features: set[str], windows: set[int], max_depth: int, max_complexity: int) -> tuple[str | None, str | None]:
    try:
        expr = simplify_expr(parse_expr(text))
    except Exception as exc:
        return None, f"parse_error={exc}"
    if ast_depth(expr) > max_depth + 1:
        return None, "too_deep"
    if expr_complexity(expr) > max_complexity:
        return None, "too_complex"
    for node in walk(expr):
        if node.op == "var" and node.args[0] not in features:
            return None, f"unknown_feature={node.args[0]}"
        if node.op in WINDOW_OPS and int(node.args[1]) not in windows:
            return None, f"unknown_window={node.args[1]}"
        if node.op not in {"var", *UNARY_OPS, *BINARY_OPS}:
            return None, f"unknown_op={node.op}"
    return str(expr), None


def generate(model: ASTProductionModel, args: argparse.Namespace) -> pd.DataFrame:
    rng = random.Random(args.seed)
    rows = []
    seen = set()
    attempts = 0
    features = set(parse_str_list(args.features))
    windows = set(parse_int_list(args.windows))
    max_attempts = max(args.num_samples * 50, args.num_samples + 100)
    while len(rows) < args.num_samples and attempts < max_attempts:
        attempts += 1
        raw = str(simplify_expr(model.sample_expr(rng, args.max_depth)))
        expr, reason = validate_expression(raw, features, windows, args.max_depth, args.max_complexity)
        if expr is None or expr in seen:
            continue
        seen.add(expr)
        rows.append(
            {
                "expression": expr,
                "source": "model_generator",
                "generator": "ast_production_sft_preference",
                "complexity": expr_complexity(parse_expr(expr)),
            }
        )
    if len(rows) < args.num_samples:
        print(f"warning: generated {len(rows)} unique expressions after {attempts} attempts")
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-expressions", nargs="+", default=["outputs/factors/genetic_postprocess/selected_expressions.json"])
    parser.add_argument("--feedback-csv", nargs="*", default=[])
    parser.add_argument("--score-columns", default=",".join(DEFAULT_SCORE_COLUMNS))
    parser.add_argument("--features", default=",".join(BASE_FEATURES))
    parser.add_argument("--windows", default=",".join(str(x) for x in WINDOWS))
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-complexity", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/factors/model_generated_factors.csv")
    parser.add_argument("--top-output", default="outputs/factors/model_generated_expressions.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score_columns = parse_str_list(args.score_columns)
    paths = [*args.seed_expressions, *args.feedback_csv]
    records = load_expression_records(paths, score_columns)
    if not records:
        raise RuntimeError("No valid seed expressions found.")
    model = ASTProductionModel(
        features=parse_str_list(args.features),
        windows=parse_int_list(args.windows),
        temperature=args.temperature,
        alpha=args.alpha,
    )
    model.fit(records)
    generated = generate(model, args)

    output = resolve_path(args.output)
    ensure_dir(output.parent)
    generated.to_csv(output, index=False)
    top_output = resolve_path(args.top_output)
    ensure_dir(top_output.parent)
    top_output.write_text(json.dumps(generated[["expression", "source", "generator", "complexity"]].to_dict("records"), indent=2), encoding="utf-8")
    print(f"Loaded {len(records)} weighted seed/preference expressions")
    print(f"Saved model-generated factor table to {output}")
    print(f"Saved model-generated expressions to {top_output}")


if __name__ == "__main__":
    main()
