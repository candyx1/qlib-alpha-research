from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch

from src.config import resolve_path
from src.factor_mining.genetic import expr_complexity, parse_expr, simplify_expr
from src.factor_mining.train_formula_generator import SEP, load_checkpoint
from src.utils import ensure_dir


def sample_one(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    model.eval()
    ids = tokenizer.encode(prompt + SEP, add_eos=False)
    input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            attn = torch.ones_like(input_ids)
            logits = model(input_ids, attn)[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                values, indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                probs = torch.softmax(values, dim=-1)
                next_id = indices.gather(-1, torch.multinomial(probs, 1))
            else:
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, 1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if int(next_id.item()) == tokenizer.eos_id:
                break
    return tokenizer.decode(input_ids[0].tolist()).split(SEP, 1)[-1].strip()


def validate_formula(text: str, max_complexity: int) -> tuple[str | None, int | None]:
    try:
        expr = simplify_expr(parse_expr(text))
        complexity = expr_complexity(expr)
        if complexity > max_complexity:
            return None, None
        return str(expr), complexity
    except Exception:
        return None, None


def parse_prompts(text: str) -> list[str]:
    if Path(text).exists():
        return [line.strip() for line in Path(text).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [item.strip() for item in text.split("|") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompts", default="category=liquidity_volume;complexity=medium;direction=1;|category=momentum_reversal;complexity=medium;direction=1;|category=valuation;complexity=low;direction=1;")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--max-complexity", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="outputs/formula_generator/generated_candidates.csv")
    parser.add_argument("--top-output", default="outputs/formula_generator/generated_candidates.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tokenizer, _ = load_checkpoint(resolve_path(args.checkpoint), device)
    prompts = parse_prompts(args.prompts)
    rows = []
    seen = set()
    attempts = 0
    while len(rows) < args.num_samples and attempts < args.num_samples * 30:
        attempts += 1
        prompt = prompts[attempts % len(prompts)]
        text = sample_one(model, tokenizer, prompt, args.max_new_tokens, args.temperature, args.top_k, device)
        formula, complexity = validate_formula(text, args.max_complexity)
        if formula is None or formula in seen:
            continue
        seen.add(formula)
        rows.append(
            {
                "expression": formula,
                "source": "formula_transformer",
                "prompt": prompt,
                "complexity": complexity,
            }
        )
    frame = pd.DataFrame(rows)
    output = resolve_path(args.output)
    ensure_dir(output.parent)
    frame.to_csv(output, index=False)
    top_output = resolve_path(args.top_output)
    ensure_dir(top_output.parent)
    top_output.write_text(json.dumps(frame.to_dict("records"), indent=2), encoding="utf-8")
    print(f"Saved {len(frame)} generated formulas to {output}")
    print(f"Saved generated formula JSON to {top_output}")


if __name__ == "__main__":
    main()
