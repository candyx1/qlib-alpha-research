from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch

from src.config import resolve_path
from src.factor_mining.genetic import expr_complexity, parse_expr, simplify_expr
from src.factor_mining.train_hf_formula_generator import SEP, load_model_with_optional_adapter, load_tokenizer, resolve_model_path
from src.utils import ensure_dir


def parse_prompts(text: str) -> list[str]:
    path = Path(text)
    if path.exists():
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [item.strip() for item in text.split("|") if item.strip()]


def format_prompt(prompt: str, mode: str) -> str:
    if mode == "raw":
        return prompt + SEP
    if mode == "grammar":
        return (
            "Generate exactly one valid factor formula. "
            "Use lowercase fields only: open, high, low, close, vol, amount, vwap, turnover_rate, volume_ratio, pb, pe_ttm, ps_ttm, total_mv, circ_mv, net_mf_amount. "
            "Use operators only: rank(x), zscore(x), abs(x), logabs(x), neg(x), mean(x,n), std(x,n), delta(x,n), tsrank(x,n), and parenthesized binary form (x add y), (x sub y), (x mul y), (x div y). "
            "Use windows only: 3, 5, 10, 20, 60. "
            "Return only the formula, no explanation.\n"
            f"{prompt}{SEP}"
        )
    raise ValueError(f"Unknown prompt mode: {mode}")


FUNC_ALIASES = {
    "Rank": "rank",
    "ZScore": "zscore",
    "Zscore": "zscore",
    "Mean": "mean",
    "Std": "std",
    "Delta": "delta",
    "TsRank": "tsrank",
    "TSRank": "tsrank",
    "Abs": "abs",
    "LogAbs": "logabs",
    "Neg": "neg",
}
BINARY_FUNC_ALIASES = {
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "div": "div",
}


def split_top_level_args(text: str) -> list[str] | None:
    args = []
    depth = 0
    start = 0
    for idx, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(text[start:idx].strip())
            start = idx + 1
    args.append(text[start:].strip())
    return args if len(args) == 2 and all(args) else None


def find_matching_paren(text: str, open_idx: int) -> int | None:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "(":
            depth += 1
        elif text[idx] == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def convert_binary_functions(text: str) -> str:
    pattern = re.compile(r"\b(Add|Sub|Mul|Div|add|sub|mul|div)\s*\(")
    while True:
        matches = list(pattern.finditer(text))
        if not matches:
            return text
        changed = False
        for match in reversed(matches):
            open_idx = text.find("(", match.start())
            close_idx = find_matching_paren(text, open_idx)
            if close_idx is None:
                continue
            args = split_top_level_args(text[open_idx + 1 : close_idx])
            if not args:
                continue
            op = BINARY_FUNC_ALIASES[match.group(1)]
            replacement = f"({args[0].strip()} {op} {args[1].strip()})"
            text = text[: match.start()] + replacement + text[close_idx + 1 :]
            changed = True
        if not changed:
            return text


def normalize_formula_candidate(text: str) -> str:
    text = text.strip().strip("`").strip()
    text = re.sub(r"^[-*\d.\s]+", "", text)
    text = re.sub(r"^(formula|expression|factor)\s*[:=]\s*", "", text, flags=re.IGNORECASE)
    text = text.replace("$", "")
    text = convert_binary_functions(text)
    for src, dst in FUNC_ALIASES.items():
        text = re.sub(rf"\b{re.escape(src)}\s*\(", f"{dst}(", text)
    return text


def formula_candidates(text: str) -> list[str]:
    raw = text.strip()
    if not raw:
        return []
    candidates = []
    in_code = False
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if not line:
            continue
        candidates.append(line)
        if in_code:
            candidates.append(line.strip("`"))
    candidates.append(raw)
    normalized = []
    seen = set()
    for item in candidates:
        item = normalize_formula_candidate(item)
        if item and item not in seen:
            normalized.append(item)
            seen.add(item)
    return normalized


def validate_formula(text: str, max_complexity: int) -> tuple[str | None, int | None]:
    candidates = formula_candidates(text)
    if not candidates:
        return None, None
    for candidate in candidates:
        try:
            expr = simplify_expr(parse_expr(candidate))
            complexity = expr_complexity(expr)
            if complexity > max_complexity:
                continue
            return str(expr), complexity
        except Exception:
            continue
    try:
        expr = simplify_expr(parse_expr(candidates[0]))
        complexity = expr_complexity(expr)
        if complexity > max_complexity:
            return None, None
        return str(expr), complexity
    except Exception:
        return None, None


def infer_input_device(model: torch.nn.Module) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        pass
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--prompts", default="category=liquidity_volume;complexity=medium;direction=1;|category=momentum_reversal;complexity=medium;direction=1;|category=valuation;complexity=low;direction=1;")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--sample-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-complexity", type=int, default=24)
    parser.add_argument("--max-attempts-multiplier", type=int, default=40)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--debug-invalid-samples", type=int, default=3)
    parser.add_argument("--worker-name", default="sample")
    parser.add_argument("--prompt-mode", default="raw", choices=["raw", "grammar"])
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--bnb-4bit-compute-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--bnb-4bit-quant-type", default="nf4")
    parser.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    parser.add_argument("--output", default="outputs/formula_generator/hf_samples/generated_candidates.csv")
    parser.add_argument("--top-output", default="outputs/formula_generator/hf_samples/generated_candidates.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    started_at = time.perf_counter()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer_source = args.adapter or args.model_name_or_path
    print(
        f"[{args.worker_name}] loading tokenizer={tokenizer_source} model={args.model_name_or_path} "
        f"adapter={args.adapter or 'none'} device={args.device} device_map={args.device_map}",
        flush=True,
    )
    tokenizer = load_tokenizer(resolve_model_path(tokenizer_source), args.trust_remote_code)
    tokenizer.padding_side = "left"
    args.use_lora = False
    model = load_model_with_optional_adapter(
        base_model=args.model_name_or_path,
        adapter_path=args.adapter,
        trust_remote_code=args.trust_remote_code,
        device=device,
        args=args,
        trainable_adapter=False,
    )
    model.eval()
    input_device = infer_input_device(model)
    prompts = parse_prompts(args.prompts)
    print(
        f"[{args.worker_name}] model ready input_device={input_device} prompts={len(prompts)} "
        f"target={args.num_samples} batch_size={args.sample_batch_size} max_new_tokens={args.max_new_tokens}",
        flush=True,
    )
    rows = []
    seen = set()
    attempts = 0
    invalid = 0
    invalid_debug_printed = 0
    duplicates = 0
    next_progress = max(1, args.progress_every)
    max_attempts = max(1, args.num_samples * args.max_attempts_multiplier)
    batch_size = max(1, args.sample_batch_size)
    while len(rows) < args.num_samples and attempts < max_attempts:
        current_batch_size = min(batch_size, max_attempts - attempts, args.num_samples - len(rows) + batch_size - 1)
        batch_prompts = [prompts[(attempts + offset) % len(prompts)] for offset in range(current_batch_size)]
        attempts += current_batch_size
        generation_prompts = [format_prompt(prompt, args.prompt_mode) for prompt in batch_prompts]
        encoded = tokenizer(generation_prompts, return_tensors="pt", padding=True)
        if input_device is not None:
            encoded = encoded.to(input_device)
        with torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                renormalize_logits=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prompt_token_len = encoded["input_ids"].shape[1]
        for row_idx, prompt in enumerate(batch_prompts):
            text = tokenizer.decode(output[row_idx][prompt_token_len:], skip_special_tokens=True)
            formula, complexity = validate_formula(text, args.max_complexity)
            if formula is None:
                invalid += 1
                if invalid_debug_printed < args.debug_invalid_samples:
                    print(f"[{args.worker_name}] invalid_sample_{invalid_debug_printed + 1}: {text[:500]!r}", flush=True)
                    invalid_debug_printed += 1
                continue
            if formula in seen:
                duplicates += 1
                continue
            seen.add(formula)
            rows.append({"expression": formula, "source": "hf_formula_generator", "prompt": prompt, "complexity": complexity})
            if len(rows) >= args.num_samples:
                break
        if attempts >= next_progress or len(rows) >= args.num_samples:
            elapsed = max(time.perf_counter() - started_at, 1e-9)
            print(
                f"[{args.worker_name}] progress valid={len(rows)}/{args.num_samples} attempts={attempts}/{max_attempts} "
                f"invalid={invalid} duplicate={duplicates} valid_rate={len(rows) / max(attempts, 1):.3f} "
                f"attempts_per_min={attempts / elapsed * 60:.1f}",
                flush=True,
            )
            while next_progress <= attempts:
                next_progress += max(1, args.progress_every)
    frame = pd.DataFrame(rows)
    output = resolve_path(args.output)
    ensure_dir(output.parent)
    frame.to_csv(output, index=False)
    top_output = resolve_path(args.top_output)
    ensure_dir(top_output.parent)
    top_output.write_text(json.dumps(frame.to_dict("records"), indent=2), encoding="utf-8")
    elapsed = max(time.perf_counter() - started_at, 1e-9)
    print(f"[{args.worker_name}] Saved {len(frame)} HF generated formulas to {output}", flush=True)
    print(f"[{args.worker_name}] Saved HF generated formula JSON to {top_output}", flush=True)
    print(
        f"[{args.worker_name}] done elapsed_min={elapsed / 60:.2f} attempts={attempts} "
        f"valid_rate={len(frame) / max(attempts, 1):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
