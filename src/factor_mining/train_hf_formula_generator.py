from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.config import resolve_path
from src.utils import ensure_dir


SEP = "\n"


def require_transformers():
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "HuggingFace backend requires transformers. Install it in the qlib env, e.g. "
            "`pip install transformers accelerate`."
        ) from exc
    return AutoModelForCausalLM, AutoTokenizer


def require_peft():
    try:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise ImportError(
            "LoRA/QLoRA requires peft. Install it in the qlib env, e.g. "
            "`pip install peft bitsandbytes accelerate`."
        ) from exc
    return LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training


def require_bitsandbytes_config():
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError("QLoRA requires a recent transformers with BitsAndBytesConfig.") from exc
    return BitsAndBytesConfig


def load_tokenizer(model_name_or_path: str, trust_remote_code: bool):
    _, AutoTokenizer = require_transformers()
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def resolve_model_path(path: str) -> str:
    local = resolve_path(path)
    return str(local) if local.exists() else path


def load_model(model_name_or_path: str, trust_remote_code: bool, device: torch.device, args: argparse.Namespace | None = None):
    AutoModelForCausalLM, _ = require_transformers()
    model_path = resolve_model_path(model_name_or_path)
    load_kwargs = {"trust_remote_code": trust_remote_code}
    if args is not None and (args.load_in_4bit or args.load_in_8bit):
        BitsAndBytesConfig = require_bitsandbytes_config()
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=bool(args.load_in_4bit),
            load_in_8bit=bool(args.load_in_8bit),
            bnb_4bit_compute_dtype=getattr(torch, args.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=bool(args.bnb_4bit_use_double_quant),
        )
        load_kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.config.pad_token_id = model.config.pad_token_id or model.config.eos_token_id
    if args is None or (not args.load_in_4bit and not args.load_in_8bit):
        model = model.to(device)
    return model


def move_batch(batch: dict[str, torch.Tensor], model, device: torch.device) -> dict[str, torch.Tensor]:
    if hasattr(model, "hf_device_map"):
        return batch
    return {key: value.to(device) for key, value in batch.items()}


def apply_lora(model, args: argparse.Namespace):
    if not args.use_lora:
        return model
    LoraConfig, _, get_peft_model, prepare_model_for_kbit_training = require_peft()
    if args.load_in_4bit or args.load_in_8bit:
        model = prepare_model_for_kbit_training(model)
    target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules or None,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def load_model_with_optional_adapter(
    base_model: str,
    adapter_path: str | None,
    trust_remote_code: bool,
    device: torch.device,
    args: argparse.Namespace,
    trainable_adapter: bool,
):
    model = load_model(base_model, trust_remote_code, device, args)
    if adapter_path:
        _, PeftModel, _, _ = require_peft()
        adapter = resolve_model_path(adapter_path)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable_adapter)
        if not (args.load_in_4bit or args.load_in_8bit):
            model = model.to(device)
    elif trainable_adapter and args.use_lora:
        model = apply_lora(model, args)
    return model


class HFSFTDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_len: int):
        self.rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        prompt = row["input"] + SEP
        full = prompt + row["output"]
        enc = self.tokenizer(full, max_length=self.max_len, truncation=True, padding="max_length", return_tensors="pt")
        prompt_enc = self.tokenizer(prompt, max_length=self.max_len, truncation=True, padding=False, return_tensors="pt")
        labels = enc["input_ids"].squeeze(0).clone()
        prompt_len = min(prompt_enc["input_ids"].shape[1], labels.shape[0])
        labels[:prompt_len] = -100
        labels[enc["attention_mask"].squeeze(0) == 0] = -100
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": labels,
        }


class HFPreferenceDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_len: int):
        self.rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def encode(self, prompt: str, formula: str) -> dict[str, torch.Tensor]:
        prompt_text = prompt + SEP
        full = prompt_text + formula
        enc = self.tokenizer(full, max_length=self.max_len, truncation=True, padding="max_length", return_tensors="pt")
        prompt_enc = self.tokenizer(prompt_text, max_length=self.max_len, truncation=True, padding=False, return_tensors="pt")
        labels = enc["input_ids"].squeeze(0).clone()
        prompt_len = min(prompt_enc["input_ids"].shape[1], labels.shape[0])
        response_mask = torch.ones_like(labels, dtype=torch.bool)
        response_mask[:prompt_len] = False
        response_mask[enc["attention_mask"].squeeze(0) == 0] = False
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "response_mask": response_mask,
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        chosen = self.encode(row["condition"], row["chosen"])
        rejected = self.encode(row["condition"], row["rejected"])
        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "chosen_response_mask": chosen["response_mask"],
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
            "rejected_response_mask": rejected["response_mask"],
        }


def sequence_logprob(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    mask = response_mask[:, 1:]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    denom = mask.sum(dim=1).clamp_min(1)
    return (logp * mask).sum(dim=1) / denom


def train_sft(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer(resolve_model_path(args.model_name_or_path), args.trust_remote_code)
    model = load_model_with_optional_adapter(
        base_model=args.model_name_or_path,
        adapter_path=args.init_adapter,
        trust_remote_code=args.trust_remote_code,
        device=device,
        args=args,
        trainable_adapter=True,
    )
    ds = HFSFTDataset(resolve_path(args.sft_data), tokenizer, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.n_jobs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_dir = ensure_dir(resolve_path(args.output_dir))
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            batch = move_batch(batch, model, device)
            out = model(**batch)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(len(losses), 1)
        print(f"epoch={epoch} hf_sft_loss={mean_loss:.6f}")
        if mean_loss < best:
            best = mean_loss
            model.save_pretrained(output_dir / "sft_best")
            tokenizer.save_pretrained(output_dir / "sft_best")
    model.save_pretrained(output_dir / "sft_last")
    tokenizer.save_pretrained(output_dir / "sft_last")


def train_dpo(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    init_adapter = args.init_adapter or args.init_model_name_or_path
    ref_adapter = args.reference_adapter or args.reference_model_name_or_path or init_adapter
    tokenizer_source = init_adapter if init_adapter else args.model_name_or_path
    tokenizer = load_tokenizer(resolve_model_path(tokenizer_source), args.trust_remote_code)
    model = load_model_with_optional_adapter(
        base_model=args.model_name_or_path,
        adapter_path=init_adapter,
        trust_remote_code=args.trust_remote_code,
        device=device,
        args=args,
        trainable_adapter=True,
    )
    ref_model = load_model_with_optional_adapter(
        base_model=args.model_name_or_path,
        adapter_path=ref_adapter,
        trust_remote_code=args.trust_remote_code,
        device=device,
        args=args,
        trainable_adapter=False,
    )
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)
    ds = HFPreferenceDataset(resolve_path(args.preference_data), tokenizer, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.n_jobs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_dir = ensure_dir(resolve_path(args.output_dir))
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            batch = move_batch(batch, model, device)
            chosen_lp = sequence_logprob(model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_response_mask"])
            rejected_lp = sequence_logprob(model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_response_mask"])
            with torch.no_grad():
                ref_chosen = sequence_logprob(ref_model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_response_mask"])
                ref_rejected = sequence_logprob(ref_model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_response_mask"])
            margin = (chosen_lp - rejected_lp) - (ref_chosen - ref_rejected)
            loss = -F.logsigmoid(args.beta * margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(len(losses), 1)
        print(f"epoch={epoch} hf_dpo_loss={mean_loss:.6f}")
        if mean_loss < best:
            best = mean_loss
            model.save_pretrained(output_dir / "dpo_best")
            tokenizer.save_pretrained(output_dir / "dpo_best")
    model.save_pretrained(output_dir / "dpo_last")
    tokenizer.save_pretrained(output_dir / "dpo_last")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sft", "dpo"], required=True)
    parser.add_argument("--model-name-or-path", default="distilgpt2")
    parser.add_argument("--init-model-name-or-path", default=None)
    parser.add_argument("--reference-model-name-or-path", default=None)
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--reference-adapter", default=None)
    parser.add_argument("--sft-data", default="outputs/formula_generator/sft_data/sft.jsonl")
    parser.add_argument("--preference-data", default="outputs/formula_generator/pref_data/preference.jsonl")
    parser.add_argument("--output-dir", default="outputs/formula_generator/hf_checkpoints")
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--n-jobs", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--bnb-4bit-compute-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--bnb-4bit-quant-type", default="nf4")
    parser.add_argument("--bnb-4bit-use-double-quant", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names. For GPT2-like models use c_attn,c_proj,c_fc.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "sft":
        train_sft(args)
    else:
        train_dpo(args)


if __name__ == "__main__":
    main()
