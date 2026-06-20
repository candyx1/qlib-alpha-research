from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.config import resolve_path
from src.factor_mining.formula_generator_model import FormulaTransformerLM, init_weights, sequence_logprob
from src.factor_mining.formula_tokenizer import FormulaTokenizer
from src.utils import ensure_dir


SEP = "\n"


class SFTDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer: FormulaTokenizer, max_len: int):
        self.rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        prompt = row["input"] + SEP
        text = prompt + row["output"]
        ids = self.tokenizer.encode(text)
        prompt_ids = self.tokenizer.encode(prompt, add_eos=False)
        ids = ids[: self.max_len]
        prompt_len = min(len(prompt_ids), len(ids))
        prompt_mask = [1 if i < prompt_len else 0 for i in range(len(ids))]
        return make_item(ids, prompt_mask, self.tokenizer.pad_id, self.max_len)


class PreferenceDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer: FormulaTokenizer, max_len: int):
        self.rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def encode_pair(self, prompt: str, formula: str) -> dict[str, torch.Tensor]:
        prompt_text = prompt + SEP
        ids = self.tokenizer.encode(prompt_text + formula)
        prompt_ids = self.tokenizer.encode(prompt_text, add_eos=False)
        ids = ids[: self.max_len]
        prompt_len = min(len(prompt_ids), len(ids))
        prompt_mask = [1 if i < prompt_len else 0 for i in range(len(ids))]
        return make_item(ids, prompt_mask, self.tokenizer.pad_id, self.max_len)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        chosen = self.encode_pair(row["condition"], row["chosen"])
        rejected = self.encode_pair(row["condition"], row["rejected"])
        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "chosen_prompt_mask": chosen["prompt_mask"],
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
            "rejected_prompt_mask": rejected["prompt_mask"],
        }


def make_item(ids: list[int], prompt_mask: list[int], pad_id: int, max_len: int) -> dict[str, torch.Tensor]:
    attn = [1] * len(ids)
    if len(ids) < max_len:
        pad = [pad_id] * (max_len - len(ids))
        ids = ids + pad
        attn = attn + [0] * len(pad)
        prompt_mask = prompt_mask + [0] * len(pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "prompt_mask": torch.tensor(prompt_mask, dtype=torch.long),
    }


def load_checkpoint(path: str | Path, device: torch.device):
    payload = torch.load(resolve_path(path), map_location=device)
    tokenizer = FormulaTokenizer(payload["vocab"])
    model = FormulaTransformerLM(vocab_size=len(tokenizer.vocab), **payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, tokenizer, payload["model_kwargs"]


def save_checkpoint(path: Path, model: FormulaTransformerLM, tokenizer: FormulaTokenizer, model_kwargs: dict, args: argparse.Namespace) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": tokenizer.vocab,
            "model_kwargs": model_kwargs,
            "args": vars(args),
        },
        path,
    )


def train_sft(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = FormulaTokenizer.load(args.tokenizer)
    model_kwargs = {
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_layers": args.num_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "max_len": args.max_len,
    }
    model = FormulaTransformerLM(vocab_size=len(tokenizer.vocab), **model_kwargs).to(device)
    model.apply(init_weights)
    ds = SFTDataset(resolve_path(args.sft_data), tokenizer, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.n_jobs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_dir = ensure_dir(resolve_path(args.output_dir))
    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            prompt_mask = batch["prompt_mask"].to(device)
            logits = model(input_ids, attn)
            labels = input_ids[:, 1:].contiguous()
            pred = logits[:, :-1, :].contiguous()
            loss_mask = (labels != tokenizer.pad_id) & (prompt_mask[:, 1:] == 0)
            loss = F.cross_entropy(pred.view(-1, pred.size(-1)), labels.view(-1), reduction="none")
            loss = (loss.view_as(labels) * loss_mask).sum() / loss_mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(len(losses), 1)
        print(f"epoch={epoch} sft_loss={mean_loss:.6f}")
        if mean_loss < best_loss:
            best_loss = mean_loss
            save_checkpoint(output_dir / "sft_best.pt", model, tokenizer, model_kwargs, args)
    save_checkpoint(output_dir / "sft_last.pt", model, tokenizer, model_kwargs, args)
    tokenizer.save(output_dir / "tokenizer.json")


def train_dpo(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tokenizer, model_kwargs = load_checkpoint(args.init_checkpoint, device)
    ref_model = None
    if args.reference_checkpoint:
        ref_model, _, _ = load_checkpoint(args.reference_checkpoint, device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    ds = PreferenceDataset(resolve_path(args.preference_data), tokenizer, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.n_jobs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    output_dir = ensure_dir(resolve_path(args.output_dir))
    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            chosen_ids = batch["chosen_input_ids"].to(device)
            chosen_attn = batch["chosen_attention_mask"].to(device)
            chosen_prompt = batch["chosen_prompt_mask"].to(device)
            rejected_ids = batch["rejected_input_ids"].to(device)
            rejected_attn = batch["rejected_attention_mask"].to(device)
            rejected_prompt = batch["rejected_prompt_mask"].to(device)
            chosen_lp = sequence_logprob(model, chosen_ids, chosen_ids, chosen_prompt, tokenizer.pad_id)
            rejected_lp = sequence_logprob(model, rejected_ids, rejected_ids, rejected_prompt, tokenizer.pad_id)
            margin = chosen_lp - rejected_lp
            if ref_model is not None:
                with torch.no_grad():
                    ref_chosen = sequence_logprob(ref_model, chosen_ids, chosen_ids, chosen_prompt, tokenizer.pad_id)
                    ref_rejected = sequence_logprob(ref_model, rejected_ids, rejected_ids, rejected_prompt, tokenizer.pad_id)
                margin = margin - (ref_chosen - ref_rejected)
            loss = -F.logsigmoid(args.beta * margin).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(len(losses), 1)
        print(f"epoch={epoch} dpo_loss={mean_loss:.6f}")
        if mean_loss < best_loss:
            best_loss = mean_loss
            save_checkpoint(output_dir / "dpo_best.pt", model, tokenizer, model_kwargs, args)
    save_checkpoint(output_dir / "dpo_last.pt", model, tokenizer, model_kwargs, args)
    tokenizer.save(output_dir / "tokenizer.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sft", "dpo"], required=True)
    parser.add_argument("--sft-data", default="outputs/formula_generator/sft_data/sft.jsonl")
    parser.add_argument("--preference-data", default="outputs/formula_generator/pref_data/preference.jsonl")
    parser.add_argument("--tokenizer", default="outputs/formula_generator/sft_data/tokenizer.json")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--reference-checkpoint", default=None)
    parser.add_argument("--output-dir", default="outputs/formula_generator/checkpoints")
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--n-jobs", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "sft":
        train_sft(args)
    else:
        if args.init_checkpoint is None:
            raise ValueError("--init-checkpoint is required for DPO.")
        train_dpo(args)


if __name__ == "__main__":
    main()
