from __future__ import annotations

import math

import torch
from torch import nn


class FormulaTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.10,
        max_len: int = 256,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_len={self.max_len}")
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool), diagonal=1)
        key_padding = attention_mask == 0 if attention_mask is not None else None
        x = self.encoder(x, mask=causal, src_key_padding_mask=key_padding)
        return self.head(self.norm(x))


def sequence_logprob(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    prompt_mask: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    logits = model(input_ids)
    logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
    target = labels[:, 1:]
    mask = (target != pad_id) & (prompt_mask[:, 1:] == 0)
    gathered = logp.gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    denom = mask.sum(dim=1).clamp_min(1)
    return (gathered * mask).sum(dim=1) / denom


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
