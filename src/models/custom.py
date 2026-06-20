from __future__ import annotations

import torch

from .base import StockScoringModel


class CustomModel(StockScoringModel):
    """Replace this with Transformer, graph model, or multimodal model later."""

    def __init__(self, window_size: int, feature_size: int, **kwargs):
        super().__init__()
        self.window_size = window_size
        self.feature_size = feature_size
        raise NotImplementedError(
            "CustomModel is a reserved interface. Implement it before setting model.name=custom."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

