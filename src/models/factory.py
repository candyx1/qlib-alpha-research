from __future__ import annotations

from torch import nn

from .base import GRUBaseline, LSTMBaseline, MLPBaseline


def build_model(config: dict, feature_size: int) -> nn.Module:
    model_cfg = config["model"]
    feature_cfg = config["features"]
    name = str(model_cfg.get("name", "gru_baseline")).lower()
    window_size = int(feature_cfg["window_size"])
    hidden_size = int(model_cfg.get("hidden_size", 64))
    dropout = float(model_cfg.get("dropout", 0.1))

    if name == "mlp_baseline":
        return MLPBaseline(window_size, feature_size, hidden_size=max(hidden_size, 32), dropout=dropout)
    if name == "gru_baseline":
        return GRUBaseline(
            feature_size=feature_size,
            hidden_size=hidden_size,
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=dropout,
        )
    if name == "lstm_baseline":
        return LSTMBaseline(
            feature_size=feature_size,
            hidden_size=hidden_size,
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=dropout,
        )
    if name == "custom":
        from .custom import CustomModel

        return CustomModel(window_size=window_size, feature_size=feature_size, **model_cfg)

    raise ValueError(f"Unknown model.name: {name}")
