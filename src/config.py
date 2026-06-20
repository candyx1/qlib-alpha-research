from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"seed": 42, "output_dir": "outputs"},
    "data": {
        "price_path": "data/prices",
        "optional_paths": [],
        "date_column": "trade_date",
        "code_column": "ts_code",
        "start_date": None,
        "end_date": None,
        "train_end_date": "2024-12-31",
        "valid_start_date": "2025-01-01",
        "valid_end_date": "2025-12-31",
        "exclude_st": True,
        "exclude_bj": True,
    },
    "features": {
        "window_size": 30,
        "label_horizon": 1,
        "label_mode": "next_return",
        "cross_sectional_zscore": True,
        "columns": [],
    },
    "model": {"name": "gru_baseline", "hidden_size": 64, "num_layers": 2, "dropout": 0.1},
    "training": {
        "epochs": 20,
        "batch_size": 512,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "num_workers": 0,
        "loss": "mse",
        "device": "auto",
        "early_stop_patience": 5,
    },
    "backtest": {
        "initial_cash": 1_000_000,
        "hold_count": 20,
        "replace_count": 3,
        "fee_rate": 0.0003,
        "price_column": "close",
        "score_file": "outputs/predictions/valid_scores.csv",
    },
}


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    return deep_update(DEFAULT_CONFIG, user_config)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return project_root() / path

