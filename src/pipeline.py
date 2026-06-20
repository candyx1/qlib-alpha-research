from __future__ import annotations

from .features import build_features
from .io import load_optional_tables, load_price_data, merge_optional_tables
from .universe import filter_universe


def prepare_feature_frame(config: dict):
    price = load_price_data(config)
    optional = load_optional_tables(config)
    merged = merge_optional_tables(price, optional)
    filtered = filter_universe(merged, config)
    return build_features(filtered, config)

