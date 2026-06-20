from __future__ import annotations

import argparse

import pandas as pd
import torch

from .config import load_config, resolve_path
from .dataset import latest_windows
from .models import build_model
from .pipeline import prepare_feature_frame
from .utils import ensure_dir, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default="outputs/models/best_model.pt")
    parser.add_argument("--date", default=None, help="Use data up to this date, e.g. 2026-06-01.")
    parser.add_argument("--output", default="outputs/predictions/latest_scores.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(resolve_path(args.checkpoint), map_location="cpu")
    feature_cols = checkpoint["feature_cols"]
    window_size = int(checkpoint["window_size"])

    frame, _ = prepare_feature_frame(config)
    if args.date:
        frame = frame.loc[frame["trade_date"] <= pd.Timestamp(args.date)]

    windows = latest_windows(frame, feature_cols, window_size)
    if windows.empty:
        raise RuntimeError("No valid latest windows were built. Check date and data coverage.")

    device = get_device(config["training"]["device"])
    model = build_model(checkpoint["config"], feature_size=len(feature_cols)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    scores = []
    with torch.no_grad():
        for _, row in windows.iterrows():
            x = torch.tensor(row["x"], dtype=torch.float32, device=device).unsqueeze(0)
            score = float(model(x).cpu().item())
            scores.append({"ts_code": row["ts_code"], "trade_date": row["trade_date"], "score": score})

    out = pd.DataFrame(scores).sort_values("score", ascending=False)
    output = resolve_path(args.output)
    ensure_dir(output.parent)
    out.to_csv(output, index=False)
    print(f"Saved {len(out)} scores to {output}")


if __name__ == "__main__":
    main()

