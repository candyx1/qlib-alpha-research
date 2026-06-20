from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config, resolve_path
from .dataset import StockWindowDataset, split_by_date
from .metrics import direction_accuracy, ic_summary
from .models import build_model
from .pipeline import prepare_feature_frame
from .utils import ensure_dir, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> float:
    model.train(train)
    total_loss = 0.0
    total_count = 0
    for batch in tqdm(loader, leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        with torch.set_grad_enabled(train):
            score = model(x)
            loss = criterion(score, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * len(y)
        total_count += len(y)
    return total_loss / max(total_count, 1)


def predict_loader(model, loader, device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            score = model(batch["x"].to(device)).cpu().numpy()
            label = batch["y"].cpu().numpy()
            for code, date, s, y in zip(batch["ts_code"], batch["trade_date"], score, label):
                rows.append({"ts_code": code, "trade_date": date, "score": float(s), "label": float(y)})
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config(parse_args().config)
    set_seed(int(config["project"]["seed"]))
    output_dir = ensure_dir(resolve_path(config["project"]["output_dir"]))
    model_dir = ensure_dir(output_dir / "models")
    pred_dir = ensure_dir(output_dir / "predictions")

    frame, feature_cols = prepare_feature_frame(config)
    train_frame, valid_frame = split_by_date(frame, config)
    window_size = int(config["features"]["window_size"])
    train_ds = StockWindowDataset(train_frame, feature_cols, window_size)
    valid_ds = StockWindowDataset(valid_frame, feature_cols, window_size)
    if not train_ds or not valid_ds:
        raise RuntimeError("Empty train/valid dataset. Check dates, data path, and window_size.")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
    )

    device = get_device(config["training"]["device"])
    model = build_model(config, feature_size=len(feature_cols)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )

    best_valid = float("inf")
    patience = int(config["training"]["early_stop_patience"])
    bad_epochs = 0
    history = []
    best_path = model_dir / "best_model.pt"

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        valid_loss = run_epoch(model, valid_loader, criterion, optimizer, device, train=False)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        print(f"epoch={epoch} train_loss={train_loss:.6f} valid_loss={valid_loss:.6f}")

        if valid_loss < best_valid:
            best_valid = valid_loss
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "feature_cols": feature_cols,
                    "config": config,
                    "window_size": window_size,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    valid_scores = predict_loader(model, valid_loader, device)
    valid_scores.to_csv(pred_dir / "valid_scores.csv", index=False)

    summary = ic_summary(valid_scores)
    summary["direction_accuracy"] = direction_accuracy(valid_scores)
    summary["best_valid_loss"] = best_valid
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

