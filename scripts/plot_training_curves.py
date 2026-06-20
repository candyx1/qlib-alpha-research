from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_PATTERNS = (
    "loss",
    "valid_loss",
    "val_loss",
    "train_loss",
    "IC",
    "RankIC",
    "ic",
    "rankic",
)


def read_mlflow_metric(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            timestamp = int(float(parts[0]))
            value = float(parts[1])
            step = int(float(parts[2])) if len(parts) >= 3 else len(rows)
        except ValueError:
            continue
        rows.append({"step": step, "value": value, "timestamp": timestamp})
    return pd.DataFrame(rows)


def collect_metric_files(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    if root.is_file():
        return [root]

    metric_files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(token.lower() in path.name.lower() for token in patterns):
            metric_files.append(path)
    return sorted(metric_files)


def plot_metric_file(metric_file: Path, output_dir: Path, root: Path) -> Path | None:
    df = read_mlflow_metric(metric_file)
    if df.empty:
        return None

    metric_name = metric_file.name
    rel_parent = metric_file.parent.relative_to(root) if metric_file.parent.is_relative_to(root) else metric_file.parent.name
    safe_parent = str(rel_parent).replace("\\", "_").replace("/", "_").replace(":", "_")
    safe_name = metric_name.replace("\\", "_").replace("/", "_").replace(":", "_")
    output_path = output_dir / f"{safe_parent}_{safe_name}.png"

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    ax.plot(df["step"], df["value"], marker="o", linewidth=1.8, markersize=3.5)
    ax.set_title(metric_name)
    ax.set_xlabel("epoch / step")
    ax.set_ylabel("metric value")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MLflow/Qlib training metric curves.")
    parser.add_argument("--input", required=True, help="MLflow run dir, metrics dir, or one metric file.")
    parser.add_argument("--output-dir", default="docs/assets/training_curves", help="Directory for PNG figures.")
    parser.add_argument(
        "--patterns",
        default=",".join(DEFAULT_PATTERNS),
        help="Comma-separated filename tokens to plot.",
    )
    args = parser.parse_args()

    root = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    patterns = tuple(item.strip() for item in args.patterns.split(",") if item.strip())

    metric_files = collect_metric_files(root, patterns)
    if not metric_files:
        raise SystemExit(f"No metric files found under {root}")

    written = []
    for metric_file in metric_files:
        output_path = plot_metric_file(metric_file, output_dir, root if root.is_dir() else root.parent)
        if output_path is not None:
            written.append(output_path)

    if not written:
        raise SystemExit("Metric files were found, but none matched the MLflow metric text format.")

    print("Generated figures:")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
