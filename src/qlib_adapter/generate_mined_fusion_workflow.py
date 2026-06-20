from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.config import resolve_path
from src.utils import ensure_dir


ALPHA_FEATURES = [
    "RESI5",
    "WVMA5",
    "RSQR5",
    "KLEN",
    "RSQR10",
    "CORR5",
    "CORD5",
    "CORR10",
    "ROC60",
    "RESI10",
    "VSTD5",
    "RSQR60",
    "CORR60",
    "WVMA60",
    "STD5",
    "RSQR20",
    "CORD60",
    "CORD10",
    "CORR20",
    "KLOW",
]

STATIC_NAMES = [
    "turnover_rate",
    "volume_ratio",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "total_mv",
    "circ_mv",
    "net_mf_amount",
]


def mined_count(path: str | Path, top_k: int) -> int:
    path = resolve_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    count = 0
    seen = set()
    for item in data:
        expr = item.get("deploy_expression") or item.get("expression")
        if not expr or expr in seen:
            continue
        seen.add(expr)
        count += 1
        if count >= top_k:
            break
    return count


def load_alpha_features(path: str | Path | None, fallback: list[str]) -> list[str]:
    if path is None:
        return list(fallback)
    path = resolve_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list) and all(isinstance(item, str) for item in data):
        return list(dict.fromkeys(data))
    if isinstance(data, list):
        features = []
        for item in data:
            if isinstance(item, dict):
                value = item.get("feature") or item.get("name")
                if value:
                    features.append(str(value))
        return list(dict.fromkeys(features))
    raise ValueError(f"Unsupported alpha feature file format: {path}")


def make_config(args: argparse.Namespace) -> dict:
    encoder = args.encoder.lower()
    if encoder not in {"gru", "transformer"}:
        raise ValueError("--encoder must be gru or transformer")

    alpha_features = load_alpha_features(args.alpha_features_file, ALPHA_FEATURES)
    n_mined = mined_count(args.mined_factors, args.mined_top_k)
    static_dim = len(STATIC_NAMES) + n_mined
    feature_cols = alpha_features + STATIC_NAMES + [f"{args.mined_prefix}{i:03d}" for i in range(n_mined)]

    model_kwargs = {
        "seq_feature_dim": len(alpha_features),
        "static_feature_dim": static_dim,
        "seq_encoder": encoder,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "n_epochs": args.n_epochs,
        "lr": args.lr,
        "early_stop": args.early_stop,
        "batch_size": args.batch_size,
        "metric": "loss",
        "loss": args.loss,
        "optimizer": args.optimizer,
        "n_jobs": args.n_jobs,
        "prefetch_factor": args.prefetch_factor,
        "GPU": args.gpu,
        "eval_train": False,
    }
    if args.init_checkpoint:
        model_kwargs["init_checkpoint"] = str(resolve_path(args.init_checkpoint))
        model_kwargs["finetune_mode"] = args.finetune_mode
    if encoder == "transformer":
        model_kwargs["nhead"] = args.nhead

    data_handler_config = {
        "start_time": args.data_start,
        "end_time": args.data_end,
        "fit_start_time": args.train_start,
        "fit_end_time": args.train_end,
        "instruments": args.market,
        "infer_processors": [
            {"class": "FilterCol", "kwargs": {"fields_group": "feature", "col_list": feature_cols}},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
        ],
        "learn_processors": [
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
        ],
        "alpha_features": alpha_features,
        "mined_factor_path": str(resolve_path(args.mined_factors)),
        "mined_top_k": n_mined,
        "mined_prefix": args.mined_prefix,
        "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
    }

    port_analysis_config = {
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": "<PRED>", "topk": args.topk, "n_drop": args.n_drop},
        },
        "backtest": {
            "start_time": args.test_start,
            "end_time": args.backtest_end,
            "account": args.account,
            "benchmark": args.benchmark,
            "exchange_kwargs": {
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": args.open_cost,
                "close_cost": args.close_cost,
                "min_cost": args.min_cost,
            },
        },
    }

    return {
        "sys": {"rel_path": ["../.."]},
        "qlib_init": {"provider_uri": args.provider_uri, "region": "cn"},
        "market": args.market,
        "benchmark": args.benchmark,
        "fusion_feature_cols": feature_cols,
        "task": {
            "model": {
                "class": "MultiSourceFusionModel",
                "module_path": "src.qlib_models.fusion_model",
                "kwargs": model_kwargs,
            },
            "dataset": {
                "class": "TSDatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "MultiSourceAlpha158Handler",
                        "module_path": "src.qlib_models.fusion_handler",
                        "kwargs": data_handler_config,
                    },
                    "segments": {
                        "train": [args.train_start, args.train_end],
                        "valid": [args.valid_start, args.valid_end],
                        "test": [args.test_start, args.data_end],
                    },
                    "step_len": args.step_len,
                },
            },
            "record": [
                {"class": "SignalRecord", "module_path": "qlib.workflow.record_temp", "kwargs": {"model": "<MODEL>", "dataset": "<DATASET>"}},
                {"class": "SigAnaRecord", "module_path": "qlib.workflow.record_temp", "kwargs": {"ana_long_short": False, "ann_scaler": 252}},
                {"class": "PortAnaRecord", "module_path": "qlib.workflow.record_temp", "kwargs": {"config": port_analysis_config}},
            ],
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--mined-factors", default="outputs/factors/genetic_postprocess/selected_expressions.json")
    parser.add_argument("--mined-top-k", type=int, default=30)
    parser.add_argument("--mined-prefix", default="MINED")
    parser.add_argument("--alpha-features-file", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--provider-uri", default="qlib_data/aifinal_cn")
    parser.add_argument("--market", default="a_stock")
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--valid-start", default="2024-01-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--backtest-end", default="2026-05-21")
    parser.add_argument("--step-len", type=int, default=60)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--n-epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--early-stop", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    parser.add_argument("--loss", default="mse")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--gpu", default="0", help="GPU id or comma-separated ids, e.g. 0 or 0,1. Use -1 for CPU.")
    parser.add_argument("--init-checkpoint", default=None, help="Optional params.pkl or state_dict checkpoint to initialize/fine-tune from.")
    parser.add_argument("--finetune-mode", choices=["all", "full", "head", "head_gate", "static_head"], default="all")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--n-drop", type=int, default=3)
    parser.add_argument("--account", type=float, default=1_000_000)
    parser.add_argument("--open-cost", type=float, default=0.0003)
    parser.add_argument("--close-cost", type=float, default=0.0013)
    parser.add_argument("--min-cost", type=float, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = resolve_path(
        args.output
        or f"outputs/qlib_workflows/workflow_config_mined_fusion_{args.encoder}.yaml"
    )
    ensure_dir(output.parent)
    config = make_config(args)
    output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Saved mined fusion workflow to {output}")
    handler = config["task"]["dataset"]["kwargs"]["handler"]["kwargs"]
    print(
        f"encoder={args.encoder} alpha_top_k={len(handler['alpha_features'])} "
        f"mined_top_k={handler['mined_top_k']}"
    )


if __name__ == "__main__":
    main()
