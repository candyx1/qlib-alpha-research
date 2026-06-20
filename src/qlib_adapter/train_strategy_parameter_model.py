from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.qlib_models.portfolio_model import (
    HeuristicStrategyParameterModel,
    MarketState,
    ObjectiveConfig,
    PortfolioConstraints,
    DEFAULT_NEUTRALIZE_EXPOSURE_TEXT,
    ScoreCalibrator,
    StrategyParameterNet,
    state_feature_vector,
)

_WORKER_PRED: pd.Series | None = None
_WORKER_STRATEGY = None
_WORKER_CONSTRAINTS: PortfolioConstraints | None = None
_WORKER_OBJECTIVE: ObjectiveConfig | None = None
_WORKER_CALIBRATOR: ScoreCalibrator | None = None
_WORKER_TEACHER: HeuristicStrategyParameterModel | None = None
_WORKER_POSITION = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri", default="qlib_data/aifinal_cn")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--output", default="outputs/strategy_param_model/param_model.pt")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--sample-step", type=int, default=5)
    parser.add_argument("--risk-window", type=int, default=60)
    parser.add_argument(
        "--neutralize",
        "--neutralize-exposures",
        dest="neutralize_exposures",
        default="default",
        help=(
            "Comma-separated exposure names for score neutralization. "
            f"Use default ({DEFAULT_NEUTRALIZE_EXPOSURE_TEXT}), or none/off to disable."
        ),
    )
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--mp-context", choices=["auto", "fork", "spawn", "forkserver"], default="auto")
    return parser.parse_args()


def to_unit_targets(params, constraints: PortfolioConstraints, objective: ObjectiveConfig) -> np.ndarray:
    return np.array(
        [
            (params.risk_degree - constraints.min_risk_degree)
            / max(constraints.max_risk_degree - constraints.min_risk_degree, 1e-12),
            (params.alpha_weight - 0.25) / 2.75,
            params.variance_aversion / 2.0,
            params.cvar_aversion / 6.0,
            params.turnover_penalty / 1.5,
            params.concentration_penalty / 0.5,
            params.exposure_penalty / 0.5,
            (params.max_daily_turnover - 0.10) / 0.50,
        ],
        dtype=np.float32,
    ).clip(0.0, 1.0)


def normalize_torch_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized == "gpu":
        normalized = "cuda:0"
    elif normalized == "cuda":
        normalized = "cuda:0"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device {device!r}, but torch.cuda.is_available() is False. "
            "Use --device cpu, or install a PyTorch build matching the GPU driver."
        )
    return normalized


def install_qlib_test_config() -> None:
    if "qlib.tests.config" not in sys.modules:
        tests_pkg = types.ModuleType("qlib.tests")
        config_mod = types.ModuleType("qlib.tests.config")
        config_mod.CSI300_BENCH = "SH000300"
        sys.modules.setdefault("qlib.tests", tests_pkg)
        sys.modules["qlib.tests.config"] = config_mod


def init_sample_worker(provider_uri: str, pred_path: str, risk_window: int, neutralize_exposures: str) -> None:
    global _WORKER_PRED
    global _WORKER_STRATEGY
    global _WORKER_CONSTRAINTS
    global _WORKER_OBJECTIVE
    global _WORKER_CALIBRATOR
    global _WORKER_TEACHER
    global _WORKER_POSITION

    install_qlib_test_config()
    import qlib
    from qlib.config import REG_CN
    from qlib.backtest.position import Position
    from src.qlib_models.strategy import FullPortfolioStrategy

    qlib.init(provider_uri=provider_uri, region=REG_CN)
    pred = pd.read_pickle(pred_path)
    if isinstance(pred, pd.DataFrame):
        pred = pred.iloc[:, 0]
    _WORKER_PRED = pred.sort_index()
    _WORKER_STRATEGY = FullPortfolioStrategy(
        signal=_WORKER_PRED,
        risk_window=risk_window,
        neutralize_exposures=neutralize_exposures,
        only_tradable=False,
    )
    _WORKER_CONSTRAINTS = _WORKER_STRATEGY.policy.constraints
    _WORKER_OBJECTIVE = _WORKER_STRATEGY.policy.objective
    _WORKER_CALIBRATOR = _WORKER_STRATEGY.policy.score_calibrator
    _WORKER_TEACHER = HeuristicStrategyParameterModel()
    _WORKER_POSITION = Position(cash=1_000_000)


def build_training_sample(date_value) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    assert _WORKER_PRED is not None
    assert _WORKER_STRATEGY is not None
    assert _WORKER_CONSTRAINTS is not None
    assert _WORKER_OBJECTIVE is not None
    assert _WORKER_CALIBRATOR is not None
    assert _WORKER_TEACHER is not None
    assert _WORKER_POSITION is not None

    try:
        date = pd.Timestamp(date_value)
        score = _WORKER_PRED.xs(date, level="datetime")
        state: MarketState = _WORKER_STRATEGY._market_state(score, _WORKER_POSITION, date, date)
        tradable = _WORKER_STRATEGY.policy.universe_filter.filter(state)
        if len(tradable) < _WORKER_CONSTRAINTS.min_positions:
            return None, None, f"skip {date.date()}: only {len(tradable)} tradable names"
        alpha = _WORKER_CALIBRATOR.transform(state.score.reindex(tradable), state.exposures.reindex(tradable))
        ranked = alpha.sort_values(ascending=False)
        candidates = list(ranked.head(_WORKER_CONSTRAINTS.candidate_pool).index)
        risk = _WORKER_STRATEGY.policy.risk_model.estimate(
            state.history_returns.reindex(columns=candidates),
            state.exposures.reindex(candidates),
        )
        feature_values = state_feature_vector(
            state,
            ranked.reindex(candidates).dropna(),
            risk,
            _WORKER_TEACHER.feature_names,
        ).to_numpy(dtype=np.float32)
        params = _WORKER_TEACHER.predict(
            state,
            ranked.reindex(candidates).dropna(),
            risk,
            _WORKER_CONSTRAINTS,
            _WORKER_OBJECTIVE,
        )
        target_values = to_unit_targets(params, _WORKER_CONSTRAINTS, _WORKER_OBJECTIVE)
        return feature_values, target_values, None
    except Exception as exc:
        return None, None, f"skip {date_value}: {exc}"


def main() -> None:
    args = parse_args()

    install_qlib_test_config()

    pred = pd.read_pickle(args.pred)
    if isinstance(pred, pd.DataFrame):
        pred = pred.iloc[:, 0]
    pred = pred.sort_index()
    if "datetime" not in pred.index.names:
        raise ValueError(f"pred index must contain a 'datetime' level, got index names: {pred.index.names}")
    all_dates = pd.DatetimeIndex(pred.index.get_level_values("datetime").unique()).sort_values()
    if len(all_dates) == 0:
        raise RuntimeError(f"No prediction dates found in {args.pred}")
    dates = all_dates
    dates = dates[(dates >= pd.Timestamp(args.start)) & (dates <= pd.Timestamp(args.end))]
    dates = dates[:: max(args.sample_step, 1)]
    if len(dates) == 0:
        raise RuntimeError(
            "No prediction dates overlap the requested training range. "
            f"pred covers {all_dates.min().date()} to {all_dates.max().date()}, "
            f"but requested {pd.Timestamp(args.start).date()} to {pd.Timestamp(args.end).date()}. "
            "Use a pred.pkl generated for that historical range, or change --start/--end."
        )

    x_rows = []
    y_rows = []
    n_jobs = max(int(args.n_jobs), 1)
    date_values = [pd.Timestamp(date).isoformat() for date in dates]
    if n_jobs == 1:
        init_sample_worker(args.provider_uri, args.pred, args.risk_window, args.neutralize_exposures)
        results = [build_training_sample(date) for date in date_values]
    else:
        available_contexts = mp.get_all_start_methods()
        if args.mp_context == "auto":
            context_name = "fork" if "fork" in available_contexts else "spawn"
        else:
            context_name = args.mp_context
        if context_name not in available_contexts:
            raise ValueError(f"multiprocessing context {context_name!r} is not available on this platform.")
        print(f"Building training samples with n_jobs={n_jobs}, mp_context={context_name}")
        ctx = mp.get_context(context_name)
        with ctx.Pool(
            processes=n_jobs,
            initializer=init_sample_worker,
            initargs=(args.provider_uri, args.pred, args.risk_window, args.neutralize_exposures),
        ) as pool:
            results = pool.map(build_training_sample, date_values)

    skipped = 0
    for features, targets, message in results:
        if message:
            skipped += 1
            if skipped <= 20:
                print(message)
        if features is not None and targets is not None:
            x_rows.append(features)
            y_rows.append(targets)
    if skipped > 20:
        print(f"... skipped {skipped - 20} more dates")

    if not x_rows:
        raise RuntimeError("No training samples were built.")

    device = normalize_torch_device(args.device)
    x = torch.tensor(np.vstack(x_rows), dtype=torch.float32, device=device)
    y = torch.tensor(np.vstack(y_rows), dtype=torch.float32, device=device)
    model = StrategyParameterNet(x.shape[1], hidden_size=args.hidden_size, output_dim=y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        model.train()
        logits = model(x)
        loss = loss_fn(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch} loss={loss.item():.6f} samples={len(x_rows)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "feature_names": HeuristicStrategyParameterModel.feature_names}, output)
    print(f"Saved strategy parameter model to {output}")


if __name__ == "__main__":
    main()
