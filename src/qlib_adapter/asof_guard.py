from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass(frozen=True)
class AsOfGuardConfig:
    pred_path: str | None = None
    workflow_path: str | None = None
    backtest_start: str | None = None
    backtest_end: str | None = None
    train_end: str | None = None
    valid_end: str | None = None
    test_start: str | None = None
    mining_start: str | None = None
    mining_end: str | None = None
    postprocess_data_end: str | None = None
    require_pred_before_trade: bool = True
    static_sector_assumption: bool = True


def _timestamp(value: str | pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    return pd.Timestamp(value).normalize()


def _load_pred_dates(pred_path: str | Path) -> pd.DatetimeIndex:
    pred = pd.read_pickle(pred_path)
    if isinstance(pred, pd.DataFrame):
        index = pred.index
    else:
        index = pred.index
    if not isinstance(index, pd.MultiIndex) or "datetime" not in index.names:
        raise ValueError(f"pred index must be MultiIndex with datetime level: {pred_path}")
    dates = pd.DatetimeIndex(index.get_level_values("datetime").unique()).sort_values().normalize()
    if dates.empty:
        raise ValueError(f"pred has no datetime values: {pred_path}")
    return dates


def _walk_processors(obj: Any) -> list[dict]:
    found = []
    if isinstance(obj, dict):
        if "class" in obj and "kwargs" in obj:
            found.append(obj)
        for value in obj.values():
            found.extend(_walk_processors(value))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_walk_processors(item))
    return found


def _check_workflow(workflow_path: str | Path) -> list[dict]:
    workflow_path = Path(workflow_path)
    cfg = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    issues = []
    processors = _walk_processors(cfg)
    for proc in processors:
        kwargs = proc.get("kwargs") or {}
        fit_start = kwargs.get("fit_start_time")
        fit_end = kwargs.get("fit_end_time")
        if fit_start is not None or fit_end is not None:
            issues.append(
                {
                    "severity": "info",
                    "check": "processor_fit_window",
                    "message": f"{proc.get('class')} fit window {fit_start} -> {fit_end}",
                }
            )

    handler = (((cfg.get("task") or {}).get("dataset") or {}).get("kwargs") or {}).get("handler") or {}
    handler_kwargs = handler.get("kwargs") or {}
    fit_end = _timestamp(handler_kwargs.get("fit_end_time"))
    segments = (((cfg.get("task") or {}).get("dataset") or {}).get("kwargs") or {}).get("segments") or {}
    test_segment = segments.get("test") or []
    test_start = _timestamp(test_segment[0]) if test_segment else None
    if fit_end is not None and test_start is not None and fit_end >= test_start:
        issues.append(
            {
                "severity": "error",
                "check": "processor_fit_leaks_test",
                "message": f"fit_end_time {fit_end.date()} must be before test_start {test_start.date()}",
            }
        )

    label = handler_kwargs.get("label")
    if label is not None:
        issues.append({"severity": "info", "check": "label_expression", "message": str(label)})
    return issues


def run_asof_guard(config: AsOfGuardConfig) -> tuple[bool, list[dict]]:
    issues: list[dict] = []
    backtest_start = _timestamp(config.backtest_start)
    backtest_end = _timestamp(config.backtest_end)
    train_end = _timestamp(config.train_end)
    valid_end = _timestamp(config.valid_end)
    test_start = _timestamp(config.test_start or config.backtest_start)
    mining_start = _timestamp(config.mining_start)
    mining_end = _timestamp(config.mining_end)
    postprocess_data_end = _timestamp(config.postprocess_data_end)

    if config.pred_path:
        dates = _load_pred_dates(config.pred_path)
        issues.append(
            {
                "severity": "info",
                "check": "pred_coverage",
                "message": f"pred covers {dates.min().date()} -> {dates.max().date()} ({len(dates)} dates)",
            }
        )
        if backtest_start is not None:
            if dates.min() > backtest_start:
                issues.append(
                    {
                        "severity": "warning",
                        "check": "pred_starts_after_backtest",
                        "message": f"pred starts {dates.min().date()}, backtest starts {backtest_start.date()}",
                    }
                )
            if config.require_pred_before_trade and backtest_start not in dates:
                issues.append(
                    {
                        "severity": "info",
                        "check": "shifted_signal_gate",
                        "message": "Qlib WeightStrategyBase/TopkDropout uses shift=1, so trade day uses prior trading day's pred.",
                    }
                )
        if backtest_end is not None and dates.max() > backtest_end:
            issues.append(
                {
                    "severity": "info",
                    "check": "pred_extends_past_backtest",
                    "message": f"pred extends to {dates.max().date()}, backtest ends {backtest_end.date()}",
                }
            )

    if train_end is not None and test_start is not None and train_end >= test_start:
        issues.append(
            {
                "severity": "error",
                "check": "train_overlaps_test",
                "message": f"train_end {train_end.date()} must be before test_start {test_start.date()}",
            }
        )
    if valid_end is not None and test_start is not None and valid_end >= test_start:
        issues.append(
            {
                "severity": "error",
                "check": "valid_overlaps_test",
                "message": f"valid_end {valid_end.date()} must be before test_start {test_start.date()}",
            }
        )

    if mining_end is not None and test_start is not None and mining_end >= test_start:
        issues.append(
            {
                "severity": "error",
                "check": "mining_overlaps_test",
                "message": f"genetic mining end {mining_end.date()} must be before test_start {test_start.date()}",
            }
        )
    if mining_start is not None and mining_end is not None and mining_start > mining_end:
        issues.append(
            {
                "severity": "error",
                "check": "bad_mining_window",
                "message": f"mining_start {mining_start.date()} is after mining_end {mining_end.date()}",
            }
        )
    if postprocess_data_end is not None and test_start is not None and postprocess_data_end >= test_start:
        issues.append(
            {
                "severity": "warning",
                "check": "postprocess_data_includes_test",
                "message": (
                    f"postprocess data_end {postprocess_data_end.date()} includes test. "
                    "This is acceptable only if selection uses validation metrics, not test metrics."
                ),
            }
        )

    if config.workflow_path:
        issues.extend(_check_workflow(config.workflow_path))

    if config.static_sector_assumption:
        issues.append(
            {
                "severity": "warning",
                "check": "static_sector_assumption",
                "message": "SectorSelector uses static data/basic.csv industry mapping; this is not point-in-time industry history.",
            }
        )

    ok = not any(issue["severity"] == "error" for issue in issues)
    return ok, issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-path")
    parser.add_argument("--workflow-path")
    parser.add_argument("--backtest-start")
    parser.add_argument("--backtest-end")
    parser.add_argument("--train-end")
    parser.add_argument("--valid-end")
    parser.add_argument("--test-start")
    parser.add_argument("--mining-start")
    parser.add_argument("--mining-end")
    parser.add_argument("--postprocess-data-end")
    parser.add_argument("--allow-static-sector", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AsOfGuardConfig(
        pred_path=args.pred_path,
        workflow_path=args.workflow_path,
        backtest_start=args.backtest_start,
        backtest_end=args.backtest_end,
        train_end=args.train_end,
        valid_end=args.valid_end,
        test_start=args.test_start,
        mining_start=args.mining_start,
        mining_end=args.mining_end,
        postprocess_data_end=args.postprocess_data_end,
        static_sector_assumption=not args.allow_static_sector,
    )
    ok, issues = run_asof_guard(config)
    payload = {"ok": ok, "config": asdict(config), "issues": issues}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
