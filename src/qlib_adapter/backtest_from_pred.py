from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import pandas as pd

from src.qlib_models.portfolio_model import DEFAULT_NEUTRALIZE_EXPOSURE_TEXT, parse_exposure_list
from src.qlib_adapter.attribution_diagnostics import (
    DiagnosticsConfig,
    export_position_diagnostics,
    export_sector_exposure,
    export_signal_diagnostics,
)
from src.qlib_adapter.asof_guard import AsOfGuardConfig, run_asof_guard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider-uri", default="qlib_data/aifinal_cn")
    parser.add_argument("--pred", required=True, help="Path to Qlib pred.pkl from mlruns artifacts.")
    parser.add_argument("--secondary-pred", default=None, help="Second pred.pkl for portfolio-level ensemble strategies.")
    parser.add_argument("--output-dir", default="outputs/qlib_backtest_from_pred")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-05-21")
    parser.add_argument("--benchmark", default="SH000300")
    parser.add_argument(
        "--strategy",
        choices=[
            "topk_dropout",
            "topk_equal",
            "score_weighted",
            "wcvar",
            "full_portfolio",
            "news_guard_rerank",
            "portfolio_ensemble",
        ],
        default="topk_dropout",
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--n-drop", type=int, default=3)
    parser.add_argument("--candidate-pool", type=int, default=100)
    parser.add_argument("--target-positions", type=int, default=50)
    parser.add_argument("--min-positions", type=int, default=30)
    parser.add_argument("--max-positions", type=int, default=80)
    parser.add_argument("--risk-degree", type=float, default=0.95)
    parser.add_argument("--min-risk-degree", type=float, default=0.80)
    parser.add_argument("--max-risk-degree", type=float, default=0.98)
    parser.add_argument("--risk-window", type=int, default=60)
    parser.add_argument("--cvar-alpha", type=float, default=0.95)
    parser.add_argument("--variance-aversion", type=float, default=0.40)
    parser.add_argument("--risk-aversion", type=float, default=4.0)
    parser.add_argument("--cvar-aversion", type=float, default=2.0)
    parser.add_argument("--turnover-penalty", type=float, default=0.20)
    parser.add_argument("--concentration-penalty", type=float, default=0.05)
    parser.add_argument("--exposure-penalty", type=float, default=0.10)
    parser.add_argument("--max-daily-turnover", type=float, default=0.30)
    parser.add_argument("--covariance-shrinkage", type=float, default=0.35)
    parser.add_argument("--optimizer-steps", type=int, default=120)
    parser.add_argument("--search-rounds", type=int, default=400)
    parser.add_argument("--step-size", type=float, default=0.08)
    parser.add_argument("--hold-keep-rank", type=int, default=150)
    parser.add_argument("--rebalance-threshold", type=float, default=0.005)
    parser.add_argument("--prefilter-pool", type=int, default=0, help="0 means use the whole scored universe.")
    parser.add_argument("--min-price", type=float, default=2.0)
    parser.add_argument("--min-liquidity-quantile", type=float, default=0.20)
    parser.add_argument("--min-history-coverage", type=float, default=0.80)
    parser.add_argument("--rank-weight", type=float, default=0.50)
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
    parser.add_argument("--risk-objective", choices=["empirical_cvar", "wcvar", "hybrid"], default="empirical_cvar")
    parser.add_argument("--wcvar-aversion", type=float, default=0.0)
    parser.add_argument("--wcvar-epsilon", type=float, default=0.05)
    parser.add_argument("--parameter-model-checkpoint", default=None)
    parser.add_argument("--parameter-model-hidden-size", type=int, default=32)
    parser.add_argument("--parameter-model-device", default="cpu")
    parser.add_argument("--sector-filter", action="store_true")
    parser.add_argument("--sector-map-path", default="data/basic.csv")
    parser.add_argument("--top-sectors", type=int, default=5)
    parser.add_argument("--sector-min-size", type=int, default=20)
    parser.add_argument("--sector-min-keep-stocks", type=int, default=80)
    parser.add_argument("--sector-max-keep-stocks", type=int, default=300)
    parser.add_argument("--sector-score-weight", type=float, default=0.35)
    parser.add_argument("--sector-top-score-weight", type=float, default=0.10)
    parser.add_argument("--sector-momentum-5-weight", type=float, default=0.15)
    parser.add_argument("--sector-momentum-20-weight", type=float, default=0.20)
    parser.add_argument("--sector-volatility-weight", type=float, default=0.35)
    parser.add_argument("--sector-breadth-weight", type=float, default=0.10)
    parser.add_argument("--sector-liquidity-weight", type=float, default=0.05)
    parser.add_argument("--sector-downside-penalty", type=float, default=0.10)
    parser.add_argument("--sector-extreme-vol-penalty", type=float, default=0.08)
    parser.add_argument("--sector-vol-target", type=float, default=0.020)
    parser.add_argument("--weight-method", choices=["softmax", "rank", "positive"], default="softmax")
    parser.add_argument("--ensemble-primary-topk", type=int, default=10)
    parser.add_argument("--ensemble-secondary-topk", type=int, default=10)
    parser.add_argument("--ensemble-target-topk", type=int, default=20)
    parser.add_argument("--ensemble-primary-weight", type=float, default=0.5)
    parser.add_argument("--ensemble-secondary-weight", type=float, default=0.5)
    parser.add_argument("--ensemble-weight-method", choices=["equal", "source_equal", "score"], default="source_equal")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-weight", type=float, default=0.05)
    parser.add_argument("--min-weight", type=float, default=0.005)
    parser.add_argument("--score-clip", type=float, default=3.0)
    parser.add_argument("--account", type=float, default=1_000_000)
    parser.add_argument("--open-cost", type=float, default=0.0003)
    parser.add_argument("--close-cost", type=float, default=0.0013)
    parser.add_argument("--min-cost", type=float, default=5)
    parser.add_argument("--skip-diagnostics", action="store_true")
    parser.add_argument("--diagnostics-n-jobs", type=int, default=1)
    parser.add_argument("--skip-asof-guard", action="store_true")
    parser.add_argument("--news-feature-path", default=None)
    parser.add_argument("--news-candidate-pool", type=int, default=100)
    parser.add_argument("--news-block-rule", choices=["none", "neg_count_1d", "neg_count_3d", "neg_sent_min_3d", "negative_event"], default="neg_count_3d")
    parser.add_argument("--news-neg-count-threshold", type=float, default=1.0)
    parser.add_argument("--news-neg-sent-threshold", type=float, default=-0.5)
    parser.add_argument("--news-beta", type=float, default=0.0)
    parser.add_argument("--news-neg-beta", type=float, default=0.10)
    parser.add_argument("--news-event-pos-beta", type=float, default=0.05)
    parser.add_argument("--news-event-neg-beta", type=float, default=0.10)
    parser.add_argument("--news-disable-event-rules", action="store_true")
    parser.add_argument("--news-adjust-all", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Some source installs omit qlib.tests.config, while qlib.backtest.report imports
    # CSI300_BENCH from it. Inject the tiny constant the backtest module needs.
    if "qlib.tests.config" not in sys.modules:
        tests_pkg = types.ModuleType("qlib.tests")
        config_mod = types.ModuleType("qlib.tests.config")
        config_mod.CSI300_BENCH = args.benchmark
        sys.modules.setdefault("qlib.tests", tests_pkg)
        sys.modules["qlib.tests.config"] = config_mod

    import qlib
    from qlib.backtest import backtest
    from qlib.config import REG_CN
    from qlib.contrib.evaluate import risk_analysis

    qlib.init(provider_uri=args.provider_uri, region=REG_CN)

    pred = pd.read_pickle(args.pred)
    if isinstance(pred, pd.Series):
        pred = pred.to_frame("score")
    secondary_pred = None
    if args.secondary_pred is not None:
        secondary_pred = pd.read_pickle(args.secondary_pred)
        if isinstance(secondary_pred, pd.Series):
            secondary_pred = secondary_pred.to_frame("score")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_asof_guard:
        ok, guard_issues = run_asof_guard(
            AsOfGuardConfig(
                pred_path=args.pred,
                backtest_start=args.start,
                backtest_end=args.end,
                test_start=args.start,
                static_sector_assumption=args.sector_filter,
            )
        )
        (output_dir / "asof_guard.json").write_text(
            json.dumps({"ok": ok, "issues": guard_issues}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if not ok:
            raise RuntimeError(f"AsOfGuard failed; see {output_dir / 'asof_guard.json'}")
        if args.secondary_pred is not None:
            secondary_ok, secondary_guard_issues = run_asof_guard(
                AsOfGuardConfig(
                    pred_path=args.secondary_pred,
                    backtest_start=args.start,
                    backtest_end=args.end,
                    test_start=args.start,
                    static_sector_assumption=args.sector_filter,
                )
            )
            (output_dir / "asof_guard_secondary.json").write_text(
                json.dumps({"ok": secondary_ok, "issues": secondary_guard_issues}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if not secondary_ok:
                raise RuntimeError(f"Secondary AsOfGuard failed; see {output_dir / 'asof_guard_secondary.json'}")
    run_config = vars(args).copy()
    run_config["resolved_neutralize_exposures"] = list(parse_exposure_list(args.neutralize_exposures))
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.strategy == "topk_dropout":
        strategy = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {
                "signal": pred,
                "topk": args.topk,
                "n_drop": args.n_drop,
            },
        }
    elif args.strategy == "topk_equal":
        strategy = {
            "class": "TopkEqualWeightStrategy",
            "module_path": "src.qlib_models.strategy",
            "kwargs": {
                "signal": pred,
                "topk": args.topk,
                "risk_degree": args.risk_degree,
                "only_tradable": True,
                "sector_filter": args.sector_filter,
                "sector_map_path": args.sector_map_path,
                "top_sectors": args.top_sectors,
                "sector_min_size": args.sector_min_size,
                "sector_min_keep_stocks": args.sector_min_keep_stocks,
                "sector_max_keep_stocks": args.sector_max_keep_stocks,
                "sector_score_weight": args.sector_score_weight,
                "sector_top_score_weight": args.sector_top_score_weight,
                "sector_momentum_5_weight": args.sector_momentum_5_weight,
                "sector_momentum_20_weight": args.sector_momentum_20_weight,
                "sector_volatility_weight": args.sector_volatility_weight,
                "sector_breadth_weight": args.sector_breadth_weight,
                "sector_liquidity_weight": args.sector_liquidity_weight,
                "sector_downside_penalty": args.sector_downside_penalty,
                "sector_extreme_vol_penalty": args.sector_extreme_vol_penalty,
                "sector_vol_target": args.sector_vol_target,
            },
        }
    elif args.strategy == "score_weighted":
        strategy = {
            "class": "TopkScoreWeightedStrategy",
            "module_path": "src.qlib_models.strategy",
            "kwargs": {
                "signal": pred,
                "topk": args.topk,
                "method": args.weight_method,
                "temperature": args.temperature,
                "max_weight": args.max_weight,
                "min_weight": args.min_weight,
                "score_clip": args.score_clip,
                "neutralize_exposures": args.neutralize_exposures,
                "only_tradable": True,
            },
        }
    elif args.strategy == "wcvar":
        strategy = {
            "class": "WCVARStrategy",
            "module_path": "src.qlib_models.strategy",
            "kwargs": {
                "signal": pred,
                "topk": args.topk,
                "candidate_pool": args.candidate_pool,
                "risk_window": args.risk_window,
                "cvar_alpha": args.cvar_alpha,
                "risk_aversion": args.risk_aversion,
                "turnover_penalty": args.turnover_penalty,
                "concentration_penalty": args.concentration_penalty,
                "max_weight": args.max_weight,
                "min_weight": args.min_weight,
                "score_clip": args.score_clip,
                "neutralize_exposures": args.neutralize_exposures,
                "search_rounds": args.search_rounds,
                "step_size": args.step_size,
                "only_tradable": True,
            },
        }
    elif args.strategy == "news_guard_rerank":
        if not args.news_feature_path:
            raise ValueError("--news-feature-path is required for news_guard_rerank.")
        strategy = {
            "class": "NewsGuardRerankTopkStrategy",
            "module_path": "src.qlib_models.news_strategy",
            "kwargs": {
                "signal": pred,
                "topk": args.topk,
                "n_drop": args.n_drop,
                "news_feature_path": args.news_feature_path,
                "candidate_pool": args.news_candidate_pool,
                "risk_degree": args.risk_degree,
                "block_rule": args.news_block_rule,
                "neg_count_threshold": args.news_neg_count_threshold,
                "neg_sent_threshold": args.news_neg_sent_threshold,
                "news_beta": args.news_beta,
                "neg_beta": args.news_neg_beta,
                "event_pos_beta": args.news_event_pos_beta,
                "event_neg_beta": args.news_event_neg_beta,
                "use_event_rules": not args.news_disable_event_rules,
                "only_has_news_adjust": not args.news_adjust_all,
                "only_tradable": True,
            },
        }
    elif args.strategy == "portfolio_ensemble":
        if secondary_pred is None:
            raise ValueError("--secondary-pred is required for portfolio_ensemble.")
        strategy = {
            "class": "PortfolioEnsembleTopkStrategy",
            "module_path": "src.qlib_models.strategy",
            "kwargs": {
                "signal": pred,
                "secondary_signal": secondary_pred,
                "primary_topk": args.ensemble_primary_topk,
                "secondary_topk": args.ensemble_secondary_topk,
                "target_topk": args.ensemble_target_topk,
                "n_drop": args.n_drop,
                "risk_degree": args.risk_degree,
                "primary_weight": args.ensemble_primary_weight,
                "secondary_weight": args.ensemble_secondary_weight,
                "weight_method": args.ensemble_weight_method,
                "max_weight": args.max_weight,
                "score_clip": args.score_clip,
                "only_tradable": True,
            },
        }
    else:
        strategy = {
            "class": "FullPortfolioStrategy",
            "module_path": "src.qlib_models.strategy",
            "kwargs": {
                "signal": pred,
                "risk_degree": args.risk_degree,
                "min_risk_degree": args.min_risk_degree,
                "max_risk_degree": args.max_risk_degree,
                "candidate_pool": args.candidate_pool,
                "target_positions": args.target_positions,
                "min_positions": args.min_positions,
                "max_positions": args.max_positions,
                "min_weight": args.min_weight,
                "max_weight": args.max_weight,
                "max_daily_turnover": args.max_daily_turnover,
                "hold_keep_rank": args.hold_keep_rank,
                "rebalance_threshold": args.rebalance_threshold,
                "risk_window": args.risk_window,
                "prefilter_pool": args.prefilter_pool,
                "min_price": args.min_price,
                "min_liquidity_quantile": args.min_liquidity_quantile,
                "min_history_coverage": args.min_history_coverage,
                "score_clip": args.score_clip,
                "rank_weight": args.rank_weight,
                "neutralize_exposures": args.neutralize_exposures,
                "risk_objective": args.risk_objective,
                "variance_aversion": args.variance_aversion,
                "cvar_aversion": args.cvar_aversion,
                "wcvar_aversion": args.wcvar_aversion,
                "wcvar_epsilon": args.wcvar_epsilon,
                "cvar_alpha": args.cvar_alpha,
                "turnover_penalty": args.turnover_penalty,
                "concentration_penalty": args.concentration_penalty,
                "exposure_penalty": args.exposure_penalty,
                "covariance_shrinkage": args.covariance_shrinkage,
                "optimizer_steps": args.optimizer_steps,
                "step_size": args.step_size,
                "parameter_model_checkpoint": args.parameter_model_checkpoint,
                "parameter_model_hidden_size": args.parameter_model_hidden_size,
                "parameter_model_device": args.parameter_model_device,
                "sector_filter": args.sector_filter,
                "sector_map_path": args.sector_map_path,
                "top_sectors": args.top_sectors,
                "sector_min_size": args.sector_min_size,
                "sector_min_keep_stocks": args.sector_min_keep_stocks,
                "sector_max_keep_stocks": args.sector_max_keep_stocks,
                "sector_score_weight": args.sector_score_weight,
                "sector_top_score_weight": args.sector_top_score_weight,
                "sector_momentum_5_weight": args.sector_momentum_5_weight,
                "sector_momentum_20_weight": args.sector_momentum_20_weight,
                "sector_volatility_weight": args.sector_volatility_weight,
                "sector_breadth_weight": args.sector_breadth_weight,
                "sector_liquidity_weight": args.sector_liquidity_weight,
                "sector_downside_penalty": args.sector_downside_penalty,
                "sector_extreme_vol_penalty": args.sector_extreme_vol_penalty,
                "sector_vol_target": args.sector_vol_target,
                "only_tradable": True,
            },
        }
    executor = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {
            "time_per_step": "day",
            "generate_portfolio_metrics": True,
        },
    }
    exchange_kwargs = {
        "limit_threshold": 0.095,
        "deal_price": "close",
        "open_cost": args.open_cost,
        "close_cost": args.close_cost,
        "min_cost": args.min_cost,
    }

    portfolio_metric_dict, indicator_dict = backtest(
        start_time=args.start,
        end_time=args.end,
        strategy=strategy,
        executor=executor,
        benchmark=args.benchmark,
        account=args.account,
        exchange_kwargs=exchange_kwargs,
    )

    report, positions = portfolio_metric_dict["1day"]
    indicators = indicator_dict["1day"][0]
    pd.to_pickle(report, output_dir / "report_normal_1day.pkl")
    pd.to_pickle(positions, output_dir / "positions_normal_1day.pkl")
    pd.to_pickle(indicators, output_dir / "indicators_normal_1day.pkl")
    pred.to_pickle(output_dir / "pred.pkl")
    if secondary_pred is not None:
        secondary_pred.to_pickle(output_dir / "secondary_pred.pkl")

    analysis = {
        "excess_return_without_cost": risk_analysis(report["return"] - report["bench"], freq="1day"),
        "excess_return_with_cost": risk_analysis(report["return"] - report["bench"] - report["cost"], freq="1day"),
        "benchmark": risk_analysis(report["bench"], freq="1day"),
    }
    analysis_df = pd.concat(analysis)
    analysis_df.to_pickle(output_dir / "port_analysis_1day.pkl")

    if not args.skip_diagnostics:
        try:
            diagnostics_config = DiagnosticsConfig(
                provider_uri=args.provider_uri,
                benchmark=args.benchmark,
                sector_map_path=args.sector_map_path,
                n_jobs=args.diagnostics_n_jobs,
            )
            export_position_diagnostics(positions, report, output_dir)
            export_sector_exposure(positions, output_dir, sector_map_path=args.sector_map_path)
            export_signal_diagnostics(pred, output_dir, diagnostics_config)
        except Exception as exc:
            print(f"WARNING: attribution diagnostics failed: {exc}", file=sys.stderr)

    print(analysis_df)
    print(f"Saved backtest artifacts to {output_dir}")


if __name__ == "__main__":
    main()
