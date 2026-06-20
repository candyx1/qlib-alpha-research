from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


DEFAULT_NEUTRALIZE_EXPOSURES = ("log_mcap", "log_amount", "turnover", "volatility")
DEFAULT_NEUTRALIZE_EXPOSURE_TEXT = ",".join(DEFAULT_NEUTRALIZE_EXPOSURES)


def parse_exposure_list(
    value: str | tuple[str, ...] | list[str] | None,
    default: tuple[str, ...] = DEFAULT_NEUTRALIZE_EXPOSURES,
) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, (tuple, list)):
        return tuple(str(item).strip() for item in value if str(item).strip())

    text = str(value).strip()
    if text.lower() == "default":
        return default
    if text == "" or text.lower() in {"none", "no", "false", "off"}:
        return tuple()
    return tuple(item.strip() for item in text.split(",") if item.strip())


@dataclass(frozen=True)
class PortfolioConstraints:
    risk_degree: float = 0.95
    min_risk_degree: float = 0.80
    max_risk_degree: float = 0.98
    candidate_pool: int = 100
    target_positions: int = 50
    min_positions: int = 30
    max_positions: int = 80
    min_weight: float = 0.005
    max_weight: float = 0.05
    max_daily_turnover: float = 0.30
    hold_keep_rank: int = 150
    rebalance_threshold: float = 0.005


@dataclass(frozen=True)
class ObjectiveConfig:
    alpha_weight: float = 1.0
    risk_objective: str = "empirical_cvar"
    variance_aversion: float = 0.40
    cvar_aversion: float = 2.0
    wcvar_aversion: float = 0.0
    wcvar_epsilon: float = 0.05
    turnover_penalty: float = 0.20
    concentration_penalty: float = 0.05
    exposure_penalty: float = 0.10
    cvar_alpha: float = 0.95
    covariance_shrinkage: float = 0.35
    optimizer_steps: int = 120
    step_size: float = 0.08


@dataclass
class MarketState:
    score: pd.Series
    history_returns: pd.DataFrame
    exposures: pd.DataFrame
    liquidity: pd.Series
    tradable: pd.Series
    current_weight: pd.Series


@dataclass
class RiskEstimate:
    returns: pd.DataFrame
    covariance: pd.DataFrame
    exposures: pd.DataFrame
    volatility: pd.Series


@dataclass(frozen=True)
class StrategyParameterOutput:
    risk_degree: float
    alpha_weight: float
    variance_aversion: float
    cvar_aversion: float
    turnover_penalty: float
    concentration_penalty: float
    exposure_penalty: float
    max_daily_turnover: float


@dataclass
class PortfolioDecision:
    weights: pd.Series
    risk_degree: float
    params: StrategyParameterOutput


def robust_zscore(values: pd.Series, clip: float = 3.0) -> pd.Series:
    values = values.astype(float).replace([np.inf, -np.inf], np.nan)
    median = values.median()
    mad = (values - median).abs().median()
    if not np.isfinite(mad) or mad <= 1e-12:
        std = values.std(ddof=0)
        scaled = (values - values.mean()) / std if np.isfinite(std) and std > 1e-12 else values * 0.0
    else:
        scaled = (values - median) / (1.4826 * mad)
    return scaled.clip(-clip, clip)


def bounded_simplex_projection(values: pd.Series, lower: float, upper: float, total: float = 1.0) -> pd.Series:
    if values.empty:
        return values.copy()
    if lower * len(values) > total + 1e-12:
        lower = total / len(values)
    if upper * len(values) < total - 1e-12:
        upper = total / len(values)

    weights = values.astype(float).clip(lower=0.0)
    if weights.sum() <= 0 or not np.isfinite(weights.sum()):
        weights = pd.Series(1.0 / len(weights), index=weights.index)
    else:
        weights = weights / weights.sum()

    weights = weights.clip(lower=lower, upper=upper)
    for _ in range(100):
        diff = total - float(weights.sum())
        if abs(diff) < 1e-10:
            break
        if diff > 0:
            room = (upper - weights).clip(lower=0.0)
        else:
            room = (weights - lower).clip(lower=0.0)
        room_sum = float(room.sum())
        if room_sum <= 1e-12:
            break
        weights += diff * room / room_sum
        weights = weights.clip(lower=lower, upper=upper)
    return weights / weights.sum() * total


def clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def state_feature_vector(
    state: MarketState,
    alpha: pd.Series | None = None,
    risk: RiskEstimate | None = None,
    feature_names: list[str] | None = None,
) -> pd.Series:
    score = state.score.replace([np.inf, -np.inf], np.nan).dropna()
    current_invested = float(state.current_weight.sum()) if not state.current_weight.empty else 0.0
    returns = risk.returns if risk is not None else state.history_returns
    if returns is None or returns.empty:
        market_ret = pd.Series(dtype=float)
    else:
        market_ret = returns.mean(axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if alpha is None or alpha.empty:
        alpha = robust_zscore(score).dropna()

    top = score.sort_values(ascending=False).head(100)
    liquidity = state.liquidity.replace([np.inf, -np.inf], np.nan).dropna()
    vol = returns.std().replace([np.inf, -np.inf], np.nan).dropna() if returns is not None and not returns.empty else pd.Series(dtype=float)
    features = {
        "score_mean": float(score.mean()) if not score.empty else 0.0,
        "score_std": float(score.std(ddof=0)) if len(score) > 1 else 0.0,
        "score_top_mean": float(top.mean()) if not top.empty else 0.0,
        "score_top_spread": float(top.iloc[0] - top.iloc[-1]) if len(top) > 1 else 0.0,
        "alpha_top_mean": float(alpha.sort_values(ascending=False).head(100).mean()) if not alpha.empty else 0.0,
        "alpha_abs_mean": float(alpha.abs().mean()) if not alpha.empty else 0.0,
        "market_ret_20": float(market_ret.tail(20).mean()) if not market_ret.empty else 0.0,
        "market_vol_20": float(market_ret.tail(20).std(ddof=0)) if len(market_ret) > 1 else 0.0,
        "market_cvar_60": float((-market_ret.tail(60)).clip(lower=0).quantile(0.95)) if not market_ret.empty else 0.0,
        "avg_stock_vol": float(vol.mean()) if not vol.empty else 0.0,
        "liquidity_mean": float(np.log1p(liquidity).mean()) if not liquidity.empty else 0.0,
        "tradable_ratio": float(state.tradable.mean()) if len(state.tradable) else 0.0,
        "current_invested": current_invested,
    }
    series = pd.Series(features, dtype=float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if feature_names is not None:
        return series.reindex(feature_names).fillna(0.0)
    return series


class StrategyParameterModel:
    feature_names = [
        "score_mean",
        "score_std",
        "score_top_mean",
        "score_top_spread",
        "alpha_top_mean",
        "alpha_abs_mean",
        "market_ret_20",
        "market_vol_20",
        "market_cvar_60",
        "avg_stock_vol",
        "liquidity_mean",
        "tradable_ratio",
        "current_invested",
    ]

    def predict(
        self,
        state: MarketState,
        alpha: pd.Series,
        risk: RiskEstimate,
        constraints: PortfolioConstraints,
        objective: ObjectiveConfig,
    ) -> StrategyParameterOutput:
        raise NotImplementedError


class HeuristicStrategyParameterModel(StrategyParameterModel):
    def predict(
        self,
        state: MarketState,
        alpha: pd.Series,
        risk: RiskEstimate,
        constraints: PortfolioConstraints,
        objective: ObjectiveConfig,
    ) -> StrategyParameterOutput:
        features = state_feature_vector(state, alpha, risk, self.feature_names)
        signal_strength = clamp(features["alpha_top_mean"] / 2.0, 0.0, 1.0)
        market_stress = clamp((features["market_vol_20"] + features["market_cvar_60"]) / 0.04, 0.0, 1.0)
        risk_degree = constraints.min_risk_degree + (constraints.max_risk_degree - constraints.min_risk_degree) * (
            0.25 + 0.75 * signal_strength
        )
        risk_degree *= 1.0 - 0.25 * market_stress
        risk_degree = clamp(risk_degree, constraints.min_risk_degree, constraints.max_risk_degree)

        return StrategyParameterOutput(
            risk_degree=risk_degree,
            alpha_weight=objective.alpha_weight * (0.8 + 0.4 * signal_strength),
            variance_aversion=objective.variance_aversion * (0.8 + 0.8 * market_stress),
            cvar_aversion=objective.cvar_aversion * (0.8 + 1.2 * market_stress),
            turnover_penalty=objective.turnover_penalty * (0.8 + 1.0 * market_stress),
            concentration_penalty=objective.concentration_penalty,
            exposure_penalty=objective.exposure_penalty,
            max_daily_turnover=clamp(
                constraints.max_daily_turnover * (1.2 - 0.7 * market_stress),
                0.10,
                constraints.max_daily_turnover,
            ),
        )


class StrategyParameterNet(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int = 32, output_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchStrategyParameterModel(StrategyParameterModel):
    def __init__(
        self,
        checkpoint: str | Path,
        hidden_size: int = 32,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.net = StrategyParameterNet(len(self.feature_names), hidden_size=hidden_size).to(self.device)
        payload = torch.load(checkpoint, map_location=self.device)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        self.net.load_state_dict(state_dict)
        self.net.eval()

    def predict(
        self,
        state: MarketState,
        alpha: pd.Series,
        risk: RiskEstimate,
        constraints: PortfolioConstraints,
        objective: ObjectiveConfig,
    ) -> StrategyParameterOutput:
        features = state_feature_vector(state, alpha, risk, self.feature_names)
        x = torch.tensor(features.to_numpy(dtype=np.float32), device=self.device).unsqueeze(0)
        with torch.no_grad():
            raw = self.net(x).squeeze(0).detach().cpu().numpy()
        sigmoid = 1.0 / (1.0 + np.exp(-raw))
        risk_degree = constraints.min_risk_degree + sigmoid[0] * (constraints.max_risk_degree - constraints.min_risk_degree)
        return StrategyParameterOutput(
            risk_degree=float(risk_degree),
            alpha_weight=float(0.25 + sigmoid[1] * 2.75),
            variance_aversion=float(sigmoid[2] * 2.0),
            cvar_aversion=float(sigmoid[3] * 6.0),
            turnover_penalty=float(sigmoid[4] * 1.5),
            concentration_penalty=float(sigmoid[5] * 0.5),
            exposure_penalty=float(sigmoid[6] * 0.5),
            max_daily_turnover=float(0.10 + sigmoid[7] * 0.50),
        )


class UniverseFilter:
    def __init__(
        self,
        min_price: float = 2.0,
        min_liquidity_quantile: float = 0.20,
        min_history_coverage: float = 0.80,
    ):
        self.min_price = float(min_price)
        self.min_liquidity_quantile = float(min_liquidity_quantile)
        self.min_history_coverage = float(min_history_coverage)

    def filter(self, state: MarketState) -> list[str]:
        score = state.score.replace([np.inf, -np.inf], np.nan).dropna()
        names = score.index
        mask = pd.Series(True, index=names)

        tradable = state.tradable.reindex(names).fillna(False).astype(bool)
        mask &= tradable

        if "price" in state.exposures.columns:
            mask &= state.exposures["price"].reindex(names).fillna(0.0) >= self.min_price

        liquidity = state.liquidity.reindex(names).replace([np.inf, -np.inf], np.nan)
        if liquidity.notna().any():
            threshold = liquidity.quantile(self.min_liquidity_quantile)
            mask &= liquidity.fillna(0.0) >= threshold

        if not state.history_returns.empty:
            coverage = state.history_returns.reindex(columns=names).notna().mean()
            mask &= coverage.reindex(names).fillna(0.0) >= self.min_history_coverage

        return list(score.loc[mask].sort_values(ascending=False).index)


class ScoreCalibrator:
    def __init__(
        self,
        clip: float = 3.0,
        rank_weight: float = 0.50,
        neutralize_exposures: str | tuple[str, ...] | list[str] | None = None,
    ):
        self.clip = float(clip)
        self.rank_weight = float(rank_weight)
        self.neutralize_exposures = parse_exposure_list(neutralize_exposures)

    def neutralize(self, alpha: pd.Series, exposures: pd.DataFrame) -> pd.Series:
        cols = [col for col in self.neutralize_exposures if col in exposures.columns]
        if not cols:
            return alpha
        frame = pd.concat([alpha.rename("alpha"), exposures[cols]], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(frame) < max(30, len(cols) + 3):
            return alpha
        x_parts = [robust_zscore(frame[col], clip=self.clip).rename(col) for col in cols]
        x = pd.concat(x_parts, axis=1).dropna()
        y = frame["alpha"].reindex(x.index)
        if len(x) < max(30, x.shape[1] + 3):
            return alpha
        design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
        beta, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
        residual = y - design @ beta
        out = alpha.copy()
        out.loc[residual.index] = residual
        return out

    def transform(self, score: pd.Series, exposures: pd.DataFrame) -> pd.Series:
        raw = robust_zscore(score, clip=self.clip)
        rank = score.rank(pct=True) - 0.5
        rank = rank * 2.0
        alpha = (1.0 - self.rank_weight) * raw + self.rank_weight * rank
        alpha = self.neutralize(alpha, exposures)
        return robust_zscore(alpha, clip=self.clip).dropna()


class HistoricalRiskModel:
    def __init__(self, shrinkage: float = 0.35):
        self.shrinkage = float(shrinkage)

    def estimate(self, returns: pd.DataFrame, exposures: pd.DataFrame) -> RiskEstimate:
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="all").fillna(0.0)
        if returns.empty:
            covariance = pd.DataFrame(np.eye(len(exposures)), index=exposures.index, columns=exposures.index) * 1e-4
            volatility = pd.Series(0.01, index=exposures.index)
            return RiskEstimate(returns=returns, covariance=covariance, exposures=exposures, volatility=volatility)

        cov = returns.cov().reindex(index=returns.columns, columns=returns.columns).fillna(0.0)
        diag = pd.DataFrame(np.diag(np.diag(cov.values)), index=cov.index, columns=cov.columns)
        covariance = (1.0 - self.shrinkage) * cov + self.shrinkage * diag
        volatility = returns.std().reindex(cov.index).fillna(returns.stack().std())
        return RiskEstimate(
            returns=returns.reindex(columns=cov.index).fillna(0.0),
            covariance=covariance,
            exposures=exposures.reindex(cov.index).fillna(0.0),
            volatility=volatility,
        )


class PortfolioOptimizer:
    def __init__(self, constraints: PortfolioConstraints, objective: ObjectiveConfig):
        self.constraints = constraints
        self.objective = objective

    def initial_weights(self, alpha: pd.Series, current_weight: pd.Series) -> pd.Series:
        n = min(max(self.constraints.target_positions, self.constraints.min_positions), len(alpha))
        selected = list(alpha.sort_values(ascending=False).head(n).index)
        keep = [
            stock
            for stock in current_weight.sort_values(ascending=False).index
            if stock in alpha.index and stock not in selected
        ]
        selected = (selected + keep)[: min(self.constraints.max_positions, len(alpha))]
        active_alpha = alpha.reindex(selected).fillna(0.0)
        tilt = 1.0 + 0.50 * robust_zscore(active_alpha, clip=2.0)
        tilt = tilt.clip(lower=0.20)
        return bounded_simplex_projection(tilt, self.constraints.min_weight, self.constraints.max_weight)

    def cvar_and_grad(self, weights: pd.Series, returns: pd.DataFrame) -> tuple[float, pd.Series]:
        if returns.empty:
            return 0.0, pd.Series(0.0, index=weights.index)
        aligned = returns.reindex(columns=weights.index).fillna(0.0)
        matrix = aligned.to_numpy(dtype=float)
        w = weights.to_numpy(dtype=float)
        losses = -(matrix @ w)
        var = np.quantile(losses, self.objective.cvar_alpha)
        tail_mask = losses >= var
        if not tail_mask.any():
            tail_mask = losses >= losses.max()
        cvar = float(losses[tail_mask].mean())
        grad = pd.Series(-matrix[tail_mask].mean(axis=0), index=weights.index)
        return cvar, grad

    def wcvar_and_grad(
        self,
        weights: pd.Series,
        alpha: pd.Series,
        covariance: pd.DataFrame,
    ) -> tuple[float, pd.Series]:
        cov = covariance.reindex(index=weights.index, columns=weights.index).fillna(0.0)
        w = weights.to_numpy(dtype=float)
        cov_matrix = cov.to_numpy(dtype=float)
        variance = float(w @ cov_matrix @ w)
        volatility = float(np.sqrt(max(variance, 1e-12)))
        epsilon = min(max(float(self.objective.wcvar_epsilon), 1e-6), 1.0 - 1e-6)
        kappa = float(np.sqrt((1.0 - epsilon) / epsilon))
        alpha_aligned = alpha.reindex(weights.index).fillna(0.0)
        expected_alpha = float((alpha_aligned * weights).sum())
        wcvar = kappa * volatility - expected_alpha
        vol_grad = pd.Series(cov_matrix @ w / volatility, index=weights.index)
        grad = kappa * vol_grad - alpha_aligned
        return float(wcvar), grad

    def _use_empirical_cvar(self) -> bool:
        return self.objective.risk_objective in {"empirical_cvar", "hybrid"}

    def _use_wcvar(self) -> bool:
        return self.objective.risk_objective in {"wcvar", "hybrid"}

    def exposure_grad(self, weights: pd.Series, exposures: pd.DataFrame) -> tuple[float, pd.Series]:
        cols = [col for col in ["log_mcap", "log_amount", "turnover", "volatility", "beta"] if col in exposures.columns]
        if not cols:
            return 0.0, pd.Series(0.0, index=weights.index)
        x = exposures.reindex(index=weights.index, columns=cols).fillna(0.0)
        x = x.apply(robust_zscore, axis=0).fillna(0.0)
        exposure = x.T @ weights
        penalty = float((exposure**2).sum())
        grad = 2.0 * (x @ exposure)
        return penalty, grad

    def objective_value(
        self,
        weights: pd.Series,
        alpha: pd.Series,
        risk: RiskEstimate,
        current_actual_weight: pd.Series,
    ) -> float:
        alpha_term = float((alpha.reindex(weights.index).fillna(0.0) * weights).sum())
        cov = risk.covariance.reindex(index=weights.index, columns=weights.index).fillna(0.0)
        variance = float(weights.to_numpy(dtype=float) @ cov.to_numpy(dtype=float) @ weights.to_numpy(dtype=float))
        cvar, _ = self.cvar_and_grad(weights, risk.returns) if self._use_empirical_cvar() else (0.0, None)
        wcvar, _ = self.wcvar_and_grad(weights, alpha, risk.covariance) if self._use_wcvar() else (0.0, None)
        target_actual = weights * self.constraints.risk_degree
        turnover_index = target_actual.index.union(current_actual_weight.index)
        turnover = float(
            (
                target_actual.reindex(turnover_index).fillna(0.0)
                - current_actual_weight.reindex(turnover_index).fillna(0.0)
            )
            .abs()
            .sum()
        )
        concentration = float((weights**2).sum())
        exposure_penalty, _ = self.exposure_grad(weights, risk.exposures)
        return (
            self.objective.alpha_weight * alpha_term
            - (self.objective.variance_aversion * variance if self._use_empirical_cvar() else 0.0)
            - self.objective.cvar_aversion * cvar
            - self.objective.wcvar_aversion * wcvar
            - self.objective.turnover_penalty * turnover
            - self.objective.concentration_penalty * concentration
            - self.objective.exposure_penalty * exposure_penalty
        )

    def optimize(self, alpha: pd.Series, risk: RiskEstimate, current_actual_weight: pd.Series) -> pd.Series:
        alpha = alpha.sort_values(ascending=False)
        weights = self.initial_weights(alpha, current_actual_weight)
        best = weights.copy()
        best_value = self.objective_value(best, alpha, risk, current_actual_weight)

        for step in range(self.objective.optimizer_steps):
            active = weights.index
            cov = risk.covariance.reindex(index=active, columns=active).fillna(0.0)
            cov_grad = pd.Series(2.0 * cov.to_numpy(dtype=float) @ weights.to_numpy(dtype=float), index=active)
            _, cvar_grad = self.cvar_and_grad(weights, risk.returns) if self._use_empirical_cvar() else (
                0.0,
                pd.Series(0.0, index=active),
            )
            _, wcvar_grad = self.wcvar_and_grad(weights, alpha, risk.covariance) if self._use_wcvar() else (
                0.0,
                pd.Series(0.0, index=active),
            )
            _, exposure_grad = self.exposure_grad(weights, risk.exposures)
            current = current_actual_weight.reindex(active).fillna(0.0) / max(self.constraints.risk_degree, 1e-12)
            turnover_grad = np.sign(weights - current)
            grad = (
                self.objective.alpha_weight * alpha.reindex(active).fillna(0.0)
                - (self.objective.variance_aversion * cov_grad if self._use_empirical_cvar() else 0.0)
                - self.objective.cvar_aversion * cvar_grad
                - self.objective.wcvar_aversion * wcvar_grad
                - self.objective.turnover_penalty * turnover_grad
                - 2.0 * self.objective.concentration_penalty * weights
                - self.objective.exposure_penalty * exposure_grad
            )
            step_size = self.objective.step_size / np.sqrt(step + 1.0)
            proposal = weights + step_size * grad
            weights = bounded_simplex_projection(proposal, self.constraints.min_weight, self.constraints.max_weight)
            value = self.objective_value(weights, alpha, risk, current_actual_weight)
            if value > best_value:
                best = weights.copy()
                best_value = value

        return self.apply_trade_constraints(best, current_actual_weight)

    def apply_trade_constraints(self, weights: pd.Series, current_actual_weight: pd.Series) -> pd.Series:
        target_actual = weights * self.constraints.risk_degree
        union_index = target_actual.index.union(current_actual_weight.index)
        current_actual = current_actual_weight.reindex(union_index).fillna(0.0)
        target_actual = target_actual.reindex(union_index).fillna(0.0)
        current_invested = float(current_actual_weight.sum())
        turnover = float((target_actual - current_actual).abs().sum())
        if current_invested > self.constraints.risk_degree * 0.5 and turnover > self.constraints.max_daily_turnover:
            scale = self.constraints.max_daily_turnover / max(turnover, 1e-12)
            target_actual = current_actual + scale * (target_actual - current_actual)
            weights = target_actual / self.constraints.risk_degree
            weights = weights[weights > self.constraints.rebalance_threshold / max(self.constraints.risk_degree, 1e-12)]
            if weights.empty:
                weights = target_actual.sort_values(ascending=False).head(self.constraints.min_positions)
            weights = bounded_simplex_projection(weights, self.constraints.min_weight, self.constraints.max_weight)
        else:
            weights = target_actual[target_actual > 0] / self.constraints.risk_degree

        # Drop microscopic active weights after turnover limiting, then re-project.
        weights = weights[weights >= max(self.constraints.min_weight * 0.5, 1e-6)]
        if len(weights) > self.constraints.max_positions:
            weights = weights.sort_values(ascending=False).head(self.constraints.max_positions)
        if len(weights) < self.constraints.min_positions:
            # If constraints were too tight, keep the current active set rather than returning cash.
            weights = target_actual.sort_values(ascending=False).head(self.constraints.min_positions)
        return bounded_simplex_projection(weights, self.constraints.min_weight, self.constraints.max_weight)


class PortfolioPolicy:
    def __init__(
        self,
        constraints: PortfolioConstraints,
        objective: ObjectiveConfig,
        universe_filter: UniverseFilter | None = None,
        score_calibrator: ScoreCalibrator | None = None,
        parameter_model: StrategyParameterModel | None = None,
    ):
        self.constraints = constraints
        self.objective = objective
        self.universe_filter = universe_filter or UniverseFilter()
        self.score_calibrator = score_calibrator or ScoreCalibrator()
        self.parameter_model = parameter_model or HeuristicStrategyParameterModel()
        self.risk_model = HistoricalRiskModel(shrinkage=objective.covariance_shrinkage)
        self.optimizer = PortfolioOptimizer(constraints, objective)

    def construct(self, state: MarketState) -> PortfolioDecision:
        tradable = self.universe_filter.filter(state)
        if not tradable:
            params = StrategyParameterOutput(
                risk_degree=self.constraints.min_risk_degree,
                alpha_weight=self.objective.alpha_weight,
                variance_aversion=self.objective.variance_aversion,
                cvar_aversion=self.objective.cvar_aversion,
                turnover_penalty=self.objective.turnover_penalty,
                concentration_penalty=self.objective.concentration_penalty,
                exposure_penalty=self.objective.exposure_penalty,
                max_daily_turnover=self.constraints.max_daily_turnover,
            )
            return PortfolioDecision(weights=pd.Series(dtype=float), risk_degree=params.risk_degree, params=params)

        alpha_all = self.score_calibrator.transform(state.score.reindex(tradable), state.exposures.reindex(tradable))
        ranked = alpha_all.sort_values(ascending=False)
        current_names = [
            stock
            for stock in state.current_weight.sort_values(ascending=False).index
            if stock in ranked.index
        ]
        keep_current = [stock for stock in current_names if ranked.index.get_loc(stock) < self.constraints.hold_keep_rank]
        candidates = list(ranked.head(self.constraints.candidate_pool).index)
        candidates = list(dict.fromkeys(candidates + keep_current))
        candidates = candidates[: max(self.constraints.candidate_pool, self.constraints.max_positions)]
        if len(candidates) < self.constraints.min_positions:
            candidates = list(ranked.head(self.constraints.min_positions).index)

        alpha = ranked.reindex(candidates).dropna()
        returns = state.history_returns.reindex(columns=alpha.index)
        exposures = state.exposures.reindex(alpha.index)
        risk = self.risk_model.estimate(returns, exposures)
        params = self.parameter_model.predict(state, alpha, risk, self.constraints, self.objective)
        tuned_constraints = replace(
            self.constraints,
            risk_degree=clamp(params.risk_degree, self.constraints.min_risk_degree, self.constraints.max_risk_degree),
            max_daily_turnover=clamp(params.max_daily_turnover, 0.0, self.constraints.max_daily_turnover),
        )
        tuned_objective = replace(
            self.objective,
            risk_objective=self.objective.risk_objective,
            alpha_weight=max(params.alpha_weight, 0.0),
            variance_aversion=max(params.variance_aversion, 0.0),
            cvar_aversion=max(params.cvar_aversion, 0.0),
            turnover_penalty=max(params.turnover_penalty, 0.0),
            concentration_penalty=max(params.concentration_penalty, 0.0),
            exposure_penalty=max(params.exposure_penalty, 0.0),
        )
        optimizer = PortfolioOptimizer(tuned_constraints, tuned_objective)
        internal_weights = optimizer.optimize(alpha, risk, state.current_weight)
        actual_weights = internal_weights.sort_values(ascending=False) * tuned_constraints.risk_degree
        return PortfolioDecision(weights=actual_weights, risk_degree=tuned_constraints.risk_degree, params=params)
