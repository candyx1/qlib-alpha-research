from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import load_config, resolve_path
from src.data_panel import list_daily_files, load_basic, load_panel, qlib_symbol
from src.factor_mining.factor_combiner import rank_ic_by_day
from src.utils import ensure_dir


_LINK_PATTERN: re.Pattern[str] | None = None
_LINK_ALIAS_TO_CODES: dict[str, list[str]] | None = None
_LINK_TRADING_DATES: pd.DatetimeIndex | None = None
_LINK_MAX_STOCKS_PER_NEWS: int = 8
_LINK_DROP_BROAD_NEWS: bool = True


POSITIVE_WORDS = [
    "上涨",
    "增长",
    "增持",
    "利好",
    "突破",
    "中标",
    "签约",
    "盈利",
    "预增",
    "扭亏",
    "回购",
    "涨停",
    "创新高",
    "获批",
    "合作",
    "扩产",
    "订单",
]
NEGATIVE_WORDS = [
    "下跌",
    "下降",
    "减持",
    "利空",
    "亏损",
    "预亏",
    "处罚",
    "调查",
    "诉讼",
    "违约",
    "退市",
    "跌停",
    "暴跌",
    "风险",
    "事故",
    "停产",
    "监管",
    "警示",
]

EVENT_RULES = {
    "earnings_positive": ["预增", "扭亏", "盈利增长", "利润增长", "超预期", "业绩增长"],
    "earnings_negative": ["预亏", "亏损", "下修", "不及预期", "业绩下降", "利润下降"],
    "contract_positive": ["中标", "签订合同", "签约", "订单", "采购"],
    "buyback_positive": ["回购"],
    "shareholder_increase": ["增持"],
    "shareholder_reduce": ["减持", "拟减持", "清仓式减持"],
    "regulatory_negative": ["处罚", "监管", "问询", "立案", "调查", "警示函"],
    "default_negative": ["违约", "债务", "逾期", "无法兑付"],
    "delist_negative": ["退市", "ST", "风险警示"],
    "lawsuit_negative": ["诉讼", "仲裁", "赔偿"],
    "ma_event": ["并购", "重组", "收购"],
    "product_launch": ["新产品", "获批", "临床", "发布"],
    "policy_positive": ["政策利好", "支持", "鼓励"],
    "policy_negative": ["限制", "整治", "严查"],
}
POSITIVE_EVENTS = {
    "earnings_positive",
    "contract_positive",
    "buyback_positive",
    "shareholder_increase",
    "product_launch",
    "policy_positive",
}
NEGATIVE_EVENTS = {
    "earnings_negative",
    "shareholder_reduce",
    "regulatory_negative",
    "default_negative",
    "delist_negative",
    "lawsuit_negative",
    "policy_negative",
}


def normalize_title(text: str) -> str:
    text = str(text)
    text = re.sub(r"【.*?】", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^\w\u4e00-\u9fff]+", "", text)
    return text.lower()


def clean_alias(text: str) -> str:
    text = str(text).strip()
    text = text.replace("*", "").replace("ＳＴ", "").replace("ST", "").replace("Ａ", "A")
    text = re.sub(r"\s+", "", text)
    return text


def build_alias_map(root: str | Path, alias_file: str | Path | None = None) -> tuple[re.Pattern[str], dict[str, list[str]]]:
    basic = load_basic(root)
    alias_to_codes: dict[str, list[str]] = {}
    for _, row in basic.iterrows():
        code = str(row["ts_code"])
        aliases = {clean_alias(row.get("name", ""))}
        if "symbol" in row:
            symbol = str(row["symbol"]).zfill(6)
            aliases.add(symbol)
        if "cnspell" in row and pd.notna(row["cnspell"]):
            aliases.add(str(row["cnspell"]).strip())
        for alias in aliases:
            if len(alias) < 2:
                continue
            alias_to_codes.setdefault(alias, []).append(code)
    if alias_file:
        path = resolve_path(alias_file)
        if path.exists():
            alias_frame = pd.read_csv(path)
            if {"ts_code", "alias"}.issubset(alias_frame.columns):
                for _, row in alias_frame.iterrows():
                    alias = clean_alias(row["alias"])
                    code = str(row["ts_code"])
                    if len(alias) >= 2:
                        alias_to_codes.setdefault(alias, []).append(code)
    pattern = re.compile("|".join(re.escape(a) for a in sorted(alias_to_codes, key=len, reverse=True)))
    return pattern, alias_to_codes


def sentiment_score(text: str) -> float:
    text = str(text)
    pos = sum(text.count(word) for word in POSITIVE_WORDS)
    neg = sum(text.count(word) for word in NEGATIVE_WORDS)
    if pos == 0 and neg == 0:
        return 0.0
    return float((pos - neg) / (pos + neg))


def classify_events(text: str) -> dict[str, float]:
    text = str(text)
    flags = {}
    for name, keywords in EVENT_RULES.items():
        flags[name] = float(any(keyword in text for keyword in keywords))
    flags["event_positive_score"] = float(sum(flags[name] for name in POSITIVE_EVENTS))
    flags["event_negative_score"] = float(sum(flags[name] for name in NEGATIVE_EVENTS))
    return flags


def read_news_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8")
    if "datetime" not in frame.columns:
        raise ValueError(f"{path} is missing datetime column.")
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    frame = frame.dropna(subset=["datetime"])
    if "title" not in frame.columns:
        frame["title"] = ""
    if "content" not in frame.columns:
        frame["content"] = ""
    return frame[["datetime", "title", "content"]].copy()


def next_trading_date(date: pd.Timestamp, trading_dates: pd.DatetimeIndex) -> pd.Timestamp | None:
    pos = trading_dates.searchsorted(pd.Timestamp(date).normalize(), side="right")
    if pos >= len(trading_dates):
        return None
    return pd.Timestamp(trading_dates[pos])


def link_news_to_stocks(
    news_root: str | Path,
    data_root: str | Path,
    trading_dates: pd.DatetimeIndex,
    start: str,
    end: str,
    max_stocks_per_news: int,
    n_jobs: int,
    alias_file: str | Path | None = None,
    drop_broad_news: bool = True,
) -> pd.DataFrame:
    pattern, alias_to_codes = build_alias_map(data_root, alias_file)
    files = list_daily_files(news_root, start=start, end=end)
    if n_jobs > 1 and len(files) > 1:
        ctx_name = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(ctx_name)
        with ctx.Pool(
            processes=n_jobs,
            initializer=_init_link_worker,
            initargs=(pattern, alias_to_codes, trading_dates, max_stocks_per_news, drop_broad_news),
        ) as pool:
            chunks = []
            for i, chunk in enumerate(pool.imap_unordered(_link_news_file_worker, files), start=1):
                chunks.extend(chunk)
                if i % 100 == 0:
                    print(f"linked news files {i}/{len(files)}", flush=True)
        frame = pd.DataFrame(chunks)
    else:
        _init_link_worker(pattern, alias_to_codes, trading_dates, max_stocks_per_news, drop_broad_news)
        frame = pd.DataFrame([row for path in files for row in _link_news_file_worker(path)])
    if frame.empty:
        return frame
    frame = frame.drop_duplicates(["title_key", "ts_code"], keep="first").drop(columns=["title_key"])
    frame = add_title_novelty(frame.reset_index(drop=True))
    return frame


def title_similarity(left: str, right: str) -> float:
    a = set(str(left))
    b = set(str(right))
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def add_title_novelty(frame: pd.DataFrame, lookback_days: int = 5) -> pd.DataFrame:
    if frame.empty:
        frame["novelty"] = []
        return frame
    out = frame.sort_values(["ts_code", "trade_date"]).copy()
    novelty = []
    for _, group in out.groupby("ts_code", sort=False):
        recent: list[tuple[pd.Timestamp, str]] = []
        for _, row in group.iterrows():
            date = pd.Timestamp(row["trade_date"])
            key = normalize_title(row.get("title", ""))
            recent = [(d, k) for d, k in recent if (date - d).days <= lookback_days]
            max_sim = max((title_similarity(key, old) for _, old in recent), default=0.0)
            novelty.append(max(0.0, 1.0 - max_sim))
            recent.append((date, key))
    out["novelty"] = novelty
    return out.reset_index(drop=True)


def _init_link_worker(
    pattern: re.Pattern[str],
    alias_to_codes: dict[str, list[str]],
    trading_dates: pd.DatetimeIndex,
    max_stocks_per_news: int,
    drop_broad_news: bool,
) -> None:
    global _LINK_PATTERN, _LINK_ALIAS_TO_CODES, _LINK_TRADING_DATES, _LINK_MAX_STOCKS_PER_NEWS, _LINK_DROP_BROAD_NEWS
    _LINK_PATTERN = pattern
    _LINK_ALIAS_TO_CODES = alias_to_codes
    _LINK_TRADING_DATES = trading_dates
    _LINK_MAX_STOCKS_PER_NEWS = max_stocks_per_news
    _LINK_DROP_BROAD_NEWS = bool(drop_broad_news)


def _match_entity_weights(text: str, weight: float) -> dict[str, float]:
    if _LINK_PATTERN is None or _LINK_ALIAS_TO_CODES is None:
        return {}
    out: dict[str, float] = {}
    for match in _LINK_PATTERN.finditer(str(text)):
        for code in _LINK_ALIAS_TO_CODES.get(match.group(0), []):
            out[code] = max(out.get(code, 0.0), weight)
    return out


def _link_news_file_worker(path: str | Path) -> list[dict]:
    if _LINK_PATTERN is None or _LINK_ALIAS_TO_CODES is None or _LINK_TRADING_DATES is None:
        raise RuntimeError("Link worker is not initialized.")
    seen_titles = set()
    rows = []
    day = read_news_file(Path(path))
    for _, row in day.iterrows():
        title = str(row["title"])
        content = str(row["content"])
        key = normalize_title(title or content[:80])
        if not key or key in seen_titles:
            continue
        seen_titles.add(key)
        text = f"{title} {content}"
        weights = _match_entity_weights(title, 1.0)
        for code, weight in _match_entity_weights(content, 0.5).items():
            weights[code] = max(weights.get(code, 0.0), weight)
        if not weights:
            continue
        if _LINK_DROP_BROAD_NEWS and len(weights) > _LINK_MAX_STOCKS_PER_NEWS:
            continue
        effective_date = next_trading_date(pd.Timestamp(row["datetime"]), _LINK_TRADING_DATES)
        if effective_date is None:
            continue
        sent = sentiment_score(text)
        event_flags = classify_events(text)
        selected_codes = sorted(weights, key=lambda code: weights[code], reverse=True)[:_LINK_MAX_STOCKS_PER_NEWS]
        for code in selected_codes:
            rows.append(
                {
                    "trade_date": effective_date,
                    "ts_code": code,
                    "sentiment": sent,
                    "positive": float(sent > 0),
                    "negative": float(sent < 0),
                    "title": title,
                    "title_key": key,
                    "entity_weight": float(weights[code]),
                    **event_flags,
                }
            )
    return rows


def decay(values: pd.Series, window: int, lam: float) -> pd.Series:
    weights = np.array([lam**i for i in range(window)], dtype=float)

    def calc(arr: np.ndarray) -> float:
        w = weights[: len(arr)][::-1]
        return float(np.dot(arr, w) / (w.sum() + 1e-12))

    return values.rolling(window, min_periods=1).apply(calc, raw=True)


def build_news_features(links: pd.DataFrame, panel: pd.DataFrame, decay_lambda: float) -> tuple[pd.DataFrame, list[str]]:
    base = panel[["trade_date", "ts_code", "label"]].copy()
    event_cols = list(EVENT_RULES) + ["event_positive_score", "event_negative_score"]
    if links.empty:
        for col in [
            "news_count_1d",
            "news_count_3d",
            "news_count_5d",
            "sent_mean_1d",
            "sent_sum_1d",
            "sent_max_1d",
            "sent_min_1d",
            "sent_std_1d",
            "sent_decay_3d",
            "sent_decay_5d",
            "neg_news_count_1d",
            "neg_news_count_3d",
            "neg_sent_min_3d",
            "abnormal_news_count_1d",
        "news_count_z20",
        "has_news",
        "entity_weight_mean_1d",
        "novelty_mean_1d",
        "novelty_max_1d",
        "novelty_weighted_sent_1d",
        "novelty_weighted_sent_decay_3d",
            *[f"{col}_1d" for col in event_cols],
            *[f"{col}_3d" for col in event_cols],
        ]:
            base[col] = 0.0
        return base, [c for c in base.columns if c not in {"trade_date", "ts_code", "label"}]

    agg_spec = {
        "news_count_1d": ("sentiment", "size"),
        "sent_mean_1d": ("sentiment", "mean"),
        "sent_sum_1d": ("sentiment", "sum"),
        "sent_max_1d": ("sentiment", "max"),
        "sent_min_1d": ("sentiment", "min"),
        "sent_std_1d": ("sentiment", "std"),
        "neg_news_count_1d": ("negative", "sum"),
        "pos_news_count_1d": ("positive", "sum"),
    }
    for col in event_cols:
        if col in links.columns:
            agg_spec[f"{col}_1d"] = (col, "sum")
    if "novelty" in links.columns:
        links = links.copy()
        links["novelty_weighted_sent"] = links["sentiment"] * links["novelty"]
        agg_spec["novelty_mean_1d"] = ("novelty", "mean")
        agg_spec["novelty_max_1d"] = ("novelty", "max")
        agg_spec["novelty_weighted_sent_num_1d"] = ("novelty_weighted_sent", "sum")
        agg_spec["novelty_weight_1d"] = ("novelty", "sum")
    if "entity_weight" in links.columns:
        agg_spec["entity_weight_mean_1d"] = ("entity_weight", "mean")
    daily = (
        links.groupby(["trade_date", "ts_code"], sort=False)
        .agg(**agg_spec)
        .reset_index()
    )
    data = base.merge(daily, on=["trade_date", "ts_code"], how="left")
    fill_zero = [
        "news_count_1d",
        "sent_mean_1d",
        "sent_sum_1d",
        "sent_max_1d",
        "sent_min_1d",
        "sent_std_1d",
        "neg_news_count_1d",
        "pos_news_count_1d",
        "novelty_mean_1d",
        "novelty_max_1d",
        "novelty_weighted_sent_num_1d",
        "novelty_weight_1d",
        "entity_weight_mean_1d",
        *[f"{col}_1d" for col in event_cols],
    ]
    data[[col for col in fill_zero if col in data.columns]] = data[[col for col in fill_zero if col in data.columns]].fillna(0.0)
    data["has_news"] = (data["news_count_1d"] > 0).astype(float)
    if "novelty_weighted_sent_num_1d" in data.columns:
        data["novelty_weighted_sent_1d"] = data["novelty_weighted_sent_num_1d"] / (data["novelty_weight_1d"] + 1e-12)
    else:
        data["novelty_mean_1d"] = 0.0
        data["novelty_max_1d"] = 0.0
        data["novelty_weighted_sent_1d"] = 0.0
    data = data.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    grouped = data.groupby("ts_code", sort=False)
    data["news_count_3d"] = grouped["news_count_1d"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    data["news_count_5d"] = grouped["news_count_1d"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    data["neg_news_count_3d"] = grouped["neg_news_count_1d"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    for col in event_cols:
        daily_col = f"{col}_1d"
        if daily_col in data.columns:
            data[f"{col}_3d"] = grouped[daily_col].transform(lambda s: s.rolling(3, min_periods=1).sum())
    data["sent_decay_3d"] = grouped["sent_mean_1d"].transform(lambda s: decay(s, 3, decay_lambda))
    data["sent_decay_5d"] = grouped["sent_mean_1d"].transform(lambda s: decay(s, 5, decay_lambda))
    data["novelty_weighted_sent_decay_3d"] = grouped["novelty_weighted_sent_1d"].transform(lambda s: decay(s, 3, decay_lambda))
    data["neg_sent_min_3d"] = grouped["sent_min_1d"].transform(lambda s: s.rolling(3, min_periods=1).min())
    prev_mean = grouped["news_count_1d"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    prev_std = grouped["news_count_1d"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).std())
    data["abnormal_news_count_1d"] = (data["news_count_1d"] - prev_mean).fillna(0.0)
    data["news_count_z20"] = ((data["news_count_1d"] - prev_mean) / (prev_std.replace(0, np.nan) + 1e-12)).fillna(0.0)
    feature_cols = [
        "news_count_1d",
        "news_count_3d",
        "news_count_5d",
        "sent_mean_1d",
        "sent_sum_1d",
        "sent_max_1d",
        "sent_min_1d",
        "sent_std_1d",
        "sent_decay_3d",
        "sent_decay_5d",
        "neg_news_count_1d",
        "neg_news_count_3d",
        "neg_sent_min_3d",
        "abnormal_news_count_1d",
        "news_count_z20",
        "has_news",
        "novelty_mean_1d",
        "novelty_max_1d",
        "novelty_weighted_sent_1d",
        "novelty_weighted_sent_decay_3d",
        "entity_weight_mean_1d",
        *[f"{col}_1d" for col in event_cols if f"{col}_1d" in data.columns],
        *[f"{col}_3d" for col in event_cols if f"{col}_3d" in data.columns],
    ]
    data[feature_cols] = data[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return data, feature_cols


def split_mask(frame: pd.DataFrame, start: str, end: str) -> pd.Series:
    dates = pd.to_datetime(frame["trade_date"])
    return (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))


def cs_rank_zscore_features(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in cols:
        rank = out.groupby("trade_date", sort=False)[col].rank(pct=True)
        mean = rank.groupby(out["trade_date"]).transform("mean")
        std = rank.groupby(out["trade_date"]).transform("std").replace(0, np.nan)
        out[col] = ((rank - mean) / std).fillna(0.0)
    return out


def pred_series(frame: pd.DataFrame, score_col: str = "score") -> pd.Series:
    idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime(frame["trade_date"]), frame["ts_code"].map(qlib_symbol)],
        names=["datetime", "instrument"],
    )
    return pd.Series(frame[score_col].to_numpy(float), index=idx, name="score").sort_index()


def add_news_label(panel: pd.DataFrame, data_root: str | Path, horizon: int, mode: str) -> pd.DataFrame:
    out = panel.sort_values(["ts_code", "trade_date"]).copy()
    future = out.groupby("ts_code", sort=False)["close"].shift(-horizon) / out["close"] - 1.0
    if mode == "return":
        out["label"] = future
        return out
    if mode == "bottom20":
        rank = future.groupby(out["trade_date"]).rank(pct=True)
        out["label"] = (rank <= 0.20).astype(float)
        out.loc[future.isna(), "label"] = np.nan
        return out
    if mode == "industry_excess":
        basic = load_basic(data_root)[["ts_code", "industry"]].copy()
        out = out.merge(basic, on="ts_code", how="left")
        industry_mean = future.groupby([out["trade_date"], out["industry"]]).transform("mean")
        out["label"] = future - industry_mean
        out = out.drop(columns=["industry"])
        return out
    raise ValueError(f"Unknown label mode: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--news-root", default="data/news")
    parser.add_argument("--data-start", default="2019-01-01")
    parser.add_argument("--data-end", default="2026-05-22")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2024-09-30")
    parser.add_argument("--valid-start", default="2024-10-01")
    parser.add_argument("--valid-end", default="2024-12-31")
    parser.add_argument("--pred-start", default="2025-01-01")
    parser.add_argument("--pred-end", default="2026-05-22")
    parser.add_argument("--label-horizon", type=int, default=1)
    parser.add_argument("--label-mode", choices=["return", "industry_excess", "bottom20"], default="return")
    parser.add_argument("--ridge-alpha", type=float, default=50.0)
    parser.add_argument("--decay-lambda", type=float, default=0.7)
    parser.add_argument("--max-stocks-per-news", type=int, default=8)
    parser.add_argument("--alias-file", default=None)
    parser.add_argument("--keep-broad-news", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/news_alpha")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_root = args.data_root or config["data"].get("root", "data")
    panel = load_panel(data_root, start=args.data_start, end=args.data_end)
    panel = add_news_label(panel, data_root, args.label_horizon, args.label_mode)
    panel = panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    trading_dates = pd.DatetimeIndex(sorted(pd.to_datetime(panel["trade_date"]).unique()))
    links = link_news_to_stocks(
        resolve_path(args.news_root),
        data_root,
        trading_dates,
        args.data_start,
        args.data_end,
        args.max_stocks_per_news,
        args.n_jobs,
        args.alias_file,
        not args.keep_broad_news,
    )
    features, cols = build_news_features(links, panel, args.decay_lambda)
    features = cs_rank_zscore_features(features, cols)
    train = features.loc[split_mask(features, args.train_start, args.train_end)].copy()
    valid = features.loc[split_mask(features, args.valid_start, args.valid_end)].copy()
    pred_frame = features.loc[split_mask(features, args.pred_start, args.pred_end)].copy()
    train_fit = train.dropna(subset=["label"]).copy()
    if train_fit.empty:
        raise RuntimeError("No non-NaN training labels for news alpha model.")
    model = Ridge(alpha=args.ridge_alpha)
    model.fit(train_fit[cols].to_numpy(float), train_fit["label"].to_numpy(float))
    for part in [train, valid, pred_frame]:
        part["score"] = model.predict(part[cols].to_numpy(float))

    output_dir = ensure_dir(resolve_path(args.output_dir))
    pd.Series(model.coef_, index=cols, name="coef").to_csv(output_dir / "ridge_coefficients.csv")
    pred = pred_series(pred_frame)
    pred.to_pickle(output_dir / "news_pred.pkl")
    links.to_csv(output_dir / "linked_news.csv", index=False)
    features[["trade_date", "ts_code", "label", *cols]].to_parquet(output_dir / "news_features.parquet", index=False)
    metrics = []
    for name, part in [("train", train), ("valid", valid), ("pred_window", pred_frame)]:
        ic = rank_ic_by_day(part["score"], part["label"], part["trade_date"])
        metrics.append(
            {
                "split": name,
                "rank_ic": float(ic.mean()) if not ic.empty else np.nan,
                "rank_icir": float(ic.mean() / ic.std(ddof=1)) if len(ic) > 1 and ic.std(ddof=1) else np.nan,
                "rows": int(len(part)),
                "news_rows": int((part["has_news"] > 0).sum()),
                "stock_day_news_coverage": float((part["has_news"] > 0).mean()),
            }
        )
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(output_dir / "news_alpha_metrics.csv", index=False)
    diagnostics = {
        "linked_news_rows": int(len(links)),
        "linked_stock_days": int(links[["trade_date", "ts_code"]].drop_duplicates().shape[0]) if not links.empty else 0,
        "feature_columns": cols,
        "asof_rule": "effective_date = next trading day after publish date",
        "label_horizon": int(args.label_horizon),
        "label_mode": args.label_mode,
        "alias_file": args.alias_file,
        "drop_broad_news": not args.keep_broad_news,
    }
    (output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics_frame)
    print(json.dumps(diagnostics, indent=2, ensure_ascii=False))
    print(f"Saved news pred to {output_dir / 'news_pred.pkl'}")


if __name__ == "__main__":
    main()
