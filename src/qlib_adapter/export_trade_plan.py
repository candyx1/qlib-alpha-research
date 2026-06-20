from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.data_panel import tushare_symbol
from src.utils import ensure_dir


DEFAULT_TECH_KEYWORDS = [
    "软件",
    "半导体",
    "芯片",
    "元器件",
    "电子",
    "通信",
    "互联网",
    "IT",
    "电脑",
    "计算机",
    "云",
    "人工智能",
    "信息",
    "光学",
    "光电",
    "自动化",
    "机器人",
    "电器仪表",
    "专用机械",
]

TECH_PREFIXES = ("300", "301", "688", "689")


def read_csv_auto(path: str | Path) -> pd.DataFrame:
    path = resolve_path(path)
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return pd.read_csv(path)


def load_score(path: str | Path) -> pd.Series:
    obj = pd.read_pickle(resolve_path(path))
    if isinstance(obj, pd.DataFrame):
        obj = obj["score"] if "score" in obj.columns else obj.iloc[:, 0]
    if not isinstance(obj.index, pd.MultiIndex):
        raise ValueError("pred must use datetime/instrument MultiIndex.")
    return obj.astype(float).replace([np.inf, -np.inf], np.nan).dropna().sort_index()


def score_for_date(score: pd.Series, date: str | None) -> tuple[pd.Timestamp, pd.Series]:
    date_level = "datetime" if "datetime" in score.index.names else score.index.names[0]
    dates = pd.DatetimeIndex(score.index.get_level_values(date_level).unique()).sort_values()
    if len(dates) == 0:
        raise RuntimeError("No dates found in pred.")
    target = pd.Timestamp(date) if date else dates[-1]
    if target not in set(dates):
        earlier = dates[dates <= target]
        if len(earlier) == 0:
            raise ValueError(f"No score date <= {target.date()} exists in pred.")
        target = earlier[-1]
    today = score.xs(target, level=date_level).astype(float).dropna().sort_values(ascending=False)
    return target, today


def load_basic(path: str | Path) -> pd.DataFrame:
    basic = read_csv_auto(path).copy()
    if "ts_code" not in basic.columns:
        raise ValueError(f"basic file must contain ts_code: {path}")
    basic["ts_code"] = basic["ts_code"].astype(str)
    for col in ["name", "industry", "market"]:
        if col not in basic.columns:
            basic[col] = ""
        basic[col] = basic[col].fillna("").astype(str)
    return basic[["ts_code", "name", "industry", "market"]].drop_duplicates("ts_code")


def attach_basic(ranked: pd.DataFrame, basic: pd.DataFrame, tech_keywords: list[str]) -> pd.DataFrame:
    out = ranked.copy()
    out["ts_code"] = out["instrument"].map(tushare_symbol)
    out = out.merge(basic, on="ts_code", how="left")
    out[["name", "industry", "market"]] = out[["name", "industry", "market"]].fillna("")
    code6 = out["ts_code"].str[:6]
    out["is_bj"] = out["ts_code"].str.endswith(".BJ") | code6.str.startswith(("4", "8", "9"))
    out["is_st"] = out["name"].str.upper().str.contains("ST", regex=False)
    industry_text = out["industry"] + "|" + out["name"] + "|" + out["market"]
    keyword_pattern = "|".join(tech_keywords)
    out["tech_by_industry"] = industry_text.str.contains(keyword_pattern, regex=True, case=False, na=False)
    out["tech_by_prefix"] = code6.str.startswith(TECH_PREFIXES)
    out["is_tech"] = out["tech_by_industry"] | out["tech_by_prefix"]
    out["eligible"] = ~(out["is_bj"] | out["is_st"])
    return out


def load_current_holdings(path: str | Path | None) -> set[str]:
    if not path:
        return set()
    frame = read_csv_auto(path)
    if "ts_code" in frame.columns:
        return set(frame["ts_code"].astype(str))
    if "instrument" in frame.columns:
        return set(frame["instrument"].astype(str).map(tushare_symbol))
    raise ValueError("current holdings CSV must contain ts_code or instrument column.")


def select_with_tech_tilt(
    ranked: pd.DataFrame,
    *,
    current: set[str],
    topk: int,
    n_drop: int,
    candidate_pool: int,
    tech_quota: int,
    max_tech: int,
) -> tuple[list[str], set[str], set[str]]:
    eligible = ranked.loc[ranked["eligible"]].copy()
    current = {code for code in current if code in set(eligible["ts_code"])}

    if current:
        current_scores = eligible.loc[eligible["ts_code"].isin(current)].sort_values("score", ascending=True)
        sell = set(current_scores.head(max(n_drop, 0))["ts_code"])
    else:
        sell = set()
    keep = current - sell

    selected = [code for code in eligible["ts_code"] if code in keep]
    selected_set = set(selected)
    tech_count = int(eligible.loc[eligible["ts_code"].isin(selected_set), "is_tech"].sum())

    pool = eligible.head(max(candidate_pool, topk)).copy()
    buy_pool = pool.loc[~pool["ts_code"].isin(selected_set)]

    if tech_quota > tech_count:
        for _, row in buy_pool.loc[buy_pool["is_tech"]].iterrows():
            code = str(row["ts_code"])
            if code in selected_set:
                continue
            if tech_count >= max_tech:
                break
            selected.append(code)
            selected_set.add(code)
            tech_count += 1
            if len(selected) >= topk or tech_count >= tech_quota:
                break

    for _, row in eligible.iterrows():
        code = str(row["ts_code"])
        if code in selected_set:
            continue
        is_tech = bool(row["is_tech"])
        if is_tech and tech_count >= max_tech:
            continue
        selected.append(code)
        selected_set.add(code)
        if is_tech:
            tech_count += 1
        if len(selected) >= topk:
            break

    selected = selected[:topk]
    buy = set(selected) - keep
    sell = sell if current else set()
    return selected, sell, buy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Final pred/blend pkl.")
    parser.add_argument("--date", default=None, help="Score date. Default: latest available date.")
    parser.add_argument("--basic", default="data/basic.csv")
    parser.add_argument("--current-holdings", default=None, help="CSV with ts_code or instrument column.")
    parser.add_argument("--output-dir", default="outputs/trade_plans")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--n-drop", type=int, default=1)
    parser.add_argument("--candidate-pool", type=int, default=50)
    parser.add_argument("--tech-quota", type=int, default=0, help="Prefer at least this many tech names if available in candidate pool.")
    parser.add_argument("--max-tech", type=int, default=999, help="Do not select more than this many tech names.")
    parser.add_argument("--tech-keywords", default=",".join(DEFAULT_TECH_KEYWORDS))
    parser.add_argument("--top-n-export", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score = load_score(args.pred)
    score_date, today = score_for_date(score, args.date)
    ranked = today.reset_index()
    ranked.columns = ["instrument", "score"]
    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    keywords = [item.strip() for item in str(args.tech_keywords).split(",") if item.strip()]
    basic = load_basic(args.basic)
    ranked = attach_basic(ranked, basic, keywords)
    current = load_current_holdings(args.current_holdings)
    selected, sell, buy = select_with_tech_tilt(
        ranked,
        current=current,
        topk=args.topk,
        n_drop=args.n_drop,
        candidate_pool=args.candidate_pool,
        tech_quota=args.tech_quota,
        max_tech=args.max_tech,
    )

    selected_set = set(selected)
    actions = []
    for _, row in ranked.iterrows():
        code = str(row["ts_code"])
        if code in sell:
            action = "SELL"
        elif code in buy:
            action = "BUY"
        elif code in selected_set:
            action = "HOLD" if code in current else "BUY"
        else:
            action = "WATCH" if int(row["rank"]) <= args.candidate_pool else ""
        actions.append(action)
    ranked["action"] = actions
    ranked["target_weight"] = np.where(ranked["ts_code"].isin(selected_set), 1.0 / max(len(selected_set), 1), 0.0)

    output_dir = ensure_dir(resolve_path(args.output_dir))
    date_text = score_date.strftime("%Y-%m-%d")
    rank_path = output_dir / f"score_rank_{date_text}.csv"
    plan_path = output_dir / f"trade_plan_{date_text}.csv"
    ranked.head(args.top_n_export).to_csv(rank_path, index=False)
    plan = ranked.loc[ranked["action"].isin(["SELL", "BUY", "HOLD"])].copy()
    plan = plan.sort_values(["action", "rank"], ascending=[True, True])
    plan.to_csv(plan_path, index=False)

    print(f"score_date={date_text}")
    print(f"selected={selected}")
    print(f"sell={sorted(sell)}")
    print(f"buy={sorted(buy)}")
    print(f"tech_count={int(ranked.loc[ranked['ts_code'].isin(selected_set), 'is_tech'].sum())}/{len(selected_set)}")
    print(f"saved rank to {rank_path}")
    print(f"saved trade plan to {plan_path}")
    cols = ["rank", "ts_code", "name", "industry", "score", "is_tech", "tech_by_prefix", "action", "target_weight"]
    print(ranked.loc[ranked["action"].isin(["SELL", "BUY", "HOLD", "WATCH"]), cols].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
