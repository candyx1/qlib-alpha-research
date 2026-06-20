from __future__ import annotations

import json
from inspect import getfullargspec
from pathlib import Path

from qlib.contrib.data.loader import Alpha158DL
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import QlibDataLoader
from qlib.data.dataset import processor as processor_module
from qlib.data.dataset.processor import Processor
from qlib.utils import get_callable_kwargs

from src.config import resolve_path
from src.factor_mining.genetic import Expr, parse_expr, simplify_expr


DEFAULT_ALPHA_FEATURES = [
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

DEFAULT_STATIC_FIELDS = [
    "$turnover_rate",
    "$volume_ratio",
    "$pe_ttm",
    "$pb",
    "$ps_ttm",
    "$total_mv",
    "$circ_mv",
    "$net_mf_amount",
]

DEFAULT_STATIC_NAMES = [
    "turnover_rate",
    "volume_ratio",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "total_mv",
    "circ_mv",
    "net_mf_amount",
]

GENETIC_TO_QLIB_FIELD = {
    "open": "$open",
    "high": "$high",
    "low": "$low",
    "close": "$close",
    "vol": "$volume",
    "volume": "$volume",
    "amount": "$money",
    "money": "$money",
    "vwap": "$vwap",
    "turnover_rate": "$turnover_rate",
    "volume_ratio": "$volume_ratio",
    "pb": "$pb",
    "pe_ttm": "$pe_ttm",
    "ps_ttm": "$ps_ttm",
    "total_mv": "$total_mv",
    "circ_mv": "$circ_mv",
    "net_mf_amount": "$net_mf_amount",
}


def check_transform_proc(proc_l, fit_start_time, fit_end_time):
    new_l = []
    for proc in proc_l:
        if not isinstance(proc, Processor):
            klass, pkwargs = get_callable_kwargs(proc, processor_module)
            args = getfullargspec(klass).args
            if "fit_start_time" in args and "fit_end_time" in args:
                assert fit_start_time is not None and fit_end_time is not None
                pkwargs.update({"fit_start_time": fit_start_time, "fit_end_time": fit_end_time})
            proc_config = {"class": klass.__name__, "kwargs": pkwargs}
            if isinstance(proc, dict) and "module_path" in proc:
                proc_config["module_path"] = proc["module_path"]
            new_l.append(proc_config)
        else:
            new_l.append(proc)
    return new_l


def expr_to_qlib(expr: Expr) -> str:
    if expr.op == "var":
        name = str(expr.args[0])
        if name not in GENETIC_TO_QLIB_FIELD:
            raise ValueError(f"Unknown mined factor field: {name}")
        return GENETIC_TO_QLIB_FIELD[name]
    if expr.op == "neg":
        # Qlib's expression engine can reject unary minus on Feature objects.
        # Spell negation as binary subtraction so mined neg(...) factors load.
        return f"(0)-({expr_to_qlib(expr.args[0])})"
    if expr.op == "abs":
        return f"Abs({expr_to_qlib(expr.args[0])})"
    if expr.op == "logabs":
        return f"Log(Abs({expr_to_qlib(expr.args[0])})+1)"
    if expr.op in {"rank", "zscore"}:
        # Qlib expressions do not provide cross-sectional rank/zscore. The
        # generated workflow applies a cross-sectional feature processor after
        # loading, so these wrappers are represented by the underlying signal.
        return expr_to_qlib(expr.args[0])
    if expr.op == "mean":
        return f"Mean({expr_to_qlib(expr.args[0])}, {int(expr.args[1])})"
    if expr.op == "std":
        return f"Std({expr_to_qlib(expr.args[0])}, {int(expr.args[1])})"
    if expr.op == "delta":
        return f"Delta({expr_to_qlib(expr.args[0])}, {int(expr.args[1])})"
    if expr.op == "tsrank":
        return f"Rank({expr_to_qlib(expr.args[0])}, {int(expr.args[1])})"
    if expr.op in {"add", "sub", "mul", "div"}:
        left = expr_to_qlib(expr.args[0])
        right = expr_to_qlib(expr.args[1])
        op = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[expr.op]
        if expr.op == "div":
            right = f"({right}+1e-12)"
        return f"({left}){op}({right})"
    raise ValueError(f"Unknown mined factor op: {expr.op}")


def load_mined_factor_config(path=None, top_k=0, prefix="MINED") -> tuple[list[str], list[str]]:
    if not path or int(top_k) <= 0:
        return [], []
    path = resolve_path(path)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = []
    names = []
    seen = set()
    for item in data:
        raw = item.get("deploy_expression") or item.get("expression")
        if not raw:
            continue
        expr = simplify_expr(parse_expr(str(raw)))
        key = str(expr)
        if key in seen:
            continue
        seen.add(key)
        fields.append(expr_to_qlib(expr))
        names.append(f"{prefix}{len(names):03d}")
        if len(names) >= int(top_k):
            break
    return fields, names


class MultiSourceAlpha158Handler(DataHandlerLP):
    """Alpha158 sequence features plus point-in-time fundamental/moneyflow fields."""

    def __init__(
        self,
        instruments="a_stock",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=None,
        learn_processors=None,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        alpha_features=None,
        static_fields=None,
        static_names=None,
        mined_factor_path=None,
        mined_top_k=0,
        mined_prefix="MINED",
        label=None,
        **kwargs,
    ):
        infer_processors = check_transform_proc(infer_processors or [], fit_start_time, fit_end_time)
        learn_processors = check_transform_proc(
            learn_processors
            or [
                {"class": "DropnaLabel"},
                {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
            ],
            fit_start_time,
            fit_end_time,
        )

        feature_config = self.get_feature_config(
            alpha_features,
            static_fields,
            static_names,
            mined_factor_path=mined_factor_path,
            mined_top_k=mined_top_k,
            mined_prefix=mined_prefix,
        )
        data_loader = {
            "class": "QlibDataLoader",
            "module_path": "qlib.data.dataset.loader",
            "kwargs": {
                "config": {
                    "feature": feature_config,
                    "label": label or self.get_label_config(),
                },
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    @staticmethod
    def get_feature_config(
        alpha_features=None,
        static_fields=None,
        static_names=None,
        mined_factor_path=None,
        mined_top_k=0,
        mined_prefix="MINED",
    ):
        alpha_features = alpha_features or DEFAULT_ALPHA_FEATURES
        static_fields = static_fields or DEFAULT_STATIC_FIELDS
        static_names = static_names or DEFAULT_STATIC_NAMES

        alpha_fields_all, alpha_names_all = Alpha158DL.get_feature_config()
        alpha_map = dict(zip(alpha_names_all, alpha_fields_all))
        missing = [name for name in alpha_features if name not in alpha_map]
        if missing:
            raise ValueError(f"Unknown Alpha158 features: {missing}")

        mined_fields, mined_names = load_mined_factor_config(mined_factor_path, mined_top_k, mined_prefix)
        fields = [alpha_map[name] for name in alpha_features] + list(static_fields) + mined_fields
        names = list(alpha_features) + list(static_names) + mined_names
        return fields, names

    @staticmethod
    def get_label_config():
        return ["Ref($close, -2) / Ref($close, -1) - 1"], ["LABEL0"]
