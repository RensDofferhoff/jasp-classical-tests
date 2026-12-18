"""Shared statistical utilities, QML coercion, D11 safety, and Vega-Lite v6 charts for `jasp_classical_tests`."""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import optimize, stats

import jasp
import jasp_graphs as jg

Alternative = Literal["two-sided", "greater", "less"]
_CLEAN_ID_RE = re.compile(r"[^A-Za-z0-9_\-]+")


# ── QML Unwrapping & Option Coercion ──────────────────────────────────────────


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML payload dictionaries like `{'value': ..., 'types': ...}`."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val or len(val) <= 3
    ):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return str(unwrap_qml(v[0]) or "") if v else ""
    return str(v)


def coerce_pairs(val: Any) -> list[tuple[str, str]]:
    """Coerce JASP QML `pairs` (`[[a, b], ...]` or wrapped) into `(v1, v2)` pairs."""
    v = unwrap_qml(val)
    if not isinstance(v, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in v:
        u = unwrap_qml(item)
        if isinstance(u, (list, tuple)) and len(u) >= 2:
            a = str(unwrap_qml(u[0]) or "")
            b = str(unwrap_qml(u[1]) or "")
            if a and b:
                pairs.append((a, b))
    return pairs


def coerce_float(val: Any, default: float | None = None) -> float | None:
    v = unwrap_qml(val)
    if v is None or v == "" or isinstance(v, bool):
        return default
    if isinstance(v, (int, float)):
        fv = float(v)
        return fv if math.isfinite(fv) else default
    if isinstance(v, str):
        try:
            fv = float(v.strip())
            return fv if math.isfinite(fv) else default
        except ValueError:
            return default
    return default


def coerce_int(val: Any, default: int | None = None) -> int | None:
    fv = coerce_float(val, None)
    if fv is None:
        return default
    return int(round(fv))


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    if isinstance(val, bool):
        return default
    fv = coerce_float(val, default)
    if fv is None:
        return default
    if 1.0 < fv <= 100.0:
        return fv / 100.0
    return fv


def normalize_alternative(val: Any) -> Alternative:
    v = str(unwrap_qml(val) or "two-sided")
    if v in ("twoSided", "two.sided", "two-sided"):
        return "two-sided"
    if v == "greater":
        return "greater"
    if v == "less":
        return "less"
    return "two-sided"


def apply_aliases(data: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    out = dict(data)
    for src, dst in mapping.items():
        if src in out and dst not in out:
            out[dst] = out[src]
    return out


_ALLOWED_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}
_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_math_ast(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_math_ast(node.left)
        right = _eval_math_ast(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise ValueError("Unsupported binary operator")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _ALLOWED_FUNCS
    ):
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Function requires exactly 1 positional argument")
        return float(_ALLOWED_FUNCS[node.func.id](_eval_math_ast(node.args[0])))
    raise ValueError("Unsupported expression")


def parse_formula_num(val: Any, default: float = float("nan"), name: str = "value") -> float:
    """Safely parse a numeric or QML FormulaField expression (e.g. `'1/2'`)."""
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        if not v:
            return default
        v = unwrap_qml(v[0])
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid numeric value for '{name}'.")
        return fv
    s = str(v).strip()
    if not s:
        return default
    try:
        fv = float(s)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid numeric value for '{name}': '{s}'")
        return fv
    except ValueError:
        pass

    expr_src = s.replace("^", "**")
    try:
        tree = ast.parse(expr_src, mode="eval")
        res = float(_eval_math_ast(tree))
    except Exception as exc:
        raise ValueError(f"Invalid expression for '{name}': '{s}'") from exc
    if not math.isfinite(res):
        raise ValueError(f"Expression for '{name}' must evaluate to a finite number: '{s}'")
    return res


def raw_formula_str(val: Any, parsed_num: float) -> str:
    v = unwrap_qml(val)
    if isinstance(v, str) and v.strip():
        return v.strip()
    if math.isfinite(parsed_num) and parsed_num == int(parsed_num):
        return str(int(parsed_num))
    return f"{parsed_num:g}"


# ── D11 Safety, Dataset Projection & Factor Coercion ──────────────────────────


def clean_id(text: str) -> str:
    out = _CLEAN_ID_RE.sub("_", str(text)).strip("_")
    return out if out else "item"


def display_name(data: jasp.Dataset | jasp.DatasetView | None, col: str) -> str:
    if not col:
        return ""
    if data is not None:
        try:
            d = data.display_name(col)
            if d:
                return d
        except Exception:
            pass
    return jg.decode_label(col)


def display_name_map(
    data: jasp.Dataset | jasp.DatasetView | None, cols: Sequence[str]
) -> dict[str, str]:
    return {c: display_name(data, c) for c in cols if c}


def dataset_has_columns(data: jasp.Dataset | None, cols: Sequence[str]) -> bool:
    if data is None:
        return False
    clean = [c for c in cols if c]
    if not clean:
        return True
    avail = set(data.columns)
    return all(c in avail for c in clean)


def make_footnotes(texts: Sequence[str | None]) -> list[jasp.Footnote]:
    clean = [str(t).strip() for t in texts if t is not None and str(t).strip()]
    return [jasp.Footnote(id=f"fn{i}", text=t) for i, t in enumerate(clean, start=1)]


def format_level_value(val: Any) -> str:
    """Format a factor level cleanly (`0`/`1` ints without `.0`, strings intact)."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isfinite(fv) and fv.is_integer():
            return str(int(fv))
        return f"{fv:g}"
    return str(val)


def series_to_factor_labels(series: pl.Series) -> list[str | None]:
    """Convert any Polars Series into clean string factor labels (preserving None for nulls)."""
    if series.dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    ):
        return [None if v is None else str(int(v)) for v in series.to_list()]

    if series.dtype in (pl.Float32, pl.Float64):
        vals = series.cast(pl.Float64).to_list()
        finite_vals = [v for v in vals if v is not None and math.isfinite(v)]
        all_int = all(v == int(v) for v in finite_vals)
        out: list[str | None] = []
        for v in vals:
            if v is None or not math.isfinite(v):
                out.append(None)
            elif all_int:
                out.append(str(int(v)))
            else:
                out.append(f"{v:g}")
        return out

    if series.dtype == pl.Boolean:
        return [None if v is None else ("TRUE" if v else "FALSE") for v in series.to_list()]

    return [None if v is None else str(v) for v in series.cast(pl.String).to_list()]


def sorted_levels(labels: Sequence[str | None], series: pl.Series | None = None) -> list[str]:
    present = {v for v in labels if v is not None}
    if series is not None and isinstance(series.dtype, pl.Enum):
        return [cat for cat in series.dtype.categories if cat in present]
    if series is not None and series.dtype.is_numeric():
        def _num_key(lbl: str) -> tuple[int, float, str]:
            try:
                return (0, float(lbl), lbl)
            except ValueError:
                return (1, 0.0, lbl)

        return sorted(present, key=_num_key)
    return sorted(present)


def series_to_numeric(series: pl.Series) -> np.ndarray:
    """Defensively convert a Polars Series (including Categorical/Enum/String) to float64."""
    if series.dtype in (
        pl.Float32,
        pl.Float64,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Boolean,
    ):
        return series.cast(pl.Float64).fill_null(float("nan")).to_numpy()

    out = np.full(len(series), np.nan, dtype=np.float64)
    str_vals = series.cast(pl.String).to_list()
    for idx, raw in enumerate(str_vals):
        if raw is None:
            continue
        s = str(raw).strip()
        if not s or s.lower() in {"na", "nan", "null", "none"}:
            continue
        try:
            out[idx] = float(s)
        except ValueError:
            out[idx] = np.nan
    return out


def extract_df_with_row_ids(
    data: jasp.Dataset,
    cols: Sequence[str],
    *,
    complete: bool = True,
    na_cols: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, np.ndarray, dict[str, str]]:
    """Project `cols`, attach aligned 0-based base row IDs, and return `(df, row_ids, display_map)`."""
    clean_cols = list(dict.fromkeys(c for c in cols if c))
    if not clean_cols:
        return pl.DataFrame(), np.empty(0, dtype=np.int64), {}

    sub = data.select(clean_cols)
    df = sub.to_polars()
    base_ids = sub.base_row_ids()
    if base_ids is not None and len(base_ids) == df.height:
        rids = np.asarray(base_ids, dtype=np.int64)
    else:
        rids = np.arange(df.height, dtype=np.int64)

    disp_map = display_name_map(data, clean_cols)
    if not complete:
        return df, rids, disp_map

    chk_cols = [
        c for c in dict.fromkeys(na_cols if na_cols is not None else clean_cols) if c in df.columns
    ]
    if not chk_cols:
        return df, rids, disp_map

    df_idx = df.with_columns(pl.Series("__rid_tmp", rids)).drop_nulls(subset=chk_cols)
    num_checks: list[pl.Expr] = []
    for c in chk_cols:
        dt = df_idx.schema[c]
        if dt.is_numeric():
            num_checks.append(pl.col(c).cast(pl.Float64).is_finite())
    if num_checks:
        df_idx = df_idx.filter(pl.all_horizontal(num_checks))

    out_rids = df_idx.get_column("__rid_tmp").to_numpy().astype(np.int64)
    return df_idx.drop("__rid_tmp"), out_rids, disp_map


def load_indexed_frame(
    sub: jasp.DatasetView,
    listwise_cols: list[str] | None = None,
) -> pl.DataFrame:
    base_ids = sub.base_row_ids()
    raw_df = sub.to_polars()
    if base_ids is not None and len(base_ids) == raw_df.height:
        raw_indexed = raw_df.with_columns(pl.Series("_row_id", base_ids))
    else:
        raw_indexed = raw_df.with_row_index("_row_id")
    if listwise_cols:
        raw_indexed = raw_indexed.drop_nulls(subset=listwise_cols)
        for col in listwise_cols:
            if raw_indexed.schema[col].is_numeric():
                raw_indexed = raw_indexed.filter(pl.col(col).cast(pl.Float64).is_finite())
    return raw_indexed


# ── Classical Statistical Helpers ─────────────────────────────────────────────


def vovk_sellke_mpr(p: float) -> float:
    """Vovk-Sellke Maximum p-Ratio: 1 / (-e * p * ln(p)) for p < 1/e, else 1.0."""
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p <= 0.0:
        return float("inf")
    if p >= 1.0 / math.e:
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))


def shapiro_wilk_safe(x: np.ndarray) -> tuple[float, float]:
    """Shapiro-Wilk normality test returning `(W, p)` safely (requires 3 <= n <= 5000)."""
    x_fin = x[np.isfinite(x)]
    if len(x_fin) < 3 or len(x_fin) > 5000 or float(np.std(x_fin, ddof=1)) == 0.0:
        return (float("nan"), float("nan"))
    res = stats.shapiro(x_fin)
    return (float(res.statistic), float(res.pvalue))


def t_ci(
    est: float,
    se: float,
    df: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    if not (math.isfinite(est) and math.isfinite(se) and math.isfinite(df) and df > 0):
        return (None, None)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        crit = float(stats.t.ppf(1.0 - alpha, df=df))
        return (est - crit * se, float("inf"))
    if alternative == "less":
        crit = float(stats.t.ppf(1.0 - alpha, df=df))
        return (float("-inf"), est + crit * se)
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    return (est - crit * se, est + crit * se)


def z_ci(
    est: float,
    se: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    if not (math.isfinite(est) and math.isfinite(se)):
        return (None, None)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        crit = float(stats.norm.ppf(1.0 - alpha))
        return (est - crit * se, float("inf"))
    if alternative == "less":
        crit = float(stats.norm.ppf(1.0 - alpha))
        return (float("-inf"), est + crit * se)
    crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (est - crit * se, est + crit * se)


def hedges_j(df: float) -> float:
    """Exact Hedges' g small-sample bias correction factor J(df)."""
    if not math.isfinite(df) or df <= 1.0:
        return 1.0
    if df > 300.0:
        return 1.0 - 3.0 / (4.0 * df - 1.0)
    return math.exp(
        math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0)
    )


def noncentral_t_ci_for_d(
    t_stat: float,
    df: float,
    scale_factor: float,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float | None, float | None]:
    """Exact noncentral-t CI for standardized effect size `d = t_stat * scale_factor`."""
    if not (math.isfinite(t_stat) and math.isfinite(df) and df > 0 and scale_factor > 0):
        return (None, None)

    alpha = 1.0 - ci_level
    if alternative == "greater":
        p_lo, p_hi = 1.0 - alpha, None
    elif alternative == "less":
        p_lo, p_hi = None, alpha
    else:
        p_lo, p_hi = 1.0 - alpha / 2.0, alpha / 2.0

    def _solve_ncp(target_cdf: float) -> float | None:
        f0 = float(stats.nct.cdf(t_stat, df=df, nc=t_stat)) - target_cdf
        if not math.isfinite(f0):
            return None
        if abs(f0) < 1e-12:
            return float(t_stat)

        direction = 1.0 if f0 > 0.0 else -1.0
        a = float(t_stat)
        fa = f0
        step = max(0.5, 0.25 * abs(t_stat))
        for _ in range(48):
            cand = a + direction * step
            fc = float(stats.nct.cdf(t_stat, df=df, nc=cand)) - target_cdf
            if not math.isfinite(fc):
                step *= 0.5
                if step < 1e-9:
                    return None
                continue
            if fa * fc <= 0.0:
                lo_b, hi_b = (a, cand) if a < cand else (cand, a)
                try:
                    return float(
                        optimize.brentq(
                            lambda nc: float(stats.nct.cdf(t_stat, df=df, nc=nc)) - target_cdf,
                            lo_b,
                            hi_b,
                            xtol=1e-9,
                            maxiter=200,
                        )
                    )
                except ValueError:
                    return None
            a, fa = cand, fc
            step *= 2.0
        return None

    nc_lo = _solve_ncp(p_lo) if p_lo is not None else float("-inf")
    nc_hi = _solve_ncp(p_hi) if p_hi is not None else float("inf")
    d_lo = (nc_lo * scale_factor) if nc_lo is not None else None
    d_hi = (nc_hi * scale_factor) if nc_hi is not None else None
    return (d_lo, d_hi)


def cohen_d_se_approx(d: float, n1: int, n2: int | None = None) -> float:
    """Asymptotic standard error of Cohen's d (Hedges & Olkin 1985)."""
    if not math.isfinite(d):
        return float("nan")
    if n2 is None:
        return math.sqrt(1.0 / n1 + (d * d) / (2.0 * n1))
    return math.sqrt((n1 + n2) / (n1 * n2) + (d * d) / (2.0 * (n1 + n2)))


def rank_biserial_se_and_ci(
    r_rb: float,
    n1: int,
    n2: int | None,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """SE and Fisher-z CI for rank-biserial correlation."""
    if not math.isfinite(r_rb):
        return (float("nan"), None, None)
    if n2 is None:
        se = math.sqrt((2.0 * n1**3 + 3.0 * n1**2 + n1) / 6.0) / (n1 * (n1 + 1.0) / 2.0)
    else:
        se = math.sqrt((n1 + n2 + 1.0) / (3.0 * n1 * n2))

    if r_rb >= 1.0:
        z_r = float("inf")
    elif r_rb <= -1.0:
        z_r = float("-inf")
    else:
        z_r = math.atanh(r_rb)
    alpha = 1.0 - ci_level
    if alternative == "greater":
        z_crit = float(stats.norm.ppf(1.0 - alpha))
        return (se, math.tanh(z_r - z_crit * se), float("inf"))
    if alternative == "less":
        z_crit = float(stats.norm.ppf(1.0 - alpha))
        return (se, float("-inf"), math.tanh(z_r + z_crit * se))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return (se, math.tanh(z_r - z_crit * se), math.tanh(z_r + z_crit * se))


def _signrank_exact_dist(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wilcoxon signed-rank probability distribution over `weights` (supports ties)."""
    if len(weights) == 0:
        return np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    f = 1 if np.all(weights == np.floor(weights)) else 2
    iw = np.round(f * weights).astype(np.int64)
    s_max = int(np.sum(iw))
    dp = np.zeros(s_max + 1, dtype=np.float64)
    dp[0] = 1.0
    for w_val in iw.tolist():
        if w_val > 0:
            dp[w_val:] += dp[:-w_val].copy()
        dp *= 0.5
    s = np.arange(s_max + 1, dtype=np.float64) / float(f)
    return s, dp


def _psignrank_dist(q: float, s: np.ndarray, dp: np.ndarray, lower_tail: bool = True) -> float:
    mask_lo = s < q + 1e-8
    y = float(np.sum(dp[mask_lo]))
    if lower_tail:
        return min(y, 1.0)
    if abs(y - 1.0) < 0.015625:
        return min(float(np.sum(dp[~mask_lo])), 1.0)
    return max(0.0, 1.0 - y)


def _wilcoxon_ranksum_exact_dist(ranks: np.ndarray, n1: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Mann-Whitney U probability distribution over `ranks` (supports ties)."""
    n_tot = len(ranks)
    f = 1 if np.all(ranks == np.floor(ranks)) else 2
    iw_sorted = np.sort(np.round(f * ranks).astype(np.int64))
    u_offset = f * n1 * (n1 + 1) // 2
    s_max = int(np.sum(iw_sorted[-n1:]))
    dp = np.zeros((n1 + 1, s_max + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    cur_max = 0
    for idx_i, w_val in enumerate(iw_sorted.tolist()):
        max_k = min(idx_i + 1, n1)
        new_max = min(s_max, cur_max + w_val)
        if new_max >= w_val:
            dp[1 : max_k + 1, w_val : new_max + 1] += dp[0:max_k, 0 : new_max + 1 - w_val].copy()
        cur_max = new_max
    probs = dp[n1, u_offset:] / float(math.comb(n_tot, n1))
    u_vals = np.arange(s_max - u_offset + 1, dtype=np.float64) / float(f)
    return u_vals, probs


def _pwilcox_dist(q: float, u_vals: np.ndarray, probs: np.ndarray, lower_tail: bool = True) -> float:
    mask_lo = u_vals < q + 1e-8
    y = float(np.sum(probs[mask_lo]))
    if lower_tail:
        return min(y, 1.0)
    if abs(y - 1.0) < 0.015625:
        return min(float(np.sum(probs[~mask_lo])), 1.0)
    return max(0.0, 1.0 - y)


def _wilcox_one_cint_asymp(
    d: np.ndarray,
    alternative: Alternative,
    ci_level: float,
    *,
    compute_ci: bool = True,
) -> tuple[float, float | None, float | None, float]:
    """Deterministic asymptotic Hodges-Lehmann estimate & CI matching R `_wilcox_test_one_cint_asymp`."""
    n = len(d)
    if n == 0:
        return (float("nan"), None, None, 0.0)
    mumin = float(np.min(d))
    mumax = float(np.max(d))
    if mumin == mumax:
        if not compute_ci:
            return (mumin, None, None, ci_level)
        if alternative == "less":
            return (mumin, float("-inf"), mumin, 0.0)
        if alternative == "greater":
            return (mumin, mumin, float("inf"), 0.0)
        return (mumin, mumin, mumin, 0.0)

    def _w_func(shift: float, use_corr: bool) -> float:
        xd = d - shift
        xd = xd[xd != 0.0]
        nx = len(xd)
        if nx == 0:
            return 0.0
        dr = stats.rankdata(np.abs(xd))
        zd = float(np.sum(dr[xd > 0.0])) - nx * (nx + 1.0) / 4.0
        _, counts = np.unique(dr, return_counts=True)
        var_w = nx * (nx + 1.0) * (2.0 * nx + 1.0) / 24.0 - float(np.sum(counts**3 - counts)) / 48.0
        if var_w <= 0.0:
            return 0.0
        sigma_ci = math.sqrt(var_w)
        corr_ci = 0.0
        if use_corr:
            if alternative == "two-sided":
                corr_ci = math.copysign(0.5, zd) if zd != 0.0 else 0.0
            elif alternative == "greater":
                corr_ci = 0.5
            else:
                corr_ci = -0.5
        return (zd - corr_ci) / sigma_ci

    tol_root = 1e-4
    w0_lo = _w_func(mumin, False)
    w0_hi = _w_func(mumax, False)
    if w0_lo <= 0.0:
        hl = mumin
    elif w0_hi >= 0.0:
        hl = mumax
    else:
        hl = float(
            optimize.brentq(
                lambda s: _w_func(s, False), mumin, mumax, xtol=tol_root, maxiter=200
            )
        )

    if not compute_ci:
        return (hl, None, None, ci_level)

    w_mumin = _w_func(mumin, True)
    w_mumax = _w_func(mumax, True)
    if not (math.isfinite(w_mumin) and math.isfinite(w_mumax)):
        return (hl, None, None, 0.0)

    def _root(zq: float) -> float:
        fl = w_mumin - zq
        if fl <= 0.0:
            return mumin
        fu = w_mumax - zq
        if fu >= 0.0:
            return mumax
        return float(
            optimize.brentq(
                lambda s: _w_func(s, True) - zq, mumin, mumax, xtol=tol_root, maxiter=200
            )
        )

    alpha = 1.0 - ci_level
    achieved_conf = ci_level
    if alternative == "two-sided":
        while True:
            z_req = float(stats.norm.isf(alpha / 2.0))
            if w_mumin - z_req < 0.0 or w_mumax + z_req > 0.0:
                alpha *= 2.0
                if alpha >= 1.0:
                    break
            else:
                break
        if alpha >= 1.0 or 1.0 - ci_level < alpha * 0.75:
            achieved_conf = 1.0 - min(1.0, alpha)
        if alpha < 1.0:
            zq = float(stats.norm.isf(alpha / 2.0))
            lo, hi = _root(zq), _root(-zq)
        else:
            med = float(np.median(d))
            lo, hi = med, med
        return (hl, lo, hi, achieved_conf)

    if alternative == "greater":
        while True:
            z_req = float(stats.norm.isf(alpha))
            if w_mumin - z_req < 0.0:
                alpha *= 2.0
                if alpha >= 1.0:
                    break
            else:
                break
        if alpha >= 1.0 or 1.0 - ci_level < alpha * 0.75:
            achieved_conf = 1.0 - min(1.0, alpha)
        lo = _root(float(stats.norm.isf(alpha))) if alpha < 1.0 else float(np.median(d))
        return (hl, lo, float("inf"), achieved_conf)

    while True:
        z_req = float(stats.norm.ppf(alpha))
        if w_mumax - z_req > 0.0:
            alpha *= 2.0
            if alpha >= 1.0:
                break
        else:
            break
    if alpha >= 1.0 or 1.0 - ci_level < alpha * 0.75:
        achieved_conf = 1.0 - min(1.0, alpha)
    hi = _root(float(stats.norm.ppf(alpha))) if alpha < 1.0 else float(np.median(d))
    return (hl, float("-inf"), hi, achieved_conf)


def _wilcox_two_cint_asymp(
    x: np.ndarray,
    y: np.ndarray,
    alternative: Alternative,
    ci_level: float,
    *,
    compute_ci: bool = True,
) -> tuple[float, float | None, float | None, float]:
    """Deterministic asymptotic Hodges-Lehmann shift & CI matching R `_wilcox_test_two_cint_asymp`."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return (float("nan"), None, None, 0.0)
    mumin = float(np.min(x) - np.max(y))
    mumax = float(np.max(x) - np.min(y))
    if mumin == mumax:
        if not compute_ci:
            return (mumin, None, None, ci_level)
        if alternative == "greater":
            return (mumin, mumin, float("inf"), ci_level)
        if alternative == "less":
            return (mumin, float("-inf"), mumin, ci_level)
        return (mumin, mumin, mumin, ci_level)

    n_tot = float(n1 + n2)
    mu_u = n1 * n2 / 2.0
    offset_u = n1 * (n1 + 1.0) / 2.0

    def _w_func(shift: float, use_corr: bool) -> float:
        dr = stats.rankdata(np.concatenate([x - shift, y]))
        dz = float(np.sum(dr[:n1])) - offset_u - mu_u
        _, counts = np.unique(dr, return_counts=True)
        tie_term = float(np.sum(counts**3 - counts)) / (n_tot * (n_tot - 1.0))
        var_u = (n1 * n2 / 12.0) * max((n_tot + 1.0) - tie_term, 0.0)
        if var_u <= 0.0:
            return 0.0
        sigma_ci = math.sqrt(var_u)
        corr_ci = 0.0
        if use_corr:
            if alternative == "two-sided":
                corr_ci = math.copysign(0.5, dz) if dz != 0.0 else 0.0
            elif alternative == "greater":
                corr_ci = 0.5
            else:
                corr_ci = -0.5
        return (dz - corr_ci) / sigma_ci

    tol_root = 1e-4
    w0_lo = _w_func(mumin, False)
    w0_hi = _w_func(mumax, False)
    if w0_lo <= 0.0:
        hl = mumin
    elif w0_hi >= 0.0:
        hl = mumax
    else:
        hl = float(
            optimize.brentq(
                lambda s: _w_func(s, False), mumin, mumax, xtol=tol_root, maxiter=200
            )
        )

    if not compute_ci:
        return (hl, None, None, ci_level)

    w_mumin = _w_func(mumin, True)
    w_mumax = _w_func(mumax, True)

    def _root(zq: float) -> float:
        fl = w_mumin - zq
        if fl <= 0.0:
            return mumin
        fu = w_mumax - zq
        if fu >= 0.0:
            return mumax
        return float(
            optimize.brentq(
                lambda s: _w_func(s, True) - zq, mumin, mumax, xtol=tol_root, maxiter=200
            )
        )

    alpha = 1.0 - ci_level
    if alternative == "two-sided":
        zq = float(stats.norm.isf(alpha / 2.0))
        return (hl, _root(zq), _root(-zq), ci_level)
    if alternative == "greater":
        zq = float(stats.norm.isf(alpha))
        return (hl, _root(zq), float("inf"), ci_level)
    zq = float(stats.norm.ppf(alpha))
    return (hl, float("-inf"), _root(zq), ci_level)


def wilcoxon_one_sample_test(
    d: np.ndarray,
    alternative: Alternative = "two-sided",
    ci_level: float = 0.95,
    *,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """One-sample / paired Wilcoxon signed-rank test matching R 4.x `stats::wilcox.test`."""
    n = len(d)
    d_nz = d[d != 0.0]
    nd = len(d_nz)
    if n == 0 or nd == 0:
        return {
            "v_stat": 0.0,
            "z_stat": 0.0,
            "p_val": 1.0,
            "hl": 0.0,
            "ci_lo": None,
            "ci_hi": None,
            "used_conf_level": ci_level,
            "r_rb": 0.0,
            "nd": 0,
        }

    if n < 50:
        # Exact R 4.x path: rank |d| before removing zeros
        r_all = stats.rankdata(np.abs(d))
        v_stat = float(np.sum(r_all[d > 0.0]))
        z_ranks = r_all[d != 0.0]
        total_nz = float(np.sum(z_ranks))
        r_rb = (v_stat / total_nz) * 2.0 - 1.0 if total_nz > 0.0 else 0.0
        var_pratt = float(np.sum(z_ranks**2)) / 4.0
        z_stat = (v_stat - 0.5 * total_nz) / math.sqrt(var_pratt) if var_pratt > 0.0 else 0.0

        has_ties = len(np.unique(r_all)) < len(r_all)
        has_zeros = bool(np.any(d == 0.0))
        has_tz = has_ties or has_zeros

        weights = z_ranks if has_tz else np.arange(1, n + 1, dtype=np.float64)
        s_grid, dp = _signrank_exact_dist(weights)
        if alternative == "greater":
            p_val = _psignrank_dist(v_stat - 0.25, s_grid, dp, lower_tail=False)
        elif alternative == "less":
            p_val = _psignrank_dist(v_stat, s_grid, dp, lower_tail=True)
        else:
            m_mean = float(np.sum(weights)) / 2.0
            if v_stat > m_mean:
                p_half = _psignrank_dist(v_stat - 0.25, s_grid, dp, lower_tail=False)
            else:
                p_half = _psignrank_dist(v_stat, s_grid, dp, lower_tail=True)
            p_val = min(2.0 * p_half, 1.0)

        iu = np.triu_indices(n)
        diffs = np.sort(0.5 * (d[iu[0]] + d[iu[1]]))
        hl = float(np.median(diffs))
        if not compute_ci:
            return {
                "v_stat": v_stat,
                "z_stat": z_stat,
                "p_val": p_val,
                "hl": hl,
                "ci_lo": None,
                "ci_hi": None,
                "used_conf_level": ci_level,
                "r_rb": r_rb,
                "nd": nd,
            }

        alpha = 1.0 - ci_level
        toler = 1e-12
        n_d = len(diffs)
        if not has_tz:
            cdf = np.cumsum(dp)

            def _exact_qu(a: float) -> int:
                qu = int(np.searchsorted(cdf, a - toler, side="left"))
                if qu < len(cdf) and cdf[qu] <= a + toler:
                    qu += 1
                return qu

            if alternative == "two-sided":
                qu = _exact_qu(alpha / 2.0)
                if qu == 0 or qu > n_d:
                    return {
                        "v_stat": v_stat,
                        "z_stat": z_stat,
                        "p_val": p_val,
                        "hl": hl,
                        "ci_lo": float("-inf"),
                        "ci_hi": float("inf"),
                        "used_conf_level": 1.0,
                        "r_rb": r_rb,
                        "nd": nd,
                    }
                achieved_alpha = 2.0 * float(cdf[qu - 1])
                lo, hi = float(diffs[qu - 1]), float(diffs[n_d - qu])
            elif alternative == "greater":
                qu = _exact_qu(alpha)
                if qu == 0 or qu > n_d:
                    lo, hi, achieved_alpha = float("-inf"), float("inf"), 0.0
                else:
                    achieved_alpha = float(cdf[qu - 1])
                    lo, hi = float(diffs[qu - 1]), float("inf")
            else:
                qu = _exact_qu(alpha)
                if qu == 0 or qu > n_d:
                    lo, hi, achieved_alpha = float("-inf"), float("inf"), 0.0
                else:
                    achieved_alpha = float(cdf[qu - 1])
                    lo, hi = float("-inf"), float(diffs[n_d - qu])
            return {
                "v_stat": v_stat,
                "z_stat": z_stat,
                "p_val": p_val,
                "hl": hl,
                "ci_lo": lo,
                "ci_hi": hi,
                "used_conf_level": 1.0 - achieved_alpha,
                "r_rb": r_rb,
                "nd": nd,
            }

        # Exact CI with ties/zeros (matching R `_wilcox_test_one_cint_exact`)
        def _ptail(shift: float, lower: bool) -> float:
            xd = d - shift
            zr = stats.rankdata(np.abs(xd))
            v = float(np.sum(zr[xd > 0.0]))
            sg, dpp = _signrank_exact_dist(zr)
            return _psignrank_dist(v, sg, dpp, lower_tail=lower)

        def _lower_bound(a: float) -> tuple[float, float]:
            a_tol = a + toler
            pi_last = 0.0
            if _ptail(float(diffs[0]) - 1.0, False) > a_tol:
                return (float("-inf"), pi_last)
            for k in range(n_d - 1):
                p_mid = _ptail(0.5 * (float(diffs[k]) + float(diffs[k + 1])), False)
                if p_mid > a_tol:
                    return (float(diffs[k]), pi_last)
                pi_last = p_mid
            return (float(diffs[-1]), pi_last)

        def _upper_bound(a: float) -> tuple[float, float]:
            a_tol = a + toler
            pi_last = 0.0
            if _ptail(float(diffs[-1]) + 1.0, True) > a_tol:
                return (float("inf"), pi_last)
            for k in range(n_d - 2, -1, -1):
                p_mid = _ptail(0.5 * (float(diffs[k]) + float(diffs[k + 1])), True)
                if p_mid > a_tol:
                    return (float(diffs[k + 1]), pi_last)
                pi_last = p_mid
            return (float(diffs[0]), pi_last)

        if alternative == "two-sided":
            lo_v, pi_l = _lower_bound(alpha / 2.0)
            hi_v, pi_u = _upper_bound(alpha / 2.0)
            achieved_alpha = pi_l + pi_u
        elif alternative == "greater":
            lo_v, pi_l = _lower_bound(alpha)
            hi_v = float("inf")
            achieved_alpha = pi_l
        else:
            lo_v = float("-inf")
            hi_v, pi_u = _upper_bound(alpha)
            achieved_alpha = pi_u

        return {
            "v_stat": v_stat,
            "z_stat": z_stat,
            "p_val": p_val,
            "hl": hl,
            "ci_lo": lo_v,
            "ci_hi": hi_v,
            "used_conf_level": 1.0 - achieved_alpha,
            "r_rb": r_rb,
            "nd": nd,
        }

    # Asymptotic path (n >= 50): drop zeros first, rank, continuity-corrected normal
    ranks = stats.rankdata(np.abs(d_nz))
    v_stat = float(np.sum(ranks[d_nz > 0.0]))
    max_w = nd * (nd + 1.0) / 2.0
    r_rb = (v_stat / max_w) * 2.0 - 1.0
    mean_v = nd * (nd + 1.0) / 4.0
    sd_noties = math.sqrt(nd * (nd + 1.0) * (2.0 * nd + 1.0) / 24.0)
    z_stat = (v_stat - mean_v) / sd_noties

    _, counts = np.unique(ranks, return_counts=True)
    var_v = nd * (nd + 1.0) * (2.0 * nd + 1.0) / 24.0 - float(np.sum(counts**3 - counts)) / 48.0
    if var_v <= 0.0:
        p_val = 1.0
    else:
        sigma = math.sqrt(var_v)
        z_diff = v_stat - mean_v
        if alternative == "two-sided":
            corr = math.copysign(0.5, z_diff) if z_diff != 0.0 else 0.0
            z_p = (z_diff - corr) / sigma
            p_val = min(1.0, 2.0 * float(min(stats.norm.cdf(z_p), stats.norm.sf(z_p))))
        elif alternative == "greater":
            z_p = (z_diff - 0.5) / sigma
            p_val = float(stats.norm.sf(z_p))
        else:
            z_p = (z_diff + 0.5) / sigma
            p_val = float(stats.norm.cdf(z_p))

    hl, ci_lo, ci_hi, used_conf = _wilcox_one_cint_asymp(
        d, alternative, ci_level, compute_ci=compute_ci
    )
    return {
        "v_stat": v_stat,
        "z_stat": z_stat,
        "p_val": p_val,
        "hl": hl,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "used_conf_level": used_conf,
        "r_rb": r_rb,
        "nd": nd,
    }


def mann_whitney_two_sample_test(
    x: np.ndarray,
    y: np.ndarray,
    alternative: Alternative = "two-sided",
    ci_level: float = 0.95,
    *,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """Two-sample Mann-Whitney / Wilcoxon rank-sum test matching R 4.x `stats::wilcox.test`."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {
            "u_stat": float("nan"),
            "p_val": float("nan"),
            "hl": float("nan"),
            "ci_lo": None,
            "ci_hi": None,
            "used_conf_level": ci_level,
            "r_rb": float("nan"),
        }

    r_all = stats.rankdata(np.concatenate([x, y]))
    u_stat = float(np.sum(r_all[:n1])) - n1 * (n1 + 1.0) / 2.0
    r_rb = (2.0 * u_stat) / (n1 * n2) - 1.0
    has_ties = len(np.unique(r_all)) < len(r_all)

    if n1 < 50 and n2 < 50:
        if not has_ties:
            p_val = float(
                stats.mannwhitneyu(x, y, alternative=alternative, method="exact").pvalue
            )
            if not compute_ci:
                diffs = np.sort((x[:, None] - y[None, :]).ravel())
                return {
                    "u_stat": u_stat,
                    "p_val": p_val,
                    "hl": float(np.median(diffs)),
                    "ci_lo": None,
                    "ci_hi": None,
                    "used_conf_level": ci_level,
                    "r_rb": r_rb,
                }
            u_grid, probs = _wilcoxon_ranksum_exact_dist(
                np.arange(1, n1 + n2 + 1, dtype=np.float64), n1
            )
            cdf = np.cumsum(probs)
            diffs = np.sort((x[:, None] - y[None, :]).ravel())
            hl = float(np.median(diffs))
            n_d = len(diffs)
            alpha = 1.0 - ci_level
            toler = 1e-12

            def _exact_qu(a: float) -> int:
                qu = int(np.searchsorted(cdf, a - toler, side="left"))
                if qu < len(cdf) and cdf[qu] <= a + toler:
                    qu += 1
                return qu

            if alternative == "two-sided":
                qu = _exact_qu(alpha / 2.0)
                if qu == 0 or qu > n_d:
                    lo, hi, achieved_alpha = float("-inf"), float("inf"), 0.0
                else:
                    achieved_alpha = 2.0 * float(cdf[qu - 1])
                    lo, hi = float(diffs[qu - 1]), float(diffs[n_d - qu])
            elif alternative == "greater":
                qu = _exact_qu(alpha)
                if qu == 0 or qu > n_d:
                    lo, hi, achieved_alpha = float("-inf"), float("inf"), 0.0
                else:
                    achieved_alpha = float(cdf[qu - 1])
                    lo, hi = float(diffs[qu - 1]), float("inf")
            else:
                qu = _exact_qu(alpha)
                if qu == 0 or qu > n_d:
                    lo, hi, achieved_alpha = float("-inf"), float("inf"), 0.0
                else:
                    achieved_alpha = float(cdf[qu - 1])
                    lo, hi = float("-inf"), float(diffs[n_d - qu])

            return {
                "u_stat": u_stat,
                "p_val": p_val,
                "hl": hl,
                "ci_lo": lo,
                "ci_hi": hi,
                "used_conf_level": 1.0 - achieved_alpha,
                "r_rb": r_rb,
            }

        # Exact path with ties (`n1 < 50 and n2 < 50`)
        u_grid, probs = _wilcoxon_ranksum_exact_dist(r_all, n1)
        if alternative == "greater":
            p_val = _pwilcox_dist(u_stat - 0.25, u_grid, probs, lower_tail=False)
        elif alternative == "less":
            p_val = _pwilcox_dist(u_stat, u_grid, probs, lower_tail=True)
        else:
            p_lo = _pwilcox_dist(u_stat, u_grid, probs, lower_tail=True)
            p_hi = _pwilcox_dist(u_stat - 0.25, u_grid, probs, lower_tail=False)
            p_val = min(2.0 * p_lo, 2.0 * p_hi, 1.0)

        diffs = np.sort((x[:, None] - y[None, :]).ravel())
        hl = float(np.median(diffs))
        if not compute_ci:
            return {
                "u_stat": u_stat,
                "p_val": p_val,
                "hl": hl,
                "ci_lo": None,
                "ci_hi": None,
                "used_conf_level": ci_level,
                "r_rb": r_rb,
            }

        alpha = 1.0 - ci_level
        toler = 1e-12
        offset_u = n1 * (n1 + 1.0) / 2.0

        def _ptail2(shift: float, lower: bool) -> float:
            zr = stats.rankdata(np.concatenate([x - shift, y]))
            w = float(np.sum(zr[:n1])) - offset_u
            ug, pr = _wilcoxon_ranksum_exact_dist(zr, n1)
            q_val = w if lower else w - 0.25
            return _pwilcox_dist(q_val, ug, pr, lower_tail=lower)

        uniq_diffs, uniq_counts = np.unique(diffs, return_counts=True)
        n_u = len(uniq_diffs)

        def _lower_bound2(a: float) -> tuple[float, float]:
            a_tol = a + toler
            if _ptail2(float(uniq_diffs[0]) - 1.0, False) > a_tol:
                return (float("-inf"), 0.0)
            if n_u <= 1 or _ptail2(float(uniq_diffs[-1]) + 1.0, False) <= a_tol:
                return (float(diffs[-1]), _ptail2(float(uniq_diffs[-1]) + 1.0, False))
            lo_k, hi_k = 0, n_u - 2
            while lo_k < hi_k:
                mid = (lo_k + hi_k) // 2
                pm = _ptail2(0.5 * (float(uniq_diffs[mid]) + float(uniq_diffs[mid + 1])), False)
                if pm > a_tol:
                    hi_k = mid
                else:
                    lo_k = mid + 1
            pi_prev = (
                _ptail2(float(uniq_diffs[0]) - 1.0, False)
                if lo_k == 0
                else _ptail2(0.5 * (float(uniq_diffs[lo_k - 1]) + float(uniq_diffs[lo_k])), False)
            )
            if int(uniq_counts[lo_k]) > 1:
                p_knot = _ptail2(float(uniq_diffs[lo_k]), False)
                if p_knot <= a_tol:
                    pi_prev = p_knot
            return (float(uniq_diffs[lo_k]), pi_prev)

        def _upper_bound2(a: float) -> tuple[float, float]:
            a_tol = a + toler
            if _ptail2(float(uniq_diffs[-1]) + 1.0, True) > a_tol:
                return (float("inf"), 0.0)
            if n_u <= 1 or _ptail2(float(uniq_diffs[0]) - 1.0, True) <= a_tol:
                return (float(diffs[0]), _ptail2(float(uniq_diffs[0]) - 1.0, True))
            lo_k, hi_k = 0, n_u - 2
            while lo_k < hi_k:
                mid = (lo_k + hi_k + 1) // 2
                pm = _ptail2(0.5 * (float(uniq_diffs[mid]) + float(uniq_diffs[mid + 1])), True)
                if pm > a_tol:
                    lo_k = mid
                else:
                    hi_k = mid - 1
            pi_prev = (
                _ptail2(float(uniq_diffs[-1]) + 1.0, True)
                if lo_k == n_u - 2
                else _ptail2(0.5 * (float(uniq_diffs[lo_k + 1]) + float(uniq_diffs[lo_k + 2])), True)
            )
            if int(uniq_counts[lo_k + 1]) > 1:
                p_knot = _ptail2(float(uniq_diffs[lo_k + 1]), True)
                if p_knot <= a_tol:
                    pi_prev = p_knot
            return (float(uniq_diffs[lo_k + 1]), pi_prev)

        if alternative == "two-sided":
            lo_v, pi_l = _lower_bound2(alpha / 2.0)
            hi_v, pi_u = _upper_bound2(alpha / 2.0)
            achieved_alpha = pi_l + pi_u
        elif alternative == "greater":
            lo_v, pi_l = _lower_bound2(alpha)
            hi_v = float("inf")
            achieved_alpha = pi_l
        else:
            lo_v = float("-inf")
            hi_v, pi_u = _upper_bound2(alpha)
            achieved_alpha = pi_u

        return {
            "u_stat": u_stat,
            "p_val": p_val,
            "hl": hl,
            "ci_lo": lo_v,
            "ci_hi": hi_v,
            "used_conf_level": 1.0 - achieved_alpha,
            "r_rb": r_rb,
        }

    # Asymptotic path (n1 >= 50 or n2 >= 50)
    p_val = float(
        stats.mannwhitneyu(
            x, y, alternative=alternative, method="asymptotic", use_continuity=True
        ).pvalue
    )
    hl, ci_lo, ci_hi, used_conf = _wilcox_two_cint_asymp(
        x, y, alternative, ci_level, compute_ci=compute_ci
    )
    return {
        "u_stat": u_stat,
        "p_val": p_val,
        "hl": hl,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "used_conf_level": used_conf,
        "r_rb": r_rb,
    }


def hodges_lehmann_two_sample(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """Hodges-Lehmann location shift estimator (median of x_i - y_j) and CI."""
    res = mann_whitney_two_sample_test(x, y, alternative=alternative, ci_level=ci_level, compute_ci=True)
    return (res["hl"], res["ci_lo"], res["ci_hi"])


def hodges_lehmann_one_sample(
    d: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """One-sample / paired Hodges-Lehmann pseudomedian and CI."""
    res = wilcoxon_one_sample_test(d, alternative=alternative, ci_level=ci_level, compute_ci=True)
    return (res["hl"], res["ci_lo"], res["ci_hi"])


def clopper_pearson_ci(
    k: int,
    n: int,
    ci_level: float = 0.95,
    alternative: Alternative = "two-sided",
) -> tuple[float, float]:
    """Exact Clopper-Pearson confidence interval matching R `stats::binom.test`."""
    if n <= 0 or k < 0 or k > n:
        return (float("nan"), float("nan"))
    res = stats.binomtest(k=int(k), n=int(n), p=0.5, alternative=alternative)
    ci = res.proportion_ci(confidence_level=float(ci_level), method="exact")
    return (float(ci.low), float(ci.high))


def gaussian_kde(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman-rule Gaussian KDE using pure NumPy."""
    n = len(vals)
    if n < 2:
        return np.zeros_like(grid)
    sd = float(np.std(vals, ddof=1))
    iqr = float(np.subtract(*np.percentile(vals, [75, 25])))
    sigma = min(sd, iqr / 1.34) if (sd > 0 and iqr > 0) else max(sd, 1e-6)
    bw = max(0.9 * sigma * (n ** (-0.2)), 1e-6)
    diff = (grid[:, None] - vals[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))


# ── Shared Theme-Free Vega-Lite v6 Plot Builders ──────────────────────────────


def build_binom_descriptives_plot(
    levels: Sequence[str],
    props: Sequence[float],
    ci_lo: Sequence[float],
    ci_hi: Sequence[float],
    test_value: float,
    var_label: str,
    *,
    ci_level: float = 0.95,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Binomial descriptives plot (proportion + CI error bars + dashed test-value reference line)."""
    ci_pct = int(round(ci_level * 100))
    y_title = f"Proportion ({ci_pct}% CI)"
    x_title = jg.decode_label(str(var_label))
    lvls = [str(l) for l in levels]
    df = pl.DataFrame(
        {
            "level": lvls,
            "prop": [float(v) for v in props],
            "lo": [float(v) for v in ci_lo],
            "hi": [float(v) for v in ci_hi],
        }
    )
    ref_df = pl.DataFrame({"y": [float(test_value)]})
    y_scale = alt.Scale(domain=[0.0, 1.0])
    x_enc = alt.X("level:N", title=x_title, sort=lvls)

    ref_rule = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
        .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
    )
    err = (
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 12}, rule={"strokeWidth": 1.5})
        .encode(
            x=x_enc,
            y=alt.Y("lo:Q", title=y_title, scale=y_scale),
            y2="hi:Q",
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=85)
        .encode(
            x=x_enc,
            y=alt.Y("prop:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("level:N", title=x_title),
                alt.Tooltip("prop:Q", format=".3f", title="Proportion"),
                alt.Tooltip("lo:Q", format=".3f", title=f"{ci_pct}% CI Lower"),
                alt.Tooltip("hi:Q", format=".3f", title=f"{ci_pct}% CI Upper"),
            ],
        )
    )
    return alt.layer(ref_rule, err, pts).properties(width=int(width), height=int(height))


def build_horizontal_bar_plot(
    categories: Sequence[str],
    values: Sequence[float],
    *,
    ci_lower: Sequence[float] | None = None,
    ci_upper: Sequence[float] | None = None,
    x_label: str = "Factor",
    y_label: str = "Observed proportions",
    ci_level: float = 0.95,
    is_proportion: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.Chart | alt.LayerChart:
    """Horizontal categorical bar chart matching `.mpMakePlot` with optional CI error bars."""
    cats = [str(c) for c in categories]
    vals = [float(v) for v in values]
    x_title = jg.decode_label(x_label)
    y_title = jg.decode_label(y_label)

    has_err = (
        ci_lower is not None
        and ci_upper is not None
        and len(ci_lower) == len(vals)
        and len(ci_upper) == len(vals)
    )
    data: dict[str, list[object]] = {"category": cats, "val": vals}
    y_enc = alt.Y("category:N", title=x_title, sort=cats)
    x_scale = alt.Scale(domain=[0.0, 1.0]) if is_proportion else alt.Scale(zero=True)
    tt: list[alt.Tooltip] = [
        alt.Tooltip("category:N", title=x_title),
        alt.Tooltip("val:Q", format=".3f" if is_proportion else ".0f", title=y_title),
    ]
    if has_err:
        assert ci_lower is not None and ci_upper is not None
        lo_clean = [float(l) if math.isfinite(float(l)) else v for l, v in zip(ci_lower, vals)]
        hi_clean = [float(h) if math.isfinite(float(h)) else v for h, v in zip(ci_upper, vals)]
        data["ci_lo"] = lo_clean
        data["ci_hi"] = hi_clean
        ci_pct = int(round(ci_level * 100))
        tt.extend(
            [
                alt.Tooltip("ci_lo:Q", format=".3f", title=f"{ci_pct}% CI Lower"),
                alt.Tooltip("ci_hi:Q", format=".3f", title=f"{ci_pct}% CI Upper"),
            ]
        )

    df = pl.DataFrame(data)
    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.85)
        .encode(
            y=y_enc,
            x=alt.X("val:Q", title=y_title, scale=x_scale),
            tooltip=tt,
        )
    )
    if not has_err:
        return bars.properties(width=int(width), height=int(height))

    err = (
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 12}, rule={"strokeWidth": 1.5})
        .encode(
            y=y_enc,
            x=alt.X("ci_lo:Q", title=y_title, scale=x_scale),
            x2="ci_hi:Q",
        )
    )
    return alt.layer(bars, err).properties(width=int(width), height=int(height))


def build_boxplot(
    groups: Sequence[str],
    values: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    group_label: str = "Group",
    value_label: str = "Value",
    selectable: bool = True,
    width: int = 480,
    height: int = 340,
) -> alt.LayerChart:
    """Theme-free Vega-Lite v6 boxplot with Tukey whiskers and `_row_id` outliers."""
    group_label = jg.decode_label(group_label)
    value_label = jg.decode_label(value_label)

    val_arr = np.asarray(values, dtype=np.float64)
    grp_list = [str(g) for g in groups]
    if len(grp_list) != len(val_arr) or len(val_arr) == 0:
        raise ValueError("groups and values must be non-empty and equal length")
    rids = list(range(len(val_arr))) if row_ids is None else [int(r) for r in row_ids]

    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_list = [g for g, ok in zip(grp_list, mask.tolist()) if ok]
    rids = [r for r, ok in zip(rids, mask.tolist()) if ok]
    if len(val_arr) == 0:
        raise ValueError("boxplot requires at least one finite observation")

    unique_groups: list[str] = []
    for g in grp_list:
        if g not in unique_groups:
            unique_groups.append(g)

    box_rows: list[dict[str, Any]] = []
    out_rows: list[dict[str, Any]] = []
    for g_name in unique_groups:
        g_pairs = [(v, r) for g, v, r in zip(grp_list, val_arr.tolist(), rids) if g == g_name]
        g_vals = np.array([v for v, _ in g_pairs], dtype=np.float64)
        q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75])]
        iqr = q3 - q1
        fence_lo = q1 - 1.5 * iqr
        fence_hi = q3 + 1.5 * iqr
        inliers = g_vals[(g_vals >= fence_lo) & (g_vals <= fence_hi)]
        w_lo = float(inliers.min()) if len(inliers) > 0 else q1
        w_hi = float(inliers.max()) if len(inliers) > 0 else q3
        box_rows.append(
            {
                "group": g_name,
                "w_lo": w_lo,
                "q1": q1,
                "median": med,
                "q3": q3,
                "w_hi": w_hi,
            }
        )
        for v, r in g_pairs:
            if v < fence_lo or v > fence_hi:
                out_rows.append({"_row_id": r, "group": g_name, "value": float(v)})

    box_df = pl.DataFrame(box_rows)
    x_enc = alt.X("group:N", title=group_label, sort=unique_groups)
    y_scale = alt.Scale(zero=False)

    whiskers = (
        alt.Chart(box_df)
        .mark_rule(strokeWidth=1.5)
        .encode(
            x=x_enc,
            y=alt.Y("w_lo:Q", title=value_label, scale=y_scale),
            y2="w_hi:Q",
        )
    )
    boxes = (
        alt.Chart(box_df)
        .mark_bar(width={"band": 0.45}, opacity=0.72, strokeWidth=1.2)
        .encode(
            x=x_enc,
            y=alt.Y("q1:Q", title=value_label, scale=y_scale),
            y2="q3:Q",
            tooltip=[
                alt.Tooltip("group:N", title=group_label),
                alt.Tooltip("w_lo:Q", format=".3f", title="Lower Whisker"),
                alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                alt.Tooltip("median:Q", format=".3f", title="Median"),
                alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                alt.Tooltip("w_hi:Q", format=".3f", title="Upper Whisker"),
            ],
        )
    )
    meds = (
        alt.Chart(box_df)
        .mark_tick(thickness=2.2, size=24, orient="horizontal")
        .encode(
            x=x_enc,
            y=alt.Y("median:Q", title=value_label, scale=y_scale),
        )
    )
    layers: list[alt.Chart] = [whiskers, boxes, meds]

    if out_rows:
        out_df = pl.DataFrame(out_rows)
        tt = [
            alt.Tooltip("_row_id:Q", title="Row"),
            alt.Tooltip("group:N", title=group_label),
            alt.Tooltip("value:Q", format=".3f", title=value_label),
        ]
        if selectable:
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            pts = (
                alt.Chart(out_df)
                .mark_point(shape="cross", strokeWidth=1.6)
                .encode(
                    x=x_enc,
                    y=alt.Y("value:Q", title=value_label, scale=y_scale),
                    opacity=alt.when(sel).then(alt.value(0.95)).otherwise(alt.value(0.45)),
                    size=alt.when(sel).then(alt.value(95)).otherwise(alt.value(55)),
                    tooltip=tt,
                )
                .add_params(sel)
            )
        else:
            pts = (
                alt.Chart(out_df)
                .mark_point(shape="cross", size=55, strokeWidth=1.5, opacity=0.8)
                .encode(x=x_enc, y=alt.Y("value:Q", title=value_label, scale=y_scale), tooltip=tt)
            )
        layers.append(pts)

    return alt.layer(*layers).properties(width=int(width), height=int(height))


def build_scatter_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    row_ids: Sequence[int] | np.ndarray | None = None,
    groups: Sequence[str] | None = None,
    group_order: Sequence[str] | None = None,
    x_label: str = "X",
    y_label: str = "Y",
    group_label: str = "Group",
    add_regression: bool = True,
    show_ci: bool = False,
    ci_level: float = 0.95,
    show_pi: bool = False,
    pi_level: float = 0.95,
    show_density: bool = False,
    stat_text: str | None = None,
    selectable: bool = True,
    width: int = 480,
    height: int = 360,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Theme-free Vega-Lite v6 scatter plot with optional group colors, OLS/CI/PI, marginal KDEs, and `_row_id`."""
    x_label = jg.decode_label(x_label)
    y_label = jg.decode_label(y_label)
    group_label = jg.decode_label(group_label)

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rids = (
        np.asarray(row_ids, dtype=np.int64)
        if row_ids is not None
        else np.arange(len(xa), dtype=np.int64)
    )
    has_groups = groups is not None
    grp_arr = [str(g) for g in groups] if groups is not None else None

    mask = np.isfinite(xa) & np.isfinite(ya)
    xc = xa[mask]
    yc = ya[mask]
    rc = rids[mask]
    if grp_arr is not None:
        gc = [g for g, ok in zip(grp_arr, mask.tolist()) if ok]
        present_g = set(gc)
        if group_order is not None:
            grp_order = [g for g in group_order if g in present_g] + sorted(
                present_g - set(group_order)
            )
        else:
            grp_order = sorted(present_g)
    else:
        gc = None
        grp_order = []

    if len(xc) == 0:
        raise ValueError("scatter plot requires at least one finite observation")

    x_min, x_max = float(xc.min()), float(xc.max())
    y_min, y_max = float(yc.min()), float(yc.max())
    x_pad = max((x_max - x_min) * 0.05, 1e-6)
    y_pad = max((y_max - y_min) * 0.05, 1e-6)
    x_dom = [x_min - x_pad, x_max + x_pad]
    y_dom = [y_min - y_pad, y_max + y_pad]

    x_scale = alt.Scale(domain=x_dom, zero=False)
    y_scale = alt.Scale(domain=y_dom, zero=False)
    x_enc = alt.X("x:Q", title=x_label, scale=x_scale)
    y_enc = alt.Y("y:Q", title=y_label, scale=y_scale)

    pt_data: dict[str, Any] = {
        "_row_id": rc.tolist(),
        "x": xc.tolist(),
        "y": yc.tolist(),
    }
    tt: list[alt.Tooltip] = [
        alt.Tooltip("_row_id:Q", title="Row"),
        alt.Tooltip("x:Q", format=".3f", title=x_label),
        alt.Tooltip("y:Q", format=".3f", title=y_label),
    ]
    if gc is not None:
        pt_data["group"] = gc
        tt.insert(1, alt.Tooltip("group:N", title=group_label))
        col_enc = alt.Color(
            "group:N",
            title=group_label,
            sort=grp_order,
            legend=alt.Legend(title=group_label),
        )
    else:
        col_enc = None

    pt_df = pl.DataFrame(pt_data)
    pt_enc: dict[str, Any] = {"x": x_enc, "y": y_enc, "tooltip": tt}
    if col_enc is not None:
        pt_enc["color"] = col_enc

    if selectable:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pt_enc["opacity"] = alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25))
        pt_enc["size"] = alt.when(sel).then(alt.value(65)).otherwise(alt.value(36))
        pts = (
            alt.Chart(pt_df)
            .mark_circle(stroke="#0f172a", strokeWidth=0.6)
            .encode(**pt_enc)
            .add_params(sel)
        )
    else:
        pts = alt.Chart(pt_df).mark_circle(size=40, opacity=0.72).encode(**pt_enc)

    layers: list[alt.Chart] = []
    if add_regression:
        iter_groups = (
            [(g, np.array([gi == g for gi in gc], dtype=bool)) for g in grp_order]
            if gc is not None
            else [(None, np.ones(len(xc), dtype=bool))]
        )
        line_rows: list[dict[str, Any]] = []
        ci_rows: list[dict[str, Any]] = []
        pi_lo_rows: list[dict[str, Any]] = []
        pi_hi_rows: list[dict[str, Any]] = []

        for g_name, g_mask in iter_groups:
            xg, yg = xc[g_mask], yc[g_mask]
            if len(xg) < 3 or float(np.ptp(xg)) <= 0.0:
                continue
            X_m = np.column_stack([np.ones(len(xg)), xg])
            beta, *_ = np.linalg.lstsq(X_m, yg, rcond=None)
            resid = yg - X_m @ beta
            s2 = float(np.sum(resid**2)) / max(len(xg) - 2, 1)
            xtx_inv = np.linalg.pinv(X_m.T @ X_m)

            gx = np.linspace(float(xg.min()), float(xg.max()), 60)
            Xg = np.column_stack([np.ones(len(gx)), gx])
            gy = Xg @ beta
            se_fit = np.sqrt(np.maximum(s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1), 0.0))

            for x_v, y_v in zip(gx.tolist(), gy.tolist()):
                rec: dict[str, Any] = {"x": x_v, "y": y_v}
                if g_name is not None:
                    rec["group"] = g_name
                line_rows.append(rec)

            if show_ci:
                t_ci = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(len(xg) - 2, 1)))
                for x_v, lo_v, hi_v in zip(
                    gx.tolist(), (gy - t_ci * se_fit).tolist(), (gy + t_ci * se_fit).tolist()
                ):
                    rec_c: dict[str, Any] = {"x": x_v, "lo": lo_v, "hi": hi_v}
                    if g_name is not None:
                        rec_c["group"] = g_name
                    ci_rows.append(rec_c)

            if show_pi:
                t_pi = float(stats.t.ppf(0.5 + 0.5 * pi_level, df=max(len(xg) - 2, 1)))
                se_pred = np.sqrt(np.maximum(s2 + se_fit**2, 0.0))
                for x_v, lo_v, hi_v in zip(
                    gx.tolist(), (gy - t_pi * se_pred).tolist(), (gy + t_pi * se_pred).tolist()
                ):
                    r_lo: dict[str, Any] = {"x": x_v, "y": lo_v}
                    r_hi: dict[str, Any] = {"x": x_v, "y": hi_v}
                    if g_name is not None:
                        r_lo["group"] = g_name
                        r_hi["group"] = g_name
                    pi_lo_rows.append(r_lo)
                    pi_hi_rows.append(r_hi)

        if ci_rows:
            ci_df = pl.DataFrame(ci_rows)
            ci_enc: dict[str, Any] = {
                "x": x_enc,
                "y": alt.Y("lo:Q", title=y_label, scale=y_scale),
                "y2": "hi:Q",
            }
            if col_enc is not None:
                ci_enc["color"] = col_enc
            layers.append(alt.Chart(ci_df).mark_area(opacity=0.22).encode(**ci_enc))

        if pi_lo_rows:
            for pi_rows in (pi_lo_rows, pi_hi_rows):
                pi_df = pl.DataFrame(pi_rows)
                pi_enc: dict[str, Any] = {"x": x_enc, "y": y_enc}
                if col_enc is not None:
                    pi_enc["color"] = col_enc
                layers.append(
                    alt.Chart(pi_df)
                    .mark_line(strokeDash=[4, 4], strokeWidth=1.4, opacity=0.7)
                    .encode(**pi_enc)
                )

        if line_rows:
            line_df = pl.DataFrame(line_rows)
            line_enc: dict[str, Any] = {"x": x_enc, "y": y_enc}
            if col_enc is not None:
                line_enc["color"] = col_enc
            layers.append(alt.Chart(line_df).mark_line(strokeWidth=2.0).encode(**line_enc))

    layers.append(pts)
    main_chart = alt.layer(*layers)
    if col_enc is not None:
        main_chart = main_chart.resolve_scale(color="shared").resolve_legend(color="shared")
    main_chart = main_chart.properties(width=int(width), height=int(height))

    out_chart: alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart = main_chart
    if show_density and len(xc) >= 3:
        gx = np.linspace(x_dom[0], x_dom[1], 80)
        gy = np.linspace(y_dom[0], y_dom[1], 80)
        marg_h = 80
        marg_w = 80

        if gc is not None:
            top_rows: list[dict[str, Any]] = []
            right_rows: list[dict[str, Any]] = []
            for g_name in grp_order:
                gm = np.array([gi == g_name for gi in gc], dtype=bool)
                xg = xc[gm]
                yg = yc[gm]
                dx = gaussian_kde(xg, gx) if len(xg) >= 2 else np.zeros_like(gx)
                dy = gaussian_kde(yg, gy) if len(yg) >= 2 else np.zeros_like(gy)
                for xv, dv in zip(gx.tolist(), dx.tolist()):
                    top_rows.append({"x": xv, "d": dv, "group": g_name})
                for yv, dv in zip(gy.tolist(), dy.tolist()):
                    right_rows.append({"y": yv, "d": dv, "group": g_name})
            top_df = pl.DataFrame(top_rows)
            right_df = pl.DataFrame(right_rows)
            c_no_leg = alt.Color("group:N", sort=grp_order, legend=None)
            top_area = (
                alt.Chart(top_df)
                .mark_area(opacity=0.35)
                .encode(
                    x=alt.X("x:Q", axis=None, scale=x_scale),
                    y=alt.Y("d:Q", axis=None),
                    color=c_no_leg,
                )
            )
            top_line = (
                alt.Chart(top_df)
                .mark_line(strokeWidth=1.5)
                .encode(
                    x=alt.X("x:Q", axis=None, scale=x_scale),
                    y=alt.Y("d:Q", axis=None),
                    color=c_no_leg,
                )
            )
            top_chart = alt.layer(top_area, top_line).properties(width=int(width), height=marg_h)

            right_area = (
                alt.Chart(right_df)
                .mark_area(orient="horizontal", opacity=0.35)
                .encode(
                    y=alt.Y("y:Q", axis=None, scale=y_scale),
                    x=alt.X("d:Q", axis=None),
                    color=c_no_leg,
                )
            )
            right_line = (
                alt.Chart(right_df)
                .mark_line(strokeWidth=1.5)
                .encode(
                    y=alt.Y("y:Q", axis=None, scale=y_scale),
                    x=alt.X("d:Q", axis=None),
                    order="y:Q",
                    color=c_no_leg,
                )
            )
            right_chart = alt.layer(right_area, right_line).properties(
                width=marg_w, height=int(height)
            )
        else:
            dx = gaussian_kde(xc, gx)
            dy = gaussian_kde(yc, gy)
            top_df = pl.DataFrame({"x": gx.tolist(), "d": dx.tolist()})
            right_df = pl.DataFrame({"y": gy.tolist(), "d": dy.tolist()})
            top_chart = (
                alt.layer(
                    alt.Chart(top_df)
                    .mark_area(opacity=0.35)
                    .encode(x=alt.X("x:Q", axis=None, scale=x_scale), y=alt.Y("d:Q", axis=None)),
                    alt.Chart(top_df)
                    .mark_line(strokeWidth=1.5)
                    .encode(x=alt.X("x:Q", axis=None, scale=x_scale), y=alt.Y("d:Q", axis=None)),
                )
                .properties(width=int(width), height=marg_h)
            )
            right_chart = (
                alt.layer(
                    alt.Chart(right_df)
                    .mark_area(orient="horizontal", opacity=0.35)
                    .encode(y=alt.Y("y:Q", axis=None, scale=y_scale), x=alt.X("d:Q", axis=None)),
                    alt.Chart(right_df)
                    .mark_line(strokeWidth=1.5)
                    .encode(
                        y=alt.Y("y:Q", axis=None, scale=y_scale),
                        x=alt.X("d:Q", axis=None),
                        order="y:Q",
                    ),
                )
                .properties(width=marg_w, height=int(height))
            )

        if gc is not None:
            body = (
                alt.hconcat(main_chart, right_chart, spacing=6)
                .resolve_scale(y="shared", color="shared")
                .resolve_legend(color="independent")
            )
            out_chart = (
                alt.vconcat(top_chart, body, spacing=6)
                .resolve_scale(x="independent", y="independent", color="shared")
                .resolve_legend(color="independent")
            )
        else:
            body = alt.hconcat(main_chart, right_chart, spacing=6).resolve_scale(y="shared")
            out_chart = alt.vconcat(top_chart, body, spacing=6).resolve_scale(
                x="independent", y="independent"
            )

    if stat_text:
        hdr = (
            alt.Chart(pl.DataFrame([{"txt": stat_text}]))
            .mark_text(align="left", baseline="middle", fontSize=11)
            .encode(x=alt.value(6), text="txt:N")
            .properties(width=int(width), height=22)
        )
        out_chart = alt.vconcat(hdr, out_chart, spacing=4)

    return out_chart
