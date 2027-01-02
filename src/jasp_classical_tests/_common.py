"""Shared statistical utilities, QML coercion, D11 safety, and Vega-Lite v6 charts for `jasp_classical_tests`."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BeforeValidator
from scipy import stats

import jasp
import jasp_graphs as jg
from jasp_graphs import gaussian_kde
from jasp_stats import (
    Alternative,
    cohen_d_se_approx,
    hedges_j,
    hodges_lehmann_one_sample as _hl_one_sample,
    hodges_lehmann_two_sample as _hl_two_sample,
    levene_test,
    mann_whitney_u_test,
    noncentral_t_ci_for_d,
    rank_biserial_se_and_ci,
    safe_corrcoef_pair,
    safe_mean_and_std,
    safe_std,
    safe_var,
    shapiro_wilk_safe,
    t_ci,
    vovk_sellke_mpr,
    wilcoxon_signed_rank_test,
    z_ci,
)


# ── Domain-Specific QML Alternative Coercer ───────────────────────────────────


def normalize_alternative(val: Any) -> Alternative:
    v = str(jasp.qml.unwrap_qml(val) or "two-sided")
    if v in ("twoSided", "two.sided", "two-sided"):
        return "two-sided"
    if v == "greater":
        return "greater"
    if v == "less":
        return "less"
    return "two-sided"


QmlAlternative = Annotated[Alternative, BeforeValidator(normalize_alternative)]


# ── D11 Safety, Dataset Projection & Factor Coercion ──────────────────────────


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


format_level_value = jasp.format_level_value
series_to_factor_labels = jasp.series_to_factor_labels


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
    return jasp.series_to_numeric(series).fill_null(float("nan")).to_numpy()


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
# Shared R-parity helpers (`vovk_sellke_mpr`, `shapiro_wilk_safe`, `t_ci`, `z_ci`,
# `hedges_j`, `noncentral_t_ci_for_d`, `cohen_d_se_approx`, `rank_biserial_se_and_ci`,
# `wilcoxon_signed_rank_test`, `mann_whitney_u_test`, `levene_test`,
# `safe_mean_and_std`, `safe_std`, `safe_var`, `safe_corrcoef_pair`)
# are imported from `jasp_stats` above; `gaussian_kde` is imported from `jasp_graphs`.


def wilcoxon_one_sample_test(
    d: np.ndarray,
    alternative: Alternative = "two-sided",
    ci_level: float = 0.95,
    *,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """One-sample / paired Wilcoxon signed-rank test matching the JASP/Classic standard.

    Drops exact zero differences (`d != 0`) prior to ranking so `W`, `p`, Hodges-Lehmann
    location & CI, matched rank-biserial correlation (`maxw = nd * (nd + 1) / 2`), and the
    unadjusted `z` statistic all operate on the same `nd` non-zero pairs consistently across
    `nd < 50` (exact conditional DP with ties) and `nd >= 50` (asymptotic), matching
    `jaspClassicalTestsNg` / `jaspTTestsNg` and avoiding R >= 4.6's Pratt mismatch.
    """
    d_arr = np.asarray(d, dtype=np.float64).ravel()
    d_nz = d_arr[d_arr != 0.0]
    res = wilcoxon_signed_rank_test(
        d_nz,
        ci_level=ci_level,
        alternative=alternative,
        exact_ties=True,
        compute_ci=compute_ci,
    )
    nd = int(res["nd"])
    if nd > 0:
        v_stat = float(res["v_stat"])
        mean_v = nd * (nd + 1.0) / 4.0
        w_var_raw = (nd * (nd + 1.0) * (2.0 * nd + 1.0)) / 24.0
        res["z_stat"] = (v_stat - mean_v) / math.sqrt(w_var_raw)
    res["p_val"] = res["p"]
    return res


def mann_whitney_two_sample_test(
    x: np.ndarray,
    y: np.ndarray,
    alternative: Alternative = "two-sided",
    ci_level: float = 0.95,
    *,
    compute_ci: bool = True,
) -> dict[str, Any]:
    """Two-sample Mann-Whitney / Wilcoxon rank-sum test matching R 4.x `stats::wilcox.test`."""
    res = mann_whitney_u_test(
        x,
        y,
        ci_level=ci_level,
        alternative=alternative,
        exact_ties=True,
        compute_ci=compute_ci,
    )
    res["p_val"] = res["p"]
    return res


def hodges_lehmann_two_sample(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """Hodges-Lehmann location shift estimator (median of x_i - y_j) and CI."""
    return _hl_two_sample(x, y, ci_level=ci_level, alternative=alternative, exact_ties=True)


def hodges_lehmann_one_sample(
    d: np.ndarray,
    ci_level: float,
    alternative: Alternative = "two-sided",
) -> tuple[float, float | None, float | None]:
    """One-sample / paired Hodges-Lehmann pseudomedian and CI on non-zero differences."""
    d_arr = np.asarray(d, dtype=np.float64).ravel()
    d_nz = d_arr[d_arr != 0.0]
    if len(d_nz) == 0:
        return (0.0, None, None)
    return _hl_one_sample(d_nz, ci_level=ci_level, alternative=alternative, exact_ties=True)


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
    half_box = 0.16
    half_cap = 0.08
    for g_idx, g_name in enumerate(unique_groups):
        g_pairs = [(v, r) for g, v, r in zip(grp_list, val_arr.tolist(), rids) if g == g_name]
        g_vals = np.array([v for v, _ in g_pairs], dtype=np.float64)
        q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75])]
        iqr = q3 - q1
        fence_lo = q1 - 1.5 * iqr
        fence_hi = q3 + 1.5 * iqr
        inliers = g_vals[(g_vals >= fence_lo) & (g_vals <= fence_hi)]
        w_lo = float(inliers.min()) if len(inliers) > 0 else q1
        w_hi = float(inliers.max()) if len(inliers) > 0 else q3
        pos = float(g_idx)
        box_rows.append(
            {
                "group": g_name,
                "pos": pos,
                "pos_lo": pos - half_box,
                "pos_hi": pos + half_box,
                "cap_lo": pos - half_cap,
                "cap_hi": pos + half_cap,
                "w_lo": w_lo,
                "q1": q1,
                "median": med,
                "q3": q3,
                "w_hi": w_hi,
            }
        )
        for v, r in g_pairs:
            if v < fence_lo or v > fence_hi:
                out_rows.append({"_row_id": r, "group": g_name, "pos": pos, "value": float(v)})

    box_df = pl.DataFrame(box_rows)
    n_groups = len(unique_groups)
    x_scale = alt.Scale(domain=[-0.5, n_groups - 0.5], nice=False, zero=False)
    x_axis = alt.Axis(
        values=list(range(n_groups)),
        labelExpr=jg.build_label_expr(unique_groups),
        labelAngle=0,
        grid=False,
        title=group_label,
    )
    x_pos_axis = alt.X("pos:Q", scale=x_scale, axis=x_axis)
    x_pos_plain = alt.X("pos:Q", scale=x_scale)
    x_cap_lo = alt.X("cap_lo:Q", scale=x_scale)
    x_box_lo = alt.X("pos_lo:Q", scale=x_scale)

    y_min = float(val_arr.min())
    y_max = float(val_arr.max())
    y_span = y_max - y_min
    y_pad = max(y_span * 0.06, 1e-6) if y_span > 0.0 else max(abs(y_max) * 0.05, 1.0)
    y_scale = alt.Scale(domain=[y_min - y_pad, y_max + y_pad], zero=False, nice=True)
    col_enc = alt.Color("group:N", sort=unique_groups, legend=None)

    # Separate lower and upper whisker stems so whiskers never bleed behind the box interior
    whisker_lo = (
        alt.Chart(box_df)
        .mark_rule(strokeWidth=1.5, clip=True)
        .encode(
            x=x_pos_axis,
            y=alt.Y("w_lo:Q", title=value_label, scale=y_scale),
            y2="q1:Q",
            color=col_enc,
        )
    )
    whisker_hi = (
        alt.Chart(box_df)
        .mark_rule(strokeWidth=1.5, clip=True)
        .encode(
            x=x_pos_plain,
            y=alt.Y("q3:Q", title=value_label, scale=y_scale),
            y2="w_hi:Q",
            color=col_enc,
        )
    )
    cap_lo_lyr = (
        alt.Chart(box_df)
        .mark_rule(strokeWidth=1.5, clip=True)
        .encode(
            x=x_cap_lo,
            x2="cap_hi:Q",
            y=alt.Y("w_lo:Q", title=value_label, scale=y_scale),
            color=col_enc,
        )
    )
    cap_hi_lyr = (
        alt.Chart(box_df)
        .mark_rule(strokeWidth=1.5, clip=True)
        .encode(
            x=x_cap_lo,
            x2="cap_hi:Q",
            y=alt.Y("w_hi:Q", title=value_label, scale=y_scale),
            color=col_enc,
        )
    )
    boxes = (
        alt.Chart(box_df)
        .mark_rect(opacity=0.82, strokeWidth=1.0, clip=True)
        .encode(
            x=x_box_lo,
            x2="pos_hi:Q",
            y=alt.Y("q1:Q", title=value_label, scale=y_scale),
            y2="q3:Q",
            color=col_enc,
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
        .mark_rule(strokeWidth=2.2, clip=True)
        .encode(
            x=x_box_lo,
            x2="pos_hi:Q",
            y=alt.Y("median:Q", title=value_label, scale=y_scale),
        )
    )
    layers: list[alt.Chart] = [whisker_lo, whisker_hi, cap_lo_lyr, cap_hi_lyr, boxes, meds]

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
                .mark_circle(clip=True)
                .encode(
                    x=x_pos_plain,
                    y=alt.Y("value:Q", title=value_label, scale=y_scale),
                    color=col_enc,
                    opacity=alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.25)),
                    size=alt.when(sel).then(alt.value(62)).otherwise(alt.value(38)),
                    tooltip=tt,
                )
                .add_params(sel)
            )
        else:
            pts = (
                alt.Chart(out_df)
                .mark_circle(size=48, opacity=0.85, clip=True)
                .encode(
                    x=x_pos_plain,
                    y=alt.Y("value:Q", title=value_label, scale=y_scale),
                    color=col_enc,
                    tooltip=tt,
                )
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

    line_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    pi_lo_rows: list[dict[str, Any]] = []
    pi_hi_rows: list[dict[str, Any]] = []

    if add_regression:
        iter_groups = (
            [(g, np.array([gi == g for gi in gc], dtype=bool)) for g in grp_order]
            if gc is not None
            else [(None, np.ones(len(xc), dtype=bool))]
        )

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

    x_min, x_max = float(xc.min()), float(xc.max())
    y_lo_vals = [float(yc.min())]
    y_hi_vals = [float(yc.max())]
    if ci_rows:
        y_lo_vals.extend(float(r["lo"]) for r in ci_rows if math.isfinite(float(r["lo"])))
        y_hi_vals.extend(float(r["hi"]) for r in ci_rows if math.isfinite(float(r["hi"])))
    if pi_lo_rows:
        y_lo_vals.extend(float(r["y"]) for r in pi_lo_rows if math.isfinite(float(r["y"])))
    if pi_hi_rows:
        y_hi_vals.extend(float(r["y"]) for r in pi_hi_rows if math.isfinite(float(r["y"])))
    y_min, y_max = min(y_lo_vals), max(y_hi_vals)
    x_pad = max((x_max - x_min) * 0.05, 1e-6)
    y_pad = max((y_max - y_min) * 0.04, 1e-6)
    x_dom = [x_min - x_pad, x_max + x_pad]
    y_dom = [y_min - y_pad, y_max + y_pad]

    x_scale = alt.Scale(domain=x_dom, zero=False, nice=True)
    y_scale = alt.Scale(domain=y_dom, zero=False, nice=True)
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
            .mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True)
            .encode(**pt_enc)
            .add_params(sel)
        )
    else:
        pts = alt.Chart(pt_df).mark_circle(size=40, opacity=0.72, clip=True).encode(**pt_enc)

    layers: list[alt.Chart] = []
    if add_regression:
        if ci_rows:
            ci_df = pl.DataFrame(ci_rows)
            ci_enc: dict[str, Any] = {
                "x": x_enc,
                "y": alt.Y("lo:Q", title=y_label, scale=y_scale),
                "y2": "hi:Q",
            }
            if col_enc is not None:
                ci_enc["color"] = col_enc
            layers.append(alt.Chart(ci_df).mark_area(opacity=0.22, clip=True).encode(**ci_enc))

        if pi_lo_rows:
            for pi_rows in (pi_lo_rows, pi_hi_rows):
                pi_df = pl.DataFrame(pi_rows)
                pi_enc: dict[str, Any] = {"x": x_enc, "y": y_enc}
                if col_enc is not None:
                    pi_enc["color"] = col_enc
                layers.append(
                    alt.Chart(pi_df)
                    .mark_line(strokeDash=[4, 4], strokeWidth=1.4, opacity=0.7, clip=True)
                    .encode(**pi_enc)
                )

        if line_rows:
            line_df = pl.DataFrame(line_rows)
            line_enc: dict[str, Any] = {"x": x_enc, "y": y_enc}
            if col_enc is not None:
                line_enc["color"] = col_enc
            layers.append(alt.Chart(line_df).mark_line(strokeWidth=2.0, clip=True).encode(**line_enc))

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
            assert col_enc is not None
            top_area = (
                alt.Chart(top_df)
                .mark_area(opacity=0.35, clip=True)
                .encode(
                    x=alt.X("x:Q", axis=None, scale=x_scale),
                    y=alt.Y("d:Q", axis=None, stack=None),
                    color=col_enc,
                )
            )
            top_line = (
                alt.Chart(top_df)
                .mark_line(strokeWidth=1.5, clip=True)
                .encode(
                    x=alt.X("x:Q", axis=None, scale=x_scale),
                    y=alt.Y("d:Q", axis=None),
                    color=col_enc,
                )
            )
            top_chart = alt.layer(top_area, top_line).properties(width=int(width), height=marg_h)

            right_area = (
                alt.Chart(right_df)
                .mark_area(orient="horizontal", opacity=0.35, clip=True)
                .encode(
                    y=alt.Y("y:Q", axis=None, scale=y_scale),
                    x=alt.X("d:Q", axis=None, stack=None),
                    color=col_enc,
                )
            )
            right_line = (
                alt.Chart(right_df)
                .mark_line(strokeWidth=1.5, clip=True)
                .encode(
                    y=alt.Y("y:Q", axis=None, scale=y_scale),
                    x=alt.X("d:Q", axis=None),
                    order="y:Q",
                    color=col_enc,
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
                    .mark_area(opacity=0.35, clip=True)
                    .encode(x=alt.X("x:Q", axis=None, scale=x_scale), y=alt.Y("d:Q", axis=None)),
                    alt.Chart(top_df)
                    .mark_line(strokeWidth=1.5, clip=True)
                    .encode(x=alt.X("x:Q", axis=None, scale=x_scale), y=alt.Y("d:Q", axis=None)),
                )
                .properties(width=int(width), height=marg_h)
            )
            right_chart = (
                alt.layer(
                    alt.Chart(right_df)
                    .mark_area(orient="horizontal", opacity=0.35, clip=True)
                    .encode(y=alt.Y("y:Q", axis=None, scale=y_scale), x=alt.X("d:Q", axis=None)),
                    alt.Chart(right_df)
                    .mark_line(strokeWidth=1.5, clip=True)
                    .encode(
                        y=alt.Y("y:Q", axis=None, scale=y_scale),
                        x=alt.X("d:Q", axis=None),
                        order="y:Q",
                    ),
                )
                .properties(width=marg_w, height=int(height))
            )

        if gc is not None:
            body = alt.hconcat(main_chart, right_chart, spacing=4)
            out_chart = (
                alt.vconcat(top_chart, body, spacing=4)
                .resolve_scale(color="shared")
                .resolve_legend(color="shared")
            )
        else:
            body = alt.hconcat(main_chart, right_chart, spacing=4)
            out_chart = alt.vconcat(top_chart, body, spacing=4)

    if stat_text:
        hdr = (
            alt.Chart(pl.DataFrame([{"txt": stat_text}]))
            .mark_text(align="left", baseline="middle", fontSize=11)
            .encode(x=alt.value(6), text="txt:N")
            .properties(width=int(width), height=22)
        )
        out_chart = alt.vconcat(hdr, out_chart, spacing=4)

    return out_chart
