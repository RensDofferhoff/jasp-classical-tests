"""Classical Correlation Tests: `oneCorrelation`, `twoCorrelations`, `multipleCorrelations`."""

from __future__ import annotations

import functools
import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    Alternative,
    build_scatter_plot,
    clean_id,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    dataset_has_columns,
    display_name,
    display_name_map,
    extract_df_with_row_ids,
    make_footnotes,
    normalize_alternative,
    normalize_ci_level,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
    vovk_sellke_mpr,
)


# ── QML Option Models ─────────────────────────────────────────────────────────


class OneCorrelationOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    first_variable: str = Field(default="", alias="firstVariable")
    second_variable: str = Field(default="", alias="secondVariable")
    pearson: bool = True
    spearman: bool = False
    kendall: bool = False
    test_value: float = Field(default=0.0, alias="testValue", ge=-1.0, le=1.0)
    alternative: Alternative = "two-sided"
    ci: bool = False
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    ci_bootstrap: bool = Field(default=False, alias="ciBootstrap")
    ci_bootstrap_samples: int = Field(default=1000, alias="ciBootstrapSamples", ge=100)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    effect_size: bool = Field(default=False, alias="effectSize")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    scatter_plot: bool = Field(default=True, alias="scatterPlot")
    scatter_plot_density: bool = Field(default=True, alias="scatterPlotDensity")
    scatter_plot_regression_line: bool = Field(
        default=True, alias="scatterPlotRegressionLine"
    )
    scatter_plot_regression_line_ci: bool = Field(
        default=False, alias="scatterPlotRegressionLineCi"
    )
    scatter_plot_regression_line_ci_level: float = Field(
        default=0.95, alias="scatterPlotRegressionLineCiLevel", gt=0.0, lt=1.0
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("firstVariable", "first_variable", "secondVariable", "second_variable"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "ciLevel",
            "ci_level",
            "scatterPlotRegressionLineCiLevel",
            "scatter_plot_regression_line_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("testValue", "test_value"):
            if k in out:
                fv = coerce_float(out[k], 0.0)
                if fv is not None:
                    out[k] = fv
        for k in ("ciBootstrapSamples", "ci_bootstrap_samples", "seed"):
            if k in out:
                iv = coerce_int(out[k], None)
                if iv is not None:
                    out[k] = iv
        return out


class TwoCorrelationsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    samples: Literal["independent", "dependent"] = "independent"
    dependent_type: Literal["overlapping", "nonoverlapping"] = Field(
        default="overlapping", alias="dependentType"
    )
    independent_variable_1: str = Field(default="", alias="independentVariable1")
    independent_variable_2: str = Field(default="", alias="independentVariable2")
    grouping_variable: str = Field(default="", alias="groupingVariable")
    common_variable: str = Field(default="", alias="commonVariable")
    overlap_variable_1: str = Field(default="", alias="overlapVariable1")
    overlap_variable_2: str = Field(default="", alias="overlapVariable2")
    nonoverlap_variable_1: str = Field(default="", alias="nonoverlapVariable1")
    nonoverlap_variable_2: str = Field(default="", alias="nonoverlapVariable2")
    nonoverlap_variable_3: str = Field(default="", alias="nonoverlapVariable3")
    nonoverlap_variable_4: str = Field(default="", alias="nonoverlapVariable4")
    alternative: Alternative = "two-sided"
    ci: bool = False
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    scatter_plot: bool = Field(default=True, alias="scatterPlot")
    scatter_plot_density: bool = Field(default=True, alias="scatterPlotDensity")
    scatter_plot_regression_line: bool = Field(
        default=True, alias="scatterPlotRegressionLine"
    )
    scatter_plot_regression_line_ci: bool = Field(
        default=False, alias="scatterPlotRegressionLineCi"
    )
    scatter_plot_regression_line_ci_level: float = Field(
        default=0.95, alias="scatterPlotRegressionLineCiLevel", gt=0.0, lt=1.0
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        str_keys = (
            "independentVariable1",
            "independentVariable2",
            "groupingVariable",
            "commonVariable",
            "overlapVariable1",
            "overlapVariable2",
            "nonoverlapVariable1",
            "nonoverlapVariable2",
            "nonoverlapVariable3",
            "nonoverlapVariable4",
        )
        for k in str_keys:
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "ciLevel",
            "ci_level",
            "scatterPlotRegressionLineCiLevel",
            "scatter_plot_regression_line_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class MultipleCorrelationsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variables: list[str] = Field(default_factory=list)
    partial_out_variables: list[str] = Field(default_factory=list, alias="partialOutVariables")
    pearson: bool = True
    spearman: bool = False
    kendalls_tau_b: bool = Field(default=False, alias="kendallsTauB")
    pairwise_display: bool = Field(default=True, alias="pairwiseDisplay")
    significance_report: bool = Field(default=True, alias="significanceReport")
    significance_flagged: bool = Field(default=False, alias="significanceFlagged")
    ci: bool = False
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    ci_bootstrap: bool = Field(default=False, alias="ciBootstrap")
    ci_bootstrap_samples: int = Field(default=1000, alias="ciBootstrapSamples", ge=100)
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    effect_size: bool = Field(default=False, alias="effectSize")
    sample_size: bool = Field(default=False, alias="sampleSize")
    covariance: bool = False
    alternative: Alternative = "two-sided"
    scatter_plot: bool = Field(default=False, alias="scatterPlot")
    scatter_plot_density: bool = Field(default=False, alias="scatterPlotDensity")
    scatter_plot_statistic: bool = Field(default=False, alias="scatterPlotStatistic")
    scatter_plot_ci: bool = Field(default=False, alias="scatterPlotCi")
    scatter_plot_ci_level: float = Field(
        default=0.95, alias="scatterPlotCiLevel", gt=0.0, lt=1.0
    )
    scatter_plot_prediction_interval: bool = Field(
        default=False, alias="scatterPlotPredictionInterval"
    )
    scatter_plot_prediction_interval_level: float = Field(
        default=0.95, alias="scatterPlotPredictionIntervalLevel", gt=0.0, lt=1.0
    )
    heatmap_plot: bool = Field(default=False, alias="heatmapPlot")
    assumption_check_multivariate_shapiro: bool = Field(
        default=False, alias="assumptionCheckMultivariateShapiro"
    )
    assumption_check_multivariate_royston: bool = Field(
        default=False, alias="assumptionCheckMultivariateRoyston"
    )
    assumption_check_multivariate_mardia: bool = Field(
        default=False, alias="assumptionCheckMultivariateMardia"
    )
    assumption_check_multivariate_energy: bool = Field(
        default=False, alias="assumptionCheckMultivariateEnergy"
    )
    assumption_check_pairwise_shapiro: bool = Field(
        default=False, alias="assumptionCheckPairwiseShapiro"
    )
    assumption_check_pairwise_royston: bool = Field(
        default=False, alias="assumptionCheckPairwiseRoyston"
    )
    assumption_check_pairwise_mardia: bool = Field(
        default=False, alias="assumptionCheckPairwiseMardia"
    )
    assumption_check_pairwise_energy: bool = Field(
        default=False, alias="assumptionCheckPairwiseEnergy"
    )
    means_and_sd: bool = Field(default=False, alias="meansAndSd")
    cross_products: bool = Field(default=False, alias="crossProducts")
    na_action: Literal["pairwise", "listwise"] = Field(default="pairwise", alias="naAction")
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("variables", "partialOutVariables", "partial_out_variables"):
            if k in out:
                out[k] = coerce_str_list(out[k])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "ciLevel",
            "ci_level",
            "scatterPlotCiLevel",
            "scatter_plot_ci_level",
            "scatterPlotPredictionIntervalLevel",
            "scatter_plot_prediction_interval_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("ciBootstrapSamples", "ci_bootstrap_samples", "plotWidth", "plotHeight"):
            if k in out:
                iv = coerce_int(out[k], None)
                if iv is not None:
                    out[k] = iv
        return out


# ── Shared Correlation Math Helpers ───────────────────────────────────────────


@functools.lru_cache(maxsize=16)
def _spearman_s_counts(n: int) -> tuple[int, tuple[tuple[int, int], ...]]:
    """Exact permutation distribution counts of Spearman `S = sum(d^2)` for `3 <= n <= 9`."""
    dp: dict[int, dict[int, int]] = {0: {0: 1}}
    for i in range(n):
        ndp: dict[int, dict[int, int]] = {}
        for mask, sdict in dp.items():
            for j in range(n):
                if not (mask & (1 << j)):
                    nm = mask | (1 << j)
                    d2 = (i - j) * (i - j)
                    tgt = ndp.get(nm)
                    if tgt is None:
                        tgt = {}
                        ndp[nm] = tgt
                    for s, cnt in sdict.items():
                        ns = s + d2
                        tgt[ns] = tgt.get(ns, 0) + cnt
        dp = ndp
    full = (1 << n) - 1
    items = tuple(sorted(dp[full].items()))
    tot = sum(cnt for _, cnt in items)
    return tot, items


def _prho_as89_ge(js: int, n: int) -> float:
    """Best & Roberts (1975) Algorithm AS 89 upper-tail P(S >= js) for tie-free 10 <= n <= 1290 (matches R prho.c)."""
    n3 = float(n) * (float(n) * float(n) - 1.0)
    if js <= 0:
        return 1.0
    if js > round(n3 / 3.0):
        return 0.0
    b = 1.0 / float(n)
    x = (6.0 * (float(js) - 1.0)) / n3 - 1.0
    u = x * math.sqrt(float(n) - 1.0)
    y = u * u
    c1 = 0.2274
    c2 = 0.2531
    c3 = 0.1745
    c4 = -0.0758
    c5 = 0.1033
    c6 = 0.3932
    c7 = -0.0879
    c8 = -0.0151
    c9 = 0.0072
    c10 = -0.0831
    c11 = 0.0131
    c12 = -0.00046
    t1 = b * (c1 + b * (c2 + c3 * b))
    t2 = y * b * (c4 + b * (c5 + c6 * b))
    t3 = (y ** 2) * (b ** 2) * (c7 + c8 * b)
    t4 = (y ** 3) * (b ** 2) * (c9 + c10 * b)
    t5 = (y ** 4) * (b ** 3) * c11 + (y ** 5) * (b ** 3) * c12
    p = float(stats.norm.sf(u)) + u * math.exp(-0.5 * y) * (t1 + t2 + t3 + t4 + t5)
    return min(max(p, 0.0), 1.0)


def _spearman_p_value(
    rho: float,
    n: int,
    alternative: Alternative = "two-sided",
    *,
    has_ties: bool = False,
) -> float:
    """Spearman p-value matching R `stats::cor.test` (exact PRHO for n<=9, AS 89 for 10<=n<=1290)."""
    if not math.isfinite(rho) or n < 3:
        return float("nan")

    if not has_ties and 3 <= n <= 9:
        s_obs = int(round(n * (n * n - 1) * (1.0 - rho) / 6.0))
        tot, items = _spearman_s_counts(n)
        p_greater = sum(cnt for s, cnt in items if s <= s_obs) / tot
        p_less = sum(cnt for s, cnt in items if s >= s_obs) / tot
        if alternative == "greater":
            return float(min(1.0, p_greater))
        if alternative == "less":
            return float(min(1.0, p_less))
        return float(min(1.0, 2.0 * min(p_greater, p_less)))

    if abs(rho) >= 1.0:
        if alternative == "two-sided":
            return 0.0
        if (alternative == "greater" and rho > 0.0) or (alternative == "less" and rho < 0.0):
            return 0.0
        return 1.0

    if not has_ties and 10 <= n <= 1290:
        n3 = float(n) * (float(n) * float(n) - 1.0)
        q = n3 * (1.0 - rho) / 6.0
        # R's cor.test passes round(q) + 2*lower.tail to C_pRho (AS 89 evaluates P(S >= js))
        js_le = int(round(q)) + 2
        js_ge = int(round(q))
        p_le = 1.0 - _prho_as89_ge(js_le, n)
        p_ge = _prho_as89_ge(js_ge, n)
        if alternative == "greater":
            return min(max(p_le, 0.0), 1.0)
        if alternative == "less":
            return min(max(p_ge, 0.0), 1.0)
        p_tail = p_ge if q > n3 / 6.0 else p_le
        return min(max(2.0 * p_tail, 0.0), 1.0)

    t_stat = rho * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-15))
    if alternative == "greater":
        return float(stats.t.sf(t_stat, df=n - 2))
    if alternative == "less":
        return float(stats.t.cdf(t_stat, df=n - 2))
    return float(2.0 * stats.t.sf(abs(t_stat), df=n - 2))


def _corr_fisher_ci(
    obs_cor: float, n: int, alternative: Alternative = "two-sided", conf_level: float = 0.95
) -> tuple[float, float]:
    """Fisher-z normal-approximation CI matching `.corrFisherCi`."""
    if not math.isfinite(obs_cor) or n < 4:
        return (float("nan"), float("nan"))
    if abs(obs_cor) >= 1.0:
        b = 1.0 if obs_cor > 0.0 else -1.0
        if alternative == "greater":
            return (b, 1.0)
        if alternative == "less":
            return (-1.0, b)
        return (b, b)

    z_cor = math.atanh(obs_cor)
    se = 1.0 / math.sqrt(n - 3)
    alpha = 1.0 - conf_level
    if alternative == "two-sided":
        z = float(stats.norm.isf(alpha / 2.0))
        return (math.tanh(z_cor - z * se), math.tanh(z_cor + z * se))
    if alternative == "less":
        z = float(stats.norm.isf(alpha))
        return (-1.0, math.tanh(z_cor + z * se))
    z = float(stats.norm.isf(alpha))
    return (math.tanh(z_cor - z * se), 1.0)


def _concordance_vector(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = len(x)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    block = 256
    for s in range(0, n, block):
        jasp.check_cancelled()
        e = min(s + block, n)
        dx = x[s:e, None] - x[None, :]
        dy = y[s:e, None] - y[None, :]
        out[s:e] = np.sum(np.sign(dx) * np.sign(dy), axis=1)
    return out


def _correlation_ci(
    r: float,
    n: int,
    *,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    ci_level: float = 0.95,
    alternative: Alternative = "two-sided",
) -> tuple[float, float]:
    if not math.isfinite(r) or n < 4:
        return (float("nan"), float("nan"))
    if method in ("pearson", "spearman"):
        return _corr_fisher_ci(r, n, alternative, ci_level)
    assert x is not None and y is not None
    alpha = 1.0 - ci_level
    z_crit = float(
        stats.norm.ppf(1.0 - alpha / 2.0)
        if alternative == "two-sided"
        else stats.norm.ppf(1.0 - alpha)
    )
    conc = _concordance_vector(x, y)
    sigma_sq = (
        (2.0 * (n - 2) * float(np.var(conc, ddof=1)) / (n * (n - 1)) + 1.0 - r * r)
        * 2.0
        / (n * (n - 1))
    )
    if not math.isfinite(sigma_sq) or sigma_sq < 0.0:
        return (float("nan"), float("nan"))
    se = math.sqrt(sigma_sq)
    lo = max(-1.0, r - z_crit * se)
    up = min(1.0, r + z_crit * se)
    if alternative == "greater":
        up = 1.0
    elif alternative == "less":
        lo = -1.0
    return (float(lo), float(up))


def _one_cor_effect_size_se(r: float, n: int, method: str) -> float:
    if not math.isfinite(r) or abs(r) >= 1.0:
        return float("nan")
    if method == "pearson":
        return math.sqrt(1.0 / (n - 3)) if n > 3 else float("nan")
    if method == "spearman":
        return math.sqrt((1.0 / (n - 2)) + (abs(math.atanh(r)) / (6.0 * n + math.sqrt(4.0 * n))))
    s1 = math.asin(math.sin((math.pi / 2.0) * r))
    s2 = math.asin(math.sin((math.pi / 2.0) * r) / 2.0)
    return math.sqrt(
        (2.0 / (n * (n - 1.0)))
        * (
            1.0
            - (4.0 * (s1**2 / math.pi**2))
            + (2.0 * (n - 2.0) * ((1.0 / 9.0) - (4.0 * (s2**2 / math.pi**2))))
        )
    )


def _percentile_ci(
    estimates: np.ndarray, alternative: Alternative, conf_level: float
) -> tuple[float, float]:
    valid = estimates[np.isfinite(estimates)]
    if len(valid) == 0:
        return (float("nan"), float("nan"))
    alpha = 1.0 - conf_level
    if alternative == "two-sided":
        return (
            float(np.quantile(valid, alpha / 2.0)),
            float(np.quantile(valid, 1.0 - alpha / 2.0)),
        )
    if alternative == "less":
        return (-1.0, float(np.quantile(valid, conf_level)))
    return (float(np.quantile(valid, alpha)), 1.0)


def _validate_numeric_cols(
    df: pl.DataFrame, cols: list[str], min_obs: int, disp_map: dict[str, str]
) -> None:
    for c in cols:
        arr = series_to_numeric(df.get_column(c))
        if np.any(np.isinf(arr)):
            raise ValueError(f"Variable '{disp_map[c]}' contains Inf values.")
        fin = arr[np.isfinite(arr)]
        if len(fin) < min_obs:
            raise ValueError(
                f"Variable '{disp_map[c]}' requires at least {min_obs} observations."
            )
        if float(np.std(fin, ddof=1)) == 0.0:
            raise ValueError(f"Variable '{disp_map[c]}' has zero variance.")


# ── One Correlation (`oneCorrelation`) ────────────────────────────────────────


@jasp.step(cache="auto")
def _one_corr_compute_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    method: str,
    test_value: float,
    alternative: Alternative,
) -> dict[str, Any]:
    df = sub.to_polars()
    x0 = series_to_numeric(df.get_column(v1))
    y0 = series_to_numeric(df.get_column(v2))
    ok = np.isfinite(x0) & np.isfinite(y0)
    x = x0[ok]
    y = y0[ok]
    n = len(x)
    if n < 3:
        raise ValueError("At least 3 complete observations are required.")

    if method == "pearson":
        res_p = stats.pearsonr(x, y, alternative=alternative)
        r = float(res_p.statistic)
        p = float(res_p.pvalue)
    elif method == "spearman":
        res_s = stats.spearmanr(x, y)
        r = float(res_s.statistic)
        has_ties = len(np.unique(x)) < n or len(np.unique(y)) < n
        p = _spearman_p_value(r, n, alternative=alternative, has_ties=has_ties)
    else:
        res_k = stats.kendalltau(x, y, variant="b", alternative=alternative)
        r = float(res_k.statistic)
        p = float(res_k.pvalue)

    if test_value != 0.0 and math.isfinite(r):
        if abs(r) >= 1.0 or abs(test_value) >= 1.0:
            p = 0.0 if r != test_value else 1.0
        else:
            z = (math.atanh(r) - math.atanh(test_value)) * math.sqrt(n - 3)
            if alternative == "two-sided":
                p = float(2.0 * stats.norm.cdf(-abs(z)))
            elif alternative == "greater":
                p = float(stats.norm.sf(z))
            else:
                p = float(stats.norm.cdf(z))

    eff_z = math.atanh(r) if (math.isfinite(r) and abs(r) < 1.0) else float("nan")
    se_eff = _one_cor_effect_size_se(r, n, method)
    return {
        "n": n,
        "r": r,
        "p": p,
        "effectSize": eff_z,
        "seEffectSize": se_eff,
        "vsmpr": vovk_sellke_mpr(p),
    }


def _one_corr_bootstrap_impl(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    method: str,
    samples: int,
    seed: int,
) -> np.ndarray:
    df = sub.to_polars()
    x0 = series_to_numeric(df.get_column(v1))
    y0 = series_to_numeric(df.get_column(v2))
    ok = np.isfinite(x0) & np.isfinite(y0)
    x = x0[ok]
    y = y0[ok]
    n = len(x)
    rng = np.random.default_rng(int(seed))
    est = np.full(samples, np.nan, dtype=np.float64)

    for i in range(samples):
        if i % 100 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if float(np.std(xb, ddof=1)) == 0.0 or float(np.std(yb, ddof=1)) == 0.0:
            continue
        if method == "pearson":
            est[i] = float(np.corrcoef(xb, yb)[0, 1])
        elif method == "spearman":
            est[i] = float(stats.spearmanr(xb, yb).statistic)
        else:
            est[i] = float(stats.kendalltau(xb, yb, variant="b").statistic)

    return est


@jasp.step(cache="always")
def _one_corr_bootstrap_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    method: str,
    samples: int,
    seed: int,
) -> np.ndarray:
    return _one_corr_bootstrap_impl(sub, v1, v2, method, samples, seed)


@jasp.analysis("oneCorrelation", options_model=OneCorrelationOptions)
def one_correlation(data: jasp.Dataset, opts: OneCorrelationOptions) -> jasp.Report:
    """Classical One Correlation Test (`oneCorrelation`)."""
    report = jasp.Report()

    methods: list[str] = []
    if opts.pearson:
        methods.append("pearson")
    if opts.spearman:
        methods.append("spearman")
    if opts.kendall:
        methods.append("kendall")

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="test", label="Test", type="string"),
        jasp.TableColumn(key="n", label="n", type="int"),
        jasp.TableColumn(key="r", label="Estimate", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.ci:
        ov = f"{100.0 * opts.ci_level:g}% Confidence Interval"
        cols.append(jasp.TableColumn(key="lowerCi", label="Lower", type="number", overtitle=ov))
        cols.append(jasp.TableColumn(key="upperCi", label="Upper", type="number", overtitle=ov))
    if opts.effect_size:
        cols.append(jasp.TableColumn(key="effectSize", label="Fisher's z", type="number"))
        cols.append(jasp.TableColumn(key="seEffectSize", label="SE", type="number"))
    if opts.vovk_sellke:
        cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR", type="number"))

    plot_ready = (
        bool(opts.first_variable)
        and bool(opts.second_variable)
        and dataset_has_columns(data, [opts.first_variable, opts.second_variable])
    )
    table_ready = plot_ready and len(methods) > 0

    if not plot_ready:
        report.table("outputTable", "One Correlation Test", columns=cols, rows=[])
        return report

    v1, v2 = opts.first_variable, opts.second_variable
    sub = data.select([v1, v2])
    disp_map = {v1: display_name(data, v1), v2: display_name(data, v2)}
    _validate_numeric_cols(sub.to_polars(), [v1, v2], 3, disp_map)

    fns: list[str] = [
        {
            "two-sided": f"The alternative hypothesis is that the population correlation is not equal to {opts.test_value:g}.",
            "greater": f"The alternative hypothesis is that the population correlation is greater than {opts.test_value:g}.",
            "less": f"The alternative hypothesis is that the population correlation is less than {opts.test_value:g}.",
        }[opts.alternative]
    ]
    if opts.ci:
        if opts.ci_bootstrap:
            fns.append(
                f"Confidence intervals are percentile bootstrap intervals based on {opts.ci_bootstrap_samples} replicates."
            )
        elif opts.spearman or opts.kendall:
            fns.append("Confidence intervals are only available for Pearson's r.")
    if opts.vovk_sellke:
        fns.append(
            "* Vovk-Sellke maximum p-ratio: Based on a two-sided p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001)."
        )

    rows: list[dict[str, Any]] = []
    if table_ready:
        lbls = {
            "pearson": "Pearson's r",
            "spearman": "Spearman's rho",
            "kendall": "Kendall's tau B",
        }
        boot_fn = _one_corr_bootstrap_step if opts.set_seed else _one_corr_bootstrap_impl
        seed_val = int(opts.seed) if opts.set_seed else 1
        for m in methods:
            mr = _one_corr_compute_step(
                sub, v1, v2, m, opts.test_value, opts.alternative
            )
            r_obj: dict[str, Any] = {
                "test": lbls[m],
                "n": mr["n"],
                "r": mr["r"],
                "p": mr["p"],
            }
            if opts.ci:
                if opts.ci_bootstrap:
                    draws = boot_fn(
                        sub,
                        v1,
                        v2,
                        m,
                        opts.ci_bootstrap_samples,
                        seed_val,
                    )
                    r_obj["lowerCi"], r_obj["upperCi"] = _percentile_ci(
                        draws, opts.alternative, opts.ci_level
                    )
                elif m == "pearson":
                    r_obj["lowerCi"], r_obj["upperCi"] = _corr_fisher_ci(
                        mr["r"], mr["n"], opts.alternative, opts.ci_level
                    )
                else:
                    r_obj["lowerCi"] = None
                    r_obj["upperCi"] = None
            if opts.effect_size:
                r_obj["effectSize"] = mr["effectSize"]
                r_obj["seEffectSize"] = mr["seEffectSize"]
            if opts.vovk_sellke:
                r_obj["vsmpr"] = mr["vsmpr"]
            rows.append(r_obj)

    report.table(
        "outputTable",
        "One Correlation Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(fns),
    )

    if opts.scatter_plot:
        df_s, rids_s, _ = extract_df_with_row_ids(data, [v1, v2], complete=True)
        x_s = series_to_numeric(df_s.get_column(v1))
        y_s = series_to_numeric(df_s.get_column(v2))
        chart = build_scatter_plot(
            x_s,
            y_s,
            row_ids=rids_s,
            x_label=disp_map[v1],
            y_label=disp_map[v2],
            add_regression=opts.scatter_plot_regression_line,
            show_ci=opts.scatter_plot_regression_line_ci,
            ci_level=opts.scatter_plot_regression_line_ci_level,
            show_density=opts.scatter_plot_density,
            width=480,
            height=360,
        )
        report.plot("scatterPlot", "Scatter Plot", chart, width=480, height=360)

    return report


# ── Two Correlations (`twoCorrelations`) ──────────────────────────────────────


def _two_cor_pvalue(z: float, alternative: Alternative) -> float:
    if alternative == "greater":
        return float(stats.norm.sf(z))
    if alternative == "less":
        return float(stats.norm.cdf(z))
    return float(2.0 * stats.norm.cdf(-abs(z)))


def _atanh_ieee(r: float) -> float:
    if r >= 1.0:
        return float("inf")
    if r <= -1.0:
        return float("-inf")
    return math.atanh(r)


def _div_ieee(num: float, den: float) -> float:
    if math.isnan(num) or math.isnan(den):
        return float("nan")
    if den == 0.0:
        if num == 0.0:
            return float("nan")
        sign = 1.0 if ((num > 0.0) == (den >= 0.0)) else -1.0
        return math.copysign(float("inf"), sign)
    return num / den


def _safe_diff_ci(
    r1: float, r2: float, l1: float, u1: float, l2: float, u2: float, cc: float = 0.0
) -> tuple[float, float]:
    rad_lo = (r1 - l1) ** 2 + (u2 - r2) ** 2 - 2.0 * cc * (r1 - l1) * (u2 - r2)
    rad_hi = (u1 - r1) ** 2 + (r2 - l2) ** 2 - 2.0 * cc * (u1 - r1) * (r2 - l2)
    lo = r1 - r2 - (math.sqrt(max(rad_lo, 0.0)) if math.isfinite(rad_lo) else float("nan"))
    hi = r1 - r2 + (math.sqrt(max(rad_hi, 0.0)) if math.isfinite(rad_hi) else float("nan"))
    return lo, hi


@jasp.step(cache="auto")
def _two_cor_independent_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    group_col: str,
    alternative: Alternative,
    ci_level: float,
) -> dict[str, Any]:
    df = sub.to_polars()
    g_series = df.get_column(group_col)
    g_labels = series_to_factor_labels(g_series)
    lvls = sorted_levels(g_labels, g_series)
    if len(lvls) != 2:
        raise ValueError(
            f"Grouping variable must have exactly 2 levels (found {len(lvls)}: {lvls})."
        )
    x_all = series_to_numeric(df.get_column(v1))
    y_all = series_to_numeric(df.get_column(v2))

    groups: list[tuple[int, float]] = []
    for lv in lvls:
        idx = [
            i
            for i, (gl, xv, yv) in enumerate(zip(g_labels, x_all.tolist(), y_all.tolist()))
            if gl == lv and math.isfinite(xv) and math.isfinite(yv)
        ]
        if len(idx) < 4:
            raise ValueError("Each group needs at least 4 complete observations.")
        xg = x_all[idx]
        yg = y_all[idx]
        if float(np.std(xg, ddof=1)) == 0.0 or float(np.std(yg, ddof=1)) == 0.0:
            raise ValueError(
                f"Group '{lv}' has zero variance in {sub.display_name(v1)} or {sub.display_name(v2)}."
            )
        r_g = max(min(float(np.corrcoef(xg, yg)[0, 1]), 1.0), -1.0)
        groups.append((len(xg), r_g))

    (n1, r1), (n2, r2) = groups
    z_stat = (_atanh_ieee(r1) - _atanh_ieee(r2)) / math.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    p_val = _two_cor_pvalue(z_stat, alternative) if math.isfinite(z_stat) else float("nan")

    z_alpha = float(stats.norm.isf((1.0 - ci_level) / 2.0))
    l1 = math.tanh(_atanh_ieee(r1) - z_alpha * math.sqrt(1.0 / (n1 - 3)))
    u1 = math.tanh(_atanh_ieee(r1) + z_alpha * math.sqrt(1.0 / (n1 - 3)))
    l2 = math.tanh(_atanh_ieee(r2) - z_alpha * math.sqrt(1.0 / (n2 - 3)))
    u2 = math.tanh(_atanh_ieee(r2) + z_alpha * math.sqrt(1.0 / (n2 - 3)))
    diff_lo, diff_hi = _safe_diff_ci(r1, r2, l1, u1, l2, u2)

    ci1 = _corr_fisher_ci(r1, n1, alternative, ci_level)
    ci2 = _corr_fisher_ci(r2, n2, alternative, ci_level)
    return {
        "rows": [
            {"kind": "group", "level": lvls[0], "n": n1, "est": r1, "z": None, "p": None, "lowerCi": ci1[0], "upperCi": ci1[1]},
            {"kind": "group", "level": lvls[1], "n": n2, "est": r2, "z": None, "p": None, "lowerCi": ci2[0], "upperCi": ci2[1]},
            {"kind": "diff", "n": None, "est": r1 - r2, "z": z_stat, "p": p_val, "lowerCi": diff_lo, "upperCi": diff_hi},
        ],
        "footnotes": [
            "Fisher's (1925) z-test and Zou's (2007) confidence interval for the difference between two independent correlations."
        ],
    }


@jasp.step(cache="auto")
def _two_cor_dependent_step(
    sub: jasp.DatasetView,
    vars_list: list[str],
    overlapping: bool,
    alternative: Alternative,
    ci_level: float,
) -> dict[str, Any]:
    df = sub.to_polars()
    cols = [series_to_numeric(df.get_column(c)) for c in vars_list]
    mat = np.column_stack(cols)
    ok = np.all(np.isfinite(mat), axis=1)
    mat = mat[ok]
    n = mat.shape[0]
    if n < 4:
        raise ValueError("At least 4 complete observations are required.")
    if any(float(np.std(mat[:, j], ddof=1)) == 0.0 for j in range(mat.shape[1])):
        raise ValueError("One or more variables have zero variance after removing missing values.")

    cmat = np.clip(np.corrcoef(mat, rowvar=False), -1.0, 1.0)
    z_x = float(stats.norm.isf((1.0 - ci_level) / 2.0)) * math.sqrt(1.0 / (n - 3))

    if overlapping:
        r_jk = float(cmat[0, 1])
        r_jh = float(cmat[0, 2])
        r_kh = float(cmat[1, 2])
        r_p = 0.5 * (r_jk + r_jh)
        cov = _div_ieee(
            r_kh * (1.0 - 2.0 * r_p**2) - 0.5 * r_p**2 * (1.0 - 2.0 * r_p**2 - r_kh**2),
            (1.0 - r_p**2) ** 2,
        )
        den_z = math.sqrt(max(2.0 - 2.0 * cov, 1e-15)) if math.isfinite(cov) else float("nan")
        z_stat = math.sqrt(n - 3) * (_atanh_ieee(r_jk) - _atanh_ieee(r_jh)) / den_z
        p_val = _two_cor_pvalue(z_stat, alternative) if math.isfinite(z_stat) else float("nan")
        cc = _div_ieee(
            (r_kh - 0.5 * r_jk * r_jh) * (1.0 - r_jk**2 - r_jh**2 - r_kh**2) + r_kh**3,
            (1.0 - r_jk**2) * (1.0 - r_jh**2),
        )
        l1, u1 = math.tanh(_atanh_ieee(r_jk) - z_x), math.tanh(_atanh_ieee(r_jk) + z_x)
        l2, u2 = math.tanh(_atanh_ieee(r_jh) - z_x), math.tanh(_atanh_ieee(r_jh) + z_x)
        diff_lo, diff_hi = _safe_diff_ci(r_jk, r_jh, l1, u1, l2, u2, cc)
        r1, r2 = r_jk, r_jh
        pair1, pair2 = (0, 1), (0, 2)
        note = "Steiger's (1980) z-test and Zou's (2007) confidence interval for the difference between two overlapping correlations."
    else:
        r_jk = float(cmat[0, 1])
        r_hm = float(cmat[2, 3])
        r_jh = float(cmat[0, 2])
        r_jm = float(cmat[0, 3])
        r_kh = float(cmat[1, 2])
        r_km = float(cmat[1, 3])
        r_p = 0.5 * (r_jk + r_hm)
        cov_num = (
            (r_jh - r_p * r_kh) * (r_km - r_kh * r_p)
            + (r_jm - r_jh * r_p) * (r_kh - r_p * r_jh)
            + (r_jh - r_jm * r_p) * (r_km - r_p * r_jm)
            + (r_jm - r_p * r_km) * (r_kh - r_km * r_p)
        )
        cov = _div_ieee(cov_num, 2.0 * (1.0 - r_p**2) ** 2)
        den_z = math.sqrt(max(2.0 - 2.0 * cov, 1e-15)) if math.isfinite(cov) else float("nan")
        z_stat = math.sqrt(n - 3) * (_atanh_ieee(r_jk) - _atanh_ieee(r_hm)) / den_z
        p_val = _two_cor_pvalue(z_stat, alternative) if math.isfinite(z_stat) else float("nan")
        cc = _div_ieee(
            0.5 * r_jk * r_hm * (r_jh**2 + r_jm**2 + r_kh**2 + r_km**2)
            + r_jh * r_km
            + r_jm * r_kh
            - (r_jk * r_jh * r_jm + r_jk * r_kh * r_km + r_jh * r_kh * r_hm + r_jm * r_km * r_hm),
            (1.0 - r_jk**2) * (1.0 - r_hm**2),
        )
        l1, u1 = math.tanh(_atanh_ieee(r_jk) - z_x), math.tanh(_atanh_ieee(r_jk) + z_x)
        l2, u2 = math.tanh(_atanh_ieee(r_hm) - z_x), math.tanh(_atanh_ieee(r_hm) + z_x)
        diff_lo, diff_hi = _safe_diff_ci(r_jk, r_hm, l1, u1, l2, u2, cc)
        r1, r2 = r_jk, r_hm
        pair1, pair2 = (0, 1), (2, 3)
        note = "Steiger's (1980) z-test and Zou's (2007) confidence interval for the difference between two non-overlapping correlations."

    ci1 = _corr_fisher_ci(r1, n, alternative, ci_level)
    ci2 = _corr_fisher_ci(r2, n, alternative, ci_level)
    return {
        "rows": [
            {"kind": "pair", "pair": pair1, "n": n, "est": r1, "z": None, "p": None, "lowerCi": ci1[0], "upperCi": ci1[1]},
            {"kind": "pair", "pair": pair2, "n": n, "est": r2, "z": None, "p": None, "lowerCi": ci2[0], "upperCi": ci2[1]},
            {"kind": "diff", "n": None, "est": r1 - r2, "z": z_stat, "p": p_val, "lowerCi": diff_lo, "upperCi": diff_hi},
        ],
        "footnotes": [note],
    }


def atanh_safe(r: float) -> float:
    return math.atanh(max(min(r, 1.0 - 1e-15), -1.0 + 1e-15))


@jasp.analysis("twoCorrelations", options_model=TwoCorrelationsOptions)
def two_correlations(data: jasp.Dataset, opts: TwoCorrelationsOptions) -> jasp.Report:
    """Classical Comparison of Two Correlations (`twoCorrelations`)."""
    report = jasp.Report()

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="term", label="", type="string"),
        jasp.TableColumn(key="n", label="n", type="int"),
        jasp.TableColumn(key="est", label="r", type="number"),
        jasp.TableColumn(key="z", label="z", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.ci:
        ov = f"{100.0 * opts.ci_level:g}% Confidence Interval"
        cols.append(jasp.TableColumn(key="lowerCi", label="Lower", type="number", overtitle=ov))
        cols.append(jasp.TableColumn(key="upperCi", label="Upper", type="number", overtitle=ov))

    if opts.samples == "independent":
        vars_num = [opts.independent_variable_1, opts.independent_variable_2]
        req = [*vars_num, opts.grouping_variable]
        ready = all(bool(x) for x in req) and dataset_has_columns(data, req)
    elif opts.dependent_type == "overlapping":
        vars_num = [opts.common_variable, opts.overlap_variable_1, opts.overlap_variable_2]
        req = list(vars_num)
        ready = all(bool(x) for x in req) and dataset_has_columns(data, req)
    else:
        vars_num = [
            opts.nonoverlap_variable_1,
            opts.nonoverlap_variable_2,
            opts.nonoverlap_variable_3,
            opts.nonoverlap_variable_4,
        ]
        req = list(vars_num)
        ready = all(bool(x) for x in req) and dataset_has_columns(data, req)

    if not ready:
        report.table("outputTable", "Comparison of Two Correlations", columns=cols, rows=[])
        return report

    sub = data.select(req)
    disp_map = {c: display_name(data, c) for c in req}
    _validate_numeric_cols(sub.to_polars(), vars_num, 4, disp_map)

    if opts.samples == "independent":
        res = _two_cor_independent_step(
            sub,
            vars_num[0],
            vars_num[1],
            opts.grouping_variable,
            opts.alternative,
            opts.ci_level,
        )
        plot_specs = [
            (vars_num[0], vars_num[1], opts.grouping_variable),
        ]
    elif opts.dependent_type == "overlapping":
        res = _two_cor_dependent_step(
            sub,
            vars_num,
            True,
            opts.alternative,
            opts.ci_level,
        )
        plot_specs = [
            (vars_num[0], vars_num[1], None),
            (vars_num[0], vars_num[2], None),
        ]
    else:
        res = _two_cor_dependent_step(
            sub,
            vars_num,
            False,
            opts.alternative,
            opts.ci_level,
        )
        plot_specs = [
            (vars_num[0], vars_num[1], None),
            (vars_num[2], vars_num[3], None),
        ]

    rows: list[dict[str, Any]] = []
    for raw_r in res["rows"]:
        if raw_r["kind"] == "group":
            term_lbl = f"Correlation ({disp_map[vars_num[0]]}, {disp_map[vars_num[1]]}): Group {raw_r['level']}"
        elif raw_r["kind"] == "pair":
            pi, pj = raw_r["pair"]
            term_lbl = f"Correlation ({disp_map[vars_num[pi]]}, {disp_map[vars_num[pj]]})"
        else:
            term_lbl = "Difference"
        r_obj: dict[str, Any] = {
            "term": term_lbl,
            "n": raw_r["n"],
            "est": raw_r["est"],
            "z": raw_r["z"],
            "p": raw_r["p"],
        }
        if opts.ci:
            r_obj["lowerCi"] = raw_r["lowerCi"]
            r_obj["upperCi"] = raw_r["upperCi"]
        rows.append(r_obj)

    report.table(
        "outputTable",
        "Comparison of Two Correlations",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(res["footnotes"]),
    )

    if opts.scatter_plot:
        for i, (xv, yv, gv) in enumerate(plot_specs, start=1):
            p_cols = [xv, yv] + ([gv] if gv else [])
            df_p, rids_p, _ = extract_df_with_row_ids(data, p_cols, complete=False)
            x_arr = series_to_numeric(df_p.get_column(xv))
            y_arr = series_to_numeric(df_p.get_column(yv))
            g_ser = df_p.get_column(gv) if gv else None
            g_arr = series_to_factor_labels(g_ser) if g_ser is not None else None
            lvls_g = (
                sorted_levels(g_arr, g_ser)
                if g_arr is not None and g_ser is not None
                else None
            )

            keep_idx = [
                k
                for k in range(len(x_arr))
                if math.isfinite(x_arr[k])
                and math.isfinite(y_arr[k])
                and (g_arr is None or g_arr[k] is not None)
            ]
            x_c = x_arr[keep_idx]
            y_c = y_arr[keep_idx]
            r_c = rids_p[keep_idx]
            g_c = [str(g_arr[k]) for k in keep_idx] if g_arr is not None else None

            chart = build_scatter_plot(
                x_c,
                y_c,
                row_ids=r_c,
                groups=g_c,
                group_order=lvls_g,
                x_label=disp_map[xv],
                y_label=disp_map[yv],
                group_label=disp_map[gv] if gv else "Group",
                add_regression=opts.scatter_plot_regression_line,
                show_ci=opts.scatter_plot_regression_line_ci,
                ci_level=opts.scatter_plot_regression_line_ci_level,
                show_density=opts.scatter_plot_density,
                width=480,
                height=360,
            )
            report.plot(
                f"scatterPlots/scatterPlot{i}",
                f"{disp_map[xv]} and {disp_map[yv]}",
                chart,
                width=480,
                height=360,
            )

    return report


# ── Multiple Correlations (`multipleCorrelations`) ────────────────────────────


def _residualize_pair(
    x: np.ndarray, y: np.ndarray, z_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_z = np.column_stack([np.ones(len(x), dtype=np.float64), z_mat])
    bx, *_ = np.linalg.lstsq(x_z, x, rcond=None)
    by, *_ = np.linalg.lstsq(x_z, y, rcond=None)
    return x - x_z @ bx, y - x_z @ by


def _partial_corr_one(
    x: np.ndarray,
    y: np.ndarray,
    z_mat: np.ndarray,
    method: Literal["pearson", "spearman", "kendall"],
    alternative: Alternative,
) -> tuple[float, float, float, float, float]:
    n = len(x)
    gp = z_mat.shape[1]
    cov_raw = float(np.cov(x, y, ddof=1)[0, 1]) if n >= 2 else float("nan")
    if n <= gp + 2:
        return (float("nan"), float("nan"), cov_raw, float("nan"), float("nan"))
    mat = np.column_stack([x, y, z_mat])
    if method == "pearson":
        rmat = np.corrcoef(mat, rowvar=False)
    elif method == "spearman":
        mr = np.column_stack([stats.rankdata(mat[:, j]) for j in range(mat.shape[1])])
        rmat = np.corrcoef(mr, rowvar=False)
    else:
        k = mat.shape[1]
        rmat = np.eye(k, dtype=np.float64)
        for a in range(k):
            for b in range(a + 1, k):
                tau, _ = stats.kendalltau(mat[:, a], mat[:, b], variant="b")
                if not math.isfinite(tau):
                    return (float("nan"), float("nan"), cov_raw, float("nan"), float("nan"))
                rmat[a, b] = tau
                rmat[b, a] = tau

    if not np.all(np.isfinite(rmat)):
        return (float("nan"), float("nan"), cov_raw, float("nan"), float("nan"))
    try:
        pmat = np.linalg.inv(rmat)
    except np.linalg.LinAlgError:
        pmat = np.linalg.pinv(rmat)
    denom = math.sqrt(max(float(pmat[0, 0] * pmat[1, 1]), 0.0))
    if denom <= 0.0 or not math.isfinite(denom):
        return (float("nan"), float("nan"), cov_raw, float("nan"), float("nan"))
    r_val = max(min(float(-pmat[0, 1] / denom), 1.0), -1.0)

    p_val = float("nan")
    if method in ("pearson", "spearman"):
        df_p = n - 2 - gp
        if df_p > 0:
            if abs(r_val) >= 1.0:
                if alternative == "two-sided":
                    p_val = 0.0
                elif (alternative == "greater" and r_val > 0.0) or (
                    alternative == "less" and r_val < 0.0
                ):
                    p_val = 0.0
                else:
                    p_val = 1.0
            else:
                t_stat = r_val * math.sqrt(df_p / (1.0 - r_val * r_val))
                if alternative == "greater":
                    p_val = float(stats.t.sf(t_stat, df=df_p))
                elif alternative == "less":
                    p_val = float(stats.t.cdf(t_stat, df=df_p))
                else:
                    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_p))
    else:
        n_eff = n - gp
        if n_eff >= 2:
            sd = math.sqrt(2.0 * (2.0 * n_eff + 5.0) / (9.0 * n_eff * (n_eff - 1.0)))
            z_stat = r_val / sd if sd > 0.0 else float("nan")
            if math.isfinite(z_stat):
                if alternative == "greater":
                    p_val = float(stats.norm.sf(z_stat))
                elif alternative == "less":
                    p_val = float(stats.norm.cdf(z_stat))
                else:
                    p_val = float(2.0 * stats.norm.cdf(-abs(z_stat)))

    fish_z = float(math.atanh(r_val)) if abs(r_val) < 1.0 else float("nan")
    se_eff = (
        math.sqrt(1.0 / (n - 3 - gp))
        if (method == "pearson" and n - 3 - gp > 0)
        else float("nan")
    )
    return (r_val, p_val, cov_raw, fish_z, se_eff)


@jasp.step(cache="auto")
def _multivariate_shapiro(mat: np.ndarray) -> tuple[float, float]:
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, p = mat.shape
    if n < 12 or n > 5000 or p < 1:
        return (float("nan"), float("nan"))
    s_mat = np.atleast_2d(np.cov(mat, rowvar=False))
    try:
        evals, evecs = np.linalg.eigh(s_mat)
        if np.any(evals <= 1e-12):
            return (float("nan"), float("nan"))
        s_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        z_mat = (mat - np.mean(mat, axis=0)) @ s_inv_sqrt
    except np.linalg.LinAlgError:
        return (float("nan"), float("nan"))
    ws = [float(stats.shapiro(z_mat[:, j]).statistic) for j in range(p)]
    ln_n = math.log(n)
    mu = -1.5861 - 0.31082 * ln_n - 0.083751 * ln_n**2 + 0.0038915 * ln_n**3
    sd = math.exp(-0.4803 - 0.082676 * ln_n + 0.0030302 * ln_n**2)
    s2 = sd * sd
    sigma2 = math.log((p - 1.0 + math.exp(s2)) / p)
    mu1 = mu + s2 / 2.0 - sigma2 / 2.0
    w_star = float(np.mean(ws))
    p_val = float(
        stats.norm.sf(math.log(max(1.0 - w_star, 1e-12)), loc=mu1, scale=math.sqrt(sigma2))
    )
    return (w_star, p_val)


@jasp.step(cache="auto")
def _royston_test(mat: np.ndarray) -> tuple[float, float]:
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, p = mat.shape
    if n < 4 or n > 2000 or p < 2:
        return (float("nan"), float("nan"))
    z = np.zeros(p, dtype=np.float64)
    for j in range(p):
        col = mat[:, j]
        if float(np.std(col, ddof=1)) <= 0.0:
            return (float("nan"), float("nan"))
        w = float(stats.shapiro(col).statistic)
        if n <= 11:
            g = -2.273 + 0.459 * n
            mu = 0.5440 - 0.39978 * n + 0.025054 * n**2 - 0.0006714 * n**3
            sd_w = math.exp(1.3822 - 0.77857 * n + 0.062767 * n**2 - 0.0020322 * n**3)
            y = -math.log(max(g - math.log(max(1.0 - w, 1e-12)), 1e-12))
        else:
            ln = math.log(n)
            mu = -1.5861 - 0.31082 * ln - 0.083751 * ln**2 + 0.0038915 * ln**3
            sd_w = math.exp(-0.4803 - 0.082676 * ln + 0.0030302 * ln**2)
            y = math.log(max(1.0 - w, 1e-12))
        z[j] = (y - mu) / sd_w

    r_val = stats.norm.ppf(stats.norm.cdf(-z) / 2.0) ** 2
    u = 0.715
    v = 0.21364 + 0.015124 * (math.log(n)) ** 2 - 0.0018034 * (math.log(n)) ** 3
    r_mat = np.abs(np.corrcoef(mat, rowvar=False))
    nc = (r_mat**5) * (1.0 - (u / v) * (1.0 - r_mat) ** u)
    t_off = (float(np.sum(nc)) - p) / (p**2 - p)
    e_val = p / (1.0 + (p - 1.0) * t_off)
    h_stat = e_val * float(np.sum(r_val)) / p
    return (float(h_stat), float(stats.chi2.sf(h_stat, df=e_val)))


@jasp.step(cache="auto")
def _mardia_test(mat: np.ndarray) -> dict[str, float]:
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, p = mat.shape
    if n < 5 or p < 2:
        return {
            "skew_stat": float("nan"),
            "skew_p": float("nan"),
            "kurt_stat": float("nan"),
            "kurt_p": float("nan"),
        }
    s_mat = np.cov(mat, rowvar=False)
    s_inv = np.linalg.pinv(s_mat)
    xc = mat - np.mean(mat, axis=0)
    d_mat = xc @ s_inv @ xc.T
    b1p = float(np.sum(d_mat**3)) / (n**2)
    b2p = float(np.sum(np.diag(d_mat) ** 2)) / n
    df_s = p * (p + 1) * (p + 2) / 6.0
    if n < 20:
        k = ((p + 1) * (n + 1) * (n + 3)) / (n * ((n + 1) * (p + 1) - 6.0))
        chi_s = n * k * b1p / 6.0
    else:
        chi_s = n * b1p / 6.0
    p_s = float(stats.chi2.sf(chi_s, df=df_s))
    z_k = (b2p - p * (p + 2.0)) / math.sqrt(8.0 * p * (p + 2.0) / n)
    p_k = float(2.0 * stats.norm.sf(abs(z_k)))
    return {"skew_stat": chi_s, "skew_p": p_s, "kurt_stat": z_k, "kurt_p": p_k}


@jasp.step(cache="always")
def _energy_normality_test(mat: np.ndarray, b_reps: int = 150) -> tuple[float, float]:
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, d = mat.shape
    if n < 5 or d < 1:
        return (float("nan"), float("nan"))
    s_mat = np.cov(mat, rowvar=False)
    evals, evecs = np.linalg.eigh(np.atleast_2d(s_mat))
    if np.any(evals <= 1e-10):
        return (float("nan"), float("nan"))
    inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
    z = (mat - np.mean(mat, axis=0)) @ inv_sqrt
    rng = np.random.default_rng(1)

    def _stat(z_arr: np.ndarray) -> float:
        d1 = z_arr[:, None, :] - z_arr[None, :, :]
        t1 = float(np.mean(np.sqrt(np.sum(d1**2, axis=2))))
        rz = rng.normal(size=z_arr.shape)
        d2 = z_arr[:, None, :] - rz[None, :, :]
        t2 = float(np.mean(np.sqrt(np.sum(d2**2, axis=2))))
        return float(n) * (2.0 * t2 - t1)

    obs = _stat(z)
    ge_count = 0
    for _ in range(b_reps):
        jasp.check_cancelled()
        if _stat(rng.normal(size=(n, d))) >= obs:
            ge_count += 1
    return (float(obs), float((1.0 + ge_count) / (b_reps + 1.0)))


def _cor_pair_core(
    x: np.ndarray,
    y: np.ndarray,
    z_mat: np.ndarray | None,
    rids: np.ndarray,
    methods: tuple[str, ...],
    alternative: Alternative,
) -> dict[str, Any]:
    if z_mat is None:
        ok = np.isfinite(x) & np.isfinite(y)
        xv, yv, zv = x[ok], y[ok], None
    else:
        ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(z_mat), axis=1)
        xv, yv, zv = x[ok], y[ok], z_mat[ok, :]
    rv = rids[ok]
    n = len(xv)
    valid_pair = n >= 3 and float(np.std(xv, ddof=1)) > 0.0 and float(np.std(yv, ddof=1)) > 0.0
    pair_cov = float(np.cov(xv, yv, ddof=1)[0, 1]) if valid_pair else float("nan")

    m_res: dict[str, dict[str, float]] = {}
    for m in methods:
        jasp.check_cancelled()
        r_val = float("nan")
        p_val = float("nan")
        cov_val = pair_cov
        fish_z = float("nan")
        se_eff = float("nan")
        if valid_pair:
            if zv is None:
                if m == "pearson":
                    res_p = stats.pearsonr(xv, yv, alternative=alternative)
                    r_val, p_val = float(res_p.statistic), float(res_p.pvalue)
                elif m == "spearman":
                    res_s = stats.spearmanr(xv, yv)
                    r_val = float(res_s.statistic)
                    has_ties = len(np.unique(xv)) < n or len(np.unique(yv)) < n
                    p_val = _spearman_p_value(r_val, n, alternative=alternative, has_ties=has_ties)
                else:
                    res_k = stats.kendalltau(xv, yv, variant="b", alternative=alternative)
                    r_val, p_val = float(res_k.statistic), float(res_k.pvalue)
                if math.isfinite(r_val) and abs(r_val) < 1.0:
                    fish_z = float(math.atanh(r_val))
                se_eff = _one_cor_effect_size_se(r_val, n, m)
            else:
                r_val, p_val, cov_val, fish_z, se_eff = _partial_corr_one(
                    xv, yv, zv, m, alternative  # type: ignore[arg-type]
                )
        m_res[m] = {
            "r": r_val,
            "p": p_val,
            "vsmpr": vovk_sellke_mpr(p_val),
            "cov": cov_val,
            "effect_size": fish_z,
            "se_effect_size": se_eff,
        }

    px, py = _residualize_pair(xv, yv, zv) if (zv is not None and n >= 3) else (xv, yv)
    return {
        "n": int(n),
        "cov": pair_cov,
        "x": xv,
        "y": yv,
        "Z": zv,
        "plot_x": px,
        "plot_y": py,
        "row_ids": rv,
        "methods": m_res,
    }


@jasp.step(cache="auto")
def _mc_pair_data_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    p_vars: tuple[str, ...],
    listwise_vars: tuple[str, ...] | None,
) -> dict[str, Any]:
    df_sub = sub.to_polars()
    base_ids = sub.base_row_ids()
    if base_ids is not None and len(base_ids) == df_sub.height:
        rids = np.asarray(base_ids, dtype=np.int64)
    else:
        rids = np.arange(df_sub.height, dtype=np.int64)

    cols_keep = list(
        dict.fromkeys([v1, v2, *p_vars, *(listwise_vars or ())])
    )
    arr_map: dict[str, np.ndarray] = {
        c: series_to_numeric(df_sub.get_column(c)) for c in cols_keep
    }

    if listwise_vars is not None:
        all_ok = np.ones(len(rids), dtype=bool)
        for c in listwise_vars:
            all_ok &= np.isfinite(arr_map[c])
        arr_map = {c: v[all_ok] for c, v in arr_map.items()}
        rids = rids[all_ok]
    elif p_vars:
        p_ok = np.ones(len(rids), dtype=bool)
        for c in p_vars:
            p_ok &= np.isfinite(arr_map[c])
        arr_map = {c: v[p_ok] for c, v in arr_map.items()}
        rids = rids[p_ok]

    x = arr_map[v1]
    y = arr_map[v2]
    z_mat = np.column_stack([arr_map[c] for c in p_vars]) if p_vars else None
    if z_mat is None:
        ok = np.isfinite(x) & np.isfinite(y)
        xv, yv, zv = x[ok], y[ok], None
    else:
        ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(z_mat), axis=1)
        xv, yv, zv = x[ok], y[ok], z_mat[ok, :]
    rv = rids[ok]
    n = len(xv)
    valid_pair = n >= 3 and float(np.std(xv, ddof=1)) > 0.0 and float(np.std(yv, ddof=1)) > 0.0
    pair_cov = float(np.cov(xv, yv, ddof=1)[0, 1]) if valid_pair else float("nan")
    px, py = _residualize_pair(xv, yv, zv) if (zv is not None and n >= 3) else (xv, yv)
    return {
        "n": int(n),
        "cov": pair_cov,
        "valid_pair": valid_pair,
        "x": xv,
        "y": yv,
        "Z": zv,
        "plot_x": px,
        "plot_y": py,
        "row_ids": rv,
    }


@jasp.step(cache="auto")
def _mc_pair_method_step(
    pair_data: dict[str, Any],
    method: str,
    alternative: Alternative,
) -> dict[str, float]:
    xv: np.ndarray = pair_data["x"]
    yv: np.ndarray = pair_data["y"]
    zv: np.ndarray | None = pair_data["Z"]
    n = int(pair_data["n"])
    valid_pair = bool(pair_data["valid_pair"])
    r_val = float("nan")
    p_val = float("nan")
    cov_val = float(pair_data["cov"])
    fish_z = float("nan")
    se_eff = float("nan")
    if valid_pair:
        if zv is None:
            if method == "pearson":
                res_p = stats.pearsonr(xv, yv, alternative=alternative)
                r_val, p_val = float(res_p.statistic), float(res_p.pvalue)
            elif method == "spearman":
                res_s = stats.spearmanr(xv, yv)
                r_val = float(res_s.statistic)
                has_ties = len(np.unique(xv)) < n or len(np.unique(yv)) < n
                p_val = _spearman_p_value(r_val, n, alternative=alternative, has_ties=has_ties)
            else:
                res_k = stats.kendalltau(xv, yv, variant="b", alternative=alternative)
                r_val, p_val = float(res_k.statistic), float(res_k.pvalue)
            if math.isfinite(r_val) and abs(r_val) < 1.0:
                fish_z = float(math.atanh(r_val))
            se_eff = _one_cor_effect_size_se(r_val, n, method)
        else:
            r_val, p_val, cov_val, fish_z, se_eff = _partial_corr_one(
                xv, yv, zv, method, alternative  # type: ignore[arg-type]
            )
    return {
        "r": r_val,
        "p": p_val,
        "vsmpr": vovk_sellke_mpr(p_val),
        "cov": cov_val,
        "effect_size": fish_z,
        "se_effect_size": se_eff,
    }


def _stat_cor_vec(x: np.ndarray, y: np.ndarray, z_mat: np.ndarray | None, method: str) -> float:
    if len(x) < 3 or float(np.std(x, ddof=1)) <= 0.0 or float(np.std(y, ddof=1)) <= 0.0:
        return float("nan")
    if z_mat is not None:
        return _partial_corr_one(x, y, z_mat, method, "two-sided")[0]  # type: ignore[arg-type]
    if method == "pearson":
        return float(np.corrcoef(x, y)[0, 1])
    if method == "spearman":
        return float(stats.spearmanr(x, y).statistic)
    return float(stats.kendalltau(x, y, variant="b").statistic)


@jasp.step(cache="always")
def _mc_pair_boot_draws_step(
    pair_data: dict[str, Any],
    method: str,
    boot_samples: int,
    seed: int = 1,
) -> np.ndarray:
    n = int(pair_data["n"])
    if n < 4:
        return np.empty(0, dtype=np.float64)
    x: np.ndarray = pair_data["x"]
    y: np.ndarray = pair_data["y"]
    z_mat: np.ndarray | None = pair_data["Z"]
    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(boot_samples, dtype=np.float64)
    for b in range(boot_samples):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        zb = z_mat[idx, :] if z_mat is not None else None
        boot_vals[b] = _stat_cor_vec(x[idx], y[idx], zb, method)
    return boot_vals


@jasp.step(cache="auto")
def _mc_pair_analytic_ci_step(
    pair_data: dict[str, Any],
    method_res: dict[str, float],
    has_partial: bool,
    method: str,
    ci_level: float,
    alternative: Alternative,
) -> tuple[float, float]:
    if has_partial:
        return (float("nan"), float("nan"))
    return _correlation_ci(
        method_res["r"],
        int(pair_data["n"]),
        x=pair_data["x"],
        y=pair_data["y"],
        method=method,  # type: ignore[arg-type]
        ci_level=ci_level,
        alternative=alternative,
    )


def _correlation_matrix_grid(
    columns: list[np.ndarray],
    var_labels: list[str],
    *,
    show_density: bool = True,
    stat_mat: np.ndarray | None = None,
    stat_prefix: str = "r",
    cell_size: int = 145,
) -> alt.VConcatChart | None:
    p = len(columns)
    if p < 2:
        return None
    max_p = min(p, 6)
    labels = [jg.decode_label(lbl) for lbl in var_labels[:max_p]]
    vrows: list[alt.HConcatChart] = []
    for i in range(max_p):
        hcells: list[alt.Chart | alt.LayerChart] = []
        for j in range(max_p):
            if i == j:
                vals = np.asarray(columns[i], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if show_density and len(vals) >= 3 and float(np.ptp(vals)) > 0.0:
                    hcells.append(
                        jg.histogram(
                            vals,
                            show_density_curve=True,
                            x_label=labels[i] if i == max_p - 1 else "",
                            y_label="Density" if j == 0 else "",
                            width=cell_size,
                            height=cell_size,
                        )
                    )
                else:
                    hcells.append(
                        alt.Chart(pl.DataFrame([{"lbl": labels[i]}]))
                        .mark_text(fontSize=11, fontWeight="bold")
                        .encode(text="lbl:N")
                        .properties(width=cell_size, height=cell_size)
                    )
            elif i > j:
                xv = np.asarray(columns[j], dtype=np.float64)
                yv = np.asarray(columns[i], dtype=np.float64)
                ok = np.isfinite(xv) & np.isfinite(yv)
                xc, yc = xv[ok], yv[ok]
                if len(xc) < 3:
                    hcells.append(
                        alt.Chart(pl.DataFrame([{"lbl": "n < 3"}]))
                        .mark_text(fontSize=10)
                        .encode(text="lbl:N")
                        .properties(width=cell_size, height=cell_size)
                    )
                else:
                    ax_x = labels[j] if i == max_p - 1 else ""
                    ax_y = labels[i] if j == 0 else ""
                    pt_df = pl.DataFrame({"x": xc.tolist(), "y": yc.tolist()})
                    x_e = alt.X("x:Q", title=ax_x, scale=alt.Scale(zero=False))
                    y_e = alt.Y("y:Q", title=ax_y, scale=alt.Scale(zero=False))
                    sub_layers: list[alt.Chart] = [
                        alt.Chart(pt_df).mark_circle(size=22, opacity=0.6).encode(x=x_e, y=y_e)
                    ]
                    if float(np.ptp(xc)) > 0.0:
                        slope, inter = np.polyfit(xc, yc, 1)
                        gx = [float(xc.min()), float(xc.max())]
                        gy = [float(inter + slope * gx[0]), float(inter + slope * gx[1])]
                        sub_layers.append(
                            alt.Chart(pl.DataFrame({"x": gx, "y": gy}))
                            .mark_line(strokeWidth=1.5)
                            .encode(x=x_e, y=y_e)
                        )
                    hcells.append(alt.layer(*sub_layers).properties(width=cell_size, height=cell_size))
            else:
                val = float(stat_mat[i, j]) if stat_mat is not None else float("nan")
                txt = f"{stat_prefix} = {val:.3f}" if math.isfinite(val) else "NA"
                hcells.append(
                    alt.Chart(pl.DataFrame([{"lbl": txt}]))
                    .mark_text(fontSize=11)
                    .encode(text="lbl:N")
                    .properties(width=cell_size, height=cell_size)
                )
        vrows.append(alt.hconcat(*hcells))
    return alt.vconcat(*vrows).resolve_scale(x="independent", y="independent")


@jasp.analysis(
    "multipleCorrelations", options_model=MultipleCorrelationsOptions
)
def multiple_correlations(
    data: jasp.Dataset, opts: MultipleCorrelationsOptions
) -> jasp.Report:
    """Classical Multiple Correlations Matrix & Pairwise Tests (`multipleCorrelations`)."""
    report = jasp.Report()
    vars_list = list(dict.fromkeys(v for v in opts.variables if v))
    p_vars = [
        v for v in dict.fromkeys(opts.partial_out_variables) if v and v not in vars_list
    ]
    all_cols = [*vars_list, *p_vars]

    if len(vars_list) < 2 or not dataset_has_columns(data, all_cols):
        return report

    methods: list[str] = []
    if opts.pearson:
        methods.append("pearson")
    if opts.spearman:
        methods.append("spearman")
    if opts.kendalls_tau_b:
        methods.append("kendall")
    if not methods:
        report.callout(
            "noMethod",
            "Please select at least one correlation coefficient (Pearson, Spearman, or Kendall).",
            level="info",
        )
        return report

    sub = data.select(all_cols)
    disp_map = display_name_map(data, all_cols)
    disp_vars = [disp_map[v] for v in vars_list]
    disp_pvars = [disp_map[v] for v in p_vars]
    has_partial = len(p_vars) > 0
    p_vars_t = tuple(p_vars)
    listwise_vars_t = tuple(sorted(set(all_cols))) if opts.na_action == "listwise" else None

    pairs: dict[str, Any] = {}
    ci_res: dict[str, dict[str, tuple[float, float]]] | None = {} if opts.ci else None
    for i in range(len(vars_list) - 1):
        for j in range(i + 1, len(vars_list)):
            vi, vj = vars_list[i], vars_list[j]
            key = f"{i}:{j}"
            pair_sub = (
                sub
                if listwise_vars_t is not None
                else data.select(list(dict.fromkeys([vi, vj, *p_vars])))
            )
            pdata = _mc_pair_data_step(pair_sub, vi, vj, p_vars_t, listwise_vars_t)
            m_res: dict[str, dict[str, float]] = {}
            if ci_res is not None:
                ci_res[key] = {}
            for m in methods:
                mr = _mc_pair_method_step(pdata, m, opts.alternative)
                m_res[m] = mr
                if ci_res is not None:
                    if opts.ci_bootstrap and int(pdata["n"]) >= 4:
                        draws = _mc_pair_boot_draws_step(
                            pdata, m, opts.ci_bootstrap_samples, 1
                        )
                        ci_res[key][m] = _percentile_ci(
                            draws, opts.alternative, opts.ci_level
                        )
                    else:
                        ci_res[key][m] = _mc_pair_analytic_ci_step(
                            pdata,
                            mr,
                            has_partial,
                            m,
                            opts.ci_level,
                            opts.alternative,
                        )
            pairs[key] = {**pdata, "methods": m_res}

    need_raw_cols = (
        opts.means_and_sd
        or opts.cross_products
        or opts.assumption_check_multivariate_shapiro
        or opts.assumption_check_multivariate_royston
        or opts.assumption_check_multivariate_mardia
        or opts.assumption_check_multivariate_energy
        or (opts.scatter_plot and not (len(vars_list) == 2 or opts.pairwise_display))
    )
    raw_cols_map: dict[str, np.ndarray] = {}
    if need_raw_cols:
        df_all = sub.to_polars()
        raw_cols_map = {c: series_to_numeric(df_all.get_column(c)) for c in all_cols}
        if opts.na_action == "listwise":
            all_ok = np.ones(df_all.height, dtype=bool)
            for c in all_cols:
                all_ok &= np.isfinite(raw_cols_map[c])
            raw_cols_map = {c: v[all_ok] for c, v in raw_cols_map.items()}
        elif p_vars:
            p_ok = np.ones(df_all.height, dtype=bool)
            for c in p_vars:
                p_ok &= np.isfinite(raw_cols_map[c])
            raw_cols_map = {c: v[p_ok] for c, v in raw_cols_map.items()}
    core: dict[str, Any] = {
        "pairs": pairs,
        "cols": {c: raw_cols_map[c] for c in vars_list} if raw_cols_map else {},
        "raw_cols": raw_cols_map,
    }

    method_lbls = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}
    r_sym = {"pearson": "r", "spearman": "rho", "kendall": "tau B"}
    r_title = {"pearson": "Pearson's r", "spearman": "Spearman's rho", "kendall": "Kendall's tau B"}
    p_len = len(vars_list)
    ci_pct = f"{opts.ci_level * 100:g}"
    tbl_title = (
        f"Partial Correlations (conditioning on {', '.join(disp_pvars)})"
        if has_partial
        else (f"{method_lbls[methods[0]]}'s Correlations" if len(methods) == 1 else "Correlation Table")
    )

    fns: list[str] = []
    if opts.alternative == "greater":
        fns.append("All tests one-tailed, for positive correlation.")
    elif opts.alternative == "less":
        fns.append("All tests one-tailed, for negative correlation.")
    if opts.significance_flagged:
        tail_sfx = ", one-tailed" if opts.alternative in ("greater", "less") else ""
        fns.append(f"* p < .05, ** p < .01, *** p < .001{tail_sfx}")
    if has_partial:
        fns.append(f"Conditioned on variables: {', '.join(disp_pvars)}.")
    if has_partial and (opts.spearman or opts.kendalls_tau_b) and opts.effect_size:
        fns.append(
            "Standard error of effect size (Fisher's z) is currently unavailable for non-parametric partial correlations."
        )
    if has_partial and opts.ci and not opts.ci_bootstrap:
        fns.append(
            "Analytic confidence intervals for partial correlations are not yet available, but can be obtained using bootstrapping instead."
        )
    if opts.ci and opts.ci_bootstrap:
        fns.append(
            f"Confidence intervals are percentile bootstrap intervals based on {opts.ci_bootstrap_samples} replicates."
        )
    if opts.vovk_sellke:
        fns.append(
            "Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H\u2081 over H\u2080 equals 1/(-e p log(p)) for p \u2264 .37 (Sellke, Bayarri, & Berger, 2001)."
        )

    fn_objs = make_footnotes(fns)

    if opts.pairwise_display:
        cols: list[dict[str, Any]] = [
            {"key": "variable1", "label": "Variable", "type": "string"},
            {"key": "separator", "label": "", "type": "string"},
            {"key": "variable2", "label": "Variable", "type": "string"},
        ]
        if opts.sample_size:
            cols.append({"key": "sample.size", "label": "n", "type": "int"})
        for m in methods:
            over_m = method_lbls[m] if len(methods) > 1 else None
            c_est: dict[str, Any] = {"key": f"{m}_estimate", "label": r_title[m], "type": "number"}
            if over_m:
                c_est["overtitle"] = over_m
            cols.append(c_est)
            if opts.significance_report:
                c_p: dict[str, Any] = {"key": f"{m}_p.value", "label": "p", "type": "pvalue"}
                if over_m:
                    c_p["overtitle"] = over_m
                cols.append(c_p)
            if opts.vovk_sellke:
                c_vs: dict[str, Any] = {"key": f"{m}_vsmpr", "label": "VS-MPR", "type": "number"}
                if over_m:
                    c_vs["overtitle"] = over_m
                cols.append(c_vs)
            if opts.ci:
                c_lo: dict[str, Any] = {"key": f"{m}_lower.ci", "label": f"Lower {ci_pct}% CI", "type": "number"}
                c_hi: dict[str, Any] = {"key": f"{m}_upper.ci", "label": f"Upper {ci_pct}% CI", "type": "number"}
                if over_m:
                    c_lo["overtitle"] = over_m
                    c_hi["overtitle"] = over_m
                cols.extend([c_lo, c_hi])
            if opts.effect_size:
                c_es: dict[str, Any] = {"key": f"{m}_effectSize", "label": "Effect size (Fisher's z)", "type": "number"}
                c_se: dict[str, Any] = {"key": f"{m}_seEffectSize", "label": "SE Effect size", "type": "number"}
                if over_m:
                    c_es["overtitle"] = over_m
                    c_se["overtitle"] = over_m
                cols.extend([c_es, c_se])
        if opts.covariance:
            cols.append({"key": "covariance", "label": "Covariance", "type": "number"})

        rows: list[dict[str, Any]] = []
        row_idx = 0
        for i in range(p_len - 1):
            for j in range(i + 1, p_len):
                key = f"{i}:{j}"
                rec = pairs[key]
                row: dict[str, Any] = {
                    "variable1": disp_vars[i],
                    "separator": "-",
                    "variable2": disp_vars[j],
                }
                if opts.sample_size:
                    row["sample.size"] = rec["n"]
                for m in methods:
                    mr = rec["methods"][m]
                    est_key = f"{m}_estimate"
                    row[est_key] = mr["r"]
                    if opts.significance_report:
                        row[f"{m}_p.value"] = mr["p"]
                    if opts.vovk_sellke:
                        row[f"{m}_vsmpr"] = mr["vsmpr"]
                    if opts.ci and ci_res is not None:
                        lo, hi = ci_res[key][m]
                        row[f"{m}_lower.ci"] = None if has_partial and not opts.ci_bootstrap else lo
                        row[f"{m}_upper.ci"] = None if has_partial and not opts.ci_bootstrap else hi
                    if opts.effect_size:
                        row[f"{m}_effectSize"] = mr["effect_size"] if math.isfinite(mr["effect_size"]) else None
                        row[f"{m}_seEffectSize"] = mr["se_effect_size"] if math.isfinite(mr["se_effect_size"]) else None
                if opts.covariance:
                    row["covariance"] = rec["cov"]
                rows.append(row)
                row_idx += 1
        report.table("mainTable", tbl_title, columns=cols, rows=rows, footnotes=fn_objs)
    else:
        cols = [{"key": "var1", "label": "Variable", "type": "string"}]
        for j in range(p_len):
            vj_key = f"v{j + 1}"
            over_j = disp_vars[j]
            if opts.sample_size:
                cols.append({"key": f"{vj_key}_sample.size", "label": "n", "type": "int", "overtitle": over_j})
            for m in methods:
                cols.append({"key": f"{vj_key}_{m}_estimate", "label": r_title[m], "type": "number", "overtitle": over_j})
                if opts.significance_report:
                    cols.append({"key": f"{vj_key}_{m}_p.value", "label": "p", "type": "pvalue", "overtitle": over_j})
                if opts.vovk_sellke:
                    cols.append({"key": f"{vj_key}_{m}_vsmpr", "label": "VS-MPR", "type": "number", "overtitle": over_j})
                if opts.ci:
                    cols.append({"key": f"{vj_key}_{m}_lower.ci", "label": f"Lower {ci_pct}% CI", "type": "number", "overtitle": over_j})
                    cols.append({"key": f"{vj_key}_{m}_upper.ci", "label": f"Upper {ci_pct}% CI", "type": "number", "overtitle": over_j})
                if opts.effect_size:
                    cols.append({"key": f"{vj_key}_{m}_effectSize", "label": "Effect size (Fisher's z)", "type": "number", "overtitle": over_j})
                    cols.append({"key": f"{vj_key}_{m}_seEffectSize", "label": "SE Effect size", "type": "number", "overtitle": over_j})
            if opts.covariance:
                cols.append({"key": f"{vj_key}_covariance", "label": "Covariance", "type": "number", "overtitle": over_j})

        rows = []
        for i in range(p_len):
            row = {"var1": disp_vars[i]}
            for j in range(p_len):
                vj_key = f"v{j + 1}"
                if j >= i:
                    dash = "\u2014" if j == i else None
                    if opts.sample_size:
                        row[f"{vj_key}_sample.size"] = dash
                    for m in methods:
                        row[f"{vj_key}_{m}_estimate"] = dash
                        if opts.significance_report:
                            row[f"{vj_key}_{m}_p.value"] = dash
                        if opts.vovk_sellke:
                            row[f"{vj_key}_{m}_vsmpr"] = dash
                        if opts.ci:
                            row[f"{vj_key}_{m}_lower.ci"] = dash
                            row[f"{vj_key}_{m}_upper.ci"] = dash
                        if opts.effect_size:
                            row[f"{vj_key}_{m}_effectSize"] = dash
                            row[f"{vj_key}_{m}_seEffectSize"] = dash
                    if opts.covariance:
                        row[f"{vj_key}_covariance"] = dash
                else:
                    key = f"{j}:{i}"
                    rec = pairs[key]
                    if opts.sample_size:
                        row[f"{vj_key}_sample.size"] = rec["n"]
                    for m in methods:
                        mr = rec["methods"][m]
                        est_key = f"{vj_key}_{m}_estimate"
                        row[est_key] = mr["r"]
                        if opts.significance_report:
                            row[f"{vj_key}_{m}_p.value"] = mr["p"]
                        if opts.vovk_sellke:
                            row[f"{vj_key}_{m}_vsmpr"] = mr["vsmpr"]
                        if opts.ci and ci_res is not None:
                            lo, hi = ci_res[key][m]
                            row[f"{vj_key}_{m}_lower.ci"] = None if has_partial and not opts.ci_bootstrap else lo
                            row[f"{vj_key}_{m}_upper.ci"] = None if has_partial and not opts.ci_bootstrap else hi
                        if opts.effect_size:
                            row[f"{vj_key}_{m}_effectSize"] = mr["effect_size"] if math.isfinite(mr["effect_size"]) else None
                            row[f"{vj_key}_{m}_seEffectSize"] = mr["se_effect_size"] if math.isfinite(mr["se_effect_size"]) else None
                    if opts.covariance:
                        row[f"{vj_key}_covariance"] = rec["cov"]
            rows.append(row)
        report.table("mainTable", tbl_title, columns=cols, rows=rows, footnotes=fn_objs)

    if opts.means_and_sd:
        d_rows: list[dict[str, Any]] = []
        for col in all_cols:
            vals = core["raw_cols"][col]
            vals = vals[np.isfinite(vals)]
            n_c = len(vals)
            mn = float(np.mean(vals)) if n_c > 0 else float("nan")
            sd = float(np.std(vals, ddof=1)) if n_c > 1 else float("nan")
            se = sd / math.sqrt(n_c) if n_c > 1 and math.isfinite(sd) else float("nan")
            d_rows.append({"var": disp_map[col], "N": n_c, "mean": mn, "SD": sd, "SE": se})
        report.table(
            "descriptivesTable",
            "Descriptives",
            columns=[
                {"key": "var", "label": "Variable", "type": "string"},
                {"key": "N", "label": "N", "type": "int"},
                {"key": "mean", "label": "Mean", "type": "number"},
                {"key": "SD", "label": "SD", "type": "number"},
                {"key": "SE", "label": "SE", "type": "number"},
            ],
            rows=d_rows,
        )

    if opts.cross_products:
        cp_rows: list[dict[str, Any]] = []
        for i in range(p_len):
            for j in range(i, p_len):
                xv = core["raw_cols"][vars_list[i]]
                yv = core["raw_cols"][vars_list[j]]
                ok = np.isfinite(xv) & np.isfinite(yv)
                xc, yc = xv[ok], yv[ok]
                n_ij = len(xc)
                cp_val = float(np.sum((xc - np.mean(xc)) * (yc - np.mean(yc)))) if n_ij > 0 else float("nan")
                cv_val = cp_val / (n_ij - 1) if n_ij > 1 else float("nan")
                cp_rows.append(
                    {
                        "variable1": disp_vars[i],
                        "variable2": disp_vars[j],
                        "n": n_ij,
                        "ss_cp": cp_val,
                        "cov": cv_val,
                    }
                )
        report.table(
            "crossProductsTable",
            "Cross-Product Deviations and Covariances",
            columns=[
                {"key": "variable1", "label": "Variable 1", "type": "string"},
                {"key": "variable2", "label": "Variable 2", "type": "string"},
                {"key": "n", "label": "n", "type": "int"},
                {"key": "ss_cp", "label": "Cross-products", "type": "number"},
                {"key": "cov", "label": "Covariance", "type": "number"},
            ],
            rows=cp_rows,
        )

    if any(
        (
            opts.assumption_check_multivariate_shapiro,
            opts.assumption_check_multivariate_royston,
            opts.assumption_check_multivariate_mardia,
            opts.assumption_check_multivariate_energy,
        )
    ):
        mv_raw = np.column_stack([core["cols"][v] for v in vars_list])
        mv_cols: list[dict[str, Any]] = []
        mv_rows: list[dict[str, Any]] = []
        if has_partial and opts.assumption_check_multivariate_shapiro:
            mv_cols.append({"key": "vars", "label": "Variables", "type": "string"})
            all_mat = np.column_stack([core["raw_cols"][c] for c in all_cols])
            ok_all = np.all(np.isfinite(all_mat), axis=1)
            y_all_ok = np.column_stack([core["raw_cols"][c][ok_all] for c in vars_list])
            z_all_ok = np.column_stack([core["raw_cols"][c][ok_all] for c in p_vars])
            all_ok_mat = np.column_stack([y_all_ok, z_all_ok])
            if z_all_ok.shape[0] > z_all_ok.shape[1] + 1:
                x_z = np.column_stack([np.ones(z_all_ok.shape[0], dtype=np.float64), z_all_ok])
                beta_r, *_ = np.linalg.lstsq(x_z, y_all_ok, rcond=None)
                resids_mat = y_all_ok - x_z @ beta_r
            else:
                resids_mat = np.empty((0, len(vars_list)), dtype=np.float64)

            for grp_name, sub_mat in (
                ("All", all_ok_mat),
                ("Conditioned", y_all_ok),
                ("Conditioning", z_all_ok),
                ("Residuals", resids_mat),
            ):
                w, pv = _multivariate_shapiro(sub_mat)
                mv_rows.append({"vars": grp_name, "test": "Shapiro-Wilk", "statistic": w, "p": pv})
        elif opts.assumption_check_multivariate_shapiro:
            w, pv = _multivariate_shapiro(mv_raw)
            mv_rows.append({"test": "Shapiro-Wilk", "statistic": w, "p": pv})

        def _append_extra_mv(test_name: str, stat_v: float, p_v: float) -> None:
            r_mv: dict[str, Any] = {"test": test_name, "statistic": stat_v, "p": p_v}
            if mv_cols:
                r_mv["vars"] = "Conditioned"
            mv_rows.append(r_mv)

        if opts.assumption_check_multivariate_royston:
            h, pv = _royston_test(mv_raw)
            _append_extra_mv("Royston", h, pv)
        if opts.assumption_check_multivariate_mardia:
            mt = _mardia_test(mv_raw)
            _append_extra_mv("Mardia Skewness", mt["skew_stat"], mt["skew_p"])
            _append_extra_mv("Mardia Kurtosis", mt["kurt_stat"], mt["kurt_p"])
        if opts.assumption_check_multivariate_energy:
            es, pv = _energy_normality_test(mv_raw)
            _append_extra_mv("Energy", es, pv)
        mv_cols.extend(
            [
                {"key": "test", "label": "Test", "type": "string"},
                {"key": "statistic", "label": "Statistic", "type": "number"},
                {"key": "p", "label": "p", "type": "pvalue"},
            ]
        )
        report.table(
            "multivariateAssumptionsTable",
            "Multivariate Normality Tests",
            columns=mv_cols,
            rows=mv_rows,
        )

    if any(
        (
            opts.assumption_check_pairwise_shapiro,
            opts.assumption_check_pairwise_royston,
            opts.assumption_check_pairwise_mardia,
            opts.assumption_check_pairwise_energy,
        )
    ):
        pw_rows: list[dict[str, Any]] = []
        for i in range(p_len - 1):
            for j in range(i + 1, p_len):
                rec = pairs[f"{i}:{j}"]
                pm = np.column_stack([rec["x"], rec["y"]])
                pair_lbl = f"{disp_vars[i]} - {disp_vars[j]}"
                if opts.assumption_check_pairwise_shapiro:
                    w, pv = _multivariate_shapiro(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Shapiro-Wilk", "statistic": w, "p": pv})
                if opts.assumption_check_pairwise_royston:
                    h, pv = _royston_test(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Royston", "statistic": h, "p": pv})
                if opts.assumption_check_pairwise_mardia:
                    mt = _mardia_test(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Mardia Skewness", "statistic": mt["skew_stat"], "p": mt["skew_p"]})
                    pw_rows.append({"pair": pair_lbl, "test": "Mardia Kurtosis", "statistic": mt["kurt_stat"], "p": mt["kurt_p"]})
                if opts.assumption_check_pairwise_energy:
                    es, pv = _energy_normality_test(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Energy", "statistic": es, "p": pv})
        report.table(
            "pairwiseAssumptionsTable",
            "Pairwise Normality Tests",
            columns=[
                {"key": "pair", "label": "Variable Pair", "type": "string"},
                {"key": "test", "label": "Test", "type": "string"},
                {"key": "statistic", "label": "Statistic", "type": "number"},
                {"key": "p", "label": "p", "type": "pvalue"},
            ],
            rows=pw_rows,
        )

    if opts.scatter_plot:
        pw_w = max(opts.plot_width, 300)
        pw_h = max(opts.plot_height, 240)
        if p_len == 2 or opts.pairwise_display:
            for i in range(p_len - 1):
                for j in range(i + 1, p_len):
                    key = f"{i}:{j}"
                    rec = pairs[key]
                    px, py, rids_p = rec["plot_x"], rec["plot_y"], rec["row_ids"]
                    if len(px) < 1:
                        continue
                    stat_txt: str | None = None
                    if opts.scatter_plot_statistic:
                        parts: list[str] = []
                        for m in methods:
                            rv = rec["methods"][m]["r"]
                            if math.isfinite(rv):
                                s_str = f"{r_sym[m]} = {rv:.3f}"
                                if opts.ci and ci_res is not None:
                                    lo, hi = ci_res[key][m]
                                    if math.isfinite(lo) and math.isfinite(hi):
                                        s_str += f" ({ci_pct}% CI [{lo:.3f}, {hi:.3f}])"
                                parts.append(s_str)
                        stat_txt = ", ".join(parts) if parts else None

                    xlbl = f"{disp_vars[i]} (Residuals)" if has_partial else disp_vars[i]
                    ylbl = f"{disp_vars[j]} (Residuals)" if has_partial else disp_vars[j]
                    sp = build_scatter_plot(
                        px,
                        py,
                        row_ids=rids_p,
                        x_label=xlbl,
                        y_label=ylbl,
                        add_regression=True,
                        show_ci=opts.scatter_plot_ci,
                        ci_level=opts.scatter_plot_ci_level,
                        show_pi=opts.scatter_plot_prediction_interval,
                        pi_level=opts.scatter_plot_prediction_interval_level,
                        show_density=opts.scatter_plot_density,
                        stat_text=stat_txt,
                        width=pw_w,
                        height=pw_h,
                    )
                    pid = "scatterPlot" if p_len == 2 else f"scatterPlot_{i}_{j}"
                    report.plot(pid, f"{disp_vars[i]} vs {disp_vars[j]}", sp, width=pw_w, height=pw_h)
        else:
            m_first = methods[0]
            smat = np.eye(p_len, dtype=np.float64)
            for i in range(p_len - 1):
                for j in range(i + 1, p_len):
                    r_ij = pairs[f"{i}:{j}"]["methods"][m_first]["r"]
                    smat[i, j] = r_ij
                    smat[j, i] = r_ij
            grid_sp = _correlation_matrix_grid(
                [core["cols"][v] for v in vars_list],
                disp_vars,
                show_density=opts.scatter_plot_density,
                stat_mat=smat,
                stat_prefix=r_sym[m_first],
            )
            if grid_sp is not None:
                report.plot("scatterPlot", "Correlation Matrix Plot", grid_sp, width=max(pw_w, 480), height=440)

    if opts.heatmap_plot:
        pw_w = max(opts.plot_width, 320)
        pw_h = max(opts.plot_height, 300)
        for m in methods:
            cmat = np.eye(p_len, dtype=np.float64)
            for i in range(p_len - 1):
                for j in range(i + 1, p_len):
                    r_ij = pairs[f"{i}:{j}"]["methods"][m]["r"]
                    cmat[i, j] = r_ij
                    cmat[j, i] = r_ij
            cmat = np.where(np.isfinite(cmat), cmat, 0.0)
            hm = jg.heatmap(
                disp_vars,
                disp_vars,
                cmat,
                value_label=r_title[m],
                annotate=True,
                value_format=".2f",
                color_scheme="redblue",
                domain=(-1.0, 1.0),
                domain_mid=0.0,
                width=pw_w,
                height=pw_h,
            )
            report.plot(f"heatmap_{m}", f"Heatmap: {r_title[m]}", hm, width=pw_w, height=pw_h)

    return report
