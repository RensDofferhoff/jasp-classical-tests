"""Classical Means Tests: `oneSampleTests`, `independentSamplesTests`, `pairedSamplesTests`."""

from __future__ import annotations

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
    clean_id,
    coerce_pairs,
    coerce_single_str,
    coerce_str_list,
    cohen_d_se_approx,
    dataset_has_columns,
    display_name,
    hedges_j,
    hodges_lehmann_one_sample,
    hodges_lehmann_two_sample,
    load_indexed_frame,
    mann_whitney_two_sample_test,
    noncentral_t_ci_for_d,
    normalize_alternative,
    normalize_ci_level,
    rank_biserial_se_and_ci,
    series_to_factor_labels,
    series_to_numeric,
    shapiro_wilk_safe,
    sorted_levels,
    t_ci,
    vovk_sellke_mpr,
    wilcoxon_one_sample_test,
    z_ci,
)

EffectSizeType = Literal["cohen", "glass", "hedges"]
EqualityTestType = Literal["brownForsythe", "levene"]
NaAction = Literal["perDependent", "perVariable", "listwise"]


# ── QML Option Models ─────────────────────────────────────────────────────────


class OneSampleTestsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: list[str] = jasp.Vars(min_numeric_levels=2)
    test_value: float = Field(default=0.0, alias="testValue")
    student: bool = True
    wilcoxon: bool = False
    z_test: bool = Field(default=False, alias="zTest")
    z_test_sd: float = Field(default=1.0, alias="zTestSd", gt=0.0)
    alternative: Alternative = "two-sided"
    mean_difference: bool = Field(default=False, alias="meanDifference")
    mean_difference_ci: bool = Field(default=False, alias="meanDifferenceCi")
    mean_difference_ci_level: float = Field(
        default=0.95, alias="meanDifferenceCiLevel", gt=0.0, lt=1.0
    )
    effect_size: bool = Field(default=False, alias="effectSize")
    effect_size_ci: bool = Field(default=False, alias="effectSizeCi")
    effect_size_ci_level: float = Field(
        default=0.95, alias="effectSizeCiLevel", gt=0.0, lt=1.0
    )
    descriptives: bool = False
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    normality_test: bool = Field(default=False, alias="normalityTest")
    qq_plot: bool = Field(default=False, alias="qqPlot")
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, alias="qqPlotCiLevel", gt=0.0, lt=1.0)
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    bar_plot: bool = Field(default=False, alias="barPlot")
    bar_plot_error_type: Literal["ci", "se"] = Field(default="ci", alias="barPlotErrorType")
    bar_plot_ci_level: float = Field(default=0.95, alias="barPlotCiLevel", gt=0.0, lt=1.0)
    bar_plot_y_axis_fixed_to_zero: bool = Field(
        default=True, alias="barPlotYAxisFixedToZero"
    )
    raincloud_plot: bool = Field(default=False, alias="raincloudPlot")
    raincloud_horizontal: bool = Field(default=False, alias="raincloudPlotHorizontal")
    na_action: NaAction = Field(default="perVariable", alias="naAction")
    plot_width: int = Field(default=420, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=300, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "dependent" in out:
            out["dependent"] = coerce_str_list(out["dependent"])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "meanDifferenceCiLevel",
            "mean_difference_ci_level",
            "effectSizeCiLevel",
            "effect_size_ci_level",
            "qqPlotCiLevel",
            "qq_plot_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
            "barPlotCiLevel",
            "bar_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class IndependentSamplesTestsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: list[str] = jasp.Vars(min_numeric_levels=2)
    group: str = jasp.Var(min_levels=2, max_levels=2)
    student: bool = False
    welch: bool = True
    mann_whitney: bool = Field(default=False, alias="mannWhitneyU")
    alternative: Alternative = "two-sided"
    mean_difference: bool = Field(default=False, alias="meanDifference")
    mean_difference_ci: bool = Field(default=False, alias="meanDifferenceCi")
    mean_difference_ci_level: float = Field(
        default=0.95, alias="meanDifferenceCiLevel", gt=0.0, lt=1.0
    )
    effect_size: bool = Field(default=False, alias="effectSize")
    effect_size_type: EffectSizeType = Field(default="cohen", alias="effectSizeType")
    effect_size_ci: bool = Field(default=False, alias="effectSizeCi")
    effect_size_ci_level: float = Field(
        default=0.95, alias="effectSizeCiLevel", gt=0.0, lt=1.0
    )
    descriptives: bool = False
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    normality_test: bool = Field(default=False, alias="normalityTest")
    equality_of_variances: bool = Field(default=False, alias="equalityOfVariancesTest")
    equality_of_variances_type: EqualityTestType = Field(
        default="brownForsythe", alias="equalityOfVariancesTestType"
    )
    qq_plot: bool = Field(default=False, alias="qqPlot")
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, alias="qqPlotCiLevel", gt=0.0, lt=1.0)
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    bar_plot: bool = Field(default=False, alias="barPlot")
    bar_plot_error_type: Literal["ci", "se"] = Field(default="ci", alias="barPlotErrorType")
    bar_plot_ci_level: float = Field(default=0.95, alias="barPlotCiLevel", gt=0.0, lt=1.0)
    bar_plot_y_axis_fixed_to_zero: bool = Field(
        default=True, alias="barPlotYAxisFixedToZero"
    )
    raincloud_plot: bool = Field(default=False, alias="raincloudPlot")
    raincloud_horizontal: bool = Field(default=False, alias="raincloudPlotHorizontal")
    na_action: NaAction = Field(default="perDependent", alias="naAction")
    plot_width: int = Field(default=350, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=300, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "dependent" in out:
            out["dependent"] = coerce_str_list(out["dependent"])
        if "group" in out:
            out["group"] = coerce_single_str(out["group"])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "meanDifferenceCiLevel",
            "mean_difference_ci_level",
            "effectSizeCiLevel",
            "effect_size_ci_level",
            "qqPlotCiLevel",
            "qq_plot_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
            "barPlotCiLevel",
            "bar_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class PairedSamplesTestsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    pairs: list[tuple[str, str]] = Field(default_factory=list)
    student: bool = True
    wilcoxon: bool = False
    alternative: Alternative = "two-sided"
    mean_difference: bool = Field(default=False, alias="meanDifference")
    mean_difference_ci: bool = Field(default=False, alias="meanDifferenceCi")
    mean_difference_ci_level: float = Field(
        default=0.95, alias="meanDifferenceCiLevel", gt=0.0, lt=1.0
    )
    effect_size: bool = Field(default=False, alias="effectSize")
    effect_size_correction: bool = Field(default=False, alias="effectSizeCorrection")
    effect_size_ci: bool = Field(default=False, alias="effectSizeCi")
    effect_size_ci_level: float = Field(
        default=0.95, alias="effectSizeCiLevel", gt=0.0, lt=1.0
    )
    descriptives: bool = False
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    normality_test: bool = Field(default=False, alias="normalityTest")
    qq_plot: bool = Field(default=False, alias="qqPlot")
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, alias="qqPlotCiLevel", gt=0.0, lt=1.0)
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    bar_plot: bool = Field(default=False, alias="barPlot")
    bar_plot_error_type: Literal["ci", "se"] = Field(default="ci", alias="barPlotErrorType")
    bar_plot_ci_level: float = Field(default=0.95, alias="barPlotCiLevel", gt=0.0, lt=1.0)
    bar_plot_y_axis_fixed_to_zero: bool = Field(
        default=True, alias="barPlotYAxisFixedToZero"
    )
    raincloud_plot: bool = Field(default=False, alias="raincloudPlot")
    difference_raincloud_plot: bool = Field(default=False, alias="differenceRaincloudPlot")
    difference_raincloud_horizontal: bool = Field(
        default=False, alias="differenceRaincloudPlotHorizontal"
    )
    na_action: NaAction = Field(default="perDependent", alias="naAction")
    plot_width: int = Field(default=350, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=300, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "pairs" in out:
            out["pairs"] = coerce_pairs(out["pairs"])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "meanDifferenceCiLevel",
            "mean_difference_ci_level",
            "effectSizeCiLevel",
            "effect_size_ci_level",
            "qqPlotCiLevel",
            "qq_plot_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
            "barPlotCiLevel",
            "bar_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


# ── Result Models ─────────────────────────────────────────────────────────────


class OneSampleSummary(BaseModel):
    var: str
    disp: str = ""
    n: int
    mean: float
    sd: float
    se: float


class OneSampleStat(BaseModel):
    test: str
    stat: float
    z: float | None = None
    df: float | None = None
    p: float
    location: float
    se_diff: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    effect_size: float | None = None
    se_effect: float | None = None
    es_ci_lo: float | None = None
    es_ci_hi: float | None = None
    used_conf_level: float | None = None
    nd: int | None = None


class GroupSplit(BaseModel):
    var: str
    var_disp: str = ""
    group_col: str
    group_disp: str = ""
    level1: str
    level2: str
    n1: int
    n2: int
    mean1: float
    mean2: float
    sd1: float
    sd2: float
    se1: float
    se2: float


class IndepStat(BaseModel):
    test: str
    stat: float
    df: float | None
    p: float
    mean_diff: float
    se_diff: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    cohen_d: float | None = None
    se_effect: float | None = None
    es_ci_lo: float | None = None
    es_ci_hi: float | None = None
    used_conf_level: float | None = None


class PairSummary(BaseModel):
    v1: str
    v2: str
    v1_disp: str = ""
    v2_disp: str = ""
    n: int
    mean1: float
    sd1: float
    se1: float
    mean2: float
    sd2: float
    se2: float
    mean_diff: float
    sd_diff: float
    se_diff: float
    corr: float
    morey_se1: float
    morey_se2: float


class PairedStat(BaseModel):
    test: str
    stat: float
    z: float | None = None
    df: float | None = None
    p: float
    location: float
    se_diff: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    effect_size: float | None = None
    se_effect: float | None = None
    es_ci_lo: float | None = None
    es_ci_hi: float | None = None
    used_conf_level: float | None = None
    nd: int | None = None


# ── One Sample Tests ──────────────────────────────────────────────────────────


def _extract_one_sample_array(
    sub: jasp.DatasetView,
    var: str,
    disp: str,
    *,
    listwise_vars: list[str] | None = None,
) -> tuple[OneSampleSummary, np.ndarray]:
    raw = sub.to_polars()
    if listwise_vars:
        cols_keep = list(dict.fromkeys(listwise_vars))
        ok = np.ones(raw.height, dtype=bool)
        arrs: dict[str, np.ndarray] = {}
        for col in cols_keep:
            arr = series_to_numeric(raw.get_column(col))
            if np.any(np.isinf(arr)):
                raise ValueError(f"Variable '{col}' contains Inf values.")
            arrs[col] = arr
            ok &= np.isfinite(arr)
        x = arrs[var][ok]
    else:
        x_raw = series_to_numeric(raw.get_column(var))
        if np.any(np.isinf(x_raw)):
            raise ValueError(f"Variable '{disp}' contains Inf values.")
        x = x_raw[np.isfinite(x_raw)]

    n = len(x)
    if n < 2:
        raise ValueError(f"Variable '{disp}' requires at least 2 finite observations (got {n}).")
    sd = float(np.std(x, ddof=1))
    if sd == 0.0:
        raise ValueError(f"Variable '{disp}' has zero variance.")
    summary = OneSampleSummary(
        var=var,
        disp=disp,
        n=n,
        mean=float(np.mean(x)),
        sd=sd,
        se=sd / math.sqrt(n),
    )
    return summary, x


@jasp.step(cache="auto")
def _extract_one_sample_summary_step(
    sub: jasp.DatasetView,
    var: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> OneSampleSummary:
    summary, _ = _extract_one_sample_array(
        sub, var, sub.display_name(var), listwise_vars=list(listwise_vars) if listwise_vars else None
    )
    return summary.model_copy(update={"disp": ""})


@jasp.step(cache="auto")
def _fit_one_sample_student_step(
    summary: OneSampleSummary,
    test_value: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_ci_level: float = 0.95,
) -> OneSampleStat:
    diff = summary.mean - test_value
    df = float(summary.n - 1)
    if summary.se == 0.0:
        t_stat = 0.0 if diff == 0.0 else math.copysign(float("inf"), diff)
        p_val = 1.0 if diff == 0.0 else 0.0
    else:
        t_stat = diff / summary.se
        if alternative == "greater":
            p_val = float(stats.t.sf(t_stat, df))
        elif alternative == "less":
            p_val = float(stats.t.cdf(t_stat, df))
        else:
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df))

    ci_lo, ci_hi = t_ci(diff, summary.se, df, ci_level, alternative)
    d = (diff / summary.sd) if summary.sd > 0.0 else float("nan")
    se_es = cohen_d_se_approx(d, summary.n, None)
    es_lo, es_hi = noncentral_t_ci_for_d(
        t_stat, df, 1.0 / math.sqrt(summary.n), effect_size_ci_level, alternative
    )
    return OneSampleStat(
        test="Student",
        stat=t_stat,
        df=df,
        p=p_val,
        location=diff,
        se_diff=summary.se,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        effect_size=d,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step(cache="auto")
def _fit_one_sample_z_step(
    summary: OneSampleSummary,
    test_value: float,
    z_test_sd: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_ci_level: float = 0.95,
) -> OneSampleStat:
    diff = summary.mean - test_value
    se_z = z_test_sd / math.sqrt(summary.n)
    z_stat = diff / se_z
    if alternative == "greater":
        p_val = float(stats.norm.sf(z_stat))
    elif alternative == "less":
        p_val = float(stats.norm.cdf(z_stat))
    else:
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    ci_lo, ci_hi = z_ci(diff, se_z, ci_level, alternative)
    d = diff / z_test_sd
    se_es = math.sqrt(1.0 / summary.n + (d * d) / (2.0 * summary.n))
    es_lo, es_hi = z_ci(d, 1.0 / math.sqrt(summary.n), effect_size_ci_level, alternative)
    return OneSampleStat(
        test="Z",
        stat=z_stat,
        df=None,
        p=p_val,
        location=diff,
        se_diff=se_z,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        effect_size=d,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step(cache="auto")
def _fit_one_sample_wilcoxon_step(
    sub: jasp.DatasetView,
    var: str,
    test_value: float,
    alternative: Alternative,
    ci_level: float = 0.95,
    listwise_vars: tuple[str, ...] | None = None,
) -> OneSampleStat:
    _, x = _extract_one_sample_array(
        sub, var, sub.display_name(var), listwise_vars=list(listwise_vars) if listwise_vars else None
    )
    diff = x - test_value
    wres = wilcoxon_one_sample_test(diff, alternative=alternative, ci_level=ci_level, compute_ci=True)
    nd = int(wres["nd"])
    if nd == 0:
        return OneSampleStat(
            test="Wilcoxon",
            stat=0.0,
            z=0.0,
            df=None,
            p=1.0,
            location=0.0,
            se_diff=None,
            ci_lo=None,
            ci_hi=None,
            effect_size=0.0,
            se_effect=None,
            es_ci_lo=None,
            es_ci_hi=None,
            used_conf_level=ci_level,
            nd=0,
        )

    r_rb = float(wres["r_rb"])
    return OneSampleStat(
        test="Wilcoxon",
        stat=float(wres["v_stat"]),
        z=float(wres["z_stat"]),
        df=None,
        p=float(wres["p_val"]),
        location=float(wres["hl"]),
        se_diff=None,
        ci_lo=wres["ci_lo"],
        ci_hi=wres["ci_hi"],
        effect_size=r_rb,
        se_effect=None,
        es_ci_lo=None,
        es_ci_hi=None,
        used_conf_level=float(wres["used_conf_level"]),
        nd=nd,
    )


@jasp.step(cache="auto")
def _one_sample_normality_step(
    sub: jasp.DatasetView,
    var: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    _, x = _extract_one_sample_array(
        sub, var, sub.display_name(var), listwise_vars=list(listwise_vars) if listwise_vars else None
    )
    w, p = shapiro_wilk_safe(x)
    return {"W": w, "p": p, "n": len(x)}


def _one_sample_descriptives_chart(
    summary: OneSampleSummary, test_value: float, ci_level: float
) -> alt.LayerChart:
    crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(summary.n - 1, 1)))
    half = crit * summary.se
    ci_pct = int(round(ci_level * 100))
    base = jg.descriptives_interval(
        groups=[summary.disp],
        estimates=[summary.mean],
        ci_lower=[summary.mean - half],
        ci_upper=[summary.mean + half],
        group_label="",
        value_label=summary.disp,
        interval_label=f"{ci_pct}% CI",
        connect_groups=False,
        width=400,
        height=300,
    )
    ref_df = pl.DataFrame({"y": [float(test_value)], "label": [f"Test value = {test_value:g}"]})
    ref_rule = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
        .encode(
            y="y:Q",
            tooltip=[alt.Tooltip("label:N", title="Reference")],
        )
    )
    return alt.layer(base, ref_rule).properties(width=400, height=300)


def _one_sample_bar_chart(
    summary: OneSampleSummary,
    error_type: Literal["ci", "se"],
    ci_level: float,
    fix_zero: bool,
) -> Any:
    if error_type == "se":
        half = summary.se
        lbl = "± SE"
    else:
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(summary.n - 1, 1)))
        half = crit * summary.se
        lbl = f"{int(round(ci_level * 100))}% CI"
    return jg.bar_plot(
        groups=[summary.disp],
        estimates=[summary.mean],
        ci_lower=[summary.mean - half],
        ci_upper=[summary.mean + half],
        group_label="",
        value_label=summary.disp,
        interval_label=lbl,
        fix_zero=fix_zero,
        width=400,
        height=300,
    )


@jasp.analysis("oneSampleTests", options_model=OneSampleTestsOptions)
def one_sample_tests(data: jasp.Dataset, opts: OneSampleTestsOptions) -> jasp.Report:
    """Classical One-Sample Tests (`oneSampleTests`: Student, Wilcoxon signed-rank, Z-test)."""
    report = jasp.Report()

    active_tests = int(opts.student) + int(opts.wilcoxon) + int(opts.z_test)
    multiple_tests = active_tests > 1
    wilcox_only = opts.wilcoxon and not opts.student and not opts.z_test
    z_only = opts.z_test and not opts.student and not opts.wilcoxon

    if multiple_tests:
        stat_label, loc_label, es_label = "Statistic", "Location Parameter", "Effect Size"
    elif wilcox_only:
        stat_label, loc_label, es_label = (
            "W",
            "Hodges-Lehmann Estimate",
            "Rank-Biserial Correlation",
        )
    elif z_only:
        stat_label, loc_label, es_label = "Z", "Mean Difference", "Cohen's d"
    else:
        stat_label, loc_label, es_label = "t", "Mean Difference", "Cohen's d"

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
    ]
    if multiple_tests:
        main_cols.append(jasp.TableColumn(key="test", label="Test", type="string"))
    main_cols.append(jasp.TableColumn(key="stat", label=stat_label, type="number"))
    if opts.student:
        main_cols.append(jasp.TableColumn(key="df", label="df", type="number", symbol="df"))
    main_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"))
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR†", type="number"))
    if opts.mean_difference:
        main_cols.append(jasp.TableColumn(key="location", label=loc_label, type="number"))
        if opts.mean_difference_ci:
            ci_pct = int(round(opts.mean_difference_ci_level * 100))
            over = f"{ci_pct}% CI for {loc_label}"
            main_cols.append(
                jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=over)
            )
            main_cols.append(
                jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=over)
            )
    if opts.effect_size:
        main_cols.append(jasp.TableColumn(key="effect_size", label=es_label, type="number"))
        main_cols.append(jasp.TableColumn(key="se_effect", label=f"SE {es_label}", type="number"))
        if opts.effect_size_ci:
            es_pct = int(round(opts.effect_size_ci_level * 100))
            over = f"{es_pct}% CI for {es_label}"
            main_cols.append(
                jasp.TableColumn(key="es_ci_lo", label="Lower", type="number", overtitle=over)
            )
            main_cols.append(
                jasp.TableColumn(key="es_ci_hi", label="Upper", type="number", overtitle=over)
            )

    if not opts.dependent or active_tests == 0 or not dataset_has_columns(data, opts.dependent):
        report.table("ttest_main", "One Sample T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and one test to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    use_listwise = opts.na_action == "listwise" and len(opts.dependent) > 1
    listwise_vars = tuple(sorted(set(opts.dependent))) if use_listwise else None
    full_sub = data.select(opts.dependent) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    norm_rows: list[dict[str, Any]] = []
    desc_rows: list[dict[str, Any]] = []
    summaries: list[OneSampleSummary] = []
    wilcoxon_used_confs: list[float] = []

    for var in opts.dependent:
        disp = display_name(data, var)
        var_sub = full_sub if full_sub is not None else data.select([var])
        summary_raw = _extract_one_sample_summary_step(var_sub, var, listwise_vars)
        summary = summary_raw.model_copy(update={"disp": disp})
        summaries.append(summary)

        tests_out: list[OneSampleStat] = []
        if opts.student:
            tests_out.append(
                _fit_one_sample_student_step(
                    summary_raw,
                    opts.test_value,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )
        if opts.wilcoxon:
            w_res = _fit_one_sample_wilcoxon_step(
                var_sub,
                var,
                opts.test_value,
                opts.alternative,
                opts.mean_difference_ci_level,
                listwise_vars,
            )
            if w_res.used_conf_level is not None:
                wilcoxon_used_confs.append(float(w_res.used_conf_level))
            if w_res.nd and w_res.effect_size is not None:
                se_rb, es_lo, es_hi = rank_biserial_se_and_ci(
                    w_res.effect_size, w_res.nd, None, opts.effect_size_ci_level, opts.alternative
                )
                if (
                    es_lo is not None
                    and es_hi is not None
                    and math.isfinite(es_lo)
                    and math.isfinite(es_hi)
                    and es_lo == es_hi
                ):
                    es_lo, es_hi = None, None
                w_res = w_res.model_copy(
                    update={
                        "se_effect": math.tanh(se_rb) if math.isfinite(se_rb) else None,
                        "es_ci_lo": es_lo,
                        "es_ci_hi": es_hi,
                    }
                )
            tests_out.append(w_res)
        if opts.z_test:
            tests_out.append(
                _fit_one_sample_z_step(
                    summary_raw,
                    opts.test_value,
                    opts.z_test_sd,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )

        for res in tests_out:
            row: dict[str, Any] = {
                "var": disp,
                "stat": res.stat,
                "p": res.p,
            }
            if multiple_tests:
                row["test"] = res.test
            if opts.student:
                row["df"] = res.df
            if opts.vovk_sellke:
                row["vsmpr"] = vovk_sellke_mpr(res.p)
            if opts.mean_difference:
                row["location"] = res.location
                if opts.mean_difference_ci:
                    row["ci_lo"] = res.ci_lo
                    row["ci_hi"] = res.ci_hi
            if opts.effect_size:
                row["effect_size"] = res.effect_size
                row["se_effect"] = res.se_effect
                if opts.effect_size_ci:
                    row["es_ci_lo"] = res.es_ci_lo
                    row["es_ci_hi"] = res.es_ci_hi
            main_rows.append(row)

        if opts.normality_test:
            norm_rows.append({"var": disp, **_one_sample_normality_step(var_sub, var, listwise_vars)})

        if opts.descriptives:
            desc_rows.append(
                {
                    "var": disp,
                    "n": summary.n,
                    "mean": summary.mean,
                    "sd": summary.sd,
                    "se": summary.se,
                    "cv": (summary.sd / summary.mean) if summary.mean != 0.0 else float("nan"),
                }
            )

    footnotes: list[jasp.Footnote] = []
    if opts.alternative == "greater":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that the mean is greater than {opts.test_value:g}.",
            )
        )
    elif opts.alternative == "less":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that the mean is less than {opts.test_value:g}.",
            )
        )
    elif opts.test_value != 0.0:
        footnotes.append(
            jasp.Footnote(
                id="fn_tv",
                text=f"For all tests, the alternative hypothesis specifies that the population mean differs from {opts.test_value:g}.",
            )
        )
    if opts.z_test:
        footnotes.append(
            jasp.Footnote(
                id="fn_zsd",
                text=f"For the Z test, the population standard deviation is assumed to be {opts.z_test_sd:g}.",
            )
        )
    if opts.vovk_sellke:
        footnotes.append(
            jasp.Footnote(
                id="fn_vsmpr",
                text="Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001).",
            )
        )
    report_used_confs = sorted(
        {
            round(uc, 6)
            for uc in wilcoxon_used_confs
            if abs(uc - opts.mean_difference_ci_level) > 1e-6
        }
    ) if (opts.wilcoxon and opts.mean_difference and opts.mean_difference_ci) else []
    for uc_idx, uc_val in enumerate(report_used_confs, start=1):
        footnotes.append(
            jasp.Footnote(
                id=f"fn_wconf_{uc_idx}",
                text=f"Sample size too small for desired confidence level. Using {uc_val * 100:.1f}% instead.",
            )
        )

    report.table(
        "ttest_main",
        "One Sample T-Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=footnotes,
    )

    if opts.normality_test:
        norm_fns = [
            jasp.Footnote(
                id="fn_sw",
                text="Significant results suggest a deviation from normality.",
            )
        ]
        norm_clean: list[dict[str, Any]] = []
        for idx_n, nr in enumerate(norm_rows):
            n_obs = int(nr.get("n", 0))
            norm_clean.append({"var": nr["var"], "W": nr["W"], "p": nr["p"]})
            if n_obs < 3 or n_obs > 5000:
                norm_fns.append(
                    jasp.Footnote(
                        id=f"fn_sw_n_{idx_n}",
                        text=f"Number of observations is < 3 or > 5000 in {nr['var']}.",
                        target=jasp.FootnoteTarget(row=idx_n, col="W"),
                    )
                )
        report.table(
            "assumptions/normality",
            "Test of Normality (Shapiro-Wilk)",
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=norm_clean,
            footnotes=norm_fns,
        )

    if opts.descriptives:
        report.table(
            "descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="n", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
            ],
            rows=desc_rows,
        )

    if opts.descriptives_plot:
        for s in summaries:
            cid = clean_id(s.disp)
            report.plot(
                f"plots/descriptives/{cid}",
                f"Descriptives Plot — {s.disp}",
                _one_sample_descriptives_chart(
                    s, opts.test_value, opts.descriptives_plot_ci_level
                ),
                width=400,
                height=300,
            )

    if opts.bar_plot:
        for s in summaries:
            cid = clean_id(s.disp)
            report.plot(
                f"plots/bar/{cid}",
                f"Bar Plot — {s.disp}",
                _one_sample_bar_chart(
                    s,
                    opts.bar_plot_error_type,
                    opts.bar_plot_ci_level,
                    opts.bar_plot_y_axis_fixed_to_zero,
                ),
                width=400,
                height=300,
            )

    if opts.qq_plot:
        sub = full_sub if full_sub is not None else data.select(opts.dependent)
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_qq = load_indexed_frame(sub, lw_cols)
        for s in summaries:
            cid = clean_id(s.disp)
            with report.optional(f"plots/qq/{cid}", title=f"Q-Q Plot — {s.disp}"):
                arr = series_to_numeric(raw_qq.get_column(s.var))
                rids_all = raw_qq.get_column("_row_id").to_list()
                mask = np.isfinite(arr)
                vals = arr[mask]
                rids = [r for r, ok in zip(rids_all, mask.tolist()) if ok]
                report.plot(
                    f"plots/qq/{cid}",
                    f"Q-Q Plot — {s.disp}",
                    jg.qq_plot(
                        vals - s.mean,
                        row_ids=rids,
                        ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None,
                        width=420,
                        height=300,
                    ),
                    width=420,
                    height=300,
                )

    if opts.raincloud_plot:
        sub = full_sub if full_sub is not None else data.select(opts.dependent)
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_rc = load_indexed_frame(sub, lw_cols)
        for s in summaries:
            cid = clean_id(s.disp)
            with report.optional(f"plots/raincloud/{cid}", title=f"Raincloud Plot — {s.disp}"):
                arr = series_to_numeric(raw_rc.get_column(s.var))
                rids_all = raw_rc.get_column("_row_id").to_list()
                mask = np.isfinite(arr)
                vals = arr[mask]
                rids = [r for r, ok in zip(rids_all, mask.tolist()) if ok]
                report.plot(
                    f"plots/raincloud/{cid}",
                    f"Raincloud Plot — {s.disp}",
                    jg.raincloud(
                        [s.disp] * len(vals),
                        vals,
                        row_ids=rids,
                        group_label="",
                        value_label=s.disp,
                        horizontal=opts.raincloud_horizontal,
                        width=480,
                        height=300,
                    ),
                    width=480,
                    height=300,
                )

    return report


# ── Independent Samples Tests ─────────────────────────────────────────────────


def _extract_two_groups_arrays(
    sub: jasp.DatasetView,
    var: str,
    var_disp: str,
    group: str,
    group_disp: str,
    *,
    listwise_vars: list[str] | None = None,
) -> tuple[GroupSplit, np.ndarray, np.ndarray]:
    raw = sub.to_polars()
    g_series = raw.get_column(group)
    g_labels_all = series_to_factor_labels(g_series)
    if listwise_vars:
        ok = np.array([g is not None for g in g_labels_all], dtype=bool)
        for c in listwise_vars:
            c_arr = series_to_numeric(raw.get_column(c))
            if np.any(np.isinf(c_arr)):
                raise ValueError(f"Variable '{c}' contains Inf values.")
            ok &= np.isfinite(c_arr)
    else:
        v_raw = series_to_numeric(raw.get_column(var))
        if np.any(np.isinf(v_raw)):
            raise ValueError(f"Variable '{var_disp}' contains Inf values.")
        ok = np.array([g is not None for g in g_labels_all], dtype=bool) & np.isfinite(v_raw)

    vals = series_to_numeric(raw.get_column(var))[ok]
    g_labels = [g for g, flag in zip(g_labels_all, ok.tolist()) if flag]
    levels = sorted_levels(g_labels, g_series)
    if len(levels) != 2:
        raise ValueError(
            f"Grouping variable '{group_disp}' must have exactly 2 levels (found {len(levels)}: {levels})."
        )
    l1, l2 = levels[0], levels[1]
    x = np.array([v for v, g in zip(vals.tolist(), g_labels) if g == l1], dtype=np.float64)
    y = np.array([v for v, g in zip(vals.tolist(), g_labels) if g == l2], dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        raise ValueError(
            f"Variable '{var_disp}' requires at least 2 finite observations per group."
        )

    sd1 = float(np.std(x, ddof=1))
    sd2 = float(np.std(y, ddof=1))
    if sd1 == 0.0 or sd2 == 0.0:
        raise ValueError(f"The variance in '{var_disp}' is equal to 0 after grouping on '{group_disp}'.")
    split = GroupSplit(
        var=var,
        var_disp=var_disp,
        group_col=group,
        group_disp=group_disp,
        level1=l1,
        level2=l2,
        n1=len(x),
        n2=len(y),
        mean1=float(np.mean(x)),
        mean2=float(np.mean(y)),
        sd1=sd1,
        sd2=sd2,
        se1=sd1 / math.sqrt(len(x)),
        se2=sd2 / math.sqrt(len(y)),
    )
    return split, x, y


@jasp.step(cache="auto")
def _extract_group_summary_step(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> GroupSplit:
    split, _, _ = _extract_two_groups_arrays(
        sub,
        var,
        sub.display_name(var),
        group,
        sub.display_name(group),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    return split.model_copy(update={"var_disp": "", "group_disp": ""})


def _compute_indep_effect_size(
    split: GroupSplit,
    mean_diff: float,
    df: float,
    *,
    welch: bool,
    es_type: EffectSizeType,
    ci_level: float,
    alternative: Alternative,
) -> tuple[float, float, float | None, float | None]:
    scale = math.sqrt(1.0 / split.n1 + 1.0 / split.n2)
    if es_type == "glass":
        sd_denom = split.sd2
        d = mean_diff / sd_denom if sd_denom > 0 else float("nan")
        se = (
            math.sqrt((split.n1 + split.n2) / (split.n1 * split.n2) + (d * d) / (2.0 * split.n2))
            if math.isfinite(d)
            else float("nan")
        )
        t_eff = d / scale if math.isfinite(d) else float("nan")
        lo, hi = noncentral_t_ci_for_d(t_eff, float(split.n2 - 1), scale, ci_level, alternative)
        return (d, se, lo, hi)

    df_pool = float(split.n1 + split.n2 - 2)
    if welch:
        sd_denom = math.hypot(split.sd1, split.sd2) / math.sqrt(2.0)
    else:
        sd_denom = math.hypot(
            split.sd1 * math.sqrt((split.n1 - 1) / df_pool),
            split.sd2 * math.sqrt((split.n2 - 1) / df_pool),
        )

    d_raw = mean_diff / sd_denom if sd_denom > 0 else float("nan")
    j = hedges_j(df_pool) if es_type == "hedges" else 1.0
    es = d_raw * j
    se = j * cohen_d_se_approx(es, split.n1, split.n2) if math.isfinite(es) else float("nan")
    ncp_eff = es / scale if math.isfinite(es) else float("nan")
    lo, hi = noncentral_t_ci_for_d(ncp_eff, df, scale, ci_level, alternative)
    return (es, se, lo, hi)


@jasp.step(cache="auto")
def _fit_indep_student_step(
    split: GroupSplit,
    alternative: Alternative,
    es_type: EffectSizeType = "cohen",
    mean_ci_level: float = 0.95,
    es_ci_level: float = 0.95,
) -> IndepStat:
    scale_t = max(abs(split.mean1), abs(split.mean2), split.sd1, split.sd2)
    s_div = scale_t if (scale_t > 0.0 and math.isfinite(scale_t)) else 1.0
    res = stats.ttest_ind_from_stats(
        split.mean1 / s_div,
        split.sd1 / s_div,
        split.n1,
        split.mean2 / s_div,
        split.sd2 / s_div,
        split.n2,
        equal_var=True,
        alternative=alternative,
    )
    df = float(split.n1 + split.n2 - 2)
    sp = math.hypot(
        split.sd1 * math.sqrt((split.n1 - 1) / df),
        split.sd2 * math.sqrt((split.n2 - 1) / df),
    )
    mean_diff = split.mean1 - split.mean2
    se_diff = sp * math.sqrt(1.0 / split.n1 + 1.0 / split.n2)
    t_val = float(res.statistic)
    ci_lo, ci_hi = t_ci(mean_diff, se_diff, df, mean_ci_level, alternative)
    es, se_es, es_lo, es_hi = _compute_indep_effect_size(
        split, mean_diff, df, welch=False, es_type=es_type, ci_level=es_ci_level, alternative=alternative
    )
    return IndepStat(
        test="Student",
        stat=t_val,
        df=df,
        p=float(res.pvalue),
        mean_diff=mean_diff,
        se_diff=se_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        cohen_d=es,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step(cache="auto")
def _fit_indep_welch_step(
    split: GroupSplit,
    alternative: Alternative,
    es_type: EffectSizeType = "cohen",
    mean_ci_level: float = 0.95,
    es_ci_level: float = 0.95,
) -> IndepStat:
    scale_t = max(abs(split.mean1), abs(split.mean2), split.sd1, split.sd2)
    s_div = scale_t if (scale_t > 0.0 and math.isfinite(scale_t)) else 1.0
    res = stats.ttest_ind_from_stats(
        split.mean1 / s_div,
        split.sd1 / s_div,
        split.n1,
        split.mean2 / s_div,
        split.sd2 / s_div,
        split.n2,
        equal_var=False,
        alternative=alternative,
    )
    s1 = split.sd1 / math.sqrt(split.n1)
    s2 = split.sd2 / math.sqrt(split.n2)
    se_diff = math.hypot(s1, s2)
    m_se = max(s1, s2)
    if m_se > 0.0 and math.isfinite(m_se):
        r1 = (s1 / m_se) ** 2
        r2 = (s2 / m_se) ** 2
        denom = r1**2 / (split.n1 - 1) + r2**2 / (split.n2 - 1)
        df = float((r1 + r2) ** 2 / denom) if denom > 0.0 else float("nan")
    else:
        df = float("nan")
    mean_diff = split.mean1 - split.mean2
    t_val = float(res.statistic)
    ci_lo, ci_hi = t_ci(mean_diff, se_diff, df, mean_ci_level, alternative)
    es, se_es, es_lo, es_hi = _compute_indep_effect_size(
        split, mean_diff, df, welch=True, es_type=es_type, ci_level=es_ci_level, alternative=alternative
    )
    return IndepStat(
        test="Welch",
        stat=t_val,
        df=df,
        p=float(res.pvalue),
        mean_diff=mean_diff,
        se_diff=se_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        cohen_d=es,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step(cache="auto")
def _fit_indep_mann_whitney_step(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    alternative: Alternative,
    mean_ci_level: float = 0.95,
    listwise_vars: tuple[str, ...] | None = None,
) -> IndepStat:
    _, x, y = _extract_two_groups_arrays(
        sub,
        var,
        sub.display_name(var),
        group,
        sub.display_name(group),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    mw = mann_whitney_two_sample_test(
        x, y, alternative=alternative, ci_level=mean_ci_level, compute_ci=True
    )
    u_stat = float(mw["u_stat"])
    r_rb = float(mw["r_rb"])
    return IndepStat(
        test="Mann-Whitney",
        stat=u_stat,
        df=None,
        p=float(mw["p_val"]),
        mean_diff=float(mw["hl"]),
        se_diff=None,
        ci_lo=mw["ci_lo"],
        ci_hi=mw["ci_hi"],
        cohen_d=r_rb,
        se_effect=None,
        es_ci_lo=None,
        es_ci_hi=None,
        used_conf_level=float(mw["used_conf_level"]),
    )


@jasp.step(cache="auto")
def _fit_indep_eq_var_step(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    test_type: EqualityTestType = "brownForsythe",
    listwise_vars: tuple[str, ...] | None = None,
) -> dict[str, float]:
    _, x, y = _extract_two_groups_arrays(
        sub,
        var,
        sub.display_name(var),
        group,
        sub.display_name(group),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    center = "mean" if test_type == "levene" else "median"
    res = stats.levene(x, y, center=center)
    return {
        "F": float(res.statistic),
        "df1": 1.0,
        "df2": float(len(x) + len(y) - 2),
        "p": float(res.pvalue),
    }


@jasp.step(cache="auto")
def _fit_indep_normality_step(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    _, x, y = _extract_two_groups_arrays(
        sub,
        var,
        sub.display_name(var),
        group,
        sub.display_name(group),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    residuals = np.concatenate([x - float(np.mean(x)), y - float(np.mean(y))])
    w, p = shapiro_wilk_safe(residuals)
    return [{"W": w, "p": p, "n": len(residuals)}]


@jasp.step(cache="auto")
def _compute_group_ranks_step(
    sub: jasp.DatasetView,
    var: str,
    group: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> dict[str, float]:
    _, x, y = _extract_two_groups_arrays(
        sub,
        var,
        sub.display_name(var),
        group,
        sub.display_name(group),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    ranks = stats.rankdata(np.concatenate([x, y]))
    n1 = len(x)
    r1 = ranks[:n1]
    r2 = ranks[n1:]
    return {
        "mean_rank1": float(np.mean(r1)),
        "sum_rank1": float(np.sum(r1)),
        "mean_rank2": float(np.mean(r2)),
        "sum_rank2": float(np.sum(r2)),
    }


def _indep_descriptives_chart(split: GroupSplit, ci_level: float) -> Any:
    alpha = 1.0 - ci_level
    t1 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n1 - 1))
    t2 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n2 - 1))
    ci_pct = int(round(ci_level * 100))
    return jg.descriptives_interval(
        groups=[split.level1, split.level2],
        estimates=[split.mean1, split.mean2],
        ci_lower=[split.mean1 - t1 * split.se1, split.mean2 - t2 * split.se2],
        ci_upper=[split.mean1 + t1 * split.se1, split.mean2 + t2 * split.se2],
        group_label=split.group_disp,
        value_label=split.var_disp,
        interval_label=f"Mean ± {ci_pct}% CI",
        width=420,
        height=300,
    )


def _indep_bar_chart(
    split: GroupSplit, error_type: Literal["ci", "se"], ci_level: float, fix_zero: bool
) -> Any:
    if error_type == "ci":
        alpha = 1.0 - ci_level
        h1 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n1 - 1)) * split.se1
        h2 = float(stats.t.ppf(1.0 - alpha / 2.0, df=split.n2 - 1)) * split.se2
        lbl = f"{int(round(ci_level * 100))}% CI"
    else:
        h1, h2 = split.se1, split.se2
        lbl = "± 1 SE"
    return jg.bar_plot(
        groups=[split.level1, split.level2],
        estimates=[split.mean1, split.mean2],
        ci_lower=[split.mean1 - h1, split.mean2 - h2],
        ci_upper=[split.mean1 + h1, split.mean2 + h2],
        group_label=split.group_disp,
        value_label=split.var_disp,
        interval_label=lbl,
        fix_zero=fix_zero,
        width=420,
        height=300,
    )


def _effect_size_label(es_type: EffectSizeType, has_mann_whitney: bool) -> str:
    if has_mann_whitney:
        return "Effect Size"
    if es_type == "glass":
        return "Glass' delta"
    if es_type == "hedges":
        return "Hedges' g"
    return "Cohen's d"


@jasp.analysis("independentSamplesTests", options_model=IndependentSamplesTestsOptions)
def independent_samples_tests(
    data: jasp.Dataset, opts: IndependentSamplesTestsOptions
) -> jasp.Report:
    """Classical Independent Samples Tests (`independentSamplesTests`: Welch, Student, Mann-Whitney)."""
    report = jasp.Report()

    active_tests = int(opts.student) + int(opts.welch) + int(opts.mann_whitney)
    multiple_tests = active_tests > 1
    stat_sym = (
        None
        if (opts.mann_whitney and (opts.student or opts.welch))
        else ("W" if opts.mann_whitney else "t")
    )
    loc_label = "Location Parameter" if opts.mann_whitney else "Mean Difference"

    has_t_test = opts.student or opts.welch
    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
        jasp.TableColumn(key="test", label="Test", type="string"),
        jasp.TableColumn(
            key="stat",
            label="Statistic" if multiple_tests else (stat_sym or "t"),
            type="number",
            symbol=stat_sym,
        ),
    ]
    if has_t_test:
        main_cols.append(jasp.TableColumn(key="df", label="df", type="number", symbol="df"))
    main_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"))
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR", type="number"))
    if opts.mean_difference:
        main_cols.append(jasp.TableColumn(key="mean_diff", label=loc_label, type="number"))
        if has_t_test:
            main_cols.append(jasp.TableColumn(key="se_diff", label="SE Difference", type="number"))
        if opts.mean_difference_ci:
            ci_label = f"{int(round(opts.mean_difference_ci_level * 100))}% CI for {loc_label}"
            main_cols.extend(
                [
                    jasp.TableColumn(
                        key="ci_lo", label="Lower", overtitle=ci_label, type="number"
                    ),
                    jasp.TableColumn(
                        key="ci_hi", label="Upper", overtitle=ci_label, type="number"
                    ),
                ]
            )
    if opts.effect_size:
        es_lbl = _effect_size_label(opts.effect_size_type, opts.mann_whitney)
        main_cols.extend(
            [
                jasp.TableColumn(key="effect_size", label=es_lbl, type="number"),
                jasp.TableColumn(key="se_effect", label="SE Effect Size", type="number"),
            ]
        )
        if opts.effect_size_ci:
            es_ci_lbl = f"{int(round(opts.effect_size_ci_level * 100))}% CI for {es_lbl}"
            main_cols.extend(
                [
                    jasp.TableColumn(
                        key="es_ci_lo", label="Lower", overtitle=es_ci_lbl, type="number"
                    ),
                    jasp.TableColumn(
                        key="es_ci_hi", label="Upper", overtitle=es_ci_lbl, type="number"
                    ),
                ]
            )

    if (
        not opts.dependent
        or not opts.group
        or active_tests == 0
        or not dataset_has_columns(data, [*opts.dependent, opts.group])
    ):
        report.table("ttest_main", "Independent Samples T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and a grouping variable with 2 levels to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    group_disp = display_name(data, opts.group)
    use_listwise = opts.na_action == "listwise" and len(opts.dependent) > 1
    listwise_vars = tuple(sorted(set(opts.dependent))) if use_listwise else None
    full_sub = data.select([*opts.dependent, opts.group]) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    main_footnotes: list[jasp.Footnote] = []
    norm_rows: list[dict[str, Any]] = []
    eq_rows: list[dict[str, Any]] = []
    desc_rows: list[dict[str, Any]] = []
    splits: list[GroupSplit] = []

    for var in opts.dependent:
        var_disp = display_name(data, var)
        var_sub = full_sub if full_sub is not None else data.select([var, opts.group])
        split_raw = _extract_group_summary_step(
            var_sub, var, opts.group, listwise_vars
        )
        split = split_raw.model_copy(
            update={"var_disp": var_disp, "group_disp": group_disp}
        )
        splits.append(split)

        if opts.normality_test:
            norm_rows.extend(
                {"var": var_disp, **nr}
                for nr in _fit_indep_normality_step(
                    var_sub, var, opts.group, listwise_vars
                )
            )

        student_only = opts.student and not opts.welch and not opts.mann_whitney
        eq_res = (
            _fit_indep_eq_var_step(
                var_sub,
                var,
                opts.group,
                opts.equality_of_variances_type,
                listwise_vars,
            )
            if (opts.equality_of_variances or student_only)
            else None
        )
        if opts.equality_of_variances and eq_res is not None:
            eq_rows.append({"var": var_disp, **eq_res})

        tests_to_run: list[IndepStat] = []
        if opts.student:
            tests_to_run.append(
                _fit_indep_student_step(
                    split_raw,
                    opts.alternative,
                    opts.effect_size_type,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )
        if opts.welch:
            tests_to_run.append(
                _fit_indep_welch_step(
                    split_raw,
                    opts.alternative,
                    opts.effect_size_type,
                    opts.mean_difference_ci_level,
                    opts.effect_size_ci_level,
                )
            )
        if opts.mann_whitney:
            mw_res = _fit_indep_mann_whitney_step(
                var_sub,
                var,
                opts.group,
                opts.alternative,
                opts.mean_difference_ci_level,
                listwise_vars,
            )
            if mw_res.cohen_d is not None:
                se_rb, rb_lo, rb_hi = rank_biserial_se_and_ci(
                    mw_res.cohen_d,
                    split.n1,
                    split.n2,
                    opts.effect_size_ci_level,
                    opts.alternative,
                )
                mw_res = mw_res.model_copy(
                    update={
                        "se_effect": math.tanh(se_rb) if math.isfinite(se_rb) else None,
                        "es_ci_lo": rb_lo,
                        "es_ci_hi": rb_hi,
                    }
                )
            tests_to_run.append(mw_res)

        for t_res in tests_to_run:
            row_idx = len(main_rows)
            row: dict[str, Any] = {
                "var": var_disp,
                "test": t_res.test,
                "stat": t_res.stat,
                "p": t_res.p,
            }
            if has_t_test:
                row["df"] = t_res.df
            if opts.vovk_sellke:
                row["vsmpr"] = vovk_sellke_mpr(t_res.p)
            if opts.mean_difference:
                row["mean_diff"] = t_res.mean_diff
                if has_t_test:
                    row["se_diff"] = t_res.se_diff
                if opts.mean_difference_ci:
                    row["ci_lo"] = t_res.ci_lo
                    row["ci_hi"] = t_res.ci_hi
            if opts.effect_size:
                row["effect_size"] = t_res.cohen_d
                row["se_effect"] = t_res.se_effect
                if opts.effect_size_ci:
                    row["es_ci_lo"] = t_res.es_ci_lo
                    row["es_ci_hi"] = t_res.es_ci_hi
            main_rows.append(row)

            if (
                t_res.test == "Mann-Whitney"
                and opts.mean_difference
                and opts.mean_difference_ci
                and t_res.used_conf_level is not None
                and t_res.used_conf_level < opts.mean_difference_ci_level - 1e-6
            ):
                main_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_mw_conf_{clean_id(var_disp)}",
                        text=f"Sample size too small for desired confidence level. Using {t_res.used_conf_level * 100:.1f}% instead.",
                    )
                )

            if t_res.test == "Student" and eq_res is not None and eq_res["p"] < 0.05:
                eq_name = (
                    "Levene's"
                    if opts.equality_of_variances_type == "levene"
                    else "Brown-Forsythe"
                )
                main_footnotes.append(
                    jasp.Footnote(
                        id=f"fn_eq_{clean_id(var_disp)}",
                        text=f"{eq_name} test is significant (p < .05), suggesting a violation of the equal variance assumption.",
                        target=jasp.FootnoteTarget(row=row_idx, col="p"),
                    )
                )

        if opts.descriptives:
            cv1 = split.sd1 / split.mean1 if split.mean1 != 0 else float("nan")
            cv2 = split.sd2 / split.mean2 if split.mean2 != 0 else float("nan")
            row1: dict[str, Any] = {
                "var": var_disp,
                "group": split.level1,
                "n": split.n1,
                "mean": split.mean1,
                "sd": split.sd1,
                "se": split.se1,
                "cv": cv1,
            }
            row2: dict[str, Any] = {
                "var": var_disp,
                "group": split.level2,
                "n": split.n2,
                "mean": split.mean2,
                "sd": split.sd2,
                "se": split.se2,
                "cv": cv2,
            }
            if opts.mann_whitney:
                rk = _compute_group_ranks_step(
                    var_sub, var, opts.group, listwise_vars
                )
                row1["mean_rank"] = rk["mean_rank1"]
                row1["sum_rank"] = rk["sum_rank1"]
                row2["mean_rank"] = rk["mean_rank2"]
                row2["sum_rank"] = rk["sum_rank2"]
            desc_rows.extend([row1, row2])

    if opts.alternative == "greater" and splits:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that group {splits[0].level1} is greater than group {splits[0].level2}.",
            )
        )
    elif opts.alternative == "less" and splits:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text=f"For all tests, the alternative hypothesis specifies that group {splits[0].level1} is less than group {splits[0].level2}.",
            )
        )
    if opts.vovk_sellke:
        main_footnotes.append(
            jasp.Footnote(
                id="fn_vsmpr",
                text="Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001).",
            )
        )

    report.table(
        "ttest_main",
        "Independent Samples T-Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=main_footnotes,
    )

    if opts.normality_test:
        norm_fns = [
            jasp.Footnote(
                id="fn_sw",
                text="Significant results suggest a deviation from normality.",
            )
        ]
        norm_clean = []
        for idx_n, nr in enumerate(norm_rows):
            n_obs = int(nr.get("n", 0))
            norm_clean.append({"var": nr["var"], "W": nr["W"], "p": nr["p"]})
            if n_obs < 3 or n_obs > 5000:
                norm_fns.append(
                    jasp.Footnote(
                        id=f"fn_sw_n_{idx_n}",
                        text=f"Number of observations is < 3 or > 5000 in {nr['var']}.",
                        target=jasp.FootnoteTarget(row=idx_n, col="W"),
                    )
                )
        report.table(
            "assumptions/normality",
            "Test of Normality (Shapiro-Wilk)",
            columns=[
                jasp.TableColumn(key="var", label="Residuals", type="string"),
                jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=norm_clean,
            footnotes=norm_fns,
        )

    if opts.equality_of_variances:
        eq_title = (
            "Test of Equality of Variances (Levene's)"
            if opts.equality_of_variances_type == "levene"
            else "Test of Equality of Variances (Brown-Forsythe)"
        )
        report.table(
            "assumptions/equality_of_variances",
            eq_title,
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="F", label="F", type="number", symbol="F"),
                jasp.TableColumn(key="df1", label="df₁", type="int"),
                jasp.TableColumn(key="df2", label="df₂", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=eq_rows,
        )

    if opts.descriptives:
        desc_cols = [
            jasp.TableColumn(key="var", label="", type="string", combineAbove=True),
            jasp.TableColumn(key="group", label="Group", type="string"),
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="se", label="SE", type="number"),
            jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
        ]
        if opts.mann_whitney:
            desc_cols.extend(
                [
                    jasp.TableColumn(key="mean_rank", label="Mean Rank", type="number"),
                    jasp.TableColumn(key="sum_rank", label="Sum Rank", type="number"),
                ]
            )
        report.table(
            "descriptives",
            "Group Descriptives",
            columns=desc_cols,
            rows=desc_rows,
        )

    if opts.descriptives_plot:
        for split in splits:
            cid = clean_id(split.var_disp)
            report.plot(
                f"plots/descriptives/{cid}",
                f"Descriptives Plot — {split.var_disp}",
                _indep_descriptives_chart(split, opts.descriptives_plot_ci_level),
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for split in splits:
            cid = clean_id(split.var_disp)
            report.plot(
                f"plots/bar/{cid}",
                f"Bar Plot — {split.var_disp}",
                _indep_bar_chart(
                    split,
                    opts.bar_plot_error_type,
                    opts.bar_plot_ci_level,
                    opts.bar_plot_y_axis_fixed_to_zero,
                ),
                width=420,
                height=300,
            )

    if opts.qq_plot:
        sub = full_sub if full_sub is not None else data.select([*opts.dependent, opts.group])
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_qq = load_indexed_frame(sub, lw_cols)
        for split in splits:
            cid = clean_id(split.var_disp)
            with report.optional(f"plots/qq/{cid}", title=f"Q-Q Plot — {split.var_disp}"):
                g_all = series_to_factor_labels(raw_qq.get_column(split.group_col))
                v_all = series_to_numeric(raw_qq.get_column(split.var))
                rids_all = raw_qq.get_column("_row_id").to_list()
                resid_list: list[float] = []
                rids_out: list[int] = []
                for g, v, r in zip(g_all, v_all.tolist(), rids_all):
                    if g is None or not math.isfinite(v):
                        continue
                    resid_list.append(v - (split.mean1 if g == split.level1 else split.mean2))
                    rids_out.append(r)
                report.plot(
                    f"plots/qq/{cid}",
                    f"Q-Q Plot — {split.var_disp}",
                    jg.qq_plot(
                        np.array(resid_list, dtype=np.float64),
                        row_ids=rids_out,
                        ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None,
                        width=420,
                        height=300,
                    ),
                    width=420,
                    height=300,
                )

    if opts.raincloud_plot:
        sub = full_sub if full_sub is not None else data.select([*opts.dependent, opts.group])
        lw_cols = list(opts.dependent) if use_listwise else None
        raw_rc = load_indexed_frame(sub, lw_cols)
        for split in splits:
            cid = clean_id(split.var_disp)
            with report.optional(f"plots/raincloud/{cid}", title=f"Raincloud Plot — {split.var_disp}"):
                g_all = series_to_factor_labels(raw_rc.get_column(split.group_col))
                v_all = series_to_numeric(raw_rc.get_column(split.var))
                rids_all = raw_rc.get_column("_row_id").to_list()
                rc_pairs = [
                    (g, v, r)
                    for g, v, r in zip(g_all, v_all.tolist(), rids_all)
                    if g is not None and math.isfinite(v)
                ]
                rc_pairs.sort(key=lambda t: 0 if t[0] == split.level1 else 1)
                gs_out = [p[0] for p in rc_pairs]
                vs_out = [p[1] for p in rc_pairs]
                rids_out = [p[2] for p in rc_pairs]
                report.plot(
                    f"plots/raincloud/{cid}",
                    f"Raincloud Plot — {split.var_disp}",
                    jg.raincloud(
                        gs_out,
                        np.array(vs_out, dtype=np.float64),
                        row_ids=rids_out,
                        group_label=split.group_disp,
                        value_label=split.var_disp,
                        horizontal=opts.raincloud_horizontal,
                        width=480,
                        height=320,
                    ),
                    width=480,
                    height=320,
                )

    return report


# ── Paired Samples Tests ──────────────────────────────────────────────────────


def _unique_pair_cols(pairs: list[tuple[str, str]]) -> list[str]:
    seen: list[str] = []
    for a, b in pairs:
        if a not in seen:
            seen.append(a)
        if b not in seen:
            seen.append(b)
    return seen


def _extract_pair_arrays(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    v1_disp: str,
    v2_disp: str,
    *,
    listwise_vars: list[str] | None = None,
) -> tuple[PairSummary, np.ndarray, np.ndarray, np.ndarray]:
    raw = sub.to_polars()
    if listwise_vars:
        ok = np.ones(raw.height, dtype=bool)
        arrs: dict[str, np.ndarray] = {}
        for c in listwise_vars:
            a = series_to_numeric(raw.get_column(c))
            if np.any(np.isinf(a)):
                raise ValueError(f"Variable '{c}' contains Inf values.")
            arrs[c] = a
            ok &= np.isfinite(a)
        x = arrs[v1][ok]
        y = arrs[v2][ok]
    else:
        x0 = series_to_numeric(raw.get_column(v1))
        y0 = series_to_numeric(raw.get_column(v2))
        if np.any(np.isinf(x0)):
            raise ValueError(f"Variable '{v1_disp}' contains Inf values.")
        if np.any(np.isinf(y0)):
            raise ValueError(f"Variable '{v2_disp}' contains Inf values.")
        ok = np.isfinite(x0) & np.isfinite(y0)
        x = x0[ok]
        y = y0[ok]

    n = len(x)
    if n < 2:
        raise ValueError(
            f"Pair ('{v1_disp}', '{v2_disp}') requires at least 2 complete finite observations (got {n})."
        )
    diff = x - y
    sd1 = float(np.std(x, ddof=1))
    sd2 = float(np.std(y, ddof=1))
    sd_d = float(np.std(diff, ddof=1))
    if sd_d == 0.0:
        raise ValueError(f"Difference between '{v1_disp}' and '{v2_disp}' has zero variance.")
    corr = float(np.corrcoef(x, y)[0, 1]) if (sd1 > 0.0 and sd2 > 0.0) else float("nan")

    subj_mean = 0.5 * (x + y)
    grand_mean = float(np.mean(subj_mean))
    norm_x = x - subj_mean + grand_mean
    norm_y = y - subj_mean + grand_mean
    morey_factor = math.sqrt(2.0)
    morey_se1 = float(np.std(norm_x, ddof=1)) * morey_factor / math.sqrt(n)
    morey_se2 = float(np.std(norm_y, ddof=1)) * morey_factor / math.sqrt(n)

    summary = PairSummary(
        v1=v1,
        v2=v2,
        v1_disp=v1_disp,
        v2_disp=v2_disp,
        n=n,
        mean1=float(np.mean(x)),
        sd1=sd1,
        se1=sd1 / math.sqrt(n),
        mean2=float(np.mean(y)),
        sd2=sd2,
        se2=sd2 / math.sqrt(n),
        mean_diff=float(np.mean(diff)),
        sd_diff=sd_d,
        se_diff=sd_d / math.sqrt(n),
        corr=corr,
        morey_se1=morey_se1,
        morey_se2=morey_se2,
    )
    return summary, x, y, diff


@jasp.step(cache="auto")
def _extract_pair_summary_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> PairSummary:
    summary, _, _, _ = _extract_pair_arrays(
        sub,
        v1,
        v2,
        sub.display_name(v1),
        sub.display_name(v2),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    return summary.model_copy(update={"v1_disp": "", "v2_disp": ""})


@jasp.step(cache="auto")
def _fit_paired_student_step(
    summary: PairSummary,
    alternative: Alternative,
    ci_level: float = 0.95,
    effect_size_correction: bool = False,
    effect_size_ci_level: float = 0.95,
) -> PairedStat:
    df = float(summary.n - 1)
    if summary.se_diff == 0.0:
        t_stat = (
            0.0 if summary.mean_diff == 0.0 else math.copysign(float("inf"), summary.mean_diff)
        )
        p_val = 1.0 if summary.mean_diff == 0.0 else 0.0
    else:
        t_stat = summary.mean_diff / summary.se_diff
        if alternative == "greater":
            p_val = float(stats.t.sf(t_stat, df))
        elif alternative == "less":
            p_val = float(stats.t.cdf(t_stat, df))
        else:
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df))

    ci_lo, ci_hi = t_ci(summary.mean_diff, summary.se_diff, df, ci_level, alternative)
    if effect_size_correction:
        if math.isfinite(summary.corr):
            scale_factor = math.sqrt(max(2.0 * (1.0 - summary.corr) / summary.n, 0.0))
            d = scale_factor * t_stat if math.isfinite(t_stat) else float("nan")
        else:
            d = float("nan")
    else:
        d = (summary.mean_diff / summary.sd_diff) if summary.sd_diff > 0.0 else float("nan")

    if math.isfinite(d) and math.isfinite(summary.corr):
        se_es = math.sqrt(
            ((1.0 / summary.n) + (d * d) / (2.0 * summary.n)) * max(2.0 * (1.0 - summary.corr), 0.0)
        )
    else:
        se_es = float("nan")

    inv_sqrt_n = 1.0 / math.sqrt(summary.n)
    ncp_eff = d * math.sqrt(summary.n) if math.isfinite(d) else float("nan")
    es_lo, es_hi = (
        noncentral_t_ci_for_d(ncp_eff, df, inv_sqrt_n, effect_size_ci_level, alternative)
        if math.isfinite(ncp_eff)
        else (None, None)
    )
    return PairedStat(
        test="Student",
        stat=t_stat,
        df=df,
        p=p_val,
        location=summary.mean_diff,
        se_diff=summary.se_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        effect_size=d,
        se_effect=se_es,
        es_ci_lo=es_lo,
        es_ci_hi=es_hi,
    )


@jasp.step(cache="auto")
def _fit_paired_wilcoxon_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    alternative: Alternative,
    ci_level: float = 0.95,
    listwise_vars: tuple[str, ...] | None = None,
) -> PairedStat:
    _, x, y, diff = _extract_pair_arrays(
        sub,
        v1,
        v2,
        sub.display_name(v1),
        sub.display_name(v2),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    wres = wilcoxon_one_sample_test(
        diff, alternative=alternative, ci_level=ci_level, compute_ci=True
    )
    nd = int(wres["nd"])
    if nd == 0:
        return PairedStat(
            test="Wilcoxon",
            stat=0.0,
            z=0.0,
            df=None,
            p=1.0,
            location=0.0,
            se_diff=None,
            ci_lo=None,
            ci_hi=None,
            effect_size=0.0,
            se_effect=None,
            es_ci_lo=None,
            es_ci_hi=None,
            used_conf_level=ci_level,
            nd=0,
        )

    r_rb = float(wres["r_rb"])
    return PairedStat(
        test="Wilcoxon",
        stat=float(wres["v_stat"]),
        z=float(wres["z_stat"]),
        df=None,
        p=float(wres["p_val"]),
        location=float(wres["hl"]),
        se_diff=None,
        ci_lo=wres["ci_lo"],
        ci_hi=wres["ci_hi"],
        effect_size=r_rb,
        se_effect=None,
        es_ci_lo=None,
        es_ci_hi=None,
        used_conf_level=float(wres["used_conf_level"]),
        nd=nd,
    )


@jasp.step(cache="auto")
def _extract_paired_marginal_desc_step(
    sub: jasp.DatasetView,
    var: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    raw = sub.to_polars()
    if listwise_vars:
        ok = np.ones(raw.height, dtype=bool)
        arrs: dict[str, np.ndarray] = {}
        for col in listwise_vars:
            arr = series_to_numeric(raw.get_column(col))
            arrs[col] = arr
            ok &= np.isfinite(arr)
        x = arrs[var][ok]
    else:
        x = series_to_numeric(raw.get_column(var))
        x = x[np.isfinite(x)]

    n = len(x)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "se": float("nan"), "cv": float("nan")}
    mean_v = float(np.mean(x))
    if n == 1:
        return {"n": 1, "mean": mean_v, "sd": float("nan"), "se": float("nan"), "cv": float("nan")}
    sd_v = float(np.std(x, ddof=1))
    se_v = sd_v / math.sqrt(n)
    cv_v = (sd_v / mean_v) if mean_v != 0.0 else float("nan")
    return {"n": n, "mean": mean_v, "sd": sd_v, "se": se_v, "cv": cv_v}


@jasp.step(cache="auto")
def _test_paired_normality_step(
    sub: jasp.DatasetView,
    v1: str,
    v2: str,
    listwise_vars: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    _, _, _, diff = _extract_pair_arrays(
        sub,
        v1,
        v2,
        sub.display_name(v1),
        sub.display_name(v2),
        listwise_vars=list(listwise_vars) if listwise_vars else None,
    )
    w, p = shapiro_wilk_safe(diff)
    return {"W": w, "p": p, "n": len(diff)}


def _pair_descriptives_chart(summary: PairSummary, ci_level: float) -> Any:
    crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(summary.n - 1, 1)))
    ci_pct = int(round(ci_level * 100))
    return jg.descriptives_interval(
        groups=[summary.v1_disp, summary.v2_disp],
        estimates=[summary.mean1, summary.mean2],
        ci_lower=[
            summary.mean1 - crit * summary.morey_se1,
            summary.mean2 - crit * summary.morey_se2,
        ],
        ci_upper=[
            summary.mean1 + crit * summary.morey_se1,
            summary.mean2 + crit * summary.morey_se2,
        ],
        group_label="Measure",
        value_label=f"{summary.v1_disp} - {summary.v2_disp}",
        interval_label=f"{ci_pct}% CI",
        connect_groups=True,
        width=420,
        height=300,
    )


def _pair_bar_chart(
    summary: PairSummary,
    error_type: Literal["ci", "se"],
    ci_level: float,
    fix_zero: bool,
) -> Any:
    if error_type == "se":
        half1, half2 = summary.morey_se1, summary.morey_se2
        lbl = "± SE"
    else:
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=max(summary.n - 1, 1)))
        half1, half2 = crit * summary.morey_se1, crit * summary.morey_se2
        lbl = f"{int(round(ci_level * 100))}% CI"
    return jg.bar_plot(
        groups=[summary.v1_disp, summary.v2_disp],
        estimates=[summary.mean1, summary.mean2],
        ci_lower=[summary.mean1 - half1, summary.mean2 - half2],
        ci_upper=[summary.mean1 + half1, summary.mean2 + half2],
        group_label="Measure",
        value_label=f"{summary.v1_disp} - {summary.v2_disp}",
        interval_label=lbl,
        fix_zero=fix_zero,
        width=420,
        height=300,
    )


@jasp.analysis("pairedSamplesTests", options_model=PairedSamplesTestsOptions)
def paired_samples_tests(
    data: jasp.Dataset, opts: PairedSamplesTestsOptions
) -> jasp.Report:
    """Classical Paired Samples Tests (`pairedSamplesTests`: Student, Wilcoxon signed-rank)."""
    report = jasp.Report()

    multiple_tests = opts.student and opts.wilcoxon
    wilcox_only = opts.wilcoxon and not opts.student
    stat_label = "W" if wilcox_only else ("Statistic" if multiple_tests else "t")
    loc_label = (
        "Hodges-Lehmann Estimate"
        if wilcox_only
        else ("Location Parameter" if multiple_tests else "Mean Difference")
    )
    es_label = (
        "Rank-Biserial Correlation"
        if wilcox_only
        else ("Effect Size" if multiple_tests else "Cohen's d")
    )

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="v1", label="Measure 1", type="string", combineAbove=True),
        jasp.TableColumn(key="v2", label="Measure 2", type="string", combineAbove=True),
    ]
    if multiple_tests:
        main_cols.append(jasp.TableColumn(key="test", label="Test", type="string"))
    main_cols.append(jasp.TableColumn(key="stat", label=stat_label, type="number"))
    if opts.wilcoxon:
        main_cols.append(jasp.TableColumn(key="z", label="z", type="number", symbol="z"))
    if opts.student:
        main_cols.append(jasp.TableColumn(key="df", label="df", type="number", symbol="df"))
    main_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"))
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vsmpr", label="VS-MPR†", type="number"))
    if opts.mean_difference:
        main_cols.append(jasp.TableColumn(key="location", label=loc_label, type="number"))
        if opts.student:
            main_cols.append(
                jasp.TableColumn(key="se_diff", label="SE Difference", type="number")
            )
        if opts.mean_difference_ci:
            ci_pct = int(round(opts.mean_difference_ci_level * 100))
            over = f"{ci_pct}% CI for {loc_label}"
            main_cols.append(
                jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=over)
            )
            main_cols.append(
                jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=over)
            )
    if opts.effect_size:
        main_cols.append(jasp.TableColumn(key="effect_size", label=es_label, type="number"))
        main_cols.append(jasp.TableColumn(key="se_effect", label=f"SE {es_label}", type="number"))
        if opts.effect_size_ci:
            es_pct = int(round(opts.effect_size_ci_level * 100))
            over = f"{es_pct}% CI for {es_label}"
            main_cols.append(
                jasp.TableColumn(key="es_ci_lo", label="Lower", type="number", overtitle=over)
            )
            main_cols.append(
                jasp.TableColumn(key="es_ci_hi", label="Upper", overtitle=over, type="number")
            )

    all_cols = _unique_pair_cols(opts.pairs)
    if (
        not opts.pairs
        or (not opts.student and not opts.wilcoxon)
        or not dataset_has_columns(data, all_cols)
    ):
        report.table("ttest_main", "Paired Samples T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one variable pair and one test to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    use_listwise = opts.na_action == "listwise" and len(opts.pairs) > 1
    listwise_vars = tuple(sorted(set(all_cols))) if use_listwise else None
    full_sub = data.select(all_cols) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    norm_rows: list[dict[str, Any]] = []
    desc_rows: list[dict[str, Any]] = []
    desc_seen: set[str] = set()
    summaries: list[PairSummary] = []
    pair_wilcoxon_confs: list[float] = []

    for v1, v2 in opts.pairs:
        v1_disp = display_name(data, v1)
        v2_disp = display_name(data, v2)
        pair_sub = full_sub if full_sub is not None else data.select([v1, v2])
        summary_raw = _extract_pair_summary_step(pair_sub, v1, v2, listwise_vars)
        summary = summary_raw.model_copy(
            update={"v1_disp": v1_disp, "v2_disp": v2_disp}
        )
        summaries.append(summary)

        tests_out: list[PairedStat] = []
        if opts.student:
            tests_out.append(
                _fit_paired_student_step(
                    summary_raw,
                    opts.alternative,
                    opts.mean_difference_ci_level,
                    opts.effect_size_correction,
                    opts.effect_size_ci_level,
                )
            )
        if opts.wilcoxon:
            w_res = _fit_paired_wilcoxon_step(
                pair_sub,
                v1,
                v2,
                opts.alternative,
                opts.mean_difference_ci_level,
                listwise_vars,
            )
            if w_res.used_conf_level is not None:
                pair_wilcoxon_confs.append(float(w_res.used_conf_level))
            if w_res.nd and w_res.effect_size is not None:
                se_rb, es_lo, es_hi = rank_biserial_se_and_ci(
                    w_res.effect_size, w_res.nd, None, opts.effect_size_ci_level, opts.alternative
                )
                w_res = w_res.model_copy(
                    update={
                        "se_effect": math.tanh(se_rb) if math.isfinite(se_rb) else None,
                        "es_ci_lo": es_lo,
                        "es_ci_hi": es_hi,
                    }
                )
            tests_out.append(w_res)

        for res in tests_out:
            row: dict[str, Any] = {
                "v1": v1_disp,
                "v2": v2_disp,
                "stat": res.stat,
                "p": res.p,
            }
            if multiple_tests:
                row["test"] = res.test
            if opts.wilcoxon:
                row["z"] = res.z
            if opts.student:
                row["df"] = res.df
            if opts.vovk_sellke:
                row["vsmpr"] = vovk_sellke_mpr(res.p)
            if opts.mean_difference:
                row["location"] = res.location
                if opts.student:
                    row["se_diff"] = res.se_diff
                if opts.mean_difference_ci:
                    row["ci_lo"] = res.ci_lo
                    row["ci_hi"] = res.ci_hi
            if opts.effect_size:
                row["effect_size"] = res.effect_size
                row["se_effect"] = res.se_effect
                if opts.effect_size_ci:
                    row["es_ci_lo"] = res.es_ci_lo
                    row["es_ci_hi"] = res.es_ci_hi
            main_rows.append(row)

        if opts.normality_test:
            norm_rows.append(
                {"v1": v1_disp, "v2": v2_disp, **_test_paired_normality_step(pair_sub, v1, v2, listwise_vars)}
            )

    if opts.descriptives:
        for m_raw in all_cols:
            if m_raw not in desc_seen:
                desc_seen.add(m_raw)
                m_disp = display_name(data, m_raw)
                m_sub = full_sub if full_sub is not None else data.select([m_raw])
                desc_rows.append(
                    {"var": m_disp, **_extract_paired_marginal_desc_step(m_sub, m_raw, listwise_vars)}
                )

    footnotes: list[jasp.Footnote] = []
    if opts.alternative == "greater":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text="For all tests, the alternative hypothesis specifies that Measure 1 is greater than Measure 2.",
            )
        )
    elif opts.alternative == "less":
        footnotes.append(
            jasp.Footnote(
                id="fn_alt",
                text="For all tests, the alternative hypothesis specifies that Measure 1 is less than Measure 2.",
            )
        )
    if opts.student and opts.effect_size and opts.effect_size_correction:
        footnotes.append(
            jasp.Footnote(
                id="fn_corr_d",
                text="Cohen's d corrected for correlation between observations (Dunlap et al., 1996).",
            )
        )
    if opts.vovk_sellke:
        footnotes.append(
            jasp.Footnote(
                id="fn_vsmpr",
                text="Vovk-Sellke Maximum p-Ratio: Based on the p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001).",
            )
        )
    if opts.wilcoxon and opts.mean_difference and opts.mean_difference_ci:
        pair_used_confs = sorted(
            {
                round(u_c, 6)
                for u_c in pair_wilcoxon_confs
                if u_c < opts.mean_difference_ci_level - 1e-6
            }
        )
        for uc_idx, uc_val in enumerate(pair_used_confs, start=1):
            footnotes.append(
                jasp.Footnote(
                    id=f"fn_wconf_{uc_idx}",
                    text=f"Sample size too small for desired confidence level. Using {uc_val * 100:.1f}% instead.",
                )
            )

    report.table(
        "ttest_main",
        "Paired Samples T-Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=footnotes,
    )

    if opts.normality_test:
        norm_fns = [
            jasp.Footnote(
                id="fn_sw",
                text="Significant results suggest a deviation from normality.",
            )
        ]
        norm_clean = []
        for idx_n, nr in enumerate(norm_rows):
            n_obs = int(nr.get("n", 0))
            norm_clean.append({"v1": nr["v1"], "v2": nr["v2"], "W": nr["W"], "p": nr["p"]})
            if n_obs < 3 or n_obs > 5000:
                norm_fns.append(
                    jasp.Footnote(
                        id=f"fn_sw_n_{idx_n}",
                        text="The Shapiro-Wilk test requires between 3 and 5000 complete pairs.",
                        target=jasp.FootnoteTarget(row=idx_n, col="W"),
                    )
                )
        report.table(
            "assumptions/normality",
            "Test of Normality (Shapiro-Wilk)",
            columns=[
                jasp.TableColumn(key="v1", label="Measure 1", type="string"),
                jasp.TableColumn(key="v2", label="Measure 2", type="string"),
                jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                jasp.TableColumn(key="p", label="p", type="pvalue", symbol="p"),
            ],
            rows=norm_clean,
            footnotes=norm_fns,
        )

    if opts.descriptives:
        report.table(
            "descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="var", label="", type="string"),
                jasp.TableColumn(key="n", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
            ],
            rows=desc_rows,
        )

    if opts.descriptives_plot:
        for s in summaries:
            pair_id = f"{clean_id(s.v1_disp)}_{clean_id(s.v2_disp)}"
            report.plot(
                f"plots/descriptives/{pair_id}",
                f"Descriptives Plot — {s.v1_disp} - {s.v2_disp}",
                _pair_descriptives_chart(s, opts.descriptives_plot_ci_level),
                width=420,
                height=300,
            )

    if opts.bar_plot:
        for s in summaries:
            pair_id = f"{clean_id(s.v1_disp)}_{clean_id(s.v2_disp)}"
            report.plot(
                f"plots/bar/{pair_id}",
                f"Bar Plot — {s.v1_disp} - {s.v2_disp}",
                _pair_bar_chart(
                    s,
                    opts.bar_plot_error_type,
                    opts.bar_plot_ci_level,
                    opts.bar_plot_y_axis_fixed_to_zero,
                ),
                width=420,
                height=300,
            )

    if opts.qq_plot:
        sub = full_sub if full_sub is not None else data.select(all_cols)
        lw_cols = list(all_cols) if use_listwise else None
        raw_qq = load_indexed_frame(sub, lw_cols)
        for s in summaries:
            pair_id = f"{clean_id(s.v1_disp)}_{clean_id(s.v2_disp)}"
            with report.optional(
                f"plots/qq/{pair_id}", title=f"Q-Q Plot — {s.v1_disp} - {s.v2_disp}"
            ):
                x0 = series_to_numeric(raw_qq.get_column(s.v1))
                y0 = series_to_numeric(raw_qq.get_column(s.v2))
                rids_all = raw_qq.get_column("_row_id").to_list()
                ok = np.isfinite(x0) & np.isfinite(y0)
                rids = [r for r, f in zip(rids_all, ok.tolist()) if f]
                report.plot(
                    f"plots/qq/{pair_id}",
                    f"Q-Q Plot — {s.v1_disp} - {s.v2_disp}",
                    jg.qq_plot(
                        x0[ok] - y0[ok],
                        row_ids=rids,
                        ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None,
                        width=420,
                        height=300,
                    ),
                    width=420,
                    height=300,
                )

    if opts.raincloud_plot or opts.difference_raincloud_plot:
        sub = full_sub if full_sub is not None else data.select(all_cols)
        lw_cols = list(all_cols) if use_listwise else None
        raw_rc = load_indexed_frame(sub, lw_cols)
        for s in summaries:
            pair_id = f"{clean_id(s.v1_disp)}_{clean_id(s.v2_disp)}"
            lbl = f"{s.v1_disp} - {s.v2_disp}"
            x0 = series_to_numeric(raw_rc.get_column(s.v1))
            y0 = series_to_numeric(raw_rc.get_column(s.v2))
            rids_all = raw_rc.get_column("_row_id").to_list()
            ok = np.isfinite(x0) & np.isfinite(y0)
            x_arr = x0[ok]
            y_arr = y0[ok]
            rids = [r for r, f in zip(rids_all, ok.tolist()) if f]

            if opts.raincloud_plot:
                with report.optional(
                    f"plots/raincloud/{pair_id}", title=f"Raincloud Plot — {lbl}"
                ):
                    report.plot(
                        f"plots/raincloud/{pair_id}",
                        f"Raincloud Plot — {lbl}",
                        jg.raincloud(
                            [s.v1_disp] * len(x_arr) + [s.v2_disp] * len(y_arr),
                            np.concatenate([x_arr, y_arr]),
                            row_ids=rids + rids,
                            group_label="Measure",
                            value_label="Value",
                            horizontal=False,
                            width=480,
                            height=320,
                        ),
                        width=480,
                        height=320,
                    )

            if opts.difference_raincloud_plot:
                with report.optional(
                    f"plots/raincloud_diff/{pair_id}",
                    title=f"Raincloud Difference Plot — {lbl}",
                ):
                    report.plot(
                        f"plots/raincloud_diff/{pair_id}",
                        f"Raincloud Difference Plot — {lbl}",
                        jg.raincloud(
                            [lbl] * len(x_arr),
                            x_arr - y_arr,
                            row_ids=rids,
                            group_label="",
                            value_label=f"Difference ({lbl})",
                            horizontal=opts.difference_raincloud_horizontal,
                            width=480,
                            height=300,
                        ),
                        width=480,
                        height=300,
                    )

    return report
