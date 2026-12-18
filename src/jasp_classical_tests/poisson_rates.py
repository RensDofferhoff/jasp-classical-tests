"""Classical Poisson Rate Tests: `oneSamplePoissonRate`, `twoSamplePoissonRate`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp

from ._common import (
    Alternative,
    coerce_float,
    coerce_int,
    coerce_single_str,
    dataset_has_columns,
    make_footnotes,
    normalize_alternative,
    normalize_ci_level,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
)


# ── QML Option Models ─────────────────────────────────────────────────────────


class OneSamplePoissonRateOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    input_type: Literal["rawData", "summarized"] = Field(default="rawData", alias="inputType")
    count: str = ""
    time: str = ""
    observed_occurrences: int = Field(default=1, alias="observedOccurrences", ge=0)
    interval: float = Field(default=1.0, gt=0.0)
    exact_test: bool = Field(default=True, alias="exactTest")
    normal_approx: bool = Field(default=False, alias="normalApprox")
    test_rate: float = Field(default=1.0, alias="testRate", gt=0.0)
    alternative: Alternative = "two-sided"
    rate_ci: bool = Field(default=False, alias="rateCi")
    conf_level: float = Field(default=0.95, alias="confLevel", gt=0.0, lt=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("count", "time"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in ("confLevel", "conf_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("observedOccurrences", "observed_occurrences"):
            if k in out:
                iv = coerce_int(out[k], 1)
                if iv is not None:
                    out[k] = iv
        for k in ("interval", "testRate", "test_rate"):
            if k in out:
                fv = coerce_float(out[k], None)
                if fv is not None:
                    out[k] = fv
        return out


class TwoSamplePoissonRateOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    input_type: Literal["rawData", "summarized"] = Field(default="rawData", alias="inputType")
    count: str = ""
    group: str = ""
    time: str = ""
    group_one_name: str = Field(default="", alias="groupOneName")
    group_one_occurrences: int = Field(default=1, alias="groupOneOccurrences", ge=0)
    group_one_interval: float = Field(default=1.0, alias="groupOneInterval", gt=0.0)
    group_two_name: str = Field(default="", alias="groupTwoName")
    group_two_occurrences: int = Field(default=1, alias="groupTwoOccurrences", ge=0)
    group_two_interval: float = Field(default=1.0, alias="groupTwoInterval", gt=0.0)
    test_target: Literal["ratio", "difference"] = Field(
        default="difference", alias="testTarget"
    )
    ratio_ci: bool = Field(default=False, alias="ratioCi")
    conf_level: float = Field(default=0.95, alias="confLevel", gt=0.0, lt=1.0)
    ci_method: Literal["exact", "normal"] = Field(default="exact", alias="ciMethod")
    exact_test: bool = Field(default=True, alias="exactTest")
    normal_approx: bool = Field(default=False, alias="normalApprox")
    pooled_se: bool = Field(default=True, alias="pooledSe")
    test_ratio: float = Field(default=1.0, alias="testRatio", gt=0.0)
    test_difference: float = Field(default=0.0, alias="testDifference")
    alternative: Alternative = "two-sided"
    descriptives: bool = True
    descriptive_ci: bool = Field(default=False, alias="descriptiveCi")
    descriptive_conf_level: float = Field(
        default=0.95, alias="descriptiveConfLevel", gt=0.0, lt=1.0
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("count", "group", "time", "groupOneName", "groupTwoName"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in ("confLevel", "conf_level", "descriptiveConfLevel", "descriptive_conf_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in (
            "groupOneOccurrences",
            "group_one_occurrences",
            "groupTwoOccurrences",
            "group_two_occurrences",
        ):
            if k in out:
                iv = coerce_int(out[k], 1)
                if iv is not None:
                    out[k] = iv
        for k in (
            "groupOneInterval",
            "group_one_interval",
            "groupTwoInterval",
            "group_two_interval",
            "testRatio",
            "test_ratio",
            "testDifference",
            "test_difference",
        ):
            if k in out:
                fv = coerce_float(out[k], None)
                if fv is not None:
                    out[k] = fv
        return out


# ── Exact Poisson Helpers (Matching R `stats::poisson.test`) ──────────────────


def _garwood_poisson_ci(
    events: int, time: float, conf_level: float, alternative: Alternative = "two-sided"
) -> tuple[float, float]:
    """Exact Garwood (1936) Poisson CI matching R `stats::poisson.test`."""
    if time <= 0.0 or events < 0:
        return (float("nan"), float("nan"))

    def _p_lower(x: int, alpha: float) -> float:
        return 0.0 if x == 0 else float(stats.gamma.ppf(alpha, a=float(x), scale=1.0))

    def _p_upper(x: int, alpha: float) -> float:
        return float(stats.gamma.ppf(1.0 - alpha, a=float(x + 1), scale=1.0))

    if alternative == "less":
        return (0.0, _p_upper(events, 1.0 - conf_level) / time)
    if alternative == "greater":
        return (_p_lower(events, 1.0 - conf_level) / time, float("inf"))
    alpha = (1.0 - conf_level) / 2.0
    return (_p_lower(events, alpha) / time, _p_upper(events, alpha) / time)


def _exact_one_sample_poisson_pvalue(
    events: int, rate0: float, time: float, alternative: Alternative
) -> float:
    """Exact Poisson p-value matching R `stats::poisson.test` (minimum-likelihood two-sided)."""
    m = rate0 * time
    if alternative == "less":
        return float(stats.poisson.cdf(events, m))
    if alternative == "greater":
        return 1.0 if events == 0 else float(stats.poisson.sf(events - 1, m))

    # two-sided
    if m == 0.0:
        return 1.0 if events == 0 else 0.0
    if events == m:
        return 1.0

    rel_err = 1.0 + 1e-7
    d_target = float(stats.poisson.pmf(events, m)) * rel_err
    if events < m:
        # pmf(i, m) decreases monotonically for i >= ceil(m)
        lo_i = int(math.ceil(m))
        hi_i = max(lo_i + 1, int(math.ceil(2.0 * m - events)))
        while float(stats.poisson.pmf(hi_i, m)) > d_target:
            hi_i *= 2
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if float(stats.poisson.pmf(mid, m)) <= d_target:
                hi_i = mid
            else:
                lo_i = mid + 1
        p_upper = float(stats.poisson.sf(lo_i - 1, m))
        p_lower = float(stats.poisson.cdf(events, m))
        return min(1.0, p_lower + p_upper)

    # events > m: pmf(i, m) increases monotonically for 0 <= i <= floor(m)
    lo_i = 0
    hi_i = int(math.floor(m))
    if float(stats.poisson.pmf(lo_i, m)) > d_target:
        p_lower = 0.0
    else:
        while lo_i < hi_i:
            mid = (lo_i + hi_i + 1) // 2
            if float(stats.poisson.pmf(mid, m)) <= d_target:
                lo_i = mid
            else:
                hi_i = mid - 1
        p_lower = float(stats.poisson.cdf(lo_i, m))
    p_upper = 1.0 if events == 0 else float(stats.poisson.sf(events - 1, m))
    return min(1.0, p_lower + p_upper)


# ── One-Sample Poisson Rate (`oneSamplePoissonRate`) ──────────────────────────


@jasp.step(cache="auto")
def _extract_one_sample_poisson_raw_step(
    sub: jasp.DatasetView, count_col: str, time_col: str
) -> tuple[int, float]:
    df = sub.to_polars()
    c_arr = series_to_numeric(df.get_column(count_col))
    if np.any(np.isinf(c_arr)):
        raise ValueError("Count variable cannot contain Inf values.")
    if np.any(c_arr[np.isfinite(c_arr)] < 0.0):
        raise ValueError("Count variable cannot contain negative values.")

    mask = np.isfinite(c_arr)
    t_arr: np.ndarray | None = None
    if time_col:
        t_arr = series_to_numeric(df.get_column(time_col))
        if np.any(np.isinf(t_arr)):
            raise ValueError("Interval variable cannot contain Inf values.")
        if np.any(t_arr[np.isfinite(t_arr)] < 0.0):
            raise ValueError("Interval variable cannot contain negative values.")
        mask = mask & np.isfinite(t_arr)

    c_fin = c_arr[mask]
    if len(c_fin) == 0:
        raise ValueError("Count variable contains no observed values.")
    events = int(round(float(np.sum(c_fin))))
    time_val = float(np.sum(t_arr[mask])) if t_arr is not None else float(len(c_fin))

    if time_val <= 0.0:
        raise ValueError("Total interval must be positive.")
    return events, time_val


@jasp.step(cache="auto")
def _poisson_one_exact_step(
    events: int, time: float, test_rate: float, alternative: Alternative, conf_level: float
) -> dict[str, Any]:
    p_val = _exact_one_sample_poisson_pvalue(events, test_rate, time, alternative)
    ci_lo, ci_hi = _garwood_poisson_ci(events, time, conf_level, alternative)
    return {
        "method": "Exact",
        "events": int(events),
        "time": float(time),
        "rate": float(events) / float(time),
        "statistic": None,
        "pValue": float(p_val),
        "ciLower": float(ci_lo),
        "ciUpper": float(ci_hi),
    }


@jasp.step(cache="auto")
def _poisson_one_normal_step(
    events: int, time: float, test_rate: float, alternative: Alternative, conf_level: float
) -> dict[str, Any]:
    rate = float(events) / float(time)
    stat = (float(events) - test_rate * time) / math.sqrt(test_rate * time)
    if alternative == "greater":
        p_val = float(stats.norm.sf(stat))
    elif alternative == "less":
        p_val = float(stats.norm.cdf(stat))
    else:
        p_val = float(2.0 * stats.norm.cdf(-abs(stat)))

    alpha = 1.0 - conf_level
    z_crit = float(
        stats.norm.ppf(1.0 - alpha / (2.0 if alternative == "two-sided" else 1.0))
    )
    se = math.sqrt(rate / time)
    if alternative == "two-sided":
        ci_lo = max(0.0, rate - z_crit * se)
        ci_hi = rate + z_crit * se
    elif alternative == "greater":
        ci_lo = max(0.0, rate - z_crit * se)
        ci_hi = float("inf")
    else:
        ci_lo = 0.0
        ci_hi = rate + z_crit * se

    return {
        "method": "Normal approx.",
        "events": int(events),
        "time": float(time),
        "rate": float(rate),
        "statistic": float(stat),
        "pValue": float(p_val),
        "ciLower": float(ci_lo),
        "ciUpper": float(ci_hi),
    }


@jasp.analysis(
    "oneSamplePoissonRate", options_model=OneSamplePoissonRateOptions
)
def one_sample_poisson_rate(
    data: jasp.Dataset, opts: OneSamplePoissonRateOptions
) -> jasp.Report:
    """Classical One-Sample Poisson Rate Test (`oneSamplePoissonRate`)."""
    report = jasp.Report()
    has_any_test = opts.exact_test or opts.normal_approx

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="method", label="Method", type="string"),
        jasp.TableColumn(key="events", label="Occurrences", type="int"),
        jasp.TableColumn(key="time", label="Interval", type="number"),
        jasp.TableColumn(key="rate", label="Rate", type="number"),
    ]
    if opts.normal_approx:
        cols.append(jasp.TableColumn(key="statistic", label="z", type="number"))
    cols.append(jasp.TableColumn(key="pValue", label="p", type="pvalue"))
    if opts.rate_ci:
        ov = f"{int(round(opts.conf_level * 100))}% Confidence Interval"
        cols.append(jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ov))
        cols.append(jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ov))

    if opts.input_type == "rawData":
        req_cols = [opts.count] + ([opts.time] if opts.time else [])
        ready = bool(opts.count) and has_any_test and dataset_has_columns(data, req_cols)
        if not ready:
            report.table("outputTable", "One-Sample Poisson Rate Test", columns=cols, rows=[])
            return report
        sub = data.select(req_cols)
        events, time_val = _extract_one_sample_poisson_raw_step(sub, opts.count, opts.time)
    else:
        if not has_any_test:
            report.table("outputTable", "One-Sample Poisson Rate Test", columns=cols, rows=[])
            return report
        events = int(opts.observed_occurrences)
        time_val = float(opts.interval)

    rows: list[dict[str, Any]] = []
    if opts.exact_test:
        res_ex = _poisson_one_exact_step(
            events, time_val, opts.test_rate, opts.alternative, opts.conf_level
        )
        r_ex: dict[str, Any] = {
            "method": res_ex["method"],
            "events": res_ex["events"],
            "time": res_ex["time"],
            "rate": res_ex["rate"],
            "pValue": res_ex["pValue"],
        }
        if opts.normal_approx:
            r_ex["statistic"] = res_ex["statistic"]
        if opts.rate_ci:
            r_ex["ciLower"] = res_ex["ciLower"]
            r_ex["ciUpper"] = res_ex["ciUpper"]
        rows.append(r_ex)

    if opts.normal_approx:
        res_nm = _poisson_one_normal_step(
            events, time_val, opts.test_rate, opts.alternative, opts.conf_level
        )
        r_nm: dict[str, Any] = {
            "method": res_nm["method"],
            "events": res_nm["events"],
            "time": res_nm["time"],
            "rate": res_nm["rate"],
            "statistic": res_nm["statistic"],
            "pValue": res_nm["pValue"],
        }
        if opts.rate_ci:
            r_nm["ciLower"] = res_nm["ciLower"]
            r_nm["ciUpper"] = res_nm["ciUpper"]
        rows.append(r_nm)

    alt_text = {
        "two-sided": f"Alternative hypothesis: Rate ≠ {opts.test_rate:.4g}.",
        "greater": f"Alternative hypothesis: Rate > {opts.test_rate:.4g}.",
        "less": f"Alternative hypothesis: Rate < {opts.test_rate:.4g}.",
    }[opts.alternative]

    report.table(
        "outputTable",
        "One-Sample Poisson Rate Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes([alt_text]),
    )
    return report


# ── Two-Sample Poisson Rate (`twoSamplePoissonRate`) ──────────────────────────


class PoissonGroupSummary(BaseModel):
    name: str
    events: int
    time: float
    rate: float


@jasp.step(cache="auto")
def _extract_two_sample_poisson_raw_step(
    sub: jasp.DatasetView, count_col: str, group_col: str, time_col: str
) -> list[PoissonGroupSummary]:
    df = sub.to_polars()
    g_series = df.get_column(group_col)
    g_labels = series_to_factor_labels(g_series)
    c_arr = series_to_numeric(df.get_column(count_col))
    if np.any(np.isinf(c_arr)):
        raise ValueError("Count variable cannot contain Inf values.")
    if np.any(c_arr[np.isfinite(c_arr)] < 0.0):
        raise ValueError("Count variable cannot contain negative values.")

    mask = np.isfinite(c_arr)
    t_arr: np.ndarray | None = None
    if time_col:
        t_arr = series_to_numeric(df.get_column(time_col))
        if np.any(np.isinf(t_arr)):
            raise ValueError("Interval variable cannot contain Inf values.")
        if np.any(t_arr[np.isfinite(t_arr)] < 0.0):
            raise ValueError("Interval variable cannot contain negative values.")
        mask = mask & np.isfinite(t_arr)

    lvls = sorted_levels(g_labels, g_series)
    if len(lvls) != 2:
        raise ValueError(
            f"Grouping variable must have exactly 2 levels (found {len(lvls)}: {lvls})."
        )

    out: list[PoissonGroupSummary] = []
    for lv in lvls:
        g_mask = np.array([gl == lv for gl in g_labels], dtype=bool) & mask
        c_fin = c_arr[g_mask]
        if len(c_fin) == 0:
            raise ValueError(f"Group '{lv}' has no finite observations.")
        events = int(round(float(np.sum(c_fin))))
        t_val = float(np.sum(t_arr[g_mask])) if t_arr is not None else float(len(c_fin))
        if t_val <= 0.0:
            raise ValueError(f"Group '{lv}' must have positive total interval.")
        out.append(
            PoissonGroupSummary(
                name=lv,
                events=events,
                time=t_val,
                rate=float(events) / t_val,
            )
        )
    return out


@jasp.step(cache="auto")
def _poisson_group_exact_ci_step(
    events: int, time: float, conf_level: float
) -> tuple[float, float]:
    return _garwood_poisson_ci(events, time, conf_level, "two-sided")


@jasp.step(cache="auto")
def _poisson_two_ratio_step(
    g1: PoissonGroupSummary,
    g2: PoissonGroupSummary,
    test_ratio: float,
    alternative: Alternative,
    conf_level: float,
    ci_method: Literal["exact", "normal"],
    want_exact: bool,
    want_normal: bool,
    want_ci: bool,
) -> dict[str, Any]:
    x1, x2 = g1.events, g2.events
    t1, t2 = g1.time, g2.time
    n_tot = x1 + x2
    p0 = test_ratio * t1 / (test_ratio * t1 + t2)
    if x1 == 0 and x2 == 0:
        effect = float("nan")
    else:
        effect = g1.rate / g2.rate if g2.rate > 0.0 else float("inf")

    exact_ci = (float("nan"), float("nan"))
    if want_ci and ci_method == "exact":
        if n_tot == 0:
            exact_ci = (0.0, float("inf"))
        else:
            res_ci = stats.binomtest(x1, n_tot, p=p0, alternative=alternative)
            ci = res_ci.proportion_ci(confidence_level=float(conf_level), method="exact")
            lo_p, hi_p = float(ci.low), float(ci.high)
            lo_r = (lo_p / (1.0 - lo_p)) * (t2 / t1) if lo_p < 1.0 else float("inf")
            hi_r = (hi_p / (1.0 - hi_p)) * (t2 / t1) if hi_p < 1.0 else float("inf")
            exact_ci = (lo_r, hi_r)

    wald_ci = (float("nan"), float("nan"))
    wald_warn: str | None = None
    if want_ci and ci_method == "normal":
        if x1 == 0 or x2 == 0:
            wald_warn = "Warning: Normal approximation CI for ratio requires both event counts > 0."
        else:
            alpha = 1.0 - conf_level
            z_c = float(
                stats.norm.ppf(1.0 - alpha / (2.0 if alternative == "two-sided" else 1.0))
            )
            log_rat = math.log(g1.rate / g2.rate)
            se_lr = math.sqrt(1.0 / x1 + 1.0 / x2)
            if alternative == "two-sided":
                wald_ci = (math.exp(log_rat - z_c * se_lr), math.exp(log_rat + z_c * se_lr))
            elif alternative == "greater":
                wald_ci = (math.exp(log_rat - z_c * se_lr), float("inf"))
            else:
                wald_ci = (0.0, math.exp(log_rat + z_c * se_lr))

    chosen_ci = exact_ci if ci_method == "exact" else wald_ci
    rows: list[dict[str, Any]] = []
    if want_exact:
        if n_tot == 0:
            p_ex = 1.0
        else:
            p_ex = float(stats.binomtest(x1, n_tot, p=p0, alternative=alternative).pvalue)
        rows.append(
            {
                "method": "Exact",
                "rate1": g1.rate,
                "rate2": g2.rate,
                "effect": effect,
                "statistic": None,
                "pValue": p_ex,
                "ciLower": chosen_ci[0],
                "ciUpper": chosen_ci[1],
            }
        )
    if want_normal:
        if n_tot == 0:
            raise ValueError("Normal approximation requires at least one observed event.")
        p_hat = float(x1) / float(n_tot)
        stat = (p_hat - p0) / math.sqrt(p0 * (1.0 - p0) / float(n_tot))
        if alternative == "greater":
            p_nm = float(stats.norm.sf(stat))
        elif alternative == "less":
            p_nm = float(stats.norm.cdf(stat))
        else:
            p_nm = float(2.0 * stats.norm.cdf(-abs(stat)))
        rows.append(
            {
                "method": "Normal approximation",
                "rate1": g1.rate,
                "rate2": g2.rate,
                "effect": effect,
                "statistic": float(stat),
                "pValue": p_nm,
                "ciLower": chosen_ci[0],
                "ciUpper": chosen_ci[1],
            }
        )

    return {"rows": rows, "warnings": [wald_warn] if wald_warn else []}


@jasp.step(cache="auto")
def _poisson_two_diff_step(
    g1: PoissonGroupSummary,
    g2: PoissonGroupSummary,
    test_diff: float,
    alternative: Alternative,
    conf_level: float,
    ci_method: Literal["exact", "normal"],
    pooled_se: bool,
    want_exact: bool,
    want_normal: bool,
    want_ci: bool,
) -> dict[str, Any]:
    x1, x2 = g1.events, g2.events
    t1, t2 = g1.time, g2.time
    r1, r2 = g1.rate, g2.rate
    diff = r1 - r2

    def _mover_ci() -> tuple[float, float]:
        if alternative == "two-sided":
            l1, u1 = _garwood_poisson_ci(x1, t1, conf_level, "two-sided")
            l2, u2 = _garwood_poisson_ci(x2, t2, conf_level, "two-sided")
            return (
                diff - math.sqrt((r1 - l1) ** 2 + (u2 - r2) ** 2),
                diff + math.sqrt((u1 - r1) ** 2 + (r2 - l2) ** 2),
            )
        if alternative == "greater":
            l1, _ = _garwood_poisson_ci(x1, t1, conf_level, "greater")
            _, u2 = _garwood_poisson_ci(x2, t2, conf_level, "less")
            return (diff - math.sqrt((r1 - l1) ** 2 + (u2 - r2) ** 2), float("inf"))
        _, u1 = _garwood_poisson_ci(x1, t1, conf_level, "less")
        l2, _ = _garwood_poisson_ci(x2, t2, conf_level, "greater")
        return (float("-inf"), diff + math.sqrt((u1 - r1) ** 2 + (r2 - l2) ** 2))

    def _wald_ci() -> tuple[float, float]:
        se_unp = math.sqrt(r1 / t1 + r2 / t2)
        alpha = 1.0 - conf_level
        z_c = float(
            stats.norm.ppf(1.0 - alpha / (2.0 if alternative == "two-sided" else 1.0))
        )
        if alternative == "two-sided":
            return (diff - z_c * se_unp, diff + z_c * se_unp)
        if alternative == "greater":
            return (diff - z_c * se_unp, float("inf"))
        return (float("-inf"), diff + z_c * se_unp)

    chosen_ci = (_mover_ci() if ci_method == "exact" else _wald_ci()) if want_ci else (float("nan"), float("nan"))
    notes: list[str] = []
    rows: list[dict[str, Any]] = []

    if want_exact:
        if test_diff != 0.0:
            notes.append(
                "Exact test for the difference is only available when the hypothesized difference is 0."
            )
        else:
            p0 = t1 / (t1 + t2)
            n_tot = x1 + x2
            if n_tot == 0:
                p_ex = 1.0
            else:
                p_ex = float(stats.binomtest(x1, n_tot, p=p0, alternative=alternative).pvalue)
            rows.append(
                {
                    "method": "Exact",
                    "rate1": r1,
                    "rate2": r2,
                    "effect": diff,
                    "statistic": None,
                    "pValue": p_ex,
                    "ciLower": chosen_ci[0],
                    "ciUpper": chosen_ci[1],
                }
            )

    if want_normal:
        pooled_rate = float(x1 + x2) / (t1 + t2)
        se_pooled = math.sqrt(pooled_rate * (1.0 / t1 + 1.0 / t2))
        se_unpooled = math.sqrt(r1 / t1 + r2 / t2)
        se = se_pooled if pooled_se else se_unpooled
        if pooled_se and test_diff != 0.0:
            notes.append(
                f"Warning: The pooled standard error assumes a hypothesized difference of 0, but the hypothesized difference is {test_diff:.4g}. Select the unpooled standard error instead."
            )
        if not math.isfinite(se) or se == 0.0:
            raise ValueError(
                "Normal approximation for the difference could not be computed (zero standard error)."
            )
        stat = (diff - test_diff) / se
        if alternative == "greater":
            p_nm = float(stats.norm.sf(stat))
        elif alternative == "less":
            p_nm = float(stats.norm.cdf(stat))
        else:
            p_nm = float(2.0 * stats.norm.cdf(-abs(stat)))
        rows.append(
            {
                "method": "Normal approximation",
                "rate1": r1,
                "rate2": r2,
                "effect": diff,
                "statistic": float(stat),
                "pValue": p_nm,
                "ciLower": chosen_ci[0],
                "ciUpper": chosen_ci[1],
            }
        )

    return {"rows": rows, "warnings": notes}


@jasp.analysis(
    "twoSamplePoissonRate", options_model=TwoSamplePoissonRateOptions
)
def two_sample_poisson_rate(
    data: jasp.Dataset, opts: TwoSamplePoissonRateOptions
) -> jasp.Report:
    """Classical Two-Sample Poisson Rate Test (`twoSamplePoissonRate`)."""
    report = jasp.Report()
    has_any_test = opts.exact_test or opts.normal_approx
    is_diff = opts.test_target == "difference"
    effect_title = "Difference" if is_diff else "Ratio"

    desc_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="groupName", label="Group", type="string"),
        jasp.TableColumn(key="events", label="Occurrences", type="int"),
        jasp.TableColumn(key="time", label="Interval", type="number"),
        jasp.TableColumn(key="rate", label="Rate", type="number"),
    ]
    if opts.descriptive_ci:
        ov_d = f"{int(round(opts.descriptive_conf_level * 100))}% Confidence Interval"
        desc_cols.append(jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ov_d))
        desc_cols.append(jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ov_d))

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="method", label="Method", type="string"),
        jasp.TableColumn(key="rate1", label="Rate₁", type="number"),
        jasp.TableColumn(key="rate2", label="Rate₂", type="number"),
        jasp.TableColumn(key="effect", label=effect_title, type="number"),
    ]
    if opts.normal_approx:
        main_cols.append(jasp.TableColumn(key="statistic", label="z", type="number"))
    main_cols.append(jasp.TableColumn(key="pValue", label="p", type="pvalue"))
    if opts.ratio_ci:
        ov_m = f"{int(round(opts.conf_level * 100))}% CI on {effect_title}"
        main_cols.append(jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ov_m))
        main_cols.append(jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ov_m))

    if opts.input_type == "rawData":
        req_cols = [opts.count, opts.group] + ([opts.time] if opts.time else [])
        ready = (
            bool(opts.count)
            and bool(opts.group)
            and has_any_test
            and dataset_has_columns(data, req_cols)
        )
        if not ready:
            if opts.descriptives:
                report.table(
                    "descriptivesTable", "Descriptive Statistics", columns=desc_cols, rows=[]
                )
            report.table(
                "outputTable", "Two-Sample Poisson Rate Test", columns=main_cols, rows=[]
            )
            return report
        sub = data.select(req_cols)
        groups = _extract_two_sample_poisson_raw_step(sub, opts.count, opts.group, opts.time)
    else:
        if not has_any_test:
            if opts.descriptives:
                report.table(
                    "descriptivesTable", "Descriptive Statistics", columns=desc_cols, rows=[]
                )
            report.table(
                "outputTable", "Two-Sample Poisson Rate Test", columns=main_cols, rows=[]
            )
            return report
        n1 = opts.group_one_name if opts.group_one_name else "Group 1"
        n2 = opts.group_two_name if opts.group_two_name else "Group 2"
        groups = [
            PoissonGroupSummary(
                name=n1,
                events=opts.group_one_occurrences,
                time=opts.group_one_interval,
                rate=float(opts.group_one_occurrences) / opts.group_one_interval,
            ),
            PoissonGroupSummary(
                name=n2,
                events=opts.group_two_occurrences,
                time=opts.group_two_interval,
                rate=float(opts.group_two_occurrences) / opts.group_two_interval,
            ),
        ]

    g1, g2 = groups[0], groups[1]

    if opts.descriptives:
        d_rows: list[dict[str, Any]] = []
        for g in (g1, g2):
            r: dict[str, Any] = {
                "groupName": g.name,
                "events": g.events,
                "time": g.time,
                "rate": g.rate,
            }
            if opts.descriptive_ci:
                lo, hi = _poisson_group_exact_ci_step(
                    g.events, g.time, opts.descriptive_conf_level
                )
                r["ciLower"] = lo
                r["ciUpper"] = hi
            d_rows.append(r)
        d_fns = (
            ["Confidence interval for λ based on the exact Poisson distribution."]
            if opts.descriptive_ci
            else []
        )
        report.table(
            "descriptivesTable",
            "Descriptive Statistics",
            columns=desc_cols,
            rows=d_rows,
            footnotes=make_footnotes(d_fns),
        )

    if is_diff:
        res_out = _poisson_two_diff_step(
            g1,
            g2,
            opts.test_difference,
            opts.alternative,
            opts.conf_level,
            opts.ci_method,
            opts.pooled_se,
            opts.exact_test,
            opts.normal_approx,
            opts.ratio_ci,
        )
    else:
        res_out = _poisson_two_ratio_step(
            g1,
            g2,
            opts.test_ratio,
            opts.alternative,
            opts.conf_level,
            opts.ci_method,
            opts.exact_test,
            opts.normal_approx,
            opts.ratio_ci,
        )

    main_rows: list[dict[str, Any]] = []
    for raw_r in res_out["rows"]:
        row_obj: dict[str, Any] = {
            "method": raw_r["method"],
            "rate1": raw_r["rate1"],
            "rate2": raw_r["rate2"],
            "effect": raw_r["effect"],
            "pValue": raw_r["pValue"],
        }
        if opts.normal_approx:
            row_obj["statistic"] = raw_r["statistic"]
        if opts.ratio_ci:
            row_obj["ciLower"] = raw_r["ciLower"]
            row_obj["ciUpper"] = raw_r["ciUpper"]
        main_rows.append(row_obj)

    fns: list[str] = list(res_out["warnings"])
    if main_rows:
        if is_diff:
            d0 = opts.test_difference
            fns.append(
                {
                    "two-sided": f"H₁: Rate₁ − Rate₂ ≠ {d0:.4g}.",
                    "greater": f"H₁: Rate₁ − Rate₂ > {d0:.4g}.",
                    "less": f"H₁: Rate₁ − Rate₂ < {d0:.4g}.",
                }[opts.alternative]
            )
            if opts.ratio_ci:
                if opts.ci_method == "exact":
                    fns.append(
                        "Confidence interval for the difference based on the MOVER method combining exact single-rate Poisson intervals (Zou & Donner, 2008)."
                    )
                else:
                    fns.append(
                        "Confidence interval for the difference based on the unpooled standard-error normal approximation."
                    )
        else:
            r0 = opts.test_ratio
            fns.append(
                {
                    "two-sided": f"H₁: Rate₁/Rate₂ ≠ {r0:.4g}.",
                    "greater": f"H₁: Rate₁/Rate₂ > {r0:.4g}.",
                    "less": f"H₁: Rate₁/Rate₂ < {r0:.4g}.",
                }[opts.alternative]
            )
            if opts.ratio_ci:
                if opts.ci_method == "exact":
                    fns.append(
                        "Confidence interval for the ratio based on the exact conditional Poisson method (matching the exact test)."
                    )
                else:
                    fns.append(
                        "Confidence interval for the ratio based on the Wald approximation for the log rate-ratio; the accompanying normal-approximation test uses a conditional binomial score statistic."
                    )
        fns.append(f"Group 1 = {g1.name}; Group 2 = {g2.name}.")

    report.table(
        "outputTable",
        "Two-Sample Poisson Rate Test",
        columns=main_cols,
        rows=main_rows,
        footnotes=make_footnotes(fns),
    )
    return report
