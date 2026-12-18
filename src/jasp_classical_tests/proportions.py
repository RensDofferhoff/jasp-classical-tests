"""Classical Proportions Tests: `singleProportion`, `twoProportions`, `multipleProportions`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp

from ._common import (
    Alternative,
    build_binom_descriptives_plot,
    build_horizontal_bar_plot,
    clean_id,
    clopper_pearson_ci,
    coerce_single_str,
    coerce_str_list,
    dataset_has_columns,
    display_name,
    make_footnotes,
    normalize_alternative,
    normalize_ci_level,
    parse_formula_num,
    raw_formula_str,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
    vovk_sellke_mpr,
)


# ── QML Option Models ─────────────────────────────────────────────────────────


class SingleProportionOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variables: list[str] = Field(default_factory=list)
    counts: str = ""
    test_value: Any = Field(default="0.5", alias="testValue")
    alternative: Alternative = "two-sided"
    ci: bool = False
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "variables" in out:
            out["variables"] = coerce_str_list(out["variables"])
        if "counts" in out:
            out["counts"] = coerce_single_str(out["counts"])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in ("ciLevel", "ci_level", "descriptivesPlotCiLevel", "descriptives_plot_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class TwoProportionsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factor: str = ""
    successes: str = ""
    sample_size: str = Field(default="", alias="sampleSize")
    alternative: Alternative = "two-sided"
    chi_squared_test: bool = Field(default=True, alias="chiSquaredTest")
    fisher_test: bool = Field(default=False, alias="fisherTest")
    ci: bool = True
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    relative_risk: bool = Field(default=False, alias="relativeRisk")
    odds_ratio: bool = Field(default=False, alias="oddsRatio")
    continuity_correction: bool = Field(default=False, alias="continuityCorrection")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    descriptives_display: Literal["counts", "proportions"] = Field(
        default="counts", alias="descriptivesDisplay"
    )
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_table_ci: bool = Field(default=False, alias="descriptivesTableCi")
    descriptives_table_ci_level: float = Field(
        default=0.95, alias="descriptivesTableCiLevel", gt=0.0, lt=1.0
    )
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci: bool = Field(default=True, alias="descriptivesPlotCi")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("factor", "successes", "sampleSize", "sample_size"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        if "alternative" in out:
            out["alternative"] = normalize_alternative(out["alternative"])
        for k in (
            "ciLevel",
            "ci_level",
            "descriptivesTableCiLevel",
            "descriptives_table_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class MultipleProportionsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factor: str = ""
    successes: str = ""
    sample_size: str = Field(default="", alias="sampleSize")
    continuity_correction: bool = Field(default=False, alias="continuityCorrection")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    descriptives_display: Literal["counts", "proportions"] = Field(
        default="counts", alias="descriptivesDisplay"
    )
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_table_ci: bool = Field(default=False, alias="descriptivesTableCi")
    descriptives_table_ci_level: float = Field(
        default=0.95, alias="descriptivesTableCiLevel", gt=0.0, lt=1.0
    )
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci: bool = Field(default=True, alias="descriptivesPlotCi")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("factor", "successes", "sampleSize", "sample_size"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        for k in (
            "descriptivesTableCiLevel",
            "descriptives_table_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


# ── Single Proportion (`singleProportion`) ────────────────────────────────────


@jasp.step(cache="auto")
def _binom_test_step(
    counts: int, n_tot: int, test_val: float, alt_scipy: Alternative
) -> dict[str, Any]:
    res = stats.binomtest(k=int(counts), n=int(n_tot), p=float(test_val), alternative=alt_scipy)
    return {
        "counts": int(counts),
        "total": int(n_tot),
        "proportion": float(counts) / float(n_tot),
        "p": float(res.pvalue),
    }


@jasp.step(cache="auto")
def _binom_ci_step(
    counts: int, n_tot: int, test_val: float, alt_scipy: Alternative, ci_level: float
) -> tuple[float, float]:
    res = stats.binomtest(k=int(counts), n=int(n_tot), p=float(test_val), alternative=alt_scipy)
    ci = res.proportion_ci(confidence_level=float(ci_level), method="exact")
    return (float(ci.low), float(ci.high))


@jasp.analysis("singleProportion", options_model=SingleProportionOptions)
def single_proportion(data: jasp.Dataset, opts: SingleProportionOptions) -> jasp.Report:
    """Classical One Proportion / Binomial Test (`singleProportion`)."""
    report = jasp.Report()
    vars_list = opts.variables
    cols_needed = [*vars_list, opts.counts] if opts.counts else list(vars_list)
    if not vars_list or not dataset_has_columns(data, cols_needed):
        report.callout(
            "hint",
            "Select one or more categorical variables to run the Binomial Test.",
            level="info",
            title="Binomial Test",
        )
        return report

    test_val = parse_formula_num(opts.test_value, 0.5, "testValue")
    test_str = raw_formula_str(opts.test_value, test_val)
    if not math.isfinite(test_val) or test_val < 0.0 or test_val > 1.0:
        raise ValueError("Test value must be between 0 and 1.")
    if test_val == 1.0 and opts.alternative == "greater":
        raise ValueError("Cannot test the hypothesis that the proportion is greater than 1.")
    if test_val == 0.0 and opts.alternative == "less":
        raise ValueError("Cannot test the hypothesis that the proportion is less than 0.")

    df = data.select(cols_needed).to_polars()

    counts_arr: np.ndarray | None = None
    if opts.counts:
        c_raw = series_to_numeric(df.get_column(opts.counts))
        keep_c = np.isfinite(c_raw)
        if not np.any(keep_c):
            raise ValueError("The counts variable contains no observed values.")
        c_valid = c_raw[keep_c]
        if np.any(c_valid < 0.0) or np.any(c_valid != np.round(c_valid)):
            raise ValueError("Invalid counts: counts variable must contain non-negative integers.")
        df = df.filter(pl.Series("__keep_c", keep_c.tolist()))
        counts_arr = np.round(c_valid).astype(np.int64)

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="variable", label="Variable", type="string"),
        jasp.TableColumn(key="level", label="Level", type="string"),
        jasp.TableColumn(key="counts", label="Counts", type="int"),
        jasp.TableColumn(key="total", label="Total", type="int"),
        jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.vovk_sellke:
        cols.append(jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number"))
    if opts.ci:
        ov = f"{100.0 * opts.ci_level:g}% CI for Proportion"
        cols.append(jasp.TableColumn(key="lower_ci", label="Lower", type="number", overtitle=ov))
        cols.append(jasp.TableColumn(key="upper_ci", label="Upper", type="number", overtitle=ov))

    rows: list[dict[str, Any]] = []
    plot_payloads: list[dict[str, Any]] = []

    for idx, var in enumerate(vars_list, start=1):
        v_disp = display_name(data, var)
        series = df.get_column(var)
        labels_raw = series_to_factor_labels(series)

        if counts_arr is None:
            labels = [v for v in labels_raw if v is not None]
            n_tot = len(labels)
            lvls = sorted_levels(labels, series)
            if n_tot == 0 or not lvls:
                raise ValueError(f"Variable '{v_disp}' has no valid factor levels.")
            cnt_by_lvl = {lv: sum(1 for item in labels if item == lv) for lv in lvls}
        else:
            pairs = [
                (lv, int(c))
                for lv, c in zip(labels_raw, counts_arr.tolist())
                if lv is not None
            ]
            lvls = sorted_levels([lv for lv, _ in pairs], series)
            n_tot = sum(c for _, c in pairs)
            if n_tot <= 0 or not lvls:
                raise ValueError(f"Variable '{v_disp}' has no valid observed counts.")
            cnt_by_lvl = {
                lv: sum(c for item_lv, c in pairs if item_lv == lv) for lv in lvls
            }

        p_props: list[float] = []
        p_lo: list[float] = []
        p_hi: list[float] = []
        for lv in lvls:
            cnt = int(cnt_by_lvl[lv])
            res = _binom_test_step(cnt, n_tot, test_val, opts.alternative)
            row_obj: dict[str, Any] = {
                "variable": v_disp,
                "level": lv,
                "counts": res["counts"],
                "total": res["total"],
                "proportion": res["proportion"],
                "p": res["p"],
            }
            if opts.vovk_sellke:
                row_obj["vovk_sellke"] = vovk_sellke_mpr(res["p"])
            if opts.ci:
                lo, hi = _binom_ci_step(cnt, n_tot, test_val, opts.alternative, opts.ci_level)
                row_obj["lower_ci"] = lo
                row_obj["upper_ci"] = hi
            rows.append(row_obj)

            if opts.descriptives_plot:
                plo, phi = _binom_ci_step(
                    cnt, n_tot, test_val, "two-sided", opts.descriptives_plot_ci_level
                )
                p_props.append(res["proportion"])
                p_lo.append(plo)
                p_hi.append(phi)

        if opts.descriptives_plot:
            plot_payloads.append(
                {
                    "id": f"plots/descriptives_{idx}_{clean_id(v_disp)}",
                    "title": f"Descriptives Plot — {v_disp}",
                    "var_disp": v_disp,
                    "lvls": lvls,
                    "props": p_props,
                    "lo": p_lo,
                    "hi": p_hi,
                }
            )

    fn_texts: list[str] = []
    if opts.vovk_sellke:
        fn_texts.append(
            "* Vovk-Sellke Maximum p-Ratio: 1/(-e p log(p)) for p <= 0.37 (Sellke, Bayarri, & Berger, 2001)."
        )
    if opts.alternative == "less":
        fn_texts.append(
            f"For all tests, the alternative hypothesis specifies that the proportion is less than {test_str}."
        )
    elif opts.alternative == "greater":
        fn_texts.append(
            f"For all tests, the alternative hypothesis specifies that the proportion is greater than {test_str}."
        )
    else:
        fn_texts.append(f"Proportions tested against value: {test_str}.")

    report.table(
        "binomialTable",
        "Binomial Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(fn_texts),
    )

    for pl_info in plot_payloads:
        spec = build_binom_descriptives_plot(
            levels=pl_info["lvls"],
            props=pl_info["props"],
            ci_lo=pl_info["lo"],
            ci_hi=pl_info["hi"],
            test_value=test_val,
            var_label=pl_info["var_disp"],
            ci_level=opts.descriptives_plot_ci_level,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            pl_info["id"],
            pl_info["title"],
            spec,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    return report


# ── Shared Proportions Reshaping & Tests (`twoProportions`, `multipleProportions`) ─


class ProportionsGroupData(BaseModel):
    levels: list[str]
    successes: list[int]
    sample_sizes: list[int]
    n_removed: int
    factor_disp: str


def _aggregate_proportions_data(
    data: jasp.Dataset,
    factor_col: str,
    succ_col: str,
    size_col: str,
) -> ProportionsGroupData | None:
    if not factor_col or not succ_col:
        return None
    req_cols = [factor_col, succ_col] + ([size_col] if size_col else [])
    if not dataset_has_columns(data, req_cols):
        return None

    df = data.select(req_cols).to_polars()
    factor_disp = display_name(data, factor_col)
    if df.height == 0:
        return None

    f_series = df.get_column(factor_col)
    f_raw = series_to_factor_labels(f_series)
    s_raw = series_to_numeric(df.get_column(succ_col))
    n_raw = series_to_numeric(df.get_column(size_col)) if size_col else None

    keep_mask: list[bool] = []
    for i in range(df.height):
        ok = f_raw[i] is not None and math.isfinite(s_raw[i])
        if n_raw is not None:
            ok = ok and math.isfinite(n_raw[i])
        keep_mask.append(ok)

    n_removed = sum(1 for k in keep_mask if not k)
    f_clean = [v for v, k in zip(f_raw, keep_mask) if k]
    s_clean = s_raw[np.array(keep_mask, dtype=bool)]
    n_clean = n_raw[np.array(keep_mask, dtype=bool)] if n_raw is not None else None

    if len(f_clean) == 0:
        return ProportionsGroupData(
            levels=[],
            successes=[],
            sample_sizes=[],
            n_removed=n_removed,
            factor_disp=factor_disp,
        )

    levels = sorted_levels(f_clean, f_series)
    is_individual = len(levels) != len(f_clean)

    if is_individual:
        if size_col:
            raise ValueError(
                "No sample size should be provided when the individual successes for each factor level are specified."
            )
        # Validate binary outcome (e.g. 0/1 or two distinct values)
        succ_series = df.filter(pl.Series("__k", keep_mask)).get_column(succ_col)
        succ_labels = series_to_factor_labels(succ_series)
        uniq_succ = sorted_levels(succ_labels, succ_series)
        if len(uniq_succ) != 2:
            raise ValueError(
                "The successes variable must have exactly two levels when the sample size is not specified."
            )
        target_level = uniq_succ[1]
        succ_counts: list[int] = []
        size_counts: list[int] = []
        for lv in levels:
            idx_lv = [i for i, fl in enumerate(f_clean) if fl == lv]
            cnt_s = sum(1 for i in idx_lv if succ_labels[i] == target_level)
            succ_counts.append(int(cnt_s))
            size_counts.append(int(len(idx_lv)))
    else:
        if not size_col:
            return None
        assert n_clean is not None
        # Re-order according to sorted factor levels (matching R table / factor order)
        by_lvl = {f_clean[i]: (float(s_clean[i]), float(n_clean[i])) for i in range(len(f_clean))}
        succ_vals = [by_lvl[lv][0] for lv in levels]
        size_vals = [by_lvl[lv][1] for lv in levels]
        if any(not math.isfinite(v) or v < 0.0 for v in succ_vals + size_vals):
            raise ValueError("Successes and sample size must be finite and non-negative.")
        if any(v != round(v) for v in succ_vals):
            raise ValueError("Invalid successes: variable must contain only integer values.")
        if any(v != round(v) for v in size_vals):
            raise ValueError("Invalid sample size: variable must contain only integer values.")
        succ_counts = [int(round(v)) for v in succ_vals]
        size_counts = [int(round(v)) for v in size_vals]

    if any(n < 1 for n in size_counts):
        raise ValueError("Invalid sample size: each group must contain at least one observation.")
    if any(s > n for s, n in zip(succ_counts, size_counts)):
        raise ValueError("The sample size must be at least as large as the number of successes.")

    return ProportionsGroupData(
        levels=levels,
        successes=succ_counts,
        sample_sizes=size_counts,
        n_removed=n_removed,
        factor_disp=factor_disp,
    )


@jasp.step(cache="auto")
def _prop_test_step(
    successes: list[int],
    sample_sizes: list[int],
    alternative: Alternative = "two-sided",
    correct: bool = False,
    conf_level: float = 0.95,
) -> dict[str, Any]:
    """Exact R `stats::prop.test` implementation for 2 or k >= 2 groups."""
    x = np.asarray(successes, dtype=np.float64)
    n = np.asarray(sample_sizes, dtype=np.float64)
    k = len(x)
    est = x / n
    df = k - 1
    eff_alt: Alternative = "two-sided" if k > 2 else alternative

    yates = 0.5 if (correct and k <= 2) else 0.0
    ci_lo = float("nan")
    ci_hi = float("nan")
    if k == 2:
        delta = float(est[0] - est[1])
        inv_sum = float(1.0 / n[0] + 1.0 / n[1])
        yates = min(yates, abs(delta) / inv_sum) if inv_sum > 0 else 0.0
        z_crit = float(
            stats.norm.ppf((1.0 + conf_level) / 2.0)
            if eff_alt == "two-sided"
            else stats.norm.ppf(conf_level)
        )
        se_diff = math.sqrt(float(np.sum(est * (1.0 - est) / n)))
        width = z_crit * se_diff + yates * inv_sum
        if eff_alt == "two-sided":
            ci_lo = max(delta - width, -1.0)
            ci_hi = min(delta + width, 1.0)
        elif eff_alt == "greater":
            ci_lo = max(delta - width, -1.0)
            ci_hi = 1.0
        else:
            ci_lo = -1.0
            ci_hi = min(delta + width, 1.0)

    p_pool = float(np.sum(x) / np.sum(n))
    obs = np.column_stack([x, n - x])
    exp = np.column_stack([n * p_pool, n * (1.0 - p_pool)])
    small_expected = bool(np.any(exp < 5.0))

    if p_pool <= 0.0 or p_pool >= 1.0:
        stat = float("nan")
        p_val = float("nan")
    else:
        stat = float(np.sum((np.abs(obs - exp) - yates) ** 2 / exp))
        if eff_alt == "two-sided":
            p_val = float(stats.chi2.sf(stat, df))
        else:
            delta = float(est[0] - est[1])
            z_stat = math.copysign(math.sqrt(max(stat, 0.0)), delta) if delta != 0.0 else 0.0
            p_val = (
                float(stats.norm.cdf(z_stat))
                if eff_alt == "less"
                else float(stats.norm.sf(z_stat))
            )

    return {
        "statistic": stat,
        "df": int(df),
        "p": p_val,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "small_expected": small_expected,
    }


@jasp.step(cache="auto")
def _fisher_test_step(
    x1: int, n1: int, x2: int, n2: int, alternative: Alternative, conf_level: float
) -> dict[str, Any]:
    tbl = [[int(x1), int(n1 - x1)], [int(x2), int(n2 - x2)]]
    res_p = stats.fisher_exact(tbl, alternative=alternative)
    res_or = stats.contingency.odds_ratio(tbl, kind="conditional")
    ci = res_or.confidence_interval(confidence_level=float(conf_level))
    return {
        "p": float(res_p.pvalue),
        "odds_ratio": float(res_or.statistic),
        "ci_lo": float(ci.low),
        "ci_hi": float(ci.high),
    }


@jasp.step(cache="auto")
def _mp_binom_ci_step(
    successes: list[int], sample_sizes: list[int], ci_level: float
) -> list[tuple[float, float]]:
    return [clopper_pearson_ci(s, n, ci_level, "two-sided") for s, n in zip(successes, sample_sizes)]


def _missing_rows_note(n_removed: int) -> str | None:
    if n_removed <= 0:
        return None
    if n_removed == 1:
        return "1 row with missing values was removed."
    return f"{n_removed} rows with missing values were removed."


def _add_descriptives_outputs(
    report: jasp.Report,
    pdata: ProportionsGroupData,
    *,
    display: Literal["counts", "proportions"],
    show_table: bool,
    table_ci: bool,
    table_ci_level: float,
    show_plot: bool,
    plot_ci: bool,
    plot_ci_level: float,
) -> None:
    as_counts = display == "counts"
    shows_props = not as_counts

    if show_table:
        with_ci = table_ci and shows_props
        cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="level", label=pdata.factor_disp or "Factor", type="string"),
            jasp.TableColumn(
                key="observed",
                label="Observed",
                type="int" if as_counts else "number",
            ),
            jasp.TableColumn(key="size", label="Sample size", type="int"),
        ]
        if with_ci:
            ov = f"{100.0 * table_ci_level:g}% Confidence Interval"
            cols.append(jasp.TableColumn(key="lowerCI", label="Lower", type="number", overtitle=ov))
            cols.append(jasp.TableColumn(key="upperCI", label="Upper", type="number", overtitle=ov))

        cis = (
            _mp_binom_ci_step(pdata.successes, pdata.sample_sizes, table_ci_level)
            if with_ci
            else None
        )
        rows: list[dict[str, Any]] = []
        for idx, (lv, s, n) in enumerate(zip(pdata.levels, pdata.successes, pdata.sample_sizes)):
            r: dict[str, Any] = {
                "level": lv,
                "observed": int(s) if as_counts else float(s) / float(n),
                "size": int(n),
            }
            if with_ci and cis is not None:
                r["lowerCI"] = cis[idx][0]
                r["upperCI"] = cis[idx][1]
            rows.append(r)

        fns: list[str] = []
        if with_ci:
            fns.append(
                "Confidence intervals are for θ (the population proportion), based on independent binomial distributions (Clopper-Pearson)."
            )
        mr = _missing_rows_note(pdata.n_removed)
        if mr:
            fns.append(mr)
        report.table(
            "descriptivesTable",
            "Descriptives",
            columns=cols,
            rows=rows,
            footnotes=make_footnotes(fns),
        )

    if show_plot:
        with_p_ci = plot_ci and shows_props
        vals = [
            float(s) if as_counts else float(s) / float(n)
            for s, n in zip(pdata.successes, pdata.sample_sizes)
        ]
        lo_vals: list[float] | None = None
        hi_vals: list[float] | None = None
        if with_p_ci:
            p_cis = _mp_binom_ci_step(pdata.successes, pdata.sample_sizes, plot_ci_level)
            lo_vals = [c[0] for c in p_cis]
            hi_vals = [c[1] for c in p_cis]
        y_lbl = "Observed counts" if as_counts else "Observed proportions"
        chart = build_horizontal_bar_plot(
            categories=pdata.levels,
            values=vals,
            ci_lower=lo_vals,
            ci_upper=hi_vals,
            x_label=pdata.factor_disp or "Factor",
            y_label=y_lbl,
            ci_level=plot_ci_level,
            is_proportion=not as_counts,
            width=480,
            height=320,
        )
        report.plot("descriptivesPlot", "Descriptives Plot", chart, width=480, height=320)


# ── Two Proportions (`twoProportions`) ────────────────────────────────────────


@jasp.analysis("twoProportions", options_model=TwoProportionsOptions)
def two_proportions(data: jasp.Dataset, opts: TwoProportionsOptions) -> jasp.Report:
    """Classical Test of Two Proportions (`twoProportions`)."""
    report = jasp.Report()

    pdata = _aggregate_proportions_data(data, opts.factor, opts.successes, opts.sample_size)
    ready = pdata is not None and len(pdata.levels) == 2

    if pdata is not None and len(pdata.levels) > 0 and len(pdata.levels) != 2:
        raise ValueError("This analysis requires the factor to have exactly two levels.")

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="test", label="Test", type="string"),
        jasp.TableColumn(key="statistic", label="Statistic", type="number"),
        jasp.TableColumn(key="df", label="df", type="int"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vovkSellke", label="VS-MPR*", type="number"))

    es_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="measure", label="", type="string"),
        jasp.TableColumn(key="estimate", label="Estimate", type="number"),
    ]
    if opts.ci:
        ov = f"{100.0 * opts.ci_level:g}% Confidence Interval"
        es_cols.append(jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ov))
        es_cols.append(jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ov))

    if not ready or pdata is None:
        report.table("mainTable", "Test of Two Proportions", columns=main_cols, rows=[])
        report.table("effectSizeTable", "Effect Sizes", columns=es_cols, rows=[])
        return report

    x1, x2 = pdata.successes[0], pdata.successes[1]
    n1, n2 = pdata.sample_sizes[0], pdata.sample_sizes[1]
    p1 = x1 / n1
    p2 = x2 / n2
    group_note = f"Group 1 = {pdata.levels[0]}; Group 2 = {pdata.levels[1]}."
    missing_note = _missing_rows_note(pdata.n_removed)

    main_rows: list[dict[str, Any]] = []
    main_fns: list[str] = []
    if opts.vovk_sellke:
        main_fns.append(
            "* Vovk-Sellke Maximum p-Ratio: Based on a two-sided p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001)."
        )

    if opts.chi_squared_test:
        chi_res = _prop_test_step(
            pdata.successes,
            pdata.sample_sizes,
            alternative=opts.alternative,
            correct=opts.continuity_correction,
            conf_level=opts.ci_level,
        )
        chi_row: dict[str, Any] = {
            "test": "χ²",
            "statistic": chi_res["statistic"],
            "df": chi_res["df"],
            "p": chi_res["p"],
        }
        if opts.vovk_sellke:
            chi_row["vovkSellke"] = vovk_sellke_mpr(chi_res["p"])
        main_rows.append(chi_row)

    fish_res = (
        _fisher_test_step(x1, n1, x2, n2, opts.alternative, opts.ci_level)
        if opts.fisher_test
        else None
    )
    if opts.fisher_test and fish_res is not None:
        f_row: dict[str, Any] = {
            "test": "Fisher's exact",
            "statistic": None,
            "df": None,
            "p": fish_res["p"],
        }
        if opts.vovk_sellke:
            f_row["vovkSellke"] = vovk_sellke_mpr(fish_res["p"])
        main_rows.append(f_row)

    if main_rows:
        main_fns.append(group_note)
        if missing_note:
            main_fns.append(missing_note)

    report.table(
        "mainTable",
        "Test of Two Proportions",
        columns=main_cols,
        rows=main_rows,
        footnotes=make_footnotes(main_fns),
    )

    # Effect sizes
    diff_res = _prop_test_step(
        pdata.successes,
        pdata.sample_sizes,
        alternative="two-sided",
        correct=opts.continuity_correction,
        conf_level=opts.ci_level,
    )
    es_rows: list[dict[str, Any]] = []
    es_fns: list[str] = []

    def _make_es_row(
        measure: str, est: float, lo: float | None, hi: float | None
    ) -> dict[str, Any]:
        r: dict[str, Any] = {"measure": measure, "estimate": est}
        if opts.ci:
            r["lower"] = lo
            r["upper"] = hi
        return r

    es_rows.append(
        _make_es_row(
            "Difference (p₁ − p₂)",
            p1 - p2,
            diff_res["ci_lo"] if opts.ci else None,
            diff_res["ci_hi"] if opts.ci else None,
        )
    )

    z_crit = float(stats.norm.ppf(1.0 - (1.0 - opts.ci_level) / 2.0)) if opts.ci else float("nan")

    if opts.relative_risk:
        rr = (p1 / p2) if p2 > 0.0 else (float("inf") if p1 > 0.0 else float("nan"))
        valid_rr = x1 > 0 and x2 > 0
        if opts.ci and valid_rr and rr > 0.0 and math.isfinite(rr):
            se_log_rr = math.sqrt((1.0 - p1) / x1 + (1.0 - p2) / x2)
            rr_lo = math.exp(math.log(rr) - z_crit * se_log_rr)
            rr_hi = math.exp(math.log(rr) + z_crit * se_log_rr)
        else:
            rr_lo, rr_hi = None, None
            if opts.ci and not valid_rr:
                es_fns.append(
                    "Warning: The relative-risk confidence interval is undefined when a success count is zero."
                )
        es_rows.append(_make_es_row("Relative risk", rr, rr_lo, rr_hi))

    if opts.odds_ratio:
        denom_or = x2 * (n1 - x1)
        numer_or = x1 * (n2 - x2)
        or_val = (
            float(numer_or) / float(denom_or)
            if denom_or > 0
            else (float("inf") if numer_or > 0 else float("nan"))
        )
        valid_or = x1 > 0 and x2 > 0 and (n1 - x1) > 0 and (n2 - x2) > 0
        if opts.ci and valid_or and or_val > 0.0 and math.isfinite(or_val):
            se_log_or = math.sqrt(1.0 / x1 + 1.0 / (n1 - x1) + 1.0 / x2 + 1.0 / (n2 - x2))
            or_lo = math.exp(math.log(or_val) - z_crit * se_log_or)
            or_hi = math.exp(math.log(or_val) + z_crit * se_log_or)
        else:
            or_lo, or_hi = None, None
            if opts.ci and not valid_or:
                es_fns.append(
                    "Warning: The odds-ratio confidence interval is undefined when a cell count is zero."
                )
        es_rows.append(_make_es_row("Odds ratio", or_val, or_lo, or_hi))

    if opts.fisher_test and fish_res is not None:
        es_rows.append(
            _make_es_row(
                "Odds ratio (Fisher's exact)",
                fish_res["odds_ratio"],
                fish_res["ci_lo"] if opts.ci else None,
                fish_res["ci_hi"] if opts.ci else None,
            )
        )

    es_fns.append(group_note)
    if missing_note:
        es_fns.append(missing_note)

    report.table(
        "effectSizeTable",
        "Effect Sizes",
        columns=es_cols,
        rows=es_rows,
        footnotes=make_footnotes(es_fns),
    )

    if opts.descriptives_table or opts.descriptives_plot:
        _add_descriptives_outputs(
            report,
            pdata,
            display=opts.descriptives_display,
            show_table=opts.descriptives_table,
            table_ci=opts.descriptives_table_ci,
            table_ci_level=opts.descriptives_table_ci_level,
            show_plot=opts.descriptives_plot,
            plot_ci=opts.descriptives_plot_ci,
            plot_ci_level=opts.descriptives_plot_ci_level,
        )

    return report


# ── Multiple Proportions (`multipleProportions`) ──────────────────────────────


@jasp.analysis("multipleProportions", options_model=MultipleProportionsOptions)
def multiple_proportions(
    data: jasp.Dataset, opts: MultipleProportionsOptions
) -> jasp.Report:
    """Classical Test of Equal Proportions across >= 2 Groups (`multipleProportions`)."""
    report = jasp.Report()

    pdata = _aggregate_proportions_data(data, opts.factor, opts.successes, opts.sample_size)
    ready = pdata is not None and len(pdata.levels) >= 2

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="chisq", label="χ²", type="number"),
        jasp.TableColumn(key="df", label="df", type="int"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.vovk_sellke:
        main_cols.append(jasp.TableColumn(key="vovkSellke", label="VS-MPR*", type="number"))

    if not ready or pdata is None:
        report.table("mainTable", "Test of Equal Proportions", columns=main_cols, rows=[])
        return report

    res = _prop_test_step(
        pdata.successes,
        pdata.sample_sizes,
        alternative="two-sided",
        correct=opts.continuity_correction,
        conf_level=0.95,
    )
    row: dict[str, Any] = {
        "chisq": res["statistic"],
        "df": res["df"],
        "p": res["p"],
    }
    if opts.vovk_sellke:
        row["vovkSellke"] = vovk_sellke_mpr(res["p"])

    fns: list[str] = []
    if opts.vovk_sellke:
        fns.append(
            "* Vovk-Sellke Maximum p-Ratio: Based on a two-sided p-value, the maximum possible odds in favor of H₁ over H₀ equals 1/(-e p log(p)) for p ≤ .37 (Sellke, Bayarri, & Berger, 2001)."
        )
    if res["small_expected"]:
        fns.append("Warning: Chi-squared approximation may be incorrect.")
    mr = _missing_rows_note(pdata.n_removed)
    if mr:
        fns.append(mr)

    report.table(
        "mainTable",
        "Test of Equal Proportions",
        columns=main_cols,
        rows=[row],
        footnotes=make_footnotes(fns),
    )

    if opts.descriptives_table or opts.descriptives_plot:
        _add_descriptives_outputs(
            report,
            pdata,
            display=opts.descriptives_display,
            show_table=opts.descriptives_table,
            table_ci=opts.descriptives_table_ci,
            table_ci_level=opts.descriptives_table_ci_level,
            show_plot=opts.descriptives_plot,
            plot_ci=opts.descriptives_plot_ci,
            plot_ci_level=opts.descriptives_plot_ci_level,
        )

    return report
