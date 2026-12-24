"""Classical Variance Tests: `singleVariance`, `multipleVariances`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import optimize, stats

import jasp
import jasp_graphs as jg

from ._common import (
    Alternative,
    build_boxplot,
    clean_id,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    dataset_has_columns,
    display_name,
    load_indexed_frame,
    make_footnotes,
    normalize_alternative,
    normalize_ci_level,
    series_to_factor_labels,
    series_to_numeric,
    shapiro_wilk_safe,
    sorted_levels,
    unwrap_qml,
)


# ── QML Option Models ─────────────────────────────────────────────────────────


class SummarizedGroupItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    group_name: str = Field(default="", alias="groupName")
    variance: float = Field(default=1.0, gt=0.0)
    n: int = Field(default=2, ge=2)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        raw = unwrap_qml(data)
        if not isinstance(raw, dict):
            return raw
        out = dict(raw)
        if "groupName" in out:
            out["groupName"] = coerce_single_str(out["groupName"])
        if "variance" in out:
            fv = coerce_float(out["variance"], 1.0)
            if fv is not None:
                out["variance"] = fv
        if "n" in out:
            iv = coerce_int(out["n"], 2)
            if iv is not None:
                out["n"] = iv
        return out


class SingleVarianceOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    input_type: Literal["rawData", "summarized"] = Field(default="rawData", alias="inputType")
    dependent: list[str] = jasp.Vars(min_numeric_levels=2)
    sample_variance: float = Field(default=1.0, alias="sampleVariance", gt=0.0)
    sample_size: int = Field(default=2, alias="sampleSize", ge=2)
    test_variance: float = Field(default=1.0, alias="testVariance", gt=0.0)
    alternative: Alternative = "two-sided"
    normality_test: bool = Field(default=False, alias="normalityTest")
    qq_plot: bool = Field(default=False, alias="qqPlot")
    var_estimate: bool = Field(default=False, alias="varEstimate")
    variance_ci: bool = Field(default=False, alias="varianceCi")
    sd_estimate: bool = Field(default=False, alias="sdEstimate")
    sd_ci: bool = Field(default=False, alias="sdCi")
    conf_level: float = Field(default=0.95, alias="confLevel", gt=0.0, lt=1.0)
    ci_method: Literal["chiSquare", "bonett", "bootstrap"] = Field(
        default="chiSquare", alias="ciMethod"
    )
    bootstrap_samples: int = Field(default=1000, alias="bootstrapSamples", ge=100)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1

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
        for k in ("confLevel", "conf_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("sampleVariance", "sample_variance", "testVariance", "test_variance"):
            if k in out:
                fv = coerce_float(out[k], None)
                if fv is not None:
                    out[k] = fv
        for k in ("sampleSize", "sample_size", "bootstrapSamples", "bootstrap_samples", "seed"):
            if k in out:
                iv = coerce_int(out[k], None)
                if iv is not None:
                    out[k] = iv
        return out


class MultipleVariancesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    input_type: Literal["rawData", "summarized"] = Field(default="rawData", alias="inputType")
    dependent: list[str] = Field(default_factory=list)
    factor: str = ""
    summarized_groups: list[SummarizedGroupItem] = Field(
        default_factory=list, alias="summarizedGroups"
    )
    # QML ComponentsList rowTemplate nested controls (present in multipleVariances.qml)
    group_name_template: str | None = Field(default=None, alias="groupName")
    variance_template: float | None = Field(default=None, alias="variance")
    n_template: int | None = Field(default=None, alias="n")

    f_test: bool = Field(default=False, alias="fTest")
    levene_test: bool = Field(default=True, alias="leveneTest")
    bonett_test: bool = Field(default=False, alias="bonettTest")
    bartlett_test: bool = Field(default=False, alias="bartlettTest")
    normality_test: bool = Field(default=False, alias="normalityTest")
    qq_plot: bool = Field(default=False, alias="qqPlot")
    descriptives: bool = False
    variance_ci: bool = Field(default=False, alias="varianceCi")
    sd_ci: bool = Field(default=False, alias="sdCi")
    variance_ratio_ci: bool = Field(default=False, alias="varianceRatioCi")
    ratio_ci_method: Literal["fTest", "bonett"] = Field(
        default="fTest", alias="ratioCiMethod"
    )
    conf_level: float = Field(default=0.95, alias="confLevel", gt=0.0, lt=1.0)
    ci_method: Literal["chiSquare", "bonett", "bootstrap"] = Field(
        default="chiSquare", alias="ciMethod"
    )
    bootstrap_samples: int = Field(default=1000, alias="bootstrapSamples", ge=100)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    box_plot: bool = Field(default=False, alias="boxPlot")
    var_ratio_plot: bool = Field(default=False, alias="varRatioPlot")
    var_estimate_plot: bool = Field(default=False, alias="varEstimatePlot")
    rain_cloud_plot: bool = Field(default=False, alias="rainCloudPlot")
    rain_cloud_plot_horizontal: bool = Field(
        default=False, alias="rainCloudPlotHorizontal"
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "dependent" in out:
            out["dependent"] = coerce_str_list(out["dependent"])
        if "factor" in out:
            out["factor"] = coerce_single_str(out["factor"])
        if "summarizedGroups" in out:
            raw_sg = unwrap_qml(out["summarizedGroups"])
            if isinstance(raw_sg, list):
                out["summarizedGroups"] = raw_sg
        for k in ("confLevel", "conf_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("bootstrapSamples", "bootstrap_samples", "seed"):
            if k in out:
                iv = coerce_int(out[k], None)
                if iv is not None:
                    out[k] = iv
        return out


# ── Shared Variance CI & Bonett Helpers ───────────────────────────────────────


def _chi_square_variance_ci(
    variance: float, df: int, conf_level: float, alternative: Alternative = "two-sided"
) -> tuple[float, float]:
    """Exact chi-square variance CI matching `.chiSquareVarianceCiSV`."""
    if df < 1 or not math.isfinite(variance) or variance <= 0.0:
        return (float("nan"), float("nan"))
    if alternative == "greater":
        lo = df * variance / float(stats.chi2.ppf(conf_level, df))
        return (lo, float("inf"))
    if alternative == "less":
        hi = df * variance / float(stats.chi2.ppf(1.0 - conf_level, df))
        return (0.0, hi)
    alpha = (1.0 - conf_level) / 2.0
    lo = df * variance / float(stats.chi2.ppf(1.0 - alpha, df))
    hi = df * variance / float(stats.chi2.ppf(alpha, df))
    return (lo, hi)


def _bonett_variance_ci(
    x: np.ndarray, conf_level: float, alternative: Alternative = "two-sided"
) -> tuple[float, float]:
    """Bonett (2006) trimmed-kurtosis variance CI matching `.varCi(..., method='bonett')`."""
    n = len(x)
    if n < 4:
        raise ValueError("Bonett variance confidence interval requires at least 4 observations.")
    eff_conf = conf_level if alternative == "two-sided" else 1.0 - 2.0 * (1.0 - conf_level)
    z = float(stats.norm.ppf(1.0 - (1.0 - eff_conf) / 2.0))
    if n <= z:
        raise ValueError("Sample size is too small for Bonett confidence interval.")

    correction = n / (n - z)
    est = float(np.var(x, ddof=1))
    if est <= 0.0:
        raise ValueError("Bonett confidence interval requires positive sample variance.")

    if n == 4:
        trimmed_mean = float(np.median(x))
    else:
        trim_prop = 1.0 / (2.0 * math.sqrt(n - 4.0))
        k = int(math.floor(trim_prop * n))
        xs = np.sort(x)
        trimmed_mean = float(np.mean(xs[k : n - k])) if k > 0 else float(np.mean(xs))
    ss2 = float(np.sum((x - float(np.mean(x))) ** 2))
    if ss2 <= 0.0:
        raise ValueError("Bonett confidence interval requires positive variance.")
    kurtosis = n * float(np.sum((x - trimmed_mean) ** 4)) / (ss2**2)
    inner = (kurtosis - (n - 3.0) / n) / (n - 1.0)
    if inner < 0.0:
        raise ValueError("Bonett confidence interval could not be computed.")
    se = correction * math.sqrt(inner)
    lo = math.exp(math.log(correction * est) - z * se)
    hi = math.exp(math.log(correction * est) + z * se)
    if alternative == "greater":
        return (lo, float("inf"))
    if alternative == "less":
        return (0.0, hi)
    return (lo, hi)


def _boot_norm_inter(t_arr: np.ndarray, alpha_val: float) -> float:
    """Normal-scale order-statistic interpolation matching `boot:::norm.inter`."""
    tstar = np.sort(t_arr[np.isfinite(t_arr)])
    r_cnt = len(tstar)
    rk = (r_cnt + 1) * float(alpha_val)
    k = int(math.trunc(rk))
    if k <= 0:
        return float(tstar[0])
    if k >= r_cnt:
        return float(tstar[r_cnt - 1])
    if float(k) == rk:
        return float(tstar[k - 1])
    z_a = float(stats.norm.ppf(alpha_val))
    z_k = float(stats.norm.ppf(k / (r_cnt + 1)))
    z_k1 = float(stats.norm.ppf((k + 1) / (r_cnt + 1)))
    tk = float(tstar[k - 1])
    tk1 = float(tstar[k])
    return float(tk + (z_a - z_k) / (z_k1 - z_k) * (tk1 - tk))


def _bca_bootstrap_variance_ci(
    x: np.ndarray,
    conf_level: float,
    alternative: Alternative = "two-sided",
    *,
    n_boot: int = 1000,
    seed: int = 1,
) -> tuple[float, float]:
    """Deterministic BCa bootstrap CI for sample variance matching `boot::boot.ci(..., type='bca')`."""
    n = len(x)
    if n < 3:
        raise ValueError("Bootstrap variance CI requires at least 3 observations.")
    t0 = float(np.var(x, ddof=1))
    rng = np.random.default_rng(int(seed))

    boot_vals = np.empty(n_boot, dtype=np.float64)
    counts = np.empty((n_boot, n), dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        jasp.check_cancelled()
        end = min(start + chunk, n_boot)
        m = end - start
        idx = rng.integers(0, n, size=(m, n))
        boot_vals[start:end] = np.var(x[idx], axis=1, ddof=1)
        row_offsets = np.arange(m, dtype=np.int64)[:, None] * n
        counts[start:end] = (
            np.bincount((idx + row_offsets).ravel(), minlength=m * n).reshape(m, n)
        )

    fin_mask = np.isfinite(boot_vals)
    valid = boot_vals[fin_mask]
    f_valid = counts[fin_mask]
    r_cnt = len(valid)
    if r_cnt < 10:
        return (float("nan"), float("nan"))

    # Match `boot::empinf`: use regression (`type='reg'`) when R >= n, else jackknife
    if r_cnt >= n:
        x_reg = (f_valid / float(n))[:, 1:]
        design = np.column_stack([np.ones(r_cnt, dtype=np.float64), x_reg])
        beta, *_ = np.linalg.lstsq(design, valid, rcond=None)
        inf_vals = np.zeros(n, dtype=np.float64)
        inf_vals[1:] = beta[1:]
        inf_vals = inf_vals - float(np.mean(inf_vals))
    else:
        mu = float(np.mean(x))
        ss_tot = float(np.sum((x - mu) ** 2))
        jack_vals = np.maximum(
            (ss_tot - (n / (n - 1.0)) * (x - mu) ** 2) / (n - 2.0), 0.0
        )
        inf_vals = (n - 1.0) * (float(np.mean(jack_vals)) - jack_vals)

    eff_conf = conf_level if alternative == "two-sided" else 1.0 - 2.0 * (1.0 - conf_level)
    alpha = 1.0 - eff_conf
    q_lo = 0.5 * alpha
    q_hi = 1.0 - 0.5 * alpha

    prop_less = float(np.mean(valid < t0))
    if 0.0 < prop_less < 1.0:
        w = float(stats.norm.ppf(prop_less))
        denom = 6.0 * (float(np.sum(inf_vals**2)) ** 1.5)
        a = float(np.sum(inf_vals**3)) / denom if denom > 1e-15 else 0.0
        za_lo = float(stats.norm.ppf(q_lo))
        za_hi = float(stats.norm.ppf(q_hi))
        d_lo = 1.0 - a * (w + za_lo)
        d_hi = 1.0 - a * (w + za_hi)
        if abs(d_lo) > 1e-12 and abs(d_hi) > 1e-12:
            p_lo = float(stats.norm.cdf(w + (w + za_lo) / d_lo))
            p_hi = float(stats.norm.cdf(w + (w + za_hi) / d_hi))
            lo = _boot_norm_inter(valid, p_lo)
            hi = _boot_norm_inter(valid, p_hi)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                lo = _boot_norm_inter(valid, q_lo)
                hi = _boot_norm_inter(valid, q_hi)
        else:
            lo = _boot_norm_inter(valid, q_lo)
            hi = _boot_norm_inter(valid, q_hi)
    else:
        lo = _boot_norm_inter(valid, q_lo)
        hi = _boot_norm_inter(valid, q_hi)

    if alternative == "greater":
        return (lo, float("inf"))
    if alternative == "less":
        return (0.0, hi)
    return (lo, hi)


def _compute_var_ci_dispatch(
    *,
    x: np.ndarray | None,
    variance: float,
    n: int,
    method: Literal["chiSquare", "bonett", "bootstrap"],
    conf_level: float,
    alternative: Alternative,
    bootstrap_samples: int,
    seed: int,
) -> tuple[float, float]:
    if method == "chiSquare" or x is None:
        return _chi_square_variance_ci(variance, n - 1, conf_level, alternative)
    if method == "bonett":
        return _bonett_variance_ci(x, conf_level, alternative)
    return _bca_bootstrap_variance_ci(
        x, conf_level, alternative, n_boot=bootstrap_samples, seed=seed
    )


def _variance_ci_footnotes(
    input_type: Literal["rawData", "summarized"],
    requested_method: Literal["chiSquare", "bonett", "bootstrap"],
    bootstrap_samples: int,
    min_n: int,
) -> list[str]:
    eff_method = requested_method if input_type == "rawData" else "chiSquare"
    notes: list[str] = []
    if eff_method == "chiSquare":
        notes.append("Confidence intervals are χ² intervals.")
    elif eff_method == "bonett":
        notes.append("Confidence intervals are based on Bonett's method.")
    else:
        notes.append(
            f"Confidence intervals are BCa bootstrap intervals based on {bootstrap_samples} replicates."
        )

    if input_type != "rawData" and requested_method != "chiSquare":
        notes.append(
            "Bonett's method and the bootstrap require the raw observations, so the χ² interval is used for summarized data."
        )

    if eff_method == "bootstrap" and min_n < 20:
        notes.append(
            "Bootstrap intervals for a variance can under-cover in small samples; Bonett's interval is preferable here."
        )
    return notes


# ── Single Variance (`singleVariance`) ────────────────────────────────────────


def _two_sided_pvalue_sv(stat: float, df: int) -> float:
    """Exact two-sided chi-square p-value matching `.twoSidedPValueSV` / `DescTools::VarTest`."""
    mode = df - 2.0
    if mode <= 0.0:
        return float(stats.chi2.sf(stat, df))
    if stat <= 0.0:
        return 0.0
    if stat == mode:
        return 1.0

    log_stat = math.log(stat)

    def _log_dens_diff(u: float) -> float:
        return (df / 2.0 - 1.0) * (u - log_stat) - (math.exp(u) - stat) / 2.0

    log_mode = math.log(mode)
    if stat > mode:
        lo = log_mode - 1.0
        while lo > -745.0 and _log_dens_diff(lo) >= 0.0:
            lo = max(-745.0, lo * 2.0 if lo < -1.0 else lo - 4.0)
        if _log_dens_diff(lo) >= 0.0:
            return min(1.0, float(stats.chi2.sf(stat, df)))
        u = float(optimize.brentq(_log_dens_diff, lo, log_mode, xtol=1e-12, maxiter=200))
        p = float(stats.chi2.sf(stat, df) + stats.chi2.cdf(math.exp(u), df))
    else:
        hi = log_mode + 1.0
        while hi < 709.0 and _log_dens_diff(hi) >= 0.0:
            hi = min(709.0, hi + max(2.0, hi - log_mode))
        if _log_dens_diff(hi) >= 0.0:
            return min(1.0, float(stats.chi2.cdf(stat, df)))
        u = float(optimize.brentq(_log_dens_diff, log_mode, hi, xtol=1e-12, maxiter=200))
        p = float(stats.chi2.cdf(stat, df) + stats.chi2.sf(math.exp(u), df))

    return min(1.0, p)


@jasp.step(cache="auto")
def _sv_compute_test_step(
    variance: float,
    n: int,
    test_variance: float,
    alternative: Alternative,
) -> dict[str, Any]:
    df = int(n - 1)
    chi_square = float(df) * variance / test_variance
    if alternative == "two-sided":
        p_val = _two_sided_pvalue_sv(chi_square, df)
    elif alternative == "greater":
        p_val = float(stats.chi2.sf(chi_square, df))
    else:
        p_val = float(stats.chi2.cdf(chi_square, df))
    return {
        "varEst": float(variance),
        "sdEst": math.sqrt(variance),
        "chiSquare": float(chi_square),
        "df": df,
        "pValue": p_val,
    }


def _sv_compute_ci_raw_impl(
    sub: jasp.DatasetView,
    col: str,
    method: Literal["chiSquare", "bonett", "bootstrap"],
    conf_level: float,
    alternative: Alternative,
    bootstrap_samples: int | None,
    seed: int | None,
) -> tuple[float, float]:
    df = sub.to_polars()
    x = series_to_numeric(df.get_column(col))
    x = x[np.isfinite(x)]
    var_est = float(np.var(x, ddof=1))
    return _compute_var_ci_dispatch(
        x=x,
        variance=var_est,
        n=len(x),
        method=method,
        conf_level=conf_level,
        alternative=alternative,
        bootstrap_samples=(bootstrap_samples if bootstrap_samples is not None else 1000),
        seed=(seed if seed is not None else 1),
    )


@jasp.step(cache="auto")
def _sv_compute_ci_raw_step(
    sub: jasp.DatasetView,
    col: str,
    method: Literal["chiSquare", "bonett", "bootstrap"],
    conf_level: float,
    alternative: Alternative,
) -> tuple[float, float]:
    return _sv_compute_ci_raw_impl(sub, col, method, conf_level, alternative, None, None)


@jasp.step(cache="always")
def _sv_compute_ci_boot_step(
    sub: jasp.DatasetView,
    col: str,
    conf_level: float,
    alternative: Alternative,
    bootstrap_samples: int,
    seed: int,
) -> tuple[float, float]:
    return _sv_compute_ci_raw_impl(
        sub, col, "bootstrap", conf_level, alternative, bootstrap_samples, seed
    )


@jasp.step(cache="auto")
def _sv_normality_step(sub: jasp.DatasetView, col: str) -> dict[str, Any]:
    df = sub.to_polars()
    x = series_to_numeric(df.get_column(col))
    x = x[np.isfinite(x)]
    w, p = shapiro_wilk_safe(x - float(np.mean(x)) if len(x) > 0 else x)
    return {
        "W": w,
        "pValue": p,
        "out_of_range": len(x) < 3 or len(x) > 5000,
    }


@jasp.analysis("singleVariance", options_model=SingleVarianceOptions)
def single_variance(data: jasp.Dataset, opts: SingleVarianceOptions) -> jasp.Report:
    """Classical Single Variance Test (`singleVariance`)."""
    report = jasp.Report()
    show_var_ci = opts.var_estimate and opts.variance_ci
    show_sd_ci = opts.sd_estimate and opts.sd_ci
    want_ci = show_var_ci or show_sd_ci

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="varName", label="Variable", type="string"),
    ]
    if opts.var_estimate:
        cols.append(jasp.TableColumn(key="varEst", label="Variance", type="number"))
    if opts.sd_estimate:
        cols.append(jasp.TableColumn(key="sdEst", label="Std. deviation", type="number"))
    cols.extend(
        [
            jasp.TableColumn(key="chiSquare", label="χ²", type="number"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="pValue", label="p", type="pvalue"),
        ]
    )
    pct = int(round(opts.conf_level * 100))
    if show_var_ci:
        ov_v = f"{pct}% Confidence Interval (Variance)"
        cols.append(jasp.TableColumn(key="ciLower", label="Lower", type="number", overtitle=ov_v))
        cols.append(jasp.TableColumn(key="ciUpper", label="Upper", type="number", overtitle=ov_v))
    if show_sd_ci:
        ov_s = f"{pct}% Confidence Interval (Std. Deviation)"
        cols.append(
            jasp.TableColumn(key="sdCiLower", label="Lower", type="number", overtitle=ov_s)
        )
        cols.append(
            jasp.TableColumn(key="sdCiUpper", label="Upper", type="number", overtitle=ov_s)
        )

    entries: list[dict[str, Any]] = []
    if opts.input_type == "rawData":
        if not opts.dependent or not dataset_has_columns(data, opts.dependent):
            report.table("outputTable", "Single Variance Test", columns=cols, rows=[])
            return report
        for col in opts.dependent:
            disp = display_name(data, col)
            sub = data.select([col])
            arr = series_to_numeric(sub.to_polars().get_column(col))
            if np.any(np.isinf(arr)):
                raise ValueError(f"Variable '{disp}' contains Inf values.")
            fin = arr[np.isfinite(arr)]
            n = len(fin)
            if n >= 2:
                v = float(np.var(fin, ddof=1))
                if v == 0.0:
                    raise ValueError(f"Variable '{disp}' has zero variance.")
            else:
                v = float("nan")
            entries.append({"col": col, "disp": disp, "sub": sub, "n": n, "variance": v})
    else:
        entries.append(
            {
                "col": "",
                "disp": "",
                "sub": None,
                "n": int(opts.sample_size),
                "variance": float(opts.sample_variance),
            }
        )

    rows: list[dict[str, Any]] = []
    fns: list[str] = []
    valid_ns: list[int] = []
    eff_seed = int(opts.seed) if opts.set_seed else 1

    for entry in entries:
        if entry["n"] < 2:
            fns.append(
                f"Warning: {entry['disp']} has too few observations after removing missing values."
            )
            continue
        valid_ns.append(entry["n"])
        res = _sv_compute_test_step(
            entry["variance"], entry["n"], opts.test_variance, opts.alternative
        )
        row: dict[str, Any] = {
            "varName": entry["disp"],
            "chiSquare": res["chiSquare"],
            "df": res["df"],
            "pValue": res["pValue"],
        }
        if opts.var_estimate:
            row["varEst"] = res["varEst"]
        if opts.sd_estimate:
            row["sdEst"] = res["sdEst"]

        if want_ci:
            if opts.input_type == "rawData":
                if opts.ci_method == "bootstrap":
                    if opts.set_seed:
                        ci_lo, ci_hi = _sv_compute_ci_boot_step(
                            entry["sub"],
                            entry["col"],
                            opts.conf_level,
                            opts.alternative,
                            opts.bootstrap_samples,
                            eff_seed,
                        )
                    else:
                        ci_lo, ci_hi = _sv_compute_ci_raw_impl(
                            entry["sub"],
                            entry["col"],
                            "bootstrap",
                            opts.conf_level,
                            opts.alternative,
                            opts.bootstrap_samples,
                            1,
                        )
                else:
                    ci_lo, ci_hi = _sv_compute_ci_raw_step(
                        entry["sub"],
                        entry["col"],
                        opts.ci_method,
                        opts.conf_level,
                        opts.alternative,
                    )
            else:
                ci_lo, ci_hi = _chi_square_variance_ci(
                    entry["variance"], entry["n"] - 1, opts.conf_level, opts.alternative
                )
            if show_var_ci:
                row["ciLower"] = ci_lo
                row["ciUpper"] = ci_hi
            if show_sd_ci:
                row["sdCiLower"] = math.sqrt(max(ci_lo, 0.0)) if math.isfinite(ci_lo) else ci_lo
                row["sdCiUpper"] = math.sqrt(max(ci_hi, 0.0)) if math.isfinite(ci_hi) else ci_hi
        rows.append(row)

    if rows:
        if want_ci:
            fns.extend(
                _variance_ci_footnotes(
                    opts.input_type,
                    opts.ci_method,
                    opts.bootstrap_samples,
                    min(valid_ns) if valid_ns else 0,
                )
            )
        fns.append(
            {
                "two-sided": f"For all tests, the alternative hypothesis is that the variance is not equal to {opts.test_variance:.10g}.",
                "greater": f"For all tests, the alternative hypothesis is that the variance is greater than {opts.test_variance:.10g}.",
                "less": f"For all tests, the alternative hypothesis is that the variance is less than {opts.test_variance:.10g}.",
            }[opts.alternative]
        )

    report.table(
        "outputTable",
        "Single Variance Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(fns),
    )

    if opts.input_type == "rawData" and (opts.normality_test or opts.qq_plot):
        if opts.normality_test:
            norm_res = [_sv_normality_step(e["sub"], e["col"]) for e in entries]
            norm_rows = [
                {"varName": e["disp"], "W": r["W"], "pValue": r["pValue"]}
                for e, r in zip(entries, norm_res)
            ]
            norm_fns = ["Significant results suggest a deviation from normality."]
            if any(r["out_of_range"] for r in norm_res):
                norm_fns.append(
                    "Shapiro-Wilk normality test requires between 3 and 5000 observations."
                )
            report.table(
                "assumptionChecks/normalityTest",
                "Test of Normality (Shapiro-Wilk)",
                columns=[
                    jasp.TableColumn(key="varName", label="Residuals", type="string"),
                    jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                    jasp.TableColumn(key="pValue", label="p", type="pvalue", symbol="p"),
                ],
                rows=norm_rows,
                footnotes=make_footnotes(norm_fns),
            )

        if opts.qq_plot:
            raw_qq = load_indexed_frame(data.select(opts.dependent))
            for e in entries:
                cid = clean_id(e["disp"])
                with report.optional(
                    f"assumptionChecks/qqPlots/{cid}", title=f"Q-Q Plot — {e['disp']}"
                ):
                    arr = series_to_numeric(raw_qq.get_column(e["col"]))
                    rids_all = raw_qq.get_column("_row_id").to_list()
                    mask = np.isfinite(arr)
                    vals = arr[mask]
                    rids = [r for r, ok in zip(rids_all, mask.tolist()) if ok]
                    if len(vals) < 3 or float(np.std(vals, ddof=1)) == 0.0:
                        report.callout(
                            f"assumptionChecks/qqPlots/{cid}",
                            f"{e['disp']} has insufficient or constant observations for a Q-Q plot.",
                            level="warning",
                            title=f"Q-Q Plot — {e['disp']}",
                        )
                    else:
                        report.plot(
                            f"assumptionChecks/qqPlots/{cid}",
                            f"Q-Q Plot — {e['disp']}",
                            jg.qq_plot(
                                vals - float(np.mean(vals)),
                                row_ids=rids,
                                ci_level=0.95,
                                width=460,
                                height=340,
                            ),
                            width=460,
                            height=340,
                        )

    return report


# ── Multiple Variances (`multipleVariances`) ──────────────────────────────────


def _winsorized_components(x: np.ndarray) -> dict[str, float]:
    n = len(x)
    if n < 4:
        return {"gamma": float("nan"), "sum_d4": float("nan"), "var": float("nan")}
    g = int(math.floor(0.2 * n))
    xs = np.sort(x)
    xw = xs.copy()
    if g > 0:
        xw[:g] = xs[g]
        xw[n - g :] = xs[n - g - 1]
    m = float(np.mean(xw))
    d2 = float(np.sum((x - m) ** 2))
    d4 = float(np.sum((x - m) ** 4))
    if d2 <= 0.0:
        return {"gamma": float("nan"), "sum_d4": float("nan"), "var": float("nan")}
    gamma = n * d4 / (d2**2) - 3.0
    return {"gamma": gamma, "sum_d4": d4, "var": float(np.var(x, ddof=1))}


def _bonett_test(
    groups: list[np.ndarray], var_disp: str
) -> dict[str, Any]:
    """Bonett (2006) / Banga & Fox (2013) variance equality test."""
    k = len(groups)
    ns = [len(g) for g in groups]
    kcomps = [_winsorized_components(g) for g in groups]
    gammas = [kc["gamma"] for kc in kcomps]
    vars_list = [kc["var"] for kc in kcomps]
    if any(not math.isfinite(gm) for gm in gammas) or any(v <= 0.0 for v in vars_list):
        return {"error": f"Bonett's test could not be computed for variable {var_disp}."}

    if k == 2:
        n1, n2 = ns[0], ns[1]
        v1, v2 = vars_list[0], vars_list[1]
        r1 = (n1 - 3.0) / n1
        r2 = (n2 - 3.0) / n2
        pool_denom = ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) ** 2
        omega_p = (n1 + n2) * (kcomps[0]["sum_d4"] + kcomps[1]["sum_d4"]) / pool_denom
        se2 = (omega_p - r1) / (n1 - 1.0) + (omega_p - r2) / (n2 - 1.0)
        if not math.isfinite(se2) or se2 <= 0.0:
            return {"error": f"Bonett's test could not be computed for variable {var_disp}."}
        se = math.sqrt(se2)
        stat = (math.log(v1 / v2) / se) ** 2

        def _solve_bonett_alpha(nn1: int, nn2: int, vv1: float, vv2: float) -> float:
            if nn1 == nn2:
                return float(stats.norm.sf(math.log(vv1 / vv2) / se))

            def _lfunc(z: float) -> float:
                cz = nn1 * (nn2 - z) / ((nn1 - z) * nn2)
                if cz <= 0.0:
                    return float("nan")
                return math.log(cz * vv1 / vv2) - z * se

            if nn1 < nn2:
                # Strictly convex on (-inf, nn1); unique minimum at z_min < nn1.
                d = float(nn2 - nn1)
                u_min = (-d + math.sqrt(d * d + 4.0 * d / se)) / 2.0
                hi = float(nn1) - u_min
                f_hi = _lfunc(hi)
                if not math.isfinite(f_hi):
                    raise ValueError("Bonett ELTR minimum evaluation failed.")
                if f_hi > 0.0:
                    # f(z) > 0 everywhere on (-inf, nn1): extreme variance ratio -> asymptotic Wald tail
                    return float(stats.norm.sf(math.log(vv1 / vv2) / se))
                if f_hi == 0.0:
                    return float(stats.norm.sf(hi))
            else:
                # nn1 > nn2: f(z) strictly decreases to -inf as z -> nn2^-
                eps = min(1e-6, 0.5 * float(nn2))
                hi = float(nn2) - eps
                while _lfunc(hi) > 0.0 and eps > 1e-15:
                    eps *= 0.1
                    hi = float(nn2) - eps
                f_hi = _lfunc(hi)
                if not math.isfinite(f_hi) or f_hi > 0.0:
                    return float(stats.norm.sf(math.log(vv1 / vv2) / se))

            lo = min(-20.0, hi - 1.0)
            for _ in range(30):
                f_lo = _lfunc(lo)
                if math.isfinite(f_lo) and f_lo >= 0.0:
                    break
                lo *= 2.0
            else:
                raise ValueError("Failed to bracket lower bound for Bonett ELTR root.")

            z_root = float(optimize.brentq(_lfunc, lo, hi, xtol=1e-10))
            return float(stats.norm.sf(z_root))

        try:
            alpha_l = _solve_bonett_alpha(n1, n2, v1, v2)
            alpha_u = _solve_bonett_alpha(n2, n1, v2, v1)
        except Exception:
            return {"error": f"Bonett's test could not be computed for variable {var_disp}."}
        p_val = min(2.0 * min(alpha_l, alpha_u), 1.0)
        return {"stat": float(stat), "df1": 1, "df2": None, "p": float(p_val), "error": None}

    log_vars = np.log(np.array(vars_list, dtype=np.float64))
    asym_vars = (np.array(gammas, dtype=np.float64) + 2.0) / (np.array(ns, dtype=np.float64) - 1.0)
    if np.any(asym_vars <= 0.0):
        return {"error": f"Bonett's test could not be computed for variable {var_disp}."}
    ws = 1.0 / asym_vars
    log_bar = float(np.sum(ws * log_vars) / np.sum(ws))
    stat = float(np.sum(ws * (log_vars - log_bar) ** 2))
    df = int(k - 1)
    p_val = float(stats.chi2.sf(stat, df))
    return {"stat": stat, "df1": df, "df2": None, "p": p_val, "error": None}


def _bonett_ratio_ci(
    y1: np.ndarray, y2: np.ndarray, conf_level: float
) -> tuple[float, float, str | None]:
    n1, n2 = len(y1), len(y2)
    if n1 < 4 or n2 < 4:
        return (
            float("nan"),
            float("nan"),
            "Bonett CI requires at least 4 observations per group.",
        )
    k1 = _winsorized_components(y1)
    k2 = _winsorized_components(y2)
    v1, v2 = k1["var"], k2["var"]
    if not (math.isfinite(v1) and math.isfinite(v2)) or v1 <= 0.0 or v2 <= 0.0:
        return (float("nan"), float("nan"), "Bonett CI could not be computed.")

    r1, r2 = (n1 - 3.0) / n1, (n2 - 3.0) / n2
    pool_denom = ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) ** 2
    omega_p = (n1 + n2) * (k1["sum_d4"] + k2["sum_d4"]) / pool_denom
    se2 = (omega_p - r1) / (n1 - 1.0) + (omega_p - r2) / (n2 - 1.0)
    if not math.isfinite(se2) or se2 <= 0.0:
        return (float("nan"), float("nan"), "Bonett CI could not be computed.")
    se = math.sqrt(se2)
    z = float(stats.norm.ppf(1.0 - (1.0 - conf_level) / 2.0))
    if n1 <= z or n2 <= z:
        return (float("nan"), float("nan"), "Bonett CI could not be computed.")
    c_low = n1 * (n2 - z) / ((n1 - z) * n2)
    c_upp = n2 * (n1 - z) / ((n2 - z) * n1)
    if c_low <= 0.0 or c_upp <= 0.0:
        return (float("nan"), float("nan"), "Bonett CI could not be computed.")
    ratio = v1 / v2
    return (c_low * ratio * math.exp(-z * se), (ratio / c_upp) * math.exp(z * se), None)


def _extract_mv_raw_groups(
    sub: jasp.DatasetView, dep_col: str, factor_col: str
) -> tuple[list[str], list[np.ndarray]]:
    df = sub.to_polars()
    f_series = df.get_column(factor_col)
    f_labels = series_to_factor_labels(f_series)
    y_arr = series_to_numeric(df.get_column(dep_col))
    if np.any(np.isinf(y_arr)):
        raise ValueError("Dependent variable contains Inf values.")
    fin_y = y_arr[np.isfinite(y_arr)]
    if len(fin_y) >= 2 and float(np.var(fin_y, ddof=1)) == 0.0:
        raise ValueError("Dependent variable has zero variance.")

    pairs = [
        (lv, float(yv))
        for lv, yv in zip(f_labels, y_arr.tolist())
        if lv is not None and math.isfinite(yv)
    ]
    levels = sorted_levels([lv for lv, _ in pairs], f_series)
    if len(levels) < 2:
        raise ValueError("Grouping variable must have at least 2 levels.")
    groups = [
        np.array([yv for lv, yv in pairs if lv == target], dtype=np.float64)
        for target in levels
    ]
    return levels, groups


def _bartlett_from_summaries(ns: list[int], variances: list[float]) -> tuple[float, int, float]:
    k = len(ns)
    dfs = [n - 1 for n in ns]
    n_df = sum(dfs)
    sp2 = sum(df * v for df, v in zip(dfs, variances)) / n_df
    if sp2 <= 0.0:
        return float("nan"), int(k - 1), float("nan")
    if any(v <= 0.0 for v in variances):
        return float("inf"), int(k - 1), 0.0
    numer = n_df * math.log(sp2) - sum(df * math.log(v) for df, v in zip(dfs, variances))
    c_fac = 1.0 + (sum(1.0 / df for df in dfs) - 1.0 / n_df) / (3.0 * (k - 1))
    stat = numer / c_fac
    pval = float(stats.chi2.sf(stat, k - 1))
    return float(stat), int(k - 1), pval


def _ftest_from_summaries(n1: int, v1: float, n2: int, v2: float) -> tuple[float, int, int, float]:
    df1, df2 = int(n1 - 1), int(n2 - 1)
    if v1 == 0.0 and v2 == 0.0:
        return float("nan"), df1, df2, float("nan")
    if v2 == 0.0:
        return float("inf"), df1, df2, 0.0
    if v1 == 0.0:
        return 0.0, df1, df2, 0.0
    f_stat = v1 / v2
    p_val = min(1.0, 2.0 * min(float(stats.f.cdf(f_stat, df1, df2)), float(stats.f.sf(f_stat, df1, df2))))
    return float(f_stat), df1, df2, float(p_val)


@jasp.step(cache="auto")
def _mv_group_stats_raw_step(
    sub: jasp.DatasetView, dep_col: str, factor_col: str
) -> list[dict[str, Any]]:
    levels, groups = _extract_mv_raw_groups(sub, dep_col, factor_col)
    out: list[dict[str, Any]] = []
    for lv, g in zip(levels, groups):
        n = len(g)
        v = float(np.var(g, ddof=1)) if n >= 2 else float("nan")
        out.append(
            {
                "group": lv,
                "n": int(n),
                "mean": float(np.mean(g)) if n >= 1 else float("nan"),
                "var": v,
                "sd": math.sqrt(v) if math.isfinite(v) else float("nan"),
            }
        )
    return out


def _mv_group_ci_raw_impl(
    sub: jasp.DatasetView,
    dep_col: str,
    factor_col: str,
    group_level: str,
    ci_method: Literal["chiSquare", "bonett", "bootstrap"],
    conf_level: float,
    bootstrap_samples: int | None,
    seed: int | None,
) -> tuple[float, float]:
    levels, groups = _extract_mv_raw_groups(sub, dep_col, factor_col)
    try:
        idx = levels.index(group_level)
    except ValueError:
        return (float("nan"), float("nan"))
    g = groups[idx]
    if len(g) < 2:
        return (float("nan"), float("nan"))
    return _compute_var_ci_dispatch(
        x=g,
        variance=float(np.var(g, ddof=1)),
        n=len(g),
        method=ci_method,
        conf_level=conf_level,
        alternative="two-sided",
        bootstrap_samples=(bootstrap_samples if bootstrap_samples is not None else 1000),
        seed=(seed if seed is not None else 1),
    )


@jasp.step(cache="auto")
def _mv_group_ci_raw_step(
    sub: jasp.DatasetView,
    dep_col: str,
    factor_col: str,
    group_level: str,
    ci_method: Literal["chiSquare", "bonett", "bootstrap"],
    conf_level: float,
) -> tuple[float, float]:
    return _mv_group_ci_raw_impl(
        sub, dep_col, factor_col, group_level, ci_method, conf_level, None, None
    )


@jasp.step(cache="always")
def _mv_group_ci_boot_step(
    sub: jasp.DatasetView,
    dep_col: str,
    factor_col: str,
    group_level: str,
    conf_level: float,
    bootstrap_samples: int,
    seed: int,
) -> tuple[float, float]:
    return _mv_group_ci_raw_impl(
        sub,
        dep_col,
        factor_col,
        group_level,
        "bootstrap",
        conf_level,
        bootstrap_samples,
        seed,
    )


@jasp.step(cache="auto")
def _mv_single_test_raw_step(
    sub: jasp.DatasetView,
    dep_col: str,
    factor_col: str,
    test_kind: Literal["f", "levene", "bartlett", "bonett"],
) -> dict[str, Any]:
    levels, groups = _extract_mv_raw_groups(sub, dep_col, factor_col)
    k = len(levels)

    if test_kind == "f":
        if k == 2:
            f_stat, df1, df2, p_val = _ftest_from_summaries(
                len(groups[0]),
                float(np.var(groups[0], ddof=1)),
                len(groups[1]),
                float(np.var(groups[1], ddof=1)),
            )
            return {
                "row": {"test": "F", "stat": f_stat, "df1": df1, "df2": df2, "p": p_val},
                "note": None,
            }
        return {"row": None, "note": "F-test is only available for 2 groups."}

    if test_kind == "levene":
        res_lev = stats.levene(*groups, center="median")
        n_tot = sum(len(g) for g in groups)
        return {
            "row": {
                "test": "Levene's",
                "stat": float(res_lev.statistic),
                "df1": int(k - 1),
                "df2": int(n_tot - k),
                "p": float(res_lev.pvalue),
            },
            "note": None,
        }

    if test_kind == "bartlett":
        b_stat, b_df, b_p = _bartlett_from_summaries(
            [len(g) for g in groups], [float(np.var(g, ddof=1)) for g in groups]
        )
        return {
            "row": {
                "test": "Bartlett's",
                "stat": b_stat,
                "df1": b_df,
                "df2": None,
                "p": b_p,
            },
            "note": None,
        }

    res_bon = _bonett_test(groups, "")
    if res_bon["error"]:
        return {"row": None, "note_kind": "bonett_error", "note": None}
    return {
        "row": {
            "test": "Bonett's",
            "stat": res_bon["stat"],
            "df1": res_bon["df1"],
            "df2": res_bon["df2"],
            "p": res_bon["p"],
        },
        "note": None,
    }


@jasp.step(cache="auto")
def _mv_ratio_raw_step(
    sub: jasp.DatasetView,
    dep_col: str,
    factor_col: str,
    method: Literal["fTest", "bonett"],
    conf_level: float,
) -> dict[str, Any]:
    levels, groups = _extract_mv_raw_groups(sub, dep_col, factor_col)
    if len(levels) != 2:
        return {"row": None, "levels": levels, "note": "Variance ratio confidence interval is only available for 2 groups.", "note_var_prefixed": False}
    y1, y2 = groups[0], groups[1]
    if len(y1) < 2 or len(y2) < 2 or np.var(y1, ddof=1) <= 0.0 or np.var(y2, ddof=1) <= 0.0:
        return {"row": None, "levels": levels, "note": "insufficient data to compute the variance ratio.", "note_var_prefixed": True}

    ratio = float(np.var(y1, ddof=1) / np.var(y2, ddof=1))
    if method == "bonett":
        lo, hi, err = _bonett_ratio_ci(y1, y2, conf_level)
        if err:
            return {"row": None, "levels": levels, "note": err, "note_var_prefixed": True}
    else:
        df1, df2 = len(y1) - 1, len(y2) - 1
        alpha = 1.0 - conf_level
        lo = ratio / float(stats.f.ppf(1.0 - alpha / 2.0, df1, df2))
        hi = ratio / float(stats.f.ppf(alpha / 2.0, df1, df2))
    return {
        "row": {"ratio": ratio, "lower": lo, "upper": hi},
        "levels": levels,
        "note": None,
        "note_var_prefixed": False,
    }


@jasp.step(cache="auto")
def _mv_summarized_tests_step(
    sg_list: list[dict[str, Any]], f_test: bool, bartlett_test: bool
) -> dict[str, Any]:
    k = len(sg_list)
    main_rows: list[dict[str, Any]] = []
    main_notes: list[str] = []
    if f_test:
        if k == 2:
            f_stat, df1, df2, p_val = _ftest_from_summaries(
                sg_list[0]["n"],
                sg_list[0]["variance"],
                sg_list[1]["n"],
                sg_list[1]["variance"],
            )
            main_rows.append(
                {"var": "", "test": "F", "stat": f_stat, "df1": df1, "df2": df2, "p": p_val}
            )
        else:
            main_notes.append("F-test is only available for 2 groups.")

    if bartlett_test:
        b_stat, b_df, b_p = _bartlett_from_summaries(
            [g["n"] for g in sg_list], [g["variance"] for g in sg_list]
        )
        main_rows.append(
            {"var": "", "test": "Bartlett's", "stat": b_stat, "df1": b_df, "df2": None, "p": b_p}
        )
    return {"rows": main_rows, "notes": main_notes}


@jasp.step(cache="auto")
def _mv_normality_raw_step(
    sub: jasp.DatasetView, dep_col: str, factor_col: str
) -> dict[str, Any]:
    levels, groups = _extract_mv_raw_groups(sub, dep_col, factor_col)
    rows: list[dict[str, Any]] = []
    small_hit = False
    large_hit = False
    for lv, g in zip(levels, groups):
        if len(g) < 3:
            rows.append({"group": lv, "W": None, "pValue": None})
            small_hit = True
        elif len(g) > 5000:
            rows.append({"group": lv, "W": float("nan"), "pValue": float("nan")})
            large_hit = True
        else:
            w, p = shapiro_wilk_safe(g)
            rows.append({"group": lv, "W": w, "pValue": p})
    return {"rows": rows, "small_hit": small_hit, "large_hit": large_hit}


@jasp.analysis("multipleVariances", options_model=MultipleVariancesOptions)
def multiple_variances(
    data: jasp.Dataset, opts: MultipleVariancesOptions
) -> jasp.Report:
    """Classical Multiple Variances Test (`multipleVariances`)."""
    report = jasp.Report()
    is_raw = opts.input_type == "rawData"

    main_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="var", label="Variable", type="string"),
        jasp.TableColumn(key="test", label="Test", type="string"),
        jasp.TableColumn(key="stat", label="Statistic", type="number"),
        jasp.TableColumn(key="df1", label="df1", type="int"),
        jasp.TableColumn(key="df2", label="df2", type="int"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]

    if is_raw:
        req_cols = [*opts.dependent, opts.factor] if opts.factor else []
        ready = (
            bool(opts.dependent)
            and bool(opts.factor)
            and dataset_has_columns(data, req_cols)
        )
    else:
        ready = len(opts.summarized_groups) >= 2 and (opts.f_test or opts.bartlett_test)

    if not ready:
        report.table("outputTable", "Test for Equality of Variances", columns=main_cols, rows=[])
        return report

    eff_seed = int(opts.seed) if opts.set_seed else 1
    pct = int(round(opts.conf_level * 100))

    if is_raw:
        factor_disp = display_name(data, opts.factor)
        dep_entries = [
            {
                "col": c,
                "disp": display_name(data, c),
                "sub": data.select([c, opts.factor]),
            }
            for c in opts.dependent
        ]

        # 1. Main table
        main_rows: list[dict[str, Any]] = []
        main_notes: list[str] = []
        f_note_added = False
        enabled_tests: list[Literal["f", "levene", "bartlett", "bonett"]] = []
        if opts.f_test:
            enabled_tests.append("f")
        if opts.levene_test:
            enabled_tests.append("levene")
        if opts.bartlett_test:
            enabled_tests.append("bartlett")
        if opts.bonett_test:
            enabled_tests.append("bonett")
        for e in dep_entries:
            for tk in enabled_tests:
                res = _mv_single_test_raw_step(e["sub"], e["col"], opts.factor, tk)
                if res["row"] is not None:
                    main_rows.append({"var": e["disp"], **res["row"]})
                if res.get("note_kind") == "bonett_error":
                    main_notes.append(
                        f"Bonett's test could not be computed for variable {e['disp']}."
                    )
                elif res.get("note"):
                    n_txt = str(res["note"])
                    if n_txt == "F-test is only available for 2 groups.":
                        if not f_note_added:
                            main_notes.append(n_txt)
                            f_note_added = True
                    else:
                        main_notes.append(n_txt)
        report.table(
            "outputTable",
            "Test for Equality of Variances",
            columns=main_cols,
            rows=main_rows,
            footnotes=make_footnotes(main_notes),
        )

        want_ci = opts.variance_ci or opts.sd_ci
        ci_cache: dict[str, dict[str, tuple[float, float]]] = {}
        gstats_cache: dict[str, list[dict[str, Any]]] = {}
        if (opts.descriptives and want_ci) or opts.var_estimate_plot:
            for e in dep_entries:
                gstats = _mv_group_stats_raw_step(e["sub"], e["col"], opts.factor)
                gstats_cache[e["col"]] = gstats
                col_cis: dict[str, tuple[float, float]] = {}
                for gs in gstats:
                    lv = str(gs["group"])
                    if opts.ci_method == "bootstrap":
                        if opts.set_seed:
                            col_cis[lv] = _mv_group_ci_boot_step(
                                e["sub"],
                                e["col"],
                                opts.factor,
                                lv,
                                opts.conf_level,
                                opts.bootstrap_samples,
                                eff_seed,
                            )
                        else:
                            col_cis[lv] = _mv_group_ci_raw_impl(
                                e["sub"],
                                e["col"],
                                opts.factor,
                                lv,
                                "bootstrap",
                                opts.conf_level,
                                opts.bootstrap_samples,
                                1,
                            )
                    else:
                        col_cis[lv] = _mv_group_ci_raw_step(
                            e["sub"],
                            e["col"],
                            opts.factor,
                            lv,
                            opts.ci_method,
                            opts.conf_level,
                        )
                ci_cache[e["col"]] = col_cis

        # 2. Descriptives table
        if opts.descriptives:
            d_cols: list[jasp.TableColumn] = [
                jasp.TableColumn(key="var", label="Variable", type="string"),
                jasp.TableColumn(key="group", label="Group", type="string"),
                jasp.TableColumn(key="n", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
            ]
            if opts.sd_ci:
                ov_s = f"{pct}% Confidence Interval (Std. Deviation)"
                d_cols.append(
                    jasp.TableColumn(key="sdLower", label="Lower", type="number", overtitle=ov_s)
                )
                d_cols.append(
                    jasp.TableColumn(key="sdUpper", label="Upper", type="number", overtitle=ov_s)
                )
            d_cols.append(jasp.TableColumn(key="varEst", label="Variance", type="number"))
            if opts.variance_ci:
                ov_v = f"{pct}% Confidence Interval (Variance)"
                d_cols.append(
                    jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ov_v)
                )
                d_cols.append(
                    jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ov_v)
                )

            d_rows: list[dict[str, Any]] = []
            min_n = 10**9
            for e in dep_entries:
                gstats = gstats_cache.get(e["col"]) or _mv_group_stats_raw_step(
                    e["sub"], e["col"], opts.factor
                )
                cis = ci_cache.get(e["col"], {})
                for gs in gstats:
                    min_n = min(min_n, gs["n"])
                    row: dict[str, Any] = {
                        "var": e["disp"],
                        "group": gs["group"],
                        "n": gs["n"],
                        "mean": gs["mean"],
                        "sd": gs["sd"],
                        "varEst": gs["var"],
                    }
                    if want_ci:
                        lo, hi = cis.get(gs["group"], (float("nan"), float("nan")))
                        if opts.variance_ci:
                            row["lower"] = lo
                            row["upper"] = hi
                        if opts.sd_ci:
                            row["sdLower"] = math.sqrt(max(lo, 0.0)) if math.isfinite(lo) else lo
                            row["sdUpper"] = math.sqrt(max(hi, 0.0)) if math.isfinite(hi) else hi
                    d_rows.append(row)
            d_fns = (
                _variance_ci_footnotes(
                    "rawData", opts.ci_method, opts.bootstrap_samples, min_n
                )
                if want_ci
                else []
            )
            report.table(
                "descriptivesTable",
                "Descriptive Statistics",
                columns=d_cols,
                rows=d_rows,
                footnotes=make_footnotes(d_fns),
            )

        # 3. Variance ratio table
        if opts.variance_ratio_ci:
            r_cols: list[jasp.TableColumn] = [
                jasp.TableColumn(key="var", label="Variable", type="string"),
                jasp.TableColumn(key="ratio", label="Variance Ratio", type="number"),
                jasp.TableColumn(
                    key="lower",
                    label="Lower",
                    type="number",
                    overtitle=f"{pct}% Confidence Interval",
                ),
                jasp.TableColumn(
                    key="upper",
                    label="Upper",
                    type="number",
                    overtitle=f"{pct}% Confidence Interval",
                ),
            ]
            r_rows: list[dict[str, Any]] = []
            r_fns: list[str] = []
            lvls_seen: list[str] | None = None
            for e in dep_entries:
                rr = _mv_ratio_raw_step(
                    e["sub"],
                    e["col"],
                    opts.factor,
                    opts.ratio_ci_method,
                    opts.conf_level,
                )
                lvls_seen = rr["levels"]
                if rr["note"]:
                    r_fns.append(
                        f"Warning: {e['disp']}: {rr['note']}"
                        if rr.get("note_var_prefixed")
                        else rr["note"]
                    )
                if rr["row"] is not None:
                    r_rows.append({"var": e["disp"], **rr["row"]})
            if lvls_seen and len(lvls_seen) == 2 and r_rows:
                r_fns.append(
                    f"Variance ratio: Group {lvls_seen[0]} / Group {lvls_seen[1]}."
                )
                r_fns.append(
                    "Confidence interval based on Bonett's method (Banga & Fox, 2013)."
                    if opts.ratio_ci_method == "bonett"
                    else "Confidence interval based on the F-test."
                )
            report.table(
                "varianceRatioTable",
                "Variance Ratio",
                columns=r_cols,
                rows=r_rows,
                footnotes=make_footnotes(r_fns),
            )

        # 4. Summary plots
        if opts.box_plot:
            raw_box = load_indexed_frame(data.select([*opts.dependent, opts.factor]))
            for e in dep_entries:
                cid = clean_id(e["disp"])
                with report.optional(
                    f"summaryPlots/boxPlot/{cid}", title=f"Box Plot — {e['disp']}"
                ):
                    f_ser = raw_box.get_column(opts.factor)
                    g_all = series_to_factor_labels(f_ser)
                    y_all = series_to_numeric(raw_box.get_column(e["col"]))
                    r_all = raw_box.get_column("_row_id").to_list()
                    pairs = [
                        (g, yv, rid)
                        for g, yv, rid in zip(g_all, y_all.tolist(), r_all)
                        if g is not None and math.isfinite(yv)
                    ]
                    lvls_ord = sorted_levels([p[0] for p in pairs], f_ser)
                    pairs.sort(key=lambda t: lvls_ord.index(t[0]))
                    report.plot(
                        f"summaryPlots/boxPlot/{cid}",
                        f"Box Plot — {e['disp']}",
                        build_boxplot(
                            [p[0] for p in pairs],
                            np.array([p[1] for p in pairs], dtype=np.float64),
                            row_ids=[p[2] for p in pairs],
                            group_label=factor_disp,
                            value_label=e["disp"],
                            width=480,
                            height=340,
                        ),
                        width=480,
                        height=340,
                    )

        if opts.var_ratio_plot:
            method_lbl = "Bonett" if opts.ratio_ci_method == "bonett" else "F-test"
            for e in dep_entries:
                rr = _mv_ratio_raw_step(
                    e["sub"],
                    e["col"],
                    opts.factor,
                    opts.ratio_ci_method,
                    opts.conf_level,
                )
                if rr["row"] is None:
                    continue
                lvls = rr["levels"]
                cid = clean_id(e["disp"])
                chart = jg.forest_plot(
                    labels=[method_lbl],
                    estimates=[rr["row"]["ratio"]],
                    ci_lower=[rr["row"]["lower"]],
                    ci_upper=[rr["row"]["upper"]],
                    zero_line=True,
                    reference_value=1.0,
                    value_label=f"σ²({lvls[0]}) / σ²({lvls[1]})",
                    label_title="Method",
                    interval_label=f"{pct}% CI",
                    width=480,
                    height=220,
                )
                report.plot(
                    f"summaryPlots/varRatioPlot/{cid}",
                    f"Variance Ratio Plot — {e['disp']}",
                    chart,
                    width=480,
                    height=220,
                )

        if opts.var_estimate_plot:
            for e in dep_entries:
                gstats = gstats_cache.get(e["col"]) or _mv_group_stats_raw_step(
                    e["sub"], e["col"], opts.factor
                )
                cis = ci_cache.get(e["col"], {})
                lbls: list[str] = []
                ests: list[float] = []
                los: list[float] = []
                his: list[float] = []
                for gs in gstats:
                    if gs["n"] < 2:
                        continue
                    lo, hi = cis.get(gs["group"], (float("nan"), float("nan")))
                    if not (math.isfinite(gs["var"]) and math.isfinite(lo) and math.isfinite(hi)):
                        continue
                    lbls.append(gs["group"])
                    ests.append(gs["var"])
                    los.append(lo)
                    his.append(hi)
                if lbls:
                    cid = clean_id(e["disp"])
                    chart = jg.forest_plot(
                        labels=lbls,
                        estimates=ests,
                        ci_lower=los,
                        ci_upper=his,
                        zero_line=False,
                        value_label="σ²",
                        label_title=factor_disp,
                        interval_label=f"{pct}% CI",
                        width=480,
                        height=max(200, 46 * len(lbls) + 60),
                    )
                    report.plot(
                        f"summaryPlots/varEstimatePlot/{cid}",
                        f"Variance Estimate Plot — {e['disp']}",
                        chart,
                        width=480,
                        height=max(200, 46 * len(lbls) + 60),
                    )

        if opts.rain_cloud_plot:
            raw_rc = load_indexed_frame(data.select([*opts.dependent, opts.factor]))
            for e in dep_entries:
                cid = clean_id(e["disp"])
                with report.optional(
                    f"summaryPlots/rainCloudPlot/{cid}",
                    title=f"Raincloud Plot (Demeaned) — {e['disp']}",
                ):
                    f_ser = raw_rc.get_column(opts.factor)
                    g_all = series_to_factor_labels(f_ser)
                    y_all = series_to_numeric(raw_rc.get_column(e["col"]))
                    r_all = raw_rc.get_column("_row_id").to_list()
                    pairs = [
                        (g, yv, rid)
                        for g, yv, rid in zip(g_all, y_all.tolist(), r_all)
                        if g is not None and math.isfinite(yv)
                    ]
                    lvls_ord = sorted_levels([p[0] for p in pairs], f_ser)
                    means = {
                        lv: float(np.mean([yv for g, yv, _ in pairs if g == lv]))
                        for lv in lvls_ord
                    }
                    pairs.sort(key=lambda t: lvls_ord.index(t[0]))
                    demeaned = np.array([yv - means[g] for g, yv, _ in pairs], dtype=np.float64)
                    report.plot(
                        f"summaryPlots/rainCloudPlot/{cid}",
                        f"Raincloud Plot (Demeaned) — {e['disp']}",
                        jg.raincloud(
                            [p[0] for p in pairs],
                            demeaned,
                            row_ids=[p[2] for p in pairs],
                            group_label=factor_disp,
                            value_label=e["disp"],
                            horizontal=opts.rain_cloud_plot_horizontal,
                            width=480,
                            height=320,
                        ),
                        width=480,
                        height=320,
                    )

        # 5. Assumption checks
        if opts.normality_test:
            n_rows: list[dict[str, Any]] = []
            small_hit = False
            large_hit = False
            for e in dep_entries:
                nr = _mv_normality_raw_step(e["sub"], e["col"], opts.factor)
                n_rows.extend({"varName": e["disp"], **r} for r in nr["rows"])
                small_hit = small_hit or nr["small_hit"]
                large_hit = large_hit or nr["large_hit"]
            n_fns = ["Normality is tested within each group. Significant results suggest a deviation from normality."]
            if small_hit:
                n_fns.append("Groups with fewer than 3 observations are omitted from the test.")
            if large_hit:
                n_fns.append("Shapiro-Wilk normality test requires between 3 and 5000 observations.")
            report.table(
                "assumptionChecks/normalityTest",
                "Test of Normality (Shapiro-Wilk)",
                columns=[
                    jasp.TableColumn(
                        key="varName", label="Variable", type="string", combineAbove=True
                    ),
                    jasp.TableColumn(key="group", label="Group", type="string"),
                    jasp.TableColumn(key="W", label="W", type="number", symbol="W"),
                    jasp.TableColumn(key="pValue", label="p", type="pvalue", symbol="p"),
                ],
                rows=n_rows,
                footnotes=make_footnotes(n_fns),
            )

        if opts.qq_plot:
            raw_qq = load_indexed_frame(data.select([*opts.dependent, opts.factor]))
            f_ser = raw_qq.get_column(opts.factor)
            g_all = series_to_factor_labels(f_ser)
            r_all = raw_qq.get_column("_row_id").to_list()
            lvls_ord = sorted_levels(g_all, f_ser)
            for e in dep_entries:
                y_all = series_to_numeric(raw_qq.get_column(e["col"]))
                cid_v = clean_id(e["disp"])
                for lv in lvls_ord:
                    cid_l = clean_id(lv)
                    vals_g = [
                        (yv, rid)
                        for g, yv, rid in zip(g_all, y_all.tolist(), r_all)
                        if g == lv and math.isfinite(yv)
                    ]
                    with report.optional(
                        f"assumptionChecks/qqPlots/{cid_v}/{cid_l}",
                        title=f"Q-Q Plot — {e['disp']} ({lv})",
                    ):
                        if len(vals_g) < 3 or float(np.std([v for v, _ in vals_g], ddof=1)) == 0.0:
                            report.callout(
                                f"assumptionChecks/qqPlots/{cid_v}/{cid_l}",
                                f"Group {lv} has insufficient observations for a Q-Q plot.",
                                level="warning",
                                title=f"Q-Q Plot — {e['disp']} ({lv})",
                            )
                        else:
                            report.plot(
                                f"assumptionChecks/qqPlots/{cid_v}/{cid_l}",
                                f"Q-Q Plot — {e['disp']} ({lv})",
                                jg.qq_plot(
                                    np.array([v for v, _ in vals_g], dtype=np.float64),
                                    row_ids=[r for _, r in vals_g],
                                    y_label="Standardized Observations",
                                    ci_level=0.95,
                                    width=460,
                                    height=340,
                                ),
                                width=460,
                                height=340,
                            )
        return report

    # Summarized input mode (never touches `data`!)
    sg_list = [
        {
            "name": g.group_name if g.group_name else str(i),
            "variance": float(g.variance),
            "n": int(g.n),
        }
        for i, g in enumerate(opts.summarized_groups, start=1)
    ]
    k = len(sg_list)
    sum_res = _mv_summarized_tests_step(sg_list, opts.f_test, opts.bartlett_test)
    main_rows = sum_res["rows"]
    main_notes = sum_res["notes"]

    report.table(
        "outputTable",
        "Test for Equality of Variances",
        columns=main_cols,
        rows=main_rows,
        footnotes=make_footnotes(main_notes),
    )

    want_ci = opts.variance_ci or opts.sd_ci
    cis_sum = {
        g["name"]: _chi_square_variance_ci(g["variance"], g["n"] - 1, opts.conf_level, "two-sided")
        for g in sg_list
    }
    if opts.descriptives:
        d_cols = [
            jasp.TableColumn(key="var", label="Variable", type="string"),
            jasp.TableColumn(key="group", label="Group", type="string"),
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
        ]
        if opts.sd_ci:
            ov_s = f"{pct}% Confidence Interval (Std. Deviation)"
            d_cols.append(jasp.TableColumn(key="sdLower", label="Lower", type="number", overtitle=ov_s))
            d_cols.append(jasp.TableColumn(key="sdUpper", label="Upper", type="number", overtitle=ov_s))
        d_cols.append(jasp.TableColumn(key="varEst", label="Variance", type="number"))
        if opts.variance_ci:
            ov_v = f"{pct}% Confidence Interval (Variance)"
            d_cols.append(jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ov_v))
            d_cols.append(jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ov_v))

        d_rows = []
        min_n = min(g["n"] for g in sg_list)
        for g in sg_list:
            lo, hi = cis_sum[g["name"]]
            row = {
                "var": "",
                "group": g["name"],
                "n": g["n"],
                "sd": math.sqrt(g["variance"]),
                "varEst": g["variance"],
            }
            if opts.variance_ci:
                row["lower"] = lo
                row["upper"] = hi
            if opts.sd_ci:
                row["sdLower"] = math.sqrt(max(lo, 0.0))
                row["sdUpper"] = math.sqrt(max(hi, 0.0))
            d_rows.append(row)
        d_fns = (
            _variance_ci_footnotes("summarized", opts.ci_method, opts.bootstrap_samples, min_n)
            if want_ci
            else []
        )
        report.table(
            "descriptivesTable",
            "Descriptive Statistics",
            columns=d_cols,
            rows=d_rows,
            footnotes=make_footnotes(d_fns),
        )

    if opts.variance_ratio_ci:
        r_cols = [
            jasp.TableColumn(key="var", label="Variable", type="string"),
            jasp.TableColumn(key="ratio", label="Variance Ratio", type="number"),
            jasp.TableColumn(
                key="lower", label="Lower", type="number", overtitle=f"{pct}% Confidence Interval"
            ),
            jasp.TableColumn(
                key="upper", label="Upper", type="number", overtitle=f"{pct}% Confidence Interval"
            ),
        ]
        if k == 2:
            ratio = sg_list[0]["variance"] / sg_list[1]["variance"]
            df1, df2 = sg_list[0]["n"] - 1, sg_list[1]["n"] - 1
            alpha = 1.0 - opts.conf_level
            lo = ratio / float(stats.f.ppf(1.0 - alpha / 2.0, df1, df2))
            hi = ratio / float(stats.f.ppf(alpha / 2.0, df1, df2))
            r_rows = [{"var": "", "ratio": ratio, "lower": lo, "upper": hi}]
            r_fns = [
                f"Variance ratio: Group {sg_list[0]['name']} / Group {sg_list[1]['name']}.",
                "Confidence interval based on the F-test.",
            ]
        else:
            r_rows = []
            r_fns = ["Variance ratio confidence interval is only available for 2 groups."]
        report.table(
            "varianceRatioTable",
            "Variance Ratio",
            columns=r_cols,
            rows=r_rows,
            footnotes=make_footnotes(r_fns),
        )

    if opts.var_ratio_plot and k == 2:
        ratio = sg_list[0]["variance"] / sg_list[1]["variance"]
        df1, df2 = sg_list[0]["n"] - 1, sg_list[1]["n"] - 1
        alpha = 1.0 - opts.conf_level
        lo = ratio / float(stats.f.ppf(1.0 - alpha / 2.0, df1, df2))
        hi = ratio / float(stats.f.ppf(alpha / 2.0, df1, df2))
        chart = jg.forest_plot(
            labels=["F-test"],
            estimates=[ratio],
            ci_lower=[lo],
            ci_upper=[hi],
            zero_line=True,
            reference_value=1.0,
            value_label=f"σ²({sg_list[0]['name']}) / σ²({sg_list[1]['name']})",
            label_title="Method",
            interval_label=f"{pct}% CI",
            width=480,
            height=220,
        )
        report.plot(
            "summaryPlots/varRatioPlot/summarized",
            "Variance Ratio Plot",
            chart,
            width=480,
            height=220,
        )

    if opts.var_estimate_plot:
        chart = jg.forest_plot(
            labels=[g["name"] for g in sg_list],
            estimates=[g["variance"] for g in sg_list],
            ci_lower=[cis_sum[g["name"]][0] for g in sg_list],
            ci_upper=[cis_sum[g["name"]][1] for g in sg_list],
            zero_line=False,
            value_label="σ²",
            label_title="Group",
            interval_label=f"{pct}% CI",
            width=480,
            height=max(200, 46 * k + 60),
        )
        report.plot(
            "summaryPlots/varEstimatePlot/summarized",
            "Variance Estimate Plot",
            chart,
            width=480,
            height=max(200, 46 * k + 60),
        )

    return report
