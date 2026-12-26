"""Regression tests for extreme-scale and adversarial columns in `jasp_classical_tests`."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

import jasp.testing as jt
import jasp_classical_tests as jct


def _make_extreme_ds(tmp_path: Path) -> jt.Dataset:
    rng = np.random.default_rng(42)
    n = 60
    base = rng.normal(0.0, 1.0, size=n)
    expon = np.concatenate([np.geomspace(1e-45, 1e55, n - 1), [3.44e57]])
    df = pl.DataFrame(
        {
            "wide": base * 5e99,
            "narrow": base * 5e-100,
            "expon": expon,
            "normal": rng.normal(0.0, 1.0, size=n),
            "same": np.full(n, 12.3),
            "grp": ["m" if i % 2 == 0 else "f" for i in range(n)],
        }
    )
    return jt.make_dataset(df, tmp_path / "ext.arrow", column_types={"grp": "nominal"})


def test_welch_independent_ttest_extreme_scale_exact_df_and_p(tmp_path: Path) -> None:
    """Welch t-test must not overflow on ~1e99 or underflow df/p on ~1e-100."""
    ds = _make_extreme_ds(tmp_path)
    for col in ("wide", "narrow"):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always", RuntimeWarning)
            out = jt.run_analysis(
                jct.MODULE.analyses["independentSamplesTests"],
                ds,
                {"dependent": [col], "group": "grp", "effect_size": True},
            )
        assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
        jt.assert_valid_document(out.document)
        row = out.document.nodes[0].rows[0]
        assert math.isfinite(row["stat"])
        assert math.isfinite(row["df"]) and row["df"] > 20.0
        expected_p = float(2.0 * stats.t.sf(abs(row["stat"]), df=row["df"]))
        assert math.isclose(row["p"], expected_p, rel_tol=1e-10, abs_tol=1e-12)


def test_wilcoxon_asymptotic_ci_huge_dynamic_range_converges(tmp_path: Path) -> None:
    """Hodges-Lehmann brentq must converge across 100+ orders of magnitude without RuntimeError."""
    ds = _make_extreme_ds(tmp_path)
    out1 = jt.run_analysis(
        jct.MODULE.analyses["oneSampleTests"],
        ds,
        {"dependent": ["expon"], "wilcoxon": True},
    )
    jt.assert_valid_document(out1.document)

    out2 = jt.run_analysis(
        jct.MODULE.analyses["independentSamplesTests"],
        ds,
        {"dependent": ["expon"], "group": "grp", "mann_whitney": True},
    )
    jt.assert_valid_document(out2.document)

    out3 = jt.run_analysis(
        jct.MODULE.analyses["pairedSamplesTests"],
        ds,
        {"pairs": [("expon", "normal")], "wilcoxon": True},
    )
    jt.assert_valid_document(out3.document)


def test_one_correlation_constant_column_no_runtime_warning(tmp_path: Path) -> None:
    """Constant input to `oneCorrelation` should not emit SciPy ConstantInputWarning."""
    ds = _make_extreme_ds(tmp_path)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", RuntimeWarning)
        out = jt.run_analysis(
            jct.MODULE.analyses["oneCorrelation"],
            ds,
            {"first_variable": "same", "second_variable": "normal", "scatter_plot": False},
        )
    assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
    jt.assert_valid_document(out.document)
