"""4-layer parity, caching, D11-encoding, and Vega-Lite v6 verification suite for `jasp_classical_tests`."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import jasp
import jasp.testing as jt
import jasp_classical_tests as jct

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_ORACLE_PATH = _FIXTURES_DIR / "classic_classical_tests_oracle.json"
_DEBUG_CSV = _FIXTURES_DIR / "debug.csv"


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads(_ORACLE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def debug_df() -> pl.DataFrame:
    return pl.read_csv(
        _DEBUG_CSV,
        null_values=["NA", "NaN", ""],
    )


def _find_row(rows: list[dict[str, Any]], **match: Any) -> dict[str, Any]:
    for r in rows:
        if all(r.get(k) == v for k, v in match.items()):
            return r
    raise AssertionError(f"Row matching {match!r} not found in {rows!r}")


def _assert_filtered_row_close(
    table: jasp.TableNode,
    expected_row: dict[str, Any],
    *,
    rel: float = 1e-6,
    abs_tol: float = 1e-9,
    **match: Any,
) -> None:
    row = _find_row(table.rows or [], **match)
    jt.assert_table_close(
        table.model_copy(update={"rows": [row]}),
        [expected_row],
        rel=rel,
        abs_tol=abs_tol,
    )


def _footnote_texts(table_node: Any) -> list[str]:
    return [fn.text for fn in (table_node.footnotes or [])]


def _empty_df() -> pl.DataFrame:
    return pl.DataFrame({"empty_col": pl.Series([], dtype=pl.Float64)})


# ── Layer 0: Module Manifest, QML Options Coverage & Empty-Input Smoke ───────


def test_layer0_module_manifest_and_qml_options() -> None:
    warnings = jt.assert_valid_module(jct.MODULE, check_qml_options=True)
    assert warnings == []

    # Also validate all wrapped QML sub-components referenced by Description.qml analyses
    qml_dir = jct.MODULE.ui_dir / "qml"
    wrapped = [
        ("oneSampleTests", [qml_dir / "jaspTTest" / "TTestOneSample.qml", qml_dir / "jaspTTest" / "common" / "BarPlots.qml"]),
        ("independentSamplesTests", [qml_dir / "jaspTTest" / "TTestIndependentSamples.qml", qml_dir / "jaspTTest" / "common" / "BarPlots.qml"]),
        ("pairedSamplesTests", [qml_dir / "jaspTTest" / "TTestPairedSamples.qml", qml_dir / "jaspTTest" / "common" / "BarPlots.qml"]),
        ("singleProportion", [qml_dir / "jaspFrequencies" / "BinomialTest.qml"]),
    ]
    for key, paths in wrapped:
        spec = jct.MODULE.analyses[key].__jasp_analysis__
        model = spec.options_model
        valid = set(model.model_fields.keys())
        for finfo in model.model_fields.values():
            if finfo.alias:
                valid.add(finfo.alias)
        for p in paths:
            names = re.findall(r'name\s*:\s*"([^"]+)"', p.read_text(encoding="utf-8"))
            missing = [n for n in names if n not in valid and n != "allVariablesList"]
            assert missing == [], f"{key} missing controls from {p.name}: {missing}"


@pytest.mark.parametrize(
    ("fn", "opts"),
    [
        (jct.one_sample_tests, {}),
        (jct.independent_samples_tests, {}),
        (jct.paired_samples_tests, {}),
        (jct.single_proportion, {}),
        (jct.two_proportions, {}),
        (jct.multiple_proportions, {}),
        (jct.one_sample_poisson_rate, {"inputType": "rawData"}),
        (jct.two_sample_poisson_rate, {"inputType": "rawData"}),
        (jct.single_variance, {"inputType": "rawData"}),
        (jct.multiple_variances, {"inputType": "rawData"}),
        (jct.one_correlation, {}),
        (jct.two_correlations, {}),
        (jct.multiple_correlations, {}),
    ],
)
def test_layer0_unassigned_default_options(
    debug_df: pl.DataFrame, fn: Any, opts: dict[str, Any], tmp_path: Path
) -> None:
    res = jt.run(fn, debug_df, opts, tmp_path=tmp_path)
    jt.assert_valid_document(res.document)
    assert res.document.status == "complete"


# ── Layer 1: Golden Numerical Parity Across ALL 13 Analyses ──────────────────


def test_layer1_one_sample_tests(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["oneSampleTests"]["debug_contNormal_mu0_student_wilcoxon_z"]
    res = jt.run(
        jct.one_sample_tests,
        debug_df,
        {
            "dependent": ["contNormal"],
            "student": True,
            "wilcoxon": True,
            "zTest": True,
            "zTestSd": 1.0,
            "testValue": 0.0,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "effectSize": True,
            "effectSizeCi": True,
            "normalityTest": True,
            "descriptives": True,
            "vovkSellke": True,
        },
        tmp_path=tmp_path,
    )
    tbl = res.table("ttest_main")
    _assert_filtered_row_close(tbl, exp["student"], rel=1e-6, abs_tol=1e-6, test="Student")
    _assert_filtered_row_close(tbl, exp["wilcoxon"], rel=1e-4, abs_tol=1e-4, test="Wilcoxon")
    assert math.isclose(_find_row(tbl.rows or [], test="Wilcoxon")["p"], exp["wilcoxon"]["p"], rel_tol=1e-10)
    _assert_filtered_row_close(tbl, exp["z_test"], rel=1e-6, abs_tol=1e-6, test="Z")

    norm_rows = res.table("assumptions/normality").rows
    assert math.isclose(norm_rows[0]["W"], 0.961235439094, rel_tol=1e-6)
    desc_rows = res.table("descriptives").rows
    assert desc_rows[0]["n"] == 100
    assert math.isclose(desc_rows[0]["mean"], -0.18874858754, rel_tol=1e-6)


def test_layer1_independent_samples_tests(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["independentSamplesTests"]["debug_contNormal_facGender"]
    res = jt.run(
        jct.independent_samples_tests,
        debug_df,
        {
            "dependent": ["contNormal"],
            "group": "facGender",
            "welch": True,
            "student": True,
            "mannWhitneyU": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "effectSize": True,
            "effectSizeCi": True,
            "equalityOfVariancesTest": True,
            "equalityOfVariancesTestType": "levene",
            "normalityTest": True,
            "descriptives": True,
            "vovkSellke": True,
        },
        tmp_path=tmp_path,
    )
    tbl = res.table("ttest_main")
    _assert_filtered_row_close(tbl, exp["welch"], rel=1e-6, abs_tol=1e-6, test="Welch")
    _assert_filtered_row_close(tbl, exp["student"], rel=1e-6, abs_tol=1e-6, test="Student")
    _assert_filtered_row_close(tbl, exp["mannWhitney"], rel=1e-4, abs_tol=1e-4, test="Mann-Whitney")

    eqv_rows = res.table("assumptions/equality_of_variances").rows
    assert math.isclose(eqv_rows[0]["F"], 3.270279200303699, rel_tol=1e-6)
    res_bf = jt.run(
        jct.independent_samples_tests,
        debug_df,
        {
            "dependent": ["contNormal"],
            "group": "facGender",
            "equalityOfVariancesTest": True,
            "equalityOfVariancesTestType": "brownForsythe",
        },
        tmp_path=tmp_path / "bf",
    )
    assert math.isclose(res_bf.table("assumptions/equality_of_variances").rows[0]["F"], 3.13016285056192, rel_tol=1e-6)


def test_layer1_paired_samples_tests(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["pairedSamplesTests"]["debug_contcor1_contcor2"]
    res = jt.run(
        jct.paired_samples_tests,
        debug_df,
        {
            "pairs": [["contcor1", "contcor2"]],
            "student": True,
            "wilcoxon": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "effectSize": True,
            "effectSizeCi": True,
            "normalityTest": True,
            "descriptives": True,
            "vovkSellke": True,
        },
        tmp_path=tmp_path,
    )
    tbl = res.table("ttest_main")
    _assert_filtered_row_close(tbl, exp["student"], rel=1e-6, abs_tol=1e-6, test="Student")
    _assert_filtered_row_close(tbl, exp["wilcoxon"], rel=1e-4, abs_tol=1e-4, test="Wilcoxon")
    assert math.isclose(_find_row(tbl.rows or [], test="Wilcoxon")["p"], exp["wilcoxon"]["p"], rel_tol=1e-10)
    assert len(res.table("descriptives").rows) == 2


def test_layer1_single_proportion(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    res_raw = jt.run(
        jct.single_proportion,
        debug_df,
        {"variables": ["contBinom"], "testValue": 0.5, "ci": True, "vovkSellke": True},
        tmp_path=tmp_path / "raw",
    )
    jt.assert_table_close(
        res_raw.table("binomialTable"),
        oracle["singleProportion"]["debug_contBinom"],
        rel=1e-6,
        abs_tol=1e-6,
    )

    clean_df = pl.DataFrame({"outcome": ["success", "failure"], "n": [20.0, 30.0]})
    na_df = pl.DataFrame(
        {"outcome": ["success", "failure", None, None], "n": [20.0, 30.0, None, None]}
    )
    res_clean = jt.run(
        jct.single_proportion,
        clean_df,
        {"variables": ["outcome"], "counts": "n", "testValue": 0.5, "ci": True},
        tmp_path=tmp_path / "clean",
    )
    res_na = jt.run(
        jct.single_proportion,
        na_df,
        {"variables": ["outcome"], "counts": "n", "testValue": 0.5, "ci": True},
        tmp_path=tmp_path / "na",
    )
    jt.assert_table_close(
        res_clean.table("binomialTable"),
        oracle["singleProportion"]["counts_success_failure"],
        rel=1e-6,
        abs_tol=1e-6,
    )
    jt.assert_table_close(
        res_na.table("binomialTable"),
        res_clean.table("binomialTable").rows or [],
        rel=1e-9,
    )

    all_na = pl.DataFrame({"outcome": ["success", "failure"], "n": [None, None]})
    with pytest.raises(ValueError):
        jt.run(
            jct.single_proportion,
            all_na,
            {"variables": ["outcome"], "counts": "n"},
            tmp_path=tmp_path / "bad_counts",
        )


def test_layer1_two_proportions(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["twoProportions"]["debug_facGender_contBinom"]
    res1 = jt.run(
        jct.two_proportions,
        debug_df,
        {
            "factor": "facGender",
            "successes": "contBinom",
            "relativeRisk": True,
            "oddsRatio": True,
            "vovkSellke": True,
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesDisplay": "counts",
        },
        tmp_path=tmp_path / "raw_counts",
    )
    jt.assert_table_close(res1.table("mainTable"), exp["main"], rel=1e-5, abs_tol=1e-5)
    jt.assert_table_close(res1.table("effectSizeTable"), exp["effectSize"], rel=1e-6)
    jt.assert_table_close(res1.table("descriptivesTable"), exp["descriptives_counts"], rel=1e-6)

    res2 = jt.run(
        jct.two_proportions,
        debug_df,
        {
            "factor": "facGender",
            "successes": "contBinom",
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesDisplay": "proportions",
        },
        tmp_path=tmp_path / "raw_props",
    )
    jt.assert_table_close(res2.table("descriptivesTable"), exp["descriptives_proportions"], rel=1e-6)

    res3 = jt.run(
        jct.two_proportions,
        debug_df,
        {"factor": "facGender", "successes": "contBinom", "fisherTest": True, "oddsRatio": True},
        tmp_path=tmp_path / "fisher",
    )
    jt.assert_table_close(res3.table("mainTable"), exp["fisher"]["main"], rel=1e-5, abs_tol=1e-5)
    _assert_filtered_row_close(
        res3.table("effectSizeTable"),
        exp["fisher"]["fisher_or"],
        rel=5e-4,
        abs_tol=5e-4,
        measure="Odds ratio (Fisher's exact)",
    )

    res4 = jt.run(
        jct.two_proportions,
        debug_df,
        {"factor": "facGender", "successes": "contBinom", "alternative": "greater", "vovkSellke": True},
        tmp_path=tmp_path / "greater",
    )
    jt.assert_table_close(res4.table("mainTable"), exp["greater"]["main"], rel=1e-5, abs_tol=1e-5)

    agg_df = pl.DataFrame({"grp": ["A", "B"], "succ": [20.0, 35.0], "n": [50.0, 50.0]})
    res5 = jt.run(
        jct.two_proportions,
        agg_df,
        {"factor": "grp", "successes": "succ", "sampleSize": "n", "oddsRatio": True},
        tmp_path=tmp_path / "agg",
    )
    jt.assert_table_close(res5.table("mainTable"), oracle["twoProportions"]["aggregated"]["main"], rel=1e-6)
    jt.assert_table_close(res5.table("effectSizeTable"), oracle["twoProportions"]["aggregated"]["effectSize"], rel=1e-6)

    na2 = pl.DataFrame(
        {"grp": ["A", "B", None, None], "succ": [20.0, 35.0, None, None], "n": [50.0, 50.0, None, None]}
    )
    res_na2 = jt.run(
        jct.two_proportions,
        na2,
        {"factor": "grp", "successes": "succ", "sampleSize": "n", "oddsRatio": True},
        tmp_path=tmp_path / "na2",
    )
    assert any("2 rows with missing values were removed" in t for t in _footnote_texts(res_na2.table("mainTable")))

    zero_df = pl.DataFrame({"grp": ["A", "B"], "succ": [8.0, 0.0], "n": [20.0, 20.0]})
    res_z = jt.run(
        jct.two_proportions,
        zero_df,
        {"factor": "grp", "successes": "succ", "sampleSize": "n", "relativeRisk": True, "oddsRatio": True},
        tmp_path=tmp_path / "zero",
    )
    es_z = res_z.table("effectSizeTable")
    assert es_z.rows[1]["lower"] is None and es_z.rows[2]["lower"] is None
    assert any("relative-risk confidence interval is undefined" in t for t in _footnote_texts(es_z))
    assert any("odds-ratio confidence interval is undefined" in t for t in _footnote_texts(es_z))

    bad3 = pl.DataFrame({"grp": ["A", "B", "C"], "succ": [20.0, 30.0, 40.0], "n": [50.0, 50.0, 50.0]})
    with pytest.raises(ValueError):
        jt.run(
            jct.two_proportions,
            bad3,
            {"factor": "grp", "successes": "succ", "sampleSize": "n"},
            tmp_path=tmp_path / "bad3",
        )


def test_layer1_multiple_proportions(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp1 = oracle["multipleProportions"]["debug_facGender_contBinom"]
    res1 = jt.run(
        jct.multiple_proportions,
        debug_df,
        {
            "factor": "facGender",
            "successes": "contBinom",
            "vovkSellke": True,
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesDisplay": "counts",
        },
        tmp_path=tmp_path / "raw",
    )
    jt.assert_table_close(res1.table("mainTable"), exp1["main"], rel=1e-6)
    jt.assert_table_close(res1.table("descriptivesTable"), exp1["descriptives_counts"], rel=1e-6)

    agg3 = pl.DataFrame({"grp": ["A", "B", "C"], "succ": [20.0, 30.0, 40.0], "n": [50.0, 50.0, 50.0]})
    exp2 = oracle["multipleProportions"]["aggregated"]
    res2 = jt.run(
        jct.multiple_proportions,
        agg3,
        {
            "factor": "grp",
            "successes": "succ",
            "sampleSize": "n",
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesDisplay": "proportions",
        },
        tmp_path=tmp_path / "agg",
    )
    jt.assert_table_close(res2.table("mainTable"), exp2["main"], rel=1e-6)
    jt.assert_table_close(res2.table("descriptivesTable"), exp2["descriptives_proportions"], rel=1e-6)


def test_layer1_one_sample_poisson_rate(oracle: dict[str, Any], tmp_path: Path) -> None:
    exp = oracle["oneSamplePoissonRate"]
    res1 = jt.run(
        jct.one_sample_poisson_rate,
        _empty_df(),
        {
            "inputType": "summarized",
            "observedOccurrences": 12,
            "interval": 10.0,
            "testRate": 1.0,
            "exactTest": True,
            "normalApprox": True,
            "rateCi": True,
        },
        tmp_path=tmp_path / "sum2",
    )
    jt.assert_table_close(res1.table("outputTable"), exp["summarized_twoSided"], rel=1e-5, abs_tol=1e-5)

    res2 = jt.run(
        jct.one_sample_poisson_rate,
        _empty_df(),
        {
            "inputType": "summarized",
            "observedOccurrences": 12,
            "interval": 10.0,
            "testRate": 1.0,
            "alternative": "greater",
        },
        tmp_path=tmp_path / "sum_gt",
    )
    jt.assert_table_close(res2.table("outputTable"), exp["summarized_greater"], rel=1e-5, abs_tol=1e-5)

    raw_df = pl.DataFrame({"events": [2, 0, 3, 1, 4, 2], "exposure": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]})
    res3 = jt.run(
        jct.one_sample_poisson_rate,
        raw_df,
        {"inputType": "rawData", "count": "events", "time": "exposure", "testRate": 1.5, "rateCi": True},
        tmp_path=tmp_path / "raw",
    )
    jt.assert_table_close(res3.table("outputTable"), exp["raw_aggregated"], rel=1e-5, abs_tol=1e-5)


def test_layer1_two_sample_poisson_rate(oracle: dict[str, Any], tmp_path: Path) -> None:
    exp = oracle["twoSamplePoissonRate"]
    res1 = jt.run(
        jct.two_sample_poisson_rate,
        _empty_df(),
        {
            "inputType": "summarized",
            "groupOneOccurrences": 15,
            "groupOneInterval": 10.0,
            "groupTwoOccurrences": 8,
            "groupTwoInterval": 10.0,
            "testTarget": "difference",
            "testDifference": 0.0,
            "exactTest": True,
            "normalApprox": True,
            "pooledSe": True,
            "ratioCi": True,
            "ciMethod": "exact",
            "descriptives": True,
            "descriptiveCi": True,
        },
        tmp_path=tmp_path / "diff",
    )
    jt.assert_table_close(res1.table("outputTable"), exp["summarized_difference"]["main"], rel=1e-5, abs_tol=1e-5)
    jt.assert_table_close(res1.table("descriptivesTable"), exp["summarized_difference"]["descriptives"], rel=1e-5, abs_tol=1e-5)

    res2 = jt.run(
        jct.two_sample_poisson_rate,
        _empty_df(),
        {
            "inputType": "summarized",
            "groupOneOccurrences": 15,
            "groupOneInterval": 10.0,
            "groupTwoOccurrences": 8,
            "groupTwoInterval": 10.0,
            "testTarget": "ratio",
            "testRatio": 1.0,
            "exactTest": True,
            "normalApprox": True,
            "ratioCi": True,
            "ciMethod": "exact",
        },
        tmp_path=tmp_path / "ratio_exact",
    )
    jt.assert_table_close(res2.table("outputTable"), exp["summarized_ratio_exact"], rel=1e-5, abs_tol=1e-5)

    res3 = jt.run(
        jct.two_sample_poisson_rate,
        _empty_df(),
        {
            "inputType": "summarized",
            "groupOneOccurrences": 15,
            "groupOneInterval": 10.0,
            "groupTwoOccurrences": 8,
            "groupTwoInterval": 10.0,
            "testTarget": "ratio",
            "testRatio": 1.0,
            "exactTest": False,
            "normalApprox": True,
            "ratioCi": True,
            "ciMethod": "normal",
        },
        tmp_path=tmp_path / "ratio_wald",
    )
    jt.assert_table_close(res3.table("outputTable"), exp["summarized_ratio_wald"], rel=1e-5, abs_tol=1e-5)

    raw_two = pl.DataFrame(
        {"cnt": [2, 3, 1, 4, 0, 2, 1, 1, 0, 1], "grp": ["A"] * 5 + ["B"] * 5}
    )
    res4 = jt.run(
        jct.two_sample_poisson_rate,
        raw_two,
        {
            "inputType": "rawData",
            "count": "cnt",
            "group": "grp",
            "testTarget": "ratio",
            "testRatio": 1.0,
            "ratioCi": True,
        },
        tmp_path=tmp_path / "raw_two",
    )
    jt.assert_table_close(res4.table("outputTable"), exp["raw_ratio_no_interval"], rel=1e-5, abs_tol=1e-5)

    bad_grp = pl.DataFrame({"cnt": [2, 3, 1, 4, 0, 2], "grp": ["A", "B", "C", "A", "B", "C"]})
    with pytest.raises(ValueError):
        jt.run(
            jct.two_sample_poisson_rate,
            bad_grp,
            {"inputType": "rawData", "count": "cnt", "group": "grp"},
            tmp_path=tmp_path / "bad_grp",
        )


def test_layer1_single_variance(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["singleVariance"]
    res1 = jt.run(
        jct.single_variance,
        debug_df,
        {
            "dependent": ["contNormal"],
            "alternative": "two.sided",
            "normalityTest": True,
            "sdEstimate": True,
            "varEstimate": True,
            "varianceCi": True,
        },
        tmp_path=tmp_path / "two_sided",
    )
    jt.assert_table_close(res1.table("outputTable"), exp["debug_twoSided_chiSquare"]["main"], rel=1e-6)
    jt.assert_table_close(
        res1.table("assumptionChecks/normalityTest"),
        exp["debug_twoSided_chiSquare"]["normality"],
        rel=1e-6,
    )

    res2 = jt.run(
        jct.single_variance,
        debug_df,
        {
            "dependent": ["contNormal"],
            "alternative": "greater",
            "ciMethod": "bonett",
            "varEstimate": True,
            "varianceCi": True,
        },
        tmp_path=tmp_path / "greater",
    )
    jt.assert_table_close(res2.table("outputTable"), exp["debug_greater_bonett"], rel=1e-6)
    assert res2.table("outputTable").rows[0]["ciUpper"] == "Inf"

    res3 = jt.run(
        jct.single_variance,
        debug_df,
        {
            "dependent": ["contNormal"],
            "alternative": "less",
            "ciMethod": "bonett",
            "varEstimate": True,
            "varianceCi": True,
        },
        tmp_path=tmp_path / "less",
    )
    jt.assert_table_close(res3.table("outputTable"), exp["debug_less_bonett"], rel=1e-6)

    res4 = jt.run(
        jct.single_variance,
        _empty_df(),
        {
            "inputType": "summarized",
            "sampleVariance": 4.2,
            "sampleSize": 30,
            "testVariance": 1.0,
            "varEstimate": True,
            "sdEstimate": True,
            "varianceCi": True,
            "ciMethod": "chiSquare",
        },
        tmp_path=tmp_path / "sum",
    )
    jt.assert_table_close(res4.table("outputTable"), exp["summarized_v42_n30"], rel=1e-6)

    res_df2 = jt.run(
        jct.single_variance,
        _empty_df(),
        {"inputType": "summarized", "sampleVariance": 4.2, "sampleSize": 3, "varEstimate": True, "varianceCi": True},
        tmp_path=tmp_path / "df2",
    )
    assert math.isclose(res_df2.table("outputTable").rows[0]["pValue"], math.exp(-4.2), rel_tol=1e-6)

    res_df99 = jt.run(
        jct.single_variance,
        _empty_df(),
        {"inputType": "summarized", "sampleVariance": 15.0, "sampleSize": 100, "varEstimate": True},
        tmp_path=tmp_path / "df99",
    )
    assert 0.0 < res_df99.table("outputTable").rows[0]["pValue"] < 1e-200

    boot_opts = {
        "dependent": ["contNormal"],
        "varEstimate": True,
        "sdEstimate": True,
        "varianceCi": True,
        "sdCi": True,
        "ciMethod": "bootstrap",
        "setSeed": True,
        "seed": 1,
    }
    rb1 = jt.run(jct.single_variance, debug_df, boot_opts, tmp_path=tmp_path / "b1")
    rb2 = jt.run(jct.single_variance, debug_df, boot_opts, tmp_path=tmp_path / "b2")
    rb_s42 = jt.run(jct.single_variance, debug_df, {**boot_opts, "seed": 42}, tmp_path=tmp_path / "b42")
    row_b1 = rb1.table("outputTable").rows[0]
    row_b2 = rb2.table("outputTable").rows[0]
    assert row_b1["ciLower"] == row_b2["ciLower"] and row_b1["ciUpper"] == row_b2["ciUpper"]
    assert row_b1["ciLower"] < row_b1["varEst"] < row_b1["ciUpper"]
    assert not math.isclose(row_b1["ciLower"], rb_s42.table("outputTable").rows[0]["ciLower"], rel_tol=1e-9)
    assert math.isclose(row_b1["sdCiLower"], math.sqrt(row_b1["ciLower"]), rel_tol=1e-9)
    assert math.isclose(row_b1["sdCiUpper"], math.sqrt(row_b1["ciUpper"]), rel_tol=1e-9)

    sum_boot = jt.run(
        jct.single_variance,
        _empty_df(),
        {
            "inputType": "summarized",
            "sampleVariance": 4.2,
            "sampleSize": 30,
            "ciMethod": "bootstrap",
            "varEstimate": True,
            "varianceCi": True,
        },
        tmp_path=tmp_path / "sum_boot",
    )
    assert any("require the raw observations" in t for t in _footnote_texts(sum_boot.table("outputTable")))

    with pytest.raises(ValueError):
        jt.run(
            jct.single_variance,
            pl.DataFrame({"a": [1.0, 2.0, float("inf")]}),
            {"dependent": ["a"]},
            tmp_path=tmp_path / "err_inf",
        )
    with pytest.raises(ValueError):
        jt.run(
            jct.single_variance,
            pl.DataFrame({"a": [1.0, 1.0, 1.0, 1.0, 1.0]}),
            {"dependent": ["a"]},
            tmp_path=tmp_path / "err_zero",
        )


def test_layer1_multiple_variances(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["multipleVariances"]
    res1 = jt.run(
        jct.multiple_variances,
        debug_df,
        {"dependent": ["contNormal"], "factor": "facFive", "leveneTest": True, "normalityTest": True, "varianceRatioCi": True},
        tmp_path=tmp_path / "fac5",
    )
    jt.assert_table_close(res1.table("outputTable"), exp["levene_facFive"], rel=1e-6)
    jt.assert_table_close(res1.table("assumptionChecks/normalityTest"), exp["normality_facFive"], rel=1e-6)
    assert any("only available for 2 groups" in t for t in _footnote_texts(res1.table("varianceRatioTable")))

    res2 = jt.run(
        jct.multiple_variances,
        debug_df,
        {
            "dependent": ["contNormal"],
            "factor": "facGender",
            "fTest": True,
            "leveneTest": True,
            "bartlettTest": True,
            "bonettTest": True,
            "descriptives": True,
            "varianceCi": True,
            "ciMethod": "chiSquare",
            "varianceRatioCi": True,
        },
        tmp_path=tmp_path / "fac2_chi",
    )
    jt.assert_table_close(res2.table("outputTable"), exp["all_four_facGender"]["main"], rel=1e-5, abs_tol=1e-5)
    jt.assert_table_close(res2.table("descriptivesTable"), exp["all_four_facGender"]["descriptives_chiSquare"], rel=1e-6)
    jt.assert_table_close(res2.table("varianceRatioTable"), exp["all_four_facGender"]["varianceRatio"], rel=1e-6)

    res3 = jt.run(
        jct.multiple_variances,
        debug_df,
        {
            "dependent": ["contNormal"],
            "factor": "facGender",
            "leveneTest": True,
            "descriptives": True,
            "varianceCi": True,
            "ciMethod": "bonett",
        },
        tmp_path=tmp_path / "fac2_bonett",
    )
    jt.assert_table_close(res3.table("descriptivesTable"), exp["all_four_facGender"]["descriptives_bonett"], rel=1e-6)

    sg2 = [
        {"groupName": "A", "variance": 4.2, "n": 30},
        {"groupName": "B", "variance": 6.1, "n": 28},
    ]
    res4 = jt.run(
        jct.multiple_variances,
        _empty_df(),
        {
            "inputType": "summarized",
            "summarizedGroups": sg2,
            "fTest": True,
            "bartlettTest": True,
            "descriptives": True,
            "varianceCi": True,
            "ciMethod": "chiSquare",
            "varianceRatioCi": True,
        },
        tmp_path=tmp_path / "sum2",
    )
    jt.assert_table_close(res4.table("outputTable"), exp["summarized_twoGroups"]["main"], rel=1e-6)
    jt.assert_table_close(res4.table("descriptivesTable"), exp["summarized_twoGroups"]["descriptives"], rel=1e-6)
    jt.assert_table_close(res4.table("varianceRatioTable"), exp["summarized_twoGroups"]["varianceRatio"], rel=1e-6)

    sg3 = [*sg2, {"groupName": "C", "variance": 5.0, "n": 31}]
    res5 = jt.run(
        jct.multiple_variances,
        _empty_df(),
        {"inputType": "summarized", "summarizedGroups": sg3, "fTest": True, "bartlettTest": True},
        tmp_path=tmp_path / "sum3",
    )
    jt.assert_table_close(res5.table("outputTable"), exp["summarized_threeGroups"], rel=1e-6)
    assert any("only available for 2 groups" in t for t in _footnote_texts(res5.table("outputTable")))


def test_layer1_one_correlation(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["oneCorrelation"]
    res1 = jt.run(
        jct.one_correlation,
        debug_df,
        {
            "firstVariable": "contcor1",
            "secondVariable": "contcor2",
            "ci": True,
            "effectSize": True,
            "vovkSellke": True,
            "scatterPlot": False,
        },
        tmp_path=tmp_path / "p2",
    )
    jt.assert_table_close(res1.table("outputTable"), exp["pearson_twoSided"], rel=1e-6)

    res2 = jt.run(
        jct.one_correlation,
        debug_df,
        {
            "firstVariable": "contcor1",
            "secondVariable": "contcor2",
            "testValue": 0.3,
            "alternative": "greater",
            "scatterPlot": False,
        },
        tmp_path=tmp_path / "p_gt",
    )
    jt.assert_table_close(res2.table("outputTable"), exp["pearson_testValue03_greater"], rel=1e-6)

    res3 = jt.run(
        jct.one_correlation,
        debug_df,
        {
            "firstVariable": "contcor1",
            "secondVariable": "contcor2",
            "pearson": False,
            "spearman": True,
            "kendall": True,
            "scatterPlot": False,
        },
        tmp_path=tmp_path / "sk",
    )
    tbl3 = res3.table("outputTable")
    _assert_filtered_row_close(tbl3, exp["spearman_kendall"]["spearman"], rel=1e-5, test="Spearman's rho")
    _assert_filtered_row_close(tbl3, exp["spearman_kendall"]["kendall"], rel=1e-5, test="Kendall's tau B")

    b_opts = {
        "firstVariable": "contcor1",
        "secondVariable": "contcor2",
        "spearman": True,
        "kendall": True,
        "ci": True,
        "ciBootstrap": True,
        "ciBootstrapSamples": 200,
        "setSeed": True,
        "seed": 1,
        "scatterPlot": False,
    }
    rb1 = jt.run(jct.one_correlation, debug_df, b_opts, tmp_path=tmp_path / "cb1")
    rb2 = jt.run(jct.one_correlation, debug_df, {**b_opts, "seed": 2}, tmp_path=tmp_path / "cb2")
    assert rb1.table("outputTable").rows[0]["lowerCi"] != rb2.table("outputTable").rows[0]["lowerCi"]
    rb_less = jt.run(
        jct.one_correlation,
        debug_df,
        {**b_opts, "alternative": "less"},
        tmp_path=tmp_path / "cb_less",
    )
    assert all(r["lowerCi"] == -1.0 for r in rb_less.table("outputTable").rows)


def test_layer1_two_correlations(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    exp = oracle["twoCorrelations"]
    r_ind = jt.run(
        jct.two_correlations,
        debug_df,
        {
            "samples": "independent",
            "independentVariable1": "contcor1",
            "independentVariable2": "contcor2",
            "groupingVariable": "facGender",
            "ci": True,
            "scatterPlot": False,
        },
        tmp_path=tmp_path / "ind",
    )
    jt.assert_table_close(r_ind.table("outputTable"), exp["independent"], rel=1e-6)

    r_ov = jt.run(
        jct.two_correlations,
        debug_df,
        {
            "samples": "dependent",
            "dependentType": "overlapping",
            "commonVariable": "contNormal",
            "overlapVariable1": "contcor1",
            "overlapVariable2": "contcor2",
            "ci": True,
            "scatterPlot": False,
        },
        tmp_path=tmp_path / "ov",
    )
    jt.assert_table_close(r_ov.table("outputTable"), exp["dependent_overlapping"], rel=1e-6)

    r_nov = jt.run(
        jct.two_correlations,
        debug_df,
        {
            "samples": "dependent",
            "dependentType": "nonoverlapping",
            "nonoverlapVariable1": "contcor1",
            "nonoverlapVariable2": "contcor2",
            "nonoverlapVariable3": "contNormal",
            "nonoverlapVariable4": "contGamma",
            "ci": True,
            "scatterPlot": False,
        },
        tmp_path=tmp_path / "nov",
    )
    jt.assert_table_close(r_nov.table("outputTable"), exp["dependent_nonoverlapping"], rel=1e-6)

    with pytest.raises(ValueError):
        jt.run(
            jct.two_correlations,
            debug_df,
            {
                "samples": "independent",
                "independentVariable1": "contcor1",
                "independentVariable2": "contcor2",
                "groupingVariable": "facFive",
                "scatterPlot": False,
            },
            tmp_path=tmp_path / "bad5",
        )


def test_layer1_multiple_correlations(
    debug_df: pl.DataFrame, oracle: dict[str, Any], tmp_path: Path
) -> None:
    res = jt.run(
        jct.multiple_correlations,
        debug_df,
        {"variables": ["contcor1", "contcor2"], "ci": True},
        tmp_path=tmp_path / "pw",
    )
    jt.assert_table_close(res.table("mainTable"), oracle["multipleCorrelations"]["pairwise_pearson"], rel=1e-6)

    res_full = jt.run(
        jct.multiple_correlations,
        debug_df,
        {
            "variables": ["contcor1", "contcor2", "contNormal"],
            "partialOutVariables": ["contGamma"],
            "spearman": True,
            "kendallsTauB": True,
            "pairwiseDisplay": False,
            "ci": True,
            "crossProducts": True,
            "covariance": True,
            "assumptionCheckMultivariateShapiro": True,
            "assumptionCheckPairwiseShapiro": True,
            "meansAndSd": True,
        },
        tmp_path=tmp_path / "matrix",
    )
    jt.assert_valid_document(res_full.document)
    assert len(res_full.table("mainTable").rows) >= 3
    assert len(res_full.table("descriptivesTable").rows) == 4
    mv_rows = res_full.table("multivariateAssumptionsTable").rows
    assert len(mv_rows) == 4
    assert [r["vars"] for r in mv_rows] == ["All", "Conditioned", "Conditioning", "Residuals"]
    assert math.isclose(mv_rows[1]["statistic"], 0.9770954444110304, rel_tol=1e-9)
    assert math.isclose(mv_rows[1]["p"], 0.01680822939895629, rel_tol=1e-9)
    assert math.isclose(mv_rows[3]["statistic"], 0.9766182723593291, rel_tol=1e-9)
    assert math.isclose(mv_rows[3]["p"], 0.01385875334664532, rel_tol=1e-9)
    assert len(res_full.table("pairwiseAssumptionsTable").rows) >= 1


def test_parity_means_wilcoxon_and_mann_whitney(tmp_path: Path) -> None:
    """Parity regression for exact/asymptotic Wilcoxon, Mann-Whitney r_rb, Student Levene footnote, paired descriptives, and zero-var guards."""
    import numpy as np

    # 1. Exact Wilcoxon with ties + exact zeros dropped (n < 50; matches stats::wilcox.test(x[x != 0]))
    res_tz = jt.run(
        jct.one_sample_tests,
        pl.DataFrame({"x": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 0.0, 0.0]}),
        {"dependent": ["x"], "student": False, "wilcoxon": True, "meanDifference": True, "meanDifferenceCi": True},
        tmp_path=tmp_path / "w_tz",
    )
    row_tz = res_tz.table("ttest_main").rows[0]
    assert row_tz["stat"] == 21.0
    assert math.isclose(row_tz["p"], 0.03125, rel_tol=1e-12)
    assert math.isclose(row_tz["location"], 2.0, rel_tol=1e-6)
    assert math.isclose(row_tz["ci_lo"], 1.0, rel_tol=1e-6)
    assert math.isclose(row_tz["ci_hi"], 3.0, rel_tol=1e-6)

    # 2. Small-sample n=5 Wilcoxon achieved confidence level & footnote
    df5 = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    res_w5 = jt.run(
        jct.one_sample_tests,
        df5,
        {
            "dependent": ["x"],
            "student": False,
            "wilcoxon": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "meanDifferenceCiLevel": 0.90,
        },
        tmp_path=tmp_path / "w_n5",
    )
    r5 = res_w5.table("ttest_main").rows[0]
    assert r5["stat"] == 15.0 and math.isclose(r5["p"], 0.0625, rel_tol=1e-12)
    assert math.isclose(r5["ci_lo"], 1.0, rel_tol=1e-6) and math.isclose(r5["ci_hi"], 5.0, rel_tol=1e-6)
    assert any("Using 93.8% instead." in t for t in _footnote_texts(res_w5.table("ttest_main")))

    # 3. Asymptotic n=60 Wilcoxon continuity correction + uniroot HL/CI
    x60 = [(i - 25.3 + 0.1 * math.sin(i)) for i in range(1, 61)]
    res_w60 = jt.run(
        jct.one_sample_tests,
        pl.DataFrame({"x": x60}),
        {"dependent": ["x"], "student": False, "wilcoxon": True, "meanDifference": True, "meanDifferenceCi": True},
        tmp_path=tmp_path / "w_60",
    )
    r60 = res_w60.table("ttest_main").rows[0]
    assert r60["stat"] == 1205.0
    assert math.isclose(r60["p"], 0.0330739809373302, rel_tol=1e-11)
    assert math.isclose(r60["location"], 5.20597393288284, rel_tol=1e-7)
    assert math.isclose(r60["ci_lo"], 0.235020843781343, rel_tol=1e-7)
    assert math.isclose(r60["ci_hi"], 10.121030410717742, rel_tol=1e-7)

    # 4. Exact n=12 Mann-Whitney + negative r_rb + MW-only columns omit df/se_diff
    df_mw = pl.DataFrame(
        {"y": [float(i) for i in range(1, 13)] + [float(i) for i in range(4, 16)], "g": [2] * 12 + [10] * 12}
    )
    res_mw = jt.run(
        jct.independent_samples_tests,
        df_mw,
        {
            "dependent": ["y"],
            "group": "g",
            "welch": False,
            "student": False,
            "mannWhitneyU": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "effectSize": True,
        },
        tmp_path=tmp_path / "mw12",
    )
    mw_tbl = res_mw.table("ttest_main")
    assert "df" not in [c.key for c in mw_tbl.columns]
    assert "se_diff" not in [c.key for c in mw_tbl.columns]
    rmw = mw_tbl.rows[0]
    assert rmw["stat"] == 40.5
    assert math.isclose(rmw["p"], 0.0714248734170662, rel_tol=1e-11)
    assert math.isclose(rmw["mean_diff"], -3.0, rel_tol=1e-6)
    assert math.isclose(rmw["ci_lo"], -6.0, rel_tol=1e-6)
    assert math.isclose(rmw["ci_hi"], 0.0, abs_tol=1e-6)
    assert math.isclose(rmw["effect_size"], -0.4375, rel_tol=1e-12)

    # 5. Student-only Levene/Brown-Forsythe p < .05 warning footnote even when equalityOfVariancesTest=False
    df_het = pl.DataFrame(
        {"y": [-3.0, -2.0, -1.0, -4.0, -2.5, -1.5, -3.5, -0.5, 0.0, 100.0, -100.0, 200.0, -200.0, 300.0, -300.0, 400.0], "g": ["A"] * 8 + ["B"] * 8}
    )
    res_het = jt.run(
        jct.independent_samples_tests,
        df_het,
        {"dependent": ["y"], "group": "g", "welch": False, "student": True, "equalityOfVariancesTest": False, "descriptives": True},
        tmp_path=tmp_path / "het",
    )
    assert any("Brown-Forsythe test is significant" in t or "Levene's test is significant" in t for t in _footnote_texts(res_het.table("ttest_main")))
    assert res_het.table("descriptives").rows[0]["cv"] < 0.0  # signed CV = sd / mean

    # 6. Zero-variance guards & paired constant single var + marginal descriptives
    with pytest.raises(ValueError):
        jt.run(jct.one_sample_tests, pl.DataFrame({"x": [5.0] * 6}), {"dependent": ["x"]}, tmp_path=tmp_path / "zv1")
    with pytest.raises(ValueError):
        jt.run(
            jct.independent_samples_tests,
            pl.DataFrame({"y": [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0], "g": ["A"] * 4 + ["B"] * 4}),
            {"dependent": ["y"], "group": "g"},
            tmp_path=tmp_path / "zv2",
        )
    with pytest.raises(ValueError):
        jt.run(
            jct.paired_samples_tests,
            pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 3.0, 4.0, 5.0]}),
            {"pairs": [["a", "b"]]},
            tmp_path=tmp_path / "zv3",
        )

    res_pc = jt.run(
        jct.paired_samples_tests,
        pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [1.0] * 5}),
        {"pairs": [["a", "b"]], "student": True, "effectSize": True, "effectSizeCorrection": True},
        tmp_path=tmp_path / "pc",
    )
    rpc = res_pc.table("ttest_main").rows[0]
    assert math.isclose(rpc["stat"], math.sqrt(8.0), rel_tol=1e-9)
    assert math.isnan(float(rpc["effect_size"]))

    df_pm = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 4.0, 3.0, None, None], "c": [1.5, 2.1, 3.4, 4.2, 5.9]})
    res_pm = jt.run(jct.paired_samples_tests, df_pm, {"pairs": [["a", "b"], ["a", "c"]], "descriptives": True, "naAction": "perDependent"}, tmp_path=tmp_path / "pm")
    a_desc = _find_row(res_pm.table("descriptives").rows, var="a")
    assert a_desc["n"] == 5

    # 7. Shapiro-Wilk > 5000 returns NaN with footnote
    big_x = np.linspace(-2.0, 2.0, 5005).tolist()
    res_big = jt.run(jct.single_variance, pl.DataFrame({"x": big_x}), {"dependent": ["x"], "normalityTest": True}, tmp_path=tmp_path / "sv_big")
    nbig = res_big.table("assumptionChecks/normalityTest").rows[0]
    assert math.isnan(float(nbig["W"])) and math.isnan(float(nbig["pValue"]))
    assert any("5000" in t for t in _footnote_texts(res_big.table("assumptionChecks/normalityTest")))


def test_parity_numeric_group_ordering(tmp_path: Path) -> None:
    """Numeric grouping columns c(2, 10) sort numerically ('2' before '10'), not lexicographically."""
    df_means = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0], "g": [2] * 4 + [10] * 4})
    r_ind = jt.run(jct.independent_samples_tests, df_means, {"dependent": ["y"], "group": "g", "descriptives": True}, tmp_path=tmp_path / "ord_ind")
    assert [r["group"] for r in r_ind.table("descriptives").rows] == ["2", "10"]

    df_prop = pl.DataFrame({"g": [2, 2, 2, 2, 10, 10, 10, 10], "succ": [0, 1, 0, 0, 1, 1, 1, 0]})
    r_tp = jt.run(jct.two_proportions, df_prop, {"factor": "g", "successes": "succ", "descriptivesTable": True}, tmp_path=tmp_path / "ord_tp")
    assert [r["level"] for r in r_tp.table("descriptivesTable").rows] == ["2", "10"]

    df_mp = pl.DataFrame({"g": [2, 2, 2, 10, 10, 10, 20, 20, 20], "succ": [0, 1, 0, 1, 1, 0, 1, 1, 1]})
    r_mp = jt.run(jct.multiple_proportions, df_mp, {"factor": "g", "successes": "succ", "descriptivesTable": True}, tmp_path=tmp_path / "ord_mp")
    assert [r["level"] for r in r_mp.table("descriptivesTable").rows] == ["2", "10", "20"]

    df_pr = pl.DataFrame({"cnt": [1.0, 2.0, 5.0, 6.0], "g": [2, 2, 10, 10]})
    r_pr = jt.run(jct.two_sample_poisson_rate, df_pr, {"count": "cnt", "group": "g", "descriptives": True}, tmp_path=tmp_path / "ord_pr")
    assert [r["groupName"] for r in r_pr.table("descriptivesTable").rows] == ["2", "10"]

    r_mv = jt.run(jct.multiple_variances, df_means, {"dependent": ["y"], "factor": "g", "descriptives": True}, tmp_path=tmp_path / "ord_mv")
    assert [r["group"] for r in r_mv.table("descriptivesTable").rows] == ["2", "10"]

    df_tc = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 5.0, 5.0, 3.0, 2.0, 1.0], "g": [2] * 4 + [10] * 4})
    r_tc = jt.run(jct.two_correlations, df_tc, {"samples": "independent", "independentVariable1": "x", "independentVariable2": "y", "groupingVariable": "g"}, tmp_path=tmp_path / "ord_tc")
    assert "Group 2" in r_tc.table("outputTable").rows[0]["term"]
    assert "Group 10" in r_tc.table("outputTable").rows[1]["term"]


def test_parity_poisson_and_variances_edge_cases(tmp_path: Path) -> None:
    """Parity for Poisson Inf/alignment/(0,0) and Variance Bonett n=4, chi2=1e6, BCa, F zero-var, QQ warning."""
    import numpy as np
    from jasp_classical_tests.variances import _bca_bootstrap_variance_ci, _bonett_variance_ci, _two_sided_pvalue_sv

    # Poisson Inf + alignment + double zero
    with pytest.raises(ValueError, match="Inf"):
        jt.run(jct.one_sample_poisson_rate, pl.DataFrame({"c": [1.0, float("inf")]}), {"count": "c"}, tmp_path=tmp_path / "p_inf1")
    with pytest.raises(ValueError, match="Inf"):
        jt.run(jct.two_sample_poisson_rate, pl.DataFrame({"c": [1.0, 2.0], "t": [1.0, float("inf")], "g": ["A", "B"]}), {"count": "c", "time": "t", "group": "g"}, tmp_path=tmp_path / "p_inf2")

    res_p00 = jt.run(
        jct.two_sample_poisson_rate,
        pl.DataFrame({"c": [0.0, 0.0], "t": [10.0, 10.0], "g": ["A", "B"]}),
        {"count": "c", "time": "t", "group": "g", "testTarget": "ratio", "exactTest": True, "normalApprox": False, "ratioCi": True},
        tmp_path=tmp_path / "p_00",
    )
    row_p00 = res_p00.table("outputTable").rows[0]
    assert math.isnan(float(row_p00["effect"]))
    assert math.isclose(row_p00["pValue"], 1.0, rel_tol=1e-12)
    assert row_p00["ciLower"] == 0.0 and math.isinf(float(row_p00["ciUpper"]))

    # Single variance: Bonett n=4, chi2=1e6, BCa
    lo_b4, hi_b4 = _bonett_variance_ci(np.array([1.0, 2.0, 4.0, 8.0]), 0.95)
    assert math.isclose(lo_b4, 0.4404278530450603, rel_tol=1e-9)
    assert math.isclose(hi_b4, 801.6830946662423, rel_tol=1e-9)
    assert _two_sided_pvalue_sv(1e6, 10) == 0.0
    lo_bca, hi_bca = _bca_bootstrap_variance_ci(np.array([1.2, 2.5, 3.1, 4.8, 5.0, 6.2, 7.1, 8.3]), 0.95, n_boot=500, seed=1)
    assert 0.0 < lo_bca < hi_bca < float("inf")

    # Multiple variances: zero-variance group F-test & Bartlett + QQ callout
    df_zv = pl.DataFrame({"y": [2.0, 3.0, 4.0, 5.0, 1.0, 1.0, 1.0, 1.0], "g": ["A"] * 4 + ["B"] * 4})
    res_zv = jt.run(
        jct.multiple_variances,
        df_zv,
        {"dependent": ["y"], "factor": "g", "fTest": True, "bartlettTest": True, "qqPlot": True},
        tmp_path=tmp_path / "mv_zv",
    )
    f_row = _find_row(res_zv.table("outputTable").rows, test="F")
    b_row = _find_row(res_zv.table("outputTable").rows, test="Bartlett's")
    assert math.isinf(float(f_row["stat"])) and f_row["p"] == 0.0
    assert math.isinf(float(b_row["stat"])) and b_row["p"] == 0.0
    callouts = [n for n in res_zv.document.nodes if getattr(n, "type", None) == "callout"]
    assert any("insufficient observations for a Q-Q plot" in getattr(c, "content", "") for c in callouts)


def test_parity_correlations_edge_cases_and_matrix(debug_df: pl.DataFrame, tmp_path: Path) -> None:
    """Parity for Spearman n<=9 exact DP, twoCorrelations |r|=1, matrix lower-triangle, MV Shapiro, Royston abs(r), Mardia ddof=1, cell flags, partial cov/boot."""
    import numpy as np
    from jasp_classical_tests.correlations import _mardia_test, _multivariate_shapiro, _royston_test

    # 1. Exact Spearman n=7 S=4 & n=3 rho=1
    df_s7 = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "y": [1.0, 2.0, 4.0, 3.0, 5.0, 7.0, 6.0]})
    r_s7 = jt.run(jct.one_correlation, df_s7, {"firstVariable": "x", "secondVariable": "y", "pearson": False, "spearman": True}, tmp_path=tmp_path / "s7")
    assert math.isclose(r_s7.table("outputTable").rows[0]["p"], 0.006746031746031746, rel_tol=1e-10)
    r_s7_l = jt.run(jct.one_correlation, df_s7, {"firstVariable": "x", "secondVariable": "y", "pearson": False, "spearman": True, "alternative": "less"}, tmp_path=tmp_path / "s7l")
    assert math.isclose(r_s7_l.table("outputTable").rows[0]["p"], 0.9986111111111111, rel_tol=1e-10)
    r_s3 = jt.run(jct.one_correlation, pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}), {"firstVariable": "x", "secondVariable": "y", "pearson": False, "spearman": True}, tmp_path=tmp_path / "s3")
    assert math.isclose(r_s3.table("outputTable").rows[0]["p"], 1.0 / 3.0, rel_tol=1e-10)

    # 2. twoCorrelations |r| == 1 boundary does not crash
    df_tc1 = pl.DataFrame({"x": [1.0, 2.0, 4.0, 8.0, 1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 8.0, 16.0, 2.0, 1.0, 4.0, 3.0], "g": ["A"] * 4 + ["B"] * 4})
    res_tc1 = jt.run(jct.two_correlations, df_tc1, {"samples": "independent", "independentVariable1": "x", "independentVariable2": "y", "groupingVariable": "g", "ci": True}, tmp_path=tmp_path / "tc1")
    assert res_tc1.table("outputTable").rows[0]["est"] == 1.0
    df_tc1_ov = pl.DataFrame({"c": [1.0, 2.0, 4.0, 8.0], "v1": [2.0, 4.0, 8.0, 16.0], "v2": [1.0, 3.0, 2.0, 5.0]})
    res_tc1_ov = jt.run(jct.two_correlations, df_tc1_ov, {"samples": "dependent", "dependentType": "overlapping", "commonVariable": "c", "overlapVariable1": "v1", "overlapVariable2": "v2", "ci": True}, tmp_path=tmp_path / "tc1_ov")
    assert res_tc1_ov.table("outputTable").rows[0]["est"] == 1.0

    # 3. multipleCorrelations: matrix lower triangle, all-method effectSize/SE, partial raw cov, cell flags, boot, partial pairwise descriptives
    res_mc = jt.run(
        jct.multiple_correlations,
        debug_df,
        {
            "variables": ["contcor1", "contcor2", "contNormal"],
            "partialOutVariables": ["contGamma"],
            "pearson": True,
            "spearman": True,
            "kendallsTauB": True,
            "pairwiseDisplay": False,
            "effectSize": True,
            "covariance": True,
            "significanceFlagged": True,
            "ci": True,
        },
        tmp_path=tmp_path / "mc_mat",
    )
    mtbl = res_mc.table("mainTable")
    assert mtbl.rows[0]["v1_pearson_estimate"] == "\u2014"
    assert mtbl.rows[0]["v2_pearson_estimate"] is None  # upper triangle blank
    assert math.isclose(mtbl.rows[1]["v1_pearson_estimate"], 0.655872868911791, rel_tol=1e-9)
    assert math.isclose(mtbl.rows[1]["v1_spearman_estimate"], 0.689239762704496, rel_tol=1e-9)
    assert math.isclose(mtbl.rows[1]["v1_covariance"], 0.667546602712385, rel_tol=1e-9)
    assert "v1_spearman_effectSize" in mtbl.rows[1]
    assert mtbl.rows[1]["v1_spearman_seEffectSize"] is None
    fn_txts = [f.text for f in mtbl.footnotes]
    assert any("* p < .05, ** p < .01, *** p < .001" in t for t in fn_txts)
    assert sum(1 for t in fn_txts if t in ("* p < .05", "** p < .01", "*** p < .001")) == 0

    # 4. Exact MV Shapiro snapshot (4-var debug.csv) + Mardia ddof=1 + Royston abs(r)
    mat4 = debug_df.select(["contNormal", "contGamma", "contcor1", "debMiss30"]).drop_nulls().to_numpy()
    w4, p4 = _multivariate_shapiro(mat4)
    assert math.isclose(w4, 0.9519372364435587, rel_tol=1e-9)
    assert math.isclose(p4, 1.2629237463721874e-05, rel_tol=1e-9)
    mat3_m = debug_df.select(["contcor1", "contcor2", "contNormal"]).drop_nulls().to_numpy()
    md = _mardia_test(mat3_m)
    assert math.isclose(md["skew_stat"], 14.14196034467, rel_tol=1e-7)
    assert math.isclose(md["kurt_stat"], 1.111007351949, rel_tol=1e-7)
    rng = np.random.default_rng(7)
    z0 = rng.normal(size=40)
    h_r, p_r = _royston_test(np.column_stack([z0, -0.6 * z0 + 0.8 * rng.normal(size=40), 0.6 * z0 + 0.8 * rng.normal(size=40)]))
    assert math.isfinite(h_r) and 0.0 < p_r <= 1.0

    # 5. Partial pairwise excludes partialOutVariables NAs from Descriptives/CrossProducts + percentile bootstrap
    df_pna = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0], "z": [1.0, 2.0, 3.0, 4.0, 5.0, None]})
    res_pna = jt.run(
        jct.multiple_correlations,
        df_pna,
        {"variables": ["x", "y"], "partialOutVariables": ["z"], "naAction": "pairwise", "meansAndSd": True, "ci": True, "ciBootstrap": True, "ciBootstrapSamples": 100},
        tmp_path=tmp_path / "mc_pna",
    )
    assert _find_row(res_pna.table("descriptivesTable").rows, var="x")["N"] == 5
    lo_b = res_pna.table("mainTable").rows[0]["pearson_lower.ci"]
    hi_b = res_pna.table("mainTable").rows[0]["pearson_upper.ci"]
    assert -1.0 <= lo_b <= hi_b <= 1.0


# ── Layer 2: Warm CAS Cache Hit Assertions ───────────────────────────────────


@pytest.mark.parametrize(
    ("fn", "base_opts", "warm_opts"),
    [
        (
            jct.one_sample_tests,
            {"dependent": ["contNormal"], "student": True},
            {"dependent": ["contNormal"], "student": True, "vovkSellke": True, "descriptives": True},
        ),
        (
            jct.independent_samples_tests,
            {"dependent": ["contNormal"], "group": "facGender", "welch": True},
            {"dependent": ["contNormal"], "group": "facGender", "welch": True, "meanDifference": True, "descriptives": True},
        ),
        (
            jct.two_proportions,
            {"factor": "facGender", "successes": "contBinom"},
            {"factor": "facGender", "successes": "contBinom", "vovkSellke": True, "descriptivesTable": True},
        ),
        (
            jct.one_sample_poisson_rate,
            {"inputType": "summarized", "observedOccurrences": 12, "interval": 10.0, "testRate": 1.0},
            {"inputType": "summarized", "observedOccurrences": 12, "interval": 10.0, "testRate": 1.0, "rateCi": True},
        ),
        (
            jct.single_variance,
            {"dependent": ["contNormal"]},
            {"dependent": ["contNormal"], "sdEstimate": True, "varianceCi": True},
        ),
        (
            jct.multiple_variances,
            {
                "inputType": "summarized",
                "summarizedGroups": [
                    {"groupName": "A", "variance": 4.2, "n": 30},
                    {"groupName": "B", "variance": 6.1, "n": 28},
                ],
                "fTest": True,
                "bartlettTest": True,
            },
            {
                "inputType": "summarized",
                "summarizedGroups": [
                    {"groupName": "A", "variance": 4.2, "n": 30},
                    {"groupName": "B", "variance": 6.1, "n": 28},
                ],
                "fTest": True,
                "bartlettTest": True,
                "descriptives": True,
                "varianceCi": True,
            },
        ),
        (
            jct.one_correlation,
            {"firstVariable": "contcor1", "secondVariable": "contcor2", "scatterPlot": False},
            {"firstVariable": "contcor1", "secondVariable": "contcor2", "ci": True, "vovkSellke": True, "scatterPlot": False},
        ),
        (
            jct.multiple_correlations,
            {"variables": ["contcor1", "contcor2"]},
            {"variables": ["contcor1", "contcor2"], "ci": True, "vovkSellke": True, "descriptivesTable": True},
        ),
    ],
)
def test_layer2_warm_cas_cache_hits(
    debug_df: pl.DataFrame, fn: Any, base_opts: dict[str, Any], warm_opts: dict[str, Any], tmp_path: Path
) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    r1 = jt.run(fn, debug_df, base_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "r1")
    assert r1.stats.misses_persisted >= 1
    r2 = jt.run(fn, debug_df, warm_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "r2")
    assert r2.stats.hits >= 1


# ── Layer 3: D11 `_end` Encoding, QML Envelopes, and Full Plot Matrix ────────


def test_layer3_d11_encoded_columns_and_zero_one_factors(
    debug_df: pl.DataFrame, tmp_path: Path
) -> None:
    enc_df = debug_df.rename(
        {
            "contNormal": "Normal Score (μ)",
            "facGender": "Gender Group",
            "contBinom": "Binary 0/1",
            "contcor1": "Corr X₁",
            "contcor2": "Corr Y₂",
        }
    )

    runs = [
        (
            jct.one_sample_tests,
            {
                "dependent": ["Normal Score (μ)"],
                "descriptives": True,
                "descriptivesPlot": True,
                "qqPlot": True,
            },
        ),
        (
            jct.independent_samples_tests,
            {
                "dependent": ["Normal Score (μ)"],
                "group": "Gender Group",
                "descriptives": True,
                "descriptivesPlot": True,
                "raincloudPlot": True,
            },
        ),
        (
            jct.paired_samples_tests,
            {
                "pairs": [["Corr X₁", "Corr Y₂"]],
                "descriptives": True,
                "descriptivesPlot": True,
                "raincloudPlot": True,
            },
        ),
        (
            jct.single_proportion,
            {"variables": ["Binary 0/1"], "descriptivesPlot": True},
        ),
        (
            jct.two_proportions,
            {"factor": "Gender Group", "successes": "Binary 0/1", "descriptivesTable": True, "descriptivesPlot": True},
        ),
        (
            jct.multiple_variances,
            {
                "dependent": ["Normal Score (μ)"],
                "factor": "Gender Group",
                "leveneTest": True,
                "descriptives": True,
                "varEstimatePlot": True,
                "qqPlot": True,
            },
        ),
        (
            jct.one_correlation,
            {"firstVariable": "Corr X₁", "secondVariable": "Corr Y₂", "scatterPlot": True},
        ),
        (
            jct.multiple_correlations,
            {"variables": ["Corr X₁", "Corr Y₂"], "scatterPlot": True, "heatmapPlot": True},
        ),
    ]
    for i, (fn, opts) in enumerate(runs):
        res = jt.run(fn, enc_df, opts, encoded=True, tmp_path=tmp_path / f"d11_{i}")
        jt.assert_valid_document(res.document)
        jt.assert_no_leaked_tokens(res.document)


def test_layer3_qml_envelopes_and_all_plots(
    debug_df: pl.DataFrame, tmp_path: Path
) -> None:
    wrapped = jt.run(
        jct.two_proportions,
        debug_df,
        {
            "factor": {"types": ["nominal"], "value": "facGender"},
            "successes": {"types": ["scale"], "value": "contBinom"},
            "ciLevel": {"types": ["number"], "value": 95},
            "descriptivesPlot": True,
            "descriptivesDisplay": "proportions",
        },
        tmp_path=tmp_path / "qml_wrap",
    )
    jt.assert_valid_document(wrapped.document)

    jt.run(
        jct.one_sample_tests,
        debug_df,
        {
            "dependent": ["contNormal"],
            "descriptivesPlot": True,
            "barPlot": True,
            "raincloudPlot": True,
            "raincloudPlotHorizontal": True,
            "qqPlot": True,
        },
        tmp_path=tmp_path / "plots_os",
    )
    jt.run(
        jct.independent_samples_tests,
        debug_df,
        {
            "dependent": ["contNormal"],
            "group": "facGender",
            "descriptivesPlot": True,
            "barPlot": True,
            "raincloudPlot": True,
            "raincloudPlotHorizontal": True,
            "qqPlot": True,
        },
        tmp_path=tmp_path / "plots_is",
    )
    jt.run(
        jct.paired_samples_tests,
        debug_df,
        {
            "pairs": [["contcor1", "contcor2"]],
            "descriptivesPlot": True,
            "barPlot": True,
            "raincloudPlot": True,
            "differenceRaincloudPlot": True,
            "differenceRaincloudPlotHorizontal": True,
            "qqPlot": True,
        },
        tmp_path=tmp_path / "plots_ps",
    )

    jt.run(
        jct.single_proportion,
        debug_df,
        {"variables": ["contBinom"], "descriptivesPlot": True},
        tmp_path=tmp_path / "plots_sp",
    )
    jt.run(
        jct.two_proportions,
        debug_df,
        {"factor": "facGender", "successes": "contBinom", "descriptivesPlot": True, "descriptivesDisplay": "counts"},
        tmp_path=tmp_path / "plots_tp_cnt",
    )
    jt.run(
        jct.multiple_proportions,
        debug_df,
        {"factor": "facFive", "successes": "contBinom", "descriptivesPlot": True, "descriptivesDisplay": "proportions"},
        tmp_path=tmp_path / "plots_mp",
    )

    jt.run(
        jct.single_variance,
        debug_df,
        {
            "dependent": ["contNormal"],
            "qqPlot": True,
            "boxPlot": True,
            "rainCloudPlot": True,
            "rainCloudHorizontal": True,
            "varEstimatePlot": True,
        },
        tmp_path=tmp_path / "plots_sv",
    )
    jt.run(
        jct.multiple_variances,
        debug_df,
        {
            "dependent": ["contNormal"],
            "factor": "facGender",
            "leveneTest": True,
            "qqPlot": True,
            "boxPlot": True,
            "rainCloudPlot": True,
            "rainCloudHorizontal": True,
            "varEstimatePlot": True,
            "varRatioPlot": True,
        },
        tmp_path=tmp_path / "plots_mv_raw",
    )
    jt.run(
        jct.multiple_variances,
        _empty_df(),
        {
            "inputType": "summarized",
            "summarizedGroups": [
                {"groupName": "A", "variance": 4.2, "n": 30},
                {"groupName": "B", "variance": 6.1, "n": 28},
            ],
            "fTest": True,
            "varEstimatePlot": True,
            "varRatioPlot": True,
        },
        tmp_path=tmp_path / "plots_mv_sum",
    )

    jt.run(
        jct.one_correlation,
        debug_df,
        {
            "firstVariable": "contcor1",
            "secondVariable": "contcor2",
            "scatterPlot": True,
            "scatterPlotDensity": True,
            "scatterPlotRegressionLineCi": True,
        },
        tmp_path=tmp_path / "plots_oc1",
    )
    jt.run(
        jct.one_correlation,
        debug_df,
        {
            "firstVariable": "contcor1",
            "secondVariable": "contcor2",
            "scatterPlot": True,
            "scatterPlotDensity": False,
        },
        tmp_path=tmp_path / "plots_oc2",
    )
    jt.run(
        jct.two_correlations,
        debug_df,
        {
            "samples": "independent",
            "independentVariable1": "contcor1",
            "independentVariable2": "contcor2",
            "groupingVariable": "facGender",
            "scatterPlot": True,
        },
        tmp_path=tmp_path / "plots_tc_ind",
    )
    jt.run(
        jct.two_correlations,
        debug_df,
        {
            "samples": "dependent",
            "dependentType": "overlapping",
            "commonVariable": "contNormal",
            "overlapVariable1": "contcor1",
            "overlapVariable2": "contcor2",
            "scatterPlot": True,
        },
        tmp_path=tmp_path / "plots_tc_ov",
    )
    jt.run(
        jct.two_correlations,
        debug_df,
        {
            "samples": "dependent",
            "dependentType": "nonoverlapping",
            "nonoverlapVariable1": "contcor1",
            "nonoverlapVariable2": "contcor2",
            "nonoverlapVariable3": "contNormal",
            "nonoverlapVariable4": "contGamma",
            "scatterPlot": True,
        },
        tmp_path=tmp_path / "plots_tc_nov",
    )
    jt.run(
        jct.multiple_correlations,
        debug_df,
        {
            "variables": ["contcor1", "contcor2", "contNormal"],
            "scatterPlot": True,
            "scatterPlotDensity": True,
            "scatterPlotStatistic": True,
            "heatmapPlot": True,
            "scatterPlotCi": True,
            "scatterPlotPredictionInterval": True,
        },
        tmp_path=tmp_path / "plots_mc",
    )
    jt.run(
        jct.multiple_correlations,
        debug_df,
        {
            "variables": ["contcor1", "contcor2"],
            "heatmapPlot": True,
        },
        tmp_path=tmp_path / "plots_mc_pos_hm",
    )


# ── Wave 1A Audit Remediation Tests ────────────────────────────────────────────


def test_ct_py_p0_1_and_p1_2_spearman_as89_complete_expansion() -> None:
    """CT-Py-P0-1 & CT-Py-P1-2: Complete 6-term AS 89 expansion prevents negative p clamping and n=37 drift."""
    from jasp_classical_tests._common import vovk_sellke_mpr
    from jasp_classical_tests.correlations import _spearman_p_value

    # Classic corr1_clean_all_methods (n=64, rho=0.5871336996337): p = 5.99917e-7, VS-MPR = 42803.07
    p64 = _spearman_p_value(0.5871336996337, 64, alternative="two-sided", has_ties=False)
    assert p64 > 0.0 and math.isfinite(p64)
    assert math.isclose(p64, 5.99917151557507e-7, rel_tol=1e-7)
    vsmpr = vovk_sellke_mpr(p64)
    assert math.isfinite(vsmpr) and math.isclose(vsmpr, 42803.0696, rel_tol=1e-5)

    # Classic multicorr_missing_listwise_boot (n=37, greater): exact AS 89 match
    p37_pos = _spearman_p_value(0.603366524419156, 37, alternative="greater", has_ties=False)
    assert math.isclose(p37_pos, 5.32359685251248e-5, rel_tol=1e-8)
    p37_neg = _spearman_p_value(-0.193456614509246, 37, alternative="greater", has_ties=False)
    assert math.isclose(p37_neg, 0.875155342594603, rel_tol=1e-10)


def test_ct_shared_p0_2_bonett_2grp_small_n_bracket_and_no_silent_zero(tmp_path: Path) -> None:
    """CT-Shared-P0-2: 2-group Bonett ELTR clamps bracket below min(n1, n2) and never fakes p = 0."""
    import numpy as np
    from jasp_classical_tests.variances import _bonett_test

    rng = np.random.default_rng(2026)
    g1 = rng.normal(loc=0.0, scale=2.4, size=16)  # n1 = 16 <= 20 (previously crashed brentq [-20, 20]!)
    g2 = rng.normal(loc=0.0, scale=3.1, size=30)
    res_b = _bonett_test([g1, g2], "y")
    assert res_b["error"] is None
    assert res_b["stat"] > 0.0
    assert 0.01 < res_b["p"] < 1.0, f"Expected non-zero Bonett p for n1=16, got {res_b['p']}"

    # Also test exact small-n symmetric case (n1=10, n2=10) and very small n1=5, n2=12 (both variance orders)
    res_eq = _bonett_test([g1[:10], g2[:10]], "y")
    assert res_eq["error"] is None and 0.0 < res_eq["p"] <= 1.0
    res_sm1 = _bonett_test([g1[:5], g2[:12]], "y")
    res_sm2 = _bonett_test([g2[:12], g1[:5]], "y")
    assert res_sm1["error"] is None and res_sm2["error"] is None
    assert math.isclose(res_sm1["p"], res_sm2["p"], rel_tol=1e-9)

    # End-to-end multipleVariances check with n1=16, n2=30
    df_mv = pl.DataFrame(
        {"y": g1.tolist() + g2.tolist(), "arm": ["Tight"] * 16 + ["Wide"] * 30}
    )
    res_mv = jt.run(
        jct.multiple_variances,
        df_mv,
        {"inputType": "rawData", "dependent": ["y"], "factor": "arm", "bonettTest": True, "fTest": False},
        tmp_path=tmp_path / "bonett_n16",
    )
    row_b = next(r for r in res_mv.table("outputTable").rows if "Bonett" in str(r.get("test", "")))
    assert row_b["p"] > 0.01


def test_ct_py_p1_1_multiple_correlations_vovk_sellke_and_dedup_sig_footnotes(
    debug_df: pl.DataFrame, tmp_path: Path
) -> None:
    """CT-Py-P1-1: multipleCorrelations emits Vovk-Sellke footnote and single shared sig legend."""
    res = jt.run(
        jct.multiple_correlations,
        debug_df,
        {
            "variables": ["contcor1", "contcor2", "contNormal", "contGamma"],
            "pearson": True,
            "spearman": True,
            "kendallsTauB": True,
            "pairwiseDisplay": False,
            "significanceFlagged": True,
            "vovkSellke": True,
        },
        tmp_path=tmp_path / "mc_fn_dedup",
    )
    fn_texts = _footnote_texts(res.table("mainTable"))
    assert any("Vovk-Sellke" in t for t in fn_texts), f"Missing Vovk-Sellke footnote in {fn_texts}"
    sig_legends = [t for t in fn_texts if "* p < .05, ** p < .01, *** p < .001" in t]
    assert len(sig_legends) == 1
    assert not any(t in ("* p < .05", "** p < .01", "*** p < .001") for t in fn_texts)


def test_ct_py_p2_wilcoxon_pratt_z_spurious_mw_footnote_and_none_cells(tmp_path: Path) -> None:
    """CT-Py-P2-1/2/3: Zero-dropped Wilcoxon z_stat, no spurious >requested MW footnote, None instead of 'NaN'."""
    import numpy as np
    from jasp_classical_tests._common import wilcoxon_one_sample_test

    # 1. Standard Wilcoxon (exact zeros dropped): symmetric nonzero diffs + zeros => W = nd*(nd+1)/4 => r_rb == 0, z == 0
    d_sym = np.array([0.0, 0.0, 0.0, 0.0, -3.0, -1.0, 1.0, 3.0])
    wres = wilcoxon_one_sample_test(d_sym, compute_ci=False)
    assert wres["v_stat"] == 5.0
    assert math.isclose(wres["r_rb"], 0.0, abs_tol=1e-12)
    assert math.isclose(wres["z_stat"], 0.0, abs_tol=1e-12)

    # 2. Independent Mann-Whitney: when achieved conf > requested (e.g. 95.1% > 95%), no "Sample size too small" footnote
    rng = np.random.default_rng(11)
    df_mw = pl.DataFrame(
        {
            "y": rng.normal(0.0, 1.0, size=32).tolist() + rng.normal(0.8, 1.0, size=32).tolist(),
            "g": ["Control"] * 32 + ["Treatment"] * 32,
        }
    )
    res_ind = jt.run(
        jct.independent_samples_tests,
        df_mw,
        {
            "dependent": ["y"],
            "group": "g",
            "student": True,
            "mannWhitneyU": True,
            "meanDifference": True,
            "meanDifferenceCi": True,
            "meanDifferenceCiLevel": 0.95,
        },
        tmp_path=tmp_path / "ind_mw_fn",
    )
    ind_tbl = res_ind.table("ttest_main")
    assert not any("Sample size too small" in t for t in _footnote_texts(ind_tbl))
    mw_row = _find_row(ind_tbl.rows or [], test="Mann-Whitney")
    assert mw_row["se_diff"] is None

    # 3. One Sample T-Test omits extra SE Difference col & One Correlation Spearman CI emits None, not 'NaN'
    res_os = jt.run(
        jct.one_sample_tests,
        pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}),
        {"dependent": ["x"], "student": True, "wilcoxon": True, "meanDifference": True},
        tmp_path=tmp_path / "os_none",
    )
    assert "se_diff" not in [c.key for c in res_os.table("ttest_main").columns]

    res_oc = jt.run(
        jct.one_correlation,
        pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]}),
        {"firstVariable": "x", "secondVariable": "y", "pearson": True, "spearman": True, "ci": True},
        tmp_path=tmp_path / "oc_none",
    )
    sp_row = _find_row(res_oc.table("outputTable").rows or [], test="Spearman's rho")
    assert sp_row["lowerCi"] is None and sp_row["upperCi"] is None


def test_paired_and_one_sample_wilcoxon_drops_exact_zeros_with_ties(tmp_path: Path) -> None:
    """Regression for `paired_tricky_ties_less`: exact zeros dropped before ranking (W=619, not Pratt W=991)."""
    # Exact differences from `classical_tricky_names.arrow` (`Pre-Test μ - Post-Test μ`, N=48 < 50, 12 zeros, nd=36)
    diffs_48 = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.5, -1.0, 0.0, 5.0, 2.0, 1.5,
        1.0, 2.5, 1.5, 2.5, 3.5, 1.5, 1.0, 2.0, 4.5, 1.5, 2.5, -0.5,
        2.0, 2.5, 2.0, 2.5, 3.5, 0.0, 0.5, 2.5, 1.0, 1.0, 0.0, 3.5,
        0.0, 0.5, 0.0, 0.5, 2.0, -2.0, 2.5, 4.0, 3.5, 1.5, 0.0, -0.5,
    ]
    post = [18.0 + 0.1 * i for i in range(len(diffs_48))]
    pre = [p + d for p, d in zip(post, diffs_48)]
    df_48 = pl.DataFrame({"Pre-Test μ": pre, "Post-Test μ": post})

    res_p = jt.run(
        jct.paired_samples_tests,
        df_48,
        {
            "pairs": [["Pre-Test μ", "Post-Test μ"]],
            "student": True,
            "wilcoxon": True,
            "alternative": "less",
            "meanDifference": True,
            "meanDifferenceCi": True,
            "meanDifferenceCiLevel": 0.9,
            "effectSize": True,
            "effectSizeCi": True,
            "effectSizeCiLevel": 0.9,
        },
        tmp_path=tmp_path / "paired_ties_48",
    )
    w_row = _find_row(res_p.table("ttest_main").rows or [], test="Wilcoxon")
    # Exact parity with R `stats::wilcox.test(x[nz], y[nz], paired = TRUE, alternative = "less", conf.int = TRUE, conf.level = 0.9)`
    # and `jaspClassicalTestsNg` (standard Wilcoxon zero-handling, nd = 36, maxw = 666).
    assert w_row["stat"] == 619.0
    assert math.isclose(w_row["z"], 4.49322442997308, rel_tol=1e-12)
    assert math.isclose(w_row["p"], 0.999999738414772, rel_tol=1e-12)
    assert math.isclose(w_row["location"], 1.75, rel_tol=1e-12)
    assert w_row["ci_lo"] == "-Inf"
    assert math.isclose(w_row["ci_hi"], 2.0, rel_tol=1e-12)
    assert math.isclose(w_row["effect_size"], 0.858858858858859, rel_tol=1e-12)
    assert abs(w_row["effect_size"]) <= 1.0
    assert math.isclose(w_row["se_effect"], 0.188850924888109, rel_tol=1e-12)
    assert w_row["es_ci_lo"] == "-Inf"
    assert math.isclose(w_row["es_ci_hi"], 0.911096664143933, rel_tol=1e-12)

    # Zero-invariance across the N = 50 boundary: adding 4 more exact zeros (N = 52 >= 50, nd = 36 still)
    # must produce bit-for-bit identical Wilcoxon results (no N = 50 Pratt/Wilcoxon jump).
    df_52 = pl.DataFrame(
        {
            "Pre-Test μ": pre + [20.0, 21.0, 22.0, 23.0],
            "Post-Test μ": post + [20.0, 21.0, 22.0, 23.0],
        }
    )
    res_52 = jt.run(
        jct.paired_samples_tests,
        df_52,
        {
            "pairs": [["Pre-Test μ", "Post-Test μ"]],
            "student": False,
            "wilcoxon": True,
            "alternative": "less",
            "meanDifference": True,
            "meanDifferenceCi": True,
            "meanDifferenceCiLevel": 0.9,
            "effectSize": True,
            "effectSizeCi": True,
            "effectSizeCiLevel": 0.9,
        },
        tmp_path=tmp_path / "paired_ties_52",
    )
    w_row_52 = res_52.table("ttest_main").rows[0]
    for k in ("stat", "z", "p", "location", "ci_hi", "effect_size", "se_effect", "es_ci_hi"):
        assert math.isclose(w_row_52[k], w_row[k], rel_tol=1e-12), f"Mismatch on {k}: {w_row_52[k]} vs {w_row[k]}"

    # One-sample Wilcoxon on the exact same differences shifted by testValue = 10.0 matches identically
    res_os = jt.run(
        jct.one_sample_tests,
        pl.DataFrame({"x": [10.0 + d for d in diffs_48]}),
        {
            "dependent": ["x"],
            "testValue": 10.0,
            "student": False,
            "wilcoxon": True,
            "alternative": "less",
            "meanDifference": True,
            "meanDifferenceCi": True,
            "meanDifferenceCiLevel": 0.9,
            "effectSize": True,
            "effectSizeCi": True,
            "effectSizeCiLevel": 0.9,
        },
        tmp_path=tmp_path / "onesamp_ties_48",
    )
    os_row = res_os.table("ttest_main").rows[0]
    for k in ("stat", "p", "location", "ci_hi", "effect_size", "se_effect", "es_ci_hi"):
        assert math.isclose(os_row[k], w_row[k], rel_tol=1e-12), f"One-sample mismatch on {k}"


def test_wave6_grouped_scatter_marginals_and_boxplot_y_padding(tmp_path: Path) -> None:
    """Wave 6 regressions: unstacked grouped marginal densities, outer legend, padded boxplot y-domain."""
    import numpy as np

    rng = np.random.default_rng(42)
    n_g = 24
    grp_enum = pl.Enum(["Zebra", "Alpha"])
    df_cor = pl.DataFrame(
        {
            "Response (ms)": np.concatenate(
                [rng.normal(250, 25, n_g), rng.normal(230, 30, n_g)]
            ),
            "Covariate #1 [α/β]": np.concatenate(
                [rng.normal(5.0, 0.8, n_g), rng.normal(4.8, 0.9, n_g)]
            ),
            "Group (Z→A)": pl.Series(
                ["Zebra"] * n_g + ["Alpha"] * n_g, dtype=grp_enum
            ),
        }
    )
    res_cor = jt.run(
        jct.two_correlations,
        df_cor,
        {
            "samples": "independent",
            "independentVariable1": "Response (ms)",
            "independentVariable2": "Covariate #1 [α/β]",
            "groupingVariable": "Group (Z→A)",
            "scatterPlot": True,
            "scatterPlotDensity": True,
            "scatterPlotRegressionLine": True,
            "scatterPlotRegressionLineCi": True,
        },
        tmp_path=tmp_path / "wave6_corr2",
    )
    jt.assert_no_leaked_tokens(res_cor.document, check_ids=True)
    spec = res_cor.plot("scatterPlots/scatterPlot1").spec
    assert "vconcat" in spec and len(spec["vconcat"]) == 2
    top_view, body_view = spec["vconcat"]
    right_view = body_view["hconcat"][1]

    # Top and right marginal density mark_area must disable stacking (`stack: null`)
    top_area = next(l for l in top_view["layer"] if l["mark"]["type"] == "area")
    right_area = next(l for l in right_view["layer"] if l["mark"]["type"] == "area")
    assert "stack" in top_area["encoding"]["y"] and top_area["encoding"]["y"]["stack"] is None
    assert "stack" in right_area["encoding"]["x"] and right_area["encoding"]["x"]["stack"] is None
    assert top_area["encoding"]["color"]["sort"] == ["Zebra", "Alpha"]

    # Shared color legend hoisted to outer vconcat (not wedged inside hconcat)
    assert spec["resolve"]["legend"]["color"] == "shared"
    assert spec["resolve"]["scale"]["color"] == "shared"
    assert body_view.get("resolve", {}).get("legend", {}).get("color") != "independent"

    # Boxplot y-domain must pad beyond top outlier (e.g. y=42) so outlier marker is unclipped
    df_box = pl.DataFrame(
        {
            "skew_y": [16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 26.5]
            + [21.5, 22.5, 24.0, 26.0, 28.0, 32.0, 42.0],
            "arm": pl.Series(["Tight"] * 7 + ["Wide"] * 7, dtype=pl.Enum(["Tight", "Wide"])),
        }
    )
    res_box = jt.run(
        jct.multiple_variances,
        df_box,
        {
            "inputType": "rawData",
            "dependent": ["skew_y"],
            "factor": "arm",
            "leveneTest": True,
            "boxPlot": True,
        },
        tmp_path=tmp_path / "wave6_box",
    )
    box_spec = res_box.plot("summaryPlots/boxPlot_skew_y").spec
    y_scale = box_spec["layer"][0]["encoding"]["y"]["scale"]
    assert "domain" in y_scale
    assert y_scale["domain"][0] < 16.5
    assert y_scale["domain"][1] > 42.0
    assert y_scale.get("nice") is True


def test_wave7_classical_tests_plot_fixes(tmp_path: Path) -> None:
    """Wave 7 P1 fixes: paired Mean y-axis, partial residuals matrix, square heatmap, PI y-domain."""
    import numpy as np

    rng = np.random.default_rng(707)
    n = 48
    z = rng.normal(0.0, 1.0, size=n)
    df = pl.DataFrame(
        {
            "pre": rng.normal(50.0, 3.0, size=n),
            "post": rng.normal(53.0, 3.0, size=n),
            "x1": 0.9 * z + rng.normal(0.0, 0.8, size=n),
            "x2": -0.7 * z + rng.normal(0.0, 0.8, size=n),
            "x3": 0.5 * z + rng.normal(0.0, 0.8, size=n),
            "z_ctrl": z,
        }
    )

    # 1. Paired bar & descriptives plots use 'Mean (95% CI)' y-axis title
    res_p = jt.run(
        jct.paired_samples_tests,
        df,
        {"pairs": [["pre", "post"]], "student": True, "barPlot": True, "descriptivesPlot": True},
        tmp_path=tmp_path / "w7_paired",
    )
    bar_spec = res_p.plot("plots/bar_pre_post").spec
    desc_spec = res_p.plot("plots/descriptives_pre_post").spec
    assert bar_spec["layer"][0]["encoding"]["y"]["title"] == "Mean (95% CI)"
    assert any(l["encoding"]["y"].get("title") == "Mean (95% CI)" for l in desc_spec["layer"])

    # 2. Partial correlation matrix grid uses residuals + '(Residuals)' labels; heatmap is 1:1 square
    res_mc = jt.run(
        jct.multiple_correlations,
        df,
        {
            "variables": ["x1", "x2", "x3"],
            "partialOutVariables": ["z_ctrl"],
            "pearson": True,
            "kendallsTauB": True,
            "pairwiseDisplay": False,
            "scatterPlot": True,
            "scatterPlotDensity": True,
            "heatmapPlot": True,
        },
        tmp_path=tmp_path / "w7_mc_mat",
    )
    mat_spec = res_mc.plot("scatterPlot").spec
    x_titles = [c["layer"][0]["encoding"]["x"]["title"] for c in mat_spec["vconcat"][2]["hconcat"]]
    assert x_titles == ["x1 (Residuals)", "x2 (Residuals)", "x3 (Residuals)"]
    hm_spec = res_mc.plot("heatmap_kendall").spec
    assert hm_spec["width"] == hm_spec["height"]

    # 3. Pairwise scatter with prediction interval pads y-domain beyond upper & lower PI lines
    res_pi = jt.run(
        jct.multiple_correlations,
        df,
        {
            "variables": ["x1", "x2"],
            "pearson": True,
            "pairwiseDisplay": True,
            "scatterPlot": True,
            "scatterPlotStatistic": True,
            "scatterPlotCi": True,
            "scatterPlotPredictionInterval": True,
            "scatterPlotPredictionIntervalLevel": 0.9,
        },
        tmp_path=tmp_path / "w7_mc_pi",
    )
    pi_spec = res_pi.plot("scatterPlot").spec
    main_layers = pi_spec["vconcat"][1]["layer"]
    y_sc = main_layers[0]["encoding"]["y"]["scale"]
    assert y_sc.get("nice") is True
    # Upper PI line (dashed strokeDash) max y must stay strictly inside y_sc domain
    dashed_layers = [l for l in main_layers if l.get("mark", {}).get("strokeDash")]
    assert len(dashed_layers) == 2
    pi_ys = [r["y"] for l in dashed_layers for r in pi_spec["datasets"][l["data"]["name"]]]
    assert y_sc["domain"][0] < min(pi_ys)
    assert y_sc["domain"][1] > max(pi_ys)


def test_wave8_multiple_variances_boxplot_split_whiskers_and_full_median(tmp_path: Path) -> None:
    """Wave 8 P1: multipleVariances boxplot uses split lower/upper whiskers and full-width median."""
    df_box = pl.DataFrame(
        {
            "skew_y": [
                16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 26.5,
                21.5, 22.5, 24.0, 26.0, 28.0, 32.0, 42.0,
            ],
            "arm": pl.Series(
                "arm",
                ["Tight"] * 7 + ["Wide"] * 7,
                dtype=pl.Enum(["Tight", "Wide"]),
            ),
        }
    )
    res = jt.run(
        jct.multiple_variances,
        df_box,
        {
            "inputType": "rawData",
            "dependent": ["skew_y"],
            "factor": "arm",
            "leveneTest": True,
            "boxPlot": True,
        },
        tmp_path=tmp_path / "w8_box",
    )
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
    spec = res.plot("summaryPlots/boxPlot_skew_y").spec
    layers = spec["layer"]

    # Whiskers must be split into [w_lo, q1] and [q3, w_hi] — never a single [w_lo, w_hi] rule bleeding through the box
    rule_layers = [l for l in layers if (l.get("mark") or {}).get("type") == "rule"]
    y_pairs = [(l["encoding"]["y"]["field"], (l["encoding"].get("y2") or {}).get("field")) for l in rule_layers]
    assert ("w_lo", "q1") in y_pairs
    assert ("q3", "w_hi") in y_pairs
    assert ("w_lo", "w_hi") not in y_pairs

    # Median line spans full box width [pos_lo, pos_hi] matching the rect box
    box_layer = next(l for l in layers if (l.get("mark") or {}).get("type") == "rect")
    med_layer = next(l for l in rule_layers if l["encoding"]["y"]["field"] == "median")
    assert box_layer["encoding"]["x"]["field"] == "pos_lo"
    assert box_layer["encoding"]["x2"]["field"] == "pos_hi"
    assert med_layer["encoding"]["x"]["field"] == "pos_lo"
    assert med_layer["encoding"]["x2"]["field"] == "pos_hi"

    # Horizontal group labels (labelAngle == 0) and filled circle outliers
    assert layers[0]["encoding"]["x"]["axis"]["labelAngle"] == 0
    assert any((l.get("mark") or {}).get("type") == "circle" for l in layers)

