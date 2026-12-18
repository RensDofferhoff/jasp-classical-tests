"""NEO JASP Python Classical Tests module (`jaspClassicalTestsNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .correlations import (
    MultipleCorrelationsOptions,
    OneCorrelationOptions,
    TwoCorrelationsOptions,
    multiple_correlations,
    one_correlation,
    two_correlations,
)
from .means import (
    IndependentSamplesTestsOptions,
    OneSampleTestsOptions,
    PairedSamplesTestsOptions,
    independent_samples_tests,
    one_sample_tests,
    paired_samples_tests,
)
from .poisson_rates import (
    OneSamplePoissonRateOptions,
    TwoSamplePoissonRateOptions,
    one_sample_poisson_rate,
    two_sample_poisson_rate,
)
from .proportions import (
    MultipleProportionsOptions,
    SingleProportionOptions,
    TwoProportionsOptions,
    multiple_proportions,
    single_proportion,
    two_proportions,
)
from .variances import (
    MultipleVariancesOptions,
    SingleVarianceOptions,
    multiple_variances,
    single_variance,
)

_UI_DIR = Path(str(files("jasp_classical_tests") / "jaspClassicalTestsNeo"))

MODULE = jasp.JaspModule(
    name="jaspClassicalTestsNeo",
    version="0.1.0",
    analyses={
        "oneSampleTests": one_sample_tests,
        "independentSamplesTests": independent_samples_tests,
        "pairedSamplesTests": paired_samples_tests,
        "singleProportion": single_proportion,
        "twoProportions": two_proportions,
        "multipleProportions": multiple_proportions,
        "oneSamplePoissonRate": one_sample_poisson_rate,
        "twoSamplePoissonRate": two_sample_poisson_rate,
        "singleVariance": single_variance,
        "multipleVariances": multiple_variances,
        "oneCorrelation": one_correlation,
        "twoCorrelations": two_correlations,
        "multipleCorrelations": multiple_correlations,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "IndependentSamplesTestsOptions",
    "MultipleCorrelationsOptions",
    "MultipleProportionsOptions",
    "MultipleVariancesOptions",
    "OneCorrelationOptions",
    "OneSamplePoissonRateOptions",
    "OneSampleTestsOptions",
    "PairedSamplesTestsOptions",
    "SingleProportionOptions",
    "SingleVarianceOptions",
    "TwoCorrelationsOptions",
    "TwoProportionsOptions",
    "TwoSamplePoissonRateOptions",
    "independent_samples_tests",
    "multiple_correlations",
    "multiple_proportions",
    "multiple_variances",
    "one_correlation",
    "one_sample_poisson_rate",
    "one_sample_tests",
    "paired_samples_tests",
    "single_proportion",
    "single_variance",
    "two_correlations",
    "two_proportions",
    "two_sample_poisson_rate",
]
