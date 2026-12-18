# jasp-classical-tests

Classical Tests module for NEO JASP (Means, Proportions, Poisson Rates, Variances, and Correlations).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs).

## Analyses Included
- `oneSampleTests`
- `independentSamplesTests`
- `pairedSamplesTests`
- `singleProportion`
- `twoProportions`
- `multipleProportions`
- `oneSamplePoissonRate`
- `twoSamplePoissonRate`
- `singleVariance`
- `multipleVariances`
- `oneCorrelation`
- `twoCorrelations`
- `multipleCorrelations`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-classical-tests.git

# Run module test suite
pytest tests
```
