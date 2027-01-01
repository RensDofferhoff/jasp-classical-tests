# Methods Card: Classical Hypothesis Tests (`jasp-classical-tests`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, statistical models, test statistics, confidence intervals, assumption checks, tables, and Vega-Lite v6 plots across all 13 analyses in `jasp-classical-tests` (`means.py`, `proportions.py`, `variances.py`, `correlations.py`, `poisson_rates.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)).

- **Analysis ID(s):** `oneSampleTests`, `independentSamplesTests`, `pairedSamplesTests`, `singleProportion`, `twoProportions`, `multipleProportions`, `singleVariance`, `multipleVariances`, `oneCorrelation`, `twoCorrelations`, `multipleCorrelations`, `oneSamplePoissonRate`, `twoSamplePoissonRate`
- **Source:** `python/modules/jasp-classical-tests/src/jasp_classical_tests/{means,proportions,variances,correlations,poisson_rates,_common}.py`
- **Core `jasp-stats` Engines:** `safe_mean_and_std`, `safe_std`, `safe_var`, `safe_cov_pair`, `t_ci`, `z_ci`, `vovk_sellke_mpr`, `hedges_j`, `cohen_d_se_approx`, `noncentral_t_ci_for_d`, `rank_biserial_se_and_ci`, `wilcoxon_signed_rank_test`, `mann_whitney_u_test`, `hodges_lehmann_one_sample`, `hodges_lehmann_two_sample`, `levene_test`, `shapiro_wilk_safe`, `multivariate_shapiro`, `royston_test`, `energy_normality_test`, `safe_corrcoef_pair`, `safe_corrcoef_matrix`, `spearman_p_value`, `correlation_ci`, `partial_corr_one`, `residualize_pair`, `bca_ci_from_samples` — linked to [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)
- **Reference R Implementation:** `jaspClassicalTests` (and corresponding `jaspTTests`, `jaspFrequencies`, `jaspRegression` routines), R `stats` (`t.test`, `wilcox.test`, `binom.test`, `prop.test`, `fisher.test`, `var.test`, `bartlett.test`, `cor.test`, `poisson.test`, `shapiro.test`), `car` (`leveneTest`), `DescTools` (`VarTest`), `boot` (`boot`, `boot.ci`), `cocor` (`cocor.indep.groups`, `cocor.dep.groups.overlap`, `cocor.dep.groups.nonoverlap`), `ppcor`, `mvShapiroTest`, `MVN`, `energy`

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Means Tests (`means.py`: `oneSampleTests`, `independentSamplesTests`, `pairedSamplesTests`)

#### `oneSampleTests`
Tests each continuous variable $x_1, \dots, x_n$ ($n \ge 2$, $s > 0$) against hypothesized value $\mu_0$ (`test_value`):
- **Student $t$:** $t = (\bar{x} - \mu_0) / (s / \sqrt{n}) \sim t_{n - 1}$, symmetric/one-sided Student $t$ CI (`t_ci`), Cohen's $d = (\bar{x} - \mu_0) / s$, $\mathrm{SE}_d = \sqrt{n^{-1} + d^2 / (2n)}$, and exact noncentral $t$ CI (`noncentral_t_ci_for_d`, scale factor $n^{-1/2}$).
- **$Z$ test (known $\sigma_0 =$ `z_test_sd`):** $Z = (\bar{x} - \mu_0) / (\sigma_0 / \sqrt{n}) \sim \mathcal{N}(0, 1)$, normal CI (`z_ci`), $d = (\bar{x} - \mu_0) / \sigma_0$, $\mathrm{SE}_d = \sqrt{n^{-1} + d^2/(2n)}$, and normal CI $d \pm z_{\mathrm{crit}} / \sqrt{n}$.
- **Wilcoxon signed-rank:** Drops exact zero differences ($d_{\mathrm{nz}} = \lbrace d_i \neq 0 \rbrace$, size $n_d$) prior to ranking (standard Wilcoxon zero-handling matching `jaspClassicalTestsNg` and Classic JASP's $n_d(n_d+1)/2$ rank-biserial denominator across all $n$) and delegates to `wilcoxon_signed_rank_test(d_nz, exact_ties=True)` (sum of positive midranks $W$, exact conditional DP $p$ for $n_d < 50$ or continuity-corrected asymptotic $p$ for $n_d \ge 50$, unadjusted Classic $z = (W - \frac{1}{4}n_d(n_d+1))/\sqrt{\frac{1}{24}n_d(n_d+1)(2n_d+1)}$, Hodges–Lehmann pseudomedian and exact/normal CI on $d_{\mathrm{nz}}$, rank-biserial correlation $r_{\mathrm{rb}} = 2W / (\frac{1}{2}n_d(n_d+1)) - 1$, Fisher $z$ CI via `rank_biserial_se_and_ci`, and reported $\mathrm{SE} = \tanh(\mathrm{SE}_z)$).

#### `independentSamplesTests`
Splits each dependent variable across exact 2 factor levels ($n_1, n_2 \ge 2$, $s_1, s_2 > 0$, difference $\bar{x}_1 - \bar{x}_2$):
- **Welch $t$ (default) & Student $t$:** Scale-invariant `scipy.stats.ttest_ind_from_stats` with pooled variance $s_p^2 = \frac{(n_1 - 1)s_1^2 + (n_2 - 1)s_2^2}{n_1 + n_2 - 2}$ ($\mathrm{df} = n_1 + n_2 - 2$) for Student and Welch–Satterthwaite $\mathrm{df}$ for Welch:
```math
\mathrm{df}_{\mathrm{Welch}} = \frac{(s_1^2 / n_1 + s_2^2 / n_2)^2}{\dfrac{(s_1^2 / n_1)^2}{n_1 - 1} + \dfrac{(s_2^2 / n_2)^2}{n_2 - 1}}.
```
- **Standardized effect sizes (`_compute_indep_effect_size`):** Denominator $s_{\mathrm{denom}}$ equals $s_p$ (Student), $\sqrt{(s_1^2 + s_2^2) / 2}$ (Welch), or $s_2$ (Glass's $\Delta$, $\mathrm{df} = n_2 - 1$); Hedges' $g = d \cdot J(n_1 + n_2 - 2)$ via exact log-gamma `hedges_j`. CIs solve exact noncentral $t$ bounds (`noncentral_t_ci_for_d`, scale $\sqrt{n_1^{-1} + n_2^{-1}}$).
- **Mann–Whitney $U$:** Delegates to `mann_whitney_u_test(x, y, exact_ties=True)` matching R 4.x `stats::wilcox.test` (statistic $W$, Hodges–Lehmann location shift & CI, rank-biserial $r_{\mathrm{rb}}$ with Fisher $z$ CI and $\mathrm{SE} = \tanh(\mathrm{SE}_z)$).
- **Assumptions:** Pooled within-group residual Shapiro–Wilk test (`[x - mean(x), y - mean(y)]`) and Levene (mean-centered) or Brown–Forsythe (median-centered, default) equality-of-variances test (`levene_test`).

#### `pairedSamplesTests`
Evaluates complete pairs $(x_i, y_i)$ via differences $d_i = x_i - y_i$ ($n \ge 2$, $s_d > 0$):
- **Student paired $t$:** $t = \bar{d} / (s_d / \sqrt{n}) \sim t_{n - 1}$. Effect size is $d_z = \bar{d} / s_d$ or Dunlap et al. (1996) correlation-corrected $d_{\mathrm{rm}} = t \sqrt{2(1 - r_{xy}) / n}$ when `effect_size_correction = True`, with $\mathrm{SE}_d = \sqrt{(n^{-1} + d^2 / (2n)) \cdot 2(1 - r_{xy})}$ and noncentral $t$ CI (scale $n^{-1/2}$).
- **Wilcoxon signed-rank:** Exact/asymptotic Wilcoxon test on $d_i$ reporting $W$, $z$, $p$, Hodges–Lehmann pseudomedian, and rank-biserial $r_{\mathrm{rb}}$.
- **Within-subject plot SEs:** Descriptives and bar plots use Morey (2008) normalized standard errors $\mathrm{SE}_{\mathrm{Morey}} = \sqrt{2} s_{\mathrm{norm}} / \sqrt{n}$. Normality checks test $d_i$ via Shapiro–Wilk.

### 1.2 Proportions Tests (`proportions.py`: `singleProportion`, `twoProportions`, `multipleProportions`)
- **`singleProportion`:** Exact binomial test (`scipy.stats.binomtest`) and exact Clopper–Pearson Beta-quantile CIs per observed level of each variable against formula-parsed $\theta_0$ (`test_value`), with optional non-negative integer `counts` column and Vovk–Sellke MPR.
- **`twoProportions` ($k = 2$ groups) & `multipleProportions` ($k \ge 2$ groups):** `_aggregate_proportions_data` accepts either aggregated `(factor, successes, sample_size)` rows or individual binary `(factor, successes)` rows (coding the second sorted level of `successes` as success).
  - **Chi-square / score homogeneity test (`_prop_test_step`):** Matches R `stats::prop.test` with pooled $\hat{p} = (\sum x_j) / (\sum n_j)$ and expected cells $E_{j1} = n_j \hat{p}$, $E_{j2} = n_j(1 - \hat{p})$:
```math
\chi^2 = \sum_{j=1}^k \sum_{c=1}^2 \frac{\bigl(|O_{jc} - E_{jc}| - y_{\mathrm{cc}}\bigr)^2}{E_{jc}} \sim \chi^2_{k - 1},
```
    where $y_{\mathrm{cc}} = \min(0.5, |p_1 - p_2| / (n_1^{-1} + n_2^{-1}))$ if $k = 2$ and `continuity_correction = True`, else $0$. For one-sided `twoProportions`, $z = \mathrm{sign}(p_1 - p_2)\sqrt{\chi^2}$ gives normal tail $p$.
  - **Fisher's exact test (`twoProportions`):** `scipy.stats.fisher_exact` $p$ value and conditional MLE odds ratio + exact CI via `scipy.stats.contingency.odds_ratio(..., kind="conditional")`.
  - **Two-proportion effect sizes & CIs (`twoProportions`):** Difference $\hat{p}_1 - \hat{p}_2$ with Wald (+ optional Yates) two-sided CI clamped to $[-1, 1]$; Relative Risk $\hat{p}_1 / \hat{p}_2$ with Katz log-normal CI $\exp(\ln\widehat{\mathrm{RR}} \pm z\sqrt{(1-\hat{p}_1)/x_1 + (1-\hat{p}_2)/x_2})$; Odds Ratio $\frac{x_1(n_2-x_2)}{x_2(n_1-x_1)}$ with Woolf log-normal CI $\exp(\ln\widehat{\mathrm{OR}} \pm z\sqrt{x_1^{-1} + (n_1-x_1)^{-1} + x_2^{-1} + (n_2-x_2)^{-1}})$. Per-group descriptives CIs (when displaying proportions) use two-sided Clopper–Pearson intervals.

### 1.3 Variance Tests (`variances.py`: `singleVariance`, `multipleVariances`)
- **`singleVariance` (raw or summarized data):** Tests $H_0: \sigma^2 = \sigma_0^2$ via $\chi^2 = (n - 1) s^2 / \sigma_0^2 \sim \chi^2_{n - 1}$. Two-sided $p$ values use exact minimum-likelihood equal-density tail matching (`_two_sided_pvalue_sv`, solving $(\frac{\mathrm{df}}{2} - 1)(u - \ln\chi^2) - \frac{e^u - \chi^2}{2} = 0$ via `brentq` for $\mathrm{df} > 2$, matching `DescTools::VarTest`).
- **Variance & SD Confidence Intervals (shared by `singleVariance` and `multipleVariances`; SD bounds take $\sqrt{\max(L, 0)}$):**
  1. **Chi-square (`chiSquare`):** Exact $[(n - 1)s^2 / \chi^2_{1 - \alpha/2, n - 1}, (n - 1)s^2 / \chi^2_{\alpha/2, n - 1}]$ (and one-sided analogs).
  2. **Bonett (`bonett`, raw data, $n \ge 4$):** With $c = n / (n - z)$ and trimmed-mean kurtosis $\hat{\gamma}_4 = n \sum (x_i - \bar{x}_{\mathrm{trim}})^4 / (\sum (x_i - \bar{x})^2)^2$ (trim proportion $(2\sqrt{n - 4})^{-1}$, median at $n = 4$):
```math
\mathrm{SE}_{\mathrm{Bonett}} = c \sqrt{\frac{\hat{\gamma}_4 - (n - 3)/n}{n - 1}},
\qquad
\mathrm{CI} = \exp\bigl(\ln(c s^2) \pm z\,\mathrm{SE}_{\mathrm{Bonett}}\bigr).
```
  3. **BCa Bootstrap (`bootstrap`, raw data, $n \ge 3$):** Resamples $R$ replicates (`seed = opts.seed` if `set_seed` else `1`), estimates empirical influence via linear regression on resample counts when $R \ge n$ (matching `boot::empinf(..., type="reg")`) or exact closed-form LOO variance jackknife otherwise, and calls `bca_ci_from_samples`.
- **`multipleVariances` (raw or summarized data):**
  - **Levene's test (`levene_test`, default, raw data):** Median-centered Brown–Forsythe $F$ test (`jasp_stats.levene_test(..., center="median")`).
  - **$F$ test (`f_test`, $k = 2$ groups):** $F = s_1^2 / s_2^2$, two-sided $p = 2\min(F_{\mathrm{cdf}}, F_{\mathrm{sf}})$.
  - **Bartlett's test (`bartlett_test`, $k \ge 2$):**
```math
B = \frac{N_{\mathrm{df}} \ln s_p^2 - \sum_{j=1}^k \mathrm{df}_j \ln s_j^2}{1 + \dfrac{1}{3(k - 1)}\left(\sum_{j=1}^k \dfrac{1}{\mathrm{df}_j} - \dfrac{1}{N_{\mathrm{df}}}\right)} \sim \chi^2_{k - 1}.
```
  - **Bonett's test (`bonett_test`, raw data, $n_j \ge 4$):** Uses 20%-Winsorized-mean fourth moments (`_winsorized_components`). For $k = 2$, evaluates $\mathrm{SE}^2 = (\omega_p - r_1)/(n_1 - 1) + (\omega_p - r_2)/(n_2 - 1)$, statistic $(\ln(v_1/v_2)/\mathrm{SE})^2$, and solves Bonett's ELTR root $\ln(c(z) v_1/v_2) - z \mathrm{SE} = 0$ via `brentq` for both tails; for $k \ge 3$, weighted $\chi^2_{k-1} = \sum w_j(\ln v_j - \overline{\ln v}_w)^2$ with $w_j = (n_j - 1)/(\hat{\gamma}_j + 2)$.
  - **Variance ratio CI ($k = 2$):** $F$ interval $[(s_1^2/s_2^2)/F_{1-\alpha/2, \mathrm{df}_1, \mathrm{df}_2}, (s_1^2/s_2^2)/F_{\alpha/2, \mathrm{df}_1, \mathrm{df}_2}]$ (`fTest`) or Bonett–Banga–Fox ratio interval $[c_{\mathrm{low}}\frac{v_1}{v_2}e^{-z\mathrm{SE}}, \frac{v_1}{c_{\mathrm{upp}}v_2}e^{z\mathrm{SE}}]$ (`bonett`).

### 1.4 Correlation Tests (`correlations.py`: `oneCorrelation`, `twoCorrelations`, `multipleCorrelations`)
- **`oneCorrelation`:** Computes Pearson $r$, Spearman $\rho$ (`spearman_p_value`), and/or Kendall $\tau_B$ on one variable pair ($n \ge 3$). When `test_value` $\rho_0 \ne 0$, tests $z = (\mathrm{arctanh}(r) - \mathrm{arctanh}(\rho_0))\sqrt{n - 3}$ against $\mathcal{N}(0, 1)$. Analytic CI (`correlation_ci`) applies to Pearson only (Spearman/Kendall require `ci_bootstrap = True`, which uses directional percentile quantiles `_percentile_ci`). Reports Fisher $z$ and method-specific SE (`_one_cor_effect_size_se`) plus VS-MPR.
- **`twoCorrelations`:** Compares two Pearson correlations across three designs ($n \ge 4$ per group / complete case):
  - **Independent groups (`samples = "independent"`):** Fisher (1925) $z = (\mathrm{arctanh}(r_1) - \mathrm{arctanh}(r_2)) / \sqrt{(n_1 - 3)^{-1} + (n_2 - 3)^{-1}}$ and Zou (2007) asymptotic difference CI (`_safe_diff_ci`, $c = 0$).
  - **Dependent overlapping (`r_jk` vs `r_jh`):** Steiger (1980) $z = \sqrt{n - 3}(\mathrm{arctanh}(r_{jk}) - \mathrm{arctanh}(r_{jh})) / \sqrt{2 - 2\widehat{\mathrm{cov}}}$ and Zou (2007) correlated difference CI matching `cocor::cocor.dep.groups.overlap`.
  - **Dependent non-overlapping (`r_jk` vs `r_hm`):** Steiger (1980) 4-variable $z$ test and Zou (2007) correlated difference CI matching `cocor::cocor.dep.groups.nonoverlap`.
- **`multipleCorrelations`:** Multi-variable and partial correlation matrix/pairwise suite sharing `jasp_stats` Pearson/Spearman/Kendall/partial correlation and normality engines (`multivariate_shapiro`, `royston_test`, local `ddof=1` `_mardia_test`, and `energy_normality_test` with $B = 150$).

### 1.5 Poisson Rate Tests (`poisson_rates.py`: `oneSamplePoissonRate`, `twoSamplePoissonRate`)
- **`oneSamplePoissonRate` (raw or summarized, total events $X$, total exposure $T > 0$, rate $\hat{\lambda} = X / T$):**
  - **Exact (`exact_test = True`):** Minimum-likelihood two-sided (or one-sided) Poisson $p$ value (`_exact_one_sample_poisson_pvalue`, `rel_err = 1 + 1e-7`, matching R `stats::poisson.test`) and exact Garwood (1936) Gamma-quantile rate CI (`_garwood_poisson_ci`):
```math
\mathrm{CI}_{\mathrm{Garwood}} = \left[\frac{\mathrm{Gamma}^{-1}(\alpha/2;\, X)}{T},\; \frac{\mathrm{Gamma}^{-1}(1 - \alpha/2;\, X + 1)}{T}\right].
```
  - **Normal approx. (`normal_approx = False`):** Score $z = (X - \lambda_0 T) / \sqrt{\lambda_0 T}$ and Wald CI $\hat{\lambda} \pm z_{\mathrm{crit}}\sqrt{\hat{\lambda} / T}$ clamped at $0$.
- **`twoSamplePoissonRate` (raw or summarized, $(X_1, T_1)$ vs $(X_2, T_2)$):**
  - **Rate Ratio ($\lambda_1 / \lambda_2$ vs $r_0$):** Exact conditional binomial test $X_1 \mid (X_1 + X_2) \sim \mathrm{Binomial}(X_1 + X_2, p_0)$ with $p_0 = r_0 T_1 / (r_0 T_1 + T_2)$, conditional binomial score $z = (\hat{p} - p_0) / \sqrt{p_0(1 - p_0) / (X_1 + X_2)}$, exact Clopper–Pearson odds-transformed CI $\frac{p}{1 - p}\frac{T_2}{T_1}$, or Wald log-ratio CI $\exp(\ln(\hat{\lambda}_1/\hat{\lambda}_2) \pm z_{\mathrm{crit}}\sqrt{X_1^{-1} + X_2^{-1}})$ ($X_1, X_2 > 0$).
  - **Rate Difference ($\lambda_1 - \lambda_2$ vs $d_0$, default target):** Exact conditional binomial test for $d_0 = 0$ ($p_0 = T_1 / (T_1 + T_2)$); normal $z = (\hat{\lambda}_1 - \hat{\lambda}_2 - d_0) / \mathrm{SE}$ using pooled $\mathrm{SE} = \sqrt{\frac{X_1 + X_2}{T_1 + T_2}(T_1^{-1} + T_2^{-1})}$ (`pooled_se = True`, default) or unpooled $\mathrm{SE} = \sqrt{\hat{\lambda}_1/T_1 + \hat{\lambda}_2/T_2}$. CIs use MOVER combining Garwood intervals (Zou & Donner, 2008) when `ci_method = "exact"`, or unpooled Wald normal intervals when `ci_method = "normal"`:
```math
L_{\mathrm{MOVER}} = (\hat{\lambda}_1 - \hat{\lambda}_2) - \sqrt{(\hat{\lambda}_1 - l_1)^2 + (u_2 - \hat{\lambda}_2)^2},
\qquad
U_{\mathrm{MOVER}} = (\hat{\lambda}_1 - \hat{\lambda}_2) + \sqrt{(u_1 - \hat{\lambda}_1)^2 + (\hat{\lambda}_2 - l_2)^2}.
```

---

## 2. QML Option Mapping & Defaults (Across All 13 Analyses)

All options inherit `jasp.OptionsModel` (auto-aliasing camelCase QML keys to snake_case Python fields).

| Analysis ID | Key QML Options (Python Fields) & Defaults | Primary Mathematical Role |
|---|---|---|
| `oneSampleTests` | `dependent=[]`, `testValue=0.0`, `student=True`, `wilcoxon=False`, `zTest=False`, `zTestSd=1.0`, `alternative="two-sided"`, `meanDifference=False`, `effectSize=False`, `normalityTest=False`, `naAction="perVariable"` | One-sample $t$, $Z$, and Wilcoxon signed-rank tests, Cohen's $d$/$r_{\mathrm{rb}}$, Shapiro–Wilk, Q-Q/descriptives/bar/raincloud plots. |
| `independentSamplesTests` | `dependent=[]`, `group=""`, `welch=True`, `student=False`, `mannWhitneyU=False`, `alternative="two-sided"`, `effectSizeType="cohen"`, `equalityOfVariancesTest=False`, `equalityOfVariancesTestType="brownForsythe"`, `naAction="perDependent"` | Welch (default), Student, and Mann–Whitney tests; Cohen's $d$/Hedges' $g$/Glass's $\Delta$/$r_{\mathrm{rb}}$; Brown–Forsythe/Levene and pooled-residual Shapiro–Wilk. |
| `pairedSamplesTests` | `pairs=[]`, `student=True`, `wilcoxon=False`, `alternative="two-sided"`, `effectSizeCorrection=False`, `differenceRaincloudPlot=False`, `naAction="perDependent"` | Paired $t$ and Wilcoxon signed-rank; $d_z$ or Dunlap $d_{\mathrm{rm}}$; Morey (2008) within-subject error bars; paired and difference raincloud plots. |
| `singleProportion` | `variables=[]`, `counts=""`, `testValue="0.5"`, `alternative="two-sided"`, `ci=False`, `ciLevel=0.95`, `vovkSellke=False`, `descriptivesPlot=False` | Exact binomial test and Clopper–Pearson CIs per level against formula-parsed $\theta_0$. |
| `twoProportions` | `factor=""`, `successes=""`, `sampleSize=""`, `alternative="two-sided"`, `chiSquaredTest=True`, `fisherTest=False`, `ci=True`, `relativeRisk=False`, `oddsRatio=False`, `continuityCorrection=False`, `descriptivesDisplay="counts"` | Two-group `prop.test` $\chi^2$/$z$, Fisher's exact, difference/RR/OR effect sizes and CIs, Clopper–Pearson group CIs. |
| `multipleProportions` | `factor=""`, `successes=""`, `sampleSize=""`, `continuityCorrection=False`, `vovkSellke=False`, `descriptivesDisplay="counts"`, `descriptivesTable=False`, `descriptivesPlot=False` | Multi-group ($k \ge 2$) `prop.test` homogeneity $\chi^2$, descriptives table & bar plot. |
| `singleVariance` | `inputType="rawData"`, `dependent=[]`, `sampleVariance=1.0`, `sampleSize=2`, `testVariance=1.0`, `alternative="two-sided"`, `ciMethod="chiSquare"`, `bootstrapSamples=1000`, `setSeed=False`, `seed=1` | Exact minimum-likelihood $\chi^2$ variance test; $\chi^2$, Bonett, or BCa bootstrap variance/SD CIs; Shapiro–Wilk and Q-Q plot. |
| `multipleVariances` | `inputType="rawData"`, `dependent=[]`, `factor=""`, `summarizedGroups=[]`, `leveneTest=True`, `fTest=False`, `bonettTest=False`, `bartlettTest=False`, `varianceRatioCi=False`, `ratioCiMethod="fTest"`, `ciMethod="chiSquare"`, `boxPlot=False`, `varRatioPlot=False`, `varEstimatePlot=False`, `rainCloudPlot=False` | Levene (median-centered), $F$, Bartlett, and Bonett tests; group variance/SD and ratio CIs; box, forest, and demeaned raincloud plots. |
| `oneCorrelation` | `firstVariable=""`, `secondVariable=""`, `pearson=True`, `spearman=False`, `kendall=False`, `testValue=0.0`, `alternative="two-sided"`, `ci=False`, `ciBootstrap=False`, `ciBootstrapSamples=1000`, `scatterPlot=True`, `scatterPlotDensity=True`, `scatterPlotRegressionLine=True` | Single-pair Pearson/Spearman/Kendall tests against $\rho_0$, Fisher $z$, percentile bootstrap or Pearson analytic CI, interactive scatter plot. |
| `twoCorrelations` | `samples="independent"`, `dependentType="overlapping"`, variable slots, `alternative="two-sided"`, `ci=False`, `ciLevel=0.95`, `scatterPlot=True` | Independent Fisher $z$ or dependent Steiger (1980) overlapping/non-overlapping tests with Zou (2007) difference CIs and grouped/paired scatter plots. |
| `multipleCorrelations` | `variables=[]`, `partialOutVariables=[]`, `pearson=True`, `spearman=False`, `kendallsTauB=False`, `pairwiseDisplay=True`, `significanceReport=True`, `naAction="pairwise"`, `assumptionCheck{Multivariate,Pairwise}*` | Pairwise or lower-triangular correlation matrix, partial correlations, directional bootstrap CIs, normality checks, scatter/matrix/heatmap plots. |
| `oneSamplePoissonRate` | `inputType="rawData"`, `count=""`, `time=""`, `observedOccurrences=1`, `interval=1.0`, `exactTest=True`, `normalApprox=False`, `testRate=1.0`, `alternative="two-sided"`, `rateCi=False`, `confLevel=0.95` | Exact Poisson minimum-likelihood test + Garwood CI and score $z$ + Wald CI. |
| `twoSamplePoissonRate` | `inputType="rawData"`, `count=""`, `group=""`, `time=""`, summarized group slots, `testTarget="difference"`, `exactTest=True`, `normalApprox=False`, `pooledSe=True`, `ciMethod="exact"`, `testRatio=1.0`, `testDifference=0.0`, `descriptives=True` | Two-sample Poisson rate difference (MOVER/Wald CI, exact/score $z$) or rate ratio (conditional binomial exact/score, exact/Wald log-ratio CI). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Dual-mode analyses:** `singleVariance`, `multipleVariances`, `oneSamplePoissonRate`, and `twoSamplePoissonRate` support `inputType = "summarized"` without reading dataset columns at all.
2. **Factor level ordering (`sorted_levels`):** Preserves Arrow `pl.Enum` category order when present, sorts numeric columns numerically, and falls back to lexicographic sorting. Binary grouping analyses (`independentSamplesTests`, `twoProportions`, `twoCorrelations`, `twoSamplePoissonRate`) enforce exact 2 observed levels; `multipleVariances` and `multipleProportions` enforce $\ge 2$ levels.
3. **Zero-variance & non-finite guards:** Means and variance analyses reject `Inf` values and zero-variance variables/groups (and zero-variance differences in paired tests); Poisson tests reject negative or infinite counts/intervals and non-positive total exposure; proportion tests reject non-integer counts or successes exceeding sample size.
4. **D11-safe caching:** Every analysis computes statistics inside `@jasp.step(cache="auto")` (or `cache="always"` for seeded bootstrap / Energy tests) over per-variable, per-pair, or per-test dataset projections using raw column tokens, decoding labels (`display_name`) and slugifying node IDs (`jasp.safe_slug_id`) outside cached steps.

---

## 4. Output Tables, Plots & Footnotes

- **Means:** `ttest_main`, `assumptions/normality`, `assumptions/equality_of_variances` (independent), `descriptives`, plus Descriptives interval plots, Bar plots, Q-Q plots, and Raincloud (and Difference Raincloud) plots. Automatic footnotes report Student equal-variance violations ($p < .05$), Wilcoxon achieved confidence levels in small samples, Dunlap correction, directional alternatives, and VS-MPR.
- **Proportions:** `binomialTable` (`singleProportion`), `mainTable` + `effectSizeTable` (`twoProportions`), `mainTable` (`multipleProportions`), `descriptivesTable`, and proportion error-bar / horizontal bar charts. Footnotes report group mappings, removed missing-row counts, zero-cell RR/OR CI warnings, and small expected counts ($E < 5$).
- **Variances:** `outputTable`, `descriptivesTable`, `varianceRatioTable`, `assumptionChecks/normalityTest`, Box plots, Variance Ratio and Variance Estimate forest plots, Demeaned Raincloud plots, and Q-Q plots. Footnotes report CI method, summarized-data $\chi^2$ fallback, small-sample bootstrap warning ($n < 20$), and ratio orientation.
- **Correlations:** `outputTable` (`oneCorrelation`, `twoCorrelations`), `mainTable`, `descriptivesTable`, `crossProductsTable`, `multivariateAssumptionsTable`, `pairwiseAssumptionsTable`, interactive scatter plots (with optional regression line, CI, PI, and marginal KDEs), correlation matrix grid, and annotated heatmaps.
- **Poisson Rates:** `outputTable` and `descriptivesTable` (`twoSamplePoissonRate`) with footnotes documenting exact/MOVER/Wald CI methods, pooled-SE warning when $d_0 \ne 0$, and exact-test restriction to $d_0 = 0$.

---

## 5. Known Differences vs. `jaspClassicalTests` R & CRAN Packages

| Area | `jaspClassicalTests` R (`stats`, `car`, `DescTools`, `boot`, `cocor`, `MVN`, `energy`) | `jasp-classical-tests` (`jasp-stats`) |
|---|---|---|
| **Mardia covariance & Energy replicates in `multipleCorrelations`** | `MVN::mvn` uses MLE covariance (`ddof=0`) and `energy::mvnorm.etest` defaults to `R = 199` under R's RNG. | Local `_mardia_test` intentionally uses sample covariance (`ddof=1`) for parity with `jaspClassicalTests` R correlation routines, and `_energy_normality_test` uses deterministic `b_reps = 150` (`seed = 1`). |
| **`multipleCorrelations` matrix triangle & bootstrap sidedness** | `jaspRegression` displays upper-triangle correlations; one-sided bootstrap CIs clamp the open endpoint to $\pm 1$. | `multipleCorrelations` populates the **lower triangle** (`j < i`) in matrix mode and uses directional percentile bootstrap CIs (`_percentile_ci`) honoring `alternative`. |
| **`twoCorrelations` Zou difference CI sidedness** | `cocor` computes two-sided Zou CIs by default (or one-sided under directional alternatives). | `_two_cor_independent_step` and `_two_cor_dependent_step` apply `alternative` to the test $p$ value and individual correlation CIs, while Zou's difference CI always uses the two-sided normal quantile $z_{\alpha/2}$. |
| **Bootstrap RNG & BCa influence (`variances.py`, `correlations.py`)** | `boot::boot` uses R's global RNG stream when `setSeed = False`. | Uses deterministic `seed = 1` when `set_seed = False` (`opts.seed` when `True`) for reproducibility; variance BCa mirrors `boot::empinf` regression influence ($R \ge n$) with closed-form LOO jackknife fallback ($R < n$). |
| **Independent-samples Shapiro–Wilk normality check** | `jaspTTests` runs Shapiro–Wilk separately per group, whereas `jaspClassicalTests` tests pooled model residuals. | `independentSamplesTests` tests pooled within-group residuals $[x - \bar{x}, y - \bar{y}]$ (while `multipleVariances` tests normality separately within each group). |
