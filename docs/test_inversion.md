# Confidence sets by test inversion

This document describes how `raddest` turns a two-sample test into a confidence set — the principle, the two implementations (`RegressorEnergyPT.confidence_set` and `RegressorKS.confidence_set`), what the resulting set does and does not mean, what it costs, and how to read it. The statistics themselves are documented elsewhere: the energy distance and its permutation null in [energy_theory.md](energy_theory.md), the KS statistic and its grid in [ks_usage.md](ks_usage.md) and the docstrings of `raddest.reg.constructor`. The notation follows [energy_theory.md](energy_theory.md) Section 1: $\theta$ the regression parameters, $M$ the observed sample, $N$ the synthetic sample per grid point, $P$ the number of permutations, $\alpha$ the level.

## 1. The principle

For a candidate $\theta$ the generator of [energy_theory.md](energy_theory.md) Section 2 draws a synthetic sample of $N$ observed points from $Q_\theta$ (the fitted flows plus the parametric family), and a two-sample statistic $T(\theta)$ compares it with the data: the energy distance, or the two-dimensional KS statistic. Under $H_0(\theta)$ — the data come from $Q_\theta$ — the pooled sample of $M + N$ points is exchangeable, so relabelling it $P$ times gives the null distribution of $T$ conditional on the pooled sample, and

$$
p(\theta) \;=\; \frac{1 + \#\{\pi : T_\pi(\theta) \ge T(\theta)\}}{1 + P}
$$

is uniform on its grid $\{1/(1+P), \dots, 1\}$ when $\theta$ is the truth and the generator is right. The confidence set is the grid points the test does not reject,

$$
\mathcal{C}_\alpha \;=\; \{\theta \in \text{grid} : p(\theta) > \alpha\},
$$

and the truth leaves it with probability at most $\alpha$ — for every $M$ and $N$, with no large-sample approximation and no refitting (Phipson & Smyth 2010 for the $+1$). The synthetic sample's own noise is inside the null: nothing is gained by averaging designs, and $N$ enters only through the test's power (Section 4).

```mermaid
flowchart LR
    G["grid point theta"] --> S["synthetic sample from Q_theta, N points"]
    S --> T["two-sample statistic T(theta) vs the data"]
    T --> P["permutation p-value p(theta)"]
    P --> C["set {theta : p(theta) > alpha}"]
    C --> L["axis projections lower / upper, censored axes"]
```

`GridConfidenceSet` carries what the grid produced and what was read off it: `params` $(G, p)$ and the statistic `stat` and p-value `p` of every grid point, the membership `member` (`p > alpha`), the axis projections `lower`/`upper` (the extent of the members along each axis; NaN on an axis the set does not reach), `censored` per axis (the projection touches the grid boundary — widen the grid there), and `empty`.

## 2. The two implementations

| | `RegressorEnergyPT.confidence_set` | `RegressorKS.confidence_set` |
|---|---|---|
| statistic | the energy distance | the 2D KS statistic of `ndtest.ksnd.ks2d2s` |
| p-value | the permutation p-value; `weight='permutation'` required | the permutation p-value (`raddest.reg.constructor.ks2d2s_permutation`) |
| what is refused, and why | the closed-form laws of the energy null: they rank a grid as the permutation p-value does but are anti-conservative in the far tail (up to 40% at $10^{-4}$), and a set is exactly as calibrated as the p-value it inverts ([energy_theory.md](energy_theory.md) Section 5) | `ndtest`'s analytic p-value, which weights a KS `fit`: on a regression plane it is not a test — at the true parameters its median is about 0.3 and it rejects a true null in about a third of datasets at $\alpha = 0.2$, nominal only at $\alpha = 0.05$ — so a set read off it would be too narrow |
| backends | `backend='jax'` (default `'numpy'`): the whole grid in one process on the jax device | `backend='numpy'` (default): one worker per grid point, the Fortran kernel once per relabelling; `backend='jax'`: every relabelled split of a grid point as matrix products on the device |
| cost at $N = 1000$, $M = 2000$, $P = 200$ | about 1–2 ms per grid point on jax; a 21³ grid in about 10 s | about 2 ms per grid point on jax (a 21³ grid in about 15 s); about 0.2 s per grid point on a numpy worker (the grid in 1–3 min on 20 workers) |

Both jax backends evaluate the grid inside one process (`construct_energy_compare_jax`, `construct_ks_compare_jax`): each grid point's synthetic sample is generated on the device from fixed reparameterized noise draws, a fresh block per point, and the relabellings are one set shared across the grid, as the energy backend shares its permutation masks — each grid point's p-value is exact against these shared splits, and neighbouring p-values are positively correlated, which makes the set smoother along the grid, not smaller. The single-pair tests are `raddest.reg.constructor.ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=200, seed=0)` and `raddest.reg.energy.energy_test_jax`: a few milliseconds warm at $N = 1000$ against $M = 2000$, after a compilation of 1–3 s per sample shape. The jax paths compute in float32; the KS statistic's counts and compared numerators are integers below $2^{24}$ and exact.

## 3. What the set is not

- **It is a joint set over all parameters.** Its one-dimensional axis projections (`lower`, `upper`) are marginal intervals, and marginal intervals read from a $95\%$ joint set are wider than an interval built for one parameter: for a $p$-dimensional Gaussian the $95\%$ ellipsoid has half-axis $\sqrt{\chi^2_{p, 0.95}} = 2.80$ sd against $1.96$ sd, a factor $1.43$ at $p = 3$; and the omnibus two-sample test responds to a parameter shift through the distance between the two model distributions, a constant set by the metric rather than by the Fisher information, which makes the projections several sandwich standard errors wide. Use the set when the degeneracy between parameters is the question (the $k$–$b$ ridge of the log-linear mock shows up as the set's shape); use the sandwich or the bootstrap of [energy_theory.md](energy_theory.md) Sections 6–7 for a marginal interval.
- **A slice through the estimate is not an interval.** With the other parameters fixed at their estimates the test at $(k, \hat b, \hat\sigma)$ detects the nuisance parameters' own estimation error and cannot tell "$k$ wrong" from "$b$ wrong": such slices covered the true coordinate in barely more than half of the records measured. `confidence_set` returns projections, not slices.
- **Only what the grid spans, on the grid's resolution, and above the p-value floor.** `censored[j]` marks the axes on which the set reaches the grid boundary; the set is exact only at the grid's resolution (interpolate between members at your own risk); and no p-value falls below $1/(1+P)$, so a grid point that is in the set because $p(\theta)$ sits at that floor is at the limit of what $P$ permutations resolve. For a level $\alpha$ the test needs $P \ge 1/\alpha - 1$ (19 at $\alpha = 0.05$; the default 200 leaves a margin for the Monte Carlo spread of a p-value near the boundary).
- **Exact under the generator, not under the flows' error.** The generator is the two fitted flows plus the parametric family; if it differs from the law of the data, $p(\theta)$ at the truth is not uniform. The size of this on the example mock, with the flows fitted by `FlowVI.fit`'s defaults on $10^4$ points and the inversion at its working size ($M = 2000$, $N = 1000$): the truth is rejected at $\alpha = 0.05$ in about 6–8% of dataset-and-synthetic-draw pairs by the KS test and 3–4% by the energy test, against the 5% nominal (the flows pass their own goodness-of-fit test on the $(x_{\rm obs}, x_{\rm err})$ planes at the nominal rate). The excess is not spread evenly: most datasets never reject the truth over many synthetic draws and a few reject persistently, so the misfit is a per-dataset offset of the generator, not a uniform inflation. Before trusting a set that excludes a plausible $\theta$, run the generator against the data at that $\theta$ (`ks_test(..., permutations=200)`, `energy_test`) and remember that on real data the generator is never exactly right.
- **A power the user should know.** The set's width is set by the test's power against the shift in question, and the two statistics do not see the same shifts: at the working size ($M = 2000$, $N = 1000$, $\alpha = 0.05$, 300 fresh datasets per shift) the rejection rates of the KS and the energy test are 1.00 and 1.00 for $k + 0.1$, 0.84 and 0.91 for $b + 0.05$, 0.16 and 0.29 for $\sigma \times 1.2$, 0.76 and 1.00 for $\sigma \times 1.5$ — against a scatter change the energy test is about twice as powerful, which is why the KS set is the wider one on the $\sigma$ axis. The KS statistic is a function of the ranks along each axis, so rescaling an axis changes nothing (it is exactly invariant to monotone per-axis transformations); what would sharpen it against scatter changes is a different statistic, not a scale.

## 4. The width against $N$

The set is exact at every $N$, and $N$ sets its width through the test's power: a larger $N$ narrows the set until the data limit — the width at which the data's own $M$ points no longer distinguish the truth from its neighbours. On the example mock at $M = 2000$ the KS set stops shrinking at $N \approx 1000$ and the energy set at $N \approx 2000$; past $N \approx M$ a larger $N$ buys nothing. At the data limit the energy set is the narrower one in every parameter, most visibly in $\sigma$; the half-widths are a few sandwich standard errors in $k$ and $b$ against the Gaussian joint-set factor of 2.8 (item 1 above). The p-value at the grid point nearest the truth is a single uniform draw: a value near $\alpha$ there says nothing about the set.

## 5. How to use it

```python
regressor = LogLinearKS(
    xflow, yflow, seed=0, backend="jax"
)  # or LogLinearEnergyPT(..., weight="permutation", backend="jax")
params_mean, params_std, res_arr = regressor.fit(x_obs, y_obs, params_list=params_list, N=1000)
params_list = [
    np.linspace(params_mean[0] - 0.5, params_mean[0] + 0.5, 11),
    np.linspace(params_mean[1] - 0.4, params_mean[1] + 0.4, 11),
    np.linspace(params_mean[2] - 0.1, params_mean[2] + 0.1, 6),
]
cs = regressor.confidence_set(x_obs, y_obs, params_list, alpha=0.05, N=1000, permutations=200)
cs.lower, cs.upper, cs.censored, cs.empty
```

Span the grid around the estimate (the fit's `params_std` is a width of the final grid, not an interval, but it scales the span); take $N$ of about $M$; take `permutations` well above $1/\alpha - 1$; read the projections, and if `censored` is set on an axis widen the grid there and rerun. `num_process` is the numpy backend's worker count and is ignored on jax. The regressor's `seed` fixes the synthetic-side inputs and every grid point's draws, so the same call on the same regressor returns the same set.

## 6. What was measured, and where

Everything quantitative above was measured on the example mock (truth $(k, b, \sigma) = (1.3, 0.1, 0.2)$, flows fitted on $10^4$ points, $M = 2000$ observed unless stated): the calibration of each p-value route on 300 null datasets per configuration (data and synthetic sample from one generator), the sets on a $21^3$ grid with 200 permutations at $N$ from 500 to 4000, the power on 300 fresh datasets per shift, the flows' misfit on 40 datasets with 20 synthetic draws each, the slice coverage on 26 records. The test suite gates its own fixture flows on their generator-level goodness of fit at the suite's scale (`test/test_fixture_flows.py`), which is the check Section 3's fourth item asks of any flow pair before its sets are read.

## 7. References

- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
