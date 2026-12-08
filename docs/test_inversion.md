# Confidence sets by test inversion

`raddest` turns a two-sample test into a confidence set: `RegressorEnergyPT.confidence_set` and `RegressorKS.confidence_set` invert the energy test and the KS test on a set of parameter points around the estimate — a grid, or a quasi-random point set (`method='qmc'`, `n_points`). This document gives the principle, the two implementations, what the set does and does not mean, and how to read it. The statistics are documented in [energy_theory.md](energy_theory.md) and [ks_usage.md](ks_usage.md); the notation follows [energy_theory.md](energy_theory.md) Section 1: $\theta$ the regression parameters, $M$ the observed sample, $N$ the synthetic sample per grid point, $P$ the number of permutations, $\alpha$ the level.

## 1. The principle

For a candidate $\theta$ the generator draws a synthetic sample of $N$ observed points from $Q_\theta$ (the fitted flows plus the parametric family), and a two-sample statistic $T(\theta)$ compares it with the data. Under $H_0(\theta)$ the pooled sample of $M + N$ points is exchangeable, so relabelling it $P$ times gives the null distribution of $T$, and

$$
p(\theta) \;=\; \frac{1 + \#\{\pi : T_\pi(\theta) \ge T(\theta)\}}{1 + P}
$$

is uniform on its points when $\theta$ is the truth and the generator is right. The confidence set is the parameter points the test does not reject,

$$
\mathcal{C}_\alpha \;=\; \{\theta \in \text{points} : p(\theta) > \alpha\},
$$

and the truth leaves it with probability at most $\alpha$ — for every $M$ and $N$, with no large-sample approximation and no refitting (Phipson & Smyth 2010 for the $+1$). The synthetic sample's own noise is inside the null, so nothing is gained by averaging designs; $N$ enters only through the test's power (Section 4).

```mermaid
flowchart LR
    G["grid point theta"] --> S["synthetic sample from Q_theta, N points"]
    S --> T["two-sample statistic T(theta) vs the data"]
    T --> P["permutation p-value p(theta)"]
    P --> C["set {theta : p(theta) > alpha}"]
    C --> L["axis projections lower / upper, censored axes"]
```

`ConfidenceSet` carries the results — `params` $(G, p)$ with the statistic `stat` and p-value `p` of every parameter point — and what was read off it: the membership `member` (`p > alpha`), the axis projections `lower`/`upper` (the extent of the members along each axis; NaN on an axis the set does not reach), `censored` per axis (a member lies within half the mean nearest-neighbor distance of the normalized `[0, 1]^p` box edge — exact grid endpoints on any regular grid, and the boundary layer on a point set; widen the box there), and `empty`.

## 2. The two implementations

| | `RegressorEnergyPT.confidence_set` | `RegressorKS.confidence_set` |
|---|---|---|
| statistic | the energy distance | the 2D KS statistic of `ndtest.ksnd.ks2d2s` |
| p-value | the permutation p-value; needs `weight='permutation'` | the permutation p-value (`raddest.reg.constructor.ks2d2s_permutation`) |
| what is refused | the closed-form laws of the energy null: anti-conservative in the far tail, and a set is exactly as calibrated as the p-value it inverts ([energy_theory.md](energy_theory.md) Section 5) | `ndtest`'s analytic p-value, which weights a KS `fit` but is not calibrated on a regression plane ([ks_usage.md](ks_usage.md)), so a set read off it would be too narrow |
| parameter points | a grid (`method='grid'`, default `n_grid=10`) or a scrambled Sobol point set of a box (`method='qmc'`, `n_points` defaulting to the power of two closest to `10 ** n_par`, explicit counts rounded up to a power of two) | the same two |
| backends | `backend='numpy'` (default: one worker per point), `backend='jax'` (the whole point set on the jax device) | the same two |
| cost at $N = 1000$, $M = 2000$, $P = 200$ | about 1–2 ms per grid point on jax (a 21³ grid in about 10 s); about 0.2 s per grid point on a numpy worker | about 2 ms per grid point on jax (about 15 s); about 0.2 s on a numpy worker (1–3 min on 20 workers) |

On the jax backends the relabellings are one set shared across the points: each point's p-value is exact against these shared splits, and neighbouring p-values are positively correlated, which makes the set smoother along the searched region, not smaller. The jax paths compute in float32; the KS statistic's counts and compared numerators are integers below $2^{24}$ and exact.

## 3. What the set is not

- **A joint set, whose axis projections are marginal intervals.** Marginal intervals read from a $95\%$ joint set are wider than an interval built for one parameter: for a $p$-dimensional Gaussian the $95\%$ ellipsoid has half-axis $\sqrt{\chi^2_{p, 0.95}} = 2.80$ sd against $1.96$ sd, a factor $1.43$ at $p = 3$ — and the omnibus two-sample test responds to a parameter shift through the distance between the two model distributions, which makes the projections several sandwich standard errors wide. Use the set when the degeneracy between parameters is the question (the $k$–$b$ ridge of the log-linear mock shows up as the set's shape); use the sandwich or the bootstrap of [energy_theory.md](energy_theory.md) Sections 6–7 for a marginal interval.
- **A slice through the estimate is not an interval.** With the other parameters fixed at their estimates, the test cannot tell "$k$ wrong" from "$b$ wrong": such slices covered the true coordinate in barely more than half of the records measured. `confidence_set` returns projections, not slices.
- **Exact only on what the searched points span, at their resolution, and above the p-value floor.** `censored[j]` marks the axes on which the set reaches the edge of the searched region. The projections are the extent of the member points, so they sit inside the true set by up to one grid spacing, or the nearest-neighbor spacing of a point set, on each side; a point set too coarse to land in the set returns it empty — raise `n_points` until several points fit inside the expected set. No p-value falls below $1/(1+P)$, and for a level $\alpha$ the test needs $P \ge 1/\alpha - 1$ (19 at $\alpha = 0.05$; the default 200 leaves a margin for the Monte Carlo spread).
- **Exact under the generator, not under the flows' error.** If the generator differs from the law of the data, $p(\theta)$ at the truth is not uniform. On the example mock with the flows fitted on $10^4$ points, at the working size ($M = 2000$, $N = 1000$), the truth is rejected at $\alpha = 0.05$ in about 6–8% of dataset-and-synthetic-draw pairs by the KS test and 3–4% by the energy test, against the 5% nominal; most datasets never reject and a few reject persistently, so the misfit is a per-dataset offset of the generator. Before trusting a set that excludes a plausible $\theta$, run the generator against the data at that $\theta$ (`ks_test(..., permutations=200)`, `energy_test`).
- **Only as powerful as its statistic.** At the working size the rejection rates of the KS and the energy test are 1.00 and 1.00 for $k + 0.1$, 0.84 and 0.91 for $b + 0.05$, 0.16 and 0.29 for $\sigma \times 1.2$, 0.76 and 1.00 for $\sigma \times 1.5$: against a scatter change the energy test is about twice as powerful, which is why the KS set is the wider one on the $\sigma$ axis. No scale sharpens the KS statistic, which is exactly invariant to monotone per-axis transformations ([ks_usage.md](ks_usage.md)).

Everything quantitative above was measured on the example mock (truth $(k, b, \sigma) = (1.3, 0.1, 0.2)$, flows fitted on $10^4$ points, $M = 2000$ observed unless stated).

## 4. The width against $N$

The set is exact at every $N$, and $N$ sets its width through the test's power: a larger $N$ narrows the set until the data limit, where the data's own $M$ points no longer distinguish the truth from its neighbours. On the example mock at $M = 2000$ the KS set stops shrinking at $N \approx 1000$ and the energy set at $N \approx 2000$; past $N \approx M$ a larger $N$ buys nothing. At the data limit the energy set is the narrower one in every parameter, most visibly in $\sigma$. The p-value at the grid point nearest the truth is a single uniform draw: a value near $\alpha$ there says nothing about the set.

## 5. How to use it

```python
regressor = LogLinearKS(
    xflow, yflow, seed=0, backend="jax"
)  # or LogLinearEnergyPT(..., weight="permutation", backend="jax")
params_mean, params_std, res_arr = regressor.fit(
    x_obs, y_obs, box=box, n_grid_init=[7, 7, 5], N=1000
)
cs_box = [
    (params_mean[0] - 0.5, params_mean[0] + 0.5),
    (params_mean[1] - 0.4, params_mean[1] + 0.4),
    (params_mean[2] - 0.1, params_mean[2] + 0.1),
]
cs = regressor.confidence_set(
    x_obs, y_obs, cs_box, n_grid=[11, 11, 6], alpha=0.05, N=1000, permutations=200
)
cs.lower, cs.upper, cs.censored, cs.empty
```

Span `cs_box` around the estimate (the fit's `params_std` is a width of the final round, not an interval, but it scales the span); take $N$ of about $M$ and `permutations` well above $1/\alpha - 1$; read the projections, and if `censored` is set on an axis widen the region there and rerun. For a point set instead of the grid, pass the same `cs_box` with `method="qmc", n_points=256`. `num_process` is the numpy backend's worker count and is ignored on jax. The regressor's `seed` fixes the synthetic side, so the same call on the same regressor returns the same set.

## 6. References

- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
