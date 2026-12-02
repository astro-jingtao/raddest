# Theory: energy-distance inference for the flow-based regression

This document derives the statistical basis of `raddest`'s energy-distance machinery: the two-sample permutation test, the minimum-energy-distance estimator, its sandwich covariance, its bootstrap, and the confidence set obtained by inverting the test. Every formula is tied to the code that implements it, every empirical statement carries the measurement it rests on, and the last section lists what is not established. The notation table maps the symbols to the code.

## 1. Notation

| Symbol | Meaning | Code |
|---|---|---|
| $(x_i, y_i)$, $i = 1 \dots M$ | the observed sample (what the user passes) | `x_obs`, `y_obs` |
| $\theta \in \mathbb{R}^p$ | the regression parameters | `params` |
| $f(x; \theta, \varepsilon)$ | the scatter function, $\varepsilon \sim N(0, 1)$ | `func_x2y` (`raddest.reg.mock`), `func_x2y_jax` |
| $Q_\theta$ | the distribution of a synthetic observed point (Section 2) | the generator (`construct_generator_cond`, `EnergyLoss`) |
| $y_j(\theta)$, $j = 1 \dots N$ | the synthetic observed points | `y_obs_gen` |
| $\rho$ | $M / (M + N)$, the data fraction of the pooled sample | — |
| $E_{M,N}(\theta)$ | the energy distance between the two samples | `energy_distance_jax`, the loss of `EnergyLoss` |
| $P$ | the number of permutations | `permutations` |
| $\lambda_k$, $S_k$ | eigenvalues of the negative double-centred distance matrix and their power sums | `_spectrum_moments`, `_qf_sf` |
| $H$ | Hessian of the loss at the estimate | `EnergyLoss.hessian` |
| $a_i$, $b_j$ | per-point scores of the loss gradient | `EnergyLoss.scores` |
| $\hat\Sigma$ | the sandwich covariance | `SandwichCovariance.cov` |

## 2. What the generator says

The model is $y = f(x; \theta, \varepsilon)$ with $\varepsilon$ unit normal; for the log-linear family $f(x; \theta, \varepsilon) = 10^{\,k \log_{10} x + b + \sigma \varepsilon}$. Both variables are observed with error, and the error model is not written as a formula: two normalizing flows describe the joint laws of the observed value and its error, one for each axis, $(x_{\rm obs}, x_{\rm err}) \sim$ `xflow` and $(y_{\rm obs}, y_{\rm err}) \sim$ `yflow`. A synthetic observed point is drawn in three steps (``construct_generator_cond`` / ``EnergyLoss``):

1. $(x, x_{\rm err}, x_{\rm obs})$ is drawn from `xflow`: a latent $x$, its error, and $x_{\rm obs} = x + x_{\rm err}\,\eta$ with $\eta \sim N(0, 1)$, restricted to the configured ranges.
2. $y(\theta) = \operatorname{clip} f(x; \theta, \varepsilon)$, clipped to the configured $y$ range.
3. The error of $y$ is taken from `yflow`: the nearest neighbour of $y(\theta)$ in a `yflow` sample gives $y_{\rm err}$, and $y_{\rm obs} = y(\theta) + y_{\rm err}\,\eta'$ with $\eta' \sim N(0, 1)$.

The synthetic sample is thus a sample from a distribution $Q_\theta$ that the fitted flows define: $Q_\theta$ is the true law of the observed points only if the flows and the parametric family are both right. Everything below conditions on the two fitted flows; their own estimation error is not propagated (Section 10).

The synthetic points are $(x_{{\rm obs}, j}, y_j(\theta))$ on the plane $\mathbb{R}^2$; only the second coordinate depends on $\theta$. In the gradient fit the two standard-normal draws of step 1–3 ($\varepsilon$ and $\eta'$ for every $j$) are fixed at construction (reparameterization), so the loss is a deterministic smooth-enough function of $\theta$.

```mermaid
flowchart LR
    D["observed (x_obs, y_obs), M points"] --> E
    Fx["xflow: (x, x_err)"] --> G
    Fy["yflow: (y, y_err)"] --> G
    G["generator Q_theta: y(theta) + matched error, N points"] --> E
    E["energy distance E(theta)"] --> T["permutation test: p(theta)"]
    E --> M["minimize over theta: theta_hat"]
    M --> S["sandwich covariance"]
    M --> B["bootstrap refits"]
    T --> I["confidence set {theta : p(theta) > alpha}"]
```

## 3. The energy distance

For two independent samples $X_1 \dots X_M$ and $Y_1 \dots Y_N$ in $\mathbb{R}^d$ with the Euclidean metric, the sample energy distance (V-statistic form) is

$$
E_{M,N} \;=\; 2\,\overline{d}_{XY} \;-\; \overline{d}_{XX} \;-\; \overline{d}_{YY},
\qquad
\overline{d}_{XY} = \frac{1}{MN}\sum_{i,j} \lVert X_i - Y_j \rVert,\;\;
\overline{d}_{XX} = \frac{1}{M^2}\sum_{i,j'} \lVert X_i - X_{j'} \rVert,
$$

with $\overline{d}_{YY}$ defined like $\overline{d}_{XX}$. Its population counterpart $E(P, Q) = 2\,\mathbb{E}\lVert X - Y\rVert - \mathbb{E}\lVert X - X'\rVert - \mathbb{E}\lVert Y - Y'\rVert$ is a metric on distributions: $E(P, Q) = 0$ if and only if $P = Q$ (Székely & Rizzo 2013, Theorem 2), and $E(P,Q)^2$ is the squared maximum mean discrepancy of the kernel $-\lVert x - y\rVert$ (Sejdinovic et al. 2013). The sample statistic is what `energy_distance_jax`, `energy_distance_numpy`, and both permutation tests compute; `test/test_energy.py` checks it against values recorded from the reference implementation (pted 1.4.1).

The loss used for fitting differs in two ways (`_energy_distance_u_jax`). The within-sample means run over off-diagonal pairs only, so the loss is a U-statistic: the diagonal terms $\lVert X_i - X_i \rVert = 0$ have no derivative, and differentiating the V-form through $\sqrt{\cdot}$ at zero yields NaN. Every square root is floored at $10^{-12}$ for the same reason at the $\lVert Y_j - Y_{j'} \rVert = 0$ pairs. The $\overline{d}_{XX}$ term does not depend on $\theta$ and is detached. The U- and V-forms differ by $O(1/M + 1/N)$, so the minimizer of the loss estimates the same $\theta$ as the minimizer of the V-form.

The gradient of the loss with respect to $\theta$ is

$$
G_{M,N}(\theta) \;=\; \frac{2}{MN}\sum_{i,j} h_{ij} \;-\; \frac{1}{N(N-1)}\sum_{j \neq j'} h_{jj'},
\qquad
h_{ij} = \nabla_\theta \lVert X_i - Y_j(\theta) \rVert,\;\;
h_{jj'} = \nabla_\theta \lVert Y_j(\theta) - Y_{j'}(\theta) \rVert,
$$

a sum of two U-statistics (a two-sample one and a one-sample order-2 one). Both have finite second moments (the kernel is bounded by $\max_j \lVert J_j \rVert$ with $J_j = \partial y_j / \partial \theta$), which is all the first-order theory of Section 6 needs.

## 4. The two-sample permutation test

Under $H_0: P = Q$ the pooled sample $Z_1 \dots Z_n$, $n = M + N$, is exchangeable, so for any statistic the rank of the observed labelling among all $\binom{n}{M}$ labellings is uniform. With $P$ random permutations (labellings drawn with replacement) the p-value

$$
p \;=\; \frac{1 + \#\{\pi : E_\pi \ge E_{\rm obs}\}}{1 + P}
$$

satisfies $\Pr(p \le \alpha \mid Z) \le \alpha$ for every $n$: the test is exact, with no large-sample approximation (Phipson & Smyth 2010 for the $+1$). Two consequences are structural. The smallest attainable p-value is $1/(1 + P)$ — $0.005$ at the default $P = 200$ — and the statistic, not the p-value, is what carries information below that floor. And the test is exact for every fixed rescaling of the coordinates, because a scale applied equally to both samples is a fixed function of the pooled sample: the `scale` argument (a numeric vector, or the preset `"unit_variance"` — $1/\mathrm{sd}$ of every feature of the pooled sample, computed inside the test) changes which alternatives the test has power against (Section 10), never its validity.

**Two-tailed mode and the overfit flag.** With `two_tailed=True` the p-value doubles the smaller tail, $p = (1 + \min(2\min(c_{\ge}, c_{\le}), P))/(1 + P)$, and a third value is returned: `overfit` is True when the lower-tail p-value $(1 + c_{\le})/(1 + P) \le \alpha$. The lower tail is exact for the same reason as the upper one, so under $H_0$ the flag fires with probability at most $\alpha$; it fires for real when the two samples are closer than random splits of the pooled sample, which happens for parameters fitted to the very data by minimizing this very distance. Because the lower-tail p-value is bounded below by $1/(1+P)$, the flag can fire only if $P \ge 1/\alpha - 1$ — $19$ at $\alpha = 0.05$ — and the test warns below that count. `permutation_resolution` carries these relations for either mode: given a count, the floor $1/(1+P)$ and the spacing of the attainable p-values ($1/(1+P)$ one-tailed; $2/(1+P)$ two-tailed, since the doubled tail count leaves only odd numerators while the $+1$ is not doubled); given a level, the smallest count reaching it — the same in both modes, because the floor is.

**Chunked mode.** With `chunk_size`/`chunk_iter` every statistic, observed and permuted, is an average of energy distances of random sub-samples. The permutation test stays exact (each statistic is still a function of the labelling applied after the sub-sample draw), but the sub-sample statistic estimates a different, noisier quantity, so power drops and the lower-tail signal of identical samples disappears.

## 5. The permutation null

The exactness of Section 4 holds for any statistic; the *shape* of the permutation null does not, and it is what decides how far a $z$-score is from a p-value. Write $D$ for the $n \times n$ matrix of pooled pairwise distances, $C = I - \mathbf{1}\mathbf{1}^\top / n$, $a \in \{0,1\}^n$ the labelling ($a_i = 1$ for the first sample), $\rho = M/n$, and $u = a - \rho\mathbf{1}$ (so $\sum_i u_i = 0$, $\sum_i u_i^2 = n\rho(1-\rho)$). Expanding the three block sums of $E_{M,N}$ in $u$ gives

$$
E_{M,N} \;=\; -\frac{u^\top D u}{\rho^2 (1-\rho)^2 n^2} \;=\; -\frac{u^\top \tilde D u}{\rho^2 (1-\rho)^2 n^2},
\qquad \tilde D = C D C,
$$

because $u$ is orthogonal to $\mathbf{1}$ and the terms in $\mathbf{1}^\top D \mathbf{1}$ cancel (the energy distance is invariant to a constant added to all distances). Let $-\tilde D = \sum_k \lambda_k v_k v_k^\top$ with $\lambda_k \ge 0$ (Euclidean distance is of negative type, so $-\tilde D$ is positive semi-definite; one eigenvalue is $0$, that of $\mathbf{1}$). Then

$$
E_{M,N} = \frac{1}{\rho^2 (1-\rho)^2 n^2} \sum_k \lambda_k (v_k^\top u)^2.
$$

Under the permutation null the labelling is a uniformly random subset of size $M$. On the zero-sum subspace $\mathrm{Cov}(u) = \rho(1-\rho)\,n/(n-1)\, I$, so $u / \sqrt{\rho(1-\rho)}$ converges to a standard normal vector on that subspace as $M, N \to \infty$ (the multivariate CLT for sampling without replacement) and $(v_k^\top u)^2 \to \rho(1-\rho)\,Z_k^2$ with $Z_k$ independent standard normals. Hence

$$
E_{M,N} - \mathbb{E}_\pi[E_{M,N}] \;\sim\; \frac{1}{\rho(1-\rho)\,n^2} \sum_k \lambda_k \left( Z_k^2 - 1 \right),
\qquad
\mathbb{E}_\pi[E_{M,N}] = \frac{\sum_k \lambda_k}{\rho(1-\rho)\,n^2},\qquad
\mathrm{sd}_\pi[E_{M,N}] = \frac{\sqrt{2 S_2}}{\rho(1-\rho)\,n^2},
$$

where $S_k = \sum_j \lambda_j^k$. This is the degenerate two-sample U/V-statistic limit (Hoeffding 1948; Gregory 1977; Székely & Rizzo 2013, §8; in MMD form Gretton et al. 2012, Theorem 12). Its shape is fixed by the spectrum $\{\lambda_k\}$ of the pooled sample alone:

$$
\mathrm{skew} = \sqrt{8}\,\frac{S_3}{S_2^{3/2}}, \qquad
\mathrm{excess\ kurtosis} = 12\,\frac{S_4}{S_2^2},
$$

both maximal at rank one ($\sqrt{8} \approx 2.83$ and $12$) by the power-mean inequality, and both smaller for every other spectrum.

**Exact moments at any size.** The mean and the variance of the null are identities of the permutation distribution, exact for any two samples at any size, and need no spectrum. With $A = -\tilde D$ the statistic is $T/(\rho^2(1-\rho)^2 n^2)$ where $T = a^\top A a$ and $a$ is the indicator of the random subset of size $M$ (the terms in $\rho$ vanish because $A \mathbf{1} = 0$). Every term of $T$ and $T^2$ is a product of labels of its distinct indices, and the probability that $r$ given distinct indices all lie in the subset is the ratio of falling factorials $e_r = (M)_r/(n)_r$. Collecting the terms by their index pattern gives, with $\tau = \operatorname{tr} A$, $s_2 = \sum_{ij} A_{ij}^2$ and $d_2 = \sum_i A_{ii}^2$,

$$
\mathbb{E}_\pi[T] = (e_1 - e_2)\,\tau, \qquad
\mathbb{E}_\pi[T^2] = (e_3 - e_4)\,Q_3 + (e_2 - e_4)\,Q_2 + (e_1 - e_4)\,Q_1,
$$

$$
Q_1 = d_2, \qquad Q_2 = \tau^2 + 2 s_2 - 7 d_2, \qquad Q_3 = 12 d_2 - 2 \tau^2 - 4 s_2,
$$

and $\mathrm{sd}_\pi[E] = \sqrt{\mathbb{E}_\pi[T^2] - \mathbb{E}_\pi[T]^2}/(\rho^2(1-\rho)^2 n^2)$. The trace is $\tau = \sum_k \lambda_k = n\,\mathrm{mpd}$ with $\mathrm{mpd}$ the mean pairwise distance of the pooled sample, and $s_2 = S_2$, so the large-$n$ forms are $\mathbb{E}_\pi[E] \to \mathrm{mpd}/(\rho(1-\rho)\,n)$ and $\mathrm{sd}_\pi[E] \to \sqrt{2 s_2}/(\rho(1-\rho)\,n^2)$ with $s_2$ the sum of squared centered distances; `raddest.reg.energy.energy_null(x, y, law=...)` returns the statistic, these two moments, $z$, and the p-value of the requested law from the one distance matrix, with the spectral diagnostics each law needs (the next paragraphs).

**The laws for the shape, by the spectrum they use.** The null's shape is the law of $Q = \sum_j \mu_j (Z_j^2 - 1)$ with $\mu_j = \lambda_j / \sqrt{2 S_2}$ (so $\operatorname{var} Q = 1$ and $z$ compares with $Q$ directly). Three closed forms approximate it, each using more of the spectrum; `energy_null(x, y, law=...)` returns the requested one's p-value in `p` and the cheaper ones' alongside.

- **Rank-one law** (`'rank_one'`, `p_rank_one`): one term, $\mu_1 (Z_1^2 - 1)$ — for $z = (E - \mathbb{E}_\pi[E])/\mathrm{sd}_\pi[E]$ the variable $1 + \sqrt{2}\,z$ is $\chi^2_1$ and $p = \chi^2_1\mathrm{sf}\,(1 + \sqrt{2}\,z)$. It is the heaviest-tailed member of the family (Székely & Bakirov 2003: among PSD Gaussian quadratic forms in mean-matching units the $\chi^2_1$ tail is the largest), heavier than any Gaussian tail at the same $z$ ($\Pr(z > t) = 2\Phi(-\sqrt{1 + \sqrt{2}\,t})$). Exact when one eigenvalue dominates — the pooled sample is effectively one-dimensional, a ridge or a curve with thin scatter, the typical regression plane ($\lambda_1^2/S_2 = 0.80$–$0.92$ on the ridge families) — and conservative elsewhere: for isotropic samples in $\mathbb{R}^2$, $\mathbb{R}^3$, $\mathbb{R}^4$ the true p-value at a given $z$ is smaller by factors of $10$–$100$ at $10^{-4}$. It needs $S_1$ and $S_2$ only: $O(n^2)$, no matrix product.
- **Three-moment law** (`'three_moment'`, `p_three_moment`): $Q$ as a scaled $\chi^2_d$ with $d = 8/\mathrm{skew}^2$, matching mean, variance and skewness ($\mathrm{skew} = \sqrt{8}\,S_3/S_2^{3/2}$, `d_eff` $= d$). $S_3 = \operatorname{tr} A^3$ is one matrix product (`_spectrum_moments`, float32: the product rounds at about $n\,2^{-24}$ relative, far below what the skewness resolves); no eigendecomposition. Calibrated within $5\%$ down to $p = 10^{-2}$ and within $18\%$ down to $10^{-3}$ on every sample family measured, ridges and isotropic alike; anti-conservative by $9$–$42\%$ at $10^{-4}$ — the far tail of a ridge is heavier than a $\chi^2_d$ of its skewness.
- **Exact quadratic form** (`'quadratic'`, `p_quadratic`): the distribution of $Q$ over all eigenvalues, by Imhof's inversion of its characteristic function (`_qf_sf`): $p = \tfrac12 + \tfrac1\pi \int_0^\infty \sin\theta(t)/(t\rho(t))\,\mathrm{d}t$ with $\theta(t) = \tfrac12 \sum_j \arctan(2t\mu_j) - t(z + \sum_j \mu_j)$ and $\log \rho(t) = \tfrac14 \sum_j \log(1 + 4t^2\mu_j^2)$. For $z \ge 0$, $\theta$ decreases monotonically, so the integrand is an oscillation of local period $2\pi/(z + \sum_j \mu_j)$ under a decaying envelope; it is integrated as one 16-node Gauss–Legendre panel per such period out to where the envelope is below $10^{-12}$ (the integrand is analytic within a panel: against $\chi^2_1\mathrm{sf}$ for one term the ratio is $1 \pm 2\times10^{-8}$; against $4\times10^6$ Monte-Carlo draws for a four-term spectrum $1.000$–$1.004$ from $z = -0.5$ to $4$). The eigenvalues come from the device's or LAPACK's float32 eigendecomposition, which reproduces the float64 quantiles of the law to $5$ digits at $n = 400$ and $2400$. Calibrated within $5\%$ down to $10^{-3}$ and within $15\%$ down to $10^{-4}$ on every family measured. Where the work — panels $\times$ terms — would exceed $2\times10^7$ (the panel count grows with $z$: on a ridge spectrum the stand-in starts at a p-value of about $2\times10^{-18}$ at $n = 10^4$ and $6\times10^{-75}$ at $n = 2400$, and at $n = 400$ only beyond the double-precision range, $z \approx 1200$) the three-moment law stands in, and the result's `quadratic_exact` is False. Cost: the eigendecomposition, $O(n^3)$, plus the inversion on the host.

Two features of the null separate the chi-square-shaped laws from the exact form. In the lower tail a scaled $\chi^2_d$ has no mass below $-\sqrt{d/2}$ (its p-value is $1$ there) while $Q$ has some: on an example-like sample with $d_{\mathrm{eff}} = 1.3$, $P(Q > -0.85) = 0.90$ exactly against $1.00$ from both chi-square laws — for a grid this only smooths weights that are near $1$ anyway. And at $n \approx 60$ the permutation null's skewness and kurtosis fall below the asymptotic prediction ($1.95/5.8$ against $2.30/8.6$ on the ridge), so every asymptotic law is $2$–$3$ times off at $10^{-4}$ there and reliable only to $10^{-3}$.

**The four methods compared.** Times are measured on one machine (numpy: the `energy_null` call or the 200-permutation `energy_test`, one core group; jax: the grid backend's seconds per grid point with 30 permutations, V100) on the example-like ridge at $n = M + N = 800$, $2400$, $10400$; the deviations are the ratio of the permutation null's exceedance to the law's p-value at $n = 400$ over eight sample families (uniform 1-D, the regression ridge, anisotropic Gaussians with axis ratios $10/3/2$, isotropic $2/3/4$-D; $10^6$ permutations each, Monte-Carlo error $0.3\%$/$1\%$/$3\%$/$10\%$):

| Method | Uses | Cost | Time numpy, $n = 800/2400/10400$ | Time jax per grid point | Deviation from the permutation null ($p = 10^{-2}$ / $10^{-3}$ / $10^{-4}$) |
|---|---|---|---|---|---|
| `permutation` | resampling, $P$ splits | $O(n^2 P)$ | $0.01/0.05/0.7$ s ($P = 200$) | $0.000/0.001/0.005$ s | exact; floor $1/(1+P)$ — every grid point below it weighs the same |
| `rank_one` | $S_1$, $S_2$ | $O(n^2)$ | $0.01/0.11/1.7$ s | $0.000/0.001/0.005$ s | ridges $0.77$–$0.89$ / $0.55$–$0.80$ / $0.37$–$0.73$ (conservative); isotropic $0.40$–$0.61$ / $0.08$–$0.27$ / $0.00$–$0.10$ — $10$–$100\times$ conservative |
| `three_moment` | $S_2$, $S_3 = \operatorname{tr} A^3$ | $O(n^3)$, one matmul | $0.02/0.18/3.3$ s | $0.000/0.004/0.23$ s | $0.97$–$1.02$ / $1.06$–$1.18$ / $1.09$–$1.42$ on every family (anti-conservative in the far tail) |
| `quadratic` | all $\lambda_j$ | $O(n^3)$, eigendecomposition + inversion | $0.07/0.59/10$ s | $0.08/0.59/4.2$ s | $0.97$–$1.02$ / $0.94$–$1.03$ / $0.85$–$1.05$ on every family |

A ratio above $1$ is anti-conservative (the law's p-value is too small), below $1$ conservative. How to choose: the permutation test is the only exact one — use it for a test (`confidence_set`) whenever its floor is below the level of interest; for *weights* the floor is the problem (every grid point below it weighs the same), and the question is where the weights carry information: in the body down to about $10^{-3}$, which the three-moment law resolves within $18\%$ everywhere at the price of one matrix product — it is the default weight of the energy grid regressors; the exact quadratic form is for reading p-values down to $10^{-4}$ and costs an eigendecomposition per grid point ($10$ s against $3$ s at $n = 10^4$ on the host, $4$ s against $0.2$ s on the device); the rank-one law is the cheapest and a reliable upper bound on the p-value, exact on a ridge only.

**What was measured, and where.** On raddest's own generators (the flow pair of the example notebook, truth $(k, b, \sigma) = (1.3, 0.1, 0.2)$, $M, N \in \{400, 1000, 4000\}$, 234 pooled samples, $10^5$ permutations each): the closed-form mean and sd match the permutation null to $+0.03\% \pm 0.02$ and $+0.13\% \pm 0.05$ (one measurement's Monte Carlo error is $0.58\%$), at the truth and under shifts of $k$, $b$, $\sigma$ — they are identities of the permutation distribution and hold for any two samples; the predicted skewness and kurtosis match the measured ones within the Monte Carlo error on every pooled sample (regression plane: $2.45$ measured against $2.46$ predicted, kurtosis $9.5$ against $9.7$; flow plane: $2.56$ against $2.56$, $10.2$ against $10.3$), the first eigenvalue carrying $89\%$ and $93\%$ of $S_2$ — both planes are ridges; the rank-one law's p-value agrees with the $10^5$-permutation p-value within a factor $1.4$ from the body down to $10^{-4}$, $7\%$ too small for $p \in [0.1, 0.5)$, $5\%$ too large at $[0.01, 0.1)$, $19$–$31\%$ too large at $[10^{-4}, 10^{-3})$ — conservative in the tail, the direction that matters; the Gaussian tail at the same $z$ is off by $1.5\times$ in the body and orders of magnitude below $0.01$. On the regression plane the closed-form laws rank the grid points exactly as the permutation p-value does wherever that p-value is resolvable (Spearman $1.00$ over a grid of $b$-shifts within the window, $M = 500$ and $2000$, $N = 2000$, $2000$ permutations; $p_{\rm law}/p_{\rm perm} = 0.97$, range $0.86$–$1.07$, in $[0.1, 0.5)$) and keep resolving below the floor, where every permutation p-value is the same $1/(1+P)$ ($z$ from $11$ to $379$ across the $35$ grid points at the floor, Spearman $0.99$ against the shift). The laws guide a grid; `confidence_set` refuses them, since its exactness is the permutation test's.

## 6. The estimator and its covariance

The gradient fit returns $\hat\theta = \arg\min_\theta L_{M,N}(\theta)$ with $L_{M,N}$ the U-statistic loss of Section 3 on one fixed synthetic design (or the average of `n_seeds` designs). Let $L(\theta) = E(P, Q_\theta)$ be its population counterpart and $\theta^\star = \arg\min L$; $\theta^\star$ is the true parameter only if the generator of Section 2 is right, otherwise it is the pseudo-truth of this pair of flows (Section 10). A first-order expansion at $\theta^\star$ gives

$$
\hat\theta - \theta^\star \;\approx\; -H^{-1} G_{M,N}(\theta^\star), \qquad H = \nabla^2 L(\theta^\star),
$$

so that $\mathrm{Cov}(\hat\theta) \approx H^{-1}\, \mathrm{Var}(G_{M,N}(\theta^\star))\, H^{-1}$. The variance of the gradient is a sum of two independent parts, one from each sample, and each is read off the Hoeffding projection of the U-statistic (Hoeffding 1948; van der Vaart 1998, §12.2): the best rank-one approximation of $G$ as a sum of per-point terms. For the data points,

$$
a_i \;=\; 2\,\frac{\mathrm{d}}{\mathrm{d}\theta}\Big[\frac{1}{N}\sum_j \lVert X_i - Y_j(\theta) \rVert\Big] \;=\; \frac{2}{N}\sum_j w_{ij} J_j,
\qquad w_{ij} = \frac{y_j - x_i^{(y)}}{\lVert X_i - Y_j \rVert},
$$

the pull of data point $i$ on $\theta$ through its mean distance to the synthetic sample. For the synthetic points, two pulls meet: the cross term projected onto $y_j$, $(2/M)\sum_i w_{ij} J_j$, and the within-synthetic term projected onto $y_j$, $-(2/(N-1))\sum_{j' \neq j} u_{jj'}(J_j - J_{j'})$ with $u_{jj'} = (y_j - y_{j'})/\lVert Y_j - Y_{j'} \rVert$; the factor $2$ is there because $y_j$ sits in both slots of the order-2 U-statistic. Then

$$
\mathrm{Var}(G_{M,N}(\theta^\star)) \;\approx\; \frac{\mathrm{Cov}(a)}{M} + \frac{\mathrm{Cov}(b)}{N},
\qquad b_j = \frac{2}{M}\Big(\sum_i w_{ij}\Big) J_j - \frac{2}{N-1}\Big(r_j J_j - \sum_{j'} u_{jj'} J_{j'}\Big),\;\; r_j = \sum_{j'} u_{jj'},
$$

to first order in $1/M$ and $1/N$ (the remainder is $O(1/(MN))$). Only the $y$ coordinate of the synthetic points moves with $\theta$, so $J_j = \partial y_j / \partial\theta$ and the $x$ coordinate drops out of $w$ and $u$. `_energy_scores` evaluates these closed forms; they agree with the autodiff definition of $a_i$ and $b_j$ to $10^{-5}$ relative in float32 and the loss gradient equals $\overline{a}$ plus the within-synthetic term to the same accuracy (`TestEnergyLossScores`). Pairs whose float32 squared distance cancels to the floor get zero weight, as they do in the loss gradient, where `jnp.maximum` has zero derivative on the floor branch.

**The sandwich.** `RegressorEnergyGrad.covariance` returns

$$
\hat\Sigma = \hat H^{-1}\Big(\frac{\hat S_{\rm data}}{M} + \frac{\hat S_{\rm sim}}{N}\Big)\hat H^{-1},
\qquad \hat S_{\rm data} = \mathrm{Cov}(a),\;\; \hat S_{\rm sim} = \mathrm{Cov}(b),
$$

with every piece evaluated at $\hat\theta$ on the fitting design (`SandwichCovariance.cov`, `.data`, `.simulation`, `.std`). The form is the M-estimation sandwich (Stefanski & Boos 2002) with the "meat" split by the two samples; the minimum-MMD literature writes the same rate as $C\,(1/M + 1/N)$ assuming the two per-point covariances equal (Briol et al. 2019, Theorem 2), which the split here does not assume. Three rules are measured, not assumed:

- *Evaluate at $\hat\theta$, never at $\theta^\star$.* Along the flattest direction of $L$ ($k$–$b$ with $\mathrm{d}b/\mathrm{d}k \approx -0.77$ on the mock) the realised curvature one standard error away from the minimum is systematically smaller with a heavy lower tail; the sandwich evaluated at the truth overestimates the variance by a median factor of $12$. The Hessian is symmetrized as a safeguard; float32 autodiff leaves it asymmetric at the $10^{-8}$ level.
- *The within-synthetic term carries factor 2 and is not negligible.* Its fluctuation is $O(N^{-1/2})$ (measured $0.851 \to 0.302$ from $N = 1000$ to $8000$, ratio $1.39$–$1.50$ per doubling against $\sqrt{2} = 1.41$); dropping it removes about half of the simulation-side gradient noise.
- *Averaging `n_seeds` designs shrinks the simulation part by $1/\mathrm{n\_seeds}$ and leaves the data part alone.* The data-side score of the averaged loss is the per-point average over designs (the data are shared), while the synthetic side behaves as one design of $\mathrm{n\_seeds} \cdot N$ points (`assemble_sandwich`). The estimator follows the same law: over 100 designs the seed-to-seed sd of the minimizer is $0.065/\sqrt{\mathrm{n\_seeds}}$ in $k$. So the sandwich of a fit at any `n_seeds` follows from one evaluation — `SandwichCovariance.at_n_seeds(K)` keeps the data part and scales the simulation part by $\mathrm{n\_seeds}_{\rm evaluated}/K$ — up to the design noise of one evaluation's Hessian and scores, which `covariance(n_seeds=K)` instead averages by evaluating on $K$ designs. On the example mock at $N = 2000$ the closed form from the single-design fit met the $K$-design evaluation within $8\%$ of every standard error at the single-design estimate and $5\%$ at the $K$-design fit's own minimum ($K = 2$–$20$), and a $20$-design evaluation rescaled to $K = 2$, $4$, $10$ within $4\%$; on the test-suite mock at $N = 150$, whose loss landscape is rougher, within $31\%$ at the same estimate. There the evaluation point matters more than the number of designs: the $K$-design sandwich moves by $15\%$ ($K = 2$) to $47\%$ ($K = 4$) in $k$ between the single-design estimate and the $K$-design fit's minimum, $0.04$–$0.13$ apart in $k$, because the smallest eigenvalue of a design's Hessian drops by a third over that distance — the sandwich is the estimator's only at its own fit's estimate.

`scale` enters the loss as a fixed diagonal map applied to both samples. A common factor scales $\hat H$ and both score arrays alike and leaves $\hat\Sigma$ unchanged (checked in float64 to $10^{-9}$); a non-uniform `scale` weights the features of the distance and so defines a different estimator, which is why `covariance` and `bootstrap` take the scale explicitly (default: none). `fit` records its data digest, estimate, design and optimizer settings as `fit_record_`; `last_fit=True` hands the whole record to either method, and otherwise `check` compares what was passed with the record (`'warn'`, `'raise'`, or `'skip'`), so a sandwich or a bootstrap on another design, other data, or another point than the fit's cannot pass silently.

**Validation** (the example mock, $M = N = 1000$, 200 records, the default float32 path): empirical sd of $\hat\theta$ $0.081 / 0.069 / 0.017$ against the mean sandwich sd $0.084 / 0.069 / 0.016$ (ratios $0.94 / 0.99 / 1.09$, Monte Carlo se $0.09$–$0.11$), the data and simulation sd equal to three digits ($0.059 / 0.049 / 0.011$ each), normal $95\%$ intervals covering $0.955 / 0.945 / 0.935$ (se $0.015$–$0.017$), the Mahalanobis distance against $\chi^2_3$ covering $0.95$, standardized errors with sd $0.97 / 0.98 / 1.05$. One evaluation costs $50$ ms against $1.2$ s for the fit.

## 7. The bootstrap

`RegressorEnergyGrad.bootstrap` refits $\hat\theta$ $B$ times, each replicate on a new dataset and with a fresh synthetic side (its own child seed). The fresh synthetic side is the load-bearing choice. An estimator whose objective uses one fixed synthetic design converges to that design's minimizer $\theta^\star_{\rm design}$, not to $\theta^\star$; a bootstrap that keeps the design across replicates estimates the variance of the estimator *conditional on the design* and yields an interval for $\theta^\star_{\rm design}$. On the mock that conditional interval covered the truth in $21$–$25$ of $26$ records in one flow pair and in $2$–$3$ of $26$ in another, because the fixed design's offset from $\theta^\star$ differs between flow pairs (Section 10). Redrawing the design per replicate carries the simulation part of the variance, and the replicate spread then equals the sandwich (below).

The data of each replicate come from one of two resampling schemes, which differ in what they assume and in where the replicates are centred:

- **Pairs** (`method='pairs'`): the $M$ observed pairs are resampled with replacement (Efron 1979). No model assumption enters; about $63\%$ of a replicate's points are distinct (measured $632 \pm 10$ of $1000$ over $1040$ resamples), and the number of distinct points has no detectable relation to the replicate's deviation (Spearman $\rho = -0.04$–$-0.02$, $p \ge 0.21$). The replicate distribution is centred on the dataset's pseudo-truth $\bar\theta$ (the average of $\hat\theta$ over synthetic draws), which differs from the point estimate $\hat\theta$ by minus the point fit's own simulation offset $\delta_0$: the mean of the replicates minus $\hat\theta$ scatters $0.74 / 0.78 / 0.60$ sd units across records, exactly the simulation part of the sandwich ($0.059 / 0.051 / 0.010$ in $\theta$ units), and regresses on $\hat\theta - \theta_{\rm true}$ with slope $-0.56 / -0.59 / -0.46$ (expected $-\mathrm{Var}_{\rm sim}/\mathrm{Var}_{\rm total} = -0.5$).
- **Parametric** (`method='parametric'`): a new dataset of $M$ pairs is drawn from the fitted model (`sample` at $\hat\theta$). This assumes the model and the flows describe the population, and it centres the replicates on $\hat\theta$ by construction (scatter of the replicate mean $0.165$ sd units, the i.i.d. nominal value).

The width is the same quantity in both: replicate sd $0.082 / 0.067 / 0.016$ (pairs) and $0.085 / 0.070 / 0.015$ (parametric) at $B = 40$, against the sandwich's $0.083 / 0.069 / 0.016$ on the same $26$ records; normal intervals $\hat\theta \pm 1.96\,\mathrm{sd}_{\rm boot}$ cover the truth in $24 / 23 / 24$ (pairs) and $25 / 25 / 25$ (parametric) of $26$ records, within $1.0$–$1.3$ binomial se of $0.95$. Pairs is not slower: $1.34$ s per replicate against $1.29$ s (the resample with ties moves the minimum slightly further from $\hat\theta$, so its refits take $13\%$ more steps). A bootstrap costs $B$ fits — $54$ s at $B = 40$ — against $50$ ms for the sandwich. The method returns the replicates and the normal interval; a percentile interval must be read from recentred replicates for `pairs` (add $\hat\theta - \overline{\theta}_{\rm boot}$), because the raw replicate distribution is shifted by $-\delta_0$, an unknown offset of about $0.7$ sd along the $k$–$b$ ridge.

**The design-averaged estimate.** The pairs replicate mean $\bar\theta_{\rm boot}$ is more than a centring constant: every replicate drew a fresh design, so it averages the $B$ designs of the refits (each on a resampled dataset), and it is the estimate with the simulation part averaged out — the point estimate to report when the simulation part dominates the sandwich. Its error against the truth has two parts in quadrature: the data part of the sandwich (what the $M$ points pin down, unchanged by averaging) and the replicates' own scatter over $\sqrt{B}$ (one simulation standard error per design plus the resampled datasets' scatter, in the same budget). `bootstrap` returns the mean as `BootstrapResult.mean` and this standard error as `mean_std`, from the sandwich's data part on the same design. On the example mock ($N = 2000$, $M = 10000$; data part $0.018$, simulation part $0.040$ in $k$) the $B = 50$ replicate mean has a residual of $0.006$ around the design average and a standard error of $0.019$ against the truth, where the single-design estimate has $0.043$; over 16 datasets with their own flows its rms error was $0.015 / 0.011 / 0.003$ in $(k, b, \sigma)$ against the predicted $0.019 / 0.016 / 0.004$, every $|z| < 1.96$, and it landed closer to the truth than the single-design fit in 15 of the 16 (Section 10). At `n_seeds = K` every replicate is a $K$-design refit and the same formula holds with that replicate std. The parametric replicate mean is centred on the single-design estimate and is no design average: `mean` and `mean_std` are None there.

## 8. The confidence set by test inversion

For every grid point $\theta$ the permutation test of Section 4 compares a fresh synthetic sample from $Q_\theta$ with the data and returns $p(\theta)$ (one-tailed). The confidence set is $\{\theta \in \text{grid} : p(\theta) > \alpha\}$ (`RegressorEnergyPT.confidence_set`). If $\theta$ is the truth and the generator is right, the synthetic sample and the data are independent draws from one law, $p(\theta)$ is uniform on $\{1/(1+P), \dots, 1\}$, and the truth leaves the set with probability at most $\alpha$ for every $M$ and $N$ — exact, with no asymptotics and no refitting. What it is not:

- *It is a joint set over all parameters.* Its one-dimensional axis projections (`lower`, `upper`) are marginal intervals, and marginal intervals from a $95\%$ joint set are wider than an interval built for one parameter: for a $p$-dimensional Gaussian the $95\%$ ellipsoid has half-axis $\sqrt{\chi^2_{p, 0.95}} = 2.80$ sd against $1.96$ sd, a factor $1.43$ at $p = 3$; in addition the omnibus energy test responds to a parameter shift through the energy distance between the two model distributions, a quadratic response whose constant is set by the metric rather than by the Fisher information. On the mock the projections' half-widths were at least $0.31 / 0.25 / 0.08$ against $0.15 / 0.13 / 0.03$ for the bootstrap. Use the set when the degeneracy between parameters is the question (the $k$–$b$ ridge shows up as the set's shape); use the sandwich or the bootstrap for a marginal interval.
- *A slice through $\hat\theta$ is not an interval.* With the other parameters fixed at their estimates the test at $(k, \hat b, \hat\sigma)$ detects the nuisance parameters' own estimation error and cannot tell "$k$ wrong" from "$b$ wrong": $78$ slices covered the true coordinate in $54$–$62\%$ of records. `confidence_set` returns projections, not slices.
- *Only what the grid spans, and only above the p-value floor.* `censored[j]` marks the axes on which the set reaches the grid boundary — widen the grid there; the set is exact only on the grid's resolution; and no p-value falls below $1/(1+P)$, so a grid point that is in the set because $p(\theta) = 1/(1+P) + $ noise is at the limit of what $P$ permutations resolve. On the jax backend the permutation masks are shared across the grid, so neighbouring $p(\theta)$ are positively correlated (each exact on its own), which makes the set smoother along the grid, not smaller.
- *Exact under the generator, not under the flows' error.* A flow misfit shifts $p(\theta)$ at the truth: on the regression plane of the mock the truth was rejected in $4$ of $72$ replicates at $\alpha = 0.05$ (KS against uniform $p = 0.32$); on the $(x_{\rm obs}, x_{\rm err})$ plane of `FlowVI.energy_test`, where the mock's hard-edged uniform errors are what the flow smooths, $5$–$6$ of $72$ with a mean p-value of $0.44 \pm 0.03$ — a $1.5\sigma$ hint at $R = 72$, not a demonstration.

The cost is one synthetic sample and one energy statistic per grid point (no optimizer): about $2$ ms per point at $M = N = 1000$ through the jax grid backend, so a $25^3$ grid is about $6$ s; the numpy backend runs one worker per point.

**The width against $N$.** No `n_seeds` enters the inversion: the set is exact at every $N$, and $N$ sets its width through the test's power — the synthetic sample's noise is inside the null, so several designs pooled are one larger $N$. On the example mock with $M = 2000$ ($21^3$ grid around the estimate, spacing $0.08 / 0.07 / 0.015$ in $(k, b, \sigma)$, jax backend, $200$ permutations, $9$–$28$ s per grid) the axis half-widths were $0.80 / 0.67 / 0.15$ at $N = 100$ and $0.64 / 0.53 / 0.15$ at $N = 250$ (the set filled the grid), $0.56 / 0.42 / 0.13$ at $N = 500$, $0.32 / 0.25 / 0.06$ at $N = 1000$, and $0.12 / 0.11 / 0.03$ at $N = 2000$ and $0.12 / 0.11 / 0.04$ at $N = 4000$ — the data-limited width at the grid's resolution, $2$–$3$ sandwich standard errors in $k$ and $b$ against the Gaussian joint-set factor of $2.8$ — so past $N \approx M$ a larger $N$ buys nothing. Against the sandwich the uncensored half-widths were $4.7$–$7.6$ standard errors at $N = 500$ and $1000$: the omnibus test is that much weaker than a marginal interval (item 1). The p-value at the grid point nearest the truth was $0.76$, $0.10$, $0.22$, $0.52$, $0.96$, $0.54$ over the six $N$ on this one dataset.

## 9. Which method answers which question

| Question | Method | Cost on the mock | Validity |
|---|---|---|---|
| the covariance matrix of $\hat\theta$ | `covariance` (sandwich) | $50$ ms | first-order asymptotics, validated to Monte Carlo error |
| the covariance had the fit averaged `n_seeds` designs | `covariance(...).at_n_seeds(K)` | nothing on top of one sandwich | the design noise of one evaluation, within $10\%$ at $N = 2000$ (Section 6) |
| a marginal interval for one parameter | `bootstrap`, normal interval | $B$ fits ($54$ s at $B = 40$) | pairs: no model assumption; parametric: assumes the fitted model |
| the joint set and the degeneracies between parameters | `confidence_set` | ms per grid point | exact under the generator, on the grid's resolution |
| does the fitted model describe the data | `energy_test` two-tailed | ms | exact permutation test; the flag marks overfitting |

## 10. Limitations

1. **The estimator's limit law is not a theorem for this kernel.** The $\sqrt{n}$-consistency and asymptotic normality of minimum-MMD estimators are proven for smooth kernels (Briol et al. 2019, Theorem 2); the energy kernel $-\lVert x - y \rVert$ is Lipschitz but not differentiable at $x = y$, and the floored U-statistic loss is not covered. The conclusions that theorem would give are obtained here by weaker means — the Hoeffding CLT for the gradient (bounded kernel, finite second moments) and a first-order expansion — and are confirmed by the measurements of Section 6 (ratios $0.94$–$1.09$ over 200 records). The argmin's asymptotics themselves, uniform-in-$\theta$ statements, and the two-sample sandwich's exact constant are established by construction and experiment, not by proof.
2. **The flows' error is not propagated.** Every method conditions on the two fitted flows. The pseudo-truth $\theta^\star$ of a flow pair differs from the true parameter by about $0.15$ sd on the mock (the mean of $\hat\theta - \theta_{\rm true}$ over 200 records is $(-0.011, +0.012, -0.0005)$; the minimizer of the same objective against a $10^5$-point true-model sample moves by the same amount), and it does not shrink with $N$. Only refitting the flows per bootstrap replicate would propagate it; none of the three methods does.
3. **The sandwich is a first-order variance with heavy-tailed scores.** The $\sigma$-scores have excess kurtosis near $10$ (the points with large $\lvert\varepsilon_j \rvert$ pull hardest on $\sigma$), so the per-record sandwich has a spread of about $15\%$ around the realized variance, and the Hessian is evaluated in float32 (symmetrized): the squared distances are exact to float32 rounding, so on the converged estimates of the test-suite mock ($M = 400$, $N = 150$, condition number of $\hat H$ about $150$) the float32 Hessian, scores and sandwich deviate from the float64 evaluation of the same design by $2\times10^{-6}$ to $1.6\times10^{-5}$ in Frobenius norm (standard errors by at most $9\times10^{-6}$), and a $2 \times 10^{-6}$ shift of the evaluation point moves the float32 covariance entries by as much as the float64 ones ($2.6\%$ against $2.7\%$ at the worst entry) — the remaining sensitivity is the sandwich's own, through the $1/d^3$ weights of near-coincident pairs. Under the squared-norm identity in float32 the same comparison gave deviations of $6\%$ in $\hat H$ and $2\%$ in the standard errors, and the shift moved the float32 small entries by $50\%$ against $3\%$ in float64 (item 8 below). The simulation part shrinks as $1/\mathrm{n\_seeds}$; the data part does not.
4. **The pairs bootstrap is not centred on the estimate.** Its replicate distribution is centred on the dataset's pseudo-truth; the normal interval around $\hat\theta$ is the consistent form, and a percentile interval needs the recentring of Section 7. At $B = 40$ the percentile tails are the first–second order statistics and carry that noise; the normal interval with the bootstrap sd is the stable form.
5. **One design per fit.** Every `fit` on one regressor runs on one synthetic design: the regressor's `seed` (a constructor argument, drawn fresh at construction when none is given and recorded as `seed`) fixes it, so two fits on one regressor are identical and two regressors built without a seed differ (one seed authority per regressor). The minimizer of a single design sits about one simulation standard error ($0.7$ sd of the estimator at $M = N = 1000$, where the data and simulation parts of the variance are equal) from the value the estimator averages over designs, and which side it lands on is a property of the design, not a bias of the estimator: on the example mock the design-to-design sd of the fitted $k$ is $0.065$, and one particular design of the example notebook's flow pair sat $2.5$ simulation-sd from the mean of seven others ($2$ sd from the truth in $k$ and $b$ over 26 datasets). A point estimate therefore comes with its interval (`covariance`, `bootstrap`) or with `n_seeds >= 4`, which averages designs; the sandwich is evaluated on the fitting design (`covariance` takes its design from the same seed), because one design-sd away from a design's own minimum its curvature along the flat directions is systematically too small (Section 6). The mean of the pairs-bootstrap replicates is the design average for free — every replicate draws a fresh design (Section 7); `BootstrapResult.mean` with its standard error `mean_std` — and its error against the truth is the data part once $B$ is large enough: its simulation residual is the replicate sd over $\sqrt{B}$, so its standard error is the sandwich's data part and that in quadrature (on the example mock, with the simulation part $2.2$ times the data part, $B = 50$ leaves $0.006$ against $0.018$ in $k$); the parametric replicates are centred on the single-design estimate and do not average it away. The sandwich's simulation part is the design-to-design sd of the minimizer: over 100 designs the measured sd is $0.92$–$1.13$ of it at $N = 1000$, $2000$ and $4000$; from ten designs the measured sd is only rough (on 16 datasets of the example mock the ten-seed scatter came out $0.60$–$0.76$ of the sandwich's value every time: the design offset of a given seed is nearly the same across datasets with similar flows, so a few fixed seeds measure their own scatter, not the estimator's, and no number of datasets corrects it, since they share the seeds). On top of such a block-specific bias the seed-to-seed sd from $K$ designs carries a sampling noise of about $1/\sqrt{2K}$ of itself ($22\%$ at $K = 10$, $10\%$ at $K = 50$): on the example mock at $N = 2000$ the first 10, 20 and 40 seeds gave $0.60$–$0.76$ of the sandwich's simulation part and the next 60 gave $1.05$, while all 100 gave $0.92$–$1.13$ at $N = 1000$, $2000$ and $4000$. The sandwich, one loss evaluation, is the reference; a seed spread from fewer than about 50 designs is not. Over the same 16 datasets the design-averaged estimates land as predicted: the mean of ten fits has rms error $0.019/0.016/0.003$ in $(k, b, \sigma)$ against the predicted $0.022/0.018/0.004$, the pairs-bootstrap mean $0.015/0.011/0.003$ against $0.019/0.016/0.004$ (every $|z| < 1.96$), where the single seed-0 fit sits $0.055/0.042/0.004$ from the truth with a systematic offset of $(-0.052, +0.040)$ — its design's.
6. **The closed-form laws are approximations with a measured range.** The closed-form mean and sd are exact and cheap (`energy_null`); the shape is the Gaussian quadratic form over the spectrum, exact only asymptotically: the rank-one law holds in the ridge regime (predicted skewness $2.3$–$2.8$) and is conservative by factors of $1.5$–$100$ outside it; the three-moment law is calibrated within $18\%$ down to $10^{-3}$ on every family measured and anti-conservative by up to $42\%$ at $10^{-4}$; the exact quadratic form within $15\%$ down to $10^{-4}$ at $n = 400$. The chi-square-shaped laws put no mass below $-\sqrt{d/2}$ in the lower tail; at $n \approx 60$ every asymptotic law is $2$–$3$ times off at $10^{-4}$; nothing is measured below $10^{-4}$. The laws weight a grid; they are not a test.
7. **The energy test's power depends on the axis weights.** The distance weights each axis by its spread, so `scale` decides which alternatives the test sees: on the $(x_{\rm obs}, x_{\rm err})$ plane the raw units make it a one-dimensional test on $x_{\rm obs}$ (power $0.07$ against a $20\%$ error-scale misspecification, $0.99$ with $x_{\rm err}$ weighted up $4\times$), while on the $(x, y)$ plane the raw coordinates already sit near the power peak for $y$-led alternatives ($0.70$ against $0.58$ at unit variance for a $0.05$ shift of $b$) and unit variance buys power against $x$-led ones ($0.58$ against $0.46$). The gradient fit takes the same weights as a numeric vector (`fit(scale=)`, `EnergyLoss`): there the synthetic sample moves with the parameters, so a pooled-sample scale would make the metric depend on them and only a fixed vector is accepted — the tests take it as the preset `scale="unit_variance"` instead, and the jax grid backend computes it per grid point on the device. No scale is best against every alternative; a scale computed from the pooled sample keeps the test exact, one computed from a single sample does not.
8. **Float32 distances.** The jax paths form the squared distances as the squared differences of the coordinates, exact to float32 rounding. The squared-norm identity $\lVert x_i\rVert^2 + \lVert y_j\rVert^2 - 2 x_i \cdot y_j$ costs one matmul less but cancels in float32 for near-coincident points: absolute error about $(\lVert x\rVert^2 + \lVert y\rVert^2)\,2^{-24}$, about $10^{-4}$ at coordinate scale $30$, so a pair closer than $3\times10^{-3}$ computes to $0$ about two thirds of the time and a pair $10^{-2}$ apart is off by $20\%$; the loss floors such a pair and its gradient gives it zero weight, so the identity silently changed which pairs count — on the example mock at $M = 2000$, $N = 500$ the float32 Hessian of the loss deviated from the float64 evaluation of the same design by $3\%$ (standard errors by $17\%$, the small covariance entries by a factor of three), where the difference form agrees to $1.4\times10^{-5}$; the difference form is also no slower (the Hessian takes $0.85$ ms against $1.5$ ms). A user who needs float64 itself: with jax's 64-bit mode on and float64 inputs `energy_distance_jax`, `energy_test_jax`, and `EnergyLoss` follow the dtype ($3\times10^{-9}$ relative against the same reference); the jax grid backend always computes in float32. The float32 path is reproducible within a process and, with `--xla_gpu_autotune_level=0`, across processes.
9. **What was not measured.** One model family (log-linear), one mock, one or two flow pairs, $M = N = 1000$ unless stated; the coverage of the bootstrap at $R = 26$ has a binomial se of $0.04$–$0.06$; the test-inversion set's coverage rests on 26 records; the flow-plane misfit hint needs a few hundred replicates.

## 11. References

- Baringhaus, L. & Franz, C. (2004). On a new multivariate two-sample test. *Journal of Multivariate Analysis* 88, 190–206.
- Briol, F.-X., Barp, A., Girolami, M. & Duncan, A. B. (2019). Statistical inference for generative models with maximum mean discrepancy. arXiv:1906.05944.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics* 7, 1–26.
- Gregory, G. W. (1977). Large sample theory for U-statistics and tests of fit. *The Annals of Statistics* 5.
- Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B. & Smola, A. (2012). A kernel two-sample test. *Journal of Machine Learning Research* 13, 723–773.
- Hoeffding, W. (1948). A class of statistics with asymptotically normal distribution. *Annals of Mathematical Statistics* 19, 293–325.
- Phipson, B. & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology* 9, Article 39.
- Sejdinovic, D., Sriperumbudur, B., Gretton, A. & Fukumizu, K. (2013). Equivalence of distance-based and RKHS-based statistics in hypothesis testing. *The Annals of Statistics* 41.
- Stefanski, L. A. & Boos, D. D. (2002). The calculus of M-estimation. *The American Statistician* 56, 604–614.
- Székely, G. J. & Bakirov, N. K. (2003). Extremal probabilities for Gaussian quadratic forms. *Probability Theory and Related Fields* 126, 184–202.
- Székely, G. J. & Rizzo, M. L. (2013). Energy statistics: a class of statistics based on distances. *Journal of Statistical Planning and Inference* 143, 1249–1272.
- van der Vaart, A. W. (1998). *Asymptotic Statistics*. Cambridge University Press, §12.
