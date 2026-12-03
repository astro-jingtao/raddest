"""Energy-distance based distribution comparison for regression fitting.

The energy distance between two samples ``X`` and ``Y`` is
``E = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||`` (with the Euclidean metric).
It is zero if and only if the two samples come from the same distribution and
grows with their separation, which makes it usable both as a two-sample test
statistic and, being differentiable almost everywhere, as a fitting loss.

Three flavors are provided for the fitting optimizers:

- :func:`energy_test` — a permutation test (numpy, jax-free) returning the test
  statistic and a p-value; used inside grid-search worker processes, where a
  jax import would allocate a GPU context per worker. With
  ``chunk_size``/``chunk_iter`` each distance is estimated on sub-samples
  (the chunked arithmetic of pted 1.4.1's ``pted_chunk_numpy``).
- :func:`energy_distance_jax` — the differentiable jax energy distance used as
  an autodiff loss, plus :func:`construct_energy_loss`, which wires a
  differentiable conditional generator into that loss.
- :func:`energy_test_jax` — the permutation test vectorized in jax (mask
  quadratic form), plus :func:`construct_energy_compare_jax`, which evaluates
  a whole parameter grid in one jax process — the GPU-parallel alternative to
  the multiprocess numpy path.
- :func:`energy_null` — the permutation null in closed form: the exact mean
  and standard deviation of the statistic over the random splits of the pooled
  sample, and a law for the null's shape — the rank-one law, the three-moment
  law, or the exact Gaussian quadratic form (Imhof) — giving a p-value with
  no permutation floor; the grid comparators and the energy grid regressors
  weight a grid by it under a closed-form ``weight`` (the default).

The flavors' statistics are checked against recorded reference values (see
``test/test_energy.py``). The jax flavors compute in float32 — in float64
only when jax's 64-bit mode is on and the inputs are float64; the squared
distances are exact to float32 rounding (:func:`_jax_cdist_sq`), so the
float32 loss, Hessian and scores agree with the float64 evaluation of the
same design to about 1e-5.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Callable, NamedTuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist
from scipy.stats import chi2 as _chi2

from raddest.tools import fresh_seed, grid_noise_draw, sobol_unit_normals


def _jax_cdist_sq(x: jax.Array, y: jax.Array) -> jax.Array:
    """Pairwise squared Euclidean distances between rows of ``x`` and ``y``,
    as the squared differences summed over the features.

    Notes
    -----
    The squared-norm identity ``||x_i||^2 + ||y_j||^2 - 2 x_i . y_j`` (one
    matmul, no ``(nx, ny, d)`` tensor) cancels in float32 for near-coincident
    points: its absolute error is about ``(||x||^2 + ||y||^2) * 2^-24``, so at
    coordinate scale 30 (error about 1e-4) a pair closer than 3e-3 computes
    to a squared distance of 0 about two thirds of the time and a pair 1e-2
    apart is off by about 20%. The loss floors such a pair and its gradient
    gives it zero weight, so the cancellation silently changes which pairs
    count: on the example mock at ``M = 2000, N = 500`` the float32 Hessian
    of :class:`EnergyLoss` under the identity deviates from the float64
    evaluation of the same design by 3% (standard errors by 17%, the small
    covariance entries by a factor of three), and at ``M = 400, N = 150`` by
    2e-5; the difference form agrees with float64 to 1e-5 at both sizes and
    is no slower (the Hessian takes 0.85 ms against 1.5 ms). Its cost is the
    ``(nx, ny, d)`` tensor, ``d`` times the distance matrix, which XLA fuses
    into the elementwise reduction; the planes of this package have
    ``d = 2``. Computing in float64 still needs jax's 64-bit mode, which the
    library does not switch on for the user: set
    ``jax.config.update("jax_enable_x64", True)`` before any jax array is
    created and pass float64 inputs; :func:`energy_distance_jax`,
    :func:`energy_test_jax`, and :class:`EnergyLoss` then compute in float64
    (3e-9 relative against the same reference; without the mode jax itself
    casts every array to float32). The jax grid backend
    (:func:`construct_energy_compare_jax`) always computes in float32,
    whatever the mode.
    """
    return jnp.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)


def _jax_cdist(x: jax.Array, y: jax.Array) -> jax.Array:
    """Pairwise Euclidean distances between rows of ``x`` and rows of ``y``."""
    return jnp.sqrt(jnp.maximum(_jax_cdist_sq(x, y), 0.0))


def energy_distance_jax(x: jax.Array, y: jax.Array) -> jax.Array:
    """Differentiable energy distance between two samples of 2D points.

    Parameters
    ----------
    x : jax.Array
        First sample, shape ``(N, D)``.
    y : jax.Array
        Second sample, shape ``(M, D)``; ``D`` must match ``x``.

    Returns
    -------
    jax.Array
        Scalar energy distance ``2 E||x - y|| - E||x - x'|| - E||y - y'||``,
        kept as a jax array.

    Notes
    -----
    This is the V-statistic form (within-sample means include the zero
    self-distances on the diagonal), matching the recorded pted 1.4.1
    reference statistic exactly. Its gradient with respect to the sample values is NOT finite
    (the derivative of ``sqrt`` at the zero diagonal), so for gradient-based
    fitting use the U-statistic loss built by :func:`construct_energy_loss`
    instead of differentiating this function.
    """
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    d_xx = _jax_cdist(x, x)
    d_yy = _jax_cdist(y, y)
    d_xy = _jax_cdist(x, y)
    return 2.0 * jnp.mean(d_xy) - jnp.mean(d_xx) - jnp.mean(d_yy)


_SQRT_FLOOR = 1e-12


def _energy_distance_u_jax(x: jax.Array, y: jax.Array) -> jax.Array:
    """Gradient-safe U-statistic energy distance (off-diagonal within-blocks).

    Same formula as :func:`energy_distance_jax`, except the within-sample
    means run over off-diagonal pairs only, every ``sqrt`` gets the
    ``_SQRT_FLOOR`` floor, and the constant ``x``-``x`` block is detached —
    so all gradients with respect to ``y`` are finite. The value differs from
    the V-statistic by O(1/N).
    """
    n = x.shape[0]
    m = y.shape[0]
    d_xx = jnp.sqrt(jnp.maximum(_jax_cdist_sq(x, x), _SQRT_FLOOR)) * (
        1.0 - jnp.eye(n, dtype=x.dtype)
    )
    e_xx = jax.lax.stop_gradient(jnp.sum(d_xx) / (n * (n - 1)))

    d_yy = jnp.sqrt(jnp.maximum(_jax_cdist_sq(y, y), _SQRT_FLOOR)) * (
        1.0 - jnp.eye(m, dtype=y.dtype)
    )
    e_yy = jnp.sum(d_yy) / (m * (m - 1))

    d_xy = jnp.sqrt(jnp.maximum(_jax_cdist_sq(x, y), _SQRT_FLOOR))
    e_xy = jnp.mean(d_xy)

    return 2.0 * e_xy - e_xx - e_yy


def energy_distance_numpy(x: np.ndarray, y: np.ndarray) -> float:
    """Numpy energy distance between two samples (worker-safe reference form).

    Parameters
    ----------
    x : np.ndarray
        First sample, shape ``(N, D)``.
    y : np.ndarray
        Second sample, shape ``(M, D)``; ``D`` must match ``x``.

    Returns
    -------
    float
        Scalar energy distance, the same statistic :func:`energy_distance_jax`
        computes.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    z = np.concatenate((x, y), axis=0)
    d = cdist(z, z)
    nx = len(x)
    ny = len(y)
    e_xx = d[:nx, :nx].sum() / nx**2
    e_yy = d[nx:, nx:].sum() / ny**2
    e_xy = d[:nx, nx:].sum() / (nx * ny)
    return float(2 * e_xy - e_xx - e_yy)


_PERM_BLOCK_BYTES = 2**28
# One block of permutations materializes three (block, n) arrays (the
# permutation indices, the membership masks and the masks @ d product); the
# block size keeps them together within this budget.


def _energy_from_block_sums(
    s_xx: np.ndarray, s_yy: np.ndarray, s_xy: np.ndarray, nx: int, ny: int
) -> np.ndarray | np.float64:
    """Energy distance(s) from the within- and cross-block distance sums."""
    return 2 * s_xy / (nx * ny) - s_xx / nx**2 - s_yy / ny**2


def _masked_energy_stats_numpy(d: np.ndarray, nx: int, masks: np.ndarray) -> np.ndarray:
    """Energy distance of every membership mask row, via the mask quadratic form.

    ``masks`` has shape ``(P, n_all)``; row ``p`` is 1 where the pooled point
    joins the first sample (``nx`` ones). The three block sums of a row ``a``
    are ``a @ d @ a``, ``a @ d @ (1 - a)`` and the remainder of ``d.sum()``,
    so all rows cost one ``masks @ d`` matmul instead of a re-indexing of
    ``d`` per permutation. Returns shape ``(P,)``.
    """
    n_all = d.shape[0]
    left = masks @ d
    s_xx = np.einsum("ij,ij->i", left, masks)
    s_xy = np.einsum("ij,ij->i", left, 1.0 - masks)
    s_yy = d.sum() - s_xx - 2 * s_xy
    return _energy_from_block_sums(s_xx, s_yy, s_xy, nx, n_all - nx)


def _permuted_energy_stats(
    d: np.ndarray, nx: int, permutations: int, rng: np.random.Generator
) -> np.ndarray:
    """Energy distances of ``permutations`` random splits of the pooled sample.

    Each split is a random shuffle of the membership pattern (``nx`` ones,
    rest zeros); the permutations are evaluated a block at a time so the
    ``(block, n_all)`` masks and their ``masks @ d`` product stay within
    ``_PERM_BLOCK_BYTES``.
    """
    n_all = d.shape[0]
    block = max(1, _PERM_BLOCK_BYTES // (3 * 8 * n_all))
    split = np.zeros(n_all)
    split[:nx] = 1.0
    stats = np.empty(permutations)
    for start in range(0, permutations, block):
        size = min(block, permutations - start)
        masks = rng.permuted(np.broadcast_to(split, (size, n_all)), axis=1)
        stats[start : start + size] = _masked_energy_stats_numpy(d, nx, masks)
    return stats


def _energy_test_full(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[np.float64, int, int]:
    """Full-sample permutation test on the precomputed pooled distance matrix.

    Returns the observed statistic, the number of permuted statistics at least
    as large, and the number at most as large.
    """
    nx = len(x)
    n_all = z.shape[0]
    ny = n_all - nx
    d = cdist(z, z)

    s_xx = d[:nx, :nx].sum()
    s_yy = d[nx:, nx:].sum()
    s_xy = d[:nx, nx:].sum()
    test_stat = _energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny)

    permuted = _permuted_energy_stats(d, nx, permutations, rng)
    return test_stat, int(np.sum(permuted >= test_stat)), int(np.sum(permuted <= test_stat))


def _energy_test_chunked(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    *,
    chunk_size: int,
    chunk_iter: int,
) -> tuple[float, int, int]:
    """Chunked permutation loop: every statistic is estimated on sub-samples.

    The chunked arithmetic of ``pted.utils.pted_chunk_numpy`` (pted 1.4.1):
    each estimate averages ``chunk_iter`` energy distances of random
    ``chunk_size`` sub-samples, and each permutation shuffles the pooled
    sample before re-estimating.
    """
    nx = len(x)
    n_all = z.shape[0]

    def chunk_estimate(a: np.ndarray, b: np.ndarray) -> float:
        est = 0.0
        for _ in range(chunk_iter):
            idx_a = rng.choice(len(a), size=min(len(a), chunk_size), replace=False)
            idx_b = rng.choice(len(b), size=min(len(b), chunk_size), replace=False)
            est += energy_distance_numpy(a[idx_a], b[idx_b])
        return est / chunk_iter

    test_stat = chunk_estimate(x, y)
    count_ge = 0
    count_le = 0
    for _ in range(permutations):
        zp = z[rng.permutation(n_all)]
        stat = chunk_estimate(zp[:nx], zp[nx:])
        count_ge += stat >= test_stat
        count_le += stat <= test_stat
    return test_stat, count_ge, count_le


class PermutationResolution(NamedTuple):
    """What a permutation count can decide, from :func:`permutation_resolution`:
    the count, the smallest p-value it can return (``p_min``, also the
    smallest level at which the test can reject), and the spacing ``step`` of
    the attainable p-values near that floor."""

    permutations: int
    p_min: float
    step: float


def permutation_resolution(
    *,
    permutations: int | None = None,
    alpha: float | None = None,
    two_tailed: bool = False,
) -> PermutationResolution:
    """The p-value floor of the energy permutation test, in both directions.

    All arguments are keyword-only; exactly one of ``permutations`` and
    ``alpha`` is given. Given ``permutations``, the smallest p-value the test can return is
    ``p_min = 1 / (1 + permutations)`` — the smallest significance level at
    which it can reject — and the attainable p-values near that floor are
    spaced by ``step``: ``1 / (1 + permutations)`` one-tailed, where the
    p-values are ``k / (1 + permutations)`` for ``k = 1 .. permutations + 1``;
    ``2 / (1 + permutations)`` two-tailed, where the p-value doubles the
    smaller tail count but not the ``+1``, so it takes only the odd numerators
    ``1, 3, 5, ..`` (capped at ``1``).

    Given ``alpha``, the smallest ``permutations`` with which the test can
    reject at level ``alpha``, with the ``p_min`` and ``step`` of that count:
    ``19`` at ``alpha = 0.05``, ``9`` at ``0.1``. The count is the same in both
    modes because the floor is; a two-tailed test at that minimal count has
    only one p-value below ``alpha + step``, so raise the count when the
    p-values themselves are to be read, not only the reject/keep decision.
    In two-tailed mode the count is also the one the overfit flag needs: the
    flag fires on a lower-tail p-value, which has the same floor.

    Parameters
    ----------
    permutations : int or None, optional
        The permutation count to describe. Default is None.
    alpha : float or None, optional
        The significance level to reach; strictly between 0 and 1. Default is
        None.
    two_tailed : bool, optional
        Describe the two-tailed p-value instead of the one-tailed one.
        Default is False.

    Returns
    -------
    PermutationResolution
        ``(permutations, p_min, step)``; ``permutations`` is the given count,
        or the smallest count reaching ``alpha``.

    Raises
    ------
    ValueError
        If not exactly one of ``permutations`` and ``alpha`` is given,
        ``permutations`` is negative, or ``alpha`` is not strictly between 0
        and 1.
    """
    if (permutations is None) == (alpha is None):
        raise ValueError("give exactly one of permutations and alpha")
    if alpha is not None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        permutations = max(0, math.ceil(1 / alpha) - 1)
        while 1 / (1 + permutations) > alpha:
            permutations += 1
        while permutations > 0 and 1 / permutations <= alpha:
            permutations -= 1
    elif permutations < 0:
        raise ValueError(f"permutations must be non-negative, not {permutations}")
    p_min = 1 / (1 + permutations)
    return PermutationResolution(int(permutations), p_min, (2 if two_tailed else 1) * p_min)


def _assemble_pvalue(
    test_stat: float,
    count_ge: int,
    count_le: int,
    *,
    permutations: int,
    two_tailed: bool,
    alpha: float,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Permutation p-value from the two tail counts (the formulas of ``pted`` 1.4.1).

    One-tailed: ``(1 + count_ge) / (1 + permutations)``. Two-tailed:
    ``(1 + min(2 min(count_ge, count_le), permutations)) / (1 + permutations)``,
    plus the overfit flag: the observed statistic lies in the lower tail of
    the permutation null at level ``alpha``, i.e. the lower-tail p-value
    ``(1 + count_le) / (1 + permutations)`` is at most ``alpha``. Below
    ``permutation_resolution(alpha=alpha).permutations`` the flag is always
    False; the public tests warn there (:func:`_warn_if_flag_cannot_fire`).
    """
    if not two_tailed:
        return float(test_stat), (1 + count_ge) / (1 + permutations)
    q = min(2 * min(count_ge, count_le), permutations)
    p_value = (1 + q) / (1 + permutations)
    overfit = (1 + count_le) / (1 + permutations) <= alpha
    return float(test_stat), float(p_value), bool(overfit)


def _warn_if_flag_cannot_fire(permutations: int, alpha: float) -> None:
    """UserWarning when the overfit flag cannot fire at ``alpha``: the
    lower-tail p-value is bounded below by ``1 / (1 + permutations)``, so
    fewer than ``permutation_resolution(alpha=alpha).permutations``
    permutations keep the flag False whatever the samples."""
    needed = permutation_resolution(alpha=alpha).permutations
    if permutations < needed:
        warnings.warn(
            f"permutations={permutations} cannot raise the overfit flag at "
            f"alpha={alpha}: the smallest lower-tail p-value is "
            f"1 / (1 + permutations) = {1 / (1 + permutations):.3g} > alpha. "
            f"Use permutations >= {needed} (permutation_resolution gives the count).",
            stacklevel=3,
        )


def _check_scale(scale: ArrayLike | None, n_features: int) -> np.ndarray | None:
    """Validate the per-feature multipliers of ``scale`` (None passes through)."""
    if scale is None:
        return None
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (n_features,):
        raise ValueError(
            f"scale needs one multiplier per feature, shape ({n_features},), not {scale.shape}"
        )
    if not (np.all(np.isfinite(scale)) and np.all(scale > 0)):
        raise ValueError("scale multipliers must be finite and positive")
    return scale


UNIT_VARIANCE = "unit_variance"


def _subset_size_ratios(nx: int, n: int) -> list[float]:
    """``(nx)_r / (n)_r`` for ``r = 0 .. 4``: the ratios of falling factorials
    of a subset of size ``nx`` drawn from ``n`` points, the probabilities
    that ``r`` given distinct points all lie in a random subset."""
    return [math.prod((nx - i) / (n - i) for i in range(r)) for r in range(5)]


def _null_moments_from_sums(
    trace: float, sq_sum: float, diag_sq: float, nx: int, n: int
) -> tuple[float, float]:
    """Mean and standard deviation of the energy distance over the random
    splits of a pooled sample of ``n`` points with ``nx`` in the first sample,
    from three sums of the matrix ``A = -C d C`` (``d`` the pooled distance
    matrix, ``C`` the centering projection): its trace, the sum of its
    squared entries, and the sum of its squared diagonal. The statistic is
    ``a' A a / (rho^2 (1 - rho)^2 n^2)`` with ``a`` the indicator of the
    subset and ``rho = nx / n``; its first two moments follow from the
    probability that the distinct indices of a term of ``a' A a`` and its
    square all lie in the subset (:func:`energy_null` for the formulas)."""
    e = _subset_size_ratios(nx, n)
    rho = nx / n
    quad = trace**2 + 2 * sq_sum - 7 * diag_sq
    cubic = 12 * diag_sq - 2 * trace**2 - 4 * sq_sum
    mean_t = (e[1] - e[2]) * trace
    second_t = (e[3] - e[4]) * cubic + (e[2] - e[4]) * quad + (e[1] - e[4]) * diag_sq
    var_t = second_t - mean_t**2
    denom = rho**2 * (1 - rho) ** 2 * n**2
    return mean_t / denom, math.sqrt(max(var_t, 0.0)) / denom


NULL_LAWS = ("rank_one", "three_moment", "quadratic")
DEFAULT_NULL_LAW = "three_moment"
WEIGHTS = ("permutation", *NULL_LAWS)
DEFAULT_WEIGHT = DEFAULT_NULL_LAW


def check_weight(weight: str) -> None:
    """ValueError unless ``weight`` names a grid weight: the permutation
    p-value or one of the closed-form laws."""
    if weight not in WEIGHTS:
        raise ValueError(f"weight must be one of {WEIGHTS}, not {weight!r}")


def _centered_distances(d: np.ndarray) -> np.ndarray:
    """``A = -C d C``, the negated double-centred pooled distance matrix
    (positive semi-definite for a Euclidean distance matrix); the energy
    distance is ``a' A a`` up to the normalisation of
    :func:`_null_moments_from_sums`."""
    row = d.mean(axis=1)
    return -(d - row[:, None] - row[None, :] + d.mean())


def _spectrum_moments(a: np.ndarray) -> tuple[float, float, float]:
    """``(S2, S3, S4)``, the second, third and fourth power sums of the
    eigenvalues of the symmetric matrix ``a``, from ``B = a a`` through one
    float32 matmul: ``S2 = sum a_ij^2``, ``S3 = sum B_ij a_ij = tr a^3``,
    ``S4 = sum B_ij^2 = tr a^4``. The float32 product rounds at about
    ``n 2^-24`` relative (1e-6 at n = 10^4), far below what the skewness and
    kurtosis it feeds resolve; float64 would cost twice the time."""
    a32 = np.asarray(a, dtype=np.float32)
    b = a32 @ a32
    return float(np.sum(a * a)), float(np.einsum("ij,ij->", b, a32)), float(np.sum(b * b))


def _law_skew(trace_cube: float, sq_sum: float) -> float:
    """Skewness of the asymptotic null, ``sqrt(8) S3 / S2^1.5``."""
    return math.sqrt(8.0) * trace_cube / sq_sum**1.5


def _rank_one_sf(z: ArrayLike) -> ArrayLike:
    """Survival function of the rank-one law: ``1 + sqrt(2) z`` is ``chi2_1``."""
    return _chi2.sf(1.0 + math.sqrt(2.0) * z, 1)


def _three_moment_sf(z: ArrayLike, skew: float) -> ArrayLike:
    """Survival function of the three-moment law: a scaled ``chi2_d`` of the
    null's skewness, ``d = 8 / skew^2``, matching mean, variance and skewness."""
    d = 8.0 / skew**2
    return _chi2.sf(d + math.sqrt(2.0 * d) * z, d)


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)
_QF_WORK = 2e7


def _qf_mu(spectrum: ArrayLike, sq_sum: float) -> np.ndarray:
    """The positive eigenvalues of ``A`` as the coefficients of the
    standardized quadratic form, ``mu_j = lambda_j / sqrt(2 S2)``, largest
    first (the order :func:`_qf_sf` integrates them in)."""
    mu = np.asarray(spectrum, dtype=np.float64)
    return np.sort(mu[mu > 0] / math.sqrt(2.0 * sq_sum))[::-1]


def _qf_sf(z: float, mu: np.ndarray) -> tuple[float, bool]:
    """``P(Q > z)`` for ``Q = sum_j mu_j (Z_j^2 - 1)`` with ``sum mu_j^2 = 1/2``
    (so ``var Q = 1``): the exact asymptotic null of the standardized
    statistic, by Imhof's inversion of its characteristic function, and
    whether the inversion was carried out.

    ``sf(z) = 1/2 + (1/pi) int_0^inf sin(theta(t)) / (t rho(t)) dt``,
    ``theta(t) = 1/2 sum_j arctan(2 t mu_j) - t (z + sum_j mu_j)``,
    ``log rho(t) = 1/4 sum_j log1p(4 t^2 mu_j^2)``.

    For ``z >= 0`` theta decreases monotonically (``theta' <= -z``), so the
    integrand is an oscillation of local period ``2 pi / (z + sum mu_j)``
    under a decaying envelope; the integral is taken as one Gauss-Legendre
    panel of 16 nodes per such period (the integrand is analytic within a
    panel: machine precision per panel), out to the ``t`` where the envelope
    is below 1e-12. Validated against ``chi2.sf`` for one term (ratio
    1.000000) and against 2e7 Monte-Carlo draws for a ridge spectrum at
    n = 400 (0.998-1.000). Where the work would exceed ``n_panels n_terms =
    _QF_WORK`` (2e7) the three-moment law stands in and the second element
    is False; the panel count grows linearly with ``z``, so on a ridge
    spectrum the stand-in starts at a p-value of about 2e-18 at n = 10^4
    and 6e-75 at n = 2400, and at n = 400 only beyond the double-precision
    range (``z`` of about 1200). The result is clipped to [0, 1]: an
    inversion of order 1e-16 can come out as -1e-16 where the tail has long
    vanished.
    """
    mu = np.asarray(mu, dtype=np.float64)
    mu = np.sort(mu[mu > 0])[::-1]
    s = float(mu.sum())
    if z >= 0:
        omega = z + s
    else:
        omega = max(abs(z), abs(z + s), 1.0)
    panel = 2.0 * math.pi / omega
    # t_max: the smallest t with exp(-log rho(t)) / t < 1e-12, by bisection
    lo, hi = 1e-6, 1e7
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if math.exp(-0.25 * np.log1p(4.0 * mid**2 * mu**2).sum()) / mid < 1e-12:
            hi = mid
        else:
            lo = mid
    n_panels = math.ceil(hi * 1.2 / panel)
    if n_panels * mu.size > _QF_WORK:
        s2, s3 = float(np.sum(mu**2)), float(np.sum(mu**3))
        return float(_three_moment_sf(z, math.sqrt(8.0) * s3 / s2**1.5)), False
    edges = np.arange(n_panels + 1) * panel
    mid = 0.5 * (edges[1:] + edges[:-1])
    # the GL nodes of every panel, (n_panels, 16); panels are evaluated in
    # chunks so that one chunk's (panels, nodes, terms) tensor stays bounded
    t = mid[:, None] + 0.5 * panel * _GL_NODES[None, :]
    total = 0.0
    per_chunk = max(1, int(2e7 // (_GL_NODES.size * mu.size)))
    weights = 0.5 * panel * _GL_WEIGHTS
    for c in range(0, n_panels, per_chunk):
        tt = t[c : c + per_chunk]
        arg = 2.0 * tt[:, :, None] * mu[None, None, :]
        theta = 0.5 * np.arctan(arg).sum(axis=2) - tt * (z + s)
        log_rho = 0.25 * np.log1p(arg**2).sum(axis=2)
        integrand = np.sin(theta) * np.exp(-log_rho) / tt
        total += float(np.sum(integrand * weights[None, :]))
    return min(max(0.5 + total / math.pi, 0.0), 1.0), True


def _law_p_value(
    law: str, z: ArrayLike, sq_sum: float, trace_cube: float, spectrum: np.ndarray | None
) -> ArrayLike:
    """The p-value of one closed-form law at the standardized statistic(s)
    ``z``, from the spectral moments (``sq_sum = S2``, ``trace_cube = S3``)
    and, for the quadratic form, the eigenvalues ``spectrum`` of ``A``. A
    quadratic-form p-value beyond the work cap is the three-moment stand-in
    (:func:`_qf_sf`); the grid takes it as is."""
    if law == "rank_one":
        return _rank_one_sf(z)
    if law == "three_moment":
        return _three_moment_sf(z, _law_skew(trace_cube, sq_sum))
    if law == "quadratic":
        mu = _qf_mu(spectrum, sq_sum)
        one = np.asarray([_qf_sf(float(zi), mu)[0] for zi in np.atleast_1d(z)])
        return one if np.ndim(z) else float(one[0])
    raise ValueError(f"law must be one of {NULL_LAWS}, not {law!r}")


def _check_law(law: str) -> None:
    if law not in NULL_LAWS:
        raise ValueError(f"law must be one of {NULL_LAWS}, not {law!r}")


class EnergyNull(NamedTuple):
    """The permutation null of the energy distance in closed form, as
    returned by :func:`energy_null`.

    ``stat`` is the observed energy distance, ``mean`` and ``sd`` the exact
    mean and standard deviation of its permutation null (identities of the
    permutation distribution, holding for any two samples), ``z`` the
    standardized statistic. ``p`` is the p-value of the requested ``law`` and
    the other fields what each law needs: ``p_rank_one`` (always),
    ``p_three_moment`` and ``skew``/``d_eff`` once the third spectral moment
    is known, ``p_quadratic``, ``quadratic_exact``, ``kurtosis`` and
    ``top_share`` once the spectrum is. ``skew`` and ``kurtosis`` are the
    predicted skewness and excess kurtosis of the null (near ``sqrt(8)`` and
    ``12`` when the rank-one law holds, smaller otherwise), ``top_share`` the
    fraction of the spectral second moment in the first eigenvalue,
    ``d_eff`` the degrees of freedom of the three-moment law, ``8 / skew^2``
    (1 under the rank-one law, larger for a wider spectrum), and
    ``quadratic_exact`` whether ``p_quadratic`` is the inversion itself or
    the three-moment law standing in beyond the work cap (then it equals
    ``p_three_moment`` to the float32 agreement of the two routes, about
    1e-5)."""

    stat: float
    mean: float
    sd: float
    z: float
    law: str
    p: float
    p_rank_one: float
    p_three_moment: float | None = None
    p_quadratic: float | None = None
    quadratic_exact: bool | None = None
    skew: float | None = None
    kurtosis: float | None = None
    top_share: float | None = None
    d_eff: float | None = None


def energy_null(
    x: ArrayLike, y: ArrayLike, *, scale: ArrayLike | None = None, law: str = DEFAULT_NULL_LAW
) -> EnergyNull:
    """Closed form of the permutation null of the energy distance between two
    samples: its exact mean and standard deviation, the standardized observed
    statistic, and the p-value of a law for the null's shape — with no
    permutations and no p-value floor.

    Over the random splits of the pooled sample the energy distance is a
    quadratic form ``a' A a`` in the subset indicator ``a``, with
    ``A = -C d C`` the negated, double-centred pooled distance matrix. The
    expectation of ``a' A a`` and of its square follow from the probabilities
    that the distinct indices of each term all lie in the random subset —
    ratios of falling factorials — so the null's mean and sd are two sums
    over ``A`` (:func:`_null_moments_from_sums`), available for the price of
    the distance matrix the test computes anyway and exact for any two
    samples at any size. The *shape* of the null is fixed by the spectrum
    ``lambda_j`` of ``A``: it is the Gaussian quadratic form
    ``Q = sum_j mu_j (Z_j^2 - 1)`` with ``mu_j = lambda_j / sqrt(2 S2)``,
    ``S_k = sum_j lambda_j^k``. Three laws approximate it, by how much of
    the spectrum they use:

    - ``'rank_one'``: ``Q`` as one term — ``1 + sqrt(2) z`` is ``chi2_1``.
      Exact when one eigenvalue carries the spectrum (the pooled sample is a
      ridge, the typical regression plane), conservative (the p-value too
      large) by factors 1.3-30 otherwise, never anti-conservative; the
      heaviest-tailed member of the family (Szekely & Bakirov 2003). Needs
      ``S1`` and ``S2`` only: ``O(n^2)``.
    - ``'three_moment'``: ``Q`` as a scaled ``chi2_d`` with ``d = 8 /
      skew^2``, ``skew = sqrt(8) S3 / S2^1.5`` — mean, variance and skewness
      matched. Calibrated within 15% down to p = 1e-3 on every sample family
      measured (ridges and isotropic alike), 10-20% anti-conservative at
      1e-4 (the far tail of a ridge is heavier than a ``chi2_d`` of its
      skewness). Needs ``S3 = tr A^3``: one matmul, ``O(n^3)`` but no
      eigendecomposition.
    - ``'quadratic'``: the exact distribution of ``Q`` — Imhof's inversion of
      its characteristic function over all eigenvalues (:func:`_qf_sf`).
      Calibrated within 10% down to 1e-4 on every family measured. Where the
      inversion's work cap binds — on a ridge spectrum at a p-value below
      about 2e-18 at n = 10^4 and 6e-75 at n = 2400, at n = 400 only beyond
      the double-precision range — the three-moment law stands in, and the
      result says so (``quadratic_exact=False``). Needs the spectrum: an
      eigendecomposition, ``O(n^3)``.

    The table in ``docs/energy_theory.md`` compares the three with the permutation
    test (cost, measured time, direction and size of the deviation).

    Parameters
    ----------
    x : array_like
        First sample, shape ``(N, D)``.
    y : array_like
        Second sample, shape ``(M, D)``; ``D`` must match ``x``.
    scale : array_like, str or None, optional
        Per-feature multipliers, or the ``"unit_variance"`` preset, as in
        :func:`energy_test`; the null is that of the rescaled statistic.
        Default is None.
    law : {'rank_one', 'three_moment', 'quadratic'}, optional
        Which law's p-value goes in ``p`` (the cheaper laws' p-values and
        the diagnostics they need are computed along the way). Default is
        ``'three_moment'``.

    Returns
    -------
    EnergyNull
        ``stat``, ``mean``, ``sd``, ``z``, ``law``, ``p``, ``p_rank_one``,
        and the further fields as the law needs them (``quadratic_exact``
        with ``'quadratic'``).

    Raises
    ------
    ValueError
        For a bad ``law``, mismatched shapes, non-finite input, an empty
        sample, fewer than 4 pooled points, or a pooled sample without
        spread (the null is a single point).
    """
    _check_law(law)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError(f"x and y must be at least 2D (N, D), not {x.shape} and {y.shape}")
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Input contains NaN or Inf")
    nx, ny = len(x), len(y)
    n = nx + ny
    if nx == 0 or ny == 0:
        raise ValueError("both samples must be non-empty")
    if n < 4:
        raise ValueError(f"the closed-form null needs at least 4 pooled points, not {n}")
    scale = _resolve_scale(scale, x, y)
    if scale is not None:
        x = x * scale
        y = y * scale
    d = cdist(np.concatenate([x, y]), np.concatenate([x, y]))
    centered = _centered_distances(d)
    mean, sd = _null_moments_from_sums(
        float(np.trace(centered)),
        float(np.sum(centered**2)),
        float(np.sum(np.diag(centered) ** 2)),
        nx,
        n,
    )
    if sd == 0:
        raise ValueError("the pooled sample has no spread: the permutation null is a single point")
    s_xx = d[:nx, :nx].sum()
    s_yy = d[nx:, nx:].sum()
    s_xy = d[:nx, nx:].sum()
    stat = float(_energy_from_block_sums(s_xx, s_yy, s_xy, nx, ny))
    z = (stat - mean) / sd
    out = {
        "stat": stat,
        "mean": mean,
        "sd": sd,
        "z": z,
        "law": law,
        "p_rank_one": min(max(float(_rank_one_sf(z)), 0.0), 1.0),
    }
    if law == "rank_one":
        return EnergyNull(p=out["p_rank_one"], **out)
    s2, trace_cube, fourth = _spectrum_moments(centered)
    skew = _law_skew(trace_cube, s2)
    out.update(
        p_three_moment=min(max(float(_three_moment_sf(z, skew)), 0.0), 1.0),
        skew=skew,
        kurtosis=12.0 * fourth / s2**2,
        d_eff=8.0 / skew**2,
    )
    if law == "three_moment":
        return EnergyNull(p=out["p_three_moment"], **out)
    spectrum = np.linalg.eigvalsh(np.asarray(centered, dtype=np.float32)).astype(np.float64)[::-1]
    p_quadratic, quadratic_exact = _qf_sf(z, _qf_mu(spectrum, s2))
    out.update(
        p_quadratic=p_quadratic,
        quadratic_exact=quadratic_exact,
        top_share=float(spectrum[0] ** 2 / s2),
    )
    return EnergyNull(p=out["p_quadratic"], **out)


def is_unit_variance(scale: ArrayLike | None) -> bool:
    """True for the ``"unit_variance"`` preset (:func:`energy_test`), False
    for None or a numeric vector; any other string raises."""
    if not isinstance(scale, str):
        return False
    if scale != UNIT_VARIANCE:
        raise ValueError(
            f"scale must be None, a numeric vector, or '{UNIT_VARIANCE}', not {scale!r}"
        )
    return True


def _resolve_scale(scale: ArrayLike | None, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """``scale`` of the tests resolved to a numeric vector: the preset
    ``"unit_variance"`` is ``1 / std`` of every feature of the pooled sample
    (permutation-invariant, so the test stays exact), None and a numeric
    vector pass through :func:`_check_scale`."""
    if is_unit_variance(scale):
        pooled_std = np.std(np.concatenate([x, y], axis=0), axis=0)
        if np.any(pooled_std == 0):
            raise ValueError(
                "a feature of the pooled sample has zero variance: "
                f"'{UNIT_VARIANCE}' is undefined for it"
            )
        scale = 1.0 / pooled_std
    return _check_scale(scale, x.shape[1])


def _unit_variance(z: jax.Array) -> jax.Array:
    """``z`` with every feature divided by its standard deviation."""
    return z / jnp.std(z, axis=0)


def _grid_scale(
    scale: ArrayLike | None, x_obs: np.ndarray, y_obs: np.ndarray
) -> Callable[[jax.Array], jax.Array]:
    """``scale`` of :func:`construct_energy_compare_jax` as a function applied
    to each grid point's pooled sample on the device: the identity for None,
    ``_unit_variance`` for the preset (computed per grid point, since the
    synthetic sample depends on the parameters), a fixed multiplication for a
    numeric vector. The preset needs a spread in every feature of the
    observed sample; with one, every grid point's pooled sample (the
    synthetic sample joined to the observed one) has it too."""
    if is_unit_variance(scale):
        obs = np.stack([np.asarray(x_obs, dtype=float), np.asarray(y_obs, dtype=float)], axis=1)
        if np.any(np.std(obs, axis=0) == 0):
            raise ValueError(
                "a feature of the observed sample has zero variance: the preset is undefined for it"
            )
        return _unit_variance
    scale = _check_scale(scale, 2)
    if scale is None:
        return lambda z: z
    scale_j = jnp.asarray(scale, dtype=jnp.float32)
    return lambda z: z * scale_j


def _as_jax_float(a: ArrayLike) -> jax.Array:
    """``a`` as a jax array in its own floating dtype: a float input keeps its
    precision (float64 stays float64 under jax's 64-bit mode), anything else
    becomes jax's default float."""
    arr = jnp.asarray(a)
    return arr if jnp.issubdtype(arr.dtype, jnp.floating) else arr.astype(jnp.array(0.0).dtype)


def energy_test(
    x: ArrayLike,
    y: ArrayLike,
    permutations: int = 200,
    rng: np.random.Generator | None = None,
    *,
    scale: ArrayLike | None = None,
    chunk_size: int | None = None,
    chunk_iter: int | None = None,
    two_tailed: bool = False,
    alpha: float = 0.05,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Two-sample permutation test on the energy distance (numpy, jax-free).

    The energy distance is not invariant to the units of the features: an
    axis that spans a wider range dominates the distances, so the test looks
    mostly at that axis. ``scale`` rescales the features before the distances
    are taken (see the parameter below).

    The pooled distance matrix is computed once; every permutation is a
    membership mask and its statistic is the mask quadratic form
    ``masks @ d``, evaluated a block of permutations per matmul (the same
    statistic, permutation scheme, and p-value formulas as ``pted.pted`` in
    pted 1.4.1).
    One-tailed (default), the p-value is the right-tail fraction
    ``(1 + #{permuted stats >= observed stat}) / (1 + permutations)``: small
    when the samples differ. Two-tailed, the p-value doubles the smaller tail
    and a third value, the overfit flag, is returned: True when the statistic
    falls in the lower tail of the permutation null at level ``alpha`` — the
    two samples are closer than random splits of the pooled sample, the
    signature of a generator that reproduces the data it was fitted on.

    With ``chunk_size``/``chunk_iter`` given, each energy distance (observed
    and permuted) is instead *estimated* on random sub-samples of
    ``chunk_size`` points per sample, averaged over ``chunk_iter`` draws —
    the chunked mode of pted 1.4.1 (``pted_chunk_numpy``), useful for large
    samples: the per-estimate cost drops from O(n^2) to
    O(chunk_size^2 * chunk_iter). The permutation test stays exact; only its
    sensitivity to the difference between the samples decreases.

    Parameters
    ----------
    x : array_like
        First sample, shape ``(N, D)``.
    y : array_like
        Second sample, shape ``(M, D)``; ``D`` must match ``x``.
    permutations : int, optional
        Number of permutations. The smallest p-value is ``1 / (1 +
        permutations)`` (0.005 at the default); :func:`permutation_resolution`
        gives the floor and the spacing of the attainable p-values for any
        count, and the smallest count reaching a given ``alpha``. Default is
        200.
    rng : numpy.random.Generator, optional
        Generator used for the permutations. A fresh default generator is used
        when None. Default is None.
    scale : array_like, str or None, optional
        One positive multiplier per feature, shape ``(D,)``, applied to both
        samples before the distances; the returned statistic is the energy
        distance of the rescaled points. The preset ``"unit_variance"`` is
        ``1 / std`` of every feature of the pooled sample, so each feature
        enters with unit variance. A common factor on all features leaves the
        p-value unchanged (the statistic and every permutation scale
        together), so only the relative weights matter, and a scale computed
        from the pooled sample (the preset included) keeps the test exact
        because it is itself permutation-invariant. None applies no scaling.
        Default is None.
    chunk_size : int or None, optional
        Number of points per sub-sample in chunked estimation; must be given
        together with ``chunk_iter``, and left as None for the full-sample
        computation. Default is None.
    chunk_iter : int or None, optional
        Number of chunked estimates averaged per energy distance. Default is
        None.
    two_tailed : bool, optional
        Two-tailed p-value plus the overfit flag instead of the one-tailed
        p-value. Default is False.
    alpha : float, optional
        Lower-tail level of the overfit flag (two-tailed mode only). The
        flag needs ``permutations >= 1 / alpha - 1`` (19 at the default
        alpha; :func:`permutation_resolution` gives the count for any
        ``alpha``); fewer permutations draw a UserWarning and the flag stays
        False. Default is 0.05.

    Returns
    -------
    test_stat : float
        Energy distance between ``x`` and ``y``.
    p_value : float
        Permutation p-value; one-tailed (small when the samples differ), or
        two-tailed when ``two_tailed`` (small also when the samples are too
        similar).
    overfit : bool
        Only with ``two_tailed``: True when ``test_stat`` lies in the lower
        tail of the permutation null at level ``alpha``.

    Raises
    ------
    ValueError
        If ``alpha`` is not strictly between 0 and 1 (two-tailed mode).

    Warns
    -----
    UserWarning
        In two-tailed mode, when ``permutations < 1 / alpha - 1``: the
        lower-tail p-value cannot reach ``alpha``, so the flag cannot fire.
    """
    if two_tailed and not 0 < alpha < 1:
        raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
    if two_tailed:
        _warn_if_flag_cannot_fire(permutations, alpha)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError(f"x and y must be at least 2D (N, D), not {x.shape} and {y.shape}")
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Input contains NaN or Inf")
    scale = _resolve_scale(scale, x, y)
    if (chunk_size is None) != (chunk_iter is None):
        raise ValueError(
            "chunk_size and chunk_iter must be given together for chunked "
            "estimation, or both left as None"
        )

    if rng is None:
        rng = np.random.default_rng()

    if scale is not None:
        x = x * scale
        y = y * scale
    z = np.concatenate((x, y), axis=0)

    if chunk_size is None:
        test_stat, count_ge, count_le = _energy_test_full(x, y, z, permutations, rng)
    else:
        test_stat, count_ge, count_le = _energy_test_chunked(
            x, y, z, permutations, rng, chunk_size=chunk_size, chunk_iter=chunk_iter
        )

    return _assemble_pvalue(
        test_stat, count_ge, count_le, permutations=permutations, two_tailed=two_tailed, alpha=alpha
    )


def _permutation_masks(n: int, nx: int, permutations: int, seed: int) -> jax.Array:
    """Membership masks of ``permutations`` pooled-sample permutations.

    Row ``p`` is 1 where permutation ``p`` assigns the pooled point to the
    first sample (size ``nx``) and 0 elsewhere, shape ``(permutations, n)``.
    """
    keys = jax.random.split(jax.random.PRNGKey(seed), permutations)
    perms = jax.vmap(lambda k: jax.random.permutation(k, n))(keys)
    return (perms < nx).astype(jnp.float32)


def _split_masks(nx: int, n: int, dtype: jax.dtypes.DTypeLike) -> jax.Array:
    """The membership mask of the observed split: 1 for the first ``nx`` of
    the ``n`` pooled points, 0 for the rest."""
    return jnp.concatenate([jnp.ones(nx, dtype=dtype), jnp.zeros(n - nx, dtype=dtype)])


def _energy_stats_from_left(
    left: jax.Array, eye_masks: jax.Array, total: jax.Array, nx: int
) -> jax.Array:
    """Energy distances of the splits in ``eye_masks`` from their masked
    quadratic forms ``left = eye_masks @ d`` with the pooled distance matrix
    ``d`` and its total ``sum d``: ``S_ab = sum_ij a_i d_ij b_j`` gives the
    within and between sums of every split at once, never by re-indexing
    the matrix."""
    n = eye_masks.shape[1]
    ny = n - nx
    s_xx = jnp.sum(left * eye_masks, axis=1)
    s_xy = jnp.sum(left * (1.0 - eye_masks), axis=1)
    s_yy = total - s_xx - 2 * s_xy
    return 2 * s_xy / (nx * ny) - s_xx / nx**2 - s_yy / ny**2


def _masked_energy_stats(d: jax.Array, nx: int, masks: jax.Array) -> jax.Array:
    """Energy distance of the observed split plus every permuted split.

    Each statistic is computed from the pooled distance matrix ``d`` via the
    mask quadratic form (one matmul for all permutations at once).
    """
    eye_masks = jnp.concatenate([_split_masks(nx, d.shape[0], d.dtype)[None], masks], axis=0)
    left = eye_masks @ d  # (1 + P, n)
    return _energy_stats_from_left(left, eye_masks, jnp.sum(d), nx)  # row 0: observed


def check_batch_size(batch_size: int | None) -> int | None:
    """``batch_size`` as a positive python int, or None for the whole-matrix
    path."""
    if batch_size is None:
        return None
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int or None, not {batch_size!r}")
    return int(batch_size)


def _pad_rows(z: jax.Array, batch_size: int) -> tuple[jax.Array, jax.Array, int, int]:
    """``z`` extended to a whole number of blocks of rows — of
    ``batch_size`` each, or of all the rows when ``batch_size`` is larger —
    by repeating its first row; with the validity mask of the padded rows (1
    for a real point, 0 for padding), the block size and the block count.
    Every slab touching a padded point is zeroed, so the padding changes no
    sum."""
    n = z.shape[0]
    b = min(batch_size, n)
    n_blocks = -(-n // b)
    pad = n_blocks * b - n
    z_padded = jnp.concatenate([z, jnp.repeat(z[:1], pad, axis=0)], axis=0) if pad else z
    return z_padded, (jnp.arange(n_blocks * b) < n).astype(z.dtype), b, n_blocks


def _pad_cols(masks: jax.Array, n_padded: int) -> jax.Array:
    """``masks`` ``(P, n)`` extended with zero columns to the padded pooled
    size, so the block products line up with the padded slabs."""
    pad = n_padded - masks.shape[1]
    return jnp.pad(masks, ((0, 0), (0, pad))) if pad else masks


def _blocked_slab(
    i: jax.Array, z_padded: jax.Array, valid: jax.Array, b: int
) -> tuple[jax.Array, jax.Array]:
    """Row block ``i`` of the pooled distance matrix as a ``(b, n_padded)``
    slab, zeroed where either point is padding, and the validity mask of
    its rows."""
    z_i = jax.lax.dynamic_slice(z_padded, (i * b, 0), (b, z_padded.shape[1]))
    valid_i = jax.lax.dynamic_slice(valid, (i * b,), (b,))
    return _jax_cdist(z_i, z_padded) * valid[None, :] * valid_i[:, None], valid_i


def _masked_energy_stats_blocked(
    z: jax.Array, eye_masks: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """:func:`_masked_energy_stats` without the whole distance matrix: the
    form ``eye_masks @ d`` is accumulated over row blocks of ``batch_size``
    pooled points (one ``(1 + P, b) @ (b, n)`` product per block, the same
    ``n^2 (1 + P)`` work as whole), holding one slab at a time. Returns the
    accumulated ``left`` ``(1 + P, n)`` and the total ``sum d``."""
    z_padded, valid, b, n_blocks = _pad_rows(z, batch_size)
    eye_padded = _pad_cols(eye_masks, z_padded.shape[0])

    def block(left: jax.Array, i: jax.Array) -> tuple[jax.Array, jax.Array]:
        d_ij, _ = _blocked_slab(i, z_padded, valid, b)
        eye_i = jax.lax.dynamic_slice(eye_padded, (0, i * b), (eye_padded.shape[0], b))
        return left + eye_i @ d_ij, jnp.sum(d_ij)

    left, totals = jax.lax.scan(block, jnp.zeros_like(eye_padded), jnp.arange(n_blocks))
    return left[:, : eye_masks.shape[1]], jnp.sum(totals)


def _null_moments_from_sums_jax(
    trace: jax.Array, sq_sum: jax.Array, diag_sq: jax.Array, nx: int, n: int
) -> tuple[jax.Array, jax.Array]:
    """The jax form of :func:`_null_moments_from_sums` (``nx`` and ``n`` are
    static, so the subset-size ratios are python floats)."""
    e = _subset_size_ratios(nx, n)
    rho = nx / n
    quad = trace**2 + 2 * sq_sum - 7 * diag_sq
    cubic = 12 * diag_sq - 2 * trace**2 - 4 * sq_sum
    mean_t = (e[1] - e[2]) * trace
    second_t = (e[3] - e[4]) * cubic + (e[2] - e[4]) * quad + (e[1] - e[4]) * diag_sq
    var_t = jnp.maximum(second_t - mean_t**2, 0.0)
    denom = rho**2 * (1 - rho) ** 2 * n**2
    return mean_t / denom, jnp.sqrt(var_t) / denom


def _null_moments_jax(d: jax.Array, nx: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The jax form of :func:`_null_moments_from_sums` on a pooled distance
    matrix: the mean and sd of the energy distance over the random splits
    with ``nx`` points in the first sample (``nx`` and the pooled size are
    static, so the subset-size ratios are python floats), followed by the
    negated double-centred matrix ``A`` and the sum of its squared entries
    ``S2``, which the closed-form laws need. A pooled sample without spread
    gives sd 0 and a NaN or infinite ``z`` downstream."""
    n = d.shape[0]
    row_mean = jnp.mean(d, axis=1)
    centered = -(d - row_mean[:, None] - row_mean[None, :] + jnp.mean(d))
    trace = jnp.trace(centered)
    sq_sum = jnp.sum(centered**2)
    diag_sq = jnp.sum(jnp.diag(centered) ** 2)
    mean, sd = _null_moments_from_sums_jax(trace, sq_sum, diag_sq, nx, n)
    return mean, sd, centered, sq_sum


def _pooled_stats_blocked(
    z: jax.Array, nx: int, masks: jax.Array | None, batch_size: int, weight: str
) -> jax.Array:
    """:func:`_grid_point_output`'s statistic and closed-form moments of one
    pooled sample without holding the distance matrix whole: the row means
    and the total of ``d`` first, then the negated double-centred matrix
    ``A`` rebuilt slab by slab (``A_ij = -(d_ij - row_i - row_j + g)``) for
    the form ``eye_masks @ d`` and the sums the laws need — ``tr A``,
    ``sum A_ii^2``, ``S2 = sum A^2``, and ``S3 = tr A^3 = sum_ij (A^2)_ij
    A_ij`` with every row block of ``A^2`` built from the slabs of ``A``
    (``(A^2)_I = sum_J A_IJ A_J``, the ``n^3`` work of the whole product
    spread over ``(batch_size, n)`` slabs, each slab of ``A`` rebuilt where
    it is used). Nothing larger than a few ``(batch_size, n)`` slabs and the
    ``(1 + P, n)`` accumulation is held. Returns what
    :func:`_grid_point_output` returns under ``weight`` ('permutation',
    'rank_one' or 'three_moment')."""
    n = z.shape[0]
    m0 = _split_masks(nx, n, z.dtype)
    eye_masks = jnp.concatenate([m0[None], masks], axis=0) if weight == "permutation" else m0[None]
    if weight == "permutation":
        left, total = _masked_energy_stats_blocked(z, eye_masks, batch_size)
        return _energy_stats_from_left(left, eye_masks, total, nx)

    z_padded, valid, b, n_blocks = _pad_rows(z, batch_size)
    eye_padded = _pad_cols(eye_masks, z_padded.shape[0])
    zero = jnp.zeros((), dtype=z.dtype)

    def row_sums(i: jax.Array) -> tuple[jax.Array, jax.Array]:
        d_ij, _ = _blocked_slab(i, z_padded, valid, b)
        return jnp.sum(d_ij, axis=1), jnp.sum(d_ij)

    rows, totals = jax.lax.map(row_sums, jnp.arange(n_blocks))
    total = jnp.sum(totals)
    g = total / n**2
    row_mean = jnp.concatenate(
        [rows.reshape(-1)[:n] / n, jnp.zeros(n_blocks * b - n, dtype=z.dtype)]
    )
    want_cube = weight == "three_moment"

    def centered_slab(i: jax.Array, d_ij: jax.Array, valid_i: jax.Array) -> jax.Array:
        row_i = jax.lax.dynamic_slice(row_mean, (i * b,), (b,))
        return -(d_ij - row_i[:, None] - row_mean[None, :] + g) * valid[None, :] * valid_i[:, None]

    def slab(i: jax.Array) -> jax.Array:
        d_ij, valid_i = _blocked_slab(i, z_padded, valid, b)
        return centered_slab(i, d_ij, valid_i)

    def cube_of_slab(i: jax.Array, a_i: jax.Array) -> jax.Array:
        def over_j(acc: jax.Array, j: jax.Array) -> tuple[jax.Array, None]:
            a_ij = jax.lax.dynamic_slice(a_i, (0, j * b), (b, b))
            return acc + a_ij @ slab(j), None

        a2_i, _ = jax.lax.scan(over_j, jnp.zeros_like(a_i), jnp.arange(n_blocks))
        return jnp.sum(a2_i * a_i)

    def block(carry: tuple[jax.Array, ...], i: jax.Array) -> tuple[tuple[jax.Array, ...], None]:
        left, trace, diag_sq, sq_sum, cube = carry
        d_ij, valid_i = _blocked_slab(i, z_padded, valid, b)
        eye_i = jax.lax.dynamic_slice(eye_padded, (0, i * b), (eye_padded.shape[0], b))
        left = left + eye_i @ d_ij
        a_ij = centered_slab(i, d_ij, valid_i)
        diag = jnp.diagonal(jax.lax.dynamic_slice(a_ij, (0, i * b), (b, b)))
        trace = trace + jnp.sum(diag)
        diag_sq = diag_sq + jnp.sum(diag**2)
        sq_sum = sq_sum + jnp.sum(a_ij**2)
        if want_cube:
            cube = cube + cube_of_slab(i, a_ij)
        return (left, trace, diag_sq, sq_sum, cube), None

    (left, trace, diag_sq, sq_sum, cube), _ = jax.lax.scan(
        block, (jnp.zeros_like(eye_padded), zero, zero, zero, zero), jnp.arange(n_blocks)
    )
    stat = _energy_stats_from_left(left[:, :n], eye_masks, total, nx)[0]
    mean, sd = _null_moments_from_sums_jax(trace, sq_sum, diag_sq, nx, n)
    if weight == "rank_one":
        return jnp.stack([stat, mean, sd])
    return jnp.stack([stat, mean, sd, sq_sum, cube])


def _grid_masks(weight: str, n: int, nx: int, permutations: int, seed: int) -> jax.Array | None:
    """The permutation masks shared by the grid under ``weight='permutation'``
    (one set on purpose: each grid point's p-value is exact against these
    shared splits, and per-point masks raise the per-grid-point cost by
    28-61% without a measurable reduction of the fit's spread across noise
    seeds); None under a closed-form law, which permutes nothing."""
    if weight != "permutation":
        return None
    return _permutation_masks(n, nx, permutations, seed)


def _grid_point_output(
    inputs: tuple[jax.Array, jax.Array, jax.Array],
    *,
    func_x2y_jax: Callable,
    x_gen_j: jax.Array,
    x_obs_gen_j: jax.Array,
    y_kdt_j: jax.Array,
    y_err_kdt_j: jax.Array,
    y_fill: jax.Array,
    y_min: float,
    y_max: float,
    obs_2d: jax.Array,
    scale_fn: Callable[[jax.Array], jax.Array],
    weight: str,
    masks: jax.Array | None,
    permutations: int,
    batch_size: int | None = None,
) -> jax.Array:
    """One grid point of :func:`construct_energy_compare_jax`: the synthetic
    sample at ``params`` (the recipe of :class:`EnergyLoss`) and its scaled
    pooled distance matrix; under ``weight='permutation'`` the statistic with
    its permutation p-value ``(stat, p)``; under a closed-form law the
    statistic with what the host needs for its p-value
    (:func:`_grid_law_p_values`): ``(stat, mean, sd)`` for ``'rank_one'``,
    plus ``S2`` and ``S3 = tr A^3`` (one device matmul) for
    ``'three_moment'``, plus ``S2`` and the spectrum of ``A`` for
    ``'quadratic'`` — the device's float32 eigendecomposition, whose
    eigenvalues reproduce the float64 quantiles of the quadratic form to 5
    digits at n = 400 and 2400. With ``batch_size`` the matrix is never held
    whole (:func:`_pooled_stats_blocked`; not for ``'quadratic'``)."""
    params, eps_scatter, eps_obs = inputs
    y_pred = func_x2y_jax(x_gen_j, params, eps_scatter)
    y_pred = jnp.clip(y_pred, y_min, y_max)
    y_pred = jnp.nan_to_num(y_pred, nan=y_fill)
    y_err_matched = match_y_err_jax(y_pred, y_kdt_j, y_err_kdt_j)
    gen_2d = jnp.stack([x_obs_gen_j, y_pred + eps_obs * y_err_matched], axis=1)
    z = scale_fn(jnp.concatenate([gen_2d, obs_2d], axis=0))
    nx = x_gen_j.shape[0]
    if batch_size is not None:
        out = _pooled_stats_blocked(z, nx, masks, batch_size, weight)
        if weight != "permutation":
            return out
        count = jnp.sum(out[1:] >= out[0])
        return jnp.stack([out[0], (1 + count) / (1 + permutations)])
    d = _jax_cdist(z, z)
    if weight == "permutation":
        stats = _masked_energy_stats(d, nx, masks)
        count = jnp.sum(stats[1:] >= stats[0])
        return jnp.stack([stats[0], (1 + count) / (1 + permutations)])
    stat = _masked_energy_stats(d, nx, jnp.zeros((0, z.shape[0]), d.dtype))[0]
    mean, sd, centered, sq_sum = _null_moments_jax(d, nx)
    if weight == "rank_one":
        return jnp.stack([stat, mean, sd])
    if weight == "three_moment":
        trace_cube = jnp.sum((centered @ centered) * centered)
        return jnp.stack([stat, mean, sd, sq_sum, trace_cube])
    spectrum = jnp.linalg.eigvalsh(centered)[::-1]
    return jnp.concatenate([jnp.stack([stat, mean, sd, sq_sum]), spectrum])


def _grid_law_p_values(weight: str, out: np.ndarray) -> np.ndarray:
    """``(G, 2)`` ``(stat, p)`` rows in float64 from the device output of
    :func:`_grid_point_output` under a closed-form law: the p-values of
    :func:`energy_null` for the law, computed on the host from the moments
    and, for ``'quadratic'``, the spectrum each grid point carries."""
    stat, mean, sd = out[:, 0], out[:, 1], out[:, 2]
    z = (stat - mean) / sd
    if weight == "rank_one":
        p = np.asarray(_rank_one_sf(z), dtype=float)
    elif weight == "three_moment":
        skew = np.sqrt(8.0) * out[:, 4] / out[:, 3] ** 1.5
        d_eff = 8.0 / skew**2
        p = _chi2.sf(d_eff + np.sqrt(2.0 * d_eff) * z, d_eff)
    elif weight == "quadratic":
        p = np.array(
            [
                _law_p_value("quadratic", float(zi), float(row[3]), 0.0, row[4:])
                for zi, row in zip(z, out)
            ]
        )
    else:
        raise ValueError(f"weight must be 'permutation' or one of {NULL_LAWS}, not {weight!r}")
    # scipy's sf can return -1e-16 where the tail has vanished; a weight
    # must not be negative
    return np.column_stack([stat, np.clip(p, 0.0, 1.0)])


@partial(jax.jit, static_argnames=("permutations", "batch_size"))
def _energy_test_jax_kernel(
    x: jax.Array, y: jax.Array, permutations: int, seed: int, batch_size: int | None
) -> jax.Array:
    """Observed statistic and the two tail counts of :func:`energy_test_jax` in
    one jitted call: compiled once per sample shapes, permutation count and
    ``batch_size``."""
    z = jnp.concatenate([x, y], axis=0)
    masks = _permutation_masks(z.shape[0], x.shape[0], permutations, seed)
    eye_masks = jnp.concatenate(
        [_split_masks(x.shape[0], z.shape[0], z.dtype)[None], masks], axis=0
    )
    if batch_size is None:
        d = _jax_cdist(z, z)
        left, total = eye_masks @ d, jnp.sum(d)
    else:
        left, total = _masked_energy_stats_blocked(z, eye_masks, batch_size)
    stats = _energy_stats_from_left(left, eye_masks, total, x.shape[0])
    count_ge = jnp.sum(stats[1:] >= stats[0])
    count_le = jnp.sum(stats[1:] <= stats[0])
    return jnp.stack([stats[0], count_ge, count_le])


def energy_test_jax(
    x: ArrayLike,
    y: ArrayLike,
    *,
    permutations: int = 200,
    seed: int | None = None,
    scale: ArrayLike | None = None,
    two_tailed: bool = False,
    alpha: float = 0.05,
    batch_size: int | None = None,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Vectorized two-sample permutation test on the energy distance (jax).

    Same statistic, permutation scheme, and p-value definition (including the
    two-tailed mode and its overfit flag) as :func:`energy_test`, computed on
    the jax default device with the
    permutations batched through a mask quadratic form instead of a python
    loop over matrix re-indexing. Used by the jax backend of the energy
    grid-search regressor; standalone use gives a fast single-pair test.

    Parameters
    ----------
    x : array_like
        First sample, shape ``(N, D)``.
    y : array_like
        Second sample, shape ``(M, D)``; ``D`` must match ``x``.
    permutations : int, optional
        Number of permutations; the p-value floor is ``1 / (1 + permutations)``
        as in :func:`energy_test` (:func:`permutation_resolution`). Default is
        200.
    seed : int or None, optional
        Seed of the permutation draws; None draws fresh randomness. Default
        is None.
    scale : array_like, str or None, optional
        Per-feature multipliers applied to both samples before the distances,
        or the ``"unit_variance"`` preset, as in :func:`energy_test` (the
        preset is computed in float64 before the float32 distances). Default
        is None.
    two_tailed : bool, optional
        Two-tailed p-value plus the overfit flag, as in :func:`energy_test`.
        Default is False.
    alpha : float, optional
        Lower-tail level of the overfit flag (two-tailed mode only); the
        ``permutations >= 1 / alpha - 1`` requirement and its warning are as
        in :func:`energy_test`. Default is 0.05.
    batch_size : int or None, optional
        Row block of the pooled distance matrix. None (the default) holds
        the whole ``(n, n)`` matrix on the device at once (``4 n^2`` bytes
        in float32: 0.4 GB at n = 10400, 3.6 GB at n = 30000); given, the
        mask forms are accumulated over ``(batch_size, n)`` slabs and
        nothing larger than a slab is held, with the same statistic and
        p-value to float32 roundoff. Default is None.

    Returns
    -------
    test_stat : float
        Energy distance between ``x`` and ``y``.
    p_value : float
        Permutation p-value; one-tailed or two-tailed as requested.
    overfit : bool
        Only with ``two_tailed``: the statistic lies in the lower tail of the
        permutation null at level ``alpha``.

    Notes
    -----
    Computed in float32, or in float64 when jax's 64-bit mode is on and the
    inputs are float64 (:func:`_jax_cdist_sq`).
    """
    if two_tailed and not 0 < alpha < 1:
        raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
    if two_tailed:
        _warn_if_flag_cannot_fire(permutations, alpha)
    x = _as_jax_float(x)
    y = _as_jax_float(y)
    if x.ndim < 2 or y.ndim < 2:
        raise ValueError(f"x and y must be at least 2D (N, D), not {x.shape} and {y.shape}")
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x and y must have the same feature shape, not {x.shape} and {y.shape}")
    scale = _resolve_scale(scale, np.asarray(x), np.asarray(y))
    if scale is not None:
        scale = jnp.asarray(scale, dtype=x.dtype)
        x = x * scale
        y = y * scale

    if seed is None:
        seed = fresh_seed()
    batch_size = check_batch_size(batch_size)
    test_stat, count_ge, count_le = _energy_test_jax_kernel(x, y, permutations, seed, batch_size)
    return _assemble_pvalue(
        test_stat,
        int(count_ge),
        int(count_le),
        permutations=permutations,
        two_tailed=two_tailed,
        alpha=alpha,
    )


def construct_energy_compare(
    generator_cond: Callable,
    x_gen: np.ndarray,
    x_obs_gen: np.ndarray,
    y_kdt: np.ndarray,
    y_err_kdt: np.ndarray,
    *,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    permutations: int = 200,
    chunk_size: int | None = None,
    chunk_iter: int | None = None,
    scale: ArrayLike | None = None,
    weight: str = "permutation",
    y_min: float | None = None,
    y_max: float | None = None,
    qmc: bool = False,
) -> Callable[..., tuple[float, float]]:
    """Build a grid-search compare function based on the energy test.

    Mirrors :func:`raddest.reg.constructor.construct_ks_compare`: for each
    parameter point the conditional generator produces synthetic observations,
    which are compared to the observed sample as 2D points ``(x, y)`` via
    :func:`energy_test`. The closure references only numpy objects, so it is
    safe to run inside joblib worker processes (no jax import). It accepts a
    keyword ``seed``: given, the point's scatter, observation noise, and
    permutations all come from ``numpy.random.default_rng(seed)``; without it
    they come from numpy's global RNG and a fresh generator, and neither the
    generator nor the test receives an ``rng`` keyword. A closed-form
    ``weight`` (``'three_moment'``, ``'rank_one'``, or ``'quadratic'``)
    replaces the permutation p-value by a law's
    (:func:`energy_null`): no permutations, a p-value with no floor — for
    guiding a grid, not for a test.

    Parameters
    ----------
    generator_cond : callable
        Conditional generator built by ``construct_generator_cond``;
        ``generator_cond(x_gen, y_kdt, y_err_kdt, params, y_min=..., y_max=...) ->
        (y_pred, y_err_pred, y_obs_pred)``.
    x_gen : np.ndarray
        Latent x draws used as generator input.
    x_obs_gen : np.ndarray
        Observed-side x values paired with the generated y values.
    y_kdt : np.ndarray
        y sample of the yflow, used for error matching in the generator.
    y_err_kdt : np.ndarray
        y error values paired with ``y_kdt``.
    x_obs : np.ndarray
        Observed x values.
    y_obs : np.ndarray
        Observed y values.
    permutations : int, optional
        Number of permutations per grid point. Default is 200.
    chunk_size : int or None, optional
        Chunked-estimation sub-sample size per :func:`energy_test`;
        full-sample computation when None. Default is None.
    chunk_iter : int or None, optional
        Chunked-estimation iterations per :func:`energy_test`. Default is
        None.
    scale : array_like, str or None, optional
        Per-feature multipliers of the test, or the ``"unit_variance"``
        preset (computed on each grid point's own pooled synthetic-and-
        observed sample), as in :func:`energy_test`. Default is None.
    weight : {'permutation', 'rank_one', 'three_moment', 'quadratic'}, optional
        ``'permutation'``: the permutation p-value, floored at
        ``1 / (permutations + 1)``; a law: its closed-form p-value
        (:func:`energy_null` describes the three), with ``permutations``
        unused — the energy grid regressors default to ``'three_moment'``.
        Default is 'permutation'.
    y_min : float or None, optional
        Clip lower bound for the predicted y; the minimum of ``y_kdt`` when
        None. Default is None.
    y_max : float or None, optional
        Clip upper bound for the predicted y; the maximum of ``y_kdt`` when
        None. Default is None.
    qmc : bool, optional
        Draw the point's scatter and observation noise as a scrambled Sobol
        set of unit normals (:func:`raddest.tools.sobol_unit_normals`,
        scrambled by ``seed``) instead of independent draws, as
        :func:`raddest.reg.constructor.construct_ks_compare` does; the scatter
        function must take an ``eps`` keyword. Default is False.

    Returns
    -------
    callable
        ``energy_compare(*params, seed=None) -> (test_stat, p_value)`` —
        the permutation p-value, or the law's under a closed-form ``weight``.
    """
    check_weight(weight)
    is_unit_variance(scale)
    obs = np.stack([np.asarray(x_obs, dtype=float), np.asarray(y_obs, dtype=float)], axis=1)
    x_obs_gen = np.asarray(x_obs_gen, dtype=float)

    def energy_compare(*params: float, seed: int | None = None) -> tuple[float, float]:
        rng_kwargs = {} if seed is None else {"rng": np.random.default_rng(seed)}
        eps_kwargs = {"eps": sobol_unit_normals(len(x_gen), 2, seed).T} if qmc else {}
        _, _, y_obs_gen = generator_cond(
            x_gen, y_kdt, y_err_kdt, params, y_min=y_min, y_max=y_max, **rng_kwargs, **eps_kwargs
        )
        gen = np.stack([x_obs_gen, np.asarray(y_obs_gen, dtype=float)], axis=1)
        if weight != "permutation":
            null = energy_null(gen, obs, scale=scale, law=weight)
            return null.stat, null.p
        return energy_test(
            gen,
            obs,
            permutations=permutations,
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
            scale=scale,
            **rng_kwargs,
        )

    return energy_compare


def construct_energy_compare_jax(
    func_x2y_jax: Callable,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    x_gen: np.ndarray,
    x_obs_gen: np.ndarray,
    *,
    y_kdt: np.ndarray,
    y_err_kdt: np.ndarray,
    y_min: float | None = None,
    y_max: float | None = None,
    permutations: int = 200,
    seed: int | None = None,
    scale: ArrayLike | None = None,
    weight: str = "permutation",
    batch_size: int | None = None,
    qmc: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a jax batch compare function for grid-search energy fitting.

    The batch counterpart of :func:`construct_energy_compare`: instead of one
    joblib worker per grid point (numpy, fresh noise per point), the whole
    grid is evaluated inside one jax process — synthetic samples are
    generated differentiably-style from fixed reparameterized noise draws
    (exactly as in :func:`construct_energy_loss`), and the permutation test
    of each grid point runs through the vectorized mask form of
    :func:`energy_test_jax`. Every grid point gets its own scatter and
    observation noise draw (a fresh block per call, reproducible from
    ``seed``), as the numpy backend does, so no single noise realization
    shifts the whole grid; the permutation masks are shared across the grid.
    A closed-form ``weight`` evaluates no permutations: each grid point's
    statistic is standardized by the closed-form moments of its own null
    (computed on the device in float32) and the law gives the p-value
    (:func:`energy_null`) — ``'three_moment'`` adds one device
    matmul per point for ``tr A^3``, ``'quadratic'`` the device's float32
    eigendecomposition and, on the host, the Imhof inversion per point.
    Running in a single process is what avoids the per-worker GPU-context
    OOM of the multiprocess numpy backend; the parallelism comes from the
    batched ``(P, n) @ (n, n)`` statistic matmuls on the device. By default
    each grid point holds its whole pooled distance matrix and its
    double-centred copy on the device; ``batch_size`` walks them in row
    slabs instead, for devices whose memory the whole matrices would exceed.

    Parameters
    ----------
    func_x2y_jax : callable
        Differentiable scatter function, ``func_x2y_jax(x, params, eps) ->
        y_pred`` where ``eps`` is a fixed ``(N,)`` unit-normal draw carried in
        the scatter the same way the model's intrinsic scatter parameter is.
    x_obs : np.ndarray
        Observed x values.
    y_obs : np.ndarray
        Observed y values.
    x_gen : np.ndarray
        Latent x draws used as generator input.
    x_obs_gen : np.ndarray
        Observed-side x values paired with the generated y values.
    y_kdt : np.ndarray
        y sample of the yflow, used for error matching.
    y_err_kdt : np.ndarray
        y error values paired with ``y_kdt``.
    y_min : float or None, optional
        Clip lower bound for the predicted y; the minimum of ``y_kdt`` when
        None. Default is None.
    y_max : float or None, optional
        Clip upper bound for the predicted y; the maximum of ``y_kdt`` when
        None. Default is None.
    permutations : int, optional
        Number of permutations per grid point. Default is 200.
    seed : int or None, optional
        Seed of the noise draws (a fresh block per grid point and per call)
        and of the shared permutation masks; None draws fresh randomness,
        fixed for the lifetime of the returned closure. Default is None.
    scale : array_like, str or None, optional
        Per-feature multipliers ``(2,)`` of the test, or the
        ``"unit_variance"`` preset: ``1 / std`` of each grid point's own
        pooled synthetic-and-observed sample, computed on the device inside
        the grid evaluation (so the scale follows the synthetic sample, which
        depends on the parameters), as in :func:`energy_test`. Default is
        None.
    weight : {'permutation', 'rank_one', 'three_moment', 'quadratic'}, optional
        ``'permutation'``: the permutation p-value, floored at
        ``1 / (permutations + 1)``; a law: its closed-form p-value
        (:func:`energy_null` describes the three), with ``permutations``
        unused and no masks built — the energy grid regressors default to
        ``'three_moment'``. Default is 'permutation'.
    batch_size : int or None, optional
        Row block of the pooled distance matrix of each grid point. None
        (the default) holds the whole ``(n, n)`` matrix and its
        double-centred copy on the device (two ``4 n^2``-byte float32
        arrays plus the statistic matmul's workspace: 0.9 GB at
        n = 10400, 7 GB at n = 30000); given, nothing larger than a few
        ``(batch_size, n)`` slabs is held and the p-values are the same to
        float32 roundoff (the ``n^3`` product of ``'three_moment'`` is
        spread over slabs: the same work, a fraction of the memory). Not
        available with ``weight='quadratic'``: the eigendecomposition needs
        the whole matrix whatever this is. Default is None.
    qmc : bool, optional
        Draw each grid point's scatter and observation noise as a scrambled
        Sobol set of unit normals (its own scramble per point, drawn from the
        closure's generator so that every call gets fresh sets) instead of
        independent normals, as :func:`raddest.reg.constructor.construct_ks_compare_jax`
        does. Default is False.

    Returns
    -------
    callable
        ``energy_compare_batch(params_grid) -> (G, 2)`` array of
        ``(test_stat, p_value)`` rows, one per grid point — the permutation
        p-value, or the law's under a closed-form ``weight``.

    Raises
    ------
    ValueError
        If ``batch_size`` is given with ``weight='quadratic'``, or is not a
        positive int.
    """
    check_weight(weight)
    batch_size = check_batch_size(batch_size)
    if batch_size is not None and weight == "quadratic":
        raise ValueError(
            "batch_size is not available for weight='quadratic': the exact quadratic "
            "form needs the whole spectrum, so the eigendecomposition holds the whole "
            "matrix whatever the block size"
        )
    if y_min is None:
        y_min = float(np.min(y_kdt))
    if y_max is None:
        y_max = float(np.max(y_kdt))
    scale_fn = _grid_scale(scale, x_obs, y_obs)

    if seed is None:
        seed = fresh_seed()
    rng = np.random.default_rng(seed)
    n_gen = len(x_gen)
    draw_eps = grid_noise_draw(qmc, rng, n_gen)

    obs_2d = jnp.stack(
        [jnp.asarray(x_obs, dtype=jnp.float32), jnp.asarray(y_obs, dtype=jnp.float32)],
        axis=1,
    )
    x_gen_j = jnp.asarray(x_gen, dtype=jnp.float32)
    x_obs_gen_j = jnp.asarray(x_obs_gen, dtype=jnp.float32)
    y_kdt_j = jnp.asarray(y_kdt, dtype=jnp.float32)
    y_err_kdt_j = jnp.asarray(y_err_kdt, dtype=jnp.float32)
    y_fill = jnp.asarray(np.mean(y_kdt), dtype=jnp.float32)

    # One set of permutation masks for the whole grid, on purpose: each grid
    # point's p-value is exact against these shared splits, and per-point masks
    # (jax random permutations or batched argsort) raise the per-grid-point
    # cost by 28-61% without a measurable reduction of the fit's spread across
    # noise seeds.
    masks = _grid_masks(weight, obs_2d.shape[0] + len(x_gen), len(x_gen), permutations, seed)
    point = partial(
        _grid_point_output,
        func_x2y_jax=func_x2y_jax,
        x_gen_j=x_gen_j,
        x_obs_gen_j=x_obs_gen_j,
        y_kdt_j=y_kdt_j,
        y_err_kdt_j=y_err_kdt_j,
        y_fill=y_fill,
        y_min=y_min,
        y_max=y_max,
        obs_2d=obs_2d,
        scale_fn=scale_fn,
        weight=weight,
        masks=masks,
        permutations=permutations,
        batch_size=batch_size,
    )

    # one jitted call evaluates the whole grid: lax.map walks the grid points
    # sequentially on the device, so peak memory stays at one point's
    # distance matrix and permutation intermediates (or one row slab of
    # them with batch_size).
    def run_grid(params_grid: jax.Array, eps: jax.Array) -> jax.Array:
        return jax.lax.map(point, (params_grid, eps[0], eps[1]))

    run_grid = jax.jit(run_grid)

    def energy_compare_batch(params_grid: np.ndarray) -> np.ndarray:
        params_grid = jnp.asarray(params_grid, dtype=jnp.float32)
        if params_grid.ndim != 2:
            raise ValueError(f"params_grid must be 2D (G, n_par), not {params_grid.shape}")
        eps = jnp.asarray(draw_eps(params_grid.shape[0]), dtype=jnp.float32)
        out = np.array(run_grid(params_grid, eps), dtype=np.float64)
        if weight != "permutation":
            out = _grid_law_p_values(weight, out)
        return out

    return energy_compare_batch


def match_y_err_jax(
    y_pred: jax.Array, y_kdt: jax.Array, y_err_kdt: jax.Array, batch_size: int = 512
) -> jax.Array:
    """Match each predicted y with the error of its nearest ``y_kdt`` sample.

    Mirrors the KDTree nearest-neighbor error matching of
    ``construct_generator_cond``. The matching indices are piecewise-constant
    in ``y_pred``, so their dependence on the parameters is cut off with
    ``stop_gradient``: the matched errors track the current prediction while
    the loss gradient treats them as constants.

    Parameters
    ----------
    y_pred : jax.Array
        Predicted y values, shape ``(N,)``.
    y_kdt : jax.Array
        y sample of the yflow, shape ``(M,)``.
    y_err_kdt : jax.Array
        y error values paired with ``y_kdt``, shape ``(M,)``.
    batch_size : int, optional
        Row batch for the pairwise comparison, bounding the ``(batch, M)``
        intermediate. Default is 512.

    Returns
    -------
    jax.Array
        Matched y errors, shape ``(N,)``.
    """

    def match_one(yi: jax.Array) -> jax.Array:
        idx = jnp.argmin(jnp.abs(y_kdt - yi))
        return jax.lax.stop_gradient(y_err_kdt[idx])

    n = y_pred.shape[0]
    n_batch = (n + batch_size - 1) // batch_size
    pad = n_batch * batch_size - n
    if pad:
        y_pred = jnp.pad(y_pred, (0, pad), constant_values=y_kdt[0])
    matched = jax.vmap(jax.vmap(match_one))(y_pred.reshape(n_batch, batch_size))
    return matched.reshape(-1)[:n]


class EnergyLoss:
    """Differentiable energy-distance loss on a fixed synthetic-side design.

    A synthetic sample is generated differentiably from the parameters as
    ``y_obs_gen = clip(func_x2y_jax(x_gen, params, eps_scatter)) +
    eps_obs * y_err_matched`` with the unit-normal draws ``eps_scatter`` and
    ``eps_obs`` fixed at construction (reparameterization), exactly mirroring
    ``construct_generator_cond`` composed with a scatter function whose noise
    is injected from outside.

    The loss is the U-statistic energy distance between the 2D points
    ``(x_obs, y_obs)`` and ``(x_obs_gen, y_obs_gen)``: within-sample means run
    over off-diagonal pairs and every ``sqrt`` is floored, so gradients with
    respect to ``params`` are finite (differentiating the V-statistic
    :func:`energy_distance_jax` hits the zero self-distances on the diagonal
    of the distance matrix and yields NaN gradients). ``scale`` (one positive
    multiplier per feature) is applied to both samples before the distances,
    as in :func:`energy_test`: it decides which feature the loss weights, so
    a scale that weights ``y`` more makes the fit look harder at ``y``. A
    common factor scales the loss and its gradient by the same factor and
    leaves the minimizer and the covariance unchanged. Only a numeric vector
    is accepted here: the synthetic sample moves with ``params``, so a scale
    computed from the pooled sample would make the metric depend on
    ``params`` (the ``"unit_variance"`` preset of the tests is refused).

    Calling the instance evaluates the loss; :meth:`value_and_grad` returns
    the loss and its gradient. Both run through module-level jitted kernels
    that take the fixed inputs as arguments, so they compile once per input
    shapes and scatter function, not once per instance or call.

    The inputs are cast to their own floating dtype, so the loss computes in
    float32 unless jax's 64-bit mode is on and the observed data are float64
    (:func:`_jax_cdist_sq` describes the float32 resolution and the route to
    float64).

    Parameters
    ----------
    func_x2y_jax : callable
        Differentiable scatter function, ``func_x2y_jax(x, params, eps) ->
        y_pred`` where ``eps`` is a fixed ``(N,)`` unit-normal draw carried in
        the scatter the same way the model's intrinsic scatter parameter is.
    x_obs : np.ndarray
        Observed x values.
    y_obs : np.ndarray
        Observed y values.
    x_gen : np.ndarray
        Latent x draws used as generator input.
    x_obs_gen : np.ndarray
        Observed-side x values paired with the generated y values.
    y_kdt : np.ndarray
        y sample of the yflow, used for error matching.
    y_err_kdt : np.ndarray
        y error values paired with ``y_kdt``.
    y_min : float or None, optional
        Clip lower bound for the predicted y; the minimum of ``y_kdt`` when
        None. Default is None.
    y_max : float or None, optional
        Clip upper bound for the predicted y; the maximum of ``y_kdt`` when
        None. Default is None.
    seed : int, numpy.random.Generator or None, optional
        Seed or generator for the two fixed unit-normal draws; None draws
        fresh randomness. Default is None.
    scale : array_like or None, optional
        One positive multiplier per feature, shape ``(2,)``, applied to both
        samples before the distances (None: no scaling). Default is None.
    """

    def __init__(
        self,
        *,
        func_x2y_jax: Callable,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        x_gen: np.ndarray,
        x_obs_gen: np.ndarray,
        y_kdt: np.ndarray,
        y_err_kdt: np.ndarray,
        y_min: float | None = None,
        y_max: float | None = None,
        seed: int | np.random.Generator | None = None,
        scale: ArrayLike | None = None,
    ) -> None:
        """Resolve the clip bounds, draw the fixed noise, store the loss inputs."""
        if y_min is None:
            y_min = float(np.min(y_kdt))
        if y_max is None:
            y_max = float(np.max(y_kdt))
        if isinstance(scale, str):
            raise TypeError(
                'scale must be a numeric vector on the loss, not the "unit_variance" preset: '
                "the synthetic sample moves with the parameters, so a pooled-sample scale "
                "would make the metric depend on them"
            )
        scale = _check_scale(scale, 2)

        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        self.func_x2y_jax = func_x2y_jax
        obs_2d = _as_jax_float(np.stack([np.asarray(x_obs), np.asarray(y_obs)], axis=1))
        eps_dtype = obs_2d.dtype
        scale = (
            jnp.ones((2,), dtype=obs_2d.dtype)
            if scale is None
            else _as_jax_float(scale).astype(obs_2d.dtype)
        )
        # the draws are taken in float64 and cast, so a float32 design is the
        # same draw whether or not jax's 64-bit mode is on
        eps = (rng.standard_normal(len(x_gen)).astype(eps_dtype) for _ in range(2))
        self._inputs = (
            obs_2d * scale,
            _as_jax_float(x_gen),
            _as_jax_float(x_obs_gen),
            _as_jax_float(next(eps)),
            _as_jax_float(next(eps)),
            _as_jax_float(y_kdt),
            _as_jax_float(y_err_kdt),
            y_min,
            y_max,
            _as_jax_float(np.mean(y_kdt).astype(eps_dtype)),
            scale,
        )

    def __call__(self, params: jax.Array) -> jax.Array:
        """Scalar energy distance at ``params``; differentiable in ``params``."""
        return _energy_loss_jit(params, self._inputs, func_x2y_jax=self.func_x2y_jax)

    def value_and_grad(self, params: jax.Array) -> tuple[jax.Array, jax.Array]:
        """``(loss, grad)`` of the energy distance with respect to ``params``."""
        return _energy_loss_value_and_grad(params, self._inputs, func_x2y_jax=self.func_x2y_jax)

    def hessian(self, params: jax.Array) -> np.ndarray:
        """Hessian of the loss with respect to ``params``, evaluated at
        ``params`` and symmetrized (float32 autodiff leaves it asymmetric at
        the 1e-8 level)."""
        h = np.asarray(_energy_hessian(params, self._inputs, func_x2y_jax=self.func_x2y_jax))
        return 0.5 * (h + h.T)

    def scores(self, params: jax.Array) -> tuple[np.ndarray, np.ndarray]:
        """Per-point scores of the loss gradient at ``params``: ``A`` ``(M, p)``
        for the observed points and ``B`` ``(N, p)`` for the synthetic points
        (the Hoeffding projection, see :func:`_energy_scores`)."""
        a, b = _energy_scores_jit(params, self._inputs, func_x2y_jax=self.func_x2y_jax)
        return np.asarray(a), np.asarray(b)

    def sandwich(self, params: jax.Array) -> SandwichCovariance:
        """:class:`SandwichCovariance` of the minimizer of this loss, evaluated
        at ``params`` (pass the estimate itself)."""
        a, b = self.scores(params)
        return assemble_sandwich([self.hessian(params)], [a], [b])


def _synthetic_points(
    params: jax.Array, inputs: tuple[jax.Array, ...], *, func_x2y_jax: Callable
) -> jax.Array:
    """The synthetic 2D sample of :class:`EnergyLoss` at ``params``: ``(N, 2)``
    points ``(x_obs_gen, y_obs_gen)`` in the loss's scaled coordinates, see
    :class:`EnergyLoss` for the recipe."""
    _, x_gen, x_obs_gen, eps_scatter, eps_obs, y_kdt, y_err_kdt, y_min, y_max, y_fill, scale = (
        inputs
    )
    y_pred = func_x2y_jax(x_gen, params, eps_scatter)
    y_pred = jnp.clip(y_pred, y_min, y_max)
    y_pred = jnp.nan_to_num(y_pred, nan=y_fill)
    y_err_matched = match_y_err_jax(y_pred, y_kdt, y_err_kdt)
    y_obs_gen = y_pred + eps_obs * y_err_matched
    return jnp.stack([x_obs_gen, y_obs_gen], axis=1) * scale


def _energy_loss(
    params: jax.Array,
    inputs: tuple[jax.Array, ...],
    *,
    func_x2y_jax: Callable,
) -> jax.Array:
    """The loss of :class:`EnergyLoss` over its fixed inputs (``EnergyLoss._inputs``)."""
    return _energy_distance_u_jax(
        inputs[0], _synthetic_points(params, inputs, func_x2y_jax=func_x2y_jax)
    )


def _energy_scores(
    params: jax.Array,
    inputs: tuple[jax.Array, ...],
    *,
    func_x2y_jax: Callable,
) -> tuple[jax.Array, jax.Array]:
    """Per-point scores of the loss gradient at ``params``: its Hoeffding
    projection onto the observed points ``A`` ``(M, p)`` and onto the
    synthetic points ``B`` ``(N, p)``.

    The gradient is ``G = (1/M) sum_i a_i + (1/N) sum_j b_j + remainder`` up
    to centering, with ``a_i = 2 d/dtheta [(1/N) sum_j d(x_i, y_j)]``, and
    ``b_j`` the sum of the cross term's projection onto ``y_j``,
    ``(2/M) sum_i w_ij J_j``, and the within-synthetic term's projection,
    ``-(2/(N-1)) sum_{j' != j} u_jj' (J_j - J_j')`` — the factor 2 because
    ``y_j`` sits in both slots of the order-2 U-statistic. Here
    ``J_j = d y_j / d theta``, ``w_ij = d d(x_i, y_j) / d y_j`` and
    ``u_jj' = d d(y_j, y_j') / d y_j`` (y coordinates only; the x coordinate
    of the synthetic points is fixed). ``Var(G) = Cov(A) / M + Cov(B) / N``
    to first order.

    A pair whose squared distance falls to the ``_SQRT_FLOOR`` gets zero
    weight, as in the loss gradient (the derivative of ``jnp.maximum`` is
    zero on the floor branch). The squared distances are exact
    (:func:`_jax_cdist_sq`), so only a bitwise coincidence reaches the
    floor; without the mask its ratio ``dy / d`` would blow up to
    ``dy / 1e-6`` and dominate the score covariances.
    """
    obs_2d, x_gen, *_ = inputs
    m, n = obs_2d.shape[0], x_gen.shape[0]
    pts = _synthetic_points(params, inputs, func_x2y_jax=func_x2y_jax)
    jac = jax.jacfwd(_synthetic_points, argnums=0)(params, inputs, func_x2y_jax=func_x2y_jax)[
        :, 1, :
    ]
    y = pts[:, 1]
    sq_xy = _jax_cdist_sq(obs_2d, pts)
    w = jnp.where(
        sq_xy > _SQRT_FLOOR,
        (y[None, :] - obs_2d[:, 1][:, None]) / jnp.sqrt(jnp.maximum(sq_xy, _SQRT_FLOOR)),
        0.0,
    )
    scores_data = (2.0 / n) * (w @ jac)
    sq_yy = _jax_cdist_sq(pts, pts)
    u = jnp.where(
        sq_yy > _SQRT_FLOOR,
        (y[:, None] - y[None, :]) / jnp.sqrt(jnp.maximum(sq_yy, _SQRT_FLOOR)),
        0.0,
    )
    r = u.sum(axis=1)
    scores_sim = (2.0 / m) * (w.sum(axis=0)[:, None] * jac) - (2.0 / (n - 1)) * (
        r[:, None] * jac - u @ jac
    )
    return scores_data, scores_sim


_energy_loss_jit = jax.jit(_energy_loss, static_argnames=("func_x2y_jax",))
_energy_loss_value_and_grad = jax.jit(
    jax.value_and_grad(_energy_loss, argnums=0), static_argnames=("func_x2y_jax",)
)
_energy_hessian = jax.jit(jax.hessian(_energy_loss, argnums=0), static_argnames=("func_x2y_jax",))
_energy_scores_jit = jax.jit(_energy_scores, static_argnames=("func_x2y_jax",))


class SandwichCovariance(NamedTuple):
    """Two-sample sandwich covariance of a minimum-energy-distance estimate.

    ``cov = hessian^-1 (data + simulation) hessian^-1`` with ``data`` the part
    of the gradient noise carried by the ``M`` observed points
    (``hessian^-1 Cov(A) hessian^-1 / M``) and ``simulation`` the part carried
    by the ``N`` synthetic points (``hessian^-1 Cov(B) hessian^-1 / N``), all
    evaluated at the estimate; ``n_seeds`` is the number of synthetic designs
    the sandwich was evaluated on, so ``simulation`` is one design's part
    over ``n_seeds``.
    """

    cov: np.ndarray
    data: np.ndarray
    simulation: np.ndarray
    n_seeds: int = 1

    @property
    def std(self) -> np.ndarray:
        """Standard errors, the square roots of the diagonal of ``cov``."""
        return np.sqrt(np.diag(self.cov))

    def at_n_seeds(self, n_seeds: int) -> SandwichCovariance:
        """The sandwich of the estimator that averages ``n_seeds`` designs
        instead of this sandwich's ``n_seeds``: the data part as it is (the
        data are shared by every design) and the simulation part scaled by
        ``self.n_seeds / n_seeds``.

        Averaging designs shrinks the simulation part of the variance as
        ``1 / n_seeds`` and leaves the data part alone, so one evaluation
        gives the uncertainty of a fit at any ``n_seeds`` before that fit is
        paid for. What it carries of its own is the design noise of one
        evaluation's Hessian and scores, against
        ``RegressorEnergyGrad.covariance`` with ``n_seeds=K``, which
        evaluates on ``K`` designs and averages that noise: on the example
        mock at ``N = 2000`` the two agree within 10% in every standard error
        at ``K = 2`` to 20, on the test-suite mock at ``N = 150`` (a rougher
        loss landscape) within 31% at the same estimate.

        Parameters
        ----------
        n_seeds : int
            The number of designs of the estimator wanted; 1 is this
            sandwich's own design.

        Returns
        -------
        SandwichCovariance
            ``cov = data + simulation * n_seeds_evaluated / n_seeds``, with
            ``n_seeds`` set to ``n_seeds``.

        Raises
        ------
        ValueError
            ``n_seeds < 1``.
        """
        if n_seeds < 1:
            raise ValueError(f"n_seeds must be at least 1, not {n_seeds}")
        simulation = self.simulation * self.n_seeds / n_seeds
        return SandwichCovariance(self.data + simulation, self.data, simulation, n_seeds)


def assemble_sandwich(
    hessians: list[np.ndarray],
    scores_data: list[np.ndarray],
    scores_sim: list[np.ndarray],
) -> SandwichCovariance:
    """Assemble the sandwich of the loss averaged over ``n`` designs from the
    per-design Hessians and score arrays.

    The Hessian of the averaged loss is the average. Its gradient's data-side
    score for observed point ``i`` is the average over designs of that point's
    score (the data are shared by every design, so this part does not shrink
    with ``n``); its simulation side behaves like one design of ``n N``
    points, so that part scales as ``1 / n``.
    """
    n_designs = len(hessians)
    hessian_inv = np.linalg.inv(np.mean(hessians, axis=0))
    scores_data_avg = np.mean(np.stack(scores_data), axis=0)
    omega_data = np.cov(scores_data_avg, rowvar=False, ddof=1) / scores_data_avg.shape[0]
    omega_sim = sum(np.cov(b, rowvar=False, ddof=1) / b.shape[0] for b in scores_sim) / n_designs**2
    data = hessian_inv @ omega_data @ hessian_inv
    simulation = hessian_inv @ omega_sim @ hessian_inv
    return SandwichCovariance(data + simulation, data, simulation, n_designs)


def construct_energy_loss(
    func_x2y_jax: Callable,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    x_gen: np.ndarray,
    x_obs_gen: np.ndarray,
    *,
    y_kdt: np.ndarray,
    y_err_kdt: np.ndarray,
    y_min: float | None = None,
    y_max: float | None = None,
    seed: int | np.random.Generator | None = None,
    scale: ArrayLike | None = None,
) -> EnergyLoss:
    """Build a differentiable energy-distance loss for gradient-based fitting.

    A synthetic sample is generated differentiably from the parameters as
    ``y_obs_gen = clip(func_x2y_jax(x_gen, params, eps_scatter)) +
    eps_obs * y_err_matched`` with the unit-normal draws ``eps_scatter`` and
    ``eps_obs`` fixed at construction (reparameterization), exactly mirroring
    ``construct_generator_cond`` composed with a scatter function whose noise
    is injected from outside.

    The loss is the U-statistic energy distance between the 2D points
    ``(x_obs, y_obs)`` and ``(x_obs_gen, y_obs_gen)``: within-sample means run
    over off-diagonal pairs and every ``sqrt`` is floored, so gradients with
    respect to ``params`` are finite (differentiating the V-statistic
    :func:`energy_distance_jax` hits the zero self-distances on the diagonal
    of the distance matrix and yields NaN gradients). See :class:`EnergyLoss`
    for the parameters and the ``value_and_grad`` companion; ``seed`` draws
    the two fixed unit-normal draws (None: fresh randomness) and ``scale``
    is the per-feature multiplier of the loss (a numeric vector).
    """
    return EnergyLoss(
        func_x2y_jax=func_x2y_jax,
        x_obs=x_obs,
        y_obs=y_obs,
        x_gen=x_gen,
        x_obs_gen=x_obs_gen,
        y_kdt=y_kdt,
        y_err_kdt=y_err_kdt,
        y_min=y_min,
        y_max=y_max,
        seed=seed,
        scale=scale,
    )
