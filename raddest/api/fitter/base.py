"""The regressor base class and the records, results, and design checks its
strategies share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, NamedTuple
import warnings

import jax
import jax.numpy as jnp
from ndtest.ksnd import ks2d2s
import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import KDTree

from raddest.reg.constructor import construct_generator_cond, ks2d2s_permutation
from raddest.reg.energy import energy_test
from raddest.reg.mock import gen_xy_obs_prepare
from raddest.search import CHECK_MODES, _as_box
from raddest.tools import fresh_seed, spawn_rngs

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


class BootstrapResult(NamedTuple):
    """Replicates of :meth:`RegressorEnergyGrad.bootstrap`: refitted
    ``params`` ``(B, p)``, replicate ``std`` ``(p,)``, normal interval
    ``ci_lower``/``ci_upper`` around the estimate, ``method``, distinct point
    counts ``n_unique`` ``(B,)``, and (for ``'pairs'`` only; None for
    ``'parametric'``) design-averaged replicate ``mean`` and its standard
    error ``mean_std``."""

    params: np.ndarray
    std: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    method: str
    n_unique: np.ndarray
    mean: np.ndarray | None = None
    mean_std: np.ndarray | None = None


class ConfidenceSet(NamedTuple):
    """Result of :meth:`RegressorEnergyPT.confidence_set` and
    :meth:`RegressorKS.confidence_set`: evaluated ``params`` ``(G, p)``,
    two-sample ``stat`` and permutation ``p``, membership mask ``member``
    (``p > alpha``), axis projections ``lower``/``upper`` (NaN if empty),
    per-axis ``censored`` flags (set reaches the search boundary), and
    ``empty``."""

    params: np.ndarray
    stat: np.ndarray
    p: np.ndarray
    member: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    censored: np.ndarray
    empty: bool


def _as_jax_float(a: ArrayLike) -> jax.Array:
    """``a`` as a jax array in its own floating dtype (float64 inputs stay
    float64 under jax's 64-bit mode); non-float input becomes jax's default
    float."""
    arr = jnp.asarray(a)
    return arr if jnp.issubdtype(arr.dtype, jnp.floating) else arr.astype(float)


def _int_seed(seed: int | np.random.Generator) -> int:
    """A constructor ``seed`` as an int: itself, or one draw of a Generator."""
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(0, 2**32))
    return int(seed)


class EnergyFitRecord(NamedTuple):
    """What :meth:`RegressorEnergyGrad.fit` did, for :meth:`covariance` and
    :meth:`bootstrap` to check against (``check``) or reuse
    (``last_fit=True``): a digest of the fitted data (:func:`data_hash`), the
    fitted ``params``, the ``design`` (``N``, ``n_seeds``, ``scale``, and the
    four resolved ranges), and the ``optimizer`` with its
    ``optimizer_kwargs``; together they are the estimator the fit produced."""

    data_hash: str
    params: np.ndarray
    design: dict
    optimizer: object | None
    optimizer_kwargs: dict


class MLFitRecord(NamedTuple):
    """What :meth:`RegressorML.fit` did, for :meth:`RegressorML.get_cov` to
    check against or reuse: a digest of the fitted data, the fitted
    ``params``, and the integration ``design`` (the keyword arguments of
    ``get_ext_data`` with the seed resolved)."""

    data_hash: str
    params: np.ndarray
    design: dict


def _check_mode(check: str) -> None:
    if check not in CHECK_MODES:
        raise ValueError(f"check must be one of {CHECK_MODES}, not {check!r}")


def _same(a: object, b: object) -> bool:
    """Whether two design values agree: None matches None, arrays by value,
    dicts entry by entry, anything else by identity or equality."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (np.ndarray, list, tuple)) or isinstance(b, (np.ndarray, list, tuple)):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a is b or a == b


def _design_check(
    method: str,
    record: EnergyFitRecord | MLFitRecord | None,
    *,
    fit_design: dict,
    given_design: dict,
    given_params: np.ndarray | None,
    data_hash_: str,
    check: str,
) -> None:
    """Warn or raise (per ``check``) when what a method was called with — the
    design, the parameters, the data digest — is not what the last ``fit``
    used. ``fit_design`` is the record's design (plus whatever else the
    method must reproduce, e.g. the optimizer settings for a bootstrap) and
    ``given_design`` the caller's; every entry of ``fit_design`` is compared."""
    if check == "skip" or record is None:
        return
    found = [
        f"{name}={given_design[name]!r} (fit: {fit_design[name]!r})"
        for name in fit_design
        if not _same(fit_design[name], given_design[name])
    ]
    if given_params is not None and not np.allclose(
        given_params, record.params, rtol=1e-6, atol=1e-8
    ):
        found.append(f"params={np.asarray(given_params).tolist()} (fit: {record.params.tolist()})")
    if record.data_hash != data_hash_:
        found.append("the data differ from the fitted sample")
    if found:
        text = (
            f"{method} does not use the last fit's design: "
            + "; ".join(found)
            + ". Its result describes another design or estimator than the fit's. Pass "
            "last_fit=True to reuse the fit's, or check='skip' to silence this."
        )
        if check == "raise":
            raise ValueError(text)
        warnings.warn(text, UserWarning, stacklevel=4)


def _last_record(regressor: RegressorBase, method: str) -> EnergyFitRecord | MLFitRecord:
    """The fit record of the last ``fit`` on ``regressor``; an error naming
    ``method`` when there was none."""
    if not hasattr(regressor, "fit_record_"):
        raise ValueError(f"{method}(last_fit=True) needs a previous fit on this regressor")
    return regressor.fit_record_


def _refuse_explicit(method: str, given: dict[str, tuple[object, object]]) -> None:
    """``last_fit=True`` takes the whole design of the last fit: a design
    argument given alongside it is an error (it would be silently ignored).
    ``given`` maps each argument name to its value and its default."""
    explicit = [name for name, (value, default) in given.items() if not _same(value, default)]
    if explicit:
        raise ValueError(
            f"{method}(last_fit=True) takes the design of the last fit; leave "
            f"these arguments at their defaults: {', '.join(explicit)}"
        )


def _confidence_set(
    res_arr: np.ndarray,
    box: ArrayLike,
    alpha: float,
) -> ConfidenceSet:
    """The confidence set read off one evaluated parameter set: the members
    are the points with ``p > alpha``; each axis projection is the extent of
    the members along that axis. ``censored`` marks the axes on which a member
    lies within ``0.5 * d_nn`` of ``box``'s normalized ``[0, 1]^d`` bounds,
    where ``d_nn`` is the mean nearest-neighbor distance of the normalized
    points (0 when fewer than two points are evaluated — exact bounds on any
    regular grid)."""
    box = _as_box(box)
    n_par = len(box)
    points, stat, p = res_arr[:, :n_par], res_arr[:, n_par], res_arr[:, n_par + 1]
    member = p > alpha
    lower = np.full(n_par, np.nan)
    upper = np.full(n_par, np.nan)
    censored = np.zeros(n_par, dtype=bool)
    empty = not member.any()
    if empty:
        return ConfidenceSet(points, stat, p, member, lower, upper, censored, empty)
    widths = box[:, 1] - box[:, 0]
    if len(points) > 1:
        u = (points - box[:, 0]) / widths
        d_nn = float(KDTree(u).query(u, k=2)[0][:, 1].mean())
    else:
        d_nn = 0.0
    half_nn = 0.5 * d_nn
    for j in range(n_par):
        reached = points[member, j]
        lower[j], upper[j] = reached.min(), reached.max()
        low, high = box[j]
        margin = half_nn * float(widths[j])
        censored[j] = bool(lower[j] - low <= margin or high - upper[j] <= margin)
    return ConfidenceSet(points, stat, p, member, lower, upper, censored, empty)


class RegressorBase:
    """Common regressor base holding the two axis flows, conditional
    generator, and constructor ``seed``.

    ``seed`` is resolved once at construction to an ``int`` (drawing a fresh
    seed when None) and governs all default randomness of the regressor's
    methods, so repeated calls on one instance match and
    ``type(reg)(..., seed=reg.seed)`` reproduces it. Stateless tools
    (``sample``, ``ks_test``, ``energy_test``) accept a per-call ``seed``
    override.
    """

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        func_x2y: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """Store the flows, resolve ``seed`` (None draws fresh), and build the
        conditional generator from func_x2y."""
        self.xflow = xflow
        self.yflow = yflow
        self.seed = fresh_seed() if seed is None else _int_seed(seed)

        self.set_generator_cond(func_x2y)

    def _set_range(
        self,
        x_range: tuple[float, float] | None,
        x_err_range: tuple[float, float] | None,
        y_range: tuple[float, float] | None,
        y_err_range: tuple[float, float] | None,
        return_numpy: bool = False,
    ) -> tuple:

        if x_range is None:
            x_range = [self.xflow.x_min, self.xflow.x_max]
        if x_err_range is None:
            x_err_range = [self.xflow.x_err_min, self.xflow.x_err_max]
        if y_range is None:
            y_range = [self.yflow.x_min, self.yflow.x_max]
        if y_err_range is None:
            y_err_range = [self.yflow.x_err_min, self.yflow.x_err_max]

        if return_numpy:
            x_range = np.array(x_range)
            x_err_range = np.array(x_err_range)
            y_range = np.array(y_range)
            y_err_range = np.array(y_err_range)

        return x_range, x_err_range, y_range, y_err_range

    def set_generator_cond(self, func_x2y: Callable | None) -> None:
        """Build self.generator_cond (or reset it to None)."""
        if func_x2y is not None:
            self.generator_cond = construct_generator_cond(func_x2y)
        else:
            self.generator_cond = None

    def _check_generator_cond(self) -> None:
        if self.generator_cond is None:
            raise ValueError(
                "No conditional generator is not set. Please set it use `self.set_generator_cond()` first."
            )

    def sample(
        self,
        params: ArrayLike,
        N: int = 10000,
        *,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate ``N`` synthetic ``(x, y)`` observations and latent values.

        Parameters
        ----------
        params : array_like
            Model parameters passed to the conditional generator.
        N : int, default=10000
            Number of synthetic points to draw.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            Bounds for latent values and errors (None uses the flows' bounds).
        seed : int, numpy.random.Generator, or None, optional
            Seed override for this draw; None uses ``self.seed``.

        Returns
        -------
        x_obs_gen, y_obs_gen : ndarray
            Generated observed (noisy) x and y values.
        x_err_gen, y_err_gen : ndarray
            Generated observational errors for x and y.
        x_gen, y_gen : ndarray
            Generated latent (error-free) x and y values.
        """

        self._check_generator_cond()

        x_range, x_err_range, y_range, y_err_range = self._set_range(
            x_range, x_err_range, y_range, y_err_range
        )

        rng_design, rng_scatter = spawn_rngs(self.seed if seed is None else seed, 2)
        x_gen, x_err_gen, x_obs_gen, y_gen_kdt, y_err_gen_kdt = gen_xy_obs_prepare(
            self.xflow.flow,
            self.yflow.flow,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
            x_transfer=self.xflow.transfer,
            x_transfer_params=self.xflow.transfer_params,
            y_transfer=self.yflow.transfer,
            y_transfer_params=self.yflow.transfer_params,
            n=N,
            return_numpy=True,
            seed=rng_design,
        )

        y_gen, y_err_gen, y_obs_gen = self.generator_cond(
            x_gen,
            y_gen_kdt,
            y_err_gen_kdt,
            params,
            y_min=y_range[0],
            y_max=y_range[-1],
            rng=rng_scatter,
        )

        return x_obs_gen, y_obs_gen, x_err_gen, y_err_gen, x_gen, y_gen

    def ks_test(
        self,
        params: ArrayLike,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        *,
        N: int = 10000,
        M: int | None = None,
        K: int = 1,
        permutations: int | None = None,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> tuple[float, float] | tuple[list[float], list[float]]:
        """Run ``K`` iterations of the 2D two-sample KS test against observed data.

        Parameters
        ----------
        params : array_like
            Model parameters passed to the conditional generator.
        x_obs, y_obs : ndarray
            Observed ``(x, y)`` data.
        N : int, default=10000
            Synthetic sample size per iteration.
        M : int or None, optional
            Observed points sub-sampled per iteration (None uses all data;
            clamped to ``x_obs.size`` with a notice if larger).
        K : int, default=1
            Number of independent test iterations.
        permutations : int or None, optional
            None (default) uses ``ndtest.ksnd.ks2d2s``'s analytic p-value (for
            ranking only; uncalibrated on a regression plane). An ``int``
            computes the exact permutation p-value via
            :func:`raddest.reg.constructor.ks2d2s_permutation` (use e.g. 200
            for a goodness-of-fit verdict; see
            https://github.com/astro-jingtao/raddest/blob/main/docs/ks_usage.md#ks_test).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            Bounds passed to :meth:`sample`.
        seed : int, numpy.random.Generator, or None, optional
            Seed override; None uses ``self.seed``.

        Returns
        -------
        D, p : float or list of float
            KS statistic and p-value (scalars if ``K == 1``, else lists).
        """

        self._check_generator_cond()

        N_data = x_obs.size

        if M is None:
            M = N_data

        if N_data < M:
            print(
                "Warning: M is larger than the number of data points, M is set to the number of data points."
            )
            M = N_data

        # TODO: parallelize this loop

        D_lst, p_lst = [], []
        rngs = spawn_rngs(self.seed if seed is None else seed, K)

        for rng in rngs:
            x_obs_gen, y_obs_gen, _, _, _, _ = self.sample(
                params,
                N=N,
                x_range=x_range,
                x_err_range=x_err_range,
                y_range=y_range,
                y_err_range=y_err_range,
                seed=rng,
            )

            selected = rng.choice(N_data, M, replace=False)
            if permutations is None:
                D, p = ks2d2s(x_obs[selected], y_obs[selected], x_obs_gen, y_obs_gen)
            else:
                D, p = ks2d2s_permutation(
                    x_obs_gen,
                    y_obs_gen,
                    x_obs[selected],
                    y_obs[selected],
                    permutations=permutations,
                    rng=rng,
                )

            D_lst.append(D)
            p_lst.append(p)

        return (D_lst[0], p_lst[0]) if K == 1 else (D_lst, p_lst)

    def energy_test(
        self,
        params: ArrayLike,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        *,
        N: int = 10000,
        M: int | None = None,
        K: int = 1,
        permutations: int = 200,
        two_tailed: bool = True,
        alpha: float = 0.05,
        scale: ArrayLike | None = None,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> tuple[float, float, bool] | tuple[float, float] | tuple[list, list, list]:
        """Run ``K`` iterations of the energy two-sample test against observed data.

        Two-tailed by default: a small p-value signals misfit when ``overfit``
        is False and overfitting when ``overfit`` is True (search fitters'
        weights stay one-tailed). See
        https://github.com/astro-jingtao/raddest/blob/main/docs/energy_usage.md#goodness-of-fit-energy_test
        for details.

        Parameters
        ----------
        params : array_like
            Model parameters passed to the conditional generator.
        x_obs, y_obs : ndarray
            Observed ``(x, y)`` data.
        N : int, default=10000
            Synthetic sample size per iteration.
        M : int or None, optional
            Observed points sub-sampled per iteration (None uses all data;
            clamped to ``x_obs.size`` with a notice if larger).
        K : int, default=1
            Number of independent test iterations.
        permutations : int, default=200
            Permutations per iteration (p-value floor ``1 / (1 + permutations)``).
        two_tailed : bool, default=True
            Return two-tailed p-values and the lower-tail ``overfit`` flag.
        alpha : float, default=0.05
            Lower-tail significance level for the ``overfit`` flag.
        scale : array_like, {'unit_variance'}, or None, optional
            Per-feature multipliers ``(2,)`` for the energy distance, or
            ``'unit_variance'`` (pooled inverse std per iteration).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            Bounds passed to :meth:`sample`.
        seed : int, numpy.random.Generator, or None, optional
            Seed override; None uses ``self.seed``.

        Returns
        -------
        E, p : float or list of float
            Energy distance and p-value (scalars if ``K == 1``, else lists).
        overfit : bool or list of bool, optional
            Returned only when ``two_tailed=True``.
        """

        self._check_generator_cond()

        N_data = x_obs.size

        if M is None:
            M = N_data

        if N_data < M:
            print(
                "Warning: M is larger than the number of data points, M is set to the number of data points."
            )
            M = N_data

        obs = np.stack([x_obs, y_obs], axis=1)

        E_lst, p_lst, overfit_lst = [], [], []
        rngs = spawn_rngs(self.seed if seed is None else seed, K)

        for rng in rngs:
            x_obs_gen, y_obs_gen, _, _, _, _ = self.sample(
                params,
                N=N,
                x_range=x_range,
                x_err_range=x_err_range,
                y_range=y_range,
                y_err_range=y_err_range,
                seed=rng,
            )

            selected = rng.choice(N_data, M, replace=False)
            gen = np.stack([x_obs_gen, y_obs_gen], axis=1)
            result = energy_test(
                gen,
                obs[selected],
                permutations=permutations,
                rng=rng,
                scale=scale,
                two_tailed=two_tailed,
                alpha=alpha,
            )
            E_lst.append(result[0])
            p_lst.append(result[1])
            if two_tailed:
                overfit_lst.append(result[2])

        result = (E_lst[0], p_lst[0]) if K == 1 else (E_lst, p_lst)
        if two_tailed:
            result = (*result, overfit_lst[0] if K == 1 else overfit_lst)
        return result
