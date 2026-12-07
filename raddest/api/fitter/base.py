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

from raddest.reg.constructor import construct_generator_cond, ks2d2s_permutation
from raddest.reg.energy import energy_test
from raddest.reg.mock import gen_xy_obs_prepare
from raddest.tools import fresh_seed, spawn_rngs

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


class BootstrapResult(NamedTuple):
    """Replicates of :meth:`RegressorEnergyGrad.bootstrap`: the refitted
    ``params`` ``(B, p)``, their ``std`` ``(p,)``, the normal interval
    ``ci_lower``/``ci_upper`` around the estimate, the ``method`` used,
    ``n_unique`` ``(B,)`` — the number of distinct data points per replicate —
    and, for ``'pairs'``, the design-averaged estimate ``mean`` (the replicate
    mean: every replicate drew a fresh synthetic design, so it averages the
    ``B * n_seeds`` designs of the refits) with its standard error against the
    truth ``mean_std`` (the sandwich's data part and ``std / sqrt(B)`` in
    quadrature); both None for ``'parametric'``, whose replicates are centred
    on the single-design estimate and do not average the design away."""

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
    :meth:`RegressorKS.confidence_set`: the searched parameter points
    ``params`` ``(G, p)`` — a grid's or a quasi-random point set's — with the
    two-sample statistic ``stat`` (the energy distance or the KS statistic)
    and its one-tailed permutation ``p``, the membership ``member``
    (``p > alpha``), the axis projections of the set (``lower``/``upper``,
    NaN where the set does not reach an axis), ``censored`` per axis (the set
    reaches the edge of the searched region: the end of a grid axis, or the
    outermost cell of a point set's box), and ``empty`` (no member at all)."""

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


CHECK_MODES = ("skip", "warn", "raise")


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
    params: list,
    alpha: float,
    *,
    method: str,
    n_points: int | None,
) -> ConfidenceSet:
    """The confidence set read off one evaluated parameter set: the members
    are the points with ``p > alpha``; each axis projection is the extent of
    the members along that axis. ``censored`` marks the axes on which the set
    reaches the edge of what was searched — the first or last value of a
    grid axis, or the outermost cell of a point set's box (one cell wide: the
    box's width over ``n_points`` on that axis). ``params`` is the set in its
    method's form: the axes of the grid, or the box of the point set."""
    n_par = len(params)
    points, stat, p = res_arr[:, :n_par], res_arr[:, n_par], res_arr[:, n_par + 1]
    member = p > alpha
    lower = np.full(n_par, np.nan)
    upper = np.full(n_par, np.nan)
    censored = np.zeros(n_par, dtype=bool)
    empty = not member.any()
    for j in range(n_par):
        reached = points[member, j]
        if reached.size == 0:
            continue
        lower[j], upper[j] = reached.min(), reached.max()
        if method == "grid":
            axis = np.asarray(params[j], dtype=float)
            censored[j] = bool(lower[j] == axis[0] or upper[j] == axis[-1])
        else:
            low, high = params[j]
            cell = (high - low) / n_points
            censored[j] = bool(lower[j] <= low + cell or upper[j] >= high - cell)
    return ConfidenceSet(points, stat, p, member, lower, upper, censored, empty)


class RegressorBase:
    """Common base: holds the two axis flows, the conditional generator, and
    the regressor's seed.

    ``seed`` is the one authority over the regressor's randomness (the
    estimator convention: a seed is a constructor argument). It is resolved
    once, at construction, to the int attribute ``seed`` — the value given, or
    a fresh draw when none was — and every random draw of the object's
    methods defaults to it: ``sample``, ``ks_test``, ``energy_test`` on this
    class, and on the subclasses ``fit``, ``covariance``, ``bootstrap``,
    ``confidence_set``, and the ML integration design. Two calls on one
    regressor therefore repeat each other; a regressor built without a seed
    draws one at construction, so two such regressors differ, and
    ``type(reg)(..., seed=reg.seed)`` repeats a regressor's randomness. The
    stateless tools keep a per-call ``seed`` as an explicit override.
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
        """
        Generate N data points.

        Parameters
        ----------
        params : dict
            Modle parameters used for the data generations.
        N : int, optional
            Number of points to generate. Default is 10000.
        x_range : tuple of (float, float), optional
            Range (min, max) for x values. Default is None.
            If None, x_range is set to [self.xflow.x_min, self.xflow.x_max].
        x_err_range : tuple of (float, float), optional
            Range (min, max) for x errors. Default is None.
            If None, x_err_range is set to [self.xflow.x_err_min, self.xflow.x_err_max].
        y_range : tuple of (float, float), optional
            Range (min, max) for y values. Default is None.
            If None, y_range is set to [self.yflow.x_min, self.yflow.x_max].
        y_err_range : tuple of (float, float), optional
            Range (min, max) for y errors. Default is None.
            If None, y_err_range is set to [self.yflow.x_err_min, self.yflow.x_err_max].
        seed : int, numpy.random.Generator or None, optional
            Seeds every random draw of the synthetic sample (both flow draws,
            their observation noise, the scatter, and the y observation
            noise); None (the default) uses the regressor's seed, so the same
            call on the same regressor returns the same sample — pass another
            seed for another draw. Default is None.

        Returns
        --------
        x_obs_gen : array_like
            Generated x values.
        y_obs_gen : array_like
            Generated y values.
        x_err_gen : array_like
            Generated x errors.
        y_err_gen : array_like
            Generated y errors.
        x_gen : array_like
            Generated x values.
        y_gen : array_like
            Generated y values.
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
        """
        Perform 2D-KS test with K times of iterations. N data points are generated, and M observed data points are selected for each iteration.

        Parameters
        ----------
        params : dict
            Parameters used for the data generator.
        x_obs : array_like
            Observed x values.
        y_obs : array_like
            Observed y values.
        N : int, optional
            Number of points to generate for the test. Default is 10000.
        M : int, optional
            Number of data points to select for the test. If None, M is set to the number of x_obs. Default is None.
        K : int, optional
            Number of iterations for the test. Default is 1.
        permutations : int or None, optional
            Which p-value the KS statistic is read with. None (the default)
            takes the analytic approximation of ``ndtest.ksnd.ks2d2s``, a
            cheap ranking that is not a calibrated test on a regression
            plane: at the true parameters of the log-linear mock its median
            is 0.27 to 0.36 and it rejects a true null in 24 to 35% of
            datasets at level 0.2 (300 null datasets per configuration) —
            compare p-values between candidate parameter sets rather than
            reading one as a verdict. An int takes the exact permutation
            p-value of the same statistic
            (:func:`raddest.reg.constructor.ks2d2s_permutation`): the pooled
            sample relabelled ``permutations`` times,
            ``p = (1 + #(D_perm >= D)) / (1 + permutations)``, exact under the
            null and floored at ``1 / (1 + permutations)``, at the cost of one
            statistic evaluation per relabelling (about 1 ms at ``N = 1000``
            against ``M = 2000``); for a verdict pass ``permutations=200``.
            Default is None.
        x_range : tuple of (float, float), optional
            Range (min, max) for generating x values. Default is None.
        x_err_range : tuple of (float, float), optional
            Range (min, max) for generating x errors. Default is None.
        y_range : tuple of (float, float), optional
            Range (min, max) for generating y values. Default is None.
        y_err_range : tuple of (float, float), optional
            Range (min, max) for generating y errors. Default is None.
        seed : int, numpy.random.Generator or None, optional
            Seeds each iteration's synthetic sample, observed-subset
            selection, and relabellings; None (the default) uses the
            regressor's seed, so the same call on the same regressor repeats
            its result. Default is None.

        Returns
        --------
        D or D_lst : float or list of float
            Single D value if K=1, otherwise list of D values.
        p or p_lst : float or list of float
            Single p value if K=1, otherwise list of p values.
        Notes
        ------
        If M is larger than the number of data points, M is set to the number of data points, and a warning is issued.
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
        """
        Run the energy two-sample test with K iterations between synthetic data
        generated from `params` and the observed data. N data points are
        generated, and M observed data points are selected for each iteration.
        Two-tailed by default: besides the statistic and the p-value, each
        iteration returns the overfit flag (the synthetic sample is closer to
        the observed sample than random splits are, at level `alpha`), which
        parameters fitted to this very data with the energy distance itself
        raise; the grid fitters' weights stay one-tailed.

        Parameters
        ----------
        params : dict
            Parameters used for the data generator.
        x_obs : array_like
            Observed x values.
        y_obs : array_like
            Observed y values.
        N : int, optional
            Number of points to generate for the test. Default is 10000.
        M : int, optional
            Number of data points to select for the test. If None, M is set to the number of x_obs. Default is None.
        K : int, optional
            Number of iterations for the test. Default is 1.
        permutations : int, optional
            Number of permutations per iteration; the p-value resolution is
            1 / (1 + permutations). Default is 200.
        two_tailed : bool, optional
            Two-tailed p-value plus the overfit flag. Default is True.
        alpha : float, optional
            Lower-tail level of the overfit flag. Default is 0.05.
        scale : array_like, str or None, optional
            Per-feature multipliers ``(2,)`` of the energy distance on the
            ``(x, y)`` plane, or ``'unit_variance'`` (``1 / std`` of every
            feature of the pooled synthetic-and-observed sample, computed per
            iteration; see `raddest.reg.energy.energy_test`): the raw units
            weight the features by their spread, so an axis spanning a wider
            range dominates the test. Default is None.
        seed : int, numpy.random.Generator or None, optional
            Seeds each iteration's synthetic sample, observed-subset
            selection, and permutation draws; None (the default) uses the
            regressor's seed, so the same call on the same regressor repeats
            its result. Default is None.
        x_range : tuple of (float, float), optional
            Range (min, max) for generating x values. Default is None.
            If None, the range is set from the flows (see `sample`).
        x_err_range : tuple of (float, float), optional
            Range (min, max) for generating x errors. Default is None.
        y_range : tuple of (float, float), optional
            Range (min, max) for generating y values. Default is None.
        y_err_range : tuple of (float, float), optional
            Range (min, max) for generating y errors. Default is None.

        Returns
        --------
        E or E_lst : float or list of float
            Single energy distance if K=1, otherwise list of energy distances.
        p or p_lst : float or list of float
            Single p value if K=1, otherwise list of p values.
        overfit or overfit_lst : bool or list of bool
            Only with `two_tailed`: True when the synthetic sample lies in the
            lower tail of the permutation null at level `alpha`.
        Notes
        ------
        If M is larger than the number of data points, M is set to the number of data points, and a warning is issued.
        Each iteration costs O((N + M)^2 * permutations); reduce N or
        permutations for large datasets.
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
