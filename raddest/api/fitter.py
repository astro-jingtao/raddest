"""Fitter classes: likelihood-based (ML) and grid-search (KS / energy)
regressors for the flow-based (x, y) regression models."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Callable, NamedTuple
import warnings

import emcee
import jax
from jax import jit, vmap
import jax.numpy as jnp
from jax.scipy.stats import norm, t as student_t
from ndtest.ksnd import ks2d2s
import numpy as np
from numpy.typing import ArrayLike
import optax
from scipy.stats import norm as scipy_norm, qmc, t as student_t_scipy

from raddest.api.utils import (
    to_each_piece_params as _to_each_piece_params,
    to_each_piece_params_studentT as _to_each_piece_params_studentT,
)
from raddest.grid_search import (
    child_seeds,
    gen_new_grid_mean_std,
    gen_new_grid_quantile,
    get_weighted_res,
    grid_search,
    parser_anylinear,
    print_mean_std_loglinear,
    zoom_in_grid,
)
from raddest.reg.constructor import (
    construct_generator_cond,
    construct_ks_compare,
    construct_ks_compare_jax,
    construct_likelihood,
    construct_linear_step,
    construct_linear_student_t_step,
    construct_log_likelihood,
    construct_saturated_linear_step,
    construct_trainer,
    ks2d2s_permutation,
    parse_piecewise_params as _parse_piecewise_params,
    piecewise_linear_step_factory,
)
from raddest.reg.energy import (
    DEFAULT_WEIGHT,
    EnergyLoss,
    SandwichCovariance,
    assemble_sandwich,
    check_batch_size,
    check_weight,
    construct_energy_compare,
    construct_energy_compare_jax,
    construct_energy_loss,
    energy_test,
    is_unit_variance,
)
from raddest.reg.func import generate_piecewise_linear, saturated_linear_smooth
from raddest.reg.func_jax import (
    generate_piecewise_linear_jax,
    linear_scatter_jax,
    loglinear_scatter_jax,
    saturated_linear_smooth_jax,
)
from raddest.reg.map import get_w_add_lognorm, get_xyw_trans
from raddest.reg.mock import (
    gen_xy_obs_prepare,
    linear_scatter,
    loglinear_scatter,
    loglinear_scatter_student_t,
)
from raddest.tools import data_hash, fresh_seed, int_seeds, spawn_rngs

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


class GridConfidenceSet(NamedTuple):
    """Result of :meth:`RegressorEnergyPT.confidence_set` and
    :meth:`RegressorKS.confidence_set`: the grid points ``params`` ``(G, p)``
    with the two-sample statistic ``stat`` (the energy distance or the KS
    statistic) and its one-tailed permutation ``p``, the membership
    ``member`` (``p > alpha``), the axis projections of the set
    (``lower``/``upper``, NaN where the set does not reach an axis),
    ``censored`` per axis (the projection touches the grid boundary), and
    ``empty`` (no member at all)."""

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


def _grid_confidence_set(res_arr: np.ndarray, params_list: list, alpha: float) -> GridConfidenceSet:
    """The confidence set read off one evaluated grid: the members are the
    points with ``p > alpha``; each axis projection is the extent of the
    members along that axis, ``censored`` where it reaches the grid's end."""
    n_par = len(params_list)
    params, stat, p = res_arr[:, :n_par], res_arr[:, n_par], res_arr[:, n_par + 1]
    member = (p > alpha).reshape([len(axis) for axis in params_list])
    lower = np.full(n_par, np.nan)
    upper = np.full(n_par, np.nan)
    censored = np.zeros(n_par, dtype=bool)
    empty = not member.any()
    for j, axis in enumerate(params_list):
        projection = member.any(axis=tuple(k for k in range(n_par) if k != j))
        if projection.any():
            lower[j] = np.min(axis[projection])
            upper[j] = np.max(axis[projection])
            censored[j] = bool(projection[0] or projection[-1])
    return GridConfidenceSet(params, stat, p, member.ravel(), lower, upper, censored, empty)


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


# TODO: cache x_ext, y_ext, w ?
class RegressorML(RegressorBase):
    """Likelihood-based regressor: jit-compiled likelihood, gradient step,
    trainer, and posterior tools built from a conditional probability."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        *,
        p_cond: Callable,
        step_constructor: Callable,
        get_w_add: Callable | None = None,
        func_x2y: Callable | None = None,
        log_prior: Callable | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """
        log_prior: callable, log_prior(params) -> log(P(params))
        seed: the regressor's seed (see RegressorBase) — the default of every
            integration design the methods build
        """

        super().__init__(xflow, yflow, func_x2y=func_x2y, seed=seed)

        self._likelihood_ext = construct_likelihood(p_cond)
        self._log_likelihood_ext, self._d_log_likelihood_ext, self._dd_log_likelihood_ext = (
            construct_log_likelihood(self._likelihood_ext)
        )
        self._v_log_likelihood_ext = vmap(self._log_likelihood_ext, in_axes=(0, None, None, None))

        self.step = step_constructor(self._d_log_likelihood_ext)
        self.get_w_add = get_w_add
        self.trainer = construct_trainer(self._log_likelihood_ext, self.step)
        self.log_prior = log_prior if log_prior is not None else lambda params: 0.0

        @jit
        def _log_posterior_ext(
            params: jax.Array, x_ext: jax.Array, y_ext: jax.Array, w: jax.Array, n_sample: int
        ) -> jax.Array:
            # we use the mean of the log-likelihood as the loss
            # here we multiply the number of samples to get the truu log-likelihood
            return self._log_likelihood_ext(params, x_ext, y_ext, w) * n_sample + self.log_prior(
                params
            )

        self._log_posterior_ext = _log_posterior_ext
        self._v_log_posterior_ext = vmap(_log_posterior_ext, in_axes=(0, None, None, None, None))

    def get_ext_data(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        *,
        n: int = 21,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        flow_batch_size: int | None = None,
        kde_batch_size: int | None = 10000,
        ignore_y_err_c_y: bool = False,
        int_method: str = "ghq",
        seed: int | np.random.Generator | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Integration points and weights via get_xyw_trans (ranges default
        from the flows). ``seed`` fixes the integration design's random
        draws (the 20000-point KDE sample of p(y), the Sobol scramble for
        ``int_method='qmc'``); None (the default) uses the regressor's seed,
        so every call on one regressor builds the same design — ``fit`` and
        ``get_cov`` share it by default."""

        x_range, x_err_range, y_range, y_err_range = self._set_range(
            x_range, x_err_range, y_range, y_err_range
        )

        x_ext, y_ext, w = get_xyw_trans(
            x_obs,
            y_obs,
            x_err,
            y_err,
            flowx=self.xflow.flow,
            flowy=self.yflow.flow,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
            int_method=int_method,
            ignore_y_err_c_y=ignore_y_err_c_y,
            flow_batch_size=flow_batch_size,
            kde_batch_size=kde_batch_size,
            get_w_add=self.get_w_add,
            x_transfer=self.xflow.transfer,
            x_transfer_params=self.xflow.transfer_params,
            y_transfer=self.yflow.transfer,
            y_transfer_params=self.yflow.transfer_params,
            n=n,
            seed=self.seed if seed is None else seed,
        )

        return x_ext, y_ext, w

    def _cov_from_design(
        self, x_obs: ArrayLike, params: ArrayLike, x_ext: jax.Array, y_ext: jax.Array, w: jax.Array
    ) -> jax.Array:
        """Covariance from the negative inverse Hessian of the log-likelihood
        on the given integration design, scaled per sample."""

        # make sure params is a jnp array
        # it will affect the shape of the hessian
        params = jnp.asarray(params)

        n_sample = np.asarray(x_obs).size
        hessian = self._dd_log_likelihood_ext(params, x_ext, y_ext, w)
        # we use the mean of the log-likelihood as the loss
        # here we divide the number of samples to get the true covariance
        return -jnp.linalg.inv(hessian[0][0]) / n_sample

    def _ext_design(self, **kwargs: ArrayLike) -> dict:
        """The integration design as a dictionary: ``get_ext_data``'s keyword
        arguments with their defaults filled in, the ranges resolved to the
        flows' when omitted, and the seed resolved (the regressor's unless
        given) — what :meth:`fit` records and :meth:`get_cov` compares."""
        design = {
            "n": 21,
            "flow_batch_size": None,
            "kde_batch_size": 10000,
            "ignore_y_err_c_y": False,
            "int_method": "ghq",
            "seed": self.seed,
            **kwargs,
        }
        if design["seed"] is None:
            design["seed"] = self.seed
        names = ("x_range", "x_err_range", "y_range", "y_err_range")
        resolved = self._set_range(*(kwargs.get(name) for name in names))
        for name, r in zip(names, resolved):
            design[name] = tuple(float(v) for v in r)
        return design

    def get_cov(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        params: ArrayLike | None = None,
        *,
        last_fit: bool = False,
        check: str = "warn",
        **kwargs: ArrayLike,
    ) -> jax.Array:
        """Covariance from the negative inverse Hessian of the log-likelihood,
        scaled per sample, on an integration design.

        The design is the regressor's seed (the one ``fit`` built its design
        from) and the keyword arguments of ``get_ext_data`` (``n``, the
        ranges, ``int_method``, the batch sizes), so by default the covariance
        of a fit is evaluated on that fit's design. ``last_fit=True`` takes
        ``params`` and the whole design from the last :meth:`fit`
        (``fit_record_``); otherwise ``check`` compares what was given with
        the fit's — ``'warn'`` (default) lists every difference in a
        UserWarning, ``'raise'`` raises, ``'skip'`` compares nothing.

        Raises
        ------
        ValueError
            ``params`` missing without ``last_fit=True``; ``last_fit=True``
            before any fit or with ``params`` or a design keyword given; an
            unknown ``check``; a mismatch under ``check='raise'``.

        Warns
        -----
        UserWarning
            Under ``check='warn'``, when the data, ``params``, or a design
            keyword differ from the last fit's.
        """
        _check_mode(check)
        if last_fit:
            explicit = ["params"] if params is not None else []
            if explicit or kwargs:
                raise ValueError(
                    "get_cov(last_fit=True) takes the design of the last fit; leave "
                    f"these arguments at their defaults: {', '.join(explicit + list(kwargs))}"
                )
            record = _last_record(self, "get_cov")
            params, design = record.params, dict(record.design)
        else:
            if params is None:
                raise ValueError("get_cov needs params, or last_fit=True")
            design = self._ext_design(**kwargs)
            record = getattr(self, "fit_record_", None)
            _design_check(
                "get_cov",
                record,
                fit_design={} if record is None else record.design,
                given_design=design,
                given_params=np.asarray(params, dtype=float),
                data_hash_=data_hash(x_obs, x_err, y_obs, y_err),
                check=check,
            )
        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **design)

        return self._cov_from_design(x_obs, params, x_ext, y_ext, w)

    def log_likelihood(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        params: ArrayLike,
        **kwargs: ArrayLike,
    ) -> jax.Array:
        """Total (per-sample-scaled) log-likelihood on the integration grid."""

        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **kwargs)

        n_sample = x_obs.size
        # we use the mean of the log-likelihood as the loss
        # here we multiply the number of samples to get the true log-likelihood

        return self._v_log_likelihood_ext(self._get_v_params(params), x_ext, y_ext, w) * n_sample

    def log_posterior(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        params: ArrayLike,
        **kwargs: ArrayLike,
    ) -> jax.Array:
        """Log-likelihood plus log_prior on the integration grid."""

        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **kwargs)
        n_sample = x_obs.size
        return self._v_log_posterior_ext(self._get_v_params(params), x_ext, y_ext, w, n_sample)

    def fit(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        *,
        params_0: ArrayLike,
        lr: float = 1e-3,
        n_step: int = 1_000_000,
        atol: float = 1e-3,
        rtol: float = 1e-3,
        verbose: bool = False,
        **kwargs: ArrayLike,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Gradient fit via the compiled trainer; returns (params_ml,
        params_std, cov). The covariance is evaluated on the integration
        design the trainer optimized on (one ``get_ext_data`` call, whatever
        ``seed`` says). The fit records its data digest, estimate, and
        design as ``fit_record_`` (:class:`MLFitRecord`) for :meth:`get_cov`."""

        params_ml: jnp.ndarray
        params_std: jnp.ndarray
        cov: jnp.ndarray

        design = self._ext_design(**kwargs)
        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **design)

        params_ml = jnp.asarray(
            self.trainer(
                params_0,
                x_ext,
                y_ext,
                w,
                lr=lr,
                n_step=n_step,
                atol=atol,
                rtol=rtol,
                verbose=verbose,
            )
        )

        cov = self._cov_from_design(x_obs, params_ml, x_ext, y_ext, w)

        params_std = jnp.sqrt(jnp.diag(cov))

        self.fit_record_ = MLFitRecord(
            data_hash(x_obs, x_err, y_obs, y_err), np.asarray(params_ml, dtype=float), design
        )

        return params_ml, params_std, cov

    def get_posterior_qmc(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        *,
        l_bounds: ArrayLike,
        u_bounds: ArrayLike,
        m: int = 15,
        seed: int | np.random.Generator | None = None,
        **kwargs: ArrayLike,
    ) -> tuple[np.ndarray, jax.Array]:
        """Sobol-QMC posterior grid over [l_bounds, u_bounds] with importance
        weights exp(log_posterior - max). ``seed`` fixes the Sobol scramble
        and, through a child, the integration design of the posterior
        evaluation; None (the default) uses the regressor's seed."""

        if len(l_bounds) != len(u_bounds):
            raise ValueError("l_bounds and u_bounds should have the same length.")

        # the integration design comes from the seed itself (the design of a
        # fit on this regressor), the scramble from a child of it
        seed = self.seed if seed is None else seed
        sobol_rng = spawn_rngs(seed, 1)[0]
        d = len(l_bounds)
        sampler = qmc.Sobol(d=d, scramble=True, seed=sobol_rng)

        params_grid = qmc.scale(sampler.random_base2(m=m), l_bounds, u_bounds)

        log_posterior = self.log_posterior(
            x_obs, x_err, y_obs, y_err, params_grid, seed=seed, **kwargs
        )

        weight = jnp.exp(log_posterior - jnp.nanmax(log_posterior))

        return params_grid, weight

    def get_posterior_mcmc(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        *,
        ndim: int,
        initial_state: ArrayLike,
        nsteps: int = 10000,
        sampler_kwargs: dict | None = None,
        run_mcmc_kwargs: dict | None = None,
        sampler: emcee.EnsembleSampler | None = None,
        seed: int | np.random.Generator | None = None,
        **kwargs: ArrayLike,
    ) -> emcee.EnsembleSampler:
        """Run emcee on the log posterior over the pre-computed grid.
        ``seed`` fixes the chain's random moves and the integration design;
        None (the default) uses the regressor's seed, so the design is the
        one a ``fit`` on this regressor built. A sampler passed in keeps its
        own random state (set its ``random_state`` instead)."""

        if sampler_kwargs is None:
            sampler_kwargs = {}

        if run_mcmc_kwargs is None:
            run_mcmc_kwargs = {}

        # the integration design comes from the seed itself, the chain from a
        # child of it
        seed = self.seed if seed is None else seed
        chain_rng = spawn_rngs(seed, 1)[0]
        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, seed=seed, **kwargs)

        def log_prob_target(params: jax.Array) -> jax.Array:
            n_sample = x_obs.size
            log_p = self._v_log_posterior_ext(self._get_v_params(params), x_ext, y_ext, w, n_sample)
            # nan to -inf
            return jnp.where(jnp.isnan(log_p), -jnp.inf, log_p)

        initial_state = jnp.asarray(initial_state)

        if sampler is None:
            nwalkers = initial_state.shape[0]
            sampler = emcee.EnsembleSampler(
                nwalkers, ndim, log_prob_target, vectorize=True, **sampler_kwargs
            )
            # a fresh sampler starts from numpy's global RNG state; the seed
            # replaces it with a private one
            sampler.random_state = np.random.RandomState(
                int(chain_rng.integers(2**31 - 1))
            ).get_state()

        sampler.run_mcmc(initial_state, nsteps, **run_mcmc_kwargs)

        return sampler

    def _get_v_params(self, params: ArrayLike) -> jax.Array:
        params = jnp.asarray(params)
        if params.ndim == 1:
            params = params[None, :]
        return params


class LogLinearML(RegressorML):
    """Log-linear ML regressor: y = 10^(k log10 x + b + sig * eps)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        log_prior: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """p_cond: lognormal of log10 y around the log-linear prediction;
        ``seed``: the regressor's seed."""

        @jit
        def loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            return params[0] * jnp.log10(jnp.abs(x)) + params[1]

        @jit
        def lognorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (...), sig

            return:
            if (x < 0) or (y < 0) -> 0
            else -> gaussian(log10(y)|loc(x, params[:-1]), params[-1])

            notes:
            This is p(log10(y)|loc, scale), while p(y|loc, scale) = p(log10(y)|loc, scale)/y/ln(10)
            Addtional cofficients should be absorbed in weight
            """
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                norm.pdf(
                    jnp.log10(jnp.abs(y)), loc=loglinear_jax(x, params[:-1]), scale=params[-1]
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                return jnp.where(params[-1] <= 0, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=lognorm,
            step_constructor=construct_linear_step,
            get_w_add=get_w_add_lognorm,
            func_x2y=loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )


class SaturatedLogLinearML(RegressorML):
    """Saturated log-linear ML regressor (smooth exponential tails around a
    linear core in log10 space)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        width: float = 0.1,
        log_prior: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """width: sigmoid transition width of saturated_linear_smooth;
        ``seed``: the regressor's seed."""

        def saturated_loglinear_scatter(x: ArrayLike, params: ArrayLike) -> np.ndarray:
            params_loglinear = params[:-1]
            sig = params[-1]
            k, b, x0, x1, c0, c1 = params_loglinear
            log10_y_pred = saturated_linear_smooth(
                np.log10(x), k=k, b=b, x0=x0, x1=x1, c0=c0, c1=c1, width=width
            )
            return np.power(10, log10_y_pred + np.random.normal(scale=sig, size=x.shape))

        @jit
        def saturated_loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (k, b, x0, x1, c0, c1)
            """
            k, b, x0, x1, c0, c1 = params
            log10_y_pred = saturated_linear_smooth_jax(
                jnp.log10(jnp.abs(x)), k=k, b=b, x0=x0, x1=x1, c0=c0, c1=c1, width=width
            )
            return log10_y_pred

        @jit
        def lognorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                norm.pdf(
                    jnp.log10(jnp.abs(y)),
                    loc=saturated_loglinear_jax(x, params[:-1]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                k, _b, x0, x1, c0, c1, sig = params
                is_bad = (sig <= 0) | (x0 > x1) | ((c1 - c0) * k < 0)
                return jnp.where(is_bad, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=lognorm,
            step_constructor=construct_saturated_linear_step,
            get_w_add=get_w_add_lognorm,
            func_x2y=saturated_loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )


class PiecewiseLogLinearML(RegressorML):
    """Piecewise log-linear ML regressor with n_piece sigmoid-blended
    segments."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        n_piece: int,
        *,
        width: float = 0.05,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        log_prior: Callable | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """A_eq/b_eq optionally constrain updates to the hyperplane
        A_eq @ params + b_eq = 0; ``seed``: the regressor's seed."""

        self.n_piece = n_piece
        piecewise_linear = generate_piecewise_linear(n_piece)
        piecewise_linear_jax = generate_piecewise_linear_jax(n_piece)

        def piecewise_loglinear_scatter(x: ArrayLike, params: ArrayLike) -> np.ndarray:

            sig = params[-1]
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params[:-1])
            log10_y_pred = piecewise_linear(
                np.log10(x), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return np.power(10, log10_y_pred + np.random.normal(scale=sig, size=x.shape))

        @jit
        def piecewise_loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (b0, x0) + k_lst + dx_lst
            """
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params)
            log10_y_pred = piecewise_linear_jax(
                jnp.log10(jnp.abs(x)), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return log10_y_pred

        @jit
        def lognorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            # print(len(params))
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                norm.pdf(
                    jnp.log10(jnp.abs(y)),
                    loc=piecewise_loglinear_jax(x, params[:-1]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                sig = params[-1]
                _, _, _, dx_lst = self.parse_piecewise_params(params[:-1])
                is_bad = jnp.any(dx_lst <= 0) | (sig <= 0)
                return jnp.where(is_bad, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=lognorm,
            step_constructor=piecewise_linear_step_factory(n_piece, A_eq=A_eq, b_eq=b_eq),
            get_w_add=get_w_add_lognorm,
            func_x2y=piecewise_loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )

    def parse_piecewise_params(self, params: ArrayLike) -> tuple:
        """Split flat params into (b0, x0, k_lst, dx_lst)."""
        return _parse_piecewise_params(self.n_piece, params)

    def to_each_piece_params(self, params: ArrayLike) -> tuple:
        """Regroup flat params per segment."""
        return _to_each_piece_params(self.n_piece, params)


# TODO: to implement
class PiecewiseLogLinearStudentTML(RegressorML):
    """Piecewise log-linear ML regressor with student-t scatter (TODO:
    incomplete — instantiating currently raises NameError; see TODO.md)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        n_piece: int,
        *,
        width: float = 0.05,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        log_prior: Callable | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """Same layout as PiecewiseLogLinearML with a student-t scatter;
        ``seed``: the regressor's seed."""

        self.n_piece = n_piece
        piecewise_linear = generate_piecewise_linear(n_piece)
        piecewise_linear_jax = generate_piecewise_linear_jax(n_piece)

        def piecewise_loglinear_scatter(x: ArrayLike, params: ArrayLike) -> np.ndarray:

            df, sig = params[-2:]
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params[:-2])
            log10_y_pred = piecewise_linear(
                np.log10(x), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return np.power(10, log10_y_pred + student_t_scipy.rvs(df, scale=sig, size=x.shape))

        @jit
        def piecewise_loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (b0, x0) + k_lst + dx_lst
            """
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params)
            log10_y_pred = piecewise_linear_jax(
                jnp.log10(jnp.abs(x)), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return log10_y_pred

        @jit
        def logstudent_t(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            # print(len(params))
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                student_t.pdf(
                    jnp.log10(jnp.abs(y)),
                    params[-2],
                    loc=piecewise_loglinear_jax(x, params[:-2]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                df, sig = params[-2:]
                _, _, _, dx_lst = self.parse_piecewise_params(params[:-2])
                is_bad = jnp.any(dx_lst <= 0) | (sig <= 0) | (df <= 0)
                return jnp.where(is_bad, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=logstudent_t,
            # F821: the student-T piecewise step factory is not implemented yet —
            # instantiating this class raises NameError until it exists (TODO.md).
            step_constructor=piecewise_linear_studentT_step_factory(  # noqa: F821
                n_piece, A_eq=A_eq, b_eq=b_eq
            ),
            get_w_add=get_w_add_lognorm,
            func_x2y=piecewise_loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )

    def parse_piecewise_params(self, params: ArrayLike) -> tuple:
        """Split flat params into (b0, x0, k_lst, dx_lst)."""
        return _parse_piecewise_params(self.n_piece, params)

    def to_each_piece_params(self, params: ArrayLike) -> tuple:
        """Regroup flat params per segment (student-t layout)."""
        return _to_each_piece_params_studentT(self.n_piece, params)


class LogLinearStudentTML(RegressorML):
    """Log-linear student-t ML regressor (see arXiv:2411.02380)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        log_prior: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """p_cond: student-t of log10 y around the log-linear prediction;
        ``seed``: the regressor's seed."""

        @jit
        def loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            return params[0] * jnp.log10(jnp.abs(x)) + params[1]

        @jit
        def logstudent_t(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (...), sig

            return:
            if (x < 0) or (y < 0) -> 0
            else -> student_t(log10(y)|loc(x, params[:-1]), df=params[-2], sigma=params[-1])

            notes:
            This is p(log10(y)|loc, scale), while p(y|loc, scale) = p(log10(y)|loc, scale)/y/ln(10)
            Addtional cofficients should be absorbed in weight
            """
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                student_t.pdf(
                    jnp.log10(jnp.abs(y)),
                    params[-2],
                    loc=loglinear_jax(x, params[:-2]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                return jnp.where((params[-1] <= 0) | (params[-2] <= 0), -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=logstudent_t,
            step_constructor=construct_linear_student_t_step,
            get_w_add=get_w_add_lognorm,  # same as lognorm
            func_x2y=loglinear_scatter_student_t,
            log_prior=log_prior,
            seed=seed,
        )


class LinearML(RegressorML):
    """Linear ML regressor: y = k x + b + sig * eps."""

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, *, seed: int | np.random.Generator | None = None
    ) -> None:
        """p_cond: gaussian of y around the linear prediction; ``seed``: the
        regressor's seed."""

        @jit
        def linear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            return params[0] * x + params[1]

        @jit
        def linearnorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (...), sig

            return:
            gaussian(y|loc(x, params[:-1]), params[-1])

            notes:
            No addtinonal cofficients needed
            """
            return norm.pdf(y, loc=linear_jax(x, params[:-1]), scale=params[-1])

        super().__init__(
            xflow,
            yflow,
            p_cond=linearnorm,
            step_constructor=construct_linear_step,
            get_w_add=None,
            func_x2y=linear_scatter,
            seed=seed,
        )


class RegressorGrid(RegressorBase):
    """Grid-search regressor comparing synthetic and observed distributions.

    The comparison statistic used to weight the grid is decided by
    ``compare_constructor``, which is called as
    ``compare_constructor(generator_cond, x_gen, x_obs_gen, y_kdt, y_err_kdt,
    x_obs=..., y_obs=..., y_min=..., y_max=...)`` and must return
    ``compare(*params, seed=None) -> (stat, p_value)``; ``y_min``/``y_max``
    are the configured y range, the clip bounds of the synthetic y at every
    grid point. On the numpy backend ``fit`` passes each grid point its own
    ``seed`` (an int, a child of the regressor's) for the point's draws.
    The base class binds none; statistic subclasses bind their own (the KS
    layer below, the permutation energy test, ...). The regressor's ``seed``
    (see :class:`RegressorBase`) fixes the synthetic side of ``fit`` and
    ``confidence_set``: the inputs shared by every grid point and every
    grid point's own draws, on both backends.
    """

    compare_constructor: Callable | None = None

    # Grid evaluation backend: 'numpy' runs one joblib worker per grid point
    # (the compare closure must then stay jax-free, or every worker process
    # would allocate its own GPU context and OOM); 'jax' evaluates the whole
    # grid inside this process through compare_batch_constructor instead.
    backend = "numpy"
    compare_batch_constructor = None

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        func_x2y: Callable,
        *,
        parser: Callable,
        print_mean_std: Callable,
        gen_new_grid: str | Callable = "mean_std",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """gen_new_grid: 'mean_std', 'quantile', or a custom callable;
        ``seed``: the regressor's seed."""

        if func_x2y is None:
            raise ValueError("No function to convert x to y is provided.")

        super().__init__(xflow, yflow, func_x2y=func_x2y, seed=seed)

        self.parser = parser
        self.print_mean_std = print_mean_std

        if isinstance(gen_new_grid, str):
            self.gen_new_grid_name = gen_new_grid
            if gen_new_grid == "mean_std":
                self.gen_new_grid = gen_new_grid_mean_std
            elif gen_new_grid == "quantile":
                self.gen_new_grid = gen_new_grid_quantile
            else:
                raise ValueError(f"Unknown gen_new_grid: {gen_new_grid}")
        elif callable(gen_new_grid):
            self.gen_new_grid_name = "custom"
            self.gen_new_grid = gen_new_grid

    def _set_gen_new_grid_kwargs(self, gen_new_grid_kwargs: dict | None) -> dict:
        if gen_new_grid_kwargs is None:
            gen_new_grid_kwargs = {}
        return gen_new_grid_kwargs

    def _set_gen_new_grid_refine_kwargs(self, gen_new_grid_refine_kwargs: dict | None) -> dict:
        if gen_new_grid_refine_kwargs is None:
            gen_new_grid_refine_kwargs = {}

        if "n" not in gen_new_grid_refine_kwargs:
            gen_new_grid_refine_kwargs["n"] = 20

        return gen_new_grid_refine_kwargs

    def _prepare_grid_compare(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        *,
        N: int,
        x_range: tuple[float, float] | None,
        x_err_range: tuple[float, float] | None,
        y_range: tuple[float, float] | None,
        y_err_range: tuple[float, float] | None,
        compare_constructor: Callable | None = None,
        batch_kwargs: dict | None = None,
    ) -> tuple[Callable, Callable | None, int, int]:
        """The setup shared by :meth:`fit` and :meth:`confidence_set`: the
        synthetic-side inputs shared by every grid point, the backend's
        compare callables, and the child seeds (of the regressor's ``seed``)
        of the zoom-in and refinement grid evaluations. ``compare_constructor``
        replaces the class's binding for the numpy compare (the KS inversion
        builds the permutation p-value its test needs); None is the binding.
        ``batch_kwargs`` are extra keyword arguments of the jax batch
        constructor (the KS inversion passes its permutation count)."""
        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)

        x_range, x_err_range, y_range, y_err_range = self._set_range(
            x_range, x_err_range, y_range, y_err_range, return_numpy=True
        )

        design_seed, grid_seed, refine_seed = child_seeds(self.seed, 3)

        x_gen, _, x_obs_gen, y_kdt, y_err_kdt = gen_xy_obs_prepare(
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
            seed=design_seed,
        )

        # Build the compare closure here, not as a module-level jax-using function:
        # with the numpy backend each process in zoom_in_grid must not import
        # jax or it will OOM.
        if compare_constructor is None:
            compare_constructor = self.compare_constructor
        compare = compare_constructor(
            self.generator_cond,
            x_gen,
            x_obs_gen,
            y_kdt,
            y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
            y_min=y_range[0],
            y_max=y_range[1],
        )

        batch_compare = None
        if self.backend == "jax":
            batch_compare = self.compare_batch_constructor(
                self.func_x2y_jax,
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                y_min=y_range[0],
                y_max=y_range[1],
                **(batch_kwargs or {}),
            )
        return compare, batch_compare, grid_seed, refine_seed

    def fit(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        *,
        params_list: list,
        N: int = 1000,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        num_process: int = 10,
        max_i: int = 10,
        rtol: float = 1e-3,
        atol: float = 1e-3,
        verbose: bool = False,
        refine: bool = True,
        gen_new_grid_kwargs: dict | None = None,
        gen_new_grid_refine_kwargs: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit model parameters to observed data using grid-based search and refinement.

        This method performs a grid search over the specified parameter space to fit
        the model to observed ``(x_obs, y_obs)`` data. It generates synthetic data
        using the configured flows and parameters, compares the synthetic and observed
        distributions via the bound two-sample compare statistic, and iteratively zooms into regions of
        low distribution difference. An optional refinement step performs a final dense
        grid search around the best-fit region obtained from the zoom-in procedure.

        The fit's randomness all derives from the regressor's ``seed``
        (:class:`RegressorBase`): the inputs shared by every grid point (the
        x draw with its observation noise and the y error-matching table),
        every grid point's own draws (scatter, observation noise,
        permutations — one child seed per point, on the numpy backend), and
        the jax backend's noise and masks, so two fits on one regressor are
        identical whatever numpy's global RNG holds.

        Parameters
        ----------
        x_obs : array_like
            Observed x data.
        y_obs : array_like
            Observed y data.
        params_list : list
            List defining the initial parameter grid. Each element specifies the
            grid for one model parameter.
        N : int, default=1000
            Number of samples to generate for the synthetic dataset at each grid
            evaluation.
        x_range : array_like or None, optional
            Range of error-free x values to consider. If None, an internal default is used.
        x_err_range : array_like or None, optional
            Range of x observational errors. If None, an internal default is used.
        y_range : array_like or None, optional
            Range of error-free y values to consider; it also bounds the
            synthetic y generated from the model. If None, an internal default is used.
        y_err_range : array_like or None, optional
            Range of y observational errors. If None, an internal default is used.
        num_process : int, default=10
            Number of parallel processes used during grid evaluation. Ignored
            when the regressor runs its jax grid backend, which evaluates the
            whole grid in this process.
        max_i : int, default=10
            Maximum number of zoom-in iterations for the adaptive grid search.
        rtol : float, default=1e-3
            Relative tolerance for convergence in the zoom-in grid search.
        atol : float, default=1e-3
            Absolute tolerance for convergence in the zoom-in grid search.
        verbose : bool, default=False
            If True, print progress information during fitting.
        refine : bool, default=True
            If True, perform an additional refined grid search around the best-fit
            region obtained from the zoom-in procedure.
        gen_new_grid_kwargs : dict or None, optional
            Keyword arguments passed to ``gen_new_grid`` during the initial zoom-in
            grid generation.
        gen_new_grid_refine_kwargs : dict or None, optional
            Keyword arguments passed to ``gen_new_grid`` during the refinement step.

        Returns
        -------
        params_mean : ndarray
            Weighted mean of the fitted parameters.
        params_std : ndarray
            Weighted standard deviation of the fitted parameters: a width of
            the final grid under its p-values, not a confidence interval —
            :meth:`RegressorEnergyPT.confidence_set` and
            :meth:`RegressorKS.confidence_set` invert a test for that.
        res_arr : ndarray
            Array containing the grid search results. Each row corresponds to one
            grid point, with parameter values and their associated test statistic and p-value.
        """

        if self.compare_constructor is None:
            raise ValueError(
                f"{type(self).__name__} binds no compare_constructor; a "
                "two-sample statistic is required to weight the grid."
            )
        if self.backend == "jax":
            if self.compare_batch_constructor is None:
                raise ValueError(
                    f"{type(self).__name__} defines no jax grid backend; fit with backend='numpy'."
                )
            if getattr(self, "func_x2y_jax", None) is None:
                raise ValueError(
                    f"{type(self).__name__} provides no "
                    "func_x2y_jax; the jax grid backend needs a "
                    "differentiable scatter function."
                )

        gen_new_grid_kwargs = self._set_gen_new_grid_kwargs(gen_new_grid_kwargs)

        gen_new_grid_refine_kwargs = self._set_gen_new_grid_refine_kwargs(
            gen_new_grid_refine_kwargs
        )

        compare, batch_compare, grid_seed, refine_seed = self._prepare_grid_compare(
            x_obs,
            y_obs,
            N=N,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
        )

        w_index = len(params_list) + 1

        this_gen_new_grid = partial(self.gen_new_grid, **gen_new_grid_kwargs)

        res_arr = zoom_in_grid(
            compare,
            params_list,
            w_index,
            self.parser,
            this_gen_new_grid,
            print_mean_std=self.print_mean_std,
            num_process=num_process,
            max_i=max_i,
            rtol=rtol,
            atol=atol,
            verbose=verbose,
            batch_func=batch_compare,
            seed=grid_seed,
        )

        n_par = len(params_list)

        if refine:
            params_list_refine = self.gen_new_grid(
                res_arr, n_par=n_par, w_index=w_index, **gen_new_grid_refine_kwargs
            )
            res_arr = grid_search(
                compare,
                params_list_refine,
                self.parser,
                num_process=num_process,
                batch_func=batch_compare,
                seed=refine_seed,
            )

        params_mean, params_std = get_weighted_res(
            res_arr[:, :n_par].T, res_arr[:, w_index], std_min=0
        )

        return params_mean, params_std, res_arr


class RegressorKS(RegressorGrid):
    """Grid regressor weighting the zoom-in grid by the 2D two-sample KS test.

    The KS binding of the grid machinery: ``compare_constructor`` is
    :func:`raddest.reg.constructor.construct_ks_compare`, which scores each
    grid point's synthetic 2D sample against the observed one with the
    statistic of ``ndtest.ksnd.ks2d2s`` and weights the grid by the test's
    analytic p-value — a smooth, cheap ranking of the grid that is not a
    calibrated test (:func:`raddest.reg.constructor.ks2d2s_permutation` has
    the measured calibration). :meth:`confidence_set` therefore inverts the
    permutation p-value of the same statistic instead, and is exact under
    the model as the energy inversion is.

    Parameters
    ----------
    xflow, yflow : FlowVI
        Fitted x and y flows.
    func_x2y : callable
        Numpy scatter function converting latent x to y.
    parser, print_mean_std : callable
        Grid-result parser and progress printer, as in `RegressorGrid`.
    func_x2y_jax : callable or None, optional
        Differentiable scatter function; required by the jax backend.
        Default is None.
    backend : {'numpy', 'jax'}, optional
        Grid evaluation engine. ``'numpy'`` (default) evaluates the grid with
        one joblib worker per point, the Fortran kernel of ``ndtest`` once
        per relabelling; ``'jax'`` evaluates the whole grid in this process,
        every relabelled split of a point at once as matrix products on the
        jax device
        (:func:`raddest.reg.constructor.construct_ks_compare_jax`) — a few
        milliseconds per grid point at ``N = 1000`` against ``M = 2000``
        against about 0.2 s on one worker, and no worker processes.
        Default is 'numpy'.
    gen_new_grid : str, optional
        Zoom-in grid regeneration scheme. Default is 'mean_std'.
    seed : int or None, optional
        The regressor's seed (`RegressorBase`): the jax backend's noise draws
        and shared relabellings, and on the numpy backend every grid point's
        own draws and the shared synthetic inputs, all derive from it, so
        two runs on one regressor are identical; None draws a fresh seed at
        construction. Default is None.
    """

    compare_constructor = staticmethod(construct_ks_compare)

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        func_x2y: Callable,
        *,
        parser: Callable,
        print_mean_std: Callable,
        func_x2y_jax: Callable | None = None,
        backend: str = "numpy",
        gen_new_grid: str | Callable = "mean_std",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """See the class docstring for the parameter meanings."""

        if backend not in ("numpy", "jax"):
            raise ValueError(f"backend must be 'numpy' or 'jax', not {backend}")
        if backend == "jax" and func_x2y_jax is None:
            raise ValueError("backend='jax' needs a func_x2y_jax scatter function")
        super().__init__(
            xflow,
            yflow,
            func_x2y=func_x2y,
            parser=parser,
            print_mean_std=print_mean_std,
            gen_new_grid=gen_new_grid,
            seed=seed,
        )
        self.func_x2y_jax = func_x2y_jax
        self.backend = backend
        if backend == "jax":
            self.compare_batch_constructor = partial(construct_ks_compare_jax, seed=self.seed)

    def confidence_set(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params_list: list,
        *,
        alpha: float = 0.05,
        N: int = 1000,
        permutations: int = 200,
        num_process: int = 10,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
    ) -> GridConfidenceSet:
        """Confidence set by inverting the 2D KS permutation test on a grid.

        Every grid point gets its own synthetic sample and the permutation
        p-value of the KS statistic against the observed data — the pooled
        sample relabelled ``permutations`` times,
        ``p = (1 + #(D_perm >= D)) / (1 + permutations)``
        (:func:`raddest.reg.constructor.ks2d2s_permutation`, or
        :func:`raddest.reg.constructor.ks2d2s_permutation_jax` on the jax
        backend) — and the set is ``{theta in the grid : p(theta) > alpha}``.
        The p-value the grid of :meth:`fit` is weighted by, the analytic
        approximation of ``ks2d2s``, is not used: it is not a calibrated
        test on a regression plane (at the true parameters its median is 0.27
        to 0.36 on the log-linear mock, and it rejects in 24 to 35% of null
        datasets at ``alpha = 0.2``), so a set read off it would be too
        narrow; the permutation p-value is exact — at the true parameters the
        synthetic sample and the data are same-distributed and independent,
        so the truth leaves the set with probability at most ``alpha``, with
        no large-sample approximation and no refitting (its measured
        rejection rates are within 1.5 standard errors of nominal at every
        level from 0.01 to 0.32, 300 null datasets per configuration). What
        it is not, it shares with :meth:`RegressorEnergyPT.confidence_set`:
        a joint set over all parameters whose axis projections are marginal
        intervals wider than an interval for one parameter alone; covered
        only where the grid spans (``censored`` marks the axes whose
        projection reaches the grid boundary); exact only on the grid's
        resolution; and no p-value below ``1 / (1 + permutations)``. A slice
        through the estimate is a conditional set, not an interval: use the
        projections. The grid points share the synthetic-side inputs, and on
        the jax backend the relabellings too, so neighbouring p-values are
        correlated (each exact on its own).

        Parameters
        ----------
        x_obs, y_obs : array_like
            The observed data.
        params_list : list
            The grid, one 1-D array of values per parameter (as in
            :meth:`fit`); span it around the estimate.
        alpha : float, optional
            Coverage level of the set. Default is 0.05.
        N : int, optional
            Number of synthetic points per grid point. The set is exact at
            every ``N``; ``N`` sets its width through the test's power, up
            to the data limit — on the example mock at ``M = 2000`` the axis
            half-widths stop shrinking between ``N = 1000`` and ``N = 4000``
            (``docs/energy_theory.md`` Section 8 has them against ``N``
            next to the energy set's). Default is 1000.
        permutations : int, optional
            Relabellings per grid point. Each is one evaluation of the KS
            statistic: about 1 ms at ``N = 1000`` against ``M = 2000`` on
            the numpy backend, so a grid point costs about 0.2 s at the
            default 200, divided by ``num_process``; a few milliseconds on
            the jax backend. Default is 200.
        num_process : int, optional
            Worker processes of the numpy backend; ignored by the jax
            backend. Default is 10.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float), optional
            As in :meth:`fit`.

        Returns
        -------
        GridConfidenceSet
            ``params`` ``(G, p)`` with the KS statistic ``stat`` and p-value
            ``p`` of every grid point, the membership ``member`` ``(G,)``,
            the axis projections ``lower``/``upper`` ``(p,)`` (NaN on an
            axis the set does not reach), ``censored`` ``(p,)``, and
            ``empty``.

        Raises
        ------
        ValueError
            ``alpha`` outside (0, 1); ``permutations < 1``.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        if permutations < 1:
            raise ValueError(f"permutations must be at least 1, not {permutations}")
        compare, batch_compare, grid_seed, _ = self._prepare_grid_compare(
            x_obs,
            y_obs,
            N=N,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
            compare_constructor=partial(construct_ks_compare, permutations=permutations),
            batch_kwargs={"permutations": permutations},
        )
        res_arr = grid_search(
            compare,
            params_list,
            self.parser,
            num_process=num_process,
            batch_func=batch_compare,
            seed=grid_seed,
        )
        return _grid_confidence_set(res_arr, params_list, alpha)


class _PositiveSigmaGridMixin:
    """Zoom-in grid defaults for models whose third parameter is a
    non-negative scatter: the sigma axis never zooms below 0."""

    _range_par = [[-np.inf, np.inf], [-np.inf, np.inf], [0, np.inf]]

    def _set_gen_new_grid_kwargs(self, gen_new_grid_kwargs: dict | None) -> dict:
        grid_kwargs = super()._set_gen_new_grid_kwargs(gen_new_grid_kwargs)
        grid_kwargs.setdefault("range_par", self._range_par)
        return grid_kwargs

    def _set_gen_new_grid_refine_kwargs(self, gen_new_grid_refine_kwargs: dict | None) -> dict:
        grid_kwargs = super()._set_gen_new_grid_refine_kwargs(gen_new_grid_refine_kwargs)
        grid_kwargs.setdefault("range_par", self._range_par)
        return grid_kwargs


class LogLinearKS(_PositiveSigmaGridMixin, RegressorKS):
    """Log-linear regressor fitted by KS grid search."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        gen_new_grid: str | Callable = "mean_std",
        *,
        backend: str = "numpy",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """KS grid search on the (k, b, sig) log-linear family (``backend``
        as in `RegressorKS`); ``seed``: the regressor's seed."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=loglinear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            func_x2y_jax=loglinear_scatter_jax,
            backend=backend,
            gen_new_grid=gen_new_grid,
            seed=seed,
        )


class LinearKS(_PositiveSigmaGridMixin, RegressorKS):
    """Linear regressor fitted by KS grid search."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        gen_new_grid: str | Callable = "mean_std",
        *,
        backend: str = "numpy",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """KS grid search on the (k, b, sig) linear family (``backend`` as in
        `RegressorKS`); ``seed``: the regressor's seed."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=linear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            func_x2y_jax=linear_scatter_jax,
            backend=backend,
            gen_new_grid=gen_new_grid,
            seed=seed,
        )


class RegressorEnergyGrad(RegressorBase):
    """Fit by minimizing the energy distance with gradient descent.

    The synthetic sample is generated differentiably from the parameters
    (reparameterized fixed noise) and the energy distance to the observed
    sample is minimized with an optax optimizer; see
    `raddest.reg.energy.construct_energy_loss` for the exact loss form. The
    ``scale`` of :meth:`fit` is the per-feature multiplier of that distance:
    it decides how much a misfit of ``y`` weighs against a misfit of ``x``
    (a common factor changes nothing but the loss's units). :meth:`covariance`
    gives the sandwich covariance of the estimate and :meth:`bootstrap` refits
    it on resampled data with a fresh synthetic side.

    The regressor's ``seed`` (:class:`RegressorBase`) is the one authority over
    its randomness: :meth:`fit` draws its synthetic design from it,
    :meth:`covariance` evaluates the sandwich on that same design, and
    :meth:`bootstrap` derives every replicate's draws from a child of it — so
    a fit and its sandwich cannot be given different seeds by mistake, and
    the whole object is repeated by ``type(self)(..., seed=self.seed)``. The
    ``scale`` is a property of the data, not of the regressor:
    :meth:`covariance` and :meth:`bootstrap` take it explicitly and do not
    reuse the fit's unless asked to (``last_fit=True``).
    """

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        *,
        func_x2y: Callable,
        func_x2y_jax: Callable,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """Store the numpy and jax scatter functions and the regressor's
        ``seed`` (resolved to an int: a Generator is consumed for one draw,
        None draws fresh)."""

        super().__init__(xflow, yflow, func_x2y=func_x2y, seed=seed)

        self.func_x2y_jax = func_x2y_jax

    def fit(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params_0: ArrayLike,
        *,
        N: int = 1000,
        lr: float = 1e-2,
        n_step: int = 10000,
        atol: float = 1e-4,
        rtol: float = 1e-4,
        check_per_step: int = 100,
        n_seeds: int = 1,
        optimizer: optax.GradientTransformation | None = None,
        verbose: bool = False,
        scale: ArrayLike | None = None,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fit model parameters by gradient descent on the energy distance.

        Parameters
        ----------
        x_obs : array_like
            Observed x data.
        y_obs : array_like
            Observed y data.
        params_0 : array_like
            Initial parameters.
        N : int, optional
            Number of synthetic samples in each of the ``n_seeds`` fixed
            designs. Default is 1000.
        lr : float, optional
            Learning rate of the default adam optimizer. Default is 1e-2.
        n_step : int, optional
            Maximum number of optimization steps. Default is 10000.
        atol : float, optional
            Absolute tolerance of the convergence check on the parameters.
            Default is 1e-4.
        rtol : float, optional
            Relative tolerance of the convergence check on the parameters.
            Default is 1e-4.
        check_per_step : int, optional
            The convergence check runs every this many steps. Default is 100.
        n_seeds : int, optional
            Number of independent synthetic designs (each drawn from
            ``seed``) whose energy losses are averaged. The simulation part
            of the estimator variance scales as ``1 / (n_seeds * N)`` and the
            cost per step as ``n_seeds``; the data part scales as ``1 / M``.
            Default is 1.
        optimizer : optax.GradientTransformation or None, optional
            Optimizer to use instead of the default `optax.adam(lr)`.
            Default is None.
        verbose : bool, optional
            If True, print the loss and parameters at every check.
            Default is False.
        scale : array_like or None, optional
            One positive multiplier per feature ``(x, y)``, shape ``(2,)``,
            applied to both samples of the energy distance before the
            distances (None: no scaling). Default is None. A common factor
            scales the loss and its gradient alike and leaves the estimate
            and the covariance unchanged; different multipliers change which
            feature's misfit the loss weights, so they define a different
            estimator: :meth:`covariance` and :meth:`bootstrap` do not reuse
            the fit's scale unless asked to (``last_fit=True``). A numeric
            vector only: the ``"unit_variance"`` preset of the tests is
            refused here (the synthetic sample moves with the parameters, so
            a pooled-sample scale would make the metric depend on them).
        x_range : array_like or None, optional
            Range of error-free x values to consider. If None, an internal default is used.
        x_err_range : array_like or None, optional
            Range of x observational errors. If None, an internal default is used.
        y_range : array_like or None, optional
            Range of error-free y values to consider; it also bounds the
            synthetic y generated from the model. If None, an internal default is used.
        y_err_range : array_like or None, optional
            Range of y observational errors. If None, an internal default is used.

        Returns
        -------
        params : ndarray
            Fitted parameters.
        loss_history : ndarray
            The averaged loss recorded at every convergence check.

        Attributes
        ----------
        fit_record_ : EnergyFitRecord
            What this fit did — a digest of the data, the estimate, the
            design (``N``, ``n_seeds``, ``scale``, the resolved ranges), the
            optimizer and its settings — which :meth:`covariance` and
            :meth:`bootstrap` check their arguments against (``check``) or
            reuse (``last_fit=True``).
        """
        ranges = self._resolved_ranges(x_range, x_err_range, y_range, y_err_range)
        params, loss_history = self._fit(
            x_obs,
            y_obs,
            params_0,
            N=N,
            lr=lr,
            n_step=n_step,
            atol=atol,
            rtol=rtol,
            check_per_step=check_per_step,
            seed=self.seed,
            n_seeds=n_seeds,
            optimizer=optimizer,
            verbose=verbose,
            scale=scale,
            x_range=ranges[0],
            x_err_range=ranges[1],
            y_range=ranges[2],
            y_err_range=ranges[3],
        )
        self.fit_record_ = EnergyFitRecord(
            data_hash(x_obs, y_obs),
            np.asarray(params, dtype=float),
            self._design(N, n_seeds, scale, ranges),
            optimizer,
            {
                "lr": lr,
                "n_step": n_step,
                "atol": atol,
                "rtol": rtol,
                "check_per_step": check_per_step,
            },
        )
        return params, loss_history

    def _resolved_ranges(
        self,
        x_range: tuple[float, float] | None,
        x_err_range: tuple[float, float] | None,
        y_range: tuple[float, float] | None,
        y_err_range: tuple[float, float] | None,
    ) -> tuple[tuple[float, float], ...]:
        """The four ranges with None replaced by the flows' defaults, as
        float tuples (what :meth:`fit` records and :meth:`covariance` and
        :meth:`bootstrap` compare)."""
        resolved = self._set_range(x_range, x_err_range, y_range, y_err_range)
        return tuple(tuple(float(v) for v in r) for r in resolved)

    @staticmethod
    def _design(
        N: int,
        n_seeds: int,
        scale: ArrayLike | None,
        ranges: tuple[tuple[float, float], ...],
    ) -> dict:
        """The design dictionary of a fit, a covariance evaluation, or a
        bootstrap: everything that decides which estimator is at stake."""
        return {
            "N": N,
            "n_seeds": n_seeds,
            "scale": None if scale is None else np.asarray(scale, dtype=float),
            "x_range": ranges[0],
            "x_err_range": ranges[1],
            "y_range": ranges[2],
            "y_err_range": ranges[3],
        }

    def _fit(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params_0: ArrayLike,
        *,
        N: int,
        lr: float,
        n_step: int,
        atol: float,
        rtol: float,
        check_per_step: int,
        seed: int | np.random.Generator,
        n_seeds: int,
        optimizer: optax.GradientTransformation | None,
        verbose: bool,
        scale: ArrayLike | None,
        x_range: tuple[float, float] | None,
        x_err_range: tuple[float, float] | None,
        y_range: tuple[float, float] | None,
        y_err_range: tuple[float, float] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The optimization loop of :meth:`fit` on a resolved ``seed`` (the
        refits of :meth:`bootstrap` call it directly, with a Generator)."""
        if n_seeds < 1:
            raise ValueError(f"n_seeds must be at least 1, not {n_seeds}")

        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)

        losses = self._build_losses(
            x_obs,
            y_obs,
            N=N,
            seed=seed,
            n_seeds=n_seeds,
            scale=scale,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
        )

        def loss_and_grad(params: jax.Array) -> tuple[jax.Array, jax.Array]:
            values, grads = zip(*(loss.value_and_grad(params) for loss in losses))
            return jnp.mean(jnp.stack(values), axis=0), jnp.mean(jnp.stack(grads), axis=0)

        params = _as_jax_float(params_0)
        if optimizer is None:
            optimizer = optax.adam(lr)
        opt_state = optimizer.init(params)

        loss_history = []
        params_old = params

        for i in range(n_step):
            loss_value, grads = loss_and_grad(params)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            if i % check_per_step == 0:
                loss_history.append(float(loss_value))
                if verbose:
                    print(i, float(loss_value), np.asarray(params))
                if (i > 0) and jnp.allclose(params, params_old, atol=atol, rtol=rtol):
                    if verbose:
                        print(f"converged, so stop with {i} iterations")
                    break
                params_old = params

        return np.asarray(params), np.array(loss_history)

    def _build_losses(
        self,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        *,
        N: int,
        seed: int | np.random.Generator,
        n_seeds: int,
        scale: ArrayLike | None,
        x_range: tuple[float, float] | None,
        x_err_range: tuple[float, float] | None,
        y_range: tuple[float, float] | None,
        y_err_range: tuple[float, float] | None,
    ) -> list[EnergyLoss]:
        """The ``n_seeds`` synthetic designs of the fit (each drawn from a
        child of ``seed``), each as an :class:`EnergyLoss` against the data."""
        x_range, x_err_range, y_range, y_err_range = self._set_range(
            x_range, x_err_range, y_range, y_err_range
        )

        losses = []
        rngs = spawn_rngs(seed, 2 * n_seeds)
        for rng_design, rng_eps in zip(rngs[0::2], rngs[1::2]):
            x_gen, _, x_obs_gen, y_kdt, y_err_kdt = gen_xy_obs_prepare(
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
            losses.append(
                construct_energy_loss(
                    self.func_x2y_jax,
                    x_obs,
                    y_obs,
                    x_gen,
                    x_obs_gen,
                    y_kdt=y_kdt,
                    y_err_kdt=y_err_kdt,
                    y_min=y_range[0],
                    y_max=y_range[1],
                    seed=rng_eps,
                    scale=scale,
                )
            )
        return losses

    def covariance(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params: ArrayLike | None = None,
        *,
        N: int = 1000,
        n_seeds: int = 1,
        scale: ArrayLike | None = None,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        last_fit: bool = False,
        check: str = "warn",
    ) -> SandwichCovariance:
        """Two-sample sandwich covariance of the fitted parameters.

        ``cov = H^-1 (S_data / M + S_sim / N) H^-1`` with ``H`` the Hessian of
        the (averaged) energy loss at ``params``, ``S_data`` the covariance of
        the per-point scores of the loss gradient over the ``M`` observed
        points, and ``S_sim`` the same over the ``N`` synthetic points of a
        design (the Hoeffding projection of the gradient, so the two parts are
        the data-side and the simulation-side noise of the estimate). The
        estimate's variance is the sum of a data part scaling as ``1 / M`` and
        a simulation part scaling as ``1 / (n_seeds * N)``; the two are
        returned separately, so the sandwich of the estimator averaging
        another number of designs follows from one evaluation:
        :meth:`SandwichCovariance.at_n_seeds` keeps the data part and scales
        the simulation part by ``n_seeds / n_seeds_new``, which gives the
        uncertainty of a fit at any ``n_seeds`` before that fit is paid for,
        carrying the design noise of this one evaluation's Hessian and scores.
        ``covariance(n_seeds=K)`` evaluates on ``K`` designs instead and
        averages that noise; it is the sandwich of a ``n_seeds=K`` fit when
        evaluated at that fit's estimate (``last_fit=True`` after it), and a
        what-if at another estimate when the fit was on another ``n_seeds``
        (``check`` reports the difference). Evaluated at ``params`` — pass the
        estimate itself, never the truth: along a nearly flat direction of the
        loss the curvature away from the realized minimum is systematically
        smaller and the estimate blows up.

        The sandwich is the covariance of the estimator the last ``fit``
        defined only when it is evaluated on that fit's data, at its
        estimate, and on its design (``N``, ``n_seeds``, ``scale``, the
        ranges). ``last_fit=True`` takes all of that from the fit
        (``fit_record_``) and needs nothing but the data to compare against;
        otherwise the arguments are the caller's and ``check`` compares them
        with the fit's: ``'warn'`` (default) lists every difference in a
        UserWarning, ``'raise'`` raises, ``'skip'`` compares nothing (for a
        deliberate evaluation elsewhere, e.g. at the truth).

        Parameters
        ----------
        x_obs, y_obs : array_like
            The observed data; with ``last_fit=True`` they must be the fitted
            sample (compared by digest), since the sandwich is that sample's.
        params : array_like or None
            The fitted parameters; None (the default) with ``last_fit=True``
            is the fit's estimate, and is an error otherwise.
        N : int, optional
            Number of synthetic points per design. Default is 1000.
        n_seeds : int, optional
            Number of synthetic designs averaged, as in :meth:`fit`: the
            design of the fit whose sandwich is wanted. Default is 1. The
            result's :meth:`~SandwichCovariance.at_n_seeds` rescales one
            evaluation to another number instead of rebuilding the designs.
        scale : array_like or None, optional
            The per-feature multiplier of the loss, as in :meth:`fit``;
            None (the default) is no scaling. Not reused from the fit: the
            sandwich is the covariance of the estimator the fit defined, and a
            different scale defines a different estimator.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float), optional
            As in :meth:`fit`.
        last_fit : bool, optional
            Take ``params``, ``N``, ``n_seeds``, ``scale``, and the ranges
            from the last :meth:`fit` on this regressor; the design arguments
            must then be left at their defaults. Default is False.
        check : {'warn', 'raise', 'skip'}, optional
            What to do when the data digest or the design arguments differ
            from the last fit's (nothing to compare before any fit). Default
            is 'warn'.

        Returns
        -------
        SandwichCovariance
            ``cov`` (the covariance matrix), ``data`` and ``simulation`` (its
            two parts), ``std`` (the standard errors), and ``n_seeds`` (the
            designs evaluated on); ``.at_n_seeds(K)`` gives the sandwich of a
            fit averaging ``K`` designs.

        Raises
        ------
        ValueError
            ``n_seeds < 1``; ``params`` missing without ``last_fit=True``;
            ``last_fit=True`` before any fit or with a design argument given;
            an unknown ``check``; a mismatch under ``check='raise'``.

        Warns
        -----
        UserWarning
            Under ``check='warn'``, when the data or a design argument differ
            from the last fit's.

        Notes
        -----
        The synthetic design comes from the regressor's ``seed``, which
        :meth:`fit` drew from too (the estimate is the realized minimum of
        that design's loss, and one design-sd away from a design's own minimum
        its curvature along the flat directions is systematically too small —
        the sandwich then overestimates the variance by a median factor of
        about 12 on the example mock).
        """
        if n_seeds < 1:
            raise ValueError(f"n_seeds must be at least 1, not {n_seeds}")
        _check_mode(check)
        if last_fit:
            _refuse_explicit(
                "covariance",
                {
                    "params": (params, None),
                    "N": (N, 1000),
                    "n_seeds": (n_seeds, 1),
                    "scale": (scale, None),
                    "x_range": (x_range, None),
                    "x_err_range": (x_err_range, None),
                    "y_range": (y_range, None),
                    "y_err_range": (y_err_range, None),
                },
            )
            record = _last_record(self, "covariance")
            d = record.design
            params, N, n_seeds, scale = record.params, d["N"], d["n_seeds"], d["scale"]
            ranges = (d["x_range"], d["x_err_range"], d["y_range"], d["y_err_range"])
        else:
            if params is None:
                raise ValueError("covariance needs params, or last_fit=True")
            ranges = self._resolved_ranges(x_range, x_err_range, y_range, y_err_range)
            record = getattr(self, "fit_record_", None)
            design = self._design(N, n_seeds, scale, ranges)
            _design_check(
                "covariance",
                record,
                fit_design={} if record is None else record.design,
                given_design=design,
                given_params=np.asarray(params, dtype=float),
                data_hash_=data_hash(x_obs, y_obs),
                check=check,
            )
        return self._sandwich(
            x_obs, y_obs, params, N=N, n_seeds=n_seeds, scale=scale, ranges=ranges
        )

    def _sandwich(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params: ArrayLike,
        *,
        N: int,
        n_seeds: int,
        scale: ArrayLike | None,
        ranges: tuple[tuple[float, float], ...],
    ) -> SandwichCovariance:
        """The sandwich at ``params`` on the ``n_seeds`` designs the regressor's
        ``seed`` draws, with no record check (:meth:`covariance` after its
        checks; :meth:`bootstrap` for the data part of ``mean_std``)."""
        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)
        losses = self._build_losses(
            x_obs,
            y_obs,
            N=N,
            seed=self.seed,
            n_seeds=n_seeds,
            scale=scale,
            x_range=ranges[0],
            x_err_range=ranges[1],
            y_range=ranges[2],
            y_err_range=ranges[3],
        )
        params = _as_jax_float(params)
        scores = [loss.scores(params) for loss in losses]
        return assemble_sandwich(
            [loss.hessian(params) for loss in losses],
            [a for a, _ in scores],
            [b for _, b in scores],
        )

    def bootstrap(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params: ArrayLike | None = None,
        *,
        B: int = 100,
        method: str = "pairs",
        N: int = 1000,
        n_seeds: int = 1,
        lr: float = 1e-2,
        n_step: int = 10000,
        atol: float = 1e-4,
        rtol: float = 1e-4,
        check_per_step: int = 100,
        optimizer: optax.GradientTransformation | None = None,
        alpha: float = 0.05,
        verbose: bool = False,
        scale: ArrayLike | None = None,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        last_fit: bool = False,
        check: str = "warn",
    ) -> BootstrapResult:
        """Bootstrap the fitted parameters, refitting ``B`` times.

        Every replicate refits from ``params`` with a fresh synthetic side
        (its own child seed: flow draws, scatter, observation noise), so the
        replicate spread carries the simulation part of the estimator's
        variance as well as its data part — an interval from refits that
        keep one synthetic sample is an interval for that sample's minimizer,
        not for the truth. The data of each replicate come from ``method``:
        ``'pairs'`` resamples the ``M`` observed ``(x, y)`` pairs with
        replacement (no model assumption; about 63% of the points of a
        replicate are distinct); ``'parametric'`` draws a new dataset of
        ``M`` pairs from the fitted model (:meth:`sample` at ``params``;
        assumes the model and the flows describe the population). The
        interval is the normal approximation ``params +/- z_(1 - alpha/2) *
        std`` around the estimate. The replicates are returned for other
        interval constructions, with one caveat: a ``'pairs'`` replicate
        distribution is centred on the dataset's pseudo-truth — the estimate
        minus the simulation offset of the point fit's own synthetic design,
        a shift of about one simulation standard error — so a percentile
        interval read off the replicates directly is shifted by that amount;
        recentre them first (add ``params - mean``).
        ``'parametric'`` replicates are centred on ``params`` by construction.

        For ``'pairs'`` the replicate mean is the design-averaged estimate:
        every replicate drew a fresh design, so the mean averages the
        ``B * n_seeds`` designs of the refits (each on a resampled dataset),
        and it is returned as ``mean`` with its standard error against the
        truth as ``mean_std`` — the sandwich's data part (:meth:`covariance`
        on the same design, computed here, one loss evaluation) and the
        replicate std over ``sqrt(B)`` in quadrature, the latter the
        resampled datasets' scatter. The single-design estimate sits about one
        simulation standard error from this average, a property of its design,
        so report ``mean`` when the simulation part dominates the sandwich
        (`SandwichCovariance.simulation` against `.data`). ``'parametric'``
        replicates are centred on the single-design estimate and do not
        average the design away: ``mean`` and ``mean_std`` are None.

        The interval is one for the estimator the last ``fit`` defined only
        when every refit is that estimator: the same data, the same ``params``
        to start from, the same design (``N``, ``n_seeds``, ``scale``, the
        ranges) and the same optimizer with its settings. ``last_fit=True``
        takes all of that from the fit (``fit_record_``); otherwise the
        arguments are the caller's and ``check`` compares them with the fit's
        (``'warn'``, ``'raise'``, or ``'skip'``, as in :meth:`covariance`).

        Parameters
        ----------
        x_obs, y_obs : array_like
            The observed data; with ``last_fit=True`` they must be the fitted
            sample (compared by digest).
        params : array_like or None
            The fitted parameters; every refit starts here. None (the
            default) with ``last_fit=True`` is the fit's estimate, and is an
            error otherwise.
        B : int, optional
            Number of bootstrap replicates. Default is 100.
        method : {'pairs', 'parametric'}, optional
            How the replicate datasets are drawn. Default is 'pairs'.
        N, n_seeds, lr, n_step, atol, rtol, check_per_step, optimizer : optional
            The :meth:`fit` settings of every refit (same defaults).
            ``n_seeds=K`` refits on ``K`` designs per replicate — ``B * K``
            fits — and the replicate ``std`` is then the ``K``-design
            estimator's spread, the sandwich's ``data + simulation / K``; the
            std at another ``n_seeds`` has no cheaper route from a ``K = 1``
            bootstrap, whose replicate spread carries the whole simulation
            part — only the replicate mean averages the designs (``mean``).
        alpha : float, optional
            Two-sided level of the interval. Default is 0.05.
        verbose : bool, optional
            Passed to the refits. Default is False.
        scale : array_like or None, optional
            The per-feature multiplier of every refit's loss, as in
            :meth:`fit`; None (the default) is no scaling. Not reused from
            the fit: the replicates refit the estimator their scale defines.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float), optional
            As in :meth:`fit`.
        last_fit : bool, optional
            Take ``params``, the design, and the optimizer settings from the
            last :meth:`fit` on this regressor; these arguments must then be
            left at their defaults. Default is False.
        check : {'warn', 'raise', 'skip'}, optional
            What to do when the data digest or one of these settings differs
            from the last fit's (nothing to compare before any fit). Default
            is 'warn'.

        Returns
        -------
        BootstrapResult
            ``params`` ``(B, p)``: the refitted parameters; ``std`` ``(p,)``:
            their standard deviation; ``ci_lower``/``ci_upper`` ``(p,)``: the
            normal interval around ``params``; ``n_unique`` ``(B,)``: the
            number of distinct data points of each replicate; ``mean`` and
            ``mean_std`` ``(p,)``: for ``'pairs'``, the design-averaged
            estimate (the replicate mean) and its standard error against the
            truth — the sandwich's data part and ``std / sqrt(B)`` in
            quadrature — None for ``'parametric'``. The replicates derive from
            a child of the regressor's ``seed``, so the same regressor repeats
            them.

        Raises
        ------
        ValueError
            Unknown ``method``, ``B < 2``, ``alpha`` out of (0, 1), ``params``
            missing without ``last_fit=True``, ``last_fit=True`` before any
            fit or with a design argument given, an unknown ``check``, a
            mismatch under ``check='raise'``.

        Warns
        -----
        UserWarning
            Under ``check='warn'``, when the data or a fit setting differs
            from the last fit's.
        """
        if method not in ("pairs", "parametric"):
            raise ValueError(f"method must be 'pairs' or 'parametric', not {method!r}")
        if B < 2:
            raise ValueError(f"B must be at least 2, not {B}")
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        _check_mode(check)
        optimizer_kwargs = {
            "lr": lr,
            "n_step": n_step,
            "atol": atol,
            "rtol": rtol,
            "check_per_step": check_per_step,
        }
        if last_fit:
            _refuse_explicit(
                "bootstrap",
                {
                    "params": (params, None),
                    "N": (N, 1000),
                    "n_seeds": (n_seeds, 1),
                    "lr": (lr, 1e-2),
                    "n_step": (n_step, 10000),
                    "atol": (atol, 1e-4),
                    "rtol": (rtol, 1e-4),
                    "check_per_step": (check_per_step, 100),
                    "optimizer": (optimizer, None),
                    "scale": (scale, None),
                    "x_range": (x_range, None),
                    "x_err_range": (x_err_range, None),
                    "y_range": (y_range, None),
                    "y_err_range": (y_err_range, None),
                },
            )
            record = _last_record(self, "bootstrap")
            d = record.design
            params, N, n_seeds, scale = record.params, d["N"], d["n_seeds"], d["scale"]
            ranges = (d["x_range"], d["x_err_range"], d["y_range"], d["y_err_range"])
            optimizer, optimizer_kwargs = record.optimizer, dict(record.optimizer_kwargs)
        else:
            if params is None:
                raise ValueError("bootstrap needs params, or last_fit=True")
            ranges = self._resolved_ranges(x_range, x_err_range, y_range, y_err_range)
            record = getattr(self, "fit_record_", None)
            _design_check(
                "bootstrap",
                record,
                fit_design={}
                if record is None
                else {
                    **record.design,
                    "optimizer": record.optimizer,
                    **record.optimizer_kwargs,
                },
                given_design={
                    **self._design(N, n_seeds, scale, ranges),
                    "optimizer": optimizer,
                    **optimizer_kwargs,
                },
                given_params=np.asarray(params, dtype=float),
                data_hash_=data_hash(x_obs, y_obs),
                check=check,
            )
        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)
        m = x_obs.size
        params = np.asarray(params, dtype=float)
        z = scipy_norm.ppf(1 - alpha / 2)

        # the replicates' seed is a child of the regressor's, not the
        # regressor's itself: the draws of the replicates stay off the
        # fitting design's stream
        rngs = spawn_rngs(int_seeds(self.seed, 1)[0], B)
        replicates = np.empty((B, params.size))
        n_unique = np.empty(B, dtype=int)
        for b, rng in enumerate(rngs):
            if method == "pairs":
                idx = rng.integers(0, m, size=m)
                x_b, y_b = x_obs[idx], y_obs[idx]
                n_unique[b] = np.unique(idx).size
            else:
                x_b, y_b, *_ = self.sample(params, m, seed=rng)
                n_unique[b] = m
            replicates[b], _ = self._fit(
                x_b,
                y_b,
                params,
                N=N,
                lr=optimizer_kwargs["lr"],
                n_step=optimizer_kwargs["n_step"],
                atol=optimizer_kwargs["atol"],
                rtol=optimizer_kwargs["rtol"],
                check_per_step=optimizer_kwargs["check_per_step"],
                seed=rng,
                n_seeds=n_seeds,
                optimizer=optimizer,
                verbose=verbose,
                scale=scale,
                x_range=ranges[0],
                x_err_range=ranges[1],
                y_range=ranges[2],
                y_err_range=ranges[3],
            )
            if verbose:
                print(f"bootstrap {b + 1}/{B}: {replicates[b]}")
        std = replicates.std(axis=0, ddof=1)
        mean = mean_std = None
        if method == "pairs":
            # every replicate drew a fresh design, so the replicate mean
            # averages B * n_seeds of them; its error against the truth is
            # the sandwich's data part plus the replicates' scatter over sqrt(B)
            data_part = self._sandwich(
                x_obs, y_obs, params, N=N, n_seeds=n_seeds, scale=scale, ranges=ranges
            ).data
            mean = replicates.mean(axis=0)
            mean_std = np.sqrt(np.diag(data_part) + std**2 / B)
        return BootstrapResult(
            replicates, std, params - z * std, params + z * std, method, n_unique, mean, mean_std
        )


class RegressorEnergyPT(RegressorGrid):
    """Grid-search regressor weighting the grid by energy-test p-values.

    The energy-test counterpart of the KS grid regressors: same zoom-in grid
    machinery, with the 2D two-sample KS compare replaced by the permutation
    energy test. At each grid point a synthetic sample is generated and its
    energy distance to the observed sample is converted to a p-value, which
    weights the grid. Each grid point costs O((N + M)^2 * permutations);
    reduce N or `permutations` for large datasets, or pass
    ``chunk_size``/``chunk_iter`` to estimate each distance on sub-samples
    instead (see `raddest.reg.energy.energy_test`).

    Concrete models subclass this together with their parameterization (see
    `LogLinearEnergyPT`); `func_x2y_jax` is required only for the jax
    backend.

    Parameters
    ----------
    xflow, yflow : FlowVI
        Fitted x and y flows.
    func_x2y : callable
        Numpy scatter function converting latent x to y.
    parser, print_mean_std : callable
        Grid-result parser and progress printer, as in `RegressorGrid`.
    func_x2y_jax : callable or None, optional
        Differentiable scatter function; required by the jax backend.
        Default is None.
    permutations : int, optional
        Number of permutations per grid point. Default is 200.
    chunk_size, chunk_iter : int or None, optional
        Chunked-estimation options of `raddest.reg.energy.energy_test`
        (numpy backend only). Default is None.
    backend : {'numpy', 'jax'}, optional
        Grid evaluation engine. ``'numpy'`` (default) evaluates the grid with
        one joblib worker per point; ``'jax'`` evaluates the whole grid in
        this process with vectorized permutations on the jax device (see
        `raddest.reg.energy.construct_energy_compare_jax`) — this is where
        GPU parallelism pays off. `num_process` is ignored with the jax
        backend. Default is 'numpy'.
    gen_new_grid : str, optional
        Zoom-in grid regeneration scheme. Default is 'mean_std'.
    seed : int or None, optional
        The regressor's seed (`RegressorBase`): the jax backend's noise draws
        and permutation masks, and on the numpy backend every grid point's
        own draws and the shared synthetic inputs, all derive from it, so
        two fits on one regressor are identical; None draws a fresh seed at
        construction. Default is None.
    scale : array_like, str or None, optional
        Per-feature multipliers ``(2,)`` of the energy distance on the
        ``(x, y)`` plane, or ``'unit_variance'`` (``1 / std`` of every
        feature of each grid point's pooled synthetic-and-observed sample),
        as in `raddest.reg.energy.energy_test`; the raw units weight the
        features by their spread, so an axis spanning a wider range
        dominates the test. Fixed at construction, since the grid weights
        are the p-values of one test. Default is None.
    weight : {'permutation', 'rank_one', 'three_moment', 'quadratic'}, optional
        What weights the grid. A closed-form law (the default,
        ``'three_moment'``; ``'rank_one'`` and ``'quadratic'`` are the other
        two) turns each grid point's statistic into a p-value through the
        closed form of its permutation null
        (`raddest.reg.energy.energy_null`): no permutations, no floor —
        beyond the permutation floor, where every permutation p-value is the
        same ``1 / (permutations + 1)`` and the weights carry no information,
        the law keeps ranking the grid. ``'three_moment'`` is calibrated
        within 5% down to p = 1e-2 and 18% down to 1e-3 on every sample
        family measured, ridges and isotropic alike (anti-conservative by up
        to 42% at 1e-4); ``'rank_one'`` is exact for a ridge-like pooled
        sample (the regression plane) and conservative by factors of 1.3-100
        otherwise; ``'quadratic'`` is calibrated within 5% down to 1e-3 and
        15% down to 1e-4 at the price of an eigendecomposition per grid
        point (see the table in `docs/energy_theory.md`). Where the inversion's work
        cap binds — on a ridge spectrum at a p-value below about 2e-18 at
        n = 10^4 pooled points, 6e-75 at n = 2400, at n = 400 only beyond
        the double-precision range — a grid point takes the three-moment
        law's p-value instead, with no per-point flag (``energy_null`` has
        one, ``quadratic_exact``; the grid result does not). The zoom-in's
        early grids, far from the optimum, may sit entirely in that regime —
        the three-moment law still ranks them, which is all the weights need
        there — while the final grid's p-values around the optimum are the
        exact law's. ``'permutation'`` is the exact permutation p-value,
        floored at ``1 / (permutations + 1)``.
        The laws guide a grid; they are not a test — :meth:`confidence_set`
        refuses them. Default is 'three_moment'.
    batch_size : int or None, optional
        jax backend only (ignored by the numpy backend, whose workers hold
        the matrix in host memory — see ``chunk_size``/``chunk_iter`` for
        sub-sampling instead): the row block of each grid point's pooled
        distance matrix. None (the default) holds the whole ``(n, n)``
        matrix and its double-centred copy on the device at once (two
        ``4 n^2``-byte float32 arrays: 0.9 GB at n = 10400, 7 GB at
        n = 30000); given, nothing larger than a ``(batch_size, n)`` slab is
        held, with the same p-values to float32 roundoff (the ``n^3``
        product of ``'three_moment'`` keeps its work and loses the memory).
        Not available with ``weight='quadratic'``. Default is None.
    """

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        func_x2y: Callable,
        *,
        parser: Callable,
        print_mean_std: Callable,
        func_x2y_jax: Callable | None = None,
        permutations: int = 200,
        chunk_size: int | None = None,
        chunk_iter: int | None = None,
        backend: str = "numpy",
        gen_new_grid: str | Callable = "mean_std",
        seed: int | None = None,
        scale: ArrayLike | None = None,
        weight: str = DEFAULT_WEIGHT,
        batch_size: int | None = None,
    ) -> None:
        """See the class docstring for the parameter meanings."""

        if backend not in ("numpy", "jax"):
            raise ValueError(f"backend must be 'numpy' or 'jax', not {backend}")
        if backend == "jax" and chunk_size is not None:
            raise ValueError("chunked estimation is only available with the numpy backend")
        check_weight(weight)
        batch_size = check_batch_size(batch_size)
        if backend == "jax" and batch_size is not None and weight == "quadratic":
            raise ValueError(
                "batch_size is not available with weight='quadratic': the exact quadratic "
                "form needs the whole spectrum"
            )
        is_unit_variance(scale)

        super().__init__(
            xflow,
            yflow,
            func_x2y=func_x2y,
            parser=parser,
            print_mean_std=print_mean_std,
            gen_new_grid=gen_new_grid,
            seed=seed,
        )

        self.func_x2y_jax = func_x2y_jax
        self.backend = backend
        self.scale = scale
        self.weight = weight
        self.batch_size = batch_size
        self.compare_constructor = partial(
            construct_energy_compare,
            permutations=permutations,
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
            scale=scale,
            weight=weight,
        )
        if backend == "jax":
            self.compare_batch_constructor = partial(
                construct_energy_compare_jax,
                permutations=permutations,
                seed=self.seed,
                scale=scale,
                weight=weight,
                batch_size=batch_size,
            )

    def confidence_set(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        params_list: list,
        *,
        alpha: float = 0.05,
        N: int = 1000,
        num_process: int = 10,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
    ) -> GridConfidenceSet:
        """Confidence set by inverting the energy permutation test on a grid.

        Every grid point gets its own synthetic sample and its one-tailed
        permutation p-value against the observed data (the grid evaluation of
        :meth:`fit`, without zooming or refinement); the set is
        ``{theta in the grid : p(theta) > alpha}``. It is exact under the
        model: at the true parameters the synthetic sample and the data are
        same-distributed and independent, so the p-value is uniform on its
        grid and the truth falls outside the set with probability at most
        ``alpha`` — no large-sample approximation, no refitting. What it
        costs: the set is joint over all parameters, so its one-dimensional
        axis projections (``lower``/``upper``) are marginal intervals that are
        wider than an interval built for one parameter alone; it covers only
        what the grid spans (``censored`` marks the axes whose projection
        reaches the grid boundary — widen the grid there); the grid points
        share the synthetic-side inputs, so p-values of neighbouring points
        are correlated (each is exact on its own); and with ``permutations``
        permutations no p-value falls below ``1 / (1 + permutations)``. A
        slice through the estimate with the other parameters fixed is a
        conditional set, not a confidence interval: use the projections.

        Parameters
        ----------
        x_obs, y_obs : array_like
            The observed data.
        params_list : list
            The grid, one 1-D array of values per parameter (as in
            :meth:`fit`); span it around the estimate.
        alpha : float, optional
            Coverage level of the set. Default is 0.05.
        N : int, optional
            Number of synthetic points per grid point. The set is exact at
            every ``N`` and ``N`` sets its width through the test's power: a
            larger ``N`` narrows the set until the data limit, at
            ``O((N + M)^2 * permutations)`` per grid point. No ``n_seeds``
            enters here — the permutation test carries the synthetic sample's
            noise in its null, so several designs pooled are one larger ``N``
            (``docs/energy_theory.md`` Section 8 measures the width against ``N``).
            Default is 1000.
        num_process : int, optional
            Worker processes of the numpy backend; ignored by the jax
            backend. Default is 10.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float), optional
            As in :meth:`fit`.

        Returns
        -------
        GridConfidenceSet
            ``params`` ``(G, p)`` with the statistic ``stat`` and p-value
            ``p`` of every grid point, the membership ``member`` ``(G,)``,
            the axis projections ``lower``/``upper`` ``(p,)`` (NaN on an axis
            the set does not reach), ``censored`` ``(p,)``, and ``empty``.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        if self.weight != "permutation":
            raise ValueError(
                "confidence_set inverts the exact permutation test; it needs "
                f"weight='permutation', not the closed-form {self.weight!r}"
            )
        compare, batch_compare, grid_seed, _ = self._prepare_grid_compare(
            x_obs,
            y_obs,
            N=N,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
        )
        res_arr = grid_search(
            compare,
            params_list,
            self.parser,
            num_process=num_process,
            batch_func=batch_compare,
            seed=grid_seed,
        )
        return _grid_confidence_set(res_arr, params_list, alpha)


class LogLinearEnergyPT(_PositiveSigmaGridMixin, RegressorEnergyPT):
    """Log-linear regression fitted by grid search on energy-test p-values.

    The model is y = 10^(k * log10(x) + b + sig * eps) with parameters
    (k, b, sig); the grid is weighted by the p-value of the energy test —
    the closed-form law of `weight` by default, the permutation test under
    ``weight='permutation'`` (see `RegressorEnergyPT`).
    """

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        *,
        permutations: int = 200,
        chunk_size: int | None = None,
        chunk_iter: int | None = None,
        backend: str = "numpy",
        gen_new_grid: str | Callable = "mean_std",
        seed: int | None = None,
        scale: ArrayLike | None = None,
        weight: str = DEFAULT_WEIGHT,
        batch_size: int | None = None,
    ) -> None:
        """Assembles the loglinear scatter pair with the energy strategy
        (``permutations``, ``chunk_size``/``chunk_iter``, ``backend``,
        ``gen_new_grid``, ``seed``, ``scale``, ``weight`` and ``batch_size``
        as in `RegressorEnergyPT`)."""

        super().__init__(
            xflow,
            yflow,
            loglinear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            func_x2y_jax=loglinear_scatter_jax,
            permutations=permutations,
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
            backend=backend,
            gen_new_grid=gen_new_grid,
            seed=seed,
            scale=scale,
            weight=weight,
            batch_size=batch_size,
        )


class LogLinearEnergyGrad(RegressorEnergyGrad):
    """Log-linear regression fitted by minimizing the energy distance.

    The model is y = 10^(k * log10(x) + b + sig * eps) with eps a fixed
    unit-normal draw; parameters are (k, b, sig). ``seed`` is the
    regressor's seed, as in `RegressorEnergyGrad`.
    """

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, *, seed: int | np.random.Generator | None = None
    ) -> None:
        """Assembles the loglinear scatter pair with the gradient strategy
        and the regressor's ``seed``."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=loglinear_scatter,
            func_x2y_jax=loglinear_scatter_jax,
            seed=seed,
        )
