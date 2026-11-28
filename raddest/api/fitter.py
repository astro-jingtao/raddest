"""Fitter classes: likelihood-based (ML) and grid-search (KS / energy)
regressors for the flow-based (x, y) regression models."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Callable

import emcee
import jax
from jax import jit, vmap
import jax.numpy as jnp
from jax.scipy.stats import norm, t as student_t
from ndtest.ksnd import ks2d2s
import numpy as np
from numpy.typing import ArrayLike
import optax
from scipy.stats import qmc, t as student_t_scipy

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
    construct_likelihood,
    construct_linear_step,
    construct_linear_student_t_step,
    construct_log_likelihood,
    construct_saturated_linear_step,
    construct_trainer,
    parse_piecewise_params as _parse_piecewise_params,
    piecewise_linear_step_factory,
)
from raddest.reg.energy import (
    construct_energy_compare,
    construct_energy_compare_jax,
    construct_energy_loss,
    energy_test,
)
from raddest.reg.func import generate_piecewise_linear, saturated_linear_smooth
from raddest.reg.func_jax import (
    generate_piecewise_linear_jax,
    loglinear_scatter_jax,
    saturated_linear_smooth_jax,
)
from raddest.reg.map import get_w_add_lognorm, get_xyw_trans
from raddest.reg.mock import (
    gen_xy_obs_prepare,
    linear_scatter,
    loglinear_scatter,
    loglinear_scatter_student_t,
    spawn_rngs,
)

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


class RegressorBase:
    """Common base: holds the two axis flows and the conditional generator."""

    def __init__(self, xflow: FlowVI, yflow: FlowVI, func_x2y: Callable | None = None) -> None:
        """Store the flows and build the conditional generator from func_x2y."""
        self.xflow = xflow
        self.yflow = yflow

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
            noise); None draws fresh randomness. Default is None.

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

        rng_design, rng_scatter = spawn_rngs(seed, 2) if seed is not None else (None, None)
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
        x_range : tuple of (float, float), optional
            Range (min, max) for generating x values. Default is None.
        x_err_range : tuple of (float, float), optional
            Range (min, max) for generating x errors. Default is None.
        y_range : tuple of (float, float), optional
            Range (min, max) for generating y values. Default is None.
        y_err_range : tuple of (float, float), optional
            Range (min, max) for generating y errors. Default is None.
        seed : int, numpy.random.Generator or None, optional
            Seeds each iteration's synthetic sample and observed-subset
            selection; None draws fresh randomness. Default is None.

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
        rngs = spawn_rngs(seed, K) if seed is not None else [None] * K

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

            selected = (
                rng.choice(N_data, M, replace=False)
                if rng is not None
                else np.random.choice(N_data, M, replace=False)
            )
            D, p = ks2d2s(x_obs[selected], y_obs[selected], x_obs_gen, y_obs_gen)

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
        scale : array_like or None, optional
            Per-feature multipliers ``(2,)`` of the energy distance on the
            ``(x, y)`` plane (see `raddest.reg.energy.energy_test`): the raw
            units weight the features by their spread, so an axis spanning a
            wider range dominates the test. Default is None.
        seed : int, numpy.random.Generator or None, optional
            Seeds each iteration's synthetic sample, observed-subset
            selection, and permutation draws; None draws fresh randomness.
            Default is None.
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
        rngs = spawn_rngs(seed, K) if seed is not None else [None] * K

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

            selected = (
                rng.choice(N_data, M, replace=False)
                if rng is not None
                else np.random.choice(N_data, M, replace=False)
            )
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
    ) -> None:
        """
        log_prior: callable, log_prior(params) -> log(P(params))
        """

        super().__init__(xflow, yflow, func_x2y=func_x2y)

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
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Integration points and weights via get_xyw_trans (ranges default
        from the flows)."""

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
        )

        return x_ext, y_ext, w

    def get_cov(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        y_obs: ArrayLike,
        y_err: ArrayLike,
        params: ArrayLike,
        **kwargs: ArrayLike,
    ) -> jax.Array:
        """Covariance from the negative inverse Hessian of the log-likelihood,
        scaled per sample."""

        # make sure params is a jnp array
        # it will affect the shape of the hessian
        params = jnp.asarray(params)

        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **kwargs)

        n_sample = x_obs.size
        hessian = self._dd_log_likelihood_ext(params, x_ext, y_ext, w)
        # we use the mean of the log-likelihood as the loss
        # here we divide the number of samples to get the true covariance
        return -jnp.linalg.inv(hessian[0][0]) / n_sample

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
        params_std, cov)."""

        params_ml: jnp.ndarray
        params_std: jnp.ndarray
        cov: jnp.ndarray

        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **kwargs)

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

        cov = self.get_cov(x_obs, x_err, y_obs, y_err, params_ml, **kwargs)

        params_std = jnp.sqrt(jnp.diag(cov))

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
        **kwargs: ArrayLike,
    ) -> tuple[np.ndarray, jax.Array]:
        """Sobol-QMC posterior grid over [l_bounds, u_bounds] with importance
        weights exp(log_posterior - max)."""

        if len(l_bounds) != len(u_bounds):
            raise ValueError("l_bounds and u_bounds should have the same length.")

        d = len(l_bounds)
        sampler = qmc.Sobol(d=d, scramble=True)

        params_grid = qmc.scale(sampler.random_base2(m=m), l_bounds, u_bounds)

        log_posterior = self.log_posterior(x_obs, x_err, y_obs, y_err, params_grid, **kwargs)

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
        **kwargs: ArrayLike,
    ) -> emcee.EnsembleSampler:
        """Run emcee on the log posterior over the pre-computed grid."""

        if sampler_kwargs is None:
            sampler_kwargs = {}

        if run_mcmc_kwargs is None:
            run_mcmc_kwargs = {}

        x_ext, y_ext, w = self.get_ext_data(x_obs, x_err, y_obs, y_err, **kwargs)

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

        sampler.run_mcmc(initial_state, nsteps, **run_mcmc_kwargs)

        return sampler

    def _get_v_params(self, params: ArrayLike) -> jax.Array:
        params = jnp.asarray(params)
        if params.ndim == 1:
            params = params[None, :]
        return params


class LogLinearML(RegressorML):
    """Log-linear ML regressor: y = 10^(k log10 x + b + sig * eps)."""

    def __init__(self, xflow: FlowVI, yflow: FlowVI, log_prior: Callable | None = None) -> None:
        """p_cond: lognormal of log10 y around the log-linear prediction."""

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
        )


class SaturatedLogLinearML(RegressorML):
    """Saturated log-linear ML regressor (smooth exponential tails around a
    linear core in log10 space)."""

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, width: float = 0.1, log_prior: Callable | None = None
    ) -> None:
        """width: sigmoid transition width of saturated_linear_smooth."""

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
    ) -> None:
        """A_eq/b_eq optionally constrain updates to the hyperplane
        A_eq @ params + b_eq = 0."""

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
    ) -> None:
        """Same layout as PiecewiseLogLinearML with a student-t scatter."""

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
        )

    def parse_piecewise_params(self, params: ArrayLike) -> tuple:
        """Split flat params into (b0, x0, k_lst, dx_lst)."""
        return _parse_piecewise_params(self.n_piece, params)

    def to_each_piece_params(self, params: ArrayLike) -> tuple:
        """Regroup flat params per segment (student-t layout)."""
        return _to_each_piece_params_studentT(self.n_piece, params)


class LogLinearStudentTML(RegressorML):
    """Log-linear student-t ML regressor (see arXiv:2411.02380)."""

    def __init__(self, xflow: FlowVI, yflow: FlowVI, log_prior: Callable | None = None) -> None:
        """p_cond: student-t of log10 y around the log-linear prediction."""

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
        )


class LinearML(RegressorML):
    """Linear ML regressor: y = k x + b + sig * eps."""

    def __init__(self, xflow: FlowVI, yflow: FlowVI) -> None:
        """p_cond: gaussian of y around the linear prediction."""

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
        )


class RegressorGrid(RegressorBase):
    """Grid-search regressor comparing synthetic and observed distributions.

    The comparison statistic used to weight the grid is decided by
    ``compare_constructor``, which is called as
    ``compare_constructor(generator_cond, x_gen, x_obs_gen, y_kdt, y_err_kdt,
    x_obs=..., y_obs=..., y_min=..., y_max=...)`` and must return
    ``compare(*params, seed=None) -> (stat, p_value)``; ``y_min``/``y_max``
    are the configured y range, the clip bounds of the synthetic y at every
    grid point. On the numpy backend a seeded ``fit`` passes each grid point
    its own ``seed`` (an int) for the point's draws; without one the keyword
    is not passed.
    The base class binds none; statistic subclasses bind their own (the KS
    layer below, the permutation energy test, ...).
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
    ) -> None:
        """gen_new_grid: 'mean_std', 'quantile', or a custom callable."""

        if func_x2y is None:
            raise ValueError("No function to convert x to y is provided.")

        super().__init__(xflow, yflow, func_x2y=func_x2y)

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
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit model parameters to observed data using grid-based search and refinement.

        This method performs a grid search over the specified parameter space to fit
        the model to observed ``(x_obs, y_obs)`` data. It generates synthetic data
        using the configured flows and parameters, compares the synthetic and observed
        distributions via the bound two-sample compare statistic, and iteratively zooms into regions of
        low distribution difference. An optional refinement step performs a final dense
        grid search around the best-fit region obtained from the zoom-in procedure.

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
        seed : int or None, optional
            Seed of the synthetic side: the inputs shared by every grid point
            (the x draw with its observation noise and the y error-matching
            table) and, on the numpy backend, every grid point's own draws
            (scatter, observation noise, permutations — one child seed per
            point, so two fits with the same seed are identical to the last
            bit whatever numpy's global RNG holds). The jax backend draws its
            per-grid-point noise from the seed given at construction. None
            draws fresh randomness. Default is None.

        Returns
        -------
        params_mean : ndarray
            Weighted mean of the fitted parameters.
        params_std : ndarray
            Weighted standard deviation of the fitted parameters.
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

        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)

        x_range, x_err_range, y_range, y_err_range = self._set_range(
            x_range, x_err_range, y_range, y_err_range, return_numpy=True
        )

        design_seed, grid_seed, refine_seed = child_seeds(seed, 3)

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
        compare = self.compare_constructor(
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
    grid point's synthetic 2D sample against the observed one with
    ``ndtest.ksnd.ks2d2s``.
    """

    compare_constructor = staticmethod(construct_ks_compare)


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
        self, xflow: FlowVI, yflow: FlowVI, gen_new_grid: str | Callable = "mean_std"
    ) -> None:
        """KS grid search on the (k, b, sig) log-linear family."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=loglinear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            gen_new_grid=gen_new_grid,
        )


class LinearKS(_PositiveSigmaGridMixin, RegressorKS):
    """Linear regressor fitted by KS grid search."""

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, gen_new_grid: str | Callable = "mean_std"
    ) -> None:
        """KS grid search on the (k, b, sig) linear family."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=linear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            gen_new_grid=gen_new_grid,
        )


class RegressorEnergyGrad(RegressorBase):
    """Fit by minimizing the energy distance with gradient descent.

    The synthetic sample is generated differentiably from the parameters
    (reparameterized fixed noise) and the energy distance to the observed
    sample is minimized with an optax optimizer; see
    `raddest.reg.energy.construct_energy_loss` for the exact loss form.
    """

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, *, func_x2y: Callable, func_x2y_jax: Callable
    ) -> None:
        """Store the numpy and jax scatter functions."""

        super().__init__(xflow, yflow, func_x2y=func_x2y)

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
        seed: int | np.random.Generator = 0,
        n_seeds: int = 1,
        optimizer: optax.GradientTransformation | None = None,
        verbose: bool = False,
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
        seed : int or numpy.random.Generator, optional
            Seed of the whole synthetic side of every design: the two flow
            draws with their observation noise, the scatter, and the y
            observation noise. Default is 0.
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
        """
        if n_seeds < 1:
            raise ValueError(f"n_seeds must be at least 1, not {n_seeds}")

        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)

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
                )
            )

        def loss_and_grad(params: jax.Array) -> tuple[jax.Array, jax.Array]:
            values, grads = zip(*(loss.value_and_grad(params) for loss in losses))
            return jnp.mean(jnp.stack(values), axis=0), jnp.mean(jnp.stack(grads), axis=0)

        params = jnp.asarray(params_0, dtype=jnp.float32)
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
    seed : int, optional
        Seed of the jax backend's noise draws and permutation masks; the
        numpy backend's per-grid-point draws are seeded through
        ``fit(seed=...)`` instead. Default is 0.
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
        seed: int = 0,
    ) -> None:
        """See the class docstring for the parameter meanings."""

        if backend not in ("numpy", "jax"):
            raise ValueError(f"backend must be 'numpy' or 'jax', not {backend}")
        if backend == "jax" and chunk_size is not None:
            raise ValueError("chunked estimation is only available with the numpy backend")

        super().__init__(
            xflow,
            yflow,
            func_x2y=func_x2y,
            parser=parser,
            print_mean_std=print_mean_std,
            gen_new_grid=gen_new_grid,
        )

        self.func_x2y_jax = func_x2y_jax
        self.backend = backend
        self.compare_constructor = partial(
            construct_energy_compare,
            permutations=permutations,
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
        )
        if backend == "jax":
            self.compare_batch_constructor = partial(
                construct_energy_compare_jax, permutations=permutations, seed=seed
            )


class LogLinearEnergyPT(_PositiveSigmaGridMixin, RegressorEnergyPT):
    """Log-linear regression fitted by grid search on energy-test p-values.

    The model is y = 10^(k * log10(x) + b + sig * eps) with parameters
    (k, b, sig); the grid is weighted by the permutation energy-test p-value
    (see `RegressorEnergyPT` for the strategy and its options).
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
        seed: int = 0,
    ) -> None:
        """Assembles the loglinear scatter pair with the energy strategy."""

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
        )


class LogLinearEnergyGrad(RegressorEnergyGrad):
    """Log-linear regression fitted by minimizing the energy distance.

    The model is y = 10^(k * log10(x) + b + sig * eps) with eps a fixed
    unit-normal draw; parameters are (k, b, sig).
    """

    def __init__(self, xflow: FlowVI, yflow: FlowVI) -> None:
        """Assembles the loglinear scatter pair with the gradient strategy."""

        super().__init__(
            xflow, yflow, func_x2y=loglinear_scatter, func_x2y_jax=loglinear_scatter_jax
        )
