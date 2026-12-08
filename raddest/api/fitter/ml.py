"""The maximum-likelihood strategy: a jit-compiled likelihood, gradient
steps, trainer, and posterior tools built from a conditional probability.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import emcee
import jax
from jax import jit, vmap
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import qmc

from raddest.api.fitter.base import (
    MLFitRecord,
    RegressorBase,
    _check_mode,
    _design_check,
    _last_record,
)
from raddest.reg.constructor import (
    construct_likelihood,
    construct_log_likelihood,
    construct_trainer,
)
from raddest.reg.map import get_xyw_trans
from raddest.tools import data_hash, spawn_rngs

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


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
            # here we multiply the number of samples to get the true log-likelihood
            log_prior = self.log_prior(params)
            # outside the prior's support the posterior is -inf whatever the
            # likelihood evaluates to there (a student-t density at df <= 0
            # is NaN, and NaN + -inf would be NaN)
            return jnp.where(
                jnp.isneginf(log_prior),
                -jnp.inf,
                self._log_likelihood_ext(params, x_ext, y_ext, w) * n_sample + log_prior,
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
        """Sobol-QMC posterior point set over [l_bounds, u_bounds] with
        importance weights exp(log_posterior - max). ``seed`` fixes the Sobol
        scramble and, through a child, the integration design of the posterior
        evaluation; None (the default) uses the regressor's seed."""

        if len(l_bounds) != len(u_bounds):
            raise ValueError("l_bounds and u_bounds should have the same length.")

        # the integration design comes from the seed itself (the design of a
        # fit on this regressor), the scramble from a child of it
        seed = self.seed if seed is None else seed
        sobol_rng = spawn_rngs(seed, 1)[0]
        d = len(l_bounds)
        sampler = qmc.Sobol(d=d, scramble=True, seed=sobol_rng)

        params_points = qmc.scale(sampler.random_base2(m=m), l_bounds, u_bounds)

        log_posterior = self.log_posterior(
            x_obs, x_err, y_obs, y_err, params_points, seed=seed, **kwargs
        )

        weight = jnp.exp(log_posterior - jnp.nanmax(log_posterior))

        return params_points, weight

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
