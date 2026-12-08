"""The energy-gradient strategy: a differentiable energy-distance loss
minimized with optax, with its sandwich covariance and bootstrap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
import optax
from scipy.stats import norm as scipy_norm

from raddest.api.fitter.base import (
    BootstrapResult,
    EnergyFitRecord,
    RegressorBase,
    _as_jax_float,
    _check_mode,
    _design_check,
    _last_record,
    _refuse_explicit,
)
from raddest.reg.energy import (
    EnergyLoss,
    SandwichCovariance,
    assemble_sandwich,
    construct_energy_loss,
)
from raddest.reg.mock import gen_xy_obs_prepare
from raddest.tools import check_n_eps, data_hash, int_seeds, spawn_rngs

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


def _bounds_arrays(
    lower_bounds: tuple[float | None, ...], dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array]:
    """``lower_bounds`` as two arrays: the bound of every parameter (0 where
    unbounded) and which parameters are bounded."""
    lower = jnp.asarray([0.0 if bound is None else bound for bound in lower_bounds], dtype=dtype)
    bounded = jnp.asarray([bound is not None for bound in lower_bounds])
    return lower, bounded


def _clip_to_bounds(params: jax.Array, bounds: tuple[jax.Array, jax.Array]) -> jax.Array:
    """``params`` with every bounded parameter raised to its bound: the
    projection that keeps the optimizer's iterates feasible."""
    lower, bounded = bounds
    return jnp.where(bounded, jnp.maximum(lower, params), params)


def _check_start(params: jax.Array, bounds: tuple[jax.Array, jax.Array]) -> None:
    """Raise when a bounded parameter starts below its bound: the start
    must be feasible."""
    lower, bounded = (np.asarray(a) for a in bounds)
    below = np.flatnonzero(bounded & (np.asarray(params) < lower))
    if below.size:
        raise ValueError(
            "params_0 must not start below the lower bounds of the bounded parameters: "
            f"parameter(s) {below.tolist()} start below {lower[below].tolist()}"
        )


class RegressorEnergyGrad(RegressorBase):
    """Fit by minimizing the energy distance with optax gradient descent.

    Generates synthetic samples differentiably with fixed reparameterized noise
    (:func:`raddest.reg.energy.construct_energy_loss`), and provides
    :meth:`covariance` (two-sample sandwich) and :meth:`bootstrap` for
    uncertainty. All randomness derives from the constructor ``seed``
    (:class:`RegressorBase`). Subclasses may declare ``lower_bounds`` (per
    parameter, None for unbounded) to project iterates onto feasible bounds;
    :meth:`covariance` assumes an interior optimum. See
    https://github.com/astro-jingtao/raddest/blob/main/docs/energy_usage.md#gradient-descent-on-the-energy-distance
    and
    https://github.com/astro-jingtao/raddest/blob/main/docs/energy_theory.md#6-the-estimator-and-its-covariance
    for details.
    """

    lower_bounds: tuple[float | None, ...] | None = None

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        *,
        func_x2y: Callable,
        func_x2y_jax: Callable,
        n_eps: int = 1,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """Store the numpy and jax scatter functions, the scatter stream count
        ``n_eps`` (``func_x2y_jax`` receives ``eps`` of shape ``(n_eps, N)``),
        and the regressor's ``seed`` (resolved to an int: a Generator is
        consumed for one draw, None draws fresh)."""

        self.n_eps = check_n_eps(n_eps)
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
        """Fit model parameters by gradient descent on the energy distance.

        Records the fitted data digest, estimate, design, and optimizer
        settings on ``self.fit_record_`` (:class:`EnergyFitRecord`) for
        :meth:`covariance` and :meth:`bootstrap`.

        Parameters
        ----------
        x_obs, y_obs : array_like
            Observed ``(x, y)`` data.
        params_0 : array_like
            Initial parameters (must satisfy ``lower_bounds`` if declared).
        N : int, default=1000
            Synthetic sample size per fixed design.
        lr : float, default=1e-2
            Learning rate for the default ``optax.adam(lr)`` optimizer.
        n_step : int, default=10000
            Maximum optimization steps.
        atol, rtol : float, default=1e-4
            Absolute and relative parameter convergence tolerances.
        check_per_step : int, default=100
            Steps between convergence checks and loss history entries.
        n_seeds : int, default=1
            Independent synthetic designs (from ``self.seed``) whose losses are
            averaged (simulation variance scales as ``1 / (n_seeds * N)``).
        optimizer : optax.GradientTransformation or None, optional
            Custom optax optimizer replacing ``optax.adam(lr)``.
        verbose : bool, default=False
            Print loss and parameters at each check.
        scale : array_like or None, optional
            Positive per-feature multipliers ``(2,)`` applied before distances
            (numeric vector only; ``'unit_variance'`` is refused).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            Latent/error bounds for synthetic generation (None uses the flows'
            bounds). ``y_range`` also clips generated ``y``.

        Returns
        -------
        params : ndarray
            Fitted parameters.
        loss_history : ndarray
            Averaged energy loss at each convergence check.

        Raises
        ------
        ValueError
            If any bounded parameter in ``params_0`` starts below
            ``lower_bounds``, or ``n_seeds < 1``.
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

        params = _as_jax_float(params_0)
        bounds = _bounds_arrays(self.lower_bounds or (None,) * len(params), params.dtype)
        _check_start(params, bounds)

        def loss_and_grad(params: jax.Array) -> tuple[jax.Array, jax.Array]:
            values, grads = zip(*(loss.value_and_grad(params) for loss in losses))
            return jnp.mean(jnp.stack(values), axis=0), jnp.mean(jnp.stack(grads), axis=0)

        if optimizer is None:
            optimizer = optax.adam(lr)
        opt_state = optimizer.init(params)

        loss_history = []
        params_old = params

        for i in range(n_step):
            loss_value, grads = loss_and_grad(params)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = _clip_to_bounds(optax.apply_updates(params, updates), bounds)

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
                    n_eps=self.n_eps,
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

        Computes ``H^-1 (S_data / M + S_sim / (n_seeds * N)) H^-1`` on the
        fitting design drawn from ``self.seed``. Evaluate at the fit's own
        estimate (pass ``last_fit=True`` to reuse ``fit_record_``), and call
        :meth:`SandwichCovariance.at_n_seeds` to rescale to another ``n_seeds``
        without refitting. See
        https://github.com/astro-jingtao/raddest/blob/main/docs/energy_usage.md#uncertainty-of-a-gradient-fit-three-methods
        and
        https://github.com/astro-jingtao/raddest/blob/main/docs/energy_theory.md#6-the-estimator-and-its-covariance
        for details.

        Parameters
        ----------
        x_obs, y_obs : array_like
            Observed ``(x, y)`` data.
        params : array_like or None, optional
            Fitted parameters; omit only with ``last_fit=True``.
        N : int, default=1000
            Synthetic sample size per design.
        n_seeds : int, default=1
            Number of synthetic designs averaged, as in :meth:`fit`.
        scale : array_like or None, optional
            Per-feature loss multipliers ``(2,)`` (not reused from ``fit``
            unless ``last_fit=True``).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            As in :meth:`fit`.
        last_fit : bool, default=False
            Reuse ``params`` and the design from ``self.fit_record_`` (other
            design arguments must stay at their defaults).
        check : {'warn', 'raise', 'skip'}, default='warn'
            How to report mismatches against ``self.fit_record_`` when
            ``last_fit=False``.

        Returns
        -------
        SandwichCovariance
            ``cov``, ``data``, ``simulation``, ``std``, and ``n_seeds`` (with
            ``.at_n_seeds(K)``).

        Raises
        ------
        ValueError
            If ``n_seeds < 1``, ``params`` is missing without ``last_fit``,
            ``last_fit=True`` has no prior fit or explicit design args,
            ``check`` is invalid, or a mismatch occurs under ``check='raise'``.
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
        """Bootstrap the fitted parameters across ``B`` refits.

        Each replicate draws a fresh synthetic design (carrying both data and
        simulation variance) on resampled pairs (``method='pairs'``) or data
        drawn from the fitted model (``method='parametric'``). Returns normal
        intervals around ``params``; for ``'pairs'``, also returns the
        design-averaged replicate ``mean`` and ``mean_std`` (recenter
        replicates before reading percentile intervals). See
        https://github.com/astro-jingtao/raddest/blob/main/docs/energy_usage.md#uncertainty-of-a-gradient-fit-three-methods
        and
        https://github.com/astro-jingtao/raddest/blob/main/docs/energy_theory.md#7-the-bootstrap
        for details.

        Parameters
        ----------
        x_obs, y_obs : array_like
            Observed ``(x, y)`` data.
        params : array_like or None, optional
            Fitted parameters (starting point of each refit); omit only with
            ``last_fit=True``.
        B : int, default=100
            Number of bootstrap replicates (at least 2).
        method : {'pairs', 'parametric'}, default='pairs'
            Resampling scheme for replicate datasets.
        N, n_seeds, lr, n_step, atol, rtol, check_per_step, optimizer : optional
            Refit settings matching :meth:`fit` (same defaults).
        alpha : float, default=0.05
            Two-sided significance level for ``ci_lower``/``ci_upper``.
        verbose : bool, default=False
            Passed to each refit.
        scale : array_like or None, optional
            Per-feature loss multipliers ``(2,)`` (not reused from ``fit``
            unless ``last_fit=True``).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            As in :meth:`fit`.
        last_fit : bool, default=False
            Reuse ``params``, design, and optimizer settings from
            ``self.fit_record_``.
        check : {'warn', 'raise', 'skip'}, default='warn'
            How to report mismatches against ``self.fit_record_`` when
            ``last_fit=False``.

        Returns
        -------
        BootstrapResult
            Replicates ``params``, ``std``, ``ci_lower``/``ci_upper``,
            ``method``, ``n_unique``, and (for ``'pairs'``) ``mean``/``mean_std``.

        Raises
        ------
        ValueError
            If ``method`` is unknown, ``B < 2``, ``alpha`` is outside
            ``(0, 1)``, ``params``/``last_fit`` usage is invalid, ``check`` is
            invalid, or a mismatch occurs under ``check='raise'``.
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
