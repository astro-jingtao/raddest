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

    ``lower_bounds`` is the class's declaration of a bound under which a
    parameter has no meaning — a scatter below 0 is the scatter of its
    absolute value, and a free optimizer settles on either sign. After
    every update a bounded parameter is raised to its bound when the step
    took it below: away from the bound the fit is the unconstrained one,
    and an estimate that the data push below the bound stays on it.
    ``params_0`` must not start below the bound. :meth:`covariance`
    evaluates its sandwich at the fitted parameters, which describes an
    interior optimum: an estimate that sits on the bound is not one, and
    the sandwich does not describe its distribution.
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

        Raises
        ------
        ValueError
            A parameter with a lower bound (``lower_bounds``) starts below
            it.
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
