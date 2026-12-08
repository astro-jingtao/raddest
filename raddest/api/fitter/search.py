"""The search strategies: a zoom-in parameter search — a grid or a
quasi-random point set — weighted by a two-sample compare, bound to the 2D KS
test or to the permutation energy test, each with a numpy and a jax backend.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Callable

import numpy as np
from numpy.typing import ArrayLike

from raddest.api.fitter.base import ConfidenceSet, RegressorBase, _confidence_set
from raddest.reg.constructor import construct_ks_compare, construct_ks_compare_jax
from raddest.reg.energy import (
    DEFAULT_WEIGHT,
    check_batch_size,
    check_weight,
    construct_energy_compare,
    construct_energy_compare_jax,
    is_unit_variance,
)
from raddest.reg.mock import gen_xy_obs_prepare
from raddest.search import (
    _as_box,
    _run_zoom_in_search,
    child_seeds,
    gen_new_box_mean_std,
    gen_new_box_quantile,
    get_weighted_res,
    normalize_search,
    normalize_single_search,
)
from raddest.tools import check_n_eps

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


class RegressorSearch(RegressorBase):
    """Search regressor comparing synthetic and observed distributions.

    Each round of :meth:`fit` searches a set of parameter values — a grid by
    default, a quasi-random point set under ``method='qmc'`` — by generating
    a synthetic sample at every point and weighting the point with a
    two-sample statistic against the observed sample; the next round's region
    is regenerated around the weighted fit. The comparison statistic is
    decided by ``compare_constructor``, which is called as
    ``compare_constructor(generator_cond, x_gen, x_obs_gen, y_kdt, y_err_kdt,
    x_obs=..., y_obs=..., y_min=..., y_max=...)`` and must return
    ``compare(*params, seed=None) -> (stat, p_value)``; ``y_min``/``y_max``
    are the configured y range, the clip bounds of the synthetic y at every
    parameter point. On the numpy backend ``fit`` passes each point its own
    ``seed`` (an int, a child of the regressor's) for the point's draws.
    The base class binds none; statistic subclasses bind their own (the KS
    layer below, the permutation energy test, ...). The regressor's ``seed``
    (see :class:`RegressorBase`) fixes the synthetic side of ``fit`` and
    ``confidence_set``: the inputs shared by every point and every
    point's own draws, on both backends.
    """

    compare_constructor: Callable | None = None

    # Evaluation backend: 'numpy' runs one joblib worker per parameter point
    # (the compare closure must then stay jax-free, or every worker process
    # would allocate its own GPU context and OOM); 'jax' evaluates the whole
    # point set inside this process through compare_batch_constructor instead.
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
        gen_new_box: str | Callable = "mean_std",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """gen_new_box: 'mean_std', 'quantile', or a custom callable that
        returns the next round's box; ``seed``: the regressor's seed."""

        if func_x2y is None:
            raise ValueError("No function to convert x to y is provided.")

        super().__init__(xflow, yflow, func_x2y=func_x2y, seed=seed)

        self.parser = parser
        self.print_mean_std = print_mean_std

        if isinstance(gen_new_box, str):
            self.gen_new_box_name = gen_new_box
            if gen_new_box == "mean_std":
                self.gen_new_box = gen_new_box_mean_std
            elif gen_new_box == "quantile":
                self.gen_new_box = gen_new_box_quantile
            else:
                raise ValueError(f"Unknown gen_new_box: {gen_new_box}")
        elif callable(gen_new_box):
            self.gen_new_box_name = "custom"
            self.gen_new_box = gen_new_box
        else:
            raise TypeError(
                f"gen_new_box must be 'mean_std', 'quantile', or a callable, not {gen_new_box!r}"
            )

    def _set_gen_new_box_kwargs(self, gen_new_box_kwargs: dict | None) -> dict:
        if gen_new_box_kwargs is None:
            gen_new_box_kwargs = {}
        return gen_new_box_kwargs

    def _set_gen_new_box_refine_kwargs(self, gen_new_box_refine_kwargs: dict | None) -> dict:
        if gen_new_box_refine_kwargs is None:
            gen_new_box_refine_kwargs = {}
        return gen_new_box_refine_kwargs

    def _prepare_search_compare(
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
        synthetic-side inputs shared by every parameter point, the backend's
        compare callables, and the child seeds (of the regressor's ``seed``)
        of the zoom-in rounds and the refinement search. ``compare_constructor``
        replaces the class's binding for the numpy compare (the KS inversion
        builds the permutation p-value its test needs); None is the binding.
        ``batch_kwargs`` are extra keyword arguments of the jax batch
        constructor (the KS inversion passes its permutation count)."""
        x_obs = np.asarray(x_obs)
        y_obs = np.asarray(y_obs)

        x_range, x_err_range, y_range, y_err_range = self._set_range(
            x_range, x_err_range, y_range, y_err_range, return_numpy=True
        )

        design_seed, search_seed, refine_seed = child_seeds(self.seed, 3)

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
        # with the numpy backend each process in zoom_in_search must not import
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
        return compare, batch_compare, search_seed, refine_seed

    def fit(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        *,
        box: ArrayLike,
        method: str = "grid",
        n_grid_init: int | list | None = None,
        n_grid: int | list | None = None,
        n_grid_refine: int | list | None = None,
        n_points_init: int | None = None,
        n_points: int | None = None,
        n_points_refine: int | None = None,
        check: str = "raise",
        N: int = 1000,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
        num_process: int = 10,
        max_i: int = 10,
        early_stop: bool = True,
        stop_sigma: float = 2.0,
        stop_patience: int = 2,
        rtol: float = 1e-3,
        atol: float = 1e-3,
        verbose: bool = False,
        refine: bool = True,
        gen_new_box_kwargs: dict | None = None,
        gen_new_box_refine_kwargs: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit model parameters to observed data by a zoom-in parameter search.

        This method searches the parameter space for the model that matches
        the observed ``(x_obs, y_obs)`` data. It generates synthetic data
        using the configured flows and parameters, compares the synthetic and
        observed distributions via the bound two-sample compare statistic, and
        iteratively zooms into regions of low distribution difference. An
        optional refinement step performs a final dense search around the
        best-fit region obtained from the zoom-in procedure.

        ``box`` is always one ``(low, high)`` pair per parameter regardless of
        ``method``. ``method`` names the search explicitly: ``'grid'`` (the
        default) lays a cartesian grid on each round's box (``n_grid`` default
        10; ``n_grid_init`` defaults to ``n_grid``; ``n_grid_refine`` defaults
        to ``2 * n_grid``), and ``'qmc'`` evaluates a scrambled Sobol point
        set of each round's box (``n_points`` defaults to the power of two
        closest to ``10 ** n_par``; ``n_points_init`` defaults to ``n_points``;
        ``n_points_refine`` defaults to ``2 ** n_par * n_points``, equal to
        the power of two closest to ``20 ** n_par`` when ``n_points`` is
        omitted; explicit counts round up to a power of two with a notice).
        Count arguments belonging to the other method are checked under
        ``check`` (``'raise'`` by default, ``'warn'``, or ``'skip'``).

        The zoom-in stops early once the search has settled: for
        ``stop_patience`` consecutive rounds, the p-weighted center of every
        parameter moved by less than ``stop_sigma`` times its standard error
        under the weights (the weighted std over the square root of the
        effective number of points), or by less than ``atol + rtol *
        |center|`` where that is larger. Every round draws fresh synthetic
        noise, so the center wanders at that scale once the region has stopped
        moving — a plain relative tolerance on it does not fire there, which
        is why the rule is stated in standard errors. ``early_stop=False`` runs
        all ``max_i`` rounds.

        The fit's randomness all derives from the regressor's ``seed``
        (:class:`RegressorBase`): the inputs shared by every parameter point
        (the x draw with its observation noise and the y error-matching
        table), every point's own draws (scatter, observation noise,
        permutations — one child seed per point, on the numpy backend), the
        point set's scramble, and the jax backend's noise and masks, so two
        fits on one regressor are identical whatever numpy's global RNG holds.

        Parameters
        ----------
        x_obs : array_like
            Observed x data.
        y_obs : array_like
            Observed y data.
        box : array_like
            Initial search box: one ``(low, high)`` pair per parameter, used
            identically by ``method='grid'`` and ``method='qmc'``.
        method : {'grid', 'qmc'}, optional
            The search: a grid or a quasi-random point set. Default is 'grid'.
        n_grid_init : int or list or None, optional
            ``method='grid'`` only: values per axis of the initial round — one
            count, or one per parameter; None uses ``n_grid``.
        n_grid : int or list or None, optional
            ``method='grid'`` only: values per axis of every zoom-in round —
            one count, or one per parameter; None uses 10.
        n_grid_refine : int or list or None, optional
            ``method='grid'`` only: values per axis of the refinement round —
            one count, or one per parameter; None uses ``2 * n_grid``.
        n_points_init : int or None, optional
            ``method='qmc'`` only: points of the initial round, rounded up to
            a power of two; None uses ``n_points``.
        n_points : int or None, optional
            ``method='qmc'`` only: points of every zoom-in round, rounded up
            to a power of two; None uses the power of two closest to
            ``10 ** n_par``.
        n_points_refine : int or None, optional
            ``method='qmc'`` only: points of the refinement round, rounded up
            to a power of two; None uses ``2 ** n_par * n_points`` (closest
            power of two to ``20 ** n_par`` when ``n_points`` is None).
        check : {'raise', 'warn', 'skip'}, optional
            How to handle count arguments that belong to the other ``method``.
            Default is 'raise'.
        N : int, default=1000
            Number of samples to generate for the synthetic dataset at each
            parameter point.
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
            Number of parallel processes used during the search. Ignored
            when the regressor runs its jax backend, which evaluates the
            whole point set in this process.
        max_i : int, default=10
            Maximum number of zoom-in iterations for the adaptive search.
        early_stop : bool, default=True
            Stop the zoom-in when the search has settled (see above) instead
            of running every ``max_i`` round.
        stop_sigma : float, default=2.0
            The settled search's center moves by less than this many standard
            errors per round, in every parameter.
        stop_patience : int, default=2
            Consecutive settled rounds before the zoom stops.
        rtol : float, default=1e-3
            With ``atol``, a floor on the movement that counts as settled:
            a center moving by less than ``atol + rtol * |center|`` is settled
            whatever its standard error.
        atol : float, default=1e-3
            The absolute part of that floor.
        verbose : bool, default=False
            If True, print progress information during fitting.
        refine : bool, default=True
            If True, perform one more search on the box the final zoom-in
            result suggests.
        gen_new_box_kwargs : dict or None, optional
            Keyword arguments passed to ``gen_new_box`` for the box of every
            zoom-in round: with the default generator ``n_sigma`` (default
            2), ``n_cell`` (default 1) and ``d_par_min`` (default 1e-3) — the
            half-width of the box is at least ``n_cell`` cells of the current
            round plus ``d_par_min`` — and ``range_par``.
        gen_new_box_refine_kwargs : dict or None, optional
            Keyword arguments passed to ``gen_new_box`` for the box of the
            refinement search.

        Returns
        -------
        params_mean : ndarray
            Weighted mean of the fitted parameters.
        params_std : ndarray
            Weighted standard deviation of the fitted parameters: a width of
            the final point set under its p-values, not a confidence interval
            — :meth:`RegressorEnergyPT.confidence_set` and
            :meth:`RegressorKS.confidence_set` invert a test for that.
        res_arr : ndarray
            Array containing the search results. Each row corresponds to one
            parameter point, with parameter values and their associated test
            statistic and p-value.
        """

        if self.compare_constructor is None:
            raise ValueError(
                f"{type(self).__name__} binds no compare_constructor; a "
                "two-sample statistic is required to weight the search."
            )
        if self.backend == "jax":
            if self.compare_batch_constructor is None:
                raise ValueError(
                    f"{type(self).__name__} defines no jax search backend; fit with backend='numpy'."
                )
            if getattr(self, "func_x2y_jax", None) is None:
                raise ValueError(
                    f"{type(self).__name__} provides no "
                    "func_x2y_jax; the jax search backend needs a "
                    "differentiable scatter function."
                )
        box = _as_box(box)
        n_par = len(box)
        search, cell_widths, n_init, n, n_refine = normalize_search(
            method,
            n_par=n_par,
            n_grid_init=n_grid_init,
            n_grid=n_grid,
            n_grid_refine=n_grid_refine,
            n_points_init=n_points_init,
            n_points=n_points,
            n_points_refine=n_points_refine,
            check=check,
        )

        compare, batch_compare, search_seed, refine_seed = self._prepare_search_compare(
            x_obs,
            y_obs,
            N=N,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
        )

        w_index = n_par + 1

        this_gen_new_box = partial(
            self.gen_new_box, **self._set_gen_new_box_kwargs(gen_new_box_kwargs)
        )
        this_gen_new_box_refine = partial(
            self.gen_new_box, **self._set_gen_new_box_refine_kwargs(gen_new_box_refine_kwargs)
        )

        res_arr = _run_zoom_in_search(
            compare,
            box,
            w_index,
            self.parser,
            this_gen_new_box,
            search=search,
            cell_widths=cell_widths,
            n_init=n_init,
            n=n,
            n_refine=n_refine,
            print_mean_std=self.print_mean_std,
            num_process=num_process,
            max_i=max_i,
            rtol=rtol,
            atol=atol,
            verbose=verbose,
            batch_func=batch_compare,
            seed=search_seed,
            early_stop=early_stop,
            stop_sigma=stop_sigma,
            stop_patience=stop_patience,
            refine=refine,
            gen_new_box_refine=this_gen_new_box_refine,
            refine_seed=refine_seed,
        )

        params_mean, params_std = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])

        return params_mean, params_std, res_arr


class RegressorKS(RegressorSearch):
    """Search regressor weighting the zoom-in by the 2D two-sample KS test.

    The KS binding of the search machinery: ``compare_constructor`` is
    :func:`raddest.reg.constructor.construct_ks_compare`, which scores each
    parameter point's synthetic 2D sample against the observed one with the
    statistic of ``ndtest.ksnd.ks2d2s`` and weights the points by the test's
    analytic p-value — a smooth, cheap ranking of the points that is not a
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
        Result parser and progress printer, as in `RegressorSearch`.
    func_x2y_jax : callable or None, optional
        Differentiable scatter function; required by the jax backend.
        Default is None.
    backend : {'numpy', 'jax'}, optional
        Evaluation engine. ``'numpy'`` (default) evaluates the points with
        one joblib worker per point, the Fortran kernel of ``ndtest`` once
        per relabelling; ``'jax'`` evaluates the whole point set in this
        process, every relabelled split of a point at once as matrix products
        on the jax device
        (:func:`raddest.reg.constructor.construct_ks_compare_jax`) — a few
        milliseconds per point at ``N = 1000`` against ``M = 2000``
        against about 0.2 s on one worker, and no worker processes.
        Default is 'numpy'.
    gen_new_box : str, optional
        The rule that regenerates the zoom-in box every round. Default is
        'mean_std'.
    n_eps : int, optional
        The number of unit-normal scatter streams the jax backend draws per
        point: ``func_x2y_jax`` receives ``eps`` of shape ``(n_eps, N)`` and
        indexes the streams it needs (``eps[0]``, ``eps[1]``, ...). A model
        whose parameters are random effects, e.g. ``k ~ N(mu_k, sigma_k)``
        and ``b ~ N(mu_b, sigma_b)``, needs one stream per random coefficient
        (``n_eps=2``); the shipped models need 1. Default is 1.
    seed : int or None, optional
        The regressor's seed (`RegressorBase`): the jax backend's noise draws
        and shared relabellings, and on the numpy backend every point's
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
        gen_new_box: str | Callable = "mean_std",
        n_eps: int = 1,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """See the class docstring for the parameter meanings."""

        if backend not in ("numpy", "jax"):
            raise ValueError(f"backend must be 'numpy' or 'jax', not {backend}")
        if backend == "jax" and func_x2y_jax is None:
            raise ValueError("backend='jax' needs a func_x2y_jax scatter function")
        n_eps = check_n_eps(n_eps)
        super().__init__(
            xflow,
            yflow,
            func_x2y=func_x2y,
            parser=parser,
            print_mean_std=print_mean_std,
            gen_new_box=gen_new_box,
            seed=seed,
        )
        self.func_x2y_jax = func_x2y_jax
        self.backend = backend
        self.n_eps = n_eps
        if backend == "jax":
            self.compare_batch_constructor = partial(
                construct_ks_compare_jax, seed=self.seed, n_eps=n_eps
            )

    def confidence_set(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        box: ArrayLike,
        *,
        method: str = "grid",
        n_grid: int | list | None = None,
        n_points: int | None = None,
        check: str = "raise",
        alpha: float = 0.05,
        N: int = 1000,
        permutations: int = 200,
        num_process: int = 10,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
    ) -> ConfidenceSet:
        """Confidence set by inverting the 2D KS permutation test on a grid
        or on a quasi-random point set.

        Every parameter point gets its own synthetic sample and the
        permutation p-value of the KS statistic against the observed data —
        the pooled sample relabelled ``permutations`` times,
        ``p = (1 + #(D_perm >= D)) / (1 + permutations)``
        (:func:`raddest.reg.constructor.ks2d2s_permutation`, or
        :func:`raddest.reg.constructor.ks2d2s_permutation_jax` on the jax
        backend) — and the set is ``{theta in the points : p(theta) > alpha}``.
        The p-value the points of :meth:`fit` are weighted by, the analytic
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
        only where the points lie (``censored`` marks the axes on which the
        set reaches the edge of the searched region); exact only on the
        points' resolution; and no p-value below ``1 / (1 + permutations)``. A slice
        through the estimate is a conditional set, not an interval: use the
        projections. The points share the synthetic-side inputs, and on the
        jax backend the relabellings too, so neighbouring p-values are
        correlated (each exact on its own).

        Parameters
        ----------
        x_obs, y_obs : array_like
            The observed data.
        box : array_like
            Search box around the estimate: one ``(low, high)`` pair per
            parameter, used identically by ``method='grid'`` and
            ``method='qmc'``.
        method : {'grid', 'qmc'}, optional
            A grid or a quasi-random point set. Default is 'grid'.
        n_grid : int or list or None, optional
            ``method='grid'`` only: values per axis — one count, or one per
            parameter; None uses 10.
        n_points : int or None, optional
            ``method='qmc'`` only: points of the set, rounded up to a power
            of two; None uses the power of two closest to ``10 ** n_par``.
        check : {'raise', 'warn', 'skip'}, optional
            How to handle count arguments belonging to the other ``method``.
            Default is 'raise'.
        alpha : float, optional
            Coverage level of the set. Default is 0.05.
        N : int, optional
            Number of synthetic points per parameter point. The set is exact at
            every ``N``; ``N`` sets its width through the test's power, up
            to the data limit — on the example mock at ``M = 2000`` the axis
            half-widths stop shrinking between ``N = 1000`` and ``N = 4000``
            (``docs/energy_theory.md`` Section 8 has them against ``N``
            next to the energy set's). Default is 1000.
        permutations : int, optional
            Relabellings per parameter point. Each is one evaluation of the
            KS statistic: about 1 ms at ``N = 1000`` against ``M = 2000`` on
            the numpy backend, so a point costs about 0.2 s at the
            default 200, divided by ``num_process``; a few milliseconds on
            the jax backend. Default is 200.
        num_process : int, optional
            Worker processes of the numpy backend; ignored by the jax
            backend. Default is 10.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float), optional
            As in :meth:`fit`.

        Returns
        -------
        ConfidenceSet
            ``params`` ``(G, p)`` with the KS statistic ``stat`` and p-value
            ``p`` of every parameter point, the membership ``member`` ``(G,)``,
            the axis projections ``lower``/``upper`` ``(p,)`` (NaN on an
            axis the set does not reach), ``censored`` ``(p,)`` — the set
            reaches the end of a grid axis, or the outermost cell of the
            point set's box — and ``empty``.

        Raises
        ------
        ValueError
            ``alpha`` outside (0, 1); ``permutations < 1``; invalid ``method``,
            ``box``, or ``check``; or mismatched count arguments under
            ``check='raise'``.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        if permutations < 1:
            raise ValueError(f"permutations must be at least 1, not {permutations}")
        box = _as_box(box)
        search, edge_margin, n = normalize_single_search(
            method, n_par=len(box), n_grid=n_grid, n_points=n_points, check=check
        )
        compare, batch_compare, search_seed, _ = self._prepare_search_compare(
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
        res_arr = search(
            compare,
            box,
            n,
            self.parser,
            num_process=num_process,
            batch_func=batch_compare,
            seed=search_seed,
        )
        return _confidence_set(res_arr, box, alpha=alpha, edge_margin=edge_margin(box, n))


class RegressorEnergyPT(RegressorSearch):
    """Search regressor weighting the zoom-in by energy-test p-values.

    The energy-test counterpart of the KS search regressors: same zoom-in
    machinery, with the 2D two-sample KS compare replaced by the permutation
    energy test. At each parameter point a synthetic sample is generated and
    its energy distance to the observed sample is converted to a p-value,
    which weights the points. Each point costs O((N + M)^2 * permutations);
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
        Result parser and progress printer, as in `RegressorSearch`.
    func_x2y_jax : callable or None, optional
        Differentiable scatter function; required by the jax backend.
        Default is None.
    permutations : int, optional
        Number of permutations per parameter point. Default is 200.
    chunk_size, chunk_iter : int or None, optional
        Chunked-estimation options of `raddest.reg.energy.energy_test`
        (numpy backend only). Default is None.
    backend : {'numpy', 'jax'}, optional
        Evaluation engine. ``'numpy'`` (default) evaluates the points with
        one joblib worker per point; ``'jax'`` evaluates the whole point set
        in this process with vectorized permutations on the jax device (see
        `raddest.reg.energy.construct_energy_compare_jax`) — this is where
        GPU parallelism pays off. `num_process` is ignored with the jax
        backend. Default is 'numpy'.
    gen_new_box : str, optional
        The rule that regenerates the zoom-in box every round. Default is
        'mean_std'.
    n_eps : int, optional
        The number of unit-normal scatter streams the jax backend draws per
        point: ``func_x2y_jax`` receives ``eps`` of shape ``(n_eps, N)`` and
        indexes the streams it needs (``eps[0]``, ``eps[1]``, ...). A model
        whose parameters are random effects, e.g. ``k ~ N(mu_k, sigma_k)``
        and ``b ~ N(mu_b, sigma_b)``, needs one stream per random coefficient
        (``n_eps=2``); the shipped models need 1. Default is 1.
    seed : int or None, optional
        The regressor's seed (`RegressorBase`): the jax backend's noise draws
        and permutation masks, and on the numpy backend every point's
        own draws and the shared synthetic inputs, all derive from it, so
        two fits on one regressor are identical; None draws a fresh seed at
        construction. Default is None.
    scale : array_like, str or None, optional
        Per-feature multipliers ``(2,)`` of the energy distance on the
        ``(x, y)`` plane, or ``'unit_variance'`` (``1 / std`` of every
        feature of each point's pooled synthetic-and-observed sample),
        as in `raddest.reg.energy.energy_test`; the raw units weight the
        features by their spread, so an axis spanning a wider range
        dominates the test. Fixed at construction, since the weights
        are the p-values of one test. Default is None.
    weight : {'permutation', 'rank_one', 'three_moment', 'quadratic'}, optional
        What weights the points. A closed-form law (the default,
        ``'three_moment'``; ``'rank_one'`` and ``'quadratic'`` are the other
        two) turns each point's statistic into a p-value through the
        closed form of its permutation null
        (`raddest.reg.energy.energy_null`): no permutations, no floor —
        beyond the permutation floor, where every permutation p-value is the
        same ``1 / (permutations + 1)`` and the weights carry no information,
        the law keeps ranking the points. ``'three_moment'`` is calibrated
        within 5% down to p = 1e-2 and 18% down to 1e-3 on every sample
        family measured, ridges and isotropic alike (anti-conservative by up
        to 42% at 1e-4); ``'rank_one'`` is exact for a ridge-like pooled
        sample (the regression plane) and conservative by factors of 1.3-100
        otherwise; ``'quadratic'`` is calibrated within 5% down to 1e-3 and
        15% down to 1e-4 at the price of an eigendecomposition per point
        (see the table in `docs/energy_theory.md`). Where the inversion's work
        cap binds — on a ridge spectrum at a p-value below about 2e-18 at
        n = 10^4 pooled points, 6e-75 at n = 2400, at n = 400 only beyond
        the double-precision range — a point takes the three-moment
        law's p-value instead, with no per-point flag (``energy_null`` has
        one, ``quadratic_exact``; the search result does not). The zoom-in's
        early rounds, far from the optimum, may sit entirely in that regime —
        the three-moment law still ranks them, which is all the weights need
        there — while the final round's p-values around the optimum are the
        exact law's. ``'permutation'`` is the exact permutation p-value,
        floored at ``1 / (permutations + 1)``.
        The laws guide a search; they are not a test — :meth:`confidence_set`
        refuses them. Default is 'three_moment'.
    batch_size : int or None, optional
        jax backend only (ignored by the numpy backend, whose workers hold
        the matrix in host memory — see ``chunk_size``/``chunk_iter`` for
        sub-sampling instead): the row block of each point's pooled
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
        gen_new_box: str | Callable = "mean_std",
        seed: int | None = None,
        scale: ArrayLike | None = None,
        weight: str = DEFAULT_WEIGHT,
        batch_size: int | None = None,
        n_eps: int = 1,
    ) -> None:
        """See the class docstring for the parameter meanings."""

        if backend not in ("numpy", "jax"):
            raise ValueError(f"backend must be 'numpy' or 'jax', not {backend}")
        if backend == "jax" and chunk_size is not None:
            raise ValueError("chunked estimation is only available with the numpy backend")
        check_weight(weight)
        batch_size = check_batch_size(batch_size)
        n_eps = check_n_eps(n_eps)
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
            gen_new_box=gen_new_box,
            seed=seed,
        )

        self.func_x2y_jax = func_x2y_jax
        self.backend = backend
        self.scale = scale
        self.weight = weight
        self.batch_size = batch_size
        self.n_eps = n_eps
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
                n_eps=n_eps,
            )

    def confidence_set(
        self,
        x_obs: ArrayLike,
        y_obs: ArrayLike,
        box: ArrayLike,
        *,
        method: str = "grid",
        n_grid: int | list | None = None,
        n_points: int | None = None,
        check: str = "raise",
        alpha: float = 0.05,
        N: int = 1000,
        num_process: int = 10,
        x_range: tuple[float, float] | None = None,
        x_err_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        y_err_range: tuple[float, float] | None = None,
    ) -> ConfidenceSet:
        """Confidence set by inverting the energy permutation test on a grid
        or on a quasi-random point set.

        Every parameter point gets its own synthetic sample and its one-tailed
        permutation p-value against the observed data (one search evaluation
        of :meth:`fit`, without zooming or refinement); the set is
        ``{theta in the points : p(theta) > alpha}``. It is exact under the
        model: at the true parameters the synthetic sample and the data are
        same-distributed and independent, so the p-value is uniform on its
        points and the truth falls outside the set with probability at most
        ``alpha`` — no large-sample approximation, no refitting. What it
        costs: the set is joint over all parameters, so its one-dimensional
        axis projections (``lower``/``upper``) are marginal intervals that are
        wider than an interval built for one parameter alone; it covers only
        what was searched (``censored`` marks the axes on which the set
        reaches the end of a grid axis, or the outermost cell of a point
        set's box — widen there); the points share the synthetic-side inputs,
        so p-values of neighbouring points are correlated (each is exact on
        its own); and with ``permutations``
        permutations no p-value falls below ``1 / (1 + permutations)``. A
        slice through the estimate with the other parameters fixed is a
        conditional set, not a confidence interval: use the projections.

        Parameters
        ----------
        x_obs, y_obs : array_like
            The observed data.
        box : array_like
            Search box around the estimate: one ``(low, high)`` pair per
            parameter, used identically by ``method='grid'`` and
            ``method='qmc'``.
        method : {'grid', 'qmc'}, optional
            A grid or a quasi-random point set. Default is 'grid'.
        n_grid : int or list or None, optional
            ``method='grid'`` only: values per axis — one count, or one per
            parameter; None uses 10.
        n_points : int or None, optional
            ``method='qmc'`` only: points of the set, rounded up to a power
            of two; None uses the power of two closest to ``10 ** n_par``.
        check : {'raise', 'warn', 'skip'}, optional
            How to handle count arguments belonging to the other ``method``.
            Default is 'raise'.
        alpha : float, optional
            Coverage level of the set. Default is 0.05.
        N : int, optional
            Number of synthetic points per parameter point. The set is exact at
            every ``N`` and ``N`` sets its width through the test's power: a
            larger ``N`` narrows the set until the data limit, at
            ``O((N + M)^2 * permutations)`` per parameter point. No ``n_seeds``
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
        ConfidenceSet
            ``params`` ``(G, p)`` with the statistic ``stat`` and p-value
            ``p`` of every parameter point, the membership ``member`` ``(G,)``,
            the axis projections ``lower``/``upper`` ``(p,)`` (NaN on an axis
            the set does not reach), ``censored`` ``(p,)``, and ``empty``.

        Raises
        ------
        ValueError
            ``alpha`` outside (0, 1); a closed-form ``weight``; invalid
            ``method``, ``box``, or ``check``; or mismatched count arguments
            under ``check='raise'``.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
        if self.weight != "permutation":
            raise ValueError(
                "confidence_set inverts the exact permutation test; it needs "
                f"weight='permutation', not the closed-form {self.weight!r}"
            )
        box = _as_box(box)
        search, edge_margin, n = normalize_single_search(
            method, n_par=len(box), n_grid=n_grid, n_points=n_points, check=check
        )
        compare, batch_compare, search_seed, _ = self._prepare_search_compare(
            x_obs,
            y_obs,
            N=N,
            x_range=x_range,
            x_err_range=x_err_range,
            y_range=y_range,
            y_err_range=y_err_range,
        )
        res_arr = search(
            compare,
            box,
            n,
            self.parser,
            num_process=num_process,
            batch_func=batch_compare,
            seed=search_seed,
        )
        return _confidence_set(res_arr, box, alpha=alpha, edge_margin=edge_margin(box, n))


class _PositiveSigmaSearchMixin:
    """Zoom-in defaults for models whose third parameter is a non-negative
    scatter: the sigma axis of the box never goes below 0."""

    _range_par = [[-np.inf, np.inf], [-np.inf, np.inf], [0, np.inf]]

    def _set_gen_new_box_kwargs(self, gen_new_box_kwargs: dict | None) -> dict:
        box_kwargs = super()._set_gen_new_box_kwargs(gen_new_box_kwargs)
        box_kwargs.setdefault("range_par", self._range_par)
        return box_kwargs

    def _set_gen_new_box_refine_kwargs(self, gen_new_box_refine_kwargs: dict | None) -> dict:
        box_kwargs = super()._set_gen_new_box_refine_kwargs(gen_new_box_refine_kwargs)
        box_kwargs.setdefault("range_par", self._range_par)
        return box_kwargs
