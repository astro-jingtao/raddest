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

    :meth:`fit` iteratively searches a parameter box (grid or QMC Sobol set)
    weighted by a two-sample test p-value from ``compare_constructor``,
    regenerating the box around each round's weighted fit. Subclasses bind
    ``compare_constructor`` (and ``compare_batch_constructor`` for the jax
    backend). All randomness derives from the constructor ``seed``
    (:class:`RegressorBase`).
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
        """Prepare shared synthetic inputs, numpy/jax compare callables, and
        child seeds for :meth:`fit` and :meth:`confidence_set`. Optional
        ``compare_constructor`` and ``batch_kwargs`` override/extend the
        class bindings (used by KS test inversion)."""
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
        """Fit model parameters by an adaptive zoom-in parameter search.

        Evaluates synthetic samples over ``box`` on a grid (``method='grid'``)
        or scrambled Sobol set (``method='qmc'``), weights each point by the
        bound two-sample statistic's p-value, and zooms in until settled
        (``early_stop``) or ``max_i`` rounds, with an optional final
        refinement round. Randomness derives from the constructor ``seed``.
        See https://github.com/astro-jingtao/raddest/blob/main/docs/ks_usage.md
        and
        https://github.com/astro-jingtao/raddest/blob/main/docs/energy_usage.md#search-weighted-by-energy-test-p-values
        for details.

        Parameters
        ----------
        x_obs, y_obs : array_like
            Observed ``(x, y)`` data.
        box : array_like
            Initial search box: one ``(low, high)`` pair per parameter.
        method : {'grid', 'qmc'}, default='grid'
            Cartesian grid or scrambled Sobol point set.
        n_grid_init, n_grid, n_grid_refine : int, list of int, or None, optional
            ``method='grid'`` values per axis for the initial, zoom, and
            refinement rounds (scalar or per-parameter list). Defaults:
            ``n_grid=10``, ``n_grid_init=n_grid``, ``n_grid_refine=2 * n_grid``.
        n_points_init, n_points, n_points_refine : int or None, optional
            ``method='qmc'`` point counts for the initial, zoom, and refinement
            rounds (explicit values round up to a power of two). Defaults:
            ``n_points`` = power of two closest to ``10 ** n_par``,
            ``n_points_init = n_points``,
            ``n_points_refine = 2 ** n_par * n_points`` (power of two closest
            to ``20 ** n_par`` when ``n_points`` is None).
        check : {'raise', 'warn', 'skip'}, default='raise'
            How to handle count arguments belonging to the other ``method``.
        N : int, default=1000
            Synthetic sample size per parameter point.
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            Latent/error bounds for synthetic generation (None uses the flows'
            bounds). ``y_range`` also clips generated ``y``.
        num_process : int, default=10
            Joblib worker count on the numpy backend (ignored on jax).
        max_i : int, default=10
            Maximum zoom-in rounds after round 0.
        early_stop : bool, default=True
            Stop once the weighted center moves within ``max(stop_sigma * se,
            atol + rtol * |center|)`` in every parameter for ``stop_patience``
            consecutive rounds.
        stop_sigma : float, default=2.0
            Standard-error multiplier for early stopping.
        stop_patience : int, default=2
            Consecutive settled rounds required before early stopping.
        rtol, atol : float, default=1e-3
            Relative and absolute movement floor for early stopping.
        verbose : bool, default=False
            Print per-round parameter summaries and stop reason.
        refine : bool, default=True
            Run a denser final search on the box from the last zoom round.
        gen_new_box_kwargs, gen_new_box_refine_kwargs : dict or None, optional
            Keyword arguments forwarded to ``gen_new_box`` for zoom rounds and
            the refinement round (e.g. ``n_sigma``, ``n_cell``, ``d_par_min``,
            ``range_par``).

        Returns
        -------
        params_mean : ndarray
            P-value-weighted mean of the final round's parameters.
        params_std : ndarray
            P-value-weighted std of the final round (a search width, not a
            confidence interval; use ``confidence_set`` for intervals).
        res_arr : ndarray
            Final round rows: parameter coordinates, test statistic, p-value.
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

    :meth:`fit` ranks parameter points with ``ndtest.ksnd.ks2d2s``'s analytic
    p-value; :meth:`confidence_set` inverts the exact permutation p-value of
    the same statistic. See
    https://github.com/astro-jingtao/raddest/blob/main/docs/ks_usage.md
    for details.

    Parameters
    ----------
    xflow, yflow : FlowVI
        Fitted x and y flows.
    func_x2y : callable
        Numpy scatter function converting latent x to y.
    parser, print_mean_std : callable
        Result parser and progress printer, as in :class:`RegressorSearch`.
    func_x2y_jax : callable or None, optional
        Differentiable scatter function; required when ``backend='jax'``.
    backend : {'numpy', 'jax'}, default='numpy'
        ``'numpy'`` uses joblib workers with ``ndtest``'s Fortran kernel;
        ``'jax'`` evaluates all points and permutations in-process on device.
    gen_new_box : {'mean_std', 'quantile'} or callable, default='mean_std'
        Rule regenerating the search box after each round.
    n_eps : int, default=1
        Number of unit-normal scatter streams drawn per point on the jax
        backend (passed as ``eps`` of shape ``(n_eps, N)``).
    seed : int, numpy.random.Generator, or None, optional
        Regressor seed (:class:`RegressorBase`); None draws a fresh seed.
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
        """Joint confidence set by inverting the 2D KS permutation test over ``box``.

        Evaluates the exact permutation p-value
        ``(1 + #(D_perm >= D)) / (1 + permutations)`` at every point of the
        grid or QMC set and returns ``{theta : p(theta) > alpha}`` (not
        ``ndtest``'s uncalibrated analytic p-value). The ``lower``/``upper``
        projections are marginal intervals of the joint set; widen any axis
        marked ``censored``. See
        https://github.com/astro-jingtao/raddest/blob/main/docs/test_inversion.md
        for details.

        Parameters
        ----------
        x_obs, y_obs : array_like
            Observed ``(x, y)`` data.
        box : array_like
            Search box: one ``(low, high)`` pair per parameter.
        method : {'grid', 'qmc'}, default='grid'
            Cartesian grid or scrambled Sobol point set.
        n_grid : int, list of int, or None, optional
            ``method='grid'`` values per axis (scalar or per-parameter); None
            uses 10.
        n_points : int or None, optional
            ``method='qmc'`` point count (rounded up to a power of two); None
            uses the power of two closest to ``10 ** n_par``.
        check : {'raise', 'warn', 'skip'}, default='raise'
            How to handle count arguments belonging to the other ``method``.
        alpha : float, default=0.05
            Significance level (nominal coverage ``1 - alpha``).
        N : int, default=1000
            Synthetic sample size per parameter point (controls test power).
        permutations : int, default=200
            Permutation relabellings per point (p-value floor
            ``1 / (1 + permutations)``).
        num_process : int, default=10
            Joblib worker count on the numpy backend (ignored on jax).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            As in :meth:`fit`.

        Returns
        -------
        ConfidenceSet
            Evaluated points, statistics, p-values, membership mask, axis
            projections ``lower``/``upper``, ``censored`` flags, and ``empty``.

        Raises
        ------
        ValueError
            If ``alpha`` is outside ``(0, 1)``, ``permutations < 1``,
            ``method``/``box``/``check`` is invalid, or cross-method counts
            are passed under ``check='raise'``.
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

    Uses the same zoom-in machinery as :class:`RegressorKS` with the two-sample
    energy distance instead of 2D KS. See
    https://github.com/astro-jingtao/raddest/blob/main/docs/energy_usage.md#search-weighted-by-energy-test-p-values
    and
    https://github.com/astro-jingtao/raddest/blob/main/docs/energy_theory.md#5-the-permutation-null
    for details.

    Parameters
    ----------
    xflow, yflow : FlowVI
        Fitted x and y flows.
    func_x2y : callable
        Numpy scatter function converting latent x to y.
    parser, print_mean_std : callable
        Result parser and progress printer, as in :class:`RegressorSearch`.
    func_x2y_jax : callable or None, optional
        Differentiable scatter function; required when ``backend='jax'``.
    permutations : int, default=200
        Permutations per parameter point when ``weight='permutation'``.
    chunk_size, chunk_iter : int or None, optional
        Sub-sampling options for :func:`raddest.reg.energy.energy_test`
        (numpy backend only).
    backend : {'numpy', 'jax'}, default='numpy'
        ``'numpy'`` uses joblib workers; ``'jax'`` evaluates points in-process
        on device (ignores ``num_process``).
    gen_new_box : {'mean_std', 'quantile'} or callable, default='mean_std'
        Rule regenerating the search box after each round.
    seed : int or None, optional
        Regressor seed (:class:`RegressorBase`); None draws a fresh seed.
    scale : array_like, {'unit_variance'}, or None, optional
        Per-feature multipliers ``(2,)`` for the energy distance, or
        ``'unit_variance'`` (pooled-sample inverse std).
    weight : {'three_moment', 'permutation', 'rank_one', 'quadratic'}, default='three_moment'
        P-value source weighting the search. Closed-form laws avoid the
        ``1 / (permutations + 1)`` floor for searching; ``'permutation'`` is
        exact and required by :meth:`confidence_set`.
    batch_size : int or None, optional
        Row-slab size on the jax backend to bound distance-matrix memory
        (unavailable with ``weight='quadratic'``; ignored on numpy).
    n_eps : int, default=1
        Number of unit-normal scatter streams drawn per point on the jax
        backend (passed as ``eps`` of shape ``(n_eps, N)``).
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
        """Joint confidence set by inverting the energy permutation test over ``box``.

        Evaluates the one-tailed permutation p-value (requires
        ``weight='permutation'`` at construction) at every point of the grid or
        QMC set and returns ``{theta : p(theta) > alpha}``. The
        ``lower``/``upper`` projections are marginal intervals of the joint
        set; widen any axis marked ``censored``. See
        https://github.com/astro-jingtao/raddest/blob/main/docs/test_inversion.md
        for details.

        Parameters
        ----------
        x_obs, y_obs : array_like
            Observed ``(x, y)`` data.
        box : array_like
            Search box: one ``(low, high)`` pair per parameter.
        method : {'grid', 'qmc'}, default='grid'
            Cartesian grid or scrambled Sobol point set.
        n_grid : int, list of int, or None, optional
            ``method='grid'`` values per axis (scalar or per-parameter); None
            uses 10.
        n_points : int or None, optional
            ``method='qmc'`` point count (rounded up to a power of two); None
            uses the power of two closest to ``10 ** n_par``.
        check : {'raise', 'warn', 'skip'}, default='raise'
            How to handle count arguments belonging to the other ``method``.
        alpha : float, default=0.05
            Significance level (nominal coverage ``1 - alpha``).
        N : int, default=1000
            Synthetic sample size per parameter point (controls test power).
        num_process : int, default=10
            Joblib worker count on the numpy backend (ignored on jax).
        x_range, x_err_range, y_range, y_err_range : tuple of (float, float) or None, optional
            As in :meth:`fit`.

        Returns
        -------
        ConfidenceSet
            Evaluated points, statistics, p-values, membership mask, axis
            projections ``lower``/``upper``, ``censored`` flags, and ``empty``.

        Raises
        ------
        ValueError
            If ``alpha`` is outside ``(0, 1)``, ``weight != 'permutation'``,
            ``method``/``box``/``check`` is invalid, or cross-method counts
            are passed under ``check='raise'``.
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
