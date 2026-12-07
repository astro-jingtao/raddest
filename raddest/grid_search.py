"""Grid-search machinery: weighted result summaries, parallel or batched
evaluation of a parameter grid or of a quasi-random point set, zoom-in
iteration, new-grid generators, and the (k, b, sig)-family result
parser/printer helpers plugged into the ``parser``/``print_mean_std``
slots."""

from __future__ import annotations

from functools import partial
import itertools
from typing import Callable
import warnings

from joblib import Parallel, delayed
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import qmc
from statsmodels.stats.weightstats import DescrStatsW


def get_weighted_res(
    xs: ArrayLike,
    w: ArrayLike,
    std_min: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted per-parameter mean and std (std floored at std_min)."""
    _mean = []
    _std = []
    for x in xs:
        w_x = DescrStatsW(x, weights=w)
        _mean.append(w_x.mean)
        _std.append(max(w_x.std, std_min))
    return np.array(_mean), np.array(_std)


def parser_anylinear(
    res: list[tuple],
    iargs: list[tuple],
) -> np.ndarray:
    """Stack grid results as (n_points, 5): params columns then (stat, p)."""
    res_arr = np.zeros((len(res), 5))
    for i, (r, a) in enumerate(zip(res, iargs)):
        res_arr[i, :] = (*a, r[0], r[1])
    return res_arr


def print_mean_std_loglinear(
    _mean: ArrayLike,
    _std: ArrayLike,
) -> None:
    """Print the (k, b, sig) mean +/- std summary lines."""
    # print res with std
    print("----")
    print(f"k: {_mean[0]:.3f} +/- {_std[0]:.3f}")
    print(f"b: {_mean[1]:.3f} +/- {_std[1]:.3f}")
    print(f"sig: {_mean[2]:.3f} +/- {_std[2]:.3f}")


def child_seeds(seed: int | None, n: int) -> list[int | None]:
    """``n`` independent integer seeds derived from ``seed``; all None when
    ``seed`` is None."""
    if seed is None:
        return [None] * n
    return [int(s) for s in np.random.SeedSequence(seed).generate_state(n, dtype=np.uint64)]


def _evaluate_points(
    func: Callable,
    iargs: list[tuple],
    point_seeds: list[int | None],
    num_process: int,
    batch_func: Callable | None,
) -> list[tuple]:
    """``func`` at every parameter point of ``iargs``: through
    ``batch_func`` on the whole set at once, or — per-point backend — on
    joblib workers, each point called with its own seed of ``point_seeds``
    (as the keyword ``seed``; a None seed is not passed)."""
    if batch_func is not None:
        params_grid = np.asarray(iargs, dtype=float)
        return list(map(tuple, batch_func(params_grid)))
    with warnings.catch_warnings():
        # loky starts a worker with fork and exec: the child runs a fresh
        # interpreter, so the warning jax raises from os.fork (a forked
        # process cannot carry jax's threads) does not describe these workers.
        warnings.filterwarnings("ignore", message="os.fork.* was called", category=RuntimeWarning)
        return Parallel(n_jobs=num_process)(
            delayed(func)(*args, **({} if s is None else {"seed": s}))
            for args, s in zip(iargs, point_seeds)
        )


def grid_search(
    func: Callable,
    parmas: list,
    parser: Callable,
    num_process: int = 10,
    batch_func: Callable | None = None,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Evaluate ``func`` on the full cartesian product of ``parmas``.

    ``batch_func``, when given, replaces the per-point ``func`` calls: it
    receives the whole grid as one ``(G, n_par)`` array and returns an
    ``(G, n_out)`` array, one output row per grid point. This is the hook a
    jax backend uses to evaluate the grid inside one process (no joblib
    workers).

    ``seed`` (per-point backend only) gives every grid point its own child
    seed, passed to ``func`` as the keyword ``seed`` — the point's draws are
    then reproducible and independent of numpy's global RNG. Without a seed
    ``func`` is called as ``func(*args)``. Ignored with ``batch_func``.

    The per-point backend runs on joblib's default process backend (loky)
    unless a ``joblib.parallel_backend`` context is active. A thread backend
    is faster for a KS grid and slower for an energy grid when each thread
    gets the BLAS budget loky gives its workers; `docs/energy_usage.md` has the
    measured trade-off.
    """
    iargs = list(itertools.product(*parmas))
    res = _evaluate_points(func, iargs, child_seeds(seed, len(iargs)), num_process, batch_func)
    return parser(res, iargs)


def _sobol_points(ranges: list, n_points: int, seed: int | None) -> np.ndarray:
    """``n_points`` scrambled Sobol points of the box whose per-parameter
    bounds are the first and last value of each element of ``ranges``, as an
    ``(n_points, n_par)`` array. ``seed`` fixes the scramble."""
    low = np.array([r[0] for r in ranges], dtype=float)
    high = np.array([r[-1] for r in ranges], dtype=float)
    with warnings.catch_warnings():
        # scipy asks for a power of two for the balance properties of the
        # sequence; the low-discrepancy coverage holds at any count, which is
        # all a search asks of the point set.
        warnings.simplefilter("ignore", UserWarning)
        unit = qmc.Sobol(d=len(ranges), scramble=True, seed=seed).random(n_points)
    return qmc.scale(unit, low, high)


def qmc_search(
    func: Callable,
    ranges: list,
    parser: Callable,
    num_process: int = 10,
    batch_func: Callable | None = None,
    *,
    n_points: int,
    seed: int | None = None,
) -> np.ndarray:
    """Evaluate ``func`` at ``n_points`` quasi-random parameter points: the
    counterpart of :func:`grid_search` for a search that has no grid.

    ``ranges`` has one element per parameter and its first and last value
    bound the box — a ``(low, high)`` pair, or a grid axis as
    :func:`zoom_in_grid` passes its rounds. The points are a scrambled Sobol
    set. At a power of two every axis of the unit box is cut into
    ``n_points`` equal bins that hold exactly one point each, so each
    parameter is scanned as finely as the point count allows while the joint
    box stays uniformly covered; a grid with that per-axis resolution costs
    ``n_points ** n_par`` evaluations. Any other count is still a
    low-discrepancy set.

    ``batch_func``, ``num_process`` and ``parser`` are as in
    :func:`grid_search`, the point set taking the place of the cartesian
    product. ``seed`` fixes the scramble and, on the per-point backend, gives
    every point its own child seed; without one the scramble is fresh and
    ``func`` is called without a ``seed``.
    """
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, not {n_points}")
    scramble_seed, *point_seeds = child_seeds(seed, 1 + n_points)
    points = _sobol_points(ranges, n_points, scramble_seed)
    iargs = [tuple(p) for p in points]
    res = _evaluate_points(func, iargs, point_seeds, num_process, batch_func)
    return parser(res, iargs)


def _set_search(n_points: int | None) -> Callable:
    """The evaluation of one parameter set for :func:`zoom_in_grid` and the
    regressors' refinement: :func:`grid_search`, or :func:`qmc_search` with
    ``n_points`` points. None is the grid."""
    if n_points is None:
        return grid_search
    return partial(qmc_search, n_points=n_points)


def _settled(
    mean: np.ndarray,
    mean_old: np.ndarray,
    se: np.ndarray,
    *,
    sigma: float,
    rtol: float,
    atol: float,
) -> bool:
    """Whether the weighted center moved by less than ``sigma`` standard
    errors (the Kish standard error ``se`` of the weighted mean under the
    grid's weights), or by less than ``atol + rtol * |mean|`` where that is
    larger, in every parameter. A NaN center (no weight at all) never
    settles."""
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(mean_old)):
        return False
    floor = atol + rtol * np.abs(mean)
    return bool(np.all(np.abs(mean - mean_old) < np.maximum(sigma * se, floor)))


def zoom_in_grid(
    func: Callable,
    params: list,
    w_index: int,
    parser: Callable,
    gen_new_grid: Callable,
    *,
    print_mean_std: Callable,
    num_process: int = 10,
    max_i: int = 10,
    rtol: float = 1e-3,
    atol: float = 1e-3,
    verbose: bool = False,
    batch_func: Callable | None = None,
    seed: int | None = None,
    early_stop: bool = True,
    stop_sigma: float = 2.0,
    stop_patience: int = 2,
    n_points: int | None = None,
) -> np.ndarray:
    """Iterate grid_search with grids regenerated from the weighted fit,
    stopping when the zoom has settled or after max_i rounds. ``seed`` gives
    each round its own child seed for the per-point draws (see
    :func:`grid_search`).

    ``n_points`` replaces every round's grid by ``n_points`` quasi-random
    points of the box spanned by the round's axes (:func:`qmc_search`): the
    first and last value of each axis of ``params`` and of every grid
    ``gen_new_grid`` returns bound the box, and the ``n`` of ``gen_new_grid``
    is unused. None is the grid.

    Settled (:func:`_settled`): for ``stop_patience`` consecutive rounds, the
    weighted center of every parameter moved by less than ``stop_sigma`` times
    its standard error under the grid's weights — the weighted std over the
    square root of the effective number of grid points, ``(sum w)^2 / sum
    w^2`` — or by less than ``atol + rtol * |center|`` where that is larger.
    Every round draws fresh synthetic noise, so the center wanders round to
    round at that scale even when the grid has stopped moving; a plain
    relative tolerance on the center does not fire at that noise, and a
    relative tolerance is meaningless for a parameter whose center sits near
    zero. ``early_stop=False`` always runs the ``max_i`` rounds."""
    n_par = len(params)
    round_seeds = child_seeds(seed, 1 + max_i)
    search = _set_search(n_points)
    res_arr = search(
        func, params, parser, num_process=num_process, batch_func=batch_func, seed=round_seeds[0]
    )
    res_mean, res_std = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])

    if verbose:
        print_mean_std(res_mean, res_std)

    settled_rounds = 0

    for i in range(max_i):
        params = gen_new_grid(res_arr, n_par=n_par, w_index=w_index)
        res_arr = search(
            func,
            params,
            parser,
            num_process=num_process,
            batch_func=batch_func,
            seed=round_seeds[i + 1],
        )
        res_mean_new, res_std_new = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])
        if verbose:
            print_mean_std(res_mean_new, res_std_new)

        if early_stop:
            w = res_arr[:, w_index]
            n_eff = np.sum(w) ** 2 / np.sum(w**2) if np.any(w) else np.nan
            se = res_std_new / np.sqrt(n_eff)
            if _settled(res_mean_new, res_mean, se, sigma=stop_sigma, rtol=rtol, atol=atol):
                settled_rounds += 1
                if settled_rounds >= stop_patience:
                    if verbose:
                        print(
                            f"settled: the center moved within {stop_sigma} se for "
                            f"{stop_patience} rounds"
                        )
                    return res_arr
            else:
                settled_rounds = 0
        res_mean = res_mean_new
        res_std = res_std_new

    if verbose:
        print("max iteration reached")

    return res_arr


def gen_grid(
    cen: float,
    d_low: float,
    d_up: float,
    n: int,
    _range: tuple[float, float],
) -> np.ndarray:
    """n points from cen-d_low to cen+d_up, clipped to _range."""
    return np.linspace(max(_range[0], cen - d_low), min(_range[1], cen + d_up), n)


def gen_new_grid_mean_std(
    res_arr: np.ndarray,
    *,
    n_par: int,
    w_index: int,
    n: int | float | list = 10,
    n_sigma: int | float | list = 2,
    d_par_min: float | list = 0.2,
    range_par: list | None = None,
) -> list:
    """New grid per parameter: weighted mean +/- n_sigma*std (min d_par_min),
    clipped to range_par; scalars broadcast to per-parameter lists."""
    res_mean, res_std = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])

    # if n, n_sigma, d_par_min are integers/floats, we convert them to lists of integers
    if isinstance(n, (int, float)):
        n = [n] * n_par
    if isinstance(n_sigma, (int, float)):
        n_sigma = [n_sigma] * n_par
    if isinstance(d_par_min, (int, float)):
        d_par_min = [d_par_min] * n_par

    if range_par is None:
        range_par = [[-np.inf, np.inf] for _ in range(n_par)]

    new_list = []

    for i in range(n_par):
        d_this_par = max(d_par_min[i], n_sigma[i] * res_std[i])
        new_list.append(gen_grid(res_mean[i], d_this_par, d_this_par, n[i], range_par[i]))

    return new_list


def gen_new_grid_quantile(
    res_arr: np.ndarray,
    *,
    n_par: int,
    w_index: int,
    n: int | float | list = 10,
    q_low: float | list = 0.16,
    q_up: float | list = 0.84,
    d_par_min: float | list = 0.2,
    range_par: list | None = None,
) -> list:
    """New grid per parameter around the weighted median, spanning the
    [q_low, q_up] weighted quantiles (min half-width d_par_min), clipped to
    range_par; scalars broadcast to per-parameter lists."""
    # if n, n_sigma, d_par_min are integers/floats, we convert them to lists of integers
    if isinstance(n, (int, float)):
        n = [n] * n_par
    if isinstance(q_low, (int, float)):
        q_low = [q_low] * n_par
    if isinstance(q_up, (int, float)):
        q_up = [q_up] * n_par
    if isinstance(d_par_min, (int, float)):
        d_par_min = [d_par_min] * n_par

    if range_par is None:
        range_par = [[-np.inf, np.inf] for _ in range(n_par)]

    new_list = []

    for i in range(n_par):
        q_low_value, med, q_up_value = quantile(
            res_arr[:, i], [q_low[i], 0.5, q_up[i]], weights=res_arr[:, w_index]
        )
        d_low = max(d_par_min[i], med - q_low_value)
        d_up = max(d_par_min[i], q_up_value - med)

        new_list.append(gen_grid(med, d_low, d_up, n[i], range_par[i]))

    return new_list


def flag_bad(x: ArrayLike) -> np.ndarray:
    """
    It returns True if the input is NaN or Inf, and False otherwise

    :param x: the input data
    :return: A boolean array of the same shape as x, where True indicates that the corresponding element
    of x is NaN or +/-inf.
    """
    return np.isnan(x) | np.isinf(x)


def quantile(
    x: ArrayLike,
    q: ArrayLike,
    weights: ArrayLike | None = None,
    N_min: int = 2,
) -> list | np.ndarray:
    """
    Compute sample quantiles with support for weighted samples.

    Note
    ----
    When ``weights`` is ``None``, this method simply calls numpy's percentile
    function with the values of ``q`` multiplied by 100.

    Parameters
    ----------
    x : array_like[nsamples,]
       The samples.

    q : array_like[nquantiles,]
       The list of quantiles to compute. These should all be in the range
       ``[0, 1]``.

    weights : Optional[array_like[nsamples,]]
        An optional weight corresponding to each sample.

    N_min : int
        The minimum number of samples required in an output bin. If there are
        not enough samples, the bin will be returned as `nan`.

    Returns
    -------
    quantiles : array_like[nquantiles,]
        The sample quantiles computed at ``q``.

    Raises
    ------
    ValueError
        For invalid quantiles; ``q`` not in ``[0, 1]`` or dimension mismatch
        between ``x`` and ``weights``.

    """
    x = np.asarray(x)

    x_bad = flag_bad(x)
    x = x[~x_bad]

    x = np.atleast_1d(x)
    q = np.atleast_1d(q)

    if x.size < N_min:
        return np.nan + np.zeros(q.shape)

    if np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError("Quantiles must be between 0 and 1")

    # There are many methods to calculate percentile
    # https://numpy.org/doc/stable/reference/generated/numpy.percentile.htm
    # TODO: The better way is to use the native weights support of np.percentil in numpy 2.0.0
    # But now we use the following method
    if weights is None:
        return np.percentile(x, list(100.0 * q))
    weights = np.atleast_1d(weights).astype(float)
    if len(x) != len(weights):
        raise ValueError("Dimension mismatch: len(weights) != len(x)")
    idx = np.argsort(x)
    sw = weights[idx]
    cdf = np.cumsum(sw)[:-1]
    cdf /= cdf[-1]
    cdf = np.append(0, cdf)
    return np.interp(q, cdf, x[idx]).tolist()
