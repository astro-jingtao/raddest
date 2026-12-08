"""Parameter-space search machinery: weighted result summaries, parallel or
batched evaluation of a parameter grid or of a quasi-random point set, the
zoom-in iteration that regenerates the search region from the weighted fit,
the region generators, and the (k, b, sig)-family result parser/printer
helpers plugged into the ``parser``/``print_mean_std`` slots.

Two searches share this module and nothing else. :func:`grid_search` takes a
grid, one axis of values per parameter, and evaluates its cartesian product.
:func:`qmc_search` takes a box, one ``(low, high)`` pair per parameter, and
evaluates a scrambled Sobol point set of it. :func:`zoom_in_search` runs
whichever is named by ``method`` round after round on the box a generator
returns.
"""

from __future__ import annotations

import itertools
from typing import Callable
import warnings

from joblib import Parallel, delayed
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import qmc
from statsmodels.stats.weightstats import DescrStatsW

from raddest.tools import ensure_power_of_two, nearest_power_of_two

SEARCH_METHODS = ("grid", "qmc")
CHECK_MODES = ("skip", "warn", "raise")
DEFAULT_N_GRID = 10
DEFAULT_REFINE_FACTOR = 2


def get_weighted_res(
    xs: ArrayLike,
    w: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted per-parameter mean and std."""
    _mean = []
    _std = []
    for x in xs:
        w_x = DescrStatsW(x, weights=w)
        _mean.append(w_x.mean)
        _std.append(w_x.std)
    return np.array(_mean), np.array(_std)


def parser_anylinear(
    res: list[tuple],
    iargs: list[tuple],
) -> np.ndarray:
    """Stack search results as (n_points, 5): params columns then (stat, p)."""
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
        params_arr = np.asarray(iargs, dtype=float)
        return list(map(tuple, batch_func(params_arr)))
    with warnings.catch_warnings():
        # loky starts a worker with fork and exec: the child runs a fresh
        # interpreter, so the warning jax raises from os.fork (a forked
        # process cannot carry jax's threads) does not describe these workers.
        warnings.filterwarnings("ignore", message="os.fork.* was called", category=RuntimeWarning)
        return Parallel(n_jobs=num_process)(
            delayed(func)(*args, **({} if s is None else {"seed": s}))
            for args, s in zip(iargs, point_seeds)
        )


def _as_array(values: ArrayLike) -> np.ndarray | None:
    """``values`` as a float array; None when numpy cannot build one (a
    ragged nested sequence)."""
    try:
        return np.asarray(values, dtype=float)
    except ValueError:
        return None


def _as_grid(grid: list) -> list[np.ndarray]:
    """The axes of a grid search: one 1-D array of values per parameter."""
    grid = [_as_array(axis) for axis in grid]
    for i, axis in enumerate(grid):
        if axis is None or axis.ndim != 1 or axis.size < 1:
            shape = "a ragged sequence" if axis is None else f"an array of shape {axis.shape}"
            raise ValueError(f"axis {i} of the grid must be a 1-D array of values, not {shape}")
    return grid


def _as_box(box: ArrayLike) -> np.ndarray:
    """The box of a point-set search: an ``(n_par, 2)`` array of ``(low,
    high)`` bounds, each finite with ``low < high``."""
    box = _as_array(box)
    if box is None or box.ndim != 2 or box.shape[1] != 2:
        shape = "a ragged sequence" if box is None else f"an array of shape {box.shape}"
        raise ValueError(f"the box must hold one (low, high) pair per parameter, not {shape}")
    if not np.all(np.isfinite(box)) or not np.all(box[:, 0] < box[:, 1]):
        raise ValueError("every (low, high) pair of the box must be finite, with low < high")
    return box


def grid_search(
    func: Callable,
    grid: list,
    parser: Callable,
    num_process: int = 10,
    batch_func: Callable | None = None,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Evaluate ``func`` on the cartesian product of ``grid``: one 1-D array
    of values per parameter.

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
    grid = _as_grid(grid)
    iargs = list(itertools.product(*grid))
    res = _evaluate_points(func, iargs, child_seeds(seed, len(iargs)), num_process, batch_func)
    return parser(res, iargs)


def _sobol_points(box: np.ndarray, n_points: int, seed: int | None) -> np.ndarray:
    """``n_points`` scrambled Sobol points of the ``(n_par, 2)`` box, as an
    ``(n_points, n_par)`` array. ``seed`` fixes the scramble."""
    unit = qmc.Sobol(d=len(box), scramble=True, seed=seed).random(n_points)
    return qmc.scale(unit, box[:, 0], box[:, 1])


def qmc_search(
    func: Callable,
    box: ArrayLike,
    parser: Callable,
    num_process: int = 10,
    batch_func: Callable | None = None,
    *,
    n_points: int,
    seed: int | None = None,
) -> np.ndarray:
    """Evaluate ``func`` at ``n_points`` quasi-random parameter points of the
    ``box``: the counterpart of :func:`grid_search` for a search that has no
    grid.

    ``box`` holds one ``(low, high)`` pair per parameter. The points are a
    scrambled Sobol set of the box; ``n_points`` is rounded up to a power of
    two with a printed notice (:func:`raddest.tools.ensure_power_of_two`), the count at which each
    parameter takes ``n_points`` distinct, evenly spread values while the
    points cover the joint box uniformly — a grid with that many values on
    every axis would need ``n_points ** n_par`` evaluations.

    ``batch_func``, ``num_process``, ``parser`` and ``seed`` are as in
    :func:`grid_search`, the point set taking the place of the cartesian
    product; ``seed`` fixes the scramble and, on the per-point backend, gives
    every point its own child seed.
    """
    box = _as_box(box)
    n_points = ensure_power_of_two(n_points, name="n_points")
    scramble_seed, *point_seeds = child_seeds(seed, 1 + n_points)
    points = _sobol_points(box, n_points, scramble_seed)
    iargs = [tuple(p) for p in points]
    res = _evaluate_points(func, iargs, point_seeds, num_process, batch_func)
    return parser(res, iargs)


def _validate_grid_counts(n: int | list, n_par: int) -> list[int]:
    """Grid counts per parameter: one int broadcast to ``n_par``, or a
    length-``n_par`` sequence, each at least 1."""
    if isinstance(n, (int, np.integer)):
        counts = [n] * n_par
    else:
        counts = list(n)
        if len(counts) != n_par:
            raise ValueError(f"expected one grid count per parameter ({n_par}), got {len(counts)}")
    if any(isinstance(c, bool) or int(c) < 1 for c in counts):
        raise ValueError(f"grid counts must be at least 1, got {counts}")
    return [int(c) for c in counts]


def box_to_grid(box: ArrayLike, n: int | list) -> list[np.ndarray]:
    """The axes of the grid laid on a ``box``: ``n`` equally spaced values
    from low to high on each axis (one count, or one per parameter)."""
    box = _as_box(box)
    counts = _validate_grid_counts(n, len(box))
    return [np.linspace(low, high, n_i) for (low, high), n_i in zip(box, counts)]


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
    search's weights), or by less than ``atol + rtol * |mean|`` where that is
    larger, in every parameter. A NaN center (no weight at all) never
    settles."""
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(mean_old)):
        return False
    floor = atol + rtol * np.abs(mean)
    return bool(np.all(np.abs(mean - mean_old) < np.maximum(sigma * se, floor)))


def _check_method_args(
    method: str,
    unused: tuple[tuple[str, object], ...],
    *,
    check: str,
) -> None:
    """Check arguments that belong to the other search method under ``check``
    (``'raise'``, ``'warn'``, or ``'skip'``)."""
    if check not in CHECK_MODES:
        raise ValueError(f"check must be one of {CHECK_MODES}, not {check!r}")
    mismatched = [name for name, val in unused if val is not None]
    if not mismatched or check == "skip":
        return
    message = f"method={method!r} does not use {', '.join(mismatched)}"
    if check == "raise":
        raise ValueError(message)
    warnings.warn(message, UserWarning, stacklevel=3)


def _grid_round_search(
    func: Callable,
    box: np.ndarray,
    n: list[int],
    parser: Callable,
    *,
    num_process: int = 10,
    batch_func: Callable | None = None,
    seed: int | None = None,
) -> np.ndarray:
    return grid_search(
        func, box_to_grid(box, n), parser, num_process=num_process, batch_func=batch_func, seed=seed
    )


def _qmc_round_search(
    func: Callable,
    box: np.ndarray,
    n: int,
    parser: Callable,
    *,
    num_process: int = 10,
    batch_func: Callable | None = None,
    seed: int | None = None,
) -> np.ndarray:
    return qmc_search(
        func, box, parser, num_process=num_process, batch_func=batch_func, n_points=n, seed=seed
    )


def _grid_cell_widths(box: np.ndarray, n: list[int]) -> np.ndarray:
    """Grid spacing along each axis of ``box`` with ``n`` values per axis
    (0 on a single-point axis)."""
    return np.array([(high - low) / (k - 1) if k > 1 else 0.0 for (low, high), k in zip(box, n)])


def _qmc_cell_widths(box: np.ndarray, n: int) -> np.ndarray:
    """Width of one equal bin along each axis of ``box`` for ``n`` Sobol
    points."""
    return np.array([(high - low) / n for low, high in box])


def _grid_edge_margin(box: np.ndarray, n: list[int]) -> np.ndarray:
    """A grid places points on the exact box bounds, so the edge margin is 0."""
    return np.zeros(len(box))


def normalize_search(
    method: str,
    *,
    n_par: int,
    n_grid_init: int | list | None = None,
    n_grid: int | list | None = None,
    n_grid_refine: int | list | None = None,
    n_points_init: int | None = None,
    n_points: int | None = None,
    n_points_refine: int | None = None,
    check: str = "raise",
) -> tuple[Callable, Callable, list[int] | int, list[int] | int, list[int] | int]:
    """Validate ``method`` and the six count arguments once at entry, cross-
    checking mismatched arguments under ``check``, and return the unified
    ``(search, cell_widths, n_init, n, n_refine)`` for method-agnostic rounds.

    After this call every round takes ``(box, n)`` and never branches on
    ``method`` again: ``search(func, box, n, parser, ...)`` evaluates one round
    and ``cell_widths(box, n)`` returns its per-axis cell width.
    """
    if method == "grid":
        _check_method_args(
            method,
            (
                ("n_points_init", n_points_init),
                ("n_points", n_points),
                ("n_points_refine", n_points_refine),
            ),
            check=check,
        )
        n = _validate_grid_counts(DEFAULT_N_GRID if n_grid is None else n_grid, n_par)
        n_init = n if n_grid_init is None else _validate_grid_counts(n_grid_init, n_par)
        n_refine = (
            [DEFAULT_REFINE_FACTOR * k for k in n]
            if n_grid_refine is None
            else _validate_grid_counts(n_grid_refine, n_par)
        )
        return _grid_round_search, _grid_cell_widths, n_init, n, n_refine
    if method == "qmc":
        _check_method_args(
            method,
            (
                ("n_grid_init", n_grid_init),
                ("n_grid", n_grid),
                ("n_grid_refine", n_grid_refine),
            ),
            check=check,
        )
        n = (
            nearest_power_of_two(DEFAULT_N_GRID**n_par)
            if n_points is None
            else ensure_power_of_two(n_points, name="n_points")
        )
        n_init = (
            n if n_points_init is None else ensure_power_of_two(n_points_init, name="n_points_init")
        )
        n_refine = (
            n * (DEFAULT_REFINE_FACTOR**n_par)
            if n_points_refine is None
            else ensure_power_of_two(n_points_refine, name="n_points_refine")
        )
        return _qmc_round_search, _qmc_cell_widths, n_init, n, n_refine
    raise ValueError(f"method must be one of {SEARCH_METHODS}, not {method!r}")


def normalize_single_search(
    method: str,
    *,
    n_par: int,
    n_grid: int | list | None = None,
    n_points: int | None = None,
    check: str = "raise",
) -> tuple[Callable, Callable, list[int] | int]:
    """Single-round counterpart of :func:`normalize_search` (for
    ``confidence_set``): returns ``(search, edge_margin, n)`` where
    ``edge_margin(box, n)`` gives the per-axis censoring margin (0 on a grid,
    one Sobol bin on a point set)."""
    search, cell_widths, _, n, _ = normalize_search(
        method, n_par=n_par, n_grid=n_grid, n_points=n_points, check=check
    )
    edge_margin = _grid_edge_margin if method == "grid" else cell_widths
    return search, edge_margin, n


def _next_box(
    res_arr: np.ndarray,
    gen_new_box: Callable,
    *,
    n_par: int,
    w_index: int,
    d_cell: np.ndarray,
) -> np.ndarray:
    """The next round's box read off the last round's results and cell width."""
    return _as_box(gen_new_box(res_arr, n_par=n_par, w_index=w_index, d_cell=d_cell))


def _moved_within(
    res_arr: np.ndarray,
    w_index: int,
    mean: np.ndarray,
    mean_old: np.ndarray,
    std: np.ndarray,
    *,
    sigma: float,
    rtol: float,
    atol: float,
) -> bool:
    """Whether the weighted center of ``res_arr`` moved within ``sigma``
    standard errors of ``mean_old`` (:func:`_settled`), the standard error
    being ``std / sqrt(n_eff)`` under the weights of column ``w_index``."""
    w = res_arr[:, w_index]
    n_eff = np.sum(w) ** 2 / np.sum(w**2) if np.any(w) else np.nan
    return _settled(mean, mean_old, std / np.sqrt(n_eff), sigma=sigma, rtol=rtol, atol=atol)


def _run_zoom_in_search(
    func: Callable,
    box: np.ndarray,
    w_index: int,
    parser: Callable,
    gen_new_box: Callable,
    *,
    search: Callable,
    cell_widths: Callable,
    n_init: list[int] | int,
    n: list[int] | int,
    n_refine: list[int] | int,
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
    refine: bool = False,
    gen_new_box_refine: Callable | None = None,
    refine_seed: int | None = None,
) -> np.ndarray:
    """Method-agnostic zoom-in loop operating solely on ``(box, n)``."""
    n_par = len(box)
    round_seeds = child_seeds(seed, 1 + max_i)
    if refine_seed is None:
        refine_seed = child_seeds(seed, 1)[0]

    n_curr = n_init
    res_arr = search(
        func,
        box,
        n_curr,
        parser,
        num_process=num_process,
        batch_func=batch_func,
        seed=round_seeds[0],
    )
    res_mean, res_std = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])
    if verbose:
        print_mean_std(res_mean, res_std)

    settled_rounds = 0
    settled = False

    for i in range(max_i):
        d_cell = cell_widths(box, n_curr)
        box = _next_box(res_arr, gen_new_box, n_par=n_par, w_index=w_index, d_cell=d_cell)
        n_curr = n
        res_arr = search(
            func,
            box,
            n_curr,
            parser,
            num_process=num_process,
            batch_func=batch_func,
            seed=round_seeds[i + 1],
        )
        res_mean_new, res_std_new = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])
        if verbose:
            print_mean_std(res_mean_new, res_std_new)

        if early_stop and _moved_within(
            res_arr,
            w_index,
            res_mean_new,
            res_mean,
            res_std_new,
            sigma=stop_sigma,
            rtol=rtol,
            atol=atol,
        ):
            settled_rounds += 1
            if settled_rounds >= stop_patience:
                settled = True
                break
        else:
            settled_rounds = 0
        res_mean, res_std = res_mean_new, res_std_new
    else:
        if verbose:
            print("max iteration reached")

    if settled and verbose:
        print(f"settled: the center moved within {stop_sigma} se for {stop_patience} rounds")

    if refine:
        d_cell = cell_widths(box, n_curr)
        box = _next_box(
            res_arr,
            gen_new_box_refine or gen_new_box,
            n_par=n_par,
            w_index=w_index,
            d_cell=d_cell,
        )
        res_arr = search(
            func,
            box,
            n_refine,
            parser,
            num_process=num_process,
            batch_func=batch_func,
            seed=refine_seed,
        )

    return res_arr


def zoom_in_search(
    func: Callable,
    box: ArrayLike,
    w_index: int,
    parser: Callable,
    gen_new_box: Callable,
    *,
    method: str,
    print_mean_std: Callable,
    n_grid_init: int | list | None = None,
    n_grid: int | list | None = None,
    n_grid_refine: int | list | None = None,
    n_points_init: int | None = None,
    n_points: int | None = None,
    n_points_refine: int | None = None,
    check: str = "raise",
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
    refine: bool = False,
    gen_new_box_refine: Callable | None = None,
    refine_seed: int | None = None,
) -> np.ndarray:
    """Iterate a parameter search with the region regenerated from the
    weighted fit, stopping when the zoom has settled or after ``max_i``
    rounds.

    ``box`` is always one ``(low, high)`` pair per parameter, regardless of
    ``method``. ``method`` names the search explicitly: ``'grid'`` lays a
    cartesian grid on each round's box (``n_grid`` in each zoom round, default
    10; ``n_grid_init`` defaults to ``n_grid``; ``n_grid_refine`` defaults to
    ``2 * n_grid``), and ``'qmc'`` evaluates a scrambled Sobol point set of
    each round's box (``n_points`` defaults to the power of two closest to
    ``10 ** n_par``; ``n_points_init`` defaults to ``n_points``;
    ``n_points_refine`` defaults to ``2 ** n_par * n_points``, which equals
    the power of two closest to ``20 ** n_par`` at default ``n_points``; each
    explicit count rounded up to a power of two). Passing count
    arguments that belong to the other method is handled by ``check``:
    ``'raise'`` (default), ``'warn'``, or ``'skip'``.

    After every round ``gen_new_box(res_arr, n_par=..., w_index=...,
    d_cell=...)`` returns the next region as a box, whatever the method —
    ``d_cell`` is the width of one cell of the round just evaluated, per axis,
    which lets a generator floor its box at a resolution it knows. With
    ``refine`` the loop ends with one more search on the box that
    ``gen_new_box_refine`` (by default ``gen_new_box``) reads off the last
    round. ``seed`` gives each round its own child seed for the per-point
    draws and the scramble; ``refine_seed`` is the refinement round's seed
    (None: a child of ``seed``, like any round).

    Settled (:func:`_settled`): for ``stop_patience`` consecutive rounds, the
    weighted center of every parameter moved by less than ``stop_sigma`` times
    its standard error under the weights — the weighted std over the square
    root of the effective number of points, ``(sum w)^2 / sum w^2`` — or by
    less than ``atol + rtol * |center|`` where that is larger. Every round
    draws fresh synthetic noise, so the center wanders round to round at that
    scale even when the region has stopped moving; a plain relative tolerance
    on the center does not fire at that noise, and a relative tolerance is
    meaningless for a parameter whose center sits near zero. ``early_stop=False``
    always runs the ``max_i`` rounds.
    """
    box = _as_box(box)
    search, cell_widths, n_init, n, n_refine = normalize_search(
        method,
        n_par=len(box),
        n_grid_init=n_grid_init,
        n_grid=n_grid,
        n_grid_refine=n_grid_refine,
        n_points_init=n_points_init,
        n_points=n_points,
        n_points_refine=n_points_refine,
        check=check,
    )
    return _run_zoom_in_search(
        func,
        box,
        w_index,
        parser,
        gen_new_box,
        search=search,
        cell_widths=cell_widths,
        n_init=n_init,
        n=n,
        n_refine=n_refine,
        print_mean_std=print_mean_std,
        num_process=num_process,
        max_i=max_i,
        rtol=rtol,
        atol=atol,
        verbose=verbose,
        batch_func=batch_func,
        seed=seed,
        early_stop=early_stop,
        stop_sigma=stop_sigma,
        stop_patience=stop_patience,
        refine=refine,
        gen_new_box_refine=gen_new_box_refine,
        refine_seed=refine_seed,
    )


def _per_parameter(value: int | float | list, n_par: int) -> list:
    """A scalar option broadcast to per-parameter; a list as it is."""
    return [value] * n_par if isinstance(value, (int, float)) else list(value)


def _range_par(range_par: list | None, n_par: int) -> list:
    if range_par is None:
        range_par = [[-np.inf, np.inf] for _ in range(n_par)]
    return range_par


def clip_box(
    low: float,
    high: float,
    _range: tuple[float, float],
) -> tuple[float, float]:
    """A box's ``(low, high)`` clipped to ``_range``. An empty box — the
    center lies outside ``_range`` by more than the half-width — is an error
    rather than a reversed axis."""
    low, high = max(_range[0], low), min(_range[1], high)
    if low > high:
        raise ValueError(
            f"the regenerated box [{low}, {high}] is empty: its center lies outside the "
            f"allowed range {_range} by more than its half-width"
        )
    return low, high


def _half_width_floor(
    n_cell: int | float | list,
    d_cell: np.ndarray,
    d_par_min: float | list,
    n_par: int,
) -> np.ndarray:
    """The resolution-relative floor of a box's half-width per parameter:
    ``n_cell`` cells of the current round plus ``d_par_min``. The cell term
    keeps the next box spanning at least ``n_cell`` cells on each side of the
    center however narrow the weighted std has become — weights collapsed
    onto one point (std zero) regenerate a box that still contains the
    optimum, at most one cell away — and shrinks with the zoom, where an
    absolute floor alone either pins the box or, set to zero, locks the zoom
    on the collapsed point."""
    n_cell = np.asarray(_per_parameter(n_cell, n_par), dtype=float)
    d_par_min = np.asarray(_per_parameter(d_par_min, n_par), dtype=float)
    return n_cell * np.asarray(d_cell, dtype=float) + d_par_min


def gen_new_box_mean_std(
    res_arr: np.ndarray,
    *,
    n_par: int,
    w_index: int,
    d_cell: ArrayLike,
    n_sigma: int | float | list = 2,
    n_cell: int | float | list = 1,
    d_par_min: float | list = 1e-3,
    range_par: list | None = None,
) -> list[tuple[float, float]]:
    """The next box per parameter: the weighted mean +/- n_sigma*std, the
    half-width at least ``n_cell`` cells of the current round plus
    d_par_min (:func:`_half_width_floor`), clipped to range_par; ``d_cell``
    is the width of one cell of the current round per parameter (what
    :func:`zoom_in_search` passes); scalars broadcast to per-parameter lists."""
    res_mean, res_std = get_weighted_res(res_arr[:, :n_par].T, res_arr[:, w_index])
    n_sigma = np.asarray(_per_parameter(n_sigma, n_par), dtype=float)
    floor = _half_width_floor(n_cell, d_cell, d_par_min, n_par)
    range_par = _range_par(range_par, n_par)

    new_box = []
    for i in range(n_par):
        d_this_par = max(floor[i], n_sigma[i] * res_std[i])
        new_box.append(clip_box(res_mean[i] - d_this_par, res_mean[i] + d_this_par, range_par[i]))

    return new_box


def gen_new_box_quantile(
    res_arr: np.ndarray,
    *,
    n_par: int,
    w_index: int,
    d_cell: ArrayLike,
    q_low: float | list = 0.16,
    q_up: float | list = 0.84,
    n_cell: int | float | list = 1,
    d_par_min: float | list = 1e-3,
    range_par: list | None = None,
) -> list[tuple[float, float]]:
    """The next box per parameter around the weighted median, spanning the
    [q_low, q_up] weighted quantiles, each side at least ``n_cell`` cells of
    the current round plus d_par_min (:func:`_half_width_floor`), clipped to
    range_par; ``d_cell`` as in :func:`gen_new_box_mean_std`; scalars
    broadcast to per-parameter lists."""
    q_low = _per_parameter(q_low, n_par)
    q_up = _per_parameter(q_up, n_par)
    floor = _half_width_floor(n_cell, d_cell, d_par_min, n_par)
    range_par = _range_par(range_par, n_par)

    new_box = []
    for i in range(n_par):
        q_low_value, med, q_up_value = quantile(
            res_arr[:, i], [q_low[i], 0.5, q_up[i]], weights=res_arr[:, w_index]
        )
        d_low = max(floor[i], med - q_low_value)
        d_up = max(floor[i], q_up_value - med)
        new_box.append(clip_box(med - d_low, med + d_up, range_par[i]))

    return new_box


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
