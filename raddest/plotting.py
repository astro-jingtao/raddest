"""Diagnostic plots: the variance condition of the precheck as a picture."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from raddest.precheck import PrecheckReport, VarianceBin, check_obs_err

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _local_linear(
    e: np.ndarray, y: np.ndarray, grid: np.ndarray, bandwidth: np.ndarray | float
) -> np.ndarray:
    """Local-linear kernel smooth of ``y`` against ``e``, evaluated on
    ``grid`` (Gaussian kernel; ``bandwidth`` per grid point, or one width)."""
    widths = np.broadcast_to(bandwidth, grid.shape)
    out = np.empty(grid.size)
    for i, (g, h) in enumerate(zip(grid, widths)):
        d = e - g
        w = np.exp(-0.5 * (d / h) ** 2)
        s0, s1, s2 = w.sum(), (w * d).sum(), (w * d * d).sum()
        t0, t1 = (w * y).sum(), (w * y * d).sum()
        det = s0 * s2 - s1 * s1
        out[i] = (s2 * t0 - s1 * t1) / det if det > 0 else t0 / s0
    return out


def _local_constant(
    e: np.ndarray, y: np.ndarray, grid: np.ndarray, bandwidth: np.ndarray | float
) -> np.ndarray:
    """Kernel-weighted mean of ``y`` around every point of ``grid`` (Gaussian
    kernel; ``bandwidth`` per grid point, or one width): an average of the
    data, so it leaves their sign range nowhere, the ends of the range
    included."""
    widths = np.broadcast_to(bandwidth, grid.shape)
    out = np.empty(grid.size)
    for i, (g, h) in enumerate(zip(grid, widths)):
        w = np.exp(-0.5 * ((e - g) / h) ** 2)
        out[i] = (w * y).sum() / w.sum()
    return out


def _nearest_bandwidth(e: np.ndarray, grid: np.ndarray, k: int) -> np.ndarray:
    """At every grid point, the distance to the ``k``-th nearest error that
    differs from the grid point: a kernel width that holds ``k`` points
    inside the window wherever the grid point lies, so the smooth neither
    starves at the range's ends nor over-smooths a dense middle. Raises when
    every error equals a grid point."""
    out = np.empty(grid.size)
    for i, g in enumerate(grid):
        far = np.abs(e - g)
        far = far[far > 0]
        if far.size == 0:
            raise ValueError(
                "the default kernel width is the distance to a nearest neighbour, which "
                "does not exist when every error is the same value; give bandwidth"
            )
        out[i] = np.partition(far, min(k, far.size) - 1)[min(k, far.size) - 1]
    return out


def _bin_center(b: VarianceBin, log_scale: bool) -> float:
    """The x_err a bin's points are plotted at: the bin's midpoint, its
    geometric mean on a log axis; the lower edge of a bin that is unbounded
    above."""
    if not np.isfinite(b.x_err_high):
        return b.x_err_low
    if log_scale:
        return float(np.sqrt(b.x_err_low * b.x_err_high))
    return (b.x_err_low + b.x_err_high) / 2


_MPL_SHORT_TO_LONG = {
    "c": "color",
    "ls": "linestyle",
    "lw": "linewidth",
    "ms": "markersize",
}


def _merge_plot_kwargs(defaults: dict, overrides: dict | None) -> dict:
    """Merge user ``ax.plot`` keyword overrides onto ``defaults``, dropping
    canonical defaults superseded by a matplotlib short alias."""
    merged = dict(defaults)
    if overrides:
        for short, long in _MPL_SHORT_TO_LONG.items():
            if short in overrides:
                merged.pop(long, None)
        merged.update(overrides)
    return merged


def plot_variance_check(
    x_obs: ArrayLike,
    x_err: ArrayLike,
    report: PrecheckReport | None = None,
    *,
    alpha: float = 0.01,
    bandwidth: float | None = None,
    log_scale: bool = False,
    n_grid: int = 200,
    ax: Axes | None = None,
    curve_kwargs: dict | None = None,
    ref_kwargs: dict | None = None,
    bin_err_kwargs: dict | None = None,
    bin_scatter_kwargs: dict | None = None,
    flagged_kwargs: dict | None = None,
    legend: bool = True,
    legend_kwargs: dict | None = None,
    xlabel: str | None = "x_err",
    ylabel: str | None = "standard deviation",
) -> Axes:
    """Plot the variance condition of :func:`raddest.precheck.check_obs_err`:
    the scatter of the values conditional on the error, against the size of
    the error.

    The curve is the conditional standard deviation of ``x_obs`` at each
    ``x_err``: the squared residuals around a local-linear conditional mean,
    averaged with a kernel. The dashed line is the error itself, the
    root-mean-square error a point with that ``x_err`` carries. The
    condition is that the curve stays above the line: below it the values
    scatter less than the observation noise alone produces, so the errors
    are overestimated there, or the columns are not what they say. The
    points are the equal-count bins of ``report`` (a fresh check when none
    is given): a bin's scatter against a bin's root-mean-square error, the
    bins the check flags at ``alpha`` in another color. The bins are the
    test; the curve has no calibration and serves to locate the ``x_err``
    range at fault by eye.

    ``bandwidth`` is the kernel width in the x_err coordinate. None takes,
    at every grid point, the distance to the ``max(50, n // 200)``-th nearest
    error, and the curve covers the range where a window holds half that
    many errors on either side; an error column with one distinct value has
    no such distance and raises. ``log_scale`` draws logarithmic axes and
    smooths in ``log10(x_err)``: the choice for an error column spanning
    decades. Non-finite values and non-positive errors are left out.

    ``curve_kwargs``, ``ref_kwargs``, ``bin_err_kwargs``, ``bin_scatter_kwargs``
    and ``flagged_kwargs`` forward keyword arguments to the corresponding
    ``ax.plot`` calls (overriding defaults such as color, marker, linestyle,
    markersize, alpha, zorder, and label). ``legend`` toggles ``ax.legend``
    and ``legend_kwargs`` forwards keywords to it (no default location is
    forced). ``xlabel`` and ``ylabel`` set axis labels when not None.
    Returns the Axes.
    """
    x_obs = np.asarray(x_obs, dtype=float)
    x_err = np.asarray(x_err, dtype=float)
    if report is None:
        report = check_obs_err(x_obs, x_err, alpha=alpha)
    usable = np.isfinite(x_obs) & np.isfinite(x_err) & (x_err > 0)
    x_obs, x_err = x_obs[usable], x_err[usable]

    t = np.log10(x_err) if log_scale else x_err
    k = min(max(50, x_err.size // 200), x_err.size)
    # the conditional mean is smoothed over the whole error range, so every
    # point gets its own detrending value
    mean_grid = np.linspace(t.min(), t.max(), n_grid)
    if bandwidth is None:
        mean = _local_linear(t, x_obs, mean_grid, _nearest_bandwidth(t, mean_grid, k))
        # the plotted curve stops where a window still holds k / 2 errors on
        # either side: beyond that the average would lean on one-sided windows
        side = k // 2
        low, high = np.partition(t, [side - 1, t.size - side])[[side - 1, t.size - side]]
        grid = np.linspace(low, high, n_grid)
        width = _nearest_bandwidth(t, grid, k)
    else:
        mean = _local_linear(t, x_obs, mean_grid, bandwidth)
        grid, width = mean_grid, bandwidth
    # The conditional variance is smoothed through the squared residuals
    # around the smoothed conditional mean, not as E[x^2] - E[x]^2: the two
    # smooths of that difference carry a curvature bias that does not cancel
    # and dwarfs a variance much smaller than the square of the mean.
    resid2 = (x_obs - np.interp(t, mean_grid, mean)) ** 2
    std = np.sqrt(_local_constant(t, resid2, grid, width))
    grid_x = 10**grid if log_scale else grid

    ax = plt.gca() if ax is None else ax
    ax.plot(
        grid_x,
        std,
        **_merge_plot_kwargs(
            {"color": "C0", "zorder": 3, "label": "std(x_obs | x_err), kernel estimate"},
            curve_kwargs,
        ),
    )
    ax.plot(
        grid_x,
        grid_x,
        **_merge_plot_kwargs(
            {"linestyle": "--", "color": "0.3", "zorder": 4, "label": "rms error"},
            ref_kwargs,
        ),
    )
    bins = report.variance_bins
    if bins:
        centers = np.array([_bin_center(b, log_scale) for b in bins])
        flagged = np.array([b.p < alpha / len(bins) for b in bins])
        scatter = np.array([b.std_obs for b in bins])
        ax.plot(
            centers,
            [b.rms_err for b in bins],
            **_merge_plot_kwargs(
                {
                    "linestyle": "none",
                    "marker": "x",
                    "color": "0.4",
                    "markersize": 4,
                    "label": "bin rms error",
                },
                bin_err_kwargs,
            ),
        )
        ax.plot(
            centers[~flagged],
            scatter[~flagged],
            **_merge_plot_kwargs(
                {
                    "linestyle": "none",
                    "marker": "o",
                    "color": "C0",
                    "alpha": 0.5,
                    "markersize": 3,
                    "label": "bin scatter",
                },
                bin_scatter_kwargs,
            ),
        )
        if flagged.any():
            ax.plot(
                centers[flagged],
                scatter[flagged],
                **_merge_plot_kwargs(
                    {
                        "linestyle": "none",
                        "marker": "o",
                        "color": "C3",
                        "markersize": 5,
                        "label": "flagged bin",
                    },
                    flagged_kwargs,
                ),
            )
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if legend:
        ax.legend(**(legend_kwargs or {}))
    return ax
