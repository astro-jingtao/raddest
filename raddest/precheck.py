"""Sanity checks of an observed (value, error) pair before a flow fit:
the structural conditions the fit needs, and the one condition no flow can
make up for — an error column larger than the scatter of the values it is
supposed to explain."""

from __future__ import annotations

from typing import Literal, NamedTuple
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2

PRECHECK_ACTIONS = ("warn", "raise")


class PrecheckFinding(NamedTuple):
    """One finding of :func:`check_obs_err`: a ``code``, a ``severity``
    (``'error'``: the fit cannot be right with these data; ``'warning'``:
    suspicious, the fit may still be meaningful), and a ``message``."""

    code: str
    severity: str
    message: str


class VarianceBin(NamedTuple):
    """One x_err bin of the variance check: the bin's x_err range, its
    count, the std of the values in it, the root-mean-square error in it,
    and the one-sided p-value of the values' scatter being as small as it
    is when the errors alone produced it."""

    x_err_low: float
    x_err_high: float
    n: int
    std_obs: float
    rms_err: float
    p: float


class PrecheckReport(NamedTuple):
    """What :func:`check_obs_err` found: the ``findings`` (empty when the
    data pass), the per-bin table of the variance check (empty when the
    check did not run), and the global p-value of that check."""

    findings: list[PrecheckFinding]
    variance_bins: list[VarianceBin]
    variance_p_global: float | None

    def ok(self) -> bool:
        """Whether no finding was raised."""
        return not self.findings

    def summary(self) -> str:
        """The findings as text, one per line, the variance table last."""
        lines = [f"[{f.severity}] {f.code}: {f.message}" for f in self.findings]
        if self.variance_bins:
            lines.append("  x_err bin            n   std(x_obs)   rms(x_err)   p(one-sided)")
            lines.extend(
                f"  [{b.x_err_low:9.4g}, {b.x_err_high:9.4g}]  {b.n:6d}"
                f"  {b.std_obs:11.4g}  {b.rms_err:11.4g}  {b.p:12.3g}"
                for b in self.variance_bins
            )
            if self.variance_p_global is not None:
                lines.append(f"  global p (sum over bins): {self.variance_p_global:.3g}")
        return "\n".join(lines)


def _variance_bins(x_obs: np.ndarray, x_err: np.ndarray, n_bins: int) -> list[VarianceBin]:
    """Equal-count bins in x_err (merged where ties leave a bin empty), each
    with its one-sided chi-square p-value. In a bin the values' variance
    satisfies ``Var(x_obs) = Var(x) + E[x_err^2]`` when the errors are right,
    so ``Var(x_obs) < E[x_err^2]`` is impossible; the conservative null
    ``Var(x) = 0`` makes ``(n - 1) Var(x_obs) / mean(x_err^2)`` a chi-square
    of ``n - 1`` degrees of freedom, and the p-value is its lower tail."""
    edges = np.unique(np.quantile(x_err, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 3:
        edges = np.array([x_err.min(), np.inf])
    idx = np.clip(np.searchsorted(edges[1:-1], x_err, side="right"), 0, edges.size - 2)
    # The per-bin moments are segment sums over the points sorted by bin, so
    # the cost stays linear in the point count however many bins there are.
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    counts = np.bincount(idx, minlength=edges.size - 1)
    kept = np.flatnonzero(counts >= 2)
    if kept.size == 0:
        return []
    in_kept = counts[idx] >= 2
    x_kept = x_obs[order][in_kept]
    err_kept = x_err[order][in_kept]
    n = counts[kept]
    starts = np.concatenate(([0], np.cumsum(n)[:-1]))
    mean = np.add.reduceat(x_kept, starts) / n
    dev = x_kept - np.repeat(mean, n)
    var_obs = np.add.reduceat(dev**2, starts) / (n - 1)
    mean_err_sq = np.add.reduceat(err_kept**2, starts) / n
    usable = np.isfinite(var_obs) & (mean_err_sq > 0)
    stat = (n[usable] - 1) * var_obs[usable] / mean_err_sq[usable]
    p = chi2.cdf(stat, n[usable] - 1)
    return [
        VarianceBin(
            float(edges[b]),
            float(edges[b + 1]),
            int(n_b),
            float(np.sqrt(v)),
            float(np.sqrt(e)),
            float(p_b),
        )
        for b, n_b, v, e, p_b in zip(
            kept[usable], n[usable], var_obs[usable], mean_err_sq[usable], p
        )
    ]


def _variance_check(
    x_obs: np.ndarray, x_err: np.ndarray, n_bins: int | None, alpha: float
) -> PrecheckReport:
    """The variance check on the usable points (see :func:`check_obs_err`)."""
    if x_obs.size < 2:
        return PrecheckReport([], [], None)
    if n_bins is None:
        n_bins = max(1, x_obs.size // 50)
    bins = _variance_bins(x_obs, x_err, max(1, n_bins))
    if not bins:
        return PrecheckReport([], [], None)
    stat_global = sum((b.n - 1) * (b.std_obs / b.rms_err) ** 2 for b in bins)
    df_global = sum(b.n - 1 for b in bins)
    p_global = float(chi2.cdf(stat_global, df_global))
    findings: list[PrecheckFinding] = []
    flagged = [b for b in bins if b.p < alpha / len(bins)]
    if flagged:
        ranges = ", ".join(f"[{b.x_err_low:.4g}, {b.x_err_high:.4g}]" for b in flagged)
        worst = min(flagged, key=lambda b: b.p)
        findings.append(
            PrecheckFinding(
                "variance_too_small",
                "error",
                f"in {len(flagged)} of {len(bins)} x_err bins the scatter of x_obs is "
                f"smaller than the errors alone produce (flagged x_err ranges: {ranges}; "
                f"worst std {worst.std_obs:.4g} against rms error {worst.rms_err:.4g}, "
                f"p = {worst.p:.2g}): Var(x_obs | x_err) >= E[x_err^2] cannot be "
                "violated with correct errors — they are overestimated there, or the "
                "columns are not what they say; no fitted flow can pass its "
                "goodness-of-fit test on such data",
            )
        )
    elif p_global < alpha:
        findings.append(
            PrecheckFinding(
                "variance_too_small",
                "warning",
                f"no single x_err bin fails, but the values' scatter relative to the "
                f"errors is small across the bins (global p = {p_global:.2g}): the "
                "errors are mildly overestimated, or the values barely vary within "
                "error bins",
            )
        )
    return PrecheckReport(findings, bins, p_global)


def _range_findings(
    name: str, arr: np.ndarray, lo: float | None, hi: float | None
) -> list[PrecheckFinding]:
    """Points of ``arr`` outside ``[lo, hi]`` (either bound optional)."""
    below = int(np.sum(arr < lo)) if lo is not None else 0
    above = int(np.sum(arr > hi)) if hi is not None else 0
    if not (below or above):
        return []
    return [
        PrecheckFinding(
            "out_of_range",
            "warning",
            f"{below + above} {name} points outside the declared range "
            f"[{lo}, {hi}]: the flow is defined inside it",
        )
    ]


def _structural_check(
    x_obs: np.ndarray,
    x_err: np.ndarray,
    *,
    x_min: float | None,
    x_max: float | None,
    x_err_min: float | None,
    x_err_max: float | None,
    min_points: int,
) -> tuple[list[PrecheckFinding], np.ndarray, np.ndarray]:
    """The structural checks; returns the findings and the usable points
    (finite, with a positive error)."""
    findings: list[PrecheckFinding] = []
    finite = np.isfinite(x_obs) & np.isfinite(x_err)
    n_bad = x_obs.size - int(finite.sum())
    if n_bad:
        findings.append(
            PrecheckFinding("non_finite", "error", f"{n_bad} non-finite values or errors")
        )
    n_nonpos = int(np.sum(x_err[finite] <= 0))
    if n_nonpos:
        findings.append(
            PrecheckFinding(
                "non_positive_error", "error", f"{n_nonpos} errors are zero or negative"
            )
        )
    usable = finite & (x_err > 0)
    x_obs_g, x_err_g = x_obs[usable], x_err[usable]
    n = x_obs_g.size
    if n < min_points:
        findings.append(
            PrecheckFinding(
                "too_few_points",
                "warning",
                f"{n} usable points, fewer than {min_points}: a flow fit on this few is rough",
            )
        )
    if n and np.unique(x_err_g).size < 2:
        findings.append(
            PrecheckFinding(
                "degenerate_error",
                "warning",
                "every error is the same value: the (x, x_err) distribution has a "
                "degenerate error axis, which the flow cannot model",
            )
        )
    findings += _range_findings("x_obs", x_obs_g, x_min, x_max)
    findings += _range_findings("x_err", x_err_g, x_err_min, x_err_max)
    if n >= 2:
        n_dup = n - np.unique(np.stack([x_obs_g, x_err_g], axis=1), axis=0).shape[0]
        if n_dup > max(10, 0.05 * n):
            findings.append(
                PrecheckFinding(
                    "duplicates",
                    "warning",
                    f"{n_dup} exact duplicate (value, error) rows ({100 * n_dup / n:.1f}%): "
                    "the flow assumes a continuous distribution",
                )
            )
    return findings, x_obs_g, x_err_g


def check_obs_err(
    x_obs: ArrayLike,
    x_err: ArrayLike,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
    x_err_min: float | None = None,
    x_err_max: float | None = None,
    n_bins: int | None = None,
    alpha: float = 0.01,
    min_points: int = 50,
) -> PrecheckReport:
    """Check an observed ``(x_obs, x_err)`` pair before fitting a flow.

    Runs structural checks (finite values, positive non-degenerate errors, at
    least ``min_points`` points, declared ranges, duplicate rows) and tests
    the variance condition ``Var(x_obs | x_err) >= E[x_err^2 | x_err]`` across
    equal-count ``x_err`` bins using one-sided chi-square tests under the
    conservative null ``Var(x | bin) = 0`` (flagging bins at ``alpha / n_bins``
    and the global sum at ``alpha``). See
    https://github.com/astro-jingtao/raddest/blob/main/docs/usage.md#the-flows
    for details.

    Parameters
    ----------
    x_obs, x_err : array_like
        Observed values and measurement errors.
    x_min, x_max, x_err_min, x_err_max : float or None, optional
        Declared bounds; points outside are flagged (None skips a bound).
    n_bins : int or None, optional
        Equal-count ``x_err`` bins for the variance test; None uses
        ``max(1, n // 50)``.
    alpha : float, default=0.01
        Global significance level (per-bin threshold is ``alpha / n_bins``).
    min_points : int, default=50
        Minimum usable sample size before flagging a warning.

    Returns
    -------
    PrecheckReport
        Findings (``ok()`` is True when none), per-bin table, and global p-value.
    """
    x_obs_arr, x_err_arr = np.asarray(x_obs, dtype=float), np.asarray(x_err, dtype=float)
    if x_obs_arr.ndim != 1 or x_err_arr.ndim != 1 or x_obs_arr.shape != x_err_arr.shape:
        raise ValueError(
            f"x_obs and x_err must be 1-D arrays of equal length, not "
            f"{np.shape(x_obs)} and {np.shape(x_err)}"
        )
    findings, x_obs_g, x_err_g = _structural_check(
        x_obs_arr,
        x_err_arr,
        x_min=x_min,
        x_max=x_max,
        x_err_min=x_err_min,
        x_err_max=x_err_max,
        min_points=min_points,
    )
    variance = _variance_check(x_obs_g, x_err_g, n_bins, alpha)
    return PrecheckReport(
        findings + variance.findings, variance.variance_bins, variance.variance_p_global
    )


def run_precheck(
    x_obs: ArrayLike,
    x_err: ArrayLike,
    *,
    action: Literal["warn", "raise"],
    **kwargs: object,
) -> PrecheckReport:
    """Run :func:`check_obs_err` and apply ``action`` to its findings:
    ``'warn'`` emits the summary as a UserWarning, ``'raise'`` raises it as
    ValueError; a passing report does nothing. Returns the report."""

    if action not in PRECHECK_ACTIONS:
        raise ValueError(f"precheck_action must be one of {PRECHECK_ACTIONS}, not {action!r}")
    report = check_obs_err(x_obs, x_err, **kwargs)
    if not report.ok():
        text = "FlowVI.fit precheck:\n" + report.summary()
        if action == "raise":
            raise ValueError(text)
        warnings.warn(text, UserWarning, stacklevel=3)
    return report
