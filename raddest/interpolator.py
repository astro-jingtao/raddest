"""Monotone cubic (PCHIP) interpolation as a transform and its inverse: a
piecewise polynomial built from ``(x, y)`` data or from a flat parameter
vector. Its inverse starts from the cubic Hermite interpolant of the inverse
function — exact at the knots, with the reciprocal knot slopes — and is
refined on the forward polynomial, so ``inverse_transform`` undoes
``transform`` to roundoff.
"""

from __future__ import annotations

from interpax import PchipInterpolator as _PchipInterpolator, PPoly as _PPoly
import jax
import numpy as np
from numpy.typing import ArrayLike

_COEFFICIENTS_PER_PIECE = 4


def _is_increasing_on_pieces(c: np.ndarray, x: np.ndarray) -> bool:
    """Whether the cubic PPoly ``(c, x)`` increases on every piece: its
    derivative — a quadratic per piece — is positive at both ends of the
    piece and at its vertex when the vertex lies inside the piece."""
    h = np.diff(x)
    c1, c2, c3 = c[-2], c[-3], c[-4]
    at_end = c1 + 2 * c2 * h + 3 * c3 * h**2
    vertex = np.where(c3 != 0, -c2 / (3 * np.where(c3 != 0, c3, 1.0)), -1.0)
    inside = (vertex > 0) & (vertex < h)
    at_vertex = c1 + 2 * c2 * vertex + 3 * c3 * vertex**2
    return bool(np.all(c1 > 0) and np.all(at_end > 0) and np.all(at_vertex[inside] > 0))


def get_inverse_coefficients_breakpoints(
    coefficients: ArrayLike, breakpoints: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of a strictly monotone cubic PPoly as a cubic PPoly.

    The inverse breakpoints are the forward polynomial's values at its own
    breakpoints. The exact inverse of a cubic is not a polynomial, so each
    inverse piece is the cubic Hermite interpolant of the inverse function
    over that piece: the knot values are the forward breakpoints and the knot
    slopes the reciprocals of the forward knot slopes. The forward PCHIP is
    C^1 and strictly monotone, so its inverse is C^1 too, and the Hermite
    interpolant matches it to fourth order in the piece width.

    Parameters
    ----------
    coefficients : array_like, shape (4, m)
        The PPoly coefficients of the forward polynomial, scipy's order: the
        highest power first, per piece.
    breakpoints : array_like, shape (m + 1,)
        The forward breakpoints, increasing.

    Returns
    -------
    inv_coefficients : ndarray, shape (4, m)
    inv_breakpoints : ndarray, shape (m + 1,)
        The PPoly of the inverse, on increasing breakpoints whatever the
        forward's direction.

    Raises
    ------
    ValueError
        The shapes do not fit a PPoly, the breakpoints are not increasing, or
        the polynomial is not strictly monotone.
    """
    c = np.asarray(coefficients, dtype=float)
    x = np.asarray(breakpoints, dtype=float)
    if (
        c.ndim != 2
        or c.shape[0] != _COEFFICIENTS_PER_PIECE
        or x.ndim != 1
        or x.size != c.shape[1] + 1
        or not np.all(np.diff(x) > 0)
    ):
        raise ValueError(
            f"coefficients of shape {c.shape} and breakpoints of shape {x.shape} are not a "
            "cubic PPoly: (4, m) on (m + 1,) increasing breakpoints expected"
        )
    forward = _PPoly(c=c, x=x)
    y = np.asarray(forward(x), dtype=float)
    slope = np.asarray(forward.derivative()(x), dtype=float)
    if _is_increasing_on_pieces(c, x):
        pass
    elif _is_increasing_on_pieces(-c, x):
        # a decreasing polynomial: its inverse is read on reversed knots
        y, x, slope = y[::-1], x[::-1], slope[::-1]
    else:
        raise ValueError("the polynomial is not strictly monotone: it has no inverse")
    inv_slope = 1.0 / slope
    h = np.diff(y)
    secant = np.diff(x) / h
    hermite = np.stack(
        [
            (-2.0 * secant + inv_slope[:-1] + inv_slope[1:]) / h**2,
            (3.0 * secant - 2.0 * inv_slope[:-1] - inv_slope[1:]) / h,
            inv_slope[:-1],
            x[:-1],
        ]
    )
    return hermite, y


class MyPchipInterpolator:
    """PCHIP transform with its inverse: ``transform`` evaluates the monotone
    cubic through the knots, ``inverse_transform`` its inverse
    (:func:`get_inverse_coefficients_breakpoints`), ``diff`` its derivative.

    Parameters
    ----------
    coefficients : array_like or None
        The PPoly coefficients of the forward polynomial, shape ``(4, m)`` in
        scipy's order (the highest power first, per piece).
    breakpoints : array_like or None
        The forward breakpoints, shape ``(m + 1,)``, increasing.
    """

    def __init__(
        self,
        coefficients: ArrayLike | None = None,
        breakpoints: ArrayLike | None = None,
        n_refine: int = 2,
    ) -> None:
        """Store the PPoly pieces, derive the inverse's Hermite start, and
        set the number of Newton refinements of ``inverse_transform``."""
        self.n_refine = n_refine
        self.coefficients = coefficients
        self.breakpoints = breakpoints
        self.inv_coefficients, self.inv_breakpoints = get_inverse_coefficients_breakpoints(
            coefficients, breakpoints
        )

    @classmethod
    def from_data(cls, x: ArrayLike, y: ArrayLike) -> MyPchipInterpolator:
        """Build from (x, y) samples via interpax's PchipInterpolator."""
        ppoly = _PchipInterpolator(x, y)
        return cls(
            coefficients=np.asarray(ppoly.c, dtype=float),
            breakpoints=np.asarray(ppoly.x, dtype=float),
        )

    @classmethod
    def from_params(cls, params: ArrayLike) -> MyPchipInterpolator:
        """Build from a flat parameter vector: the ``4 m`` coefficients of
        the ``m`` pieces (scipy's order within each piece), then the
        ``m + 1`` breakpoints — ``(4 m) + (m + 1)`` numbers."""
        params = np.asarray(params, dtype=float).ravel()
        n_pieces, remainder = divmod(params.size - 1, _COEFFICIENTS_PER_PIECE + 1)
        if n_pieces < 1 or remainder:
            raise ValueError(
                "params must hold 4 coefficients per piece followed by one more "
                f"breakpoint than pieces: {params.size} numbers fit no such layout"
            )
        split = _COEFFICIENTS_PER_PIECE * n_pieces
        coefficients = params[:split].reshape(n_pieces, _COEFFICIENTS_PER_PIECE).T
        return cls(coefficients=coefficients, breakpoints=params[split:])

    def transform(self, x: ArrayLike) -> jax.Array:
        """Evaluate the PPoly forward transform at x."""
        return _PPoly(c=self.coefficients, x=self.breakpoints)(x)

    def inverse_transform(self, y: ArrayLike) -> jax.Array:
        """Evaluate the inverse transform at y: the Hermite interpolant of
        the inverse (accurate to fourth order in the piece width), refined
        by ``n_refine`` Newton steps on the forward polynomial — two reach
        roundoff where the Hermite start errs by a few per mille."""
        forward = _PPoly(c=self.coefficients, x=self.breakpoints)
        forward_prime = forward.derivative()
        x = _PPoly(c=self.inv_coefficients, x=self.inv_breakpoints)(y)
        for _ in range(self.n_refine):
            x = x - (forward(x) - y) / forward_prime(x)
        return x

    def diff(self, x: ArrayLike) -> jax.Array:
        """Evaluate the derivative of the PPoly at x."""
        return _PPoly(c=self.coefficients, x=self.breakpoints).derivative()(x)
