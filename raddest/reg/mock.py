"""Mock-sample generation for the (k, b, sig) model families, shared by all
regressor strategies: the scatter noise families and the conditional
generators built from them, and the full mock-observation draws from a pair
of axis flows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import jax
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import t as student_t

from raddest.reg.constructor import construct_generator_cond
from raddest.tools import spawn_rngs
from raddest.transfer import NegLogPlus, Transfer
from raddest.x_xerr import gen_xobs_trans

if TYPE_CHECKING:
    from pzflow import Flow


def gen_xy_obs_prepare(
    flowx: Flow,
    flowy: Flow,
    *,
    x_range: tuple[float, float],
    x_err_range: tuple[float, float],
    y_range: tuple[float, float],
    y_err_range: tuple[float, float],
    n: int = 1000,
    x_transfer: Transfer | None = None,
    x_transfer_params: ArrayLike | None = None,
    y_transfer: Transfer | None = None,
    y_transfer_params: ArrayLike | None = None,
    return_numpy: bool = False,
    on_short: Literal["truncate", "raise"] = "truncate",
    seed: int | np.random.Generator | None = None,
) -> tuple[
    jax.Array | np.ndarray,
    jax.Array | np.ndarray,
    jax.Array | np.ndarray,
    jax.Array | np.ndarray,
    jax.Array | np.ndarray,
]:
    """Draw the x sample and the y KDTree tables from the two flows.

    Returns (x_gen, x_err_gen, x_obs_gen, y_gen_kdt, y_err_gen_kdt), as numpy
    arrays when return_numpy is set. ``on_short`` is forwarded to both
    :func:`raddest.x_xerr.gen_xobs_trans` draws; ``seed`` seeds both draws
    through two independent child generators (None draws fresh randomness).
    """
    rng_x, rng_y = spawn_rngs(seed, 2)
    x_min, x_max = x_range
    x_err_min, x_err_max = x_err_range

    x_gen, x_err_gen, x_obs_gen = gen_xobs_trans(
        flowx,
        n,
        x_min=x_min,
        x_max=x_max,
        x_err_min=x_err_min,
        x_err_max=x_err_max,
        transfer=x_transfer,
        transfer_params=x_transfer_params,
        on_short=on_short,
        seed=rng_x,
    )

    y_min, y_max = y_range
    y_err_min, y_err_max = y_err_range

    y_gen_kdt, y_err_gen_kdt, _ = gen_xobs_trans(
        flowy,
        n,
        x_min=y_min,
        x_max=y_max,
        x_err_min=y_err_min,
        x_err_max=y_err_max,
        transfer=y_transfer,
        transfer_params=y_transfer_params,
        on_short=on_short,
        seed=rng_y,
    )

    if return_numpy:
        x_gen = np.array(x_gen)
        x_obs_gen = np.array(x_obs_gen)
        y_gen_kdt = np.array(y_gen_kdt)
        y_err_gen_kdt = np.array(y_err_gen_kdt)

    return x_gen, x_err_gen, x_obs_gen, y_gen_kdt, y_err_gen_kdt


def _scatter_noise(
    x: ArrayLike, rng: np.random.Generator | None, eps: ArrayLike | None
) -> np.ndarray:
    """The unit noise of a scatter draw: ``eps`` when given (one draw per
    point, the shape of ``x``), else a fresh normal draw from ``rng``, or from
    numpy's global RNG without one."""
    if eps is not None:
        return np.asarray(eps, dtype=float).reshape(np.shape(x))
    if rng is not None:
        return rng.standard_normal(np.shape(x))
    return np.random.normal(size=np.shape(x))


def loglinear_scatter(
    x: ArrayLike,
    params: ArrayLike,
    rng: np.random.Generator | None = None,
    *,
    eps: ArrayLike | None = None,
) -> np.ndarray:
    """Draw y ~ 10^(k log10 x + b + N(0, sig)) for params = (k, b, sig).

    The noise is ``eps`` when given (a unit-normal draw per point, e.g. a QMC
    set), else drawn from ``rng`` when given, else from numpy's global RNG.
    """
    k, b, sig = params
    return np.power(10, k * np.log10(x) + b + sig * _scatter_noise(x, rng, eps))


loglinear_generator_cond = construct_generator_cond(loglinear_scatter)


def linear_scatter(
    x: ArrayLike,
    params: ArrayLike,
    rng: np.random.Generator | None = None,
    *,
    eps: ArrayLike | None = None,
) -> np.ndarray:
    """Draw y ~ k x + b + N(0, sig) for params = (k, b, sig); ``rng`` and
    ``eps`` as in :func:`loglinear_scatter`."""
    k, b, sig = params
    return k * x + b + sig * _scatter_noise(x, rng, eps)


linear_generator_cond = construct_generator_cond(linear_scatter)


def loglinear_scatter_student_t(
    x: ArrayLike,
    params: ArrayLike,
    rng: np.random.Generator | None = None,
    *,
    eps: ArrayLike | None = None,
) -> np.ndarray:
    """Draw y ~ 10^(k log10 x + b + sig * t_df) for params = (k, b, df, sig).

    The noise is a standard t draw of ``df`` degrees of freedom: ``eps`` when
    given, else drawn from ``rng`` when given, else from scipy's global RNG.
    """
    k, b, df, sig = params
    if eps is not None:
        eps = np.asarray(eps, dtype=float).reshape(np.shape(x))
    elif rng is not None:
        eps = rng.standard_t(df, size=np.shape(x))
    else:
        eps = student_t.rvs(df, size=np.shape(x))
    return np.power(10, k * np.log10(x) + b + sig * eps)


loglinear_generator_cond_student_t = construct_generator_cond(loglinear_scatter_student_t)


def loglinear_x2y(
    x: ArrayLike,
    x_obs: ArrayLike,
    y_kdt: ArrayLike,
    y_err_kdt: ArrayLike,
    *,
    k: float,
    b: float,
    sig: float,
    rng: np.random.Generator | None = None,
    return_more: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Push x through the loglinear conditional generator.

    Returns (x_obs, y_obs_pred), or with return_more also the matched errors
    and noise-free prediction: (x_obs, y_obs_pred, y_err_pred, y_pred).
    ``rng`` (a Generator) seeds the scatter and the observation noise; None
    leaves them to numpy's global RNG.
    """
    y_pred, y_err_pred, y_obs_pred = loglinear_generator_cond(
        x, y_kdt, y_err_kdt, (k, b, sig), rng=rng
    )

    if return_more:
        return x_obs, y_obs_pred, y_err_pred, y_pred
    return x_obs, y_obs_pred


def gen_xy_obs_loglinear(
    flowx: Flow,
    flowy: Flow,
    *,
    x_range: tuple[float, float],
    x_err_range: tuple[float, float],
    y_range: tuple[float, float],
    y_err_range: tuple[float, float],
    k: float,
    b: float,
    sig: float,
    n: int = 1000,
    x_transfer: Transfer | None = None,
    x_transfer_params: ArrayLike | None = None,
    y_transfer: Transfer | None = None,
    y_transfer_params: ArrayLike | None = None,
    return_numpy: bool = False,
    return_more: bool = False,
    seed: int | np.random.Generator | None = None,
) -> (
    tuple[np.ndarray, np.ndarray]
    | tuple[
        np.ndarray,
        np.ndarray,
        jax.Array | np.ndarray,
        jax.Array | np.ndarray,
        jax.Array | np.ndarray,
        jax.Array | np.ndarray,
    ]
):
    """Full mock observation draw: both axes from the flows, then the y side
    through the loglinear conditional generator with (k, b, sig). ``seed``
    seeds the flow draws and the scatter noise through two independent child
    generators; None draws fresh randomness."""

    rng_design, rng_scatter = spawn_rngs(seed, 2)
    x_gen, x_err_gen, x_obs_gen, y_gen_kdt, y_err_gen_kdt = gen_xy_obs_prepare(
        flowx,
        flowy,
        x_range=x_range,
        x_err_range=x_err_range,
        y_range=y_range,
        y_err_range=y_err_range,
        n=n,
        x_transfer=x_transfer,
        x_transfer_params=x_transfer_params,
        y_transfer=y_transfer,
        y_transfer_params=y_transfer_params,
        return_numpy=return_numpy,
        seed=rng_design,
    )

    if not return_more:
        return loglinear_x2y(
            x_gen, x_obs_gen, y_gen_kdt, y_err_gen_kdt, k=k, b=b, sig=sig, rng=rng_scatter
        )

    x_obs_gen, y_obs_gen, y_err_gen, y_gen = loglinear_x2y(
        x_gen,
        x_obs_gen,
        y_gen_kdt,
        y_err_gen_kdt,
        k=k,
        b=b,
        sig=sig,
        rng=rng_scatter,
        return_more=True,
    )
    return x_obs_gen, y_obs_gen, x_gen, y_gen, x_err_gen, y_err_gen


def gen_xy_obs_loglinear_neglogplus(
    flowx: Flow,
    flowy: Flow,
    *,
    x_range: tuple[float, float],
    x_err_range: tuple[float, float],
    y_range: tuple[float, float],
    y_err_range: tuple[float, float],
    k: float,
    b: float,
    sig: float,
    x_transfer_params: ArrayLike,
    y_transfer_params: ArrayLike,
    n: int = 1000,
    return_numpy: bool = False,
    seed: int | np.random.Generator | None = None,
) -> (
    tuple[np.ndarray, np.ndarray]
    | tuple[
        np.ndarray,
        np.ndarray,
        jax.Array | np.ndarray,
        jax.Array | np.ndarray,
        jax.Array | np.ndarray,
        jax.Array | np.ndarray,
    ]
):
    """gen_xy_obs_loglinear with both axis transforms fixed to NegLogPlus
    (``seed`` as there)."""
    return gen_xy_obs_loglinear(
        flowx,
        flowy,
        x_range=x_range,
        x_err_range=x_err_range,
        y_range=y_range,
        y_err_range=y_err_range,
        k=k,
        b=b,
        sig=sig,
        n=n,
        x_transfer=NegLogPlus(),
        x_transfer_params=x_transfer_params,
        y_transfer=NegLogPlus(),
        y_transfer_params=y_transfer_params,
        return_numpy=return_numpy,
        seed=seed,
    )
