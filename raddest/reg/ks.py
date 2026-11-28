"""KS comparators over the (k, b, sig) family: score a loglinear mock sample
against the observed 2D sample with the two-sample KS test."""

from __future__ import annotations

from ndtest.ksnd import ks2d2s
import numpy as np
from numpy.typing import ArrayLike

from raddest.reg.mock import loglinear_generator_cond


def get_ks_reg_loglinear(
    x_gen: ArrayLike,
    x_obs_gen: ArrayLike,
    y_kdt: ArrayLike,
    y_err_kdt: ArrayLike,
    params: ArrayLike,
    *,
    x_obs: ArrayLike,
    y_obs: ArrayLike,
    nboot: int | None = None,
    n_jobs: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """2D two-sample KS of the loglinear mock against the observed sample.
    ``rng`` (a Generator) seeds the mock's scatter and observation noise and,
    with ``nboot``, the bootstrap resamples of ``ks2d2s`` (ndtest draws them
    from the generator it is given, after the mock's draws); None leaves
    both to fresh randomness."""

    _, _, y_obs_gen = loglinear_generator_cond(x_gen, y_kdt, y_err_kdt, params, rng=rng)

    return ks2d2s(x_obs_gen, y_obs_gen, x_obs, y_obs, nboot=nboot, n_jobs=n_jobs, rng=rng)


def compare_loglinear(
    k: float,
    b: float,
    sig: float,
    *,
    x_gen: ArrayLike,
    x_obs_gen: ArrayLike,
    y_gen_kdt: ArrayLike,
    y_err_gen_kdt: ArrayLike,
    x_obs: ArrayLike,
    y_obs: ArrayLike,
    nboot: int | None = None,
    n_jobs: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """get_ks_reg_loglinear with the model triple expanded into arguments."""
    return get_ks_reg_loglinear(
        x_gen,
        x_obs_gen,
        y_gen_kdt,
        y_err_gen_kdt,
        (k, b, sig),
        x_obs=x_obs,
        y_obs=y_obs,
        nboot=nboot,
        n_jobs=n_jobs,
        rng=rng,
    )
