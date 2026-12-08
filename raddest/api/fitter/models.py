"""The concrete regressors: each model family bound to a fit strategy
(log-linear, saturated, piecewise, student-t, and linear forms).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax
from jax import jit
import jax.numpy as jnp
from jax.scipy.stats import norm, t as student_t
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import t as student_t_scipy

from raddest.api.fitter.grad import RegressorEnergyGrad
from raddest.api.fitter.ml import RegressorML
from raddest.api.fitter.search import RegressorEnergyPT, RegressorKS, _PositiveSigmaSearchMixin
from raddest.api.utils import (
    to_each_piece_params as _to_each_piece_params,
    to_each_piece_params_studentT as _to_each_piece_params_studentT,
)
from raddest.reg.constructor import (
    construct_linear_step,
    construct_linear_student_t_step,
    construct_saturated_linear_step,
    parse_piecewise_params as _parse_piecewise_params,
    piecewise_linear_step_factory,
    piecewise_linear_studentT_step_factory,
)
from raddest.reg.energy import DEFAULT_WEIGHT
from raddest.reg.func import generate_piecewise_linear, saturated_linear_smooth
from raddest.reg.func_jax import (
    generate_piecewise_linear_jax,
    linear_scatter_jax,
    loglinear_scatter_jax,
    saturated_linear_smooth_jax,
)
from raddest.reg.map import get_w_add_lognorm
from raddest.reg.mock import linear_scatter, loglinear_scatter, loglinear_scatter_student_t
from raddest.search import parser_anylinear, print_mean_std_loglinear

if TYPE_CHECKING:
    from raddest.api.flowvi import FlowVI


class LogLinearML(RegressorML):
    """Log-linear ML regressor: y = 10^(k log10 x + b + sig * eps)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        log_prior: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """p_cond: lognormal of log10 y around the log-linear prediction;
        ``seed``: the regressor's seed."""

        @jit
        def loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            return params[0] * jnp.log10(jnp.abs(x)) + params[1]

        @jit
        def lognorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (...), sig

            return:
            if (x < 0) or (y < 0) -> 0
            else -> gaussian(log10(y)|loc(x, params[:-1]), params[-1])

            notes:
            This is p(log10(y)|loc, scale), while p(y|loc, scale) = p(log10(y)|loc, scale)/y/ln(10)
            Addtional cofficients should be absorbed in weight
            """
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                norm.pdf(
                    jnp.log10(jnp.abs(y)), loc=loglinear_jax(x, params[:-1]), scale=params[-1]
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                return jnp.where(params[-1] <= 0, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=lognorm,
            step_constructor=construct_linear_step,
            get_w_add=get_w_add_lognorm,
            func_x2y=loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )


class SaturatedLogLinearML(RegressorML):
    """Saturated log-linear ML regressor (smooth exponential tails around a
    linear core in log10 space)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        width: float = 0.1,
        log_prior: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """width: sigmoid transition width of saturated_linear_smooth;
        ``seed``: the regressor's seed."""

        def saturated_loglinear_scatter(x: ArrayLike, params: ArrayLike) -> np.ndarray:
            params_loglinear = params[:-1]
            sig = params[-1]
            k, b, x0, x1, c0, c1 = params_loglinear
            log10_y_pred = saturated_linear_smooth(
                np.log10(x), k=k, b=b, x0=x0, x1=x1, c0=c0, c1=c1, width=width
            )
            return np.power(10, log10_y_pred + np.random.normal(scale=sig, size=x.shape))

        @jit
        def saturated_loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (k, b, x0, x1, c0, c1)
            """
            k, b, x0, x1, c0, c1 = params
            log10_y_pred = saturated_linear_smooth_jax(
                jnp.log10(jnp.abs(x)), k=k, b=b, x0=x0, x1=x1, c0=c0, c1=c1, width=width
            )
            return log10_y_pred

        @jit
        def lognorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                norm.pdf(
                    jnp.log10(jnp.abs(y)),
                    loc=saturated_loglinear_jax(x, params[:-1]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                k, _b, x0, x1, c0, c1, sig = params
                is_bad = (sig <= 0) | (x0 > x1) | ((c1 - c0) * k < 0)
                return jnp.where(is_bad, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=lognorm,
            step_constructor=construct_saturated_linear_step,
            get_w_add=get_w_add_lognorm,
            func_x2y=saturated_loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )


class PiecewiseLogLinearML(RegressorML):
    """Piecewise log-linear ML regressor with n_piece sigmoid-blended
    segments."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        n_piece: int,
        *,
        width: float = 0.05,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        log_prior: Callable | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """A_eq/b_eq optionally constrain updates to the hyperplane
        A_eq @ params + b_eq = 0; ``seed``: the regressor's seed."""

        self.n_piece = n_piece
        piecewise_linear = generate_piecewise_linear(n_piece)
        piecewise_linear_jax = generate_piecewise_linear_jax(n_piece)

        def piecewise_loglinear_scatter(x: ArrayLike, params: ArrayLike) -> np.ndarray:

            sig = params[-1]
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params[:-1])
            log10_y_pred = piecewise_linear(
                np.log10(x), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return np.power(10, log10_y_pred + np.random.normal(scale=sig, size=x.shape))

        @jit
        def piecewise_loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (b0, x0) + k_lst + dx_lst
            """
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params)
            log10_y_pred = piecewise_linear_jax(
                jnp.log10(jnp.abs(x)), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return log10_y_pred

        @jit
        def lognorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            # print(len(params))
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                norm.pdf(
                    jnp.log10(jnp.abs(y)),
                    loc=piecewise_loglinear_jax(x, params[:-1]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                sig = params[-1]
                _, _, _, dx_lst = self.parse_piecewise_params(params[:-1])
                is_bad = jnp.any(dx_lst <= 0) | (sig <= 0)
                return jnp.where(is_bad, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=lognorm,
            step_constructor=piecewise_linear_step_factory(n_piece, A_eq=A_eq, b_eq=b_eq),
            get_w_add=get_w_add_lognorm,
            func_x2y=piecewise_loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )

    def parse_piecewise_params(self, params: ArrayLike) -> tuple:
        """Split flat params into (b0, x0, k_lst, dx_lst)."""
        return _parse_piecewise_params(self.n_piece, params)

    def to_each_piece_params(self, params: ArrayLike) -> tuple:
        """Regroup flat params per segment."""
        return _to_each_piece_params(self.n_piece, params)


class PiecewiseLogLinearStudentTML(RegressorML):
    """Piecewise log-linear ML regressor with student-t scatter: the layout
    of `PiecewiseLogLinearML`, ``(b0, x0, k_lst, dx_lst)``, followed by the
    degrees of freedom and the scatter, ``(df, sig)``."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        n_piece: int,
        *,
        width: float = 0.05,
        A_eq: ArrayLike | None = None,
        b_eq: ArrayLike | None = None,
        log_prior: Callable | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """A_eq/b_eq optionally constrain updates to the hyperplane
        ``A_eq @ params + b_eq = 0`` over the whole parameter vector (one
        column per element, ``df`` and ``sig`` included); ``seed``: the
        regressor's seed."""
        self.n_piece = n_piece
        piecewise_linear = generate_piecewise_linear(n_piece)
        piecewise_linear_jax = generate_piecewise_linear_jax(n_piece)

        def piecewise_loglinear_scatter(
            x: ArrayLike, params: ArrayLike, rng: np.random.Generator | None = None
        ) -> np.ndarray:
            df, sig = params[-2:]
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params[:-2])
            log10_y_pred = piecewise_linear(
                np.log10(x), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            if rng is None:
                eps = student_t_scipy.rvs(df, size=x.shape)
            else:
                eps = rng.standard_t(df, size=x.shape)
            return np.power(10, log10_y_pred + sig * eps)

        @jit
        def piecewise_loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (b0, x0) + k_lst + dx_lst
            """
            b0, x0, k_lst, dx_lst = self.parse_piecewise_params(params)
            log10_y_pred = piecewise_linear_jax(
                jnp.log10(jnp.abs(x)), b0=b0, x0=x0, k_lst=k_lst, dx_lst=dx_lst, width=width
            )
            return log10_y_pred

        @jit
        def logstudent_t(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                student_t.pdf(
                    jnp.log10(jnp.abs(y)),
                    params[-2],
                    loc=piecewise_loglinear_jax(x, params[:-2]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                df, sig = params[-2:]
                _, _, _, dx_lst = self.parse_piecewise_params(params[:-2])
                is_bad = jnp.any(dx_lst <= 0) | (sig <= 0) | (df <= 0)
                return jnp.where(is_bad, -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=logstudent_t,
            step_constructor=piecewise_linear_studentT_step_factory(n_piece, A_eq=A_eq, b_eq=b_eq),
            get_w_add=get_w_add_lognorm,
            func_x2y=piecewise_loglinear_scatter,
            log_prior=log_prior,
            seed=seed,
        )

    def parse_piecewise_params(self, params: ArrayLike) -> tuple:
        """Split flat params into (b0, x0, k_lst, dx_lst)."""
        return _parse_piecewise_params(self.n_piece, params)

    def to_each_piece_params(self, params: ArrayLike) -> tuple:
        """Regroup flat params per segment (student-t layout)."""
        return _to_each_piece_params_studentT(self.n_piece, params)


class LogLinearStudentTML(RegressorML):
    """Log-linear student-t ML regressor (see arXiv:2411.02380)."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        log_prior: Callable | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """p_cond: student-t of log10 y around the log-linear prediction;
        ``seed``: the regressor's seed."""

        @jit
        def loglinear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            return params[0] * jnp.log10(jnp.abs(x)) + params[1]

        @jit
        def logstudent_t(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (...), sig

            return:
            if (x < 0) or (y < 0) -> 0
            else -> student_t(log10(y)|loc(x, params[:-1]), df=params[-2], sigma=params[-1])

            notes:
            This is p(log10(y)|loc, scale), while p(y|loc, scale) = p(log10(y)|loc, scale)/y/ln(10)
            Addtional cofficients should be absorbed in weight
            """
            return jnp.where(
                (x < 0) | (y < 0),
                0,
                student_t.pdf(
                    jnp.log10(jnp.abs(y)),
                    params[-2],
                    loc=loglinear_jax(x, params[:-2]),
                    scale=params[-1],
                ),
            )

        if log_prior is None:

            def log_prior(params: jax.Array) -> jax.Array:
                return jnp.where((params[-1] <= 0) | (params[-2] <= 0), -jnp.inf, 0)

        super().__init__(
            xflow,
            yflow,
            p_cond=logstudent_t,
            step_constructor=construct_linear_student_t_step,
            get_w_add=get_w_add_lognorm,  # same as lognorm
            func_x2y=loglinear_scatter_student_t,
            log_prior=log_prior,
            seed=seed,
        )


class LinearML(RegressorML):
    """Linear ML regressor: y = k x + b + sig * eps."""

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, *, seed: int | np.random.Generator | None = None
    ) -> None:
        """p_cond: gaussian of y around the linear prediction; ``seed``: the
        regressor's seed."""

        @jit
        def linear_jax(x: jax.Array, params: jax.Array) -> jax.Array:
            return params[0] * x + params[1]

        @jit
        def linearnorm(x: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            """
            params: (...), sig

            return:
            gaussian(y|loc(x, params[:-1]), params[-1])

            notes:
            No addtinonal cofficients needed
            """
            return norm.pdf(y, loc=linear_jax(x, params[:-1]), scale=params[-1])

        super().__init__(
            xflow,
            yflow,
            p_cond=linearnorm,
            step_constructor=construct_linear_step,
            get_w_add=None,
            func_x2y=linear_scatter,
            seed=seed,
        )


class LogLinearKS(_PositiveSigmaSearchMixin, RegressorKS):
    """Log-linear regressor fitted by KS parameter search."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        gen_new_box: str | Callable = "mean_std",
        *,
        backend: str = "numpy",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """KS parameter search on the (k, b, sig) log-linear family (``backend``
        as in `RegressorKS`); ``seed``: the regressor's seed."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=loglinear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            func_x2y_jax=loglinear_scatter_jax,
            backend=backend,
            gen_new_box=gen_new_box,
            seed=seed,
        )


class LinearKS(_PositiveSigmaSearchMixin, RegressorKS):
    """Linear regressor fitted by KS parameter search."""

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        gen_new_box: str | Callable = "mean_std",
        *,
        backend: str = "numpy",
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """KS parameter search on the (k, b, sig) linear family (``backend`` as in
        `RegressorKS`); ``seed``: the regressor's seed."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=linear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            func_x2y_jax=linear_scatter_jax,
            backend=backend,
            gen_new_box=gen_new_box,
            seed=seed,
        )


class LogLinearEnergyPT(_PositiveSigmaSearchMixin, RegressorEnergyPT):
    """Log-linear regression fitted by parameter search on energy-test p-values.

    The model is y = 10^(k * log10(x) + b + sig * eps) with parameters
    (k, b, sig); the search is weighted by the p-value of the energy test —
    the closed-form law of `weight` by default, the permutation test under
    ``weight='permutation'`` (see `RegressorEnergyPT`).
    """

    def __init__(
        self,
        xflow: FlowVI,
        yflow: FlowVI,
        *,
        permutations: int = 200,
        chunk_size: int | None = None,
        chunk_iter: int | None = None,
        backend: str = "numpy",
        gen_new_box: str | Callable = "mean_std",
        seed: int | None = None,
        scale: ArrayLike | None = None,
        weight: str = DEFAULT_WEIGHT,
        batch_size: int | None = None,
    ) -> None:
        """Assembles the loglinear scatter pair with the energy strategy
        (``permutations``, ``chunk_size``/``chunk_iter``, ``backend``,
        ``gen_new_box``, ``seed``, ``scale``, ``weight`` and ``batch_size``
        as in `RegressorEnergyPT`)."""

        super().__init__(
            xflow,
            yflow,
            loglinear_scatter,
            parser=parser_anylinear,
            print_mean_std=print_mean_std_loglinear,
            func_x2y_jax=loglinear_scatter_jax,
            permutations=permutations,
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
            backend=backend,
            gen_new_box=gen_new_box,
            seed=seed,
            scale=scale,
            weight=weight,
            batch_size=batch_size,
        )


class LogLinearEnergyGrad(RegressorEnergyGrad):
    """Log-linear regression fitted by minimizing the energy distance.

    The model is y = 10^(k * log10(x) + b + sig * eps) with eps a fixed
    unit-normal draw; parameters are (k, b, sig). ``sig`` is a scatter and
    is constrained to be non-negative (`RegressorEnergyGrad.lower_bounds`),
    so the estimate never lands on the negative branch that the energy
    distance cannot tell from the positive one. ``seed`` is the regressor's
    seed, as in `RegressorEnergyGrad`.
    """

    lower_bounds = (None, None, 0.0)

    def __init__(
        self, xflow: FlowVI, yflow: FlowVI, *, seed: int | np.random.Generator | None = None
    ) -> None:
        """Assembles the loglinear scatter pair with the gradient strategy
        and the regressor's ``seed``."""

        super().__init__(
            xflow,
            yflow,
            func_x2y=loglinear_scatter,
            func_x2y_jax=loglinear_scatter_jax,
            seed=seed,
        )
