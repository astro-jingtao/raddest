"""FlowVI: a pzflow normalizing flow for the joint (x, x_err) distribution,
with an optional variable transform and the fit/sample/test interface."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pickle
import shutil
import sys
import types
from typing import Literal

import jax.numpy as jnp
import joblib
from ndtest.ksnd import ks2d2s
import numpy as np
from numpy.typing import ArrayLike
import optax
from pzflow import Flow

from raddest.precheck import run_precheck
from raddest.reg.constructor import ks2d2s_permutation
from raddest.reg.energy import energy_test
from raddest.tools import spawn_rngs
from raddest.transfer import Transfer
from raddest.x_xerr import construct_nf_fit_func, construct_x_xerr_w, gen_xobs_trans, nf_fit_general


class _NumpyCoreAliasLoader(importlib.abc.Loader):
    """Populate a temporary ``numpy._core`` alias module from ``numpy.core``."""

    def __init__(self, target_name: str) -> None:
        self.target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        target = importlib.import_module(self.target_name)
        for attr in dir(target):
            if not attr.startswith("__"):
                setattr(module, attr, getattr(target, attr))


class _NumpyCoreAliasFinder(importlib.abc.MetaPathFinder):
    """Fallback finder mapping missing ``numpy._core`` modules to ``numpy.core``."""

    def __init__(self) -> None:
        self.created: list[str] = []

    def find_spec(
        self,
        fullname: str,
        path: object,
        target: object = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "numpy._core":
            target_name = "numpy.core"
        elif fullname.startswith("numpy._core."):
            target_name = "numpy.core." + fullname[len("numpy._core.") :]
        else:
            return None
        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        is_pkg = target_spec.submodule_search_locations is not None
        self.created.append(fullname)
        spec = importlib.machinery.ModuleSpec(
            fullname, _NumpyCoreAliasLoader(target_name), is_package=is_pkg
        )
        if is_pkg:
            spec.submodule_search_locations = []
        return spec


@contextlib.contextmanager
def _numpy_core_compat() -> Iterator[None]:
    """Temporarily resolve missing ``numpy._core.*`` imports to ``numpy.core.*``
    so pickles saved under NumPy 2 load on NumPy 1.x without mutating
    ``numpy.core`` or leaving alias entries in ``sys.modules``."""
    finder = _NumpyCoreAliasFinder()
    sys.meta_path.append(finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in reversed(finder.created):
            sys.modules.pop(name, None)
            parent_name, _, child = name.rpartition(".")
            sys.modules[parent_name].__dict__.pop(child, None)


def _load_flow(flow_path: str) -> Flow:
    """Read a saved pzflow flow file in either major's format.

    pzflow >= 4 saves the ``Flow`` object itself (its state dictionary
    through ``__getstate__``) and ``Flow.from_file`` reads both that and the
    plain state dictionary of pzflow 3. pzflow 3's ``Flow(file=...)`` reads
    the dictionary only and fails on the pickled object with ``TypeError``;
    that object is then unpickled here — its instance dictionary is the state
    dictionary — and the flow is rebuilt through ``Flow(_dictionary=...)``.
    Missing ``numpy._core.*`` pickle references (from files written under
    NumPy 2 and loaded on NumPy 1.x) are aliased to ``numpy.core.*`` for the
    duration of the load.
    """
    with _numpy_core_compat():
        if hasattr(Flow, "from_file"):
            return Flow.from_file(flow_path)
        try:
            return Flow(file=flow_path)
        except TypeError:
            with open(flow_path, "rb") as handle:
                saved = pickle.load(handle)
            if not isinstance(saved, Flow):
                raise
            return Flow(_dictionary=vars(saved))


class FlowVI:
    """Normalizing flow of one axis' (x, x_err) joint distribution."""

    def __init__(
        self,
        flow: Flow | None = None,
        transfer: Transfer | None = None,
        *,
        transfer_params: ArrayLike | None = None,
        x_min: float = -jnp.inf,
        x_max: float = jnp.inf,
        x_err_min: float = -jnp.inf,
        x_err_max: float = jnp.inf,
    ) -> None:
        """Bind the flow and transform; validate transfer_params against the
        transfer's parameter count."""
        self.flow: Flow | None = flow
        self.transfer: Transfer | None = transfer

        # sourcery skip: merge-else-if-into-elif
        if self.transfer is None:  # transfer not used
            if transfer_params is not None:
                print(
                    "Warning: transfer_params provided, but transfer is None, the transfer_params will be ignored."
                )
        else:  # transfer used
            if transfer_params is None:  # transfer_params not provided
                if self.transfer.params_estimator is None:
                    raise ValueError(
                        "The transfer function does not have a parameter estimator, please provide transfer_params."
                    )
            elif (
                get_params_len(transfer_params) != self.transfer.n_params
            ):  # transfer_params has wrong length
                raise ValueError(
                    "transfer_params must have the same length as the number of parameters in the transfer function."
                )

        self.transfer_params = transfer_params

        self.x_min = x_min
        self.x_max = x_max
        self.x_err_min = x_err_min
        self.x_err_max = x_err_max

        self.fitted = False
        self.loss = None

        # compiled log-likelihood of `self.flow`, built on first use
        self._log_likelihood_fn = None
        self._log_likelihood_flow = None

    @classmethod
    def load(cls, path: str) -> FlowVI:
        """Rebuild a saved FlowVI from its folder (flow + transfer dumps).

        A folder saved under either pzflow major loads under either: the
        flow file is read through :func:`_load_flow`.
        """
        with _numpy_core_compat():
            att = joblib.load(os.path.join(path, "attribute"))
            if att["flow"]:
                att["flow"] = _load_flow(os.path.join(path, "flow"))

            if att["transfer"]:
                transfer = Transfer.load(os.path.join(path, "transfer"))
                att["transfer"] = transfer
            else:
                transfer = None

        is_fitted = att.pop("fitted")
        loss = att.pop("loss") if "loss" in att else None  # for backward compatibility
        new_cls = cls(**att)
        new_cls.fitted = is_fitted
        new_cls.loss = loss

        return new_cls

    def fit(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        *,
        optimizer: optax.GradientTransformation | None = None,
        n_pre: int = 100,
        n_train: int = 500,
        n_node: int = 21,
        int_method: str = "ghq",
        x_min: float | None = None,
        x_max: float | None = None,
        x_err_min: float | None = None,
        x_err_max: float | None = None,
        guess_method: str = "gg",
        guess_recalibrate: bool | None = None,
        guess_verbose: bool = False,
        derive_uv_bounds: bool = False,
        skip_fitting_if_init_good: bool = False,
        init_good_threshold: float = 0.05,
        init_check_N: int = 10000,
        check_per_step: int = 10,
        early_stop: bool = True,
        max_stuck: int = 5,
        stuck_frac: float = 0.05,
        re_estimate_transer_params: bool = False,
        precheck: bool = True,
        precheck_action: Literal["warn", "raise"] = "warn",
        verbose: bool = False,
        seed: int | np.random.Generator | None = None,
    ) -> None:
        """
        Fit the normalizing flow model of data and uncertainty joint distribution (x, x_err),
        by maximizing the likelihood of observed data and uncertainty joint distribution (x_obs, x_err).

        It supports optional transfer functions, automatic initialization, early stopping, and post-estimation of transfer parameters. Training is performed using a two-stage procedure consisting of a pre-training phase followed by full optimization.

        Parameters
        ----------
        x_obs : array_like
            Observed data values.
        x_err : array_like
            Measurement uncertainties associated with ``x_obs``.
        optimizer : optax.GradientTransformation, default=optax.adam(1e-3)
            Optimizer used to train the model.
        n_pre : int, default=100
            Number of pre-training steps.
        n_train : int, default=500
            Number of training steps after pre-training.
        n_node : int, default=21
            Number of nodes used in numerical integration or quadrature.
        int_method : {'ghq', 'qmc', 'inter_grid'} default='ghq'
            Integration method used during training.
        x_min : float or None, optional
            Minimum allowed x value. If None, ``self.x_min`` is used.
        x_max : float or None, optional
            Maximum allowed x value. If None, ``self.x_max`` is used.
        x_err_min : float or None, optional
            Minimum allowed x error. If None, ``self.x_err_min`` is used.
        x_err_max : float or None, optional
            Maximum allowed x error. If None, ``self.x_err_max`` is used.
        guess_method : {'gg', 'auto', 'poisson', 'SNR', 'none'}, default='gg'
            Method used to generate `x_guess` used for pre-training.
        guess_recalibrate : bool or None, optional
            Whether to recalibrate `x_guess`.
        guess_verbose : bool, default=False
            If True, print diagnostic information during generating `x_guess`.
        derive_uv_bounds : bool, default=False
            If True, derive bounds in the latent (u, v) space automatically.
        skip_fitting_if_init_good : bool, default=False
            If True, skip training when the initial pre-trained model already provides
            a sufficiently good fit.
        init_good_threshold : float, default=0.05
            Threshold used to decide whether the initial pre-trained model is good enough to skip training.
        init_check_N : int, default=10000
            Number of samples used to assess the quality of the initial pre-trained model.
        check_per_step : int, default=10
            Frequency (in training steps) at which convergence or stopping
            criteria are checked.
        early_stop : bool, default=True
            If True, enable early stopping based on training progress.
        max_stuck : int, default=5
            Maximum number of consecutive checks with insufficient improvement
            before stopping.
        stuck_frac : float, default=0.05
            Fractional improvement threshold used to detect stalled training.
        re_estimate_transer_params : bool, default=False
            If True, re-estimate the parameters of the transfer function after
            training, if a transfer function is used.
        precheck : bool, default=True
            Check the data before fitting (:func:`raddest.precheck.check_obs_err`):
            structural conditions (finite values, positive errors, enough
            points, a non-degenerate error column, the declared ranges,
            duplicate rows) and the one condition no fitted flow can make up
            for — within an x_err bin the scatter of x_obs must be at least
            the size of the errors, ``Var(x_obs | x_err) >= E[x_err^2]``,
            which the observation noise alone contributes; where it is
            violated the errors are overestimated (or mislabeled) and the
            flow will fail its goodness-of-fit test however it is trained.
        precheck_action : {'warn', 'raise'}, default='warn'
            What a finding does: ``'warn'`` emits the report as a UserWarning
            and fits anyway; ``'raise'`` raises it as ValueError.
        verbose : bool, default=False
            If True, print progress information during training.
        seed : int, numpy.random.Generator or None, optional
            Fixes every random draw of the fit: the pre-training's batching,
            the noise of a 'poisson', 'SNR', or 'auto' shrinkage guess, the
            random initialization of a flow built here, the sample of the
            initialization check (skip_fitting_if_init_good), and the QMC
            nodes (int_method='qmc'); the full training itself is a
            full-batch gradient loop with no randomness. None (default)
            draws fresh randomness, so two fits of the same data differ like
            two training runs; pass a seed for a reproducible flow.

        Returns
        -------
        None

        Notes
        -----
        After successful execution, the trained flow model is stored in
        ``self.flow``, the final loss value in ``self.loss``, and the attribute
        ``self.fitted`` is set to True.
        """
        if optimizer is None:
            # built here, not in the default argument: a default-argument
            # optax.adam(1e-3) is evaluated once at import time and its state
            # would be silently shared across fit calls
            optimizer = optax.adam(1e-3)

        if x_min is None:
            x_min = self.x_min
        if x_max is None:
            x_max = self.x_max
        if x_err_min is None:
            x_err_min = self.x_err_min
        if x_err_max is None:
            x_err_max = self.x_err_max

        if precheck:
            run_precheck(
                x_obs,
                x_err,
                action=precheck_action,
                x_min=x_min,
                x_max=x_max,
                x_err_min=x_err_min,
                x_err_max=x_err_max,
            )

        if self.transfer is not None and (
            re_estimate_transer_params or self.transfer_params is None
        ):
            # transfer used
            if self.transfer.params_estimator is None:
                raise ValueError("The transfer function does not have a parameter estimator.")
            self.transfer_params = self.transfer.params_estimator(x_obs, x_err)

        self.flow, self.loss, _ = nf_fit_general(
            x_obs,
            x_err,
            optimizer=optimizer,
            flow=self.flow,
            transfer=self.transfer,
            transfer_params=self.transfer_params,
            n_pre=n_pre,
            n_train=n_train,
            n_node=n_node,
            int_method=int_method,
            verbose=verbose,
            x_min=x_min,
            x_max=x_max,
            x_err_min=x_err_min,
            x_err_max=x_err_max,
            check_per_step=check_per_step,
            early_stop=early_stop,
            max_stuck=max_stuck,
            stuck_frac=stuck_frac,
            guess_method=guess_method,
            guess_recalibrate=guess_recalibrate,
            guess_verbose=guess_verbose,
            derive_uv_bounds=derive_uv_bounds,
            skip_fitting_if_init_good=skip_fitting_if_init_good,
            init_good_theshold=init_good_threshold,
            init_check_N=init_check_N,
            seed=seed,
        )

        self.fitted = True

    def check_fit(self) -> None:
        """Raise ValueError when the flow has not been fitted yet."""
        if not self.fitted:
            raise ValueError("Model not fitted yet.")

    def sample(
        self,
        N: int,
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        x_err_min: float | None = None,
        x_err_max: float | None = None,
        return_numpy: bool = False,
        on_short: Literal["truncate", "raise"] = "truncate",
        seed: int | np.random.Generator | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """

        return:
            x_gen: generated x values
            x_err_gen: generated x error values
            x_obs_gen: generated x observation values
        on_short:
            'truncate' (default) returns fewer than N points when fewer than N
            of the 2N drawn samples lie inside the range; 'raise' raises
            ValueError instead.
        seed:
            Seeds the flow draw and the observation noise; None draws fresh
            randomness. Default is None.
        """

        self.check_fit()

        if x_min is None:
            x_min = self.x_min
        if x_max is None:
            x_max = self.x_max
        if x_err_min is None:
            x_err_min = self.x_err_min * 0.8
        if x_err_max is None:
            x_err_max = self.x_err_max * 1.2

        return gen_xobs_trans(
            self.flow,
            N,
            x_min=x_min,
            x_max=x_max,
            x_err_min=x_err_min,
            x_err_max=x_err_max,
            transfer=self.transfer,
            transfer_params=self.transfer_params,
            return_numpy=return_numpy,
            on_short=on_short,
            seed=seed,
        )

    def log_likelihood(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        n_node: int = 21,
        qmc: bool = False,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> jnp.ndarray:
        """Weighted-flow log-likelihood of the observed pair on the
        integration grid (ghq or qmc). ``seed`` is the Sobol scramble of the
        qmc grid; None scrambles fresh (ghq is deterministic)."""

        self.check_fit()

        x_obs = jnp.asarray(x_obs)
        x_err = jnp.asarray(x_err)

        u_ext, v_ext, w = construct_x_xerr_w(
            x_obs,
            x_err,
            transfer=self.transfer,
            transfer_params=self.transfer_params,
            n_node=n_node,
            int_method="qmc" if qmc else "ghq",
            seed=seed,
        )

        # building the jitted likelihood compiles it; the compilation depends
        # on the flow object (its bijector structure and bounds) but not on
        # the data, so it is reused while the flow object stays the same
        if self._log_likelihood_fn is None or self._log_likelihood_flow is not self.flow:
            _, self._log_likelihood_fn = construct_nf_fit_func(optax.adam(1e-3), self.flow)
            self._log_likelihood_flow = self.flow

        return self._log_likelihood_fn(
            [self.flow._params[0], self.flow._params[1]], u_ext, v_ext, w
        )

    def ks_test(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        *,
        N: int = 10000,
        M: int | None = None,
        K: int = 1,
        permutations: int | None = None,
        x_min: float | None = None,
        x_max: float | None = None,
        x_err_min: float | None = None,
        x_err_max: float | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> tuple[float, float] | tuple[list[float], list[float]]:
        """
        Perform 2D-KS test.

        Parameters
        -----------
        x_obs : array_like
            Observed x values.
        x_err : array_like
            Observed x errors.
        N : int, optional
            Number of points to generate for the test. Default is 10000.
        M : int, optional
            Number of data points to select for the test. If None, M is set to the number of x_obs. Default is None.
        K : int, optional
            Number of iterations for the test. Default is 1.
        permutations : int or None, optional
            Which p-value the KS statistic is read with. None (the default)
            takes the analytic approximation of ``ndtest.ksnd.ks2d2s``; an int
            takes the exact permutation p-value of the same statistic
            (:func:`raddest.reg.constructor.ks2d2s_permutation`): the pooled
            sample relabelled ``permutations`` times,
            ``p = (1 + #(D_perm >= D)) / (1 + permutations)``, floored at
            ``1 / (1 + permutations)``, one statistic evaluation per
            relabelling. Default is None.
        x_min : float, optional
            Minimum x value for the generated data. Default is None.
        x_max : float, optional
            Maximum x value for the generated data. Default is None.
        x_err_min : float, optional
            Minimum x error value for the generated data. Default is None.
        x_err_max : float, optional
            Maximum x error value for the generated data. Default is None.
        seed : int, numpy.random.Generator or None, optional
            Seeds each iteration's generated sample, observed-subset
            selection, and relabellings; None draws fresh randomness.
            Default is None.

        Returns
        --------
        D or D_lst : float or list of float
            Single D value if K=1, otherwise list of D values.
        p or p_lst : float or list of float
            Single p value if K=1, otherwise list of p values.
        Notes
        ------
        If M is larger than the number of data points, M is set to the number of data points, and a warning is issued.
        """

        N_data = x_obs.size

        if M is None:
            M = N_data

        if N_data < M:
            print(
                "Warning: M is larger than the number of data points, M is set to the number of data points."
            )
            M = N_data

        D_lst, p_lst = [], []
        rngs = spawn_rngs(seed, K) if seed is not None else [None] * K

        for rng in rngs:
            _, x_err_gen, x_obs_gen = self.sample(
                N,
                x_min=x_min,
                x_max=x_max,
                x_err_min=x_err_min,
                x_err_max=x_err_max,
                return_numpy=True,
                seed=rng,
            )

            selected = (
                rng.choice(N_data, M, replace=False)
                if rng is not None
                else np.random.choice(N_data, M, replace=False)
            )
            if permutations is None:
                D, p = ks2d2s(x_obs[selected], x_err[selected], x_obs_gen, x_err_gen)
            else:
                D, p = ks2d2s_permutation(
                    x_obs_gen,
                    x_err_gen,
                    x_obs[selected],
                    x_err[selected],
                    permutations=permutations,
                    rng=rng,
                )

            D_lst.append(D)
            p_lst.append(p)

        return (D_lst[0], p_lst[0]) if K == 1 else (D_lst, p_lst)

    def energy_test(
        self,
        x_obs: ArrayLike,
        x_err: ArrayLike,
        *,
        N: int = 10000,
        M: int | None = None,
        K: int = 1,
        permutations: int = 200,
        two_tailed: bool = True,
        alpha: float = 0.05,
        scale: ArrayLike | None = None,
        x_min: float | None = None,
        x_max: float | None = None,
        x_err_min: float | None = None,
        x_err_max: float | None = None,
        seed: int | np.random.Generator | None = None,
    ) -> tuple[float, float, bool] | tuple[float, float] | tuple[list, list, list]:
        """Two-sample energy-distance test between the flow and the data.

        ``N`` points are drawn from the flow (as in :meth:`sample`) and
        compared with ``M`` selected data points on the ``(x_obs, x_err)``
        plane through the energy permutation test
        (:func:`raddest.reg.energy.energy_test`), ``K`` times. The energy
        distance weights the features by their spread, so in the raw units
        (``x_obs`` spanning the data range, ``x_err`` a fraction of it) the
        test looks almost only at ``x_obs``; ``scale`` rebalances the two.

        Parameters
        -----------
        x_obs : array_like
            Observed x values.
        x_err : array_like
            Observed x errors.
        N : int, optional
            Number of points to generate for the test. Default is 10000.
        M : int, optional
            Number of data points to select for the test. If None, M is set to
            the number of x_obs. Default is None.
        K : int, optional
            Number of iterations for the test. Default is 1.
        permutations : int, optional
            Number of permutations per iteration; the p-value resolution is
            ``1 / (1 + permutations)``. Default is 200.
        two_tailed : bool, optional
            Two-tailed p-value plus the overfit flag (the generated sample is
            closer to the data than random splits of the pooled sample are,
            at level ``alpha``) — the signature of a flow that reproduces the
            data it was fitted on too closely. Default is True.
        alpha : float, optional
            Lower-tail level of the overfit flag. Default is 0.05.
        scale : array_like, str or None, optional
            Per-feature multipliers ``(2,)`` of the energy distance on the
            ``(x_obs, x_err)`` plane, or ``'unit_variance'`` for ``1 / std``
            of the pooled generated-and-observed sample (both features then
            enter with unit variance, and the test stays exact because the
            pooled-sample scale is permutation-invariant; see
            `raddest.reg.energy.energy_test`). Default is None.
        x_min : float, optional
            Minimum x value for the generated data. Default is None.
        x_max : float, optional
            Maximum x value for the generated data. Default is None.
        x_err_min : float, optional
            Minimum x error value for the generated data. Default is None.
        x_err_max : float, optional
            Maximum x error value for the generated data. Default is None.
        seed : int, numpy.random.Generator or None, optional
            Seeds each iteration's generated sample, observed-subset
            selection, and permutation draws; None draws fresh randomness.
            Default is None.

        Returns
        --------
        E or E_lst : float or list of float
            Energy distance(s) between the generated and the observed sample.
        p or p_lst : float or list of float
            Permutation p-value(s); two-tailed by default.
        overfit or overfit_lst : bool or list of bool
            Only with ``two_tailed``: True when the generated sample lies in
            the lower tail of the permutation null at level ``alpha``.

        Notes
        ------
        If M is larger than the number of data points, M is set to the number
        of data points, and a warning is issued. Each iteration costs
        ``O((N + M)^2 permutations)``; reduce N or permutations for large
        samples.
        """

        N_data = x_obs.size

        if M is None:
            M = N_data

        if N_data < M:
            print(
                "Warning: M is larger than the number of data points, M is set to the number of data points."
            )
            M = N_data

        E_lst, p_lst, overfit_lst = [], [], []
        rngs = spawn_rngs(seed, K) if seed is not None else [None] * K

        for rng in rngs:
            _, x_err_gen, x_obs_gen = self.sample(
                N,
                x_min=x_min,
                x_max=x_max,
                x_err_min=x_err_min,
                x_err_max=x_err_max,
                return_numpy=True,
                seed=rng,
            )

            selected = (
                rng.choice(N_data, M, replace=False)
                if rng is not None
                else np.random.choice(N_data, M, replace=False)
            )
            gen = np.stack([x_obs_gen, x_err_gen], axis=1)
            obs = np.stack([x_obs[selected], x_err[selected]], axis=1)
            result = energy_test(
                gen,
                obs,
                permutations=permutations,
                rng=rng,
                scale=scale,
                two_tailed=two_tailed,
                alpha=alpha,
            )
            E_lst.append(result[0])
            p_lst.append(result[1])
            if two_tailed:
                overfit_lst.append(result[2])

        if K == 1:
            result = (E_lst[0], p_lst[0])
        else:
            result = (E_lst, p_lst)
        if two_tailed:
            result = (*result, overfit_lst[0] if K == 1 else overfit_lst)
        return result

    def save(self, folder: str, force: bool = False) -> None:
        """Dump the flow, transfer, and attributes into a folder; force
        overwrites a non-empty target."""

        if not os.path.exists(folder):
            os.makedirs(folder)
        else:
            if not os.path.isdir(folder):
                if not force:
                    raise RuntimeError(f"{folder} already exists, but is not a folder.")
                os.remove(folder)
                os.makedirs(folder)
            if len(os.listdir(folder)) > 0:
                if not force:
                    raise RuntimeError(f"Folder {folder} already exists, and is not empty.")

                shutil.rmtree(folder)
                os.makedirs(folder)
        # save all the attributes of the object (except the flow)
        save_dict = {
            "transfer_params": self.transfer_params,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "x_err_min": self.x_err_min,
            "x_err_max": self.x_err_max,
            "fitted": self.fitted,
            "loss": self.loss,
        }

        if self.transfer is None:
            save_dict["transfer"] = None
        else:
            save_dict["transfer"] = True
            self.transfer.save(os.path.join(folder, "transfer"))

        # save the flow separately
        if self.flow is None:
            save_dict["flow"] = None
        else:
            save_dict["flow"] = True
            self.flow.save(os.path.join(folder, "flow"))

        joblib.dump(save_dict, os.path.join(folder, "attribute"))


def get_params_len(params: ArrayLike | float) -> int:
    """Number of transfer parameters: 1 for a scalar, len otherwise."""
    return 1 if isinstance(params, (int, float)) else len(params)
