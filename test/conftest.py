import os
import sys


def cuda_device_from_argv(argv):
    """CUDA device id(s) given as ``--cuda-device`` on the pytest command line.

    Both ``--cuda-device=1`` and ``--cuda-device 1`` forms are accepted, and a
    comma-separated list passes through to ``CUDA_VISIBLE_DEVICES`` unchanged.
    Returns ``'0'`` when the option is absent, matching the previous
    hard-coded device lock.
    """
    for i, arg in enumerate(argv):
        if arg == "--cuda-device" and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            return argv[i + 1]
        if arg.startswith("--cuda-device="):
            return arg.split("=", 1)[1]
    return "0"


# The device selection must land in the environment before jax is imported
# anywhere in the suite (the XLA backend reads it at first use), so the option
# is read straight off the command line here; pytest_addoption below registers
# it for --help and in-test lookup only.
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_device_from_argv(sys.argv)
# Full-device preallocation by default (exclusive-GPU runs); an externally
# exported fraction wins so the suite can share a busy GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "1")
# XLA's compile-time autotuner can pick different kernels in different GPU
# processes, so a flow fitted in one process is not bitwise the same flow
# fitted in the next (within one process it is, and on CPU it is); the session
# fixtures' flows would then differ from run to run and feed the parity tests
# a different input every time. Disabling the autotuner makes the fixture flows
# identical across processes at no measurable cost; an exported XLA_FLAGS wins.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

import jax.numpy as jnp
import numpy as np
import pytest

from raddest.api.fitter import LogLinearEnergyGrad, LogLinearEnergyPT, LogLinearML
from raddest.api.flowvi import FlowVI
from raddest.transfer import NegLogPlus

TRUE_PARAMS = {"k": 2.0, "b": 0.5, "sig": 0.1}


def pytest_addoption(parser):
    parser.addoption(
        "--cuda-device",
        default="0",
        metavar="DEV",
        help="Value for CUDA_VISIBLE_DEVICES, set before jax is "
        "imported (single id or comma-separated list; "
        "default: 0).",
    )


def make_obs_data(n=400, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 3, size=n)
    x_err = rng.uniform(0.05, 0.15, size=n)
    x_obs = rng.normal(x, x_err)

    y = 10 ** (
        TRUE_PARAMS["k"] * np.log10(x)
        + TRUE_PARAMS["b"]
        + rng.normal(scale=TRUE_PARAMS["sig"], size=n)
    )
    y_err = 0.05 * y
    y_obs = rng.normal(y, y_err)

    return x_obs, x_err, y_obs, y_err


def fit_session_flow(x_obs, x_err):
    """A flow fitted with FlowVI's default training on the fixture data.

    The training is the default because the fixture flows have to reproduce
    the mock's generator at the suite's scale: a few training steps give
    flows whose generator-level goodness of fit fails (the truth rejected in
    a quarter to two fifths of fresh truth samples at N = 150 against
    M = 400), which is what `test_fixture_flows_pass_goodness_of_fit` gates.
    """
    flow_vi = FlowVI(
        x_min=float(x_obs.min()) * 0.5,
        x_max=float(x_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        transfer=NegLogPlus(),
        transfer_params=[float(np.median(x_obs)), float(np.median(x_err))],
    )
    flow_vi.fit(
        x_obs,
        x_err,
        verbose=False,
        x_min=float(x_obs.min()) * 0.5,
        x_max=float(x_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        seed=0,
    )
    return flow_vi


def fit_quick_flow(x_obs, x_err):
    """A flow fitted with a short schedule (20 pre-training and 50 training
    steps on 7 nodes): what the module fixture ``fitted_regressors`` builds
    its regressors on. These flows only stand in for fitted generators in
    tests of shapes, seeds and consistency, not of fit quality — the
    generator-level gate of ``test_fixture_flows.py`` covers the session
    fixture's default-trained flows only.
    """
    flow_vi = FlowVI(
        x_min=float(x_obs.min()) * 0.5,
        x_max=float(x_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        transfer=NegLogPlus(),
        transfer_params=[float(np.median(x_obs)), float(np.median(x_err))],
    )
    flow_vi.fit(
        x_obs,
        x_err,
        n_pre=20,
        n_train=50,
        n_node=7,
        verbose=False,
        x_min=float(x_obs.min()) * 0.5,
        x_max=float(x_obs.max()) * 1.1,
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        early_stop=False,
        seed=0,
    )
    return flow_vi


@pytest.fixture(scope="session")
def obs_data():
    return make_obs_data()


@pytest.fixture(scope="session")
def session_flows(obs_data):
    x_obs, x_err, y_obs, y_err = obs_data
    return fit_session_flow(x_obs, x_err), fit_session_flow(y_obs, y_err)


@pytest.fixture(scope="module")
def fitted_regressors():
    """Quick-flow energy regressors of both grid backends and the gradient
    strategy, with the fixture data: ``(regressor_pt, regressor_pt_jax,
    regressor_grad, x_obs, x_err, y_obs, y_err)``."""
    np.random.seed(0)
    x_obs, x_err, y_obs, y_err = make_obs_data()

    xflow = fit_quick_flow(x_obs, x_err)
    yflow = fit_quick_flow(y_obs, y_err)

    regressor_pt = LogLinearEnergyPT(xflow, yflow, permutations=50, seed=0, weight="permutation")
    regressor_pt_jax = LogLinearEnergyPT(
        xflow, yflow, permutations=50, backend="jax", seed=0, weight="permutation"
    )
    regressor_grad = LogLinearEnergyGrad(xflow, yflow, seed=0)
    return regressor_pt, regressor_pt_jax, regressor_grad, x_obs, x_err, y_obs, y_err


def _grad_parts(fitted_regressors):
    """(grad regressor, x_obs, y_obs, xflow, yflow) of the module fixture."""
    regressor_grad, x_obs, y_obs = fitted_regressors[2], fitted_regressors[3], fitted_regressors[5]
    return regressor_grad, x_obs, y_obs, regressor_grad.xflow, regressor_grad.yflow


@pytest.fixture(scope="module")
def ml_regressor(session_flows):
    xflow, yflow = session_flows
    return LogLinearML(xflow, yflow)


@pytest.fixture
def obs_data_jax(obs_data):
    x_obs, x_err, y_obs, y_err = obs_data
    return (jnp.asarray(x_obs), jnp.asarray(x_err), jnp.asarray(y_obs), jnp.asarray(y_err))
