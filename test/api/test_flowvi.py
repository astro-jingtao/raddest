import importlib
import importlib.machinery
import os
import pickle
import shutil
import sys

import jax.numpy as jnp
import numpy as np
import optax
import pytest
from pzflow import Flow

from raddest.api.flowvi import FlowVI, _load_flow, _numpy_core_compat
from raddest.transfer import NegLogPlus, XShiftNegLogPlus
from raddest.x_xerr import flow_params_init

pytestmark = pytest.mark.slow


def fit_session_flowvi():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 3, size=200)
    x_err = rng.uniform(0.1, 0.5, size=200) + x * 0.1
    x_obs = rng.normal(x, x_err)

    flow_vi = FlowVI(
        x_min=0,
        x_max=float(x_obs.max()),
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        transfer=NegLogPlus(),
        transfer_params=[np.median(x_obs), np.median(x_err)],
    )
    flow_vi.fit(
        x_obs,
        x_err,
        n_pre=10,
        n_train=20,
        n_node=5,
        verbose=False,
        x_min=0,
        x_max=float(x_obs.max()),
        x_err_min=0,
        x_err_max=float(x_err.max()) * 1.2,
        early_stop=False,
        seed=0,
    )
    return flow_vi, jnp.asarray(x_obs), jnp.asarray(x_err)


class TestFlowVILogLikelihood:
    """Regression tests: log_likelihood must pass a valid int_method down.

    FlowVI.log_likelihood used to forward a ``qmc`` keyword that
    ``construct_x_xerr_w`` does not accept (TypeError).
    """

    def test_default(self):
        flow_vi, x_obs, x_err = fit_session_flowvi()
        res = flow_vi.log_likelihood(x_obs, x_err)
        assert jnp.isfinite(res)

    def test_qmc_true(self):
        flow_vi, x_obs, x_err = fit_session_flowvi()
        res = flow_vi.log_likelihood(x_obs, x_err, qmc=True)
        assert jnp.isfinite(res)

    def test_the_compiled_likelihood_is_reused_for_the_same_flow(self):
        flow_vi, x_obs, x_err = fit_session_flowvi()
        first = np.asarray(flow_vi.log_likelihood(x_obs, x_err))
        compiled = flow_vi._log_likelihood_fn
        second = np.asarray(flow_vi.log_likelihood(x_obs, x_err))
        assert flow_vi._log_likelihood_fn is compiled
        np.testing.assert_array_equal(first, second)


class TestFlowVIEnergyTest:
    def test_two_tailed_default_and_one_tailed(self, session_flows, obs_data):
        xflow, _ = session_flows
        x_obs, x_err, _, _ = obs_data

        E, p, overfit = xflow.energy_test(x_obs, x_err, N=200, M=150, permutations=50)
        assert E >= 0
        assert 0 < p <= 1
        assert isinstance(overfit, bool)

        E1, p1 = xflow.energy_test(x_obs, x_err, N=200, M=150, permutations=50, two_tailed=False)
        assert E1 >= 0
        assert 0 < p1 <= 1

        E_lst, p_lst, overfit_lst = xflow.energy_test(
            x_obs, x_err, N=200, M=150, permutations=50, K=2
        )
        assert len(E_lst) == len(p_lst) == len(overfit_lst) == 2

    def test_scale_reaches_the_test(self, session_flows, obs_data):
        xflow, _ = session_flows
        x_obs, x_err, _, _ = obs_data
        kw = {"N": 200, "M": 150, "permutations": 50, "seed": 3}
        E, p, _ = xflow.energy_test(x_obs, x_err, **kw)
        E_unit, p_unit, _ = xflow.energy_test(x_obs, x_err, scale=[1.0, 1.0], **kw)
        assert E_unit == pytest.approx(E)
        assert p_unit == p
        E_scaled, p_scaled, _ = xflow.energy_test(x_obs, x_err, scale=[1.0, 5.0], **kw)
        assert E_scaled != pytest.approx(E, rel=1e-3)
        assert 0 < p_scaled <= 1

    def test_overfit_flag_when_the_sample_is_the_data(self, session_flows, obs_data, monkeypatch):
        # a generator that returns the data themselves is maximally
        # "overfitted": zero distance, deep in the lower tail
        xflow, _ = session_flows
        x_obs, x_err, _, _ = obs_data
        monkeypatch.setattr(FlowVI, "sample", lambda self, N, **kwargs: (x_obs, x_err, x_obs))

        E, p, overfit = xflow.energy_test(x_obs, x_err, N=len(x_obs), permutations=50)

        assert pytest.approx(0.0, abs=1e-9) == E
        assert p == pytest.approx(1 / 51)
        assert overfit is True

    def test_m_above_the_data_size_is_capped(self, session_flows, obs_data, capsys):
        xflow, _ = session_flows
        x_obs, x_err, _, _ = obs_data
        E, p, overfit = xflow.energy_test(x_obs, x_err, N=50, M=10**6, permutations=20, seed=0)
        assert "M is set to the number of data points" in capsys.readouterr().out
        assert np.isfinite(E)
        assert 0 < p <= 1
        assert isinstance(overfit, bool)


class TestFlowVITestsSeeded:
    def test_sample_and_tests_reproducible_under_seed(self, session_flows, obs_data):
        xflow, _ = session_flows
        x_obs, x_err, _, _ = obs_data

        a = xflow.sample(100, seed=4, return_numpy=True)
        b = xflow.sample(100, seed=4, return_numpy=True)
        c = xflow.sample(100, seed=5, return_numpy=True)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)
        assert not np.array_equal(a[0], c[0])

        assert xflow.ks_test(x_obs, x_err, N=150, M=100, K=2, seed=5) == xflow.ks_test(
            x_obs, x_err, N=150, M=100, K=2, seed=5
        )
        # permutations= reads the same statistic with the exact p-value
        D_ana, _p_ana = xflow.ks_test(x_obs, x_err, N=150, M=100, seed=5)
        D_perm, p_perm = xflow.ks_test(x_obs, x_err, N=150, M=100, permutations=20, seed=5)
        assert D_perm == D_ana
        assert np.isclose(p_perm * 21, round(p_perm * 21), atol=1e-9)
        assert p_perm >= 1 / 21
        assert (D_perm, p_perm) == xflow.ks_test(
            x_obs, x_err, N=150, M=100, permutations=20, seed=5
        )
        assert xflow.energy_test(
            x_obs, x_err, N=150, M=100, K=2, permutations=50, seed=5
        ) == xflow.energy_test(x_obs, x_err, N=150, M=100, K=2, permutations=50, seed=5)


class TestFlowVILoadPzflow4Format:
    """A FlowVI folder saved by pzflow 4.0.0 (the pickled Flow object) loads
    under both pzflow majors and reproduces the saved flow's distribution."""

    FIXTURE = os.path.join(os.path.dirname(__file__), os.pardir, "data", "flowvi_saved_by_pzflow4")

    def test_loads_and_samples_the_saved_flow(self):
        flow_vi = FlowVI.load(self.FIXTURE)
        assert flow_vi.fitted
        assert flow_vi.flow.latent.info[0] == "CentBeta13"
        assert flow_vi.x_min == 0.5

        x_gen, x_err_gen, x_obs_gen = flow_vi.sample(4000, seed=0, return_numpy=True)
        # quantiles of the same flow sampled under pzflow 4 (50000 draws);
        # the tolerance covers the 4000-draw quantile noise
        np.testing.assert_allclose(
            np.quantile(x_gen, [0.05, 0.5, 0.95]), [1.5501, 2.0541, 2.5802], rtol=0.05
        )
        np.testing.assert_allclose(
            np.quantile(x_err_gen, [0.05, 0.5, 0.95]), [0.0776, 0.1027, 0.1265], rtol=0.05
        )
        assert np.all(x_obs_gen != x_gen)

    def test_loads_when_numpy_lacks_underscore_core(self, monkeypatch):
        """NumPy 1.26.0-1.26.3 and earlier lack numpy._core; FlowVI.load
        temporarily aliases missing numpy._core.* modules to numpy.core.* and
        restores sys.modules afterwards."""
        orig_find_spec = importlib.machinery.PathFinder.find_spec

        @classmethod
        def hide_numpy_underscore_core(cls, fullname, path=None, target=None):
            if fullname == "numpy._core" or fullname.startswith("numpy._core."):
                return None
            return orig_find_spec(fullname, path, target)

        saved_modules = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k == "numpy._core" or k.startswith("numpy._core.")
        }
        had_attr = hasattr(np, "_core")
        saved_attr = getattr(np, "_core", None)
        if had_attr:
            delattr(np, "_core")

        monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", hide_numpy_underscore_core)
        try:
            flow_vi = FlowVI.load(self.FIXTURE)
            assert flow_vi.fitted
            assert flow_vi.flow.latent.info[0] == "CentBeta13"
            assert flow_vi.x_min == 0.5
            assert "numpy._core" not in sys.modules
            assert "numpy._core.multiarray" not in sys.modules
            assert not hasattr(np, "_core")
            assert np.core.__name__ == "numpy.core"

            with _numpy_core_compat():
                numeric = importlib.import_module("numpy._core.numeric")
                assert hasattr(numeric, "_frombuffer")
                with pytest.raises(ModuleNotFoundError):
                    importlib.import_module("numpy._core.does_not_exist")
                with pytest.raises(ModuleNotFoundError):
                    importlib.import_module("_raddest_definitely_missing_mod")
            assert "numpy._core.numeric" not in sys.modules
        finally:
            sys.modules.update(saved_modules)
            if had_attr:
                np._core = saved_attr


class TestLoadFlow:
    """How a saved flow file is read under the two pzflow majors."""

    def test_from_file_is_used_when_pzflow_provides_it(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(Flow, "from_file", staticmethod(lambda path: sentinel), raising=False)
        assert _load_flow("anywhere") is sentinel

    def test_a_file_that_is_not_a_flow_reraises(self, tmp_path):
        path = tmp_path / "not_a_flow.pkl"
        path.write_bytes(pickle.dumps([1, 2, 3]))
        with pytest.raises(TypeError):
            _load_flow(str(path))


class TestFlowVILatent:
    """A flow raddest builds pins its latent distribution instead of inheriting pzflow's default."""

    def test_fit_pins_latent_and_save_load_keeps_it(self, tmp_path):
        flow_vi, _, _ = fit_session_flowvi()
        assert flow_vi.flow.latent.info == ("CentBeta13", (2, 5))

        folder = str(tmp_path / "flowvi")
        flow_vi.save(folder)
        assert FlowVI.load(folder).flow.latent.info == ("CentBeta13", (2, 5))

    def test_pinned_latent_with_derived_bounds(self):
        rng = np.random.default_rng(0)
        x_obs = rng.uniform(1, 3, size=50)
        x_err = rng.uniform(0.1, 0.3, size=50)

        flow, _params = flow_params_init(
            x_obs,
            x_err,
            x_min=0.5,
            x_max=4.0,
            x_err_min=0.0,
            x_err_max=0.5,
            derive_uv_bounds=True,
            n_pre=0,
        )
        assert flow.latent.info == ("CentBeta13", (2, 5))


class TestFlowVISaveLoad:
    def test_base_case(self):

        flowvi = FlowVI(transfer=NegLogPlus(), x_min=0, x_max=10, x_err_min=0, x_err_max=10)

        flowvi.save("test_flowvi")
        assert os.path.exists("test_flowvi")

        flowvi_loaded = FlowVI.load("test_flowvi")

        assert flowvi_loaded.x_min == flowvi.x_min
        assert flowvi_loaded.x_max == flowvi.x_max
        assert flowvi_loaded.x_err_min == flowvi.x_err_min
        assert flowvi_loaded.x_err_max == flowvi.x_err_max

        shutil.rmtree("test_flowvi")

    def test_no_flow_case(self):

        flowvi = FlowVI(transfer=NegLogPlus(), x_min=0, x_max=10, x_err_min=0, x_err_max=10)

        flowvi.save("test_flowvi")
        assert os.path.exists("test_flowvi")

        flowvi_loaded = FlowVI.load("test_flowvi")
        assert flowvi_loaded.flow is None

        shutil.rmtree("test_flowvi")

    def test_force_save(self):

        flowvi = FlowVI(transfer=NegLogPlus(), x_min=0, x_max=10, x_err_min=0, x_err_max=10)

        os.makedirs("test_flowvi", exist_ok=True)
        with open("test_flowvi/test_flowvi", "w", encoding="utf-8") as f:
            f.write("test")

        with pytest.raises(RuntimeError):
            flowvi.save("test_flowvi")

        flowvi.save("test_flowvi", force=True)
        FlowVI.load("test_flowvi")
        shutil.rmtree("test_flowvi")

        with open("test_flowvi", "w", encoding="utf-8") as f:
            f.write("test")

        with pytest.raises(RuntimeError):
            flowvi.save("test_flowvi")

        flowvi.save("test_flowvi", force=True)
        FlowVI.load("test_flowvi")
        shutil.rmtree("test_flowvi")


@pytest.mark.slow
class TestFlowVIBranches:
    def test_transfer_params_ignored_warning(self, capsys):
        _flow_vi = FlowVI(
            x_min=0, x_max=10, x_err_min=0, x_err_max=10, transfer=None, transfer_params=[1, 1]
        )
        assert "ignored" in capsys.readouterr().out

    def test_transfer_without_params_raises(self):
        # a transfer without an estimator and without explicit params raises
        with pytest.raises(ValueError, match="provide transfer_params"):
            FlowVI(
                x_min=0,
                x_max=10,
                x_err_min=0,
                x_err_max=10,
                transfer=XShiftNegLogPlus(),
                transfer_params=None,
            )

    def test_transfer_params_wrong_length_raises(self):
        with pytest.raises(ValueError, match="same length"):
            FlowVI(
                x_min=0,
                x_max=10,
                x_err_min=0,
                x_err_max=10,
                transfer=NegLogPlus(),
                transfer_params=[1, 2, 3],
            )

    def test_check_fit_raises(self):
        flow_vi = FlowVI(x_min=0, x_max=10, x_err_min=0, x_err_max=10)
        with pytest.raises(ValueError, match="not fitted"):
            flow_vi.check_fit()
        del flow_vi

    def test_save_without_transfer(self, obs_data):
        x_obs, x_err, _, _ = obs_data
        flow_vi = FlowVI(
            x_min=0, x_max=float(x_obs.max()), x_err_min=0, x_err_max=float(x_err.max()) * 1.2
        )
        flow_vi.fit(x_obs, x_err, n_pre=5, n_train=5, n_node=5, early_stop=False, seed=0)
        flow_vi.save("test_flowvi_notransfer")
        loaded = FlowVI.load("test_flowvi_notransfer")
        assert loaded.transfer is None
        assert loaded.flow is not None
        shutil.rmtree("test_flowvi_notransfer")

    def test_ks_test_m_warning(self, session_flows, obs_data, capsys):
        xflow, _ = session_flows
        x_obs, _, _, _ = obs_data
        np.random.seed(0)
        _D, _p = xflow.ks_test(x_obs, x_obs, N=100, M=10**6)
        assert "Warning" in capsys.readouterr().out

    def test_sample_with_explicit_ranges(self, session_flows):
        xflow, _ = session_flows
        out = xflow.sample(
            100,
            x_min=xflow.x_min,
            x_max=xflow.x_max,
            x_err_min=xflow.x_err_min,
            x_err_max=xflow.x_err_max,
        )
        x_gen, x_err_gen, x_obs_gen = out
        assert np.asarray(x_obs_gen).shape == (100,)
        del x_gen, x_err_gen

    def test_fit_takes_an_optimizer(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(1, 3, 50)
        x_err = rng.uniform(0.1, 0.3, 50)
        x_obs = rng.normal(x, x_err)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(
            x_obs,
            x_err,
            optimizer=optax.adam(1e-3),
            n_pre=2,
            n_train=5,
            n_node=5,
            verbose=False,
            seed=0,
        )
        assert flow_vi.fitted

    def test_fit_without_pretraining_needs_the_bounds_derived(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(1, 3, 50)
        x_err = rng.uniform(0.1, 0.3, 50)
        x_obs = rng.normal(x, x_err)
        flow_vi = FlowVI(x_min=0, x_max=4, x_err_min=0, x_err_max=0.5)
        flow_vi.fit(x_obs, x_err, n_pre=0, n_train=5, n_node=5, derive_uv_bounds=True, seed=0)
        assert flow_vi.fitted
