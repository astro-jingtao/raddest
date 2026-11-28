import numpy as np

from raddest.api.flowvi import FlowVI
import raddest.reg.ks as ks_mod
from raddest.reg.ks import (
    compare_loglinear,
    get_ks_reg_loglinear,
)
from raddest.reg.mock import (
    gen_xy_obs_loglinear,
    gen_xy_obs_loglinear_neglogplus,
    linear_scatter,
    loglinear_scatter,
    loglinear_scatter_student_t,
    loglinear_x2y,
)
from raddest.transfer import NegLogPlus


class TestScatterFunctions:
    def test_loglinear_scatter(self):
        np.random.seed(0)
        x = np.array([1.0, 10.0, 100.0])
        y = loglinear_scatter(x, (2.0, 0.5, 0.0))
        np.testing.assert_allclose(y, 10 ** (2 * np.log10(x) + 0.5), rtol=1e-6)

    def test_linear_scatter(self):
        np.random.seed(0)
        x = np.array([1.0, 2.0])
        y = linear_scatter(x, (2.0, 1.0, 0.0))
        np.testing.assert_allclose(y, 2 * x + 1, rtol=1e-6)

    def test_loglinear_scatter_student_t(self):
        np.random.seed(0)
        x = np.array([1.0, 10.0])
        y = loglinear_scatter_student_t(x, (2.0, 0.5, 100.0, 0.0))
        np.testing.assert_allclose(y, 10 ** (2 * np.log10(x) + 0.5), rtol=1e-3)


class TestLogLinearX2Y:
    def _inputs(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(1, 10, size=50)
        x_obs = x + rng.normal(scale=0.05, size=50)
        y_kdt = np.linspace(2, 100, 200)
        y_err_kdt = np.linspace(0.1, 1.0, 200)
        return x, x_obs, y_kdt, y_err_kdt

    def test_default_and_more(self):
        x, x_obs, y_kdt, y_err_kdt = self._inputs()
        np.random.seed(0)
        out = loglinear_x2y(x, x_obs, y_kdt, y_err_kdt, k=2.0, b=0.5, sig=0.1)
        assert len(out) == 2
        np.random.seed(1)
        out_more = loglinear_x2y(
            x, x_obs, y_kdt, y_err_kdt, k=2.0, b=0.5, sig=0.1, return_more=True
        )
        assert len(out_more) == 4


class TestGenXYObsLoglinear:
    def _args(self):
        rng = np.random.default_rng(2)
        x_obs = rng.uniform(1, 3, size=100)
        x_err = rng.uniform(0.05, 0.15, size=100)
        y = 10 ** (2 * np.log10(x_obs) + 0.5 + rng.normal(scale=0.1, size=100))
        y_err = 0.05 * y

        def tiny_flow(v_obs, v_err):
            flow = FlowVI(
                x_min=float(v_obs.min()) * 0.5,
                x_max=float(v_obs.max()) * 1.1,
                x_err_min=0,
                x_err_max=float(v_err.max()) * 1.2,
                transfer=NegLogPlus(),
                transfer_params=[float(np.median(v_obs)), float(np.median(v_err))],
            )
            flow.fit(
                v_obs,
                v_err,
                n_pre=10,
                n_train=20,
                n_node=5,
                early_stop=False,
                x_min=float(v_obs.min()) * 0.5,
                x_max=float(v_obs.max()) * 1.1,
                x_err_min=0,
                x_err_max=float(v_err.max()) * 1.2,
            )
            return flow

        return tiny_flow(x_obs, x_err), tiny_flow(y, y_err)

    def _ranges(self, xflow, yflow):
        # mirror RegressorBase._set_range: the flows' own fitted bounds
        return (
            [xflow.x_min, xflow.x_max],
            [xflow.x_err_min, xflow.x_err_max],
            [yflow.x_min, yflow.x_max],
            [yflow.x_err_min, yflow.x_err_max],
        )

    def _ranges_kw(self, xflow, yflow):
        x_range, x_err_range, y_range, y_err_range = self._ranges(xflow, yflow)
        return {
            "x_range": x_range,
            "x_err_range": x_err_range,
            "y_range": y_range,
            "y_err_range": y_err_range,
        }

    def test_gen_and_more(self):
        xflow, yflow = self._args()
        ranges_kw = self._ranges_kw(xflow, yflow)
        tkw = {
            "x_transfer": xflow.transfer,
            "x_transfer_params": xflow.transfer_params,
            "y_transfer": yflow.transfer,
            "y_transfer_params": yflow.transfer_params,
        }
        np.random.seed(0)
        out = gen_xy_obs_loglinear(
            xflow.flow,
            yflow.flow,
            k=2.0,
            b=0.5,
            sig=0.1,
            n=50,
            return_numpy=True,
            **ranges_kw,
            **tkw,
        )
        assert len(out) == 2
        for o in out:
            assert np.asarray(o).shape == (50,)

        np.random.seed(1)
        out_more = gen_xy_obs_loglinear(
            xflow.flow,
            yflow.flow,
            k=2.0,
            b=0.5,
            sig=0.1,
            n=50,
            return_numpy=True,
            return_more=True,
            **ranges_kw,
            **tkw,
        )
        assert len(out_more) == 6

    def test_neglogplus_variant(self):
        xflow, yflow = self._args()
        ranges_kw = self._ranges_kw(xflow, yflow)
        np.random.seed(2)
        x_obs_gen, _y_obs_gen = gen_xy_obs_loglinear_neglogplus(
            xflow.flow,
            yflow.flow,
            k=2.0,
            b=0.5,
            sig=0.1,
            x_transfer_params=xflow.transfer_params,
            y_transfer_params=yflow.transfer_params,
            n=50,
            return_numpy=True,
            **ranges_kw,
        )
        assert np.asarray(x_obs_gen).shape == (50,)


class TestGetKSRegLoglinear:
    @staticmethod
    def _inputs(seed: int) -> tuple[tuple, dict]:
        rng = np.random.default_rng(seed)
        x_gen = rng.uniform(1, 10, size=60)
        y_kdt = np.linspace(2, 100, 200)
        y_err_kdt = np.full(200, 0.5)
        x_obs = rng.uniform(1, 10, size=60)
        y_obs = 10 ** (2 * np.log10(x_obs) + 0.5 + rng.normal(scale=0.1, size=60))
        return (x_gen, x_gen, y_kdt, y_err_kdt), {"x_obs": x_obs, "y_obs": y_obs}

    PARAMS = (2.0, 0.5, 0.1)

    def test_runs_with_nboot(self):
        args, kw = self._inputs(3)
        _D, p = get_ks_reg_loglinear(*args, self.PARAMS, nboot=20, n_jobs=1, **kw)
        assert 0 <= p <= 1

    def test_bootstrap_follows_the_rng(self, monkeypatch):
        seen = {}

        def fake_ks2d2s(*args, **kwargs):
            seen.update(kwargs)
            return 0.0, 0.5

        monkeypatch.setattr(ks_mod, "ks2d2s", fake_ks2d2s)
        args, kw = self._inputs(3)
        rng = np.random.default_rng(7)
        get_ks_reg_loglinear(*args, self.PARAMS, nboot=50, rng=rng, **kw)
        assert seen["rng"] is rng
        assert seen["nboot"] == 50

    def test_bootstrap_reproducible_under_the_rng(self):
        args, kw = self._inputs(3)
        results = [
            get_ks_reg_loglinear(*args, self.PARAMS, nboot=50, rng=np.random.default_rng(7), **kw)
            for _ in range(2)
        ]
        assert results[0] == results[1]


class TestCompareLoglinear:
    def test_runs(self):
        rng = np.random.default_rng(11)
        x_gen = rng.uniform(1, 10, size=50)
        y_kdt = np.linspace(2, 100, 200)
        y_err_kdt = np.full(200, 0.5)
        x_obs = rng.uniform(1, 10, size=50)
        y_obs = 10 ** (2 * np.log10(x_obs) + 0.5 + rng.normal(scale=0.1, size=50))

        np.random.seed(0)
        _D, p = compare_loglinear(
            2.0,
            0.5,
            0.1,
            x_gen=x_gen,
            x_obs_gen=x_gen,
            y_gen_kdt=y_kdt,
            y_err_gen_kdt=y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
        )
        assert 0 <= p <= 1


class TestMockSeeds:
    @staticmethod
    def _tables() -> tuple[np.ndarray, np.ndarray]:
        return np.linspace(2, 100, 200), np.full(200, 0.5)

    def test_x2y_and_comparators_follow_the_rng(self):
        rng = np.random.default_rng(5)
        x_gen = rng.uniform(1, 10, size=60)
        y_kdt, y_err_kdt = self._tables()
        a = loglinear_x2y(
            x_gen, x_gen, y_kdt, y_err_kdt, k=2.0, b=0.5, sig=0.1, rng=np.random.default_rng(3)
        )
        b = loglinear_x2y(
            x_gen, x_gen, y_kdt, y_err_kdt, k=2.0, b=0.5, sig=0.1, rng=np.random.default_rng(3)
        )
        np.testing.assert_array_equal(a[1], b[1])
        x_obs = rng.uniform(1, 10, size=60)
        y_obs = 10 ** (2 * np.log10(x_obs) + 0.5 + rng.normal(scale=0.1, size=60))
        kw = {"x_obs": x_obs, "y_obs": y_obs}
        da = get_ks_reg_loglinear(
            x_gen, x_gen, y_kdt, y_err_kdt, (2.0, 0.5, 0.1), rng=np.random.default_rng(3), **kw
        )
        db = get_ks_reg_loglinear(
            x_gen, x_gen, y_kdt, y_err_kdt, (2.0, 0.5, 0.1), rng=np.random.default_rng(3), **kw
        )
        assert da == db
        ca = compare_loglinear(
            2.0,
            0.5,
            0.1,
            x_gen=x_gen,
            x_obs_gen=x_gen,
            y_gen_kdt=y_kdt,
            y_err_gen_kdt=y_err_kdt,
            rng=np.random.default_rng(3),
            **kw,
        )
        assert ca == da

    def test_gen_xy_obs_loglinear_reproducible_under_seed(self, tiny_flows):
        xflow, yflow = tiny_flows
        kw = {
            "x_range": (0.5, 3.5),
            "x_err_range": (0.0, 0.4),
            "y_range": (1.0, 100.0),
            "y_err_range": (0.0, 10.0),
            "k": 2.0,
            "b": 0.5,
            "sig": 0.1,
            "n": 100,
            "x_transfer": xflow.transfer,
            "x_transfer_params": xflow.transfer_params,
            "y_transfer": yflow.transfer,
            "y_transfer_params": yflow.transfer_params,
            "return_numpy": True,
        }
        a = gen_xy_obs_loglinear(xflow.flow, yflow.flow, seed=3, **kw)
        b = gen_xy_obs_loglinear(xflow.flow, yflow.flow, seed=3, **kw)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        c = gen_xy_obs_loglinear(xflow.flow, yflow.flow, seed=4, **kw)
        assert not np.array_equal(a[0], c[0])
        assert not np.array_equal(a[1], c[1])
        n = gen_xy_obs_loglinear_neglogplus(
            xflow.flow,
            yflow.flow,
            x_range=kw["x_range"],
            x_err_range=kw["x_err_range"],
            y_range=kw["y_range"],
            y_err_range=kw["y_err_range"],
            k=kw["k"],
            b=kw["b"],
            sig=kw["sig"],
            x_transfer_params=xflow.transfer_params,
            y_transfer_params=yflow.transfer_params,
            n=kw["n"],
            return_numpy=True,
            seed=3,
        )
        np.testing.assert_array_equal(n[1], b[1])
