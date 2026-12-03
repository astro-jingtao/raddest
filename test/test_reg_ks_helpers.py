import jax.numpy as jnp
from ndtest.ksnd import avgmaxdist, ks2d2s
import numpy as np
import pytest
from scipy.stats import norm

from raddest.api.flowvi import FlowVI
from raddest.reg.constructor import (
    _ks_analytic_p,
    _ks_numerator,
    construct_generator_cond,
    construct_ks_compare,
    construct_ks_compare_jax,
    ks2d2s_permutation,
    ks2d2s_permutation_jax,
)
from raddest.reg.func_jax import linear_scatter_jax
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
from raddest.tools import grid_noise_draw, sobol_unit_normals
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

    def test_gen_xy_obs_loglinear_reproducible_under_seed(self, session_flows):
        xflow, yflow = session_flows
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


class TestKs2d2sPermutation:
    @staticmethod
    def _samples(seed=0) -> tuple[np.ndarray, ...]:
        rng = np.random.default_rng(seed)
        x1, y1 = rng.uniform(size=(2, 120))
        x2, y2 = rng.uniform(size=(2, 200))
        return x1, y1, x2, y2

    def test_statistic_is_ndtest_s_and_p_is_on_the_permutation_grid(self):
        x1, y1, x2, y2 = self._samples()
        D_ref, _ = ks2d2s(x1, y1, x2, y2)
        D, p = ks2d2s_permutation(x1, y1, x2, y2, permutations=40, rng=np.random.default_rng(1))
        assert D_ref == D
        assert np.isclose(p * 41, round(p * 41))
        assert 1 / 41 <= p <= 1

    def test_identical_samples_give_p_one_and_a_far_shift_the_floor(self):
        x1, y1, x2, y2 = self._samples()
        _, p = ks2d2s_permutation(x1, y1, x1, y1, permutations=20, rng=np.random.default_rng(0))
        assert p == 1.0
        _, p = ks2d2s_permutation(x1, y1, x2 + 5, y2, permutations=20, rng=np.random.default_rng(0))
        assert p == 1 / 21

    def test_reproducible_under_the_rng(self):
        x1, y1, x2, y2 = self._samples()
        a = ks2d2s_permutation(x1, y1, x2, y2, permutations=30, rng=np.random.default_rng(7))
        b = ks2d2s_permutation(x1, y1, x2, y2, permutations=30, rng=np.random.default_rng(7))
        assert a == b
        _, p = ks2d2s_permutation(x1, y1, x2, y2, permutations=30)
        assert np.isclose(p * 31, round(p * 31))

    def test_compare_closure_permutation_route_follows_the_seed(self):
        def scatter(x, params, rng=None):
            eps = (
                rng.standard_normal(x.shape) if rng is not None else np.random.normal(size=x.shape)
            )
            return params[0] * x + params[1] * eps

        generator_cond = construct_generator_cond(scatter)
        x_gen = np.linspace(1, 2, 80)
        y_kdt = np.linspace(0, 5, 200)
        kw = {"x_obs": np.linspace(1, 2, 60), "y_obs": np.linspace(1, 3, 60)}
        compare = construct_ks_compare(
            generator_cond,
            x_gen,
            x_gen,
            y_kdt,
            np.full(200, 0.1),
            y_min=0,
            y_max=5,
            permutations=25,
            **kw,
        )
        a = compare(1.0, 0.1, seed=3)
        b = compare(1.0, 0.1, seed=3)
        assert a == b
        assert np.isclose(a[1] * 26, round(a[1] * 26))
        # the default route is the analytic p-value, off that grid
        analytic = construct_ks_compare(
            generator_cond, x_gen, x_gen, y_kdt, np.full(200, 0.1), y_min=0, y_max=5, **kw
        )(1.0, 0.1, seed=3)
        assert not np.isclose(analytic[1] * 26, round(analytic[1] * 26))
        assert analytic[0] == a[0]


class TestKs2d2sPermutationJax:
    @staticmethod
    def _samples(seed=0, tie=False) -> tuple[np.ndarray, ...]:
        rng = np.random.default_rng(seed)
        x1, y1 = rng.uniform(size=(2, 120))
        x2, y2 = rng.uniform(size=(2, 200))
        if tie:
            y1, y2 = np.round(y1, 1), np.round(y2, 1)
            x1, x2 = np.clip(x1, 0.05, 0.95), np.clip(x2, 0.05, 0.95)
        return x1, y1, x2, y2

    @pytest.mark.parametrize("tie", [False, True])
    def test_statistic_is_ndtest_s(self, tie):
        x1, y1, x2, y2 = self._samples(tie=tie)
        D_ref, _ = ks2d2s(x1, y1, x2, y2)
        D, p = ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=40, seed=1)
        assert pytest.approx(D_ref, rel=1e-6) == D
        assert np.isclose(p * 41, round(p * 41))
        assert 1 / 41 <= p <= 1

    def test_same_relabellings_count_the_same_as_the_numpy_route(self):
        x1, y1, x2, y2 = self._samples(tie=True)
        x, y = np.concatenate([x1, x2]), np.concatenate([y1, y2])
        n, n1 = x.size, x1.size
        P = 60
        perms = np.stack([np.random.default_rng(3).permutation(n) for _ in range(P)])
        # the first n1 entries of each permutation are the first sample
        masks = np.zeros((P, n))
        masks[np.arange(P)[:, None], perms[:, :n1]] = 1.0
        labels = np.concatenate([np.concatenate([np.ones(n1), np.zeros(n - n1)])[None], masks])
        num = np.asarray(_ks_numerator(x, y, labels)).astype(float)
        D_ref = avgmaxdist(x1, y1, x2, y2)
        D_perm = np.array([avgmaxdist(x[p[:n1]], y[p[:n1]], x[p[n1:]], y[p[n1:]]) for p in perms])
        # the numerators are whole numbers and the statistic is ndtest's
        assert np.all(num == np.round(num))
        np.testing.assert_allclose(
            num / (n1 * (n - n1)), np.concatenate([[D_ref], D_perm]), rtol=1e-12
        )
        # both routes compare whole numerators, so an exact tie with the
        # observed statistic (which tied coordinates produce) counts in both
        assert np.sum(num[1:] >= num[0]) == np.sum(
            np.round(D_perm * 2 * n1 * (n - n1)) >= round(D_ref * 2 * n1 * (n - n1))
        )

        class Perm:
            def __init__(self, perms) -> None:
                self.perms, self.i = perms, 0

            def permutation(self, n) -> np.ndarray:
                self.i += 1
                return self.perms[self.i - 1]

        _, p = ks2d2s_permutation(x1, y1, x2, y2, permutations=P, rng=Perm(perms))
        assert p == (1 + np.sum(num[1:] >= num[0])) / (1 + P)

    def test_identical_samples_give_p_one_and_a_far_shift_the_floor(self):
        x1, y1, x2, y2 = self._samples()
        _, p = ks2d2s_permutation_jax(x1, y1, x1, y1, permutations=20, seed=0)
        assert p == 1.0
        _, p = ks2d2s_permutation_jax(x1 + 5, y1, x2, y2, permutations=20, seed=0)
        assert p == 1 / 21

    def test_reproducible_under_the_seed(self):
        x1, y1, x2, y2 = self._samples()
        a = ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=30, seed=7)
        b = ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=30, seed=7)
        assert a == b
        other = ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=30, seed=8)
        assert other[0] == a[0]
        assert other[1] != a[1] or a[1] == 1.0
        _, p = ks2d2s_permutation_jax(x1, y1, x2, y2, permutations=30)
        assert np.isclose(p * 31, round(p * 31))

    def test_analytic_p_matches_ndtest(self):
        for seed in range(3):
            x1, y1, x2, y2 = self._samples(seed=seed)
            D_ref, p_ref = ks2d2s(x1, y1, x2, y2)
            p = _ks_analytic_p(
                jnp.asarray(D_ref),
                jnp.asarray(x1, jnp.float32),
                jnp.asarray(y1, jnp.float32),
                jnp.asarray(x2, jnp.float32),
                jnp.asarray(y2, jnp.float32),
            )
            assert float(p) == pytest.approx(p_ref, rel=1e-5)


class TestConstructKsCompareJax:
    def _batch(self, **kw):
        x_gen = np.linspace(1, 2, 80)
        y_kdt = np.linspace(0, 5, 200)
        return construct_ks_compare_jax(
            linear_scatter_jax,
            np.linspace(1, 2, 60),
            np.linspace(1, 3, 60),
            x_gen,
            x_gen,
            y_kdt=y_kdt,
            y_err_kdt=np.full(200, 0.1),
            y_min=0,
            y_max=5,
            seed=3,
            **kw,
        )

    def test_permutation_route(self):
        out = self._batch(permutations=20)(np.array([[1.0, 0.1, 0.3], [2.0, 0.0, 0.5]]))
        assert out.shape == (2, 2)
        assert np.all(out[:, 0] >= 0)
        assert np.allclose(out[:, 1] * 21, np.round(out[:, 1] * 21))
        assert np.all(out[:, 1] >= 1 / 21)
        np.testing.assert_array_equal(
            out, self._batch(permutations=20)(np.array([[1.0, 0.1, 0.3], [2.0, 0.0, 0.5]]))
        )

    def test_analytic_route_is_the_default(self):
        out = self._batch()(np.array([[1.0, 0.1, 0.3], [2.0, 0.0, 0.5]]))
        assert out.shape == (2, 2)
        assert np.all((out[:, 1] >= 0) & (out[:, 1] <= 1))
        with pytest.raises(ValueError, match="2D"):
            self._batch()(np.array([1.0, 0.1, 0.3]))


class TestSuppliedNoise:
    """The eps path of the conditional generator and the scatter functions."""

    def test_scatter_functions_take_eps(self):
        x = np.linspace(1, 3, 50)
        eps = np.linspace(-2, 2, 50)
        k, b, sig = 1.3, 0.1, 0.2
        np.testing.assert_allclose(
            loglinear_scatter(x, (k, b, sig), eps=eps), 10 ** (k * np.log10(x) + b + sig * eps)
        )
        np.testing.assert_allclose(linear_scatter(x, (k, b, sig), eps=eps), k * x + b + sig * eps)
        np.testing.assert_allclose(
            loglinear_scatter_student_t(x, (k, b, 5.0, sig), eps=eps),
            10 ** (k * np.log10(x) + b + sig * eps),
        )
        # without eps the rng still drives the draw, and the two agree when
        # the rng's normals are the eps
        rng = np.random.default_rng(0)
        drawn = rng.standard_normal(50)
        np.testing.assert_allclose(
            loglinear_scatter(x, (k, b, sig), rng=np.random.default_rng(0)),
            loglinear_scatter(x, (k, b, sig), eps=drawn),
        )

    def test_generator_cond_feeds_both_noise_rows(self):
        def scatter(x, params, eps=None):
            return params[0] * x + eps

        gen = construct_generator_cond(scatter)
        x = np.linspace(1, 2, 40)
        y_kdt = np.linspace(0, 3, 40)
        y_err_kdt = np.full(40, 0.5)
        eps = np.stack([np.linspace(-1, 1, 40), np.linspace(2, 3, 40)])
        y_pred, y_err_pred, y_obs = gen(x, y_kdt, y_err_kdt, (1.0,), eps=eps)
        np.testing.assert_allclose(y_pred, x + eps[0])
        np.testing.assert_allclose(y_err_pred, 0.5)
        np.testing.assert_allclose(y_obs, x + eps[0] + 0.5 * eps[1])

    def test_generator_cond_refuses_eps_for_a_scatter_without_it(self):
        def scatter(x, params, rng=None):
            return params[0] * x

        gen = construct_generator_cond(scatter)
        with pytest.raises(ValueError, match="eps"):
            gen(np.ones(5), np.ones(5), np.ones(5), (1.0,), eps=np.zeros((2, 5)))
        # the rng path is untouched
        np.testing.assert_allclose(gen(np.ones(5), np.ones(5), np.ones(5), (1.0,))[0], np.ones(5))


class TestSobolUnitNormals:
    def test_shape_determinism_and_moments(self):
        a = sobol_unit_normals(1024, 2, 7)
        np.testing.assert_array_equal(a, sobol_unit_normals(1024, 2, 7))
        assert a.shape == (1024, 2)
        assert not np.array_equal(a, sobol_unit_normals(1024, 2, 8))
        assert np.all(np.isfinite(a))
        assert abs(a[:, 0].mean()) < 0.05
        assert abs(a[:, 0].std() - 1) < 0.05
        # the first Sobol coordinate is stratified: the normal scores' cdf
        # values leave no gap wider than 2/n, where independent draws leave
        # gaps of several
        u = np.sort(norm.cdf(a[:, 0]))
        assert np.max(np.diff(u)) < 2 / 1024

    def test_grid_noise_draw(self):
        mc = grid_noise_draw(False, np.random.default_rng(0), 64)
        qmc = grid_noise_draw(True, np.random.default_rng(0), 64)
        assert mc(3).shape == (2, 3, 64)
        # one draw's two calls differ, and two points of one call differ
        first = qmc(3)
        assert first.shape == (2, 3, 64)
        assert not np.array_equal(first, qmc(3))
        assert not np.array_equal(first[0, 0], first[0, 1])
        # and the same seed repeats the draw
        np.testing.assert_array_equal(first, grid_noise_draw(True, np.random.default_rng(0), 64)(3))


class TestKsCompareQmc:
    def _compare(self, **kw):
        x_gen = np.linspace(1, 2, 60)
        y_kdt = np.linspace(0, 5, 100)
        return construct_ks_compare(
            construct_generator_cond(linear_scatter),
            x_gen,
            x_gen,
            y_kdt,
            np.full(100, 0.1),
            x_obs=np.linspace(1, 2, 50),
            y_obs=np.linspace(1, 3, 50),
            y_min=0,
            y_max=5,
            **kw,
        )

    def test_reproducible_and_distinct_from_mc(self):
        qmc, mc = self._compare(qmc=True), self._compare()
        out = qmc(1.0, 0.1, 0.3, seed=3)
        assert out[0] >= 0
        assert 0 <= out[1] <= 1
        np.testing.assert_array_equal(out, qmc(1.0, 0.1, 0.3, seed=3))
        assert out[0] != mc(1.0, 0.1, 0.3, seed=3)[0]
        # the point's seed scrambles the set: another seed, another draw
        assert qmc(1.0, 0.1, 0.3, seed=4)[0] != out[0]

    def test_the_noise_comes_from_sobol(self, monkeypatch):
        import raddest.reg.constructor as constructor_module  # noqa: PLC0415

        calls = []

        def recorder(n, d, seed):
            calls.append((n, d, seed))
            return np.full((n, d), 0.5)

        monkeypatch.setattr(constructor_module, "sobol_unit_normals", recorder)
        self._compare(qmc=True)(1.0, 0.1, 0.3, seed=3)
        assert calls == [(60, 2, 3)]


class TestConstructKsCompareJaxQmc(TestConstructKsCompareJax):
    def test_qmc_route_is_reproducible_and_differs_from_mc(self):
        grid = np.array([[1.0, 0.1, 0.3], [2.0, 0.0, 0.5]])
        out = self._batch(permutations=20, qmc=True)(grid)
        assert out.shape == (2, 2)
        assert np.allclose(out[:, 1] * 21, np.round(out[:, 1] * 21))
        np.testing.assert_array_equal(out, self._batch(permutations=20, qmc=True)(grid))
        assert not np.array_equal(out, self._batch(permutations=20)(grid))
