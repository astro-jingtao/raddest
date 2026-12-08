# pylint: disable=wrong-import-position


import jax.numpy as jnp
from jax.scipy.stats import norm
import numpy as np
from numpy.polynomial.hermite import hermgauss
import pandas as pd
import pytest
from pzflow import Flow

from raddest.tools import (
    check_n_eps,
    concat,
    data_hash,
    ensure_power_of_two,
    exact_dot,
    fresh_seed,
    get_ext_w,
    get_ext_w_2d,
    get_ext_w_2d_grid,
    get_ext_w_2d_inter_grid,
    get_ext_w_2d_qgrid,
    get_ext_w_2d_qmc,
    get_ext_w_inter_grid,
    get_ext_w_qmc,
    get_p_flow,
    is_2power,
    nearest_power_of_two,
    round_to_2power,
    transform_data,
)
from raddest.transfer import NegLogPlus

avoid_heavy = False


@pytest.mark.skipif(avoid_heavy, reason="avoid heavy tests")
class TestGetPFlow:
    def test_in_batch_mode(self):
        x_obs = np.random.normal(size=2048)
        x_err = np.random.normal(size=2048)
        flow = Flow(["x_obs", "x_err"])
        flow.train(pd.DataFrame({"x_obs": x_obs, "x_err": x_err}))

        p_all = get_p_flow(flow, x_obs, x_err, batch_size=None)
        p_batch = get_p_flow(flow, x_obs, x_err, batch_size=256)
        assert p_all.shape == p_batch.shape
        # float32 batching reorders reductions; tolerance stays above that floor
        assert np.allclose(p_all, p_batch, equal_nan=True, rtol=1e-3, atol=1e-7)


class TestExtW2D:
    def test_grid(self):
        x_obs = jnp.array([0.2, 0.4])
        x_err = jnp.array([0.1, 0.2])
        y_obs = jnp.array([0.3, 0.9])
        y_err = jnp.array([0.15, 0.45])

        x_ext, y_ext, x_err_ext, y_err_ext, w = get_ext_w_2d_grid(x_obs, y_obs, x_err, y_err, 2)

        assert jnp.allclose(x_ext, jnp.array([[0.25, 0.35] * 2, [0.25, 0.35] * 2]))
        assert jnp.allclose(y_ext, jnp.array([[0.45, 0.45, 0.75, 0.75], [0.45, 0.45, 0.75, 0.75]]))

        assert jnp.allclose(x_err_ext, jnp.array([[0.1] * 4, [0.2] * 4]))
        assert jnp.allclose(y_err_ext, jnp.array([[0.15] * 4, [0.45] * 4]))

        area = 0.2 / 2 * 0.6 / 2
        for i in range(2):
            for j in range(4):
                assert jnp.isclose(
                    w[i, j],
                    area
                    * norm.pdf(x_ext[i, j], loc=x_obs[i], scale=x_err[i])
                    * norm.pdf(y_ext[i, j], loc=y_obs[i], scale=y_err[i]),
                )

    def test_qgrid(self):
        rng = np.random.default_rng(0)
        x_obs = jnp.linspace(0, 1, 1000)
        y_obs = jnp.linspace(0, 1, 1000)
        x_err = jnp.array(rng.uniform(0.05, 1.0, size=1000))
        y_err = jnp.array(rng.uniform(0.05, 1.0, size=1000))

        x_ext_q, y_ext_q, x_err_ext_q, y_err_ext_q, w_q = get_ext_w_2d_qgrid(
            x_obs, y_obs, x_err, y_err, 10
        )
        x_ext, y_ext, x_err_ext, y_err_ext, w = get_ext_w_2d_grid(x_obs, y_obs, x_err, y_err, 10)

        assert jnp.allclose(x_ext_q, x_ext)
        assert jnp.allclose(y_ext_q, y_ext)
        assert jnp.allclose(x_err_ext_q, x_err_ext)
        assert jnp.allclose(y_err_ext_q, y_err_ext)
        assert jnp.allclose(w_q, w)


class TestExtW1D:
    def test_get_ext_w_matches_formula(self):
        x_obs = jnp.array([0.0, 1.0])
        x_err = jnp.array([0.1, 0.2])
        x_ext, _x_err_ext, w = get_ext_w(5, x_obs, x_err)
        assert x_ext.shape == (2, 5)
        # first quadrature point: sqrt(2) * sig * x_0 + mu
        nodes, weights = hermgauss(5)
        assert float(x_ext[0, 0]) == pytest.approx(float(jnp.sqrt(2) * 0.1 * nodes[0]), abs=1e-6)
        assert float(w[0, 0]) == pytest.approx(weights[0] / np.sqrt(np.pi), rel=1e-5)

    def test_qmc_rounds_to_2power(self, capsys):
        x_obs = jnp.array([0.0, 1.0])
        x_err = jnp.array([0.1, 0.2])
        x_ext, _x_err_ext, w = get_ext_w_qmc(5, x_obs, x_err)
        assert "rounding to" in capsys.readouterr().out
        assert x_ext.shape == (2, 8)
        # each row of weights sums to 1
        assert float(jnp.sum(w)) == pytest.approx(2.0, rel=1e-4)

    def test_inter_grid(self):
        x_obs = jnp.array([0.0, 1.0])
        x_err = jnp.array([0.1, 0.2])
        x_ext, x_err_ext, _w = get_ext_w_inter_grid(6, x_obs, x_err)
        assert x_ext.shape == (2, 6)
        assert x_err_ext.shape == (2, 6)


class TestExtW2DVariants:
    DATA = {
        "x_obs": jnp.array([0.2, 0.4]),
        "y_obs": jnp.array([0.3, 0.9]),
        "x_err": jnp.array([0.1, 0.2]),
        "y_err": jnp.array([0.15, 0.45]),
    }

    def test_ghq_2d(self):
        d = self.DATA
        x_ext, _y_ext, _x_err_ext, _y_err_ext, w = get_ext_w_2d(
            d["x_obs"], d["y_obs"], d["x_err"], d["y_err"], 3
        )
        assert x_ext.shape == (2, 9)
        assert w.shape == (9,)

    def test_qmc_2d_rounds(self, capsys):
        d = self.DATA
        x_ext, _y_ext, _, _, w = get_ext_w_2d_qmc(d["x_obs"], d["y_obs"], d["x_err"], d["y_err"], 5)
        assert "rounding to" in capsys.readouterr().out
        assert x_ext.shape == (2, 8)
        assert float(jnp.sum(w)) == pytest.approx(1.0, rel=1e-4)

    def test_inter_grid_2d(self):
        d = self.DATA
        x_ext, _y_ext, _, _, _w = get_ext_w_2d_inter_grid(
            d["x_obs"], d["y_obs"], d["x_err"], d["y_err"], 3
        )
        assert x_ext.shape == (2, 9)

    def test_empty_input_short_circuits(self):
        # the wrapper reads args[0], so the arrays must be passed positionally
        for func in (
            get_ext_w_2d,
            get_ext_w_2d_qmc,
            get_ext_w_2d_inter_grid,
            get_ext_w_2d_grid,
            get_ext_w_2d_qgrid,
        ):
            out = func(jnp.array([]), jnp.array([]), jnp.array([]), jnp.array([]), 3)
            assert len(out) == 5
            assert all(o.size == 0 for o in out)


class TestSmallHelpers:
    def test_round_to_2power(self):
        assert round_to_2power(5) == 8
        assert round_to_2power(8) == 8

    def test_is_2power(self):
        assert is_2power(8)
        assert not is_2power(5)

    def test_nearest_power_of_two(self):
        assert nearest_power_of_two(0.5) == 1
        assert nearest_power_of_two(1) == 1
        assert nearest_power_of_two(1.5) == 2
        assert nearest_power_of_two(3) == 4
        assert nearest_power_of_two(8) == 8
        assert nearest_power_of_two(10) == 8
        assert nearest_power_of_two(20) == 16
        assert nearest_power_of_two(100) == 128
        assert nearest_power_of_two(400) == 512
        assert nearest_power_of_two(1000) == 1024
        assert nearest_power_of_two(8000) == 8192
        assert nearest_power_of_two(10000) == 8192
        assert nearest_power_of_two(160000) == 131072
        for bad in (0, -4):
            with pytest.raises(ValueError, match="x must be positive"):
                nearest_power_of_two(bad)

    def test_ensure_power_of_two(self, capsys):
        assert ensure_power_of_two(1) == 1
        assert ensure_power_of_two(2**20) == 2**20
        assert capsys.readouterr().out == ""
        assert ensure_power_of_two(5) == 8
        assert "n=5 is not a power of 2, rounding to 8" in capsys.readouterr().out
        assert ensure_power_of_two(100, name="n_points") == 128
        assert "n_points=100 is not a power of 2, rounding to 128" in capsys.readouterr().out
        with pytest.raises(ValueError, match="n_points must be at least 1"):
            ensure_power_of_two(0, name="n_points")

    def test_check_n_eps(self):
        assert check_n_eps(1) == 1
        assert check_n_eps(np.int64(3)) == 3
        for bad in (0, -2, True, 1.5):
            with pytest.raises(ValueError, match="n_eps must be a positive integer"):
                check_n_eps(bad)

    def test_concat_skips_empty(self):
        a = jnp.array([1.0, 2.0])
        b = jnp.array([])
        c = jnp.array([3.0])
        np.testing.assert_allclose(np.asarray(concat(a, b, c)), [1, 2, 3])

    def test_transform_data_applies_transfer(self):
        x = jnp.array([1.0, 2.0])
        x_err = jnp.array([0.1, 0.1])
        u, v = transform_data(x, x_err, NegLogPlus(), [1.5, 0.1])
        assert u.shape == x.shape
        assert v.shape == x_err.shape

    def test_fresh_seed_draws_a_new_value_every_call(self):
        # 16 draws from 2**31 - 1 values collide with probability 6e-8
        assert len({fresh_seed() for _ in range(16)}) == 16

    def test_data_hash_follows_the_numbers_not_the_layout(self):
        x = np.array([1.0, 2.0, 3.0])
        assert data_hash(x, x) == data_hash(x.astype(np.float32), [1, 2, 3])
        assert data_hash(x) != data_hash(x[::-1])
        assert data_hash(x) != data_hash(x, x)
        assert data_hash(x) != data_hash(x.reshape(3, 1))


class TestQmcSeeds:
    def test_seed_fixes_the_scramble(self):
        x_obs = np.array([0.0, 1.0, 2.0])
        x_err = np.array([0.1, 0.2, 0.3])
        y_obs = x_obs + 1.0
        y_err = x_err
        a = get_ext_w_qmc(8, x_obs, x_err, seed=1)
        b = get_ext_w_qmc(8, x_obs, x_err, seed=1)
        c = get_ext_w_qmc(8, x_obs, x_err, seed=2)
        np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))
        assert not np.array_equal(np.asarray(a[0]), np.asarray(c[0]))
        a2 = get_ext_w_2d_qmc(x_obs, y_obs, x_err, y_err, 8, seed=1)
        b2 = get_ext_w_2d_qmc(x_obs, y_obs, x_err, y_err, 8, seed=1)
        c2 = get_ext_w_2d_qmc(x_obs, y_obs, x_err, y_err, 8, seed=2)
        np.testing.assert_array_equal(np.asarray(a2[0]), np.asarray(b2[0]))
        assert not np.array_equal(np.asarray(a2[1]), np.asarray(c2[1]))


def test_transform_data_none_passthrough():
    x = jnp.array([1.0, 2.0])
    x_err = jnp.array([0.1, 0.1])
    u, v = transform_data(x, x_err, None, None)
    assert u is x
    assert v is x_err


def test_exact_dot_is_float32_exact():
    # a long float32 product against the float64 reference: float32 roundoff
    # leaves a relative error near 1e-6, a reduced device default (TF32)
    # would leave 1e-3
    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, 4096)).astype(np.float32)
    b = rng.normal(size=(4096, 64)).astype(np.float32)
    reference = a.astype(np.float64) @ b.astype(np.float64)
    relative_error = np.linalg.norm(np.asarray(exact_dot(a, b)) - reference)
    relative_error /= np.linalg.norm(reference)
    assert relative_error < 1e-5
