import ast
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.stats import chi2 as scipy_chi2, spearmanr

from raddest.reg import energy
from raddest.reg.constructor import construct_generator_cond
from raddest.reg.energy import (
    EnergyLoss,
    _assemble_pvalue,
    _energy_distance_u_jax,
    _masked_energy_stats_numpy,
    construct_energy_compare,
    construct_energy_compare_jax,
    construct_energy_loss,
    energy_distance_jax,
    energy_distance_numpy,
    energy_null,
    energy_test,
    energy_test_jax,
    match_y_err_jax,
    permutation_resolution,
)

# Tolerances calibrated above the measured float32 noise floor of the
# squared-norm identity vs direct cdist (worst observed ~5e-5 relative).
RTOL_JAX = 1e-3
RTOL_NUMPY = 1e-12


def make_samples(seed=42, n_x=200, n_y=150, shift=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_x, 2)) + shift
    y = rng.normal(size=(n_y, 2))
    return x, y


# Reference statistics of the make_samples pairs, recorded from the reference
# implementation the energy statistic was calibrated against (pted 1.4.1);
# the header of the file carries the exact generating recipe.
with open(
    os.path.join(os.path.dirname(__file__), os.pardir, "data", "energy_reference_pted.json")
) as _f:
    REFERENCE = json.load(_f)


class TestEnergyDistanceParity:
    """The statistic against the recorded reference values."""

    def test_numpy_matches_reference_statistic(self):
        x, y = make_samples(shift=0.3)
        assert energy_distance_numpy(x, y) == pytest.approx(
            REFERENCE["statistic_shift_0.3"], rel=RTOL_NUMPY
        )

    def test_jax_matches_numpy(self):
        x, y = make_samples(shift=0.3)
        e_jax = float(
            energy_distance_jax(
                jnp.asarray(x, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.float32)
            )
        )
        assert e_jax == pytest.approx(energy_distance_numpy(x, y), rel=RTOL_JAX, abs=1e-4)

    def test_jax_matches_reference_same_distribution(self):
        x, y = make_samples()
        e_jax = float(
            energy_distance_jax(
                jnp.asarray(x, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.float32)
            )
        )
        assert e_jax == pytest.approx(REFERENCE["statistic_shift_0.0"], rel=RTOL_JAX, abs=1e-4)

    def test_zero_for_identical_samples(self):
        x = np.random.default_rng(1).normal(size=(50, 2))
        e = float(
            energy_distance_jax(
                jnp.asarray(x, dtype=jnp.float32), jnp.asarray(x, dtype=jnp.float32)
            )
        )
        assert e == pytest.approx(0.0, abs=1e-4)

    def test_u_statistic_close_to_v_statistic(self):
        x, y = make_samples(shift=0.3)
        e_u = float(
            _energy_distance_u_jax(
                jnp.asarray(x, dtype=jnp.float32), jnp.asarray(y, dtype=jnp.float32)
            )
        )
        assert e_u == pytest.approx(energy_distance_numpy(x, y), rel=5e-2, abs=5e-2)

    def test_u_statistic_is_differentiable(self):
        x = jnp.asarray(np.random.default_rng(2).normal(size=(30, 2)), dtype=jnp.float32)
        y = 0.5 * x + jnp.asarray(np.random.default_rng(3).normal(size=(30, 2)), dtype=jnp.float32)

        def shift_y(theta):
            return _energy_distance_u_jax(x, y + theta)

        grad = jax.grad(shift_y)(jnp.asarray(0.3, dtype=jnp.float32))
        assert jnp.isfinite(grad)
        assert float(jnp.abs(grad)) > 0


class TestEnergyDistanceErrors:
    def test_feature_shape_mismatch(self):
        with pytest.raises(ValueError, match="feature shape"):
            energy_distance_jax(jnp.zeros((10, 2)), jnp.zeros((10, 3)))
        with pytest.raises(ValueError, match="feature shape"):
            energy_distance_numpy(np.zeros((10, 2)), np.zeros((10, 3)))


class TestEnergyTest:
    def test_same_distribution_gives_large_p(self):
        x, y = make_samples(n_x=300, n_y=300)
        _, p = energy_test(x, y, permutations=200, rng=np.random.default_rng(0))
        assert p > 0.05

    def test_shifted_distribution_gives_small_p(self):
        x, y = make_samples(n_x=300, n_y=300, shift=1.0)
        _, p = energy_test(x, y, permutations=200, rng=np.random.default_rng(0))
        assert p < 0.05

    def test_statistic_increases_with_shift(self):
        rng = np.random.default_rng(7)
        y = rng.normal(size=(200, 2))
        e_small = energy_test(y + 0.1, y + 0.5, permutations=10, rng=rng)[0]
        e_large = energy_test(y + 0.1, y + 2.0, permutations=10, rng=rng)[0]
        assert e_large > e_small

    def test_p_value_resolution(self):
        x, y = make_samples(shift=5.0, n_x=100, n_y=100)
        _, p = energy_test(x, y, permutations=99, rng=np.random.default_rng(0))
        assert p == pytest.approx(1.0 / 100)

    def test_input_validation(self):
        with pytest.raises(ValueError, match="at least 2D"):
            energy_test(np.zeros(10), np.zeros((10, 2)))
        with pytest.raises(ValueError, match="feature shape"):
            energy_test(np.zeros((10, 2)), np.zeros((10, 3)))
        with pytest.raises(ValueError, match="NaN or Inf"):
            energy_test(np.full((10, 2), np.nan), np.zeros((10, 2)))

    def test_masked_stats_match_reindexed_block_sums(self):
        # the mask quadratic form and the block sums of the re-indexed matrix
        # are the same statistic for the same split
        x, y = make_samples(n_x=37, n_y=53, shift=0.3)
        z = np.concatenate([x, y])
        d = cdist(z, z)
        split = np.zeros(len(z))
        split[:37] = 1.0
        masks = np.random.default_rng(1).permuted(np.broadcast_to(split, (20, len(z))), axis=1)
        expected = []
        for mask in masks:
            sel = mask.astype(bool)
            expected.append(
                2 * d[np.ix_(sel, ~sel)].sum() / (37 * 53)
                - d[np.ix_(sel, sel)].sum() / 37**2
                - d[np.ix_(~sel, ~sel)].sum() / 53**2
            )
        np.testing.assert_allclose(
            _masked_energy_stats_numpy(d, 37, masks), expected, rtol=RTOL_NUMPY, atol=1e-14
        )

    def test_masked_stat_of_observed_split_is_the_statistic(self):
        x, y = make_samples(n_x=37, n_y=53, shift=0.3)
        z = np.concatenate([x, y])
        d = cdist(z, z)
        m0 = np.zeros((1, len(z)))
        m0[0, :37] = 1.0
        assert _masked_energy_stats_numpy(d, 37, m0)[0] == pytest.approx(
            energy_distance_numpy(x, y), rel=RTOL_NUMPY
        )

    def test_permutation_block_size_does_not_change_the_result(self, monkeypatch):
        x, y = make_samples(n_x=300, n_y=400, shift=0.3)
        res_one_block = energy_test(x, y, permutations=500, rng=np.random.default_rng(5))
        monkeypatch.setattr(energy, "_PERM_BLOCK_BYTES", 2**16)
        res_many_blocks = energy_test(x, y, permutations=500, rng=np.random.default_rng(5))
        assert res_many_blocks[0] == pytest.approx(res_one_block[0], rel=RTOL_NUMPY)
        assert res_many_blocks[1] == res_one_block[1]


class TestEnergyTestTwoTailed:
    """Two-tailed mode: the p-value doubles the smaller tail (capped at the
    permutation count) and the overfit flag is the lower-tail rejection at
    level alpha."""

    @staticmethod
    def _force_permuted(monkeypatch, permuted) -> None:
        monkeypatch.setattr(
            energy,
            "_permuted_energy_stats",
            lambda d, nx, permutations, rng: np.asarray(permuted, dtype=float),
        )

    def test_counts_to_pvalue_and_flag(self, monkeypatch):
        x, y = make_samples(n_x=50, n_y=50)
        P = 99
        kwargs = {"permutations": P, "rng": np.random.default_rng(0)}
        # observed above 79 of 99 permuted statistics
        self._force_permuted(monkeypatch, [-1.0] * 79 + [5.0] * 20)
        stat, p, overfit = energy_test(x, y, two_tailed=True, **kwargs)
        assert stat == pytest.approx(energy_distance_numpy(x, y))
        assert p == pytest.approx((1 + 2 * 20) / (1 + P))
        assert overfit is False
        assert energy_test(x, y, **kwargs) == (
            pytest.approx(stat),
            pytest.approx((1 + 20) / (1 + P)),
        )
        # both tails sizable
        self._force_permuted(monkeypatch, [-1.0] * 49 + [5.0] * 50)
        _, p, overfit = energy_test(x, y, two_tailed=True, **kwargs)
        assert p == pytest.approx((1 + 2 * 49) / (1 + P))
        assert overfit is False
        # observed at the bottom of the null: the overfit flag
        self._force_permuted(monkeypatch, [5.0] * P)
        _, p, overfit = energy_test(x, y, two_tailed=True, **kwargs)
        assert p == pytest.approx(1 / (1 + P))
        assert overfit is True
        # ties count in both tails: the doubled tail is capped at P
        self._force_permuted(monkeypatch, [energy_distance_numpy(x, y)] * P)
        _, p, overfit = energy_test(x, y, two_tailed=True, **kwargs)
        assert p == pytest.approx(1.0)
        assert overfit is False

    def test_flag_follows_alpha(self, monkeypatch):
        x, y = make_samples(n_x=50, n_y=50)
        # lower-tail p-value (1 + 9) / (1 + 99) = 0.1
        self._force_permuted(monkeypatch, [-1.0] * 9 + [5.0] * 90)
        assert energy_test(x, y, permutations=99, two_tailed=True, alpha=0.05)[2] is False
        assert energy_test(x, y, permutations=99, two_tailed=True, alpha=0.1)[2] is True

    def test_alpha_validated_in_two_tailed_mode(self):
        x, y = make_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="alpha"):
            energy_test(x, y, two_tailed=True, alpha=1.0)
        energy_test(x, y, alpha=1.0)  # unused one-tailed: accepted

    def test_too_few_permutations_for_alpha_warns(self, monkeypatch):
        x, y = make_samples(n_x=20, n_y=20)
        # the smallest lower-tail p-value is 1 / (1 + P): at alpha = 0.05 the
        # flag can fire from P = 19 on; below that it cannot, even when every
        # permuted statistic is larger, and a warning says so
        self._force_permuted(monkeypatch, [5.0] * 30)
        with pytest.warns(UserWarning, match=r"permutations=18 .*>= 19"):
            _, _, overfit = energy_test(
                x, y, permutations=18, two_tailed=True, rng=np.random.default_rng(0)
            )
        assert overfit is False
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, _, overfit = energy_test(
                x, y, permutations=19, two_tailed=True, rng=np.random.default_rng(0)
            )
            assert overfit is True
            # one-tailed mode computes no flag: no requirement on P
            energy_test(x, y, permutations=1)
        # the bound follows alpha: alpha = 0.1 needs P >= 9
        with pytest.warns(UserWarning, match=r"permutations=8 .*>= 9"):
            energy_test(x, y, permutations=8, two_tailed=True, alpha=0.1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            energy_test(x, y, permutations=9, two_tailed=True, alpha=0.1)

    def test_identical_samples_flag_overfit(self):
        x, _ = make_samples(n_x=120, n_y=120)
        stat, p, overfit = energy_test(
            x, x, permutations=200, rng=np.random.default_rng(0), two_tailed=True
        )
        assert stat == pytest.approx(0.0, abs=1e-12)
        assert p == pytest.approx(1 / 201)
        assert overfit is True
        # chunked mode compares random sub-samples, so even an identical pair
        # has a non-zero statistic and only a weak lower-tail signal: assert
        # the plumbing, not the flag
        stat, p, overfit = energy_test(
            x,
            x,
            permutations=200,
            rng=np.random.default_rng(0),
            chunk_size=50,
            chunk_iter=5,
            two_tailed=True,
        )
        assert stat >= 0
        assert 0 < p <= 1
        assert isinstance(overfit, bool)

    def test_shifted_samples_small_p_no_overfit(self):
        x, y = make_samples(n_x=300, n_y=300, shift=1.0)
        _, p, overfit = energy_test(
            x, y, permutations=200, rng=np.random.default_rng(0), two_tailed=True
        )
        assert p == pytest.approx(1 / 201)
        assert overfit is False

    def test_overfit_flag_false_positive_rate_under_null(self):
        # under H0 the lower tail rejects at level alpha; 100 replicates give
        # a binomial sd of about 2 percentage points
        rng = np.random.default_rng(3)
        flagged = 0
        for _ in range(100):
            x = rng.normal(size=(100, 2))
            y = rng.normal(size=(100, 2))
            flagged += energy_test(x, y, permutations=99, rng=rng, two_tailed=True)[2]
        assert 0 <= flagged <= 12


class TestPermutationResolution:
    """``permutation_resolution``: the p-value floor and step of a permutation
    count, and the smallest count reaching a level, against the test itself."""

    def test_given_permutations(self):
        one = permutation_resolution(permutations=200)
        assert one.permutations == 200
        assert one.p_min == pytest.approx(1 / 201)
        assert one.step == pytest.approx(1 / 201)
        two = permutation_resolution(permutations=200, two_tailed=True)
        assert two.p_min == pytest.approx(1 / 201)
        assert two.step == pytest.approx(2 / 201)
        assert permutation_resolution(permutations=0).p_min == 1.0

    @pytest.mark.parametrize(
        ("alpha", "count"),
        [
            (0.05, 19),
            (0.1, 9),
            (0.02, 49),
            (1 / 49, 48),
            # one ulp below 0.2: 1 / alpha rounds to 5, and 1 / 5 is above alpha
            (math.nextafter(0.2, 0), 5),
            (0.5, 1),
            (0.999, 1),
            (1e-3, 999),
        ],
    )
    def test_given_alpha(self, alpha, count):
        res = permutation_resolution(alpha=alpha)
        assert res.permutations == count
        assert res.p_min <= alpha
        if count > 0:
            # one permutation fewer cannot reach alpha
            assert 1 / count > alpha

    def test_alpha_count_is_the_same_in_both_modes(self):
        one = permutation_resolution(alpha=0.05)
        two = permutation_resolution(alpha=0.05, two_tailed=True)
        assert one.permutations == two.permutations == 19
        assert two.p_min == pytest.approx(0.05)
        assert two.step == pytest.approx(0.1)

    def test_matches_the_attainable_p_values(self, monkeypatch):
        x, y = make_samples(n_x=20, n_y=20)
        P = 9
        res_one = permutation_resolution(permutations=P)
        res_two = permutation_resolution(permutations=P, two_tailed=True)
        # observed above every permuted statistic: the smallest p-value
        monkeypatch.setattr(energy, "_permuted_energy_stats", lambda *args: np.full(P, -1.0))
        assert energy_test(x, y, permutations=P)[1] == pytest.approx(res_one.p_min)
        with pytest.warns(UserWarning, match="cannot raise the overfit flag"):
            p_two = energy_test(x, y, permutations=P, two_tailed=True)[1]
        assert p_two == pytest.approx(res_two.p_min)
        # one permuted statistic at or above the observed: one-tailed p moves
        # by its step, two-tailed by twice the tail count = its step
        monkeypatch.setattr(energy, "_permuted_energy_stats", lambda *args: np.r_[-1.0, 5.0])
        assert energy_test(x, y, permutations=2)[1] == pytest.approx(
            permutation_resolution(permutations=2).p_min
            + permutation_resolution(permutations=2).step
        )
        with pytest.warns(UserWarning, match="cannot raise the overfit flag"):
            p_two = energy_test(x, y, permutations=2, two_tailed=True)[1]
        assert p_two == pytest.approx(
            permutation_resolution(permutations=2, two_tailed=True).p_min
            + permutation_resolution(permutations=2, two_tailed=True).step
        )

    def test_input_validation(self):
        with pytest.raises(ValueError, match="exactly one"):
            permutation_resolution()
        with pytest.raises(ValueError, match="exactly one"):
            permutation_resolution(permutations=10, alpha=0.05)
        with pytest.raises(ValueError, match="alpha"):
            permutation_resolution(alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            permutation_resolution(alpha=0.0)
        with pytest.raises(ValueError, match="non-negative"):
            permutation_resolution(permutations=-1)

    def test_keyword_only(self):
        with pytest.raises(TypeError, match="positional"):
            permutation_resolution(10)

    def test_pvalue_assembly_does_not_check_the_count(self):
        # the requirement on permutations is checked by the public tests, not
        # by the p-value formula: with too few permutations the flag is False
        # and no warning comes from the assembly itself
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # every permuted statistic above the observed one (count_ge = P,
            # count_le = 0): the deepest lower tail the count allows
            assert _assemble_pvalue(0.0, 18, 0, permutations=18, two_tailed=True, alpha=0.05) == (
                0.0,
                1 / 19,
                False,
            )
            assert _assemble_pvalue(0.0, 19, 0, permutations=19, two_tailed=True, alpha=0.05) == (
                0.0,
                1 / 20,
                True,
            )


class TestFreshSeedsByDefault:
    """``seed=None`` (the default) draws fresh randomness on every use."""

    def test_energy_test_jax_default_seed_is_fresh(self, monkeypatch):
        x, y = make_samples(n_x=60, n_y=60)
        # With 50 permutations the p-value takes 51 values and two
        # independent draws of this sample collide on one of them about 8% of
        # the time, so freshness is checked through the seeds the default
        # resolves to (one per call) rather than by comparing the p-values.
        seeds = iter([11, 12])
        monkeypatch.setattr(energy, "fresh_seed", lambda: next(seeds))
        unseeded = [energy_test_jax(x, y, permutations=50) for _ in range(2)]
        seeded = [energy_test_jax(x, y, permutations=50, seed=s) for s in (11, 12)]
        for (stat_u, p_u), (stat_s, p_s) in zip(unseeded, seeded):
            assert stat_u == stat_s
            assert p_u == p_s
        stat_c, p_c = energy_test_jax(x, y, permutations=50, seed=0)
        stat_d, p_d = energy_test_jax(x, y, permutations=50, seed=0)
        assert (stat_c, p_c) == (stat_d, p_d)

    def test_jax_grid_compare_default_seed_is_fresh(self):
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = make_energy_grid_inputs()
        params = np.array([[3.0, 1.0, 0.6]])

        def make():
            return construct_energy_compare_jax(
                lambda x, params, eps: params[0] * x + params[1] + params[2] * eps[0],
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                permutations=20,
            )

        assert make()(params)[0, 0] != make()(params)[0, 0]

        def make_seeded(seed):
            return construct_energy_compare_jax(
                lambda x, params, eps: params[0] * x + params[1] + params[2] * eps[0],
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                permutations=20,
                seed=seed,
            )

        # every call draws a fresh noise block from the closure's seeded
        # stream, so two calls of one closure differ and two closures built
        # with the same seed replay the same sequence
        compare = make_seeded(0)
        first, second = compare(params), compare(params)
        assert first[0, 0] != second[0, 0]
        replay = make_seeded(0)
        np.testing.assert_array_equal(replay(params), first)
        np.testing.assert_array_equal(replay(params), second)


class TestFloat64Route:
    """The jax energy paths compute in float32 by default and follow the
    inputs' dtype under jax's 64-bit mode."""

    def test_float32_by_default(self):
        # the suite runs with jax's 64-bit mode off: float64 input is
        # computed in float32, exactly for the near-coincident pair
        # (30, 30) / (30.01, 30.01) (the squared-norm identity cancelled here)
        assert not jax.config.jax_enable_x64
        assert energy._as_jax_float(np.zeros(3)).dtype == np.float32
        assert energy._as_jax_float(np.zeros(3, dtype=np.int64)).dtype == np.float32
        sq = energy._jax_cdist_sq(jnp.asarray([[30.0, 30.0]]), jnp.asarray([[30.01, 30.01]]))
        assert sq.dtype == np.float32
        assert float(sq[0, 0]) == pytest.approx(2e-4, rel=1e-3)

    def test_x64_mode_computes_in_float64(self):
        # jax's 64-bit mode must be on before jax is imported, so the check
        # runs in a fresh interpreter (on CPU: this process holds the GPU);
        # the scale invariance of the sandwich rides along: in float32 the
        # Hessian carries about 1e-3 relative noise, amplified by its inverse
        script = textwrap.dedent(
            """
            import numpy as np
            from scipy.spatial.distance import cdist
            from raddest.reg.energy import EnergyLoss, _jax_cdist_sq, energy_test_jax
            import jax.numpy as jnp
            sq = _jax_cdist_sq(jnp.asarray([[30.0, 30.0]]), jnp.asarray([[30.01, 30.01]]))
            assert sq.dtype == np.float64 and abs(float(sq[0, 0]) / 2e-4 - 1) < 1e-9
            rng = np.random.default_rng(0)
            x, y = rng.normal(size=(50, 2)), rng.normal(size=(60, 2)) + 0.5
            stat, p = energy_test_jax(x, y, permutations=50, seed=0)
            z = np.concatenate([x, y]); d = cdist(z, z); nx = 50
            ref = 2 * d[:nx, nx:].mean() - d[:nx, :nx].mean() - d[nx:, nx:].mean()
            assert abs(stat / ref - 1) < 1e-10
            loss = EnergyLoss(
                func_x2y_jax=lambda x, params, eps: params[0] * x + params[1] + params[2] * eps[0],
                x_obs=x[:, 0], y_obs=x[:, 1], x_gen=y[:, 0], x_obs_gen=y[:, 0],
                y_kdt=y[:, 1], y_err_kdt=np.full(60, 0.1), seed=0,
            )
            value, grad = loss.value_and_grad(jnp.asarray([1.0, 0.5, 0.1]))
            assert value.dtype == jnp.float64 and np.all(np.isfinite(grad))
            # a common scale factor scales the Hessian and the scores alike:
            # the sandwich is invariant where the arithmetic noise is negligible
            p = jnp.asarray([1.0, 0.5, 0.1])
            loss_c = EnergyLoss(
                func_x2y_jax=lambda x, params, eps: params[0] * x + params[1] + params[2] * eps[0],
                x_obs=x[:, 0], y_obs=x[:, 1], x_gen=y[:, 0], x_obs_gen=y[:, 0],
                y_kdt=y[:, 1], y_err_kdt=np.full(60, 0.1), seed=0, scale=[2.5, 2.5],
            )
            np.testing.assert_allclose(loss_c(p), 2.5 * loss(p), rtol=1e-12)
            np.testing.assert_allclose(loss_c.hessian(p), 2.5 * loss.hessian(p), rtol=1e-9)
            np.testing.assert_allclose(loss_c.sandwich(p).cov, loss.sandwich(p).cov, rtol=1e-9)
            print("ok")
            """
        )
        env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
        run = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        assert "ok" in run.stdout


class TestEnergyTestScale:
    """``scale``: per-feature multipliers applied to both samples before the
    distances; only the relative weights matter."""

    def test_validation(self):
        x, y = make_samples(n_x=20, n_y=20)
        for bad in [
            np.ones(3),
            1.0,
            np.array([1.0, 0.0]),
            np.array([1.0, -1.0]),
            np.array([1.0, np.nan]),
        ]:
            with pytest.raises(ValueError, match="scale"):
                energy_test(x, y, permutations=20, scale=bad)
            with pytest.raises(ValueError, match="scale"):
                energy_test_jax(x, y, permutations=20, scale=bad, seed=0)

    def test_unit_scale_is_identity_and_a_uniform_scale_keeps_the_p_value(self):
        x, y = make_samples(n_x=300, n_y=300, shift=0.3)
        stat, p = energy_test(x, y, permutations=200, rng=np.random.default_rng(0))
        stat_unit, p_unit = energy_test(
            x, y, permutations=200, rng=np.random.default_rng(0), scale=[1.0, 1.0]
        )
        assert stat_unit == pytest.approx(stat, rel=1e-12)
        assert p_unit == p
        # every distance scales by the common factor, so the statistic scales
        # with it and the permuted statistics scale with the observed one
        stat_c, p_c = energy_test(
            x, y, permutations=200, rng=np.random.default_rng(0), scale=[2.0, 2.0]
        )
        assert stat_c == pytest.approx(2 * stat, rel=1e-12)
        assert p_c == p
        stat_j, p_j = energy_test_jax(x, y, permutations=200, seed=3)
        stat_jc, p_jc = energy_test_jax(x, y, permutations=200, seed=3, scale=[2.0, 2.0])
        assert stat_jc == pytest.approx(2 * stat_j, rel=RTOL_JAX, abs=2e-4)
        assert p_jc == p_j

    def test_scale_decides_which_feature_is_tested(self):
        # feature 0 carries 100 units of noise, feature 1 a shift of 0.5:
        # unscaled, the distance is noise on feature 0 and the shift is missed
        # in most draws; weighting feature 1 up against feature 0 (feature 0
        # down to unit noise) makes it visible in every draw
        p_raw, p_scaled = [], []
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=(400, 2)) * [100.0, 1.0]
            y = rng.normal(size=(400, 2)) * [100.0, 1.0] + [0.0, 0.5]
            _, p = energy_test(x, y, permutations=200, rng=np.random.default_rng(0))
            p_raw.append(p)
            _, p = energy_test(
                x, y, permutations=200, rng=np.random.default_rng(0), scale=[0.01, 1.0]
            )
            p_scaled.append(p)
        assert np.median(p_raw) > 0.05
        assert p_scaled == pytest.approx([1 / 201] * 3)

    def test_unit_variance_preset_is_the_pooled_std(self):
        # the preset is 1 / std of the pooled sample, computed inside the
        # test in float64: identical to passing that vector, in both backends
        x, y = make_samples(n_x=300, n_y=300, shift=0.3)
        pooled_std = np.std(np.concatenate([x, y], axis=0), axis=0)
        stat, p = energy_test(
            x, y, permutations=200, rng=np.random.default_rng(0), scale="unit_variance"
        )
        stat_e, p_e = energy_test(
            x, y, permutations=200, rng=np.random.default_rng(0), scale=1 / pooled_std
        )
        assert stat == stat_e
        assert p == p_e
        stat_j, p_j = energy_test_jax(x, y, permutations=200, seed=3, scale="unit_variance")
        stat_je, p_je = energy_test_jax(x, y, permutations=200, seed=3, scale=1 / pooled_std)
        # the jax path takes the std of the float32 arrays: 1e-5 on the statistic
        # float32 rounding of the statistic: the energy distance is a small
        # difference of means of O(1) distances, which amplifies the 1e-7
        # rounding of the two scale vectors (float32 std against float64)
        assert stat_j == pytest.approx(stat_je, rel=5e-5)
        assert p_j == p_je
        np.testing.assert_allclose((np.concatenate([x, y]) / pooled_std).std(axis=0), 1.0)

    def test_preset_validation(self):
        x, y = make_samples(n_x=20, n_y=20)
        for bad in ("standardize", "unit-variance"):
            with pytest.raises(ValueError, match="unit_variance"):
                energy_test(x, y, permutations=20, scale=bad)
            with pytest.raises(ValueError, match="unit_variance"):
                energy_test_jax(x, y, permutations=20, scale=bad, seed=0)
        x_c, y_c = x.copy(), y.copy()
        x_c[:, 0] = y_c[:, 0] = 1.0
        with pytest.raises(ValueError, match="zero variance"):
            energy_test(x_c, y_c, permutations=20, scale="unit_variance")
        with pytest.raises(ValueError, match="zero variance"):
            energy_test_jax(x_c, y_c, permutations=20, scale="unit_variance", seed=0)


class TestEnergyNull:
    """The closed-form permutation null: exact first two moments on every
    split, the laws tracking the permutation p-value on a ridge, the spectral
    diagnostics, and the exact quadratic form against its one-term special
    case and Monte Carlo."""

    @staticmethod
    def _ridge(n, b, rng) -> np.ndarray:
        x = rng.uniform(0.1, 10, n)
        y = 10 ** (1.3 * np.log10(x) + b + rng.normal(0, 0.2, n))
        return np.stack([x, y], 1)

    def test_moments_are_exact_over_every_split(self):
        # 8 pooled points, 4 in the first sample: all 70 splits enumerated
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(4, 2)), rng.normal(size=(4, 2)) + 0.5
        null = energy_null(x, y, law="rank_one")
        z = np.concatenate([x, y])
        d = cdist(z, z)
        stats = []
        for first in itertools.combinations(range(8), 4):
            a = np.isin(np.arange(8), first)
            s_xx = d[np.ix_(a, a)].sum()
            s_yy = d[np.ix_(~a, ~a)].sum()
            s_xy = d[np.ix_(a, ~a)].sum()
            stats.append(2 * s_xy / 16 - s_xx / 16 - s_yy / 16)
        stats = np.array(stats)
        np.testing.assert_allclose(null.mean, stats.mean(), rtol=1e-12)
        np.testing.assert_allclose(null.sd, stats.std(), rtol=1e-12)
        assert null.z == pytest.approx((null.stat - null.mean) / null.sd)
        assert null.p == null.p_rank_one
        assert null.p == pytest.approx(float(scipy_chi2.sf(1 + np.sqrt(2) * null.z, 1)))
        assert null.law == "rank_one"
        assert null.skew is None
        assert null.kurtosis is None
        assert null.p_three_moment is None

    def test_moments_match_the_permutation_null_and_the_law_tracks_its_p_value(self):
        # regression plane (a ridge): the closed-form mean and sd of the
        # statistic match 2000 permutations to the Monte Carlo error, and the
        # rank-one law's p-value ranks the grid exactly as the permutation
        # p-value does within the permutation floor while resolving below it
        rng = np.random.default_rng(1)
        data = self._ridge(1000, 0.1, rng)
        rows = []
        for shift in np.concatenate([[0.0, 0.0, 0.0], np.linspace(0.02, 0.2, 12)]):
            gen = self._ridge(1000, 0.1 + shift, rng)
            null = energy_null(data, gen, law="rank_one")
            stat, p_perm = energy_test(data, gen, permutations=2000, rng=np.random.default_rng(0))
            assert stat == pytest.approx(null.stat, rel=1e-12)
            rows.append((shift, null.mean, null.sd, null.z, null.p, p_perm))
        rows = np.array(rows)
        resolvable = (rows[:, 5] < 0.5) & (rows[:, 5] > 1 / 2001)
        assert resolvable.sum() >= 3
        assert spearmanr(rows[resolvable, 4], rows[resolvable, 5])[0] == pytest.approx(1.0)
        floored = rows[:, 5] <= 1 / 2001
        assert floored.sum() >= 5
        assert np.all(rows[floored, 4] < 1 / 2001)  # the law resolves below the floor
        assert np.all(np.diff(rows[floored, 4][np.argsort(rows[floored, 0])]) < 0)

    def test_moments_match_the_permutation_null(self):
        rng = np.random.default_rng(5)
        data = self._ridge(400, 0.1, rng)
        gen = self._ridge(600, 0.1, rng)
        null = energy_null(data, gen, law="rank_one")
        z = np.concatenate([data, gen])
        d = cdist(z, z)
        n, nx = len(z), len(data)
        masks = np.zeros((20000, n))
        for j in range(len(masks)):
            masks[j, rng.choice(n, nx, replace=False)] = 1.0
        left = masks @ d
        s_xx = (left * masks).sum(axis=1)
        s_xy = (left * (1 - masks)).sum(axis=1)
        s_yy = d.sum() - s_xx - 2 * s_xy
        stats = 2 * s_xy / (nx * (n - nx)) - s_xx / nx**2 - s_yy / (n - nx) ** 2
        np.testing.assert_allclose(
            null.mean, stats.mean(), rtol=3 * stats.std() / stats.mean() / np.sqrt(2 * len(stats))
        )
        np.testing.assert_allclose(null.sd, stats.std(ddof=1), rtol=0.02)

    def test_three_moment_law_is_the_chi2_of_the_null_skewness(self):
        rng = np.random.default_rng(11)
        x, y = rng.normal(size=(200, 2)), rng.normal(size=(200, 2)) + 0.4
        null = energy_null(x, y, law="three_moment")
        d_eff = null.d_eff
        assert null.law == "three_moment"
        assert null.d_eff == pytest.approx(8 / null.skew**2, rel=1e-12)
        assert null.p == null.p_three_moment
        assert null.p == pytest.approx(
            float(scipy_chi2.sf(d_eff + np.sqrt(2 * d_eff) * null.z, d_eff))
        )
        # the spectral moments: S2 is the sum of squared entries of the
        # centered matrix; S3 and S4 match the float64 eigenvalues of it
        d = cdist(np.concatenate([x, y]), np.concatenate([x, y]))
        row = d.mean(axis=1)
        a = -(d - row[:, None] - row[None, :] + d.mean())
        lam = np.linalg.eigvalsh(a)
        s2, s3, s4 = energy._spectrum_moments(a)
        np.testing.assert_allclose(s2, np.sum(lam**2), rtol=1e-5)
        np.testing.assert_allclose(s3, np.sum(lam**3), rtol=1e-4)
        np.testing.assert_allclose(s4, np.sum(lam**4), rtol=1e-4)
        assert null.kurtosis == pytest.approx(12 * s4 / s2**2)
        # no spectrum yet: the quadratic-form fields stay empty
        assert null.p_quadratic is None
        assert null.quadratic_exact is None
        assert null.top_share is None

    def test_quadratic_form_is_exact_for_one_term_and_tracks_monte_carlo(self):
        # one term: Q = (Z^2 - 1) / sqrt(2) is a shifted, scaled chi2_1
        one = np.array([1 / np.sqrt(2)])
        for z in (-1.0, 0.5, 3.0, 6.0, 9.0):
            expected = float(scipy_chi2.sf(1 + np.sqrt(2) * z, 1))
            p, exact = energy._qf_sf(z, one)
            assert p == pytest.approx(expected, rel=1e-6, abs=1e-12)
            assert exact is True
        # two terms against 4e6 Monte-Carlo draws
        mu = np.array([0.6, 0.1]) / np.sqrt(2 * (0.6**2 + 0.1**2))
        rng = np.random.default_rng(13)
        draws = (rng.standard_normal((4_000_000, 2)) ** 2 - 1) @ mu
        for z in (1.0, 3.0, 4.5):
            mc = (draws > z).mean()
            assert energy._qf_sf(z, mu)[0] == pytest.approx(mc, rel=4 * 1 / np.sqrt(4e6 * mc))
        # beyond the work budget the three-moment law stands in, and says so
        skew = np.sqrt(8) * np.sum(mu**3) / np.sum(mu**2) ** 1.5
        cap = energy._QF_WORK
        energy._QF_WORK = 1
        try:
            p, exact = energy._qf_sf(2.0, mu)
            assert p == pytest.approx(float(energy._three_moment_sf(2.0, skew)))
            assert exact is False
        finally:
            energy._QF_WORK = cap

    def test_quadratic_law_reports_the_stand_in(self):
        # within the work cap the quadratic p is the inversion itself: it
        # differs from the three-moment law in the far tail
        rng = np.random.default_rng(17)
        near = energy_null(self._ridge(400, 0.1, rng), self._ridge(400, 0.5, rng), law="quadratic")
        assert near.quadratic_exact is True
        assert near.p == near.p_quadratic
        assert near.p_quadratic != near.p_three_moment
        # with the cap binding, p_quadratic is the three-moment p and the
        # result marks it (cap forced; a real exceedance needs z of about
        # 1200 at n = 400, beyond the double-precision range of the p-value)
        cap = energy._QF_WORK
        energy._QF_WORK = 1
        try:
            far = energy_null(
                self._ridge(400, 0.1, rng), self._ridge(400, 0.5, rng), law="quadratic"
            )
        finally:
            energy._QF_WORK = cap
        assert far.quadratic_exact is False
        # the stand-in is the three-moment p to the two float32 routes'
        # agreement (the spectrum's skew against the matmul's)
        assert far.p_quadratic == pytest.approx(far.p_three_moment, rel=1e-4)
        assert far.p == far.p_quadratic
        # two samples far apart: a real exceedance, p at the floor of float64
        rng = np.random.default_rng(19)
        huge = energy_null(
            rng.normal(size=(200, 2)), rng.normal(size=(200, 2)) + 50, law="quadratic"
        )
        assert huge.quadratic_exact is False
        assert huge.z > 100

    def test_spectrum_diagnostics(self):
        rng = np.random.default_rng(7)
        ridge = energy_null(
            self._ridge(1000, 0.1, rng), self._ridge(1000, 0.1, rng), law="quadratic"
        )
        # a ridge: one eigenvalue carries the spectrum, the laws' shapes
        # agree with each other in the body of the null
        assert ridge.law == "quadratic"
        assert ridge.top_share > 0.85
        assert 2.3 < ridge.skew <= np.sqrt(8) + 1e-6
        assert 8 < ridge.kurtosis <= 12 + 1e-6
        assert ridge.d_eff == pytest.approx(8 / ridge.skew**2, rel=1e-6)
        assert ridge.d_eff < 1.5
        assert ridge.p == ridge.p_quadratic
        assert 0.5 < ridge.p_quadratic / ridge.p_three_moment < 2
        assert 0.5 < ridge.p_quadratic / ridge.p_rank_one < 2
        flat = energy_null(rng.normal(size=(500, 2)), rng.normal(size=(500, 2)), law="quadratic")
        # isotropic in 2D: far from rank one, nearer a scaled chi2_2
        assert flat.top_share < 0.7
        assert 1.6 < flat.skew < 2.0
        assert 2.2 < flat.d_eff < 2.8
        assert 0.5 < flat.p_quadratic / flat.p_three_moment < 2
        # the spectral second moment is the sum of squared entries of the
        # centered matrix, which also fixes the large-n sd
        assert flat.sd < flat.mean  # the null is a right-skewed positive variable
        # the rank-one law is conservative on the isotropic sample: a larger
        # p at the same z than the exact quadratic form (the chi2_1 tail is
        # the heaviest member of the family)
        iso = energy_null(
            rng.normal(size=(500, 2)) + 0.3, rng.normal(size=(500, 2)), law="quadratic"
        )
        assert iso.z > 3
        assert iso.p_rank_one > iso.p_quadratic
        assert iso.p_quadratic > 0

    def test_scale_and_validation(self):
        rng = np.random.default_rng(9)
        x, y = rng.normal(size=(60, 2)), rng.normal(size=(60, 2)) + 0.4
        null = energy_null(x, y, law="quadratic")
        unit = energy_null(x, y, scale=[1.0, 1.0], law="quadratic")
        assert (unit.stat, unit.mean, unit.sd, unit.p) == (null.stat, null.mean, null.sd, null.p)
        scaled = energy_null(x, y, scale=[2.0, 2.0], law="quadratic")
        assert scaled.stat == pytest.approx(2 * null.stat)
        assert scaled.mean == pytest.approx(2 * null.mean)
        assert scaled.sd == pytest.approx(2 * null.sd)
        assert scaled.z == pytest.approx(null.z)
        assert scaled.p == pytest.approx(null.p)
        uv = energy_null(x * [10.0, 0.1], y * [10.0, 0.1], scale="unit_variance")
        assert uv.z != pytest.approx(null.z, rel=1e-3)
        for bad in ("standardize",):
            with pytest.raises(ValueError, match="unit_variance"):
                energy_null(x, y, scale=bad)
        with pytest.raises(ValueError, match="law must be one of"):
            energy_null(x, y, law="chi2")
        with pytest.raises(ValueError, match="non-empty"):
            energy_null(x, y[:0])
        with pytest.raises(ValueError, match="4 pooled"):
            energy_null(x[:2], y[:1])
        with pytest.raises(ValueError, match="no spread"):
            energy_null(np.zeros((5, 2)), np.zeros((5, 2)))
        with pytest.raises(ValueError, match="at least 2D"):
            energy_null(x.ravel(), y.ravel())
        with pytest.raises(ValueError, match="same feature shape"):
            energy_null(x, np.c_[y, y[:, 0]])
        x_nan = x.copy()
        x_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or Inf"):
            energy_null(x_nan, y)
        with pytest.raises(ValueError, match="weight must be one of"):
            energy.check_weight("law")
        assert energy.DEFAULT_WEIGHT in energy.NULL_LAWS


class TestEnergyTestChunked:
    """Chunked estimation mode (chunk_size/chunk_iter)."""

    # Tolerances calibrated above the measured Monte-Carlo noise floor of the
    # chunk estimator (c=100, I=10 on n=200/150: bias ~+0.02, std ~0.016,
    # max observed |chunk - full| = 0.046).
    ABS_CHUNK_VS_FULL = 0.09
    ABS_CHUNK_VS_REFERENCE = 0.1

    def test_chunk_covering_sample_reproduces_full_statistic(self):
        # With chunk_size >= max(N, M) and chunk_iter=1 every draw uses the
        # whole sample, so the estimate is exactly the full-sample statistic.
        x, y = make_samples(shift=0.3)
        stat_full, _ = energy_test(x, y, permutations=5, rng=np.random.default_rng(3))
        stat_cover, _ = energy_test(
            x, y, permutations=5, rng=np.random.default_rng(3), chunk_size=500, chunk_iter=1
        )
        # not bitwise: the pooled-matrix sum and the per-chunk sums add the
        # same distances in a different order
        assert stat_cover == pytest.approx(stat_full, rel=RTOL_NUMPY)

    def test_chunk_stat_close_to_full_statistic(self):
        x, y = make_samples(shift=0.3)
        stat_full, _ = energy_test(x, y, permutations=5, rng=np.random.default_rng(3))
        stat_chunk, _ = energy_test(
            x, y, permutations=5, rng=np.random.default_rng(3), chunk_size=100, chunk_iter=10
        )
        assert stat_chunk == pytest.approx(stat_full, abs=self.ABS_CHUNK_VS_FULL)

    def test_chunk_estimate_matches_recorded_reference(self):
        x, y = make_samples(shift=0.3)
        stat_ours, _ = energy_test(
            x, y, permutations=5, rng=np.random.default_rng(3), chunk_size=100, chunk_iter=10
        )
        # Our estimate and the recorded reference estimate are two Monte-Carlo
        # draws of the same expected chunk statistic (bias included); the
        # tolerance covers the two independent noise.
        assert stat_ours == pytest.approx(
            REFERENCE["chunk_estimate_shift_0.3"], abs=self.ABS_CHUNK_VS_REFERENCE
        )

    def test_chunk_retains_discriminating_power(self):
        x_same, y_same = make_samples(n_x=300, n_y=300)
        _, p_same = energy_test(
            x_same,
            y_same,
            permutations=100,
            rng=np.random.default_rng(0),
            chunk_size=100,
            chunk_iter=10,
        )
        assert p_same > 0.05
        x_shift, y_shift = make_samples(n_x=300, n_y=300, shift=1.0)
        _, p_shift = energy_test(
            x_shift,
            y_shift,
            permutations=100,
            rng=np.random.default_rng(0),
            chunk_size=100,
            chunk_iter=10,
        )
        assert p_shift < 0.05

    def test_chunk_deterministic_given_rng(self):
        x, y = make_samples(shift=0.3)
        res1 = energy_test(
            x, y, permutations=10, rng=np.random.default_rng(11), chunk_size=50, chunk_iter=5
        )
        res2 = energy_test(
            x, y, permutations=10, rng=np.random.default_rng(11), chunk_size=50, chunk_iter=5
        )
        assert res1 == res2

    def test_chunk_args_must_be_given_together(self):
        x, y = make_samples(shift=0.3)
        with pytest.raises(ValueError, match="together"):
            energy_test(x, y, permutations=5, rng=np.random.default_rng(0), chunk_size=50)
        with pytest.raises(ValueError, match="together"):
            energy_test(x, y, permutations=5, rng=np.random.default_rng(0), chunk_iter=5)


class TestEnergyTestJax:
    """The vectorized jax permutation test."""

    def test_statistic_matches_numpy(self):
        x, y = make_samples(shift=0.3)
        stat_np, _ = energy_test(x, y, permutations=5, rng=np.random.default_rng(0))
        stat_jax, _ = energy_test_jax(x, y, permutations=5, seed=0)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)
        assert stat_jax == pytest.approx(energy_distance_numpy(x, y), rel=RTOL_JAX, abs=1e-4)

    def test_same_distribution_gives_large_p(self):
        x, y = make_samples(n_x=300, n_y=300)
        _, p = energy_test_jax(x, y, permutations=200, seed=0)
        assert p > 0.05

    def test_shifted_distribution_gives_smallest_p(self):
        x, y = make_samples(n_x=300, n_y=300, shift=1.0)
        _, p = energy_test_jax(x, y, permutations=200, seed=0)
        assert p == pytest.approx(1.0 / 201)

    def test_seed_reproducible_and_statistic_seed_independent(self):
        x, y = make_samples(shift=0.3)
        res_0 = energy_test_jax(x, y, permutations=50, seed=0)
        res_0_again = energy_test_jax(x, y, permutations=50, seed=0)
        res_1 = energy_test_jax(x, y, permutations=50, seed=1)
        assert res_0 == res_0_again
        assert res_0[0] == pytest.approx(res_1[0], rel=RTOL_JAX, abs=1e-4)

    def test_batch_size_leaves_the_result_unchanged(self):
        x, y = make_samples(n_x=300, n_y=700, shift=0.2)
        whole = energy_test_jax(x, y, permutations=100, seed=0)
        blocked = energy_test_jax(x, y, permutations=100, seed=0, batch_size=300)
        assert blocked[0] == pytest.approx(whole[0], rel=1e-4)
        assert blocked[1] == whole[1]

    def test_two_tailed_identical_samples_flag_overfit(self):
        x, _ = make_samples(n_x=120, n_y=120)
        stat, p, overfit = energy_test_jax(x, x, permutations=200, two_tailed=True, seed=0)
        assert stat == pytest.approx(0.0, abs=1e-4)
        assert p == pytest.approx(1 / 201)
        assert overfit is True

    def test_two_tailed_shifted_and_null(self):
        x, y = make_samples(n_x=300, n_y=300, shift=1.0)
        _, p, overfit = energy_test_jax(x, y, permutations=200, two_tailed=True, seed=0)
        assert p == pytest.approx(1 / 201)
        assert overfit is False
        x, y = make_samples(n_x=300, n_y=300)
        _, p_np, overfit_np = energy_test(
            x, y, permutations=200, rng=np.random.default_rng(0), two_tailed=True
        )
        _, p_jax, overfit_jax = energy_test_jax(x, y, permutations=200, seed=1, two_tailed=True)
        assert abs(p_np - p_jax) < 0.25
        assert overfit_np is overfit_jax is False

    def test_two_tailed_alpha_validated(self):
        x, y = make_samples(n_x=20, n_y=20)
        with pytest.raises(ValueError, match="alpha"):
            energy_test_jax(x, y, two_tailed=True, alpha=0.0, seed=0)

    def test_two_tailed_too_few_permutations_warns(self):
        x, y = make_samples(n_x=20, n_y=20)
        with pytest.warns(UserWarning, match="permutations=18"):
            energy_test_jax(x, y, permutations=18, two_tailed=True, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            energy_test_jax(x, y, permutations=19, two_tailed=True, seed=0)

    def test_input_validation(self):
        with pytest.raises(ValueError, match="at least 2D"):
            energy_test_jax(np.zeros(10), np.zeros((10, 2)), seed=0)
        with pytest.raises(ValueError, match="feature shape"):
            energy_test_jax(np.zeros((10, 2)), np.zeros((10, 3)), seed=0)


class TestJaxNumpyBackendParity:
    """Same data through the numpy and jax permutation engines must agree.

    The observed statistic is deterministic and must match to float32
    accuracy; the p-values are Monte-Carlo estimates over independent
    permutation streams, so they agree only up to each stream's binomial
    noise (std <= 0.5 / sqrt(permutations)).
    """

    def test_identical_samples_zero_statistic_and_unit_p(self):
        x, _ = make_samples(n_x=120, n_y=120)
        stat_np, p_np = energy_test(x, x, permutations=50, rng=np.random.default_rng(0))
        stat_jax, p_jax = energy_test_jax(x, x, permutations=50, seed=0)
        assert stat_np == pytest.approx(0.0, abs=1e-12)
        assert stat_jax == pytest.approx(0.0, abs=1e-4)
        assert p_np == pytest.approx(1.0)
        assert p_jax == pytest.approx(1.0)

    def test_shifted_samples_minimal_p_on_both(self):
        x, y = make_samples(n_x=300, n_y=300, shift=1.0)
        stat_np, p_np = energy_test(x, y, permutations=200, rng=np.random.default_rng(0))
        stat_jax, p_jax = energy_test_jax(x, y, permutations=200, seed=0)
        assert p_np == pytest.approx(1.0 / 201)
        assert p_jax == pytest.approx(1.0 / 201)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)

    def test_same_distribution_pvalues_within_monte_carlo_noise(self):
        # Each engine estimates the same true p with binomial std
        # sqrt(p(1-p)/B) <= 0.5/sqrt(200) ~ 0.035, so |dp| > 0.25 is a
        # >5-sigma event for two independent streams.
        x, y = make_samples(n_x=300, n_y=300)
        _, p_np = energy_test(x, y, permutations=200, rng=np.random.default_rng(0))
        _, p_jax = energy_test_jax(x, y, permutations=200, seed=1)
        assert abs(p_np - p_jax) < 0.25

    @pytest.mark.parametrize(("n_x", "n_y"), [(37, 53), (53, 37)])
    def test_statistic_matches_numpy_unequal_sizes(self, n_x, n_y):
        # asymmetric splits exercise the mask quadratic form at nx != n/2
        x, y = make_samples(n_x=n_x, n_y=n_y, shift=0.3)
        stat_np, _ = energy_test(x, y, permutations=20, rng=np.random.default_rng(0))
        stat_jax, _ = energy_test_jax(x, y, permutations=20, seed=0)
        assert stat_jax == pytest.approx(stat_np, rel=RTOL_JAX, abs=1e-4)


def make_energy_grid_inputs(
    n=200, seed=13
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_gen = rng.uniform(1, 10, size=n)
    x_obs_gen = x_gen + rng.normal(scale=0.1, size=n)
    y_kdt = np.linspace(5, 50, 400)
    y_err_kdt = np.full(400, 0.5)
    x_obs = rng.uniform(1, 10, size=n)
    y_obs = 3 * x_obs + 1 + rng.normal(scale=0.6, size=n)
    return x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs


class TestGridBackendParity:
    """The numpy grid compare and the jax grid compare on identical inputs.

    The numpy backend draws fresh generator noise per call; the jax backend
    fixes one noise realization at construction and shares it across the
    grid. Their statistics therefore agree only up to the noise-realization
    spread, which this test measures on the numpy side itself and checks
    the jax statistic falls inside (calibrated: z = -0.7 and -0.3 for the
    good and bad parameter points).
    """

    N_NOISE_DRAWS = 12
    Z_TOL = 5.0

    def _compares(self, permutations: int) -> tuple:
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = make_energy_grid_inputs()
        gen_cond = construct_generator_cond(lambda x, params: params[0] * x + params[1])
        compare_np = construct_energy_compare(
            gen_cond,
            x_gen,
            x_obs_gen,
            y_kdt,
            y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
            permutations=permutations,
        )
        compare_jax = construct_energy_compare_jax(
            lambda x, params, eps: params[0] * x + params[1],
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=permutations,
            seed=0,
        )
        return compare_np, compare_jax

    @pytest.mark.parametrize("params", [(3.0, 1.0), (5.0, 1.0)])
    def test_jax_statistic_within_numpy_noise_band(self, params):
        compare_np, compare_jax = self._compares(permutations=200)
        stats_np = []
        for seed in range(self.N_NOISE_DRAWS):
            np.random.seed(seed)
            stats_np.append(compare_np(*params)[0])
        stats_np = np.asarray(stats_np)
        mu, sd = stats_np.mean(), stats_np.std()
        assert sd > 0  # the noise band is measurable, not degenerate
        stat_jax = float(compare_jax(np.asarray([params]))[0, 0])
        assert stat_jax == pytest.approx(mu, abs=self.Z_TOL * sd)


class TestConstructEnergyCompareJax:
    """The batch grid compare closure (jax grid backend)."""

    @staticmethod
    def _make_inputs(
        n=200, seed=13
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        x_gen = rng.uniform(1, 10, size=n)
        x_obs_gen = x_gen + rng.normal(scale=0.1, size=n)
        y_kdt = np.linspace(5, 50, 400)
        y_err_kdt = np.full(400, 0.5)
        x_obs = rng.uniform(1, 10, size=n)
        y_obs = 3 * x_obs + 1 + rng.normal(scale=0.6, size=n)
        return x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs

    @staticmethod
    def linear_jax(x, params, eps) -> jax.Array:
        return params[0] * x + params[1] + params[2] * eps[0]

    def test_batch_rows_match_single_point_generation(self):
        # replicate the closure's fixed-noise generation for one grid point
        # and check the batch result against energy_test_jax on that sample
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        seed = 0
        compare = construct_energy_compare_jax(
            self.linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=50,
            seed=seed,
        )
        params = np.array([[3.0, 1.0, 0.6], [5.0, 1.0, 0.6]])
        res = compare(params)
        assert res.shape == (2, 2)

        # one noise block for the whole call, one row per grid point
        eps = np.random.default_rng(seed).standard_normal((2, len(params), len(x_gen)))
        for i, p in enumerate(params):
            eps_scatter, eps_obs = eps[0, i], eps[1, i]
            y_pred = p[0] * x_gen + p[1] + p[2] * eps_scatter
            y_pred = np.clip(y_pred, y_kdt.min(), y_kdt.max())
            y_err_matched = y_err_kdt[np.argmin(np.abs(y_kdt[:, None] - y_pred[None, :]), axis=0)]
            y_obs_gen = y_pred + eps_obs * y_err_matched
            gen = np.stack([x_obs_gen, y_obs_gen], axis=1)
            obs = np.stack([x_obs, y_obs], axis=1)
            stat, pval = energy_test_jax(gen, obs, permutations=50, seed=seed)
            assert res[i, 0] == pytest.approx(stat, rel=RTOL_JAX, abs=1e-4)
            assert res[i, 1] == pytest.approx(pval, rel=1e-6)

    def test_unit_variance_preset_follows_each_grid_point(self):
        # the preset is computed on each grid point's own pooled sample on the
        # device; it reproduces the explicit 1 / std of that sample (float32
        # device std against float64: the statistic to 1e-4)
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        seed = 0
        compare = construct_energy_compare_jax(
            self.linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=50,
            seed=seed,
            scale="unit_variance",
        )
        params = np.array([[3.0, 1.0, 0.6], [5.0, 1.0, 0.6]])
        res = compare(params)
        eps = np.random.default_rng(seed).standard_normal((2, len(params), len(x_gen)))
        obs = np.stack([x_obs, y_obs], axis=1)
        for i, p in enumerate(params):
            y_pred = np.clip(p[0] * x_gen + p[1] + p[2] * eps[0, i], y_kdt.min(), y_kdt.max())
            y_err_matched = y_err_kdt[np.argmin(np.abs(y_kdt[:, None] - y_pred[None, :]), axis=0)]
            gen = np.stack([x_obs_gen, y_pred + eps[1, i] * y_err_matched], axis=1)
            scale = 1 / np.std(np.concatenate([gen, obs], axis=0), axis=0)
            stat, pval = energy_test_jax(gen, obs, permutations=50, seed=seed, scale=scale)
            assert res[i, 0] == pytest.approx(stat, rel=RTOL_JAX, abs=1e-4)
            assert res[i, 1] == pytest.approx(pval, rel=1e-6)
        # the two grid points are scaled by different vectors, so their
        # statistics are not the raw-unit ones
        raw = construct_energy_compare_jax(
            self.linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=50,
            seed=seed,
        )(params)
        assert not np.allclose(res[:, 0], raw[:, 0], rtol=1e-3)
        with pytest.raises(ValueError, match="unit_variance"):
            construct_energy_compare_jax(
                self.linear_jax,
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                permutations=5,
                seed=0,
                scale="standardize",
            )
        x_c, y_c = x_obs.copy(), y_obs.copy()
        x_c[:] = 1.0
        with pytest.raises(ValueError, match="zero variance"):
            construct_energy_compare_jax(
                self.linear_jax,
                x_c,
                y_c,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                permutations=5,
                seed=0,
                scale="unit_variance",
            )

    @pytest.mark.parametrize("law", ["rank_one", "three_moment", "quadratic"])
    def test_law_weight_matches_the_closed_form_null(self, law):
        # a closed-form weight evaluates no permutations: each grid point
        # returns its statistic and the law's p-value, which equal energy_null
        # on that point's synthetic sample (float32 device moments and, for
        # the quadratic form, float32 eigenvalues: 1e-3 on the p-value)
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        seed = 0
        common = {"y_kdt": y_kdt, "y_err_kdt": y_err_kdt, "permutations": 50, "seed": seed}
        compare_law = construct_energy_compare_jax(
            self.linear_jax, x_obs, y_obs, x_gen, x_obs_gen, weight=law, **common
        )
        compare_perm = construct_energy_compare_jax(
            self.linear_jax, x_obs, y_obs, x_gen, x_obs_gen, **common
        )
        params = np.array([[3.0, 1.0, 0.6], [5.0, 1.0, 0.6], [3.0, 2.0, 0.6]])
        law_out, perm = compare_law(params), compare_perm(params)
        assert law_out.shape == (3, 2)
        eps = np.random.default_rng(seed).standard_normal((2, len(params), len(x_gen)))
        obs = np.stack([x_obs, y_obs], axis=1)
        for i, p in enumerate(params):
            y_pred = np.clip(p[0] * x_gen + p[1] + p[2] * eps[0, i], y_kdt.min(), y_kdt.max())
            y_err_matched = y_err_kdt[np.argmin(np.abs(y_kdt[:, None] - y_pred[None, :]), axis=0)]
            gen = np.stack([x_obs_gen, y_pred + eps[1, i] * y_err_matched], axis=1)
            null = energy_null(gen, obs, law=law)
            assert law_out[i, 0] == pytest.approx(null.stat, rel=1e-4)
            assert law_out[i, 1] == pytest.approx(null.p, rel=1e-3, abs=1e-8)
            np.testing.assert_allclose(law_out[i, 0], perm[i, 0], rtol=RTOL_JAX, atol=1e-4)
        # the law resolves what the 50-permutation p-value cannot, and ranks
        # the grid the same way where the permutation p-value is resolvable
        assert np.all(np.diff(law_out[:, 1]) < 0) == (np.all(np.diff(perm[:, 1]) < 0))
        assert law_out[1, 1] < 1 / 51
        assert np.all((law_out[:, 1] >= 0) & (law_out[:, 1] <= 1))
        assert perm[1, 1] >= 1 / 51
        with pytest.raises(ValueError, match="weight"):
            construct_energy_compare_jax(
                self.linear_jax, x_obs, y_obs, x_gen, x_obs_gen, weight="z", **common
            )

    @pytest.mark.parametrize("weight", ["permutation", "rank_one", "three_moment"])
    @pytest.mark.parametrize("batch_size", [250, 600, 2000])
    def test_batch_size_matches_the_whole_matrix_path(self, weight, batch_size):
        # the row-block path returns the whole-matrix path's numbers to
        # float32 roundoff whatever the block: a non-multiple of the pooled
        # size pads the last block, a block of that size or more is one block
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs(n=300)
        common = {
            "y_kdt": y_kdt,
            "y_err_kdt": y_err_kdt,
            "permutations": 50,
            "seed": 0,
            "weight": weight,
        }
        whole = construct_energy_compare_jax(
            self.linear_jax, x_obs, y_obs, x_gen, x_obs_gen, **common
        )
        blocked = construct_energy_compare_jax(
            self.linear_jax, x_obs, y_obs, x_gen, x_obs_gen, batch_size=batch_size, **common
        )
        params = np.array([[3.0, 1.0, 0.6], [5.0, 1.0, 0.6], [3.0, 2.0, 0.6]])
        # the statistic is a small difference of order-one sums, so float32
        # roundoff of the summation order shows at 2e-4 (CPU XLA); the laws'
        # p-values inherit it
        np.testing.assert_allclose(blocked(params), whole(params), rtol=1e-3, atol=1e-6)

    def test_batch_size_is_refused_with_the_quadratic_law_and_unless_positive(self):
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        with pytest.raises(ValueError, match=r"batch_size.*quadratic"):
            construct_energy_compare_jax(
                self.linear_jax,
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                weight="quadratic",
                batch_size=250,
            )
        for bad in (0, -5, 2.5, "500"):
            with pytest.raises(ValueError, match="batch_size"):
                construct_energy_compare_jax(
                    self.linear_jax,
                    x_obs,
                    y_obs,
                    x_gen,
                    x_obs_gen,
                    y_kdt=y_kdt,
                    y_err_kdt=y_err_kdt,
                    batch_size=bad,
                )

    def test_good_params_smaller_statistic_and_larger_p(self):
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        compare = construct_energy_compare_jax(
            self.linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=50,
            seed=0,
        )
        params = np.array([[3.0, 1.0, 0.6], [5.0, 1.0, 0.6]])
        stat_good, p_good = compare(params[[0]])[0]
        stat_bad, p_bad = compare(params[[1]])[0]
        assert stat_good < stat_bad
        assert p_good > p_bad

    def test_grid_of_points_runs(self):
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        compare = construct_energy_compare_jax(
            self.linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=20,
            seed=0,
        )
        grid = np.array(list(itertools.product([2.8, 3.0, 3.2], [0.5, 1.0], [0.3, 0.6])))
        res = compare(grid)
        assert res.shape == (12, 2)
        assert np.all((res[:, 1] > 0) & (res[:, 1] <= 1))

    def test_invalid_grid_shape_raises(self):
        x_gen, x_obs_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._make_inputs()
        compare = construct_energy_compare_jax(
            self.linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=20,
            seed=0,
        )
        with pytest.raises(ValueError, match="must be 2D"):
            compare(np.array([3.0, 1.0, 0.6]))


class TestPooledStatsBlocked:
    """The row-block accumulation behind ``batch_size`` against the
    whole-matrix formulas."""

    @pytest.mark.parametrize("batch_size", [250, 600, 2000])
    def test_statistics_and_moments_match_the_whole_matrix(self, batch_size):
        rng = np.random.default_rng(0)
        n, nx = 600, 200
        z = jnp.asarray(rng.normal(size=(n, 2)), dtype=jnp.float32)
        d = energy._jax_cdist(z, z)
        masks = energy._permutation_masks(n, nx, 30, 0)
        stats = energy._masked_energy_stats(d, nx, masks)
        mean, sd, centered, sq_sum = energy._null_moments_jax(d, nx)
        cube = jnp.sum((centered @ centered) * centered)
        out = energy._pooled_stats_blocked(z, nx, masks, batch_size, "permutation")
        np.testing.assert_allclose(out, stats, rtol=1e-4, atol=1e-6)
        out = energy._pooled_stats_blocked(z, nx, None, batch_size, "rank_one")
        np.testing.assert_allclose(out, jnp.stack([stats[0], mean, sd]), rtol=1e-4, atol=1e-6)
        out = energy._pooled_stats_blocked(z, nx, None, batch_size, "three_moment")
        whole = jnp.stack([stats[0], mean, sd, sq_sum, cube])
        np.testing.assert_allclose(out, whole, rtol=1e-4, atol=1e-5)


class TestMatchYErrJax:
    def test_matches_kdtree(self):
        rng = np.random.default_rng(11)
        y_pred = rng.uniform(-2, 2, size=100)
        y_kdt = rng.uniform(-2, 2, size=400)
        y_err_kdt = rng.uniform(0.1, 1.0, size=400)

        _, idx = KDTree(y_kdt.reshape(-1, 1)).query(y_pred.reshape(-1, 1))
        expected = y_err_kdt[idx]

        got = np.asarray(
            match_y_err_jax(
                jnp.asarray(y_pred, dtype=jnp.float32),
                jnp.asarray(y_kdt, dtype=jnp.float32),
                jnp.asarray(y_err_kdt, dtype=jnp.float32),
            )
        )
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    def test_a_count_that_fills_the_batches_needs_no_padding(self):
        rng = np.random.default_rng(3)
        arrays = [
            jnp.asarray(a, dtype=jnp.float32)
            for a in (
                rng.uniform(-2, 2, size=100),
                rng.uniform(-2, 2, size=400),
                rng.uniform(0.1, 1.0, size=400),
            )
        ]
        # 100 predictions fill four batches of 25 exactly
        unpadded = np.asarray(match_y_err_jax(*arrays, batch_size=25))
        np.testing.assert_array_equal(unpadded, np.asarray(match_y_err_jax(*arrays)))


class TestGridLawHelpers:
    """The host-side pieces of the jax grid's closed-form weights."""

    @staticmethod
    def _moments(x, y) -> tuple:
        centered = energy._centered_distances(cdist(np.r_[x, y], np.r_[x, y]))
        s2, s3, _ = energy._spectrum_moments(centered)
        spectrum = np.linalg.eigvalsh(np.asarray(centered, dtype=np.float32)).astype(np.float64)
        return s2, s3, spectrum[::-1]

    def test_law_p_value_gives_each_law_and_refuses_another(self):
        x, y = make_samples()
        full = energy_null(x, y, law="quadratic")
        s2, s3, spectrum = self._moments(x, y)
        z = np.array([full.z, 0.5, 3.0])
        rank = energy._law_p_value("rank_one", z, s2, s3, spectrum)
        three = energy._law_p_value("three_moment", z, s2, s3, spectrum)
        quad = energy._law_p_value("quadratic", z, s2, s3, spectrum)
        np.testing.assert_allclose(rank, scipy_chi2.sf(1 + np.sqrt(2) * z, 1), rtol=1e-9)
        assert rank[0] == pytest.approx(full.p_rank_one)
        assert three[0] == pytest.approx(full.p_three_moment, rel=1e-9)
        assert quad[0] == pytest.approx(full.p_quadratic, rel=1e-9)
        # one statistic gives one p-value, not a length-one array
        single = energy._law_p_value("quadratic", 0.5, s2, s3, spectrum)
        assert np.ndim(single) == 0
        with pytest.raises(ValueError, match="law must be one of"):
            energy._law_p_value("chi2", z, s2, s3, spectrum)

    def test_batch_scale_none_a_vector_and_the_preset(self):
        x_obs, y_obs = np.linspace(1, 3, 50), np.linspace(1, 10, 50)
        z = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
        np.testing.assert_array_equal(energy._batch_scale(None, x_obs, y_obs)(z), z)
        scaled = energy._batch_scale([2.0, 0.5], x_obs, y_obs)(z)
        assert scaled.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(scaled), [[2.0, 1.0], [6.0, 2.0]], rtol=1e-6)
        preset = energy._batch_scale("unit_variance", x_obs, y_obs)(z)
        np.testing.assert_allclose(
            np.asarray(preset), np.asarray(z / jnp.std(z, axis=0)), rtol=1e-6
        )

    def test_batch_law_p_values_refuse_an_unknown_weight(self):
        out = np.array([[1.0, 0.0, 1.0, 0.5, 1.0]])
        with pytest.raises(ValueError, match="weight must be"):
            energy._batch_law_p_values("chi2", out)


class TestConstructEnergyCompare:
    def _setup(self):
        rng = np.random.default_rng(5)
        x_gen = rng.uniform(1, 10, size=200)
        y_kdt = np.linspace(5, 50, 400)
        y_err_kdt = np.full(400, 0.5)
        x_obs = rng.uniform(1, 10, size=200)
        y_obs = 3 * x_obs + 1 + rng.normal(scale=0.5, size=200)
        return x_gen, y_kdt, y_err_kdt, x_obs, y_obs

    def test_good_fit_smaller_statistic(self):
        x_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._setup()
        gen_cond = construct_generator_cond(lambda x, params: params[0] * x + params[1])
        compare = construct_energy_compare(
            gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, x_obs=x_obs, y_obs=y_obs, permutations=50
        )
        np.random.seed(0)
        stat_good, p_good = compare(3.0, 1.0)
        stat_bad, p_bad = compare(5.0, 1.0)
        assert stat_good < stat_bad
        assert p_good > p_bad

    @pytest.mark.parametrize("law", ["rank_one", "three_moment", "quadratic"])
    def test_law_weight_reaches_the_compare(self, law):
        x_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._setup()
        gen_cond = construct_generator_cond(lambda x, params: params[0] * x + params[1])
        compare = construct_energy_compare(
            gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, x_obs=x_obs, y_obs=y_obs, weight=law
        )
        # the same global seed gives both weights the same synthetic sample,
        # hence the same statistic; the law's p-value is that of the closed
        # form on this (ridge-like) sample and sits near the permutation's
        np.random.seed(0)
        stat, p_law = compare(3.0, 1.0)
        compare_perm = construct_energy_compare(
            gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, x_obs=x_obs, y_obs=y_obs, permutations=200
        )
        np.random.seed(0)
        stat_perm, p_perm = compare_perm(3.0, 1.0)
        assert stat == pytest.approx(stat_perm, rel=1e-12)
        assert 0 < p_law <= 1
        assert 0.3 < p_law / p_perm < 3
        with pytest.raises(ValueError, match="weight"):
            construct_energy_compare(
                gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, x_obs=x_obs, y_obs=y_obs, weight="z"
            )

    def test_scale_preset_reaches_the_test(self):
        x_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._setup()
        gen_cond = construct_generator_cond(lambda x, params: params[0] * x + params[1])
        common = {"x_obs": x_obs, "y_obs": y_obs, "permutations": 50}
        compare_raw = construct_energy_compare(gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, **common)
        compare_uv = construct_energy_compare(
            gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, scale="unit_variance", **common
        )
        np.random.seed(0)
        stat_raw, _ = compare_raw(3.0, 1.0)
        np.random.seed(0)
        stat_uv, _ = compare_uv(3.0, 1.0)
        assert stat_uv != pytest.approx(stat_raw, rel=1e-6)
        with pytest.raises(ValueError, match="unit_variance"):
            construct_energy_compare(
                gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, scale="standardize", **common
            )

    def test_return_types(self):
        x_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._setup()
        gen_cond = construct_generator_cond(lambda x, params: params[0] * x + params[1])
        compare = construct_energy_compare(
            gen_cond, x_gen, x_gen, y_kdt, y_err_kdt, x_obs=x_obs, y_obs=y_obs, permutations=20
        )
        np.random.seed(1)
        stat, p = compare(3.0, 1.0)
        assert isinstance(stat, float)
        assert isinstance(p, float)
        assert 0 < p <= 1

    def test_chunk_kwargs_reach_the_test(self, monkeypatch):
        x_gen, y_kdt, y_err_kdt, x_obs, y_obs = self._setup()
        gen_cond = construct_generator_cond(lambda x, params: params[0] * x + params[1])
        compare_chunk = construct_energy_compare(
            gen_cond,
            x_gen,
            x_gen,
            y_kdt,
            y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
            permutations=20,
            chunk_size=100,
            chunk_iter=10,
        )
        stat, p = compare_chunk(3.0, 1.0)
        assert isinstance(stat, float)
        assert 0 < p <= 1
        # the generator draws a fresh synthetic sample per call, so plumbing
        # is proven by spying on energy_test rather than by value comparison
        calls = {}
        real_energy_test = energy.energy_test

        def spy(x, y, **kwargs):
            calls.update(kwargs)
            return real_energy_test(x, y, **kwargs)

        monkeypatch.setattr(energy, "energy_test", spy)
        compare_chunk(3.0, 1.0)
        assert calls == {"permutations": 20, "chunk_size": 100, "chunk_iter": 10, "scale": None}


class TestConstructEnergyLoss:
    def test_loss_smaller_for_true_params_and_differentiable(self):
        rng = np.random.default_rng(13)
        n = 200
        x_gen = rng.uniform(1, 10, size=n)
        x_obs_gen = x_gen + rng.normal(scale=0.1, size=n)
        y_kdt = np.linspace(5, 50, 400)
        y_err_kdt = np.full(400, 0.5)
        x_obs = rng.uniform(1, 10, size=n)
        y_obs = 3 * x_obs + 1 + rng.normal(scale=0.6, size=n)

        def linear_jax(x, params, eps):
            return params[0] * x + params[1] + params[2] * eps[0]

        loss = construct_energy_loss(
            linear_jax, x_obs, y_obs, x_gen, x_obs_gen, y_kdt=y_kdt, y_err_kdt=y_err_kdt, seed=0
        )
        loss_good = loss(jnp.asarray([3.0, 1.0, 0.6], dtype=jnp.float32))
        loss_bad = loss(jnp.asarray([5.0, 1.0, 0.6], dtype=jnp.float32))
        assert float(loss_good) < float(loss_bad)

        grads = jax.grad(loss)(jnp.asarray([3.0, 1.0, 0.6], dtype=jnp.float32))
        assert jnp.all(jnp.isfinite(grads))

    def test_multi_stream_n_eps_loss_and_compare_match_numpy(self):
        # random-slope + random-intercept model:
        # y = (mu_k + sig_k * eps[0]) * x + (mu_b + sig_b * eps[1])
        rng = np.random.default_rng(7)
        n = 400
        truth = np.array([2.0, 0.3, 1.0, 0.5])
        x_gen = rng.uniform(1, 5, size=n)
        x_obs_gen = x_gen + rng.normal(scale=0.05, size=n)
        y_kdt = np.linspace(-2, 18, 400)
        y_err_kdt = np.full(400, 0.1)
        x_obs = rng.uniform(1, 5, size=n)
        k_true = rng.normal(truth[0], truth[1], size=n)
        b_true = rng.normal(truth[2], truth[3], size=n)
        y_obs = k_true * x_obs + b_true + rng.normal(scale=0.1, size=n)

        def random_coeff_jax(x, params, eps):
            k = params[0] + params[1] * eps[0]
            b = params[2] + params[3] * eps[1]
            return k * x + b

        def random_coeff_np(x, params, rng=None):
            k = rng.normal(params[0], params[1], size=x.shape)
            b = rng.normal(params[2], params[3], size=x.shape)
            return k * x + b

        # 1. EnergyLoss with n_eps=2: finite value, grad, Hessian, sandwich; prefers truth
        loss = construct_energy_loss(
            random_coeff_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            seed=0,
            n_eps=2,
        )
        assert loss._inputs[3].shape == (2, n)
        p_true = jnp.asarray(truth, dtype=jnp.float32)
        p_bad = jnp.asarray([3.5, 0.3, 1.0, 0.5], dtype=jnp.float32)
        val_true, grad_true = loss.value_and_grad(p_true)
        assert float(val_true) < float(loss(p_bad))
        assert jnp.all(jnp.isfinite(grad_true))
        assert np.all(np.isfinite(loss.hessian(p_true)))
        assert np.all(np.isfinite(loss.sandwich(p_true).cov))

        # 2. construct_energy_compare_jax with n_eps=2 matches numpy scatter within MC noise
        jax_cmp = construct_energy_compare_jax(
            random_coeff_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            permutations=50,
            seed=0,
            n_eps=2,
        )
        gen_cond = construct_generator_cond(random_coeff_np)
        np_cmp = construct_energy_compare(
            gen_cond,
            x_gen,
            x_obs_gen,
            y_kdt,
            y_err_kdt,
            x_obs=x_obs,
            y_obs=y_obs,
            permutations=50,
        )
        out_jax = jax_cmp(np.stack([truth, np.array([3.5, 0.3, 1.0, 0.5])]))
        stat_np_true, p_np_true = np_cmp(*truth, seed=0)
        stat_np_bad, _ = np_cmp(3.5, 0.3, 1.0, 0.5, seed=0)
        assert out_jax[0, 1] > 0.05
        assert p_np_true > 0.05
        assert out_jax[0, 0] < out_jax[1, 0]
        assert abs(out_jax[1, 0] - stat_np_bad) / stat_np_bad < 0.15
        assert abs(out_jax[0, 0] - stat_np_true) < 0.05

        with pytest.raises(ValueError, match="n_eps"):
            construct_energy_loss(
                random_coeff_jax,
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                n_eps=0,
            )


class TestEnergyLossScale:
    """``scale`` of the loss: applied to both samples, a common factor scales
    the loss, its gradient, its scores and its Hessian alike (so the estimate
    and the sandwich do not change), different multipliers reweight the
    features, and the tests' ``"unit_variance"`` preset is refused."""

    @staticmethod
    def _linear_jax(x, params, eps) -> jax.Array:
        return params[0] * x + params[1] + params[2] * eps[0]

    @classmethod
    def _build(cls, scale, seed=0) -> EnergyLoss:
        rng = np.random.default_rng(13)
        n = 200
        x_gen = rng.uniform(1, 10, size=n)
        x_obs_gen = x_gen + rng.normal(scale=0.1, size=n)
        y_kdt = np.linspace(5, 50, 400)
        y_err_kdt = np.full(400, 0.5)
        x_obs = rng.uniform(1, 10, size=n)
        y_obs = 3 * x_obs + 1 + rng.normal(scale=0.6, size=n)
        return construct_energy_loss(
            cls._linear_jax,
            x_obs,
            y_obs,
            x_gen,
            x_obs_gen,
            y_kdt=y_kdt,
            y_err_kdt=y_err_kdt,
            seed=seed,
            scale=scale,
        )

    GOOD = jnp.asarray([3.0, 1.0, 0.6], dtype=jnp.float32)
    BAD = jnp.asarray([3.0, 4.0, 0.6], dtype=jnp.float32)  # wrong y intercept only

    def test_unit_scale_is_the_identity(self):
        loss, loss_ones = self._build(None), self._build([1.0, 1.0])
        for params in (self.GOOD, self.BAD):
            assert float(loss(params)) == float(loss_ones(params))
            np.testing.assert_array_equal(
                loss.value_and_grad(params)[1], loss_ones.value_and_grad(params)[1]
            )
        np.testing.assert_array_equal(loss_ones._inputs[-1], jnp.ones((2,), dtype=jnp.float32))

    def test_common_factor_scales_loss_gradient_scores_and_hessian(self):
        c = 2.5
        loss, loss_c = self._build(None), self._build([c, c])
        for params in (self.GOOD, self.BAD):
            # float32 sums over 200x200 distances: 1e-4 relative on the loss,
            # 1e-3 on the gradient
            np.testing.assert_allclose(float(loss_c(params)), c * float(loss(params)), rtol=1e-4)
            g, g_c = loss.value_and_grad(params)[1], loss_c.value_and_grad(params)[1]
            np.testing.assert_allclose(g_c, c * g, rtol=1e-3, atol=1e-6)
        # the score covariances, the Hessian, and the sandwich at BAD (the
        # wrong intercept): float32 cancellations leave about 1e-2 noise in
        # the per-point scores (up to 10% in the Hessian at GOOD, where
        # synthetic points fall next to observed ones) — the exact
        # invariance of the sandwich is checked in float64 in TestFloat64Route
        scores, scores_c = loss.scores(self.BAD), loss_c.scores(self.BAD)
        for a, a_c in zip(scores, scores_c):
            np.testing.assert_allclose(
                np.cov(a_c, rowvar=False), c**2 * np.cov(a, rowvar=False), rtol=2e-2
            )
        np.testing.assert_allclose(
            loss_c.hessian(self.BAD), c * loss.hessian(self.BAD), rtol=1e-2, atol=1e-5
        )
        np.testing.assert_allclose(
            loss_c.sandwich(self.BAD).std, loss.sandwich(self.BAD).std, rtol=1e-2
        )

    def test_scale_decides_which_feature_the_loss_weights(self):
        # only y depends on the parameters here, so a small y weight makes the
        # loss nearly flat in them: the excess of BAD over GOOD shrinks by the
        # weight's order of magnitude (a pure x distance would not see BAD at all)
        loss, loss_y = self._build(None), self._build([1.0, 0.05])
        excess = float(loss(self.BAD)) - float(loss(self.GOOD))
        excess_y = float(loss_y(self.BAD)) - float(loss_y(self.GOOD))
        assert excess > 0
        assert excess_y < 0.02 * excess

    def test_validation(self):
        loss = self._build(None)
        assert loss._inputs[-1].shape == (2,)
        for bad in ([1.0], np.ones(3), [1.0, 0.0], [1.0, -1.0], [1.0, np.nan]):
            with pytest.raises(ValueError, match="scale"):
                self._build(bad)
        with pytest.raises(TypeError, match="unit_variance"):
            self._build("unit_variance")


class TestEnergyLossScores:
    """Per-point scores of the loss gradient: the closed form equals its
    autodiff definition, the gradient is the data-score mean plus the
    within-synthetic term, and the sandwich assembles from them."""

    @staticmethod
    def _loss() -> tuple[EnergyLoss, int, int]:
        rng = np.random.default_rng(13)
        n, m = 40, 50
        x_gen = rng.uniform(1, 10, size=n)
        x_obs_gen = x_gen + rng.normal(scale=0.1, size=n)
        y_kdt = np.linspace(5, 50, 400)
        y_err_kdt = np.full(400, 0.5)
        x_obs = rng.uniform(1, 10, size=m)
        y_obs = 3 * x_obs + 1 + rng.normal(scale=0.6, size=m)

        def linear_jax(x, params, eps):
            return params[0] * x + params[1] + params[2] * eps[0]

        return (
            construct_energy_loss(
                linear_jax,
                x_obs,
                y_obs,
                x_gen,
                x_obs_gen,
                y_kdt=y_kdt,
                y_err_kdt=y_err_kdt,
                seed=0,
            ),
            n,
            m,
        )

    @staticmethod
    def _d(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.sqrt(jnp.maximum(energy._jax_cdist_sq(a, b), energy._SQRT_FLOOR))

    def test_closed_form_matches_autodiff(self):
        loss, n, m = self._loss()
        params = jnp.asarray([3.0, 1.0, 0.6], dtype=jnp.float32)
        inputs = loss._inputs
        obs = inputs[0]
        pts = lambda p: energy._synthetic_points(p, inputs, func_x2y_jax=loss.func_x2y_jax)  # noqa: E731

        def a_one(p, xi):
            return 2.0 * jnp.mean(self._d(xi[None, :], pts(p)))

        a_ad = jax.vmap(lambda xi: jax.grad(a_one)(params, xi))(obs)

        def b_one(p, j):
            all_pts = pts(p)
            cross = 2.0 * jnp.mean(self._d(all_pts[j][None, :], obs))
            within = (n / (n - 1)) * 2.0 * jnp.mean(self._d(all_pts[j][None, :], all_pts))
            return cross - within

        b_ad = jax.vmap(lambda j: jax.grad(b_one)(params, j))(jnp.arange(n))
        a, b = loss.scores(params)
        assert a.shape == (m, 3)
        assert b.shape == (n, 3)
        # float32 accumulations differ between the vmapped gradient and the
        # matrix form (and between platforms): 1e-3 relative
        np.testing.assert_allclose(a, np.asarray(a_ad), rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(b, np.asarray(b_ad), rtol=1e-3, atol=2e-3)
        # a pair whose float32 squared distance cancels to the floor gets zero
        # weight, as in the autodiff gradient: coordinates of order 1000 with
        # a separation of 0.01 lose the squared distance in float32, and the
        # ratio dy / 1e-6 would otherwise dominate the score
        x_obs_t = np.array([1000.0, 1000.5, 1010.0, 1020.0])
        y_obs_t = np.array([1000.0, 1001.0, 1010.0, 1020.0])
        x_gen_t = np.array([1000.01, 1010.0, 1020.0])
        x_obs_gen_t = np.array([1000.005, 1010.0, 1020.0])

        def linear_jax(x, params, eps):
            return params[0] * x + params[1] + params[2] * eps[0]

        loss_t = construct_energy_loss(
            linear_jax,
            x_obs_t,
            y_obs_t,
            x_gen_t,
            x_obs_gen_t,
            y_kdt=np.linspace(999.0, 1021.0, 20),
            y_err_kdt=np.full(20, 0.1),
            seed=0,
        )
        inputs = list(loss_t._inputs)
        inputs[3] = inputs[3].at[:, 0].set(0.0)  # no scatter on the touching point
        loss_t._inputs = tuple(inputs)
        a_t, b_t = loss_t.scores(jnp.asarray([1.0, 0.0, 1.0], dtype=jnp.float32))
        # unmasked, the touching pair alone would contribute ~1e4 * |J| here
        assert np.all(np.abs(a_t[0]) < 10 * np.abs(a_t[1:]).max(axis=0))
        assert np.all(np.abs(b_t[0]) < 10 * np.abs(b_t[1:]).max(axis=0))

    def test_gradient_is_data_score_mean_plus_within_term(self):
        loss, n, _ = self._loss()
        params = jnp.asarray([3.0, 1.0, 0.6], dtype=jnp.float32)
        inputs = loss._inputs
        pts = lambda p: energy._synthetic_points(p, inputs, func_x2y_jax=loss.func_x2y_jax)  # noqa: E731

        def within(p):
            d = self._d(pts(p), pts(p)) * (1.0 - jnp.eye(n, dtype=p.dtype))
            return jnp.sum(d) / (n * (n - 1))

        a, _ = loss.scores(params)
        grad = loss.value_and_grad(params)[1]
        np.testing.assert_allclose(
            np.asarray(grad),
            np.asarray(a).mean(axis=0) - np.asarray(jax.grad(within)(params)),
            rtol=1e-4,
            atol=1e-6,
        )

    def test_sandwich_assembles_from_the_pieces(self):
        loss, n, m = self._loss()
        params = jnp.asarray([3.0, 1.0, 0.6], dtype=jnp.float32)
        sw = loss.sandwich(params)
        assert sw.cov.shape == (3, 3)
        np.testing.assert_allclose(sw.cov, sw.data + sw.simulation, rtol=1e-6)
        np.testing.assert_allclose(sw.cov, sw.cov.T, rtol=1e-6)
        assert np.all(np.linalg.eigvalsh(sw.cov) >= -1e-10)
        assert np.all(np.diag(sw.data) > 0)
        assert np.all(np.diag(sw.simulation) > 0)
        np.testing.assert_allclose(sw.std, np.sqrt(np.diag(sw.cov)))
        # manual assembly from the Hessian and the score covariances
        h_inv = np.linalg.inv(loss.hessian(params))
        a, b = loss.scores(params)
        expected = (
            h_inv @ (np.cov(a, rowvar=False, ddof=1) / m) @ h_inv
            + h_inv @ (np.cov(b, rowvar=False, ddof=1) / n) @ h_inv
        )
        np.testing.assert_allclose(sw.cov, expected, rtol=1e-5)


class TestMatmulPrecision:
    """Every device matmul of the package asks for the arrays' full
    precision: a device whose float32 default is reduced (TF32 on Ampere and
    later rounds the inputs to ten mantissa bits) would otherwise return
    sums accurate to about 1e-3, and the statistics are exact to the dtype's
    roundoff on every device only with the pin at every site. The guard reads
    every module's source: a matmul (``@``, ``dot``, ``matmul``, ``einsum``,
    ``dot_general``) inside a function annotated with a jax array, nested
    ones included, carries a ``precision``; one inside a function annotated
    with numpy is the host's; one inside a function annotated with neither is
    reported unclassified."""

    @staticmethod
    def _matmuls(path: Path) -> tuple[list[int], list[int]]:
        """Line numbers of the module's matmuls: those without a
        ``precision`` inside functions annotated with a jax array (nested
        ones included), and those inside functions annotated with neither
        jax nor numpy."""
        tree = ast.parse(path.read_text())
        unpinned: list[int] = []
        unclassified: list[int] = []

        def visit(node: ast.AST, kind: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.FunctionDef):
                    args = child.args.args + child.args.kwonlyargs
                    annotations = [a.annotation for a in args if a.annotation is not None]
                    if child.returns is not None:
                        annotations.append(child.returns)
                    text = " ".join(ast.unparse(a) for a in annotations)
                    if "jax" in text:
                        kind = "jax"
                    elif "numpy" in text or "np." in text:
                        kind = "numpy"
                    visit(child, kind)
                    continue
                is_matmul_call = isinstance(child, ast.Call) and (
                    isinstance(child.func, ast.Attribute)
                    and child.func.attr in {"dot", "matmul", "einsum", "dot_general"}
                    and not any(keyword.arg == "precision" for keyword in child.keywords)
                )
                is_at = isinstance(child, ast.BinOp) and isinstance(child.op, ast.MatMult)
                if is_at or is_matmul_call:
                    if kind == "jax":
                        unpinned.append(child.lineno)
                    elif kind == "unclassified":
                        unclassified.append(child.lineno)
                visit(child, kind)

        visit(tree, "unclassified")
        return unpinned, unclassified

    def test_every_module_of_the_package_is_held_to_the_pin(self):
        package = Path(energy.__file__).parent.parent
        modules = sorted(package.rglob("*.py"))
        assert len(modules) > 10
        for path in modules:
            unpinned, unclassified = self._matmuls(path)
            assert unpinned == [], f"{path.name}: {unpinned}"
            assert unclassified == [], f"{path.name}: {unclassified}"

    def test_the_guard_sees_a_bare_matmul(self, tmp_path):
        source = "def f(a: jax.Array, b: jax.Array) -> jax.Array:\n    return a @ b\n"
        path = tmp_path / "bare.py"
        path.write_text(source)
        assert self._matmuls(path) == ([2], [])
        path.write_text(source.replace("a @ b", "exact_dot(a, b)"))
        assert self._matmuls(path) == ([], [])
        # a numpy function is not held to the pin; an unannotated one is reported
        path.write_text(source.replace("jax.Array", "np.ndarray"))
        assert self._matmuls(path) == ([], [])
        path.write_text("def f(a, b):\n    return a @ b\n")
        assert self._matmuls(path) == ([], [2])
        # a module-level matmul is unclassified too
        path.write_text("import jax.numpy as jnp\n\nc = jnp.ones(2) @ jnp.ones(2)\n")
        assert self._matmuls(path) == ([], [3])
