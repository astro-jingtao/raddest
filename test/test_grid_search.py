import multiprocessing
import warnings

import joblib
import numpy as np
import pytest

import raddest.grid_search as grid_search_module
from raddest.grid_search import (
    _settled,
    flag_bad,
    gen_grid,
    gen_new_grid_mean_std,
    gen_new_grid_quantile,
    get_weighted_res,
    grid_search,
    quantile,
    zoom_in_grid,
)


def quad_compare(k, b, c):
    # (stat, p) pair minimized near (k, b, c) = (2, 1, 0.5)
    r = (k - 2) ** 2 + (b - 1) ** 2 + (c - 0.5) ** 2
    return r, np.exp(-10 * r)


def parser(res, iargs):
    res_arr = np.zeros((len(res), 5))
    for i, (r, a) in enumerate(zip(res, iargs)):
        res_arr[i, :] = (*a, r[0], r[1])
    return res_arr


class TestGridSearch:
    def test_grid_search_runs(self):
        params = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
        res_arr = grid_search(quad_compare, params, parser, num_process=2)
        assert res_arr.shape == (18, 5)
        # the best point is the closest grid point to (2, 1, 0.5)
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert best[0] == pytest.approx(2.0)
        assert best[1] == pytest.approx(1.0)

    def test_threading_context_runs_the_grid_on_threads(self):
        # the documented route to joblib's threading backend: a
        # parallel_backend context around the call; the default runs loky
        # workers, the context threads of the main process, same results
        def compare(a, b, seed=None):
            return multiprocessing.current_process().name, a + b

        def pair_parser(res, iargs):
            return np.array([(*i, r[1], r[0]) for i, r in zip(iargs, res)], dtype=object)

        params = [np.linspace(0, 1, 3), np.linspace(0, 1, 3)]
        loky = grid_search(compare, params, pair_parser, num_process=2, seed=0)
        assert all(str(name).startswith("LokyProcess") for name in loky[:, 3])
        with joblib.parallel_backend("threading", n_jobs=2):
            threads = grid_search(compare, params, pair_parser, num_process=2, seed=0)
        assert all(str(name) == "MainProcess" for name in threads[:, 3])
        np.testing.assert_array_equal(loky[:, :3], threads[:, :3])

    def test_worker_start_warning_is_filtered(self, monkeypatch):
        # the numpy backend starts its workers with fork and exec; the warning
        # jax registers before every fork does not reach the caller
        fork_message = (
            "os.fork() was called. os.fork() is incompatible with multithreaded "
            "code, and JAX is multithreaded, so this will likely lead to a deadlock."
        )

        def fake_parallel(**kwargs):
            def run(jobs):
                warnings.warn(fork_message, RuntimeWarning, stacklevel=2)
                return [f(*a, **kw) for f, a, kw in jobs]

            return run

        monkeypatch.setattr(grid_search_module, "Parallel", fake_parallel)
        params = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            res_arr = grid_search(quad_compare, params, parser, num_process=2)
        assert res_arr.shape == (18, 5)
        assert not [w for w in seen if str(w.message) == fork_message]

    def test_zoom_in_grid_verbose_and_converge(self, capsys):
        params = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
        res_arr = zoom_in_grid(
            quad_compare,
            params,
            4,
            parser,
            gen_new_grid_mean_std,
            print_mean_std=lambda m, s: print("mean", m, "std", s),
            num_process=2,
            max_i=3,
            verbose=True,
        )
        assert res_arr.shape[1] == 5
        assert "mean" in capsys.readouterr().out

    def test_zoom_in_grid_max_iterations(self, capsys):
        params = [np.linspace(1, 3, 2), np.linspace(0, 2, 2), np.linspace(0, 1, 2)]

        def drifting_grid(res_arr, *, n_par, w_index, **kwargs):
            # each call shifts the grid, so the weighted means keep moving
            # and the convergence check never passes
            drifting_grid.i = getattr(drifting_grid, "i", 0) + 1
            off = 0.3 * drifting_grid.i
            return [np.linspace(1 + off, 3 + off, 3) for _ in range(n_par)]

        res_arr = zoom_in_grid(
            quad_compare,
            params,
            4,
            parser,
            drifting_grid,
            print_mean_std=lambda m, s: None,
            num_process=2,
            max_i=2,
            verbose=True,
        )
        assert res_arr.shape[1] == 5
        assert "max iteration reached" in capsys.readouterr().out


class TestZoomInEarlyStop:
    """The noise-aware settled rule of zoom_in_grid."""

    @staticmethod
    def _rounds(**kw) -> tuple[np.ndarray, int]:
        params = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
        calls = {"n": 0}

        def counting_gen_new_grid(res_arr, **kwargs):
            calls["n"] += 1
            return gen_new_grid_mean_std(res_arr, **kwargs)

        res_arr = zoom_in_grid(
            quad_compare,
            params,
            4,
            parser,
            counting_gen_new_grid,
            print_mean_std=lambda m, s: None,
            num_process=2,
            **kw,
        )
        # one regeneration per round the loop ran
        return res_arr, calls["n"]

    def test_noiseless_zoom_settles_before_max_i(self, capsys):
        res_arr, rounds = self._rounds(max_i=20, verbose=True)
        assert rounds < 20
        assert "settled" in capsys.readouterr().out
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert best[0] == pytest.approx(2.0, abs=0.1)
        assert best[1] == pytest.approx(1.0, abs=0.1)

    def test_early_stop_off_runs_every_round(self, capsys):
        rounds = self._rounds(max_i=4, early_stop=False, verbose=True)[1]
        assert rounds == 4
        assert "max iteration reached" in capsys.readouterr().out

    def test_patience_is_honoured(self):
        rounds_1 = self._rounds(max_i=20, stop_patience=1)[1]
        rounds_3 = self._rounds(max_i=20, stop_patience=3)[1]
        assert rounds_3 - rounds_1 == 2

    def test_noisy_zoom_with_a_center_at_zero_settles(self, capsys):
        # a noisy compare whose optimum sits at b = 0: the center's relative
        # change is meaningless there, the standard-error rule still settles
        calls = {"n": 0}

        def noisy_zero_compare(k, b, c):
            calls["n"] += 1
            rng = np.random.default_rng(calls["n"])
            r = (k - 2) ** 2 + b**2 + (c - 0.5) ** 2
            return r, np.clip(np.exp(-10 * r) + rng.normal(0, 0.05), 1e-6, None)

        params = [np.linspace(1, 3, 3), np.linspace(-1, 1, 3), np.linspace(0, 1, 2)]
        res_arr = zoom_in_grid(
            noisy_zero_compare,
            params,
            4,
            parser,
            gen_new_grid_mean_std,
            print_mean_std=lambda m, s: None,
            num_process=2,
            max_i=30,
            stop_patience=3,
            verbose=True,
        )
        out = capsys.readouterr().out
        assert "settled" in out
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert abs(best[1]) < 0.3

    def test_drifting_grid_never_settles(self, capsys):
        params = [np.linspace(1, 3, 2), np.linspace(0, 2, 2), np.linspace(0, 1, 2)]

        def drifting_grid(res_arr, *, n_par, w_index, **kwargs):
            drifting_grid.i = getattr(drifting_grid, "i", 0) + 1
            off = 0.3 * drifting_grid.i
            return [np.linspace(1 + off, 3 + off, 3) for _ in range(n_par)]

        zoom_in_grid(
            quad_compare,
            params,
            4,
            parser,
            drifting_grid,
            print_mean_std=lambda m, s: None,
            num_process=2,
            max_i=2,
            verbose=True,
        )
        assert "max iteration reached" in capsys.readouterr().out

    def test_settled_rule(self):
        se = np.array([0.01, 0.01])
        center = np.array([1.0, 0.0])
        far = np.array([1.03, -0.03])
        near = np.array([1.015, -0.015])
        # two standard errors is 0.02: a move of 0.03 is not settled, 0.015 is
        assert not _settled(center, far, se, sigma=2.0, rtol=1e-3, atol=1e-3)
        assert _settled(center, near, se, sigma=2.0, rtol=1e-3, atol=1e-3)
        assert _settled(center, far, se, sigma=2.0, rtol=0.0, atol=0.05)
        assert _settled(center, center, se, sigma=2.0, rtol=1e-3, atol=1e-3)
        # the tolerance pair is a floor: a zero standard error still settles
        # a center that moved less than atol
        assert _settled(center, near, np.zeros(2), sigma=0.0, rtol=0.0, atol=0.02)
        assert not _settled(center, far, np.zeros(2), sigma=0.0, rtol=0.0, atol=0.02)
        assert not _settled(np.full(2, np.nan), near, se, sigma=1e9, rtol=0.0, atol=1e9)


class TestGridSearchBatch:
    """The batch_func evaluation hook (jax grid backend)."""

    @staticmethod
    def quad_batch(params_grid) -> np.ndarray:
        # vectorized twin of quad_compare over grid rows
        k, b, c = params_grid[:, 0], params_grid[:, 1], params_grid[:, 2]
        r = (k - 2) ** 2 + (b - 1) ** 2 + (c - 0.5) ** 2
        return np.stack([r, np.exp(-10 * r)], axis=1)

    def test_grid_search_batch_matches_pointwise(self):
        params = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
        res_point = grid_search(quad_compare, params, parser, num_process=2)
        res_batch = grid_search(quad_compare, params, parser, batch_func=self.quad_batch)
        np.testing.assert_allclose(res_batch, res_point)

    def test_zoom_in_grid_batch_converges(self):
        params = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
        res_arr = zoom_in_grid(
            quad_compare,
            params,
            4,
            parser,
            gen_new_grid_mean_std,
            print_mean_std=lambda m, s: None,
            max_i=3,
            batch_func=self.quad_batch,
        )
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert best[0] == pytest.approx(2.0, abs=0.1)
        assert best[1] == pytest.approx(1.0, abs=0.1)


class TestGenNewGrid:
    def test_mean_std_scalars_and_lists(self):
        res_arr = np.zeros((4, 6))
        res_arr[:, :3] = np.array(
            [[1.9, 0.9, 0.4], [2.1, 1.1, 0.6], [1.8, 0.8, 0.3], [2.2, 1.2, 0.7]]
        )
        res_arr[:, 5] = 1.0

        grid_s = gen_new_grid_mean_std(res_arr, n_par=3, w_index=5, n=5)
        grid_l = gen_new_grid_mean_std(
            res_arr,
            n_par=3,
            w_index=5,
            n=[5, 5, 5],
            n_sigma=[2, 2, 2],
            d_par_min=[0.2, 0.2, 0.2],
            range_par=[[-5, 5], [-5, 5], [-5, 5]],
        )
        for gs, gl in zip(grid_s, grid_l):
            np.testing.assert_allclose(gs, gl)

    def test_quantile_scalars_and_lists(self):
        res_arr = np.zeros((4, 6))
        res_arr[:, :3] = np.array(
            [[1.9, 0.9, 0.4], [2.1, 1.1, 0.6], [1.8, 0.8, 0.3], [2.2, 1.2, 0.7]]
        )
        res_arr[:, 5] = 1.0

        grid_s = gen_new_grid_quantile(res_arr, n_par=3, w_index=5, n=5)
        grid_l = gen_new_grid_quantile(
            res_arr,
            n_par=3,
            w_index=5,
            n=[5, 5, 5],
            q_low=[0.16, 0.16, 0.16],
            q_up=[0.84, 0.84, 0.84],
            d_par_min=[0.2, 0.2, 0.2],
            range_par=[[-5, 5], [-5, 5], [-5, 5]],
        )
        for gs, gl in zip(grid_s, grid_l):
            np.testing.assert_allclose(gs, gl)

    def test_gen_grid_clips_to_range(self):
        grid = gen_grid(0.0, 10.0, 10.0, 5, [-1.0, 1.0])
        assert grid.min() >= -1.0
        assert grid.max() <= 1.0


class TestWeightedRes:
    def test_mean_std(self):
        xs = np.array([[1.0, 3.0], [2.0, 4.0]])
        w = np.array([1.0, 3.0])
        mean, std = get_weighted_res(xs, w)
        assert mean[0] == pytest.approx(2.5)
        assert mean[1] == pytest.approx(3.5)
        assert (std >= 0).all()

    def test_std_floor(self):
        xs = np.array([[1.0, 1.0], [1.0, 1.0]])
        w = np.array([1.0, 1.0])
        _mean, std = get_weighted_res(xs, w, std_min=0.5)
        assert std[0] == pytest.approx(0.5)


class TestQuantile:
    def test_unweighted_matches_numpy(self):
        x = np.linspace(0, 1, 101)
        res = quantile(x, [0.25, 0.5, 0.75])
        np.testing.assert_allclose(res, [0.25, 0.5, 0.75], atol=0.01)

    def test_weighted(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        w = np.array([1.0, 1.0, 1.0, 1.0])
        res = quantile(x, [0.5], weights=w)
        # the weighted cdf normalizes by cumsum[:-1][-1], giving 2.5 here
        assert res[0] == pytest.approx(2.5, abs=0.01)

    def test_too_few_samples_returns_nan(self):
        res = quantile(np.array([1.0]), [0.5], N_min=2)
        assert np.isnan(res[0])

    def test_invalid_quantile_raises(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            quantile(np.arange(10.0), [1.5])

    def test_weight_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Dimension mismatch"):
            quantile(np.arange(10.0), [0.5], weights=np.ones(3))


def test_flag_bad():
    x = np.array([0.0, np.nan, np.inf, 1.0])
    np.testing.assert_array_equal(flag_bad(x), [False, True, True, False])
