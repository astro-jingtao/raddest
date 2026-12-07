import multiprocessing
import warnings

import joblib
import numpy as np
import pytest

import raddest.grid_search as grid_search_module
from raddest.grid_search import (
    _set_search,
    _settled,
    _sobol_points,
    child_seeds,
    flag_bad,
    gen_grid,
    gen_new_grid_mean_std,
    gen_new_grid_quantile,
    get_weighted_res,
    grid_search,
    qmc_search,
    quantile,
    zoom_in_grid,
)


def quad_compare(k, b, c):
    # (stat, p) pair minimized near (k, b, c) = (2, 1, 0.5)
    r = (k - 2) ** 2 + (b - 1) ** 2 + (c - 0.5) ** 2
    return r, np.exp(-10 * r)


def quad_compare_seeded(k, b, c, seed=None):
    # the per-point backend hands every point its seed keyword
    return quad_compare(k, b, c)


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


class TestQmcSearch:
    """The quasi-random counterpart of grid_search: the searched parameter
    points are a scrambled Sobol set of the box."""

    AXES = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
    BATCH = staticmethod(TestGridSearchBatch.quad_batch)

    def test_points_fill_the_box_and_follow_the_seed(self):
        points = _sobol_points(self.AXES, 128, seed=0)
        assert points.shape == (128, 3)
        assert (points >= [1, 0, 0]).all()
        assert (points <= [3, 2, 1]).all()
        # a quasi-random set shares no coordinate between two points, where a
        # grid has n_par - 1 neighbours on every axis of every point
        for j in range(3):
            assert np.unique(points[:, j]).size == 128
        np.testing.assert_array_equal(points, _sobol_points(self.AXES, 128, seed=0))
        assert not np.array_equal(points, _sobol_points(self.AXES, 128, seed=1))
        # a (low, high) pair stands for the axis it spans
        np.testing.assert_allclose(points, _sobol_points([(1, 3), (0, 2), (0, 1)], 128, seed=0))

    def test_power_of_two_scans_every_axis_in_equal_bins(self):
        unit = _sobol_points([(0, 1)] * 3, 64, seed=0)
        for j in range(3):
            counts = np.bincount((unit[:, j] * 64).astype(int), minlength=64)
            np.testing.assert_array_equal(counts, np.ones(64, dtype=int))

    def test_any_count_is_a_point_set_and_draws_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = qmc_search(quad_compare, self.AXES, parser, batch_func=self.BATCH, n_points=100)
        assert res.shape == (100, 5)

    def test_batch_matches_pointwise(self):
        kw = {"n_points": 128, "seed": 0}
        res_point = qmc_search(quad_compare_seeded, self.AXES, parser, num_process=2, **kw)
        res_batch = qmc_search(quad_compare, self.AXES, parser, batch_func=self.BATCH, **kw)
        np.testing.assert_allclose(res_batch, res_point)

    def test_rows_carry_their_point_and_the_compare_output(self):
        res = qmc_search(
            quad_compare, self.AXES, parser, batch_func=self.BATCH, n_points=128, seed=0
        )
        points = _sobol_points(self.AXES, 128, child_seeds(0, 129)[0])
        np.testing.assert_allclose(res[:, :3], points)
        stat = ((points - [2, 1, 0.5]) ** 2).sum(axis=1)
        np.testing.assert_allclose(res[:, 3], stat)
        np.testing.assert_allclose(res[:, 4], np.exp(-10 * stat))

    def test_every_point_gets_its_own_child_seed(self):
        seen = []

        def compare(k, b, c, seed=None):
            seen.append(seed)
            return quad_compare(k, b, c)

        with joblib.parallel_backend("threading", n_jobs=2):
            qmc_search(compare, self.AXES, parser, num_process=2, n_points=64, seed=3)
            assert seen == child_seeds(3, 65)[1:]
            assert len(set(seen)) == 64
            seen.clear()
            qmc_search(compare, self.AXES, parser, num_process=2, n_points=8)
        assert seen == [None] * 8

    def test_n_points_below_one_raises(self):
        with pytest.raises(ValueError, match="n_points must be at least 1"):
            qmc_search(quad_compare, self.AXES, parser, batch_func=self.BATCH, n_points=0)

    def test_set_search_is_the_grid_or_the_point_set(self):
        assert _set_search(None) is grid_search
        res = _set_search(64)(quad_compare, self.AXES, parser, batch_func=self.BATCH, seed=0)
        np.testing.assert_allclose(
            res,
            qmc_search(quad_compare, self.AXES, parser, batch_func=self.BATCH, n_points=64, seed=0),
        )

    def test_zoom_in_searches_each_round_s_box(self):
        boxes = [[(axis[0], axis[-1]) for axis in self.AXES]]
        searched = []

        def recording_gen(res_arr, **kwargs):
            axes = gen_new_grid_mean_std(res_arr, n=3, **kwargs)
            boxes.append([(axis[0], axis[-1]) for axis in axes])
            return axes

        def recording_batch(points):
            searched.append(np.array(points, dtype=float))
            return self.BATCH(points)

        res_arr = zoom_in_grid(
            quad_compare,
            self.AXES,
            4,
            parser,
            recording_gen,
            print_mean_std=lambda m, s: None,
            max_i=6,
            batch_func=recording_batch,
            n_points=64,
            seed=0,
        )
        # every round is a 64-point set whatever n the grid generator was
        # given, and the points lie in the box the round's axes span
        assert len(searched) == len(boxes)
        for points, box in zip(searched, boxes):
            assert points.shape == (64, 3)
            assert (points >= [lo for lo, _ in box]).all()
            assert (points <= [hi for _, hi in box]).all()
        assert res_arr.shape == (64, 5)
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert best[0] == pytest.approx(2.0, abs=0.1)
        assert best[1] == pytest.approx(1.0, abs=0.1)
        # the zoom closes on the optimum: the last box is narrower than the first
        first_width = max(hi - lo for lo, hi in boxes[0])
        last_width = max(hi - lo for lo, hi in boxes[-1])
        assert last_width < first_width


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
