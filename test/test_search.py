import multiprocessing
import warnings

import joblib
import numpy as np
import pytest

import raddest.search as search_module
from raddest.search import (
    _settled,
    _sobol_points,
    box_to_grid,
    child_seeds,
    clip_box,
    flag_bad,
    gen_new_box_mean_std,
    gen_new_box_quantile,
    get_weighted_res,
    grid_search,
    normalize_search,
    normalize_single_search,
    qmc_search,
    quantile,
    zoom_in_search,
)

AXES = [np.linspace(1, 3, 3), np.linspace(0, 2, 3), np.linspace(0, 1, 2)]
BOX = [(1, 3), (0, 2), (0, 1)]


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


def quad_batch(params) -> np.ndarray:
    # vectorized twin of quad_compare over the parameter rows
    k, b, c = params[:, 0], params[:, 1], params[:, 2]
    r = (k - 2) ** 2 + (b - 1) ** 2 + (c - 0.5) ** 2
    return np.stack([r, np.exp(-10 * r)], axis=1)


class TestGridSearch:
    def test_grid_search_runs(self):
        res_arr = grid_search(quad_compare, AXES, parser, num_process=2)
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

        monkeypatch.setattr(search_module, "Parallel", fake_parallel)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            res_arr = grid_search(quad_compare, AXES, parser, num_process=2)
        assert res_arr.shape == (18, 5)
        assert not [w for w in seen if str(w.message) == fork_message]

    def test_each_axis_is_a_1d_array_of_values(self):
        with pytest.raises(ValueError, match="axis 1 of the grid must be a 1-D array"):
            grid_search(quad_compare, [AXES[0], [[0, 1]]], parser, batch_func=quad_batch)
        # a (low, high) pair is a two-point axis: a valid, if coarse, grid
        res = grid_search(quad_compare, BOX, parser, batch_func=quad_batch)
        assert res.shape == (8, 5)


class TestZoomInSearch:
    def test_verbose_and_converge(self, capsys):
        res_arr = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            gen_new_box_mean_std,
            method="grid",
            n_grid_init=[3, 3, 2],
            print_mean_std=lambda m, s: print("mean", m, "std", s),
            num_process=2,
            max_i=3,
            verbose=True,
        )
        assert res_arr.shape[1] == 5
        assert "mean" in capsys.readouterr().out

    def test_max_iterations(self, capsys):
        def drifting_box(res_arr, *, n_par, w_index, **kwargs):
            # each call shifts the box, so the weighted means keep moving
            # and the convergence check never passes
            drifting_box.i = getattr(drifting_box, "i", 0) + 1
            off = 0.3 * drifting_box.i
            return [(1 + off, 3 + off)] * n_par

        res_arr = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            drifting_box,
            method="grid",
            n_grid_init=2,
            n_grid=2,
            print_mean_std=lambda m, s: None,
            num_process=2,
            max_i=2,
            verbose=True,
        )
        assert res_arr.shape[1] == 5
        assert "max iteration reached" in capsys.readouterr().out

    def test_the_grid_is_laid_on_the_box_with_n_grid_points_per_axis(self):
        searched = []

        def recording_batch(points):
            searched.append(np.array(points, dtype=float))
            return quad_batch(points)

        res_arr = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            gen_new_box_mean_std,
            method="grid",
            print_mean_std=lambda m, s: None,
            max_i=2,
            n_grid_init=[3, 3, 2],
            n_grid=[3, 4, 5],
            batch_func=recording_batch,
            refine=True,
            n_grid_refine=4,
            seed=0,
        )
        # the first round uses n_grid_init (3 x 3 x 2), every zoom round a
        # 3 x 4 x 5 grid on the box the generator returned, the refinement a
        # 4^3 grid on the box read off the last round
        assert [s.shape for s in searched] == [(18, 3), (60, 3), (60, 3), (64, 3)]
        for points in searched[1:3]:
            for j, n in enumerate([3, 4, 5]):
                np.testing.assert_allclose(np.unique(points[:, j]).size, n)
        np.testing.assert_array_equal(res_arr[:, :3], searched[-1])


class TestZoomInEarlyStop:
    """The noise-aware settled rule of zoom_in_search."""

    @staticmethod
    def _rounds(**kw) -> tuple[np.ndarray, int]:
        calls = {"n": 0}

        def counting_gen_new_box(res_arr, **kwargs):
            calls["n"] += 1
            return gen_new_box_mean_std(res_arr, **kwargs)

        res_arr = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            counting_gen_new_box,
            method="grid",
            n_grid_init=[3, 3, 2],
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

        box = [(1, 3), (-1, 1), (0, 1)]
        res_arr = zoom_in_search(
            noisy_zero_compare,
            box,
            4,
            parser,
            gen_new_box_mean_std,
            method="grid",
            n_grid_init=[3, 3, 2],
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

    def test_drifting_box_never_settles(self, capsys):
        def drifting_box(res_arr, *, n_par, w_index, **kwargs):
            drifting_box.i = getattr(drifting_box, "i", 0) + 1
            off = 0.3 * drifting_box.i
            return [(1 + off, 3 + off)] * n_par

        zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            drifting_box,
            method="grid",
            n_grid_init=2,
            n_grid=2,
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


class TestZoomInSearchBatch:
    """The batch_func evaluation hook (jax backend)."""

    def test_grid_search_batch_matches_pointwise(self):
        res_point = grid_search(quad_compare, AXES, parser, num_process=2)
        res_batch = grid_search(quad_compare, AXES, parser, batch_func=quad_batch)
        np.testing.assert_allclose(res_batch, res_point)

    def test_zoom_in_batch_converges(self):
        res_arr = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            gen_new_box_mean_std,
            method="grid",
            n_grid_init=[3, 3, 2],
            print_mean_std=lambda m, s: None,
            max_i=3,
            batch_func=quad_batch,
        )
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert best[0] == pytest.approx(2.0, abs=0.1)
        assert best[1] == pytest.approx(1.0, abs=0.1)


class TestQmcSearch:
    """The quasi-random counterpart of grid_search: the searched parameter
    points are a scrambled Sobol set of a box."""

    def test_points_fill_the_box_and_follow_the_seed(self):
        points = _sobol_points(np.array(BOX), 128, seed=0)
        assert points.shape == (128, 3)
        assert (points >= [1, 0, 0]).all()
        assert (points <= [3, 2, 1]).all()
        # a quasi-random set shares no coordinate between two points, where a
        # grid has n_par - 1 neighbours on every axis of every point
        for j in range(3):
            assert np.unique(points[:, j]).size == 128
        np.testing.assert_array_equal(points, _sobol_points(np.array(BOX), 128, seed=0))
        assert not np.array_equal(points, _sobol_points(np.array(BOX), 128, seed=1))

    def test_power_of_two_scans_every_axis_in_equal_bins(self):
        unit = _sobol_points(np.array([(0, 1)] * 3), 64, seed=0)
        for j in range(3):
            counts = np.bincount((unit[:, j] * 64).astype(int), minlength=64)
            np.testing.assert_array_equal(counts, np.ones(64, dtype=int))

    def test_a_count_that_is_not_a_power_of_two_is_rounded_up_with_a_notice(self, capsys):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = qmc_search(quad_compare, BOX, parser, batch_func=quad_batch, n_points=100, seed=0)
        assert res.shape == (128, 5)
        assert "n_points=100 is not a power of 2, rounding to 128" in capsys.readouterr().out
        # a power of two is taken as it is, in silence
        res_128 = qmc_search(quad_compare, BOX, parser, batch_func=quad_batch, n_points=128, seed=0)
        np.testing.assert_array_equal(res, res_128)
        assert capsys.readouterr().out == ""

    def test_batch_matches_pointwise(self):
        kw = {"n_points": 128, "seed": 0}
        res_point = qmc_search(quad_compare_seeded, BOX, parser, num_process=2, **kw)
        res_batch = qmc_search(quad_compare, BOX, parser, batch_func=quad_batch, **kw)
        np.testing.assert_allclose(res_batch, res_point)

    def test_rows_carry_their_point_and_the_compare_output(self):
        res = qmc_search(quad_compare, BOX, parser, batch_func=quad_batch, n_points=128, seed=0)
        points = _sobol_points(np.array(BOX), 128, child_seeds(0, 129)[0])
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
            qmc_search(compare, BOX, parser, num_process=2, n_points=64, seed=3)
            assert seen == child_seeds(3, 65)[1:]
            assert len(set(seen)) == 64
            seen.clear()
            qmc_search(compare, BOX, parser, num_process=2, n_points=8)
        assert seen == [None] * 8

    def test_n_points_below_one_raises(self):
        with pytest.raises(ValueError, match="n_points must be at least 1"):
            qmc_search(quad_compare, BOX, parser, batch_func=quad_batch, n_points=0)

    def test_the_box_is_one_finite_low_high_pair_per_parameter(self):
        with pytest.raises(ValueError, match=r"one \(low, high\) pair per parameter"):
            qmc_search(quad_compare, AXES, parser, batch_func=quad_batch, n_points=8)
        with pytest.raises(ValueError, match=r"finite, with low < high"):
            qmc_search(
                quad_compare, [(1, 3), (2, 0), (0, 1)], parser, batch_func=quad_batch, n_points=8
            )
        with pytest.raises(ValueError, match=r"finite, with low < high"):
            qmc_search(
                quad_compare,
                [(1, 3), (0, np.nan), (0, 1)],
                parser,
                batch_func=quad_batch,
                n_points=8,
            )
        with pytest.raises(ValueError, match=r"one \(low, high\) pair per parameter"):
            qmc_search(
                quad_compare, [(1, 3, 2), (0, 2), (0, 1)], parser, batch_func=quad_batch, n_points=8
            )


class TestNormalizeSearch:
    """Entry-point normalization of ``method``, the six counts, and
    cross-method checking (``check='raise'|'warn'|'skip'``)."""

    def test_grid_defaults_and_custom_counts(self):
        _, cell_widths, n_init, n, n_refine = normalize_search("grid", n_par=3)
        assert n_init == [10, 10, 10]
        assert n == [10, 10, 10]
        assert n_refine == [20, 20, 20]
        # n_grid_init falls back to n_grid and n_grid_refine defaults to 2 * n_grid
        _, _, n_init2, n2, n_refine2 = normalize_search("grid", n_par=3, n_grid=5)
        assert n_init2 == n2 == [5, 5, 5]
        assert n_refine2 == [10, 10, 10]
        _, _, n_init3, n3, n_refine3 = normalize_search(
            "grid", n_par=3, n_grid=[3, 4, 5], n_grid_refine=[7, 8, 9]
        )
        assert n_init3 == n3 == [3, 4, 5]
        assert n_refine3 == [7, 8, 9]
        _, _, _, _, n_refine4 = normalize_search("grid", n_par=3, n_grid=[3, 4, 5])
        assert n_refine4 == [6, 8, 10]
        # single-point axis gives 0 cell width
        np.testing.assert_array_equal(cell_widths(np.array(BOX), [1, 3, 5]), [0.0, 1.0, 0.25])
        with pytest.raises(ValueError, match="expected one grid count per parameter"):
            normalize_search("grid", n_par=3, n_grid=[3, 4])
        with pytest.raises(ValueError, match="grid counts must be at least 1"):
            normalize_search("grid", n_par=3, n_grid=[3, 0, 5])
        with pytest.raises(ValueError, match="grid counts must be at least 1"):
            normalize_search("grid", n_par=3, n_grid=True)

    def test_qmc_defaults_and_custom_counts(self, capsys):
        # default n_points is nearest power of 2 to 10**n_par;
        # default n_points_refine is 2**n_par * n_points (= nearest power of 2 to 20**n_par)
        expected = {
            1: (8, 8, 16),
            2: (128, 128, 512),
            3: (1024, 1024, 8192),
            4: (8192, 8192, 131072),
        }
        for n_par, want in expected.items():
            _, _, n_init, n, n_refine = normalize_search("qmc", n_par=n_par)
            assert (n_init, n, n_refine) == want
        _, _, n_init, n, n_refine = normalize_search("qmc", n_par=3, n_points=64)
        assert (n_init, n, n_refine) == (64, 64, 512)
        _, _, n_init2, n2, n_refine2 = normalize_search(
            "qmc", n_par=3, n_points_init=50, n_points=64, n_points_refine=100
        )
        assert (n_init2, n2, n_refine2) == (64, 64, 128)
        out = capsys.readouterr().out
        assert "n_points_init=50 is not a power of 2, rounding to 64" in out
        assert "n_points_refine=100 is not a power of 2, rounding to 128" in out
        with pytest.raises(ValueError, match="n_points must be at least 1"):
            normalize_search("qmc", n_par=3, n_points=0)

    def test_cross_method_check_modes(self):
        with pytest.raises(ValueError, match="method='grid' does not use n_points"):
            normalize_search("grid", n_par=3, n_points=64)
        with pytest.raises(ValueError, match="method='qmc' does not use n_grid, n_grid_refine"):
            normalize_search("qmc", n_par=3, n_points=64, n_grid=5, n_grid_refine=10)
        with pytest.warns(UserWarning, match="method='grid' does not use n_points_refine"):
            normalize_search("grid", n_par=3, n_points_refine=128, check="warn")
        with pytest.warns(UserWarning, match="method='qmc' does not use n_grid_init"):
            normalize_search("qmc", n_par=3, n_points=64, n_grid_init=4, check="warn")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            normalize_search("grid", n_par=3, n_points=64, check="skip")
            normalize_search("qmc", n_par=3, n_points=64, n_grid=5, check="skip")
        with pytest.raises(ValueError, match="check must be one of"):
            normalize_search("grid", n_par=3, check="ignore")
        with pytest.raises(ValueError, match="method must be one of"):
            normalize_search("sobol", n_par=3, n_points=64)

    def test_single_search_edge_margins(self):
        box = np.array(BOX, dtype=float)
        _, margin_grid, n_grid = normalize_single_search("grid", n_par=3, n_grid=[4, 5, 6])
        assert n_grid == [4, 5, 6]
        np.testing.assert_array_equal(margin_grid(box, n_grid), [0.0, 0.0, 0.0])
        _, margin_qmc, n_qmc = normalize_single_search("qmc", n_par=3, n_points=64)
        assert n_qmc == 64
        np.testing.assert_allclose(margin_qmc(box, n_qmc), [(hi - lo) / 64 for lo, hi in BOX])
        _, _, n_qmc_default = normalize_single_search("qmc", n_par=3)
        assert n_qmc_default == 1024

    def test_zoom_in_search_takes_box_and_method_keyword_only(self, capsys):
        with pytest.raises(TypeError, match="method"):
            zoom_in_search(
                quad_compare,
                BOX,
                4,
                parser,
                gen_new_box_mean_std,
                print_mean_std=lambda m, s: None,
            )
        with pytest.raises(ValueError, match="method='grid' does not use n_points"):
            zoom_in_search(
                quad_compare,
                BOX,
                4,
                parser,
                gen_new_box_mean_std,
                method="grid",
                n_points=64,
                print_mean_std=lambda m, s: None,
                batch_func=quad_batch,
            )
        # method='qmc' without n_points uses the nearest power of 2 to 10**n_par
        res_default = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            gen_new_box_mean_std,
            method="qmc",
            print_mean_std=lambda m, s: None,
            batch_func=quad_batch,
            max_i=0,
            refine=False,
            seed=0,
        )
        assert res_default.shape == (1024, 5)
        # every method takes a box, never grid axes
        with pytest.raises(ValueError, match=r"one \(low, high\) pair per parameter"):
            zoom_in_search(
                quad_compare,
                AXES,
                4,
                parser,
                gen_new_box_mean_std,
                method="grid",
                print_mean_std=lambda m, s: None,
                batch_func=quad_batch,
            )
        with pytest.raises(ValueError, match="method must be one of"):
            zoom_in_search(
                quad_compare,
                BOX,
                4,
                parser,
                gen_new_box_mean_std,
                method="sobol",
                n_points=64,
                print_mean_std=lambda m, s: None,
                batch_func=quad_batch,
            )
        # a count that is not a power of two is rounded up once, before the loop;
        # omitted n_points_refine defaults to 2**n_par * n_points (8 * 128 = 1024)
        res = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            gen_new_box_mean_std,
            method="qmc",
            n_points=100,
            print_mean_std=lambda m, s: None,
            batch_func=quad_batch,
            max_i=2,
            refine=True,
            seed=0,
        )
        assert res.shape == (1024, 5)
        assert capsys.readouterr().out.count("rounding to 128") == 1


class TestZoomInSearchQmc:
    def test_every_round_is_a_point_set_of_the_round_s_box(self):
        boxes = [BOX]
        seen_cells = []
        searched = []

        def recording_gen(res_arr, **kwargs):
            seen_cells.append(np.array(kwargs["d_cell"]))
            box = gen_new_box_mean_std(res_arr, **kwargs)
            boxes.append([(low, high) for low, high in box])
            return box

        def recording_batch(points):
            searched.append(np.array(points, dtype=float))
            return quad_batch(points)

        res_arr = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            recording_gen,
            method="qmc",
            n_points=64,
            print_mean_std=lambda m, s: None,
            max_i=6,
            batch_func=recording_batch,
            seed=0,
        )
        # every round is a 64-point set of the box the generator returned
        assert len(searched) == len(boxes)
        for points, box in zip(searched, boxes):
            assert points.shape == (64, 3)
            assert (points >= [low for low, _ in box]).all()
            assert (points <= [high for _, high in box]).all()
        assert res_arr.shape == (64, 5)
        best = res_arr[np.argmax(res_arr[:, 4])]
        assert best[0] == pytest.approx(2.0, abs=0.1)
        assert best[1] == pytest.approx(1.0, abs=0.1)
        # the zoom closes on the optimum: the last box is narrower than the first
        first_width = max(high - low for low, high in boxes[0])
        last_width = max(high - low for low, high in boxes[-1])
        assert last_width < first_width
        # every call is told one cell of the round just evaluated: with 64
        # points a power of two, that round's box width over 64 on each axis
        for seen, box in zip(seen_cells, boxes):
            np.testing.assert_allclose(seen, [(high - low) / 64 for low, high in box])

    def test_init_and_refine_point_counts_are_independent(self):
        boxes = [BOX]
        seen_cells = []
        searched = []

        def recording_gen(res_arr, **kwargs):
            seen_cells.append(np.array(kwargs["d_cell"]))
            box = gen_new_box_mean_std(res_arr, **kwargs)
            boxes.append([(low, high) for low, high in box])
            return box

        def recording_batch(points):
            searched.append(np.array(points, dtype=float))
            return quad_batch(points)

        res = zoom_in_search(
            quad_compare,
            BOX,
            4,
            parser,
            recording_gen,
            method="qmc",
            n_points_init=32,
            n_points=64,
            n_points_refine=128,
            print_mean_std=lambda m, s: None,
            max_i=2,
            batch_func=recording_batch,
            refine=True,
            seed=0,
        )
        # round 0 uses n_points_init (32), zoom rounds use n_points (64),
        # refinement uses n_points_refine (128)
        assert [s.shape for s in searched] == [(32, 3), (64, 3), (64, 3), (128, 3)]
        assert res.shape == (128, 5)
        # cell width after round 0 reflects n_points_init=32; after zoom rounds n_points=64
        np.testing.assert_allclose(seen_cells[0], [(hi - lo) / 32 for lo, hi in boxes[0]])
        np.testing.assert_allclose(seen_cells[1], [(hi - lo) / 64 for lo, hi in boxes[1]])
        np.testing.assert_allclose(seen_cells[2], [(hi - lo) / 64 for lo, hi in boxes[2]])
        low = [lo for lo, _ in boxes[-1]]
        high = [hi for _, hi in boxes[-1]]
        assert (res[:, :3] >= low).all()
        assert (res[:, :3] <= high).all()


class TestGenNewBox:
    @staticmethod
    def _res_arr() -> np.ndarray:
        res_arr = np.zeros((4, 6))
        res_arr[:, :3] = np.array(
            [[1.9, 0.9, 0.4], [2.1, 1.1, 0.6], [1.8, 0.8, 0.3], [2.2, 1.2, 0.7]]
        )
        res_arr[:, 5] = 1.0
        return res_arr

    def test_mean_std_scalars_and_lists(self):
        res_arr = self._res_arr()
        box_s = gen_new_box_mean_std(res_arr, n_par=3, w_index=5, d_cell=[0.1, 0.2, 0.05])
        box_l = gen_new_box_mean_std(
            res_arr,
            n_par=3,
            w_index=5,
            d_cell=[0.1, 0.2, 0.05],
            n_sigma=[2, 2, 2],
            n_cell=[1, 1, 1],
            d_par_min=[1e-3, 1e-3, 1e-3],
            range_par=[[-5, 5], [-5, 5], [-5, 5]],
        )
        np.testing.assert_allclose(box_s, box_l)
        # the box is the weighted mean +/- max(n_cell * cell + d_par_min, n_sigma * std)
        mean, std = get_weighted_res(res_arr[:, :3].T, res_arr[:, 5])
        for j, (low, high) in enumerate(box_s):
            floor = [0.1, 0.2, 0.05][j] + 1e-3
            assert low == pytest.approx(mean[j] - max(floor, 2 * std[j]))
            assert high == pytest.approx(mean[j] + max(floor, 2 * std[j]))

    def test_collapsed_weights_regenerate_a_box_of_n_cells(self):
        # every p-value but one underflows to zero: the weighted std is 0,
        # and the next box spans n_cell cells of the current grid around the
        # surviving point, plus d_par_min — never the +-0.02 that the old
        # absolute std floor gave, nor a box locked on the point
        k_axis = np.linspace(1.0, 2.0, 11)
        b_axis = np.linspace(0.0, 1.0, 11)
        c_axis = np.linspace(0.0, 0.5, 6)
        res_arr = np.array([[a, b, c, 1.0, 0.0] for a in k_axis for b in b_axis for c in c_axis])
        survivor = np.array([1.4, 0.6, 0.2])
        res_arr[np.argmin(np.abs(res_arr[:, :3] - survivor).sum(axis=1)), 4] = 1.0
        d_cell = np.array([0.1, 0.1, 0.1])
        box = gen_new_box_mean_std(res_arr, n_par=3, w_index=4, d_cell=d_cell, d_par_min=0.0)
        for (low, high), centre in zip(box, survivor):
            assert low == pytest.approx(centre - 0.1)
            assert high == pytest.approx(centre + 0.1)
        box2 = gen_new_box_mean_std(
            res_arr, n_par=3, w_index=4, d_cell=d_cell, d_par_min=0.0, n_cell=2
        )
        for (low, high), centre in zip(box2, survivor):
            assert low == pytest.approx(centre - 0.2)
            assert high == pytest.approx(centre + 0.2)
        # without the cell term the collapsed box has no width at all
        box0 = gen_new_box_mean_std(
            res_arr, n_par=3, w_index=4, d_cell=d_cell, d_par_min=0.0, n_cell=0
        )
        for low, high in box0:
            assert low == high

    def test_the_grid_laid_on_the_box(self):
        box = [(1.0, 3.0), (0.0, 1.0), (0.5, 0.6)]
        for axis, (low, high) in zip(box_to_grid(box, 5), box):
            np.testing.assert_allclose(axis, np.linspace(low, high, 5))
        np.testing.assert_allclose(box_to_grid(box, [3, 4, 2])[1], np.linspace(0, 1, 4))
        np.testing.assert_allclose(box_to_grid(box, 3)[0], [1.0, 2.0, 3.0])

    def test_quantile_scalars_and_lists(self):
        res_arr = self._res_arr()
        box_s = gen_new_box_quantile(res_arr, n_par=3, w_index=5, d_cell=[0.1, 0.2, 0.05])
        box_l = gen_new_box_quantile(
            res_arr,
            n_par=3,
            w_index=5,
            d_cell=[0.1, 0.2, 0.05],
            q_low=[0.16, 0.16, 0.16],
            q_up=[0.84, 0.84, 0.84],
            n_cell=[1, 1, 1],
            d_par_min=[1e-3, 1e-3, 1e-3],
            range_par=[[-5, 5], [-5, 5], [-5, 5]],
        )
        np.testing.assert_allclose(box_s, box_l)
        # the median of four equally weighted points sits between the middle
        # two; the box is at least d_par_min wide on each side of it
        for low, high in box_s:
            assert high > low

    def test_range_clips_the_box(self):
        res_arr = self._res_arr()
        box = gen_new_box_mean_std(
            res_arr,
            n_par=3,
            w_index=5,
            d_cell=[0.1, 0.1, 0.1],
            range_par=[[1.95, 5], [0, 5], [0, 5]],
        )
        assert box[0][0] == pytest.approx(1.95)
        assert box[0][1] > 1.95

    def test_an_empty_box_is_an_error(self):
        # a center outside the allowed range by more than the half-width
        # would be a reversed axis: refused instead
        with pytest.raises(ValueError, match="empty"):
            clip_box(0.9, 1.1, (2.0, 3.0))
        assert clip_box(1.9, 3.1, (2.0, 3.0)) == (2.0, 3.0)
        assert clip_box(2.0, 3.0, (2.0, 3.0)) == (2.0, 3.0)


class TestWeightedRes:
    def test_mean_std(self):
        xs = np.array([[1.0, 3.0], [2.0, 4.0]])
        w = np.array([1.0, 3.0])
        mean, std = get_weighted_res(xs, w)
        assert mean[0] == pytest.approx(2.5)
        assert mean[1] == pytest.approx(3.5)
        assert (std >= 0).all()

    def test_no_floor(self):
        # the weighted std is what it is: zero for a degenerate axis (the
        # zoom-in's floor is the generator's, relative to the current cells)
        xs = np.array([[1.0, 1.0], [1.0, 1.0]])
        w = np.array([1.0, 1.0])
        _mean, std = get_weighted_res(xs, w)
        assert std[0] == pytest.approx(0.0)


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
