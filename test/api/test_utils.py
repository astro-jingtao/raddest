import numpy as np
import pytest

from raddest.api.utils import to_each_piece_params, to_each_piece_params_studentT


class TestToEachPieceParams:
    def test_two_pieces(self):
        # (b0, x0, k1, k2, dx1, sig)
        params = [0.0, 1.0, 2.0, 3.0, 0.5, 0.1]
        k_lst, b_lst, x_lst, sig = to_each_piece_params(2, params)
        assert list(k_lst) == [2.0, 3.0]
        # second intercept: (k1 - k2) * x0 + b0 = -1
        assert list(b_lst) == [0.0, -1.0]
        assert list(x_lst) == [1.0]
        assert sig == 0.1

    def test_student_t_variant(self):
        # (b0, x0, k1, k2, dx1, df, sig)
        params = [0.0, 1.0, 2.0, 3.0, 0.5, 7.0, 0.1]
        k_lst, _b_lst, _x_lst, sig, df = to_each_piece_params_studentT(2, params)
        assert list(k_lst) == [2.0, 3.0]
        assert df == 7.0
        assert sig == 0.1

    @pytest.mark.parametrize(
        ("n_piece", "params", "each_piece_params"),
        [
            (2, (0, 1, 2, 2, 3), ((2, 2), (0, 0), (1,), 3)),
            (3, (1, 2, 3, 4, -2, 5, 6), ((3, 4, -2), (1, -1, 41), (2, 7), 6)),
        ],
    )
    def test_to_each_piece_params(self, n_piece, params, each_piece_params):
        for p, p_tar in zip(to_each_piece_params(n_piece, params), each_piece_params):
            assert np.allclose(p, p_tar)
