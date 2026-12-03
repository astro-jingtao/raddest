"""The suite's fixture flows reproduce the mock's generator at the suite's
scale — the gate every inversion test on them rests on."""

from conftest import TRUE_PARAMS, make_obs_data
import numpy as np
import pytest

from raddest.api.fitter import LogLinearEnergyPT, LogLinearKS

# 50 fresh samples: the gate's bound is then alpha + 3 * sqrt(alpha (1 - alpha) / 50)
# = 0.05 + 0.092, still far below the 26-40% rejection rate of the few-step
# flows it has to catch, at half the suite time of 100.
R_FRESH = 50
ALPHA = 0.05


@pytest.mark.slow
class TestFixtureFlowsPassGoodnessOfFit:
    def test_generator_level_at_the_suite_scale(self, session_flows):
        """With the truth as parameters, the flow-based generator is compared
        with R fresh true-generator samples of the fixture's size (400
        points) through the inversion's own tests; the rejection rate at
        alpha is the generator's goodness of fit. A flow trained for a few
        steps rejects in a quarter to two fifths of them; the gate is the
        binomial 3-sigma bound of a calibrated test."""
        xflow, yflow = session_flows
        theta = (TRUE_PARAMS["k"], TRUE_PARAMS["b"], TRUE_PARAMS["sig"])
        reg_ks = LogLinearKS(xflow, yflow, seed=0)
        reg_e = LogLinearEnergyPT(
            xflow, yflow, permutations=200, backend="jax", seed=0, weight="permutation"
        )
        rejected_ks, rejected_e = 0, 0
        for i in range(R_FRESH):
            x_t, _, y_t, _ = make_obs_data(seed=10_000 + i)
            _, p_ks = reg_ks.ks_test(
                theta, x_t, y_t, N=150, M=400, permutations=200, seed=20_000 + i
            )
            _, p_e = reg_e.energy_test(
                theta, x_t, y_t, N=150, M=400, permutations=200, two_tailed=False, seed=20_000 + i
            )
            rejected_ks += p_ks <= ALPHA
            rejected_e += p_e <= ALPHA
        bound = ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / R_FRESH)
        assert rejected_ks / R_FRESH <= bound, rejected_ks
        assert rejected_e / R_FRESH <= bound, rejected_e

    def test_flow_level_against_the_fixture_data(self, session_flows, obs_data):
        """Each flow against the data it was fitted on, on its (value, error)
        plane, at a level a single draw of a calibrated test clears."""
        x_obs, x_err, y_obs, y_err = obs_data
        for flow, v, e in zip(session_flows, (x_obs, y_obs), (x_err, y_err)):
            _, p = flow.energy_test(
                v,
                e,
                N=400,
                M=400,
                permutations=200,
                scale="unit_variance",
                two_tailed=False,
                seed=1,
            )
            assert p >= 0.01, p
