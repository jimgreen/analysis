"""第 73 轮。显式运行 python -m pytest -q --tb=short reviews/round73/checks.py 。

按正确性预期断言，用于审查和修复后复验。不修改仓库模型或生产代码。
"""
from pathlib import Path
import sys

import numpy as np
import pytest

from secore.hybrid_se import HybridStateEstimator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
try:
    from test_round74_lf_inputs_and_se_reference import (
        test_nonfinite_load_must_not_yield_successful_nan_output,
        test_removed_voltage_must_not_still_anchor_solution,
        test_load_change_should_not_depend_on_result_mode,
        test_failed_prepare_invalidates_old_solution,
        test_reprepared_optional_tables_match_fresh_case,
    )
    from test_round75_se_jacobian import (
        test_reported_jacobian_matches_final_state_and_finite_difference,
        test_held_jacobian_is_stable,
    )
    import test_water_network_lf_se as water
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("coupled", [False, True])
def test_water_reuse_and_jacobian_controls(tmp_path, coupled):
    if coupled:
        water.test_ac_water_coupled_lf_and_se(tmp_path)
        name = "ac_water"
    else:
        water.test_water_only_lf_and_se(tmp_path)
        name = "water_only"
    calc = HybridStateEstimator(tmp_path / (name + ".e"), tmp_path / (name + ".meas"), parameters=water._se_params())
    for _ in range(2):
        calc.run(remove_bad_data=False)
        r = calc.multi_energy_estimate_result
        assert r.converged
        x = r.x.copy()
        evaluate = calc._evaluate_multi_energy
        np.testing.assert_allclose(evaluate(x), r.z_est, atol=1e-8)
        J = calc._multi_energy_jacobian_sparse(x).toarray()
        h = 1e-6
        fd = np.column_stack([(evaluate(x+d) - evaluate(x-d)) / (2*h) for d in np.eye(x.size)*h])
        assert np.max(abs(fd - J)) < 1e-6
