"""Check the final decision on a linear model with inconsistent equality rows."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from model.meas_model import EstimateResult
from secore.se_bdr_engine import run_electric_terminal_alm_projection


def test_contradictory_equalities_revoke_convergence():
    # The main weighted least-squares optimum is x=0. The two equalities
    # require x=1 and x=-1, so every possible state misses at least one by 1.
    H = csr_matrix([[1.0], [1.0]])
    z = np.array([1.0, -1.0])
    x = np.zeros(1)
    result = EstimateResult(True, 1, 1.0, 0.0, 1.0, x, H @ x, z - H @ x, H, None, [], None)
    out = run_electric_terminal_alm_projection(
        SimpleNamespace(n_state=1), result, weight_vec=np.ones(2), eq_rows=np.arange(2),
        z_vec=z, evaluate_and_residual_fn=lambda y: (H @ y, z - H @ y),
        residual_from_z_est_fn=np.subtract, jacobian_fn=lambda y: H,
        clip_bounds_fn=lambda base, y: y, valid_state_fn=lambda y: np.isfinite(y).all(),
        weighted_objective_fn=lambda w, r: 0.5 * np.dot(w * r, r), tol_eq=1e-5,
    )
    assert not out.converged
    assert out.projection_eq_error == 1.0
    assert out.projection_eq_tolerance == 1e-5
    assert out.projection_max_correction == 0.0
