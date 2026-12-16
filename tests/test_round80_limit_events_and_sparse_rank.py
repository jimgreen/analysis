"""Numerical rank beyond the original size cutoffs and Q events along a continuation path."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags, eye, hstack, kron, vstack

from lfcore.ac_lf import CTRL_PQ, CTRL_PV, GEN_COLS, LOAD_COLS
from lfcore.continuation import trace_ac_continuation
from secore.se_math import observability_rank_details
from test_round79_ac_continuation import case, PARAMS


def connected(n, kind):
    a = csr_matrix([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.]])
    blocks = kron(eye(n), a, format="csr")
    if kind == "ring":
        change = csr_matrix((np.ones(n), (np.arange(0, 3*n, 3), np.roll(np.arange(1, 3*n, 3), 1))),
                            shape=blocks.shape)
        return blocks + change @ blocks
    col = [1., 2., 3.] if kind == "dependent" else [1., 1., 1.]
    return hstack((blocks, np.tile(col, n)[:, None]), format="csr")


@pytest.mark.parametrize("kind", ["ring", "dependent", "independent"])
def test_large_connected_dependencies(kind):
    n = 34_000
    h = connected(n, kind)
    original = h.data.copy()
    rank, deficit, _, weak = observability_rank_details(h, h.shape[1])
    expected = 2*n + int(kind == "independent")
    assert (rank, deficit) == (expected, h.shape[1]-expected)
    assert len({j for j, _ in weak}) >= deficit
    np.testing.assert_array_equal(h.data, original)


def test_restoration_permutation_and_measurement_units():
    n = 1200
    h = connected(n, "ring")
    rng = np.random.default_rng(80)
    order = rng.permutation(3*n)
    h = diags(10.**rng.uniform(-8., 8., 3*n)) @ h
    extra = eye(3*n, format="csr")[::3]
    for k in (0, 567, n):
        jac = vstack((h, extra[:k]), format="csr")[:, order]
        rank, deficit, _, _ = observability_rank_details(jac, 3*n)
        assert (rank, deficit) == (2*n+k, n-k)


def controlled(tmp_path, p, lo=-.2, hi=.1):
    ppc = case(tmp_path, power=p, pv=100)
    ppc["_gen_q_min"] = np.array([np.nan, lo])
    ppc["_gen_q_max"] = np.array([np.nan, hi])
    return ppc


P_HIT = np.sqrt(.39)


@pytest.mark.parametrize("step", [.04, .21])
@pytest.mark.parametrize("p0,p1,qlo,qhi,last", [
    (.2, .9, -.2, .1, CTRL_PQ),
    (.9, .2, -.2, .1, CTRL_PV),
    (.9, .2, .1, .7, CTRL_PQ),
    (.2, .9, .1, .7, CTRL_PV),
])
def test_limit_entry_and_release(tmp_path, step, p0, p1, qlo, qhi, last):
    first, end = (controlled(tmp_path, p, qlo, qhi) for p in (p0, p1))
    saved = end["gen"].copy()
    r = trace_ac_continuation(first, end, parameters=PARAMS, max_step=step, enforce_q_limits=True)
    assert r.status == "target" and r.solution.converged
    e = r.events[-1]
    assert e.fraction == pytest.approx((P_HIT-p0)/(p1-p0), abs=1e-6)
    assert e.action == ("limit" if last == CTRL_PQ else "release")
    assert e.rows == (1,)
    gen = r.solution.result["gen"]
    assert gen[1, GEN_COLS["control_type"]] == last
    assert qlo-1e-9 <= gen[1, GEN_COLS["q"]] <= qhi+1e-9
    assert max(abs(r.solution.get_f(r.solution.x))) < PARAMS.tol
    np.testing.assert_array_equal(saved, end["gen"])


def test_post_limit_fold_is_not_a_solution(tmp_path):
    base, target = controlled(tmp_path, .2), controlled(tmp_path, 1.2)
    assert trace_ac_continuation(base, target, parameters=PARAMS).status == "target"
    r = trace_ac_continuation(base, target, parameters=PARAMS, enforce_q_limits=True)
    assert r.status == "fold" and r.solution is None
    assert r.peak.fraction == pytest.approx(np.sqrt(1.2)-.2, abs=2e-6)
    assert len(r.events) == 1
    assert r.events[0].fraction == pytest.approx(P_HIT-.2, abs=1e-6)


def test_same_endpoint_modes_still_require_two_internal_switches(tmp_path):
    first, end = (controlled(tmp_path, p) for p in (-.9, .9))
    r = trace_ac_continuation(first, end, parameters=PARAMS, enforce_q_limits=True)
    assert r.status == "target"
    assert [e.action for e in r.events] == ["limit", "release", "limit"]
    assert [e.fraction for e in r.events] == pytest.approx([0., (.9-P_HIT)/1.8, (.9+P_HIT)/1.8], abs=1e-6)
    short = trace_ac_continuation(first, end, parameters=PARAMS, enforce_q_limits=True, max_events=1)
    assert short.status == "event_limit" and short.solution is None


def test_pure_q_ramp_and_shared_voltage_control(tmp_path):
    first, end = (controlled(tmp_path, 0.) for _ in range(2))
    for ppc in (first, end):
        ppc["gen"] = np.vstack((ppc["gen"], ppc["gen"][1]))
        ppc["gen"][2, GEN_COLS["idx"]] = 3.
        ppc["_gen_q_max"] = np.array([np.nan, .1, .2])
        ppc["_gen_q_min"] = np.array([np.nan, -.2, -.2])
    end["load"][0, LOAD_COLS["qbase"]] = .4
    r = trace_ac_continuation(first, end, parameters=PARAMS, enforce_q_limits=True)
    assert r.status == "target" and len(r.events) == 1
    assert r.events[0].fraction == pytest.approx(.75, abs=1e-6)
    assert r.events[0].rows == (1, 2)
    np.testing.assert_allclose(r.solution.result["gen"][1:, GEN_COLS["q"]], [.1, .2])


def test_fixed_reference_overload_rejects_publication(tmp_path):
    base, target = case(tmp_path, .1), case(tmp_path, .8)
    for ppc in (base, target):
        ppc["_gen_q_max"] = np.array([.1])
    r = trace_ac_continuation(base, target, parameters=PARAMS, enforce_q_limits=True)
    assert r.status == "fixed_limit_violation" and r.solution is None


@pytest.mark.parametrize("step", [.08, .25])
def test_release_window_inside_one_step(tmp_path, step):
    # A reverse-power sweep has a narrow PV interval around zero transfer.
    hi = .0001
    first, end = (controlled(tmp_path, p, hi=hi) for p in (-.9, .9))
    r = trace_ac_continuation(first, end, parameters=PARAMS, max_step=step, enforce_q_limits=True)
    hit = np.sqrt(4*hi-hi**2)
    assert r.status == "target"
    assert [e.action for e in r.events] == ["limit", "release", "limit"]
    assert [e.fraction for e in r.events] == pytest.approx([0., (.9-hit)/1.8, (.9+hit)/1.8], abs=2e-6)


def test_limited_mode_without_bounds_keeps_unrestricted_path(tmp_path):
    base, end = case(tmp_path), case(tmp_path, 1.2)
    standard = trace_ac_continuation(base, end, parameters=PARAMS)
    limited = trace_ac_continuation(base, end, parameters=PARAMS, enforce_q_limits=True)
    assert limited == standard


def test_events_outside_target_are_not_applied(tmp_path):
    base, end = controlled(tmp_path, .2), controlled(tmp_path, P_HIT-.001)
    r = trace_ac_continuation(base, end, parameters=PARAMS, max_step=.27, enforce_q_limits=True)
    assert r.status == "target" and not r.events
    assert r.solution.result["gen"][1, GEN_COLS["control_type"]] == CTRL_PV


def test_high_order_dependencies_across_overlapping_rows_and_columns():
    # Invertible left/right cyclic bidiagonal factors preserve rank and
    # destroy the block structure. Neither a shared hub nor singleton rows.
    n = 22_000
    m = 3*n
    idx = np.arange(m)
    shift = csr_matrix((np.ones(m), (idx, np.roll(idx, -1))), shape=(m, m))
    base = connected(n, "independent")[:, :-1]
    identity = eye(m, format="csr")
    h = ((identity + .5*shift) @ base @ (identity - .25*shift.T)).tocsr()
    assert h.nnz > 300_000
    assert observability_rank_details(h, m)[:2] == (2*n, n)
