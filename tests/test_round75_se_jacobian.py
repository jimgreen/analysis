"""电侧状态估计终态雅可比、稀疏快照和坏数据判别的回归。"""
from dataclasses import replace

import numpy as np
import pytest

from model.meas_model import TableBackedMeasurementList
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_array_plan import measurement_table_take

import test_se_consistency as cases


def make_estimator(tmp_path, kind, via_hybrid=False):
    if kind == "hybrid":
        paths = cases._generate_hybrid_case(4, 4, tmp_path)
        cls = HybridStateEstimator
    elif kind == "ac":
        paths = cases._generate_ac_case(4, tmp_path)
        cls = ACStateEstimator
    else:
        paths = cases._generate_dc_case(4, tmp_path)
        cls = DCStateEstimator
    if via_hybrid:
        cls = HybridStateEstimator
    estimator = cls(*paths, parameters=cases.SE_PARAMS)
    estimator.prepare()
    return estimator


@pytest.mark.parametrize("kind,via_hybrid", [
    ("ac", False), ("dc", False), ("ac", True), ("dc", True), ("hybrid", True),
])
def test_reported_jacobian_matches_final_state_and_finite_difference(tmp_path, kind, via_hybrid):
    calc = make_estimator(tmp_path, kind, via_hybrid)
    calc.run(remove_bad_data=False)
    r = calc.estimate_result
    assert r.converged
    x = r.x.copy()
    delivered = r.H.toarray()
    recomputed = calc.jacobian(x)
    np.testing.assert_allclose(calc.evaluate(x), r.z_est, rtol=0, atol=1e-9)
    h = 1e-6
    numerical = np.column_stack([
        (calc.evaluate(x + d) - calc.evaluate(x - d)) / (2 * h) for d in np.eye(x.size) * h
    ])
    assert np.max(abs(recomputed - numerical)) < 1e-6
    assert np.max(abs(delivered - numerical)) < 1e-6


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
@pytest.mark.parametrize("output", ["dense", "sparse", "saved"])
def test_held_jacobian_is_stable(tmp_path, kind, output):
    calc = make_estimator(tmp_path, kind)
    if output == "saved":
        calc.run(remove_bad_data=False)
        x = calc.estimate_result.x
        first = calc.estimate_result.H
    else:
        x = calc.initial_state() + np.random.default_rng(12).normal(0, 0.006, calc.n_state)
        first = calc.jacobian(x) if output == "dense" else calc.jacobian_sparse(x)
    held = first if output == "dense" else first.data
    before = held.copy()
    calc.jacobian_sparse(x + 0.01)
    assert np.array_equal(held, before), np.max(abs(held - before))


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_sparse_snapshots_own_data_and_structure(tmp_path, kind):
    calc = make_estimator(tmp_path, kind)
    x = calc.initial_state()
    first = calc.jacobian_sparse(x)
    second = calc.jacobian_sparse(x)
    for name in ("data", "indices", "indptr"):
        assert not np.shares_memory(getattr(first, name), getattr(second, name))
    first.data[:] = 0
    first.eliminate_zeros()
    np.testing.assert_array_equal(calc.jacobian_sparse(x).toarray(), second.toarray())


def with_branch_bias(tmp_path, kind, offset):
    gen, cls = {
        "ac": (cases._generate_ac_case, ACStateEstimator),
        "dc": (cases._generate_dc_case, DCStateEstimator),
        "hybrid": (lambda n, folder: cases._generate_hybrid_case(n, n, folder), HybridStateEstimator),
    }[kind]
    path, z = gen(4, tmp_path)
    rows = z.read_text(encoding="utf8").splitlines()
    index = next(i for i, line in enumerate(rows) if line.startswith("# 5 "))
    fields = rows[index].split()
    assert fields[5] == "P_FROM"
    fields[-1] = str(float(fields[-1]) + offset)
    rows[index] = " ".join(fields)
    z.write_text("\n".join(rows) + "\n", encoding="utf8")
    return cls(path, z, parameters=cases.SE_PARAMS)


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
@pytest.mark.parametrize("remove", [False, True])
def test_final_diagnostics_use_retained_rows_and_final_state(tmp_path, kind, remove):
    calc = with_branch_bias(tmp_path, kind, 110.0)
    calc.run(remove_bad_data=remove)
    r = calc.estimate_result
    assert r.converged
    assert [item.measurement.idx for item in calc.removed_bad_data] == ([5] if remove else [])
    table = r.measurement_table
    assert (5 in table.idx) != remove
    kept = TableBackedMeasurementList(table, normalized=True)
    H = calc.jacobian(r.x, kept)
    expected = H.T @ (table.weight[:, None] * H)
    if r.gain is not None:
        gain = r.gain.toarray() if hasattr(r.gain, "toarray") else r.gain
        np.testing.assert_allclose(gain, expected, rtol=1e-10, atol=1e-7)
    np.testing.assert_allclose(r.H.toarray(), H, rtol=1e-12, atol=1e-12)
    assert r.observability.rank == np.linalg.matrix_rank(H) == calc.n_state
    assert r.observability.measurement_count == H.shape[0]

    # 仅保留前三条节点电压，其中一条固定。局部秩为 2，不能沿用全量测的满秩结论。
    subset = TableBackedMeasurementList(measurement_table_take(table, np.arange(3)), normalized=True)
    partial = calc.observability_analysis(r.x, subset)
    assert not partial.observable
    assert partial.rank == np.linalg.matrix_rank(H[:3]) == 2
    assert partial.deficiency == calc.n_state - 2
    assert r.observability.observable
    np.testing.assert_allclose(r.H.toarray(), H, rtol=1e-12, atol=1e-12)

    # 换用独立的结果和稀疏矩阵，强制重建诊断因子。
    reference = replace(r, H=calc.jacobian_sparse(r.x, kept), gain=None)
    expected_bad, norm = calc.identify_bad_data(reference)
    np.testing.assert_allclose(calc.normalized_residual, norm, rtol=1e-7, atol=1e-9)
    assert [b.measurement.idx for b in calc.bad_items] == [b.measurement.idx for b in expected_bad]


@pytest.mark.parametrize("kind,offset,expected", [
    ("ac", 77.5314, []), ("dc", 81.333, [5]),
])
def test_threshold_decision_uses_final_jacobian(tmp_path, kind, offset, expected):
    # 构造门限 3 附近的两组支路量测。旧线性化点会令交流多删一行、直流漏删一行。
    calc = with_branch_bias(tmp_path, kind, offset)
    calc.run(remove_bad_data=False)
    r = calc.estimate_result
    fresh = replace(r, H=calc.jacobian_sparse(r.x), gain=None)
    bad, norm = calc.identify_bad_data(fresh)
    assert abs(norm[4] - 3.0) < 1e-4
    assert [b.measurement.idx for b in bad] == expected
    assert [b.measurement.idx for b in calc.bad_items] == expected
    calc.run(remove_bad_data=True)
    assert calc.converged
    assert [b.measurement.idx for b in calc.removed_bad_data] == expected
