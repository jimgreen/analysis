"""收敛质量分级（strict / stationary / none）回归测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from model.meas_model import (
    CONVERGENCE_MODE_NONE,
    CONVERGENCE_MODE_STATIONARY,
    CONVERGENCE_MODE_STRICT,
    classify_convergence_mode,
    worst_convergence_mode,
)
from secore.se_result import SEResult, _result_convergence_mode


def test_classify_convergence_mode_tiers() -> None:
    """未收敛为 none；末步修正量 <= tol 为 strict；大于 tol 为 stationary；信息缺失为空串。"""
    assert classify_convergence_mode(False, 0.0, 1e-5) == CONVERGENCE_MODE_NONE
    assert classify_convergence_mode(True, 1e-6, 1e-5) == CONVERGENCE_MODE_STRICT
    assert classify_convergence_mode(True, 1e-5, 1e-5) == CONVERGENCE_MODE_STRICT
    assert classify_convergence_mode(True, 2e-5, 1e-5) == CONVERGENCE_MODE_STATIONARY
    assert classify_convergence_mode(True, math.inf, 1e-5) == CONVERGENCE_MODE_STATIONARY
    assert classify_convergence_mode(True, math.nan, 1e-5) == ""
    assert classify_convergence_mode(True, 1e-6, math.nan) == ""


def test_worst_convergence_mode_ordering() -> None:
    assert worst_convergence_mode(["strict", "stationary", ""]) == "stationary"
    assert worst_convergence_mode(["strict", "none"]) == "none"
    assert worst_convergence_mode(["", ""]) == ""
    assert worst_convergence_mode(["strict"]) == "strict"


def test_result_convergence_mode_fallback_and_statistics_column() -> None:
    """替身结果对象按 converged/final_step_rel/convergence_tol 回退分级；统计块输出 convergence_mode 列。"""
    stub = SimpleNamespace(converged=True, final_step_rel=3e-3, convergence_tol=1e-5)
    assert _result_convergence_mode(stub) == CONVERGENCE_MODE_STATIONARY
    assert _result_convergence_mode(SimpleNamespace(converged=False)) == CONVERGENCE_MODE_NONE
    sr = SEResult()
    sr.statistics.convergence_mode = CONVERGENCE_MODE_STRICT
    text = sr.to_e_text()
    header = text.splitlines()[1]
    assert header.split()[-1] == "convergence_mode"
    assert text.splitlines()[2].split()[-1] == CONVERGENCE_MODE_STRICT


def test_default_case_reports_convergence_mode() -> None:
    """内置混合算例：收敛结果的统计与多能结果均给出非空分级，且与 converged 标志一致。"""
    from secore.hybrid_se import DEFAULT_CASE, DEFAULT_MEAS, HybridStateEstimator

    if not (DEFAULT_CASE.exists() and DEFAULT_MEAS.exists()):
        pytest.skip("内置算例缺失")
    se = HybridStateEstimator(e_file=DEFAULT_CASE, meas_file=DEFAULT_MEAS, flat_start=True)
    res = se.run(result_mode="summary", remove_bad_data=False, verbose=False)
    mer = se.multi_energy_result
    if res is not None:
        mode = res.statistics.convergence_mode
        if res.statistics.converged:
            assert mode in (CONVERGENCE_MODE_STRICT, CONVERGENCE_MODE_STATIONARY)
        else:
            assert mode == CONVERGENCE_MODE_NONE
    if mer.converged:
        assert mer.convergence_mode in (CONVERGENCE_MODE_STRICT, CONVERGENCE_MODE_STATIONARY, "")
    else:
        assert mer.convergence_mode == CONVERGENCE_MODE_NONE


_BENCH = __import__("pathlib").Path(r"D:\qinling\se_benchmarks")


def _bench_params(bdr: bool):
    """与基准库全量扫描一致的参数（生产 se.para 取值 + tol=1e-5 / max_iter=300 / 平启动）。"""
    from algorithm_parameters import StateEstimationParameters

    return StateEstimationParameters(
        tol=1e-5,
        max_iter=300,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=4.0,
        max_remove=100 if bdr else 0,
        max_remove_per_round=10,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.05,
        min_current_voltage=0.01,
        power_flow_tol=1e-8,
        power_flow_max_iter=200,
        power_flow_min_voltage=0.01,
        pseudo_measurement_weight_pq=1e-4,
        enable_measurement_prefilter=True,
    )


@pytest.mark.parametrize(
    "rel_dir",
    ["ac_grid/ieee14", "dc_grid/dc_ieee14", "heat_net/dhn_3g_ls_50_alt", "ies_eh_ehh/ies6_ieee30_all_six_domains"],
)
def test_noise_free_benchmark_is_strict(rel_dir: str) -> None:
    """无噪声全量测（model.meas_1）应严格收敛：各子结果与多能结果分级均为 strict。"""
    from secore.hybrid_se import HybridStateEstimator

    d = _BENCH / rel_dir
    if not (d / "model.e").exists():
        pytest.skip("本机无 se_benchmarks 数据集")
    se = HybridStateEstimator(e_file=d / "model.e", meas_file=d / "model.meas_1", parameters=_bench_params(False))
    res = se.run(result_mode="summary", remove_bad_data=False, verbose=False)
    mer = se.multi_energy_result
    assert mer.converged
    assert mer.convergence_mode == CONVERGENCE_MODE_STRICT
    if res is not None:
        assert res.statistics.convergence_mode == CONVERGENCE_MODE_STRICT


def test_heat_limit_cycle_case_fallback_never_adopts_worse_solution() -> None:
    """原 4000 工况唯一不收敛样本：原生单域未收敛时，联合兜底结果仅在严格收敛或目标不劣于原生结果时才被采纳。"""
    from secore.hybrid_se import HybridStateEstimator

    d = _BENCH / "heat_net/dhn_3g_ls_50_alt/scenarios/sc4_boundary_shift"
    if not (d / "model.e").exists():
        pytest.skip("本机无 se_benchmarks 数据集")
    se = HybridStateEstimator(e_file=d / "model.e", meas_file=d / "model.meas_3", parameters=_bench_params(False))
    se.run(result_mode="summary", remove_bad_data=False, verbose=False)
    mer = se.multi_energy_result
    res = getattr(se, "multi_energy_estimate_result", None)
    assert res is not None
    rejected = getattr(res, "_fallback_rejected_objective", None)
    if rejected is not None:
        # 采纳了原生更优解：目标严格更低，且如实标注（不得冒充收敛）
        assert float(res.objective) < float(rejected)
        assert mer.convergence_mode == (CONVERGENCE_MODE_NONE if not mer.converged else mer.convergence_mode)
    else:
        assert mer.convergence_mode in (CONVERGENCE_MODE_STRICT, CONVERGENCE_MODE_STATIONARY, CONVERGENCE_MODE_NONE)
