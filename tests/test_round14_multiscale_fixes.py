"""第十四轮跨五档数量级（5 ~ 50,000 节点）状态估计数学新原理、算法新方法与程序新 Bug 专项回归测试。"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from model.gas_model import load_gas_network_from_e_file
from secore.fluid_se import FluidStateEstimator
from secore.gas_se import GasStateEstimator
from secore.se_math import (
    compute_adaptive_bad_threshold,
    observability_rank_details,
    run_equilibrated_alm_manifold_projection,
    select_dominant_critical_outliers_for_reanchor,
    sparse_structural_rank,
)


def _base_se_params(max_iter: int = 200) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6,
        max_iter=max_iter,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=200,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=20,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-6,
        power_flow_max_iter=80,
        power_flow_min_voltage=0.1,
    )


def test_empty_measurement_jacobian_rank_and_single_node_fluid_observability(tmp_path: Path):
    """验证零行雅可比 (0 x n) 在 _rank 与 observability_rank_details 中安全返回秩 0，且全盲微气网自动补伪量测收敛。"""
    H_empty_sparse = csr_matrix((0, 4), dtype=np.float64)
    assert FluidStateEstimator._rank(H_empty_sparse) == 0

    H_empty_dense = np.zeros((0, 3), dtype=np.float64)
    rank, deficiency, svals, weak = observability_rank_details(H_empty_dense, 3)
    assert rank == 0
    assert deficiency == 3
    assert svals.size == 0
    assert len(weak) == 3

    e_file = tmp_path / "single_gas.e"
    m_file = tmp_path / "single_gas.meas"
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.78 0.96 0.017 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure pressure_min pressure_max run_stat",
                "# 1 gn_1 50.0 1.0 200.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set run_stat",
                "# 1 gs_1 1 PRESSURE 50.0 0.0 1",
                "</GasSource>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 全部真实量测 valid=0，触发初始 H.shape == (0, 1)
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m_1 GasNode gn_1 PRESSURE 100.0 0 50.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_g = load_gas_network_from_e_file(str(e_file))
    est = GasStateEstimator(net_g, m_file, parameters=_base_se_params(200))
    obs = est.analyze_observability(add_pseudo=True)
    assert obs.observable
    assert obs.deficiency == 0
    assert est.max_iter == 200
    rc = est.run(remove_bad_data=True, verbose=False)
    assert rc == 0
    assert est.result is not None and est.result.converged


def test_critical_outlier_soft_reanchor_dominance_and_rank_preservation():
    """验证 1-hop 局部源头主导性认证：源头临界强粗差执行保秩降权，受可删粗差涂抹的无辜临界行严格豁免。"""
    # 构造 4 列状态，行 0 为单度临界行（仅连列 0），行 1、2 为连列 (0,1) 与 (1,2) 的可删支路，行 3、4 支撑列 2、3
    H = csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # row 0: critical on col 0 ( wait: col 0 also in row 1, make row 0 sole on col 3 )
                [1.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, -1.0, 0.0],
                [0.0, 0.0, 1.0, -1.0],  # col 3 only in row 4 -> row 4 is single-degree critical!
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    weights = np.full(6, 100.0, dtype=np.float64)
    base_rank = sparse_structural_rank(H)
    assert base_rank == 4

    # 场景 A：临界行 4 自身是源头巨型强粗差 (norm=120)，相邻可删行 3 被涂抹至 norm=25 -> 应精准重锚行 4
    norm_a = np.array([0.5, 0.8, 0.6, 25.0, 120.0, 0.4], dtype=np.float64)
    re_a = select_dominant_critical_outliers_for_reanchor(
        H,
        critical_rows=[4],
        usable_rows=[3],
        normalized=norm_a,
        weights=weights,
        base_threshold=3.0,
    )
    assert len(re_a) == 1
    row_id, new_w = re_a[0]
    assert row_id == 4
    assert 0.0 < new_w <= 0.2
    w_after = weights.copy()
    w_after[row_id] = new_w
    assert sparse_structural_rank(H[w_after > 0.0]) == base_rank

    # 场景 B：可删行 3 才是真粗差 (norm=150)，临界行 4 仅被涂抹至 norm=40 -> 严格豁免临界行 4，先删可删行 3
    norm_b = np.array([0.5, 0.8, 0.6, 150.0, 40.0, 0.4], dtype=np.float64)
    re_b = select_dominant_critical_outliers_for_reanchor(
        H,
        critical_rows=[4],
        usable_rows=[3],
        normalized=norm_b,
        weights=weights,
        base_threshold=3.0,
    )
    assert re_b == []


def test_small_bucket_empirical_bayes_and_jacobian_induced_heteroscedastic_envelope():
    """验证微网小样本细分通道经验贝叶斯校准与异构导纳雅可比诱导包络，且纯高斯同构算例严格零改动。"""
    rng = np.random.default_rng(202614)
    # 1) 纯高斯小噪声下（40 条电侧 + 5 条热侧小桶 + 1 个真粗差），小桶阈值保持 tau_scale 不膨胀
    norm_clean = np.abs(rng.standard_normal(45)) * 0.85
    norm_clean[44] = 18.0  # 热侧第 5 个测点为真粗差
    w_clean = np.full(45, 25.0, dtype=np.float64)
    g_clean = np.array([12] * 40 + [33] * 5, dtype=np.int64)
    tau_c, r_thr_c = compute_adaptive_bad_threshold(
        3.0,
        45,
        normalized=norm_clean,
        weights=w_clean,
        group_ids=g_clean,
        min_bucket_size=8,
    )
    eff_44 = float(r_thr_c[44]) if r_thr_c is not None else tau_c
    assert eff_44 < 6.0 and norm_clean[44] > eff_44

    # 2) 多能微网全网 20% 随机大偏差下，仅含 5 条测点的有名值温度通道 (g=33) 自动获经验贝叶斯包络保护
    norm_noisy = np.concatenate([np.full(40, 6.0), np.array([22.0, 26.0, 29.0, 31.0, 35.0])])
    _, r_thr_n = compute_adaptive_bad_threshold(
        3.0,
        45,
        normalized=norm_noisy,
        weights=w_clean,
        group_ids=g_clean,
        min_bucket_size=8,
    )
    assert r_thr_n is not None
    assert np.all(r_thr_n[40:] > norm_noisy[40:])

    # 3) 异构导纳率通道（80 条普通支路 nu=1.0, 20 条超低阻开关支路 nu=100.0，自身潮流 z~0 但受电压微扰诱导残差 ~80）
    n_tot = 100
    nu_vec = np.array([1.0] * 80 + [100.0] * 20, dtype=np.float64)
    w_het = np.full(n_tot, 25.0, dtype=np.float64)
    z_val = np.full(n_tot, 0.01, dtype=np.float64)
    z_est = np.full(n_tot, -0.01, dtype=np.float64)  # 轻载过零反号，幅值 mu_i == 0
    norm_het = np.array(
        list(rng.uniform(0.5, 2.0, size=79)) + [45.0] + list(rng.uniform(55.0, 95.0, size=20)),
        dtype=np.float64,
    )
    g_het = np.full(n_tot, 12, dtype=np.int64)
    _, r_thr_h = compute_adaptive_bad_threshold(
        3.0,
        n_tot,
        normalized=norm_het,
        weights=w_het,
        group_ids=g_het,
        z_values=z_val,
        z_est=z_est,
        jacobian_row_norms=nu_vec,
        min_bucket_size=12,
    )
    assert r_thr_h is not None
    # 普通导纳支路上的 45.0 真粗差被精准检出，而超低阻轻载支路的诱导波动被包络屏蔽
    assert norm_het[79] > r_thr_h[79]
    assert int(np.count_nonzero(norm_het[80:] > r_thr_h[80:])) <= 2


def test_alm_bucketed_outlier_softening_closes_dc_tight_balance_under_cross_domain_noise():
    """验证 ALM 在高权有名值背景残差与低权支路残余粗差共存时，按权重量级分桶软化粗差并精确闭合紧零注入。"""
    # 2 个状态 x=[x0, x1]，紧约束 x0 - x1 = 0 (row 20, w=1e5)
    # 12 条低权电支路测点 (w=25)，其中 row 0 为紧邻 x0 的未删强粗差 (z=3.0)，其余在 0 附近；
    # 另有 12 条高权有名值背景行 (w=1e4) 具有正常有名值波动 r~0.3 (u = 100*0.3 = 30)，测试不淹没低权桶粗差。
    z_target = np.zeros(25, dtype=np.float64)
    z_target[0] = 3.0
    z_target[12:24] = 0.25
    w_base = np.array([25.0] * 12 + [1.0e4] * 12 + [1.0e5], dtype=np.float64)
    rows = list(range(25)) + [24]
    cols = [0] + [0 if i % 2 == 0 else 1 for i in range(1, 24)] + [0, 1]
    vals = [1.0] * 24 + [1.0, -1.0]
    H_const = csr_matrix((vals, (rows, cols)), shape=(25, 2), dtype=np.float64)

    def _eval(xv: np.ndarray):
        ze = np.asarray(H_const @ xv, dtype=np.float64)
        return ze, z_target - ze

    x_init = np.array([0.05, 0.0], dtype=np.float64)
    ze0, r0 = _eval(x_init)
    eq_rows = np.array([24], dtype=np.int64)
    x_p, _, r_p, did_u, fin_err = run_equilibrated_alm_manifold_projection(
        x_init,
        ze0,
        r0,
        w_base,
        eq_rows,
        evaluate_fn=_eval,
        jacobian_fn=lambda _x: H_const,
        tol_eq=1.0e-7,
        max_outer=6,
        max_inner=3,
    )
    assert did_u
    assert abs(float(r_p[24])) < 1.0e-6
    assert fin_err < 1.0e-6
    assert abs(float(x_p[0] - x_p[1])) < 1.0e-6


def test_user_specified_and_default_200_max_iter_respected_without_hardcoded_final_cap():
    """验证状态估计器默认单轮迭代上限为 200 次，且终轮精确求解不硬编码 64/80 步覆盖用户指定的 max_iter。"""
    import inspect
    from algorithm_parameters import load_se_parameters
    from secore.ac_se import ACStateEstimator
    from secore.hybrid_se import HybridStateEstimator

    p_default = _base_se_params()
    assert p_default.max_iter == 200

    # 检查终轮精算方法源码不再包含硬编码 64 / 80 步截断
    src_ac = inspect.getsource(ACStateEstimator._estimate_with_bad_data_removal_impl)
    src_hyb = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    src_fl = inspect.getsource(FluidStateEstimator.estimate_with_bad_data_removal)
    assert "fin_me_cap" not in src_hyb
    assert "fin_f_cap" not in src_fl
    assert "_fin_cap = iter_cap if iter_cap is not None else (80" not in src_ac

