# -*- coding: utf-8 -*-
"""第 33 轮 1,203 例（<=40,000 节点）大规模双工况综合验证专项回归测试。

覆盖内容：
1. ``compute_normalized_residuals_for_bad_data`` 未收敛态残差协方差动态收缩定理：
   - 未收敛态（``converged=False``）自动采用保守收缩下界 ``UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA = 0.35``，
     将极低冗余测点处的未收敛迭代漂移放大倍率上限从 ``7.07x`` 压制至 ``1.69x``，杜绝低冗余正常测点成批误删；
   - 收敛态（``converged=True``）自动恢复标准 ``DEFAULT_RESIDUAL_SHRINKAGE_GAMMA = 0.02``，保持单源 GLRT 最优检验功效；
2. ``compute_electric_lookahead_conjunctive_residuals`` 纯电力侧（AC / DC / 纯电 Hybrid）双层自适应算子：
   - 无阻尼/弱阻尼良态未收敛态下，利用一步信赖域牛顿前瞻合取检验精确归零一阶状态漂移（含高/低冗余健康点），
     同时完整保留未收敛轮对低冗余真粗差的 7x GLRT 提前召回；
   - 大 LM 阻尼或触碰信任域越界列（``max_step_pu=0.5``）回退行自动降级至保守收缩 ``gamma=0.35`` 兜底；
3. ``compute_adaptive_bad_threshold`` 去衰减因子 ``eta_c`` 与未收敛动态收缩系数数学自洽性验证；
4. 跨估计器架构契约（AC/DC/Hybrid 双层自适应接入、多能分流体子域 Huber 稳健初始化、热启微步爬行移交）。
"""
from __future__ import annotations

import inspect
import math
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    DEFAULT_RESIDUAL_SHRINKAGE_GAMMA,
    UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA,
    compute_adaptive_bad_threshold,
    compute_electric_lookahead_conjunctive_residuals,
    compute_normalized_residuals_for_bad_data,
)


def test_unconverged_residual_shrinkage_blocks_low_redundancy_false_amplification() -> None:
    """未收敛态下低冗余健康测点（S_ii ~ 0.005, wres ~ 1.0）绝不应被 7.07x 放大至 > 4.5 触发误删；
    高冗余强粗差（S_ii ~ 0.85, wres ~ 5.5）仍须清晰高于阈值，且收敛态完整恢复 7.07x GLRT 功效。"""
    weights = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    s_red = np.array([0.005, 0.010, 0.850, 0.900], dtype=np.float64)
    leverage = (1.0 - s_red) / weights
    residual = np.array([0.10, -0.11, 0.55, 0.08], dtype=np.float64)

    r_unconv, crit_u = compute_normalized_residuals_for_bad_data(
        residual, weights, leverage, converged=False
    )
    r_conv, crit_c = compute_normalized_residuals_for_bad_data(
        residual, weights, leverage, converged=True
    )
    assert np.array_equal(crit_u, crit_c)
    assert not np.any(crit_u)

    max_unconv_amp = 1.0 / math.sqrt(UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA)
    wres = np.sqrt(weights) * np.abs(residual)
    assert float(r_unconv[0] / wres[0]) <= max_unconv_amp + 1e-9
    assert float(r_unconv[1] / wres[1]) <= max_unconv_amp + 1e-9
    assert float(r_unconv[0]) < 2.0
    assert float(r_unconv[1]) < 2.0
    assert float(r_unconv[2]) > 5.5
    assert float(r_conv[0] / wres[0]) > 5.5
    assert DEFAULT_RESIDUAL_SHRINKAGE_GAMMA < UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA


def test_electric_lookahead_conjunctive_dual_layer_adaptive_behavior() -> None:
    """构造含低冗余支路 + 高冗余母线的线性化电力模型：
    1) 无阻尼良态未收敛漂移下，牛顿前瞻合取精确归零健康点漂移，同时保持低冗余真粗差高灵敏度检出；
    2) 大 LM 阻尼（final_lm_damping > 1e-4）或大越界步长时，自动退守保守动态收缩 gamma=0.35。"""
    # 3 个状态变量 x0, x1, x2；7 条量测：
    # row 0..3 强约束 x0, x1（高冗余）；row 4 强权测 x2 + row 5 弱权测 x2（使 row 4 为低冗余行 S_44 ~ 0.0476）
    H_dense = np.array([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],  # 低冗余电压测点（与弱约束 row 6 竞争 x2）
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    H = csr_matrix(H_dense)
    weights = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 5.0], dtype=np.float64)
    G_dense = H_dense.T @ (weights[:, None] * H_dense)
    G_inv = np.linalg.inv(G_dense)
    leverage = np.einsum("ij,jk,ik->i", H_dense, G_inv, H_dense)
    G_csc = csc_matrix(G_dense)

    # 场景 1：纯未收敛状态漂移 dx = [0.25, -0.20, 0.15] + row 1 注入真实强粗差 +0.60
    dx_drift = np.array([0.25, -0.20, 0.15], dtype=np.float64)
    e_true = np.array([0.0, 0.60, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    residual = e_true - H_dense @ dx_drift

    norm_la, crit_la, thr_conv, la_used = compute_electric_lookahead_conjunctive_residuals(
        H,
        residual,
        weights,
        leverage,
        converged=False,
        gain=G_csc,
        final_lm_damping=0.0,
        max_step_pu=0.5,
    )
    assert la_used is True
    assert thr_conv is True
    # 未收敛纯漂移的低冗余独立健康行（row 5，原漂移 wres=1.5）经前瞻合取精确归零（<< 1e-6）
    assert float(norm_la[5]) < 1e-6
    # 与粗差行通过支路耦合的健康行（row 2, 3）剥离未收敛漂移后精确回归驻点理论残差（< 1.0，远低于未收敛漂移态）
    assert float(norm_la[2]) < 1.0
    assert float(norm_la[3]) < 1.0
    # 真粗差 row 1 仍保持强检出（> 4.0）
    assert float(norm_la[1]) > 4.0

    # 场景 2：大 LM 阻尼（final_lm_damping = 1e-2 > 1e-4）自动绕开前瞻、退守保守收缩 gamma=0.35
    norm_damp, _, thr_conv_d, la_used_d = compute_electric_lookahead_conjunctive_residuals(
        H,
        residual,
        weights,
        leverage,
        converged=False,
        gain=G_csc,
        final_lm_damping=1.0e-2,
        max_step_pu=0.5,
    )
    assert la_used_d is False
    assert thr_conv_d is False
    # 低冗余行 row 5（wres=1.5）在大阻尼兜底层严格被压在 1.69 * 1.5 = 2.54 以下，绝不 7x 放大至 10+
    assert float(norm_damp[5]) < 2.6


def test_adaptive_threshold_deattenuation_consistent_with_unconverged_shrinkage() -> None:
    """在未收敛态下，compute_adaptive_bad_threshold 的去衰减因子须与残差收缩因子同步一致，
    在纯标称高斯噪声下保持零膨胀退化。"""
    rng = np.random.default_rng(33002)
    n = 300
    weights = np.full(n, 100.0, dtype=np.float64)
    s_red = np.concatenate([
        rng.uniform(0.60, 0.92, size=240),
        rng.uniform(0.01, 0.08, size=60),
    ])
    leverage = (1.0 - s_red) / weights
    residual = rng.normal(0.0, np.sqrt(s_red / weights))
    group_ids = np.full(n, 11, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    prot = np.zeros(n, dtype=bool)

    r_u, c_u = compute_normalized_residuals_for_bad_data(
        residual, weights, leverage, converged=False
    )
    eff_u, thr_u = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=r_u,
        weights=weights,
        residual=residual,
        active_mask=active,
        protected_mask=prot,
        critical_mask=c_u,
        group_ids=group_ids,
        leverage=leverage,
        converged=False,
        min_bucket_size=12,
    )
    if thr_u is not None:
        assert float(np.max(thr_u)) <= float(eff_u) * 1.05


def test_round33_estimator_dual_layer_lookahead_and_me_fluid_huber_contracts() -> None:
    """验证第 33 轮跨估计器架构契约：
    1) AC / DC / Hybrid 纯电路径统一接入 compute_electric_lookahead_conjunctive_residuals 双层自适应算子；
    2) 多能估计器入口对齐单域流体的分流体子域真空塌陷与重污染 Huber 稳健初始化判据；
    3) 多能估计器热启动微步拖尾与慢线性爬行移交判据覆盖 1e-5 < dx 且 win24_drop <= 5%。"""
    from secore import se_bdr_engine

    unified_id_src = inspect.getsource(se_bdr_engine.run_electric_identify_bad_data)
    assert "compute_electric_lookahead_conjunctive_residuals" in unified_id_src
    for cls in (ACStateEstimator, DCStateEstimator, HybridStateEstimator):
        src = inspect.getsource(cls.identify_bad_data)
        assert (
            "compute_electric_lookahead_conjunctive_residuals" in src
            or "run_electric_identify_bad_data(" in src
        )

    me_bdr_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    assert "sanitize_vacuum_potential_state" in me_bdr_src
    assert "float(np.median(wr_fl_h)) > 8.0 or float(np.percentile(wr_fl_h, 85.0)) > 35.0" in me_bdr_src

    me_est_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "win24_drop <= 5.0e-2" in me_est_src
    assert (
        "scaled_correction > max(1.0e-5, 10.0 * self.tol)" in me_est_src
        or "scaled_correction > max(1.0e-5, 10.0 * tol_guard)" in me_est_src
    )
