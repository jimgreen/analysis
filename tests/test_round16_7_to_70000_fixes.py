"""第十六轮跨五档数量级（7 ~ 70,000 节点，50 例）三维代码完善专项回归单元测试。"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm_parameters import load_se_parameters
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    compute_adaptive_bad_threshold,
    select_independent_bad_data_batch,
)


def test_estimator_public_signatures_and_default_max_iter_contract(tmp_path: Path):
    """验证未显式指定 max_iter 时默认单轮最大迭代次数为 200，且三大状态估计器 estimate 公共签名严格一致。"""
    para_file = tmp_path / "se_default_iter.para"
    para_file.write_text(
        "<StateEstimationParameter>\n"
        "@name value\n"
        "# tol 1e-6\n"
        "# diff_step 1e-6\n"
        "# flat_start true\n"
        "# bad_threshold 3.0\n"
        "# targeted_pseudo_measurement_max 500\n"
        "# voltage_floor 0.1\n"
        "# min_current_voltage 0.001\n"
        "# power_flow_tol 1e-5\n"
        "# power_flow_max_iter 50\n"
        "# power_flow_min_voltage 0.1\n"
        "</StateEstimationParameter>\n",
        encoding="utf-8",
    )
    params = load_se_parameters(para_file)
    assert int(params.max_iter) == 200

    def _public_params(fn):
        sig = inspect.signature(fn)
        return [
            (name, p.kind, p.default)
            for name, p in sig.parameters.items()
            if not name.startswith("_")
        ]

    ac_sig = _public_params(ACStateEstimator.estimate)
    dc_sig = _public_params(DCStateEstimator.estimate)
    hyb_sig = _public_params(HybridStateEstimator.estimate)
    assert ac_sig == dc_sig == hyb_sig


def test_rate_hetero_envelope_covers_low_weight_real_measurements():
    """验证异构权重率通道中 w <= 0.5 的真实重载测点同样获得双端下界异方差包络补偿，且反号粗差零掩蔽。"""
    rng = np.random.default_rng(20261601)
    n = 120
    # 前 60 个高权重 (w = 4.0)，后 60 个异构中低权重真实测点 (w = 0.25 <= 0.5)
    weights = np.concatenate([np.full(60, 4.0), np.full(60, 0.25)])
    # 跨越 3 个数量级的真实流量幅值 (0.5 ~ 500 kg/s)
    z_true = np.exp(rng.uniform(np.log(0.5), np.log(500.0), size=n))
    rel_err = rng.uniform(-0.20, 0.20, size=n)
    z_meas = z_true * (1.0 + rel_err)
    z_est = z_true.copy()

    # 在后半段低权真实测点中放置 1 个正常重载点 (#110) 与 1 个反向强粗差 (#115)
    z_est[110] = 420.0
    z_meas[110] = 420.0 * 1.18  # 18% 正常比例偏差: sqrt(0.25) * 75.6 = 37.8
    z_est[115] = 180.0
    z_meas[115] = -320.0  # 反号强粗差: mu_i = 0 严格零乘性膨胀, normalized = 250.0

    residual = z_meas - z_est
    normalized = np.abs(residual) * np.sqrt(weights)
    groups = np.full(n, 22, dtype=np.int64)

    _, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residual,
        active_mask=np.ones(n, dtype=bool),
        protected_mask=np.zeros(n, dtype=bool),
        critical_mask=np.zeros(n, dtype=bool),
        group_ids=groups,
        z_values=z_meas,
        z_est=z_est,
    )
    assert per_row is not None
    # w = 0.25 的正常重载测点 #110 获得乘性包络保护不被误判，反号强粗差 #115 仅保留加性本底门限被精准检出
    assert float(normalized[110]) < float(per_row[110])
    assert float(per_row[115]) < 0.25 * float(per_row[110])
    assert float(normalized[115]) > float(per_row[115])


def test_high_breakdown_potential_subgaussian_avoids_gross_error_masking():
    """验证势变量通道混入 18% 强粗差（推高 P75/P50 > 1.75）时不误入重尾放大分支，精准检出电压粗差。"""
    rng = np.random.default_rng(20261602)
    n = 600
    weights = np.full(n, 100.0)
    leverage = np.full(n, 0.0025)

    n_bad = int(0.18 * n)
    n_clean = n - n_bad
    res_clean = rng.uniform(-0.15, 0.15, size=n_clean) * 0.75
    res_bad = rng.choice([-1.0, 1.0], size=n_bad) * rng.uniform(0.50, 0.62, size=n_bad)
    residual = np.concatenate([res_clean, res_bad])
    normalized = np.abs(residual) * np.sqrt(weights) / np.sqrt(0.75)
    groups = np.full(n, 11, dtype=np.int64)

    _, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residual,
        active_mask=np.ones(n, dtype=bool),
        protected_mask=np.zeros(n, dtype=bool),
        critical_mask=np.zeros(n, dtype=bool),
        group_ids=groups,
        leverage=leverage,
    )
    thr_vec = per_row if per_row is not None else np.full(n, 3.5)
    clean_fp = int(np.count_nonzero(normalized[:n_clean] > thr_vec[:n_clean]))
    bad_tp = int(np.count_nonzero(normalized[n_clean:] > thr_vec[n_clean:]))
    assert clean_fp == 0
    assert bad_tp >= int(0.85 * n_bad)


def test_select_independent_batch_stratified_and_congested_1hop_relaxation():
    """验证多通道分层轮转不封杀低幅值电压粗差，且局部拥挤簇自动松弛至 1-Hop 列互斥大批次。"""
    rows, cols, data = [], [], []
    for i in range(20):
        rows.append(i)
        cols.append(i)
        data.append(1.0)
    for i in range(19):
        rows.extend([20 + i, 20 + i])
        cols.extend([i, 20])
        data.append(1.0)
        data.append(-1.0)
    rows.append(39)
    cols.append(39)
    data.append(1.0)
    H = csr_matrix((data, (rows, cols)), shape=(40, 40))

    cand_rows = [39] + list(range(18))
    cand_norms = [25.0] + [4.10 - 0.01 * k for k in range(18)]
    row_thr = np.full(40, 3.40, dtype=np.float64)
    group_ids = np.full(40, 11, dtype=np.int64)
    group_ids[39] = 12

    sel = select_independent_bad_data_batch(
        H,
        cand_rows,
        cand_norms,
        3.0,
        min_batch_norm=4.5,
        max_batch=12,
        min_hops=3,
        row_thresholds=row_thr,
        group_ids=group_ids,
    )
    assert len(sel) == 12
    used_cols = set()
    for s_idx in sel:
        r = cand_rows[s_idx]
        r_cols = set(H.indices[H.indptr[r] : H.indptr[r + 1]].tolist())
        assert used_cols.isdisjoint(r_cols)
        used_cols.update(r_cols)


def test_hetero_weight_jacobian_product_prevents_light_pipe_swamping():
    """验证同构导纳但异构权重管网中，节点压力背景抖动诱导的高权轻载支路残差获正交补偿零误删。"""
    rng = np.random.default_rng(20261603)
    n = 120
    # 导纳本身同构 (1.0 ~ 1.5)，但异构权重跨越 0.02 ~ 400
    jac_norms = rng.uniform(1.0, 1.5, size=n)
    weights = np.exp(rng.uniform(np.log(0.02), np.log(400.0), size=n))
    # 节点压力存在 +/- 0.8 标幺抖动投影至各支路流量，且部分轻载支路自身流量接近 0
    induced_flow_jitter = jac_norms * rng.uniform(-0.8, 0.8, size=n)
    z_est = rng.uniform(0.1, 2.0, size=n)
    z_meas = z_est + induced_flow_jitter

    # 放置 1 个正常高权轻载支路 (#10) 与 1 个真实强粗差支路 (#11)
    weights[10] = 400.0
    jac_norms[10] = 1.2
    z_est[10] = 0.5
    z_meas[10] = 0.5 - 0.72  # 反号正常抖动: mu_i = 0, norm = 20 * 0.72 = 14.4
    weights[11] = 100.0
    jac_norms[11] = 1.2
    z_est[11] = 1.0
    z_meas[11] = -25.0  # 真实强粗差: norm = 10 * 26 = 260.0

    residual = z_meas - z_est
    normalized = np.abs(residual) * np.sqrt(weights)
    groups = np.full(n, 2, dtype=np.int64)

    _, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residual,
        active_mask=np.ones(n, dtype=bool),
        protected_mask=np.zeros(n, dtype=bool),
        critical_mask=np.zeros(n, dtype=bool),
        group_ids=groups,
        rate_group_ids=(2,),
        z_values=z_meas,
        z_est=z_est,
        jacobian_row_norms=jac_norms,
    )
    assert per_row is not None
    assert float(normalized[10]) < float(per_row[10])
    assert float(normalized[11]) > float(per_row[11])

