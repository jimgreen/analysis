"""针对极端压测 PQ_Flow_I 通道精度优化的四维治本专项回归单元测试。"""

from types import SimpleNamespace
import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from model.meas_type import (
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_DCBranch,
    DEVICE_TYPE_DCNode,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_V,
)
from secore.dc_se import DCStateEstimator
from secore.fluid_se import FluidStateEstimator
from secore.se_math import (
    apply_ac_jacobian_potential_to_flow_envelope,
    apply_potential_to_rate_noise_envelope,
    build_electric_measurement_group_ids,
    decorrelate_bad_data_candidates_one_step,
)


def test_potential_to_rate_envelope_gates_and_zero_masking():
    """验证势-率跨通道方差传播包络：
    1) 无噪/常规 1σ 小噪（pot_bg_scale <= 1.50）严格休眠零改动；
    2) 高势噪声下轻载正常测点（|z| < |z_est| <= 1.5 * sig）与同号主干测点被精准保护；
    3) 爆冲粗差（|z| >> |z_est|）、反号粗差（z * z_est < 0）及重载掉零粗差（|z_est| >> sig, z≈0）零掩蔽。
    """
    n_rows = 6
    rate_rows = np.arange(n_rows, dtype=np.intp)
    sig_ind = np.full(n_rows, 20.0, dtype=np.float64)
    w = np.full(n_rows, 100.0, dtype=np.float64)
    lev = np.full(n_rows, 0.002, dtype=np.float64)  # w*h = 0.2
    # 0: 轻载正常被势噪推高 est; 1: 同号主干正常偏差; 2: 爆冲粗差; 3: 反号粗差; 4: 重载掉零粗差; 5: 高杠杆爆冲粗差
    z_vals = np.array([0.05, 650.0, 17.0, -5.0, 0.01, 17.0], dtype=np.float64)
    z_est = np.array([6.50, 420.0, 2.0, 5.0, 80.0, 15.0], dtype=np.float64)
    lev[5] = 0.009  # w*h = 0.9（高杠杆）

    # 1) 门控休眠检验
    thr_dormant = apply_potential_to_rate_noise_envelope(
        None,
        4.0,
        n_rows,
        rate_rows=rate_rows,
        induced_1sigma=sig_ind,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        pot_bg_scale=1.20,
    )
    assert thr_dormant is None

    # 2) 高势噪声激活检验
    thr_act = apply_potential_to_rate_noise_envelope(
        None,
        4.0,
        n_rows,
        rate_rows=rate_rows,
        induced_1sigma=sig_ind,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        pot_bg_scale=8.5,
    )
    assert thr_act is not None
    # 0（轻载 FP）与 1（同号主干 FP）阈值显著抬升
    assert thr_act[0] > 300.0
    assert thr_act[1] > 180.0
    # 2（爆冲）、3（反号）、4（重载掉零）、5（高杠杆爆冲）严格保持原基准阈值 4.0（零掩蔽）
    assert thr_act[2] == pytest.approx(4.0)
    assert thr_act[3] == pytest.approx(4.0)
    assert thr_act[4] == pytest.approx(4.0)
    assert thr_act[5] == pytest.approx(4.0)


def test_build_electric_measurement_group_ids_separates_ac_and_dc():
    """交直流混联表应将 DC 势/率解耦至 13/14，纯 AC 表保持 11/12 兼容。"""
    n_each = 120
    dt_hyb = np.concatenate([
        np.full(n_each, DEVICE_TYPE_ACNode, dtype=np.int16),
        np.full(n_each, DEVICE_TYPE_ACBranch, dtype=np.int16),
        np.full(n_each, DEVICE_TYPE_DCNode, dtype=np.int16),
        np.full(n_each, DEVICE_TYPE_DCBranch, dtype=np.int16),
    ])
    mt_hyb = np.concatenate([
        np.full(n_each, MEAS_TYPE_V, dtype=np.int16),
        np.full(n_each, MEAS_TYPE_P_FROM, dtype=np.int16),
        np.full(n_each, MEAS_TYPE_V, dtype=np.int16),
        np.full(n_each, MEAS_TYPE_P_FROM, dtype=np.int16),
    ])
    tbl_hyb = SimpleNamespace(device_type_code=dt_hyb, meas_type_code=mt_hyb)
    g_hyb = build_electric_measurement_group_ids(tbl_hyb, (MEAS_TYPE_V,))
    assert g_hyb is not None
    assert np.all(g_hyb[:n_each] == 11)
    assert np.all(g_hyb[n_each : 2 * n_each] == 12)
    assert np.all(g_hyb[2 * n_each : 3 * n_each] == 13)
    assert np.all(g_hyb[3 * n_each :] == 14)

    # 纯 AC 表退化保持 11/12
    tbl_ac = SimpleNamespace(
        device_type_code=dt_hyb[: 2 * n_each],
        meas_type_code=mt_hyb[: 2 * n_each],
    )
    g_ac = build_electric_measurement_group_ids(tbl_ac, (MEAS_TYPE_V,))
    assert g_ac is not None
    assert set(np.unique(g_ac).tolist()) == {11, 12}


def test_decorrelate_unwitnessed_same_branch_hetero_weight_arbitration():
    """无额外见证簇的同支路异构权重极强相关对：精确高权端不得被低权巨型坏端反杀。"""
    # 构造 1 状态变量 q，3 条量测：
    # row 0: 高权精确端 (w=2500, z=0.03)
    # row 1: 低权巨型坏端 (w=200, z=-13.0)
    # row 2: 弱参考伪量测 (w=1.0, z=0.03)
    H = csr_matrix(np.array([[1.0], [1.0], [1.0]], dtype=np.float64))
    w = np.array([2500.0, 200.0, 1.0], dtype=np.float64)
    z = np.array([0.03, -13.0, 0.03], dtype=np.float64)
    # WLS 闭式解：x_hat = sum(w*z)/sum(w)
    x_hat = float(np.dot(w, z) / np.sum(w))
    r = z - x_hat
    G = float(np.sum(w))

    class _ScalarFac:
        def __call__(self, rhs):
            return np.asarray(rhs, dtype=np.float64) / G

        def solve(self, rhs):
            return np.asarray(rhs, dtype=np.float64) / G

    # 给 row 0 略低阈值使其初始相对显著度排在 row 1 之前，真刀真枪触发无见证异构权重对仲裁分支
    dec_rows, _ = decorrelate_bad_data_candidates_one_step(
        H,
        r,
        w,
        candidate_rows=[0, 1],
        candidate_norms=[100.0, 95.0],
        cholmod_factor=_ScalarFac(),
        threshold=3.0,
        row_thresholds=np.array([3.0, 3.6, 3.0], dtype=np.float64),
    )
    assert dec_rows.size >= 1
    # 仲裁后真坏端 row 1 必须排在首位（压过初始排首位的高权精确端 row 0）
    assert int(dec_rows[0]) == 1


def test_fluid_sanitize_vacuum_potential_state():
    """验证流体局部真空奇点坑节点能按 1-hop 非真空邻接势能均值复位，且正常状态零触发。"""
    n = 60
    # 链状拓扑 0-1-2-...-59
    edge_i = np.arange(n - 1, dtype=np.int64)
    edge_j = np.arange(1, n, dtype=np.int64)
    net = SimpleNamespace(
        potential_power=2.0,
        edge_i=edge_i,
        edge_j=edge_j,
        passive_edge_pos=np.arange(n - 1, dtype=np.int64),
    )
    est = object.__new__(FluidStateEstimator)
    est.network = net
    est.n_potential = n
    est.n_passive_flow = 0
    est.base_passive_flow = n
    est.base_supply_temperature = n
    est._mixed_active = lambda: False

    # 1) 正常全网压力 ~30 bar（势能 900），零触发
    x_clean = np.full(n, 900.0, dtype=np.float64)
    out_c, mod_c = est.sanitize_vacuum_potential_state(x_clean)
    assert mod_c is False
    assert out_c is x_clean

    # 2) 节点 10 与节点 30 跌入真空坑 p = 0.01 bar（势能 1e-4），应局部复位回 900.0
    x_vac = x_clean.copy()
    x_vac[10] = 1.0e-4
    x_vac[30] = 1.0e-6
    out_v, mod_v = est.sanitize_vacuum_potential_state(x_vac)
    assert mod_v is True
    assert out_v is not None
    assert out_v[10] == pytest.approx(900.0, rel=1e-6)
    assert out_v[30] == pytest.approx(900.0, rel=1e-6)
    # 其余健康节点保持精确不变
    assert out_v[0] == pytest.approx(900.0)


def test_dc_potential_to_flow_envelope_light_only_and_dormant():
    """验证纯 DC 欧姆势-流包络：
    1) 无噪/常规小噪下（dv_bg_scale <= 1.50）严格休眠返回 None；
    2) 高直流电压噪声下，低阻支路轻载 P_FROM / I_FROM 正常表计阈值抬升；
    3) 同号倍增、爆冲及反号真粗差（beta_same_sign=0.0）严格零掩蔽。
    """
    est = object.__new__(DCStateEstimator)
    est._branch_plan_inv_r = np.array([250.0, 250.0, 250.0, 250.0, 250.0], dtype=np.float64)
    est._branch_plan_i_col = np.array([0, 1, 2, 3, 4], dtype=np.intp)
    est._branch_plan_j_col = np.array([1, 2, 3, 4, 5], dtype=np.intp)
    est._bdr_bucket_scale_memory = {}

    n_v = 12
    # 5 条直流支路测点：
    # 0: P_FROM 轻载正常（被电压噪拉高）
    # 1: I_FROM 轻载正常（被电压噪拉高）
    # 2: P_TO 同号倍增真粗差（|z|=1.6, |z_est|=0.8，纯 DC 需零掩蔽）
    # 3: P_FROM 爆冲真粗差（|z|=12.0, |z_est|=1.0）
    # 4: P_FROM 反号真粗差（z=-3.0, z_est=+3.0）
    dt = np.concatenate([
        np.full(n_v, DEVICE_TYPE_DCNode, dtype=np.int16),
        np.full(5, DEVICE_TYPE_DCBranch, dtype=np.int16),
    ])
    mt = np.concatenate([
        np.full(n_v, MEAS_TYPE_V, dtype=np.int16),
        np.array([MEAS_TYPE_P_FROM, MEAS_TYPE_I_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_P_FROM, MEAS_TYPE_P_FROM], dtype=np.int16),
    ])
    dp = np.concatenate([np.arange(n_v, dtype=np.int64), np.arange(5, dtype=np.int64)])
    tbl = SimpleNamespace(device_type_code=dt, meas_type_code=mt, device_pos=dp)
    x = np.full(12, 1.0, dtype=np.float64)
    w = np.full(n_v + 5, 100.0, dtype=np.float64)
    lev = np.full(n_v + 5, 0.002, dtype=np.float64)
    z_vals = np.concatenate([np.ones(n_v), np.array([0.004, 0.003, 1.6, 12.0, -3.0])])
    z_est = np.concatenate([np.ones(n_v), np.array([1.20, 0.90, 0.80, 1.0, 3.0])])

    # 1) 常规 1σ 小噪：dv_bg_scale ≈ 1.0 <= 1.50，必须严格休眠
    r_small = np.concatenate([np.full(n_v, 0.005), z_vals[n_v:] - z_est[n_v:]])
    nr_small = np.concatenate([np.full(n_v, 0.65), np.full(5, 25.0)])
    thr_dormant = est._apply_dc_potential_to_flow_envelope(
        None,
        4.0,
        tbl,
        state_x=x,
        residual=r_small,
        normalized=nr_small,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        update_scale_memory=True,
    )
    assert thr_dormant is None
    assert -51301 not in est._bdr_bucket_scale_memory

    # 2) 高电压背景噪声（σ_V ≈ 0.15, dv_bg_scale > 2.5）：激活轻载保护且同号/爆冲/反号零掩蔽
    r_high = np.concatenate([np.full(n_v, 0.15), z_vals[n_v:] - z_est[n_v:]])
    nr_high = np.concatenate([np.full(n_v, 2.80), np.full(5, 25.0)])
    thr_act = est._apply_dc_potential_to_flow_envelope(
        None,
        4.0,
        tbl,
        state_x=x,
        residual=r_high,
        normalized=nr_high,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        update_scale_memory=True,
    )
    assert thr_act is not None
    assert -51301 in est._bdr_bucket_scale_memory
    # 0(P_FROM 轻载) 与 1(I_FROM 轻载) 阈值大幅抬升
    assert thr_act[n_v + 0] > 500.0
    assert thr_act[n_v + 1] > 500.0
    # 2(同号倍增粗差)、3(爆冲粗差)、4(反号粗差) 严格维持 4.0（零掩蔽）
    assert thr_act[n_v + 2] == pytest.approx(4.0)
    assert thr_act[n_v + 3] == pytest.approx(4.0)
    assert thr_act[n_v + 4] == pytest.approx(4.0)

    # 3) 异构低权物理大噪（dv_bg_scale ≈ 0.70 <= 1.50，但 σ_V = 0.05 > 0.015）：双条件门控必须激活
    est._bdr_bucket_scale_memory = {}
    r_loww = np.concatenate([np.full(n_v, 0.05), z_vals[n_v:] - z_est[n_v:]])
    nr_loww = np.concatenate([np.full(n_v, 0.70), np.full(5, 25.0)])
    thr_loww = est._apply_dc_potential_to_flow_envelope(
        None,
        4.0,
        tbl,
        state_x=x,
        residual=r_loww,
        normalized=nr_loww,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        update_scale_memory=True,
    )
    assert thr_loww is not None
    assert thr_loww[n_v + 0] > 100.0
    assert thr_loww[n_v + 1] > 100.0
    assert thr_loww[n_v + 2] == pytest.approx(4.0)
    assert thr_loww[n_v + 3] == pytest.approx(4.0)
    assert thr_loww[n_v + 4] == pytest.approx(4.0)


def test_ac_jacobian_potential_to_flow_envelope_dual_gate_and_zero_masking():
    """验证交流一阶雅可比势-流包络：
    1) 无噪/常规 0.5% 小噪（av_bg_scale <= 1.50 且 σ_V <= 0.015）严格休眠；
    2) 低权物理大噪（av_bg_scale = 0.65 <= 1.50 但 σ_V = 0.06 > 0.015）激活轻载 P/Q 保护；
    3) 同号倍增、爆冲及反号真粗差零掩蔽。
    """
    n_v = 12
    n_rate = 5
    n_rows = n_v + n_rate
    # 状态列：0..5 为相角 θ，6..11 为电压 V
    n_cols = 12
    H_dense = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i in range(n_v):
        H_dense[i, 6 + (i % 6)] = 1.0
    # 0: 轻载 Q_FROM（对 V 灵敏度 ±20）；1: 轻载 P_FROM（对 θ 灵敏度 ±25）；
    # 2: 同号倍增粗差；3: 爆冲粗差；4: 反号粗差
    H_dense[n_v + 0, [6, 7]] = [20.0, -20.0]
    H_dense[n_v + 1, [0, 1]] = [25.0, -25.0]
    H_dense[n_v + 2, [6, 7]] = [20.0, -20.0]
    H_dense[n_v + 3, [6, 7]] = [20.0, -20.0]
    H_dense[n_v + 4, [6, 7]] = [20.0, -20.0]
    H = csr_matrix(H_dense)

    ac_v_mask = np.zeros(n_rows, dtype=bool)
    ac_v_mask[:n_v] = True
    ac_rate_rows = np.arange(n_v, n_rows, dtype=np.intp)
    v_cols = np.arange(6, 12, dtype=np.intp)
    th_cols = np.arange(0, 6, dtype=np.intp)
    w = np.full(n_rows, 400.0, dtype=np.float64)
    lev = np.full(n_rows, 0.0005, dtype=np.float64)
    z_vals = np.concatenate([np.ones(n_v), np.array([0.0005, 0.0004, 1.5, 10.0, -2.0])])
    z_est = np.concatenate([np.ones(n_v), np.array([0.45, 0.40, 0.75, 0.50, 2.0])])

    # 1) 常规 0.5% 小噪：休眠返回 None
    r_small = np.concatenate([np.full(n_v, 0.005), z_vals[n_v:] - z_est[n_v:]])
    nr_small = np.concatenate([np.full(n_v, 0.70), np.full(n_rate, 18.0)])
    thr_d = apply_ac_jacobian_potential_to_flow_envelope(
        None,
        4.0,
        H,
        ac_v_mask=ac_v_mask,
        ac_rate_rows=ac_rate_rows,
        v_state_cols=v_cols,
        theta_state_cols=th_cols,
        residual=r_small,
        normalized=nr_small,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
    )
    assert thr_d is None

    # 2) 低权物理大噪（σ_V = 0.06, av_bg_scale = 0.65）：精准激活轻载 P/Q，零掩蔽 3 类真粗差
    r_high = np.concatenate([np.full(n_v, 0.06), z_vals[n_v:] - z_est[n_v:]])
    nr_high = np.concatenate([np.full(n_v, 0.65), np.full(n_rate, 18.0)])
    thr_a = apply_ac_jacobian_potential_to_flow_envelope(
        None,
        4.0,
        H,
        ac_v_mask=ac_v_mask,
        ac_rate_rows=ac_rate_rows,
        v_state_cols=v_cols,
        theta_state_cols=th_cols,
        residual=r_high,
        normalized=nr_high,
        weights=w,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
    )
    assert thr_a is not None
    assert thr_a[n_v + 0] > 40.0
    assert thr_a[n_v + 1] > 40.0
    assert thr_a[n_v + 2] == pytest.approx(4.0)
    assert thr_a[n_v + 3] == pytest.approx(4.0)
    assert thr_a[n_v + 4] == pytest.approx(4.0)
