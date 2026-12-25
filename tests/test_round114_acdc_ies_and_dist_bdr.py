"""第 114 轮专项修复回归测试：
1. 交直流混联 + 流体（氢/热）多能耦合潮流 `hybrid_lf.py` 闭合直流开关回填缺失 `_build_node_lookup()` 修复与静态方法审计；
2. 配网预过滤 `meas_prefilter.py` 轻载交流电流零点微负高斯噪声 [-0.02, 0.0) 原位钳位保活与重载孤立负电流严格拦截；
3. `sb_hv_mixed [sc2_light_reverse / ext_meas_4]` 高权稀疏桶（n > 4）反掩蔽断层离群检测与 `thr=4.0` 收敛验真；
4. 深欠标定配网率变量自适应幅值底尺、高杠杆电压留一法反推误差、`ac_v_pos` 比例保护与无坏数据零误报护栏。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from model.meas_model import MEAS_STATUS_NORMAL, Measurement, measurement_table_from_measurements
from secore.hybrid_se import HybridStateEstimator
from secore.meas_prefilter import prefilter_electric_measurements
from secore.se_math import (
    apply_ac_jacobian_potential_to_flow_envelope,
    compute_adaptive_bad_threshold,
)


def _lf_params() -> PowerFlowParameters:
    return PowerFlowParameters(
        tol=1e-8,
        max_iter=80,
        min_voltage=0.1,
        divergence_threshold=1e6,
    )


def _se_params(**overrides) -> StateEstimationParameters:
    base = StateEstimationParameters(
        tol=1e-5,
        max_iter=80,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=4.0,
        max_remove=None,
        max_remove_per_round=None,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-8,
        power_flow_max_iter=60,
        power_flow_min_voltage=0.1,
        enable_measurement_prefilter=True,
    )
    return base.with_overrides(**overrides) if overrides else base


def _minimal_acdc_h2_heat_efile() -> str:
    """构造自包含最小“交直流混联（含闭合 DCSwitch）+ 氢网 + 热网”多能耦合网络 E-file。"""
    return """<PowerBase>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</PowerBase>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 ac_n1 110.0 110.0 0.0 1 1
# 2 ac_n2 110.0 110.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 ac_br1 1 2 0.01 0.05 0.0 1 5.0
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 ac_g1 1 SLACK 0.0 0.0 110.0 1.0 -200.0 200.0 -100.0 100.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ac_ld_h2 2 2.0 1.0 0.0 0.0 0.2 1.0 0.0 0.0 1
# 2 ac_ld_heat 2 1.5 1.0 0.0 0.0 0.1 1.0 0.0 0.0 1
</ACLoad>
<DCNode>
@ idx name vbase voltage isl run_stat
# 101 dc_n1 100.0 100.0 1 1
# 102 dc_n2 100.0 100.0 1 1
# 103 dc_n3 100.0 100.0 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat i_max
# 1 dc_br1 101 102 0.02 1 10.0
</DCBranch>
<DCSwitch>
@ idx i_node j_node status run_stat
# 1 102 103 1 1
</DCSwitch>
<DCGenerator>
@ idx name node control_type p_set v_set i_set p_min p_max run_stat
# 1 dc_g1 101 V 0.0 100.0 0.0 -100.0 100.0 1
</DCGenerator>
<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dc_ld1 103 5.0 1.0 0.0 0.0 1
</DCLoad>
<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
# 1 vsc1 2 103 0.005 0.005 PQ NONE 3.0 0.0 0.5 0.0 0.0 1
</DCACConverter>
<HydroMedium>
@ density compressibility molar_mass temperature flow_factor
# 0.08375 1 0.002016 288.15 1
</HydroMedium>
<HydroNode>
@ idx name pressure run_stat
# 1 h2_n1 10.0 1
# 2 h2_n2 9.9 1
</HydroNode>
<HydroSource>
@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat
# 1 h2_src1 1 PRESSURE 10.0 0.0 1 0.0 5.0 1
# 2 h2_src2 2 FLOW 10.0 0.1 1 0.0 5.0 1
</HydroSource>
<HydroLoad>
@ idx name node flow_set run_stat
# 1 h2_ld1 2 0.25 1
</HydroLoad>
<HydroPipe>
@ idx name i_node j_node conductance run_stat
# 1 h2_p1 1 2 2.0 1
</HydroPipe>
<HeatMedium>
@ density heat_capacity ambient_temperature temperature flow_factor
# 998 4.186 20 353.15 1
</HeatMedium>
<HeatNode>
@ idx name pressure supply_temperature return_temperature run_stat
# 1 ht_n1 10.0 90.0 70.0 1
# 2 ht_n2 9.95 90.0 70.0 1
</HeatNode>
<HeatSource>
@ idx name node control_type pressure_set flow_set alpha flow_min flow_max supply_temperature run_stat
# 1 ht_src1 1 PRESSURE 10.0 0.0 1 0.0 5.0 90.0 1
# 2 ht_src2 2 FLOW 10.0 0.02 1 0.0 5.0 88.0 1
</HeatSource>
<HeatLoad>
@ idx name node mass_flow heat_power run_stat
# 1 ht_ld1 2 0.05 1.5 1
</HeatLoad>
<HeatPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 ht_p1 1 2 10.0 1e-06 1
</HeatPipe>
<AcE2Hydro>
@ idx name run_stat control_type idx_ac_load_t1 idx_h2_unit_t2 e2h_coeff
# 1 ace2h2_1 1 FLOW 1 2 0.72
</AcE2Hydro>
<AcE2Heat>
@ idx name run_stat control_type idx_ac_load_t1 idx_heat_unit_t2 e2h_coeff
# 1 ace2ht_1 1 T 2 2 0.94
</AcE2Heat>
"""


def test_1_acdc_plus_h2_heat_hybrid_lf_converges_and_dc_switch_kcl(tmp_path: Path) -> None:
    """问题 1：交直流混联（含闭合 DCSwitch）+ 氢 + 热多能耦合潮流必须正常收敛且无 AttributeError。"""
    e_path = tmp_path / "acdc_h2_heat.e"
    e_path.write_text(_minimal_acdc_h2_heat_efile(), encoding="utf-8")
    net = _read_lf_network_from_file(str(e_path))
    calc = HybridPowerFlowCalc(net, parameters=_lf_params(), keep_node_objects=False, verbose=False)
    calc.prepare()
    assert calc.dc_calc is not None
    assert len(calc.energy_coupling_plans) >= 1
    rc = calc.run(result_mode="array")
    assert rc == 0
    assert calc.converged is True
    # 校验直流闭合开关 KCL 回填结果有限（经 _alive_node_lookup_array 正常回填，不再抛 AttributeError）
    dc_res = calc.dc_calc.result
    assert isinstance(dc_res, dict) and dc_res
    sw_arr = np.asarray(dc_res["switch"], dtype=np.float64)
    assert sw_arr.shape[0] == 1 and np.all(np.isfinite(sw_arr))


def test_2_hybrid_lf_static_audit_no_missing_subcalc_methods() -> None:
    """静态审计 lfcore/hybrid_lf.py：所有对 self.dc_calc / self.ac_calc 的方法调用必须在对应类中真实存在。"""
    src = (Path(__file__).resolve().parent.parent / "lfcore" / "hybrid_lf.py").read_text(encoding="utf-8")
    dc_calls = set(re.findall(r"self\.dc_calc\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", src))
    ac_calls = set(re.findall(r"self\.ac_calc\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", src))
    missing_dc = sorted(m for m in dc_calls if not hasattr(DCPowerFlowCalc, m))
    missing_ac = sorted(m for m in ac_calls if not hasattr(ACPowerFlowCalc, m))
    assert missing_dc == [], f"DCPowerFlowCalc 缺失方法: {missing_dc}"
    assert missing_ac == [], f"ACPowerFlowCalc 缺失方法: {missing_ac}"


def test_3_prefilter_ac_current_zero_noise_clamped_and_gross_negative_rejected() -> None:
    """问题 2A：轻载配网 [-0.02, 0.0) 微负噪声原位钳位保活、< -0.02 拦截；重载网孤立负值与显式非零下界严格拦截。"""

    def _make_tbl(vals: list[float]):
        items = [
            Measurement(
                idx=k + 1,
                name=f"i_{k}",
                device_type="ACBranch",
                device_name=f"br_{k}",
                meas_type="I_FROM",
                weight=2.0,
                valid=True,
                value=v,
                status=int(MEAS_STATUS_NORMAL),
            )
            for k, v in enumerate(vals)
        ]
        return measurement_table_from_measurements(items)

    # 1) 轻载配网分布（含正常 [0, 0.02] 极轻载电流）：[-0.02, 0.0) 原位钳位至 0.0 保活，< -0.02 拦截
    light_vals = [0.005, 0.008, 0.012, -0.004, -0.019, -0.021, -3.5]
    tbl_light = _make_tbl(light_vals)
    p_def = _se_params(prefilter_ac_current_min_pu=0.0)
    inv_l, rsn_l = prefilter_electric_measurements(tbl_light, p_def, side="ac", values_already_pu=True)
    assert tbl_light.valid.tolist() == [True, True, True, True, True, False, False]
    assert inv_l.tolist() == [False, False, False, False, False, True, True]
    assert tbl_light.value[3] == 0.0 and tbl_light.value[4] == 0.0
    assert str(rsn_l[5]) == "current_out_of_range" and str(rsn_l[6]) == "current_out_of_range"

    # 2) 重载输电网分布（无轻载零点群）：孤立微负读数（如 -1e-4）仍严格拦截
    heavy_vals = [0.15, 0.22, 0.30, 0.18, -1e-4]
    tbl_heavy = _make_tbl(heavy_vals)
    inv_h, rsn_h = prefilter_electric_measurements(tbl_heavy, p_def, side="ac", values_already_pu=True)
    assert tbl_heavy.valid.tolist() == [True, True, True, True, False]
    assert inv_h.tolist() == [False, False, False, False, True]
    assert str(rsn_h[4]) == "current_out_of_range"

    # 3) 用户显式指定非零下界 0.01：严格拦截所有 < 0.01 的测点
    tbl_custom = _make_tbl(light_vals)
    p_custom = _se_params(prefilter_ac_current_min_pu=0.01)
    prefilter_electric_measurements(tbl_custom, p_custom, side="ac", values_already_pu=True)
    assert tbl_custom.valid.tolist() == [False, False, True, False, False, False, False]


def test_4_sparse_high_weight_bucket_unmasked_above_four_rows() -> None:
    """问题 3：高权稀疏桶超过 4 条（如 8 条 w=1000）且含显著统计断层离群元凶时，不得被低权尺度反掩蔽。"""
    rng = np.random.default_rng(114)
    n_lo = 120
    n_hi = 8
    n = n_lo + n_hi
    weights = np.concatenate([np.full(n_lo, 10.0), np.full(n_hi, 1000.0)])
    # 模拟低权背景存在中度涂抹（中位 ~1.8），高权桶 7 条正常 (~0.9) + 1 条大粗差元凶 (13.3)
    norm_lo = np.abs(rng.normal(0.0, 2.2, size=n_lo))
    norm_hi = np.array([0.6, 0.8, 1.1, 0.9, 1.0, 0.7, 1.2, 13.3], dtype=np.float64)
    normalized = np.concatenate([norm_lo, norm_hi])
    residual = normalized / np.sqrt(weights)
    z_est = np.ones(n, dtype=np.float64)
    z_values = z_est + residual
    group_ids = np.concatenate([np.zeros(n_lo, dtype=np.int32), np.ones(n_hi, dtype=np.int32)])
    leverage = np.full(n, 0.4, dtype=np.float64) / weights

    eff_thr, per_row = compute_adaptive_bad_threshold(
        4.0,
        n,
        normalized=normalized,
        weights=weights,
        group_ids=group_ids,
        potential_group_ids=(1,),
        rate_group_ids=(0,),
        residual=residual,
        z_values=z_values,
        z_est=z_est,
        leverage=leverage,
    )
    assert per_row is not None
    # 高权离群元凶（最后一行 r_N = 13.3）必须严格高于其行阈值被检出，不可被反掩蔽至 > 13.3
    assert per_row[-1] < 13.3, f"高权稀疏桶元凶被反掩蔽: eff_thr={eff_thr}, row_thr={per_row[-1]}"
    # 同桶其余 7 条正常高权行必须被严格保护，无误杀
    assert np.all(norm_hi[:-1] < per_row[n_lo:-1])


def test_5_sb_hv_mixed_sc2_ext_meas_4_converges_at_thr4() -> None:
    """问题 3 实测验真：sb_hv_mixed [sc2_light_reverse / ext_meas_4] 在 flat_start=True, bad_threshold=4.0 下必须收敛。"""
    sdir = Path(r"D:\qinling\se_benchmarks\ac_grid\sb_hv_mixed\scenarios\sc2_light_reverse")
    if not (sdir / "model.e").exists() or not (sdir / "model.meas_4").exists():
        pytest.skip("本机缺少 sb_hv_mixed/scenarios/sc2_light_reverse 算例文件")
    params = _se_params(tol=1e-5, max_iter=80, flat_start=True, bad_threshold=4.0)
    se = HybridStateEstimator(e_file=sdir / "model.e", meas_file=sdir / "model.meas_4", parameters=params)
    se.run(remove_bad_data=True, verbose=False)
    assert se.converged is True
    assert len(se.removed_bad_data or []) >= 10
    assert se.estimate_result is not None and float(se.estimate_result.objective) < 10.0


def test_6_deep_underscaled_distribution_bdr_and_ac_v_pos_guard() -> None:
    """问题 2B/2C：验证深欠标定配网 20σ 坏数据可检出、高杠杆坏电压留一法检出、无坏数据零误报、以及 ac_v_pos 2% 坏电压防污染。"""
    rng = np.random.default_rng(2026)
    n_v = 100
    n_r = 200
    n = n_v + n_r
    w = np.concatenate([np.full(n_v, 10.0), np.full(n_r, 2.0)])
    gid = np.concatenate([np.full(n_v, 101, dtype=np.int32), np.full(n_r, 201, dtype=np.int32)])
    is_rate = np.concatenate([np.zeros(n_v, dtype=bool), np.ones(n_r, dtype=bool)])
    z_est = np.concatenate([np.ones(n_v, dtype=np.float64), np.full(n_r, 0.005, dtype=np.float64)])
    r_clean = np.concatenate([rng.normal(0.0, 0.0018, size=n_v), rng.normal(0.0, 0.0018, size=n_r)])
    s_clean = np.concatenate([np.full(n_v, 0.60), np.full(n_r, 0.90)])
    lev_clean = (1.0 - s_clean) / w
    rn_clean = np.sqrt(w) * np.abs(r_clean) / np.sqrt(s_clean)
    eff_clean, thr_clean = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=rn_clean,
        weights=w,
        group_ids=gid,
        potential_group_ids=(101,),
        rate_group_ids=(201,),
        residual=r_clean,
        z_values=z_est + r_clean,
        z_est=z_est,
        leverage=lev_clean,
    )
    eff_c_thr = thr_clean if thr_clean is not None else eff_clean
    assert int(np.count_nonzero(rn_clean > eff_c_thr)) == 0, "纯正常深欠标定配网应严格零误报"

    # 注入 1 条高杠杆坏电压 (S_ii=0.05, 真实偏差 0.16 p.u. -> |r|=0.008, rn=0.113) + 1 条 20σ 支路坏数据 (|r|=0.04, rn=0.060)
    r_bad = r_clean.copy()
    s_bad = s_clean.copy()
    s_bad[0] = 0.05
    r_bad[0] = 0.05 * 0.16
    r_bad[n_v] = 0.04
    lev_bad = (1.0 - s_bad) / w
    rn_bad = np.sqrt(w) * np.abs(r_bad) / np.sqrt(s_bad)
    _, thr_bad = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=rn_bad,
        weights=w,
        group_ids=gid,
        potential_group_ids=(101,),
        rate_group_ids=(201,),
        residual=r_bad,
        z_values=z_est + r_bad,
        z_est=z_est,
        leverage=lev_bad,
    )
    assert thr_bad is not None
    assert rn_bad[0] > thr_bad[0], f"高杠杆坏电压漏检: rn={rn_bad[0]:.4f}, thr={thr_bad[0]:.4f}"
    assert rn_bad[n_v] > thr_bad[n_v], f"深欠标定 20σ 支路粗差漏检: rn={rn_bad[n_v]:.4f}, thr={thr_bad[n_v]:.4f}"

    # 验证 apply_ac_jacobian_potential_to_flow_envelope：98 条正常低噪电压 + 2 条坏电压 (rn=0.15) 时，
    # ac_v_pos 不得把 98 条正常电压过滤掉，也不得把支路阈值抬爆。
    r_env = r_clean.copy()
    r_env[0] = 0.05
    r_env[1] = 0.05
    rn_env = np.sqrt(w) * np.abs(r_env) / np.sqrt(s_clean)
    H_rows = np.arange(n_v, n)
    H_cols = np.arange(n_r) % n_v
    H_mat = csr_matrix((np.full(n_r, 10.0), (H_rows, H_cols)), shape=(n, n_v))
    in_thr = np.concatenate([np.full(n_v, 0.45), np.full(n_r, 0.03)])
    out_thr = apply_ac_jacobian_potential_to_flow_envelope(
        in_thr,
        eff_threshold=3.0,
        H=H_mat,
        ac_v_mask=(~is_rate),
        ac_rate_rows=np.arange(n_v, n, dtype=np.intp),
        v_state_cols=np.arange(n_v, dtype=np.intp),
        theta_state_cols=np.array([], dtype=np.intp),
        residual=r_env,
        normalized=rn_env,
        weights=w,
        z_values=z_est + r_env,
        z_est=z_est,
        leverage=lev_clean,
    )
    assert out_thr is not None
    assert float(np.median(out_thr[n_v:])) < 0.15, f"ac_v_pos 污染导致支路阈值异常膨胀: {np.median(out_thr[n_v:])}"
