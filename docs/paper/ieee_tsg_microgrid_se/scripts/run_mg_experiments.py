#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE TSG 第3篇论文全套实证实验脚本：
面向零阻抗开关与非负有效值电流量测的交直流混合微电网状态估计。

生成实测 JSON: docs/paper/ieee_tsg_microgrid_se/data/mg_experiment_data.json
涵盖 5 大实验板块：
  Exp1: 多规模交直流混合微电网基准库（MG-26, MG-52, MG-88, MG-156, MG-312）可扩展性与条件数对比
  Exp2: 已有处理策略与常规算法全维度 Monte Carlo 对比（8 方法 × 3 工况 × 20 轮平启动）
  Exp3: MG-52 24 小时昼夜光储运行断面（含夜间休眠零流与午间倒送过零穿越）全时段对比
  Exp4: 核心机理消融与专项压力验证（零阻抗环流秩、旧大网判据 vs 新无量纲同伦逃逸、轻载锥尖扫描、不良数据与负电流预过滤）
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

ROOT = Path(r"d:\codex\analysis")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAPER_DIR = ROOT / "docs" / "paper" / "ieee_tsg_microgrid_se"
DATA_DIR = PAPER_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.ac_array_model import (
    BRANCH_COLS as AC_BR,
    BREAK_COLS as AC_BK,
    BUS_COLS as AC_BUS,
    GEN_COLS as AC_GEN,
    LOAD_COLS as AC_LD,
    build_ac_ppc_from_e_file,
)
from model.dc_array_model import (
    BRANCH_COLS as DC_BR,
    BREAK_COLS as DC_BK,
    BUS_COLS as DC_BUS,
    GEN_COLS as DC_GEN,
    LOAD_COLS as DC_LD,
)
from model.meas_type import (
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACZeroBranch,
    DEVICE_TYPE_DCACConverter,
    MEAS_TYPE_I_AC,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_TO,
)
from secore.ac_se import ACStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import try_current_magnitude_homotopy_escape

LF_PARAMS = PowerFlowParameters(
    tol=1e-10, max_iter=60, min_voltage=0.1, divergence_threshold=1e6, zero_impedance_threshold=5e-4
)

SE_PARAMS_BASE = StateEstimationParameters(
    tol=1e-6,
    max_iter=80,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.5,
    max_remove=0,
    pseudo_measurement_weight_v=0.1,
    pseudo_measurement_weight_pq=0.01,
    targeted_pseudo_measurement_max=300,
    targeted_pseudo_measurement_redundancy_ratio=0.0,
    targeted_pseudo_measurement_step=10,
    voltage_floor=0.1,
    min_current_voltage=1e-3,
    power_flow_tol=1e-8,
    power_flow_max_iter=50,
    power_flow_min_voltage=0.1,
    zero_impedance_threshold=5e-4,
)


def build_scalable_acdc_microgrid_e(
    n_zones: int = 1,
    *,
    light_standby: bool = False,
    heavy_reactive: bool = False,
    pv_scale: float = 1.0,
    load_scale: float = 1.0,
    vsc_aux_scale: float = 1.0,
    artificial_small_x: float | None = None,
    p_base: float = 10.0,
) -> tuple[str, dict]:
    """模块化构造 1~12 区互联交直流混合微电网（每区 26 物理节点：18 AC + 8 DC + 6 ACBreak + 3 DCBreak + 3 极小阻抗母排 + 2 VSC）。
    - n_zones=1  -> MG-26  (26 节点, 9 断路器, 2 VSC, 1 闭合零阻抗环)
    - n_zones=2  -> MG-52  (52 节点, 18 断路器, 4 VSC, 2 闭合零阻抗环)
    - n_zones=4  -> MG-104 (104 节点, 36 断路器, 8 VSC, 4 闭合零阻抗环)
    - n_zones=6  -> MG-156 (156 节点, 54 断路器, 12 VSC, 6 闭合零阻抗环)
    - n_zones=12 -> MG-312 (312 节点, 108 断路器, 24 VSC, 12 闭合零阻抗环)
    """
    ac_nodes, dc_nodes = [], []
    ac_branches, ac_breakers = [], []
    dc_branches, dc_breakers = [], []
    ac_gens, ac_loads = [], []
    dc_gens, dc_loads = [], []
    dcacs = []

    ac_br_id = 1
    ac_bk_id = 1
    dc_br_id = 1
    dc_bk_id = 1
    ac_g_id = 1
    ac_l_id = 1
    dc_g_id = 1
    dc_l_id = 1
    vsc_id = 1

    # 负荷与轻载基准参数
    if light_standby:
        ld_f3_p, ld_f3_q = 0.002, 0.001
        ld_f3b_p, ld_f3b_q = 0.0004, 0.0002
        vsc2_p, vsc2_q = 0.003, 0.001
        dc_ld8_p = 0.002
    elif heavy_reactive:
        ld_f3_p, ld_f3_q = 0.85, 0.95
        ld_f3b_p, ld_f3b_q = 0.70, 0.85
        vsc2_p, vsc2_q = 0.65, 0.55
        dc_ld8_p = 0.45
    else:
        ld_f3_p, ld_f3_q = 0.55 * load_scale, 0.25 * load_scale
        ld_f3b_p, ld_f3b_q = 0.40 * load_scale, 0.18 * load_scale
        vsc2_p, vsc2_q = 0.45 * vsc_aux_scale, 0.15 * vsc_aux_scale
        dc_ld8_p = max(0.001, 0.35 * load_scale)

    # 多区互联时按区数微调单区基准功率防止主变过载，确保所有规模均在物理稳态可行域内
    zone_scale = 1.0 / (1.0 + 0.10 * max(0, n_zones - 1))

    for z in range(n_zones):
        ac_off = z * 18
        dc_off = z * 8
        zp = f"z{z+1}_" if n_zones > 1 else ""

        for i in range(1, 19):
            ac_nodes.append(f"# {ac_off + i} {zp}ac_b{i} 10.0 10.0 0.0 1 1")
        for i in range(1, 9):
            dc_nodes.append(f"# {dc_off + i} {zp}dc_b{i} 1.5 1.5 1 1")

        # 交流高 R/X 电缆 + 2 条极小阻抗母排短缆
        z_ac_br = [
            (f"{zp}ac_ln_4_5", 4, 5, 0.025, 0.022, 0.002),
            (f"{zp}ac_ln_5_6", 5, 6, 0.032, 0.026, 0.002),
            (f"{zp}ac_ln_6_7", 6, 7, 0.028, 0.020, 0.001),
            (f"{zp}ac_ln_8_9", 8, 9, 0.022, 0.020, 0.002),
            (f"{zp}ac_ln_9_10", 9, 10, 0.030, 0.028, 0.002),
            (f"{zp}ac_ln_10_11", 10, 11, 0.026, 0.022, 0.001),
            (f"{zp}ac_ln_12_13", 12, 13, 0.035, 0.030, 0.000),
            (f"{zp}ac_ln_13_14", 13, 14, 0.040, 0.035, 0.000),
            (f"{zp}ac_short_5_15", 5, 15, 1.0e-4, 1.5e-4, 0.001),
            (f"{zp}ac_ln_15_16", 15, 16, 0.024, 0.022, 0.001),
            (f"{zp}ac_short_9_17", 9, 17, 8.0e-5, 1.2e-4, 0.001),
            (f"{zp}ac_ln_17_18", 17, 18, 0.020, 0.018, 0.001),
        ]
        for nm, u, v, r, x, b in z_ac_br:
            ac_branches.append((ac_br_id, nm, ac_off + u, ac_off + v, r, x, b))
            ac_br_id += 1

        # 交流 6 台断路器（含双母联并联断路器零阻抗闭环）
        z_ac_bk = [
            (f"{zp}ac_bk_pcc", 1, 2),
            (f"{zp}ac_bk_tie1", 2, 3),
            (f"{zp}ac_bk_tie2", 2, 3),
            (f"{zp}ac_bk_f1", 2, 4),
            (f"{zp}ac_bk_f2", 3, 8),
            (f"{zp}ac_bk_f3", 3, 12),
        ]
        for nm, u, v in z_ac_bk:
            ac_breakers.append((ac_bk_id, nm, ac_off + u, ac_off + v))
            ac_bk_id += 1

        # 直流电缆 + 1 条直流极小电阻短母排
        z_dc_br = [
            (f"{zp}dc_ln_3_4", 3, 4, 0.018),
            (f"{zp}dc_ln_4_5", 4, 5, 0.024),
            (f"{zp}dc_ln_6_7", 6, 7, 0.020),
            (f"{zp}dc_ln_7_8", 7, 8, 0.026),
            (f"{zp}dc_short_4_7", 4, 7, 1.5e-4),
        ]
        for nm, u, v, r in z_dc_br:
            dc_branches.append((dc_br_id, nm, dc_off + u, dc_off + v, r))
            dc_br_id += 1

        z_dc_bk = [
            (f"{zp}dc_bk_tie", 1, 2),
            (f"{zp}dc_bk_f1", 2, 3),
            (f"{zp}dc_bk_f2", 1, 6),
        ]
        for nm, u, v in z_dc_bk:
            dc_breakers.append((dc_bk_id, nm, dc_off + u, dc_off + v))
            dc_bk_id += 1

        # 区际联络线（交流 1 号母线互联 + 直流 1 号母线互联）
        if z > 0:
            prev_ac = (z - 1) * 18
            prev_dc = (z - 1) * 8
            ac_branches.append((ac_br_id, f"tie_ac_{z}_{z+1}", prev_ac + 1, ac_off + 1, 0.015, 0.018, 0.002))
            ac_br_id += 1
            dc_branches.append((dc_br_id, f"tie_dc_{z}_{z+1}", prev_dc + 1, dc_off + 1, 0.012))
            dc_br_id += 1

        # 电源与负荷
        if z == 0:
            ac_gens.append(f"# {ac_g_id} {zp}ac_pcc {ac_off+1} SLACK 0.0 0.0 10.2 1.0 -50.0 80.0 -50.0 50.0 1")
            ac_g_id += 1
            dc_gens.append(f"# {dc_g_id} {zp}dc_bess {dc_off+1} V 0.0 1.53 0.0 1")
            dc_g_id += 1

        pv_ac_p = 1.2 * pv_scale * zone_scale
        pv_ac_q = 0.15 * pv_scale * zone_scale
        ac_gens.append(f"# {ac_g_id} {zp}ac_pv1 {ac_off+7} PQ {pv_ac_p:.6g} {pv_ac_q:.6g} 10.0 1.0 0.0 10.0 -5.0 5.0 1")
        ac_g_id += 1

        pv_dc_p = 0.55 * pv_scale * zone_scale
        dc_gens.append(f"# {dc_g_id} {zp}dc_pv {dc_off+8} P {pv_dc_p:.6g} 1.50 0.0 1")
        dc_g_id += 1

        ac_loads.append(f"# {ac_l_id} {zp}ac_ld6 {ac_off+6} {1.50*load_scale*zone_scale:.6g} 1.0 0.0 0.0 {0.55*load_scale*zone_scale:.6g} 1.0 0.0 0.0 1"); ac_l_id += 1
        ac_loads.append(f"# {ac_l_id} {zp}ac_ld11 {ac_off+11} {1.35*load_scale*zone_scale:.6g} 1.0 0.0 0.0 {0.48*load_scale*zone_scale:.6g} 1.0 0.0 0.0 1"); ac_l_id += 1
        ac_loads.append(f"# {ac_l_id} {zp}ac_ld13 {ac_off+13} {ld_f3_p*zone_scale:.6g} 1.0 0.0 0.0 {ld_f3_q*zone_scale:.6g} 1.0 0.0 0.0 1"); ac_l_id += 1
        ac_loads.append(f"# {ac_l_id} {zp}ac_ld14 {ac_off+14} {ld_f3b_p*zone_scale:.6g} 1.0 0.0 0.0 {ld_f3b_q*zone_scale:.6g} 1.0 0.0 0.0 1"); ac_l_id += 1
        ac_loads.append(f"# {ac_l_id} {zp}ac_ld16 {ac_off+16} {0.95*load_scale*zone_scale:.6g} 1.0 0.0 0.0 {0.35*load_scale*zone_scale:.6g} 1.0 0.0 0.0 1"); ac_l_id += 1

        dc_loads.append(f"# {dc_l_id} {zp}dc_ev5 {dc_off+5} {1.10*load_scale*zone_scale:.6g} 1.0 0.0 0.0 1"); dc_l_id += 1
        dc_loads.append(f"# {dc_l_id} {zp}dc_ld8 {dc_off+8} {dc_ld8_p*zone_scale:.6g} 1.0 0.0 0.0 1"); dc_l_id += 1

        # VSC 互联换流器
        vsc1_p = 0.90 * zone_scale * (0.4 + 0.6 * load_scale)
        vsc1_q = 0.25 * zone_scale * (0.4 + 0.6 * load_scale)
        dcacs.append(f"# {vsc_id} {zp}vsc_main {ac_off+10} {dc_off+4} 0.008 0.006 PQ NONE {vsc1_p:.6g} 0.0 {vsc1_q:.6g} 0.0 0.0 1"); vsc_id += 1
        dcacs.append(f"# {vsc_id} {zp}vsc_aux {ac_off+18} {dc_off+7} 0.008 0.006 PQ NONE {vsc2_p*zone_scale:.6g} 0.0 {vsc2_q*zone_scale:.6g} 0.0 0.0 1"); vsc_id += 1

    if artificial_small_x is not None:
        for _, bname, u, v in ac_breakers:
            ac_branches.append((ac_br_id, bname, u, v, artificial_small_x * 0.2, artificial_small_x, 0.0))
            ac_br_id += 1
        for _, bname, u, v in dc_breakers:
            dc_branches.append((dc_br_id, bname, u, v, artificial_small_x))
            dc_br_id += 1
        ac_bk_block = ""
        dc_bk_block = ""
    else:
        ac_bk_lines = "\n".join(f"# {idx} {nm} {u} {v} 1 1" for idx, nm, u, v in ac_breakers)
        dc_bk_lines = "\n".join(f"# {idx} {nm} {u} {v} 1 1" for idx, nm, u, v in dc_breakers)
        ac_bk_block = f"<ACBreak>\n@ idx name i_node j_node closed_status run_stat\n{ac_bk_lines}\n</ACBreak>\n"
        dc_bk_block = f"<DCBreak>\n@ idx name i_node j_node closed_status run_stat\n{dc_bk_lines}\n</DCBreak>\n"

    ac_br_lines = "\n".join(
        f"# {idx} {nm} {u} {v} {r:.8g} {x:.8g} {b:.8g} 1 10.0" for idx, nm, u, v, r, x, b in ac_branches
    )
    dc_br_lines = "\n".join(
        f"# {idx} {nm} {u} {v} {r:.8g} 1 10.0" for idx, nm, u, v, r in dc_branches
    )

    e_text = f"""<!System=ACDC_MG_Z{n_zones}!>
<Model>
@ p_base u_unit p_unit i_unit
# {p_base} kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
{chr(10).join(ac_nodes)}
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
{ac_br_lines}
</ACBranch>

{ac_bk_block}

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
{chr(10).join(ac_gens)}
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
{chr(10).join(ac_loads)}
</ACLoad>

<DCNode>
@ idx name vbase voltage isl run_stat
{chr(10).join(dc_nodes)}
</DCNode>

<DCBranch>
@ idx name i_node j_node r run_stat i_max
{dc_br_lines}
</DCBranch>

{dc_bk_block}

<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
{chr(10).join(dc_gens)}
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
{chr(10).join(dc_loads)}
</DCLoad>

<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
{chr(10).join(dcacs)}
</DCACConverter>
"""
    meta = {
        "n_zones": n_zones,
        "n_ac_bus": 18 * n_zones,
        "n_dc_bus": 8 * n_zones,
        "n_total_bus": 26 * n_zones,
        "n_ac_break": 6 * n_zones,
        "n_dc_break": 3 * n_zones,
        "n_small_z": 3 * n_zones,
        "n_vsc": 2 * n_zones,
        "n_zloops": n_zones,
    }
    return e_text, meta


def solve_truth(e_path: Path, *, zero_th: float = 5e-4) -> HybridPowerFlowCalc:
    params = LF_PARAMS.with_overrides(zero_impedance_threshold=zero_th)
    hc = HybridPowerFlowCalc.from_file_fast(e_path, parameters=params, verbose=False)
    hc.prepare()
    rc = hc.run(result_mode="array")
    assert rc == 0 and hc.converged, f"Hybrid LF failed on {e_path}"
    return hc


def _get_active_table(est: HybridStateEstimator):
    for name in ("_active_measurement_table_ref", "_active_measurement_source_table", "active_measurement_table"):
        attr = getattr(est, name, None)
        if attr is not None:
            return attr() if callable(attr) else attr
    raise AttributeError("No active measurement table found")


def generate_meas_rows(
    hc: HybridPowerFlowCalc,
    rng: np.random.Generator,
    *,
    scenario: str = "S1_std",
    include_zib_meas: bool = True,
    include_ac_curr: bool = True,
    artificial_small_x: bool = False,
    cone_neg_factor: float | None = None,
    inject_bad_data: bool = False,
) -> list[str]:
    """生成贴合交直流微电网的混合量测集（开关柜高精度 P/Q/I + 馈线/末端负荷稀疏功率 + 丰富 RMS 电流 I>=0）。"""
    ac_ppc = hc.ac_calc.ppc
    dc_ppc = hc.dc_calc.ppc
    ac_res = hc.result["ac"]
    dc_res = hc.result["dc"]
    dcac_res = hc.result["dcac"]

    p_base = float(ac_ppc["base"]["p_base"])
    ac_bus = ac_res["bus"]
    ac_bus_map = {int(ac_bus[r, AC_BUS["idx"]]): r for r in range(ac_bus.shape[0])}
    ac_vbase = np.abs(ac_bus[:, AC_BUS["vbase"]])
    ac_ibase = p_base / (np.sqrt(3.0) * ac_vbase)

    dc_bus = dc_res["bus"]
    dc_bus_map = {int(dc_bus[r, DC_BUS["idx"]]): r for r in range(dc_bus.shape[0])}
    dc_vbase = np.abs(dc_bus[:, DC_BUS["vbase"]])
    dc_ibase = p_base / dc_vbase

    rows: list[str] = []
    mid = 1

    sig_v = 0.004
    sig_sw_pq = 0.006
    sig_br_pq = 0.015
    sig_ld_pq = 0.045
    sig_i = 0.005

    w_v, w_sw_pq, w_br_pq, w_ld_pq, w_i = 400.0, 250.0, 60.0, 15.0, 300.0
    if scenario == "S3_low_q":
        w_v, w_br_pq, w_ld_pq, w_i = 40.0, 20.0, 8.0, 600.0

    def add(dt: str, dname: str, mt: str, w: float, val_phys: float, sigma_phys: float, *, nonneg: bool = False):
        nonlocal mid
        noisy = float(val_phys + rng.normal(0.0, sigma_phys))
        if nonneg:
            noisy = max(0.0, noisy)
        rows.append(f"# {mid} m_{mid} {dt} {dname} {mt} {w:.6g} 1 {noisy:.10g} 0")
        mid += 1

    # 1. 关键母线电压量测（每区 1,2,3,10,18 及 S2 增 6,13）
    ac_v_local = {1, 2, 3, 10, 18} if scenario != "S2_cone" else {1, 2, 3, 6, 10, 13, 18}
    for r in range(ac_bus.shape[0]):
        b_idx = int(ac_bus[r, AC_BUS["idx"]])
        loc = ((b_idx - 1) % 18) + 1
        if loc in ac_v_local:
            add("ACNode", ac_ppc["bus_name"][r], "V", w_v, float(ac_bus[r, AC_BUS["voltage"]] * ac_vbase[r]), sig_v * ac_vbase[r], nonneg=True)

    dc_v_local = {1, 2, 4, 7}
    for r in range(dc_bus.shape[0]):
        b_idx = int(dc_bus[r, DC_BUS["idx"]])
        loc = ((b_idx - 1) % 8) + 1
        if loc in dc_v_local:
            add("DCNode", dc_ppc["bus_name"][r], "V", w_v, float(dc_bus[r, DC_BUS["voltage"]] * dc_vbase[r]), sig_v * dc_vbase[r], nonneg=True)

    # 2. 交流支路与（人工小电抗模式下的）断路器
    ac_br = ac_res["branch"]
    ac_br_names = ac_ppc["branch_name"]
    bad_injected_i = False
    bad_injected_neg = False
    for r in range(ac_br.shape[0]):
        bname = str(ac_br_names[r])
        is_bk = ("ac_bk_" in bname)
        ri = ac_bus_map[int(ac_br[r, AC_BR["i_node"]])]
        rj = ac_bus_map[int(ac_br[r, AC_BR["j_node"]])]
        if is_bk:
            if not include_zib_meas or bname.endswith("ac_bk_tie2"):
                continue
            add("ACBranch", bname, "P_FROM", w_sw_pq, float(ac_br[r, AC_BR["i_p"]] * p_base), sig_sw_pq * p_base * 0.25)
            add("ACBranch", bname, "Q_FROM", w_sw_pq, float(ac_br[r, AC_BR["i_q"]] * p_base), sig_sw_pq * p_base * 0.25)
            if include_ac_curr:
                ic = float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri])
                if scenario == "S2_cone" and bname.endswith("ac_bk_f3"):
                    fac = 0.20 if cone_neg_factor is None else cone_neg_factor
                    rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i*2:.6g} 1 {max(0.0, ic*fac):.10g} 0"); mid += 1
                else:
                    add("ACBranch", bname, "I_FROM", w_i, ic, sig_i * ac_ibase[ri] * 0.2, nonneg=True)
            continue

        # 稀疏干线功率 + 区际联络线功率
        if any(bname.endswith(s) for s in ("ac_ln_4_5", "ac_ln_8_9", "ac_short_5_15", "ac_short_9_17")) or bname.startswith("tie_ac_"):
            add("ACBranch", bname, "P_FROM", w_br_pq, float(ac_br[r, AC_BR["i_p"]] * p_base), sig_br_pq * p_base * 0.25)
            if scenario != "S3_low_q" or bname.startswith("tie_ac_"):
                add("ACBranch", bname, "Q_FROM", w_br_pq, float(ac_br[r, AC_BR["i_q"]] * p_base), sig_br_pq * p_base * 0.25)
        elif scenario == "S3_low_q" and any(bname.endswith(s) for s in ("ac_ln_12_13", "ac_ln_13_14")):
            add("ACBranch", bname, "P_FROM", w_br_pq, float(ac_br[r, AC_BR["i_p"]] * p_base), sig_br_pq * p_base * 0.25)
            add("ACBranch", bname, "Q_FROM", 4.0, float(ac_br[r, AC_BR["i_q"]] * p_base), sig_br_pq * p_base * 0.25)

        if include_ac_curr:
            ic_f = float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri])
            ic_t = float(ac_br[r, AC_BR["j_c"]] * ac_ibase[rj])
            if inject_bad_data and (not bad_injected_neg) and bname.endswith("ac_ln_5_6"):
                # 非法负值交流电流量测（检验非负物理预过滤）
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i:.6g} 1 -0.05 0"); mid += 1
                bad_injected_neg = True
            elif inject_bad_data and (not bad_injected_i) and bname.endswith("ac_ln_8_9"):
                # 大幅正值电流粗差（检验 BDR）
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i:.6g} 1 {ic_f + 0.85 * ac_ibase[ri]:.10g} 0"); mid += 1
                bad_injected_i = True
            elif scenario == "S2_cone" and any(bname.endswith(s) for s in ("ac_ln_12_13", "ac_ln_13_14")):
                fac = 0.20 if cone_neg_factor is None else cone_neg_factor
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i*2:.6g} 1 {max(0.0, ic_f*fac):.10g} 0"); mid += 1
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_TO {w_i*2:.6g} 1 {max(0.0, ic_t*fac):.10g} 0"); mid += 1
            else:
                add("ACBranch", bname, "I_FROM", w_i, ic_f, sig_i * ac_ibase[ri] * 0.2, nonneg=True)
                add("ACBranch", bname, "I_TO", w_i, ic_t, sig_i * ac_ibase[rj] * 0.2, nonneg=True)

    # 3. 交流断路器（零阻抗支路）量测
    bad_injected_sw = False
    if (not artificial_small_x) and include_zib_meas and "break" in ac_res and ac_res["break"].shape[0] > 0:
        ac_bk = ac_res["break"]
        ac_bk_names = ac_ppc["break_name"]
        for r in range(ac_bk.shape[0]):
            bname = str(ac_bk_names[r])
            if bname.endswith("ac_bk_tie2"):
                continue
            ri = ac_bus_map[int(ac_bk[r, AC_BK["i_node"]])]
            p_val = float(ac_bk[r, AC_BK["p"]] * p_base)
            if inject_bad_data and (not bad_injected_sw) and bname.endswith("ac_bk_f1"):
                # 开关功率粗差
                rows.append(f"# {mid} m_{mid} ACBreak {bname} P_FROM {w_sw_pq:.6g} 1 {p_val + 4.5:.10g} 0"); mid += 1
                bad_injected_sw = True
            else:
                add("ACBreak", bname, "P_FROM", w_sw_pq, p_val, sig_sw_pq * p_base * 0.25)
            add("ACBreak", bname, "Q_FROM", w_sw_pq, float(ac_bk[r, AC_BK["q"]] * p_base), sig_sw_pq * p_base * 0.25)
            if include_ac_curr:
                ic = float(ac_bk[r, AC_BK["current"]] * ac_ibase[ri])
                if scenario == "S2_cone" and bname.endswith("ac_bk_f3"):
                    fac = 0.20 if cone_neg_factor is None else cone_neg_factor
                    rows.append(f"# {mid} m_{mid} ACBreak {bname} I_FROM {w_i*2:.6g} 1 {max(0.0, ic*fac):.10g} 0"); mid += 1
                else:
                    add("ACBreak", bname, "I_FROM", w_i, ic, sig_i * ac_ibase[ri] * 0.2, nonneg=True)

    # 4. 交流负荷与电源量测
    ac_ld = ac_res["load"]
    ac_ld_names = ac_ppc["load_name"]
    for r in range(ac_ld.shape[0]):
        rn = ac_bus_map[int(ac_ld[r, AC_LD["node"]])]
        lname = str(ac_ld_names[r])
        add("ACLoad", lname, "P_LOAD", w_ld_pq, float(ac_ld[r, AC_LD["p"]] * p_base), sig_ld_pq * p_base * 0.25)
        add("ACLoad", lname, "Q_LOAD", w_ld_pq, float(ac_ld[r, AC_LD["q"]] * p_base), sig_ld_pq * p_base * 0.25)
        if include_ac_curr:
            ic = float(ac_ld[r, AC_LD["current"]] * ac_ibase[rn])
            if scenario == "S2_cone" and any(lname.endswith(s) for s in ("ac_ld13", "ac_ld14")):
                rows.append(f"# {mid} m_{mid} ACLoad {lname} I_LOAD {w_i*2:.6g} 1 0.0 0"); mid += 1
            else:
                add("ACLoad", lname, "I_LOAD", w_i, ic, sig_i * ac_ibase[rn] * 0.2, nonneg=True)

    ac_gen = ac_res["gen"]
    ac_gen_names = ac_ppc["gen_name"]
    for r in range(ac_gen.shape[0]):
        rn = ac_bus_map[int(ac_gen[r, AC_GEN["node"]])]
        gname = str(ac_gen_names[r])
        add("ACGenerator", gname, "P_GEN", w_br_pq, float(ac_gen[r, AC_GEN["p"]] * p_base), sig_br_pq * p_base * 0.25)
        add("ACGenerator", gname, "Q_GEN", w_br_pq, float(ac_gen[r, AC_GEN["q"]] * p_base), sig_br_pq * p_base * 0.25)
        if include_ac_curr:
            add("ACGenerator", gname, "I_GEN", w_i, float(ac_gen[r, AC_GEN["current"]] * ac_ibase[rn]), sig_i * ac_ibase[rn] * 0.2, nonneg=True)

    # 5. 直流支路、直流断路器、负荷与电源
    dc_br = dc_res["branch"]
    dc_br_names = dc_ppc["branch_name"]
    for r in range(dc_br.shape[0]):
        bname = str(dc_br_names[r])
        is_bk = ("dc_bk_" in bname)
        ri = dc_bus_map[int(dc_br[r, DC_BR["i_node"]])]
        if is_bk and not include_zib_meas:
            continue
        if is_bk or bname.startswith("tie_dc_"):
            add("DCBranch", bname, "P_FROM", w_sw_pq, float(dc_br[r, DC_BR["i_p"]] * p_base), sig_sw_pq * p_base * 0.2)
            add("DCBranch", bname, "I_FROM", w_i, float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]), sig_i * dc_ibase[ri] * 0.15)
        else:
            if any(bname.endswith(s) for s in ("dc_ln_3_4", "dc_ln_6_7")):
                add("DCBranch", bname, "P_FROM", w_br_pq, float(dc_br[r, DC_BR["i_p"]] * p_base), sig_br_pq * p_base * 0.2)
            add("DCBranch", bname, "I_FROM", w_i, float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]), sig_i * dc_ibase[ri] * 0.15)

    if (not artificial_small_x) and include_zib_meas and "break" in dc_res and dc_res["break"].shape[0] > 0:
        dc_bk = dc_res["break"]
        dc_bk_names = dc_ppc["break_name"]
        for r in range(dc_bk.shape[0]):
            bname = str(dc_bk_names[r])
            ri = dc_bus_map[int(dc_bk[r, DC_BK["i_node"]])]
            add("DCBreak", bname, "P_FROM", w_sw_pq, float(dc_bk[r, DC_BK["p"]] * p_base), sig_sw_pq * p_base * 0.2)
            add("DCBreak", bname, "I_FROM", w_i, float(dc_bk[r, DC_BK["current"]] * dc_ibase[ri]), sig_i * dc_ibase[ri] * 0.15)

    dc_ld = dc_res["load"]
    for r in range(dc_ld.shape[0]):
        rn = dc_bus_map[int(dc_ld[r, DC_LD["node"]])]
        add("DCLoad", dc_ppc["load_name"][r], "P_LOAD", w_ld_pq, float(dc_ld[r, DC_LD["p"]] * p_base), sig_ld_pq * p_base * 0.2)
        add("DCLoad", dc_ppc["load_name"][r], "I_LOAD", w_i, float(dc_ld[r, DC_LD["current"]] * dc_ibase[rn]), sig_i * dc_ibase[rn] * 0.15)

    dc_gen = dc_res["gen"]
    for r in range(dc_gen.shape[0]):
        add("DCGenerator", dc_ppc["gen_name"][r], "P_GEN", w_br_pq, float(dc_gen[r, DC_GEN["p"]] * p_base), sig_br_pq * p_base * 0.2)

    # 6. VSC 端口量测
    dcac_names = list(getattr(hc, "dcac_names", []))
    for r in range(dcac_res.shape[0]):
        cname = str(dcac_names[r]) if r < len(dcac_names) else f"vsc_{r+1}"
        p_dc, p_ac, q_ac, i_dc, i_ac = [float(dcac_res[r, c]) for c in range(5)]
        add("DCACConverter", cname, "P_AC", w_br_pq, p_ac * p_base, sig_br_pq * p_base * 0.25)
        add("DCACConverter", cname, "Q_AC", w_br_pq, q_ac * p_base, sig_br_pq * p_base * 0.25)
        add("DCACConverter", cname, "P_DC", w_br_pq, p_dc * p_base, sig_br_pq * p_base * 0.25)
        if include_ac_curr:
            ac_i_base = p_base / (math.sqrt(3.0) * 10.0)
            if scenario == "S2_cone" and cname.endswith("vsc_aux"):
                fac = 0.15 if cone_neg_factor is None else cone_neg_factor
                rows.append(f"# {mid} m_{mid} DCACConverter {cname} I_AC {w_i*2:.6g} 1 {max(0.0, i_ac*ac_i_base*fac):.10g} 0"); mid += 1
            else:
                add("DCACConverter", cname, "I_AC", w_i, i_ac * ac_i_base, sig_i * ac_i_base * 0.2, nonneg=True)

    return rows


def write_meas(path: Path, rows: list[str]) -> Path:
    path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type weight valid value status\n"
        + "\n".join(rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )
    return path


def extract_errors(est: HybridStateEstimator, x: np.ndarray, truth_hc: HybridPowerFlowCalc) -> dict:
    est.apply_state(x)
    ac_sub = est._ac_sub_estimator
    dc_sub = est._dc_sub_estimator

    ac_bus_t = truth_hc.result["ac"]["bus"]
    t_v = {int(ac_bus_t[r, AC_BUS["idx"]]): float(ac_bus_t[r, AC_BUS["voltage"]]) for r in range(ac_bus_t.shape[0])}
    t_a = {int(ac_bus_t[r, AC_BUS["idx"]]): float(ac_bus_t[r, AC_BUS["angle"]]) for r in range(ac_bus_t.shape[0])}
    ac_ppc_e = ac_sub._ac_ppc_dict()
    ac_bus_e = ac_ppc_e["bus"]
    ev, tv, ea, ta = [], [], [], []
    for r in range(ac_bus_e.shape[0]):
        idx = int(ac_bus_e[r, AC_BUS["idx"]])
        if idx in t_v:
            ev.append(float(ac_bus_e[r, AC_BUS["voltage"]]))
            tv.append(t_v[idx])
            ea.append(float(ac_bus_e[r, AC_BUS["angle"]]))
            ta.append(t_a[idx])
    ev, tv = np.asarray(ev), np.asarray(tv)
    ea = np.asarray(ea) - ea[0]
    ta = np.asarray(ta) - ta[0]
    ang_deg = np.degrees(np.arctan2(np.sin(ea - ta), np.cos(ea - ta)))

    dc_bus_t = truth_hc.result["dc"]["bus"]
    tdv = {int(dc_bus_t[r, DC_BUS["idx"]]): float(dc_bus_t[r, DC_BUS["voltage"]]) for r in range(dc_bus_t.shape[0])}
    dc_bus_e = dc_sub._dc_ppc_dict()["bus"]
    edv, tdv_l = [], []
    for r in range(dc_bus_e.shape[0]):
        idx = int(dc_bus_e[r, DC_BUS["idx"]])
        if idx in tdv:
            edv.append(float(dc_bus_e[r, DC_BUS["voltage"]]))
            tdv_l.append(tdv[idx])
    edv, tdv_l = np.asarray(edv), np.asarray(tdv_l)

    ac_br_t = truth_hc.result["ac"]["branch"]
    t_br_i = {str(truth_hc.ac_calc.ppc["branch_name"][r]): float(ac_br_t[r, AC_BR["i_c"]]) for r in range(ac_br_t.shape[0])}
    ac_br_e = ac_ppc_e["branch"]
    ac_br_en = ac_ppc_e["branch_name"]
    ebi, tbi = [], []
    for r in range(ac_br_e.shape[0]):
        nm = str(ac_br_en[r])
        if nm in t_br_i and "ac_bk_" not in nm:
            ebi.append(float(ac_br_e[r, AC_BR["i_c"]]))
            tbi.append(t_br_i[nm])
    i_br_rmse = float(np.sqrt(np.mean((np.asarray(ebi) - np.asarray(tbi)) ** 2))) if ebi else float("nan")

    ac_bk_t = truth_hc.result["ac"]["break"]
    t_bk_i = {str(truth_hc.ac_calc.ppc["break_name"][r]): float(ac_bk_t[r, AC_BK["current"]]) for r in range(ac_bk_t.shape[0])}
    eswi, tswi = [], []
    if "break" in ac_ppc_e and ac_ppc_e["break"].shape[0] > 0:
        for r in range(ac_ppc_e["break"].shape[0]):
            nm = str(ac_ppc_e["break_name"][r])
            if nm in t_bk_i:
                eswi.append(float(ac_ppc_e["break"][r, AC_BK["current"]]))
                tswi.append(t_bk_i[nm])
    else:
        for r in range(ac_br_e.shape[0]):
            nm = str(ac_br_en[r])
            if nm in t_bk_i:
                eswi.append(float(ac_br_e[r, AC_BR["i_c"]]))
                tswi.append(t_bk_i[nm])
    i_sw_rmse = float(np.sqrt(np.mean((np.asarray(eswi) - np.asarray(tswi)) ** 2))) if eswi else float("nan")

    return {
        "v_ac_rmse": float(np.sqrt(np.mean((ev - tv) ** 2))),
        "ang_rmse_deg": float(np.sqrt(np.mean(ang_deg ** 2))),
        "v_dc_rmse": float(np.sqrt(np.mean((edv - tdv_l) ** 2))),
        "i_br_rmse": i_br_rmse,
        "i_sw_rmse": i_sw_rmse,
    }


def compute_cond(est: HybridStateEstimator) -> float:
    H0 = est.jacobian_sparse(est.initial_state(flat=True))
    w0 = np.asarray(_get_active_table(est).weight, dtype=np.float64)
    if H0.shape[1] > 400:
        # 大规模系统用特征值估计避免稠密 SVD 过慢
        from scipy.sparse.linalg import eigsh
        G = (H0.T @ diags(w0) @ H0).tocsc()
        try:
            lmax = float(eigsh(G, k=1, which="LM", return_eigenvectors=False)[0])
            lmin = float(eigsh(G, k=1, sigma=1e-6, which="LM", return_eigenvectors=False)[0])
            return float(abs(lmax) / max(abs(lmin), 1e-30))
        except Exception:
            pass
    G0 = (H0.T @ diags(w0) @ H0).toarray()
    sv = np.linalg.svd(G0, compute_uv=False)
    return float(sv[0] / max(sv[-1], 1e-30))


def solve_baseline(
    est: HybridStateEstimator,
    mode: str,
    *,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> tuple[bool, int, np.ndarray, float]:
    t0 = time.perf_counter()
    x = est.initial_state(flat=True).copy()
    tbl = _get_active_table(est)
    z_base = np.asarray(tbl.value, dtype=np.float64).copy()
    w_base = np.asarray(tbl.weight, dtype=np.float64).copy()
    mt = np.asarray(tbl.meas_type_code, dtype=np.int16)
    dev_t = np.asarray(tbl.device_type_code, dtype=np.int16)
    ac_dev_mask = np.isin(
        dev_t,
        (
            DEVICE_TYPE_ACBranch,
            DEVICE_TYPE_ACBreak,
            DEVICE_TYPE_ACGenerator,
            DEVICE_TYPE_ACLoad,
            DEVICE_TYPE_ACZeroBranch,
            DEVICE_TYPE_DCACConverter,
        ),
    )
    ac_i_mask = ac_dev_mask & np.isin(
        mt, (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO, MEAS_TYPE_I_LOAD, MEAS_TYPE_I_GEN, MEAS_TYPE_I_AC)
    )

    n = x.size
    lam = 1e-3 if mode == "std_lm" else 0.0
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        z_est = est.evaluate(x)
        H = est.jacobian_sparse(x).tocsc()

        if mode == "sq_curr":
            r = z_base - z_est
            w = w_base.copy()
            if np.any(ac_i_mask):
                h_i = np.maximum(z_est[ac_i_mask], 0.0)
                z_i = np.maximum(z_base[ac_i_mask], 0.0)
                r[ac_i_mask] = z_i * z_i - h_i * h_i
                w[ac_i_mask] = w_base[ac_i_mask] / (4.0 * np.maximum(z_i * z_i, 1e-6))
                row_scale = np.ones(z_base.size, dtype=np.float64)
                row_scale[ac_i_mask] = 2.0 * h_i
                H = diags(row_scale) @ H
        else:
            r = z_base - z_est
            w = w_base.copy()

        if mode == "huber_irls":
            real_m = w < 1e5
            u = np.abs(r) * np.sqrt(np.maximum(w, 0.0))
            delta = 1.5
            hub = np.where(real_m & (u > delta), delta / np.maximum(u, 1e-12), 1.0)
            w = w * hub

        G = (H.T @ diags(w) @ H).tocsc()
        rhs = H.T @ (w * r)
        if mode == "std_lm":
            diag_g = np.maximum(G.diagonal(), 1e-6)
            G_reg = G + diags(lam * diag_g)
        elif mode == "sq_curr":
            G_reg = G + 1e-8 * eye(n, format="csc")
        else:
            G_reg = G + 1e-10 * eye(n, format="csc")

        try:
            dx = np.asarray(spsolve(G_reg, rhs), dtype=np.float64).ravel()
        except Exception:
            break
        if not np.all(np.isfinite(dx)):
            break

        if mode == "std_lm":
            obj0 = 0.5 * float(np.sum(w * r * r))
            x_try = x + dx
            z_try = est.evaluate(x_try)
            r_try = z_base - z_try
            obj1 = 0.5 * float(np.sum(w * r_try * r_try))
            if np.isfinite(obj1) and obj1 < obj0:
                x = x_try
                lam = max(lam * 0.3, 1e-12)
                if float(np.max(np.abs(dx))) < tol:
                    converged = True
                    break
            else:
                lam = min(lam * 5.0, 1e10)
        else:
            step = 1.0
            obj0 = 0.5 * float(np.sum(w * r * r))
            if mode in ("sq_curr", "huber_irls"):
                accepted = False
                for _ in range(6):
                    x_try = x + step * dx
                    z_try = est.evaluate(x_try)
                    if mode == "sq_curr":
                        r_try = z_base - z_try
                        if np.any(ac_i_mask):
                            r_try[ac_i_mask] = z_base[ac_i_mask] ** 2 - np.maximum(z_try[ac_i_mask], 0.0) ** 2
                    else:
                        r_try = z_base - z_try
                    obj1 = 0.5 * float(np.sum(w * r_try * r_try))
                    if np.isfinite(obj1) and obj1 <= obj0 * (1.0 + 1e-9):
                        x = x_try
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    x = x + 0.1 * dx
            else:
                max_dx = float(np.max(np.abs(dx)))
                if max_dx > 5.0:
                    dx = dx * (5.0 / max_dx)
                x = x + dx
            if float(np.max(np.abs(step * dx))) < tol:
                converged = True
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return converged, iters, x, elapsed_ms


def run_exp1_scalability(tmp: Path) -> list[dict]:
    """Exp1: 5 规模梯度交直流微电网（26 -> 312 节点）可扩展性与条件数对比（含轻载锥尖工况）。"""
    print("\n[Exp1] Multi-scale AC/DC Microgrid Scalability (26 -> 312 buses)...")
    configs = [
        ("MG-26", 1),
        ("MG-52", 2),
        ("MG-104", 4),
        ("MG-156", 6),
        ("MG-312", 12),
    ]
    out = []
    for name, nz in configs:
        e_text, meta = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=True)
        ep = tmp / f"{name}.e"
        ep.write_text(e_text, encoding="utf-8")
        hc = solve_truth(ep, zero_th=5e-4)

        e_art_text, _ = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=True, artificial_small_x=1e-5)
        ep_art = tmp / f"{name}_art.e"
        ep_art.write_text(e_art_text, encoding="utf-8")
        hc_art = solve_truth(ep_art, zero_th=0.0)

        rng = np.random.default_rng(700 + nz)
        mp = write_meas(tmp / f"{name}.meas", generate_meas_rows(hc, rng, scenario="S2_cone"))
        rng_a = np.random.default_rng(700 + nz)
        mp_art = write_meas(tmp / f"{name}_art.meas", generate_meas_rows(hc_art, rng_a, scenario="S2_cone", artificial_small_x=True))

        # Proposed (3 次取中位耗时)
        ms_p_list = []
        for _ in range(3):
            se_p = HybridStateEstimator(str(ep), str(mp), parameters=SE_PARAMS_BASE, flat_start=True)
            se_p.prepare()
            t0 = time.perf_counter()
            r_p = se_p.estimate()
            ms_p_list.append((time.perf_counter() - t0) * 1000.0)
        err_p = extract_errors(se_p, r_p.x, hc)
        cond_p = compute_cond(se_p)

        # ArtSmallX
        se_a = HybridStateEstimator(str(ep_art), str(mp_art), parameters=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0), flat_start=True)
        se_a.prepare()
        t0 = time.perf_counter()
        r_a = se_a.estimate()
        ms_a = (time.perf_counter() - t0) * 1000.0
        err_a = extract_errors(se_a, r_a.x, hc)
        cond_a = compute_cond(se_a)

        # StdGN & SqCurr & StdLM
        se_b = HybridStateEstimator(str(ep), str(mp), parameters=SE_PARAMS_BASE, flat_start=True)
        se_b.prepare()
        c_gn, it_gn, x_gn, ms_gn = solve_baseline(se_b, "std_gn")
        c_sq, it_sq, x_sq, ms_sq = solve_baseline(se_b, "sq_curr")
        c_lm, it_lm, x_lm, ms_lm = solve_baseline(se_b, "std_lm")

        rec = {
            "name": name,
            **meta,
            "n_state": int(se_p.n_state),
            "n_meas": int(_get_active_table(se_p).value.size),
            "proposed": {
                "conv": bool(r_p.converged),
                "iters": int(r_p.iterations),
                "ms": float(np.median(ms_p_list)),
                "cond_g": cond_p,
                **err_p,
            },
            "art_small_x": {
                "conv": bool(r_a.converged),
                "iters": int(r_a.iterations),
                "ms": ms_a,
                "cond_g": cond_a,
                **err_a,
            },
            "std_gn": {"conv": c_gn, "iters": it_gn, "ms": ms_gn},
            "sq_curr": {"conv": c_sq, "iters": it_sq, "ms": ms_sq},
            "std_lm": {"conv": c_lm, "iters": it_lm, "ms": ms_lm},
        }
        out.append(rec)
        print(
            f"  {name:<7} buses={meta['n_total_bus']:3d} state={se_p.n_state:4d} | "
            f"Prop: {rec['proposed']['ms']:6.1f}ms ({r_p.iterations}it, Vac={err_p['v_ac_rmse']:.5f}, cond={cond_p:.1e}) | "
            f"ArtX: {ms_a:6.1f}ms ({r_a.iterations}it, Vac={err_a['v_ac_rmse']:.5f}, cond={cond_a:.1e}) | "
            f"GN: conv={c_gn}({ms_gn:.0f}ms) SqI2: conv={c_sq}({ms_sq:.0f}ms) LM: conv={c_lm}({ms_lm:.0f}ms)"
        )
    return out


def run_exp2_mc_benchmark(tmp: Path, *, n_trials: int = 20) -> dict:
    """Exp2: MG-26 & MG-52 上 8 方法 × 3 工况 × 20 轮 Monte Carlo 平启动对比。"""
    print(f"\n[Exp2] 8-Method Monte Carlo Comparison ({n_trials} trials/scenario)...")
    methods = [
        "Proposed",
        "ArtSmallX_1e-5",
        "DropZIBMeas",
        "DropACCurr",
        "StdGN_WLS",
        "SqCurr_I2_WLS",
        "StdLM_WLS",
        "Huber_IRLS",
    ]
    scenarios = [
        ("MG26_S1_std", 1, "S1_std", False, False),
        ("MG26_S2_cone", 1, "S2_cone", True, False),
        ("MG26_S3_low_q", 1, "S3_low_q", False, True),
        ("MG52_S2_cone", 2, "S2_cone", True, False),
    ]
    results = {}
    for sc_key, nz, sc_code, light_f, heavy_q in scenarios:
        e_txt, _ = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=light_f, heavy_reactive=heavy_q)
        ep = tmp / f"{sc_key}.e"
        ep.write_text(e_txt, encoding="utf-8")
        hc = solve_truth(ep, zero_th=5e-4)

        e_art_txt, _ = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=light_f, heavy_reactive=heavy_q, artificial_small_x=1e-5)
        ep_art = tmp / f"{sc_key}_art.e"
        ep_art.write_text(e_art_txt, encoding="utf-8")
        hc_art = solve_truth(ep_art, zero_th=0.0)

        per_m = {m: [] for m in methods}
        cond_cache = {}
        for tr in range(n_trials):
            seed = 3000 + tr * 53 + abs(hash(sc_key)) % 997
            m_full = write_meas(tmp / f"{sc_key}_{tr}_full.meas", generate_meas_rows(hc, np.random.default_rng(seed), scenario=sc_code))
            m_art = write_meas(tmp / f"{sc_key}_{tr}_art.meas", generate_meas_rows(hc_art, np.random.default_rng(seed), scenario=sc_code, artificial_small_x=True))
            m_noz = write_meas(tmp / f"{sc_key}_{tr}_noz.meas", generate_meas_rows(hc, np.random.default_rng(seed), scenario=sc_code, include_zib_meas=False))
            m_noc = write_meas(tmp / f"{sc_key}_{tr}_noc.meas", generate_meas_rows(hc, np.random.default_rng(seed), scenario=sc_code, include_ac_curr=False))

            # Proposed
            se_p = HybridStateEstimator(str(ep), str(m_full), parameters=SE_PARAMS_BASE, flat_start=True)
            se_p.prepare()
            if "Proposed" not in cond_cache:
                cond_cache["Proposed"] = compute_cond(se_p)
            t0 = time.perf_counter()
            rp = se_p.estimate()
            msp = (time.perf_counter() - t0) * 1000.0
            per_m["Proposed"].append({"conv": bool(rp.converged), "iters": int(rp.iterations), "ms": msp, "cond": cond_cache["Proposed"], **extract_errors(se_p, rp.x, hc)})

            # ArtSmallX
            se_a = HybridStateEstimator(str(ep_art), str(m_art), parameters=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0), flat_start=True)
            se_a.prepare()
            if "ArtSmallX" not in cond_cache:
                cond_cache["ArtSmallX"] = compute_cond(se_a)
            t0 = time.perf_counter()
            ra = se_a.estimate()
            msa = (time.perf_counter() - t0) * 1000.0
            per_m["ArtSmallX_1e-5"].append({"conv": bool(ra.converged), "iters": int(ra.iterations), "ms": msa, "cond": cond_cache["ArtSmallX"], **extract_errors(se_a, ra.x, hc)})

            # DropZIBMeas
            se_z = HybridStateEstimator(str(ep), str(m_noz), parameters=SE_PARAMS_BASE, flat_start=True)
            se_z.prepare()
            t0 = time.perf_counter()
            rz = se_z.estimate()
            msz = (time.perf_counter() - t0) * 1000.0
            per_m["DropZIBMeas"].append({"conv": bool(rz.converged), "iters": int(rz.iterations), "ms": msz, "cond": cond_cache["Proposed"], **extract_errors(se_z, rz.x, hc)})

            # DropACCurr
            se_c = HybridStateEstimator(str(ep), str(m_noc), parameters=SE_PARAMS_BASE, flat_start=True)
            se_c.prepare()
            t0 = time.perf_counter()
            rc = se_c.estimate()
            msc = (time.perf_counter() - t0) * 1000.0
            per_m["DropACCurr"].append({"conv": bool(rc.converged), "iters": int(rc.iterations), "ms": msc, "cond": cond_cache["Proposed"], **extract_errors(se_c, rc.x, hc)})

            # 4 conventional baselines
            for m_lbl, m_code in (("StdGN_WLS", "std_gn"), ("SqCurr_I2_WLS", "sq_curr"), ("StdLM_WLS", "std_lm"), ("Huber_IRLS", "huber_irls")):
                se_b = HybridStateEstimator(str(ep), str(m_full), parameters=SE_PARAMS_BASE, flat_start=True)
                se_b.prepare()
                cb, itb, xb, msb = solve_baseline(se_b, m_code)
                per_m[m_lbl].append({"conv": cb, "iters": itb, "ms": msb, "cond": cond_cache["Proposed"], **extract_errors(se_b, xb, hc)})

        results[sc_key] = {}
        print(f"  --- {sc_key} ---")
        for m in methods:
            recs = per_m[m]
            agg = {
                "conv_pct": float(100.0 * np.mean([r["conv"] for r in recs])),
                "avg_iter": float(np.mean([r["iters"] for r in recs])),
                "med_ms": float(np.median([r["ms"] for r in recs])),
                "v_ac_rmse": float(np.mean([r["v_ac_rmse"] for r in recs])),
                "ang_rmse_deg": float(np.mean([r["ang_rmse_deg"] for r in recs])),
                "v_dc_rmse": float(np.mean([r["v_dc_rmse"] for r in recs])),
                "i_br_rmse": float(np.mean([r["i_br_rmse"] for r in recs])),
                "i_sw_rmse": float(np.mean([r["i_sw_rmse"] for r in recs])),
                "cond_g": float(np.median([r["cond"] for r in recs])),
            }
            results[sc_key][m] = agg
            print(
                f"    {m:<15} Conv={agg['conv_pct']:5.1f}% Iter={agg['avg_iter']:4.1f} "
                f"t={agg['med_ms']:6.2f}ms Vac={agg['v_ac_rmse']:.5f} Ang={agg['ang_rmse_deg']:.4f} "
                f"Ibr={agg['i_br_rmse']:.5f} Isw={agg['i_sw_rmse']:.5f}"
            )
    return results


def run_exp3_24h_profile(tmp: Path) -> list[dict]:
    """Exp3: MG-52 24 小时昼夜光储运行曲线测试（含夜间休眠零流、清晨爬坡、午间光伏倒送与晚高峰）。"""
    print("\n[Exp3] MG-52 24-Hour Diurnal PV-Storage Operation Profile...")
    # 典型 24h 光伏出力系数、负荷系数、辅助变流器出力系数
    pv_prof = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.02,
        0.15, 0.42, 0.72, 0.95, 1.15, 1.30,
        1.35, 1.28, 1.10, 0.85, 0.50, 0.18,
        0.02, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    ld_prof = [
        0.35, 0.30, 0.28, 0.28, 0.32, 0.45,
        0.65, 0.82, 0.95, 1.02, 1.05, 1.00,
        0.96, 0.98, 1.02, 1.06, 1.12, 1.22,
        1.30, 1.25, 1.10, 0.85, 0.55, 0.40,
    ]
    # 夜间 00:00~05:00 及 22:00~23:00 辅助变流器与备用馈线处于极轻载/休眠待机状态
    out = []
    for hr in range(24):
        is_night_standby = (hr <= 5 or hr >= 22)
        e_txt, _ = build_scalable_acdc_microgrid_e(
            n_zones=2,
            light_standby=is_night_standby,
            pv_scale=pv_prof[hr],
            load_scale=ld_prof[hr],
            vsc_aux_scale=(0.005 if is_night_standby else (0.15 + 0.85 * pv_prof[hr])),
        )
        ep = tmp / f"h{hr:02d}.e"
        ep.write_text(e_txt, encoding="utf-8")
        hc = solve_truth(ep, zero_th=5e-4)
        sc_code = "S2_cone" if is_night_standby else "S1_std"
        mp = write_meas(tmp / f"h{hr:02d}.meas", generate_meas_rows(hc, np.random.default_rng(5000 + hr), scenario=sc_code))

        # Proposed
        se_p = HybridStateEstimator(str(ep), str(mp), parameters=SE_PARAMS_BASE, flat_start=True)
        se_p.prepare()
        t0 = time.perf_counter()
        rp = se_p.estimate()
        msp = (time.perf_counter() - t0) * 1000.0
        ep_err = extract_errors(se_p, rp.x, hc)

        # StdGN, SqCurr, StdLM
        se_b = HybridStateEstimator(str(ep), str(mp), parameters=SE_PARAMS_BASE, flat_start=True)
        se_b.prepare()
        c_gn, it_gn, x_gn, ms_gn = solve_baseline(se_b, "std_gn")
        err_gn = extract_errors(se_b, x_gn, hc)
        c_sq, it_sq, x_sq, ms_sq = solve_baseline(se_b, "sq_curr")
        c_lm, it_lm, x_lm, ms_lm = solve_baseline(se_b, "std_lm")

        # DropACCurr
        mp_noc = write_meas(tmp / f"h{hr:02d}_noc.meas", generate_meas_rows(hc, np.random.default_rng(5000 + hr), scenario=sc_code, include_ac_curr=False))
        se_nc = HybridStateEstimator(str(ep), str(mp_noc), parameters=SE_PARAMS_BASE, flat_start=True)
        se_nc.prepare()
        r_nc = se_nc.estimate()
        err_nc = extract_errors(se_nc, r_nc.x, hc)

        out.append({
            "hour": hr,
            "pv_scale": pv_prof[hr],
            "load_scale": ld_prof[hr],
            "night_standby": is_night_standby,
            "proposed": {"conv": bool(rp.converged), "iters": int(rp.iterations), "ms": msp, **ep_err},
            "std_gn": {"conv": c_gn, "iters": it_gn, "ms": ms_gn, **err_gn},
            "sq_curr": {"conv": c_sq, "iters": it_sq, "ms": ms_sq},
            "std_lm": {"conv": c_lm, "iters": it_lm, "ms": ms_lm},
            "drop_ac_curr": {"conv": bool(r_nc.converged), **err_nc},
        })
    conv_p = sum(1 for r in out if r["proposed"]["conv"])
    conv_gn = sum(1 for r in out if r["std_gn"]["conv"])
    conv_sq = sum(1 for r in out if r["sq_curr"]["conv"])
    conv_lm = sum(1 for r in out if r["std_lm"]["conv"])
    print(f"  24h Convergence: Proposed={conv_p}/24, StdGN={conv_gn}/24, SqCurr={conv_sq}/24, StdLM={conv_lm}/24")
    return out


def run_exp4_mechanisms_and_ablation(tmp: Path) -> dict:
    """Exp4: 四大专项机理与模块消融实证：
    (A) 零阻抗双母联闭环无直测保秩消融；
    (B) 小容量微电网（2 / 5 / 10 MVA）偶对称镜像伪根逃逸对比（无逃逸 vs 旧大网绝对判据 vs 新无量纲相对判据）；
    (C) 轻载零流负残差压力扫描（关闭曲率列 vs 开启门控秩-1 PSD 曲率列）；
    (D) 开关功率粗差 + 交流电流量测粗差 + 非法负值交流电流预过滤 BDR 验证。
    """
    print("\n[Exp4] Mechanism Ablation & Stress Tests...")
    out = {}

    # (A) 零阻抗双母联闭环保秩
    e_zloop = """<Model>
@ p_base u_unit p_unit i_unit
# 10.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 b1 10.0 10.0 0.0 1 1
# 2 b2 10.0 10.0 0.0 1 1
# 3 b3 10.0 10.0 0.0 1 1
# 4 b4 10.0 10.0 0.0 1 1
</ACNode>
<ACBreak>
@ idx name i_node j_node closed_status run_stat
# 1 bk_tie1 1 2 1 1
# 2 bk_tie2 1 2 1 1
# 3 bk_f1 2 3 1 1
</ACBreak>
<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 ln_3_4 3 4 0.03 0.025 0.002 1 5.0
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 0.0 0.0 10.2 1.0 -10.0 15.0 -10.0 10.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld4 4 2.0 1.0 0.0 0.0 0.8 1.0 0.0 0.0 1
</ACLoad>
"""
    ep_z = tmp / "zloop.e"
    ep_z.write_text(e_zloop, encoding="utf-8")
    ppc_z = build_ac_ppc_from_e_file(str(ep_z))
    lf_z = ACPowerFlowCalc(ppc_z, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_z.prepare(); assert lf_z.run(result_mode="array") == 0
    rz = lf_z.result
    ib_z = 10.0 / (math.sqrt(3.0) * 10.0)
    m_z = write_meas(tmp / "zloop.meas", [
        f"# 1 m1 ACNode b1 V 400.0 1 {rz['bus'][0, AC_BUS['voltage']]*10:.10g} 0",
        f"# 2 m2 ACNode b4 V 400.0 1 {rz['bus'][3, AC_BUS['voltage']]*10:.10g} 0",
        f"# 3 m3 ACBranch ln_3_4 P_FROM 100.0 1 {rz['branch'][0, AC_BR['i_p']]*10:.10g} 0",
        f"# 4 m4 ACBranch ln_3_4 Q_FROM 100.0 1 {rz['branch'][0, AC_BR['i_q']]*10:.10g} 0",
        f"# 5 m5 ACBranch ln_3_4 I_FROM 200.0 1 {rz['branch'][0, AC_BR['i_c']]*ib_z:.10g} 0",
        f"# 6 m6 ACLoad ld4 P_LOAD 100.0 1 {rz['load'][0, AC_LD['p']]*10:.10g} 0",
        f"# 7 m7 ACLoad ld4 Q_LOAD 100.0 1 {rz['load'][0, AC_LD['q']]*10:.10g} 0",
        f"# 8 m8 ACBreak bk_f1 P_FROM 150.0 1 {rz['break'][2, AC_BK['p']]*10:.10g} 0",
        f"# 9 m9 ACBreak bk_f1 Q_FROM 150.0 1 {rz['break'][2, AC_BK['q']]*10:.10g} 0",
    ])
    se_zl = ACStateEstimator(str(ep_z), str(m_z), parameters=SE_PARAMS_BASE, flat_start=True)
    se_zl.prepare()
    Hw = se_zl.jacobian_sparse(se_zl.initial_state(flat=True)).toarray()
    ww = np.asarray(se_zl.active_measurement_table.weight, dtype=np.float64)
    sv_with = np.linalg.svd(np.sqrt(ww)[:, None] * Hw, compute_uv=False)
    keep_real = ww > 1.0
    sv_no = np.linalg.svd(np.sqrt(ww[keep_real])[:, None] * Hw[keep_real], compute_uv=False)
    res_zl = se_zl.estimate()
    out["zero_loop_rank"] = {
        "n_state": int(se_zl.n_state),
        "without_guard_rank": int(np.sum(sv_no > 1e-8 * sv_no[0])),
        "without_guard_smin": float(sv_no[-1]),
        "without_guard_cond": float(sv_no[0] / max(sv_no[-1], 1e-30)),
        "with_guard_rank": int(np.sum(sv_with > 1e-8 * sv_with[0])),
        "with_guard_smin": float(sv_with[-1]),
        "with_guard_cond": float(sv_with[0] / max(sv_with[-1], 1e-30)),
        "with_guard_iters": int(res_zl.iterations),
    }

    # (B) 小容量微电网偶对称镜像伪根逃逸对比（跨标幺无功等级：0.20, 0.35, 0.50, 0.85 p.u.）
    mirror_cases = []
    for q_ld3_mw, r_ln, x_ln, w_q_case, tag in (
        (2.0, 0.025, 0.14, 120.0, "Q=0.20pu (Small MG)"),
        (3.5, 0.018, 0.10, 60.0, "Q=0.35pu (Medium MG)"),
        (5.0, 0.015, 0.08, 25.0, "Q=0.50pu (Heavy MG)"),
        (8.5, 0.010, 0.05, 25.0, "Q=0.85pu (Large Grid)"),
    ):
        e_m = f"""<Model>
@ p_base u_unit p_unit i_unit
# 10.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 b1 10.0 10.0 0.0 1 1
# 2 b2 10.0 10.0 0.0 1 1
# 3 b3 10.0 10.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 ln12 1 2 {r_ln} {x_ln} 0.0 1 5.0
# 2 ln23 2 3 {r_ln} {x_ln} 0.0 1 5.0
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 0.0 0.0 10.2 1.0 -10.0 20.0 -10.0 20.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld2 2 0.3 1.0 0.0 0.0 {q_ld3_mw*0.6:.4f} 1.0 0.0 0.0 1
# 2 ld3 3 0.3 1.0 0.0 0.0 {q_ld3_mw:.4f} 1.0 0.0 0.0 1
</ACLoad>
"""
        ep_m = tmp / f"mir_{int(q_ld3_mw*10)}.e"
        ep_m.write_text(e_m, encoding="utf-8")
        ppc_m = build_ac_ppc_from_e_file(str(ep_m))
        lf_m = ACPowerFlowCalc(ppc_m, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
        lf_m.prepare(); assert lf_m.run(result_mode="array") == 0
        rm = lf_m.result
        bm, brm, ldm = rm["bus"], rm["branch"], rm["load"]
        ibm = 10.0 / (math.sqrt(3.0) * 10.0)
        mp_m = write_meas(tmp / f"mir_{int(q_ld3_mw*10)}.meas", [
            f"# 1 m1 ACNode b1 V 500.0 1 {bm[0, AC_BUS['voltage']]*10:.10g} 0",
            f"# 2 m2 ACBranch ln12 I_FROM 10000.0 1 {brm[0, AC_BR['i_c']]*ibm:.10g} 0",
            f"# 3 m3 ACBranch ln23 I_FROM 10000.0 1 {brm[1, AC_BR['i_c']]*ibm:.10g} 0",
            f"# 4 m4 ACBranch ln12 P_FROM 100.0 1 {brm[0, AC_BR['i_p']]*10:.10g} 0",
            f"# 5 m5 ACBranch ln23 P_FROM 100.0 1 {brm[1, AC_BR['i_p']]*10:.10g} 0",
            f"# 6 m6 ACBranch ln12 Q_FROM {w_q_case} 1 {brm[0, AC_BR['i_q']]*10:.10g} 0",
            f"# 7 m7 ACBranch ln23 Q_FROM {w_q_case} 1 {brm[1, AC_BR['i_q']]*10:.10g} 0",
            f"# 8 m8 ACLoad ld2 P_LOAD 50.0 1 {ldm[0, AC_LD['p']]*10:.10g} 0",
            f"# 9 m9 ACLoad ld3 P_LOAD 50.0 1 {ldm[1, AC_LD['p']]*10:.10g} 0",
            f"# 10 m10 ACLoad ld2 Q_LOAD {w_q_case} 1 {ldm[0, AC_LD['q']]*10:.10g} 0",
            f"# 11 m11 ACLoad ld3 Q_LOAD {w_q_case} 1 {ldm[1, AC_LD['q']]*10:.10g} 0",
        ])
        se_m = ACStateEstimator(str(ep_m), str(mp_m), parameters=SE_PARAMS_BASE, flat_start=True)
        se_m.prepare()
        x0_m = se_m.initial_state(flat=True).copy()
        x0_m[se_m.n_angle : se_m.n_angle + 3] = np.array([1.02, 1.15, 1.28])
        r_no = se_m.estimate(x0=x0_m)
        v_true = bm[:, AC_BUS["voltage"]]
        _, v_no = se_m._unpack_state(r_no.x)
        rmse_no = float(np.sqrt(np.mean((v_no - v_true) ** 2)))

        tbl_m = se_m.active_measurement_table
        # 检验旧大网绝对乘积判据 (z_Q*z_est_Q < -0.5 且 obj > 10) 是否会漏触发
        ze_no = np.asarray(r_no.z_est, dtype=np.float64)
        z_m = np.asarray(tbl_m.value, dtype=np.float64)
        w_m = np.asarray(tbl_m.weight, dtype=np.float64)
        res_m = np.asarray(r_no.residual, dtype=np.float64)
        mt_m = np.asarray(tbl_m.meas_type_code, dtype=np.int16)
        from model.meas_type import MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_LOAD
        qm = np.isin(mt_m, (MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_LOAD))
        old_hits = int(np.count_nonzero(qm & ((z_m * ze_no) < -0.5) & ((np.abs(res_m) * np.sqrt(w_m)) > 3.0)))
        old_triggered = (old_hits >= 2 and float(r_no.objective) > 10.0)

        # 本文新版无量纲相对反号判据
        r_new, _, esc_new = try_current_magnitude_homotopy_escape(
            r_no,
            x0_m.copy(),
            meas_type_codes=tbl_m.meas_type_code,
            base_weights=tbl_m.weight,
            base_z=tbl_m.value,
            threshold=3.0,
            estimate_with_weights_fn=lambda xs, ws, cap: se_m.estimate(x0=xs, _weight_override=ws, _max_iter_cap=cap),
        )
        _, v_new = se_m._unpack_state(r_new.x)
        rmse_new = float(np.sqrt(np.mean((v_new - v_true) ** 2)))
        mirror_cases.append({
            "tag": tag,
            "q_pu": q_ld3_mw / 10.0,
            "v_true_end": float(v_true[2]),
            "v_no_hom_end": float(v_no[2]),
            "rmse_no_hom": rmse_no,
            "obj_no_hom": float(r_no.objective),
            "old_abs_rule_triggered": bool(old_triggered),
            "new_dimless_escaped": bool(esc_new),
            "rmse_new_hom": rmse_new,
            "obj_new_hom": float(r_new.objective),
        })
    out["mirror_homotopy_comparison"] = mirror_cases

    # (C) 轻载负残差锥尖压力扫描（不同轻载系数：0.0, 0.05, 0.10, 0.20, 0.40, 0.70）
    cone_sweep = []
    e_c_txt, _ = build_scalable_acdc_microgrid_e(n_zones=1, light_standby=True)
    ep_c = tmp / "cone_sweep.e"
    ep_c.write_text(e_c_txt, encoding="utf-8")
    hc_c = solve_truth(ep_c, zero_th=5e-4)
    for fac in (0.0, 0.05, 0.10, 0.20, 0.40, 0.70):
        mp_c = write_meas(
            tmp / f"cone_{int(fac*100)}.meas",
            generate_meas_rows(hc_c, np.random.default_rng(8800), scenario="S2_cone", cone_neg_factor=fac),
        )
        se_cp = HybridStateEstimator(str(ep_c), str(mp_c), parameters=SE_PARAMS_BASE, flat_start=True)
        se_cp.prepare()
        t0 = time.perf_counter()
        rcp = se_cp.estimate()
        mscp = (time.perf_counter() - t0) * 1000.0

        se_cb = HybridStateEstimator(str(ep_c), str(mp_c), parameters=SE_PARAMS_BASE, flat_start=True)
        se_cb.prepare()
        c_gn, it_gn, _, ms_gn = solve_baseline(se_cb, "std_gn")
        c_lm, it_lm, _, ms_lm = solve_baseline(se_cb, "std_lm")
        c_sq, it_sq, _, ms_sq = solve_baseline(se_cb, "sq_curr")
        cone_sweep.append({
            "z_over_itrue": fac,
            "proposed_conv": bool(rcp.converged),
            "proposed_iters": int(rcp.iterations),
            "proposed_ms": mscp,
            "std_gn_conv": c_gn,
            "std_gn_iters": it_gn,
            "std_lm_conv": c_lm,
            "std_lm_iters": it_lm,
            "sq_curr_conv": c_sq,
            "sq_curr_iters": it_sq,
        })
    out["cone_tip_sweep"] = cone_sweep

    # (D) 开关粗差 + 交流电流量测粗差 + 非法负值交流电流预过滤（BDR）
    e_bdr_txt, _ = build_scalable_acdc_microgrid_e(n_zones=1, light_standby=False)
    ep_bdr = tmp / "bdr_mg26.e"
    ep_bdr.write_text(e_bdr_txt, encoding="utf-8")
    hc_bdr = solve_truth(ep_bdr, zero_th=5e-4)
    mp_bdr = write_meas(
        tmp / "bdr_mg26.meas",
        generate_meas_rows(hc_bdr, np.random.default_rng(9901), scenario="S1_std", inject_bad_data=True),
    )
    params_bdr = SE_PARAMS_BASE.with_overrides(max_remove=10, bad_threshold=3.5)
    se_bdr = HybridStateEstimator(str(ep_bdr), str(mp_bdr), parameters=params_bdr, flat_start=True)
    se_bdr.prepare()
    t0 = time.perf_counter()
    res_bdr, bad_items = se_bdr.estimate_with_bad_data_removal()
    ms_bdr = (time.perf_counter() - t0) * 1000.0
    err_bdr = extract_errors(se_bdr, res_bdr.x, hc_bdr)
    prefilter_ac = [str(r) for r in getattr(se_bdr._ac_sub_estimator, "_prefilter_reasons", ()) if r]
    # 对照不剔除不良数据（max_remove=0）
    se_nobdr = HybridStateEstimator(str(ep_bdr), str(mp_bdr), parameters=SE_PARAMS_BASE, flat_start=True)
    se_nobdr.prepare()
    res_nobdr = se_nobdr.estimate()
    err_nobdr = extract_errors(se_nobdr, res_nobdr.x, hc_bdr)

    out["bad_data_test"] = {
        "prefilter_neg_current_intercepted": len(prefilter_ac),
        "bdr_removed_count": len(bad_items),
        "bdr_removed_devices": [
            f"{getattr(getattr(b, 'measurement', b), 'device_name', '')}:{getattr(getattr(b, 'measurement', b), 'meas_type', '')}"
            for b in bad_items
        ],
        "bdr_converged": bool(res_bdr.converged),
        "bdr_ms": ms_bdr,
        "bdr_errors": err_bdr,
        "no_bdr_errors": err_nobdr,
    }
    print(f"  Zero-loop rank: {out['zero_loop_rank']['without_guard_rank']}/{se_zl.n_state} -> {out['zero_loop_rank']['with_guard_rank']}/{se_zl.n_state}")
    print(f"  Mirror homotopy (new vs old): {[(c['tag'], c['old_abs_rule_triggered'], c['new_dimless_escaped']) for c in mirror_cases]}")
    print(f"  BDR test: prefilter={len(prefilter_ac)}, removed={len(bad_items)}, Vac_RMSE {err_nobdr['v_ac_rmse']:.5f} -> {err_bdr['v_ac_rmse']:.5f}")
    return out


def main():
    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        data = {
            "exp1_scalability": run_exp1_scalability(tmp),
            "exp2_mc_benchmark": run_exp2_mc_benchmark(tmp, n_trials=20),
            "exp3_24h_profile": run_exp3_24h_profile(tmp),
            "exp4_mechanisms": run_exp4_mechanisms_and_ablation(tmp),
        }
    out_path = DATA_DIR / "mg_experiment_data.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] All experiments completed in {time.perf_counter() - t_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
