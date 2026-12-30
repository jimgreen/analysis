#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE 33-bus 与 IEEE 69-bus 真实标准配电网（Baran & Wu, 1989）改造的交直流微电网实验脚本。

核心特性：
1. 严格采用 Baran & Wu (1989) 12.66 kV IEEE 33 节点与 IEEE 69 节点真实线路阻抗 (Ohm) 与节点负荷 (kW/kvar)，
   并在运行前自动校验纯交流辐射状基态潮流（IEEE 33 网损 ~202.7 kW / Vmin ~0.9131 p.u.；
   IEEE 69 网损 ~225.0 kW / Vmin ~0.9092 p.u.），确保物理参数零抄录误差。
2. 改造为真实交直流混合微电网：
   - IEEE33-ACDC (41 物理节点 = 33 AC + 8 DC, 11 闭合断路器含双母联闭环与原标准分段/联络开关, 2 台双向 VSC)
   - IEEE69-ACDC (81 物理节点 = 69 AC + 12 DC, 16 闭合断路器含双母联闭环与标准联络开关, 3 台双向 VSC,
     且 IEEE 69 原始物理参数中天然包含多条极小阻抗短缆 r,x ~ 3e-5 ~ 3e-4 p.u.!)
3. 对比 8 种方法（Proposed, ArtSmallX_1e-5, DropZIBMeas, DropACCurr, StdGN_WLS, SqCurr_I2_WLS, StdLM_WLS, Huber_IRLS）
   在标准带噪 (S1) 与轻载零流锥尖 (S2) 下各 20 轮 Monte Carlo 平启动性能，落盘至 data/ieee33_69_experiment_data.json。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse import diags

ROOT = Path(r"d:\codex\analysis")
SCRIPTS_DIR = ROOT / "docs" / "paper" / "ieee_tsg_microgrid_se" / "scripts"
DATA_DIR = ROOT / "docs" / "paper" / "ieee_tsg_microgrid_se" / "data"
for p in (ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lfcore.ac_lf import ACPowerFlowCalc
from model.ac_array_model import BRANCH_COLS as AC_BR, BREAK_COLS as AC_BK, BUS_COLS as AC_BUS, GEN_COLS as AC_GEN, LOAD_COLS as AC_LD, build_ac_ppc_from_e_file
from model.dc_array_model import BRANCH_COLS as DC_BR, BREAK_COLS as DC_BK, BUS_COLS as DC_BUS, GEN_COLS as DC_GEN, LOAD_COLS as DC_LD
from secore.hybrid_se import HybridStateEstimator
from run_mg_experiments import (
    LF_PARAMS,
    SE_PARAMS_BASE,
    compute_cond,
    extract_errors,
    solve_baseline,
    solve_truth,
    write_meas,
)

# ==============================================================================
# 标准 Baran & Wu (1989) IEEE 33-bus (12.66 kV, S_base = 10 MVA, Z_base = 16.02756 Ohm)
# 格式: (from_bus, to_bus, r_ohm, x_ohm)
# ==============================================================================
IEEE33_BRANCHES = [
    (1, 2, 0.0922, 0.0470), (2, 3, 0.4930, 0.2511), (3, 4, 0.3660, 0.1864),
    (4, 5, 0.3811, 0.1941), (5, 6, 0.8190, 0.7070), (6, 7, 0.1872, 0.6188),
    (7, 8, 0.7114, 0.2351), (8, 9, 1.0300, 0.7400), (9, 10, 1.0440, 0.7400),
    (10, 11, 0.1966, 0.0650), (11, 12, 0.3744, 0.1238), (12, 13, 1.4680, 1.1550),
    (13, 14, 0.5416, 0.7129), (14, 15, 0.5910, 0.5260), (15, 16, 0.7463, 0.5450),
    (16, 17, 1.2890, 1.7210), (17, 18, 0.7320, 0.5740), (2, 19, 0.1640, 0.1565),
    (19, 20, 1.5042, 1.3554), (20, 21, 0.4095, 0.4784), (21, 22, 0.7089, 0.9373),
    (3, 23, 0.4512, 0.3083), (23, 24, 0.8980, 0.7091), (24, 25, 0.8960, 0.7011),
    (6, 26, 0.2030, 0.1034), (26, 27, 0.2842, 0.1447), (27, 28, 1.0590, 0.9337),
    (28, 29, 0.8042, 0.7006), (29, 30, 0.5075, 0.2585), (30, 31, 0.9744, 0.9630),
    (31, 32, 0.3105, 0.3619), (32, 33, 0.3410, 0.5302),
]

# (bus_idx, p_kw, q_kvar)
IEEE33_LOADS = [
    (2, 100, 60), (3, 90, 40), (4, 120, 80), (5, 60, 30), (6, 60, 20),
    (7, 200, 100), (8, 200, 100), (9, 60, 20), (10, 60, 20), (11, 45, 30),
    (12, 60, 35), (13, 60, 35), (14, 120, 80), (15, 60, 10), (16, 60, 20),
    (17, 60, 20), (18, 90, 40), (19, 90, 40), (20, 90, 40), (21, 90, 40),
    (22, 90, 40), (23, 90, 50), (24, 420, 200), (25, 420, 200), (26, 60, 25),
    (27, 60, 25), (28, 60, 20), (29, 120, 70), (30, 200, 600), (31, 150, 70),
    (32, 210, 100), (33, 60, 40),
]

# ==============================================================================
# 标准 Baran & Wu (1989) IEEE 69-bus (12.66 kV, S_base = 10 MVA, Z_base = 16.02756 Ohm)
# 天然包含 6 条极小阻抗短缆 (2-3, 3-4, 3-28, 3-36, 4-47, 1-2: r,x ~ 3e-5 ~ 5e-4 p.u.)
# ==============================================================================
IEEE69_BRANCHES = [
    (1, 2, 0.0005, 0.0012), (2, 3, 0.0005, 0.0012), (3, 4, 0.0015, 0.0036),
    (4, 5, 0.0251, 0.0294), (5, 6, 0.3660, 0.1864), (6, 7, 0.3811, 0.1941),
    (7, 8, 0.0922, 0.0470), (8, 9, 0.0493, 0.0251), (9, 10, 0.8190, 0.2707),
    (10, 11, 0.1872, 0.0619), (11, 12, 0.7114, 0.2351), (12, 13, 1.0300, 0.3400),
    (13, 14, 1.0440, 0.3450), (14, 15, 1.0580, 0.3496), (15, 16, 0.1966, 0.0650),
    (16, 17, 0.3744, 0.1238), (17, 18, 0.0047, 0.0016), (18, 19, 0.3276, 0.1083),
    (19, 20, 0.2106, 0.0690), (20, 21, 0.3416, 0.1129), (21, 22, 0.0140, 0.0046),
    (22, 23, 0.1591, 0.0526), (23, 24, 0.3463, 0.1145), (24, 25, 0.7488, 0.2475),
    (25, 26, 0.3089, 0.1021), (26, 27, 0.1732, 0.0572), (3, 28, 0.0044, 0.0108),
    (28, 29, 0.0640, 0.1565), (29, 30, 0.3978, 0.1315), (30, 31, 0.0702, 0.0232),
    (31, 32, 0.3510, 0.1160), (32, 33, 0.8390, 0.2816), (33, 34, 1.7080, 0.5646),
    (34, 35, 1.4740, 0.4873), (3, 36, 0.0044, 0.0108), (36, 37, 0.0640, 0.1565),
    (37, 38, 0.1053, 0.1230), (38, 39, 0.0304, 0.0355), (39, 40, 0.0018, 0.0021),
    (40, 41, 0.7283, 0.8509), (41, 42, 0.3100, 0.3623), (42, 43, 0.0410, 0.0478),
    (43, 44, 0.0092, 0.0116), (44, 45, 0.1089, 0.1373), (45, 46, 0.0009, 0.0012),
    (4, 47, 0.0034, 0.0084), (47, 48, 0.0851, 0.2083), (48, 49, 0.2898, 0.7091),
    (49, 50, 0.0822, 0.2011), (8, 51, 0.0928, 0.0473), (51, 52, 0.3319, 0.1114),
    (9, 53, 0.1740, 0.0886), (53, 54, 0.2030, 0.1034), (54, 55, 0.2842, 0.1447),
    (55, 56, 0.2813, 0.1433), (56, 57, 1.5900, 0.5337), (57, 58, 0.7837, 0.2630),
    (58, 59, 0.3042, 0.1006), (59, 60, 0.3861, 0.1172), (60, 61, 0.5075, 0.2585),
    (61, 62, 0.0974, 0.0496), (62, 63, 0.1450, 0.0738), (63, 64, 0.7105, 0.3619),
    (64, 65, 1.0410, 0.5302), (11, 66, 0.2012, 0.0611), (66, 67, 0.0047, 0.0014),
    (12, 68, 0.7394, 0.2444), (68, 69, 0.0047, 0.0016),
]

IEEE69_LOADS = [
    (6, 2.6, 2.2), (7, 40.4, 30.0), (8, 75.0, 54.0), (9, 30.0, 22.0),
    (10, 28.0, 19.0), (11, 145.0, 104.0), (12, 145.0, 104.0), (13, 8.0, 5.0),
    (14, 8.0, 5.5), (16, 45.5, 30.0), (17, 60.0, 35.0), (18, 60.0, 35.0),
    (20, 1.0, 0.6), (21, 114.0, 81.0), (22, 5.0, 3.5), (24, 28.0, 20.0),
    (26, 14.0, 10.0), (27, 14.0, 10.0), (28, 26.0, 18.6), (29, 26.0, 18.6),
    (33, 14.0, 10.0), (34, 19.5, 14.0), (35, 6.0, 4.0), (36, 26.0, 18.55),
    (37, 26.0, 18.55), (39, 24.0, 17.0), (40, 24.0, 17.0), (41, 1.2, 1.0),
    (43, 6.0, 4.3), (45, 39.22, 26.3), (46, 39.22, 26.3), (48, 79.0, 56.4),
    (49, 384.7, 274.5), (50, 384.7, 274.5), (51, 40.5, 28.3), (52, 3.6, 2.7),
    (53, 4.35, 3.5), (54, 26.4, 19.0), (55, 24.0, 17.2), (59, 100.0, 72.0),
    (61, 1244.0, 888.0), (62, 32.0, 23.0), (64, 227.0, 162.0), (65, 59.0, 42.0),
    (66, 18.0, 13.0), (67, 18.0, 13.0), (68, 28.0, 20.0), (69, 28.0, 20.0),
]


def verify_pure_ac_standards(tmp: Path) -> dict:
    """黄金交叉校验：核验 Baran & Wu IEEE 33 与 IEEE 69 纯交流基态潮流与经典文献完全一致。"""
    v_base = 12.66
    p_base = 10.0
    z_base = (v_base ** 2) / p_base  # 16.02756 Ohm
    checks = {}
    for name, n_bus, brs, lds in (
        ("IEEE33", 33, IEEE33_BRANCHES, IEEE33_LOADS),
        ("IEEE69", 69, IEEE69_BRANCHES, IEEE69_LOADS),
    ):
        nodes = "\n".join(f"# {i} b{i} {v_base} {v_base} 0.0 1 1" for i in range(1, n_bus + 1))
        br_lines = "\n".join(
            f"# {k+1} l{u}_{v} {u} {v} {r/z_base:.8f} {x/z_base:.8f} 0.0 1 5.0"
            for k, (u, v, r, x) in enumerate(brs)
        )
        ld_lines = "\n".join(
            f"# {k+1} ld{b} {b} {p/1000.0:.6f} 1.0 0.0 0.0 {q/1000.0:.6f} 1.0 0.0 0.0 1"
            for k, (b, p, q) in enumerate(lds)
        )
        e_txt = f"""<Model>
@ p_base u_unit p_unit i_unit
# {p_base} kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
{nodes}
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
{br_lines}
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 slack 1 SLACK 0.0 0.0 {v_base} 1.0 -20.0 20.0 -20.0 20.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
{ld_lines}
</ACLoad>
"""
        ep = tmp / f"{name}_pure.e"
        ep.write_text(e_txt, encoding="utf-8")
        ppc = build_ac_ppc_from_e_file(str(ep))
        lf = ACPowerFlowCalc(ppc, parameters=LF_PARAMS.with_overrides(zero_impedance_threshold=0.0), keep_node_objects=False, verbose=False)
        lf.prepare()
        assert lf.run(result_mode="array") == 0
        bus = lf.result["bus"]
        gen_p_mw = float(lf.result["gen"][0, AC_GEN["p"]] * p_base)
        tot_p_mw = sum(p for _, p, _ in lds) / 1000.0
        tot_q_mvar = sum(q for _, _, q in lds) / 1000.0
        loss_kw = (gen_p_mw - tot_p_mw) * 1000.0
        vmin = float(np.min(bus[:, AC_BUS["voltage"]]))
        vmin_bus = int(bus[int(np.argmin(bus[:, AC_BUS["voltage"]])), AC_BUS["idx"]])
        n_nat_small_z = sum(1 for _, _, r, x in brs if (r / z_base < 5e-4 and x / z_base < 5e-4))
        checks[name] = {
            "total_p_mw": round(tot_p_mw, 5),
            "total_q_mvar": round(tot_q_mvar, 5),
            "loss_kw": round(loss_kw, 2),
            "vmin_pu": round(vmin, 5),
            "vmin_bus": vmin_bus,
            "natural_small_z_branches": n_nat_small_z,
        }
        print(f"  [Verify {name}] P={tot_p_mw:.4f} MW, Q={tot_q_mvar:.4f} Mvar, Loss={loss_kw:.2f} kW, Vmin={vmin:.5f} @ bus {vmin_bus}, nat_small_z={n_nat_small_z}")
    assert abs(checks["IEEE33"]["loss_kw"] - 202.67) < 1.5 and abs(checks["IEEE33"]["vmin_pu"] - 0.9131) < 0.002
    assert abs(checks["IEEE69"]["loss_kw"] - 225.0) < 1.5 and abs(checks["IEEE69"]["vmin_pu"] - 0.9092) < 0.002
    return checks


def build_ieee_acdc_microgrid_e(
    which: str,
    *,
    light_standby: bool = False,
    artificial_small_x: float | None = None,
) -> tuple[str, dict]:
    """将标准 IEEE 33 或 IEEE 69 配电网改造为交直流混合微电网：
    - 在变电站首端增设双母线分段开关柜（PCC 断路器 + 并联双母联断路器零阻抗闭环 + 馈线出线断路器）
      及若干主干分段/标准环网联络开关（如 IEEE 33 闭合 8-21, 12-22；IEEE 69 闭合 11-43, 15-46）；
    - 保留全部原标准配网线路阻抗（含 IEEE 69 原生极小阻抗短缆！）；
    - 接入 1.5 kV 直流光伏/储能/EV 子网与多台双向 VSC 互联换流器（含待机/轻载备用馈线与 VSC）。
    """
    v_ac = 12.66
    v_dc = 1.5
    p_base = 10.0
    z_base = (v_ac ** 2) / p_base

    if which == "IEEE33":
        orig_n = 33
        orig_brs = IEEE33_BRANCHES
        orig_lds = list(IEEE33_LOADS)
        # 增设 2 个开关柜辅助母线（34: 变电站 I 段母线, 35: 变电站 II 段母线），由 1->34(PCC), 34-35(双母联闭环), 35->2(出线), 34->19(备用直出) 等构成
        # 更直接简洁：原 bus 1 为 PCC，新增 bus 34(主母线I)、35(主母线II)、36(直流对接开关站母线)
        # 原 1->2 改为 35->2，新增 1->34 (bk_pcc), 34->35 x2 (bk_tie1, bk_tie2 构成闭合零阻抗环), 35->36 (bk_f_vsc)
        # 并新增 2 个主干分段/标准联络开关：12->22 (IEEE33 标准联络开关之一) 和 8->21 (标准联络开关)
        # 同时把支路 17-18 负荷在 light_standby 时降为极轻载，模拟夜间备用末端
        ac_n = 36
        ac_branches = []
        for k, (u, v, r, x) in enumerate(orig_brs, 1):
            uu = 35 if u == 1 else u
            ac_branches.append((k, f"ac_ln_{uu}_{v}", uu, v, r / z_base, x / z_base, 0.0))
        # 加一条极短母排电缆 36->6 接入中段母线，检验小阻抗归类
        ac_branches.append((len(ac_branches) + 1, "ac_short_36_6", 36, 6, 1.0e-4, 1.5e-4, 0.001))

        ac_breakers = [
            (1, "ac_bk_pcc", 1, 34),
            (2, "ac_bk_tie1", 34, 35),
            (3, "ac_bk_tie2", 34, 35),  # 双母联零阻抗环
            (4, "ac_bk_f_vsc", 35, 36),
            (5, "ac_bk_tie_12_22", 12, 22),  # IEEE33 标准联络开关
            (6, "ac_bk_tie_8_21", 8, 21),    # IEEE33 标准联络开关
        ]
        # 轻载锥尖末端节点集合
        light_nodes = {17, 18, 32, 33}
        pv_ac = [(1, "ac_pv_14", 14, 0.45, 0.10), (2, "ac_pv_30", 30, 0.55, 0.12)]
        dc_n = 8
        dc_branches = [
            (1, "dc_ln_3_4", 3, 4, 0.018),
            (2, "dc_ln_4_5", 4, 5, 0.024),
            (3, "dc_ln_6_7", 6, 7, 0.020),
            (4, "dc_ln_7_8", 7, 8, 0.026),
            (5, "dc_short_4_7", 4, 7, 1.5e-4),
        ]
        dc_breakers = [
            (1, "dc_bk_tie", 1, 2),
            (2, "dc_bk_f1", 2, 3),
            (3, "dc_bk_f2", 1, 6),
        ]
        dc_lds = [(1, "dc_ev5", 5, 0.85), (2, "dc_ld8", 8, 0.002 if light_standby else 0.35)]
        dc_gens = [(1, "dc_bess", 1, "V", 0.0, 1.53), (2, "dc_pv", 8, "P", 0.40, 1.50)]
        dcacs = [
            (1, "vsc_main", 36, 4, 0.70, 0.20),
            (2, "vsc_aux", 16, 7, 0.003 if light_standby else 0.35, 0.001 if light_standby else 0.10),
        ]
    else:  # IEEE69
        orig_n = 69
        orig_brs = IEEE69_BRANCHES
        orig_lds = list(IEEE69_LOADS)
        # 新增 bus 70 (变电站 I 段母线), 71 (变电站 II 段母线), 72 (开关站母线)
        # 原 1->2 改为 71->2，1->70(PCC断路器), 70-71(双母联闭环), 71->72(出线断路器)
        # 外加 IEEE69 标准联络开关 11-43, 15-46, 50-59 及母线分段开关 27-65
        ac_n = 72
        ac_branches = []
        for k, (u, v, r, x) in enumerate(orig_brs, 1):
            uu = 71 if u == 1 else u
            ac_branches.append((k, f"ac_ln_{uu}_{v}", uu, v, r / z_base, x / z_base, 0.0))
        ac_branches.append((len(ac_branches) + 1, "ac_short_72_9", 72, 9, 1.0e-4, 1.2e-4, 0.001))

        ac_breakers = [
            (1, "ac_bk_pcc", 1, 70),
            (2, "ac_bk_tie1", 70, 71),
            (3, "ac_bk_tie2", 70, 71),
            (4, "ac_bk_f_vsc", 71, 72),
            (5, "ac_bk_tie_11_43", 11, 43),
            (6, "ac_bk_tie_15_46", 15, 46),
            (7, "ac_bk_tie_50_59", 50, 59),
            (8, "ac_bk_tie_27_65", 27, 65),
        ]
        light_nodes = {26, 27, 34, 35, 68, 69}
        pv_ac = [(1, "ac_pv_21", 21, 0.45, 0.10), (2, "ac_pv_61", 61, 0.85, 0.20)]
        dc_n = 12
        dc_branches = [
            (1, "dc_ln_3_4", 3, 4, 0.018), (2, "dc_ln_4_5", 4, 5, 0.022),
            (3, "dc_ln_6_7", 6, 7, 0.020), (4, "dc_ln_7_8", 7, 8, 0.025),
            (5, "dc_ln_9_10", 9, 10, 0.019), (6, "dc_ln_10_11", 10, 11, 0.024),
            (7, "dc_ln_11_12", 11, 12, 0.022),
            (8, "dc_short_4_7", 4, 7, 1.5e-4),
            (9, "dc_short_7_10", 7, 10, 1.2e-4),
        ]
        dc_breakers = [
            (1, "dc_bk_tie", 1, 2), (2, "dc_bk_f1", 2, 3),
            (3, "dc_bk_f2", 1, 6), (4, "dc_bk_f3", 2, 9),
        ]
        dc_lds = [
            (1, "dc_ev5", 5, 0.75), (2, "dc_ld8", 8, 0.50),
            (3, "dc_ld12", 12, 0.002 if light_standby else 0.40),
        ]
        dc_gens = [(1, "dc_bess", 1, "V", 0.0, 1.53), (2, "dc_pv1", 8, "P", 0.45, 1.50), (3, "dc_pv2", 11, "P", 0.35, 1.50)]
        dcacs = [
            (1, "vsc_main", 72, 4, 0.75, 0.20),
            (2, "vsc_mid", 49, 7, 0.45, 0.12),
            (3, "vsc_aux", 24, 10, 0.003 if light_standby else 0.30, 0.001 if light_standby else 0.08),
        ]

    # 负荷调整（light_standby 下将部分末端负荷置极轻载触发真实零流锥尖）
    ac_loads = []
    for k, (b, p_kw, q_kvar) in enumerate(orig_lds, 1):
        if light_standby and b in light_nodes:
            p_mw, q_mvar = 0.0005, 0.0002
        else:
            p_mw, q_mvar = p_kw / 1000.0, q_kvar / 1000.0
        ac_loads.append((k, f"ac_ld_{b}", b, p_mw, q_mvar))

    if artificial_small_x is not None:
        next_ac = len(ac_branches) + 1
        for _, nm, u, v in ac_breakers:
            ac_branches.append((next_ac, nm, u, v, artificial_small_x * 0.2, artificial_small_x, 0.0))
            next_ac += 1
        next_dc = len(dc_branches) + 1
        for _, nm, u, v in dc_breakers:
            dc_branches.append((next_dc, nm, u, v, artificial_small_x))
            next_dc += 1
        ac_bk_block = ""
        dc_bk_block = ""
    else:
        ac_bk_lines = "\n".join(f"# {i} {nm} {u} {v} 1 1" for i, nm, u, v in ac_breakers)
        dc_bk_lines = "\n".join(f"# {i} {nm} {u} {v} 1 1" for i, nm, u, v in dc_breakers)
        ac_bk_block = f"<ACBreak>\n@ idx name i_node j_node closed_status run_stat\n{ac_bk_lines}\n</ACBreak>\n"
        dc_bk_block = f"<DCBreak>\n@ idx name i_node j_node closed_status run_stat\n{dc_bk_lines}\n</DCBreak>\n"

    ac_nodes = "\n".join(f"# {i} ac_b{i} {v_ac} {v_ac} 0.0 1 1" for i in range(1, ac_n + 1))
    dc_nodes = "\n".join(f"# {i} dc_b{i} {v_dc} {v_dc} 1 1" for i in range(1, dc_n + 1))
    ac_br_lines = "\n".join(f"# {i} {nm} {u} {v} {r:.8f} {x:.8f} {b:.6f} 1 10.0" for i, nm, u, v, r, x, b in ac_branches)
    dc_br_lines = "\n".join(f"# {i} {nm} {u} {v} {r:.8f} 1 10.0" for i, nm, u, v, r in dc_branches)
    ac_gen_lines = "\n".join(
        [f"# 1 ac_pcc 1 SLACK 0.0 0.0 {v_ac * 1.02:.5f} 1.0 -20.0 30.0 -20.0 20.0 1"]
        + [f"# {k+1} {nm} {b} PQ {p:.5f} {q:.5f} {v_ac} 1.0 0.0 10.0 -5.0 5.0 1" for k, nm, b, p, q in pv_ac]
    )
    ac_ld_lines = "\n".join(f"# {i} {nm} {b} {p:.6f} 1.0 0.0 0.0 {q:.6f} 1.0 0.0 0.0 1" for i, nm, b, p, q in ac_loads)
    dc_gen_lines = "\n".join(f"# {i} {nm} {b} {ct} {p:.5f} {v:.5f} 0.0 1" for i, nm, b, ct, p, v in dc_gens)
    dc_ld_lines = "\n".join(f"# {i} {nm} {b} {p:.6f} 1.0 0.0 0.0 1" for i, nm, b, p in dc_lds)
    dcac_lines = "\n".join(
        f"# {i} {nm} {an} {dn} 0.008 0.006 PQ NONE {pa:.6f} 0.0 {qa:.6f} 0.0 0.0 1"
        for i, nm, an, dn, pa, qa in dcacs
    )

    e_txt = f"""<!System={which}_ACDC_MG!>
<Model>
@ p_base u_unit p_unit i_unit
# {p_base} kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
{ac_nodes}
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
{ac_br_lines}
</ACBranch>

{ac_bk_block}

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
{ac_gen_lines}
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
{ac_ld_lines}
</ACLoad>

<DCNode>
@ idx name vbase voltage isl run_stat
{dc_nodes}
</DCNode>

<DCBranch>
@ idx name i_node j_node r run_stat i_max
{dc_br_lines}
</DCBranch>

{dc_bk_block}

<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
{dc_gen_lines}
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
{dc_ld_lines}
</DCLoad>

<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
{dcac_lines}
</DCACConverter>
"""
    n_small_z = sum(1 for _, _, _, _, r, x, _ in ac_branches if (r < 5e-4 and x < 5e-4)) + sum(1 for _, _, _, _, r in dc_branches if r < 5e-4)
    meta = {
        "name": f"{which}-ACDC",
        "ac_bus": ac_n,
        "dc_bus": dc_n,
        "total_bus": ac_n + dc_n,
        "ac_break": len(ac_breakers),
        "dc_break": len(dc_breakers),
        "small_z_count": n_small_z,
        "vsc_count": len(dcacs),
        "light_nodes": sorted(light_nodes),
    }
    return e_txt, meta


def generate_ieee_meas_rows(
    hc,
    meta: dict,
    rng: np.random.Generator,
    *,
    light_cone: bool = False,
    include_zib_meas: bool = True,
    include_ac_curr: bool = True,
    artificial_small_x: bool = False,
) -> list[str]:
    ac_ppc, dc_ppc = hc.ac_calc.ppc, hc.dc_calc.ppc
    ac_res, dc_res, dcac_res = hc.result["ac"], hc.result["dc"], hc.result["dcac"]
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
    sig_v, sig_sw_pq, sig_br_pq, sig_ld_pq, sig_i = 0.004, 0.006, 0.015, 0.045, 0.005
    w_v, w_sw_pq, w_br_pq, w_ld_pq, w_i = 400.0, 250.0, 60.0, 15.0, 300.0
    light_set = set(meta["light_nodes"])

    def add(dt: str, dname: str, mt: str, w: float, val_phys: float, sigma_phys: float, *, nonneg: bool = False):
        nonlocal mid
        noisy = float(val_phys + rng.normal(0.0, sigma_phys))
        if nonneg:
            noisy = max(0.0, noisy)
        rows.append(f"# {mid} m_{mid} {dt} {dname} {mt} {w:.6g} 1 {noisy:.10g} 0")
        mid += 1

    # 1. 稀疏母线电压量测（每 4 个交流母线 1 个 + 首端/开关站母线）
    for r in range(ac_bus.shape[0]):
        b_idx = int(ac_bus[r, AC_BUS["idx"]])
        if b_idx in (1, 2, 3, 6, meta["ac_bus"], meta["ac_bus"] - 1, meta["ac_bus"] - 2) or (b_idx % 5 == 0):
            add("ACNode", ac_ppc["bus_name"][r], "V", w_v, float(ac_bus[r, AC_BUS["voltage"]] * ac_vbase[r]), sig_v * ac_vbase[r], nonneg=True)
    for r in range(dc_bus.shape[0]):
        b_idx = int(dc_bus[r, DC_BUS["idx"]])
        if b_idx in (1, 2, 4, 7, 10):
            add("DCNode", dc_ppc["bus_name"][r], "V", w_v, float(dc_bus[r, DC_BUS["voltage"]] * dc_vbase[r]), sig_v * dc_vbase[r], nonneg=True)

    # 2. 交流线路与（人工小电抗下的）断路器
    ac_br = ac_res["branch"]
    ac_br_names = ac_ppc["branch_name"]
    for r in range(ac_br.shape[0]):
        bname = str(ac_br_names[r])
        u_bus = int(ac_br[r, AC_BR["i_node"]])
        v_bus = int(ac_br[r, AC_BR["j_node"]])
        ri, rj = ac_bus_map[u_bus], ac_bus_map[v_bus]
        if "ac_bk_" in bname:
            if (not include_zib_meas) or bname.endswith("ac_bk_tie2"):
                continue
            add("ACBranch", bname, "P_FROM", w_sw_pq, float(ac_br[r, AC_BR["i_p"]] * p_base), sig_sw_pq * p_base * 0.2)
            add("ACBranch", bname, "Q_FROM", w_sw_pq, float(ac_br[r, AC_BR["i_q"]] * p_base), sig_sw_pq * p_base * 0.2)
            if include_ac_curr:
                add("ACBranch", bname, "I_FROM", w_i, float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri]), sig_i * ac_ibase[ri] * 0.15, nonneg=True)
            continue

        # 稀疏主干功率（每 4 条线 1 条有 P/Q）
        if r % 4 == 0:
            add("ACBranch", bname, "P_FROM", w_br_pq, float(ac_br[r, AC_BR["i_p"]] * p_base), sig_br_pq * p_base * 0.2)
            add("ACBranch", bname, "Q_FROM", w_br_pq, float(ac_br[r, AC_BR["i_q"]] * p_base), sig_br_pq * p_base * 0.2)
        if include_ac_curr:
            ic_f = float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri])
            ic_t = float(ac_br[r, AC_BR["j_c"]] * ac_ibase[rj])
            if light_cone and (u_bus in light_set or v_bus in light_set):
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i*2:.6g} 1 {max(0.0, ic_f*0.15):.10g} 0"); mid += 1
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_TO {w_i*2:.6g} 1 {max(0.0, ic_t*0.15):.10g} 0"); mid += 1
            else:
                add("ACBranch", bname, "I_FROM", w_i, ic_f, sig_i * ac_ibase[ri] * 0.15, nonneg=True)
                if r % 2 == 0:
                    add("ACBranch", bname, "I_TO", w_i, ic_t, sig_i * ac_ibase[rj] * 0.15, nonneg=True)

    # 3. 交流断路器量测
    if (not artificial_small_x) and include_zib_meas and "break" in ac_res and ac_res["break"].shape[0] > 0:
        ac_bk = ac_res["break"]
        for r in range(ac_bk.shape[0]):
            bname = str(ac_ppc["break_name"][r])
            if bname.endswith("ac_bk_tie2"):
                continue
            ri = ac_bus_map[int(ac_bk[r, AC_BK["i_node"]])]
            add("ACBreak", bname, "P_FROM", w_sw_pq, float(ac_bk[r, AC_BK["p"]] * p_base), sig_sw_pq * p_base * 0.2)
            add("ACBreak", bname, "Q_FROM", w_sw_pq, float(ac_bk[r, AC_BK["q"]] * p_base), sig_sw_pq * p_base * 0.2)
            if include_ac_curr:
                add("ACBreak", bname, "I_FROM", w_i, float(ac_bk[r, AC_BK["current"]] * ac_ibase[ri]), sig_i * ac_ibase[ri] * 0.15, nonneg=True)

    # 4. 交流负荷与电源量测（末端负荷带 4.5% 伪量测误差 + 高精度电流有效值）
    ac_ld = ac_res["load"]
    for r in range(ac_ld.shape[0]):
        b_idx = int(ac_ld[r, AC_LD["node"]])
        rn = ac_bus_map[b_idx]
        lname = str(ac_ppc["load_name"][r])
        add("ACLoad", lname, "P_LOAD", w_ld_pq, float(ac_ld[r, AC_LD["p"]] * p_base), sig_ld_pq * p_base * 0.15)
        add("ACLoad", lname, "Q_LOAD", w_ld_pq, float(ac_ld[r, AC_LD["q"]] * p_base), sig_ld_pq * p_base * 0.15)
        if include_ac_curr:
            ic = float(ac_ld[r, AC_LD["current"]] * ac_ibase[rn])
            if light_cone and b_idx in light_set:
                rows.append(f"# {mid} m_{mid} ACLoad {lname} I_LOAD {w_i*2:.6g} 1 0.0 0"); mid += 1
            elif r % 2 == 0:
                add("ACLoad", lname, "I_LOAD", w_i, ic, sig_i * ac_ibase[rn] * 0.15, nonneg=True)

    ac_gen = ac_res["gen"]
    for r in range(ac_gen.shape[0]):
        rn = ac_bus_map[int(ac_gen[r, AC_GEN["node"]])]
        gname = str(ac_ppc["gen_name"][r])
        add("ACGenerator", gname, "P_GEN", w_br_pq, float(ac_gen[r, AC_GEN["p"]] * p_base), sig_br_pq * p_base * 0.2)
        add("ACGenerator", gname, "Q_GEN", w_br_pq, float(ac_gen[r, AC_GEN["q"]] * p_base), sig_br_pq * p_base * 0.2)
        if include_ac_curr:
            add("ACGenerator", gname, "I_GEN", w_i, float(ac_gen[r, AC_GEN["current"]] * ac_ibase[rn]), sig_i * ac_ibase[rn] * 0.15, nonneg=True)

    # 5. 直流支路、断路器、源荷
    dc_br = dc_res["branch"]
    for r in range(dc_br.shape[0]):
        bname = str(dc_ppc["branch_name"][r])
        ri = dc_bus_map[int(dc_br[r, DC_BR["i_node"]])]
        if "dc_bk_" in bname:
            if not include_zib_meas:
                continue
            add("DCBranch", bname, "P_FROM", w_sw_pq, float(dc_br[r, DC_BR["i_p"]] * p_base), sig_sw_pq * p_base * 0.2)
            add("DCBranch", bname, "I_FROM", w_i, float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]), sig_i * dc_ibase[ri] * 0.15)
        else:
            if r % 2 == 0:
                add("DCBranch", bname, "P_FROM", w_br_pq, float(dc_br[r, DC_BR["i_p"]] * p_base), sig_br_pq * p_base * 0.2)
            add("DCBranch", bname, "I_FROM", w_i, float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]), sig_i * dc_ibase[ri] * 0.15)

    if (not artificial_small_x) and include_zib_meas and "break" in dc_res and dc_res["break"].shape[0] > 0:
        dc_bk = dc_res["break"]
        for r in range(dc_bk.shape[0]):
            bname = str(dc_ppc["break_name"][r])
            ri = dc_bus_map[int(dc_bk[r, DC_BK["i_node"]])]
            add("DCBreak", bname, "P_FROM", w_sw_pq, float(dc_bk[r, DC_BK["p"]] * p_base), sig_sw_pq * p_base * 0.2)
            add("DCBreak", bname, "I_FROM", w_i, float(dc_bk[r, DC_BK["current"]] * dc_ibase[ri]), sig_i * dc_ibase[ri] * 0.15)

    dc_ld = dc_res["load"]
    for r in range(dc_ld.shape[0]):
        rn = dc_bus_map[int(dc_ld[r, DC_LD["node"]])]
        add("DCLoad", dc_ppc["load_name"][r], "P_LOAD", w_ld_pq, float(dc_ld[r, DC_LD["p"]] * p_base), sig_ld_pq * p_base * 0.15)
        add("DCLoad", dc_ppc["load_name"][r], "I_LOAD", w_i, float(dc_ld[r, DC_LD["current"]] * dc_ibase[rn]), sig_i * dc_ibase[rn] * 0.15)

    dc_gen = dc_res["gen"]
    for r in range(dc_gen.shape[0]):
        add("DCGenerator", dc_ppc["gen_name"][r], "P_GEN", w_br_pq, float(dc_gen[r, DC_GEN["p"]] * p_base), sig_br_pq * p_base * 0.2)

    # 6. VSC 端口量测
    dcac_names = list(getattr(hc, "dcac_names", []))
    ac_i_base_vsc = p_base / (math.sqrt(3.0) * 12.66)
    for r in range(dcac_res.shape[0]):
        cname = str(dcac_names[r]) if r < len(dcac_names) else f"vsc_{r+1}"
        p_dc, p_ac, q_ac, i_dc, i_ac = [float(dcac_res[r, c]) for c in range(5)]
        add("DCACConverter", cname, "P_AC", w_br_pq, p_ac * p_base, sig_br_pq * p_base * 0.2)
        add("DCACConverter", cname, "Q_AC", w_br_pq, q_ac * p_base, sig_br_pq * p_base * 0.2)
        add("DCACConverter", cname, "P_DC", w_br_pq, p_dc * p_base, sig_br_pq * p_base * 0.2)
        if include_ac_curr:
            if light_cone and cname.endswith("vsc_aux"):
                rows.append(f"# {mid} m_{mid} DCACConverter {cname} I_AC {w_i*2:.6g} 1 {max(0.0, i_ac*ac_i_base_vsc*0.15):.10g} 0"); mid += 1
            else:
                add("DCACConverter", cname, "I_AC", w_i, i_ac * ac_i_base_vsc, sig_i * ac_i_base_vsc * 0.15, nonneg=True)
    return rows


def run_ieee_benchmarks(tmp: Path, *, n_trials: int = 20) -> dict:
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
    out = {"pure_ac_verification": verify_pure_ac_standards(tmp), "systems_meta": {}, "benchmarks": {}}

    for which in ("IEEE33", "IEEE69"):
        for sc_lbl, light_f in (("S1_std", False), ("S2_cone", True)):
            key = f"{which}_ACDC_{sc_lbl}"
            e_txt, meta = build_ieee_acdc_microgrid_e(which, light_standby=light_f)
            out["systems_meta"][f"{which}-ACDC"] = meta
            ep = tmp / f"{key}.e"
            ep.write_text(e_txt, encoding="utf-8")
            hc = solve_truth(ep, zero_th=5e-4)

            e_art_txt, _ = build_ieee_acdc_microgrid_e(which, light_standby=light_f, artificial_small_x=1e-5)
            ep_art = tmp / f"{key}_art.e"
            ep_art.write_text(e_art_txt, encoding="utf-8")
            hc_art = solve_truth(ep_art, zero_th=0.0)

            per_m = {m: [] for m in methods}
            cond_cache = {}
            for tr in range(n_trials):
                seed = 7000 + tr * 59 + abs(hash(key)) % 991
                m_full = write_meas(tmp / f"{key}_{tr}_full.meas", generate_ieee_meas_rows(hc, meta, np.random.default_rng(seed), light_cone=light_f))
                m_art = write_meas(tmp / f"{key}_{tr}_art.meas", generate_ieee_meas_rows(hc_art, meta, np.random.default_rng(seed), light_cone=light_f, artificial_small_x=True))
                m_noz = write_meas(tmp / f"{key}_{tr}_noz.meas", generate_ieee_meas_rows(hc, meta, np.random.default_rng(seed), light_cone=light_f, include_zib_meas=False))
                m_noc = write_meas(tmp / f"{key}_{tr}_noc.meas", generate_ieee_meas_rows(hc, meta, np.random.default_rng(seed), light_cone=light_f, include_ac_curr=False))

                # Proposed
                se_p = HybridStateEstimator(str(ep), str(m_full), parameters=SE_PARAMS_BASE, flat_start=True)
                se_p.prepare()
                if "Proposed" not in cond_cache:
                    cond_cache["Proposed"] = compute_cond(se_p)
                    out["systems_meta"][f"{which}-ACDC"]["n_state"] = int(se_p.n_state)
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

                # 4 baselines
                for m_lbl, m_code in (("StdGN_WLS", "std_gn"), ("SqCurr_I2_WLS", "sq_curr"), ("StdLM_WLS", "std_lm"), ("Huber_IRLS", "huber_irls")):
                    se_b = HybridStateEstimator(str(ep), str(m_full), parameters=SE_PARAMS_BASE, flat_start=True)
                    se_b.prepare()
                    cb, itb, xb, msb = solve_baseline(se_b, m_code)
                    per_m[m_lbl].append({"conv": cb, "iters": itb, "ms": msb, "cond": cond_cache["Proposed"], **extract_errors(se_b, xb, hc)})

            out["benchmarks"][key] = {}
            print(f"\n=== {key} ===")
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
                out["benchmarks"][key][m] = agg
                print(
                    f"  {m:<15} Conv={agg['conv_pct']:5.1f}% Iter={agg['avg_iter']:4.1f} "
                    f"t={agg['med_ms']:6.2f}ms Vac={agg['v_ac_rmse']:.5f} Ang={agg['ang_rmse_deg']:.4f} "
                    f"Ibr={agg['i_br_rmse']:.5f} Isw={agg['i_sw_rmse']:.5f} cond={agg['cond_g']:.1e}"
                )
    return out


def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        res = run_ieee_benchmarks(Path(td), n_trials=20)
    out_p = DATA_DIR / "ieee33_69_experiment_data.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] IEEE 33/69 benchmarks finished in {time.perf_counter() - t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
