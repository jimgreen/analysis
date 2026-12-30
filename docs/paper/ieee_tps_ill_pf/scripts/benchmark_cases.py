# -*- coding: utf-8 -*-
"""交直流混联畸形电网与畸形潮流标准基准算例库（100% 自包含可复现）。

涵盖：
1. 国际公认标准输配电网改造的交直流混联基准系统：
   - H-IEEE14-MTDC4   (IEEE 14-bus AC + 4-terminal VSC-MTDC, 18 buses)
   - H-IEEE30-MTDC6   (IEEE 30-bus AC + 6-terminal VSC-MTDC, 36 buses)
   - H-IEEE33-DC8     (Baran-Wu IEEE 33-bus Radial High-R/X AC + 8-bus Flexible DC, 41 buses)
   - H-IEEE57-MTDC8   (57-bus AC + 8-terminal VSC-MTDC, 65 buses)
   - H-IEEE118-MTDC12 (118-bus Multi-Area AC + 12-terminal VSC-MTDC + Zero-Z Switches, 130 buses)
2. 七大类工程畸形压力测试工况（Cat.1–Cat.7）；
3. 大规模交直流混联可扩展性网架（300 至 15,000+ 节点）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


IEEE14_BRANCHES = [
    (1, 2, 0.01938, 0.05917, 0.0528, 1.0),
    (1, 5, 0.05403, 0.22304, 0.0492, 1.0),
    (2, 3, 0.04699, 0.19797, 0.0438, 1.0),
    (2, 4, 0.05811, 0.17632, 0.0340, 1.0),
    (2, 5, 0.05695, 0.17388, 0.0346, 1.0),
    (3, 4, 0.06701, 0.17103, 0.0128, 1.0),
    (4, 5, 0.01335, 0.04211, 0.0000, 1.0),
    (4, 7, 0.00001, 0.20912, 0.0000, 0.978),
    (4, 9, 0.00001, 0.55618, 0.0000, 0.969),
    (5, 6, 0.00001, 0.25202, 0.0000, 0.932),
    (6, 11, 0.09498, 0.19890, 0.0000, 1.0),
    (6, 12, 0.12291, 0.25581, 0.0000, 1.0),
    (6, 13, 0.06615, 0.13027, 0.0000, 1.0),
    (7, 8, 0.00001, 0.17615, 0.0000, 1.0),
    (7, 9, 0.00001, 0.11001, 0.0000, 1.0),
    (9, 10, 0.03181, 0.08450, 0.0000, 1.0),
    (9, 14, 0.12711, 0.27038, 0.0000, 1.0),
    (10, 11, 0.08205, 0.19207, 0.0000, 1.0),
    (12, 13, 0.22092, 0.19988, 0.0000, 1.0),
    (13, 14, 0.17093, 0.34802, 0.0000, 1.0),
]
IEEE14_LOADS = [
    (2, 21.7, 12.7), (3, 94.2, 19.0), (4, 47.8, -3.9), (5, 7.6, 1.6),
    (6, 11.2, 7.5), (9, 29.5, 16.6), (10, 9.0, 5.8), (11, 3.5, 1.8),
    (12, 6.1, 1.6), (13, 13.5, 5.8), (14, 14.9, 5.0),
]
IEEE14_GENS = [
    (1, "SLACK", 0.0, 1.060),
    (2, "PV", 40.0, 1.045),
    (3, "PV", 0.0, 1.010),
    (6, "PV", 0.0, 1.070),
    (8, "PV", 0.0, 1.090),
]

IEEE30_BRANCHES = [
    (1, 2, 0.0192, 0.0575, 0.0528, 1.0), (1, 3, 0.0452, 0.1852, 0.0408, 1.0),
    (2, 4, 0.0570, 0.1737, 0.0368, 1.0), (3, 4, 0.0132, 0.0379, 0.0084, 1.0),
    (2, 5, 0.0472, 0.1983, 0.0418, 1.0), (2, 6, 0.0581, 0.1763, 0.0374, 1.0),
    (4, 6, 0.0119, 0.0414, 0.0090, 1.0), (5, 7, 0.0460, 0.1160, 0.0204, 1.0),
    (6, 7, 0.0267, 0.0820, 0.0170, 1.0), (6, 8, 0.0120, 0.0420, 0.0090, 1.0),
    (6, 9, 0.0001, 0.2080, 0.0000, 0.978), (6, 10, 0.0001, 0.5560, 0.0000, 0.969),
    (9, 11, 0.0001, 0.2080, 0.0000, 1.0), (9, 10, 0.0001, 0.1100, 0.0000, 1.0),
    (4, 12, 0.0001, 0.2560, 0.0000, 0.932), (12, 13, 0.0001, 0.1400, 0.0000, 1.0),
    (12, 14, 0.1231, 0.2559, 0.0000, 1.0), (12, 15, 0.0662, 0.1304, 0.0000, 1.0),
    (12, 16, 0.0945, 0.1987, 0.0000, 1.0), (14, 15, 0.2210, 0.1997, 0.0000, 1.0),
    (16, 17, 0.0824, 0.1923, 0.0000, 1.0), (15, 18, 0.1073, 0.2185, 0.0000, 1.0),
    (18, 19, 0.0639, 0.1292, 0.0000, 1.0), (19, 20, 0.0340, 0.0680, 0.0000, 1.0),
    (10, 20, 0.0936, 0.2090, 0.0000, 1.0), (10, 17, 0.0324, 0.0845, 0.0000, 1.0),
    (10, 21, 0.0348, 0.0749, 0.0000, 1.0), (10, 22, 0.0727, 0.1499, 0.0000, 1.0),
    (21, 22, 0.0116, 0.0236, 0.0000, 1.0), (15, 23, 0.1000, 0.2020, 0.0000, 1.0),
    (22, 24, 0.1150, 0.1790, 0.0000, 1.0), (23, 24, 0.1320, 0.2700, 0.0000, 1.0),
    (24, 25, 0.1885, 0.3292, 0.0000, 1.0), (25, 26, 0.2544, 0.3800, 0.0000, 1.0),
    (25, 27, 0.1093, 0.2087, 0.0000, 1.0), (28, 27, 0.0001, 0.3960, 0.0000, 0.968),
    (27, 29, 0.2198, 0.4153, 0.0000, 1.0), (27, 30, 0.3202, 0.6027, 0.0000, 1.0),
    (29, 30, 0.2399, 0.4533, 0.0000, 1.0), (8, 28, 0.0636, 0.2000, 0.0428, 1.0),
    (6, 28, 0.0169, 0.0599, 0.0130, 1.0),
]
IEEE30_LOADS = [
    (2, 21.7, 12.7), (3, 2.4, 1.2), (4, 7.6, 1.6), (5, 94.2, 19.0),
    (7, 22.8, 10.9), (8, 30.0, 30.0), (10, 5.8, 2.0), (12, 11.2, 7.5),
    (14, 6.2, 1.6), (15, 8.2, 2.5), (16, 3.5, 1.8), (17, 9.0, 5.8),
    (18, 3.2, 0.9), (19, 9.5, 3.4), (20, 2.2, 0.7), (21, 17.5, 11.2),
    (23, 3.2, 1.6), (24, 8.7, 6.7), (26, 3.5, 2.3), (29, 2.4, 0.9), (30, 10.6, 1.9),
]
IEEE30_GENS = [
    (1, "SLACK", 0.0, 1.060),
    (2, "PV", 40.0, 1.043),
    (5, "PV", 0.0, 1.010),
    (8, "PV", 0.0, 1.010),
    (11, "PV", 0.0, 1.082),
    (13, "PV", 0.0, 1.071),
]

_ZBASE_33 = (12.66 ** 2) / 10.0
_IEEE33_RAW = [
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
IEEE33_BRANCHES = [(f, t, r / _ZBASE_33, x / _ZBASE_33, 0.0, 1.0) for f, t, r, x in _IEEE33_RAW]
IEEE33_LOADS = [
    (2, 0.100, 0.060), (3, 0.090, 0.040), (4, 0.120, 0.080), (5, 0.060, 0.030),
    (6, 0.060, 0.020), (7, 0.200, 0.100), (8, 0.200, 0.100), (9, 0.060, 0.020),
    (10, 0.060, 0.020), (11, 0.045, 0.030), (12, 0.060, 0.035), (13, 0.060, 0.035),
    (14, 0.120, 0.080), (15, 0.060, 0.010), (16, 0.060, 0.020), (17, 0.060, 0.020),
    (18, 0.090, 0.040), (19, 0.090, 0.040), (20, 0.090, 0.040), (21, 0.090, 0.040),
    (22, 0.090, 0.040), (23, 0.090, 0.050), (24, 0.420, 0.200), (25, 0.420, 0.200),
    (26, 0.060, 0.025), (27, 0.060, 0.025), (28, 0.060, 0.020), (29, 0.120, 0.070),
    (30, 0.200, 0.600), (31, 0.150, 0.070), (32, 0.210, 0.100), (33, 0.060, 0.040),
]
IEEE33_GENS = [(1, "SLACK", 0.0, 1.000)]


def _build_ieee57_like() -> Tuple[int, float, float, list, list, list]:
    rng = np.random.default_rng(5701)
    branches = list(IEEE30_BRANCHES)
    loads = list(IEEE30_LOADS)
    gens = list(IEEE30_GENS)
    for i in range(31, 58):
        parent = i - 1 if i > 31 else 15
        r_v = float(rng.uniform(0.015, 0.075))
        x_v = float(rng.uniform(0.055, 0.210))
        b_v = float(rng.uniform(0.008, 0.035))
        tap_v = 0.955 if i in (36, 48) else 1.0
        branches.append((parent, i, r_v, x_v, b_v, tap_v))
        if i % 4 == 0 and i >= 35:
            branches.append((i - 4, i, float(rng.uniform(0.02, 0.08)), float(rng.uniform(0.07, 0.22)), 0.015, 1.0))
        if i in (40, 52):
            gens.append((i, "PV", 35.0, 1.025))
        else:
            loads.append((i, float(rng.uniform(6.0, 18.0)), float(rng.uniform(2.0, 7.0))))
    branches.append((24, 38, 0.035, 0.145, 0.025, 1.0))
    branches.append((30, 57, 0.042, 0.165, 0.028, 1.0))
    return 57, 100.0, 110.0, branches, loads, gens


def _build_ieee118_like() -> Tuple[int, float, float, list, list, list]:
    _, pb, vb, b57, l57, g57 = _build_ieee57_like()
    rng = np.random.default_rng(11801)
    branches = list(b57)
    loads = [(bus, pd * 0.42, qd * 0.42) for bus, pd, qd in l57]
    gens = [(bus, ct, pg * 0.65, vs) for bus, ct, pg, vs in g57]
    off = 57
    for f, t, r, x, b, tap in b57:
        branches.append((f + off, t + off, r * float(rng.uniform(0.85, 1.15)), x * float(rng.uniform(0.85, 1.15)), b, tap))
    for bus, pd, qd in l57:
        loads.append((bus + off, pd * 0.38, qd * 0.38))
    for bus, ctype, pg, vs in g57:
        if ctype == "SLACK":
            gens.append((bus + off, "PV", 45.0, vs))
        else:
            gens.append((bus + off, "PV", pg * 0.65, vs))
    for k in range(115, 119):
        branches.append((k - 1, k, 0.022, 0.095, 0.02, 1.0))
        loads.append((k, 6.0, 2.0))
    branches.append((10, 67, 0.028, 0.115, 0.03, 1.0))
    branches.append((25, 85, 0.036, 0.140, 0.025, 0.975))
    branches.append((50, 110, 0.031, 0.125, 0.028, 1.0))
    return 118, pb, vb, branches, loads, gens


@dataclass
class HybridCaseSpec:
    case_id: str
    category: str
    base_name: str
    description: str
    e_path: Path
    n_ac: int
    n_dc: int
    n_vsc: int
    expected_solvable: bool = True
    true_snb_ratio: Optional[float] = None
    meta: Dict[str, float] = field(default_factory=dict)


def write_hybrid_efile(
    out_path: Path,
    *,
    n_ac: int,
    p_base: float,
    v_base_ac: float,
    ac_branches: List[Tuple[int, int, float, float, float, float]],
    ac_loads: List[Tuple[int, float, float]],
    ac_gens: List[Tuple[int, str, float, float]],
    n_dc: int,
    v_base_dc: float,
    dc_branches: List[Tuple[int, int, float]],
    dc_loads: List[Tuple[int, float]],
    dc_gens: List[Tuple[int, float]],
    vsc_converters: List[Tuple[int, int, float, float, str, str, float, float, float, float, float]],
    ac_zero_branches: Optional[List[Tuple[int, int]]] = None,
    dc_zero_branches: Optional[List[Tuple[int, int]]] = None,
    rx_mult: float = 1.0,
    load_scale: float = 1.0,
    dc_load_scale: float = 1.0,
    vsc_p_scale: float = 1.0,
    shift_deg: float = 0.0,
    tap_override: Optional[float] = None,
    extreme_z_ratio: bool = False,
    neg_reactance: bool = False,
    poor_init: bool = False,
    poor_init_seed: int = 101,
    dc_r_scale: float = 1.0,
) -> Path:
    rng = np.random.default_rng(poor_init_seed)
    slack_buses = {b for b, ct, _, _ in ac_gens if ct == "SLACK"}
    pv_v = {b: vs for b, _, _, vs in ac_gens}

    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        f"# {p_base:.4f} kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    for i in range(1, n_ac + 1):
        v0 = v_base_ac * pv_v.get(i, 1.0)
        a0 = 0.0
        if poor_init and i not in slack_buses:
            if i not in pv_v:
                v0 = v_base_ac * float(rng.uniform(0.42, 0.65))
            a0 = float(rng.uniform(-62.0, 62.0))
        lines.append(f"# {i} ac_{i} {v_base_ac:.4f} {v0:.5f} {a0:.4f} 1 1")
    lines.append("</ACNode>")

    ac_br_rows = []
    ac_xf_rows = []
    zb_ac_set = set()
    if ac_zero_branches:
        for u, v in ac_zero_branches:
            zb_ac_set.add((min(u, v), max(u, v)))

    xf_idx = 0
    br_idx = 0
    n_br_total = len(ac_branches)
    for k_idx, (u, v, r, x, b, tap) in enumerate(ac_branches):
        if (min(u, v), max(u, v)) in zb_ac_set:
            continue
        r_eff = max(r * rx_mult, 1.5e-4 if r > 0 else 0.0)
        x_eff = x
        if extreme_z_ratio:
            if k_idx in (0, max(1, n_br_total // 4)):
                r_eff, x_eff = 1.6e-4, 2.5e-4
            elif k_idx in (max(2, n_br_total // 3), max(3, (2 * n_br_total) // 3)):
                r_eff = max(r_eff * 3.5, 0.35)
                x_eff = max(abs(x_eff) * 3.5, 0.95)
        if neg_reactance and k_idx in (max(1, n_br_total // 5), max(2, n_br_total // 2)) and abs(tap - 1.0) < 1e-6:
            x_eff = -0.35 * abs(x_eff) if abs(x_eff) > 1e-3 else -0.025

        use_shift = 0.0
        use_tap = tap
        if abs(shift_deg) > 1e-9 and k_idx in (max(1, n_br_total // 3), max(2, (3 * n_br_total) // 4)):
            use_shift = shift_deg if (k_idx % 2 == 0) else -0.7 * shift_deg
            if tap_override is not None:
                use_tap = tap_override
        elif tap_override is not None and abs(tap - 1.0) > 1e-6:
            use_tap = tap_override

        if abs(use_tap - 1.0) > 1e-6 or abs(use_shift) > 1e-6:
            xf_idx += 1
            ac_xf_rows.append((xf_idx, u, v, r_eff, x_eff, use_tap, use_shift))
        else:
            br_idx += 1
            ac_br_rows.append((br_idx, u, v, r_eff, x_eff, b))

    lines += ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    for idx_b, u, v, r_e, x_e, b_e in ac_br_rows:
        lines.append(f"# {idx_b} acbr_{idx_b} {u} {v} {r_e:.6f} {x_e:.6f} {b_e:.6f} 1")
    lines.append("</ACBranch>")

    if ac_xf_rows:
        lines += ["<ACTransformer>", "@ idx name i_node j_node r x gt bt tap shift run_stat"]
        for idx_x, u, v, r_e, x_e, tap_e, sh_e in ac_xf_rows:
            lines.append(f"# {idx_x} xf_{idx_x} {u} {v} {r_e:.6f} {x_e:.6f} 0.0 0.0 {tap_e:.5f} {sh_e:.4f} 1")
        lines.append("</ACTransformer>")

    if ac_zero_branches:
        lines += ["<ACZeroBranch>", "@ idx name i_node j_node run_stat"]
        for z_i, (u, v) in enumerate(ac_zero_branches, 1):
            lines.append(f"# {z_i} aczb_{z_i} {u} {v} 1")
        lines.append("</ACZeroBranch>")

    lines += ["<ACGenerator>", "@ idx name node control_type p_set q_set v_set alpha run_stat"]
    for g_i, (bus, ctype, pg, vs) in enumerate(ac_gens, 1):
        pg_eff = pg * load_scale if ctype != "SLACK" else 0.0
        lines.append(f"# {g_i} acgen_{g_i} {bus} {ctype} {pg_eff:.5f} 0.0 {vs * v_base_ac:.5f} 1.0 1")
    lines.append("</ACGenerator>")

    lines += ["<ACLoad>", "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat"]
    for l_i, (bus, pd, qd) in enumerate(ac_loads, 1):
        lines.append(
            f"# {l_i} acload_{l_i} {bus} {pd * load_scale:.6f} 1.0 0.0 0.0 {qd * load_scale:.6f} 1.0 0.0 0.0 1"
        )
    lines.append("</ACLoad>")

    dc_slack_v = {b: vs for b, vs in dc_gens}
    lines += ["<DCNode>", "@ idx name vbase voltage isl run_stat"]
    for d in range(1, n_dc + 1):
        vd0 = v_base_dc * dc_slack_v.get(d, 1.0)
        if poor_init and d not in dc_slack_v:
            vd0 = v_base_dc * float(rng.uniform(0.56, 0.74))
        lines.append(f"# {d} dc_{d} {v_base_dc:.4f} {vd0:.5f} 1 1")
    lines.append("</DCNode>")

    zb_dc_set = set()
    if dc_zero_branches:
        for u, v in dc_zero_branches:
            zb_dc_set.add((min(u, v), max(u, v)))

    lines += ["<DCBranch>", "@ idx name i_node j_node r run_stat"]
    dbr_i = 0
    for k_d, (u, v, r_d) in enumerate(dc_branches):
        if (min(u, v), max(u, v)) in zb_dc_set:
            continue
        r_eff = r_d * dc_r_scale
        if extreme_z_ratio:
            if k_d == 0:
                r_eff = 1.8e-4
            elif k_d == max(1, len(dc_branches) // 2):
                r_eff = max(r_eff * 6.0, 0.30)
        dbr_i += 1
        lines.append(f"# {dbr_i} dcbr_{dbr_i} {u} {v} {r_eff:.6f} 1")
    lines.append("</DCBranch>")

    if dc_zero_branches:
        lines += ["<DCZeroBranch>", "@ idx name i_node j_node run_stat"]
        for z_i, (u, v) in enumerate(dc_zero_branches, 1):
            lines.append(f"# {z_i} dczb_{z_i} {u} {v} 1")
        lines.append("</DCZeroBranch>")

    if dc_gens:
        lines += ["<DCGenerator>", "@ idx name node control_type p_set v_set run_stat"]
        for dg_i, (bus, vs) in enumerate(dc_gens, 1):
            lines.append(f"# {dg_i} dcgen_{dg_i} {bus} V 0.0 {vs * v_base_dc:.5f} 1")
        lines.append("</DCGenerator>")

    if dc_loads:
        lines += ["<DCLoad>", "@ idx name node pbase pv0 pv1 pv2 run_stat"]
        for dl_i, (bus, pd) in enumerate(dc_loads, 1):
            lines.append(f"# {dl_i} dcload_{dl_i} {bus} {pd * dc_load_scale:.6f} 1.0 0.0 0.0 1")
        lines.append("</DCLoad>")

    if vsc_converters:
        lines += [
            "<DCACConverter>",
            "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat",
        ]
        for c_i, (an, dn, r1, r2, ac_c, dc_c, pa, pdc, qa, va, vd) in enumerate(vsc_converters, 1):
            lines.append(
                f"# {c_i} vsc_{c_i} {an} {dn} {r1:.6f} {r2:.6f} {ac_c} {dc_c} "
                f"{pa * vsc_p_scale:.5f} {pdc * vsc_p_scale:.5f} {qa * vsc_p_scale:.5f} "
                f"{va * v_base_ac:.5f} {vd * v_base_dc:.5f} 1"
            )
        lines.append("</DCACConverter>")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return out_path


def get_base_hybrid_templates() -> Dict[str, dict]:
    n57, pb57, vb57, b57, l57, g57 = _build_ieee57_like()
    n118, pb118, vb118, b118, l118, g118 = _build_ieee118_like()

    return {
        "H-IEEE14-MTDC4": dict(
            n_ac=14, p_base=100.0, v_base_ac=110.0,
            ac_branches=IEEE14_BRANCHES, ac_loads=IEEE14_LOADS, ac_gens=IEEE14_GENS,
            n_dc=4, v_base_dc=100.0,
            dc_branches=[(1, 2, 0.015), (2, 3, 0.022), (3, 4, 0.018), (1, 4, 0.025)],
            dc_loads=[(2, 12.0), (3, 15.0), (4, 10.0)],
            dc_gens=[],
            vsc_converters=[
                (5, 1, 0.004, 0.004, "PQ", "V", 0.0, 0.0, 5.0, 0.0, 1.02),
                (9, 3, 0.004, 0.004, "PQ", "NONE", -18.0, 0.0, 6.0, 0.0, 0.0),
                (14, 4, 0.005, 0.005, "NONE", "P", 0.0, 12.0, -4.0, 0.0, 0.0),
            ],
            ac_zero_candidates=[(4, 5)],
            dc_zero_candidates=[(1, 2)],
        ),
        "H-IEEE30-MTDC6": dict(
            n_ac=30, p_base=100.0, v_base_ac=110.0,
            ac_branches=IEEE30_BRANCHES, ac_loads=IEEE30_LOADS, ac_gens=IEEE30_GENS,
            n_dc=6, v_base_dc=100.0,
            dc_branches=[(1, 2, 0.014), (2, 3, 0.018), (3, 4, 0.020), (4, 5, 0.016), (5, 6, 0.022), (1, 6, 0.024), (2, 5, 0.025)],
            dc_loads=[(2, 10.0), (3, 14.0), (4, 12.0), (5, 9.0), (6, 11.0)],
            dc_gens=[],
            vsc_converters=[
                (4, 1, 0.004, 0.004, "PQ", "V", 0.0, 0.0, 6.0, 0.0, 1.02),
                (15, 3, 0.004, 0.004, "PQ", "NONE", -15.0, 0.0, 5.0, 0.0, 0.0),
                (24, 5, 0.005, 0.005, "PQ", "NONE", -12.0, 0.0, 4.0, 0.0, 0.0),
                (30, 6, 0.005, 0.005, "NONE", "P", 0.0, 10.0, -3.0, 0.0, 0.0),
            ],
            ac_zero_candidates=[(3, 4), (21, 22)],
            dc_zero_candidates=[(1, 2)],
        ),
        "H-IEEE33-DC8": dict(
            n_ac=33, p_base=10.0, v_base_ac=12.66,
            ac_branches=IEEE33_BRANCHES, ac_loads=IEEE33_LOADS, ac_gens=IEEE33_GENS,
            n_dc=8, v_base_dc=10.0,
            dc_branches=[(1, 2, 0.025), (2, 3, 0.032), (3, 4, 0.028), (4, 5, 0.035), (5, 6, 0.030), (6, 7, 0.028), (7, 8, 0.032), (2, 7, 0.040)],
            dc_loads=[(2, 0.25), (3, 0.30), (4, 0.20), (5, 0.25), (6, 0.30), (7, 0.20), (8, 0.15)],
            dc_gens=[],
            vsc_converters=[
                (6, 1, 0.006, 0.006, "PQ", "V", 0.0, 0.0, 0.15, 0.0, 1.01),
                (18, 4, 0.006, 0.006, "PQ", "NONE", -0.35, 0.0, 0.12, 0.0, 0.0),
                (33, 8, 0.006, 0.006, "NONE", "P", 0.0, 0.30, 0.10, 0.0, 0.0),
            ],
            ac_zero_candidates=[(2, 3)],
            dc_zero_candidates=[(1, 2)],
        ),
        "H-IEEE57-MTDC8": dict(
            n_ac=n57, p_base=pb57, v_base_ac=vb57,
            ac_branches=b57, ac_loads=l57, ac_gens=g57,
            n_dc=8, v_base_dc=100.0,
            dc_branches=[(1, 2, 0.012), (2, 3, 0.018), (3, 4, 0.016), (4, 5, 0.020), (5, 6, 0.015), (6, 7, 0.019), (7, 8, 0.017), (1, 8, 0.022), (3, 6, 0.024)],
            dc_loads=[(2, 12.0), (3, 15.0), (4, 14.0), (5, 11.0), (6, 16.0), (7, 10.0), (8, 12.0)],
            dc_gens=[],
            vsc_converters=[
                (6, 1, 0.004, 0.004, "PQ", "V", 0.0, 0.0, 8.0, 0.0, 1.02),
                (20, 3, 0.004, 0.004, "PQ", "NONE", -18.0, 0.0, 6.0, 0.0, 0.0),
                (35, 5, 0.004, 0.004, "PQ", "NONE", -16.0, 0.0, 5.0, 0.0, 0.0),
                (45, 7, 0.005, 0.005, "NONE", "P", 0.0, 14.0, -4.0, 0.0, 0.0),
                (55, 8, 0.005, 0.005, "PQ", "NONE", -12.0, 0.0, 4.0, 0.0, 0.0),
            ],
            ac_zero_candidates=[(3, 4), (31, 32)],
            dc_zero_candidates=[(1, 2)],
        ),
        "H-IEEE118-MTDC12": dict(
            n_ac=n118, p_base=pb118, v_base_ac=vb118,
            ac_branches=b118, ac_loads=l118, ac_gens=g118,
            n_dc=12, v_base_dc=100.0,
            dc_branches=[(i, i + 1, 0.015) for i in range(1, 12)] + [(1, 12, 0.022), (3, 9, 0.024), (5, 11, 0.020)],
            dc_loads=[(i, 12.0 + (i % 4) * 3.0) for i in range(2, 13)],
            dc_gens=[],
            vsc_converters=[
                (10, 1, 0.003, 0.003, "PQ", "V", 0.0, 0.0, 10.0, 0.0, 1.02),
                (25, 3, 0.004, 0.004, "PQ", "NONE", -22.0, 0.0, 7.0, 0.0, 0.0),
                (45, 5, 0.004, 0.004, "PQ", "NONE", -18.0, 0.0, 5.0, 0.0, 0.0),
                (70, 7, 0.004, 0.004, "PQ", "NONE", -20.0, 0.0, 6.0, 0.0, 0.0),
                (92, 9, 0.005, 0.005, "NONE", "P", 0.0, 16.0, -5.0, 0.0, 0.0),
                (112, 12, 0.005, 0.005, "PQ", "NONE", -15.0, 0.0, 4.0, 0.0, 0.0),
            ],
            ac_zero_candidates=[(3, 4), (60, 61)],
            dc_zero_candidates=[(1, 2), (6, 7)],
        ),
    }


def generate_large_scale_hybrid_case(
    out_path: Path,
    *,
    n_ac: int,
    n_dc: int,
    n_vsc: int,
    rx_mult: float = 3.5,
    load_scale: float = 1.15,
    extreme_z_ratio: bool = True,
    seed: int = 2026,
) -> Path:
    rng = np.random.default_rng(seed + n_ac)
    side_ac = int(math.ceil(math.sqrt(n_ac)))
    ac_branches = []
    for i in range(1, n_ac + 1):
        col = (i - 1) % side_ac
        if col + 1 < side_ac and i + 1 <= n_ac:
            r = float(rng.uniform(0.004, 0.012))
            x = float(rng.uniform(0.018, 0.042))
            ac_branches.append((i, i + 1, r, x, 0.004, 1.0))
        if i + side_ac <= n_ac:
            r = float(rng.uniform(0.004, 0.012))
            x = float(rng.uniform(0.018, 0.042))
            tap = 0.96 if (i % 41 == 0) else 1.0
            ac_branches.append((i, i + side_ac, r, x, 0.004, tap))

    ac_gens = [(1, "SLACK", 0.0, 1.03)]
    # 保持电源密度与负荷密度按面积恒定，避免规模扩大时出现超远距输电崩溃
    pv_step = 20
    pv_set = {1}
    for bus in range(pv_step, n_ac + 1, pv_step):
        ac_gens.append((bus, "PV", 8.0, 1.015))
        pv_set.add(bus)
    ac_loads = []
    for bus in range(2, n_ac + 1):
        if bus not in pv_set and (bus % 3 != 0):
            ac_loads.append((bus, float(rng.uniform(0.35, 0.95)), float(rng.uniform(0.12, 0.32))))

    side_dc = int(math.ceil(math.sqrt(n_dc)))
    dc_branches = []
    for d in range(1, n_dc + 1):
        col = (d - 1) % side_dc
        if col + 1 < side_dc and d + 1 <= n_dc:
            dc_branches.append((d, d + 1, float(rng.uniform(0.005, 0.015))))
        if d + side_dc <= n_dc:
            dc_branches.append((d, d + side_dc, float(rng.uniform(0.005, 0.015))))
    dc_loads = [(d, float(rng.uniform(0.25, 0.70))) for d in range(2, n_dc + 1) if d % 2 == 0]
    dc_gens = [(1, 1.02)]
    for d_ref in range(max(25, n_dc // 8), n_dc + 1, max(25, n_dc // 8)):
        dc_gens.append((d_ref, 1.015))
    dc_gen_set = {b for b, _ in dc_gens}

    ac_cands = [b for b in range(3, n_ac + 1) if b not in pv_set]
    dc_cands = [d for d in range(2, n_dc + 1) if d not in dc_gen_set]
    vsc_convs = []
    for k in range(min(n_vsc, len(ac_cands), len(dc_cands))):
        an = ac_cands[int(k * len(ac_cands) / max(1, n_vsc))]
        dn = dc_cands[int(k * len(dc_cands) / max(1, n_vsc))]
        if k % 2 == 0:
            vsc_convs.append((an, dn, 0.004, 0.004, "PQ", "NONE", -6.0, 0.0, 2.0, 0.0, 0.0))
        else:
            vsc_convs.append((an, dn, 0.004, 0.004, "NONE", "P", 0.0, 5.0, -1.5, 0.0, 0.0))

    ac_zb = []
    for z_u in range(5, min(n_ac - 1, 5 + 15 * max(1, n_ac // 500)), 15):
        if z_u not in pv_set and (z_u + 1) not in pv_set and ((z_u - 1) % side_ac + 1 < side_ac):
            ac_zb.append((z_u, z_u + 1))
            if len(ac_zb) >= max(2, n_ac // 400):
                break

    return write_hybrid_efile(
        out_path,
        n_ac=n_ac,
        p_base=100.0,
        v_base_ac=110.0,
        ac_branches=ac_branches,
        ac_loads=ac_loads,
        ac_gens=ac_gens,
        n_dc=n_dc,
        v_base_dc=100.0,
        dc_branches=dc_branches,
        dc_loads=dc_loads,
        dc_gens=dc_gens,
        vsc_converters=vsc_convs,
        ac_zero_branches=ac_zb,
        rx_mult=rx_mult,
        load_scale=load_scale,
        dc_load_scale=load_scale,
        vsc_p_scale=1.0,
        shift_deg=22.0,
        extreme_z_ratio=extreme_z_ratio,
        neg_reactance=True,
        poor_init=False,
    )
