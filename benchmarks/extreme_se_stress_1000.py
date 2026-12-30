#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1000 个不同场景极端样本状态估计全维度性能测试套件。

覆盖 9 大能域（AC / DC / Hybrid / Gas / Heat / Hydro / Steam / Water / Multi-Energy）
与 10 类极端工况场景，系统评估状态估计引擎的四维核心指标：
  1. 收敛性（收敛率、迭代步数、相对精确潮流真值的状态误差）
  2. 可观测性（可观测补盲秩恢复率、刻意不可观测场景的缺秩检出率、定向伪量测开销）
  3. 坏数据辨识性（TP/FP/FN、Precision/Recall/F1、全链路与纯 BDR 辨识率、高噪声零坏数据误报率）
  4. 计算效率（端到端/核心求解耗时分布、按规模与能域分位数、单进程串行基准标定）
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# 在导入 numpy / scipy 之前由 secore 统一限制 OpenBLAS 线程，避免多进程争抢
import secore  # noqa: E402,F401
import numpy as np  # noqa: E402

from algorithm_parameters import (  # noqa: E402
    DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    PowerFlowParameters,
    StateEstimationParameters,
)
from lfcore.ac_lf import ACPowerFlowCalc  # noqa: E402
from lfcore.dc_lf import DCPowerFlowCalc  # noqa: E402
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file  # noqa: E402
from model.ac_array_model import build_ac_ppc_from_e_file  # noqa: E402
from model.dc_array_model import build_dc_ppc_from_e_file  # noqa: E402
from model.meas_model import MEAS_STATUS_INVALID, MEAS_STATUS_REMOVED  # noqa: E402
from secore.hybrid_se import HybridStateEstimator  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 全局配置与场景矩阵定义（共 1000 个不同场景极端样本）
# ---------------------------------------------------------------------------

DOMAIN_QUOTAS: List[Tuple[str, int]] = [
    ("ac", 320),
    ("dc", 120),
    ("hybrid", 160),
    ("gas", 80),
    ("heat", 80),
    ("hydro", 60),
    ("steam", 60),
    ("water", 60),
    ("multi_energy", 60),
]

SCENARIOS: Tuple[str, ...] = (
    "S01_heavy_flat",             # 重负荷/大相角/大压降 + 强制平启动
    "S02_ill_weights_noise",      # 病态权重比（1e5~1e6）+ 强高斯噪声（零坏数据，测抗误报）
    "S03_extreme_gross_bdr",      # 单/多点极端巨幅粗差（15σ~250σ，含反号/跳变/归零）
    "S04_clustered_leverage_bdr", # 强相关成簇坏数据（同母线/同支路两端/相邻测点）
    "S05_extreme_elements",       # 小阻抗/零阻抗支路 + 大变比移相器 + 近零电流奇异测点
    "S06_sparse_observability",   # 低冗余稀疏盲区（删减 35%~55% 量测，测补盲与收敛）
    "S07_unobservable_diag",      # 刻意不可观测（删空局部子网，校验裸缺秩真阴性检出 + 补盲恢复）
    "S08_reverse_zero_flow",      # 轻载反向送电 / 管网近零流与流向反转
    "S09_adverse_init",           # 严重畸变初值 + 非平启动（flat_start=False）
    "S10_hell_combined",          # 五重叠加复合地狱工况（重载+病态权+稀疏+极端参数+多点粗差+平启动）
)

SCALE_TIERS: Tuple[str, ...] = ("small", "medium", "large")


@dataclass
class SampleSpec:
    sample_id: int
    seed: int
    domain: str
    scenario: str
    scale_tier: str
    n_nodes_target: int
    topology_kind: str


@dataclass
class SampleRecord:
    sample_id: int
    seed: int
    domain: str
    scenario: str
    scale_tier: str
    topology_kind: str
    n_nodes: int
    n_states: int
    n_meas_raw: int
    redundancy_raw: float
    lf_converged: bool
    lf_time_s: float
    # 可观测性
    raw_obs_expected: bool          # S07 裸量测预期为 False，其余默认 True
    raw_observable: Optional[bool]  # 仅 S07 显式探测 add_pseudo=False 裸可观测性
    raw_rank: int
    final_observable: bool
    final_rank: int
    pseudo_added: int
    # 收敛性与精度
    se_converged: bool
    se_iterations: int
    se_total_iterations: int
    se_bdr_rounds: int
    se_objective: float
    state_rel_err_max: float
    state_rel_err_rms: float
    angle_err_deg_max: float
    # 坏数据辨识性
    bdr_enabled: bool
    n_injected_bad: int
    n_removed_bdr: int
    n_prefiltered_raw: int
    tp_bdr: int
    fp_bdr: int
    fn_bdr: int
    tp_total: int
    fp_total: int
    fn_total: int
    # 计算效率
    se_prepare_time_s: float
    se_run_time_s: float
    se_total_time_s: float
    # 诊断信息
    error: str = ""
    notes: str = ""


def _lf_params() -> PowerFlowParameters:
    return PowerFlowParameters(
        tol=1e-8,
        max_iter=60,
        min_voltage=0.1,
        divergence_threshold=1e6,
        zero_impedance_threshold=DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    )


def _se_params(
    *,
    flat_start: bool = True,
    max_iter: int = 80,
    bad_threshold: float = 3.5,
    targeted_pseudo_max: int = 300,
) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6,
        max_iter=max_iter,
        diff_step=1e-6,
        flat_start=flat_start,
        bad_threshold=bad_threshold,
        max_remove=None,
        max_remove_per_round=None,
        targeted_pseudo_measurement_max=targeted_pseudo_max,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        pseudo_measurement_weight_v=0.1,
        pseudo_measurement_weight_pq=0.01,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-8,
        power_flow_max_iter=60,
        power_flow_min_voltage=0.1,
        zero_impedance_threshold=DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    )


def build_sample_specs(total_samples: int = 1000, base_seed: int = 20261210) -> List[SampleSpec]:
    """构建确定性的 1000 个多能域 × 多极端场景 × 多拓扑 × 多规模样本清单。"""
    specs: List[SampleSpec] = []
    # 按配额缩放到 total_samples
    if total_samples == 1000:
        quotas = list(DOMAIN_QUOTAS)
    else:
        raw_sum = sum(q for _, q in DOMAIN_QUOTAS)
        quotas = []
        acc = 0
        for i, (dom, q) in enumerate(DOMAIN_QUOTAS):
            if i == len(DOMAIN_QUOTAS) - 1:
                cnt = max(1, total_samples - acc)
            else:
                cnt = max(1, int(round(total_samples * q / raw_sum)))
                acc += cnt
            quotas.append((dom, cnt))

    size_ranges = {
        "ac": {"small": (12, 28), "medium": (36, 95), "large": (110, 240)},
        "dc": {"small": (12, 26), "medium": (34, 85), "large": (95, 180)},
        "hybrid": {"small": (16, 30), "medium": (36, 80), "large": (90, 150)},
        "gas": {"small": (10, 22), "medium": (28, 60), "large": (65, 110)},
        "heat": {"small": (8, 16), "medium": (18, 36), "large": (38, 64)},
        "hydro": {"small": (10, 22), "medium": (26, 56), "large": (60, 96)},
        "steam": {"small": (8, 18), "medium": (20, 42), "large": (44, 72)},
        "water": {"small": (10, 22), "medium": (26, 56), "large": (60, 96)},
        "multi_energy": {"small": (14, 26), "medium": (30, 64), "large": (70, 120)},
    }
    topos = ("mesh", "radial_tie", "ring_chain")

    sid = 0
    for dom, count in quotas:
        for k in range(count):
            seed = base_seed + sid * 1009 + 17
            rng = np.random.default_rng(seed)
            scenario = SCENARIOS[k % len(SCENARIOS)]
            # 规模分配：小网 45%、中网 35%、大网 20%
            tier_mod = k % 20
            if tier_mod < 9:
                tier = "small"
            elif tier_mod < 16:
                tier = "medium"
            else:
                tier = "large"
            lo, hi = size_ranges[dom][tier]
            n_nodes = int(rng.integers(lo, hi + 1))
            topo = topos[(k // len(SCENARIOS)) % len(topos)]
            specs.append(
                SampleSpec(
                    sample_id=sid,
                    seed=seed,
                    domain=dom,
                    scenario=scenario,
                    scale_tier=tier,
                    n_nodes_target=n_nodes,
                    topology_kind=topo,
                )
            )
            sid += 1
    return specs[:total_samples]


# ---------------------------------------------------------------------------
# 2. 拓扑辅助工具
# ---------------------------------------------------------------------------

def _build_edges(n_nodes: int, topo: str, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """生成连通图边集（1-based 节点编号）。"""
    edges: Set[Tuple[int, int]] = set()
    if topo == "mesh":
        side = max(2, int(math.ceil(math.sqrt(n_nodes))))
        for i in range(1, n_nodes + 1):
            if (i - 1) % side + 1 < side and i + 1 <= n_nodes:
                edges.add((i, i + 1))
            if i + side <= n_nodes:
                edges.add((i, i + side))
        # 随机加少量对角联络线增加环路复杂度
        extra = max(1, n_nodes // 10)
        for _ in range(extra):
            u = int(rng.integers(1, n_nodes))
            v = min(n_nodes, u + side + 1)
            if u != v:
                edges.add((min(u, v), max(u, v)))
    elif topo == "radial_tie":
        # 辐射树 + 12% 联络环边
        for child in range(2, n_nodes + 1):
            parent = max(1, (child - 2) // 3 + 1)
            edges.add((parent, child))
        n_ties = max(1, n_nodes // 8)
        for _ in range(n_ties):
            u = int(rng.integers(2, n_nodes + 1))
            v = int(rng.integers(2, n_nodes + 1))
            if u != v:
                edges.add((min(u, v), max(u, v)))
    else:  # ring_chain: 主环 + 长支链
        ring_len = max(4, n_nodes // 2)
        for i in range(1, ring_len):
            edges.add((i, i + 1))
        edges.add((1, ring_len))
        for i in range(ring_len + 1, n_nodes + 1):
            anchor = ((i - ring_len - 1) % ring_len) + 1
            if i == ring_len + 1 or (i - ring_len) % 3 == 1:
                edges.add((anchor, i))
            else:
                edges.add((i - 1, i))
        # 加 1~2 条跨环联络线
        if ring_len >= 6:
            edges.add((1, ring_len // 2 + 1))
            edges.add((2, (ring_len * 3) // 4 + 1))
    return sorted(edges)


# ---------------------------------------------------------------------------
# 3. 9 大能域物理模型与真值潮流生成器
# ---------------------------------------------------------------------------

def _ac_e_text(
    n_bus: int,
    edges: List[Tuple[int, int]],
    rng: np.random.Generator,
    *,
    scenario: str,
    load_scale: float,
    v_init_perturb: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    is_extreme_elem = scenario in ("S05_extreme_elements", "S10_hell_combined")
    is_reverse = scenario == "S08_reverse_zero_flow"
    v_slack = 115.5 if scenario == "S01_heavy_flat" else (106.0 if is_reverse else float(rng.uniform(110.0, 114.0)))
    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    for i in range(1, n_bus + 1):
        v0 = 110.0
        a0 = 0.0
        if v_init_perturb and i > 1:
            v0 = 110.0 * float(rng.uniform(0.82, 1.18))
            a0 = float(rng.uniform(-28.0, 28.0))
        lines.append(f"# {i} bus_{i} 110.0 {v0:.4f} {a0:.4f} 1 1")
    lines.append("</ACNode>")

    # 支路与变压器拆分
    branch_rows = []
    tx_rows = []
    tx_names = []
    br_names = []
    small_z_count = 0
    for idx, (u, v) in enumerate(edges, 1):
        use_tx = is_extreme_elem and (idx % 7 == 0) and (len(tx_rows) < max(2, n_bus // 12))
        if use_tx:
            tid = len(tx_rows) + 1
            r = float(rng.uniform(0.002, 0.012))
            x = float(rng.uniform(0.025, 0.08))
            tap = float(rng.choice([0.90, 0.94, 1.06, 1.10]))
            shift = float(rng.uniform(-15.0, 15.0))
            tname = f"tx_{tid}"
            tx_names.append(tname)
            tx_rows.append(f"# {tid} {tname} {u} {v} {r:.6f} {x:.6f} 0.0 0.0 {tap:.4f} {shift:.4f} 1")
        else:
            bid = len(branch_rows) + 1
            bname = f"br_{bid}"
            br_names.append(bname)
            if is_extreme_elem and small_z_count < max(2, n_bus // 15) and idx % 9 == 2:
                # 触发小阻抗/零阻抗支路处理通道
                r = float(rng.uniform(5e-5, 2.5e-4))
                x = float(rng.uniform(8e-5, 3.5e-4))
                b = float(rng.uniform(0.0, 0.02))
                small_z_count += 1
            else:
                r = float(rng.uniform(0.004, 0.022))
                x = float(rng.uniform(0.018, 0.075))
                b = float(rng.uniform(0.002, 0.025))
            branch_rows.append(f"# {bid} {bname} {u} {v} {r:.6f} {x:.6f} {b:.6f} 1")

    lines += ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"] + branch_rows + ["</ACBranch>"]
    if tx_rows:
        lines += ["<ACTransformer>", "@ idx name i_node j_node r x gt bt tap shift run_stat"] + tx_rows + ["</ACTransformer>"]

    # 发电机：1 号 SLACK + 若干 PV/PQ 机组
    lines += ["<ACGenerator>", "@ idx name node control_type p_set q_set v_set alpha run_stat"]
    lines.append(f"# 1 gen_1 1 SLACK 0.0 0.0 {v_slack:.4f} 1.0 1")
    gen_nodes = {1}
    n_extra_gen = max(1, min(6, n_bus // 18))
    gen_idx = 2
    for k in range(n_extra_gen):
        gnode = int(min(n_bus, max(2, round((k + 1) * n_bus / (n_extra_gen + 1)))))
        if gnode in gen_nodes:
            continue
        gen_nodes.add(gnode)
        p_gen = float(rng.uniform(12.0, 30.0)) if is_reverse else float(rng.uniform(4.0, 14.0)) * min(load_scale, 2.0)
        q_gen = float(rng.uniform(-4.0, 5.0))
        v_set = float(rng.uniform(109.0, 114.0))
        ctype = "PV" if (k % 2 == 0 and not is_reverse) else "PQ"
        lines.append(f"# {gen_idx} gen_{gen_idx} {gnode} {ctype} {p_gen:.4f} {q_gen:.4f} {v_set:.4f} 1.0 1")
        gen_idx += 1
    lines.append("</ACGenerator>")

    # 负荷：留约 25%~30% 零注入联络节点以检验紧零注入约束
    lines += ["<ACLoad>", "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat"]
    l_idx = 0
    base_p_unit = (120.0 / max(n_bus, 12)) * load_scale
    if is_reverse:
        base_p_unit *= 0.22
    for node in range(2, n_bus + 1):
        if node in gen_nodes:
            continue
        if node % 4 == 0:  # 零注入节点
            continue
        l_idx += 1
        p_val = max(0.05, base_p_unit * float(rng.uniform(0.55, 1.55)))
        q_val = p_val * float(rng.uniform(0.18, 0.42))
        lines.append(f"# {l_idx} load_{l_idx} {node} {p_val:.4f} 1.0 0.0 0.0 {q_val:.4f} 1.0 0.0 0.0 1")
    lines.append("</ACLoad>")

    meta = {
        "n_bus": n_bus,
        "br_names": br_names,
        "tx_names": tx_names,
        "n_load": l_idx,
        "n_gen": gen_idx - 1,
    }
    return "\n".join(lines) + "\n", meta


def _dc_e_text(
    n_bus: int,
    edges: List[Tuple[int, int]],
    rng: np.random.Generator,
    *,
    scenario: str,
    load_scale: float,
    v_init_perturb: bool = False,
    node_offset: int = 0,
    include_model_header: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    is_extreme_elem = scenario in ("S05_extreme_elements", "S10_hell_combined")
    is_reverse = scenario == "S08_reverse_zero_flow"
    lines: List[str] = []
    if include_model_header:
        lines += ["<Model>", "@ p_base u_unit p_unit i_unit", "# 100.0 kV MW kA", "</Model>"]
    lines += ["<DCNode>", "@ idx name vbase voltage isl run_stat"]
    for i in range(1, n_bus + 1):
        nid = node_offset + i
        v0 = 100.0
        if v_init_perturb and i > 1:
            v0 = 100.0 * float(rng.uniform(0.84, 1.16))
        lines.append(f"# {nid} dcbus_{i} 100.0 {v0:.4f} 1 1")
    lines.append("</DCNode>")

    lines += ["<DCBranch>", "@ idx name i_node j_node r run_stat"]
    br_names = []
    small_r_count = 0
    for idx, (u, v) in enumerate(edges, 1):
        bname = f"dcbr_{idx}"
        br_names.append(bname)
        if is_extreme_elem and small_r_count < max(2, n_bus // 15) and idx % 8 == 2:
            r = float(rng.uniform(5e-5, 3.0e-4))
            small_r_count += 1
        else:
            r = float(rng.uniform(0.008, 0.032))
        lines.append(f"# {idx} {bname} {node_offset + u} {node_offset + v} {r:.6f} 1")
    lines.append("</DCBranch>")

    v_slack = 105.0 if scenario == "S01_heavy_flat" else float(rng.uniform(100.5, 103.5))
    lines += ["<DCGenerator>", "@ idx name node control_type p_set v_set run_stat"]
    lines.append(f"# 1 dcgen_1 {node_offset + 1} V 0.0 {v_slack:.4f} 1")
    gen_nodes = {1}
    g_idx = 2
    if n_bus >= 12:
        gnode = n_bus // 2 + 1
        gen_nodes.add(gnode)
        p_g = float(rng.uniform(8.0, 20.0)) if is_reverse else float(rng.uniform(2.0, 8.0)) * min(load_scale, 2.0)
        lines.append(f"# {g_idx} dcgen_{g_idx} {node_offset + gnode} P {p_g:.4f} 100.0 1")
        g_idx += 1
    lines.append("</DCGenerator>")

    lines += ["<DCLoad>", "@ idx name node pbase pv0 pv1 pv2 run_stat"]
    l_idx = 0
    base_p = (70.0 / max(n_bus, 12)) * load_scale
    if is_reverse:
        base_p *= 0.25
    for node in range(2, n_bus + 1):
        if node in gen_nodes or node % 4 == 0:
            continue
        l_idx += 1
        p_val = max(0.05, base_p * float(rng.uniform(0.5, 1.5)))
        lines.append(f"# {l_idx} dcload_{l_idx} {node_offset + node} {p_val:.4f} 1.0 0.0 0.0 1")
    lines.append("</DCLoad>")
    return "\n".join(lines) + "\n", {"n_bus": n_bus, "br_names": br_names, "n_load": l_idx}


def _fluid_simple_e_text(
    domain: str,
    n_nodes: int,
    edges: List[Tuple[int, int]],
    rng: np.random.Generator,
    *,
    scenario: str,
    load_scale: float,
    init_perturb: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """生成 Gas / Hydro / Water / Steam 单介质流体网 E-file。"""
    prefix_map = {"gas": "Gas", "hydro": "Hydro", "water": "Water", "steam": "Steam"}
    prefix = prefix_map[domain]
    is_reverse = scenario == "S08_reverse_zero_flow"
    is_extreme_elem = scenario in ("S05_extreme_elements", "S10_hell_combined")

    lines: List[str] = []
    if domain == "gas":
        p_src = float(rng.uniform(45.0, 75.0))
        lines += [
            "<GasMedium>",
            "@ density compressibility molar_mass temperature flow_factor",
            "# 0.8 1.0 0.018 288.15 1.0",
            "</GasMedium>",
        ]
    elif domain == "hydro":
        p_src = float(rng.uniform(25.0, 50.0))
        lines += [
            "<HydroMedium>",
            "@ density compressibility molar_mass temperature flow_factor",
            "# 0.089 1.02 0.002016 293.15 1.0",
            "</HydroMedium>",
        ]
    elif domain == "water":
        p_src = float(rng.uniform(4.5, 8.5))
        lines += [
            "<WaterMedium>",
            "@ density heat_capacity flow_factor",
            "# 998.0 4.186 1.0",
            "</WaterMedium>",
        ]
    else:  # steam
        p_src = float(rng.uniform(9.0, 16.0))
        lines += [
            "<SteamMedium>",
            "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
            "# 2.1 2500.0 419.0 2800.0 200.0",
            "</SteamMedium>",
        ]

    # 节点表
    if domain == "steam":
        lines += [f"<{prefix}Node>", "@ idx name pressure enthalpy run_stat"]
        for i in range(1, n_nodes + 1):
            p0 = p_src * (float(rng.uniform(0.70, 1.25)) if (init_perturb and i > 1) else (1.0 - 0.003 * i))
            h0 = 3000.0 * (float(rng.uniform(0.92, 1.06)) if (init_perturb and i > 1) else 1.0)
            lines.append(f"# {i} {domain}n_{i} {max(0.5, p0):.4f} {h0:.4f} 1")
        lines.append(f"</{prefix}Node>")
    else:
        lines += [f"<{prefix}Node>", "@ idx name pressure run_stat"]
        for i in range(1, n_nodes + 1):
            p0 = p_src * (float(rng.uniform(0.68, 1.28)) if (init_perturb and i > 1) else (1.0 - 0.002 * i))
            lines.append(f"# {i} {domain}n_{i} {max(0.3, p0):.4f} 1")
        lines.append(f"</{prefix}Node>")

    # 源表
    if domain == "steam":
        lines += [
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
            f"# 1 {domain}s_1 1 PRESSURE {p_src:.4f} 0.0 3020.0 1.0 0.0 5000.0 1",
        ]
        if is_reverse and n_nodes >= 8:
            lines.append(f"# 2 {domain}s_2 {n_nodes} FLOW {p_src:.4f} {0.15 * load_scale:.4f} 2990.0 1.0 0.0 5000.0 1")
        lines.append("</SteamSource>")
    else:
        lines += [
            f"<{prefix}Source>",
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
            f"# 1 {domain}s_1 1 PRESSURE {p_src:.4f} 0.0 1.0 0.0 10000.0 1",
        ]
        if is_reverse and n_nodes >= 8:
            rev_flow = 0.25 * load_scale if domain == "water" else 1.2 * load_scale
            lines.append(f"# 2 {domain}s_2 {n_nodes} FLOW {p_src:.4f} {rev_flow:.4f} 1.0 0.0 10000.0 1")
        lines.append(f"</{prefix}Source>")

    # 负荷表
    load_total_budget = {"gas": 35.0, "hydro": 18.0, "water": 8.0, "steam": 2.2}[domain] * load_scale
    if is_reverse:
        load_total_budget *= 0.28
    load_nodes = [i for i in range(2, n_nodes + 1) if i % 3 != 0]
    if not load_nodes:
        load_nodes = [n_nodes]
    per_load = load_total_budget / max(1, len(load_nodes))

    if domain == "steam":
        lines += ["<SteamLoad>", "@ idx name node flow_set condensate_enthalpy run_stat"]
        for lid, nd in enumerate(load_nodes, 1):
            fv = max(0.01, per_load * float(rng.uniform(0.5, 1.5)))
            lines.append(f"# {lid} {domain}l_{lid} {nd} {fv:.5f} 419.0 1")
        lines.append("</SteamLoad>")
    else:
        lines += [f"<{prefix}Load>", "@ idx name node flow_set run_stat"]
        for lid, nd in enumerate(load_nodes, 1):
            fv = max(0.02, per_load * float(rng.uniform(0.5, 1.5)))
            lines.append(f"# {lid} {domain}l_{lid} {nd} {fv:.5f} 1")
        lines.append(f"</{prefix}Load>")

    # 管道与泵/压缩机表
    pipe_rows = []
    pump_rows = []
    pipe_names = []
    pump_names = []
    cond_base = {"gas": 8.0, "hydro": 6.0, "water": 10.0, "steam": 2.4}[domain]
    for eid, (u, v) in enumerate(edges, 1):
        if domain == "water" and eid == 2 and n_nodes >= 8 and len(pump_rows) == 0:
            pname = "waterpump_1"
            pump_names.append(pname)
            gain = float(rng.uniform(0.15, 0.55))
            pump_rows.append(f"# 1 {pname} {u} {v} GAIN {gain:.4f} 0.0 1")
            continue
        pid = len(pipe_rows) + 1
        pname = f"{domain}p_{pid}"
        pipe_names.append(pname)
        if is_extreme_elem and pid % 6 == 0:
            cond = cond_base * float(rng.choice([0.25, 4.5]))
        else:
            cond = cond_base * float(rng.uniform(0.65, 1.85))
        if domain == "steam":
            hloss = float(rng.uniform(1e-5, 8e-5))
            pipe_rows.append(f"# {pid} {pname} {u} {v} {cond:.5f} {hloss:.7f} 1")
        else:
            pipe_rows.append(f"# {pid} {pname} {u} {v} {cond:.5f} 1")

    if domain == "steam":
        lines += ["<SteamPipe>", "@ idx name i_node j_node conductance heat_loss run_stat"] + pipe_rows + ["</SteamPipe>"]
    else:
        lines += [f"<{prefix}Pipe>", "@ idx name i_node j_node conductance run_stat"] + pipe_rows + [f"</{prefix}Pipe>"]
    if pump_rows:
        lines += ["<WaterPump>", "@ idx name i_node j_node control_type gain flow_set run_stat"] + pump_rows + ["</WaterPump>"]

    return "\n".join(lines) + "\n", {"n_nodes": n_nodes, "pipe_names": pipe_names, "pump_names": pump_names}


def _heat_e_text(
    n_pairs: int,
    rng: np.random.Generator,
    *,
    scenario: str,
    load_scale: float,
    init_perturb: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """生成显式供回水双网热力系统（n_pairs 对供/回水节点，共 2*n_pairs 个热网节点）。"""
    n_pairs = max(4, n_pairs)
    is_extreme_elem = scenario in ("S05_extreme_elements", "S10_hell_combined")
    is_reverse = scenario == "S08_reverse_zero_flow"
    p_sup = float(rng.uniform(1.0, 1.8))
    t_sup = float(rng.uniform(90.0, 115.0))
    t_ret = float(rng.uniform(45.0, 58.0))
    lines = [
        "<HeatMedium>",
        "@ heat_capacity ambient_temperature density",
        "# 4.186 15.0 1000.0",
        "</HeatMedium>",
        "<HeatNode>",
        "@ idx name pressure t_supply t_return run_stat",
    ]
    # 节点 1..n_pairs 为供水节点，n_pairs+1..2*n_pairs 为对应回水节点
    for i in range(1, n_pairs + 1):
        ps = p_sup - 0.015 * (i - 1)
        ts = t_sup - 0.8 * (i - 1)
        if init_perturb and i > 1:
            ps *= float(rng.uniform(0.72, 1.28))
            ts += float(rng.uniform(-16.0, 16.0))
        lines.append(f"# {i} hns_{i} {max(0.25, ps):.4f} {max(30.0, ts):.4f} {t_ret:.4f} 1")
    for i in range(1, n_pairs + 1):
        nid = n_pairs + i
        pr = max(0.20, p_sup * 0.55 - 0.01 * (n_pairs - i))
        tr = t_ret - 0.3 * (n_pairs - i)
        if init_perturb:
            pr *= float(rng.uniform(0.75, 1.25))
            tr += float(rng.uniform(-12.0, 12.0))
        lines.append(f"# {nid} hnr_{i} {max(0.15, pr):.4f} {t_sup:.4f} {max(25.0, tr):.4f} 1")
    lines.append("</HeatNode>")

    lines += [
        "<HeatSource>",
        "@ idx name supply_node return_node control_type pressure_set flow_set t_supply_set alpha flow_min flow_max run_stat",
        f"# 1 hs_1 1 {n_pairs + 1} PRESSURE {p_sup:.4f} 0.0 {t_sup:.4f} 1.0 0.0 500.0 1",
        "</HeatSource>",
    ]

    # 供水网边与对称回水网边
    sup_edges = _build_edges(n_pairs, "mesh" if n_pairs >= 9 else "radial_tie", rng)
    pipe_rows = []
    pipe_names = []
    pid = 0
    for u, v in sup_edges:
        cond = float(rng.uniform(6.0, 16.0))
        if is_extreme_elem and pid % 5 == 0:
            cond *= float(rng.choice([0.35, 3.2]))
        hloss = float(rng.uniform(0.005, 0.03))
        pid += 1
        pipe_names.append(f"hps_{pid}")
        pipe_rows.append(f"# {pid} hps_{pid} {u} {v} {cond:.5f} {hloss:.5f} 1")
        pid += 1
        pipe_names.append(f"hpr_{pid}")
        # 回水由 v 侧流回 u 侧
        pipe_rows.append(f"# {pid} hpr_{pid} {n_pairs + v} {n_pairs + u} {cond:.5f} {hloss:.5f} 1")
    lines += ["<HeatPipe>", "@ idx name i_node j_node conductance heat_loss run_stat"] + pipe_rows + ["</HeatPipe>"]

    # 热负荷连接供水 i 与回水 n_pairs+i
    lines += ["<HeatLoad>", "@ idx name supply_node return_node flow_set t_return_set heat_power run_stat"]
    lid = 0
    per_flow = (5.0 / max(1, n_pairs - 1)) * load_scale * (0.28 if is_reverse else 1.0)
    for i in range(2, n_pairs + 1):
        lid += 1
        fv = max(0.05, per_flow * float(rng.uniform(0.6, 1.4)))
        tr_l = t_ret + float(rng.uniform(-4.0, 4.0))
        hp = fv * 4.186 * max(10.0, t_sup - tr_l)
        lines.append(f"# {lid} hl_{lid} {i} {n_pairs + i} {fv:.5f} {tr_l:.4f} {hp:.4f} 1")
    lines.append("</HeatLoad>")

    return "\n".join(lines) + "\n", {"n_nodes": 2 * n_pairs, "n_pairs": n_pairs, "pipe_names": pipe_names}


def _hybrid_e_text(
    n_ac: int,
    n_dc: int,
    rng: np.random.Generator,
    *,
    scenario: str,
    load_scale: float,
    init_perturb: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    ac_edges = _build_edges(n_ac, "mesh" if n_ac >= 16 else "radial_tie", rng)
    dc_edges = _build_edges(n_dc, "mesh" if n_dc >= 16 else "radial_tie", rng)
    ac_txt, ac_meta = _ac_e_text(n_ac, ac_edges, rng, scenario=scenario, load_scale=load_scale, v_init_perturb=init_perturb)
    dc_txt, dc_meta = _dc_e_text(
        n_dc,
        dc_edges,
        rng,
        scenario=scenario,
        load_scale=load_scale,
        v_init_perturb=init_perturb,
        node_offset=0,
        include_model_header=False,
    )
    n_conv = max(1, min(3, min(n_ac, n_dc) // 6))
    is_reverse = scenario == "S08_reverse_zero_flow"
    is_extreme_elem = scenario in ("S05_extreme_elements", "S10_hell_combined")
    conv_lines = [
        "<DCACConverter>",
        "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat",
    ]
    conv_names = []
    for c in range(1, n_conv + 1):
        ac_n = min(n_ac, max(2, c * max(2, n_ac // (n_conv + 1))))
        dc_n = min(n_dc, max(2, c * max(2, n_dc // (n_conv + 1))))
        if is_extreme_elem and c == 1:
            p_set = 0.02  # 极低功率逼近 I_AC 近零奇异区
            q_set = 0.01
        elif is_reverse:
            p_set = -float(rng.uniform(1.0, 4.0))
            q_set = float(rng.uniform(-1.0, 1.0))
        else:
            p_set = float(rng.uniform(1.0, 5.0)) * min(load_scale, 1.8)
            q_set = float(rng.uniform(-1.5, 2.0))
        r1 = float(rng.uniform(0.002, 0.01))
        r2 = float(rng.uniform(0.002, 0.01))
        cname = f"dcac_{c}"
        conv_names.append(cname)
        conv_lines.append(f"# {c} {cname} {ac_n} {dc_n} {r1:.5f} {r2:.5f} PQ NONE {p_set:.4f} 0.0 {q_set:.4f} 0.0 0.0 1")
    conv_lines.append("</DCACConverter>")
    text = ac_txt + dc_txt + "\n".join(conv_lines) + "\n"
    return text, {"ac": ac_meta, "dc": dc_meta, "conv_names": conv_names}


def _multi_energy_e_text(
    n_ac: int,
    n_fl: int,
    fluid_kind: str,
    rng: np.random.Generator,
    *,
    scenario: str,
    load_scale: float,
    init_perturb: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """生成 AC+Gas（GasToElectric）或 AC+Water（AcE2Water）多能耦合系统。"""
    ac_edges = _build_edges(n_ac, "mesh" if n_ac >= 16 else "radial_tie", rng)
    fl_edges = _build_edges(n_fl, "mesh" if n_fl >= 14 else "radial_tie", rng)
    ac_txt, ac_meta = _ac_e_text(n_ac, ac_edges, rng, scenario=scenario, load_scale=load_scale, v_init_perturb=init_perturb)
    fl_txt, fl_meta = _fluid_simple_e_text(
        fluid_kind, n_fl, fl_edges, rng, scenario=scenario, load_scale=load_scale, init_perturb=init_perturb
    )
    if fluid_kind == "gas":
        # 将 gasl_1 与 gen_2（如果存在，否则加一个 PQ 燃气机组）耦合
        extra_gen = ""
        gen_name = "gen_2" if ac_meta["n_gen"] >= 2 else "gen_g2e"
        if gen_name == "gen_g2e":
            ac_txt = ac_txt.replace(
                "</ACGenerator>",
                f"# 2 gen_g2e {min(n_ac, 2)} PQ 5.0 1.0 110.0 1.0 1\n</ACGenerator>",
            )
        coup_txt = (
            "<GasToElectric>\n"
            "@ idx name gas_load_name electric_gen_name control_type g2e_coeff run_stat\n"
            f"# 1 g2e_1 gasl_1 {gen_name} P 8.0 1\n"
            "</GasToElectric>\n"
        )
        return ac_txt + fl_txt + extra_gen + coup_txt, {"ac": ac_meta, "fluid_kind": "gas", "fluid": fl_meta}
    else:  # water + AcE2Water
        # 追加一个 FLOW 泵站水源和一个 AC 泵负荷
        fl_txt = fl_txt.replace(
            "</WaterSource>",
            f"# 2 ws_pump {min(n_fl, 2)} FLOW 5.0 0.5 1 0.0 500.0 1\n</WaterSource>",
        )
        new_lid = ac_meta["n_load"] + 1
        ac_txt = ac_txt.replace(
            "</ACLoad>",
            f"# {new_lid} load_pump {min(n_ac, 2)} 0.8 1.0 0.0 0.0 0.2 1.0 0.0 0.0 1\n</ACLoad>",
        )
        coup_txt = (
            "<AcE2Water>\n"
            "@ idx name idx_acload_t1 idx_watersource_t2 control_type e2w_coeff run_stat\n"
            f"# 1 e2w_1 {new_lid} 2 FLOW 0.002 1\n"
            "</AcE2Water>\n"
        )
        return ac_txt + fl_txt + coup_txt, {"ac": ac_meta, "fluid_kind": "water", "fluid": fl_meta}


# ---------------------------------------------------------------------------
# 4. 精确潮流真值求解与量测/极端扰动生成
# ---------------------------------------------------------------------------

def _solve_truth_and_extract_measurements(
    domain: str,
    e_path: Path,
    meta: Dict[str, Any],
    rng: np.random.Generator,
    scenario: str,
) -> Tuple[bool, float, List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """用 lfcore 求精确潮流真值，并返回原始量测列表和真值状态字典。"""
    t0 = time.perf_counter()
    lf_p = _lf_params()
    meas_rows: List[Dict[str, Any]] = []
    truth: Dict[str, np.ndarray] = {}

    if domain == "ac":
        ppc = build_ac_ppc_from_e_file(e_path)
        calc = ACPowerFlowCalc(ppc, parameters=lf_p, keep_node_objects=False, verbose=False)
        calc.prepare()
        rc = calc.run(result_mode="array")
        if rc != 0 or not bool(getattr(calc, "converged", rc == 0)):
            return False, time.perf_counter() - t0, [], {}
        bus_res = np.asarray(calc.result["bus"], dtype=np.float64)
        br_res = np.asarray(calc.result["branch"], dtype=np.float64)
        tx_res = np.asarray(calc.result.get("transformer", np.empty((0, 0))), dtype=np.float64)
        p_base = float(calc.ppc["base"]["p_base"])
        truth["ac_v_pu"] = bus_res[:, 2].copy()
        truth["ac_ang_deg"] = np.degrees(bus_res[:, 3]).copy()
        meas_rows.extend(_extract_ac_meas_rows(bus_res, br_res, tx_res, p_base, meta, scenario))
        return True, time.perf_counter() - t0, meas_rows, truth

    if domain == "dc":
        ppc = build_dc_ppc_from_e_file(e_path)
        calc = DCPowerFlowCalc(ppc, parameters=lf_p, keep_node_objects=False, verbose=False)
        calc.prepare()
        rc = calc.run(result_mode="array")
        if rc != 0 or not bool(getattr(calc, "converged", rc == 0)):
            return False, time.perf_counter() - t0, [], {}
        bus_res = np.asarray(calc.result["bus"], dtype=np.float64)
        br_res = np.asarray(calc.result["branch"], dtype=np.float64)
        p_base = float(calc.ppc["base"]["p_base"])
        truth["dc_v_pu"] = bus_res[:, 2].copy()
        meas_rows.extend(_extract_dc_meas_rows(bus_res, br_res, p_base, meta))
        return True, time.perf_counter() - t0, meas_rows, truth

    # hybrid / fluid / multi_energy 统一由 HybridPowerFlowCalc 求解
    net = _read_lf_network_from_file(e_path)
    hcalc = HybridPowerFlowCalc(net, parameters=lf_p, result_mode="array", verbose=False)
    rc = hcalc.run(result_mode="array")
    if rc != 0 or not bool(hcalc.converged):
        return False, time.perf_counter() - t0, [], {}

    if hcalc.ac_calc is not None:
        ac_res_dict = getattr(hcalc.ac_calc, "result", None) or hcalc.result.get("ac", {})
        bus_res = np.asarray(ac_res_dict["bus"], dtype=np.float64)
        br_res = np.asarray(ac_res_dict["branch"], dtype=np.float64)
        tx_res = np.asarray(ac_res_dict.get("transformer", np.empty((0, 0))), dtype=np.float64)
        p_base = float(hcalc.ac_calc.ppc["base"]["p_base"])
        truth["ac_v_pu"] = bus_res[:, 2].copy()
        truth["ac_ang_deg"] = np.degrees(bus_res[:, 3]).copy()
        ac_meta = meta["ac"] if "ac" in meta else meta
        meas_rows.extend(_extract_ac_meas_rows(bus_res, br_res, tx_res, p_base, ac_meta, scenario))

    if hcalc.dc_calc is not None:
        dc_res_dict = getattr(hcalc.dc_calc, "result", None) or hcalc.result.get("dc", {})
        bus_res = np.asarray(dc_res_dict["bus"], dtype=np.float64)
        br_res = np.asarray(dc_res_dict["branch"], dtype=np.float64)
        p_base = float(hcalc.dc_calc.ppc["base"]["p_base"])
        truth["dc_v_pu"] = bus_res[:, 2].copy()
        dc_meta = meta["dc"] if "dc" in meta else meta
        meas_rows.extend(_extract_dc_meas_rows(bus_res, br_res, p_base, dc_meta))

    # 换流器量测（hcalc.result['dcac'] 列为 [p_dc, p_ac, q_ac, i_dc, i_ac] 标幺值）
    if domain == "hybrid":
        p_base = float(hcalc.ac_calc.ppc["base"]["p_base"]) if hcalc.ac_calc is not None else 100.0
        dcac_arr = np.asarray(hcalc.result.get("dcac", np.empty((0, 0))), dtype=np.float64)
        conv_names = meta.get("conv_names", [])
        if dcac_arr.ndim == 2 and dcac_arr.shape[1] >= 3:
            for cidx in range(min(dcac_arr.shape[0], len(conv_names))):
                cname = conv_names[cidx]
                p_dc = float(dcac_arr[cidx, 0] * p_base)
                p_ac = float(dcac_arr[cidx, 1] * p_base)
                q_ac = float(dcac_arr[cidx, 2] * p_base)
                meas_rows.append({"dev_type": "DCACConverter", "dev_name": cname, "meas_type": "P_AC", "true_val": p_ac, "base_w": 2500.0, "sigma": 0.02 * p_base, "pu_scale": p_base, "group": f"conv_{cname}", "kind": "power"})
                meas_rows.append({"dev_type": "DCACConverter", "dev_name": cname, "meas_type": "Q_AC", "true_val": q_ac, "base_w": 2500.0, "sigma": 0.02 * p_base, "pu_scale": p_base, "group": f"conv_{cname}", "kind": "power"})
                meas_rows.append({"dev_type": "DCACConverter", "dev_name": cname, "meas_type": "P_DC", "true_val": p_dc, "base_w": 2500.0, "sigma": 0.02 * p_base, "pu_scale": p_base, "group": f"conv_{cname}", "kind": "power"})

    # 流体量测
    for fkey, fcalc in (hcalc.fluid_calcs or {}).items():
        fres = fcalc.lf_result
        fnet = fcalc.network
        prefix = fnet.prefix  # Gas / Heat / Hydro / Steam / Water
        p_arr = np.asarray(fres.arrays["node_pressure"], dtype=np.float64)
        f_arr = np.asarray(fres.arrays["edge_flow"], dtype=np.float64)
        truth[f"{fkey}_pressure"] = p_arr.copy()
        p_scale = max(float(np.median(np.abs(p_arr))), 1.0)
        f_scale = max(float(np.median(np.abs(f_arr))), 0.5)

        for i, nname in enumerate(fnet.node_name.tolist()):
            meas_rows.append({
                "dev_type": f"{prefix}Node",
                "dev_name": nname,
                "meas_type": "PRESSURE",
                "true_val": float(p_arr[i]),
                "base_w": 400.0 / (p_scale ** 2),
                "sigma": 0.005 * p_scale,
                "group": f"{fkey}_n_{i}",
                "kind": "potential",
                "node_idx": i,
            })
            if fkey == "heat":
                # 显式供回水节点：1..n_pairs 为供水，后半为回水
                ts = np.asarray(fres.arrays.get("node_supply_temperature", []), dtype=np.float64)
                tr = np.asarray(fres.arrays.get("node_return_temperature", []), dtype=np.float64)
                if ts.size > i and nname.startswith("hns_"):
                    meas_rows.append({
                        "dev_type": "HeatNode",
                        "dev_name": nname,
                        "meas_type": "T_SUPPLY",
                        "true_val": float(ts[i]),
                        "base_w": 16.0,
                        "sigma": 0.25,
                        "group": f"{fkey}_n_{i}",
                        "kind": "thermal",
                        "node_idx": i,
                    })
                elif tr.size > i and nname.startswith("hnr_"):
                    meas_rows.append({
                        "dev_type": "HeatNode",
                        "dev_name": nname,
                        "meas_type": "T_RETURN",
                        "true_val": float(tr[i]),
                        "base_w": 16.0,
                        "sigma": 0.25,
                        "group": f"{fkey}_n_{i}",
                        "kind": "thermal",
                        "node_idx": i,
                    })
            elif fkey == "steam":
                h_arr = np.asarray(fres.arrays.get("node_enthalpy", []), dtype=np.float64)
                if h_arr.size > i:
                    truth["steam_enthalpy"] = h_arr.copy()
                    meas_rows.append({
                        "dev_type": "SteamNode",
                        "dev_name": nname,
                        "meas_type": "ENTHALPY",
                        "true_val": float(h_arr[i]),
                        "base_w": 1.0,
                        "sigma": 1.0,
                        "group": f"{fkey}_n_{i}",
                        "kind": "thermal",
                        "node_idx": i,
                    })

        for i, ename in enumerate(fnet.edge_name.tolist()):
            ekind = str(fnet.edge_kind[i])
            if ekind == "pump":
                dtype = f"{prefix}Pump"
            elif ekind == "compressor":
                dtype = f"{prefix}Compressor"
            elif ekind == "valve":
                dtype = f"{prefix}Valve"
            else:
                dtype = f"{prefix}Pipe"
            mtype = "FLOW_FROM" if fkey in ("steam", "heat") else "FLOW"
            meas_rows.append({
                "dev_type": dtype,
                "dev_name": ename,
                "meas_type": mtype,
                "true_val": float(f_arr[i]),
                "base_w": 100.0 / (f_scale ** 2),
                "sigma": 0.015 * f_scale,
                "group": f"{fkey}_e_{i}",
                "kind": "flow",
                "edge_idx": i,
            })
            if dtype.endswith("Pipe") and fkey in ("gas", "hydro", "water", "steam", "heat"):
                meas_rows.append({
                    "dev_type": dtype,
                    "dev_name": ename,
                    "meas_type": "FLOW_TO",
                    "true_val": float(-f_arr[i]),
                    "base_w": 100.0 / (f_scale ** 2),
                    "sigma": 0.015 * f_scale,
                    "group": f"{fkey}_e_{i}",
                    "kind": "flow",
                    "edge_idx": i,
                })
        # 热网补充热负荷功率量测以提供足够冗余用于 BDR
        if fkey == "heat":
            load_h = np.asarray(fres.arrays.get("load_heat", []), dtype=np.float64)
            load_names = getattr(fnet, "load_name", None)
            if load_h.size and load_names is not None:
                h_scale = max(float(np.median(np.abs(load_h))), 10.0)
                for i, lname in enumerate(load_names.tolist()):
                    if i < load_h.size:
                        meas_rows.append({
                            "dev_type": "HeatLoad",
                            "dev_name": lname,
                            "meas_type": "HEAT",
                            "true_val": float(load_h[i]),
                            "base_w": 100.0 / (h_scale ** 2),
                            "sigma": 0.02 * h_scale,
                            "group": f"heat_ld_{i}",
                            "kind": "heat_power",
                            "node_idx": i + 1,
                        })

    return True, time.perf_counter() - t0, meas_rows, truth


def _extract_ac_meas_rows(
    bus_res: np.ndarray,
    br_res: np.ndarray,
    tx_res: np.ndarray,
    p_base: float,
    meta: Dict[str, Any],
    scenario: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n_bus = bus_res.shape[0]
    add_current = scenario in ("S05_extreme_elements", "S10_hell_combined")
    for i in range(n_bus):
        vbase_kv = float(bus_res[i, 1])
        v_kv = float(bus_res[i, 2] * vbase_kv)
        # 电侧 weight 作用在标幺残差上：w=10000 对应 σ_pu=0.01（约 1% 电压标幺误差）
        rows.append({
            "dev_type": "ACNode",
            "dev_name": f"bus_{i + 1}",
            "meas_type": "V",
            "true_val": v_kv,
            "base_w": 10000.0,
            "sigma": 0.01 * vbase_kv,
            "pu_scale": vbase_kv,
            "group": f"ac_n_{i}",
            "kind": "voltage",
            "node_idx": i,
        })
    br_names = meta.get("br_names", [f"br_{k + 1}" for k in range(br_res.shape[0])])
    for i in range(br_res.shape[0]):
        bname = br_names[i]
        for mtype, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            val = float(br_res[i, col] * p_base)
            # w=2500 对应 σ_pu=0.02（100 MVA 基准下 σ_P = 2.0 MW）
            rows.append({
                "dev_type": "ACBranch",
                "dev_name": bname,
                "meas_type": mtype,
                "true_val": val,
                "base_w": 2500.0,
                "sigma": 0.02 * p_base,
                "pu_scale": p_base,
                "group": f"ac_br_{i}",
                "kind": "power",
                "edge_idx": i,
            })
        if add_current and i % 3 == 0:
            i_from_pu = float(br_res[i, 9]) if br_res.shape[1] > 9 else 0.0
            i_bus = int(br_res[i, 1]) - 1
            vbase_kv = float(bus_res[i_bus, 1]) if 0 <= i_bus < n_bus else 110.0
            i_base = p_base / (math.sqrt(3.0) * vbase_kv)
            i_ka = i_from_pu * i_base
            if math.isfinite(i_ka) and i_ka >= 0.0:
                rows.append({
                    "dev_type": "ACBranch",
                    "dev_name": bname,
                    "meas_type": "I_FROM",
                    "true_val": i_ka,
                    "base_w": 2500.0,
                    "sigma": 0.02 * i_base,
                    "pu_scale": i_base,
                    "group": f"ac_br_{i}",
                    "kind": "current",
                    "edge_idx": i,
                })
    tx_names = meta.get("tx_names", [])
    if tx_res.size > 0 and tx_names:
        from model.ac_array_model import TRANSFORMER_COLS as TC
        for i in range(min(tx_res.shape[0], len(tx_names))):
            tname = tx_names[i]
            for mtype, col in (
                ("P_FROM", TC["i_p"]),
                ("Q_FROM", TC["i_q"]),
                ("P_TO", TC["j_p"]),
                ("Q_TO", TC["j_q"]),
            ):
                val = float(tx_res[i, col] * p_base)
                rows.append({
                    "dev_type": "ACTransformer",
                    "dev_name": tname,
                    "meas_type": mtype,
                    "true_val": val,
                    "base_w": 2500.0,
                    "sigma": 0.02 * p_base,
                    "pu_scale": p_base,
                    "group": f"ac_tx_{i}",
                    "kind": "power",
                    "edge_idx": i,
                })
    return rows


def _extract_dc_meas_rows(
    bus_res: np.ndarray,
    br_res: np.ndarray,
    p_base: float,
    meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(bus_res.shape[0]):
        vbase_kv = float(bus_res[i, 1])
        v_kv = float(bus_res[i, 2] * vbase_kv)
        rows.append({
            "dev_type": "DCNode",
            "dev_name": f"dcbus_{i + 1}",
            "meas_type": "V",
            "true_val": v_kv,
            "base_w": 10000.0,
            "sigma": 0.01 * vbase_kv,
            "pu_scale": vbase_kv,
            "group": f"dc_n_{i}",
            "kind": "voltage",
            "node_idx": i,
        })
    br_names = meta.get("br_names", [f"dcbr_{k + 1}" for k in range(br_res.shape[0])])
    for i in range(br_res.shape[0]):
        bname = br_names[i]
        for mtype, col in (("P_FROM", 5), ("P_TO", 6)):
            val = float(br_res[i, col] * p_base)
            rows.append({
                "dev_type": "DCBranch",
                "dev_name": bname,
                "meas_type": mtype,
                "true_val": val,
                "base_w": 2500.0,
                "sigma": 0.02 * p_base,
                "pu_scale": p_base,
                "group": f"dc_br_{i}",
                "kind": "power",
                "edge_idx": i,
            })
    return rows


def _apply_scenario_perturbations_and_write_meas(
    meas_rows: List[Dict[str, Any]],
    m_path: Path,
    rng: np.random.Generator,
    *,
    scenario: str,
    domain: str,
) -> Tuple[int, Set[int], bool]:
    """根据极端场景施加稀疏化、病态权重、噪声与坏数据注入，写出 .meas 文件。

    返回 (写入量测条数, 注入坏数据 idx 集合, 是否开启 BDR)。
    """
    rows = [dict(r) for r in meas_rows]

    # 1) 稀疏化 / 不可观测裁剪
    if scenario == "S06_sparse_observability":
        # 保留参考节点电压/压力 + 删减 40%~50% 的其余量测，形成低冗余盲区
        kept = []
        for idx, r in enumerate(rows):
            if r.get("node_idx", -1) == 0 and r["kind"] in ("voltage", "potential", "thermal"):
                kept.append(r)
                continue
            drop_p = 0.48 if r["kind"] in ("power", "flow") else 0.35
            if rng.random() >= drop_p:
                kept.append(r)
        if len(kept) >= 4:
            rows = kept
    elif scenario == "S07_unobservable_diag":
        # 刻意抹掉尾部 ~35% 节点的全部电压/压力/温度/关联支路量测，确保裸量测严格不可观测
        max_n = max((int(r.get("node_idx", 0)) for r in rows), default=3)
        cut_n = max(1, int(max_n * 0.60))
        max_e = max((int(r.get("edge_idx", 0)) for r in rows), default=3)
        cut_e = max(1, int(max_e * 0.50))
        kept = []
        for r in rows:
            if "node_idx" in r and int(r["node_idx"]) > cut_n:
                continue
            if "edge_idx" in r and int(r["edge_idx"]) > cut_e:
                continue
            kept.append(r)
        if len(kept) >= 2:
            rows = kept
    elif scenario == "S10_hell_combined":
        # 轻度稀疏（删 20% 支路量测），保持足够冗余以测试复合 BDR
        kept = []
        for r in rows:
            if r["kind"] in ("power", "flow") and rng.random() < 0.20:
                continue
            kept.append(r)
        if len(kept) >= 6:
            rows = kept

    # 2) 权重与高斯噪声（严格对齐标幺/物理尺度，使 1σ = pu_scale / sqrt(w)）
    for r in rows:
        w = float(r["base_w"])
        pu_scale = float(r.get("pu_scale", 1.0))
        sig_phys = pu_scale / math.sqrt(max(w, 1e-12))
        if scenario == "S02_ill_weights_noise":
            # 极端病态权重比（最高 1e5~1e6 跨度）+ 强但受控的高斯噪声（零坏数据，测试抗误报）
            if r["kind"] in ("voltage", "potential"):
                w *= float(rng.uniform(200.0, 800.0))
            else:
                w *= float(rng.uniform(0.002, 0.01))
            w = max(w, 1e-4)
            sig_eff = pu_scale / math.sqrt(w)
            noise = float(np.clip(rng.normal(0.0, 0.85 * sig_eff), -2.0 * sig_eff, 2.0 * sig_eff))
            r["weight"] = w
            r["value"] = float(r["true_val"]) + noise
            r["sigma"] = sig_eff
        elif scenario == "S10_hell_combined":
            if r["kind"] in ("voltage", "potential"):
                w *= 20.0
            else:
                w *= 0.25
            w = max(w, 1e-3)
            sig_eff = pu_scale / math.sqrt(w)
            r["weight"] = w
            r["value"] = float(r["true_val"]) + float(np.clip(rng.normal(0.0, 0.30 * sig_eff), -1.2 * sig_eff, 1.2 * sig_eff))
            r["sigma"] = sig_eff
        else:
            r["weight"] = max(w, 1e-3)
            r["sigma"] = sig_phys
            r["value"] = float(r["true_val"]) + float(np.clip(rng.normal(0.0, 0.25 * sig_phys), -1.0 * sig_phys, 1.0 * sig_phys))

    # 避免把物理非负量测（电压/压力/电流/焓）加噪声加到负值
    for r in rows:
        if r["kind"] in ("voltage", "potential", "current"):
            if r["true_val"] > 0 and r["value"] <= 0:
                r["value"] = max(1e-4, float(r["true_val"]) * 0.5)

    # 3) 坏数据注入（精确记录 ground truth idx，保持在物理量程内以便考验统计 BDR，
    #    同时在 S03/S10 中少量注入越界超级粗差考验 Prefilter+BDR 全链路）
    injected_bad_ids: Set[int] = set()
    bdr_enabled = scenario in (
        "S02_ill_weights_noise",
        "S03_extreme_gross_bdr",
        "S04_clustered_leverage_bdr",
        "S05_extreme_elements",
        "S10_hell_combined",
    )

    # 挑选可冗余检验的候选行（优先支路功率/流量与非参考节点电压/压力）
    def _is_good_bdr_candidate(r: Dict[str, Any]) -> bool:
        if r.get("node_idx", -1) == 0:
            return False
        if r["kind"] == "thermal":
            return False  # 热网温度单点直测常为关键量测
        return True

    cand_indices = [i for i, r in enumerate(rows) if _is_good_bdr_candidate(r)]
    if scenario == "S03_extreme_gross_bdr" and cand_indices:
        n_bad = min(max(1, int(round(len(rows) * 0.025))), 6, max(1, len(cand_indices) // 6))
        chosen = rng.choice(cand_indices, size=n_bad, replace=False).tolist()
        for k, ci in enumerate(chosen):
            r = rows[ci]
            _inject_single_bad_value(r, rng, severe=(k == 0), domain=domain)
            injected_bad_ids.add(ci + 1)
    elif scenario == "S04_clustered_leverage_bdr" and cand_indices:
        # 成簇坏数据：同一 group（同支路 P/Q 或同母线相邻）注入 2~3 个强相关坏数据
        by_group: Dict[str, List[int]] = {}
        for ci in cand_indices:
            g = str(rows[ci].get("group", ""))
            by_group.setdefault(g, []).append(ci)
        multi_groups = [idxs for idxs in by_group.values() if len(idxs) >= 2]
        chosen: List[int] = []
        if multi_groups:
            g_pick = multi_groups[int(rng.integers(0, len(multi_groups)))]
            chosen.extend(g_pick[: min(3, len(g_pick))])
            # 若样本较大，再选第二个簇
            if len(rows) >= 80 and len(multi_groups) >= 2:
                g_pick2 = multi_groups[int(rng.integers(0, len(multi_groups)))]
                for x in g_pick2[:2]:
                    if x not in chosen:
                        chosen.append(x)
        else:
            n_bad = min(2, max(1, len(cand_indices) // 6))
            chosen = rng.choice(cand_indices, size=n_bad, replace=False).tolist()
        for ci in chosen:
            _inject_single_bad_value(rows[ci], rng, severe=False, domain=domain)
            injected_bad_ids.add(ci + 1)
    elif scenario == "S05_extreme_elements" and cand_indices:
        # 一半样本注入 1~2 个坏数据，一半不注入
        if rng.random() < 0.5:
            n_bad = min(2, max(1, len(cand_indices) // 10))
            chosen = rng.choice(cand_indices, size=n_bad, replace=False).tolist()
            for ci in chosen:
                _inject_single_bad_value(rows[ci], rng, severe=False, domain=domain)
                injected_bad_ids.add(ci + 1)
    elif scenario == "S10_hell_combined" and cand_indices:
        n_bad = min(max(2, int(round(len(rows) * 0.025))), 5, max(1, len(cand_indices) // 6))
        chosen = rng.choice(cand_indices, size=n_bad, replace=False).tolist()
        for k, ci in enumerate(chosen):
            _inject_single_bad_value(rows[ci], rng, severe=(k == 0), domain=domain)
            injected_bad_ids.add(ci + 1)

    # 写出 .meas
    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx, r in enumerate(rows, 1):
        mlines.append(
            f"# {idx} m_{idx} {r['dev_type']} {r['dev_name']} {r['meas_type']} "
            f"{float(r['weight']):.8g} 1 {float(r['value']):.10g}"
        )
    mlines.append("</Measurement>\n")
    m_path.write_text("\n".join(mlines), encoding="utf-8")
    return len(rows), injected_bad_ids, bdr_enabled


def _inject_single_bad_value(r: Dict[str, Any], rng: np.random.Generator, *, severe: bool, domain: str) -> None:
    """向单条量测注入强可区分粗差（25σ~90σ），保持在合法预过滤量程内以考验 BDR 统计能力。"""
    tv = float(r["true_val"])
    pu_scale = float(r.get("pu_scale", 1.0))
    sig = max(float(r["sigma"]), pu_scale / math.sqrt(max(float(r["weight"]), 1e-6)))
    kind = r["kind"]
    sign = 1.0 if rng.random() < 0.5 else -1.0
    mult = float(rng.uniform(40.0, 90.0)) if severe else float(rng.uniform(22.0, 50.0))
    if kind == "voltage":
        # 基准 110kV / 100kV，注入 ±22%~±40% 明显电压粗差（确保在 [0.1, 1.9] pu 预过滤安全区内）
        delta = max(0.22 * pu_scale, min(0.42 * pu_scale, mult * sig))
        if tv - delta < 0.35 * pu_scale:
            sign = 1.0
        if tv + delta > 1.75 * pu_scale:
            sign = -1.0
        r["value"] = tv + sign * delta
    elif kind == "potential":
        # 流体压力保持正值但显著偏离（±28%~±55%）
        frac = float(rng.uniform(0.35, 0.55)) if severe else float(rng.uniform(0.26, 0.45))
        if sign < 0 and tv * (1.0 - frac) < 0.15:
            sign = 1.0
        r["value"] = tv * (1.0 + sign * frac)
    elif kind == "current":
        r["value"] = max(0.05, tv + abs(mult * sig) + 0.35 * max(tv, 0.2 * pu_scale))
    else:
        # 功率/流量/热功率：强偏置（至少 22σ）
        delta = max(mult * sig, 0.8 * max(abs(tv), 0.3 * pu_scale))
        r["value"] = tv + sign * delta


# ---------------------------------------------------------------------------
# 5. 状态估计执行与四维指标提取
# ---------------------------------------------------------------------------

def _collect_estimator_diagnostics(
    est: HybridStateEstimator,
    domain: str,
    truth: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """统一抽取电侧/流体侧/多能耦合状态估计的收敛、可观测、坏数据与精度指标。"""
    me_res = getattr(est, "multi_energy_result", None)
    e_res = getattr(est, "estimate_result", None)
    me_est = getattr(est, "multi_energy_estimate_result", None)

    # 1. 收敛性与可观测性
    if me_res is not None:
        converged = bool(me_res.converged)
        observable = bool(me_res.observable)
    elif e_res is not None:
        converged = bool(e_res.converged)
        observable = bool(e_res.observability.observable) if e_res.observability is not None else False
    else:
        converged = False
        observable = False

    # 2. 秩、状态数、迭代次数、目标函数
    rank = 0
    state_count = 0
    iterations = 0
    total_iterations = 0
    bdr_rounds = 0
    objective = float("nan")
    pseudo_added = int(getattr(est, "targeted_observability_pseudo_count", 0) or 0)

    # 多能联合结果优先
    if me_est is not None:
        obs_m = getattr(me_est, "observability", None)
        if obs_m is not None:
            rank = int(obs_m.rank)
            state_count = int(obs_m.state_count)
        iterations = int(getattr(me_est, "iterations", 0) or 0)
        total_iterations = int(getattr(me_est, "total_iterations", iterations) or iterations)
        bdr_rounds = int(getattr(me_est, "bdr_rounds", 1) or 1)
        objective = float(getattr(me_est, "objective", float("nan")))
    elif e_res is not None:
        obs_e = getattr(e_res, "observability", None) or getattr(est, "observability_result", None)
        if obs_e is not None:
            rank = int(obs_e.rank)
            state_count = int(obs_e.state_count)
        iterations = int(getattr(e_res, "iterations", 0) or 0)
        total_iterations = int(getattr(e_res, "total_iterations", iterations) or iterations)
        bdr_rounds = int(getattr(e_res, "bdr_rounds", 1) or 1)
        objective = float(getattr(e_res, "objective", float("nan")))
    elif est.fluid_estimators:
        for fest in est.fluid_estimators.values():
            fres = getattr(fest, "result", None)
            if fres is not None:
                obs_f = getattr(fres, "observability", None)
                if obs_f is not None:
                    rank += int(obs_f.rank)
                    state_count += int(obs_f.state_count)
                iterations = max(iterations, int(getattr(fres, "iterations", 0) or 0))
                total_iterations += int(getattr(fres, "total_iterations", getattr(fres, "iterations", 0)) or 0)
                bdr_rounds = max(bdr_rounds, int(getattr(fres, "bdr_rounds", 1) or 1))
                objective = float(getattr(fres, "objective", float("nan")))
            pseudo_added += int(getattr(fest, "targeted_observability_pseudo_count", 0) or 0)

    # 补充子估计器的定向伪量测计数
    delegate = getattr(est, "_delegate", lambda: None)()
    if delegate is not None:
        pseudo_added = max(pseudo_added, int(getattr(delegate, "targeted_observability_pseudo_count", 0) or 0))

    # 3. BDR 剔除与预过滤拦截的原始量测 idx 集合
    removed_ids: Set[int] = set()
    for item in getattr(est, "removed_bad_data", ()) or ():
        m = getattr(item, "measurement", None)
        if m is not None and getattr(m, "idx", None) is not None:
            removed_ids.add(int(m.idx))
    if delegate is not None:
        for item in getattr(delegate, "removed_bad_data", ()) or ():
            m = getattr(item, "measurement", None)
            if m is not None and getattr(m, "idx", None) is not None:
                removed_ids.add(int(m.idx))
    for fest in (getattr(est, "fluid_estimators", None) or {}).values():
        for item in getattr(fest, "removed_bad_data", ()) or ():
            m = getattr(item, "measurement", None)
            if m is not None and getattr(m, "idx", None) is not None:
                removed_ids.add(int(m.idx))

    prefiltered_ids: Set[int] = set()
    # 检查主表/委托表/流体表上被预过滤置为无效的原始量测
    tables_to_scan = []
    for obj in (est, delegate, *(getattr(est, "fluid_estimators", None) or {}).values()):
        if obj is None:
            continue
        for attr in ("measurements", "raw_measurements", "_raw_measurements"):
            seq = getattr(obj, attr, None)
            if seq is not None:
                tables_to_scan.append(seq)
                break
    for seq in tables_to_scan:
        try:
            for m in seq:
                reason = str(getattr(m, "prefilter_reason", "") or "")
                st = int(getattr(m, "status", 0))
                if reason or (st == MEAS_STATUS_INVALID and not bool(getattr(m, "valid", True))):
                    midx = getattr(m, "idx", None)
                    if midx is not None and int(midx) > 0:
                        prefiltered_ids.add(int(midx))
        except Exception:
            pass
    prefiltered_ids -= removed_ids

    # 4. 相对精确潮流真值的状态误差（直接从估计状态向量 x 解包，避免 result_mode='none' 未写回 ppc）
    rel_errs: List[float] = []
    ang_errs: List[float] = []
    try:
        x_elec = None
        if e_res is not None and getattr(e_res, "x", None) is not None and np.asarray(e_res.x).size > 0:
            x_elec = np.asarray(e_res.x, dtype=np.float64)
        elif me_est is not None and getattr(me_est, "x", None) is not None:
            e_sl = getattr(est, "electric_state_slice", None)
            if e_sl is not None:
                x_elec = np.asarray(me_est.x[e_sl], dtype=np.float64)

        if "ac_v_pu" in truth:
            ac_sub = delegate if domain == "ac" else getattr(est, "_ac_sub_estimator", None)
            if ac_sub is not None and x_elec is not None:
                x_ac = x_elec if domain == "ac" else x_elec[: int(getattr(est, "ac_n_state", ac_sub.n_state))]
                if x_ac.size == int(ac_sub.n_state):
                    th_rad, v_pu = ac_sub._unpack_state(x_ac)
                    if v_pu.size == truth["ac_v_pu"].size:
                        rel = np.abs(v_pu - truth["ac_v_pu"]) / np.maximum(np.abs(truth["ac_v_pu"]), 1e-6)
                        rel_errs.extend(rel.tolist())
                    if th_rad.size == truth["ac_ang_deg"].size:
                        ang_deg = np.degrees(th_rad)
                        d_ang = ang_deg - truth["ac_ang_deg"]
                        d_ang = (d_ang - d_ang[0] + 180.0) % 360.0 - 180.0
                        ang_errs.extend(np.abs(d_ang).tolist())

        if "dc_v_pu" in truth:
            dc_sub = delegate if domain == "dc" else getattr(est, "_dc_sub_estimator", None)
            if dc_sub is not None and x_elec is not None:
                if domain == "dc":
                    x_dc = x_elec
                else:
                    ac_n = int(getattr(est, "ac_n_state", 0))
                    dc_n = int(getattr(est, "dc_n_state", dc_sub.n_state))
                    x_dc = x_elec[ac_n : ac_n + dc_n]
                if x_dc.size == int(dc_sub.n_state):
                    v_dc = dc_sub._unpack_state(x_dc)[0]
                    if v_dc.size == truth["dc_v_pu"].size:
                        rel = np.abs(v_dc - truth["dc_v_pu"]) / np.maximum(np.abs(truth["dc_v_pu"]), 1e-6)
                        rel_errs.extend(rel.tolist())

        for fkey, fest in (getattr(est, "fluid_estimators", None) or {}).items():
            tkey = f"{fkey}_pressure"
            if tkey in truth:
                p_est = None
                if me_est is not None and getattr(est, "fluid_state_slices", None) and fkey in est.fluid_state_slices:
                    fx = np.asarray(me_est.x[est.fluid_state_slices[fkey]], dtype=np.float64)
                    if fx.size >= fest.n_potential:
                        p_est = np.maximum(fx[: fest.n_potential], 1e-12) ** (1.0 / fest.network.potential_power)
                if p_est is None:
                    p_est = np.asarray(getattr(fest.network, "node_pressure", []), dtype=np.float64)
                if p_est.size == truth[tkey].size:
                    rel = np.abs(p_est - truth[tkey]) / np.maximum(np.abs(truth[tkey]), 1e-6)
                    rel_errs.extend(rel.tolist())
    except Exception:
        pass

    err_arr = np.asarray(rel_errs, dtype=np.float64) if rel_errs else np.array([float("nan")])
    ang_arr = np.asarray(ang_errs, dtype=np.float64) if ang_errs else np.array([0.0])

    return {
        "converged": converged,
        "observable": observable,
        "rank": rank,
        "state_count": state_count,
        "iterations": iterations,
        "total_iterations": total_iterations,
        "bdr_rounds": bdr_rounds,
        "objective": objective,
        "pseudo_added": pseudo_added,
        "removed_ids": removed_ids,
        "prefiltered_ids": prefiltered_ids,
        "state_rel_err_max": float(np.nanmax(err_arr)) if err_arr.size else float("nan"),
        "state_rel_err_rms": float(np.sqrt(np.nanmean(err_arr ** 2))) if err_arr.size else float("nan"),
        "angle_err_deg_max": float(np.nanmax(ang_arr)) if ang_arr.size else 0.0,
    }


def _probe_raw_observability(e_path: Path, m_path: Path) -> Tuple[Optional[bool], int]:
    """针对 S07 场景，关闭伪量测补盲，探测裸量测是否被正确诊断为不可观测。"""
    from model.meas_model import MEAS_STATUS_PSEUDO, measurement_table_status_code
    from secore.se_array_plan import take_measurement_view

    params_no_pseudo = _se_params(flat_start=True, max_iter=10, targeted_pseudo_max=0)
    est0 = HybridStateEstimator(e_file=e_path, meas_file=m_path, parameters=params_no_pseudo, auto_prepare=False)
    est0._add_pseudo_power_measurements = lambda *a, **kw: 0  # type: ignore[method-assign]
    est0._add_required_missing_pseudo_measurements = lambda *a, **kw: 0  # type: ignore[method-assign]
    est0.prepare()

    def _filter_non_pseudo(am):
        tab = getattr(am, "table", None)
        if tab is not None:
            st = measurement_table_status_code(tab)
            keep = np.flatnonzero(st != MEAS_STATUS_PSEUDO)
            return take_measurement_view(am, keep)
        return [m for m in am if int(getattr(m, "status", 0)) != MEAS_STATUS_PSEUDO]

    delegate = getattr(est0, "_delegate", lambda: None)()
    if delegate is not None:
        raw_only = _filter_non_pseudo(delegate.active_measurements)
        obs = delegate.observability_analysis(measurements=raw_only)
        return bool(obs.observable), int(obs.rank)
    if est0.fluid_estimators and getattr(est0, "_ac_sub_estimator", None) is None and getattr(est0, "_dc_sub_estimator", None) is None:
        all_obs = True
        tot_rank = 0
        for fest in est0.fluid_estimators.values():
            obs = fest.analyze_observability(add_pseudo=False)
            all_obs = all_obs and bool(obs.observable)
            tot_rank += int(obs.rank)
        return all_obs, tot_rank
    if est0.fluid_estimators:
        obs = est0._multi_energy_observability_analysis()
        return bool(obs.observable), int(obs.rank)
    raw_only = _filter_non_pseudo(est0.active_measurements)
    obs = est0.observability_analysis(measurements=raw_only)
    return bool(obs.observable), int(obs.rank)


def run_single_sample(spec: SampleSpec, dump_dir: Optional[str] = None) -> SampleRecord:
    """生成并运行单个极端样本，返回完整四维性能指标记录。"""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(spec.seed)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"se1000_{spec.sample_id:04d}_"))
    try:
        e_path = tmp_dir / f"case_{spec.sample_id:04d}.e"
        m_path = tmp_dir / f"case_{spec.sample_id:04d}.meas"

        # 1) 生成模型并用潮流验证物理真值（若重载超鼻点自动回退负荷系数直至逼近潮流极限收敛）
        init_load_scale = 2.4 if spec.scenario in ("S01_heavy_flat", "S10_hell_combined") else 1.0
        init_perturb = spec.scenario == "S09_adverse_init"
        lf_ok = False
        lf_time = 0.0
        meas_rows: List[Dict[str, Any]] = []
        truth: Dict[str, np.ndarray] = {}
        meta: Dict[str, Any] = {}
        n_nodes_actual = spec.n_nodes_target

        load_scale = init_load_scale
        for attempt in range(6):
            local_rng = np.random.default_rng(spec.seed + attempt * 31)
            if spec.domain == "ac":
                edges = _build_edges(spec.n_nodes_target, spec.topology_kind, local_rng)
                e_txt, meta = _ac_e_text(spec.n_nodes_target, edges, local_rng, scenario=spec.scenario, load_scale=load_scale, v_init_perturb=init_perturb)
                n_nodes_actual = spec.n_nodes_target
            elif spec.domain == "dc":
                edges = _build_edges(spec.n_nodes_target, spec.topology_kind, local_rng)
                e_txt, meta = _dc_e_text(spec.n_nodes_target, edges, local_rng, scenario=spec.scenario, load_scale=load_scale, v_init_perturb=init_perturb)
                n_nodes_actual = spec.n_nodes_target
            elif spec.domain == "hybrid":
                n_ac = max(6, int(round(spec.n_nodes_target * 0.62)))
                n_dc = max(5, spec.n_nodes_target - n_ac)
                e_txt, meta = _hybrid_e_text(n_ac, n_dc, local_rng, scenario=spec.scenario, load_scale=load_scale, init_perturb=init_perturb)
                n_nodes_actual = n_ac + n_dc
            elif spec.domain == "heat":
                n_pairs = max(4, spec.n_nodes_target // 2)
                e_txt, meta = _heat_e_text(n_pairs, local_rng, scenario=spec.scenario, load_scale=load_scale, init_perturb=init_perturb)
                n_nodes_actual = 2 * n_pairs
            elif spec.domain in ("gas", "hydro", "steam", "water"):
                edges = _build_edges(spec.n_nodes_target, spec.topology_kind, local_rng)
                e_txt, meta = _fluid_simple_e_text(spec.domain, spec.n_nodes_target, edges, local_rng, scenario=spec.scenario, load_scale=load_scale, init_perturb=init_perturb)
                n_nodes_actual = spec.n_nodes_target
            else:  # multi_energy
                fkind = "gas" if (spec.sample_id % 2 == 0) else "water"
                n_ac = max(6, int(round(spec.n_nodes_target * 0.55)))
                n_fl = max(6, spec.n_nodes_target - n_ac)
                e_txt, meta = _multi_energy_e_text(n_ac, n_fl, fkind, local_rng, scenario=spec.scenario, load_scale=load_scale, init_perturb=init_perturb)
                n_nodes_actual = n_ac + n_fl

            e_path.write_text(e_txt, encoding="utf-8")
            lf_ok, lf_time, meas_rows, truth = _solve_truth_and_extract_measurements(
                spec.domain, e_path, meta, local_rng, spec.scenario
            )
            if lf_ok and meas_rows:
                break
            load_scale *= 0.62

        if not lf_ok or not meas_rows:
            return SampleRecord(
                sample_id=spec.sample_id, seed=spec.seed, domain=spec.domain, scenario=spec.scenario,
                scale_tier=spec.scale_tier, topology_kind=spec.topology_kind, n_nodes=n_nodes_actual,
                n_states=0, n_meas_raw=0, redundancy_raw=0.0, lf_converged=False, lf_time_s=lf_time,
                raw_obs_expected=(spec.scenario != "S07_unobservable_diag"), raw_observable=None, raw_rank=0,
                final_observable=False, final_rank=0, pseudo_added=0,
                se_converged=False, se_iterations=0, se_total_iterations=0, se_bdr_rounds=0,
                se_objective=float("nan"), state_rel_err_max=float("nan"), state_rel_err_rms=float("nan"),
                angle_err_deg_max=float("nan"), bdr_enabled=False, n_injected_bad=0, n_removed_bdr=0,
                n_prefiltered_raw=0, tp_bdr=0, fp_bdr=0, fn_bdr=0, tp_total=0, fp_total=0, fn_total=0,
                se_prepare_time_s=0.0, se_run_time_s=0.0, se_total_time_s=0.0,
                error="LF truth failed to converge after backoff",
            )

        # 2) 施加场景扰动并生成 .meas
        n_meas_raw, injected_bad_ids, bdr_enabled = _apply_scenario_perturbations_and_write_meas(
            meas_rows, m_path, rng, scenario=spec.scenario, domain=spec.domain
        )

        # 3) 对 S07 额外执行裸可观测性诊断探测（不加伪量测）
        raw_obs: Optional[bool] = None
        raw_rank = 0
        if spec.scenario == "S07_unobservable_diag":
            try:
                raw_obs, raw_rank = _probe_raw_observability(e_path, m_path)
            except Exception:
                raw_obs = None

        # 4) 执行完整状态估计主流程
        flat_start = (spec.scenario != "S09_adverse_init")
        se_params = _se_params(
            flat_start=flat_start,
            max_iter=100,
            bad_threshold=3.5,
            targeted_pseudo_max=max(300, n_nodes_actual * 4),
        )
        t_prep0 = time.perf_counter()
        est = HybridStateEstimator(
            e_file=e_path,
            meas_file=m_path,
            parameters=se_params,
            flat_start=flat_start,
            auto_prepare=False,
        )
        est.prepare()
        t_prep = time.perf_counter() - t_prep0

        t_run0 = time.perf_counter()
        est.run(
            result_mode="none",
            remove_bad_data=bdr_enabled,
            skip_bad_data=not bdr_enabled,
            bad_threshold=se_params.bad_threshold,
            verbose=False,
        )
        t_run = time.perf_counter() - t_run0

        diag = _collect_estimator_diagnostics(est, spec.domain, truth)
        removed_ids: Set[int] = diag["removed_ids"]
        prefiltered_ids: Set[int] = diag["prefiltered_ids"]
        # 仅统计属于原始写入量测集合 [1..n_meas_raw] 的 idx
        removed_raw = {i for i in removed_ids if 1 <= i <= n_meas_raw}
        pref_raw = {i for i in prefiltered_ids if 1 <= i <= n_meas_raw}
        total_caught = removed_raw | pref_raw

        tp_bdr = len(removed_raw & injected_bad_ids)
        fp_bdr = len(removed_raw - injected_bad_ids)
        fn_bdr = len(injected_bad_ids - removed_raw)

        tp_tot = len(total_caught & injected_bad_ids)
        fp_tot = len(total_caught - injected_bad_ids)
        fn_tot = len(injected_bad_ids - total_caught)

        n_states = int(diag["state_count"])
        red = float(n_meas_raw / max(1, n_states)) if n_states > 0 else 0.0

        rec = SampleRecord(
            sample_id=spec.sample_id,
            seed=spec.seed,
            domain=spec.domain,
            scenario=spec.scenario,
            scale_tier=spec.scale_tier,
            topology_kind=spec.topology_kind,
            n_nodes=n_nodes_actual,
            n_states=n_states,
            n_meas_raw=n_meas_raw,
            redundancy_raw=red,
            lf_converged=True,
            lf_time_s=lf_time,
            raw_obs_expected=(spec.scenario != "S07_unobservable_diag"),
            raw_observable=raw_obs,
            raw_rank=raw_rank,
            final_observable=bool(diag["observable"]),
            final_rank=int(diag["rank"]),
            pseudo_added=int(diag["pseudo_added"]),
            se_converged=bool(diag["converged"]),
            se_iterations=int(diag["iterations"]),
            se_total_iterations=int(diag["total_iterations"]),
            se_bdr_rounds=int(diag["bdr_rounds"]),
            se_objective=float(diag["objective"]),
            state_rel_err_max=float(diag["state_rel_err_max"]),
            state_rel_err_rms=float(diag["state_rel_err_rms"]),
            angle_err_deg_max=float(diag["angle_err_deg_max"]),
            bdr_enabled=bdr_enabled,
            n_injected_bad=len(injected_bad_ids),
            n_removed_bdr=len(removed_raw),
            n_prefiltered_raw=len(pref_raw),
            tp_bdr=tp_bdr,
            fp_bdr=fp_bdr,
            fn_bdr=fn_bdr,
            tp_total=tp_tot,
            fp_total=fp_tot,
            fn_total=fn_tot,
            se_prepare_time_s=t_prep,
            se_run_time_s=t_run,
            se_total_time_s=t_prep + t_run,
            notes=f"load_scale={load_scale:.2f}",
        )

        # 若失败则按需留档复现文件
        if dump_dir and (not rec.se_converged or (rec.n_injected_bad > 0 and rec.fn_total > 0) or (rec.bdr_enabled and rec.n_injected_bad == 0 and rec.fp_bdr > 0)):
            dd = Path(dump_dir)
            dd.mkdir(parents=True, exist_ok=True)
            tag = f"s{spec.sample_id:04d}_{spec.domain}_{spec.scenario}"
            shutil.copy2(e_path, dd / f"{tag}.e")
            shutil.copy2(m_path, dd / f"{tag}.meas")
        return rec
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        if dump_dir:
            dd = Path(dump_dir)
            dd.mkdir(parents=True, exist_ok=True)
            (dd / f"s{spec.sample_id:04d}_{spec.domain}_{spec.scenario}.err.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            for fn in (f"case_{spec.sample_id:04d}.e", f"case_{spec.sample_id:04d}.meas"):
                p = tmp_dir / fn
                if p.exists():
                    shutil.copy2(p, dd / f"s{spec.sample_id:04d}_{spec.domain}_{spec.scenario}{p.suffix}")
        return SampleRecord(
            sample_id=spec.sample_id, seed=spec.seed, domain=spec.domain, scenario=spec.scenario,
            scale_tier=spec.scale_tier, topology_kind=spec.topology_kind, n_nodes=spec.n_nodes_target,
            n_states=0, n_meas_raw=0, redundancy_raw=0.0, lf_converged=False, lf_time_s=0.0,
            raw_obs_expected=(spec.scenario != "S07_unobservable_diag"), raw_observable=None, raw_rank=0,
            final_observable=False, final_rank=0, pseudo_added=0,
            se_converged=False, se_iterations=0, se_total_iterations=0, se_bdr_rounds=0,
            se_objective=float("nan"), state_rel_err_max=float("nan"), state_rel_err_rms=float("nan"),
            angle_err_deg_max=float("nan"), bdr_enabled=False, n_injected_bad=0, n_removed_bdr=0,
            n_prefiltered_raw=0, tp_bdr=0, fp_bdr=0, fn_bdr=0, tp_total=0, fp_total=0, fn_total=0,
            se_prepare_time_s=0.0, se_run_time_s=0.0, se_total_time_s=0.0,
            error=err_msg,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. 统计汇总与串行效率标定
# ---------------------------------------------------------------------------

def _pct(arr: Sequence[float], q: float) -> float:
    vals = [float(x) for x in arr if x is not None and math.isfinite(float(x))]
    if not vals:
        return float("nan")
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def summarize_records(records: List[SampleRecord], wall_time_s: float) -> Dict[str, Any]:
    def _agg(sub: List[SampleRecord]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"count": 0}
        lf_ok = [r for r in sub if r.lf_converged]
        n_valid = len(lf_ok)
        conv = [r for r in lf_ok if r.se_converged]
        obs = [r for r in lf_ok if r.final_observable]
        errs = [r for r in sub if r.error]

        # 可观测性（含 S07 裸不可观测真阴性率）
        s07 = [r for r in lf_ok if r.scenario == "S07_unobservable_diag" and r.raw_observable is not None]
        s07_tn = sum(1 for r in s07 if r.raw_observable is False)

        # BDR 指标（含坏数据样本）
        bad_cases = [r for r in lf_ok if r.bdr_enabled and r.n_injected_bad > 0]
        tp_t = sum(r.tp_total for r in bad_cases)
        fp_t = sum(r.fp_total for r in bad_cases)
        fn_t = sum(r.fn_total for r in bad_cases)
        prec_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else float("nan")
        rec_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else float("nan")
        f1_t = (2 * prec_t * rec_t / (prec_t + rec_t)) if (math.isfinite(prec_t) and math.isfinite(rec_t) and (prec_t + rec_t) > 0) else float("nan")
        exact_t = sum(1 for r in bad_cases if r.fn_total == 0 and r.fp_total == 0)

        tp_b = sum(r.tp_bdr for r in bad_cases)
        fp_b = sum(r.fp_bdr for r in bad_cases)
        fn_b = sum(r.fn_bdr for r in bad_cases)
        prec_b = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else float("nan")
        rec_b = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else float("nan")
        f1_b = (2 * prec_b * rec_b / (prec_b + rec_b)) if (math.isfinite(prec_b) and math.isfinite(rec_b) and (prec_b + rec_b) > 0) else float("nan")

        # 零坏数据 BDR 误报率（主要为 S02 与部分 S05）
        clean_bdr = [r for r in lf_ok if r.bdr_enabled and r.n_injected_bad == 0]
        fa_cases = sum(1 for r in clean_bdr if r.fp_bdr > 0)
        fa_meas = sum(r.fp_bdr for r in clean_bdr)

        times = [r.se_total_time_s for r in lf_ok]
        run_times = [r.se_run_time_s for r in lf_ok]
        iters = [r.se_iterations for r in conv]
        rel_maxs = [r.state_rel_err_max for r in conv if math.isfinite(r.state_rel_err_max)]
        rel_rms = [r.state_rel_err_rms for r in conv if math.isfinite(r.state_rel_err_rms)]

        return {
            "count": n,
            "lf_valid": n_valid,
            "exceptions": len(errs),
            "convergence_rate": len(conv) / n_valid if n_valid else 0.0,
            "converged_count": len(conv),
            "final_observable_rate": len(obs) / n_valid if n_valid else 0.0,
            "final_observable_count": len(obs),
            "s07_raw_checked": len(s07),
            "s07_raw_unobs_detected": s07_tn,
            "s07_raw_tn_rate": s07_tn / len(s07) if s07 else float("nan"),
            "pseudo_added_mean": float(np.mean([r.pseudo_added for r in lf_ok])) if lf_ok else 0.0,
            "iter_median": _pct(iters, 50),
            "iter_p90": _pct(iters, 90),
            "iter_max": max(iters) if iters else 0,
            "state_rel_err_rms_median": _pct(rel_rms, 50),
            "state_rel_err_max_p90": _pct(rel_maxs, 90),
            "bdr_bad_cases": len(bad_cases),
            "bdr_injected_total": sum(r.n_injected_bad for r in bad_cases),
            "bdr_tp_total": tp_t,
            "bdr_fp_total": fp_t,
            "bdr_fn_total": fn_t,
            "bdr_precision_total": prec_t,
            "bdr_recall_total": rec_t,
            "bdr_f1_total": f1_t,
            "bdr_exact_match_rate": exact_t / len(bad_cases) if bad_cases else float("nan"),
            "bdr_precision_only": prec_b,
            "bdr_recall_only": rec_b,
            "bdr_f1_only": f1_b,
            "clean_bdr_cases": len(clean_bdr),
            "clean_bdr_false_alarm_cases": fa_cases,
            "clean_bdr_false_alarm_rate": fa_cases / len(clean_bdr) if clean_bdr else float("nan"),
            "clean_bdr_false_alarm_meas": fa_meas,
            "time_mean_s": float(np.mean(times)) if times else 0.0,
            "time_median_s": _pct(times, 50),
            "time_p90_s": _pct(times, 90),
            "time_p95_s": _pct(times, 95),
            "time_p99_s": _pct(times, 99),
            "time_max_s": max(times) if times else 0.0,
            "run_time_median_s": _pct(run_times, 50),
        }

    by_domain = {}
    for dom, _ in DOMAIN_QUOTAS:
        sub = [r for r in records if r.domain == dom]
        if sub:
            by_domain[dom] = _agg(sub)

    by_scenario = {}
    for sc in SCENARIOS:
        sub = [r for r in records if r.scenario == sc]
        if sub:
            by_scenario[sc] = _agg(sub)

    by_scale = {}
    for tier in SCALE_TIERS:
        sub = [r for r in records if r.scale_tier == tier]
        if sub:
            by_scale[tier] = _agg(sub)

    return {
        "wall_time_s": wall_time_s,
        "throughput_samples_per_sec": len(records) / max(wall_time_s, 1e-9),
        "overall": _agg(records),
        "by_domain": by_domain,
        "by_scenario": by_scenario,
        "by_scale": by_scale,
    }


def run_serial_efficiency_calibration() -> List[Dict[str, Any]]:
    """单进程无并发竞争效率标定（不同能域 × 不同规模档位，覆盖至 500 节点）。"""
    calib_specs = [
        SampleSpec(9001, 900101, "ac", "S01_heavy_flat", "small", 30, "mesh"),
        SampleSpec(9002, 900201, "ac", "S01_heavy_flat", "medium", 100, "mesh"),
        SampleSpec(9003, 900301, "ac", "S01_heavy_flat", "large", 300, "mesh"),
        SampleSpec(9004, 900401, "ac", "S03_extreme_gross_bdr", "large", 300, "mesh"),
        SampleSpec(9005, 900501, "ac", "S01_heavy_flat", "large", 500, "mesh"),
        SampleSpec(9006, 900601, "dc", "S03_extreme_gross_bdr", "large", 200, "mesh"),
        SampleSpec(9007, 900701, "hybrid", "S03_extreme_gross_bdr", "large", 160, "mesh"),
        SampleSpec(9008, 900801, "gas", "S03_extreme_gross_bdr", "large", 100, "mesh"),
        SampleSpec(9009, 900901, "heat", "S01_heavy_flat", "large", 60, "mesh"),
        SampleSpec(9010, 901001, "water", "S03_extreme_gross_bdr", "large", 100, "mesh"),
        SampleSpec(9011, 901101, "multi_energy", "S03_extreme_gross_bdr", "large", 120, "mesh"),
    ]
    out = []
    for sp in calib_specs:
        rec = run_single_sample(sp, dump_dir=None)
        out.append({
            "domain": sp.domain,
            "scenario": sp.scenario,
            "n_nodes": rec.n_nodes,
            "n_states": rec.n_states,
            "n_meas_raw": rec.n_meas_raw,
            "converged": rec.se_converged,
            "iterations": rec.se_iterations,
            "prepare_s": rec.se_prepare_time_s,
            "run_s": rec.se_run_time_s,
            "total_s": rec.se_total_time_s,
            "tp_fp_fn": f"{rec.tp_total}/{rec.fp_total}/{rec.fn_total}",
        })
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="1000-sample extreme state estimation stress test.")
    parser.add_argument("--samples", type=int, default=1000, help="Total number of extreme samples.")
    parser.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 4) // 2)), help="Parallel worker processes.")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "output" / "extreme_se_1000"), help="Output directory for JSON/CSV reports.")
    parser.add_argument("--dump-failures", action="store_true", help="Save .e/.meas files for failed or BDR-missed cases.")
    parser.add_argument("--calibrate", action="store_true", help="Run additional single-process serial efficiency calibration.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = str(out_dir / "failures") if args.dump_failures else None

    specs = build_sample_specs(total_samples=args.samples)
    print(f"[INFO] 开始执行 {len(specs)} 个极端样本状态估计测试（workers={args.workers}）...", flush=True)
    t0 = time.perf_counter()
    records: List[SampleRecord] = []

    if args.workers <= 1:
        for i, sp in enumerate(specs, 1):
            rec = run_single_sample(sp, dump_dir=dump_dir)
            records.append(rec)
            if i % 50 == 0 or i == len(specs):
                conv_cnt = sum(1 for r in records if r.se_converged)
                print(f"[PROGRESS] {i}/{len(specs)} 完成 | 已收敛 {conv_cnt}/{i} | 耗时 {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {pool.submit(run_single_sample, sp, dump_dir): sp for sp in specs}
            done_cnt = 0
            for fut in as_completed(fut_map):
                rec = fut.result()
                records.append(rec)
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(specs):
                    conv_cnt = sum(1 for r in records if r.se_converged)
                    print(f"[PROGRESS] {done_cnt}/{len(specs)} 完成 | 已收敛 {conv_cnt}/{done_cnt} | 耗时 {time.perf_counter() - t0:.1f}s", flush=True)

    wall = time.perf_counter() - t0
    records.sort(key=lambda r: r.sample_id)
    summary = summarize_records(records, wall)

    if args.calibrate:
        print("[INFO] 开始执行单进程串行计算效率标定...", flush=True)
        summary["serial_calibration"] = run_serial_efficiency_calibration()

    # 保存明细 CSV 与全量 JSON
    csv_path = out_dir / "records.csv"
    fieldnames = list(asdict(records[0]).keys()) if records else []
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ov = summary["overall"]
    print("\n================ 总体汇总 ================")
    print(f"样本总数: {ov['count']} (潮流真值有效: {ov['lf_valid']}, 异常: {ov['exceptions']})")
    print(f"总墙钟耗时: {wall:.2f}s | 吞吐率: {summary['throughput_samples_per_sec']:.2f} samples/s")
    print(f"收敛率: {ov['convergence_rate']*100:.2f}% ({ov['converged_count']}/{ov['lf_valid']}) | 迭代中位数: {ov['iter_median']:.1f} | P90: {ov['iter_p90']:.1f}")
    print(f"最终可观测率: {ov['final_observable_rate']*100:.2f}% ({ov['final_observable_count']}/{ov['lf_valid']})")
    if ov["s07_raw_checked"] > 0:
        print(f"S07 裸不可观测检出率(TN): {ov['s07_raw_tn_rate']*100:.2f}% ({ov['s07_raw_unobs_detected']}/{ov['s07_raw_checked']})")
    if ov["bdr_bad_cases"] > 0:
        print(
            f"BDR 全链路(含预过滤): Precision={ov['bdr_precision_total']*100:.2f}% "
            f"Recall={ov['bdr_recall_total']*100:.2f}% F1={ov['bdr_f1_total']*100:.2f}% "
            f"ExactMatch={ov['bdr_exact_match_rate']*100:.2f}% (TP={ov['bdr_tp_total']} FP={ov['bdr_fp_total']} FN={ov['bdr_fn_total']})"
        )
    if ov["clean_bdr_cases"] > 0:
        print(
            f"无坏数据 BDR 误报率: {ov['clean_bdr_false_alarm_rate']*100:.2f}% "
            f"({ov['clean_bdr_false_alarm_cases']}/{ov['clean_bdr_cases']} 例, 误删 {ov['clean_bdr_false_alarm_meas']} 条)"
        )
    print(f"单样本耗时: median={ov['time_median_s']*1000:.1f}ms | P90={ov['time_p90_s']*1000:.1f}ms | P99={ov['time_p99_s']*1000:.1f}ms | max={ov['time_max_s']*1000:.1f}ms")
    print(f"详细结果已保存: {summary_path} / {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
