"""
为了在不引入小电阻、最小二乘或后处理分组的情况下处理零阻抗支路，我们提出一种节点电位变量法。该方法在原始网络中引入辅助变量（节点电位ϕ），用ϕ的差值表示零阻抗支路电流，从而：
1、自动实现并联支路等分流（同一节点对间的ϕ差相同）。
2、通过电压相等约束和ϕ定标使方程组闭合，无需额外假设（如无环流）。
3、所有变量（节点电压V和节点电位ϕ）在全局牛顿-拉夫逊迭代中统一求解。

核心思想：
对于零阻抗支路构成的每个连通分量：
1、引入一组节点电位变量 ϕ，每个原始节点对应一个。
2、每条零阻抗支路电流Iij=ϕi−ϕj，方向按预设，例如从 i到 j
3、节点电流平衡由功率平衡方程隐式满足，无需额外方程。
4、电压相等约束 Vi=Vj,只需取生成树上的Nc-1条（独立）。
5、在每个分量内固定一个ϕ=0，消除平移自由度。

这样，总变量数 = N+Nϕ（Nϕ为所有零阻抗节点总数），总方程数 = N（功率平衡/电压给定）+ ∑(nc−1)+C（ϕ定标），两者相等，系统可解。


预处理：识别零阻抗支路的连通分量，为每个分量建立局部节点编号，并选择生成树（用于电压约束）。
变量定义：每个原始电压节点一个V变量；每个零阻抗节点一个ϕ变量（按分量连续存储）。

方程系统：
1、未知节点：功率平衡方程，包含电阻支路、恒电流、恒功率，以及零阻抗支路电流项（用ϕ表示）。
2、已知节点：电压给定方程。
3、零阻抗支路：每个分量取生成树上的支路，添加电压相等方程 Vi=Vj。
4、ϕ定标：每个分量固定一个ϕ=0。
雅可比矩阵：计算所有偏导数，包括V对V，V对ϕ,以及电压约束和定标方程。
迭代求解：牛顿-拉夫逊法，收敛后得到所有变量。
结果计算：零阻抗支路电流由ϕ差直接给出，并联支路电流自动相等。

优点
1、无需小电阻近似，精确处理。
2、无需后处理分组，所有变量统一迭代。
3、并联支路电流自动相等
4、环网电流由ϕ的分布决定，具有最小二乘意义，但无需显式最小二乘。

此方案满足用户所有要求：不引入最小二乘法（数学上等价但实现为线性系统），不做分组和分段求解，不假设连支电流为零，且能处理任意零阻抗支路拓扑。
"""

import argparse
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, Optional

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

try:
    from scipy.sparse.linalg import use_solver as _scipy_use_solver
    _scipy_use_solver(useUmfpack=False)
except Exception:
    pass
from collections import deque
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from _sparse_pattern import (
        apply_raw_sum_plan,
        build_compressed_pattern_from_raw_coords,
        build_raw_sum_plan,
    )
except ImportError:  # pragma: no cover - package import path
    from ._sparse_pattern import (
        apply_raw_sum_plan,
        build_compressed_pattern_from_raw_coords,
        build_raw_sum_plan,
    )
from algorithm_parameters import (
    DEFAULT_LF_PARAMETER_FILE,
    DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    PowerFlowParameters,
    load_lf_parameters,
)
from paths import model_file
from model import topology as network_topology
from model.dc_array_model import (
    BRANCH_COLS as DC_BRANCH_COLS,
    BUS_COLS as DC_BUS_COLS,
    CTRL_I as DC_CTRL_I,
    CTRL_NONE as DC_CTRL_NONE,
    CTRL_P as DC_CTRL_P,
    CTRL_V as DC_CTRL_V,
    DCDC_COLS as DC_DCDC_COLS,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
    BREAK_COLS as DC_BREAK_COLS,
    SWITCH_COLS as DC_SWITCH_COLS,
    ZERO_BRANCH_COLS as DC_ZERO_BRANCH_COLS,
    build_dc_network_from_ppc,
    build_dc_ppc_from_e_file,
    build_dc_ppc_from_network,
    sanitize_dc_voltage_setpoints,
)
from model.ppc_topology import build_dc_ppc_with_topology_from_e_file, ensure_dc_ppc_topology
from model.switching_status import (
    apply_lf_closed_status_boundaries,
    finalize_lf_closed_status_results,
)
from itertools import starmap
try:
    from lfcore.common import (
        DCNodeResult,
        DCSinglePortResult,
        DCSwitchResult,
        DCTwoPortResult,
        LazyResultDict,
        allocate_grouped_residual,
        invalidate_lf_solution,
        isolated_lf_ppc,
        lf_input_signature,
        require_finite_lf_values,
        allocate_limited_residual,
        build_group_share_metadata as _build_group_share_metadata,
        build_result_voltage_lookup,
        build_zero_branch_components_fast,
        dc_small_impedance_branch_mask,
        find_spanning_tree_edges,
        normalize_result_mode as _normalize_lf_result_mode,
        optional_ppc_vector,
        result_name_list,
        select_safe_zero_impedance_edges,
    )
except ImportError:  # pragma: no cover - direct script import path
    from common import (
        DCNodeResult,
        DCSinglePortResult,
        DCSwitchResult,
        DCTwoPortResult,
        LazyResultDict,
        allocate_grouped_residual,
        invalidate_lf_solution,
        isolated_lf_ppc,
        lf_input_signature,
        require_finite_lf_values,
        allocate_limited_residual,
        build_group_share_metadata as _build_group_share_metadata,
        build_result_voltage_lookup,
        build_zero_branch_components_fast,
        dc_small_impedance_branch_mask,
        find_spanning_tree_edges,
        normalize_result_mode as _normalize_lf_result_mode,
        optional_ppc_vector,
        result_name_list,
        select_safe_zero_impedance_edges,
    )
try:
    from lfcore.solver_common import (
        AdaptiveNewtonFactor as _AdaptiveNewtonFactor,
        OPTIONAL_SPARSE_MISSING as _OPTIONAL_SPARSE_MISSING,
        OPTIONAL_SPARSE_SOLVERS as _OPTIONAL_SPARSE_SOLVERS,
        factor_jacobian as _factor_jacobian,
        make_reusable_factorizer as _make_reusable_factorizer,
        resolve_linear_solver as _resolve_linear_solver,
        run_sparse_lm_fallback as _run_sparse_lm_fallback,
    )
except ImportError:  # pragma: no cover - direct script import path
    from solver_common import (
        AdaptiveNewtonFactor as _AdaptiveNewtonFactor,
        OPTIONAL_SPARSE_MISSING as _OPTIONAL_SPARSE_MISSING,
        OPTIONAL_SPARSE_SOLVERS as _OPTIONAL_SPARSE_SOLVERS,
        factor_jacobian as _factor_jacobian,
        make_reusable_factorizer as _make_reusable_factorizer,
        resolve_linear_solver as _resolve_linear_solver,
        run_sparse_lm_fallback as _run_sparse_lm_fallback,
    )


@dataclass
class DCLFResult:
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)
    branches: Dict[str, SimpleNamespace] = field(default_factory=dict)
    nodes: Dict[str, SimpleNamespace] = field(default_factory=dict)
    zero_branches: Dict[str, SimpleNamespace] = field(default_factory=dict)
    switches: Dict[str, SimpleNamespace] = field(default_factory=dict)
    breakers: Dict[str, SimpleNamespace] = field(default_factory=dict)
    dcdc_converters: Dict[str, SimpleNamespace] = field(default_factory=dict)
    generators: Dict[str, SimpleNamespace] = field(default_factory=dict)
    loads: Dict[str, SimpleNamespace] = field(default_factory=dict)


class _DenseNodePositionMap:
    """Dictionary-like node-id lookup backed by the dense PPC node map."""

    __slots__ = ("lookup", "node_ids", "positions", "_sparse_map")

    def __init__(self, lookup, node_ids, positions):
        self.lookup = lookup
        self.node_ids = node_ids
        self.positions = positions
        self._sparse_map = (
            {int(nid): int(pos) for nid, pos in zip(node_ids, positions)}
            if (lookup is None or int(getattr(lookup, "size", 0)) == 0) and len(node_ids) > 0
            else None
        )

    def get(self, key, default=None):
        key = int(key)
        if self.lookup is not None and 0 <= key < self.lookup.size:
            pos = int(self.lookup[key])
            return pos if pos >= 0 else default
        if self._sparse_map is not None:
            return self._sparse_map.get(key, default)
        return default

    def __contains__(self, key):
        return self.get(key, -1) >= 0

    def __getitem__(self, key):
        value = self.get(key, None)
        if value is None:
            raise KeyError(key)
        return value

    def items(self):
        for node_id, pos in zip(self.node_ids, self.positions):
            yield int(node_id), int(pos)


def load_dc_ppc_from_e_file(file_name) -> Dict:
    """Read a DC E file into PPC with topology arrays attached."""
    return build_dc_ppc_with_topology_from_e_file(file_name)


def _dc_network_from_ppc(ppc):
    ensure_dc_ppc_topology(ppc)
    network = build_dc_network_from_ppc(ppc)
    network_topology.apply_dc_topology_arrays(network, ppc["_topology_arrays"])
    return network


class DCPowerFlowCalc:
    """直流潮流计算器，使用节点电压、零阻抗 phi 和 DCDC 端口功率统一求解。

    状态向量布局为 ``V``、``phi``、``Pdc_i/Pdc_j``。节点功率平衡、定压
    节点约束、零阻抗电压相等约束、phi 参考约束和 DC-DC 控制/损耗方程
    在同一个 Newton 系统中求解。

    这里的 LF 允许把同一 DC 母线的多个定压设备看作一个共享调压组：
    母线电压按平均 ``v_set`` 确定，功率不平衡按规则分摊。SE 侧当前仍
    保持逐设备显式状态，不强制采用相同的硬分组结构。
    """
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _alive_node_lookup = None
    _bus_pos_to_solver_pos = None
    _collapsed_zero_branch_rows = None
    _dcdc_loss_warning_tags = None
    _defer_csc_pattern = False
    _external_dc_bus_p_injection = None
    _initial_flat_x = None
    _network_writeback = None
    _ppc_topology = None
    _prepared_input_signature = None
    _slack_nodes_cache = None
    alive_node_dict = None
    alive_nodes = None
    dcdc_ctrl_j_share_dyn_idx = None
    dcdc_eliminate_pj = False
    dcdc_loss_denominator_eps = 1e-12
    dcdc_loss_discriminant_eps = 1e-10
    result_mode = None
    skip_lf_result = False
    slack_node_arr = None
    slack_value_arr = None

    def __init__(
        self,
        network,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        min_voltage: Optional[float] = None,
        island=None,
        parameter_file=DEFAULT_LF_PARAMETER_FILE,
        parameters: Optional[PowerFlowParameters] = None,
        keep_node_objects: bool = True,
        linear_solver: str = "pyklu",
        result_mode: str = "full",
        verbose: bool = False,
        solver_mode: str = "auto",
        espr_config=None,
    ):
        self._network_writeback = None
        if isinstance(network, dict) and network.get("format") == "dc_ppc_v1":
            # 隔离外层 dict 及预处理可能原地修改的数值表数组，严禁污染调用方输入 ppc
            self.ppc = isolated_lf_ppc(network)
        elif island is None and hasattr(network, "nodes"):
            self._network_writeback = network
            existing_ppc = getattr(network, "ppc", None)
            if isinstance(existing_ppc, dict) and existing_ppc.get("format") == "dc_ppc_v1":
                self.ppc = isolated_lf_ppc(existing_ppc)
            else:
                self.ppc = build_dc_ppc_from_network(network)
            if hasattr(network, "source") and "source" not in self.ppc:
                self.ppc["source"] = str(getattr(network, "source"))
        else:
            raise ValueError("DCPowerFlowCalc requires dc_ppc_v1 or DCPowerNetwork input")
        self.params = (parameters or load_lf_parameters(parameter_file)).with_overrides(
            tol=tol,
            max_iter=max_iter,
            min_voltage=min_voltage,
        )
        self.tol = self.params.tol
        self.max_iter = self.params.max_iter
        self.min_voltage = self.params.min_voltage
        self.zero_impedance_threshold = float(getattr(self.params, "zero_impedance_threshold", DEFAULT_ZERO_IMPEDANCE_THRESHOLD))
        self.target_island = island
        # 用户传入的求解器名原样保留，便于上层日志/测试断言；实际 callable
        # 由 _resolve_linear_solver 决定，未安装时回退 SuperLU。
        self.linear_solver = str(linear_solver or "pyklu").strip().lower()
        self._linear_solver_resolved, self._linear_solver_fn = _resolve_linear_solver(self.linear_solver)
        # 实例级可选求解器黑名单: 当 KLU/UMFPACK 失败时,只把本实例切换到 scipy,
        # 不会污染模块级缓存 (这样同进程内其他 calc 仍可继续尝试 KLU)。
        self._instance_solver_blacklist = set()
        self.result_mode = self._normalize_result_mode(result_mode)
        self.keep_node_objects = False
        # NR 主循环仅使用 CSC 格式；CSR 模式在 get_jacobi(x) 首次需要时懒构建
        self._cache_csr_jacobian_pattern = False
        self.converged = False
        self.iterations = 0
        self.normF = np.inf
        self.failure_reason = ""
        self.verbose = bool(verbose)
        self.solver_mode = str(solver_mode or "auto").strip().lower()
        self.espr_config = espr_config
        self.espr_diagnostics = None
        self.result: Dict = {}
        self.lf_result = None
        self.G = None
        self.total_vars = 0
        self.total_eq = 0
        self.x = np.array([], dtype=np.float64)
        self._residual_work = np.array([], dtype=np.float64)
        self._dc_jac_csc_matrix = None
        self._dc_jac_raw_rows = np.array([], dtype=np.int32)
        self._dc_jac_raw_cols = np.array([], dtype=np.int32)
        self._external_dc_p_injection = None

    @classmethod
    def from_file_fast(
        cls,
        file_name,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        min_voltage: Optional[float] = None,
        parameter_file=DEFAULT_LF_PARAMETER_FILE,
        parameters: Optional[PowerFlowParameters] = None,
        linear_solver: Optional[str] = None,
        result_mode: str = "array",
        verbose: bool = False,
        solver_mode: str = "auto",
        espr_config=None,
    ) -> "DCPowerFlowCalc":
        """Build a PPC-backed DC solver directly from file.

        Accepted inputs:
        - `.e` named-unit/network files
        """
        path = Path(file_name)
        if path.suffix.lower() != ".e":
            raise ValueError(f"DCPowerFlowCalc.from_file_fast() only supports .e files, got: {path}")
        ppc = build_dc_ppc_from_e_file(path)
        return cls(
            ppc,
            tol=tol,
            max_iter=max_iter,
            min_voltage=min_voltage,
            parameter_file=parameter_file,
            parameters=parameters,
            linear_solver=linear_solver,
            result_mode=result_mode,
            verbose=verbose,
            solver_mode=solver_mode,
            espr_config=espr_config,
        )

    @staticmethod
    def _normalize_result_mode(result_mode: str) -> str:
        return _normalize_lf_result_mode(result_mode, "DC")

    def _alive_node_lookup_array(self):
        """Return a dense node-id to active solver-position lookup when possible."""
        cached = self._alive_node_lookup
        if cached is not None:
            return cached
        if self.alive_node_ids.size == 0:
            self._alive_node_lookup = np.array([], dtype=np.int32)
            return self._alive_node_lookup
        if np.any(self.alive_node_ids < 0):
            return None
        max_node_id = int(np.max(self.alive_node_ids))
        if max_node_id > max(4 * int(self.alive_node_ids.size), 1_000_000):
            return None
        lookup = np.full(max_node_id + 1, -1, dtype=np.int32)
        for node_id, pos in self.alive_node_dict.items():
            lookup[int(node_id)] = int(pos)
        self._alive_node_lookup = lookup
        return lookup

    def _map_nodes_with_lookup(self, node_ids, lookup):
        node_ids = np.asarray(node_ids, dtype=np.int64)
        mapped = np.full(node_ids.shape, -1, dtype=np.int32)
        if node_ids.size == 0:
            return mapped
        if lookup is not None and lookup.size > 0:
            valid = (node_ids >= 0) & (node_ids < lookup.size)
            mapped[valid] = lookup[node_ids[valid]]
            return mapped
        alive_dict = self.alive_node_dict
        if alive_dict:
            flat = mapped.ravel()
            for i_n, nid in enumerate(node_ids.ravel().tolist()):
                flat[i_n] = int(alive_dict.get(int(nid), -1))
        return mapped

    def _topology_terminal_solver_positions(self, key: str, count: int, *, require_distinct_solver: bool = False):
        if self.keep_node_objects:
            return None
        topology = self._ppc_topology
        device_topology = getattr(topology, "devices", {}).get(key) if topology is not None else None
        solver_lookup = self._bus_pos_to_solver_pos
        if device_topology is None or solver_lookup is None or solver_lookup.size == 0:
            return None
        alive = np.asarray(getattr(device_topology, "alive_mask", np.zeros(int(count), dtype=bool)), dtype=bool)
        if alive.size != int(count):
            return None
        i_bus = np.asarray(device_topology.i_bus_pos, dtype=np.int32)
        j_bus = np.asarray(device_topology.j_bus_pos, dtype=np.int32)
        if i_bus.size != int(count) or j_bus.size != int(count):
            return None
        i_solver = np.full(int(count), -1, dtype=np.int32)
        j_solver = np.full(int(count), -1, dtype=np.int32)
        i_valid = (i_bus >= 0) & (i_bus < solver_lookup.size)
        j_valid = (j_bus >= 0) & (j_bus < solver_lookup.size)
        if np.any(i_valid):
            i_solver[i_valid] = solver_lookup[i_bus[i_valid]]
        if np.any(j_valid):
            j_solver[j_valid] = solver_lookup[j_bus[j_valid]]
        mask = alive & (i_solver >= 0) & (j_solver >= 0)
        if require_distinct_solver:
            mask &= i_solver != j_solver
        rows = np.nonzero(mask)[0].astype(np.int32)
        return rows, i_solver[mask].astype(np.int32, copy=False), j_solver[mask].astype(np.int32, copy=False)

    def _topology_single_solver_positions(self, key: str, count: int):
        if self.keep_node_objects:
            return None
        topology = self._ppc_topology
        device_topology = getattr(topology, "devices", {}).get(key) if topology is not None else None
        solver_lookup = self._bus_pos_to_solver_pos
        if device_topology is None or solver_lookup is None or solver_lookup.size == 0:
            return None
        alive = np.asarray(getattr(device_topology, "alive_mask", np.zeros(int(count), dtype=bool)), dtype=bool)
        if alive.size != int(count):
            return None
        bus_pos = np.asarray(device_topology.bus_pos, dtype=np.int32)
        if bus_pos.size != int(count):
            return None
        solver_pos = np.full(int(count), -1, dtype=np.int32)
        valid = (bus_pos >= 0) & (bus_pos < solver_lookup.size)
        if np.any(valid):
            solver_pos[valid] = solver_lookup[bus_pos[valid]]
        mask = alive & (solver_pos >= 0)
        rows = np.nonzero(mask)[0].astype(np.int32)
        return rows, solver_pos[mask].astype(np.int32, copy=False)

    def _should_eliminate_dcdc_j_power(self) -> bool:
        return bool(not self.keep_node_objects)

    def has_infeasible_dcdc_loss(self) -> bool:
        return bool(
            self.N_dcdc and self.dcdc_eliminate_pj
            and np.any(self.last_dcdc_loss_infeasible_mask)
        )

    def _warn_dcdc_loss_condition(self, tag: str, count: int, detail_value: float) -> None:
        if count <= 0:
            return
        warning_tags = self._dcdc_loss_warning_tags
        if warning_tags is None:
            warning_tags = set()
            self._dcdc_loss_warning_tags = warning_tags
        if tag in warning_tags:
            return
        warning_tags.add(tag)
        if tag == "infeasible":
            message = (
                "DCDC loss equation infeasible: "
                f"{count} active converter(s) have negative discriminant "
                f"(minimum {detail_value:.3e}); using the transfer-limit model."
            )
        else:
            message = (
                "DCDC loss equation limit reached: "
                f"{count} active converter(s) have near-zero denominator "
                f"(minimum |denom| {detail_value:.3e}); using the transfer-limit model derivative."
            )
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _dcdc_j_power_from_loss(self, pi, vi, vj):
        pi = np.asarray(pi, dtype=np.float64)
        vi = np.asarray(vi, dtype=np.float64)
        vj = np.asarray(vj, dtype=np.float64)
        vi2 = vi * vi
        vj2 = vj * vj
        a = self.dcdc_r2 * vi2
        b = vi2 * vj2
        c = vj2 * pi * (vi2 - self.dcdc_r1 * pi)
        raw_disc = b * b + 4.0 * a * c
        disc_eps = float(self.dcdc_loss_discriminant_eps)
        denom_eps = float(self.dcdc_loss_denominator_eps)
        quad_mask = np.abs(a) > 1e-12
        infeasible_mask = quad_mask & (raw_disc < -disc_eps)
        self.last_dcdc_loss_discriminant = raw_disc
        self.last_dcdc_loss_infeasible_mask = infeasible_mask
        if np.any(infeasible_mask):
            self._warn_dcdc_loss_condition(
                "infeasible",
                int(np.count_nonzero(infeasible_mask)),
                float(np.min(raw_disc[infeasible_mask])),
            )

        disc = np.maximum(raw_disc, 0.0)
        sqrt_disc = np.sqrt(disc)
        pj_linear = np.divide(-c, b, out=np.zeros_like(c), where=np.abs(b) > 1e-12)
        # 采用 Citardauq 稳健根公式 -2c / (b + sqrt(b^2 + 4ac)) 消除 b > 0 且 |4ac| << b^2 时的灾难性相消
        citardauq_den = b + sqrt_disc
        use_citardauq = quad_mask & (b > 0.0) & (citardauq_den > 1e-12)
        pj_quad = np.divide(b - sqrt_disc, 2.0 * a, out=pj_linear.copy(), where=quad_mask & (~use_citardauq))
        if np.any(use_citardauq):
            pj_quad[use_citardauq] = (-2.0 * c[use_citardauq]) / citardauq_den[use_citardauq]

        denom = b - 2.0 * self.dcdc_r2 * pj_quad * vi2
        near_limit_mask = quad_mask & ~infeasible_mask & (np.abs(denom) <= denom_eps)
        limited_mask = infeasible_mask | near_limit_mask
        self.last_dcdc_loss_limited_mask = limited_mask
        if np.any(near_limit_mask):
            self._warn_dcdc_loss_condition(
                "limit",
                int(np.count_nonzero(near_limit_mask)),
                float(np.min(np.abs(denom[near_limit_mask]))),
            )
        if np.any(limited_mask):
            pj_limit = np.divide(b, 2.0 * a, out=pj_linear.copy(), where=quad_mask)
            pj_quad[limited_mask] = pj_limit[limited_mask]
            denom = b - 2.0 * self.dcdc_r2 * pj_quad * vi2

        safe = (~limited_mask) & (np.abs(denom) > denom_eps)
        dpj_dpi = np.divide(
            -vj2 * (vi2 - 2.0 * self.dcdc_r1 * pi),
            denom,
            out=np.zeros_like(pi),
            where=safe,
        )
        df_dvi = 2.0 * vi * vj2 * (pi + pj_quad) - 2.0 * self.dcdc_r2 * pj_quad * pj_quad * vi
        df_dvj = 2.0 * vj * vi2 * (pi + pj_quad) - 2.0 * self.dcdc_r1 * pi * pi * vj
        dpj_dvi = np.divide(-df_dvi, denom, out=np.zeros_like(pi), where=safe)
        dpj_dvj = np.divide(-df_dvj, denom, out=np.zeros_like(pi), where=safe)
        if np.any(limited_mask):
            dpj_dpi[limited_mask] = 0.0
            dpj_dvi[limited_mask] = 0.0
            dpj_dvj[limited_mask] = np.divide(
                vj[limited_mask],
                self.dcdc_r2[limited_mask],
                out=np.zeros_like(vj[limited_mask]),
                where=np.abs(self.dcdc_r2[limited_mask]) > 1e-12,
            )
        return pj_quad, dpj_dpi, dpj_dvi, dpj_dvj

    def _prepare_direct_ppc_topology(self):
        """Build active DC solver-node mapping directly from dc_ppc_v1 arrays."""
        ppc = self.ppc
        topology = ppc["_topology_arrays"]
        self._ppc_topology = topology
        if not np.any(topology.node_alive_mask):
            self.alive_nodes = []
            self.alive_node_dict = {}
            self.alive_node_ids = np.array([], dtype=np.int32)
            self.N = 0
            self._alive_node_lookup = np.array([], dtype=np.int32)
            return

        if self.keep_node_objects:
            # 对象网络路径同样对零阻抗直连的多定压源执行母线组缩并，避免双定压零阻短接引发奇异或矛盾
            controlled_bus_positions = self._dc_voltage_control_bus_positions(topology)
            groups = network_topology.build_lf_control_bus_groups(topology, controlled_bus_positions)
            self._lf_control_bus_groups = groups
            active_bus_pos = np.flatnonzero(topology.bus_alive_mask).astype(np.int32)
            active_group_pos = np.unique(groups.bus_to_group_pos[active_bus_pos]).astype(np.int32, copy=False)
            group_to_solver_pos = np.full(groups.group_ids.size, -1, dtype=np.int32)
            group_to_solver_pos[active_group_pos] = np.arange(active_group_pos.size, dtype=np.int32)
            self._active_bus_pos = active_bus_pos
            self._bus_pos_to_solver_pos = group_to_solver_pos[groups.bus_to_group_pos]
            node_bus_pos = topology.node_to_bus_pos.astype(np.int32, copy=False)
            node_mask = topology.node_alive_mask & (node_bus_pos >= 0)
            node_pos = np.flatnonzero(node_mask).astype(np.int32, copy=False)
            alive_pos_values = self._bus_pos_to_solver_pos[node_bus_pos[node_pos]]
            valid_n = alive_pos_values >= 0
            node_pos = node_pos[valid_n]
            alive_pos_values = alive_pos_values[valid_n].astype(np.int32, copy=False)
            solver_node_ids = topology.node_ids[node_pos].astype(np.int64, copy=True)
            self.alive_node_dict = {int(node_id): int(pos) for node_id, pos in zip(solver_node_ids.tolist(), alive_pos_values.tolist())}
            self.alive_node_ids = solver_node_ids
            self.N = int(active_group_pos.size)
            _dc_cap1 = max(4 * int(solver_node_ids.size), 1_000_000)
            if solver_node_ids.size and np.all(solver_node_ids >= 0) and int(solver_node_ids.max()) <= _dc_cap1:
                self._alive_node_lookup = np.full(int(solver_node_ids.max()) + 1, -1, dtype=np.int32)
                self._alive_node_lookup[solver_node_ids.astype(np.intp)] = alive_pos_values
            else:
                self._alive_node_lookup = np.array([], dtype=np.int32)
        else:
            controlled_bus_positions = self._dc_voltage_control_bus_positions(topology)
            groups = network_topology.build_lf_control_bus_groups(topology, controlled_bus_positions)
            self._lf_control_bus_groups = groups
            active_bus_pos = np.flatnonzero(topology.bus_alive_mask).astype(np.int32)
            active_group_pos = np.unique(groups.bus_to_group_pos[active_bus_pos]).astype(np.int32, copy=False)
            group_to_solver_pos = np.full(groups.group_ids.size, -1, dtype=np.int32)
            group_to_solver_pos[active_group_pos] = np.arange(active_group_pos.size, dtype=np.int32)
            self._active_bus_pos = active_bus_pos
            self._bus_pos_to_solver_pos = group_to_solver_pos[groups.bus_to_group_pos]
            if active_group_pos.size:
                node_bus_pos = topology.node_to_bus_pos.astype(np.int32, copy=False)
                node_mask = topology.node_alive_mask & (node_bus_pos >= 0)
                node_pos = np.flatnonzero(node_mask).astype(np.int32, copy=False)
                alive_pos_values = self._bus_pos_to_solver_pos[node_bus_pos[node_pos]]
                valid = alive_pos_values >= 0
                node_pos = node_pos[valid]
                alive_pos_values = alive_pos_values[valid].astype(np.int32, copy=False)
                self.alive_node_ids = topology.node_ids[node_pos].astype(np.int64, copy=True)
                self.N = int(active_group_pos.size)
                _dc_cap2 = max(4 * int(self.alive_node_ids.size), 1_000_000)
                if self.alive_node_ids.size and np.all(self.alive_node_ids >= 0) and int(self.alive_node_ids.max()) <= _dc_cap2:
                    self._alive_node_lookup = np.full(int(self.alive_node_ids.max()) + 1, -1, dtype=np.int32)
                    self._alive_node_lookup[self.alive_node_ids.astype(np.intp)] = alive_pos_values
                else:
                    self._alive_node_lookup = np.array([], dtype=np.int32)
                self.alive_node_dict = _DenseNodePositionMap(
                    self._alive_node_lookup,
                    self.alive_node_ids,
                    alive_pos_values,
                )
            else:
                self.alive_node_dict = {}
                self.alive_node_ids = np.array([], dtype=np.int32)
                self.N = 0
                self._alive_node_lookup = np.array([], dtype=np.int32)
                self._active_bus_pos = np.array([], dtype=np.int32)
                self._bus_pos_to_solver_pos = np.array([], dtype=np.int32)

        # Direct ppc result/writeback paths use alive_node_dict and result arrays; constructing
        # SimpleNamespace node facades here is pure cold-start overhead for large ppc cases.
        self.alive_nodes = []

    def _dc_voltage_control_bus_positions(self, topology):
        """Return topology-bus positions of active DC voltage controls."""
        controlled_parts = []
        gen = np.asarray(self.ppc.get("gen", ()), dtype=np.float64)
        gen_topology = topology.devices.get("gen")
        if gen.size and gen_topology is not None:
            controls = gen[:, DC_GEN_COLS["control_type"]].astype(np.int8, copy=False)
            alive = np.asarray(gen_topology.alive_mask, dtype=bool)
            mask = alive & (controls == DC_CTRL_V)
            if np.any(mask):
                controlled_parts.append(np.asarray(gen_topology.bus_pos, dtype=np.int32)[mask])

        dcdc = np.asarray(self.ppc.get("dcdc", ()), dtype=np.float64)
        dcdc_topology = topology.devices.get("dcdc")
        if dcdc.size and dcdc_topology is not None:
            alive = np.asarray(dcdc_topology.alive_mask, dtype=bool)
            i_control = dcdc[:, DC_DCDC_COLS["i_control_type"]].astype(np.int8, copy=False)
            j_control = dcdc[:, DC_DCDC_COLS["j_control_type"]].astype(np.int8, copy=False)
            i_mask = alive & (i_control == DC_CTRL_V)
            j_mask = alive & (j_control == DC_CTRL_V)
            if np.any(i_mask):
                controlled_parts.append(np.asarray(dcdc_topology.i_bus_pos, dtype=np.int32)[i_mask])
            if np.any(j_mask):
                controlled_parts.append(np.asarray(dcdc_topology.j_bus_pos, dtype=np.int32)[j_mask])

        ext_parts = []
        for _ext_key in (
            "_external_voltage_reference_node_ids",
            "_external_voltage_control_node_ids",
            "_external_dc_voltage_control_node_ids",
        ):
            _ext_arr = np.asarray(self.ppc.get(_ext_key, ()), dtype=np.int64).reshape(-1)
            if _ext_arr.size:
                ext_parts.append(_ext_arr)
        external_nodes = np.unique(np.concatenate(ext_parts)) if ext_parts else np.empty(0, dtype=np.int64)
        if external_nodes.size:
            node_ids = np.asarray(topology.node_ids, dtype=np.int64)
            if node_ids.size:
                if node_ids.min() >= 0:
                    max_id = int(node_ids.max())
                    if max_id <= max(4 * int(node_ids.size), 1_000_000):
                        lookup = np.full(max_id + 1, -1, dtype=np.int32)
                        lookup[node_ids.astype(np.intp, copy=False)] = np.arange(node_ids.size, dtype=np.int32)
                        in_range = (external_nodes >= 0) & (external_nodes <= max_id)
                        external_pos = np.full(external_nodes.size, -1, dtype=np.int32)
                        if np.any(in_range):
                            external_pos[in_range] = lookup[external_nodes[in_range].astype(np.intp, copy=False)]
                    else:
                        order = np.argsort(node_ids)
                        sorted_ids = node_ids[order]
                        idx = np.searchsorted(sorted_ids, external_nodes)
                        matched = (idx < sorted_ids.size) & (sorted_ids[np.minimum(idx, sorted_ids.size - 1)] == external_nodes)
                        external_pos = np.where(matched, order[np.minimum(idx, sorted_ids.size - 1)], -1).astype(np.int32)
                else:
                    order = np.argsort(node_ids)
                    sorted_ids = node_ids[order]
                    idx = np.searchsorted(sorted_ids, external_nodes)
                    matched = (idx < sorted_ids.size) & (sorted_ids[np.minimum(idx, sorted_ids.size - 1)] == external_nodes)
                    external_pos = np.where(matched, order[np.minimum(idx, sorted_ids.size - 1)], -1).astype(np.int32)
                valid = external_pos >= 0
                if np.any(valid):
                    controlled_parts.append(
                        topology.node_to_bus_pos[external_pos[valid]].astype(np.int32, copy=False)
                    )

        return (
            np.concatenate(controlled_parts).astype(np.int32, copy=False)
            if controlled_parts
            else np.asarray([], dtype=np.int32)
        )

    @property
    def slack_nodes(self) -> Dict[int, float]:
        """按需返回松弛节点电压设定字典（兼容历史访问，热路径免分配）。"""
        cached = self._slack_nodes_cache
        if cached is None:
            node_arr = self.slack_node_arr
            val_arr = self.slack_value_arr
            if node_arr is not None and val_arr is not None and len(node_arr):
                cached = dict(zip(node_arr.tolist(), val_arr.tolist()))
            else:
                cached = {}
            self._slack_nodes_cache = cached
        return cached

    def prepare(self) -> None:
        """预处理并确保拓扑/PPC 就绪。

        调用方无需先对 DCPowerNetwork 显式执行 `topo()`；prepare() 会基于
        当前 PPC 数据自动补齐所需的拓扑信息。
        """
        self._prepared_input_signature = None
        # A retired converter will never enter the loss evaluation again.
        self.last_dcdc_loss_discriminant = np.empty(0, dtype=np.float64)
        self.last_dcdc_loss_infeasible_mask = np.empty(0, dtype=bool)
        self.last_dcdc_loss_limited_mask = np.empty(0, dtype=bool)
        self._dcdc_loss_warning_tags = set()
        invalidate_lf_solution(self)
        try:
            self._prepare_from_ppc()
            self._prepared_input_signature = lf_input_signature(self.ppc)
        except Exception as exc:
            self.x = np.empty(0, dtype=np.float64)
            self.failure_reason = str(exc)
            raise

    def _prepare_from_ppc(self):
        """Prepare a Newton system from an already arrayized DC ppc dictionary."""
        apply_lf_closed_status_boundaries(self.ppc, DC_SWITCH_COLS)
        if not (self.ppc.pop("_topology_preverified", False) and self.ppc.get("_topology_arrays") is not None):
            ensure_dc_ppc_topology(self.ppc)
        if not self.ppc.pop("_setpoints_preverified", False):
            sanitize_dc_voltage_setpoints(self.ppc)
        self._prepare_direct_ppc_topology()

        if self.N == 0:
            raise ValueError("电网中没有活节点")

        self.P_const = np.zeros(self.N, dtype=np.float64)   # 注入为正：P型发电机 - P型负荷
        self.I_shunt = np.zeros(self.N, dtype=np.float64)   # 消耗为正：负荷电流 - 发电电流
        self.slack_gen_info = {}
        self._slack_gen_nodes = np.empty(0, dtype=np.int32)
        self._slack_gen_rows = np.empty(0, dtype=np.int32)
        self._slack_nodes_cache = None
        node_lookup = self._alive_node_lookup_array()

        # ---------- 1. 数据预处理 ----------
        ppc = self.ppc

        branch = ppc["branch"]
        if branch.size:
            branch_positions = self._topology_terminal_solver_positions("branch", branch.shape[0])
            if branch_positions is not None:
                self.branch_idx, self.branch_i, self.branch_j = branch_positions
                branch_mask = np.zeros(branch.shape[0], dtype=bool)
                branch_mask[self.branch_idx] = True
            else:
                branch_i_all = self._map_nodes_with_lookup(branch[:, DC_BRANCH_COLS["i_node"]], node_lookup)
                branch_j_all = self._map_nodes_with_lookup(branch[:, DC_BRANCH_COLS["j_node"]], node_lookup)
                branch_mask = (
                    (branch[:, DC_BRANCH_COLS["run_stat"]] == 1)
                    & (branch_i_all >= 0)
                    & (branch_j_all >= 0)
                )
                self.branch_idx = np.nonzero(branch_mask)[0].astype(np.int32)
                self.branch_i = branch_i_all[branch_mask].astype(np.int32, copy=False)
                self.branch_j = branch_j_all[branch_mask].astype(np.int32, copy=False)
            self.branch_r = branch[branch_mask, DC_BRANCH_COLS["r"]].astype(np.float64, copy=False)
        else:
            branch_mask = np.array([], dtype=bool)
            self.branch_idx = self.branch_i = self.branch_j = np.array([], dtype=np.int32)
            self.branch_r = np.array([], dtype=np.float64)
        load = ppc["load"]
        if load.size:
            load_positions = self._topology_single_solver_positions("load", load.shape[0])
            if load_positions is not None:
                load_rows, load_pos = load_positions
                load_mask = np.zeros(load.shape[0], dtype=bool)
                load_mask[load_rows] = True
            else:
                load_pos_all = self._map_nodes_with_lookup(load[:, DC_LOAD_COLS["node"]], node_lookup)
                load_mask = (load[:, DC_LOAD_COLS["run_stat"]] == 1) & (load_pos_all >= 0)
                load_pos = load_pos_all[load_mask]
            load_pbase = load[load_mask, DC_LOAD_COLS["pbase"]].astype(np.float64, copy=False)
            require_finite_lf_values("DC", pbase=load_pbase)
            load_pv0 = load_pbase * load[load_mask, DC_LOAD_COLS["pv0"]]
            load_pv1 = load_pbase * load[load_mask, DC_LOAD_COLS["pv1"]]
            load_pv2 = load_pbase * load[load_mask, DC_LOAD_COLS["pv2"]]
            require_finite_lf_values("DC", pv0=load_pv0, pv1=load_pv1, pv2=load_pv2)
            self.P_const += np.bincount(load_pos, weights=-load_pv0, minlength=self.P_const.size)
            self.I_shunt += np.bincount(load_pos, weights=load_pv1, minlength=self.I_shunt.size)
            nz_load = load_pv2 != 0.0
            load_nodes_arr = load_pos[nz_load].astype(np.int32, copy=False)
            load_g_arr = load_pv2[nz_load]
        else:
            load_nodes_arr = np.array([], dtype=np.int32)
            load_g_arr = np.array([], dtype=np.float64)

        gen = ppc["gen"]
        if gen.size:
            gen_positions = self._topology_single_solver_positions("gen", gen.shape[0])
            if gen_positions is not None:
                gen_rows, gen_pos = gen_positions
                gen_mask = np.zeros(gen.shape[0], dtype=bool)
                gen_mask[gen_rows] = True
            else:
                gen_pos_all = self._map_nodes_with_lookup(gen[:, DC_GEN_COLS["node"]], node_lookup)
                gen_mask = (gen[:, DC_GEN_COLS["run_stat"]] == 1) & (gen_pos_all >= 0)
                gen_pos = gen_pos_all[gen_mask]
                gen_rows = np.nonzero(gen_mask)[0]
            gen_active = gen[gen_mask]
            gen_ctrl = gen_active[:, DC_GEN_COLS["control_type"]].astype(np.int8, copy=False)
            p_mask = gen_ctrl == DC_CTRL_P
            i_mask = gen_ctrl == DC_CTRL_I
            v_mask = gen_ctrl == DC_CTRL_V
            if np.any(p_mask):
                self.P_const += np.bincount(
                    gen_pos[p_mask],
                    weights=gen_active[p_mask, DC_GEN_COLS["p_set"]],
                    minlength=self.P_const.size,
                )
            if np.any(i_mask):
                self.I_shunt += np.bincount(
                    gen_pos[i_mask],
                    weights=-gen_active[i_mask, DC_GEN_COLS["i_set"]],
                    minlength=self.I_shunt.size,
                )
            if np.any(v_mask):
                self._slack_gen_nodes = gen_pos[v_mask].astype(np.int32, copy=False)
                self._slack_gen_rows = gen_rows[v_mask].astype(np.int32, copy=False)
                if self.keep_node_objects:
                    for row_idx, node in zip(self._slack_gen_rows.tolist(), self._slack_gen_nodes.tolist()):
                        self.slack_gen_info.setdefault(node, []).append(row_idx)
            bad_ctrl = ~(p_mask | i_mask | v_mask)
            if np.any(bad_ctrl):
                raise ValueError(f"未知发电机控制类型: {gen_ctrl[int(np.where(bad_ctrl)[0][0])]}")
        self.alive_loads = []
        self.alive_generators = []

        # ---------- 2. 零阻抗支路处理（含小电阻支路归零 + 向量化稀疏连通分量 + 节点电位法） ----------
        zero_code_parts = []
        zero_dev_parts = []
        zero_i_parts = []
        zero_j_parts = []

        def append_zero_edges(table_key, table, cols, type_code: int):
            if table is None or not table.size:
                return
            positions = self._topology_terminal_solver_positions(
                table_key,
                table.shape[0],
                require_distinct_solver=True,
            )
            if positions is not None:
                rows, i_pos, j_pos = positions
            else:
                i_all = self._map_nodes_with_lookup(table[:, cols["i_node"]], node_lookup)
                j_all = self._map_nodes_with_lookup(table[:, cols["j_node"]], node_lookup)
                mask = (
                    (table[:, cols["run_stat"]] == 1)
                    & (i_all >= 0)
                    & (j_all >= 0)
                    & (i_all != j_all)
                )
                if "closed_status" in cols:
                    mask &= table[:, cols["closed_status"]] == 1
                rows = np.nonzero(mask)[0].astype(np.int32)
                i_pos = i_all[mask].astype(np.int32, copy=False)
                j_pos = j_all[mask].astype(np.int32, copy=False)
            if rows.size:
                zero_code_parts.append(np.full(rows.size, type_code, dtype=np.int8))
                zero_dev_parts.append(rows.astype(np.int32, copy=False))
                zero_i_parts.append(i_pos.astype(np.int32, copy=False))
                zero_j_parts.append(j_pos.astype(np.int32, copy=False))

        append_zero_edges("zero_branch", self.ppc["zero_branch"], DC_ZERO_BRANCH_COLS, 0)
        append_zero_edges("switch", self.ppc["switch"], DC_SWITCH_COLS, 1)
        append_zero_edges("break", self.ppc.get("break"), DC_BREAK_COLS, 2)

        # 将满足 |r| < zero_impedance_threshold 的直流支路安全纳入零阻抗支路体系 (type_code=3)
        self._collapsed_zero_branch_rows = np.empty(0, dtype=np.int32)
        dc_thr = float(getattr(self, "zero_impedance_threshold", 0.0))
        if self.branch_idx.size:
            small_r_all = dc_small_impedance_branch_mask(self.branch_r, dc_thr)
            # 两端已因闭合开关缩并至同一超级母线的零/小电阻线路直接剥离并记录，
            # 防止进入 1/r 或触发 ValueError(r=0.0)，后在回填阶段与并行闭合开关联合分流
            collapsed_small_r = small_r_all & (self.branch_i == self.branch_j)
            if np.any(collapsed_small_r):
                self._collapsed_zero_branch_rows = self.branch_idx[collapsed_small_r].astype(np.int32, copy=False)
                keep_nc = ~collapsed_small_r
                self.branch_idx = self.branch_idx[keep_nc]
                self.branch_i = self.branch_i[keep_nc]
                self.branch_j = self.branch_j[keep_nc]
                self.branch_r = self.branch_r[keep_nc]
                small_r_all = small_r_all[keep_nc]
            small_r_cand = small_r_all & (self.branch_i != self.branch_j)
            if np.any(small_r_cand):
                cand_pos = np.flatnonzero(small_r_cand).astype(np.int32)
                controlled_dc = np.zeros(self.N, dtype=bool)
                if self._slack_gen_nodes.size:
                    controlled_dc[self._slack_gen_nodes] = True
                # 同步保护 DCDC 定压端与外部定压节点，避免零阻抗连接两个独立定压源
                dcdc_tbl = self.ppc.get("dcdc")
                if dcdc_tbl is not None and dcdc_tbl.size:
                    dcdc_run = dcdc_tbl[:, DC_DCDC_COLS["run_stat"]] == 1
                    for n_col, c_col in (("i_node", "i_control_type"), ("j_node", "j_control_type")):
                        v_mask_dc = dcdc_run & (dcdc_tbl[:, DC_DCDC_COLS[c_col]].astype(np.int8, copy=False) == DC_CTRL_V)
                        if np.any(v_mask_dc):
                            mapped = self._map_nodes_with_lookup(dcdc_tbl[v_mask_dc, DC_DCDC_COLS[n_col]], node_lookup)
                            mapped = mapped[mapped >= 0]
                            if mapped.size:
                                controlled_dc[mapped] = True
                for ext_key in (
                    "_external_voltage_reference_node_ids",
                    "_external_voltage_control_node_ids",
                    "_external_dc_voltage_control_node_ids",
                ):
                    ext_ids = np.asarray(self.ppc.get(ext_key, ()), dtype=np.int64)
                    if ext_ids.size:
                        mapped = self._map_nodes_with_lookup(ext_ids, node_lookup)
                        mapped = mapped[mapped >= 0]
                        if mapped.size:
                            controlled_dc[mapped] = True
                ex_i = np.concatenate(zero_i_parts) if zero_i_parts else np.empty(0, dtype=np.int32)
                ex_j = np.concatenate(zero_j_parts) if zero_j_parts else np.empty(0, dtype=np.int32)
                force_zero_dc = np.abs(self.branch_r[cand_pos]) <= 1e-12
                accepted_dc = np.zeros(force_zero_dc.size, dtype=bool)
                # 先独立检验精确零电阻直流边并合入显式零阻抗边集，再筛选普通小电阻边
                if np.any(force_zero_dc):
                    f_dc = np.flatnonzero(force_zero_dc)
                    acc_f_dc = select_safe_zero_impedance_edges(
                        self.N,
                        controlled_dc,
                        ex_i,
                        ex_j,
                        self.branch_i[cand_pos[f_dc]],
                        self.branch_j[cand_pos[f_dc]],
                        force_zero_mask=np.zeros(f_dc.size, dtype=bool),
                    )
                    if not np.all(acc_f_dc):
                        raise ValueError(
                            "检测到精确零电阻直流线路直接短接两个独立定压母线，拓扑过约束不可解"
                        )
                    accepted_dc[f_dc] = True
                    ex_i = np.concatenate((ex_i, self.branch_i[cand_pos[f_dc]])).astype(np.int32, copy=False)
                    ex_j = np.concatenate((ex_j, self.branch_j[cand_pos[f_dc]])).astype(np.int32, copy=False)
                nf_dc = np.flatnonzero(~force_zero_dc)
                if nf_dc.size:
                    accepted_dc[nf_dc] = select_safe_zero_impedance_edges(
                        self.N,
                        controlled_dc,
                        ex_i,
                        ex_j,
                        self.branch_i[cand_pos[nf_dc]],
                        self.branch_j[cand_pos[nf_dc]],
                        force_zero_mask=np.zeros(nf_dc.size, dtype=bool),
                    )
                if np.any(accepted_dc):
                    as_zero_pos = cand_pos[accepted_dc]
                    zero_code_parts.append(np.full(as_zero_pos.size, 3, dtype=np.int8))
                    zero_dev_parts.append(self.branch_idx[as_zero_pos].astype(np.int32, copy=False))
                    zero_i_parts.append(self.branch_i[as_zero_pos].astype(np.int32, copy=False))
                    zero_j_parts.append(self.branch_j[as_zero_pos].astype(np.int32, copy=False))
                    keep_br = np.ones(self.branch_idx.size, dtype=bool)
                    keep_br[as_zero_pos] = False
                    self.branch_idx = self.branch_idx[keep_br]
                    self.branch_i = self.branch_i[keep_br]
                    self.branch_j = self.branch_j[keep_br]
                    self.branch_r = self.branch_r[keep_br]
        if np.any(self.branch_r <= 0.0):
            bad = int(np.where(self.branch_r <= 0.0)[0][0])
            raise ValueError(f"支路电阻必须为正数: r={self.branch_r[bad]}")

        # G 矩阵只包含线性电导；恒功率、恒电流和二次负荷项分开放入方程。
        rows_parts = []
        cols_parts = []
        data_parts = []
        if load_nodes_arr.size:
            rows_parts.append(load_nodes_arr)
            cols_parts.append(load_nodes_arr)
            data_parts.append(load_g_arr)

        if self.branch_idx.size:
            branch_g = 1.0 / self.branch_r
            rows_parts.append(np.concatenate((self.branch_i, self.branch_j, self.branch_i, self.branch_j)))
            cols_parts.append(np.concatenate((self.branch_i, self.branch_j, self.branch_j, self.branch_i)))
            data_parts.append(np.concatenate((branch_g, branch_g, -branch_g, -branch_g)))

        if rows_parts:
            G_rows = np.concatenate(rows_parts)
            G_cols = np.concatenate(cols_parts)
            G_data = np.concatenate(data_parts)
            G = csr_matrix((G_data, (G_rows, G_cols)), shape=(self.N, self.N))
        else:
            G = csr_matrix((self.N, self.N), dtype=np.float64)
        G.sum_duplicates()
        self.G = G

        if zero_dev_parts:
            self._zero_type_code = (
                zero_code_parts[0] if len(zero_code_parts) == 1 else np.concatenate(zero_code_parts)
            )
            self.zero_dev_idx = (
                zero_dev_parts[0] if len(zero_dev_parts) == 1 else np.concatenate(zero_dev_parts)
            )
            self.zero_i = zero_i_parts[0] if len(zero_i_parts) == 1 else np.concatenate(zero_i_parts)
            self.zero_j = zero_j_parts[0] if len(zero_j_parts) == 1 else np.concatenate(zero_j_parts)
        else:
            self._zero_type_code = np.empty(0, dtype=np.int8)
            self.zero_dev_idx = np.empty(0, dtype=np.int32)
            self.zero_i = np.empty(0, dtype=np.int32)
            self.zero_j = np.empty(0, dtype=np.int32)

        # 零阻抗网络跨节点定压源一致性与冗余过滤（含跨中间节点串接、预缩并超级母线异压校验及外部电压参考节点）：
        # 同定压值冗余连接安全跳过，不同设定电压短接显式报错防过约束奇异。
        ext_ref_ids = np.asarray(self.ppc.get("_external_voltage_reference_node_ids", ()), dtype=np.int64).reshape(-1)
        ext_ref_entries: list[tuple[int, int, float]] = []
        if ext_ref_ids.size and hasattr(self, "alive_node_ids") and self.alive_node_ids.size:
            hyb_dc_ref_exclude = set(
                int(x)
                for x in np.concatenate(
                    (
                        np.asarray(self.ppc.get("_hybrid_dcac_voltage_reference_node_ids", ()), dtype=np.int64).reshape(-1),
                        np.asarray(self.ppc.get("_external_dc_voltage_control_node_ids", ()), dtype=np.int64).reshape(-1),
                    )
                ).tolist()
            )
            ext_ref_pu_raw = self.ppc.get("_external_voltage_reference_pu")
            ext_ref_pu_map: dict[int, float] = {}
            if isinstance(ext_ref_pu_raw, dict):
                for rk, rv in ext_ref_pu_raw.items():
                    try:
                        ext_ref_pu_map[int(rk)] = float(rv)
                    except (TypeError, ValueError):
                        pass
            elif ext_ref_pu_raw is not None:
                pu_arr = np.asarray(ext_ref_pu_raw, dtype=np.float64).reshape(-1)
                if pu_arr.size == ext_ref_ids.size:
                    for nid_i, pv_i in zip(ext_ref_ids.tolist(), pu_arr.tolist()):
                        ext_ref_pu_map[int(nid_i)] = float(pv_i)
            keep_ext_ids = np.asarray(
                [int(nid) for nid in ext_ref_ids.tolist() if int(nid) not in hyb_dc_ref_exclude],
                dtype=np.int64,
            )
            if keep_ext_ids.size:
                ext_pos = self._map_nodes_with_lookup(keep_ext_ids, node_lookup)
                valid_ext = (ext_pos >= 0) & (ext_pos < self.N)
                if np.any(valid_ext):
                    bus_arr_ref = self.ppc["bus"]
                    bus_idx_to_v = (
                        {
                            int(bus_arr_ref[bi, DC_BUS_COLS["idx"]]): float(bus_arr_ref[bi, DC_BUS_COLS["voltage"]])
                            for bi in range(bus_arr_ref.shape[0])
                        }
                        if (bus_arr_ref is not None and bus_arr_ref.ndim == 2 and bus_arr_ref.shape[0] > 0)
                        else {}
                    )
                    for nid_i, ep_i in zip(keep_ext_ids[valid_ext].tolist(), ext_pos[valid_ext].tolist()):
                        v_ref = ext_ref_pu_map.get(int(nid_i), bus_idx_to_v.get(int(nid_i), 1.0))
                        if not np.isfinite(v_ref) or v_ref <= 0.0:
                            v_ref = 1.0
                        ext_ref_entries.append((int(ep_i), int(nid_i), float(v_ref)))

        _dc_sup_v_by_pos: Dict[int, Dict[int, list]] = {}
        slack_v_map: Dict[int, float] = {}
        if self._slack_gen_nodes.size > 0 and self._slack_gen_rows.size > 0:
            v_set_sl = np.asarray(gen[self._slack_gen_rows, DC_GEN_COLS["v_set"]], dtype=np.float64)
            orig_n_sl = np.asarray(gen[self._slack_gen_rows, DC_GEN_COLS["node"]], dtype=np.int64)
            for _sp_i, _on_i, _vs_i in zip(self._slack_gen_nodes.tolist(), orig_n_sl.tolist(), v_set_sl.tolist()):
                _dc_sup_v_by_pos.setdefault(int(_sp_i), {}).setdefault(int(_on_i), []).append(float(_vs_i))
            v_cnt_sl = np.bincount(self._slack_gen_nodes, minlength=self.N)
            v_sum_sl = np.bincount(self._slack_gen_nodes, weights=v_set_sl, minlength=self.N)
            for sn_i in np.flatnonzero(v_cnt_sl > 0).tolist():
                slack_v_map[int(sn_i)] = float(v_sum_sl[sn_i] / v_cnt_sl[sn_i])
        for _ep_i, _on_i, _vr_i in ext_ref_entries:
            _dc_sup_v_by_pos.setdefault(_ep_i, {}).setdefault(_on_i, []).append(_vr_i)
            if _ep_i not in slack_v_map:
                slack_v_map[_ep_i] = _vr_i
        for _sp_i, _orig_map in _dc_sup_v_by_pos.items():
            if len(_orig_map) >= 2:
                _v_means_dc = [float(np.mean(_vs)) for _vs in _orig_map.values()]
                _v_lo_dc, _v_hi_dc = min(_v_means_dc), max(_v_means_dc)
                if abs(_v_hi_dc - _v_lo_dc) > 1.0e-10:
                    raise ValueError(
                        f"检测到零阻抗支路短接不同电压设定值的直流定压源 (V={_v_lo_dc:.6g} vs {_v_hi_dc:.6g})，拓扑过约束不可解"
                    )
        if self.zero_i.size > 0 and len(slack_v_map) >= 2:
            dsu_p = list(range(self.N))
            comp_ref = [n_i if n_i in slack_v_map else -1 for n_i in range(self.N)]

            def _find_dc(u_i: int) -> int:
                while dsu_p[u_i] != u_i:
                    dsu_p[u_i] = dsu_p[dsu_p[u_i]]
                    u_i = dsu_p[u_i]
                return u_i

            keep_z = np.ones(self.zero_i.size, dtype=bool)
            for e_k in range(int(self.zero_i.size)):
                ra = _find_dc(int(self.zero_i[e_k]))
                rb = _find_dc(int(self.zero_j[e_k]))
                if ra == rb:
                    continue
                ref_a = comp_ref[ra]
                ref_b = comp_ref[rb]
                if ref_a >= 0 and ref_b >= 0:
                    va = slack_v_map[ref_a]
                    vb = slack_v_map[ref_b]
                    if abs(va - vb) <= 1.0e-10:
                        keep_z[e_k] = False
                        continue
                    raise ValueError(
                        f"检测到零阻抗支路短接不同电压设定值的直流定压源 (V={va:.6g} vs {vb:.6g})，拓扑过约束不可解"
                    )
                dsu_p[rb] = ra
                if ref_a < 0 and ref_b >= 0:
                    comp_ref[ra] = ref_b
            if not np.all(keep_z):
                self._zero_type_code = self._zero_type_code[keep_z]
                self.zero_dev_idx = self.zero_dev_idx[keep_z]
                self.zero_i = self.zero_i[keep_z]
                self.zero_j = self.zero_j[keep_z]

        comp_res = build_zero_branch_components_fast(
            self.zero_i,
            self.zero_j,
            build_lists=self.keep_node_objects,
        )
        self.N_phi = int(comp_res["phi_node"].size)
        self.ref_phi_idx = comp_res["ref_phi_idx"]
        self.zero_phi_a = comp_res["phi_a"]
        self.zero_phi_b = comp_res["phi_b"]
        tree_edge_indices = comp_res["tree_edge_indices"]
        if tree_edge_indices.size:
            self.zero_con_i = self.zero_i[tree_edge_indices]
            self.zero_con_j = self.zero_j[tree_edge_indices]
        else:
            self.zero_con_i = self.zero_con_j = np.empty(0, dtype=np.int32)

        self.comp_nodes = comp_res["comp_nodes"]
        self.comp_tree_edges = comp_res["comp_tree_edges"]
        if self.keep_node_objects and self.zero_dev_idx.size:
            _code_labels = ("Z", "S", "B", "L")
            z_labels = [_code_labels[c] for c in self._zero_type_code.tolist()]
            self.zero_edges = list(zip(z_labels, self.zero_dev_idx.tolist(), self.zero_i.tolist(), self.zero_j.tolist()))
            self.zero_branch_info = list(
                zip(
                    z_labels,
                    self.zero_dev_idx.tolist(),
                    self.zero_i.tolist(),
                    self.zero_j.tolist(),
                    self.zero_phi_a.tolist(),
                    self.zero_phi_b.tolist(),
                )
            )
            self.zero_type = np.asarray(z_labels, dtype=object)
        else:
            self.zero_edges = []
            self.zero_branch_info = []
            self.zero_type = np.empty(0, dtype=object)

        # ---------- 3. DC-DC变流器 ----------
        dcdc = self.ppc["dcdc"]
        if dcdc.size:
            dcdc_positions = self._topology_terminal_solver_positions("dcdc", dcdc.shape[0])
            if dcdc_positions is not None:
                self.dcdc_idx, self.dcdc_i, self.dcdc_j = dcdc_positions
                dcdc_mask = np.zeros(dcdc.shape[0], dtype=bool)
                dcdc_mask[self.dcdc_idx] = True
            else:
                dcdc_i_all = self._map_nodes_with_lookup(dcdc[:, DC_DCDC_COLS["i_node"]], node_lookup)
                dcdc_j_all = self._map_nodes_with_lookup(dcdc[:, DC_DCDC_COLS["j_node"]], node_lookup)
                dcdc_mask = (
                    (dcdc[:, DC_DCDC_COLS["run_stat"]] == 1)
                    & (dcdc_i_all >= 0)
                    & (dcdc_j_all >= 0)
                )
                self.dcdc_idx = np.nonzero(dcdc_mask)[0].astype(np.int32)
                self.dcdc_i = dcdc_i_all[dcdc_mask].astype(np.int32, copy=False)
                self.dcdc_j = dcdc_j_all[dcdc_mask].astype(np.int32, copy=False)
            dcdc_active = dcdc[dcdc_mask]
            self.dcdc_i_ctrl_code = dcdc_active[:, DC_DCDC_COLS["i_control_type"]].astype(np.int8, copy=False)
            self.dcdc_j_ctrl_code = dcdc_active[:, DC_DCDC_COLS["j_control_type"]].astype(np.int8, copy=False)
            self.dcdc_p_set = dcdc_active[:, DC_DCDC_COLS["p_set"]].astype(np.float64, copy=False)
            self.dcdc_i_set = dcdc_active[:, DC_DCDC_COLS["i_set"]].astype(np.float64, copy=False)
            self.dcdc_v_set = dcdc_active[:, DC_DCDC_COLS["v_set"]].astype(np.float64, copy=False)
            self.dcdc_r1 = dcdc_active[:, DC_DCDC_COLS["r1"]].astype(np.float64, copy=False)
            self.dcdc_r2 = dcdc_active[:, DC_DCDC_COLS["r2"]].astype(np.float64, copy=False)
        else:
            self.dcdc_idx = self.dcdc_i = self.dcdc_j = np.array([], dtype=np.int32)
            self.dcdc_i_ctrl_code = np.array([], dtype=np.int8)
            self.dcdc_j_ctrl_code = np.array([], dtype=np.int8)
            self.dcdc_p_set = self.dcdc_i_set = self.dcdc_v_set = np.array([], dtype=np.float64)
            self.dcdc_r1 = self.dcdc_r2 = np.array([], dtype=np.float64)
        self.N_dcdc = self.dcdc_idx.size
        self.dcdc_ctrl = self.dcdc_i_ctrl_code
        valid_dcdc_ctrl = np.asarray([DC_CTRL_P, DC_CTRL_V, DC_CTRL_I, DC_CTRL_NONE], dtype=np.int8)
        i_active_ctrl = self.dcdc_i_ctrl_code != DC_CTRL_NONE
        j_active_ctrl = self.dcdc_j_ctrl_code != DC_CTRL_NONE
        bad_ctrl = (
            ~np.isin(self.dcdc_i_ctrl_code, valid_dcdc_ctrl)
            | ~np.isin(self.dcdc_j_ctrl_code, valid_dcdc_ctrl)
            | (i_active_ctrl == j_active_ctrl)
        )
        if np.any(bad_ctrl):
            bad_pos = int(np.flatnonzero(bad_ctrl)[0])
            raise ValueError(
                "DCDCConverter 控制类型必须且只能一端为 P/V/I，另一端为 NONE；"
                f"第 {bad_pos + 1} 个活动 DCDC 为 "
                f"i_control_type={int(self.dcdc_i_ctrl_code[bad_pos])}, "
                f"j_control_type={int(self.dcdc_j_ctrl_code[bad_pos])}"
            )

        # ---------- 4. 确定松弛节点（纯 NumPy 向量化求均值，并兼容外部电压参考节点） ----------
        gen = self.ppc["gen"]
        v_counts = np.zeros(self.N, dtype=np.int64)
        v_sums = np.zeros(self.N, dtype=np.float64)
        if self._slack_gen_nodes.size:
            v_counts += np.bincount(self._slack_gen_nodes, minlength=self.N)
            v_sums += np.bincount(
                self._slack_gen_nodes,
                weights=gen[self._slack_gen_rows, DC_GEN_COLS["v_set"]],
                minlength=self.N,
            )
        for ep, _nid_i, v_ref in ext_ref_entries:
            if v_counts[ep] == 0:
                v_counts[ep] = 1
                v_sums[ep] = float(v_ref)
        if np.any(v_counts > 0):
            self.slack_node_arr = np.flatnonzero(v_counts).astype(np.int32, copy=False)
            self.slack_value_arr = (
                v_sums[self.slack_node_arr] / v_counts[self.slack_node_arr]
            ).astype(np.float64, copy=False)
        else:
            self.slack_node_arr = np.empty(0, dtype=np.int32)
            self.slack_value_arr = np.empty(0, dtype=np.float64)
        self._slack_nodes_cache = None

        # ---------- 5. 变量定义 ----------
        # 前 N 个变量是节点电压；随后是零阻抗连通分量的 phi。
        # array/summary/none 模式消去 DCDC j 端功率，j 端由损耗方程闭式回算。
        # 当存在多台 j 侧定压 DCDC 并联控同一母线时禁用消去，保证所有 result_mode 求解完全一致的 p_to 均分物理方程。
        # 已补齐消元态下并联 j 侧定压 DCDC 的统一 p_to 均分方程与精确 6 项解析偏导，可无条件启用消元缩维
        self.dcdc_eliminate_pj = bool(self.N_dcdc and self._should_eliminate_dcdc_j_power())
        dcdc_var_count = self.N_dcdc if self.dcdc_eliminate_pj else self.N_dcdc * 2
        self.total_vars = self.N + self.N_phi + dcdc_var_count
        x = np.zeros(self.total_vars, dtype=np.float64)
        x[:self.N] = 1.0
        if self.slack_node_arr.size:
            x[self.slack_node_arr] = self.slack_value_arr
            # 将平衡机设定电压同步传播至所属零阻抗连通分量的所有节点，避免首步等电位跳变
            if self.N_phi > 0 and self.zero_i.size:
                phi_nodes = np.asarray(comp_res["phi_node"], dtype=np.int32)
                phi_comps = np.asarray(comp_res["phi_comp"], dtype=np.int32)
                n_comp = int(comp_res["n_comp"])
                if n_comp > 0 and phi_nodes.size == phi_comps.size:
                    slack_v_full = np.full(self.N, np.nan, dtype=np.float64)
                    slack_v_full[self.slack_node_arr] = self.slack_value_arr
                    comp_v = np.full(n_comp, np.nan, dtype=np.float64)
                    has_sv = np.isfinite(slack_v_full[phi_nodes])
                    if np.any(has_sv):
                        comp_v[phi_comps[has_sv]] = slack_v_full[phi_nodes[has_sv]]
                        propagated = comp_v[phi_comps]
                        upd = np.isfinite(propagated)
                        if np.any(upd):
                            x[phi_nodes[upd]] = propagated[upd]

        # ---------- 6. 节点分类 ----------
        known_mask = np.zeros(self.N, dtype=bool)
        if self.slack_node_arr.size:
            known_mask[self.slack_node_arr] = True
        self.unknown_nodes = np.where(~known_mask)[0].astype(np.int32)
        self.n_unknown = self.unknown_nodes.size
        self.n_known = self.slack_node_arr.size
        self.node_eq = np.full(self.N, -1, dtype=np.int32)
        self.node_eq[self.unknown_nodes] = np.arange(self.n_unknown, dtype=np.int32)

        self.n_zero_constraint = self.zero_con_i.size
        self.n_phi_fix = self.ref_phi_idx.size
        self.n_dcdc = self.N_dcdc

        dcdc_eq_count = self.n_dcdc if self.dcdc_eliminate_pj else self.n_dcdc * 2
        self.total_eq = self.n_unknown + self.n_known + self.n_zero_constraint + self.n_phi_fix + dcdc_eq_count
        if self.total_vars != self.total_eq:
            if self.verbose:
                print(f"警告：变量数({self.total_vars})与方程数({self.total_eq})不匹配，请检查零阻抗支路设置。")

        if self.verbose:
            print(f"预处理完成：节点数 {self.N}, 变量数 {self.total_vars}, 方程数 {self.total_eq}")

        self.eq_unknown_start = 0
        self.eq_known_start = self.eq_unknown_start + self.n_unknown
        self.eq_zero_start = self.eq_known_start + self.n_known
        self.eq_phi_start = self.eq_zero_start + self.n_zero_constraint
        self.eq_dcdc_start = self.eq_phi_start + self.n_phi_fix

        if not self.keep_node_objects:
            self.unknown_map = {}
        else:
            self.unknown_map = {int(node): int(i) for i, node in enumerate(self.unknown_nodes)}
        self.zero_con_rows = self.eq_zero_start + np.arange(self.n_zero_constraint, dtype=np.int32)
        self.phi_fix_rows = self.eq_phi_start + np.arange(self.n_phi_fix, dtype=np.int32)
        self.dcdc_seq = np.arange(self.N_dcdc, dtype=np.int32)
        if self.dcdc_eliminate_pj:
            self.dcdc_p_col = self.N + self.N_phi + self.dcdc_seq
            self.dcdc_q_col = np.array([], dtype=np.int32)
            self.dcdc_eq_ctrl = self.eq_dcdc_start + self.dcdc_seq
            self.dcdc_eq_loss = np.array([], dtype=np.int32)
        else:
            self.dcdc_p_col = self.N + self.N_phi + 2 * self.dcdc_seq
            self.dcdc_q_col = self.dcdc_p_col + 1
            self.dcdc_eq_ctrl = self.eq_dcdc_start + 2 * self.dcdc_seq
            self.dcdc_eq_loss = self.dcdc_eq_ctrl + 1
        self.dcdc_i_ctrl_p_mask = self.dcdc_i_ctrl_code == DC_CTRL_P
        self.dcdc_i_ctrl_v_mask = self.dcdc_i_ctrl_code == DC_CTRL_V
        self.dcdc_i_ctrl_i_mask = self.dcdc_i_ctrl_code == DC_CTRL_I
        self.dcdc_j_ctrl_p_mask = self.dcdc_j_ctrl_code == DC_CTRL_P
        self.dcdc_j_ctrl_v_mask = self.dcdc_j_ctrl_code == DC_CTRL_V
        self.dcdc_j_ctrl_i_mask = self.dcdc_j_ctrl_code == DC_CTRL_I
        (
            self.dcdc_i_v_avg_set,
            self.dcdc_i_v_rep_mask,
            self.dcdc_i_v_share_mask,
            self.dcdc_i_v_ref_idx,
        ) = _build_group_share_metadata(self.dcdc_i, self.dcdc_v_set, self.dcdc_i_ctrl_v_mask)
        (
            self.dcdc_j_v_avg_set,
            self.dcdc_j_v_rep_mask,
            self.dcdc_j_v_share_mask,
            self.dcdc_j_v_ref_idx,
        ) = _build_group_share_metadata(self.dcdc_j, self.dcdc_v_set, self.dcdc_j_ctrl_v_mask)
        # 校验 DCDC 自环、跨侧重复定压以及 DCDC 定压端与直流平衡母线冲突，防止雅可比出现重复定压方程必奇异
        if self.N_dcdc:
            self_loop = self.dcdc_i == self.dcdc_j
            if np.any(self_loop):
                bad_k = int(np.flatnonzero(self_loop)[0])
                raise ValueError(
                    f"DCDCConverter 存在自环（i_node == j_node, pos={int(self.dcdc_i[bad_k])}）"
                )
            if np.any(self.dcdc_i_ctrl_v_mask) and np.any(self.dcdc_j_ctrl_v_mask):
                cross_dc_v = np.intersect1d(
                    self.dcdc_i[self.dcdc_i_ctrl_v_mask],
                    self.dcdc_j[self.dcdc_j_ctrl_v_mask],
                )
                if cross_dc_v.size:
                    raise ValueError(
                        f"DCDCConverter 跨侧（i 侧与 j 侧）对同一 DC 母线 pos={int(cross_dc_v[0])} 施加重复定压控制"
                    )
            if self.slack_node_arr.size:
                dcdc_v_nodes = np.concatenate(
                    (
                        self.dcdc_i[self.dcdc_i_ctrl_v_mask],
                        self.dcdc_j[self.dcdc_j_ctrl_v_mask],
                    )
                )
                if dcdc_v_nodes.size:
                    slack_conflict = np.intersect1d(dcdc_v_nodes, self.slack_node_arr)
                    if slack_conflict.size:
                        raise ValueError(
                            f"DCDCConverter 定压控制端与 DC 平衡母线冲突 (pos={int(slack_conflict[0])})"
                        )
        if self.N_dcdc:
            if np.any(self.dcdc_i_ctrl_v_mask):
                i_nodes, inverse = np.unique(self.dcdc_i[self.dcdc_i_ctrl_v_mask], return_inverse=True)
                avg = np.bincount(
                    inverse,
                    weights=self.dcdc_i_v_avg_set[self.dcdc_i_ctrl_v_mask],
                ) / np.bincount(inverse)
                x[i_nodes] = avg
            if np.any(self.dcdc_j_ctrl_v_mask):
                j_nodes, inverse = np.unique(self.dcdc_j[self.dcdc_j_ctrl_v_mask], return_inverse=True)
                avg = np.bincount(
                    inverse,
                    weights=self.dcdc_j_v_avg_set[self.dcdc_j_ctrl_v_mask],
                ) / np.bincount(inverse)
                x[j_nodes] = avg
            pi_seed = self.P_const[self.dcdc_i].astype(np.float64, copy=True)
            if np.any(self.dcdc_i_ctrl_p_mask):
                pi_seed[self.dcdc_i_ctrl_p_mask] = self.dcdc_p_set[self.dcdc_i_ctrl_p_mask]
            if np.any(self.dcdc_i_ctrl_i_mask):
                pi_seed[self.dcdc_i_ctrl_i_mask] = (
                    self.dcdc_i_set[self.dcdc_i_ctrl_i_mask] * x[self.dcdc_i[self.dcdc_i_ctrl_i_mask]]
                )
            if self.dcdc_eliminate_pj:
                if np.any(self.dcdc_j_ctrl_p_mask):
                    pi_seed[self.dcdc_j_ctrl_p_mask] = -self.dcdc_p_set[self.dcdc_j_ctrl_p_mask]
                if np.any(self.dcdc_j_ctrl_i_mask):
                    pi_seed[self.dcdc_j_ctrl_i_mask] = -(
                        self.dcdc_i_set[self.dcdc_j_ctrl_i_mask] * x[self.dcdc_j[self.dcdc_j_ctrl_i_mask]]
                    )
            x[self.dcdc_p_col] = pi_seed
            if not self.dcdc_eliminate_pj:
                q_seed = -pi_seed
                if np.any(self.dcdc_j_ctrl_p_mask):
                    q_seed[self.dcdc_j_ctrl_p_mask] = self.dcdc_p_set[self.dcdc_j_ctrl_p_mask]
                if np.any(self.dcdc_j_ctrl_i_mask):
                    q_seed[self.dcdc_j_ctrl_i_mask] = (
                        self.dcdc_i_set[self.dcdc_j_ctrl_i_mask] * x[self.dcdc_j[self.dcdc_j_ctrl_i_mask]]
                    )
                x[self.dcdc_q_col] = q_seed
        self.dcdc_ones = np.ones(self.N_dcdc, dtype=np.float64)
        require_finite_lf_values("DC", P_const=self.P_const, I_shunt=self.I_shunt, G=self.G.data)
        self._prepare_static_jacobian_indices()
        self.G = G
        self.x = x
        self._initial_flat_x = x.copy()

        return

    def _prepare_static_jacobian_indices(self):
        """Precompute Jacobian row/column indices that are constant across Newton steps."""
        self.zero_i_eq = self.node_eq[self.zero_i] if self.zero_i.size else np.array([], dtype=np.int32)
        self.zero_j_eq = self.node_eq[self.zero_j] if self.zero_j.size else np.array([], dtype=np.int32)
        self.zero_i_unknown_mask = self.zero_i_eq >= 0
        self.zero_j_unknown_mask = self.zero_j_eq >= 0
        self.zero_i_unknown_count = int(np.count_nonzero(self.zero_i_unknown_mask))
        self.zero_j_unknown_count = int(np.count_nonzero(self.zero_j_unknown_mask))
        if self.zero_i_unknown_count:
            self.zero_i_rows_jac = np.repeat(self.zero_i_eq[self.zero_i_unknown_mask], 3)
            self.zero_i_cols_jac = np.empty(3 * self.zero_i_unknown_count, dtype=np.int32)
            self.zero_i_cols_jac[0::3] = self.N + self.zero_phi_a[self.zero_i_unknown_mask]
            self.zero_i_cols_jac[1::3] = self.N + self.zero_phi_b[self.zero_i_unknown_mask]
            self.zero_i_cols_jac[2::3] = self.zero_i[self.zero_i_unknown_mask]
        else:
            self.zero_i_rows_jac = self.zero_i_cols_jac = np.array([], dtype=np.int32)
        if self.zero_j_unknown_count:
            self.zero_j_rows_jac = np.repeat(self.zero_j_eq[self.zero_j_unknown_mask], 3)
            self.zero_j_cols_jac = np.empty(3 * self.zero_j_unknown_count, dtype=np.int32)
            self.zero_j_cols_jac[0::3] = self.N + self.zero_phi_a[self.zero_j_unknown_mask]
            self.zero_j_cols_jac[1::3] = self.N + self.zero_phi_b[self.zero_j_unknown_mask]
            self.zero_j_cols_jac[2::3] = self.zero_j[self.zero_j_unknown_mask]
        else:
            self.zero_j_rows_jac = self.zero_j_cols_jac = np.array([], dtype=np.int32)

        if self.n_known:
            self.known_rows_jac = self.eq_known_start + np.arange(self.n_known, dtype=np.int32)
            self.known_cols_jac = self.slack_node_arr
            self.known_data_jac = np.ones(self.n_known, dtype=np.float64)
        else:
            self.known_rows_jac = self.known_cols_jac = np.array([], dtype=np.int32)
            self.known_data_jac = np.array([], dtype=np.float64)

        if self.n_zero_constraint:
            self.zero_con_rows_jac = np.repeat(self.zero_con_rows, 2)
            self.zero_con_cols_jac = np.empty(2 * self.n_zero_constraint, dtype=np.int32)
            self.zero_con_data_jac = np.empty(2 * self.n_zero_constraint, dtype=np.float64)
            self.zero_con_cols_jac[0::2] = self.zero_con_i
            self.zero_con_cols_jac[1::2] = self.zero_con_j
            self.zero_con_data_jac[0::2] = 1.0
            self.zero_con_data_jac[1::2] = -1.0
        else:
            self.zero_con_rows_jac = self.zero_con_cols_jac = np.array([], dtype=np.int32)
            self.zero_con_data_jac = np.array([], dtype=np.float64)

        if self.n_phi_fix:
            self.phi_fix_cols_jac = self.N + self.ref_phi_idx
            self.phi_fix_data_jac = np.ones(self.n_phi_fix, dtype=np.float64)
        else:
            self.phi_fix_cols_jac = np.array([], dtype=np.int32)
            self.phi_fix_data_jac = np.array([], dtype=np.float64)

        if self.N_dcdc:
            self.dcdc_i_eq = self.node_eq[self.dcdc_i]
            self.dcdc_j_eq = self.node_eq[self.dcdc_j]
            self.dcdc_i_unknown_mask = self.dcdc_i_eq >= 0
            self.dcdc_j_unknown_mask = self.dcdc_j_eq >= 0
            self.dcdc_i_unknown_idx = np.where(self.dcdc_i_unknown_mask)[0].astype(np.int32)
            self.dcdc_j_unknown_idx = np.where(self.dcdc_j_unknown_mask)[0].astype(np.int32)
            self.dcdc_i_eq_rows_jac = self.dcdc_i_eq[self.dcdc_i_unknown_mask]
            self.dcdc_i_eq_cols_jac = self.dcdc_p_col[self.dcdc_i_unknown_idx]
            self.dcdc_i_eq_data_jac = np.ones(self.dcdc_i_unknown_idx.size, dtype=np.float64)
            if self.dcdc_eliminate_pj:
                self.dcdc_j_eq_rows_jac = np.repeat(self.dcdc_j_eq[self.dcdc_j_unknown_mask], 3)
                self.dcdc_j_eq_cols_jac = np.empty(3 * self.dcdc_j_unknown_idx.size, dtype=np.int32)
                self.dcdc_j_eq_cols_jac[0::3] = self.dcdc_p_col[self.dcdc_j_unknown_idx]
                self.dcdc_j_eq_cols_jac[1::3] = self.dcdc_i[self.dcdc_j_unknown_idx]
                self.dcdc_j_eq_cols_jac[2::3] = self.dcdc_j[self.dcdc_j_unknown_idx]
                self.dcdc_j_eq_data_jac = np.empty(3 * self.dcdc_j_unknown_idx.size, dtype=np.float64)
            else:
                self.dcdc_j_eq_rows_jac = self.dcdc_j_eq[self.dcdc_j_unknown_mask]
                self.dcdc_j_eq_cols_jac = self.dcdc_q_col[self.dcdc_j_unknown_idx]
                self.dcdc_j_eq_data_jac = np.ones(self.dcdc_j_unknown_idx.size, dtype=np.float64)

            ctrl_static_rows = []
            ctrl_static_cols = []
            ctrl_static_data = []

            i_p_idx = np.flatnonzero(self.dcdc_i_ctrl_p_mask).astype(np.int32, copy=False)
            if i_p_idx.size:
                ctrl_static_rows.append(self.dcdc_eq_ctrl[i_p_idx])
                ctrl_static_cols.append(self.dcdc_p_col[i_p_idx])
                ctrl_static_data.append(np.ones(i_p_idx.size, dtype=np.float64))
            i_v_idx = np.flatnonzero(self.dcdc_i_ctrl_v_mask).astype(np.int32, copy=False)
            if i_v_idx.size:
                i_v_rep = i_v_idx[self.dcdc_i_v_rep_mask[i_v_idx]]
                i_v_share = i_v_idx[self.dcdc_i_v_share_mask[i_v_idx]]
                if i_v_rep.size:
                    ctrl_static_rows.append(self.dcdc_eq_ctrl[i_v_rep])
                    ctrl_static_cols.append(self.dcdc_i[i_v_rep])
                    ctrl_static_data.append(np.ones(i_v_rep.size, dtype=np.float64))
                if i_v_share.size:
                    ref = self.dcdc_i_v_ref_idx[i_v_share]
                    rows = np.repeat(self.dcdc_eq_ctrl[i_v_share], 2)
                    cols = np.empty(2 * i_v_share.size, dtype=np.int32)
                    data = np.empty(2 * i_v_share.size, dtype=np.float64)
                    cols[0::2] = self.dcdc_p_col[i_v_share]
                    cols[1::2] = self.dcdc_p_col[ref]
                    data[0::2] = 1.0
                    data[1::2] = -1.0
                    ctrl_static_rows.append(rows)
                    ctrl_static_cols.append(cols)
                    ctrl_static_data.append(data)
            i_i_idx = np.flatnonzero(self.dcdc_i_ctrl_i_mask).astype(np.int32, copy=False)
            if i_i_idx.size:
                ctrl_static_rows.append(np.repeat(self.dcdc_eq_ctrl[i_i_idx], 2))
                cols = np.empty(2 * i_i_idx.size, dtype=np.int32)
                cols[0::2] = self.dcdc_p_col[i_i_idx]
                cols[1::2] = self.dcdc_i[i_i_idx]
                data = np.empty(2 * i_i_idx.size, dtype=np.float64)
                data[0::2] = 1.0
                data[1::2] = -self.dcdc_i_set[i_i_idx]
                ctrl_static_cols.append(cols)
                ctrl_static_data.append(data)
            j_v_idx = np.flatnonzero(self.dcdc_j_ctrl_v_mask).astype(np.int32, copy=False)
            if j_v_idx.size:
                j_v_rep = j_v_idx[self.dcdc_j_v_rep_mask[j_v_idx]]
                j_v_share = j_v_idx[self.dcdc_j_v_share_mask[j_v_idx]]
                if j_v_rep.size:
                    ctrl_static_rows.append(self.dcdc_eq_ctrl[j_v_rep])
                    ctrl_static_cols.append(self.dcdc_j[j_v_rep])
                    ctrl_static_data.append(np.ones(j_v_rep.size, dtype=np.float64))
                if j_v_share.size and (not self.dcdc_eliminate_pj):
                    ref = self.dcdc_j_v_ref_idx[j_v_share]
                    rows = np.repeat(self.dcdc_eq_ctrl[j_v_share], 2)
                    cols = np.empty(2 * j_v_share.size, dtype=np.int32)
                    data = np.empty(2 * j_v_share.size, dtype=np.float64)
                    cols[0::2] = self.dcdc_q_col[j_v_share]
                    cols[1::2] = self.dcdc_q_col[ref]
                    data[0::2] = 1.0
                    data[1::2] = -1.0
                    ctrl_static_rows.append(rows)
                    ctrl_static_cols.append(cols)
                    ctrl_static_data.append(data)
            if not self.dcdc_eliminate_pj:
                j_p_idx = np.flatnonzero(self.dcdc_j_ctrl_p_mask).astype(np.int32, copy=False)
                if j_p_idx.size:
                    ctrl_static_rows.append(self.dcdc_eq_ctrl[j_p_idx])
                    ctrl_static_cols.append(self.dcdc_q_col[j_p_idx])
                    ctrl_static_data.append(np.ones(j_p_idx.size, dtype=np.float64))
                j_i_idx = np.flatnonzero(self.dcdc_j_ctrl_i_mask).astype(np.int32, copy=False)
                if j_i_idx.size:
                    ctrl_static_rows.append(np.repeat(self.dcdc_eq_ctrl[j_i_idx], 2))
                    cols = np.empty(2 * j_i_idx.size, dtype=np.int32)
                    cols[0::2] = self.dcdc_q_col[j_i_idx]
                    cols[1::2] = self.dcdc_j[j_i_idx]
                    data = np.empty(2 * j_i_idx.size, dtype=np.float64)
                    data[0::2] = 1.0
                    data[1::2] = -self.dcdc_i_set[j_i_idx]
                    ctrl_static_cols.append(cols)
                    ctrl_static_data.append(data)
            if ctrl_static_rows:
                self.dcdc_ctrl_static_rows_jac = np.concatenate(ctrl_static_rows).astype(np.int32, copy=False)
                self.dcdc_ctrl_static_cols_jac = np.concatenate(ctrl_static_cols).astype(np.int32, copy=False)
                self.dcdc_ctrl_static_data_jac = np.concatenate(ctrl_static_data).astype(np.float64, copy=False)
            else:
                self.dcdc_ctrl_static_rows_jac = self.dcdc_ctrl_static_cols_jac = np.array([], dtype=np.int32)
                self.dcdc_ctrl_static_data_jac = np.array([], dtype=np.float64)
            if self.dcdc_eliminate_pj:
                self.dcdc_ctrl_j_dynamic_idx = np.flatnonzero(
                    self.dcdc_j_ctrl_p_mask | self.dcdc_j_ctrl_i_mask
                ).astype(np.int32, copy=False)
                if self.dcdc_ctrl_j_dynamic_idx.size:
                    idx = self.dcdc_ctrl_j_dynamic_idx
                    self.dcdc_ctrl_j_dynamic_i_mask = self.dcdc_j_ctrl_i_mask[idx]
                    self.dcdc_ctrl_j_dynamic_rows_jac = np.repeat(self.dcdc_eq_ctrl[idx], 3)
                    self.dcdc_ctrl_j_dynamic_cols_jac = np.empty(3 * idx.size, dtype=np.int32)
                    self.dcdc_ctrl_j_dynamic_cols_jac[0::3] = self.dcdc_p_col[idx]
                    self.dcdc_ctrl_j_dynamic_cols_jac[1::3] = self.dcdc_i[idx]
                    self.dcdc_ctrl_j_dynamic_cols_jac[2::3] = self.dcdc_j[idx]
                    self.dcdc_ctrl_j_dynamic_data_jac = np.empty(3 * idx.size, dtype=np.float64)
                else:
                    self.dcdc_ctrl_j_dynamic_i_mask = np.array([], dtype=bool)
                    self.dcdc_ctrl_j_dynamic_rows_jac = self.dcdc_ctrl_j_dynamic_cols_jac = np.array([], dtype=np.int32)
                    self.dcdc_ctrl_j_dynamic_data_jac = np.array([], dtype=np.float64)
                # 消元态下 j 侧定压并联均分统一求解 p_to[k] - p_to[ref] = 0，构造 6 项精确解析偏导
                self.dcdc_ctrl_j_share_dyn_idx = np.flatnonzero(self.dcdc_j_v_share_mask).astype(np.int32, copy=False)
                if self.dcdc_ctrl_j_share_dyn_idx.size:
                    s_idx = self.dcdc_ctrl_j_share_dyn_idx
                    s_ref = self.dcdc_j_v_ref_idx[s_idx]
                    self.dcdc_ctrl_j_share_dyn_ref = s_ref
                    self.dcdc_ctrl_j_share_dyn_rows_jac = np.repeat(self.dcdc_eq_ctrl[s_idx], 6)
                    self.dcdc_ctrl_j_share_dyn_cols_jac = np.empty(6 * s_idx.size, dtype=np.int32)
                    self.dcdc_ctrl_j_share_dyn_cols_jac[0::6] = self.dcdc_p_col[s_idx]
                    self.dcdc_ctrl_j_share_dyn_cols_jac[1::6] = self.dcdc_i[s_idx]
                    self.dcdc_ctrl_j_share_dyn_cols_jac[2::6] = self.dcdc_j[s_idx]
                    self.dcdc_ctrl_j_share_dyn_cols_jac[3::6] = self.dcdc_p_col[s_ref]
                    self.dcdc_ctrl_j_share_dyn_cols_jac[4::6] = self.dcdc_i[s_ref]
                    self.dcdc_ctrl_j_share_dyn_cols_jac[5::6] = self.dcdc_j[s_ref]
                else:
                    self.dcdc_ctrl_j_share_dyn_ref = np.array([], dtype=np.int32)
                    self.dcdc_ctrl_j_share_dyn_rows_jac = self.dcdc_ctrl_j_share_dyn_cols_jac = np.array([], dtype=np.int32)
            else:
                self.dcdc_ctrl_j_dynamic_idx = np.array([], dtype=np.int32)
                self.dcdc_ctrl_j_dynamic_i_mask = np.array([], dtype=bool)
                self.dcdc_ctrl_j_dynamic_rows_jac = self.dcdc_ctrl_j_dynamic_cols_jac = np.array([], dtype=np.int32)
                self.dcdc_ctrl_j_dynamic_data_jac = np.array([], dtype=np.float64)
                self.dcdc_ctrl_j_share_dyn_idx = np.array([], dtype=np.int32)
                self.dcdc_ctrl_j_share_dyn_ref = np.array([], dtype=np.int32)
                self.dcdc_ctrl_j_share_dyn_rows_jac = self.dcdc_ctrl_j_share_dyn_cols_jac = np.array([], dtype=np.int32)
            if self.dcdc_eliminate_pj:
                self.dcdc_loss_rows_jac = np.array([], dtype=np.int32)
                self.dcdc_loss_cols_jac = np.array([], dtype=np.int32)
            else:
                self.dcdc_loss_rows_jac = np.repeat(self.dcdc_eq_loss, 4)
                self.dcdc_loss_cols_jac = np.empty(self.N_dcdc * 4, dtype=np.int32)
                self.dcdc_loss_cols_jac[0::4] = self.dcdc_p_col
                self.dcdc_loss_cols_jac[1::4] = self.dcdc_q_col
                self.dcdc_loss_cols_jac[2::4] = self.dcdc_i
                self.dcdc_loss_cols_jac[3::4] = self.dcdc_j
        else:
            self.dcdc_i_unknown_idx = self.dcdc_j_unknown_idx = np.array([], dtype=np.int32)
            self.dcdc_ctrl_static_rows_jac = self.dcdc_ctrl_static_cols_jac = np.array([], dtype=np.int32)
            self.dcdc_ctrl_static_data_jac = np.array([], dtype=np.float64)
            self.dcdc_ctrl_j_dynamic_idx = np.array([], dtype=np.int32)
            self.dcdc_ctrl_j_share_dyn_idx = np.array([], dtype=np.int32)
            self.dcdc_ctrl_j_dynamic_i_mask = np.array([], dtype=bool)
            self.dcdc_ctrl_j_dynamic_rows_jac = self.dcdc_ctrl_j_dynamic_cols_jac = np.array([], dtype=np.int32)
            self.dcdc_ctrl_j_dynamic_data_jac = np.array([], dtype=np.float64)
        self._prepare_jacobian_csr_pattern()

    def _prepare_jacobian_csr_pattern(self):
        """Precompute the DC Jacobian CSR pattern and raw-entry accumulation map."""
        rows_parts = []
        cols_parts = []
        raw_count = 0

        def add_part(name, rows, cols):
            nonlocal raw_count
            rows = np.asarray(rows, dtype=np.int32)
            cols = np.asarray(cols, dtype=np.int32)
            if rows.size != cols.size:
                raise ValueError(f"Jacobian pattern part {name!r} has mismatched row/column lengths")
            part_slice = slice(raw_count, raw_count + rows.size)
            setattr(self, f"_dc_jac_{name}_slice", part_slice)
            raw_count += rows.size
            if rows.size:
                rows_parts.append(rows)
                cols_parts.append(cols)

        unknown_rows = []
        unknown_cols = []
        unknown_row_nodes = []
        unknown_col_nodes = []
        unknown_g_data = []
        if self.n_unknown:
            G_csr = self.G.tocsr()
            counts = np.diff(G_csr.indptr).astype(np.int32, copy=False)
            if G_csr.indices.size:
                all_row_nodes = np.repeat(np.arange(self.N, dtype=np.int32), counts)
                all_eq_rows = self.node_eq[all_row_nodes]
                keep = all_eq_rows >= 0
                if np.any(keep):
                    unknown_rows = all_eq_rows[keep].astype(np.int32, copy=True)
                    unknown_cols = G_csr.indices[keep].astype(np.int32, copy=True)
                    unknown_row_nodes = all_row_nodes[keep].astype(np.int32, copy=True)
                    unknown_col_nodes = unknown_cols.copy()
                    unknown_g_data = G_csr.data[keep].astype(np.float64, copy=True)
                else:
                    unknown_rows = np.array([], dtype=np.int32)
                    unknown_cols = np.array([], dtype=np.int32)
                    unknown_row_nodes = np.array([], dtype=np.int32)
                    unknown_col_nodes = np.array([], dtype=np.int32)
                    unknown_g_data = np.array([], dtype=np.float64)
            else:
                unknown_rows = np.array([], dtype=np.int32)
                unknown_cols = np.array([], dtype=np.int32)
                unknown_row_nodes = np.array([], dtype=np.int32)
                unknown_col_nodes = np.array([], dtype=np.int32)
                unknown_g_data = np.array([], dtype=np.float64)

            diag_seen = np.zeros(self.n_unknown, dtype=bool)
            if np.asarray(unknown_rows).size:
                diag_mask = np.asarray(unknown_col_nodes) == np.asarray(unknown_row_nodes)
                if np.any(diag_mask):
                    diag_seen[np.asarray(unknown_rows, dtype=np.int32)[diag_mask]] = True
            missing_diag = np.flatnonzero(~diag_seen).astype(np.int32, copy=False)
            if missing_diag.size:
                missing_nodes = self.unknown_nodes[missing_diag].astype(np.int32, copy=False)
                unknown_rows = np.concatenate((np.asarray(unknown_rows, dtype=np.int32), missing_diag))
                unknown_cols = np.concatenate((np.asarray(unknown_cols, dtype=np.int32), missing_nodes))
                unknown_row_nodes = np.concatenate((np.asarray(unknown_row_nodes, dtype=np.int32), missing_nodes))
                unknown_col_nodes = np.concatenate((np.asarray(unknown_col_nodes, dtype=np.int32), missing_nodes))
                unknown_g_data = np.concatenate((
                    np.asarray(unknown_g_data, dtype=np.float64),
                    np.zeros(missing_diag.size, dtype=np.float64),
                ))
        self._dc_jac_unknown_row_nodes = np.asarray(unknown_row_nodes, dtype=np.int32)
        self._dc_jac_unknown_col_nodes = np.asarray(unknown_col_nodes, dtype=np.int32)
        self._dc_jac_unknown_g_data = np.asarray(unknown_g_data, dtype=np.float64)
        self._dc_jac_unknown_diag_mask = self._dc_jac_unknown_row_nodes == self._dc_jac_unknown_col_nodes
        self._dc_jac_unknown_diag_idx = np.flatnonzero(self._dc_jac_unknown_diag_mask).astype(np.intp, copy=False)
        self._dc_jac_unknown_diag_nodes = self._dc_jac_unknown_row_nodes[self._dc_jac_unknown_diag_idx]
        add_part("unknown", unknown_rows, unknown_cols)

        add_part("zero_i", self.zero_i_rows_jac, self.zero_i_cols_jac)
        add_part("zero_j", self.zero_j_rows_jac, self.zero_j_cols_jac)
        add_part("dcdc_i", self.dcdc_i_eq_rows_jac if self.N_dcdc else [], self.dcdc_i_eq_cols_jac if self.N_dcdc else [])
        add_part("dcdc_j", self.dcdc_j_eq_rows_jac if self.N_dcdc else [], self.dcdc_j_eq_cols_jac if self.N_dcdc else [])
        add_part("known", self.known_rows_jac, self.known_cols_jac)
        add_part("zero_con", self.zero_con_rows_jac, self.zero_con_cols_jac)
        add_part("phi_fix", self.phi_fix_rows, self.phi_fix_cols_jac)
        add_part(
            "dcdc_ctrl_static",
            self.dcdc_ctrl_static_rows_jac if self.N_dcdc else [],
            self.dcdc_ctrl_static_cols_jac if self.N_dcdc else [],
        )
        add_part(
            "dcdc_ctrl_j_dynamic",
            self.dcdc_ctrl_j_dynamic_rows_jac if self.N_dcdc else [],
            self.dcdc_ctrl_j_dynamic_cols_jac if self.N_dcdc else [],
        )
        add_part(
            "dcdc_ctrl_j_share_dyn",
            self.dcdc_ctrl_j_share_dyn_rows_jac if (self.N_dcdc and hasattr(self, "dcdc_ctrl_j_share_dyn_rows_jac")) else [],
            self.dcdc_ctrl_j_share_dyn_cols_jac if (self.N_dcdc and hasattr(self, "dcdc_ctrl_j_share_dyn_cols_jac")) else [],
        )
        add_part("dcdc_loss", self.dcdc_loss_rows_jac if self.N_dcdc else [], self.dcdc_loss_cols_jac if self.N_dcdc else [])

        self._dc_jac_raw_data = np.empty(raw_count, dtype=np.float64)
        self._dc_jac_csc_matrix = None
        self._residual_work = np.zeros(self.total_eq, dtype=np.float64)
        if raw_count == 0:
            self._dc_jac_raw_rows = np.array([], dtype=np.int32)
            self._dc_jac_raw_cols = np.array([], dtype=np.int32)
            self._dc_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
            self._dc_jac_csr_indices = np.array([], dtype=np.int32)
            self._dc_jac_csr_indptr = np.zeros(self.total_eq + 1, dtype=np.int32)
            self._dc_jac_csr_data = np.array([], dtype=np.float64)
            self._dc_jac_csr_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csr_pos, 0)
            self._dc_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
            self._dc_jac_csc_indices = np.array([], dtype=np.int32)
            self._dc_jac_csc_indptr = np.zeros(self.total_vars + 1, dtype=np.int32)
            self._dc_jac_csc_data = np.array([], dtype=np.float64)
            self._dc_jac_csc_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csc_pos, 0)
            return

        # 预填静态雅可比段一次，迭代时跳过无谓拷贝
        raw = self._dc_jac_raw_data
        if self._slice_len(self._dc_jac_dcdc_i_slice):
            raw[self._dc_jac_dcdc_i_slice] = self.dcdc_i_eq_data_jac
        if self._slice_len(self._dc_jac_dcdc_j_slice) and not self.dcdc_eliminate_pj:
            raw[self._dc_jac_dcdc_j_slice] = self.dcdc_j_eq_data_jac
        if self._slice_len(self._dc_jac_known_slice):
            raw[self._dc_jac_known_slice] = self.known_data_jac
        if self._slice_len(self._dc_jac_zero_con_slice):
            raw[self._dc_jac_zero_con_slice] = self.zero_con_data_jac
        if self._slice_len(self._dc_jac_phi_fix_slice):
            raw[self._dc_jac_phi_fix_slice] = self.phi_fix_data_jac
        if self.N_dcdc and self._slice_len(self._dc_jac_dcdc_ctrl_static_slice):
            raw[self._dc_jac_dcdc_ctrl_static_slice] = self.dcdc_ctrl_static_data_jac

        raw_rows = np.concatenate(rows_parts)
        raw_cols = np.concatenate(cols_parts)
        self._dc_jac_raw_rows = raw_rows
        self._dc_jac_raw_cols = raw_cols
        # 独立求解时预构建 CSC 模式；混合耦合模式（_defer_csc_pattern=True）直接向混合层输出 raw COO
        self._dc_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
        self._dc_jac_csr_indices = np.array([], dtype=np.int32)
        self._dc_jac_csr_indptr = np.zeros(self.total_eq + 1, dtype=np.int32)
        self._dc_jac_csr_data = np.array([], dtype=np.float64)
        self._dc_jac_csr_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csr_pos, 0)
        if self._defer_csc_pattern:
            self._dc_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
            self._dc_jac_csc_indices = np.array([], dtype=np.int32)
            self._dc_jac_csc_indptr = np.zeros(self.total_vars + 1, dtype=np.int32)
            self._dc_jac_csc_data = np.array([], dtype=np.float64)
            self._dc_jac_csc_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csc_pos, 0)
        else:
            (
                self._dc_jac_csc_indices,
                self._dc_jac_csc_indptr,
                self._dc_jac_raw_to_csc_pos,
            ) = build_compressed_pattern_from_raw_coords(raw_cols, raw_rows, self.total_vars)
            self._dc_jac_csc_data = np.empty(self._dc_jac_csc_indices.size, dtype=np.float64)
            self._dc_jac_csc_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csc_pos, self._dc_jac_csc_data.size)

    def _ensure_dc_csc_pattern(self):
        """按需懒构建 DC 雅可比的 CSC 压缩模式并缓存。"""
        if self._dc_jac_raw_to_csc_pos.size or not self._dc_jac_raw_rows.size:
            return
        (
            self._dc_jac_csc_indices,
            self._dc_jac_csc_indptr,
            self._dc_jac_raw_to_csc_pos,
        ) = build_compressed_pattern_from_raw_coords(self._dc_jac_raw_cols, self._dc_jac_raw_rows, self.total_vars)
        self._dc_jac_csc_data = np.empty(self._dc_jac_csc_indices.size, dtype=np.float64)
        self._dc_jac_csc_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csc_pos, self._dc_jac_csc_data.size)

    def _ensure_dc_csr_pattern(self):
        """按需懒构建 DC 雅可比的 CSR 压缩模式并缓存。"""
        if self._dc_jac_raw_to_csr_pos.size or not self._dc_jac_raw_rows.size:
            return
        (
            self._dc_jac_csr_indices,
            self._dc_jac_csr_indptr,
            self._dc_jac_raw_to_csr_pos,
        ) = build_compressed_pattern_from_raw_coords(self._dc_jac_raw_rows, self._dc_jac_raw_cols, self.total_eq)
        self._dc_jac_csr_data = np.empty(self._dc_jac_csr_indices.size, dtype=np.float64)
        self._dc_jac_csr_sum_plan = build_raw_sum_plan(self._dc_jac_raw_to_csr_pos, self._dc_jac_csr_data.size)

    @staticmethod
    def _slice_len(part_slice):
        return int(part_slice.stop - part_slice.start)

    def _fill_jacobian_raw_data(self, terms):
        """刷新预计算坐标顺序下的动态 DC 雅可比原始数据（静态块已在 prepare 预填）。"""
        raw = self._dc_jac_raw_data
        V = terms["V"]
        GV = terms["GV"]

        part_slice = self._dc_jac_unknown_slice
        if self._slice_len(part_slice):
            data = raw[part_slice]
            np.multiply(V[self._dc_jac_unknown_row_nodes], self._dc_jac_unknown_g_data, out=data)
            diag_idx = self._dc_jac_unknown_diag_idx
            if diag_idx.size:
                diag_nodes = self._dc_jac_unknown_diag_nodes
                data[diag_idx] += GV[diag_nodes] + self.I_shunt[diag_nodes]

        if self.zero_i.size:
            current = terms["zero_current"]
            part_slice = self._dc_jac_zero_i_slice
            if self.zero_i_unknown_count:
                data = raw[part_slice]
                mask = self.zero_i_unknown_mask
                vi = V[self.zero_i[mask]]
                data[0::3] = vi
                data[1::3] = -vi
                data[2::3] = current[mask]
            part_slice = self._dc_jac_zero_j_slice
            if self.zero_j_unknown_count:
                data = raw[part_slice]
                mask = self.zero_j_unknown_mask
                vj = V[self.zero_j[mask]]
                data[0::3] = -vj
                data[1::3] = vj
                data[2::3] = -current[mask]

        if self.N_dcdc:
            part_slice = self._dc_jac_dcdc_j_slice
            if self._slice_len(part_slice) and self.dcdc_eliminate_pj:
                idx = self.dcdc_j_unknown_idx
                data = raw[part_slice]
                data[0::3] = terms["dcdc_dpj_dpi"][idx]
                data[1::3] = terms["dcdc_dpj_dvi"][idx]
                data[2::3] = terms["dcdc_dpj_dvj"][idx]
            part_slice = self._dc_jac_dcdc_ctrl_j_dynamic_slice
            if self._slice_len(part_slice):
                idx = self.dcdc_ctrl_j_dynamic_idx
                data = raw[part_slice]
                data[0::3] = terms["dcdc_dpj_dpi"][idx]
                data[1::3] = terms["dcdc_dpj_dvi"][idx]
                data[2::3] = terms["dcdc_dpj_dvj"][idx]
                if np.any(self.dcdc_ctrl_j_dynamic_i_mask):
                    third = data[2::3]
                    third[self.dcdc_ctrl_j_dynamic_i_mask] -= self.dcdc_i_set[idx[self.dcdc_ctrl_j_dynamic_i_mask]]
            part_slice = self._dc_jac_dcdc_ctrl_j_share_dyn_slice
            if self._slice_len(part_slice):
                s_idx = self.dcdc_ctrl_j_share_dyn_idx
                s_ref = self.dcdc_ctrl_j_share_dyn_ref
                data = raw[part_slice]
                data[0::6] = terms["dcdc_dpj_dpi"][s_idx]
                data[1::6] = terms["dcdc_dpj_dvi"][s_idx]
                data[2::6] = terms["dcdc_dpj_dvj"][s_idx]
                data[3::6] = -terms["dcdc_dpj_dpi"][s_ref]
                data[4::6] = -terms["dcdc_dpj_dvi"][s_ref]
                data[5::6] = -terms["dcdc_dpj_dvj"][s_ref]

            if not self.dcdc_eliminate_pj:
                vi = terms["dcdc_vi"]
                vj = terms["dcdc_vj"]
                pi = terms["dcdc_pi"]
                pj = terms["dcdc_pj"]
                vi2 = terms["dcdc_vi2"]
                vj2 = terms["dcdc_vj2"]
                pi2 = terms["dcdc_pi2"]
                pj2 = terms["dcdc_pj2"]
                data = raw[self._dc_jac_dcdc_loss_slice]
                data[0::4] = vi2 * vj2 - 2.0 * self.dcdc_r1 * pi * vj2
                data[1::4] = vi2 * vj2 - 2.0 * self.dcdc_r2 * pj * vi2
                data[2::4] = 2.0 * vi * vj2 * (pi + pj) - 2.0 * self.dcdc_r2 * pj2 * vi
                data[3::4] = 2.0 * vj * vi2 * (pi + pj) - 2.0 * self.dcdc_r1 * pi2 * vj

    def _get_jacobi_from_precomputed_pattern(self, terms, *, matrix_format="csr", build_matrix=True):
        if not hasattr(self, "_dc_jac_raw_data"):
            return None
        if self._dc_jac_raw_data.size == 0:
            if not build_matrix:
                return np.array([], dtype=np.float64)
            shape = (self.total_eq, self.total_vars)
            return csc_matrix(shape, dtype=np.float64) if matrix_format == "csc" else csr_matrix(shape, dtype=np.float64)
        self._fill_jacobian_raw_data(terms)

        if matrix_format == "raw":
            return self._dc_jac_raw_data

        if matrix_format == "csc":
            self._ensure_dc_csc_pattern()
            apply_raw_sum_plan(self._dc_jac_csc_data, self._dc_jac_raw_data, self._dc_jac_csc_sum_plan)
            if not build_matrix:
                return self._dc_jac_csc_data
            if self._dc_jac_csc_matrix is None:
                self._dc_jac_csc_matrix = csc_matrix(
                    (self._dc_jac_csc_data, self._dc_jac_csc_indices, self._dc_jac_csc_indptr),
                    shape=(self.total_eq, self.total_vars),
                    copy=False,
                )
            return self._dc_jac_csc_matrix

        self._ensure_dc_csr_pattern()
        if not self._dc_jac_raw_to_csr_pos.size:
            return None

        apply_raw_sum_plan(self._dc_jac_csr_data, self._dc_jac_raw_data, self._dc_jac_csr_sum_plan)
        if not build_matrix:
            return self._dc_jac_csr_data
        return csr_matrix(
            (self._dc_jac_csr_data, self._dc_jac_csr_indices, self._dc_jac_csr_indptr),
            shape=(self.total_eq, self.total_vars),
            copy=False,
        )

    def _eval_newton_terms(self, G, x):
        """Evaluate DC Newton quantities shared by residual and Jacobian."""
        V = x[:self.N]
        phi = x[self.N:self.N + self.N_phi]
        if self.N_dcdc > 0:
            dcdc_width = self.N_dcdc if self.dcdc_eliminate_pj else self.N_dcdc * 2
            Pdc = x[self.N + self.N_phi:self.N + self.N_phi + dcdc_width]
        else:
            Pdc = np.array([])
        GV = G.dot(V)
        terms = {
            "V": V,
            "phi": phi,
            "Pdc": Pdc,
            "GV": GV,
        }
        if self.zero_i.size:
            terms["zero_current"] = phi[self.zero_phi_a] - phi[self.zero_phi_b]
        else:
            terms["zero_current"] = np.array([], dtype=np.float64)
        if self.N_dcdc:
            vi = V[self.dcdc_i]
            vj = V[self.dcdc_j]
            if self.dcdc_eliminate_pj:
                pi = Pdc
                pj, dpj_dpi, dpj_dvi, dpj_dvj = self._dcdc_j_power_from_loss(pi, vi, vj)
            else:
                pi = Pdc[0::2]
                pj = Pdc[1::2]
                dpj_dpi = dpj_dvi = dpj_dvj = np.array([], dtype=np.float64)
            terms.update(
                dcdc_vi=vi,
                dcdc_vj=vj,
                dcdc_pi=pi,
                dcdc_pj=pj,
                dcdc_dpj_dpi=dpj_dpi,
                dcdc_dpj_dvi=dpj_dvi,
                dcdc_dpj_dvj=dpj_dvj,
                dcdc_vi2=vi * vi,
                dcdc_vj2=vj * vj,
                dcdc_pi2=pi * pi,
                dcdc_pj2=pj * pj,
            )
        self._last_terms = terms
        return terms

    def _get_jacobi_from_terms(self, G, x, terms, *, matrix_format="csr", build_matrix=True):
        """组装 DC Newton 方程的稀疏 Jacobian。"""
        precomputed = self._get_jacobi_from_precomputed_pattern(
            terms,
            matrix_format=matrix_format,
            build_matrix=build_matrix,
        )
        if precomputed is not None:
            return precomputed

        V = terms["V"]
        GV = terms["GV"]
        rows_parts = []
        cols_parts = []
        data_parts = []

        # 8.1 未知节点功率平衡方程行：F = V * (G @ V) + I_shunt * V - P_const
        if self.n_unknown:
            Jv = G.multiply(V[:, None]).tocsr()
            Jv.setdiag(Jv.diagonal() + GV + self.I_shunt)
            J_unknown = Jv[self.unknown_nodes, :].tocoo()
            rows_parts.append(J_unknown.row.astype(np.int32))
            cols_parts.append(J_unknown.col.astype(np.int32))
            data_parts.append(J_unknown.data.astype(np.float64))

        # 8.2 零阻抗支路功率注入对 V/phi 的偏导
        if self.zero_i.size:
            current = terms["zero_current"]

            if self.zero_i_unknown_count:
                data = np.empty(3 * self.zero_i_unknown_count, dtype=np.float64)
                data[0::3] = V[self.zero_i[self.zero_i_unknown_mask]]
                data[1::3] = -V[self.zero_i[self.zero_i_unknown_mask]]
                data[2::3] = current[self.zero_i_unknown_mask]
                rows_parts.append(self.zero_i_rows_jac)
                cols_parts.append(self.zero_i_cols_jac)
                data_parts.append(data)

            if self.zero_j_unknown_count:
                data = np.empty(3 * self.zero_j_unknown_count, dtype=np.float64)
                data[0::3] = -V[self.zero_j[self.zero_j_unknown_mask]]
                data[1::3] = V[self.zero_j[self.zero_j_unknown_mask]]
                data[2::3] = -current[self.zero_j_unknown_mask]
                rows_parts.append(self.zero_j_rows_jac)
                cols_parts.append(self.zero_j_cols_jac)
                data_parts.append(data)

        # 8.3 DC-DC功率变量对节点功率方程的偏导
        if self.N_dcdc:
            if self.dcdc_i_unknown_idx.size:
                rows_parts.append(self.dcdc_i_eq_rows_jac)
                cols_parts.append(self.dcdc_i_eq_cols_jac)
                data_parts.append(self.dcdc_i_eq_data_jac)
            if self.dcdc_j_unknown_idx.size:
                rows_parts.append(self.dcdc_j_eq_rows_jac)
                cols_parts.append(self.dcdc_j_eq_cols_jac)
                if self.dcdc_eliminate_pj:
                    idx = self.dcdc_j_unknown_idx
                    data = np.empty(3 * idx.size, dtype=np.float64)
                    data[0::3] = terms["dcdc_dpj_dpi"][idx]
                    data[1::3] = terms["dcdc_dpj_dvi"][idx]
                    data[2::3] = terms["dcdc_dpj_dvj"][idx]
                    data_parts.append(data)
                else:
                    data_parts.append(self.dcdc_j_eq_data_jac)

        # 8.4 松弛节点电压方程行
        if self.n_known:
            rows_parts.append(self.known_rows_jac)
            cols_parts.append(self.known_cols_jac)
            data_parts.append(self.known_data_jac)

        # 8.5 零阻抗电压约束行
        if self.n_zero_constraint:
            rows_parts.append(self.zero_con_rows_jac)
            cols_parts.append(self.zero_con_cols_jac)
            data_parts.append(self.zero_con_data_jac)

        # 8.6 φ参考固定行
        if self.n_phi_fix:
            rows_parts.append(self.phi_fix_rows)
            cols_parts.append(self.phi_fix_cols_jac)
            data_parts.append(self.phi_fix_data_jac)

        # 8.7 DC-DC方程行
        if self.N_dcdc:
            if self.dcdc_ctrl_static_rows_jac.size:
                rows_parts.append(self.dcdc_ctrl_static_rows_jac)
                cols_parts.append(self.dcdc_ctrl_static_cols_jac)
                data_parts.append(self.dcdc_ctrl_static_data_jac)
            if self.dcdc_ctrl_j_dynamic_idx.size:
                idx = self.dcdc_ctrl_j_dynamic_idx
                data = np.empty(3 * idx.size, dtype=np.float64)
                data[0::3] = terms["dcdc_dpj_dpi"][idx]
                data[1::3] = terms["dcdc_dpj_dvi"][idx]
                data[2::3] = terms["dcdc_dpj_dvj"][idx]
                if np.any(self.dcdc_ctrl_j_dynamic_i_mask):
                    third = data[2::3]
                    third[self.dcdc_ctrl_j_dynamic_i_mask] -= self.dcdc_i_set[idx[self.dcdc_ctrl_j_dynamic_i_mask]]
                rows_parts.append(self.dcdc_ctrl_j_dynamic_rows_jac)
                cols_parts.append(self.dcdc_ctrl_j_dynamic_cols_jac)
                data_parts.append(data)
            if self.dcdc_ctrl_j_share_dyn_idx is not None and self.dcdc_ctrl_j_share_dyn_idx.size:
                s_idx = self.dcdc_ctrl_j_share_dyn_idx
                s_ref = self.dcdc_ctrl_j_share_dyn_ref
                s_data = np.empty(6 * s_idx.size, dtype=np.float64)
                s_data[0::6] = terms["dcdc_dpj_dpi"][s_idx]
                s_data[1::6] = terms["dcdc_dpj_dvi"][s_idx]
                s_data[2::6] = terms["dcdc_dpj_dvj"][s_idx]
                s_data[3::6] = -terms["dcdc_dpj_dpi"][s_ref]
                s_data[4::6] = -terms["dcdc_dpj_dvi"][s_ref]
                s_data[5::6] = -terms["dcdc_dpj_dvj"][s_ref]
                rows_parts.append(self.dcdc_ctrl_j_share_dyn_rows_jac)
                cols_parts.append(self.dcdc_ctrl_j_share_dyn_cols_jac)
                data_parts.append(s_data)

            if not self.dcdc_eliminate_pj:
                vi = terms["dcdc_vi"]
                vj = terms["dcdc_vj"]
                pi = terms["dcdc_pi"]
                pj = terms["dcdc_pj"]
                vi2 = terms["dcdc_vi2"]
                vj2 = terms["dcdc_vj2"]
                pi2 = terms["dcdc_pi2"]
                pj2 = terms["dcdc_pj2"]
                loss_data = np.empty(self.N_dcdc * 4, dtype=np.float64)
                loss_data[0::4] = vi2 * vj2 - 2.0 * self.dcdc_r1 * pi * vj2
                loss_data[1::4] = vi2 * vj2 - 2.0 * self.dcdc_r2 * pj * vi2
                loss_data[2::4] = 2.0 * vi * vj2 * (pi + pj) - 2.0 * self.dcdc_r2 * pj2 * vi
                loss_data[3::4] = 2.0 * vj * vi2 * (pi + pj) - 2.0 * self.dcdc_r1 * pi2 * vj
                rows_parts.append(self.dcdc_loss_rows_jac)
                cols_parts.append(self.dcdc_loss_cols_jac)
                data_parts.append(loss_data)

        if rows_parts:
            J_rows = np.concatenate(rows_parts)
            J_cols = np.concatenate(cols_parts)
            J_data = np.concatenate(data_parts)
        else:
            J_rows = J_cols = np.array([], dtype=np.int32)
            J_data = np.array([], dtype=np.float64)

        jac = coo_matrix((J_data, (J_rows, J_cols)), shape=(self.total_eq, self.total_vars)).tocsr()
        return jac.tocsc() if matrix_format == "csc" else jac

    def get_jacobi(self, x: np.ndarray) -> csr_matrix:
        """Return a Jacobian snapshot independent of subsequent evaluations."""
        return self._get_jacobi_work(x).copy()

    def _get_jacobi_work(self, x: np.ndarray) -> csr_matrix:
        """Borrow the Jacobian workspace until the next evaluation."""
        terms = self._eval_newton_terms(self.G, x)
        return self._get_jacobi_from_terms(self.G, x, terms)

    def _get_f_from_terms(self, x, terms):
        """计算 DC 残差：节点功率平衡、参考电压、零阻抗约束和 DCDC 约束。"""
        V = terms["V"]
        phi = terms["phi"]

        P_inj = V * terms["GV"] + self.I_shunt * V - self.P_const

        if self.zero_i.size:
            current = terms["zero_current"]
            P_inj += np.bincount(self.zero_i, weights=V[self.zero_i] * current, minlength=P_inj.size)
            P_inj += np.bincount(self.zero_j, weights=-V[self.zero_j] * current, minlength=P_inj.size)

        if self.N_dcdc:
            P_inj += np.bincount(self.dcdc_i, weights=terms["dcdc_pi"], minlength=P_inj.size)
            P_inj += np.bincount(self.dcdc_j, weights=terms["dcdc_pj"], minlength=P_inj.size)

        if self._residual_work.size != self.total_eq:
            self._residual_work = np.zeros(self.total_eq, dtype=np.float64)
        else:
            self._residual_work.fill(0.0)
        F = self._residual_work

        if self.n_unknown:
            F[self.eq_unknown_start:self.eq_known_start] = P_inj[self.unknown_nodes]

        if self.n_known:
            F[self.eq_known_start:self.eq_zero_start] = V[self.slack_node_arr] - self.slack_value_arr

        if self.n_zero_constraint:
            F[self.eq_zero_start:self.eq_phi_start] = V[self.zero_con_i] - V[self.zero_con_j]

        if self.n_phi_fix:
            F[self.eq_phi_start:self.eq_dcdc_start] = phi[self.ref_phi_idx]

        if self.N_dcdc:
            p_from = terms["dcdc_pi"]
            p_to = terms["dcdc_pj"]
            vi = terms["dcdc_vi"]
            vj = terms["dcdc_vj"]
            ctrl_values = np.empty(self.N_dcdc, dtype=np.float64)
            ctrl_values[self.dcdc_i_ctrl_p_mask] = p_from[self.dcdc_i_ctrl_p_mask] - self.dcdc_p_set[self.dcdc_i_ctrl_p_mask]
            ctrl_values[self.dcdc_i_v_rep_mask] = vi[self.dcdc_i_v_rep_mask] - self.dcdc_i_v_avg_set[self.dcdc_i_v_rep_mask]
            if np.any(self.dcdc_i_v_share_mask):
                share_idx = np.flatnonzero(self.dcdc_i_v_share_mask).astype(np.int32, copy=False)
                ref = self.dcdc_i_v_ref_idx[share_idx]
                ctrl_values[share_idx] = p_from[share_idx] - p_from[ref]
            ctrl_values[self.dcdc_i_ctrl_i_mask] = (
                p_from[self.dcdc_i_ctrl_i_mask]
                - self.dcdc_i_set[self.dcdc_i_ctrl_i_mask] * vi[self.dcdc_i_ctrl_i_mask]
            )
            ctrl_values[self.dcdc_j_ctrl_p_mask] = p_to[self.dcdc_j_ctrl_p_mask] - self.dcdc_p_set[self.dcdc_j_ctrl_p_mask]
            ctrl_values[self.dcdc_j_v_rep_mask] = vj[self.dcdc_j_v_rep_mask] - self.dcdc_j_v_avg_set[self.dcdc_j_v_rep_mask]
            if np.any(self.dcdc_j_v_share_mask):
                share_idx = np.flatnonzero(self.dcdc_j_v_share_mask).astype(np.int32, copy=False)
                ref = self.dcdc_j_v_ref_idx[share_idx]
                # 无论是否消去 p_j，j 侧定压并联组均严格按受端功率 p_to 均分，保持两种求解模式物理完全等价
                ctrl_values[share_idx] = p_to[share_idx] - p_to[ref]
            ctrl_values[self.dcdc_j_ctrl_i_mask] = (
                p_to[self.dcdc_j_ctrl_i_mask]
                - self.dcdc_i_set[self.dcdc_j_ctrl_i_mask] * vj[self.dcdc_j_ctrl_i_mask]
            )
            F[self.dcdc_eq_ctrl] = ctrl_values

            if not self.dcdc_eliminate_pj:
                vi2 = terms["dcdc_vi2"]
                vj2 = terms["dcdc_vj2"]
                # 第二条方程保证两端端口功率与 r1/r2 损耗模型一致。
                F[self.dcdc_eq_loss] = (
                    vi2 * vj2 * (p_from + p_to)
                    - self.dcdc_r1 * p_from * p_from * vj2
                    - self.dcdc_r2 * p_to * p_to * vi2
                )

        return F

    def get_f(self, x: np.ndarray) -> np.ndarray:
        """Return a residual snapshot independent of subsequent evaluations."""
        return self._get_f_work(x).copy()

    def _get_f_work(self, x: np.ndarray) -> np.ndarray:
        """Borrow the residual workspace until the next evaluation."""
        terms = self._eval_newton_terms(self.G, x)
        return self._get_f_from_terms(x, terms)

    def _validate_summary_state(self, x):
        voltage = x[:self.N]
        injection = voltage * (self.G.dot(voltage) + self.I_shunt) - self.P_const
        require_finite_lf_values("DC", state=x, P_balance=injection)

    def _write_back_ppc(self):
        """Write array-mode DC LF results to self.result without object topology."""
        # Preserve the private compatibility hook used by callers/tests while
        # skipping large table copies for modes that do not expose device rows.
        if self.result_mode in {"summary", "none"}:
            if self.converged:
                self._validate_summary_state(self.x)
            self.result = {}
            return
        x = self.x
        ppc = self.ppc
        V_final = x[:self.N]
        phi_final = x[self.N:self.N + self.N_phi] if self.N_phi > 0 else np.array([])
        if self.N_dcdc > 0:
            dcdc_width = self.N_dcdc if self.dcdc_eliminate_pj else self.N_dcdc * 2
            Pdc_final = x[self.N + self.N_phi:self.N + self.N_phi + dcdc_width]
        else:
            Pdc_final = np.array([])
        node_lookup = self._alive_node_lookup_array()

        bus = ppc["bus"].copy()
        branch = ppc["branch"].copy()
        load = ppc["load"].copy()
        gen = ppc["gen"].copy()
        zero_branch = ppc["zero_branch"].copy()
        switch = finalize_lf_closed_status_results(ppc["switch"].copy(), DC_SWITCH_COLS)
        breaker = finalize_lf_closed_status_results(
            ppc.get("break", np.zeros((0, len(DC_BREAK_COLS)), dtype=np.float64)).copy(),
            DC_BREAK_COLS,
        )
        dcdc = ppc["dcdc"].copy()

        if bus.size:
            bus_pos = self._map_nodes_with_lookup(bus[:, DC_BUS_COLS["idx"]], node_lookup)
            bus[:, DC_BUS_COLS["voltage"]] = 0.0
            active_bus = bus_pos >= 0
            bus[active_bus, DC_BUS_COLS["voltage"]] = V_final[bus_pos[active_bus]]

        P_inj = np.zeros(self.N, dtype=np.float64)

        if branch.size:
            branch[:, [DC_BRANCH_COLS["i_p"], DC_BRANCH_COLS["j_p"], DC_BRANCH_COLS["current"]]] = 0.0
        if self.branch_idx.size:
            vi = V_final[self.branch_i]
            vj = V_final[self.branch_j]
            current = (vi - vj) / self.branch_r
            i_p = vi * current
            j_p = -vj * current
            branch[self.branch_idx, DC_BRANCH_COLS["current"]] = current
            branch[self.branch_idx, DC_BRANCH_COLS["i_p"]] = i_p
            branch[self.branch_idx, DC_BRANCH_COLS["j_p"]] = j_p
            P_inj += np.bincount(self.branch_i, weights=i_p, minlength=P_inj.size)
            P_inj += np.bincount(self.branch_j, weights=j_p, minlength=P_inj.size)

        if zero_branch.size:
            zero_branch[:, [DC_ZERO_BRANCH_COLS["p"], DC_ZERO_BRANCH_COLS["current"]]] = 0.0
        if switch.size:
            switch[:, [DC_SWITCH_COLS["p"], DC_SWITCH_COLS["current"]]] = 0.0
        if breaker.size:
            breaker[:, [DC_BREAK_COLS["p"], DC_BREAK_COLS["current"]]] = 0.0
        if self.zero_i.size:
            z_dev = self.zero_dev_idx.astype(np.intp, copy=False)
            z_i = self.zero_i
            z_j = self.zero_j
            z_cur = phi_final[self.zero_phi_a] - phi_final[self.zero_phi_b]
            z_p_from = V_final[z_i] * z_cur
            z_p_to = -V_final[z_j] * z_cur
            P_inj += np.bincount(z_i, weights=z_p_from, minlength=P_inj.size)
            P_inj += np.bincount(z_j, weights=z_p_to, minlength=P_inj.size)
            z_code = self._zero_type_code
            for code_int, table, cols in (
                (0, zero_branch, DC_ZERO_BRANCH_COLS),
                (1, switch, DC_SWITCH_COLS),
                (2, breaker, DC_BREAK_COLS),
            ):
                mask = z_code == code_int
                if np.any(mask):
                    dev_rows = z_dev[mask]
                    table[dev_rows, cols["p"]] = z_p_from[mask]
                    table[dev_rows, cols["current"]] = z_cur[mask]
            # 将按零阻抗求解的小电阻直流线路 (code=3) 回填至原 branch 表
            br_z_mask = z_code == 3
            if np.any(br_z_mask):
                dev_rows = z_dev[br_z_mask]
                branch[dev_rows, DC_BRANCH_COLS["current"]] = z_cur[br_z_mask]
                branch[dev_rows, DC_BRANCH_COLS["i_p"]] = z_p_from[br_z_mask]
                branch[dev_rows, DC_BRANCH_COLS["j_p"]] = z_p_to[br_z_mask]

        if load.size:
            load[:, [DC_LOAD_COLS["p"], DC_LOAD_COLS["current"]]] = 0.0
            load_pos_all = self._map_nodes_with_lookup(load[:, DC_LOAD_COLS["node"]], node_lookup)
            load_mask = (load[:, DC_LOAD_COLS["run_stat"]] == 1) & (load_pos_all >= 0)
            if np.any(load_mask):
                load_pos = load_pos_all[load_mask]
                v = V_final[load_pos]
                p = load[load_mask, DC_LOAD_COLS["pbase"]] * (
                    load[load_mask, DC_LOAD_COLS["pv0"]]
                    + load[load_mask, DC_LOAD_COLS["pv1"]] * v
                    + load[load_mask, DC_LOAD_COLS["pv2"]] * v * v
                )
                current = np.divide(
                    p,
                    v,
                    out=np.zeros_like(p),
                    where=np.abs(v) > self.min_voltage,
                )
                load[load_mask, DC_LOAD_COLS["p"]] = p
                load[load_mask, DC_LOAD_COLS["current"]] = current
                P_inj += np.bincount(load_pos, weights=p, minlength=P_inj.size)

        if gen.size:
            gen[:, [DC_GEN_COLS["p"], DC_GEN_COLS["current"]]] = 0.0
            gen_pos_all = self._map_nodes_with_lookup(gen[:, DC_GEN_COLS["node"]], node_lookup)
            gen_mask = (gen[:, DC_GEN_COLS["run_stat"]] == 1) & (gen_pos_all >= 0)
            if np.any(gen_mask):
                gen_pos = gen_pos_all[gen_mask]
                ctrl = gen[gen_mask, DC_GEN_COLS["control_type"]].astype(np.int8, copy=False)
                v = V_final[gen_pos]
                p_mask = ctrl == DC_CTRL_P
                i_mask = ctrl == DC_CTRL_I
                p_values = np.zeros(gen_pos.size, dtype=np.float64)
                p_values[p_mask] = gen[gen_mask, DC_GEN_COLS["p_set"]][p_mask]
                p_values[i_mask] = gen[gen_mask, DC_GEN_COLS["i_set"]][i_mask] * v[i_mask]
                current = np.divide(
                    p_values,
                    v,
                    out=np.zeros_like(p_values),
                    where=np.abs(v) > self.min_voltage,
                )
                active_rows = np.nonzero(gen_mask)[0]
                non_slack = p_mask | i_mask
                gen[active_rows[non_slack], DC_GEN_COLS["p"]] = p_values[non_slack]
                gen[active_rows[non_slack], DC_GEN_COLS["current"]] = current[non_slack]
                P_inj += np.bincount(
                    gen_pos[non_slack], weights=-p_values[non_slack], minlength=P_inj.size
                )

        if dcdc.size:
            dcdc[:, [DC_DCDC_COLS["i_p"], DC_DCDC_COLS["j_p"], DC_DCDC_COLS["i_c"], DC_DCDC_COLS["j_c"]]] = 0.0
        if self.N_dcdc:
            dcdc_vi = V_final[self.dcdc_i]
            dcdc_vj = V_final[self.dcdc_j]
            if self.dcdc_eliminate_pj:
                dcdc_i_p = Pdc_final
                dcdc_j_p = self._dcdc_j_power_from_loss(dcdc_i_p, dcdc_vi, dcdc_vj)[0]
            else:
                dcdc_i_p = Pdc_final[0::2]
                dcdc_j_p = Pdc_final[1::2]
            dcdc_i_c = np.divide(
                dcdc_i_p,
                dcdc_vi,
                out=np.zeros_like(dcdc_i_p),
                where=np.abs(dcdc_vi) > self.min_voltage,
            )
            dcdc_j_c = np.divide(
                dcdc_j_p,
                dcdc_vj,
                out=np.zeros_like(dcdc_j_p),
                where=np.abs(dcdc_vj) > self.min_voltage,
            )
            dcdc[self.dcdc_idx, DC_DCDC_COLS["i_p"]] = dcdc_i_p
            dcdc[self.dcdc_idx, DC_DCDC_COLS["j_p"]] = dcdc_j_p
            dcdc[self.dcdc_idx, DC_DCDC_COLS["i_c"]] = dcdc_i_c
            dcdc[self.dcdc_idx, DC_DCDC_COLS["j_c"]] = dcdc_j_c
            P_inj += np.bincount(self.dcdc_i, weights=dcdc_i_p, minlength=P_inj.size)
            P_inj += np.bincount(self.dcdc_j, weights=dcdc_j_p, minlength=P_inj.size)

        external_p = self._external_dc_p_injection
        if external_p is not None:
            external_p = np.asarray(external_p, dtype=np.float64)
            if external_p.shape == P_inj.shape:
                P_inj = P_inj + external_p

        gen_p_min_all = optional_ppc_vector(ppc, "_gen_p_min", gen.shape[0])
        gen_p_max_all = optional_ppc_vector(ppc, "_gen_p_max", gen.shape[0])
        gen_alpha_all = optional_ppc_vector(ppc, "_gen_alpha", gen.shape[0], default=1.0)
        if self._slack_gen_nodes.size:
            nodes = self._slack_gen_nodes.astype(np.intp, copy=False)
            gen_refs = self._slack_gen_rows.astype(np.intp, copy=False)
            allocated = allocate_grouped_residual(
                nodes,
                gen[gen_refs, DC_GEN_COLS["p_set"]],
                P_inj,
                lower=gen_p_min_all[gen_refs],
                upper=gen_p_max_all[gen_refs],
                alpha=gen_alpha_all[gen_refs],
            )
            v = V_final[nodes]
            current = np.divide(
                allocated,
                v,
                out=np.zeros_like(allocated),
                where=np.abs(v) > self.min_voltage,
            )
            gen[gen_refs, DC_GEN_COLS["p"]] = allocated
            gen[gen_refs, DC_GEN_COLS["current"]] = current

        # 反算并回填因拓扑缩并被剔除出 zero_edges 的闭合直流零阻抗支路/开关/断路器潮流
        self._backfill_collapsed_dc_zero_edges(
            bus=bus,
            branch=branch,
            load=load,
            gen=gen,
            zero_branch=zero_branch,
            switch=switch,
            breaker=breaker,
            dcdc=dcdc,
            node_lookup=node_lookup,
        )

        if self.converged:
            require_finite_lf_values(
                "DC", state=self.x, gen_p=gen[:, DC_GEN_COLS["p"]], load_p=load[:, DC_LOAD_COLS["p"]],
            )
        self.result = {
            "bus": bus,
            "branch": branch,
            "load": load,
            "gen": gen,
            "zero_branch": zero_branch,
            "switch": switch,
            "break": breaker,
            "dcdc": dcdc,
        }

    def _backfill_collapsed_dc_zero_edges(
        self,
        *,
        bus: np.ndarray,
        branch: np.ndarray,
        load: np.ndarray,
        gen: np.ndarray,
        zero_branch: np.ndarray,
        switch: np.ndarray,
        breaker: np.ndarray,
        dcdc: np.ndarray,
        node_lookup,
    ) -> None:
        """为缩并至同求解器母线的闭合直流开关/断路器/零阻支路反算精确 KCL 潮流与电流。"""
        n_bus = int(bus.shape[0])
        if n_bus == 0:
            return
        bus_ids = bus[:, DC_BUS_COLS["idx"]].astype(np.int64, copy=False)
        bus_pos = self._map_nodes_with_lookup(bus_ids, node_lookup)
        active_bus = bus_pos >= 0
        id_to_bus_row = {int(bid): r for r, bid in enumerate(bus_ids.tolist())}

        def _map_bus_rows(ids_col: np.ndarray) -> np.ndarray:
            out = np.full(ids_col.size, -1, dtype=np.int64)
            for k, val in enumerate(ids_col.astype(np.int64, copy=False).tolist()):
                r = id_to_bus_row.get(int(val))
                if r is not None:
                    out[k] = r
            return out

        solved_by_type = {0: set(), 1: set(), 2: set(), 3: set()}
        if self.zero_i.size and hasattr(self, "_zero_type_code"):
            for z_t, z_r in zip(self._zero_type_code.tolist(), self.zero_dev_idx.tolist()):
                if int(z_t) in solved_by_type:
                    solved_by_type[int(z_t)].add(int(z_r))

        miss_type: list[int] = []
        miss_row: list[int] = []
        miss_u: list[int] = []
        miss_v: list[int] = []
        for edge_code, table, cols, req_closed in (
            (0, zero_branch, DC_ZERO_BRANCH_COLS, False),
            (1, switch, DC_SWITCH_COLS, True),
            (2, breaker, DC_BREAK_COLS, True),
        ):
            if table is None or not table.size:
                continue
            live = table[:, cols["run_stat"]] == 1
            if req_closed:
                live &= table[:, cols["closed_status"]] == 1
            if not np.any(live):
                continue
            i_rows = _map_bus_rows(table[:, cols["i_node"]])
            j_rows = _map_bus_rows(table[:, cols["j_node"]])
            solved_set = solved_by_type[edge_code]
            for r_idx in np.flatnonzero(live).tolist():
                if r_idx in solved_set:
                    continue
                u_r = int(i_rows[r_idx])
                v_r = int(j_rows[r_idx])
                if u_r < 0 or v_r < 0 or u_r == v_r or not (active_bus[u_r] and active_bus[v_r]):
                    continue
                miss_type.append(edge_code)
                miss_row.append(r_idx)
                miss_u.append(u_r)
                miss_v.append(v_r)
        # 纳入两端缩并至同超级母线的零/小电阻直流线路，与并联闭合开关联合分流
        collapsed_br_set: set[int] = set()
        col_br_rows = self._collapsed_zero_branch_rows
        if col_br_rows is not None and len(col_br_rows) > 0 and branch.size:
            bi_all = _map_bus_rows(branch[:, DC_BRANCH_COLS["i_node"]])
            bj_all = _map_bus_rows(branch[:, DC_BRANCH_COLS["j_node"]])
            for r_idx in np.asarray(col_br_rows, dtype=np.int64).tolist():
                if r_idx < 0 or r_idx >= branch.shape[0] or r_idx in solved_by_type[3]:
                    continue
                if branch[r_idx, DC_BRANCH_COLS["run_stat"]] != 1:
                    continue
                u_r = int(bi_all[r_idx])
                v_r = int(bj_all[r_idx])
                if u_r < 0 or v_r < 0 or u_r == v_r or not (active_bus[u_r] and active_bus[v_r]):
                    continue
                collapsed_br_set.add(r_idx)
                miss_type.append(3)
                miss_row.append(r_idx)
                miss_u.append(u_r)
                miss_v.append(v_r)
        if not miss_row:
            return

        # 幂等清零本次待反算的缩并零阻边旧潮流列，避免多能耦合重调时叠加历史残留
        for ec, r_idx in zip(miss_type, miss_row):
            if ec == 0:
                zero_branch[r_idx, DC_ZERO_BRANCH_COLS["p"]] = 0.0
                zero_branch[r_idx, DC_ZERO_BRANCH_COLS["current"]] = 0.0
            elif ec == 1:
                switch[r_idx, DC_SWITCH_COLS["p"]] = 0.0
                switch[r_idx, DC_SWITCH_COLS["current"]] = 0.0
            elif ec == 2:
                breaker[r_idx, DC_BREAK_COLS["p"]] = 0.0
                breaker[r_idx, DC_BREAK_COLS["current"]] = 0.0
            elif ec == 3:
                branch[r_idx, DC_BRANCH_COLS["i_p"]] = 0.0
                branch[r_idx, DC_BRANCH_COLS["j_p"]] = 0.0
                branch[r_idx, DC_BRANCH_COLS["current"]] = 0.0

        p_net = np.zeros(n_bus, dtype=np.float64)
        if gen.size:
            g_live = gen[:, DC_GEN_COLS["run_stat"]] == 1
            if np.any(g_live):
                gr = np.flatnonzero(g_live)
                nb = _map_bus_rows(gen[gr, DC_GEN_COLS["node"]])
                ok = nb >= 0
                if np.any(ok):
                    np.add.at(p_net, nb[ok], gen[gr[ok], DC_GEN_COLS["p"]])
        if load.size:
            l_live = load[:, DC_LOAD_COLS["run_stat"]] == 1
            if np.any(l_live):
                lr = np.flatnonzero(l_live)
                nb = _map_bus_rows(load[lr, DC_LOAD_COLS["node"]])
                ok = nb >= 0
                if np.any(ok):
                    np.add.at(p_net, nb[ok], -load[lr[ok], DC_LOAD_COLS["p"]])
        if branch.size:
            b_live = branch[:, DC_BRANCH_COLS["run_stat"]] == 1
            if collapsed_br_set:
                b_live = b_live.copy()
                for c_r in collapsed_br_set:
                    b_live[c_r] = False
            if np.any(b_live):
                br = np.flatnonzero(b_live)
                ir = _map_bus_rows(branch[br, DC_BRANCH_COLS["i_node"]])
                jr = _map_bus_rows(branch[br, DC_BRANCH_COLS["j_node"]])
                oki = ir >= 0
                okj = jr >= 0
                if np.any(oki):
                    np.add.at(p_net, ir[oki], -branch[br[oki], DC_BRANCH_COLS["i_p"]])
                if np.any(okj):
                    np.add.at(p_net, jr[okj], -branch[br[okj], DC_BRANCH_COLS["j_p"]])
        if dcdc.size:
            d_live = dcdc[:, DC_DCDC_COLS["run_stat"]] == 1
            if np.any(d_live):
                dr = np.flatnonzero(d_live)
                ir = _map_bus_rows(dcdc[dr, DC_DCDC_COLS["i_node"]])
                jr = _map_bus_rows(dcdc[dr, DC_DCDC_COLS["j_node"]])
                oki = ir >= 0
                okj = jr >= 0
                if np.any(oki):
                    np.add.at(p_net, ir[oki], -dcdc[dr[oki], DC_DCDC_COLS["i_p"]])
                if np.any(okj):
                    np.add.at(p_net, jr[okj], -dcdc[dr[okj], DC_DCDC_COLS["j_p"]])
        ext_bus_p = self._external_dc_bus_p_injection
        if ext_bus_p is not None:
            ep_arr = np.asarray(ext_bus_p, dtype=np.float64)
            if ep_arr.size == n_bus:
                p_net -= ep_arr
        for edge_code, table, cols in (
            (0, zero_branch, DC_ZERO_BRANCH_COLS),
            (1, switch, DC_SWITCH_COLS),
            (2, breaker, DC_BREAK_COLS),
        ):
            solved_rows = solved_by_type[edge_code]
            if not solved_rows or table is None or not table.size:
                continue
            sr_arr = np.asarray(sorted(solved_rows), dtype=np.int64)
            ir = _map_bus_rows(table[sr_arr, cols["i_node"]])
            jr = _map_bus_rows(table[sr_arr, cols["j_node"]])
            pz = table[sr_arr, cols["p"]]
            oki = ir >= 0
            okj = jr >= 0
            if np.any(oki):
                np.add.at(p_net, ir[oki], -pz[oki])
            if np.any(okj):
                np.add.at(p_net, jr[okj], pz[okj])

        from lfcore.common import solve_collapsed_zero_edge_flows

        u_arr = np.asarray(miss_u, dtype=np.int64)
        v_arr = np.asarray(miss_v, dtype=np.int64)
        p_flows = solve_collapsed_zero_edge_flows(u_arr, v_arr, p_net)
        vu = bus[u_arr, DC_BUS_COLS["voltage"]]
        i_flows = np.divide(
            p_flows,
            vu,
            out=np.zeros(p_flows.size, dtype=np.float64),
            where=np.abs(vu) > self.min_voltage,
        )
        tables_map = {
            0: (zero_branch, DC_ZERO_BRANCH_COLS),
            1: (switch, DC_SWITCH_COLS),
            2: (breaker, DC_BREAK_COLS),
        }
        for k_idx, (ec, r_idx) in enumerate(zip(miss_type, miss_row)):
            if ec in tables_map:
                tbl, cols = tables_map[ec]
                tbl[r_idx, cols["p"]] = float(p_flows[k_idx])
                tbl[r_idx, cols["current"]] = float(i_flows[k_idx])
            elif ec == 3:
                pf = float(p_flows[k_idx])
                branch[r_idx, DC_BRANCH_COLS["i_p"]] = pf
                branch[r_idx, DC_BRANCH_COLS["j_p"]] = -pf
                branch[r_idx, DC_BRANCH_COLS["current"]] = float(i_flows[k_idx])
    def _write_ppc_result_to_network(self) -> None:
        """Copy ppc results back to an optional DCPowerNetwork object."""
        network = self._network_writeback
        if network is None or not self.result:
            return

        def assign_nodes(seq, rows_arr):
            if not seq:
                return
            seq_list = list(seq)
            if rows_arr is not None and len(rows_arr) == len(seq_list):
                seq_ids = [int(getattr(nd, "idx", -1)) for nd in seq_list]
                row_ids = rows_arr[:, DC_BUS_COLS["idx"]].astype(np.int64).tolist()
                if seq_ids == row_ids:
                    for nd, row in zip(seq_list, rows_arr):
                        n_idx = int(getattr(nd, "idx", -1))
                        nd.voltage = float(row[DC_BUS_COLS["voltage"]])
                        nd.is_alive = n_idx in self.alive_node_dict
                        nd.is_slack = n_idx in slack_node_ids
                    return
            # 长度不等或顺序不同时按 (idx, occurrence_order) 精确配对，杜绝重复 idx 互相覆写
            occ_map: Dict[Tuple[int, int], Any] = {}
            occ_cnt: Dict[int, int] = {}
            if rows_arr is not None and len(rows_arr):
                for row in rows_arr:
                    k_i = int(row[DC_BUS_COLS["idx"]])
                    c_i = occ_cnt.get(k_i, 0)
                    occ_map[(k_i, c_i)] = row
                    occ_cnt[k_i] = c_i + 1
            seen_cnt: Dict[int, int] = {}
            for nd in seq_list:
                n_idx = int(getattr(nd, "idx", -1))
                c_i = seen_cnt.get(n_idx, 0)
                seen_cnt[n_idx] = c_i + 1
                row = occ_map.get((n_idx, c_i))
                if row is None:
                    row = occ_map.get((n_idx, 0))
                nd.voltage = 0.0 if row is None else float(row[DC_BUS_COLS["voltage"]])
                nd.is_alive = n_idx in self.alive_node_dict
                nd.is_slack = n_idx in slack_node_ids

        bus_rows = self.result.get("bus")
        slack_pos_set = set(self.slack_node_arr.tolist())
        slack_node_ids = {
            int(node_id)
            for node_id, pos in self.alive_node_dict.items()
            if int(pos) in slack_pos_set
        }
        nodes_seq = getattr(network, "nodes", [])
        assign_nodes(nodes_seq, bus_rows)
        buses_seq = getattr(network, "buses", None)
        if buses_seq is not None and buses_seq is not nodes_seq:
            assign_nodes(buses_seq, bus_rows)

        def assign_devices(devices, key, idx_col, attrs):
            rows = self.result.get(key)
            names, columns = zip(*attrs)
            try:
                dev_list = list(devices)
            except Exception:
                return
            if not dev_list:
                return
            topo = self._ppc_topology
            topo_devs = getattr(topo, "devices", None) if topo is not None else None
            topo_rec = topo_devs.get(key) if isinstance(topo_devs, dict) else None
            topo_alive_arr = (
                np.asarray(topo_rec.alive_mask, dtype=bool).tolist()
                if (topo_rec is not None and rows is not None and len(rows) == len(getattr(topo_rec, "alive_mask", ())))
                else None
            )
            is_switch_table = key in {"switch", "break", "breaker"}
            if rows is not None and len(rows) == len(dev_list):
                dev_ids = [int(getattr(dev, "idx", -1)) for dev in dev_list]
                row_ids = rows[:, idx_col].astype(np.int64).tolist()
                if dev_ids == row_ids:
                    vals_2d = rows[:, columns].tolist()
                    for pos_i, (dev, row_vals) in enumerate(zip(dev_list, vals_2d)):
                        for attr, value in zip(names, row_vals):
                            if attr == "closed_status":
                                setattr(dev, attr, int(round(float(value))) if np.isfinite(float(value)) else 0)
                            else:
                                setattr(dev, attr, value)
                        if topo_alive_arr is not None:
                            dev.is_alive = bool(topo_alive_arr[pos_i])
                            continue
                        run_stat = int(getattr(dev, "run_stat", 1)) == 1
                        status_ok = (
                            int(getattr(dev, "closed_status", getattr(dev, "status", 1))) == 1
                            if is_switch_table
                            else True
                        )
                        i_node = getattr(dev, "i_node", getattr(dev, "node", None))
                        j_node = getattr(dev, "j_node", None)
                        i_ok = True if i_node is None else (int(i_node) in self.alive_node_dict)
                        j_ok = True if j_node is None else (int(j_node) in self.alive_node_dict)
                        dev.is_alive = bool(run_stat and status_ok and i_ok and j_ok)
                    return

            row_by_occ: Dict[Tuple[int, int], Any] = {}
            alive_by_occ: Dict[Tuple[int, int], bool] = {}
            occ_cnt: Dict[int, int] = {}
            if rows is not None and len(rows):
                r_ids = rows[:, idx_col].astype(np.int64).tolist()
                r_vals = rows[:, columns].tolist()
                for pos_i, (rid, rval) in enumerate(zip(r_ids, r_vals)):
                    c_i = occ_cnt.get(rid, 0)
                    row_by_occ[(rid, c_i)] = rval
                    if topo_alive_arr is not None:
                        alive_by_occ[(rid, c_i)] = bool(topo_alive_arr[pos_i])
                    occ_cnt[rid] = c_i + 1
            seen_cnt: Dict[int, int] = {}
            for dev in dev_list:
                dev_idx_i = int(getattr(dev, "idx", -1))
                c_i = seen_cnt.get(dev_idx_i, 0)
                seen_cnt[dev_idx_i] = c_i + 1
                row = row_by_occ.get((dev_idx_i, c_i))
                alive_key = (dev_idx_i, c_i)
                if row is None:
                    row = row_by_occ.get((dev_idx_i, 0))
                    alive_key = (dev_idx_i, 0)
                if row is None:
                    for attr, _col in attrs:
                        setattr(dev, attr, 0.0)
                    dev.is_alive = False
                    continue
                for attr, value in zip(names, row):
                    if attr == "closed_status":
                        setattr(dev, attr, int(round(float(value))) if np.isfinite(float(value)) else 0)
                    else:
                        setattr(dev, attr, value)
                if alive_key in alive_by_occ:
                    dev.is_alive = bool(alive_by_occ[alive_key])
                    continue
                run_stat = int(getattr(dev, "run_stat", 1)) == 1
                if is_switch_table:
                    status_ok = int(
                        getattr(dev, "closed_status", getattr(dev, "status", 1))
                    ) == 1
                else:
                    status_ok = True
                i_node = getattr(dev, "i_node", getattr(dev, "node", None))
                j_node = getattr(dev, "j_node", i_node)
                dev.is_alive = (
                    run_stat
                    and status_ok
                    and int(i_node) in self.alive_node_dict
                    and int(j_node) in self.alive_node_dict
                )

        assign_devices(
            getattr(network, "branches", []),
            "branch",
            DC_BRANCH_COLS["idx"],
            (("i_p", DC_BRANCH_COLS["i_p"]), ("j_p", DC_BRANCH_COLS["j_p"]), ("current", DC_BRANCH_COLS["current"])),
        )
        assign_devices(
            getattr(network, "zero_branches", []),
            "zero_branch",
            DC_ZERO_BRANCH_COLS["idx"],
            (("p", DC_ZERO_BRANCH_COLS["p"]), ("current", DC_ZERO_BRANCH_COLS["current"])),
        )
        assign_devices(
            getattr(network, "switches", []),
            "switch",
            DC_SWITCH_COLS["idx"],
            (
                ("p", DC_SWITCH_COLS["p"]),
                ("current", DC_SWITCH_COLS["current"]),
                ("closed_status", DC_SWITCH_COLS["closed_status"]),
            ),
        )
        assign_devices(
            getattr(network, "breakers", []),
            "break",
            DC_BREAK_COLS["idx"],
            (
                ("p", DC_BREAK_COLS["p"]),
                ("current", DC_BREAK_COLS["current"]),
                ("closed_status", DC_BREAK_COLS["closed_status"]),
            ),
        )
        assign_devices(
            getattr(network, "loads", []),
            "load",
            DC_LOAD_COLS["idx"],
            (("p", DC_LOAD_COLS["p"]), ("current", DC_LOAD_COLS["current"])),
        )
        assign_devices(
            getattr(network, "generators", []),
            "gen",
            DC_GEN_COLS["idx"],
            (("p", DC_GEN_COLS["p"]), ("current", DC_GEN_COLS["current"])),
        )
        assign_devices(
            getattr(network, "dcdc_converters", []),
            "dcdc",
            DC_DCDC_COLS["idx"],
            (
                ("i_p", DC_DCDC_COLS["i_p"]),
                ("j_p", DC_DCDC_COLS["j_p"]),
                ("i_c", DC_DCDC_COLS["i_c"]),
                ("j_c", DC_DCDC_COLS["j_c"]),
            ),
        )

    def _build_lf_result_from_ppc(self) -> DCLFResult:
        """基于 PPC 结果数组构建按需物化的 DCLFResult（全部字段保持 dict 兼容）。"""
        result = DCLFResult()
        result.arrays = dict(self.result)
        bus_rows = result.arrays.get("bus")
        if bus_rows is None or len(bus_rows) == 0:
            return result

        ppc = self.ppc
        voltage_lookup_box = [None]

        def _get_voltage_lookup():
            fn = voltage_lookup_box[0]
            if fn is None:
                fn = build_result_voltage_lookup(bus_rows, DC_BUS_COLS["idx"], DC_BUS_COLS["voltage"])
                voltage_lookup_box[0] = fn
            return fn

        bus_names_ref = ppc.get("bus_name")

        def _build_nodes():
            names = result_name_list(bus_names_ref, len(bus_rows))
            return zip(names, map(DCNodeResult, bus_rows[:, DC_BUS_COLS["voltage"]].tolist()))

        result.nodes = LazyResultDict(_build_nodes, len(bus_rows))

        def _make_two_port_dict(rows, name_key, p_i, p_j, c_col, n_i, n_j, *, neg_j_current=False):
            if rows is None or len(rows) == 0:
                return {}
            raw_names = ppc.get(name_key)

            def _builder():
                lookup = _get_voltage_lookup()
                names = result_name_list(raw_names, len(rows))
                currents = rows[:, c_col]
                i_c = currents.tolist()
                j_c = (-currents).tolist() if neg_j_current else i_c
                return zip(
                    names,
                    starmap(
                        DCTwoPortResult,
                        zip(
                            rows[:, p_i].tolist(),
                            i_c,
                            lookup(rows[:, n_i]).tolist(),
                            rows[:, p_j].tolist(),
                            j_c,
                            lookup(rows[:, n_j]).tolist(),
                        ),
                    ),
                )

            return LazyResultDict(_builder, len(rows))

        def _make_two_port_separate_dict(rows, name_key, p_i, p_j, c_i, c_j, n_i, n_j):
            if rows is None or len(rows) == 0:
                return {}
            raw_names = ppc.get(name_key)

            def _builder():
                lookup = _get_voltage_lookup()
                names = result_name_list(raw_names, len(rows))
                return zip(
                    names,
                    starmap(
                        DCTwoPortResult,
                        zip(
                            rows[:, p_i].tolist(),
                            rows[:, c_i].tolist(),
                            lookup(rows[:, n_i]).tolist(),
                            rows[:, p_j].tolist(),
                            rows[:, c_j].tolist(),
                            lookup(rows[:, n_j]).tolist(),
                        ),
                    ),
                )

            return LazyResultDict(_builder, len(rows))

        def _make_single_port_dict(rows, name_key, p_col, c_col, n_col, *, status_cols=None):
            if rows is None or len(rows) == 0:
                return {}
            raw_names = ppc.get(name_key)

            def _builder():
                lookup = _get_voltage_lookup()
                names = result_name_list(raw_names, len(rows))
                i_p = rows[:, p_col].tolist()
                i_c = rows[:, c_col].tolist()
                i_v = lookup(rows[:, n_col]).tolist()
                if status_cols is None:
                    return zip(names, starmap(DCSinglePortResult, zip(i_p, i_c, i_v)))
                st_set = rows[:, status_cols[0]].astype(np.int64, copy=False).tolist()
                st_cur = rows[:, status_cols[1]].astype(np.int64, copy=False).tolist()
                return zip(names, starmap(DCSwitchResult, zip(i_p, i_c, i_v, st_set, st_cur)))

            return LazyResultDict(_builder, len(rows))

        result.branches = _make_two_port_dict(
            result.arrays.get("branch"),
            "branch_name",
            DC_BRANCH_COLS["i_p"],
            DC_BRANCH_COLS["j_p"],
            DC_BRANCH_COLS["current"],
            DC_BRANCH_COLS["i_node"],
            DC_BRANCH_COLS["j_node"],
            neg_j_current=True,
        )
        result.dcdc_converters = _make_two_port_separate_dict(
            result.arrays.get("dcdc"),
            "dcdc_name",
            DC_DCDC_COLS["i_p"],
            DC_DCDC_COLS["j_p"],
            DC_DCDC_COLS["i_c"],
            DC_DCDC_COLS["j_c"],
            DC_DCDC_COLS["i_node"],
            DC_DCDC_COLS["j_node"],
        )
        result.zero_branches = _make_single_port_dict(
            result.arrays.get("zero_branch"),
            "zero_branch_name",
            DC_ZERO_BRANCH_COLS["p"],
            DC_ZERO_BRANCH_COLS["current"],
            DC_ZERO_BRANCH_COLS["i_node"],
        )
        result.switches = _make_single_port_dict(
            result.arrays.get("switch"),
            "switch_name",
            DC_SWITCH_COLS["p"],
            DC_SWITCH_COLS["current"],
            DC_SWITCH_COLS["i_node"],
            status_cols=(
                DC_SWITCH_COLS["closed_status_set"],
                DC_SWITCH_COLS["closed_status"],
            ),
        )
        result.breakers = _make_single_port_dict(
            result.arrays.get("break"),
            "break_name",
            DC_BREAK_COLS["p"],
            DC_BREAK_COLS["current"],
            DC_BREAK_COLS["i_node"],
            status_cols=(
                DC_BREAK_COLS["closed_status_set"],
                DC_BREAK_COLS["closed_status"],
            ),
        )
        result.generators = _make_single_port_dict(
            result.arrays.get("gen"),
            "gen_name",
            DC_GEN_COLS["p"],
            DC_GEN_COLS["current"],
            DC_GEN_COLS["node"],
        )
        result.loads = _make_single_port_dict(
            result.arrays.get("load"),
            "load_name",
            DC_LOAD_COLS["p"],
            DC_LOAD_COLS["current"],
            DC_LOAD_COLS["node"],
        )
        return result

    def _summary_node_ids(self):
        node_ids = np.full(self.N, -1, dtype=np.int32)
        for node_id, pos in self.alive_node_dict.items():
            pos = int(pos)
            node_id = int(node_id)
            if 0 <= pos < self.N and (node_ids[pos] < 0 or node_id < node_ids[pos]):
                node_ids[pos] = node_id
        if np.any(node_ids < 0) and self.alive_nodes:
            for pos, node in enumerate(self.alive_nodes[: self.N]):
                if node_ids[pos] < 0:
                    node_ids[pos] = int(getattr(node, "idx", pos))
        return node_ids

    def _write_summary_result(self):
        x = self.x
        voltage = x[:self.N].copy()
        self.result = {
            "node_id": self._summary_node_ids(),
            "voltage": voltage,
            "summary": {
                "converged": bool(self.converged),
                "iterations": int(self.iterations),
                "normF": float(self.normF),
            },
        }
        self.lf_result = None

    def _write_back(self):
        """结果回填；数值计算批量完成，Python 循环只负责对象属性赋值。"""
        self._write_back_ppc()
        if self.result_mode == "none":
            self.result = {}
            self.lf_result = None
            return
        if self.result_mode == "summary":
            self._write_summary_result()
            return

        # array 模式: 不再把 PPC 数组结果写回 Python 对象网络 (DCPowerNetwork)。
        # 这是 array 模式能省下 0.4-0.5s 的关键: 30k 节点逐设备 setattr 循环被跳过。
        if self.result_mode != "array":
            self._write_ppc_result_to_network()
        if self.result_mode != "array" and not self.skip_lf_result:
            self.lf_result = self._build_lf_result()
        else:
            self.lf_result = None
        return

    def write_array_result_to_network(self, network=None) -> None:
        """Copy array results to a DC network without rebuilding solver state."""
        if network is None:
            network = self._network_writeback
        if network is None or not self.result:
            return
        if getattr(network, "_lf_lightweight", False):
            network.result = self.result
            return
        previous = self._network_writeback
        self._network_writeback = network
        try:
            self._write_ppc_result_to_network()
        finally:
            self._network_writeback = previous

    def _build_lf_result(self) -> DCLFResult:
        return self._build_lf_result_from_ppc()

    def _build_newton_system(self, x: np.ndarray, *, return_jacobian=True, jacobian_format="csc"):
        """Compute residual and Jacobian together for one DC Newton iteration."""
        terms = self._eval_newton_terms(self.G, x)
        F = self._get_f_from_terms(x, terms)
        J = self._get_jacobi_from_terms(
            self.G,
            x,
            terms,
            matrix_format=jacobian_format,
            build_matrix=return_jacobian,
        )
        return F, J

    def run(self, result_mode=None) -> int:
        """执行直流 Newton 迭代并在收敛后回填结果。"""
        need_reprepare = False
        if result_mode is not None:
            new_mode = self._normalize_result_mode(result_mode)
            if new_mode != self.result_mode:
                need_reprepare = True
                self.result_mode = new_mode
                self._cache_csr_jacobian_pattern = False
                self.keep_node_objects = False
                self.alive_nodes = []
        try:
            if (
                need_reprepare or self.x.size == 0 or self.G is None
                or self._prepared_input_signature != lf_input_signature(self.ppc)
            ):
                self.prepare()
            return self._run_newton_raphson()
        except Exception as exc:
            invalidate_lf_solution(self)
            self.failure_reason = str(exc)
            raise

    def _run_newton_raphson(self) -> int:
        """执行牛顿-拉夫逊迭代求解（常规裸牛顿失败时自动启用稀疏 LM 信赖域回退）。"""
        x_start = self.x.copy()
        rc = self._run_newton_raphson_core()
        if rc == 0:
            return 0
        initial_diverged = (
            self.iterations <= 1
            and np.isfinite(self.normF)
            and self.normF > float(self.params.divergence_threshold)
        )
        if int(self.max_iter) >= 3 and (not initial_diverged) and self.total_vars > 0 and self.total_vars == self.total_eq:
            saved_x = self.x.copy()
            saved_iter = self.iterations
            saved_norm = self.normF
            saved_reason = self.failure_reason

            def _eval_res(cand_x: np.ndarray) -> np.ndarray:
                terms_lm = self._eval_newton_terms(self.G, cand_x)
                return self._get_f_from_terms(cand_x, terms_lm)

            def _eval_jac(cand_x: np.ndarray):
                terms_lm = self._eval_newton_terms(self.G, cand_x)
                return self._get_jacobi_from_terms(
                    self.G,
                    cand_x,
                    terms_lm,
                    matrix_format="csc",
                    build_matrix=True,
                )

            v_idx = np.asarray(self.unknown_nodes, dtype=np.int64) if hasattr(self, "unknown_nodes") else np.arange(self.N, dtype=np.int64)
            lm_starts = [x_start]
            # 优先复用 prepare() 生成的完整标准高电压初值（保留平衡机零阻抗等电位传播与 DCDC 功率初值）
            init_flat = self._initial_flat_x
            if isinstance(init_flat, np.ndarray) and init_flat.size == x_start.size:
                x_flat = init_flat.copy()
            else:
                x_flat = x_start.copy()
                if v_idx.size:
                    x_flat[v_idx] = 1.0
                if self.N < self.total_vars:
                    x_flat[self.N:] = 0.0
            if float(np.linalg.norm(x_start - x_flat, np.inf)) > 0.15:
                lm_starts.append(x_flat)
            for lm_x0 in lm_starts:
                lm_ok, lm_x, _lm_F, lm_norm, lm_iters = _run_sparse_lm_fallback(
                    lm_x0,
                    _eval_res,
                    _eval_jac,
                    tol=float(self.tol),
                    max_iter=max(int(self.max_iter) * 2, 60),
                    voltage_indices=v_idx,
                    min_voltage=float(self.min_voltage),
                    verbose=bool(self.verbose),
                    tag="dc_lf",
                )
                saved_iter += int(lm_iters)
                if lm_ok:
                    v_lm = lm_x[:self.N]
                    if v_lm.size and (not np.all(np.isfinite(v_lm)) or bool(np.any(v_lm <= float(self.min_voltage)))):
                        continue
                    # 严格复检 DCDC 二次损耗方程判别式可行性：禁止将超传输极限钳位假残差判为收敛
                    _eval_res(lm_x)
                    if self.has_infeasible_dcdc_loss():
                        self.converged = False
                        saved_x = lm_x
                        saved_norm = float(lm_norm)
                        saved_reason = "DCDC loss equation has no real root (power transfer exceeds limit)"
                        self.x = saved_x
                        self.normF = saved_norm
                        self.iterations = saved_iter
                        self.failure_reason = saved_reason
                        continue
                    self.converged = True
                    self.x = lm_x
                    self.normF = float(lm_norm)
                    self.iterations = saved_iter
                    self.failure_reason = ""
                    self._write_back()
                    return 0
                if np.isfinite(lm_norm) and (not np.isfinite(saved_norm) or lm_norm < saved_norm):
                    saved_x = lm_x
                    saved_norm = float(lm_norm)
                    saved_reason = f"牛顿及 LM 回退未收敛，最佳残差 |F|={saved_norm:.2e}"
            self.x = saved_x
            self.iterations = saved_iter
            self.normF = saved_norm
            self.failure_reason = saved_reason
            self._write_back()
        return rc

    def _apply_dc_voltage_positive_step(self, x_cur: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """牛顿更新前施加直流节点电压正界步长阻尼，防止穿零落入负电压非物理解。"""
        if self.N <= 0:
            return x_cur - delta
        v_cur = x_cur[:self.N]
        dv = delta[:self.N]
        v_cand = v_cur - dv
        v_floor = max(float(self.min_voltage), 1.0e-6)
        step_scale = 1.0
        crossing = (v_cur > v_floor) & (v_cand <= v_floor) & (dv > 0.0)
        if np.any(crossing):
            ratios = (v_cur[crossing] - v_floor) / dv[crossing]
            step_scale = float(np.clip(0.85 * float(np.min(ratios)), 1.0e-12, 1.0))
        return x_cur - step_scale * delta

    def _run_newton_raphson_core(self) -> int:
        """执行单轮牛顿-拉夫逊迭代求解。"""
        self.converged = False
        self.iterations = 0
        self.failure_reason = ""
        x = self.x.copy()

        # 若实例级黑名单上仍有非 scipy 求解器,本次迭代直接走 scipy,
        # 避免重复进入 _factor_jacobian 的同一失败路径。
        if self._instance_solver_blacklist and self._linear_solver_resolved in self._instance_solver_blacklist:
            self._linear_solver_resolved = "scipy"
            self._linear_solver_fn = spsolve
        resolved_name = self._linear_solver_resolved
        solver_fn = self._linear_solver_fn
        reusable_factorizer = None
        adaptive_factor = _AdaptiveNewtonFactor()
        n_vars = int(x.size)

        for it in range(self.max_iter):
            self.iterations += 1
            terms = self._eval_newton_terms(self.G, x)
            F = self._get_f_from_terms(x, terms)
            self.normF = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

            rollback_x = adaptive_factor.check_rollback(self.normF)
            if rollback_x is not None:
                x = rollback_x
                terms = self._eval_newton_terms(self.G, x)
                F = self._get_f_from_terms(x, terms)
                self.normF = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

            if self.verbose:
                print(f"Iter {it + 1}: |F| = {self.normF:.2e}")

            if self.normF < self.tol:
                v_cur_chk = x[:self.N]
                if v_cur_chk.size and (
                    not np.all(np.isfinite(v_cur_chk)) or bool(np.any(v_cur_chk <= float(self.min_voltage)))
                ):
                    self.converged = False
                    self.failure_reason = f"第 {it + 1} 次迭代出现非物理负/过低直流电压解 (minV={float(np.min(v_cur_chk)):.4g})"
                    self.x = x
                    self._write_back()
                    return -1
                if self.has_infeasible_dcdc_loss():
                    self.converged = False
                    self.failure_reason = "DCDC 换流器传输功率超出损耗二次方程实根极限（判别式 < 0），无法满足能量守恒"
                    self.x = x
                    self._write_back()
                    return -1
                if self.verbose:
                    print(f"收敛于第 {it + 1} 次迭代")
                self.converged = True
                self.x = x
                self._write_back()
                return 0

            # 发散 / 非有限残差提前终止，避免空跑后续迭代
            if not np.isfinite(self.normF) or self.normF > self.params.divergence_threshold:
                self.failure_reason = f"第 {it + 1} 次迭代残差发散 (|F|={self.normF:.2e})"
                if self.verbose:
                    print(self.failure_reason)
                self.x = x
                self._write_back()
                return -1

            if adaptive_factor.can_reuse(self.normF, n_vars):
                try:
                    delta = adaptive_factor.solve_reused(F, x, self.normF)
                    if np.all(np.isfinite(delta)):
                        x = self._apply_dc_voltage_positive_step(x, delta)
                        continue
                except (RuntimeError, ValueError, ArithmeticError):
                    pass
                adaptive_factor.reset()

            J = self._get_jacobi_from_terms(
                self.G,
                x,
                terms,
                matrix_format="csc",
                build_matrix=True,
            )

            try:
                if reusable_factorizer is None:
                    reusable_factorizer = _make_reusable_factorizer(J, resolved_name)
                factor = (
                    reusable_factorizer.factor(J)
                    if reusable_factorizer is not None
                    else _factor_jacobian(J, resolved_name, solver_fn)
                )
                delta = factor.solve(F)
                adaptive_factor.update_factor(factor, self.normF)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                # 仅在真正与求解器/数值相关的异常上降级；其他异常继续向上抛。
                # 不要污染模块级缓存:同一进程内其他 calc 实例仍可继续使用
                # KLU/UMFPACK,本次只在当前实例上回退到 scipy SuperLU。
                if resolved_name not in {"scipy", "superlu", "default"}:
                    self._instance_solver_blacklist.add(resolved_name)
                    if self.verbose:
                        print(f"[dc_lf] 可选稀疏求解器 {resolved_name!r} 失败，回退到 scipy: {exc}")
                reusable_factorizer = None
                adaptive_factor.reset()
                resolved_name, solver_fn = "scipy", spsolve
                self._linear_solver_resolved = "scipy"
                self._linear_solver_fn = spsolve
                try:
                    delta = spsolve(J, F)
                except Exception:
                    delta = np.full(F.shape, np.nan, dtype=np.float64)

            if not np.all(np.isfinite(delta)):
                self.failure_reason = f"第 {it + 1} 次迭代线性求解返回非有限修正量"
                self.x = x
                self._write_back()
                return -1

            # 与 AC 潮流一致：方程定义为 F(x)=0，使用新数组并施加电压正界步长阻尼。
            x = self._apply_dc_voltage_positive_step(x, delta)

        # 退出前评估末步更新态 x_{k+1} 的真实残差，避免已收敛解被误判失败及 self.x / self.normF 错位
        if self.max_iter > 0:
            terms_end = self._eval_newton_terms(self.G, x)
            F_end = self._get_f_from_terms(x, terms_end)
            self.normF = float(np.linalg.norm(F_end, np.inf)) if F_end.size else 0.0
            if np.isfinite(self.normF) and self.normF < self.tol:
                v_end_chk = x[:self.N]
                if v_end_chk.size and (
                    not np.all(np.isfinite(v_end_chk)) or bool(np.any(v_end_chk <= float(self.min_voltage)))
                ):
                    self.converged = False
                    self.failure_reason = f"末步迭代出现非物理负/过低直流电压解 (minV={float(np.min(v_end_chk)):.4g})"
                    self.x = x
                    self._write_back()
                    return -1
                if self.has_infeasible_dcdc_loss():
                    self.converged = False
                    self.failure_reason = "DCDC 换流器传输功率超出损耗二次方程实根极限（判别式 < 0），无法满足能量守恒"
                    self.x = x
                    self._write_back()
                    return -1
                self.converged = True
                self.x = x
                self._write_back()
                return 0

        self.failure_reason = f"未在最大迭代次数 {self.max_iter} 内收敛 (|F|={self.normF:.2e})"
        if self.verbose:
            print(f"达到最大迭代次数 {self.max_iter}，未收敛")
        self.x = x
        self._write_back()
        return -1

def print_dc_result(calc: DCPowerFlowCalc, rc: int) -> None:
    # 9. 输出详细结果
    print("\n===输出直流电网潮流计算结果===")

    if calc.result:
        def _names(key, count):
            values = calc.ppc.get(key)
            if values is None:
                return np.asarray([str(i) for i in range(count)], dtype=object)
            return values

        bus = calc.result["bus"]
        bus_names = _names("bus_name", bus.shape[0])
        slack_node_ids = {
            int(node_id)
            for node_id, pos in calc.alive_node_dict.items()
            if int(pos) in calc.slack_nodes
        }

        print("\n1. 节点电压 (pu):")
        for row, name in zip(bus, bus_names):
            node_idx = int(row[DC_BUS_COLS["idx"]])
            flag = " (松弛节点)" if node_idx in slack_node_ids else ""
            print(f"   节点 {node_idx} {name}: {row[DC_BUS_COLS['voltage']]:.6f}{flag}")

        branch = calc.result["branch"]
        branch_names = _names("branch_name", branch.shape[0])
        print("\n2. 普通电阻支路信息:")
        for row, name in zip(branch, branch_names):
            loss = row[DC_BRANCH_COLS["i_p"]] + row[DC_BRANCH_COLS["j_p"]]
            print(
                f"   支路 {int(row[DC_BRANCH_COLS['idx']])} {name} "
                f"({int(row[DC_BRANCH_COLS['i_node']])}->{int(row[DC_BRANCH_COLS['j_node']])}, "
                f"r={row[DC_BRANCH_COLS['r']]}pu):"
            )
            print(f"     电流: {row[DC_BRANCH_COLS['current']]:.6f} pu")
            print(f"     送端功率: {row[DC_BRANCH_COLS['i_p']]:.6f} pu, 受端功率: {row[DC_BRANCH_COLS['j_p']]:.6f} pu")
            print(f"     损耗功率: {loss:.6f} pu")

        zero_branch = calc.result["zero_branch"]
        zero_names = _names("zero_branch_name", zero_branch.shape[0])
        print("\n3. 零阻抗支路信息:")
        for row, name in zip(zero_branch, zero_names):
            print(
                f"   零阻抗支路 {int(row[DC_ZERO_BRANCH_COLS['idx']])} {name} "
                f"({int(row[DC_ZERO_BRANCH_COLS['i_node']])}->{int(row[DC_ZERO_BRANCH_COLS['j_node']])}):"
            )
            print(f"     电流: {row[DC_ZERO_BRANCH_COLS['current']]:.6f} pu, 功率: {row[DC_ZERO_BRANCH_COLS['p']]:.6f} pu")

        switch = calc.result["switch"]
        switch_names = _names("switch_name", switch.shape[0])
        print("\n4. 开关信息:")
        for row, name in zip(switch, switch_names):
            status = "闭合" if int(row[DC_SWITCH_COLS["closed_status"]]) == 1 else "断开"
            i_node = int(row[DC_SWITCH_COLS["i_node"]])
            j_node = int(row[DC_SWITCH_COLS["j_node"]])
            print(
                f"   开关 {int(row[DC_SWITCH_COLS['idx']])} {name} "
                f"({i_node}->{j_node}, 状态:{status}):"
            )
            print(f"     电流: {row[DC_SWITCH_COLS['current']]:.6f} pu, 功率: {row[DC_SWITCH_COLS['p']]:.6f} pu")

        breaker = calc.result["break"]
        breaker_names = _names("break_name", breaker.shape[0])
        if breaker.shape[0]:
            print("\n4.1 刀闸信息:")
            for row, name in zip(breaker, breaker_names):
                status = "闭合" if int(row[DC_BREAK_COLS["closed_status"]]) == 1 else "断开"
                i_node = int(row[DC_BREAK_COLS["i_node"]])
                j_node = int(row[DC_BREAK_COLS["j_node"]])
                print(
                    f"   刀闸 {int(row[DC_BREAK_COLS['idx']])} {name} "
                    f"({i_node}->{j_node}, 状态:{status}):"
                )
                print(
                    f"     电流: {row[DC_BREAK_COLS['current']]:.6f} pu, "
                    f"功率: {row[DC_BREAK_COLS['p']]:.6f} pu"
                )

        dcdc = calc.result["dcdc"]
        dcdc_names = _names("dcdc_name", dcdc.shape[0])
        print("\n5. DC-DC变流器信息:")
        for row, name in zip(dcdc, dcdc_names):
            print(
                f"   变流器 {int(row[DC_DCDC_COLS['idx']])} {name} "
                f"({int(row[DC_DCDC_COLS['i_node']])}->{int(row[DC_DCDC_COLS['j_node']])}):"
            )
            print(f"     送端功率: {row[DC_DCDC_COLS['i_p']]:.6f} pu, 送端电流: {row[DC_DCDC_COLS['i_c']]:.6f} pu")
            print(f"     受端功率: {row[DC_DCDC_COLS['j_p']]:.6f} pu, 受端电流: {row[DC_DCDC_COLS['j_c']]:.6f} pu")
            print(f"     损耗功率: {row[DC_DCDC_COLS['i_p']] + row[DC_DCDC_COLS['j_p']]:.6f} pu")

        load = calc.result["load"]
        load_names = _names("load_name", load.shape[0])
        print("\n6. 负荷信息:")
        for row, name in zip(load, load_names):
            print(f"   负荷 {int(row[DC_LOAD_COLS['idx']])} {name} (节点{int(row[DC_LOAD_COLS['node']])}):")
            print(f"     消耗功率: {row[DC_LOAD_COLS['p']]:.6f} pu, 电流: {row[DC_LOAD_COLS['current']]:.6f} pu")

        gen = calc.result["gen"]
        gen_names = _names("gen_name", gen.shape[0])
        print("\n7. 发电机信息:")
        for row, name in zip(gen, gen_names):
            print(f"   发电机 {int(row[DC_GEN_COLS['idx']])} {name} (节点{int(row[DC_GEN_COLS['node']])}):")
            print(f"     出力功率: {row[DC_GEN_COLS['p']]:.6f} pu, 电流: {row[DC_GEN_COLS['current']]:.6f} pu")

        print("\n8. 计算收敛信息:")
        print(
            f"   收敛状态: {'✓ 已收敛' if calc.converged else '✗ 未收敛'}, "
            f"返回码: {rc}, 迭代次数: {calc.iterations}, 最终残差: {calc.normF:.2e}"
        )

        total_gen_power = float(np.sum(gen[:, DC_GEN_COLS["p"]])) if gen.size else 0.0
        total_load_power = float(np.sum(load[:, DC_LOAD_COLS["p"]])) if load.size else 0.0
        print("\n9. 功率平衡校验:")
        print(f"   总发电功率: {total_gen_power:.6f} pu")
        print(f"   总负荷功率: {total_load_power:.6f} pu")
        print(f"   网损: {total_gen_power - total_load_power:.6f} pu")
        return


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DC power flow")
    parser.add_argument("file", nargs="?", default=str(model_file("dc", "dc_net_30.e")), help="DC E file path")
    parser.add_argument("--para", default=str(DEFAULT_LF_PARAMETER_FILE), help="Power-flow algorithm parameter file.")
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--min-voltage", type=float, default=None)
    parser.add_argument("--linear-solver", default="pyklu")
    parser.add_argument("--result-mode", default="full", choices=("full", "array", "summary", "none"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ppc = load_dc_ppc_from_e_file(args.file)
    calc = DCPowerFlowCalc(
        ppc,
        parameter_file=args.para,
        tol=args.tol,
        max_iter=args.max_iter,
        min_voltage=args.min_voltage,
        linear_solver=args.linear_solver,
        result_mode=args.result_mode,
        verbose=not args.quiet,
    )
    rc = calc.run()
    if not args.quiet and calc.result_mode == "full":
        print_dc_result(calc, rc)
    elif not args.quiet:
        print(f"收敛状态: {'已收敛' if calc.converged else '未收敛'}, iter={calc.iterations}, normF={calc.normF:.3e}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
