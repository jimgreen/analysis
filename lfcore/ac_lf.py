import argparse
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import spsolve

try:
    from scipy.sparse.linalg import use_solver as _scipy_use_solver
    _scipy_use_solver(useUmfpack=False)
except Exception:
    pass

from collections import deque
from typing import List, Tuple, Dict, Optional
import warnings
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"
for path in (ROOT_DIR, MODEL_DIR):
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
from ac_array_model import (
    ACAC_COLS,
    ACAC_SIDE_CONTROL_CODE,
    ACAC_SIDE_CONTROL_LABEL,
    BREAK_COLS,
    BRANCH_COLS,
    BUS_COLS,
    CTRL_P,
    CTRL_PQ,
    CTRL_PV,
    CTRL_SLACK,
    GEN_COLS,
    LOAD_COLS,
    SHUNT_B,
    SHUNT_COLS,
    SHUNT_Q,
    SHUNT_V,
    SHUNT_Z,
    SWITCH_COLS,
    THREE_WINDING_TRANSFORMER_COLS,
    TRANSFORMER_COLS,
    ZERO_BRANCH_COLS,
    acac_combined_control_code,
    build_ac_ppc_from_e_file,
    build_ac_ppc_from_mat_file,
    build_ac_ppc_from_network,
    sanitize_ac_voltage_setpoints,
)
from ac_model import ACAC_SIDE_CONTROL_TYPES
from model.ppc_topology import build_ac_ppc_with_topology_from_e_file, ensure_ac_ppc_topology
from model.switching_status import (
    apply_lf_closed_status_boundaries,
    finalize_lf_closed_status_results,
)
from itertools import starmap
from model.topology import build_lf_control_bus_groups
try:
    from lfcore.common import (
        ACNodeResult,
        ACSinglePortResult,
        ACSwitchResult,
        ACThreePortResult,
        ACTwoPortResult,
        LazyResultDict,
        ac_small_impedance_branch_mask,
        ac_small_impedance_transformer_mask,
        allocate_grouped_residual,
        invalidate_lf_solution,
        isolated_lf_ppc,
        lf_input_signature,
        require_finite_lf_values,
        allocate_limited_residual,
        build_group_share_metadata as _build_group_share_metadata,
        build_result_voltage_lookup,
        build_zero_branch_components_fast,
        find_spanning_tree_edges,
        normalize_result_mode as _normalize_lf_result_mode,
        optional_ppc_vector,
        result_name_list,
        select_safe_zero_impedance_edges,
    )
except ImportError:  # pragma: no cover - direct script import path
    from common import (
        ACNodeResult,
        ACSinglePortResult,
        ACSwitchResult,
        ACThreePortResult,
        ACTwoPortResult,
        LazyResultDict,
        ac_small_impedance_branch_mask,
        ac_small_impedance_transformer_mask,
        allocate_grouped_residual,
        invalidate_lf_solution,
        isolated_lf_ppc,
        lf_input_signature,
        require_finite_lf_values,
        allocate_limited_residual,
        build_group_share_metadata as _build_group_share_metadata,
        build_result_voltage_lookup,
        build_zero_branch_components_fast,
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
    from lfcore.ill_conditioned_solver import (
        ESPRConfig as _ESPRConfig,
        ESPRDiagnostics as _ESPRDiagnostics,
        run_espr_newton_ac as _run_espr_newton_ac,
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
    from ill_conditioned_solver import (
        ESPRConfig as _ESPRConfig,
        ESPRDiagnostics as _ESPRDiagnostics,
        run_espr_newton_ac as _run_espr_newton_ac,
    )


AC_NODE_TYPE_PQ = np.int8(1)
AC_NODE_TYPE_PV = np.int8(2)
AC_NODE_TYPE_SLACK = np.int8(3)
AC_NODE_TYPE_LABELS = {
    int(AC_NODE_TYPE_PQ): "PQ",
    int(AC_NODE_TYPE_PV): "PV",
    int(AC_NODE_TYPE_SLACK): "SLACK",
}


def ac_node_type_label(node_type) -> str:
    return AC_NODE_TYPE_LABELS.get(int(node_type), str(int(node_type)))


@dataclass
class ACLFResult:
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)
    acac_converters: Dict[str, SimpleNamespace] = field(default_factory=dict)
    branches: Dict[str, SimpleNamespace] = field(default_factory=dict)
    transformers: Dict[str, SimpleNamespace] = field(default_factory=dict)
    three_winding_transformers: Dict[str, SimpleNamespace] = field(default_factory=dict)
    nodes: Dict[str, SimpleNamespace] = field(default_factory=dict)
    zero_branches: Dict[str, SimpleNamespace] = field(default_factory=dict)
    breakers: Dict[str, SimpleNamespace] = field(default_factory=dict)
    switches: Dict[str, SimpleNamespace] = field(default_factory=dict)
    generators: Dict[str, SimpleNamespace] = field(default_factory=dict)
    loads: Dict[str, SimpleNamespace] = field(default_factory=dict)


def load_ac_ppc_from_e_file(file_name) -> Dict:
    """Read an AC E/MATPOWER file into PPC with topology arrays attached."""
    path = Path(file_name)
    suffix = path.suffix.lower()
    if suffix in {".m", ".mat"}:
        ppc = build_ac_ppc_from_mat_file(path)
        ppc["source"] = str(path.resolve())
        return ensure_ac_ppc_topology(ppc)
    return build_ac_ppc_with_topology_from_e_file(path)


def _build_csr_pattern_from_raw_coords(raw_rows, raw_cols, n_rows: int):
    """Build a CSR sparsity pattern and raw-entry-to-CSR-position map.

    ``raw_rows``/``raw_cols`` may contain duplicate coordinates.  The returned
    ``raw_to_csr`` array maps each raw coordinate to the corresponding entry in
    the unique CSR pattern so runtime values can be accumulated with
    a precomputed copy/reduce plan.
    """
    return build_compressed_pattern_from_raw_coords(raw_rows, raw_cols, n_rows)


class _PPCNode:
    __slots__ = ("idx", "name", "vbase", "voltage", "angle")

    def __init__(self, idx, name, vbase, voltage, angle):
        self.idx = idx
        self.name = name
        self.vbase = vbase
        self.voltage = voltage
        self.angle = angle


def safe_division(a, b, default=0.0):
    """安全除法，避免除零错误"""
    try:
        return a / b if abs(b) > 1e-12 else default
    except Exception:
        return default


def matpower_branch_stamp(r: float, x: float, b: float = 0.0, tap: float = 1.0, shift: float = 0.0):
    """Return MATPOWER-compatible branch admittance entries Yff, Yft, Ytf, Ytt."""
    y = safe_division(1.0, complex(r, x))
    tap_mag = tap if abs(tap) > 1e-12 else 1.0
    tap_complex = tap_mag * np.exp(1j * np.deg2rad(shift))
    y_sh = 1j * b / 2.0
    y_series_shunt = y + y_sh
    return (
        y_series_shunt / (tap_complex * np.conj(tap_complex)),
        -y / np.conj(tap_complex),
        -y / tap_complex,
        y_series_shunt,
    )


def matpower_branch_stamp_vectorized(r, x, b=0.0, tap=1.0, shift=0.0):
    """Vectorized MATPOWER-compatible branch admittance stamp for branch batches.

    ``b`` remains a branch parameter, not a transformer parameter. It is the
    total shunt susceptance and is applied as ``j*b/2`` at each end.
    """
    r = np.asarray(r, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), r.shape)
    tap = np.broadcast_to(np.asarray(tap, dtype=np.float64), r.shape)
    shift = np.broadcast_to(np.asarray(shift, dtype=np.float64), r.shape)

    z = r + 1j * x
    y = np.divide(
        1.0,
        z,
        out=np.zeros(r.shape, dtype=np.complex128),
        where=np.abs(z) > 1e-12,
    )
    tap_mag = np.where(np.abs(tap) > 1e-12, tap, 1.0)
    tap_complex = tap_mag * np.exp(1j * np.deg2rad(shift))
    y_sh = 1j * b / 2.0
    y_series_shunt = y + y_sh
    return (
        y_series_shunt / (tap_complex * np.conj(tap_complex)),
        -y / np.conj(tap_complex),
        -y / tap_complex,
        y_series_shunt,
    )


def matpower_transformer_stamp_vectorized(r, x, gt=0.0, bt=0.0, tap=1.0, shift=0.0):
    """Vectorized T-type transformer stamp with one grounding branch on the i side.

    ``gt + j*bt`` is a single shunt admittance on the i side before the ideal
    tap/phase-shift transformer. It is not MATPOWER's symmetric ``BR_B`` line
    charging and must not be split across both terminals.
    """
    r = np.asarray(r, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    gt = np.broadcast_to(np.asarray(gt, dtype=np.float64), r.shape)
    bt = np.broadcast_to(np.asarray(bt, dtype=np.float64), r.shape)
    tap = np.broadcast_to(np.asarray(tap, dtype=np.float64), r.shape)
    shift = np.broadcast_to(np.asarray(shift, dtype=np.float64), r.shape)

    z = r + 1j * x
    y = np.divide(
        1.0,
        z,
        out=np.zeros(r.shape, dtype=np.complex128),
        where=np.abs(z) > 1e-12,
    )
    tap_mag = np.where(np.abs(tap) > 1e-12, tap, 1.0)
    tap_complex = tap_mag * np.exp(1j * np.deg2rad(shift))
    # Transformer shunt is single-ended: add it only to the i-side
    # self-admittance, then refer it through the complex tap.
    y_ground = gt + 1j * bt
    return (
        (y + y_ground) / (tap_complex * np.conj(tap_complex)),
        -y / np.conj(tap_complex),
        -y / tap_complex,
        y,
    )


def three_winding_transformer_stamp_vectorized(
    i_r,
    i_x,
    j_r,
    j_x,
    k_r,
    k_x,
    gt=0.0,
    bt=0.0,
    i_tap=1.0,
    i_shift=0.0,
    j_tap=1.0,
    j_shift=0.0,
    k_tap=1.0,
    k_shift=0.0,
    *,
    zero_impedance_threshold: float = 0.0,
):
    """Return the Kron-reduced 3x3 terminal admittance stamp.

    The three leakage impedances connect each terminal to an internal star
    point. The star voltage is analytically eliminated, so no synthetic bus is
    exposed to load flow or state estimation. The result shape is ``(n, 3, 3)``.
    """
    inputs = np.broadcast_arrays(
        np.asarray(i_r, dtype=np.float64),
        np.asarray(i_x, dtype=np.float64),
        np.asarray(j_r, dtype=np.float64),
        np.asarray(j_x, dtype=np.float64),
        np.asarray(k_r, dtype=np.float64),
        np.asarray(k_x, dtype=np.float64),
        np.asarray(gt, dtype=np.float64),
        np.asarray(bt, dtype=np.float64),
        np.asarray(i_tap, dtype=np.float64),
        np.asarray(i_shift, dtype=np.float64),
        np.asarray(j_tap, dtype=np.float64),
        np.asarray(j_shift, dtype=np.float64),
        np.asarray(k_tap, dtype=np.float64),
        np.asarray(k_shift, dtype=np.float64),
    )
    (
        i_r,
        i_x,
        j_r,
        j_x,
        k_r,
        k_x,
        gt,
        bt,
        i_tap,
        i_shift,
        j_tap,
        j_shift,
        k_tap,
        k_shift,
    ) = inputs
    shape = i_r.shape
    z = np.stack((i_r + 1j * i_x, j_r + 1j * j_x, k_r + 1j * k_x), axis=-1)
    tap = np.stack((i_tap, j_tap, k_tap), axis=-1)
    tap = np.where(np.abs(tap) > 1e-12, tap, 1.0)
    shift = np.stack((i_shift, j_shift, k_shift), axis=-1)
    tapc = tap * np.exp(1j * np.deg2rad(shift))
    z_flat = z.reshape(-1, 3)
    tapc_flat = tapc.reshape(-1, 3)
    exact_zero_arm = np.abs(z_flat) <= 1e-12
    exact_zero_count = np.count_nonzero(exact_zero_arm, axis=1)
    invalid = np.flatnonzero(exact_zero_count > 1)
    if invalid.size:
        raise ValueError(
            "ACThreeWindingTransformer cannot contain more than one zero-impedance winding; "
            f"invalid flattened row(s): {invalid.tolist()}"
        )
    zero_arm = exact_zero_arm.copy()
    thr = float(zero_impedance_threshold or 0.0)
    if thr > 0.0:
        small_arm = (np.abs(z_flat.real) < thr) & (np.abs(z_flat.imag) < thr)
        promote = (exact_zero_count == 0) & (np.count_nonzero(small_arm, axis=1) == 1)
        if np.any(promote):
            zero_arm[promote] = small_arm[promote]
    zero_count = np.count_nonzero(zero_arm, axis=1)

    y_flat = np.divide(
        1.0,
        z_flat,
        out=np.zeros(z_flat.shape, dtype=np.complex128),
        where=~zero_arm,
    )
    stamp_flat = np.zeros((z_flat.shape[0], 3, 3), dtype=np.complex128)

    regular = zero_count == 0
    if np.any(regular):
        y_regular = y_flat[regular]
        tap_regular = tapc_flat[regular]
        y_sum = np.sum(y_regular, axis=1)
        inv_y_sum = np.divide(
            1.0,
            y_sum,
            out=np.zeros(y_sum.shape, dtype=np.complex128),
            where=np.abs(y_sum) > 1e-12,
        )
        from_star = y_regular / np.conj(tap_regular)
        to_star = y_regular / tap_regular
        regular_stamp = -from_star[:, :, None] * to_star[:, None, :] * inv_y_sum[:, None, None]
        diag = np.arange(3)
        regular_stamp[:, diag, diag] += y_regular / (tap_regular * np.conj(tap_regular))
        stamp_flat[regular] = regular_stamp

    single_zero = zero_count == 1
    for anchor in range(3):
        rows = np.flatnonzero(single_zero & zero_arm[:, anchor])
        if rows.size == 0:
            continue
        anchor_tap = tapc_flat[rows, anchor]
        for terminal in range(3):
            if terminal == anchor:
                continue
            terminal_y = y_flat[rows, terminal]
            terminal_tap = tapc_flat[rows, terminal]
            stamp_flat[rows, anchor, anchor] += terminal_y / (anchor_tap * np.conj(anchor_tap))
            stamp_flat[rows, terminal, terminal] += terminal_y / (terminal_tap * np.conj(terminal_tap))
            stamp_flat[rows, anchor, terminal] -= terminal_y / (np.conj(anchor_tap) * terminal_tap)
            stamp_flat[rows, terminal, anchor] -= terminal_y / (np.conj(terminal_tap) * anchor_tap)

    gt_flat = np.asarray(gt, dtype=np.float64).reshape(-1)
    bt_flat = np.asarray(bt, dtype=np.float64).reshape(-1)
    stamp_flat[:, 0, 0] += (gt_flat + 1j * bt_flat) / (
        tapc_flat[:, 0] * np.conj(tapc_flat[:, 0])
    )
    return stamp_flat.reshape(shape + (3, 3))


# ==============================================================================
# 核心潮流计算类（精简极速版）
# ==============================================================================
class ACPowerFlowCalc:
    """交流潮流计算类（极坐标牛顿-拉夫逊法）。

    求解变量按 ``theta_unknown``、``V_unknown``、零阻抗支路辅助电位
    ``phi_re/phi_im`` 排列。节点 P/Q 平衡、PV/Slack 电压约束、零阻抗
    支路电压相等约束和 phi 参考约束共同组成 Newton 方程组。

    这里的 LF 还承担母线控制语义：同一 AC 母线上多个定压设备时，
    允许按平均 ``v_set`` 建立等效电压目标，并按既定能力系数分摊
    有功/无功失衡。SE 侧暂不强制复用这套硬聚合规则。
    """
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _defer_csc_pattern = False
    _external_ac_bus_p_injection = None
    _external_ac_bus_q_injection = None
    _network_writeback = None
    _ppc_node_row_lookup = None
    _ppc_topology = None
    _prepared_input_signature = None
    _theta_pos_by_node = None
    _zero_edge_idx_arr = None
    result_mode = None
    skip_lf_result = False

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
        espr_config: Optional[_ESPRConfig] = None,
    ):
        self.params = (parameters or load_lf_parameters(parameter_file)).with_overrides(
            tol=tol,
            max_iter=max_iter,
            min_voltage=min_voltage,
        )
        self._network_writeback = None
        if isinstance(network, dict) and network.get("format") == "ac_ppc_v1":
            # 隔离外层 dict 及预处理可能原地修改的数值表数组，严禁污染调用方输入 ppc
            self.ppc = isolated_lf_ppc(network)
        elif island is None and hasattr(network, "nodes"):
            self._network_writeback = network
            existing_ppc = getattr(network, "ppc", None)
            if isinstance(existing_ppc, dict) and existing_ppc.get("format") == "ac_ppc_v1":
                self.ppc = isolated_lf_ppc(existing_ppc)
            else:
                self.ppc = build_ac_ppc_from_network(network)
            if hasattr(network, "source") and "source" not in self.ppc:
                self.ppc["source"] = str(getattr(network, "source"))
        else:
            raise ValueError("ACPowerFlowCalc requires ac_ppc_v1 or ACPowerNetwork input")
        self.result_mode = self._normalize_result_mode(result_mode)
        self.keep_node_objects = False
        # NR 主循环仅使用 CSC 格式；CSR 模式改为在 get_jacobi(x) 首次需要时懒构建
        self._cache_csr_jacobian_pattern = False
        self.tol = self.params.tol
        self.max_iter = self.params.max_iter
        self.min_voltage = self.params.min_voltage
        self.zero_impedance_threshold = float(getattr(self.params, "zero_impedance_threshold", DEFAULT_ZERO_IMPEDANCE_THRESHOLD))
        self._small_z_branch_rows = np.empty(0, dtype=np.int32)
        self._small_z_branch_a = np.empty(0, dtype=np.int32)
        self._small_z_branch_b = np.empty(0, dtype=np.int32)
        self._small_z_transformer_rows = np.empty(0, dtype=np.int32)
        self._small_z_transformer_a = np.empty(0, dtype=np.int32)
        self._small_z_transformer_b = np.empty(0, dtype=np.int32)
        # 用户请求的求解器名原样保留，便于上层日志/测试断言；实际 callable
        # 由 _resolve_linear_solver 决定，未安装时回退 SuperLU。
        self.linear_solver = str(linear_solver or "pyklu").strip().lower()
        self._linear_solver_resolved, self._linear_solver_fn = _resolve_linear_solver(self.linear_solver)
        # 实例级可选求解器黑名单: 失败时只在本实例回退 scipy, 不污染模块缓存。
        self._instance_solver_blacklist: set = set()
        self.verbose = bool(verbose)
        self.solver_mode = str(solver_mode or "auto").strip().lower()
        self.espr_config = espr_config
        self.espr_diagnostics: Optional[_ESPRDiagnostics] = None
        self.target_island = island
        self.skipped_islands: List = []
        self.calc_islands: List = []

        # 状态变量
        self.converged: bool = False
        self.iterations: int = 0
        self.normF: float = np.inf
        self.failure_reason: str = ""
        self.lf_result = None

        # 核心变量初始化（精简合并）
        self.N: int = 0
        self.node_list: List = []
        self.node_pos: Dict[int, int] = {}
        self.ppc_node_idx = np.array([], dtype=np.int64)
        self.ppc_node_name = np.array([], dtype=object)
        self.ppc_node_vbase = np.array([], dtype=np.float64)
        self.ppc_node_voltage = np.array([], dtype=np.float64)
        self.ppc_node_angle = np.array([], dtype=np.float64)
        self._ppc_node_row_lookup = np.array([], dtype=np.int32)
        self._active_node_solver_lookup = np.array([], dtype=np.int32)
        self.active_node_rows = np.array([], dtype=np.int32)
        self.active_node_solver_pos = np.array([], dtype=np.int32)
        self._topology_bus_to_solver_pos = np.array([], dtype=np.int32)
        self._lf_control_bus_groups = None
        self.isl = None
        self.Y: Optional[csr_matrix] = None

        # 节点参数（使用更简洁的初始化方式）
        self.node_type: np.ndarray = np.array([])
        self.V_spec: np.ndarray = np.array([])
        self.theta_spec: np.ndarray = np.array([])
        self.P_spec: np.ndarray = np.array([])
        self.Q_spec: np.ndarray = np.array([])
        self._slack_mask = np.array([], dtype=bool)
        self._fixed_voltage_mask = np.array([], dtype=bool)
        self.load_info: List = []
        self.slack_node: int = -1

        # 零阻抗支路相关。
        # 零阻抗支路不进入常规 Y 矩阵；这里把每个零阻抗连通分量映射为
        # 一组 phi 辅助变量，支路电流由两端 phi 差表示。
        self.zero_edges = []
        self.comp_nodes: List[List[int]] = []
        self.comp_tree_edges: List[List[int]] = []
        self.phi_node: List[int] = []
        self.phi_comp: List[int] = []
        self.ref_phi_idx: List[int] = []
        self.zero_branch_info: np.ndarray = np.array([])
        self.N_phi: int = 0

        # 变量/方程索引。
        # theta_idx/V_idx 指向 Newton 状态向量中的列号；后续构造残差和
        # 雅可比时只使用这些预计算索引，避免在迭代中重复查表。
        self.theta_unknown: np.ndarray = np.array([])
        self.V_unknown: np.ndarray = np.array([])
        self.theta_idx = np.array([], dtype=np.int32)
        self.V_idx = np.array([], dtype=np.int32)
        self.base_phi_re: int = 0
        self.base_phi_im: int = 0
        self.n_theta: int = 0
        self.n_V: int = 0
        self.total_vars: int = 0
        self.total_eq: int = 0

        # 缓存变量（精简键名）
        self._cache = dict(theta=None, V=None, Vc=None, cos_theta=None, sin_theta=None, P_load=None, Q_load=None)

        # 迭代变量
        self.x: np.ndarray = np.array([])
        self.load_pos = np.array([], dtype=np.int32)
        self.load_pv0 = np.array([], dtype=np.float64)
        self.load_pv1 = np.array([], dtype=np.float64)
        self.load_pv2 = np.array([], dtype=np.float64)
        self.load_qv0 = np.array([], dtype=np.float64)
        self.load_qv1 = np.array([], dtype=np.float64)
        self.load_qv2 = np.array([], dtype=np.float64)
        self.zero_idx = np.array([], dtype=np.int32)
        self.zero_type = np.array([], dtype=np.int32)
        self.zero_a = np.array([], dtype=np.int32)
        self.zero_b = np.array([], dtype=np.int32)
        self.zero_phi_a = np.array([], dtype=np.int32)
        self.zero_phi_b = np.array([], dtype=np.int32)
        self.zero_top_left_rows = np.array([], dtype=np.int32)
        self.zero_top_left_cols = np.array([], dtype=np.int32)
        self.zero_top_left_edge = np.array([], dtype=np.intp)
        self.zero_top_left_kind = np.array([], dtype=np.int8)
        self.zero_top_left_data = np.array([], dtype=np.float64)
        self.zero_top_right_rows = np.array([], dtype=np.int32)
        self.zero_top_right_cols = np.array([], dtype=np.int32)
        self.zero_top_right_edge = np.array([], dtype=np.intp)
        self.zero_top_right_kind = np.array([], dtype=np.int8)
        self.zero_top_right_data = np.array([], dtype=np.float64)
        self.zero_bottom_left_rows = np.array([], dtype=np.int32)
        self.zero_bottom_left_cols = np.array([], dtype=np.int32)
        self.zero_bottom_left_node = np.array([], dtype=np.int32)
        self.zero_bottom_left_kind = np.array([], dtype=np.int8)
        self.zero_bottom_left_data = np.array([], dtype=np.float64)
        self.zero_bottom_right_rows = np.array([], dtype=np.int32)
        self.zero_bottom_right_cols = np.array([], dtype=np.int32)
        self.zero_bottom_right_data = np.array([], dtype=np.float64)
        self.zero_top_left_pos_by_kind = ()
        self.zero_top_left_edge_by_kind = ()
        self.zero_top_right_pos_by_kind = ()
        self.zero_top_right_edge_by_kind = ()
        self.zero_bottom_left_pos_by_kind = ()
        self.zero_bottom_left_node_by_kind = ()
        self._zero_I_re = np.array([], dtype=np.float64)
        self._zero_I_im = np.array([], dtype=np.float64)
        self._zero_Va = np.array([], dtype=np.float64)
        self._zero_Vb = np.array([], dtype=np.float64)
        self._zero_cos_a = np.array([], dtype=np.float64)
        self._zero_sin_a = np.array([], dtype=np.float64)
        self._zero_cos_b = np.array([], dtype=np.float64)
        self._zero_sin_b = np.array([], dtype=np.float64)
        self._zero_a_pv = np.array([], dtype=np.float64)
        self._zero_a_pt = np.array([], dtype=np.float64)
        self._zero_b_pv = np.array([], dtype=np.float64)
        self._zero_b_pt = np.array([], dtype=np.float64)
        self._zero_va_cos = np.array([], dtype=np.float64)
        self._zero_va_sin = np.array([], dtype=np.float64)
        self._zero_vb_cos = np.array([], dtype=np.float64)
        self._zero_vb_sin = np.array([], dtype=np.float64)
        self._zero_tmp = np.array([], dtype=np.float64)
        self.pq_theta_rows = np.array([], dtype=np.int32)
        self.pq_v_cols = np.array([], dtype=np.int32)
        self.Y_diag = np.array([], dtype=np.complex128)
        self.Y_jac_rows = np.array([], dtype=np.int32)
        self.Y_jac_cols = np.array([], dtype=np.int32)
        self.Y_jac_data = np.array([], dtype=np.complex128)
        self.Y_jac_g = np.array([], dtype=np.float64)
        self.Y_jac_b = np.array([], dtype=np.float64)
        self.Y_jac_diag = np.array([], dtype=np.complex128)
        self.Y_offdiag_indices: List[np.ndarray] = []
        self.Y_offdiag_data: List[np.ndarray] = []
        self.theta_col_by_node = np.array([], dtype=np.int32)
        self.v_col_by_node = np.array([], dtype=np.int32)
        self.p_row_by_node = np.array([], dtype=np.int32)
        self.q_row_by_node = np.array([], dtype=np.int32)
        self.standard_jac_csr_indices = np.array([], dtype=np.int32)
        self.standard_jac_csr_indptr = np.array([], dtype=np.int32)
        self.standard_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
        self.standard_jac_csr_data = np.array([], dtype=np.float64)
        self.standard_jac_csr_sum_plan = build_raw_sum_plan(self.standard_jac_raw_to_csr_pos, 0)
        self.standard_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
        self.standard_jac_csc_indices = np.array([], dtype=np.int32)
        self.standard_jac_csc_indptr = np.array([], dtype=np.int32)
        self.standard_jac_csc_data = np.array([], dtype=np.float64)
        self._standard_jac_csc_matrix = None
        self.standard_jac_csc_sum_plan = build_raw_sum_plan(self.standard_jac_raw_to_csc_pos, 0)
        self.full_jac_raw_data = np.array([], dtype=np.float64)
        self._full_jac_raw_rows = np.array([], dtype=np.int32)
        self._full_jac_raw_cols = np.array([], dtype=np.int32)
        self.full_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
        self.full_jac_csr_indices = np.array([], dtype=np.int32)
        self.full_jac_csr_indptr = np.array([], dtype=np.int32)
        self.full_jac_csr_data = np.array([], dtype=np.float64)
        self.full_jac_csr_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csr_pos, 0)
        self.full_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
        self.full_jac_csc_indices = np.array([], dtype=np.int32)
        self.full_jac_csc_indptr = np.array([], dtype=np.int32)
        self.full_jac_csc_data = np.array([], dtype=np.float64)
        self._full_jac_csc_matrix = None
        self.full_jac_csc_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csc_pos, 0)
        self.full_jac_standard_slice = slice(0, 0)
        self.full_jac_zero_top_left_slice = slice(0, 0)
        self.full_jac_zero_top_right_slice = slice(0, 0)
        self.full_jac_zero_bottom_left_slice = slice(0, 0)
        self.full_jac_zero_bottom_right_slice = slice(0, 0)
        self.std_jac_load_nodes = np.array([], dtype=np.int32)
        self.std_jac_load_extra_nodes = np.array([], dtype=np.int32)
        self.std_jac_load_p_pos = np.array([], dtype=np.intp)
        self.std_jac_load_q_pos = np.array([], dtype=np.intp)
        self._jac_w_work = np.array([], dtype=np.complex128)
        self._jac_tmp = np.array([], dtype=np.float64)
        self._state_cos = np.array([], dtype=np.float64)
        self._state_sin = np.array([], dtype=np.float64)
        self._state_u_conj = np.array([], dtype=np.complex128)
        self._has_voltage_dependent_load = False
        self._const_p_load = np.array([], dtype=np.float64)
        self._const_q_load = np.array([], dtype=np.float64)
        self.live_gens: List = []
        self.live_loads: List = []
        self.live_shunts: List = []
        self.live_branches: List = []
        self.live_transformers: List = []
        self.live_zero_branches: List = []
        self.live_switches: List = []
        self.gen_pos = np.array([], dtype=np.int32)
        self.gen_share = np.array([], dtype=np.float64)
        self.load_obj_pos = np.array([], dtype=np.int32)
        self.shunt_pos = np.array([], dtype=np.int32)
        self.branch_i = np.array([], dtype=np.int32)
        self.branch_j = np.array([], dtype=np.int32)
        self.branch_yff = np.array([], dtype=np.complex128)
        self.branch_yft = np.array([], dtype=np.complex128)
        self.branch_ytf = np.array([], dtype=np.complex128)
        self.branch_ytt = np.array([], dtype=np.complex128)
        self.transformer_i = np.array([], dtype=np.int32)
        self.transformer_j = np.array([], dtype=np.int32)
        self.transformer_yff = np.array([], dtype=np.complex128)
        self.transformer_yft = np.array([], dtype=np.complex128)
        self.transformer_ytf = np.array([], dtype=np.complex128)
        self.transformer_ytt = np.array([], dtype=np.complex128)
        self.active_bus_rows = np.array([], dtype=np.int32)
        self.row_to_pos = np.array([], dtype=np.int32)
        self.ppc_gen_rows = np.array([], dtype=np.int32)
        self.ppc_gen_pos = np.array([], dtype=np.int32)
        self.ppc_gen_share = np.array([], dtype=np.float64)
        self.ppc_gen_p_min = np.array([], dtype=np.float64)
        self.ppc_gen_q_min = np.array([], dtype=np.float64)
        self.ppc_gen_q_max = np.array([], dtype=np.float64)
        self.ppc_auto_slack_mask = np.array([], dtype=bool)
        self._external_ac_p_injection = None
        self._external_ac_q_injection = None
        self.N_acac = 0
        self.acac_start = 0
        self.acac_eq_start = 0
        self.ac_core_vars = 0
        self.ac_core_eq = 0
        self.ppc_load_rows = np.array([], dtype=np.int32)
        self.ppc_load_pos = np.array([], dtype=np.int32)
        self.ppc_shunt_rows = np.array([], dtype=np.int32)
        self.ppc_shunt_pos = np.array([], dtype=np.int32)
        self.ppc_branch_rows = np.array([], dtype=np.int32)
        self.ppc_transformer_rows = np.array([], dtype=np.int32)
        self._state_theta = np.array([], dtype=np.float64)
        self._state_voltage = np.array([], dtype=np.float64)
        self._state_vc = np.array([], dtype=np.complex128)
        self._empty_phi = np.array([], dtype=np.float64)
        self._state_x_obj = None
        self._power_x_obj = None
        self._last_Ibus = None
        self._last_Sbus = None
        self._load_p_work = np.array([], dtype=np.float64)
        self._load_q_work = np.array([], dtype=np.float64)
        self._load_dp_work = np.array([], dtype=np.float64)
        self._load_dq_work = np.array([], dtype=np.float64)
        self._load_vm_work = np.array([], dtype=np.float64)
        self._load_value_work = np.array([], dtype=np.float64)
        self._load_aux_work = np.array([], dtype=np.float64)
        self._residual_work = np.array([], dtype=np.float64)
        self.result: Dict = {}
        self._clear_acac_arrays()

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
        espr_config: Optional[_ESPRConfig] = None,
    ) -> "ACPowerFlowCalc":
        """Build an AC PPC-backed solver directly from file.

        Accepted inputs:
        - `.e` named-unit/network files
        - `.m` / `.mat` MATPOWER cases
        """
        path = Path(file_name)
        suffix = path.suffix.lower()
        if suffix in {".m", ".mat"}:
            ppc = build_ac_ppc_from_mat_file(path)
        elif suffix == ".e":
            ppc = build_ac_ppc_from_e_file(path)
        else:
            raise ValueError(f"ACPowerFlowCalc.from_file_fast() only supports .e/.m/.mat files, got: {path}")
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
        return _normalize_lf_result_mode(result_mode, "AC")

    def _cache_node_type_masks(self):
        self._slack_mask = self.node_type == AC_NODE_TYPE_SLACK
        self._fixed_voltage_mask = self._slack_mask | (self.node_type == AC_NODE_TYPE_PV)

    # --------------------------------------------------------------------------
    # 私有辅助函数（精简版）
    # --------------------------------------------------------------------------
    def _extract_state_vars(self, x: np.ndarray, update_cache: bool = True) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """将扁平 Newton 向量还原为 theta、V 和零阻抗支路的 phi 变量。"""
        theta = self._state_theta
        V = self._state_voltage

        # 已知节点（Slack/PV）的设定值已在 prepare 阶段预填，此处仅更新未知节点切片
        theta[self.theta_unknown] = x[:self.n_theta]
        V[self.V_unknown] = x[self.n_theta:self.n_theta + self.n_V]

        # 提取 phi 变量
        phi_re = x[self.base_phi_re:self.base_phi_re + self.N_phi] if self.N_phi > 0 else self._empty_phi
        phi_im = x[self.base_phi_im:self.base_phi_im + self.N_phi] if self.N_phi > 0 else self._empty_phi

        # 更新缓存（原地复用预分配三角函数和复电压缓冲区）
        if update_cache:
            cos_theta = self._state_cos
            sin_theta = self._state_sin
            np.cos(theta, out=cos_theta)
            np.sin(theta, out=sin_theta)
            Vc = self._state_vc
            np.multiply(V, cos_theta, out=Vc.real)
            np.multiply(V, sin_theta, out=Vc.imag)
            u_conj = self._state_u_conj
            u_conj.real = cos_theta
            np.negative(sin_theta, out=u_conj.imag)
            cache = self._cache
            cache['theta'] = theta
            cache['V'] = V
            cache['cos_theta'] = cos_theta
            cache['sin_theta'] = sin_theta
            cache['Vc'] = Vc
            self._state_x_obj = x
            self._power_x_obj = None
            self._last_Ibus = None
            self._last_Sbus = None

        return theta, V, phi_re, phi_im

    def _calc_power_balance(self, theta: np.ndarray, V: np.ndarray, phi_re: np.ndarray, phi_im: np.ndarray) -> Tuple[
        np.ndarray, np.ndarray]:
        """计算每个节点的 P/Q 不平衡量，包含 Y 矩阵注入、负荷和零阻抗电流。"""
        # 从缓存获取预计算值
        cache = self._cache
        Vc = cache['Vc']

        # 导纳注入功率
        I_y = self.Y.dot(Vc)
        S_y = Vc * np.conj(I_y)
        self._power_x_obj = self._state_x_obj
        self._last_Ibus = I_y
        self._last_Sbus = S_y

        # 负荷功率
        P_load, Q_load = self._calc_load_power(V)
        cache['P_load'] = P_load
        cache['Q_load'] = Q_load

        # 功率不平衡量（无零阻抗支路时跳过零数组分配与加法）
        if self.N_phi > 0 and self.zero_a.size:
            P_zero, Q_zero = self._calc_zero_branch_power(Vc, phi_re, phi_im)
            return S_y.real + P_zero - self.P_spec + P_load, S_y.imag + Q_zero - self.Q_spec + Q_load
        return S_y.real - self.P_spec + P_load, S_y.imag - self.Q_spec + Q_load

    def _calc_load_power(self, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算各节点负荷功率，恒功率负荷直接复用预聚合常量数组。"""
        if not self._has_voltage_dependent_load:
            return self._const_p_load, self._const_q_load

        P_load = self._load_p_work
        Q_load = self._load_q_work
        P_load.fill(0.0)
        Q_load.fill(0.0)

        if self.load_pos.size:
            vm_vals = self._load_vm_work
            values = self._load_value_work
            aux = self._load_aux_work
            np.take(V, self.load_pos, out=vm_vals)

            # 向量化计算负荷功率
            np.multiply(vm_vals, vm_vals, out=values)
            values *= self.load_pv2
            np.multiply(self.load_pv1, vm_vals, out=aux)
            values += aux
            values += self.load_pv0

            # 累加至对应节点（bincount 比 np.add.at 快 5-10×）。
            P_load[:] = np.bincount(self.load_pos, weights=values, minlength=self.N)

            np.multiply(vm_vals, vm_vals, out=values)
            values *= self.load_qv2
            np.multiply(self.load_qv1, vm_vals, out=aux)
            values += aux
            values += self.load_qv0
            Q_load[:] = np.bincount(self.load_pos, weights=values, minlength=self.N)

        return P_load, Q_load

    def _calc_zero_branch_power(self, Vc: np.ndarray, phi_re: np.ndarray, phi_im: np.ndarray) -> Tuple[
        np.ndarray, np.ndarray]:
        """把零阻抗支路的显式电流变量转换为两端节点功率注入。"""
        P_zero = np.zeros(self.N, dtype=np.float64)
        Q_zero = np.zeros(self.N, dtype=np.float64)

        if self.N_phi > 0 and self.zero_a.size:
            I_ab_re = phi_re[self.zero_phi_a] - phi_re[self.zero_phi_b]
            I_ab_im = phi_im[self.zero_phi_a] - phi_im[self.zero_phi_b]

            # 向量化计算功率（精简计算公式）
            Vc_a, Vc_b = Vc[self.zero_a], Vc[self.zero_b]
            Sa = Vc_a * (I_ab_re - 1j * I_ab_im)
            Sb = Vc_b * (-I_ab_re + 1j * I_ab_im)

            # bincount 比 np.add.at 快得多；分两端调用避免引入 np.concatenate。
            P_zero = np.bincount(self.zero_a, weights=Sa.real, minlength=self.N)
            P_zero += np.bincount(self.zero_b, weights=Sb.real, minlength=self.N)
            Q_zero = np.bincount(self.zero_a, weights=Sa.imag, minlength=self.N)
            Q_zero += np.bincount(self.zero_b, weights=Sb.imag, minlength=self.N)

        return P_zero, Q_zero

    def get_current(self, v: float, p: float, q: float):
        return abs(np.conj(complex(p, q)) / v) if abs(v) > self.min_voltage else 0.0

    def _ppc_node_rows(self, node_ids, *, allow_missing: bool = False) -> np.ndarray:
        node_ids = np.asarray(node_ids, dtype=np.int64)
        if self._ppc_sequential_node_ids:
            n_bus = int(self.ppc["bus"].shape[0])
            rows = node_ids.astype(np.int32)
            bad = (node_ids < 0) | (node_ids >= n_bus)
            if np.any(bad):
                if allow_missing:
                    rows = rows.copy()
                    rows[bad] = -1
                else:
                    raise KeyError(int(node_ids[np.flatnonzero(bad)[0]]))
            return rows
        lookup = self._ppc_node_row_lookup
        if isinstance(lookup, np.ndarray) and lookup.size:
            rows = np.full(node_ids.shape, -1, dtype=np.int32)
            valid = (node_ids >= 0) & (node_ids < lookup.size)
            if np.any(valid):
                rows[valid] = lookup[node_ids[valid].astype(np.intp, copy=False)]
            if (not allow_missing) and np.any(rows < 0):
                missing = int(node_ids[np.flatnonzero(rows < 0)[0]])
                raise KeyError(missing)
            return rows
        if allow_missing:
            return np.fromiter(
                (self._ppc_node_row_by_id.get(int(node_id), -1) for node_id in node_ids),
                dtype=np.int32,
                count=node_ids.size,
            )
        return np.fromiter(
            (self._ppc_node_row_by_id[int(node_id)] for node_id in node_ids),
            dtype=np.int32,
            count=node_ids.size,
        )

    def _bind_ppc_nodes_to_network(self) -> None:
        """Use original ACNode objects for network-input array solves."""
        network = self._network_writeback
        if network is None or not self.keep_node_objects:
            return
        node_by_idx = {int(node.idx): node for node in getattr(network, "nodes", [])}
        if not node_by_idx:
            return
        bound_nodes = []
        for pos, node_idx in enumerate(self.ppc_node_idx):
            node = node_by_idx.get(int(node_idx))
            if node is None:
                node = self.node_list[pos] if pos < len(self.node_list) else _PPCNode(
                    int(node_idx),
                    str(self.ppc_node_name[pos]) if pos < self.ppc_node_name.size else f"bus_{int(node_idx)}",
                    float(self.ppc_node_vbase[pos]),
                    float(self.ppc_node_voltage[pos]),
                    float(self.ppc_node_angle[pos]),
                )
            bound_nodes.append(node)
        self.node_list = bound_nodes
        self.node_pos = {int(node_idx): pos for pos, node_idx in enumerate(self.ppc_node_idx)}

    def _prepare_from_ppc(self):
        """Prepare a Newton system from an already arrayized AC ppc dictionary."""
        ppc = self.ppc
        apply_lf_closed_status_boundaries(ppc, SWITCH_COLS)
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        branch = np.asarray(ppc.get("branch", np.zeros((0, len(BRANCH_COLS)))), dtype=np.float64)
        transformer = np.asarray(ppc.get("transformer", np.zeros((0, len(TRANSFORMER_COLS)))), dtype=np.float64)
        three_winding_transformer = np.asarray(
            ppc.get(
                "three_winding_transformer",
                np.zeros((0, len(THREE_WINDING_TRANSFORMER_COLS))),
            ),
            dtype=np.float64,
        )
        gen = np.asarray(ppc.get("gen", np.zeros((0, len(GEN_COLS)))), dtype=np.float64)
        load = np.asarray(ppc.get("load", np.zeros((0, len(LOAD_COLS)))), dtype=np.float64)
        shunt = np.asarray(ppc.get("shunt", np.zeros((0, len(SHUNT_COLS)))), dtype=np.float64)
        zero_branch = np.asarray(ppc.get("zero_branch", np.zeros((0, len(ZERO_BRANCH_COLS)))), dtype=np.float64)
        switch = np.asarray(ppc.get("switch", np.zeros((0, len(SWITCH_COLS)))), dtype=np.float64)
        breaker = np.asarray(ppc.get("break", np.zeros((0, len(SWITCH_COLS)))), dtype=np.float64)
        acac = np.asarray(ppc.get("acac", np.zeros((0, len(ACAC_COLS)))), dtype=np.float64)

        n_bus_all = bus.shape[0]
        bus_ids = bus[:, BUS_COLS["idx"]].astype(np.int64)
        self._ppc_sequential_node_ids = bool(np.array_equal(bus_ids, np.arange(n_bus_all)))
        self._ppc_node_row_lookup = np.array([], dtype=np.int32)
        self._ppc_node_row_by_id = {}
        if not self._ppc_sequential_node_ids:
            _dense_cap = max(4 * n_bus_all, 1_000_000)
            if bus_ids.size and np.all(bus_ids >= 0) and int(np.max(bus_ids)) <= _dense_cap:
                self._ppc_node_row_lookup = np.full(int(np.max(bus_ids)) + 1, -1, dtype=np.int32)
                self._ppc_node_row_lookup[bus_ids.astype(np.intp, copy=False)] = np.arange(
                    n_bus_all,
                    dtype=np.int32,
                )
            else:
                self._ppc_node_row_by_id = {int(node_id): pos for pos, node_id in enumerate(bus_ids)}
        if not (ppc.pop("_topology_preverified", False) and ppc.get("_topology_arrays") is not None):
            ensure_ac_ppc_topology(ppc)
        if not ppc.pop("_setpoints_preverified", False):
            sanitize_ac_voltage_setpoints(ppc)
        topology = ppc["_topology_arrays"]
        self._ppc_topology = topology
        active_node = np.asarray(topology.node_alive_mask, dtype=bool)
        if not np.any(active_node):
            raise RuntimeError("电网中无带平衡节点的存活拓扑岛，无法进行潮流计算")

        self._prepare_ppc_solver_bus_mapping(topology, bus, gen, shunt, acac)

        active_rows = self.active_bus_rows
        self.ppc_node_idx = bus[active_rows, BUS_COLS["idx"]].astype(np.int64, copy=True)
        self.ppc_node_vbase = bus[active_rows, BUS_COLS["vbase"]].astype(np.float64, copy=True)
        self.ppc_node_voltage = self._solver_initial_voltage.astype(np.float64, copy=True)
        self.ppc_node_angle = self._solver_initial_angle.astype(np.float64, copy=True)
        active_node_ids = bus[self.active_node_rows, BUS_COLS["idx"]].astype(np.int64, copy=False)
        _active_dense_cap = max(4 * int(active_node_ids.size), 1_000_000)
        if active_node_ids.size and np.all(active_node_ids >= 0) and int(np.max(active_node_ids)) <= _active_dense_cap:
            self._active_node_solver_lookup = np.full(int(np.max(active_node_ids)) + 1, -1, dtype=np.int32)
            self._active_node_solver_lookup[active_node_ids.astype(np.intp, copy=False)] = self.active_node_solver_pos
        else:
            self._active_node_solver_lookup = np.array([], dtype=np.int32)
        if self.keep_node_objects:
            bus_names = ppc.get("bus_name", np.asarray([f"bus_{int(idx)}" for idx in bus_ids], dtype=object))
            self.ppc_node_name = np.asarray(bus_names[active_rows], dtype=object)
            self.node_list = [
                _PPCNode(
                    idx=int(idx),
                    name=str(name),
                    vbase=float(vbase),
                    voltage=float(voltage),
                    angle=float(angle),
                )
                for idx, name, vbase, voltage, angle in zip(
                    self.ppc_node_idx,
                    self.ppc_node_name,
                    self.ppc_node_vbase,
                    self.ppc_node_voltage,
                    self.ppc_node_angle,
                )
            ]
            self.node_pos = {node.idx: pos for pos, node in enumerate(self.node_list)}
        else:
            self.ppc_node_name = np.empty(self.N, dtype=object)
            self.node_list = []
            self.node_pos = {}
        self._bind_ppc_nodes_to_network()

        self.node_type = np.full(self.N, AC_NODE_TYPE_PQ, dtype=np.int8)
        self.V_spec = np.full(self.N, np.nan, dtype=np.float64)
        self.theta_spec = np.zeros(self.N, dtype=np.float64)
        self.P_spec = np.zeros(self.N, dtype=np.float64)
        self.Q_spec = np.zeros(self.N, dtype=np.float64)
        self.load_info = []
        self.slack_node = -1

        self._prepare_ppc_devices(branch, transformer, gen, load, shunt, zero_branch, switch, active_node)
        self._prepare_ppc_y_matrix(
            branch,
            transformer,
            three_winding_transformer,
            shunt,
            zero_branch=zero_branch,
            switch=switch,
            active_bus=active_node,
            breaker=breaker,
            acac=acac,
        )
        self._prepare_ppc_zero_edges(zero_branch, switch, active_node, breaker)
        # 上次计算可能有换流器。本次若为空，稀疏模式会在准备换流器之前立即生成。
        self.N_acac = 0
        has_acac_rows = bool(acac is not None and acac.size > 0)
        self._finalize_prepared_arrays(defer_full_pattern=has_acac_rows)
        self._prepare_acac_converters(acac)
        if has_acac_rows and self.N_acac == 0:
            # 若 ACAC 表非空但无有效在运设备，补齐标准/全量雅可比稀疏模式
            if self.N_phi > 0:
                self._cache_full_jacobian_pattern()
            elif not self._defer_csc_pattern:
                self._ensure_standard_csc_pattern()
        if self.verbose:
            print(f"预处理完成：节点数 {self.N}, 变量数 {self.total_vars}, 方程数 {self.total_eq}")

    def _prepare_ppc_solver_bus_mapping(self, topology, bus, gen, shunt, acac):
        """Map existing topology buses to LF buses after control-aware ideal-tie grouping."""
        controlled_bus_parts = []
        gen_topology = topology.devices.get("gen")
        if gen.size and gen_topology is not None:
            controls = gen[:, GEN_COLS["control_type"]].astype(np.int32, copy=False)
            alive = np.asarray(gen_topology.alive_mask, dtype=bool)
            controlled = alive & ((controls == CTRL_SLACK) | (controls == CTRL_PV))
            if np.any(controlled):
                controlled_bus_parts.append(
                    np.asarray(gen_topology.bus_pos, dtype=np.int32)[controlled]
                )

        shunt_topology = topology.devices.get("shunt")
        if shunt.size and shunt_topology is not None:
            controls = shunt[:, SHUNT_COLS["control_type"]].astype(np.int32, copy=False)
            alive = np.asarray(shunt_topology.alive_mask, dtype=bool)
            controlled = alive & (controls == SHUNT_V)
            if np.any(controlled):
                controlled_bus_parts.append(
                    np.asarray(shunt_topology.bus_pos, dtype=np.int32)[controlled]
                )

        if acac.size:
            run = acac[:, ACAC_COLS["run_stat"]].astype(np.int8, copy=False) == 1
            voltage_codes = (ACAC_SIDE_CONTROL_CODE["PV"], ACAC_SIDE_CONTROL_CODE["PH"])
            for node_column, control_column in (
                ("i_node", "i_control_type"),
                ("j_node", "j_control_type"),
            ):
                control = acac[:, ACAC_COLS[control_column]].astype(np.int8, copy=False)
                mask = run & np.isin(control, voltage_codes)
                if not np.any(mask):
                    continue
                node_rows = self._ppc_node_rows(acac[mask, ACAC_COLS[node_column]], allow_missing=True)
                valid = (node_rows >= 0) & (node_rows < topology.node_to_bus_pos.size)
                if np.any(valid):
                    controlled_bus_parts.append(
                        topology.node_to_bus_pos[node_rows[valid]].astype(np.int32, copy=False)
                    )

        for key in ("_external_angle_reference_node_ids", "_external_voltage_control_node_ids"):
            node_ids = np.asarray(self.ppc.get(key, ()), dtype=np.int64)
            if not node_ids.size:
                continue
            node_rows = self._ppc_node_rows(node_ids, allow_missing=True)
            valid = (node_rows >= 0) & (node_rows < topology.node_to_bus_pos.size)
            if np.any(valid):
                controlled_bus_parts.append(
                    topology.node_to_bus_pos[node_rows[valid]].astype(np.int32, copy=False)
                )

        controlled_bus_positions = (
            np.concatenate(controlled_bus_parts).astype(np.int32, copy=False)
            if controlled_bus_parts
            else np.asarray([], dtype=np.int32)
        )
        groups = build_lf_control_bus_groups(topology, controlled_bus_positions)
        self._lf_control_bus_groups = groups

        active_topology_bus = np.flatnonzero(topology.bus_alive_mask).astype(np.int32, copy=False)
        active_group = np.unique(groups.bus_to_group_pos[active_topology_bus]).astype(np.int32, copy=False)
        group_to_solver = np.full(groups.group_ids.size, -1, dtype=np.int32)
        group_to_solver[active_group] = np.arange(active_group.size, dtype=np.int32)
        self._topology_bus_to_solver_pos = group_to_solver[groups.bus_to_group_pos]

        node_bus_pos = np.asarray(topology.node_to_bus_pos, dtype=np.int32)
        self.row_to_pos = np.full(bus.shape[0], -1, dtype=np.int32)
        valid_node = (
            np.asarray(topology.node_alive_mask, dtype=bool)
            & (node_bus_pos >= 0)
            & (node_bus_pos < self._topology_bus_to_solver_pos.size)
        )
        self.row_to_pos[valid_node] = self._topology_bus_to_solver_pos[node_bus_pos[valid_node]]
        self.active_node_rows = np.flatnonzero(self.row_to_pos >= 0).astype(np.int32, copy=False)
        self.active_node_solver_pos = self.row_to_pos[self.active_node_rows]
        self.N = int(active_group.size)

        order = np.lexsort(
            (
                bus[self.active_node_rows, BUS_COLS["idx"]],
                self.active_node_solver_pos,
            )
        )
        sorted_rows = self.active_node_rows[order]
        sorted_solver = self.active_node_solver_pos[order]
        first = np.concatenate((np.asarray([True]), sorted_solver[1:] != sorted_solver[:-1]))
        self.active_bus_rows = sorted_rows[first].astype(np.int32, copy=False)

        count = np.bincount(self.active_node_solver_pos, minlength=self.N)
        voltage_sum = np.bincount(
            self.active_node_solver_pos,
            weights=bus[self.active_node_rows, BUS_COLS["voltage"]],
            minlength=self.N,
        )
        bus_angles = bus[self.active_node_rows, BUS_COLS["angle"]]
        angle_sin_sum = np.bincount(
            self.active_node_solver_pos,
            weights=np.sin(bus_angles),
            minlength=self.N,
        )
        angle_cos_sum = np.bincount(
            self.active_node_solver_pos,
            weights=np.cos(bus_angles),
            minlength=self.N,
        )
        self._solver_initial_voltage = voltage_sum / count
        self._solver_initial_angle = np.arctan2(angle_sin_sum, angle_cos_sum)

        vbase = bus[self.active_node_rows, BUS_COLS["vbase"]]
        vbase_min = np.full(self.N, np.inf, dtype=np.float64)
        vbase_max = np.full(self.N, -np.inf, dtype=np.float64)
        np.minimum.at(vbase_min, self.active_node_solver_pos, vbase)
        np.maximum.at(vbase_max, self.active_node_solver_pos, vbase)
        bad_vbase = np.flatnonzero(np.abs(vbase_max - vbase_min) > 1e-9)
        if bad_vbase.size:
            pos = int(bad_vbase[0])
            raise ValueError(
                "零阻抗等值母线包含不一致的 AC 电压基值: "
                f"solver_bus={pos}, min={vbase_min[pos]}, max={vbase_max[pos]}"
            )

    def _prepare_ppc_devices(self, branch, transformer, gen, load, shunt, zero_branch, switch, active_bus):
        """Convert live ppc device rows into compact node positions and specification arrays."""
        v_set_sum = np.zeros(self.N, dtype=np.float64)
        v_set_count = np.zeros(self.N, dtype=np.int32)
        theta_sin_sum = np.zeros(self.N, dtype=np.float64)
        theta_cos_sum = np.zeros(self.N, dtype=np.float64)
        theta_set_count = np.zeros(self.N, dtype=np.int32)
        slack_v_sum = np.zeros(self.N, dtype=np.float64)
        slack_v_count = np.zeros(self.N, dtype=np.int32)
        if gen.size:
            gen_rows = self._ppc_node_rows(gen[:, GEN_COLS["node"]], allow_missing=True)
            gen_valid = (gen_rows >= 0) & (gen_rows < active_bus.size)
            gen_live = (gen[:, GEN_COLS["run_stat"]] == 1) & gen_valid
            if np.any(gen_live):
                gen_live[gen_live] &= active_bus[gen_rows[gen_live]]
            self.ppc_gen_rows = np.where(gen_live)[0].astype(np.int32)
            self.ppc_gen_pos = self.row_to_pos[gen_rows[self.ppc_gen_rows]]
            self.ppc_gen_share = np.ones(self.ppc_gen_rows.size, dtype=np.float64)
            live_gen = gen[self.ppc_gen_rows]
            p_min = optional_ppc_vector(self.ppc, "_gen_p_min", gen.shape[0])
            q_min = optional_ppc_vector(self.ppc, "_gen_q_min", gen.shape[0])
            q_max = optional_ppc_vector(self.ppc, "_gen_q_max", gen.shape[0])
            self.ppc_gen_p_min = p_min[self.ppc_gen_rows]
            self.ppc_gen_q_min = q_min[self.ppc_gen_rows]
            self.ppc_gen_q_max = q_max[self.ppc_gen_rows]
            controls = live_gen[:, GEN_COLS["control_type"]].astype(np.int32, copy=False)

            auto_slack_rows = np.asarray(self.ppc.get("_auto_slack_gen_rows", ()), dtype=np.int32)
            auto_slack_mask = (
                np.isin(self.ppc_gen_rows, auto_slack_rows)
                if auto_slack_rows.size
                else np.zeros(self.ppc_gen_rows.size, dtype=bool)
            )
            self.ppc_auto_slack_mask = auto_slack_mask
            slack_mask = (controls == CTRL_SLACK) | auto_slack_mask
            if np.any(slack_mask):
                slack_pos = self.ppc_gen_pos[slack_mask]
                self.node_type[slack_pos] = AC_NODE_TYPE_SLACK
                self.slack_node = int(slack_pos[-1])
                np.add.at(v_set_sum, slack_pos, live_gen[slack_mask, GEN_COLS["v_set"]])
                np.add.at(v_set_count, slack_pos, 1)
                np.add.at(slack_v_sum, slack_pos, live_gen[slack_mask, GEN_COLS["v_set"]])
                np.add.at(slack_v_count, slack_pos, 1)
                slack_gen_rows = gen_rows[self.ppc_gen_rows[slack_mask]]
                slack_angles = self.ppc["bus"][slack_gen_rows, BUS_COLS["angle"]]
                np.add.at(theta_sin_sum, slack_pos, np.sin(slack_angles))
                np.add.at(theta_cos_sum, slack_pos, np.cos(slack_angles))
                np.add.at(theta_set_count, slack_pos, 1)

            pv_control_mask = (controls == CTRL_PV) & (~auto_slack_mask)
            if np.any(pv_control_mask):
                pv_pos = self.ppc_gen_pos[pv_control_mask]
                np.add.at(self.P_spec, pv_pos, live_gen[pv_control_mask, GEN_COLS["p_set"]])
                np.add.at(v_set_sum, pv_pos, live_gen[pv_control_mask, GEN_COLS["v_set"]])
                np.add.at(v_set_count, pv_pos, 1)
                pv_node_mask = self.node_type[pv_pos] != AC_NODE_TYPE_SLACK
                if np.any(pv_node_mask):
                    self.node_type[pv_pos[pv_node_mask]] = AC_NODE_TYPE_PV

            pq_mask = (controls == CTRL_PQ) | (controls == CTRL_P)
            if np.any(pq_mask):
                pq_pos = self.ppc_gen_pos[pq_mask]
                np.add.at(self.P_spec, pq_pos, live_gen[pq_mask, GEN_COLS["p_set"]])
                np.add.at(self.Q_spec, pq_pos, live_gen[pq_mask, GEN_COLS["q_set"]])

            alpha = live_gen[:, GEN_COLS["alpha"]]
            alpha_sum = np.bincount(self.ppc_gen_pos, weights=alpha, minlength=self.N)
            gen_count = np.bincount(self.ppc_gen_pos, minlength=self.N)
            positive_alpha = alpha_sum[self.ppc_gen_pos] > 0.0
            self.ppc_gen_share[positive_alpha] = alpha[positive_alpha] / alpha_sum[self.ppc_gen_pos[positive_alpha]]
            no_alpha = ~positive_alpha
            if np.any(no_alpha):
                self.ppc_gen_share[no_alpha] = 1.0 / gen_count[self.ppc_gen_pos[no_alpha]]
            slack_count = np.bincount(self.ppc_gen_pos[slack_mask], minlength=self.N) if np.any(slack_mask) else np.zeros(self.N, dtype=np.int32)
            self.ppc_multi_slack_node_mask = slack_count > 1
            self.ppc_gen_control = controls.copy()
            # 校验零阻抗/闭合开关合入同一超级母线的不同原始物理节点定压源/平衡机设定值一致性
            vctrl_gen_mask = slack_mask | pv_control_mask
            if np.any(vctrl_gen_mask):
                _vc_pos = self.ppc_gen_pos[vctrl_gen_mask]
                _vc_orig = gen_rows[self.ppc_gen_rows[vctrl_gen_mask]]
                _vc_v = live_gen[vctrl_gen_mask, GEN_COLS["v_set"]].astype(np.float64, copy=False)
                _vc_is_sl = slack_mask[vctrl_gen_mask]
                _vc_th = self.ppc["bus"][_vc_orig, BUS_COLS["angle"]].astype(np.float64, copy=False)
                _by_pos_node_v: Dict[int, Dict[int, list]] = {}
                _by_pos_node_sl: Dict[int, Dict[int, list]] = {}
                for _p_i, _o_i, _v_i, _is_s, _th_i in zip(
                    _vc_pos.tolist(),
                    _vc_orig.tolist(),
                    _vc_v.tolist(),
                    _vc_is_sl.tolist(),
                    _vc_th.tolist(),
                ):
                    _by_pos_node_v.setdefault(int(_p_i), {}).setdefault(int(_o_i), []).append(float(_v_i))
                    if _is_s:
                        _by_pos_node_sl.setdefault(int(_p_i), {}).setdefault(int(_o_i), []).append((float(_v_i), float(_th_i)))
                _two_pi_sup = 2.0 * np.pi
                for _p_i, _orig_sl_map in _by_pos_node_sl.items():
                    if len(_orig_sl_map) >= 2:
                        _sl_items = [
                            (
                                float(np.mean([pair[0] for pair in _pairs])),
                                float(
                                    np.arctan2(
                                        np.mean([np.sin(pair[1]) for pair in _pairs]),
                                        np.mean([np.cos(pair[1]) for pair in _pairs]),
                                    )
                                ),
                            )
                            for _pairs in _orig_sl_map.values()
                        ]
                        _v0_s, _th0_s = _sl_items[0]
                        for _vk_s, _thk_s in _sl_items[1:]:
                            _dv_s = abs(_vk_s - _v0_s)
                            _dth_s = abs(((_thk_s - _th0_s + np.pi) % _two_pi_sup) - np.pi)
                            if _dv_s > 1.0e-10 or _dth_s > 1.0e-10:
                                raise ValueError(
                                    f"检测到零阻抗支路短接不同设定值的交流平衡机 (dV={_dv_s:.3e}, dTheta={_dth_s:.3e})，拓扑过约束不可解"
                                )
                for _p_i, _orig_v_map in _by_pos_node_v.items():
                    if len(_orig_v_map) >= 2:
                        _v_means = [float(np.mean(_vs)) for _vs in _orig_v_map.values()]
                        _v_lo, _v_hi = min(_v_means), max(_v_means)
                        if abs(_v_hi - _v_lo) > 1.0e-10:
                            raise ValueError(
                                f"检测到零阻抗支路短接不同电压设定值的交流定压母线 (V={_v_lo:.6g} vs {_v_hi:.6g})，拓扑过约束不可解"
                            )
        else:
            self.ppc_gen_rows = self.ppc_gen_pos = np.empty(0, dtype=np.int32)
            self.ppc_gen_share = np.empty(0, dtype=np.float64)
            self.ppc_auto_slack_mask = np.empty(0, dtype=bool)
            self.ppc_gen_p_min = self.ppc_gen_q_min = self.ppc_gen_q_max = np.empty(0, dtype=np.float64)
            self.ppc_multi_slack_node_mask = np.zeros(self.N, dtype=bool)
            self.ppc_gen_control = np.array([], dtype=np.int32)
            _by_pos_node_v = {}

        if shunt.size:
            shunt_rows = self._ppc_node_rows(shunt[:, SHUNT_COLS["node"]], allow_missing=True)
            shunt_valid = (shunt_rows >= 0) & (shunt_rows < active_bus.size)
            shunt_live = (shunt[:, SHUNT_COLS["run_stat"]] == 1) & shunt_valid
            if np.any(shunt_live):
                shunt_live[shunt_live] &= active_bus[shunt_rows[shunt_live]]
            self.ppc_shunt_rows = np.where(shunt_live)[0].astype(np.int32)
            self.ppc_shunt_pos = self.row_to_pos[shunt_rows[self.ppc_shunt_rows]]
            live_shunt = shunt[self.ppc_shunt_rows]
            controls = live_shunt[:, SHUNT_COLS["control_type"]].astype(np.int32, copy=False)
            q_mask = controls == SHUNT_Q
            if np.any(q_mask):
                np.add.at(self.Q_spec, self.ppc_shunt_pos[q_mask], live_shunt[q_mask, SHUNT_COLS["q_set"]])
            v_control_mask = controls == SHUNT_V
            if np.any(v_control_mask):
                v_pos = self.ppc_shunt_pos[v_control_mask]
                v_set_values = live_shunt[v_control_mask, SHUNT_COLS["v_set"]]
                np.add.at(v_set_sum, v_pos, v_set_values)
                np.add.at(v_set_count, v_pos, 1)
                pv_node_mask = self.node_type[v_pos] != AC_NODE_TYPE_SLACK
                if np.any(pv_node_mask):
                    self.node_type[v_pos[pv_node_mask]] = AC_NODE_TYPE_PV
                sh_orig_v = shunt_rows[self.ppc_shunt_rows[v_control_mask]]
                for _p_i, _o_i, _v_i in zip(v_pos.tolist(), sh_orig_v.tolist(), v_set_values.tolist()):
                    _by_pos_node_v.setdefault(int(_p_i), {}).setdefault(int(_o_i), []).append(float(_v_i))
                for _p_i in set(int(p) for p in v_pos.tolist()):
                    _orig_v_map = _by_pos_node_v.get(_p_i, {})
                    if len(_orig_v_map) >= 2:
                        _v_means = [float(np.mean(_vs)) for _vs in _orig_v_map.values()]
                        _v_lo, _v_hi = min(_v_means), max(_v_means)
                        if abs(_v_hi - _v_lo) > 1.0e-10:
                            raise ValueError(
                                f"检测到零阻抗支路短接不同电压设定值的交流定压母线 (V={_v_lo:.6g} vs {_v_hi:.6g})，拓扑过约束不可解"
                            )

        else:
            self.ppc_shunt_rows = self.ppc_shunt_pos = np.empty(0, dtype=np.int32)

        v_mask = v_set_count > 0
        if np.any(v_mask):
            self.V_spec[v_mask] = v_set_sum[v_mask] / v_set_count[v_mask]
        # 同一节点同时挂有 SLACK 与 PV/SHUNT_V 时，节点电压目标优先服从 SLACK，不被后者均值拉偏
        sl_v_mask = slack_v_count > 0
        if np.any(sl_v_mask):
            self.V_spec[sl_v_mask] = slack_v_sum[sl_v_mask] / slack_v_count[sl_v_mask]
        theta_mask = theta_set_count > 0
        if np.any(theta_mask):
            # 多平衡机相角采用圆均值 atan2(sum(sin), sum(cos))，杜绝跨 ±π 线性平均引发 180° 反相
            self.theta_spec[theta_mask] = np.arctan2(
                theta_sin_sum[theta_mask], theta_cos_sum[theta_mask]
            )

        if load.size:
            load_rows = self._ppc_node_rows(load[:, LOAD_COLS["node"]], allow_missing=True)
            load_valid = (load_rows >= 0) & (load_rows < active_bus.size)
            load_live = (load[:, LOAD_COLS["run_stat"]] == 1) & load_valid
            if np.any(load_live):
                load_live[load_live] &= active_bus[load_rows[load_live]]
            self.ppc_load_rows = np.where(load_live)[0].astype(np.int32)
            self.ppc_load_pos = self.row_to_pos[load_rows[self.ppc_load_rows]]
            require_finite_lf_values(
                "AC", pbase=load[self.ppc_load_rows, LOAD_COLS["pbase"]],
                qbase=load[self.ppc_load_rows, LOAD_COLS["qbase"]],
            )
            self.load_info = np.column_stack(
                (
                    self.ppc_load_pos,
                    load[self.ppc_load_rows, LOAD_COLS["pbase"]] * load[self.ppc_load_rows, LOAD_COLS["pv0"]],
                    load[self.ppc_load_rows, LOAD_COLS["pbase"]] * load[self.ppc_load_rows, LOAD_COLS["pv1"]],
                    load[self.ppc_load_rows, LOAD_COLS["pbase"]] * load[self.ppc_load_rows, LOAD_COLS["pv2"]],
                    load[self.ppc_load_rows, LOAD_COLS["qbase"]] * load[self.ppc_load_rows, LOAD_COLS["qv0"]],
                    load[self.ppc_load_rows, LOAD_COLS["qbase"]] * load[self.ppc_load_rows, LOAD_COLS["qv1"]],
                    load[self.ppc_load_rows, LOAD_COLS["qbase"]] * load[self.ppc_load_rows, LOAD_COLS["qv2"]],
                )
            )

            require_finite_lf_values("AC", load_coefficients=self.load_info[:, 1:])
        else:
            self.ppc_load_rows = self.ppc_load_pos = np.empty(0, dtype=np.int32)

        external_refs = np.asarray(self.ppc.get("_external_angle_reference_node_ids", []), dtype=np.int64)
        if self.slack_node == -1 and external_refs.size == 0:
            # 优先从挂有发电机的 PV 节点提升为自动平衡机，避免误选仅挂无源 SHUNT_V 的节点
            gen_pv_indices = (
                self.ppc_gen_pos[self.ppc_gen_control == CTRL_PV]
                if self.ppc_gen_rows.size
                else np.empty(0, dtype=np.int32)
            )
            if gen_pv_indices.size:
                self.slack_node = int(gen_pv_indices[0])
            else:
                # 仅挂无有功调节能力 SHUNT_V 的节点禁止被提升为有功平衡机
                gen_node_set = set(int(p) for p in self.ppc_gen_pos.tolist()) if self.ppc_gen_rows.size else set()
                shunt_v_only_set = set()
                if self.ppc_shunt_rows.size:
                    shunt_ctrls = shunt[self.ppc_shunt_rows, SHUNT_COLS["control_type"]].astype(np.int32, copy=False)
                    shunt_v_pos = self.ppc_shunt_pos[shunt_ctrls == SHUNT_V]
                    shunt_v_only_set = {int(p) for p in shunt_v_pos.tolist()} - gen_node_set
                pv_indices = [
                    int(p) for p in np.where(self.node_type == AC_NODE_TYPE_PV)[0].tolist()
                    if int(p) not in shunt_v_only_set
                ]
                if pv_indices:
                    self.slack_node = int(pv_indices[0])
            if self.slack_node != -1:
                self.node_type[self.slack_node] = AC_NODE_TYPE_SLACK
                self.theta_spec[self.slack_node] = self.ppc["bus"][self.active_bus_rows[self.slack_node], BUS_COLS["angle"]]
                if self.ppc_gen_rows.size:
                    promoted_gen_mask = (self.ppc_gen_pos == self.slack_node) & (self.ppc_gen_control == CTRL_PV)
                    if np.any(promoted_gen_mask):
                        self.ppc_auto_slack_mask = self.ppc_auto_slack_mask | promoted_gen_mask
                        if int(np.count_nonzero(promoted_gen_mask)) > 1:
                            self.ppc_multi_slack_node_mask[self.slack_node] = True
        if self.slack_node == -1:
            if external_refs.size == 0:
                raise RuntimeError("电网中无平衡节点，无法进行潮流计算")

    def _build_ac_controlled_voltage_mask(self, acac=None) -> np.ndarray:
        """构建交流定压受控节点掩码（Slack/PV/定压并联/外部控压/ACAC 控压端）。"""
        controlled = np.asarray(self.node_type != AC_NODE_TYPE_PQ, dtype=bool).copy()
        for key in ("_external_angle_reference_node_ids", "_external_voltage_control_node_ids"):
            node_ids = np.asarray(self.ppc.get(key, ()), dtype=np.int64)
            if not node_ids.size:
                continue
            rows = self._ppc_node_rows(node_ids, allow_missing=True)
            valid = (rows >= 0) & (rows < self.row_to_pos.size)
            if np.any(valid):
                pos = self.row_to_pos[rows[valid]]
                pos = pos[pos >= 0]
                if pos.size:
                    controlled[pos] = True
        if acac is not None and acac.size:
            run = acac[:, ACAC_COLS["run_stat"]].astype(np.int8, copy=False) == 1
            voltage_codes = (ACAC_SIDE_CONTROL_CODE["PV"], ACAC_SIDE_CONTROL_CODE["PH"])
            for node_col, ctrl_col in (("i_node", "i_control_type"), ("j_node", "j_control_type")):
                ctrl = acac[:, ACAC_COLS[ctrl_col]].astype(np.int8, copy=False)
                mask = run & np.isin(ctrl, voltage_codes)
                if np.any(mask):
                    rows = self._ppc_node_rows(acac[mask, ACAC_COLS[node_col]], allow_missing=True)
                    valid = (rows >= 0) & (rows < self.row_to_pos.size)
                    if np.any(valid):
                        pos = self.row_to_pos[rows[valid]]
                        pos = pos[pos >= 0]
                        if pos.size:
                            controlled[pos] = True
        return controlled

    def _collect_explicit_zero_edge_endpoints(self, zero_branch, switch, active_bus, breaker=None):
        """提取显式零阻抗支路/开关/断路器的求解器端点对，用于小阻抗归零安全连通判定。"""
        a_parts = []
        b_parts = []
        for table, cols, require_closed in (
            (zero_branch, ZERO_BRANCH_COLS, False),
            (breaker, SWITCH_COLS, True),
            (switch, SWITCH_COLS, True),
        ):
            if table is None or not table.size:
                continue
            i_rows = self._ppc_node_rows(table[:, cols["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(table[:, cols["j_node"]], allow_missing=True)
            live = (table[:, cols["run_stat"]] == 1) & (i_rows >= 0) & (j_rows >= 0)
            if require_closed:
                live &= table[:, cols["closed_status"]] == 1
            if not np.any(live):
                continue
            cand = np.flatnonzero(live)
            ci = i_rows[cand]
            cj = j_rows[cand]
            if active_bus is not None:
                act = active_bus[ci] & active_bus[cj]
                ci = ci[act]
                cj = cj[act]
            if not ci.size:
                continue
            a_arr = self.row_to_pos[ci].astype(np.int32, copy=False)
            b_arr = self.row_to_pos[cj].astype(np.int32, copy=False)
            keep = (a_arr >= 0) & (b_arr >= 0) & (a_arr != b_arr)
            if np.any(keep):
                a_parts.append(a_arr[keep])
                b_parts.append(b_arr[keep])
        if not a_parts:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return np.concatenate(a_parts), np.concatenate(b_parts)

    def _prepare_ppc_y_matrix(
        self,
        branch,
        transformer,
        three_winding_transformer,
        shunt,
        *,
        zero_branch=None,
        switch=None,
        active_bus=None,
        breaker=None,
        acac=None,
    ):
        row_parts, col_parts, data_parts = [], [], []
        empty_i32 = np.empty(0, dtype=np.int32)
        self.ppc_branch_rows = empty_i32.copy()
        self.branch_i = empty_i32.copy()
        self.branch_j = empty_i32.copy()
        self.ppc_transformer_rows = empty_i32.copy()
        self.transformer_i = empty_i32.copy()
        self.transformer_j = empty_i32.copy()
        self._small_z_branch_rows = empty_i32.copy()
        self._small_z_branch_a = empty_i32.copy()
        self._small_z_branch_b = empty_i32.copy()
        self._small_z_transformer_rows = empty_i32.copy()
        self._small_z_transformer_a = empty_i32.copy()
        self._small_z_transformer_b = empty_i32.copy()
        self.ppc_three_winding_transformer_rows = np.asarray([], dtype=np.int32)
        self.three_winding_transformer_i = np.asarray([], dtype=np.int32)
        self.three_winding_transformer_j = np.asarray([], dtype=np.int32)
        self.three_winding_transformer_k = np.asarray([], dtype=np.int32)
        self.three_winding_transformer_y = np.zeros((0, 3, 3), dtype=np.complex128)

        thr = float(getattr(self, "zero_impedance_threshold", 0.0))

        # 预处理活跃线路与两绕组变压器，并筛选需按零阻抗处理的小阻抗候选边
        live_br_rows = empty_i32
        live_br_i = empty_i32
        live_br_j = empty_i32
        br_cand_pos = empty_i32
        br_force_zero = np.zeros(0, dtype=bool)
        self._collapsed_zero_ac_branch_rows = empty_i32
        if branch.size:
            i_rows = self._ppc_node_rows(branch[:, BRANCH_COLS["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(branch[:, BRANCH_COLS["j_node"]], allow_missing=True)
            live = (
                (branch[:, BRANCH_COLS["run_stat"]] == 1)
                & (i_rows >= 0)
                & (j_rows >= 0)
                & (self.row_to_pos[np.maximum(i_rows, 0)] >= 0)
                & (self.row_to_pos[np.maximum(j_rows, 0)] >= 0)
            )
            live_br_rows = np.where(live)[0].astype(np.int32)
            live_br_i = self.row_to_pos[i_rows[live_br_rows]].astype(np.int32, copy=False)
            live_br_j = self.row_to_pos[j_rows[live_br_rows]].astype(np.int32, copy=False)
            if live_br_rows.size:
                br_r = branch[live_br_rows, BRANCH_COLS["r"]]
                br_x = branch[live_br_rows, BRANCH_COLS["x"]]
                br_small_all = ac_small_impedance_branch_mask(br_r, br_x, thr)
                # 两端已被闭合开关缩并至同超级母线的零/小阻线路先剥离，保留其对地充电电纳并在回填阶段与并行闭合开关联合分流
                br_collapsed = br_small_all & (live_br_i == live_br_j)
                if np.any(br_collapsed):
                    self._collapsed_zero_ac_branch_rows = live_br_rows[br_collapsed].astype(np.int32, copy=False)
                    b_col = branch[self._collapsed_zero_ac_branch_rows, BRANCH_COLS["b"]]
                    nz_bc = np.abs(b_col) > 1e-12
                    if np.any(nz_bc):
                        za_c = live_br_i[br_collapsed][nz_bc]
                        row_parts.append(za_c)
                        col_parts.append(za_c)
                        data_parts.append(1j * b_col[nz_bc])
                    keep_nc = ~br_collapsed
                    live_br_rows = live_br_rows[keep_nc]
                    live_br_i = live_br_i[keep_nc]
                    live_br_j = live_br_j[keep_nc]
                    br_r = br_r[keep_nc]
                    br_x = br_x[keep_nc]
                    br_small_all = br_small_all[keep_nc]
                cand_mask = br_small_all & (live_br_i != live_br_j)
                if np.any(cand_mask):
                    br_cand_pos = np.flatnonzero(cand_mask).astype(np.int32)
                    br_force_zero = (np.abs(br_r[br_cand_pos]) <= 1e-12) & (np.abs(br_x[br_cand_pos]) <= 1e-12)

        live_tr_rows = empty_i32
        live_tr_i = empty_i32
        live_tr_j = empty_i32
        tr_cand_pos = empty_i32
        tr_force_zero = np.zeros(0, dtype=bool)
        self._collapsed_zero_ac_transformer_rows = empty_i32
        if transformer.size:
            i_rows = self._ppc_node_rows(transformer[:, TRANSFORMER_COLS["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(transformer[:, TRANSFORMER_COLS["j_node"]], allow_missing=True)
            live = (
                (transformer[:, TRANSFORMER_COLS["run_stat"]] == 1)
                & (i_rows >= 0)
                & (j_rows >= 0)
                & (self.row_to_pos[np.maximum(i_rows, 0)] >= 0)
                & (self.row_to_pos[np.maximum(j_rows, 0)] >= 0)
            )
            live_tr_rows = np.where(live)[0].astype(np.int32)
            live_tr_i = self.row_to_pos[i_rows[live_tr_rows]].astype(np.int32, copy=False)
            live_tr_j = self.row_to_pos[j_rows[live_tr_rows]].astype(np.int32, copy=False)
            if live_tr_rows.size:
                tr_r = transformer[live_tr_rows, TRANSFORMER_COLS["r"]]
                tr_x = transformer[live_tr_rows, TRANSFORMER_COLS["x"]]
                tr_tap = transformer[live_tr_rows, TRANSFORMER_COLS["tap"]]
                tr_shift = transformer[live_tr_rows, TRANSFORMER_COLS["shift"]]
                tr_small_all = ac_small_impedance_transformer_mask(tr_r, tr_x, tr_tap, tr_shift, thr)
                tr_collapsed = tr_small_all & (live_tr_i == live_tr_j)
                if np.any(tr_collapsed):
                    self._collapsed_zero_ac_transformer_rows = live_tr_rows[tr_collapsed].astype(np.int32, copy=False)
                    y_sh_col = (
                        transformer[self._collapsed_zero_ac_transformer_rows, TRANSFORMER_COLS["gt"]]
                        + 1j * transformer[self._collapsed_zero_ac_transformer_rows, TRANSFORMER_COLS["bt"]]
                    )
                    nz_shc = np.abs(y_sh_col) > 1e-12
                    if np.any(nz_shc):
                        za_tc = live_tr_i[tr_collapsed][nz_shc]
                        row_parts.append(za_tc)
                        col_parts.append(za_tc)
                        data_parts.append(y_sh_col[nz_shc])
                    keep_tnc = ~tr_collapsed
                    live_tr_rows = live_tr_rows[keep_tnc]
                    live_tr_i = live_tr_i[keep_tnc]
                    live_tr_j = live_tr_j[keep_tnc]
                    tr_r = tr_r[keep_tnc]
                    tr_x = tr_x[keep_tnc]
                    tr_small_all = tr_small_all[keep_tnc]
                cand_mask = tr_small_all & (live_tr_i != live_tr_j)
                if np.any(cand_mask):
                    tr_cand_pos = np.flatnonzero(cand_mask).astype(np.int32)
                    tr_force_zero = (np.abs(tr_r[tr_cand_pos]) <= 1e-12) & (np.abs(tr_x[tr_cand_pos]) <= 1e-12)

        # 安全筛选可转为零阻抗支路的小阻抗候选边（防止合并两个独立定压节点）
        br_as_zero = np.zeros(live_br_rows.size, dtype=bool)
        tr_as_zero = np.zeros(live_tr_rows.size, dtype=bool)
        if br_cand_pos.size or tr_cand_pos.size:
            controlled = self._build_ac_controlled_voltage_mask(acac)
            ex_a, ex_b = self._collect_explicit_zero_edge_endpoints(zero_branch, switch, active_bus, breaker)
            cand_a = np.concatenate((live_br_i[br_cand_pos], live_tr_i[tr_cand_pos])).astype(np.int32, copy=False)
            cand_b = np.concatenate((live_br_j[br_cand_pos], live_tr_j[tr_cand_pos])).astype(np.int32, copy=False)
            force_all = np.concatenate((br_force_zero, tr_force_zero))
            accepted = np.zeros(force_all.size, dtype=bool)
            # 先独立检验精确零阻抗边并合入显式零阻抗并查集，再筛选普通小阻抗候选边，防止后者抢占连通块误杀精确零阻边
            if np.any(force_all):
                f_idx = np.flatnonzero(force_all)
                acc_force = select_safe_zero_impedance_edges(
                    self.N,
                    controlled,
                    ex_a,
                    ex_b,
                    cand_a[f_idx],
                    cand_b[f_idx],
                    force_zero_mask=np.zeros(f_idx.size, dtype=bool),
                )
                if not np.all(acc_force):
                    raise ValueError(
                        "检测到精确零阻抗普通线路/单位变比变压器直接短接两个独立定压受控母线，拓扑过约束不可解"
                    )
                accepted[f_idx] = True
                ex_a = np.concatenate((ex_a, cand_a[f_idx])).astype(np.int32, copy=False)
                ex_b = np.concatenate((ex_b, cand_b[f_idx])).astype(np.int32, copy=False)
            non_force_idx = np.flatnonzero(~force_all)
            if non_force_idx.size:
                acc_nf = select_safe_zero_impedance_edges(
                    self.N,
                    controlled,
                    ex_a,
                    ex_b,
                    cand_a[non_force_idx],
                    cand_b[non_force_idx],
                    force_zero_mask=np.zeros(non_force_idx.size, dtype=bool),
                )
                accepted[non_force_idx] = acc_nf
            n_br_cand = int(br_cand_pos.size)
            if n_br_cand:
                br_as_zero[br_cand_pos[accepted[:n_br_cand]]] = True
            if tr_cand_pos.size:
                tr_as_zero[tr_cand_pos[accepted[n_br_cand:]]] = True

        if live_br_rows.size:
            if np.any(br_as_zero):
                self._small_z_branch_rows = live_br_rows[br_as_zero]
                self._small_z_branch_a = live_br_i[br_as_zero]
                self._small_z_branch_b = live_br_j[br_as_zero]
                # 保留小阻抗线路的对地充电电纳 b/2，确保无功与 KCL 严格守恒
                b_zero = branch[self._small_z_branch_rows, BRANCH_COLS["b"]]
                nz_b = np.abs(b_zero) > 1e-12
                if np.any(nz_b):
                    half_jb = 0.5j * b_zero[nz_b]
                    za = self._small_z_branch_a[nz_b]
                    zb = self._small_z_branch_b[nz_b]
                    row_parts.append(np.concatenate((za, zb)))
                    col_parts.append(np.concatenate((za, zb)))
                    data_parts.append(np.concatenate((half_jb, half_jb)))
            keep_br = ~br_as_zero
            self.ppc_branch_rows = live_br_rows[keep_br]
            self.branch_i = live_br_i[keep_br]
            self.branch_j = live_br_j[keep_br]
            if self.ppc_branch_rows.size:
                self.branch_yff, self.branch_yft, self.branch_ytf, self.branch_ytt = matpower_branch_stamp_vectorized(
                    branch[self.ppc_branch_rows, BRANCH_COLS["r"]],
                    branch[self.ppc_branch_rows, BRANCH_COLS["x"]],
                    branch[self.ppc_branch_rows, BRANCH_COLS["b"]],
                )
                row_parts.append(np.column_stack((self.branch_i, self.branch_i, self.branch_j, self.branch_j)).ravel())
                col_parts.append(np.column_stack((self.branch_i, self.branch_j, self.branch_i, self.branch_j)).ravel())
                data_parts.append(np.column_stack((self.branch_yff, self.branch_yft, self.branch_ytf, self.branch_ytt)).ravel())

        if live_tr_rows.size:
            if np.any(tr_as_zero):
                self._small_z_transformer_rows = live_tr_rows[tr_as_zero]
                self._small_z_transformer_a = live_tr_i[tr_as_zero]
                self._small_z_transformer_b = live_tr_j[tr_as_zero]
                # 保留单位变比零移相小阻抗变压器的励磁导纳 gt + j*bt
                y_sh_tr = (
                    transformer[self._small_z_transformer_rows, TRANSFORMER_COLS["gt"]]
                    + 1j * transformer[self._small_z_transformer_rows, TRANSFORMER_COLS["bt"]]
                )
                nz_sh = np.abs(y_sh_tr) > 1e-12
                if np.any(nz_sh):
                    za = self._small_z_transformer_a[nz_sh]
                    row_parts.append(za)
                    col_parts.append(za)
                    data_parts.append(y_sh_tr[nz_sh])
            keep_tr = ~tr_as_zero
            self.ppc_transformer_rows = live_tr_rows[keep_tr]
            self.transformer_i = live_tr_i[keep_tr]
            self.transformer_j = live_tr_j[keep_tr]
            if self.ppc_transformer_rows.size:
                (
                    self.transformer_yff,
                    self.transformer_yft,
                    self.transformer_ytf,
                    self.transformer_ytt,
                ) = matpower_transformer_stamp_vectorized(
                    transformer[self.ppc_transformer_rows, TRANSFORMER_COLS["r"]],
                    transformer[self.ppc_transformer_rows, TRANSFORMER_COLS["x"]],
                    transformer[self.ppc_transformer_rows, TRANSFORMER_COLS["gt"]],
                    transformer[self.ppc_transformer_rows, TRANSFORMER_COLS["bt"]],
                    transformer[self.ppc_transformer_rows, TRANSFORMER_COLS["tap"]],
                    transformer[self.ppc_transformer_rows, TRANSFORMER_COLS["shift"]],
                )
                row_parts.append(
                    np.column_stack((self.transformer_i, self.transformer_i, self.transformer_j, self.transformer_j)).ravel()
                )
                col_parts.append(
                    np.column_stack((self.transformer_i, self.transformer_j, self.transformer_i, self.transformer_j)).ravel()
                )
                data_parts.append(
                    np.column_stack((self.transformer_yff, self.transformer_yft, self.transformer_ytf, self.transformer_ytt)).ravel()
                )

        if three_winding_transformer.size:
            cols3 = THREE_WINDING_TRANSFORMER_COLS
            i_rows = self._ppc_node_rows(three_winding_transformer[:, cols3["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(three_winding_transformer[:, cols3["j_node"]], allow_missing=True)
            k_rows = self._ppc_node_rows(three_winding_transformer[:, cols3["k_node"]], allow_missing=True)
            n_r2p = self.row_to_pos.size
            in_bounds = (
                (i_rows >= 0) & (i_rows < n_r2p)
                & (j_rows >= 0) & (j_rows < n_r2p)
                & (k_rows >= 0) & (k_rows < n_r2p)
            )
            live = (three_winding_transformer[:, cols3["run_stat"]] == 1) & in_bounds
            if np.any(live):
                live[live] &= (
                    (self.row_to_pos[i_rows[live]] >= 0)
                    & (self.row_to_pos[j_rows[live]] >= 0)
                    & (self.row_to_pos[k_rows[live]] >= 0)
                )
            self.ppc_three_winding_transformer_rows = np.where(live)[0].astype(np.int32)
            rows3 = self.ppc_three_winding_transformer_rows
            self.three_winding_transformer_i = self.row_to_pos[i_rows[rows3]]
            self.three_winding_transformer_j = self.row_to_pos[j_rows[rows3]]
            self.three_winding_transformer_k = self.row_to_pos[k_rows[rows3]]
            table = three_winding_transformer[rows3]
            self.three_winding_transformer_y = three_winding_transformer_stamp_vectorized(
                table[:, cols3["i_r"]],
                table[:, cols3["i_x"]],
                table[:, cols3["j_r"]],
                table[:, cols3["j_x"]],
                table[:, cols3["k_r"]],
                table[:, cols3["k_x"]],
                table[:, cols3["gt"]],
                table[:, cols3["bt"]],
                table[:, cols3["i_tap"]],
                table[:, cols3["i_shift"]],
                table[:, cols3["j_tap"]],
                table[:, cols3["j_shift"]],
                table[:, cols3["k_tap"]],
                table[:, cols3["k_shift"]],
                zero_impedance_threshold=thr,
            )
            terminal_pos = np.column_stack(
                (
                    self.three_winding_transformer_i,
                    self.three_winding_transformer_j,
                    self.three_winding_transformer_k,
                )
            )
            row_parts.append(np.repeat(terminal_pos, 3, axis=1).ravel())
            col_parts.append(np.tile(terminal_pos, (1, 3)).ravel())
            data_parts.append(self.three_winding_transformer_y.reshape(-1))

        if shunt.size and self.ppc_shunt_rows.size:
            shunt_live = shunt[self.ppc_shunt_rows]
            control = shunt_live[:, SHUNT_COLS["control_type"]].astype(np.int32)
            g_vals = shunt_live[:, SHUNT_COLS["g_set"]]
            b_vals = shunt_live[:, SHUNT_COLS["b_set"]]
            is_admittance_ctrl = (control == SHUNT_B) | (control == SHUNT_Z)
            # SHUNT_Q / SHUNT_V 的无功已由 Q_spec 或定压控制体现，切勿在 g_set != 0 时将 b_set 再次并入导纳矩阵造成无功双算
            y_sh = np.where(is_admittance_ctrl, g_vals + 1j * b_vals, g_vals + 0j)
            mask = (is_admittance_ctrl | (g_vals != 0.0)) & (y_sh != 0.0)
            if np.any(mask):
                shunt_pos = self.ppc_shunt_pos[mask]
                row_parts.append(shunt_pos)
                col_parts.append(shunt_pos)
                data_parts.append(y_sh[mask])

        if row_parts:
            rows = np.concatenate(row_parts).astype(np.int32, copy=False)
            cols = np.concatenate(col_parts).astype(np.int32, copy=False)
            data = np.concatenate(data_parts).astype(np.complex128, copy=False)
        else:
            rows = cols = np.array([], dtype=np.int32)
            data = np.array([], dtype=np.complex128)
        self.Y = csr_matrix((data, (rows, cols)), shape=(self.N, self.N))
        self.Y.sum_duplicates()
        require_finite_lf_values("AC", P_spec=self.P_spec, Q_spec=self.Q_spec, Y=self.Y.data)

    def _prepare_ppc_zero_edges(self, zero_branch, switch, active_bus, breaker=None):
        idx_parts = []
        type_parts = []
        a_parts = []
        b_parts = []

        def collect_table(table, cols, type_code: int, require_closed: bool):
            if table is None or not table.size:
                return
            i_rows = self._ppc_node_rows(table[:, cols["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(table[:, cols["j_node"]], allow_missing=True)
            live = (table[:, cols["run_stat"]] == 1) & (i_rows >= 0) & (j_rows >= 0)
            if require_closed:
                live &= table[:, cols["closed_status"]] == 1
            if not np.any(live):
                return
            cand_rows = np.flatnonzero(live)
            ci = i_rows[cand_rows]
            cj = j_rows[cand_rows]
            act = active_bus[ci] & active_bus[cj]
            if not np.any(act):
                return
            cand_rows = cand_rows[act]
            a_arr = self.row_to_pos[ci[act]].astype(np.int32, copy=False)
            b_arr = self.row_to_pos[cj[act]].astype(np.int32, copy=False)
            keep = a_arr != b_arr
            if self.node_type.size and np.any(keep):
                both_slack = (
                    (self.node_type[a_arr] == AC_NODE_TYPE_SLACK)
                    & (self.node_type[b_arr] == AC_NODE_TYPE_SLACK)
                )
                if np.any(both_slack):
                    d_th = np.abs(
                        ((self.theta_spec[a_arr] - self.theta_spec[b_arr] + np.pi) % (2.0 * np.pi)) - np.pi
                    )
                    redundant = (
                        both_slack
                        & (np.abs(self.V_spec[a_arr] - self.V_spec[b_arr]) <= 1e-10)
                        & (d_th <= 1e-10)
                    )
                    keep &= ~redundant
            if np.any(keep):
                idx_parts.append(cand_rows[keep].astype(np.int32, copy=False))
                type_parts.append(np.full(int(np.count_nonzero(keep)), type_code, dtype=np.int32))
                a_parts.append(a_arr[keep])
                b_parts.append(b_arr[keep])

        collect_table(zero_branch, ZERO_BRANCH_COLS, 0, False)
        collect_table(breaker, SWITCH_COLS, 2, True)
        collect_table(switch, SWITCH_COLS, 1, True)
        # 纳入按零阻抗支路处理的小阻抗交流线路 (type_code=3) 与单位变比小阻抗变压器 (type_code=4)
        for rows_arr, a_arr, b_arr, type_code in (
            (self._small_z_branch_rows, self._small_z_branch_a, self._small_z_branch_b, 3),
            (self._small_z_transformer_rows, self._small_z_transformer_a, self._small_z_transformer_b, 4),
        ):
            if rows_arr.size:
                idx_parts.append(rows_arr.astype(np.int32, copy=False))
                type_parts.append(np.full(rows_arr.size, type_code, dtype=np.int32))
                a_parts.append(a_arr.astype(np.int32, copy=False))
                b_parts.append(b_arr.astype(np.int32, copy=False))

        if idx_parts:
            self._zero_edge_idx_arr = idx_parts[0] if len(idx_parts) == 1 else np.concatenate(idx_parts)
            self._zero_edge_type_arr = type_parts[0] if len(type_parts) == 1 else np.concatenate(type_parts)
            self._zero_edge_a_arr = a_parts[0] if len(a_parts) == 1 else np.concatenate(a_parts)
            self._zero_edge_b_arr = b_parts[0] if len(b_parts) == 1 else np.concatenate(b_parts)
            # 零阻抗网络跨节点定压/平衡机一致性与冗余过滤（含跨中间节点串接与 2π 相角模归一）
            if self._zero_edge_a_arr.size > 0 and self.node_type.size == self.N:
                dsu_p = list(range(self.N))
                comp_slack = [n_i if int(self.node_type[n_i]) == AC_NODE_TYPE_SLACK else -1 for n_i in range(self.N)]
                comp_vctrl = [n_i if int(self.node_type[n_i]) != AC_NODE_TYPE_PQ else -1 for n_i in range(self.N)]

                def _find_ac(u_i: int) -> int:
                    while dsu_p[u_i] != u_i:
                        dsu_p[u_i] = dsu_p[dsu_p[u_i]]
                        u_i = dsu_p[u_i]
                    return u_i

                keep_z_ac = np.ones(self._zero_edge_a_arr.size, dtype=bool)
                two_pi = 2.0 * np.pi
                for e_k in range(int(self._zero_edge_a_arr.size)):
                    ra = _find_ac(int(self._zero_edge_a_arr[e_k]))
                    rb = _find_ac(int(self._zero_edge_b_arr[e_k]))
                    if ra == rb:
                        continue
                    sa, sb = comp_slack[ra], comp_slack[rb]
                    va_n, vb_n = comp_vctrl[ra], comp_vctrl[rb]
                    if sa >= 0 and sb >= 0:
                        dv_s = abs(float(self.V_spec[sa]) - float(self.V_spec[sb]))
                        dth_s = abs(((float(self.theta_spec[sa]) - float(self.theta_spec[sb]) + np.pi) % two_pi) - np.pi)
                        if dv_s <= 1.0e-10 and dth_s <= 1.0e-10:
                            keep_z_ac[e_k] = False
                            continue
                        raise ValueError(
                            f"检测到零阻抗支路短接不同设定值的交流平衡机 (dV={dv_s:.3e}, dTheta={dth_s:.3e})，拓扑过约束不可解"
                        )
                    if va_n >= 0 and vb_n >= 0:
                        dv_c = abs(float(self.V_spec[va_n]) - float(self.V_spec[vb_n]))
                        if dv_c > 1.0e-10:
                            raise ValueError(
                                f"检测到零阻抗支路短接不同电压设定值的交流定压母线 (V={self.V_spec[va_n]:.6g} vs {self.V_spec[vb_n]:.6g})，拓扑过约束不可解"
                            )
                    dsu_p[rb] = ra
                    if sa < 0 and sb >= 0:
                        comp_slack[ra] = sb
                    if va_n < 0 and vb_n >= 0:
                        comp_vctrl[ra] = vb_n
                if not np.all(keep_z_ac):
                    self._zero_edge_idx_arr = self._zero_edge_idx_arr[keep_z_ac]
                    self._zero_edge_type_arr = self._zero_edge_type_arr[keep_z_ac]
                    self._zero_edge_a_arr = self._zero_edge_a_arr[keep_z_ac]
                    self._zero_edge_b_arr = self._zero_edge_b_arr[keep_z_ac]
        else:
            empty_i32 = np.empty(0, dtype=np.int32)
            self._zero_edge_idx_arr = empty_i32
            self._zero_edge_type_arr = empty_i32
            self._zero_edge_a_arr = empty_i32
            self._zero_edge_b_arr = empty_i32

        if self.keep_node_objects and self._zero_edge_idx_arr.size:
            self.zero_edges = list(
                zip(
                    self._zero_edge_idx_arr.tolist(),
                    self._zero_edge_type_arr.tolist(),
                    self._zero_edge_a_arr.tolist(),
                    self._zero_edge_b_arr.tolist(),
                )
            )
        else:
            self.zero_edges = []
        self._prepare_zero_branch_components()

    def _finalize_prepared_arrays(self, *, defer_full_pattern: bool = False):
        """Finalize variable/equation indices after node specs, Y and zero edges are ready."""
        self.theta_unknown = np.where(self.node_type != AC_NODE_TYPE_SLACK)[0].astype(np.int32)
        self.V_unknown = np.where(self.node_type == AC_NODE_TYPE_PQ)[0].astype(np.int32)
        self.n_theta = len(self.theta_unknown)
        self.n_V = len(self.V_unknown)
        self.theta_idx = np.full(self.N, -1, dtype=np.int32)
        self.V_idx = np.full(self.N, -1, dtype=np.int32)
        self.theta_idx[self.theta_unknown] = np.arange(self.n_theta, dtype=np.int32)
        self.V_idx[self.V_unknown] = np.arange(self.n_V, dtype=np.int32)
        self.base_phi_re = self.n_theta + self.n_V
        self.base_phi_im = self.base_phi_re + self.N_phi
        self.total_vars = self.base_phi_im + self.N_phi
        n_tree = int(getattr(self, "_zero_tree_a", np.empty(0, dtype=np.int32)).size)
        n_phi_fix = 2 * int(getattr(self, "_n_zero_comp", len(self.comp_nodes)))
        self.total_eq = self.n_theta + self.n_V + 2 * n_tree + n_phi_fix
        self.ac_core_vars = self.total_vars
        self.ac_core_eq = self.total_eq
        self.acac_start = self.ac_core_vars
        self.acac_eq_start = self.ac_core_eq
        self.x = np.zeros(self.total_vars, dtype=np.float64)
        self.x[self.n_theta:self.n_theta + self.n_V] = 1.0
        # 若零阻抗连通分量内含定压节点（PV/Slack），将设定电压/平衡机相角传播给同分量 PQ 节点作为初值，
        # 使第 0 步即满足零阻抗等电位约束，避免平直启动首步跳变。
        if self.N_phi > 0 and len(self.phi_node) > 0:
            phi_nodes = np.asarray(self.phi_node, dtype=np.int32)
            phi_comps = np.asarray(self.phi_comp, dtype=np.int32)
            n_comp = int(getattr(self, "_n_zero_comp", len(self.ref_phi_idx)))
            if n_comp > 0 and phi_nodes.size == phi_comps.size:
                comp_v = np.full(n_comp, np.nan, dtype=np.float64)
                comp_th = np.full(n_comp, np.nan, dtype=np.float64)
                ctrl_local = (self.node_type[phi_nodes] != AC_NODE_TYPE_PQ) & np.isfinite(self.V_spec[phi_nodes])
                if np.any(ctrl_local):
                    comp_v[phi_comps[ctrl_local]] = self.V_spec[phi_nodes[ctrl_local]]
                slack_local = self.node_type[phi_nodes] == AC_NODE_TYPE_SLACK
                if np.any(slack_local):
                    comp_th[phi_comps[slack_local]] = self.theta_spec[phi_nodes[slack_local]]
                target_v = comp_v[phi_comps]
                v_cols = self.V_idx[phi_nodes]
                upd_v = (v_cols >= 0) & np.isfinite(target_v)
                if np.any(upd_v):
                    self.x[self.n_theta + v_cols[upd_v]] = target_v[upd_v]
                target_th = comp_th[phi_comps]
                th_cols = self.theta_idx[phi_nodes]
                upd_th = (th_cols >= 0) & np.isfinite(target_th)
                if np.any(upd_th):
                    self.x[th_cols[upd_th]] = target_th[upd_th]
        self._state_theta = np.zeros(self.N, dtype=np.float64)
        self._state_voltage = np.ones(self.N, dtype=np.float64)
        self._state_cos = np.empty(self.N, dtype=np.float64)
        self._state_sin = np.empty(self.N, dtype=np.float64)
        self._state_vc = np.empty(self.N, dtype=np.complex128)
        self._state_u_conj = np.empty(self.N, dtype=np.complex128)
        self._empty_phi = np.array([], dtype=np.float64)
        self._load_p_work = np.zeros(self.N, dtype=np.float64)
        self._load_q_work = np.zeros(self.N, dtype=np.float64)
        self._load_dp_work = np.zeros(self.N, dtype=np.float64)
        self._load_dq_work = np.zeros(self.N, dtype=np.float64)
        self._load_vm_work = np.empty(self.load_pos.size, dtype=np.float64)
        self._load_value_work = np.empty(self.load_pos.size, dtype=np.float64)
        self._load_aux_work = np.empty(self.load_pos.size, dtype=np.float64)
        self._residual_work = np.zeros(self.total_eq, dtype=np.float64)
        # 残差里零阻抗树边直接使用向量化构造的 (a, b) 数组。
        self._zero_residual_a = getattr(self, "_zero_tree_a", np.empty(0, dtype=np.int32))
        self._zero_residual_b = getattr(self, "_zero_tree_b", np.empty(0, dtype=np.int32))
        self._ref_phi_idx_arr = (
            np.asarray(self.ref_phi_idx, dtype=np.int32)
            if len(self.ref_phi_idx)
            else np.empty(0, dtype=np.int32)
        )
        self._cache_static_numeric_arrays(defer_full_pattern=defer_full_pattern)
        if self.total_vars != self.total_eq:
            warnings.warn(f"变量数({self.total_vars})与方程数({self.total_eq})不匹配！")

    def _clear_acac_arrays(self):
        """Reset ACAC converter metadata and sparse-assembly plans."""
        self.acac_row_pos = np.array([], dtype=np.int32)
        self.acac_idx = np.array([], dtype=np.int32)
        self.acac_names = np.array([], dtype=object)
        self.acac_i_pos = np.array([], dtype=np.int32)
        self.acac_j_pos = np.array([], dtype=np.int32)
        self.acac_ctrl_code = np.array([], dtype=np.int8)
        self.acac_i_side_code = np.array([], dtype=np.int8)
        self.acac_j_side_code = np.array([], dtype=np.int8)
        self.acac_ph_i_mask = np.array([], dtype=bool)
        self.acac_ph_j_mask = np.array([], dtype=bool)
        self.acac_p_ctrl_mask = np.array([], dtype=bool)
        self.acac_i_theta_col = np.array([], dtype=np.int32)
        self.acac_j_theta_col = np.array([], dtype=np.int32)
        self.acac_ph_theta_ref = np.array([], dtype=np.float64)
        self.acac_r1 = np.array([], dtype=np.float64)
        self.acac_r2 = np.array([], dtype=np.float64)
        self.acac_p_set = np.array([], dtype=np.float64)
        self.acac_i_q_set = np.array([], dtype=np.float64)
        self.acac_j_q_set = np.array([], dtype=np.float64)
        self.acac_i_v_set = np.array([], dtype=np.float64)
        self.acac_j_v_set = np.array([], dtype=np.float64)
        self.acac_i_p_row = np.array([], dtype=np.int32)
        self.acac_i_q_row = np.array([], dtype=np.int32)
        self.acac_j_p_row = np.array([], dtype=np.int32)
        self.acac_j_q_row = np.array([], dtype=np.int32)
        self.acac_i_p_eq_mask = np.array([], dtype=bool)
        self.acac_i_q_eq_mask = np.array([], dtype=bool)
        self.acac_j_p_eq_mask = np.array([], dtype=bool)
        self.acac_j_q_eq_mask = np.array([], dtype=bool)
        self.acac_i_v_col = np.array([], dtype=np.int32)
        self.acac_j_v_col = np.array([], dtype=np.int32)
        self.acac_i_p_col = np.array([], dtype=np.int32)
        self.acac_i_q_col = np.array([], dtype=np.int32)
        self.acac_j_p_col = np.array([], dtype=np.int32)
        self.acac_j_q_col = np.array([], dtype=np.int32)
        self.acac_eq_loss = np.array([], dtype=np.int32)
        self.acac_eq_ctrl_1 = np.array([], dtype=np.int32)
        self.acac_eq_ctrl_2 = np.array([], dtype=np.int32)
        self.acac_eq_ctrl_3 = np.array([], dtype=np.int32)
        self.acac_loss_rows = np.array([], dtype=np.int32)
        self.acac_loss_cols = np.array([], dtype=np.int32)
        self.acac_q_i_mask = np.array([], dtype=bool)
        self.acac_v_i_mask = np.array([], dtype=bool)
        self.acac_q_j_mask = np.array([], dtype=bool)
        self.acac_v_j_mask = np.array([], dtype=bool)
        self.acac_i_v_avg_set = np.array([], dtype=np.float64)
        self.acac_i_v_rep_mask = np.array([], dtype=bool)
        self.acac_i_v_share_mask = np.array([], dtype=bool)
        self.acac_i_v_ref_idx = np.array([], dtype=np.int32)
        self.acac_j_v_avg_set = np.array([], dtype=np.float64)
        self.acac_j_v_rep_mask = np.array([], dtype=bool)
        self.acac_j_v_share_mask = np.array([], dtype=bool)
        self.acac_j_v_ref_idx = np.array([], dtype=np.int32)
        self.acac_ctrl_rows = np.array([], dtype=np.int32)
        self.acac_ctrl_cols = np.array([], dtype=np.int32)
        self.acac_ctrl_data = np.array([], dtype=np.float64)
        self.full_jac_acac_i_p_slice = slice(0, 0)
        self.full_jac_acac_i_q_slice = slice(0, 0)
        self.full_jac_acac_j_p_slice = slice(0, 0)
        self.full_jac_acac_j_q_slice = slice(0, 0)
        self.full_jac_acac_loss_slice = slice(0, 0)
        self.full_jac_acac_ctrl_slice = slice(0, 0)

    def _validate_acac_terminal_control(self, converter_idx, side, ac_pos, control_type):
        if control_type not in {"PV", "PH"}:
            return
        node_type = self.node_type[int(ac_pos)]
        if node_type == AC_NODE_TYPE_PQ:
            return
        raise ValueError(
            f"ACACConverter[{converter_idx}] 的 {side} 侧 {control_type} 控制与"
            f"拓扑后母线已有的 {ac_node_type_label(node_type)} 控制重复"
        )

    def _prepare_acac_converters(self, table):
        """Attach ACAC states and equations directly to the AC Newton block."""
        self.N_acac = 0
        self._clear_acac_arrays()
        if table is None or table.size == 0:
            return

        run_rows = np.flatnonzero(table[:, ACAC_COLS["run_stat"]].astype(np.int64, copy=False) == 1)
        if run_rows.size == 0:
            return
        cand = table[run_rows]
        i_rows = self._ppc_node_rows(cand[:, ACAC_COLS["i_node"]], allow_missing=True)
        j_rows = self._ppc_node_rows(cand[:, ACAC_COLS["j_node"]], allow_missing=True)
        valid_ij = (i_rows >= 0) & (j_rows >= 0)
        if not np.any(valid_ij):
            return
        run_rows = run_rows[valid_ij]
        cand = cand[valid_ij]
        i_sol = self.row_to_pos[i_rows[valid_ij]].astype(np.int32, copy=False)
        j_sol = self.row_to_pos[j_rows[valid_ij]].astype(np.int32, copy=False)
        valid_sol = (i_sol >= 0) & (j_sol >= 0)
        if not np.any(valid_sol):
            return
        run_rows = run_rows[valid_sol]
        cand = cand[valid_sol]
        i_sol = i_sol[valid_sol]
        j_sol = j_sol[valid_sol]

        same = i_sol == j_sol
        if np.any(same):
            bad_pos = int(np.flatnonzero(same)[0])
            idx = int(cand[bad_pos, ACAC_COLS["idx"]])
            raise ValueError(f"ACACConverter[{idx}] 两端不能连接同一个 AC 节点")

        i_code = cand[:, ACAC_COLS["i_control_type"]].astype(np.int32, copy=False)
        j_code = cand[:, ACAC_COLS["j_control_type"]].astype(np.int32, copy=False)
        pq_code = int(ACAC_SIDE_CONTROL_CODE["PQ"])
        pv_code = int(ACAC_SIDE_CONTROL_CODE["PV"])
        standard_codes = (
            ((i_code == pq_code) | (i_code == pv_code))
            & ((j_code == pq_code) | (j_code == pv_code))
        )
        if bool(np.all(standard_codes)):
            i_is_pv = i_code == pv_code
            j_is_pv = j_code == pv_code
            if np.any(i_is_pv):
                bad_i = i_is_pv & (self.node_type[i_sol] != AC_NODE_TYPE_PQ)
                if np.any(bad_i):
                    p = int(np.flatnonzero(bad_i)[0])
                    self._validate_acac_terminal_control(
                        int(cand[p, ACAC_COLS["idx"]]), "i", int(i_sol[p]), "PV"
                    )
            if np.any(j_is_pv):
                bad_j = j_is_pv & (self.node_type[j_sol] != AC_NODE_TYPE_PQ)
                if np.any(bad_j):
                    p = int(np.flatnonzero(bad_j)[0])
                    self._validate_acac_terminal_control(
                        int(cand[p, ACAC_COLS["idx"]]), "j", int(j_sol[p]), "PV"
                    )
            ctrl_arr = (i_is_pv.astype(np.int8) + 2 * j_is_pv.astype(np.int8)).astype(np.int8, copy=False)
            i_ctrl_codes_arr = i_code.astype(np.int8, copy=True)
            j_ctrl_codes_arr = j_code.astype(np.int8, copy=True)
        else:
            ph_code = int(ACAC_SIDE_CONTROL_CODE["PH"])
            none_code = int(ACAC_SIDE_CONTROL_CODE["NONE"])
            ctrl_list = []
            seen_ph_nodes = set()
            for p in range(run_rows.size):
                idx = int(cand[p, ACAC_COLS["idx"]])
                i_ctrl = ACAC_SIDE_CONTROL_LABEL.get(int(i_code[p]))
                j_ctrl = ACAC_SIDE_CONTROL_LABEL.get(int(j_code[p]))
                if i_ctrl is None or i_ctrl not in ACAC_SIDE_CONTROL_TYPES:
                    raise ValueError(f"未知 ACACConverter i_control_type 编码: {int(i_code[p])}")
                if j_ctrl is None or j_ctrl not in ACAC_SIDE_CONTROL_TYPES:
                    raise ValueError(f"未知 ACACConverter j_control_type 编码: {int(j_code[p])}")
                if (i_ctrl == "PH" and j_ctrl == "PH") or (i_ctrl == "NONE" and j_ctrl == "NONE"):
                    raise ValueError(f"不支持的 ACACConverter 控制组合: i={i_ctrl}, j={j_ctrl}")
                if (i_ctrl == "NONE" and j_ctrl != "PH") or (j_ctrl == "NONE" and i_ctrl != "PH"):
                    raise ValueError(f"不支持的 ACACConverter 控制组合: i={i_ctrl}, j={j_ctrl}")
                if i_ctrl == "PH":
                    if int(i_sol[p]) in seen_ph_nodes:
                        raise ValueError(f"ACACConverter[{idx}] i 侧 PH 构网控制与另一台 ACACConverter PH 端重复")
                    seen_ph_nodes.add(int(i_sol[p]))
                if j_ctrl == "PH":
                    if int(j_sol[p]) in seen_ph_nodes:
                        raise ValueError(f"ACACConverter[{idx}] j 侧 PH 构网控制与另一台 ACACConverter PH 端重复")
                    seen_ph_nodes.add(int(j_sol[p]))
                self._validate_acac_terminal_control(idx, "i", int(i_sol[p]), i_ctrl)
                self._validate_acac_terminal_control(idx, "j", int(j_sol[p]), j_ctrl)
                i_v = 1 if i_ctrl in ("PV", "PH") else 0
                j_v = 1 if j_ctrl in ("PV", "PH") else 0
                ctrl_list.append(i_v + 2 * j_v)
            ctrl_arr = np.asarray(ctrl_list, dtype=np.int8)
            i_ctrl_codes_arr = i_code.astype(np.int8, copy=True)
            j_ctrl_codes_arr = j_code.astype(np.int8, copy=True)
        self.acac_i_side_code = i_ctrl_codes_arr
        self.acac_j_side_code = j_ctrl_codes_arr

        self.N_acac = int(run_rows.size)
        self.acac_row_pos = run_rows.astype(np.int32, copy=False)
        active = cand
        self.acac_idx = active[:, ACAC_COLS["idx"]].astype(np.int32, copy=True)
        names = np.asarray(self.ppc.get("acac_name", ()), dtype=object)
        self.acac_names = (
            names[self.acac_row_pos].copy()
            if names.size == table.shape[0]
            else np.asarray([str(idx) for idx in self.acac_idx], dtype=object)
        )
        self.acac_i_pos = i_sol
        self.acac_j_pos = j_sol
        self.acac_ctrl_code = ctrl_arr
        self.acac_r1 = active[:, ACAC_COLS["r1"]].astype(np.float64, copy=True)
        self.acac_r2 = active[:, ACAC_COLS["r2"]].astype(np.float64, copy=True)
        self.acac_p_set = active[:, ACAC_COLS["p_set"]].astype(np.float64, copy=True)
        self.acac_i_q_set = active[:, ACAC_COLS["i_q_set"]].astype(np.float64, copy=True)
        self.acac_j_q_set = active[:, ACAC_COLS["j_q_set"]].astype(np.float64, copy=True)
        self.acac_i_v_set = active[:, ACAC_COLS["i_v_set"]].astype(np.float64, copy=True)
        self.acac_j_v_set = active[:, ACAC_COLS["j_v_set"]].astype(np.float64, copy=True)

        self.acac_i_p_row = self.p_row_by_node[self.acac_i_pos]
        self.acac_i_q_row = self.q_row_by_node[self.acac_i_pos]
        self.acac_j_p_row = self.p_row_by_node[self.acac_j_pos]
        self.acac_j_q_row = self.q_row_by_node[self.acac_j_pos]
        self.acac_i_p_eq_mask = self.acac_i_p_row >= 0
        self.acac_i_q_eq_mask = self.acac_i_q_row >= 0
        self.acac_j_p_eq_mask = self.acac_j_p_row >= 0
        self.acac_j_q_eq_mask = self.acac_j_q_row >= 0
        self.acac_i_v_col = self.v_col_by_node[self.acac_i_pos]
        self.acac_j_v_col = self.v_col_by_node[self.acac_j_pos]

        self.acac_start = self.ac_core_vars
        self.acac_eq_start = self.ac_core_eq
        idx = np.arange(self.N_acac, dtype=np.int32)
        self.acac_i_p_col = self.acac_start + 4 * idx
        self.acac_i_q_col = self.acac_i_p_col + 1
        self.acac_j_p_col = self.acac_i_p_col + 2
        self.acac_j_q_col = self.acac_i_p_col + 3
        self.acac_eq_loss = self.acac_eq_start + 4 * idx
        self.acac_eq_ctrl_1 = self.acac_eq_loss + 1
        self.acac_eq_ctrl_2 = self.acac_eq_loss + 2
        self.acac_eq_ctrl_3 = self.acac_eq_loss + 3
        self.total_vars = self.ac_core_vars + 4 * self.N_acac
        self.total_eq = self.ac_core_eq + 4 * self.N_acac
        self.x = np.concatenate((self.x, self._initial_acac_x()))
        self._residual_work = np.zeros(self.total_eq, dtype=np.float64)

        variable_i_v = self.acac_i_v_col >= 0
        variable_j_v = self.acac_j_v_col >= 0
        self.acac_loss_rows = np.concatenate(
            (
                self.acac_eq_loss,
                self.acac_eq_loss,
                self.acac_eq_loss,
                self.acac_eq_loss,
                self.acac_eq_loss[variable_i_v],
                self.acac_eq_loss[variable_j_v],
            )
        ).astype(np.int32, copy=False)
        self.acac_loss_cols = np.concatenate(
            (
                self.acac_i_p_col,
                self.acac_i_q_col,
                self.acac_j_p_col,
                self.acac_j_q_col,
                self.acac_i_v_col[variable_i_v],
                self.acac_j_v_col[variable_j_v],
            )
        ).astype(np.int32, copy=False)

        self.acac_q_i_mask = (self.acac_ctrl_code == 0) | (self.acac_ctrl_code == 2)
        self.acac_v_i_mask = ~self.acac_q_i_mask
        self.acac_q_j_mask = (self.acac_ctrl_code == 0) | (self.acac_ctrl_code == 1)
        self.acac_v_j_mask = ~self.acac_q_j_mask
        ph_code_ac = int(ACAC_SIDE_CONTROL_CODE["PH"])
        self.acac_ph_i_mask = self.acac_i_side_code == ph_code_ac
        self.acac_ph_j_mask = self.acac_j_side_code == ph_code_ac
        self.acac_p_ctrl_mask = (~self.acac_ph_i_mask) & (~self.acac_ph_j_mask)
        theta_col_by_pos = np.full(self.N, -1, dtype=np.int32)
        if self.theta_unknown.size:
            theta_col_by_pos[self.theta_unknown] = np.arange(self.n_theta, dtype=np.int32)
        self.acac_i_theta_col = theta_col_by_pos[self.acac_i_pos]
        self.acac_j_theta_col = theta_col_by_pos[self.acac_j_pos]
        self.acac_ph_theta_ref = np.zeros(self.N_acac, dtype=np.float64)
        if np.any(self.acac_ph_i_mask):
            self.acac_ph_theta_ref[self.acac_ph_i_mask] = self._solver_initial_angle[self.acac_i_pos[self.acac_ph_i_mask]]
        if np.any(self.acac_ph_j_mask):
            self.acac_ph_theta_ref[self.acac_ph_j_mask] = self._solver_initial_angle[self.acac_j_pos[self.acac_ph_j_mask]]
        (
            self.acac_i_v_avg_set,
            self.acac_i_v_rep_mask,
            self.acac_i_v_share_mask,
            self.acac_i_v_ref_idx,
        ) = _build_group_share_metadata(self.acac_i_pos, self.acac_i_v_set, self.acac_v_i_mask)
        (
            self.acac_j_v_avg_set,
            self.acac_j_v_rep_mask,
            self.acac_j_v_share_mask,
            self.acac_j_v_ref_idx,
        ) = _build_group_share_metadata(self.acac_j_pos, self.acac_j_v_set, self.acac_v_j_mask)
        # 校验 ACAC 跨侧（一台 i 侧与另一台 j 侧）定压控同一母线冲突，防止雅可比写入两行相同定压约束必奇异
        if np.any(self.acac_v_i_mask) and np.any(self.acac_v_j_mask):
            cross_v_buses = np.intersect1d(
                self.acac_i_pos[self.acac_v_i_mask],
                self.acac_j_pos[self.acac_v_j_mask],
            )
            if cross_v_buses.size:
                raise ValueError(
                    f"ACACConverter 跨侧（i 侧与 j 侧）对同一母线 pos={int(cross_v_buses[0])} 施加重复定压控制"
                )
        # 校验同母线重复 PH 相角约束（同侧多台或跨侧多台对同一母线施加 PH 控制均构造严格奇异雅可比）
        ph_buses_list = []
        if np.any(self.acac_ph_i_mask):
            ph_buses_list.append(self.acac_i_pos[self.acac_ph_i_mask])
        if np.any(self.acac_ph_j_mask):
            ph_buses_list.append(self.acac_j_pos[self.acac_ph_j_mask])
        if ph_buses_list:
            all_ph_buses = np.concatenate(ph_buses_list)
            uniq_ph, cnt_ph = np.unique(all_ph_buses, return_counts=True)
            dup_ph = uniq_ph[cnt_ph > 1]
            if dup_ph.size:
                raise ValueError(
                    f"ACACConverter 对同一母线 pos={int(dup_ph[0])} 施加重复 PH 相角控制"
                )
        self._build_acac_control_jacobian_plan()
        self._cache_full_jacobian_pattern()

    def _initial_acac_x(self):
        x = np.zeros(self.N_acac * 4, dtype=np.float64)
        x[0::4] = self.acac_p_set
        x[1::4] = self.acac_i_q_set
        x[2::4] = -self.acac_p_set
        x[3::4] = self.acac_j_q_set
        return x

    def _build_acac_control_jacobian_plan(self):
        ctrl_rows = []
        ctrl_cols = []
        ctrl_data = []
        if np.any(self.acac_p_ctrl_mask):
            sel_p = np.flatnonzero(self.acac_p_ctrl_mask).astype(np.int32, copy=False)
            ctrl_rows.append(self.acac_eq_ctrl_1[sel_p])
            ctrl_cols.append(self.acac_i_p_col[sel_p])
            ctrl_data.append(np.ones(sel_p.size, dtype=np.float64))
        if np.any(self.acac_ph_i_mask):
            sel_phi = np.flatnonzero(self.acac_ph_i_mask).astype(np.int32, copy=False)
            ctrl_rows.append(self.acac_eq_ctrl_1[sel_phi])
            ctrl_cols.append(self.acac_i_theta_col[sel_phi])
            ctrl_data.append(np.ones(sel_phi.size, dtype=np.float64))
        if np.any(self.acac_ph_j_mask):
            sel_phj = np.flatnonzero(self.acac_ph_j_mask).astype(np.int32, copy=False)
            ctrl_rows.append(self.acac_eq_ctrl_1[sel_phj])
            ctrl_cols.append(self.acac_j_theta_col[sel_phj])
            ctrl_data.append(np.ones(sel_phj.size, dtype=np.float64))
        for q_mask, rep_mask, share_mask, ref_idx, eq_rows, q_cols, v_cols in (
            (
                self.acac_q_i_mask,
                self.acac_i_v_rep_mask,
                self.acac_i_v_share_mask,
                self.acac_i_v_ref_idx,
                self.acac_eq_ctrl_2,
                self.acac_i_q_col,
                self.acac_i_v_col,
            ),
            (
                self.acac_q_j_mask,
                self.acac_j_v_rep_mask,
                self.acac_j_v_share_mask,
                self.acac_j_v_ref_idx,
                self.acac_eq_ctrl_3,
                self.acac_j_q_col,
                self.acac_j_v_col,
            ),
        ):
            if np.any(q_mask):
                selected = np.flatnonzero(q_mask).astype(np.int32, copy=False)
                ctrl_rows.append(eq_rows[selected])
                ctrl_cols.append(q_cols[selected])
                ctrl_data.append(np.ones(selected.size, dtype=np.float64))
            if np.any(rep_mask):
                selected = np.flatnonzero(rep_mask).astype(np.int32, copy=False)
                ctrl_rows.append(eq_rows[selected])
                ctrl_cols.append(v_cols[selected])
                ctrl_data.append(np.ones(selected.size, dtype=np.float64))
            if np.any(share_mask):
                selected = np.flatnonzero(share_mask).astype(np.int32, copy=False)
                ref = ref_idx[selected]
                rows = np.repeat(eq_rows[selected], 2)
                cols = np.empty(2 * selected.size, dtype=np.int32)
                data = np.empty(2 * selected.size, dtype=np.float64)
                cols[0::2] = q_cols[selected]
                cols[1::2] = q_cols[ref]
                data[0::2] = 1.0
                data[1::2] = -1.0
                ctrl_rows.append(rows)
                ctrl_cols.append(cols)
                ctrl_data.append(data)
        self.acac_ctrl_rows = np.concatenate(ctrl_rows).astype(np.int32, copy=False)
        self.acac_ctrl_cols = np.concatenate(ctrl_cols).astype(np.int32, copy=False)
        self.acac_ctrl_data = np.concatenate(ctrl_data).astype(np.float64, copy=False)

    def _cache_static_numeric_arrays(self, *, defer_full_pattern: bool = False):
        """Cache numeric arrays used by Newton iterations without object-model access."""
        self._cache_node_type_masks()
        # 预填已知节点的相角和电压幅值设定，迭代时无需重复清零与回填
        self._state_theta.fill(0.0)
        self._state_voltage.fill(1.0)
        if np.any(self._slack_mask):
            self._state_theta[self._slack_mask] = self.theta_spec[self._slack_mask]
        if np.any(self._fixed_voltage_mask):
            self._state_voltage[self._fixed_voltage_mask] = self.V_spec[self._fixed_voltage_mask]
        if len(self.load_info):
            load_data = np.asarray(self.load_info, dtype=np.float64)
            self.load_pos = load_data[:, 0].astype(np.int32)
            self.load_pv0 = load_data[:, 1]
            self.load_pv1 = load_data[:, 2]
            self.load_pv2 = load_data[:, 3]
            self.load_qv0 = load_data[:, 4]
            self.load_qv1 = load_data[:, 5]
            self.load_qv2 = load_data[:, 6]
        else:
            self.load_pos = np.array([], dtype=np.int32)
            self.load_pv0 = self.load_pv1 = self.load_pv2 = np.array([], dtype=np.float64)
            self.load_qv0 = self.load_qv1 = self.load_qv2 = np.array([], dtype=np.float64)
        self._has_voltage_dependent_load = bool(
            self.load_pos.size
            and (
                np.any(self.load_pv1 != 0.0)
                or np.any(self.load_pv2 != 0.0)
                or np.any(self.load_qv1 != 0.0)
                or np.any(self.load_qv2 != 0.0)
            )
        )
        if not self._has_voltage_dependent_load:
            if self.load_pos.size:
                self._const_p_load = np.bincount(self.load_pos, weights=self.load_pv0, minlength=self.N)
                self._const_q_load = np.bincount(self.load_pos, weights=self.load_qv0, minlength=self.N)
                require_finite_lf_values("AC", P_load=self._const_p_load, Q_load=self._const_q_load)
            else:
                self._const_p_load = np.zeros(self.N, dtype=np.float64)
                self._const_q_load = np.zeros(self.N, dtype=np.float64)
        else:
            self._const_p_load = np.array([], dtype=np.float64)
            self._const_q_load = np.array([], dtype=np.float64)
        self._load_vm_work = np.empty(self.load_pos.size, dtype=np.float64)
        self._load_value_work = np.empty(self.load_pos.size, dtype=np.float64)
        self._load_aux_work = np.empty(self.load_pos.size, dtype=np.float64)
        if self.N_phi > 0 and len(self.zero_branch_info) > 0:
            self.zero_idx = self.zero_branch_info[:, 0].astype(np.int32)
            self.zero_type = self.zero_branch_info[:, 1].astype(np.int32)
            self.zero_a = self.zero_branch_info[:, 2].astype(np.int32)
            self.zero_b = self.zero_branch_info[:, 3].astype(np.int32)
            self.zero_phi_a = self.zero_branch_info[:, 4].astype(np.int32)
            self.zero_phi_b = self.zero_branch_info[:, 5].astype(np.int32)
        else:
            self.zero_idx = self.zero_type = self.zero_a = self.zero_b = np.array([], dtype=np.int32)
            self.zero_phi_a = self.zero_phi_b = np.array([], dtype=np.int32)
        self.pq_theta_rows = self.theta_idx[self.V_unknown].astype(np.int32, copy=True)
        self.pq_v_cols = np.arange(self.V_unknown.size, dtype=np.int32)
        self.theta_col_by_node = np.full(self.N, -1, dtype=np.int32)
        self.v_col_by_node = np.full(self.N, -1, dtype=np.int32)
        self.p_row_by_node = np.full(self.N, -1, dtype=np.int32)
        self.q_row_by_node = np.full(self.N, -1, dtype=np.int32)
        self.theta_col_by_node[self.theta_unknown] = np.arange(self.n_theta, dtype=np.int32)
        self.p_row_by_node[self.theta_unknown] = self.theta_col_by_node[self.theta_unknown]
        self.v_col_by_node[self.V_unknown] = self.n_theta + np.arange(self.n_V, dtype=np.int32)
        self.q_row_by_node[self.V_unknown] = self.n_theta + np.arange(self.n_V, dtype=np.int32)
        y_csr = self.Y.tocsr()
        self.Y_jac_rows = np.repeat(np.arange(self.N, dtype=np.int32), np.diff(y_csr.indptr))
        self.Y_jac_cols = y_csr.indices.astype(np.int32, copy=True)
        self.Y_jac_data = y_csr.data.astype(np.complex128, copy=True)
        self.Y_jac_conj = np.conj(self.Y_jac_data)
        self.Y_jac_g = self.Y_jac_data.real
        self.Y_jac_b = self.Y_jac_data.imag
        self.Y_jac_diag = y_csr.diagonal().astype(np.complex128, copy=False)
        self.Y_jac_diag_idx = np.flatnonzero(self.Y_jac_rows == self.Y_jac_cols)
        self.Y_jac_diag_nodes = self.Y_jac_rows[self.Y_jac_diag_idx]
        self.Y_jac_diag_g = self.Y_jac_diag[self.Y_jac_diag_nodes].real
        self.Y_jac_diag_b = self.Y_jac_diag[self.Y_jac_diag_nodes].imag
        self._cache_standard_jacobian_pattern(build_csc=not defer_full_pattern)
        self._cache_zero_jacobian_pattern()
        if defer_full_pattern:
            self._full_jac_raw_rows = np.array([], dtype=np.int32)
            self._full_jac_raw_cols = np.array([], dtype=np.int32)
            self.full_jac_raw_data = np.array([], dtype=np.float64)
            self.full_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
            self.full_jac_csc_indices = np.array([], dtype=np.int32)
            self.full_jac_csc_indptr = np.zeros(self.total_vars + 1, dtype=np.int32)
            self.full_jac_csc_data = np.array([], dtype=np.float64)
            self._full_jac_csc_matrix = None
            self.full_jac_csc_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csc_pos, 0)
            self.full_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
            self.full_jac_csr_indices = np.array([], dtype=np.int32)
            self.full_jac_csr_indptr = np.zeros(self.total_eq + 1, dtype=np.int32)
            self.full_jac_csr_data = np.array([], dtype=np.float64)
            self.full_jac_csr_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csr_pos, 0)
        else:
            self._cache_full_jacobian_pattern()
        self.Y_diag = np.array([], dtype=np.complex128)
        self.Y_offdiag_indices = []
        self.Y_offdiag_data = []

    def _cache_standard_jacobian_pattern(self, *, build_csc: bool = True):
        """Cache fixed COO coordinates for the standard P/Q Jacobian."""
        self.standard_jac_rows = np.array([], dtype=np.int32)
        self.standard_jac_cols = np.array([], dtype=np.int32)
        self.standard_jac_data = np.array([], dtype=np.float64)
        self.std_jac_p_theta_idx = self.std_jac_p_vm_idx = np.array([], dtype=np.intp)
        self.std_jac_q_theta_idx = self.std_jac_q_vm_idx = np.array([], dtype=np.intp)
        self.std_jac_p_theta_slice = self.std_jac_p_vm_slice = slice(0, 0)
        self.std_jac_q_theta_slice = self.std_jac_q_vm_slice = slice(0, 0)
        self.std_jac_load_p_slice = self.std_jac_load_q_slice = slice(0, 0)
        self.standard_jac_csr_indices = np.array([], dtype=np.int32)
        self.standard_jac_csr_indptr = np.array([], dtype=np.int32)
        self.standard_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
        self.standard_jac_csr_data = np.array([], dtype=np.float64)
        self.standard_jac_csr_sum_plan = build_raw_sum_plan(self.standard_jac_raw_to_csr_pos, 0)
        self.standard_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
        self.standard_jac_csc_indices = np.array([], dtype=np.int32)
        self.standard_jac_csc_indptr = np.array([], dtype=np.int32)
        self.standard_jac_csc_data = np.array([], dtype=np.float64)
        self._standard_jac_csc_matrix = None
        self.standard_jac_csc_sum_plan = build_raw_sum_plan(self.standard_jac_raw_to_csc_pos, 0)
        self.std_jac_load_nodes = np.array([], dtype=np.int32)
        self.std_jac_load_extra_nodes = np.array([], dtype=np.int32)
        self.std_jac_load_p_pos = np.array([], dtype=np.intp)
        self.std_jac_load_q_pos = np.array([], dtype=np.intp)

        if not self.Y_jac_rows.size:
            return

        p_rows = self.p_row_by_node[self.Y_jac_rows]
        q_rows = self.q_row_by_node[self.Y_jac_rows]
        theta_cols = self.theta_col_by_node[self.Y_jac_cols]
        v_cols = self.v_col_by_node[self.Y_jac_cols]

        self.std_jac_p_theta_idx = np.flatnonzero((p_rows >= 0) & (theta_cols >= 0))
        self.std_jac_p_vm_idx = np.flatnonzero((p_rows >= 0) & (v_cols >= 0))
        self.std_jac_q_theta_idx = np.flatnonzero((q_rows >= 0) & (theta_cols >= 0))
        self.std_jac_q_vm_idx = np.flatnonzero((q_rows >= 0) & (v_cols >= 0))

        rows_parts = [
            p_rows[self.std_jac_p_theta_idx],
            p_rows[self.std_jac_p_vm_idx],
            q_rows[self.std_jac_q_theta_idx],
            q_rows[self.std_jac_q_vm_idx],
        ]
        cols_parts = [
            theta_cols[self.std_jac_p_theta_idx],
            v_cols[self.std_jac_p_vm_idx],
            theta_cols[self.std_jac_q_theta_idx],
            v_cols[self.std_jac_q_vm_idx],
        ]
        cursor = 0
        self.std_jac_p_theta_slice = slice(cursor, cursor + self.std_jac_p_theta_idx.size)
        cursor = self.std_jac_p_theta_slice.stop
        self.std_jac_p_vm_slice = slice(cursor, cursor + self.std_jac_p_vm_idx.size)
        cursor = self.std_jac_p_vm_slice.stop
        self.std_jac_q_theta_slice = slice(cursor, cursor + self.std_jac_q_theta_idx.size)
        cursor = self.std_jac_q_theta_slice.stop
        self.std_jac_q_vm_slice = slice(cursor, cursor + self.std_jac_q_vm_idx.size)
        cursor = self.std_jac_q_vm_slice.stop

        if self.V_unknown.size:
            diag_idx_by_node = np.full(self.N, -1, dtype=np.intp)
            diag_idx_by_node[self.Y_jac_diag_nodes] = self.Y_jac_diag_idx
            load_diag_idx = diag_idx_by_node[self.V_unknown]
            yidx_to_p_vm_pos = np.full(self.Y_jac_rows.size, -1, dtype=np.intp)
            yidx_to_q_vm_pos = np.full(self.Y_jac_rows.size, -1, dtype=np.intp)
            yidx_to_p_vm_pos[self.std_jac_p_vm_idx] = np.arange(self.std_jac_p_vm_idx.size, dtype=np.intp)
            yidx_to_q_vm_pos[self.std_jac_q_vm_idx] = np.arange(self.std_jac_q_vm_idx.size, dtype=np.intp)
            p_local_pos = np.where(load_diag_idx >= 0, yidx_to_p_vm_pos[load_diag_idx], -1)
            q_local_pos = np.where(load_diag_idx >= 0, yidx_to_q_vm_pos[load_diag_idx], -1)
            direct_mask = (p_local_pos >= 0) & (q_local_pos >= 0)
            self.std_jac_load_nodes = self.V_unknown[direct_mask]
            self.std_jac_load_p_pos = self.std_jac_p_vm_slice.start + p_local_pos[direct_mask]
            self.std_jac_load_q_pos = self.std_jac_q_vm_slice.start + q_local_pos[direct_mask]

            self.std_jac_load_extra_nodes = self.V_unknown[~direct_mask]
            if self.std_jac_load_extra_nodes.size:
                v_load_cols = self.v_col_by_node[self.std_jac_load_extra_nodes]
                rows_parts.extend((self.p_row_by_node[self.std_jac_load_extra_nodes], self.q_row_by_node[self.std_jac_load_extra_nodes]))
                cols_parts.extend((v_load_cols, v_load_cols))
                self.std_jac_load_p_slice = slice(cursor, cursor + self.std_jac_load_extra_nodes.size)
                cursor = self.std_jac_load_p_slice.stop
                self.std_jac_load_q_slice = slice(cursor, cursor + self.std_jac_load_extra_nodes.size)
                cursor = self.std_jac_load_q_slice.stop

        self.standard_jac_rows = np.concatenate(rows_parts).astype(np.int32, copy=False)
        self.standard_jac_cols = np.concatenate(cols_parts).astype(np.int32, copy=False)
        self.standard_jac_data = np.empty(cursor, dtype=np.float64)
        if self.std_jac_load_p_slice.stop > self.std_jac_load_p_slice.start:
            self.standard_jac_data[self.std_jac_load_p_slice] = 0.0
            self.standard_jac_data[self.std_jac_load_q_slice] = 0.0
        if cursor:
            n_dim = self.n_theta + self.n_V
            cache_standard_csc = (
                build_csc
                and self.N_phi == 0
                and self.N_acac == 0
                and not self._defer_csc_pattern
            )
            # CSR 模式统一懒构建；混合耦合模式下 CSC 模式亦按需懒构建
            if cache_standard_csc:
                (
                    self.standard_jac_csc_indices,
                    self.standard_jac_csc_indptr,
                    self.standard_jac_raw_to_csc_pos,
                ) = build_compressed_pattern_from_raw_coords(self.standard_jac_cols, self.standard_jac_rows, n_dim)
                self.standard_jac_csc_data = np.empty(self.standard_jac_csc_indices.size, dtype=np.float64)
                self.standard_jac_csc_sum_plan = build_raw_sum_plan(
                    self.standard_jac_raw_to_csc_pos,
                    self.standard_jac_csc_data.size,
                )
            y_nnz = self.Y_jac_rows.size
            self._jac_w_work = np.empty(y_nnz, dtype=np.complex128)
            self._jac_tmp = np.empty(y_nnz, dtype=np.float64)

    def _ensure_standard_csc_pattern(self):
        """按需懒构建标准 P/Q 雅可比的 CSC 压缩模式并缓存。"""
        if self.standard_jac_raw_to_csc_pos.size or not self.standard_jac_rows.size:
            return
        n_dim = self.n_theta + self.n_V
        (
            self.standard_jac_csc_indices,
            self.standard_jac_csc_indptr,
            self.standard_jac_raw_to_csc_pos,
        ) = build_compressed_pattern_from_raw_coords(self.standard_jac_cols, self.standard_jac_rows, n_dim)
        self.standard_jac_csc_data = np.empty(self.standard_jac_csc_indices.size, dtype=np.float64)
        self.standard_jac_csc_sum_plan = build_raw_sum_plan(
            self.standard_jac_raw_to_csc_pos,
            self.standard_jac_csc_data.size,
        )

    def _ensure_standard_csr_pattern(self):
        """按需懒构建标准 P/Q 雅可比的 CSR 压缩模式并缓存。"""
        if self.standard_jac_raw_to_csr_pos.size or not self.standard_jac_rows.size:
            return
        n_dim = self.n_theta + self.n_V
        (
            self.standard_jac_csr_indices,
            self.standard_jac_csr_indptr,
            self.standard_jac_raw_to_csr_pos,
        ) = build_compressed_pattern_from_raw_coords(self.standard_jac_rows, self.standard_jac_cols, n_dim)
        self.standard_jac_csr_data = np.empty(self.standard_jac_csr_indices.size, dtype=np.float64)
        self.standard_jac_csr_sum_plan = build_raw_sum_plan(
            self.standard_jac_raw_to_csr_pos,
            self.standard_jac_csr_data.size,
        )

    @staticmethod
    def _group_indices_by_kind(kind, source_index, n_kind):
        """Group data positions and source indices once, avoiding per-iteration masks."""
        empty_groups = tuple(np.array([], dtype=np.intp) for _ in range(n_kind))
        if kind.size == 0:
            return empty_groups, empty_groups
        pos_groups = []
        index_groups = []
        for code in range(n_kind):
            pos = np.flatnonzero(kind == code).astype(np.intp, copy=False)
            pos_groups.append(pos)
            if pos.size:
                index_groups.append(source_index[pos].astype(np.intp, copy=False))
            else:
                index_groups.append(np.array([], dtype=np.intp))
        return tuple(pos_groups), tuple(index_groups)

    def _cache_zero_jacobian_runtime_arrays(self):
        """Cache runtime grouping and work arrays for zero-impedance Jacobian refresh."""
        self.zero_top_left_pos_by_kind, self.zero_top_left_edge_by_kind = self._group_indices_by_kind(
            self.zero_top_left_kind,
            self.zero_top_left_edge,
            8,
        )
        self.zero_top_right_pos_by_kind, self.zero_top_right_edge_by_kind = self._group_indices_by_kind(
            self.zero_top_right_kind,
            self.zero_top_right_edge,
            16,
        )
        self.zero_bottom_left_pos_by_kind, self.zero_bottom_left_node_by_kind = self._group_indices_by_kind(
            self.zero_bottom_left_kind,
            self.zero_bottom_left_node,
            8,
        )

        n_edge = int(self.zero_a.size)
        if n_edge == 0:
            self._zero_I_re = np.array([], dtype=np.float64)
            self._zero_I_im = np.array([], dtype=np.float64)
            self._zero_Va = np.array([], dtype=np.float64)
            self._zero_Vb = np.array([], dtype=np.float64)
            self._zero_cos_a = np.array([], dtype=np.float64)
            self._zero_sin_a = np.array([], dtype=np.float64)
            self._zero_cos_b = np.array([], dtype=np.float64)
            self._zero_sin_b = np.array([], dtype=np.float64)
            self._zero_a_pv = np.array([], dtype=np.float64)
            self._zero_a_pt = np.array([], dtype=np.float64)
            self._zero_b_pv = np.array([], dtype=np.float64)
            self._zero_b_pt = np.array([], dtype=np.float64)
            self._zero_va_cos = np.array([], dtype=np.float64)
            self._zero_va_sin = np.array([], dtype=np.float64)
            self._zero_vb_cos = np.array([], dtype=np.float64)
            self._zero_vb_sin = np.array([], dtype=np.float64)
            self._zero_tmp = np.array([], dtype=np.float64)
            return

        self._zero_I_re = np.empty(n_edge, dtype=np.float64)
        self._zero_I_im = np.empty(n_edge, dtype=np.float64)
        self._zero_Va = np.empty(n_edge, dtype=np.float64)
        self._zero_Vb = np.empty(n_edge, dtype=np.float64)
        self._zero_cos_a = np.empty(n_edge, dtype=np.float64)
        self._zero_sin_a = np.empty(n_edge, dtype=np.float64)
        self._zero_cos_b = np.empty(n_edge, dtype=np.float64)
        self._zero_sin_b = np.empty(n_edge, dtype=np.float64)
        self._zero_a_pv = np.empty(n_edge, dtype=np.float64)
        self._zero_a_pt = np.empty(n_edge, dtype=np.float64)
        self._zero_b_pv = np.empty(n_edge, dtype=np.float64)
        self._zero_b_pt = np.empty(n_edge, dtype=np.float64)
        self._zero_va_cos = np.empty(n_edge, dtype=np.float64)
        self._zero_va_sin = np.empty(n_edge, dtype=np.float64)
        self._zero_vb_cos = np.empty(n_edge, dtype=np.float64)
        self._zero_vb_sin = np.empty(n_edge, dtype=np.float64)
        self._zero_tmp = np.empty(n_edge, dtype=np.float64)

    def _cache_zero_jacobian_pattern(self):
        """Cache fixed zero-impedance Jacobian coordinates for Newton iterations."""
        self.zero_top_left_rows = np.array([], dtype=np.int32)
        self.zero_top_left_cols = np.array([], dtype=np.int32)
        self.zero_top_left_edge = np.array([], dtype=np.intp)
        self.zero_top_left_kind = np.array([], dtype=np.int8)
        self.zero_top_left_data = np.array([], dtype=np.float64)
        self.zero_top_right_rows = np.array([], dtype=np.int32)
        self.zero_top_right_cols = np.array([], dtype=np.int32)
        self.zero_top_right_edge = np.array([], dtype=np.intp)
        self.zero_top_right_kind = np.array([], dtype=np.int8)
        self.zero_top_right_data = np.array([], dtype=np.float64)
        self.zero_bottom_left_rows = np.array([], dtype=np.int32)
        self.zero_bottom_left_cols = np.array([], dtype=np.int32)
        self.zero_bottom_left_node = np.array([], dtype=np.int32)
        self.zero_bottom_left_kind = np.array([], dtype=np.int8)
        self.zero_bottom_left_data = np.array([], dtype=np.float64)
        self.zero_bottom_right_rows = np.array([], dtype=np.int32)
        self.zero_bottom_right_cols = np.array([], dtype=np.int32)
        self.zero_bottom_right_data = np.array([], dtype=np.float64)
        self._cache_zero_jacobian_runtime_arrays()

        if self.N_phi <= 0:
            return

        # Each edge contributes the same small stencil, filtered by terminal
        # bus type. Flatten in edge-major order to preserve the original raw
        # entry order (and therefore duplicate summation/rounding).
        a, b = self.zero_a, self.zero_b
        ta, tb = self.theta_idx[a], self.theta_idx[b]
        va, vb = self.n_theta + self.V_idx[a], self.n_theta + self.V_idx[b]
        ap, bp = self.node_type[a] != AC_NODE_TYPE_SLACK, self.node_type[b] != AC_NODE_TYPE_SLACK
        aq, bq = self.node_type[a] == AC_NODE_TYPE_PQ, self.node_type[b] == AC_NODE_TYPE_PQ

        mask = np.column_stack((ap, aq, aq, aq, bp, bq, bq, bq))
        edge, kind = np.nonzero(mask)
        self.zero_top_left_rows = np.column_stack((ta, ta, va, va, tb, tb, vb, vb))[mask].astype(np.int32)
        self.zero_top_left_cols = np.column_stack((ta, va, ta, va, tb, vb, tb, vb))[mask].astype(np.int32)
        self.zero_top_left_edge = edge
        self.zero_top_left_kind = kind.astype(np.int8)
        self.zero_top_left_data = np.empty(edge.size, dtype=np.float64)

        mask = np.column_stack((ap, aq, bp, bq))
        edge, group = np.nonzero(mask)
        phi_cols = np.column_stack((
            self.zero_phi_a, self.N_phi + self.zero_phi_a,
            self.zero_phi_b, self.N_phi + self.zero_phi_b,
        ))
        self.zero_top_right_rows = np.repeat(np.column_stack((ta, va, tb, vb))[mask], 4).astype(np.int32)
        self.zero_top_right_cols = phi_cols[edge].reshape(-1).astype(np.int32)
        self.zero_top_right_edge = np.repeat(edge, 4)
        self.zero_top_right_kind = (group[:, None] * 4 + np.arange(4)).reshape(-1).astype(np.int8)
        self.zero_top_right_data = np.empty(self.zero_top_right_rows.size, dtype=np.float64)

        # 直接使用向量化构造的生成树端点数组
        a = getattr(self, "_zero_tree_a", np.empty(0, dtype=np.int32))
        b = getattr(self, "_zero_tree_b", np.empty(0, dtype=np.int32))
        ta, tb = self.theta_idx[a], self.theta_idx[b]
        va, vb = self.n_theta + self.V_idx[a], self.n_theta + self.V_idx[b]
        mask4 = np.column_stack((
            self.node_type[a] != AC_NODE_TYPE_SLACK, self.node_type[a] == AC_NODE_TYPE_PQ,
            self.node_type[b] != AC_NODE_TYPE_SLACK, self.node_type[b] == AC_NODE_TYPE_PQ,
        ))
        mask = np.tile(mask4, (1, 2))
        edge, kind = np.nonzero(mask)
        self.zero_bottom_left_rows = (edge * 2 + kind // 4).astype(np.int32)
        self.zero_bottom_left_cols = np.tile(np.column_stack((ta, va, tb, vb)), (1, 2))[mask].astype(np.int32)
        self.zero_bottom_left_node = np.tile(np.column_stack((a, a, b, b)), (1, 2))[mask].astype(np.int32)
        self.zero_bottom_left_kind = kind.astype(np.int8)
        self.zero_bottom_left_data = np.empty(edge.size, dtype=np.float64)

        ref_phi = np.asarray(self.ref_phi_idx, dtype=np.int32)
        self.zero_bottom_right_rows = 2 * int(a.size) + np.arange(2 * ref_phi.size, dtype=np.int32)
        self.zero_bottom_right_cols = np.column_stack((ref_phi, self.N_phi + ref_phi)).reshape(-1)
        self.zero_bottom_right_data = np.ones(self.zero_bottom_right_rows.size, dtype=np.float64)
        self._cache_zero_jacobian_runtime_arrays()

    def _cache_full_jacobian_pattern(self):
        """Precompute the full AC Jacobian CSR pattern for standard and zero-branch blocks."""
        self._full_jac_raw_rows = np.array([], dtype=np.int32)
        self._full_jac_raw_cols = np.array([], dtype=np.int32)
        self.full_jac_raw_data = np.array([], dtype=np.float64)
        self.full_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
        self.full_jac_csr_indices = np.array([], dtype=np.int32)
        self.full_jac_csr_indptr = np.zeros(self.total_eq + 1, dtype=np.int32)
        self.full_jac_csr_data = np.array([], dtype=np.float64)
        self.full_jac_csr_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csr_pos, 0)
        self.full_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
        self.full_jac_csc_indices = np.array([], dtype=np.int32)
        self.full_jac_csc_indptr = np.zeros(self.total_vars + 1, dtype=np.int32)
        self.full_jac_csc_data = np.array([], dtype=np.float64)
        self._full_jac_csc_matrix = None
        self.full_jac_csc_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csc_pos, 0)
        self.full_jac_standard_slice = slice(0, 0)
        self.full_jac_zero_top_left_slice = slice(0, 0)
        self.full_jac_zero_top_right_slice = slice(0, 0)
        self.full_jac_zero_bottom_left_slice = slice(0, 0)
        self.full_jac_zero_bottom_right_slice = slice(0, 0)
        self.full_jac_acac_i_p_slice = slice(0, 0)
        self.full_jac_acac_i_q_slice = slice(0, 0)
        self.full_jac_acac_j_p_slice = slice(0, 0)
        self.full_jac_acac_j_q_slice = slice(0, 0)
        self.full_jac_acac_loss_slice = slice(0, 0)
        self.full_jac_acac_ctrl_slice = slice(0, 0)

        if self.N_phi == 0 and self.N_acac == 0:
            return
        if self.total_eq == 0 or self.total_vars == 0:
            return

        rows_parts = []
        cols_parts = []
        raw_count = 0

        def add_part(name, rows, cols):
            nonlocal raw_count
            rows = np.asarray(rows, dtype=np.int32)
            cols = np.asarray(cols, dtype=np.int32)
            if rows.size != cols.size:
                raise ValueError(f"AC Jacobian pattern part {name!r} has mismatched row/column lengths")
            part_slice = slice(raw_count, raw_count + rows.size)
            setattr(self, f"full_jac_{name}_slice", part_slice)
            raw_count += rows.size
            if rows.size:
                rows_parts.append(rows)
                cols_parts.append(cols)

        std_eq = self.n_theta + self.n_V
        std_vars = std_eq
        add_part("standard", self.standard_jac_rows, self.standard_jac_cols)
        if self.N_phi:
            add_part("zero_top_left", self.zero_top_left_rows, self.zero_top_left_cols)
            add_part("zero_top_right", self.zero_top_right_rows, self.zero_top_right_cols + std_vars)
            add_part("zero_bottom_left", self.zero_bottom_left_rows + std_eq, self.zero_bottom_left_cols)
            add_part("zero_bottom_right", self.zero_bottom_right_rows + std_eq, self.zero_bottom_right_cols + std_vars)
        if self.N_acac:
            add_part(
                "acac_i_p",
                self.acac_i_p_row[self.acac_i_p_eq_mask],
                self.acac_i_p_col[self.acac_i_p_eq_mask],
            )
            add_part(
                "acac_i_q",
                self.acac_i_q_row[self.acac_i_q_eq_mask],
                self.acac_i_q_col[self.acac_i_q_eq_mask],
            )
            add_part(
                "acac_j_p",
                self.acac_j_p_row[self.acac_j_p_eq_mask],
                self.acac_j_p_col[self.acac_j_p_eq_mask],
            )
            add_part(
                "acac_j_q",
                self.acac_j_q_row[self.acac_j_q_eq_mask],
                self.acac_j_q_col[self.acac_j_q_eq_mask],
            )
            add_part("acac_loss", self.acac_loss_rows, self.acac_loss_cols)
            add_part("acac_ctrl", self.acac_ctrl_rows, self.acac_ctrl_cols)

        self.full_jac_raw_data = np.empty(raw_count, dtype=np.float64)
        if raw_count == 0:
            return

        raw_rows = np.concatenate(rows_parts)
        raw_cols = np.concatenate(cols_parts)
        self._full_jac_raw_rows = raw_rows
        self._full_jac_raw_cols = raw_cols
        # 独立求解时预构建 CSC 模式；混合耦合模式（_defer_csc_pattern=True）直接向混合层输出 raw COO
        if not self._defer_csc_pattern:
            (
                self.full_jac_csc_indices,
                self.full_jac_csc_indptr,
                self.full_jac_raw_to_csc_pos,
            ) = build_compressed_pattern_from_raw_coords(raw_cols, raw_rows, self.total_vars)
            self.full_jac_csc_data = np.empty(self.full_jac_csc_indices.size, dtype=np.float64)
            self.full_jac_csc_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csc_pos, self.full_jac_csc_data.size)

    def _ensure_full_csc_pattern(self):
        """按需懒构建完整 AC 雅可比的 CSC 压缩模式并缓存。"""
        if self.full_jac_raw_to_csc_pos.size or not self._full_jac_raw_rows.size:
            return
        (
            self.full_jac_csc_indices,
            self.full_jac_csc_indptr,
            self.full_jac_raw_to_csc_pos,
        ) = build_compressed_pattern_from_raw_coords(self._full_jac_raw_cols, self._full_jac_raw_rows, self.total_vars)
        self.full_jac_csc_data = np.empty(self.full_jac_csc_indices.size, dtype=np.float64)
        self.full_jac_csc_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csc_pos, self.full_jac_csc_data.size)

    def _ensure_full_csr_pattern(self):
        """按需懒构建完整 AC 雅可比的 CSR 压缩模式并缓存。"""
        if self.full_jac_raw_to_csr_pos.size or not self._full_jac_raw_rows.size:
            return
        (
            self.full_jac_csr_indices,
            self.full_jac_csr_indptr,
            self.full_jac_raw_to_csr_pos,
        ) = _build_csr_pattern_from_raw_coords(self._full_jac_raw_rows, self._full_jac_raw_cols, self.total_eq)
        self.full_jac_csr_data = np.empty(self.full_jac_csr_indices.size, dtype=np.float64)
        self.full_jac_csr_sum_plan = build_raw_sum_plan(self.full_jac_raw_to_csr_pos, self.full_jac_csr_data.size)

    # --------------------------------------------------------------------------
    # 预处理阶段（精简版）
    # --------------------------------------------------------------------------
    def prepare(self) -> None:
        """预处理并确保拓扑/PPC 就绪。

        调用方无需先对 ACPowerNetwork 显式执行 `topo()`；prepare() 会基于
        当前 PPC 数据自动补齐所需的拓扑信息。
        """
        self._prepared_input_signature = None
        invalidate_lf_solution(self)
        try:
            self._prepare_from_ppc()
            self._prepared_input_signature = lf_input_signature(self.ppc)
        except Exception as exc:
            self.x = np.empty(0, dtype=np.float64)
            self.failure_reason = str(exc)
            raise

    def _prepare_zero_branch_components(self):
        """基于稀疏连通分量分析与无环快路径建立零阻抗连通块、生成树约束和 phi 映射。"""
        idx_arr = self._zero_edge_idx_arr
        if idx_arr is None or (len(self.zero_edges) > 0 and idx_arr.size != len(self.zero_edges)):
            if self.zero_edges:
                arr = np.asarray(self.zero_edges, dtype=np.int32)
                idx_arr = arr[:, 0]
                type_arr = arr[:, 1]
                a_arr = arr[:, 2]
                b_arr = arr[:, 3]
            else:
                empty_i32 = np.empty(0, dtype=np.int32)
                idx_arr = type_arr = a_arr = b_arr = empty_i32
            self._zero_edge_idx_arr = idx_arr
            self._zero_edge_type_arr = type_arr
            self._zero_edge_a_arr = a_arr
            self._zero_edge_b_arr = b_arr
        else:
            type_arr = self._zero_edge_type_arr
            a_arr = self._zero_edge_a_arr
            b_arr = self._zero_edge_b_arr

        if idx_arr.size == 0:
            empty_i32 = np.empty(0, dtype=np.int32)
            self.comp_nodes = []
            self.comp_tree_edges = []
            self.phi_node = []
            self.phi_comp = []
            self.ref_phi_idx = []
            self.zero_branch_info = np.zeros((0, 6))
            self._zero_tree_a = empty_i32
            self._zero_tree_b = empty_i32
            self._n_zero_comp = 0
            self.N_phi = 0
            return

        comp_res = build_zero_branch_components_fast(
            a_arr,
            b_arr,
            build_lists=self.keep_node_objects,
        )
        self.comp_nodes = comp_res["comp_nodes"]
        self.comp_tree_edges = comp_res["comp_tree_edges"]
        self._n_zero_comp = int(comp_res["n_comp"])
        self.N_phi = int(comp_res["phi_node"].size)
        self.ref_phi_idx = comp_res["ref_phi_idx"]
        tree_idx = comp_res["tree_edge_indices"]
        self._zero_tree_a = a_arr[tree_idx] if tree_idx.size else np.empty(0, dtype=np.int32)
        self._zero_tree_b = b_arr[tree_idx] if tree_idx.size else np.empty(0, dtype=np.int32)
        if self.keep_node_objects:
            self.phi_node = comp_res["phi_node"].tolist()
            self.phi_comp = comp_res["phi_comp"].tolist()
        else:
            self.phi_node = comp_res["phi_node"]
            self.phi_comp = comp_res["phi_comp"]

        self.zero_branch_info = np.column_stack(
            (
                idx_arr,
                type_arr,
                a_arr,
                b_arr,
                comp_res["phi_a"],
                comp_res["phi_b"],
            )
        ).astype(np.float64, copy=False)

    def _is_redundant_slack_zero_edge(self, a: int, b: int) -> bool:
        """Skip ideal ties between equal fixed-voltage slack nodes in Newton equations.

        Such ties are still part of topology, but their voltage equality is already
        enforced by the fixed slack phasors. Adding zero-current phi variables for
        them creates singular rows at flat start without changing the solved state.
        """
        if self.node_type.size == 0:
            return False
        if self.node_type[a] != AC_NODE_TYPE_SLACK or self.node_type[b] != AC_NODE_TYPE_SLACK:
            return False
        if abs(self.V_spec[a] - self.V_spec[b]) > 1e-10:
            return False
        if abs(self.theta_spec[a] - self.theta_spec[b]) > 1e-10:
            return False
        return True

    def get_f(self, x: np.ndarray) -> np.ndarray:
        """Return a residual snapshot independent of subsequent evaluations."""
        return self._get_f_work(x).copy()

    def _get_f_work(self, x: np.ndarray) -> np.ndarray:
        """Borrow the residual workspace until the next evaluation."""
        theta, V, phi_re, phi_im = self._extract_state_vars(x)
        dP, dQ = self._calc_power_balance(theta, V, phi_re, phi_im)
        return self._fill_residual(theta, V, phi_re, phi_im, dP, dQ)

    def _acac_state_view(self, x=None):
        if self.N_acac == 0:
            return np.empty((0, 4), dtype=np.float64)
        source = self._state_x_obj if x is None else x
        return source[self.acac_start:self.total_vars].reshape(self.N_acac, 4)

    def _append_acac_residuals(self, ac_f, acac, voltage, out, theta=None):
        i_p = acac[:, 0]
        i_q = acac[:, 1]
        j_p = acac[:, 2]
        j_q = acac[:, 3]
        for rows, mask, values in (
            (self.acac_i_p_row, self.acac_i_p_eq_mask, i_p),
            (self.acac_i_q_row, self.acac_i_q_eq_mask, i_q),
            (self.acac_j_p_row, self.acac_j_p_eq_mask, j_p),
            (self.acac_j_q_row, self.acac_j_q_eq_mask, j_q),
        ):
            if np.any(mask):
                ac_f += np.bincount(rows[mask], weights=values[mask], minlength=ac_f.size)

        vi = voltage[self.acac_i_pos]
        vj = voltage[self.acac_j_pos]
        vi2 = vi * vi
        vj2 = vj * vj
        out[0::4] = (
            vi2 * vj2 * (i_p + j_p)
            - self.acac_r1 * (i_p * i_p + i_q * i_q) * vj2
            - self.acac_r2 * (j_p * j_p + j_q * j_q) * vi2
        )
        p_ctrl_out = out[1::4]
        if np.any(self.acac_p_ctrl_mask):
            p_ctrl_out[self.acac_p_ctrl_mask] = i_p[self.acac_p_ctrl_mask] - self.acac_p_set[self.acac_p_ctrl_mask]
        if np.any(self.acac_ph_i_mask):
            p_ctrl_out[self.acac_ph_i_mask] = (
                theta[self.acac_i_pos[self.acac_ph_i_mask]] - self.acac_ph_theta_ref[self.acac_ph_i_mask]
            )
        if np.any(self.acac_ph_j_mask):
            p_ctrl_out[self.acac_ph_j_mask] = (
                theta[self.acac_j_pos[self.acac_ph_j_mask]] - self.acac_ph_theta_ref[self.acac_ph_j_mask]
            )
        i_control = out[2::4]
        j_control = out[3::4]
        i_control[self.acac_q_i_mask] = i_q[self.acac_q_i_mask] - self.acac_i_q_set[self.acac_q_i_mask]
        j_control[self.acac_q_j_mask] = j_q[self.acac_q_j_mask] - self.acac_j_q_set[self.acac_q_j_mask]
        i_control[self.acac_i_v_rep_mask] = (
            vi[self.acac_i_v_rep_mask] - self.acac_i_v_avg_set[self.acac_i_v_rep_mask]
        )
        if np.any(self.acac_i_v_share_mask):
            selected = np.flatnonzero(self.acac_i_v_share_mask).astype(np.int32, copy=False)
            i_control[selected] = i_q[selected] - i_q[self.acac_i_v_ref_idx[selected]]
        j_control[self.acac_j_v_rep_mask] = (
            vj[self.acac_j_v_rep_mask] - self.acac_j_v_avg_set[self.acac_j_v_rep_mask]
        )
        if np.any(self.acac_j_v_share_mask):
            selected = np.flatnonzero(self.acac_j_v_share_mask).astype(np.int32, copy=False)
            j_control[selected] = j_q[selected] - j_q[self.acac_j_v_ref_idx[selected]]

    def _fill_residual(self, theta, V, phi_re, phi_im, dP, dQ) -> np.ndarray:
        """Fill the preallocated Newton residual using already computed balances."""
        F = self._residual_work
        F.fill(0.0)
        # 方程顺序必须与 get_jacobi() 保持一致：P、Q、零阻抗电压约束、phi参考。
        n_theta = self.n_theta
        n_V = self.n_V

        # 有功 / 无功不平衡量
        F[:n_theta] = dP[self.theta_unknown]
        F[n_theta:n_theta + n_V] = dQ[self.V_unknown]

        # 零阻抗树边的电压约束：cos/sin 块按 stride=2 一次写入，避免 Python 循环。
        a = self._zero_residual_a
        eq_idx = n_theta + n_V
        if a.size:
            cos_theta = self._cache['cos_theta']
            sin_theta = self._cache['sin_theta']
            b = self._zero_residual_b
            n = a.size
            F[eq_idx:eq_idx + 2 * n:2] = V[a] * cos_theta[a] - V[b] * cos_theta[b]
            F[eq_idx + 1:eq_idx + 2 * n:2] = V[a] * sin_theta[a] - V[b] * sin_theta[b]
            eq_idx += 2 * n

        # phi 参考固定
        ref_phi_arr = self._ref_phi_idx_arr
        if ref_phi_arr.size:
            span = 2 * ref_phi_arr.size
            F[eq_idx:eq_idx + span:2] = phi_re[ref_phi_arr]
            F[eq_idx + 1:eq_idx + span:2] = phi_im[ref_phi_arr]

        if self.N_acac:
            self._append_acac_residuals(
                F[:self.ac_core_eq],
                self._acac_state_view(),
                V,
                F[self.acac_eq_start:self.total_eq],
                theta=theta,
            )

        return F

    def _calc_load_power_derivatives(self, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dP = self._load_dp_work
        dQ = self._load_dq_work
        if not self._has_voltage_dependent_load:
            dP.fill(0.0)
            dQ.fill(0.0)
            return dP, dQ
        dP.fill(0.0)
        dQ.fill(0.0)
        if self.load_pos.size:
            vm = self._load_vm_work
            values = self._load_value_work
            np.take(V, self.load_pos, out=vm)
            np.multiply(vm, self.load_pv2, out=values)
            values *= 2.0
            values += self.load_pv1
            dP[:] = np.bincount(self.load_pos, weights=values, minlength=self.N)

            np.multiply(vm, self.load_qv2, out=values)
            values *= 2.0
            values += self.load_qv1
            dQ[:] = np.bincount(self.load_pos, weights=values, minlength=self.N)
        return dP, dQ

    def _get_standard_jacobi_sparse(self, V: np.ndarray, Sbus=None, *, matrix_format="csr", build_matrix=True):
        """标准P/Q方程对theta/V变量的稀疏雅可比，采用MATPOWER矩阵化公式。"""
        if self.Y_jac_rows.size:
            return self._get_standard_jacobi_direct(
                V,
                Sbus=Sbus,
                matrix_format=matrix_format,
                build_matrix=build_matrix,
            )

        Vc = self._cache['Vc']
        Ibus = self.Y.dot(Vc)
        Vnorm = np.divide(Vc, V, out=np.zeros_like(Vc), where=V != 0)

        # 等价于 MATPOWER dSbus_dV 公式，但直接缩放 Y 的列/行，避免构造
        # diag(V)、diag(V/|V|) 后再做稀疏矩阵乘法。
        dS_dVm = self.Y.multiply(Vnorm).conjugate().multiply(Vc[:, None]).tocsr()
        dS_dVm.setdiag(dS_dVm.diagonal() + np.conj(Ibus) * Vnorm)

        dS_dVa = self.Y.multiply(Vc).conjugate().multiply((-1j * Vc)[:, None]).tocsr()
        dS_dVa.setdiag(dS_dVa.diagonal() + 1j * Vc * np.conj(Ibus))

        dPload_dV, dQload_dV = self._calc_load_power_derivatives(V)
        pvpq = self.theta_unknown
        pq = self.V_unknown

        J11 = dS_dVa.real[pvpq, :][:, pvpq]
        J12 = dS_dVm.real[pvpq, :][:, pq]
        J21 = dS_dVa.imag[pq, :][:, pvpq]
        J22 = dS_dVm.imag[pq, :][:, pq]

        if pq.size:
            J12 = J12 + coo_matrix((dPload_dV[pq], (self.pq_theta_rows, self.pq_v_cols)), shape=(self.n_theta, self.n_V)).tocsr()
            J22 = J22 + diags(dQload_dV[pq], 0, shape=(pq.size, pq.size), format='csr')

        jac = vstack((hstack((J11, J12), format='csr'), hstack((J21, J22), format='csr')), format='csr')
        if matrix_format == "csc":
            jac = jac.tocsc()
        return jac if build_matrix else None

    def _fill_standard_jacobian_data(self, V: np.ndarray, Sbus=None):
        """基于节点复电压无三角函数刷新标准 P/Q 雅可比原始数据。"""
        Vc = self._cache['Vc']
        if Sbus is not None:
            pass
        elif self._power_x_obj is self._state_x_obj and self._last_Sbus is not None:
            Sbus = self._last_Sbus
        else:
            Ibus = self.Y.dot(Vc)
            Sbus = Vc * np.conj(Ibus)
            self._power_x_obj = self._state_x_obj
            self._last_Ibus = Ibus
            self._last_Sbus = Sbus
        P = Sbus.real
        Q = Sbus.imag

        i = self.Y_jac_rows
        j = self.Y_jac_cols
        # 利用已缓存的 Vc 与单位共轭复电压 U_conj = cos(theta) - j*sin(theta)：
        # W_ij = Vc[i] * conj(Y_ij) * U_conj[j] = Vi*(G*cos(d)+B*sin(d)) + j*Vi*(G*sin(d)-B*cos(d))
        # 完全消除对全部 nnz(Y) 非零元的 cos/sin 超越函数调用，且无除零风险。
        w = self._jac_w_work
        np.multiply(self.Y_jac_conj, self._state_u_conj[j], out=w)
        w *= Vc[i]
        w_re = w.real
        w_im = w.imag
        Vj = V[j]
        tmp = self._jac_tmp

        diag_idx = self.Y_jac_diag_idx
        if diag_idx.size:
            diag_nodes = self.Y_jac_diag_nodes
            Gii = self.Y_jac_diag_g
            Bii = self.Y_jac_diag_b
            Vdiag = V[diag_nodes]
            Vdiag2 = Vdiag * Vdiag

        data = self.standard_jac_data
        # dP/dtheta: 非对角 = Vj * Im(W_ij)，对角 = -Q_i - B_ii * V_i^2
        np.multiply(Vj, w_im, out=tmp)
        if diag_idx.size:
            tmp[diag_idx] = -Q[diag_nodes] - Bii * Vdiag2
        data[self.std_jac_p_theta_slice] = tmp[self.std_jac_p_theta_idx]

        # dQ/dtheta: 非对角 = -Vj * Re(W_ij)，对角 = P_i - G_ii * V_i^2
        np.multiply(Vj, w_re, out=tmp)
        tmp *= -1.0
        if diag_idx.size:
            tmp[diag_idx] = P[diag_nodes] - Gii * Vdiag2
        data[self.std_jac_q_theta_slice] = tmp[self.std_jac_q_theta_idx]

        # dP/dV: 非对角 = Re(W_ij)，对角 = P_i / V_i + G_ii * V_i
        tmp[:] = w_re
        if diag_idx.size:
            tmp[diag_idx] = np.divide(
                P[diag_nodes],
                Vdiag,
                out=np.zeros_like(Vdiag),
                where=np.abs(Vdiag) > 1e-12,
            ) + Gii * Vdiag
        data[self.std_jac_p_vm_slice] = tmp[self.std_jac_p_vm_idx]

        # dQ/dV: 非对角 = Im(W_ij)，对角 = Q_i / V_i - B_ii * V_i
        tmp[:] = w_im
        if diag_idx.size:
            tmp[diag_idx] = np.divide(
                Q[diag_nodes],
                Vdiag,
                out=np.zeros_like(Vdiag),
                where=np.abs(Vdiag) > 1e-12,
            ) - Bii * Vdiag
        data[self.std_jac_q_vm_slice] = tmp[self.std_jac_q_vm_idx]

        if self.V_unknown.size and self._has_voltage_dependent_load:
            dPload_dV, dQload_dV = self._calc_load_power_derivatives(V)
            if self.std_jac_load_nodes.size:
                data[self.std_jac_load_p_pos] += dPload_dV[self.std_jac_load_nodes]
                data[self.std_jac_load_q_pos] += dQload_dV[self.std_jac_load_nodes]
            if self.std_jac_load_p_slice.stop > self.std_jac_load_p_slice.start:
                data[self.std_jac_load_p_slice] = dPload_dV[self.std_jac_load_extra_nodes]
                data[self.std_jac_load_q_slice] = dQload_dV[self.std_jac_load_extra_nodes]

        return data

    def _get_standard_jacobi_direct(self, V: np.ndarray, Sbus=None, *, matrix_format="csr", build_matrix=True):
        """Build the standard P/Q Jacobian directly from Y nonzeros."""
        data = self._fill_standard_jacobian_data(V, Sbus=Sbus)
        if matrix_format == "raw":
            return data
        shape = (self.n_theta + self.n_V, self.n_theta + self.n_V)
        if matrix_format == "csc":
            self._ensure_standard_csc_pattern()
            if self.standard_jac_raw_to_csc_pos.size:
                apply_raw_sum_plan(self.standard_jac_csc_data, data, self.standard_jac_csc_sum_plan)
            if not build_matrix:
                return self.standard_jac_csc_data
            if not self.standard_jac_csc_indptr.size:
                return csc_matrix(shape, dtype=np.float64)
            if self._standard_jac_csc_matrix is None:
                self._standard_jac_csc_matrix = csc_matrix(
                    (self.standard_jac_csc_data, self.standard_jac_csc_indices, self.standard_jac_csc_indptr),
                    shape=shape,
                    copy=False,
                )
            return self._standard_jac_csc_matrix

        self._ensure_standard_csr_pattern()
        if self.standard_jac_raw_to_csr_pos.size:
            apply_raw_sum_plan(self.standard_jac_csr_data, data, self.standard_jac_csr_sum_plan)
            if not build_matrix:
                return self.standard_jac_csr_data
            return csr_matrix(
                (self.standard_jac_csr_data, self.standard_jac_csr_indices, self.standard_jac_csr_indptr),
                shape=shape,
                copy=False,
            )
        if not build_matrix:
            return self.standard_jac_csr_data
        return coo_matrix(
            (data, (self.standard_jac_rows, self.standard_jac_cols)),
            shape=shape,
        ).tocsr()

    def _refresh_zero_edge_jacobian_work(self, V, phi_re, phi_im, cos_theta, sin_theta):
        """Refresh zero-edge workspace arrays shared by top-left and top-right blocks."""
        if not self.zero_a.size:
            return
        I_re = self._zero_I_re
        I_im = self._zero_I_im
        tmp = self._zero_tmp

        np.take(phi_re, self.zero_phi_a, out=I_re)
        np.take(phi_re, self.zero_phi_b, out=tmp)
        I_re -= tmp
        np.take(phi_im, self.zero_phi_a, out=I_im)
        np.take(phi_im, self.zero_phi_b, out=tmp)
        I_im -= tmp

        Va = self._zero_Va
        Vb = self._zero_Vb
        cos_a = self._zero_cos_a
        sin_a = self._zero_sin_a
        cos_b = self._zero_cos_b
        sin_b = self._zero_sin_b
        np.take(V, self.zero_a, out=Va)
        np.take(V, self.zero_b, out=Vb)
        np.take(cos_theta, self.zero_a, out=cos_a)
        np.take(sin_theta, self.zero_a, out=sin_a)
        np.take(cos_theta, self.zero_b, out=cos_b)
        np.take(sin_theta, self.zero_b, out=sin_b)

        a_pv = self._zero_a_pv
        a_pt = self._zero_a_pt
        b_pv = self._zero_b_pv
        b_pt = self._zero_b_pt
        np.multiply(cos_a, I_re, out=a_pv)
        np.multiply(sin_a, I_im, out=tmp)
        a_pv += tmp
        np.multiply(sin_a, I_re, out=a_pt)
        a_pt *= -1.0
        np.multiply(cos_a, I_im, out=tmp)
        a_pt += tmp
        np.multiply(cos_b, I_re, out=b_pv)
        np.multiply(sin_b, I_im, out=tmp)
        b_pv += tmp
        np.multiply(sin_b, I_re, out=b_pt)
        np.multiply(cos_b, I_im, out=tmp)
        b_pt -= tmp

        np.multiply(Va, cos_a, out=self._zero_va_cos)
        np.multiply(Va, sin_a, out=self._zero_va_sin)
        np.multiply(Vb, cos_b, out=self._zero_vb_cos)
        np.multiply(Vb, sin_b, out=self._zero_vb_sin)

    def _fill_zero_top_jacobian_data(self, V, phi_re, phi_im, cos_theta, sin_theta):
        if not self.zero_a.size:
            return
        self._refresh_zero_edge_jacobian_work(V, phi_re, phi_im, cos_theta, sin_theta)
        Va = self._zero_Va
        Vb = self._zero_Vb
        a_pv = self._zero_a_pv
        a_pt = self._zero_a_pt
        b_pv = self._zero_b_pv
        b_pt = self._zero_b_pt

        if self.zero_top_left_data.size:
            data = self.zero_top_left_data
            pos = self.zero_top_left_pos_by_kind
            edge = self.zero_top_left_edge_by_kind
            if pos[0].size:
                data[pos[0]] = Va[edge[0]] * a_pt[edge[0]]
            if pos[1].size:
                data[pos[1]] = a_pv[edge[1]]
            if pos[2].size:
                data[pos[2]] = Va[edge[2]] * a_pv[edge[2]]
            if pos[3].size:
                data[pos[3]] = -a_pt[edge[3]]
            if pos[4].size:
                data[pos[4]] = Vb[edge[4]] * b_pt[edge[4]]
            if pos[5].size:
                data[pos[5]] = -b_pv[edge[5]]
            if pos[6].size:
                data[pos[6]] = -Vb[edge[6]] * b_pv[edge[6]]
            if pos[7].size:
                data[pos[7]] = -b_pt[edge[7]]
        if self.zero_top_right_data.size:
            data = self.zero_top_right_data
            pos = self.zero_top_right_pos_by_kind
            edge = self.zero_top_right_edge_by_kind
            Va_cos = self._zero_va_cos
            Va_sin = self._zero_va_sin
            Vb_cos = self._zero_vb_cos
            Vb_sin = self._zero_vb_sin
            if pos[0].size:
                data[pos[0]] = Va_cos[edge[0]]
            if pos[1].size:
                data[pos[1]] = Va_sin[edge[1]]
            if pos[2].size:
                data[pos[2]] = -Va_cos[edge[2]]
            if pos[3].size:
                data[pos[3]] = -Va_sin[edge[3]]
            if pos[4].size:
                data[pos[4]] = Va_sin[edge[4]]
            if pos[5].size:
                data[pos[5]] = -Va_cos[edge[5]]
            if pos[6].size:
                data[pos[6]] = -Va_sin[edge[6]]
            if pos[7].size:
                data[pos[7]] = Va_cos[edge[7]]
            if pos[8].size:
                data[pos[8]] = -Vb_cos[edge[8]]
            if pos[9].size:
                data[pos[9]] = -Vb_sin[edge[9]]
            if pos[10].size:
                data[pos[10]] = Vb_cos[edge[10]]
            if pos[11].size:
                data[pos[11]] = Vb_sin[edge[11]]
            if pos[12].size:
                data[pos[12]] = -Vb_sin[edge[12]]
            if pos[13].size:
                data[pos[13]] = Vb_cos[edge[13]]
            if pos[14].size:
                data[pos[14]] = Vb_sin[edge[14]]
            if pos[15].size:
                data[pos[15]] = -Vb_cos[edge[15]]

    def _fill_zero_bottom_jacobian_data(self, V, cos_theta, sin_theta):
        if not self.zero_bottom_left_data.size:
            return
        data = self.zero_bottom_left_data
        pos = self.zero_bottom_left_pos_by_kind
        node = self.zero_bottom_left_node_by_kind
        if pos[0].size:
            data[pos[0]] = -V[node[0]] * sin_theta[node[0]]
        if pos[1].size:
            data[pos[1]] = cos_theta[node[1]]
        if pos[2].size:
            data[pos[2]] = V[node[2]] * sin_theta[node[2]]
        if pos[3].size:
            data[pos[3]] = -cos_theta[node[3]]
        if pos[4].size:
            data[pos[4]] = V[node[4]] * cos_theta[node[4]]
        if pos[5].size:
            data[pos[5]] = sin_theta[node[5]]
        if pos[6].size:
            data[pos[6]] = -V[node[6]] * cos_theta[node[6]]
        if pos[7].size:
            data[pos[7]] = -sin_theta[node[7]]

    @staticmethod
    def _slice_len(value):
        return int(value.stop - value.start)

    def _fill_acac_jacobian_data(self, raw, voltage):
        if self.N_acac == 0:
            return
        acac = self._acac_state_view()
        i_p = acac[:, 0]
        i_q = acac[:, 1]
        j_p = acac[:, 2]
        j_q = acac[:, 3]
        for part_slice in (
            self.full_jac_acac_i_p_slice,
            self.full_jac_acac_i_q_slice,
            self.full_jac_acac_j_p_slice,
            self.full_jac_acac_j_q_slice,
        ):
            if self._slice_len(part_slice):
                raw[part_slice] = 1.0
        if self._slice_len(self.full_jac_acac_ctrl_slice):
            raw[self.full_jac_acac_ctrl_slice] = self.acac_ctrl_data

        vi = voltage[self.acac_i_pos]
        vj = voltage[self.acac_j_pos]
        vi2 = vi * vi
        vj2 = vj * vj
        i_s2 = i_p * i_p + i_q * i_q
        j_s2 = j_p * j_p + j_q * j_q
        d_vi = 2.0 * vi * vj2 * (i_p + j_p) - 2.0 * self.acac_r2 * j_s2 * vi
        d_vj = 2.0 * vj * vi2 * (i_p + j_p) - 2.0 * self.acac_r1 * i_s2 * vj
        cursor = int(self.full_jac_acac_loss_slice.start)
        for values in (
            vi2 * vj2 - 2.0 * self.acac_r1 * i_p * vj2,
            -2.0 * self.acac_r1 * i_q * vj2,
            vi2 * vj2 - 2.0 * self.acac_r2 * j_p * vi2,
            -2.0 * self.acac_r2 * j_q * vi2,
            d_vi[self.acac_i_v_col >= 0],
            d_vj[self.acac_j_v_col >= 0],
        ):
            next_cursor = cursor + int(values.size)
            raw[cursor:next_cursor] = values
            cursor = next_cursor

    def get_jacobi(self, x: np.ndarray) -> csr_matrix:
        """Return a Jacobian snapshot independent of subsequent evaluations."""
        return self._get_jacobi_work(x).copy()

    def _get_jacobi_work(self, x: np.ndarray) -> csr_matrix:
        """Borrow the Jacobian workspace until the next evaluation."""
        # 公开接口始终按传入 x 重新提取状态，避免外部原地修改 x 后因对象身份相同命中脏缓存
        theta, V, phi_re, phi_im = self._extract_state_vars(x, update_cache=True)
        return self._get_jacobi_from_cached_state(theta, V, phi_re, phi_im)

    def _get_jacobi_from_precomputed_pattern(
        self,
        V,
        phi_re,
        phi_im,
        cos_theta,
        sin_theta,
        Sbus=None,
        *,
        matrix_format="csr",
        build_matrix=True,
    ):
        if self.full_jac_raw_data.size == 0:
            return None

        raw = self.full_jac_raw_data
        raw[self.full_jac_standard_slice] = self._fill_standard_jacobian_data(V, Sbus=Sbus)
        if self.N_phi:
            self._fill_zero_top_jacobian_data(V, phi_re, phi_im, cos_theta, sin_theta)
            self._fill_zero_bottom_jacobian_data(V, cos_theta, sin_theta)
            raw[self.full_jac_zero_top_left_slice] = self.zero_top_left_data
            raw[self.full_jac_zero_top_right_slice] = self.zero_top_right_data
            raw[self.full_jac_zero_bottom_left_slice] = self.zero_bottom_left_data
            raw[self.full_jac_zero_bottom_right_slice] = self.zero_bottom_right_data
        self._fill_acac_jacobian_data(raw, V)

        if matrix_format == "raw":
            return raw

        if matrix_format == "csc":
            self._ensure_full_csc_pattern()
            apply_raw_sum_plan(self.full_jac_csc_data, raw, self.full_jac_csc_sum_plan)
            if not build_matrix:
                return self.full_jac_csc_data
            # The sparsity arrays are immutable after prepare(); retain one
            # CSC wrapper and refresh only its data values each Newton step.
            # This avoids allocating a new sparse matrix object on every
            # iteration while preserving the existing numeric factorization
            # and solver fallback behavior.
            if self._full_jac_csc_matrix is None:
                self._full_jac_csc_matrix = csc_matrix(
                    (self.full_jac_csc_data, self.full_jac_csc_indices, self.full_jac_csc_indptr),
                    shape=(self.total_eq, self.total_vars),
                    copy=False,
                )
            return self._full_jac_csc_matrix
        self._ensure_full_csr_pattern()
        if not self.full_jac_raw_to_csr_pos.size:
            return None

        apply_raw_sum_plan(self.full_jac_csr_data, raw, self.full_jac_csr_sum_plan)
        if not build_matrix:
            return self.full_jac_csr_data
        return csr_matrix(
            (self.full_jac_csr_data, self.full_jac_csr_indices, self.full_jac_csr_indptr),
            shape=(self.total_eq, self.total_vars),
            copy=False,
        )

    def _get_jacobi_from_cached_state(
        self,
        theta,
        V,
        phi_re,
        phi_im,
        Sbus=None,
        *,
        matrix_format="csr",
        build_matrix=True,
    ) -> csr_matrix:
        """Build Jacobian using state arrays already extracted for the current Newton step."""
        cos_theta, sin_theta = self._cache['cos_theta'], self._cache['sin_theta']

        precomputed = self._get_jacobi_from_precomputed_pattern(
            V,
            phi_re,
            phi_im,
            cos_theta,
            sin_theta,
            Sbus=Sbus,
            matrix_format=matrix_format,
            build_matrix=build_matrix,
        )
        if precomputed is not None:
            return precomputed

        J_standard = self._get_standard_jacobi_sparse(
            V,
            Sbus=Sbus,
            matrix_format=matrix_format,
            build_matrix=build_matrix,
        )
        if self.N_phi == 0:
            return J_standard

        # 标准 P/Q 子块保持 CSR，不再转成 Python list 后重建整矩阵。
        # 零阻抗支路只生成三个小稀疏块，再与标准块拼接。
        std_eq = self.n_theta + self.n_V
        std_vars = std_eq
        zero_eq = self.total_eq - std_eq
        phi_vars = 2 * self.N_phi

        self._fill_zero_top_jacobian_data(V, phi_re, phi_im, cos_theta, sin_theta)
        if self.zero_top_left_rows.size:
            J_standard = J_standard + coo_matrix(
                (self.zero_top_left_data, (self.zero_top_left_rows, self.zero_top_left_cols)),
                shape=(std_eq, std_vars),
            ).tocsr()
        J_phi_top = coo_matrix(
            (self.zero_top_right_data, (self.zero_top_right_rows, self.zero_top_right_cols)),
            shape=(std_eq, phi_vars),
        ).tocsr()

        self._fill_zero_bottom_jacobian_data(V, cos_theta, sin_theta)
        J_zero_left = coo_matrix(
            (self.zero_bottom_left_data, (self.zero_bottom_left_rows, self.zero_bottom_left_cols)),
            shape=(zero_eq, std_vars),
        ).tocsr()
        J_zero_right = coo_matrix(
            (self.zero_bottom_right_data, (self.zero_bottom_right_rows, self.zero_bottom_right_cols)),
            shape=(zero_eq, phi_vars),
        ).tocsr()
        jac = vstack(
            (
                hstack((J_standard, J_phi_top), format='csr'),
                hstack((J_zero_left, J_zero_right), format='csr'),
            ),
            format='csr',
        )
        if matrix_format == "csc":
            jac = jac.tocsc()
        return jac if build_matrix else None

    def _build_newton_system(self, x: np.ndarray, *, return_jacobian=True, jacobian_format="csc"):
        """Compute residual and Jacobian together for one Newton iteration."""
        theta, V, phi_re, phi_im = self._extract_state_vars(x, update_cache=True)
        dP, dQ = self._calc_power_balance(theta, V, phi_re, phi_im)
        F = self._fill_residual(theta, V, phi_re, phi_im, dP, dQ)
        J = self._get_jacobi_from_cached_state(
            theta,
            V,
            phi_re,
            phi_im,
            Sbus=self._last_Sbus,
            matrix_format=jacobian_format,
            build_matrix=return_jacobian,
        )
        return F, J

    # --------------------------------------------------------------------------
    # 迭代求解
    # --------------------------------------------------------------------------
    def run(self, result_mode=None) -> int:
        """执行所选潮流算法。"""
        need_reprepare = False
        if result_mode is not None:
            new_mode = self._normalize_result_mode(result_mode)
            if new_mode != self.result_mode:
                self.result_mode = new_mode
                self._cache_csr_jacobian_pattern = False
                self.keep_node_objects = False
                self.node_list = []
                self.node_pos = {}
                need_reprepare = True
        try:
            if (
                need_reprepare or self.x.size == 0
                or self._prepared_input_signature != lf_input_signature(self.ppc)
            ):
                self.prepare()
            return self._run_newton_raphson()
        except Exception as exc:
            invalidate_lf_solution(self)
            self.failure_reason = str(exc)
            raise

    def _run_newton_raphson(self) -> int:
        """执行牛顿-拉夫逊迭代求解（常规算例走极速原生 NR，畸形算例自动路由至 ESPR-Newton 高可靠引擎）。"""
        x_start = self.x.copy()
        self.espr_diagnostics = None

        # 显式 ESPR-Newton 模式：先做 1 次极速平启动检测，否则直接执行完整 ESPR-Newton 求解链
        if self.solver_mode == "espr" and self.total_vars > 0 and self.total_vars == self.total_eq:
            ok_e, x_e, nf_e, diag_e = _run_espr_newton_ac(
                self,
                x_start,
                tol=float(self.tol),
                config=self.espr_config,
            )
            self.espr_diagnostics = diag_e
            self.iterations = int(diag_e.iterations)
            self.normF = float(nf_e)
            self.x = x_e
            if ok_e:
                self.converged = True
                self.failure_reason = ""
                self._write_back()
                return 0
            self.converged = False
            self.failure_reason = diag_e.failure_reason
            self._write_back()
            return -1

        rc = self._run_newton_raphson_core()
        if rc == 0:
            return 0
        total_nr_iterations = self.iterations
        x_warm = None
        if self.N > 0 and self.ppc_node_angle.size == self.N and self.ppc_node_voltage.size == self.N:
            has_warm_angle = bool(np.any(np.abs(self.ppc_node_angle) > 1e-4))
            has_warm_voltage = bool(
                np.any(
                    np.isfinite(self.ppc_node_voltage)
                    & (self.ppc_node_voltage > self.min_voltage)
                    & (np.abs(self.ppc_node_voltage - 1.0) > 1e-4)
                )
            )
            if has_warm_angle or has_warm_voltage:
                x_warm = np.zeros(self.total_vars, dtype=np.float64)
                x_warm[self.n_theta:self.n_theta + self.n_V] = 1.0
                if self.n_theta > 0:
                    th_init = self.ppc_node_angle[self.theta_unknown]
                    x_warm[:self.n_theta] = np.where(np.isfinite(th_init), th_init, 0.0)
                if self.n_V > 0:
                    v_init = self.ppc_node_voltage[self.V_unknown]
                    valid_v = np.isfinite(v_init) & (v_init > self.min_voltage) & (v_init < 2.5)
                    x_warm[self.n_theta:self.n_theta + self.n_V] = np.where(valid_v, v_init, 1.0)
                if self.N_acac > 0:
                    x_warm[self.acac_start:self.acac_start + self.N_acac * 4] = self._initial_acac_x()
                saved_x = self.x.copy()
                saved_iter = self.iterations
                saved_norm = self.normF
                saved_reason = self.failure_reason
                flat_initial_diverged = (
                    saved_iter <= 1
                    and np.isfinite(saved_norm)
                    and saved_norm > float(self.params.divergence_threshold)
                )
                self.x = x_warm
                rc_warm = self._run_newton_raphson_core()
                total_nr_iterations += self.iterations
                if rc_warm == 0:
                    self.iterations = total_nr_iterations
                    return 0
                if not np.isfinite(self.normF) or (np.isfinite(saved_norm) and saved_norm < self.normF):
                    self.x = saved_x
                    self.iterations = saved_iter
                    self.normF = saved_norm
                    self.failure_reason = saved_reason
                    self._write_back()
                elif self.iterations > 1 or (np.isfinite(self.normF) and self.normF <= float(self.params.divergence_threshold)):
                    # 热启动已实质推进多步或残差回归发散门槛内，放行后续高可靠回退
                    flat_initial_diverged = False
            else:
                flat_initial_diverged = (
                    self.iterations <= 1
                    and np.isfinite(self.normF)
                    and self.normF > float(self.params.divergence_threshold)
                )
        else:
            flat_initial_diverged = (
                self.iterations <= 1
                and np.isfinite(self.normF)
                and self.normF > float(self.params.divergence_threshold)
            )

        # 高可靠 ESPR-Newton 畸形潮流回退通道（默认 auto 模式启用；仅在常规牛顿失败时触发，常规算例零开销）
        if (
            self.solver_mode == "auto"
            and int(self.max_iter) >= 3
            and (not flat_initial_diverged)
            and self.total_vars > 0
            and self.total_vars == self.total_eq
        ):
            ok_e, x_e, nf_e, diag_e = _run_espr_newton_ac(
                self,
                x_start,
                tol=float(self.tol),
                config=self.espr_config,
                x_warm_hint=x_warm,
            )
            self.espr_diagnostics = diag_e
            if ok_e:
                self.converged = True
                self.x = x_e
                self.normF = float(nf_e)
                self.iterations = total_nr_iterations + int(diag_e.iterations)
                self.failure_reason = ""
                self._write_back()
                return 0
            # 若物理同伦已证实超越 SNB 崩溃极限，直接返回精准不可解证书，避免冗余 LM 空转
            if diag_e.homotopy_status == "unsolvable_snb":
                self.converged = False
                self.iterations = total_nr_iterations + int(diag_e.iterations)
                if np.isfinite(nf_e) and (not np.isfinite(self.normF) or nf_e < self.normF):
                    self.x = x_e
                    self.normF = float(nf_e)
                self.failure_reason = diag_e.failure_reason
                self._write_back()
                return -1

        # 原有稀疏行均衡 Levenberg-Marquardt 信赖域回退（standard 模式或特殊拓扑兜底）
        if int(self.max_iter) >= 3 and (not flat_initial_diverged) and self.total_vars > 0 and self.total_vars == self.total_eq:
            saved_x = self.x.copy()
            saved_iter = total_nr_iterations
            saved_norm = self.normF
            saved_reason = self.failure_reason

            def _eval_res(cand_x: np.ndarray) -> np.ndarray:
                th, v, pr, pi = self._extract_state_vars(cand_x, update_cache=True)
                dp, dq = self._calc_power_balance(th, v, pr, pi)
                return self._fill_residual(th, v, pr, pi, dp, dq)

            def _eval_jac(cand_x: np.ndarray):
                _, jac = self._build_newton_system(cand_x, return_jacobian=True, jacobian_format="csc")
                return jac

            v_idx = np.arange(self.n_theta, self.n_theta + self.n_V, dtype=np.int64)
            a_idx = np.arange(0, self.n_theta, dtype=np.int64)
            lm_starts = [x_start]
            if x_warm is not None:
                lm_starts.append(x_warm)
            # 若调用方传入了严重偏离高电压平直区的初值（如低电压或大相角不良初值），追加标准平直高电压起点防止掉入低电压分支
            x_flat = np.zeros(self.total_vars, dtype=np.float64)
            if self.n_V > 0:
                x_flat[self.n_theta:self.n_theta + self.n_V] = 1.0
            if self.N_acac > 0:
                x_flat[self.acac_start:self.acac_start + self.N_acac * 4] = self._initial_acac_x()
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
                    angle_indices=a_idx,
                    min_voltage=float(self.min_voltage),
                    verbose=bool(self.verbose),
                    tag="ac_lf",
                )
                saved_iter += int(lm_iters)
                if lm_ok:
                    _, v_lm, _, _ = self._extract_state_vars(lm_x, update_cache=False)
                    if v_lm.size and (not np.all(np.isfinite(v_lm)) or bool(np.any(v_lm <= float(self.min_voltage)))):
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

    def _apply_ac_voltage_positive_step(self, x_cur: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """牛顿更新前施加极坐标电压幅值正界阻尼与负幅值 (|V|, θ+π) 折叠，杜绝电压穿零落入负幅值伪根。"""
        if self.n_V <= 0:
            return x_cur - delta
        v_start = int(self.n_theta)
        v_end = v_start + int(self.n_V)
        v_cur = x_cur[v_start:v_end]
        dv = delta[v_start:v_end]
        v_cand = v_cur - dv
        v_floor = max(float(self.min_voltage), 1.0e-6)
        step_scale = 1.0
        crossing = (v_cur > v_floor) & (v_cand <= v_floor) & (dv > 0.0)
        if np.any(crossing):
            # 沿全方向按最小安全比例回缩，保证步后全部正电压节点严格停留在正界之上
            ratios = (v_cur[crossing] - v_floor) / dv[crossing]
            step_scale = float(np.clip(0.85 * float(np.min(ratios)), 1.0e-12, 1.0))
        x_next = x_cur - step_scale * delta
        v_next = x_next[v_start:v_end]
        neg_mask = v_next < 0.0
        if np.any(neg_mask):
            # 极坐标恒等映射：(-|V|, θ) ≡ (|V|, θ + π)
            v_next[neg_mask] = -v_next[neg_mask]
            if self.n_theta > 0:
                neg_nodes = self.V_unknown[neg_mask]
                theta_pos_map = self._theta_pos_by_node
                if theta_pos_map is None or theta_pos_map.size != self.N:
                    theta_pos_map = np.full(self.N, -1, dtype=np.int32)
                    theta_pos_map[self.theta_unknown] = np.arange(self.n_theta, dtype=np.int32)
                    self._theta_pos_by_node = theta_pos_map
                th_cols = theta_pos_map[neg_nodes]
                valid_th = th_cols >= 0
                if np.any(valid_th):
                    cols_upd = th_cols[valid_th]
                    x_next[cols_upd] = (x_next[cols_upd] + np.pi + np.pi) % (2.0 * np.pi) - np.pi
        return x_next

    def _run_newton_raphson_core(self) -> int:
        """执行单轮牛顿-拉夫逊迭代求解。"""
        self.converged = False
        self.iterations = 0
        self.failure_reason = ""
        x = self.x.copy()

        # 若本实例已把 KLU/UMFPACK 加入黑名单, 直接走 scipy, 避免重复触发失败路径。
        if self._instance_solver_blacklist and self._linear_solver_resolved in self._instance_solver_blacklist:
            self._linear_solver_resolved, self._linear_solver_fn = "scipy", spsolve
        resolved_name = self._linear_solver_resolved
        solver_fn = self._linear_solver_fn
        reusable_factorizer = None
        adaptive_factor = _AdaptiveNewtonFactor()
        n_vars = int(x.size)

        for it in range(self.max_iter):
            self.iterations += 1

            # 先计算状态与残差并判收敛，未收敛再视收缩情况复用 LU 或组装 Jacobian。
            theta, V, phi_re, phi_im = self._extract_state_vars(x, update_cache=True)
            dP, dQ = self._calc_power_balance(theta, V, phi_re, phi_im)
            F = self._fill_residual(theta, V, phi_re, phi_im, dP, dQ)
            self.normF = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

            rollback_x = adaptive_factor.check_rollback(self.normF)
            if rollback_x is not None:
                x = rollback_x
                theta, V, phi_re, phi_im = self._extract_state_vars(x, update_cache=True)
                dP, dQ = self._calc_power_balance(theta, V, phi_re, phi_im)
                F = self._fill_residual(theta, V, phi_re, phi_im, dP, dQ)
                self.normF = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

            if self.verbose:
                print(f"Iter {it + 1}: |F| = {self.normF:.2e}")

            # 收敛判断（同时强制全部有效节点电压有限且严格大于 min_voltage，杜绝负电压伪解假收敛）
            if self.normF < self.tol:
                if V.size and (not np.all(np.isfinite(V)) or bool(np.any(V <= float(self.min_voltage)))):
                    self.failure_reason = f"第 {it + 1} 次迭代出现非物理负/过低电压解 (minV={float(np.min(V)):.4g})"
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
                        # 使用新数组对象而非原地 x -= delta，防止 _write_back_ppc 中 self._state_x_obj is self.x 误命中旧缓存
                        x = self._apply_ac_voltage_positive_step(x, delta)
                        continue
                except (RuntimeError, ValueError, ArithmeticError):
                    pass
                adaptive_factor.reset()

            J = self._get_jacobi_from_cached_state(
                theta,
                V,
                phi_re,
                phi_im,
                Sbus=self._last_Sbus,
                matrix_format="csc",
                build_matrix=True,
            )

            try:
                if reusable_factorizer is None:
                    reusable_factorizer = _make_reusable_factorizer(J, resolved_name)
                if reusable_factorizer is not None:
                    factor = reusable_factorizer.factor(J)
                else:
                    # 纯/近似对称 AC 雅可比在中高密度网格上使用 MMD_AT_PLUS_A 可大幅降低 SuperLU 填充元
                    ac_permc = (
                        "MMD_AT_PLUS_A"
                        if (
                            resolved_name in {"scipy", "superlu", "default"}
                            and self.N_acac == 0
                            and J.shape[0] >= 512
                            and J.nnz >= 8 * J.shape[0]
                            and 2 * self.N_phi <= max(64, int(0.05 * J.shape[0]))
                        )
                        else None
                    )
                    factor = _factor_jacobian(J, resolved_name, solver_fn, permc_spec=ac_permc)
                delta = factor.solve(F)
                adaptive_factor.update_factor(factor, self.normF)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                # 因子分解或解算失败时, 仅本实例回退到 SuperLU spsolve 单步路径,
                # 避免污染模块级缓存 (同进程内其他 calc 仍可继续尝试 KLU)。
                if resolved_name not in {"scipy", "superlu", "default"}:
                    self._instance_solver_blacklist.add(resolved_name)
                    if self.verbose:
                        print(f"[ac_lf] 可选稀疏求解器 {resolved_name!r} 失败，回退到 scipy: {exc}")
                reusable_factorizer = None
                adaptive_factor.reset()
                resolved_name, solver_fn = "scipy", spsolve
                self._linear_solver_resolved, self._linear_solver_fn = "scipy", spsolve
                try:
                    delta = spsolve(J, F)
                except Exception:
                    delta = np.full(F.shape, np.nan, dtype=np.float64)
            if not np.all(np.isfinite(delta)):
                self.failure_reason = f"第 {it + 1} 次迭代线性求解返回非有限修正量"
                self.x = x
                self._write_back()
                return -1
            # 方程定义为 F(x)=0，使用新数组并施加电压幅值正界保护，确保不与上一步 _state_x_obj 产生对象身份假命中。
            x = self._apply_ac_voltage_positive_step(x, delta)

        # 退出前评估末步更新态 x_{k+1} 的真实残差，避免已收敛解被误判失败及 self.x / self.normF 错位
        if self.max_iter > 0:
            theta_end, V_end, phi_re_end, phi_im_end = self._extract_state_vars(x, update_cache=True)
            dP_end, dQ_end = self._calc_power_balance(theta_end, V_end, phi_re_end, phi_im_end)
            F_end = self._fill_residual(theta_end, V_end, phi_re_end, phi_im_end, dP_end, dQ_end)
            self.normF = float(np.linalg.norm(F_end, np.inf)) if F_end.size else 0.0
            if np.isfinite(self.normF) and self.normF < self.tol:
                if V_end.size and (not np.all(np.isfinite(V_end)) or bool(np.any(V_end <= float(self.min_voltage)))):
                    self.failure_reason = f"末步迭代出现非物理负/过低电压解 (minV={float(np.min(V_end)):.4g})"
                    self.x = x
                    self._write_back()
                    return -1
                self.converged = True
                self.x = x
                self._write_back()
                return 0

        # 未收敛
        self.failure_reason = f"未在最大迭代次数 {self.max_iter} 内收敛 (|F|={self.normF:.2e})"
        if self.verbose:
            print(f"达到最大迭代次数 {self.max_iter}，未收敛")
        self.x = x
        self._write_back()
        return -1

    def _summary_node_ids(self):
        if self.ppc_node_idx.size == self.N:
            return self.ppc_node_idx.copy()
        if self.node_list:
            return np.asarray([int(getattr(node, "idx", pos)) for pos, node in enumerate(self.node_list)], dtype=np.int64)
        return np.arange(self.N, dtype=np.int64)

    def _write_summary_result(self):
        theta, V, _phi_re, _phi_im = self._extract_state_vars(self.x)
        self.result = {
            "node_id": self._summary_node_ids(),
            "voltage": V.copy(),
            "angle": theta.copy(),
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
        if self.result_mode != "array":
            self._write_ppc_result_to_network()
        if self.result_mode != "array" and not self.skip_lf_result:
            self.lf_result = self._build_lf_result()
        else:
            self.lf_result = None
        return

    def _build_lf_result(self) -> ACLFResult:
        return self._build_lf_result_from_ppc()

    def _build_lf_result_from_ppc(self) -> ACLFResult:
        """基于 PPC 结果数组构建按需物化的 ACLFResult（全部字段保持 dict 兼容）。"""
        result = ACLFResult()
        result.arrays = dict(self.result)
        bus = result.arrays.get("bus")
        if bus is None or len(bus) == 0:
            return result

        ppc = self.ppc
        voltage_lookup_box = [None]

        def _get_voltage_lookup():
            fn = voltage_lookup_box[0]
            if fn is None:
                fn = build_result_voltage_lookup(bus, BUS_COLS["idx"], BUS_COLS["voltage"])
                voltage_lookup_box[0] = fn
            return fn

        bus_names_ref = ppc.get("bus_name")

        def _build_nodes():
            names = result_name_list(bus_names_ref, len(bus))
            return zip(
                names,
                starmap(
                    ACNodeResult,
                    zip(bus[:, BUS_COLS["voltage"]].tolist(), bus[:, BUS_COLS["angle"]].tolist()),
                ),
            )

        result.nodes = LazyResultDict(_build_nodes, len(bus))

        def _make_two_port_dict(rows, name_key, cols):
            if rows is None or len(rows) == 0:
                return {}
            raw_names = ppc.get(name_key)

            def _builder():
                lookup = _get_voltage_lookup()
                names = result_name_list(raw_names, len(rows))
                return zip(
                    names,
                    starmap(
                        ACTwoPortResult,
                        zip(
                            rows[:, cols["i_p"]].tolist(),
                            rows[:, cols["i_q"]].tolist(),
                            rows[:, cols["i_c"]].tolist(),
                            lookup(rows[:, cols["i_node"]]).tolist(),
                            rows[:, cols["j_p"]].tolist(),
                            rows[:, cols["j_q"]].tolist(),
                            rows[:, cols["j_c"]].tolist(),
                            lookup(rows[:, cols["j_node"]]).tolist(),
                        ),
                    ),
                )

            return LazyResultDict(_builder, len(rows))

        result.branches = _make_two_port_dict(result.arrays.get("branch"), "branch_name", BRANCH_COLS)
        result.transformers = _make_two_port_dict(result.arrays.get("transformer"), "transformer_name", TRANSFORMER_COLS)

        three_rows = result.arrays.get("three_winding_transformer")
        if three_rows is not None and len(three_rows):
            three_names_ref = ppc.get("three_winding_transformer_name")

            def _build_three_winding():
                cols3 = THREE_WINDING_TRANSFORMER_COLS
                lookup = _get_voltage_lookup()
                names = result_name_list(three_names_ref, len(three_rows))
                return zip(
                    names,
                    starmap(
                        ACThreePortResult,
                        zip(
                            three_rows[:, cols3["i_p"]].tolist(),
                            three_rows[:, cols3["i_q"]].tolist(),
                            three_rows[:, cols3["i_c"]].tolist(),
                            lookup(three_rows[:, cols3["i_node"]]).tolist(),
                            three_rows[:, cols3["j_p"]].tolist(),
                            three_rows[:, cols3["j_q"]].tolist(),
                            three_rows[:, cols3["j_c"]].tolist(),
                            lookup(three_rows[:, cols3["j_node"]]).tolist(),
                            three_rows[:, cols3["k_p"]].tolist(),
                            three_rows[:, cols3["k_q"]].tolist(),
                            three_rows[:, cols3["k_c"]].tolist(),
                            lookup(three_rows[:, cols3["k_node"]]).tolist(),
                        ),
                    ),
                )

            result.three_winding_transformers = LazyResultDict(_build_three_winding, len(three_rows))

        acac_rows = result.arrays.get("acac")
        if acac_rows is not None and len(acac_rows):
            acac_names_ref = ppc.get("acac_name")

            def _build_acac():
                lookup = _get_voltage_lookup()
                names = result_name_list(acac_names_ref, len(acac_rows))
                return zip(
                    names,
                    starmap(
                        ACTwoPortResult,
                        zip(
                            acac_rows[:, ACAC_COLS["i_p"]].tolist(),
                            acac_rows[:, ACAC_COLS["i_q"]].tolist(),
                            acac_rows[:, ACAC_COLS["i_i"]].tolist(),
                            lookup(acac_rows[:, ACAC_COLS["i_node"]]).tolist(),
                            acac_rows[:, ACAC_COLS["j_p"]].tolist(),
                            acac_rows[:, ACAC_COLS["j_q"]].tolist(),
                            acac_rows[:, ACAC_COLS["j_i"]].tolist(),
                            lookup(acac_rows[:, ACAC_COLS["j_node"]]).tolist(),
                        ),
                    ),
                )

            result.acac_converters = LazyResultDict(_build_acac, len(acac_rows))

        def _make_single_port_dict(rows, name_key, p_col, q_col, c_col, node_col, *, status_cols=None):
            if rows is None or len(rows) == 0:
                return {}
            raw_names = ppc.get(name_key)

            def _builder():
                lookup = _get_voltage_lookup()
                names = result_name_list(raw_names, len(rows))
                i_p = rows[:, p_col].tolist()
                i_q = rows[:, q_col].tolist()
                i_c = rows[:, c_col].tolist()
                i_v = lookup(rows[:, node_col]).tolist()
                if status_cols is None:
                    return zip(names, starmap(ACSinglePortResult, zip(i_p, i_q, i_c, i_v)))
                st_set = rows[:, status_cols[0]].astype(np.int64, copy=False).tolist()
                st_cur = rows[:, status_cols[1]].astype(np.int64, copy=False).tolist()
                return zip(names, starmap(ACSwitchResult, zip(i_p, i_q, i_c, i_v, st_set, st_cur)))

            return LazyResultDict(_builder, len(rows))

        result.zero_branches = _make_single_port_dict(
            result.arrays.get("zero_branch"),
            "zero_branch_name",
            ZERO_BRANCH_COLS["p"],
            ZERO_BRANCH_COLS["q"],
            ZERO_BRANCH_COLS["current"],
            ZERO_BRANCH_COLS["i_node"],
        )
        result.breakers = _make_single_port_dict(
            result.arrays.get("break"),
            "break_name",
            SWITCH_COLS["p"],
            SWITCH_COLS["q"],
            SWITCH_COLS["current"],
            SWITCH_COLS["i_node"],
            status_cols=(
                SWITCH_COLS["closed_status_set"],
                SWITCH_COLS["closed_status"],
            ),
        )
        result.switches = _make_single_port_dict(
            result.arrays.get("switch"),
            "switch_name",
            SWITCH_COLS["p"],
            SWITCH_COLS["q"],
            SWITCH_COLS["current"],
            SWITCH_COLS["i_node"],
            status_cols=(
                SWITCH_COLS["closed_status_set"],
                SWITCH_COLS["closed_status"],
            ),
        )
        result.generators = _make_single_port_dict(
            result.arrays.get("gen"),
            "gen_name",
            GEN_COLS["p"],
            GEN_COLS["q"],
            GEN_COLS["current"],
            GEN_COLS["node"],
        )
        result.loads = _make_single_port_dict(
            result.arrays.get("load"),
            "load_name",
            LOAD_COLS["p"],
            LOAD_COLS["q"],
            LOAD_COLS["current"],
            LOAD_COLS["node"],
        )
        return result

    def write_array_result_to_network(self, network=None) -> None:
        """Copy array results to an AC network without rebuilding solver state."""
        if network is None:
            network = self._network_writeback
        if network is None or not self.result:
            return
        if getattr(network, "_lf_lightweight", False):
            network.result = self.result
            return

        topology = self._ppc_topology

        def alive_mask_for(table_name, topology_key, columns):
            source_rows = np.asarray(
                self.ppc.get(
                    table_name,
                    np.zeros((0, max(columns.values()) + 1), dtype=np.float64),
                ),
                dtype=np.float64,
            )
            if topology is None:
                return None, None
            if topology_key is None:
                alive_mask = np.asarray(topology.node_alive_mask, dtype=bool)
            else:
                device_topology = topology.devices.get(topology_key)
                if device_topology is None:
                    return None, None
                alive_mask = np.asarray(device_topology.alive_mask, dtype=bool)
            if len(source_rows) != len(alive_mask):
                return None, None
            return source_rows[:, columns["idx"]].astype(np.int64), alive_mask

        bus_rows = self.result.get("bus")
        bus_src_ids, bus_alive_mask = alive_mask_for("bus", None, BUS_COLS)
        bus_row_by_occ = {}
        bus_alive_by_occ = {}
        if bus_rows is not None and len(bus_rows):
            occ_b = {}
            for r_i, row in enumerate(bus_rows):
                k_i = int(row[BUS_COLS["idx"]])
                c_i = occ_b.get(k_i, 0)
                bus_row_by_occ[(k_i, c_i)] = row
                if bus_alive_mask is not None and r_i < len(bus_alive_mask):
                    bus_alive_by_occ[(k_i, c_i)] = bool(bus_alive_mask[r_i])
                occ_b[k_i] = c_i + 1
        elif bus_src_ids is not None and bus_alive_mask is not None:
            occ_b = {}
            for k_i, al_v in zip(bus_src_ids.tolist(), bus_alive_mask.tolist()):
                c_i = occ_b.get(k_i, 0)
                bus_alive_by_occ[(k_i, c_i)] = bool(al_v)
                occ_b[k_i] = c_i + 1

        nodes_seq_ac = list(getattr(network, "nodes", []))
        if bus_rows is not None and len(bus_rows) == len(nodes_seq_ac) and [int(getattr(nd, "idx", -1)) for nd in nodes_seq_ac] == bus_rows[:, BUS_COLS["idx"]].astype(np.int64).tolist():
            for pos_i, (node, row) in enumerate(zip(nodes_seq_ac, bus_rows)):
                node.voltage = float(row[BUS_COLS["voltage"]])
                node.angle = float(row[BUS_COLS["angle"]])
                node.is_alive = bool(bus_alive_mask[pos_i]) if (bus_alive_mask is not None and pos_i < len(bus_alive_mask)) else False
        else:
            seen_n = {}
            for node in nodes_seq_ac:
                n_idx = int(getattr(node, "idx", -1))
                c_i = seen_n.get(n_idx, 0)
                seen_n[n_idx] = c_i + 1
                row = bus_row_by_occ.get((n_idx, c_i))
                if row is None:
                    row = bus_row_by_occ.get((n_idx, 0))
                if row is None:
                    continue
                node.voltage = float(row[BUS_COLS["voltage"]])
                node.angle = float(row[BUS_COLS["angle"]])
                node.is_alive = bool(bus_alive_by_occ.get((n_idx, c_i), bus_alive_by_occ.get((n_idx, 0), False)))

        seen_bus = {}
        for bus in getattr(network, "buses", []):
            members = [node for node in getattr(bus, "nodes", []) if getattr(node, "voltage", None) is not None]
            if not members:
                b_idx = int(getattr(bus, "idx", -1))
                c_i = seen_bus.get(b_idx, 0)
                seen_bus[b_idx] = c_i + 1
                row = bus_row_by_occ.get((b_idx, c_i))
                if row is None:
                    row = bus_row_by_occ.get((b_idx, 0))
                if row is None:
                    continue
                bus.voltage = float(row[BUS_COLS["voltage"]])
                bus.angle = float(row[BUS_COLS["angle"]])
                bus.is_alive = bool(bus_alive_by_occ.get((b_idx, c_i), bus_alive_by_occ.get((b_idx, 0), False)))
                continue
            alive_members = [node for node in members if bool(getattr(node, "is_alive", False))]
            rep_node = alive_members[0] if alive_members else members[0]
            bus.voltage = float(getattr(rep_node, "voltage", 0.0) or 0.0)
            bus.angle = float(getattr(rep_node, "angle", 0.0) or 0.0)
            bus.is_alive = bool(alive_members)

        def copy_fields(devices, table_key, idx_col, fields, topology_key=None, columns=None):
            rows = self.result.get(table_key)
            if rows is None or len(rows) == 0:
                return
            dev_list = list(devices)
            if not dev_list:
                return
            _, alive_mask = alive_mask_for(table_key, topology_key, columns) if (topology_key is not None and columns is not None) else (None, None)
            if len(rows) == len(dev_list) and [int(getattr(d, "idx", -1)) for d in dev_list] == rows[:, idx_col].astype(np.int64).tolist():
                for pos_i, (dev, row) in enumerate(zip(dev_list, rows)):
                    for attr, col in fields:
                        val = float(row[col])
                        setattr(dev, attr, int(round(val)) if attr == "closed_status" else val)
                    if alive_mask is not None and pos_i < len(alive_mask):
                        dev.is_alive = bool(alive_mask[pos_i])
                return
            row_by_occ = {}
            alive_by_occ = {}
            occ_d = {}
            for pos_i, row in enumerate(rows):
                k_i = int(row[idx_col])
                c_i = occ_d.get(k_i, 0)
                row_by_occ[(k_i, c_i)] = row
                if alive_mask is not None and pos_i < len(alive_mask):
                    alive_by_occ[(k_i, c_i)] = bool(alive_mask[pos_i])
                occ_d[k_i] = c_i + 1
            seen_d = {}
            for dev in dev_list:
                d_idx = int(getattr(dev, "idx", -1))
                c_i = seen_d.get(d_idx, 0)
                seen_d[d_idx] = c_i + 1
                key_occ = (d_idx, c_i)
                row = row_by_occ.get(key_occ)
                if row is None:
                    key_occ = (d_idx, 0)
                    row = row_by_occ.get(key_occ)
                if row is None:
                    continue
                for attr, col in fields:
                    val = float(row[col])
                    setattr(dev, attr, int(round(val)) if attr == "closed_status" else val)
                if alive_mask is not None:
                    dev.is_alive = bool(alive_by_occ.get(key_occ, False))

        copy_fields(
            getattr(network, "generators", []),
            "gen",
            GEN_COLS["idx"],
            (("p", GEN_COLS["p"]), ("q", GEN_COLS["q"]), ("current", GEN_COLS["current"])),
            "gen",
            GEN_COLS,
        )
        copy_fields(
            getattr(network, "loads", []),
            "load",
            LOAD_COLS["idx"],
            (("p", LOAD_COLS["p"]), ("q", LOAD_COLS["q"]), ("current", LOAD_COLS["current"])),
            "load",
            LOAD_COLS,
        )
        copy_fields(
            getattr(network, "shunt_compensators", []),
            "shunt",
            SHUNT_COLS["idx"],
            (("p", SHUNT_COLS["p"]), ("q", SHUNT_COLS["q"]), ("current", SHUNT_COLS["current"])),
            "shunt",
            SHUNT_COLS,
        )
        copy_fields(
            getattr(network, "branches", []),
            "branch",
            BRANCH_COLS["idx"],
            (
                ("i_p", BRANCH_COLS["i_p"]),
                ("i_q", BRANCH_COLS["i_q"]),
                ("i_c", BRANCH_COLS["i_c"]),
                ("j_p", BRANCH_COLS["j_p"]),
                ("j_q", BRANCH_COLS["j_q"]),
                ("j_c", BRANCH_COLS["j_c"]),
            ),
            "branch",
            BRANCH_COLS,
        )
        copy_fields(
            getattr(network, "transformers", []),
            "transformer",
            TRANSFORMER_COLS["idx"],
            (
                ("i_p", TRANSFORMER_COLS["i_p"]),
                ("i_q", TRANSFORMER_COLS["i_q"]),
                ("i_c", TRANSFORMER_COLS["i_c"]),
                ("j_p", TRANSFORMER_COLS["j_p"]),
                ("j_q", TRANSFORMER_COLS["j_q"]),
                ("j_c", TRANSFORMER_COLS["j_c"]),
            ),
            "transformer",
            TRANSFORMER_COLS,
        )
        copy_fields(
            getattr(network, "three_winding_transformers", []),
            "three_winding_transformer",
            THREE_WINDING_TRANSFORMER_COLS["idx"],
            tuple(
                (attr, THREE_WINDING_TRANSFORMER_COLS[attr])
                for attr in ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c", "k_p", "k_q", "k_c")
            ),
            "three_winding_transformer",
            THREE_WINDING_TRANSFORMER_COLS,
        )
        copy_fields(
            getattr(network, "zero_branches", []),
            "zero_branch",
            ZERO_BRANCH_COLS["idx"],
            (("p", ZERO_BRANCH_COLS["p"]), ("q", ZERO_BRANCH_COLS["q"]), ("current", ZERO_BRANCH_COLS["current"])),
            "zero_branch",
            ZERO_BRANCH_COLS,
        )
        copy_fields(
            getattr(network, "switches", []),
            "switch",
            SWITCH_COLS["idx"],
            (
                ("p", SWITCH_COLS["p"]),
                ("q", SWITCH_COLS["q"]),
                ("current", SWITCH_COLS["current"]),
                ("closed_status", SWITCH_COLS["closed_status"]),
            ),
            "switch",
            SWITCH_COLS,
        )
        copy_fields(
            getattr(network, "breakers", []),
            "break",
            SWITCH_COLS["idx"],
            (
                ("p", SWITCH_COLS["p"]),
                ("q", SWITCH_COLS["q"]),
                ("current", SWITCH_COLS["current"]),
                ("closed_status", SWITCH_COLS["closed_status"]),
            ),
            "break",
            BREAK_COLS,
        )
        copy_fields(
            getattr(network, "acac_converters", []),
            "acac",
            ACAC_COLS["idx"],
            (
                ("i_p", ACAC_COLS["i_p"]),
                ("i_q", ACAC_COLS["i_q"]),
                ("i_i", ACAC_COLS["i_i"]),
                ("i_c", ACAC_COLS["i_i"]),
                ("j_p", ACAC_COLS["j_p"]),
                ("j_q", ACAC_COLS["j_q"]),
                ("j_i", ACAC_COLS["j_i"]),
                ("j_c", ACAC_COLS["j_i"]),
            ),
            "acac",
            ACAC_COLS,
        )

    def _write_ppc_result_to_network(self) -> None:
        self.write_array_result_to_network()

    def _acac_node_power_injections(self, acac=None):
        p = np.zeros(self.N, dtype=np.float64)
        q = np.zeros(self.N, dtype=np.float64)
        if self.N_acac == 0:
            return p, q
        state = self._acac_state_view(self.x) if acac is None else acac
        p += np.bincount(self.acac_i_pos, weights=state[:, 0], minlength=self.N)
        q += np.bincount(self.acac_i_pos, weights=state[:, 1], minlength=self.N)
        p += np.bincount(self.acac_j_pos, weights=state[:, 2], minlength=self.N)
        q += np.bincount(self.acac_j_pos, weights=state[:, 3], minlength=self.N)
        return p, q

    def _validate_summary_state(self, x):
        # 精简输出跳过设备表回写，仍需检查未进入牛顿残差的平衡节点注入。
        dp, dq = self._calc_power_balance(*self._extract_state_vars(x))
        require_finite_lf_values("AC", state=x, P_balance=dp, Q_balance=dq)

    def _write_back_ppc(self):
        """Write array-mode results to self.result without mutating the input ppc."""
        # ``summary`` and ``none`` never expose device result tables.  Keep the
        # compatibility call to this method, but avoid copying and rebuilding
        # every PPC table when only the state summary (or no result) is needed.
        if self.result_mode in {"summary", "none"}:
            if self.converged:
                self._validate_summary_state(self.x)
            self.result = {}
            return
        if (
            self._state_x_obj is self.x
            and self._power_x_obj is self.x
            and self._last_Sbus is not None
        ):
            theta = self._cache['theta']
            V = self._cache['V']
            Vc = self._cache['Vc']
            phi_re = self.x[self.base_phi_re:self.base_phi_re + self.N_phi] if self.N_phi > 0 else self._empty_phi
            phi_im = self.x[self.base_phi_im:self.base_phi_im + self.N_phi] if self.N_phi > 0 else self._empty_phi
            S_y = self._last_Sbus
            P_load, Q_load = self._cache['P_load'], self._cache['Q_load']
            if P_load is None or Q_load is None:
                P_load, Q_load = self._calc_load_power(V)
        else:
            theta, V, phi_re, phi_im = self._extract_state_vars(self.x)
            Vc = self._cache['Vc']
            P_load, Q_load = self._calc_load_power(V)
            I_y = self.Y.dot(Vc)
            S_y = Vc * np.conj(I_y)
        if self.N_phi > 0 and self.zero_a.size:
            I_ab = (phi_re[self.zero_phi_a] - phi_re[self.zero_phi_b]) + 1j * (
                phi_im[self.zero_phi_a] - phi_im[self.zero_phi_b]
            )
            Sa = Vc[self.zero_a] * np.conj(I_ab)
            Sb = Vc[self.zero_b] * np.conj(-I_ab)
            P_zero = np.bincount(self.zero_a, weights=Sa.real, minlength=self.N)
            P_zero += np.bincount(self.zero_b, weights=Sb.real, minlength=self.N)
            Q_zero = np.bincount(self.zero_a, weights=Sa.imag, minlength=self.N)
            Q_zero += np.bincount(self.zero_b, weights=Sb.imag, minlength=self.N)
        else:
            I_ab = np.array([], dtype=np.complex128)
            P_zero = np.zeros(self.N, dtype=np.float64)
            Q_zero = np.zeros(self.N, dtype=np.float64)

        P_gen = S_y.real + P_zero + P_load
        Q_gen = S_y.imag + Q_zero + Q_load
        external_p = self._external_ac_p_injection
        external_q = self._external_ac_q_injection
        if external_p is not None:
            external_p = np.asarray(external_p, dtype=np.float64)
            if external_p.shape == P_gen.shape:
                P_gen = P_gen + external_p
        if external_q is not None:
            external_q = np.asarray(external_q, dtype=np.float64)
            if external_q.shape == Q_gen.shape:
                Q_gen = Q_gen + external_q
        acac_p, acac_q = self._acac_node_power_injections()
        P_gen = P_gen + acac_p
        Q_gen = Q_gen + acac_q

        bus = self.ppc["bus"].copy()
        if bus.size:
            bus[:, [BUS_COLS["voltage"], BUS_COLS["angle"]]] = 0.0
        bus[self.active_node_rows, BUS_COLS["voltage"]] = V[self.active_node_solver_pos]
        bus[self.active_node_rows, BUS_COLS["angle"]] = theta[self.active_node_solver_pos]
        for pos, node in enumerate(self.node_list):
            node.voltage = float(V[pos])
            node.angle = float(theta[pos])

        shunt = self.ppc["shunt"].copy()
        if shunt.size:
            shunt[:, [SHUNT_COLS["p"], SHUNT_COLS["q"], SHUNT_COLS["current"]]] = 0.0
        shunt_p = np.zeros(self.ppc_shunt_rows.size, dtype=np.float64)
        shunt_q = np.zeros(self.ppc_shunt_rows.size, dtype=np.float64)
        shunt_control_q = np.zeros(self.ppc_shunt_rows.size, dtype=np.float64)
        shunt_control = np.array([], dtype=np.int32)
        shunt_q_mask = np.array([], dtype=bool)
        shunt_v_mask = np.array([], dtype=bool)
        if self.ppc_shunt_rows.size:
            rows = self.ppc_shunt_rows
            vm = V[self.ppc_shunt_pos]
            vm2 = vm * vm
            shunt_control = shunt[rows, SHUNT_COLS["control_type"]].astype(np.int32, copy=False)
            g_set = shunt[rows, SHUNT_COLS["g_set"]]
            b_set = shunt[rows, SHUNT_COLS["b_set"]]
            admittance_control = (shunt_control == SHUNT_B) | (shunt_control == SHUNT_Z)
            admittance_p_mask = admittance_control | (g_set != 0.0)
            admittance_p = np.zeros(rows.size, dtype=np.float64)
            admittance_q = np.zeros(rows.size, dtype=np.float64)
            admittance_p[admittance_p_mask] = vm2[admittance_p_mask] * g_set[admittance_p_mask]
            # 仅纯导纳型 (SHUNT_B/SHUNT_Z) 并入 b_set，SHUNT_Q/SHUNT_V 绝不叠加 b_set，与 Y_bus 装配口径严格一致
            admittance_q[admittance_control] = -vm2[admittance_control] * b_set[admittance_control]

            shunt_p[admittance_control] = admittance_p[admittance_control]
            shunt_q[admittance_control] = admittance_q[admittance_control]

            injection_control = ~admittance_control
            # SHUNT_Q/SHUNT_V 的 g_set 在 Y 矩阵中同样作为正电导并入（消耗有功 +V^2*g_set > 0），
            # 统一保持消耗为正口径与 SHUNT_B/SHUNT_Z 及网损汇总 print_ac_result 严格自洽
            shunt_p[injection_control] = admittance_p[injection_control]
            shunt_q_mask = shunt_control == SHUNT_Q
            shunt_v_mask = shunt_control == SHUNT_V
            shunt_control_q[shunt_q_mask] = shunt[rows[shunt_q_mask], SHUNT_COLS["q_set"]]
            shunt_q[injection_control] = 0.0

        gen = self.ppc["gen"].copy()
        slack_v_sum = np.zeros(self.N, dtype=np.float64)
        slack_v_count = np.zeros(self.N, dtype=np.int32)
        if gen.size:
            gen[:, [GEN_COLS["p"], GEN_COLS["q"], GEN_COLS["current"]]] = 0.0
        has_shunt_v = bool(np.any(shunt_v_mask))
        if self.ppc_gen_rows.size or has_shunt_v:
            fixed_shunt_q = (
                np.bincount(
                    self.ppc_shunt_pos[shunt_q_mask],
                    weights=shunt_control_q[shunt_q_mask],
                    minlength=self.N,
                )
                if np.any(shunt_q_mask)
                else np.zeros(self.N, dtype=np.float64)
            )
            shunt_count = np.count_nonzero(shunt_v_mask)
            if self.ppc_gen_rows.size:
                live_gen = gen[self.ppc_gen_rows]
                controls = self.ppc_gen_control
                slack_mask = (controls == CTRL_SLACK) | self.ppc_auto_slack_mask
                pv_mask = controls == CTRL_PV
                pq_mask = (controls == CTRL_PQ) | (controls == CTRL_P)
                gen_p = np.zeros(self.ppc_gen_rows.size, dtype=np.float64)
                gen_q = np.zeros(self.ppc_gen_rows.size, dtype=np.float64)
                if np.any(pq_mask):
                    gen_p[pq_mask] = live_gen[pq_mask, GEN_COLS["p_set"]]
                    gen_q[pq_mask] = live_gen[pq_mask, GEN_COLS["q_set"]]
                if np.any(pv_mask):
                    gen_p[pv_mask] = live_gen[pv_mask, GEN_COLS["p_set"]]
                # Group participants once instead of scanning every device for each bus.
                voltage_gen = slack_mask | pv_mask
                fixed_gen_q = np.bincount(
                    self.ppc_gen_pos[~voltage_gen], weights=gen_q[~voltage_gen], minlength=self.N,
                )
                gen_count = np.count_nonzero(voltage_gen)
                allocated_q = allocate_grouped_residual(
                    np.r_[self.ppc_gen_pos[voltage_gen], self.ppc_shunt_pos[shunt_v_mask]],
                    np.r_[live_gen[voltage_gen, GEN_COLS["q_set"]],
                          shunt[self.ppc_shunt_rows[shunt_v_mask], SHUNT_COLS["q_set"]]],
                    Q_gen - fixed_gen_q - fixed_shunt_q,
                    lower=np.r_[self.ppc_gen_q_min[voltage_gen], np.full(shunt_count, -np.inf)],
                    upper=np.r_[self.ppc_gen_q_max[voltage_gen], np.full(shunt_count, np.inf)],
                )
                gen_q[voltage_gen] = allocated_q[:gen_count]
                if shunt_count:
                    shunt_control_q[shunt_v_mask] = allocated_q[gen_count:]
                fixed_gen_p = np.bincount(
                    self.ppc_gen_pos[~slack_mask], weights=gen_p[~slack_mask], minlength=self.N,
                )
                gen_p[slack_mask] = allocate_grouped_residual(
                    self.ppc_gen_pos[slack_mask], live_gen[slack_mask, GEN_COLS["p_set"]],
                    P_gen - fixed_gen_p,
                    lower=self.ppc_gen_p_min[slack_mask],
                    upper=live_gen[slack_mask, GEN_COLS["p_max"]],
                    alpha=live_gen[slack_mask, GEN_COLS["alpha"]],
                )
                gen_v = V[self.ppc_gen_pos]
                gen_current = np.divide(
                    np.hypot(gen_p, gen_q),
                    gen_v,
                    out=np.zeros_like(gen_p),
                    where=gen_v > self.min_voltage,
                )
                gen[self.ppc_gen_rows, GEN_COLS["p"]] = gen_p
                gen[self.ppc_gen_rows, GEN_COLS["q"]] = gen_q
                gen[self.ppc_gen_rows, GEN_COLS["current"]] = gen_current
            elif shunt_count:
                # 无在运发电机（如 DCAC/ACAC 构网孤岛）时独立为 SHUNT_V 定压补偿器分摊节点无功缺额
                shunt_control_q[shunt_v_mask] = allocate_grouped_residual(
                    self.ppc_shunt_pos[shunt_v_mask],
                    shunt[self.ppc_shunt_rows[shunt_v_mask], SHUNT_COLS["q_set"]],
                    Q_gen - fixed_shunt_q,
                    lower=np.full(shunt_count, -np.inf),
                    upper=np.full(shunt_count, np.inf),
                )

        load = self.ppc["load"].copy()
        if load.size:
            load[:, [LOAD_COLS["p"], LOAD_COLS["q"], LOAD_COLS["current"]]] = 0.0
        if self.ppc_load_rows.size:
            vm = V[self.ppc_load_pos]
            load_p = self.load_pv0 + self.load_pv1 * vm + self.load_pv2 * vm ** 2
            load_q = self.load_qv0 + self.load_qv1 * vm + self.load_qv2 * vm ** 2
            load_current = np.divide(
                np.hypot(load_p, load_q),
                vm,
                out=np.zeros_like(load_p),
                where=vm > self.min_voltage,
            )
            load[self.ppc_load_rows, LOAD_COLS["p"]] = load_p
            load[self.ppc_load_rows, LOAD_COLS["q"]] = load_q
            load[self.ppc_load_rows, LOAD_COLS["current"]] = load_current

        if self.ppc_shunt_rows.size:
            rows = self.ppc_shunt_rows
            vm = V[self.ppc_shunt_pos]
            injection_control = (shunt_control == SHUNT_Q) | (shunt_control == SHUNT_V)
            shunt_q[injection_control] += shunt_control_q[injection_control]
            current = np.divide(
                np.hypot(shunt_p, shunt_q),
                vm,
                out=np.zeros_like(shunt_p),
                where=vm > self.min_voltage,
            )
            shunt[rows, SHUNT_COLS["p"]] = shunt_p
            shunt[rows, SHUNT_COLS["q"]] = shunt_q
            shunt[rows, SHUNT_COLS["current"]] = current

        branch = self.ppc["branch"].copy()
        if branch.size:
            branch[:, [
                BRANCH_COLS["i_p"],
                BRANCH_COLS["i_q"],
                BRANCH_COLS["i_c"],
                BRANCH_COLS["j_p"],
                BRANCH_COLS["j_q"],
                BRANCH_COLS["j_c"],
            ]] = 0.0
        if self.ppc_branch_rows.size:
            Vi = Vc[self.branch_i]
            Vj = Vc[self.branch_j]
            I_ij = self.branch_yff * Vi + self.branch_yft * Vj
            I_ji = self.branch_ytf * Vi + self.branch_ytt * Vj
            S_ij = Vi * np.conj(I_ij)
            S_ji = Vj * np.conj(I_ji)
            rows = self.ppc_branch_rows
            branch[rows, BRANCH_COLS["i_p"]] = S_ij.real
            branch[rows, BRANCH_COLS["i_q"]] = S_ij.imag
            branch[rows, BRANCH_COLS["i_c"]] = np.abs(I_ij)
            branch[rows, BRANCH_COLS["j_p"]] = S_ji.real
            branch[rows, BRANCH_COLS["j_q"]] = S_ji.imag
            branch[rows, BRANCH_COLS["j_c"]] = np.abs(I_ji)

        transformer = self.ppc["transformer"].copy()
        if transformer.size:
            transformer[:, [
                TRANSFORMER_COLS["i_p"],
                TRANSFORMER_COLS["i_q"],
                TRANSFORMER_COLS["i_c"],
                TRANSFORMER_COLS["j_p"],
                TRANSFORMER_COLS["j_q"],
                TRANSFORMER_COLS["j_c"],
            ]] = 0.0
        if self.ppc_transformer_rows.size:
            Vi = Vc[self.transformer_i]
            Vj = Vc[self.transformer_j]
            I_ij = self.transformer_yff * Vi + self.transformer_yft * Vj
            I_ji = self.transformer_ytf * Vi + self.transformer_ytt * Vj
            S_ij = Vi * np.conj(I_ij)
            S_ji = Vj * np.conj(I_ji)
            rows = self.ppc_transformer_rows
            transformer[rows, TRANSFORMER_COLS["i_p"]] = S_ij.real
            transformer[rows, TRANSFORMER_COLS["i_q"]] = S_ij.imag
            transformer[rows, TRANSFORMER_COLS["i_c"]] = np.abs(I_ij)
            transformer[rows, TRANSFORMER_COLS["j_p"]] = S_ji.real
            transformer[rows, TRANSFORMER_COLS["j_q"]] = S_ji.imag
            transformer[rows, TRANSFORMER_COLS["j_c"]] = np.abs(I_ji)

        three_winding_transformer = self.ppc.get(
            "three_winding_transformer",
            np.zeros((0, len(THREE_WINDING_TRANSFORMER_COLS)), dtype=np.float64),
        ).copy()
        cols3 = THREE_WINDING_TRANSFORMER_COLS
        three_result_cols = [
            cols3[attr]
            for attr in ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c", "k_p", "k_q", "k_c")
        ]
        if three_winding_transformer.size:
            three_winding_transformer[:, three_result_cols] = 0.0
        if self.ppc_three_winding_transformer_rows.size:
            rows = self.ppc_three_winding_transformer_rows
            terminal_pos = np.column_stack(
                (
                    self.three_winding_transformer_i,
                    self.three_winding_transformer_j,
                    self.three_winding_transformer_k,
                )
            )
            terminal_voltage = Vc[terminal_pos]
            terminal_current = np.einsum(
                "nij,nj->ni",
                self.three_winding_transformer_y,
                terminal_voltage,
            )
            terminal_power = terminal_voltage * np.conj(terminal_current)
            for terminal_pos_idx, terminal in enumerate(("i", "j", "k")):
                three_winding_transformer[rows, cols3[f"{terminal}_p"]] = terminal_power[:, terminal_pos_idx].real
                three_winding_transformer[rows, cols3[f"{terminal}_q"]] = terminal_power[:, terminal_pos_idx].imag
                three_winding_transformer[rows, cols3[f"{terminal}_c"]] = np.abs(
                    terminal_current[:, terminal_pos_idx]
                )

        zero_branch = self.ppc["zero_branch"].copy()
        switch = finalize_lf_closed_status_results(self.ppc["switch"].copy(), SWITCH_COLS)
        breaker = finalize_lf_closed_status_results(
            self.ppc.get(
                "break",
                np.zeros((0, len(SWITCH_COLS)), dtype=np.float64),
            ).copy(),
            SWITCH_COLS,
        )
        if zero_branch.size:
            zero_branch[:, [
                ZERO_BRANCH_COLS["p"],
                ZERO_BRANCH_COLS["q"],
                ZERO_BRANCH_COLS["current"],
            ]] = 0.0
        if switch.size:
            switch[:, [SWITCH_COLS["p"], SWITCH_COLS["q"], SWITCH_COLS["current"]]] = 0.0
        if breaker.size:
            breaker[:, [SWITCH_COLS["p"], SWITCH_COLS["q"], SWITCH_COLS["current"]]] = 0.0
        if self.zero_idx.size and I_ab.size:
            s_from = Vc[self.zero_a] * np.conj(I_ab)
            i_abs = np.abs(I_ab)
            for edge_code, table, p_col, q_col, c_col in (
                (0, zero_branch, ZERO_BRANCH_COLS["p"], ZERO_BRANCH_COLS["q"], ZERO_BRANCH_COLS["current"]),
                (2, breaker, SWITCH_COLS["p"], SWITCH_COLS["q"], SWITCH_COLS["current"]),
                (1, switch, SWITCH_COLS["p"], SWITCH_COLS["q"], SWITCH_COLS["current"]),
            ):
                mask = self.zero_type == edge_code
                if np.any(mask):
                    dev_rows = self.zero_idx[mask]
                    table[dev_rows, p_col] = s_from.real[mask]
                    table[dev_rows, q_col] = s_from.imag[mask]
                    table[dev_rows, c_col] = i_abs[mask]
            # 将按零阻抗求解的小阻抗交流线路 (edge_code=3) 精准回填至原 branch 表
            br_zero_mask = self.zero_type == 3
            if np.any(br_zero_mask):
                dev_rows = self.zero_idx[br_zero_mask]
                vi = Vc[self.zero_a[br_zero_mask]]
                vj = Vc[self.zero_b[br_zero_mask]]
                i_series = I_ab[br_zero_mask]
                b_sh = branch[dev_rows, BRANCH_COLS["b"]]
                i_from = i_series + 0.5j * b_sh * vi
                i_to = -i_series + 0.5j * b_sh * vj
                s_ij = vi * np.conj(i_from)
                s_ji = vj * np.conj(i_to)
                branch[dev_rows, BRANCH_COLS["i_p"]] = s_ij.real
                branch[dev_rows, BRANCH_COLS["i_q"]] = s_ij.imag
                branch[dev_rows, BRANCH_COLS["i_c"]] = np.abs(i_from)
                branch[dev_rows, BRANCH_COLS["j_p"]] = s_ji.real
                branch[dev_rows, BRANCH_COLS["j_q"]] = s_ji.imag
                branch[dev_rows, BRANCH_COLS["j_c"]] = np.abs(i_to)
            # 将按零阻抗求解的单位变比零移相小阻抗变压器 (edge_code=4) 精准回填至原 transformer 表
            tr_zero_mask = self.zero_type == 4
            if np.any(tr_zero_mask):
                dev_rows = self.zero_idx[tr_zero_mask]
                vi = Vc[self.zero_a[tr_zero_mask]]
                vj = Vc[self.zero_b[tr_zero_mask]]
                i_series = I_ab[tr_zero_mask]
                y_sh = (
                    transformer[dev_rows, TRANSFORMER_COLS["gt"]]
                    + 1j * transformer[dev_rows, TRANSFORMER_COLS["bt"]]
                )
                i_from = i_series + y_sh * vi
                i_to = -i_series
                s_ij = vi * np.conj(i_from)
                s_ji = vj * np.conj(i_to)
                transformer[dev_rows, TRANSFORMER_COLS["i_p"]] = s_ij.real
                transformer[dev_rows, TRANSFORMER_COLS["i_q"]] = s_ij.imag
                transformer[dev_rows, TRANSFORMER_COLS["i_c"]] = np.abs(i_from)
                transformer[dev_rows, TRANSFORMER_COLS["j_p"]] = s_ji.real
                transformer[dev_rows, TRANSFORMER_COLS["j_q"]] = s_ji.imag
                transformer[dev_rows, TRANSFORMER_COLS["j_c"]] = np.abs(i_to)

        acac = self.ppc.get("acac", np.zeros((0, len(ACAC_COLS)), dtype=np.float64)).copy()
        result_columns = [
            ACAC_COLS[name]
            for name in ("i_p", "i_q", "j_p", "j_q", "i_i", "j_i")
        ]
        if acac.size:
            acac[:, result_columns] = 0.0
        if self.N_acac:
            state = self._acac_state_view(self.x)
            vi = V[self.acac_i_pos]
            vj = V[self.acac_j_pos]
            i_current = np.divide(
                np.hypot(state[:, 0], state[:, 1]),
                vi,
                out=np.zeros(self.N_acac, dtype=np.float64),
                where=np.abs(vi) > self.min_voltage,
            )
            j_current = np.divide(
                np.hypot(state[:, 2], state[:, 3]),
                vj,
                out=np.zeros(self.N_acac, dtype=np.float64),
                where=np.abs(vj) > self.min_voltage,
            )
            rows = self.acac_row_pos
            acac[rows, ACAC_COLS["i_p"]] = state[:, 0]
            acac[rows, ACAC_COLS["i_q"]] = state[:, 1]
            acac[rows, ACAC_COLS["j_p"]] = state[:, 2]
            acac[rows, ACAC_COLS["j_q"]] = state[:, 3]
            acac[rows, ACAC_COLS["i_i"]] = i_current
            acac[rows, ACAC_COLS["j_i"]] = j_current

        # 反算并回填因拓扑缩并或同超级母线冗余被剔除出 zero_edges 的闭合零阻抗支路/开关/断路器潮流，
        # 确保 N-1 安全分析可检测站内母联开关与断路器过载越限。
        self._backfill_collapsed_ac_zero_edges(
            bus=bus,
            gen=gen,
            load=load,
            shunt=shunt,
            branch=branch,
            transformer=transformer,
            three_winding_transformer=three_winding_transformer,
            zero_branch=zero_branch,
            switch=switch,
            breaker=breaker,
            acac=acac,
        )

        if self.converged:
            require_finite_lf_values(
                "AC", state=self.x, gen_p=gen[:, GEN_COLS["p"]], gen_q=gen[:, GEN_COLS["q"]],
                load_p=load[:, LOAD_COLS["p"]], load_q=load[:, LOAD_COLS["q"]],
            )
        self.result = {
            "bus": bus,
            "gen": gen,
            "load": load,
            "shunt": shunt,
            "branch": branch,
            "transformer": transformer,
            "three_winding_transformer": three_winding_transformer,
            "zero_branch": zero_branch,
            "switch": switch,
            "break": breaker,
            "acac": acac,
        }

    def _backfill_collapsed_ac_zero_edges(
        self,
        *,
        bus: np.ndarray,
        gen: np.ndarray,
        load: np.ndarray,
        shunt: np.ndarray,
        branch: np.ndarray,
        transformer: np.ndarray,
        three_winding_transformer: np.ndarray,
        zero_branch: np.ndarray,
        switch: np.ndarray,
        breaker: np.ndarray,
        acac: np.ndarray,
    ) -> None:
        """为缩并至同求解器母线或未入零阻方程组的闭合零阻抗支路/开关/断路器反算精确 KCL 潮流。"""
        n_bus = int(bus.shape[0])
        if n_bus == 0:
            return
        active_bus = np.zeros(n_bus, dtype=bool)
        if self.active_node_rows.size:
            active_bus[self.active_node_rows] = True

        solved_by_type = {0: set(), 1: set(), 2: set(), 3: set(), 4: set()}
        if self.zero_idx.size and self.zero_type.size:
            for z_t, z_r in zip(self.zero_type.tolist(), self.zero_idx.tolist()):
                if z_t in solved_by_type:
                    solved_by_type[z_t].add(int(z_r))

        miss_type: list[int] = []
        miss_row: list[int] = []
        miss_u: list[int] = []
        miss_v: list[int] = []
        for edge_code, table, cols, req_closed in (
            (0, zero_branch, ZERO_BRANCH_COLS, False),
            (1, switch, SWITCH_COLS, True),
            (2, breaker, SWITCH_COLS, True),
        ):
            if table is None or not table.size:
                continue
            i_rows = self._ppc_node_rows(table[:, cols["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(table[:, cols["j_node"]], allow_missing=True)
            live = (table[:, cols["run_stat"]] == 1) & (i_rows >= 0) & (j_rows >= 0)
            if req_closed:
                live &= table[:, cols["closed_status"]] == 1
            if not np.any(live):
                continue
            solved_set = solved_by_type[edge_code]
            for r_idx in np.flatnonzero(live).tolist():
                if r_idx in solved_set:
                    continue
                u_r = int(i_rows[r_idx])
                v_r = int(j_rows[r_idx])
                if u_r == v_r or not (active_bus[u_r] and active_bus[v_r]):
                    continue
                miss_type.append(edge_code)
                miss_row.append(r_idx)
                miss_u.append(u_r)
                miss_v.append(v_r)
        # 纳入两端缩并至同超级母线的零/小阻线路 (edge_code=3) 与单位变比变压器 (edge_code=4)，与闭合开关联合分流
        collapsed_br_set: set[int] = set()
        collapsed_tr_set: set[int] = set()
        for edge_code, col_attr, tbl, cols, target_set in (
            (3, "_collapsed_zero_ac_branch_rows", branch, BRANCH_COLS, collapsed_br_set),
            (4, "_collapsed_zero_ac_transformer_rows", transformer, TRANSFORMER_COLS, collapsed_tr_set),
        ):
            col_rows = getattr(self, col_attr, None)
            if col_rows is None or len(col_rows) == 0 or tbl is None or not tbl.size:
                continue
            i_rows = self._ppc_node_rows(tbl[:, cols["i_node"]], allow_missing=True)
            j_rows = self._ppc_node_rows(tbl[:, cols["j_node"]], allow_missing=True)
            for r_idx in np.asarray(col_rows, dtype=np.int64).tolist():
                if r_idx < 0 or r_idx >= tbl.shape[0] or r_idx in solved_by_type[edge_code]:
                    continue
                if tbl[r_idx, cols["run_stat"]] != 1:
                    continue
                u_r = int(i_rows[r_idx])
                v_r = int(j_rows[r_idx])
                if u_r < 0 or v_r < 0 or not (active_bus[u_r] and active_bus[v_r]):
                    continue
                if u_r == v_r:
                    # 自环零/小阻线路或单位变比变压器无穿越功率 (sf=0)，但构阵时已将对地导纳计入导纳阵 Y；
                    # 直接写回对地功率与电流（不加入 skip_set，下文 s_net 汇总会自动扣除，防止污染同母线闭合开关 KCL）
                    vu_sl = float(bus[u_r, BUS_COLS["voltage"]])
                    if edge_code == 3:
                        b_sl = float(branch[r_idx, BRANCH_COLS["b"]])
                        s_end = -0.5j * b_sl * (vu_sl * vu_sl)
                        c_end = float(abs(s_end) / vu_sl) if vu_sl > self.min_voltage else 0.0
                        branch[r_idx, BRANCH_COLS["i_p"]] = float(s_end.real)
                        branch[r_idx, BRANCH_COLS["i_q"]] = float(s_end.imag)
                        branch[r_idx, BRANCH_COLS["j_p"]] = float(s_end.real)
                        branch[r_idx, BRANCH_COLS["j_q"]] = float(s_end.imag)
                        branch[r_idx, BRANCH_COLS["i_c"]] = c_end
                        branch[r_idx, BRANCH_COLS["j_c"]] = c_end
                    elif edge_code == 4:
                        gt_sl = float(transformer[r_idx, TRANSFORMER_COLS["gt"]])
                        bt_sl = float(transformer[r_idx, TRANSFORMER_COLS["bt"]])
                        s_i_sl = (gt_sl - 1j * bt_sl) * (vu_sl * vu_sl)
                        c_i_sl = float(abs(s_i_sl) / vu_sl) if vu_sl > self.min_voltage else 0.0
                        transformer[r_idx, TRANSFORMER_COLS["i_p"]] = float(s_i_sl.real)
                        transformer[r_idx, TRANSFORMER_COLS["i_q"]] = float(s_i_sl.imag)
                        transformer[r_idx, TRANSFORMER_COLS["j_p"]] = 0.0
                        transformer[r_idx, TRANSFORMER_COLS["j_q"]] = 0.0
                        transformer[r_idx, TRANSFORMER_COLS["i_c"]] = c_i_sl
                        transformer[r_idx, TRANSFORMER_COLS["j_c"]] = 0.0
                    continue
                target_set.add(r_idx)
                miss_type.append(edge_code)
                miss_row.append(r_idx)
                miss_u.append(u_r)
                miss_v.append(v_r)
        if not miss_row:
            return

        # 幂等清零本次待反算的缩并零阻边旧潮流列，避免多能耦合重调时残留旧值
        for ec, r_idx in zip(miss_type, miss_row):
            if ec == 0:
                zero_branch[r_idx, ZERO_BRANCH_COLS["p"]] = 0.0
                zero_branch[r_idx, ZERO_BRANCH_COLS["q"]] = 0.0
                zero_branch[r_idx, ZERO_BRANCH_COLS["current"]] = 0.0
            elif ec == 1:
                switch[r_idx, SWITCH_COLS["p"]] = 0.0
                switch[r_idx, SWITCH_COLS["q"]] = 0.0
                switch[r_idx, SWITCH_COLS["current"]] = 0.0
            elif ec == 2:
                breaker[r_idx, SWITCH_COLS["p"]] = 0.0
                breaker[r_idx, SWITCH_COLS["q"]] = 0.0
                breaker[r_idx, SWITCH_COLS["current"]] = 0.0
            elif ec == 3:
                branch[r_idx, BRANCH_COLS["i_p"]] = 0.0
                branch[r_idx, BRANCH_COLS["i_q"]] = 0.0
                branch[r_idx, BRANCH_COLS["j_p"]] = 0.0
                branch[r_idx, BRANCH_COLS["j_q"]] = 0.0
                branch[r_idx, BRANCH_COLS["i_c"]] = 0.0
                branch[r_idx, BRANCH_COLS["j_c"]] = 0.0
            elif ec == 4:
                transformer[r_idx, TRANSFORMER_COLS["i_p"]] = 0.0
                transformer[r_idx, TRANSFORMER_COLS["i_q"]] = 0.0
                transformer[r_idx, TRANSFORMER_COLS["j_p"]] = 0.0
                transformer[r_idx, TRANSFORMER_COLS["j_q"]] = 0.0
                transformer[r_idx, TRANSFORMER_COLS["i_c"]] = 0.0
                transformer[r_idx, TRANSFORMER_COLS["j_c"]] = 0.0

        # 统计各原始物理节点向闭合零阻抗子网净注入的复功率 S_net = S_gen - S_load - S_consume - S_out
        s_net = np.zeros(n_bus, dtype=np.complex128)
        if gen.size and self.ppc_gen_rows.size:
            g_rows = self._ppc_node_rows(gen[self.ppc_gen_rows, GEN_COLS["node"]], allow_missing=True)
            ok = (g_rows >= 0) & (g_rows < n_bus)
            if np.any(ok):
                gr_ok = self.ppc_gen_rows[ok]
                np.add.at(s_net, g_rows[ok], gen[gr_ok, GEN_COLS["p"]] + 1j * gen[gr_ok, GEN_COLS["q"]])
        if load.size and self.ppc_load_rows.size:
            l_rows = self._ppc_node_rows(load[self.ppc_load_rows, LOAD_COLS["node"]], allow_missing=True)
            ok = (l_rows >= 0) & (l_rows < n_bus)
            if np.any(ok):
                lr_ok = self.ppc_load_rows[ok]
                np.add.at(s_net, l_rows[ok], -(load[lr_ok, LOAD_COLS["p"]] + 1j * load[lr_ok, LOAD_COLS["q"]]))
        if shunt.size and self.ppc_shunt_rows.size:
            sh_rows = self._ppc_node_rows(shunt[self.ppc_shunt_rows, SHUNT_COLS["node"]], allow_missing=True)
            ok = (sh_rows >= 0) & (sh_rows < n_bus)
            if np.any(ok):
                sr_ok = self.ppc_shunt_rows[ok]
                sh_ctrl = shunt[sr_ok, SHUNT_COLS["control_type"]].astype(np.int32, copy=False)
                is_adm = (sh_ctrl == SHUNT_B) | (sh_ctrl == SHUNT_Z)
                sp = shunt[sr_ok, SHUNT_COLS["p"]]
                sq = shunt[sr_ok, SHUNT_COLS["q"]]
                # 导纳型 shunt_p/q 为消耗；SHUNT_Q/V 的 shunt_p 为消耗、shunt_q 为发出注入
                s_sh = -sp + 1j * np.where(is_adm, -sq, sq)
                np.add.at(s_net, sh_rows[ok], s_sh)
        for tbl, cols, skip_set in (
            (branch, BRANCH_COLS, collapsed_br_set),
            (transformer, TRANSFORMER_COLS, collapsed_tr_set),
        ):
            if tbl is None or not tbl.size:
                continue
            live_e = tbl[:, cols["run_stat"]] == 1
            if skip_set:
                live_e = live_e.copy()
                for c_r in skip_set:
                    live_e[c_r] = False
            if not np.any(live_e):
                continue
            er = np.flatnonzero(live_e)
            ir = self._ppc_node_rows(tbl[er, cols["i_node"]], allow_missing=True)
            jr = self._ppc_node_rows(tbl[er, cols["j_node"]], allow_missing=True)
            oki = (ir >= 0) & (ir < n_bus)
            okj = (jr >= 0) & (jr < n_bus)
            if np.any(oki):
                np.add.at(s_net, ir[oki], -(tbl[er[oki], cols["i_p"]] + 1j * tbl[er[oki], cols["i_q"]]))
            if np.any(okj):
                np.add.at(s_net, jr[okj], -(tbl[er[okj], cols["j_p"]] + 1j * tbl[er[okj], cols["j_q"]]))
        # 缩并零/小阻线路的对地充电电纳 b/2 与单位变比变压器的励磁导纳 gt+j*bt 已计入主潮流导纳，在此扣除其对节点净注入
        for ec, r_idx, u_r, v_r in zip(miss_type, miss_row, miss_u, miss_v):
            if ec == 3:
                b_val = float(branch[r_idx, BRANCH_COLS["b"]])
                if abs(b_val) > 1e-12:
                    s_net[u_r] += 0.5j * b_val * (float(bus[u_r, BUS_COLS["voltage"]]) ** 2)
                    s_net[v_r] += 0.5j * b_val * (float(bus[v_r, BUS_COLS["voltage"]]) ** 2)
            elif ec == 4:
                gt_val = float(transformer[r_idx, TRANSFORMER_COLS["gt"]])
                bt_val = float(transformer[r_idx, TRANSFORMER_COLS["bt"]])
                if abs(gt_val) > 1e-12 or abs(bt_val) > 1e-12:
                    s_net[u_r] -= (gt_val - 1j * bt_val) * (float(bus[u_r, BUS_COLS["voltage"]]) ** 2)
        if three_winding_transformer is not None and three_winding_transformer.size:
            cols3 = THREE_WINDING_TRANSFORMER_COLS
            live_3 = three_winding_transformer[:, cols3["run_stat"]] == 1
            if np.any(live_3):
                er3 = np.flatnonzero(live_3)
                for term in ("i", "j", "k"):
                    tr = self._ppc_node_rows(three_winding_transformer[er3, cols3[f"{term}_node"]], allow_missing=True)
                    okt = (tr >= 0) & (tr < n_bus)
                    if np.any(okt):
                        np.add.at(
                            s_net,
                            tr[okt],
                            -(
                                three_winding_transformer[er3[okt], cols3[f"{term}_p"]]
                                + 1j * three_winding_transformer[er3[okt], cols3[f"{term}_q"]]
                            ),
                        )
        if acac is not None and acac.size and self.N_acac:
            ar = self.acac_row_pos
            ir = self._ppc_node_rows(acac[ar, ACAC_COLS["i_node"]], allow_missing=True)
            jr = self._ppc_node_rows(acac[ar, ACAC_COLS["j_node"]], allow_missing=True)
            oki = (ir >= 0) & (ir < n_bus)
            okj = (jr >= 0) & (jr < n_bus)
            if np.any(oki):
                np.add.at(s_net, ir[oki], -(acac[ar[oki], ACAC_COLS["i_p"]] + 1j * acac[ar[oki], ACAC_COLS["i_q"]]))
            if np.any(okj):
                np.add.at(s_net, jr[okj], -(acac[ar[okj], ACAC_COLS["j_p"]] + 1j * acac[ar[okj], ACAC_COLS["j_q"]]))
        # 计入已由外部混联换流器（如 DCAC）挂接在原始物理母线上的复功率
        ext_bus_p = self._external_ac_bus_p_injection
        ext_bus_q = self._external_ac_bus_q_injection
        if ext_bus_p is not None and ext_bus_q is not None:
            ep_arr = np.asarray(ext_bus_p, dtype=np.float64)
            eq_arr = np.asarray(ext_bus_q, dtype=np.float64)
            if ep_arr.size == n_bus and eq_arr.size == n_bus:
                s_net -= ep_arr + 1j * eq_arr
        # 计入已进入 zero_edges 并已解出的零阻抗边（edge_code 0/1/2）
        for edge_code, table, cols in (
            (0, zero_branch, ZERO_BRANCH_COLS),
            (1, switch, SWITCH_COLS),
            (2, breaker, SWITCH_COLS),
        ):
            solved_rows = solved_by_type[edge_code]
            if not solved_rows or table is None or not table.size:
                continue
            sr_arr = np.asarray(sorted(solved_rows), dtype=np.int64)
            ir = self._ppc_node_rows(table[sr_arr, cols["i_node"]], allow_missing=True)
            jr = self._ppc_node_rows(table[sr_arr, cols["j_node"]], allow_missing=True)
            s_z = table[sr_arr, cols["p"]] + 1j * table[sr_arr, cols["q"]]
            oki = (ir >= 0) & (ir < n_bus)
            okj = (jr >= 0) & (jr < n_bus)
            if np.any(oki):
                np.add.at(s_net, ir[oki], -s_z[oki])
            if np.any(okj):
                np.add.at(s_net, jr[okj], s_z[okj])

        from lfcore.common import solve_collapsed_zero_edge_flows

        u_arr = np.asarray(miss_u, dtype=np.int64)
        v_arr = np.asarray(miss_v, dtype=np.int64)
        s_flows = solve_collapsed_zero_edge_flows(u_arr, v_arr, s_net)
        vm_u = bus[u_arr, BUS_COLS["voltage"]]
        i_flows = np.divide(
            np.abs(s_flows),
            vm_u,
            out=np.zeros(s_flows.size, dtype=np.float64),
            where=vm_u > self.min_voltage,
        )
        tables_map = {
            0: (zero_branch, ZERO_BRANCH_COLS["p"], ZERO_BRANCH_COLS["q"], ZERO_BRANCH_COLS["current"]),
            1: (switch, SWITCH_COLS["p"], SWITCH_COLS["q"], SWITCH_COLS["current"]),
            2: (breaker, SWITCH_COLS["p"], SWITCH_COLS["q"], SWITCH_COLS["current"]),
        }
        for k_idx, (ec, r_idx, u_r, v_r) in enumerate(zip(miss_type, miss_row, miss_u, miss_v)):
            sf = s_flows[k_idx]
            if ec in tables_map:
                tbl, pc, qc, cc = tables_map[ec]
                tbl[r_idx, pc] = float(sf.real)
                tbl[r_idx, qc] = float(sf.imag)
                tbl[r_idx, cc] = float(i_flows[k_idx])
            elif ec == 3:
                b_val = float(branch[r_idx, BRANCH_COLS["b"]])
                vu_v = float(bus[u_r, BUS_COLS["voltage"]])
                vv_v = float(bus[v_r, BUS_COLS["voltage"]])
                s_ij = sf - 0.5j * b_val * (vu_v * vu_v)
                s_ji = -sf - 0.5j * b_val * (vv_v * vv_v)
                branch[r_idx, BRANCH_COLS["i_p"]] = float(s_ij.real)
                branch[r_idx, BRANCH_COLS["i_q"]] = float(s_ij.imag)
                branch[r_idx, BRANCH_COLS["j_p"]] = float(s_ji.real)
                branch[r_idx, BRANCH_COLS["j_q"]] = float(s_ji.imag)
                branch[r_idx, BRANCH_COLS["i_c"]] = float(abs(s_ij) / vu_v) if vu_v > self.min_voltage else 0.0
                branch[r_idx, BRANCH_COLS["j_c"]] = float(abs(s_ji) / vv_v) if vv_v > self.min_voltage else 0.0
            elif ec == 4:
                gt_val = float(transformer[r_idx, TRANSFORMER_COLS["gt"]])
                bt_val = float(transformer[r_idx, TRANSFORMER_COLS["bt"]])
                vu_v = float(bus[u_r, BUS_COLS["voltage"]])
                vv_v = float(bus[v_r, BUS_COLS["voltage"]])
                s_ij = sf + (gt_val - 1j * bt_val) * (vu_v * vu_v)
                s_ji = -sf
                transformer[r_idx, TRANSFORMER_COLS["i_p"]] = float(s_ij.real)
                transformer[r_idx, TRANSFORMER_COLS["i_q"]] = float(s_ij.imag)
                transformer[r_idx, TRANSFORMER_COLS["j_p"]] = float(s_ji.real)
                transformer[r_idx, TRANSFORMER_COLS["j_q"]] = float(s_ji.imag)
                transformer[r_idx, TRANSFORMER_COLS["i_c"]] = float(abs(s_ij) / vu_v) if vu_v > self.min_voltage else 0.0
                transformer[r_idx, TRANSFORMER_COLS["j_c"]] = float(abs(s_ji) / vv_v) if vv_v > self.min_voltage else 0.0

def print_ac_result(calc: ACPowerFlowCalc, rc: int) -> None:
    for isl in calc.skipped_islands:
        print(f"跳过岛屿 {isl.idx}: 无可用平衡节点或定电压源")

    def _names(key, count):
        values = calc.ppc.get(key)
        if values is None:
            return np.asarray([str(i) for i in range(count)], dtype=object)
        return values

    # 结果输出（精简）
    print("\n=== 潮流计算结果 ===")

    # 节点电压
    print("\n1. 节点电压 (pu):")
    bus = calc.result["bus"]
    bus_names = _names("bus_name", bus.shape[0])
    slack_node_ids = set(calc.ppc_node_idx[calc.node_type == AC_NODE_TYPE_SLACK].tolist())
    active_node_ids = set(calc.ppc_node_idx.tolist())
    for row, name in zip(bus, bus_names):
        node_idx = int(row[BUS_COLS["idx"]])
        flags = []
        if node_idx in slack_node_ids:
            flags.append("松弛节点")
        if node_idx not in active_node_ids:
            flags.append("未参与计算")
        suffix = f" ({', '.join(flags)})" if flags else ""
        print(
            f"   节点 {node_idx} {name}: "
            f"{row[BUS_COLS['voltage']]:.6f}  {row[BUS_COLS['angle']]:.6f}{suffix}"
        )

    # 支路信息
    branch = calc.result["branch"]
    branch_names = _names("branch_name", branch.shape[0])
    p_loss_br = float(np.sum(branch[:, BRANCH_COLS["i_p"]] + branch[:, BRANCH_COLS["j_p"]])) if branch.size else 0.0
    print("\n2. 支路信息:")
    for row, name in zip(branch, branch_names):
        loss = row[BRANCH_COLS["i_p"]] + row[BRANCH_COLS["j_p"]]
        print(f"   支路 {int(row[BRANCH_COLS['idx']])} {name} ({int(row[BRANCH_COLS['i_node']])}->{int(row[BRANCH_COLS['j_node']])}):")
        print(
            f"     送端功率: {row[BRANCH_COLS['i_p']]:.6f} + j {row[BRANCH_COLS['i_q']]:.6f} pu, "
            f"受端功率: {row[BRANCH_COLS['j_p']]:.6f} + j{row[BRANCH_COLS['j_q']]:.6f} pu"
        )
        print(f"     有功损耗: {loss:.6f} pu")

    # 变压器信息
    transformer = calc.result["transformer"]
    transformer_names = _names("transformer_name", transformer.shape[0])
    p_loss_tr = (
        float(np.sum(transformer[:, TRANSFORMER_COLS["i_p"]] + transformer[:, TRANSFORMER_COLS["j_p"]]))
        if transformer.size
        else 0.0
    )
    print("\n3. 变压器信息:")
    for row, name in zip(transformer, transformer_names):
        loss = row[TRANSFORMER_COLS["i_p"]] + row[TRANSFORMER_COLS["j_p"]]
        print(
            f"   变压器 {int(row[TRANSFORMER_COLS['idx']])} {name} "
            f"({int(row[TRANSFORMER_COLS['i_node']])}->{int(row[TRANSFORMER_COLS['j_node']])}):"
        )
        print(
            f"     送端功率: {row[TRANSFORMER_COLS['i_p']]:.6f} + j {row[TRANSFORMER_COLS['i_q']]:.6f} pu, "
            f"受端功率: {row[TRANSFORMER_COLS['j_p']]:.6f} + j{row[TRANSFORMER_COLS['j_q']]:.6f} pu"
        )
        print(f"     有功损耗: {loss:.6f} pu")

    three_winding_transformer = calc.result.get(
        "three_winding_transformer",
        np.zeros((0, len(THREE_WINDING_TRANSFORMER_COLS)), dtype=np.float64),
    )
    three_winding_names = _names(
        "three_winding_transformer_name",
        three_winding_transformer.shape[0],
    )
    p_loss_tr3 = (
        float(
            np.sum(
                three_winding_transformer[:, THREE_WINDING_TRANSFORMER_COLS["i_p"]]
                + three_winding_transformer[:, THREE_WINDING_TRANSFORMER_COLS["j_p"]]
                + three_winding_transformer[:, THREE_WINDING_TRANSFORMER_COLS["k_p"]]
            )
        )
        if three_winding_transformer.size
        else 0.0
    )
    print("\n3.1 三绕组主变信息:")
    for row, name in zip(three_winding_transformer, three_winding_names):
        cols3 = THREE_WINDING_TRANSFORMER_COLS
        loss = row[cols3["i_p"]] + row[cols3["j_p"]] + row[cols3["k_p"]]
        print(
            f"   三绕组主变 {int(row[cols3['idx']])} {name} "
            f"({int(row[cols3['i_node']])}/{int(row[cols3['j_node']])}/{int(row[cols3['k_node']])}):"
        )
        for terminal, label in (("i", "i端"), ("j", "j端"), ("k", "k端")):
            print(
                f"     {label}功率: {row[cols3[f'{terminal}_p']]:.6f} "
                f"+ j {row[cols3[f'{terminal}_q']]:.6f} pu, "
                f"电流: {row[cols3[f'{terminal}_c']]:.6f} pu"
            )
        print(f"     有功损耗: {loss:.6f} pu")

    # 其他设备信息
    zero_branch = calc.result["zero_branch"]
    zero_names = _names("zero_branch_name", zero_branch.shape[0])
    print("\n4. 零阻抗支路信息:")
    for row, name in zip(zero_branch, zero_names):
        print(
            f"   零阻抗支路 {int(row[ZERO_BRANCH_COLS['idx']])} {name}: "
            f"电流={row[ZERO_BRANCH_COLS['current']]:.6f} pu, "
            f"功率={row[ZERO_BRANCH_COLS['p']]:.6f} + j {row[ZERO_BRANCH_COLS['q']]:.6f} pu"
        )

    switch = calc.result["switch"]
    switch_names = _names("switch_name", switch.shape[0])
    print("\n5. 开关信息:")
    for row, name in zip(switch, switch_names):
        status = "闭合" if int(row[SWITCH_COLS["closed_status"]]) == 1 else "断开"
        print(
            f"   开关 {int(row[SWITCH_COLS['idx']])} {name} "
            f"(状态:{status}): 电流={row[SWITCH_COLS['current']]:.6f} pu"
        )

    breaker = calc.result["break"]
    breaker_names = _names("break_name", breaker.shape[0])
    if breaker.shape[0]:
        print("\n5.1 刀闸信息:")
        for row, name in zip(breaker, breaker_names):
            status = "闭合" if int(row[BREAK_COLS["closed_status"]]) == 1 else "断开"
            print(
                f"   刀闸 {int(row[BREAK_COLS['idx']])} {name} "
                f"(状态:{status}): 电流={row[BREAK_COLS['current']]:.6f} pu, "
                f"功率={row[BREAK_COLS['p']]:.6f} + j {row[BREAK_COLS['q']]:.6f} pu"
            )

    load = calc.result["load"]
    load_names = _names("load_name", load.shape[0])
    print("\n6. 负荷信息:")
    for row, name in zip(load, load_names):
        print(
            f"   负荷 {int(row[LOAD_COLS['idx']])} {name}: "
            f"消耗功率={row[LOAD_COLS['p']]:.6f} + j {row[LOAD_COLS['q']]:.6f} pu"
        )

    gen = calc.result["gen"]
    gen_names = _names("gen_name", gen.shape[0])
    print("\n7. 发电机信息:")
    for row, name in zip(gen, gen_names):
        print(
            f"   发电机 {int(row[GEN_COLS['idx']])} {name}: "
            f"送出功率={row[GEN_COLS['p']]:.6f} + j {row[GEN_COLS['q']]:.6f} pu"
        )

    # 收敛信息和功率平衡
    print("\n8. 计算收敛信息:")
    calc_scope = f"全网 (参与节点 {calc.N}/{bus.shape[0]})"
    print(
        f"   {calc_scope}: {'✓ 已收敛' if calc.converged else '✗ 未收敛'}, "
        f"返回码: {rc}, 迭代次数: {calc.iterations}, 最终残差: {calc.normF:.2e}"
    )

    total_gen_power = float(np.sum(gen[:, GEN_COLS["p"]])) if gen.size else 0.0
    total_load_power = float(np.sum(load[:, LOAD_COLS["p"]])) if load.size else 0.0
    total_loss = total_gen_power - total_load_power
    shunt = calc.result["shunt"]
    p_loss_gs = float(np.sum(shunt[:, SHUNT_COLS["p"]])) if shunt.size else 0.0
    print("\n9. 功率平衡校验:")
    print(f"   总发电功率: {total_gen_power:.6f} pu")
    print(f"   总负荷功率: {total_load_power:.6f} pu")
    print(
        f"   总网损: {total_loss:.6f} pu "
        f"(支路: {p_loss_br:.6f} pu, 双绕组主变: {p_loss_tr:.6f} pu, "
        f"三绕组主变: {p_loss_tr3:.6f} pu, 并联电导: {p_loss_gs:.6f} pu)"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AC power flow")
    parser.add_argument("file", nargs="?", default=str(model_file("ac", "ieee300.e")), help="AC E file path")
    parser.add_argument("--para", default=str(DEFAULT_LF_PARAMETER_FILE), help="Power-flow algorithm parameter file.")
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--min-voltage", type=float, default=None)
    parser.add_argument("--linear-solver", default="pyklu")
    parser.add_argument("--result-mode", choices=("full", "array", "summary", "none"), default="full")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ppc = load_ac_ppc_from_e_file(args.file)
    calc = ACPowerFlowCalc(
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
        print_ac_result(calc, rc)
    elif not args.quiet:
        print(f"收敛状态: {'已收敛' if calc.converged else '未收敛'}, iter={calc.iterations}, normF={calc.normF:.3e}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
