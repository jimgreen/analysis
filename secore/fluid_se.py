"""Shared sparse WLS state estimator for heat, gas, steam, and hydrogen networks."""

from __future__ import annotations

from collections import defaultdict
import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, diags, hstack as sp_hstack, issparse
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse.linalg import MatrixRankWarning, spsolve


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore", ROOT_DIR / "secore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from algorithm_parameters import (
    DEFAULT_SE_PARAMETER_FILE,
    StateEstimationParameters,
    load_se_parameters,
    resolve_adaptive_bad_data_caps,
    resolve_bad_data_limits,
    resolve_effective_pseudo_cap,
    resolve_severe_bad_data_burst_caps,
)
from lfcore.common import allocate_limited_residual
from model.fluid_model import FluidNetwork, GAIN_CONTROL, RATIO_CONTROL
from model.meas_array_model import build_meas_ppc_from_e_file, measurement_list_from_meas_ppc
from model.meas_model import (
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    MEAS_STATUS_REMOVED,
    BadDataItem,
    EstimateResult,
    Measurement,
    MeasurementList,
    MeasurementTable,
    ObservabilityResult,
    enrich_observability_transparency,
    TableBackedMeasurementList,
    measurement_from_table_row,
    measurement_table_bad_data_protected_mask,
    measurement_table_from_measurements,
    measurement_table_status_code,
)
from model.meas_type import (
    DEVICE_TYPE_CODES,
    MEAS_TYPE_CODES,
    MEAS_TYPE_PIPE_LAW,
    MEAS_TYPE_REG_LAW,
)
from secore.se_array_plan import concat_measurement_tables, measurement_table_take
from secore.se_bdr_engine import (
    build_bucketed_cauchy_secant_weights,
    build_fluid_physical_group_ids,
    detect_converged_residual_anomaly,
    extract_bound_factor,
    run_fast_bdr_screen_stage,
    run_general_hetero_dominance_gnc_screen,
    run_transactional_post_bdr_re_inclusion,
    try_scaled_woodbury_tail_warm_start,
)
from secore.se_math import (
    apply_falsifiable_scale_memory,
    build_canonical_csr_fast,
    new_bdr_scale_memory,
    AndersonAccelerator,
    NielsenTrustRegionController,
    projected_box_kkt_residual,
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    NormalEquationSolver,
    SEScaleProfile,
    build_equilibrated_superlu_factor,
    newton_lookahead_residual,
    bound_infeasibility_certificate_rows,
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    compute_active_column_degrees,
    compute_adaptive_bad_threshold,
    apply_potential_to_rate_noise_envelope,
    deleted_prediction_magnitude_proxy,
    compute_normalized_residuals_for_bad_data,
    compute_robust_outlier_norm_floor,
    compute_schweppe_gm_weights,
    decorrelate_bad_data_candidates_one_step,
    filter_batch_preserving_column_coverage,
    filter_batch_preserving_structural_rank,
    measurement_leverage_for_bad_data,
    partition_single_degree_critical_rows,
    robust_half_normal_scale,
    run_equilibrated_alm_manifold_projection,
    select_dominant_critical_outliers_for_reanchor,
    select_independent_bad_data_batch,
    solve_box_pinned_normal_equations,
    sparse_col_sq_sum,
    sparse_row_sq_sum,
    obj_id_key,
    tag_aat_operand_version,
    sparse_structural_rank,
    unanchored_potential_island_state_indices,
    unmask_pseudo_paired_gross_errors,
    warn_suppressed_exception,
)
from secore.se_wls_solver import (
    SolveFactorSnapshot,
    clamp_favorable_lm_drop,
    make_factor_snapshot,
    try_anderson_extrapolation_step,
)
try:
    from scipy.sparse import _sparsetools as _FLUID_SPARSETOOLS
except Exception:
    _FLUID_SPARSETOOLS = None

try:
    from secore.native_kernels import (
        eval_fluid_classic_passive_flow_native as NATIVE_EVAL_FLUID_CLASSIC_PASSIVE,
        eval_fluid_pipe_law_native as NATIVE_EVAL_FLUID_PIPE_LAW,
        eval_fluid_upwind_mix_full_native as NATIVE_EVAL_FLUID_UPWIND_MIX_FULL,
        eval_fluid_upwind_mix_native as NATIVE_EVAL_FLUID_UPWIND_MIX,
        get_native_eval_fluid_classic_passive_fn as NATIVE_GET_FLUID_CLASSIC_PASSIVE_FN,
        get_native_eval_fluid_upwind_mix_full_fn as NATIVE_GET_FLUID_UPWIND_MIX_FULL_FN,
        is_native_kernels_available as NATIVE_IS_AVAILABLE,
        jac_fluid_upwind_mix_native as NATIVE_JAC_FLUID_UPWIND_MIX,
        retract_pipe_flows_exact_native as NATIVE_RETRACT_PIPE_FLOWS_EXACT,
    )
except Exception:
    NATIVE_EVAL_FLUID_CLASSIC_PASSIVE = None
    NATIVE_EVAL_FLUID_PIPE_LAW = None
    NATIVE_EVAL_FLUID_UPWIND_MIX_FULL = None
    NATIVE_EVAL_FLUID_UPWIND_MIX = None
    NATIVE_GET_FLUID_CLASSIC_PASSIVE_FN = None
    NATIVE_GET_FLUID_UPWIND_MIX_FULL_FN = None
    NATIVE_JAC_FLUID_UPWIND_MIX = None
    NATIVE_RETRACT_PIPE_FLOWS_EXACT = None
    NATIVE_IS_AVAILABLE = None

_C_FLUID_CLASSIC_PASSIVE_FN = None
_C_FLUID_UPWIND_MIX_FULL_FN = None
_C_FLUID_DIRECT_INIT_DONE = False


def _csr_matvec_fast(mat: csr_matrix, vec: np.ndarray) -> np.ndarray:
    """直调 SciPy C++ `_sparsetools.csr_matvec`，跳过每步数万次稀疏矩阵乘法 Python 派发。"""
    if _FLUID_SPARSETOOLS is not None and getattr(mat, "format", None) == "csr":
        nrow, ncol = mat.shape
        out = np.zeros(nrow, dtype=np.float64)
        if nrow > 0 and mat.nnz > 0:
            v = vec if (vec.dtype == np.float64 and vec.flags.c_contiguous and vec.ndim == 1) else np.ascontiguousarray(vec, dtype=np.float64)
            _FLUID_SPARSETOOLS.csr_matvec(nrow, ncol, mat.indptr, mat.indices, mat.data, v, out)
        return out
    return np.asarray(mat @ vec, dtype=np.float64)
from secore.se_result import SEResult, build_seresult_full_from_table


SUPPORTED_MEASUREMENT_TYPES = frozenset(
    {
        "PRESSURE",
        "PRESSURE_FROM",
        "PRESSURE_TO",
        "FLOW",
        "FLOW_FROM",
        "FLOW_TO",
        "T_SUPPLY",
        "T_RETURN",
        "TS_FROM",
        "TS_TO",
        "TR_FROM",
        "TR_TO",
        "HEAT",
        "ENTHALPY",
        "TEMPERATURE",
        "H_FROM",
        "H_TO",
        "T_FROM",
        "T_TO",
        "FLOW_BALANCE",
        "TS_BALANCE",
        "TR_BALANCE",
        "H_BALANCE",
        "PIPE_LAW",
        "REG_LAW",
    }
)
_DEVICE_TYPE_ALIASES = {
    "HeatSource2": "HeatSource",
    "HeatLoad2": "HeatLoad",
    "HeatStorage2": "HeatStorage",
}


class FluidStateEstimator:
    """Estimate fluid-network pressure/flow and optional thermal states."""
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    BDR_NEWTON_LOOKAHEAD = True
    _active_meas_type_codes = None
    _active_source_rows_fast = None
    _aux_compiled_meas_plan = None
    _aux_compiled_meas_plan_key = None
    _aux_compiled_meas_plan_ref = None
    _bdr_bucket_scale_memory = None
    _bdr_iter_accum = None
    _bdr_shared_aat_holder = None
    _bdr_shared_pin_solver_cache = None
    _bdr_update_scale_memory = False
    _cached_dead_end_lin = None
    _cached_dead_end_ties = None
    _cached_non_group_pressure_sources = None
    _cached_pressure_src_incidence = None
    _cached_state_base_scales = None
    _cached_state_bounds = None
    _compiled_meas_plan = None
    _compiled_meas_plan_key = None
    _coupling_enthalpy_upper = None
    _coupling_temperature_lower = None
    _coupling_temperature_upper = None
    _cur_solve_iter = 99
    _flow_deriv_csr_cache = None
    _fluid_reanchored_pseudo_ids = None
    _has_coupling_injection = False
    _last_aat_solver = None
    _last_aat_solver_entry = None
    _last_bdr_equil_factor = None
    _last_bdr_lookahead_used = False
    _last_bdr_secant_H = None
    _last_classic_obs_pseudo_added = 0
    _last_factor_snapshot = None
    _last_fast_obs_cert = False
    _last_fluid_critical_mask = None
    _last_fluid_group_ids = None
    _last_fluid_leverage = None
    _last_fluid_per_row_thr = None
    _last_linear_factor_entry = None
    _layout_mixed = False
    _orig_initial_temperature_state = None
    _orig_node_enthalpy = None
    _orig_node_pressure = None
    _orig_node_return_temperature = None
    _orig_node_supply_temperature = None
    _orig_node_temperature = None
    _pending_fragile_h_offsets = ()
    _physical_upper_bound_mask = None
    _pipe_law_checked = False
    _pipe_law_contiguous_cache = None
    _pipe_law_params = None
    _prefiltered_count_fast = 0
    _raw_input_max_idx = 0
    _reg_law_checked = False
    _retract_pipe_cache = None
    _spgemm_static_caches = None
    _tbal_constraints_checked = False
    _zi_constraints_checked = False
    n_passive_flow = 0

    # 流量–势能混合列式：无源支路流量作为状态，本构关系 Δπ - q·sqrt(q²+q_s²)/c² = 0 作为等式行。
    # 零注入 / 流量量测变为 q 的线性行，本构行对 π 的导数恒为 ±1，消除平方根律 c/(2√Δπ) 的刚度奇点
    MIXED_FLOW_FORMULATION = True
    # 本构行的约束级名义权重（>1e7，被各处启发式识别为约束行）；行值另除以 σ_e·sqrt(W)，
    # 使加权残差恰为 (Δπ - φ(q)) / σ_e
    PIPE_LAW_WEIGHT = 1.0e8
    # 本构反函数光滑尺度相对特征流量（与潮流精确平方根律的模型差 ~ q_s²/(2c²)，可忽略）
    PIPE_LAW_FLOW_SMOOTH_RATIO = 1.0e-6
    # 自适应本构恢复阈值（相对特征流量）：|f(π)| 不低于该值的支路令 q = f(π) 精确满足本构，
    # 仅近零流量支路保留 q 为自由状态（经典刚度 c²/(2q) 因此被限制在 c²/(2·阈值) 以内）
    PIPE_LAW_RESTORE_RATIO = 1.0e-2
    # 自适应恢复的标幺刚度上限：d_pu = (∂q/∂Δπ)·π_base/f_base 超过该值的高导纳刚性支路保留为混合自由流量状态，
    # 避免高压蒸汽/低阻气体管段在经典平方根模式把零注入刚度放大至 10^12 级或沿恢复边界高频硬翻转
    PIPE_LAW_RESTORE_MAX_STIFFNESS_PU = 1.0e2
    # 本构撕裂防跳崖单向锁相对容差：非零流混合支路若 |q_st - q_cl| 超过该比例，禁止步内/步间硬切经典模式引发 C^-1 悬崖
    PIPE_LAW_CLIFF_GUARD_REL_TOL = 0.25
    # 节点热混合/比焓守恒 C^1 正交解耦参数：
    # 1) 迎风混合权重与零流平滑失活门控保持 (eps_q=1e-5, eps_gate=1e-6)，确保含噪死端微流屏蔽稳定性；
    # 2) 管段热损指数分母独立采用真实正向质量流量 q_pos 的 C^1 正则化 (m_reg=1e-6)，在 q >= 1e-6 时与潮流 exp(-loss/q) 16 位精确一致。
    TBAL_EPS_Q = 1.0e-4
    TBAL_EPS_GATE = 1.0e-5
    TBAL_M_REG = 1.0e-6
    # 约束感知 Marquardt 阻尼度量（阻尼对角只计真实量测行）
    CONSTRAINT_AWARE_DAMPING = True
    # 管道导纳工程不确定度引起的 Δπ 相对不确定度 ε（导纳 ±5% → Δπ ±10%）
    PIPE_LAW_CONDUCTANCE_REL_UNC = 0.1
    # 本构行 Δπ 不确定度下限（相对势能基准），对应势能分辨率
    PIPE_LAW_POTENTIAL_FLOOR_REL = 1.0e-6
    # 本构行是否作为终端 ALM 精确等式（方案 B 下本构带模型误差，默认否）
    PIPE_LAW_AS_ALM_EQUALITY = False
    # 统计驻点收敛证书：无阻尼 GN 步预测降幅 rhsᵀdx = dxᵀGdx（卡方单位，即步长的 Mahalanobis 长度平方）低于该值即视为收敛
    STATIONARITY_CERT_CHI2 = 5.0e-4
    # 热路径高频访问私有缓存默认类属性：支持直访 self._xxx 消除上十万次 getattr 反射开销，同时兼容 __new__ 实例
    _frozen_restore_mask: Optional[np.ndarray] = None
    _pipe_law_cliff_guard: Optional[np.ndarray] = None
    _pipe_law_secant_q: Optional[np.ndarray] = None
    _pipe_law_scale: Optional[np.ndarray] = None
    _mixed_q_deriv: Optional[np.ndarray] = None
    _passive_edge_slice_cache = None
    _fluid_phys_eval_cache = None
    _cached_pipe_flow_base = None
    _cached_pipe_law_params = None
    _cached_restore_scalars = None
    _pipe_law_jac_cache = None

    def __init__(
        self,
        network: FluidNetwork,
        measurement_file=None,
        *,
        measurements: Optional[Sequence[Measurement]] = None,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        flat_start: Optional[bool] = None,
        bad_threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        parameter_file=DEFAULT_SE_PARAMETER_FILE,
        parameters: Optional[StateEstimationParameters] = None,
        verbose: bool = False,
        profile: bool = False,
        matrix_dump_dir: Optional[Path] = None,
    ):
        if not hasattr(network, "prepare") or not hasattr(network, "potential_power"):
            raise ValueError("FluidStateEstimator requires a FluidNetwork-compatible input")
        self.network = network
        self.measurement_file = None if measurement_file is None else Path(measurement_file)
        self._provided_measurements = measurements
        self.profile_enabled = bool(profile)
        self.profile_times: Dict[str, float] = {}
        self.matrix_dump_dir = None if matrix_dump_dir is None else Path(matrix_dump_dir)
        override_kwargs = dict(
            tol=tol,
            max_iter=max_iter,
            flat_start=flat_start,
            bad_threshold=bad_threshold,
        )
        if max_remove is not None:
            override_kwargs["max_remove"] = max_remove
        if max_remove_per_round is not None:
            override_kwargs["max_remove_per_round"] = max_remove_per_round
        self.params = (parameters or load_se_parameters(parameter_file)).with_overrides(**override_kwargs)
        self.tol = float(self.params.tol)
        self.max_iter = int(self.params.max_iter)
        self.bad_threshold = float(self.params.bad_threshold)
        self.verbose = bool(verbose)
        self.prepared = False
        self.measurements: MeasurementList = MeasurementList()
        self.active_measurements: MeasurementList = MeasurementList()
        self.prefiltered_measurements: List[Tuple[Measurement, str]] = []
        self.measurement_groups: Dict[Tuple[str, str], np.ndarray] = {}
        self.state_labels: List[str] = []
        self.result: Optional[EstimateResult] = None
        self.bad_data: List[BadDataItem] = []
        self.normalized_residual = np.empty(0, dtype=np.float64)
        self.se_result = SEResult()
        self._cur_solve_iter: int = 99
        self._frozen_restore_mask = None
        self._pipe_law_cliff_guard = None
        self._pipe_law_secant_q = None
        self._pipe_law_scale = None
        self._mixed_q_deriv = None
        self._passive_edge_slice_cache = None
        self._fluid_phys_eval_cache = None
        self._cached_pipe_flow_base = None
        self._cached_pipe_law_params = None
        self._cached_restore_scalars = None

    def _effective_pseudo_quota_max(self) -> Optional[int]:
        """统一读取伪量测配额上限（优先尊重实例覆写，其次 params 配置；<=0 返回 None）。"""
        p_val = getattr(self.params, "targeted_pseudo_measurement_max", None)
        inst_val = getattr(self, "targeted_pseudo_measurement_max", None)
        raw = inst_val if inst_val is not None else p_val
        if raw is None:
            return None
        val = int(raw)
        return val if val > 0 else None

    def _effective_pseudo_cap_budget(self) -> int:
        """推导自动可观测性补盲配额上限，同时识别实例属性覆写。"""
        p_param = int(self.params.targeted_pseudo_measurement_max)
        raw_p = int(getattr(self, "targeted_pseudo_measurement_max", p_param))
        explicit_p = bool(getattr(self.params, "_explicit_pseudo_max", False)) or (raw_p != p_param)
        return resolve_effective_pseudo_cap(raw_p, int(self.state_count), explicit_override=explicit_p)

    def prepare(self) -> "FluidStateEstimator":
        # 避免重复执行 FluidNetwork.prepare()（5w~10w 节点单次耗 0.7~1.4s）
        net = self.network if getattr(self.network, "prepared", False) else self.network.prepare()
        # 在 net 上缓存一次不可变原始基准快照，避免先运行实例 _write_back_state 污染同 net 后续新建实例的基准与初值
        net_orig = getattr(net, "_se_immutable_orig_snapshot", None)
        if not isinstance(net_orig, dict) or net_orig.get("n_nodes") != len(net.nodes):
            orig_p = np.asarray(net.node_pressure, dtype=np.float64).copy()
            orig_p.flags.writeable = False
            orig_it = (
                np.asarray(net.initial_temperature_state, dtype=np.float64).copy()
                if (net.thermal and hasattr(net, "initial_temperature_state"))
                else None
            )
            if orig_it is not None:
                orig_it.flags.writeable = False
            orig_ts = (
                np.asarray(net.node_supply_temperature, dtype=np.float64).copy()
                if (net.thermal and hasattr(net, "node_supply_temperature"))
                else None
            )
            if orig_ts is not None:
                orig_ts.flags.writeable = False
            orig_t = (
                np.asarray(net.node_temperature, dtype=np.float64).copy()
                if (net.thermal and hasattr(net, "node_temperature"))
                else None
            )
            if orig_t is not None:
                orig_t.flags.writeable = False
            orig_tr = (
                np.asarray(net.node_return_temperature, dtype=np.float64).copy()
                if (net.thermal and hasattr(net, "node_return_temperature"))
                else None
            )
            if orig_tr is not None:
                orig_tr.flags.writeable = False
            orig_h = (
                np.asarray(net.node_enthalpy, dtype=np.float64).copy()
                if (net.steam and hasattr(net, "node_enthalpy"))
                else None
            )
            if orig_h is not None:
                orig_h.flags.writeable = False
            net_orig = {
                "n_nodes": len(net.nodes),
                "node_pressure": orig_p,
                "initial_temperature_state": orig_it,
                "node_supply_temperature": orig_ts,
                "node_temperature": orig_t,
                "node_return_temperature": orig_tr,
                "node_enthalpy": orig_h,
            }
            try:
                net._se_immutable_orig_snapshot = net_orig
            except Exception:
                pass
        self._orig_node_pressure = net_orig["node_pressure"].copy()
        self._orig_initial_temperature_state = (
            net_orig["initial_temperature_state"].copy()
            if net_orig["initial_temperature_state"] is not None
            else None
        )
        self._orig_node_supply_temperature = (
            net_orig["node_supply_temperature"].copy()
            if net_orig["node_supply_temperature"] is not None
            else None
        )
        self._orig_node_temperature = (
            net_orig["node_temperature"].copy()
            if net_orig["node_temperature"] is not None
            else None
        )
        self._orig_node_return_temperature = (
            net_orig["node_return_temperature"].copy()
            if net_orig["node_return_temperature"] is not None
            else None
        )
        self._orig_node_enthalpy = (
            net_orig["node_enthalpy"].copy()
            if net_orig["node_enthalpy"] is not None
            else None
        )
        self._cur_solve_iter = 99
        self._pipe_law_checked = False
        self._reg_law_checked = False
        self._pipe_law_params = None
        self._configure_state_layout(mixed=False)
        self.measurements = self._load_measurements()
        raw_f_tbl = getattr(self.measurements, "table", None)
        if raw_f_tbl is not None and int(np.asarray(raw_f_tbl.idx).size) > 0:
            self._raw_input_max_idx = int(np.max(raw_f_tbl.idx))
        else:
            self._raw_input_max_idx = max((int(m.idx) for m in self.measurements), default=0)
        self._zi_constraints_checked = False
        self._tbal_constraints_checked = False
        self._install_measurement_runtime()
        self.prepared = True
        return self

    def _configure_state_layout(self, mixed: bool) -> None:
        """配置状态向量布局：[势能 | 受控支路流量 | 无源支路流量(仅混合列式) | 供/回水温度 | 比焓]。

        经典布局用于可观测性分析与伪量测生成（结构匹配按节点势能列进行），混合布局用于估计求解；
        两种布局下温度 / 比焓块均位于末尾，``base_supply_temperature`` 恒为水力块结束位置。
        """
        net = self.network
        self._layout_mixed = bool(mixed)
        self.n_potential = len(net.nodes)
        self.base_regulated_flow = self.n_potential
        self.n_regulated = int(net.regulated_edge_pos.size)
        self.end_regulated_flow = self.base_regulated_flow + self.n_regulated
        self.base_passive_flow = self.end_regulated_flow
        self.n_passive_flow = int(net.passive_edge_pos.size) if mixed else 0
        self.base_supply_temperature = self.base_passive_flow + self.n_passive_flow
        self.base_temperature = self.base_supply_temperature
        self.base_return_temperature = self.base_temperature + (
            len(net.nodes) if net.thermal else 0
        )
        self.base_enthalpy = self.base_temperature + (
            net.temperature_state_count if net.thermal else 0
        )
        self.state_count = self.base_enthalpy + (len(net.nodes) if net.steam else 0)
        self.regulated_state_by_edge = np.full(len(net.edges), -1, dtype=np.int64)
        if net.regulated_edge_pos.size:
            self.regulated_state_by_edge[net.regulated_edge_pos] = (
                self.base_regulated_flow + np.arange(net.regulated_edge_pos.size, dtype=np.int64)
            )
        self.passive_state_by_edge = np.full(len(net.edges), -1, dtype=np.int64)
        if self.n_passive_flow:
            self.passive_state_by_edge[net.passive_edge_pos] = (
                self.base_passive_flow + np.arange(self.n_passive_flow, dtype=np.int64)
            )
        self.state_labels = [f"{net.prefix}Node:{name}:PRESSURE" for name in net.node_name.tolist()]
        self.state_labels.extend(
            f"{self._controller_device_type()}:{net.edge_name[pos]}:FLOW"
            for pos in net.regulated_edge_pos.tolist()
        )
        if self.n_passive_flow:
            self.state_labels.extend(
                f"{net.prefix}Pipe:{net.edge_name[pos]}:FLOW" for pos in net.passive_edge_pos.tolist()
            )
        if net.thermal:
            self.state_labels.extend(
                f"HeatNode:{name}:{'TEMPERATURE' if net.node_explicit_return[pos] else 'T_SUPPLY'}"
                for pos, name in enumerate(net.node_name.tolist())
            )
            self.state_labels.extend(
                f"HeatNode:{net.node_name[pos]}:T_RETURN"
                for pos in np.flatnonzero(~net.node_explicit_return).tolist()
            )
        if net.steam:
            self.state_labels.extend(f"SteamNode:{name}:ENTHALPY" for name in net.node_name.tolist())

    def _mixed_enabled(self) -> bool:
        """混合列式是否启用（开关打开且存在无源支路）。"""
        return bool(self.MIXED_FLOW_FORMULATION) and int(self.network.passive_edge_pos.size) > 0

    def _mixed_active(self) -> bool:
        """当前状态布局是否为混合列式。"""
        return bool(self._layout_mixed) and int(self.n_passive_flow) > 0

    def _lift_state_to_layout(self, x: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """把经典布局尺寸的外部状态向量提升到当前混合布局（无源支路流量由势能按经典本构补齐）。"""
        if x is None or not self._mixed_active():
            return x
        x = np.asarray(x, dtype=np.float64)
        n_classic = int(self.state_count) - int(self.n_passive_flow)
        if x.size != n_classic:
            return x
        out = np.empty(int(self.state_count), dtype=np.float64)
        out[: self.base_passive_flow] = x[: self.end_regulated_flow]
        out[self.base_passive_flow : self.base_supply_temperature] = self._classic_passive_flows(x[: self.n_potential])
        out[self.base_supply_temperature :] = x[self.end_regulated_flow :]
        return out

    def _classic_passive_flow_and_deriv(
        self,
        potential: np.ndarray,
        *,
        need_derivative: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """无源管段经典本构流量 f(Δπ) 及其可选对 Δπ 的解析导数。

        当混合列式启用时，严格采用与 ``_pipe_law_values`` 及 ``_retract_all_pipe_flows_exact``
        代数互逆的同一光滑本构 ``q * sqrt(q^2 + q_s^2) = c^2 * Δπ``（数值无相消形式），
        彻底消除双本构模型偏置与线搜索回溯时的寄生 ``PIPE_LAW`` 残差跳变，保障尾部二阶收敛；
        经典非混合布局保持原有 ``_smooth_potential_delta`` 形式。
        """
        net = self.network
        passive = net.passive_edge_pos
        if not passive.size:
            return np.empty(0, dtype=np.float64), (np.empty(0, dtype=np.float64) if need_derivative else None)
        pot = (
            potential
            if (isinstance(potential, np.ndarray) and potential.dtype == np.float64 and potential.ndim == 1)
            else np.asarray(potential, dtype=np.float64)
        )
        # 缓存无源管段端节点与导纳静态连续切片，消除每步花式索引拷贝
        pcache = self._passive_edge_slice_cache
        if pcache is None or pcache[0] is not passive:
            p_ei = np.ascontiguousarray(net.edge_i[passive], dtype=np.int32)
            p_ej = np.ascontiguousarray(net.edge_j[passive], dtype=np.int32)
            p_cond = np.ascontiguousarray(net.edge_conductance[passive], dtype=np.float64)
            pcache = (passive, p_ei, p_ej, p_cond)
            self._passive_edge_slice_cache = pcache
        _, p_ei, p_ej, cond = pcache
        mixed_on = self._mixed_active()
        if NATIVE_EVAL_FLUID_CLASSIC_PASSIVE is not None and NATIVE_IS_AVAILABLE is not None and NATIVE_IS_AVAILABLE():
            global _C_FLUID_CLASSIC_PASSIVE_FN, _C_FLUID_UPWIND_MIX_FULL_FN, _C_FLUID_DIRECT_INIT_DONE
            if not _C_FLUID_DIRECT_INIT_DONE:
                _C_FLUID_CLASSIC_PASSIVE_FN = (
                    NATIVE_GET_FLUID_CLASSIC_PASSIVE_FN() if NATIVE_GET_FLUID_CLASSIC_PASSIVE_FN is not None else None
                )
                _C_FLUID_UPWIND_MIX_FULL_FN = (
                    NATIVE_GET_FLUID_UPWIND_MIX_FULL_FN() if NATIVE_GET_FLUID_UPWIND_MIX_FULL_FN is not None else None
                )
                _C_FLUID_DIRECT_INIT_DONE = True
            param_val = float(self._pipe_law_parameters()[1]) if mixed_on else float(self._smooth_potential_delta())
            c_fn = _C_FLUID_CLASSIC_PASSIVE_FN
            if c_fn is not None and pot.flags.c_contiguous and p_ei.dtype == np.int32 and p_ej.dtype == np.int32:
                m_p = int(p_ei.size)
                q_out = np.empty(m_p, dtype=np.float64)
                dq_out = np.empty(m_p, dtype=np.float64) if need_derivative else None
                if c_fn(pot, p_ei, p_ej, cond, q_out, dq_out, param_val, 1 if mixed_on else 0):
                    return q_out, dq_out
            nat_res = NATIVE_EVAL_FLUID_CLASSIC_PASSIVE(
                pot, p_ei, p_ej, cond, param_val, mixed_on, need_derivative=need_derivative
            )
            if nat_res is not None:
                return nat_res
        delta = pot[p_ei] - pot[p_ej]
        if mixed_on:
            _pi_b, q_s = self._pipe_law_parameters()
            c = np.maximum(cond, 1e-12)
            c2 = c * c
            u = c2 * delta
            qs2 = float(q_s) * float(q_s)
            s_disc = np.hypot(qs2, 2.0 * u)
            # 数值无相消恒等式：q^2 = (-qs^2 + sqrt(qs^4 + 4u^2))/2 = 2u^2 / (qs^2 + sqrt(qs^4 + 4u^2))
            q2 = (2.0 * u * u) / np.maximum(qs2 + s_disc, 1.0e-30)
            q_val = np.sign(u) * np.sqrt(q2)
            if not need_derivative:
                return q_val, None
            dq_ddelta = (c2 * np.sqrt(q2 + qs2)) / np.maximum(2.0 * q2 + qs2, 1.0e-30)
            return q_val, dq_ddelta
        delta_s = self._smooth_potential_delta()
        r_h = np.hypot(delta, delta_s)
        sqrt_r = np.sqrt(r_h)
        q_val = cond * (delta / sqrt_r)
        if not need_derivative:
            return q_val, None
        v_ratio = delta_s / r_h
        return q_val, cond * (0.5 * (1.0 + v_ratio * v_ratio)) / sqrt_r

    def _pipe_law_restore_threshold(self) -> float:
        """自适应恢复阈值 = PIPE_LAW_RESTORE_RATIO × 特征流量。"""
        _pi_base, q_s = self._pipe_law_parameters()
        f_typ = q_s / max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO), 1e-12)
        return float(self.PIPE_LAW_RESTORE_RATIO) * f_typ

    def _invalidate_phys_eval_cache(self) -> None:
        """清空单槽同状态物理内核缓存，防止掩码、状态布局或回滚后命中脏状态。"""
        self._fluid_phys_eval_cache = None

    def _pipe_law_restore_mask(self, q_cl: np.ndarray, d_cl: np.ndarray) -> np.ndarray:
        """自适应恢复掩码：终端冻结态直接返回冻结掩码，主循环内按实时判定并叠加本构撕裂防跳崖单向锁。"""
        frozen = self._frozen_restore_mask
        if frozen is not None and int(frozen.size) == int(q_cl.size):
            return frozen
        raw = self._pipe_law_restore_mask_raw(q_cl, d_cl)
        guard = self._pipe_law_cliff_guard
        if guard is not None and int(guard.size) == int(raw.size) and guard.any():
            return raw & (~guard)
        return raw

    def _update_pipe_law_restore_mask(
        self,
        x: Optional[np.ndarray],
    ) -> bool:
        """刷新本构撕裂单向防跳崖锁（One-Sided Cliff Guard），返回锁状态是否变化。

        数学原理：
        - 所有平启动零流支路（|q_st| < thr）及普通本构近似一致支路均不加锁，保持经典二次收敛与零 FP 精度；
        - 仅对已处于非零流混合模式（~raw 或已在锁内）且本构显著未闭合（|q_st - q_cl| > tol * max(|q_cl|, f_typ)）
          的极少数高刚度边缘支路施加单向锁，禁止其在线搜索或步间跨越 d_pu = max_stiff 刀刃硬切为经典模式，
          同时根除步内 C^-1 阶跃悬崖（step=0 锁死）与步间目标核爆；待本构自然收窄至容差内后自动解锁无缝切回。
        """
        if x is None or not self._mixed_active():
            changed = self._pipe_law_cliff_guard is not None
            self._pipe_law_cliff_guard = None
            if changed:
                self._invalidate_phys_eval_cache()
            return changed
        xv = np.asarray(x, dtype=np.float64)
        if xv.size < int(self.base_supply_temperature) or not np.isfinite(xv[: self.base_supply_temperature]).all():
            return False
        q_cl, d_cl = self._classic_passive_flow_and_deriv(xv[: self.n_potential])
        if q_cl.size == 0:
            self._pipe_law_cliff_guard = None
            return False
        raw = self._pipe_law_restore_mask_raw(q_cl, d_cl)
        thr = self._pipe_law_restore_threshold()
        _pi_b, q_s = self._pipe_law_parameters()
        f_typ = max(q_s / max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO), 1.0e-12), 1.0e-9)
        q_st = xv[self.base_passive_flow : self.base_supply_temperature]
        guard_tol = float(self.PIPE_LAW_CLIFF_GUARD_REL_TOL)
        unclosed = (np.abs(q_st) >= thr) & (np.abs(q_st - q_cl) > guard_tol * np.maximum(np.abs(q_cl), f_typ))
        prev = self._pipe_law_cliff_guard
        if prev is not None and int(prev.size) == int(q_cl.size):
            new_guard = ((~raw) | prev) & unclosed
            changed = not bool(np.array_equal(prev, new_guard))
        else:
            new_guard = (~raw) & unclosed
            changed = bool(new_guard.any())
        if bool(new_guard.any()):
            new_guard.flags.writeable = False
            self._pipe_law_cliff_guard = new_guard
        else:
            self._pipe_law_cliff_guard = None
        if changed:
            self._invalidate_phys_eval_cache()
        return changed

    def _freeze_pipe_law_restore_mask(self, x: Optional[np.ndarray], *, preserve_existing: bool = True) -> bool:
        """在给定状态处冻结自适应恢复掩码（遵循本构撕裂防跳崖锁），返回掩码是否发生变化。"""
        if x is None or not self._mixed_active():
            changed = self._frozen_restore_mask is not None
            self._frozen_restore_mask = None
            if changed:
                self._invalidate_phys_eval_cache()
            return changed
        xv = np.asarray(x, dtype=np.float64)
        if xv.size < int(self.n_potential) or not np.all(np.isfinite(xv[: self.n_potential])):
            return False
        prev = self._frozen_restore_mask
        if preserve_existing and prev is not None and int(prev.size) == int(self.n_passive_flow):
            return False
        # 计算冻结前实时有效掩码（更新锁前），避免 prev is None 时把完全未变的掩码误报为已变更
        q_cl, d_cl = self._classic_passive_flow_and_deriv(xv[: self.n_potential])
        raw = self._pipe_law_restore_mask_raw(q_cl, d_cl)
        prev_guard = self._pipe_law_cliff_guard
        raw_before_freeze = (
            (raw & (~prev_guard))
            if (prev_guard is not None and int(prev_guard.size) == int(raw.size))
            else raw
        )
        # 冻结前先更新防跳崖锁，严禁将本构尚未闭合的高刚度支路在终端强翻为经典模式制造零注入撕裂
        self._update_pipe_law_restore_mask(xv)
        guard = self._pipe_law_cliff_guard
        new_mask = (raw & (~guard)) if (guard is not None and int(guard.size) == int(raw.size)) else raw
        ref_mask = prev if (prev is not None and int(prev.size) == int(new_mask.size)) else raw_before_freeze
        changed = not bool(np.array_equal(ref_mask, new_mask))
        frozen_copy = new_mask.copy()
        frozen_copy.flags.writeable = False
        self._frozen_restore_mask = frozen_copy
        self._invalidate_phys_eval_cache()
        return changed

    def _pipe_law_restore_mask_raw(self, q_cl: np.ndarray, d_cl: np.ndarray) -> np.ndarray:
        """自适应恢复掩码（实时判定）：|f(π)| ≥ 阈值且标幺刚度 ≤ 上限。"""
        if q_cl.size == 0:
            return np.zeros(0, dtype=bool)
        net_id = id(self.network)
        # 按网络实例及类/实例阈值参数缓存无量纲标量，消除高频重复调用 _pipe_law_parameters/_pipe_flow_base
        r_ratio = self.PIPE_LAW_RESTORE_RATIO
        s_ratio = self.PIPE_LAW_FLOW_SMOOTH_RATIO
        max_stiff = self.PIPE_LAW_RESTORE_MAX_STIFFNESS_PU
        sc = self._cached_restore_scalars
        if sc is None or sc[0] != net_id or sc[1] != r_ratio or sc[2] != s_ratio or sc[3] != max_stiff:
            r_f = float(r_ratio)
            s_f = float(s_ratio)
            ms_f = float(max_stiff)
            pi_base, q_s = self._pipe_law_parameters()
            f_base = self._pipe_flow_base()
            pi_over_f = pi_base / max(f_base, 1e-12)
            thr = r_f * (q_s / max(s_f, 1e-12))
            sc = (net_id, r_ratio, s_ratio, max_stiff, pi_over_f, thr, ms_f)
            self._cached_restore_scalars = sc
        pi_over_f = sc[4]
        thr = sc[5]
        ms_f = sc[6]
        d_arr = d_cl if (isinstance(d_cl, np.ndarray) and d_cl.dtype == np.float64) else np.asarray(d_cl, dtype=np.float64)
        return (np.abs(q_cl) >= thr) & ((d_arr * pi_over_f) <= ms_f)

    def _classic_passive_flows(self, potential: np.ndarray) -> np.ndarray:
        """按经典平方根本构由节点势能计算无源支路流量（严格复用 _classic_passive_flow_and_deriv 确保同源）。"""
        return self._classic_passive_flow_and_deriv(np.asarray(potential, dtype=np.float64))[0]

    def _pipe_flow_base(self) -> float:
        """无源支路流量状态的特征尺度（源 / 荷 / 设定流量中位数，下限 1.0，按网络实例缓存）。"""
        net = self.network
        cached = self._cached_pipe_flow_base
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == id(net):
            return float(cached[1])
        f_samples = []
        for arr in (
            getattr(net, "edge_flow_set", None),
            getattr(net, "source_flow_set", None),
            getattr(net, "demand", None),
        ):
            if arr is not None:
                a = np.abs(np.asarray(arr, dtype=np.float64))
                a = a[np.isfinite(a) & (a > 1e-6)]
                if a.size:
                    f_samples.append(a)
        f_base = max(float(np.median(np.concatenate(f_samples))) if f_samples else 1.0, 1.0)
        self._cached_pipe_flow_base = (id(net), f_base)
        return f_base

    def _pipe_law_parameters(self) -> Tuple[float, float]:
        """返回本构行归一化势能基准 π_base 与反函数光滑尺度 q_s。"""
        cached = self._pipe_law_params
        if cached is not None:
            return cached
        net = self.network
        orig_p = self._orig_node_pressure
        p_vals = np.asarray(orig_p if (orig_p is not None and orig_p.size == len(net.nodes)) else net.node_pressure, dtype=np.float64)
        p_pos = p_vals[np.isfinite(p_vals) & (p_vals > 1e-6)]
        p_base = float(np.median(p_pos)) if p_pos.size else 1.0
        pi_base = max(p_base ** int(net.potential_power), 1e-6)
        f_samples = []
        for arr in (getattr(net, "source_flow_set", None), getattr(net, "demand", None)):
            if arr is not None:
                a = np.abs(np.asarray(arr, dtype=np.float64))
                a = a[np.isfinite(a) & (a > 1e-9)]
                if a.size:
                    f_samples.append(a)
        f_typ = float(np.median(np.concatenate(f_samples))) if f_samples else 1.0
        q_s = max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO) * max(f_typ, 1e-6), 1e-12)
        self._pipe_law_params = (float(pi_base), float(q_s))
        return self._pipe_law_params

    def _refresh_pipe_law_sigma(self, x: Optional[np.ndarray]) -> None:
        """按当前状态刷新本构行不确定度 σ_e = ε·|Δπ_ref| + ε_π·π_base 及行缩放 1/(σ_e·sqrt(W))。"""
        net = self.network
        n_pf = int(net.passive_edge_pos.size)
        if n_pf == 0:
            empty_sc = np.empty(0, dtype=np.float64)
            empty_sc.flags.writeable = False
            self._pipe_law_scale = empty_sc
            return
        pi_base, q_s = self._pipe_law_parameters()
        floor = float(self.PIPE_LAW_POTENTIAL_FLOOR_REL) * pi_base
        d_ref = np.zeros(n_pf, dtype=np.float64)
        if x is not None and np.asarray(x).size >= int(self.n_potential):
            xv = np.asarray(x, dtype=np.float64)
            e = net.passive_edge_pos
            d_ref = np.abs(xv[net.edge_i[e]] - xv[net.edge_j[e]])
            if self._mixed_active() and xv.size >= int(self.base_supply_temperature):
                q = xv[self.base_passive_flow : self.base_supply_temperature]
                c = np.maximum(np.asarray(net.edge_conductance[e], dtype=np.float64), 1e-12)
                d_ref = np.minimum(d_ref, np.abs(q * np.sqrt(q * q + q_s * q_s)) / (c * c))  # 取较小者：任一侧被粗差掰大都不会放松本构
        sigma = float(self.PIPE_LAW_CONDUCTANCE_REL_UNC) * d_ref + floor
        sc_new = 1.0 / (sigma * np.sqrt(float(self.PIPE_LAW_WEIGHT)))
        sc_new.flags.writeable = False
        self._pipe_law_scale = sc_new

    def _pipe_law_scale_for(self, pidx: np.ndarray) -> np.ndarray:
        """取逐支路本构行缩放（未刷新时按不确定度下限）。"""
        sc = self._pipe_law_scale
        if sc is None or np.asarray(sc).size != int(self.network.passive_edge_pos.size):
            self._refresh_pipe_law_sigma(None)
            sc = self._pipe_law_scale
        return np.asarray(sc, dtype=np.float64)[pidx]

    def passive_flow_damping_floor(
        self,
        q_cur: np.ndarray,
        sc_q: np.ndarray,
        meas_ref_diag: Optional[float] = None,
    ) -> np.ndarray:
        """计算混合列式无源管道流量列的零流奇点信赖域阻尼下限（供单域流体与多能联合求解器共享）。

        数学原理：
        - 仅在零流二次奇点邻域（|q| ≲ q_0 = 0.1·f_typ）处，本构导数 ∂φ/∂q = 2q/c² 趋零，需要提供物理信赖域护底；
        - 引入光滑衰减核 w_sing(q) = q_0² / (q² + q_0²)，当管段已建立正常流动（|q| ≫ q_0）时自动退隐，
          严禁把高权本构等式行（W = 10^8）的法向刚度灌回 Marquardt 阻尼度量导致 (π, q) 联合切向锁死；
        - 当提供同域量测参考曲率 meas_ref_diag 时，以量测曲率封顶奇点底线，确保高压/高导纳网下严格量纲不变。
        """
        n_pf = int(self.n_passive_flow)
        if n_pf <= 0:
            return np.empty(0, dtype=np.float64)
        net_l = self.network
        _pi_base_l, q_s_l = self._pipe_law_parameters()
        s_law_l = self._pipe_law_scale_for(np.arange(n_pf, dtype=np.int64))
        w_law_l = float(self.PIPE_LAW_WEIGHT)
        f_typ_l = q_s_l / max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO), 1e-12)
        q_0 = 0.1 * max(f_typ_l, 1e-9)
        q_arr = np.asarray(q_cur, dtype=np.float64)
        w_sing = (q_0 * q_0) / (q_arr * q_arr + q_0 * q_0)
        c_l = np.maximum(np.asarray(net_l.edge_conductance[net_l.passive_edge_pos], dtype=np.float64), 1e-12)
        sc_arr = np.asarray(sc_q, dtype=np.float64)
        d_phys = w_law_l * (s_law_l * 2.0 * q_0 / (c_l * c_l)) ** 2 * sc_arr * sc_arr
        if meas_ref_diag is not None and np.isfinite(float(meas_ref_diag)) and float(meas_ref_diag) > 0.0:
            d_phys = np.minimum(d_phys, max(float(meas_ref_diag), 1.0))
        return w_sing * d_phys

    def _pipe_law_values(self, x: np.ndarray, pidx: np.ndarray) -> np.ndarray:
        """本构行值：(π_i - π_j - q·sqrt(q²+q_s²)/c²) / (σ_e·sqrt(W))。"""
        net = self.network
        _pi_base, q_s = self._pipe_law_parameters()
        s_e = self._pipe_law_scale_for(pidx)
        # 预缓存全量无源管段的连续拓扑、电导与序列索引数组，免去每步重复 np.arange 与花式索引拷贝
        cache_key = id(net.passive_edge_pos)
        cached_pl = self._pipe_law_contiguous_cache
        if cached_pl is None or cached_pl[0] != cache_key:
            pe_all = net.passive_edge_pos
            ei_all = np.ascontiguousarray(net.edge_i[pe_all], dtype=np.int64)
            ej_all = np.ascontiguousarray(net.edge_j[pe_all], dtype=np.int64)
            c_all = np.ascontiguousarray(np.maximum(np.asarray(net.edge_conductance[pe_all], dtype=np.float64), 1e-12), dtype=np.float64)
            arange_all = np.arange(int(pe_all.size), dtype=np.int64)
            arange_all.flags.writeable = False
            cached_pl = [cache_key, ei_all, ej_all, c_all, int(pe_all.size), arange_all, None, False]
            self._pipe_law_contiguous_cache = cached_pl
        _, ei_all, ej_all, c_all, n_pe, arange_all, last_pidx_ref, last_pidx_full = cached_pl
        if int(pidx.size) != n_pe:
            is_full_seq = False
        elif n_pe == 0:
            is_full_seq = True
        elif not pidx.flags.writeable and pidx is last_pidx_ref:
            is_full_seq = bool(last_pidx_full)
        else:
            is_full_seq = (
                int(pidx[0]) == 0
                and int(pidx[-1]) == n_pe - 1
                and bool(np.array_equal(pidx, arange_all))
            )
            if not pidx.flags.writeable:
                cached_pl[6] = pidx
                cached_pl[7] = is_full_seq
        if is_full_seq:
            ei_use, ej_use, c_use = ei_all, ej_all, c_all
        else:
            ei_use = ei_all[pidx]
            ej_use = ej_all[pidx]
            c_use = c_all[pidx]
        if NATIVE_IS_AVAILABLE is not None and NATIVE_IS_AVAILABLE() and NATIVE_EVAL_FLUID_PIPE_LAW is not None:
            nat_out = NATIVE_EVAL_FLUID_PIPE_LAW(
                x, ei_use, ej_use, c_use, pidx, s_e, int(self.base_passive_flow), float(q_s)
            )
            if nat_out is not None:
                return nat_out
        q = np.asarray(x[self.base_passive_flow + pidx], dtype=np.float64)
        d = x[ei_use] - x[ej_use]
        return (d - q * np.sqrt(q * q + q_s * q_s) / (c_use * c_use)) * s_e

    def _pipe_law_jacobian_parts(self, x: np.ndarray, rows: np.ndarray, pidx: np.ndarray):
        """本构行稀疏雅可比三元组：∂/∂π_i = s_e，∂/∂π_j = -s_e，∂/∂q = -s_e(2q²+q_s²)/(c²·sqrt(q²+q_s²))，s_e = 1/(σ_e·sqrt(W))。"""
        net = self.network
        _pi_base, q_s = self._pipe_law_parameters()
        s_e = self._pipe_law_scale_for(pidx)
        bpf = int(self.base_passive_flow)
        jcache = self._pipe_law_jac_cache
        pidx_ro = not pidx.flags.writeable
        if (
            jcache is not None
            and jcache[0] == id(net)
            and jcache[1] == bpf
            and (
                (pidx_ro and jcache[2] is pidx)
                or (jcache[3].shape == pidx.shape and np.array_equal(jcache[3], pidx))
            )
        ):
            _, _, _, _, e, c, c2, ei32, ej32, qcol32 = jcache
        else:
            e = net.passive_edge_pos[pidx]
            c = np.maximum(np.asarray(net.edge_conductance[e], dtype=np.float64), 1e-12)
            c2 = c * c
            ei32 = np.ascontiguousarray(net.edge_i[e], dtype=np.int32)
            ej32 = np.ascontiguousarray(net.edge_j[e], dtype=np.int32)
            qcol32 = np.ascontiguousarray(bpf + pidx, dtype=np.int32)
            pidx_snap = pidx if pidx_ro else pidx.copy()
            self._pipe_law_jac_cache = (id(net), bpf, pidx if pidx_ro else None, pidx_snap, e, c, c2, ei32, ej32, qcol32)
        q = np.asarray(x[qcol32], dtype=np.float64)
        q2 = q * q
        qs2 = float(q_s) * float(q_s)
        sq = np.sqrt(q2 + qs2)
        slope_num = (2.0 * q2 + qs2) / sq
        sec_q = self._pipe_law_secant_q
        use_sec = None
        if sec_q is not None and int(np.asarray(sec_q).size) == int(net.passive_edge_pos.size):
            # 双向精确二次割线覆写：sec_q > 0 的失配管段（近零起跳 sec>tan 与跨零反转 sec<tan）采用精确割线斜率，
            # 其余管段 (<= 0) 100% 保留精确解析导数，绝不干扰正常流动管段的二阶收敛。
            sec_sub = np.asarray(sec_q, dtype=np.float64)[pidx]
            use_sec = np.isfinite(sec_sub) & (sec_sub > 0.0)
            if np.any(use_sec):
                slope_num = np.where(use_sec, sec_sub, slope_num)
        raw_it_k = self._cur_solve_iter
        it_k = 99 if raw_it_k is None else int(raw_it_k)
        if 1 <= it_k <= 10:
            # 早期迭代阻尼割线同伦：破除平启动 q=0 处 ∂φ/∂q = q_s/c² ≈ 0 的驻点切线退化，进入邻域后自动恢复精确解析导数；
            # 仅作用于未被显式双向割线覆写的管段 (~use_sec)，避免早期同伦下界强行顶回跨零反转的向下割线修正。
            f_typ = q_s / max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO), 1e-12)
            q_boot = (0.25 * f_typ * (0.30 ** (it_k - 1))) if it_k <= 8 else 0.0
            q_from_d = c * np.sqrt(np.abs(x[ei32] - x[ej32]))
            slope_hom = np.maximum(slope_num, np.maximum(q_from_d, q_boot))
            slope_num = slope_hom if use_sec is None else np.where(use_sec, slope_num, slope_hom)
        dq = -slope_num / c2 * s_e
        inv = s_e
        r = rows.astype(np.int32, copy=False)
        return (
            [r, r, r],
            [ei32, ej32, qcol32],
            [inv, -inv, dq],
        )

    def _apply_bdr_secant_floor_to_jacobian(
        self,
        H_csr,
        x_sub: Optional[np.ndarray],
        residual: np.ndarray,
        weights: np.ndarray,
        is_protected: Optional[np.ndarray],
        threshold: float,
        *,
        col_offset: int = 0,
        law_local_rows: Optional[np.ndarray] = None,
        law_pidx: Optional[np.ndarray] = None,
    ):
        """高阶代数奇点割线冗余度原理：消除混合列式 q≈0 切线退化造成的伪高杠杆与伪临界掩蔽。

        仅作用于 BDR 统计检验雅可比（不改变状态估计主循环与终端投影的精确非线性残差）：
        当混合列式无源管段处于近零流量区（|∂φ/∂q| << f_typ/c²）且其独立流量列关联显著超阈外部残差时，
        按物理特征流量割线斜率保底本构行耦合导数，恢复环网真实冗余度 (1 - h_ii) 与前瞻线性有效性。
        """
        if (
            not self._mixed_active()
            or self.n_passive_flow <= 0
            or H_csr is None
            or x_sub is None
            or np.asarray(x_sub).size < int(self.base_supply_temperature)
        ):
            return H_csr, False
        net = self.network
        _pi_base, q_s = self._pipe_law_parameters()
        f_typ = q_s / max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO), 1.0e-12)
        q_floor = 0.15 * f_typ
        xv = np.asarray(x_sub, dtype=np.float64)
        q_vec = xv[self.base_passive_flow : self.base_supply_temperature]
        sq = np.sqrt(q_vec * q_vec + q_s * q_s)
        cur_slope = (2.0 * q_vec * q_vec + q_s * q_s) / sq
        low_slope_mask = cur_slope < q_floor
        if not np.any(low_slope_mask):
            return H_csr, False

        r_arr = np.asarray(residual, dtype=np.float64).ravel()
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        n_rows = int(H_csr.shape[0])
        if r_arr.size != n_rows or w_arr.size != n_rows:
            return H_csr, False
        prot = (
            np.asarray(is_protected, dtype=bool).ravel()
            if (is_protected is not None and np.asarray(is_protected).size == n_rows)
            else np.zeros(n_rows, dtype=bool)
        )
        hot_ext = (~prot) & np.isfinite(w_arr) & (w_arr > 0.0) & np.isfinite(r_arr) & (
            np.sqrt(np.maximum(w_arr, 0.0)) * np.abs(r_arr) > max(float(threshold), 2.5)
        )
        if not np.any(hot_ext):
            return H_csr, False

        q_c0 = int(col_offset) + int(self.base_passive_flow)
        q_c1 = int(col_offset) + int(self.base_supply_temperature)
        hot_sub = H_csr[np.flatnonzero(hot_ext)]
        hit_cols = hot_sub.indices[(hot_sub.indices >= q_c0) & (hot_sub.indices < q_c1)]
        if hit_cols.size == 0:
            return H_csr, False
        touched_pidx = np.zeros(self.n_passive_flow, dtype=bool)
        touched_pidx[hit_cols - q_c0] = True
        need_mask = low_slope_mask & touched_pidx
        if not np.any(need_mask):
            return H_csr, False

        if law_local_rows is None or law_pidx is None:
            plan = self._get_compiled_meas_plan(self.active_measurements)
            law_local_rows = np.asarray(plan.get("law_rows", ()), dtype=np.int64)
            law_pidx = np.asarray(plan.get("law_pidx", ()), dtype=np.int64)
        else:
            law_local_rows = np.asarray(law_local_rows, dtype=np.int64)
            law_pidx = np.asarray(law_pidx, dtype=np.int64)
        if law_local_rows.size == 0 or law_local_rows.size != law_pidx.size:
            return H_csr, False

        sel = np.flatnonzero((law_pidx >= 0) & (law_pidx < self.n_passive_flow) & (law_local_rows >= 0) & (law_local_rows < n_rows))
        if sel.size == 0:
            return H_csr, False
        sel = sel[need_mask[law_pidx[sel]]]
        if sel.size == 0:
            return H_csr, False

        H_mod = H_csr.copy()
        indptr = H_mod.indptr
        indices = H_mod.indices
        data = H_mod.data
        s_all = self._pipe_law_scale_for(np.arange(self.n_passive_flow, dtype=np.int64))
        did_mod = False
        for k_s in sel.tolist():
            r_loc = int(law_local_rows[k_s])
            pidx_i = int(law_pidx[k_s])
            e_pos = int(net.passive_edge_pos[pidx_i])
            c_e = max(float(net.edge_conductance[e_pos]), 1.0e-12)
            q_d = c_e * float(np.sqrt(abs(float(xv[net.edge_i[e_pos]]) - float(xv[net.edge_j[e_pos]]))))
            eff_sl = max(float(cur_slope[pidx_i]), q_d, q_floor)
            target_dq = -eff_sl / (c_e * c_e) * float(s_all[pidx_i])
            t_col = q_c0 + pidx_i
            for pos_nz in range(int(indptr[r_loc]), int(indptr[r_loc + 1])):
                if int(indices[pos_nz]) == t_col:
                    if abs(float(data[pos_nz])) < abs(target_dq):
                        data[pos_nz] = target_dq
                        did_mod = True
                    break
        return (H_mod, True) if did_mod else (H_csr, False)

    def _filter_advective_downstream_swamping(
        self,
        H_csr,
        cand_rows: Sequence[int],
        cand_ratios: Sequence[float],
        residual: np.ndarray,
        x_sub: Optional[np.ndarray],
        *,
        col_offset: int = 0,
        max_upwind_hops: int = 8,
    ) -> List[int]:
        """基于有向对流算子 L(q)^-1 局部新息守恒剔除顺流级联淹没假阳性，返回保留候选的局部下标列表。

        在蒸汽网（比焓 h）或热网（供回水温度 T）中，上游异常沿有向流场向下游整棵可达树等幅传播；
        若非源节点 v 的对流状态量测残差与其最近上游异常祖先 u 同号且满足局部新息近似守恒
        （|r_v - r_u| <= 0.45 * max(|r_v|, |r_u|) 或 q_u >= 0.65 * q_v），则认证 v 为顺流被动淹没点，
        本轮豁免 v 并优先处理上游源头 u，杜绝大尺度蒸汽/热网整片下游健康测点被连坐批删。
        """
        n_c = len(cand_rows)
        if (
            n_c <= 1
            or H_csr is None
            or x_sub is None
            or not (self.network.steam or self.network.thermal)
        ):
            return list(range(n_c))
        xv = np.asarray(x_sub, dtype=np.float64)
        if xv.size < int(self.state_count):
            return list(range(n_c))
        net = self.network
        n_nodes = len(net.nodes)
        if n_nodes <= 1:
            return list(range(n_c))

        # 确定对流状态列精确映射（兼容混合显/隐式回水热网的非连续温度状态布局）：
        # 蒸汽网仅比焓层(+1)；热网按 supply_temperature_state_by_node / return_temperature_state_by_node 精确映射至节点，
        # 彻底阻断隐式回水末端粗差沿回水干管逆向级联传递导致整片健康回水测点被批量误删。
        layers: List[Tuple[int, int, Dict[int, int], float]] = []
        if net.steam:
            h_c0 = int(col_offset) + int(self.base_enthalpy)
            h_c1 = int(col_offset) + int(self.state_count)
            h_map = {h_c0 + ni: ni for ni in range(min(n_nodes, max(0, h_c1 - h_c0)))}
            layers.append((h_c0, h_c1, h_map, 1.0))
        elif net.thermal:
            t_c0 = int(col_offset) + int(self.base_temperature)
            t_c1 = int(col_offset) + int(self.base_enthalpy)
            ts_idx_arr = np.asarray(net.supply_temperature_state_by_node, dtype=np.int64)
            tr_idx_arr = np.asarray(net.return_temperature_state_by_node, dtype=np.int64)
            exp_ret_arr = np.asarray(net.node_explicit_return, dtype=bool)
            sup_map: Dict[int, int] = {}
            ret_map: Dict[int, int] = {}
            for ni in range(min(n_nodes, int(ts_idx_arr.size))):
                sc_g = t_c0 + int(ts_idx_arr[ni])
                if t_c0 <= sc_g < t_c1:
                    sup_map[sc_g] = ni
                if (
                    ni < int(exp_ret_arr.size)
                    and ni < int(tr_idx_arr.size)
                    and (not bool(exp_ret_arr[ni]))
                    and int(tr_idx_arr[ni]) != int(ts_idx_arr[ni])
                ):
                    rc_g = t_c0 + int(tr_idx_arr[ni])
                    if t_c0 <= rc_g < t_c1:
                        ret_map[rc_g] = ni
            if sup_map:
                layers.append((t_c0, t_c1, sup_map, 1.0))
            if ret_map:
                layers.append((t_c0, t_c1, ret_map, -1.0))

        hyd_c0 = int(col_offset)
        hyd_c1 = int(col_offset) + int(getattr(self, "base_temperature", self.base_enthalpy))
        indptr = H_csr.indptr
        indices = H_csr.indices
        data = H_csr.data
        r_arr = np.asarray(residual, dtype=np.float64).ravel()
        _, flow_now, _ = self._flow_state_arrays(xv, need_derivative=False)
        ei = np.asarray(net.edge_i, dtype=np.int64)
        ej = np.asarray(net.edge_j, dtype=np.int64)
        f_scale_min = max(1.0e-6, 1.0e-5 * float(np.median(np.abs(flow_now)))) if flow_now.size else 1.0e-6
        src_nodes = (
            set(int(s) for s in np.asarray(net.source_node_pos, dtype=np.int64).tolist())
            if getattr(net, "source_node_pos", None) is not None
            else set()
        )
        swamped_k: set = set()
        all_cand_node_map: Dict[int, int] = {}

        for th_c0, th_c1, col_to_node_map, flow_dir_sign in layers:
            if th_c1 > int(H_csr.shape[1]) or not col_to_node_map:
                continue
            cand_node_map: Dict[int, int] = {}
            node_best: Dict[int, Tuple[float, float, int]] = {}  # node -> (ratio, res, first_k)
            for k_i, raw_r in enumerate(cand_rows):
                r_idx = int(raw_r)
                if not (0 <= r_idx < int(H_csr.shape[0])):
                    continue
                rs, re = int(indptr[r_idx]), int(indptr[r_idx + 1])
                if re <= rs:
                    continue
                row_cols = indices[rs:re]
                row_vals = np.abs(data[rs:re])
                if np.any((row_cols >= hyd_c0) & (row_cols < hyd_c1) & (row_vals > 0.0)):
                    continue
                in_th = (row_cols >= th_c0) & (row_cols < th_c1) & (row_vals > 0.0)
                if not np.any(in_th):
                    continue
                th_pos = np.flatnonzero(in_th)
                dom_p = int(th_pos[int(np.argmax(row_vals[th_pos]))])
                nid = col_to_node_map.get(int(row_cols[dom_p]), -1)
                if 0 <= nid < n_nodes:
                    cand_node_map[k_i] = nid
                    all_cand_node_map[k_i] = nid
                    rq_k = float(cand_ratios[k_i])
                    rv_k = float(r_arr[r_idx])
                    prev_b = node_best.get(nid)
                    if prev_b is None or rq_k > prev_b[0]:
                        node_best[nid] = (rq_k, rv_k, k_i)
            if len(node_best) <= 1:
                continue
            children: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
            in_flow_sum = np.zeros(n_nodes, dtype=np.float64)
            for e_idx in range(int(flow_now.size)):
                fl_v = float(flow_now[e_idx]) * flow_dir_sign
                abs_fl = abs(fl_v)
                if abs_fl <= f_scale_min:
                    continue
                u_n = int(ei[e_idx]) if fl_v >= 0.0 else int(ej[e_idx])
                v_n = int(ej[e_idx]) if fl_v >= 0.0 else int(ei[e_idx])
                if 0 <= u_n < n_nodes and 0 <= v_n < n_nodes and u_n != v_n:
                    children[u_n].append((v_n, abs_fl))
                    in_flow_sum[v_n] += abs_fl
            # 供水层屏蔽热源节点作为被淹没端；回水层流向由末端负荷向热源汇流，热源回水节点同样可能被下游支管粗差淹没
            blocked_dst = src_nodes if flow_dir_sign > 0.0 else set()
            sorted_seed_nodes = sorted(node_best.keys(), key=lambda nid_s: (-node_best[nid_s][0], node_best[nid_s][2]))
            for u_seed in sorted_seed_nodes:
                rq_u, rv_u, k_u = node_best[u_seed]
                if k_u in swamped_k or abs(rv_u) <= 1.0e-12 or not children[u_seed]:
                    continue
                visited = {u_seed}
                enqueued = {u_seed}
                share_map: Dict[int, float] = {u_seed: 1.0}
                queue = []
                for nxt_c, fl_e in children[u_seed]:
                    if nxt_c not in blocked_dst:
                        denom_in = float(in_flow_sum[nxt_c])
                        if denom_in > 0.0:
                            share_map[nxt_c] = min(1.0, share_map.get(nxt_c, 0.0) + fl_e / denom_in)
                        if nxt_c not in enqueued:
                            enqueued.add(nxt_c)
                            queue.append(nxt_c)
                q_head = 0
                max_steps = min(n_nodes, max(int(max_upwind_hops) * 64, 4096))
                while q_head < len(queue) and q_head < max_steps:
                    v_cur = queue[q_head]
                    q_head += 1
                    if v_cur in visited or v_cur in blocked_dst:
                        continue
                    visited.add(v_cur)
                    share_v = share_map.get(v_cur, 0.0)
                    v_info = node_best.get(v_cur)
                    if v_info is not None:
                        rq_v, rv_v, k_v = v_info
                        same_sign = (rv_v * rv_u) > 0.0
                        asym_ok = (rq_u > rq_v * 1.0001) or (abs(rq_u - rq_v) <= rq_v * 1.0e-4 and k_u < k_v)
                        adv_match = abs(rv_v - rv_u) <= 0.45 * max(abs(rv_v), abs(rv_u))
                        flow_dom_match = (share_v >= 0.65) and (abs(rv_v) <= 1.35 * abs(rv_u))
                        if same_sign and asym_ok and (adv_match or flow_dom_match):
                            swamped_k.add(k_v)
                    for nxt_c, fl_e in children[v_cur]:
                        if nxt_c not in blocked_dst:
                            denom_in = float(in_flow_sum[nxt_c])
                            if denom_in > 0.0 and share_v > 0.0:
                                share_map[nxt_c] = min(1.0, share_map.get(nxt_c, 0.0) + share_v * (fl_e / denom_in))
                            if nxt_c not in enqueued:
                                enqueued.add(nxt_c)
                                queue.append(nxt_c)
            if len(cand_node_map) > len(node_best):
                swamped_nodes = {nid_m for nid_m, (_rq, _rv, k_rep) in node_best.items() if k_rep in swamped_k}
                for k_i, nid_i in cand_node_map.items():
                    if nid_i in swamped_nodes:
                        swamped_k.add(k_i)

        if not swamped_k:
            return list(range(n_c))
        kept = [k_i for k_i in range(n_c) if k_i not in swamped_k]
        if not kept:
            best_conv_k = min(all_cand_node_map.keys(), key=lambda idx_k: -float(cand_ratios[idx_k]))
            return [best_conv_k]
        return kept

    def _attach_pipe_law_plan(self, plan: dict, active) -> dict:
        """在编译后的量测计划中挂载 PIPE_LAW 本构行（行号与无源支路序号），并从回退通道剔除。"""
        net = self.network
        mt_law = int(MEAS_TYPE_CODES.get("PIPE_LAW", -1))
        mt_reg_law = int(MEAS_TYPE_CODES.get("REG_LAW", -1))
        tbl = getattr(active, "table", None)
        if (
            tbl is not None
            and int(tbl.idx.size) == len(active)
            and getattr(tbl, "meas_type_code", None) is not None
            and getattr(tbl, "device_pos", None) is not None
            and int(np.asarray(tbl.meas_type_code).size) == len(active)
        ):
            mt_all = np.asarray(tbl.meas_type_code, dtype=np.int16)
            dp_all = np.asarray(tbl.device_pos, dtype=np.int64)
            rows_pipe = np.flatnonzero(mt_all == mt_law)
            pos_pipe = dp_all[rows_pipe]
            rows_reg = np.flatnonzero(mt_all == mt_reg_law)
            pos_reg = dp_all[rows_reg]
        else:
            pairs_p = [(r, int(m.device_pos)) for r, m in enumerate(active) if str(getattr(m, "meas_type", "")) == "PIPE_LAW"]
            pairs_r = [(r, int(m.device_pos)) for r, m in enumerate(active) if str(getattr(m, "meas_type", "")) == "REG_LAW"]
            rows_pipe = np.asarray([p[0] for p in pairs_p], dtype=np.int64)
            pos_pipe = np.asarray([p[1] for p in pairs_p], dtype=np.int64)
            rows_reg = np.asarray([p[0] for p in pairs_r], dtype=np.int64)
            pos_reg = np.asarray([p[1] for p in pairs_r], dtype=np.int64)
        if rows_pipe.size == 0 and rows_reg.size == 0:
            empty_lr = np.empty(0, dtype=np.int32)
            empty_lp = np.empty(0, dtype=np.int64)
            empty_lr.flags.writeable = False
            empty_lp.flags.writeable = False
            plan["law_rows"] = empty_lr
            plan["law_pidx"] = empty_lp
            plan["reg_law_rows"] = np.empty(0, dtype=np.int32)
            plan["reg_law_i"] = np.empty(0, dtype=np.int32)
            plan["reg_law_j"] = np.empty(0, dtype=np.int32)
            plan["reg_law_is_ratio"] = np.empty(0, dtype=bool)
            plan["reg_law_ratio_pow"] = np.empty(0, dtype=np.float64)
            plan["reg_law_gain"] = np.empty(0, dtype=np.float64)
            plan["reg_law_u_scale"] = 1.0
            plan["reg_law_p_scale"] = 1.0
            return self._finalize_compiled_meas_plan_flags(plan, active)
        lookup = np.full(len(net.edges), -1, dtype=np.int64)
        if net.passive_edge_pos.size:
            lookup[net.passive_edge_pos] = np.arange(net.passive_edge_pos.size, dtype=np.int64)
        reg_lookup = np.full(len(net.edges), -1, dtype=np.int64)
        if net.regulated_edge_pos.size:
            reg_lookup[net.regulated_edge_pos] = net.regulated_edge_pos
        valid_p = (pos_pipe >= 0) & (pos_pipe < lookup.size)
        pidx = np.full(rows_pipe.size, -1, dtype=np.int64)
        pidx[valid_p] = lookup[pos_pipe[valid_p]]
        keep = pidx >= 0
        law_rows_arr = rows_pipe[keep].astype(np.int32)
        law_pidx_arr = np.ascontiguousarray(pidx[keep], dtype=np.int64)
        law_rows_arr.flags.writeable = False
        law_pidx_arr.flags.writeable = False
        plan["law_rows"] = law_rows_arr
        plan["law_pidx"] = law_pidx_arr
        reg_rows_parts = []
        reg_pos_parts = []
        if rows_reg.size > 0:
            reg_rows_parts.append(rows_reg)
            reg_pos_parts.append(pos_reg)
        if rows_pipe.size > 0 and np.any(~keep):
            reg_rows_parts.append(rows_pipe[~keep])
            reg_pos_parts.append(pos_pipe[~keep])
        if reg_rows_parts:
            all_r_rows = reg_rows_parts[0] if len(reg_rows_parts) == 1 else np.concatenate(reg_rows_parts)
            all_r_pos = reg_pos_parts[0] if len(reg_pos_parts) == 1 else np.concatenate(reg_pos_parts)
            valid_r = (all_r_pos >= 0) & (all_r_pos < reg_lookup.size)
            reg_epos = np.full(all_r_rows.size, -1, dtype=np.int64)
            reg_epos[valid_r] = reg_lookup[all_r_pos[valid_r]]
            reg_keep = reg_epos >= 0
        else:
            all_r_rows = np.empty(0, dtype=np.int64)
            reg_epos = np.empty(0, dtype=np.int64)
            reg_keep = np.empty(0, dtype=bool)
        if np.any(reg_keep):
            r_rows_cand = all_r_rows[reg_keep]
            r_ep_cand = reg_epos[reg_keep]
            ct_arr = np.asarray(net.edge_control_type, dtype=object)[r_ep_cand]
            is_rat_m = np.fromiter((str(c) == RATIO_CONTROL for c in ct_arr.tolist()), dtype=bool, count=r_ep_cand.size)
            is_gain_m = np.fromiter((str(c) == GAIN_CONTROL for c in ct_arr.tolist()), dtype=bool, count=r_ep_cand.size)
            ok_reg = is_rat_m | is_gain_m
            r_rows_f = r_rows_cand[ok_reg].astype(np.int32)
            r_ep_f = r_ep_cand[ok_reg]
            plan["reg_law_rows"] = r_rows_f
            plan["reg_law_i"] = net.edge_i[r_ep_f].astype(np.int32)
            plan["reg_law_j"] = net.edge_j[r_ep_f].astype(np.int32)
            plan["reg_law_is_ratio"] = is_rat_m[ok_reg]
            plan["reg_law_ratio_pow"] = np.asarray(net.edge_ratio, dtype=np.float64)[r_ep_f] ** float(net.potential_power)
            plan["reg_law_gain"] = np.asarray(net.edge_pressure_gain, dtype=np.float64)[r_ep_f]
            pi_b_rl, _ = self._pipe_law_parameters()
            p_b_rl = max(float(pi_b_rl) ** (1.0 / float(net.potential_power)), 1.0)
            plan["reg_law_u_scale"] = 1.0 / max(float(pi_b_rl), 1.0)
            plan["reg_law_p_scale"] = 1.0 / p_b_rl
        else:
            plan["reg_law_rows"] = np.empty(0, dtype=np.int32)
            plan["reg_law_i"] = np.empty(0, dtype=np.int32)
            plan["reg_law_j"] = np.empty(0, dtype=np.int32)
            plan["reg_law_is_ratio"] = np.empty(0, dtype=bool)
            plan["reg_law_ratio_pow"] = np.empty(0, dtype=np.float64)
            plan["reg_law_gain"] = np.empty(0, dtype=np.float64)
            plan["reg_law_u_scale"] = 1.0
            plan["reg_law_p_scale"] = 1.0
        if plan.get("fallback_items"):
            law_set = set(int(r) for r in plan["law_rows"].tolist()) | set(int(r) for r in plan["reg_law_rows"].tolist())
            plan["fallback_items"] = [(r, m) for r, m in plan["fallback_items"] if int(r) not in law_set]
        return self._finalize_compiled_meas_plan_flags(plan, active)

    def _finalize_compiled_meas_plan_flags(self, plan: dict, active) -> dict:
        """统一挂载压力按需标志与纯常量端点计划（覆盖无 PIPE_LAW/REG_LAW 的多能耦合端点早返回路径）。"""
        _non_p_fb_mt = (
            "FLOW", "FLOW_FROM", "FLOW_TO",
            "HEAT", "TEMPERATURE", "T_SUPPLY", "T_RETURN", "ENTHALPY",
            "TS_FROM", "TS_TO", "TR_FROM", "TR_TO", "T_FROM", "T_TO", "H_FROM", "H_TO",
        )
        fb_cur = plan.get("fallback_items") or ()
        fb_needs_p = False
        for _, _fb_m in fb_cur:
            if str(_fb_m.meas_type) not in _non_p_fb_mt:
                fb_needs_p = True
                break
        plan["fallback_needs_pressure"] = fb_needs_p
        rl_rows_cur = plan["reg_law_rows"]
        plan["reg_law_needs_pressure"] = bool(
            rl_rows_cur.size > 0 and not bool(np.all(plan["reg_law_is_ratio"]))
        )
        n_act_p = len(active)
        c_rows_p = plan["const_rows"]
        lin2_rows_p = plan.get("lin2_rows")
        is_pure_const = bool(
            n_act_p > 0
            and int(c_rows_p.size) == n_act_p
            and not fb_cur
            and int(plan["p_rows"].size) == 0
            and int(plan["edge_flow_rows"].size) == 0
            and int(plan["lin_rows"].size) == 0
            and (lin2_rows_p is None or int(lin2_rows_p.size) == 0)
            and int(plan["adv_rows"].size) == 0
            and int(plan["zi_rows"].size) == 0
            and int(plan["law_rows"].size) == 0
            and int(rl_rows_cur.size) == 0
            and plan.get("tbal_plan") is None
        )
        plan["is_pure_const"] = is_pure_const
        if is_pure_const:
            c_full = np.zeros(n_act_p, dtype=np.float64)
            c_full[c_rows_p] = plan["const_vals"]
            plan["const_full_values"] = c_full
            plan["const_zero_jac"] = csr_matrix((n_act_p, int(self.state_count)), dtype=np.float64)
        return plan

    def _ensure_regulated_edge_constraints(self) -> None:
        """为压比控制 (RATIO_CONTROL) 与压差控制 (GAIN_CONTROL) 受控支路追加水力本构约束。"""
        if self._reg_law_checked:
            return
        self._reg_law_checked = True
        net = self.network
        reg = np.asarray(net.regulated_edge_pos, dtype=np.int64)
        if reg.size == 0:
            return
        sel_edges: List[int] = []
        for ep in reg.tolist():
            ct = str(net.edge_control_type[ep])
            if ct == RATIO_CONTROL:
                r_val = float(net.edge_ratio[ep])
                if np.isfinite(r_val) and r_val > 0.0:
                    sel_edges.append(int(ep))
            elif ct == GAIN_CONTROL:
                g_val = float(net.edge_pressure_gain[ep])
                if np.isfinite(g_val):
                    sel_edges.append(int(ep))
        if not sel_edges:
            return
        # 统计各节点的直接正常压力量测观测值，防止铭牌设定值强行覆盖多表一致证实已漂移的实测端压
        act_tbl = getattr(self.active_measurements, "table", None)
        node_p_meas: Dict[int, List[float]] = defaultdict(list)
        if act_tbl is not None and int(act_tbl.idx.size) > 0:
            v_a = np.asarray(act_tbl.valid, dtype=bool)
            w_a = np.asarray(act_tbl.weight, dtype=np.float64)
            st_a = measurement_table_status_code(act_tbl)
            dt_a = np.asarray(act_tbl.device_type_code, dtype=np.int16)
            mt_a = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
            dp_a = np.asarray(act_tbl.device_pos, dtype=np.int64)
            val_a = np.asarray(act_tbl.value, dtype=np.float64)
            ok_p = v_a & np.isfinite(w_a) & (w_a > 0.0) & (st_a == MEAS_STATUS_NORMAL) & np.isfinite(val_a) & (dp_a >= 0)
            node_dtc = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Node", -1))
            edge_dtcs = {
                int(DEVICE_TYPE_CODES[k])
                for k in (f"{net.prefix}Pipe", f"{net.prefix}Valve", self._controller_device_type())
                if k in DEVICE_TYPE_CODES
            }
            mt_p = int(MEAS_TYPE_CODES.get("PRESSURE", -1))
            mt_pf = int(MEAS_TYPE_CODES.get("PRESSURE_FROM", -1))
            mt_pt = int(MEAS_TYPE_CODES.get("PRESSURE_TO", -1))
            for r_i in np.flatnonzero(ok_p).tolist():
                dtc_r = int(dt_a[r_i])
                mtc_r = int(mt_a[r_i])
                pos_r = int(dp_a[r_i])
                if dtc_r == node_dtc and mtc_r == mt_p and pos_r < len(net.nodes):
                    node_p_meas[pos_r].append(float(val_a[r_i]))
                elif dtc_r in edge_dtcs and pos_r < len(net.edges):
                    if mtc_r == mt_pf:
                        node_p_meas[int(net.edge_i[pos_r])].append(float(val_a[r_i]))
                    elif mtc_r == mt_pt:
                        node_p_meas[int(net.edge_j[pos_r])].append(float(val_a[r_i]))
        elif self.active_measurements:
            # 补齐非表输入路径下的多表实测端压收集，防止漂移控制器铭牌设定覆盖多表实测
            node_dt_s = f"{net.prefix}Node"
            edge_dt_s = {f"{net.prefix}Pipe", f"{net.prefix}Valve", self._controller_device_type()}
            for m_obj_r in self.active_measurements:
                if not bool(getattr(m_obj_r, "valid", True)):
                    continue
                if int(getattr(m_obj_r, "status", MEAS_STATUS_NORMAL)) != MEAS_STATUS_NORMAL:
                    continue
                w_m = float(getattr(m_obj_r, "weight", 0.0))
                v_m = float(getattr(m_obj_r, "value", np.nan))
                p_m = int(getattr(m_obj_r, "device_pos", -1))
                if not (np.isfinite(w_m) and w_m > 0.0 and np.isfinite(v_m) and p_m >= 0):
                    continue
                dt_m = str(getattr(m_obj_r, "device_type", ""))
                mt_m = str(getattr(m_obj_r, "meas_type", ""))
                if dt_m == node_dt_s and mt_m == "PRESSURE" and p_m < len(net.nodes):
                    node_p_meas[p_m].append(v_m)
                elif dt_m in edge_dt_s and p_m < len(net.edges):
                    if mt_m == "PRESSURE_FROM":
                        node_p_meas[int(net.edge_i[p_m])].append(v_m)
                    elif mt_m == "PRESSURE_TO":
                        node_p_meas[int(net.edge_j[p_m])].append(v_m)
        filtered_edges: List[int] = []
        for ep in sel_edges:
            ni = int(net.edge_i[ep])
            nj = int(net.edge_j[ep])
            vi_list = node_p_meas.get(ni, ())
            vj_list = node_p_meas.get(nj, ())
            # 若两端各自均有多表自洽的真实压力直测（>=2 表且内部偏差 <1e-3），且两端中值与铭牌设定存在偏差，
            # 说明现场控制器实际设定已偏离铭牌值，尊重多表物理实测不强压铭牌硬约束
            if len(vi_list) >= 2 and len(vj_list) >= 2:
                vi_arr = np.asarray(vi_list, dtype=np.float64)
                vj_arr = np.asarray(vj_list, dtype=np.float64)
                pi_med = float(np.median(vi_arr))
                pj_med = float(np.median(vj_arr))
                i_concordant = float(np.max(np.abs(vi_arr - pi_med))) <= 1.0e-3 * max(abs(pi_med), 1.0)
                j_concordant = float(np.max(np.abs(vj_arr - pj_med))) <= 1.0e-3 * max(abs(pj_med), 1.0)
                if i_concordant and j_concordant:
                    ct_ep = str(net.edge_control_type[ep])
                    if ct_ep == RATIO_CONTROL:
                        law_err = abs(pj_med - float(net.edge_ratio[ep]) * pi_med)
                    else:
                        law_err = abs(pj_med - pi_med - float(net.edge_pressure_gain[ep]))
                    if law_err > 1.0e-3 * max(abs(pi_med), abs(pj_med), 1.0):
                        continue
            filtered_edges.append(ep)
        if not filtered_edges:
            return
        sel_arr = np.asarray(filtered_edges, dtype=np.int64)
        reg_law_mtc = int(MEAS_TYPE_CODES.get("REG_LAW", MEAS_TYPE_REG_LAW))
        ctrl_dt = self._controller_device_type()
        valve_dt = f"{net.prefix}Valve"
        pipe_dt = f"{net.prefix}Pipe"
        dev_types_e: List[str] = []
        dev_type_codes_e: List[int] = []
        for ep in filtered_edges:
            ek_u = str(net.edge_kind[ep]).upper()
            if ek_u == "VALVE":
                dt_ep = valve_dt
            elif ek_u == "PIPE":
                dt_ep = pipe_dt
            else:
                dt_ep = ctrl_dt
            dev_types_e.append(dt_ep)
            dev_type_codes_e.append(int(DEVICE_TYPE_CODES.get(dt_ep, 0)))
        names_e = [str(net.edge_name[ep]) for ep in filtered_edges]
        n_reg_law = len(filtered_edges)
        # 使用独立量测类型 REG_LAW（与无源管混合本构 PIPE_LAW 彻底解耦），权重 1e4 且受 BDR 硬保护
        self._append_virtual_constraint_measurements(
            names=[f"constraint_reg_law_{nm}" for nm in names_e],
            device_types=dev_types_e,
            device_names=names_e,
            meas_types=["REG_LAW"] * n_reg_law,
            weights=np.full(n_reg_law, 1.0e4, dtype=np.float64),
            device_type_codes=np.asarray(dev_type_codes_e, dtype=np.int16),
            meas_type_codes=np.full(n_reg_law, reg_law_mtc, dtype=np.int16),
            device_pos=sel_arr,
        )

    @staticmethod
    def _weighted_objective(weight: np.ndarray, residual: np.ndarray) -> float:
        """安全计算流体 WLS 目标 ``sum_i w_i * r_i^2``，先屏蔽零权与非正/非有限权重杜绝 ``0.0 * Inf = NaN``。"""
        w_arr = np.asarray(weight, dtype=np.float64).ravel()
        r_arr = np.asarray(residual, dtype=np.float64).ravel()
        w_pos = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
        r_safe = np.where(w_pos > 0.0, r_arr, 0.0)
        return float(np.dot(w_pos, r_safe * r_safe))

    @staticmethod
    def _is_heat_load_pure_leaf_return(net: FluidNetworkData, pos: int) -> bool:
        """判断热负荷回水节点是否纯单负荷无混流叶节点（无多负荷共点、无合流、无热源/换热器接入）。"""
        if not (bool(net.load_explicit_return[pos]) or abs(float(net.load_flow_set[pos])) > 1.0e-12):
            return False
        rn = int(net.load_return_node_pos[pos])
        n_load_at_ret = int(np.count_nonzero(np.asarray(net.load_return_node_pos, dtype=np.int64) == rn))
        if n_load_at_ret > 1:
            return False
        deg_ret = int(
            np.count_nonzero(np.asarray(net.edge_i, dtype=np.int64) == rn)
            + np.count_nonzero(np.asarray(net.edge_j, dtype=np.int64) == rn)
        )
        if deg_ret >= 2:
            return False
        src_ret = getattr(net, "source_return_node_pos", None)
        if src_ret is not None and len(src_ret) > 0 and int(np.count_nonzero(np.asarray(src_ret, dtype=np.int64) == rn)) > 0:
            return False
        exch_pri_ret = getattr(net, "exchanger_primary_return", None)
        exch_sec_ret = getattr(net, "exchanger_secondary_return", None)
        if exch_pri_ret is not None and len(exch_pri_ret) > 0 and int(np.count_nonzero(np.asarray(exch_pri_ret, dtype=np.int64) == rn)) > 0:
            return False
        if exch_sec_ret is not None and len(exch_sec_ret) > 0 and int(np.count_nonzero(np.asarray(exch_sec_ret, dtype=np.int64) == rn)) > 0:
            return False
        return True

    @staticmethod
    def _is_steam_source_mixing_node(net: FluidNetworkData, pos: int) -> bool:
        """判断蒸汽源/储汽节点是否多源共点或管段度>=2的混流节点。"""
        sn = int(net.source_supply_node_pos[pos])
        n_src_at_sup = int(np.count_nonzero(np.asarray(net.source_supply_node_pos, dtype=np.int64) == sn))
        if n_src_at_sup > 1:
            return True
        deg_sup = int(
            np.count_nonzero(np.asarray(net.edge_i, dtype=np.int64) == sn)
            + np.count_nonzero(np.asarray(net.edge_j, dtype=np.int64) == sn)
        )
        return deg_sup >= 2

    def _ensure_pipe_law_constraints(self) -> None:
        """为全部无源支路追加 PIPE_LAW 本构等式虚拟量测（z = 0，权重 1/ε²）。"""
        if self._pipe_law_checked:
            return
        self._pipe_law_checked = True
        net = self.network
        passive = np.asarray(net.passive_edge_pos, dtype=np.int64)
        if passive.size == 0:
            return
        law_mtc = int(MEAS_TYPE_CODES.get("PIPE_LAW", 0))
        w_law = float(self.PIPE_LAW_WEIGHT)
        self._refresh_pipe_law_sigma(self.initial_state(flat_start=False))
        kinds = np.asarray(net.edge_kind, dtype=object)[passive]
        def _kind_to_dtype(raw_k) -> str:
            kl = str(raw_k).strip().lower()
            if kl == "valve":
                return f"{net.prefix}Valve"
            if kl == "pump":
                return f"{net.prefix}Pump"
            if kl == "compressor":
                return f"{net.prefix}Compressor"
            if kl in {"pressure_reducer", "pressurereducer"}:
                return f"{net.prefix}PressureReducer"
            return f"{net.prefix}Pipe"

        dtypes = np.asarray([_kind_to_dtype(k) for k in kinds.tolist()], dtype=object)
        dtcs = np.asarray([int(DEVICE_TYPE_CODES.get(str(d), 0)) for d in dtypes.tolist()], dtype=np.int16)
        names_e = [str(net.edge_name[p]) for p in passive.tolist()]
        n_law = int(passive.size)
        self._append_virtual_constraint_measurements(
            names=[f"constraint_pipe_law_{nm}" for nm in names_e],
            device_types=dtypes,
            device_names=names_e,
            meas_types=["PIPE_LAW"] * n_law,
            weights=np.full(n_law, w_law, dtype=np.float64),
            device_type_codes=dtcs,
            meas_type_codes=np.full(n_law, law_mtc, dtype=np.int16),
            device_pos=passive.copy(),
        )

    def _append_virtual_constraint_measurements(
        self,
        *,
        names: Sequence[str],
        device_types: Sequence[str],
        device_names: Sequence[str],
        meas_types: Sequence[str],
        weights: np.ndarray,
        device_type_codes: np.ndarray,
        meas_type_codes: np.ndarray,
        device_pos: np.ndarray,
    ) -> None:
        """向 active_measurements 与 measurements 统一追加虚拟硬约束量测（表视图快速路径与对象列表回退）。"""
        n_new = int(device_pos.size)
        if n_new <= 0:
            return
        all_tbl = getattr(self.measurements, "table", None)
        act_tbl = getattr(self.active_measurements, "table", None)
        if all_tbl is not None and int(all_tbl.idx.size) > 0:
            next_idx = int(np.max(all_tbl.idx)) + 1
            if len(self.measurements) > int(all_tbl.idx.size):
                for tpos in range(int(all_tbl.idx.size), len(self.measurements)):
                    next_idx = max(next_idx, int(self.measurements[tpos].idx) + 1)
        else:
            next_idx = max((int(item.idx) for item in self.measurements), default=0) + 1
        if act_tbl is not None and int(act_tbl.idx.size) > 0:
            next_idx = max(next_idx, int(np.max(act_tbl.idx)) + 1)

        w_arr = np.asarray(weights, dtype=np.float64)
        dtc_arr = np.asarray(device_type_codes, dtype=np.int16)
        mtc_arr = np.asarray(meas_type_codes, dtype=np.int16)
        dpos_arr = np.asarray(device_pos, dtype=np.int64)
        if (
            isinstance(self.active_measurements, TableBackedMeasurementList)
            and act_tbl is not None
            and int(act_tbl.idx.size) == len(self.active_measurements)
        ):
            has_str_cols = int(act_tbl.name.size) == int(act_tbl.idx.size)
            dev_names_dict = getattr(act_tbl, "device_names", None)
            dn_id = None
            if dev_names_dict is not None and getattr(act_tbl, "device_name_id", None) is not None:
                dn_list = [str(v) for v in np.asarray(dev_names_dict, dtype=object).tolist()]
                dn_map = {nm: idx_n for idx_n, nm in enumerate(dn_list)}
                dn_id = np.empty(n_new, dtype=np.int64)
                for k_i, nm_dev in enumerate(device_names):
                    nm_s = str(nm_dev)
                    if nm_s not in dn_map:
                        dn_map[nm_s] = len(dn_list)
                        dn_list.append(nm_s)
                    dn_id[k_i] = dn_map[nm_s]
                dev_names_dict = np.asarray(dn_list, dtype=object)
                act_tbl.device_names = dev_names_dict

            extra_tbl = MeasurementTable(
                idx=np.arange(next_idx, next_idx + n_new, dtype=np.int64),
                name=(np.asarray(names, dtype=object) if has_str_cols else np.empty(0, dtype=object)),
                device_type=(np.asarray(device_types, dtype=object) if has_str_cols else np.empty(0, dtype=object)),
                device_name=(np.asarray(device_names, dtype=object) if has_str_cols else np.empty(0, dtype=object)),
                meas_type=(np.asarray(meas_types, dtype=object) if has_str_cols else np.empty(0, dtype=object)),
                weight=w_arr,
                valid=np.ones(n_new, dtype=bool),
                value=np.zeros(n_new, dtype=np.float64),
                device_type_code=dtc_arr,
                angle_mask=np.zeros(n_new, dtype=bool),
                status_code=np.full(n_new, MEAS_STATUS_NORMAL, dtype=np.int16),
                meas_type_code=mtc_arr,
                device_pos=dpos_arr.copy(),
                device_name_id=dn_id,
                device_names=dev_names_dict,
            )
            merged_act = concat_measurement_tables(act_tbl, extra_tbl)
            merged_act.device_names = dev_names_dict
            self.active_measurements = TableBackedMeasurementList(merged_act, normalized=True)
            if isinstance(self.measurements, TableBackedMeasurementList):
                all_tbl_cur = (
                    all_tbl
                    if (all_tbl is not None and int(all_tbl.idx.size) == len(self.measurements))
                    else measurement_table_from_measurements(self.measurements)
                )
                has_all_str = int(all_tbl_cur.name.size) == int(all_tbl_cur.idx.size)
                all_dn_dict = getattr(all_tbl_cur, "device_names", None)
                all_dn_id = None
                if all_dn_dict is not None and getattr(all_tbl_cur, "device_name_id", None) is not None:
                    all_dn_list = [str(v) for v in np.asarray(all_dn_dict, dtype=object).tolist()]
                    all_dn_map = {nm: idx_n for idx_n, nm in enumerate(all_dn_list)}
                    all_dn_id = np.empty(n_new, dtype=np.int64)
                    for k_i, nm_dev in enumerate(device_names):
                        nm_s = str(nm_dev)
                        if nm_s not in all_dn_map:
                            all_dn_map[nm_s] = len(all_dn_list)
                            all_dn_list.append(nm_s)
                        all_dn_id[k_i] = all_dn_map[nm_s]
                    all_dn_dict = np.asarray(all_dn_list, dtype=object)
                    all_tbl_cur.device_names = all_dn_dict
                extra_all_tbl = MeasurementTable(
                    idx=extra_tbl.idx.copy(),
                    name=(np.asarray(names, dtype=object) if has_all_str else np.empty(0, dtype=object)),
                    device_type=(np.asarray(device_types, dtype=object) if has_all_str else np.empty(0, dtype=object)),
                    device_name=(np.asarray(device_names, dtype=object) if has_all_str else np.empty(0, dtype=object)),
                    meas_type=(np.asarray(meas_types, dtype=object) if has_all_str else np.empty(0, dtype=object)),
                    weight=w_arr.copy(),
                    valid=np.ones(n_new, dtype=bool),
                    value=np.zeros(n_new, dtype=np.float64),
                    device_type_code=dtc_arr.copy(),
                    angle_mask=np.zeros(n_new, dtype=bool),
                    status_code=np.full(n_new, MEAS_STATUS_NORMAL, dtype=np.int16),
                    meas_type_code=mtc_arr.copy(),
                    device_pos=dpos_arr.copy(),
                    device_name_id=all_dn_id,
                    device_names=all_dn_dict,
                )
                n_all_before_vc = int(all_tbl_cur.idx.size)
                merged_all = concat_measurement_tables(all_tbl_cur, extra_all_tbl)
                merged_all.device_names = all_dn_dict
                old_pf_vc = getattr(all_tbl_cur, "prefilter_reason", None)
                if old_pf_vc is not None and int(np.asarray(old_pf_vc).size) == n_all_before_vc:
                    merged_all.prefilter_reason = np.concatenate(
                        (np.asarray(old_pf_vc, dtype=object), np.full(n_new, "", dtype=object))
                    )
                if self._active_source_rows_fast is not None:
                    self._active_source_rows_fast = np.concatenate(
                        (
                            np.asarray(self._active_source_rows_fast, dtype=np.int64),
                            np.arange(n_all_before_vc, n_all_before_vc + n_new, dtype=np.int64),
                        )
                    )
                self.measurements = TableBackedMeasurementList(merged_all, normalized=self.measurements.normalized)
            else:
                self.measurements.extend(
                    Measurement(
                        next_idx + k_i,
                        str(names[k_i]),
                        str(device_types[k_i]),
                        str(device_names[k_i]),
                        str(meas_types[k_i]),
                        float(w_arr[k_i]),
                        True,
                        0.0,
                        status=MEAS_STATUS_NORMAL,
                        device_type_code=int(dtc_arr[k_i]),
                        meas_type_code=int(mtc_arr[k_i]),
                        device_pos=int(dpos_arr[k_i]),
                    )
                    for k_i in range(n_new)
                )
            self._rebuild_measurement_groups()
            return

        new_objs = [
            Measurement(
                next_idx + k_i,
                str(names[k_i]),
                str(device_types[k_i]),
                str(device_names[k_i]),
                str(meas_types[k_i]),
                float(w_arr[k_i]),
                True,
                0.0,
                status=MEAS_STATUS_NORMAL,
                device_type_code=int(dtc_arr[k_i]),
                meas_type_code=int(mtc_arr[k_i]),
                device_pos=int(dpos_arr[k_i]),
            )
            for k_i in range(n_new)
        ]
        self.measurements.extend(new_objs)
        self.active_measurements.extend(new_objs)
        self._rebuild_measurement_groups()

    def _load_measurements(self) -> MeasurementList:
        if self._provided_measurements is not None:
            if isinstance(self._provided_measurements, TableBackedMeasurementList) and getattr(self._provided_measurements, "table", None) is not None:
                src_tbl = self._provided_measurements.table
                cloned_tbl = copy.copy(src_tbl)
                for _fld_c in (
                    "idx",
                    "name",
                    "device_type",
                    "device_name",
                    "meas_type",
                    "weight",
                    "valid",
                    "value",
                    "device_type_code",
                    "angle_mask",
                    "status_code",
                    "meas_type_code",
                    "device_pos",
                    "device_name_id",
                    "device_names",
                    "prefilter_reason",
                ):
                    _arr_c = getattr(src_tbl, _fld_c, None)
                    if _arr_c is not None:
                        setattr(cloned_tbl, _fld_c, np.asarray(_arr_c).copy())
                return TableBackedMeasurementList(
                    cloned_tbl,
                    normalized=bool(getattr(self._provided_measurements, "normalized", False)),
                )
            return MeasurementList(self._provided_measurements)
        if self.measurement_file is None:
            raise ValueError("measurement_file or measurements is required")
        # 优先走 C++17 单遍 .meas 高速解析核并直接返回延迟物化 TableBackedMeasurementList（0 对象装箱）
        try:
            ppc = build_meas_ppc_from_e_file(
                self.measurement_file,
                include_strings=False,
                include_matrix=False,
            )
            if ppc is not None and "idx_array" in ppc:
                if int(ppc["idx_array"].size) == 0:
                    return MeasurementList()
                return measurement_list_from_meas_ppc(ppc)
        except Exception:
            pass
        loaded = Measurement.read_from_file(self.measurement_file)
        return MeasurementList(list(loaded))

    def _device_position(self, measurement: Measurement) -> int:
        net = self.network
        device_type = _DEVICE_TYPE_ALIASES.get(
            str(measurement.device_type),
            str(measurement.device_type),
        )
        name = str(measurement.device_name)
        prefix = net.prefix
        if device_type == f"{prefix}Node":
            return int(net.node_pos_by_name.get(name, -1))
        if device_type in {
            f"{prefix}Pipe",
            f"{prefix}Valve",
            self._controller_device_type(),
        }:
            return int(net.edge_pos_by_name.get(name, -1))
        if device_type == f"{prefix}Source":
            return int(net.source_pos_by_name.get(name, -1))
        if device_type == f"{prefix}Storage":
            return int(net.storage_pos_by_name.get(name, -1))
        if device_type == f"{prefix}Load":
            return int(net.load_pos_by_name.get(name, -1))
        if net.thermal and device_type == "HeatExchanger":
            return int(net.exchanger_pos_by_name.get(name, -1))
        return -1

    def _controller_device_type(self) -> str:
        if self.network.thermal or self.network.prefix == "Water":
            return f"{self.network.prefix}Pump"
        if self.network.steam:
            return "SteamPressureReducer"
        return f"{self.network.prefix}Compressor"

    def _source_device_types(self) -> frozenset[str]:
        prefix = self.network.prefix
        return frozenset((f"{prefix}Source", f"{prefix}Storage"))

    def _supported_meas_types_by_device_group(self) -> Tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
        """返回与 evaluate() 严格一致的 (node, edge_explicit_ret, edge_implicit_ret, source, load, exchanger) 合法量测集合。"""
        net = self.network
        node_mt = {"PRESSURE"}
        edge_common = {"FLOW", "FLOW_FROM", "FLOW_TO", "PRESSURE_FROM", "PRESSURE_TO"}
        edge_exp = set(edge_common)
        edge_imp = set(edge_common)
        src_mt = {"FLOW", "PRESSURE", "PRESSURE_FROM", "PRESSURE_TO"}
        load_mt = {"FLOW", "PRESSURE", "PRESSURE_FROM", "PRESSURE_TO"}
        exch_mt: set[str] = set()
        if net.thermal:
            node_mt.update(("T_SUPPLY", "T_RETURN", "TEMPERATURE"))
            edge_exp.update(("T_FROM", "T_TO"))
            edge_imp.update(("TS_FROM", "TS_TO", "TR_FROM", "TR_TO"))
            src_mt.update(("T_SUPPLY", "T_RETURN", "HEAT"))
            load_mt.update(("T_SUPPLY", "T_RETURN", "HEAT"))
            exch_mt.update(("FLOW_FROM", "FLOW_TO", "PRESSURE_FROM", "PRESSURE_TO", "TS_FROM", "TR_FROM", "TR_TO", "TS_TO", "HEAT"))
        if net.steam:
            node_mt.update(("ENTHALPY", "TEMPERATURE"))
            edge_exp.update(("H_FROM", "H_TO", "T_FROM", "T_TO"))
            edge_imp.update(("H_FROM", "H_TO", "T_FROM", "T_TO"))
            src_mt.update(("ENTHALPY", "TEMPERATURE"))
            load_mt.update(("ENTHALPY", "TEMPERATURE", "HEAT"))
        return (
            frozenset(node_mt),
            frozenset(edge_exp),
            frozenset(edge_imp),
            frozenset(src_mt),
            frozenset(load_mt),
            frozenset(exch_mt),
        )

    def _supported_measurement_combo_mask(
        self,
        dt_code: np.ndarray,
        mt_code: np.ndarray,
        device_pos: np.ndarray,
        *,
        node_dt: int,
        edge_mask: np.ndarray,
        src_dt: int,
        sto_dt: int,
        load_dt: int,
        exch_dt: int,
    ) -> np.ndarray:
        """向量化校验 (介质, 设备类型, 显/隐式回水, 量测类型) 合法组合，杜绝非法组合穿透至 evaluate() 产生 NaN。"""
        net = self.network
        node_mt, edge_exp_mt, edge_imp_mt, src_mt, load_mt, exch_mt = self._supported_meas_types_by_device_group()

        def _codes(names: frozenset[str]) -> np.ndarray:
            return np.asarray([int(MEAS_TYPE_CODES[m]) for m in names if m in MEAS_TYPE_CODES], dtype=np.int16)

        combo_ok = np.zeros(dt_code.size, dtype=bool)
        is_node = dt_code == node_dt
        if np.any(is_node):
            combo_ok[is_node] = np.isin(mt_code[is_node], _codes(node_mt))
        if np.any(edge_mask):
            if net.thermal:
                valid_e = edge_mask & (device_pos >= 0) & (device_pos < int(net.edge_i.size))
                if np.any(valid_e):
                    e_rows = np.flatnonzero(valid_e)
                    e_i = net.edge_i[device_pos[e_rows]]
                    e_j = net.edge_j[device_pos[e_rows]]
                    exp_flags = np.asarray(net.node_explicit_return[e_i], dtype=bool) | np.asarray(net.node_explicit_return[e_j], dtype=bool)
                    if np.any(exp_flags):
                        r_exp = e_rows[exp_flags]
                        combo_ok[r_exp] = np.isin(mt_code[r_exp], _codes(edge_exp_mt))
                    if np.any(~exp_flags):
                        r_imp = e_rows[~exp_flags]
                        combo_ok[r_imp] = np.isin(mt_code[r_imp], _codes(edge_imp_mt))
            else:
                combo_ok[edge_mask] = np.isin(mt_code[edge_mask], _codes(edge_imp_mt))
        is_src = (dt_code == src_dt) | (dt_code == sto_dt)
        if np.any(is_src):
            combo_ok[is_src] = np.isin(mt_code[is_src], _codes(src_mt))
        is_load = dt_code == load_dt
        if np.any(is_load):
            combo_ok[is_load] = np.isin(mt_code[is_load], _codes(load_mt))
        if exch_dt >= 0:
            is_exch = dt_code == exch_dt
            if np.any(is_exch):
                combo_ok[is_exch] = np.isin(mt_code[is_exch], _codes(exch_mt))
        return combo_ok

    def _is_supported_measurement_combo(self, device_type: str, meas_type: str, device_pos: int) -> bool:
        """单条量测的 (介质, 设备类型, 显/隐式回水, 量测类型) 合法组合校验。"""
        net = self.network
        prefix = net.prefix
        node_mt, edge_exp_mt, edge_imp_mt, src_mt, load_mt, exch_mt = self._supported_meas_types_by_device_group()
        if device_type == f"{prefix}Node":
            return meas_type in node_mt
        if device_type in {f"{prefix}Pipe", f"{prefix}Valve", self._controller_device_type()}:
            if net.thermal:
                if 0 <= int(device_pos) < int(net.edge_i.size):
                    i_node = int(net.edge_i[int(device_pos)])
                    j_node = int(net.edge_j[int(device_pos)])
                    is_exp_e = bool(net.node_explicit_return[i_node]) or bool(net.node_explicit_return[j_node])
                    return meas_type in (edge_exp_mt if is_exp_e else edge_imp_mt)
                return False
            return meas_type in edge_imp_mt
        if device_type in self._source_device_types():
            return meas_type in src_mt
        if device_type == f"{prefix}Load":
            return meas_type in load_mt
        if net.thermal and device_type == "HeatExchanger":
            return meas_type in exch_mt
        return False

    def _install_measurement_runtime(self) -> None:
        net = self.network
        prefix = net.prefix
        raw_table = getattr(self.measurements, "table", None)
        if (
            isinstance(self.measurements, TableBackedMeasurementList)
            and raw_table is not None
            and int(raw_table.idx.size) == len(self.measurements)
            and getattr(raw_table, "device_name_id", None) is not None
            and getattr(raw_table, "device_names", None) is not None
            and getattr(raw_table, "meas_type_code", None) is not None
        ):
            # 全向量化零对象绑定与预过滤快路径（适用于 10 ~ 100k+ 节点超大 .meas 文件）
            n_all = int(raw_table.idx.size)
            dt_code = np.asarray(raw_table.device_type_code, dtype=np.int16).copy()
            mt_code = np.asarray(raw_table.meas_type_code, dtype=np.int16)
            dn_id = np.asarray(raw_table.device_name_id, dtype=np.int32)
            dev_names_list = [str(x) for x in np.asarray(raw_table.device_names, dtype=object).tolist()]
            n_uniq_names = len(dev_names_list)

            # 别名设备类型码归一化（HeatSource2 -> HeatSource, HeatLoad2 -> HeatLoad）
            for alias_name, canon_name in _DEVICE_TYPE_ALIASES.items():
                a_code = DEVICE_TYPE_CODES.get(alias_name)
                c_code = DEVICE_TYPE_CODES.get(canon_name)
                if a_code is not None and c_code is not None and a_code != c_code:
                    dt_code[dt_code == a_code] = c_code
            # 兜底：若存在未知码 (0) 且原表保留了 device_type 字符串列，按别名表补做归一化
            if np.any(dt_code == 0):
                dt_str_raw = getattr(raw_table, "device_type", None)
                if dt_str_raw is not None and int(np.asarray(dt_str_raw).size) == n_all:
                    dt_str_arr = np.asarray(dt_str_raw, dtype=object)
                    for alias_name, canon_name in _DEVICE_TYPE_ALIASES.items():
                        c_code = DEVICE_TYPE_CODES.get(canon_name)
                        if c_code is not None:
                            dt_code[(dt_code == 0) & (dt_str_arr == alias_name)] = c_code

            node_dt = int(DEVICE_TYPE_CODES.get(f"{prefix}Node", -1))
            pipe_dt = int(DEVICE_TYPE_CODES.get(f"{prefix}Pipe", -1))
            valve_dt = int(DEVICE_TYPE_CODES.get(f"{prefix}Valve", -1))
            ctrl_dt = int(DEVICE_TYPE_CODES.get(self._controller_device_type(), -1))
            src_dt = int(DEVICE_TYPE_CODES.get(f"{prefix}Source", -1))
            sto_dt = int(DEVICE_TYPE_CODES.get(f"{prefix}Storage", -1))
            load_dt = int(DEVICE_TYPE_CODES.get(f"{prefix}Load", -1))
            exch_dt = int(DEVICE_TYPE_CODES.get("HeatExchanger", -1)) if net.thermal else -1

            device_pos = np.full(n_all, -1, dtype=np.int64)
            valid_dn = (dn_id >= 0) & (dn_id < n_uniq_names)

            def _bind_group(mask: np.ndarray, lookup: Dict[str, int]) -> None:
                if not lookup or not np.any(mask):
                    return
                idx_rows = np.flatnonzero(mask & valid_dn)
                if idx_rows.size == 0:
                    return
                # 先在去重设备名表上查一次字典，再 O(1) 向量化索引写回
                mapped_ids = np.fromiter((lookup.get(nm, -1) for nm in dev_names_list), dtype=np.int64, count=n_uniq_names)
                device_pos[idx_rows] = mapped_ids[dn_id[idx_rows]]

            _bind_group(dt_code == node_dt, net.node_pos_by_name)
            edge_mask = (dt_code == pipe_dt) | (dt_code == valve_dt) | (dt_code == ctrl_dt)
            _bind_group(edge_mask, net.edge_pos_by_name)
            _bind_group(dt_code == src_dt, net.source_pos_by_name)
            _bind_group(dt_code == sto_dt, net.storage_pos_by_name)
            _bind_group(dt_code == load_dt, net.load_pos_by_name)
            if exch_dt >= 0:
                _bind_group(dt_code == exch_dt, net.exchanger_pos_by_name)

            allowed_dt_codes = [c for c in (node_dt, pipe_dt, valve_dt, ctrl_dt, src_dt, sto_dt, load_dt, exch_dt) if c >= 0]
            supported_mt_codes = np.asarray(
                [int(MEAS_TYPE_CODES[m]) for m in SUPPORTED_MEASUREMENT_TYPES if m in MEAS_TYPE_CODES],
                dtype=np.int16,
            )
            dt_ok = np.isin(dt_code, np.asarray(allowed_dt_codes, dtype=np.int16))
            mt_ok = np.isin(mt_code, supported_mt_codes) & self._supported_measurement_combo_mask(
                dt_code,
                mt_code,
                device_pos,
                node_dt=node_dt,
                edge_mask=edge_mask,
                src_dt=src_dt,
                sto_dt=sto_dt,
                load_dt=load_dt,
                exch_dt=exch_dt,
            )
            raw_valid = np.asarray(raw_table.valid, dtype=bool)
            raw_weight = np.asarray(raw_table.weight, dtype=np.float64)
            raw_value = np.asarray(raw_table.value, dtype=np.float64)
            raw_status = measurement_table_status_code(raw_table)

            # 按需识别停运/关闭/死岛流体设备（仅扫描属于本网但未进入活网表的行）
            inactive_by_type = getattr(net, "inactive_device_names_by_type", None) or {}
            is_dead_or_inactive = np.zeros(n_all, dtype=bool)
            if inactive_by_type:
                dead_candidates = np.flatnonzero(dt_ok & (device_pos < 0) & valid_dn)
                if dead_candidates.size:
                    inactive_by_code = {
                        int(DEVICE_TYPE_CODES[dtype]): name_set
                        for dtype, name_set in inactive_by_type.items()
                        if dtype in DEVICE_TYPE_CODES and name_set
                    }
                    if inactive_by_code:
                        for r in dead_candidates.tolist():
                            dset = inactive_by_code.get(int(dt_code[r]))
                            if dset and dev_names_list[int(dn_id[r])] in dset:
                                is_dead_or_inactive[r] = True

            from secore.meas_prefilter import (
                build_fluid_device_limits_lookup,
                evaluate_fluid_measurement_prefilter,
            )

            p_hint_codes = np.asarray(
                [int(MEAS_TYPE_CODES[k]) for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO") if k in MEAS_TYPE_CODES],
                dtype=np.int16,
            )
            p_raw_sel = raw_value[dt_ok & raw_valid & (raw_status == MEAS_STATUS_NORMAL) & np.isin(mt_code, p_hint_codes)]
            p_raw_sel = p_raw_sel[np.isfinite(p_raw_sel) & (p_raw_sel > 0.0)]
            p_meas_hint = None
            if p_raw_sel.size >= 4:
                q25_ph, q75_ph = np.percentile(p_raw_sel, (25.0, 75.0))
                p_meas_hint = float(q75_ph) + 1.5 * max(float(q75_ph - q25_ph), 0.1 * float(q75_ph))
            elif p_raw_sel.size > 0:
                p_meas_hint = float(np.median(p_raw_sel))

            fluid_device_limits = build_fluid_device_limits_lookup(
                net,
                node_dt=node_dt,
                pipe_dt=pipe_dt,
                valve_dt=valve_dt,
                ctrl_dt=ctrl_dt,
                src_dt=src_dt,
                sto_dt=sto_dt,
                load_dt=load_dt,
                exch_dt=exch_dt,
                pressure_meas_upper_hint=p_meas_hint,
            )
            pf_keep, pf_reasons = evaluate_fluid_measurement_prefilter(
                values=raw_value,
                weights=raw_weight,
                raw_valid=raw_valid,
                raw_status=raw_status,
                meas_type_code=mt_code,
                params=self.params,
                is_dead_or_inactive=is_dead_or_inactive,
                device_type_code=dt_code,
                device_pos=device_pos,
                device_limits_lookup=fluid_device_limits,
            )
            active_mask = dt_ok & (device_pos >= 0) & mt_ok & pf_keep

            raw_table.device_type_code = dt_code
            raw_table.device_pos = device_pos
            raw_table.valid = active_mask.copy()
            setattr(raw_table, "prefilter_reason", pf_reasons)

            act_rows = np.flatnonzero(active_mask)
            active_table = MeasurementTable(
                idx=np.asarray(raw_table.idx, dtype=np.int64)[act_rows],
                name=np.empty(0, dtype=object),
                device_type=np.empty(0, dtype=object),
                device_name=np.empty(0, dtype=object),
                meas_type=np.empty(0, dtype=object),
                weight=raw_weight[act_rows],
                valid=np.ones(act_rows.size, dtype=bool),
                value=raw_value[act_rows],
                device_type_code=dt_code[act_rows],
                angle_mask=np.zeros(act_rows.size, dtype=bool),
                status_code=raw_status[act_rows].copy(),
                meas_type_code=mt_code[act_rows],
                device_pos=device_pos[act_rows],
                device_name_id=dn_id[act_rows],
                device_names=np.asarray(raw_table.device_names, dtype=object),
            )
            self.active_measurements = TableBackedMeasurementList(active_table, normalized=True)

            bad_rows = np.flatnonzero(~active_mask)
            self._prefiltered_count_fast = int(bad_rows.size)
            self._prefilter_reason_counts: Dict[str, int] = {}
            all_pf_reasons = np.full(n_all, "", dtype=object)
            if bad_rows.size > 0:
                b_dt_ok = dt_ok[bad_rows]
                b_dead = is_dead_or_inactive[bad_rows]
                b_dpos = device_pos[bad_rows]
                b_mt_ok = mt_ok[bad_rows]
                b_pfr = np.asarray(pf_reasons, dtype=object)[bad_rows]
                b_val = raw_valid[bad_rows]
                reasons_arr = np.where(
                    ~b_dt_ok,
                    "foreign network measurement",
                    np.where(
                        b_dead,
                        np.where(b_pfr != "", b_pfr, "dead_island"),
                        np.where(
                            b_dpos < 0,
                            "unknown device",
                            np.where(
                                ~b_mt_ok,
                                "unsupported measurement type",
                                np.where(b_pfr != "", b_pfr, np.where(~b_val, "invalid", "zero weight")),
                            ),
                        ),
                    ),
                )
                all_pf_reasons[bad_rows] = reasons_arr
                # 同步挂载到原始表（表驱动结果与 E 文件输出直接复用，超大规模无需物化数十万 Python 对象）
                raw_table.prefilter_reason = all_pf_reasons
                raw_table.valid[bad_rows] = False
                u_keys, u_cnts = np.unique(reasons_arr.astype(str), return_counts=True)
                self._prefilter_reason_counts = {str(k): int(c) for k, c in zip(u_keys.tolist(), u_cnts.tolist())}
            else:
                raw_table.prefilter_reason = all_pf_reasons
            self._active_source_rows_fast = act_rows.copy()
            if bad_rows.size == 0:
                self.prefiltered_measurements = []
            elif bad_rows.size <= 2048:
                prefiltered = []
                for r, rsn in zip(bad_rows.tolist(), all_pf_reasons[bad_rows].tolist()):
                    m_obj = measurement_from_table_row(raw_table, r)
                    m_obj.valid = False
                    prefiltered.append((m_obj, str(rsn)))
                self.prefiltered_measurements = prefiltered
            else:
                # 超大规模下跳过数十万条无效行的对象物化，通过 raw_table.prefilter_reason 与 _active_source_rows_fast 完整保留表级预过滤明细
                self.prefiltered_measurements = []
            self._rebuild_measurement_groups()
            return

        from secore.meas_prefilter import (
            build_fluid_device_limits_lookup,
            check_single_fluid_measurement_prefilter,
        )

        ctrl_type = (
            f"{prefix}Pump"
            if (net.thermal or prefix == "Water")
            else (f"{prefix}PressureReducer" if net.steam else f"{prefix}Compressor")
        )
        p_obj_vals = [
            float(m.value)
            for m in self.measurements
            if getattr(m, "valid", True)
            and int(getattr(m, "status", 0)) == MEAS_STATUS_NORMAL
            and str(_DEVICE_TYPE_ALIASES.get(str(getattr(m, "device_type", "")), str(getattr(m, "device_type", "")))).startswith(prefix)
            and str(getattr(m, "meas_type", "")).upper() in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO")
            and np.isfinite(float(getattr(m, "value", np.nan)))
            and float(getattr(m, "value", 0.0)) > 0.0
        ]
        p_obj_hint = None
        if len(p_obj_vals) >= 4:
            q25_oh, q75_oh = np.percentile(np.asarray(p_obj_vals, dtype=np.float64), (25.0, 75.0))
            p_obj_hint = float(q75_oh) + 1.5 * max(float(q75_oh - q25_oh), 0.1 * float(q75_oh))
        elif p_obj_vals:
            p_obj_hint = float(np.median(np.asarray(p_obj_vals, dtype=np.float64)))
        fluid_device_limits = build_fluid_device_limits_lookup(
            net,
            node_dt=int(DEVICE_TYPE_CODES.get(f"{prefix}Node", -1)),
            pipe_dt=int(DEVICE_TYPE_CODES.get(f"{prefix}Pipe", -1)),
            valve_dt=int(DEVICE_TYPE_CODES.get(f"{prefix}Valve", -1)),
            ctrl_dt=int(DEVICE_TYPE_CODES.get(ctrl_type, -1)),
            src_dt=int(DEVICE_TYPE_CODES.get(f"{prefix}Source", -1)),
            sto_dt=int(DEVICE_TYPE_CODES.get(f"{prefix}Storage", -1)),
            load_dt=int(DEVICE_TYPE_CODES.get(f"{prefix}Load", -1)),
            exch_dt=int(DEVICE_TYPE_CODES.get("HeatExchanger", -1)) if net.thermal else -1,
            pressure_meas_upper_hint=p_obj_hint,
        )
        inactive_by_type = getattr(net, "inactive_device_names_by_type", None) or {}
        active = []
        prefiltered = []
        for measurement in self.measurements:
            norm_dt = _DEVICE_TYPE_ALIASES.get(
                str(measurement.device_type),
                str(measurement.device_type),
            )
            norm_mt = str(measurement.meas_type).upper()
            dt_code = int(DEVICE_TYPE_CODES.get(norm_dt, 0))
            mt_code = int(MEAS_TYPE_CODES.get(norm_mt, 0))
            # 先按标准化本地元数据判定归属与预过滤，绝不在异网/预过滤条目上原地篡改外部 Measurement 对象
            is_foreign = not norm_dt.startswith(prefix)
            d_pos = -1
            if not is_foreign:
                if measurement.device_type != norm_dt:
                    m_probe = copy.copy(measurement)
                    m_probe.device_type = norm_dt
                    d_pos = self._device_position(m_probe)
                else:
                    d_pos = self._device_position(measurement)
            is_dead = (
                (not is_foreign)
                and d_pos < 0
                and str(measurement.device_name) in inactive_by_type.get(norm_dt, ())
            )
            reason = ""
            if is_foreign:
                reason = "foreign network measurement"
            elif is_dead:
                reason = check_single_fluid_measurement_prefilter(
                    value=float(measurement.value),
                    weight=float(measurement.weight),
                    valid=bool(measurement.valid),
                    status=int(getattr(measurement, "status", 0)),
                    meas_type=norm_mt,
                    params=self.params,
                    is_dead_or_inactive=True,
                    allow_pseudo=False,
                ) or "dead_island"
            elif d_pos < 0:
                reason = "unknown device"
            elif (
                norm_mt not in SUPPORTED_MEASUREMENT_TYPES
                or not self._is_supported_measurement_combo(
                    norm_dt,
                    norm_mt,
                    int(d_pos),
                )
            ):
                reason = "unsupported measurement type"
            else:
                dev_lo = None
                dev_hi = None
                sym_upper = False
                lim_entry = fluid_device_limits.get((dt_code, mt_code))
                if lim_entry is not None and d_pos >= 0:
                    lo_vec, hi_vec, sym_upper = lim_entry
                    if lo_vec is not None and d_pos < int(np.asarray(lo_vec).size):
                        dev_lo = float(lo_vec[d_pos])
                    if hi_vec is not None and d_pos < int(np.asarray(hi_vec).size):
                        dev_hi = float(hi_vec[d_pos])
                reason = check_single_fluid_measurement_prefilter(
                    value=float(measurement.value),
                    weight=float(measurement.weight),
                    valid=bool(measurement.valid),
                    status=int(getattr(measurement, "status", 0)),
                    meas_type=norm_mt,
                    params=self.params,
                    is_dead_or_inactive=False,
                    device_limit_lo=dev_lo,
                    device_limit_hi=dev_hi,
                    symmetric_upper=sym_upper,
                    allow_pseudo=False,
                )
            if reason:
                m_pf = copy.copy(measurement)
                m_pf.device_type = norm_dt
                m_pf.meas_type = norm_mt
                m_pf.device_type_code = dt_code
                m_pf.meas_type_code = mt_code
                m_pf.device_pos = d_pos
                m_pf.valid = False
                prefiltered.append((m_pf, reason))
            else:
                measurement.device_type = norm_dt
                measurement.meas_type = norm_mt
                measurement.device_type_code = dt_code
                measurement.meas_type_code = mt_code
                measurement.device_pos = d_pos
                active.append(measurement)
        self.prefiltered_measurements = prefiltered
        self._prefiltered_count_fast = len(prefiltered)
        self.active_measurements = MeasurementList(active)
        self._rebuild_measurement_groups()

    def _rebuild_measurement_groups(self) -> None:
        if not isinstance(self.active_measurements, TableBackedMeasurementList):
            self.active_measurements.table = None
        table = measurement_table_from_measurements(self.active_measurements)
        self.active_measurements.table = table
        self._compiled_meas_plan_key = None
        self._compiled_meas_plan = None
        self._aux_compiled_meas_plan_key = None
        self._aux_compiled_meas_plan = None
        self._aux_compiled_meas_plan_ref = None

    def initial_state(self, flat_start: Optional[bool] = None) -> np.ndarray:
        if not self.prepared:
            self.prepare()
        net = self.network
        use_flat = self.params.flat_start if flat_start is None else bool(flat_start)
        orig_p = self._orig_node_pressure
        base_node_p = (
            orig_p
            if (orig_p is not None and orig_p.size == len(net.nodes))
            else np.asarray(net.node_pressure, dtype=np.float64)
        )
        fin_p_mask = np.isfinite(base_node_p) & (base_node_p > 0.0)
        fallback_p = float(np.median(base_node_p[fin_p_mask])) if np.any(fin_p_mask) else 1.0
        clean_node_p = np.where(fin_p_mask, base_node_p, fallback_p)
        if use_flat:
            n_isl = int(net.island_count)
            node_isl = np.asarray(net.node_island, dtype=np.int64)
            # O(N) 按岛统计有限锚点平均压力与节点平均压力，避免 NaN 毒化整岛
            isl_sum = np.bincount(node_isl, weights=np.where(fin_p_mask, base_node_p, 0.0), minlength=n_isl)
            isl_cnt = np.bincount(node_isl, weights=fin_p_mask.astype(np.float64), minlength=n_isl)
            isl_pressure = np.where(isl_cnt > 0.0, isl_sum / np.maximum(isl_cnt, 1.0), fallback_p)
            if net.fixed_node_pos.size:
                fix_p = np.asarray(net.fixed_pressure, dtype=np.float64)
                fix_ok = np.isfinite(fix_p) & (fix_p > 0.0)
                if np.any(fix_ok):
                    fix_isl = node_isl[net.fixed_node_pos[fix_ok]]
                    fix_sum = np.bincount(fix_isl, weights=fix_p[fix_ok], minlength=n_isl)
                    fix_cnt = np.bincount(fix_isl, minlength=n_isl)
                    has_fix = fix_cnt > 0
                    isl_pressure = np.where(has_fix, fix_sum / np.maximum(fix_cnt, 1), isl_pressure)
            pressure = np.maximum(isl_pressure[node_isl], 1e-6)
        else:
            pressure = np.maximum(clean_node_p, 1e-6).copy()
        x = np.empty(self.state_count, dtype=np.float64)
        x[: self.n_potential] = pressure ** int(net.potential_power)
        if self.n_regulated:
            reg_edges = net.regulated_edge_pos
            reg_flow = np.asarray(net.edge_flow_set[reg_edges], dtype=np.float64).copy()
            reg_flow = np.where(np.isfinite(reg_flow), reg_flow, 0.0)
            # 显式调节支路（如 RATIO 模式 SteamPressureReducer，flow_set=0）若以精确 0 流量起步，
            # 会恰好骑在热损/焓值上游追踪 flow=0 阶跃不连续悬崖上；按端点压差方向给予小非零物理初值
            zero_mask = np.abs(reg_flow) < 1e-3
            if np.any(zero_mask):
                z_edges = reg_edges[zero_mask]
                dp = pressure[net.edge_i[z_edges]] - pressure[net.edge_j[z_edges]]
                reg_flow[zero_mask] = np.where(dp >= 0.0, 0.1, -0.1)
            x[self.base_regulated_flow : self.end_regulated_flow] = reg_flow
        if self._mixed_active():
            # 混合列式无源支路流量初值：由初始势能按经典本构给出
            x[self.base_passive_flow : self.base_supply_temperature] = self._classic_passive_flows(x[: self.n_potential])
        if net.thermal:
            orig_t = self._orig_initial_temperature_state
            base_init_t = (
                orig_t
                if (orig_t is not None and orig_t.size == net.temperature_state_count)
                else np.asarray(net.initial_temperature_state, dtype=np.float64)
            )
            fin_init_t = base_init_t[np.isfinite(base_init_t)]
            fallback_t = float(np.mean(fin_init_t)) if fin_init_t.size else 80.0
            if use_flat:
                source_rows = np.flatnonzero(
                    np.isfinite(net.source_supply_temperature) & (net.source_supply_temperature > 0.0)
                )
                supply = (
                    float(np.mean(net.source_supply_temperature[source_rows]))
                    if source_rows.size
                    else fallback_t
                )
                orig_rt = self._orig_node_return_temperature
                base_ret_t = (
                    orig_rt
                    if (orig_rt is not None and orig_rt.size == net.node_return_temperature.size)
                    else np.asarray(net.node_return_temperature, dtype=np.float64)
                )
                imp_ret_mask = ~np.asarray(net.node_explicit_return, dtype=bool)
                imp_ret_vals = (
                    base_ret_t[imp_ret_mask]
                    if imp_ret_mask.size == base_ret_t.size and np.any(imp_ret_mask)
                    else base_ret_t
                )
                fin_ret_vals = imp_ret_vals[np.isfinite(imp_ret_vals)]
                return_value = float(np.mean(fin_ret_vals)) if fin_ret_vals.size else min(supply, 50.0)
                temperature = np.full(
                    net.temperature_state_count, supply, dtype=np.float64
                )
                implicit_return_states = np.unique(
                    net.return_temperature_state_by_node[~net.node_explicit_return]
                )
                temperature[implicit_return_states] = return_value
                if net.fixed_temperature_state_pos.size:
                    fix_t = np.asarray(net.fixed_temperature, dtype=np.float64)
                    fix_t_ok = np.isfinite(fix_t)
                    if np.any(fix_t_ok):
                        temperature[net.fixed_temperature_state_pos[fix_t_ok]] = fix_t[fix_t_ok]
                x[self.base_temperature : self.base_enthalpy] = temperature
            else:
                x[self.base_temperature : self.base_enthalpy] = np.where(np.isfinite(base_init_t), base_init_t, fallback_t)
        elif net.steam:
            orig_h = self._orig_node_enthalpy
            base_h = (
                orig_h
                if (orig_h is not None and orig_h.size == len(net.nodes))
                else np.asarray(net.node_enthalpy, dtype=np.float64)
            )
            fin_node_h = base_h[np.isfinite(base_h)]
            fallback_h = float(np.mean(fin_node_h)) if fin_node_h.size else float(net.medium.reference_enthalpy)
            if use_flat:
                source_rows = np.flatnonzero(
                    np.isfinite(net.source_enthalpy_set) & (net.source_enthalpy_set > 0.0)
                )
                enthalpy = (
                    float(np.mean(net.source_enthalpy_set[source_rows]))
                    if source_rows.size
                    else fallback_h
                )
                x[self.base_enthalpy :] = enthalpy
            else:
                x[self.base_enthalpy :] = np.where(np.isfinite(base_h), base_h, fallback_h)
        return x

    def _smooth_potential_delta(self) -> float:
        """计算势差-流量双曲四次根光滑本构的微正则化尺度 delta = 1e-10（保持平启动首步刚度与机器精度渐近性）。"""
        return 1.0e-10

    def _flow_state_arrays(self, x: np.ndarray, *, need_derivative: bool = True):
        """基于全定义域 C^inf 双曲四次根光滑本构计算支路流量与严格自洽解析导数：
        q_delta(Delta) = c * Delta / (Delta^2 + delta^2)^(1/4),
        dq_delta / dDelta = c * 0.5 * (1 + (delta / r)^2) / sqrt(r), 其中 r = hypot(Delta, delta)。
        """
        net = self.network
        potential = np.asarray(x[: self.n_potential], dtype=np.float64)
        flow = net.edge_flow_set.copy()
        passive = net.passive_edge_pos
        passive_deriv = None
        if passive.size and self._mixed_active():
            # 自适应混合列式：|f(π)| ≥ 阈值的支路取经典本构流量（对 π 求导，刚度 ≤ c²/(2·阈值)），
            # 近零流量支路取独立流量状态 q（对 q 求导，消除 c/(2√Δπ) 奇点）
            q_state = np.asarray(x[self.base_passive_flow : self.base_supply_temperature], dtype=np.float64)
            frozen_rm = self._frozen_restore_mask
            has_frozen_rm = frozen_rm is not None and int(frozen_rm.size) == int(passive.size)
            need_cl_deriv = bool(need_derivative or not has_frozen_rm)
            q_cl, d_cl = self._classic_passive_flow_and_deriv(potential, need_derivative=need_cl_deriv)
            restored = frozen_rm if has_frozen_rm else self._pipe_law_restore_mask(q_cl, d_cl)
            flow[passive] = np.where(restored, q_cl, q_state)
            if need_derivative:
                passive_deriv = np.where(restored, d_cl, 0.0)
                self._mixed_q_deriv = np.where(restored, 0.0, 1.0)
        elif passive.size:
            pi = net.edge_i[passive]
            pj = net.edge_j[passive]
            delta = potential[pi] - potential[pj]
            conductance = net.edge_conductance[passive]
            delta_s = self._smooth_potential_delta()
            r_hypot = np.hypot(delta, delta_s)
            sqrt_r = np.sqrt(r_hypot)
            flow[passive] = conductance * (delta / sqrt_r)
            if need_derivative:
                v_ratio = delta_s / r_hypot
                passive_deriv = conductance * (0.5 * (1.0 + v_ratio * v_ratio)) / sqrt_r
                de_mask, de_slope = self._dead_end_passive_linearization()
                if de_mask is not None and de_mask.size == passive_deriv.size and de_mask.any():
                    # 零注入悬空支路在约化模型中恒有 Δ ≡ 0、q ≡ 0（由 _apply_state_ties 精确保持），
                    # 其奇点切线斜率 c/sqrt(δ) 不承载任何物理信息，代之以全尺度割线斜率维持叶子绑定行良态；
                    # 仅在支路确处于绑定态（|Δ| <= 10δ）时替换，未绑定的任意试探点保持解析导数严格自洽
                    tied_now = de_mask & (np.abs(delta) <= 10.0 * delta_s)
                    if tied_now.any():
                        passive_deriv = passive_deriv.copy()
                        passive_deriv[tied_now] = de_slope[tied_now[de_mask]]
        regulated = net.regulated_edge_pos
        if regulated.size:
            flow[regulated] = x[self.regulated_state_by_edge[regulated]]
        return potential, flow, passive_deriv

    def _dead_end_zero_injection_ties(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """识别零注入悬空子树并返回 ``(leaf_nodes, anchor_nodes, dead_end_edges)``。

        数学原理（网络精确约化）：零注入节点若仅连接一条无源管段（无源 / 荷 / 储 / 换热 / 受控支路），
        基尔霍夫流量守恒迫使该管段 q ≡ 0，故两端势差 Δ ≡ 0；向内递归剪枝，整棵零注入悬空子树
        满足 x_leaf ≡ x_anchor（anchor 为子树所挂接的非悬空节点）。该约化不改变物理解，却消除了
        精确解恰落在光滑本构奇点 Δ = 0 处、切线斜率 c/sqrt(δ) ~ 1e5·c 造成的线性化失真。
        """
        net = self.network
        cached = getattr(self, "_cached_dead_end_ties", None)
        if cached is not None and cached[0] == id(net):
            return cached[1]
        empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        result = empty
        try:
            n_node = len(net.nodes)
            n_edge = len(net.edges)
            if n_node > 0 and n_edge > 0 and int(self.n_potential) == n_node and net.incidence.shape == (n_node, n_edge):
                zi_set = set(int(v) for v in self._zero_injection_node_positions().tolist())
                if zi_set:
                    ei = np.asarray(net.edge_i, dtype=np.int64)
                    ej = np.asarray(net.edge_j, dtype=np.int64)
                    inc = net.incidence.tocsr()
                    passive_set = set(int(v) for v in np.asarray(net.passive_edge_pos, dtype=np.int64).tolist())
                    node_edges: List[set] = [set(inc.indices[inc.indptr[k] : inc.indptr[k + 1]].tolist()) for k in range(n_node)]
                    parent: Dict[int, int] = {}
                    removed_edges: List[int] = []
                    stack = [k for k in zi_set if len(node_edges[k]) == 1]
                    pruned = set()
                    while stack:
                        leaf = stack.pop()
                        if leaf in pruned or len(node_edges[leaf]) != 1:
                            continue
                        e = next(iter(node_edges[leaf]))
                        if e not in passive_set:
                            continue
                        nb = int(ej[e]) if int(ei[e]) == leaf else int(ei[e])
                        if nb == leaf or not (0 <= nb < n_node):
                            continue
                        pruned.add(leaf)
                        parent[leaf] = nb
                        removed_edges.append(int(e))
                        node_edges[leaf].discard(e)
                        node_edges[nb].discard(e)
                        if nb in zi_set and nb not in pruned and len(node_edges[nb]) == 1:
                            stack.append(nb)
                    if parent:
                        leaves, anchors = [], []
                        for leaf in parent:
                            a = parent[leaf]
                            guard = 0
                            while a in parent and guard < n_node:
                                a = parent[a]
                                guard += 1
                            leaves.append(leaf)
                            anchors.append(a)
                        result = (
                            np.asarray(leaves, dtype=np.int64),
                            np.asarray(anchors, dtype=np.int64),
                            np.asarray(sorted(set(removed_edges)), dtype=np.int64),
                        )
        except Exception:
            result = empty
        self._cached_dead_end_ties = (id(net), result)
        return result

    def _dead_end_passive_linearization(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """返回悬空零注入支路在无源支路序列中的掩码与对应全尺度割线斜率 c / sqrt(π_base)。"""
        net = self.network
        cached = self._cached_dead_end_lin
        if cached is not None and cached[0] == id(net):
            return cached[1]
        out: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)
        _, _, de_edges = self._dead_end_zero_injection_ties()
        passive = np.asarray(net.passive_edge_pos, dtype=np.int64)
        if de_edges.size and passive.size:
            mask = np.isin(passive, de_edges)
            if bool(np.any(mask)):
                sc = np.asarray(self.state_base_scales(), dtype=np.float64)[: self.n_potential]
                sc = sc[np.isfinite(sc) & (sc > 0.0)]
                pot_base = float(np.median(sc)) if sc.size else 1.0
                slope = np.asarray(net.edge_conductance, dtype=np.float64)[passive[mask]] / np.sqrt(max(pot_base, 1.0e-12))
                out = (mask, slope)
        self._cached_dead_end_lin = (id(net), out)
        return out

    def _apply_state_ties(self, x: np.ndarray, *, restore_pipe_law: bool = True) -> np.ndarray:
        """就地施加零注入悬空子树势能精确绑定 x_leaf = x_anchor（接受完整状态或以势能开头的切片）。"""
        leaves, anchors, de_edges = self._dead_end_zero_injection_ties()
        if leaves.size and x is not None and x.size >= int(self.n_potential):
            x[leaves] = x[anchors]
        try:
            mixed_now = bool(self._layout_mixed) and int(self.n_passive_flow) > 0
        except AttributeError:
            mixed_now = False
        if mixed_now and x is not None and x.size >= int(self.base_supply_temperature):
            if restore_pipe_law:
                self._restore_pipe_law(x)
            if de_edges.size:
                # 混合列式：零注入悬空支路流量恒为 0
                x[self.passive_state_by_edge[de_edges]] = 0.0
        return x

    def _restore_pipe_law(self, x: np.ndarray) -> None:
        """自适应本构恢复：对 |f(π)| ≥ 阈值的无源支路令 q = f(π)（就地修改）。"""
        q_cl, d_cl = self._classic_passive_flow_and_deriv(x[: self.n_potential])
        if q_cl.size == 0:
            return
        m = self._pipe_law_restore_mask(q_cl, d_cl)
        if np.any(m):
            sl = x[self.base_passive_flow : self.base_supply_temperature]
            sl[m] = q_cl[m]

    def _retract_all_pipe_flows_exact(
        self,
        x: np.ndarray,
        *,
        state_lo: Optional[np.ndarray] = None,
        state_hi: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """黎曼流形精确回拉：对全部无源管段按光滑本构闭式逆映射求解 q*sqrt(q^2+q_s^2)=c^2*(π_i-π_j)，彻底消除 10^8 四次罚壁垒。"""
        if not self._mixed_active() or self.n_passive_flow <= 0 or x.size < int(self.base_supply_temperature):
            return x
        net = self.network
        pe = net.passive_edge_pos
        if pe.size == 0:
            return x
        _pi_base, q_s = self._pipe_law_parameters()
        xr = x.copy()
        # 复用预缓存的连续拓扑与电导平方数组，免每步 3 次花式索引与 c*c 重算（100% 逐位一致）
        cache_key = id(pe)
        rcache = self._retract_pipe_cache
        if rcache is None or rcache[0] != cache_key:
            ei_r = np.ascontiguousarray(net.edge_i[pe], dtype=np.int64)
            ej_r = np.ascontiguousarray(net.edge_j[pe], dtype=np.int64)
            c_r = np.maximum(np.asarray(net.edge_conductance[pe], dtype=np.float64), 1e-12)
            c2_r = np.ascontiguousarray(c_r * c_r, dtype=np.float64)
            rcache = (cache_key, ei_r, ej_r, c2_r)
            self._retract_pipe_cache = rcache
        _, ei_r, ej_r, c2_r = rcache
        s0, s1 = int(self.base_passive_flow), int(self.base_supply_temperature)
        has_b = state_lo is not None and state_hi is not None and state_lo.size >= s1 and state_hi.size >= s1
        if not (
            NATIVE_RETRACT_PIPE_FLOWS_EXACT is not None
            and NATIVE_IS_AVAILABLE is not None
            and NATIVE_IS_AVAILABLE()
            and NATIVE_RETRACT_PIPE_FLOWS_EXACT(
                xr,
                ei_r,
                ej_r,
                c2_r,
                float(q_s),
                xr[s0:s1],
                state_lo[s0:s1] if has_b else None,
                state_hi[s0:s1] if has_b else None,
            )
        ):
            u = c2_r * (xr[ei_r] - xr[ej_r])
            qs2 = float(q_s) * float(q_s)
            q_sq = (2.0 * u * u) / np.maximum(qs2 + np.hypot(qs2, 2.0 * u), 1.0e-300)
            q_mag = np.sqrt(np.maximum(0.0, q_sq))
            q_exact = np.sign(u) * q_mag
            if has_b:
                q_exact = np.clip(q_exact, state_lo[s0:s1], state_hi[s0:s1])
            xr[s0:s1] = q_exact
        _leaves, _anchors, de_edges = self._dead_end_zero_injection_ties()
        if de_edges.size:
            xr[self.passive_state_by_edge[de_edges]] = 0.0
        return xr

    def _find_slave_passive_flow_mask(
        self,
        H_csr,
        *,
        col_offset: int = 0,
        pipe_law_row_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """识别混合列式下仅出现于自身 PIPE_LAW 行的纯从属无源管道流量列（布尔掩码，长度 n_passive_flow）。

        数学原理：
        - 若某无源管道流量状态 q_e 在当前激活雅可比 H 的全部非 PIPE_LAW 行中均无非零元，
          则它在正规方程中对所有其余状态列的 Schur 补贡献恒为 0，属严格显式从属变量 q_e = φ^{-1}(c_e² Δπ_e)；
        - 在近零流处其切线回代 δq_e = (c_e² / 2|q_e|) δ(Δπ_e) 会发生除以零爆冲，须以精确非线性本构映射替代切线步长与回拉。
        """
        n_pf = int(self.n_passive_flow)
        if n_pf <= 0 or (not self._mixed_active()) or H_csr is None or H_csr.nnz == 0:
            return np.zeros(max(n_pf, 0), dtype=bool)
        c0 = int(col_offset) + int(self.base_passive_flow)
        c1 = c0 + n_pf
        n_cols = int(H_csr.shape[1])
        if c1 > n_cols:
            return np.zeros(n_pf, dtype=bool)
        H_use = H_csr if getattr(H_csr, "format", None) == "csr" else H_csr.tocsr()
        n_rows = int(H_use.shape[0])
        if pipe_law_row_mask is None:
            mt_arr = self._active_meas_type_codes
            if mt_arr is None or int(np.asarray(mt_arr).size) != n_rows:
                plan = self._get_compiled_meas_plan(self.active_measurements)
                law_r = np.asarray(plan.get("law_rows", ()), dtype=np.int64)
                law_m = np.zeros(n_rows, dtype=bool)
                if law_r.size:
                    law_r = law_r[(law_r >= 0) & (law_r < n_rows)]
                    law_m[law_r] = True
            else:
                law_m = np.asarray(mt_arr, dtype=np.int16) == MEAS_TYPE_PIPE_LAW
        else:
            law_m = np.asarray(pipe_law_row_mask, dtype=bool).ravel()
            if law_m.size != n_rows:
                return np.zeros(n_pf, dtype=bool)
        # 向量化 O(nnz) 统计每条被动流量列在非 PIPE_LAW 行与 PIPE_LAW 行中的非零元计数
        row_ids = np.repeat(np.arange(n_rows, dtype=np.intp), np.diff(H_use.indptr))
        cols = H_use.indices
        in_pf = (cols >= c0) & (cols < c1)
        if not bool(np.any(in_pf)):
            return np.zeros(n_pf, dtype=bool)
        pf_local = cols[in_pf] - c0
        pf_is_law = law_m[row_ids[in_pf]]
        has_law = np.bincount(pf_local[pf_is_law], minlength=n_pf) > 0
        has_non_law = np.bincount(pf_local[~pf_is_law], minlength=n_pf) > 0
        # 严格限定仍处于混合模式 (_mixed_q_deriv > 0) 的管道：已切回经典本构恢复的大流量主干管绝不可误判为纯从属列
        q_deriv_cur = self._mixed_q_deriv
        if q_deriv_cur is not None and int(np.asarray(q_deriv_cur).size) == n_pf:
            in_mixed_mode = np.asarray(q_deriv_cur, dtype=np.float64) > 0.0
        else:
            in_mixed_mode = np.ones(n_pf, dtype=bool)
        mask = in_mixed_mode & has_law & (~has_non_law)
        # 严防热/汽网迎风零流或因果截断隐形耦合误判：凡参与激活热力/比焓平衡（tbal_plan["he_passive_idx"]）或含热损追踪量测的管段绝非纯从属列
        if bool(np.any(mask)) and bool(getattr(self.network, "thermal", False) or getattr(self.network, "steam", False)):
            plan_th = self._get_compiled_meas_plan(self.active_measurements)
            tbal_plan_th = plan_th.get("tbal_plan")
            if isinstance(tbal_plan_th, dict):
                he_pi = np.asarray(tbal_plan_th.get("he_passive_idx", ()), dtype=np.int64)
                if he_pi.size > 0:
                    valid_hp = he_pi[(he_pi >= 0) & (he_pi < n_pf)]
                    mask[valid_hp] = False
            tbal_nd = np.asarray(plan_th.get("tbal_nodes", ()), dtype=np.int64)
            adv_pi = np.asarray(plan_th.get("adv_passive_idx", ()), dtype=np.int64)
            pe_th = self.network.passive_edge_pos
            if tbal_nd.size > 0 and pe_th.size == n_pf:
                has_tbal_node = np.zeros(int(self.n_potential), dtype=bool)
                valid_nd = tbal_nd[(tbal_nd >= 0) & (tbal_nd < int(self.n_potential))]
                has_tbal_node[valid_nd] = True
                ei_th = self.network.edge_i[pe_th]
                ej_th = self.network.edge_j[pe_th]
                mask &= ~(has_tbal_node[ei_th] | has_tbal_node[ej_th])
            if adv_pi.size > 0:
                valid_ap = adv_pi[(adv_pi >= 0) & (adv_pi < n_pf)]
                mask[valid_ap] = False
        return mask

    def _retract_masked_pipe_flows_exact(
        self,
        x_sub: np.ndarray,
        slave_mask: np.ndarray,
        *,
        state_lo: Optional[np.ndarray] = None,
        state_hi: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """仅对掩码命中的无源管段（如纯从属列）执行精确闭式本构回拉，完全不扰动其余管段的 FLOW_BALANCE 与软本构。"""
        sm = np.asarray(slave_mask, dtype=bool).ravel()
        if (
            (not self._mixed_active())
            or self.n_passive_flow <= 0
            or sm.size != int(self.n_passive_flow)
            or (not bool(np.any(sm)))
            or x_sub.size < int(self.base_supply_temperature)
        ):
            return x_sub
        net = self.network
        pe = net.passive_edge_pos
        if pe.size != sm.size:
            return x_sub
        idx = np.flatnonzero(sm)
        e = pe[idx]
        _pi_base, q_s = self._pipe_law_parameters()
        xr = x_sub.copy()
        c = np.maximum(np.asarray(net.edge_conductance[e], dtype=np.float64), 1e-12)
        u = (c * c) * (xr[net.edge_i[e]] - xr[net.edge_j[e]])
        qs2 = float(q_s) * float(q_s)
        q_sq = (2.0 * u * u) / np.maximum(qs2 + np.hypot(qs2, 2.0 * u), 1.0e-300)
        q_exact = np.sign(u) * np.sqrt(np.maximum(0.0, q_sq))
        s0 = int(self.base_passive_flow)
        g_cols = s0 + idx
        if state_lo is not None and state_hi is not None and state_lo.size >= int(self.base_supply_temperature) and state_hi.size >= int(self.base_supply_temperature):
            q_exact = np.clip(q_exact, state_lo[g_cols], state_hi[g_cols])
        xr[g_cols] = q_exact
        _leaves, _anchors, de_edges = self._dead_end_zero_injection_ties()
        if de_edges.size:
            de_cols = self.passive_state_by_edge[de_edges]
            de_in_sm = sm[de_cols - s0]
            if np.any(de_in_sm):
                xr[de_cols[de_in_sm]] = 0.0
        return xr

    def _compute_pipe_law_secant_override(
        self,
        x_sub: np.ndarray,
        dx_sub: np.ndarray,
        sc_q: np.ndarray,
        *,
        slave_mask: Optional[np.ndarray] = None,
        ratio_threshold: float = 1.8,
        allow_reversal: bool = True,
    ) -> Optional[np.ndarray]:
        """逐管检测二次本构失配（近零起跳 sec>tan 与可选跨零反转 sec<tan），返回物理受限精确割线覆写向量。

        返回数组中 >0 位置覆写本构导数，0 位置保持精确解析导数；无显著失配时返回 None。
        """
        n_pf = int(self.n_passive_flow)
        if (
            n_pf <= 0
            or (not self._mixed_active())
            or x_sub.size < int(self.base_supply_temperature)
            or dx_sub.size < int(self.base_supply_temperature)
        ):
            return None
        s0, s1 = int(self.base_passive_flow), int(self.base_supply_temperature)
        q = np.asarray(x_sub[s0:s1], dtype=np.float64)
        dq = np.asarray(dx_sub[s0:s1], dtype=np.float64)
        sc = np.maximum(np.asarray(sc_q, dtype=np.float64).ravel(), 1.0e-6)
        if sc.size != n_pf or (not np.all(np.isfinite(q))) or (not np.all(np.isfinite(dq))):
            return None
        net = self.network
        pe = net.passive_edge_pos
        _pi_b, q_s = self._pipe_law_parameters()
        f_typ = q_s / max(float(self.PIPE_LAW_FLOW_SMOOTH_RATIO), 1.0e-12)
        c = np.maximum(np.asarray(net.edge_conductance[pe], dtype=np.float64), 1.0e-12)
        dpi = np.asarray(x_sub[net.edge_i[pe]] - x_sub[net.edge_j[pe]], dtype=np.float64)
        q_eq = c * np.sqrt(np.abs(dpi))
        sq0 = np.sqrt(q * q + q_s * q_s)
        tan_s = (2.0 * q * q + q_s * q_s) / sq0
        q_cap = np.maximum(np.maximum(2.0 * sc, 2.0 * np.abs(q)), np.maximum(2.0 * q_eq, 2.0 * f_typ))
        dq_eff = np.clip(dq, -q_cap, q_cap)
        q1 = q + dq_eff
        sq1 = np.sqrt(q1 * q1 + q_s * q_s)
        sec_s = np.where(
            np.abs(dq_eff) > 1.0e-12,
            np.abs(q1 * sq1 - q * sq0) / np.maximum(np.abs(dq_eff), 1.0e-12),
            tan_s,
        )
        # 失配比：近零流起跳始终启用 (sec_s / tan_s)，跨零流向反转 (tan_s / sec_s) 由 allow_reversal 控制
        rat_up = sec_s / np.maximum(tan_s, 1.0e-30)
        if allow_reversal:
            rat = np.maximum(rat_up, tan_s / np.maximum(sec_s, 1.0e-30))
        else:
            rat = rat_up
        non_slave = (~np.asarray(slave_mask, dtype=bool).ravel()) if (slave_mask is not None and np.asarray(slave_mask).size == n_pf) else np.ones(n_pf, dtype=bool)
        dq_floor = np.minimum(1.0e-3 * sc, np.maximum(1.0e-3 * f_typ, 1.0e-4))
        bad_mask = non_slave & (rat > float(ratio_threshold)) & (np.abs(dq) > dq_floor)
        if not bool(np.any(bad_mask)):
            return None
        out = np.zeros(n_pf, dtype=np.float64)
        out[bad_mask] = np.maximum(sec_s[bad_mask], q_s)
        return out

    def _build_flow_derivative_csr(self, passive_deriv: Optional[np.ndarray]) -> csr_matrix:
        net = self.network
        row_parts = []
        col_parts = []
        data_parts = []
        passive = net.passive_edge_pos
        is_static_classic_layout = False
        if passive.size and passive_deriv is not None and self._mixed_active():
            q_d = np.asarray(self._mixed_q_deriv, dtype=np.float64)
            p_r = passive.astype(np.int32, copy=False)
            pdv = np.asarray(passive_deriv, dtype=np.float64)
            nz_p = pdv != 0.0
            if nz_p.any():
                p_r_nz = p_r[nz_p]
                pdv_nz = pdv[nz_p]
                row_parts.extend((p_r_nz, p_r_nz))
                col_parts.extend(
                    (
                        net.edge_i[passive[nz_p]].astype(np.int32, copy=False),
                        net.edge_j[passive[nz_p]].astype(np.int32, copy=False),
                    )
                )
                data_parts.extend((pdv_nz, -pdv_nz))
            nz_q = q_d != 0.0
            if nz_q.any():
                row_parts.append(p_r[nz_q])
                col_parts.append(self.passive_state_by_edge[passive[nz_q]].astype(np.int32, copy=False))
                data_parts.append(q_d[nz_q])
        elif passive.size and passive_deriv is not None:
            is_static_classic_layout = True
            st_tpl = getattr(self, "_flow_deriv_static_classic_rc", None)
            if st_tpl is None or st_tpl[0] is not net:
                p_rows_s = np.concatenate((passive, passive)).astype(np.int32, copy=False)
                p_cols_s = np.concatenate((net.edge_i[passive], net.edge_j[passive])).astype(np.int32, copy=False)
                regulated_s = net.regulated_edge_pos
                if regulated_s.size:
                    r_all_s = np.concatenate((p_rows_s, regulated_s.astype(np.int32, copy=False)))
                    c_all_s = np.concatenate((p_cols_s, self.regulated_state_by_edge[regulated_s].astype(np.int32, copy=False)))
                    reg_ones_s = np.ones(regulated_s.size, dtype=np.float64)
                else:
                    r_all_s = p_rows_s
                    c_all_s = p_cols_s
                    reg_ones_s = None
                r_all_s.flags.writeable = False
                c_all_s.flags.writeable = False
                st_tpl = (net, r_all_s, c_all_s, reg_ones_s)
                self._flow_deriv_static_classic_rc = st_tpl
            _, r_all, c_all, reg_ones_s = st_tpl
            if reg_ones_s is not None:
                d_all = np.concatenate((passive_deriv, -passive_deriv, reg_ones_s))
            else:
                d_all = np.concatenate((passive_deriv, -passive_deriv))
        if not is_static_classic_layout:
            regulated = net.regulated_edge_pos
            if regulated.size:
                row_parts.append(regulated.astype(np.int32, copy=False))
                col_parts.append(self.regulated_state_by_edge[regulated].astype(np.int32, copy=False))
                data_parts.append(np.ones(regulated.size, dtype=np.float64))
        n_edges = len(net.edges)
        shape_fd = (n_edges, self.state_count)
        if not is_static_classic_layout and not row_parts:
            empty_ip = np.zeros(n_edges + 1, dtype=np.int32)
            empty_idx = np.empty(0, dtype=np.int32)
            empty_dat = np.empty(0, dtype=np.float64)
            empty_ip.flags.writeable = False
            empty_idx.flags.writeable = False
            return build_canonical_csr_fast(
                empty_dat,
                empty_idx,
                empty_ip,
                shape_fd,
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        if not is_static_classic_layout:
            r_all = row_parts[0] if len(row_parts) == 1 else np.concatenate(row_parts)
            c_all = col_parts[0] if len(col_parts) == 1 else np.concatenate(col_parts)
            d_all = data_parts[0] if len(data_parts) == 1 else np.concatenate(data_parts)
        n_ent = int(r_all.size)
        fd_cache = self._flow_deriv_csr_cache
        if (
            fd_cache is not None
            and fd_cache["shape"] == shape_fd
            and fd_cache["n_ent"] == n_ent
            and (
                (is_static_classic_layout and fd_cache.get("r_ro_ref") is r_all and fd_cache.get("c_ro_ref") is c_all)
                or (
                    (n_ent == 0 or (r_all[0] == fd_cache["r_ref"][0] and r_all[-1] == fd_cache["r_ref"][-1]))
                    and (n_ent == 0 or (c_all[0] == fd_cache["c_ref"][0] and c_all[-1] == fd_cache["c_ref"][-1]))
                    and np.array_equal(r_all, fd_cache["r_ref"])
                    and np.array_equal(c_all, fd_cache["c_ref"])
                )
            )
        ):
            slot = fd_cache.get("slot")
            if slot is None:
                indptr = fd_cache["indptr"]
                indices = fd_cache["indices"]
                nnz = int(indices.size)
                n_c64 = np.int64(self.state_count)
                pat_rows = np.repeat(np.arange(n_edges, dtype=np.int64), np.diff(indptr))
                pat_lin = pat_rows * n_c64 + indices.astype(np.int64, copy=False)
                lin = r_all.astype(np.int64, copy=False) * n_c64 + c_all.astype(np.int64, copy=False)
                slot = np.searchsorted(pat_lin, lin).astype(np.intp, copy=False)
                fd_cache["slot"] = slot
                fd_cache["nnz"] = nnz
                fd_cache["has_dups"] = nnz < n_ent
            nnz = fd_cache["nnz"]
            if fd_cache["has_dups"]:
                csr_data = np.bincount(slot, weights=d_all, minlength=nnz).astype(np.float64, copy=False)
            else:
                csr_data = np.empty(nnz, dtype=np.float64)
                csr_data[slot] = d_all
            return build_canonical_csr_fast(
                csr_data,
                fd_cache["indices"],
                fd_cache["indptr"],
                shape_fd,
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        mat = coo_matrix((d_all, (r_all, c_all)), shape=shape_fd, dtype=np.float64).tocsr()
        mat.sort_indices()
        mat.indptr.setflags(write=False)
        mat.indices.setflags(write=False)
        self._flow_deriv_csr_cache = {
            "shape": shape_fd,
            "n_ent": n_ent,
            "r_ref": r_all.copy(),
            "c_ref": c_all.copy(),
            "r_ro_ref": r_all if is_static_classic_layout else None,
            "c_ro_ref": c_all if is_static_classic_layout else None,
            "indptr": mat.indptr,
            "indices": mat.indices,
            "slot": None,
            "nnz": int(mat.nnz),
            "has_dups": int(mat.nnz) < n_ent,
        }
        return mat

    def _spgemm_static_left_csr(self, slot_name: str, A_csr: csr_matrix, B_csr: csr_matrix) -> csr_matrix:
        """静态左矩阵 A_csr 与固定拓扑只读右矩阵 B_csr 的两段式缓存乘法（绕开高频 SciPy SpGEMM 与 get_index_dtype）。"""
        if A_csr.shape[0] == 0 or A_csr.nnz == 0 or B_csr.nnz == 0:
            empty_ip = np.zeros(int(A_csr.shape[0]) + 1, dtype=np.int32)
            empty_idx = np.empty(0, dtype=np.int32)
            empty_dat = np.empty(0, dtype=np.float64)
            empty_ip.flags.writeable = False
            empty_idx.flags.writeable = False
            return build_canonical_csr_fast(
                empty_dat,
                empty_idx,
                empty_ip,
                (int(A_csr.shape[0]), int(B_csr.shape[1])),
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        b_ip = B_csr.indptr
        b_idx = B_csr.indices
        b_ro = (not b_ip.flags.writeable) and (not b_idx.flags.writeable)
        try:
            caches = self._spgemm_static_caches
        except AttributeError:
            caches = None
        if caches is None:
            caches = {}
            self._spgemm_static_caches = caches
        entry = caches.get(slot_name) if b_ro else None
        if (
            entry is not None
            and entry["A_ref"] is A_csr
            and entry["B_ip"] is b_ip
            and entry["B_idx"] is b_idx
            and entry["shape"] == (int(A_csr.shape[0]), int(B_csr.shape[1]))
        ):
            plan = entry.get("plan")
            if plan is None:
                # 第二次命中同固定拓扑：一次性展开 A(r, e) * B(e, c) 乘积映射表
                a_ip = A_csr.indptr
                a_idx = A_csr.indices
                a_dat = A_csr.data
                n_r = int(A_csr.shape[0])
                n_c = int(B_csr.shape[1])
                b_row_lens = np.diff(b_ip)
                a_nnz = int(a_ip[-1])
                a_rows = np.repeat(np.arange(n_r, dtype=np.int64), np.diff(a_ip))
                e_ids = a_idx[:a_nnz]
                mults = b_row_lens[e_ids]
                total_prod = int(np.sum(mults))
                if total_prod == 0:
                    empty_ip = np.zeros(n_r + 1, dtype=np.int32)
                    empty_idx = np.empty(0, dtype=np.int32)
                    empty_ip.flags.writeable = False
                    empty_idx.flags.writeable = False
                    plan = (empty_ip, empty_idx, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), False, 0)
                else:
                    # 展开每条 (a_pos, b_pos) 乘积对
                    a_pos_nz = np.flatnonzero(mults > 0)
                    m_nz = mults[a_pos_nz]
                    prod_a_pos = np.repeat(a_pos_nz, m_nz)
                    prod_r = a_rows[prod_a_pos]
                    prod_e = e_ids[prod_a_pos]
                    # 计算各 prod 在 B 第 e 行中的偏移
                    starts_b = b_ip[prod_e]
                    group_starts = np.repeat(np.cumsum(m_nz) - m_nz, m_nz)
                    local_off = np.arange(total_prod, dtype=np.int64) - group_starts
                    prod_b_pos = (starts_b + local_off).astype(np.intp, copy=False)
                    prod_c = b_idx[prod_b_pos].astype(np.int64, copy=False)
                    prod_a_vals = np.ascontiguousarray(a_dat[prod_a_pos], dtype=np.float64)
                    out_indptr = entry["out_indptr"]
                    out_indices = entry["out_indices"]
                    out_nnz = int(out_indices.size)
                    n_c64 = np.int64(n_c)
                    pat_rows = np.repeat(np.arange(n_r, dtype=np.int64), np.diff(out_indptr))
                    pat_lin = pat_rows * n_c64 + out_indices.astype(np.int64, copy=False)
                    prod_lin = prod_r * n_c64 + prod_c
                    # 若存在少量精确抵消被 SciPy 消除的位置，则跳过计划直接安全回退标准 SpGEMM
                    slot = np.searchsorted(pat_lin, prod_lin)
                    if out_nnz > 0 and int(slot.max()) < out_nnz and bool(np.array_equal(pat_lin[slot], prod_lin)):
                        slot_p = slot.astype(np.intp, copy=False)
                        has_dups = out_nnz < total_prod
                        plan = (out_indptr, out_indices, prod_a_vals, prod_b_pos, slot_p, has_dups, out_nnz)
                    else:
                        plan = False
                entry["plan"] = plan
            if plan is not False:
                out_indptr, out_indices, prod_a_vals, prod_b_pos, slot_p, has_dups, out_nnz = plan
                if out_nnz == 0:
                    out_data = np.empty(0, dtype=np.float64)
                else:
                    prods = prod_a_vals * B_csr.data[prod_b_pos]
                    if has_dups:
                        out_data = np.bincount(slot_p, weights=prods, minlength=out_nnz).astype(np.float64, copy=False)
                    else:
                        out_data = np.empty(out_nnz, dtype=np.float64)
                        out_data[slot_p] = prods
                return build_canonical_csr_fast(
                    out_data,
                    out_indices,
                    out_indptr,
                    entry["shape"],
                    has_sorted_indices=True,
                    has_canonical_format=True,
                )

        res = A_csr @ B_csr
        if getattr(res, "format", None) != "csr":
            res = res.tocsr()
        if b_ro and not (
            entry is not None
            and entry["A_ref"] is A_csr
            and entry["B_ip"] is b_ip
            and entry["B_idx"] is b_idx
            and entry.get("plan") is False
        ):
            res.sort_indices()
            out_ip_ro = res.indptr.copy()
            out_idx_ro = res.indices.copy()
            out_ip_ro.flags.writeable = False
            out_idx_ro.flags.writeable = False
            caches[slot_name] = {
                "A_ref": A_csr,
                "B_ip": b_ip,
                "B_idx": b_idx,
                "shape": (int(A_csr.shape[0]), int(B_csr.shape[1])),
                "out_indptr": out_ip_ro,
                "out_indices": out_idx_ro,
                "plan": None,
            }
        return res

    def _non_group_pressure_source_nodes(self):
        net = self.network
        cached = self._cached_non_group_pressure_sources
        if cached is not None and cached[0] == id(net):
            return cached[1]
        mask = np.asarray(net.source_is_pressure_controlled, dtype=bool)
        if net.thermal and mask.size:
            mask = mask & ~np.asarray(net.source_explicit_return, dtype=bool)
        positions = np.flatnonzero(mask)
        groups = []
        if positions.size:
            by_node = defaultdict(list)
            for pos in positions.tolist():
                by_node[int(net.source_node_pos[pos])].append(pos)
            for node_pos in sorted(by_node.keys()):
                groups.append((node_pos, np.asarray(by_node[node_pos], dtype=np.int64)))
        self._cached_non_group_pressure_sources = (id(net), groups)
        return groups

    def _source_flow_and_derivative(
        self,
        x: np.ndarray,
        flow: np.ndarray,
        flow_derivative: Optional[csr_matrix],
        *,
        need_derivative: bool = True,
    ):
        net = self.network
        source_flow = net.source_flow_set.copy()
        non_group_nodes = self._non_group_pressure_source_nodes()
        has_pressure_sources = bool(net.pressure_source_groups) or bool(non_group_nodes)
        if not has_pressure_sources:
            if not need_derivative:
                return source_flow, None
            return source_flow, [csr_matrix((1, self.state_count), dtype=np.float64) for _ in net.sources]

        source_derivatives = (
            [csr_matrix((1, self.state_count), dtype=np.float64) for _ in net.sources]
            if need_derivative
            else None
        )
        node_edge_balance = np.asarray(net.incidence @ flow, dtype=np.float64)
        if need_derivative and flow_derivative is not None:
            node_target_derivative = net.incidence @ flow_derivative
            if getattr(node_target_derivative, "format", None) != "csr":
                node_target_derivative = node_target_derivative.tocsr()
            if node_target_derivative.data.size:
                node_target_derivative.data *= -1.0
        else:
            node_target_derivative = None
        def _analytic_alloc_shares(
            pos_arr_g: np.ndarray,
            target_val: float,
            alloc_val: np.ndarray,
        ) -> np.ndarray:
            """分段线性限幅残差分配器的精确灵敏度 d(allocated)/d(target)，与 allocate_limited_residual 两阶段规则严格一致。"""
            n_g = int(pos_arr_g.size)
            if n_g == 0:
                return np.empty(0, dtype=np.float64)
            if n_g == 1:
                return np.ones(1, dtype=np.float64)
            lo_g = np.asarray(net.source_flow_min[pos_arr_g], dtype=np.float64)
            hi_g = np.asarray(net.source_flow_max[pos_arr_g], dtype=np.float64)
            lo_g = np.where(np.isnan(lo_g), -np.inf, lo_g)
            hi_g = np.where(np.isnan(hi_g), np.inf, hi_g)
            al_g = np.maximum(np.nan_to_num(np.asarray(net.source_alpha[pos_arr_g], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
            al_eff = al_g if np.any(al_g > 0.0) else np.ones(n_g, dtype=np.float64)
            # 无任何有限限值时，allocate_limited_residual 严格按归一化 alpha 线性分配
            if not np.any(np.isfinite(lo_g) | np.isfinite(hi_g)):
                return al_eff / float(np.sum(al_eff))
            # 仅当全部源均具有有限上限（或有限下限）且已严格溢出时，第二阶段才按归一化 alpha 线性分配；
            # 若存在无限界源，剩余裕度将全部由无限界源承接，必须走右向精确导数分支。
            tol_b = 1.0e-12 * np.maximum(np.abs(alloc_val), 1.0)
            all_over_hi = np.all(np.isfinite(hi_g) & (alloc_val > hi_g + tol_b))
            all_under_lo = np.all(np.isfinite(lo_g) & (alloc_val < lo_g - tol_b))
            if all_over_hi or all_under_lo:
                return al_eff / float(np.sum(al_eff))
            # 含有限上下限的第一阶段采用 headroom * alpha 多轮饱和再分配，源组极小，直接求局部右向精确导数确保 100% 一致
            step_g = max(1e-7, abs(target_val) * 1e-7)
            alloc_plus = allocate_limited_residual(
                net.source_flow_set[pos_arr_g],
                target_val + step_g,
                lower=lo_g,
                upper=hi_g,
                alpha=al_g,
            )
            return (alloc_plus - alloc_val) / step_g

        for source_positions in net.pressure_source_groups:
            node_pos = int(net.source_supply_node_pos[source_positions[0]])
            target = float(
                net.demand[node_pos]
                - net.fixed_injection[node_pos]
                - node_edge_balance[node_pos]
            )
            allocated = allocate_limited_residual(
                net.source_flow_set[source_positions],
                target,
                lower=net.source_flow_min[source_positions],
                upper=net.source_flow_max[source_positions],
                alpha=net.source_alpha[source_positions],
            )
            source_flow[source_positions] = allocated
            if need_derivative and node_target_derivative is not None:
                shares = _analytic_alloc_shares(source_positions, target, allocated)
                target_row = node_target_derivative.getrow(node_pos)
                for local, source_pos in enumerate(source_positions.tolist()):
                    source_derivatives[source_pos] = target_row * float(shares[local])
        for node_pos, pressure_positions in non_group_nodes:
            target = float(net.demand[node_pos] - node_edge_balance[node_pos] - net.fixed_injection[node_pos])
            allocated = allocate_limited_residual(
                net.source_flow_set[pressure_positions],
                target,
                lower=net.source_flow_min[pressure_positions],
                upper=net.source_flow_max[pressure_positions],
                alpha=net.source_alpha[pressure_positions],
            )
            source_flow[pressure_positions] = allocated
            if need_derivative and node_target_derivative is not None:
                shares = _analytic_alloc_shares(pressure_positions, target, allocated)
                target_row = node_target_derivative.getrow(node_pos)
                for local, source_pos in enumerate(pressure_positions.tolist()):
                    source_derivatives[source_pos] = target_row * float(shares[local])
        return source_flow, source_derivatives

    def _source_flow_and_derivative_slices(
        self,
        x: np.ndarray,
        flow: np.ndarray,
        flow_derivative: Optional[csr_matrix],
        *,
        need_derivative: bool = True,
    ):
        """轻量无稀疏行对象版源流量与精确导数切片：避免每步构造数以百计的 1×n csr_matrix 与 getrow()。"""
        net = self.network
        source_flow = net.source_flow_set.copy()
        non_group_nodes = self._non_group_pressure_source_nodes()
        has_pressure_sources = bool(net.pressure_source_groups) or bool(non_group_nodes)
        n_src = len(net.sources)
        if not has_pressure_sources:
            if not need_derivative:
                return source_flow, None
            return source_flow, [None] * n_src

        source_deriv_slices: Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]] = (
            [None] * n_src if need_derivative else None
        )
        # 仅对含压控源的少数节点切片预缓存紧凑关联矩阵 src_incidence，既免除整网 SpGEMM 又免除整网 incidence @ flow SpMV
        src_inc_key = (id(net), id(non_group_nodes))
        src_inc_cache = self._cached_pressure_src_incidence
        if src_inc_cache is None or src_inc_cache[0] != src_inc_key:
            node_set = set()
            for sp_g in net.pressure_source_groups:
                node_set.add(int(net.source_supply_node_pos[sp_g[0]]))
            for np_ng, _ in non_group_nodes:
                node_set.add(int(np_ng))
            src_nodes_sorted = sorted(node_set)
            src_row_map = {n_pos: loc for loc, n_pos in enumerate(src_nodes_sorted)}
            src_inc = net.incidence[np.asarray(src_nodes_sorted, dtype=np.int64)].tocsr()
            src_inc.sort_indices()
            src_inc_cache = (src_inc_key, src_inc, src_row_map)
            self._cached_pressure_src_incidence = src_inc_cache
        _, src_inc, src_row_map = src_inc_cache
        src_edge_balance = _csr_matvec_fast(src_inc, flow)
        if need_derivative and flow_derivative is not None:
            node_target_derivative = self._spgemm_static_left_csr("pressure_src", src_inc, flow_derivative)
            if node_target_derivative.data.size:
                node_target_derivative.data *= -1.0
        else:
            node_target_derivative = None

        def _analytic_alloc_shares_sl(
            pos_arr_g: np.ndarray,
            target_val: float,
            alloc_val: np.ndarray,
        ) -> np.ndarray:
            n_g = int(pos_arr_g.size)
            if n_g == 0:
                return np.empty(0, dtype=np.float64)
            if n_g == 1:
                return np.ones(1, dtype=np.float64)
            lo_g = np.asarray(net.source_flow_min[pos_arr_g], dtype=np.float64)
            hi_g = np.asarray(net.source_flow_max[pos_arr_g], dtype=np.float64)
            lo_g = np.where(np.isnan(lo_g), -np.inf, lo_g)
            hi_g = np.where(np.isnan(hi_g), np.inf, hi_g)
            al_g = np.maximum(
                np.nan_to_num(np.asarray(net.source_alpha[pos_arr_g], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
                0.0,
            )
            al_eff = al_g if (al_g > 0.0).any() else np.ones(n_g, dtype=np.float64)
            if not (np.isfinite(lo_g) | np.isfinite(hi_g)).any():
                return al_eff / float(np.sum(al_eff))
            tol_b = 1.0e-12 * np.maximum(np.abs(alloc_val), 1.0)
            all_over_hi = bool((np.isfinite(hi_g) & (alloc_val > hi_g + tol_b)).all())
            all_under_lo = bool((np.isfinite(lo_g) & (alloc_val < lo_g - tol_b)).all())
            if all_over_hi or all_under_lo:
                return al_eff / float(np.sum(al_eff))
            step_g = max(1e-7, abs(target_val) * 1e-7)
            alloc_plus = allocate_limited_residual(
                net.source_flow_set[pos_arr_g],
                target_val + step_g,
                lower=lo_g,
                upper=hi_g,
                alpha=al_g,
            )
            return (alloc_plus - alloc_val) / step_g

        indptr_nt = node_target_derivative.indptr if node_target_derivative is not None else None
        indices_nt = node_target_derivative.indices if node_target_derivative is not None else None
        data_nt = node_target_derivative.data if node_target_derivative is not None else None

        for source_positions in net.pressure_source_groups:
            node_pos = int(net.source_supply_node_pos[source_positions[0]])
            r_loc = src_row_map[node_pos]
            target = float(
                net.demand[node_pos]
                - net.fixed_injection[node_pos]
                - src_edge_balance[r_loc]
            )
            allocated = allocate_limited_residual(
                net.source_flow_set[source_positions],
                target,
                lower=net.source_flow_min[source_positions],
                upper=net.source_flow_max[source_positions],
                alpha=net.source_alpha[source_positions],
            )
            source_flow[source_positions] = allocated
            if need_derivative and indptr_nt is not None:
                s0, s1 = int(indptr_nt[r_loc]), int(indptr_nt[r_loc + 1])
                if s1 > s0:
                    shares = _analytic_alloc_shares_sl(source_positions, target, allocated)
                    row_c = indices_nt[s0:s1]
                    row_d = data_nt[s0:s1]
                    for local, source_pos in enumerate(source_positions.tolist()):
                        sh_l = float(shares[local])
                        if sh_l != 0.0:
                            source_deriv_slices[source_pos] = (row_c, row_d * sh_l)
        for node_pos, pressure_positions in non_group_nodes:
            r_loc = src_row_map[node_pos]
            target = float(net.demand[node_pos] - src_edge_balance[r_loc] - net.fixed_injection[node_pos])
            allocated = allocate_limited_residual(
                net.source_flow_set[pressure_positions],
                target,
                lower=net.source_flow_min[pressure_positions],
                upper=net.source_flow_max[pressure_positions],
                alpha=net.source_alpha[pressure_positions],
            )
            source_flow[pressure_positions] = allocated
            if need_derivative and indptr_nt is not None:
                s0, s1 = int(indptr_nt[r_loc]), int(indptr_nt[r_loc + 1])
                if s1 > s0:
                    shares = _analytic_alloc_shares_sl(pressure_positions, target, allocated)
                    row_c = indices_nt[s0:s1]
                    row_d = data_nt[s0:s1]
                    for local, source_pos in enumerate(pressure_positions.tolist()):
                        sh_l = float(shares[local])
                        if sh_l != 0.0:
                            source_deriv_slices[source_pos] = (row_c, row_d * sh_l)
        return source_flow, source_deriv_slices

    def _get_cached_phys_state(
        self,
        x: np.ndarray,
        *,
        need_derivative: bool = False,
        need_flow_deriv: bool = False,
        need_source: bool = False,
        need_source_deriv: bool = False,
    ) -> Dict[str, Any]:
        """单槽同状态物理内核缓存：在多能全量与端点 evaluate/jacobian_sparse 之间零重复复用物理状态与源导数。"""
        x_arr = x if (isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1) else np.asarray(x, dtype=np.float64)
        mixed_now = bool(self._mixed_active())
        secant_active = self._pipe_law_secant_q is not None
        frozen_mask = self._frozen_restore_mask if mixed_now else None
        cliff_guard = self._pipe_law_cliff_guard if mixed_now else None
        pipe_scale = self._pipe_law_scale if mixed_now else None
        meta_key = (
            id(self.network),
            mixed_now,
            float(self._smooth_potential_delta()),
        )
        entry = None if secant_active else self._fluid_phys_eval_cache
        cache_hit = False
        if (
            entry is not None
            and entry["meta"] == meta_key
            and entry["x"].shape == x_arr.shape
            and (
                entry["x"] is x_arr
                or (
                    (x_arr.size == 0 or (entry["x"][0] == x_arr[0] and entry["x"][-1] == x_arr[-1]))
                    and np.array_equal(entry["x"], x_arr)
                )
            )
        ):
            e_fm = entry.get("frozen_mask")
            e_cg = entry.get("cliff_guard")
            e_ps = entry.get("pipe_scale")
            fm_ok = (e_fm is frozen_mask) or (
                e_fm is not None
                and frozen_mask is not None
                and e_fm.shape == frozen_mask.shape
                and (frozen_mask.size == 0 or (e_fm[0] == frozen_mask[0] and e_fm[-1] == frozen_mask[-1]))
                and bool(np.array_equal(e_fm, frozen_mask))
            )
            cg_ok = fm_ok and (
                (e_cg is cliff_guard)
                or (
                    e_cg is not None
                    and cliff_guard is not None
                    and e_cg.shape == cliff_guard.shape
                    and (cliff_guard.size == 0 or (e_cg[0] == cliff_guard[0] and e_cg[-1] == cliff_guard[-1]))
                    and bool(np.array_equal(e_cg, cliff_guard))
                )
            )
            ps_ok = cg_ok and (
                (e_ps is pipe_scale)
                or (
                    e_ps is not None
                    and pipe_scale is not None
                    and e_ps.shape == pipe_scale.shape
                    and (pipe_scale.size == 0 or (e_ps[0] == pipe_scale[0] and e_ps[-1] == pipe_scale[-1]))
                    and bool(np.array_equal(e_ps, pipe_scale))
                )
            )
            cache_hit = ps_ok
        need_d = bool(need_derivative or need_flow_deriv or need_source_deriv)
        if not cache_hit:
            pot, flw, p_deriv = self._flow_state_arrays(x_arr, need_derivative=need_d)
            mq_d = (
                None
                if (not mixed_now or not need_d or self._mixed_q_deriv is None)
                else np.asarray(self._mixed_q_deriv, dtype=np.float64).copy()
            )
            entry = {
                "meta": meta_key,
                "x": x_arr.copy(),
                "frozen_mask": (
                    None
                    if frozen_mask is None
                    else (
                        frozen_mask
                        if (isinstance(frozen_mask, np.ndarray) and not frozen_mask.flags.writeable)
                        else np.asarray(frozen_mask, dtype=bool).copy()
                    )
                ),
                "cliff_guard": (
                    None
                    if cliff_guard is None
                    else (
                        cliff_guard
                        if (isinstance(cliff_guard, np.ndarray) and not cliff_guard.flags.writeable)
                        else np.asarray(cliff_guard, dtype=bool).copy()
                    )
                ),
                "pipe_scale": (
                    None
                    if pipe_scale is None
                    else (
                        pipe_scale
                        if (isinstance(pipe_scale, np.ndarray) and not pipe_scale.flags.writeable)
                        else np.asarray(pipe_scale, dtype=np.float64).copy()
                    )
                ),
                "potential": pot,
                "flow": flw,
                "has_deriv": need_d,
                "passive_deriv": p_deriv,
                "mixed_q_deriv": mq_d,
                "flow_derivative": None,
                "source_flow": None,
                "source_deriv_slices": None,
            }
            if not secant_active:
                self._fluid_phys_eval_cache = entry
        else:
            if need_d and not entry["has_deriv"]:
                pot, flw, p_deriv = self._flow_state_arrays(x_arr, need_derivative=True)
                entry["potential"] = pot
                entry["flow"] = flw
                entry["passive_deriv"] = p_deriv
                entry["mixed_q_deriv"] = (
                    None
                    if (not mixed_now or self._mixed_q_deriv is None)
                    else np.asarray(self._mixed_q_deriv, dtype=np.float64).copy()
                )
                entry["has_deriv"] = True
                entry["flow_derivative"] = None
                entry["source_flow"] = None
                entry["source_deriv_slices"] = None
            elif mixed_now and entry["mixed_q_deriv"] is not None:
                self._mixed_q_deriv = entry["mixed_q_deriv"]

        if (need_flow_deriv or need_source_deriv) and entry["flow_derivative"] is None:
            entry["flow_derivative"] = self._build_flow_derivative_csr(entry["passive_deriv"])

        if need_source_deriv and entry["source_deriv_slices"] is None:
            sf, sd = self._source_flow_and_derivative_slices(
                x_arr, entry["flow"], entry["flow_derivative"], need_derivative=True
            )
            entry["source_flow"] = sf
            entry["source_deriv_slices"] = sd
        elif need_source and entry["source_flow"] is None:
            sf, _ = self._source_flow_and_derivative_slices(
                x_arr, entry["flow"], None, need_derivative=False
            )
            entry["source_flow"] = sf
        return entry

    def _get_compiled_meas_plan(self, active: Sequence[Measurement]):
        use_cache = active is self.active_measurements
        n_act = len(active)
        aux_tbl = None if use_cache else getattr(active, "table", None)
        use_aux_cache = (not use_cache) and isinstance(active, (list, tuple))
        if use_cache:
            key = (id(active), n_act, id(self.network), bool(self._layout_mixed))
            if self._compiled_meas_plan_key == key and self._compiled_meas_plan is not None:
                return self._compiled_meas_plan
        elif use_aux_cache:
            if isinstance(active, tuple):
                # 不可变元组（如多能端点量测元组）对象身份不变即元素不可变，免去逐次构造 6 元组与 getattr
                aux_key = (id(active), id(aux_tbl), n_act, id(self.network), bool(self._layout_mixed))
            else:
                mid_i = n_act // 2
                ends_key = (
                    (
                        id(active[0]),
                        int(getattr(active[0], "idx", -1)),
                        id(active[mid_i]),
                        int(getattr(active[mid_i], "idx", -1)),
                        id(active[-1]),
                        int(getattr(active[-1], "idx", -1)),
                    )
                    if n_act > 0
                    else ()
                )
                aux_key = (id(active), id(aux_tbl), n_act, ends_key, id(self.network), bool(self._layout_mixed))
            if (
                self._aux_compiled_meas_plan_ref is active
                and self._aux_compiled_meas_plan_key == aux_key
                and self._aux_compiled_meas_plan is not None
            ):
                return self._aux_compiled_meas_plan
        net = self.network
        node_type = f"{net.prefix}Node"
        edge_types = {f"{net.prefix}Pipe", f"{net.prefix}Valve", self._controller_device_type()}
        source_types = self._source_device_types()
        load_type = f"{net.prefix}Load"

        passive_lookup = np.full(len(net.edges), -1, dtype=np.int64)
        if net.passive_edge_pos.size:
            passive_lookup[net.passive_edge_pos] = np.arange(net.passive_edge_pos.size, dtype=np.int64)

        # 统一压力通道（合并 Node/Edge/Source/Load 全部节点压力量测）
        p_rows: List[int] = []
        p_nodes: List[int] = []
        # 管段流量通道
        edge_flow_rows: List[int] = []
        edge_flow_pos: List[int] = []
        edge_flow_sign: List[float] = []
        edge_flow_passive_rows: List[int] = []
        edge_flow_passive_idx: List[int] = []
        edge_flow_passive_i: List[int] = []
        edge_flow_passive_j: List[int] = []
        edge_flow_passive_sign: List[float] = []
        edge_flow_reg_rows: List[int] = []
        edge_flow_reg_col: List[int] = []
        edge_flow_reg_sign: List[float] = []
        # 线性状态直测通道：val = x[col] * scale + offset，导数 = scale
        lin_rows: List[int] = []
        lin_cols: List[int] = []
        lin_scale: List[float] = []
        lin_offset: List[float] = []
        # 管段热损上游追踪通道（覆盖蒸汽网 H/T_FROM/TO 与显式回水热网 T_FROM/TO）
        adv_rows: List[int] = []
        adv_pos: List[int] = []
        adv_i: List[int] = []
        adv_j: List[int] = []
        adv_is_from: List[bool] = []
        adv_state_i: List[int] = []
        adv_state_j: List[int] = []
        adv_loss: List[float] = []
        adv_amb: List[float] = []
        adv_out_scale: List[float] = []
        adv_out_offset: List[float] = []
        adv_passive_idx: List[int] = []
        adv_reg_col: List[int] = []
        adv_flow_sign: List[float] = []
        # 常量通道（如固定 Load FLOW / 非显式回水 HeatLoad HEAT）
        const_rows: List[int] = []
        const_vals: List[float] = []
        # 零注入汇流节点质量流量守恒通道: (incidence @ flow)[zi_nodes] = 0
        zi_rows: List[int] = []
        zi_nodes: List[int] = []
        # 节点迎风热混合/比焓守恒通道 (mode: 0=TS_BALANCE, 1=TR_BALANCE, 2=H_BALANCE)
        tbal_rows: List[int] = []
        tbal_nodes: List[int] = []
        tbal_modes: List[int] = []

        fallback_items = []
        has_source_meas = False
        fallback_needs_flow_deriv = False

        cp = max(float(net.medium.heat_capacity), 1e-12) if (net.thermal or net.steam) else 1.0
        steam_t_scale = 1.0 / cp
        steam_t_offset = (
            float(net.medium.reference_temperature) - float(net.medium.reference_enthalpy) / cp
            if net.steam
            else 0.0
        )
        amb_temp = float(net.medium.ambient_temperature) if net.thermal else 0.0
        amb_enth = float(net.medium.ambient_enthalpy) if net.steam else 0.0

        # 全向量化表驱动编译快路径（0 Python 对象物化，50w 量测编译 < 20ms）
        active_tbl = getattr(active, "table", None)
        if (
            active_tbl is not None
            and int(active_tbl.idx.size) == len(active)
            and getattr(active_tbl, "device_type_code", None) is not None
            and getattr(active_tbl, "meas_type_code", None) is not None
            and getattr(active_tbl, "device_pos", None) is not None
            and int(active_tbl.device_type_code.size) == len(active)
            and int(active_tbl.meas_type_code.size) == len(active)
            and int(active_tbl.device_pos.size) == len(active)
        ):
            n_act = len(active)
            dt_arr = np.asarray(active_tbl.device_type_code, dtype=np.int16)
            mt_arr = np.asarray(active_tbl.meas_type_code, dtype=np.int16)
            pos_arr = np.asarray(active_tbl.device_pos, dtype=np.int64)
            handled = np.zeros(n_act, dtype=bool)

            node_dtc = int(DEVICE_TYPE_CODES.get(node_type, -1))
            edge_dtcs = np.asarray(
                [int(DEVICE_TYPE_CODES[t]) for t in edge_types if t in DEVICE_TYPE_CODES],
                dtype=np.int16,
            )
            src_dtcs = np.asarray(
                [int(DEVICE_TYPE_CODES[t]) for t in source_types if t in DEVICE_TYPE_CODES],
                dtype=np.int16,
            )
            load_dtc = int(DEVICE_TYPE_CODES.get(load_type, -1))

            mt_p = int(MEAS_TYPE_CODES.get("PRESSURE", -1))
            mt_pf = int(MEAS_TYPE_CODES.get("PRESSURE_FROM", -1))
            mt_pt = int(MEAS_TYPE_CODES.get("PRESSURE_TO", -1))
            mt_f = int(MEAS_TYPE_CODES.get("FLOW", -1))
            mt_ff = int(MEAS_TYPE_CODES.get("FLOW_FROM", -1))
            mt_ft = int(MEAS_TYPE_CODES.get("FLOW_TO", -1))
            mt_ts = int(MEAS_TYPE_CODES.get("T_SUPPLY", -1))
            mt_tr = int(MEAS_TYPE_CODES.get("T_RETURN", -1))
            mt_temp = int(MEAS_TYPE_CODES.get("TEMPERATURE", -1))
            mt_tsf = int(MEAS_TYPE_CODES.get("TS_FROM", -1))
            mt_tst = int(MEAS_TYPE_CODES.get("TS_TO", -1))
            mt_trf = int(MEAS_TYPE_CODES.get("TR_FROM", -1))
            mt_trt = int(MEAS_TYPE_CODES.get("TR_TO", -1))
            mt_tf = int(MEAS_TYPE_CODES.get("T_FROM", -1))
            mt_tt = int(MEAS_TYPE_CODES.get("T_TO", -1))
            mt_h = int(MEAS_TYPE_CODES.get("ENTHALPY", -1))
            mt_hf = int(MEAS_TYPE_CODES.get("H_FROM", -1))
            mt_ht = int(MEAS_TYPE_CODES.get("H_TO", -1))
            mt_heat = int(MEAS_TYPE_CODES.get("HEAT", -1))
            mt_fbal = int(MEAS_TYPE_CODES.get("FLOW_BALANCE", -1))
            mt_tsbal = int(MEAS_TYPE_CODES.get("TS_BALANCE", -1))
            mt_trbal = int(MEAS_TYPE_CODES.get("TR_BALANCE", -1))
            mt_hbal = int(MEAS_TYPE_CODES.get("H_BALANCE", -1))

            p_rows_chunks: List[np.ndarray] = []
            p_nodes_chunks: List[np.ndarray] = []
            lin_rows_chunks: List[np.ndarray] = []
            lin_cols_chunks: List[np.ndarray] = []
            lin_scale_chunks: List[np.ndarray] = []
            lin_offset_chunks: List[np.ndarray] = []
            lin2_rows_chunks: List[np.ndarray] = []
            lin2_c1_chunks: List[np.ndarray] = []
            lin2_c2_chunks: List[np.ndarray] = []
            lin2_s1_chunks: List[np.ndarray] = []
            lin2_s2_chunks: List[np.ndarray] = []
            lin2_off_chunks: List[np.ndarray] = []
            adv_rows_chunks: List[np.ndarray] = []
            adv_pos_chunks: List[np.ndarray] = []
            adv_i_chunks: List[np.ndarray] = []
            adv_j_chunks: List[np.ndarray] = []
            adv_is_from_chunks: List[np.ndarray] = []
            adv_si_chunks: List[np.ndarray] = []
            adv_sj_chunks: List[np.ndarray] = []
            adv_loss_chunks: List[np.ndarray] = []
            adv_amb_chunks: List[np.ndarray] = []
            adv_os_chunks: List[np.ndarray] = []
            adv_oo_chunks: List[np.ndarray] = []
            adv_pi_chunks: List[np.ndarray] = []
            adv_rc_chunks: List[np.ndarray] = []
            adv_fs_chunks: List[np.ndarray] = []
            const_rows_chunks: List[np.ndarray] = []
            const_vals_chunks: List[np.ndarray] = []

            is_node = dt_arr == node_dtc
            is_edge = np.isin(dt_arr, edge_dtcs) if edge_dtcs.size else np.zeros(n_act, dtype=bool)
            is_src = np.isin(dt_arr, src_dtcs) if src_dtcs.size else np.zeros(n_act, dtype=bool)
            is_load = dt_arr == load_dtc

            # 1. Node 量测
            zi_rows_arr = np.empty(0, dtype=np.int32)
            zi_nodes_arr = np.empty(0, dtype=np.int64)
            tbal_rows_chunks: List[np.ndarray] = []
            tbal_nodes_chunks: List[np.ndarray] = []
            tbal_modes_chunks: List[np.ndarray] = []
            if np.any(is_node):
                m = is_node & (mt_arr == mt_p)
                if np.any(m):
                    r = np.flatnonzero(m)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(pos_arr[r].astype(np.int32))
                    handled[r] = True
                if mt_fbal >= 0:
                    m_zb = is_node & (mt_arr == mt_fbal)
                    if np.any(m_zb):
                        r_zb = np.flatnonzero(m_zb)
                        zi_rows_arr = r_zb.astype(np.int32)
                        zi_nodes_arr = pos_arr[r_zb].astype(np.int64)
                        handled[r_zb] = True
                if net.thermal:
                    for mt_tb, md_tb in ((mt_tsbal, 0), (mt_trbal, 1)):
                        if mt_tb >= 0:
                            m_tb = is_node & (mt_arr == mt_tb)
                            if np.any(m_tb):
                                r_tb = np.flatnonzero(m_tb)
                                tbal_rows_chunks.append(r_tb.astype(np.int32))
                                tbal_nodes_chunks.append(pos_arr[r_tb].astype(np.int64))
                                tbal_modes_chunks.append(np.full(r_tb.size, md_tb, dtype=np.int8))
                                handled[r_tb] = True
                elif net.steam and mt_hbal >= 0:
                    m_hb = is_node & (mt_arr == mt_hbal)
                    if np.any(m_hb):
                        r_hb = np.flatnonzero(m_hb)
                        tbal_rows_chunks.append(r_hb.astype(np.int32))
                        tbal_nodes_chunks.append(pos_arr[r_hb].astype(np.int64))
                        tbal_modes_chunks.append(np.full(r_hb.size, 2, dtype=np.int8))
                        handled[r_hb] = True
                if net.thermal:
                    m = is_node & ((mt_arr == mt_ts) | (mt_arr == mt_temp))
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[pos_arr[r]]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_node & (mt_arr == mt_tr)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.return_temperature_state_by_node[pos_arr[r]]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                elif net.steam:
                    m = is_node & (mt_arr == mt_h)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_enthalpy + pos_arr[r]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_node & (mt_arr == mt_temp)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_enthalpy + pos_arr[r]).astype(np.int32))
                        lin_scale_chunks.append(np.full(r.size, steam_t_scale, dtype=np.float64))
                        lin_offset_chunks.append(np.full(r.size, steam_t_offset, dtype=np.float64))
                        handled[r] = True

            # 2. Edge 量测
            ef_rows = np.empty(0, dtype=np.int64)
            ef_pos = np.empty(0, dtype=np.int64)
            ef_sign = np.empty(0, dtype=np.float64)
            ef_p_rows = np.empty(0, dtype=np.int32)
            ef_p_idx = np.empty(0, dtype=np.int64)
            ef_p_i = np.empty(0, dtype=np.int32)
            ef_p_j = np.empty(0, dtype=np.int32)
            ef_p_sign = np.empty(0, dtype=np.float64)
            ef_r_rows = np.empty(0, dtype=np.int32)
            ef_r_col = np.empty(0, dtype=np.int32)
            ef_r_sign = np.empty(0, dtype=np.float64)
            if np.any(is_edge):
                m_ef = is_edge & ((mt_arr == mt_f) | (mt_arr == mt_ff) | (mt_arr == mt_ft))
                if np.any(m_ef):
                    r = np.flatnonzero(m_ef)
                    ep = pos_arr[r]
                    sgn = np.where(mt_arr[r] == mt_ft, -1.0, 1.0)
                    ef_rows = r.astype(np.int64)
                    ef_pos = ep
                    ef_sign = sgn
                    pl = passive_lookup[ep]
                    pm = pl >= 0
                    if np.any(pm):
                        ef_p_rows = r[pm].astype(np.int32)
                        ef_p_idx = pl[pm]
                        ef_p_i = net.edge_i[ep[pm]].astype(np.int32)
                        ef_p_j = net.edge_j[ep[pm]].astype(np.int32)
                        ef_p_sign = sgn[pm]
                    rc = self.regulated_state_by_edge[ep]
                    rm = (~pm) & (rc >= 0)
                    if np.any(rm):
                        ef_r_rows = r[rm].astype(np.int32)
                        ef_r_col = rc[rm].astype(np.int32)
                        ef_r_sign = sgn[rm]
                    handled[r] = True
                m_epf = is_edge & (mt_arr == mt_pf)
                if np.any(m_epf):
                    r = np.flatnonzero(m_epf)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(net.edge_i[pos_arr[r]].astype(np.int32))
                    handled[r] = True
                m_ept = is_edge & (mt_arr == mt_pt)
                if np.any(m_ept):
                    r = np.flatnonzero(m_ept)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(net.edge_j[pos_arr[r]].astype(np.int32))
                    handled[r] = True
                if net.thermal:
                    m_imp_t = is_edge & ((mt_arr == mt_tsf) | (mt_arr == mt_tst) | (mt_arr == mt_trf) | (mt_arr == mt_trt))
                    if np.any(m_imp_t):
                        r_cand = np.flatnonzero(m_imp_t)
                        ep_c = pos_arr[r_cand]
                        ei_c = net.edge_i[ep_c]
                        ej_c = net.edge_j[ep_c]
                        keep = ~(np.asarray(net.node_explicit_return[ei_c], dtype=bool) | np.asarray(net.node_explicit_return[ej_c], dtype=bool))
                        if np.any(keep):
                            r = r_cand[keep]
                            ep = pos_arr[r]
                            ei = net.edge_i[ep]
                            ej = net.edge_j[ep]
                            mt_r = mt_arr[r]
                            is_sup = (mt_r == mt_tsf) | (mt_r == mt_tst)
                            si_col = np.where(
                                is_sup,
                                net.supply_temperature_state_by_node[ei],
                                net.return_temperature_state_by_node[ei],
                            )
                            sj_col = np.where(
                                is_sup,
                                net.supply_temperature_state_by_node[ej],
                                net.return_temperature_state_by_node[ej],
                            )
                            # 隐式回水管段同样遵循迎风热损：供水顺流 (+1.0)、回水逆流 (-1.0)
                            adv_rows_chunks.append(r.astype(np.int32))
                            adv_pos_chunks.append(ep)
                            adv_i_chunks.append(ei.astype(np.int32))
                            adv_j_chunks.append(ej.astype(np.int32))
                            adv_is_from_chunks.append((mt_r == mt_tsf) | (mt_r == mt_trf))
                            adv_si_chunks.append((self.base_temperature + si_col).astype(np.int32))
                            adv_sj_chunks.append((self.base_temperature + sj_col).astype(np.int32))
                            adv_loss_chunks.append(net.edge_heat_loss[ep].astype(np.float64))
                            adv_amb_chunks.append(np.full(r.size, amb_temp, dtype=np.float64))
                            adv_os_chunks.append(np.ones(r.size, dtype=np.float64))
                            adv_oo_chunks.append(np.zeros(r.size, dtype=np.float64))
                            adv_pi_chunks.append(passive_lookup[ep])
                            adv_rc_chunks.append(self.regulated_state_by_edge[ep].astype(np.int32))
                            adv_fs_chunks.append(np.where(is_sup, 1.0, -1.0))
                            handled[r] = True
                    m_exp_t = is_edge & ((mt_arr == mt_tf) | (mt_arr == mt_tt))
                    if np.any(m_exp_t):
                        r_cand = np.flatnonzero(m_exp_t)
                        ep_c = pos_arr[r_cand]
                        ei_c = net.edge_i[ep_c]
                        ej_c = net.edge_j[ep_c]
                        keep = np.asarray(net.node_explicit_return[ei_c], dtype=bool) | np.asarray(net.node_explicit_return[ej_c], dtype=bool)
                        if np.any(keep):
                            r = r_cand[keep]
                            ep = pos_arr[r]
                            ei = net.edge_i[ep]
                            ej = net.edge_j[ep]
                            adv_rows_chunks.append(r.astype(np.int32))
                            adv_pos_chunks.append(ep)
                            adv_i_chunks.append(ei.astype(np.int32))
                            adv_j_chunks.append(ej.astype(np.int32))
                            adv_is_from_chunks.append(mt_arr[r] == mt_tf)
                            adv_si_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ei]).astype(np.int32))
                            adv_sj_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ej]).astype(np.int32))
                            adv_loss_chunks.append(net.edge_heat_loss[ep].astype(np.float64))
                            adv_amb_chunks.append(np.full(r.size, amb_temp, dtype=np.float64))
                            adv_os_chunks.append(np.ones(r.size, dtype=np.float64))
                            adv_oo_chunks.append(np.zeros(r.size, dtype=np.float64))
                            adv_pi_chunks.append(passive_lookup[ep])
                            adv_rc_chunks.append(self.regulated_state_by_edge[ep].astype(np.int32))
                            adv_fs_chunks.append(np.ones(r.size, dtype=np.float64))
                            handled[r] = True
                elif net.steam:
                    m_s_adv = is_edge & ((mt_arr == mt_hf) | (mt_arr == mt_ht) | (mt_arr == mt_tf) | (mt_arr == mt_tt))
                    if np.any(m_s_adv):
                        r = np.flatnonzero(m_s_adv)
                        ep = pos_arr[r]
                        ei = net.edge_i[ep]
                        ej = net.edge_j[ep]
                        mt_r = mt_arr[r]
                        is_t = (mt_r == mt_tf) | (mt_r == mt_tt)
                        adv_rows_chunks.append(r.astype(np.int32))
                        adv_pos_chunks.append(ep)
                        adv_i_chunks.append(ei.astype(np.int32))
                        adv_j_chunks.append(ej.astype(np.int32))
                        adv_is_from_chunks.append((mt_r == mt_hf) | (mt_r == mt_tf))
                        adv_si_chunks.append((self.base_enthalpy + ei).astype(np.int32))
                        adv_sj_chunks.append((self.base_enthalpy + ej).astype(np.int32))
                        adv_loss_chunks.append(net.edge_heat_loss[ep].astype(np.float64))
                        adv_amb_chunks.append(np.full(r.size, amb_enth, dtype=np.float64))
                        adv_os_chunks.append(np.where(is_t, steam_t_scale, 1.0))
                        adv_oo_chunks.append(np.where(is_t, steam_t_offset, 0.0))
                        adv_pi_chunks.append(passive_lookup[ep])
                        adv_rc_chunks.append(self.regulated_state_by_edge[ep].astype(np.int32))
                        adv_fs_chunks.append(np.ones(r.size, dtype=np.float64))
                        handled[r] = True

            # 3. Source / Storage 量测
            if np.any(is_src):
                m = is_src & ((mt_arr == mt_p) | (mt_arr == mt_pt))
                if np.any(m):
                    r = np.flatnonzero(m)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(net.source_supply_node_pos[pos_arr[r]].astype(np.int32))
                    handled[r] = True
                m = is_src & (mt_arr == mt_pf)
                if np.any(m):
                    r = np.flatnonzero(m)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(net.source_return_node_pos[pos_arr[r]].astype(np.int32))
                    handled[r] = True
                if net.thermal:
                    m = is_src & (mt_arr == mt_ts)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        sn = net.source_supply_node_pos[pos_arr[r]]
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[sn]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_src & (mt_arr == mt_tr)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        rn = net.source_return_node_pos[pos_arr[r]]
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.return_temperature_state_by_node[rn]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                elif net.steam:
                    # 仅非混流单源叶节点在正向出汽时节点比焓≡设定比焓，可走线性快路径；
                    # 多源共点或管段度>=2混流节点须按实时 source_flow 方向区分设定比焓与节点混焓，交由 fallback 精确处理
                    m = is_src & (mt_arr == mt_h)
                    if np.any(m):
                        r_all = np.flatnonzero(m)
                        non_mix = np.asarray([not self._is_steam_source_mixing_node(net, int(pos_arr[ri])) for ri in r_all], dtype=bool)
                        if np.any(non_mix):
                            r = r_all[non_mix]
                            sn = net.source_supply_node_pos[pos_arr[r]]
                            lin_rows_chunks.append(r.astype(np.int32))
                            lin_cols_chunks.append((self.base_enthalpy + sn).astype(np.int32))
                            lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                            lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                            handled[r] = True
                    m = is_src & (mt_arr == mt_temp)
                    if np.any(m):
                        r_all = np.flatnonzero(m)
                        non_mix = np.asarray([not self._is_steam_source_mixing_node(net, int(pos_arr[ri])) for ri in r_all], dtype=bool)
                        if np.any(non_mix):
                            r = r_all[non_mix]
                            sn = net.source_supply_node_pos[pos_arr[r]]
                            lin_rows_chunks.append(r.astype(np.int32))
                            lin_cols_chunks.append((self.base_enthalpy + sn).astype(np.int32))
                            lin_scale_chunks.append(np.full(r.size, steam_t_scale, dtype=np.float64))
                            lin_offset_chunks.append(np.full(r.size, steam_t_offset, dtype=np.float64))
                            handled[r] = True

            # 4. Load 量测
            if np.any(is_load):
                m = is_load & (mt_arr == mt_f)
                if np.any(m):
                    r = np.flatnonzero(m)
                    const_rows_chunks.append(r.astype(np.int32))
                    const_vals_chunks.append(net.load_flow_set[pos_arr[r]].astype(np.float64))
                    handled[r] = True
                m = is_load & ((mt_arr == mt_p) | (mt_arr == mt_pf))
                if np.any(m):
                    r = np.flatnonzero(m)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(net.load_supply_node_pos[pos_arr[r]].astype(np.int32))
                    handled[r] = True
                m = is_load & (mt_arr == mt_pt)
                if np.any(m):
                    r = np.flatnonzero(m)
                    p_rows_chunks.append(r.astype(np.int32))
                    p_nodes_chunks.append(net.load_return_node_pos[pos_arr[r]].astype(np.int32))
                    handled[r] = True
                if net.thermal:
                    m = is_load & (mt_arr == mt_ts)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        sn = net.load_supply_node_pos[pos_arr[r]]
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[sn]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_load & (mt_arr == mt_tr)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        rn = net.load_return_node_pos[pos_arr[r]]
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.return_temperature_state_by_node[rn]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_load & (mt_arr == mt_heat)
                    if np.any(m):
                        r_cand = np.flatnonzero(m)
                        lp_cand = pos_arr[r_cand]
                        # 与 HeatSource HEAT 严格对称：仅纯单负荷无混流叶回水节点满足 m_l*cp*(T_s - T_r) == load_heat_power，
                        # 混流/多负荷共回水节点统一按 LF 精确常值 load_heat_power[pos]（零导数）
                        pure_leaf_l = np.asarray(
                            [self._is_heat_load_pure_leaf_return(net, int(lp_i)) for lp_i in lp_cand],
                            dtype=bool,
                        )
                        keep_fix = ~pure_leaf_l
                        if np.any(keep_fix):
                            r = r_cand[keep_fix]
                            const_rows_chunks.append(r.astype(np.int32))
                            const_vals_chunks.append(net.load_heat_power[pos_arr[r]].astype(np.float64))
                            handled[r] = True
                        if np.any(pure_leaf_l):
                            r = r_cand[pure_leaf_l]
                            lp = pos_arr[r]
                            sn = net.load_supply_node_pos[lp]
                            rn = net.load_return_node_pos[lp]
                            sc_lh = net.load_flow_set[lp].astype(np.float64) * cp
                            lin2_rows_chunks.append(r.astype(np.int32))
                            lin2_c1_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[sn]).astype(np.int32))
                            lin2_c2_chunks.append((self.base_temperature + net.return_temperature_state_by_node[rn]).astype(np.int32))
                            lin2_s1_chunks.append(sc_lh)
                            lin2_s2_chunks.append(-sc_lh)
                            lin2_off_chunks.append(np.zeros(r.size, dtype=np.float64))
                            handled[r] = True
                elif net.steam:
                    m = is_load & (mt_arr == mt_h)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        sn = net.load_supply_node_pos[pos_arr[r]]
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_enthalpy + sn).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_load & (mt_arr == mt_temp)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        sn = net.load_supply_node_pos[pos_arr[r]]
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_enthalpy + sn).astype(np.int32))
                        lin_scale_chunks.append(np.full(r.size, steam_t_scale, dtype=np.float64))
                        lin_offset_chunks.append(np.full(r.size, steam_t_offset, dtype=np.float64))
                        handled[r] = True
                    m = is_load & (mt_arr == mt_heat)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lp = pos_arr[r]
                        sn = net.load_supply_node_pos[lp]
                        # 蒸汽流量 t/h、比焓 kJ/kg：1 (t/h)*(kJ/kg) = (1/3.6) kW，与 steam_lf.py 严格同口径
                        lf_v = net.load_flow_set[lp].astype(np.float64) / 3.6
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_enthalpy + sn).astype(np.int32))
                        lin_scale_chunks.append(lf_v)
                        lin_offset_chunks.append(-lf_v * net.load_condensate_enthalpy[lp].astype(np.float64))
                        handled[r] = True

            # 5. HeatExchanger 纯向量化通道（覆盖全部 7 类换热站量测，消除逐行 Python 循环）
            if net.thermal and int(net.exchanger_i.size) > 0:
                exch_dtc = int(DEVICE_TYPE_CODES.get("HeatExchanger", -1))
                is_exch = (dt_arr == exch_dtc) & (pos_arr >= 0) & (pos_arr < int(net.exchanger_i.size))
                if np.any(is_exch):
                    ex_ps = np.asarray(net.exchanger_primary_supply, dtype=np.int64)
                    ex_pr = np.asarray(net.exchanger_primary_return, dtype=np.int64)
                    ex_ss = np.asarray(net.exchanger_secondary_supply, dtype=np.int64)
                    ex_sr = np.asarray(net.exchanger_secondary_return, dtype=np.int64)
                    ex_pm_raw = np.asarray(net.exchanger_primary_flow, dtype=np.float64)
                    ex_sm_raw = np.asarray(net.exchanger_secondary_flow, dtype=np.float64)
                    ex_zero = (ex_pm_raw <= 1e-9) | (ex_sm_raw <= 1e-9)
                    ex_pm = np.maximum(ex_pm_raw, 1e-12)
                    ex_sm = np.maximum(ex_sm_raw, 1e-12)
                    ex_loss = 1.0 - np.asarray(net.exchanger_heat_loss, dtype=np.float64)
                    ex_is_eff = np.asarray([str(ct) == "EFFECTIVENESS" for ct in net.exchanger_control_type], dtype=bool)
                    ex_hg = np.where(
                        ex_is_eff & (~ex_zero),
                        np.asarray(net.exchanger_effectiveness, dtype=np.float64) * np.minimum(ex_pm, ex_sm) * cp,
                        0.0,
                    )
                    ex_hset = np.where(ex_zero, 0.0, np.asarray(net.exchanger_heat_set, dtype=np.float64))
                    m = is_exch & (mt_arr == mt_pf)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        p_rows_chunks.append(r.astype(np.int32))
                        p_nodes_chunks.append(ex_ps[pos_arr[r]].astype(np.int32))
                        handled[r] = True
                    m = is_exch & (mt_arr == mt_pt)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        p_rows_chunks.append(r.astype(np.int32))
                        p_nodes_chunks.append(ex_sr[pos_arr[r]].astype(np.int32))
                        handled[r] = True
                    m = is_exch & (mt_arr == mt_tsf)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ex_ps[pos_arr[r]]]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_exch & (mt_arr == mt_trt)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        lin_rows_chunks.append(r.astype(np.int32))
                        lin_cols_chunks.append((self.base_temperature + net.return_temperature_state_by_node[ex_sr[pos_arr[r]]]).astype(np.int32))
                        lin_scale_chunks.append(np.ones(r.size, dtype=np.float64))
                        lin_offset_chunks.append(np.zeros(r.size, dtype=np.float64))
                        handled[r] = True
                    m = is_exch & (mt_arr == mt_heat)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        ep_e = pos_arr[r]
                        eff_m = ex_is_eff[ep_e] & (~ex_zero[ep_e])
                        if np.any(~eff_m):
                            r_f = r[~eff_m]
                            const_rows_chunks.append(r_f.astype(np.int32))
                            const_vals_chunks.append(np.where(ex_zero[pos_arr[r_f]], 0.0, ex_hset[pos_arr[r_f]]))
                            handled[r_f] = True
                        if np.any(eff_m):
                            r_e = r[eff_m]
                            ep_ee = pos_arr[r_e]
                            hg_e = ex_hg[ep_ee]
                            lin2_rows_chunks.append(r_e.astype(np.int32))
                            lin2_c1_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ex_ps[ep_ee]]).astype(np.int32))
                            lin2_c2_chunks.append((self.base_temperature + net.return_temperature_state_by_node[ex_sr[ep_ee]]).astype(np.int32))
                            lin2_s1_chunks.append(hg_e)
                            lin2_s2_chunks.append(-hg_e)
                            lin2_off_chunks.append(np.zeros(r_e.size, dtype=np.float64))
                            handled[r_e] = True
                    m = is_exch & (mt_arr == mt_trf)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        ep_e = pos_arr[r]
                        z_m = ex_zero[ep_e]
                        if np.any(z_m):
                            r_z = r[z_m]
                            ep_z = ep_e[z_m]
                            lin_rows_chunks.append(r_z.astype(np.int32))
                            lin_cols_chunks.append((self.base_temperature + net.return_temperature_state_by_node[ex_pr[ep_z]]).astype(np.int32))
                            lin_scale_chunks.append(np.ones(r_z.size, dtype=np.float64))
                            lin_offset_chunks.append(np.zeros(r_z.size, dtype=np.float64))
                            handled[r_z] = True
                        if np.any(~z_m):
                            r_nz = r[~z_m]
                            ep_nz = ep_e[~z_m]
                            sc_tr = ex_hg[ep_nz] / (ex_pm[ep_nz] * cp)
                            off_tr = np.where(ex_is_eff[ep_nz], 0.0, -ex_hset[ep_nz] / (ex_pm[ep_nz] * cp))
                            lin2_rows_chunks.append(r_nz.astype(np.int32))
                            lin2_c1_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ex_ps[ep_nz]]).astype(np.int32))
                            lin2_c2_chunks.append((self.base_temperature + net.return_temperature_state_by_node[ex_sr[ep_nz]]).astype(np.int32))
                            lin2_s1_chunks.append(1.0 - sc_tr)
                            lin2_s2_chunks.append(sc_tr)
                            lin2_off_chunks.append(off_tr)
                            handled[r_nz] = True
                    m = is_exch & (mt_arr == mt_tst)
                    if np.any(m):
                        r = np.flatnonzero(m)
                        ep_e = pos_arr[r]
                        z_m = ex_zero[ep_e]
                        if np.any(z_m):
                            r_z = r[z_m]
                            ep_z = ep_e[z_m]
                            lin_rows_chunks.append(r_z.astype(np.int32))
                            lin_cols_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ex_ss[ep_z]]).astype(np.int32))
                            lin_scale_chunks.append(np.ones(r_z.size, dtype=np.float64))
                            lin_offset_chunks.append(np.zeros(r_z.size, dtype=np.float64))
                            handled[r_z] = True
                        if np.any(~z_m):
                            r_nz = r[~z_m]
                            ep_nz = ep_e[~z_m]
                            sc_ts = ex_loss[ep_nz] * ex_hg[ep_nz] / (ex_sm[ep_nz] * cp)
                            off_ts = np.where(ex_is_eff[ep_nz], 0.0, ex_loss[ep_nz] * ex_hset[ep_nz] / (ex_sm[ep_nz] * cp))
                            lin2_rows_chunks.append(r_nz.astype(np.int32))
                            lin2_c1_chunks.append((self.base_temperature + net.supply_temperature_state_by_node[ex_ps[ep_nz]]).astype(np.int32))
                            lin2_c2_chunks.append((self.base_temperature + net.return_temperature_state_by_node[ex_sr[ep_nz]]).astype(np.int32))
                            lin2_s1_chunks.append(sc_ts)
                            lin2_s2_chunks.append(1.0 - sc_ts)
                            lin2_off_chunks.append(off_ts)
                            handled[r_nz] = True

            mt_law_fast = int(MEAS_TYPE_CODES.get("PIPE_LAW", -1))
            mt_reg_law_fast = int(MEAS_TYPE_CODES.get("REG_LAW", -1))
            law_fast_m = (mt_arr == mt_law_fast) | (mt_arr == mt_reg_law_fast)
            if np.any(law_fast_m):
                handled[law_fast_m] = True  # 由 _attach_pipe_law_plan 统一挂载
            rem_rows = np.flatnonzero(~handled)
            if rem_rows.size:
                fallback_items = [(int(r), active[int(r)]) for r in rem_rows.tolist()]
                has_source_meas = bool(np.any(is_src[rem_rows]))
                fallback_needs_flow_deriv = bool(np.any(is_edge[rem_rows]) or has_source_meas)

            def _cat(chunks, dtype):
                if not chunks:
                    return np.empty(0, dtype=dtype)
                return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

            plan = {
                "p_rows": _cat(p_rows_chunks, np.int32),
                "p_nodes": _cat(p_nodes_chunks, np.int32),
                "edge_flow_rows": ef_rows,
                "edge_flow_pos": ef_pos,
                "edge_flow_sign": ef_sign,
                "edge_flow_passive_rows": ef_p_rows,
                "edge_flow_passive_idx": ef_p_idx,
                "edge_flow_passive_i": ef_p_i,
                "edge_flow_passive_j": ef_p_j,
                "edge_flow_passive_sign": ef_p_sign,
                "edge_flow_reg_rows": ef_r_rows,
                "edge_flow_reg_col": ef_r_col,
                "edge_flow_reg_sign": ef_r_sign,
                "lin_rows": _cat(lin_rows_chunks, np.int32),
                "lin_cols": _cat(lin_cols_chunks, np.int32),
                "lin_scale": _cat(lin_scale_chunks, np.float64),
                "lin_offset": _cat(lin_offset_chunks, np.float64),
                "lin2_rows": _cat(lin2_rows_chunks, np.int32),
                "lin2_c1": _cat(lin2_c1_chunks, np.int32),
                "lin2_c2": _cat(lin2_c2_chunks, np.int32),
                "lin2_s1": _cat(lin2_s1_chunks, np.float64),
                "lin2_s2": _cat(lin2_s2_chunks, np.float64),
                "lin2_offset": _cat(lin2_off_chunks, np.float64),
                "adv_rows": _cat(adv_rows_chunks, np.int32),
                "adv_pos": _cat(adv_pos_chunks, np.int64),
                "adv_i": _cat(adv_i_chunks, np.int32),
                "adv_j": _cat(adv_j_chunks, np.int32),
                "adv_is_from": _cat(adv_is_from_chunks, bool),
                "adv_state_i": _cat(adv_si_chunks, np.int32),
                "adv_state_j": _cat(adv_sj_chunks, np.int32),
                "adv_loss": _cat(adv_loss_chunks, np.float64),
                "adv_amb": _cat(adv_amb_chunks, np.float64),
                "adv_out_scale": _cat(adv_os_chunks, np.float64),
                "adv_out_offset": _cat(adv_oo_chunks, np.float64),
                "adv_passive_idx": _cat(adv_pi_chunks, np.int64),
                "adv_reg_col": _cat(adv_rc_chunks, np.int32),
                "adv_flow_sign": _cat(adv_fs_chunks, np.float64),
                "const_rows": _cat(const_rows_chunks, np.int32),
                "const_vals": _cat(const_vals_chunks, np.float64),
                "zi_rows": zi_rows_arr,
                "zi_incidence": net.incidence[zi_nodes_arr].tocsr() if zi_rows_arr.size else None,
                "tbal_plan": (
                    self._build_thermal_balance_plan(
                        _cat(tbal_rows_chunks, np.int32),
                        _cat(tbal_nodes_chunks, np.int64),
                        _cat(tbal_modes_chunks, np.int8),
                    )
                    if tbal_rows_chunks
                    else None
                ),
                "fallback_items": fallback_items,
                "has_source_meas": has_source_meas,
                "fallback_needs_flow_deriv": fallback_needs_flow_deriv,
            }
            plan = self._attach_pipe_law_plan(plan, active)
            if use_cache:
                self._compiled_meas_plan_key = key
                self._compiled_meas_plan = plan
            elif use_aux_cache:
                self._aux_compiled_meas_plan_ref = active
                self._aux_compiled_meas_plan_key = aux_key
                self._aux_compiled_meas_plan = plan
            return plan

        for row, measurement in enumerate(active):
            device_type = str(measurement.device_type)
            meas_type = str(measurement.meas_type)
            pos = int(measurement.device_pos)
            if device_type == node_type:
                if meas_type == "PRESSURE":
                    p_rows.append(row)
                    p_nodes.append(pos)
                elif meas_type == "FLOW_BALANCE":
                    zi_rows.append(row)
                    zi_nodes.append(pos)
                elif net.thermal and meas_type == "TS_BALANCE":
                    tbal_rows.append(row)
                    tbal_nodes.append(pos)
                    tbal_modes.append(0)
                elif net.thermal and meas_type == "TR_BALANCE":
                    tbal_rows.append(row)
                    tbal_nodes.append(pos)
                    tbal_modes.append(1)
                elif net.steam and meas_type == "H_BALANCE":
                    tbal_rows.append(row)
                    tbal_nodes.append(pos)
                    tbal_modes.append(2)
                elif net.thermal and meas_type in ("T_SUPPLY", "TEMPERATURE"):
                    lin_rows.append(row)
                    lin_cols.append(self.base_temperature + int(net.supply_temperature_state_by_node[pos]))
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.thermal and meas_type == "T_RETURN":
                    lin_rows.append(row)
                    lin_cols.append(self.base_temperature + int(net.return_temperature_state_by_node[pos]))
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.steam and meas_type == "ENTHALPY":
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + pos)
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.steam and meas_type == "TEMPERATURE":
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + pos)
                    lin_scale.append(steam_t_scale)
                    lin_offset.append(steam_t_offset)
                else:
                    fallback_items.append((row, measurement))
            elif device_type in edge_types:
                ei = int(net.edge_i[pos])
                ej = int(net.edge_j[pos])
                if meas_type in ("FLOW", "FLOW_FROM", "FLOW_TO"):
                    sign = -1.0 if meas_type == "FLOW_TO" else 1.0
                    edge_flow_rows.append(row)
                    edge_flow_pos.append(pos)
                    edge_flow_sign.append(sign)
                    p_idx = int(passive_lookup[pos])
                    if p_idx >= 0:
                        edge_flow_passive_rows.append(row)
                        edge_flow_passive_idx.append(p_idx)
                        edge_flow_passive_i.append(ei)
                        edge_flow_passive_j.append(ej)
                        edge_flow_passive_sign.append(sign)
                    else:
                        reg_col = int(self.regulated_state_by_edge[pos])
                        if reg_col >= 0:
                            edge_flow_reg_rows.append(row)
                            edge_flow_reg_col.append(reg_col)
                            edge_flow_reg_sign.append(sign)
                elif meas_type == "PRESSURE_FROM":
                    p_rows.append(row)
                    p_nodes.append(ei)
                elif meas_type == "PRESSURE_TO":
                    p_rows.append(row)
                    p_nodes.append(ej)
                elif net.thermal and not (bool(net.node_explicit_return[ei]) or bool(net.node_explicit_return[ej])) and meas_type in ("TS_FROM", "TS_TO", "TR_FROM", "TR_TO"):
                    is_sup = meas_type.startswith("TS")
                    smap = net.supply_temperature_state_by_node if is_sup else net.return_temperature_state_by_node
                    adv_rows.append(row)
                    adv_pos.append(pos)
                    adv_i.append(ei)
                    adv_j.append(ej)
                    adv_is_from.append(meas_type.endswith("FROM"))
                    adv_state_i.append(self.base_temperature + int(smap[ei]))
                    adv_state_j.append(self.base_temperature + int(smap[ej]))
                    adv_loss.append(float(net.edge_heat_loss[pos]))
                    adv_amb.append(amb_temp)
                    adv_out_scale.append(1.0)
                    adv_out_offset.append(0.0)
                    adv_passive_idx.append(int(passive_lookup[pos]))
                    adv_reg_col.append(int(self.regulated_state_by_edge[pos]))
                    adv_flow_sign.append(1.0 if is_sup else -1.0)
                elif net.thermal and (bool(net.node_explicit_return[ei]) or bool(net.node_explicit_return[ej])) and meas_type in ("T_FROM", "T_TO"):
                    adv_rows.append(row)
                    adv_pos.append(pos)
                    adv_i.append(ei)
                    adv_j.append(ej)
                    adv_is_from.append(meas_type == "T_FROM")
                    adv_state_i.append(self.base_temperature + int(net.supply_temperature_state_by_node[ei]))
                    adv_state_j.append(self.base_temperature + int(net.supply_temperature_state_by_node[ej]))
                    adv_loss.append(float(net.edge_heat_loss[pos]))
                    adv_amb.append(amb_temp)
                    adv_out_scale.append(1.0)
                    adv_out_offset.append(0.0)
                    adv_passive_idx.append(int(passive_lookup[pos]))
                    adv_reg_col.append(int(self.regulated_state_by_edge[pos]))
                    adv_flow_sign.append(1.0)
                elif meas_type in ("PIPE_LAW", "REG_LAW"):
                    pass  # 由 _attach_pipe_law_plan 统一挂载
                elif net.steam and meas_type in ("H_FROM", "H_TO", "T_FROM", "T_TO"):
                    is_t = meas_type.startswith("T")
                    adv_rows.append(row)
                    adv_pos.append(pos)
                    adv_i.append(ei)
                    adv_j.append(ej)
                    adv_is_from.append(meas_type.endswith("FROM"))
                    adv_state_i.append(self.base_enthalpy + ei)
                    adv_state_j.append(self.base_enthalpy + ej)
                    adv_loss.append(float(net.edge_heat_loss[pos]))
                    adv_amb.append(amb_enth)
                    adv_out_scale.append(steam_t_scale if is_t else 1.0)
                    adv_out_offset.append(steam_t_offset if is_t else 0.0)
                    adv_passive_idx.append(int(passive_lookup[pos]))
                    adv_reg_col.append(int(self.regulated_state_by_edge[pos]))
                    adv_flow_sign.append(1.0)
                else:
                    fallback_items.append((row, measurement))
                    fallback_needs_flow_deriv = True
            elif device_type in source_types:
                sn = int(net.source_supply_node_pos[pos])
                rn = int(net.source_return_node_pos[pos])
                if meas_type in ("PRESSURE", "PRESSURE_TO"):
                    p_rows.append(row)
                    p_nodes.append(sn)
                elif meas_type == "PRESSURE_FROM":
                    p_rows.append(row)
                    p_nodes.append(rn)
                elif net.thermal and meas_type == "T_SUPPLY":
                    lin_rows.append(row)
                    lin_cols.append(self.base_temperature + int(net.supply_temperature_state_by_node[sn]))
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.thermal and meas_type == "T_RETURN":
                    lin_rows.append(row)
                    lin_cols.append(self.base_temperature + int(net.return_temperature_state_by_node[rn]))
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.steam and meas_type == "ENTHALPY" and not self._is_steam_source_mixing_node(net, pos):
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + sn)
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.steam and meas_type == "TEMPERATURE" and not self._is_steam_source_mixing_node(net, pos):
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + sn)
                    lin_scale.append(steam_t_scale)
                    lin_offset.append(steam_t_offset)
                else:
                    has_source_meas = True
                    fallback_needs_flow_deriv = True
                    fallback_items.append((row, measurement))
            elif device_type == load_type:
                sn = int(net.load_supply_node_pos[pos])
                rn = int(net.load_return_node_pos[pos])
                if meas_type == "FLOW":
                    const_rows.append(row)
                    const_vals.append(float(net.load_flow_set[pos]))
                elif meas_type in ("PRESSURE", "PRESSURE_FROM"):
                    p_rows.append(row)
                    p_nodes.append(sn)
                elif meas_type == "PRESSURE_TO":
                    p_rows.append(row)
                    p_nodes.append(rn)
                elif net.thermal and meas_type == "T_SUPPLY":
                    lin_rows.append(row)
                    lin_cols.append(self.base_temperature + int(net.supply_temperature_state_by_node[sn]))
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.thermal and meas_type == "T_RETURN":
                    lin_rows.append(row)
                    lin_cols.append(self.base_temperature + int(net.return_temperature_state_by_node[rn]))
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.thermal and meas_type == "HEAT" and not self._is_heat_load_pure_leaf_return(net, pos):
                    const_rows.append(row)
                    const_vals.append(float(net.load_heat_power[pos]))
                elif net.steam and meas_type == "ENTHALPY":
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + sn)
                    lin_scale.append(1.0)
                    lin_offset.append(0.0)
                elif net.steam and meas_type == "TEMPERATURE":
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + sn)
                    lin_scale.append(steam_t_scale)
                    lin_offset.append(steam_t_offset)
                elif net.steam and meas_type == "HEAT":
                    lf_val = float(net.load_flow_set[pos]) / 3.6
                    lin_rows.append(row)
                    lin_cols.append(self.base_enthalpy + sn)
                    lin_scale.append(lf_val)
                    lin_offset.append(-lf_val * float(net.load_condensate_enthalpy[pos]))
                else:
                    fallback_items.append((row, measurement))
            else:
                fallback_items.append((row, measurement))

        plan = {
            "p_rows": np.asarray(p_rows, dtype=np.int32),
            "p_nodes": np.asarray(p_nodes, dtype=np.int32),
            "edge_flow_rows": np.asarray(edge_flow_rows, dtype=np.int64),
            "edge_flow_pos": np.asarray(edge_flow_pos, dtype=np.int64),
            "edge_flow_sign": np.asarray(edge_flow_sign, dtype=np.float64),
            "edge_flow_passive_rows": np.asarray(edge_flow_passive_rows, dtype=np.int32),
            "edge_flow_passive_idx": np.asarray(edge_flow_passive_idx, dtype=np.int64),
            "edge_flow_passive_i": np.asarray(edge_flow_passive_i, dtype=np.int32),
            "edge_flow_passive_j": np.asarray(edge_flow_passive_j, dtype=np.int32),
            "edge_flow_passive_sign": np.asarray(edge_flow_passive_sign, dtype=np.float64),
            "edge_flow_reg_rows": np.asarray(edge_flow_reg_rows, dtype=np.int32),
            "edge_flow_reg_col": np.asarray(edge_flow_reg_col, dtype=np.int32),
            "edge_flow_reg_sign": np.asarray(edge_flow_reg_sign, dtype=np.float64),
            "lin_rows": np.asarray(lin_rows, dtype=np.int32),
            "lin_cols": np.asarray(lin_cols, dtype=np.int32),
            "lin_scale": np.asarray(lin_scale, dtype=np.float64),
            "lin_offset": np.asarray(lin_offset, dtype=np.float64),
            "adv_rows": np.asarray(adv_rows, dtype=np.int32),
            "adv_pos": np.asarray(adv_pos, dtype=np.int64),
            "adv_i": np.asarray(adv_i, dtype=np.int32),
            "adv_j": np.asarray(adv_j, dtype=np.int32),
            "adv_is_from": np.asarray(adv_is_from, dtype=bool),
            "adv_state_i": np.asarray(adv_state_i, dtype=np.int32),
            "adv_state_j": np.asarray(adv_state_j, dtype=np.int32),
            "adv_loss": np.asarray(adv_loss, dtype=np.float64),
            "adv_amb": np.asarray(adv_amb, dtype=np.float64),
            "adv_out_scale": np.asarray(adv_out_scale, dtype=np.float64),
            "adv_out_offset": np.asarray(adv_out_offset, dtype=np.float64),
            "adv_passive_idx": np.asarray(adv_passive_idx, dtype=np.int64),
            "adv_reg_col": np.asarray(adv_reg_col, dtype=np.int32),
            "adv_flow_sign": np.asarray(adv_flow_sign, dtype=np.float64),
            "const_rows": np.asarray(const_rows, dtype=np.int32),
            "const_vals": np.asarray(const_vals, dtype=np.float64),
            "zi_rows": np.asarray(zi_rows, dtype=np.int32),
            "zi_incidence": net.incidence[np.asarray(zi_nodes, dtype=np.int64)].tocsr() if zi_rows else None,
            "tbal_plan": (
                self._build_thermal_balance_plan(
                    np.asarray(tbal_rows, dtype=np.int32),
                    np.asarray(tbal_nodes, dtype=np.int64),
                    np.asarray(tbal_modes, dtype=np.int8),
                )
                if tbal_rows
                else None
            ),
            "fallback_items": fallback_items,
            "has_source_meas": has_source_meas,
            "fallback_needs_flow_deriv": fallback_needs_flow_deriv,
        }
        plan = self._attach_pipe_law_plan(plan, active)
        if use_cache:
            self._compiled_meas_plan_key = key
            self._compiled_meas_plan = plan
        elif use_aux_cache:
            self._aux_compiled_meas_plan_ref = active
            self._aux_compiled_meas_plan_key = aux_key
            self._aux_compiled_meas_plan = plan
        return plan

    def evaluate(
        self,
        x: np.ndarray,
        measurements: Optional[Sequence[Measurement]] = None,
        *,
        _phys_state: Optional[Dict[str, Any]] = None,
        _compiled_plan: Optional[Dict[str, Any]] = None,
        _trusted_phys: bool = False,
    ) -> np.ndarray:
        if not self.prepared:
            self.prepare()
        active = self.active_measurements if measurements is None else measurements
        plan = _compiled_plan if _compiled_plan is not None else self._get_compiled_meas_plan(active)
        if plan.get("is_pure_const", False):
            return plan["const_full_values"].copy()
        need_src_ev = bool(plan["fallback_items"]) and bool(plan["has_source_meas"])
        if (
            _phys_state is not None
            and self._pipe_law_secant_q is None
            and (
                _trusted_phys
                or (
                    _phys_state.get("x") is not None
                    and (
                        _phys_state["x"] is x
                        or (
                            _phys_state["x"].shape == x.shape
                            and (x.size == 0 or (_phys_state["x"][0] == x[0] and _phys_state["x"][-1] == x[-1]))
                            and np.array_equal(_phys_state["x"], x)
                        )
                    )
                )
            )
        ):
            phys_ev = _phys_state
            if need_src_ev and phys_ev.get("source_flow") is None:
                # 主评价已算完势能与管流，端点评价仅缺 source_flow 时就地补算写回缓存，避免重算全网物理状态
                src_fl_add, _ = self._compute_source_flows_and_derivative_slices(
                    x, phys_ev["flow"], None, need_derivative=False
                )
                phys_ev["source_flow"] = src_fl_add
        else:
            phys_ev = self._get_cached_phys_state(x, need_derivative=False, need_source=need_src_ev)
        potential = phys_ev["potential"]
        flow = phys_ev["flow"]
        p_rows = plan["p_rows"]
        reg_law_rows = plan.get("reg_law_rows")
        fallback_items = plan["fallback_items"]
        pressure = None
        if (
            p_rows.size
            or plan.get("reg_law_needs_pressure", bool(reg_law_rows is not None and reg_law_rows.size))
            or plan.get("fallback_needs_pressure", bool(fallback_items))
        ):
            pot_pos = np.maximum(potential, 1e-12)
            p_pow = self.network.potential_power
            if p_pow == 1 or p_pow == 1.0:
                pressure = pot_pos
            elif p_pow == 2 or p_pow == 2.0:
                pressure = np.sqrt(pot_pos)
            else:
                pressure = pot_pos ** (1.0 / p_pow)
        values = np.zeros(len(active), dtype=np.float64)

        if p_rows.size:
            values[p_rows] = pressure[plan["p_nodes"]]
        edge_flow_rows = plan["edge_flow_rows"]
        if edge_flow_rows.size:
            values[edge_flow_rows] = flow[plan["edge_flow_pos"]] * plan["edge_flow_sign"]
        lin_rows = plan["lin_rows"]
        if lin_rows.size:
            values[lin_rows] = x[plan["lin_cols"]] * plan["lin_scale"] + plan["lin_offset"]
        lin2_rows = plan.get("lin2_rows")
        if lin2_rows is not None and lin2_rows.size:
            values[lin2_rows] = (
                x[plan["lin2_c1"]] * plan["lin2_s1"]
                + x[plan["lin2_c2"]] * plan["lin2_s2"]
                + plan["lin2_offset"]
            )
        const_rows = plan["const_rows"]
        if const_rows.size:
            values[const_rows] = plan["const_vals"]
        zi_rows = plan["zi_rows"]
        if zi_rows.size:
            values[zi_rows] = _csr_matvec_fast(plan["zi_incidence"], flow)
        law_rows = plan.get("law_rows")
        if law_rows is not None and law_rows.size:
            values[law_rows] = self._pipe_law_values(x, plan["law_pidx"]) if self._mixed_active() else 0.0
        if reg_law_rows is not None and reg_law_rows.size:
            rl_i = plan["reg_law_i"]
            rl_j = plan["reg_law_j"]
            # RATIO_CONTROL 在势能变量 u = P^k 上严格线性无曲率: (u_j - r^k * u_i) / pi_base = 0
            u_res = (potential[rl_j] - plan["reg_law_ratio_pow"] * potential[rl_i]) * float(plan["reg_law_u_scale"])
            if plan.get("reg_law_needs_pressure", True):
                p_res = (pressure[rl_j] - pressure[rl_i] - plan["reg_law_gain"]) * float(plan["reg_law_p_scale"])
                values[reg_law_rows] = np.where(plan["reg_law_is_ratio"], u_res, p_res)
            else:
                values[reg_law_rows] = u_res
        tbal_plan = plan.get("tbal_plan")
        if tbal_plan is not None:
            values[tbal_plan["rows"]] = self._eval_thermal_balance_plan(x, flow, tbal_plan)
        adv_rows = plan["adv_rows"]
        if adv_rows.size:
            f_val = flow[plan["adv_pos"]]
            is_pos = np.where(plan["adv_flow_sign"] >= 0.0, f_val >= 0.0, f_val < 0.0)
            up_col = np.where(is_pos, plan["adv_state_i"], plan["adv_state_j"])
            is_up_end = plan["adv_is_from"] == is_pos
            abs_f = np.abs(f_val)
            m_adv_floor = 1.0e-3
            mass = np.maximum(abs_f, m_adv_floor)
            loss_e = plan["adv_loss"]
            exp_full = np.exp(-loss_e / mass)
            # C^1 三次 Hermite 平滑过渡：|f| <= 1e-9 严格保 1.0，|f| >= 1e-3 严格保 exp(-loss/|f|)，
            # 在 (1e-9, 1e-3) 消除阶跃跳变震荡
            exp_floor = np.exp(-loss_e / m_adv_floor)
            t_blend = np.clip((abs_f - 1.0e-9) / (m_adv_floor - 1.0e-9), 0.0, 1.0)
            s_blend = t_blend * t_blend * (3.0 - 2.0 * t_blend)
            factor_blend = 1.0 + (exp_floor - 1.0) * s_blend
            factor = np.where(abs_f >= m_adv_floor, exp_full, factor_blend)
            u_up = x[up_col]
            amb = plan["adv_amb"]
            u_val = np.where(is_up_end, u_up, amb + (u_up - amb) * factor)
            values[adv_rows] = u_val * plan["adv_out_scale"] + plan["adv_out_offset"]

        fallback_items = plan["fallback_items"]
        if not fallback_items:
            return values

        source_flow = (
            phys_ev["source_flow"]
            if need_src_ev and phys_ev["source_flow"] is not None
            else self.network.source_flow_set
        )
        if self.network.thermal:
            temperature_state = x[self.base_temperature : self.base_enthalpy]
            supply = temperature_state[
                self.network.supply_temperature_state_by_node
            ]
            return_temperature = temperature_state[
                self.network.return_temperature_state_by_node
            ]
        else:
            supply = None
            return_temperature = None
        exchanger_values = self._heat_exchanger_state(x) if self.network.thermal else None
        enthalpy = x[self.base_enthalpy :] if self.network.steam else None
        steam_temperature = self._steam_temperature(enthalpy) if enthalpy is not None else None
        net = self.network
        for row, measurement in fallback_items:
            device_type = str(measurement.device_type)
            meas_type = str(measurement.meas_type)
            pos = int(measurement.device_pos)
            if device_type == f"{net.prefix}Node":
                if meas_type == "PRESSURE":
                    values[row] = pressure[pos]
                elif meas_type == "T_SUPPLY" and supply is not None:
                    values[row] = supply[pos]
                elif meas_type == "T_RETURN" and return_temperature is not None:
                    values[row] = return_temperature[pos]
                elif meas_type == "TEMPERATURE" and supply is not None:
                    values[row] = supply[pos]
                elif meas_type == "ENTHALPY" and enthalpy is not None:
                    values[row] = enthalpy[pos]
                elif meas_type == "TEMPERATURE" and steam_temperature is not None:
                    values[row] = steam_temperature[pos]
                else:
                    values[row] = np.nan
            elif device_type in {
                f"{net.prefix}Pipe",
                f"{net.prefix}Valve",
                self._controller_device_type(),
            }:
                i = int(net.edge_i[pos])
                j = int(net.edge_j[pos])
                edge_values = {
                    "FLOW": flow[pos],
                    "FLOW_FROM": flow[pos],
                    "FLOW_TO": -flow[pos],
                    "PRESSURE_FROM": pressure[i],
                    "PRESSURE_TO": pressure[j],
                }
                if supply is not None:
                    abs_f_fb = abs(float(flow[pos]))
                    m_fb_floor = 1.0e-3
                    is_explicit_ret = bool(net.node_explicit_return[i] or net.node_explicit_return[j])
                    hl_fb = float(net.edge_heat_loss[pos])
                    if abs_f_fb <= 1.0e-9:
                        factor = 1.0
                    elif abs_f_fb >= m_fb_floor:
                        factor = float(np.exp(-hl_fb / abs_f_fb))
                    else:
                        tb_fb = (abs_f_fb - 1.0e-9) / (m_fb_floor - 1.0e-9)
                        sb_fb = tb_fb * tb_fb * (3.0 - 2.0 * tb_fb)
                        factor = 1.0 + (float(np.exp(-hl_fb / m_fb_floor)) - 1.0) * sb_fb
                    ambient = float(net.medium.ambient_temperature)
                    if is_explicit_ret:
                        if flow[pos] >= 0.0:
                            t_from = supply[i]
                            t_to = ambient + (supply[i] - ambient) * factor
                        else:
                            t_to = supply[j]
                            t_from = ambient + (supply[j] - ambient) * factor
                        edge_values.update(T_FROM=t_from, T_TO=t_to)
                    else:
                        if flow[pos] >= 0.0:
                            ts_from = supply[i]
                            ts_to = ambient + (supply[i] - ambient) * factor
                            tr_to = return_temperature[j]
                            tr_from = ambient + (return_temperature[j] - ambient) * factor
                        else:
                            ts_to = supply[j]
                            ts_from = ambient + (supply[j] - ambient) * factor
                            tr_from = return_temperature[i]
                            tr_to = ambient + (return_temperature[i] - ambient) * factor
                        edge_values.update(
                            TS_FROM=ts_from,
                            TS_TO=ts_to,
                            TR_FROM=tr_from,
                            TR_TO=tr_to,
                        )
                if enthalpy is not None:
                    abs_f_st = abs(float(flow[pos]))
                    m_st_floor = 1.0e-3
                    hl_st = float(net.edge_heat_loss[pos])
                    if abs_f_st <= 1.0e-9:
                        factor = 1.0
                    elif abs_f_st >= m_st_floor:
                        factor = float(np.exp(-hl_st / abs_f_st))
                    else:
                        tb_st = (abs_f_st - 1.0e-9) / (m_st_floor - 1.0e-9)
                        sb_st = tb_st * tb_st * (3.0 - 2.0 * tb_st)
                        factor = 1.0 + (float(np.exp(-hl_st / m_st_floor)) - 1.0) * sb_st
                    ambient = float(net.medium.ambient_enthalpy)
                    if flow[pos] >= 0.0:
                        h_from = enthalpy[i]
                        h_to = ambient + (enthalpy[i] - ambient) * factor
                    else:
                        h_to = enthalpy[j]
                        h_from = ambient + (enthalpy[j] - ambient) * factor
                    edge_values.update(
                        H_FROM=h_from,
                        H_TO=h_to,
                        T_FROM=self._steam_temperature([h_from])[0],
                        T_TO=self._steam_temperature([h_to])[0],
                    )
                values[row] = edge_values.get(meas_type, np.nan)
            elif device_type in self._source_device_types():
                supply_node = int(net.source_supply_node_pos[pos])
                return_node = int(net.source_return_node_pos[pos])
                if meas_type == "FLOW":
                    values[row] = source_flow[pos]
                elif meas_type == "PRESSURE":
                    values[row] = pressure[supply_node]
                elif meas_type == "PRESSURE_FROM":
                    values[row] = pressure[return_node]
                elif meas_type == "PRESSURE_TO":
                    values[row] = pressure[supply_node]
                elif meas_type == "T_SUPPLY" and supply is not None:
                    values[row] = supply[supply_node]
                elif meas_type == "T_RETURN" and return_temperature is not None:
                    values[row] = return_temperature[return_node]
                elif (
                    meas_type == "HEAT"
                    and supply is not None
                    and return_temperature is not None
                ):
                    sf_v = float(source_flow[pos])
                    t_sup_use = float(supply[supply_node])
                    t_ret_use = float(return_temperature[return_node])
                    # 与 fluid_lf.py 正向热源口径对齐：多热源共点或中间混流节点（管段度>=2）处节点供温为混流温，
                    # 热源正向供热功率须采用该热源自身出口设定温度 source_supply_temperature_set[pos]
                    if sf_v > 1.0e-9:
                        n_src_at_sup = int(np.count_nonzero(np.asarray(net.source_supply_node_pos, dtype=np.int64) == supply_node))
                        deg_sup = int(
                            np.count_nonzero(np.asarray(net.edge_i, dtype=np.int64) == supply_node)
                            + np.count_nonzero(np.asarray(net.edge_j, dtype=np.int64) == supply_node)
                        )
                        exch_sec_sup = getattr(net, "exchanger_secondary_supply", None)
                        exch_pri_ret = getattr(net, "exchanger_primary_return", None)
                        exch_out_sup = (
                            (int(np.count_nonzero(np.asarray(exch_sec_sup, dtype=np.int64) == supply_node)) if exch_sec_sup is not None and len(exch_sec_sup) > 0 else 0)
                            + (int(np.count_nonzero(np.asarray(exch_pri_ret, dtype=np.int64) == supply_node)) if exch_pri_ret is not None and len(exch_pri_ret) > 0 else 0)
                        )
                        if n_src_at_sup > 1 or deg_sup >= 2 or exch_out_sup > 0:
                            t_sset = float(net.source_supply_temperature_set[pos])
                            if np.isfinite(t_sset):
                                t_sup_use = t_sset
                    # 与 fluid_lf.py 反向热汇口径对齐：反向充热且回注回水回路时按回水设定温计热功率
                    elif sf_v < -1.0e-9:
                        is_rev_ret = (
                            bool(net.source_explicit_return[pos])
                            if bool(net.source_is_storage[pos])
                            else (
                                int(net.return_temperature_state_by_node[return_node])
                                != int(net.supply_temperature_state_by_node[supply_node])
                            )
                        )
                        if is_rev_ret:
                            t_rset = float(net.source_return_temperature_set[pos])
                            if np.isfinite(t_rset):
                                t_ret_use = t_rset
                    values[row] = (
                        sf_v
                        * float(net.medium.heat_capacity)
                        * (t_sup_use - t_ret_use)
                    )
                elif meas_type == "ENTHALPY" and enthalpy is not None:
                    sf_st = float(source_flow[pos])
                    h_set_st = float(net.source_enthalpy_set[pos]) if pos < len(net.source_enthalpy_set) else float("nan")
                    if sf_st >= 0.0 and self._is_steam_source_mixing_node(net, pos) and np.isfinite(h_set_st):
                        values[row] = h_set_st
                    else:
                        values[row] = enthalpy[supply_node]
                elif meas_type == "TEMPERATURE" and steam_temperature is not None:
                    sf_st = float(source_flow[pos])
                    h_set_st = float(net.source_enthalpy_set[pos]) if pos < len(net.source_enthalpy_set) else float("nan")
                    if sf_st >= 0.0 and self._is_steam_source_mixing_node(net, pos) and np.isfinite(h_set_st):
                        values[row] = float(self._steam_temperature(np.asarray([h_set_st], dtype=np.float64))[0])
                    else:
                        values[row] = steam_temperature[supply_node]
                else:
                    values[row] = np.nan
            elif device_type == f"{net.prefix}Load":
                supply_node = int(net.load_supply_node_pos[pos])
                return_node = int(net.load_return_node_pos[pos])
                if meas_type == "FLOW":
                    values[row] = net.load_flow_set[pos]
                elif meas_type == "PRESSURE":
                    values[row] = pressure[supply_node]
                elif meas_type == "PRESSURE_FROM":
                    values[row] = pressure[supply_node]
                elif meas_type == "PRESSURE_TO":
                    values[row] = pressure[return_node]
                elif meas_type == "T_SUPPLY" and supply is not None:
                    values[row] = supply[supply_node]
                elif meas_type == "T_RETURN" and return_temperature is not None:
                    values[row] = return_temperature[return_node]
                elif meas_type == "HEAT" and supply is not None:
                    if self._is_heat_load_pure_leaf_return(net, pos):
                        values[row] = (
                            net.load_flow_set[pos]
                            * net.medium.heat_capacity
                            * (supply[supply_node] - return_temperature[return_node])
                        )
                    else:
                        values[row] = net.load_heat_power[pos]
                elif meas_type == "ENTHALPY" and enthalpy is not None:
                    values[row] = enthalpy[supply_node]
                elif meas_type == "TEMPERATURE" and steam_temperature is not None:
                    values[row] = steam_temperature[supply_node]
                elif meas_type == "HEAT" and enthalpy is not None:
                    values[row] = (
                        net.load_flow_set[pos]
                        * (enthalpy[supply_node] - net.load_condensate_enthalpy[pos])
                        / 3.6
                    )
                else:
                    values[row] = np.nan
            elif device_type == "HeatExchanger" and exchanger_values is not None:
                primary_supply = int(net.exchanger_primary_supply[pos])
                primary_return = int(net.exchanger_primary_return[pos])
                secondary_return = int(net.exchanger_secondary_return[pos])
                secondary_supply = int(net.exchanger_secondary_supply[pos])
                primary_heat, secondary_heat, primary_out, secondary_out = exchanger_values
                exchanger_measurements = {
                    "FLOW_FROM": net.exchanger_primary_flow[pos],
                    "FLOW_TO": net.exchanger_secondary_flow[pos],
                    "PRESSURE_FROM": pressure[primary_supply],
                    "PRESSURE_TO": pressure[secondary_return],
                    "TS_FROM": supply[primary_supply],
                    "TR_FROM": primary_out[pos],
                    "TR_TO": return_temperature[secondary_return],
                    "TS_TO": secondary_out[pos],
                    "HEAT": primary_heat[pos],
                }
                values[row] = exchanger_measurements.get(meas_type, np.nan)
            else:
                values[row] = np.nan
        return values

    def _steam_temperature(self, enthalpy) -> np.ndarray:
        net = self.network
        cp = max(float(net.medium.heat_capacity), 1e-12)
        return (
            float(net.medium.reference_temperature)
            + (np.asarray(enthalpy, dtype=np.float64) - float(net.medium.reference_enthalpy)) / cp
        )

    def _build_thermal_balance_plan(
        self,
        tbal_rows: np.ndarray,
        tbal_nodes: np.ndarray,
        tbal_modes: np.ndarray,
    ) -> Optional[Dict[str, np.ndarray]]:
        """预编译节点归一化迎风热混合/比焓守恒流形的 O(N+E) 半边索引表。"""
        rows_k = np.asarray(tbal_rows, dtype=np.int32)
        nodes_k = np.asarray(tbal_nodes, dtype=np.int64)
        modes_k = np.asarray(tbal_modes, dtype=np.int8)
        K = int(rows_k.size)
        if K == 0:
            return None
        net = self.network
        n_nodes = len(net.nodes)
        n_edges = len(net.edges)
        ei = np.asarray(net.edge_i, dtype=np.int64)
        ej = np.asarray(net.edge_j, dtype=np.int64)
        ok_e = (ei >= 0) & (ei < n_nodes) & (ej >= 0) & (ej < n_nodes) & (ei != ej)
        e_idx = np.flatnonzero(ok_e)
        if e_idx.size == 0:
            return None
        u_both = np.concatenate((ei[e_idx], ej[e_idx]))
        v_both = np.concatenate((ej[e_idx], ei[e_idx]))
        edge_both = np.concatenate((e_idx, e_idx))
        is_j_both = np.concatenate((np.zeros(e_idx.size, dtype=bool), np.ones(e_idx.size, dtype=bool)))
        order_u = np.argsort(u_both, kind="stable")
        u_sorted = u_both[order_u]
        v_sorted = v_both[order_u]
        edge_sorted = edge_both[order_u]
        is_j_sorted = is_j_both[order_u]
        node_counts = np.bincount(u_sorted, minlength=n_nodes)
        node_ptr = np.zeros(n_nodes + 1, dtype=np.int64)
        np.cumsum(node_counts, out=node_ptr[1:])

        deg_k = node_counts[nodes_k]
        valid_k = deg_k > 0
        if not np.all(valid_k):
            rows_k = rows_k[valid_k]
            nodes_k = nodes_k[valid_k]
            modes_k = modes_k[valid_k]
            deg_k = deg_k[valid_k]
            K = int(rows_k.size)
            if K == 0:
                return None

        tot_he = int(deg_k.sum())
        he_k = np.repeat(np.arange(K, dtype=np.int32), deg_k)
        starts_k = node_ptr[nodes_k]
        he_off = (
            np.arange(tot_he, dtype=np.int64)
            - np.repeat(np.cumsum(deg_k) - deg_k, deg_k)
            + np.repeat(starts_k, deg_k)
        )
        he_edge = edge_sorted[he_off]
        he_other_node = v_sorted[he_off]
        he_is_j = is_j_sorted[he_off]
        he_mode = modes_k[he_k]
        he_row = rows_k[he_k]

        self_col = np.empty(K, dtype=np.int32)
        he_other_col = np.empty(tot_he, dtype=np.int32)
        if net.thermal:
            sup_map = np.asarray(net.supply_temperature_state_by_node, dtype=np.int32)
            ret_map = np.asarray(net.return_temperature_state_by_node, dtype=np.int32)
            m0_k = modes_k == 0
            m1_k = modes_k == 1
            if np.any(m0_k):
                self_col[m0_k] = self.base_temperature + sup_map[nodes_k[m0_k]]
            if np.any(m1_k):
                self_col[m1_k] = self.base_temperature + ret_map[nodes_k[m1_k]]
            m0_he = he_mode == 0
            m1_he = he_mode == 1
            if np.any(m0_he):
                he_other_col[m0_he] = self.base_temperature + sup_map[he_other_node[m0_he]]
            if np.any(m1_he):
                he_other_col[m1_he] = self.base_temperature + ret_map[he_other_node[m1_he]]
        if net.steam:
            m2_k = modes_k == 2
            if np.any(m2_k):
                self_col[m2_k] = (self.base_enthalpy + nodes_k[m2_k]).astype(np.int32)
            m2_he = he_mode == 2
            if np.any(m2_he):
                he_other_col[m2_he] = (self.base_enthalpy + he_other_node[m2_he]).astype(np.int32)

        # 供水/蒸汽顺管道流向(末端为正流入)，回水逆管道流向(首端为正流入)
        is_in_pos = np.where(he_mode == 1, ~he_is_j, he_is_j)
        he_inflow_sign = np.where(is_in_pos, 1.0, -1.0)

        amb_t = float(net.medium.ambient_temperature) if net.thermal else 0.0
        amb_h = float(net.medium.ambient_enthalpy) if net.steam else 0.0
        amb_k = np.where(modes_k == 2, amb_h, amb_t)
        he_amb = amb_k[he_k]
        he_loss = np.asarray(net.edge_heat_loss, dtype=np.float64)[he_edge]

        passive_idx_by_edge = np.full(n_edges, -1, dtype=np.int64)
        if net.passive_edge_pos.size:
            passive_idx_by_edge[net.passive_edge_pos] = np.arange(net.passive_edge_pos.size, dtype=np.int64)

        # 按网络特征流量自适应计算迎风热混合零流平滑过渡带宽：
        # 物理真值处 (u_self == u_arr) 分子严格为 0，分母 W_up + eps_gate 不引入任何真值偏差；
        # 全规模热网统一按特征流量尺度平滑过渡带，将跨零 Lipschitz 梯度悬崖降低 2~3 个数量级
        base_eps_q = float(FluidStateEstimator.TBAL_EPS_Q)
        base_eps_gate = float(FluidStateEstimator.TBAL_EPS_GATE)
        if net.thermal:
            f_typ_tb = float(self._pipe_law_restore_threshold()) / max(float(self.PIPE_LAW_RESTORE_RATIO), 1.0e-12)
            adapt_eps = min(1.0e-4, max(1.0e-5, 0.05 * f_typ_tb))
            eps_q_plan = max(base_eps_q, adapt_eps)
            eps_gate_plan = max(base_eps_gate, adapt_eps)
        else:
            eps_q_plan = base_eps_q
            eps_gate_plan = base_eps_gate

        # 标记每条热平衡行对应的节点是否为非物理注入端（供水非源/换热/储热，回水非负荷/换热/储热，蒸汽非源/储热）：
        # 对非注入节点在压差噪声引起的零迎风虚假外流滞止态（W_up->0, W_out>0）启用光滑 C^1 流出零梯度闭合，
        # 彻底杜绝下游高权混合方程将盲区非注入节点作为反杠杆垃圾桶外推至 0°C / -40°C。
        sup_inj = np.zeros(n_nodes, dtype=bool)
        ret_inj = np.zeros(n_nodes, dtype=bool)
        stm_inj = np.zeros(n_nodes, dtype=bool)
        src_np = np.asarray(getattr(net, "source_node_pos", ()), dtype=np.int64).ravel()
        src_np = src_np[(src_np >= 0) & (src_np < n_nodes)]
        if src_np.size:
            sup_inj[src_np] = True
            stm_inj[src_np] = True
        src_ret_np = np.asarray(getattr(net, "source_return_node_pos", ()), dtype=np.int64).ravel()
        src_ret_np = src_ret_np[(src_ret_np >= 0) & (src_ret_np < n_nodes)]
        if src_ret_np.size:
            ret_inj[src_ret_np] = True
        ld_sup_np = np.asarray(getattr(net, "load_supply_node_pos", ()), dtype=np.int64).ravel()
        ld_ret_np = np.asarray(getattr(net, "load_return_node_pos", ()), dtype=np.int64).ravel()
        ld_ret_np = ld_ret_np[(ld_ret_np >= 0) & (ld_ret_np < n_nodes)]
        if ld_ret_np.size:
            ret_inj[ld_ret_np] = True
        elif ld_sup_np.size:
            ld_ok = ld_sup_np[(ld_sup_np >= 0) & (ld_sup_np < n_nodes)]
            if ld_ok.size:
                ret_inj[ld_ok] = True
        for ex_attr in (
            "exchanger_i",
            "exchanger_j",
            "exchanger_primary_supply",
            "exchanger_primary_return",
            "exchanger_secondary_supply",
            "exchanger_secondary_return",
        ):
            ex_arr = np.asarray(getattr(net, ex_attr, ()), dtype=np.int64).ravel()
            ex_arr = ex_arr[(ex_arr >= 0) & (ex_arr < n_nodes)]
            if ex_arr.size:
                sup_inj[ex_arr] = True
                ret_inj[ex_arr] = True
                stm_inj[ex_arr] = True
        # 仅对热网供/回水温度通道（mode 0/1）启用非注入节点零迎风滞止流出闭合；
        # 蒸汽比焓通道（mode 2）H_BALANCE 权重（0.01）与高精度比焓传感器（800）悬殊 80,000 倍，
        # 且蒸汽比焓已受给水比焓硬下界保护，保持单侧迎风失活门控可避免制造 1-h_ii~1e-5 伪高杠杆误杀。
        row_non_injector = np.where(
            modes_k == 0,
            ~sup_inj[nodes_k],
            np.where(modes_k == 1, ~ret_inj[nodes_k], False),
        )

        return {
            "rows": rows_k,
            "self_col": self_col,
            "deg": deg_k.astype(np.float64),
            "he_k": he_k,
            "he_row": he_row,
            "he_edge": he_edge,
            "he_other_col": he_other_col,
            "he_inflow_sign": he_inflow_sign,
            "he_amb": he_amb,
            "he_loss": he_loss,
            "he_passive_idx": passive_idx_by_edge[he_edge],
            "he_ei": ei[he_edge].astype(np.int32),
            "he_ej": ej[he_edge].astype(np.int32),
            "he_reg_col": self.regulated_state_by_edge[he_edge].astype(np.int32),
            "eps_q": float(eps_q_plan),
            "eps_gate": float(eps_gate_plan),
            "row_non_injector": row_non_injector,
        }

    @staticmethod
    def _thermal_balance_linear_terms(
        flow: np.ndarray,
        tbal_plan: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """计算热平衡流形关于节点温度/比焓状态的精确线性系数（供 3 处热力解耦投影与 IRLS 共享）。

        返回 ``(self_coeff[K], other_coeff[tot_he], amb_rhs[K], active_weight[K], he_active_mask[tot_he])``，
        满足精确恒等式：
            ``f_k(u) = self_coeff[k] * u_k + sum_{h in k} other_coeff[h] * u_{other,h} - amb_rhs[k]``。
        """
        K = int(tbal_plan["rows"].size)
        he_k = tbal_plan["he_k"]
        eps_q = float(tbal_plan.get("eps_q", FluidStateEstimator.TBAL_EPS_Q))
        eps_gate = float(tbal_plan.get("eps_gate", FluidStateEstimator.TBAL_EPS_GATE))
        m_reg = float(FluidStateEstimator.TBAL_M_REG)
        q_in = flow[tbal_plan["he_edge"]] * tbal_plan["he_inflow_sign"]
        t_q = np.clip(q_in / eps_q, 0.0, 1.0)
        w_up = np.where(
            q_in <= 0.0,
            0.0,
            np.where(q_in >= eps_q, q_in, q_in * (t_q * t_q) * (3.0 - 2.0 * t_q)),
        )
        W_up = np.bincount(he_k, weights=w_up, minlength=K)
        W_node = W_up + eps_gate
        safe_W_node = np.where(W_node > 0.0, W_node, 1.0)

        q_pos = np.maximum(q_in, 0.0)
        r_m = q_pos / m_reg
        m_tilde = np.where(q_pos >= m_reg, q_pos, 0.5 * m_reg * (1.0 + r_m * r_m))
        em1 = np.expm1(-tbal_plan["he_loss"] / m_tilde)
        alpha_he = 1.0 + em1
        amb_num = np.bincount(
            he_k,
            weights=np.where(w_up > 0.0, w_up * (-em1) * tbal_plan["he_amb"], 0.0),
            minlength=K,
        )
        self_coeff = np.where(W_node > 0.0, W_up / safe_W_node, 0.0)
        W_sub = W_node[he_k]
        safe_W_sub = np.where(W_sub > 0.0, W_sub, 1.0)
        other_coeff = np.where((w_up > 0.0) & (W_sub > 0.0), -(w_up * alpha_he) / safe_W_sub, 0.0)
        amb_rhs = np.where(W_node > 0.0, amb_num / safe_W_node, 0.0)
        active_w = W_up.copy()
        he_active = w_up > 0.0

        row_non_inj = tbal_plan.get("row_non_injector")
        if row_non_inj is not None and bool(row_non_inj.any()):
            q_out = -q_in
            t_qo = np.clip(q_out / eps_q, 0.0, 1.0)
            w_out = np.where(
                q_out <= 0.0,
                0.0,
                np.where(q_out >= eps_q, q_out, q_out * (t_qo * t_qo) * (3.0 - 2.0 * t_qo)),
            )
            W_out = np.bincount(he_k, weights=w_out, minlength=K)
            D_out = W_out + eps_gate
            safe_D_out = np.where(D_out > 0.0, D_out, 1.0)
            gamma = np.where(row_non_inj & (W_node > 0.0), eps_gate / safe_W_node, 0.0)
            self_coeff = self_coeff + gamma * np.where(D_out > 0.0, W_out / safe_D_out, 0.0)
            gamma_he = gamma[he_k]
            D_sub = D_out[he_k]
            safe_D_sub = np.where(D_sub > 0.0, D_sub, 1.0)
            out_ok = (gamma_he > 0.0) & (w_out > 0.0) & (D_sub > 0.0)
            if bool(out_ok.any()):
                other_coeff = np.where(out_ok, other_coeff - gamma_he * (w_out / safe_D_sub), other_coeff)
                he_active = he_active | out_ok
            active_w = np.maximum(active_w, np.where(row_non_inj, gamma * W_out, 0.0))

        return self_coeff, other_coeff, amb_rhs, active_w, he_active

    @staticmethod
    def _eval_thermal_balance_plan(
        x: np.ndarray,
        flow: np.ndarray,
        tbal_plan: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """单侧 C^1 保正迎风 + 零流平滑失活门控 + 非注入节点零迎风流出零梯度闭合残差函数。"""
        K = int(tbal_plan["rows"].size)
        he_k = tbal_plan["he_k"]
        eps_q = float(tbal_plan.get("eps_q", FluidStateEstimator.TBAL_EPS_Q))
        eps_gate = float(tbal_plan.get("eps_gate", FluidStateEstimator.TBAL_EPS_GATE))
        m_reg = float(FluidStateEstimator.TBAL_M_REG)
        row_non_inj = tbal_plan.get("row_non_injector")
        use_stagnant = row_non_inj is not None and bool(row_non_inj.any())

        if NATIVE_IS_AVAILABLE is not None and NATIVE_IS_AVAILABLE():
            # 优先使用含非注入滞止闭合项的一体化单遍 C++17 内核（零 wrapper C 函数指针直调）
            global _C_FLUID_CLASSIC_PASSIVE_FN, _C_FLUID_UPWIND_MIX_FULL_FN, _C_FLUID_DIRECT_INIT_DONE
            if not _C_FLUID_DIRECT_INIT_DONE:
                _C_FLUID_CLASSIC_PASSIVE_FN = (
                    NATIVE_GET_FLUID_CLASSIC_PASSIVE_FN() if NATIVE_GET_FLUID_CLASSIC_PASSIVE_FN is not None else None
                )
                _C_FLUID_UPWIND_MIX_FULL_FN = (
                    NATIVE_GET_FLUID_UPWIND_MIX_FULL_FN() if NATIVE_GET_FLUID_UPWIND_MIX_FULL_FN is not None else None
                )
                _C_FLUID_DIRECT_INIT_DONE = True
            c_upw_fn = _C_FLUID_UPWIND_MIX_FULL_FN
            if c_upw_fn is not None:
                c_pack = tbal_plan.get("_c_upw_pack")
                if c_pack is None:
                    c_pack = (
                        np.ascontiguousarray(he_k, dtype=np.int32),
                        np.ascontiguousarray(tbal_plan["he_edge"], dtype=np.int32),
                        np.ascontiguousarray(tbal_plan["he_inflow_sign"], dtype=np.float64),
                        np.ascontiguousarray(tbal_plan["self_col"], dtype=np.int32),
                        np.ascontiguousarray(tbal_plan["he_other_col"], dtype=np.int32),
                        np.ascontiguousarray(tbal_plan["he_loss"], dtype=np.float64),
                        np.ascontiguousarray(tbal_plan["he_amb"], dtype=np.float64),
                        (np.ascontiguousarray(row_non_inj, dtype=np.bool_) if use_stagnant else None),
                    )
                    tbal_plan["_c_upw_pack"] = c_pack
                if x.dtype == np.float64 and x.flags.c_contiguous and flow.dtype == np.float64 and flow.flags.c_contiguous:
                    out_upw = np.empty(K, dtype=np.float64)
                    if c_upw_fn(
                        x, flow, c_pack[0], c_pack[1], c_pack[2], c_pack[3], c_pack[4], c_pack[5], c_pack[6],
                        c_pack[7], out_upw, eps_q, eps_gate, m_reg,
                    ):
                        return out_upw
            if NATIVE_EVAL_FLUID_UPWIND_MIX_FULL is not None:
                nat_full = NATIVE_EVAL_FLUID_UPWIND_MIX_FULL(
                    x,
                    flow,
                    he_k,
                    tbal_plan["he_edge"],
                    tbal_plan["he_inflow_sign"],
                    tbal_plan["self_col"],
                    tbal_plan["he_other_col"],
                    tbal_plan["he_loss"],
                    tbal_plan["he_amb"],
                    row_non_inj if use_stagnant else None,
                    eps_q,
                    eps_gate,
                    m_reg,
                )
                if nat_full is not None:
                    return nat_full
            if NATIVE_EVAL_FLUID_UPWIND_MIX is not None and not use_stagnant:
                nat_tbal = NATIVE_EVAL_FLUID_UPWIND_MIX(
                    x,
                    flow,
                    he_k,
                    tbal_plan["he_edge"],
                    tbal_plan["he_inflow_sign"],
                    tbal_plan["self_col"],
                    tbal_plan["he_other_col"],
                    tbal_plan["he_loss"],
                    tbal_plan["he_amb"],
                    eps_q,
                    eps_gate,
                    m_reg,
                )
                if nat_tbal is not None:
                    return nat_tbal

        base_res: Optional[np.ndarray] = None

        q_in = flow[tbal_plan["he_edge"]] * tbal_plan["he_inflow_sign"]
        t_q = np.clip(q_in / eps_q, 0.0, 1.0)
        w_up = np.where(
            q_in <= 0.0,
            0.0,
            np.where(
                q_in >= eps_q,
                q_in,
                q_in * (t_q * t_q) * (3.0 - 2.0 * t_q),
            ),
        )
        # 零流平滑失活门控：分子严格仅对真实迎风流入权重 w_up 求和，分母为 W_up + eps_gate。
        W_up = np.bincount(he_k, weights=w_up, minlength=K)
        W_node = W_up + eps_gate
        u_self_he = x[tbal_plan["self_col"]][he_k]
        u_other = x[tbal_plan["he_other_col"]]

        if base_res is None:
            q_pos = np.maximum(q_in, 0.0)
            r_m = q_pos / m_reg
            m_tilde = np.where(
                q_pos >= m_reg,
                q_pos,
                0.5 * m_reg * (1.0 + r_m * r_m),
            )
            em1 = np.expm1(-tbal_plan["he_loss"] / m_tilde)
            # 差值无相消恒等式：u_i - u_arr_l == (u_i - u_l) - expm1(-loss / m_tilde) * (u_l - u_amb)
            delta_he = (u_self_he - u_other) - em1 * (u_other - tbal_plan["he_amb"])
            contrib_he = np.where(w_up > 0.0, w_up * delta_he, 0.0)
            num_diff = np.bincount(he_k, weights=contrib_he, minlength=K)
            # 与 C++ 原生核 py_eval_fluid_upwind_mix 严格对齐：保留 NaN 传播而不静默吞噬为 0.0
            base_res = np.where(
                np.isnan(W_node) | np.isnan(num_diff),
                np.nan,
                np.where(W_node > 0.0, num_diff / np.where(W_node > 0.0, W_node, 1.0), 0.0),
            )

        if not use_stagnant:
            return base_res

        # 非注入节点零迎风虚假外流滞止态光滑 C^1 闭合项：gamma * g
        q_out = -q_in
        t_qo = np.clip(q_out / eps_q, 0.0, 1.0)
        w_out = np.where(
            q_out <= 0.0,
            0.0,
            np.where(q_out >= eps_q, q_out, q_out * (t_qo * t_qo) * (3.0 - 2.0 * t_qo)),
        )
        W_out = np.bincount(he_k, weights=w_out, minlength=K)
        D_out = W_out + eps_gate
        num_out = np.bincount(he_k, weights=np.where(w_out > 0.0, w_out * (u_self_he - u_other), 0.0), minlength=K)
        safe_W_node = np.where(W_node > 0.0, W_node, 1.0)
        safe_D_out = np.where(D_out > 0.0, D_out, 1.0)
        gamma = np.where(row_non_inj & (W_node > 0.0), eps_gate / safe_W_node, 0.0)
        g_out = np.where(
            np.isnan(D_out) | np.isnan(num_out),
            np.nan,
            np.where(D_out > 0.0, num_out / safe_D_out, 0.0),
        )
        return np.where(row_non_inj, base_res + gamma * g_out, base_res)

    @staticmethod
    def _jac_thermal_balance_plan(
        x: np.ndarray,
        flow: np.ndarray,
        passive_deriv: Optional[np.ndarray],
        tbal_plan: Dict[str, np.ndarray],
        passive_col_base: Optional[int] = None,
        passive_q_deriv: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """单侧 C^1 保正迎风 + 零流平滑失活门控 + 非注入滞止闭合热混合流形的精确稀疏解析雅可比。"""
        rows_k = tbal_plan["rows"]
        K = int(rows_k.size)
        he_k = tbal_plan["he_k"]
        he_row = tbal_plan["he_row"]
        eps_q = float(tbal_plan.get("eps_q", FluidStateEstimator.TBAL_EPS_Q))
        eps_gate = float(tbal_plan.get("eps_gate", FluidStateEstimator.TBAL_EPS_GATE))
        m_reg = float(FluidStateEstimator.TBAL_M_REG)
        row_non_inj = tbal_plan.get("row_non_injector")
        # 缓存静态拓扑索引切片，避免每步重复生成布尔掩码与花式索引数组
        topo_cache = tbal_plan.get("_jac_topo_cache")
        if topo_cache is None:
            p_idx = tbal_plan["he_passive_idx"]
            pm_idx = np.flatnonzero(p_idx >= 0)
            p_pos = p_idx[pm_idx] if pm_idx.size else np.empty(0, dtype=np.int64)
            r_p = he_row[pm_idx] if pm_idx.size else np.empty(0, dtype=he_row.dtype)
            ei_p = tbal_plan["he_ei"][pm_idx] if pm_idx.size else np.empty(0, dtype=np.int32)
            ej_p = tbal_plan["he_ej"][pm_idx] if pm_idx.size else np.empty(0, dtype=np.int32)
            reg_c = tbal_plan["he_reg_col"]
            rm_idx = np.flatnonzero(reg_c >= 0)
            r_r = he_row[rm_idx] if rm_idx.size else np.empty(0, dtype=he_row.dtype)
            reg_c_r = reg_c[rm_idx] if rm_idx.size else np.empty(0, dtype=reg_c.dtype)
            has_stagnant = row_non_inj is not None and bool(row_non_inj.any())
            topo_cache = (pm_idx, p_pos, r_p, ei_p, ej_p, rm_idx, r_r, reg_c_r, has_stagnant, {})
            tbal_plan["_jac_topo_cache"] = topo_cache
        pm_idx, p_pos, r_p, ei_p, ej_p, rm_idx, r_r, reg_c_r, use_stagnant, qcol_cache = topo_cache

        nat_jac = None
        if NATIVE_IS_AVAILABLE is not None and NATIVE_IS_AVAILABLE() and NATIVE_JAC_FLUID_UPWIND_MIX is not None:
            nat_jac = NATIVE_JAC_FLUID_UPWIND_MIX(
                x,
                flow,
                he_k,
                tbal_plan["he_edge"],
                tbal_plan["he_inflow_sign"],
                tbal_plan["self_col"],
                tbal_plan["he_other_col"],
                tbal_plan["he_loss"],
                tbal_plan["he_amb"],
                row_non_inj if use_stagnant else None,
                eps_q,
                eps_gate,
                m_reg,
            )
        if nat_jac is not None:
            df_du_self, df_du_other, df_dq = nat_jac
            r_parts: List[np.ndarray] = [rows_k, he_row]
            c_parts: List[np.ndarray] = [tbal_plan["self_col"], tbal_plan["he_other_col"]]
            d_parts: List[np.ndarray] = [df_du_self, df_du_other]
            if passive_deriv is not None and pm_idx.size:
                df_dq_p = df_dq[pm_idx]
                dv = df_dq_p * passive_deriv[p_pos]
                if passive_col_base is not None:
                    base_i = int(passive_col_base)
                    q_cols = qcol_cache.get(base_i)
                    if q_cols is None:
                        q_cols = (base_i + p_pos).astype(np.int32)
                        qcol_cache[base_i] = q_cols
                    q_dv = df_dq_p * (passive_q_deriv[p_pos] if passive_q_deriv is not None else 1.0)
                    r_parts.extend((r_p, r_p, r_p))
                    c_parts.extend((ei_p, ej_p, q_cols))
                    d_parts.extend((dv, -dv, q_dv))
                else:
                    r_parts.extend((r_p, r_p))
                    c_parts.extend((ei_p, ej_p))
                    d_parts.extend((dv, -dv))
            if rm_idx.size:
                r_parts.append(r_r)
                c_parts.append(reg_c_r)
                d_parts.append(df_dq[rm_idx])
            return r_parts, c_parts, d_parts

        q_in = flow[tbal_plan["he_edge"]] * tbal_plan["he_inflow_sign"]
        t_q = np.clip(q_in / eps_q, 0.0, 1.0)
        w_up = np.where(
            q_in <= 0.0,
            0.0,
            np.where(
                q_in >= eps_q,
                q_in,
                q_in * (t_q * t_q) * (3.0 - 2.0 * t_q),
            ),
        )
        dw_dqin = np.where(
            q_in <= 0.0,
            0.0,
            np.where(
                q_in >= eps_q,
                1.0,
                (t_q * t_q) * (9.0 - 8.0 * t_q),
            ),
        )
        W_up = np.bincount(he_k, weights=w_up, minlength=K)
        W_node = W_up + eps_gate
        u_self_he = x[tbal_plan["self_col"]][he_k]
        u_other = x[tbal_plan["he_other_col"]]
        q_pos = np.maximum(q_in, 0.0)
        r_m = q_pos / m_reg
        m_tilde = np.where(
            q_pos >= m_reg,
            q_pos,
            0.5 * m_reg * (1.0 + r_m * r_m),
        )
        dm_dqin = np.where(
            q_in <= 0.0,
            0.0,
            np.where(q_in >= m_reg, 1.0, q_in / m_reg),
        )
        em1 = np.expm1(-tbal_plan["he_loss"] / m_tilde)
        alpha = 1.0 + em1
        delta_he = (u_self_he - u_other) - em1 * (u_other - tbal_plan["he_amb"])
        contrib_he = np.where(w_up > 0.0, w_up * delta_he, 0.0)
        safe_W_node = np.where(W_node > 0.0, W_node, 1.0)
        f_node = np.where(W_node > 0.0, np.bincount(he_k, weights=contrib_he, minlength=K) / safe_W_node, 0.0)

        W_sub = W_node[he_k]
        safe_W_sub = np.where(W_sub > 0.0, W_sub, 1.0)
        df_du_self = np.where(W_node > 0.0, W_up / safe_W_node, 0.0)
        df_du_other = np.where((w_up > 0.0) & (W_sub > 0.0), -(w_up / safe_W_sub) * alpha, 0.0)

        row_non_inj = tbal_plan.get("row_non_injector")
        use_stagnant = row_non_inj is not None and bool(row_non_inj.any())
        f_total = f_node
        df_dq_out_term = np.zeros_like(q_in)
        if use_stagnant:
            q_out = -q_in
            t_qo = np.clip(q_out / eps_q, 0.0, 1.0)
            w_out = np.where(
                q_out <= 0.0,
                0.0,
                np.where(q_out >= eps_q, q_out, q_out * (t_qo * t_qo) * (3.0 - 2.0 * t_qo)),
            )
            dwout_dqout = np.where(
                q_out <= 0.0,
                0.0,
                np.where(q_out >= eps_q, 1.0, (t_qo * t_qo) * (9.0 - 8.0 * t_qo)),
            )
            W_out = np.bincount(he_k, weights=w_out, minlength=K)
            D_out = W_out + eps_gate
            safe_D_out = np.where(D_out > 0.0, D_out, 1.0)
            delta_out = u_self_he - u_other
            num_out = np.bincount(he_k, weights=np.where(w_out > 0.0, w_out * delta_out, 0.0), minlength=K)
            g_out = np.where(D_out > 0.0, num_out / safe_D_out, 0.0)
            gamma = np.where(row_non_inj & (W_node > 0.0), eps_gate / safe_W_node, 0.0)
            f_total = np.where(row_non_inj, f_node + gamma * g_out, f_node)
            df_du_self = df_du_self + gamma * np.where(D_out > 0.0, W_out / safe_D_out, 0.0)
            gamma_he = gamma[he_k]
            D_sub = D_out[he_k]
            safe_D_sub = np.where(D_sub > 0.0, D_sub, 1.0)
            out_ok = (gamma_he > 0.0) & (w_out > 0.0) & (D_sub > 0.0)
            df_du_other = np.where(out_ok, df_du_other - gamma_he * (w_out / safe_D_sub), df_du_other)
            df_dq_out_term = np.where(
                out_ok,
                -tbal_plan["he_inflow_sign"] * gamma_he * dwout_dqout * (delta_out - g_out[he_k]) / safe_D_sub,
                0.0,
            )

        r_parts: List[np.ndarray] = [rows_k, he_row]
        c_parts: List[np.ndarray] = [tbal_plan["self_col"], tbal_plan["he_other_col"]]
        d_parts: List[np.ndarray] = [df_du_self, df_du_other]

        w_du_dqin = np.where(
            w_up > 0.0,
            w_up
            * alpha
            * tbal_plan["he_loss"]
            * (dm_dqin / (m_tilde * m_tilde))
            * (u_other - tbal_plan["he_amb"]),
            0.0,
        )
        df_dq = (
            np.where(
                (w_up > 0.0) & (W_sub > 0.0),
                tbal_plan["he_inflow_sign"]
                * (dw_dqin * (delta_he - f_total[he_k]) - w_du_dqin)
                / safe_W_sub,
                0.0,
            )
            + df_dq_out_term
        )
        # 按静态拓扑掩码固定输出水力偏导（不以动态阈值 1e-14 删元），彻底保住 _fluid_jac_csr_cache 与求解器符号模式
        if passive_deriv is not None:
            p_idx = tbal_plan["he_passive_idx"]
            pm = p_idx >= 0
            if pm.any():
                dv = df_dq[pm] * passive_deriv[p_idx[pm]]
                r_p = he_row[pm]
                if passive_col_base is not None:
                    # 自适应混合列式：π_i / π_j（经典本构支路）与 q（近零流量支路）三列固定超集
                    q_dv = df_dq[pm] * (passive_q_deriv[p_idx[pm]] if passive_q_deriv is not None else 1.0)
                    r_parts.extend((r_p, r_p, r_p))
                    c_parts.extend(
                        (tbal_plan["he_ei"][pm], tbal_plan["he_ej"][pm], (int(passive_col_base) + p_idx[pm]).astype(np.int32))
                    )
                    d_parts.extend((dv, -dv, q_dv))
                else:
                    r_parts.extend((r_p, r_p))
                    c_parts.extend((tbal_plan["he_ei"][pm], tbal_plan["he_ej"][pm]))
                    d_parts.extend((dv, -dv))
        reg_c = tbal_plan["he_reg_col"]
        rm = reg_c >= 0
        if rm.any():
            r_parts.append(he_row[rm])
            c_parts.append(reg_c[rm])
            d_parts.append(df_dq[rm])

        return r_parts, c_parts, d_parts

    def _heat_exchanger_state(self, x: np.ndarray):
        net = self.network
        temperature_state = x[self.base_temperature : self.base_enthalpy]
        supply = temperature_state[net.supply_temperature_state_by_node]
        return_temperature = temperature_state[net.return_temperature_state_by_node]
        count = int(net.exchanger_i.size)
        primary_heat = np.zeros(count, dtype=np.float64)
        secondary_heat = np.zeros(count, dtype=np.float64)
        primary_out = np.zeros(count, dtype=np.float64)
        secondary_out = np.zeros(count, dtype=np.float64)
        cp = max(float(net.medium.heat_capacity), 1e-12)
        for pos in range(count):
            primary_supply = int(net.exchanger_primary_supply[pos])
            secondary_return = int(net.exchanger_secondary_return[pos])
            primary_mass = float(net.exchanger_primary_flow[pos])
            secondary_mass = float(net.exchanger_secondary_flow[pos])
            if primary_mass <= 1e-9 or secondary_mass <= 1e-9:
                primary_return = int(net.exchanger_primary_return[pos])
                secondary_supply = int(net.exchanger_secondary_supply[pos])
                primary_out[pos] = return_temperature[primary_return]
                secondary_out[pos] = supply[secondary_supply]
                continue
            if str(net.exchanger_control_type[pos]) == "EFFECTIVENESS":
                primary_heat[pos] = (
                    net.exchanger_effectiveness[pos]
                    * min(primary_mass, secondary_mass)
                    * cp
                    * (supply[primary_supply] - return_temperature[secondary_return])
                )
            else:
                primary_heat[pos] = net.exchanger_heat_set[pos]
            secondary_heat[pos] = primary_heat[pos] * (1.0 - net.exchanger_heat_loss[pos])
            primary_out[pos] = (
                supply[primary_supply] - primary_heat[pos] / (primary_mass * cp)
            )
            secondary_out[pos] = (
                return_temperature[secondary_return]
                + secondary_heat[pos] / (secondary_mass * cp)
            )
        return primary_heat, secondary_heat, primary_out, secondary_out

    def _assemble_cached_csr_jacobian(
        self,
        n_rows: int,
        n_cols: int,
        row_parts: List[np.ndarray],
        col_parts: List[np.ndarray],
        data_parts: List[np.ndarray],
    ) -> csr_matrix:
        """两段式自适应模式缓存 CSR 刷写：
        1) 首次遇到某 (rows, cols) 模式时直接走 C 级 coo_matrix(...).tocsr()（零 np.unique 排序惩罚），仅轻量登记候选模式；
        2) 当相邻迭代稀疏模式连续稳定一致时，基于既有 CSR (indptr, indices) 建一次槽位映射并切入 O(nnz) 原地 data 刷写。
        """
        if not row_parts:
            empty_ip = np.zeros(n_rows + 1, dtype=np.int32)
            empty_idx = np.empty(0, dtype=np.int32)
            empty_dat = np.empty(0, dtype=np.float64)
            empty_ip.flags.writeable = False
            empty_idx.flags.writeable = False
            return build_canonical_csr_fast(
                empty_dat,
                empty_idx,
                empty_ip,
                (n_rows, n_cols),
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        caches = self._fluid_jac_csr_caches if hasattr(self, "_fluid_jac_csr_caches") else None
        if caches is None:
            caches = {}
            self._fluid_jac_csr_caches = caches
        shape_key = (n_rows, n_cols)
        cache = caches.get(shape_key)
        n_parts_rp = len(row_parts)
        all_parts_ro = (n_parts_rp > 0) and all(
            (not rp.flags.writeable) and (not cp.flags.writeable) for rp, cp in zip(row_parts, col_parts)
        )
        parts_sig = tuple((id(rp), id(cp)) for rp, cp in zip(row_parts, col_parts)) if all_parts_ro else None
        if (
            cache is not None
            and parts_sig is not None
            and cache.get("parts_sig") == parts_sig
            and cache.get("slot") is not None
        ):
            d_all = data_parts[0] if len(data_parts) == 1 else np.concatenate(data_parts)
            slot = cache["slot"]
            nnz = cache["nnz"]
            if cache["has_dups"]:
                csr_data = np.bincount(slot, weights=d_all, minlength=nnz).astype(np.float64, copy=False)
            else:
                csr_data = np.empty(nnz, dtype=np.float64)
                csr_data[slot] = d_all
            return build_canonical_csr_fast(
                csr_data,
                cache["indices"],
                cache["indptr"],
                shape_key,
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        r_all = row_parts[0] if n_parts_rp == 1 else np.concatenate(row_parts)
        c_all = col_parts[0] if n_parts_rp == 1 else np.concatenate(col_parts)
        d_all = data_parts[0] if len(data_parts) == 1 else np.concatenate(data_parts)
        n_ent = int(r_all.size)
        if n_ent == 0:
            empty_ip = np.zeros(n_rows + 1, dtype=np.int32)
            empty_idx = np.empty(0, dtype=np.int32)
            empty_dat = np.empty(0, dtype=np.float64)
            empty_ip.flags.writeable = False
            empty_idx.flags.writeable = False
            return build_canonical_csr_fast(
                empty_dat,
                empty_idx,
                empty_ip,
                (n_rows, n_cols),
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        if (
            cache is not None
            and cache["shape"] == shape_key
            and cache["n_ent"] == n_ent
            and (
                (not r_all.flags.writeable and r_all is cache["r_ref"])
                or (
                    (r_all[0] == cache["r_ref"][0] and r_all[-1] == cache["r_ref"][-1])
                    and np.array_equal(r_all, cache["r_ref"])
                )
            )
            and (
                (not c_all.flags.writeable and c_all is cache["c_ref"])
                or (
                    (c_all[0] == cache["c_ref"][0] and c_all[-1] == cache["c_ref"][-1])
                    and np.array_equal(c_all, cache["c_ref"])
                )
            )
        ):
            if parts_sig is not None and cache.get("parts_sig") is None:
                cache["parts_sig"] = parts_sig
                cache["parts_keepalive"] = (tuple(row_parts), tuple(col_parts))
            slot = cache.get("slot")
            if slot is None:
                # 连续两次命中同一稀疏模式：借助已排序 CSR 结构一次性编译槽位映射（免 np.unique 全排序）
                indptr = cache["indptr"]
                indices = cache["indices"]
                nnz = int(indices.size)
                n_c64 = np.int64(n_cols)
                pat_rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
                pat_lin = pat_rows * n_c64 + indices.astype(np.int64, copy=False)
                lin = r_all.astype(np.int64, copy=False) * n_c64 + c_all.astype(np.int64, copy=False)
                slot = np.searchsorted(pat_lin, lin).astype(np.intp, copy=False)
                cache["slot"] = slot
                cache["nnz"] = nnz
                cache["has_dups"] = nnz < n_ent
            nnz = cache["nnz"]
            if cache["has_dups"]:
                csr_data = np.bincount(slot, weights=d_all, minlength=nnz).astype(np.float64, copy=False)
            else:
                csr_data = np.empty(nnz, dtype=np.float64)
                csr_data[slot] = d_all
            return build_canonical_csr_fast(
                csr_data,
                cache["indices"],
                cache["indptr"],
                shape_key,
                has_sorted_indices=True,
                has_canonical_format=True,
            )

        # 首次或流向翻转/模式变化时直接用 SciPy C++ 级 COO->CSR 构造（零排序退化惩罚）
        mat = coo_matrix(
            (d_all, (r_all, c_all)),
            shape=shape_key,
            dtype=np.float64,
        ).tocsr()
        mat.sort_indices()
        # 冻结缓存 CSR 索引数组，防止调用方原地修改损坏结构复用模板
        mat.indptr.setflags(write=False)
        mat.indices.setflags(write=False)
        if len(caches) >= 4 and shape_key not in caches:
            caches.pop(next(iter(caches)))
        caches[shape_key] = {
            "shape": shape_key,
            "n_ent": n_ent,
            "r_ref": r_all.copy(),
            "c_ref": c_all.copy(),
            "indptr": mat.indptr,
            "indices": mat.indices,
            "slot": None,
            "nnz": int(mat.nnz),
            "has_dups": int(mat.nnz) < n_ent,
        }
        return mat

    def jacobian_sparse(
        self,
        x: np.ndarray,
        measurements: Optional[Sequence[Measurement]] = None,
        *,
        _phys_state: Optional[Dict[str, Any]] = None,
        _compiled_plan: Optional[Dict[str, Any]] = None,
        _trusted_phys: bool = False,
    ) -> csr_matrix:
        active = self.active_measurements if measurements is None else measurements
        plan = _compiled_plan if _compiled_plan is not None else self._get_compiled_meas_plan(active)
        if plan.get("is_pure_const", False):
            return plan["const_zero_jac"]
        net = self.network
        has_fb_j = bool(plan["fallback_items"])
        need_fd_j = bool(plan["zi_rows"].size) or (has_fb_j and bool(plan["fallback_needs_flow_deriv"]))
        need_sd_j = has_fb_j and bool(plan["has_source_meas"])
        if (
            _phys_state is not None
            and self._pipe_law_secant_q is None
            and bool(_phys_state.get("has_deriv", False))
            and (
                _trusted_phys
                or (
                    _phys_state.get("x") is not None
                    and (
                        _phys_state["x"] is x
                        or (
                            _phys_state["x"].shape == x.shape
                            and (x.size == 0 or (_phys_state["x"][0] == x[0] and _phys_state["x"][-1] == x[-1]))
                            and np.array_equal(_phys_state["x"], x)
                        )
                    )
                )
            )
            and ((not need_fd_j) or _phys_state.get("flow_derivative") is not None)
            and ((not need_sd_j) or _phys_state.get("source_deriv_slices") is not None)
        ):
            phys_j = _phys_state
            if bool(self._mixed_active()) and phys_j.get("mixed_q_deriv") is not None:
                self._mixed_q_deriv = np.asarray(phys_j["mixed_q_deriv"], dtype=np.float64).copy()
        else:
            phys_j = self._get_cached_phys_state(
                x,
                need_derivative=True,
                need_flow_deriv=need_fd_j,
                need_source_deriv=need_sd_j,
            )
        potential = phys_j["potential"]
        flow = phys_j["flow"]
        passive_deriv = phys_j["passive_deriv"]
        p_rows = plan["p_rows"]
        reg_law_rows_chk = plan.get("reg_law_rows")
        need_p_deriv = bool(
            p_rows.size
            or plan.get("reg_law_needs_pressure", bool(reg_law_rows_chk is not None and reg_law_rows_chk.size))
            or plan.get("fallback_needs_pressure", has_fb_j)
        )
        if need_p_deriv:
            pressure_derivative = np.where(
                potential > 1e-12,
                (1.0 / net.potential_power) * np.maximum(potential, 1e-12) ** (
                    1.0 / net.potential_power - 1.0
                ),
                0.0,
            )
        else:
            pressure_derivative = None

        row_parts = []
        col_parts = []
        data_parts = []

        if p_rows.size:
            p_nodes = plan["p_nodes"]
            row_parts.append(p_rows)
            col_parts.append(p_nodes)
            data_parts.append(pressure_derivative[p_nodes])

        efp_rows = plan["edge_flow_passive_rows"]
        mixed_now = self._mixed_active()
        if efp_rows.size and passive_deriv is not None:
            dvals = passive_deriv[plan["edge_flow_passive_idx"]] * plan["edge_flow_passive_sign"]
            if mixed_now:
                q_d_e = np.asarray(self._mixed_q_deriv, dtype=np.float64)[plan["edge_flow_passive_idx"]] * plan["edge_flow_passive_sign"]
                nz_p = dvals != 0.0
                if nz_p.any():
                    r_p = efp_rows[nz_p]
                    dv_p = dvals[nz_p]
                    row_parts.extend((r_p, r_p))
                    col_parts.extend((plan["edge_flow_passive_i"][nz_p], plan["edge_flow_passive_j"][nz_p]))
                    data_parts.extend((dv_p, -dv_p))
                nz_q = q_d_e != 0.0
                if nz_q.any():
                    row_parts.append(efp_rows[nz_q])
                    col_parts.append((self.base_passive_flow + plan["edge_flow_passive_idx"][nz_q]).astype(np.int32))
                    data_parts.append(q_d_e[nz_q])
            else:
                row_parts.append(efp_rows)
                col_parts.append(plan["edge_flow_passive_i"])
                data_parts.append(dvals)
                row_parts.append(efp_rows)
                col_parts.append(plan["edge_flow_passive_j"])
                data_parts.append(-dvals)

        efr_rows = plan["edge_flow_reg_rows"]
        if efr_rows.size:
            row_parts.append(efr_rows)
            col_parts.append(plan["edge_flow_reg_col"])
            data_parts.append(plan["edge_flow_reg_sign"])

        lin_rows = plan["lin_rows"]
        if lin_rows.size:
            row_parts.append(lin_rows)
            col_parts.append(plan["lin_cols"])
            data_parts.append(plan["lin_scale"])
        lin2_rows = plan.get("lin2_rows")
        if lin2_rows is not None and lin2_rows.size:
            s1_l2 = plan["lin2_s1"]
            s2_l2 = plan["lin2_s2"]
            nz1 = s1_l2 != 0.0
            if nz1.any():
                row_parts.append(lin2_rows[nz1])
                col_parts.append(plan["lin2_c1"][nz1])
                data_parts.append(s1_l2[nz1])
            nz2 = s2_l2 != 0.0
            if nz2.any():
                row_parts.append(lin2_rows[nz2])
                col_parts.append(plan["lin2_c2"][nz2])
                data_parts.append(s2_l2[nz2])

        adv_rows = plan["adv_rows"]
        if adv_rows.size:
            f_val = flow[plan["adv_pos"]]
            is_pos = np.where(plan["adv_flow_sign"] >= 0.0, f_val >= 0.0, f_val < 0.0)
            up_col = np.where(is_pos, plan["adv_state_i"], plan["adv_state_j"]).astype(np.int32, copy=False)
            is_up_end = plan["adv_is_from"] == is_pos
            abs_f = np.abs(f_val)
            m_adv_floor = 1.0e-3
            mass = np.maximum(abs_f, m_adv_floor)
            loss = plan["adv_loss"]
            exp_full = np.exp(-loss / mass)
            exp_floor = np.exp(-loss / m_adv_floor)
            t_blend = np.clip((abs_f - 1.0e-9) / (m_adv_floor - 1.0e-9), 0.0, 1.0)
            s_blend = t_blend * t_blend * (3.0 - 2.0 * t_blend)
            factor = np.where(abs_f >= m_adv_floor, exp_full, 1.0 + (exp_floor - 1.0) * s_blend)
            out_scale = plan["adv_out_scale"]
            row_parts.append(adv_rows)
            col_parts.append(up_col)
            data_parts.append(out_scale * np.where(is_up_end, 1.0, factor))

            # 下游端且存在热损时向量化写入对流量的精确 C^1 链式偏导（覆盖 |f| > m_adv_floor 及 (1e-9, m_adv_floor) 平滑过渡区）
            dn_mask = (~is_up_end) & (loss > 0.0) & (abs_f > 1.0e-9)
            if dn_mask.any():
                dn_idx = np.flatnonzero(dn_mask)
                f_dn = f_val[dn_idx]
                abs_dn = abs_f[dn_idx]
                mass_dn = mass[dn_idx]
                sign_dn = np.where(f_dn == 0.0, 1.0, np.sign(f_dn))
                u_up_dn = x[up_col[dn_idx]]
                df_dabs_hi = factor[dn_idx] * loss[dn_idx] / (mass_dn * mass_dn)
                td_dn = t_blend[dn_idx]
                df_dabs_lo = (exp_floor[dn_idx] - 1.0) * (6.0 * td_dn * (1.0 - td_dn)) / (m_adv_floor - 1.0e-9)
                df_dabs = np.where(abs_dn >= m_adv_floor, df_dabs_hi, df_dabs_lo)
                flow_scale = (
                    (u_up_dn - plan["adv_amb"][dn_idx])
                    * df_dabs
                    * sign_dn
                    * out_scale[dn_idx]
                )
                p_idx_dn = plan["adv_passive_idx"][dn_idx]
                if passive_deriv is not None:
                    pm = p_idx_dn >= 0
                    if pm.any():
                        pi_sel = dn_idx[pm]
                        r_p = adv_rows[pi_sel]
                        dv_p = flow_scale[pm] * passive_deriv[p_idx_dn[pm]]
                        if mixed_now:
                            dv_q = flow_scale[pm] * np.asarray(self._mixed_q_deriv, dtype=np.float64)[p_idx_dn[pm]]
                            nz_p = dv_p != 0.0
                            if nz_p.any():
                                r_pn = r_p[nz_p]
                                dv_pn = dv_p[nz_p]
                                row_parts.extend((r_pn, r_pn))
                                col_parts.extend((plan["adv_i"][pi_sel[nz_p]], plan["adv_j"][pi_sel[nz_p]]))
                                data_parts.extend((dv_pn, -dv_pn))
                            nz_q = dv_q != 0.0
                            if nz_q.any():
                                row_parts.append(r_p[nz_q])
                                col_parts.append((self.base_passive_flow + p_idx_dn[pm][nz_q]).astype(np.int32))
                                data_parts.append(dv_q[nz_q])
                        else:
                            row_parts.append(r_p)
                            col_parts.append(plan["adv_i"][pi_sel])
                            data_parts.append(dv_p)
                            row_parts.append(r_p)
                            col_parts.append(plan["adv_j"][pi_sel])
                            data_parts.append(-dv_p)
                reg_dn = plan["adv_reg_col"][dn_idx]
                rm = reg_dn >= 0
                if rm.any():
                    row_parts.append(adv_rows[dn_idx[rm]])
                    col_parts.append(reg_dn[rm])
                    data_parts.append(flow_scale[rm])

        zi_rows = plan["zi_rows"]
        flow_derivative = phys_j["flow_derivative"]
        if zi_rows.size:
            if flow_derivative is None:
                flow_derivative = self._build_flow_derivative_csr(passive_deriv)
            zi_jac = self._spgemm_static_left_csr("zi_inc", plan["zi_incidence"], flow_derivative)
            if zi_jac.nnz > 0:
                if getattr(zi_jac, "format", None) == "csr":
                    zi_r_local = np.repeat(zi_rows, np.diff(zi_jac.indptr))
                    row_parts.append(zi_r_local.astype(np.int32, copy=False))
                    col_parts.append(zi_jac.indices.astype(np.int32, copy=False))
                    data_parts.append(np.asarray(zi_jac.data, dtype=np.float64))
                else:
                    zi_coo = zi_jac.tocoo()
                    row_parts.append(zi_rows[zi_coo.row].astype(np.int32, copy=False))
                    col_parts.append(zi_coo.col.astype(np.int32, copy=False))
                    data_parts.append(np.asarray(zi_coo.data, dtype=np.float64))

        tbal_plan = plan.get("tbal_plan")
        if tbal_plan is not None:
            tb_r, tb_c, tb_d = self._jac_thermal_balance_plan(
                x,
                flow,
                passive_deriv,
                tbal_plan,
                passive_col_base=(int(self.base_passive_flow) if mixed_now else None),
                passive_q_deriv=(np.asarray(self._mixed_q_deriv, dtype=np.float64) if mixed_now else None),
            )
            row_parts.extend(tb_r)
            col_parts.extend(tb_c)
            data_parts.extend(tb_d)
        law_rows = plan.get("law_rows")
        if law_rows is not None and law_rows.size and mixed_now:
            lr, lc, ld = self._pipe_law_jacobian_parts(x, law_rows, plan["law_pidx"])
            row_parts.extend(lr)
            col_parts.extend(lc)
            data_parts.extend(ld)
        reg_law_rows = plan.get("reg_law_rows")
        if reg_law_rows is not None and reg_law_rows.size:
            rl_i = plan["reg_law_i"]
            rl_j = plan["reg_law_j"]
            is_r_rl = plan["reg_law_is_ratio"]
            u_sc = float(plan["reg_law_u_scale"])
            p_sc = float(plan["reg_law_p_scale"])
            if plan.get("reg_law_needs_pressure", True):
                rl_ci = np.where(is_r_rl, -plan["reg_law_ratio_pow"] * u_sc, -pressure_derivative[rl_i] * p_sc)
                rl_cj = np.where(is_r_rl, u_sc, pressure_derivative[rl_j] * p_sc)
            else:
                rl_ci = -plan["reg_law_ratio_pow"] * u_sc
                rl_cj = np.full(rl_i.size, u_sc, dtype=np.float64)
            row_parts.extend((reg_law_rows, reg_law_rows))
            col_parts.extend((rl_i, rl_j))
            data_parts.extend((rl_ci, rl_cj))

        fallback_items = plan["fallback_items"]
        if not fallback_items:
            return self._assemble_cached_csr_jacobian(
                len(active), self.state_count, row_parts, col_parts, data_parts
            )

        if flow_derivative is None and plan["fallback_needs_flow_deriv"]:
            flow_derivative = self._build_flow_derivative_csr(passive_deriv)
        source_flow = (
            phys_j["source_flow"]
            if need_sd_j and phys_j["source_flow"] is not None
            else net.source_flow_set
        )
        source_derivatives = phys_j["source_deriv_slices"] if need_sd_j else None
        rows = []
        cols = []
        data = []

        def append_sparse_row(row_pos: int, sparse_row, scale: float = 1.0) -> None:
            if sparse_row is None or scale == 0.0:
                return
            if isinstance(sparse_row, tuple):
                c_arr, d_arr = sparse_row
                count = int(c_arr.size)
                if count:
                    rows.extend([row_pos] * count)
                    cols.extend(c_arr.tolist())
                    data.extend((d_arr if scale == 1.0 else (d_arr * scale)).tolist())
                return
            sparse_row = sparse_row.tocsr()
            start, stop = sparse_row.indptr[0], sparse_row.indptr[1]
            count = stop - start
            if count:
                rows.extend([row_pos] * count)
                cols.extend(sparse_row.indices[start:stop].tolist())
                data.extend((sparse_row.data[start:stop] * scale).tolist())

        def append_flow_deriv_row(row_pos: int, edge_pos: int, scale: float = 1.0) -> None:
            if flow_derivative is None or scale == 0.0:
                return
            start = int(flow_derivative.indptr[edge_pos])
            stop = int(flow_derivative.indptr[edge_pos + 1])
            count = stop - start
            if count:
                rows.extend([row_pos] * count)
                cols.extend(flow_derivative.indices[start:stop].tolist())
                d_sl = flow_derivative.data[start:stop]
                data.extend((d_sl if scale == 1.0 else (d_sl * scale)).tolist())

        for row, measurement in fallback_items:
            device_type = str(measurement.device_type)
            meas_type = str(measurement.meas_type)
            pos = int(measurement.device_pos)
            if device_type == f"{net.prefix}Node":
                if meas_type == "PRESSURE":
                    rows.append(row)
                    cols.append(pos)
                    data.append(float(pressure_derivative[pos]))
                elif meas_type == "T_SUPPLY" and net.thermal:
                    rows.append(row)
                    cols.append(
                        self.base_temperature
                        + int(net.supply_temperature_state_by_node[pos])
                    )
                    data.append(1.0)
                elif meas_type == "T_RETURN" and net.thermal:
                    rows.append(row)
                    cols.append(
                        self.base_temperature
                        + int(net.return_temperature_state_by_node[pos])
                    )
                    data.append(1.0)
                elif meas_type == "TEMPERATURE" and net.thermal:
                    rows.append(row)
                    cols.append(
                        self.base_temperature
                        + int(net.supply_temperature_state_by_node[pos])
                    )
                    data.append(1.0)
                elif meas_type == "ENTHALPY" and net.steam:
                    rows.append(row)
                    cols.append(self.base_enthalpy + pos)
                    data.append(1.0)
                elif meas_type == "TEMPERATURE" and net.steam:
                    rows.append(row)
                    cols.append(self.base_enthalpy + pos)
                    data.append(1.0 / max(float(net.medium.heat_capacity), 1e-12))
                continue
            if device_type in {
                f"{net.prefix}Pipe",
                f"{net.prefix}Valve",
                self._controller_device_type(),
            }:
                i = int(net.edge_i[pos])
                j = int(net.edge_j[pos])
                if meas_type in {"FLOW", "FLOW_FROM"}:
                    append_flow_deriv_row(row, pos)
                elif meas_type == "FLOW_TO":
                    append_flow_deriv_row(row, pos, -1.0)
                elif meas_type == "PRESSURE_FROM":
                    rows.append(row)
                    cols.append(i)
                    data.append(float(pressure_derivative[i]))
                elif meas_type == "PRESSURE_TO":
                    rows.append(row)
                    cols.append(j)
                    data.append(float(pressure_derivative[j]))
                elif net.thermal and (
                    (
                        bool(net.node_explicit_return[i] or net.node_explicit_return[j])
                        and meas_type in {"T_FROM", "T_TO"}
                    )
                    or (
                        not bool(net.node_explicit_return[i] or net.node_explicit_return[j])
                        and meas_type in {"TS_FROM", "TS_TO", "TR_FROM", "TR_TO"}
                    )
                ):
                    if bool(net.node_explicit_return[i] or net.node_explicit_return[j]):
                        terminal_from = meas_type.endswith("FROM")
                        flow_value = float(flow[pos])
                        upstream_node = i if flow_value >= 0.0 else j
                        upstream_terminal_is_from = flow_value >= 0.0
                        upstream_col = (
                            self.base_temperature
                            + int(net.supply_temperature_state_by_node[upstream_node])
                        )
                        if terminal_from == upstream_terminal_is_from:
                            rows.append(row)
                            cols.append(upstream_col)
                            data.append(1.0)
                        else:
                            abs_flow = abs(flow_value)
                            m_fb_floor = 1.0e-3
                            loss = float(net.edge_heat_loss[pos])
                            if abs_flow <= 1.0e-9:
                                factor = 1.0
                                da_dq = 0.0
                            elif abs_flow >= m_fb_floor:
                                factor = float(np.exp(-loss / abs_flow))
                                da_dq = factor * loss * float(np.sign(flow_value or 1.0)) / (abs_flow * abs_flow)
                            else:
                                # 与 evaluate 严格一致的 C^1 Hermite 微流热损过渡及其精确解析导数
                                span_fb = m_fb_floor - 1.0e-9
                                tb_fb = (abs_flow - 1.0e-9) / span_fb
                                sb_fb = tb_fb * tb_fb * (3.0 - 2.0 * tb_fb)
                                dsb_fb = 6.0 * tb_fb * (1.0 - tb_fb) / span_fb
                                e_fl_fb = float(np.exp(-loss / m_fb_floor))
                                factor = 1.0 + (e_fl_fb - 1.0) * sb_fb
                                da_dq = (e_fl_fb - 1.0) * dsb_fb * float(np.sign(flow_value or 1.0))
                            rows.append(row)
                            cols.append(upstream_col)
                            data.append(factor)
                            if loss > 0.0 and da_dq != 0.0:
                                temperature_state = x[
                                    self.base_temperature : self.base_enthalpy
                                ]
                                upstream_temperature = temperature_state[
                                    net.supply_temperature_state_by_node[upstream_node]
                                ]
                                append_flow_deriv_row(
                                    row,
                                    pos,
                                    (upstream_temperature - net.medium.ambient_temperature)
                                    * da_dq,
                                )
                    else:
                        is_sup = meas_type.startswith("TS")
                        terminal_from = meas_type.endswith("FROM")
                        state_map = (
                            net.supply_temperature_state_by_node
                            if is_sup
                            else net.return_temperature_state_by_node
                        )
                        flow_value = float(flow[pos])
                        is_pos_tr = (flow_value >= 0.0) if is_sup else (flow_value < 0.0)
                        upstream_node = i if is_pos_tr else j
                        upstream_terminal_is_from = is_pos_tr
                        up_col = self.base_temperature + int(state_map[upstream_node])
                        if terminal_from == upstream_terminal_is_from:
                            rows.append(row)
                            cols.append(up_col)
                            data.append(1.0)
                        else:
                            abs_flow = abs(flow_value)
                            m_fb_floor = 1.0e-3
                            loss = float(net.edge_heat_loss[pos])
                            if abs_flow <= 1.0e-9:
                                factor = 1.0
                                da_dq = 0.0
                            elif abs_flow >= m_fb_floor:
                                factor = float(np.exp(-loss / abs_flow))
                                da_dq = factor * loss * float(np.sign(flow_value or 1.0)) / (abs_flow * abs_flow)
                            else:
                                span_fb = m_fb_floor - 1.0e-9
                                tb_fb = (abs_flow - 1.0e-9) / span_fb
                                sb_fb = tb_fb * tb_fb * (3.0 - 2.0 * tb_fb)
                                dsb_fb = 6.0 * tb_fb * (1.0 - tb_fb) / span_fb
                                e_fl_fb = float(np.exp(-loss / m_fb_floor))
                                factor = 1.0 + (e_fl_fb - 1.0) * sb_fb
                                da_dq = (e_fl_fb - 1.0) * dsb_fb * float(np.sign(flow_value or 1.0))
                            rows.append(row)
                            cols.append(up_col)
                            data.append(factor)
                            if loss > 0.0 and da_dq != 0.0:
                                upstream_temperature = float(x[up_col])
                                append_flow_deriv_row(
                                    row,
                                    pos,
                                    (upstream_temperature - net.medium.ambient_temperature)
                                    * da_dq,
                                )
                elif net.steam and meas_type in {"H_FROM", "H_TO", "T_FROM", "T_TO"}:
                    terminal_from = meas_type.endswith("FROM")
                    flow_value = float(flow[pos])
                    upstream_node = i if flow_value >= 0.0 else j
                    upstream_terminal_is_from = flow_value >= 0.0
                    output_scale = 1.0 if meas_type.startswith("H") else 1.0 / max(
                        float(net.medium.heat_capacity), 1e-12
                    )
                    if terminal_from == upstream_terminal_is_from:
                        rows.append(row)
                        cols.append(self.base_enthalpy + upstream_node)
                        data.append(output_scale)
                    else:
                        abs_flow = abs(flow_value)
                        m_fb_floor = 1.0e-3
                        loss = float(net.edge_heat_loss[pos])
                        if abs_flow <= 1.0e-9:
                            factor = 1.0
                            da_dq = 0.0
                        elif abs_flow >= m_fb_floor:
                            factor = float(np.exp(-loss / abs_flow))
                            da_dq = factor * loss * float(np.sign(flow_value or 1.0)) / (abs_flow * abs_flow)
                        else:
                            span_fb = m_fb_floor - 1.0e-9
                            tb_fb = (abs_flow - 1.0e-9) / span_fb
                            sb_fb = tb_fb * tb_fb * (3.0 - 2.0 * tb_fb)
                            dsb_fb = 6.0 * tb_fb * (1.0 - tb_fb) / span_fb
                            e_fl_fb = float(np.exp(-loss / m_fb_floor))
                            factor = 1.0 + (e_fl_fb - 1.0) * sb_fb
                            da_dq = (e_fl_fb - 1.0) * dsb_fb * float(np.sign(flow_value or 1.0))
                        rows.append(row)
                        cols.append(self.base_enthalpy + upstream_node)
                        data.append(factor * output_scale)
                        if loss > 0.0 and da_dq != 0.0:
                            enthalpy = x[self.base_enthalpy :]
                            flow_scale = (
                                (float(enthalpy[upstream_node]) - float(net.medium.ambient_enthalpy))
                                * da_dq
                                * output_scale
                            )
                            append_flow_deriv_row(row, pos, flow_scale)
                continue
            if device_type in self._source_device_types():
                supply_node = int(net.source_supply_node_pos[pos])
                return_node = int(net.source_return_node_pos[pos])
                if meas_type == "FLOW":
                    append_sparse_row(row, source_derivatives[pos])
                elif meas_type == "PRESSURE":
                    rows.append(row)
                    cols.append(supply_node)
                    data.append(float(pressure_derivative[supply_node]))
                elif meas_type == "PRESSURE_FROM":
                    rows.append(row)
                    cols.append(return_node)
                    data.append(float(pressure_derivative[return_node]))
                elif meas_type == "PRESSURE_TO":
                    rows.append(row)
                    cols.append(supply_node)
                    data.append(float(pressure_derivative[supply_node]))
                elif net.thermal and meas_type in {"T_SUPPLY", "T_RETURN"}:
                    node_pos = supply_node if meas_type == "T_SUPPLY" else return_node
                    state_map = (
                        net.supply_temperature_state_by_node
                        if meas_type == "T_SUPPLY"
                        else net.return_temperature_state_by_node
                    )
                    rows.append(row)
                    cols.append(self.base_temperature + int(state_map[node_pos]))
                    data.append(1.0)
                elif net.thermal and meas_type == "HEAT":
                    supply_col = (
                        self.base_temperature
                        + int(net.supply_temperature_state_by_node[supply_node])
                    )
                    return_col = (
                        self.base_temperature
                        + int(net.return_temperature_state_by_node[return_node])
                    )
                    source_value = float(source_flow[pos])
                    heat_capacity = float(net.medium.heat_capacity)
                    temperature = x[self.base_temperature : self.base_enthalpy]
                    supply_state = int(
                        net.supply_temperature_state_by_node[supply_node]
                    )
                    return_state = int(
                        net.return_temperature_state_by_node[return_node]
                    )
                    use_fixed_sup = False
                    use_fixed_ret = False
                    t_sup_j = float(temperature[supply_state])
                    t_ret_j = float(temperature[return_state])
                    if source_value > 1.0e-9:
                        n_src_at_sup_j = int(np.count_nonzero(np.asarray(net.source_supply_node_pos, dtype=np.int64) == supply_node))
                        deg_sup_j = int(
                            np.count_nonzero(np.asarray(net.edge_i, dtype=np.int64) == supply_node)
                            + np.count_nonzero(np.asarray(net.edge_j, dtype=np.int64) == supply_node)
                        )
                        exch_sec_sup_j = getattr(net, "exchanger_secondary_supply", None)
                        exch_pri_ret_j = getattr(net, "exchanger_primary_return", None)
                        exch_out_sup_j = (
                            (int(np.count_nonzero(np.asarray(exch_sec_sup_j, dtype=np.int64) == supply_node)) if exch_sec_sup_j is not None and len(exch_sec_sup_j) > 0 else 0)
                            + (int(np.count_nonzero(np.asarray(exch_pri_ret_j, dtype=np.int64) == supply_node)) if exch_pri_ret_j is not None and len(exch_pri_ret_j) > 0 else 0)
                        )
                        if n_src_at_sup_j > 1 or deg_sup_j >= 2 or exch_out_sup_j > 0:
                            t_sset_j = float(net.source_supply_temperature_set[pos])
                            if np.isfinite(t_sset_j):
                                t_sup_j = t_sset_j
                                use_fixed_sup = True
                    elif source_value < -1.0e-9:
                        is_rev_ret_j = (
                            bool(net.source_explicit_return[pos])
                            if bool(net.source_is_storage[pos])
                            else (return_state != supply_state)
                        )
                        if is_rev_ret_j:
                            t_rset_j = float(net.source_return_temperature_set[pos])
                            if np.isfinite(t_rset_j):
                                t_ret_j = t_rset_j
                                use_fixed_ret = True
                    temperature_gap = float(t_sup_j - t_ret_j)
                    append_sparse_row(
                        row,
                        source_derivatives[pos],
                        heat_capacity * temperature_gap,
                    )
                    if not use_fixed_sup:
                        rows.append(row)
                        cols.append(supply_col)
                        data.append(source_value * heat_capacity)
                    if not use_fixed_ret:
                        rows.append(row)
                        cols.append(return_col)
                        data.append(-source_value * heat_capacity)
                elif net.steam and meas_type in {"ENTHALPY", "TEMPERATURE"}:
                    # 与 evaluate() 严格对齐：正向注汽且处于多源/混流节点时量测值固定为源出口设定比焓，对节点比焓偏导为 0
                    sf_st_j = float(source_flow[pos])
                    h_set_j = (
                        float(net.source_enthalpy_set[pos])
                        if pos < len(net.source_enthalpy_set)
                        else float("nan")
                    )
                    if not (
                        sf_st_j >= 0.0
                        and self._is_steam_source_mixing_node(net, pos)
                        and np.isfinite(h_set_j)
                    ):
                        rows.append(row)
                        cols.append(self.base_enthalpy + supply_node)
                        data.append(
                            1.0
                            if meas_type == "ENTHALPY"
                            else 1.0 / max(float(net.medium.heat_capacity), 1e-12)
                        )
                continue
            if device_type == f"{net.prefix}Load":
                supply_node = int(net.load_supply_node_pos[pos])
                return_node = int(net.load_return_node_pos[pos])
                if meas_type == "PRESSURE":
                    rows.append(row)
                    cols.append(supply_node)
                    data.append(float(pressure_derivative[supply_node]))
                elif meas_type == "PRESSURE_FROM":
                    rows.append(row)
                    cols.append(supply_node)
                    data.append(float(pressure_derivative[supply_node]))
                elif meas_type == "PRESSURE_TO":
                    rows.append(row)
                    cols.append(return_node)
                    data.append(float(pressure_derivative[return_node]))
                elif net.thermal and meas_type in {"T_SUPPLY", "T_RETURN"}:
                    node_pos = supply_node if meas_type == "T_SUPPLY" else return_node
                    state_map = (
                        net.supply_temperature_state_by_node
                        if meas_type == "T_SUPPLY"
                        else net.return_temperature_state_by_node
                    )
                    rows.append(row)
                    cols.append(self.base_temperature + int(state_map[node_pos]))
                    data.append(1.0)
                elif net.thermal and meas_type == "HEAT" and self._is_heat_load_pure_leaf_return(net, pos):
                    scale = float(net.load_flow_set[pos] * net.medium.heat_capacity)
                    rows.extend((row, row))
                    cols.extend(
                        (
                            self.base_temperature
                            + int(net.supply_temperature_state_by_node[supply_node]),
                            self.base_temperature
                            + int(net.return_temperature_state_by_node[return_node]),
                        )
                    )
                    data.extend((scale, -scale))
                elif net.steam and meas_type in {"ENTHALPY", "TEMPERATURE"}:
                    # 与 evaluate() 严格对齐：正向注汽且处于多源/混流节点时量测值固定为源出口设定比焓，对节点比焓偏导为 0
                    sf_st_j = float(source_flow[pos])
                    h_set_j = (
                        float(net.source_enthalpy_set[pos])
                        if pos < len(net.source_enthalpy_set)
                        else float("nan")
                    )
                    if not (
                        sf_st_j >= 0.0
                        and self._is_steam_source_mixing_node(net, pos)
                        and np.isfinite(h_set_j)
                    ):
                        rows.append(row)
                        cols.append(self.base_enthalpy + supply_node)
                        data.append(
                            1.0
                            if meas_type == "ENTHALPY"
                            else 1.0 / max(float(net.medium.heat_capacity), 1e-12)
                        )
                elif net.steam and meas_type == "HEAT":
                    rows.append(row)
                    cols.append(self.base_enthalpy + supply_node)
                    data.append(float(net.load_flow_set[pos]) / 3.6)
                # Fixed HeatLoad heat-power measurements do not add a state derivative.
                continue
            if device_type == "HeatExchanger" and net.thermal:
                primary_supply = int(net.exchanger_primary_supply[pos])
                secondary_return = int(net.exchanger_secondary_return[pos])
                primary_mass_raw = float(net.exchanger_primary_flow[pos])
                secondary_mass_raw = float(net.exchanger_secondary_flow[pos])
                zero_flow = (primary_mass_raw <= 1e-9) or (secondary_mass_raw <= 1e-9)
                primary_mass = max(primary_mass_raw, 1e-12)
                secondary_mass = max(secondary_mass_raw, 1e-12)
                loss_factor = 1.0 - float(net.exchanger_heat_loss[pos])
                if (not zero_flow) and str(net.exchanger_control_type[pos]) == "EFFECTIVENESS":
                    heat_gradient = (
                        net.exchanger_effectiveness[pos]
                        * min(primary_mass, secondary_mass)
                        * net.medium.heat_capacity
                    )
                else:
                    heat_gradient = 0.0
                ts_i = self.base_temperature + int(
                    net.supply_temperature_state_by_node[primary_supply]
                )
                tr_j = self.base_temperature + int(
                    net.return_temperature_state_by_node[secondary_return]
                )
                if meas_type == "PRESSURE_FROM":
                    rows.append(row)
                    cols.append(primary_supply)
                    data.append(float(pressure_derivative[primary_supply]))
                elif meas_type == "PRESSURE_TO":
                    rows.append(row)
                    cols.append(secondary_return)
                    data.append(float(pressure_derivative[secondary_return]))
                elif meas_type == "TS_FROM":
                    rows.append(row)
                    cols.append(ts_i)
                    data.append(1.0)
                elif meas_type == "TR_TO":
                    rows.append(row)
                    cols.append(tr_j)
                    data.append(1.0)
                elif meas_type == "HEAT" and heat_gradient:
                    rows.extend((row, row))
                    cols.extend((ts_i, tr_j))
                    data.extend((heat_gradient, -heat_gradient))
                elif meas_type == "TR_FROM":
                    if zero_flow:
                        primary_return = int(net.exchanger_primary_return[pos])
                        rows.append(row)
                        cols.append(
                            self.base_temperature + int(net.return_temperature_state_by_node[primary_return])
                        )
                        data.append(1.0)
                    else:
                        cp_hx = max(float(net.medium.heat_capacity), 1e-12)
                        scale = heat_gradient / (primary_mass * cp_hx)
                        rows.extend((row, row))
                        cols.extend((ts_i, tr_j))
                        data.extend((1.0 - scale, scale))
                elif meas_type == "TS_TO":
                    if zero_flow:
                        secondary_supply = int(net.exchanger_secondary_supply[pos])
                        rows.append(row)
                        cols.append(
                            self.base_temperature + int(net.supply_temperature_state_by_node[secondary_supply])
                        )
                        data.append(1.0)
                    else:
                        cp_hx = max(float(net.medium.heat_capacity), 1e-12)
                        scale = loss_factor * heat_gradient / (secondary_mass * cp_hx)
                        rows.extend((row, row))
                        cols.extend((ts_i, tr_j))
                        data.extend((scale, 1.0 - scale))
        if rows:
            row_parts.append(np.asarray(rows, dtype=np.int32))
            col_parts.append(np.asarray(cols, dtype=np.int32))
            data_parts.append(np.asarray(data, dtype=np.float64))
        return self._assemble_cached_csr_jacobian(
            len(active), self.state_count, row_parts, col_parts, data_parts
        )

    @staticmethod
    def _rank(H: csr_matrix) -> int:
        if H.shape[0] == 0 or H.shape[1] == 0 or int(getattr(H, "nnz", 1)) == 0:
            return 0
        if max(H.shape) <= 300:
            H_arr = H.toarray()
            row_n = np.linalg.norm(H_arr, axis=1, keepdims=True)
            nz_r = row_n[:, 0] > 0.0
            if np.any(nz_r):
                H_arr = H_arr.copy()
                H_arr[nz_r] /= row_n[nz_r]
            col_n = np.linalg.norm(H_arr, axis=0, keepdims=True)
            nz_c = col_n[0, :] > 0.0
            if np.any(nz_c):
                H_arr[:, nz_c] /= col_n[:, nz_c]
            return int(np.linalg.matrix_rank(H_arr))
        return int(sparse_structural_rank(H))

    def _observability_result(self, H: csr_matrix) -> ObservabilityResult:
        H_nz = H.copy()
        H_nz.eliminate_zeros()
        rank = self._rank(H_nz)
        state_count = int(H_nz.shape[1])
        column_norm = np.sqrt(sparse_col_sq_sum(H_nz))
        weak_order = np.argsort(column_norm)
        weak = [(int(pos), float(column_norm[pos])) for pos in weak_order[: min(20, state_count)]]
        return ObservabilityResult(
            observable=rank == state_count,
            rank=rank,
            state_count=state_count,
            measurement_count=int(H.shape[0]),
            deficiency=max(0, state_count - rank),
            singular_values=np.asarray([], dtype=np.float64),
            weak_states=weak,
            numeric_deficiency=max(0, state_count - rank),
        )

    def _pseudo_candidates(self) -> List[Measurement]:
        net = self.network
        existing = {
            (str(item.device_type), str(item.device_name), str(item.meas_type))
            for item in self.active_measurements
        }
        candidates = []
        next_idx = max((int(item.idx) for item in self.measurements), default=0) + 1

        def add(device_type: str, device_name: str, meas_type: str, value: float, device_pos: int) -> None:
            nonlocal next_idx
            if (device_type, device_name, meas_type) in existing:
                return
            candidates.append(
                Measurement(
                    next_idx,
                    f"pseudo_{device_name}_{meas_type.lower()}",
                    device_type,
                    device_name,
                    meas_type,
                    self.params.pseudo_measurement_weight_pq,
                    True,
                    float(value),
                    status=MEAS_STATUS_PSEUDO,
                    device_type_code=DEVICE_TYPE_CODES[device_type],
                    meas_type_code=MEAS_TYPE_CODES[meas_type],
                    device_pos=device_pos,
                )
            )
            next_idx += 1

        orig_p_c = self._orig_node_pressure
        p_ref_c = orig_p_c if (orig_p_c is not None and orig_p_c.size == len(net.nodes)) else net.node_pressure
        for pos, name in enumerate(net.node_name.tolist()):
            add(f"{net.prefix}Node", str(name), "PRESSURE", p_ref_c[pos], pos)
        for edge_pos in net.regulated_edge_pos.tolist():
            edge = net.edges[edge_pos]
            device_type = self._controller_device_type()
            add(device_type, edge.name, "FLOW_FROM", net.edge_flow_set[edge_pos], edge_pos)
        if net.thermal:
            orig_t_c = self._orig_node_temperature
            t_ref_c = orig_t_c if (orig_t_c is not None and orig_t_c.size == len(net.nodes)) else net.node_temperature
            orig_ts_c = self._orig_node_supply_temperature
            ts_ref_c = orig_ts_c if (orig_ts_c is not None and orig_ts_c.size == len(net.nodes)) else net.node_supply_temperature
            orig_tr_c = self._orig_node_return_temperature
            tr_ref_c = orig_tr_c if (orig_tr_c is not None and orig_tr_c.size == len(net.nodes)) else net.node_return_temperature
            for pos, name in enumerate(net.node_name.tolist()):
                if net.node_explicit_return[pos]:
                    add(
                        "HeatNode",
                        str(name),
                        "TEMPERATURE",
                        t_ref_c[pos],
                        pos,
                    )
                else:
                    add(
                        "HeatNode",
                        str(name),
                        "T_SUPPLY",
                        ts_ref_c[pos],
                        pos,
                    )
                    add(
                        "HeatNode",
                        str(name),
                        "T_RETURN",
                        tr_ref_c[pos],
                        pos,
                    )
        if net.steam:
            orig_h_c = self._orig_node_enthalpy
            h_ref_c = orig_h_c if (orig_h_c is not None and orig_h_c.size == len(net.nodes)) else net.node_enthalpy
            for pos, name in enumerate(net.node_name.tolist()):
                add("SteamNode", str(name), "ENTHALPY", h_ref_c[pos], pos)
        return candidates

    def _propagate_measured_node_priors(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """基于四分位粗差免疫实测种子与 O(N+E) 向量化拓扑波前 BFS 构造全规模管网盲区伪量测先验场。"""
        net = self.network
        n_nodes = len(net.nodes)
        if n_nodes < 2:
            return None, None, None, None
        act_tbl = getattr(self.active_measurements, "table", None)
        if (
            act_tbl is None
            or int(act_tbl.idx.size) != len(self.active_measurements)
            or getattr(act_tbl, "device_pos", None) is None
            or getattr(act_tbl, "meas_type_code", None) is None
        ):
            return None, None, None, None

        ei = np.asarray(net.edge_i, dtype=np.int64)
        ej = np.asarray(net.edge_j, dtype=np.int64)
        ok_e = (ei >= 0) & (ei < n_nodes) & (ej >= 0) & (ej < n_nodes) & (ei != ej)
        if not np.any(ok_e):
            return None, None, None, None
        ei_v = ei[ok_e]
        ej_v = ej[ok_e]
        adj_csr = csr_matrix(
            (
                np.ones(2 * ei_v.size, dtype=np.float64),
                (np.concatenate((ei_v, ej_v)), np.concatenate((ej_v, ei_v))),
            ),
            shape=(n_nodes, n_nodes),
        )
        indptr = adj_csr.indptr
        indices = adj_csr.indices

        def _bfs_field(
            s_nodes: np.ndarray,
            s_vals: np.ndarray,
            default_arr: np.ndarray,
            lo_v: float,
            hi_v: float,
        ) -> np.ndarray:
            out = np.asarray(default_arr, dtype=np.float64).copy()
            valid_s = (
                (s_nodes >= 0)
                & (s_nodes < n_nodes)
                & np.isfinite(s_vals)
                & (s_vals >= lo_v)
                & (s_vals <= hi_v)
            )
            if int(np.count_nonzero(valid_s)) < 4:
                return out
            sn = s_nodes[valid_s]
            sv = s_vals[valid_s]
            q25, q50, q75 = np.percentile(sv, (25.0, 50.0, 75.0))
            iqr = max(float(q75 - q25), 0.04 * max(abs(float(q50)), 1.0))
            inlier = (sv >= max(lo_v, float(q25) - 2.0 * iqr)) & (sv <= min(hi_v, float(q75) + 2.0 * iqr))
            if int(np.count_nonzero(inlier)) < 2:
                return out
            sn_in = sn[inlier]
            sv_in = sv[inlier]
            u_nodes, inv_n = np.unique(sn_in, return_inverse=True)
            cnt_n = np.bincount(inv_n)
            sum_n = np.bincount(inv_n, weights=sv_in)
            known = np.zeros(n_nodes, dtype=bool)
            out[u_nodes] = sum_n / np.maximum(cnt_n, 1)
            known[u_nodes] = True
            frontier = u_nodes
            while frontier.size > 0:
                deg = indptr[frontier + 1] - indptr[frontier]
                tot_e = int(deg.sum())
                if tot_e == 0:
                    break
                src_rep = np.repeat(frontier, deg)
                starts = indptr[frontier]
                edge_off = np.arange(tot_e, dtype=np.int64) - np.repeat(np.cumsum(deg) - deg, deg) + np.repeat(starts, deg)
                dst_all = indices[edge_off]
                unk_m = ~known[dst_all]
                if not np.any(unk_m):
                    break
                dst_u = dst_all[unk_m]
                val_u = out[src_rep[unk_m]]
                next_f, inv_u = np.unique(dst_u, return_inverse=True)
                cnt_u = np.bincount(inv_u)
                sum_u = np.bincount(inv_u, weights=val_u)
                out[next_f] = sum_u / np.maximum(cnt_u, 1)
                known[next_f] = True
                frontier = next_f
            # 若存在独立无实测连通子图且其静态标称值偏离实测中位数显著，向实测中位数温和收缩防整体偏置
            unreached = ~known
            if np.any(unreached) and u_nodes.size >= 8:
                out[unreached] = np.clip(float(q50), lo_v, hi_v)
            return out

        dt_a = np.asarray(act_tbl.device_type_code, dtype=np.int16)
        mt_a = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
        dp_a = np.asarray(act_tbl.device_pos, dtype=np.int64)
        val_a = np.asarray(act_tbl.value, dtype=np.float64)
        w_a = np.asarray(act_tbl.weight, dtype=np.float64)
        st_a = measurement_table_status_code(act_tbl)
        ok_r = (
            np.asarray(act_tbl.valid, dtype=bool)
            & np.isfinite(w_a)
            & (w_a > 0.0)
            & (st_a != MEAS_STATUS_PSEUDO)
            & np.isfinite(val_a)
            & (dp_a >= 0)
        )

        prefix = net.prefix
        node_dtc = int(DEVICE_TYPE_CODES.get(f"{prefix}Node", -2))
        src_dtc = int(DEVICE_TYPE_CODES.get(f"{prefix}Source", -2))
        ld_dtc = int(DEVICE_TYPE_CODES.get(f"{prefix}Load", -2))
        edge_dtcs = [
            int(DEVICE_TYPE_CODES[k])
            for k in (f"{prefix}Pipe", f"{prefix}Valve", self._controller_device_type())
            if k in DEVICE_TYPE_CODES
        ]

        # 1. 节点压力场传播
        p_sn_parts, p_sv_parts = [], []
        mt_p = int(MEAS_TYPE_CODES.get("PRESSURE", -2))
        mt_pf = int(MEAS_TYPE_CODES.get("PRESSURE_FROM", -2))
        mt_pt = int(MEAS_TYPE_CODES.get("PRESSURE_TO", -2))
        m_np = ok_r & (dt_a == node_dtc) & (mt_a == mt_p) & (dp_a < n_nodes)
        if np.any(m_np):
            p_sn_parts.append(dp_a[m_np])
            p_sv_parts.append(val_a[m_np])
        if edge_dtcs:
            n_edges = len(net.edges)
            is_ed = np.isin(dt_a, edge_dtcs) & (dp_a < n_edges)
            m_epf = ok_r & is_ed & (mt_a == mt_pf)
            if np.any(m_epf):
                p_sn_parts.append(ei[dp_a[m_epf]])
                p_sv_parts.append(val_a[m_epf])
            m_ept = ok_r & is_ed & (mt_a == mt_pt)
            if np.any(m_ept):
                p_sn_parts.append(ej[dp_a[m_ept]])
                p_sv_parts.append(val_a[m_ept])
        orig_p_pr = self._orig_node_pressure
        p_def_pr = np.asarray(orig_p_pr if (orig_p_pr is not None and orig_p_pr.size == n_nodes) else net.node_pressure, dtype=np.float64)
        p_prior = (
            _bfs_field(
                np.concatenate(p_sn_parts),
                np.concatenate(p_sv_parts),
                p_def_pr,
                1.0e-3,
                1.0e4,
            )
            if p_sn_parts
            else None
        )

        # 2. 热网供/回水温度场传播
        ts_prior: Optional[np.ndarray] = None
        tr_prior: Optional[np.ndarray] = None
        if net.thermal:
            mt_ts = int(MEAS_TYPE_CODES.get("T_SUPPLY", -2))
            mt_t = int(MEAS_TYPE_CODES.get("TEMPERATURE", -2))
            mt_tr = int(MEAS_TYPE_CODES.get("T_RETURN", -2))
            ts_n_p, ts_v_p = [], []
            tr_n_p, tr_v_p = [], []
            m_ts = ok_r & (dt_a == node_dtc) & np.isin(mt_a, [mt_ts, mt_t]) & (dp_a < n_nodes)
            if np.any(m_ts):
                ts_n_p.append(dp_a[m_ts])
                ts_v_p.append(val_a[m_ts])
            m_src_t = ok_r & (dt_a == src_dtc) & np.isin(mt_a, [mt_ts, mt_t]) & (dp_a < len(net.source_supply_node_pos))
            if np.any(m_src_t):
                ts_n_p.append(np.asarray(net.source_supply_node_pos, dtype=np.int64)[dp_a[m_src_t]])
                ts_v_p.append(val_a[m_src_t])
            m_tr = ok_r & (dt_a == node_dtc) & (mt_a == mt_tr) & (dp_a < n_nodes)
            if np.any(m_tr):
                tr_n_p.append(dp_a[m_tr])
                tr_v_p.append(val_a[m_tr])
            if ts_n_p:
                orig_t_pr = self._orig_node_temperature
                orig_ts_pr = self._orig_node_supply_temperature
                def_ts = (
                    np.asarray(orig_t_pr if (orig_t_pr is not None and orig_t_pr.size == n_nodes) else net.node_temperature, dtype=np.float64)
                    if np.all(net.node_explicit_return)
                    else np.asarray(orig_ts_pr if (orig_ts_pr is not None and orig_ts_pr.size == n_nodes) else net.node_supply_temperature, dtype=np.float64)
                )
                ts_prior = _bfs_field(np.concatenate(ts_n_p), np.concatenate(ts_v_p), def_ts, -20.0, 350.0)
            if tr_n_p:
                orig_tr_pr = self._orig_node_return_temperature
                tr_prior = _bfs_field(
                    np.concatenate(tr_n_p),
                    np.concatenate(tr_v_p),
                    np.asarray(orig_tr_pr if (orig_tr_pr is not None and orig_tr_pr.size == n_nodes) else net.node_return_temperature, dtype=np.float64),
                    -20.0,
                    350.0,
                )

        # 3. 蒸汽比焓场传播
        h_prior: Optional[np.ndarray] = None
        if net.steam:
            mt_h = int(MEAS_TYPE_CODES.get("ENTHALPY", -2))
            mt_t_s = int(MEAS_TYPE_CODES.get("TEMPERATURE", -2))
            cp_s = max(float(net.medium.heat_capacity), 1e-12)
            t_ref_s = float(net.medium.reference_temperature)
            h_ref_s = float(net.medium.reference_enthalpy)
            h_n_p, h_v_p = [], []
            m_nh = ok_r & (dt_a == node_dtc) & (mt_a == mt_h) & (dp_a < n_nodes)
            if np.any(m_nh):
                h_n_p.append(dp_a[m_nh])
                h_v_p.append(val_a[m_nh])
            m_nt = ok_r & (dt_a == node_dtc) & (mt_a == mt_t_s) & (dp_a < n_nodes)
            if np.any(m_nt):
                h_n_p.append(dp_a[m_nt])
                h_v_p.append(h_ref_s + cp_s * (val_a[m_nt] - t_ref_s))
            m_sh = ok_r & (dt_a == src_dtc) & (mt_a == mt_h) & (dp_a < len(net.source_supply_node_pos))
            if np.any(m_sh):
                h_n_p.append(np.asarray(net.source_supply_node_pos, dtype=np.int64)[dp_a[m_sh]])
                h_v_p.append(val_a[m_sh])
            m_lh = ok_r & (dt_a == ld_dtc) & (mt_a == mt_h) & (dp_a < len(net.load_supply_node_pos))
            if np.any(m_lh):
                h_n_p.append(np.asarray(net.load_supply_node_pos, dtype=np.int64)[dp_a[m_lh]])
                h_v_p.append(val_a[m_lh])
            mt_q_s = int(MEAS_TYPE_CODES.get("HEAT", -2))
            m_lq = ok_r & (dt_a == ld_dtc) & (mt_a == mt_q_s) & (dp_a < len(net.load_supply_node_pos))
            if np.any(m_lq):
                lq_dp = dp_a[m_lq]
                lf_s = np.asarray(net.load_flow_set, dtype=np.float64)[lq_dp]
                valid_lf = np.abs(lf_s) > 1.0e-3
                if np.any(valid_lf):
                    lq_ok = lq_dp[valid_lf]
                    hc_s = np.asarray(net.load_condensate_enthalpy, dtype=np.float64)[lq_ok]
                    h_n_p.append(np.asarray(net.load_supply_node_pos, dtype=np.int64)[lq_ok])
                    # 蒸汽流量 t/h、比焓 kJ/kg、热功率 kW：h_sup = h_cond + 3.6 * Q / m_dot
                    h_v_p.append(hc_s + 3.6 * val_a[m_lq][valid_lf] / lf_s[valid_lf])
            if h_n_p:
                lo_b, hi_b = self.state_bounds(readonly=True)
                h_lo = float(lo_b[self.base_enthalpy]) if self.state_count > self.base_enthalpy else 100.0
                h_hi = float(hi_b[self.base_enthalpy]) if self.state_count > self.base_enthalpy else 1.0e4
                orig_h_pr = self._orig_node_enthalpy
                h_prior = _bfs_field(
                    np.concatenate(h_n_p),
                    np.concatenate(h_v_p),
                    np.asarray(orig_h_pr if (orig_h_pr is not None and orig_h_pr.size == n_nodes) else net.node_enthalpy, dtype=np.float64),
                    h_lo,
                    h_hi,
                )
        return p_prior, ts_prior, tr_prior, h_prior

    def _build_pseudo_measurement_for_state_col(
        self,
        col: int,
        next_idx: int,
        existing: set,
        *,
        temp_state_to_spec: Optional[Dict[int, Tuple[str, int, float]]] = None,
        pressure_priors: Optional[np.ndarray] = None,
        enthalpy_priors: Optional[np.ndarray] = None,
    ) -> Optional[Measurement]:
        """O(1) 为指定亏秩状态列构造对应的定向伪量测。"""
        net = self.network
        prefix = net.prefix
        if col < self.n_potential:
            pos = int(col)
            dt = f"{prefix}Node"
            dn = str(net.node_name[pos])
            mt = "PRESSURE"
            if (dt, dn, mt) in existing:
                return None
            orig_p_b = self._orig_node_pressure
            p_base_arr_b = orig_p_b if (orig_p_b is not None and orig_p_b.size == len(net.nodes)) else net.node_pressure
            p_val = (
                float(pressure_priors[pos])
                if (pressure_priors is not None and pos < pressure_priors.size)
                else float(p_base_arr_b[pos])
            )
            if not math.isfinite(p_val) or p_val <= 0.0:
                fin_p = p_base_arr_b[np.isfinite(p_base_arr_b) & (p_base_arr_b > 0.0)]
                p_val = float(np.median(fin_p)) if fin_p.size else 1.0
            return Measurement(
                next_idx,
                f"pseudo_{dn}_pressure",
                dt,
                dn,
                mt,
                self.params.pseudo_measurement_weight_pq,
                True,
                p_val,
                status=MEAS_STATUS_PSEUDO,
                device_type_code=DEVICE_TYPE_CODES[dt],
                meas_type_code=MEAS_TYPE_CODES[mt],
                device_pos=pos,
            )
        if col < self.base_supply_temperature:
            reg_k = int(col - self.base_regulated_flow)
            if 0 <= reg_k < net.regulated_edge_pos.size:
                edge_pos = int(net.regulated_edge_pos[reg_k])
                edge = net.edges[edge_pos]
                dt = self._controller_device_type()
                dn = str(edge.name)
                mt = "FLOW_FROM"
                if (dt, dn, mt) in existing:
                    return None
                f_val_p = float(net.edge_flow_set[edge_pos])
                if not math.isfinite(f_val_p):
                    f_val_p = 0.0
                return Measurement(
                    next_idx,
                    f"pseudo_{dn}_flow_from",
                    dt,
                    dn,
                    mt,
                    self.params.pseudo_measurement_weight_pq,
                    True,
                    f_val_p,
                    status=MEAS_STATUS_PSEUDO,
                    device_type_code=DEVICE_TYPE_CODES[dt],
                    meas_type_code=MEAS_TYPE_CODES[mt],
                    device_pos=edge_pos,
                )
            if self._mixed_active() and self.base_passive_flow <= col < self.base_supply_temperature:
                pf_k = int(col - self.base_passive_flow)
                if 0 <= pf_k < net.passive_edge_pos.size:
                    edge_pos = int(net.passive_edge_pos[pf_k])
                    edge = net.edges[edge_pos]
                    dt = str(getattr(edge, "device_type", "") or f"{net.prefix}Pipe")
                    if dt not in DEVICE_TYPE_CODES:
                        dt = f"{net.prefix}Pipe"
                    dn = str(edge.name)
                    mt = "FLOW_FROM"
                    if (dt, dn, mt) in existing:
                        return None
                    return Measurement(
                        next_idx,
                        f"pseudo_{dn}_flow_from",
                        dt,
                        dn,
                        mt,
                        min(float(self.params.pseudo_measurement_weight_pq), 1.0e-4),
                        True,
                        0.0,
                        status=MEAS_STATUS_PSEUDO,
                        device_type_code=DEVICE_TYPE_CODES[dt],
                        meas_type_code=MEAS_TYPE_CODES[mt],
                        device_pos=edge_pos,
                    )
            return None
        if net.thermal and col < self.base_enthalpy:
            t_state = int(col - self.base_temperature)
            if temp_state_to_spec is not None and t_state in temp_state_to_spec:
                mt, pos, val = temp_state_to_spec[t_state]
                dt = "HeatNode"
                dn = str(net.node_name[pos])
                if (dt, dn, mt) in existing:
                    return None
                t_val_p = float(val)
                if not math.isfinite(t_val_p):
                    orig_it_b = self._orig_initial_temperature_state
                    it_arr_b = orig_it_b if orig_it_b is not None else net.initial_temperature_state
                    fin_t = it_arr_b[np.isfinite(it_arr_b)]
                    t_val_p = float(np.median(fin_t)) if fin_t.size else float(net.medium.ambient_temperature)
                return Measurement(
                    next_idx,
                    f"pseudo_{dn}_{mt.lower()}",
                    dt,
                    dn,
                    mt,
                    self.params.pseudo_measurement_weight_pq,
                    True,
                    t_val_p,
                    status=MEAS_STATUS_PSEUDO,
                    device_type_code=DEVICE_TYPE_CODES[dt],
                    meas_type_code=MEAS_TYPE_CODES[mt],
                    device_pos=pos,
                )
            return None
        if net.steam and col >= self.base_enthalpy:
            pos = int(col - self.base_enthalpy)
            if 0 <= pos < len(net.nodes):
                dt = "SteamNode"
                dn = str(net.node_name[pos])
                mt = "ENTHALPY"
                if (dt, dn, mt) in existing:
                    return None
                orig_h_b = self._orig_node_enthalpy
                h_base_arr_b = orig_h_b if (orig_h_b is not None and orig_h_b.size == len(net.nodes)) else net.node_enthalpy
                h_val = (
                    float(enthalpy_priors[pos])
                    if (enthalpy_priors is not None and pos < enthalpy_priors.size)
                    else float(h_base_arr_b[pos])
                )
                if not math.isfinite(h_val):
                    fin_h = h_base_arr_b[np.isfinite(h_base_arr_b)]
                    h_val = float(np.median(fin_h)) if fin_h.size else float(net.medium.reference_enthalpy)
                return Measurement(
                    next_idx,
                    f"pseudo_{dn}_enthalpy",
                    dt,
                    dn,
                    mt,
                    self.params.pseudo_measurement_weight_pq,
                    True,
                    h_val,
                    status=MEAS_STATUS_PSEUDO,
                    device_type_code=DEVICE_TYPE_CODES[dt],
                    meas_type_code=MEAS_TYPE_CODES[mt],
                    device_pos=pos,
                )
        return None

    def _zero_injection_node_positions(self) -> np.ndarray:
        """识别无源（含储能）、无荷、无换热器连接且关联活跃管段的纯中间汇流零注入节点。"""
        net = self.network
        n_node = len(net.nodes)
        if n_node == 0 or net.incidence.shape != (n_node, len(net.edges)):
            return np.empty(0, dtype=np.int64)
        edge_deg = np.diff(net.incidence.indptr)
        has_ext = (np.abs(net.demand) > 1e-12) | (np.abs(net.fixed_injection) > 1e-12)
        for attr in (
            "source_supply_node_pos",
            "source_return_node_pos",
            "source_node_pos",
            "load_supply_node_pos",
            "load_return_node_pos",
            "load_node_pos",
            "exchanger_primary_supply",
            "exchanger_primary_return",
            "exchanger_secondary_supply",
            "exchanger_secondary_return",
            "exchanger_i",
            "exchanger_j",
        ):
            arr = np.asarray(getattr(net, attr, ()), dtype=np.int64)
            valid = arr[(arr >= 0) & (arr < n_node)]
            if valid.size:
                has_ext[valid] = True
        return np.flatnonzero((~has_ext) & (edge_deg > 0)).astype(np.int64)

    def _ensure_zero_injection_flow_balance_constraints(self) -> None:
        """为纯中间汇流零注入节点追加行均衡紧质量流量守恒约束 (incidence @ flow)[zi] = 0。"""
        if self._zi_constraints_checked:
            return
        self._zi_constraints_checked = True
        net = self.network
        zi_nodes = self._zero_injection_node_positions()
        if zi_nodes.size == 0 or len(self.active_measurements) == 0:
            return

        node_dt_name = f"{net.prefix}Node"
        node_dtc = int(DEVICE_TYPE_CODES.get(node_dt_name, 0))
        fbal_mtc = int(MEAS_TYPE_CODES.get("FLOW_BALANCE", 0))
        act_tbl = getattr(self.active_measurements, "table", None)
        if (
            act_tbl is not None
            and int(act_tbl.idx.size) == len(self.active_measurements)
            and getattr(act_tbl, "device_pos", None) is not None
            and getattr(act_tbl, "meas_type_code", None) is not None
        ):
            mt_arr = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
            dt_arr = np.asarray(act_tbl.device_type_code, dtype=np.int16)
            dp_arr = np.asarray(act_tbl.device_pos, dtype=np.int64)
            already = dp_arr[(dt_arr == node_dtc) & (mt_arr == fbal_mtc)]
            if already.size:
                zi_nodes = zi_nodes[~np.isin(zi_nodes, already)]
            base_z = np.asarray(act_tbl.value, dtype=np.float64)
            base_w = np.asarray(act_tbl.weight, dtype=np.float64)
        else:
            already_set = {
                int(m.device_pos)
                for m in self.active_measurements
                if str(m.device_type) == node_dt_name and str(m.meas_type) == "FLOW_BALANCE"
            }
            if already_set:
                zi_nodes = np.asarray([p for p in zi_nodes.tolist() if p not in already_set], dtype=np.int64)
            base_z = np.asarray([float(m.value) for m in self.active_measurements], dtype=np.float64)
            base_w = np.asarray([float(m.weight) for m in self.active_measurements], dtype=np.float64)
        if zi_nodes.size == 0:
            return

        # 特征流量尺度 f_base
        f_samples = []
        for arr in (
            getattr(net, "edge_flow_set", None),
            getattr(net, "source_flow_set", None),
            getattr(net, "demand", None),
            np.abs(getattr(net, "fixed_injection", ())),
        ):
            if arr is not None:
                a = np.abs(np.asarray(arr, dtype=np.float64))
                a = a[np.isfinite(a) & (a > 1e-6)]
                if a.size:
                    f_samples.append(a)
        f_base = max(float(np.median(np.concatenate(f_samples))) if f_samples else 1.0, 1e-3)

        # 检测外部测点是否直接由人工手写非守恒状态生成：
        # 仅当外部测点在无权重相对物理偏差与加权残差上均紧贴模型初值（免疫异构低权重干扰），
        # 且即便自由调节受控支路流量 q_reg 后非源非换热节点仍严重违背质量守恒时豁免紧约束。
        x_model = self.initial_state(flat_start=False)
        z_model = self.evaluate(x_model)
        pos_w_mask = np.isfinite(base_w) & (base_w > 0.0) & np.isfinite(base_z) & np.isfinite(z_model)
        if np.count_nonzero(pos_w_mask) >= 4:
            z_obs_v = base_z[pos_w_mask]
            z_mod_v = z_model[pos_w_mask]
            w_res = np.sqrt(base_w[pos_w_mask]) * np.abs(z_obs_v - z_mod_v)
            rel_scale = np.maximum(np.abs(z_mod_v), max(f_base, 1.0))
            rel_diff = np.abs(z_obs_v - z_mod_v) / rel_scale
            if (
                float(np.percentile(rel_diff, 65)) <= 3.0e-3
                and float(np.median(w_res)) <= 0.8
                and float(np.percentile(w_res, 75)) <= 1.5
            ):
                chk_mask = np.ones(len(net.nodes), dtype=bool)
                psrc_mask = np.asarray(net.source_is_pressure_controlled, dtype=bool)
                if np.any(psrc_mask):
                    psrc_nodes = np.asarray(net.source_supply_node_pos, dtype=np.int64)[psrc_mask]
                    psrc_nodes = psrc_nodes[(psrc_nodes >= 0) & (psrc_nodes < len(net.nodes))]
                    chk_mask[psrc_nodes] = False
                    if getattr(net, "source_return_node_pos", None) is not None and len(net.source_return_node_pos) == psrc_mask.size:
                        psrc_ret = np.asarray(net.source_return_node_pos, dtype=np.int64)[psrc_mask]
                        psrc_ret = psrc_ret[(psrc_ret >= 0) & (psrc_ret < len(net.nodes))]
                        chk_mask[psrc_ret] = False
                for ex_attr in (
                    "exchanger_primary_supply",
                    "exchanger_primary_return",
                    "exchanger_secondary_supply",
                    "exchanger_secondary_return",
                    "exchanger_i",
                    "exchanger_j",
                ):
                    ex_arr = np.asarray(getattr(net, ex_attr, ()), dtype=np.int64)
                    ex_arr = ex_arr[(ex_arr >= 0) & (ex_arr < len(net.nodes))]
                    if ex_arr.size:
                        chk_mask[ex_arr] = False
                chk_nodes = np.flatnonzero(chk_mask)
                if chk_nodes.size > 0:
                    _, flow_m, _ = self._flow_state_arrays(x_model, need_derivative=False)
                    flow_passive_only = flow_m.copy()
                    if net.regulated_edge_pos.size:
                        flow_passive_only[net.regulated_edge_pos] = 0.0
                    rhs_mis = (
                        np.asarray(net.incidence[chk_nodes] @ flow_passive_only, dtype=np.float64)
                        + np.asarray(net.fixed_injection[chk_nodes], dtype=np.float64)
                        - np.asarray(net.demand[chk_nodes], dtype=np.float64)
                    )
                    if net.regulated_edge_pos.size:
                        from scipy.sparse.linalg import lsqr as sp_lsqr

                        B_reg = net.incidence[chk_nodes][:, net.regulated_edge_pos]
                        q_opt = sp_lsqr(B_reg, -rhs_mis, iter_lim=100)[0]
                        min_mis = float(np.max(np.abs(B_reg @ q_opt + rhs_mis)))
                    else:
                        min_mis = float(np.max(np.abs(rhs_mis)))
                    f_scale_chk = max(f_base, float(np.median(np.abs(flow_m))) if flow_m.size else 1.0, 1e-3)
                    if min_mis > 0.15 * f_scale_chk:
                        return

        # 行均衡紧约束定权：避开平启动 delta=0 奇异导数虚高，按高分位真实测点标幺行刚度赋紧权重
        state_scales = self.state_base_scales()
        pot_base = float(state_scales[0]) if self.n_potential > 0 else 1.0
        pot_model = np.asarray(x_model[: self.n_potential], dtype=np.float64)
        passive = net.passive_edge_pos
        if passive.size:
            pi = net.edge_i[passive]
            pj = net.edge_j[passive]
            cond_p = np.maximum(np.asarray(net.edge_conductance[passive], dtype=np.float64), 1e-6)
            typ_delta = np.maximum(
                np.abs(pot_model[pi] - pot_model[pj]),
                np.maximum((f_base / cond_p) ** 2, 1.0e-3 * pot_base),
            )
            typ_passive_deriv = 0.5 * np.asarray(net.edge_conductance[passive], dtype=np.float64) / np.sqrt(
                np.maximum(typ_delta, 1e-8)
            )
        else:
            typ_passive_deriv = None

        H_real = self.jacobian_sparse(x_model)
        H_real_pu = H_real.copy()
        if H_real_pu.nnz > 0:
            H_real_pu.data = H_real.data * state_scales[H_real.indices]
        row_sq = sparse_row_sq_sum(H_real_pu)
        row_e = base_w * row_sq
        valid_e = row_e[np.isfinite(row_e) & (row_e > 1e-12) & (row_e < 1e14)]
        med_e = float(np.median(valid_e)) if valid_e.size else 100.0
        ref_e = (
            max(float(np.percentile(valid_e, 85)), 0.25 * float(np.max(valid_e)))
            if valid_e.size
            else 100.0
        )
        # 两阶段零注入定权：主迭代与坏数据辨识阶段采用良态中等刚度防止高粗差全网涂抹与条件数恶化，
        # 终末增广拉格朗日（ALM）阶段再局部升权耦合乘子偏置实现微米级流量闭合
        cap_e = max(6.0e4 * max(med_e, 1.0), 1.5e3 * ref_e)
        target_e = min(max(150.0 * ref_e, 2.5e3), cap_e)

        if self._mixed_active() and typ_passive_deriv is not None:
            q_d_zi = np.asarray(self._mixed_q_deriv, dtype=np.float64)
            typ_passive_deriv = np.where(q_d_zi == 0.0, typ_passive_deriv, 0.0)
        flow_deriv = self._build_flow_derivative_csr(typ_passive_deriv)
        zi_jac = (net.incidence[zi_nodes] @ flow_deriv).tocsr()
        zi_jac_pu = zi_jac.copy()
        if zi_jac_pu.nnz > 0:
            zi_jac_pu.data = zi_jac.data * state_scales[zi_jac.indices]
        zi_row_sq = sparse_row_sq_sum(zi_jac_pu)
        min_row_sq = max(f_base * f_base * 1e-4, 1e-8)
        fin_pos_w = base_w[np.isfinite(base_w) & (base_w > 0.0)]
        max_real_w = float(np.max(fin_pos_w)) if fin_pos_w.size else 100.0
        med_real_w = float(np.median(fin_pos_w)) if fin_pos_w.size else 100.0
        max_zi_w = min(max(5.0e4, 500.0 * max_real_w), 2.5e5)
        row_eq_w = target_e / np.maximum(zi_row_sq, min_row_sq)
        flow_tight_w = 50.0 * max(med_real_w, 25.0) / max(f_base * f_base, 1.0e-2)
        zi_weights = np.clip(np.maximum(row_eq_w, flow_tight_w), 200.0, max_zi_w)

        n_zi = int(zi_nodes.size)
        node_names_zi = [str(net.node_name[p]) for p in zi_nodes.tolist()]
        self._append_virtual_constraint_measurements(
            names=[f"constraint_flow_balance_{nm}" for nm in node_names_zi],
            device_types=[node_dt_name] * n_zi,
            device_names=node_names_zi,
            meas_types=["FLOW_BALANCE"] * n_zi,
            weights=zi_weights,
            device_type_codes=np.full(n_zi, node_dtc, dtype=np.int16),
            meas_type_codes=np.full(n_zi, fbal_mtc, dtype=np.int16),
            device_pos=zi_nodes,
        )

    def _ensure_thermal_mixing_balance_constraints(self) -> None:
        """为热网/蒸汽网无外部热注入节点挂载归一化迎风热混合/比焓守恒流形约束 (TS_BALANCE / TR_BALANCE / H_BALANCE)。"""
        if self._tbal_constraints_checked:
            return
        self._tbal_constraints_checked = True
        net = self.network
        if (not net.thermal and not net.steam) or len(self.active_measurements) == 0:
            return
        n_nodes = len(net.nodes)
        if n_nodes < 2 or len(net.edges) == 0:
            return

        ei = np.asarray(net.edge_i, dtype=np.int64)
        ej = np.asarray(net.edge_j, dtype=np.int64)
        ok_e = (ei >= 0) & (ei < n_nodes) & (ej >= 0) & (ej < n_nodes) & (ei != ej)
        if not np.any(ok_e):
            return
        deg_node = np.bincount(ei[ok_e], minlength=n_nodes) + np.bincount(ej[ok_e], minlength=n_nodes)
        demand_arr = np.asarray(getattr(net, "demand", np.zeros(n_nodes)), dtype=np.float64)

        src_sup_nodes = np.zeros(n_nodes, dtype=bool)
        for s_attr in ("source_supply_node_pos", "source_node_pos"):
            s_arr = np.asarray(getattr(net, s_attr, ()), dtype=np.int64)
            s_arr = s_arr[(s_arr >= 0) & (s_arr < n_nodes)]
            if s_arr.size:
                src_sup_nodes[s_arr] = True
        if net.thermal and int(getattr(net, "exchanger_secondary_supply", np.empty(0)).size) > 0:
            ex_ss = np.asarray(net.exchanger_secondary_supply, dtype=np.int64)
            ex_ss = ex_ss[(ex_ss >= 0) & (ex_ss < n_nodes)]
            if ex_ss.size:
                src_sup_nodes[ex_ss] = True
        if net.thermal:
            # 显式回水模式下，回水节点与供水节点共用 TS_BALANCE 槽位，需排除负荷回水热注与换热器一次回水热注节点
            node_exp_ret = np.asarray(getattr(net, "node_explicit_return", ()), dtype=bool)
            ld_ret_all = np.asarray(getattr(net, "load_return_node_pos", ()), dtype=np.int64)
            ld_exp_ret = np.asarray(getattr(net, "load_explicit_return", ()), dtype=bool)
            if ld_ret_all.size > 0 and ld_exp_ret.size == ld_ret_all.size:
                ld_ret_exp = ld_ret_all[ld_exp_ret]
                ld_ret_exp = ld_ret_exp[(ld_ret_exp >= 0) & (ld_ret_exp < n_nodes)]
                if ld_ret_exp.size:
                    src_sup_nodes[ld_ret_exp] = True
            ex_pr_all = np.asarray(getattr(net, "exchanger_primary_return", ()), dtype=np.int64)
            if ex_pr_all.size > 0 and node_exp_ret.size == n_nodes:
                ex_pr_ok = ex_pr_all[(ex_pr_all >= 0) & (ex_pr_all < n_nodes)]
                if ex_pr_ok.size:
                    ex_pr_exp = ex_pr_ok[node_exp_ret[ex_pr_ok]]
                    if ex_pr_exp.size:
                        src_sup_nodes[ex_pr_exp] = True
            src_ret_all = np.asarray(getattr(net, "source_return_node_pos", ()), dtype=np.int64)
            if src_ret_all.size > 0 and node_exp_ret.size == n_nodes:
                src_ret_ok = src_ret_all[(src_ret_all >= 0) & (src_ret_all < n_nodes)]
                if src_ret_ok.size:
                    src_ret_exp = src_ret_ok[node_exp_ret[src_ret_ok]]
                    if src_ret_exp.size:
                        src_sup_nodes[src_ret_exp] = True

        cand_nodes_list: List[np.ndarray] = []
        cand_modes_list: List[np.ndarray] = []
        cand_mt_names: List[str] = []
        cand_mt_codes: List[int] = []

        if net.thermal:
            # 1) 供水混合守恒：非源、非换热器二次供水出口，且非零流死端叶管 (deg >= 2 或有正负荷/显式负注入取水)
            fixed_inj_arr = np.asarray(getattr(net, "fixed_injection", np.zeros(n_nodes)), dtype=np.float64)
            ts_ok = (~src_sup_nodes) & ((deg_node >= 2) | ((deg_node == 1) & ((demand_arr > 1.0e-6) | (fixed_inj_arr < -1.0e-6))))
            ts_nodes = np.flatnonzero(ts_ok)
            if ts_nodes.size:
                cand_nodes_list.append(ts_nodes)
                cand_modes_list.append(np.zeros(ts_nodes.size, dtype=np.int8))
                cand_mt_names.extend(["TS_BALANCE"] * int(ts_nodes.size))
                cand_mt_codes.extend([int(MEAS_TYPE_CODES["TS_BALANCE"])] * int(ts_nodes.size))

            # 2) 回水混合守恒：无负荷回水注入、无热源/储热回水注入、无换热器一次回水出口、非显式固定回温且度数 >= 2 的中间汇流节点
            ret_inj = np.asarray(net.node_explicit_return, dtype=bool).copy()
            ld_ret = np.asarray(getattr(net, "load_return_node_pos", ()), dtype=np.int64)
            ld_ret = ld_ret[(ld_ret >= 0) & (ld_ret < n_nodes)]
            if ld_ret.size:
                ret_inj[ld_ret] = True
            src_ret_all = np.asarray(getattr(net, "source_return_node_pos", ()), dtype=np.int64)
            if src_ret_all.size:
                src_ret = src_ret_all[(src_ret_all >= 0) & (src_ret_all < n_nodes)]
                if src_ret.size:
                    ret_inj[src_ret] = True
            ex_pr = np.asarray(getattr(net, "exchanger_primary_return", ()), dtype=np.int64)
            ex_pr = ex_pr[(ex_pr >= 0) & (ex_pr < n_nodes)]
            if ex_pr.size:
                ret_inj[ex_pr] = True
            tr_ok = (~ret_inj) & (deg_node >= 2)
            tr_nodes = np.flatnonzero(tr_ok)
            if tr_nodes.size:
                cand_nodes_list.append(tr_nodes)
                cand_modes_list.append(np.ones(tr_nodes.size, dtype=np.int8))
                cand_mt_names.extend(["TR_BALANCE"] * int(tr_nodes.size))
                cand_mt_codes.extend([int(MEAS_TYPE_CODES["TR_BALANCE"])] * int(tr_nodes.size))
        elif net.steam:
            # 蒸汽比焓混合守恒：非汽源节点，且非零流死端叶管 (deg >= 2 或有正负荷抽汽)
            h_ok = (~src_sup_nodes) & ((deg_node >= 2) | ((deg_node == 1) & (demand_arr > 1.0e-6)))
            h_nodes = np.flatnonzero(h_ok)
            if h_nodes.size:
                cand_nodes_list.append(h_nodes)
                cand_modes_list.append(np.full(h_nodes.size, 2, dtype=np.int8))
                cand_mt_names.extend(["H_BALANCE"] * int(h_nodes.size))
                cand_mt_codes.extend([int(MEAS_TYPE_CODES["H_BALANCE"])] * int(h_nodes.size))

        if not cand_nodes_list:
            return
        tb_nodes = np.concatenate(cand_nodes_list)
        tb_modes = np.concatenate(cand_modes_list)
        tb_mt_codes = np.asarray(cand_mt_codes, dtype=np.int16)
        n_tb = int(tb_nodes.size)

        act_tbl = getattr(self.active_measurements, "table", None)
        if (
            act_tbl is not None
            and int(act_tbl.idx.size) == len(self.active_measurements)
            and getattr(act_tbl, "meas_type_code", None) is not None
            and int(act_tbl.meas_type_code.size) == len(self.active_measurements)
        ):
            base_z = np.asarray(act_tbl.value, dtype=np.float64)
            base_w = np.asarray(act_tbl.weight, dtype=np.float64)
            base_mt = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
            base_st = measurement_table_status_code(act_tbl)
        else:
            base_z = np.asarray([float(m.value) for m in self.active_measurements], dtype=np.float64)
            base_w = np.asarray([float(m.weight) for m in self.active_measurements], dtype=np.float64)
            base_mt = np.asarray([int(MEAS_TYPE_CODES.get(str(m.meas_type), 0)) for m in self.active_measurements], dtype=np.int16)
            base_st = np.asarray([int(getattr(m, "status", MEAS_STATUS_NORMAL)) for m in self.active_measurements], dtype=np.int16)

        # 豁免检查：若外部测点直接由人工手写非热力守恒初值 x_model 合成（残差几乎为 0），但 x_model 违背热混合定律，则不强插紧约束
        x_model = self.initial_state(flat_start=False)
        z_model = self.evaluate(x_model)
        eq_mt_codes = tuple(
            int(MEAS_TYPE_CODES[k])
            for k in ("FLOW_BALANCE", "TS_BALANCE", "TR_BALANCE", "H_BALANCE", "PIPE_LAW", "REG_LAW")
            if k in MEAS_TYPE_CODES
        )
        pos_w_mask = (
            np.isfinite(base_w)
            & (base_w > 0.0)
            & (base_st != MEAS_STATUS_PSEUDO)
            & (~np.isin(base_mt, eq_mt_codes))
            & np.isfinite(base_z)
            & np.isfinite(z_model)
        )
        if np.count_nonzero(pos_w_mask) >= 4:
            z_obs_v = base_z[pos_w_mask]
            z_mod_v = z_model[pos_w_mask]
            w_res = np.sqrt(base_w[pos_w_mask]) * np.abs(z_obs_v - z_mod_v)
            rel_diff = np.abs(z_obs_v - z_mod_v) / np.maximum(np.abs(z_mod_v), 1.0)
            if (
                float(np.percentile(rel_diff, 65)) <= 3.0e-3
                and float(np.median(w_res)) <= 0.8
                and float(np.percentile(w_res, 75)) <= 1.5
            ):
                probe_plan = self._build_thermal_balance_plan(
                    np.arange(n_tb, dtype=np.int32), tb_nodes, tb_modes
                )
                if probe_plan is not None:
                    _, flow_m, _ = self._flow_state_arrays(x_model, need_derivative=False)
                    tb_mis = self._eval_thermal_balance_plan(x_model, flow_m, probe_plan)
                    tol_mis = 0.25 if net.steam else 0.08
                    if tb_mis.size and float(np.max(np.abs(tb_mis))) > tol_mis:
                        return

        # 物理量纲一致性均衡定权：远强于盲区伪量测且使正常定权下实测粗差杠杆率 h_ii << 1，
        # 同时按水力压力与热力状态的物理基准尺度平方比 (S_P / S_th)^2 封顶，彻底免疫未缩放固定常数权重跨场膨胀
        p_codes = [int(MEAS_TYPE_CODES[k]) for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO") if k in MEAS_TYPE_CODES]
        real_p_m = pos_w_mask & np.isin(base_mt, np.asarray(p_codes, dtype=np.int16))
        med_p_w = float(np.median(base_w[real_p_m])) if np.any(real_p_m) else 100.0
        s_scales = self.state_base_scales()
        p_ref = max(float(np.sqrt(max(float(s_scales[0]), 1.0))) if (net.steam and self.n_potential > 0) else (float(s_scales[0]) if self.n_potential > 0 else 10.0), 1.0)
        if net.steam:
            th_codes = [int(MEAS_TYPE_CODES[k]) for k in ("ENTHALPY", "H_FROM", "H_TO") if k in MEAS_TYPE_CODES]
            default_th_w = 0.01
            th_ref = max(float(s_scales[self.base_enthalpy]) if self.base_enthalpy < s_scales.size else 2800.0, 500.0)
        else:
            th_codes = [int(MEAS_TYPE_CODES[k]) for k in ("T_SUPPLY", "T_RETURN", "TEMPERATURE", "TS_FROM", "TS_TO", "TR_FROM", "TR_TO") if k in MEAS_TYPE_CODES]
            default_th_w = 16.0
            th_ref = max(float(s_scales[self.base_temperature]) if self.base_temperature < s_scales.size else 80.0, 20.0)
        real_th_m = pos_w_mask & np.isin(base_mt, np.asarray(th_codes, dtype=np.int16))
        med_th_w = float(np.median(base_w[real_th_m])) if np.any(real_th_m) else default_th_w
        dim_w_cap = max(16.0 * med_p_w * ((p_ref / th_ref) ** 2), 1.0e-2 if net.steam else 4.0)
        tb_w_scalar = float(np.clip(8.0 * med_th_w, 1.0e-2 if net.steam else 4.0, min(dim_w_cap, 200.0)))
        tb_weights = np.full(n_tb, tb_w_scalar, dtype=np.float64)

        node_dt_name = f"{net.prefix}Node"
        node_dtc = int(DEVICE_TYPE_CODES.get(node_dt_name, 0))
        node_names_tb = [str(net.node_name[int(p)]) for p in tb_nodes.tolist()]
        self._append_virtual_constraint_measurements(
            names=[f"constraint_{cand_mt_names[k].lower()}_{node_names_tb[k]}" for k in range(n_tb)],
            device_types=[node_dt_name] * n_tb,
            device_names=node_names_tb,
            meas_types=cand_mt_names,
            weights=tb_weights,
            device_type_codes=np.full(n_tb, node_dtc, dtype=np.int16),
            meas_type_codes=tb_mt_codes,
            device_pos=tb_nodes,
        )

    def _fast_constructive_observability_certificate(self) -> bool:
        """0 ms 严格充分条件构造性可观测性快检证书：
        仅当以下条件全部满足（按状态块天然满对角覆盖、零漏判风险）时返回 True：
        1. 每个活动节点均有直接压力测点覆盖；
        2. 若存在显式调节支路（n_regulated > 0），每条调节支路均有直接 FLOW/FLOW_FROM/FLOW_TO 测点覆盖；
        3. 若为热网，每个节点均有供水温度（T_SUPPLY/TEMPERATURE）与回水温度（T_RETURN）直测覆盖；
        4. 若为蒸汽网，每个节点均有流向无关的 ENTHALPY/TEMPERATURE（或非零流量负荷 HEAT）直测覆盖。
        """
        net = self.network
        n_nodes = len(net.nodes)
        if n_nodes <= 0 or self.state_count <= 0 or len(self.active_measurements) < self.state_count:
            return False
        act_tbl = getattr(self.active_measurements, "table", None)
        if (
            act_tbl is None
            or int(act_tbl.idx.size) != len(self.active_measurements)
            or getattr(act_tbl, "device_type_code", None) is None
            or getattr(act_tbl, "meas_type_code", None) is None
            or getattr(act_tbl, "device_pos", None) is None
            or int(act_tbl.device_pos.size) != int(act_tbl.idx.size)
        ):
            return False
        dt_a = np.asarray(act_tbl.device_type_code, dtype=np.int16)
        mt_a = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
        dp_a = np.asarray(act_tbl.device_pos, dtype=np.int64)
        w_a = np.asarray(act_tbl.weight, dtype=np.float64)
        v_a = np.asarray(act_tbl.valid, dtype=bool)
        ok_m = v_a & np.isfinite(w_a) & (w_a > 0.0) & (dp_a >= 0)
        if int(np.count_nonzero(ok_m)) < self.state_count:
            return False

        # 1) 全节点直接压力覆盖检查
        p_cov = np.zeros(n_nodes, dtype=bool)
        node_dtc = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Node", -2))
        src_dtcs = np.asarray(
            [int(DEVICE_TYPE_CODES[t]) for t in self._source_device_types() if t in DEVICE_TYPE_CODES],
            dtype=np.int16,
        )
        load_dtc = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Load", -2))
        mt_p = int(MEAS_TYPE_CODES.get("PRESSURE", -2))
        mt_pf = int(MEAS_TYPE_CODES.get("PRESSURE_FROM", -2))
        mt_pt = int(MEAS_TYPE_CODES.get("PRESSURE_TO", -2))

        m_np = ok_m & (dt_a == node_dtc) & (mt_a == mt_p)
        if np.any(m_np):
            nd = dp_a[m_np]
            p_cov[nd[nd < n_nodes]] = True
        if not bool(np.all(p_cov)) and src_dtcs.size > 0:
            is_src = ok_m & np.isin(dt_a, src_dtcs)
            if np.any(is_src):
                m_sp = is_src & ((mt_a == mt_p) | (mt_a == mt_pt))
                if np.any(m_sp):
                    sp = dp_a[m_sp]
                    sp = sp[sp < len(net.source_supply_node_pos)]
                    if sp.size:
                        sn = np.asarray(net.source_supply_node_pos, dtype=np.int64)[sp]
                        p_cov[sn[(sn >= 0) & (sn < n_nodes)]] = True
                m_sr = is_src & (mt_a == mt_pf)
                if np.any(m_sr):
                    sp = dp_a[m_sr]
                    sp = sp[sp < len(net.source_return_node_pos)]
                    if sp.size:
                        rn = np.asarray(net.source_return_node_pos, dtype=np.int64)[sp]
                        p_cov[rn[(rn >= 0) & (rn < n_nodes)]] = True
        if not bool(np.all(p_cov)):
            is_ld = ok_m & (dt_a == load_dtc)
            if np.any(is_ld):
                m_lp = is_ld & ((mt_a == mt_p) | (mt_a == mt_pf))
                if np.any(m_lp):
                    lp = dp_a[m_lp]
                    lp = lp[lp < len(net.load_supply_node_pos)]
                    if lp.size:
                        sn = np.asarray(net.load_supply_node_pos, dtype=np.int64)[lp]
                        p_cov[sn[(sn >= 0) & (sn < n_nodes)]] = True
                m_lr = is_ld & (mt_a == mt_pt)
                if np.any(m_lr):
                    lp = dp_a[m_lr]
                    lp = lp[lp < len(net.load_return_node_pos)]
                    if lp.size:
                        rn = np.asarray(net.load_return_node_pos, dtype=np.int64)[lp]
                        p_cov[rn[(rn >= 0) & (rn < n_nodes)]] = True
        if not bool(np.all(p_cov)):
            return False

        # 2) 全调节支路直接流量覆盖检查
        if self.n_regulated > 0:
            reg_cov = np.zeros(self.n_regulated, dtype=bool)
            edge_dtcs = np.asarray(
                [
                    int(DEVICE_TYPE_CODES[t])
                    for t in (f"{net.prefix}Pipe", f"{net.prefix}Valve", self._controller_device_type())
                    if t in DEVICE_TYPE_CODES
                ],
                dtype=np.int16,
            )
            mt_f_codes = [int(MEAS_TYPE_CODES[k]) for k in ("FLOW", "FLOW_FROM", "FLOW_TO") if k in MEAS_TYPE_CODES]
            m_ef = ok_m & np.isin(dt_a, edge_dtcs) & np.isin(mt_a, mt_f_codes)
            if np.any(m_ef):
                ep = dp_a[m_ef]
                ep = ep[ep < self.regulated_state_by_edge.size]
                if ep.size:
                    rc = self.regulated_state_by_edge[ep] - int(self.base_regulated_flow)
                    rc = rc[(rc >= 0) & (rc < self.n_regulated)]
                    if rc.size:
                        reg_cov[rc] = True
            if not bool(np.all(reg_cov)):
                return False

        # 3) 热网全节点供回水温度直测覆盖检查
        if net.thermal:
            n_t_states = int(self.base_enthalpy - self.base_temperature)
            if n_t_states > 0:
                t_cov = np.zeros(n_t_states, dtype=bool)
                mt_ts = int(MEAS_TYPE_CODES.get("T_SUPPLY", -2))
                mt_tr = int(MEAS_TYPE_CODES.get("T_RETURN", -2))
                mt_temp = int(MEAS_TYPE_CODES.get("TEMPERATURE", -2))
                m_nt_s = ok_m & (dt_a == node_dtc) & ((mt_a == mt_ts) | (mt_a == mt_temp))
                if np.any(m_nt_s):
                    nd = dp_a[m_nt_s]
                    nd = nd[nd < len(net.supply_temperature_state_by_node)]
                    if nd.size:
                        ts_st = net.supply_temperature_state_by_node[nd]
                        t_cov[ts_st[(ts_st >= 0) & (ts_st < n_t_states)]] = True
                m_nt_r = ok_m & (dt_a == node_dtc) & (mt_a == mt_tr)
                if np.any(m_nt_r):
                    nd = dp_a[m_nt_r]
                    nd = nd[nd < len(net.return_temperature_state_by_node)]
                    if nd.size:
                        tr_st = net.return_temperature_state_by_node[nd]
                        t_cov[tr_st[(tr_st >= 0) & (tr_st < n_t_states)]] = True
                if not bool(np.all(t_cov)):
                    return False

        # 4) 蒸汽网全节点流向无关直测比焓/温度覆盖检查（杜绝硬迎风翻转奇异）
        if net.steam:
            h_cov = np.zeros(n_nodes, dtype=bool)
            h_codes = [int(MEAS_TYPE_CODES[k]) for k in ("ENTHALPY", "TEMPERATURE") if k in MEAS_TYPE_CODES]
            m_nh = ok_m & (dt_a == node_dtc) & np.isin(mt_a, h_codes)
            if np.any(m_nh):
                nd = dp_a[m_nh]
                h_cov[nd[nd < n_nodes]] = True
            if not bool(np.all(h_cov)) and src_dtcs.size > 0:
                m_sh = ok_m & np.isin(dt_a, src_dtcs) & np.isin(mt_a, h_codes)
                if np.any(m_sh):
                    sp = dp_a[m_sh]
                    sp = sp[sp < len(net.source_supply_node_pos)]
                    if sp.size:
                        sn = np.asarray(net.source_supply_node_pos, dtype=np.int64)[sp]
                        h_cov[sn[(sn >= 0) & (sn < n_nodes)]] = True
            if not bool(np.all(h_cov)):
                return False

        return True

    def analyze_observability(self, *, add_pseudo: bool = True) -> ObservabilityResult:
        """可观测性分析与伪量测生成。

        混合列式下：结构匹配与伪量测生成在经典布局（仅节点势能列）中完成，保证伪量测逻辑原样复用；
        随后追加无源支路本构等式行并切换到混合布局。两种布局结构秩等价（每条无源支路多一行一列）。
        """
        if not self.prepared:
            self.prepare()
        self._last_fast_obs_cert = False
        self._last_classic_obs_pseudo_added = 0
        self._pending_fragile_h_offsets = []
        if not self._mixed_enabled():
            return self._analyze_observability_impl(add_pseudo=add_pseudo)
        # 只读诊断 (add_pseudo=False) 且尚未挂载 PIPE_LAW 时，严禁原地向 active_measurements 追加 PIPE_LAW 破坏只读语义
        if (not add_pseudo) and (not bool(self._pipe_law_checked)):
            prev_layout_ro = bool(self._layout_mixed)
            if prev_layout_ro:
                self._configure_state_layout(mixed=False)
            try:
                return self._analyze_observability_impl(add_pseudo=False)
            finally:
                if prev_layout_ro:
                    self._configure_state_layout(mixed=True)
        # 若已挂载 PIPE_LAW 且处于混合布局，二次调用时避免切回经典布局产生全零 PIPE_LAW 行
        if not (bool(self._pipe_law_checked) and bool(self._layout_mixed)):
            if self._layout_mixed:
                self._configure_state_layout(mixed=False)
            try:
                classic = self._analyze_observability_impl(add_pseudo=add_pseudo, _defer_fragile=True)
            finally:
                self._configure_state_layout(mixed=True)
            self._ensure_pipe_law_constraints()
        # 若经典布局已通过 0 ms 严格充分条件构造性证书认证且本构行已全量挂载，混合布局天然满秩，直接跳过二分图匹配复核
        if bool(self._last_fast_obs_cert):
            result = enrich_observability_transparency(
                ObservabilityResult(
                    observable=True,
                    rank=int(self.state_count),
                    state_count=int(self.state_count),
                    measurement_count=len(self.active_measurements),
                    deficiency=0,
                    singular_values=np.array([], dtype=np.float64),
                    weak_states=[],
                ),
                measurement_table=getattr(self.active_measurements, "table", None),
                pseudo_quota_max=self._effective_pseudo_quota_max(),
            )
            self.observability = result
            return result
        # 混合布局 Hall 婚姻定理复核：同支路流量量测与叶子节点流量平衡在经典布局中可形成 2x2 满非零块，
        # 掩盖盲母节点的 1 维压力平移自由度；切入混合布局消去显式零后，同支路流量行折叠至单列 q_e，
        # 二分图最大匹配可 O(nnz) 暴露该真实亏秩，沿交错增广路为未锚定势能节点补齐压力伪量测。
        _raw_prev_it_obs = self._cur_solve_iter
        prev_it_obs = 99 if _raw_prev_it_obs is None else int(_raw_prev_it_obs)
        self._cur_solve_iter = 1
        try:
            x_mix = self.initial_state()
            H_mix = self.jacobian_sparse(x_mix).copy()
            H_mix.eliminate_zeros()
            H_mix_csc = H_mix.tocsc()
            col_to_row = (
                maximum_bipartite_matching(H_mix_csc, perm_type="row")
                if H_mix_csc.nnz > 0
                else np.full(int(self.state_count), -1, dtype=np.int64)
            )
            unm_mix = np.flatnonzero(col_to_row < 0)
            _tot_cap_mix = self._effective_pseudo_cap_budget()
            used_mix = int(self._last_classic_obs_pseudo_added)
            new_mix_pseudos: List[Measurement] = []
            if unm_mix.size > 0 and add_pseudo and self.n_potential > 0:
                max_add_mix = max(0, _tot_cap_mix - used_mix)
                net = self.network
                act_tbl = getattr(self.active_measurements, "table", None)
                all_tbl = getattr(self.measurements, "table", None)
                if (
                    act_tbl is not None
                    and int(act_tbl.idx.size) == len(self.active_measurements)
                    and getattr(act_tbl, "device_pos", None) is not None
                    and getattr(act_tbl, "meas_type_code", None) is not None
                    and int(act_tbl.device_pos.size) == int(act_tbl.idx.size)
                ):
                    existing_codes = set(
                        zip(
                            act_tbl.device_type_code.tolist(),
                            act_tbl.device_pos.tolist(),
                            act_tbl.meas_type_code.tolist(),
                        )
                    )
                    existing_names: set = set()
                else:
                    existing_codes = None
                    existing_names = {
                        (str(item.device_type), str(item.device_name), str(item.meas_type))
                        for item in self.active_measurements
                    }
                if all_tbl is not None and int(all_tbl.idx.size) > 0:
                    next_idx = int(np.max(all_tbl.idx)) + 1
                    if len(self.measurements) > int(all_tbl.idx.size):
                        for tail_pos in range(int(all_tbl.idx.size), len(self.measurements)):
                            next_idx = max(next_idx, int(self.measurements[tail_pos].idx) + 1)
                else:
                    next_idx = max((int(item.idx) for item in self.measurements), default=0) + 1
                if act_tbl is not None and int(act_tbl.idx.size) > 0:
                    next_idx = max(next_idx, int(np.max(act_tbl.idx)) + 1)
                    if len(self.active_measurements) > int(act_tbl.idx.size):
                        for tail_pos in range(int(act_tbl.idx.size), len(self.active_measurements)):
                            next_idx = max(next_idx, int(self.active_measurements[tail_pos].idx) + 1)
                elif len(self.active_measurements) > 0:
                    next_idx = max(next_idx, max(int(item.idx) for item in self.active_measurements) + 1)
                p_priors, ts_priors, tr_priors, h_priors = self._propagate_measured_node_priors()
                mix_temp_spec: Optional[Dict[int, Tuple[str, int, float]]] = None
                if net.thermal:
                    mix_temp_spec = {}
                    for _p_t in range(len(net.nodes)):
                        _s_st = int(net.supply_temperature_state_by_node[_p_t])
                        if net.node_explicit_return[_p_t]:
                            _tv = float(ts_priors[_p_t]) if ts_priors is not None else float(net.node_temperature[_p_t])
                            mix_temp_spec.setdefault(_s_st, ("TEMPERATURE", _p_t, _tv))
                        else:
                            _tsv = float(ts_priors[_p_t]) if ts_priors is not None else float(net.node_supply_temperature[_p_t])
                            _trv = float(tr_priors[_p_t]) if tr_priors is not None else float(net.node_return_temperature[_p_t])
                            mix_temp_spec.setdefault(_s_st, ("T_SUPPLY", _p_t, _tsv))
                            _r_st = int(net.return_temperature_state_by_node[_p_t])
                            mix_temp_spec.setdefault(_r_st, ("T_RETURN", _p_t, _trv))
                leaf_set = set(self._dead_end_zero_injection_ties()[0].tolist())
                n_rows_cur = int(H_mix_csc.shape[0])
                row_to_col = np.full(n_rows_cur + int(unm_mix.size), -1, dtype=np.int64)
                matched_c = np.flatnonzero(col_to_row >= 0)
                if matched_c.size > 0:
                    row_to_col[col_to_row[matched_c]] = matched_c
                new_mix_pseudos: List[Measurement] = []
                for u_col in unm_mix.tolist():
                    if len(new_mix_pseudos) >= max_add_mix or int(col_to_row[u_col]) >= 0:
                        continue
                    prev_step: Dict[int, Tuple[int, int]] = {}
                    vis_cols = {int(u_col)}
                    vis_rows: set = set()
                    from collections import deque
                    bfs_q = deque((int(u_col),))
                    pot_cands_nonleaf: List[int] = []
                    pot_cands_leaf: List[int] = []
                    if int(u_col) < self.n_potential:
                        (pot_cands_leaf if int(u_col) in leaf_set else pot_cands_nonleaf).append(int(u_col))
                    while bfs_q and not pot_cands_nonleaf:
                        cur_c = bfs_q.popleft()
                        if cur_c >= H_mix_csc.shape[1]:
                            continue
                        inc_rows = H_mix_csc.indices[H_mix_csc.indptr[cur_c] : H_mix_csc.indptr[cur_c + 1]]
                        for r_i in inc_rows.tolist():
                            r_int = int(r_i)
                            if r_int in vis_rows:
                                continue
                            vis_rows.add(r_int)
                            mc = int(row_to_col[r_int])
                            if mc < 0 or mc in vis_cols:
                                continue
                            vis_cols.add(mc)
                            prev_step[mc] = (cur_c, r_int)
                            if mc < self.n_potential:
                                if mc in leaf_set:
                                    pot_cands_leaf.append(mc)
                                else:
                                    pot_cands_nonleaf.append(mc)
                            bfs_q.append(mc)
                    # 优先沿交错增广树选择压势列（非叶优先，叶节点次之）；
                    # 若交错树上无可用压势候选（例如压势已满覆盖，仅余被动流量/温度/比焓孤立分量），
                    # 允许回落至未匹配列自身 u_col 及交错树可达非压势列补充极弱伪量测，彻底消除混合流残余缺秩。
                    non_pot_cands: List[int] = [int(u_col)] if int(u_col) >= self.n_potential else []
                    for _vc in vis_cols:
                        if int(_vc) >= self.n_potential and int(_vc) != int(u_col):
                            non_pot_cands.append(int(_vc))
                    chosen_col = -1
                    chosen_cand: Optional[Measurement] = None
                    for cand_col in (*pot_cands_nonleaf, *pot_cands_leaf, *non_pot_cands):
                        cand = self._build_pseudo_measurement_for_state_col(
                            int(cand_col),
                            next_idx,
                            existing_names,
                            temp_state_to_spec=mix_temp_spec,
                            pressure_priors=p_priors,
                            enthalpy_priors=h_priors,
                        )
                        if cand is None:
                            continue
                        if existing_codes is not None:
                            ck = (int(cand.device_type_code), int(cand.device_pos), int(cand.meas_type_code))
                            if ck in existing_codes:
                                continue
                            existing_codes.add(ck)
                        else:
                            existing_names.add((str(cand.device_type), str(cand.device_name), str(cand.meas_type)))
                        chosen_col = int(cand_col)
                        chosen_cand = cand
                        break
                    if chosen_cand is not None and chosen_col >= 0:
                        new_row_id = n_rows_cur + len(new_mix_pseudos)
                        new_mix_pseudos.append(chosen_cand)
                        next_idx += 1
                        # 沿交错增广路翻转匹配边，保证后续未匹配列的增广搜索严格基于更新后的最大匹配
                        cur_flip = chosen_col
                        next_row_for_flip = new_row_id
                        while cur_flip in prev_step:
                            p_col, via_row = prev_step[cur_flip]
                            col_to_row[cur_flip] = next_row_for_flip
                            row_to_col[next_row_for_flip] = cur_flip
                            next_row_for_flip = via_row
                            cur_flip = p_col
                        col_to_row[cur_flip] = next_row_for_flip
                        row_to_col[next_row_for_flip] = cur_flip
                if new_mix_pseudos:
                    self.measurements.extend(new_mix_pseudos)
                    self.active_measurements.extend(new_mix_pseudos)
                    self._rebuild_measurement_groups()
                    H_mix = self.jacobian_sparse(self.initial_state())
            rem_budget_anch_mix = max(0, _tot_cap_mix - used_mix - len(new_mix_pseudos))
            unanch_mix, added_mix_anch = self._ensure_potential_island_anchors(
                H_mix,
                add_pseudo=add_pseudo,
                max_add_budget=rem_budget_anch_mix,
            )
            rem_unanch_mix = unanch_mix
            if added_mix_anch:
                H_mix = self.jacobian_sparse(self.initial_state())
                if len(added_mix_anch) < len(unanch_mix):
                    rem_unanch_mix = unanchored_potential_island_state_indices(
                        H_mix,
                        int(self.n_potential),
                        base_passive_flow=int(getattr(self, "base_passive_flow", self.n_potential)),
                        base_thermal=int(getattr(self, "base_supply_temperature", int(self.state_count))),
                    )
                else:
                    rem_unanch_mix = []
            # 预防性蒸汽防翻转极弱比焓先验排在全部真实结构与代数缺秩（含混合布局阶段 3）之后，仅消费剩余配额
            pending_frag_offsets = list(self._pending_fragile_h_offsets or ())
            self._pending_fragile_h_offsets = []
            rem_budget_frag_mix = max(0, _tot_cap_mix - used_mix - len(new_mix_pseudos) - len(added_mix_anch))
            if add_pseudo and pending_frag_offsets and rem_budget_frag_mix > 0 and self.network.steam:
                _act_tbl_fg = getattr(self.active_measurements, "table", None)
                _all_tbl_fg = getattr(self.measurements, "table", None)
                if (
                    _act_tbl_fg is not None
                    and int(_act_tbl_fg.idx.size) == len(self.active_measurements)
                    and getattr(_act_tbl_fg, "device_pos", None) is not None
                    and getattr(_act_tbl_fg, "meas_type_code", None) is not None
                    and int(_act_tbl_fg.device_pos.size) == int(_act_tbl_fg.idx.size)
                ):
                    _ex_codes_fg = set(
                        zip(
                            _act_tbl_fg.device_type_code.tolist(),
                            _act_tbl_fg.device_pos.tolist(),
                            _act_tbl_fg.meas_type_code.tolist(),
                        )
                    )
                    _ex_names_fg: set = set()
                else:
                    _ex_codes_fg = None
                    _ex_names_fg = {
                        (str(item.device_type), str(item.device_name), str(item.meas_type))
                        for item in self.active_measurements
                    }
                _next_idx_fg = (
                    (int(np.max(_all_tbl_fg.idx)) + 1)
                    if (_all_tbl_fg is not None and int(_all_tbl_fg.idx.size) > 0)
                    else (max((int(item.idx) for item in self.measurements), default=0) + 1)
                )
                if _act_tbl_fg is not None and int(_act_tbl_fg.idx.size) > 0:
                    _next_idx_fg = max(_next_idx_fg, int(np.max(_act_tbl_fg.idx)) + 1)
                _p_pr_fg, _, _, _h_pr_fg = self._propagate_measured_node_priors()
                _frag_mix_new: List[Measurement] = []
                for _off_h in pending_frag_offsets:
                    if len(_frag_mix_new) >= rem_budget_frag_mix:
                        break
                    _cand_fg = self._build_pseudo_measurement_for_state_col(
                        int(self.base_enthalpy) + int(_off_h),
                        _next_idx_fg,
                        _ex_names_fg,
                        temp_state_to_spec=None,
                        pressure_priors=_p_pr_fg,
                        enthalpy_priors=_h_pr_fg,
                    )
                    if _cand_fg is None:
                        continue
                    if _ex_codes_fg is not None:
                        _ck_fg = (int(_cand_fg.device_type_code), int(_cand_fg.device_pos), int(_cand_fg.meas_type_code))
                        if _ck_fg in _ex_codes_fg:
                            continue
                        _ex_codes_fg.add(_ck_fg)
                    else:
                        _ex_names_fg.add((str(_cand_fg.device_type), str(_cand_fg.device_name), str(_cand_fg.meas_type)))
                    _cand_fg.weight = min(float(_cand_fg.weight), 1.0e-7)
                    _frag_mix_new.append(_cand_fg)
                    _next_idx_fg += 1
                if _frag_mix_new:
                    self.measurements.extend(_frag_mix_new)
                    self.active_measurements.extend(_frag_mix_new)
                    self._rebuild_measurement_groups()
                    H_mix = self.jacobian_sparse(self.initial_state())
            result = self._observability_result(H_mix)
            if rem_unanch_mix and result.observable:
                def_u = len(rem_unanch_mix)
                result = ObservabilityResult(
                    False,
                    max(0, int(self.state_count) - def_u),
                    int(self.state_count),
                    int(H_mix.shape[0]),
                    def_u,
                    result.singular_values,
                    [(int(c), 0.0) for c in rem_unanch_mix[:10]],
                )
        finally:
            self._cur_solve_iter = prev_it_obs
        self.observability = enrich_observability_transparency(
            result,
            measurement_table=getattr(self.active_measurements, "table", None),
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )
        return result

    def _ensure_potential_island_anchors(
        self,
        H,
        *,
        add_pseudo: bool,
        max_add_budget: Optional[int] = None,
    ) -> Tuple[List[int], List[Measurement]]:
        """检测并锚定流体量测图中的零行和失锚势能连通分量（消除纯压差闭环的结构满匹配/代数缺秩）。"""
        if self.n_potential <= 0 or H is None:
            return [], []
        bpf = int(getattr(self, "base_passive_flow", self.n_potential)) if self._mixed_active() else None
        bth = int(getattr(self, "base_supply_temperature", int(self.state_count))) if self._mixed_active() else None
        unanch_cols = unanchored_potential_island_state_indices(
            H,
            int(self.n_potential),
            base_passive_flow=bpf,
            base_thermal=bth,
        )
        if not unanch_cols or not add_pseudo:
            return unanch_cols, []

        if max_add_budget is not None:
            max_add_u = max(0, int(max_add_budget))
        else:
            max_add_u = self._effective_pseudo_cap_budget()
        if max_add_u <= 0:
            return unanch_cols, []
        act_tbl = getattr(self.active_measurements, "table", None)
        all_tbl = getattr(self.measurements, "table", None)
        if (
            act_tbl is not None
            and int(act_tbl.idx.size) == len(self.active_measurements)
            and getattr(act_tbl, "device_pos", None) is not None
            and getattr(act_tbl, "meas_type_code", None) is not None
            and int(act_tbl.device_pos.size) == int(act_tbl.idx.size)
        ):
            _v_act_u = np.asarray(act_tbl.valid, dtype=bool)
            _w_act_u = np.asarray(act_tbl.weight, dtype=np.float64)
            _ok_act_u = _v_act_u & np.isfinite(_w_act_u) & (_w_act_u > 0.0)
            existing_codes: Optional[set] = set(
                zip(
                    act_tbl.device_type_code[_ok_act_u].tolist(),
                    act_tbl.device_pos[_ok_act_u].tolist(),
                    act_tbl.meas_type_code[_ok_act_u].tolist(),
                )
            )
            existing_names: set = set()
        else:
            existing_codes = None
            existing_names = {
                (str(item.device_type), str(item.device_name), str(item.meas_type))
                for item in self.active_measurements
                if bool(getattr(item, "valid", True))
                and math.isfinite(float(getattr(item, "weight", 0.0)))
                and float(getattr(item, "weight", 0.0)) > 0.0
            }
        if all_tbl is not None and int(all_tbl.idx.size) > 0:
            next_idx = int(np.max(all_tbl.idx)) + 1
            if len(self.measurements) > int(all_tbl.idx.size):
                for tail_pos in range(int(all_tbl.idx.size), len(self.measurements)):
                    next_idx = max(next_idx, int(self.measurements[tail_pos].idx) + 1)
        else:
            next_idx = max((int(item.idx) for item in self.measurements), default=0) + 1
        if act_tbl is not None and int(act_tbl.idx.size) > 0:
            next_idx = max(next_idx, int(np.max(act_tbl.idx)) + 1)
            if len(self.active_measurements) > int(act_tbl.idx.size):
                for tail_pos in range(int(act_tbl.idx.size), len(self.active_measurements)):
                    next_idx = max(next_idx, int(self.active_measurements[tail_pos].idx) + 1)
        elif len(self.active_measurements) > 0:
            next_idx = max(next_idx, max(int(item.idx) for item in self.active_measurements) + 1)

        p_priors, _, _, _ = self._propagate_measured_node_priors()
        added_anch: List[Measurement] = []
        for u_col in unanch_cols:
            if len(added_anch) >= max_add_u:
                break
            cand = self._build_pseudo_measurement_for_state_col(
                int(u_col),
                next_idx,
                existing_names,
                pressure_priors=p_priors,
            )
            if cand is None:
                continue
            if existing_codes is not None:
                ck = (int(cand.device_type_code), int(cand.device_pos), int(cand.meas_type_code))
                if ck in existing_codes:
                    continue
                existing_codes.add(ck)
            else:
                existing_names.add((str(cand.device_type), str(cand.device_name), str(cand.meas_type)))
            added_anch.append(cand)
            next_idx += 1
        if added_anch:
            self.measurements.extend(added_anch)
            self.active_measurements.extend(added_anch)
            self._rebuild_measurement_groups()
        return unanch_cols, added_anch

    def _analyze_observability_impl(self, *, add_pseudo: bool = True, _defer_fragile: bool = False) -> ObservabilityResult:
        # 0 ms 严格充分条件构造性可观测性快检：全状态直测覆写完备时，挂载完物理守恒约束后直接认证可观测，跳过全网二分图匹配
        if self._fast_constructive_observability_certificate():
            if add_pseudo:
                self._ensure_zero_injection_flow_balance_constraints()
                self._ensure_regulated_edge_constraints()
                self._ensure_thermal_mixing_balance_constraints()
            self._last_fast_obs_cert = True
            fast_res = enrich_observability_transparency(
                ObservabilityResult(
                    observable=True,
                    rank=int(self.state_count),
                    state_count=int(self.state_count),
                    measurement_count=len(self.active_measurements),
                    deficiency=0,
                    singular_values=np.array([], dtype=np.float64),
                    weak_states=[],
                ),
                measurement_table=getattr(self.active_measurements, "table", None),
                pseudo_quota_max=self._effective_pseudo_quota_max(),
            )
            self.observability = fast_res
            return fast_res
        self._last_fast_obs_cert = False
        x = self.initial_state()
        # 在挂载零注入约束前，先基于纯外部真实量测检查显式受控支路是否缺乏直接流量测点支撑（仅靠 1e-10 热损导数）
        weak_reg_cols = np.empty(0, dtype=np.int64)
        fragile_upwind_h_cols = np.empty(0, dtype=np.int64)
        max_add = self._effective_pseudo_cap_budget()
        if add_pseudo and self.n_regulated > 0:
            H_ext = self.jacobian_sparse(x)
            state_scales = self.state_base_scales()
            reg_cols = np.arange(self.base_regulated_flow, self.end_regulated_flow, dtype=np.int64)
            H_ext_csc = H_ext.tocsc()
            weak_list = []
            for rc in reg_cols.tolist():
                c_slice = H_ext_csc.data[H_ext_csc.indptr[rc] : H_ext_csc.indptr[rc + 1]]
                col_norm_pu = float(np.linalg.norm(c_slice)) * float(state_scales[rc]) if c_slice.size else 0.0
                if col_norm_pu < 1e-2:
                    weak_list.append(rc)
            if weak_list:
                weak_reg_cols = np.asarray(weak_list, dtype=np.int64)

        # 蒸汽管网硬迎风防翻转盲区锚定：识别缺乏节点/源/荷流向无关直接热力测点支撑的比焓状态列，
        # 避免平启动 flow=0 默认首端上游掩盖纯汇点盲区，导致收敛流向反转后比焓列退化为全零奇异列
        if add_pseudo and max_add > 0 and self.network.steam and self.state_count > self.base_enthalpy:
            net_s = self.network
            n_nodes_s = len(net_s.nodes)
            direct_h_anchored = np.zeros(n_nodes_s, dtype=bool)
            h_mt_codes = {int(MEAS_TYPE_CODES[k]) for k in ("ENTHALPY", "TEMPERATURE") if k in MEAS_TYPE_CODES}
            heat_mt_code = int(MEAS_TYPE_CODES.get("HEAT", -1))
            node_dtc_s = int(DEVICE_TYPE_CODES.get(f"{net_s.prefix}Node", -2))
            src_dt_names_s = set(self._source_device_types())
            src_dt_codes_s = [int(DEVICE_TYPE_CODES[dn]) for dn in src_dt_names_s if dn in DEVICE_TYPE_CODES]
            ld_dtc_s = int(DEVICE_TYPE_CODES.get(f"{net_s.prefix}Load", -2))
            act_tbl_s = getattr(self.active_measurements, "table", None)
            if (
                act_tbl_s is not None
                and int(act_tbl_s.idx.size) == len(self.active_measurements)
                and getattr(act_tbl_s, "device_pos", None) is not None
                and getattr(act_tbl_s, "meas_type_code", None) is not None
            ):
                dt_a = np.asarray(act_tbl_s.device_type_code, dtype=np.int16)
                mt_a = np.asarray(act_tbl_s.meas_type_code, dtype=np.int16)
                dp_a = np.asarray(act_tbl_s.device_pos, dtype=np.int64)
                w_a = np.asarray(act_tbl_s.weight, dtype=np.float64)
                v_a = np.asarray(act_tbl_s.valid, dtype=bool)
                ok_m = v_a & np.isfinite(w_a) & (w_a > 0.0) & (dp_a >= 0)
                is_ht = np.isin(mt_a, list(h_mt_codes))
                nd_pos = dp_a[ok_m & (dt_a == node_dtc_s) & is_ht]
                nd_pos = nd_pos[nd_pos < n_nodes_s]
                if nd_pos.size:
                    direct_h_anchored[nd_pos] = True
                sr_pos = dp_a[ok_m & np.isin(dt_a, src_dt_codes_s) & is_ht] if src_dt_codes_s else np.empty(0, dtype=np.int64)
                sr_pos = sr_pos[sr_pos < len(net_s.source_supply_node_pos)]
                if sr_pos.size:
                    s_nd = np.asarray(net_s.source_supply_node_pos, dtype=np.int64)[sr_pos]
                    direct_h_anchored[s_nd[(s_nd >= 0) & (s_nd < n_nodes_s)]] = True
                ld_mask = ok_m & (dt_a == ld_dtc_s) & (is_ht | (mt_a == heat_mt_code))
                for r_i in np.flatnonzero(ld_mask).tolist():
                    lp = int(dp_a[r_i])
                    if 0 <= lp < len(net_s.load_supply_node_pos):
                        if int(mt_a[r_i]) == heat_mt_code and abs(float(net_s.load_flow_set[lp])) <= 1e-9:
                            continue
                        l_nd = int(net_s.load_supply_node_pos[lp])
                        if 0 <= l_nd < n_nodes_s:
                            direct_h_anchored[l_nd] = True
            else:
                for m_it in self.active_measurements:
                    if not getattr(m_it, "valid", True) or float(getattr(m_it, "weight", 0.0)) <= 0.0:
                        continue
                    dt_s = str(m_it.device_type)
                    mt_s = str(m_it.meas_type)
                    pos_i = int(getattr(m_it, "device_pos", -1))
                    if dt_s == f"{net_s.prefix}Node" and mt_s in ("ENTHALPY", "TEMPERATURE") and 0 <= pos_i < n_nodes_s:
                        direct_h_anchored[pos_i] = True
                    elif dt_s in src_dt_names_s and mt_s in ("ENTHALPY", "TEMPERATURE") and 0 <= pos_i < len(net_s.source_supply_node_pos):
                        s_nd = int(net_s.source_supply_node_pos[pos_i])
                        if 0 <= s_nd < n_nodes_s:
                            direct_h_anchored[s_nd] = True
                    elif dt_s == f"{net_s.prefix}Load" and pos_i >= 0 and pos_i < len(net_s.load_supply_node_pos):
                        if mt_s in ("ENTHALPY", "TEMPERATURE") or (mt_s == "HEAT" and abs(float(net_s.load_flow_set[pos_i])) > 1e-9):
                            l_nd = int(net_s.load_supply_node_pos[pos_i])
                            if 0 <= l_nd < n_nodes_s:
                                direct_h_anchored[l_nd] = True
            unanchored_nodes = np.flatnonzero(~direct_h_anchored)
            if unanchored_nodes.size > 0:
                fragile_upwind_h_cols = (self.base_enthalpy + unanchored_nodes).astype(np.int64)

        if add_pseudo:
            self._ensure_zero_injection_flow_balance_constraints()
            self._ensure_regulated_edge_constraints()
            self._ensure_thermal_mixing_balance_constraints()
        H = self.jacobian_sparse(x)
        result = self._observability_result(H)

        # 热网/蒸汽网水力势能防寄生锚定校验：屏蔽热力量测行对压力势能列的流向/温差依赖寄生导数，
        # 防止初值点微弱逆流或温降导数掩盖无压测水力孤岛，导致迭代顺流或等压后压力列退化亏秩
        unanchored_pot_cols = np.empty(0, dtype=np.int64)
        if add_pseudo and max_add > 0 and (self.network.thermal or self.network.steam) and self.n_potential > 0 and H.nnz > 0:
            thermal_mt_codes = [
                int(MEAS_TYPE_CODES[k])
                for k in (
                    "TEMPERATURE", "T_SUPPLY", "T_RETURN", "T_FROM", "T_TO",
                    "TS_FROM", "TS_TO", "TR_FROM", "TR_TO",
                    "ENTHALPY", "H_FROM", "H_TO", "HEAT",
                    "TS_BALANCE", "TR_BALANCE", "H_BALANCE",
                )
                if k in MEAS_TYPE_CODES
            ]
            act_tbl_h = getattr(self.active_measurements, "table", None)
            if (
                act_tbl_h is not None
                and int(act_tbl_h.idx.size) == H.shape[0]
                and getattr(act_tbl_h, "meas_type_code", None) is not None
            ):
                mt_h = np.asarray(act_tbl_h.meas_type_code, dtype=np.int16)
                is_th_row = np.isin(mt_h, thermal_mt_codes)
            else:
                th_names = {
                    "TEMPERATURE", "T_SUPPLY", "T_RETURN", "T_FROM", "T_TO",
                    "TS_FROM", "TS_TO", "TR_FROM", "TR_TO",
                    "ENTHALPY", "H_FROM", "H_TO", "HEAT",
                    "TS_BALANCE", "TR_BALANCE", "H_BALANCE",
                }
                is_th_row = np.asarray(
                    [str(getattr(m_it, "meas_type", "")) in th_names for m_it in self.active_measurements],
                    dtype=bool,
                )
            if bool(np.any(is_th_row)):
                H_hyd = H.tocsr(copy=True)
                row_nnz = np.diff(H_hyd.indptr)
                row_of_entry = np.repeat(np.arange(H_hyd.shape[0], dtype=np.int64), row_nnz)
                kill_parasitic = is_th_row[row_of_entry] & (H_hyd.indices < self.n_potential)
                if bool(np.any(kill_parasitic)):
                    H_hyd.data[kill_parasitic] = 0.0
                    H_hyd.eliminate_zeros()
                hyd_match_cols = maximum_bipartite_matching(H_hyd, perm_type="row")
                unanchored_pot_cols = np.flatnonzero(hyd_match_cols[: self.n_potential] < 0).astype(np.int64)

        # 早退之前先探测经典布局零行和失锚势能孤岛（防止大网结构满匹配或 add_pseudo=False 截胡漏检）
        unanch_cl_pre = (
            unanchored_potential_island_state_indices(H, int(self.n_potential))
            if self.n_potential > 0
            else []
        )
        if not add_pseudo:
            if unanch_cl_pre and result.observable:
                def_cl_pre = len(unanch_cl_pre)
                result = ObservabilityResult(
                    False,
                    max(0, int(self.state_count) - def_cl_pre),
                    int(self.state_count),
                    int(H.shape[0]),
                    def_cl_pre,
                    result.singular_values,
                    [(int(c), 0.0) for c in unanch_cl_pre[:10]],
                )
            self.observability = enrich_observability_transparency(
                result,
                measurement_table=getattr(self.active_measurements, "table", None),
                pseudo_quota_max=self._effective_pseudo_quota_max(),
            )
            return result

        if (
            result.observable
            and weak_reg_cols.size == 0
            and fragile_upwind_h_cols.size == 0
            and unanchored_pot_cols.size == 0
            and not unanch_cl_pre
        ):
            self.observability = enrich_observability_transparency(
                result,
                measurement_table=getattr(self.active_measurements, "table", None),
                pseudo_quota_max=self._effective_pseudo_quota_max(),
            )
            return result

        added = 0
        # 1. O(nnz) 二分图最大匹配一次性定位全部结构亏秩列并定向批量补齐，彻底消除 O(N^2) 重建 H 瓶颈
        H_nz = H.copy()
        H_nz.eliminate_zeros()
        match_cols = maximum_bipartite_matching(H_nz, perm_type="row")
        unmatched_cols = np.flatnonzero(match_cols < 0)
        extra_unmatched = [arr for arr in (weak_reg_cols, unanchored_pot_cols) if arr.size > 0]
        if extra_unmatched:
            unmatched_cols = np.unique(np.concatenate([unmatched_cols, *extra_unmatched]))
        primary_unmatched_set = set(unmatched_cols.tolist())
        fragile_only_cols = (
            np.asarray([c for c in fragile_upwind_h_cols.tolist() if c not in primary_unmatched_set], dtype=np.int64)
            if fragile_upwind_h_cols.size > 0
            else np.empty(0, dtype=np.int64)
        )

        if unmatched_cols.size > 0 and max_add > 0:
            net = self.network
            act_tbl = getattr(self.active_measurements, "table", None)
            all_tbl = getattr(self.measurements, "table", None)
            if (
                act_tbl is not None
                and int(act_tbl.idx.size) == len(self.active_measurements)
                and getattr(act_tbl, "device_pos", None) is not None
                and getattr(act_tbl, "meas_type_code", None) is not None
                and int(act_tbl.device_pos.size) == int(act_tbl.idx.size)
            ):
                # 零对象表级去重：用 (dt_code, device_pos, mt_code) 整型三元组替代物化全表对象
                existing_codes = set(
                    zip(
                        act_tbl.device_type_code.tolist(),
                        act_tbl.device_pos.tolist(),
                        act_tbl.meas_type_code.tolist(),
                    )
                )
                existing: set = set()
            else:
                existing_codes = None
                existing = {
                    (str(item.device_type), str(item.device_name), str(item.meas_type))
                    for item in self.active_measurements
                }
            if all_tbl is not None and int(all_tbl.idx.size) > 0:
                next_idx = int(np.max(all_tbl.idx)) + 1
                if len(self.measurements) > int(all_tbl.idx.size):
                    for tail_pos in range(int(all_tbl.idx.size), len(self.measurements)):
                        next_idx = max(next_idx, int(self.measurements[tail_pos].idx) + 1)
            else:
                next_idx = max((int(item.idx) for item in self.measurements), default=0) + 1
            p_priors, ts_priors, tr_priors, h_priors = self._propagate_measured_node_priors()
            temp_state_to_spec: Optional[Dict[int, Tuple[str, int, float]]] = None
            if net.thermal:
                temp_state_to_spec = {}
                for pos in range(len(net.nodes)):
                    s_st = int(net.supply_temperature_state_by_node[pos])
                    if net.node_explicit_return[pos]:
                        t_v = float(ts_priors[pos]) if ts_priors is not None else float(net.node_temperature[pos])
                        temp_state_to_spec.setdefault(s_st, ("TEMPERATURE", pos, t_v))
                    else:
                        ts_v = float(ts_priors[pos]) if ts_priors is not None else float(net.node_supply_temperature[pos])
                        tr_v = float(tr_priors[pos]) if tr_priors is not None else float(net.node_return_temperature[pos])
                        temp_state_to_spec.setdefault(s_st, ("T_SUPPLY", pos, ts_v))
                        r_st = int(net.return_temperature_state_by_node[pos])
                        temp_state_to_spec.setdefault(r_st, ("T_RETURN", pos, tr_v))

            # 收集已受热混合守恒方程覆盖的热/汽状态列：在平启动 q=0 时因零流平滑门控失活而暂未匹配，
            # 补充弱保秩先验（对热网取 1e-4 既比热混合权低 4 个量级保证零偏差，又防止微流叶节点倒流脱锚时的百倍杠杆温漂；
            # 对蒸汽低权比焓仍按 1e-7 保秩防压制）
            tbal_plan_obs = self._get_compiled_meas_plan(self.active_measurements).get("tbal_plan")
            tbal_covered_cols = (
                set(int(c) for c in np.asarray(tbal_plan_obs["self_col"], dtype=np.int64).tolist())
                if (tbal_plan_obs is not None and "self_col" in tbal_plan_obs)
                else set()
            )
            tbal_pseudo_cap = 1.0e-4 if net.thermal else 1.0e-7

            new_pseudos: List[Measurement] = []
            for col in unmatched_cols.tolist():
                if added >= max_add:
                    break
                cand = self._build_pseudo_measurement_for_state_col(
                    int(col),
                    next_idx,
                    existing,
                    temp_state_to_spec=temp_state_to_spec,
                    pressure_priors=p_priors,
                    enthalpy_priors=h_priors,
                )
                if cand is None:
                    continue
                if int(col) in tbal_covered_cols:
                    cand.weight = min(float(cand.weight), tbal_pseudo_cap)
                if existing_codes is not None:
                    ck = (int(cand.device_type_code), int(cand.device_pos), int(cand.meas_type_code))
                    if ck in existing_codes:
                        continue
                    existing_codes.add(ck)
                else:
                    existing.add((str(cand.device_type), str(cand.device_name), str(cand.meas_type)))
                new_pseudos.append(cand)
                next_idx += 1
                added += 1

            if new_pseudos:
                self.measurements.extend(new_pseudos)
                self.active_measurements.extend(new_pseudos)
                self._rebuild_measurement_groups()
                H = self.jacobian_sparse(x)
                result = self._observability_result(H)

        # 1b. 检测并锚定经典布局中的纯压差零行和失锚势能连通分量（结构满匹配但代数缺秩的闭环孤岛），共享剩余配额
        unanch_cl, added_cl_anch = self._ensure_potential_island_anchors(
            H,
            add_pseudo=add_pseudo,
            max_add_budget=max(0, max_add - added),
        )
        rem_unanch_cl = unanch_cl
        if added_cl_anch:
            added += len(added_cl_anch)
            H = self.jacobian_sparse(x)
            if len(added_cl_anch) < len(unanch_cl):
                rem_unanch_cl = unanchored_potential_island_state_indices(H, int(self.n_potential))
            else:
                rem_unanch_cl = []
            result = self._observability_result(H)
        if rem_unanch_cl and result.observable:
            def_cl_u = len(rem_unanch_cl)
            result = ObservabilityResult(
                False,
                max(0, int(self.state_count) - def_cl_u),
                int(self.state_count),
                int(H.shape[0]),
                def_cl_u,
                result.singular_values,
                [(int(c), 0.0) for c in rem_unanch_cl[:10]],
            )

        # 2. 若小规模模型仍存在数值相关性导致的残余秩亏（结构满秩但数值欠定），做少量回退补齐
        if not result.observable and added < max_add and max(H.shape) <= 300:
            current_rank = result.rank
            for candidate in self._pseudo_candidates():
                trial = MeasurementList([*self.active_measurements, candidate])
                trial_H = self.jacobian_sparse(x, trial)
                rank = self._rank(trial_H)
                if rank <= current_rank:
                    continue
                self.measurements.append(candidate)
                self.active_measurements.append(candidate)
                current_rank = rank
                added += 1
                if current_rank == self.state_count or added >= max_add:
                    break
            self._rebuild_measurement_groups()
            H = self.jacobian_sparse(x)
            result = self._observability_result(H)

        # 3. 预防性蒸汽防翻转极弱比焓先验：严格排在真实结构/代数缺秩（阶段 1b/2）之后，仅消费剩余配额；
        # 若后续切入混合布局，则延迟到混合布局阶段 3 之后再消费剩余配额，严禁挤占真实缺秩预算。
        if fragile_only_cols.size > 0 and add_pseudo:
            if _defer_fragile:
                self._pending_fragile_h_offsets = [
                    int(c) - int(self.base_enthalpy) for c in fragile_only_cols.tolist() if int(c) >= int(self.base_enthalpy)
                ]
            elif added < max_add:
                act_tbl_fg = getattr(self.active_measurements, "table", None)
                all_tbl_fg = getattr(self.measurements, "table", None)
                if (
                    act_tbl_fg is not None
                    and int(act_tbl_fg.idx.size) == len(self.active_measurements)
                    and getattr(act_tbl_fg, "device_pos", None) is not None
                    and getattr(act_tbl_fg, "meas_type_code", None) is not None
                    and int(act_tbl_fg.device_pos.size) == int(act_tbl_fg.idx.size)
                ):
                    ex_codes_fg = set(
                        zip(
                            act_tbl_fg.device_type_code.tolist(),
                            act_tbl_fg.device_pos.tolist(),
                            act_tbl_fg.meas_type_code.tolist(),
                        )
                    )
                    ex_names_fg: set = set()
                else:
                    ex_codes_fg = None
                    ex_names_fg = {
                        (str(item.device_type), str(item.device_name), str(item.meas_type))
                        for item in self.active_measurements
                    }
                next_idx_fg = (
                    (int(np.max(all_tbl_fg.idx)) + 1)
                    if (all_tbl_fg is not None and int(all_tbl_fg.idx.size) > 0)
                    else (max((int(item.idx) for item in self.measurements), default=0) + 1)
                )
                if act_tbl_fg is not None and int(act_tbl_fg.idx.size) > 0:
                    next_idx_fg = max(next_idx_fg, int(np.max(act_tbl_fg.idx)) + 1)
                p_pr_fg, _, _, h_pr_fg = self._propagate_measured_node_priors()
                frag_pseudos: List[Measurement] = []
                for col in fragile_only_cols.tolist():
                    if added >= max_add:
                        break
                    cand_fg = self._build_pseudo_measurement_for_state_col(
                        int(col),
                        next_idx_fg,
                        ex_names_fg,
                        temp_state_to_spec=None,
                        pressure_priors=p_pr_fg,
                        enthalpy_priors=h_pr_fg,
                    )
                    if cand_fg is None:
                        continue
                    if ex_codes_fg is not None:
                        ck_fg = (int(cand_fg.device_type_code), int(cand_fg.device_pos), int(cand_fg.meas_type_code))
                        if ck_fg in ex_codes_fg:
                            continue
                        ex_codes_fg.add(ck_fg)
                    else:
                        ex_names_fg.add((str(cand_fg.device_type), str(cand_fg.device_name), str(cand_fg.meas_type)))
                    cand_fg.weight = min(float(cand_fg.weight), 1.0e-7)
                    frag_pseudos.append(cand_fg)
                    next_idx_fg += 1
                    added += 1
                if frag_pseudos:
                    self.measurements.extend(frag_pseudos)
                    self.active_measurements.extend(frag_pseudos)
                    self._rebuild_measurement_groups()
                    H = self.jacobian_sparse(x)
                    result = self._observability_result(H)

        self._last_classic_obs_pseudo_added = int(added)
        self.observability = enrich_observability_transparency(
            result,
            measurement_table=getattr(self.active_measurements, "table", None),
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )
        return result

    def state_base_scales(self) -> np.ndarray:
        """构造流体状态向量的物理特征基准向量 D_x（用于求解空间内生无量纲标幺化，外部输入输出保持有名值不变）。"""
        cached = self._cached_state_base_scales
        net = self.network
        cache_key = (id(net), int(self.state_count))
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        scales = np.ones(int(self.state_count), dtype=np.float64)
        if self.state_count <= 0:
            self._cached_state_base_scales = (cache_key, scales)
            return scales

        # 1. 节点压力势能基准：p_base^potential_power（使势能标幺值归一化至 O(1)）
        if self.n_potential > 0:
            orig_p_s = self._orig_node_pressure
            p_vals = np.asarray(orig_p_s if (orig_p_s is not None and orig_p_s.size == len(net.nodes)) else net.node_pressure, dtype=np.float64)
            p_pos = p_vals[np.isfinite(p_vals) & (p_vals > 1e-6)]
            p_base = float(np.median(p_pos)) if p_pos.size else 1.0
            pot_base = max(p_base ** int(net.potential_power), 1e-6)
            scales[: self.n_potential] = pot_base

        # 2. 受控管段流量基准：取管段设定/源/负荷特征流量中位数（下限 1.0 防零流除零）
        if self.n_regulated > 0:
            f_samples = []
            for arr in (
                getattr(net, "edge_flow_set", None),
                getattr(net, "source_flow_set", None),
                getattr(net, "demand", None),
            ):
                if arr is not None:
                    a = np.abs(np.asarray(arr, dtype=np.float64))
                    a = a[np.isfinite(a) & (a > 1e-6)]
                    if a.size:
                        f_samples.append(a)
            f_base = float(np.median(np.concatenate(f_samples))) if f_samples else 1.0
            f_base = max(f_base, 1.0)
            scales[self.base_regulated_flow : self.end_regulated_flow] = f_base

        # 2b. 混合列式无源支路流量基准：按逐支路物理通流不变量 c_e * sqrt(0.1 * pi_base) 标幺化，
        # 消除高导纳大管径支路被全网中位数 f_base 压低 10^6 倍对角刚度而被阻尼正则淹没的病态
        n_pf = int(self.n_passive_flow)
        if n_pf > 0:
            f_base_pf = self._pipe_flow_base()
            pe_pf = np.asarray(net.passive_edge_pos, dtype=np.int64)
            if pe_pf.size == n_pf:
                pi_b_pf, _ = self._pipe_law_parameters()
                c_pf = np.maximum(np.asarray(net.edge_conductance[pe_pf], dtype=np.float64), 1.0e-12)
                q_phys_pf = np.maximum(f_base_pf, c_pf * float(np.sqrt(max(0.1 * float(pi_b_pf), 1.0e-6))))
                scales[self.base_passive_flow : self.base_supply_temperature] = q_phys_pf
            else:
                scales[self.base_passive_flow : self.base_supply_temperature] = f_base_pf

        # 3. 热网供/回水温度基准：T_base
        if net.thermal and self.base_enthalpy > self.base_temperature:
            orig_it_s = self._orig_initial_temperature_state
            t_arr = np.abs(np.asarray(orig_it_s if orig_it_s is not None else net.initial_temperature_state, dtype=np.float64))
            t_pos = t_arr[np.isfinite(t_arr) & (t_arr > 1.0)]
            t_base = max(float(np.median(t_pos)) if t_pos.size else 50.0, 1.0)
            scales[self.base_temperature : self.base_enthalpy] = t_base

        # 4. 蒸汽网比焓基准：h_base（典型值 ~2800-3000 kJ/kg，标幺后 O(1)）
        if net.steam and self.state_count > self.base_enthalpy:
            orig_h_s = self._orig_node_enthalpy
            h_arr = np.abs(np.asarray(orig_h_s if (orig_h_s is not None and orig_h_s.size == len(net.nodes)) else net.node_enthalpy, dtype=np.float64))
            h_pos = h_arr[np.isfinite(h_arr) & (h_arr > 1.0)]
            h_base = max(float(np.median(h_pos)) if h_pos.size else 2500.0, 1.0)
            scales[self.base_enthalpy :] = h_base

        self._cached_state_base_scales = (cache_key, scales)
        return scales

    def alm_projection_state_scales(self, x: Optional[np.ndarray] = None) -> np.ndarray:
        """构造终端守恒流形投影专用的无量纲步幅基准向量（不改变主循环各向同性阻尼配平）。"""
        base_s = self.state_base_scales()
        if int(self.n_passive_flow) <= 0:
            return base_s
        out_s = base_s.copy()
        net = self.network
        fp_base = float(self._pipe_flow_base())
        q_env_max = fp_base
        for arr in (
            getattr(net, "edge_flow_set", None),
            getattr(net, "source_flow_set", None),
            getattr(net, "demand", None),
        ):
            if arr is not None:
                a = np.abs(np.asarray(arr, dtype=np.float64))
                a = a[np.isfinite(a) & (a < 1.0e8)]
                if a.size:
                    q_env_max = max(q_env_max, float(np.max(a)))
        act_tbl = getattr(self.active_measurements, "table", None)
        if (
            act_tbl is not None
            and getattr(act_tbl, "meas_type_code", None) is not None
            and int(act_tbl.value.size) == len(self.active_measurements)
        ):
            mt_a = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
            f_codes = np.asarray(
                [int(MEAS_TYPE_CODES[k]) for k in ("FLOW", "FLOW_FROM", "FLOW_TO") if k in MEAS_TYPE_CODES],
                dtype=np.int16,
            )
            vld_a = np.asarray(act_tbl.valid, dtype=bool) & (np.asarray(act_tbl.weight, dtype=np.float64) > 0.0)
            fv = np.abs(np.asarray(act_tbl.value, dtype=np.float64)[vld_a & np.isin(mt_a, f_codes)])
            fv = fv[np.isfinite(fv)]
            if fv.size >= 4:
                q_env_max = max(q_env_max, float(np.percentile(fv, 95.0)))
            elif fv.size > 0:
                q_env_max = max(q_env_max, float(np.median(fv)))
        pot_ref = float(base_s[0]) if self.n_potential > 0 else 1.0
        cond_p = np.abs(np.asarray(net.edge_conductance[net.passive_edge_pos], dtype=np.float64))
        q_char = np.minimum(0.25 * cond_p * np.sqrt(max(pot_ref, 1.0e-12)), max(q_env_max, fp_base))
        if x is not None and np.asarray(x).size >= int(self.base_supply_temperature):
            q_cur = np.abs(np.asarray(x[self.base_passive_flow : self.base_supply_temperature], dtype=np.float64))
            q_cur = np.where(np.isfinite(q_cur), np.minimum(q_cur, 2.0 * max(q_env_max, fp_base)), fp_base)
            q_char = np.maximum(q_char, 0.5 * q_cur)
        out_s[self.base_passive_flow : self.base_supply_temperature] = np.maximum(fp_base, q_char)
        return out_s

    def state_bounds(self, *, readonly: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """构造流体状态向量的物理合理防发散上下界 (lo, hi)，同步供单能域与多能联合求解器复用。

        当 ``readonly=True`` 时直接返回只读缓存视图以消除高频迭代裁剪中的重复拷贝。
        """
        cached = self._cached_state_bounds
        net = self.network
        cpl_t_u_raw = self._coupling_temperature_upper
        cpl_t_u = float(cpl_t_u_raw) if (cpl_t_u_raw is not None and np.isfinite(float(cpl_t_u_raw))) else None
        cpl_t_l_raw = self._coupling_temperature_lower
        cpl_t_l = float(cpl_t_l_raw) if (cpl_t_l_raw is not None and np.isfinite(float(cpl_t_l_raw))) else None
        cpl_h_u_raw = self._coupling_enthalpy_upper
        cpl_h_u = float(cpl_h_u_raw) if (cpl_h_u_raw is not None and np.isfinite(float(cpl_h_u_raw))) else None
        has_cpl_inj = bool(self._has_coupling_injection)
        act_meas_sb = getattr(self, "active_measurements", None)
        act_tbl_key = getattr(act_meas_sb, "table", None) if act_meas_sb is not None else None
        _valid_cnt_sb = (
            int(np.count_nonzero(act_tbl_key.valid))
            if (act_tbl_key is not None and getattr(act_tbl_key, "valid", None) is not None)
            else -1
        )
        if act_tbl_key is not None and getattr(act_tbl_key, "weight", None) is not None:
            _w_sb = np.asarray(act_tbl_key.weight, dtype=np.float64)
            _w_pos_cnt_sb = int(np.count_nonzero(np.isfinite(_w_sb) & (_w_sb > 0.0)))
        else:
            _w_pos_cnt_sb = -1
        _n_st_sb = int(getattr(self, "state_count", 0))
        cache_key = (
            id(net),
            _n_st_sb,
            id(act_meas_sb) if act_meas_sb is not None else 0,
            id(act_tbl_key) if act_tbl_key is not None else 0,
            len(act_meas_sb) if act_meas_sb is not None else 0,
            _valid_cnt_sb,
            _w_pos_cnt_sb,
            cpl_t_u,
            cpl_t_l,
            cpl_h_u,
            has_cpl_inj,
        )
        if cached is not None and cached[0] == cache_key:
            if readonly:
                return cached[1][0], cached[1][1]
            return cached[1][0].copy(), cached[1][1].copy()

        lo = np.full(_n_st_sb, -np.inf, dtype=np.float64)
        hi = np.full(_n_st_sb, np.inf, dtype=np.float64)
        if _n_st_sb <= 0:
            lo.flags.writeable = False
            hi.flags.writeable = False
            self._cached_state_bounds = (cache_key, (lo, hi))
            return (lo, hi) if readonly else (lo.copy(), hi.copy())

        scales = self.state_base_scales()
        # 1. 节点压力势能防发散上下界（采用 IQR 鲁棒分位数抑制单点粗差将全网压力顶升数十倍）
        if self.n_potential > 0:
            lo[: self.n_potential] = 1e-12
            p_max_ref = 2.0
            orig_p_sb = self._orig_node_pressure
            p_src_sb = orig_p_sb if (orig_p_sb is not None and orig_p_sb.size == len(net.nodes)) else getattr(net, "node_pressure", None)
            for arr in (p_src_sb, getattr(net, "source_pressure_set", None)):
                if arr is not None:
                    a = np.asarray(arr, dtype=np.float64)
                    a = a[np.isfinite(a) & (a > 0.0)]
                    if a.size:
                        p_max_ref = max(p_max_ref, float(np.max(a)))
            act_tbl = getattr(self.active_measurements, "table", None)
            if act_tbl is not None and getattr(act_tbl, "meas_type_code", None) is not None and int(act_tbl.value.size) == len(self.active_measurements):
                mt_arr = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
                p_valid_m = np.asarray(act_tbl.valid, dtype=bool) & (np.asarray(act_tbl.weight, dtype=np.float64) > 0.0)
                p_codes = np.asarray(
                    [int(MEAS_TYPE_CODES[k]) for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO") if k in MEAS_TYPE_CODES],
                    dtype=np.int16,
                )
                pv = np.asarray(act_tbl.value, dtype=np.float64)[p_valid_m & np.isin(mt_arr, p_codes)]
                pv = pv[np.isfinite(pv) & (pv > 0.0)]
                if pv.size >= 4:
                    q25_p, q75_p = np.percentile(pv, (25.0, 75.0))
                    p_rob_hi = float(q75_p) + 1.5 * max(float(q75_p - q25_p), 0.1 * float(q75_p))
                    p_max_ref = max(p_max_ref, min(p_rob_hi, 1e4))
                elif pv.size > 0:
                    p_max_ref = max(p_max_ref, min(float(np.median(pv)), 1e4))
            p_upper = max(3.2 * p_max_ref, p_max_ref + 15.0)
            pot_upper = p_upper ** int(net.potential_power)
            hi[: self.n_potential] = pot_upper

        # 2. 显式受控支路流量防逃逸对称盒约束
        if self.n_regulated > 0:
            f_base = float(scales[self.base_regulated_flow])
            f_max_ref = max(10.0 * f_base, 100.0)
            for arr in (
                getattr(net, "edge_flow_set", None),
                getattr(net, "source_flow_set", None),
                getattr(net, "demand", None),
            ):
                if arr is not None:
                    a = np.abs(np.asarray(arr, dtype=np.float64))
                    a = a[np.isfinite(a)]
                    if a.size:
                        f_max_ref = max(f_max_ref, float(np.max(a)))
            f_bound = 30.0 * f_max_ref
            lo[self.base_regulated_flow : self.end_regulated_flow] = -f_bound
            hi[self.base_regulated_flow : self.end_regulated_flow] = f_bound

        # 2b. 混合列式无源支路流量防逃逸对称盒约束（与受控流量同一量级）
        if int(self.n_passive_flow) > 0:
            fp_ref = max(10.0 * self._pipe_flow_base(), 100.0)
            for arr in (
                getattr(net, "edge_flow_set", None),
                getattr(net, "source_flow_set", None),
                getattr(net, "demand", None),
            ):
                if arr is not None:
                    a = np.abs(np.asarray(arr, dtype=np.float64))
                    a = a[np.isfinite(a)]
                    if a.size:
                        fp_ref = max(fp_ref, float(np.max(a)), float(np.sum(a[a < 1e8])))
            # 物理可达上界：势能盒约束内任一支路的最大流量为 c_e·sqrt(π_hi − π_lo)，与经典列式 f(π) 的隐式上界一致；
            # 若取更窄的经验界，本构恢复 q = f(π) 会越界，任何试探步经 clip 后被截断（终端投影线搜索全拒）
            q_cap = np.full(int(self.n_passive_flow), 30.0 * fp_ref, dtype=np.float64)
            if self.n_potential > 0:
                pot_span = float(np.max(hi[: self.n_potential])) - max(float(np.min(lo[: self.n_potential])), 0.0)
                if np.isfinite(pot_span) and pot_span > 0.0:
                    cond_p = np.abs(np.asarray(net.edge_conductance[net.passive_edge_pos], dtype=np.float64))
                    q_cap = np.maximum(q_cap, cond_p * np.sqrt(pot_span))
            lo[self.base_passive_flow : self.base_supply_temperature] = -q_cap
            hi[self.base_passive_flow : self.base_supply_temperature] = q_cap

        # 3. 热网温度状态防发散边界（结合节点初值与实测 IQR 设定物理合理裕度，避免盲叶节点飞升至 600°C）
        if net.thermal and self.base_enthalpy > self.base_temperature:
            orig_it_sb = self._orig_initial_temperature_state
            t_arr = np.asarray(orig_it_sb if orig_it_sb is not None else net.initial_temperature_state, dtype=np.float64)
            t_fin = t_arr[np.isfinite(t_arr)]
            t_ref_hi = float(np.max(np.abs(t_fin))) if t_fin.size else 120.0
            act_tbl_t = getattr(self.active_measurements, "table", None)
            if (
                act_tbl_t is not None
                and getattr(act_tbl_t, "meas_type_code", None) is not None
                and int(act_tbl_t.value.size) == len(self.active_measurements)
            ):
                mt_t = np.asarray(act_tbl_t.meas_type_code, dtype=np.int16)
                t_valid_m = np.asarray(act_tbl_t.valid, dtype=bool) & (np.asarray(act_tbl_t.weight, dtype=np.float64) > 0.0)
                t_codes = np.asarray(
                    [
                        int(MEAS_TYPE_CODES[k])
                        for k in ("TEMPERATURE", "T_SUPPLY", "T_RETURN", "T_FROM", "T_TO", "TS_FROM", "TS_TO", "TR_FROM", "TR_TO")
                        if k in MEAS_TYPE_CODES
                    ],
                    dtype=np.int16,
                )
                tv = np.asarray(act_tbl_t.value, dtype=np.float64)[t_valid_m & np.isin(mt_t, t_codes)]
                tv = tv[np.isfinite(tv)]
                if tv.size >= 4:
                    q25_t, q75_t = np.percentile(tv, (25.0, 75.0))
                    t_rob_hi = float(q75_t) + 1.5 * max(float(q75_t - q25_t), 15.0)
                    t_ref_hi = max(t_ref_hi, min(t_rob_hi, 350.0))
            t_cap = min(750.0, max(350.0, cpl_t_u)) if cpl_t_u is not None else 350.0
            t_hi = min(t_cap, max(220.0, 2.2 * t_ref_hi, cpl_t_u if cpl_t_u is not None else 0.0))
            t_ret_lo = -40.0
            if (
                act_tbl_t is not None
                and getattr(act_tbl_t, "meas_type_code", None) is not None
                and int(act_tbl_t.value.size) == len(self.active_measurements)
            ):
                ret_codes = np.asarray(
                    [int(MEAS_TYPE_CODES[k]) for k in ("T_RETURN", "TR_FROM", "TR_TO") if k in MEAS_TYPE_CODES],
                    dtype=np.int16,
                )
                trv = np.asarray(act_tbl_t.value, dtype=np.float64)[t_valid_m & np.isin(mt_t, ret_codes)]
                trv = trv[np.isfinite(trv) & (trv > -100.0)]
                if trv.size:
                    tr_min = float(np.min(trv))
                    if tr_min < -25.0:
                        t_ret_lo = max(-100.0, min(-40.0, tr_min - 15.0))
            lo[self.base_temperature : self.base_enthalpy] = t_ret_lo
            hi[self.base_temperature : self.base_enthalpy] = t_hi

        # 4. 蒸汽网比焓防发散边界（过滤 NaN/非有限值防污染上下界）
        if net.steam and self.state_count > self.base_enthalpy:
            fw_h = float(net.medium.feedwater_enthalpy)
            fin_cond_h = net.load_condensate_enthalpy[np.isfinite(net.load_condensate_enthalpy)]
            min_h_candidates = [v for v in (fw_h, float(np.max(fin_cond_h)) if fin_cond_h.size else -np.inf) if math.isfinite(v)]
            min_h = (max(min_h_candidates) if min_h_candidates else 0.0) + 1e-6
            fin_src_h = net.source_enthalpy_set[np.isfinite(net.source_enthalpy_set)]
            orig_h_sb = self._orig_node_enthalpy
            h_nd_sb = orig_h_sb if (orig_h_sb is not None and orig_h_sb.size == len(net.nodes)) else net.node_enthalpy
            fin_nd_h = h_nd_sb[np.isfinite(h_nd_sb)]
            max_h_candidates = [
                v
                for v in (
                    float(np.max(fin_src_h)) if fin_src_h.size else -np.inf,
                    float(np.max(fin_nd_h)) if fin_nd_h.size else -np.inf,
                )
                if math.isfinite(v)
            ]
            max_h = max(max_h_candidates) if max_h_candidates else np.nan
            upper_h = max(max_h * 2.5, min_h + 2000.0) if np.isfinite(max_h) else 1e5
            lo[self.base_enthalpy :] = min_h
            hi[self.base_enthalpy :] = upper_h

        # 5. 离散最大值原理物理可行域收紧（Discrete Maximum Principle Admissible Envelope）
        envelope = self._maximum_principle_envelope()
        phys_hi_mask = np.zeros(int(self.state_count), dtype=bool)
        p_env = envelope.get("pressure_upper")
        if p_env is not None and self.n_potential > 0:
            pot_env = float(p_env) ** int(net.potential_power)
            phys_hi_mask[: self.n_potential] = pot_env <= hi[: self.n_potential]
            hi[: self.n_potential] = np.minimum(hi[: self.n_potential], pot_env)
        self._physical_upper_bound_mask = (cache_key, phys_hi_mask)
        t_env = envelope.get("temperature_upper")
        if t_env is not None and net.thermal and self.base_enthalpy > self.base_temperature:
            t_sl = slice(self.base_temperature, self.base_enthalpy)
            hi[t_sl] = np.minimum(hi[t_sl], float(t_env))
            # 离散最大值/最小值原理下界：供水侧恒满足无内冷源热力学下界；
            # 回水侧仅在无 HEAT 抽取量测且全网实测与初值均显著非负时施加液态水防结冰物理下界（存在 HEAT 量测或低温实测时保留 -40°C）。
            t_env_lo = float(envelope.get("temperature_lower", -40.0))
            t_ret_env_lo = envelope.get("return_temperature_lower")
            sup_map_b = np.asarray(getattr(net, "supply_temperature_state_by_node", ()), dtype=np.intp)
            ret_map_b = np.asarray(getattr(net, "return_temperature_state_by_node", ()), dtype=np.intp)
            exp_ret_b = np.asarray(getattr(net, "node_explicit_return", ()), dtype=bool)
            n_t_states = int(self.base_enthalpy - self.base_temperature)
            if sup_map_b.size and ret_map_b.size:
                if exp_ret_b.size == sup_map_b.size:
                    sup_candidates = sup_map_b[~exp_ret_b]
                    ret_candidates = ret_map_b[~exp_ret_b]
                else:
                    sup_candidates = sup_map_b
                    ret_candidates = ret_map_b
                sup_u = np.unique(sup_candidates[(sup_candidates >= 0) & (sup_candidates < n_t_states)])
                if sup_u.size:
                    sup_cols = self.base_temperature + sup_u
                    lo[sup_cols] = np.maximum(lo[sup_cols], t_env_lo)
                if t_ret_env_lo is not None and np.isfinite(float(t_ret_env_lo)):
                    ret_u = np.unique(ret_candidates[(ret_candidates >= 0) & (ret_candidates < n_t_states)])
                    if ret_u.size:
                        ret_cols = self.base_temperature + ret_u
                        lo[ret_cols] = np.maximum(lo[ret_cols], float(t_ret_env_lo))
            else:
                lo[t_sl] = np.maximum(lo[t_sl], t_env_lo)
        h_env = envelope.get("enthalpy_upper")
        if h_env is not None and net.steam and self.state_count > self.base_enthalpy:
            hi[self.base_enthalpy :] = np.minimum(hi[self.base_enthalpy :], float(h_env))
        # 保证区间非空（极端数据下退回原上下界）
        bad_iv = ~(hi > lo)
        if np.any(bad_iv):
            hi[bad_iv] = np.maximum(hi[bad_iv], lo[bad_iv] + 1.0e-9)

        if readonly:
            lo.flags.writeable = False
            hi.flags.writeable = False
            self._cached_state_bounds = (cache_key, (lo, hi))
            return lo, hi
        lo_c = lo.copy()
        hi_c = hi.copy()
        lo_c.flags.writeable = False
        hi_c.flags.writeable = False
        self._cached_state_bounds = (cache_key, (lo_c, hi_c))
        return lo, hi

    # 最大值原理包络的量测不确定度相对裕度（覆盖有界随机偏差，避免干净量测正噪声被截在边界上）
    MAXIMUM_PRINCIPLE_PRESSURE_MARGIN = 0.30
    MAXIMUM_PRINCIPLE_TEMPERATURE_MARGIN = 0.25
    MAXIMUM_PRINCIPLE_ENTHALPY_MARGIN = 0.15
    # 压力势能包络：依赖零注入悬空子树精确绑定（消除 Δ=0 本构奇点）与物理包络势能积极集（贴墙 KKT 正确）共同保证守恒投影闭合
    MAXIMUM_PRINCIPLE_PRESSURE_ENABLED = True
    # 双边积极集作用域：默认仅作用于有物理包络的热力 / 比焓状态（势能保持原下界 1e-12 积极集）
    TWO_SIDED_ACTIVE_SET_ALL_STATES = False
    # 物理可行性证书的势能塌陷判据：势能低于物理基准的该比例视为贴住绝对压力正性硬边界
    CERT_COLLAPSE_RATIO = 1.0e-4

    def _maximum_principle_envelope(self) -> Dict[str, float]:
        """基于离散最大值原理推导流体状态的物理可行包络。

        数学原理：
        - 无源管网（无泵 / 压缩机等增压控制器，全部源为压力控制）的流量律 q = f(Δπ) 关于势差单调，
          节点流量守恒使势能满足离散最大值原理：任一非源节点势能不超过全部源节点势能的最大值；
        - 热网 / 蒸汽网节点温度与比焓为上游流入的凸组合再扣除管道散热（换热器 / 储热以外无内热源），
          故不超过最大源设定值；液态水温度不低于 0 °C；
        - 在物理上界外叠加量测不确定度相对裕度，仅截断非物理漂移，不截断有界随机偏差。
        返回字典可能包含 ``pressure_upper`` / ``temperature_upper`` / ``temperature_lower`` / ``enthalpy_upper``；
        无法从模型设定值严格推导的项一律缺省（调用方退回原有防发散上下界）。
        """
        net = self.network
        out: Dict[str, float] = {}

        def _finite_max(arr) -> Optional[float]:
            if arr is None:
                return None
            a = np.asarray(arr, dtype=np.float64).ravel()
            a = a[np.isfinite(a)]
            return float(np.max(a)) if a.size else None

        n_ctrl = len(getattr(net, "controllers", None) or [])
        n_hx = len(getattr(net, "heat_exchangers", None) or [])
        n_sto = len(getattr(net, "storages", None) or [])
        n_src = len(getattr(net, "sources", None) or [])
        if n_src <= 0:
            return out

        if (
            bool(getattr(self, "MAXIMUM_PRINCIPLE_PRESSURE_ENABLED", False))
            and not bool(getattr(self, "_has_coupling_injection", False))
            and self.n_potential > 0
            and n_ctrl == 0
            and n_sto == 0
            and int(np.asarray(getattr(net, "regulated_edge_pos", ())).size) == 0
        ):
            spc = getattr(net, "source_is_pressure_controlled", None)
            p_src = _finite_max(getattr(net, "source_pressure_set", None))
            dem_arr = np.asarray(getattr(net, "demand", ()), dtype=np.float64).ravel()
            fix_inj_arr = np.asarray(getattr(net, "fixed_injection", ()), dtype=np.float64).ravel()
            no_neg_dem = bool(dem_arr.size == 0 or np.all(dem_arr[np.isfinite(dem_arr)] >= -1.0e-9))
            no_pos_inj = bool(fix_inj_arr.size == 0 or np.all(fix_inj_arr[np.isfinite(fix_inj_arr)] <= 1.0e-9))
            if (
                spc is not None
                and int(np.size(spc)) == n_src
                and bool(np.all(np.asarray(spc, dtype=bool)))
                and p_src is not None
                and p_src > 0.0
                and no_neg_dem
                and no_pos_inj
            ):
                # 若有效实测压力高分位明显超过 1.20 * p_src（例如源压设定值陈旧或存在外部增压），不强施失真硬上界
                falsified_by_meas = False
                act_meas_mp = getattr(self, "active_measurements", None)
                act_tbl_mp = getattr(act_meas_mp, "table", None) if act_meas_mp is not None else None
                if (
                    act_tbl_mp is not None
                    and getattr(act_tbl_mp, "meas_type_code", None) is not None
                    and int(act_tbl_mp.value.size) == len(act_meas_mp)
                ):
                    p_codes_mp = np.asarray(
                        [
                            int(MEAS_TYPE_CODES[k])
                            for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO")
                            if k in MEAS_TYPE_CODES
                        ],
                        dtype=np.int16,
                    )
                    mt_mp = np.asarray(act_tbl_mp.meas_type_code, dtype=np.int16)
                    v_mp = (
                        np.asarray(act_tbl_mp.valid, dtype=bool)
                        & (np.asarray(act_tbl_mp.weight, dtype=np.float64) > 0.0)
                        & np.isin(mt_mp, p_codes_mp)
                    )
                    if np.any(v_mp):
                        pv_mp = np.asarray(act_tbl_mp.value, dtype=np.float64)[v_mp]
                        pv_mp = pv_mp[np.isfinite(pv_mp) & (pv_mp > 0.0)]
                        if pv_mp.size >= 2 and float(np.percentile(pv_mp, 80.0)) > 1.20 * p_src:
                            falsified_by_meas = True
                if not falsified_by_meas:
                    out["pressure_upper"] = p_src * (1.0 + float(self.MAXIMUM_PRINCIPLE_PRESSURE_MARGIN))

        if net.thermal and n_hx == 0 and n_sto == 0:
            t_src = _finite_max(getattr(net, "source_supply_temperature_set", None))
            t_src_arr = np.asarray(getattr(net, "source_supply_temperature_set", ()), dtype=np.float64).ravel()
            t_src_fin = t_src_arr[np.isfinite(t_src_arr)]
            t_src_min = float(np.min(t_src_fin)) if t_src_fin.size else None
            _med_env = getattr(net, "medium", None)
            t_amb_env = float(getattr(_med_env, "ambient_temperature", 0.0)) if _med_env is not None else 0.0
            if not np.isfinite(t_amb_env):
                t_amb_env = 0.0
            cpl_t_u_env = getattr(self, "_coupling_temperature_upper", None)
            cpl_t_l_env = getattr(self, "_coupling_temperature_lower", None)
            # 离散最小值原理：无冷源供水管网沿程仅向环境温度 T_amb 散热，
            # 当所有热源供温与实测有效供温鲁棒下分位均高于 T_amb > 0 时，供水物理下界为 T_amb（拦截 0°C 死值坏数据与反杠杆漂移）。
            t_lo_env = 0.0
            act_meas_th = getattr(self, "active_measurements", None)
            act_tbl_th = getattr(act_meas_th, "table", None) if act_meas_th is not None else None
            has_tbl_th = (
                act_tbl_th is not None
                and getattr(act_tbl_th, "meas_type_code", None) is not None
                and int(act_tbl_th.value.size) == len(act_meas_th)
            )
            mt_th = np.asarray(act_tbl_th.meas_type_code, dtype=np.int16) if has_tbl_th else None
            v_th = (
                (np.asarray(act_tbl_th.valid, dtype=bool) & (np.asarray(act_tbl_th.weight, dtype=np.float64) > 0.0))
                if has_tbl_th
                else None
            )
            vals_th = np.asarray(act_tbl_th.value, dtype=np.float64) if has_tbl_th else None
            if t_amb_env > 0.0 and (t_src_min is None or t_src_min >= t_amb_env):
                sup_falsified = False
                if has_tbl_th and mt_th is not None and v_th is not None and vals_th is not None:
                    sup_codes_mp = np.asarray(
                        [
                            int(MEAS_TYPE_CODES[k])
                            for k in ("T_SUPPLY", "TS_FROM", "TS_TO", "TEMPERATURE")
                            if k in MEAS_TYPE_CODES
                        ],
                        dtype=np.int16,
                    )
                    m_sup_mp = v_th & np.isin(mt_th, sup_codes_mp)
                    if np.any(m_sup_mp):
                        sv_mp = vals_th[m_sup_mp]
                        sv_mp = sv_mp[np.isfinite(sv_mp)]
                        if sv_mp.size >= 4:
                            if float(np.percentile(sv_mp, 25.0)) < t_amb_env:
                                sup_falsified = True
                        elif sv_mp.size > 0 and float(np.median(sv_mp)) < t_amb_env:
                            sup_falsified = True
                if not sup_falsified:
                    t_lo_env = float(t_amb_env)
            if cpl_t_l_env is not None and np.isfinite(float(cpl_t_l_env)):
                t_lo_env = min(t_lo_env, float(cpl_t_l_env))

            # 无 HEAT 抽取量测的纯混合液态水回水管网物理防结冰下界：
            # 仅当无有效 HEAT 量测且模型初值与有效实测回温鲁棒下分位均显著非负时收紧，彻底封杀盲区回水反杠杆深冷至 -37°C。
            has_active_heat_meas = False
            if has_tbl_th and mt_th is not None and v_th is not None:
                mt_heat_c = int(MEAS_TYPE_CODES.get("HEAT", -9999))
                if mt_heat_c >= 0 and bool(np.any(v_th & (mt_th == mt_heat_c))):
                    has_active_heat_meas = True
            if not has_active_heat_meas:
                orig_it_env = getattr(self, "_orig_initial_temperature_state", None)
                it_env = np.asarray(
                    orig_it_env if orig_it_env is not None else getattr(net, "initial_temperature_state", ()),
                    dtype=np.float64,
                )
                ret_map_env = np.asarray(getattr(net, "return_temperature_state_by_node", ()), dtype=np.intp)
                ret_init_vals = it_env[ret_map_env[(ret_map_env >= 0) & (ret_map_env < it_env.size)]] if (it_env.size and ret_map_env.size) else np.empty(0, dtype=np.float64)
                ret_init_vals = ret_init_vals[np.isfinite(ret_init_vals)]
                ret_init_min = float(np.min(ret_init_vals)) if ret_init_vals.size else None
                ret_meas_vals = np.empty(0, dtype=np.float64)
                if has_tbl_th and mt_th is not None and v_th is not None and vals_th is not None:
                    ret_codes_mp = np.asarray(
                        [int(MEAS_TYPE_CODES[k]) for k in ("T_RETURN", "TR_FROM", "TR_TO") if k in MEAS_TYPE_CODES],
                        dtype=np.int16,
                    )
                    m_ret_mp = v_th & np.isin(mt_th, ret_codes_mp)
                    if np.any(m_ret_mp):
                        rv_mp = vals_th[m_ret_mp]
                        ret_meas_vals = rv_mp[np.isfinite(rv_mp)]
                init_nonneg = (ret_init_min is None) or (ret_init_min >= 0.0)
                meas_nonneg = (ret_meas_vals.size == 0) or (
                    float(np.percentile(ret_meas_vals, 25.0)) >= 0.0 if ret_meas_vals.size >= 4 else float(np.min(ret_meas_vals)) >= 0.0
                )
                if init_nonneg and meas_nonneg:
                    t_ret_lo_env = 0.0
                    if t_amb_env > 0.0:
                        init_above_amb = (ret_init_min is None) or (ret_init_min >= t_amb_env + 5.0)
                        meas_above_amb = (
                            (ret_meas_vals.size == 0)
                            or (
                                float(np.percentile(ret_meas_vals, 25.0)) >= t_amb_env + 5.0
                                if ret_meas_vals.size >= 4
                                else float(np.median(ret_meas_vals)) >= t_amb_env + 5.0
                            )
                        )
                        if init_above_amb and meas_above_amb:
                            t_ret_lo_env = float(t_amb_env)
                    if cpl_t_l_env is not None and np.isfinite(float(cpl_t_l_env)):
                        t_ret_lo_env = min(t_ret_lo_env, float(cpl_t_l_env))
                    out["return_temperature_lower"] = t_ret_lo_env

            if cpl_t_u_env is not None and np.isfinite(float(cpl_t_u_env)) and float(cpl_t_u_env) > 0.0:
                # 存在定功率电制热 / 定流量气制热等变温耦合热源时，离散最大值原理的有效热源上界须覆盖实时能量守恒温升
                t_eff_upper = max(
                    float(cpl_t_u_env),
                    (t_src + max(5.0, float(self.MAXIMUM_PRINCIPLE_TEMPERATURE_MARGIN) * t_src))
                    if (t_src is not None and t_src > 0.0)
                    else 0.0,
                )
                out["temperature_upper"] = t_eff_upper
                out["temperature_lower"] = t_lo_env
            elif t_src is not None and t_src > 0.0:
                out["temperature_upper"] = t_src + max(5.0, float(self.MAXIMUM_PRINCIPLE_TEMPERATURE_MARGIN) * t_src)
                out["temperature_lower"] = t_lo_env

        if net.steam and n_sto == 0:
            h_src = _finite_max(getattr(net, "source_enthalpy_set", None))
            cpl_h_u_env = getattr(self, "_coupling_enthalpy_upper", None)
            h_u_base = (
                h_src + max(30.0, float(getattr(self, "MAXIMUM_PRINCIPLE_ENTHALPY_MARGIN", 0.08)) * h_src)
                if (h_src is not None and h_src > 0.0)
                else None
            )
            if cpl_h_u_env is not None and np.isfinite(float(cpl_h_u_env)) and float(cpl_h_u_env) > 0.0:
                out["enthalpy_upper"] = max(float(cpl_h_u_env), float(h_u_base) if h_u_base is not None else 0.0)
            elif h_u_base is not None:
                out["enthalpy_upper"] = float(h_u_base)
        return out

    def build_hydraulic_void_harmonic_seed(
        self,
        x_cur: np.ndarray,
        *,
        active_mask: np.ndarray,
        removed_local_rows: Sequence[int],
        weight_vec: np.ndarray,
        is_pseudo_mask: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """识别被 BDR 删空直接水力锚点后滞留在非物理爆管伪态的连通空洞，并求解图拉普拉斯调和复位种子。

        数学原理：
        - 当节点子集 C 内全部真实压力/流量量测在 BDR 过程中被删空（且含自由注入负荷节点）时，
          C 在纯水力子空间失锚，极易被弱导数热力/比焓平衡反向绑架滞留于高/低压爆管伪态，
          进而使早期被坏压连坐误杀的空洞健康测点在 Post-BDR 重纳入中呈现虚高残差而无法救回。
        - 对每个含已删水力测点的无锚连通空洞 C，求解加权图拉普拉斯调和方程
          L_CC · π_C = -L_{C,∂C} · π_{∂C}，并按 PIPE_LAW 同步恢复被动管段流量 q = f(π)，
          构造零爆管物理复位种子供上层执行严格事务性 Post-BDR 重纳入或干净态精算验收。
        """
        net = self.network
        n_nodes = int(self.n_potential)
        if n_nodes <= 1 or not removed_local_rows:
            return None
        x_arr = np.asarray(x_cur, dtype=np.float64)
        if x_arr.size != int(self.state_count) or not np.all(np.isfinite(x_arr)):
            return None
        act_tbl = getattr(self.active_measurements, "table", None)
        if act_tbl is None:
            return None
        n_meas = int(act_tbl.idx.size)
        if n_meas == 0 or int(weight_vec.size) != n_meas or int(active_mask.size) != n_meas:
            return None
        mt_arr = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
        dt_arr = np.asarray(act_tbl.device_type_code, dtype=np.int16)
        pos_arr = np.asarray(act_tbl.device_pos, dtype=np.int64)
        w_arr = np.asarray(weight_vec, dtype=np.float64)
        act_m = np.asarray(active_mask, dtype=bool)
        if is_pseudo_mask is not None and int(is_pseudo_mask.size) == n_meas:
            real_m = ~np.asarray(is_pseudo_mask, dtype=bool)
        else:
            real_m = np.ones(n_meas, dtype=bool)

        p_codes = {
            int(MEAS_TYPE_CODES[k])
            for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO")
            if k in MEAS_TYPE_CODES
        }
        f_codes = {
            int(MEAS_TYPE_CODES[k])
            for k in ("FLOW", "FLOW_FROM", "FLOW_TO")
            if k in MEAS_TYPE_CODES
        }
        hyd_codes = p_codes | f_codes
        if not hyd_codes:
            return None

        node_dt = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Node", -9999))
        edge_dts = {
            int(DEVICE_TYPE_CODES[k])
            for k in (
                f"{net.prefix}Pipe",
                f"{net.prefix}Valve",
                f"{net.prefix}Pump",
                f"{net.prefix}Compressor",
                f"{net.prefix}Regulator",
                f"{net.prefix}Branch",
            )
            if k in DEVICE_TYPE_CODES
        }
        src_dts = {
            int(DEVICE_TYPE_CODES[k])
            for k in (f"{net.prefix}Source", f"{net.prefix}Storage", f"{net.prefix}Station")
            if k in DEVICE_TYPE_CODES
        }
        load_dt = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Load", -9999))

        ei = np.asarray(net.edge_i, dtype=np.int64)
        ej = np.asarray(net.edge_j, dtype=np.int64)
        n_edges = int(ei.size)
        src_np = np.asarray(getattr(net, "source_node_pos", ()), dtype=np.int64).ravel()
        ld_np = np.asarray(getattr(net, "load_supply_node_pos", getattr(net, "load_node_pos", ())), dtype=np.int64).ravel()

        def _row_nodes(r_idx: int) -> Tuple[int, ...]:
            dt_v = int(dt_arr[r_idx])
            dp_v = int(pos_arr[r_idx])
            if dt_v == node_dt and 0 <= dp_v < n_nodes:
                return (dp_v,)
            if dt_v in edge_dts and 0 <= dp_v < n_edges:
                u_e, v_e = int(ei[dp_v]), int(ej[dp_v])
                out_n = []
                if 0 <= u_e < n_nodes:
                    out_n.append(u_e)
                if 0 <= v_e < n_nodes and v_e != u_e:
                    out_n.append(v_e)
                return tuple(out_n)
            if dt_v in src_dts and 0 <= dp_v < int(src_np.size):
                sn = int(src_np[dp_v])
                return (sn,) if (0 <= sn < n_nodes) else ()
            if dt_v == load_dt and 0 <= dp_v < int(ld_np.size):
                ln = int(ld_np[dp_v])
                return (ln,) if (0 <= ln < n_nodes) else ()
            return ()

        # 1. 标记涉及被 BDR 删除水力测点的节点
        node_has_rem_hyd = np.zeros(n_nodes, dtype=bool)
        for r_rem in removed_local_rows:
            ri = int(r_rem)
            if 0 <= ri < n_meas and int(mt_arr[ri]) in hyd_codes:
                for nd_i in _row_nodes(ri):
                    node_has_rem_hyd[nd_i] = True
        if not bool(np.any(node_has_rem_hyd)):
            return None

        # 2. 识别当前仍有直接水力观测锚定的节点集合
        anchored = np.zeros(n_nodes, dtype=bool)
        spc = getattr(net, "source_is_pressure_controlled", None)
        if spc is not None and int(np.size(spc)) == int(src_np.size):
            for sn, is_pc in zip(src_np.tolist(), np.asarray(spc, dtype=bool).tolist()):
                if is_pc and 0 <= int(sn) < n_nodes:
                    anchored[int(sn)] = True
        elif src_np.size:
            valid_sn = src_np[(src_np >= 0) & (src_np < n_nodes)]
            anchored[valid_sn] = True

        keep_hyd = act_m & real_m & np.isfinite(w_arr) & (w_arr > 1.0e-3)
        for ri in np.flatnonzero(keep_hyd).tolist():
            mt_v = int(mt_arr[ri])
            if mt_v in p_codes:
                for nd_i in _row_nodes(ri):
                    anchored[nd_i] = True
            elif mt_v in f_codes and int(dt_arr[ri]) in edge_dts:
                for nd_i in _row_nodes(ri):
                    anchored[nd_i] = True

        unanchored = ~anchored
        if not bool(np.any(unanchored & node_has_rem_hyd)):
            return None

        # 3. 对无直接水力锚点子图做连通分量分解（仅基于被动无源连接边，跨受控压缩机/泵不做等势调和）
        from scipy.sparse.csgraph import connected_components as _cc_hv

        pas_e = np.asarray(getattr(net, "passive_edge_pos", ()), dtype=np.int64).ravel()
        if pas_e.size == 0:
            return None
        pu = ei[pas_e]
        pv = ej[pas_e]
        ok_p = (pu >= 0) & (pu < n_nodes) & (pv >= 0) & (pv < n_nodes) & (pu != pv)
        pas_e = pas_e[ok_p]
        pu = pu[ok_p]
        pv = pv[ok_p]
        if pas_e.size == 0:
            return None

        cond_raw = np.abs(np.asarray(net.edge_conductance[pas_e], dtype=np.float64))
        cond_fin = cond_raw[np.isfinite(cond_raw) & (cond_raw > 0.0)]
        cond_med = float(np.median(cond_fin)) if cond_fin.size else 1.0
        w_edge = np.clip(np.where(np.isfinite(cond_raw) & (cond_raw > 0.0), cond_raw / max(cond_med, 1.0e-12), 1.0), 0.05, 20.0)

        # 仅保留两端均在 unanchored 内的内部边求空洞连通块
        in_void_e = unanchored[pu] & unanchored[pv]
        u_in = pu[in_void_e]
        v_in = pv[in_void_e]
        adj_in = coo_matrix(
            (
                np.ones(2 * u_in.size, dtype=np.float64),
                (np.concatenate((u_in, v_in)), np.concatenate((v_in, u_in))),
            ),
            shape=(n_nodes, n_nodes),
        ).tocsr()
        _, comp_labels = _cc_hv(adj_in, directed=False)

        pot_cur = np.asarray(x_arr[:n_nodes], dtype=np.float64)
        pot_pow = max(int(getattr(net, "potential_power", 1)), 1)
        p_cur = np.power(np.maximum(pot_cur, 1.0e-12), 1.0 / float(pot_pow))
        p_anch = p_cur[anchored]
        p_anch = p_anch[np.isfinite(p_anch) & (p_anch > 0.0)]
        p_med = float(np.median(p_anch)) if p_anch.size else 1.0
        shift_gate = max(0.20, 0.025 * p_med)

        # 预先按空洞标签搜集待查分量
        cand_comps = sorted({int(comp_labels[nd]) for nd in np.flatnonzero(unanchored & node_has_rem_hyd).tolist()})
        if not cand_comps:
            return None

        x_harm = x_arr.copy()
        void_nodes_mask = np.zeros(n_nodes, dtype=bool)
        max_p_shift = 0.0

        # 构造全图拉普拉斯边索引以快速提取各空洞内部与边界边
        for cid in cand_comps:
            comp_nodes = np.flatnonzero(unanchored & (comp_labels == cid))
            if comp_nodes.size == 0:
                continue
            in_c = np.zeros(n_nodes, dtype=bool)
            in_c[comp_nodes] = True
            # 找出边界边（一端在 C、一端在 anchored）和内部边（两端都在 C）
            b_u_in = in_c[pu] & anchored[pv]
            b_v_in = in_c[pv] & anchored[pu]
            if not (bool(np.any(b_u_in)) or bool(np.any(b_v_in))):
                continue
            c_loc = np.full(n_nodes, -1, dtype=np.int64)
            c_loc[comp_nodes] = np.arange(comp_nodes.size, dtype=np.int64)
            n_c = int(comp_nodes.size)
            diag_c = np.zeros(n_c, dtype=np.float64)
            rhs_c = np.zeros(n_c, dtype=np.float64)
            # 边界贡献
            if np.any(b_u_in):
                li = c_loc[pu[b_u_in]]
                we = w_edge[b_u_in]
                np.add.at(diag_c, li, we)
                np.add.at(rhs_c, li, we * pot_cur[pv[b_u_in]])
            if np.any(b_v_in):
                li = c_loc[pv[b_v_in]]
                we = w_edge[b_v_in]
                np.add.at(diag_c, li, we)
                np.add.at(rhs_c, li, we * pot_cur[pu[b_v_in]])
            # 内部边贡献
            ii_e = in_c[pu] & in_c[pv]
            if n_c == 1:
                if diag_c[0] <= 0.0:
                    continue
                pi_h = np.asarray([rhs_c[0] / diag_c[0]], dtype=np.float64)
            else:
                r_l: List[np.ndarray] = [np.arange(n_c, dtype=np.int64)]
                c_l: List[np.ndarray] = [np.arange(n_c, dtype=np.int64)]
                if np.any(ii_e):
                    li_u = c_loc[pu[ii_e]]
                    li_v = c_loc[pv[ii_e]]
                    we_i = w_edge[ii_e]
                    np.add.at(diag_c, li_u, we_i)
                    np.add.at(diag_c, li_v, we_i)
                    r_l.extend((li_u, li_v))
                    c_l.extend((li_v, li_u))
                    d_l = [diag_c, -we_i, -we_i]
                else:
                    d_l = [diag_c]
                L_cc = coo_matrix(
                    (np.concatenate(d_l), (np.concatenate(r_l), np.concatenate(c_l))),
                    shape=(n_c, n_c),
                ).tocsc()
                try:
                    pi_h = np.asarray(spsolve(L_cc, rhs_c), dtype=np.float64).ravel()
                except Exception:
                    continue
            if pi_h.size != n_c or not np.all(np.isfinite(pi_h)) or np.any(pi_h <= 0.0):
                continue
            p_h = np.power(np.maximum(pi_h, 1.0e-12), 1.0 / float(pot_pow))
            comp_shift = float(np.max(np.abs(p_h - p_cur[comp_nodes])))
            if comp_shift > shift_gate:
                x_harm[comp_nodes] = pi_h
                void_nodes_mask[comp_nodes] = True
                if comp_shift > max_p_shift:
                    max_p_shift = comp_shift

        if not bool(np.any(void_nodes_mask)):
            return None

        # 同步按经典本构恢复被动支路流量，使 PIPE_LAW 残差在复位种子处精确为 0
        if self._mixed_active() and int(self.n_passive_flow) > 0:
            q_cl_h, _ = self._classic_passive_flow_and_deriv(x_harm[:n_nodes])
            if q_cl_h.size == int(self.n_passive_flow) and np.all(np.isfinite(q_cl_h)):
                # 仅同步至少一端位于复位空洞内的被动边，避免扰动已收敛的远端近零流状态
                pas_all = np.asarray(net.passive_edge_pos, dtype=np.int64)
                touch_v = void_nodes_mask[ei[pas_all]] | void_nodes_mask[ej[pas_all]]
                if np.any(touch_v):
                    q_slice = x_harm[self.base_passive_flow : self.base_supply_temperature]
                    q_slice[touch_v] = q_cl_h[touch_v]

        lo_b, hi_b = self.state_bounds(readonly=True)
        x_harm = np.clip(x_harm, lo_b, hi_b)
        return x_harm, void_nodes_mask, float(max_p_shift)

    def _find_terminal_ts_tr_inversion_bad_rows(
        self,
        x_cur: np.ndarray,
        *,
        active_mask: np.ndarray,
        weight_vec: np.ndarray,
        is_pseudo_mask: Optional[np.ndarray] = None,
        z_vec: Optional[np.ndarray] = None,
        min_inversion_c: float = 5.0,
    ) -> List[Tuple[int, float, float, int, int, bool]]:
        """基于热力学第二定律识别标准供热网终态同节点严重供回水温度倒挂（T_s < T_r - 5°C）的粗差测点。

        物理原理：
        - 对于无换热器与储热器的常规双管供热网（全网供水中位温度显著高于回水中位温度 >= 5°C），
          用户端仅放热不制冷，同节点稳态供水温度必然高于或等于回水温度（T_s >= T_r）。
        - 叶端（deg=1）或近零流量支路上的高权重温度坏数据因流量自由度趋零而不受水力强约束，
          若其坏值落在热力学下界 T_amb 之上（避开 Box-KKT 撞墙），常规归一化残差无法显影，
          但会制造显著的同节点供回水倒挂（例如 T_s=25°C < T_r=82°C）。
        - 返回按倒挂深度降序排列的 ``(local_row_idx, inversion_depth, safe_anchor_temp, state_col, node_pos, is_supply)``。
        """
        net = self.network
        if (
            not bool(getattr(net, "thermal", False))
            or len(getattr(net, "heat_exchangers", None) or []) > 0
            or len(getattr(net, "storages", None) or []) > 0
        ):
            return []
        n_t_states = int(self.base_enthalpy - self.base_temperature)
        if n_t_states <= 0:
            return []
        x_arr = np.asarray(x_cur, dtype=np.float64)
        if x_arr.size != int(self.state_count) or not np.all(np.isfinite(x_arr)):
            return []
        act_tbl = getattr(self.active_measurements, "table", None)
        if act_tbl is None:
            return []
        n_meas = int(act_tbl.idx.size)
        if n_meas == 0 or int(weight_vec.size) != n_meas or int(active_mask.size) != n_meas:
            return []

        sup_map = np.asarray(getattr(net, "supply_temperature_state_by_node", ()), dtype=np.int64)
        ret_map = np.asarray(getattr(net, "return_temperature_state_by_node", ()), dtype=np.int64)
        n_nodes = int(min(sup_map.size, ret_map.size))
        if n_nodes <= 0:
            return []
        exp_ret = np.asarray(getattr(net, "node_explicit_return", ()), dtype=bool)
        if exp_ret.size != n_nodes:
            exp_ret = np.zeros(n_nodes, dtype=bool)

        valid_node_m = (
            (~exp_ret)
            & (sup_map[:n_nodes] >= 0)
            & (sup_map[:n_nodes] < n_t_states)
            & (ret_map[:n_nodes] >= 0)
            & (ret_map[:n_nodes] < n_t_states)
        )
        valid_nodes = np.flatnonzero(valid_node_m)
        if valid_nodes.size < 2:
            return []

        t_vec = x_arr[self.base_temperature : self.base_enthalpy]
        ts_all = np.full(n_nodes, np.nan, dtype=np.float64)
        tr_all = np.full(n_nodes, np.nan, dtype=np.float64)
        ts_all[valid_nodes] = t_vec[sup_map[valid_nodes]]
        tr_all[valid_nodes] = t_vec[ret_map[valid_nodes]]

        ts_med = float(np.median(ts_all[valid_nodes]))
        tr_med = float(np.median(tr_all[valid_nodes]))
        # 仅作用于标准供热工况（全网供水中位数高于回水中位数 >= 5°C），严禁误伤制冷网或零温差网
        if not (np.isfinite(ts_med) and np.isfinite(tr_med) and ts_med > tr_med + 5.0):
            return []

        inv_thr = max(float(min_inversion_c), 3.0)
        inv_nodes = valid_nodes[ts_all[valid_nodes] < tr_all[valid_nodes] - inv_thr]
        if inv_nodes.size == 0:
            return []

        mt_arr = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
        dt_arr = np.asarray(act_tbl.device_type_code, dtype=np.int16)
        pos_arr = np.asarray(act_tbl.device_pos, dtype=np.int64)
        w_arr = np.asarray(weight_vec, dtype=np.float64)
        z_arr = (
            np.asarray(z_vec, dtype=np.float64)
            if (z_vec is not None and int(np.asarray(z_vec).size) == n_meas)
            else np.asarray(act_tbl.value, dtype=np.float64)
        )
        act_m = np.asarray(active_mask, dtype=bool)
        real_m = (~np.asarray(is_pseudo_mask, dtype=bool)) if (is_pseudo_mask is not None and int(is_pseudo_mask.size) == n_meas) else np.ones(n_meas, dtype=bool)

        ts_code = int(MEAS_TYPE_CODES.get("T_SUPPLY", -9999))
        tr_code = int(MEAS_TYPE_CODES.get("T_RETURN", -9999))
        node_dt = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Node", -9999))
        load_dt = int(DEVICE_TYPE_CODES.get(f"{net.prefix}Load", -9999))
        src_dts = {
            int(DEVICE_TYPE_CODES[k])
            for k in (f"{net.prefix}Source", f"{net.prefix}Station")
            if k in DEVICE_TYPE_CODES
        }
        src_np = np.asarray(getattr(net, "source_node_pos", ()), dtype=np.int64).ravel()
        ld_np = np.asarray(getattr(net, "load_supply_node_pos", getattr(net, "load_node_pos", ())), dtype=np.int64).ravel()

        ts_rows_by_node: Dict[int, List[int]] = {}
        tr_rows_by_node: Dict[int, List[int]] = {}
        elig_rows = np.flatnonzero(act_m & real_m & np.isfinite(w_arr) & (w_arr > 1.0e-3))
        for ri in elig_rows.tolist():
            mt_v = int(mt_arr[ri])
            if mt_v != ts_code and mt_v != tr_code:
                continue
            dt_v = int(dt_arr[ri])
            dp_v = int(pos_arr[ri])
            nd_p = -1
            if dt_v == node_dt and 0 <= dp_v < n_nodes:
                nd_p = dp_v
            elif dt_v == load_dt and 0 <= dp_v < int(ld_np.size):
                nd_p = int(ld_np[dp_v])
            elif dt_v in src_dts and 0 <= dp_v < int(src_np.size):
                nd_p = int(src_np[dp_v])
            if not (0 <= nd_p < n_nodes and valid_node_m[nd_p]):
                continue
            if mt_v == ts_code:
                ts_rows_by_node.setdefault(nd_p, []).append(ri)
            else:
                tr_rows_by_node.setdefault(nd_p, []).append(ri)

        if not ts_rows_by_node and not tr_rows_by_node:
            return []

        ei = np.asarray(getattr(net, "edge_i", ()), dtype=np.int64)
        ej = np.asarray(getattr(net, "edge_j", ()), dtype=np.int64)
        adj: List[List[int]] = [[] for _ in range(n_nodes)]
        for u_e, v_e in zip(ei.tolist(), ej.tolist()):
            if 0 <= u_e < n_nodes and 0 <= v_e < n_nodes and u_e != v_e:
                adj[u_e].append(v_e)
                adj[v_e].append(u_e)

        lo_b, hi_b = self.state_bounds(readonly=True)
        out_cands: List[Tuple[int, float, float, int, int, bool]] = []
        for nd_i in inv_nodes.tolist():
            ts_i = float(ts_all[nd_i])
            tr_i = float(tr_all[nd_i])
            depth = tr_i - ts_i
            if ts_i < tr_med - inv_thr:
                cand_rs = ts_rows_by_node.get(nd_i)
                if not cand_rs:
                    continue
                nb_ts = [
                    float(ts_all[nb])
                    for nb in adj[nd_i]
                    if valid_node_m[nb] and ts_all[nb] >= tr_all[nb] + 2.0 and ts_all[nb] >= tr_i + 2.0
                ]
                t_anchor = float(np.median(nb_ts)) if nb_ts else max(ts_med, tr_i + 5.0)
                s_col = int(self.base_temperature + sup_map[nd_i])
                t_anchor = float(np.clip(t_anchor, float(lo_b[s_col]) + 0.5, float(hi_b[s_col]) - 0.5))
                for ri in cand_rs:
                    zv = float(z_arr[ri])
                    if np.isfinite(zv) and zv < tr_i - inv_thr:
                        out_cands.append((int(ri), float(depth), t_anchor, s_col, int(nd_i), True))
            elif tr_i > ts_med + inv_thr:
                cand_rs = tr_rows_by_node.get(nd_i)
                if not cand_rs:
                    continue
                nb_tr = [
                    float(tr_all[nb])
                    for nb in adj[nd_i]
                    if valid_node_m[nb] and ts_all[nb] >= tr_all[nb] + 2.0 and tr_all[nb] <= ts_i - 2.0
                ]
                t_anchor = float(np.median(nb_tr)) if nb_tr else min(tr_med, ts_i - 5.0)
                r_col = int(self.base_temperature + ret_map[nd_i])
                t_anchor = float(np.clip(t_anchor, float(lo_b[r_col]) + 0.5, float(hi_b[r_col]) - 0.5))
                for ri in cand_rs:
                    zv = float(z_arr[ri])
                    if np.isfinite(zv) and zv > ts_i + inv_thr:
                        out_cands.append((int(ri), float(depth), t_anchor, r_col, int(nd_i), False))

        out_cands.sort(key=lambda item: item[1], reverse=True)
        return out_cands

    # 平启动零流量奇点停滞判据：阻尼已升至该量级且迭代步数不超过该值仍未收敛，视为所有试探步均被拒绝的完全停滞
    _FLAT_STALL_MIN_DAMPING = 10.0
    _FLAT_STALL_MAX_ITERATIONS = 16

    def _flat_start_retry_seed(self, x0: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """若本次求解从平启动出发且模型初值与之不同，返回模型初值作为停滞重试种子，否则返回 None。

        须在首次求解之前取得：首次求解结束后可能把（未收敛的）状态写回网络模型。
        """
        try:
            x_flat = self.initial_state(flat_start=True)
            if x0 is None:
                if not bool(self.params.flat_start):
                    return None
            else:
                x_used = np.asarray(x0, dtype=np.float64)
                if x_used.shape != x_flat.shape or not np.allclose(x_used, x_flat, rtol=0.0, atol=1e-12):
                    return None
            x_model = self.initial_state(flat_start=False)
            if x_model.shape != x_flat.shape or np.allclose(x_model, x_flat, rtol=1e-9, atol=1e-9):
                return None
            return x_model
        except Exception as exc:  # noqa: BLE001
            warn_suppressed_exception("流体平启动停滞重试种子构造", exc)
            return None

    def build_mixed_superset_jacobian(self, x: np.ndarray) -> csr_matrix:
        """构造全正（+1.0）流体结构超集雅可比，覆盖混合列式动态本构恢复与热力/蒸汽对流换向的全部可能非零元。"""
        plan_sup = self._get_compiled_meas_plan(self.active_measurements)
        n_m_sup = len(self.active_measurements)
        r_sup: List[np.ndarray] = []
        c_sup: List[np.ndarray] = []
        mixed_now = bool(self._mixed_active())
        if mixed_now:
            efp_r_s = plan_sup["edge_flow_passive_rows"]
            if efp_r_s.size:
                efp_p_s = plan_sup["edge_flow_passive_idx"]
                r_sup.extend((efp_r_s, efp_r_s, efp_r_s))
                c_sup.extend((
                    plan_sup["edge_flow_passive_i"],
                    plan_sup["edge_flow_passive_j"],
                    (self.base_passive_flow + efp_p_s).astype(np.int32),
                ))
            zi_r_s = plan_sup["zi_rows"]
            if zi_r_s.size and self.n_passive_flow > 0:
                prev_qd_s = self._mixed_q_deriv
                self._mixed_q_deriv = np.ones(self.n_passive_flow, dtype=np.float64)
                try:
                    fd_sup = self._build_flow_derivative_csr(np.ones(self.n_passive_flow, dtype=np.float64))
                finally:
                    self._mixed_q_deriv = prev_qd_s
                zi_inc_pos = plan_sup["zi_incidence"].copy()
                zi_inc_pos.data = np.ones(zi_inc_pos.nnz, dtype=np.float64)
                fd_sup_pos = fd_sup.copy()
                fd_sup_pos.data = np.ones(fd_sup_pos.nnz, dtype=np.float64)
                zi_sup = (zi_inc_pos @ fd_sup_pos).tocoo()
                if zi_sup.nnz > 0:
                    r_sup.append(zi_r_s[zi_sup.row].astype(np.int32, copy=False))
                    c_sup.append(zi_sup.col.astype(np.int32, copy=False))
        # 无论经典列式还是混合列式：压控源等 fallback 行依赖关联支路流量，热源 HEAT 行显式依赖供回水温度/比焓列，
        # 均须纳入结构超集避免零流或流态切换时 AAT 符号分解缺元
        fb_items_s = plan_sup.get("fallback_items")
        if fb_items_s and plan_sup.get("has_source_meas"):
            src_types_s = self._source_device_types()
            src_rows_s = []
            src_nodes_s = []
            src_th_rows_s = []
            src_th_cols_s = []
            for fb_row, fb_m in fb_items_s:
                dt_fb = str(fb_m.device_type)
                mt_fb = str(fb_m.meas_type)
                if dt_fb in src_types_s and mt_fb in ("FLOW", "FLOW_FROM", "FLOW_TO", "HEAT"):
                    sp = int(fb_m.device_pos)
                    if (
                        0 <= sp < len(self.network.source_is_pressure_controlled)
                        and bool(self.network.source_is_pressure_controlled[sp])
                    ):
                        src_rows_s.append(int(fb_row))
                        src_nodes_s.append(int(self.network.source_supply_node_pos[sp]))
                    if mt_fb == "HEAT" and 0 <= sp < len(self.network.source_supply_node_pos):
                        sup_n_s = int(self.network.source_supply_node_pos[sp])
                        ret_n_s = int(self.network.source_return_node_pos[sp])
                        if self.network.thermal:
                            c_sup_s = self.base_temperature + int(self.network.supply_temperature_state_by_node[sup_n_s])
                            c_ret_s = self.base_temperature + int(self.network.return_temperature_state_by_node[ret_n_s])
                            src_th_rows_s.extend((int(fb_row), int(fb_row)))
                            src_th_cols_s.extend((c_sup_s, c_ret_s))
                        elif self.network.steam:
                            src_th_rows_s.append(int(fb_row))
                            src_th_cols_s.append(self.base_enthalpy + sup_n_s)
            if src_th_rows_s:
                r_sup.append(np.asarray(src_th_rows_s, dtype=np.int32))
                c_sup.append(np.asarray(src_th_cols_s, dtype=np.int32))
            if src_rows_s:
                n_p_sup = int(self.network.passive_edge_pos.size)
                prev_qd_src = self._mixed_q_deriv
                if mixed_now and self.n_passive_flow > 0:
                    self._mixed_q_deriv = np.ones(self.n_passive_flow, dtype=np.float64)
                try:
                    fd_src_sup = self._build_flow_derivative_csr(np.ones(n_p_sup, dtype=np.float64))
                finally:
                    self._mixed_q_deriv = prev_qd_src
                inc_src_pos = self.network.incidence[np.asarray(src_nodes_s, dtype=np.int64)].tocsr().copy()
                inc_src_pos.data = np.ones(inc_src_pos.nnz, dtype=np.float64)
                fd_src_pos = fd_src_sup.copy()
                fd_src_pos.data = np.ones(fd_src_pos.nnz, dtype=np.float64)
                src_sup_coo = (inc_src_pos @ fd_src_pos).tocoo()
                if src_sup_coo.nnz > 0:
                    sr_arr = np.asarray(src_rows_s, dtype=np.int32)
                    r_sup.append(sr_arr[src_sup_coo.row])
                    c_sup.append(src_sup_coo.col.astype(np.int32, copy=False))
        adv_r_s = plan_sup.get("adv_rows")
        if adv_r_s is not None and adv_r_s.size:
            # 覆盖正反流向上游状态列，以及下游热损对水力势能/被动流量/受控流量的全部偏导列
            r_sup.extend((adv_r_s, adv_r_s))
            c_sup.extend((
                plan_sup["adv_state_i"].astype(np.int32, copy=False),
                plan_sup["adv_state_j"].astype(np.int32, copy=False),
            ))
            has_loss = plan_sup["adv_loss"] > 0.0
            if np.any(has_loss):
                p_idx_adv = plan_sup["adv_passive_idx"]
                pm_adv = has_loss & (p_idx_adv >= 0)
                if np.any(pm_adv):
                    r_pa = adv_r_s[pm_adv]
                    r_sup.extend((r_pa, r_pa))
                    c_sup.extend((
                        plan_sup["adv_i"][pm_adv].astype(np.int32, copy=False),
                        plan_sup["adv_j"][pm_adv].astype(np.int32, copy=False),
                    ))
                    if mixed_now:
                        r_sup.append(r_pa)
                        c_sup.append((self.base_passive_flow + p_idx_adv[pm_adv]).astype(np.int32))
                reg_adv = plan_sup["adv_reg_col"]
                rm_adv = has_loss & (reg_adv >= 0)
                if np.any(rm_adv):
                    r_sup.append(adv_r_s[rm_adv])
                    c_sup.append(reg_adv[rm_adv].astype(np.int32, copy=False))
        H_base_sup = self.jacobian_sparse(x).copy()
        if H_base_sup.nnz > 0:
            H_base_sup.data = np.ones(H_base_sup.nnz, dtype=np.float64)
        if r_sup:
            rr_s = np.concatenate(r_sup)
            cc_s = np.concatenate(c_sup)
            H_ext_sup = coo_matrix(
                (np.ones(rr_s.size, dtype=np.float64), (rr_s, cc_s)),
                shape=(n_m_sup, self.state_count),
            ).tocsr()
            H_union_sup = (H_base_sup + H_ext_sup).tocsr()
            if H_union_sup.nnz > 0:
                H_union_sup.data[:] = 1.0
            return H_union_sup
        return H_base_sup

    def reproject_thermal_balance_for_state(
        self,
        x_in: np.ndarray,
        z_in: Optional[np.ndarray] = None,
        w_in: Optional[np.ndarray] = None,
        *,
        reproj_gate: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """按当前水力流量状态对热力温度/蒸汽比焓执行精确稀疏线性重投影，消除水力 ALM 微调流向后的热平衡失配。"""
        if not (bool(getattr(self.network, "thermal", False)) or bool(getattr(self.network, "steam", False))):
            return None
        x_arr = np.asarray(x_in, dtype=np.float64)
        base_th = int(self.base_supply_temperature)
        n_th = int(self.state_count - base_th)
        if n_th <= 0 or x_arr.size != int(self.state_count):
            return None
        plan_cur = self._get_compiled_meas_plan(self.active_measurements)
        tbal_plan = plan_cur.get("tbal_plan")
        if not tbal_plan or int(np.asarray(tbal_plan.get("rows", ())).size) == 0:
            return None
        tbl_act = getattr(self.active_measurements, "table", None)
        if z_in is None:
            if tbl_act is None:
                return None
            z_vec = np.asarray(tbl_act.value, dtype=np.float64)
        else:
            z_vec = np.asarray(z_in, dtype=np.float64)
        if w_in is None:
            if tbl_act is None:
                return None
            w_vec = np.asarray(tbl_act.weight, dtype=np.float64)
        else:
            w_vec = np.asarray(w_in, dtype=np.float64)
        if z_vec.size != w_vec.size or z_vec.size == 0:
            return None
        tb_rows = np.asarray(tbal_plan["rows"], dtype=np.int64)
        valid_tb = (tb_rows >= 0) & (tb_rows < z_vec.size) & (w_vec[np.clip(tb_rows, 0, z_vec.size - 1)] > 0.0)
        if not np.any(valid_tb):
            return None
        eval_before = self.evaluate(x_arr)
        if eval_before.size != z_vec.size:
            return None
        r_tb_cur = z_vec[tb_rows[valid_tb]] - eval_before[tb_rows[valid_tb]]
        gate = float(reproj_gate) if reproj_gate is not None else (20.0 if self.network.steam else 2.0)
        if (not np.all(np.isfinite(r_tb_cur))) or float(np.max(np.abs(r_tb_cur))) <= gate:
            return None
        _, flow_cur, _ = self._flow_state_arrays(x_arr, need_derivative=False)
        if not np.all(np.isfinite(flow_cur)):
            return None
        K_tb = int(tb_rows.size)
        he_k = tbal_plan["he_k"]
        self_coeff, other_coeff, amb_rhs, act_w_tb, he_act_tb = self._thermal_balance_linear_terms(flow_cur, tbal_plan)
        act_k = valid_tb & (act_w_tb > 1.0e-6)
        if not np.any(act_k):
            return None
        row_chunks: List[np.ndarray] = []
        col_chunks: List[np.ndarray] = []
        val_chunks: List[np.ndarray] = []
        rhs_chunks: List[np.ndarray] = []
        w_chunks: List[np.ndarray] = []
        act_idx = np.flatnonzero(act_k)
        k_to_local = np.full(K_tb, -1, dtype=np.int64)
        k_to_local[act_idx] = np.arange(act_idx.size, dtype=np.int64)
        n_eq = int(act_idx.size)
        self_c_act = tbal_plan["self_col"][act_idx] - base_th
        ok_self = (self_c_act >= 0) & (self_c_act < n_th)
        row_chunks.append(np.arange(n_eq, dtype=np.int64)[ok_self])
        col_chunks.append(self_c_act[ok_self].astype(np.int64))
        val_chunks.append(self_coeff[act_idx][ok_self])
        he_loc = k_to_local[he_k]
        he_other_c = tbal_plan["he_other_col"] - base_th
        he_ok = (he_loc >= 0) & he_act_tb & (he_other_c >= 0) & (he_other_c < n_th)
        if np.any(he_ok):
            row_chunks.append(he_loc[he_ok])
            col_chunks.append(he_other_c[he_ok].astype(np.int64))
            val_chunks.append(other_coeff[he_ok])
        rhs_chunks.append(z_vec[tb_rows[act_idx]] + amb_rhs[act_idx])
        w_chunks.append(np.asarray(w_vec[tb_rows[act_idx]], dtype=np.float64))
        lin_rows = plan_cur["lin_rows"]
        if lin_rows.size:
            lin_cols = plan_cur["lin_cols"] - base_th
            lin_ok = (lin_cols >= 0) & (lin_cols < n_th) & (lin_rows >= 0) & (lin_rows < w_vec.size) & (w_vec[np.clip(lin_rows, 0, w_vec.size - 1)] >= 1.0e-4)
            if np.any(lin_ok):
                n_lin = int(np.count_nonzero(lin_ok))
                row_chunks.append(np.arange(n_eq, n_eq + n_lin, dtype=np.int64))
                col_chunks.append(lin_cols[lin_ok].astype(np.int64))
                val_chunks.append(np.asarray(plan_cur["lin_scale"][lin_ok], dtype=np.float64))
                rhs_chunks.append(z_vec[lin_rows[lin_ok]] - plan_cur["lin_offset"][lin_ok])
                w_chunks.append(np.asarray(w_vec[lin_rows[lin_ok]], dtype=np.float64))
                n_eq += n_lin
        try:
            from scipy.sparse.linalg import spsolve as _spsolve_th

            A_th = coo_matrix(
                (np.concatenate(val_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
                shape=(n_eq, n_th),
            ).tocsr()
            w_th = np.concatenate(w_chunks)
            b_th = np.concatenate(rhs_chunks)
            reg_th = 1.0e-8
            G_th = (A_th.T @ (diags(w_th) @ A_th)).tocsc() + diags(np.full(n_th, reg_th, dtype=np.float64), format="csc")
            rhs_th = np.asarray(A_th.T @ (w_th * b_th), dtype=np.float64) + reg_th * x_arr[base_th:]
            u_new = np.asarray(_spsolve_th(G_th, rhs_th), dtype=np.float64)
            if u_new.size != n_th or not np.all(np.isfinite(u_new)):
                return None
            state_lo, state_hi = self.state_bounds(readonly=True)
            x_cand = x_arr.copy()
            # 仅裁剪热力切片边界，严禁对水力切片调用 restore_pipe_law 覆盖 ALM 刚刚闭合的无源管流量状态
            x_cand[base_th:] = np.clip(u_new, state_lo[base_th:], state_hi[base_th:])
            act_w = np.isfinite(w_vec) & (w_vec > 0.0)
            if not np.any(act_w):
                return None
            r_before = z_vec[act_w] - eval_before[act_w]
            obj_before = float(np.dot(w_vec[act_w], r_before * r_before))
            eval_after = self.evaluate(x_cand)
            r_after = z_vec[act_w] - eval_after[act_w]
            obj_after = float(np.dot(w_vec[act_w], r_after * r_after))
            if np.isfinite(obj_after) and obj_after < 0.90 * obj_before:
                return x_cand
        except Exception as exc:
            warn_suppressed_exception("FluidStateEstimator.reproject_thermal_balance_for_state", exc)
        return None

    def _decoupled_thermal_irls_bad_scores(
        self,
        x: np.ndarray,
        z_in: np.ndarray,
        w_in: np.ndarray,
        protected_mask: np.ndarray,
    ) -> tuple[Dict[int, float], set[int]]:
        """在固定当前水力质量流量的纯热力线性子空间内，以强守恒权重执行 Huber-Cauchy 稳健 IRLS，
        显影因水力解耦定权 (dim_w_cap) 或高权自掩蔽 (h_ii -> 1) 而隐身的温度/比焓粗差，
        并标出与热力学混温守恒高度一致的精密健康测点以防抢先误杀。

        全程只读、不修改耦合雅可比权重，对水力压力场零扰动；仅在热力守恒残差显著冲突时触发。
        """
        if not (self.network.thermal or self.network.steam):
            return {}, set()
        base_th = int(self.base_supply_temperature)
        n_th = int(self.state_count - base_th)
        if n_th <= 0:
            return {}, set()
        plan_cur = self._get_compiled_meas_plan(self.active_measurements)
        tbal_plan = plan_cur.get("tbal_plan")
        if tbal_plan is None or int(tbal_plan["rows"].size) == 0:
            return {}, set()
        x_arr = np.asarray(x, dtype=np.float64)
        z_vec = np.asarray(z_in, dtype=np.float64)
        w_vec = np.asarray(w_in, dtype=np.float64)
        if x_arr.size != int(self.state_count) or z_vec.size != w_vec.size or z_vec.size == 0:
            return {}, set()
        tb_rows = np.asarray(tbal_plan["rows"], dtype=np.int64)
        valid_tb = (tb_rows >= 0) & (tb_rows < z_vec.size) & (w_vec[np.clip(tb_rows, 0, z_vec.size - 1)] > 0.0)
        if not np.any(valid_tb):
            return {}, set()
        eval_cur = self.evaluate(x_arr)
        if eval_cur.size != z_vec.size:
            return {}, set()
        r_tb_cur = z_vec[tb_rows[valid_tb]] - eval_cur[tb_rows[valid_tb]]
        is_steam = bool(self.network.steam)
        gate_tb = 15.0 if is_steam else 1.5
        if (not np.all(np.isfinite(r_tb_cur))) or float(np.max(np.abs(r_tb_cur))) <= gate_tb:
            return {}, set()
        _, flow_cur, _ = self._flow_state_arrays(x_arr, need_derivative=False)
        if not np.all(np.isfinite(flow_cur)):
            return {}, set()

        K_tb = int(tb_rows.size)
        he_k = tbal_plan["he_k"]
        self_coeff, other_coeff, amb_rhs, act_w_tb, he_act_tb = self._thermal_balance_linear_terms(flow_cur, tbal_plan)
        act_k = valid_tb & (act_w_tb > 1.0e-6)
        if not np.any(act_k):
            return {}, set()

        act_idx = np.flatnonzero(act_k)
        k_to_local = np.full(K_tb, -1, dtype=np.int64)
        k_to_local[act_idx] = np.arange(act_idx.size, dtype=np.int64)
        n_eq_tb = int(act_idx.size)
        self_c_act = tbal_plan["self_col"][act_idx] - base_th
        ok_self = (self_c_act >= 0) & (self_c_act < n_th)
        row_tb_chunks = [np.arange(n_eq_tb, dtype=np.int64)[ok_self]]
        col_tb_chunks = [self_c_act[ok_self].astype(np.int64)]
        val_tb_chunks = [self_coeff[act_idx][ok_self]]
        he_loc = k_to_local[he_k]
        he_other_c = tbal_plan["he_other_col"] - base_th
        he_ok = (he_loc >= 0) & he_act_tb & (he_other_c >= 0) & (he_other_c < n_th)
        if np.any(he_ok):
            row_tb_chunks.append(he_loc[he_ok])
            col_tb_chunks.append(he_other_c[he_ok].astype(np.int64))
            val_tb_chunks.append(other_coeff[he_ok])
        amb_rhs_k_scaled = amb_rhs[act_idx]
        tb_covered_cols = np.zeros(n_th, dtype=bool)
        for c_chk in col_tb_chunks:
            if c_chk.size:
                tb_covered_cols[c_chk] = True

        lin_rows_all = plan_cur["lin_rows"]
        if lin_rows_all.size == 0:
            return {}, set()
        lin_cols_all = plan_cur["lin_cols"] - base_th
        lin_scale_all = np.asarray(plan_cur["lin_scale"], dtype=np.float64)
        lin_off_all = np.asarray(plan_cur["lin_offset"], dtype=np.float64)
        lin_clip = np.clip(lin_rows_all, 0, max(w_vec.size - 1, 0))
        lin_ok = (
            (lin_cols_all >= 0)
            & (lin_cols_all < n_th)
            & (lin_rows_all >= 0)
            & (lin_rows_all < w_vec.size)
            & np.isfinite(w_vec[lin_clip])
            & (w_vec[lin_clip] > 0.0)
            & np.isfinite(z_vec[lin_clip])
            & np.isfinite(lin_scale_all)
            & np.isfinite(lin_off_all)
            & (np.abs(lin_scale_all) > 1.0e-12)
        )
        if not np.any(lin_ok):
            return {}, set()
        l_rows = lin_rows_all[lin_ok].astype(np.int64)
        l_cols = lin_cols_all[lin_ok].astype(np.int64)
        l_scale = lin_scale_all[lin_ok]
        l_off = lin_off_all[lin_ok]
        l_rhs = z_vec[l_rows] - l_off
        # 统一折算回物理状态空间 u（热网 °C / 蒸汽网 kJ/kg），消除蒸汽 ENTHALPY(scale=1)、
        # TEMPERATURE(scale=1/cp≈0.48) 与 SteamLoad:HEAT(scale=m_load/3.6) 异量纲混算与权重倒挂
        u_meas = l_rhs / l_scale
        l_w_orig = np.asarray(w_vec[l_rows], dtype=np.float64)
        l_w_state = l_w_orig * (l_scale * l_scale)
        l_prot = np.asarray(protected_mask[l_rows], dtype=bool) if protected_mask.size == w_vec.size else np.zeros(l_rows.size, dtype=bool)
        n_lin = int(l_rows.size)
        if int(np.count_nonzero(~l_prot)) < 2:
            return {}, set()

        # 构造纯热力线性算子：前 n_eq_tb 行为近硬热力学守恒约束，后 n_lin 行为状态空间折算后的节点实测
        A_tb = coo_matrix(
            (np.concatenate(val_tb_chunks), (np.concatenate(row_tb_chunks), np.concatenate(col_tb_chunks))),
            shape=(n_eq_tb, n_th),
        ).tocsr()
        b_tb = z_vec[tb_rows[act_idx]] + amb_rhs_k_scaled

        # 消除高权单点霸权（含大流量 SteamLoad:HEAT 折算刚度）：IRLS 初始上限封顶至非受保护状态空间中位权重的 4 倍
        non_prot_w = l_w_state[~l_prot]
        med_w_lin = float(np.median(non_prot_w)) if non_prot_w.size else 1.0
        w_lin_base = np.where(l_prot, l_w_state, np.minimum(l_w_state, max(4.0 * med_w_lin, 1.0e-6)))
        w_bal_hard = max(1.0e4, 100.0 * float(np.max(w_lin_base)))
        G_tb_hard = (A_tb.T @ (w_bal_hard * A_tb)).tocsc()
        rhs_tb_hard = np.asarray(A_tb.T @ (w_bal_hard * b_tb), dtype=np.float64)
        reg_eye = diags(np.full(n_th, 1.0e-6, dtype=np.float64), format="csc")
        u_anchor = np.asarray(x_arr[base_th:], dtype=np.float64)

        sig_min = 10.0 if is_steam else 0.5
        abs_bad_gate = 80.0 if is_steam else 4.0
        abs_quiet_gate = 15.0 if is_steam else 0.8
        state_lo, state_hi = self.state_bounds(readonly=True)
        th_lo = state_lo[base_th:]
        th_hi = state_hi[base_th:]
        # 节点线性实测的状态物理值（先消除明显超物理界限的 10x/归零粗差对第 0 步初值的拉扯）
        u_est = u_anchor.copy()
        w_irls = w_lin_base.copy()
        try:
            from scipy.sparse.linalg import spsolve as _spsolve_dec

            # 第 0 步用状态空间中位数先验过滤极端离群实测（如 29990 kJ/kg 或 0°C），防初始线性解被单点拉爆
            finite_np = (~l_prot) & np.isfinite(u_meas)
            if int(np.count_nonzero(finite_np)) >= 4:
                est_raw_vals = u_meas[finite_np]
                med_val = float(np.median(est_raw_vals))
                mad_val = float(np.median(np.abs(est_raw_vals - med_val))) * 1.4826
                span_init = max(abs_bad_gate, 4.0 * mad_val, 0.25 * abs(med_val))
                r0_med = np.abs(u_meas - med_val)
                w_irls = np.where(
                    l_prot,
                    w_lin_base,
                    w_lin_base / (1.0 + (r0_med / max(span_init, 1.0e-6)) ** 2),
                )

            # A_lin 为纯节点单列指示阵：A_lin^T diag(w) A_lin 严格等于对角阵 diag(bincount(l_cols, w))；
            # 预先构造带满对角的固定稀疏结构 G_base，6 轮 IRLS 仅原位刷新对角元（免去每轮稀疏乘法与加法，0-ULP 等价）
            G_base = (G_tb_hard + reg_eye).tocsc()
            if not getattr(G_base, "has_canonical_format", False):
                G_base.sum_duplicates()
            if not getattr(G_base, "has_sorted_indices", False):
                G_base.sort_indices()
            gb_ip = G_base.indptr
            gb_nnz = int(gb_ip[-1]) if gb_ip.size else 0
            gb_cols = np.repeat(np.arange(n_th, dtype=G_base.indices.dtype), np.diff(gb_ip))
            gb_diag_pos = np.flatnonzero(G_base.indices[:gb_nnz] == gb_cols)
            gb_base_diag = G_base.data[gb_diag_pos].copy() if gb_diag_pos.size == n_th else None
            rhs_base_const = rhs_tb_hard + 1.0e-6 * u_anchor

            for _it_dec in range(6):
                diag_w = np.bincount(l_cols, weights=w_irls, minlength=n_th)
                rhs_cur = rhs_base_const + np.bincount(l_cols, weights=w_irls * u_meas, minlength=n_th)
                if gb_base_diag is not None:
                    G_base.data[gb_diag_pos] = gb_base_diag + diag_w
                    G_cur = G_base
                else:
                    G_cur = (G_base + diags(diag_w, 0, format="csc")).tocsc()
                u_next = np.asarray(_spsolve_dec(G_cur, rhs_cur), dtype=np.float64)
                if u_next.size != n_th or not np.all(np.isfinite(u_next)):
                    return {}, set()
                u_est = np.clip(u_next, th_lo, th_hi)
                r_lin = u_meas - u_est[l_cols]
                r_np = np.abs(r_lin[~l_prot])
                sig_rob = max(sig_min, float(np.median(r_np)) * 1.4826) if r_np.size else sig_min
                c_cauchy = 2.5 * sig_rob
                w_irls = np.where(
                    l_prot,
                    w_lin_base,
                    w_lin_base / (1.0 + (r_lin / max(c_cauchy, 1.0e-9)) ** 2),
                )
        except Exception as exc:
            warn_suppressed_exception("FluidStateEstimator._decoupled_thermal_irls_bad_scores", exc)
            return {}, set()

        # 验证稳健解本身是否确实显著闭合了热力守恒方程（若连稳健解都闭合不了，说明水力流量方向本身失真，不强行显影）
        r_tb_rob = b_tb - np.asarray(A_tb @ u_est, dtype=np.float64)
        if (not np.all(np.isfinite(r_tb_rob))) or float(np.max(np.abs(r_tb_rob))) > 0.55 * float(np.max(np.abs(r_tb_cur))):
            return {}, set()

        pred_u = u_est[l_cols]
        r_final_u = np.abs(u_meas - pred_u)
        # 仅在受活跃热力学混温/混焓守恒约束覆盖的节点上统计背景残差尺度，
        # 严禁将无约束节点的零残差（u_est == u_meas）混入分母引发中位数/Q75 塌缩误杀。
        bg_th_mask = (~l_prot) & tb_covered_cols[l_cols]
        r_np_fin = r_final_u[bg_th_mask] if np.any(bg_th_mask) else r_final_u[~l_prot]
        sig_fin = max(sig_min, float(np.median(r_np_fin)) * 1.4826) if r_np_fin.size else sig_min
        q75_fin = float(np.percentile(r_np_fin, 75.0)) if r_np_fin.size >= 4 else sig_fin
        pred_bg = pred_u[bg_th_mask] if np.any(bg_th_mask) else pred_u[~l_prot]
        rel_np_fin = r_np_fin / np.maximum(np.abs(pred_bg), sig_min) if r_np_fin.size else np.empty(0, dtype=np.float64)
        rel_q75_fin = float(np.percentile(rel_np_fin, 75.0)) if rel_np_fin.size >= 4 else 1.0

        bad_scores: Dict[int, float] = {}
        quiet_good: set[int] = set()
        for k_l in range(n_lin):
            if l_prot[k_l]:
                continue
            r_row = int(l_rows[k_l])
            c_th = int(l_cols[k_l])
            if not tb_covered_cols[c_th]:
                continue
            d_u = float(r_final_u[k_l])
            # 还原原始物理量测空间预测值（°C / kJ/kg / kW）以精确计算物理相对误差与标称加权残差
            pred_phys_k = float(l_scale[k_l]) * float(pred_u[k_l]) + float(l_off[k_l])
            d_phys_k = abs(float(z_vec[r_row]) - pred_phys_k)
            ref_phys_k = max(abs(pred_phys_k), abs(float(l_scale[k_l])) * sig_min, 1.0e-9)
            rel_k = d_phys_k / ref_phys_k
            # 标称方差守卫：在自身原始标称权重下至少偏离 4σ，防止轻载低精度正常热力仪表被全局高精背景误杀；
            # 蒸汽比焓含 ~2500 kJ/kg 汽化潜热高基准：当背景比焓确实处于低噪稳态（rel_q75 < 1%）且单点呈现显著孤峰断层
            # （d_u > max(8*sig_fin, 5*q75_fin, abs_bad_gate)）时，允许 2.5%~8% 中幅比焓粗差显影；全员 3% 大噪场绝不误杀。
            z_nom_k = math.sqrt(max(float(l_w_orig[k_l]), 0.0)) * d_phys_k
            steam_low_noise_peak = (
                is_steam
                and ref_phys_k >= 1000.0
                and rel_k >= 0.025
                and rel_q75_fin < 0.01
                and d_u > max(8.0 * sig_fin, 5.0 * q75_fin, abs_bad_gate)
            )
            if ((d_u > max(6.0 * sig_fin, abs_bad_gate) and rel_k >= 0.08) or steam_low_noise_peak) and z_nom_k >= 4.0:
                # 纯热力守恒显著度：兼顾状态空间无量纲稳健 Z 分数与原始标称加权残差
                score_k = max(d_u / max(sig_fin, 1.0e-9), z_nom_k)
                bad_scores[r_row] = float(score_k)
            elif d_u <= min(1.5 * sig_fin, abs_quiet_gate) and rel_k < 0.015:
                quiet_good.add(r_row)
        return bad_scores, quiet_good

    def estimate(
        self,
        *,
        x0: Optional[np.ndarray] = None,
        observability: Optional[ObservabilityResult] = None,
        _weight_override: Optional[np.ndarray] = None,
        _hint_lm_damping: float = 0.0,
        _max_iter_cap: Optional[int] = None,
        _huber_irls_k: Optional[float] = None,
        _skip_terminal_alm: bool = False,
        _allow_bdr_inexact_stop: bool = False,
        _allow_curvature_stall_handoff: bool = False,
        _write_back: Optional[bool] = None,
        _allow_flat_stall_retry: bool = True,
    ) -> EstimateResult:
        """流体网络 WLS 状态估计。

        平启动时全岛压力相同、无源支路流量为零，节点比焓/温度混合守恒在零流量处不可微，可能导致
        全部试探步被拒、阻尼升至上限而完全停滞；此时若网络模型初值（E 文件状态）与平启动不同，
        则以模型初值重试一次，取收敛或目标函数更低的结果（仅作用于非限步、确为平启动起点的完整求解）。
        """
        if not self.prepared:
            self.prepare()
        # 若调用方直接传入已有 observability 跳过 analyze_observability，仍须确保受控支路本构约束已挂载
        if not self._reg_law_checked and _weight_override is None:
            _prev_am_len = len(self.active_measurements)
            self._ensure_regulated_edge_constraints()
            if len(self.active_measurements) != _prev_am_len:
                observability = None
        obs = observability or self.analyze_observability(add_pseudo=True)
        if self._mixed_enabled() and not self._mixed_active():
            # 外部传入经典布局的可观测性结果时，仍需挂载本构行并切换混合布局，并更新 obs 避免沿用旧维度
            obs = self.analyze_observability(add_pseudo=True)
        # 事务性快照：若 estimate() 在主循环、投影或写回中抛出任何异常（含 KeyboardInterrupt），无条件回滚运行态掩码与缓存
        _est_rt_snap = self.snapshot_runtime_state()
        try:
            # 自适应恢复掩码在主迭代内实时判定（二阶校正式恢复），仅在主循环结束后冻结
            self._frozen_restore_mask = None
            self._pipe_law_cliff_guard = None
            self._pipe_law_secant_q = None
            self._invalidate_phys_eval_cache()
            x = self.initial_state() if x0 is None else self._lift_state_to_layout(np.asarray(x0, dtype=np.float64).copy())
            if self._mixed_active():
                # 本构不确定度按估计起点刷新，同一次迭代内冻结
                self._refresh_pipe_law_sigma(x)
            table = getattr(self.active_measurements, "table", None)
            if table is not None and int(table.value.size) == len(self.active_measurements):
                z = np.asarray(table.value, dtype=np.float64)
                t_valid_f = np.asarray(table.valid, dtype=bool)
                base_weight = np.where(t_valid_f, np.asarray(table.weight, dtype=np.float64), 0.0)
            else:
                z = np.asarray([item.value for item in self.active_measurements], dtype=np.float64)
                base_weight = np.asarray(
                    [float(item.weight) if bool(getattr(item, "valid", True)) else 0.0 for item in self.active_measurements],
                    dtype=np.float64,
                )
            weight = (
                np.asarray(_weight_override, dtype=np.float64)
                if _weight_override is not None
                else base_weight
            )
            converged = False
            max_correction = np.inf
            objective = np.inf
            iteration = 0
            H = csr_matrix((len(z), self.state_count), dtype=np.float64)
            gain = csr_matrix((self.state_count, self.state_count), dtype=np.float64)
            minimum = 1e-12
            # CholmodAAtNormalEquationSolver 内部已遵守 get_linear_solver_preference() 并在无 MKL/CHOLMOD 时
            # 自动回退至标幺列均衡 SuperLU，因此 n>=64 始终启用该标幺管线以保持数值条件数与收敛速度
            use_aat = self.state_count >= 64
            aat_solver = (
                CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto", multi_solve=True)
                if use_aat
                else None
            )
            aat_plan: Optional[CholmodAAtNormalEquationPlan] = None
            normal_solver = NormalEquationSolver(assume_fixed_pattern=False)
            cached_z_est = None
            cached_residual = None
            cached_objective = None
            evaluated_at_final_x = False
            lm_damping = min(1.0, max(0.0, float(_hint_lm_damping)))
            backtrack_streak = 0
            stagnation_streak = 0
            high_damp_stagnation_streak = 0
            high_damp_slow_streak = 0
            low_progress_streak = 0
            damped_slow_progress_streak = 0
            damped_window_steps = 0
            damped_window_ref_obj = np.inf
            fullstep_osc_streak = 0
            curvature_damping_active = False
            singular_fail_count = 0
            singular_min_damping = 0.0
            aa_accel = AndersonAccelerator(m=5)
            tr_ctrl = NielsenTrustRegionController()
            prev_max_correction = np.inf
            tried_undamped_escape = False
            undamped_escape_count = 0
            pre_escape_max_correction = np.inf
            last_used_damping = 0.0
            self._last_aat_solver = None
            self._last_aat_solver_entry = None
            self._last_linear_factor = None
            self._last_linear_factor_entry = None
            self._last_factor_snapshot = None
            target_weight = weight.copy()
            state_scales = self.state_base_scales()
            state_lo, state_hi = self.state_bounds(readonly=True)
            # 双边积极集判定容差：与各状态物理基准同阶的相对容差（避免浮点边界抖动反复进出积极集）
            box_tol_lo = 1.0e-9 + 1.0e-7 * np.maximum(np.abs(state_lo), np.maximum(state_scales, 1.0))
            box_tol_hi = 1.0e-9 + 1.0e-7 * np.maximum(np.abs(state_hi), np.maximum(state_scales, 1.0))
            finite_lo = np.isfinite(state_lo)
            finite_hi = np.isfinite(state_hi)
            two_sided_all_states = bool(self.TWO_SIDED_ACTIVE_SET_ALL_STATES)
            phys_pair = self._physical_upper_bound_mask
            phys_hi_pot = (
                np.asarray(phys_pair[1], dtype=bool)
                if (isinstance(phys_pair, tuple) and len(phys_pair) == 2 and np.asarray(phys_pair[1]).size == self.state_count)
                else np.zeros(self.state_count, dtype=bool)
            )

            def _box_active_pinned(x_ref_b: np.ndarray, rhs_b: np.ndarray) -> np.ndarray:
                """双边积极集（Two-Sided Active Set）：贴下界且下降方向向外 (rhs<0)、或贴上界且下降方向向外 (rhs>0) 的分量固定为 0。

                对应盒约束 WLS 的 KKT 条件：被钉住分量的约化梯度指向可行域外，其拉格朗日乘子非负；
                其余自由分量在子空间内求解精确牛顿步，消除投影截断造成的贴墙慢爬。
                """
                if x_ref_b.size != self.state_count or rhs_b.size != self.state_count:
                    return np.empty(0, dtype=np.intp)
                at_lo = finite_lo & (x_ref_b <= state_lo + box_tol_lo) & (rhs_b < 0.0)
                at_hi = finite_hi & (x_ref_b >= state_hi - box_tol_hi) & (rhs_b > 0.0)
                if not two_sided_all_states:
                    # 势能 / 受控流量的宽松防发散上界仅为数值护栏而非物理约束，不作为积极集；
                    # 双边积极集作用于热力 / 比焓状态，以及由最大值原理物理包络收紧的势能上界
                    th0 = int(self.base_supply_temperature)
                    at_lo[:th0] = False
                    at_hi_phys = at_hi[:th0] & phys_hi_pot[:th0] if phys_hi_pot.size >= th0 else np.zeros(th0, dtype=bool)
                    at_hi[:th0] = at_hi_phys
                if self.n_potential > 0:
                    at_lo[: self.n_potential] |= (x_ref_b[: self.n_potential] <= minimum + 1e-9) & (rhs_b[: self.n_potential] < 0.0)
                pin_b = np.flatnonzero(at_lo | at_hi)
                if pin_b.size >= self.state_count:
                    return np.empty(0, dtype=np.intp)
                return pin_b
            _damp_metric_holder: Dict[str, Optional[np.ndarray]] = {"d": None}
            zi_active_rows = np.empty(0, dtype=np.int64)
            zi_softened = False

            # 按物理同质子块切分单域流体状态切片，用于约束感知阻尼度量的盲区一致信赖域底线（与多能求解器同口径）
            fluid_damp_blocks: List[slice] = []
            if int(self.n_potential) > 0:
                fluid_damp_blocks.append(slice(0, int(self.n_potential)))
            if int(self.base_passive_flow) > int(self.n_potential):
                fluid_damp_blocks.append(slice(int(self.n_potential), int(self.base_passive_flow)))
            if int(self.base_supply_temperature) > int(self.base_passive_flow):
                fluid_damp_blocks.append(slice(int(self.base_passive_flow), int(self.base_supply_temperature)))
            if int(self.state_count) > int(self.base_supply_temperature):
                fluid_damp_blocks.append(slice(int(self.base_supply_temperature), int(self.state_count)))

            def _constraint_mask_rows() -> Optional[np.ndarray]:
                """等式惩罚约束行掩码（本构等式行 PIPE_LAW + 紧零注入质量守恒行 FLOW_BALANCE）。"""
                if not bool(self.CONSTRAINT_AWARE_DAMPING):
                    return None
                w_arr_cm = np.asarray(weight, dtype=np.float64)
                cm_mask = (w_arr_cm > 1.0e7) if self._mixed_active() else np.zeros(w_arr_cm.size, dtype=bool)
                if zi_active_rows.size > 0 and (not zi_softened):
                    v_zi_cm = zi_active_rows[(zi_active_rows >= 0) & (zi_active_rows < cm_mask.size)]
                    if v_zi_cm.size > 0:
                        cm_mask[v_zi_cm] = True
                return cm_mask if bool(np.any(cm_mask)) else None

            def _fluid_domain_consistent_damp_diag(d_m_in: np.ndarray, diag_full_in: np.ndarray) -> np.ndarray:
                """约束感知分块一致阻尼度量：
                1) 剔除本构与紧零注入等式惩罚行，消除 Penalty-Marquardt 切向锁死；
                2) 无量测覆盖的纯盲区列按同物理子块受测列中位量测曲率补底（若整块纯盲则参考势能块量测中位尺度），
                   再对近零流奇点无源管段施加光滑衰减底线。
                """
                out_d = np.maximum(d_m_in, 1.0e-8 * np.asarray(diag_full_in, dtype=np.float64))
                pot_ref_d: Optional[float] = None
                if int(self.n_potential) > 0:
                    _dm_pot = d_m_in[: int(self.n_potential)]
                    _pos_pot = _dm_pot > 1.0e-6
                    if bool(np.any(_pos_pot)):
                        pot_ref_d = float(np.median(_dm_pot[_pos_pot]))
                for _sl_b in fluid_damp_blocks:
                    _dm_s = d_m_in[_sl_b]
                    _dg_s = diag_full_in[_sl_b]
                    if _dm_s.size == 0:
                        continue
                    _pos = _dm_s > 1.0e-6
                    if bool(np.any(_pos)):
                        _med_b = float(np.median(_dm_s[_pos]))
                        # 尺度不变相对信息盲区判据：受硬约束强耦合（diag_full > 10·d_m）但仅具微弱交叉敏度
                        # （d_m < max(1e-6, 1e-3·d_med)）的伪满秩列统一施加受 diag_full 封顶的分块一致信赖域底线
                        _rel_thr = max(1.0e-6, 1.0e-3 * _med_b)
                        _blind = (
                            ((_dm_s <= 1.0e-6) | ((_dm_s < _rel_thr) & (_dg_s > 10.0 * np.maximum(_dm_s, 1.0e-15))))
                            & (_dg_s > 1.0e-12)
                        )
                        if bool(np.any(_blind)):
                            _d_flr = np.minimum(0.25 * _med_b, _dg_s)
                            out_d[_sl_b] = np.where(_blind, np.maximum(out_d[_sl_b], _d_flr), out_d[_sl_b])
                    else:
                        _blind = (_dm_s <= 1.0e-6) & (_dg_s > 1.0e-12)
                        if bool(np.any(_blind)):
                            if pot_ref_d is not None:
                                _d_flr = np.minimum(0.25 * pot_ref_d, _dg_s)
                                out_d[_sl_b] = np.where(_blind, np.maximum(out_d[_sl_b], _d_flr), out_d[_sl_b])
                            else:
                                out_d[_sl_b] = np.where(_blind, _dg_s, out_d[_sl_b])
                return _passive_flow_damping_floor(out_d, meas_ref_diag=pot_ref_d)

            def _constraint_aware_damping_diag(H_pu_m, diag_full: np.ndarray) -> np.ndarray:
                """约束感知阻尼度量：D = diag(H_mᵀ W_m H_m)，仅计真实量测行；纯盲区按分块量测中位补底。

                数学原理：本构等式行与紧零注入守恒行刚度远大于量测信息时，Marquardt 阻尼 λ·diag(G) 会把满足约束的
                (π, q) 联合软模态整体压死（阻尼停滞即假收敛）；改用量测行对角作阻尼度量后，
                软模态的阻尼与其真实曲率同量级，约束方向仍由约束行本身刚度保证。
                """
                cm = _constraint_mask_rows()
                if cm is None or cm.size != int(H_pu_m.shape[0]):
                    return diag_full
                w_m = np.where(cm, 0.0, np.asarray(weight, dtype=np.float64))
                H_c = H_pu_m.tocsr() if getattr(H_pu_m, "format", None) != "csr" else H_pu_m
                d_m = sparse_col_sq_sum(H_c, w_m)
                return _fluid_domain_consistent_damp_diag(d_m, diag_full)

            def _constraint_aware_damping_diag_aat(A_pu_m, diag_full: np.ndarray) -> np.ndarray:
                """AAt 路径（A = D_x·Hᵀ·W^½，列对应量测行）的约束感知阻尼对角。"""
                cm = _constraint_mask_rows()
                A_c = A_pu_m.tocsc() if getattr(A_pu_m, "format", None) != "csc" else A_pu_m
                if cm is None or cm.size != int(A_c.shape[1]):
                    return diag_full
                col_of = np.repeat(np.arange(A_c.shape[1], dtype=np.int64), np.diff(A_c.indptr))
                keep = ~cm[col_of]
                d_m = np.bincount(A_c.indices[keep], weights=A_c.data[keep] * A_c.data[keep], minlength=self.state_count)
                return _fluid_domain_consistent_damp_diag(d_m, diag_full)

            def _passive_flow_damping_floor(d_in: np.ndarray, meas_ref_diag: Optional[float] = None) -> np.ndarray:
                """无源支路流量列零流奇点阻尼下限：复用公共 passive_flow_damping_floor。"""
                n_pf = int(self.n_passive_flow)
                if n_pf <= 0 or d_in.size < int(self.base_supply_temperature):
                    return d_in
                q_cur = np.asarray(x[self.base_passive_flow : self.base_supply_temperature], dtype=np.float64) if x.size == self.state_count else np.zeros(n_pf)
                sc_q = state_scales[self.base_passive_flow : self.base_supply_temperature]
                d_ref = self.passive_flow_damping_floor(q_cur, sc_q, meas_ref_diag=meas_ref_diag)
                out = d_in.copy()
                out[self.base_passive_flow : self.base_supply_temperature] = np.maximum(
                    out[self.base_passive_flow : self.base_supply_temperature], d_ref
                )
                return out

            if x.size == self.state_count:
                x = self._apply_state_ties(np.clip(x, state_lo, state_hi))
            zi_plan_rows = np.asarray(self._get_compiled_meas_plan(self.active_measurements).get("zi_rows", ()), dtype=np.int64)
            if (not self.params.flat_start) and (x0 is None) and x.size == self.state_count:
                x_flat_f = self._apply_state_ties(np.clip(self.initial_state(flat_start=True), state_lo, state_hi))
                fl_warm_diff = float(np.max(np.abs(x - x_flat_f) / np.maximum(state_scales, 1.0))) if x.size else 0.0
                if fl_warm_diff > 0.20:
                    real_fm = (target_weight > 0.0) & (target_weight <= 1.0e7)
                    if table is not None and int(table.idx.size) == target_weight.size:
                        real_fm &= (measurement_table_status_code(table) != MEAS_STATUS_PSEUDO)
                    if zi_plan_rows.size > 0:
                        v_zi_f = zi_plan_rows[(zi_plan_rows >= 0) & (zi_plan_rows < real_fm.size)]
                        real_fm[v_zi_f] = False
                    if np.any(real_fm):
                        rw_f = z - self.evaluate(x)
                        rf_f = z - self.evaluate(x_flat_f)
                        if np.all(np.isfinite(rf_f[real_fm])):
                            w_rfm = target_weight[real_fm]
                            wr_wf = np.sqrt(w_rfm) * np.abs(rw_f[real_fm])
                            wr_ff = np.sqrt(w_rfm) * np.abs(rf_f[real_fm])
                            med_wf = float(np.median(wr_wf))
                            med_ff = float(np.median(wr_ff))
                            q75_wf = float(np.percentile(wr_wf, 75))
                            q75_ff = float(np.percentile(wr_ff, 75))
                            q85_wf = float(np.percentile(wr_wf, 85))
                            q85_ff = float(np.percentile(wr_ff, 85))
                            k85_f = max(1, int(0.85 * wr_wf.size))
                            trim_wf = float(np.mean(np.partition(wr_wf, k85_f - 1)[:k85_f] ** 2))
                            trim_ff = float(np.mean(np.partition(wr_ff, k85_f - 1)[:k85_f] ** 2))
                            if (
                                not np.all(np.isfinite(rw_f[real_fm]))
                                or (med_wf > 1.5 * max(med_ff, 1.0) and med_wf > 3.5)
                                or (q75_wf > 2.0 * max(q75_ff, 1.5) and q75_wf > 7.0)
                                or (q85_wf > 2.2 * max(q85_ff, 2.0) and q85_wf > 12.0)
                                or (trim_wf > 3.5 * max(trim_ff, 2.0) and trim_wf > 25.0)
                            ):
                                x = x_flat_f
                                if self._mixed_active():
                                    self._refresh_pipe_law_sigma(x)
            zi_active_rows = zi_plan_rows[(zi_plan_rows >= 0) & (zi_plan_rows < weight.size) & (target_weight[zi_plan_rows] > 100.0)]
            zi_softened = bool(zi_active_rows.size > 0)
            if zi_softened:
                # 按初值真实标幺雅可比行范数动态归一化软启动权重：消除平启动 delta=0 处 5e4*c 奇异导数虚高导致的等压胶水陷阱，
                # 同时为纯靠零注入可观测的盲汇流节点与受控支路提供良态插值刚度
                H_init = self.jacobian_sparse(x)
                H_init_pu = H_init.copy()
                if H_init_pu.nnz > 0:
                    H_init_pu.data = H_init.data * state_scales[H_init.indices]
                init_row_sq = sparse_row_sq_sum(H_init_pu)
                real_mask = np.ones(target_weight.size, dtype=bool)
                real_mask[zi_active_rows] = False
                real_mask[target_weight > 1.0e7] = False  # 本构等式等约束行不参与真实量测行能量参考
                init_real_e = target_weight[real_mask] * init_row_sq[real_mask]
                valid_init_e = init_real_e[np.isfinite(init_real_e) & (init_real_e > 1e-12) & (init_real_e < 1e13)]
                soft_ref_e = (
                    max(float(np.percentile(valid_init_e, 85)), 0.25 * float(np.max(valid_init_e)))
                    if valid_init_e.size
                    else 100.0
                )
                zi_init_sq = np.maximum(init_row_sq[zi_active_rows], 1e-12)
                zi_max_e = float(np.max(target_weight[zi_active_rows] * zi_init_sq))
                is_short_alm_polish = (
                    (x0 is not None)
                    and (_max_iter_cap is not None and int(_max_iter_cap) <= 6)
                    and (not _skip_terminal_alm)
                    and (_huber_irls_k is None)
                )
                if is_short_alm_polish or ((x0 is not None) and np.isfinite(zi_max_e) and zi_max_e <= 5000.0 * max(soft_ref_e, 100.0)):
                    # 外部热启动状态已拉开节点压差或处于终末紧罚精修短步补跑阶段，直接沿用目标紧权重避免松弛已收敛状态
                    weight = target_weight
                    zi_softened = False
                elif x0 is not None:
                    # 外部热启动仅存在极个别局部近零压差支路导数尖峰时，仅对超阈奇异行做局部封顶软化，
                    # 严禁将全网数万个已闭合正常零注入节点一刀切降权破坏守恒流形导致限步目标暴涨
                    zi_row_e = target_weight[zi_active_rows] * zi_init_sq
                    spike_cap_e = 5000.0 * max(soft_ref_e, 100.0)
                    spike_m = zi_row_e > spike_cap_e
                    if np.any(spike_m):
                        weight = target_weight.copy()
                        sp_rows = zi_active_rows[spike_m]
                        weight[sp_rows] = np.minimum(
                            target_weight[sp_rows],
                            np.maximum(1.0, (500.0 * max(soft_ref_e, 100.0)) / zi_init_sq[spike_m]),
                        )
                    else:
                        weight = target_weight
                        zi_softened = False
                else:
                    soft_scale = 0.05 if lm_damping > 0.0 else 0.15
                    weight = target_weight.copy()
                    weight[zi_active_rows] = np.minimum(
                        target_weight[zi_active_rows],
                        np.maximum(1e-12, (soft_scale * soft_ref_e) / zi_init_sq),
                    )

            micro_damp_full_streak = 0
            micro_damp_resets = 0
            zi_mid_bridged = False
            zi_bridge_start_iter = 0

            tbal_plan_est = self._get_compiled_meas_plan(self.active_measurements).get("tbal_plan")
            has_tbal_est = tbal_plan_est is not None and int(tbal_plan_est["rows"].size) > 0
            tbal_row_mask_est: Optional[np.ndarray] = None
            if has_tbal_est and self.n_potential > 0:
                tbal_row_mask_est = np.zeros(len(self.active_measurements), dtype=bool)
                tb_r_valid = tbal_plan_est["rows"]
                tb_r_valid = tb_r_valid[(tb_r_valid >= 0) & (tb_r_valid < tbal_row_mask_est.size)]
                tbal_row_mask_est[tb_r_valid] = True

            def _reproject_thermal_balance_manifold() -> None:
                """紧零注入激活前：若软启动阶段造成盲热节点温度/比焓大幅偏离迎风混温守恒流形，按当前水力流量做精确稀疏线性重投影。"""
                nonlocal x, cached_z_est, cached_residual, cached_objective
                if not has_tbal_est or tbal_plan_est is None:
                    return
                base_th = int(self.base_supply_temperature)
                n_th = int(self.state_count - base_th)
                if n_th <= 0 or x.size != self.state_count:
                    return
                tb_rows = tbal_plan_est["rows"]
                valid_tb = (tb_rows >= 0) & (tb_rows < z.size)
                if not np.any(valid_tb):
                    return
                eval_before = self.evaluate(x)
                r_tb_cur = z[tb_rows[valid_tb]] - eval_before[tb_rows[valid_tb]]
                reproj_gate = 50.0 if self.network.steam else 10.0
                if (not np.all(np.isfinite(r_tb_cur))) or float(np.max(np.abs(r_tb_cur))) <= reproj_gate:
                    return
                _, flow_cur, _ = self._flow_state_arrays(x, need_derivative=False)
                if not np.all(np.isfinite(flow_cur)):
                    return
                K_tb = int(tb_rows.size)
                he_k = tbal_plan_est["he_k"]
                self_coeff, other_coeff, amb_rhs, act_w_tb, he_act_tb = self._thermal_balance_linear_terms(
                    flow_cur,
                    tbal_plan_est,
                )
                tb_in_range = (tb_rows >= 0) & (tb_rows < weight.size)
                w_tb_safe = np.zeros(K_tb, dtype=np.float64)
                if np.any(tb_in_range):
                    w_tb_safe[tb_in_range] = weight[tb_rows[tb_in_range]]
                act_k = valid_tb & (act_w_tb > 1.0e-6) & (w_tb_safe > 0.0)
                if not np.any(act_k):
                    return

                row_chunks: List[np.ndarray] = []
                col_chunks: List[np.ndarray] = []
                val_chunks: List[np.ndarray] = []
                rhs_chunks: List[np.ndarray] = []
                w_chunks: List[np.ndarray] = []

                act_idx = np.flatnonzero(act_k)
                k_to_local = np.full(K_tb, -1, dtype=np.int64)
                k_to_local[act_idx] = np.arange(act_idx.size, dtype=np.int64)
                n_eq = int(act_idx.size)
                self_c_act = tbal_plan_est["self_col"][act_idx] - base_th
                ok_self = (self_c_act >= 0) & (self_c_act < n_th)
                row_chunks.append(np.arange(n_eq, dtype=np.int64)[ok_self])
                col_chunks.append(self_c_act[ok_self].astype(np.int64))
                val_chunks.append(self_coeff[act_idx][ok_self])

                he_loc = k_to_local[he_k]
                he_other_c = tbal_plan_est["he_other_col"] - base_th
                he_ok = (he_loc >= 0) & he_act_tb & (he_other_c >= 0) & (he_other_c < n_th)
                if np.any(he_ok):
                    row_chunks.append(he_loc[he_ok])
                    col_chunks.append(he_other_c[he_ok].astype(np.int64))
                    val_chunks.append(other_coeff[he_ok])

                rhs_chunks.append(z[tb_rows[act_idx]] + amb_rhs[act_idx])
                w_chunks.append(np.asarray(weight[tb_rows[act_idx]], dtype=np.float64))

                # 同步纳入直测温度/比焓线性测点，防止热平衡重投影拉偏有实测锚定的源/负荷节点
                plan_cur = self._get_compiled_meas_plan(self.active_measurements)
                lin_rows = plan_cur["lin_rows"]
                if lin_rows.size:
                    lin_cols = plan_cur["lin_cols"] - base_th
                    lin_ok = (lin_cols >= 0) & (lin_cols < n_th) & (weight[lin_rows] > 1.0e-4)
                    if np.any(lin_ok):
                        n_lin = int(np.count_nonzero(lin_ok))
                        row_chunks.append(np.arange(n_eq, n_eq + n_lin, dtype=np.int64))
                        col_chunks.append(lin_cols[lin_ok].astype(np.int64))
                        val_chunks.append(np.asarray(plan_cur["lin_scale"][lin_ok], dtype=np.float64))
                        rhs_chunks.append(z[lin_rows[lin_ok]] - plan_cur["lin_offset"][lin_ok])
                        w_chunks.append(np.asarray(weight[lin_rows[lin_ok]], dtype=np.float64))
                        n_eq += n_lin

                try:
                    from scipy.sparse.linalg import spsolve as _spsolve_th

                    A_th = coo_matrix(
                        (np.concatenate(val_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
                        shape=(n_eq, n_th),
                    ).tocsr()
                    w_th = np.concatenate(w_chunks)
                    b_th = np.concatenate(rhs_chunks)
                    reg_th = 1.0e-8
                    G_th = (A_th.T @ (diags(w_th) @ A_th)).tocsc() + diags(np.full(n_th, reg_th, dtype=np.float64), format="csc")
                    rhs_th = np.asarray(A_th.T @ (w_th * b_th), dtype=np.float64) + reg_th * x[base_th:]
                    u_new = np.asarray(_spsolve_th(G_th, rhs_th), dtype=np.float64)
                    if u_new.size != n_th or not np.all(np.isfinite(u_new)):
                        return
                    x_cand = x.copy()
                    # 仅裁剪热力切片边界，严禁调用默认 restore_pipe_law=True 的 _apply_state_ties 破坏水力状态
                    x_cand[base_th:] = np.clip(u_new, state_lo[base_th:], state_hi[base_th:])
                    r_before = z - eval_before
                    obj_before = self._weighted_objective(weight, r_before)
                    r_after = z - self.evaluate(x_cand)
                    obj_after = self._weighted_objective(weight, r_after)
                    if np.isfinite(obj_after) and obj_after < 0.85 * obj_before:
                        x = x_cand
                        cached_z_est = cached_residual = cached_objective = None
                except Exception as exc:
                    warn_suppressed_exception("FluidStateEstimator.tbal_reproject", exc)

            def _activate_tight_zi(cur_iter: int = 0) -> None:
                """从软启动阶段切换至目标零注入紧权重（若平启动奇异导数曾将软权重压至近似零且零注入失衡显著，先经普通测点权重级温和桥接预对齐）。"""
                nonlocal weight, zi_softened, zi_mid_bridged, zi_bridge_start_iter, tr_ctrl, lm_damping, curvature_damping_active
                nonlocal backtrack_streak, fullstep_osc_streak, stagnation_streak, low_progress_streak
                nonlocal high_damp_stagnation_streak, high_damp_slow_streak, damped_slow_progress_streak
                nonlocal damped_window_steps, damped_window_ref_obj, tried_undamped_escape, pre_escape_max_correction
                nonlocal cached_z_est, cached_residual, cached_objective
                nonlocal micro_damp_full_streak, micro_damp_resets
                if (
                    not zi_mid_bridged
                    and (_max_iter_cap is None or int(_max_iter_cap) > 24)
                    and zi_active_rows.size > 0
                    and float(np.min(weight[zi_active_rows])) < 1e-2
                ):
                    cur_zi_r = z[zi_active_rows] - self.evaluate(x)[zi_active_rows]
                    if np.all(np.isfinite(cur_zi_r)) and float(np.max(np.abs(cur_zi_r))) > 1.0:
                        zi_mid_bridged = True
                        zi_bridge_start_iter = int(cur_iter) if cur_iter > 0 else int(iteration)
                        zi_softened = True
                        real_m_b = np.ones(target_weight.size, dtype=bool)
                        real_m_b[zi_active_rows] = False
                        pos_real_w = target_weight[real_m_b & (target_weight > 0.0) & (target_weight <= 1e6)]
                        mid_zi_w = float(np.clip(np.median(pos_real_w), 1.0, 100.0)) if pos_real_w.size else 10.0
                        prev_zi_w = weight[zi_active_rows].copy()
                        weight = target_weight.copy()
                        weight[zi_active_rows] = np.minimum(
                            target_weight[zi_active_rows],
                            np.maximum(prev_zi_w, mid_zi_w),
                        )
                    else:
                        weight = target_weight
                        zi_softened = False
                else:
                    weight = target_weight
                    zi_softened = False
                _reproject_thermal_balance_manifold()
                aa_accel.reset()
                tr_ctrl = NielsenTrustRegionController()
                lm_damping = 0.0
                curvature_damping_active = False
                backtrack_streak = 0
                fullstep_osc_streak = 0
                stagnation_streak = 0
                low_progress_streak = 0
                high_damp_stagnation_streak = 0
                high_damp_slow_streak = 0
                damped_slow_progress_streak = 0
                damped_window_steps = 0
                damped_window_ref_obj = np.inf
                tried_undamped_escape = False
                pre_escape_max_correction = np.inf
                micro_damp_full_streak = 0
                micro_damp_resets = 0
                cached_z_est = cached_residual = cached_objective = None

            shared_pin_cache = self._bdr_shared_pin_solver_cache
            pin_cache_is_shared = shared_pin_cache is not None
            pin_solver_cache: Dict[str, Any] = shared_pin_cache if pin_cache_is_shared else {}
            if (
                self._mixed_active()
                and (not self.network.steam)
                and self.state_count >= 3000
                and "solver" not in pin_solver_cache
            ):
                from secore.mkl_pardiso import is_mkl_pardiso_available as _mkl_ok, pardiso_superset_reuse_enabled as _sup_ok
                if _sup_ok() and _mkl_ok():
                    # 气/水/热混合列式动态本构恢复会逐管把 FLOW_FROM / FLOW_BALANCE 从 q_e 切向 (p_i, p_j)；
                    # 启动时一次性构造混合∪恢复∪对流联合结构超集预种 PARDISO 符号因子，消除运行期逐管触发 phase=11
                    try:
                        H_union_sup = self.build_mixed_superset_jacobian(x)
                        seed_s = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd")
                        if seed_s.seed_pardiso_upper_pattern(H_union_sup.T.tocsc()):
                            pin_solver_cache["key"] = (None, int(self.state_count))
                            pin_solver_cache["solver"] = seed_s
                    except Exception:
                        pass

            tbal_causal_active = True
            _solve_state_f: Dict[str, Any] = {
                "clean_unscaled": False,
                "H_eff": None,
                "causal_truncated": False,
                "fallback_damping": 0.0,
            }

            def _solve_step(H_cur: csr_matrix, res_cur: np.ndarray, damping_val: float, x_cur: Optional[np.ndarray] = None):
                """在无量纲标幺状态空间 x_pu = x / D_x 下组装并求解正规方程，再还原物理增量 dx = D_x * dx_pu。"""
                nonlocal aat_plan, gain
                _solve_state_f["clean_unscaled"] = False
                _solve_state_f["H_eff"] = None
                _solve_state_f["causal_truncated"] = False
                _solve_state_f["fallback_damping"] = 0.0
                x_ref = x if x_cur is None else x_cur
                if (
                    tbal_causal_active
                    and tbal_row_mask_est is not None
                    and H_cur.nnz > 0
                    and int(H_cur.shape[0]) == tbal_row_mask_est.size
                ):
                    # 物理单向因果 Gauss-Newton 算子（Hydraulic -> Thermal Causal Decoupling）：
                    # 阻断节点热混合守恒残差反向拉扯水力压力状态（消除微流奇点爆炸与盲区伪量测凑热损慢爬），保持热力 M-矩阵一阶二次收敛
                    row_ids_h = np.repeat(np.arange(int(H_cur.shape[0]), dtype=np.intp), np.diff(H_cur.indptr))
                    hyd_cross = tbal_row_mask_est[row_ids_h] & (H_cur.indices < self.base_supply_temperature)
                    if np.any(hyd_cross):
                        H_cur = H_cur.copy()
                        H_cur.data[hyd_cross] = 0.0
                        _solve_state_f["causal_truncated"] = True
                if use_aat and aat_solver is not None and H_cur.nnz > 0:
                    if not H_cur.has_sorted_indices:
                        H_cur.sort_indices()
                    if aat_plan is None or not aat_plan.matches(H_cur):
                        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H_cur)
                    A_csc, rhs_vec = aat_plan.assemble(
                        H_cur,
                        res_cur,
                        weight,
                        assume_fixed_weights=False,
                        copy_rhs=False,
                        assume_pattern_matches=True,
                    )
                    # 标幺化：A_pu = D_x * A_csc, rhs_pu = D_x * rhs_vec（对无阻尼步与阻尼步均消除跨物理量尺度差）
                    A_pu = A_csc.copy()
                    A_pu.data = A_csc.data * state_scales[A_csc.indices]
                    tag_aat_operand_version(A_pu)
                    rhs_pu = rhs_vec * state_scales
                    diag_pu = np.bincount(
                        A_pu.indices,
                        weights=A_pu.data * A_pu.data,
                        minlength=self.state_count,
                    )
                    diag_damp_aat = _constraint_aware_damping_diag_aat(A_pu, diag_pu)
                    has_pl_curv_aat = False
                    diag_g = diag_pu / np.maximum(state_scales * state_scales, 1e-24)
                    diag_damp_g_aat = diag_damp_aat / np.maximum(state_scales * state_scales, 1e-24)
                    th_col_m = np.zeros(self.state_count, dtype=bool)
                    if self.state_count > int(self.base_supply_temperature):
                        th_col_m[int(self.base_supply_temperature) :] = True
                    dead_th_f = th_col_m & (diag_pu <= 1.0e-6)
                    weak_th_f = th_col_m & (diag_pu <= 1.0e-3)
                    pinned_pot = _box_active_pinned(x_ref, rhs_vec)
                    eff_aat_damp = damping_val
                    pf_col_m_f = np.zeros(self.state_count, dtype=bool)
                    if self._mixed_active() and int(self.n_passive_flow) > 0:
                        pf_col_m_f[int(self.base_passive_flow) : int(self.base_supply_temperature)] = True
                    _deg_pf_f = np.flatnonzero(pf_col_m_f & (diag_pu <= 1.0e-10))
                    if eff_aat_damp <= 0.0 and _deg_pf_f.size > 0:
                        # 仅对近零流退化无源管段追加局部微柱，避免全网无阻尼步误切入全局 1e-4 阻尼
                        _E_dpf_f = csc_matrix(
                            (
                                np.full(int(_deg_pf_f.size), 1.0e-3, dtype=np.float64),
                                _deg_pf_f.astype(np.int32, copy=False),
                                np.arange(int(_deg_pf_f.size) + 1, dtype=np.int32),
                            ),
                            shape=(self.state_count, int(_deg_pf_f.size)),
                        )
                        A_pu = sp_hstack([A_pu, _E_dpf_f], format="csc")
                        has_pl_curv_aat = True
                    if has_pl_curv_aat:
                        tag_aat_operand_version(A_pu)
                    if eff_aat_damp <= 0.0 and bool(np.any((~dead_th_f) & (~pf_col_m_f) & (diag_pu <= 1e-10))):
                        eff_aat_damp = 1e-4
                    zero_mask_aat = (diag_pu <= 1e-12) | dead_th_f
                    if eff_aat_damp > 0.0:
                        # 在标幺正规方程上叠加 Jacobi 列均衡 Marquardt 相对阻尼（混合列式下阻尼度量仅取真实量测行贡献）
                        _damp_metric_holder["d"] = diag_damp_g_aat
                        col_scale = np.where(zero_mask_aat, 1.0, 1.0 / np.sqrt(np.maximum(diag_damp_aat, 1e-12)))
                        A_scaled = A_pu.copy()
                        A_scaled.data = A_pu.data * col_scale[A_scaled.indices]
                        tag_aat_operand_version(A_scaled)
                        rhs_scaled = np.where(zero_mask_aat, 0.0, rhs_pu * col_scale)
                        if pinned_pot.size > 0:
                            dx_scaled, ok_pin = solve_box_pinned_normal_equations(
                                A_scaled,
                                None,
                                rhs_scaled,
                                pinned_pot,
                                damping=eff_aat_damp,
                                solver_cache=pin_solver_cache,
                                auto_scale=False,
                            )
                            if not ok_pin:
                                raise RuntimeError("Pinned fluid AAt solve failed")
                        else:
                            dx_scaled, _ = aat_solver.solve(
                                A_scaled,
                                rhs_scaled,
                                return_factor_diag=False,
                                damping=eff_aat_damp,
                                auto_scale=False,
                            )
                        dx_pu = np.where(zero_mask_aat, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                        if bool(np.any(weak_th_f & (~zero_mask_aat))):
                            wth_a = weak_th_f & (~zero_mask_aat)
                            sh_a = diag_pu[wth_a] / (diag_pu[wth_a] + 1.0e-2)
                            dx_pu[wth_a] *= sh_a
                            rhs_vec = rhs_vec.copy()
                            rhs_vec[wth_a] *= sh_a
                    else:
                        if pinned_pot.size > 0:
                            dx_raw, ok_pin = solve_box_pinned_normal_equations(
                                A_pu, None, rhs_pu, pinned_pot, damping=0.0, solver_cache=pin_solver_cache
                            )
                            if not ok_pin:
                                raise RuntimeError("Pinned fluid AAt solve failed")
                        else:
                            dx_raw, _ = aat_solver.solve(
                                A_pu,
                                rhs_pu,
                                return_factor_diag=False,
                                damping=0.0,
                            )
                            if not bool(np.any(weak_th_f)) and not bool(np.any(dead_th_f)) and not has_pl_curv_aat:
                                _solve_state_f["clean_unscaled"] = True
                                _solve_state_f["H_eff"] = H_cur
                        dx_pu = np.asarray(dx_raw, dtype=np.float64)
                        if dx_pu.size and bool(np.any(weak_th_f)):
                            dx_pu = dx_pu.copy()
                            dx_pu[dead_th_f] = 0.0
                            wth_a = weak_th_f & (~dead_th_f)
                            if bool(np.any(wth_a)):
                                sh_a = diag_pu[wth_a] / (diag_pu[wth_a] + 1.0e-2)
                                dx_pu[wth_a] *= sh_a
                            rhs_vec = rhs_vec.copy()
                            rhs_vec[dead_th_f] = 0.0
                            if bool(np.any(wth_a)):
                                rhs_vec[wth_a] *= sh_a
                        if dx_pu.size:
                            dyn_jump_ref = np.maximum(1.0, np.abs(x_ref) / np.maximum(1.0, state_scales))
                            if self.n_regulated > 0:
                                reg_sl = slice(self.base_regulated_flow, self.end_regulated_flow)
                                dyn_jump_ref[reg_sl] = np.maximum(dyn_jump_ref[reg_sl], 20.0)
                        else:
                            dyn_jump_ref = np.ones(0, dtype=np.float64)
                        if dx_pu.size and ((not np.all(np.isfinite(dx_pu))) or float(np.max(np.abs(dx_pu) / dyn_jump_ref)) > 200.0):
                            # 无阻尼步出现超巨幅标幺跳变（近奇异方向）：按约束感知阻尼度量启用微幅阻尼重算安全方向
                            _solve_state_f["clean_unscaled"] = False
                            _solve_state_f["H_eff"] = None
                            _damp_metric_holder["d"] = diag_damp_g_aat
                            col_scale = np.where(zero_mask_aat, 1.0, 1.0 / np.sqrt(np.maximum(diag_damp_aat, 1e-12)))
                            A_scaled = A_pu.copy()
                            A_scaled.data = A_pu.data * col_scale[A_scaled.indices]
                            tag_aat_operand_version(A_scaled)
                            rhs_scaled = np.where(zero_mask_aat, 0.0, rhs_pu * col_scale)
                            if pinned_pot.size > 0:
                                dx_scaled, ok_pin = solve_box_pinned_normal_equations(
                                    A_scaled,
                                    None,
                                    rhs_scaled,
                                    pinned_pot,
                                    damping=1e-3,
                                    solver_cache=pin_solver_cache,
                                    auto_scale=False,
                                )
                                if ok_pin:
                                    dx_pu = np.where(zero_mask_aat, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                                    _solve_state_f["fallback_damping"] = 1e-3
                            else:
                                dx_scaled, _ = aat_solver.solve(
                                    A_scaled,
                                    rhs_scaled,
                                    return_factor_diag=False,
                                    damping=1e-3,
                                    auto_scale=False,
                                )
                                dx_pu = np.where(zero_mask_aat, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                                _solve_state_f["fallback_damping"] = 1e-3
                    if bool(np.any(dead_th_f)):
                        rhs_vec = np.where(dead_th_f, 0.0, rhs_vec)
                    if pinned_pot.size > 0:
                        dx_pu[pinned_pot] = 0.0
                    dx_out = dx_pu * state_scales
                    return dx_out, rhs_vec, diag_g, pinned_pot
                # 中小规模路径同样在标幺状态空间 H_pu = H * D_x 组装良态正规方程
                H_pu = H_cur.copy()
                if H_pu.nnz > 0:
                    H_pu.data = H_cur.data * state_scales[H_cur.indices]
                weighted_H_pu = diags(weight) @ H_pu
                gain_pu = (H_pu.T @ weighted_H_pu).tocsc()
                rhs_pu = np.asarray(H_pu.T @ (weight * res_cur), dtype=np.float64)
                rhs_vec = rhs_pu / np.maximum(state_scales, 1e-12)
                diag_pu = np.asarray(gain_pu.diagonal(), dtype=np.float64)
                diag_damp_n = _constraint_aware_damping_diag(H_pu, diag_pu)
                diag_g = diag_pu / np.maximum(state_scales * state_scales, 1e-24)
                diag_damp_g_n = diag_damp_n / np.maximum(state_scales * state_scales, 1e-24)
                th_col_n = np.zeros(self.state_count, dtype=bool)
                if self.state_count > int(self.base_supply_temperature):
                    th_col_n[int(self.base_supply_temperature) :] = True
                dead_th_n = th_col_n & (diag_pu <= 1.0e-6)
                if bool(np.any(dead_th_n)):
                    rhs_vec = np.where(dead_th_n, 0.0, rhs_vec)
                pinned_pot = _box_active_pinned(x_ref, rhs_vec)
                zero_diag_mask = (diag_pu <= 1e-12) | dead_th_n
                if damping_val > 0.0 or bool(np.any(zero_diag_mask)):
                    _damp_metric_holder["d"] = diag_damp_g_n
                    col_scale = np.where(zero_diag_mask, 1.0, 1.0 / np.sqrt(np.maximum(diag_damp_n, 1e-12)))
                    D_scale = diags(col_scale, format="csc")
                    scaled_g = (D_scale @ gain_pu @ D_scale).tocsc()
                    # 无阻尼步仅对零对角/死热力列加单位护底，严禁对自由列施加隐式全局 1e-6 阻尼破坏牛顿二次收敛
                    eff_damp = float(damping_val) if damping_val > 0.0 else 0.0
                    diag_add = np.where(zero_diag_mask, 1.0 + eff_damp, eff_damp)
                    gain_reg = (scaled_g + diags(diag_add, format="csc")).tocsc()
                    rhs_scaled = np.where(zero_diag_mask, 0.0, rhs_pu * col_scale)
                    if pinned_pot.size > 0:
                        dx_scaled, ok_pin = solve_box_pinned_normal_equations(
                            None, gain_reg, rhs_scaled, pinned_pot, damping=0.0
                        )
                        if not ok_pin:
                            raise RuntimeError("Pinned fluid normal solve failed")
                    else:
                        dx_scaled, _ = normal_solver.solve(gain_reg, rhs_scaled, return_factor_diag=False)
                    dx_pu = np.where(zero_diag_mask, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                else:
                    if pinned_pot.size > 0:
                        dx_pu, ok_pin = solve_box_pinned_normal_equations(
                            None, gain_pu, rhs_pu, pinned_pot, damping=0.0
                        )
                        if not ok_pin:
                            raise RuntimeError("Pinned fluid normal solve failed")
                    else:
                        dx_pu, _ = normal_solver.solve(gain_pu, rhs_pu, return_factor_diag=False)
                        _solve_state_f["clean_unscaled"] = True
                        _solve_state_f["H_eff"] = H_cur
                if pinned_pot.size > 0:
                    dx_pu[pinned_pot] = 0.0
                dx_raw = np.asarray(dx_pu, dtype=np.float64) * state_scales
                gain = None
                return dx_raw, rhs_vec, diag_g, pinned_pot

            eff_fluid_max_iter = (
                min(int(self.max_iter), max(1, int(_max_iter_cap)))
                if _max_iter_cap is not None
                else int(self.max_iter)
            )
            huber_base_weight: Optional[np.ndarray] = None
            huber_real_mask: Optional[np.ndarray] = None
            huber_irls_frozen = False
            huber_irls_warmup_cap = 14
            if _huber_irls_k is not None and float(_huber_irls_k) > 0.0:
                huber_base_weight = target_weight.copy()
                huber_real_mask = (huber_base_weight > 0.0) & (huber_base_weight <= 1.0e5)
                if zi_plan_rows.size > 0:
                    valid_zi = zi_plan_rows[(zi_plan_rows >= 0) & (zi_plan_rows < huber_real_mask.size)]
                    huber_real_mask[valid_zi] = False
                # 同步保护热力/比焓混合守恒行（TS_BALANCE/TR_BALANCE/H_BALANCE）与内部保秩伪量测，严禁 Huber IRLS 降权放飞
                if table is not None and int(table.idx.size) == int(huber_real_mask.size):
                    st_h_f = measurement_table_status_code(table)
                    mt_h_f = np.asarray(table.meas_type_code, dtype=np.int16)
                    th_bal_codes = tuple(
                        int(MEAS_TYPE_CODES[k]) for k in ("TS_BALANCE", "TR_BALANCE", "H_BALANCE", "FLOW_BALANCE", "PIPE_LAW", "REG_LAW") if k in MEAS_TYPE_CODES
                    )
                    huber_real_mask &= (st_h_f != MEAS_STATUS_PSEUDO)
                    if th_bal_codes:
                        huber_real_mask &= ~np.isin(mt_h_f, th_bal_codes)

            self._cur_solve_iter = 99
            frozen_steps_f = 0
            frozen_fail_count_f = 0
            # 末次计算的尺度归一 GN 修正量（收敛质量分级用，不随驻点判据改写 max_correction 而变化）
            gn_step_rel_f = np.inf
            conv_tag_f = [None]  # 收敛判据分类：False=严格判据（修正量/统计驻点证书）接受，True=驻点/停滞判据接受
            last_factor_x_disp_f = 0.0
            prev_step_clean_undamped_f = False
            prev_factor_clean_unscaled_f = False
            last_H_eff_frozen_f = None
            prev_rel_correction_f = np.inf
            last_diag_g_frozen_f: Optional[np.ndarray] = None
            _bdr_plateau_state: dict = {"domain": "fluid"}  # BDR 中间轮次残差空间平台早停状态（每次估计调用独立）
            # 辅助护栏与倍增驻点门限基准容差：防止放宽 tol（如 1e-5）时被 10x~5000x 放大引发粗态伪收敛
            tol_guard_f = min(float(self.tol), 1.0e-7)
            last_loop_iter_f = 99
            _far_es_retries = 0
            _fluid_obj_window: List[float] = []
            bdr_inexact_streak = 0
            bdr_inexact_stopped = False
            f_curv_streak = 0
            fluid_curv_stall_exited = False
            dx: Optional[np.ndarray] = None
            kkt_inf = np.inf
            cm_pot_balanced_ok = False
            try:
                for iteration in range(1, eff_fluid_max_iter + 1):
                    self._cur_solve_iter = iteration
                    last_loop_iter_f = iteration
                    mixed_refreshed_f = False
                    if self._mixed_active() and iteration in (2, 4):
                        self._refresh_pipe_law_sigma(x)
                        cached_z_est = cached_residual = cached_objective = None
                        aa_accel.reset()
                        tr_ctrl.reset()
                        damped_window_steps = 0
                        damped_window_ref_obj = np.inf
                        mixed_refreshed_f = True
                    H_step = None
                    if cached_z_est is not None:
                        z_est = cached_z_est
                        residual = cached_residual
                        objective = cached_objective
                        cached_z_est = cached_residual = cached_objective = None
                    else:
                        z_est = self.evaluate(x)
                        residual = z - z_est
                        objective = self._weighted_objective(weight, residual)
                    # 独立两阶段 Schweppe-GM Huber IRLS（脱离 cached_z_est is None 嵌套，避免第 2 步起退化为静态 WLS）
                    if huber_base_weight is not None and huber_real_mask is not None and (not huber_irls_frozen):
                        if iteration > huber_irls_warmup_cap:
                            huber_irls_frozen = True
                        else:
                            hk_f = float(_huber_irls_k)
                            H_step = self.jacobian_sparse(x)
                            H_gm = H_step
                            if issparse(H_step) and H_step.nnz > 0 and state_scales.size == int(H_step.shape[1]):
                                H_csr_gm = H_step if getattr(H_step, "format", None) == "csr" else H_step.tocsr()
                                H_gm = H_csr_gm.copy()
                                H_gm.data = H_csr_gm.data * state_scales[H_csr_gm.indices]
                            base_cur_w = weight if zi_softened else huber_base_weight
                            w_gm_eff, w_gm_changed = compute_schweppe_gm_weights(
                                H_gm,
                                residual,
                                huber_base_weight,
                                huber_real_mask,
                                hk_f,
                                current_weights=base_cur_w,
                            )
                            if w_gm_changed:
                                weight = w_gm_eff
                                objective = self._weighted_objective(weight, residual)

                    # 主迭代冻结因子（严格限定上步为无缩放无阻尼纯净分解，且沿用与分解完全一致的 H_eff 保持水力→热力因果解耦）
                    dx = None
                    rhs = None
                    diag_g = None
                    pinned_pot = np.empty(0, dtype=np.intp)
                    step_damping = lm_damping
                    _damp_metric_holder["d"] = None
                    used_frozen_step_f = False
                    fluid_extrapolated_this_iter = False
                    if (
                        use_aat
                        and aat_solver is not None
                        and self.state_count >= 500
                        and step_damping == 0.0
                        and huber_base_weight is None
                        and not mixed_refreshed_f
                        and not zi_softened
                        and prev_factor_clean_unscaled_f
                        and last_H_eff_frozen_f is not None
                        and H is not None
                        and H_step is None
                        and prev_step_clean_undamped_f
                        and prev_rel_correction_f < 5e-2
                        and last_factor_x_disp_f < 0.12
                        and frozen_steps_f < 3
                        and frozen_fail_count_f < 2
                    ):
                        rhs_f_try = np.asarray(last_H_eff_frozen_f.T @ (weight * residual), dtype=np.float64).ravel()
                        if rhs_f_try.size == self.state_count and _box_active_pinned(x, rhs_f_try).size == 0:
                            dx_pu_try = aat_solver.solve_with_cached_factor(rhs_f_try * state_scales)
                            if dx_pu_try is not None and dx_pu_try.size == self.state_count and np.all(np.isfinite(dx_pu_try)):
                                dx_f_try = dx_pu_try * state_scales
                                rel_f_try = float(np.max(np.abs(dx_f_try) / np.maximum(state_scales, 1.0)))
                                if rel_f_try < self.tol or rel_f_try <= 0.45 * prev_rel_correction_f:
                                    dx = dx_f_try
                                    rhs = rhs_f_try
                                    diag_g = last_diag_g_frozen_f
                                    used_frozen_step_f = True
                                else:
                                    frozen_fail_count_f += 1
                    if not used_frozen_step_f:
                        H = H_step if H_step is not None else self.jacobian_sparse(x)
                        try:
                            dx, rhs, diag_g, pinned_pot = _solve_step(H, residual, step_damping)
                            _fb_d_f = float(_solve_state_f.get("fallback_damping", 0.0))
                            if _fb_d_f > step_damping:
                                step_damping = _fb_d_f
                        except (MatrixRankWarning, RuntimeError, ValueError):
                            dx = None
                    if dx is None or (dx.size and not np.all(np.isfinite(dx))):
                        if step_damping == 0.0:
                            singular_fail_count += 1
                            if singular_fail_count >= 2:
                                # 多次无阻尼分解奇异说明当前结构秩亏，锁定微幅安全底线防止反复归零撞奇异
                                singular_min_damping = max(singular_min_damping, 1e-6)
                        # 数值病态或近零流量奇异时分级启用 Marquardt 相对阻尼扶正方向
                        for beta_try in (1e-4, 1e-2, 1e-1, 1.0, 10.0):
                            if beta_try <= step_damping:
                                continue
                            try:
                                dx_try, rhs_try, diag_try, pin_try = _solve_step(H, residual, beta_try)
                                if dx_try.size == self.state_count and np.all(np.isfinite(dx_try)):
                                    dx, rhs, diag_g, pinned_pot = dx_try, rhs_try, diag_try, pin_try
                                    step_damping = beta_try
                                    lm_damping = beta_try
                                    break
                            except (MatrixRankWarning, RuntimeError, ValueError):
                                continue
                    if dx is None or (dx.size and not np.all(np.isfinite(dx))):
                        break

                    last_used_damping = step_damping
                    # 快路径短路：仅当无源管道流量步长出现超阈值暴冲 (>1.5 sc) 时才扫描纯从属列，常规收敛步零额外开销
                    slave_pf_mask_f = np.zeros(0, dtype=bool)
                    has_slave_pf_f = False
                    dx_orig_for_slope_f = dx
                    _in_bdr_sl_f = bool(_allow_bdr_inexact_stop or (self._bdr_iter_accum is not None))
                    if (
                        (not _in_bdr_sl_f)
                        and (not zi_softened)
                        and self._mixed_active()
                        and self.n_passive_flow > 0
                        and H is not None
                        and dx.size == self.state_count
                    ):
                        _s0_f, _s1_f = int(self.base_passive_flow), int(self.base_supply_temperature)
                        _sc_sl_f = np.maximum(state_scales[_s0_f:_s1_f], 1.0)
                        if float(np.max(np.abs(dx[_s0_f:_s1_f]) / _sc_sl_f)) > 8.0:
                            _cand_sl_f = self._find_slave_passive_flow_mask(H)
                            if _cand_sl_f.size > 0 and bool(np.any(_cand_sl_f)):
                                _x_sl_try = np.clip(x + dx, state_lo, state_hi)
                                if self.n_potential > 0:
                                    _x_sl_try[: self.n_potential] = np.maximum(_x_sl_try[: self.n_potential], minimum)
                                _x_sl_ret = self._retract_masked_pipe_flows_exact(
                                    _x_sl_try, _cand_sl_f, state_lo=state_lo, state_hi=state_hi
                                )
                                _dq_exact_sl = _x_sl_ret[_s0_f:_s1_f] - x[_s0_f:_s1_f]
                                _dq_tan_sl = dx[_s0_f:_s1_f]
                                _blow_sl = _cand_sl_f & (np.abs(_dq_tan_sl) > np.maximum(8.0 * np.abs(_dq_exact_sl), 8.0 * _sc_sl_f))
                                if bool(np.any(_blow_sl)):
                                    slave_pf_mask_f = _blow_sl
                                    has_slave_pf_f = True
                                    dx = dx.copy()
                                    dx[_s0_f:_s1_f][_blow_sl] = _dq_exact_sl[_blow_sl]
                    max_correction = float(np.max(np.abs(dx))) if dx.size else 0.0
                    fixed_scale = np.maximum(state_scales, 1.0)
                    rel_correction = (
                        float(np.max(np.abs(dx) / fixed_scale)) if dx.size else 0.0
                    )
                    gn_step_rel_f = rel_correction
                    if self.verbose:
                        print(
                            f"Iter {iteration}: objective={objective:.6e}, "
                            f"max_dx={max_correction:.6e}, rel_dx={rel_correction:.3e}, "
                            f"damp={step_damping:.2e}, residual={np.linalg.norm(residual, np.inf):.6e}"
                        )
                    # 单向因果截断下，仅当热混合平衡存在显著非零失配 (tbal_u_max > 3.0) 时才启用完整耦合梯度检验全系统 KKT，
                    # 若热平衡全网落入高斯微噪区 (<= 3.0) 则保持有效梯度与求解器严格一致杜绝因果死锁；
                    # 线搜索斜率 ls_slope 始终与实际生成 dx 的有效梯度 rhs 对齐。
                    rhs_true_f = rhs
                    if _solve_state_f["causal_truncated"] and H is not None and H.shape[0] == weight.size:
                        _tb_u_max_f = 0.0
                        if tbal_row_mask_est is not None and bool(np.any(tbal_row_mask_est)):
                            _tb_rf = residual[tbal_row_mask_est]
                            _tb_wf = weight[tbal_row_mask_est]
                            if _tb_rf.size > 0 and np.all(np.isfinite(_tb_rf)):
                                _tb_u_max_f = float(np.max(np.sqrt(np.maximum(_tb_wf, 0.0)) * np.abs(_tb_rf)))
                        if _tb_u_max_f > 3.0:
                            rhs_true_f = np.asarray(H.T @ (weight * residual), dtype=np.float64).ravel()
                    if rhs_true_f is not None and diag_g is not None and rhs_true_f.size > 0:
                        eff_lo_kkt = state_lo.copy()
                        if self.n_potential > 0:
                            eff_lo_kkt[: self.n_potential] = np.maximum(eff_lo_kkt[: self.n_potential], minimum)
                        box_m_kkt = np.maximum(box_tol_lo, box_tol_hi)
                        _, kkt_inf = projected_box_kkt_residual(
                            x,
                            rhs_true_f,
                            diag_g,
                            np.arange(self.state_count, dtype=np.intp),
                            eff_lo_kkt,
                            state_hi,
                            margin=box_m_kkt,
                            state_scales=fixed_scale,
                            diag_floor=1e-12,
                        )
                    else:
                        kkt_inf = np.inf
                    cm_pot_balanced_ok = True
                    is_lin_pot_net = float(self.network.potential_power) == 1.0
                    if is_lin_pot_net and self.n_potential >= 2 and H is not None and rhs_true_f is not None and rhs_true_f.size == self.state_count:
                        pot_x_cur = x[: self.n_potential]
                        pot_lo_eff = np.maximum(state_lo[: self.n_potential], minimum) + box_tol_lo[: self.n_potential]
                        pot_hi_eff = state_hi[: self.n_potential] - box_tol_hi[: self.n_potential]
                        free_pot_m = (pot_x_cur > pot_lo_eff) & (pot_x_cur < pot_hi_eff)
                        if int(np.count_nonzero(free_pot_m)) >= 2:
                            v_cm0 = np.zeros(self.state_count, dtype=np.float64)
                            v_cm0[: self.n_potential][free_pot_m] = 1.0
                            hv_cm0 = np.asarray(H @ v_cm0, dtype=np.float64).ravel()
                            c_cm0 = self._weighted_objective(weight, hv_cm0)
                            g_cm0 = float(np.sum(rhs_true_f[: self.n_potential][free_pot_m]))
                            pot_sc_med = max(float(np.median(fixed_scale[: self.n_potential])), 1.0)
                            if c_cm0 > 1.0e-12 and (abs(g_cm0) / (c_cm0 * pot_sc_med)) > max(1.0e-4, 100.0 * self.tol):
                                cm_pot_balanced_ok = False
                    pred_drop = (
                        float(np.dot(rhs_true_f, dx))
                        if (rhs_true_f is not None and rhs_true_f.size == dx.size and np.all(np.isfinite(dx)))
                        else 0.0
                    )
                    # 单向因果截断进入局部吸引域或失去真实下降性时，立即切换回完整精确二阶解析雅可比
                    if (
                        tbal_causal_active
                        and _solve_state_f["causal_truncated"]
                        and (not zi_softened)
                        and iteration < eff_fluid_max_iter
                        and (
                            pred_drop <= 0.0
                            or (iteration >= 8 and rel_correction < 1.0e-2)
                            or (max_correction < 10.0 * self.tol or rel_correction < 10.0 * self.tol)
                        )
                    ):
                        tbal_causal_active = False
                        aa_accel.reset()
                        tr_ctrl.reset()
                        prev_factor_clean_unscaled_f = False
                        last_H_eff_frozen_f = None
                        prev_step_clean_undamped_f = False
                        continue
                    conv_obj_tol = max(1e-12, 1e-9 * (abs(objective) + 1.0))
                    soft_rel_gate = max(5e-4, 50.0 * tol_guard_f) if zi_mid_bridged else max(1.0e-5, 10.0 * tol_guard_f)
                    soft_init_done = bool(
                        zi_softened and (not zi_mid_bridged) and iteration >= max(6, min(12, int(0.22 * eff_fluid_max_iter)))
                    )
                    bridge_budget_done = bool(
                        zi_mid_bridged and zi_softened and (iteration - zi_bridge_start_iter) >= max(8, min(14, int(0.25 * eff_fluid_max_iter)))
                    )
                    if soft_init_done or bridge_budget_done or (
                        zi_softened
                        and iteration >= 2
                        and pred_drop <= max(1e-6, (1e-3 if zi_mid_bridged else 1e-4) * (abs(objective) + 1.0))
                        and (
                            (
                                (rel_correction < soft_rel_gate or (step_damping == 0.0 and max_correction < 10.0 * tol_guard_f))
                                and kkt_inf <= max(1e-3, 500.0 * tol_guard_f)
                            )
                            or (
                                step_damping > 0.0
                                and rel_correction < max(soft_rel_gate, 5e-5, 50.0 * tol_guard_f)
                                and kkt_inf <= max(1e-3, 500.0 * tol_guard_f)
                            )
                        )
                    ):
                        _activate_tight_zi(iteration)
                        continue
                    def _try_apply_final_dx() -> bool:
                        nonlocal x, z_est, residual, objective, cached_z_est, cached_residual, cached_objective
                        if pred_drop <= 0.0 or dx.size == 0 or not np.all(np.isfinite(dx)):
                            return False
                        pot_end_frac = 0.25 if float(self.network.potential_power) > 1.0 else 0.20
                        pf_end = (
                            np.maximum(minimum, pot_end_frac * x[: self.n_potential])
                            if self.n_potential > 0
                            else minimum
                        )
                        raw_end = np.clip(x + dx, state_lo, state_hi)
                        if self.n_potential > 0:
                            raw_end[: self.n_potential] = np.maximum(raw_end[: self.n_potential], pf_end)
                        cand_end = self._apply_state_ties(raw_end)
                        cz_end = self.evaluate(cand_end)
                        cr_end = z - cz_end
                        co_end = self._weighted_objective(weight, cr_end)
                        if np.isfinite(co_end) and co_end <= objective + max(1e-14, 1e-11 * (abs(objective) + 1.0)):
                            x = cand_end
                            z_est = cz_end
                            residual = cr_end
                            objective = co_end
                            cached_z_est = None
                            cached_residual = None
                            cached_objective = np.nan
                            return True
                        return False

                    if (
                        step_damping == 0.0
                        and (max_correction < self.tol or rel_correction < self.tol)
                        and kkt_inf <= max(1e-5, 10.0 * tol_guard_f)
                        and pred_drop <= conv_obj_tol
                    ):
                        if zi_softened and iteration < eff_fluid_max_iter:
                            _activate_tight_zi()
                            continue
                        stepped_end = _try_apply_final_dx()
                        conv_tag_f[0] = False
                        converged = True
                        evaluated_at_final_x = (not stepped_end) and (not used_frozen_step_f)
                        break
                    if (
                        step_damping == 0.0
                        and (not zi_softened)
                        and np.isfinite(pred_drop)
                        and 0.0 <= pred_drop <= float(self.STATIONARITY_CERT_CHI2)
                    ):
                        # 统计驻点证书（Fisher 信息 SNR² 核心子空间守卫）：
                        # 满步 GN 步长在后验协方差度量下不足 sqrt(ε) 个标准差（ε = 5e-4 → 约 0.022σ），
                        # 仅对有有效信息支撑的核心状态（无量纲信噪比 G_jj * scale_j^2 >= 1.0）校验相对步长，
                        # 防止极弱伪量测盲区零空间自由度的无代价横跳阻断驻点认证引发 200 步空转。
                        core_rel_ok_f = True
                        if dx.size > 0 and diag_g is not None and int(np.asarray(diag_g).size) == dx.size:
                            dg_f = np.asarray(diag_g, dtype=np.float64)
                            snr2_f = np.where(np.isfinite(dg_f) & (dg_f > 0.0), dg_f, 0.0) * (fixed_scale * fixed_scale)
                            strong_m_f = snr2_f >= 1.0
                            if np.any(strong_m_f):
                                core_rel_f = float(np.max(np.abs(dx[strong_m_f]) / fixed_scale[strong_m_f]))
                                core_rel_ok_f = bool(core_rel_f <= max(5.0e-2, 5000.0 * tol_guard_f))
                        else:
                            core_rel_ok_f = bool(rel_correction <= max(5.0e-2, 5000.0 * tol_guard_f))
                        if core_rel_ok_f:
                            stepped_end = _try_apply_final_dx()
                            conv_tag_f[0] = False
                            converged = True
                            evaluated_at_final_x = (not stepped_end) and (not used_frozen_step_f)
                            break
                    if (
                        step_damping > 0.0
                        and cm_pot_balanced_ok
                        and (
                            (
                                rel_correction < max(2e-5, 20.0 * tol_guard_f)
                                and kkt_inf <= max(3e-4, 300.0 * tol_guard_f)
                                and pred_drop <= max(1e-8, 1e-6 * (abs(objective) + 1.0), float(self.STATIONARITY_CERT_CHI2))
                            )
                            or (
                                not zi_softened
                                and iteration >= 8
                                and step_damping <= 5e-5
                                and rel_correction < 0.05 * self.tol
                                and kkt_inf <= max(5e-4, 500.0 * tol_guard_f)
                                and pred_drop <= 5e-3 * (abs(objective) + 1.0)
                            )
                        )
                    ):
                        if zi_softened and iteration < eff_fluid_max_iter:
                            _activate_tight_zi()
                            continue
                        stepped_end = _try_apply_final_dx()
                        conv_tag_f[0] = False
                        converged = True
                        evaluated_at_final_x = (not stepped_end) and (not used_frozen_step_f)
                        break

                    accepted = False
                    step = 1.0
                    accepted_step = 0.0
                    prev_objective = objective
                    x_before_step = x
                    # J = sum(w * r^2) 的有效方向导数须与生成 dx 的原始梯度与切线步对齐
                    ls_slope = (
                        -2.0 * float(np.dot(rhs, dx_orig_for_slope_f))
                        if (rhs is not None and rhs.size == dx_orig_for_slope_f.size)
                        else 0.0
                    )
                    obj_tol = max(1e-14, 1e-11 * (abs(objective) + 1.0))
                    # 对可压缩流体（u = P^2）与不可压缩水网/热网（u = P）统一启用内点法单步分数保正缓冲，
                    # 避免平启动初段大步长一步将大批盲区节点拍死在 1e-12 下界诱发贴墙锁死或真空奇点
                    pot_step_frac = 0.25 if float(self.network.potential_power) > 1.0 else 0.20
                    pot_floor = (
                        np.maximum(minimum, pot_step_frac * x[: self.n_potential])
                        if self.n_potential > 0
                        else minimum
                    )
                    mixed_retract_ok = bool(self._mixed_active() and self.n_passive_flow > 0)
                    gp_ls_probe_cands_f: List[Tuple[float, np.ndarray]] = []
                    for _attempt_f in range(20):
                        raw_cand = np.clip(x + step * dx, state_lo, state_hi)
                        raw_cand[: self.n_potential] = np.maximum(raw_cand[: self.n_potential], pot_floor)
                        if has_slave_pf_f:
                            raw_cand = self._retract_masked_pipe_flows_exact(
                                raw_cand, slave_pf_mask_f, state_lo=state_lo, state_hi=state_hi
                            )
                        candidate = self._apply_state_ties(raw_cand)
                        candidate_z_est = self.evaluate(candidate)
                        candidate_residual = z - candidate_z_est
                        candidate_objective = self._weighted_objective(weight, candidate_residual)
                        # 黎曼流形精确回拉择优：当切空间步偏离弯曲抛物流形触发 10^8 罚壁垒，或首步精确回拉显著更优时，自动拉回 c_pipe_law ≡ 0 流形
                        if mixed_retract_ok and (
                            (not np.isfinite(candidate_objective))
                            or candidate_objective > objective + obj_tol
                            or (step >= 0.5 and candidate_objective > 0.5 * objective and objective > 1.0e-6)
                        ):
                            cand_ret = self._retract_all_pipe_flows_exact(candidate, state_lo=state_lo, state_hi=state_hi)
                            ret_z_est = self.evaluate(cand_ret)
                            ret_residual = z - ret_z_est
                            ret_objective = self._weighted_objective(weight, ret_residual)
                            if np.isfinite(ret_objective) and (
                                (not np.isfinite(candidate_objective)) or ret_objective < candidate_objective
                            ):
                                candidate = cand_ret
                                candidate_z_est = ret_z_est
                                candidate_residual = ret_residual
                                candidate_objective = ret_objective
                        if (
                            self.state_count > int(self.base_supply_temperature)
                            and (not zi_softened)
                            and (not _allow_bdr_inexact_stop)
                            and len(gp_ls_probe_cands_f) < 2
                            and 0.005 <= step <= 0.30
                            and np.isfinite(candidate_objective)
                            and candidate_objective > objective + obj_tol
                        ):
                            gp_ls_probe_cands_f.append((float(step), candidate.copy()))
                        if np.isfinite(candidate_objective) and candidate_objective <= objective + obj_tol:
                            x = candidate
                            cached_z_est = candidate_z_est
                            cached_residual = candidate_residual
                            cached_objective = candidate_objective
                            accepted_step = step
                            accepted = True
                            break
                        if ls_slope < 0.0 and np.isfinite(candidate_objective):
                            denom = 2.0 * (candidate_objective - objective - ls_slope * step)
                            if np.isfinite(denom) and denom > 1e-30:
                                s_quad = (-ls_slope * step * step) / denom
                                step = float(np.clip(s_quad, 0.1 * step, 0.5 * step))
                            else:
                                step *= 0.5
                        else:
                            step *= 0.5
                    # 弯曲本构流形 Fletcher 二阶校正步（Second-Order Correction, SOC）：
                    # 当混合列式同时受线性 FLOW_BALANCE (A*q=0, w=1e8) 与弯曲二次 PIPE_LAW (c^2*dp - phi(q)=0, w=1e8) 约束时，
                    # 单纯切向步或单变量流量回拉会触发 10^8 二阶曲率 Maratos 壁垒；在适度切向步处用同一雅可比 H 回代一步二阶校正，
                    # 同时保持线性流量守恒并消去二阶本构曲率残差。
                    _soc_acc_drop = (float(objective) - float(cached_objective)) if (accepted and cached_objective is not None) else 0.0
                    if (
                        mixed_retract_ok
                        and (not zi_softened)
                        and (not _allow_bdr_inexact_stop)
                        and ((not accepted) or (accepted_step < 0.05 and _soc_acc_drop < 1.0e-2 * (abs(objective) + 1.0)))
                        and H is not None
                        and dx is not None
                        and dx.size == self.state_count
                        and np.all(np.isfinite(dx))
                    ):
                        _ref_soc_obj = float(cached_objective) if (accepted and cached_objective is not None) else float(objective)
                        _alpha_soc_base = min(1.0, 0.5 / max(float(rel_correction), 0.5))
                        for _a_soc in (_alpha_soc_base, 0.25 * _alpha_soc_base):
                            if _a_soc <= max(accepted_step, 1.0e-4):
                                continue
                            try:
                                _raw_soc0 = np.clip(x_before_step + _a_soc * dx, state_lo, state_hi)
                                if self.n_potential > 0:
                                    _raw_soc0[: self.n_potential] = np.maximum(_raw_soc0[: self.n_potential], pot_floor)
                                _cand_soc0 = self._apply_state_ties(_raw_soc0)
                                _r_soc0 = z - self.evaluate(_cand_soc0)
                                if not np.all(np.isfinite(_r_soc0)):
                                    continue
                                _dx_soc = None
                                _used_cached_soc_fac = False
                                if (
                                    use_aat
                                    and aat_solver is not None
                                    and step_damping == 0.0
                                    and bool(_solve_state_f.get("clean_unscaled", False))
                                    and _solve_state_f.get("H_eff") is not None
                                    and pinned_pot.size == 0
                                ):
                                    _rhs_soc = np.asarray(_solve_state_f["H_eff"].T @ (weight * _r_soc0), dtype=np.float64).ravel()
                                    _dpu_soc = aat_solver.solve_with_cached_factor(_rhs_soc * state_scales)
                                    if _dpu_soc is not None and _dpu_soc.size == self.state_count and np.all(np.isfinite(_dpu_soc)):
                                        _dx_soc = _dpu_soc * state_scales
                                        _used_cached_soc_fac = True
                                if _dx_soc is None:
                                    _dx_soc, _, _, _ = _solve_step(H, _r_soc0, max(float(step_damping), 1.0e-6))
                                if _dx_soc is None or _dx_soc.size != self.state_count or (not np.all(np.isfinite(_dx_soc))):
                                    continue
                                for _b_soc in (1.0, 0.5):
                                    _raw_soc1 = np.clip(_cand_soc0 + _b_soc * _dx_soc, state_lo, state_hi)
                                    if self.n_potential > 0:
                                        _raw_soc1[: self.n_potential] = np.maximum(_raw_soc1[: self.n_potential], pot_floor)
                                    _cand_soc1 = self._apply_state_ties(_raw_soc1)
                                    _z_soc1 = self.evaluate(_cand_soc1)
                                    _r_soc1 = z - _z_soc1
                                    _o_soc1 = self._weighted_objective(weight, _r_soc1)
                                    if np.isfinite(_o_soc1) and _o_soc1 < _ref_soc_obj - max(obj_tol, 1.0e-6 * (abs(_ref_soc_obj) + 1.0)):
                                        x = _cand_soc1
                                        cached_z_est = _z_soc1
                                        cached_residual = _r_soc1
                                        cached_objective = _o_soc1
                                        accepted_step = max(accepted_step, float(_a_soc))
                                        accepted = True
                                        _ref_soc_obj = float(_o_soc1)
                                        if not _used_cached_soc_fac:
                                            prev_factor_clean_unscaled_f = False
                                            last_H_eff_frozen_f = None
                                            _solve_state_f["clean_unscaled"] = False
                                            _solve_state_f["H_eff"] = None
                                        break
                                if accepted and accepted_step >= float(_a_soc):
                                    break
                            except Exception as _soc_exc:
                                warn_suppressed_exception("独立流体线搜索受阻Fletcher二阶校正", _soc_exc)
                                continue
                    # 线搜索受阻/微步坍塌时的精确 Golub-Pereyra 热力/比焓变量投影排雷：
                    # 当跨零微流管道瞬间激活原本停滞在旧温度的死节点迎风门控 (q_in: 0- -> 0+) 时，
                    # 固定新水力状态对仿射线性的热力/比焓子块做 1 步稀疏 SPD 精确求解，瞬间消除迎风温差悬崖。
                    _f_acc_drop = (float(objective) - float(cached_objective)) if (accepted and cached_objective is not None) else 0.0
                    if (
                        self.state_count > int(self.base_supply_temperature)
                        and (not zi_softened)
                        and (not _allow_bdr_inexact_stop)
                        and ((not accepted) or (accepted_step < 0.02 and _f_acc_drop < 1.0e-3 * (abs(objective) + 1.0)))
                        and gp_ls_probe_cands_f
                        and (huber_base_weight is None or huber_irls_frozen)
                    ):
                        _th_gp_cols_f = np.arange(int(self.base_supply_temperature), int(self.state_count), dtype=np.int64)
                        _ref_gp_obj_f = float(cached_objective) if (accepted and cached_objective is not None) else float(objective)
                        for _st_gp_f, _cand_gp_base in reversed(gp_ls_probe_cands_f):
                            try:
                                _z_gp0 = self.evaluate(_cand_gp_base)
                                _r_gp0 = z - _z_gp0
                                _H_gp_all = self.jacobian_sparse(_cand_gp_base)
                                _H_gp_th = _H_gp_all[:, _th_gp_cols_f].tocsc()
                                _rhs_gp_th = np.asarray(_H_gp_th.T @ (weight * _r_gp0), dtype=np.float64).ravel()
                                if _rhs_gp_th.size != _th_gp_cols_f.size or not np.all(np.isfinite(_rhs_gp_th)):
                                    continue
                                _G_gp_th = (_H_gp_th.T.multiply(weight) @ _H_gp_th).tocsc()
                                _dg_gp_th = np.asarray(_G_gp_th.diagonal(), dtype=np.float64)
                                _reg_gp_th = np.where(_dg_gp_th <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(_dg_gp_th, 1.0))
                                _d_gp_th = np.atleast_1d(
                                    np.asarray(spsolve((_G_gp_th + diags(_reg_gp_th, 0, format="csc")).tocsc(), _rhs_gp_th), dtype=np.float64)
                                ).ravel()
                                if _d_gp_th.size != _th_gp_cols_f.size or not np.all(np.isfinite(_d_gp_th)):
                                    continue
                                _cand_gp = _cand_gp_base.copy()
                                _cand_gp[_th_gp_cols_f] = _cand_gp_base[_th_gp_cols_f] + _d_gp_th
                                _cand_gp = self._apply_state_ties(np.clip(_cand_gp, state_lo, state_hi))
                                _z_gp1 = self.evaluate(_cand_gp)
                                _r_gp1 = z - _z_gp1
                                _o_gp1 = self._weighted_objective(weight, _r_gp1)
                                _gp_need_drop_f = (
                                    max(obj_tol, 1.0e-3 * (abs(_ref_gp_obj_f) + 1.0))
                                    if accepted
                                    else max(obj_tol, 1.0e-6 * (abs(_ref_gp_obj_f) + 1.0))
                                )
                                if np.isfinite(_o_gp1) and _o_gp1 < _ref_gp_obj_f - _gp_need_drop_f:
                                    x = _cand_gp
                                    cached_z_est = _z_gp1
                                    cached_residual = _r_gp1
                                    cached_objective = _o_gp1
                                    accepted_step = max(accepted_step, float(_st_gp_f))
                                    accepted = True
                                    prev_factor_clean_unscaled_f = False
                                    last_H_eff_frozen_f = None
                                    _solve_state_f["clean_unscaled"] = False
                                    _solve_state_f["H_eff"] = None
                                    break
                            except Exception as _gp_exc:
                                warn_suppressed_exception("独立流体线搜索受阻GP热力投影", _gp_exc)
                                continue
                    _in_bdr_f = bool(_allow_bdr_inexact_stop or (self._bdr_iter_accum is not None))
                    _sec_trigger_f = (not accepted) if _in_bdr_f else ((not accepted) or accepted_step < 1e-2)
                    if (
                        (not _allow_bdr_inexact_stop)
                        and self._mixed_active()
                        and self.base_supply_temperature > self.base_passive_flow
                        and _sec_trigger_f
                        and dx is not None
                        and dx.size == self.state_count
                        and np.all(np.isfinite(dx))
                    ):
                        # 混合列式二次本构奇点 Predictor-Corrector 精确割线重解：
                        # 纯估计轮次允许双向割线跨越微步反转悬崖；BDR 全程仅受阻时启用单向近零起跳割线，杜绝跨零反转将含粗差支路零流隔离。
                        _sc_q_pc = fixed_scale[self.base_passive_flow : self.base_supply_temperature]
                        _sec_override_f = self._compute_pipe_law_secant_override(
                            x_before_step,
                            dx,
                            _sc_q_pc,
                            slave_mask=(slave_pf_mask_f if has_slave_pf_f else None),
                            ratio_threshold=4.0,
                            allow_reversal=(not _in_bdr_f),
                        )
                        if _sec_override_f is not None:
                            self._pipe_law_secant_q = _sec_override_f
                            try:
                                H_sec_pc = self.jacobian_sparse(x_before_step)
                                dx_sec_pc = None
                                rhs_sec_pc = None
                                diag_sec_pc = None
                                damp_sec_pc = float(step_damping)
                                _pc_damps_f = []
                                for _bd_f in (float(step_damping), max(float(step_damping), 1e-4), max(float(step_damping), 1e-2)):
                                    if _bd_f not in _pc_damps_f:
                                        _pc_damps_f.append(_bd_f)
                                for beta_pc in _pc_damps_f:
                                    try:
                                        # Predictor-Corrector 使用割线雅可比覆写 aat_solver 因子：立即失效上一轮冻结因子上下文防错配
                                        prev_factor_clean_unscaled_f = False
                                        last_H_eff_frozen_f = None
                                        used_frozen_step_f = False
                                        dx_t_pc, rhs_t_pc, diag_t_pc, _ = _solve_step(H_sec_pc, residual, beta_pc)
                                        if dx_t_pc.size == self.state_count and np.all(np.isfinite(dx_t_pc)):
                                            dx_sec_pc, rhs_sec_pc, diag_sec_pc, damp_sec_pc = dx_t_pc, rhs_t_pc, diag_t_pc, beta_pc
                                            break
                                    except (MatrixRankWarning, RuntimeError, ValueError):
                                        continue
                                if dx_sec_pc is not None:
                                    ref_pc_obj = float(cached_objective) if (accepted and cached_objective is not None) else float(objective)
                                    pc_step = 1.0
                                    for _ in range(12):
                                        raw_pc = np.clip(x_before_step + pc_step * dx_sec_pc, state_lo, state_hi)
                                        if self.n_potential > 0:
                                            raw_pc[: self.n_potential] = np.maximum(raw_pc[: self.n_potential], pot_floor)
                                        if has_slave_pf_f:
                                            raw_pc = self._retract_masked_pipe_flows_exact(
                                                raw_pc, slave_pf_mask_f, state_lo=state_lo, state_hi=state_hi
                                            )
                                        cand_pc = self._apply_state_ties(raw_pc)
                                        cand_pc_z = self.evaluate(cand_pc)
                                        cand_pc_r = z - cand_pc_z
                                        cand_pc_obj = self._weighted_objective(weight, cand_pc_r)
                                        _need_pc_margin_f = max(
                                            obj_tol,
                                            float(objective - ref_pc_obj),
                                            1.0e-3 * (abs(objective) + 1.0),
                                        ) if accepted else obj_tol
                                        improved_pc = (
                                            np.isfinite(cand_pc_obj)
                                            and (cand_pc_obj < ref_pc_obj - _need_pc_margin_f)
                                        )
                                        if improved_pc:
                                            x = cand_pc
                                            cached_z_est = cand_pc_z
                                            cached_residual = cand_pc_r
                                            cached_objective = cand_pc_obj
                                            dx = dx_sec_pc
                                            rhs = rhs_sec_pc
                                            diag_g = diag_sec_pc
                                            step_damping = damp_sec_pc
                                            last_used_damping = step_damping
                                            max_correction = float(np.max(np.abs(dx))) if dx.size else 0.0
                                            rel_correction = float(np.max(np.abs(dx) / fixed_scale)) if dx.size else 0.0
                                            accepted_step = pc_step
                                            accepted = True
                                            break
                                        pc_step *= 0.5
                            except Exception as _sup_exc:
                                warn_suppressed_exception("流体管段割线预校正试探", _sup_exc)
                            finally:
                                self._pipe_law_secant_q = None
                                # 严防割线 Predictor-Corrector 产生的 H_sec_pc 因子回流污染后续正常步冻结上下文与终轮快照
                                _solve_state_f["clean_unscaled"] = False
                                _solve_state_f["H_eff"] = None
                    if not accepted and self.n_regulated > 0:
                        # 若热/汽显式调节支路恰好跨越 flow=0 上游追踪阶跃悬崖导致全部线搜索失败，
                        # 试探一次同侧锁止步（防止微步跨零触发焓值/温度阶跃暴涨）
                        reg_s = self.base_regulated_flow
                        reg_e = self.end_regulated_flow
                        x_reg = x[reg_s:reg_e]
                        dx_reg = dx[reg_s:reg_e]
                        cross_mask = ((x_reg >= 0.0) & (x_reg + dx_reg < 0.0)) | ((x_reg < 0.0) & (x_reg + dx_reg >= 0.0))
                        if np.any(cross_mask):
                            clamp_step = 1.0
                            for _ in range(8):
                                raw_c = np.clip(x + clamp_step * dx, state_lo, state_hi)
                                if self.n_potential > 0:
                                    raw_c[: self.n_potential] = np.maximum(raw_c[: self.n_potential], pot_floor)
                                cand_c = self._apply_state_ties(raw_c)
                                reg_c = cand_c[reg_s:reg_e]
                                pos_cross = (x_reg >= 0.0) & (reg_c < 1e-4)
                                neg_cross = (x_reg < 0.0) & (reg_c > -1e-4)
                                if np.any(pos_cross):
                                    reg_c[pos_cross] = 1e-4
                                if np.any(neg_cross):
                                    reg_c[neg_cross] = -1e-4
                                cand_c_z = self.evaluate(cand_c)
                                cand_c_r = z - cand_c_z
                                cand_c_obj = self._weighted_objective(weight, cand_c_r)
                                if np.isfinite(cand_c_obj) and cand_c_obj <= objective + obj_tol:
                                    x = cand_c
                                    cached_z_est = cand_c_z
                                    cached_residual = cand_c_r
                                    cached_objective = cand_c_obj
                                    accepted_step = clamp_step
                                    accepted = True
                                    break
                                clamp_step *= 0.5
                    if not accepted:
                        if tried_undamped_escape:
                            if zi_softened and iteration < eff_fluid_max_iter:
                                _activate_tight_zi()
                                continue
                            proj_probe_f = (
                                self._apply_state_ties(np.clip(x + dx, state_lo, state_hi))
                                if (dx is not None and dx.size == x.size and np.all(np.isfinite(dx)))
                                else None
                            )
                            proj_rel_f = (
                                float(np.max(np.abs(proj_probe_f - x) / fixed_scale))
                                if (proj_probe_f is not None and x.size > 0)
                                else rel_correction
                            )
                            if (
                                proj_rel_f <= max(5e-3, 500.0 * tol_guard_f)
                                or kkt_inf <= max(2e-3, 2000.0 * tol_guard_f)
                            ):
                                # 连续停滞后尝试无阻尼脱困且投影步/KKT 已达驻点邻域，确认到达非光滑边界极小点
                                if np.isfinite(pre_escape_max_correction):
                                    max_correction = min(max_correction, pre_escape_max_correction)
                                conv_tag_f[0] = True
                                converged = True
                                evaluated_at_final_x = True
                                break
                            if _allow_bdr_inexact_stop and _max_iter_cap is not None:
                                bdr_inexact_stopped = True
                                evaluated_at_final_x = True
                                break
                            tried_undamped_escape = False
                        if (
                            tbal_causal_active
                            and _solve_state_f["causal_truncated"]
                            and (not zi_softened)
                            and iteration < eff_fluid_max_iter
                        ):
                            # 单向因果截断雅可比在微流/大热偏离邻域失去严格一阶下降性：
                            # 先按当前水力流量重投影热混合守恒流形，并切回完整解析雅可比恢复严格一阶下降
                            _reproject_thermal_balance_manifold()
                            tbal_causal_active = False
                            lm_damping = 0.0
                            curvature_damping_active = False
                            tried_undamped_escape = False
                            backtrack_streak = 0
                            prev_factor_clean_unscaled_f = False
                            last_H_eff_frozen_f = None
                            prev_step_clean_undamped_f = False
                            aa_accel.reset()
                            tr_ctrl = NielsenTrustRegionController()
                            cached_z_est = cached_residual = cached_objective = None
                            continue
                        if lm_damping < 100.0:
                            lm_damping = min(100.0, max(lm_damping * 10.0, 1e-2))
                            backtrack_streak = 0
                            continue
                        if zi_softened and iteration < eff_fluid_max_iter:
                            _activate_tight_zi()
                            continue
                        if kkt_inf <= max(1e-3, 1000.0 * tol_guard_f) and rel_correction < 1e-3:
                            conv_tag_f[0] = True
                            converged = True
                        evaluated_at_final_x = True
                        break

                    obj_change = abs(prev_objective - cached_objective)
                    actual_rel_dx = accepted_step * rel_correction
                    actual_abs_dx = float(np.max(np.abs(x - x_before_step))) if x.size else 0.0
                    gn_actual_drop = prev_objective - cached_objective
                    # 支柱 2：连续满步慢线性收敛时尝试 Type-II Anderson 加速（覆盖 [tol, 10*tol] 非零残差线性收口尾，严格目标单调保护）
                    dyn_aa_scale = np.maximum(fixed_scale, np.abs(x))
                    dyn_rel_correction = float(np.max(np.abs(dx) / dyn_aa_scale)) if dx.size else 0.0
                    if accepted_step >= 0.95 and max_correction > self.tol:
                        aa_ratio = (
                            (max_correction / prev_max_correction)
                            if (np.isfinite(prev_max_correction) and prev_max_correction > 0.0)
                            else 0.0
                        )
                        _aa_fl_buf: Dict[str, Any] = {}

                        def _eval_aa_fl(x_try: np.ndarray) -> float:
                            x_proj_aa = self._apply_state_ties(np.clip(x_try, state_lo, state_hi))
                            if self.n_potential > 0:
                                x_proj_aa[: self.n_potential] = np.maximum(x_proj_aa[: self.n_potential], minimum)
                                x_proj_aa = self._apply_state_ties(x_proj_aa)
                            # 混合列式黎曼流形回拉：线性外推候选点必然偏离弯曲抛物流形，精确回拉至 c_pipe_law ≡ 0 避免撞击 1e8 罚壁垒
                            if mixed_retract_ok:
                                x_proj_aa = self._retract_all_pipe_flows_exact(
                                    x_proj_aa, state_lo=state_lo, state_hi=state_hi
                                )
                            aa_z_try = self.evaluate(x_proj_aa)
                            aa_r_try = z - aa_z_try
                            _aa_fl_buf["x"] = x_proj_aa
                            _aa_fl_buf["z"] = aa_z_try
                            _aa_fl_buf["r"] = aa_r_try
                            return self._weighted_objective(weight, aa_r_try)

                        aa_fl_res = try_anderson_extrapolation_step(
                            aa_accel,
                            x_before_step,
                            x,
                            cur_objective=cached_objective,
                            step_ratio=aa_ratio,
                            damping=step_damping,
                            eval_obj_fn=_eval_aa_fl,
                            allow_propose=(
                                dyn_rel_correction < 0.5
                                and (step_damping < 10.0 or (tr_ctrl.bounce_floor > 0.0 and step_damping <= 100.0))
                            ),
                            dyn_scale=dyn_aa_scale,
                            out_of_bounds_fn=lambda x_try: (
                                (not bool(np.all((x_try >= state_lo) & (x_try <= state_hi))))
                                or (self.n_potential > 0 and not bool(np.all(x_try[: self.n_potential] >= minimum)))
                            ),
                        )
                        if aa_fl_res is not None:
                            x, cached_objective = _aa_fl_buf.get("x", aa_fl_res[0]), aa_fl_res[1]
                            cached_z_est = _aa_fl_buf["z"]
                            cached_residual = _aa_fl_buf["r"]
                            obj_change = abs(prev_objective - cached_objective)
                            actual_abs_dx = float(np.max(np.abs(x - x_before_step))) if x.size else 0.0
                            _solve_state_f["clean_unscaled"] = False
                            _solve_state_f["H_eff"] = None
                            fluid_extrapolated_this_iter = True
                    else:
                        aa_accel.reset()

                    # 支柱 1：带退避倍率 ν 与反极限环下界记忆的 Nielsen (1999) 连续阻尼更新律（严格用本步 step_damping 与纯单步降幅）
                    rho_lm = 1.0
                    if step_damping > 0.0:
                        d_lm_fl = _damp_metric_holder["d"] if _damp_metric_holder["d"] is not None else diag_g
                        lm_actual_drop = (
                            clamp_favorable_lm_drop(
                                gn_actual_drop,
                                rhs,
                                dx,
                                d_lm_fl,
                                step_scale=accepted_step,
                                step_damping=step_damping,
                                half_obj=False,
                            )
                            if self._mixed_active()
                            else gn_actual_drop
                        )
                        lm_damping, rho_lm = tr_ctrl.update(
                            step_damping,
                            rhs,
                            dx,
                            lm_actual_drop,
                            accepted_step,
                            current_obj=cached_objective,
                            half_obj=False,
                            diag_reg=(
                                _damp_metric_holder["d"]
                                if (_damp_metric_holder["d"] is not None and np.asarray(_damp_metric_holder["d"]).size == np.asarray(diag_g).size)
                                else diag_g
                            ),
                            min_damping=singular_min_damping,
                            max_damping=100.0,
                            zero_cutoff=1e-4 if curvature_damping_active else 1e-6,
                            dx_growing=(max_correction > 1.2 * prev_max_correction),
                            cliff_step=1e-2,
                            cliff_bump=10.0,
                            rel_step_norm=rel_correction,
                        )
                        if lm_damping <= 0.0:
                            curvature_damping_active = False
                            backtrack_streak = 0
                            micro_damp_full_streak = 0
                        elif (
                            not zi_softened
                            and singular_fail_count == 0
                            and 0.0 < lm_damping <= 1e-4
                            and accepted_step >= 0.95
                            and cached_objective < prev_objective
                        ):
                            micro_damp_full_streak += 1
                            if micro_damp_full_streak >= 8 and micro_damp_resets < 2:
                                # 紧零注入高权对角元下微幅相对阻尼会显著压扁真实测点切向步长，连续健康满步下降后释放微阻尼恢复二阶收敛
                                lm_damping = 0.0
                                curvature_damping_active = False
                                backtrack_streak = 0
                                tr_ctrl.reset()
                                micro_damp_full_streak = 0
                                micro_damp_resets += 1
                        else:
                            micro_damp_full_streak = 0
                    else:
                        micro_damp_full_streak = 0
                    if accepted_step >= 0.5:
                        backtrack_streak = max(0, backtrack_streak - 1)
                        # 仅在无阻尼或非良态二次收敛（rho 偏离 1）时检测满步振荡，避免把阻尼缩减导致的合理步长放大误判为振荡
                        good_quad_step = (step_damping > 0.0) and np.isfinite(rho_lm) and (0.80 <= rho_lm <= 1.20)
                        if (
                            (not good_quad_step)
                            and max_correction > max(self.tol, 1e-5)
                            and (
                                max_correction >= 0.95 * prev_max_correction
                                or obj_change <= max(1e-12, 1e-9 * (abs(prev_objective) + 1.0))
                            )
                            and obj_change <= 1e-4 * (abs(prev_objective) + 1.0)
                        ):
                            fullstep_osc_streak += 1
                            if fullstep_osc_streak >= 4:
                                lm_damping = min(100.0, max(lm_damping * 5.0, 0.1))
                                curvature_damping_active = True
                                tr_ctrl.notify_damping_activated(lm_damping, cached_objective)
                                fullstep_osc_streak = 0
                        else:
                            fullstep_osc_streak = 0
                    else:
                        if (
                            max_correction > max(self.tol, 1e-5)
                            and obj_change <= max(1e-12, 1e-9 * (abs(prev_objective) + 1.0))
                        ):
                            fullstep_osc_streak += 1
                            if fullstep_osc_streak >= 4:
                                lm_damping = min(100.0, max(lm_damping * 5.0, 0.1))
                                curvature_damping_active = True
                                tr_ctrl.notify_damping_activated(lm_damping, cached_objective)
                                fullstep_osc_streak = 0
                        else:
                            fullstep_osc_streak = 0
                        backtrack_streak += 1
                        if lm_damping <= 0.0 and (backtrack_streak >= 2 or accepted_step < 1e-2):
                            lm_damping = min(100.0, max(1e-3, singular_min_damping))
                            tr_ctrl.notify_damping_activated(lm_damping, cached_objective)
                            backtrack_streak = 0
                    prev_max_correction = max_correction
                    prev_rel_correction_f = rel_correction
                    if self._mixed_active():
                        # 步后刷新单向防跳崖锁，防止高刚度未闭合支路在后续迭代中跨阈值硬切引发目标阶跃
                        self._update_pipe_law_restore_mask(x)
                    if used_frozen_step_f:
                        frozen_steps_f += 1
                        last_factor_x_disp_f += actual_rel_dx
                    else:
                        frozen_steps_f = 0
                        last_factor_x_disp_f = 0.0
                        prev_factor_clean_unscaled_f = bool(_solve_state_f["clean_unscaled"]) and (not fluid_extrapolated_this_iter)
                        last_H_eff_frozen_f = _solve_state_f["H_eff"] if prev_factor_clean_unscaled_f else None
                        if diag_g is not None:
                            last_diag_g_frozen_f = diag_g
                    prev_step_clean_undamped_f = bool(
                        step_damping == 0.0
                        and accepted_step >= 0.95
                        and pinned_pot.size == 0
                        and not zi_softened
                        and prev_factor_clean_unscaled_f
                    )
                    # 势能差零空间共模精确对齐步（Laplacian Kernel Common-Mode Subspace Step）：
                    # 无论不可压缩（π = P）还是可压缩流体（π = P^2），所有无源支路本构与流量平衡仅依赖势能差 Δπ = π_i - π_j，
                    # 沿全 1 势能向量平移严格保持无源流量与本构残差不变，直接消除高管导对角阻尼对全网基准压力共模模态的锁死效应。
                    cm_accepted_this_iter = False
                    if (step_damping > 0.0 or accepted_step < 0.9) and self.n_potential >= 2 and H is not None and cached_residual is not None:
                        pot_x_s = x[: self.n_potential]
                        pot_lo_s = np.maximum(state_lo[: self.n_potential], minimum) + box_tol_lo[: self.n_potential]
                        pot_hi_s = state_hi[: self.n_potential] - box_tol_hi[: self.n_potential]
                        free_p_s = (pot_x_s > pot_lo_s) & (pot_x_s < pot_hi_s)
                        if int(np.count_nonzero(free_p_s)) >= 2:
                            v_cm_s = np.zeros(self.state_count, dtype=np.float64)
                            v_cm_s[: self.n_potential] = 1.0
                            hv_cm_s = np.asarray(H @ v_cm_s, dtype=np.float64).ravel()
                            _w_cm_s = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                            _r_cm_s = np.where(_w_cm_s > 0.0, cached_residual, 0.0)
                            _hv_cm_s = np.where(_w_cm_s > 0.0, hv_cm_s, 0.0)
                            c_cm_s = float(np.dot(_w_cm_s, _hv_cm_s * _hv_cm_s))
                            g_cm_s = float(np.dot(_w_cm_s * _r_cm_s, _hv_cm_s))
                            pot_sc_m = max(float(np.median(fixed_scale[: self.n_potential])), 1.0)
                            if c_cm_s > 1.0e-12:
                                d_cm_raw = g_cm_s / c_cm_s
                                if abs(d_cm_raw) / pot_sc_m > max(1.0e-5, 10.0 * self.tol):
                                    min_pot_s = float(np.min(pot_x_s))
                                    neg_cap_s = -max(0.4 * min_pot_s, 1.0e-6) if min_pot_s > 0.0 else -0.5 * pot_sc_m
                                    d_cm_step = float(np.clip(d_cm_raw, max(-0.5 * pot_sc_m, neg_cap_s), 0.5 * pot_sc_m))
                                    for a_cm in (1.0, 0.5, 0.25):
                                        raw_cm = np.clip(x + (a_cm * d_cm_step) * v_cm_s, state_lo, state_hi)
                                        if self.n_potential > 0:
                                            raw_cm[: self.n_potential] = np.maximum(raw_cm[: self.n_potential], pot_floor)
                                        cand_cm = self._apply_state_ties(raw_cm)
                                        cm_z = self.evaluate(cand_cm)
                                        cm_r = z - cm_z
                                        cm_obj = self._weighted_objective(weight, cm_r)
                                        if np.isfinite(cm_obj) and cm_obj < cached_objective - max(1.0e-12, 1.0e-10 * (abs(cached_objective) + 1.0)):
                                            x = cand_cm
                                            cached_z_est = cm_z
                                            cached_residual = cm_r
                                            cached_objective = cm_obj
                                            obj_change = abs(prev_objective - cached_objective)
                                            actual_abs_dx = float(np.max(np.abs(x - x_before_step))) if x.size else 0.0
                                            cm_accepted_this_iter = True
                                            aa_accel.reset()
                                            prev_factor_clean_unscaled_f = False
                                            prev_step_clean_undamped_f = False
                                            last_H_eff_frozen_f = None
                                            _solve_state_f["clean_unscaled"] = False
                                            _solve_state_f["H_eff"] = None
                                            fluid_extrapolated_this_iter = True
                                            if self._mixed_active():
                                                self._update_pipe_law_restore_mask(x)
                                            break

                    # 带阻尼且已达稳态停滞（KKT 梯度与目标函数 7 位双满足）提前优雅收敛
                    early_stationary = False
                    if (
                        step_damping > 0.0
                        and (not cm_accepted_this_iter)
                        and cm_pot_balanced_ok
                        and rel_correction < 1e-3
                        and kkt_inf <= max(1e-4, 100.0 * tol_guard_f)
                        and obj_change <= max(1e-12, 1e-7 * (abs(prev_objective) + 1.0))
                    ):
                        early_stationary = True
                        if not (zi_softened and iteration < eff_fluid_max_iter):
                            max_correction = min(float(max_correction), actual_abs_dx)
                            conv_tag_f[0] = True
                            converged = True
                            break
                        _activate_tight_zi()
                        continue

                    # 非光滑边界（如零流量管段上游追踪热损/焓值翻转台阶）局部极小驻点与高阻尼锁死脱困检测：
                    # 1) 若上一步刚做完无阻尼脱困试探但目标函数未见实质下降，确认已到达非光滑边界极小驻点并优雅退出；
                    # 2) 若目标函数 9 位有效数字不变且实际相对位移极小，或在高阻尼 (>=1.0) 下连续多步相对降幅极微 (<1e-5)，
                    #    先做 1 次无阻尼脱困试探，试探后仍停滞则优雅收敛，释放外层坏数据剔除流程。
                    rel_obj_tol_high_damp = max(1e-12, 1e-5 * (abs(prev_objective) + 1.0))
                    rel_obj_tol_slow = max(1e-12, 5e-4 * (abs(prev_objective) + 1.0))
                    rel_obj_tol_flat = max(1e-12, 1e-6 * (abs(prev_objective) + 1.0))
                    if obj_change <= rel_obj_tol_flat:
                        low_progress_streak += 1
                    else:
                        low_progress_streak = 0
                    if step_damping > 0.0 and obj_change <= rel_obj_tol_slow:
                        damped_slow_progress_streak += 1
                    else:
                        damped_slow_progress_streak = 0
                    if obj_change <= max(1e-12, 3e-3 * (abs(prev_objective) + 1.0)):
                        if damped_window_steps == 0:
                            damped_window_ref_obj = prev_objective
                        damped_window_steps += 1
                    else:
                        damped_window_steps = 0
                        damped_window_ref_obj = np.inf
                    damped_window_stalled = (
                        damped_window_steps >= (16 if step_damping == 0.0 else 24)
                        and np.isfinite(damped_window_ref_obj)
                        and (damped_window_ref_obj - cached_objective) <= (0.01 if step_damping == 0.0 else 0.05) * (abs(damped_window_ref_obj) + 1.0)
                    )
                    if tried_undamped_escape:
                        if (
                            obj_change <= max(1e-10, 2e-3 * (abs(prev_objective) + 1.0))
                            or (accepted_step < 0.5 and obj_change <= max(1e-10, 1e-2 * (abs(prev_objective) + 1.0)))
                            or undamped_escape_count >= 3
                        ):
                            # 仅当无量纲相对步长或仿射不变牛顿减量已接近驻点时才认证 early_stationary；
                            # 严禁用脱困前高阻尼 (lm=100) 压扁步长 pre_escape_max_correction 无条件豁免无阻尼大梯度态
                            if (
                                rel_correction <= max(2.0e-2, 2000.0 * tol_guard_f)
                                or (np.isfinite(pred_drop) and 0.0 <= pred_drop <= 1.0e-2)
                                or (
                                    undamped_escape_count >= 3
                                    and np.isfinite(pre_escape_max_correction)
                                    and pre_escape_max_correction <= max(2.0e-2, 2000.0 * tol_guard_f)
                                    and (not np.isfinite(pred_drop) or pred_drop <= max(1.0, 1.0e-3 * (abs(cached_objective) + 1.0)))
                                )
                            ):
                                if np.isfinite(pre_escape_max_correction):
                                    max_correction = min(max_correction, pre_escape_max_correction)
                                early_stationary = True
                            else:
                                # 脱困未抵达驻点：严禁提前 break 杀掉主循环，恢复阻尼继续信赖域迭代
                                tried_undamped_escape = False
                                pre_escape_max_correction = np.inf
                                lm_damping = max(lm_damping, 1.0e-3)
                                stagnation_streak = 0
                                high_damp_stagnation_streak = 0
                                high_damp_slow_streak = 0
                        else:
                            tried_undamped_escape = False
                            pre_escape_max_correction = np.inf
                            stagnation_streak = 0
                            high_damp_stagnation_streak = 0
                            high_damp_slow_streak = 0
                            low_progress_streak = 0
                            damped_slow_progress_streak = 0
                            damped_window_steps = 0
                            damped_window_ref_obj = np.inf
                    elif (
                        not (accepted_step < 0.05 and lm_damping > step_damping)
                        and (
                            (
                                obj_change <= max(1e-12, 1e-9 * (abs(prev_objective) + 1.0))
                                and actual_rel_dx <= max(1e-6, self.tol)
                            )
                            or (step_damping >= 10.0 and actual_rel_dx <= 1e-8)
                        )
                    ):
                        stagnation_streak += 1
                        if stagnation_streak >= 3:
                            if step_damping > 0.0 and undamped_escape_count < 2:
                                lm_damping = 0.0
                                curvature_damping_active = False
                                tr_ctrl.reset()
                                tried_undamped_escape = True
                                undamped_escape_count += 1
                                pre_escape_max_correction = max_correction
                                stagnation_streak = 0
                                high_damp_stagnation_streak = 0
                                high_damp_slow_streak = 0
                            else:
                                early_stationary = True
                    elif step_damping >= 1.0 and obj_change <= rel_obj_tol_high_damp:
                        stagnation_streak = 0
                        high_damp_stagnation_streak += 1
                        high_damp_slow_streak += 1
                        is_cliff_locked = (
                            step_damping >= 10.0
                            and accepted_step < 0.5
                            and np.isfinite(rho_lm)
                            and (0.90 <= rho_lm <= 1.10)
                        )
                        if high_damp_stagnation_streak >= (4 if is_cliff_locked else 6):
                            if undamped_escape_count >= 2:
                                early_stationary = True
                            else:
                                lm_damping = 0.0
                                curvature_damping_active = False
                                tr_ctrl.reset()
                                tried_undamped_escape = True
                                undamped_escape_count += 1
                                pre_escape_max_correction = max_correction
                                high_damp_stagnation_streak = 0
                                high_damp_slow_streak = 0
                    elif (
                        step_damping >= 1.0
                        and obj_change <= (
                            max(1e-12, 5e-3 * (abs(prev_objective) + 1.0))
                            if step_damping >= 10.0
                            else rel_obj_tol_slow
                        )
                    ):
                        stagnation_streak = 0
                        high_damp_stagnation_streak = 0
                        high_damp_slow_streak += 1
                        is_cliff_locked = (
                            step_damping >= 10.0
                            and accepted_step < 0.5
                            and np.isfinite(rho_lm)
                            and (0.90 <= rho_lm <= 1.10)
                        )
                        if high_damp_slow_streak >= (4 if is_cliff_locked else 12):
                            if undamped_escape_count >= 2:
                                early_stationary = True
                            else:
                                lm_damping = 0.0
                                curvature_damping_active = False
                                tr_ctrl.reset()
                                tried_undamped_escape = True
                                undamped_escape_count += 1
                                pre_escape_max_correction = max_correction
                                high_damp_slow_streak = 0
                    elif low_progress_streak >= 12 or damped_slow_progress_streak >= 20 or damped_window_stalled:
                        # 中低阻尼非光滑脊线微幅抖动或长尾极慢进展（连续 12 步目标 6 位不变、带阻尼连续 20 步单步降幅 <= 5e-4、
                        # 或连续 24 步带阻尼滑窗累计降幅 <= 5%）：触发无阻尼脱困确认，打破中低阻尼擦边慢爬并释放外层 BDR 剔坏
                        low_progress_streak = 0
                        damped_slow_progress_streak = 0
                        damped_window_steps = 0
                        damped_window_ref_obj = np.inf
                        stagnation_streak = 0
                        high_damp_stagnation_streak = 0
                        high_damp_slow_streak = 0
                        if step_damping > 0.0:
                            if undamped_escape_count >= 2:
                                early_stationary = True
                            else:
                                lm_damping = 0.0
                                curvature_damping_active = False
                                tr_ctrl.reset()
                                tried_undamped_escape = True
                                undamped_escape_count += 1
                                pre_escape_max_correction = max_correction
                        elif rel_correction > 1e-3 and undamped_escape_count < 2:
                            # 无阻尼步发生近零流量迎风方向乒乓翻转极限环（目标停滞但步长仍在跳跃）：启用阻尼压制迎风翻转
                            lm_damping = 0.1
                            curvature_damping_active = True
                            tr_ctrl.notify_damping_activated(lm_damping, cached_objective)
                            undamped_escape_count += 1
                        else:
                            early_stationary = True
                    else:
                        stagnation_streak = 0
                        high_damp_stagnation_streak = 0
                        high_damp_slow_streak = 0

                    if early_stationary:
                        if zi_softened and iteration < eff_fluid_max_iter:
                            _activate_tight_zi()
                            continue
                        proj_probe_es = (
                            self._apply_state_ties(np.clip(x + dx, state_lo, state_hi))
                            if (dx is not None and dx.size == x.size and np.all(np.isfinite(dx)))
                            else None
                        )
                        proj_rel_es = (
                            float(np.max(np.abs(proj_probe_es - x) / fixed_scale))
                            if (proj_probe_es is not None and x.size > 0)
                            else rel_correction
                        )
                        is_zero_flow_locked_es = False
                        if (
                            self._mixed_active()
                            and self.base_supply_temperature > self.base_passive_flow
                            and dx is not None
                            and dx.size == x.size
                            and np.all(np.isfinite(dx))
                        ):
                            q_es = x[self.base_passive_flow : self.base_supply_temperature]
                            dq_es = dx[self.base_passive_flow : self.base_supply_temperature]
                            # 仅当存在显著非零压差势能或流量自身被二次本构奇点锁在 0 且并非真实零流平衡点时，才判定为零流壁垒锁死；
                            # 若节点势能已拉平 (p_spread <= 1e-6) 且处于终轮精算 (_allow_bdr_inexact_stop=False)，则属于真实零流迎风非光滑驻点
                            pot_es = x[: self.n_potential] if self.n_potential > 0 else np.empty(0, dtype=np.float64)
                            pot_spread_es = float(np.max(pot_es) - np.min(pot_es)) if pot_es.size >= 2 else 0.0
                            pot_ref_es = max(float(np.median(np.abs(pot_es))), 1.0) if pot_es.size else 1.0
                            real_zero_flow_eq = (not _allow_bdr_inexact_stop) and (pot_spread_es <= 1e-6 * pot_ref_es)
                            if (
                                (not real_zero_flow_eq)
                                and q_es.size
                                and float(np.max(np.abs(q_es))) <= 1e-4
                                and float(np.max(np.abs(dq_es))) > 1e-2
                            ):
                                is_zero_flow_locked_es = True
                        # 仿射不变无量纲一阶预测相对下降量（消除物理量纲与 kkt_inf 数量级依赖）
                        rel_pred_drop_es = (
                            float(pred_drop) / max(abs(float(objective)), 1.0)
                            if (np.isfinite(pred_drop) and np.isfinite(objective))
                            else 0.0
                        )
                        far_from_stationarity_es = bool(
                            accepted_step < 1e-3
                            and proj_rel_es > max(5e-3, 500.0 * tol_guard_f)
                            and (
                                is_zero_flow_locked_es
                                or _allow_bdr_inexact_stop
                                or (
                                    kkt_inf > max(5e-3, 5000.0 * tol_guard_f)
                                    and np.isfinite(pred_drop)
                                    and pred_drop > 1.0
                                    and rel_pred_drop_es > 1.0e-3
                                )
                            )
                        )
                        if far_from_stationarity_es:
                            # 零流壁垒锁死、BDR 中间试算未达驻点、或无量纲一阶相对预测下降量仍远超驻点域时，
                            # 严禁谎报 converged=True；若仍有充足迭代预算且非零流锁死/非 BDR 中间试算，
                            # 则同步清零脱困标志并重置阻尼继续信赖域迭代，绝不按固定步数阈值半途腰斩主循环。
                            early_stationary = False
                            _es_retries = int(_far_es_retries)
                            if (
                                (not is_zero_flow_locked_es)
                                and (not _allow_bdr_inexact_stop)
                                and _es_retries < 2
                                and iteration + 12 < eff_fluid_max_iter
                            ):
                                _far_es_retries = _es_retries + 1
                                tried_undamped_escape = False
                                pre_escape_max_correction = np.inf
                                lm_damping = max(1.0e-3, min(1.0, float(lm_damping) * 0.25 if lm_damping > 0.0 else 1.0e-2))
                                curvature_damping_active = True
                                tr_ctrl.reset()
                                stagnation_streak = 0
                                low_progress_streak = 0
                                damped_slow_progress_streak = 0
                                damped_window_steps = 0
                                damped_window_ref_obj = np.inf
                                high_damp_stagnation_streak = 0
                                high_damp_slow_streak = 0
                                continue
                            evaluated_at_final_x = False
                            break
                        max_correction = min(float(max_correction), actual_abs_dx)
                        conv_tag_f[0] = True
                        converged = True
                        break

                    if cached_objective is not None and np.isfinite(cached_objective):
                        _fluid_obj_window.append(float(cached_objective))

                    # Eisenstat-Walker 非精确牛顿-BDR 动态强迫项早停：仅在显式开启的外层 BDR 中间轮次免除尾部磨步，绝不误截断终轮精算
                    if (
                        _allow_bdr_inexact_stop
                        and (_huber_irls_k is None)
                        and (not zi_softened)
                        and cached_residual is not None
                        and cached_objective is not None
                    ):
                        rel_rms_f = (
                            float(np.sqrt(np.mean((dx / fixed_scale) ** 2)))
                            if (dx is not None and dx.size > 0)
                            else rel_correction
                        )
                        non_zi_bdr_m = np.ones(target_weight.size, dtype=bool)
                        if zi_active_rows.size > 0:
                            non_zi_bdr_m[zi_active_rows] = False
                        if table is not None and int(table.idx.size) == target_weight.size:
                            non_zi_bdr_m &= ~measurement_table_bad_data_protected_mask(table)
                        if check_inexact_bdr_newton_stop(
                            iteration,
                            actual_rel_dx,
                            rel_rms_f,
                            obj_change,
                            cached_objective,
                            cached_residual,
                            target_weight,
                            non_protected_mask=non_zi_bdr_m,
                            base_threshold=float(self.bad_threshold),
                            min_iter=12,
                            plateau_state=_bdr_plateau_state,
                        ):
                            bdr_inexact_streak += 1
                            if bdr_inexact_streak >= 2:
                                bdr_inexact_stopped = True
                                break
                        else:
                            bdr_inexact_streak = 0
                    elif (
                        _allow_curvature_stall_handoff
                        and (_huber_irls_k is None)
                        and (not zi_softened)
                        and cached_residual is not None
                        and cached_objective is not None
                        and np.isfinite(cached_objective)
                    ):
                        f_rel_chg = abs(float(obj_change)) / max(abs(float(cached_objective)), 1.0)
                        if f_rel_chg <= 1.0e-2:
                            f_curv_streak += 1
                        else:
                            f_curv_streak = 0
                        f_win_list = _fluid_obj_window if _fluid_obj_window else [float(cached_objective)]
                        ref_f_w = f_win_list[-11] if len(f_win_list) >= 11 else f_win_list[0]
                        f_win_drop = abs(ref_f_w - float(cached_objective)) / max(abs(ref_f_w), 1.0)
                        f_tight_m = np.zeros(target_weight.size, dtype=bool)
                        if zi_active_rows.size > 0:
                            f_tight_m[zi_active_rows] = True
                        if table is not None and int(table.idx.size) == target_weight.size:
                            f_tight_m |= measurement_table_bad_data_protected_mask(table)
                        if check_residual_curvature_damping_stall(
                            iteration,
                            rel_correction,
                            self.tol,
                            step_damping,
                            accepted_step,
                            f_curv_streak,
                            f_win_drop,
                            cached_residual,
                            target_weight,
                            tight_mask=f_tight_m,
                            min_iter=(48 if int(_allow_curvature_stall_handoff) >= 3 else 32),
                            min_streak=10,
                            snr_gate=7.5,
                            min_outlier_u=18.0,
                            already_convexified_stage=(int(_allow_curvature_stall_handoff) >= 2),
                        ):
                            fluid_curv_stall_exited = True
                            break

            finally:
                self._cur_solve_iter = 99

            if zi_softened:
                weight = target_weight
                evaluated_at_final_x = False
                cached_z_est = cached_residual = cached_objective = None
                last_used_damping = max(last_used_damping, 1e-6)

            if self._mixed_active():
                # 主循环结束：冻结自适应恢复掩码，后续守恒投影与结果统计在同一光滑模型上进行；
                # 若在割线同伦期内 (iteration <= 10) 提前收敛，退出后必须重算精确非同伦终态雅可比 H
                was_secant_homotopy = int(last_loop_iter_f) <= 10
                self._cur_solve_iter = 99
                if self._freeze_pipe_law_restore_mask(x):
                    cached_z_est = cached_residual = cached_objective = None
                    evaluated_at_final_x = False
                elif was_secant_homotopy:
                    evaluated_at_final_x = False
            else:
                self._cur_solve_iter = 99
            # 逐行局部列刚度均衡增广拉格朗日守恒流形投影：保持主迭代良态的同时跨任意管导/权重量级闭合纯零注入守恒
            fluid_alm_skipped = False
            bdr_was_inexact = bool(bdr_inexact_stopped)
            f_curv_was_exited = bool(fluid_curv_stall_exited)
            rel_corr_alm_f = (
                float(np.max(np.abs(dx) / np.maximum(state_scales, 1.0)))
                if (dx is not None and dx.size == self.state_count and np.all(np.isfinite(dx)))
                else np.inf
            )
            tail_kkt_f = float(kkt_inf)
            tail_cm_ok = bool(cm_pot_balanced_ok)
            tail_causal_ok = (not tbal_causal_active) or (not bool(_solve_state_f.get("causal_truncated", False)))
            tail_damp_ok = (
                (last_used_damping == 0.0 and tail_kkt_f <= max(5e-3, 5000.0 * self.tol))
                or (tail_cm_ok and tail_kkt_f <= max(3e-4, 300.0 * self.tol))
            )
            if (
                (not zi_softened)
                and (_huber_irls_k is None)
                and (not bdr_was_inexact)
                and (not f_curv_was_exited)
                and tail_causal_ok
                and tail_damp_ok
                and (rel_corr_alm_f < self.tol or max_correction < self.tol)
            ):
                conv_tag_f[0] = False
                converged = True
                gn_step_rel_f = min(float(gn_step_rel_f), float(rel_corr_alm_f))
            fluid_alm_ready = (
                (not bdr_was_inexact)
                and (not f_curv_was_exited)
                and (
                    converged
                    or (
                        _huber_irls_k is None
                        and iteration >= min(8, eff_fluid_max_iter)
                        and np.all(np.isfinite(x))
                        and rel_corr_alm_f <= 0.25
                    )
                )
            )
            if fluid_alm_ready and zi_active_rows.size > 0:
                z_est_chk = cached_z_est if cached_z_est is not None else self.evaluate(x)
                res_chk = z - z_est_chk
                _, flow_chk, _ = self._flow_state_arrays(x, need_derivative=False)
                f_ref_alm = max(float(np.median(np.abs(flow_chk))) if flow_chk.size else 1.0, 1.0)
                alm_eq_rows = zi_active_rows
                eq_sc_est = np.full(alm_eq_rows.size, min(f_ref_alm, 10.0), dtype=np.float64)
                if self._mixed_active() and bool(self.PIPE_LAW_AS_ALM_EQUALITY):
                    _lp_est = self._get_compiled_meas_plan(self.active_measurements).get("law_rows")
                    if _lp_est is not None and int(np.asarray(_lp_est).size) > 0:
                        _lp_arr = np.asarray(_lp_est, dtype=np.intp)
                        _lp_arr = _lp_arr[(_lp_arr >= 0) & (_lp_arr < weight.size) & (weight[_lp_arr] > 0.0)]
                        if _lp_arr.size > 0:
                            alm_eq_rows = np.unique(np.concatenate((zi_active_rows, _lp_arr)))
                            eq_sc_est = np.full(alm_eq_rows.size, min(f_ref_alm, 10.0), dtype=np.float64)
                            eq_sc_est[np.isin(alm_eq_rows, _lp_arr)] = 1.0e-6
                best_zi_rel = (
                    float(np.max(np.abs(res_chk[alm_eq_rows]) / np.maximum(eq_sc_est, 1.0e-12)))
                    if alm_eq_rows.size
                    else 0.0
                )
                if np.isfinite(best_zi_rel) and best_zi_rel > 1.0e-6 and _skip_terminal_alm:
                    fluid_alm_skipped = True
                elif np.isfinite(best_zi_rel) and best_zi_rel > 1.0e-6:
                    x_proj, ze_proj, res_proj, did_proj, final_zi_rel = self._run_fluid_alm_projection(
                        x,
                        z,
                        z_est_chk,
                        res_chk,
                        weight,
                        alm_eq_rows,
                        eq_scales=eq_sc_est,
                        state_lo=state_lo,
                        state_hi=state_hi,
                        minimum=minimum,
                        tbal_row_mask=tbal_row_mask_est,
                    )
                    if did_proj:
                        _obj_before_fl_est = self._weighted_objective(weight, res_chk)
                        _init_zi_rel_fl_est = float(best_zi_rel)
                        _obj_hyd_fl_est = self._weighted_objective(weight, res_proj)
                        _zi_hyd_fl_est = (
                            float(np.max(np.abs(res_proj[zi_active_rows])) / max(f_ref_alm, 1.0e-12))
                            if zi_active_rows.size
                            else float(final_zi_rel)
                        )
                        if hasattr(self, "reproject_thermal_balance_for_state"):
                            _x_th_fe = self.reproject_thermal_balance_for_state(x_proj, z_in=z, w_in=weight)
                            if _x_th_fe is not None:
                                _ze_th_fe = self.evaluate(_x_th_fe)
                                _res_th_fe = z - _ze_th_fe
                                _obj_th_fe = self._weighted_objective(weight, _res_th_fe)
                                _zi_th_fe = (
                                    float(np.max(np.abs(_res_th_fe[zi_active_rows])) / max(f_ref_alm, 1.0e-12))
                                    if zi_active_rows.size
                                    else _zi_hyd_fl_est
                                )
                                if (
                                    np.isfinite(_obj_th_fe)
                                    and np.isfinite(_zi_th_fe)
                                    and _obj_th_fe <= max(_obj_hyd_fl_est * 1.05 + 1.0, _obj_before_fl_est * 1.05 + 1.0)
                                    and _zi_th_fe <= max(_zi_hyd_fl_est * 1.05 + 1.0e-5, 1.0e-4)
                                ):
                                    x_proj, ze_proj, res_proj = _x_th_fe, _ze_th_fe, _res_th_fe
                                    _obj_hyd_fl_est = _obj_th_fe
                                    _zi_hyd_fl_est = _zi_th_fe
                        _pre_rf_snap_f = None
                        if self._mixed_active():
                            _pre_rf_obj_f = self._weighted_objective(weight, res_proj)
                            _pre_rf_zi_f = (
                                float(np.max(np.abs(res_proj[zi_active_rows])) / max(f_ref_alm, 1.0e-12))
                                if zi_active_rows.size
                                else 0.0
                            )
                            _pre_rf_snap_f = self.snapshot_runtime_state()
                            if self._freeze_pipe_law_restore_mask(x_proj, preserve_existing=False):
                                ze_rf_f = self.evaluate(x_proj)
                                res_rf_f = z - ze_rf_f
                                _rf_obj_f = self._weighted_objective(weight, res_rf_f)
                                _rf_zi_f = (
                                    float(np.max(np.abs(res_rf_f[zi_active_rows])) / max(f_ref_alm, 1.0e-12))
                                    if zi_active_rows.size
                                    else 0.0
                                )
                                if (
                                    np.isfinite(_rf_obj_f)
                                    and np.isfinite(_rf_zi_f)
                                    and _rf_obj_f <= max(_pre_rf_obj_f * 2.0 + 10.0, _pre_rf_obj_f + 50.0)
                                    and _rf_zi_f <= max(_pre_rf_zi_f * 2.0 + 1.0e-5, 1.0e-4)
                                ):
                                    ze_proj = ze_rf_f
                                    res_proj = res_rf_f
                                    _obj_hyd_fl_est = _rf_obj_f
                                    _zi_hyd_fl_est = _rf_zi_f
                                else:
                                    self.restore_runtime_state(_pre_rf_snap_f)
                                    _pre_rf_snap_f = None
                            else:
                                _pre_rf_snap_f = None
                        _fl_est_exploded = (
                            (not np.isfinite(_obj_hyd_fl_est))
                            or (
                                np.isfinite(_obj_before_fl_est)
                                and _obj_hyd_fl_est > max(_obj_before_fl_est * 5.0 + 50.0, _obj_before_fl_est + 500.0)
                                and (_init_zi_rel_fl_est <= 1.0e-2 or _obj_hyd_fl_est > _obj_before_fl_est * 20.0 + 1000.0)
                            )
                        )
                        if _fl_est_exploded:
                            if _pre_rf_snap_f is not None:
                                self.restore_runtime_state(_pre_rf_snap_f)
                            did_proj = False
                    if did_proj:
                        x = x_proj
                        cached_z_est = ze_proj
                        cached_residual = res_proj
                        cached_objective = self._weighted_objective(weight, res_proj)
                        evaluated_at_final_x = False
                        last_used_damping = max(last_used_damping, 1e-6)

            if not pin_cache_is_shared:
                pin_cached_s = pin_solver_cache.get("solver")
                if pin_cached_s is not None and hasattr(pin_cached_s, "_reset_pardiso"):
                    try:
                        pin_cached_s._reset_pardiso()
                    except Exception:
                        pass
                pin_solver_cache.clear()

            # 仅当终轮为无阻尼、无缩放、未因果截断纯净分解且未开启 Huber 重加权/未复用冻结旧因子/不在割线同伦期内时，写入强类型 SolveFactorSnapshot 供 BDR/Woodbury 复用
            _fin_clean_f = bool(
                _huber_irls_k is None
                and last_used_damping == 0.0
                and evaluated_at_final_x
                and frozen_steps_f == 0
                and _solve_state_f["clean_unscaled"]
                and (not _solve_state_f["causal_truncated"])
                and (not self._mixed_active() or iteration > 10)
                and H is not None
            )
            if _fin_clean_f:
                self._last_aat_solver = aat_solver if use_aat else None
                self._last_aat_solver_entry = (obj_id_key(H), aat_solver) if (use_aat and aat_solver is not None) else None
                self._last_linear_factor = (
                    aat_solver.last_linear_factor
                    if (use_aat and aat_solver is not None and aat_solver.last_linear_factor is not None)
                    else normal_solver.last_linear_factor
                )
                self._last_linear_factor_entry = (
                    (obj_id_key(H), self._last_linear_factor) if self._last_linear_factor is not None else None
                )
                self._last_factor_snapshot = make_factor_snapshot(
                    H,
                    self._last_aat_solver,
                    self._last_linear_factor,
                    is_unscaled_undamped=True,
                )
            else:
                self._last_aat_solver = None
                self._last_aat_solver_entry = None
                self._last_linear_factor = None
                self._last_linear_factor_entry = None
                self._last_factor_snapshot = None

            need_explicit_gain = (_huber_irls_k is None) and ((self.state_count <= 5000) or (self._last_linear_factor is None))
            if _huber_irls_k is not None:
                self._last_linear_factor = None
                self._last_linear_factor_entry = None
                self._last_estimate_aat_runtime = None
                self._last_factor_snapshot = None
            if not evaluated_at_final_x:
                if cached_z_est is not None:
                    z_est = cached_z_est
                    residual = cached_residual
                    objective = cached_objective
                else:
                    z_est = self.evaluate(x)
                    residual = z - z_est
                    objective = self._weighted_objective(weight, residual)
                H = self.jacobian_sparse(x)
                gain = (H.T @ (diags(weight) @ H)).tocsr() if need_explicit_gain else None
            else:
                if need_explicit_gain and (
                    gain is None
                    or getattr(gain, "format", None) != "csr"
                    or gain.shape != (self.state_count, self.state_count)
                    or gain.nnz == 0
                ):
                    gain = (H.T @ (diags(weight) @ H)).tocsr()
                elif not need_explicit_gain:
                    gain = None

            active_table = getattr(self.active_measurements, "table", None)
            if active_table is None or int(active_table.idx.size) != len(self.active_measurements):
                active_table = measurement_table_from_measurements(self.active_measurements)
            # 若平启动零流奇异点初检曾误报 obs=False，但终态收敛至真实非零流态 x 且列均衡满秩认证通过，刷新终态 obs
            if (not obs.observable) and converged and H is not None and int(H.shape[1]) == int(self.state_count):
                obs_final_chk = self._observability_result(H)
                if obs_final_chk.observable:
                    obs = enrich_observability_transparency(
                        obs_final_chk,
                        measurement_table=active_table,
                        pseudo_quota_max=self._effective_pseudo_quota_max(),
                    )
                    self.observability = obs
            result = EstimateResult(
                converged=bool(converged and obs.observable),
                iterations=int(iteration),
                objective=objective,
                max_correction=float(max_correction),
                residual_inf=float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0,
                x=x,
                z_est=z_est,
                residual=residual,
                H=H,
                gain=gain,
                measurements=self.active_measurements,
                observability=obs,
                measurement_table=active_table,
                final_step_rel=float(gn_step_rel_f),
                convergence_tol=float(self.tol),
                stall_accepted=conv_tag_f[0],
            )
            result._final_lm_damping = float(lm_damping)
            result._state_base_scales = state_scales
            if fluid_alm_skipped:
                result._alm_skipped = True
            if bdr_was_inexact or (
                _max_iter_cap is not None and not converged and iteration >= min(int(self.max_iter), max(1, int(_max_iter_cap)))
            ):
                result._iter_capped = True
            self.result = result
            # 平启动零流量奇点完全停滞判定（仅非限步完整求解）；重试种子须在写回网络模型之前取得
            flat_retry_seed = None
            if (
                _allow_flat_stall_retry
                and _max_iter_cap is None
                and not converged
                and not bool(getattr(result, "_iter_capped", False))
                and float(getattr(result, "_final_lm_damping", 0.0)) >= float(self._FLAT_STALL_MIN_DAMPING)
                and int(iteration) <= int(self._FLAT_STALL_MAX_ITERATIONS)
            ):
                flat_retry_seed = self._flat_start_retry_seed(x0)
            # 若调用方未显式指定 _write_back，仅在已收敛且可观测时自动写回 network，防止发散/不可观测脏状态污染原网络模型
            do_wb_f = (
                (int(getattr(self, "_suppress_write_back_depth", 0)) == 0 and bool(result.converged))
                if _write_back is None
                else bool(_write_back)
            )
            if do_wb_f:
                self._write_back_state(x)
            _bdr_acc = self._bdr_iter_accum
            if isinstance(_bdr_acc, list) and len(_bdr_acc) == 2:
                _bdr_acc[0] += int(iteration)
                _bdr_acc[1] += 1
            if flat_retry_seed is not None:
                snap_flat_f = self.snapshot_runtime_state()
                retry = self.estimate(
                    x0=flat_retry_seed,
                    observability=observability,
                    _weight_override=_weight_override,
                    _hint_lm_damping=_hint_lm_damping,
                    _max_iter_cap=_max_iter_cap,
                    _huber_irls_k=_huber_irls_k,
                    _skip_terminal_alm=_skip_terminal_alm,
                    _allow_bdr_inexact_stop=_allow_bdr_inexact_stop,
                    _allow_curvature_stall_handoff=_allow_curvature_stall_handoff,
                    _write_back=False,
                    _allow_flat_stall_retry=False,
                )
                if retry is not None and (
                    bool(retry.converged)
                    or (
                        np.isfinite(retry.objective)
                        and (not np.isfinite(result.objective) or float(retry.objective) < float(result.objective))
                    )
                ):
                    if do_wb_f or (_write_back is None and int(getattr(self, "_suppress_write_back_depth", 0)) == 0 and bool(retry.converged)):
                        self._write_back_state(retry.x)
                    return retry
                # 重试未改善：事务性回滚运行态缓存并恢复首次结果
                self.restore_runtime_state(snap_flat_f)
                self.result = result
            return result
        except BaseException:
            self.restore_runtime_state(_est_rt_snap)
            raise

    def _run_fluid_alm_projection(
        self,
        x_in: np.ndarray,
        z: np.ndarray,
        z_est_in: np.ndarray,
        res_in: np.ndarray,
        weight: np.ndarray,
        zi_rows: np.ndarray,
        *,
        eq_scales: np.ndarray,
        state_lo: np.ndarray,
        state_hi: np.ndarray,
        minimum: float,
        tbal_row_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
        """流体守恒流形统一 ALM 投影核（热/汽网自动执行水-热块下三角解耦子空间投影）。"""
        n_hyd = int(self.base_supply_temperature)
        alm_scales = self.alm_projection_state_scales(x_in)
        if 0 < n_hyd < int(self.state_count):
            H0 = self.jacobian_sparse(x_in)
            H0_csr = H0 if getattr(H0, "format", None) == "csr" else H0.tocsr()
            n_m = int(H0_csr.shape[0])
            has_th_col = np.zeros(n_m, dtype=bool)
            if H0_csr.nnz > 0:
                r_ids = np.repeat(np.arange(n_m, dtype=np.intp), np.diff(H0_csr.indptr))
                th_nz = H0_csr.indices >= n_hyd
                if np.any(th_nz):
                    has_th_col[r_ids[th_nz]] = True
            hyd_mask = ~has_th_col
            if tbal_row_mask is not None and tbal_row_mask.size == n_m:
                hyd_mask &= ~tbal_row_mask
            else:
                tbal_plan = self._get_compiled_meas_plan(self.active_measurements).get("tbal_plan")
                if tbal_plan is not None and "rows" in tbal_plan:
                    tb_r = np.asarray(tbal_plan["rows"], dtype=np.intp)
                    tb_r = tb_r[(tb_r >= 0) & (tb_r < n_m)]
                    hyd_mask[tb_r] = False
            hyd_mask[zi_rows] = True
            hyd_rows = np.flatnonzero(hyd_mask)
            zi_loc = np.searchsorted(hyd_rows, zi_rows)
            x_buf = x_in.copy()
            hyd_lo = state_lo[:n_hyd]
            hyd_hi = state_hi[:n_hyd]
            z_hyd = z[hyd_rows]

            def _clip_hyd(_xb: np.ndarray, raw: np.ndarray) -> np.ndarray:
                out = self._apply_state_ties(np.clip(raw, hyd_lo, hyd_hi), restore_pipe_law=False)
                if self.n_potential > 0:
                    out[: self.n_potential] = np.maximum(out[: self.n_potential], minimum)
                return out

            def _eval_hyd(cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                x_buf[:n_hyd] = cand
                ze = self.evaluate(x_buf)[hyd_rows]
                return ze, z_hyd - ze

            def _jac_hyd(cand: np.ndarray):
                x_buf[:n_hyd] = cand
                H_f = self.jacobian_sparse(x_buf)
                H_f_csr = H_f if getattr(H_f, "format", None) == "csr" else H_f.tocsr()
                return H_f_csr[hyd_rows][:, :n_hyd].tocsr()

            x_hyd_p, _, _, did_p, final_zi = run_equilibrated_alm_manifold_projection(
                x_in[:n_hyd],
                z_est_in[hyd_rows],
                res_in[hyd_rows],
                weight[hyd_rows],
                zi_loc,
                evaluate_fn=_eval_hyd,
                jacobian_fn=_jac_hyd,
                eq_scales=eq_scales,
                state_scales=alm_scales[:n_hyd],
                clip_bounds_fn=_clip_hyd,
                tol_eq=1.0e-6,
                gamma=5.0e3,
                max_outer=6,
                max_inner=4,
            )
            if did_p:
                x_out = x_in.copy()
                x_out[:n_hyd] = x_hyd_p
                ze_out = self.evaluate(x_out)
                r_out = z - ze_out
                # 水-热块下三角解耦闭环：水力 ALM 更新流量场后立即同步一次线性热力重投影，
                # 消除旧温度场与新流向的瞬态错配，再执行非零注入全量目标防爆裁决。
                non_zi_m_alm = np.ones(weight.size, dtype=bool)
                non_zi_m_alm[zi_rows] = False
                obj_non_zi_before = self._weighted_objective(weight[non_zi_m_alm], res_in[non_zi_m_alm])
                obj_non_zi_after = self._weighted_objective(weight[non_zi_m_alm], r_out[non_zi_m_alm])
                if (
                    hasattr(self, "reproject_thermal_balance_for_state")
                    and (
                        (not np.isfinite(obj_non_zi_after))
                        or (
                            np.isfinite(obj_non_zi_before)
                            and obj_non_zi_after > max(1.10 * obj_non_zi_before + 1.0, obj_non_zi_before + 10.0)
                        )
                    )
                ):
                    x_th_sync = self.reproject_thermal_balance_for_state(x_out, z_in=z, w_in=weight)
                    if x_th_sync is not None:
                        ze_th_sync = self.evaluate(x_th_sync)
                        r_th_sync = z - ze_th_sync
                        obj_non_zi_th = self._weighted_objective(weight[non_zi_m_alm], r_th_sync[non_zi_m_alm])
                        zi_th_sync = (
                            float(np.max(np.abs(r_th_sync[zi_rows]) / np.maximum(eq_scales, 1.0e-12)))
                            if zi_rows.size
                            else final_zi
                        )
                        if (
                            np.isfinite(obj_non_zi_th)
                            and np.isfinite(zi_th_sync)
                            and ((not np.isfinite(obj_non_zi_after)) or obj_non_zi_th < obj_non_zi_after)
                            and zi_th_sync <= max(final_zi * 1.05 + 1.0e-5, 1.0e-4)
                        ):
                            x_out, ze_out, r_out = x_th_sync, ze_th_sync, r_th_sync
                            obj_non_zi_after = obj_non_zi_th
                            final_zi = zi_th_sync
                if (
                    not np.isfinite(obj_non_zi_after)
                    or (
                        np.isfinite(obj_non_zi_before)
                        and obj_non_zi_after > max(1.25 * obj_non_zi_before + 10.0, obj_non_zi_before + 50.0)
                    )
                ):
                    return x_in, z_est_in, res_in, False, float(np.max(np.abs(res_in[zi_rows]) / np.maximum(eq_scales, 1.0e-12))) if zi_rows.size else 0.0
                return x_out, ze_out, r_out, True, final_zi
            return x_in, z_est_in, res_in, False, final_zi

        def _clip_full(_xb: np.ndarray, raw: np.ndarray) -> np.ndarray:
            out = self._apply_state_ties(np.clip(raw, state_lo, state_hi), restore_pipe_law=False)
            if self.n_potential > 0:
                out[: self.n_potential] = np.maximum(out[: self.n_potential], minimum)
            return out

        def _eval_full(cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ze = self.evaluate(cand)
            return ze, z - ze

        return run_equilibrated_alm_manifold_projection(
            x_in,
            z_est_in,
            res_in,
            weight,
            zi_rows,
            evaluate_fn=_eval_full,
            jacobian_fn=self.jacobian_sparse,
            eq_scales=eq_scales,
            state_scales=alm_scales,
            clip_bounds_fn=_clip_full,
            tol_eq=1.0e-6,
            gamma=5.0e3,
            max_outer=6,
            max_inner=4,
        )

    def _apply_terminal_conservation_projection(
        self,
        res: EstimateResult,
        *,
        weight_override: Optional[np.ndarray] = None,
    ) -> EstimateResult:
        """独立作用于已收敛点的流体零注入守恒流形投影算子（严禁重入主循环以免丢失平稳态收敛标志）。"""
        if res is None or res.x is None or res.x.size != self.state_count or not np.all(np.isfinite(res.x)):
            return res
        mixed_frozen_t = False
        saved_rt_snap_t = None
        _raw_saved_iter_t = self._cur_solve_iter
        _saved_cur_iter_t = 99 if _raw_saved_iter_t is None else int(_raw_saved_iter_t)
        self._cur_solve_iter = 99
        try:
            if self._mixed_active():
                saved_rt_snap_t = self.snapshot_runtime_state()
                self._freeze_pipe_law_restore_mask(res.x)
                mixed_frozen_t = True
            table = getattr(self.active_measurements, "table", None)
            if table is not None and int(table.value.size) == len(self.active_measurements):
                z = np.asarray(table.value, dtype=np.float64)
                raw_w_t = np.asarray(table.weight, dtype=np.float64)
                valid_t = np.asarray(table.valid, dtype=bool)
                default_w = np.where(valid_t, raw_w_t, 0.0) if valid_t.size == raw_w_t.size else raw_w_t
            else:
                z = np.asarray([item.value for item in self.active_measurements], dtype=np.float64)
                default_w = np.asarray(
                    [item.weight if bool(getattr(item, "valid", True)) else 0.0 for item in self.active_measurements],
                    dtype=np.float64,
                )
            w_cur = np.asarray(weight_override if weight_override is not None else default_w, dtype=np.float64)
            if z.size != w_cur.size or z.size == 0:
                if mixed_frozen_t:
                    self.restore_runtime_state(saved_rt_snap_t)
                res._alm_skipped = False
                return res
            zi_plan_rows = np.asarray(self._get_compiled_meas_plan(self.active_measurements).get("zi_rows", ()), dtype=np.int64)
            zi_plan_rows = zi_plan_rows[(zi_plan_rows >= 0) & (zi_plan_rows < w_cur.size)]
            zi_rows = zi_plan_rows[w_cur[zi_plan_rows] > 100.0]
            n_zi_only = int(zi_rows.size)
            law_plan_rows = np.asarray(self._get_compiled_meas_plan(self.active_measurements).get("law_rows", ()), dtype=np.int64)
            if self._mixed_active() and law_plan_rows.size and bool(self.PIPE_LAW_AS_ALM_EQUALITY):
                # 本构作为精确等式时：与零注入行一并作为守恒流形等式约束
                law_plan_rows = law_plan_rows[(law_plan_rows >= 0) & (law_plan_rows < w_cur.size)]
                law_plan_rows = law_plan_rows[w_cur[law_plan_rows] > 100.0]
                zi_rows = np.concatenate((zi_rows, law_plan_rows)).astype(np.int64)
                order_eq = np.argsort(zi_rows, kind="stable")
                zi_rows = zi_rows[order_eq]
            else:
                order_eq = None
            if zi_rows.size == 0:
                if mixed_frozen_t:
                    self.restore_runtime_state(saved_rt_snap_t)
                res._alm_skipped = False
                return res

            state_scales = getattr(res, "_state_base_scales", None)
            if state_scales is None or np.asarray(state_scales).size != self.state_count:
                state_scales = self.state_base_scales()
            state_lo, state_hi = self.state_bounds(readonly=True)
            minimum = 1.0e-12
            # 冻结混合列式恢复掩码后按当前冻结模型重算基线 ze0，确保与 ALM 评估函数严格自洽
            ze0 = (
                self.evaluate(res.x)
                if (mixed_frozen_t or res.z_est is None or res.z_est.size != z.size)
                else res.z_est
            )
            r0 = z - ze0
            _, flow_chk, _ = self._flow_state_arrays(res.x, need_derivative=False)
            f_ref = max(float(np.median(np.abs(flow_chk))) if flow_chk.size else 1.0, 1.0)
            eq_sc_vec = np.full(zi_rows.size, min(f_ref, 10.0), dtype=np.float64)
            if order_eq is not None:
                # 本构行等式尺度：κ·1e-3（tol_eq=1e-6 对应 |Δπ 失配|/π_base ≤ 1e-9）
                is_law_eq = np.zeros(zi_rows.size, dtype=bool)
                is_law_eq[np.isin(zi_rows, law_plan_rows)] = True
                eq_sc_vec[is_law_eq] = 1.0e-6
            x_p, ze_p, r_p, did_p, final_zi_p = self._run_fluid_alm_projection(
                res.x,
                z,
                ze0,
                r0,
                w_cur,
                zi_rows,
                eq_scales=eq_sc_vec,
                state_lo=state_lo,
                state_hi=state_hi,
                minimum=minimum,
            )
            res._alm_skipped = False
            if not did_p:
                if mixed_frozen_t:
                    self.restore_runtime_state(saved_rt_snap_t)
            if did_p:
                _obj_entry_fl_p = (
                    float(res.objective)
                    if (getattr(res, "objective", None) is not None and np.isfinite(float(res.objective)))
                    else float(np.dot(w_cur, r0 * r0))
                )
                _obj_init_fl_p = float(np.dot(w_cur, r0 * r0))
                _obj_ref_fl_p = min(_obj_entry_fl_p, _obj_init_fl_p)
                init_zi_err = (
                    float(np.max(np.abs(r0[zi_rows]) / np.maximum(eq_sc_vec, 1.0e-12)))
                    if zi_rows.size
                    else 0.0
                )
                _pre_rf_obj_t = float(np.dot(w_cur, r_p * r_p))
                _pre_rf_zi_t = (
                    float(np.max(np.abs(r_p[zi_rows]) / np.maximum(eq_sc_vec, 1.0e-12)))
                    if zi_rows.size
                    else 0.0
                )
                if hasattr(self, "reproject_thermal_balance_for_state"):
                    _x_th_ft = self.reproject_thermal_balance_for_state(x_p, z_in=z, w_in=w_cur)
                    if _x_th_ft is not None:
                        _ze_th_ft = self.evaluate(_x_th_ft)
                        _r_th_ft = z - _ze_th_ft
                        _obj_th_ft = float(np.dot(w_cur, _r_th_ft * _r_th_ft))
                        _zi_th_ft = (
                            float(np.max(np.abs(_r_th_ft[zi_rows]) / np.maximum(eq_sc_vec, 1.0e-12)))
                            if zi_rows.size
                            else _pre_rf_zi_t
                        )
                        if (
                            np.isfinite(_obj_th_ft)
                            and np.isfinite(_zi_th_ft)
                            and _obj_th_ft <= max(_pre_rf_obj_t * 1.05 + 1.0, _obj_ref_fl_p * 1.05 + 1.0)
                            and _zi_th_ft <= max(_pre_rf_zi_t * 1.05 + 1.0e-5, 1.0e-4)
                        ):
                            x_p, ze_p, r_p = _x_th_ft, _ze_th_ft, _r_th_ft
                            _pre_rf_obj_t = _obj_th_ft
                            _pre_rf_zi_t = _zi_th_ft
                            final_zi_p = _zi_th_ft
                if mixed_frozen_t:
                    _pre_rf_snap_t = self.snapshot_runtime_state()
                    # 投影接受新点 x_p 后尝试重冻本构掩码；若掩码翻转导致跳崖或零注入撕裂则原子回滚至投影闭合态掩码
                    if self._freeze_pipe_law_restore_mask(x_p, preserve_existing=False):
                        ze_rf_t = self.evaluate(x_p)
                        r_rf_t = z - ze_rf_t
                        _rf_obj_t = float(np.dot(w_cur, r_rf_t * r_rf_t))
                        _rf_zi_t = (
                            float(np.max(np.abs(r_rf_t[zi_rows]) / np.maximum(eq_sc_vec, 1.0e-12)))
                            if zi_rows.size
                            else 0.0
                        )
                        if (
                            np.isfinite(_rf_obj_t)
                            and np.isfinite(_rf_zi_t)
                            and _rf_obj_t <= max(_pre_rf_obj_t * 2.0 + 10.0, _pre_rf_obj_t + 50.0)
                            and _rf_zi_t <= max(_pre_rf_zi_t * 2.0 + 1.0e-5, 1.0e-4)
                        ):
                            ze_p = ze_rf_t
                            r_p = r_rf_t
                            final_zi_p = _rf_zi_t
                            _pre_rf_obj_t = _rf_obj_t
                        else:
                            self.restore_runtime_state(_pre_rf_snap_t)
                if (
                    (not np.isfinite(_pre_rf_obj_t))
                    or (
                        np.isfinite(_obj_ref_fl_p)
                        and _pre_rf_obj_t > max(_obj_ref_fl_p * 5.0 + 100.0, _obj_ref_fl_p + 500.0)
                        and (init_zi_err <= 1.0e-2 or _pre_rf_obj_t > _obj_ref_fl_p * 20.0 + 1000.0)
                    )
                ):
                    if mixed_frozen_t:
                        self.restore_runtime_state(saved_rt_snap_t)
                    did_p = False
            if did_p:
                res.x = x_p
                res.z_est = ze_p
                res.residual = r_p
                res.objective = float(np.dot(w_cur, r_p * r_p))
                res.residual_inf = float(np.linalg.norm(r_p, np.inf)) if r_p.size else 0.0
                res.H = self.jacobian_sparse(x_p)
                res.gain = (res.H.T @ (diags(w_cur) @ res.H)).tocsr() if self.state_count <= 5000 else None
                # 原地更新 res.x / residual / H 后主动失效绑定旧 id(res) 的阈值、杠杆、临界掩码与割线缓存，防止下游命中投影前脏缓存
                self._last_fluid_per_row_thr = None
                self._last_fluid_group_ids = None
                for _fl_cache_attr in ("_last_fluid_leverage", "_last_fluid_critical_mask", "_last_bdr_secant_H", "_last_bdr_equil_factor"):
                    _fl_c = getattr(self, _fl_cache_attr, None)
                    if isinstance(_fl_c, tuple) and len(_fl_c) >= 1 and _fl_c[0] == id(res):
                        setattr(self, _fl_cache_attr, None)
                if (not res.converged) and int(self.max_iter) >= 5 and res.H is not None:
                    H_chk_p = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                    sc_arr = np.asarray(state_scales, dtype=np.float64)
                    H_pu_chk = H_chk_p.copy()
                    if H_pu_chk.nnz > 0:
                        H_pu_chk.data = H_chk_p.data * sc_arr[H_chk_p.indices]
                    _law_in_range = (
                        law_plan_rows[(law_plan_rows >= 0) & (law_plan_rows < w_cur.size)]
                        if law_plan_rows.size > 0
                        else np.empty(0, dtype=np.int64)
                    )
                    # 同步剥离高权调压元件本构 REG_LAW（对齐 multi_energy_se.py），杜绝 REG_LAW 权重 1e4 撑爆 diag_pu 误翻收敛
                    if table is not None and getattr(table, "meas_type_code", None) is not None and int(table.meas_type_code.size) == w_cur.size:
                        _reg_law_rows_f = np.flatnonzero(np.asarray(table.meas_type_code, dtype=np.int16) == MEAS_TYPE_REG_LAW).astype(np.int64)
                    else:
                        _reg_law_rows_f = np.asarray(
                            [i_r for i_r, it_r in enumerate(self.active_measurements) if str(getattr(it_r, "meas_type", "")) == "REG_LAW"],
                            dtype=np.int64,
                        )
                    if _reg_law_rows_f.size > 0:
                        _law_in_range = np.unique(np.concatenate((_law_in_range, _reg_law_rows_f)).astype(np.int64))
                    law_kkt_rows_f = _law_in_range[w_cur[_law_in_range] > 100.0] if _law_in_range.size > 0 else _law_in_range
                    kkt_eq_rows_f = (
                        np.unique(np.concatenate((zi_rows, law_kkt_rows_f)).astype(np.int64))
                        if law_kkt_rows_f.size > 0
                        else zi_rows
                    )
                    w_neq_p = w_cur.copy()
                    w_neq_p[kkt_eq_rows_f] = 0.0
                    rhs_pu = np.asarray(H_pu_chk.T @ (w_neq_p * r_p), dtype=np.float64).ravel()
                    if kkt_eq_rows_f.size > 0:
                        try:
                            H_eq_f = H_pu_chk[kkt_eq_rows_f].tocsr()
                            if H_eq_f.nnz > 0:
                                rhs_eq_f = -np.asarray(H_eq_f @ rhs_pu, dtype=np.float64).ravel()
                                G_eq_f = (H_eq_f @ H_eq_f.T).tocsc()
                                reg_eq_f = np.maximum(1.0e-9 * np.asarray(G_eq_f.diagonal(), dtype=np.float64), 1.0e-10)
                                G_eq_f = G_eq_f + diags(reg_eq_f, format="csc")
                                lam_f, _ = NormalEquationSolver(assume_fixed_pattern=False).solve(
                                    G_eq_f, rhs_eq_f, return_factor_diag=False
                                )
                                if lam_f is not None and lam_f.size == kkt_eq_rows_f.size and np.all(np.isfinite(lam_f)):
                                    rhs_pu = rhs_pu + np.asarray(H_eq_f.T @ lam_f, dtype=np.float64).ravel()
                        except Exception:
                            pass
                    # Projected Box KKT：贴住盒下界且指向外侧（rhs_pu < 0）或贴住盒上界且指向外侧（rhs_pu > 0）的不可行梯度置零
                    if state_lo.size == rhs_pu.size and state_hi.size == rhs_pu.size:
                        tol_box_f = 1.0e-6 * np.maximum(sc_arr, 1.0e-6)
                        at_lo_f = (x_p <= state_lo + tol_box_f) & (rhs_pu < 0.0)
                        at_hi_f = (x_p >= state_hi - tol_box_f) & (rhs_pu > 0.0)
                        if np.any(at_lo_f | at_hi_f):
                            rhs_pu = rhs_pu.copy()
                            rhs_pu[at_lo_f | at_hi_f] = 0.0
                    # 切空间 KKT 分母与分子严格同口径使用非等式权重 w_neq_p，避免硬等式权重 1e6~1e8 将 KKT 残差压扁误翻收敛
                    diag_pu = sparse_col_sq_sum(H_pu_chk, w_neq_p)
                    kkt_scaled = float(np.max(np.abs(rhs_pu) / np.maximum(diag_pu, 1.0))) if rhs_pu.size else 0.0
                    pipe_law_kkt_ok_f = (
                        law_kkt_rows_f.size == 0
                        or float(np.max(np.sqrt(np.maximum(w_cur[law_kkt_rows_f], 0.0)) * np.abs(r_p[law_kkt_rows_f]))) <= 5.0
                    )
                    if pipe_law_kkt_ok_f and final_zi_p <= 1.0e-4 and kkt_scaled <= max(2.5e-4, 250.0 * float(self.tol)):
                        obs_p = getattr(res, "observability", None)
                        res.converged = bool(obs_p is None or obs_p.observable)
                        res.max_correction = min(float(res.max_correction), kkt_scaled)
                refreshed_ok = False
                prev_aat_s = self._last_aat_solver
                if prev_aat_s is not None and res.H is not None:
                    try:
                        H_csr_p = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                        H_pu_p = H_csr_p.copy()
                        if H_pu_p.nnz > 0:
                            H_pu_p.data = H_csr_p.data * state_scales[H_csr_p.indices]
                        sqrt_w_p = np.sqrt(np.maximum(w_cur, 0.0))
                        A_csr_p = H_pu_p.T.tocsr(copy=True)
                        if A_csr_p.nnz > 0:
                            A_csr_p.data *= sqrt_w_p[A_csr_p.indices]
                        if prev_aat_s.refresh_unregularized_factor(A_csr_p.tocsc()):
                            self._last_aat_solver_entry = (obj_id_key(res.H), prev_aat_s)
                            self._last_linear_factor = prev_aat_s.last_linear_factor
                            self._last_linear_factor_entry = (
                                (obj_id_key(res.H), self._last_linear_factor)
                                if self._last_linear_factor is not None
                                else None
                            )
                            self._last_factor_snapshot = make_factor_snapshot(
                                res.H,
                                prev_aat_s,
                                self._last_linear_factor,
                                is_unscaled_undamped=True,
                            )
                            refreshed_ok = True
                    except Exception:
                        refreshed_ok = False
                if not refreshed_ok:
                    self._last_aat_solver = None
                    self._last_aat_solver_entry = None
                    self._last_linear_factor = None
                    self._last_linear_factor_entry = None
                    self._last_factor_snapshot = None
                if int(getattr(self, "_suppress_write_back_depth", 0)) == 0 and bool(res.converged):
                    self._write_back_state(x_p)
            return res
        except BaseException:
            if mixed_frozen_t:
                self.restore_runtime_state(saved_rt_snap_t)
            raise
        finally:
            self._cur_solve_iter = 99 if _saved_cur_iter_t is None else int(_saved_cur_iter_t)

    def identify_bad_data(
        self,
        result: Optional[EstimateResult] = None,
        threshold: Optional[float] = None,
        *,
        weight_override: Optional[np.ndarray] = None,
    ) -> Tuple[List[BadDataItem], np.ndarray]:
        result = result or self.result
        if result is None:
            raise RuntimeError("state estimation has not run")
        threshold_value = self.bad_threshold if threshold is None else float(threshold)
        table = getattr(result, "measurement_table", None)
        n_meas = (
            int(table.weight.size)
            if (table is not None and getattr(table, "weight", None) is not None and int(table.weight.size) > 0)
            else len(result.measurements)
        )
        if n_meas == 0:
            self.bad_data = []
            self.normalized_residual = np.empty(0, dtype=np.float64)
            return [], self.normalized_residual

        if table is not None and int(table.weight.size) == n_meas:
            raw_w_id = np.asarray(table.weight, dtype=np.float64)
            valid_id = np.asarray(table.valid, dtype=bool)
            orig_weights = np.where(valid_id, raw_w_id, 0.0) if valid_id.size == n_meas else raw_w_id
        else:
            orig_weights = np.asarray(
                [item.weight if bool(getattr(item, "valid", True)) else 0.0 for item in result.measurements],
                dtype=np.float64,
            )
        if weight_override is not None:
            weights = np.asarray(weight_override, dtype=np.float64)
            w_override_diff = (weights.shape != orig_weights.shape) or (not bool(np.array_equal(weights, orig_weights)))
        else:
            weights = orig_weights
            w_override_diff = False

        # 守恒约束、估计器内部合成伪量测及 BDR 动态重锚伪量测受不可删保护；外部传入伪量测仍允许参与坏数据辨识
        max_raw_f = int(self._raw_input_max_idx)
        reanch_ids_f = self._fluid_reanchored_pseudo_ids
        reanch_arr_f = np.asarray(sorted(reanch_ids_f), dtype=np.int64) if reanch_ids_f else np.empty(0, dtype=np.int64)
        if table is not None and int(table.idx.size) == n_meas:
            is_protected = measurement_table_bad_data_protected_mask(table)
            st_f = measurement_table_status_code(table)
            idx_f = np.asarray(table.idx, dtype=np.int64)
            if st_f.size == n_meas and idx_f.size == n_meas:
                dyn_prot_f = idx_f > max_raw_f
                if reanch_arr_f.size > 0:
                    dyn_prot_f = dyn_prot_f | np.isin(idx_f, reanch_arr_f)
                is_protected = is_protected | ((st_f == MEAS_STATUS_PSEUDO) & dyn_prot_f)
        else:
            reanch_set_f = set(int(x) for x in reanch_arr_f.tolist())
            is_protected = np.asarray(
                [
                    str(getattr(item, "meas_type", "")) in ("FLOW_BALANCE", "TS_BALANCE", "TR_BALANCE", "H_BALANCE", "PIPE_LAW", "REG_LAW")
                    or (
                        int(getattr(item, "status", 0)) == MEAS_STATUS_PSEUDO
                        and (int(getattr(item, "idx", 0)) > max_raw_f or int(getattr(item, "idx", 0)) in reanch_set_f)
                    )
                    for item in result.measurements
                ],
                dtype=bool,
            )

        # 使用精确杠杆 h_ii = diag(H G^-1 H^T) = diag(H_pu G_pu^-1 H_pu^T) 在标幺良态空间计算标准化残差
        leverage = None
        H_for_unmask = result.H
        res_for_id = np.asarray(result.residual, dtype=np.float64)
        self._last_bdr_lookahead_used = False
        if result.H is not None and result.H.shape[0] == n_meas and self.state_count > 0:
            cached_solver = extract_bound_factor(self._last_aat_solver_entry, result.H)
            cached_fac = cached_solver.last_cholmod_factor if cached_solver is not None else None
            cached_lin_fac = extract_bound_factor(self._last_linear_factor_entry, result.H)
            if cached_lin_fac is None:
                cached_lin_fac = cached_fac
            cached_op = cached_solver.last_normal_operand if cached_solver is not None else None
            state_scales = getattr(result, "_state_base_scales", None)
            if state_scales is None or np.asarray(state_scales).size != int(result.H.shape[1]):
                state_scales = self.state_base_scales()
            state_scales = np.asarray(state_scales, dtype=np.float64)
            H_csr = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
            H_csr, bdr_sec_mod = self._apply_bdr_secant_floor_to_jacobian(
                H_csr,
                result.x,
                result.residual,
                weights,
                is_protected,
                threshold_value,
            )
            H_for_unmask = H_csr
            self._last_bdr_secant_H = (obj_id_key(result), H_csr) if bdr_sec_mod else None
            if bdr_sec_mod or w_override_diff:
                cached_fac = None
                cached_lin_fac = None
                cached_op = None
            H_pu = H_csr.copy()
            if H_pu.nnz > 0:
                H_pu.data = H_csr.data * state_scales[H_csr.indices]
            if cached_lin_fac is not None and self.state_count > 1024 and cached_fac is None:
                gain_pu = None
            else:
                base_g = (
                    result.gain
                    if (result.gain is not None and not bdr_sec_mod and not w_override_diff)
                    else (H_csr.T @ (diags(weights) @ H_csr)).tocsr()
                )
                D_s = diags(state_scales, format="csc")
                base_g_csc = base_g.tocsc() if issparse(base_g) else csc_matrix(base_g)
                gain_pu = (D_s @ base_g_csc @ D_s).tocsr()
            # 无 CHOLMOD/PARDISO 且无缓存线性因子时（BDR 中间限步/Huber 轮次），构建对称 Jacobi 均衡 SuperLU 因子，
            # 同时供精确杠杆率与一步条件后验去相关复用，避免跨量纲病态增益（对角跨度可达 1e26）分解奇异导致杠杆率整体失效。
            self._last_bdr_equil_factor = None
            if cached_lin_fac is None and cached_fac is None and gain_pu is not None and self.state_count > 256:
                eq_fac = build_equilibrated_superlu_factor(gain_pu.tocsc())
                if eq_fac is not None:
                    cached_lin_fac = eq_fac
                    self._last_bdr_equil_factor = (obj_id_key(result), eq_fac)
            try:
                leverage = measurement_leverage_for_bad_data(
                    H_pu,
                    gain_pu,
                    cholmod_factor=cached_fac,
                    aat_operand=cached_op,
                    linear_factor=cached_lin_fac,
                    weights=weights,
                    residual=result.residual,
                    is_pseudo=is_protected,
                    dense_state_limit=256,
                    sparse_threshold=256,
                    sparse_state_limit=500_000,
                )
            except Exception:
                leverage = None
            # 截断（非驻点）估计：以一步牛顿前瞻残差替代当前残差进入统计检验，剥离未收敛暂态（驻点处二者恒等）
            if (
                leverage is not None
                and not bool(getattr(result, "converged", False))
                and bool(self.BDR_NEWTON_LOOKAHEAD)
            ):
                la_fac = cached_lin_fac if cached_lin_fac is not None else (cached_fac if callable(cached_fac) else None)
                r_la = None
                try:
                    r_la = newton_lookahead_residual(H_pu, result.residual, weights, factor=la_fac, gain_pu=gain_pu)
                except Exception:
                    r_la = None
                if r_la is not None and r_la.size == n_meas:
                    res_for_id = r_la
                    self._last_bdr_lookahead_used = True

        if leverage is not None and leverage.size == n_meas:
            normalized, critical_mask = compute_normalized_residuals_for_bad_data(
                np.asarray(result.residual, dtype=np.float64),
                weights,
                leverage,
                is_pseudo=is_protected,
            )
            z_vals_bdr = (
                np.asarray(table.value, dtype=np.float64)
                if (table is not None and int(table.value.size) == n_meas)
                else np.asarray([item.value for item in result.measurements], dtype=np.float64)
            )
            unmask_pseudo_paired_gross_errors(
                H_for_unmask,
                np.asarray(result.residual, dtype=np.float64),
                weights,
                leverage,
                normalized,
                critical_mask,
                is_pseudo=is_protected,
                z_values=z_vals_bdr,
            )
            if bool(self._last_bdr_lookahead_used):
                # 暂态稳健合取检验：仅当当前残差与牛顿前瞻（预测驻点）残差同时显著时才判为粗差，
                # 对前瞻残差同样执行伪配对强粗差解封，避免将已解封伪配对粗差在前瞻支错误归零
                normalized_la, crit_la = compute_normalized_residuals_for_bad_data(
                    res_for_id,
                    weights,
                    leverage,
                    is_pseudo=is_protected,
                )
                unmask_pseudo_paired_gross_errors(
                    H_for_unmask,
                    np.asarray(res_for_id, dtype=np.float64),
                    weights,
                    leverage,
                    normalized_la,
                    crit_la,
                    is_pseudo=is_protected,
                    z_values=z_vals_bdr,
                )
                normalized = np.minimum(normalized, normalized_la)
            # 掩蔽权重为 0（已剔除）的行不再上报
            normalized = np.where(weights > 0.0, normalized, 0.0)
        else:
            critical_mask = np.zeros(n_meas, dtype=bool)
            normalized = np.where(
                weights > 0.0,
                np.sqrt(np.maximum(weights, 0.0)) * np.abs(result.residual),
                0.0,
            )

        # 固定流量解耦纯热力稳健 IRLS 粗差显影：在不修改耦合雅可比 dim_w_cap 的前提下，
        # 穿透高权自掩蔽与跨场杠杆隐身，显影违背热力学混温/混焓守恒的温度/比焓粗差，并保护与守恒场高度一致的精密好测点；
        # 严格在 compute_adaptive_bad_threshold 之后注入其自标定得分，防止反过来撑爆同组桶阈值引发自我掩蔽。
        thermal_quiet_good: set[int] = set()
        thermal_bad_score_map: Dict[int, float] = {}
        if (self.network.thermal or self.network.steam) and result.x is not None:
            z_vals_dec_th = (
                np.asarray(table.value, dtype=np.float64)
                if (table is not None and int(table.value.size) == n_meas)
                else (result.z_est + result.residual if (result.z_est is not None and result.residual is not None) else None)
            )
            if z_vals_dec_th is not None and z_vals_dec_th.size == n_meas:
                th_bad_scores, th_quiet = self._decoupled_thermal_irls_bad_scores(
                    result.x, z_vals_dec_th, weights, is_protected
                )
                if th_bad_scores:
                    for r_th_b, sc_th_b in th_bad_scores.items():
                        if 0 <= r_th_b < n_meas and weights[r_th_b] > 0.0 and not is_protected[r_th_b]:
                            critical_mask[r_th_b] = False
                            if float(sc_th_b) > thermal_bad_score_map.get(int(r_th_b), 0.0):
                                thermal_bad_score_map[int(r_th_b)] = float(sc_th_b)
                    thermal_quiet_good = th_quiet

        self._last_fluid_critical_mask = (obj_id_key(result), np.asarray(critical_mask, dtype=bool).copy())
        n_eff = int(np.count_nonzero((weights > 0.0) & (~is_protected) & (~critical_mask)))
        # 按流体物理量纲（压力/流量/供水温度/比焓/热功率/回水温度）构造分组标识：
        # 显式解耦热网供水温度（~95°C，组 3）与回水温度（~45°C，组 6），消除 2.2 倍比例噪声标准差混桶引发的供水温度误删
        mt_codes = getattr(table, "meas_type_code", None) if table is not None else None
        if mt_codes is not None and int(np.asarray(mt_codes).size) == n_meas:
            mt_c = np.asarray(mt_codes, dtype=np.int16)
            p_codes = tuple(int(MEAS_TYPE_CODES[k]) for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO") if k in MEAS_TYPE_CODES)
            f_codes = tuple(int(MEAS_TYPE_CODES[k]) for k in ("FLOW", "FLOW_FROM", "FLOW_TO") if k in MEAS_TYPE_CODES)
            h_codes = tuple(int(MEAS_TYPE_CODES[k]) for k in ("ENTHALPY", "H_FROM", "H_TO") if k in MEAS_TYPE_CODES)
            q_codes = tuple(int(MEAS_TYPE_CODES[k]) for k in ("HEAT", "HEAT_PRIMARY", "HEAT_SECONDARY") if k in MEAS_TYPE_CODES)
            tr_codes = tuple(int(MEAS_TYPE_CODES[k]) for k in ("T_RETURN", "TR_FROM", "TR_TO") if k in MEAS_TYPE_CODES)
            eq_codes = tuple(
                int(MEAS_TYPE_CODES[k])
                for k in ("PIPE_LAW", "REG_LAW", "FLOW_BALANCE", "TS_BALANCE", "TR_BALANCE", "H_BALANCE", "P_LOSS_BALANCE")
                if k in MEAS_TYPE_CODES
            )
            fluid_group_ids = np.full(n_meas, 3, dtype=np.int64)  # 默认供水/通用温度类 3
            if p_codes:
                fluid_group_ids[np.isin(mt_c, p_codes)] = 1
            if f_codes:
                fluid_group_ids[np.isin(mt_c, f_codes)] = 2
            if h_codes:
                fluid_group_ids[np.isin(mt_c, h_codes)] = 4
            if q_codes:
                fluid_group_ids[np.isin(mt_c, q_codes)] = 5
            if tr_codes:
                fluid_group_ids[np.isin(mt_c, tr_codes)] = 6
            if eq_codes:
                fluid_group_ids[np.isin(mt_c, eq_codes)] = 7
        else:
            fluid_group_ids = None
        z_vals_f_id = (
            np.asarray(table.value, dtype=np.float64)
            if (table is not None and int(table.value.size) == n_meas)
            else (result.z_est + result.residual if (result.z_est is not None and result.residual is not None) else None)
        )
        jac_row_norms_f: Optional[np.ndarray] = None
        if result.H is not None and hasattr(result.H, "tocsr") and int(result.H.shape[0]) == n_meas:
            f_sc_id = getattr(result, "_state_base_scales", None)
            if f_sc_id is None or np.asarray(f_sc_id).size != int(result.H.shape[1]):
                f_sc_id = self.state_base_scales()
            H_id_csr = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
            if H_id_csr.nnz > 0:
                H_id_pu = H_id_csr.copy()
                H_id_pu.data = H_id_csr.data * np.asarray(f_sc_id, dtype=np.float64)[H_id_csr.indices]
                jac_row_norms_f = np.sqrt(sparse_row_sq_sum(H_id_pu))
        # 幅值代理采用留一预测（与 ẑ 同号取小）：粗差会把 ẑ 拖向自身而自抬门限，留一预测不含该量测自身影响
        z_est_thr_f = (
            deleted_prediction_magnitude_proxy(z_vals_f_id, result.z_est, result.residual, weights, leverage)
            if (z_vals_f_id is not None and result.z_est is not None and leverage is not None)
            else result.z_est
        )
        eff_threshold, per_row_thr = compute_adaptive_bad_threshold(
            threshold_value,
            n_eff if n_eff > 0 else int(np.count_nonzero(weights > 0.0)),
            normalized=normalized,
            weights=weights,
            residual=result.residual,
            active_mask=(weights > 0.0),
            protected_mask=is_protected,
            critical_mask=critical_mask,
            group_ids=fluid_group_ids,
            z_values=z_vals_f_id,
            z_est=z_est_thr_f,
            leverage=leverage,
            jacobian_row_norms=jac_row_norms_f,
            bucket_scale_memory=self._bdr_bucket_scale_memory,
            update_scale_memory=bool(self._bdr_update_scale_memory),
            converged=bool(
                result.converged
                and not getattr(result, "_iter_capped", False)
                and not getattr(result, "_coarse_stopped", False)
            ),
            min_bucket_size=8,
        )
        # 势-流跨通道非线性方差传播包络：当本流体域压力背景噪声显著超标 (>1.5σ) 时，
        # 按 q = c * sqrt(|Δπ|) 将两端压力噪声向无源管道流量测点精确传播，根除高导轻载管假阳性
        if (
            fluid_group_ids is not None
            and table is not None
            and z_vals_f_id is not None
            and z_est_thr_f is not None
            and result.x is not None
            and self.n_potential > 0
        ):
            per_row_thr = self.apply_fluid_potential_to_flow_envelope(
                per_row_thr,
                eff_threshold,
                pot_x=np.asarray(result.x[: self.n_potential], dtype=np.float64),
                pot_mask=(fluid_group_ids == 1) & (weights > 0.5) & (~is_protected) & (~critical_mask),
                flow_mask=(fluid_group_ids == 2) & (weights > 0.0) & (~is_protected) & (~critical_mask),
                device_type_codes=np.asarray(table.device_type_code, dtype=np.int16),
                device_pos=np.asarray(table.device_pos, dtype=np.int64),
                residual=np.asarray(result.residual, dtype=np.float64),
                normalized=normalized,
                weights=weights,
                z_values=z_vals_f_id,
                z_est=np.asarray(z_est_thr_f, dtype=np.float64),
                leverage=leverage,
                bucket_scale_memory=self._bdr_bucket_scale_memory,
                update_scale_memory=bool(self._bdr_update_scale_memory),
                mem_key_base=-50000,
            )
        if thermal_bad_score_map:
            th_irls_thr_cap_f = max(float(eff_threshold), 6.0)
            for r_th_b, sc_th_b in thermal_bad_score_map.items():
                if 0 <= r_th_b < n_meas:
                    if sc_th_b > float(normalized[r_th_b]):
                        normalized[r_th_b] = float(sc_th_b)
                    if per_row_thr is not None and float(per_row_thr[r_th_b]) > th_irls_thr_cap_f:
                        per_row_thr[r_th_b] = th_irls_thr_cap_f
        self._last_fluid_per_row_thr = per_row_thr
        self._last_fluid_leverage = (obj_id_key(result), leverage) if leverage is not None else None
        self._last_fluid_group_ids = fluid_group_ids
        if thermal_quiet_good:
            # 当前存在已由热力学守恒显影的真粗差时，暂缓对与纯热力稳健守恒场完美吻合的精密正常测点下手（防高权好测点先被误杀）
            for r_qg in thermal_quiet_good:
                if 0 <= r_qg < n_meas:
                    normalized[r_qg] = 0.0
        hit_pos = (
            np.flatnonzero(normalized > per_row_thr)
            if per_row_thr is not None
            else np.flatnonzero(normalized > eff_threshold)
        )
        if hit_pos.size > 1:
            if per_row_thr is not None:
                rel_sig = normalized[hit_pos] / np.maximum(per_row_thr[hit_pos], 1.0e-12)
                order = np.argsort(-rel_sig, kind="mergesort")
            else:
                order = np.argsort(-normalized[hit_pos], kind="mergesort")
            hit_pos = hit_pos[order]

        bad = []
        res_meas_list = getattr(result, "measurements", None)
        use_res_meas = bool(res_meas_list is not None and len(res_meas_list) >= n_meas)
        act_meas_list = getattr(self, "active_measurements", None)
        for pos in hit_pos.tolist():
            if use_res_meas:
                measurement = res_meas_list[pos]
            elif act_meas_list is not None and pos < len(act_meas_list):
                measurement = act_meas_list[pos]
            else:
                continue
            meas_val_i = (
                float(table.value[pos])
                if (table is not None and getattr(table, "value", None) is not None and pos < int(table.value.size))
                else float(measurement.value)
            )
            bad.append(
                BadDataItem(
                    measurement=measurement,
                    residual=float(result.residual[pos]),
                    normalized_residual=float(normalized[pos]),
                    estimated_value=float(result.z_est[pos]),
                    measured_value=meas_val_i,
                    row_pos=pos,
                )
            )
        self.bad_data = bad
        self.normalized_residual = normalized
        return bad, normalized

    def sanitize_vacuum_potential_state(
        self,
        state_vec: Optional[np.ndarray],
        *,
        collapse_ratio: float = 0.08,
        max_frac: float = 0.15,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """局部净化流体温启动状态中的真空奇点坑节点（p < collapse_ratio * med_p）。

        数学原理：当强坏流量在首轮将极少数相邻节点压力拉穿至 p -> 0+ 真空奇点时，
        ∂(p^α)/∂p -> 0 导致雅可比奇异黑洞；删坏后若原样温启动，健康节点难以跳出黑洞并将周边
        全部正常流量测点连带屠杀。本方法仅对占比 < max_frac 的极少数真空节点以 1-hop 正常邻接
        势能均值复位（同步刷新受影响无源管道混合流量初值），理想无噪与正常工况零触发零改动。
        """
        if state_vec is None or self.n_potential < 4:
            return state_vec, False
        xv = np.asarray(state_vec, dtype=np.float64)
        if xv.size < self.n_potential or not np.all(np.isfinite(xv)):
            return state_vec, False
        net = self.network
        pw = max(float(net.potential_power), 1.0e-12)
        pot = np.maximum(xv[: self.n_potential], 1.0e-12)
        p_arr = pot ** (1.0 / pw)
        med_p = float(np.median(p_arr))
        if not np.isfinite(med_p) or med_p <= 1.0e-2:
            return state_vec, False
        vac_mask = p_arr < (float(collapse_ratio) * med_p)
        n_vac = int(np.count_nonzero(vac_mask))
        if n_vac <= 0 or n_vac >= int(max(1, int(float(max_frac) * self.n_potential))):
            return state_vec, False

        cleaned = xv.copy()
        med_pot = float(med_p ** pw)
        ei = np.asarray(net.edge_i, dtype=np.intp)
        ej = np.asarray(net.edge_j, dtype=np.intp)
        # 向量化统计每个真空节点 1-hop 非真空邻接节点的势能均值
        nb_sum = np.zeros(self.n_potential, dtype=np.float64)
        nb_cnt = np.zeros(self.n_potential, dtype=np.int64)
        if ei.size > 0 and ej.size == ei.size:
            vi_vac = vac_mask[ei] & (~vac_mask[ej])
            if np.any(vi_vac):
                np.add.at(nb_sum, ei[vi_vac], pot[ej[vi_vac]])
                np.add.at(nb_cnt, ei[vi_vac], 1)
            vj_vac = vac_mask[ej] & (~vac_mask[ei])
            if np.any(vj_vac):
                np.add.at(nb_sum, ej[vj_vac], pot[ei[vj_vac]])
                np.add.at(nb_cnt, ej[vj_vac], 1)
        vac_idx = np.flatnonzero(vac_mask)
        repl_pot = np.where(nb_cnt[vac_idx] > 0, nb_sum[vac_idx] / np.maximum(nb_cnt[vac_idx], 1), med_pot)
        cleaned[vac_idx] = np.maximum(repl_pot, 1.0e-12)
        # 混合列式下同步刷新与被救出真空节点相连的无源管道流量状态，消除旧的数百倍虚流残留冲击
        if self._mixed_active() and self.n_passive_flow > 0 and cleaned.size >= self.base_supply_temperature:
            pe = np.asarray(net.passive_edge_pos, dtype=np.intp)
            inc_vac = vac_mask[ei[pe]] | vac_mask[ej[pe]]
            if np.any(inc_vac):
                q_ref = self._classic_passive_flows(cleaned[: self.n_potential])
                q_sl = cleaned[self.base_passive_flow : self.base_supply_temperature]
                q_sl[inc_vac] = q_ref[inc_vac]
            # 停运/零导纳无源管段强制归零
            edge_act = getattr(net, "edge_active", None)
            de_edges = np.asarray(net.edge_conductance[pe], dtype=np.float64) <= 0.0
            if edge_act is not None and len(edge_act) == len(net.edges):
                de_edges |= ~np.asarray(edge_act, dtype=bool)[pe]
            if np.any(de_edges):
                cleaned[self.base_passive_flow : self.base_supply_temperature][de_edges] = 0.0
        sb_lo, sb_hi = self.state_bounds(readonly=True)
        if sb_lo.size == cleaned.size and sb_hi.size == cleaned.size:
            cleaned = np.clip(cleaned, sb_lo, sb_hi)
            if self.n_potential > 0:
                cleaned[: self.n_potential] = np.maximum(cleaned[: self.n_potential], 1.0e-12)
        return cleaned, True

    def apply_fluid_potential_to_flow_envelope(
        self,
        per_row_thr: Optional[np.ndarray],
        base_thr: float,
        *,
        pot_x: np.ndarray,
        pot_mask: np.ndarray,
        flow_mask: np.ndarray,
        device_type_codes: np.ndarray,
        device_pos: np.ndarray,
        residual: np.ndarray,
        normalized: np.ndarray,
        weights: np.ndarray,
        z_values: np.ndarray,
        z_est: np.ndarray,
        leverage: Optional[np.ndarray] = None,
        bucket_scale_memory: Optional[Dict[int, float]] = None,
        update_scale_memory: bool = False,
        mem_key_base: int = -50000,
    ) -> Optional[np.ndarray]:
        """按流体非线性阻力律 q = c * sign(Δπ) * sqrt(|Δπ|) 将势通道背景压力噪声传播至无源管道流量包络。"""
        n_rows = int(weights.size)
        if n_rows <= 0 or pot_x.size < self.n_potential or self.n_potential <= 0:
            return per_row_thr
        p_m = np.asarray(pot_mask, dtype=bool)
        f_m = np.asarray(flow_mask, dtype=bool)
        if int(np.count_nonzero(p_m)) < 8 or not np.any(f_m):
            return per_row_thr
        # 剥离准零死区后在势通道高冗余主体上估计无偏背景标准化膨胀率与物理压力标准差
        p_pos = p_m & (normalized > 2.5e-2)
        p_use = p_pos if int(np.count_nonzero(p_pos)) >= 8 else p_m
        norm_p = np.asarray(normalized[p_use], dtype=np.float64)
        if leverage is not None and int(np.asarray(leverage).size) == n_rows:
            s_p = np.clip(1.0 - weights[p_use] * np.maximum(np.asarray(leverage, dtype=np.float64)[p_use], 0.0), 0.0, 1.0)
            gam = 0.02
            eta_p = np.sqrt(s_p / np.maximum((1.0 - gam) * s_p + gam, 1.0e-12))
            norm_p = norm_p / np.maximum(eta_p, 0.25)
        pot_bg_scale = float(robust_half_normal_scale(norm_p))
        sigma_p = float(robust_half_normal_scale(np.abs(residual[p_use])))
        n_p_use = int(norm_p.size)
        sc_key = int(mem_key_base) - 1
        sp_key = int(mem_key_base) - 2
        pot_bg_scale = apply_falsifiable_scale_memory(
            bucket_scale_memory,
            sc_key,
            pot_bg_scale,
            n_p_use,
            update_scale_memory=False,
            min_store_gate=1.50,
            max_store_val=5000.0,
        )
        sigma_p = apply_falsifiable_scale_memory(
            bucket_scale_memory,
            sp_key,
            sigma_p,
            n_p_use,
            update_scale_memory=False,
            min_store_gate=1.0e-9,
            max_store_val=1.0e6,
        )
        if pot_bg_scale <= 1.50 or not np.isfinite(sigma_p) or sigma_p <= 1.0e-9:
            return per_row_thr
        if bucket_scale_memory is not None and update_scale_memory:
            apply_falsifiable_scale_memory(
                bucket_scale_memory, sc_key, pot_bg_scale, n_p_use, update_scale_memory=True, min_store_gate=0.0, max_store_val=5000.0
            )
            apply_falsifiable_scale_memory(
                bucket_scale_memory, sp_key, sigma_p, n_p_use, update_scale_memory=True, min_store_gate=0.0, max_store_val=1.0e6
            )

        pipe_codes = tuple(int(c) for n, c in DEVICE_TYPE_CODES.items() if str(n).endswith("Pipe"))
        if not pipe_codes:
            return per_row_thr
        f_rows = np.flatnonzero(f_m & np.isin(device_type_codes, pipe_codes))
        if f_rows.size == 0:
            return per_row_thr
        net = self.network
        n_edges = int(net.edge_i.size)
        epos = device_pos[f_rows]
        valid_e = (epos >= 0) & (epos < n_edges)
        if not np.any(valid_e):
            return per_row_thr
        f_rows = f_rows[valid_e]
        epos = epos[valid_e]
        c_e = np.asarray(net.edge_conductance, dtype=np.float64)[epos]
        pos_c = np.isfinite(c_e) & (c_e > 1.0e-12)
        if not np.any(pos_c):
            return per_row_thr
        f_rows = f_rows[pos_c]
        epos = epos[pos_c]
        c_e = c_e[pos_c]

        pw = max(float(net.potential_power), 1.0e-12)
        p_node = np.maximum(pot_x[: self.n_potential], 1.0e-12) ** (1.0 / pw)
        sigma_pi = pw * (p_node ** (pw - 1.0)) * sigma_p
        sig_dpi = np.hypot(sigma_pi[net.edge_i[epos]], sigma_pi[net.edge_j[epos]])
        induced_1sigma = c_e * np.sqrt(np.maximum(sig_dpi, 0.0))
        return apply_potential_to_rate_noise_envelope(
            per_row_thr,
            base_thr,
            n_rows,
            rate_rows=f_rows,
            induced_1sigma=induced_1sigma,
            weights=weights,
            z_values=z_values,
            z_est=z_est,
            leverage=leverage,
            pot_bg_scale=pot_bg_scale,
        )

    def estimate_with_bad_data_removal(
        self,
        *,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: Optional[bool] = None,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        prev_acc = self._bdr_iter_accum
        prev_mem = self._bdr_bucket_scale_memory
        prev_upd = self._bdr_update_scale_memory
        prev_pin_cache = self._bdr_shared_pin_solver_cache
        from secore.mkl_pardiso import pardiso_superset_reuse_enabled as _pardiso_superset_on

        use_shared_pin = _pardiso_superset_on()
        own_pin_cache: Optional[Dict[str, Any]] = {} if use_shared_pin else None
        acc = [0, 0]
        self._bdr_iter_accum = acc
        self._bdr_bucket_scale_memory = new_bdr_scale_memory("fluid")
        self._bdr_update_scale_memory = False
        self._bdr_shared_pin_solver_cache = own_pin_cache
        try:
            res_out, rem_out = self._estimate_with_bad_data_removal_impl(
                threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
            )
            if res_out is not None:
                res_out.total_iterations = max(int(res_out.iterations), int(acc[0]))
                res_out.bdr_rounds = max(1, int(acc[1]))
            return res_out, rem_out
        finally:
            if own_pin_cache is not None:
                _ps = own_pin_cache.get("solver")
                if _ps is not None and hasattr(_ps, "_reset_pardiso"):
                    try:
                        _ps._reset_pardiso()
                    except Exception:
                        pass
                own_pin_cache.clear()
            self._bdr_iter_accum = prev_acc
            self._bdr_bucket_scale_memory = prev_mem
            self._bdr_update_scale_memory = prev_upd
            self._bdr_shared_pin_solver_cache = prev_pin_cache

    def _estimate_with_bad_data_removal_impl(
        self,
        *,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: Optional[bool] = None,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        """先完整收敛再按标准化残差降序迭代剔除坏数据（受双上限与列覆盖可观测性保护）。"""
        if not self.prepared:
            self.prepare()
        obs = self.analyze_observability(add_pseudo=True)
        threshold_value = self.bad_threshold if threshold is None else float(threshold)
        prev_verbose = self.verbose
        if verbose is not None:
            self.verbose = bool(verbose)
        self._suppress_write_back_depth = int(getattr(self, "_suppress_write_back_depth", 0)) + 1
        # 事务性快照共享量测表的 valid/status_code 与容器引用，确保同实例二次运行或异常退出时不遗留跨次污染
        _saved_all_meas_obj_f = self.measurements
        _saved_act_meas_obj_f = self.active_measurements
        _saved_act_src_rows_f = (
            np.asarray(self._active_source_rows_fast, dtype=np.int64).copy()
            if self._active_source_rows_fast is not None
            else None
        )
        _f_rk_list_mutated = False
        _act_tbl_snap_f = getattr(self.active_measurements, "table", None)
        _all_tbl_snap_f = getattr(self.measurements, "table", None)
        _saved_act_valid_f = (
            np.asarray(_act_tbl_snap_f.valid, dtype=bool).copy()
            if (_act_tbl_snap_f is not None and getattr(_act_tbl_snap_f, "valid", None) is not None)
            else None
        )
        _saved_act_val_f = (
            np.asarray(_act_tbl_snap_f.value, dtype=np.float64).copy()
            if (_act_tbl_snap_f is not None and getattr(_act_tbl_snap_f, "value", None) is not None)
            else None
        )
        _had_act_st_f = bool(_act_tbl_snap_f is not None and getattr(_act_tbl_snap_f, "status_code", None) is not None)
        _saved_act_st_f = (
            np.asarray(_act_tbl_snap_f.status_code, dtype=np.int16).copy()
            if _had_act_st_f
            else None
        )
        _saved_all_valid_f = (
            np.asarray(_all_tbl_snap_f.valid, dtype=bool).copy()
            if (_all_tbl_snap_f is not None and getattr(_all_tbl_snap_f, "valid", None) is not None)
            else None
        )
        _had_all_st_f = bool(_all_tbl_snap_f is not None and getattr(_all_tbl_snap_f, "status_code", None) is not None)
        _saved_all_st_f = (
            np.asarray(_all_tbl_snap_f.status_code, dtype=np.int16).copy()
            if _had_all_st_f
            else None
        )
        _saved_meas_item_flags: Dict[int, Tuple[Any, bool, int]] = {}
        _saved_meas_item_vals: Dict[int, Tuple[Any, float]] = {}
        try:
            table = getattr(self.active_measurements, "table", None)
            n_meas = len(self.active_measurements)
            if table is not None and int(table.weight.size) == n_meas:
                t_valid_bdr = np.asarray(table.valid, dtype=bool)
                base_weight = np.where(t_valid_bdr, np.asarray(table.weight, dtype=np.float64), 0.0).copy()
            else:
                base_weight = np.asarray(
                    [float(item.weight) if bool(getattr(item, "valid", True)) else 0.0 for item in self.active_measurements],
                    dtype=np.float64,
                )
            max_raw_f = int(self._raw_input_max_idx)
            if table is not None and int(table.idx.size) == n_meas:
                is_protected = measurement_table_bad_data_protected_mask(table)
                st_f = measurement_table_status_code(table)
                idx_f = np.asarray(table.idx, dtype=np.int64)
                if st_f.size == n_meas and idx_f.size == n_meas:
                    is_protected = is_protected | ((st_f == MEAS_STATUS_PSEUDO) & (idx_f > max_raw_f))
            else:
                is_protected = np.asarray(
                    [
                        str(getattr(item, "meas_type", "")) in ("FLOW_BALANCE", "TS_BALANCE", "TR_BALANCE", "H_BALANCE", "PIPE_LAW", "REG_LAW")
                        or (int(getattr(item, "status", 0)) == MEAS_STATUS_PSEUDO and int(getattr(item, "idx", 0)) > max_raw_f)
                        for item in self.active_measurements
                    ],
                    dtype=bool,
                )
            n_real_valid = int(np.count_nonzero((base_weight > 0.0) & (~is_protected)))
            eff_max_remove = max_remove if max_remove is not None else self.params.max_remove
            eff_max_per_round = (
                max_remove_per_round
                if max_remove_per_round is not None
                else getattr(self.params, "max_remove_per_round", None)
            )
            _f_total_ratio = getattr(self.params, "max_remove_ratio", None)
            _f_round_ratio = getattr(self.params, "max_remove_per_round_ratio", None)
            total_cap, round_cap = resolve_bad_data_limits(
                n_real_valid,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                param_max_remove=self.params.max_remove,
                param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
                total_ratio=_f_total_ratio,
                per_round_ratio=_f_round_ratio,
            )
            ext_total_cap, ext_round_cap = resolve_adaptive_bad_data_caps(
                n_real_valid,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                param_max_remove=self.params.max_remove,
                param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
                total_ratio=_f_total_ratio,
                per_round_ratio=_f_round_ratio,
            )
            burst_total_cap, burst_round_cap = resolve_severe_bad_data_burst_caps(
                n_real_valid,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                param_max_remove=self.params.max_remove,
                param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
                total_ratio=_f_total_ratio,
                per_round_ratio=_f_round_ratio,
            )
            ext_norm_floor = max(6.0, 2.0 * float(threshold_value))

            cur_weight = base_weight.copy()
            active_mask = cur_weight > 0.0
            removed_items: List[BadDataItem] = []
            removed_row_thr_f: Dict[int, float] = {}
            removed_rows_set = set()
            blocked_rows_set = set()
            orig_status_by_row: Dict[int, int] = {}

            fluid_scale_profile = SEScaleProfile.for_problem(self.state_count, n_meas, multi_solve=(total_cap > 0))
            init_f_cap = (
                fluid_scale_profile.resolve_iter_cap(fluid_scale_profile.bdr_fluid_init_iter_cap, int(self.max_iter))
                if total_cap > 0
                else None
            )
            res = self.estimate(
                observability=obs,
                _weight_override=cur_weight,
                _max_iter_cap=init_f_cap,
                _skip_terminal_alm=(total_cap > 0),
                _allow_bdr_inexact_stop=(total_cap > 0),
            )
            init_was_capped = bool(getattr(res, "_iter_capped", False))
            need_basin_check = (not res.converged) and (not init_was_capped)
            if (not need_basin_check) and (not self.params.flat_start) and self.n_potential > 0 and np.all(np.isfinite(res.x)):
                state_lo_init, state_hi_init = self.state_bounds(readonly=True)
                pot_init = res.x[: self.n_potential]
                hi_pot_init = state_hi_init[: self.n_potential]
                finite_hi_m = np.isfinite(hi_pot_init) & (hi_pot_init > 0.0)
                hit_art_bound = bool(
                    (np.any(finite_hi_m) and np.any(pot_init[finite_hi_m] >= 0.85 * hi_pot_init[finite_hi_m]))
                    or np.any(pot_init <= 1.0e-8)
                )
                if hit_art_bound:
                    zi_init_rows = np.asarray(
                        self._get_compiled_meas_plan(self.active_measurements).get("zi_rows", ()),
                        dtype=np.int64,
                    )
                    zi_init_rows = zi_init_rows[(zi_init_rows >= 0) & (zi_init_rows < res.residual.size)]
                    if zi_init_rows.size > 0 and float(np.max(np.abs(res.residual[zi_init_rows]))) > 0.1:
                        need_basin_check = True
            if need_basin_check and not self.params.flat_start:
                snap_fi = self.snapshot_runtime_state()
                flat_init_res = self.estimate(
                    x0=self.initial_state(flat_start=True),
                    observability=obs,
                    _weight_override=cur_weight,
                    _hint_lm_damping=0.0,
                    _max_iter_cap=init_f_cap,
                    _skip_terminal_alm=(total_cap > 0),
                    _allow_bdr_inexact_stop=(total_cap > 0),
                )
                flat_init_ok = flat_init_res.converged or bool(getattr(flat_init_res, "_iter_capped", False))
                if (not res.converged and flat_init_ok) or (
                    (flat_init_ok or not res.converged)
                    and np.isfinite(flat_init_res.objective)
                    and (not np.isfinite(res.objective) or flat_init_res.objective < res.objective * 0.90)
                ):
                    res = flat_init_res
                    init_was_capped = bool(getattr(res, "_iter_capped", False))
                else:
                    self.restore_runtime_state(snap_fi)
            # 异构高权杠杆霸权去等权化 GNC Cauchy-IRLS 显影（对齐电侧 GNC 机制，覆盖大中小型流体管网）：
            # 当同物理量纲组内存在 >=10x 超高权霸主（如压力 w=100~1000 vs 10、流量 w=500 vs 5、温度/比焓 w=800 vs 8）
            # 压低自身残差并引发邻域普通权测点强冲突时，先在按组 4x 封顶的等权化权重上红降显影真凶，
            # 事务性优先剥离保满秩霸主粗差（严格要求原权重剩余目标显著下降），彻底阻断连坐误杀周围健康测点。
            if (
                total_cap > 0
                and int(self.max_iter) >= 6
                and res is not None
                and res.residual is not None
                and int(res.residual.size) == n_meas
                and table is not None
                and int(table.value.size) == n_meas
            ):
                _mt_gnc_f = getattr(table, "meas_type_code", None)
                _grp_gnc_f = (
                    build_fluid_physical_group_ids(_mt_gnc_f)
                    if (_mt_gnc_f is not None and int(np.asarray(_mt_gnc_f).size) == n_meas)
                    else None
                )
                _z_gnc_f = np.asarray(table.value, dtype=np.float64)

                def _est_w_gnc_f(x_s: np.ndarray, w_ov: np.ndarray, m_cap: int):
                    return self.estimate(
                        x0=x_s,
                        observability=obs,
                        _weight_override=w_ov,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=min(int(self.max_iter), int(m_cap)),
                        _skip_terminal_alm=True,
                        _allow_bdr_inexact_stop=False,
                    )

                def _viol_cnt_gnc_f(xv: np.ndarray) -> int:
                    if not np.all(np.isfinite(xv)):
                        return 10**9
                    cnt_v = 0
                    if self.n_potential > 0:
                        lo_h, hi_h = self.state_bounds(readonly=True)
                        pot_v = xv[: self.n_potential]
                        cnt_v += int(np.count_nonzero(pot_v <= np.maximum(lo_h[: self.n_potential], 0.0) + 1.0e-10))
                        fin_hi = np.isfinite(hi_h[: self.n_potential])
                        if np.any(fin_hi):
                            cnt_v += int(np.count_nonzero(pot_v[fin_hi] >= hi_h[: self.n_potential][fin_hi] - 1.0e-9))
                    return cnt_v

                def _healthy_gnc_f(xv: np.ndarray) -> bool:
                    return _viol_cnt_gnc_f(xv) == 0

                for _gnc_f_pass in range(4):
                    if len(removed_items) >= int(ext_total_cap):
                        break
                    _dof_gnc_f = max(1, int(np.count_nonzero(active_mask & (cur_weight > 0.0))) - int(self.state_count))
                    _gnc_out_f = run_general_hetero_dominance_gnc_screen(
                        res,
                        self.initial_state(flat_start=True),
                        base_weights=cur_weight,
                        protected_mask=is_protected | (~active_mask),
                        group_ids=_grp_gnc_f,
                        base_z=_z_gnc_f,
                        threshold=float(threshold_value),
                        dof=_dof_gnc_f,
                        objective_scale=1.0,
                        estimate_weighted_fn=_est_w_gnc_f,
                        snapshot_fn=self.snapshot_runtime_state,
                        restore_fn=self.restore_runtime_state,
                        is_state_healthy_fn=_healthy_gnc_f,
                        state_violation_count_fn=_viol_cnt_gnc_f,
                    )
                    if _gnc_out_f is None:
                        break
                    _x_dom_f, _r_dom_f, _z_dom_f, _gnc_rows_f, _gnc_scores_f = _gnc_out_f
                    _gnc_rows_f = [
                        int(rr)
                        for rr in _gnc_rows_f
                        if 0 <= int(rr) < n_meas
                        and bool(active_mask[int(rr)])
                        and (not bool(is_protected[int(rr)]))
                        and int(rr) not in removed_rows_set
                    ]
                    if not _gnc_rows_f:
                        break
                    _h_gf_csr = (
                        (res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr())
                        if (res.H is not None and issparse(res.H) and int(res.H.shape[0]) == n_meas)
                        else None
                    )
                    _cd_gf = compute_active_column_degrees(_h_gf_csr, active_mask, cur_weight) if _h_gf_csr is not None else None
                    # GNC 成团红降已显影整簇互掩蔽真凶：仅当调用方显式指定 max_remove_per_round 时受其限制；
                    # 默认自动模式下放开至多 6 条保满秩事务剥离，杜绝中小网 0.001*N=1 强行拆散互掩蔽簇引发回滚或漏检。
                    _gnc_round_lim_f = int(round_cap) if eff_max_per_round is not None else 6
                    _lim_gf = min(_gnc_round_lim_f, int(ext_total_cap) - len(removed_items), 6)
                    _safe_gf: List[int] = []
                    for _cand_gf in _gnc_rows_f[: max(_lim_gf * 3, 12)]:
                        if len(_safe_gf) >= _lim_gf:
                            break
                        _trial_gf = _safe_gf + [_cand_gf]
                        if _h_gf_csr is not None and _cd_gf is not None:
                            _ok_c_gf, _ = filter_batch_preserving_column_coverage(_h_gf_csr, _trial_gf, _cd_gf)
                            if len(_ok_c_gf) != len(_trial_gf):
                                continue
                            _ok_r_gf, _ = filter_batch_preserving_structural_rank(
                                _h_gf_csr,
                                active_mask,
                                cur_weight,
                                _trial_gf,
                                baseline_col_deg=_cd_gf,
                            )
                            if len(_ok_r_gf) != len(_trial_gf):
                                continue
                        _safe_gf.append(_cand_gf)
                    if not _safe_gf:
                        break
                    _try_batches_gf: List[List[int]] = [_safe_gf]
                    if len(_safe_gf) > 1:
                        for _s_gf in _safe_gf[:3]:
                            _try_batches_gf.append([_s_gf])
                    _gnc_f_adopted = False
                    for _tb_gf in _try_batches_gf:
                        _snap_gf = self.snapshot_runtime_state()
                        _w_gf_save = cur_weight[_tb_gf].copy()
                        _keep_gf = active_mask.copy()
                        _keep_gf[_tb_gf] = False
                        _ref_obj_gf = (
                            self._weighted_objective(cur_weight[_keep_gf], res.residual[_keep_gf])
                            if (res.residual is not None and res.residual.size == n_meas)
                            else float(res.objective)
                        )
                        cur_weight[_tb_gf] = 0.0
                        active_mask[_tb_gf] = False
                        try:
                            _tr_gf = self.estimate(
                                x0=_x_dom_f.copy(),
                                observability=obs,
                                _weight_override=cur_weight,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=min(int(self.max_iter), max(40, int(init_f_cap or 40))),
                                _skip_terminal_alm=(total_cap > 0),
                                _allow_bdr_inexact_stop=False,
                            )
                        except BaseException:
                            cur_weight[_tb_gf] = _w_gf_save
                            active_mask[_tb_gf] = True
                            self.restore_runtime_state(_snap_gf)
                            raise
                        _tr_obj_gf = (
                            self._weighted_objective(cur_weight[_keep_gf], _tr_gf.residual[_keep_gf])
                            if (_tr_gf is not None and _tr_gf.residual is not None and _tr_gf.residual.size == n_meas)
                            else float("inf")
                        )
                        _ok_gf = (
                            _tr_gf is not None
                            and _tr_gf.x is not None
                            and np.all(np.isfinite(_tr_gf.x))
                            and np.isfinite(_tr_obj_gf)
                            and (
                                (not np.isfinite(_ref_obj_gf))
                                or _tr_obj_gf < 0.88 * _ref_obj_gf
                                or ((not res.converged) and _tr_gf.converged and _tr_obj_gf <= _ref_obj_gf * 1.02 + 1.0e-6)
                            )
                        )
                        if _ok_gf:
                            _act_tbl_gf = getattr(self.active_measurements, "table", None)
                            _act_st_gf = measurement_table_status_code(_act_tbl_gf) if _act_tbl_gf is not None else None
                            _all_tbl_gf = getattr(self.measurements, "table", None)
                            _all_st_gf = measurement_table_status_code(_all_tbl_gf) if _all_tbl_gf is not None else None
                            _all_idx_gf = (
                                np.asarray(_all_tbl_gf.idx, dtype=np.int64)
                                if _all_tbl_gf is not None
                                else None
                            )
                            for _rr_gf in _tb_gf:
                                _m_gf = self.active_measurements[_rr_gf]
                                _orig_st_gf = (
                                    int(_act_st_gf[_rr_gf])
                                    if (_act_st_gf is not None and _rr_gf < int(_act_st_gf.size))
                                    else int(getattr(_m_gf, "status", MEAS_STATUS_NORMAL))
                                )
                                orig_status_by_row.setdefault(_rr_gf, _orig_st_gf)
                                if id(_m_gf) not in _saved_meas_item_flags:
                                    _saved_meas_item_flags[id(_m_gf)] = (
                                        _m_gf,
                                        bool(getattr(_m_gf, "valid", True)),
                                        int(getattr(_m_gf, "status", MEAS_STATUS_NORMAL)),
                                    )
                                _m_gf.valid = False
                                _m_gf.status = MEAS_STATUS_REMOVED
                                removed_rows_set.add(_rr_gf)
                                if _act_tbl_gf is not None and _rr_gf < int(_act_tbl_gf.idx.size):
                                    _act_tbl_gf.valid[_rr_gf] = False
                                    if _act_st_gf is not None:
                                        _act_st_gf[_rr_gf] = MEAS_STATUS_REMOVED
                                    if _all_idx_gf is not None:
                                        for _ap_gf in np.flatnonzero(_all_idx_gf == int(_act_tbl_gf.idx[_rr_gf])).tolist():
                                            _all_tbl_gf.valid[_ap_gf] = False
                                            if _all_st_gf is not None and _ap_gf < int(_all_st_gf.size):
                                                _all_st_gf[_ap_gf] = MEAS_STATUS_REMOVED
                                removed_items.append(
                                    BadDataItem(
                                        measurement=_m_gf,
                                        residual=float(_r_dom_f[_rr_gf]),
                                        normalized_residual=float(_gnc_scores_f.get(_rr_gf, 0.0)),
                                        estimated_value=float(_z_dom_f[_rr_gf]),
                                        measured_value=float(_z_gnc_f[_rr_gf]),
                                        row_pos=int(_rr_gf),
                                    )
                                )
                            res = _tr_gf
                            init_was_capped = bool(getattr(res, "_iter_capped", False))
                            _gnc_f_adopted = True
                            break
                        cur_weight[_tb_gf] = _w_gf_save
                        active_mask[_tb_gf] = True
                        self.restore_runtime_state(_snap_gf)
                    if not _gnc_f_adopted:
                        break
            need_huber_init = not res.converged and not init_was_capped
            # WLS 崩溃点为 0：是否需要稳健（Huber）初始化应由残差污染程度或局部真空塌陷判定，而非初值是否收敛——
            # 已收敛的 WLS 解同样可能被强粗差整体拖偏（或将局部节点压入 p->0+ 真空奇点），BDR 若从该点起步将连带误删正常量测
            san_init_x, has_init_vacuum = self.sanitize_vacuum_potential_state(res.x)
            if (not need_huber_init) and has_init_vacuum:
                need_huber_init = True
            if (not need_huber_init) and res.residual is not None:
                if detect_converged_residual_anomaly(
                    res.residual,
                    cur_weight,
                    is_protected,
                    max(float(threshold_value), 4.0),
                ):
                    need_huber_init = True
                else:
                    real_h_chk = (cur_weight > 0.0) & (~is_protected)
                    if np.any(real_h_chk):
                        wr_h_chk = np.sqrt(cur_weight[real_h_chk]) * np.abs(res.residual[real_h_chk])
                        if float(np.median(wr_h_chk)) > 8.0 or float(np.percentile(wr_h_chk, 85)) > 35.0:
                            need_huber_init = True
            if need_huber_init and total_cap > 0 and int(self.max_iter) >= 6:
                snap_hi = self.snapshot_runtime_state()
                hub_init_x = (
                    self.initial_state(flat_start=True)
                    if (not np.all(np.isfinite(res.x)))
                    else (san_init_x if has_init_vacuum else res.x)
                )
                hub_res = self.estimate(
                    x0=hub_init_x,
                    observability=obs,
                    _weight_override=cur_weight,
                    _hint_lm_damping=0.0,
                    _max_iter_cap=min(int(self.max_iter), 12),
                    _huber_irls_k=3.5,
                    _skip_terminal_alm=True,
                )
                if np.all(np.isfinite(hub_res.x)) and np.all(np.isfinite(hub_res.residual)):
                    # 在 Huber 稳健状态点按原始 cur_weight 重新评估真实目标并执行盆地劣化双证伪校验，
                    # 若原解物理健康且 Huber 预热落入显著更差盆地且未在中位/有界截断损失上证伪原解，则原子回滚保健康初态。
                    wls_init_f_obj = float(res.objective) if np.isfinite(res.objective) else np.inf
                    hub_wls_f_obj = self._weighted_objective(cur_weight, hub_res.residual)
                    _hub_f_disproved = False
                    _real_f_cmp = active_mask & (~is_protected) & (cur_weight > 0.0)
                    if (
                        np.any(_real_f_cmp)
                        and res.residual is not None
                        and int(res.residual.size) == n_meas
                        and np.all(np.isfinite(res.residual[_real_f_cmp]))
                    ):
                        _sw_f_cmp = np.sqrt(cur_weight[_real_f_cmp])
                        _u_cur_f = _sw_f_cmp * np.abs(res.residual[_real_f_cmp])
                        _u_hub_f = _sw_f_cmp * np.abs(hub_res.residual[_real_f_cmp])
                        _hub_f_disproved = bool(
                            float(np.median(_u_hub_f)) < 0.70 * max(float(np.median(_u_cur_f)), 1.0e-6)
                            and float(np.sum(np.minimum(_u_hub_f * _u_hub_f, 16.0)))
                            < 0.85 * max(float(np.sum(np.minimum(_u_cur_f * _u_cur_f, 16.0))), 1.0e-9)
                        )
                    _hub_f_degraded = bool(
                        (not has_init_vacuum)
                        and res.x is not None
                        and np.all(np.isfinite(res.x))
                        and np.isfinite(wls_init_f_obj)
                        and (not _hub_f_disproved)
                        and (
                            (bool(res.converged) and hub_wls_f_obj > max(1.5 * wls_init_f_obj + 10.0, wls_init_f_obj + 50.0))
                            or (hub_wls_f_obj > max(5.0 * wls_init_f_obj + 100.0, wls_init_f_obj + 500.0))
                        )
                    )
                    if _hub_f_degraded:
                        self.restore_runtime_state(snap_hi)
                    else:
                        hub_res.objective = hub_wls_f_obj
                        hub_res.gain = None
                        self._last_linear_factor = None
                        self._last_linear_factor_entry = None
                        self._last_estimate_aat_runtime = None
                        self._last_factor_snapshot = None
                        hub_res._from_huber_warmup = True
                        hub_res._wls_init_obj = wls_init_f_obj
                        res = hub_res
                else:
                    self.restore_runtime_state(snap_hi)
            if total_cap <= 0 or (not res.converged and not (obs.observable and np.isfinite(res.objective))):
                # 独立拷贝 measurement_table 并同步当前有效权重/valid，防止外部修改串写 active_measurements
                if getattr(res, "measurement_table", None) is not None and int(res.measurement_table.weight.size) == int(cur_weight.size):
                    res_tbl_early = copy.copy(res.measurement_table)
                    res_tbl_early.weight = cur_weight.copy()
                    res_tbl_early.valid = np.asarray(cur_weight > 0.0, dtype=bool)
                    res.measurement_table = res_tbl_early
                self.identify_bad_data(res, threshold=threshold_value, weight_override=cur_weight)
                if total_cap > 0:
                    self.bad_data = removed_items
                self.result = res
                if res.converged and res.x is not None and np.all(np.isfinite(res.x)):
                    self._write_back_state(res.x)
                return res, removed_items

            unconverged_streak = 0 if (res.converged or bool(getattr(res, "_iter_capped", False))) else 1
            unconverged_total_rounds = 0 if (res.converged or bool(getattr(res, "_iter_capped", False))) else 1
            # 缓存当前状态下的坏数据识别与列覆盖度，跳过临界行或回滚重试时免去重复矩阵求逆
            need_identify = True
            bad_list: List[BadDataItem] = []
            norm_res = np.empty(0, dtype=np.float64)
            col_degrees: Optional[np.ndarray] = None
            cur_struct_rank: Optional[int] = None
            row_to_item: Dict[int, BadDataItem] = {}
            structural_crit_rows_set: set = set()
            reanchored_crit_rows_set: set = set()
            self._fluid_reanchored_pseudo_ids: set = set()
            tried_reanchor_crit_rows_set: set = set()
            fluid_scale_mem_clear_tries = 0
            orig_z_fluid_init = (
                np.asarray(table.value, dtype=np.float64).copy()
                if (table is not None and int(table.value.size) == n_meas)
                else np.asarray([float(item.value) for item in self.active_measurements], dtype=np.float64)
            )
            consecutive_rejected_rounds = 0
            unlocked_full_solve = False
            fluid_round_idx = 0
            fluid_fast_screen_used = False
            fluid_need_final_full_verify = False
            inc_state_f: Dict[str, Any] = {"ctx": None}
            # 弹性大网 BDR 安全护栏（统一由 SEScaleProfile 驱动）
            auto_large_fluid_round_cap = (
                int(fluid_scale_profile.bdr_fluid_round_guard)
                if (max_remove is None and self.params.max_remove is None)
                else 0
            )

            def _try_reanchor_fluid_critical_outliers(
                usable_cands: Sequence[int],
                crit_rows: Optional[Sequence[int]] = None,
                norm_override: Optional[np.ndarray] = None,
                *,
                min_eff_ratio: float = 4.5,
            ) -> bool:
                """对不可硬删但经 1-hop 局部主导性认证（或边界 KKT 物理可行性证书）为源头强粗差的临界行执行保秩软重锚。"""
                nonlocal cur_weight, res, need_identify, unconverged_streak, unconverged_total_rounds, consecutive_rejected_rounds
                crit_list = sorted(structural_crit_rows_set) if crit_rows is None else [int(c) for c in crit_rows]
                norm_use = norm_res if norm_override is None else np.asarray(norm_override, dtype=np.float64)
                if not crit_list or res.H is None or norm_use.size != cur_weight.size:
                    return False
                re_pairs = select_dominant_critical_outliers_for_reanchor(
                    res.H,
                    crit_list,
                    usable_cands,
                    norm_use,
                    cur_weight,
                    threshold_value,
                    row_thresholds=self._last_fluid_per_row_thr,
                    protected_mask=is_protected,
                    already_reanchored=(reanchored_crit_rows_set | tried_reanchor_crit_rows_set),
                    min_eff_ratio=float(min_eff_ratio),
                    residual=res.residual,
                )
                if not re_pairs:
                    return False
                w_re = cur_weight.copy()
                for rc_i, nw_i in re_pairs:
                    w_re[rc_i] = nw_i
                re_cap = fluid_scale_profile.resolve_iter_cap(
                    fluid_scale_profile.bdr_reanchor_iter_cap,
                    int(self.max_iter),
                )
                snap_re_f = self.snapshot_runtime_state()
                re_res = self.estimate(
                    x0=res.x,
                    observability=obs,
                    _weight_override=w_re,
                    _hint_lm_damping=float(getattr(res, "_final_lm_damping", 0.0)),
                    _max_iter_cap=re_cap,
                    _skip_terminal_alm=True,
                    _allow_bdr_inexact_stop=True,
                )
                if (not re_res.converged and not bool(getattr(re_res, "_iter_capped", False))) and (
                    not np.isfinite(re_res.objective)
                    or (np.isfinite(res.objective) and re_res.objective >= res.objective)
                ):
                    snap_rf = self.snapshot_runtime_state()
                    re_flat = self.estimate(
                        x0=self.initial_state(flat_start=True),
                        observability=obs,
                        _weight_override=w_re,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=re_cap,
                        _skip_terminal_alm=True,
                        _allow_bdr_inexact_stop=True,
                    )
                    if re_flat.converged or (
                        np.isfinite(re_flat.objective)
                        and (not np.isfinite(re_res.objective) or re_flat.objective < re_res.objective)
                    ):
                        re_res = re_flat
                    else:
                        self.restore_runtime_state(snap_rf)
                prev_f_obj = float(res.objective) if np.isfinite(res.objective) else np.inf
                init_re_obj = prev_f_obj
                new_re_obj = float(re_res.objective) if np.isfinite(re_res.objective) else np.inf
                act_t_re = getattr(self.active_measurements, "table", None)
                if (
                    res.residual is not None
                    and re_res.residual is not None
                    and int(res.residual.size) == w_re.size
                    and int(re_res.residual.size) == w_re.size
                    and np.all(np.isfinite(res.residual))
                    and np.all(np.isfinite(re_res.residual))
                ):
                    if act_t_re is not None and int(act_t_re.meas_type_code.size) == w_re.size:
                        mt_re_a = np.asarray(act_t_re.meas_type_code, dtype=np.int16)
                        ext_re_m = (mt_re_a != MEAS_TYPE_PIPE_LAW) & (mt_re_a != MEAS_TYPE_REG_LAW)
                    else:
                        ext_re_m = np.ones(w_re.size, dtype=bool)
                    if np.any(ext_re_m):
                        r_prev_ext = np.asarray(res.residual, dtype=np.float64)[ext_re_m]
                        r_new_ext = np.asarray(re_res.residual, dtype=np.float64)[ext_re_m]
                        prev_f_obj = self._weighted_objective(cur_weight[ext_re_m], r_prev_ext)
                        init_re_obj = self._weighted_objective(w_re[ext_re_m], r_prev_ext)
                        new_re_obj = self._weighted_objective(w_re[ext_re_m], r_new_ext)
                re_obj_rejected = (
                    np.isfinite(prev_f_obj)
                    and (
                        new_re_obj >= max(0.80 * prev_f_obj, min(prev_f_obj - 1.0e-3, init_re_obj * 1.02 + 1.0e-6))
                    )
                )
                if (
                    not np.isfinite(re_res.objective)
                    or re_res.x is None
                    or not np.all(np.isfinite(re_res.x))
                    or re_obj_rejected
                ):
                    for rc_i, _ in re_pairs:
                        tried_reanchor_crit_rows_set.add(rc_i)
                    self.restore_runtime_state(snap_re_f)
                    return False
                if self.n_potential > 0:
                    pw_r = max(float(self.network.potential_power), 1e-12)
                    p_prev_r = np.maximum(res.x[: self.n_potential], 1e-12) ** (1.0 / pw_r)
                    p_new_r = np.maximum(re_res.x[: self.n_potential], 1e-12) ** (1.0 / pw_r)
                    med_prev_r = float(np.median(p_prev_r))
                    med_new_r = float(np.median(p_new_r))
                    if med_prev_r > 1e-3 and (med_new_r < 0.08 * med_prev_r or float(np.percentile(p_new_r, 90)) > 20.0 * max(float(np.percentile(p_prev_r, 90)), med_prev_r, 1.0)):
                        for rc_i, _ in re_pairs:
                            tried_reanchor_crit_rows_set.add(rc_i)
                        self.restore_runtime_state(snap_re_f)
                        return False
                for rc_i, _ in re_pairs:
                    reanchored_crit_rows_set.add(rc_i)
                    tried_reanchor_crit_rows_set.add(rc_i)
                cur_weight = w_re
                res = re_res
                if res.converged or bool(getattr(res, "_iter_capped", False)):
                    unconverged_streak = 0
                consecutive_rejected_rounds = 0
                inc_state_f["ctx"] = None
                need_identify = True
                return True
            def _try_feasibility_certificate() -> bool:
                """边界 KKT 物理可行性证书：贴硬边界状态上的临界强残差行交由保秩软重锚（不依赖已归零的归一化残差）。"""
                nonlocal res, need_identify
                if res is None or res.H is None or res.x is None or res.residual is None:
                    return False
                cm_pair = self._last_fluid_critical_mask
                crit_c = cm_pair[1] if (isinstance(cm_pair, tuple) and len(cm_pair) == 2 and cm_pair[0] == id(res)) else None
                lo_c, hi_c = self.state_bounds(readonly=True)
                lo_eff = np.asarray(lo_c, dtype=np.float64).copy()
                if self.n_potential > 0:
                    # 物理塌陷判据：势能低于其物理基准的 CERT_COLLAPSE_RATIO 倍（绝对压力趋零）即视为贴住正性硬边界
                    pot_sc_c = np.asarray(self.state_base_scales(), dtype=np.float64)[: self.n_potential]
                    lo_eff[: self.n_potential] = np.maximum(
                        lo_eff[: self.n_potential],
                        np.maximum(1.0e-12, float(self.CERT_COLLAPSE_RATIO) * pot_sc_c),
                    )
                rows_c, strength_c = bound_infeasibility_certificate_rows(
                    res.H,
                    res.residual,
                    cur_weight,
                    res.x,
                    lo_eff,
                    hi_c,
                    critical_mask=crit_c,
                    protected_mask=is_protected,
                )
                # 混合列式下本构等式 (PIPE_LAW) 将贴边界节点势能列的 KKT 乘子一对一传递至关联无源支路流量列 q_e：
                # 若节点势能贴住硬边界，同步追溯其邻接无源支路流量列上的唯一/临界非保护强残差行
                if self._mixed_active() and self.n_potential > 0 and self.n_passive_flow > 0:
                    xv_c = np.asarray(res.x, dtype=np.float64)
                    pot_x = xv_c[: self.n_potential]
                    tol_lo_p = 1.0e-12 + 1.0e-6 * np.maximum(np.abs(lo_eff[: self.n_potential]), 1.0)
                    tol_hi_p = 1.0e-12 + 1.0e-6 * np.maximum(np.abs(np.where(np.isfinite(hi_c[: self.n_potential]), hi_c[: self.n_potential], 0.0)), 1.0)
                    act_pot = (pot_x <= lo_eff[: self.n_potential] + tol_lo_p) | (
                        np.isfinite(hi_c[: self.n_potential]) & (pot_x >= hi_c[: self.n_potential] - tol_hi_p)
                    )
                    if np.any(act_pot):
                        pe = self.network.passive_edge_pos
                        inc_p = act_pot[self.network.edge_i[pe]] | act_pot[self.network.edge_j[pe]]
                        if np.any(inc_p):
                            H_csc_c = res.H if getattr(res.H, "format", None) == "csc" else res.H.tocsc()
                            usable_c = (~is_protected) & np.isfinite(cur_weight) & (cur_weight > 0.0) & np.isfinite(res.residual)
                            crit_arr_c = np.asarray(crit_c, dtype=bool) if (crit_c is not None and np.asarray(crit_c).size == cur_weight.size) else np.zeros(cur_weight.size, dtype=bool)
                            seen_c = set(rows_c)
                            for pidx_c in np.flatnonzero(inc_p).tolist():
                                q_col = int(self.base_passive_flow) + int(pidx_c)
                                if 0 <= q_col < int(H_csc_c.shape[1]):
                                    rr_q = H_csc_c.indices[H_csc_c.indptr[q_col] : H_csc_c.indptr[q_col + 1]]
                                    vv_q = H_csc_c.data[H_csc_c.indptr[q_col] : H_csc_c.indptr[q_col + 1]]
                                    sup_q = [int(rq) for rq, vq in zip(rr_q.tolist(), vv_q.tolist()) if usable_c[int(rq)] and vq != 0.0]
                                    sole_q = len(sup_q) == 1
                                    for rq in sup_q:
                                        if sole_q or bool(crit_arr_c[rq]):
                                            st_q = float(np.sqrt(cur_weight[rq]) * abs(res.residual[rq]))
                                            if st_q > float(threshold_value):
                                                strength_c[rq] = max(float(strength_c[rq]), st_q)
                                                if rq not in seen_c:
                                                    seen_c.add(rq)
                                                    rows_c.append(rq)
                rows_c = [rc for rc in rows_c if rc not in removed_rows_set and rc not in reanchored_crit_rows_set and rc not in tried_reanchor_crit_rows_set]
                if not rows_c:
                    return False
                # 对单度热网温度/蒸汽比焓/蒸汽温度活跃盒约束孤立撞墙粗差，执行与多能同构的物理邻域安全替值并降权保秩
                act_tbl_c = getattr(self.active_measurements, "table", None)
                net_c = self.network
                if (
                    act_tbl_c is not None
                    and getattr(act_tbl_c, "value", None) is not None
                    and getattr(act_tbl_c, "meas_type_code", None) is not None
                    and int(act_tbl_c.value.size) == int(cur_weight.size)
                    and (bool(getattr(net_c, "thermal", False)) or bool(getattr(net_c, "steam", False)))
                ):
                    H_c_csr = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                    mt_c_all = np.asarray(act_tbl_c.meas_type_code, dtype=np.int16)
                    ts_code_f = int(MEAS_TYPE_CODES.get("T_SUPPLY", -9999))
                    tr_code_f = int(MEAS_TYPE_CODES.get("T_RETURN", -9999))
                    t_exp_code_f = int(MEAS_TYPE_CODES.get("TEMPERATURE", -9999))
                    h_code_f = int(MEAS_TYPE_CODES.get("ENTHALPY", -9999))
                    replaced_z_c: Dict[int, float] = {}
                    replaced_w_c: Dict[int, float] = {}
                    replaced_p_c: Dict[int, bool] = {}
                    replaced_st_c: Dict[int, int] = {}
                    replaced_items_c: List[Tuple[int, BadDataItem]] = []
                    ei_c = np.asarray(net_c.edge_i, dtype=np.int64)
                    ej_c = np.asarray(net_c.edge_j, dtype=np.int64)
                    for rc in rows_c:
                        if float(strength_c[rc]) < max(10.0, 3.0 * float(threshold_value)):
                            continue
                        mt_rc = int(mt_c_all[rc])
                        row_cols_f = H_c_csr.indices[H_c_csr.indptr[rc] : H_c_csr.indptr[rc + 1]]
                        z_old_f = float(act_tbl_c.value[rc])
                        if bool(getattr(net_c, "thermal", False)) and mt_rc in (ts_code_f, tr_code_f, t_exp_code_f):
                            bt_f, bh_f = int(self.base_temperature), int(self.base_enthalpy)
                            t_hits = [int(c) for c in row_cols_f.tolist() if bt_f <= int(c) < bh_f]
                            if len(t_hits) != 1 or bh_f <= bt_f:
                                continue
                            t_col_f = t_hits[0]
                            t_loc_f = t_col_f - bt_f
                            ts_idx_f = np.asarray(net_c.supply_temperature_state_by_node, dtype=np.int64)
                            tr_idx_f = np.asarray(net_c.return_temperature_state_by_node, dtype=np.int64)
                            is_tr_f = mt_rc == tr_code_f
                            m_nodes_f = np.flatnonzero((tr_idx_f if is_tr_f else ts_idx_f) == t_loc_f)
                            if m_nodes_f.size == 0:
                                continue
                            np_f = int(m_nodes_f[0])
                            t_st_vec = np.asarray(res.x[bt_f:bh_f], dtype=np.float64)
                            t_layer_v = t_st_vec[tr_idx_f if is_tr_f else ts_idx_f]
                            nb_f = np.unique(np.concatenate((ej_c[ei_c == np_f], ei_c[ej_c == np_f])))
                            nb_f = nb_f[(nb_f != np_f) & (nb_f >= 0) & (nb_f < t_layer_v.size)]
                            nb_vals_f = t_layer_v[nb_f] if nb_f.size else t_layer_v
                            t_nb_med_f = float(np.median(nb_vals_f)) if nb_vals_f.size else 60.0
                            mad_f = max(1.4826 * float(np.median(np.abs(t_layer_v - float(np.median(t_layer_v))))), 1.0)
                            lo_t_f, hi_t_f = float(lo_eff[t_col_f]), float(hi_c[t_col_f])
                            if np.isfinite(lo_t_f) and np.isfinite(hi_t_f) and hi_t_f > lo_t_f:
                                mg_f = max(5.0, 0.08 * (hi_t_f - lo_t_f))
                                if (lo_t_f + mg_f) <= t_nb_med_f <= (hi_t_f - mg_f) and abs(z_old_f - t_nb_med_f) >= max(15.0, 6.0 * mad_f):
                                    t_anch_f = float(np.clip(t_nb_med_f, lo_t_f + 1.0e-3, hi_t_f - 1.0e-3))
                                    replaced_z_c[rc] = z_old_f
                                    replaced_w_c[rc] = float(cur_weight[rc])
                                    replaced_p_c[rc] = bool(is_protected[rc])
                                    if getattr(act_tbl_c, "status_code", None) is not None and rc < int(act_tbl_c.status_code.size):
                                        replaced_st_c[rc] = int(act_tbl_c.status_code[rc])
                                        act_tbl_c.status_code[rc] = MEAS_STATUS_PSEUDO
                                    act_tbl_c.value[rc] = t_anch_f
                                    cur_weight[rc] = min(float(cur_weight[rc]), 1.0e-4)
                                    is_protected[rc] = True
                                    m_f = self.active_measurements[rc]
                                    if id(m_f) not in _saved_meas_item_vals:
                                        _saved_meas_item_vals[id(m_f)] = (m_f, float(m_f.value))
                                    m_f.value = t_anch_f
                                    replaced_items_c.append(
                                        (
                                            rc,
                                            BadDataItem(
                                                measurement=m_f,
                                                residual=float(res.residual[rc]),
                                                normalized_residual=float(strength_c[rc]),
                                                estimated_value=float(res.z_est[rc]) if res.z_est is not None else float("nan"),
                                                measured_value=z_old_f,
                                                row_pos=int(rc),
                                            ),
                                        )
                                    )
                        elif bool(getattr(net_c, "steam", False)) and mt_rc in (h_code_f, t_exp_code_f):
                            bh_s, sc_s = int(self.base_enthalpy), int(self.state_count)
                            h_hits = [int(c) for c in row_cols_f.tolist() if bh_s <= int(c) < sc_s]
                            if len(h_hits) != 1 or sc_s <= bh_s:
                                continue
                            h_col_s = h_hits[0]
                            np_s = h_col_s - bh_s
                            h_nodes_s = np.asarray(res.x[bh_s:sc_s], dtype=np.float64)
                            if not (0 <= np_s < h_nodes_s.size):
                                continue
                            nb_s = np.unique(np.concatenate((ej_c[ei_c == np_s], ei_c[ej_c == np_s])))
                            nb_s = nb_s[(nb_s != np_s) & (nb_s >= 0) & (nb_s < h_nodes_s.size)]
                            nb_vals_s = h_nodes_s[nb_s] if nb_s.size else h_nodes_s
                            h_nb_med_s = float(np.median(nb_vals_s)) if nb_vals_s.size else 3000.0
                            mad_s = max(1.4826 * float(np.median(np.abs(h_nodes_s - float(np.median(h_nodes_s))))), 5.0)
                            lo_h_s, hi_h_s = float(lo_eff[h_col_s]), float(hi_c[h_col_s])
                            cp_s = max(float(net_c.medium.heat_capacity), 1.0e-12)
                            t_ref_s = float(net_c.medium.reference_temperature)
                            h_ref_s = float(net_c.medium.reference_enthalpy)
                            z_h_cmp_s = z_old_f if mt_rc == h_code_f else (h_ref_s + (z_old_f - t_ref_s) * cp_s)
                            if np.isfinite(lo_h_s) and np.isfinite(hi_h_s) and hi_h_s > lo_h_s:
                                mg_s = max(30.0, 0.05 * (hi_h_s - lo_h_s))
                                if (lo_h_s + mg_s) <= h_nb_med_s <= (hi_h_s - mg_s) and abs(z_h_cmp_s - h_nb_med_s) >= max(80.0, 6.0 * mad_s):
                                    h_anch_s = float(np.clip(h_nb_med_s, lo_h_s + 1.0e-2, hi_h_s - 1.0e-2))
                                    z_anch_s = h_anch_s if mt_rc == h_code_f else (t_ref_s + (h_anch_s - h_ref_s) / cp_s)
                                    replaced_z_c[rc] = z_old_f
                                    replaced_w_c[rc] = float(cur_weight[rc])
                                    replaced_p_c[rc] = bool(is_protected[rc])
                                    if getattr(act_tbl_c, "status_code", None) is not None and rc < int(act_tbl_c.status_code.size):
                                        replaced_st_c[rc] = int(act_tbl_c.status_code[rc])
                                        act_tbl_c.status_code[rc] = MEAS_STATUS_PSEUDO
                                    act_tbl_c.value[rc] = z_anch_s
                                    cur_weight[rc] = min(float(cur_weight[rc]), 1.0e-4)
                                    is_protected[rc] = True
                                    m_s = self.active_measurements[rc]
                                    if id(m_s) not in _saved_meas_item_vals:
                                        _saved_meas_item_vals[id(m_s)] = (m_s, float(m_s.value))
                                    m_s.value = z_anch_s
                                    replaced_items_c.append(
                                        (
                                            rc,
                                            BadDataItem(
                                                measurement=m_s,
                                                residual=float(res.residual[rc]),
                                                normalized_residual=float(strength_c[rc]),
                                                estimated_value=float(res.z_est[rc]) if res.z_est is not None else float("nan"),
                                                measured_value=z_old_f,
                                                row_pos=int(rc),
                                            ),
                                        )
                                    )
                    if replaced_z_c:
                        snap_cz = self.snapshot_runtime_state()
                        re_cap_cz = fluid_scale_profile.resolve_iter_cap(fluid_scale_profile.bdr_reanchor_iter_cap, int(self.max_iter))
                        prev_obj_cz = float(res.objective) if np.isfinite(res.objective) else np.inf
                        try:
                            res_cz = self.estimate(
                                x0=res.x,
                                observability=obs,
                                _weight_override=cur_weight,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=re_cap_cz,
                                _skip_terminal_alm=True,
                                _allow_bdr_inexact_stop=True,
                            )
                        except BaseException:
                            for rc_k, old_zv in replaced_z_c.items():
                                act_tbl_c.value[rc_k] = old_zv
                                self.active_measurements[rc_k].value = old_zv
                                cur_weight[rc_k] = replaced_w_c[rc_k]
                                is_protected[rc_k] = replaced_p_c[rc_k]
                                if rc_k in replaced_st_c and getattr(act_tbl_c, "status_code", None) is not None:
                                    act_tbl_c.status_code[rc_k] = replaced_st_c[rc_k]
                            self.restore_runtime_state(snap_cz)
                            raise
                        if (
                            res_cz is not None
                            and np.isfinite(res_cz.objective)
                            and res_cz.x is not None
                            and np.all(np.isfinite(res_cz.x))
                            and (not np.isfinite(prev_obj_cz) or float(res_cz.objective) < 0.85 * prev_obj_cz)
                        ):
                            for rc_k, it_cz in replaced_items_c:
                                reanchored_crit_rows_set.add(rc_k)
                                tried_reanchor_crit_rows_set.add(rc_k)
                                orig_status_by_row.setdefault(int(rc_k), int(replaced_st_c.get(rc_k, MEAS_STATUS_NORMAL)))
                                if act_tbl_c is not None and 0 <= int(rc_k) < int(act_tbl_c.idx.size):
                                    self._fluid_reanchored_pseudo_ids.add(int(act_tbl_c.idx[int(rc_k)]))
                                removed_items.append(it_cz)
                            res = res_cz
                            inc_state_f["ctx"] = None
                            need_identify = True
                            return True
                        for rc_k, old_zv in replaced_z_c.items():
                            act_tbl_c.value[rc_k] = old_zv
                            self.active_measurements[rc_k].value = old_zv
                            cur_weight[rc_k] = replaced_w_c[rc_k]
                            is_protected[rc_k] = replaced_p_c[rc_k]
                            if rc_k in replaced_st_c and getattr(act_tbl_c, "status_code", None) is not None:
                                act_tbl_c.status_code[rc_k] = replaced_st_c[rc_k]
                            tried_reanchor_crit_rows_set.add(rc_k)
                        self.restore_runtime_state(snap_cz)
                return _try_reanchor_fluid_critical_outliers(
                    [],
                    crit_rows=rows_c,
                    norm_override=strength_c,
                    min_eff_ratio=2.5,
                )

            last_f_removed_rows: Optional[List[int]] = None
            fluid_exact_exit_refinements = 0
            bdr_flat_rebaseline_tried = False
            # 缓存最近一次针对 (len(removed_items), id(res)) 执行过的无截断终端精算及其流体状态快照，
            # 避免 _try_fluid_exact_alm_before_exit 回滚或采纳后在终轮入口重复空跑一模一样的热启满迭代
            fluid_last_exact_exit_cache: Optional[Tuple[int, int, EstimateResult, Optional[Dict[str, Any]]]] = None

            def _try_fluid_exact_alm_before_exit() -> bool:
                """退出流体 BDR 主循环前，若当前解曾跳过终端 ALM 精确投影或受迭代步数截断，先精算复核再决定退出。"""
                nonlocal res, need_identify, fluid_fast_screen_used, fluid_need_final_full_verify, fluid_exact_exit_refinements, fluid_last_exact_exit_cache
                if fluid_exact_exit_refinements >= 3:
                    return False
                if (
                    fluid_last_exact_exit_cache is not None
                    and fluid_last_exact_exit_cache[0] == len(removed_items)
                    and fluid_last_exact_exit_cache[1] == id(res)
                ):
                    return False
                need_alm_proj = bool(getattr(res, "_alm_skipped", False))
                need_full_solve = bool(getattr(res, "_iter_capped", False)) or (not res.converged)
                if not (need_alm_proj or need_full_solve):
                    return False
                fluid_exact_exit_refinements += 1
                prev_r = None if res.residual is None else np.asarray(res.residual, dtype=np.float64).copy()
                real_m_prev = (cur_weight > 0.5) & (~is_protected)
                prev_med_wr = (
                    float(np.median(np.sqrt(cur_weight[real_m_prev]) * np.abs(prev_r[real_m_prev])))
                    if (prev_r is not None and prev_r.size == cur_weight.size and np.any(real_m_prev))
                    else np.nan
                )
                snap_ex = self.snapshot_runtime_state()
                ex_res = self.estimate(
                    x0=res.x,
                    observability=obs,
                    _weight_override=cur_weight,
                    _hint_lm_damping=0.0 if res.converged else float(getattr(res, "_final_lm_damping", 0.0)),
                    _max_iter_cap=None,
                    _skip_terminal_alm=False,
                    _allow_bdr_inexact_stop=False,
                )
                ex_bad = (
                    ex_res.x is None
                    or not np.all(np.isfinite(ex_res.x))
                    or not np.isfinite(ex_res.objective)
                    or (res.converged and (not ex_res.converged))
                    or (
                        (not res.converged)
                        and (not ex_res.converged)
                        and np.isfinite(res.objective)
                        and ex_res.objective > res.objective * 1.05 + 1e-6
                    )
                )
                if ex_bad:
                    snap_ex_after = self.snapshot_runtime_state()
                    fluid_last_exact_exit_cache = (len(removed_items), id(res), ex_res, snap_ex_after)
                    self.restore_runtime_state(snap_ex)
                    return False
                res = ex_res
                fluid_last_exact_exit_cache = (len(removed_items), id(res), res, None)
                cur_r = None if res.residual is None else np.asarray(res.residual, dtype=np.float64)
                if (
                    prev_r is not None
                    and cur_r is not None
                    and cur_r.size == cur_weight.size
                    and np.any(real_m_prev)
                    and np.isfinite(prev_med_wr)
                ):
                    cur_med_wr = float(np.median(np.sqrt(cur_weight[real_m_prev]) * np.abs(cur_r[real_m_prev])))
                    if cur_med_wr < 0.85 * prev_med_wr or (
                        len(removed_items) == 0 and not np.allclose(prev_r, cur_r, rtol=1e-4, atol=1e-6)
                    ):
                        mem_bdr = self._bdr_bucket_scale_memory
                        if isinstance(mem_bdr, dict):
                            mem_bdr.clear()
                inc_state_f["ctx"] = None
                fluid_fast_screen_used = False
                fluid_need_final_full_verify = True
                need_identify = True
                return True

            while len(removed_items) < burst_total_cap:
                fluid_round_idx += 1
                if need_identify:
                    self._bdr_update_scale_memory = bool(
                        res.converged
                        or (
                            not bool(getattr(res, "_from_huber_warmup", False))
                            and (bool(getattr(res, "_iter_capped", False)) or fluid_round_idx >= 2)
                        )
                    )
                    fast_hit_ok = False
                    # 大网中间收敛轮快速精准筛查（优先标幺删行增量杠杆传播，回落标幺免费下界+多右端精确回代）
                    prev_f_row_thr_s = self._last_fluid_per_row_thr
                    snap_f_cur = self._last_factor_snapshot
                    cached_f_fac = (
                        snap_f_cur.get_factor(res.H, require_unscaled_undamped=True)
                        if isinstance(snap_f_cur, SolveFactorSnapshot)
                        else None
                    )
                    if cached_f_fac is None:
                        cached_f_solver = extract_bound_factor(self._last_aat_solver_entry, res.H)
                        cached_f_fac = (
                            cached_f_solver.last_cholmod_factor if cached_f_solver is not None else None
                        ) or extract_bound_factor(self._last_linear_factor_entry, res.H)
                    if (
                        fluid_scale_profile.fast_init_screen_enabled
                        and fluid_round_idx >= 2
                        and not fluid_need_final_full_verify
                        and res.converged
                        and res.H is not None
                        and res.residual is not None
                        and cached_f_fac is not None
                        and prev_f_row_thr_s is not None
                        and int(prev_f_row_thr_s.size) == n_meas
                    ):
                        st_sc_f = getattr(res, "_state_base_scales", None)
                        if st_sc_f is None or np.asarray(st_sc_f).size != self.state_count:
                            st_sc_f = self.state_base_scales()
                        z_vals_fs = (
                            np.asarray(table.value, dtype=np.float64)
                            if (table is not None and int(table.value.size) == n_meas)
                            else np.asarray([m_it.value for m_it in self.active_measurements], dtype=np.float64)
                        )
                        prop_f_holder: List[Any] = []
                        cur_inc_f = inc_state_f["ctx"]
                        inc_dx_f = (
                            (res.x - cur_inc_f["x"])
                            if (
                                cur_inc_f is not None
                                and res.x is not None
                                and cur_inc_f.get("x") is not None
                                and res.x.size == cur_inc_f["x"].size
                            )
                            else None
                        )
                        fast_hit_ok, fluid_fast_screen_used, bad_list, norm_res_fs = run_fast_bdr_screen_stage(
                            H=res.H,
                            residual=res.residual,
                            weights=cur_weight,
                            is_protected=is_protected,
                            factor=cached_f_fac,
                            state_scales=st_sc_f,
                            threshold=float(threshold_value),
                            row_thresholds=prev_f_row_thr_s,
                            max_candidates=int(fluid_scale_profile.screen_primary_cap),
                            active_mask=active_mask,
                            prev_leverage=cur_inc_f["lev"] if cur_inc_f is not None else None,
                            prev_H=cur_inc_f["H"] if cur_inc_f is not None else None,
                            prev_weights=cur_inc_f["w"] if cur_inc_f is not None else None,
                            prev_factor=cur_inc_f["fac"] if cur_inc_f is not None else None,
                            prev_state_scales=cur_inc_f["scales"] if cur_inc_f is not None else None,
                            removed_local_rows=last_f_removed_rows,
                            state_delta_vec=inc_dx_f,
                            allow_fast_final_verify=False,
                            prop_lev_out=prop_f_holder,
                            make_bad_item_fn=lambda rp_int, rn_v: BadDataItem(
                                measurement=(
                                    measurement_from_table_row(table, rp_int)
                                    if (table is not None and rp_int < int(table.idx.size))
                                    else self.active_measurements[rp_int]
                                ),
                                residual=float(res.residual[rp_int]),
                                normalized_residual=rn_v,
                                estimated_value=float(res.z_est[rp_int]) if res.z_est is not None else float("nan"),
                                measured_value=float(z_vals_fs[rp_int]),
                                row_pos=rp_int,
                            ),
                        )
                        if fast_hit_ok and norm_res_fs is not None:
                            norm_res = norm_res_fs
                        if prop_f_holder and prop_f_holder[0] is not None:
                            inc_state_f["ctx"] = {
                                "lev": prop_f_holder[0],
                                "H": res.H,
                                "w": cur_weight.copy(),
                                "fac": cached_f_fac,
                                "scales": np.asarray(st_sc_f, dtype=np.float64).copy(),
                                "x": res.x.copy() if res.x is not None else None,
                            }
                        elif fast_hit_ok:
                            # 快筛命中但未产出传播杠杆时立即清空旧基准，杜绝跨轮失步
                            inc_state_f["ctx"] = None
                    if not fast_hit_ok:
                        bad_list, norm_res = self.identify_bad_data(
                            res,
                            threshold=threshold_value,
                            weight_override=cur_weight,
                        )
                        fl_lev_pair = self._last_fluid_leverage
                        sec_h_id_chk = self._last_bdr_secant_H
                        sec_h_hit_id = bool(
                            isinstance(sec_h_id_chk, tuple)
                            and len(sec_h_id_chk) == 2
                            and sec_h_id_chk[0] == id(res)
                        )
                        if (
                            (not sec_h_hit_id)
                            and isinstance(fl_lev_pair, tuple)
                            and len(fl_lev_pair) == 2
                            and fl_lev_pair[0] == id(res)
                            and fl_lev_pair[1] is not None
                            and res.H is not None
                            and cached_f_fac is not None
                        ):
                            st_sc_id = getattr(res, "_state_base_scales", None)
                            if st_sc_id is None or np.asarray(st_sc_id).size != self.state_count:
                                st_sc_id = self.state_base_scales()
                            inc_state_f["ctx"] = {
                                "lev": fl_lev_pair[1],
                                "H": res.H,
                                "w": cur_weight.copy(),
                                "fac": cached_f_fac,
                                "scales": np.asarray(st_sc_id, dtype=np.float64).copy(),
                                "x": res.x.copy() if res.x is not None else None,
                            }
                        else:
                            inc_state_f["ctx"] = None
                        fluid_fast_screen_used = False
                        fluid_need_final_full_verify = False
                    last_f_removed_rows = None
                    col_degrees = compute_active_column_degrees(res.H, active_mask, cur_weight)
                    cur_struct_rank = None
                    row_to_item = {int(it.row_pos): it for it in bad_list}
                    need_identify = False
                if not bad_list:
                    if fluid_fast_screen_used:
                        # 快速筛查收敛后执行一次完整全量 identify_bad_data 认证，确保零漏检
                        fluid_fast_screen_used = False
                        fluid_need_final_full_verify = True
                        need_identify = True
                        continue
                    if _try_feasibility_certificate():
                        continue
                    if _try_fluid_exact_alm_before_exit():
                        continue
                    # 污染尺度记忆死锁清盘复检（与多能侧对称）：防止前期风暴锁死小桶尺度记忆掩埋后期强坏数据
                    _cur_mem_f = self._bdr_bucket_scale_memory
                    if (
                        fluid_scale_mem_clear_tries < 2
                        and res.converged
                        and len(removed_items) > 0
                        and isinstance(_cur_mem_f, dict)
                        and len(_cur_mem_f) > 0
                        and np.isfinite(res.objective)
                    ):
                        _dof_f_clr = max(1, int(np.count_nonzero(cur_weight > 0.0)) - int(self.state_count))
                        _jdof_f_clr = float(res.objective) / float(_dof_f_clr)
                        if _jdof_f_clr > 2.0:
                            fluid_scale_mem_clear_tries += 1
                            _saved_mem_f = dict(_cur_mem_f)
                            _saved_upd_f = self._bdr_update_scale_memory
                            try:
                                self._bdr_bucket_scale_memory = {}
                                self._bdr_update_scale_memory = False
                                _chk_bl_f, _chk_nr_f = self.identify_bad_data(
                                    res, threshold=threshold_value, weight_override=cur_weight
                                )
                                _chk_rt_f = self._last_fluid_per_row_thr
                                _has_strong_f = False
                                for _ci_f in _chk_bl_f:
                                    _rp_f = int(_ci_f.row_pos)
                                    if (
                                        _rp_f not in removed_rows_set
                                        and _rp_f not in blocked_rows_set
                                        and not bool(is_protected[_rp_f])
                                    ):
                                        _rt_fv = (
                                            float(_chk_rt_f[_rp_f])
                                            if (_chk_rt_f is not None and _rp_f < _chk_rt_f.size and np.isfinite(_chk_rt_f[_rp_f]) and float(_chk_rt_f[_rp_f]) > 0.0)
                                            else float(threshold_value)
                                        )
                                        if float(_ci_f.normalized_residual) >= 1.25 * _rt_fv:
                                            _has_strong_f = True
                                            break
                                if _has_strong_f:
                                    bad_list = _chk_bl_f
                                    norm_res = _chk_nr_f
                                    row_to_item = {int(it.row_pos): it for it in bad_list}
                                    self._bdr_update_scale_memory = _saved_upd_f
                                    inc_state_f["ctx"] = None
                                    need_identify = False
                                else:
                                    self._bdr_bucket_scale_memory = _saved_mem_f
                                    self._bdr_update_scale_memory = _saved_upd_f
                            except Exception:
                                self._bdr_bucket_scale_memory = _saved_mem_f
                                self._bdr_update_scale_memory = _saved_upd_f
                            if not bad_list:
                                break
                        else:
                            break
                    else:
                        break
                if not bad_list:
                    break
                extreme_only = len(removed_items) >= total_cap
                severe_burst_only_f = len(removed_items) >= ext_total_cap
                cur_fluid_ext_floor = (
                    compute_robust_outlier_norm_floor(
                        res.residual,
                        cur_weight,
                        float(threshold_value),
                        protected_mask=is_protected,
                        n_state=self.state_count,
                    )
                    if extreme_only
                    else ext_norm_floor
                )
                if severe_burst_only_f:
                    cur_fluid_ext_floor = max(cur_fluid_ext_floor, 10.0, 2.5 * float(threshold_value))
                elif extreme_only and res.residual is not None:
                    _r_f_fl = np.asarray(res.residual, dtype=np.float64).ravel()
                    if _r_f_fl.size == cur_weight.size:
                        _m_f_fl = (
                            active_mask
                            & (~is_protected)
                            & np.isfinite(_r_f_fl)
                            & np.isfinite(cur_weight)
                            & (cur_weight > 1e-3)
                            & (cur_weight <= 1.0e6)
                        )
                        if np.any(_m_f_fl):
                            _u_f_fl = np.sqrt(cur_weight[_m_f_fl]) * np.abs(_r_f_fl[_m_f_fl])
                            _dof_f_fl = max(
                                1, int(np.count_nonzero(active_mask & (cur_weight > 0.0))) - int(self.state_count)
                            )
                            _chi2_f_fl = float(np.dot(_u_f_fl, _u_f_fl))
                            if _chi2_f_fl / float(_dof_f_fl) > 2.5 and float(np.median(_u_f_fl)) < 0.15:
                                cur_fluid_ext_floor = min(
                                    cur_fluid_ext_floor, max(3.5, 1.25 * float(threshold_value))
                                )
                f_row_thr_pre = self._last_fluid_per_row_thr
                f_grp_pre = self._last_fluid_group_ids
                cand_rows = []
                for it in bad_list:
                    r_p = int(it.row_pos)
                    if r_p in removed_rows_set or r_p in blocked_rows_set or bool(is_protected[r_p]):
                        continue
                    raw_f_norm = float(it.normalized_residual)
                    rt_f_raw = (
                        float(f_row_thr_pre[r_p])
                        if (f_row_thr_pre is not None and 0 <= r_p < f_row_thr_pre.size)
                        else float(threshold_value)
                    )
                    rt_f = rt_f_raw if (np.isfinite(rt_f_raw) and rt_f_raw > 0.0) else float(threshold_value)
                    # 标定空间双向一致性：无论行权重过标定（rt_f > τ）还是欠标定（rt_f < τ），均按 τ / rt_f 折算至标准残差空间
                    eff_f_norm = raw_f_norm * (float(threshold_value) / max(rt_f, 1.0e-12))
                    floor_f_use = (
                        min(cur_fluid_ext_floor, ext_norm_floor)
                        if abs(rt_f - float(threshold_value)) > 1.0e-9 * max(float(threshold_value), 1.0)
                        else cur_fluid_ext_floor
                    )
                    if extreme_only and eff_f_norm < floor_f_use:
                        is_f_pot_hit = (
                            (not severe_burst_only_f)
                            and f_grp_pre is not None
                            and 0 <= r_p < f_grp_pre.size
                            and int(f_grp_pre[r_p]) in (3, 4, 6)
                            and (raw_f_norm / max(rt_f, 1.0e-12)) >= 1.15
                        )
                        if not is_f_pot_hit:
                            continue
                    cand_rows.append(r_p)
                if not cand_rows:
                    if _try_feasibility_certificate():
                        continue
                    if (structural_crit_rows_set - reanchored_crit_rows_set) and _try_reanchor_fluid_critical_outliers([]):
                        continue
                    if _try_fluid_exact_alm_before_exit():
                        continue
                    break
                cand_norms = [float(norm_res[r]) for r in cand_rows]
                if len(cand_rows) >= 2 and res.H is not None and self.state_count > 0:
                    sec_h_pair = self._last_bdr_secant_H
                    sec_h_hit = bool(
                        isinstance(sec_h_pair, tuple)
                        and len(sec_h_pair) == 2
                        and sec_h_pair[0] == id(res)
                    )
                    H_for_dec_f = sec_h_pair[1] if sec_h_hit else res.H
                    if sec_h_hit:
                        # 割线地板修饰了雅可比，严禁复用绑定于旧 res.H 的求解因子，仅允许使用同口径均衡因子
                        f_lin_c = None
                    else:
                        f_solver_c = extract_bound_factor(self._last_aat_solver_entry, res.H)
                        f_fac_c = f_solver_c.last_cholmod_factor if f_solver_c is not None else None
                        f_lin_c = extract_bound_factor(self._last_linear_factor_entry, res.H)
                        if f_lin_c is None:
                            f_lin_c = f_fac_c
                    if f_lin_c is None:
                        eq_pair_f = self._last_bdr_equil_factor
                        if isinstance(eq_pair_f, tuple) and len(eq_pair_f) == 2 and eq_pair_f[0] == id(res):
                            f_lin_c = eq_pair_f[1]
                    if f_lin_c is not None:
                        f_scales = getattr(res, "_state_base_scales", None)
                        if f_scales is None or np.asarray(f_scales).size != int(res.H.shape[1]):
                            f_scales = self.state_base_scales()
                        dec_r_f, dec_n_f = decorrelate_bad_data_candidates_one_step(
                            H_for_dec_f,
                            res.residual,
                            cur_weight,
                            cand_rows,
                            cand_norms,
                            f_lin_c,
                            threshold_value,
                            is_pseudo=is_protected,
                            state_scales=np.asarray(f_scales, dtype=np.float64),
                            row_thresholds=self._last_fluid_per_row_thr,
                            preserve_exact_unmasked=True,
                        )
                        if dec_r_f.size > 0:
                            cand_rows = [int(r) for r in dec_r_f.tolist()]
                            cand_norms = [float(v) for v in dec_n_f.tolist()]
                # 前置剥离单度支撑临界行：防止不可删巨型粗差长期霸占队首扭曲批次分位门限，并对确认的源头临界强粗差先行保秩软重锚
                if res.H is not None and col_degrees is not None and cand_rows:
                    usable_f_p, single_deg_f_p = partition_single_degree_critical_rows(
                        res.H,
                        cand_rows,
                        col_degrees,
                    )
                    if single_deg_f_p:
                        for sp_i in single_deg_f_p:
                            r_sd = int(cand_rows[sp_i])
                            blocked_rows_set.add(r_sd)
                            structural_crit_rows_set.add(r_sd)
                        cand_rows = [cand_rows[up_i] for up_i in usable_f_p]
                        cand_norms = [cand_norms[up_i] for up_i in usable_f_p]
                if not cand_rows:
                    if _try_feasibility_certificate():
                        continue
                    if (structural_crit_rows_set - reanchored_crit_rows_set) and _try_reanchor_fluid_critical_outliers([]):
                        continue
                    break
                f_row_thr_cur = self._last_fluid_per_row_thr
                if f_row_thr_cur is not None and f_row_thr_cur.size == norm_res.size:
                    cand_f_ratios = [
                        float(cn)
                        / max(
                            float(f_row_thr_cur[r])
                            if (np.isfinite(f_row_thr_cur[r]) and float(f_row_thr_cur[r]) > 0.0)
                            else float(threshold_value),
                            1.0e-12,
                        )
                        for r, cn in zip(cand_rows, cand_norms)
                    ]
                else:
                    cand_f_ratios = [float(cn) / max(float(threshold_value), 1.0e-12) for cn in cand_norms]
                if auto_large_fluid_round_cap > 0 and (res.converged or bool(getattr(res, "_iter_capped", False))):
                    max_f_ratio = max(cand_f_ratios) if cand_f_ratios else 0.0
                    if fluid_round_idx > auto_large_fluid_round_cap or (fluid_round_idx > 16 and max_f_ratio < 1.85):
                        if len(reanchored_crit_rows_set) < 6 and _try_feasibility_certificate():
                            continue
                        break
                if (not res.converged) and fluid_round_idx >= 12:
                    strong_f_idx = [k for k, rq in enumerate(cand_f_ratios) if rq >= 1.35]
                    if not strong_f_idx:
                        break
                    cand_rows = [cand_rows[k] for k in strong_f_idx]
                    cand_norms = [cand_norms[k] for k in strong_f_idx]
                    cand_f_ratios = [cand_f_ratios[k] for k in strong_f_idx]
                _n_strong_f = sum(
                    1 for rq in cand_f_ratios if rq >= max(1.8, ext_norm_floor / max(float(threshold_value), 1.0))
                )
                auto_burst_f = (
                    (max_remove is None and self.params.max_remove is None)
                    and n_real_valid >= 300
                    and burst_round_cap > round_cap
                    and _n_strong_f > round_cap
                )
                # 严格区分总配额与每轮安全独立批删：总配额 eff_total 绝对服从显式 max_remove；
                # 仅在非微型管网（n_real_valid >= 80）且 max_remove_per_round 未显式限死、多条强粗差风暴并存时，
                # 允许在 >=2-Hop 拓扑隔离+满秩护栏下启用安全批删（上限 4 < 8，严禁触发 1-Hop 松弛引发热网级联误删）。
                auto_round_burst_f = (
                    (eff_max_per_round is None)
                    and (not auto_burst_f)
                    and n_real_valid >= 80
                    and _n_strong_f >= max(int(round_cap) + 1, 3)
                )
                eff_total = (
                    burst_total_cap
                    if (severe_burst_only_f or auto_burst_f)
                    else (ext_total_cap if extreme_only else total_cap)
                )
                eff_round = (
                    burst_round_cap
                    if auto_burst_f
                    else (
                        max(int(round_cap), 4)
                        if auto_round_burst_f
                        else (ext_round_cap if extreme_only else round_cap)
                    )
                )
                if auto_burst_f and len(cand_rows) >= 64:
                    eff_round = max(eff_round, min(256, len(cand_rows) // 3))
                remaining = eff_total - len(removed_items)
                batch_limit = min(eff_round, remaining)
                # 强相关邻居已由一步条件后验去相关先行豁免：中大规模突发强峰期允许 1~2 跳高效并行清扫；
                # 对水-热单向下三角耦合管网，优先遵循水力因果序并剥离沿流向级联淹没的下游温度/比焓假阳性
                f_grp_cur = self._last_fluid_group_ids
                # 流体势→流物理因果优先级护栏（单域与多能侧严格对称）：优先清除源头强压力粗差，本轮暂缓受压差放大的管道流量
                if f_grp_cur is not None and f_grp_cur.size == norm_res.size and len(cand_rows) >= 2:
                    _max_p_w_f = 0.0
                    for _k_pf, _r_pf in enumerate(cand_rows):
                        if int(f_grp_cur[_r_pf]) == 1 and cand_f_ratios[_k_pf] >= 2.5:
                            _max_p_w_f = max(_max_p_w_f, float(cur_weight[_r_pf]))
                    if _max_p_w_f > 0.0:
                        _defer_qf = set()
                        for _k_pf, _r_pf in enumerate(cand_rows):
                            if int(f_grp_cur[_r_pf]) == 2:
                                _w_qf = float(cur_weight[_r_pf])
                                _z_qf = abs(float(orig_z_fluid_init[_r_pf]))
                                _ze_qf = (
                                    abs(float(res.z_est[_r_pf]))
                                    if (res.z_est is not None and _r_pf < res.z_est.size)
                                    else _z_qf
                                )
                                if _max_p_w_f >= 5.0 * max(_w_qf, 1e-12) or _ze_qf > 5.0 * max(_z_qf, 0.05):
                                    _defer_qf.add(_k_pf)
                        if _defer_qf and len(_defer_qf) < len(cand_rows):
                            _kept_qf = [_k for _k in range(len(cand_rows)) if _k not in _defer_qf]
                            cand_rows = [cand_rows[_k] for _k in _kept_qf]
                            cand_norms = [cand_norms[_k] for _k in _kept_qf]
                            cand_f_ratios = [cand_f_ratios[_k] for _k in _kept_qf]
                if (
                    (self.network.steam or self.network.thermal)
                    and f_grp_cur is not None
                    and f_grp_cur.size == norm_res.size
                    and len(cand_rows) >= 2
                ):
                    if (not res.converged) and fluid_round_idx <= 8:
                        # 水力未收敛定型前，若压力/流量/热功率通道仍存在显著强粗差，本轮优先清扫水力源头，暂缓被动对流状态量测
                        non_adv_idx = [
                            k
                            for k, r_k in enumerate(cand_rows)
                            if int(f_grp_cur[r_k]) not in (3, 4, 6) and cand_f_ratios[k] >= 1.5
                        ]
                        if non_adv_idx and max(cand_f_ratios[k] for k in non_adv_idx) >= 2.0:
                            cand_rows = [cand_rows[k] for k in non_adv_idx]
                            cand_norms = [cand_norms[k] for k in non_adv_idx]
                            cand_f_ratios = [cand_f_ratios[k] for k in non_adv_idx]
                    if len(cand_rows) >= 2 and res.H is not None:
                        H_adv_csr = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                        kept_adv = self._filter_advective_downstream_swamping(
                            H_adv_csr,
                            cand_rows,
                            cand_f_ratios,
                            res.residual,
                            res.x,
                        )
                        if 0 < len(kept_adv) < len(cand_rows):
                            cand_rows = [cand_rows[k] for k in kept_adv]
                            cand_norms = [cand_norms[k] for k in kept_adv]
                            cand_f_ratios = [cand_f_ratios[k] for k in kept_adv]
                has_adv_cand_f = bool(
                    (self.network.steam or self.network.thermal)
                    and f_grp_cur is not None
                    and f_grp_cur.size == norm_res.size
                    and any(int(f_grp_cur[r_k]) in (3, 4, 6) for r_k in cand_rows)
                )
                use_fast_hops_f = n_real_valid >= 300 and (
                    auto_burst_f or (max_remove is None and self.params.max_remove is None)
                )
                eff_min_hops_f = (
                    1
                    if ((not has_adv_cand_f) and use_fast_hops_f and len(cand_rows) >= 24 and cand_f_ratios[0] >= 2.2)
                    else (
                        2
                        if ((not has_adv_cand_f) and use_fast_hops_f and len(cand_rows) >= 6 and cand_f_ratios[0] >= 1.2)
                        else 3
                    )
                )
                selected_pos = select_independent_bad_data_batch(
                    res.H,
                    cand_rows,
                    cand_norms,
                    threshold_value,
                    min_batch_norm=float(threshold_value),
                    max_batch=batch_limit,
                    min_hops=eff_min_hops_f,
                    allow_quantile_gate=bool(res.converged),
                    row_thresholds=f_row_thr_cur,
                    group_ids=f_grp_cur,
                )
                selected = [cand_rows[k] for k in selected_pos] if selected_pos else [cand_rows[0]]

                # 严格保护状态列覆盖可观测性：不得把任意状态变量的全部支撑量测删空
                safe_local, skipped_cov_f = filter_batch_preserving_column_coverage(res.H, selected, col_degrees)
                for sk_i in skipped_cov_f:
                    structural_crit_rows_set.add(int(selected[sk_i]))
                safe_rows = [selected[k] for k in safe_local]
                if not safe_rows:
                    probe_cands = cand_rows[: min(len(cand_rows), 20)]
                    probe_local, probe_sk_f = filter_batch_preserving_column_coverage(res.H, probe_cands, col_degrees)
                    for psk_i in probe_sk_f:
                        r_psk = int(probe_cands[psk_i])
                        blocked_rows_set.add(r_psk)
                        structural_crit_rows_set.add(r_psk)
                    if probe_local:
                        safe_rows = [probe_cands[probe_local[0]]]
                if not safe_rows:
                    if _try_reanchor_fluid_critical_outliers([]):
                        continue
                    break

                # 横截拟阵基保持批量满秩前置筛选：按需惰性计算基线结构秩，免去无冲突大网轮次的重复全图匹配
                trial_rows = list(safe_rows)
                if res.H is not None and trial_rows:
                    if cur_struct_rank is None:
                        act_r_base = np.flatnonzero(active_mask & (cur_weight > 0.0))
                        H_b_csr = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                        cur_struct_rank = int(sparse_structural_rank(H_b_csr[act_r_base])) if act_r_base.size else 0
                    rank_safe_f, perm_crit_f = filter_batch_preserving_structural_rank(
                        res.H,
                        active_mask,
                        cur_weight,
                        trial_rows,
                        baseline_rank=cur_struct_rank,
                        baseline_col_deg=col_degrees,
                    )
                    for pc_f in perm_crit_f:
                        r_pcf = int(trial_rows[pc_f])
                        blocked_rows_set.add(r_pcf)
                        structural_crit_rows_set.add(r_pcf)
                    trial_rows = [trial_rows[ps_f] for ps_f in rank_safe_f]
                    if not trial_rows:
                        if _try_reanchor_fluid_critical_outliers([]):
                            continue
                        consecutive_rejected_rounds += 1
                        if consecutive_rejected_rounds >= 2:
                            break
                        continue

                # 带回滚与有界二分隔离的重估：区分纯 WLS 已收敛态与 Huber/限步清扫态，杜绝跨参考系单点极值误判与 7 级折半空转
                pw = max(float(self.network.potential_power), 1e-12)
                ref_is_clean_wls = (
                    bool(res.converged)
                    and not bool(getattr(res, "_from_huber_warmup", False))
                    and not bool(getattr(res, "_iter_capped", False))
                )
                if self.n_potential > 0:
                    prev_pot = np.maximum(res.x[: self.n_potential], 1e-12)
                    prev_p = prev_pot ** (1.0 / pw)
                    prev_min_p = float(np.min(prev_p))
                    prev_max_p = float(np.max(prev_p))
                    prev_med_p = float(np.median(prev_p))
                    prev_p10 = float(np.percentile(prev_p, 10))
                    prev_p90 = float(np.percentile(prev_p, 90))
                else:
                    prev_min_p = 1.0
                    prev_max_p = 1.0
                    prev_med_p = 1.0
                    prev_p10 = 1.0
                    prev_p90 = 1.0

                orig_trial_rows = list(trial_rows)
                candidate_batches: List[List[int]] = [orig_trial_rows]
                if len(orig_trial_rows) >= 4:
                    mid_f = len(orig_trial_rows) // 2
                    candidate_batches.append(orig_trial_rows[:mid_f])
                    candidate_batches.append(orig_trial_rows[mid_f:])
                if len(orig_trial_rows) >= 2:
                    candidate_batches.append([orig_trial_rows[0]])

                accepted_trial = False
                snap_batch_f = self.snapshot_runtime_state()
                for batch_idx, cur_batch_rows in enumerate(candidate_batches):
                    if batch_idx > 0:
                        self.restore_runtime_state(snap_batch_f)
                    trial_rows = cur_batch_rows
                    t_weight = cur_weight.copy()
                    t_weight[trial_rows] = 0.0
                    warm_f_x0, warm_f_san = self.sanitize_vacuum_potential_state(res.x)
                    # 受控尾段 Woodbury 一步热启动：收敛态小批量精删时先在标幺空间做 1 步精确 Woodbury 预测，仅目标严格改善且盒内时采纳
                    if (
                        res.converged
                        and not warm_f_san
                        and len(trial_rows) <= min(12, int(fluid_scale_profile.woodbury_max_rank))
                        and res.H is not None
                        and res.residual is not None
                    ):
                        wb_f_solver_ref = extract_bound_factor(self._last_aat_solver_entry, res.H)
                        wb_f_fac = (
                            wb_f_solver_ref.last_cholmod_factor if wb_f_solver_ref is not None else None
                        ) or extract_bound_factor(self._last_linear_factor_entry, res.H)
                        if wb_f_fac is not None:
                            wb_sc_f = getattr(res, "_state_base_scales", None)
                            if wb_sc_f is None or np.asarray(wb_sc_f).size != self.state_count:
                                wb_sc_f = self.state_base_scales()
                            lo_wb_f, hi_wb_f = self.state_bounds(readonly=True)
                            z_meas_wb = (
                                np.asarray(table.value, dtype=np.float64)
                                if (table is not None and int(table.value.size) == n_meas)
                                else np.asarray([m_it.value for m_it in self.active_measurements], dtype=np.float64)
                            )
                            def _wb_apply_f(xc: np.ndarray) -> Optional[np.ndarray]:
                                xc_t = self._apply_state_ties(xc)
                                return xc_t if (np.all(xc_t >= lo_wb_f) and np.all(xc_t <= hi_wb_f)) else None
                            def _wb_obj_f(xc: np.ndarray) -> float:
                                r_wb = z_meas_wb - self.evaluate(xc)
                                return self._weighted_objective(t_weight, r_wb)
                            cand_wb_f = try_scaled_woodbury_tail_warm_start(
                                wb_f_fac,
                                res.H,
                                res.residual,
                                cur_weight,
                                trial_rows,
                                wb_sc_f,
                                warm_f_x0,
                                _wb_apply_f,
                                _wb_obj_f,
                            )
                            if cand_wb_f is not None:
                                warm_f_x0 = cand_wb_f
                    hint_damp = 0.0 if warm_f_san else float(getattr(res, "_final_lm_damping", 0.0))
                    rem_f_cands = len(cand_rows) - len(trial_rows)
                    mid_batch_cap = (
                        fluid_scale_profile.resolve_iter_cap(fluid_scale_profile.bdr_mid_batch_iter_cap, int(self.max_iter))
                        if (
                            (fluid_round_idx <= 8 and fluid_scale_profile.bdr_skip_mid_alm and rem_f_cands >= 32)
                            or (
                                fluid_round_idx <= 24
                                and rem_f_cands >= 6
                                and cand_norms[0] >= max(6.0, 1.5 * float(threshold_value))
                            )
                        )
                        else fluid_scale_profile.resolve_iter_cap(fluid_scale_profile.bdr_rescue_iter_cap, int(self.max_iter))
                    )
                    trial_res = self.estimate(
                        x0=warm_f_x0,
                        observability=obs,
                        _weight_override=t_weight,
                        _hint_lm_damping=hint_damp,
                        _max_iter_cap=mid_batch_cap,
                        _skip_terminal_alm=True,
                        _allow_bdr_inexact_stop=True,
                    )
                    def _check_trial_pressure_abnormal(cand_res: EstimateResult) -> bool:
                        if self.n_potential > 0 and cand_res.x is not None and cand_res.x.size >= self.n_potential:
                            t_pot = np.maximum(cand_res.x[: self.n_potential], 1e-12)
                            t_p = t_pot ** (1.0 / pw)
                            t_min_p = float(np.min(t_p))
                            t_max_p = float(np.max(t_p))
                            t_med_p = float(np.median(t_p))
                            t_p10 = float(np.percentile(t_p, 10))
                            t_p90 = float(np.percentile(t_p, 90))
                        else:
                            t_min_p = t_max_p = t_med_p = t_p10 = t_p90 = 1.0
                        b_col = (
                            prev_med_p > 1e-3
                            and (
                                t_med_p < 0.08 * prev_med_p
                                or (prev_p10 > 1e-3 and t_p10 < 0.05 * prev_p10)
                                or t_p90 > 20.0 * max(prev_p90, prev_med_p, 1.0)
                            )
                        )
                        if not bool(getattr(res, "_from_huber_warmup", False)):
                            l_col = (
                                prev_min_p > 1e-3
                                and (
                                    t_min_p < min(0.15 * prev_min_p, 0.08 * max(prev_med_p, 1e-3))
                                    or (ref_is_clean_wls and prev_p10 > 1e-3 and t_p10 < 0.20 * prev_p10)
                                )
                            )
                            return bool(
                                b_col
                                or l_col
                                or (prev_max_p > 1e-3 and t_max_p > 3.0 * prev_max_p)
                                or (
                                    prev_med_p > 1e-3
                                    and t_max_p > 3.0 * prev_med_p
                                    and t_max_p > 1.25 * prev_max_p
                                )
                            )
                        return bool(b_col)

                    def _same_row_pair_obj(cand_res: EstimateResult) -> Tuple[float, float]:
                        r_ref = (
                            max(float(res.objective), float(getattr(res, "_wls_init_obj", res.objective)))
                            if bool(getattr(res, "_from_huber_warmup", False))
                            else float(res.objective)
                        )
                        c_tri = float(cand_res.objective)
                        if (
                            res.residual is not None
                            and cand_res.residual is not None
                            and res.residual.size == t_weight.size
                            and cand_res.residual.size == t_weight.size
                        ):
                            w_cmp_use = t_weight
                            if self._mixed_active():
                                act_t_cmp = getattr(self.active_measurements, "table", None)
                                mt_cmp = getattr(act_t_cmp, "meas_type_code", None) if act_t_cmp is not None else None
                                law_code_cmp = int(MEAS_TYPE_CODES.get("PIPE_LAW", 63))
                                if mt_cmp is not None and int(np.asarray(mt_cmp).size) == t_weight.size:
                                    w_cmp_use = np.where(np.asarray(mt_cmp, dtype=np.int16) != law_code_cmp, t_weight, 0.0)
                            ref_same = self._weighted_objective(w_cmp_use, res.residual)
                            tri_same = self._weighted_objective(w_cmp_use, cand_res.residual)
                            if np.isfinite(ref_same) and np.isfinite(tri_same):
                                if bool(getattr(res, "_from_huber_warmup", False)):
                                    r_ref = max(ref_same, float(getattr(res, "_wls_init_obj", ref_same)))
                                else:
                                    r_ref = ref_same
                                c_tri = tri_same
                        return r_ref, c_tri

                    trial_iter_capped = bool(getattr(trial_res, "_iter_capped", False))
                    pressure_abnormal = _check_trial_pressure_abnormal(trial_res)
                    ref_f_obj, cmp_trial_obj = _same_row_pair_obj(trial_res)
                    # 在同一剩余行集上公平比较目标，且热启动未收敛/恶化/压力异常时均允许一次平启动重试脱困
                    need_flat_retry = (
                        pressure_abnormal
                        or (
                            (not trial_res.converged and not trial_iter_capped)
                            and (
                                not np.isfinite(trial_res.objective)
                                or not np.isfinite(cmp_trial_obj)
                                or (np.isfinite(ref_f_obj) and cmp_trial_obj >= ref_f_obj)
                                or (len(cand_rows) <= len(trial_rows))
                                or bool(getattr(res, "_from_huber_warmup", False))
                            )
                        )
                    )
                    if need_flat_retry:
                        snap_bf = self.snapshot_runtime_state()
                        flat_res = self.estimate(
                            x0=self.initial_state(flat_start=True),
                            observability=obs,
                            _weight_override=t_weight,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=mid_batch_cap,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=True,
                        )
                        flat_p_abn = _check_trial_pressure_abnormal(flat_res)
                        _, cmp_flat_obj = _same_row_pair_obj(flat_res)
                        adopt_flat = (not flat_p_abn) and (
                            pressure_abnormal
                            or flat_res.converged
                            or (
                                np.isfinite(cmp_flat_obj)
                                and (not np.isfinite(cmp_trial_obj) or cmp_flat_obj < cmp_trial_obj)
                            )
                        )
                        if adopt_flat:
                            trial_res = flat_res
                            pressure_abnormal = flat_p_abn
                            trial_iter_capped = bool(getattr(trial_res, "_iter_capped", False))
                            ref_f_obj, cmp_trial_obj = _same_row_pair_obj(trial_res)
                        else:
                            self.restore_runtime_state(snap_bf)
                    trial_ok = (
                        np.isfinite(trial_res.objective)
                        and np.isfinite(cmp_trial_obj)
                        and not pressure_abnormal
                        and (
                            trial_res.converged
                            or (trial_iter_capped and cmp_trial_obj <= ref_f_obj * 1.02 + 1e-6)
                            or (not res.converged and cmp_trial_obj < ref_f_obj)
                        )
                        and (
                            not res.converged
                            or cmp_trial_obj <= ref_f_obj * 1.05 + 1e-6
                        )
                    )
                    if trial_ok:
                        prev_obj_accepted = float(res.objective)
                        cur_weight = t_weight
                        active_mask[trial_rows] = False
                        act_tbl = getattr(self.active_measurements, "table", None)
                        tbl_status = measurement_table_status_code(act_tbl) if act_tbl is not None else None
                        all_tbl_rm = getattr(self.measurements, "table", None)
                        all_st_rm = measurement_table_status_code(all_tbl_rm) if all_tbl_rm is not None else None
                        all_idx_pos_rm = (
                            {int(v): p_i for p_i, v in enumerate(np.asarray(all_tbl_rm.idx, dtype=np.int64).tolist())}
                            if all_tbl_rm is not None
                            else None
                        )
                        for r_idx in trial_rows:
                            removed_rows_set.add(r_idx)
                            item = row_to_item[r_idx]
                            orig_st = (
                                int(tbl_status[r_idx])
                                if (tbl_status is not None and r_idx < int(tbl_status.size))
                                else int(getattr(item.measurement, "status", MEAS_STATUS_NORMAL))
                            )
                            orig_status_by_row.setdefault(int(r_idx), orig_st)
                            if id(item.measurement) not in _saved_meas_item_flags:
                                _saved_meas_item_flags[id(item.measurement)] = (
                                    item.measurement,
                                    bool(getattr(item.measurement, "valid", True)),
                                    int(getattr(item.measurement, "status", MEAS_STATUS_NORMAL)),
                                )
                            item.measurement.valid = False
                            item.measurement.status = MEAS_STATUS_REMOVED
                            if act_tbl is not None and r_idx < int(act_tbl.idx.size):
                                act_tbl.valid[r_idx] = False
                                if tbl_status is not None:
                                    tbl_status[r_idx] = MEAS_STATUS_REMOVED
                                if all_idx_pos_rm is not None:
                                    ap_rm = all_idx_pos_rm.get(int(act_tbl.idx[r_idx]))
                                    if ap_rm is not None:
                                        all_tbl_rm.valid[ap_rm] = False
                                        if all_st_rm is not None and ap_rm < int(all_st_rm.size):
                                            all_st_rm[ap_rm] = MEAS_STATUS_REMOVED
                            _cur_prt_f = self._last_fluid_per_row_thr
                            if (
                                _cur_prt_f is not None
                                and 0 <= int(r_idx) < int(np.asarray(_cur_prt_f).size)
                            ):
                                _tv_f = float(_cur_prt_f[int(r_idx)])
                                if np.isfinite(_tv_f) and _tv_f > 0.0:
                                    _prev_ft = removed_row_thr_f.get(int(r_idx))
                                    removed_row_thr_f[int(r_idx)] = min(_prev_ft, _tv_f) if _prev_ft is not None else _tv_f
                            removed_item_f = copy.copy(item)
                            removed_meas_f = copy.copy(item.measurement)
                            removed_meas_f.valid = False
                            removed_meas_f.status = MEAS_STATUS_REMOVED
                            removed_item_f.measurement = removed_meas_f
                            removed_items.append(removed_item_f)
                        res = trial_res
                        if res.converged:
                            unconverged_streak = 0
                            unconverged_total_rounds = 0
                        elif bool(getattr(res, "_iter_capped", False)):
                            unconverged_streak = 0
                        else:
                            unconverged_total_rounds += 1
                            if np.isfinite(prev_obj_accepted) and res.objective <= 0.85 * prev_obj_accepted:
                                unconverged_streak = 0
                            else:
                                unconverged_streak += 1
                        consecutive_rejected_rounds = 0
                        last_f_removed_rows = [int(r) for r in trial_rows]
                        need_identify = True
                        accepted_trial = True
                        break
                    # 若前半批与后半批均失败，仅再试一次 Top-1；仍失败则封锁首行并结束本轮
                    if batch_idx == 2 and len(orig_trial_rows) >= 4:
                        continue

                if not accepted_trial:
                    self.restore_runtime_state(snap_batch_f)
                    blocked_rows_set.add(orig_trial_rows[0])
                    consecutive_rejected_rounds += 1
                    if (
                        (not res.converged and not bool(getattr(res, "_iter_capped", False)))
                        or len(blocked_rows_set - structural_crit_rows_set) >= 8
                        or consecutive_rejected_rounds >= 2
                    ):
                        if bool(getattr(res, "_iter_capped", False)) and not unlocked_full_solve:
                            unlocked_full_solve = True
                            snap_unlock = self.snapshot_runtime_state()
                            mid_unlock_res = self.estimate(
                                x0=res.x,
                                observability=obs,
                                _weight_override=cur_weight,
                                _hint_lm_damping=float(getattr(res, "_final_lm_damping", 0.0)),
                                _max_iter_cap=min(int(self.max_iter), 36),
                                _skip_terminal_alm=True,
                            )
                            unlock_ok = mid_unlock_res.converged or (
                                (not res.converged)
                                and np.isfinite(mid_unlock_res.objective)
                                and (not np.isfinite(res.objective) or mid_unlock_res.objective < res.objective)
                            )
                            if unlock_ok:
                                res = mid_unlock_res
                                blocked_rows_set.intersection_update(structural_crit_rows_set)
                                inc_state_f["ctx"] = None
                                consecutive_rejected_rounds = 0
                                need_identify = True
                                continue
                            self.restore_runtime_state(snap_unlock)
                        # 温启动 / Huber 热身首轮未收敛试删被拒时，严禁立即熔断：先以平启动 + Huber IRLS 重建稳健基线解一次
                        if (not res.converged) and (not bdr_flat_rebaseline_tried):
                            bdr_flat_rebaseline_tried = True
                            snap_rb = self.snapshot_runtime_state()
                            rb_res = self.estimate(
                                x0=self.initial_state(flat_start=True),
                                observability=obs,
                                _weight_override=cur_weight,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=min(int(self.max_iter), 40),
                                _huber_irls_k=3.0,
                                _skip_terminal_alm=True,
                                _allow_bdr_inexact_stop=False,
                            )
                            if rb_res.x is not None and np.all(np.isfinite(rb_res.x)) and rb_res.residual is not None:
                                rb_wls_obj = self._weighted_objective(cur_weight, rb_res.residual)
                                if rb_res.converged or (
                                    np.isfinite(rb_wls_obj)
                                    and (not np.isfinite(res.objective) or rb_wls_obj < float(res.objective))
                                ):
                                    rb_res.objective = rb_wls_obj
                                    rb_res._from_huber_warmup = True
                                    rb_res._wls_init_obj = float(res.objective) if np.isfinite(res.objective) else rb_wls_obj
                                    rb_res.gain = None
                                    rb_res._factor_deferred = True
                                    # Huber 基线重建由衰减权重构造的底层因子与原始权重口径不一致，强制失效缓存
                                    self._last_aat_solver = None
                                    self._last_aat_solver_entry = None
                                    self._last_linear_factor = None
                                    self._last_linear_factor_entry = None
                                    self._last_factor_snapshot = None
                                    self._last_estimate_aat_runtime = None
                                    res = rb_res
                                    blocked_rows_set.intersection_update(structural_crit_rows_set)
                                    inc_state_f["ctx"] = None
                                    consecutive_rejected_rounds = 0
                                    need_identify = True
                                    continue
                            self.restore_runtime_state(snap_rb)
                        break
                    continue
                if unconverged_streak >= 3 or unconverged_total_rounds >= 10:
                    break

            # 主循环因轮次上限提前结束时，仍执行一次边界 KKT 物理可行性证书检查，释放贴硬边界的临界强粗差
            _try_feasibility_certificate()

            # 终轮精确求解严格服从用户指定的单轮迭代次数上限 self.max_iter（默认 200 次），不设人为硬截断；
            # 移除微型网 state_count >= 16 硬门槛，确保 3~15 状态微型流体网同样享有完整的割线凸化与 Huber IRLS 稳健恢复链。
            if getattr(res, "_iter_capped", False) or (not res.converged):
                snap_fin_f = self.snapshot_runtime_state()
                if (
                    fluid_last_exact_exit_cache is not None
                    and fluid_last_exact_exit_cache[0] == len(removed_items)
                    and fluid_last_exact_exit_cache[1] == id(res)
                ):
                    final_f_res = fluid_last_exact_exit_cache[2]
                    if fluid_last_exact_exit_cache[3] is not None:
                        self.restore_runtime_state(fluid_last_exact_exit_cache[3])
                else:
                    final_f_res = self.estimate(
                        x0=res.x,
                        observability=obs,
                        _weight_override=cur_weight,
                        _hint_lm_damping=0.0 if res.converged else float(getattr(res, "_final_lm_damping", 0.0)),
                        _max_iter_cap=None,
                        _skip_terminal_alm=False,
                        _allow_curvature_stall_handoff=True,
                    )

                def _try_fluid_secant_convexification(seed_f: EstimateResult) -> EstimateResult:
                    if (
                        seed_f.converged
                        or seed_f.x is None
                        or not np.all(np.isfinite(seed_f.x))
                        or seed_f.residual is None
                        or seed_f.residual.size != cur_weight.size
                    ):
                        return seed_f
                    real_sec_f = active_mask & (~is_protected) & (cur_weight > 0.0) & (cur_weight <= 1.0e7)
                    if int(np.count_nonzero(real_sec_f)) < 3:
                        return seed_f
                    stat_sec_f = real_sec_f
                    w_sec_f = cur_weight.copy()
                    cur_x_f = seed_f.x
                    cur_r_f = seed_f.residual
                    out_f = seed_f
                    r_idx_f = np.flatnonzero(real_sec_f)
                    wb_f = np.floor(np.log10(np.maximum(w_sec_f[r_idx_f], 1.0e-12))).astype(np.int64)
                    snap_sec_init = self.snapshot_runtime_state()
                    sec_improved = False
                    for stg_f_i, c_mult_f in enumerate((3.8, 2.5, 1.8)):
                        w_sec_prev = w_sec_f.copy()
                        if not build_bucketed_cauchy_secant_weights(
                            w_sec_f,
                            cur_r_f,
                            r_idx_f,
                            c_mult_f,
                            bucket_width=1.0,
                            min_bucket_size=4,
                            min_atten=1.0e-4,
                            stat_mask=stat_sec_f,
                            fallback_global=True,
                            fixed_bucket_ids=wb_f,
                        ):
                            break
                        snap_stg_f = self.snapshot_runtime_state()
                        sec_f_fin = self.estimate(
                            x0=cur_x_f,
                            observability=obs,
                            _weight_override=w_sec_f,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=None,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                            _allow_curvature_stall_handoff=(2 if stg_f_i < 2 else 3),
                        )
                        if sec_f_fin.residual is not None and int(sec_f_fin.residual.size) == int(cur_weight.size):
                            sec_f_fin.objective = self._weighted_objective(cur_weight, sec_f_fin.residual)
                        # 割线降权结果对应的 gain/因子与原始权重口径不一致，禁止下游与原始权重混算杠杆率
                        sec_f_fin.gain = None
                        sec_f_fin._factor_deferred = True
                        self._last_aat_solver = None
                        self._last_aat_solver_entry = None
                        self._last_estimate_aat_runtime = None
                        self._last_linear_factor = None
                        self._last_linear_factor_entry = None
                        self._last_factor_snapshot = None
                        if self._bdr_shared_aat_holder is not None:
                            _sh_sec_f = self._bdr_shared_aat_holder
                            if hasattr(_sh_sec_f, "invalidate_cached_factor"):
                                _sh_sec_f.invalidate_cached_factor()
                        if sec_f_fin.converged:
                            sec_f_fin._robust_reweighted_converged = True
                            out_f = sec_f_fin
                            sec_improved = True
                            break
                        if (
                            sec_f_fin.x is not None
                            and np.all(np.isfinite(sec_f_fin.x))
                            and sec_f_fin.residual is not None
                            and np.isfinite(sec_f_fin.objective)
                            and (not np.isfinite(out_f.objective) or sec_f_fin.objective < out_f.objective)
                        ):
                            cur_x_f = sec_f_fin.x
                            cur_r_f = sec_f_fin.residual
                            out_f = sec_f_fin
                            sec_improved = True
                        else:
                            w_sec_f = w_sec_prev
                            self.restore_runtime_state(snap_stg_f)
                    if not sec_improved:
                        self.restore_runtime_state(snap_sec_init)
                    return out_f

                if not final_f_res.converged:
                    final_f_res = _try_fluid_secant_convexification(final_f_res)
                if not final_f_res.converged:
                    snap_fl_fin = self.snapshot_runtime_state()
                    flat_f_res = self.estimate(
                        x0=self.initial_state(flat_start=True),
                        observability=obs,
                        _weight_override=cur_weight,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=None,
                        _skip_terminal_alm=False,
                        _allow_curvature_stall_handoff=True,
                    )
                    if flat_f_res.converged or (
                        np.isfinite(flat_f_res.objective)
                        and (not np.isfinite(final_f_res.objective) or flat_f_res.objective < final_f_res.objective)
                    ):
                        final_f_res = flat_f_res
                    else:
                        self.restore_runtime_state(snap_fl_fin)
                    if not final_f_res.converged:
                        final_f_res = _try_fluid_secant_convexification(final_f_res)
                if not final_f_res.converged:
                    # 终轮 Huber IRLS 稳健兜底（温启动 + 平启动双试），解决受保护强粗差或微型网低冗余下非凸二阶阻尼锁死
                    warm_hub_f = (
                        final_f_res.x
                        if (final_f_res.x is not None and np.all(np.isfinite(final_f_res.x)))
                        else None
                    )
                    hub_f_seeds = [warm_hub_f, self.initial_state(flat_start=True)] if warm_hub_f is not None else [self.initial_state(flat_start=True)]
                    for x0_hf in hub_f_seeds:
                        snap_hf = self.snapshot_runtime_state()
                        hub_f_fin = self.estimate(
                            x0=x0_hf,
                            observability=obs,
                            _weight_override=cur_weight,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=None,
                            _huber_irls_k=4.5,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                            _allow_curvature_stall_handoff=False,
                        )
                        if hub_f_fin.converged:
                            hub_f_fin.objective = self._weighted_objective(cur_weight, hub_f_fin.residual)
                            # Huber IRLS 衰减权构造的 gain/因子与原始权重口径不一致，强制失效防杠杆失真
                            hub_f_fin.gain = None
                            hub_f_fin._factor_deferred = True
                            hub_f_fin._robust_reweighted_converged = True
                            self._last_aat_solver = None
                            self._last_aat_solver_entry = None
                            self._last_estimate_aat_runtime = None
                            self._last_linear_factor = None
                            self._last_linear_factor_entry = None
                            self._last_factor_snapshot = None
                            if self._bdr_shared_aat_holder is not None:
                                _sh_hub_f = self._bdr_shared_aat_holder
                                if hasattr(_sh_hub_f, "invalidate_cached_factor"):
                                    _sh_hub_f.invalidate_cached_factor()
                            final_f_res = hub_f_fin
                            break
                        self.restore_runtime_state(snap_hf)
                adopt_final_f = final_f_res.converged or (
                    (not res.converged)
                    and np.isfinite(final_f_res.objective)
                    and (not np.isfinite(res.objective) or final_f_res.objective < res.objective)
                )
                if adopt_final_f:
                    res = final_f_res
                    need_identify = True
                    # 终轮割线/Huber 稳健降权收敛后，若原权重目标仍显著偏高（存在已被稳健解暴露的残留巨型粗差），
                    # 以该清洁稳健状态为基线执行受限 BDR 补扫（最多 6 轮）并以原权重精解收口，消除假收敛高 J/dof。
                    if (
                        bool(getattr(res, "_robust_reweighted_converged", False))
                        and res.x is not None
                        and np.all(np.isfinite(res.x))
                        and res.residual is not None
                        and int(res.residual.size) == int(cur_weight.size)
                    ):
                        _n_real_sw = max(int(np.count_nonzero(active_mask & (~is_protected) & (cur_weight > 0.0))), 1)
                        _rem_quota_sw = (
                            max(int(eff_max_remove) - len(removed_items), 0)
                            if eff_max_remove is not None
                            else max(int(ext_total_cap) - len(removed_items), 0)
                        )
                        _pre_sw_res = res
                        _pre_sw_w = cur_weight.copy()
                        _pre_sw_act = active_mask.copy()
                        _pre_sw_rem_len = len(removed_items)
                        _pre_sw_snap = self.snapshot_runtime_state()
                        _sw_any_removed = False
                        for _sw_rnd in range(6):
                            if _rem_quota_sw <= 0:
                                break
                            _u_sw = np.where(
                                active_mask & (~is_protected) & (cur_weight > 0.0),
                                np.sqrt(np.maximum(cur_weight, 0.0)) * np.abs(res.residual),
                                0.0,
                            )
                            # 接入解耦热力/蒸汽守恒 IRLS 评分，穿透高杠杆自掩蔽温度/比焓粗差
                            if (
                                (bool(getattr(self.network, "thermal", False)) or bool(getattr(self.network, "steam", False)))
                                and res.x is not None
                                and np.all(np.isfinite(res.x))
                                and table is not None
                                and int(table.value.size) == int(cur_weight.size)
                            ):
                                _tbs_sw, _ = self._decoupled_thermal_irls_bad_scores(
                                    np.asarray(res.x, dtype=np.float64),
                                    np.asarray(table.value, dtype=np.float64),
                                    cur_weight,
                                    is_protected,
                                )
                                for _rf_sw, _sc_sw in _tbs_sw.items():
                                    if 0 <= int(_rf_sw) < int(_u_sw.size) and bool(active_mask[int(_rf_sw)]) and (not bool(is_protected[int(_rf_sw)])):
                                        if float(_sc_sw) > float(_u_sw[int(_rf_sw)]):
                                            _u_sw[int(_rf_sw)] = float(_sc_sw)
                            _sw_gate = max(6.0, 2.0 * float(threshold_value))
                            _sw_cands = np.flatnonzero(np.isfinite(_u_sw) & (_u_sw > _sw_gate))
                            if _sw_cands.size == 0:
                                break
                            _sw_order = _sw_cands[np.argsort(-_u_sw[_sw_cands])]
                            _pick_n = min(max(1, int(_sw_order.size // 3)), min(8, _rem_quota_sw))
                            # 遍历候选池跳过单度/结构临界行，避免头部几条为临界行时直接提前退出漏掉后续可删粗差
                            _sw_pool = _sw_order[: min(int(_sw_order.size), max(_pick_n * 4, 24))].astype(np.int64).tolist()
                            _sw_rows = _sw_pool[:_pick_n]
                            if res.H is not None and issparse(res.H):
                                _h_sw_csr = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                                _cd_sw = compute_active_column_degrees(_h_sw_csr, active_mask, cur_weight)
                                _safe_pos_sw, _ = filter_batch_preserving_column_coverage(_h_sw_csr, _sw_pool, _cd_sw)
                                _sw_cand_safe = [_sw_pool[k] for k in _safe_pos_sw][:_pick_n]
                                if _sw_cand_safe:
                                    _rs_pos_sw, _ = filter_batch_preserving_structural_rank(
                                        _h_sw_csr,
                                        active_mask,
                                        cur_weight,
                                        _sw_cand_safe,
                                        baseline_col_deg=_cd_sw,
                                    )
                                    _sw_rows = [_sw_cand_safe[k] for k in _rs_pos_sw]
                                else:
                                    _sw_rows = []
                            if not _sw_rows:
                                break
                            _w_sw_save = cur_weight[_sw_rows].copy()
                            _snap_sw = self.snapshot_runtime_state()
                            # 同保留子集基准目标验收（扣除待删行自身残差平方贡献，防止机械下降放行残余恶化解）
                            _sw_arr_i = np.asarray(_sw_rows, dtype=np.intp)
                            _sw_rm_contrib = float(np.dot(_w_sw_save, np.asarray(res.residual[_sw_arr_i], dtype=np.float64) ** 2))
                            _prev_kept_sw = max(0.0, float(res.objective) - _sw_rm_contrib) if np.isfinite(_sw_rm_contrib) else float(res.objective)
                            for _rr_s in _sw_rows:
                                cur_weight[_rr_s] = 0.0
                                active_mask[_rr_s] = False
                            _sw_res = self.estimate(
                                x0=res.x,
                                observability=obs,
                                _weight_override=cur_weight,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=min(int(self.max_iter), 60),
                                _skip_terminal_alm=False,
                                _allow_curvature_stall_handoff=True,
                            )
                            _sw_kept_ok = (
                                np.isfinite(float(_sw_res.objective))
                                and float(_sw_res.objective) <= _prev_kept_sw * 1.02 + 1.0e-6
                            )
                            _sw_ok = (
                                _sw_res.x is not None
                                and np.all(np.isfinite(_sw_res.x))
                                and _sw_kept_ok
                                and (
                                    _sw_res.converged
                                    or float(_sw_res.objective) < 0.85 * _prev_kept_sw
                                )
                            )
                            if _sw_ok:
                                _act_tbl_sw = getattr(self.active_measurements, "table", None)
                                _act_st_sw = measurement_table_status_code(_act_tbl_sw) if _act_tbl_sw is not None else None
                                _all_tbl_sw = getattr(self.measurements, "table", None)
                                _all_st_sw = measurement_table_status_code(_all_tbl_sw) if _all_tbl_sw is not None else None
                                _all_idx_sw = (
                                    {int(v): p_i for p_i, v in enumerate(np.asarray(_all_tbl_sw.idx, dtype=np.int64).tolist())}
                                    if _all_tbl_sw is not None
                                    else None
                                )
                                for _rr_s in _sw_rows:
                                    _m_sw = self.active_measurements[_rr_s]
                                    _orig_st_sw = (
                                        int(_act_st_sw[int(_rr_s)])
                                        if (_act_st_sw is not None and int(_rr_s) < int(_act_st_sw.size))
                                        else int(getattr(_m_sw, "status", MEAS_STATUS_NORMAL))
                                    )
                                    orig_status_by_row.setdefault(int(_rr_s), _orig_st_sw)
                                    if id(_m_sw) not in _saved_meas_item_flags:
                                        _saved_meas_item_flags[id(_m_sw)] = (
                                            _m_sw,
                                            bool(getattr(_m_sw, "valid", True)),
                                            int(getattr(_m_sw, "status", MEAS_STATUS_NORMAL)),
                                        )
                                    _m_sw.valid = False
                                    _m_sw.status = MEAS_STATUS_REMOVED
                                    removed_rows_set.add(int(_rr_s))
                                    if _act_tbl_sw is not None and int(_rr_s) < int(_act_tbl_sw.idx.size):
                                        _act_tbl_sw.valid[int(_rr_s)] = False
                                        if _act_st_sw is not None:
                                            _act_st_sw[int(_rr_s)] = MEAS_STATUS_REMOVED
                                        if _all_idx_sw is not None:
                                            _ap_sw = _all_idx_sw.get(int(_act_tbl_sw.idx[int(_rr_s)]))
                                            if _ap_sw is not None:
                                                _all_tbl_sw.valid[_ap_sw] = False
                                                if _all_st_sw is not None and _ap_sw < int(_all_st_sw.size):
                                                    _all_st_sw[_ap_sw] = MEAS_STATUS_REMOVED
                                    removed_items.append(
                                        BadDataItem(
                                            measurement=_m_sw,
                                            residual=float(res.residual[_rr_s]),
                                            normalized_residual=float(_u_sw[_rr_s]),
                                            estimated_value=float(res.z_est[_rr_s]) if (res.z_est is not None and _rr_s < res.z_est.size) else float(_m_sw.value),
                                            measured_value=float(_m_sw.value),
                                            row_pos=int(_rr_s),
                                        )
                                    )
                                _rem_quota_sw -= len(_sw_rows)
                                _sw_any_removed = True
                                res = _sw_res
                                if res.converged and float(res.objective) <= 10.0 * _n_real_sw:
                                    break
                            else:
                                for _k_s, _rr_s in enumerate(_sw_rows):
                                    cur_weight[_rr_s] = float(_w_sw_save[_k_s])
                                    active_mask[_rr_s] = True
                                self.restore_runtime_state(_snap_sw)
                                break
                        # 若补扫期间中途接受了目标大幅下降但未达 tol 的中间解，必须全步精算或割线收口；
                        # 严禁将补扫前已收敛的稳健解退化为 converged=False。
                        if _sw_any_removed and not res.converged:
                            _fin_sw = self.estimate(
                                x0=res.x,
                                observability=obs,
                                _weight_override=cur_weight,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=None,
                                _skip_terminal_alm=False,
                                _allow_curvature_stall_handoff=True,
                            )
                            if not _fin_sw.converged:
                                _fin_sw = _try_fluid_secant_convexification(_fin_sw)
                            if _fin_sw.converged:
                                res = _fin_sw
                            elif _pre_sw_res.converged:
                                _act_tbl_rb = getattr(self.active_measurements, "table", None)
                                _act_st_rb = measurement_table_status_code(_act_tbl_rb) if _act_tbl_rb is not None else None
                                _all_tbl_rb = getattr(self.measurements, "table", None)
                                _all_st_rb = measurement_table_status_code(_all_tbl_rb) if _all_tbl_rb is not None else None
                                _all_idx_rb = (
                                    {int(v): p_i for p_i, v in enumerate(np.asarray(_all_tbl_rb.idx, dtype=np.int64).tolist())}
                                    if _all_tbl_rb is not None
                                    else None
                                )
                                for _it_rb in removed_items[_pre_sw_rem_len:]:
                                    _rp_rb = int(getattr(_it_rb, "row_pos", -1))
                                    _orig_st_rb = int(orig_status_by_row.get(_rp_rb, MEAS_STATUS_NORMAL))
                                    removed_rows_set.discard(_rp_rb)
                                    _it_rb.measurement.valid = True
                                    _it_rb.measurement.status = _orig_st_rb
                                    if _act_tbl_rb is not None and 0 <= _rp_rb < int(_act_tbl_rb.idx.size):
                                        _act_tbl_rb.valid[_rp_rb] = True
                                        if _act_st_rb is not None:
                                            _act_st_rb[_rp_rb] = _orig_st_rb
                                        if _all_idx_rb is not None:
                                            _ap_rb = _all_idx_rb.get(int(_act_tbl_rb.idx[_rp_rb]))
                                            if _ap_rb is not None:
                                                _all_tbl_rb.valid[_ap_rb] = True
                                                if _all_st_rb is not None and _ap_rb < int(_all_st_rb.size):
                                                    _all_st_rb[_ap_rb] = _orig_st_rb
                                cur_weight[:] = _pre_sw_w
                                active_mask[:] = _pre_sw_act
                                del removed_items[_pre_sw_rem_len:]
                                self.restore_runtime_state(_pre_sw_snap)
                                res = _pre_sw_res
                else:
                    self.restore_runtime_state(snap_fin_f)
            # 与多能路径严格对齐：先对基线解闭合终端守恒流形投影，再在精确流形上执行原子事务后验洗冤重纳入
            # （基线与重纳入试探均处于同一闭合流形，既消除未投影 vs 已投影口径错配，又避免提交后二次投影核爆无回滚）
            if res.converged or (np.isfinite(res.objective) and np.all(np.isfinite(res.x))):
                prev_x_proj = res.x
                res = self._apply_terminal_conservation_projection(res, weight_override=cur_weight)
                if res.x is not prev_x_proj:
                    need_identify = True
            if res.converged and removed_items and res.x is not None and np.all(np.isfinite(res.x)):
                if need_identify or self._last_fluid_per_row_thr is None:
                    # 在重纳入前基于终解刷新每行动态阈值，防止丢失比例噪声与势-流包络行门限
                    try:
                        self.identify_bad_data(res, threshold=threshold_value, weight_override=cur_weight)
                    except Exception:
                        pass
                z_meas_f = orig_z_fluid_init
                _w_ra_holder: Dict[str, Any] = {}

                def _run_fl_ra_trial(ra_rows_f: List[int]):
                    _x0_ov_fl = _w_ra_holder.get("x0_override")
                    _w_ra_holder.clear()
                    if _x0_ov_fl is not None:
                        _w_ra_holder["x0_override"] = _x0_ov_fl
                    w_ra_f = cur_weight.copy()
                    w_ra_f[ra_rows_f] = base_weight[ra_rows_f]
                    act_tbl_tr = getattr(self.active_measurements, "table", None)
                    _saved_zv_f = {}
                    for _rf_i in ra_rows_f:
                        if _rf_i in reanchored_crit_rows_set:
                            _saved_zv_f[_rf_i] = float(act_tbl_tr.value[_rf_i]) if (act_tbl_tr is not None and _rf_i < int(act_tbl_tr.value.size)) else float(self.active_measurements[_rf_i].value)
                            if act_tbl_tr is not None and _rf_i < int(act_tbl_tr.value.size):
                                act_tbl_tr.value[_rf_i] = float(orig_z_fluid_init[_rf_i])
                            self.active_measurements[_rf_i].value = float(orig_z_fluid_init[_rf_i])
                    _w_ra_holder["saved_zv"] = _saved_zv_f
                    _w_ra_holder["w"] = w_ra_f
                    tr_fl = self.estimate(
                        x0=(np.asarray(_x0_ov_fl, dtype=np.float64).copy() if _x0_ov_fl is not None else res.x.copy()),
                        observability=obs,
                        _weight_override=w_ra_f,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=min(int(self.max_iter), 60),
                        _skip_terminal_alm=True,
                        _allow_bdr_inexact_stop=False,
                    )
                    if tr_fl is not None and tr_fl.x is not None and np.all(np.isfinite(tr_fl.x)) and (tr_fl.converged or np.isfinite(tr_fl.objective)):
                        tr_fl = self._apply_terminal_conservation_projection(tr_fl, weight_override=w_ra_f)
                    return tr_fl

                def _rollback_fl_ra(snap_f_ra):
                    act_tbl_rb = getattr(self.active_measurements, "table", None)
                    for _rf_i, _old_v_f in (_w_ra_holder.get("saved_zv") or {}).items():
                        if act_tbl_rb is not None and _rf_i < int(act_tbl_rb.value.size):
                            act_tbl_rb.value[_rf_i] = float(_old_v_f)
                        self.active_measurements[_rf_i].value = float(_old_v_f)
                    self.restore_runtime_state(snap_f_ra)

                for _ra_pass_fl in range(2):
                    if not (res.converged and removed_items and res.x is not None and np.all(np.isfinite(res.x))):
                        break
                    ra_f_ok, ra_f_res, ra_f_pos, ra_f_rows = run_transactional_post_bdr_re_inclusion(
                        res,
                        [int(it_f.row_pos) for it_f in removed_items],
                        orig_weights=base_weight,
                        orig_z=z_meas_f,
                        base_threshold=float(threshold_value),
                        eval_z_post_fn=self.evaluate,
                        run_trial_fn=_run_fl_ra_trial,
                        extract_trial_residuals_fn=lambda tr_r, r_rows: (
                            tr_r.residual[r_rows] if tr_r.residual is not None else None
                        ),
                        excluded_rows=None,
                        snapshot_fn=self.snapshot_runtime_state,
                        rollback_fn=_rollback_fl_ra,
                        objective_scale=1.0,
                        row_thresholds=self._last_fluid_per_row_thr,
                        removed_row_thresholds=removed_row_thr_f if removed_row_thr_f else None,
                    )
                    if not ra_f_ok:
                        break
                    reanchored_crit_rows_set.difference_update(ra_f_rows)
                    cur_weight = _w_ra_holder["w"]
                    active_mask[ra_f_rows] = True
                    act_tbl_ra = getattr(self.active_measurements, "table", None)
                    tbl_st_ra = measurement_table_status_code(act_tbl_ra) if act_tbl_ra is not None else None
                    all_tbl_ra = getattr(self.measurements, "table", None)
                    all_st_ra = measurement_table_status_code(all_tbl_ra) if all_tbl_ra is not None else None
                    all_idx_pos_ra = (
                        {int(v): p_i for p_i, v in enumerate(np.asarray(all_tbl_ra.idx, dtype=np.int64).tolist())}
                        if all_tbl_ra is not None
                        else None
                    )
                    for r_idx_f in ra_f_rows:
                        removed_rows_set.discard(r_idx_f)
                        restored_st = int(orig_status_by_row.get(int(r_idx_f), MEAS_STATUS_NORMAL))
                        if 0 <= int(r_idx_f) < int(is_protected.size) and restored_st != MEAS_STATUS_PSEUDO:
                            is_protected[int(r_idx_f)] = False
                        if act_tbl_ra is not None and r_idx_f < int(act_tbl_ra.idx.size):
                            self._fluid_reanchored_pseudo_ids.discard(int(act_tbl_ra.idx[r_idx_f]))
                            act_tbl_ra.valid[r_idx_f] = True
                            if tbl_st_ra is not None:
                                tbl_st_ra[r_idx_f] = restored_st
                            if all_idx_pos_ra is not None:
                                ap_ra = all_idx_pos_ra.get(int(act_tbl_ra.idx[r_idx_f]))
                                if ap_ra is not None:
                                    all_tbl_ra.valid[ap_ra] = True
                                    if all_st_ra is not None and ap_ra < int(all_st_ra.size):
                                        all_st_ra[ap_ra] = restored_st
                    ra_f_drop = set(ra_f_pos)
                    for pos_i in ra_f_pos:
                        r_pos_item = int(getattr(removed_items[pos_i], "row_pos", -1))
                        removed_items[pos_i].measurement.valid = True
                        removed_items[pos_i].measurement.status = int(
                            orig_status_by_row.get(r_pos_item, MEAS_STATUS_NORMAL)
                        )
                    removed_items = [it for pos_i, it in enumerate(removed_items) if pos_i not in ra_f_drop]
                    res = ra_f_res
                    need_identify = True
                # 单流体水力无锚漂浮空洞图拉普拉斯调和复位 + 事务性 Post-BDR 复苏闭环（与多能路径对称）
                for _hv_fl_pass in range(2):
                    if not (res.converged and removed_items and res.x is not None and np.all(np.isfinite(res.x))):
                        break
                    _hv_fl_out = self.build_hydraulic_void_harmonic_seed(
                        res.x,
                        active_mask=active_mask,
                        removed_local_rows=[int(it_f.row_pos) for it_f in removed_items],
                        weight_vec=cur_weight,
                        is_pseudo_mask=is_protected,
                    )
                    if _hv_fl_out is None:
                        break
                    _x_hv_fl, _, _ = _hv_fl_out
                    _hv_fl_probe = copy.copy(res)
                    _hv_fl_probe.x = _x_hv_fl
                    _w_ra_holder["x0_override"] = _x_hv_fl
                    try:
                        _hv_f_ok, _hv_f_res, _hv_f_pos, _hv_f_rows = run_transactional_post_bdr_re_inclusion(
                            _hv_fl_probe,
                            [int(it_f.row_pos) for it_f in removed_items],
                            orig_weights=base_weight,
                            orig_z=z_meas_f,
                            base_threshold=float(threshold_value),
                            eval_z_post_fn=self.evaluate,
                            run_trial_fn=_run_fl_ra_trial,
                            extract_trial_residuals_fn=lambda tr_r, r_rows: (
                                tr_r.residual[r_rows] if tr_r.residual is not None else None
                            ),
                            excluded_rows=None,
                            snapshot_fn=self.snapshot_runtime_state,
                            rollback_fn=_rollback_fl_ra,
                            objective_scale=1.0,
                            ratio=0.70,
                            row_thresholds=self._last_fluid_per_row_thr,
                            removed_row_thresholds=removed_row_thr_f if removed_row_thr_f else None,
                        )
                    finally:
                        _w_ra_holder.pop("x0_override", None)
                    if _hv_f_ok:
                        reanchored_crit_rows_set.difference_update(_hv_f_rows)
                        cur_weight = _w_ra_holder["w"]
                        active_mask[_hv_f_rows] = True
                        act_tbl_ra = getattr(self.active_measurements, "table", None)
                        tbl_st_ra = measurement_table_status_code(act_tbl_ra) if act_tbl_ra is not None else None
                        all_tbl_ra = getattr(self.measurements, "table", None)
                        all_st_ra = measurement_table_status_code(all_tbl_ra) if all_tbl_ra is not None else None
                        all_idx_pos_ra = (
                            {int(v): p_i for p_i, v in enumerate(np.asarray(all_tbl_ra.idx, dtype=np.int64).tolist())}
                            if all_tbl_ra is not None
                            else None
                        )
                        for r_idx_f in _hv_f_rows:
                            removed_rows_set.discard(r_idx_f)
                            restored_st = int(orig_status_by_row.get(int(r_idx_f), MEAS_STATUS_NORMAL))
                            if 0 <= int(r_idx_f) < int(is_protected.size) and restored_st != MEAS_STATUS_PSEUDO:
                                is_protected[int(r_idx_f)] = False
                            if act_tbl_ra is not None and r_idx_f < int(act_tbl_ra.idx.size):
                                self._fluid_reanchored_pseudo_ids.discard(int(act_tbl_ra.idx[r_idx_f]))
                                act_tbl_ra.valid[r_idx_f] = True
                                if tbl_st_ra is not None:
                                    tbl_st_ra[r_idx_f] = restored_st
                                if all_idx_pos_ra is not None:
                                    ap_ra = all_idx_pos_ra.get(int(act_tbl_ra.idx[r_idx_f]))
                                    if ap_ra is not None:
                                        all_tbl_ra.valid[ap_ra] = True
                                        if all_st_ra is not None and ap_ra < int(all_st_ra.size):
                                            all_st_ra[ap_ra] = restored_st
                        ra_f_drop = set(_hv_f_pos)
                        for pos_i in _hv_f_pos:
                            r_pos_item = int(getattr(removed_items[pos_i], "row_pos", -1))
                            removed_items[pos_i].measurement.valid = True
                            removed_items[pos_i].measurement.status = int(
                                orig_status_by_row.get(r_pos_item, MEAS_STATUS_NORMAL)
                            )
                        removed_items = [it for pos_i, it in enumerate(removed_items) if pos_i not in ra_f_drop]
                        res = _hv_f_res
                        need_identify = True
                        continue
                    _snap_hv_f = self.snapshot_runtime_state()
                    _hv_f_clean_ok = False
                    try:
                        _res_hv_fc = self.estimate(
                            x0=_x_hv_fl.copy(),
                            observability=obs,
                            _weight_override=cur_weight,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=min(int(self.max_iter), 60),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if (
                            _res_hv_fc is not None
                            and _res_hv_fc.x is not None
                            and np.all(np.isfinite(_res_hv_fc.x))
                            and (_res_hv_fc.converged or np.isfinite(_res_hv_fc.objective))
                        ):
                            _res_hv_fc = self._apply_terminal_conservation_projection(
                                _res_hv_fc,
                                weight_override=cur_weight,
                            )
                        _obj_f_hv = float(res.objective) if np.isfinite(res.objective) else float("inf")
                        _obs_f_hv = _res_hv_fc is not None and (_res_hv_fc.observability is None or bool(_res_hv_fc.observability.observable))
                        if (
                            _res_hv_fc is not None
                            and bool(_res_hv_fc.converged)
                            and _obs_f_hv
                            and np.isfinite(_res_hv_fc.objective)
                            and float(_res_hv_fc.objective) <= _obj_f_hv * 1.002 + 1.0e-4
                        ):
                            res = _res_hv_fc
                            need_identify = True
                            _hv_f_clean_ok = True
                    except Exception as _hv_f_exc:  # noqa: BLE001
                        warn_suppressed_exception("单流体水力无锚空洞调和复位精算", _hv_f_exc)
                    finally:
                        if not _hv_f_clean_ok:
                            self.restore_runtime_state(_snap_hv_f)
                    break
            # 终端守恒流形投影后热/汽单域解耦 IRLS 补扫（对齐多能 _pp_th_pass）：
            # 捕获投影闭合零流量/边界后在清洁水力场上显影的高杠杆温度/比焓粗差
            if (
                res.converged
                and res.x is not None
                and np.all(np.isfinite(res.x))
                and res.residual is not None
                and int(res.residual.size) == int(cur_weight.size)
                and len(removed_items) < int(ext_total_cap)
                and table is not None
                and int(table.value.size) == int(cur_weight.size)
                and (bool(getattr(self.network, "thermal", False)) or bool(getattr(self.network, "steam", False)))
            ):
                for _pp_f_pass in range(4):
                    if len(removed_items) >= int(ext_total_cap):
                        break
                    _unp_f_pp = active_mask & (~is_protected) & (cur_weight > 0.0)
                    if reanchored_crit_rows_set:
                        for _rc_ex in reanchored_crit_rows_set:
                            if 0 <= int(_rc_ex) < int(_unp_f_pp.size):
                                _unp_f_pp[int(_rc_ex)] = False
                    if not bool(np.any(_unp_f_pp)):
                        break
                    _tbs_f_pp, _ = self._decoupled_thermal_irls_bad_scores(
                        np.asarray(res.x, dtype=np.float64),
                        np.asarray(table.value, dtype=np.float64),
                        cur_weight,
                        ~_unp_f_pp,
                    )
                    _pp_f_scores = {
                        int(r_k): float(sc_k)
                        for r_k, sc_k in _tbs_f_pp.items()
                        if 0 <= int(r_k) < int(_unp_f_pp.size) and bool(_unp_f_pp[int(r_k)])
                    }
                    if not _pp_f_scores:
                        break
                    _cand_ord_f_pp = sorted(_pp_f_scores.keys(), key=lambda rk: _pp_f_scores[rk], reverse=True)
                    _h_fpp_csr = (
                        (res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr())
                        if (res.H is not None and issparse(res.H) and int(res.H.shape[0]) == int(cur_weight.size))
                        else None
                    )
                    _cd_fpp = compute_active_column_degrees(_h_fpp_csr, active_mask, cur_weight) if _h_fpp_csr is not None else None
                    _pick_f_pp = -1
                    for _lt_f in _cand_ord_f_pp[:8]:
                        if _h_fpp_csr is not None and _cd_fpp is not None:
                            _ok_c_f, _ = filter_batch_preserving_column_coverage(_h_fpp_csr, [_lt_f], _cd_fpp)
                            if not _ok_c_f:
                                continue
                            _ok_r_f, _ = filter_batch_preserving_structural_rank(
                                _h_fpp_csr,
                                active_mask,
                                cur_weight,
                                [_lt_f],
                                baseline_col_deg=_cd_fpp,
                            )
                            if not _ok_r_f:
                                continue
                        _pick_f_pp = int(_lt_f)
                        break
                    if _pick_f_pp < 0:
                        break
                    _w_fpp_save = float(cur_weight[_pick_f_pp])
                    _snap_fpp = self.snapshot_runtime_state()
                    _obj_fpp_cur = float(res.objective) if np.isfinite(res.objective) else np.inf
                    _rm_fpp_c = _w_fpp_save * (float(res.residual[_pick_f_pp]) ** 2)
                    _kept_fpp_cur = max(0.0, _obj_fpp_cur - _rm_fpp_c) if (np.isfinite(_obj_fpp_cur) and np.isfinite(_rm_fpp_c)) else _obj_fpp_cur
                    cur_weight[_pick_f_pp] = 0.0
                    active_mask[_pick_f_pp] = False
                    try:
                        _res_fpp = self.estimate(
                            x0=res.x.copy(),
                            observability=obs,
                            _weight_override=cur_weight,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=min(int(self.max_iter), 60),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if _res_fpp is not None and np.isfinite(_res_fpp.objective) and _res_fpp.x is not None and np.all(np.isfinite(_res_fpp.x)):
                            _res_fpp = self._apply_terminal_conservation_projection(_res_fpp, weight_override=cur_weight)
                    except BaseException:
                        cur_weight[_pick_f_pp] = _w_fpp_save
                        active_mask[_pick_f_pp] = True
                        self.restore_runtime_state(_snap_fpp)
                        raise
                    if (
                        _res_fpp is not None
                        and bool(_res_fpp.converged)
                        and np.isfinite(_res_fpp.objective)
                        and float(_res_fpp.objective) <= _kept_fpp_cur * 1.005 + 1.0e-6
                        and (
                            float(_res_fpp.objective) < _obj_fpp_cur * 0.995
                            or (_obj_fpp_cur - float(_res_fpp.objective)) >= max(16.0, 0.5 * (float(threshold_value) ** 2))
                        )
                    ):
                        _m_fpp = self.active_measurements[_pick_f_pp]
                        _act_tbl_fpp = getattr(self.active_measurements, "table", None)
                        _act_st_fpp = measurement_table_status_code(_act_tbl_fpp) if _act_tbl_fpp is not None else None
                        _all_tbl_fpp = getattr(self.measurements, "table", None)
                        _all_st_fpp = measurement_table_status_code(_all_tbl_fpp) if _all_tbl_fpp is not None else None
                        _orig_st_fpp = (
                            int(_act_st_fpp[_pick_f_pp])
                            if (_act_st_fpp is not None and _pick_f_pp < int(_act_st_fpp.size))
                            else int(getattr(_m_fpp, "status", MEAS_STATUS_NORMAL))
                        )
                        orig_status_by_row.setdefault(_pick_f_pp, _orig_st_fpp)
                        if id(_m_fpp) not in _saved_meas_item_flags:
                            _saved_meas_item_flags[id(_m_fpp)] = (
                                _m_fpp,
                                bool(getattr(_m_fpp, "valid", True)),
                                int(getattr(_m_fpp, "status", MEAS_STATUS_NORMAL)),
                            )
                        _m_fpp.valid = False
                        _m_fpp.status = MEAS_STATUS_REMOVED
                        removed_rows_set.add(_pick_f_pp)
                        if _act_tbl_fpp is not None and _pick_f_pp < int(_act_tbl_fpp.idx.size):
                            _act_tbl_fpp.valid[_pick_f_pp] = False
                            if _act_st_fpp is not None:
                                _act_st_fpp[_pick_f_pp] = MEAS_STATUS_REMOVED
                            if _all_tbl_fpp is not None:
                                _all_idx_fpp = np.asarray(_all_tbl_fpp.idx, dtype=np.int64)
                                _m_all_pos = np.flatnonzero(_all_idx_fpp == int(_act_tbl_fpp.idx[_pick_f_pp]))
                                for _ap_f in _m_all_pos.tolist():
                                    _all_tbl_fpp.valid[_ap_f] = False
                                    if _all_st_fpp is not None and _ap_f < int(_all_st_fpp.size):
                                        _all_st_fpp[_ap_f] = MEAS_STATUS_REMOVED
                        removed_items.append(
                            BadDataItem(
                                measurement=_m_fpp,
                                residual=float(res.residual[_pick_f_pp]),
                                normalized_residual=float(_pp_f_scores[_pick_f_pp]),
                                estimated_value=float(res.z_est[_pick_f_pp]) if (res.z_est is not None and _pick_f_pp < res.z_est.size) else float(_m_fpp.value),
                                measured_value=float(table.value[_pick_f_pp]),
                                row_pos=int(_pick_f_pp),
                            )
                        )
                        res = _res_fpp
                        need_identify = True
                    else:
                        cur_weight[_pick_f_pp] = _w_fpp_save
                        active_mask[_pick_f_pp] = True
                        self.restore_runtime_state(_snap_fpp)
                        break
            # 热力学第二定律严重倒挂（T_s < T_r - 5°C）终态事务性消缺闭环：
            # 对无换热器/无储热的常规供热网，清剿叶端/近零流高权供回水温度坏数据（可删直删，单度叶端保秩软重锚）
            if (
                res.converged
                and res.x is not None
                and np.all(np.isfinite(res.x))
                and res.residual is not None
                and int(res.residual.size) == int(cur_weight.size)
                and len(removed_items) < int(ext_total_cap)
                and table is not None
                and int(table.value.size) == int(cur_weight.size)
                and bool(getattr(self.network, "thermal", False))
            ):
                _tried_inv_rows_f: set = set()
                for _inv_f_pass in range(8):
                    if len(removed_items) >= int(ext_total_cap):
                        break
                    _inv_cands_f = self._find_terminal_ts_tr_inversion_bad_rows(
                        np.asarray(res.x, dtype=np.float64),
                        active_mask=active_mask,
                        weight_vec=cur_weight,
                        is_pseudo_mask=is_protected,
                        z_vec=np.asarray(table.value, dtype=np.float64),
                        min_inversion_c=5.0,
                    )
                    _inv_pick_f = None
                    for _ic_f in _inv_cands_f:
                        if int(_ic_f[0]) not in _tried_inv_rows_f and int(_ic_f[0]) not in reanchored_crit_rows_set:
                            _inv_pick_f = _ic_f
                            break
                    if _inv_pick_f is None:
                        break
                    _r_inv_f, _old_depth_f, _t_anc_f, _scol_inv_f, _nd_inv_f, _is_sup_inv_f = _inv_pick_f
                    _tried_inv_rows_f.add(_r_inv_f)
                    _h_inv_csr = (
                        (res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr())
                        if (res.H is not None and issparse(res.H) and int(res.H.shape[0]) == int(cur_weight.size))
                        else None
                    )
                    _can_del_inv_f = True
                    if _h_inv_csr is not None:
                        _cd_inv_f = compute_active_column_degrees(_h_inv_csr, active_mask, cur_weight)
                        _ok_c_inv, _ = filter_batch_preserving_column_coverage(_h_inv_csr, [_r_inv_f], _cd_inv_f)
                        if not _ok_c_inv:
                            _can_del_inv_f = False
                        else:
                            _ok_r_inv, _ = filter_batch_preserving_structural_rank(
                                _h_inv_csr,
                                active_mask,
                                cur_weight,
                                [_r_inv_f],
                                baseline_col_deg=_cd_inv_f,
                            )
                            if not _ok_r_inv:
                                _can_del_inv_f = False
                    _w_inv_save = float(cur_weight[_r_inv_f])
                    _z_inv_save = float(table.value[_r_inv_f])
                    _prot_inv_save = bool(is_protected[_r_inv_f])
                    _snap_inv_f = self.snapshot_runtime_state()
                    _obj_inv_cur = float(res.objective) if np.isfinite(res.objective) else np.inf
                    _rm_inv_c = _w_inv_save * (float(res.residual[_r_inv_f]) ** 2)
                    _kept_inv_cur = max(0.0, _obj_inv_cur - _rm_inv_c) if (np.isfinite(_obj_inv_cur) and np.isfinite(_rm_inv_c)) else _obj_inv_cur
                    _x_seed_inv_f = np.asarray(res.x, dtype=np.float64).copy()
                    if 0 <= _scol_inv_f < int(_x_seed_inv_f.size):
                        _x_seed_inv_f[_scol_inv_f] = float(_t_anc_f)
                    if _can_del_inv_f:
                        cur_weight[_r_inv_f] = 0.0
                        active_mask[_r_inv_f] = False
                    else:
                        cur_weight[_r_inv_f] = min(_w_inv_save, 1.0e-4)
                        table.value[_r_inv_f] = float(_t_anc_f)
                        self.active_measurements[_r_inv_f].value = float(_t_anc_f)
                        is_protected[_r_inv_f] = True
                    try:
                        _res_inv_f = self.estimate(
                            x0=_x_seed_inv_f,
                            observability=obs,
                            _weight_override=cur_weight,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=int(self.max_iter),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if _res_inv_f is not None and np.isfinite(_res_inv_f.objective) and _res_inv_f.x is not None and np.all(np.isfinite(_res_inv_f.x)):
                            _res_inv_f = self._apply_terminal_conservation_projection(_res_inv_f, weight_override=cur_weight)
                    except BaseException:
                        cur_weight[_r_inv_f] = _w_inv_save
                        active_mask[_r_inv_f] = True
                        table.value[_r_inv_f] = _z_inv_save
                        self.active_measurements[_r_inv_f].value = _z_inv_save
                        is_protected[_r_inv_f] = _prot_inv_save
                        self.restore_runtime_state(_snap_inv_f)
                        raise
                    _inv_accept_f = False
                    if (
                        _res_inv_f is not None
                        and bool(_res_inv_f.converged)
                        and _res_inv_f.x is not None
                        and np.all(np.isfinite(_res_inv_f.x))
                        and np.isfinite(_res_inv_f.objective)
                        and float(_res_inv_f.objective) <= _kept_inv_cur * 1.01 + 1.0e-4
                    ):
                        _sup_m_chk = self.network.supply_temperature_state_by_node
                        _ret_m_chk = self.network.return_temperature_state_by_node
                        _t_after_f = _res_inv_f.x[self.base_temperature : self.base_enthalpy]
                        _new_depth_f = float(_t_after_f[_ret_m_chk[_nd_inv_f]] - _t_after_f[_sup_m_chk[_nd_inv_f]])
                        if _new_depth_f <= max(2.0, 0.25 * _old_depth_f):
                            _inv_accept_f = True
                    if _inv_accept_f:
                        _m_inv_f = self.active_measurements[_r_inv_f]
                        _act_tbl_inv = getattr(self.active_measurements, "table", None)
                        _act_st_inv = measurement_table_status_code(_act_tbl_inv) if _act_tbl_inv is not None else None
                        _all_tbl_inv = getattr(self.measurements, "table", None)
                        _all_st_inv = measurement_table_status_code(_all_tbl_inv) if _all_tbl_inv is not None else None
                        _orig_st_inv = (
                            int(_act_st_inv[_r_inv_f])
                            if (_act_st_inv is not None and _r_inv_f < int(_act_st_inv.size))
                            else int(getattr(_m_inv_f, "status", MEAS_STATUS_NORMAL))
                        )
                        orig_status_by_row.setdefault(_r_inv_f, _orig_st_inv)
                        if id(_m_inv_f) not in _saved_meas_item_flags:
                            _saved_meas_item_flags[id(_m_inv_f)] = (
                                _m_inv_f,
                                bool(getattr(_m_inv_f, "valid", True)),
                                int(getattr(_m_inv_f, "status", MEAS_STATUS_NORMAL)),
                            )
                        if _can_del_inv_f:
                            _m_inv_f.valid = False
                            _m_inv_f.status = MEAS_STATUS_REMOVED
                            removed_rows_set.add(_r_inv_f)
                            if _act_tbl_inv is not None and _r_inv_f < int(_act_tbl_inv.idx.size):
                                _act_tbl_inv.valid[_r_inv_f] = False
                                if _act_st_inv is not None:
                                    _act_st_inv[_r_inv_f] = MEAS_STATUS_REMOVED
                                if _all_tbl_inv is not None:
                                    _all_idx_inv = np.asarray(_all_tbl_inv.idx, dtype=np.int64)
                                    for _ap_inv in np.flatnonzero(_all_idx_inv == int(_act_tbl_inv.idx[_r_inv_f])).tolist():
                                        _all_tbl_inv.valid[_ap_inv] = False
                                        if _all_st_inv is not None and _ap_inv < int(_all_st_inv.size):
                                            _all_st_inv[_ap_inv] = MEAS_STATUS_REMOVED
                        else:
                            reanchored_crit_rows_set.add(_r_inv_f)
                            tried_reanchor_crit_rows_set.add(_r_inv_f)
                            _m_inv_f.status = MEAS_STATUS_PSEUDO
                            if _act_tbl_inv is not None and _r_inv_f < int(_act_tbl_inv.idx.size):
                                self._fluid_reanchored_pseudo_ids.add(int(_act_tbl_inv.idx[_r_inv_f]))
                                if _act_st_inv is not None:
                                    _act_st_inv[_r_inv_f] = MEAS_STATUS_PSEUDO
                        removed_items.append(
                            BadDataItem(
                                measurement=_m_inv_f,
                                residual=float(_z_inv_save - float(_t_anc_f)),
                                normalized_residual=float(max(float(threshold_value) + 1.0, abs(_z_inv_save - float(_t_anc_f)) * math.sqrt(max(_w_inv_save, 1.0e-12)))),
                                estimated_value=float(_res_inv_f.z_est[_r_inv_f]) if (_res_inv_f.z_est is not None and _r_inv_f < _res_inv_f.z_est.size) else float(_t_anc_f),
                                measured_value=float(_z_inv_save),
                                row_pos=int(_r_inv_f),
                            )
                        )
                        res = _res_inv_f
                        need_identify = True
                    else:
                        cur_weight[_r_inv_f] = _w_inv_save
                        active_mask[_r_inv_f] = True
                        table.value[_r_inv_f] = _z_inv_save
                        self.active_measurements[_r_inv_f].value = _z_inv_save
                        is_protected[_r_inv_f] = _prot_inv_save
                        self.restore_runtime_state(_snap_inv_f)
            # 单流体 Post-BDR Lost-Anchor 保秩补锚闭环（与多能 multi_energy_se.py 严格对称）：
            # 若 BDR 剔除临界压表或流向翻转导致热/焓迎风导数归零，使终态暴露出真实结构缺秩（observable=False），
            # 为缺秩弱列按“1) 复用已删槽位+安全平启动先验; 2) 动态追加极弱保秩伪量测”两级补锚，
            # 在完整事务快照保护下无截断精算 + 终端投影，仅当满秩且收敛才提交，否则严格原子回滚。
            if (
                res is not None
                and res.observability is not None
                and not bool(res.observability.observable)
                and res.H is not None
                and res.x is not None
                and np.all(np.isfinite(res.x))
                and np.isfinite(float(getattr(res, "objective", np.nan)))
            ):
                _f_rk_obs = res.observability
                _f_rk_def = max(1, int(getattr(_f_rk_obs, "deficiency", 0) or (int(self.state_count) - int(_f_rk_obs.rank))))
                _f_rk_weak_cols: List[int] = []
                # 1) 扫描有效雅可比精确零列
                _f_rk_act_rows = np.isfinite(cur_weight) & (cur_weight > 0.0)
                if np.any(_f_rk_act_rows):
                    _f_rk_H_act = (res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr())[_f_rk_act_rows]
                    _f_rk_col_abs = np.asarray(np.abs(_f_rk_H_act).sum(axis=0), dtype=np.float64).ravel()
                    for _zc_f in np.flatnonzero((~np.isfinite(_f_rk_col_abs)) | (_f_rk_col_abs <= 1.0e-12)).tolist():
                        _f_rk_weak_cols.append(int(_zc_f))
                # 2) 按 deficiency 与升序列范数提取弱状态列（weak_states 按列范数升序排列，越小越弱，绝不反选强列）
                for _wi_f, _w_it_f in enumerate(getattr(_f_rk_obs, "weak_states", ()) or ()):
                    if isinstance(_w_it_f, (list, tuple)) and len(_w_it_f) >= 2:
                        _wc_f = int(_w_it_f[0])
                        _ws_f = abs(float(_w_it_f[1]))
                        if _wi_f >= _f_rk_def + 2 and _ws_f >= 1.0e-6:
                            continue
                    else:
                        if _wi_f >= _f_rk_def + 2:
                            continue
                        _wc_f = int(_w_it_f)
                    if 0 <= _wc_f < int(self.state_count) and _wc_f not in _f_rk_weak_cols:
                        _f_rk_weak_cols.append(_wc_f)
                # 压势列优先于被动流量/温度/比焓列，确保优先固定单端/孤岛压力参考
                _f_rk_weak_cols.sort(key=lambda c_i: (0 if c_i < int(self.n_potential) else 1, c_i))
                if _f_rk_weak_cols:
                    _f_rk_snap = self.snapshot_runtime_state()
                    _f_rk_w_snap = cur_weight.copy()
                    _f_rk_act_snap = active_mask.copy()
                    _f_rk_prot_snap = is_protected.copy()
                    _f_rk_n_all_before = len(self.measurements)
                    _f_rk_n_act_before = len(self.active_measurements)
                    _f_rk_act_tbl_b = getattr(self.active_measurements, "table", None)
                    _f_rk_all_tbl_b = getattr(self.measurements, "table", None)
                    _f_rk_val_patch: Dict[int, float] = {}
                    _f_rk_st_patch: Dict[int, int] = {}
                    _f_rk_added_pseudos: List[Measurement] = []
                    _f_rk_reanchored_rows: List[int] = []
                    _f_rk_adopted = False
                    try:
                        # 一级：尝试复用本轮被 BDR 删除的槽位（以平启动先验+极弱保秩权重锚，绝不复原坏数据值）
                        _f_rk_x_flat = self.initial_state(flat_start=True)
                        _f_rk_z_flat = self.evaluate(_f_rk_x_flat)
                        _f_rk_H_flat = self.jacobian_sparse(_f_rk_x_flat).tocsr()
                        _f_rk_covered: set = set()
                        _f_rk_rem_pool = sorted(
                            int(rp_i)
                            for rp_i in removed_rows_set
                            if 0 <= int(rp_i) < int(cur_weight.size)
                            and float(base_weight[int(rp_i)]) > 0.0
                        )
                        for _wc_t in _f_rk_weak_cols:
                            if len(_f_rk_covered) >= _f_rk_def or _wc_t in _f_rk_covered:
                                continue
                            _best_rp = -1
                            _best_hv = 0.0
                            for _rp_c in _f_rk_rem_pool:
                                if _rp_c in _f_rk_reanchored_rows:
                                    continue
                                _hv_c = abs(float(_f_rk_H_flat[_rp_c, _wc_t]))
                                if _hv_c > _best_hv + 1.0e-12:
                                    _best_hv = _hv_c
                                    _best_rp = _rp_c
                            if _best_rp >= 0:
                                _z_pr = float(_f_rk_z_flat[_best_rp]) if np.isfinite(_f_rk_z_flat[_best_rp]) else 0.0
                                if _f_rk_act_tbl_b is not None and _best_rp < int(_f_rk_act_tbl_b.value.size):
                                    _f_rk_val_patch[_best_rp] = float(_f_rk_act_tbl_b.value[_best_rp])
                                    _f_rk_act_tbl_b.value[_best_rp] = _z_pr
                                    _f_rk_act_tbl_b.valid[_best_rp] = True
                                    if getattr(_f_rk_act_tbl_b, "status_code", None) is not None:
                                        _f_rk_st_patch[_best_rp] = int(_f_rk_act_tbl_b.status_code[_best_rp])
                                        _f_rk_act_tbl_b.status_code[_best_rp] = MEAS_STATUS_PSEUDO
                                _m_rk_f = self.active_measurements[_best_rp]
                                if id(_m_rk_f) not in _saved_meas_item_vals:
                                    _saved_meas_item_vals[id(_m_rk_f)] = (_m_rk_f, float(_m_rk_f.value))
                                _m_rk_f.value = _z_pr
                                cur_weight[_best_rp] = 1.0e-4
                                active_mask[_best_rp] = True
                                is_protected[_best_rp] = True
                                _f_rk_reanchored_rows.append(_best_rp)
                                _f_rk_covered.add(_wc_t)
                        # 二级：若已删槽位未覆盖全部缺秩列（如流向翻转新暴露的原始无压表节点），直接构造极弱保秩伪量测
                        _f_rk_rem_need = max(0, _f_rk_def - len(_f_rk_covered))
                        if _f_rk_rem_need > 0:
                            _f_rk_ex_names = {
                                (str(it_m.device_type), str(it_m.device_name), str(it_m.meas_type))
                                for it_m in self.active_measurements
                            }
                            _f_rk_next_idx = (
                                (int(np.max(_f_rk_all_tbl_b.idx)) + 1)
                                if (_f_rk_all_tbl_b is not None and int(_f_rk_all_tbl_b.idx.size) > 0)
                                else (max((int(it_m.idx) for it_m in self.measurements), default=0) + 1)
                            )
                            if _f_rk_act_tbl_b is not None and int(_f_rk_act_tbl_b.idx.size) > 0:
                                _f_rk_next_idx = max(_f_rk_next_idx, int(np.max(_f_rk_act_tbl_b.idx)) + 1)
                            _p_pr_rk, _ts_pr_rk, _tr_pr_rk, _h_pr_rk = self._propagate_measured_node_priors()
                            _t_spec_rk = None
                            if bool(getattr(self.network, "thermal", False)):
                                _t_spec_rk = {}
                                for _pt_rk in range(len(self.network.nodes)):
                                    _ss_rk = int(self.network.supply_temperature_state_by_node[_pt_rk])
                                    if self.network.node_explicit_return[_pt_rk]:
                                        _tv_rk = float(_ts_pr_rk[_pt_rk]) if _ts_pr_rk is not None else float(self.network.node_temperature[_pt_rk])
                                        _t_spec_rk.setdefault(_ss_rk, ("TEMPERATURE", _pt_rk, _tv_rk))
                                    else:
                                        _tsv_rk = float(_ts_pr_rk[_pt_rk]) if _ts_pr_rk is not None else float(self.network.node_supply_temperature[_pt_rk])
                                        _trv_rk = float(_tr_pr_rk[_pt_rk]) if _tr_pr_rk is not None else float(self.network.node_return_temperature[_pt_rk])
                                        _t_spec_rk.setdefault(_ss_rk, ("T_SUPPLY", _pt_rk, _tsv_rk))
                                        _rs_rk = int(self.network.return_temperature_state_by_node[_pt_rk])
                                        _t_spec_rk.setdefault(_rs_rk, ("T_RETURN", _pt_rk, _trv_rk))
                            for _wc_t in _f_rk_weak_cols:
                                if len(_f_rk_added_pseudos) >= _f_rk_rem_need or _wc_t in _f_rk_covered:
                                    continue
                                _cand_p = self._build_pseudo_measurement_for_state_col(
                                    int(_wc_t),
                                    _f_rk_next_idx,
                                    _f_rk_ex_names,
                                    temp_state_to_spec=_t_spec_rk,
                                    pressure_priors=_p_pr_rk,
                                    enthalpy_priors=_h_pr_rk,
                                )
                                if _cand_p is None:
                                    continue
                                _cand_p.weight = min(float(_cand_p.weight), 1.0e-4)
                                _f_rk_ex_names.add((str(_cand_p.device_type), str(_cand_p.device_name), str(_cand_p.meas_type)))
                                _f_rk_added_pseudos.append(_cand_p)
                                _f_rk_next_idx += 1
                                _f_rk_covered.add(_wc_t)
                        if _f_rk_reanchored_rows or _f_rk_added_pseudos:
                            if _f_rk_added_pseudos:
                                _n_add_f = len(_f_rk_added_pseudos)
                                _add_tbl_f = measurement_table_from_measurements(_f_rk_added_pseudos)
                                if _f_rk_all_tbl_b is not None:
                                    _n_all_b_f = int(_f_rk_all_tbl_b.idx.size)
                                    _new_all_tbl_f = concat_measurement_tables(_f_rk_all_tbl_b, _add_tbl_f)
                                    _old_pf_f = getattr(_f_rk_all_tbl_b, "prefilter_reason", None)
                                    if _old_pf_f is not None and int(np.asarray(_old_pf_f).size) == _n_all_b_f:
                                        _new_all_tbl_f.prefilter_reason = np.concatenate(
                                            (np.asarray(_old_pf_f, dtype=object), np.full(_n_add_f, "", dtype=object))
                                        )
                                    self.measurements = TableBackedMeasurementList(
                                        _new_all_tbl_f,
                                        normalized=bool(getattr(_saved_all_meas_obj_f, "normalized", False)),
                                    )
                                    if self._active_source_rows_fast is not None:
                                        self._active_source_rows_fast = np.concatenate(
                                            (
                                                np.asarray(self._active_source_rows_fast, dtype=np.int64),
                                                np.arange(_n_all_b_f, _n_all_b_f + _n_add_f, dtype=np.int64),
                                            )
                                        )
                                else:
                                    self.measurements = list(_saved_all_meas_obj_f) + list(_f_rk_added_pseudos)
                                if _f_rk_act_tbl_b is not None:
                                    _new_act_tbl_f = concat_measurement_tables(_f_rk_act_tbl_b, _add_tbl_f)
                                    self.active_measurements = TableBackedMeasurementList(
                                        _new_act_tbl_f,
                                        normalized=bool(getattr(_saved_act_meas_obj_f, "normalized", False)),
                                    )
                                else:
                                    self.active_measurements = list(_saved_act_meas_obj_f) + list(_f_rk_added_pseudos)
                                _f_rk_list_mutated = True
                                self._rebuild_measurement_groups()
                                _w_add_f = np.asarray([float(m_p.weight) for m_p in _f_rk_added_pseudos], dtype=np.float64)
                                _w_rk_try = np.concatenate([cur_weight, _w_add_f])
                            else:
                                _w_rk_try = cur_weight.copy()
                            _x0_f_rk = res.x.copy()
                            for _wc_t in _f_rk_covered:
                                if 0 <= int(_wc_t) < _x0_f_rk.size and float(abs(_x0_f_rk[int(_wc_t)])) <= 1.0e-9 * max(float(abs(_f_rk_x_flat[int(_wc_t)])), 1.0):
                                    _x0_f_rk[int(_wc_t)] = float(_f_rk_x_flat[int(_wc_t)])
                            _res_f_rk = self.estimate(
                                x0=_x0_f_rk,
                                observability=None,
                                _weight_override=_w_rk_try,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=None,
                                _skip_terminal_alm=True,
                                _allow_bdr_inexact_stop=False,
                            )
                            if (
                                _res_f_rk is not None
                                and _res_f_rk.x is not None
                                and np.all(np.isfinite(_res_f_rk.x))
                                and np.isfinite(float(getattr(_res_f_rk, "objective", np.nan)))
                            ):
                                _res_f_rk = self._apply_terminal_conservation_projection(
                                    _res_f_rk,
                                    weight_override=_w_rk_try,
                                )
                            if (
                                _res_f_rk is not None
                                and bool(_res_f_rk.converged)
                                and _res_f_rk.observability is not None
                                and bool(_res_f_rk.observability.observable)
                            ):
                                res = _res_f_rk
                                self.observability = res.observability
                                cur_weight = _w_rk_try
                                if _f_rk_added_pseudos:
                                    _n_add_f = len(_f_rk_added_pseudos)
                                    active_mask = np.concatenate([active_mask, np.ones(_n_add_f, dtype=bool)])
                                    is_protected = np.concatenate([is_protected, np.ones(_n_add_f, dtype=bool)])
                                need_identify = True
                                _f_rk_adopted = True
                    except Exception:
                        _f_rk_adopted = False
                    if not _f_rk_adopted:
                        for _rp_k, _old_v in _f_rk_val_patch.items():
                            if _f_rk_act_tbl_b is not None and _rp_k < int(_f_rk_act_tbl_b.value.size):
                                _f_rk_act_tbl_b.value[_rp_k] = _old_v
                                _f_rk_act_tbl_b.valid[_rp_k] = False
                                if _rp_k in _f_rk_st_patch and getattr(_f_rk_act_tbl_b, "status_code", None) is not None:
                                    _f_rk_act_tbl_b.status_code[_rp_k] = _f_rk_st_patch[_rp_k]
                            if _rp_k < len(_saved_act_meas_obj_f):
                                _saved_act_meas_obj_f[_rp_k].value = _old_v
                        if _f_rk_list_mutated:
                            self.measurements = _saved_all_meas_obj_f
                            self.active_measurements = _saved_act_meas_obj_f
                            if _saved_act_src_rows_f is not None:
                                self._active_source_rows_fast = _saved_act_src_rows_f.copy()
                            _f_rk_list_mutated = False
                            self._rebuild_measurement_groups()
                        cur_weight[:] = _f_rk_w_snap
                        active_mask[:] = _f_rk_act_snap
                        is_protected[:] = _f_rk_prot_snap
                        self.restore_runtime_state(_f_rk_snap)
            self.bad_data = removed_items
            if need_identify:
                self.identify_bad_data(res, threshold=threshold_value, weight_override=cur_weight)
            # 在 finally 还原共享量测表与容器引用前，将最终生效的 valid/status_code/weight 及全量预过滤表独立快照至 res
            _cur_act_tbl_f = getattr(self.active_measurements, "table", None)
            _cur_all_tbl_f = getattr(self.measurements, "table", None)
            res_tbl_f = getattr(res, "measurement_table", None)
            if res_tbl_f is not None and _cur_act_tbl_f is not None and int(res_tbl_f.idx.size) == int(_cur_act_tbl_f.idx.size):
                if res_tbl_f is _cur_act_tbl_f:
                    res_tbl_f = measurement_table_take(_cur_act_tbl_f, np.arange(int(_cur_act_tbl_f.idx.size), dtype=np.int64))
                    res.measurement_table = res_tbl_f
                else:
                    res_tbl_f.valid = np.asarray(_cur_act_tbl_f.valid, dtype=bool).copy()
                    if getattr(_cur_act_tbl_f, "value", None) is not None:
                        res_tbl_f.value = np.asarray(_cur_act_tbl_f.value, dtype=np.float64).copy()
                    if getattr(_cur_act_tbl_f, "status_code", None) is not None:
                        res_tbl_f.status_code = np.asarray(_cur_act_tbl_f.status_code, dtype=np.int16).copy()
                if cur_weight.size == int(res_tbl_f.idx.size):
                    res_tbl_f.weight = np.asarray(cur_weight, dtype=np.float64).copy()
            if _f_rk_list_mutated and _cur_all_tbl_f is not None:
                res._all_measurement_table_snapshot = _cur_all_tbl_f
                if self._active_source_rows_fast is not None:
                    res._active_source_rows_snapshot = np.asarray(self._active_source_rows_fast, dtype=np.int64).copy()
            self.bad_data = removed_items
            self.result = res
            if res.converged and res.x is not None and np.all(np.isfinite(res.x)):
                self._write_back_state(res.x)
            return res, removed_items
        finally:
            if _f_rk_list_mutated:
                self.measurements = _saved_all_meas_obj_f
                self.active_measurements = _saved_act_meas_obj_f
                if _saved_act_src_rows_f is not None:
                    self._active_source_rows_fast = _saved_act_src_rows_f.copy()
                self._rebuild_measurement_groups()
            if _act_tbl_snap_f is not None:
                if _saved_act_valid_f is not None and int(_act_tbl_snap_f.valid.size) == int(_saved_act_valid_f.size):
                    _act_tbl_snap_f.valid[:] = _saved_act_valid_f
                if _saved_act_val_f is not None and getattr(_act_tbl_snap_f, "value", None) is not None and int(_act_tbl_snap_f.value.size) == int(_saved_act_val_f.size):
                    _act_tbl_snap_f.value[:] = _saved_act_val_f
                if not _had_act_st_f:
                    _act_tbl_snap_f.status_code = None
                elif _saved_act_st_f is not None and getattr(_act_tbl_snap_f, "status_code", None) is not None and int(_act_tbl_snap_f.status_code.size) == int(_saved_act_st_f.size):
                    _act_tbl_snap_f.status_code[:] = _saved_act_st_f
            if _all_tbl_snap_f is not None:
                if _saved_all_valid_f is not None and int(_all_tbl_snap_f.valid.size) == int(_saved_all_valid_f.size):
                    _all_tbl_snap_f.valid[:] = _saved_all_valid_f
                if not _had_all_st_f:
                    _all_tbl_snap_f.status_code = None
                elif _saved_all_st_f is not None and getattr(_all_tbl_snap_f, "status_code", None) is not None and int(_all_tbl_snap_f.status_code.size) == int(_saved_all_st_f.size):
                    _all_tbl_snap_f.status_code[:] = _saved_all_st_f
            for _m_obj_s, _m_val_s, _m_st_s in _saved_meas_item_flags.values():
                _m_obj_s.valid = _m_val_s
                _m_obj_s.status = _m_st_s
            for _m_obj_v, _m_num_v in _saved_meas_item_vals.values():
                _m_obj_v.value = _m_num_v
            self._suppress_write_back_depth = max(0, int(getattr(self, "_suppress_write_back_depth", 1)) - 1)
            self.verbose = prev_verbose

    def build_se_result(self, result: Optional[EstimateResult] = None) -> SEResult:
        result = result or self.result
        if result is None:
            raise RuntimeError("state estimation has not run")
        all_tbl_b = getattr(result, "_all_measurement_table_snapshot", None) or getattr(self.measurements, "table", None)
        pf_reasons_b = getattr(all_tbl_b, "prefilter_reason", None) if all_tbl_b is not None else None
        act_src_rows_b = getattr(result, "_active_source_rows_snapshot", None)
        if act_src_rows_b is None:
            act_src_rows_b = self._active_source_rows_fast
        if (
            all_tbl_b is not None
            and result.measurement_table is not None
            and pf_reasons_b is not None
            and act_src_rows_b is not None
            and not self.prefiltered_measurements
            and int(self._prefiltered_count_fast) > 0
        ):
            self.se_result = build_seresult_full_from_table(
                result,
                bad_items=self.bad_data,
                normalized_residual=self.normalized_residual,
                all_measurement_table=all_tbl_b,
                active_source_rows=act_src_rows_b,
                prefilter_reasons=pf_reasons_b,
            )
        else:
            self.se_result = SEResult.from_estimate_result(
                result,
                bad_items=self.bad_data,
                normalized_residual=self.normalized_residual,
                prefiltered_measurements=self.prefiltered_measurements,
                all_measurements=self.measurements,
            )
        fast_pf_cnt = int(self._prefiltered_count_fast)
        if fast_pf_cnt > int(self.se_result.statistics.prefiltered_measurement_count):
            self.se_result.statistics.prefiltered_measurement_count = fast_pf_cnt
        return self.se_result

    def run(
        self,
        *,
        remove_bad_data: bool = False,
        bad_threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: Optional[bool] = None,
    ) -> int:
        if not self.prepared:
            self.prepare()
        if remove_bad_data:
            result, _removed = self.estimate_with_bad_data_removal(
                threshold=bad_threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
            )
            self.build_se_result(result)
            return 0 if result.converged else 1
        observability = self.analyze_observability(add_pseudo=True)
        result = self.estimate(observability=observability)
        self.identify_bad_data(result, threshold=bad_threshold)
        self.build_se_result(result)
        return 0 if result.converged else 1

    def snapshot_runtime_state(self) -> Dict[str, Any]:
        """事务性快照混合列式 5 掩码与线性因子缓存，供试算失败时原子回滚。"""
        mask_keys = (
            "_frozen_restore_mask",
            "_pipe_law_cliff_guard",
            "_pipe_law_scale",
            "_mixed_q_deriv",
            "_pipe_law_secant_q",
        )
        factor_keys = (
            "_last_factor_snapshot",
            "_last_aat_solver",
            "_last_aat_solver_entry",
            "_last_estimate_aat_runtime",
            "_last_linear_factor",
            "_last_linear_factor_entry",
            "_cur_solve_iter",
            "result",
        )
        snap: Dict[str, Any] = {}
        for ak in mask_keys:
            v = getattr(self, ak, None)
            snap[ak] = None if v is None else v.copy()
        for fk in factor_keys:
            if fk == "_cur_solve_iter":
                raw_ci = getattr(self, fk, 99)
                snap[fk] = 99 if raw_ci is None else int(raw_ci)
            else:
                snap[fk] = getattr(self, fk, None)
        return snap

    def restore_runtime_state(self, snap: Optional[Dict[str, Any]]) -> None:
        """原子恢复 ``snapshot_runtime_state`` 保存的掩码与线性因子缓存。"""
        if not isinstance(snap, dict):
            return
        cur_aat = self._last_aat_solver
        for ak in (
            "_frozen_restore_mask",
            "_pipe_law_cliff_guard",
            "_pipe_law_scale",
            "_mixed_q_deriv",
            "_pipe_law_secant_q",
        ):
            if ak in snap:
                v = snap[ak]
                setattr(self, ak, None if v is None else v.copy())
        for fk in (
            "_last_factor_snapshot",
            "_last_aat_solver",
            "_last_aat_solver_entry",
            "_last_estimate_aat_runtime",
            "_last_linear_factor",
            "_last_linear_factor_entry",
            "_cur_solve_iter",
            "result",
        ):
            if fk in snap:
                if fk == "_cur_solve_iter":
                    setattr(self, fk, 99 if snap[fk] is None else int(snap[fk]))
                else:
                    setattr(self, fk, snap[fk])
        # 回滚任意掩码/尺度状态时无条件清空同状态物理缓存，防止 ABA 碰撞与脏状态复用
        self._invalidate_phys_eval_cache()
        # 若试算期间复用了同一个可变 _last_aat_solver 实例并原位改写了底层因子，清空因子缓存防脏因子复用
        snap_aat = snap.get("_last_aat_solver", None)
        if snap_aat is not None and snap_aat is cur_aat and hasattr(snap_aat, "invalidate_cached_factor"):
            try:
                snap_aat.invalidate_cached_factor()
            except Exception:
                pass
            self._last_factor_snapshot = None
            self._last_linear_factor = None
            self._last_linear_factor_entry = None

    def _write_back_state(self, x: np.ndarray) -> None:
        if x is None:
            return
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0 or not np.all(np.isfinite(x)):
            return
        net = self.network
        pressure = np.maximum(x[: self.n_potential], 1e-12) ** (1.0 / net.potential_power)
        temperature_state = (
            x[self.base_temperature : self.base_enthalpy] if net.thermal else None
        )
        if hasattr(net, "node_pressure") and len(net.node_pressure) == len(net.nodes):
            net.node_pressure[:] = pressure
        steam_h = x[self.base_enthalpy : self.base_enthalpy + len(net.nodes)] if net.steam else None
        steam_t = self._steam_temperature(steam_h) if (steam_h is not None and steam_h.size) else None
        if net.thermal and temperature_state is not None:
            if hasattr(net, "initial_temperature_state") and len(net.initial_temperature_state) == len(temperature_state):
                net.initial_temperature_state[:] = temperature_state
            ts_all = temperature_state[net.supply_temperature_state_by_node]
            tr_all = temperature_state[net.return_temperature_state_by_node]
            if hasattr(net, "node_supply_temperature") and len(net.node_supply_temperature) == len(net.nodes):
                net.node_supply_temperature[:] = ts_all
            if hasattr(net, "node_return_temperature") and len(net.node_return_temperature) == len(net.nodes):
                net.node_return_temperature[:] = tr_all
            if hasattr(net, "node_temperature") and len(net.node_temperature) == len(net.nodes):
                exp_ret = np.asarray(net.node_explicit_return, dtype=bool)
                if exp_ret.size == len(net.nodes) and np.any(exp_ret):
                    net.node_temperature[exp_ret] = ts_all[exp_ret]
            for pos, node in enumerate(net.nodes):
                node.pressure = float(pressure[pos])
                ts_v = float(ts_all[pos])
                node.supply_temperature = ts_v
                node.return_temperature = float(tr_all[pos])
                if net.node_explicit_return[pos]:
                    node.temperature = ts_v
        elif net.steam and steam_h is not None and steam_t is not None:
            if hasattr(net, "node_enthalpy") and len(net.node_enthalpy) == len(net.nodes):
                net.node_enthalpy[:] = steam_h
            if hasattr(net, "node_temperature") and len(net.node_temperature) == len(net.nodes):
                net.node_temperature[:] = steam_t
            for pos, node in enumerate(net.nodes):
                node.pressure = float(pressure[pos])
                node.enthalpy = float(steam_h[pos])
                node.temperature = float(steam_t[pos])
        else:
            for pos, node in enumerate(net.nodes):
                node.pressure = float(pressure[pos])
        self._cached_state_bounds = None
        try:
            _, edge_flows, _ = self._flow_state_arrays(x, need_derivative=False)
            if edge_flows is not None and len(edge_flows) == len(net.edges):
                for e_pos, edge in enumerate(net.edges):
                    edge.flow = float(edge_flows[e_pos])
        except Exception:
            pass


def print_fluid_se_result(estimator: FluidStateEstimator, rc: int) -> None:
    result = estimator.result
    if result is None:
        print(f"{estimator.network.prefix} state estimation did not run")
        return
    obs = result.observability
    print(f"{estimator.network.prefix} state estimation: {'converged' if rc == 0 else 'not converged'}")
    print(
        f"  states={obs.state_count}, measurements={obs.measurement_count}, rank={obs.rank}, "
        f"pseudo={estimator.se_result.statistics.pseudo_measurement_count}"
    )
    print(
        f"  iterations={result.iterations}, objective={result.objective:.6e}, "
        f"residual={result.residual_inf:.6e}, bad_data={len(estimator.bad_data)}"
    )


def run_fluid_cli(
    *,
    description: str,
    estimator_cls: type[FluidStateEstimator],
    loader_fn,
    default_case: Optional[Path | str],
    default_meas: Optional[Path | str],
    argv=None,
) -> int:
    """统一执行气/热/氢/水/汽流体状态估计命令行入口。"""
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "case",
        nargs="?" if default_case is not None else None,
        default=(str(default_case) if default_case is not None else None),
    )
    parser.add_argument(
        "--meas",
        required=(default_meas is None),
        default=(str(default_meas) if default_meas is not None else None),
    )
    parser.add_argument("--flat-start", action="store_true")
    parser.add_argument("--tol", type=float)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--result-e")
    args = parser.parse_args(argv)
    estimator = estimator_cls(
        loader_fn(args.case),
        args.meas,
        flat_start=args.flat_start,
        tol=args.tol,
        max_iter=args.max_iter,
        verbose=args.verbose,
    )
    rc = estimator.run()
    print_fluid_se_result(estimator, rc)
    if args.result_e:
        estimator.se_result.write_e_file(args.result_e)
    return rc
