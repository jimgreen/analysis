import argparse
import contextlib
import copy
import io
import math
import os
import sys
import time
import warnings
from itertools import repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, diags, hstack as sp_hstack, issparse
from scipy.sparse.csgraph import connected_components as sp_connected_components
from scipy.sparse.csgraph import maximum_bipartite_matching as sp_maximum_bipartite_matching


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ac_lf import (
    ACPowerFlowCalc,
    matpower_branch_stamp_vectorized,
    matpower_transformer_stamp_vectorized,
    three_winding_transformer_stamp_vectorized,
)
from lfcore.common import (
    ac_small_impedance_branch_mask,
    ac_small_impedance_transformer_mask,
    select_safe_zero_impedance_edges,
)
from ac_model import ACPowerNetwork
from ac_array_model import (
    ACAC_COLS,
    ACAC_SIDE_CONTROL_CODE,
    BRANCH_COLS,
    BUS_COLS,
    CTRL_PV,
    CTRL_SLACK,
    GEN_COLS,
    LOAD_COLS,
    BREAK_COLS,
    SHUNT_B,
    SHUNT_COLS,
    SHUNT_Q,
    SHUNT_V,
    SHUNT_Z,
    SWITCH_COLS,
    THREE_WINDING_TRANSFORMER_COLS,
    TRANSFORMER_COLS,
    ZERO_BRANCH_COLS,
    sanitize_ac_voltage_setpoints,
)
from model.ppc_topology import build_ac_ppc_with_topology_from_e_file, ensure_ac_ppc_topology
from model.meas_array_model import (
    MEAS_COLS,
    attach_device_pos_from_name_arrays,
    build_meas_ppc_from_e_file,
    copy_meas_ppc,
    measurement_table_from_meas_ppc,
)
from model.meas_type import (
    DEVICE_TYPE_CODES,
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACTransformer,
    DEVICE_TYPE_ACThreeWindingTransformer,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACZeroBranch,
    DEVICE_TYPE_ACZeroBranchConstraint,
    DEVICE_TYPE_ACPowerBalance,
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACBreakConstraint,
    DEVICE_TYPE_ACSwitch,
    DEVICE_TYPE_ACACConverter,
    MEAS_TYPE_CODES,
    MEAS_TYPE_AC_ANGLE_IGNORED,
    MEAS_TYPE_V,
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_Q_FROM,
    MEAS_TYPE_V_FROM,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_Q_TO,
    MEAS_TYPE_V_TO,
    MEAS_TYPE_I_TO,
    MEAS_TYPE_P_THIRD,
    MEAS_TYPE_Q_THIRD,
    MEAS_TYPE_V_AC,
    MEAS_TYPE_V_THIRD,
    MEAS_TYPE_I_THIRD,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_Q_LOAD,
    MEAS_TYPE_V_LOAD,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_Q_GEN,
    MEAS_TYPE_V_GEN,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_P_BALANCE,
    MEAS_TYPE_Q_BALANCE,
    MEAS_TYPE_P_LOSS_BALANCE,
)
from algorithm_parameters import (
    DEFAULT_SE_PARAMETER_FILE,
    StateEstimationParameters,
    load_se_parameters,
    resolve_effective_pseudo_cap,
)
from paths import measurement_file, model_file
from model.meas_model import (
    BadDataItem,
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    EstimateResult,
    Measurement,
    MeasurementList,
    MeasurementTable,
    MeasurementTableView,
    ObservabilityResult,
    enrich_observability_transparency,
    measurement_from_table_row,
    populate_bad_data_device_names,
    measurement_table_from_measurements,
    measurement_table_status_code,
    print_iteration as _print_iteration,
    print_iteration_header as _print_iteration_header,
)
from secore.se_bdr_engine import (
    WoodburyAnchorState,
    apply_electric_bdr_screen_outcome,
    check_electric_removal_singularity,
    collect_kkt_boundary_certificate_candidates,
    compute_electric_fast_row_thresholds,
    electric_single_reject_limit,
    ensure_usable_aat_solver,
    extract_electric_bdr_factor,
    finalize_masked_electric_result,
    prioritize_electric_bdr_candidates,
    refresh_electric_bdr_exact_factor,
    remap_bad_items_for_sliced_result,
    resolve_electric_batch_rejection_split,
    resolve_electric_bdr_caps,
    restore_electric_bdr_runtime,
    run_electric_bdr_final_restart,
    run_electric_identify_bad_data,
    run_electric_secant_convexification,
    run_electric_terminal_alm_projection,
    run_initial_electric_bad_data_screen,
    run_initial_robust_warmup_stage,
    run_post_bdr_re_inclusion_stage,
    run_terminal_huber_fallback_stage,
    snapshot_electric_bdr_runtime,
    try_current_magnitude_homotopy_escape,
)
from secore.se_math import (
    AndersonAccelerator,
    NielsenTrustRegionController,
    clean_sparse_explicit_zeros,
    projected_box_kkt_residual,
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    SEScaleProfile,
    SparseJacobianBuilder,
    sparse_col_sq_sum,
    sparse_row_sq_sum,
    apply_ac_jacobian_potential_to_flow_envelope,
    build_ac_branch_current_curvature_columns,
    build_canonical_csc_fast,
    build_converter_current_curvature_columns,
    build_electric_measurement_group_ids,
    build_normal_equations,
    build_switch_current_curvature_columns,
    fast_csc_hstack_many,
    fast_csc_hstack_pair,
    make_weakref_or_none,
    obj_id_key,
    pad_curvature_columns_to_slots,
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    cholmod_lower_csc_available,
    clone_csr_data_shallow,
    _row_weighted_sparse_matrix,
    safe_weighted_normal_rhs,
    refine_weighted_step,
    compute_active_column_degrees,
    compute_adaptive_bad_threshold,
    compute_robust_outlier_norm_floor,
    decorrelate_bad_data_candidates_one_step,
    detect_active_box_pinned_cols,
    filter_batch_preserving_column_coverage,
    filter_batch_preserving_structural_rank,
    full_normal_equation_from_lower,
    is_critical_leverage_row,
    matrix_is_empty,
    LowerNormalEquationCscPlan,
    NormalEquationAssemblyPlan,
    NormalEquationSolver,
    _normal_equation_structural_pattern,
    observability_rank_details,
    observability_rank_rows,
    partition_single_degree_critical_rows,
    propagate_iqr_cleaned_voltage_prior,
    ElectricProjectionCheck,
    run_equilibrated_alm_manifold_projection,
    screen_initial_bad_data_fast,
    select_dominant_critical_outliers_for_reanchor,
    bdr_unconv_guard_enabled,
    bdr_defer_unconv_enabled,
    bdr_final_restart_enabled,
    filter_robust_state_gross_candidates,
    select_independent_bad_data_batch,
    select_island_fixed_voltage_reference_buses,
    select_tight_equality_rows,
    solve_box_pinned_normal_equations,
    solve_woodbury_after_row_removal,
    clean_sparse_explicit_zeros,
    sparse_structural_rank,
    targeted_redundancy_count,
    unanchored_angle_state_indices,
    unanchored_voltage_island_state_indices,
    warn_suppressed_exception,
)
from secore.se_partition_parallel import build_electric_voltage_separator_hint
from secore.se_wls_solver import (
    PreconditionedLBFGS,
    build_fast_full_rank_observability,
    clamp_favorable_lm_drop,
    finalize_electric_estimate_result,
    make_factor_snapshot,
    retract_complex_voltage_step,
    run_frozen_h0_plbfgs_polish,
    run_tangent_box_newton_polish,
    solve_aat_with_lm_guard,
    solve_box_pinned_with_lm_guard,
    try_anderson_extrapolation_step,
    verify_tangent_kkt_converged,
)
try:
    from secore.native_kernels import (
        complex_voltage_native as NATIVE_COMPLEX_VOLTAGE,
        eval_ac_branch_power_values_native as NATIVE_EVAL_AC_BRANCH_POWER_VALUES,
        fill_ac_balance_jacobian_native as NATIVE_FILL_AC_BALANCE_JACOBIAN,
        fill_ac_branch_current_jacobian_native as NATIVE_FILL_AC_BRANCH_CURRENT_JACOBIAN,
        fill_ac_branch_power_jacobian_native as NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN,
        is_native_kernels_available as NATIVE_IS_AVAILABLE,
    )
except Exception:
    NATIVE_COMPLEX_VOLTAGE = None
    NATIVE_EVAL_AC_BRANCH_POWER_VALUES = None
    NATIVE_FILL_AC_BALANCE_JACOBIAN = None
    NATIVE_FILL_AC_BRANCH_CURRENT_JACOBIAN = None
    NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN = None
    NATIVE_IS_AVAILABLE = None
from secore.se_array_plan import (
    MeasurementPlanTable,
    append_active_measurement_view,
    build_active_measurement_view,
    build_measurement_plan_table,
    concat_measurement_tables,
    measurement_table_take,
    rows_by_device_type_code,
    take_measurement_view,
)
from secore.se_electric_base import (
    BaseElectricStateEstimator,
    print_bad_data as _print_bad_data,
    print_observability as _print_observability,
)


DEFAULT_CASE = model_file("ac", "ieee39.e")
DEFAULT_MEAS = measurement_file("ac", "ieee39.meas")


_DEVICE_TYPE_CODES = DEVICE_TYPE_CODES

_AAT_NORMAL_SOLVER_MIN_STATE = 16


def _ac_curv_slots_enabled() -> bool:
    """交流曲率增广列固定槽位开关（``SE_AC_CURV_SLOTS``，缺省开启，``0`` 关闭）。

    曲率列随活跃电流量测逐步进出导致增广操作数列结构每步变化、CHOLMOD 符号分析逐次重做；
    固定槽位（未活跃槽位显式 0）保持 ``V V^T`` 数值不变而使列结构跨迭代/跨 BDR 调用稳定。
    """
    return os.environ.get("SE_AC_CURV_SLOTS", "1").strip() != "0"


def _ac_secant_stage_min_iter() -> Optional[int]:
    """交流割线凸化中间同伦阶梯的最小迭代数（缺省 18；环境变量 ``SE_AC_SECANT_STAGE_MIN_ITER`` 覆盖，0 恢复通用 32 步）。

    中间阶梯只负责把迭代点推进下一阶梯的收敛盆地，实测交流在第 18 步移交与第 32 步移交的终阶迭代数相同，
    无需在受阻尼压制的一阶慢爬段耗满终轮判据的 32 步窗口。
    """
    raw = os.environ.get("SE_AC_SECANT_STAGE_MIN_ITER", "").strip()
    if not raw:
        return 18
    try:
        val = int(raw)
    except ValueError:
        return 18
    return None if val <= 0 else val
_ACTIVE_DEVICE_KEY_POS_BITS = 40
_ACTIVE_MEASUREMENT_KEY_MEAS_BITS = 16

_TERMINAL_POWER_MEASUREMENT_TYPES = frozenset(
    (
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_Q_TO,
        MEAS_TYPE_P_THIRD,
        MEAS_TYPE_Q_THIRD,
    )
)
_VOLTAGE_MEASUREMENT_TYPES = frozenset(
    (
        MEAS_TYPE_V,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_V_THIRD,
        MEAS_TYPE_V_GEN,
        MEAS_TYPE_V_LOAD,
    )
)

_MAX_MEAS_TYPE_CODE = max(MEAS_TYPE_CODES.values())
_VOLTAGE_MEASUREMENT_TYPE_CODES = np.asarray(tuple(_VOLTAGE_MEASUREMENT_TYPES), dtype=np.int16)


def _measurement_type_code_lookup_from_codes(codes: Sequence[int]) -> np.ndarray:
    lookup = np.empty(_MAX_MEAS_TYPE_CODE + 1, dtype=np.int16)
    lookup.fill(-1)
    for meas_code in codes:
        code = int(meas_code)
        if 0 <= code <= _MAX_MEAS_TYPE_CODE:
            lookup[code] = code
    return lookup


_AC_TERMINAL_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_Q_TO,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_I_TO,
    )
)
_AC_ACAC_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_Q_TO,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_I_TO,
        MEAS_TYPE_P_LOSS_BALANCE,
    )
)
_AC_THREE_TERMINAL_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_Q_TO,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_I_TO,
        MEAS_TYPE_P_THIRD,
        MEAS_TYPE_Q_THIRD,
        MEAS_TYPE_V_THIRD,
        MEAS_TYPE_I_THIRD,
    )
)
_AC_ZERO_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_Q_TO,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_I_TO,
    )
)
_AC_NODE_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_V,
    )
)
_AC_LOAD_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_LOAD,
        MEAS_TYPE_Q_LOAD,
        MEAS_TYPE_I_LOAD,
        MEAS_TYPE_V_LOAD,
    )
)
_AC_GENERATOR_POWER_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_GEN,
        MEAS_TYPE_Q_GEN,
        MEAS_TYPE_I_GEN,
    )
)
_AC_GENERATOR_SIMPLE_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (MEAS_TYPE_V_GEN,)
)
_AC_BALANCE_MEAS_TYPE_LOOKUP = _measurement_type_code_lookup_from_codes(
    (
        MEAS_TYPE_P_BALANCE,
        MEAS_TYPE_Q_BALANCE,
    )
)


def _meas_type_code_array(meas_type_values) -> np.ndarray:
    values = np.asarray(meas_type_values, dtype=object).reshape(-1)
    if values.size == 0:
        return np.empty(0, dtype=np.int16)
    warnings.warn(
        "AC SE requires meas_type_code arrays; string meas_type conversion is disabled.",
        RuntimeWarning,
        stacklevel=2,
    )
    return np.zeros(int(values.size), dtype=np.int16)


def _measurement_type_code_lookup(kind_map) -> np.ndarray:
    if isinstance(kind_map, np.ndarray):
        return kind_map
    warnings.warn(
        "AC SE measurement plan expects MEAS_TYPE lookup arrays; string kind maps are disabled.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _measurement_type_code_lookup_from_codes(())


class _PseudoMeasurementBuffer:
    """Preallocated row buffer for pseudo-measurement table construction."""

    __slots__ = (
        "store_strings",
        "name",
        "device_type",
        "device_type_code",
        "device_name",
        "device_pos",
        "meas_type",
        "meas_type_code",
        "value",
        "weight",
        "count",
    )

    def __init__(self, capacity: int, *, with_weights: bool = False, store_strings: bool = True) -> None:
        size = max(0, int(capacity))
        self.store_strings = bool(store_strings)
        self.name = np.empty(size, dtype=object) if self.store_strings else np.asarray([], dtype=object)
        self.device_type = np.empty(size, dtype=object) if self.store_strings else np.asarray([], dtype=object)
        self.device_type_code = np.empty(size, dtype=np.int16)
        self.device_name = np.empty(size, dtype=object) if self.store_strings else np.asarray([], dtype=object)
        self.device_pos = np.empty(size, dtype=np.int64)
        self.meas_type = np.empty(size, dtype=object) if self.store_strings else np.asarray([], dtype=object)
        self.meas_type_code = np.empty(size, dtype=np.int16)
        self.value = np.empty(size, dtype=np.float64)
        self.weight = np.empty(size, dtype=np.float64) if with_weights else None
        self.count = 0

    def __len__(self) -> int:
        return int(self.count)

    def _resize_array(self, array: np.ndarray, size: int) -> np.ndarray:
        grown = np.empty(int(size), dtype=array.dtype)
        if self.count:
            grown[: self.count] = array[: self.count]
        return grown

    def _ensure_capacity(self, required: int) -> None:
        if required <= self.value.size:
            return
        size = max(int(required), max(8, int(self.value.size) * 2))
        if self.store_strings:
            self.name = self._resize_array(self.name, size)
            self.device_type = self._resize_array(self.device_type, size)
        self.device_type_code = self._resize_array(self.device_type_code, size)
        if self.store_strings:
            self.device_name = self._resize_array(self.device_name, size)
        self.device_pos = self._resize_array(self.device_pos, size)
        if self.store_strings:
            self.meas_type = self._resize_array(self.meas_type, size)
        self.meas_type_code = self._resize_array(self.meas_type_code, size)
        self.value = self._resize_array(self.value, size)
        if self.weight is not None:
            self.weight = self._resize_array(self.weight, size)

    def extend_numeric_block(
        self,
        device_type_code: int,
        device_positions: np.ndarray,
        meas_type_code: int,
        values: np.ndarray,
    ) -> None:
        """向无字符串缓冲批量追加同类型伪量测数组，免去逐行 Python 循环。"""
        n = int(device_positions.size)
        if n <= 0:
            return
        start = int(self.count)
        end = start + n
        self._ensure_capacity(end)
        if self.store_strings:
            self.name[start:end] = ""
            self.device_type[start:end] = ""
            self.device_name[start:end] = ""
            self.meas_type[start:end] = ""
        self.device_type_code[start:end] = int(device_type_code)
        self.device_pos[start:end] = device_positions
        self.meas_type_code[start:end] = int(meas_type_code)
        self.value[start:end] = values
        self.count = end

    def add(
        self,
        name: str,
        device_type: str,
        device_type_code: int,
        device_name: str,
        device_pos: int,
        meas_type: str,
        meas_type_code: int,
        value: float,
        *,
        weight: Optional[float] = None,
    ) -> None:
        pos = int(self.count)
        self._ensure_capacity(pos + 1)
        if self.store_strings:
            self.name[pos] = name
            self.device_type[pos] = device_type
        self.device_type_code[pos] = int(device_type_code)
        if self.store_strings:
            self.device_name[pos] = device_name
        self.device_pos[pos] = int(device_pos)
        if self.store_strings:
            self.meas_type[pos] = meas_type
        self.meas_type_code[pos] = int(meas_type_code)
        self.value[pos] = float(value)
        if self.weight is not None:
            self.weight[pos] = float(weight)
        self.count = pos + 1

    def add_many(
        self,
        device_type_code: int,
        device_pos: np.ndarray,
        meas_type_code: int,
        value: np.ndarray,
        *,
        weight: Optional[float] = None,
    ) -> None:
        device_pos = np.asarray(device_pos, dtype=np.int64)
        value = np.asarray(value, dtype=np.float64)
        count = int(device_pos.size)
        if count == 0:
            return
        if value.size != count:
            raise ValueError("pseudo measurement value array size does not match device_pos")
        start = int(self.count)
        end = start + count
        self._ensure_capacity(end)
        if self.store_strings:
            self.name[start:end] = ""
            self.device_type[start:end] = ""
            self.device_name[start:end] = ""
            self.meas_type[start:end] = ""
        self.device_type_code[start:end] = int(device_type_code)
        self.device_pos[start:end] = device_pos
        self.meas_type_code[start:end] = int(meas_type_code)
        self.value[start:end] = value
        if self.weight is not None:
            self.weight[start:end] = float(weight)
        self.count = end

    @property
    def names(self) -> np.ndarray:
        if not self.store_strings:
            return np.asarray([], dtype=object)
        return self.name[: self.count]

    @property
    def device_types(self) -> np.ndarray:
        if not self.store_strings:
            return np.asarray([], dtype=object)
        return self.device_type[: self.count]

    @property
    def device_type_codes(self) -> np.ndarray:
        return self.device_type_code[: self.count]

    @property
    def device_names(self) -> np.ndarray:
        if not self.store_strings:
            return np.asarray([], dtype=object)
        return self.device_name[: self.count]

    @property
    def device_positions(self) -> np.ndarray:
        return self.device_pos[: self.count]

    @property
    def meas_types(self) -> np.ndarray:
        if not self.store_strings:
            return np.asarray([], dtype=object)
        return self.meas_type[: self.count]

    @property
    def meas_type_codes(self) -> np.ndarray:
        return self.meas_type_code[: self.count]

    @property
    def values(self) -> np.ndarray:
        return self.value[: self.count]

    @property
    def weights(self) -> Optional[np.ndarray]:
        return None if self.weight is None else self.weight[: self.count]


def _measurement_table_from_measurements(measurements: Sequence["Measurement"]) -> MeasurementTable:
    table = measurement_table_from_measurements(
        measurements,
        device_type_codes=_DEVICE_TYPE_CODES,
    )
    meas_type_code = getattr(table, "meas_type_code", None)
    if meas_type_code is None or np.asarray(meas_type_code).size != table.idx.size:
        warnings.warn(
            "AC SE MeasurementTable is missing meas_type_code; string fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )
        table.meas_type_code = _meas_type_code_array(table.meas_type)
    return table


def _build_ac_se_ppc_namespace(ppc: Dict, source: Optional[Path] = None):
    """Create the AC SE network holder without materializing ACPowerNetwork devices."""
    if source is not None:
        ppc["source"] = str(Path(source).resolve())
    ensure_ac_ppc_topology(ppc)
    base = ppc["base"]
    return SimpleNamespace(_se_lightweight=True, ppc=ppc, base=base, topology=ppc["_topology_arrays"])


class ACStateEstimator(BaseElectricStateEstimator):
    _estimator_label: str = "AC SE"
    _node_id_lookup_attr_pair: Tuple[str, str] = ("_ac_node_id_lookup_ids", "_ac_node_id_lookup_pos")
    _rank_restoring_node_device_type: int = DEVICE_TYPE_ACNode
    _rank_restoring_ignored_meas_type: Optional[int] = MEAS_TYPE_AC_ANGLE_IGNORED

    def _weak_direction_active_measurements(self):
        return self._active_measurement_plan_tables_ref()

    def __init__(
        self,
        e_file: Path = DEFAULT_CASE,
        meas_file: Path = DEFAULT_MEAS,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        diff_step: Optional[float] = None,
        flat_start: Optional[bool] = None,
        parameter_file: Path = DEFAULT_SE_PARAMETER_FILE,
        parameters: Optional[StateEstimationParameters] = None,
        profile: bool = False,
        network: Optional[ACPowerNetwork] = None,
        measurements: Optional[Sequence[Measurement]] = None,
        prepare_active_measurements: bool = True,
        defer_prepare_finalize: bool = False,
        auto_prepare: bool = True,
        matrix_dump_dir: Optional[Path] = None,
        power_flow_linear_solver: Optional[str] = None,
        voltage_min: Optional[float] = None,
        voltage_max: Optional[float] = None,
        angle_min_deg: Optional[float] = None,
        angle_max_deg: Optional[float] = None,
        pseudo_measurement_weight_v: Optional[float] = None,
        pseudo_measurement_weight_pq: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
    ):
        self.profile_enabled = bool(profile)
        self.profile_times: Dict[str, float] = {}
        override_kwargs = dict(
            tol=tol,
            max_iter=max_iter,
            diff_step=diff_step,
            flat_start=flat_start,
            pseudo_measurement_weight_v=pseudo_measurement_weight_v,
            pseudo_measurement_weight_pq=pseudo_measurement_weight_pq,
            voltage_min=voltage_min,
            voltage_max=voltage_max,
            angle_min_deg=angle_min_deg,
            angle_max_deg=angle_max_deg,
        )
        if max_remove is not None:
            override_kwargs["max_remove"] = max_remove
        if max_remove_per_round is not None:
            override_kwargs["max_remove_per_round"] = max_remove_per_round
        self.params = (parameters or load_se_parameters(parameter_file)).with_overrides(**override_kwargs)
        self.e_file = Path(e_file)
        self.meas_file = Path(meas_file)
        self.tol = self.params.tol
        self.max_iter = self.params.max_iter
        self.diff_step = self.params.diff_step
        self.flat_start = self.params.flat_start
        self.pseudo_measurement_weight_v = float(self.params.pseudo_measurement_weight_v)
        self.pseudo_measurement_weight_pq = float(self.params.pseudo_measurement_weight_pq)
        self.pseudo_measurement_weight = self.pseudo_measurement_weight_pq
        self.targeted_pseudo_measurement_max = self.params.targeted_pseudo_measurement_max
        self.targeted_pseudo_measurement_redundancy_ratio = (
            self.params.targeted_pseudo_measurement_redundancy_ratio
        )
        self.targeted_pseudo_measurement_step = self.params.targeted_pseudo_measurement_step
        self.voltage_floor = self.params.voltage_floor
        self.voltage_min = float(self.params.voltage_min)
        self.voltage_max = float(self.params.voltage_max)
        self.angle_min_deg = float(self.params.angle_min_deg)
        self.angle_max_deg = float(self.params.angle_max_deg)
        self.angle_min_rad = float(np.deg2rad(self.angle_min_deg))
        self.angle_max_rad = float(np.deg2rad(self.angle_max_deg))
        self.min_current_voltage = self.params.min_current_voltage
        self.zero_impedance_threshold = float(getattr(self.params, "zero_impedance_threshold", 5e-4))

        self._prepared = False
        self._prepare_network = network
        self._prepare_measurements = measurements
        self._prepare_active_measurements = bool(prepare_active_measurements)
        self._prepare_defer_finalize = bool(defer_prepare_finalize)
        self._array_only_runtime = True
        self._array_only_estimate_result = True
        self.matrix_dump_dir = Path(matrix_dump_dir) if matrix_dump_dir is not None else None
        solver_name = str(power_flow_linear_solver).strip().lower() if power_flow_linear_solver is not None else ""
        self.power_flow_linear_solver = solver_name or None
        self.observability_result = None
        self.estimate_result = None
        self.converged = False
        self.iterations = 0
        self.removed_bad_data: List[BadDataItem] = []
        self.bad_items: List[BadDataItem] = []
        self.normalized_residual = np.array([], dtype=np.float64)
        self.se_result = None
        self._last_bad_data_cache = None
        if auto_prepare:
            self.prepare(
                network=network,
                measurements=measurements,
                prepare_active_measurements=prepare_active_measurements,
            )

    def _measurement_sequence_from_table(self, table: MeasurementTable, *, normalized: bool = False):
        return MeasurementTableView(table, normalized=normalized)

    def _ppc_runtime_node_and_device_context(self, ppc: Dict, topology_arrays) -> None:
        """Initialize SE runtime arrays from PPC/topology without network device objects."""
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        bus_names = np.asarray(ppc["bus_name"], dtype=object)
        active_bus_pos = np.flatnonzero(topology_arrays.bus_alive_mask).astype(np.int32, copy=False)
        bus_solver_pos = np.full(len(topology_arrays.bus_ids), -1, dtype=np.int32)
        if active_bus_pos.size:
            bus_solver_pos[active_bus_pos] = np.arange(active_bus_pos.size, dtype=np.int32)

        self._ac_island_alive_mask = np.asarray(topology_arrays.island_alive_mask, dtype=bool)
        node_ids = np.asarray(topology_arrays.bus_ids, dtype=np.int64)[active_bus_pos.astype(np.intp, copy=False)]
        node_names = np.empty(active_bus_pos.size, dtype=object)
        node_vbase = np.ones(active_bus_pos.size, dtype=np.float64)
        node_voltage = np.ones(active_bus_pos.size, dtype=np.float64)
        node_angle = np.zeros(active_bus_pos.size, dtype=np.float64)
        node_island_pos = np.full(active_bus_pos.size, -1, dtype=np.int32)
        first_node_row_by_solver_pos = np.full(active_bus_pos.size, -1, dtype=np.int32)
        if active_bus_pos.size:
            offsets = np.asarray(topology_arrays.bus_node_offsets, dtype=np.int64)
            starts = offsets[active_bus_pos.astype(np.intp, copy=False)]
            ends = offsets[active_bus_pos.astype(np.intp, copy=False) + 1]
            has_node = ends > starts
            if np.any(has_node):
                valid_bus_pos = active_bus_pos[has_node].astype(np.intp, copy=False)
                solver_pos = bus_solver_pos[valid_bus_pos].astype(np.intp, copy=False)
                node_rows = np.asarray(topology_arrays.bus_node_indices, dtype=np.int64)[starts[has_node]].astype(
                    np.intp,
                    copy=False,
                )
                row_values = bus[node_rows]
                first_node_row_by_solver_pos[solver_pos] = node_rows.astype(np.int32, copy=False)
                node_names[solver_pos] = bus_names[node_rows].astype(str, copy=False)
                node_vbase[solver_pos] = row_values[:, BUS_COLS["vbase"]]
                node_voltage[solver_pos] = row_values[:, BUS_COLS["voltage"]]
                node_angle[solver_pos] = row_values[:, BUS_COLS["angle"]]
                node_island_pos[solver_pos] = np.asarray(topology_arrays.bus_to_island_pos, dtype=np.int32)[
                    valid_bus_pos
                ]
        missing_names = first_node_row_by_solver_pos < 0
        if np.any(missing_names):
            node_names[missing_names] = [
                f"bus_{int(node_id)}" for node_id in node_ids[missing_names]
            ]
        self._ac_node_ids = node_ids.astype(np.int64, copy=False)
        # 建立覆盖全部存活原始 ACNode ID（含闭合开关合并进同一计算母线的子 ACNode）的求解位置查找表
        raw_node_ids = np.asarray(getattr(topology_arrays, "node_ids", ()), dtype=np.int64)
        raw_node_to_bus = np.asarray(getattr(topology_arrays, "node_to_bus_pos", ()), dtype=np.int64)
        if raw_node_ids.size and raw_node_to_bus.size == raw_node_ids.size:
            raw_solver_pos = np.full(raw_node_ids.size, -1, dtype=np.int64)
            valid_raw_b = (raw_node_to_bus >= 0) & (raw_node_to_bus < bus_solver_pos.size)
            if np.any(valid_raw_b):
                raw_solver_pos[valid_raw_b] = bus_solver_pos[raw_node_to_bus[valid_raw_b].astype(np.intp, copy=False)]
            alive_raw_mask = raw_solver_pos >= 0
            lookup_ids_parts = []
            lookup_pos_parts = []
            if np.any(alive_raw_mask):
                lookup_ids_parts.append(raw_node_ids[alive_raw_mask])
                lookup_pos_parts.append(raw_solver_pos[alive_raw_mask])
            if self._ac_node_ids.size:
                lookup_ids_parts.append(self._ac_node_ids)
                lookup_pos_parts.append(np.arange(self._ac_node_ids.size, dtype=np.int64))
            if lookup_ids_parts:
                all_ids = np.concatenate(lookup_ids_parts).astype(np.int64, copy=False)
                all_pos = np.concatenate(lookup_pos_parts).astype(np.int64, copy=False)
                uniq_ids, first_idx = np.unique(all_ids, return_index=True)
                self._ac_node_id_lookup_ids = uniq_ids.astype(np.int64, copy=False)
                self._ac_node_id_lookup_pos = all_pos[first_idx].astype(np.int64, copy=False)
            else:
                self._ac_node_id_lookup_ids = np.asarray([], dtype=np.int64)
                self._ac_node_id_lookup_pos = np.asarray([], dtype=np.int64)
        elif self._ac_node_ids.size:
            node_id_order = np.argsort(self._ac_node_ids, kind="stable")
            self._ac_node_id_lookup_ids = self._ac_node_ids[node_id_order].astype(np.int64, copy=False)
            self._ac_node_id_lookup_pos = node_id_order.astype(np.int64, copy=False)
        else:
            self._ac_node_id_lookup_ids = np.asarray([], dtype=np.int64)
            self._ac_node_id_lookup_pos = np.asarray([], dtype=np.int64)
        self._ac_node_names = node_names
        self._ac_node_vbase_by_pos = node_vbase
        self.file_theta = node_angle
        self.file_voltage = node_voltage
        self._ac_node_island_pos = node_island_pos
        self._ac_first_node_row_by_solver_pos = first_node_row_by_solver_pos
        self._ac_island_reference_solver_pos = np.full(
            len(topology_arrays.island_ids),
            -1,
            dtype=np.int32,
        )
        ref_bus_pos = np.asarray(topology_arrays.island_reference_bus_pos, dtype=np.int32)
        valid_ref = (ref_bus_pos >= 0) & (ref_bus_pos < bus_solver_pos.size)
        if np.any(valid_ref):
            self._ac_island_reference_solver_pos[np.flatnonzero(valid_ref).astype(np.intp, copy=False)] = (
                bus_solver_pos[ref_bus_pos[valid_ref].astype(np.intp, copy=False)]
            )

        node_bus_pos = np.asarray(topology_arrays.node_to_bus_pos, dtype=np.int32)
        node_solver_pos = np.full(bus.shape[0], -1, dtype=np.int32)
        node_valid = (
            np.asarray(topology_arrays.node_alive_mask, dtype=bool)
            & (node_bus_pos >= 0)
            & (node_bus_pos < bus_solver_pos.size)
        )
        if np.any(node_valid):
            node_solver_pos[node_valid] = bus_solver_pos[node_bus_pos[node_valid].astype(np.intp, copy=False)]
        self._ac_node_solver_pos_by_ppc_row = node_solver_pos
        self._build_ppc_state_index_arrays()

    def prepare(
        self,
        *,
        network: Optional[object] = None,
        measurements: Optional[object] = None,
        prepare_active_measurements: Optional[bool] = None,
        defer_prepare_finalize: Optional[bool] = None,
    ) -> "ACStateEstimator":
        if (
            self._prepared
            and network is None
            and measurements is None
            and prepare_active_measurements is None
            and defer_prepare_finalize is None
        ):
            return self
        if self._prepared:
            # 已 prepare 实例在显式覆盖参数时原子重建干净状态，彻底隔离旧拓扑行号计划与求解因子缓存
            replacement = type(self)(
                e_file=self.e_file,
                meas_file=self.meas_file,
                parameters=self.params,
                profile=self.profile_enabled,
                network=network if network is not None else self._prepare_network,
                measurements=measurements if measurements is not None else self._prepare_measurements,
                prepare_active_measurements=(
                    self._prepare_active_measurements
                    if prepare_active_measurements is None
                    else bool(prepare_active_measurements)
                ),
                defer_prepare_finalize=(
                    self._prepare_defer_finalize
                    if defer_prepare_finalize is None
                    else bool(defer_prepare_finalize)
                ),
                auto_prepare=False,
                matrix_dump_dir=self.matrix_dump_dir,
                power_flow_linear_solver=self.power_flow_linear_solver,
            )
            replacement.prepare()
            self.__dict__.clear()
            self.__dict__.update(replacement.__dict__)
            return self
        if network is None:
            network = self._prepare_network
        else:
            self._prepare_network = network
        if measurements is None:
            measurements = self._prepare_measurements
        else:
            self._prepare_measurements = measurements
        if prepare_active_measurements is None:
            prepare_active_measurements = self._prepare_active_measurements
        else:
            self._prepare_active_measurements = bool(prepare_active_measurements)
        if defer_prepare_finalize is None:
            defer_prepare_finalize = self._prepare_defer_finalize
        else:
            self._prepare_defer_finalize = bool(defer_prepare_finalize)
        prepare_active_measurements = bool(prepare_active_measurements)
        defer_prepare_finalize = bool(defer_prepare_finalize)
        self._array_only_runtime = True
        profile_start = time.perf_counter()
        stage_start = time.perf_counter()
        self.network = network if network is not None else self._load_network(self.e_file)
        self._record_profile_time("init.load_network", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        if measurements is None:
            self.meas_ppc = build_meas_ppc_from_e_file(
                self.meas_file,
                include_strings=False,
                include_matrix=False,
            )
            self.meas_ppc["_mutable_runtime_arrays"] = True
            self.measurements = self._measurement_sequence_from_table(
                measurement_table_from_meas_ppc(self.meas_ppc, include_strings=False),
                normalized=bool(self.meas_ppc.get("normalized", False)),
            )
        elif isinstance(measurements, dict):
            self.meas_ppc = measurements if measurements.get("_mutable_runtime_arrays") else copy_meas_ppc(measurements)
            self.meas_ppc["_mutable_runtime_arrays"] = True
            self.measurements = self._measurement_sequence_from_table(
                measurement_table_from_meas_ppc(self.meas_ppc, include_strings=False),
                normalized=bool(self.meas_ppc.get("normalized", False)),
            )
        elif isinstance(measurements, MeasurementList) and getattr(measurements.table, "device_pos", None) is None:
            table = _measurement_table_from_measurements(measurements)
            self.meas_ppc = self._measurement_table_to_meas_ppc(table)
            self.measurements = self._measurement_sequence_from_table(
                table,
                normalized=getattr(measurements, "normalized", False),
            )
        elif isinstance(measurements, MeasurementTable) or isinstance(getattr(measurements, "table", None), MeasurementTable):
            # 深拷贝隔离外部传入的 MeasurementTable，防止标幺化与预过滤原地永久污染调用方数据
            raw_table = measurements if isinstance(measurements, MeasurementTable) else measurements.table
            table = copy.deepcopy(raw_table)
            self.meas_ppc = self._measurement_table_to_meas_ppc(table)
            if table.device_pos is not None:
                self.meas_ppc["device_pos"] = np.asarray(table.device_pos, dtype=np.int64).copy()
            self.meas_ppc["normalized"] = bool(getattr(measurements, "normalized", False))
            self.measurements = self._measurement_sequence_from_table(
                table, normalized=getattr(measurements, "normalized", False),
            )
        else:
            table = _measurement_table_from_measurements(list(measurements))
            self.meas_ppc = self._measurement_table_to_meas_ppc(table)
            self.measurements = self._measurement_sequence_from_table(table, normalized=False)
        elapsed = time.perf_counter() - stage_start
        self._record_profile_time("init.load_measurement_parse", elapsed)
        self._record_profile_time("init.load_measurements", elapsed)
        ppc = self._ac_ppc_dict()
        base = ppc.get("base")
        if base is None:
            self._warn_required_runtime_missing("PPC base", "prepare")
        self.p_base = float(base["p_base"])
        self.p_base_kW = float(base["p_base_kW"])
        self.u_scale = float(base["u_scale"])
        self.i_scale = float(base["i_scale"])

        topology_arrays = ppc.get("_topology_arrays")
        if topology_arrays is None:
            self._warn_required_runtime_missing("PPC topology arrays", "prepare")
        stage_start = time.perf_counter()
        self._ppc_runtime_node_and_device_context(ppc, topology_arrays)
        self._record_profile_time("init.ppc_runtime_context", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        self._attach_meas_ppc_device_pos()
        self._record_profile_time("init.measurement_device_pos", time.perf_counter() - stage_start)
        if int(getattr(self, "_ac_node_ids", np.asarray([], dtype=np.int64)).size) == 0:
            raise RuntimeError("No alive AC nodes are available for state estimation")
        self.n_nodes = int(self._ac_node_ids.size)
        if defer_prepare_finalize:
            self.power_flow_seed_converged = False
            return self
        self.finalize_prepare(prepare_active_measurements=prepare_active_measurements)
        self._record_profile_time("init.total", time.perf_counter() - profile_start)
        self._prepared = True
        return self

    def _build_state_meta_arrays(self) -> Dict[str, np.ndarray]:
        n_state = int(getattr(self, "n_state", 0))
        side = np.full(n_state, "ac", dtype=object)
        kind = np.empty(n_state, dtype=object)
        device_type = np.empty(n_state, dtype=object)
        device_name = np.empty(n_state, dtype=object)
        terminal = np.full(n_state, "", dtype=object)
        component = np.empty(n_state, dtype=object)
        legacy_label = np.empty(n_state, dtype=object)
        device_pos = np.full(n_state, -1, dtype=np.int64)
        device_type_code = np.zeros(n_state, dtype=np.int16)
        meas_type_code = np.zeros(n_state, dtype=np.int16)
        cursor = 0

        def inverse_plan_pos(plan_values, size: int) -> np.ndarray:
            values = np.asarray(plan_values, dtype=np.int64)
            out = np.full(max(int(size), 0), -1, dtype=np.int64)
            if values.size == 0 or out.size == 0:
                return out
            valid = (values >= 0) & (values < out.size)
            if np.any(valid):
                out[values[valid].astype(np.intp, copy=False)] = np.flatnonzero(valid).astype(np.int64, copy=False)
            return out

        def plan_pos_for_states(inverse_values: np.ndarray, state_pos: np.ndarray) -> np.ndarray:
            pos = np.asarray(state_pos, dtype=np.int64)
            out = np.full(pos.size, -1, dtype=np.int64)
            valid = (pos >= 0) & (pos < inverse_values.size)
            if np.any(valid):
                out[valid] = inverse_values[pos[valid].astype(np.intp, copy=False)]
            return out

        node_plan_by_solver_pos = inverse_plan_pos(
            getattr(self, "_ac_node_plan_pos", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_nodes", 0)),
        )
        zero_plan_by_current_pos = inverse_plan_pos(
            getattr(self, "_ac_zero_branch_plan_current_pos", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_switch_current", 0)),
        )
        break_plan_by_current_pos = inverse_plan_pos(
            getattr(self, "_ac_break_plan_current_pos", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_switch_current", 0)),
        )
        branch_plan_by_current_pos = inverse_plan_pos(
            getattr(self, "_ac_branch_plan_current_pos", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_switch_current", 0)),
        )
        transformer_plan_by_current_pos = inverse_plan_pos(
            getattr(self, "_ac_transformer_plan_current_pos", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_switch_current", 0)),
        )
        gen_plan_by_state_idx = inverse_plan_pos(
            getattr(self, "_ac_generator_plan_index", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_generator_power", 0)),
        )
        load_plan_by_state_idx = inverse_plan_pos(
            getattr(self, "_ac_load_plan_index", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_load_power", 0)),
        )
        acac_plan_by_state_idx = inverse_plan_pos(
            getattr(self, "_ac_acac_plan_index", np.asarray([], dtype=np.int64)),
            int(getattr(self, "n_acac_power", 0)),
        )

        angle_state_pos = np.asarray(getattr(self, "angle_state_pos", ()), dtype=np.int64)
        count = int(angle_state_pos.size)
        if count:
            rows = slice(cursor, cursor + count)
            names = np.asarray(self._ac_node_names, dtype=object)[angle_state_pos.astype(np.intp, copy=False)]
            kind[rows] = "angle"
            device_type[rows] = "ACNode"
            device_name[rows] = names
            component[rows] = "theta"
            legacy_label[rows] = np.char.add("theta:", names.astype(str)).astype(object)
            device_pos[rows] = plan_pos_for_states(node_plan_by_solver_pos, angle_state_pos)
            device_type_code[rows] = DEVICE_TYPE_ACNode
            meas_type_code[rows] = 0
            cursor += count

        voltage_state_pos = np.asarray(getattr(self, "voltage_state_pos", ()), dtype=np.int64)
        count = int(voltage_state_pos.size)
        if count:
            rows = slice(cursor, cursor + count)
            names = np.asarray(self._ac_node_names, dtype=object)[voltage_state_pos.astype(np.intp, copy=False)]
            kind[rows] = "voltage"
            device_type[rows] = "ACNode"
            device_name[rows] = names
            component[rows] = "magnitude"
            legacy_label[rows] = np.char.add("V:", names.astype(str)).astype(object)
            device_pos[rows] = plan_pos_for_states(node_plan_by_solver_pos, voltage_state_pos)
            device_type_code[rows] = DEVICE_TYPE_ACNode
            meas_type_code[rows] = MEAS_TYPE_V
            cursor += count

        zero_current_names = np.asarray(getattr(self, "_ac_zero_current_names", ()), dtype=object)
        zero_current_kind = np.asarray(getattr(self, "_ac_zero_current_kind_code", ()), dtype=np.int8)
        current_count = int(zero_current_names.size)
        if current_count:
            current_pos = np.arange(current_count, dtype=np.int64)
            kind_i8 = zero_current_kind.astype(np.int8, copy=False)
            zero_pos = plan_pos_for_states(zero_plan_by_current_pos, current_pos)
            break_pos = plan_pos_for_states(break_plan_by_current_pos, current_pos)
            branch_pos = plan_pos_for_states(branch_plan_by_current_pos, current_pos)
            transformer_pos = plan_pos_for_states(transformer_plan_by_current_pos, current_pos)
            current_device_pos = np.where(
                kind_i8 == 0,
                zero_pos,
                np.where(kind_i8 == 1, break_pos, np.where(kind_i8 == 2, branch_pos, transformer_pos)),
            ).astype(np.int64, copy=False)
            current_device_type = np.where(
                kind_i8 == 0,
                "ACZeroBranch",
                np.where(kind_i8 == 1, "ACBreak", np.where(kind_i8 == 2, "ACBranch", "ACTransformer")),
            ).astype(object)
            current_kind = np.where(
                kind_i8 == 0,
                "zero_current",
                np.where(
                    kind_i8 == 1,
                    "break_current",
                    np.where(kind_i8 == 2, "branch_zero_current", "transformer_zero_current"),
                ),
            ).astype(object)
            current_device_code = np.where(
                kind_i8 == 0,
                DEVICE_TYPE_ACZeroBranch,
                np.where(
                    kind_i8 == 1,
                    DEVICE_TYPE_ACBreak,
                    np.where(kind_i8 == 2, DEVICE_TYPE_ACBranch, DEVICE_TYPE_ACTransformer),
                ),
            ).astype(np.int16, copy=False)
            prefix = np.where(
                kind_i8 == 0,
                "I_Z_",
                np.where(kind_i8 == 1, "I_B_", np.where(kind_i8 == 2, "I_L_", "I_T_")),
            ).astype(str)
            for component_name, suffix in (("re", "RE:"), ("im", "IM:")):
                rows = slice(cursor, cursor + current_count)
                kind[rows] = current_kind
                device_type[rows] = current_device_type
                device_name[rows] = zero_current_names
                component[rows] = component_name
                legacy_label[rows] = np.char.add(
                    np.char.add(prefix, suffix),
                    zero_current_names.astype(str),
                ).astype(object)
                device_pos[rows] = current_device_pos
                device_type_code[rows] = current_device_code
                meas_type_code[rows] = MEAS_TYPE_I_FROM
                cursor += current_count

        gen_names = np.asarray(getattr(self, "_ac_generator_power_names", ()), dtype=object)
        gen_count = int(gen_names.size)
        if gen_count:
            gen_state_pos = np.arange(gen_count, dtype=np.int64)
            gen_device_pos = plan_pos_for_states(gen_plan_by_state_idx, gen_state_pos)
            for state_kind, component_name, label_prefix, meas_code in (
                ("generator_p", "p", "P_GEN:", MEAS_TYPE_P_GEN),
                ("generator_q", "q", "Q_GEN:", MEAS_TYPE_Q_GEN),
            ):
                rows = slice(cursor, cursor + gen_count)
                kind[rows] = state_kind
                device_type[rows] = "ACGenerator"
                device_name[rows] = gen_names
                component[rows] = component_name
                legacy_label[rows] = np.char.add(label_prefix, gen_names.astype(str)).astype(object)
                device_pos[rows] = gen_device_pos
                device_type_code[rows] = DEVICE_TYPE_ACGenerator
                meas_type_code[rows] = meas_code
                cursor += gen_count

        load_names = np.asarray(getattr(self, "_ac_load_power_names", ()), dtype=object)
        load_count = int(load_names.size)
        if load_count:
            load_state_pos = np.arange(load_count, dtype=np.int64)
            load_device_pos = plan_pos_for_states(load_plan_by_state_idx, load_state_pos)
            for state_kind, component_name, label_prefix, meas_code in (
                ("load_p", "p", "P_LOAD:", MEAS_TYPE_P_LOAD),
                ("load_q", "q", "Q_LOAD:", MEAS_TYPE_Q_LOAD),
            ):
                rows = slice(cursor, cursor + load_count)
                kind[rows] = state_kind
                device_type[rows] = "ACLoad"
                device_name[rows] = load_names
                component[rows] = component_name
                legacy_label[rows] = np.char.add(label_prefix, load_names.astype(str)).astype(object)
                device_pos[rows] = load_device_pos
                device_type_code[rows] = DEVICE_TYPE_ACLoad
                meas_type_code[rows] = meas_code
                cursor += load_count

        shunt_q_names = np.asarray(getattr(self, "_ac_voltage_control_shunt_names", ()), dtype=object)
        shunt_count = int(shunt_q_names.size)
        if shunt_count:
            rows = slice(cursor, cursor + shunt_count)
            kind[rows] = "shunt_q"
            device_type[rows] = "ACShuntCompensator"
            device_name[rows] = shunt_q_names
            component[rows] = "q"
            legacy_label[rows] = np.char.add("Q_SHUNT:", shunt_q_names.astype(str)).astype(object)
            device_pos[rows] = np.arange(shunt_count, dtype=np.int64)
            cursor += shunt_count

        acac_names = np.asarray(getattr(self, "_ac_acac_power_names", ()), dtype=object)
        acac_count = int(acac_names.size)
        if acac_count:
            acac_state_pos = np.arange(acac_count, dtype=np.int64)
            acac_device_pos = plan_pos_for_states(acac_plan_by_state_idx, acac_state_pos)
            for state_kind, terminal_name, component_name, label_prefix, meas_code in (
                ("acac_p_from", "from", "p", "ACAC_P_FROM:", MEAS_TYPE_P_FROM),
                ("acac_q_from", "from", "q", "ACAC_Q_FROM:", MEAS_TYPE_Q_FROM),
                ("acac_p_to", "to", "p", "ACAC_P_TO:", MEAS_TYPE_P_TO),
                ("acac_q_to", "to", "q", "ACAC_Q_TO:", MEAS_TYPE_Q_TO),
            ):
                rows = slice(cursor, cursor + acac_count)
                kind[rows] = state_kind
                device_type[rows] = "ACACConverter"
                device_name[rows] = acac_names
                terminal[rows] = terminal_name
                component[rows] = component_name
                legacy_label[rows] = np.char.add(label_prefix, acac_names.astype(str)).astype(object)
                device_pos[rows] = acac_device_pos
                device_type_code[rows] = DEVICE_TYPE_ACACConverter
                meas_type_code[rows] = meas_code
                cursor += acac_count

        if cursor != n_state:
            warnings.warn(
                f"AC SE state metadata array size mismatch: built {cursor}, expected {n_state}.",
                RuntimeWarning,
                stacklevel=2,
            )
            side = side[:cursor]
            kind = kind[:cursor]
            device_type = device_type[:cursor]
            device_name = device_name[:cursor]
            terminal = terminal[:cursor]
            component = component[:cursor]
            legacy_label = legacy_label[:cursor]
            device_pos = device_pos[:cursor]
            device_type_code = device_type_code[:cursor]
            meas_type_code = meas_type_code[:cursor]
        return {
            "side": side,
            "kind": kind,
            "device_type": device_type,
            "device_name": device_name,
            "terminal": terminal,
            "component": component,
            "legacy_label": legacy_label,
            "device_pos": device_pos,
            "device_type_code": device_type_code,
            "meas_type_code": meas_type_code,
        }

    def finalize_prepare(
        self,
        *,
        prepare_active_measurements: bool = True,
        measurements_already_normalized: bool = False,
    ) -> "ACStateEstimator":
        if measurements_already_normalized:
            if hasattr(self.measurements, "normalized"):
                self.measurements.normalized = True
            _ac_tbl_n = getattr(self.measurements, "table", None)
            if _ac_tbl_n is not None:
                setattr(_ac_tbl_n, "normalized", True)
            self._record_profile_time("init.measurement_device_indexes", 0.0)
            stage_start = time.perf_counter()
            self._convert_measurements_to_pu()
            self._record_profile_time("init.convert_measurements_to_pu", time.perf_counter() - stage_start)
            table = getattr(self, "measurement_table", None)
            if table is not None:
                self._invalidate_ac_angle_measurements_in_table(table)
        else:
            self._record_profile_time("init.measurement_device_indexes", 0.0)
            stage_start = time.perf_counter()
            self._convert_measurements_to_pu()
            self._record_profile_time("init.convert_measurements_to_pu", time.perf_counter() - stage_start)
            table = getattr(self, "measurement_table", None)
            if table is not None:
                self._invalidate_ac_angle_measurements_in_table(table)
        device_pos = getattr(table, "device_pos", None) if table is not None else None
        if (
            table is None
            or device_pos is None
            or np.asarray(device_pos).size != int(getattr(table, "idx", np.asarray([])).size)
        ):
            warnings.warn(
                "AC SE measurement table is missing device_pos after normalization; "
                "name-based index rebuild is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.power_flow_seed_converged = False
        if not self.flat_start:
            seed_start = time.perf_counter()
            stage_start = time.perf_counter()
            self._apply_measurement_seed_to_network()
            self._record_profile_time("seed.apply_measurements", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            if self.power_flow_linear_solver:
                setattr(self.network, "_se_power_flow_linear_solver", self.power_flow_linear_solver)
            self.power_flow_seed_converged = bool(self._run_power_flow_seed(self.network, self.params, self.e_file))
            self._record_profile_time("seed.lf", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            self._refresh_file_state_from_network()
            self._record_profile_time("seed.refresh_file_state", time.perf_counter() - stage_start)
            self._record_profile_time("seed.total", time.perf_counter() - seed_start)
        stage_start = time.perf_counter()
        self.node_voltage_measurements = self._node_voltage_measurements()
        self.node_degrees = self._node_incident_degrees()
        self.reference_pos = self._select_reference_positions()
        self.references = self.reference_pos
        self.ref_idx = {int(pos) for pos in self.reference_pos}
        self.reference_voltage_by_pos = {
            int(pos): self.node_voltage_measurements[int(self._ac_node_ids[int(pos)])]
            for pos in self.reference_pos
            if 0 <= int(pos) < self._ac_node_ids.size
            and int(self._ac_node_ids[int(pos)]) in self.node_voltage_measurements
        }
        self.reference_angle_by_pos = self._reference_angle_offsets()
        self._build_zero_tie_state_layout()
        self._record_profile_time("init.state_layout", time.perf_counter() - stage_start)
        ppc = self._ac_ppc_dict()
        gen_rows = self._required_array_attr("_ac_generator_power_rows", dtype=np.int64, context="finalize_prepare")
        load_rows = self._required_array_attr("_ac_load_power_rows", dtype=np.int64, context="finalize_prepare")
        self.initial_gen_p_array, self.initial_gen_q_array = self._ppc_generator_pseudo_power_arrays(
            ppc,
            gen_rows,
        )
        load_node_pos = self._required_array_attr("_ac_load_power_node_pos", dtype=np.int64, context="finalize_prepare")
        load_voltage = (
            self.file_voltage[load_node_pos.astype(np.intp, copy=False)]
            if load_node_pos.size
            else np.asarray([], dtype=np.float64)
        )
        self.initial_load_p_array, self.initial_load_q_array = self._ppc_load_pseudo_power_arrays(
            ppc,
            load_rows,
            load_voltage,
        )
        self.n_generator_power = int(gen_rows.size)
        self.n_load_power = int(load_rows.size)
        self.zero_current_i = self._required_array_attr("_ac_zero_current_i", dtype=np.int32, context="finalize_prepare")
        self.zero_current_j = self._required_array_attr("_ac_zero_current_j", dtype=np.int32, context="finalize_prepare")
        self.n_switch_current = int(self.zero_current_i.size)
        self.switch_current_idx_array = np.arange(self.n_switch_current, dtype=np.int32)
        self.switch_balance_end_pos = np.concatenate((self.zero_current_i, self.zero_current_j)).astype(
            np.int64,
            copy=False,
        )
        self.switch_balance_end_current_idx = np.concatenate(
            (self.switch_current_idx_array, self.switch_current_idx_array)
        )
        self.switch_balance_sign = np.concatenate(
            (
                np.ones(self.n_switch_current, dtype=np.float64),
                -np.ones(self.n_switch_current, dtype=np.float64),
            )
        )
        self.generator_power_idx_array = np.arange(self.n_generator_power, dtype=np.int32)
        self.load_power_idx_array = np.arange(self.n_load_power, dtype=np.int32)
        shunt_rows = self._required_array_attr("_ac_shunt_device_rows", dtype=np.int64, context="finalize_prepare")
        if shunt_rows.size:
            shunt_table = np.asarray(ppc["shunt"], dtype=np.float64)
            control_type = shunt_table[shunt_rows.astype(np.intp, copy=False), SHUNT_COLS["control_type"]].astype(
                np.int64,
                copy=False,
            )
            v_mask = control_type == SHUNT_V
            voltage_control_rows = shunt_rows[v_mask]
            voltage_control_names = np.asarray(getattr(self, "_ac_shunt_device_names", ()), dtype=object)[v_mask]
            shunt_node_pos = self._required_array_attr("_ac_shunt_device_node_pos", dtype=np.int32, context="finalize_prepare")
            q_mask = control_type == SHUNT_Q
            self.fixed_shunt_q_injection_array = np.bincount(
                shunt_node_pos[q_mask],
                weights=shunt_table[
                    shunt_rows[q_mask].astype(np.intp, copy=False),
                    SHUNT_COLS["q_set"],
                ],
                minlength=self.n_nodes,
            ).astype(np.float64, copy=False)
            self.shunt_q_pos_array = shunt_node_pos[v_mask].astype(np.int32, copy=False)
            self.initial_shunt_q_array = shunt_table[
                voltage_control_rows.astype(np.intp, copy=False),
                SHUNT_COLS["q"],
            ].astype(np.float64, copy=False)
        else:
            voltage_control_rows = np.asarray([], dtype=np.int64)
            voltage_control_names = np.asarray([], dtype=object)
            self.fixed_shunt_q_injection_array = np.zeros(self.n_nodes, dtype=np.float64)
            self.shunt_q_pos_array = np.asarray([], dtype=np.int32)
            self.initial_shunt_q_array = np.asarray([], dtype=np.float64)
        self._ac_voltage_control_shunt_names = voltage_control_names
        self.n_shunt_q = int(voltage_control_rows.size)
        self.shunt_q_idx_array = np.arange(self.n_shunt_q, dtype=np.int32)
        acac_rows = self._required_array_attr("_ac_acac_power_rows", dtype=np.int64, context="finalize_prepare")
        if acac_rows.size:
            acac_table = np.asarray(ppc.get("acac", np.zeros((0, len(ACAC_COLS)))), dtype=np.float64)[
                acac_rows.astype(np.intp, copy=False)
            ]
            acac_p_from = acac_table[:, ACAC_COLS["i_p"]].astype(np.float64, copy=True)
            acac_q_from = acac_table[:, ACAC_COLS["i_q"]].astype(np.float64, copy=True)
            acac_p_to = acac_table[:, ACAC_COLS["j_p"]].astype(np.float64, copy=True)
            acac_q_to = acac_table[:, ACAC_COLS["j_q"]].astype(np.float64, copy=True)
            p_set = acac_table[:, ACAC_COLS["p_set"]]
            i_q_set = acac_table[:, ACAC_COLS["i_q_set"]]
            j_q_set = acac_table[:, ACAC_COLS["j_q_set"]]
            missing_power = (np.abs(acac_p_from) <= 1e-12) & (np.abs(acac_p_to) <= 1e-12)
            if np.any(missing_power):
                acac_p_from[missing_power] = p_set[missing_power]
                acac_p_to[missing_power] = -p_set[missing_power]
            missing_q_from = np.abs(acac_q_from) <= 1e-12
            missing_q_to = np.abs(acac_q_to) <= 1e-12
            if np.any(missing_q_from):
                acac_q_from[missing_q_from] = i_q_set[missing_q_from]
            if np.any(missing_q_to):
                acac_q_to[missing_q_to] = j_q_set[missing_q_to]
            self.initial_acac_p_from_array = acac_p_from
            self.initial_acac_q_from_array = acac_q_from
            self.initial_acac_p_to_array = acac_p_to
            self.initial_acac_q_to_array = acac_q_to
        else:
            self.initial_acac_p_from_array = np.asarray([], dtype=np.float64)
            self.initial_acac_q_from_array = np.asarray([], dtype=np.float64)
            self.initial_acac_p_to_array = np.asarray([], dtype=np.float64)
            self.initial_acac_q_to_array = np.asarray([], dtype=np.float64)
        self.n_acac_power = int(acac_rows.size)
        self.acac_power_idx_array = np.arange(self.n_acac_power, dtype=np.int32)
        self.generator_balance_minus_ones = -np.ones(self.n_generator_power, dtype=np.float64)
        self.load_balance_ones = np.ones(self.n_load_power, dtype=np.float64)
        self.shunt_balance_minus_ones = -np.ones(self.n_shunt_q, dtype=np.float64)
        self.acac_balance_ones = np.ones(self.n_acac_power, dtype=np.float64)
        self.base_switch_re = self.n_angle + self.n_voltage
        self.base_switch_im = self.base_switch_re + self.n_switch_current
        self.base_gen_p = self.base_switch_im + self.n_switch_current
        self.base_gen_q = self.base_gen_p + self.n_generator_power
        self.base_load_p = self.base_gen_q + self.n_generator_power
        self.base_load_q = self.base_load_p + self.n_load_power
        self.base_shunt_q = self.base_load_q + self.n_load_power
        self.base_acac_p_from = self.base_shunt_q + self.n_shunt_q
        self.base_acac_q_from = self.base_acac_p_from + self.n_acac_power
        self.base_acac_p_to = self.base_acac_q_from + self.n_acac_power
        self.base_acac_q_to = self.base_acac_p_to + self.n_acac_power
        self.n_state = self.base_acac_q_to + self.n_acac_power
        self._state_meta_arrays = None
        self._state_meta_cache = None
        self._state_labels_cache = None

        stage_start = time.perf_counter()
        if not hasattr(self, "_ac_measurement_plan_pos_by_ppc_row"):
            self._build_measurement_plan_lookup_arrays()
        self._record_profile_time("init.measurement_plan_lookup", time.perf_counter() - stage_start)

        stage_start = time.perf_counter()
        if bool(getattr(self, "_array_only_runtime", False)):
            self._state_meta_arrays = None
        else:
            self._state_meta_arrays = self._build_state_meta_arrays()
        self._state_meta_cache = None
        self._state_labels_cache = None
        self._record_profile_time("init.state_meta_arrays", time.perf_counter() - stage_start)

        stage_start = time.perf_counter()
        self.Y = self._build_y_matrix()
        self._prepare_y_row_cache()
        self._record_profile_time("init.network_matrices", time.perf_counter() - stage_start)
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        stage_start = time.perf_counter()
        self._seed_power_state_arrays_from_measurements()
        self._record_profile_time("init.seed_power_states", time.perf_counter() - stage_start)
        raw_tbl_ac0 = getattr(self.measurements, "table", None)
        self._raw_input_max_idx = (
            int(np.max(raw_tbl_ac0.idx))
            if (raw_tbl_ac0 is not None and int(np.asarray(raw_tbl_ac0.idx).size) > 0)
            else 0
        )
        if prepare_active_measurements:
            stage_start = time.perf_counter()
            self._add_pseudo_power_measurements()
            self._add_power_balance_constraint_measurements()
            self._add_acac_loss_balance_constraints()
            self._add_zero_impedance_loop_rank_pseudo_measurements()
            self._record_profile_time("init.add_pseudo_measurements", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            self._refresh_active_measurement_indexes()
            self._record_profile_time("init.refresh_active_measurements", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            fast_cache_args = None
            fast_observability = self._fast_active_observability_certificate()
            if fast_observability is None:
                self._add_targeted_observability_pseudo_measurements()
            else:
                self._initial_observability_cache = fast_observability
                initial_state = self.initial_state()
                active_plan_tables = self._active_measurement_plan_tables_ref()
                initial_h = self.jacobian_sparse(initial_state, active_plan_tables)
                fast_cache_args = (fast_observability, initial_state, active_plan_tables, initial_h)
            self._record_profile_time("init.targeted_observability_pseudo", time.perf_counter() - stage_start)
            if fast_cache_args is not None:
                self._cache_observability_matrix(*fast_cache_args)
        else:
            base_table = _measurement_table_from_measurements(self.measurements)
            empty_rows = np.asarray([], dtype=np.int64)
            empty_table = measurement_table_take(base_table, empty_rows, rows_by_device_type_code={})
            self.active_measurements = self._measurement_sequence_from_table(
                empty_table,
                normalized=getattr(self.measurements, "normalized", False),
            )
            self.active_measurement_table = empty_table
            self.active_measurement_rows = np.array([], dtype=np.int64)
            self.active_z = np.array([], dtype=np.float64)
            self.active_weight = np.array([], dtype=np.float64)
            self.active_uniform_weight = None
            self.active_weights_are_uniform = False
            self._active_rows_by_device_type_code = {}
            self._branch_transformer_vector_plan_cache = {}
            self._simple_jacobian_plan_cache = {}
            self._zero_current_vector_plan_cache = {}
            self._generator_measurement_plan_cache = {}
            self._acac_measurement_plan_cache = {}
            self._balance_measurement_plan_cache = {}
            self._active_branch_transformer_vector_plan = None
            self._active_simple_jacobian_plan = None
            self._active_zero_current_vector_plan = None
            self._active_generator_measurement_plan = None
            self._active_acac_measurement_plan = None
            self._active_balance_measurement_plan = None
            self._active_normal_pattern = None
            self._active_normal_assembly_plan = None
            self._active_lower_normal_plan = None
            self.active_measurements_are_vectorized = False
        self._prepared = True
        return self

    def _warn_required_runtime_missing(self, name: str, context: str) -> None:
        message = (
            f"AC SE requires {name} during {context}; object-network/no-PPC fallback is disabled."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        raise RuntimeError(message)

    def _required_array_attr(self, name: str, *, dtype=None, context: str = "runtime") -> np.ndarray:
        if not hasattr(self, name):
            self._warn_required_runtime_missing(name, context)
        value = getattr(self, name)
        if value is None:
            self._warn_required_runtime_missing(name, context)
        return np.asarray(value, dtype=dtype)

    def _reset_subclass_measurement_plan_caches(self) -> None:
        self._active_branch_transformer_vector_plan = None
        self._active_zero_current_vector_plan = None
        self._active_simple_jacobian_plan = None
        self._active_balance_measurement_plan = None
        self._active_generator_measurement_plan = None
        self._active_acac_measurement_plan = None
        self._branch_transformer_vector_plan_cache = {}
        self._simple_jacobian_plan_cache = {}
        self._zero_current_vector_plan_cache = {}
        self._generator_measurement_plan_cache = {}
        self._acac_measurement_plan_cache = {}
        self._balance_measurement_plan_cache = {}

    def measurement_device_counts(self) -> Dict[int, int]:
        """Return AC measurement-device counts in AC plan order."""
        def size(name: str) -> int:
            return int(np.asarray(getattr(self, name, ())).size)

        node_count = size("_ac_node_plan_pos") or size("_ac_node_names")
        zero_count = size("_ac_zero_branch_plan_i")
        break_count = size("_ac_break_plan_i")
        return {
            DEVICE_TYPE_ACNode: node_count,
            DEVICE_TYPE_ACPowerBalance: node_count,
            DEVICE_TYPE_ACBranch: size("_ac_branch_plan_i"),
            DEVICE_TYPE_ACTransformer: size("_ac_transformer_plan_i"),
            DEVICE_TYPE_ACThreeWindingTransformer: size("_ac_three_winding_transformer_plan_i"),
            DEVICE_TYPE_ACLoad: size("_ac_load_plan_node_pos"),
            DEVICE_TYPE_ACGenerator: size("_ac_generator_plan_node_pos"),
            DEVICE_TYPE_ACZeroBranch: zero_count,
            DEVICE_TYPE_ACZeroBranchConstraint: zero_count,
            DEVICE_TYPE_ACBreak: break_count,
            DEVICE_TYPE_ACBreakConstraint: break_count,
            DEVICE_TYPE_ACACConverter: size("_ac_acac_plan_i"),
        }

    def _dead_or_inactive_device_info(self) -> Tuple[Dict[int, set], Dict[int, Dict[str, float]]]:
        """按需返回原始 AC 模型中处于死岛或停运状态（未进入活岛求解计划）的设备名集合与电压基准。"""
        ppc = self._ac_ppc_dict()
        name_key_by_code = {
            DEVICE_TYPE_ACNode: "bus_name",
            DEVICE_TYPE_ACBranch: "branch_name",
            DEVICE_TYPE_ACTransformer: "transformer_name",
            DEVICE_TYPE_ACThreeWindingTransformer: "three_winding_transformer_name",
            DEVICE_TYPE_ACLoad: "load_name",
            DEVICE_TYPE_ACGenerator: "gen_name",
            DEVICE_TYPE_ACZeroBranch: "zero_branch_name",
            DEVICE_TYPE_ACBreak: "break_name",
            DEVICE_TYPE_ACSwitch: "switch_name",
            DEVICE_TYPE_ACACConverter: "acac_name",
        }
        plan_rows_by_code = getattr(self, "_ac_measurement_plan_rows_by_type_code", {}) or {}
        dead_names: Dict[int, set] = {}
        dead_scales: Dict[int, Dict[str, object]] = {}
        bus_arr = np.asarray(ppc.get("bus", np.zeros((0, len(BUS_COLS)))), dtype=np.float64)
        vbase_by_bus_id: Dict[int, float] = {}
        if bus_arr.ndim == 2 and bus_arr.shape[0] > 0:
            for b_r in range(bus_arr.shape[0]):
                vb_b = float(bus_arr[b_r, BUS_COLS["vbase"]])
                if math.isfinite(vb_b) and vb_b > 0.0:
                    vbase_by_bus_id[int(bus_arr[b_r, BUS_COLS["idx"]])] = float(self.u_scale) * vb_b
        node_ref_by_code = {
            DEVICE_TYPE_ACBranch: ("branch", (BRANCH_COLS["i_node"],)),
            DEVICE_TYPE_ACTransformer: ("transformer", (TRANSFORMER_COLS["i_node"], TRANSFORMER_COLS["j_node"])),
            DEVICE_TYPE_ACThreeWindingTransformer: (
                "three_winding_transformer",
                (
                    THREE_WINDING_TRANSFORMER_COLS["i_node"],
                    THREE_WINDING_TRANSFORMER_COLS["j_node"],
                    THREE_WINDING_TRANSFORMER_COLS["k_node"],
                ),
            ),
            DEVICE_TYPE_ACLoad: ("load", (LOAD_COLS["node"],)),
            DEVICE_TYPE_ACGenerator: ("gen", (GEN_COLS["node"],)),
            DEVICE_TYPE_ACZeroBranch: ("zero_branch", (ZERO_BRANCH_COLS["i_node"],)),
            DEVICE_TYPE_ACBreak: ("break", (BREAK_COLS["i_node"],)),
            DEVICE_TYPE_ACSwitch: ("switch", (SWITCH_COLS["i_node"],)),
            DEVICE_TYPE_ACACConverter: ("acac", (ACAC_COLS["i_node"], ACAC_COLS["j_node"])),
        }
        for code, name_key in name_key_by_code.items():
            all_names = np.asarray(ppc.get(name_key, ()), dtype=object)
            n_total = int(all_names.size)
            if n_total == 0:
                continue
            if code == DEVICE_TYPE_ACSwitch:
                # ACSwitch 不进入求解器计划表，直接从拓扑 alive_mask 推导真实存活刀闸，避免误将活刀闸全判为死设备
                _ac_topo_arr = ppc.get("_topology_arrays")
                alive_mask = np.zeros(n_total, dtype=bool)
                if (
                    _ac_topo_arr is not None
                    and hasattr(_ac_topo_arr, "devices")
                    and "switch" in _ac_topo_arr.devices
                ):
                    _ac_sw_m = np.asarray(_ac_topo_arr.devices["switch"].alive_mask, dtype=bool)
                    if _ac_sw_m.size == n_total:
                        alive_mask = _ac_sw_m
            else:
                alive_rows = np.asarray(plan_rows_by_code.get(int(code), ()), dtype=np.int64)
                alive_mask = np.zeros(n_total, dtype=bool)
                if alive_rows.size:
                    in_range = (alive_rows >= 0) & (alive_rows < n_total)
                    if np.any(in_range):
                        alive_mask[alive_rows[in_range].astype(np.intp, copy=False)] = True
            dead_rows = np.flatnonzero(~alive_mask)
            if dead_rows.size == 0:
                continue
            d_set = set()
            scale_map: Dict[str, object] = {}
            dev_tbl = None
            dev_node_cols: Tuple[int, ...] = ()
            if code in node_ref_by_code:
                tbl_k, dev_node_cols = node_ref_by_code[code]
                cand_tbl = np.asarray(ppc.get(tbl_k, ()), dtype=np.float64)
                if cand_tbl.ndim == 2 and dev_node_cols and cand_tbl.shape[1] > max(dev_node_cols):
                    dev_tbl = cand_tbl
            for r in dead_rows.tolist():
                nm = str(all_names[r])
                if not nm:
                    continue
                d_set.add(nm)
                if code == DEVICE_TYPE_ACNode and r < bus_arr.shape[0]:
                    vb = float(bus_arr[r, BUS_COLS["vbase"]])
                    if math.isfinite(vb) and vb > 0.0:
                        scale_map[nm] = float(self.u_scale) * vb
                elif dev_tbl is not None and r < dev_tbl.shape[0]:
                    if len(dev_node_cols) == 1:
                        vb_dev = vbase_by_bus_id.get(int(dev_tbl[r, dev_node_cols[0]]))
                        if vb_dev is not None and vb_dev > 0.0:
                            scale_map[nm] = vb_dev
                    else:
                        vb_tuple = tuple(vbase_by_bus_id.get(int(dev_tbl[r, col_k])) for col_k in dev_node_cols)
                        if any(v is not None and v > 0.0 for v in vb_tuple):
                            scale_map[nm] = vb_tuple
            if d_set:
                dead_names[int(code)] = d_set
            if scale_map:
                dead_scales[int(code)] = scale_map
        return dead_names, dead_scales

    def measurement_device_names(self, requested_codes=None) -> Dict[int, np.ndarray]:
        """Return AC measurement-device names in the same plan order as device_pos."""
        requested = None if requested_codes is None else {int(code) for code in requested_codes}
        ppc = self._ac_ppc_dict()
        name_key_by_code = {
            DEVICE_TYPE_ACNode: "bus_name",
            DEVICE_TYPE_ACBranch: "branch_name",
            DEVICE_TYPE_ACTransformer: "transformer_name",
            DEVICE_TYPE_ACThreeWindingTransformer: "three_winding_transformer_name",
            DEVICE_TYPE_ACLoad: "load_name",
            DEVICE_TYPE_ACGenerator: "gen_name",
            DEVICE_TYPE_ACZeroBranch: "zero_branch_name",
            DEVICE_TYPE_ACBreak: "break_name",
            DEVICE_TYPE_ACACConverter: "acac_name",
            DEVICE_TYPE_ACZeroBranchConstraint: "zero_branch_name",
            DEVICE_TYPE_ACBreakConstraint: "break_name",
            DEVICE_TYPE_ACPowerBalance: "bus_name",
        }
        result: Dict[int, np.ndarray] = {}
        for code, rows in (getattr(self, "_ac_measurement_plan_rows_by_type_code", {}) or {}).items():
            code = int(code)
            if requested is not None and code not in requested:
                continue
            name_key = name_key_by_code.get(code)
            if name_key is None:
                continue
            result[code] = self._ppc_names_for_rows(
                ppc.get(name_key, np.asarray([], dtype=object)),
                np.asarray(rows, dtype=np.int64),
            )
        return result

    @staticmethod
    def _freeze_plan_readonly_arrays(plan: Dict[str, Any]) -> Dict[str, Any]:
        """将编译后量测计划字典中的固定整数坐标/布尔掩码数组设为只读，解锁 SparseJacobianBuilder O(1) 身份短路。"""
        if not isinstance(plan, dict):
            return plan
        for k, v in list(plan.items()):
            if k == "handled_mask":
                continue
            if isinstance(v, np.ndarray) and v.dtype.kind in ("i", "u", "b") and v.flags.writeable:
                if v.base is not None:
                    v = np.array(v, copy=True)
                    plan[k] = v
                v.flags.writeable = False
        return plan

    def _vector_plans_for_measurement_plan_tables(
        self,
        plan_tables: Dict[str, MeasurementPlanTable],
    ) -> Dict[str, Dict[str, np.ndarray]]:
        if self._measurement_plan_tables_are_active(plan_tables):
            if getattr(self, "_active_branch_transformer_vector_plan", None) is None:
                self._active_branch_transformer_vector_plan = self._freeze_plan_readonly_arrays(
                    self._build_branch_transformer_vector_plan_from_table(
                        plan_tables["branch_transformer"]
                    )
                )
            if getattr(self, "_active_zero_current_vector_plan", None) is None:
                self._active_zero_current_vector_plan = self._freeze_plan_readonly_arrays(
                    self._build_zero_current_vector_plan_from_table(
                        plan_tables["zero_current"]
                    )
                )
            if getattr(self, "_active_simple_jacobian_plan", None) is None:
                self._active_simple_jacobian_plan = self._freeze_plan_readonly_arrays(
                    self._build_simple_jacobian_plan_from_table(
                        plan_tables["simple"]
                    )
                )
            if getattr(self, "_active_balance_measurement_plan", None) is None:
                self._active_balance_measurement_plan = self._freeze_plan_readonly_arrays(
                    self._build_balance_measurement_plan_from_table(
                        plan_tables["balance"]
                    )
                )
            if getattr(self, "_active_generator_measurement_plan", None) is None:
                self._active_generator_measurement_plan = self._freeze_plan_readonly_arrays(
                    self._build_generator_measurement_plan_from_table(
                        plan_tables["generator"]
                    )
                )
            if getattr(self, "_active_acac_measurement_plan", None) is None:
                self._active_acac_measurement_plan = self._freeze_plan_readonly_arrays(
                    self._build_acac_measurement_plan_from_table(
                        plan_tables["acac"]
                    )
                )
            return {
                "branch_transformer": self._active_branch_transformer_vector_plan,
                "zero_current": self._active_zero_current_vector_plan,
                "simple": self._active_simple_jacobian_plan,
                "balance": self._active_balance_measurement_plan,
                "generator": self._active_generator_measurement_plan,
                "acac": self._active_acac_measurement_plan,
            }
        aux_cache = getattr(self, "_aux_vector_plans_cache", None)
        if aux_cache is None:
            aux_cache = {}
            self._aux_vector_plans_cache = aux_cache
        pt_sig = (
            id(plan_tables.get("branch_transformer")),
            id(plan_tables.get("zero_current")),
            id(plan_tables.get("simple")),
            id(plan_tables.get("balance")),
            id(plan_tables.get("generator")),
            id(plan_tables.get("acac")),
            id(getattr(self, "_ac_node_plan_pos", None)),
        )
        pt_key = id(plan_tables)
        hit = aux_cache.get(pt_key)
        if hit is not None and hit[0] is plan_tables and hit[1] == pt_sig:
            return hit[2]
        built = {
            "branch_transformer": self._freeze_plan_readonly_arrays(
                self._build_branch_transformer_vector_plan_from_table(
                    plan_tables["branch_transformer"]
                )
            ),
            "zero_current": self._freeze_plan_readonly_arrays(
                self._build_zero_current_vector_plan_from_table(plan_tables["zero_current"])
            ),
            "simple": self._freeze_plan_readonly_arrays(
                self._build_simple_jacobian_plan_from_table(plan_tables["simple"])
            ),
            "balance": self._freeze_plan_readonly_arrays(
                self._build_balance_measurement_plan_from_table(plan_tables["balance"])
            ),
            "generator": self._freeze_plan_readonly_arrays(
                self._build_generator_measurement_plan_from_table(plan_tables["generator"])
            ),
            "acac": self._freeze_plan_readonly_arrays(
                self._build_acac_measurement_plan_from_table(plan_tables["acac"])
            ),
        }
        if len(aux_cache) >= 8:
            aux_cache.clear()
        aux_cache[pt_key] = (plan_tables, pt_sig, built)
        return built

    def _invalidate_ac_angle_measurements_in_table(self, table: Optional[MeasurementTable]) -> None:
        """强制屏蔽交流系统全部相角量测，确保不进入种子、活跃量测或状态估计。"""
        if table is None:
            return
        n_rows = int(np.asarray(table.idx).size)
        if n_rows == 0:
            return
        hit = np.zeros(n_rows, dtype=bool)
        ang_arr = getattr(table, "angle_mask", None)
        if ang_arr is not None and int(np.asarray(ang_arr).size) == n_rows:
            hit |= np.asarray(ang_arr, dtype=bool)
        mt_arr = getattr(table, "meas_type_code", None)
        if mt_arr is not None and int(np.asarray(mt_arr).size) == n_rows:
            hit |= np.asarray(mt_arr, dtype=np.int16) == MEAS_TYPE_AC_ANGLE_IGNORED
        if not np.any(hit):
            return
        table.valid[hit] = False
        status_arr = measurement_table_status_code(table)
        status_arr[hit] = MEAS_STATUS_INVALID
        meas_seq = getattr(self, "measurements", None)
        if isinstance(meas_seq, list) and list.__len__(meas_seq) == n_rows:
            for r_i in np.flatnonzero(hit).tolist():
                m_obj = list.__getitem__(meas_seq, int(r_i))
                m_obj.valid = False
                m_obj.status = MEAS_STATUS_INVALID

    def _refresh_active_measurement_indexes(self) -> None:
        """Rebuild active measurement arrays and vectorized measurement plans."""
        self._initial_observability_cache = None
        pre_tbl = getattr(self.measurements, "table", None)
        if pre_tbl is not None:
            self._invalidate_ac_angle_measurements_in_table(pre_tbl)
        active_view = build_active_measurement_view(
            self.measurements,
            table_builder=_measurement_table_from_measurements,
            materialize_measurements=False,
        )
        table = active_view.source_table
        active_table = active_view.table
        self.measurement_table = table
        self._max_measurement_idx = int(table.idx.max()) if table.idx.size else 0
        self.active_measurements = active_view.measurements
        self.active_measurement_rows = active_view.source_rows
        self.active_measurement_table = active_table
        self.active_z = active_view.z
        self.active_weight = active_view.weight
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._active_rows_by_device_type_code = active_view.rows_by_device_type_code
        self._branch_transformer_vector_plan_cache = {}
        self._simple_jacobian_plan_cache = {}
        self._zero_current_vector_plan_cache = {}
        self._generator_measurement_plan_cache = {}
        self._acac_measurement_plan_cache = {}
        self._balance_measurement_plan_cache = {}
        active_plan_tables = self._active_measurement_plan_tables(active_table)
        self._active_measurement_plan_tables_cache = active_plan_tables
        self._active_branch_transformer_vector_plan = self._build_branch_transformer_vector_plan_from_table(
            active_plan_tables["branch_transformer"]
        )
        self._branch_transformer_vector_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_branch_transformer_vector_plan,
        )
        self._active_simple_jacobian_plan = self._build_simple_jacobian_plan_from_table(
            active_plan_tables["simple"]
        )
        self._simple_jacobian_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_simple_jacobian_plan,
        )
        self._active_zero_current_vector_plan = self._build_zero_current_vector_plan_from_table(
            active_plan_tables["zero_current"]
        )
        self._zero_current_vector_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_zero_current_vector_plan,
        )
        self._active_generator_measurement_plan = self._build_generator_measurement_plan_from_table(
            active_plan_tables["generator"]
        )
        self._generator_measurement_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_generator_measurement_plan,
        )
        self._active_acac_measurement_plan = self._build_acac_measurement_plan_from_table(
            active_plan_tables["acac"]
        )
        self._acac_measurement_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_acac_measurement_plan,
        )
        self._active_balance_measurement_plan = self._build_balance_measurement_plan_from_table(
            active_plan_tables["balance"]
        )
        self._balance_measurement_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_balance_measurement_plan,
        )
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        self._observability_matrix_cache = None
        self._invalidate_active_key_caches()
        self._weak_direction_candidate_jacobian_cache = None
        self._invalidate_estimate_factor_caches()
        self._last_bad_data_cache = None
        self._last_estimate_aat_runtime = None
        self.active_measurements_are_vectorized = bool(
            np.all(
                self._active_branch_transformer_vector_plan["handled_mask"]
                | self._active_simple_jacobian_plan["handled_mask"]
                | self._active_zero_current_vector_plan["handled_mask"]
                | self._active_generator_measurement_plan["handled_mask"]
                | self._active_acac_measurement_plan["handled_mask"]
                | self._active_balance_measurement_plan["handled_mask"]
            )
        )

    def _incremental_update_active_measurement_indexes(
        self,
        appended_measurements: Sequence[Measurement],
        *,
        source_row_start: Optional[int] = None,
        master_table: Optional[MeasurementTable] = None,
    ) -> bool:
        if not appended_measurements:
            return True
        if not hasattr(self, "active_measurements"):
            self._warn_missing_required_active_measurements("incremental active measurement update")
            return False
        appended_table = _measurement_table_from_measurements(appended_measurements)
        appended_w = np.asarray(appended_table.weight, dtype=np.float64)
        if np.any(
            (~np.asarray(appended_table.valid, dtype=bool))
            | (~np.isfinite(appended_w))
            | (appended_w <= 0.0)
        ):
            return False
        appended_device_pos = getattr(appended_table, "device_pos", None)
        if appended_device_pos is None or np.asarray(appended_device_pos).size != int(appended_table.idx.size):
            warnings.warn(
                "AC SE incremental active update requires appended measurement device_pos; "
                "name-based index rebuild is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            return False
        master_table = master_table if master_table is not None else getattr(
            self,
            "measurement_table",
            getattr(self.measurements, "table", None),
        )
        active_table = getattr(self, "active_measurement_table", getattr(self.active_measurements, "table", None))
        if master_table is None or active_table is None:
            return False
        source_row_start = int(len(master_table.idx) if source_row_start is None else source_row_start)
        if len(master_table.idx) != source_row_start:
            return False
        if len(active_table.idx) != len(self.active_measurements):
            return False

        appended_view = MeasurementTableView(
            appended_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self.measurement_table = concat_measurement_tables(master_table, appended_table)
        try:
            self.measurements.table = self.measurement_table
        except AttributeError:
            pass
        active_view = append_active_measurement_view(
            build_active_measurement_view(
                self.active_measurements,
                table_builder=_measurement_table_from_measurements,
                materialize_measurements=False,
            ),
            appended_view,
            source_row_start=source_row_start,
            base_source_rows=getattr(self, "active_measurement_rows", None),
            table_builder=_measurement_table_from_measurements,
            materialize_measurements=False,
        )
        self._initial_observability_cache = None
        self._max_measurement_idx = int(self.measurement_table.idx.max()) if self.measurement_table.idx.size else 0
        self.active_measurements = active_view.measurements
        self.active_measurement_rows = active_view.source_rows
        self.active_measurement_table = active_view.table
        self.active_z = active_view.z
        self.active_weight = active_view.weight
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._active_rows_by_device_type_code = active_view.rows_by_device_type_code
        self._active_measurement_plan_tables_cache = None
        row_offset = len(active_table.idx)
        previous_branch_plan = getattr(self, "_active_branch_transformer_vector_plan", None)
        previous_simple_plan = getattr(self, "_active_simple_jacobian_plan", None)
        previous_zero_plan = getattr(self, "_active_zero_current_vector_plan", None)
        previous_generator_plan = getattr(self, "_active_generator_measurement_plan", None)
        previous_acac_plan = getattr(self, "_active_acac_measurement_plan", None)
        previous_balance_plan = getattr(self, "_active_balance_measurement_plan", None)
        self._branch_transformer_vector_plan_cache = {}
        self._simple_jacobian_plan_cache = {}
        self._zero_current_vector_plan_cache = {}
        self._generator_measurement_plan_cache = {}
        self._acac_measurement_plan_cache = {}
        self._balance_measurement_plan_cache = {}
        if previous_branch_plan is None:
            self._active_branch_transformer_vector_plan = self._branch_transformer_vector_plan(None)
        else:
            self._active_branch_transformer_vector_plan = self._merge_active_plan_dict(
                previous_branch_plan,
                self._build_branch_transformer_vector_plan(appended_view),
                row_offset=row_offset,
                row_keys=("voltage_rows", "power_rows", "current_rows"),
            )
        self._branch_transformer_vector_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_branch_transformer_vector_plan,
        )
        if previous_simple_plan is None:
            self._active_simple_jacobian_plan = self._simple_jacobian_plan(None)
        else:
            self._active_simple_jacobian_plan = self._freeze_plan_readonly_arrays(
                self._merge_active_plan_dict(
                    previous_simple_plan,
                    self._build_simple_jacobian_plan(appended_view),
                    row_offset=row_offset,
                    row_keys=(
                        "scalar_rows",
                        "value_voltage_rows",
                        "load_rows",
                        "load_p_rows",
                        "load_q_rows",
                        "load_i_rows",
                    ),
                )
            )
        self._simple_jacobian_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_simple_jacobian_plan,
        )
        if previous_zero_plan is None:
            self._active_zero_current_vector_plan = self._zero_current_vector_plan(None)
        else:
            self._active_zero_current_vector_plan = self._merge_active_plan_dict(
                previous_zero_plan,
                self._build_zero_current_vector_plan(appended_view),
                row_offset=row_offset,
                row_keys=(
                    "voltage_rows",
                    "power_rows",
                    "current_rows",
                ),
            )
        self._zero_current_vector_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_zero_current_vector_plan,
        )
        if previous_generator_plan is None:
            self._active_generator_measurement_plan = self._generator_measurement_plan(None)
        else:
            self._active_generator_measurement_plan = self._merge_active_plan_dict(
                previous_generator_plan,
                self._build_generator_measurement_plan(appended_view),
                row_offset=row_offset,
                row_keys=("value_rows",),
            )
        self._generator_measurement_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_generator_measurement_plan,
        )
        if previous_acac_plan is None:
            self._active_acac_measurement_plan = self._acac_measurement_plan(None)
        else:
            self._active_acac_measurement_plan = self._merge_active_plan_dict(
                previous_acac_plan,
                self._build_acac_measurement_plan(appended_view),
                row_offset=row_offset,
                row_keys=("value_rows",),
            )
        self._acac_measurement_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_acac_measurement_plan,
        )
        if previous_balance_plan is None:
            self._active_balance_measurement_plan = self._balance_measurement_plan(None)
        else:
            tail_balance_plan = self._build_balance_measurement_plan(appended_view)
            if int(np.asarray(tail_balance_plan.get("rows", ())).size) == 0:
                merged_balance = dict(previous_balance_plan)
                merged_balance["handled_mask"] = np.concatenate(
                    (
                        np.asarray(previous_balance_plan["handled_mask"], dtype=bool),
                        np.asarray(tail_balance_plan["handled_mask"], dtype=bool),
                    )
                )
                self._active_balance_measurement_plan = merged_balance
            else:
                self._active_balance_measurement_plan = self._build_balance_measurement_plan(self.active_measurements)
        self._balance_measurement_plan_cache[id(self.active_measurements)] = (
            self.active_measurements,
            self._active_balance_measurement_plan,
        )
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        self._observability_matrix_cache = None
        self._invalidate_active_key_caches()
        self._weak_direction_candidate_jacobian_cache = None
        self._invalidate_estimate_factor_caches()
        self._last_bad_data_cache = None
        self._last_estimate_aat_runtime = None
        self.active_measurements_are_vectorized = bool(
            np.all(
                self._active_branch_transformer_vector_plan["handled_mask"]
                | self._active_simple_jacobian_plan["handled_mask"]
                | self._active_zero_current_vector_plan["handled_mask"]
                | self._active_generator_measurement_plan["handled_mask"]
                | self._active_acac_measurement_plan["handled_mask"]
                | self._active_balance_measurement_plan["handled_mask"]
            )
        )
        return True

    @staticmethod
    def _merge_active_plan_dict(
        head: Dict[str, object],
        tail: Dict[str, object],
        *,
        row_offset: int,
        row_keys: Sequence[str],
        mapped_row_keys: Sequence[str] = (),
    ) -> Dict[str, object]:
        row_key_tuple = tuple(row_keys)
        mapped_key_tuple = tuple(mapped_row_keys)
        merged: Dict[str, object] = {}
        for key, head_value in head.items():
            tail_value = tail[key]
            if head_value is None and tail_value is None:
                merged[key] = None
                continue
            if head_value is None or tail_value is None:
                merged[key] = head_value if tail_value is None else tail_value
                continue
            if isinstance(head_value, (bool, np.bool_)) or isinstance(tail_value, (bool, np.bool_)):
                merged[key] = bool(head_value) or bool(tail_value)
                continue
            if key in row_key_tuple:
                merged[key] = np.concatenate(
                    (
                        np.asarray(head_value, dtype=np.int64),
                        np.asarray(tail_value, dtype=np.int64) + int(row_offset),
                    )
                ).astype(np.int64, copy=False)
                continue
            if key in mapped_key_tuple:
                mapped = np.asarray(head_value, dtype=np.int32).copy()
                tail_rows = np.asarray(tail_value, dtype=np.int32)
                valid = tail_rows >= 0
                mapped[valid] = tail_rows[valid] + int(row_offset)
                merged[key] = mapped
                continue
            merged[key] = np.concatenate((np.asarray(head_value), np.asarray(tail_value)))
        return merged

    def _normalize_measurements(self, measurements: Optional[Sequence[Measurement]]) -> List[Measurement]:
        if measurements is None:
            self._active_measurement_table_ref()
            return None
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            return measurements
        if isinstance(measurements, list):
            active = getattr(self, "active_measurements", None)
            active_table = getattr(active, "table", None)
            if (
                isinstance(active, MeasurementList)
                and active_table is not None
                and len(active_table.idx) == len(active)
            ):
                cache = getattr(self, "_active_measurement_object_row_cache", None)
                cache_key = (id(active), len(active))
                if cache is None or cache[0] != cache_key:
                    cache = (cache_key, {id(meas): row for row, meas in enumerate(active)})
                    self._active_measurement_object_row_cache = cache
                id_to_row = cache[1]
                rows = np.asarray([id_to_row.get(id(meas), -1) for meas in measurements], dtype=np.int64)
                if rows.size and np.all(rows >= 0):
                    return take_measurement_view(active, rows)
                if rows.size == 0:
                    return take_measurement_view(active, rows)
            return measurements
        return list(measurements)

    def _measurement_vectors(self, measurements) -> Tuple[np.ndarray, np.ndarray]:
        if isinstance(measurements, dict) or isinstance(measurements, MeasurementPlanTable):
            table = self._common_measurement_plan_table(measurements).table
            return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)
        if measurements is None:
            table = self._active_measurement_table_ref()
            return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)
        table = getattr(measurements, "table", None)
        if table is not None and len(table.value) == len(measurements):
            return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)
        return (
            np.asarray([meas.value for meas in measurements], dtype=np.float64),
            np.asarray([meas.weight for meas in measurements], dtype=np.float64),
        )

    def _load_network(self, e_file: Path) -> SimpleNamespace:
        """Read the AC case into PPC/base/topology only."""
        source = Path(e_file).resolve()
        ppc = build_ac_ppc_with_topology_from_e_file(source)
        return _build_ac_se_ppc_namespace(ppc, source)

    @staticmethod
    def _run_power_flow_seed(network, params: StateEstimationParameters, e_file: Path) -> bool:
        """Run one AC load-flow solve so non-flat SE starts from a measured operating point."""
        seed_tol = max(float(params.power_flow_tol), 1e-6)
        try:
            ppc = ACStateEstimator._power_flow_seed_ppc_from_network(network)
        except RuntimeError:
            return False
        from algorithm_parameters import PowerFlowParameters

        lf_params = PowerFlowParameters(
            tol=seed_tol,
            max_iter=int(params.power_flow_max_iter),
            min_voltage=float(params.power_flow_min_voltage),
            divergence_threshold=1e6,
            zero_impedance_threshold=float(getattr(params, "zero_impedance_threshold", 5e-4)),
        )
        calc = ACPowerFlowCalc(
            ppc,
            parameters=lf_params,
            linear_solver=getattr(network, "_se_power_flow_linear_solver", None),
        )
        calc.skip_lf_result = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        rc = calc.run(result_mode="none")
                    except TypeError as exc:
                        if "result_mode" not in str(exc):
                            raise
                        rc = calc.run()
            if rc != 0 or not calc.converged:
                return False
            if not ACStateEstimator._power_flow_seed_calc_is_physical(ppc, calc, float(params.power_flow_min_voltage)):
                return False
            ACStateEstimator._apply_power_flow_seed_calc_state_to_network(network, ppc, calc)
            return True
        except Exception:
            return False

    @staticmethod
    def _power_flow_seed_state_is_physical(
        ppc: Dict[str, Any],
        theta: np.ndarray,
        voltage: np.ndarray,
        min_voltage: float = 0.1,
    ) -> bool:
        """校验种子潮流解是否处于物理可行域，拦截跨周期跳圈（|θ|>2π）及支路反相幽灵解（Δθ>120°）。"""
        th = np.asarray(theta, dtype=np.float64).ravel()
        vm = np.asarray(voltage, dtype=np.float64).ravel()
        if th.size == 0 or vm.size != th.size:
            return False
        if not (np.all(np.isfinite(th)) and np.all(np.isfinite(vm))):
            return False
        bus = ppc.get("bus")
        if isinstance(bus, np.ndarray) and bus.shape[0] == th.size:
            alive = (bus[:, BUS_COLS["run_stat"]] != 0.0) & (vm > 0.0)
        else:
            alive = vm > 0.0
        if not np.any(alive):
            return False
        v_alive = vm[alive]
        if float(np.min(v_alive)) < max(0.25, float(min_voltage)) or float(np.max(v_alive)) > 1.85:
            return False
        th_alive = th[alive]
        # 拒绝 Newton 迭代发生整圈/多圈跨周期跳越的非物理展开相角解
        if float(np.max(np.abs(th_alive))) > 2.0 * np.pi:
            return False
        # 校验所有常规活线路与零移相活变压器的两端相角差（折叠至 [-π, π] 后不得超过 120° 反相极限）
        if isinstance(bus, np.ndarray) and bus.shape[0] == th.size:
            bus_idx_arr = bus[:, BUS_COLS["idx"]].astype(np.int64, copy=False)
            max_id = int(np.max(bus_idx_arr)) if bus_idx_arr.size else 0
            if max_id >= 0 and max_id <= 5_000_000:
                idx2row = np.full(max_id + 1, -1, dtype=np.int64)
                idx2row[bus_idx_arr] = np.arange(bus_idx_arr.size, dtype=np.int64)
            else:
                idx2row = None
            max_diff_rad = (2.0 * np.pi) / 3.0  # 120 deg
            for key, cols, check_shift in (
                ("branch", BRANCH_COLS, False),
                ("transformer", TRANSFORMER_COLS, True),
            ):
                tbl = ppc.get(key)
                if not isinstance(tbl, np.ndarray) or tbl.size == 0:
                    continue
                m_run = tbl[:, cols["run_stat"]] != 0.0
                if check_shift and "shift" in cols:
                    m_run = m_run & (np.abs(tbl[:, cols["shift"]]) < 1.0e-6)
                if not np.any(m_run):
                    continue
                ni = tbl[m_run, cols["i_node"]].astype(np.int64, copy=False)
                nj = tbl[m_run, cols["j_node"]].astype(np.int64, copy=False)
                if idx2row is not None:
                    valid_e = (ni >= 0) & (ni <= max_id) & (nj >= 0) & (nj <= max_id)
                    ri = np.where(valid_e, idx2row[np.clip(ni, 0, max_id)], -1)
                    rj = np.where(valid_e, idx2row[np.clip(nj, 0, max_id)], -1)
                else:
                    id_map = {int(b_id): r_i for r_i, b_id in enumerate(bus_idx_arr.tolist())}
                    ri = np.fromiter((id_map.get(int(u), -1) for u in ni.tolist()), dtype=np.int64, count=ni.size)
                    rj = np.fromiter((id_map.get(int(v), -1) for v in nj.tolist()), dtype=np.int64, count=nj.size)
                ok_e = (ri >= 0) & (rj >= 0)
                if np.any(ok_e):
                    ri_ok = ri[ok_e]
                    rj_ok = rj[ok_e]
                    both_alive = alive[ri_ok] & alive[rj_ok]
                    if np.any(both_alive):
                        dth = np.abs(np.remainder((th[ri_ok[both_alive]] - th[rj_ok[both_alive]]) + np.pi, 2.0 * np.pi) - np.pi)
                        if float(np.max(dth)) > max_diff_rad:
                            return False
        return True

    @staticmethod
    def _power_flow_seed_calc_is_physical(ppc: Dict[str, Any], calc, min_voltage: float = 0.1) -> bool:
        """从收敛的 ACPowerFlowCalc 实例提取节点状态并校验物理合理性。"""
        if hasattr(calc, "x") and hasattr(calc, "_extract_state_vars"):
            theta, voltage, _phi_re, _phi_im = calc._extract_state_vars(calc.x, update_cache=False)
            return ACStateEstimator._power_flow_seed_state_is_physical(ppc, theta, voltage, min_voltage=min_voltage)
        res = getattr(calc, "result", None)
        if isinstance(res, dict) and isinstance(res.get("bus"), np.ndarray) and res["bus"].size:
            bus_r = res["bus"]
            return ACStateEstimator._power_flow_seed_state_is_physical(
                ppc,
                bus_r[:, BUS_COLS["angle"]],
                bus_r[:, BUS_COLS["voltage"]],
                min_voltage=min_voltage,
            )
        return True

    @staticmethod
    def _copy_ppc_for_power_flow_seed(ppc):
        copied = dict(ppc)
        for key in ("bus", "gen", "load"):
            value = ppc.get(key)
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
        for key, value in ppc.items():
            if isinstance(value, dict):
                copied[key] = dict(value)
        return copied

    @staticmethod
    def _power_flow_seed_ppc_from_network(network):
        source = getattr(network, "ppc", None)
        if not (isinstance(source, dict) and source.get("format") == "ac_ppc_v1"):
            message = "AC SE power-flow seeding requires a PPC-backed network; object-network fallback is disabled."
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            raise RuntimeError(message)
        ppc = ACStateEstimator._copy_ppc_for_power_flow_seed(source)
        seed_rows = getattr(network, "_se_power_flow_seed_rows", None)
        if seed_rows is None:
            warnings.warn(
                "AC SE power-flow seeding requires cached PPC seed rows; measurement-object scan is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            ACStateEstimator._apply_power_flow_seed_rows_to_ppc(ppc, seed_rows)
        return ppc

    @staticmethod
    def _apply_power_flow_seed_rows_to_ppc(ppc, seed_rows) -> None:
        bus = ppc.get("bus")
        if bus is None:
            return
        if not isinstance(seed_rows, dict):
            warnings.warn(
                "AC SE power-flow seed requires packed key arrays; row tuple fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        measurement_key = np.asarray(seed_rows.get("measurement_key", ()), dtype=np.int64)
        device_row = np.asarray(seed_rows.get("ppc_row", ()), dtype=np.int64)
        values = np.asarray(seed_rows.get("value", ()), dtype=np.float64)
        if measurement_key.size == 0:
            return
        if device_row.size != measurement_key.size or values.size != measurement_key.size:
            warnings.warn(
                "AC SE power-flow seed requires same-sized measurement_key, ppc_row and value arrays.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        meas_mask = (1 << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS) - 1
        device_key = measurement_key >> _ACTIVE_MEASUREMENT_KEY_MEAS_BITS
        meas_type = (measurement_key & meas_mask).astype(np.int16, copy=False)
        device_type = (device_key >> _ACTIVE_DEVICE_KEY_POS_BITS).astype(np.int16, copy=False)

        gen = ppc.get("gen")
        load = ppc.get("load")

        def valid_rows(mask: np.ndarray, row_count: int) -> Tuple[np.ndarray, np.ndarray]:
            rows = device_row[mask]
            valid = (rows >= 0) & (rows < row_count)
            return rows[valid].astype(np.intp, copy=False), values[mask][valid]

        bus_idx = None
        bus_order = None
        sorted_bus_idx = None

        def set_bus_voltage_by_idx(node_idx_values: np.ndarray, voltage_values: np.ndarray) -> None:
            nonlocal bus_idx, bus_order, sorted_bus_idx
            if node_idx_values.size == 0:
                return
            if bus_idx is None:
                bus_idx = bus[:, BUS_COLS["idx"]].astype(np.int64, copy=False)
                bus_order = np.argsort(bus_idx, kind="stable")
                sorted_bus_idx = bus_idx[bus_order]
            node_idx_values = np.asarray(node_idx_values, dtype=np.int64)
            pos = np.searchsorted(sorted_bus_idx, node_idx_values)
            in_range = pos < sorted_bus_idx.size
            if not np.any(in_range):
                return
            valid_pos = pos[in_range]
            valid_nodes = node_idx_values[in_range]
            hit = sorted_bus_idx[valid_pos] == valid_nodes
            if not np.any(hit):
                return
            bus_rows = bus_order[valid_pos[hit]].astype(np.intp, copy=False)
            bus[bus_rows, BUS_COLS["voltage"]] = np.maximum(voltage_values[in_range][hit], 0.0)

        mask = (device_type == DEVICE_TYPE_ACNode) & (meas_type == MEAS_TYPE_V)
        rows, row_values = valid_rows(mask, bus.shape[0])
        if rows.size:
            bus[rows, BUS_COLS["voltage"]] = np.maximum(row_values, 0.0)

        if isinstance(gen, np.ndarray) and gen.size:
            gen_device = device_type == DEVICE_TYPE_ACGenerator
            mask = gen_device & (meas_type == MEAS_TYPE_P_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                gen[rows, GEN_COLS["p_set"]] = row_values
                gen[rows, GEN_COLS["p"]] = row_values
            mask = gen_device & (meas_type == MEAS_TYPE_Q_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                gen[rows, GEN_COLS["q_set"]] = row_values
                gen[rows, GEN_COLS["q"]] = row_values
            mask = gen_device & (meas_type == MEAS_TYPE_V_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                voltage = np.maximum(row_values, 0.0)
                gen[rows, GEN_COLS["v_set"]] = voltage
                set_bus_voltage_by_idx(gen[rows, GEN_COLS["node"]], voltage)
            mask = gen_device & (meas_type == MEAS_TYPE_I_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                gen[rows, GEN_COLS["current"]] = row_values

        if isinstance(load, np.ndarray) and load.size:
            load_device = device_type == DEVICE_TYPE_ACLoad
            mask = load_device & (meas_type == MEAS_TYPE_P_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                load[rows, LOAD_COLS["pbase"]] = 1.0
                load[rows, LOAD_COLS["pv0"]] = row_values
                load[rows, LOAD_COLS["pv1"]] = 0.0
                load[rows, LOAD_COLS["pv2"]] = 0.0
                load[rows, LOAD_COLS["p"]] = row_values
            mask = load_device & (meas_type == MEAS_TYPE_Q_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                load[rows, LOAD_COLS["qbase"]] = 1.0
                load[rows, LOAD_COLS["qv0"]] = row_values
                load[rows, LOAD_COLS["qv1"]] = 0.0
                load[rows, LOAD_COLS["qv2"]] = 0.0
                load[rows, LOAD_COLS["q"]] = row_values
            mask = load_device & (meas_type == MEAS_TYPE_V_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                set_bus_voltage_by_idx(load[rows, LOAD_COLS["node"]], row_values)
            mask = load_device & (meas_type == MEAS_TYPE_I_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                load[rows, LOAD_COLS["current"]] = row_values

    @staticmethod
    def _overlay_power_flow_seed_result_ppc(seed_ppc, result):
        if not isinstance(result, dict):
            return seed_ppc
        for key in (
            "bus",
            "gen",
            "load",
            "shunt",
            "branch",
            "transformer",
            "three_winding_transformer",
            "zero_branch",
            "switch",
            "break",
        ):
            value = result.get(key)
            if isinstance(value, np.ndarray):
                seed_ppc[key] = value
        return seed_ppc

    @staticmethod
    def _apply_power_flow_seed_ppc_to_network(network, ppc) -> None:
        network.ppc = ppc
        if hasattr(network, "topology"):
            network.topology = ppc.get("_topology_arrays", network.topology)

    @staticmethod
    def _apply_power_flow_seed_calc_state_to_network(network, ppc, calc) -> None:
        if hasattr(calc, "x") and hasattr(calc, "_extract_state_vars"):
            theta, voltage, _phi_re, _phi_im = calc._extract_state_vars(calc.x, update_cache=False)
            bus = ppc.get("bus")
            if isinstance(bus, np.ndarray) and bus.size:
                bus[:, BUS_COLS["voltage"]] = np.asarray(voltage, dtype=np.float64)
                bus[:, BUS_COLS["angle"]] = np.asarray(theta, dtype=np.float64)
            ACStateEstimator._apply_power_flow_seed_ppc_to_network(network, ppc)
            return
        result_ppc = ACStateEstimator._overlay_power_flow_seed_result_ppc(ppc, getattr(calc, "result", None))
        ACStateEstimator._apply_power_flow_seed_ppc_to_network(network, result_ppc)

    def _refresh_file_state_from_network(self) -> None:
        ppc = self._ac_ppc_dict()
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        topology = ppc.get("_topology_arrays")
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "file-state refresh")
        bus_solver_pos = self._topology_bus_solver_pos(topology)
        file_theta = np.zeros(self.n_nodes, dtype=np.float64)
        file_voltage = np.ones(self.n_nodes, dtype=np.float64)
        bus_solver_pos = np.asarray(bus_solver_pos, dtype=np.int32)
        offsets = np.asarray(topology.bus_node_offsets, dtype=np.int64)
        starts = offsets[:-1]
        valid = (
            (bus_solver_pos >= 0)
            & (bus_solver_pos < self.n_nodes)
            & (starts < offsets[1:])
        )
        if np.any(valid):
            solver_pos = bus_solver_pos[valid].astype(np.intp, copy=False)
            node_rows = np.asarray(topology.bus_node_indices, dtype=np.int64)[starts[valid]].astype(np.intp, copy=False)
            voltage = bus[node_rows, BUS_COLS["voltage"]]
            voltage = np.maximum(np.where(voltage != 0.0, voltage, 1.0), self.voltage_floor)
            file_voltage[solver_pos] = voltage
            file_theta[solver_pos] = bus[node_rows, BUS_COLS["angle"]]
        self.file_theta = file_theta
        self.file_voltage = file_voltage

    def _apply_measurement_seed_to_network(self) -> None:
        """Apply valid normalized measurements to network fields used by the LF seed."""
        seed_rows = getattr(self, "_power_flow_seed_rows", None)
        if seed_rows is not None:
            setattr(self.network, "_se_power_flow_seed_rows", seed_rows)
            self._ac_ppc_dict()
            return
        warnings.warn(
            "AC SE power-flow seeding requires cached PPC seed rows; measurement-object scan is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _measurement_table_to_meas_ppc(self, table: MeasurementTable) -> Dict:
        """Create measurement PPC arrays for explicit measurement sequences."""
        row_count = int(table.idx.size)
        device_name_array = np.asarray(table.device_name, dtype=object)
        if row_count and int(device_name_array.size) == row_count:
            device_names, device_name_id = np.unique(device_name_array, return_inverse=True)
            device_name_id = device_name_id.astype(np.int64, copy=False)
        elif row_count:
            device_name_id = getattr(table, "device_name_id", None)
            if device_name_id is None or np.asarray(device_name_id).size != row_count:
                device_name_id = np.full(row_count, -1, dtype=np.int64)
            else:
                device_name_id = np.asarray(device_name_id, dtype=np.int64).copy()
            dn_dict_ac = getattr(table, "device_names", None)
            if dn_dict_ac is not None and int(np.asarray(dn_dict_ac).size) > 0:
                device_names = np.asarray(dn_dict_ac, dtype=object).copy()
            else:
                device_names = np.asarray([], dtype=object)
        else:
            device_names = np.asarray([], dtype=object)
            device_name_id = np.asarray([], dtype=np.int64)
        meas_type_code = getattr(table, "meas_type_code", None)
        if meas_type_code is None or np.asarray(meas_type_code).size != row_count:
            warnings.warn(
                "AC SE measurement PPC export requires meas_type_code; string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            meas_type_code = np.zeros(row_count, dtype=np.int16)
            table.meas_type_code = meas_type_code
        status_code = measurement_table_status_code(table)
        meas = np.zeros((row_count, len(MEAS_COLS)), dtype=np.float64)
        if row_count:
            meas[:, MEAS_COLS["idx"]] = np.asarray(table.idx, dtype=np.float64)
            meas[:, MEAS_COLS["device_type_code"]] = np.asarray(table.device_type_code, dtype=np.float64)
            meas[:, MEAS_COLS["device_name_id"]] = device_name_id.astype(np.float64, copy=False)
            meas[:, MEAS_COLS["meas_type_code"]] = np.asarray(meas_type_code, dtype=np.float64)
            meas[:, MEAS_COLS["weight"]] = np.asarray(table.weight, dtype=np.float64)
            meas[:, MEAS_COLS["valid"]] = np.asarray(table.valid, dtype=np.float64)
            meas[:, MEAS_COLS["value"]] = np.asarray(table.value, dtype=np.float64)
            meas[:, MEAS_COLS["status"]] = np.asarray(status_code, dtype=np.float64)
            meas[:, MEAS_COLS["angle_mask"]] = np.asarray(table.angle_mask, dtype=np.float64)
            meas[:, MEAS_COLS["source_row"]] = np.arange(row_count, dtype=np.float64)
        table.device_name_id = device_name_id
        return {
            "format": "meas_ppc_v1",
            "source": str(Path(getattr(self, "meas_file", "")).resolve()) if getattr(self, "meas_file", None) else "",
            "meas": meas,
            "meas_cols": MEAS_COLS,
            "meas_type_codes": MEAS_TYPE_CODES,
            "idx_array": np.asarray(table.idx, dtype=np.int64),
            "weight_array": np.asarray(table.weight, dtype=np.float64),
            "valid_array": np.asarray(table.valid, dtype=bool),
            "value_array": np.asarray(table.value, dtype=np.float64),
            "status_array": np.asarray(status_code, dtype=np.int16),
            "device_type_code_array": np.asarray(table.device_type_code, dtype=np.int16),
            "device_name_id_array": device_name_id,
            "meas_type_code_array": np.asarray(meas_type_code, dtype=np.int16),
            "angle_mask_array": np.asarray(table.angle_mask, dtype=bool),
            "name": np.asarray(table.name, dtype=object),
            "device_type": np.asarray(table.device_type, dtype=object),
            "device_name": device_name_array,
            "device_names": np.asarray(device_names, dtype=object),
            "meas_type": np.asarray(table.meas_type, dtype=object),
            "rows_by_device_type_code": rows_by_device_type_code(table),
            "normalized": bool(getattr(getattr(self, "measurements", None), "normalized", False)),
        }

    def _measurement_name_arrays_by_type_code(self) -> Dict[int, np.ndarray]:
        self._ensure_measurement_plan_lookup_arrays()
        rows_by_code = getattr(self, "_ac_measurement_plan_rows_by_type_code", None)
        if not rows_by_code:
            return {}
        ppc = self._ac_ppc_dict()
        name_key_by_code = {
            DEVICE_TYPE_ACNode: "bus_name",
            DEVICE_TYPE_ACBranch: "branch_name",
            DEVICE_TYPE_ACTransformer: "transformer_name",
            DEVICE_TYPE_ACThreeWindingTransformer: "three_winding_transformer_name",
            DEVICE_TYPE_ACLoad: "load_name",
            DEVICE_TYPE_ACGenerator: "gen_name",
            DEVICE_TYPE_ACZeroBranch: "zero_branch_name",
            DEVICE_TYPE_ACBreak: "break_name",
            DEVICE_TYPE_ACACConverter: "acac_name",
            DEVICE_TYPE_ACZeroBranchConstraint: "zero_branch_name",
            DEVICE_TYPE_ACBreakConstraint: "break_name",
            DEVICE_TYPE_ACPowerBalance: "bus_name",
        }
        name_arrays_by_code: Dict[int, np.ndarray] = {}
        for code, rows in rows_by_code.items():
            name_key = name_key_by_code.get(int(code))
            if name_key is None:
                continue
            name_arrays_by_code[int(code)] = self._ppc_names_for_rows(
                ppc.get(name_key, np.asarray([], dtype=object)),
                np.asarray(rows, dtype=np.int64),
            )
        return name_arrays_by_code

    def _attach_meas_ppc_device_pos(self) -> None:
        meas_ppc = getattr(self, "meas_ppc", None)
        if not isinstance(meas_ppc, dict):
            return
        name_arrays_by_code = self._measurement_name_arrays_by_type_code()
        if not name_arrays_by_code:
            return
        device_pos = attach_device_pos_from_name_arrays(meas_ppc, name_arrays_by_code)
        table = getattr(getattr(self, "measurements", None), "table", None)
        if table is not None and int(getattr(table, "idx", np.asarray([])).size) == int(device_pos.size):
            table.device_pos = device_pos

    def _measurement_device_pos_array(
        self,
        table: MeasurementTable,
        device_pos_by_type_code: Optional[Dict[int, Dict[str, int]]] = None,
    ) -> np.ndarray:
        """Resolve each measurement row to the compact device position used by plan arrays."""
        precomputed = getattr(table, "device_pos", None)
        if precomputed is not None:
            precomputed = np.asarray(precomputed, dtype=np.int64)
            if precomputed.size == int(table.idx.size):
                return precomputed
        meas_ppc = getattr(self, "meas_ppc", None)
        if isinstance(meas_ppc, dict):
            ppc_device_pos = meas_ppc.get("device_pos")
            if isinstance(ppc_device_pos, np.ndarray) and int(ppc_device_pos.size) == int(table.idx.size):
                table.device_pos = np.asarray(ppc_device_pos, dtype=np.int64)
                return table.device_pos
        n_rows = int(table.idx.size)
        device_pos = np.empty(n_rows, dtype=np.int64)
        device_pos.fill(-1)
        if n_rows:
            warnings.warn(
                "AC SE measurement device_pos is missing; name-id/string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        table.device_pos = device_pos
        return device_pos

    def _node_scale_arrays_by_pos(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cache_key = (
            int(getattr(self, "n_nodes", 0)),
            id(getattr(self, "_ac_node_vbase_by_pos", None)),
            float(self.p_base_kW),
            float(self.u_scale),
            float(self.i_scale),
        )
        cached = getattr(self, "_ac_node_scale_by_pos_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        n_nodes = int(getattr(self, "n_nodes", 0))
        node_idx_by_pos = np.empty(n_nodes, dtype=np.int64)
        node_idx_by_pos.fill(-1)
        voltage_scale = np.empty(n_nodes, dtype=np.float64)
        voltage_scale.fill(np.nan)
        current_scale = np.empty(n_nodes, dtype=np.float64)
        current_scale.fill(np.nan)
        valid = np.zeros(n_nodes, dtype=bool)
        node_ids = np.asarray(getattr(self, "_ac_node_ids", np.asarray([], dtype=np.int64)), dtype=np.int64)
        node_vbase = np.asarray(getattr(self, "_ac_node_vbase_by_pos", np.asarray([], dtype=np.float64)), dtype=np.float64)
        count = min(n_nodes, node_ids.size, node_vbase.size)
        if count:
            vbase_values = node_vbase[:count].astype(np.float64, copy=False)
            valid[:count] = np.isfinite(vbase_values) & (vbase_values > 0.0)
            node_idx_by_pos[:count] = node_ids[:count]
            voltage_scale[:count] = self.u_scale * vbase_values
            current_base = np.ones(count, dtype=np.float64)
            positive = np.abs(vbase_values) > 1e-12
            if np.any(positive):
                current_base[positive] = self.p_base_kW / (
                    1000.0 * math.sqrt(3.0) * np.abs(vbase_values[positive])
                )
            current_scale[:count] = self.i_scale * current_base
            current_scale[:count][~valid[:count]] = np.nan
            voltage_scale[:count][~valid[:count]] = np.nan
        result = (valid, voltage_scale, current_scale, node_idx_by_pos)
        self._ac_node_scale_by_pos_cache = (cache_key, result)
        return result

    @staticmethod
    def _values_for_plan_pos(values: np.ndarray, plan_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.asarray(plan_pos, dtype=np.int64)
        out = np.empty(pos.size, dtype=np.int64)
        out.fill(-1)
        valid = (pos >= 0) & (pos < int(values.size))
        if np.any(valid):
            out[valid] = values[pos[valid].astype(np.intp, copy=False)]
        return valid, out

    def _solver_pos_for_node_idx(self, node_idx: int) -> int:
        lookup_ids = np.asarray(getattr(self, "_ac_node_id_lookup_ids", ()), dtype=np.int64)
        lookup_pos = np.asarray(getattr(self, "_ac_node_id_lookup_pos", ()), dtype=np.int64)
        if lookup_ids.size == 0 or lookup_pos.size == 0:
            return -1
        pos = int(np.searchsorted(lookup_ids, int(node_idx)))
        if pos < lookup_ids.size and int(lookup_ids[pos]) == int(node_idx):
            return int(lookup_pos[pos])
        return -1

    def _measurement_scale_for_codes(
        self,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
        rows_by_code: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return row availability, scale, from-node-pos and to-node-pos using integer metadata only."""
        device_type_code = np.asarray(device_type_code, dtype=np.int16)
        device_pos = np.asarray(device_pos, dtype=np.int64)
        meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
        n_rows = int(device_type_code.size)
        available = np.zeros(n_rows, dtype=bool)
        scale = np.ones(n_rows, dtype=np.float64)
        from_pos = np.empty(n_rows, dtype=np.int64)
        to_pos = np.empty(n_rows, dtype=np.int64)
        from_pos.fill(-1)
        to_pos.fill(-1)
        node_valid, node_voltage_scale, node_current_scale, _node_idx_by_pos = self._node_scale_arrays_by_pos()

        def rows_for(device_code: int) -> np.ndarray:
            if rows_by_code is not None:
                rows = rows_by_code.get(int(device_code))
                if rows is None:
                    return np.asarray([], dtype=np.int64)
                return np.asarray(rows, dtype=np.int64)
            return np.flatnonzero(device_type_code == int(device_code)).astype(np.int64, copy=False)

        def apply_node(rows: np.ndarray, node_plan_pos: np.ndarray, voltage_code: int) -> None:
            if rows.size == 0:
                return
            valid_plan, node_pos = self._values_for_plan_pos(node_plan_pos, device_pos[rows])
            valid_node = valid_plan & (node_pos >= 0) & (node_pos < node_valid.size)
            if np.any(valid_node):
                valid_node[valid_node] &= node_valid[node_pos[valid_node].astype(np.intp, copy=False)]
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            pos_valid = node_pos[valid_node].astype(np.intp, copy=False)
            from_pos[rows_valid] = pos_valid
            voltage_mask = meas_type_code[rows_valid] == int(voltage_code)
            if np.any(voltage_mask):
                v_rows = rows_valid[voltage_mask]
                available[v_rows] = True
                scale[v_rows] = node_voltage_scale[pos_valid[voltage_mask]]

        def apply_terminal(rows: np.ndarray, i_plan_pos: np.ndarray, j_plan_pos: np.ndarray) -> None:
            if rows.size == 0:
                return
            i_valid_plan, i_pos = self._values_for_plan_pos(i_plan_pos, device_pos[rows])
            j_valid_plan, j_pos = self._values_for_plan_pos(j_plan_pos, device_pos[rows])
            valid_node = (
                i_valid_plan
                & j_valid_plan
                & (i_pos >= 0)
                & (j_pos >= 0)
                & (i_pos < node_valid.size)
                & (j_pos < node_valid.size)
            )
            if np.any(valid_node):
                idx = np.flatnonzero(valid_node)
                valid_node[idx] = (
                    node_valid[i_pos[idx].astype(np.intp, copy=False)]
                    & node_valid[j_pos[idx].astype(np.intp, copy=False)]
                )
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            i_valid = i_pos[valid_node].astype(np.intp, copy=False)
            j_valid = j_pos[valid_node].astype(np.intp, copy=False)
            from_pos[rows_valid] = i_valid
            to_pos[rows_valid] = j_valid
            mtypes = meas_type_code[rows_valid]
            power_mask = (
                (mtypes == MEAS_TYPE_P_FROM)
                | (mtypes == MEAS_TYPE_Q_FROM)
                | (mtypes == MEAS_TYPE_P_TO)
                | (mtypes == MEAS_TYPE_Q_TO)
            )
            vf_mask = mtypes == MEAS_TYPE_V_FROM
            if_mask = mtypes == MEAS_TYPE_I_FROM
            vt_mask = mtypes == MEAS_TYPE_V_TO
            it_mask = mtypes == MEAS_TYPE_I_TO
            supported_mask = power_mask | vf_mask | if_mask | vt_mask | it_mask
            available[rows_valid[supported_mask]] = True
            scale[rows_valid[power_mask]] = self.p_base
            scale[rows_valid[vf_mask]] = node_voltage_scale[i_valid[vf_mask]]
            scale[rows_valid[if_mask]] = node_current_scale[i_valid[if_mask]]
            scale[rows_valid[vt_mask]] = node_voltage_scale[j_valid[vt_mask]]
            scale[rows_valid[it_mask]] = node_current_scale[j_valid[it_mask]]

        def apply_three_terminal(rows: np.ndarray) -> None:
            if rows.size == 0:
                return
            arrays = (
                self._ac_three_winding_transformer_plan_i,
                self._ac_three_winding_transformer_plan_j,
                self._ac_three_winding_transformer_plan_k,
            )
            resolved = [self._values_for_plan_pos(values, device_pos[rows]) for values in arrays]
            valid_node = np.logical_and.reduce([item[0] for item in resolved])
            positions = [item[1] for item in resolved]
            for pos_values in positions:
                valid_node &= (pos_values >= 0) & (pos_values < node_valid.size)
            if np.any(valid_node):
                idx = np.flatnonzero(valid_node)
                for pos_values in positions:
                    valid_node[idx] &= node_valid[pos_values[idx].astype(np.intp, copy=False)]
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            i_valid, j_valid, k_valid = [values[valid_node].astype(np.intp, copy=False) for values in positions]
            from_pos[rows_valid] = i_valid
            to_pos[rows_valid] = j_valid
            mtypes = meas_type_code[rows_valid]
            power_mask = np.isin(
                mtypes,
                (MEAS_TYPE_P_FROM, MEAS_TYPE_Q_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_Q_TO, MEAS_TYPE_P_THIRD, MEAS_TYPE_Q_THIRD),
            )
            supported_mask = power_mask.copy()
            scale[rows_valid[power_mask]] = self.p_base
            for v_code, i_code, terminal_pos_values in (
                (MEAS_TYPE_V_FROM, MEAS_TYPE_I_FROM, i_valid),
                (MEAS_TYPE_V_TO, MEAS_TYPE_I_TO, j_valid),
                (MEAS_TYPE_V_THIRD, MEAS_TYPE_I_THIRD, k_valid),
            ):
                mask = mtypes == v_code
                supported_mask |= mask
                scale[rows_valid[mask]] = node_voltage_scale[terminal_pos_values[mask]]
                if v_code == MEAS_TYPE_V_THIRD and np.any(mask):
                    # V_THIRD 归属第三绕组母线 k_node，避免误计入高压侧 i_node 电压先验
                    from_pos[rows_valid[mask]] = k_valid[mask]
                mask = mtypes == i_code
                supported_mask |= mask
                scale[rows_valid[mask]] = node_current_scale[terminal_pos_values[mask]]
            available[rows_valid[supported_mask]] = True

        def apply_single(rows: np.ndarray, node_plan_pos: np.ndarray, power_codes: Tuple[int, int], voltage_code: int, current_code: int) -> None:
            if rows.size == 0:
                return
            valid_plan, node_pos = self._values_for_plan_pos(node_plan_pos, device_pos[rows])
            valid_node = valid_plan & (node_pos >= 0) & (node_pos < node_valid.size)
            if np.any(valid_node):
                valid_node[valid_node] &= node_valid[node_pos[valid_node].astype(np.intp, copy=False)]
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            pos_valid = node_pos[valid_node].astype(np.intp, copy=False)
            from_pos[rows_valid] = pos_valid
            mtypes = meas_type_code[rows_valid]
            power_mask = (mtypes == int(power_codes[0])) | (mtypes == int(power_codes[1]))
            v_mask = mtypes == int(voltage_code)
            i_mask = mtypes == int(current_code)
            supported_mask = power_mask | v_mask | i_mask
            available[rows_valid[supported_mask]] = True
            scale[rows_valid[power_mask]] = self.p_base
            scale[rows_valid[v_mask]] = node_voltage_scale[pos_valid[v_mask]]
            scale[rows_valid[i_mask]] = node_current_scale[pos_valid[i_mask]]

        apply_node(
            rows_for(DEVICE_TYPE_ACNode),
            self._ac_node_plan_pos,
            MEAS_TYPE_V,
        )
        apply_terminal(
            rows_for(DEVICE_TYPE_ACBranch),
            self._ac_branch_plan_i,
            self._ac_branch_plan_j,
        )
        apply_terminal(
            rows_for(DEVICE_TYPE_ACTransformer),
            self._ac_transformer_plan_i,
            self._ac_transformer_plan_j,
        )
        apply_three_terminal(rows_for(DEVICE_TYPE_ACThreeWindingTransformer))
        apply_terminal(
            rows_for(DEVICE_TYPE_ACZeroBranch),
            self._ac_zero_branch_plan_i,
            self._ac_zero_branch_plan_j,
        )
        apply_terminal(
            rows_for(DEVICE_TYPE_ACBreak),
            self._ac_break_plan_i,
            self._ac_break_plan_j,
        )
        apply_terminal(
            rows_for(DEVICE_TYPE_ACACConverter),
            self._ac_acac_plan_i,
            self._ac_acac_plan_j,
        )
        acac_rows_sc = rows_for(DEVICE_TYPE_ACACConverter)
        if acac_rows_sc.size:
            valid_ac_p, acac_i_p = self._values_for_plan_pos(self._ac_acac_plan_i, device_pos[acac_rows_sc])
            loss_m_ac = valid_ac_p & (meas_type_code[acac_rows_sc] == MEAS_TYPE_P_LOSS_BALANCE)
            if np.any(loss_m_ac):
                sel_loss_ac = acac_rows_sc[loss_m_ac]
                available[sel_loss_ac] = True
                scale[sel_loss_ac] = self.p_base
                from_pos[sel_loss_ac] = acac_i_p[loss_m_ac]
        apply_single(
            rows_for(DEVICE_TYPE_ACGenerator),
            self._ac_generator_plan_node_pos,
            (MEAS_TYPE_P_GEN, MEAS_TYPE_Q_GEN),
            MEAS_TYPE_V_GEN,
            MEAS_TYPE_I_GEN,
        )
        apply_single(
            rows_for(DEVICE_TYPE_ACLoad),
            self._ac_load_plan_node_pos,
            (MEAS_TYPE_P_LOAD, MEAS_TYPE_Q_LOAD),
            MEAS_TYPE_V_LOAD,
            MEAS_TYPE_I_LOAD,
        )
        bal_rows_ac = rows_for(DEVICE_TYPE_ACPowerBalance)
        if bal_rows_ac.size:
            pos_b_ac = device_pos[bal_rows_ac]
            mt_b_ac = meas_type_code[bal_rows_ac]
            valid_b_ac = (
                (pos_b_ac >= 0)
                & (pos_b_ac < node_valid.size)
                & ((mt_b_ac == MEAS_TYPE_P_BALANCE) | (mt_b_ac == MEAS_TYPE_Q_BALANCE))
            )
            if np.any(valid_b_ac):
                idx_b_ac = np.flatnonzero(valid_b_ac)
                valid_b_ac[idx_b_ac] &= node_valid[pos_b_ac[idx_b_ac].astype(np.intp, copy=False)]
            if np.any(valid_b_ac):
                sel_b_ac = bal_rows_ac[valid_b_ac]
                available[sel_b_ac] = True
                scale[sel_b_ac] = self.p_base
                from_pos[sel_b_ac] = pos_b_ac[valid_b_ac]
        return available, scale, from_pos, to_pos

    def _measurement_voltage_node_positions_from_codes(
        self,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map voltage measurement rows to from/to solver node positions with integer metadata only."""
        device_type_code = np.asarray(device_type_code, dtype=np.int16)
        device_pos = np.asarray(device_pos, dtype=np.int64)
        meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
        n_rows = int(device_type_code.size)
        from_pos = np.full(n_rows, -1, dtype=np.int64)
        to_pos = np.full(n_rows, -1, dtype=np.int64)

        def assign_single(rows: np.ndarray, plan_values) -> None:
            if rows.size == 0:
                return
            valid, values = self._values_for_plan_pos(np.asarray(plan_values, dtype=np.int64), device_pos[rows])
            if np.any(valid):
                from_pos[rows[valid]] = values[valid]

        def assign_terminal(device_code: int, i_values, j_values) -> None:
            rows_from = np.flatnonzero(
                (device_type_code == int(device_code)) & (meas_type_code == MEAS_TYPE_V_FROM)
            ).astype(np.int64, copy=False)
            if rows_from.size:
                valid, values = self._values_for_plan_pos(np.asarray(i_values, dtype=np.int64), device_pos[rows_from])
                if np.any(valid):
                    from_pos[rows_from[valid]] = values[valid]
            rows_to = np.flatnonzero(
                (device_type_code == int(device_code)) & (meas_type_code == MEAS_TYPE_V_TO)
            ).astype(np.int64, copy=False)
            if rows_to.size:
                valid, values = self._values_for_plan_pos(np.asarray(j_values, dtype=np.int64), device_pos[rows_to])
                if np.any(valid):
                    to_pos[rows_to[valid]] = values[valid]

        assign_single(
            np.flatnonzero(
                (device_type_code == DEVICE_TYPE_ACNode) & (meas_type_code == MEAS_TYPE_V)
            ).astype(np.int64, copy=False),
            getattr(self, "_ac_node_plan_pos", np.asarray([], dtype=np.int64)),
        )
        assign_single(
            np.flatnonzero(
                (device_type_code == DEVICE_TYPE_ACGenerator) & (meas_type_code == MEAS_TYPE_V_GEN)
            ).astype(np.int64, copy=False),
            getattr(self, "_ac_generator_plan_node_pos", np.asarray([], dtype=np.int64)),
        )
        assign_single(
            np.flatnonzero(
                (device_type_code == DEVICE_TYPE_ACLoad) & (meas_type_code == MEAS_TYPE_V_LOAD)
            ).astype(np.int64, copy=False),
            getattr(self, "_ac_load_plan_node_pos", np.asarray([], dtype=np.int64)),
        )
        assign_terminal(
            DEVICE_TYPE_ACBranch,
            getattr(self, "_ac_branch_plan_i", np.asarray([], dtype=np.int64)),
            getattr(self, "_ac_branch_plan_j", np.asarray([], dtype=np.int64)),
        )
        assign_terminal(
            DEVICE_TYPE_ACTransformer,
            getattr(self, "_ac_transformer_plan_i", np.asarray([], dtype=np.int64)),
            getattr(self, "_ac_transformer_plan_j", np.asarray([], dtype=np.int64)),
        )
        assign_terminal(
            DEVICE_TYPE_ACThreeWindingTransformer,
            getattr(self, "_ac_three_winding_transformer_plan_i", np.asarray([], dtype=np.int64)),
            getattr(self, "_ac_three_winding_transformer_plan_j", np.asarray([], dtype=np.int64)),
        )
        third_rows = np.flatnonzero(
            (device_type_code == DEVICE_TYPE_ACThreeWindingTransformer)
            & (meas_type_code == MEAS_TYPE_V_THIRD)
        ).astype(np.int64, copy=False)
        if third_rows.size:
            valid, values = self._values_for_plan_pos(
                np.asarray(
                    getattr(self, "_ac_three_winding_transformer_plan_k", np.asarray([], dtype=np.int64)),
                    dtype=np.int64,
                ),
                device_pos[third_rows],
            )
            if np.any(valid):
                from_pos[third_rows[valid]] = values[valid]
        assign_terminal(
            DEVICE_TYPE_ACZeroBranch,
            getattr(self, "_ac_zero_branch_plan_i", np.asarray([], dtype=np.int64)),
            getattr(self, "_ac_zero_branch_plan_j", np.asarray([], dtype=np.int64)),
        )
        assign_terminal(
            DEVICE_TYPE_ACBreak,
            getattr(self, "_ac_break_plan_i", np.asarray([], dtype=np.int64)),
            getattr(self, "_ac_break_plan_j", np.asarray([], dtype=np.int64)),
        )
        assign_terminal(
            DEVICE_TYPE_ACACConverter,
            getattr(self, "_ac_acac_plan_i", np.asarray([], dtype=np.int64)),
            getattr(self, "_ac_acac_plan_j", np.asarray([], dtype=np.int64)),
        )
        return from_pos, to_pos

    def _measurement_ppc_rows_for_device_positions(
        self,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
    ) -> np.ndarray:
        """Return PPC table rows for measurement device positions using prepared plan row arrays."""
        device_type_code = np.asarray(device_type_code, dtype=np.int16)
        device_pos = np.asarray(device_pos, dtype=np.int64)
        out = np.full(device_type_code.size, -1, dtype=np.int64)
        rows_by_code = getattr(self, "_ac_measurement_plan_rows_by_type_code", None)
        if not rows_by_code:
            return out
        for code_int, rows in rows_by_code.items():
            rows = np.asarray(rows, dtype=np.int64)
            if rows.size == 0:
                continue
            target = np.flatnonzero(device_type_code == int(code_int)).astype(np.int64, copy=False)
            if target.size == 0:
                continue
            pos = device_pos[target]
            valid = (pos >= 0) & (pos < rows.size)
            if np.any(valid):
                out[target[valid]] = rows[pos[valid].astype(np.intp, copy=False)]
        return out

    def _plan_pos_for_ppc_rows(self, device_type_code: int, rows: np.ndarray, table_size: int) -> np.ndarray:
        """Map PPC table rows back to SE measurement plan positions for numeric key checks."""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.full(rows.size, -1, dtype=np.int64)
        plan_pos_by_row = getattr(self, "_ac_measurement_plan_pos_by_ppc_row", None)
        if plan_pos_by_row:
            lookup = plan_pos_by_row.get(int(device_type_code))
            if lookup is not None and rows.size:
                in_range = (rows >= 0) & (rows < lookup.size)
                if np.any(in_range):
                    out[in_range] = lookup[rows[in_range].astype(np.intp, copy=False)]
                return out
        rows_by_code = getattr(self, "_ac_measurement_plan_rows_by_type_code", None)
        if not rows_by_code or rows.size == 0:
            return out
        plan_rows = rows_by_code.get(int(device_type_code))
        if plan_rows is None:
            return out
        plan_rows = np.asarray(plan_rows, dtype=np.int64)
        if plan_rows.size == 0:
            return out
        lookup_size = max(int(table_size), int(np.max(plan_rows)) + 1, int(np.max(rows)) + 1)
        lookup = np.full(lookup_size, -1, dtype=np.int64)
        lookup[plan_rows.astype(np.intp, copy=False)] = np.arange(plan_rows.size, dtype=np.int64)
        in_range = (rows >= 0) & (rows < lookup.size)
        if np.any(in_range):
            out[in_range] = lookup[rows[in_range].astype(np.intp, copy=False)]
        return out

    def _voltage_best_from_arrays(
        self,
        table: MeasurementTable,
        real_mask: np.ndarray,
        device_type_code: np.ndarray,
        meas_type_code: np.ndarray,
        from_pos: np.ndarray,
        to_pos: np.ndarray,
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        _node_valid, _node_voltage_scale, _node_current_scale, node_idx_by_pos = self._node_scale_arrays_by_pos()
        real_mask = self._reference_sample_mask(table, real_mask)
        row_index = np.arange(int(table.idx.size), dtype=np.int64)
        node_best_weight = np.full(int(node_idx_by_pos.size), -np.inf, dtype=np.float64)
        node_best_value = np.zeros(int(node_idx_by_pos.size), dtype=np.float64)
        real_best_weight = np.full(int(node_idx_by_pos.size), -np.inf, dtype=np.float64)
        real_best_value = np.zeros(int(node_idx_by_pos.size), dtype=np.float64)
        table_weight = np.asarray(table.weight, dtype=np.float64)
        table_value = np.asarray(table.value, dtype=np.float64)

        sample_pos_chunks = []
        sample_val_chunks = []
        sample_weight_chunks = []

        def update_best_arrays(
            rows: np.ndarray,
            pos_values: np.ndarray,
            best_weight: np.ndarray,
            best_value: np.ndarray,
            *,
            collect_samples: bool = False,
        ) -> None:
            if rows.size == 0:
                return
            pos_values = np.asarray(pos_values, dtype=np.int64)
            in_range = (pos_values >= 0) & (pos_values < node_idx_by_pos.size)
            if not np.any(in_range):
                return
            rows_valid = rows[in_range]
            pos_valid = pos_values[in_range].astype(np.intp, copy=False)
            node_idx_values = node_idx_by_pos[pos_valid]
            valid_nodes = node_idx_values >= 0
            if not np.any(valid_nodes):
                return
            pos_valid = pos_valid[valid_nodes]
            rows_valid = rows_valid[valid_nodes]
            weights = table_weight[rows_valid]
            values = table_value[rows_valid]
            if collect_samples:
                sample_pos_chunks.append(pos_valid.astype(np.int32, copy=False))
                sample_val_chunks.append(values)
                sample_weight_chunks.append(weights)
            np.maximum.at(best_weight, pos_valid, weights)
            keep = weights >= best_weight[pos_valid]
            if np.any(keep):
                best_value[pos_valid[keep]] = values[keep]

        def best_dict(best_weight: np.ndarray, best_value: np.ndarray) -> Dict[int, float]:
            valid = np.flatnonzero(np.isfinite(best_weight) & (node_idx_by_pos >= 0)).astype(np.int64, copy=False)
            return {
                int(node_idx): float(value)
                for node_idx, value in zip(node_idx_by_pos[valid], best_value[valid])
            }

        node_v_rows = row_index[
            real_mask
            & (device_type_code == DEVICE_TYPE_ACNode)
            & (meas_type_code == MEAS_TYPE_V)
        ]
        update_best_arrays(node_v_rows, from_pos[node_v_rows], node_best_weight, node_best_value)
        update_best_arrays(node_v_rows, from_pos[node_v_rows], real_best_weight, real_best_value, collect_samples=True)

        gen_v_rows = row_index[
            real_mask
            & (device_type_code == DEVICE_TYPE_ACGenerator)
            & (meas_type_code == MEAS_TYPE_V_GEN)
        ]
        load_v_rows = row_index[
            real_mask
            & (device_type_code == DEVICE_TYPE_ACLoad)
            & (meas_type_code == MEAS_TYPE_V_LOAD)
        ]
        update_best_arrays(gen_v_rows, from_pos[gen_v_rows], real_best_weight, real_best_value, collect_samples=True)
        update_best_arrays(load_v_rows, from_pos[load_v_rows], real_best_weight, real_best_value, collect_samples=True)

        terminal_device_mask = (
            (device_type_code == DEVICE_TYPE_ACBranch)
            | (device_type_code == DEVICE_TYPE_ACTransformer)
            | (device_type_code == DEVICE_TYPE_ACThreeWindingTransformer)
            | (device_type_code == DEVICE_TYPE_ACZeroBranch)
            | (device_type_code == DEVICE_TYPE_ACBreak)
            | (device_type_code == DEVICE_TYPE_ACACConverter)
        )
        terminal_v_from_rows = row_index[real_mask & terminal_device_mask & (meas_type_code == MEAS_TYPE_V_FROM)]
        terminal_v_to_rows = row_index[real_mask & terminal_device_mask & (meas_type_code == MEAS_TYPE_V_TO)]
        update_best_arrays(terminal_v_from_rows, from_pos[terminal_v_from_rows], real_best_weight, real_best_value, collect_samples=True)
        update_best_arrays(terminal_v_to_rows, to_pos[terminal_v_to_rows], real_best_weight, real_best_value, collect_samples=True)
        terminal_v_third_rows = row_index[
            real_mask
            & (device_type_code == DEVICE_TYPE_ACThreeWindingTransformer)
            & (meas_type_code == MEAS_TYPE_V_THIRD)
        ]
        update_best_arrays(terminal_v_third_rows, from_pos[terminal_v_third_rows], real_best_weight, real_best_value, collect_samples=True)

        # 断路器/开关/零阻抗支路上的有效电压量测同时归属两端母线（若两端属不同拓扑母线则分别计入，同一母线不重复计数）
        dual_src_chunks = []
        dual_oth_chunks = []
        dual_val_chunks = []
        dual_weight_chunks = []
        tbl_dev_pos = getattr(table, "device_pos", None)
        if tbl_dev_pos is not None and int(np.asarray(tbl_dev_pos).size) == int(table.idx.size):
            dev_pos_arr = np.asarray(tbl_dev_pos, dtype=np.int64)
            for dev_code, i_attr, j_attr in (
                (DEVICE_TYPE_ACZeroBranch, "_ac_zero_branch_plan_i", "_ac_zero_branch_plan_j"),
                (DEVICE_TYPE_ACBreak, "_ac_break_plan_i", "_ac_break_plan_j"),
            ):
                i_plan = np.asarray(getattr(self, i_attr, np.asarray([], dtype=np.int64)), dtype=np.int64)
                j_plan = np.asarray(getattr(self, j_attr, np.asarray([], dtype=np.int64)), dtype=np.int64)
                if i_plan.size == 0 or j_plan.size == 0:
                    continue
                for m_code, src_plan, oth_plan in (
                    (MEAS_TYPE_V_FROM, i_plan, j_plan),
                    (MEAS_TYPE_V_TO, j_plan, i_plan),
                ):
                    tie_rows = row_index[real_mask & (device_type_code == dev_code) & (meas_type_code == m_code)]
                    if tie_rows.size == 0:
                        continue
                    v_s, s_pos = self._values_for_plan_pos(src_plan, dev_pos_arr[tie_rows])
                    v_o, o_pos = self._values_for_plan_pos(oth_plan, dev_pos_arr[tie_rows])
                    ok = (
                        v_s
                        & v_o
                        & (s_pos >= 0)
                        & (s_pos < node_idx_by_pos.size)
                        & (o_pos >= 0)
                        & (o_pos < node_idx_by_pos.size)
                    )
                    if np.any(ok):
                        dual_src_chunks.append(s_pos[ok].astype(np.int32, copy=False))
                        dual_oth_chunks.append(o_pos[ok].astype(np.int32, copy=False))
                        dual_val_chunks.append(table_value[tie_rows[ok]].astype(np.float64, copy=False))
                        dual_weight_chunks.append(table_weight[tie_rows[ok]])
        self._dual_tie_voltage_src_pos = (
            dual_src_chunks[0] if len(dual_src_chunks) == 1 else (np.concatenate(dual_src_chunks) if dual_src_chunks else np.empty(0, dtype=np.int32))
        )
        self._dual_tie_voltage_oth_pos = (
            dual_oth_chunks[0] if len(dual_oth_chunks) == 1 else (np.concatenate(dual_oth_chunks) if dual_oth_chunks else np.empty(0, dtype=np.int32))
        )
        self._dual_tie_voltage_val = (
            dual_val_chunks[0] if len(dual_val_chunks) == 1 else (np.concatenate(dual_val_chunks) if dual_val_chunks else np.empty(0, dtype=np.float64))
        )
        self._dual_tie_voltage_weight = np.concatenate(dual_weight_chunks) if dual_weight_chunks else np.empty(0)
        self._real_voltage_sample_weight = (
            sample_weight_chunks[0] if len(sample_weight_chunks) == 1
            else np.concatenate(sample_weight_chunks) if sample_weight_chunks else np.empty(0)
        )
        if sample_pos_chunks:
            self._real_voltage_sample_pos = (
                sample_pos_chunks[0] if len(sample_pos_chunks) == 1 else np.concatenate(sample_pos_chunks)
            )
            self._real_voltage_sample_val = (
                sample_val_chunks[0] if len(sample_val_chunks) == 1 else np.concatenate(sample_val_chunks)
            )
        else:
            self._real_voltage_sample_pos = np.empty(0, dtype=np.int32)
            self._real_voltage_sample_val = np.empty(0, dtype=np.float64)
        node_valid_pos = node_idx_by_pos >= 0
        self._node_voltage_measurement_pos_mask_cache = np.isfinite(node_best_weight) & node_valid_pos
        self._real_voltage_observation_pos_mask_cache = np.isfinite(real_best_weight) & node_valid_pos
        self._real_voltage_observed_solver_pos_mask_cache = None
        return best_dict(node_best_weight, node_best_value), best_dict(real_best_weight, real_best_value)

    def _power_seed_best_from_arrays(
        self,
        table: MeasurementTable,
        processable_mask: np.ndarray,
        device_type_code: np.ndarray,
        meas_type_code: np.ndarray,
        device_pos: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        def empty_seed() -> Dict[str, np.ndarray]:
            return {
                "measurement_key": np.empty(0, dtype=np.int64),
                "weight": np.empty(0, dtype=np.float64),
                "value": np.empty(0, dtype=np.float64),
            }

        row_index = np.arange(int(table.idx.size), dtype=np.int64)
        gen_power_rows = row_index[
            processable_mask
            & (device_type_code == DEVICE_TYPE_ACGenerator)
            & ((meas_type_code == MEAS_TYPE_P_GEN) | (meas_type_code == MEAS_TYPE_Q_GEN))
            & (device_pos >= 0)
        ]
        load_power_rows = row_index[
            processable_mask
            & (device_type_code == DEVICE_TYPE_ACLoad)
            & ((meas_type_code == MEAS_TYPE_P_LOAD) | (meas_type_code == MEAS_TYPE_Q_LOAD))
            & (device_pos >= 0)
        ]
        power_rows = np.concatenate((gen_power_rows, load_power_rows))
        if power_rows.size == 0:
            return empty_seed()
        key_type = device_type_code[power_rows].astype(np.int64, copy=False)
        key_pos = device_pos[power_rows].astype(np.int64, copy=False)
        key_meas = meas_type_code[power_rows].astype(np.int64, copy=False)
        keys = self._active_measurement_key_array(key_type, key_pos, key_meas)
        weight_values = np.asarray(table.weight, dtype=np.float64)[power_rows]
        value_values = np.asarray(table.value, dtype=np.float64)[power_rows]
        order = np.lexsort((-weight_values, keys))
        sorted_keys = keys[order]
        keep = np.empty(sorted_keys.size, dtype=bool)
        keep[0] = True
        if sorted_keys.size > 1:
            keep[1:] = sorted_keys[1:] != sorted_keys[:-1]
        return {
            "measurement_key": sorted_keys[keep].astype(np.int64, copy=False),
            "weight": weight_values[order][keep].astype(np.float64, copy=False),
            "value": value_values[order][keep].astype(np.float64, copy=False),
        }

    _power_flow_seed_device_meas_rules = (
        (DEVICE_TYPE_ACNode, (MEAS_TYPE_V,)),
        (
            DEVICE_TYPE_ACGenerator,
            (MEAS_TYPE_P_GEN, MEAS_TYPE_Q_GEN, MEAS_TYPE_V_GEN, MEAS_TYPE_I_GEN),
        ),
        (
            DEVICE_TYPE_ACLoad,
            (MEAS_TYPE_P_LOAD, MEAS_TYPE_Q_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD),
        ),
    )

    def _measurement_runtime_array_cache_key(self) -> Tuple[object, ...]:
        return (
            obj_id_key(self),
            id(getattr(self, "_ac_node_plan_pos", None)),
            id(getattr(self, "_ac_branch_plan_i", None)),
            id(getattr(self, "_ac_branch_plan_j", None)),
            id(getattr(self, "_ac_transformer_plan_i", None)),
            id(getattr(self, "_ac_transformer_plan_j", None)),
            id(getattr(self, "_ac_three_winding_transformer_plan_i", None)),
            id(getattr(self, "_ac_three_winding_transformer_plan_j", None)),
            id(getattr(self, "_ac_three_winding_transformer_plan_k", None)),
            id(getattr(self, "_ac_zero_branch_plan_i", None)),
            id(getattr(self, "_ac_zero_branch_plan_j", None)),
            id(getattr(self, "_ac_break_plan_i", None)),
            id(getattr(self, "_ac_break_plan_j", None)),
            id(getattr(self, "_ac_generator_plan_node_pos", None)),
            id(getattr(self, "_ac_load_plan_node_pos", None)),
            len(getattr(self, "nodes", ())),
            float(getattr(self, "p_base", 0.0)),
            float(getattr(self, "u_scale", 0.0)),
            float(getattr(self, "i_scale", 0.0)),
        )

    @staticmethod
    def _cached_measurement_runtime_arrays(
        meas_ppc: Dict,
        n_rows: int,
        cache_key: Tuple[object, ...],
    ):
        if meas_ppc.get("_ac_se_runtime_cache_key") != cache_key:
            return None
        keys = ("device_pos", "available", "scale", "from_pos", "to_pos")
        arrays = []
        for key in keys:
            value = meas_ppc.get(key)
            if not isinstance(value, np.ndarray) or int(value.size) != int(n_rows):
                return None
            arrays.append(value)
        return arrays

    def _normalize_measurements_to_pu_from_meas_ppc(self, table: MeasurementTable, meas_ppc: Dict) -> bool:
        """Normalize file-backed measurement PPC rows using numeric codes and plan positions."""
        meas = meas_ppc.get("meas")
        has_meas = isinstance(meas, np.ndarray) and meas.ndim == 2 and meas.shape[0] == table.idx.size
        cols = meas_ppc.get("meas_cols", MEAS_COLS)
        value_array = table.value
        weight_array = table.weight
        valid_array = table.valid
        status_array = measurement_table_status_code(table)
        idx_array = table.idx
        n_rows = int(value_array.size)
        device_pos = getattr(table, "device_pos", None)
        if device_pos is not None:
            device_pos = np.asarray(device_pos, dtype=np.int64)
            if int(device_pos.size) != n_rows:
                device_pos = None
        if device_pos is None:
            ppc_device_pos = meas_ppc.get("device_pos")
            if isinstance(ppc_device_pos, np.ndarray) and int(ppc_device_pos.size) == n_rows:
                device_pos = np.asarray(ppc_device_pos, dtype=np.int64)
        device_type_code_array = meas_ppc.get("device_type_code_array")
        meas_type_code_array = meas_ppc.get("meas_type_code_array")
        if not isinstance(device_type_code_array, np.ndarray) and has_meas:
            device_type_code_array = meas[:, cols["device_type_code"]].astype(np.int16, copy=False)
        if not isinstance(meas_type_code_array, np.ndarray) and has_meas:
            meas_type_code_array = meas[:, cols["meas_type_code"]].astype(np.int16, copy=False)
        if isinstance(device_type_code_array, np.ndarray):
            device_type_code_array = np.asarray(device_type_code_array, dtype=np.int16)
        if isinstance(meas_type_code_array, np.ndarray):
            meas_type_code_array = np.asarray(meas_type_code_array, dtype=np.int16)
        if (
            device_pos is None
            or not isinstance(device_type_code_array, np.ndarray)
            or not isinstance(meas_type_code_array, np.ndarray)
        ):
            return False
        if device_pos.size != n_rows or device_type_code_array.size != n_rows or meas_type_code_array.size != n_rows:
            return False

        table.device_pos = device_pos
        table.meas_type_code = meas_type_code_array
        table.device_type_code = device_type_code_array
        self._ensure_measurement_plan_lookup_arrays()
        runtime_cache_key = self._measurement_runtime_array_cache_key()
        cached_runtime = self._cached_measurement_runtime_arrays(meas_ppc, n_rows, runtime_cache_key)
        if cached_runtime is None:
            available, scale_array, from_pos, to_pos = self._measurement_scale_for_codes(
                device_type_code_array,
                device_pos,
                meas_type_code_array,
                rows_by_code=rows_by_device_type_code(table),
            )
            runtime_copy = not bool(meas_ppc.get("_mutable_runtime_arrays", False))
            meas_ppc["device_pos"] = device_pos.astype(np.int64, copy=runtime_copy)
            meas_ppc["available"] = available.astype(bool, copy=runtime_copy)
            meas_ppc["scale"] = scale_array.astype(np.float64, copy=runtime_copy)
            meas_ppc["from_pos"] = from_pos.astype(np.int64, copy=runtime_copy)
            meas_ppc["to_pos"] = to_pos.astype(np.int64, copy=runtime_copy)
            meas_ppc["_ac_se_runtime_cache_key"] = runtime_cache_key
        else:
            device_pos, available, scale_array, from_pos, to_pos = cached_runtime
            device_pos = np.asarray(device_pos, dtype=np.int64)
            available = np.asarray(available, dtype=bool)
            scale_array = np.asarray(scale_array, dtype=np.float64)
            from_pos = np.asarray(from_pos, dtype=np.int64)
            to_pos = np.asarray(to_pos, dtype=np.int64)
        table.device_pos = device_pos
        table.available = available
        table.scale = scale_array
        table.from_pos = from_pos
        table.to_pos = to_pos
        unavailable_mask = ~available

        max_idx = int(idx_array.max()) if n_rows else 0
        invalidated_mask = np.zeros(n_rows, dtype=bool)

        # ACBranch / ACTransformer / ACThreeWindingTransformer / ACLoad / ACGenerator
        # 交流电流量测（有效值，无符号 >= 0）已完整支持，由后续预过滤规则负责拦截负值与超限值。

        candidate_mask = valid_array & (weight_array > 0.0) & (status_array == MEAS_STATUS_NORMAL)
        flagged_unavailable = candidate_mask & unavailable_mask
        processable_mask = candidate_mask & (~unavailable_mask)
        if processable_mask.any():
            safe_scale = np.where(np.abs(scale_array[processable_mask]) > 1e-12, scale_array[processable_mask], 1.0)
            value_array[processable_mask] = value_array[processable_mask] / safe_scale
        table._normalized_row_mask = processable_mask.copy()

        dead_names_by_type = None
        dead_scales_by_type = None
        if flagged_unavailable.any():
            dead_names_by_type, dead_scales_by_type = self._dead_or_inactive_device_info()
        from secore.meas_prefilter import (
            build_ac_device_limits_lookup,
            prefilter_electric_measurements,
        )

        ac_device_limits = build_ac_device_limits_lookup(
            self._ac_ppc_dict(),
            getattr(self, "_ac_measurement_plan_rows_by_type_code", None),
        )
        pf_invalidated, pf_reasons = prefilter_electric_measurements(
            table,
            self.params,
            available_mask=available,
            raw_values=value_array,
            dead_device_names_by_type=dead_names_by_type,
            dead_device_scales_by_type=dead_scales_by_type,
            dead_power_scale=float(self.p_base),
            dead_current_unit_factor=(
                float(self.i_scale) * float(self.u_scale) * float(self.p_base_kW)
                / (1000.0 * max(float(self.p_base), 1e-12))
            ),
            side="ac",
            device_limits_lookup=ac_device_limits,
        )
        if pf_invalidated.any():
            invalidated_mask |= pf_invalidated
        self._prefilter_reasons = pf_reasons
        processable_mask = valid_array & (weight_array > 0.0) & (~unavailable_mask)

        is_pseudo_array = status_array == MEAS_STATUS_PSEUDO
        real_mask = processable_mask & (~is_pseudo_array)
        active_measurement_key_array = self._active_key_array_from_arrays(
            device_type_code_array,
            device_pos,
            meas_type_code_array,
            processable_mask,
        )
        node_voltage_best, real_voltage_best = self._voltage_best_from_arrays(
            table,
            real_mask,
            device_type_code_array,
            meas_type_code_array,
            from_pos,
            to_pos,
        )
        power_seed_best = self._power_seed_best_from_arrays(
            table,
            processable_mask,
            device_type_code_array,
            meas_type_code_array,
            device_pos,
        )
        power_flow_seed_rows = self._power_flow_seed_rows_from_arrays(
            table,
            processable_mask,
            device_type_code_array,
            meas_type_code_array,
            device_pos,
        )

        self.measurement_table = table
        self._set_active_key_caches_from_array(active_measurement_key_array)
        self._max_measurement_idx = max_idx
        self._node_voltage_measurement_cache = node_voltage_best
        self._real_voltage_observation_node_cache = real_voltage_best
        self._real_power_measurement_seed_cache = power_seed_best
        self._power_flow_seed_rows = power_flow_seed_rows
        try:
            self.measurements.normalized = True
        except AttributeError:
            pass
        meas_ppc["value_array"] = value_array
        meas_ppc["valid_array"] = valid_array
        meas_ppc["status_array"] = status_array
        if has_meas:
            meas[:, cols["value"]] = value_array.astype(np.float64, copy=False)
            meas[:, cols["valid"]] = valid_array.astype(np.float64, copy=False)
            meas[:, cols["status"]] = status_array.astype(np.float64, copy=False)
            if invalidated_mask.any():
                invalid_rows = np.flatnonzero(invalidated_mask)
                meas[invalid_rows, cols["valid"]] = 0.0
                meas[invalid_rows, cols["status"]] = float(MEAS_STATUS_INVALID)
        meas_ppc["normalized"] = True
        object_count = list.__len__(self.measurements) if isinstance(self.measurements, list) else 0
        if object_count == n_rows and object_count > 0:
            for pos, meas_obj in enumerate(list.__iter__(self.measurements)):
                meas_obj.valid = bool(valid_array[pos])
                meas_obj.value = float(value_array[pos])
                meas_obj.status = int(status_array[pos])
        return True

    def _normalize_measurements_to_pu(self) -> None:
        """Normalize file measurement values to the internal state-estimation units."""
        table = _measurement_table_from_measurements(self.measurements)
        if getattr(self.measurements, "normalized", False):
            from secore.meas_prefilter import (
                build_ac_device_limits_lookup,
                prefilter_electric_measurements,
            )

            ac_device_limits = build_ac_device_limits_lookup(
                self._ac_ppc_dict(),
                getattr(self, "_ac_measurement_plan_rows_by_type_code", None),
            )
            avail_norm_ac, _, _, _ = self._measurement_scale_for_codes(
                table.device_type_code,
                table.device_pos,
                table.meas_type_code,
            )
            dead_names_ac, dead_scales_ac = self._dead_or_inactive_device_info()
            _pf_inv, pf_reasons = prefilter_electric_measurements(
                table,
                self.params,
                raw_values=table.value,
                available_mask=avail_norm_ac,
                dead_device_names_by_type=dead_names_ac,
                dead_device_scales_by_type=dead_scales_ac,
                dead_power_scale=float(self.p_base),
                dead_current_unit_factor=(
                    float(self.i_scale) * float(self.u_scale) * float(self.p_base_kW)
                    / (1000.0 * max(float(self.p_base), 1e-12))
                ),
                side="ac",
                device_limits_lookup=ac_device_limits,
                values_already_pu=True,
            )
            self._prefilter_reasons = pf_reasons
            self.measurement_table = table
            if isinstance(getattr(self, "meas_ppc", None), dict):
                self.meas_ppc["normalized"] = True
                st_norm_ac = measurement_table_status_code(table)
                if "valid_array" in self.meas_ppc and np.asarray(self.meas_ppc["valid_array"]).size == table.valid.size:
                    self.meas_ppc["valid_array"][:] = table.valid
                if "status_array" in self.meas_ppc and np.asarray(self.meas_ppc["status_array"]).size == table.valid.size:
                    self.meas_ppc["status_array"][:] = st_norm_ac
                meas_mat_ac = self.meas_ppc.get("meas")
                if isinstance(meas_mat_ac, np.ndarray) and meas_mat_ac.ndim == 2 and meas_mat_ac.shape[0] == table.valid.size:
                    cols_ac = self.meas_ppc.get("meas_cols") or MEAS_COLS
                    if "valid" in cols_ac and cols_ac["valid"] < meas_mat_ac.shape[1]:
                        meas_mat_ac[:, cols_ac["valid"]] = table.valid.astype(np.float64, copy=False)
                    if "status" in cols_ac and cols_ac["status"] < meas_mat_ac.shape[1]:
                        meas_mat_ac[:, cols_ac["status"]] = st_norm_ac.astype(np.float64, copy=False)
            self._refresh_measurement_summary_cache()
            return
        if self._normalize_measurements_to_pu_from_meas_ppc(table, self.meas_ppc):
            return
        self.measurement_table = table
        self._set_active_key_caches(set())
        self._max_measurement_idx = int(table.idx.max()) if table.idx.size else 0
        self._node_voltage_measurement_cache = {}
        self._real_voltage_observation_node_cache = {}
        self._node_voltage_measurement_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
        self._real_voltage_observation_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
        self._real_voltage_observed_solver_pos_mask_cache = None
        self._real_power_measurement_seed_cache = {
            "measurement_key": np.empty(0, dtype=np.int64),
            "weight": np.empty(0, dtype=np.float64),
            "value": np.empty(0, dtype=np.float64),
        }
        self._power_flow_seed_rows = {
            "measurement_key": np.empty(0, dtype=np.int64),
            "ppc_row": np.empty(0, dtype=np.int64),
            "value": np.empty(0, dtype=np.float64),
        }
        warnings.warn(
            "AC SE measurement normalization requires measurement PPC arrays; name-based fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _convert_measurements_to_pu(self) -> None:
        self._normalize_measurements_to_pu()

    def _active_measurement_keys_ref(self) -> set:
        """Return active measurements as packed integer (device_type_code, device_pos, meas_type_code) keys."""
        code_cache = getattr(self, "_active_measurement_code_pos_cache", None)
        if code_cache is not None:
            self._active_measurement_keys = code_cache
            return code_cache
        keys = getattr(self, "_active_measurement_keys", None)
        if keys is not None:
            return keys
        key_array = getattr(self, "_active_measurement_key_array_cache", None)
        if key_array is None:
            self._refresh_measurement_summary_cache()
            key_array = getattr(self, "_active_measurement_key_array_cache", None)
        key_array = np.asarray(key_array, dtype=np.int64).reshape(-1)
        keys = set(key_array.astype(object, copy=False))
        self._active_measurement_keys = keys
        self._active_measurement_code_pos_cache = keys
        return keys

    def _refresh_measurement_summary_cache(self) -> None:
        """Cache active measurement key sets and max row id for initialization scans."""
        active_measurement_key_array = np.empty(0, dtype=np.int64)
        node_voltage_best: Dict[int, float] = {}
        real_voltage_best: Dict[int, float] = {}
        power_seed_best: Dict[str, np.ndarray] = {
            "measurement_key": np.empty(0, dtype=np.int64),
            "weight": np.empty(0, dtype=np.float64),
            "value": np.empty(0, dtype=np.float64),
        }
        power_flow_seed_rows: Dict[str, np.ndarray] = {
            "measurement_key": np.empty(0, dtype=np.int64),
            "ppc_row": np.empty(0, dtype=np.int64),
            "value": np.empty(0, dtype=np.float64),
        }
        table = getattr(self.measurements, "table", None)
        if table is not None and len(table.idx) == len(self.measurements):
            max_idx = int(table.idx.max()) if table.idx.size else 0
            active = table.valid & (table.weight > 0.0)
            status_code = measurement_table_status_code(table)
            device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
            meas_type_code = getattr(table, "meas_type_code", None)
            if meas_type_code is not None:
                meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
                if meas_type_code.size != table.idx.size:
                    meas_type_code = None
            if meas_type_code is None:
                warnings.warn(
                    "AC SE measurement summary requires meas_type_code; string fallback is disabled.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                meas_type_code = np.zeros(int(table.idx.size), dtype=np.int16)
                table.meas_type_code = meas_type_code
            device_pos = getattr(table, "device_pos", None)
            if device_pos is None or np.asarray(device_pos).size != int(table.idx.size):
                device_pos = self._measurement_device_pos_array(table)
                table.device_pos = device_pos
            else:
                device_pos = np.asarray(device_pos, dtype=np.int64)
            active_measurement_key_array = self._active_key_array_from_arrays(
                device_type_code,
                device_pos,
                meas_type_code,
                active,
            )
            real_mask = active & (status_code != MEAS_STATUS_PSEUDO)
            from_pos, to_pos = self._measurement_voltage_node_positions_from_codes(
                device_type_code,
                device_pos,
                meas_type_code,
            )
            node_voltage_best, real_voltage_best = self._voltage_best_from_arrays(
                table,
                real_mask,
                device_type_code,
                meas_type_code,
                from_pos,
                to_pos,
            )
            power_seed_best = self._power_seed_best_from_arrays(
                table,
                active,
                device_type_code,
                meas_type_code,
                device_pos,
            )
            power_flow_seed_rows = self._power_flow_seed_rows_from_arrays(
                table,
                active,
                device_type_code,
                meas_type_code,
                device_pos,
            )
        else:
            max_idx = 0
            if self.measurements:
                warnings.warn(
                    "AC SE measurement summary requires a PPC-backed measurement table; string fallback is disabled.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self._set_active_key_caches_from_array(
            active_measurement_key_array,
        )
        self._max_measurement_idx = max_idx
        self._node_voltage_measurement_cache = node_voltage_best
        self._real_voltage_observation_node_cache = real_voltage_best
        self._real_power_measurement_seed_cache = power_seed_best
        self._power_flow_seed_rows = power_flow_seed_rows
        if table is None or len(table.idx) != len(self.measurements):
            self._node_voltage_measurement_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
            self._real_voltage_observation_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
            self._real_voltage_observed_solver_pos_mask_cache = None

    # 伪量测表构造/追加的公共实现位于 BaseElectricStateEstimator，此处仅提供 AC 差异钩子
    _pseudo_table_fill_device_ids = False
    _pseudo_forbidden_meas_type_codes = (MEAS_TYPE_AC_ANGLE_IGNORED,)
    _pseudo_forbidden_meas_type_message = "AC angle pseudo-measurement generation is strictly prohibited"

    def _measurement_table_snapshot(self) -> MeasurementTable:
        return _measurement_table_from_measurements(self.measurements)

    def _real_voltage_observation_nodes(self) -> Dict[int, float]:
        """Return nodes covered by real usable voltage measurements on any AC device."""
        cache = getattr(self, "_real_voltage_observation_node_cache", None)
        if cache is not None:
            return cache
        self._refresh_measurement_summary_cache()
        return getattr(self, "_real_voltage_observation_node_cache", {})

    def _real_voltage_observation_value_for_node(self, node_idx: Optional[int]) -> Optional[float]:
        """Return a real voltage value on the node or its compressed zero-tie component."""
        if node_idx is None:
            return None
        observed = self._real_voltage_observation_nodes()
        if node_idx in observed:
            return float(observed[node_idx])
        pos = self._solver_pos_for_node_idx(int(node_idx))
        component_by_pos = getattr(self, "zero_tie_component_by_pos", None)
        components = getattr(self, "zero_tie_components", None)
        if pos < 0 or component_by_pos is None or not components:
            return None
        component_idx = int(component_by_pos[int(pos)])
        if isinstance(components, dict):
            component = components.get(component_idx)
            if component is None:
                return None
        else:
            component = components[component_idx]
        for member_pos in component:
            member_idx = int(self._ac_node_ids[int(member_pos)])
            if member_idx in observed:
                return float(observed[member_idx])
        return None

    def _voltage_measurement_node_pos_from_code(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> int:
        pos = int(device_pos)
        if pos < 0:
            return -1
        code = int(device_type_code)
        meas_code = int(meas_type_code)
        if code == DEVICE_TYPE_ACNode:
            values = getattr(self, "_ac_node_plan_pos", np.asarray([], dtype=np.int64))
            valid_meas = meas_code == MEAS_TYPE_V
        elif code == DEVICE_TYPE_ACGenerator:
            values = getattr(self, "_ac_generator_plan_node_pos", np.asarray([], dtype=np.int64))
            valid_meas = meas_code == MEAS_TYPE_V_GEN
        elif code == DEVICE_TYPE_ACLoad:
            values = getattr(self, "_ac_load_plan_node_pos", np.asarray([], dtype=np.int64))
            valid_meas = meas_code == MEAS_TYPE_V_LOAD
        elif code == DEVICE_TYPE_ACBranch:
            values = (
                getattr(self, "_ac_branch_plan_i", np.asarray([], dtype=np.int64))
                if meas_code == MEAS_TYPE_V_FROM
                else getattr(self, "_ac_branch_plan_j", np.asarray([], dtype=np.int64))
            )
            valid_meas = meas_code in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO)
        elif code == DEVICE_TYPE_ACTransformer:
            values = (
                getattr(self, "_ac_transformer_plan_i", np.asarray([], dtype=np.int64))
                if meas_code == MEAS_TYPE_V_FROM
                else getattr(self, "_ac_transformer_plan_j", np.asarray([], dtype=np.int64))
            )
            valid_meas = meas_code in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO)
        elif code == DEVICE_TYPE_ACThreeWindingTransformer:
            if meas_code == MEAS_TYPE_V_FROM:
                values = getattr(self, "_ac_three_winding_transformer_plan_i", np.asarray([], dtype=np.int64))
            elif meas_code == MEAS_TYPE_V_TO:
                values = getattr(self, "_ac_three_winding_transformer_plan_j", np.asarray([], dtype=np.int64))
            else:
                values = getattr(self, "_ac_three_winding_transformer_plan_k", np.asarray([], dtype=np.int64))
            valid_meas = meas_code in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_V_THIRD)
        elif code == DEVICE_TYPE_ACZeroBranch:
            values = (
                getattr(self, "_ac_zero_branch_plan_i", np.asarray([], dtype=np.int64))
                if meas_code == MEAS_TYPE_V_FROM
                else getattr(self, "_ac_zero_branch_plan_j", np.asarray([], dtype=np.int64))
            )
            valid_meas = meas_code in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO)
        elif code == DEVICE_TYPE_ACBreak:
            values = (
                getattr(self, "_ac_break_plan_i", np.asarray([], dtype=np.int64))
                if meas_code == MEAS_TYPE_V_FROM
                else getattr(self, "_ac_break_plan_j", np.asarray([], dtype=np.int64))
            )
            valid_meas = meas_code in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO)
        elif code == DEVICE_TYPE_ACACConverter:
            values = (
                getattr(self, "_ac_acac_plan_i", np.asarray([], dtype=np.int64))
                if meas_code == MEAS_TYPE_V_FROM
                else getattr(self, "_ac_acac_plan_j", np.asarray([], dtype=np.int64))
            )
            valid_meas = meas_code in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO)
        else:
            return -1
        if not valid_meas:
            return -1
        values = np.asarray(values, dtype=np.int64)
        if pos >= values.size:
            return -1
        return int(values[pos])

    def voltage_measurement_node_idx(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> Optional[int]:
        """Return the AC node index associated with a voltage measurement row."""
        solver_pos = self._voltage_measurement_node_pos_from_code(
            device_type_code,
            device_pos,
            meas_type_code,
        )
        node_ids = np.asarray(getattr(self, "_ac_node_ids", ()), dtype=np.int64)
        if solver_pos < 0 or solver_pos >= node_ids.size:
            return None
        return int(node_ids[solver_pos])

    def _voltage_pseudo_is_covered_by_code(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> bool:
        node_pos = self._voltage_measurement_node_pos_from_code(device_type_code, device_pos, meas_type_code)
        if node_pos < 0:
            return False
        covered = self._real_voltage_observed_solver_pos_mask()
        return bool(node_pos < covered.size and covered[int(node_pos)])

    def _add_pseudo_topology_measurements(self, next_idx: int) -> Tuple[int, set]:
        """Add weak P/Q/V priors for unmeasured AC topology-device states."""
        added_keys = set()
        topology_weight = float(self.pseudo_measurement_weight_pq)
        ppc = self._ac_ppc_dict()
        store_strings = False
        pseudo_rows = _PseudoMeasurementBuffer(
            3
            * (
                int(np.asarray(ppc.get("zero_branch", np.zeros((0, len(ZERO_BRANCH_COLS)))), dtype=np.float64).shape[0])
                + int(np.asarray(ppc.get("break", np.zeros((0, len(BREAK_COLS)))), dtype=np.float64).shape[0])
            ),
            with_weights=True,
            store_strings=store_strings,
        )

        active_key_set = self._active_measurement_key_set_ref()

        def key_is_active(key: int) -> bool:
            return int(key) in active_key_set

        def queue_topology_pseudo(
            device_type_code: int,
            device_type: str,
            device_name: str,
            device_pos: int,
            meas_type: str,
            meas_type_code: int,
            value: float,
        ) -> None:
            key = self._active_measurement_key(device_type_code, int(device_pos), meas_type_code)
            if key in added_keys or int(key) in active_key_set:
                return
            pseudo_name = f"pseudo_{meas_type.lower()}_{device_name}" if store_strings else ""
            pseudo_rows.add(
                pseudo_name,
                device_type,
                int(device_type_code),
                device_name,
                int(device_pos),
                meas_type,
                int(meas_type_code),
                float(value),
                weight=topology_weight,
            )
            added_keys.add(key)

        for device_type_code, device_type, table_name, name_key, device_key, cols in (
            (DEVICE_TYPE_ACZeroBranch, "ACZeroBranch", "zero_branch", "zero_branch_name", "zero_branch", ZERO_BRANCH_COLS),
            (DEVICE_TYPE_ACBreak, "ACBreak", "break", "break_name", "break", BREAK_COLS),
        ):
            table, device_topology, rows = self._ppc_sorted_alive_rows_for(ppc, table_name, device_key, cols["idx"])
            if rows.size == 0 or device_topology is None:
                continue
            names = (
                self._ppc_names_for_rows(ppc.get(name_key, np.asarray([], dtype=object)), rows)
                if store_strings
                else repeat("", int(rows.size))
            )
            plan_pos = self._plan_pos_for_ppc_rows(int(device_type_code), rows, table.shape[0])
            table_rows = table[rows.astype(np.intp, copy=False)]
            for row, name, pos, device_values in zip(rows, names, plan_pos, table_rows):
                if int(pos) < 0:
                    continue
                device_name = str(name) if store_strings else ""
                if not any(
                    key_is_active(self._active_measurement_key(device_type_code, int(pos), meas_type_code))
                    for meas_type_code in (MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO)
                ):
                    queue_topology_pseudo(
                        device_type_code,
                        device_type,
                        device_name,
                        int(pos),
                        "P_FROM",
                        MEAS_TYPE_P_FROM,
                        float(device_values[cols["p"]] or 0.0),
                    )
                if not any(
                    key_is_active(self._active_measurement_key(device_type_code, int(pos), meas_type_code))
                    for meas_type_code in (MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_TO)
                ):
                    queue_topology_pseudo(
                        device_type_code,
                        device_type,
                        device_name,
                        int(pos),
                        "Q_FROM",
                        MEAS_TYPE_Q_FROM,
                        float(device_values[cols["q"]] or 0.0),
                    )
                i_node = int(device_values[cols["i_node"]])
                if self._real_voltage_observation_value_for_node(i_node) is None:
                    queue_topology_pseudo(
                        device_type_code,
                        device_type,
                        device_name,
                        int(pos),
                        "V_FROM",
                        MEAS_TYPE_V_FROM,
                        self._ppc_terminal_voltage_pseudo_seed(ppc, device_topology, int(row)),
                    )
        next_idx = self._append_pseudo_measurement_rows(
            next_idx,
            pseudo_rows.names,
            pseudo_rows.device_types,
            pseudo_rows.device_names,
            pseudo_rows.meas_types,
            pseudo_rows.values,
            weights=pseudo_rows.weights,
            record_summary=False,
            device_type_codes=pseudo_rows.device_type_codes,
            meas_type_codes=pseudo_rows.meas_type_codes,
            device_positions=pseudo_rows.device_positions,
        )
        return next_idx, added_keys

    def _add_pseudo_power_measurements(self) -> None:
        """Add weak priors for devices whose file measurements are missing or invalid."""
        next_idx = self._next_measurement_idx()
        next_idx, _topology_added_keys = self._add_pseudo_topology_measurements(next_idx)
        ppc = self._ac_ppc_dict()
        store_strings = False
        pseudo_rows = _PseudoMeasurementBuffer(
            3
            * (
                int(np.asarray(ppc.get("gen", np.zeros((0, len(GEN_COLS)))), dtype=np.float64).shape[0])
                + int(np.asarray(ppc.get("load", np.zeros((0, len(LOAD_COLS)))), dtype=np.float64).shape[0])
            )
            + 6 * int(getattr(self, "n_acac_power", 0))
            + int(getattr(self, "n_nodes", 0)),
            store_strings=store_strings,
        )

        covered_voltage_pos = self._real_voltage_observed_solver_pos_mask()
        pseudo_voltage_covered = np.asarray(covered_voltage_pos, dtype=bool).copy()
        for ref_v_pos in getattr(self, "reference_voltage_by_pos", {}).keys():
            rp_int = int(ref_v_pos)
            if 0 <= rp_int < pseudo_voltage_covered.size:
                pseudo_voltage_covered[rp_int] = True

        def append_missing(
            device_type_code: int,
            device_pos: np.ndarray,
            meas_type_code: int,
            values: np.ndarray,
            extra_mask: Optional[np.ndarray] = None,
        ) -> None:
            pos = np.asarray(device_pos, dtype=np.int64)
            if pos.size == 0:
                return
            missing = pos >= 0
            if not np.any(missing):
                return
            keys = self._active_measurement_key_array_for_type(int(device_type_code), pos, int(meas_type_code))
            missing &= ~self._active_measurement_key_membership(keys)
            if extra_mask is not None:
                missing &= np.asarray(extra_mask, dtype=bool)
            if not np.any(missing):
                return
            rows = np.flatnonzero(missing).astype(np.intp, copy=False)
            pseudo_rows.add_many(
                int(device_type_code),
                pos[rows],
                int(meas_type_code),
                np.asarray(values, dtype=np.float64)[rows],
            )

        def voltage_missing_mask(node_pos: np.ndarray) -> np.ndarray:
            node_pos = np.asarray(node_pos, dtype=np.int64)
            out = np.zeros(node_pos.size, dtype=bool)
            valid = (node_pos >= 0) & (node_pos < covered_voltage_pos.size)
            if np.any(valid):
                out[valid] = ~covered_voltage_pos[node_pos[valid].astype(np.intp, copy=False)]
            return out

        def mark_voltage_pseudo_covered(node_pos: np.ndarray, mask: np.ndarray) -> None:
            pos_arr = np.asarray(node_pos, dtype=np.int64)
            m_arr = np.asarray(mask, dtype=bool)
            if pos_arr.size == 0 or not np.any(m_arr):
                return
            sel = pos_arr[m_arr]
            valid = (sel >= 0) & (sel < pseudo_voltage_covered.size)
            if np.any(valid):
                pseudo_voltage_covered[sel[valid].astype(np.intp, copy=False)] = True

        # 预计算全网同岛 IQR 清洗 + 拓扑 BFS 实测电压波前先验（仅对标称 1.0 或 flat_start 的无实测盲区节点替换伪电压）
        ac_v_prior = self._build_ac_voltage_prior_by_pos(default_values=self.file_voltage)

        def _pseudo_v_for_nodes(node_pos_arr: np.ndarray, fallback_v: np.ndarray) -> np.ndarray:
            out_v = np.maximum(np.asarray(fallback_v, dtype=np.float64).copy(), self.voltage_floor)
            pos_a = np.asarray(node_pos_arr, dtype=np.int64)
            ok_p = (pos_a >= 0) & (pos_a < ac_v_prior.size)
            if np.any(ok_p):
                if bool(getattr(self, "flat_start", False)):
                    use_p = ok_p
                else:
                    use_p = ok_p & (np.abs(out_v - 1.0) <= 1.0e-6)
                if np.any(use_p):
                    out_v[use_p] = np.maximum(ac_v_prior[pos_a[use_p].astype(np.intp, copy=False)], self.voltage_floor)
            return out_v

        node_solver_pos_map = np.asarray(
            getattr(self, "_ac_node_solver_pos_by_ppc_row", np.empty(0, dtype=np.int32)),
            dtype=np.int32,
        )

        def _raw_to_solver_node_pos(raw_pos_arr: np.ndarray) -> np.ndarray:
            arr = np.asarray(raw_pos_arr, dtype=np.int32)
            if arr.size == 0:
                return arr
            if node_solver_pos_map.size > 0:
                out = np.full(arr.size, -1, dtype=np.int32)
                ok_m = (arr >= 0) & (arr < node_solver_pos_map.size)
                if np.any(ok_m):
                    out[ok_m] = node_solver_pos_map[arr[ok_m].astype(np.intp, copy=False)]
                return out
            return arr

        gen, gen_topology, gen_rows = self._ppc_sorted_alive_rows_for(ppc, "gen", "gen", GEN_COLS["idx"])
        gen_voltage = self._ppc_device_node_voltage_values(ppc, gen_topology, gen_rows)
        gen_p, gen_q = self._ppc_generator_pseudo_power_arrays(ppc, gen_rows)
        gen_plan_pos = self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACGenerator, gen_rows, gen.shape[0])
        gen_node_pos = (
            _raw_to_solver_node_pos(np.asarray(gen_topology.node_pos, dtype=np.int32)[gen_rows.astype(np.intp, copy=False)])
            if gen_topology is not None and gen_rows.size
            else np.asarray([], dtype=np.int32)
        )
        append_missing(DEVICE_TYPE_ACGenerator, gen_plan_pos, MEAS_TYPE_P_GEN, gen_p)
        append_missing(DEVICE_TYPE_ACGenerator, gen_plan_pos, MEAS_TYPE_Q_GEN, gen_q)
        gen_v_missing = voltage_missing_mask(gen_node_pos)
        append_missing(
            DEVICE_TYPE_ACGenerator,
            gen_plan_pos,
            MEAS_TYPE_V_GEN,
            _pseudo_v_for_nodes(gen_node_pos, gen_voltage),
            gen_v_missing,
        )
        mark_voltage_pseudo_covered(gen_node_pos, gen_v_missing)

        load, load_topology, load_rows = self._ppc_sorted_alive_rows_for(ppc, "load", "load", LOAD_COLS["idx"])
        load_voltage = self._ppc_device_node_voltage_values(ppc, load_topology, load_rows)
        load_p, load_q = self._ppc_load_pseudo_power_arrays(ppc, load_rows, load_voltage)
        load_plan_pos = self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACLoad, load_rows, load.shape[0])
        load_node_pos = (
            _raw_to_solver_node_pos(np.asarray(load_topology.node_pos, dtype=np.int32)[load_rows.astype(np.intp, copy=False)])
            if load_topology is not None and load_rows.size
            else np.asarray([], dtype=np.int32)
        )
        append_missing(DEVICE_TYPE_ACLoad, load_plan_pos, MEAS_TYPE_P_LOAD, load_p)
        append_missing(DEVICE_TYPE_ACLoad, load_plan_pos, MEAS_TYPE_Q_LOAD, load_q)
        load_v_missing = voltage_missing_mask(load_node_pos)
        append_missing(
            DEVICE_TYPE_ACLoad,
            load_plan_pos,
            MEAS_TYPE_V_LOAD,
            _pseudo_v_for_nodes(load_node_pos, load_voltage),
            load_v_missing,
        )
        mark_voltage_pseudo_covered(load_node_pos, load_v_missing)

        acac_count = int(getattr(self, "n_acac_power", 0))
        if acac_count:
            acac_ppc_rows = np.asarray(getattr(self, "_ac_acac_power_rows", ()), dtype=np.int64)
            acac_tbl = np.asarray(ppc.get("acac", np.zeros((0, 0))), dtype=np.float64)
            acac_plan_pos = (
                self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACACConverter, acac_ppc_rows, acac_tbl.shape[0])
                if (acac_ppc_rows.size == acac_count and acac_tbl.shape[0] > 0)
                else np.arange(acac_count, dtype=np.int64)
            )
            acac_i_pos = np.asarray(self._ac_acac_power_i_pos, dtype=np.int64)
            acac_j_pos = np.asarray(self._ac_acac_power_j_pos, dtype=np.int64)
            i_voltage = _pseudo_v_for_nodes(acac_i_pos, self.file_voltage[acac_i_pos])
            j_voltage = _pseudo_v_for_nodes(acac_j_pos, self.file_voltage[acac_j_pos])
            append_missing(
                DEVICE_TYPE_ACACConverter,
                acac_plan_pos,
                MEAS_TYPE_P_FROM,
                self.initial_acac_p_from_array,
            )
            append_missing(
                DEVICE_TYPE_ACACConverter,
                acac_plan_pos,
                MEAS_TYPE_Q_FROM,
                self.initial_acac_q_from_array,
            )
            acac_i_missing = voltage_missing_mask(acac_i_pos)
            append_missing(
                DEVICE_TYPE_ACACConverter,
                acac_plan_pos,
                MEAS_TYPE_V_FROM,
                i_voltage,
                acac_i_missing,
            )
            mark_voltage_pseudo_covered(acac_i_pos, acac_i_missing)
            append_missing(
                DEVICE_TYPE_ACACConverter,
                acac_plan_pos,
                MEAS_TYPE_P_TO,
                self.initial_acac_p_to_array,
            )
            append_missing(
                DEVICE_TYPE_ACACConverter,
                acac_plan_pos,
                MEAS_TYPE_Q_TO,
                self.initial_acac_q_to_array,
            )
            acac_j_missing = voltage_missing_mask(acac_j_pos)
            append_missing(
                DEVICE_TYPE_ACACConverter,
                acac_plan_pos,
                MEAS_TYPE_V_TO,
                j_voltage,
                acac_j_missing,
            )
            mark_voltage_pseudo_covered(acac_j_pos, acac_j_missing)

        # 为不可观测区域中无任何真实电压量测且尚未覆盖伪电压的纯联络母线补充节点电压伪量测
        # （优先采用同连通岛 IQR 清洗 + 拓扑 BFS 实测波前传播先验，避免非标称运行工况硬填 1.0 p.u. 引发系统偏置）
        node_plan_to_solver = np.asarray(getattr(self, "_ac_node_plan_pos", ()), dtype=np.int64)
        if node_plan_to_solver.size and pseudo_voltage_covered.size:
            valid_np = (node_plan_to_solver >= 0) & (node_plan_to_solver < pseudo_voltage_covered.size)
            if np.any(valid_np):
                cand_plan = np.flatnonzero(valid_np).astype(np.int64, copy=False)
                cand_solver = node_plan_to_solver[cand_plan]
                uncovered = ~pseudo_voltage_covered[cand_solver.astype(np.intp, copy=False)]
                if np.any(uncovered):
                    u_plan = cand_plan[uncovered]
                    u_solver = cand_solver[uncovered]
                    _, first_idx = np.unique(u_solver, return_index=True)
                    first_idx.sort()
                    rep_plan = u_plan[first_idx]
                    rep_solver = u_solver[first_idx]
                    rep_vals = np.ones(rep_plan.size, dtype=np.float64)
                    ok_sp = (rep_solver >= 0) & (rep_solver < ac_v_prior.size)
                    if np.any(ok_sp):
                        rep_vals[ok_sp] = ac_v_prior[rep_solver[ok_sp].astype(np.intp, copy=False)]
                    append_missing(
                        DEVICE_TYPE_ACNode,
                        rep_plan,
                        MEAS_TYPE_V,
                        rep_vals,
                    )
        next_idx = self._append_pseudo_measurement_rows(
            next_idx,
            pseudo_rows.names,
            pseudo_rows.device_types,
            pseudo_rows.device_names,
            pseudo_rows.meas_types,
            pseudo_rows.values,
            record_summary=False,
            device_type_codes=pseudo_rows.device_type_codes,
            meas_type_codes=pseudo_rows.meas_type_codes,
            device_positions=pseudo_rows.device_positions,
        )

    def _build_ac_voltage_prior_by_pos(self, default_values: Optional[np.ndarray] = None) -> np.ndarray:
        """基于交流实测电压种子做 IQR 粗差清洗与同岛 O(N+E) 拓扑 BFS 波前传播，构造盲区节点伪电压先验。"""
        n_nodes = int(getattr(self, "n_nodes", 0))
        if n_nodes <= 0:
            return np.empty(0, dtype=np.float64)
        base_pos = np.asarray(getattr(self, "_real_voltage_sample_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
        base_val = np.asarray(getattr(self, "_real_voltage_sample_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        extra_pos = np.asarray(getattr(self, "_extra_voltage_sample_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
        extra_val = np.asarray(getattr(self, "_extra_voltage_sample_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        ref_pos = np.asarray(getattr(self, "_voltage_ref_nodes", np.empty(0, dtype=np.int64)), dtype=np.int64)
        ref_val = np.asarray(getattr(self, "_voltage_ref_values", np.empty(0, dtype=np.float64)), dtype=np.float64)
        p_parts = []
        v_parts = []
        for pp, vv in ((base_pos, base_val), (extra_pos, extra_val), (ref_pos, ref_val)):
            if pp.size > 0 and vv.size == pp.size:
                p_parts.append(pp)
                v_parts.append(vv)
        if not p_parts:
            return (
                np.asarray(default_values, dtype=np.float64).copy()
                if (default_values is not None and np.asarray(default_values).size == n_nodes)
                else np.ones(n_nodes, dtype=np.float64)
            )
        seed_pos = p_parts[0] if len(p_parts) == 1 else np.concatenate(p_parts)
        seed_val = v_parts[0] if len(v_parts) == 1 else np.concatenate(v_parts)
        ei_parts = []
        ej_parts = []
        y_mat = getattr(self, "Y", None)
        if y_mat is not None and issparse(y_mat) and y_mat.shape == (n_nodes, n_nodes) and y_mat.nnz > 0:
            y_coo = y_mat.tocoo()
            off = y_coo.row < y_coo.col
            if np.any(off):
                ei_parts.append(y_coo.row[off].astype(np.int64, copy=False))
                ej_parts.append(y_coo.col[off].astype(np.int64, copy=False))
        try:
            zt_i, zt_j = self._zero_tie_solver_edges_from_ppc()
            if zt_i.size > 0 and zt_j.size == zt_i.size:
                ei_parts.append(zt_i.astype(np.int64, copy=False))
                ej_parts.append(zt_j.astype(np.int64, copy=False))
        except Exception:
            pass
        edge_i = np.concatenate(ei_parts) if ei_parts else np.empty(0, dtype=np.int64)
        edge_j = np.concatenate(ej_parts) if ej_parts else np.empty(0, dtype=np.int64)
        v_lo = max(float(getattr(self, "voltage_min", self.voltage_floor)) + 0.05, 0.70)
        v_hi = min(float(getattr(self, "voltage_max", 1.9)) - 0.05, 1.35)
        return propagate_iqr_cleaned_voltage_prior(
            n_nodes,
            edge_i,
            edge_j,
            seed_pos,
            seed_val,
            default_values=default_values,
            v_min=v_lo,
            v_max=v_hi,
            min_seeds=2,
        )

    def _seed_power_state_arrays_from_measurements(self) -> None:
        """Use the best available P/Q rows as initial values for explicit power states."""
        seed = getattr(self, "_real_power_measurement_seed_cache", None)
        if seed is None:
            self._refresh_measurement_summary_cache()
            seed = getattr(self, "_real_power_measurement_seed_cache", {})
        if not isinstance(seed, dict):
            warnings.warn(
                "AC SE power state seeding requires packed key arrays; skipped power seed.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        keys = np.asarray(seed.get("measurement_key", ()), dtype=np.int64)
        values = np.asarray(seed.get("value", ()), dtype=np.float64)
        if keys.size == 0:
            return
        if values.size != keys.size:
            warnings.warn(
                "AC SE power state seeding requires same-sized measurement_key and value arrays.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        gen_index = np.asarray(getattr(self, "_ac_generator_plan_index", ()), dtype=np.int64)
        load_index = np.asarray(getattr(self, "_ac_load_plan_index", ()), dtype=np.int64)
        acac_index = np.asarray(getattr(self, "_ac_acac_plan_index", ()), dtype=np.int64)
        meas_mask = (1 << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS) - 1
        pos_mask = (1 << _ACTIVE_DEVICE_KEY_POS_BITS) - 1
        meas_type_code = keys & meas_mask
        device_pos = (keys >> _ACTIVE_MEASUREMENT_KEY_MEAS_BITS) & pos_mask
        device_type_code = keys >> (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)

        def assign(
            device_code: int,
            meas_code: int,
            state_index: np.ndarray,
            target: np.ndarray,
        ) -> None:
            if state_index.size == 0:
                return
            mask = (device_type_code == int(device_code)) & (meas_type_code == int(meas_code))
            if not np.any(mask):
                return
            rows = np.flatnonzero(mask).astype(np.intp, copy=False)
            pos = device_pos[rows]
            valid_pos = (pos >= 0) & (pos < state_index.size)
            if not np.any(valid_pos):
                return
            state_idx = state_index[pos[valid_pos].astype(np.intp, copy=False)]
            valid_state = state_idx >= 0
            if np.any(valid_state):
                source_rows = rows[valid_pos][valid_state]
                target[state_idx[valid_state].astype(np.intp, copy=False)] = values[source_rows]

        assign(DEVICE_TYPE_ACGenerator, MEAS_TYPE_P_GEN, gen_index, self.initial_gen_p_array)
        assign(DEVICE_TYPE_ACGenerator, MEAS_TYPE_Q_GEN, gen_index, self.initial_gen_q_array)
        assign(DEVICE_TYPE_ACLoad, MEAS_TYPE_P_LOAD, load_index, self.initial_load_p_array)
        assign(DEVICE_TYPE_ACLoad, MEAS_TYPE_Q_LOAD, load_index, self.initial_load_q_array)
        assign(DEVICE_TYPE_ACACConverter, MEAS_TYPE_P_FROM, acac_index, self.initial_acac_p_from_array)
        assign(DEVICE_TYPE_ACACConverter, MEAS_TYPE_Q_FROM, acac_index, self.initial_acac_q_from_array)
        assign(DEVICE_TYPE_ACACConverter, MEAS_TYPE_P_TO, acac_index, self.initial_acac_p_to_array)
        assign(DEVICE_TYPE_ACACConverter, MEAS_TYPE_Q_TO, acac_index, self.initial_acac_q_to_array)

    @staticmethod
    def _covers_all_state_indices(indices: np.ndarray, count: int) -> bool:
        count = int(count)
        if count <= 0:
            return True
        values = np.asarray(indices, dtype=np.int64)
        if values.size < count:
            return False
        valid = (values >= 0) & (values < count)
        if not np.any(valid):
            return False
        seen = np.zeros(count, dtype=bool)
        seen[values[valid].astype(np.intp, copy=False)] = True
        return bool(np.all(seen))

    def _fast_active_observability_certificate(self) -> Optional[ObservabilityResult]:
        """Certify the generated flat-start AC vectorized active-measurement path."""
        if not bool(getattr(self, "flat_start", False)) and not bool(
            getattr(self, "_allow_nonflat_fast_observability_certificate", False)
        ):
            return None
        if not bool(getattr(self, "active_measurements_are_vectorized", False)):
            return None
        n_state = int(getattr(self, "n_state", 0))
        if n_state <= 0:
            return None
        # 含 SHUNT_V 无功状态列或 ACACConverter 端口状态列时存在复杂列相关性/端口覆盖约束，回退数值秩检确保不漏补盲
        if int(getattr(self, "n_shunt_q", 0)) > 0 or int(getattr(self, "n_acac_power", 0)) > 0:
            return None
        measurement_count = self._active_measurement_count()
        if measurement_count < n_state:
            return None
        redundancy_target = targeted_redundancy_count(
            n_state,
            getattr(self, "targeted_pseudo_measurement_redundancy_ratio", 0.0),
        )
        if redundancy_target > 0:
            return None
        plan_tables = getattr(self, "_active_measurement_plan_tables_cache", None)
        if not isinstance(plan_tables, dict) or not plan_tables:
            return None
        vector_plans = (
            getattr(self, "_active_branch_transformer_vector_plan", None),
            getattr(self, "_active_simple_jacobian_plan", None),
            getattr(self, "_active_zero_current_vector_plan", None),
            getattr(self, "_active_generator_measurement_plan", None),
            getattr(self, "_active_acac_measurement_plan", None),
            getattr(self, "_active_balance_measurement_plan", None),
        )
        if any(plan is None for plan in vector_plans):
            return None
        handled = np.zeros(measurement_count, dtype=bool)
        for plan in vector_plans:
            plan_handled = np.asarray(plan.get("handled_mask", ()), dtype=bool)
            if plan_handled.size != measurement_count:
                return None
            handled |= plan_handled
        if not np.all(handled):
            return None

        island_alive = np.asarray(getattr(self, "_ac_island_alive_mask", ()), dtype=bool)
        alive_island_count = int(np.count_nonzero(island_alive))
        reference_pos = np.asarray(getattr(self, "reference_pos", ()), dtype=np.int64)
        if alive_island_count and reference_pos.size < alive_island_count:
            return None
        if int(getattr(self, "n_voltage", 0)) > 0:
            reference_voltage = getattr(self, "reference_voltage_by_pos", {})
            if not reference_voltage:
                return None
            if alive_island_count > 1:
                node_island_pos = np.asarray(getattr(self, "_ac_node_island_pos", ()), dtype=np.int32)
                voltage_ref_pos = np.fromiter((int(pos) for pos in reference_voltage.keys()), dtype=np.int64)
                valid_ref = (voltage_ref_pos >= 0) & (voltage_ref_pos < node_island_pos.size)
                if not np.any(valid_ref):
                    return None
                covered_islands = np.unique(node_island_pos[voltage_ref_pos[valid_ref].astype(np.intp, copy=False)])
                alive_islands = np.flatnonzero(island_alive).astype(np.int32, copy=False)
                if not np.all(np.isin(alive_islands, covered_islands)):
                    return None

        balance_plan = self._active_balance_measurement_plan
        p_row_by_pos = np.asarray(balance_plan.get("p_row_by_pos", ()), dtype=np.int32)
        q_row_by_pos = np.asarray(balance_plan.get("q_row_by_pos", ()), dtype=np.int32)
        n_nodes = int(getattr(self, "n_nodes", 0))
        if p_row_by_pos.size != n_nodes or q_row_by_pos.size != n_nodes:
            return None
        if np.any(p_row_by_pos < 0) or np.any(q_row_by_pos < 0):
            return None
        required_balance_arrays = (
            "gen_p_rows",
            "gen_q_rows",
            "load_p_rows",
            "load_q_rows",
            "switch_p_rows",
            "switch_q_rows",
            "shunt_q_rows",
        )
        for key in required_balance_arrays:
            values = np.asarray(balance_plan.get(key, ()), dtype=np.int64)
            if values.size and np.any(values < 0):
                return None
        if int(getattr(self, "n_switch_current", 0)) > 0:
            expected = 2 * int(self.n_switch_current)
            if (
                np.asarray(balance_plan.get("switch_p_rows", ())).size != expected
                or np.asarray(balance_plan.get("switch_q_rows", ())).size != expected
            ):
                return None

        generator_plan = self._active_generator_measurement_plan
        gen_kind = np.asarray(generator_plan.get("value_kind", ()), dtype=np.int16)
        gen_index = np.asarray(generator_plan.get("value_index", ()), dtype=np.int64)
        n_generator_power = int(getattr(self, "n_generator_power", 0))
        if n_generator_power:
            if not self._covers_all_state_indices(gen_index[gen_kind == MEAS_TYPE_P_GEN], n_generator_power):
                return None
            if not self._covers_all_state_indices(gen_index[gen_kind == MEAS_TYPE_Q_GEN], n_generator_power):
                return None

        simple_plan = self._active_simple_jacobian_plan
        load_kind = np.asarray(simple_plan.get("load_kind", ()), dtype=np.int16)
        load_index = np.asarray(simple_plan.get("load_index", ()), dtype=np.int64)
        n_load_power = int(getattr(self, "n_load_power", 0))
        if n_load_power:
            if not self._covers_all_state_indices(load_index[load_kind == MEAS_TYPE_P_LOAD], n_load_power):
                return None
            if not self._covers_all_state_indices(load_index[load_kind == MEAS_TYPE_Q_LOAD], n_load_power):
                return None

        return enrich_observability_transparency(
            ObservabilityResult(
                observable=True,
                rank=n_state,
                state_count=n_state,
                measurement_count=measurement_count,
                deficiency=0,
                singular_values=np.array([], dtype=np.float64),
                weak_states=[],
            ),
            measurement_table=getattr(self.active_measurements, "table", None),
            pseudo_count=int(getattr(self, "targeted_observability_pseudo_count", 0)) or None,
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )

    def _add_targeted_observability_pseudo_measurements(self) -> int:
        """Patch AC rank deficiencies and optional post-observability redundancy."""
        total_added = 0
        raw_pmax = int(self.targeted_pseudo_measurement_max)
        explicit_pmax = bool(getattr(self.params, "_explicit_pseudo_max", False)) or (
            raw_pmax != int(self.params.targeted_pseudo_measurement_max)
        )
        max_count = resolve_effective_pseudo_cap(
            raw_pmax,
            int(getattr(self, "n_state", 0)),
            explicit_override=explicit_pmax,
        )
        step = max(1, int(getattr(self, "targeted_pseudo_measurement_step", 10)))
        redundancy_target = targeted_redundancy_count(
            getattr(self, "n_state", 0),
            getattr(self, "targeted_pseudo_measurement_redundancy_ratio", 0.0),
        )
        observability = None
        while total_added < max_count:
            observability = self.observability_analysis()
            deficiency = 0 if observability.observable else max(0, int(getattr(observability, "deficiency", 0) or 0))
            batch_limit = min(max_count - total_added, max(step, deficiency))
            if observability.observable:
                redundancy = max(0, int(observability.measurement_count) - int(observability.state_count))
                missing = redundancy_target - redundancy
                if missing <= 0:
                    break
                added = self._add_weak_direction_observability_pseudo_measurements(
                    observability,
                    min(batch_limit, missing),
                )
                if added == 0:
                    break
                total_added += added
                observability = None
                continue
            next_idx = self._next_measurement_idx()
            existing_keys = set(self._active_measurement_key_set_ref())
            added = 0
            refreshed = False
            measurement_count_before = len(self.measurements)
            base_table_before = _measurement_table_from_measurements(self.measurements)
            remaining = batch_limit
            pending_batch_ac: Dict[str, list] = {
                "names": [],
                "device_types": [],
                "device_names": [],
                "meas_types": [],
                "values": [],
                "device_type_codes": [],
                "meas_type_codes": [],
                "device_positions": [],
            }
            for state_idx, _score in observability.weak_states:
                if added >= remaining:
                    break
                next_idx, added_count = self._append_targeted_observability_pseudo(
                    next_idx,
                    state_idx,
                    existing_keys,
                    remaining - added,
                    pending_batch=pending_batch_ac,
                )
                added += added_count
            if pending_batch_ac["names"]:
                next_idx = self._append_pseudo_measurement_rows(
                    next_idx - len(pending_batch_ac["names"]),
                    pending_batch_ac["names"],
                    pending_batch_ac["device_types"],
                    pending_batch_ac["device_names"],
                    pending_batch_ac["meas_types"],
                    pending_batch_ac["values"],
                    device_type_codes=pending_batch_ac["device_type_codes"],
                    meas_type_codes=pending_batch_ac["meas_type_codes"],
                    device_positions=pending_batch_ac["device_positions"],
                )
            if added == 0:
                added = self._add_weak_direction_observability_pseudo_measurements(observability, remaining)
                refreshed = added > 0
            if added == 0:
                added = self._add_structural_rank_restoring_pseudo_measurements(remaining)
                refreshed = added > 0
            if added == 0:
                break
            total_added += added
            if not refreshed:
                current_table = _measurement_table_from_measurements(self.measurements)
                current_count = int(current_table.idx.size)
                if current_count > measurement_count_before:
                    tail_rows = np.arange(measurement_count_before, current_count, dtype=np.int64)
                    tail_table = measurement_table_take(current_table, tail_rows)
                    refreshed = self._incremental_update_active_measurement_indexes(
                        MeasurementTableView(tail_table, normalized=getattr(self.measurements, "normalized", False)),
                        source_row_start=measurement_count_before,
                        master_table=base_table_before,
                    )
            if not refreshed:
                self._refresh_active_measurement_indexes()
            observability = None
        if observability is None and total_added < max_count:
            observability = self.observability_analysis()
        # 纯功率无压锚交流孤岛检测：当某活动连通分量既无定电压参考母线又无任何电压量测时，补 1 条低权伪电压锚点消除尺度漂移
        if total_added < max_count and int(getattr(self, "n_voltage", 0)) >= 2:
            try:
                # 复用已缓存的活跃量测计划（_active_measurement_plan_tables 需显式传入量测表）
                plan_tables = self._active_measurement_plan_tables_ref()
                active_tbl = self._common_measurement_plan_table(plan_tables).table
                obs_cache = (
                    self._observability_matrix_cache_for(observability, plan_tables, self.initial_state())
                    if observability is not None
                    else None
                )
                H_obs = (
                    obs_cache["H"]
                    if (obs_cache is not None and obs_cache.get("H") is not None)
                    else self.jacobian_sparse(self.initial_state(), plan_tables)
                )
                v_cols_all = np.arange(self.n_angle, self.base_switch_re, dtype=np.int64)
                anchored_parts: List[np.ndarray] = []
                if active_tbl is not None and int(active_tbl.idx.size) > 0:
                    mt_obs = np.asarray(active_tbl.meas_type_code, dtype=np.int16)
                    v_rows = np.flatnonzero(np.isin(mt_obs, tuple(VOLTAGE_PSEUDO_MEAS_TYPE_CODES)))
                    if v_rows.size > 0 and issparse(H_obs):
                        H_v = clean_sparse_explicit_zeros(H_obs.tocsr()[v_rows, self.n_angle : self.base_switch_re])
                        if H_v.nnz > 0:
                            anchored_parts.append(np.unique(H_v.indices).astype(np.int64) + int(self.n_angle))
                # 含定电压参考母线的活动拓扑岛天然具备电压绝对锚定
                v_ref_nodes = np.asarray(getattr(self, "_voltage_ref_nodes", np.empty(0, dtype=np.int64)), dtype=np.int64)
                node_isl = np.asarray(getattr(self, "_ac_node_island_pos", np.empty(0, dtype=np.int32)), dtype=np.int64)
                v_state_pos = np.asarray(getattr(self, "voltage_state_pos", np.empty(0, dtype=np.int32)), dtype=np.int64)
                if v_ref_nodes.size > 0 and node_isl.size > 0 and v_state_pos.size == v_cols_all.size:
                    ref_valid = v_ref_nodes[(v_ref_nodes >= 0) & (v_ref_nodes < node_isl.size)]
                    ref_isls = set(int(x) for x in node_isl[ref_valid].tolist() if int(x) >= 0)
                    if ref_isls:
                        st_isl = node_isl[v_state_pos.astype(np.intp, copy=False)]
                        in_ref_isl = np.isin(st_isl, list(ref_isls))
                        if np.any(in_ref_isl):
                            anchored_parts.append(v_cols_all[in_ref_isl])
                anchored_v = np.unique(np.concatenate(anchored_parts)) if anchored_parts else np.empty(0, dtype=np.int64)
                unanchored_v_cols = unanchored_voltage_island_state_indices(H_obs, v_cols_all, anchored_v)
                if unanchored_v_cols:
                    budget = max_count - total_added
                    next_idx = self._next_measurement_idx()
                    existing_keys = set(self._active_measurement_key_set_ref())
                    measurement_count_before = len(self.measurements)
                    base_table_before = _measurement_table_from_measurements(self.measurements)
                    added_anchor = 0
                    pending_anchor_ac: Dict[str, list] = {
                        "names": [],
                        "device_types": [],
                        "device_names": [],
                        "meas_types": [],
                        "values": [],
                        "device_type_codes": [],
                        "meas_type_codes": [],
                        "device_positions": [],
                    }
                    for state_idx in unanchored_v_cols:
                        if added_anchor >= budget:
                            break
                        next_idx, cnt = self._append_targeted_observability_pseudo(
                            next_idx,
                            int(state_idx),
                            existing_keys,
                            budget - added_anchor,
                            pending_batch=pending_anchor_ac,
                        )
                        added_anchor += cnt
                    if pending_anchor_ac["names"]:
                        next_idx = self._append_pseudo_measurement_rows(
                            next_idx - len(pending_anchor_ac["names"]),
                            pending_anchor_ac["names"],
                            pending_anchor_ac["device_types"],
                            pending_anchor_ac["device_names"],
                            pending_anchor_ac["meas_types"],
                            pending_anchor_ac["values"],
                            device_type_codes=pending_anchor_ac["device_type_codes"],
                            meas_type_codes=pending_anchor_ac["meas_type_codes"],
                            device_positions=pending_anchor_ac["device_positions"],
                        )
                    if added_anchor > 0:
                        total_added += added_anchor
                        current_table = _measurement_table_from_measurements(self.measurements)
                        current_count = int(current_table.idx.size)
                        refreshed_a = False
                        if current_count > measurement_count_before:
                            tail_rows = np.arange(measurement_count_before, current_count, dtype=np.int64)
                            tail_table = measurement_table_take(current_table, tail_rows)
                            refreshed_a = self._incremental_update_active_measurement_indexes(
                                MeasurementTableView(tail_table, normalized=getattr(self.measurements, "normalized", False)),
                                source_row_start=measurement_count_before,
                                master_table=base_table_before,
                            )
                        if not refreshed_a:
                            self._refresh_active_measurement_indexes()
                        observability = self.observability_analysis()
            except Exception as _sup_exc:
                warn_suppressed_exception("交流纯功率孤岛伪电压锚点补充", _sup_exc)
        if observability is not None:
            self._initial_observability_cache = observability
        return total_added

    def _observability_pseudo_candidate_measurements(
        self,
        allowed_device_type_codes: Optional[Sequence[int]] = None,
        allowed_meas_types_by_device: Optional[Dict[int, Sequence[int]]] = None,
    ) -> Sequence[Measurement]:
        """构建低权重可观性修补候选伪量测；支持按设备类型码与量测类型码过滤跳过无关候选。"""
        allowed_meas_map = (
            {int(k): frozenset(int(m) for m in v) for k, v in allowed_meas_types_by_device.items()}
            if allowed_meas_types_by_device is not None
            else None
        )
        if allowed_device_type_codes is not None:
            allowed_set = frozenset(int(c) for c in allowed_device_type_codes)
        elif allowed_meas_map is not None:
            allowed_set = frozenset(allowed_meas_map.keys())
        else:
            allowed_set = None
        # 延迟物化 Python set：向量化主路径走排序键数组二分查重，仅在非向量化小表分支按需使用 set
        existing_keys = None
        covered_v_mask = self._real_voltage_observed_solver_pos_mask()
        covered_v_size = int(covered_v_mask.size)
        candidate_keys = set()
        ppc = self._ac_ppc_dict()
        topology = ppc.get("_topology_arrays")
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "observability pseudo candidate build")
        store_strings = False
        need_bus = allowed_set is None or DEVICE_TYPE_ACNode in allowed_set
        need_load = allowed_set is None or DEVICE_TYPE_ACLoad in allowed_set
        need_gen = allowed_set is None or DEVICE_TYPE_ACGenerator in allowed_set
        need_branch = allowed_set is None or DEVICE_TYPE_ACBranch in allowed_set
        need_trans = allowed_set is None or DEVICE_TYPE_ACTransformer in allowed_set
        need_3w = allowed_set is None or DEVICE_TYPE_ACThreeWindingTransformer in allowed_set
        need_acac = allowed_set is None or DEVICE_TYPE_ACACConverter in allowed_set
        cap = 0
        if need_bus:
            cap += int(np.asarray(ppc.get("bus", np.zeros((0, len(BUS_COLS)))), dtype=np.float64).shape[0])
        if need_load:
            cap += 3 * int(np.asarray(ppc.get("load", np.zeros((0, len(LOAD_COLS)))), dtype=np.float64).shape[0])
        if need_gen:
            cap += 3 * int(np.asarray(ppc.get("gen", np.zeros((0, len(GEN_COLS)))), dtype=np.float64).shape[0])
        if need_branch:
            cap += 4 * int(np.asarray(ppc.get("branch", np.zeros((0, len(BRANCH_COLS)))), dtype=np.float64).shape[0])
        if need_trans:
            cap += 4 * int(np.asarray(ppc.get("transformer", np.zeros((0, len(TRANSFORMER_COLS)))), dtype=np.float64).shape[0])
        if need_3w:
            cap += 6 * int(
                np.asarray(
                    ppc.get("three_winding_transformer", np.zeros((0, len(THREE_WINDING_TRANSFORMER_COLS)))),
                    dtype=np.float64,
                ).shape[0]
            )
        if need_acac:
            cap += 6 * int(getattr(self, "n_acac_power", 0))
        candidate_rows = _PseudoMeasurementBuffer(cap, store_strings=store_strings)

        def add_batch_numeric(
            device_type_code: int,
            device_pos_arr: np.ndarray,
            meas_type_code: int,
            val_arr: np.ndarray,
            node_pos_lookup: Optional[np.ndarray] = None,
        ) -> None:
            """向量化过滤并批量写入单类设备同量测类型的伪量测候选。"""
            mt_int = int(meas_type_code)
            dt_int = int(device_type_code)
            if allowed_meas_map is not None:
                allowed_mts = allowed_meas_map.get(dt_int)
                if allowed_mts is None or mt_int not in allowed_mts:
                    return
            pos_arr = np.asarray(device_pos_arr, dtype=np.int64).reshape(-1)
            if pos_arr.size == 0:
                return
            vals = np.asarray(val_arr, dtype=np.float64).reshape(-1)
            keep = pos_arr >= 0
            if not np.any(keep):
                return
            if not np.all(keep):
                pos_arr = pos_arr[keep]
                vals = vals[keep]
            keys = self._active_measurement_key_array_for_type(dt_int, pos_arr, mt_int)
            in_existing = self._active_measurement_key_membership(keys)
            keep2 = ~in_existing
            if mt_int in _VOLTAGE_MEASUREMENT_TYPES and covered_v_size > 0 and node_pos_lookup is not None:
                lkp = np.asarray(node_pos_lookup, dtype=np.int64)
                in_lkp = pos_arr < lkp.size
                if np.any(in_lkp):
                    il_idx = np.flatnonzero(in_lkp)
                    np_vals = lkp[pos_arr[il_idx]]
                    np_ok = (np_vals >= 0) & (np_vals < covered_v_size)
                    if np.any(np_ok):
                        ok_idx = il_idx[np_ok]
                        keep2[ok_idx[covered_v_mask[np_vals[np_ok]]]] = False
            if not np.any(keep2):
                return
            pos_arr = pos_arr[keep2]
            vals = vals[keep2]
            keys = keys[keep2]
            if keys.size > 1:
                _, first_i = np.unique(keys, return_index=True)
                if first_i.size < keys.size:
                    first_i.sort()
                    pos_arr = pos_arr[first_i]
                    vals = vals[first_i]
            candidate_rows.extend_numeric_block(dt_int, pos_arr, mt_int, vals)

        def add(
            device_type_code: int,
            device_type: str,
            device_name: str,
            device_pos: int,
            meas_type_code: int,
            meas_type: str,
            value: float,
        ) -> None:
            nonlocal existing_keys
            if int(device_pos) < 0:
                return
            mt_int = int(meas_type_code)
            if allowed_meas_map is not None:
                allowed_mts = allowed_meas_map.get(int(device_type_code))
                if allowed_mts is None or mt_int not in allowed_mts:
                    return
            if existing_keys is None:
                existing_keys = self._active_measurement_key_set_ref()
            key = self._active_measurement_key(device_type_code, int(device_pos), mt_int)
            if key in existing_keys or key in candidate_keys:
                return
            if mt_int in _VOLTAGE_MEASUREMENT_TYPES:
                node_pos = self._voltage_measurement_node_pos_from_code(device_type_code, device_pos, mt_int)
                if 0 <= node_pos < covered_v_size and covered_v_mask[node_pos]:
                    return
            pseudo_name = f"pseudo_obs_{meas_type.lower()}_{device_name}" if store_strings else ""
            candidate_rows.add(
                pseudo_name,
                device_type,
                int(device_type_code),
                device_name,
                int(device_pos),
                meas_type,
                int(meas_type_code),
                float(value),
            )
            candidate_keys.add(key)

        bus = np.asarray(ppc["bus"], dtype=np.float64)
        if need_bus:
            node_solver_pos = getattr(self, "_ac_node_solver_pos_by_ppc_row", None)
            if node_solver_pos is None:
                self._build_ppc_state_index_arrays()
                node_solver_pos = getattr(self, "_ac_node_solver_pos_by_ppc_row", np.asarray([], dtype=np.int32))
            node_rows = np.flatnonzero(np.asarray(node_solver_pos, dtype=np.int32) >= 0).astype(np.int64, copy=False)
            if node_rows.size > 1:
                node_rows = node_rows[np.argsort(bus[node_rows.astype(np.intp, copy=False), BUS_COLS["idx"]], kind="stable")]
            node_plan_pos = self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACNode, node_rows, bus.shape[0])
            bus_v = bus[node_rows.astype(np.intp, copy=False), BUS_COLS["voltage"]]
            bus_v = np.where(bus_v != 0.0, bus_v, 1.0)
            add_batch_numeric(
                DEVICE_TYPE_ACNode,
                node_plan_pos,
                MEAS_TYPE_V,
                bus_v,
                node_pos_lookup=getattr(self, "_ac_node_plan_pos", None),
            )

        def node_voltage_for_rows(device_topology, rows: np.ndarray) -> np.ndarray:
            if rows.size == 0:
                return np.asarray([], dtype=np.float64)
            node_pos = np.asarray(device_topology.node_pos, dtype=np.int32)[rows.astype(np.intp, copy=False)]
            voltage = np.ones(rows.size, dtype=np.float64)
            valid = (node_pos >= 0) & (node_pos < bus.shape[0])
            if np.any(valid):
                voltage[valid] = bus[node_pos[valid].astype(np.intp, copy=False), BUS_COLS["voltage"]]
            return voltage

        if need_load:
            load = np.asarray(ppc["load"], dtype=np.float64)
            load_topology = topology.devices.get("load")
            load_rows = (
                self._sorted_alive_ppc_rows(load, LOAD_COLS["idx"], load_topology.alive_mask)
                if load_topology is not None
                else np.asarray([], dtype=np.int64)
            )
            if load_rows.size:
                load_voltage = node_voltage_for_rows(load_topology, load_rows)
                load_table = load[load_rows.astype(np.intp, copy=False)]
                p_values = load_table[:, LOAD_COLS["pbase"]] * (
                    load_table[:, LOAD_COLS["pv0"]]
                    + load_table[:, LOAD_COLS["pv1"]] * load_voltage
                    + load_table[:, LOAD_COLS["pv2"]] * load_voltage * load_voltage
                )
                q_values = load_table[:, LOAD_COLS["qbase"]] * (
                    load_table[:, LOAD_COLS["qv0"]]
                    + load_table[:, LOAD_COLS["qv1"]] * load_voltage
                    + load_table[:, LOAD_COLS["qv2"]] * load_voltage * load_voltage
                )
                load_plan_pos = self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACLoad, load_rows, load.shape[0])
                load_v_nz = np.where(load_voltage != 0.0, load_voltage, 1.0)
                add_batch_numeric(DEVICE_TYPE_ACLoad, load_plan_pos, MEAS_TYPE_P_LOAD, p_values)
                add_batch_numeric(DEVICE_TYPE_ACLoad, load_plan_pos, MEAS_TYPE_Q_LOAD, q_values)
                add_batch_numeric(
                    DEVICE_TYPE_ACLoad,
                    load_plan_pos,
                    MEAS_TYPE_V_LOAD,
                    load_v_nz,
                    node_pos_lookup=getattr(self, "_ac_load_plan_node_pos", None),
                )

        if need_gen:
            gen = np.asarray(ppc["gen"], dtype=np.float64)
            gen_topology = topology.devices.get("gen")
            gen_rows = (
                self._sorted_alive_ppc_rows(gen, GEN_COLS["idx"], gen_topology.alive_mask)
                if gen_topology is not None
                else np.asarray([], dtype=np.int64)
            )
            if gen_rows.size:
                gen_voltage = node_voltage_for_rows(gen_topology, gen_rows)
                gen_table = gen[gen_rows.astype(np.intp, copy=False)]
                p_values = gen_table[:, GEN_COLS["p"]]
                q_values = gen_table[:, GEN_COLS["q"]]
                setpoint_mask = (np.abs(p_values) <= 1e-12) & (np.abs(q_values) <= 1e-12)
                if np.any(setpoint_mask):
                    p_values = p_values.copy()
                    q_values = q_values.copy()
                    p_values[setpoint_mask] = gen_table[setpoint_mask, GEN_COLS["p_set"]]
                    q_values[setpoint_mask] = gen_table[setpoint_mask, GEN_COLS["q_set"]]
                gen_plan_pos = self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACGenerator, gen_rows, gen.shape[0])
                gen_v_nz = np.where(gen_voltage != 0.0, gen_voltage, 1.0)
                add_batch_numeric(DEVICE_TYPE_ACGenerator, gen_plan_pos, MEAS_TYPE_P_GEN, p_values)
                add_batch_numeric(DEVICE_TYPE_ACGenerator, gen_plan_pos, MEAS_TYPE_Q_GEN, q_values)
                add_batch_numeric(
                    DEVICE_TYPE_ACGenerator,
                    gen_plan_pos,
                    MEAS_TYPE_V_GEN,
                    gen_v_nz,
                    node_pos_lookup=getattr(self, "_ac_generator_plan_node_pos", None),
                )

        def add_terminal_candidates(
            device_type_code: int,
            device_type: str,
            table_name: str,
            name_key: str,
            device_key: str,
            cols: Dict[str, int],
        ) -> None:
            table = np.asarray(ppc[table_name], dtype=np.float64)
            device_topology = topology.devices.get(device_key)
            rows = (
                self._sorted_alive_ppc_rows(table, cols["idx"], device_topology.alive_mask)
                if device_topology is not None
                else np.asarray([], dtype=np.int64)
            )
            if rows.size == 0:
                return
            table_rows = table[rows.astype(np.intp, copy=False)]
            plan_pos = self._plan_pos_for_ppc_rows(int(device_type_code), rows, table.shape[0])
            names = (
                self._ppc_names_for_rows(ppc[name_key], rows)
                if store_strings
                else repeat("", int(rows.size))
            )
            for name, pos, values in zip(names, plan_pos, table_rows):
                device_name = str(name) if store_strings else ""
                add(device_type_code, device_type, device_name, int(pos), MEAS_TYPE_P_FROM, "P_FROM", float(values[cols["i_p"]] or 0.0))
                add(device_type_code, device_type, device_name, int(pos), MEAS_TYPE_Q_FROM, "Q_FROM", float(values[cols["i_q"]] or 0.0))
                add(device_type_code, device_type, device_name, int(pos), MEAS_TYPE_P_TO, "P_TO", float(values[cols["j_p"]] or 0.0))
                add(device_type_code, device_type, device_name, int(pos), MEAS_TYPE_Q_TO, "Q_TO", float(values[cols["j_q"]] or 0.0))

        if need_branch:
            add_terminal_candidates(DEVICE_TYPE_ACBranch, "ACBranch", "branch", "branch_name", "branch", BRANCH_COLS)
        if need_trans:
            add_terminal_candidates(DEVICE_TYPE_ACTransformer, "ACTransformer", "transformer", "transformer_name", "transformer", TRANSFORMER_COLS)

        def add_three_terminal_candidates() -> None:
            table = np.asarray(
                ppc.get(
                    "three_winding_transformer",
                    np.zeros((0, len(THREE_WINDING_TRANSFORMER_COLS))),
                ),
                dtype=np.float64,
            )
            device_topology = topology.devices.get("three_winding_transformer")
            rows = (
                self._sorted_alive_ppc_rows(
                    table,
                    THREE_WINDING_TRANSFORMER_COLS["idx"],
                    device_topology.alive_mask,
                )
                if device_topology is not None
                else np.asarray([], dtype=np.int64)
            )
            if rows.size == 0:
                return
            table_rows = table[rows.astype(np.intp, copy=False)]
            plan_pos = self._plan_pos_for_ppc_rows(
                DEVICE_TYPE_ACThreeWindingTransformer,
                rows,
                table.shape[0],
            )
            names = (
                self._ppc_names_for_rows(ppc["three_winding_transformer_name"], rows)
                if store_strings
                else repeat("", int(rows.size))
            )
            terminal_specs = (
                ("i", MEAS_TYPE_P_FROM, "P_FROM", MEAS_TYPE_Q_FROM, "Q_FROM"),
                ("j", MEAS_TYPE_P_TO, "P_TO", MEAS_TYPE_Q_TO, "Q_TO"),
                ("k", MEAS_TYPE_P_THIRD, "P_THIRD", MEAS_TYPE_Q_THIRD, "Q_THIRD"),
            )
            cols = THREE_WINDING_TRANSFORMER_COLS
            for name, pos, values in zip(names, plan_pos, table_rows):
                device_name = str(name) if store_strings else ""
                for terminal, p_code, p_name, q_code, q_name in terminal_specs:
                    add(
                        DEVICE_TYPE_ACThreeWindingTransformer,
                        "ACThreeWindingTransformer",
                        device_name,
                        int(pos),
                        p_code,
                        p_name,
                        float(values[cols[f"{terminal}_p"]] or 0.0),
                    )
                    add(
                        DEVICE_TYPE_ACThreeWindingTransformer,
                        "ACThreeWindingTransformer",
                        device_name,
                        int(pos),
                        q_code,
                        q_name,
                        float(values[cols[f"{terminal}_q"]] or 0.0),
                    )

        if need_3w:
            add_three_terminal_candidates()

        acac_rows = np.asarray(getattr(self, "_ac_acac_power_rows", ()), dtype=np.int64) if need_acac else np.empty(0, dtype=np.int64)
        if acac_rows.size:
            acac_tbl_cand = np.asarray(ppc.get("acac", np.zeros((0, 0))), dtype=np.float64)
            acac_plan_pos = (
                self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACACConverter, acac_rows, acac_tbl_cand.shape[0])
                if acac_tbl_cand.shape[0] > 0
                else np.arange(acac_rows.size, dtype=np.int64)
            )
            acac_names = (
                np.asarray(getattr(self, "_ac_acac_power_names", ()), dtype=object)
                if store_strings
                else repeat("", int(acac_rows.size))
            )
            acac_i_pos = np.asarray(self._ac_acac_power_i_pos, dtype=np.int64)
            acac_j_pos = np.asarray(self._ac_acac_power_j_pos, dtype=np.int64)
            i_voltage = np.maximum(self.file_voltage[acac_i_pos], self.voltage_floor)
            j_voltage = np.maximum(self.file_voltage[acac_j_pos], self.voltage_floor)
            for name, pos, p_from, q_from, p_to, q_to, v_from, v_to in zip(
                acac_names,
                acac_plan_pos,
                self.initial_acac_p_from_array,
                self.initial_acac_q_from_array,
                self.initial_acac_p_to_array,
                self.initial_acac_q_to_array,
                i_voltage,
                j_voltage,
            ):
                device_name = str(name) if store_strings else ""
                add(DEVICE_TYPE_ACACConverter, "ACACConverter", device_name, int(pos), MEAS_TYPE_P_FROM, "P_FROM", float(p_from))
                add(DEVICE_TYPE_ACACConverter, "ACACConverter", device_name, int(pos), MEAS_TYPE_Q_FROM, "Q_FROM", float(q_from))
                add(DEVICE_TYPE_ACACConverter, "ACACConverter", device_name, int(pos), MEAS_TYPE_V_FROM, "V_FROM", float(v_from))
                add(DEVICE_TYPE_ACACConverter, "ACACConverter", device_name, int(pos), MEAS_TYPE_P_TO, "P_TO", float(p_to))
                add(DEVICE_TYPE_ACACConverter, "ACACConverter", device_name, int(pos), MEAS_TYPE_Q_TO, "Q_TO", float(q_to))
                add(DEVICE_TYPE_ACACConverter, "ACACConverter", device_name, int(pos), MEAS_TYPE_V_TO, "V_TO", float(v_to))

        candidate_table = self._pseudo_measurement_table(
            candidate_rows.names,
            candidate_rows.device_types,
            candidate_rows.device_names,
            candidate_rows.meas_types,
            candidate_rows.values,
            self.pseudo_measurement_weight_pq,
            device_type_codes=candidate_rows.device_type_codes,
            meas_type_codes=candidate_rows.meas_type_codes,
            device_positions=candidate_rows.device_positions,
        )
        return MeasurementTableView(candidate_table, normalized=True)

    def _rank_restoring_candidate_indices(self, candidates: Sequence[Measurement], max_add: int) -> np.ndarray:
        """Select candidate rows that participate in a higher structural-rank matching."""
        if max_add <= 0 or not candidates:
            return np.asarray([], dtype=np.int64)
        base_measurements = self.active_measurements
        x = self.initial_state()
        base_h = self.jacobian_sparse(x, base_measurements)
        base_rank = sparse_structural_rank(base_h)
        if base_rank is None or base_rank >= self.n_state:
            return np.asarray([], dtype=np.int64)

        base_table = _measurement_table_from_measurements(base_measurements)
        candidate_table = _measurement_table_from_measurements(candidates)
        combined_measurements = MeasurementTableView(
            concat_measurement_tables(base_table, candidate_table),
            normalized=getattr(base_measurements, "normalized", False),
        )
        combined_h = self.jacobian_sparse(x, combined_measurements)
        combined_rank = sparse_structural_rank(combined_h)
        if combined_rank is None or combined_rank <= base_rank:
            return np.asarray([], dtype=np.int64)

        matching = sp_maximum_bipartite_matching(clean_sparse_explicit_zeros(combined_h), perm_type="row")
        base_rows = len(base_measurements)
        selected = np.asarray(matching, dtype=np.int64)
        selected = selected[selected >= base_rows] - int(base_rows)
        if selected.size:
            selected = np.unique(selected)[:max_add].astype(np.int64, copy=False)
        remaining = max_add - int(selected.size)
        if remaining <= 0:
            return selected

        selected_rows = selected.astype(np.int64, copy=False)
        all_candidate_rows = np.arange(len(candidates), dtype=np.int64)
        remaining_mask = np.ones(all_candidate_rows.size, dtype=bool)
        if selected_rows.size:
            remaining_mask[selected_rows.astype(np.intp, copy=False)] = False
        remaining_rows = all_candidate_rows[remaining_mask]
        if remaining_rows.size == 0:
            return selected

        selected_table = measurement_table_take(candidate_table, selected_rows)
        remaining_table = measurement_table_take(candidate_table, remaining_rows)
        current_measurements = MeasurementTableView(
            concat_measurement_tables(base_table, selected_table),
            normalized=getattr(base_measurements, "normalized", False),
        )
        current_h = self.jacobian_sparse(x, current_measurements)
        remaining_candidates = MeasurementTableView(remaining_table, normalized=True)
        candidate_h = self.jacobian_sparse(x, remaining_candidates)
        anchor_local_indices = self._angle_anchor_candidate_indices(current_h, candidate_h, remaining)
        anchor_local_indices = np.asarray(anchor_local_indices, dtype=np.int64)
        if anchor_local_indices.size == 0:
            return selected

        valid_anchor = (anchor_local_indices >= 0) & (anchor_local_indices < remaining_rows.size)
        if not np.any(valid_anchor):
            return selected
        anchor_rows = remaining_rows[anchor_local_indices[valid_anchor].astype(np.intp, copy=False)]
        return np.unique(np.concatenate((selected, anchor_rows.astype(np.int64, copy=False))))[:max_add]

    def _angle_anchor_candidate_indices(self, current_h, candidate_h, max_add: int) -> np.ndarray:
        """Select non-angle rows that connect unanchored angle components to an anchored component."""
        if max_add <= 0 or self.n_angle <= 0 or candidate_h.shape[0] == 0:
            return np.asarray([], dtype=np.int64)
        tol = 1e-12
        current_angle = current_h[:, : self.n_angle].tocsr() if issparse(current_h) else csr_matrix(current_h[:, : self.n_angle])
        n_angle = self.n_angle
        parent = np.arange(n_angle, dtype=np.int32)
        anchored = np.zeros(n_angle, dtype=bool)

        def find(pos: int) -> int:
            while int(parent[pos]) != pos:
                parent[pos] = parent[int(parent[pos])]
                pos = int(parent[pos])
            return int(pos)

        def union(left: int, right: int) -> int:
            root_l = find(left)
            root_r = find(right)
            if root_l != root_r:
                parent[root_r] = root_l
                anchored[root_l] = anchored[root_l] or anchored[root_r]
            return root_l

        for row in range(current_angle.shape[0]):
            start = int(current_angle.indptr[row])
            end = int(current_angle.indptr[row + 1])
            if start == end:
                continue
            cols = current_angle.indices[start:end]
            vals = current_angle.data[start:end]
            keep = np.abs(vals) > tol
            if not np.any(keep):
                continue
            cols = cols[keep]
            vals = vals[keep]
            root = int(cols[0])
            for col in cols[1:]:
                root = union(root, int(col))
            root = find(root)
            if abs(float(np.sum(vals))) > tol:
                anchored[root] = True

        roots = {find(col) for col in range(n_angle)}
        anchored_roots = {find(col) for col in range(n_angle) if anchored[find(col)]}
        if roots and roots.issubset(anchored_roots):
            return np.asarray([], dtype=np.int64)

        candidate_angle = candidate_h[:, : self.n_angle].tocsr() if issparse(candidate_h) else csr_matrix(candidate_h[:, : self.n_angle])
        row_roots: List[Tuple[int, Tuple[int, ...], bool]] = []
        incident: Dict[int, List[int]] = {}
        anchor_rows: List[int] = []
        for row in range(candidate_angle.shape[0]):
            start = int(candidate_angle.indptr[row])
            end = int(candidate_angle.indptr[row + 1])
            if start == end:
                continue
            cols = candidate_angle.indices[start:end]
            vals = candidate_angle.data[start:end]
            keep = np.abs(vals) > tol
            if not np.any(keep):
                continue
            vals = vals[keep]
            row_component_roots = tuple(sorted({find(int(col)) for col in cols[keep]}))
            if not row_component_roots:
                continue
            row_id = len(row_roots)
            is_anchor_row = abs(float(np.sum(vals))) > tol
            row_roots.append((row, row_component_roots, is_anchor_row))
            if is_anchor_row:
                anchor_rows.append(row_id)
            for root in row_component_roots:
                incident.setdefault(root, []).append(row_id)

        selected = np.empty(min(int(max_add), int(candidate_angle.shape[0])), dtype=np.int64)
        selected_count = 0
        used_rows = set()
        visited = set(anchored_roots)
        queue = list(anchored_roots)

        def activate(row_id: int) -> None:
            nonlocal selected_count
            if selected_count >= max_add or row_id in used_rows:
                return
            candidate_row, component_roots, _is_anchor_row = row_roots[row_id]
            new_roots = [root for root in component_roots if root not in visited]
            if not new_roots:
                return
            used_rows.add(row_id)
            selected[selected_count] = int(candidate_row)
            selected_count += 1
            for root in new_roots:
                visited.add(root)
                queue.append(root)

        for row_id in anchor_rows:
            activate(row_id)
            if selected_count >= max_add:
                break

        cursor = 0
        while cursor < len(queue) and selected_count < max_add:
            root = queue[cursor]
            cursor += 1
            for row_id in incident.get(root, ()):
                activate(row_id)
                if selected_count >= max_add:
                    break
        return selected[:selected_count].astype(np.int64, copy=False)

    def _append_targeted_observability_pseudo(
        self,
        next_idx: int,
        state_idx: int,
        existing_keys: set,
        max_add_or_unused,
        max_add: Optional[int] = None,
        pending_batch: Optional[Dict[str, list]] = None,
    ) -> Tuple[int, int]:
        """Translate a weak compact AC state into the smallest useful pseudo measurement."""
        if max_add is None:
            max_add = int(max_add_or_unused)
        else:
            max_add = int(max_add)
        arrays = self._state_meta_arrays_ref()
        state_pos = int(state_idx)
        if state_pos < 0 or state_pos >= int(np.asarray(arrays["kind"], dtype=object).size):
            return next_idx, 0
        meta_kind = str(arrays["kind"][state_pos])
        name = str(arrays["device_name"][state_pos])
        device_type_code = int(arrays["device_type_code"][state_pos])
        device_pos = int(arrays["device_pos"][state_pos])
        added_total = 0

        def add(
            target_device_type_code: int,
            device_type: str,
            device_name: str,
            target_device_pos: int,
            target_meas_type_code: int,
            meas_type: str,
            value: float,
        ) -> Tuple[int, int]:
            nonlocal added_total
            if added_total >= max_add:
                return next_idx, 0
            target_device_type_code = int(target_device_type_code)
            target_device_pos = int(target_device_pos)
            target_meas_type_code = int(target_meas_type_code)
            if target_device_type_code <= 0 or target_device_pos < 0 or target_meas_type_code <= 0:
                return next_idx, 0
            key = self._active_measurement_key(target_device_type_code, target_device_pos, target_meas_type_code)
            pseudo_name = f"pseudo_obs_{meas_type.lower()}_{device_name}"
            if (
                target_meas_type_code in _VOLTAGE_MEASUREMENT_TYPES
                and self._voltage_pseudo_is_covered_by_code(
                    target_device_type_code,
                    target_device_pos,
                    target_meas_type_code,
                )
            ):
                return next_idx, 0
            if key in existing_keys:
                return next_idx, 0
            if pending_batch is not None:
                pending_batch["names"].append(pseudo_name)
                pending_batch["device_types"].append(device_type)
                pending_batch["device_names"].append(device_name)
                pending_batch["meas_types"].append(meas_type)
                pending_batch["values"].append(value)
                pending_batch["device_type_codes"].append(target_device_type_code)
                pending_batch["meas_type_codes"].append(target_meas_type_code)
                pending_batch["device_positions"].append(target_device_pos)
                new_idx = next_idx + 1
            else:
                new_idx = self._append_pseudo_measurement_rows(
                    next_idx,
                    [pseudo_name],
                    [device_type],
                    [device_name],
                    [meas_type],
                    [value],
                    device_type_codes=[target_device_type_code],
                    meas_type_codes=[target_meas_type_code],
                    device_positions=[target_device_pos],
                )
            existing_keys.add(key)
            added_total += 1
            return new_idx, 1

        def plan_ppc_row(target_device_type_code: int, target_device_pos: int) -> int:
            rows = getattr(self, "_ac_measurement_plan_rows_by_type_code", {}).get(int(target_device_type_code))
            if rows is None:
                return -1
            rows = np.asarray(rows, dtype=np.int64)
            if target_device_pos < 0 or target_device_pos >= rows.size:
                return -1
            return int(rows[target_device_pos])

        def node_voltage_seed(target_device_pos: int) -> float:
            plan_pos = int(target_device_pos)
            node_plan_pos = np.asarray(getattr(self, "_ac_node_plan_pos", ()), dtype=np.int64)
            if 0 <= plan_pos < node_plan_pos.size:
                node_pos = int(node_plan_pos[plan_pos])
                if 0 <= node_pos < len(getattr(self, "file_voltage", ())):
                    base_v = float(self.file_voltage[node_pos] or 1.0)
                    if bool(getattr(self, "flat_start", False)) or abs(base_v - 1.0) <= 1.0e-6:
                        prior = getattr(self, "_ac_voltage_prior_cache", None)
                        if prior is None or int(prior.size) != int(getattr(self, "n_nodes", 0)):
                            prior = self._build_ac_voltage_prior_by_pos(default_values=self.file_voltage)
                            self._ac_voltage_prior_cache = prior
                        if 0 <= node_pos < prior.size:
                            return float(prior[node_pos])
                    return base_v
            return 1.0

        def terminal_pq(table_name: str, cols: Dict[str, int], target_device_type_code: int, target_device_pos: int) -> Tuple[float, float]:
            ppc = self._ac_ppc_dict()
            row = plan_ppc_row(target_device_type_code, target_device_pos)
            table = np.asarray(ppc.get(table_name, np.zeros((0, len(cols)))), dtype=np.float64)
            if row < 0 or row >= table.shape[0]:
                return 0.0, 0.0
            values = table[row]
            p_col = cols.get("p", cols.get("i_p"))
            q_col = cols.get("q", cols.get("i_q"))
            return (
                float(values[p_col] or 0.0) if p_col is not None else 0.0,
                float(values[q_col] or 0.0) if q_col is not None else 0.0,
            )

        def generator_pq(target_device_pos: int) -> Tuple[float, float]:
            plan_pos = int(target_device_pos)
            state_index = np.asarray(getattr(self, "_ac_generator_plan_index", ()), dtype=np.int64)
            if plan_pos < 0 or plan_pos >= state_index.size:
                return 0.0, 0.0
            idx = int(state_index[plan_pos])
            if idx < 0:
                return 0.0, 0.0
            return float(self.initial_gen_p_array[idx]), float(self.initial_gen_q_array[idx])

        def load_pq(target_device_pos: int) -> Tuple[float, float]:
            plan_pos = int(target_device_pos)
            state_index = np.asarray(getattr(self, "_ac_load_plan_index", ()), dtype=np.int64)
            if plan_pos < 0 or plan_pos >= state_index.size:
                return 0.0, 0.0
            idx = int(state_index[plan_pos])
            if idx < 0:
                return 0.0, 0.0
            return float(self.initial_load_p_array[idx]), float(self.initial_load_q_array[idx])

        if meta_kind == "angle":
            return next_idx, 0
        if meta_kind == "voltage" and device_type_code == DEVICE_TYPE_ACNode:
            return add(
                DEVICE_TYPE_ACNode,
                "ACNode",
                name,
                device_pos,
                MEAS_TYPE_V,
                "V",
                node_voltage_seed(device_pos),
            )
        if meta_kind == "zero_current" and device_type_code == DEVICE_TYPE_ACZeroBranch:
            p, q = terminal_pq("zero_branch", ZERO_BRANCH_COLS, device_type_code, device_pos)
            next_idx, added_p = add(device_type_code, "ACZeroBranch", name, device_pos, MEAS_TYPE_P_FROM, "P_FROM", p)
            next_idx, added_q = add(device_type_code, "ACZeroBranch", name, device_pos, MEAS_TYPE_Q_FROM, "Q_FROM", q)
            next_idx, added_p_to = add(device_type_code, "ACZeroBranch", name, device_pos, MEAS_TYPE_P_TO, "P_TO", -p)
            next_idx, added_q_to = add(device_type_code, "ACZeroBranch", name, device_pos, MEAS_TYPE_Q_TO, "Q_TO", -q)
            return next_idx, added_p + added_q + added_p_to + added_q_to
        if meta_kind == "break_current" and device_type_code == DEVICE_TYPE_ACBreak:
            p, q = terminal_pq("break", BREAK_COLS, device_type_code, device_pos)
            next_idx, added_p = add(device_type_code, "ACBreak", name, device_pos, MEAS_TYPE_P_FROM, "P_FROM", p)
            next_idx, added_q = add(device_type_code, "ACBreak", name, device_pos, MEAS_TYPE_Q_FROM, "Q_FROM", q)
            next_idx, added_p_to = add(device_type_code, "ACBreak", name, device_pos, MEAS_TYPE_P_TO, "P_TO", -p)
            next_idx, added_q_to = add(device_type_code, "ACBreak", name, device_pos, MEAS_TYPE_Q_TO, "Q_TO", -q)
            return next_idx, added_p + added_q + added_p_to + added_q_to
        if meta_kind == "branch_zero_current" and device_type_code == DEVICE_TYPE_ACBranch:
            p, q = terminal_pq("branch", BRANCH_COLS, device_type_code, device_pos)
            next_idx, added_p = add(device_type_code, "ACBranch", name, device_pos, MEAS_TYPE_P_FROM, "P_FROM", p)
            next_idx, added_q = add(device_type_code, "ACBranch", name, device_pos, MEAS_TYPE_Q_FROM, "Q_FROM", q)
            next_idx, added_p_to = add(device_type_code, "ACBranch", name, device_pos, MEAS_TYPE_P_TO, "P_TO", -p)
            next_idx, added_q_to = add(device_type_code, "ACBranch", name, device_pos, MEAS_TYPE_Q_TO, "Q_TO", -q)
            return next_idx, added_p + added_q + added_p_to + added_q_to
        if meta_kind == "transformer_zero_current" and device_type_code == DEVICE_TYPE_ACTransformer:
            p, q = terminal_pq("transformer", TRANSFORMER_COLS, device_type_code, device_pos)
            next_idx, added_p = add(device_type_code, "ACTransformer", name, device_pos, MEAS_TYPE_P_FROM, "P_FROM", p)
            next_idx, added_q = add(device_type_code, "ACTransformer", name, device_pos, MEAS_TYPE_Q_FROM, "Q_FROM", q)
            next_idx, added_p_to = add(device_type_code, "ACTransformer", name, device_pos, MEAS_TYPE_P_TO, "P_TO", -p)
            next_idx, added_q_to = add(device_type_code, "ACTransformer", name, device_pos, MEAS_TYPE_Q_TO, "Q_TO", -q)
            return next_idx, added_p + added_q + added_p_to + added_q_to
        if meta_kind in ("generator_p", "generator_q") and device_type_code == DEVICE_TYPE_ACGenerator:
            p, q = generator_pq(device_pos)
            meas_type_code = MEAS_TYPE_P_GEN if meta_kind == "generator_p" else MEAS_TYPE_Q_GEN
            meas_type = "P_GEN" if meta_kind == "generator_p" else "Q_GEN"
            return add(device_type_code, "ACGenerator", name, device_pos, meas_type_code, meas_type, p if meta_kind == "generator_p" else q)
        if meta_kind in ("load_p", "load_q") and device_type_code == DEVICE_TYPE_ACLoad:
            p, q = load_pq(device_pos)
            meas_type_code = MEAS_TYPE_P_LOAD if meta_kind == "load_p" else MEAS_TYPE_Q_LOAD
            meas_type = "P_LOAD" if meta_kind == "load_p" else "Q_LOAD"
            return add(device_type_code, "ACLoad", name, device_pos, meas_type_code, meas_type, p if meta_kind == "load_p" else q)
        if meta_kind in ("acac_p_from", "acac_q_from", "acac_p_to", "acac_q_to") and device_type_code == DEVICE_TYPE_ACACConverter:
            acac_map = {
                "acac_p_from": (MEAS_TYPE_P_FROM, "P_FROM", self.initial_acac_p_from_array),
                "acac_q_from": (MEAS_TYPE_Q_FROM, "Q_FROM", self.initial_acac_q_from_array),
                "acac_p_to": (MEAS_TYPE_P_TO, "P_TO", self.initial_acac_p_to_array),
                "acac_q_to": (MEAS_TYPE_Q_TO, "Q_TO", self.initial_acac_q_to_array),
            }
            m_code, m_name, val_src = acac_map[meta_kind]
            ppc = self._ac_ppc_dict()
            acac_ppc_rows = np.asarray(getattr(self, "_ac_acac_power_rows", ()), dtype=np.int64)
            acac_tbl = np.asarray(ppc.get("acac", np.zeros((0, 0))), dtype=np.float64)
            plan_to_state = (
                self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACACConverter, acac_ppc_rows, acac_tbl.shape[0])
                if (acac_ppc_rows.size > 0 and acac_tbl.shape[0] > 0)
                else np.arange(int(val_src.size), dtype=np.int64)
            )
            hit_st = np.flatnonzero(plan_to_state == int(device_pos))
            st_i = int(hit_st[0]) if hit_st.size else int(device_pos)
            seed_val = float(val_src[st_i]) if 0 <= st_i < int(val_src.size) else 0.0
            return add(device_type_code, "ACACConverter", name, device_pos, m_code, m_name, seed_val)
        return next_idx, 0

    def _add_zero_impedance_loop_rank_pseudo_measurements(self) -> int:
        """为零阻抗拓扑闭环中缺乏直接功率观测的弦边补充极弱保秩伪量测，消除环流零空间。

        物理与数学原理：
        当两条或多条零阻抗支路（含 ACZeroBranch、ACBreak 及按零阻抗处理的小阻抗 ACBranch/ACTransformer）
        在原始母线图上构成闭环，且环上全部支路均缺乏直接有功（或无功）量测时，两端节点功率平衡方程
        仅约束支路电流之和，环流差自由度严格落入雅可比矩阵零空间（单列对角元不小故逃过常规弱状态筛查）。
        此处分别在有功/无功通道对无直接观测的零阻抗边建并查集生成树，仅向闭环弦边补挂极弱 P_FROM/Q_FROM
        伪量测，彻底恢复正规方程满秩正定性且对有量测支路和树状零阻抗支路零干扰。
        """
        if int(getattr(self, "n_switch_current", 0)) <= 1:
            return 0
        ppc = self._ac_ppc_dict()
        base_table = _measurement_table_from_measurements(self.measurements)
        if base_table is None:
            return 0

        # 收集已有有效直接 P / Q 观测的 (device_type_code, device_pos)
        dt_arr = np.asarray(base_table.device_type_code, dtype=np.int16)
        mt_arr = np.asarray(base_table.meas_type_code, dtype=np.int16)
        dp_arr = np.asarray(base_table.device_pos, dtype=np.int64)
        val_arr = np.asarray(base_table.valid, dtype=bool)
        w_arr = np.asarray(base_table.weight, dtype=np.float64)
        active_m = val_arr & (w_arr > 0.0) & (dp_arr >= 0)
        p_obs_mask = active_m & ((mt_arr == MEAS_TYPE_P_FROM) | (mt_arr == MEAS_TYPE_P_TO))
        q_obs_mask = active_m & ((mt_arr == MEAS_TYPE_Q_FROM) | (mt_arr == MEAS_TYPE_Q_TO))
        p_obs_keys = set(zip(dt_arr[p_obs_mask].tolist(), dp_arr[p_obs_mask].tolist()))
        q_obs_keys = set(zip(dt_arr[q_obs_mask].tolist(), dp_arr[q_obs_mask].tolist()))

        # 汇总所有进入零阻抗电流体系的边（使用拓扑合并后的求解器端点 solver_pos，覆盖闭合开关并列/自环零阻环流）
        zero_edges = []
        specs = (
            (DEVICE_TYPE_ACZeroBranch, "ACZeroBranch", "zero_branch", ZERO_BRANCH_COLS, "_ac_zero_branch_plan_rows", "_ac_zero_branch_plan_current_pos", "_ac_zero_branch_plan_i", "_ac_zero_branch_plan_j"),
            (DEVICE_TYPE_ACBreak, "ACBreak", "break", BREAK_COLS, "_ac_break_plan_rows", "_ac_break_plan_current_pos", "_ac_break_plan_i", "_ac_break_plan_j"),
            (DEVICE_TYPE_ACBranch, "ACBranch", "branch", BRANCH_COLS, "_ac_branch_plan_rows", "_ac_branch_plan_current_pos", "_ac_branch_plan_i", "_ac_branch_plan_j"),
            (DEVICE_TYPE_ACTransformer, "ACTransformer", "transformer", TRANSFORMER_COLS, "_ac_transformer_plan_rows", "_ac_transformer_plan_current_pos", "_ac_transformer_plan_i", "_ac_transformer_plan_j"),
        )
        for dt_code, dt_name, tbl_key, cols, rows_attr, cur_attr, pi_attr, pj_attr in specs:
            plan_rows = np.asarray(getattr(self, rows_attr, ()), dtype=np.int64)
            plan_cur = np.asarray(getattr(self, cur_attr, ()), dtype=np.int64)
            plan_i = np.asarray(getattr(self, pi_attr, ()), dtype=np.int64)
            plan_j = np.asarray(getattr(self, pj_attr, ()), dtype=np.int64)
            if plan_rows.size == 0 or plan_cur.size != plan_rows.size:
                continue
            tbl = np.asarray(ppc.get(tbl_key, np.zeros((0, len(cols)))), dtype=np.float64)
            names = np.asarray(ppc.get(f"{tbl_key}_name", ()), dtype=object)
            ci = int(cols["i_node"])
            cj = int(cols["j_node"])
            use_solver_ep = (plan_i.size == plan_rows.size and plan_j.size == plan_rows.size)
            for plan_pos in np.flatnonzero(plan_cur >= 0).tolist():
                ppc_row = int(plan_rows[plan_pos])
                if ppc_row < 0 or ppc_row >= tbl.shape[0]:
                    continue
                if use_solver_ep:
                    u = int(plan_i[plan_pos])
                    v = int(plan_j[plan_pos])
                else:
                    u = int(tbl[ppc_row, ci])
                    v = int(tbl[ppc_row, cj])
                dname = str(names[ppc_row]) if ppc_row < names.size else f"{dt_name}_{ppc_row}"
                zero_edges.append((int(dt_code), dt_name, int(plan_pos), dname, u, v))

        if len(zero_edges) <= 1:
            return 0

        def _uf_find(parent: Dict[int, int], node: int) -> int:
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        uf_p: Dict[int, int] = {}
        uf_q: Dict[int, int] = {}
        names_out: List[str] = []
        dt_names_out: List[str] = []
        dev_names_out: List[str] = []
        mt_names_out: List[str] = []
        vals_out: List[float] = []
        dt_codes_out: List[int] = []
        mt_codes_out: List[int] = []
        dp_out: List[int] = []

        for dt_code, dt_name, plan_pos, dname, u, v in zero_edges:
            key = (dt_code, plan_pos)
            if key not in p_obs_keys:
                ru, rv = _uf_find(uf_p, u), _uf_find(uf_p, v)
                if ru == rv:
                    names_out.append(f"pseudo_zloop_p_{dname}")
                    dt_names_out.append(dt_name)
                    dev_names_out.append(dname)
                    mt_names_out.append("P_FROM")
                    vals_out.append(0.0)
                    dt_codes_out.append(dt_code)
                    mt_codes_out.append(int(MEAS_TYPE_P_FROM))
                    dp_out.append(plan_pos)
                else:
                    uf_p[rv] = ru
            if key not in q_obs_keys:
                ru, rv = _uf_find(uf_q, u), _uf_find(uf_q, v)
                if ru == rv:
                    names_out.append(f"pseudo_zloop_q_{dname}")
                    dt_names_out.append(dt_name)
                    dev_names_out.append(dname)
                    mt_names_out.append("Q_FROM")
                    vals_out.append(0.0)
                    dt_codes_out.append(dt_code)
                    mt_codes_out.append(int(MEAS_TYPE_Q_FROM))
                    dp_out.append(plan_pos)
                else:
                    uf_q[rv] = ru

        if not names_out:
            return 0
        next_idx = self._next_measurement_idx()
        self._append_pseudo_measurement_rows(
            next_idx,
            names_out,
            dt_names_out,
            dev_names_out,
            mt_names_out,
            vals_out,
            device_type_codes=dt_codes_out,
            meas_type_codes=mt_codes_out,
            device_positions=dp_out,
        )
        return len(names_out)

    def _add_acac_loss_balance_constraints(self) -> None:
        """为所有存活 ACACConverter 追加双端口有功损耗守恒物理等式约束：
        P_i + P_j - r1 * (P_i^2 + Q_i^2) / V_i^2 - r2 * (P_j^2 + Q_j^2) / V_j^2 = 0。
        """
        acac_i = np.asarray(getattr(self, "_ac_acac_plan_i", ()), dtype=np.int64)
        n_acac = int(acac_i.size)
        if n_acac <= 0:
            return
        base_table = _measurement_table_from_measurements(self.measurements)
        base_count = int(base_table.idx.size)
        existing_mask = np.zeros(n_acac, dtype=bool)
        if base_count > 0:
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            bmt = np.asarray(base_table.meas_type_code, dtype=np.int16)
            bval = np.asarray(base_table.valid, dtype=bool)
            bdp = getattr(base_table, "device_pos", None)
            if bdp is not None and np.asarray(bdp).size == base_count:
                hit = np.flatnonzero(bval & (bdt == DEVICE_TYPE_ACACConverter) & (bmt == MEAS_TYPE_P_LOSS_BALANCE))
                if hit.size:
                    dp_hit = np.asarray(bdp, dtype=np.int64)[hit]
                    dp_hit = dp_hit[(dp_hit >= 0) & (dp_hit < n_acac)]
                    if dp_hit.size:
                        existing_mask[dp_hit] = True
        add_pos = np.flatnonzero(~existing_mask).astype(np.int64)
        if add_pos.size == 0:
            return
        loss_w = 1.0e5
        if base_count > 0:
            bw = np.asarray(base_table.weight, dtype=np.float64)
            bv = np.asarray(base_table.valid, dtype=bool)
            bst = measurement_table_status_code(base_table)
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            real_w = bw[bv & (bst == MEAS_STATUS_NORMAL) & (bdt != DEVICE_TYPE_ACPowerBalance) & (bw > 0.5)]
            if real_w.size:
                loss_w = float(np.clip(100.0 * float(np.median(real_w)), 1.0e4, 1.0e6))
        next_idx = self._next_measurement_idx()
        row_count = int(add_pos.size)
        empty_obj = np.asarray([], dtype=object)
        loss_table = MeasurementTable(
            idx=np.arange(next_idx, next_idx + row_count, dtype=np.int64),
            name=empty_obj,
            device_type=empty_obj,
            device_name=empty_obj,
            meas_type=empty_obj,
            weight=np.full(row_count, loss_w, dtype=np.float64),
            valid=np.ones(row_count, dtype=bool),
            value=np.zeros(row_count, dtype=np.float64),
            device_type_code=np.full(row_count, DEVICE_TYPE_ACACConverter, dtype=np.int16),
            angle_mask=np.zeros(row_count, dtype=bool),
            status_code=np.full(row_count, MEAS_STATUS_NORMAL, dtype=np.int16),
            rows_by_device_type_code={DEVICE_TYPE_ACACConverter: np.arange(row_count, dtype=np.int64)},
            device_name_id=np.full(row_count, -1, dtype=np.int64),
            meas_type_code=np.full(row_count, MEAS_TYPE_P_LOSS_BALANCE, dtype=np.int16),
            device_pos=add_pos,
        )
        self._append_pseudo_measurement_table(loss_table, record_summary=False)

    def _add_power_balance_constraint_measurements(self) -> None:
        """Add nodal AC power-balance equations that tie P/Q states to the grid."""
        next_idx = self._next_measurement_idx()
        node_count = int(getattr(self, "n_nodes", 0))
        if node_count == 0:
            return
        base_table = _measurement_table_from_measurements(self.measurements)
        base_count = int(base_table.idx.size)
        balance_code = DEVICE_TYPE_ACPowerBalance

        # 识别无发电机、无负荷、无并联无功及无 ACAC 扩展状态的纯联络零注入母线
        has_ext_inj = np.zeros(node_count, dtype=bool)
        for attr in (
            "_ac_generator_power_node_pos",
            "_ac_load_power_node_pos",
            "shunt_q_pos_array",
            "_ac_acac_power_i_pos",
            "_ac_acac_power_j_pos",
        ):
            pos_arr = np.asarray(getattr(self, attr, ()), dtype=np.int64)
            if pos_arr.size:
                valid_p = pos_arr[(pos_arr >= 0) & (pos_arr < node_count)]
                if valid_p.size:
                    has_ext_inj[valid_p] = True
        fixed_q = np.asarray(getattr(self, "fixed_shunt_q_injection_array", ()), dtype=np.float64)
        if fixed_q.size == node_count:
            has_ext_inj |= np.abs(fixed_q) > 1e-12
        zi_bus_mask = ~has_ext_inj

        # 统计有效真实测点真实行刚度分布（区分电压测点 ||H||^2=1 与支路潮流测点 ||H||^2~0.5*y_row_sq），
        # 在严守正规方程相对条件数的前提下避免短低阻支路或异构高权重截断零注入紧度
        y_csr = self.Y.tocsr() if hasattr(self.Y, "tocsr") else None
        if y_csr is not None and y_csr.shape == (node_count, node_count) and y_csr.nnz > 0:
            y_abs2 = np.abs(y_csr.data) ** 2
            deg_y = np.diff(y_csr.indptr)
            y_row_sq = np.zeros(node_count, dtype=np.float64)
            nz_r = np.flatnonzero(deg_y > 0)
            if nz_r.size:
                y_row_sq[nz_r] = np.add.reduceat(y_abs2, y_csr.indptr[:-1][nz_r])
            y_row_sq = np.maximum(y_row_sq, 1.0)
        else:
            y_row_sq = np.ones(node_count, dtype=np.float64)
        med_y_sq = float(np.median(y_row_sq[zi_bus_mask])) if np.any(zi_bus_mask) else float(np.median(y_row_sq))

        med_w = 100.0
        max_w = 100.0
        min_stiff = 10.0
        p90_stiff = 100.0 * med_y_sq
        max_stiff = p90_stiff
        if base_count > 0:
            bw = np.asarray(base_table.weight, dtype=np.float64)
            bv = np.asarray(base_table.valid, dtype=bool)
            bst = measurement_table_status_code(base_table)
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            bmt = np.asarray(
                getattr(base_table, "meas_type_code", np.zeros(base_count, dtype=np.int16)),
                dtype=np.int16,
            )
            real_m = bv & (bst == MEAS_STATUS_NORMAL) & (bdt != balance_code) & np.isfinite(bw) & (bw > 0.0)
            if np.any(real_m):
                rw = bw[real_m]
                med_w = float(np.median(rw))
                max_w = float(np.max(rw))
                is_br_flow = np.isin(
                    bdt[real_m],
                    (DEVICE_TYPE_ACBranch, DEVICE_TYPE_ACTransformer, DEVICE_TYPE_ACThreeWindingTransformer),
                ) & (~np.isin(bmt[real_m], (MEAS_TYPE_V, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_V_THIRD)))
                row_jac_est = np.where(is_br_flow, 0.5 * med_y_sq, 1.0)
                real_stiff = rw * row_jac_est
                min_stiff = max(float(np.percentile(real_stiff, 5)), 1.0)
                p90_stiff = max(float(np.percentile(real_stiff, 90)), 100.0)
                max_stiff = float(np.max(real_stiff))

        ref_stiff = max(p90_stiff, 0.5 * max_stiff)
        cond_stiff_cap = min(max(5.0e7 * min_stiff, 5.0e3 * max_stiff), 1.0e11)
        target_stiff = min(max(1.0e4 * ref_stiff, 1.0e6), cond_stiff_cap)
        max_zi_w = min(max(1.5e7, 200.0 * max_w), 2.5e8)
        min_zi_w = min(max(1.0e5, 10.0 * med_w), max_zi_w)
        zi_floor = np.where(y_row_sq > 1.0e4, 1.0e5, min_zi_w)
        zi_node_w = np.clip(target_stiff / y_row_sq, zi_floor, max_zi_w)
        ext_node_w = float(np.clip(max(10.0, 2.0 * med_w), 10.0, 500.0))
        node_w = np.where(zi_bus_mask, zi_node_w, ext_node_w)

        node_plan_pos = np.asarray(getattr(self, "_ac_node_plan_pos", ()), dtype=np.int64)
        solver_to_plan_pos = np.empty(node_count, dtype=np.int64)
        solver_to_plan_pos.fill(-1)
        valid_plan = (node_plan_pos >= 0) & (node_plan_pos < node_count)
        if np.any(valid_plan):
            solver_to_plan_pos[node_plan_pos[valid_plan].astype(np.intp, copy=False)] = np.nonzero(valid_plan)[0]

        # 若外部 .meas 已包含有效 ACPowerBalance 行，原地对齐紧权重并避免重复追加同母线同类型平衡行
        need_p = np.ones(node_count, dtype=bool)
        need_q = np.ones(node_count, dtype=bool)
        if base_count > 0:
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            existing_bal = np.flatnonzero((bdt == balance_code) & np.asarray(base_table.valid, dtype=bool))
            if existing_bal.size > 0:
                bmt = np.asarray(
                    getattr(base_table, "meas_type_code", np.zeros(base_count, dtype=np.int16)),
                    dtype=np.int16,
                )
                bdp = getattr(base_table, "device_pos", None)
                if bdp is not None and np.asarray(bdp).size == base_count:
                    bdp_arr = np.asarray(bdp, dtype=np.int64)
                    for r_b in existing_bal.tolist():
                        dp_i = int(bdp_arr[r_b])
                        if 0 <= dp_i < node_plan_pos.size:
                            s_pos = int(node_plan_pos[dp_i])
                            if 0 <= s_pos < node_count:
                                mt_i = int(bmt[r_b])
                                low_z_bus = bool(zi_bus_mask[s_pos]) and float(y_row_sq[s_pos]) > 1.0e4
                                aligned_w = float(node_w[s_pos]) if low_z_bus else max(float(base_table.weight[r_b]), float(node_w[s_pos]))
                                if mt_i == MEAS_TYPE_P_BALANCE:
                                    base_table.weight[r_b] = aligned_w
                                    need_p[s_pos] = False
                                elif mt_i == MEAS_TYPE_Q_BALANCE:
                                    base_table.weight[r_b] = aligned_w
                                    need_q[s_pos] = False

        full_row_count = 2 * node_count
        keep_mask = np.empty(full_row_count, dtype=bool)
        keep_mask[0::2] = need_p
        keep_mask[1::2] = need_q
        if not np.any(keep_mask):
            self.measurements = self._measurement_sequence_from_table(
                base_table,
                normalized=getattr(self.measurements, "normalized", False),
            )
            self.measurement_table = base_table
            return

        meas_type_code_full = np.empty(full_row_count, dtype=np.int16)
        meas_type_code_full[0::2] = MEAS_TYPE_P_BALANCE
        meas_type_code_full[1::2] = MEAS_TYPE_Q_BALANCE
        device_pos_full = np.repeat(solver_to_plan_pos, 2)
        weight_full = np.repeat(node_w, 2)

        meas_type_code = meas_type_code_full[keep_mask]
        device_pos = device_pos_full[keep_mask]
        row_weights = weight_full[keep_mask]
        row_count = int(meas_type_code.size)

        names = np.asarray([], dtype=object)
        meas_type = np.asarray([], dtype=object)
        device_type = np.asarray([], dtype=object)
        device_name = np.asarray([], dtype=object)
        balance_table = MeasurementTable(
            idx=np.arange(next_idx, next_idx + row_count, dtype=np.int64),
            name=names,
            device_type=device_type,
            device_name=device_name,
            meas_type=meas_type,
            weight=row_weights,
            valid=np.ones(row_count, dtype=bool),
            value=np.zeros(row_count, dtype=np.float64),
            device_type_code=np.full(row_count, balance_code, dtype=np.int16),
            angle_mask=np.zeros(row_count, dtype=bool),
            status_code=np.full(row_count, MEAS_STATUS_NORMAL, dtype=np.int16),
            rows_by_device_type_code={balance_code: np.arange(row_count, dtype=np.int64)},
            device_name_id=np.full(row_count, -1, dtype=np.int64),
            meas_type_code=meas_type_code,
            device_pos=device_pos,
        )
        combined_table = concat_measurement_tables(base_table, balance_table)
        rows_by_code = {
            int(code): np.asarray(rows, dtype=np.int64).copy()
            for code, rows in rows_by_device_type_code(base_table).items()
        }
        balance_rows = np.arange(base_count, base_count + row_count, dtype=np.int64)
        if balance_code in rows_by_code:
            rows_by_code[balance_code] = np.concatenate((rows_by_code[balance_code], balance_rows))
        else:
            rows_by_code[balance_code] = balance_rows
        combined_table.rows_by_device_type_code = rows_by_code
        combined_device_pos = getattr(combined_table, "device_pos", None)
        if combined_device_pos is None or np.asarray(combined_device_pos).size != int(combined_table.idx.size):
            combined_device_pos = np.empty(int(combined_table.idx.size), dtype=np.int64)
            combined_device_pos.fill(-1)
            base_device_pos = getattr(base_table, "device_pos", None)
            if base_device_pos is not None and np.asarray(base_device_pos).size == base_count:
                combined_device_pos[:base_count] = np.asarray(base_device_pos, dtype=np.int64)
            combined_device_pos[base_count:base_count + row_count] = device_pos
            combined_table.device_pos = combined_device_pos
        self.measurements = self._measurement_sequence_from_table(
            combined_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self.measurement_table = combined_table
        self._max_measurement_idx = next_idx + row_count - 1

    def _node_voltage_measurements(self) -> Dict[int, float]:
        """Return valid real ACNode voltage measurements keyed by node index."""
        cached = getattr(self, "_node_voltage_measurement_cache", None)
        if cached is not None:
            return cached
        self._refresh_measurement_summary_cache()
        return getattr(self, "_node_voltage_measurement_cache", {})

    def _node_incident_degrees(self) -> Dict[int, int]:
        """Count live incident AC terminal devices at each solver node."""
        ppc = self._ac_ppc_dict()
        topology = ppc.get("_topology_arrays")
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "node incident degree build")
        bus_solver_pos = self._topology_bus_solver_pos(topology)
        node_ids = np.asarray(getattr(self, "_ac_node_ids", np.asarray([], dtype=np.int64)), dtype=np.int64)
        degree_array = np.zeros(node_ids.size, dtype=np.int32)

        def add_terminal_bus_positions(device_topology, terminal_attr: str) -> None:
            if device_topology is None or not hasattr(device_topology, terminal_attr):
                return
            alive = np.asarray(device_topology.alive_mask, dtype=bool)
            bus_pos = np.asarray(getattr(device_topology, terminal_attr), dtype=np.int32)
            valid = alive & (bus_pos >= 0) & (bus_pos < bus_solver_pos.size)
            if not np.any(valid):
                return
            solver_pos = bus_solver_pos[bus_pos[valid].astype(np.intp, copy=False)]
            solver_pos = solver_pos[(solver_pos >= 0) & (solver_pos < degree_array.size)]
            if solver_pos.size:
                np.add.at(degree_array, solver_pos.astype(np.intp, copy=False), 1)

        for device_key in ("branch", "transformer", "zero_branch", "switch", "break"):
            device_topology = topology.devices.get(device_key)
            add_terminal_bus_positions(device_topology, "i_bus_pos")
            add_terminal_bus_positions(device_topology, "j_bus_pos")
        three_topology = topology.devices.get("three_winding_transformer")
        add_terminal_bus_positions(three_topology, "i_bus_pos")
        add_terminal_bus_positions(three_topology, "j_bus_pos")
        add_terminal_bus_positions(three_topology, "k_bus_pos")
        self.node_degree_array = degree_array
        return {int(node_ids[pos]): int(degree_array[pos]) for pos in range(int(node_ids.size))}

    def _select_reference_positions(self) -> np.ndarray:
        """Choose one reference solver position per live AC island using vectorized O(N log N) grouping."""
        node_ids = np.asarray(getattr(self, "_ac_node_ids", np.asarray([], dtype=np.int64)), dtype=np.int64)
        node_island_pos = np.asarray(getattr(self, "_ac_node_island_pos", np.asarray([], dtype=np.int32)), dtype=np.int32)
        island_alive = np.asarray(getattr(self, "_ac_island_alive_mask", np.asarray([], dtype=bool)), dtype=bool)
        island_ref_pos = np.asarray(getattr(self, "_ac_island_reference_solver_pos", np.asarray([], dtype=np.int32)), dtype=np.int32)
        n_nodes = int(node_ids.size)
        n_islands = int(island_alive.size)
        if n_nodes == 0 or n_islands == 0:
            return np.asarray([], dtype=np.int32)
        cached_measured_by_pos = getattr(self, "_node_voltage_measurement_pos_mask_cache", None)
        if isinstance(cached_measured_by_pos, np.ndarray) and int(cached_measured_by_pos.size) == n_nodes:
            measured_by_pos = np.asarray(cached_measured_by_pos, dtype=bool)
        else:
            voltage_measurements = getattr(self, "node_voltage_measurements", {})
            measured_by_pos = np.zeros(n_nodes, dtype=bool)
            if voltage_measurements:
                measured_ids = np.fromiter((int(key) for key in voltage_measurements.keys()), dtype=np.int64)
                if measured_ids.size:
                    measured_by_pos = np.isin(node_ids, measured_ids, assume_unique=False)
        degree_array = np.asarray(getattr(self, "node_degree_array", np.asarray([], dtype=np.int32)), dtype=np.int32)
        if degree_array.size != n_nodes:
            degree_array = np.asarray(
                [self.node_degrees.get(int(node_id), 0) for node_id in node_ids],
                dtype=np.int32,
            )

        # 一次性筛选所有属于有效活动岛的节点，消除按岛循环全表扫描的 O(N_island * N_node) 开销
        in_range = (node_island_pos >= 0) & (node_island_pos < n_islands)
        if not np.any(in_range):
            return np.asarray([], dtype=np.int32)
        valid_pos = np.flatnonzero(in_range)
        valid_isl = node_island_pos[valid_pos]
        alive_node_mask = island_alive[valid_isl]
        if not np.any(alive_node_mask):
            return np.asarray([], dtype=np.int32)
        valid_pos = valid_pos[alive_node_mask]
        valid_isl = valid_isl[alive_node_mask]

        # 统计有节点的活动岛，并为无测点回退准备每岛最小 node_id 节点
        order_all = np.lexsort((node_ids[valid_pos], valid_isl))
        s_isl_all = valid_isl[order_all]
        s_pos_all = valid_pos[order_all]
        first_all = np.empty(s_isl_all.size, dtype=bool)
        first_all[0] = True
        first_all[1:] = s_isl_all[1:] != s_isl_all[:-1]
        active_islands = s_isl_all[first_all]
        min_id_pos = s_pos_all[first_all]

        # 为每个有实测电压节点的岛一次性选出（度数最大 -> 节点 ID 最小）参考节点
        best_measured = np.full(n_islands, -1, dtype=np.int32)
        m_mask = measured_by_pos[valid_pos]
        if np.any(m_mask):
            m_pos = valid_pos[m_mask]
            m_isl = valid_isl[m_mask]
            order_m = np.lexsort((node_ids[m_pos], -degree_array[m_pos], m_isl))
            s_isl_m = m_isl[order_m]
            s_pos_m = m_pos[order_m]
            first_m = np.empty(s_isl_m.size, dtype=bool)
            first_m[0] = True
            first_m[1:] = s_isl_m[1:] != s_isl_m[:-1]
            best_measured[s_isl_m[first_m]] = s_pos_m[first_m].astype(np.int32, copy=False)

        # 按 island_pos 升序合并优先级：实测最优 -> 拓扑预设参考 -> 最小 node_id
        chosen = best_measured[active_islands]
        need_fallback = chosen < 0
        if np.any(need_fallback):
            fb_islands = active_islands[need_fallback]
            fb_ref = np.where(
                fb_islands < island_ref_pos.size,
                island_ref_pos[np.minimum(fb_islands, max(0, island_ref_pos.size - 1))],
                -1,
            ) if island_ref_pos.size else np.full(fb_islands.size, -1, dtype=np.int32)
            has_topo_ref = (fb_ref >= 0) & (fb_ref < n_nodes)
            chosen[need_fallback] = np.where(
                has_topo_ref,
                fb_ref,
                min_id_pos[need_fallback].astype(np.int32, copy=False),
            )
        return chosen.astype(np.int32, copy=False)

    def _reference_angle_offsets(self) -> Dict[int, float]:
        """Map each node position to the original island reference angle in O(N)."""
        reference_pos = np.asarray(getattr(self, "reference_pos", np.asarray([], dtype=np.int32)), dtype=np.int32)
        node_island_pos = np.asarray(getattr(self, "_ac_node_island_pos", np.asarray([], dtype=np.int32)), dtype=np.int32)
        file_theta = np.asarray(getattr(self, "file_theta", np.asarray([], dtype=np.float64)), dtype=np.float64)
        n_nodes = int(node_island_pos.size)
        if reference_pos.size == 0 or n_nodes == 0:
            return {}
        max_isl = int(node_island_pos.max())
        if max_isl < 0:
            return {}
        island_has_ref = np.zeros(max_isl + 1, dtype=bool)
        island_offset = np.zeros(max_isl + 1, dtype=np.float64)
        for ref_pos_int in reference_pos.tolist():
            if 0 <= ref_pos_int < n_nodes:
                isl = int(node_island_pos[ref_pos_int])
                if 0 <= isl <= max_isl:
                    island_has_ref[isl] = True
                    island_offset[isl] = float(file_theta[ref_pos_int]) if ref_pos_int < file_theta.size else 0.0
        in_range = node_island_pos >= 0
        valid_pos = np.flatnonzero(in_range)
        if valid_pos.size == 0:
            return {}
        isl_vals = node_island_pos[valid_pos]
        hit = island_has_ref[isl_vals]
        if not np.any(hit):
            return {}
        hit_pos = valid_pos[hit]
        hit_off = island_offset[isl_vals[hit]]
        return dict(zip(hit_pos.tolist(), hit_off.tolist()))

    def _select_safe_small_impedance_ppc_masks(
        self,
        ppc: Dict[str, Any],
        topology: Any,
        bus_solver_pos: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """与潮流引擎 ACPowerFlowCalc 严格对齐的小阻抗安全归零筛选。

        凡会短接两个独立定压受控母线（PV/Slack 发电机、定压并联 SHUNT_V、外部控压端、
        ACAC 定压端 PV/PH）的非零小阻抗支路/变压器，均保留其真实有限阻抗与线损模型，
        仅将安全小阻抗边（及精确零阻边）纳入零阻抗开关等电位与显式电流体系。
        """
        thr = float(getattr(self, "zero_impedance_threshold", 0.0))
        ext_ang_sig = tuple(
            sorted(int(v) for v in np.asarray(ppc.get("_external_angle_reference_node_ids", ()), dtype=np.int64).tolist())
        )
        ext_v_sig = tuple(
            sorted(int(v) for v in np.asarray(ppc.get("_external_voltage_control_node_ids", ()), dtype=np.int64).tolist())
        )
        cache_key = (id(ppc), id(topology), thr, int(bus_solver_pos.size), ext_ang_sig, ext_v_sig)
        cached = getattr(self, "_ac_safe_small_z_cache", None)
        if isinstance(cached, tuple) and len(cached) == 3 and cached[0] == cache_key:
            return cached[1], cached[2]

        branch = np.asarray(ppc.get("branch", np.zeros((0, len(BRANCH_COLS)))), dtype=np.float64)
        transformer = np.asarray(ppc.get("transformer", np.zeros((0, len(TRANSFORMER_COLS)))), dtype=np.float64)
        safe_br = np.zeros(branch.shape[0], dtype=bool)
        safe_tr = np.zeros(transformer.shape[0], dtype=bool)
        n_nodes = int(getattr(self, "n_nodes", 0))
        if n_nodes <= 0 and bus_solver_pos.size > 0:
            n_nodes = int(np.max(bus_solver_pos)) + 1

        def _cand_from_device(device_key: str, table: np.ndarray, is_tr: bool):
            dev_topo = topology.devices.get(device_key) if topology is not None else None
            if dev_topo is None or table.shape[0] == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
            if is_tr:
                sm = ac_small_impedance_transformer_mask(
                    table[:, TRANSFORMER_COLS["r"]],
                    table[:, TRANSFORMER_COLS["x"]],
                    table[:, TRANSFORMER_COLS["tap"]],
                    table[:, TRANSFORMER_COLS["shift"]],
                    thr,
                )
                r_col, x_col = TRANSFORMER_COLS["r"], TRANSFORMER_COLS["x"]
            else:
                sm = ac_small_impedance_branch_mask(
                    table[:, BRANCH_COLS["r"]],
                    table[:, BRANCH_COLS["x"]],
                    thr,
                )
                r_col, x_col = BRANCH_COLS["r"], BRANCH_COLS["x"]
            if not np.any(sm):
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
            i_bus = np.asarray(dev_topo.i_bus_pos, dtype=np.int32)
            j_bus = np.asarray(dev_topo.j_bus_pos, dtype=np.int32)
            alive = np.asarray(dev_topo.alive_mask, dtype=bool)
            valid = alive & sm & (i_bus >= 0) & (j_bus >= 0) & (i_bus < bus_solver_pos.size) & (j_bus < bus_solver_pos.size)
            if not np.any(valid):
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
            rows = np.flatnonzero(valid).astype(np.int64, copy=False)
            i_pos = bus_solver_pos[i_bus[rows].astype(np.intp, copy=False)].astype(np.int32, copy=False)
            j_pos = bus_solver_pos[j_bus[rows].astype(np.intp, copy=False)].astype(np.int32, copy=False)
            vp = (i_pos >= 0) & (j_pos >= 0) & (i_pos != j_pos)
            if not np.any(vp):
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)
            rows = rows[vp]
            i_pos = i_pos[vp]
            j_pos = j_pos[vp]
            fz = (np.abs(table[rows, r_col]) <= 1e-12) & (np.abs(table[rows, x_col]) <= 1e-12)
            return rows, i_pos, j_pos, fz

        br_rows, br_a, br_b, br_fz = _cand_from_device("branch", branch, False)
        tr_rows, tr_a, tr_b, tr_fz = _cand_from_device("transformer", transformer, True)
        if (br_rows.size or tr_rows.size) and n_nodes > 0:
            controlled = np.zeros(n_nodes, dtype=bool)
            # 1) 在运 PV/Slack 发电机母线
            gen_tbl = np.asarray(ppc.get("gen", ()), dtype=np.float64)
            gen_topo = topology.devices.get("gen") if topology is not None else None
            if gen_tbl.size and gen_topo is not None:
                g_alive = np.asarray(gen_topo.alive_mask, dtype=bool)
                g_ctrl = gen_tbl[:, GEN_COLS["control_type"]].astype(np.int8, copy=False)
                g_bus = np.asarray(gen_topo.bus_pos, dtype=np.int32)
                gm = g_alive & ((g_ctrl == CTRL_PV) | (g_ctrl == CTRL_SLACK)) & (g_bus >= 0) & (g_bus < bus_solver_pos.size)
                if np.any(gm):
                    gp = bus_solver_pos[g_bus[gm].astype(np.intp, copy=False)]
                    gp = gp[(gp >= 0) & (gp < n_nodes)]
                    if gp.size:
                        controlled[gp] = True
            # 2) 在运定压并联 SHUNT_V 母线
            sh_tbl = np.asarray(ppc.get("shunt", ()), dtype=np.float64)
            sh_topo = topology.devices.get("shunt") if topology is not None else None
            if sh_tbl.size and sh_topo is not None:
                s_alive = np.asarray(sh_topo.alive_mask, dtype=bool)
                s_ctrl = sh_tbl[:, SHUNT_COLS["control_type"]].astype(np.int8, copy=False)
                s_bus = np.asarray(sh_topo.bus_pos, dtype=np.int32)
                sm_v = s_alive & (s_ctrl == SHUNT_V) & (s_bus >= 0) & (s_bus < bus_solver_pos.size)
                if np.any(sm_v):
                    sp = bus_solver_pos[s_bus[sm_v].astype(np.intp, copy=False)]
                    sp = sp[(sp >= 0) & (sp < n_nodes)]
                    if sp.size:
                        controlled[sp] = True
            # 3) 在运 ACAC 控压端 (PV/PH)
            acac_tbl = np.asarray(ppc.get("acac", ()), dtype=np.float64)
            acac_topo = topology.devices.get("acac") if topology is not None else None
            if acac_tbl.size and acac_topo is not None:
                a_alive = np.asarray(acac_topo.alive_mask, dtype=bool)
                v_codes = (ACAC_SIDE_CONTROL_CODE["PV"], ACAC_SIDE_CONTROL_CODE["PH"])
                for bus_arr, ctrl_col in (
                    (np.asarray(acac_topo.i_bus_pos, dtype=np.int32), "i_control_type"),
                    (np.asarray(acac_topo.j_bus_pos, dtype=np.int32), "j_control_type"),
                ):
                    c_arr = acac_tbl[:, ACAC_COLS[ctrl_col]].astype(np.int8, copy=False)
                    am = a_alive & np.isin(c_arr, v_codes) & (bus_arr >= 0) & (bus_arr < bus_solver_pos.size)
                    if np.any(am):
                        ap = bus_solver_pos[bus_arr[am].astype(np.intp, copy=False)]
                        ap = ap[(ap >= 0) & (ap < n_nodes)]
                        if ap.size:
                            controlled[ap] = True
            # 4) 外部定压/相角参考母线（如 DCAC 逆变构网/定压端），必须经 node_to_bus_pos 映射至闭合刀闸归并母线
            node_ids_arr = np.asarray(getattr(topology, "node_ids", ()), dtype=np.int64)
            node_to_bus_arr = np.asarray(getattr(topology, "node_to_bus_pos", ()), dtype=np.int64)
            if node_ids_arr.size > 0 and node_ids_arr.size == node_to_bus_arr.size:
                order_nid = np.argsort(node_ids_arr, kind="stable")
                sorted_nid = node_ids_arr[order_nid]
                for ext_k in ("_external_angle_reference_node_ids", "_external_voltage_control_node_ids"):
                    ext_ids = np.asarray(ppc.get(ext_k, ()), dtype=np.int64)
                    if not ext_ids.size:
                        continue
                    pos_s = np.searchsorted(sorted_nid, ext_ids)
                    ok_s = (pos_s >= 0) & (pos_s < sorted_nid.size)
                    ok_s[ok_s] &= sorted_nid[pos_s[ok_s]] == ext_ids[ok_s]
                    if np.any(ok_s):
                        b_rows = order_nid[pos_s[ok_s]]
                        bus_pos_ext = node_to_bus_arr[b_rows]
                        bus_pos_ext = bus_pos_ext[(bus_pos_ext >= 0) & (bus_pos_ext < bus_solver_pos.size)]
                        if bus_pos_ext.size:
                            ep = bus_solver_pos[bus_pos_ext]
                            ep = ep[(ep >= 0) & (ep < n_nodes)]
                            if ep.size:
                                controlled[ep] = True
            # 5) 显式零阻抗边（zero_branch / switch / break）
            ex_l, ex_r = [], []
            for ex_key in ("zero_branch", "switch", "break"):
                ex_topo = topology.devices.get(ex_key) if topology is not None else None
                if ex_topo is None:
                    continue
                ei = np.asarray(ex_topo.i_bus_pos, dtype=np.int32)
                ej = np.asarray(ex_topo.j_bus_pos, dtype=np.int32)
                ea = np.asarray(ex_topo.alive_mask, dtype=bool)
                ev = ea & (ei >= 0) & (ej >= 0) & (ei < bus_solver_pos.size) & (ej < bus_solver_pos.size)
                if np.any(ev):
                    ip = bus_solver_pos[ei[ev].astype(np.intp, copy=False)]
                    jp = bus_solver_pos[ej[ev].astype(np.intp, copy=False)]
                    vp = (ip >= 0) & (jp >= 0) & (ip != jp)
                    if np.any(vp):
                        ex_l.append(ip[vp].astype(np.int32, copy=False))
                        ex_r.append(jp[vp].astype(np.int32, copy=False))
            ex_a = np.concatenate(ex_l) if ex_l else np.empty(0, dtype=np.int32)
            ex_b = np.concatenate(ex_r) if ex_r else np.empty(0, dtype=np.int32)
            cand_a = np.concatenate((br_a, tr_a)).astype(np.int32, copy=False)
            cand_b = np.concatenate((br_b, tr_b)).astype(np.int32, copy=False)
            force_all = np.concatenate((br_fz, tr_fz))
            accepted = select_safe_zero_impedance_edges(
                n_nodes,
                controlled,
                ex_a,
                ex_b,
                cand_a,
                cand_b,
                force_zero_mask=force_all,
            )
            n_br_c = int(br_rows.size)
            if n_br_c:
                safe_br[br_rows[accepted[:n_br_c]]] = True
            if tr_rows.size:
                safe_tr[tr_rows[accepted[n_br_c:]]] = True

        self._ac_safe_small_z_cache = (cache_key, safe_br, safe_tr)
        return safe_br, safe_tr

    def _zero_tie_solver_edges_from_ppc(self) -> Tuple[np.ndarray, np.ndarray]:
        ppc = self._ac_ppc_dict()
        topology = ppc.get("_topology_arrays")
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "zero-tie state layout")
        bus_solver_pos = self._topology_bus_solver_pos(topology)
        left_chunks = []
        right_chunks = []
        for device_key in ("zero_branch", "switch", "break"):
            device_topology = topology.devices.get(device_key)
            if device_topology is None:
                continue
            i_bus = np.asarray(device_topology.i_bus_pos, dtype=np.int32)
            j_bus = np.asarray(device_topology.j_bus_pos, dtype=np.int32)
            alive = np.asarray(device_topology.alive_mask, dtype=bool)
            valid = (
                alive
                & (i_bus >= 0)
                & (j_bus >= 0)
                & (i_bus < bus_solver_pos.size)
                & (j_bus < bus_solver_pos.size)
            )
            if not np.any(valid):
                continue
            i_pos = bus_solver_pos[i_bus[valid].astype(np.intp, copy=False)]
            j_pos = bus_solver_pos[j_bus[valid].astype(np.intp, copy=False)]
            valid_pos = (i_pos >= 0) & (j_pos >= 0)
            if np.any(valid_pos):
                left_chunks.append(i_pos[valid_pos].astype(np.int32, copy=False))
                right_chunks.append(j_pos[valid_pos].astype(np.int32, copy=False))
        # 仅将通过定压母线防短接安全筛选的小阻抗交流线路与单位变比零移相变压器纳入零阻抗等电位连通边
        safe_br_mask, safe_tr_mask = self._select_safe_small_impedance_ppc_masks(ppc, topology, bus_solver_pos)
        for device_key, small_mask in (("branch", safe_br_mask), ("transformer", safe_tr_mask)):
            device_topology = topology.devices.get(device_key)
            if device_topology is None or small_mask.size == 0 or not np.any(small_mask):
                continue
            i_bus = np.asarray(device_topology.i_bus_pos, dtype=np.int32)
            j_bus = np.asarray(device_topology.j_bus_pos, dtype=np.int32)
            alive = np.asarray(device_topology.alive_mask, dtype=bool)
            valid = (
                alive
                & small_mask
                & (i_bus >= 0)
                & (j_bus >= 0)
                & (i_bus < bus_solver_pos.size)
                & (j_bus < bus_solver_pos.size)
            )
            if not np.any(valid):
                continue
            i_pos = bus_solver_pos[i_bus[valid].astype(np.intp, copy=False)]
            j_pos = bus_solver_pos[j_bus[valid].astype(np.intp, copy=False)]
            valid_pos = (i_pos >= 0) & (j_pos >= 0) & (i_pos != j_pos)
            if np.any(valid_pos):
                left_chunks.append(i_pos[valid_pos].astype(np.int32, copy=False))
                right_chunks.append(j_pos[valid_pos].astype(np.int32, copy=False))
        if not left_chunks:
            empty = np.asarray([], dtype=np.int32)
            return empty, empty
        return np.concatenate(left_chunks), np.concatenate(right_chunks)

    def _select_ac_fixed_voltage_components(
        self,
        component_by_pos: np.ndarray,
        n_components: int,
    ) -> Dict[int, float]:
        """针对每个活动 AC 拓扑岛，选出合理有效电压量测数最多的拓扑母线并求稳健均值。"""
        sample_pos, sample_val, sample_weights = self._voltage_reference_samples(component_by_pos)
        if not sample_pos.size:
            return {}
        return select_island_fixed_voltage_reference_buses(
            sample_pos,
            sample_val,
            component_by_pos,
            n_components,
            np.asarray(getattr(self, "_ac_node_island_pos", np.empty(0, dtype=np.int32)), dtype=np.int64),
            sample_weights=sample_weights,
            island_alive_mask=np.asarray(getattr(self, "_ac_island_alive_mask", np.empty(0, dtype=bool)), dtype=bool),
            node_degree=np.asarray(getattr(self, "node_degree_array", np.empty(0, dtype=np.int32)), dtype=np.int64),
            node_ids=np.asarray(getattr(self, "_ac_node_ids", np.empty(0, dtype=np.int64)), dtype=np.int64),
            voltage_min=float(self._effective_voltage_min()),
            voltage_max=float(getattr(self, "voltage_max", 1.9)),
        )

    def _unify_ac_angle_and_voltage_reference_components(
        self,
        component_by_pos: np.ndarray,
        component_first_pos: np.ndarray,
        n_components: int,
        fixed_v_by_comp: Dict[int, float],
    ) -> np.ndarray:
        """统一各活动交流岛的电压参考母线与相角参考母线，保证所有电压参考节点的相角估计值恒为 0。"""
        n = int(component_by_pos.size)
        angle_ref_component = np.zeros(n_components, dtype=bool)
        if n <= 0 or n_components <= 0:
            return angle_ref_component

        node_island_pos = np.asarray(getattr(self, "_ac_node_island_pos", np.empty(0, dtype=np.int32)), dtype=np.int32)
        island_alive = np.asarray(getattr(self, "_ac_island_alive_mask", np.empty(0, dtype=bool)), dtype=bool)
        orig_ref_set = {
            int(p)
            for p in getattr(self, "ref_idx", ())
            if 0 <= int(p) < n
        }

        if node_island_pos.size == n and island_alive.size > 0:
            comp_isl = node_island_pos[component_first_pos.astype(np.intp, copy=False)]
            comp_alive = (comp_isl >= 0) & (comp_isl < island_alive.size)
            if np.any(comp_alive):
                alive_idx = np.flatnonzero(comp_alive)
                comp_alive[alive_idx] = island_alive[comp_isl[alive_idx].astype(np.intp, copy=False)]

            chosen_comp_by_isl: Dict[int, int] = {}
            # 1) 优先将每个活动岛选定的定电压参考拓扑母线同时设为相角参考母线（相角恒为 0）
            for c_id in sorted(fixed_v_by_comp.keys()):
                c_int = int(c_id)
                if 0 <= c_int < n_components and bool(comp_alive[c_int]):
                    isl = int(comp_isl[c_int])
                    if isl not in chosen_comp_by_isl:
                        chosen_comp_by_isl[isl] = c_int
            # 2) 对无任何有效电压量测的退化活动岛，回退至原预设参考节点所属拓扑母线
            for rp in sorted(orig_ref_set):
                c_rp = int(component_by_pos[rp])
                if 0 <= c_rp < n_components and bool(comp_alive[c_rp]):
                    isl = int(comp_isl[c_rp])
                    if isl not in chosen_comp_by_isl:
                        chosen_comp_by_isl[isl] = c_rp
            # 3) 兜底确保每一个含活动节点的活动岛均有唯一相角参考母线
            for c_int in np.flatnonzero(comp_alive).tolist():
                isl = int(comp_isl[int(c_int)])
                if isl not in chosen_comp_by_isl:
                    chosen_comp_by_isl[isl] = int(c_int)

            # 若存在孤立未归岛但被选入 fixed_v_by_comp 的连通分量，同样置为相角参考以严格满足电压参考母线相角恒为 0
            for c_id in fixed_v_by_comp.keys():
                c_int = int(c_id)
                if 0 <= c_int < n_components:
                    angle_ref_component[c_int] = True

            unified_ref_positions: List[int] = []
            orig_by_comp: Dict[int, int] = {}
            for rp in sorted(orig_ref_set):
                c_rp = int(component_by_pos[rp])
                if c_rp not in orig_by_comp:
                    orig_by_comp[c_rp] = rp
            for isl in sorted(chosen_comp_by_isl.keys()):
                c_sel = int(chosen_comp_by_isl[isl])
                angle_ref_component[c_sel] = True
                rep_pos = orig_by_comp.get(c_sel, int(component_first_pos[c_sel]))
                unified_ref_positions.append(int(rep_pos))
        else:
            if fixed_v_by_comp:
                chosen_comps = [int(c_id) for c_id in sorted(fixed_v_by_comp.keys()) if 0 <= int(c_id) < n_components]
            elif orig_ref_set:
                chosen_comps = sorted({int(component_by_pos[rp]) for rp in orig_ref_set})
            else:
                chosen_comps = [0]
            unified_ref_positions = []
            for c_sel in chosen_comps:
                angle_ref_component[c_sel] = True
                unified_ref_positions.append(int(component_first_pos[c_sel]))

        self.reference_pos = np.asarray(unified_ref_positions, dtype=np.int32)
        self.references = self.reference_pos
        self.ref_idx = {int(p) for p in unified_ref_positions}
        self.reference_angle_by_pos = self._reference_angle_offsets()
        return angle_ref_component

    def _build_zero_tie_state_layout(self) -> None:
        """Compress AC voltage/angle states across ideal switches and zero branches."""
        if bool(getattr(self, "_array_only_runtime", False)):
            self._build_zero_tie_state_layout_array_only()
            return
        n = int(getattr(self, "n_nodes", 0))
        parent = np.arange(n, dtype=np.int32)

        def find(pos: int) -> int:
            while int(parent[pos]) != pos:
                parent[pos] = parent[int(parent[pos])]
                pos = int(parent[pos])
            return int(pos)

        def union(left: int, right: int) -> None:
            root_l = find(left)
            root_r = find(right)
            if root_l != root_r:
                parent[root_r] = root_l

        ppc_edges = self._zero_tie_solver_edges_from_ppc()
        for i, j in zip(ppc_edges[0], ppc_edges[1]):
            union(int(i), int(j))

        groups: Dict[int, List[int]] = {}
        for pos in range(n):
            groups.setdefault(find(pos), []).append(pos)
        components = list(groups.values())
        components.sort(key=lambda group: group[0])
        self.zero_tie_components = components
        zero_tie_component_by_pos = np.empty(n, dtype=np.int32)
        for component_idx, component in enumerate(components):
            for pos in component:
                zero_tie_component_by_pos[pos] = component_idx
        self.zero_tie_component_by_pos = zero_tie_component_by_pos

        self.angle_col = np.full(n, -1, dtype=np.int32)
        self.voltage_col = np.full(n, -1, dtype=np.int32)
        self.angle_state_pos: List[int] = []
        self.angle_state_nodes: List[Sequence[int]] = []
        self.voltage_state_pos: List[int] = []
        self.voltage_state_nodes: List[Sequence[int]] = []
        self.ref_angles: Dict[int, float] = {}
        self.ref_voltages: Dict[int, float] = {}
        angle_unpack_nodes = []
        angle_unpack_cols = []
        voltage_unpack_nodes = []
        voltage_unpack_cols = []

        fixed_v_by_comp = self._select_ac_fixed_voltage_components(zero_tie_component_by_pos, len(components))
        self._has_zero_impedance_ties = any(len(comp) > 1 for comp in components)
        comp_first_pos = np.asarray([int(comp[0]) for comp in components], dtype=np.int32)
        angle_ref_component = self._unify_ac_angle_and_voltage_reference_components(
            zero_tie_component_by_pos,
            comp_first_pos,
            len(components),
            fixed_v_by_comp,
        )
        for component_idx, component in enumerate(components):
            if bool(angle_ref_component[component_idx]):
                for pos in component:
                    self.ref_angles[pos] = 0.0
            else:
                col = len(self.angle_state_pos)
                rep_pos = component[0]
                self.angle_state_pos.append(rep_pos)
                self.angle_state_nodes.append(component)
                angle_unpack_nodes.extend(component)
                angle_unpack_cols.extend([col] * len(component))
                for pos in component:
                    self.angle_col[pos] = col

            if component_idx in fixed_v_by_comp:
                ref_voltage = max(float(fixed_v_by_comp[component_idx]), self.voltage_floor)
                for pos in component:
                    self.ref_voltages[pos] = ref_voltage
            else:
                v_col = len(self.voltage_state_pos)
                rep_pos = component[0]
                self.voltage_state_pos.append(rep_pos)
                self.voltage_state_nodes.append(component)
                voltage_unpack_nodes.extend(component)
                voltage_unpack_cols.extend([v_col] * len(component))
                for pos in component:
                    self.voltage_col[pos] = v_col
        if self.ref_voltages:
            self.reference_voltage_by_pos = {
                int(components[c_id][0]): float(val)
                for c_id, val in fixed_v_by_comp.items()
            }
        else:
            self.reference_voltage_by_pos = {}

        self.angle_state_pos = np.asarray(self.angle_state_pos, dtype=np.int32)
        self.voltage_state_pos = np.asarray(self.voltage_state_pos, dtype=np.int32)
        self.n_angle = int(self.angle_state_pos.size)
        self.n_voltage = int(self.voltage_state_pos.size)
        self._angle_ref_nodes = np.fromiter(self.ref_angles.keys(), dtype=np.int32, count=len(self.ref_angles))
        self._angle_ref_values = np.fromiter(self.ref_angles.values(), dtype=np.float64, count=len(self.ref_angles))
        self._voltage_ref_nodes = np.fromiter(self.ref_voltages.keys(), dtype=np.int32, count=len(self.ref_voltages))
        self._voltage_ref_values = np.fromiter(
            self.ref_voltages.values(),
            dtype=np.float64,
            count=len(self.ref_voltages),
        )
        self._angle_unpack_nodes = np.asarray(angle_unpack_nodes, dtype=np.int32)
        self._angle_unpack_cols = np.asarray(angle_unpack_cols, dtype=np.int32)
        self._voltage_unpack_nodes = np.asarray(voltage_unpack_nodes, dtype=np.int32)
        self._voltage_unpack_cols = np.asarray(voltage_unpack_cols, dtype=np.int32)
        voltage_mask = self.voltage_col >= 0
        self.voltage_col[voltage_mask] = self.n_angle + self.voltage_col[voltage_mask]

    def _build_zero_tie_state_layout_array_only(self) -> None:
        """Array-only zero-tie layout without building per-node Python component lists."""
        n = int(getattr(self, "n_nodes", 0))
        left, right = self._zero_tie_solver_edges_from_ppc()
        if n <= 0:
            empty_i32 = np.asarray([], dtype=np.int32)
            empty_i64 = np.asarray([], dtype=np.int64)
            self.zero_tie_components = {}
            self.zero_tie_component_by_pos = empty_i32
            self.zero_tie_component_offsets = empty_i64
            self.zero_tie_component_indices = empty_i32
            self._has_zero_impedance_ties = False
            self.angle_col = empty_i32.copy()
            self.voltage_col = empty_i32.copy()
            self.angle_state_pos = empty_i32.copy()
            self.voltage_state_pos = empty_i32.copy()
            self.angle_state_nodes = []
            self.voltage_state_nodes = []
            self.ref_angles = {}
            self.ref_voltages = {}
            self.n_angle = 0
            self.n_voltage = 0
            self._angle_ref_nodes = empty_i32.copy()
            self._angle_ref_values = np.asarray([], dtype=np.float64)
            self._voltage_ref_nodes = empty_i32.copy()
            self._voltage_ref_values = np.asarray([], dtype=np.float64)
            self._angle_unpack_nodes = empty_i32.copy()
            self._angle_unpack_cols = empty_i32.copy()
            self._voltage_unpack_nodes = empty_i32.copy()
            self._voltage_unpack_cols = empty_i32.copy()
            return

        if left.size and int(left.size) <= max(4096, n // 4):
            parent = np.arange(n, dtype=np.int32)
            rank = np.zeros(n, dtype=np.int8)

            def find_root(pos: int) -> int:
                while int(parent[pos]) != pos:
                    parent[pos] = parent[int(parent[pos])]
                    pos = int(parent[pos])
                return int(pos)

            for left_pos, right_pos in zip(left, right):
                root_l = find_root(int(left_pos))
                root_r = find_root(int(right_pos))
                if root_l == root_r:
                    continue
                rank_l = int(rank[root_l])
                rank_r = int(rank[root_r])
                if rank_l < rank_r:
                    parent[root_l] = root_r
                elif rank_l > rank_r:
                    parent[root_r] = root_l
                else:
                    parent[root_r] = root_l
                    rank[root_l] = rank_l + 1
            for pos in range(n):
                parent[pos] = find_root(pos)
            _roots, labels = np.unique(parent, return_inverse=True)
            labels = np.asarray(labels, dtype=np.int32)
            n_components = int(_roots.size)
        elif left.size:
            graph_rows = np.concatenate((left, right)).astype(np.int32, copy=False)
            graph_cols = np.concatenate((right, left)).astype(np.int32, copy=False)
            graph_data = np.ones(graph_rows.size, dtype=np.int8)
            graph = coo_matrix((graph_data, (graph_rows, graph_cols)), shape=(n, n)).tocsr()
            n_components, labels = sp_connected_components(graph, directed=False, return_labels=True)
            labels = np.asarray(labels, dtype=np.int32)
            n_components = int(n_components)
        else:
            labels = np.arange(n, dtype=np.int32)
            n_components = n

        node_order = np.arange(n, dtype=np.int32)
        first_pos_by_label = np.empty(n_components, dtype=np.int32)
        first_pos_by_label.fill(n)
        np.minimum.at(first_pos_by_label, labels.astype(np.intp, copy=False), node_order)
        label_order = np.argsort(first_pos_by_label, kind="stable").astype(np.int32, copy=False)
        label_to_component = np.empty(n_components, dtype=np.int32)
        label_to_component[label_order.astype(np.intp, copy=False)] = np.arange(n_components, dtype=np.int32)
        component_by_pos = label_to_component[labels.astype(np.intp, copy=False)]
        component_first_pos = first_pos_by_label[label_order.astype(np.intp, copy=False)]
        self.zero_tie_component_by_pos = component_by_pos.astype(np.int32, copy=False)

        component_counts = np.bincount(component_by_pos, minlength=n_components)
        sorted_nodes = np.argsort(component_by_pos, kind="stable").astype(np.int32, copy=False)
        component_offsets = np.empty(n_components + 1, dtype=np.int64)
        component_offsets[0] = 0
        if n_components:
            component_offsets[1:] = np.cumsum(component_counts, dtype=np.int64)
        self.zero_tie_component_offsets = component_offsets
        self.zero_tie_component_indices = sorted_nodes
        multi_components = np.flatnonzero(component_counts > 1).astype(np.int32, copy=False)
        self._has_zero_impedance_ties = bool(multi_components.size > 0)
        if multi_components.size:
            sorted_components = component_by_pos[sorted_nodes.astype(np.intp, copy=False)]
            split_points = np.flatnonzero(sorted_components[1:] != sorted_components[:-1]) + 1
            starts = np.concatenate((np.asarray([0], dtype=np.int64), split_points.astype(np.int64, copy=False)))
            ends = np.concatenate((split_points.astype(np.int64, copy=False), np.asarray([sorted_nodes.size], dtype=np.int64)))
            component_members = {}
            for start, end in zip(starts, ends):
                comp_idx = int(sorted_components[int(start)])
                if component_counts[comp_idx] > 1:
                    component_members[comp_idx] = sorted_nodes[int(start) : int(end)]
            self.zero_tie_components = component_members
        else:
            self.zero_tie_components = {}

        # 针对每个活动 AC 拓扑岛，将合理有效电压量测数最多的拓扑母线设为定电压参考母线（电压值=稳健均值），
        # 并统一将该定电压参考母线设为相角参考母线（相角恒为 0）
        fixed_v_by_comp = self._select_ac_fixed_voltage_components(component_by_pos, n_components)
        angle_ref_component = self._unify_ac_angle_and_voltage_reference_components(
            component_by_pos,
            component_first_pos,
            n_components,
            fixed_v_by_comp,
        )
        angle_component = ~angle_ref_component
        angle_col_by_component = np.empty(n_components, dtype=np.int32)
        angle_col_by_component.fill(-1)
        angle_components = np.flatnonzero(angle_component).astype(np.int32, copy=False)
        if angle_components.size:
            angle_col_by_component[angle_components.astype(np.intp, copy=False)] = np.arange(angle_components.size, dtype=np.int32)
        self.angle_col = angle_col_by_component[component_by_pos.astype(np.intp, copy=False)].astype(np.int32, copy=False)
        self.angle_state_pos = component_first_pos[angle_components.astype(np.intp, copy=False)].astype(np.int32, copy=False)
        self.angle_state_nodes = []
        self.n_angle = int(self.angle_state_pos.size)
        self._angle_ref_nodes = np.flatnonzero(angle_ref_component[component_by_pos.astype(np.intp, copy=False)]).astype(np.int32, copy=False)
        self._angle_ref_values = np.zeros(self._angle_ref_nodes.size, dtype=np.float64)
        self.ref_angles = {int(pos): 0.0 for pos in self._angle_ref_nodes.tolist()}

        voltage_ref_component = np.zeros(n_components, dtype=bool)
        voltage_ref_value_by_component = np.zeros(n_components, dtype=np.float64)
        for comp_id, ref_v in fixed_v_by_comp.items():
            if 0 <= comp_id < n_components:
                voltage_ref_component[comp_id] = True
                voltage_ref_value_by_component[comp_id] = max(float(ref_v), self.voltage_floor)
        voltage_component = ~voltage_ref_component
        voltage_col_by_component = np.empty(n_components, dtype=np.int32)
        voltage_col_by_component.fill(-1)
        voltage_components = np.flatnonzero(voltage_component).astype(np.int32, copy=False)
        if voltage_components.size:
            voltage_col_by_component[voltage_components.astype(np.intp, copy=False)] = np.arange(
                voltage_components.size,
                dtype=np.int32,
            )
        voltage_col = voltage_col_by_component[component_by_pos.astype(np.intp, copy=False)].astype(np.int32, copy=False)
        self.voltage_state_pos = component_first_pos[voltage_components.astype(np.intp, copy=False)].astype(np.int32, copy=False)
        self.voltage_state_nodes = []
        self.n_voltage = int(self.voltage_state_pos.size)
        voltage_ref_mask = voltage_ref_component[component_by_pos.astype(np.intp, copy=False)]
        self._voltage_ref_nodes = np.flatnonzero(voltage_ref_mask).astype(np.int32, copy=False)
        self._voltage_ref_values = voltage_ref_value_by_component[
            component_by_pos[self._voltage_ref_nodes.astype(np.intp, copy=False)].astype(np.intp, copy=False)
        ].astype(np.float64, copy=False)
        self.ref_voltages = {
            int(pos): float(value)
            for pos, value in zip(self._voltage_ref_nodes.tolist(), self._voltage_ref_values.tolist())
        }
        if fixed_v_by_comp:
            self.reference_voltage_by_pos = {
                int(component_first_pos[c_id]): float(val)
                for c_id, val in fixed_v_by_comp.items()
                if 0 <= c_id < component_first_pos.size
            }
        else:
            self.reference_voltage_by_pos = {}

        self._angle_unpack_nodes = np.flatnonzero(self.angle_col >= 0).astype(np.int32, copy=False)
        self._angle_unpack_cols = self.angle_col[self._angle_unpack_nodes.astype(np.intp, copy=False)].astype(
            np.int32,
            copy=False,
        )
        self._voltage_unpack_nodes = np.flatnonzero(voltage_col >= 0).astype(np.int32, copy=False)
        self._voltage_unpack_cols = voltage_col[self._voltage_unpack_nodes.astype(np.intp, copy=False)].astype(
            np.int32,
            copy=False,
        )
        self.voltage_col = voltage_col
        voltage_mask = self.voltage_col >= 0
        self.voltage_col[voltage_mask] = self.n_angle + self.voltage_col[voltage_mask]

    def _build_y_matrix(self) -> np.ndarray:
        """Build the estimator admittance matrix with the same stamps as load flow."""
        n = int(getattr(self, "n_nodes", 0))
        row_chunks = []
        col_chunks = []
        data_chunks = []

        def add_terminal_stamps(i_pos, j_pos, yff, yft, ytf, ytt) -> None:
            i_pos = np.asarray(i_pos, dtype=np.int64)
            if i_pos.size == 0:
                return
            j_pos = np.asarray(j_pos, dtype=np.int64)
            row_chunks.append(np.concatenate((i_pos, i_pos, j_pos, j_pos)).astype(np.int64, copy=False))
            col_chunks.append(np.concatenate((i_pos, j_pos, i_pos, j_pos)).astype(np.int64, copy=False))
            data_chunks.append(
                np.concatenate(
                    (
                        np.asarray(yff, dtype=np.complex128),
                        np.asarray(yft, dtype=np.complex128),
                        np.asarray(ytf, dtype=np.complex128),
                        np.asarray(ytt, dtype=np.complex128),
                    )
                )
            )

        required_plan_attrs = (
            "_ac_branch_plan_i",
            "_ac_branch_plan_j",
            "_ac_branch_plan_yff",
            "_ac_branch_plan_yft",
            "_ac_branch_plan_ytf",
            "_ac_branch_plan_ytt",
            "_ac_transformer_plan_i",
            "_ac_transformer_plan_j",
            "_ac_transformer_plan_yff",
            "_ac_transformer_plan_yft",
            "_ac_transformer_plan_ytf",
            "_ac_transformer_plan_ytt",
            "_ac_three_winding_transformer_plan_i",
            "_ac_three_winding_transformer_plan_j",
            "_ac_three_winding_transformer_plan_k",
            "_ac_three_winding_transformer_plan_y",
        )
        missing_plan_attrs = [name for name in required_plan_attrs if not hasattr(self, name)]
        if missing_plan_attrs:
            self._warn_required_runtime_missing(", ".join(missing_plan_attrs), "Y matrix build")
        add_terminal_stamps(
            self._ac_branch_plan_i,
            self._ac_branch_plan_j,
            self._ac_branch_plan_yff,
            self._ac_branch_plan_yft,
            self._ac_branch_plan_ytf,
            self._ac_branch_plan_ytt,
        )
        add_terminal_stamps(
            self._ac_transformer_plan_i,
            self._ac_transformer_plan_j,
            self._ac_transformer_plan_yff,
            self._ac_transformer_plan_yft,
            self._ac_transformer_plan_ytf,
            self._ac_transformer_plan_ytt,
        )
        three_i = np.asarray(self._ac_three_winding_transformer_plan_i, dtype=np.int64)
        if three_i.size:
            terminal_pos = np.column_stack(
                (
                    three_i,
                    np.asarray(self._ac_three_winding_transformer_plan_j, dtype=np.int64),
                    np.asarray(self._ac_three_winding_transformer_plan_k, dtype=np.int64),
                )
            )
            row_chunks.append(np.repeat(terminal_pos, 3, axis=1).ravel())
            col_chunks.append(np.tile(terminal_pos, (1, 3)).ravel())
            data_chunks.append(
                np.asarray(self._ac_three_winding_transformer_plan_y, dtype=np.complex128).reshape(-1)
            )

        ppc = self._ac_ppc_dict()
        shunt_rows = self._required_array_attr("_ac_shunt_device_rows", dtype=np.int64, context="Y matrix build")
        if shunt_rows.size:
            shunt = np.asarray(ppc["shunt"], dtype=np.float64)[shunt_rows.astype(np.intp, copy=False)]
            control_type = shunt[:, SHUNT_COLS["control_type"]].astype(np.int64, copy=False)
            g_set = shunt[:, SHUNT_COLS["g_set"]]
            b_set = shunt[:, SHUNT_COLS["b_set"]]
            b_stamp_mask = (control_type == SHUNT_B) | (control_type == SHUNT_Z)
            stamp_mask = b_stamp_mask | (np.abs(g_set) > 0.0)
            y_values = g_set[stamp_mask] + 1j * np.where(b_stamp_mask[stamp_mask], b_set[stamp_mask], 0.0)
            nonzero = np.abs(y_values) > 0.0
            if np.any(nonzero):
                shunt_rows_array = np.asarray(self._ac_shunt_device_node_pos, dtype=np.int64)[stamp_mask][nonzero]
                row_chunks.append(shunt_rows_array)
                col_chunks.append(shunt_rows_array)
                data_chunks.append(np.asarray(y_values[nonzero], dtype=np.complex128))
        if row_chunks:
            rows = np.concatenate(row_chunks)
            cols = np.concatenate(col_chunks)
            data = np.concatenate(data_chunks)
        else:
            rows = cols = np.asarray([], dtype=np.int64)
            data = np.asarray([], dtype=np.complex128)
        Y = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        Y.sum_duplicates()
        return Y

    def _prepare_y_row_cache(self) -> None:
        """O(1) 缓存导纳矩阵对角共轭与稀疏数据共轭，避免为万级节点急切构造逐行切片列表。"""
        self._y_row_diag_conj = np.conj(self.Y.diagonal()).astype(np.complex128, copy=False)
        if issparse(self.Y):
            self._y_data_conj = np.conj(self.Y.data).astype(np.complex128, copy=False)
            self._y_row_nodes = None
            self._y_row_y_conj = None
        else:
            n = int(getattr(self, "n_nodes", 0))
            self._y_data_conj = None
            self._y_row_nodes = []
            self._y_row_y_conj = []
            for pos in range(n):
                row = self.Y[pos, :]
                nodes = np.nonzero(row)[0].astype(np.int32)
                self._y_row_nodes.append(nodes)
                self._y_row_y_conj.append(np.conj(np.asarray(row[nodes], dtype=np.complex128)))

    def initial_state(self, flat: Optional[bool] = None) -> np.ndarray:
        flat = self.flat_start if flat is None else bool(flat)
        if flat:
            theta = np.zeros(self.n_nodes, dtype=np.float64)
            voltage = np.ones(self.n_nodes, dtype=np.float64)
            return self._pack_state(theta, voltage, rebase_angles=False)
        return self._file_state()

    def _file_state(self) -> np.ndarray:
        """Pack the E-file voltage/angle snapshot in the selected reference frame."""
        x = self._pack_state(self.file_theta, self.file_voltage, rebase_angles=True)
        # 将按岛参考平移后的初始相角按 2π 周期折叠至 [-π, π)，避免原始文件展开相角（如 ±1176°）触发越界误判
        if self.n_angle > 0:
            a_part = x[: self.n_angle]
            if np.all(np.isfinite(a_part)) and float(np.max(np.abs(a_part))) > np.pi:
                x[: self.n_angle] = np.remainder(a_part + np.pi, 2.0 * np.pi) - np.pi
        return x

    def state_layout(self) -> Dict[str, object]:
        """Expose the canonical AC state layout for reuse by hybrid orchestration."""
        return {
            "state_labels": self.state_labels,
            "state_meta": self.state_meta,
            "angle_col": self.angle_col,
            "voltage_col": self.voltage_col,
            "n_state": self.n_state,
            "references": self.references,
        }

    def _pack_state(
        self,
        theta: np.ndarray,
        voltage: np.ndarray,
        switch_current: Optional[np.ndarray] = None,
        gen_p: Optional[np.ndarray] = None,
        gen_q: Optional[np.ndarray] = None,
        load_p: Optional[np.ndarray] = None,
        load_q: Optional[np.ndarray] = None,
        shunt_q: Optional[np.ndarray] = None,
        acac_p_from: Optional[np.ndarray] = None,
        acac_q_from: Optional[np.ndarray] = None,
        acac_p_to: Optional[np.ndarray] = None,
        acac_q_to: Optional[np.ndarray] = None,
        rebase_angles: bool = True,
    ) -> np.ndarray:
        """Pack full node values into the WLS state vector, excluding reference angles."""
        x = np.zeros(self.n_state, dtype=np.float64)
        if self.n_angle:
            theta_arr = np.asarray(theta, dtype=np.float64)
            angle_values = theta_arr[self.angle_state_pos].copy()
            if rebase_angles:
                # 按当前输入 theta 的各岛参考母线相角做一致平移，确保岛内相对相角差完全守恒无撕裂
                node_island_pos = np.asarray(getattr(self, "_ac_node_island_pos", ()), dtype=np.int32)
                reference_pos = np.asarray(getattr(self, "reference_pos", ()), dtype=np.int32)
                if node_island_pos.size == theta_arr.size and reference_pos.size:
                    max_isl = int(node_island_pos.max()) if node_island_pos.size else -1
                    if max_isl >= 0:
                        island_offset = np.zeros(max_isl + 1, dtype=np.float64)
                        for rp in reference_pos.tolist():
                            if 0 <= rp < node_island_pos.size:
                                isl = int(node_island_pos[rp])
                                if 0 <= isl <= max_isl:
                                    island_offset[isl] = float(theta_arr[rp])
                        state_isl = node_island_pos[self.angle_state_pos]
                        valid_isl = (state_isl >= 0) & (state_isl <= max_isl)
                        if np.any(valid_isl):
                            angle_values[valid_isl] -= island_offset[state_isl[valid_isl]]
                else:
                    offsets = np.fromiter(
                        (self.reference_angle_by_pos.get(int(pos), 0.0) for pos in self.angle_state_pos),
                        dtype=np.float64,
                        count=self.n_angle,
                    )
                    angle_values -= offsets
            x[: self.n_angle] = angle_values
        if self.n_voltage:
            x[self.n_angle : self.base_switch_re] = voltage[self.voltage_state_pos]
        if switch_current is not None and self.n_switch_current:
            x[self.base_switch_re : self.base_switch_im] = switch_current.real
            x[self.base_switch_im : self.base_gen_p] = switch_current.imag
        if self.n_generator_power:
            x[self.base_gen_p : self.base_gen_q] = (
                self.initial_gen_p_array if gen_p is None else np.asarray(gen_p, dtype=np.float64)
            )
            x[self.base_gen_q : self.base_load_p] = (
                self.initial_gen_q_array if gen_q is None else np.asarray(gen_q, dtype=np.float64)
            )
        if self.n_load_power:
            x[self.base_load_p : self.base_load_q] = (
                self.initial_load_p_array if load_p is None else np.asarray(load_p, dtype=np.float64)
            )
            x[self.base_load_q : self.base_shunt_q] = (
                self.initial_load_q_array if load_q is None else np.asarray(load_q, dtype=np.float64)
            )
        if self.n_shunt_q:
            x[self.base_shunt_q : self.base_acac_p_from] = (
                self.initial_shunt_q_array if shunt_q is None else np.asarray(shunt_q, dtype=np.float64)
            )
        if self.n_acac_power:
            x[self.base_acac_p_from : self.base_acac_q_from] = (
                self.initial_acac_p_from_array if acac_p_from is None else np.asarray(acac_p_from, dtype=np.float64)
            )
            x[self.base_acac_q_from : self.base_acac_p_to] = (
                self.initial_acac_q_from_array if acac_q_from is None else np.asarray(acac_q_from, dtype=np.float64)
            )
            x[self.base_acac_p_to : self.base_acac_q_to] = (
                self.initial_acac_p_to_array if acac_p_to is None else np.asarray(acac_p_to, dtype=np.float64)
            )
            x[self.base_acac_q_to : self.n_state] = (
                self.initial_acac_q_to_array if acac_q_to is None else np.asarray(acac_q_to, dtype=np.float64)
            )
        return x

    def _unpack_state(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Restore full theta/V arrays from the compact WLS state vector."""
        n = int(getattr(self, "n_nodes", 0))
        theta = np.zeros(n, dtype=np.float64)
        if self._angle_ref_nodes.size:
            theta[self._angle_ref_nodes] = self._angle_ref_values
        if self._angle_unpack_nodes.size:
            theta[self._angle_unpack_nodes] = x[self._angle_unpack_cols]

        state_voltage = np.asarray(x[self.n_angle : self.base_switch_re], dtype=np.float64).copy()
        state_voltage[state_voltage < self.voltage_floor] = self.voltage_floor
        voltage = np.ones(n, dtype=np.float64)
        if self._voltage_ref_nodes.size:
            voltage[self._voltage_ref_nodes] = self._voltage_ref_values
        if self._voltage_unpack_nodes.size:
            voltage[self._voltage_unpack_nodes] = state_voltage[self._voltage_unpack_cols]
        voltage[voltage < self.voltage_floor] = self.voltage_floor
        return theta, voltage

    def _switch_current_from_state(self, x: np.ndarray) -> np.ndarray:
        if self.n_switch_current == 0:
            return np.array([], dtype=np.complex128)
        return (
            np.asarray(x[self.base_switch_re : self.base_switch_im], dtype=np.float64)
            + 1j * np.asarray(x[self.base_switch_im : self.base_gen_p], dtype=np.float64)
        )

    @staticmethod
    def _complex_voltage(theta: np.ndarray, voltage: np.ndarray) -> np.ndarray:
        if (
            NATIVE_IS_AVAILABLE is not None
            and NATIVE_IS_AVAILABLE()
            and NATIVE_COMPLEX_VOLTAGE is not None
            and theta.size >= 1024
        ):
            res = NATIVE_COMPLEX_VOLTAGE(theta, voltage)
            if res is not None:
                return res
        return voltage * np.exp(1j * theta)

    def _load_power_totals_from_state(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute node-level load totals from explicit P_LOAD/Q_LOAD states."""
        load_node_pos = np.asarray(getattr(self, "_ac_load_power_node_pos", ()), dtype=np.int64)
        if not load_node_pos.size:
            return np.zeros(self.n_nodes, dtype=np.float64), np.zeros(self.n_nodes, dtype=np.float64)
        return (
            np.bincount(load_node_pos, weights=x[self.base_load_p : self.base_load_q], minlength=self.n_nodes),
            np.bincount(load_node_pos, weights=x[self.base_load_q : self.base_shunt_q], minlength=self.n_nodes),
        )

    def _shunt_q_injections_from_state(self, x: np.ndarray) -> np.ndarray:
        """Return node-level reactive injections from V-control shunt Q states."""
        if not self.n_shunt_q:
            return np.zeros(self.n_nodes, dtype=np.float64)
        return np.bincount(
            self.shunt_q_pos_array,
            weights=x[self.base_shunt_q : self.base_acac_p_from],
            minlength=self.n_nodes,
        )

    def _generator_power_totals_from_state(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute node-level generator totals from explicit P_GEN/Q_GEN states."""
        gen_node_pos = np.asarray(getattr(self, "_ac_generator_power_node_pos", ()), dtype=np.int64)
        if not gen_node_pos.size:
            return np.zeros(self.n_nodes, dtype=np.float64), np.zeros(self.n_nodes, dtype=np.float64)
        return (
            np.bincount(gen_node_pos, weights=x[self.base_gen_p : self.base_gen_q], minlength=self.n_nodes),
            np.bincount(gen_node_pos, weights=x[self.base_gen_q : self.base_load_p], minlength=self.n_nodes),
        )

    def _acac_power_injections_from_state(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return ACAC converter terminal powers injected into their AC nodes."""
        if not int(getattr(self, "n_acac_power", 0)):
            return np.zeros(self.n_nodes, dtype=np.float64), np.zeros(self.n_nodes, dtype=np.float64)
        i_pos = np.asarray(getattr(self, "_ac_acac_power_i_pos", ()), dtype=np.int64)
        j_pos = np.asarray(getattr(self, "_ac_acac_power_j_pos", ()), dtype=np.int64)
        if i_pos.size == 0 and j_pos.size == 0:
            return np.zeros(self.n_nodes, dtype=np.float64), np.zeros(self.n_nodes, dtype=np.float64)
        return (
            np.bincount(i_pos, weights=x[self.base_acac_p_from : self.base_acac_q_from], minlength=self.n_nodes)
            + np.bincount(j_pos, weights=x[self.base_acac_p_to : self.base_acac_q_to], minlength=self.n_nodes),
            np.bincount(i_pos, weights=x[self.base_acac_q_from : self.base_acac_p_to], minlength=self.n_nodes)
            + np.bincount(j_pos, weights=x[self.base_acac_q_to : self.n_state], minlength=self.n_nodes),
        )

    def _switch_power_injections(
        self,
        voltage_complex: np.ndarray,
        switch_current: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute node injections from explicit zero-branch/switch current states."""
        if self.n_switch_current == 0:
            return np.zeros(self.n_nodes, dtype=np.float64), np.zeros(self.n_nodes, dtype=np.float64)
        end_pos = self.switch_balance_end_pos
        current = switch_current[self.switch_balance_end_current_idx] * self.switch_balance_sign
        s = voltage_complex[end_pos] * np.conj(current)
        return (
            np.bincount(end_pos, weights=s.real, minlength=self.n_nodes),
            np.bincount(end_pos, weights=s.imag, minlength=self.n_nodes),
        )

    def _power_balance_totals(
        self,
        x: np.ndarray,
        voltage_complex: np.ndarray,
        switch_current: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate nodal mismatch S_net + S_switch + S_load - S_gen - Q_shunt."""
        s_network = voltage_complex * np.conj(self.Y.dot(voltage_complex))
        p_switch, q_switch = self._switch_power_injections(voltage_complex, switch_current)
        p_acac, q_acac = self._acac_power_injections_from_state(x)
        p_load, q_load = self._load_power_totals_from_state(x)
        p_gen, q_gen = self._generator_power_totals_from_state(x)
        q_shunt = self._shunt_q_injections_from_state(x)
        fixed_q_shunt = np.asarray(
            getattr(self, "fixed_shunt_q_injection_array", np.zeros(self.n_nodes)),
            dtype=np.float64,
        )
        return (
            s_network.real + p_switch + p_acac + p_load - p_gen,
            s_network.imag + q_switch + q_acac + q_load - q_gen - q_shunt - fixed_q_shunt,
        )

    @staticmethod
    def _int_array(values: Sequence[int]) -> np.ndarray:
        return np.asarray(values, dtype=np.int64)

    @staticmethod
    def _concat_plan_arrays(chunks: Sequence[np.ndarray], dtype) -> np.ndarray:
        non_empty = [np.asarray(chunk, dtype=dtype) for chunk in chunks if len(chunk)]
        if not non_empty:
            return np.asarray([], dtype=dtype)
        return np.concatenate(non_empty).astype(dtype, copy=False)

    def _ac_ppc_dict(self) -> Dict:
        """Return the AC PPC model used by the estimator."""
        network = getattr(self, "network", None)
        if network is None:
            self._warn_required_runtime_missing("PPC-backed network", "AC PPC access")
        ppc = getattr(network, "ppc", None)
        if not (isinstance(ppc, dict) and ppc.get("format") == "ac_ppc_v1"):
            self._warn_required_runtime_missing("PPC-backed network", "AC PPC access")
        ensure_ac_ppc_topology(ppc)
        sanitize_ac_voltage_setpoints(ppc)
        return ppc

    @staticmethod
    def _ppc_names_for_rows(names, rows: np.ndarray) -> np.ndarray:
        if rows.size == 0:
            return np.asarray([], dtype=object)
        name_array = np.asarray(names, dtype=object)
        return name_array[rows.astype(np.intp, copy=False)]

    @staticmethod
    def _sorted_alive_ppc_rows(table: np.ndarray, idx_col: int, alive_mask: np.ndarray) -> np.ndarray:
        rows = np.flatnonzero(np.asarray(alive_mask, dtype=bool)).astype(np.int64, copy=False)
        if rows.size <= 1:
            return rows
        order = np.argsort(np.asarray(table)[rows, idx_col], kind="stable")
        return rows[order].astype(np.int64, copy=False)

    @staticmethod
    def _topology_bus_solver_pos(topology) -> np.ndarray:
        bus_solver_pos = np.full(len(topology.bus_ids), -1, dtype=np.int32)
        active_bus_pos = np.flatnonzero(np.asarray(topology.bus_alive_mask, dtype=bool)).astype(np.intp, copy=False)
        if active_bus_pos.size:
            bus_solver_pos[active_bus_pos] = np.arange(active_bus_pos.size, dtype=np.int32)
        return bus_solver_pos

    def _build_ppc_state_index_arrays(self) -> None:
        """Build state-index lookups keyed by PPC row instead of device name."""
        profile_start = time.perf_counter() if self.profile_enabled else None
        ppc = self._ac_ppc_dict()
        topology = ppc.get("_topology_arrays")
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "state index build")

        bus_solver_pos = self._topology_bus_solver_pos(topology)

        node_solver_pos = np.full(len(topology.node_ids), -1, dtype=np.int32)
        node_bus_pos = np.asarray(topology.node_to_bus_pos, dtype=np.int32)
        node_valid = (
            np.asarray(topology.node_alive_mask, dtype=bool)
            & (node_bus_pos >= 0)
            & (node_bus_pos < bus_solver_pos.size)
        )
        if np.any(node_valid):
            node_solver_pos[node_valid] = bus_solver_pos[node_bus_pos[node_valid].astype(np.intp, copy=False)]
        self._ac_node_solver_pos_by_ppc_row = node_solver_pos

        def single_device_state_arrays(table_name: str, name_key: str, device_key: str, idx_col: int):
            table = np.asarray(ppc.get(table_name, np.zeros((0, idx_col + 1))), dtype=np.float64)
            state = np.full(table.shape[0], -1, dtype=np.int32)
            device_topology = topology.devices.get(device_key)
            if table.shape[0] == 0 or device_topology is None:
                empty_rows = np.asarray([], dtype=np.int64)
                empty_pos = np.asarray([], dtype=np.int32)
                empty_names = np.asarray([], dtype=object)
                return state, empty_rows, empty_pos, empty_names
            rows = self._sorted_alive_ppc_rows(table, idx_col, device_topology.alive_mask)
            node_pos_by_row = np.full(table.shape[0], -1, dtype=np.int32)
            bus_pos = np.asarray(device_topology.bus_pos, dtype=np.int32)
            valid_bus = (bus_pos >= 0) & (bus_pos < bus_solver_pos.size)
            if np.any(valid_bus):
                node_pos_by_row[valid_bus] = bus_solver_pos[bus_pos[valid_bus].astype(np.intp, copy=False)]
            if rows.size:
                node_values = node_pos_by_row[rows.astype(np.intp, copy=False)]
                valid_rows = node_values >= 0
                rows = rows[valid_rows]
                node_values = node_values[valid_rows].astype(np.int32, copy=False)
                state[rows.astype(np.intp, copy=False)] = np.arange(rows.size, dtype=np.int32)
            else:
                node_values = np.asarray([], dtype=np.int32)
            names = self._ppc_names_for_rows(ppc.get(name_key, np.asarray([], dtype=object)), rows)
            return state, rows.astype(np.int64, copy=False), node_values, names.astype(object, copy=False)

        (
            self._ac_generator_state_index_by_ppc_row,
            self._ac_generator_power_rows,
            self._ac_generator_power_node_pos,
            self._ac_generator_power_names,
        ) = single_device_state_arrays("gen", "gen_name", "gen", GEN_COLS["idx"])
        (
            self._ac_load_state_index_by_ppc_row,
            self._ac_load_power_rows,
            self._ac_load_power_node_pos,
            self._ac_load_power_names,
        ) = single_device_state_arrays("load", "load_name", "load", LOAD_COLS["idx"])

        _shunt_state, self._ac_shunt_device_rows, self._ac_shunt_device_node_pos, self._ac_shunt_device_names = (
            single_device_state_arrays("shunt", "shunt_name", "shunt", SHUNT_COLS["idx"])
        )

        def terminal_current_arrays(table_name: str, name_key: str, device_key: str, idx_col: int):
            table = np.asarray(ppc.get(table_name, np.zeros((0, idx_col + 1))), dtype=np.float64)
            device_topology = topology.devices.get(device_key)
            if table.shape[0] == 0 or device_topology is None:
                empty_rows = np.asarray([], dtype=np.int64)
                empty_pos = np.asarray([], dtype=np.int32)
                empty_names = np.asarray([], dtype=object)
                return empty_rows, empty_pos, empty_pos, empty_names
            rows = self._sorted_alive_ppc_rows(table, idx_col, device_topology.alive_mask)
            i_bus = np.asarray(device_topology.i_bus_pos, dtype=np.int32)
            j_bus = np.asarray(device_topology.j_bus_pos, dtype=np.int32)
            i_pos_by_row = np.full(table.shape[0], -1, dtype=np.int32)
            j_pos_by_row = np.full(table.shape[0], -1, dtype=np.int32)
            i_valid = (i_bus >= 0) & (i_bus < bus_solver_pos.size)
            j_valid = (j_bus >= 0) & (j_bus < bus_solver_pos.size)
            if np.any(i_valid):
                i_pos_by_row[i_valid] = bus_solver_pos[i_bus[i_valid].astype(np.intp, copy=False)]
            if np.any(j_valid):
                j_pos_by_row[j_valid] = bus_solver_pos[j_bus[j_valid].astype(np.intp, copy=False)]
            if rows.size:
                i_pos = i_pos_by_row[rows.astype(np.intp, copy=False)]
                j_pos = j_pos_by_row[rows.astype(np.intp, copy=False)]
                valid_rows = (i_pos >= 0) & (j_pos >= 0)
                rows = rows[valid_rows]
                i_pos = i_pos[valid_rows].astype(np.int32, copy=False)
                j_pos = j_pos[valid_rows].astype(np.int32, copy=False)
            else:
                i_pos = j_pos = np.asarray([], dtype=np.int32)
            names = self._ppc_names_for_rows(ppc.get(name_key, np.asarray([], dtype=object)), rows)
            return rows.astype(np.int64, copy=False), i_pos, j_pos, names.astype(object, copy=False)

        zero_branch = np.asarray(ppc.get("zero_branch", np.zeros((0, len(ZERO_BRANCH_COLS)))), dtype=np.float64)
        breaker = np.asarray(ppc.get("break", np.zeros((0, len(BREAK_COLS)))), dtype=np.float64)
        branch = np.asarray(ppc.get("branch", np.zeros((0, len(BRANCH_COLS)))), dtype=np.float64)
        transformer = np.asarray(ppc.get("transformer", np.zeros((0, len(TRANSFORMER_COLS)))), dtype=np.float64)
        zero_current_pos = np.full(zero_branch.shape[0], -1, dtype=np.int32)
        break_current_pos = np.full(breaker.shape[0], -1, dtype=np.int32)
        branch_current_pos = np.full(branch.shape[0], -1, dtype=np.int32)
        transformer_current_pos = np.full(transformer.shape[0], -1, dtype=np.int32)
        zero_rows, zero_i, zero_j, zero_names = terminal_current_arrays(
            "zero_branch",
            "zero_branch_name",
            "zero_branch",
            ZERO_BRANCH_COLS["idx"],
        )
        break_rows, break_i, break_j, break_names = terminal_current_arrays(
            "break",
            "break_name",
            "break",
            BREAK_COLS["idx"],
        )
        # 为通过定压母线防短接安全筛选的小阻抗交流线路与单位变比零移相变压器分配显式开关电流状态变量
        safe_br_mask, safe_tr_mask = self._select_safe_small_impedance_ppc_masks(ppc, topology, bus_solver_pos)
        sz_br_rows = np.asarray([], dtype=np.int64)
        sz_br_i = np.asarray([], dtype=np.int32)
        sz_br_j = np.asarray([], dtype=np.int32)
        sz_br_names = np.asarray([], dtype=object)
        if branch.shape[0] > 0 and np.any(safe_br_mask):
            br_all_rows, br_all_i, br_all_j, br_all_names = terminal_current_arrays(
                "branch",
                "branch_name",
                "branch",
                BRANCH_COLS["idx"],
            )
            if br_all_rows.size:
                sz_mask = safe_br_mask[br_all_rows.astype(np.intp, copy=False)] & (br_all_i != br_all_j)
                if np.any(sz_mask):
                    sz_br_rows = br_all_rows[sz_mask]
                    sz_br_i = br_all_i[sz_mask]
                    sz_br_j = br_all_j[sz_mask]
                    sz_br_names = br_all_names[sz_mask]

        sz_tr_rows = np.asarray([], dtype=np.int64)
        sz_tr_i = np.asarray([], dtype=np.int32)
        sz_tr_j = np.asarray([], dtype=np.int32)
        sz_tr_names = np.asarray([], dtype=object)
        if transformer.shape[0] > 0 and np.any(safe_tr_mask):
            tr_all_rows, tr_all_i, tr_all_j, tr_all_names = terminal_current_arrays(
                "transformer",
                "transformer_name",
                "transformer",
                TRANSFORMER_COLS["idx"],
            )
            if tr_all_rows.size:
                sz_mask = safe_tr_mask[tr_all_rows.astype(np.intp, copy=False)] & (tr_all_i != tr_all_j)
                if np.any(sz_mask):
                    sz_tr_rows = tr_all_rows[sz_mask]
                    sz_tr_i = tr_all_i[sz_mask]
                    sz_tr_j = tr_all_j[sz_mask]
                    sz_tr_names = tr_all_names[sz_mask]

        offset_cur = 0
        if zero_rows.size:
            zero_current_pos[zero_rows.astype(np.intp, copy=False)] = offset_cur + np.arange(zero_rows.size, dtype=np.int32)
            offset_cur += int(zero_rows.size)
        if break_rows.size:
            break_current_pos[break_rows.astype(np.intp, copy=False)] = offset_cur + np.arange(break_rows.size, dtype=np.int32)
            offset_cur += int(break_rows.size)
        if sz_br_rows.size:
            branch_current_pos[sz_br_rows.astype(np.intp, copy=False)] = offset_cur + np.arange(sz_br_rows.size, dtype=np.int32)
            offset_cur += int(sz_br_rows.size)
        if sz_tr_rows.size:
            transformer_current_pos[sz_tr_rows.astype(np.intp, copy=False)] = offset_cur + np.arange(sz_tr_rows.size, dtype=np.int32)
            offset_cur += int(sz_tr_rows.size)

        self._ac_zero_branch_current_pos_by_ppc_row = zero_current_pos
        self._ac_break_current_pos_by_ppc_row = break_current_pos
        self._ac_branch_current_pos_by_ppc_row = branch_current_pos
        self._ac_transformer_current_pos_by_ppc_row = transformer_current_pos
        self._ac_zero_current_names = np.concatenate((zero_names, break_names, sz_br_names, sz_tr_names)).astype(object, copy=False)
        self._ac_zero_current_kind_code = np.concatenate(
            (
                np.zeros(zero_rows.size, dtype=np.int8),
                np.ones(break_rows.size, dtype=np.int8),
                np.full(sz_br_rows.size, 2, dtype=np.int8),
                np.full(sz_tr_rows.size, 3, dtype=np.int8),
            )
        )
        self._ac_zero_current_i = np.concatenate((zero_i, break_i, sz_br_i, sz_tr_i)).astype(np.int32, copy=False)
        self._ac_zero_current_j = np.concatenate((zero_j, break_j, sz_br_j, sz_tr_j)).astype(np.int32, copy=False)

        acac = np.asarray(ppc.get("acac", np.zeros((0, len(ACAC_COLS)))), dtype=np.float64)
        acac_state_pos = np.full(acac.shape[0], -1, dtype=np.int32)
        acac_rows, acac_i, acac_j, acac_names = terminal_current_arrays(
            "acac",
            "acac_name",
            "acac",
            ACAC_COLS["idx"],
        )
        if acac_rows.size:
            acac_state_pos[acac_rows.astype(np.intp, copy=False)] = np.arange(acac_rows.size, dtype=np.int32)
        self._ac_acac_state_index_by_ppc_row = acac_state_pos
        self._ac_acac_power_rows = acac_rows
        self._ac_acac_power_i_pos = acac_i
        self._ac_acac_power_j_pos = acac_j
        self._ac_acac_power_names = acac_names
        if profile_start is not None:
            self._record_profile_time("init.state_index_arrays", time.perf_counter() - profile_start)

    def _ppc_sorted_alive_rows_for(self, ppc: Dict, table_name: str, device_key: str, idx_col: int):
        topology = ppc.get("_topology_arrays")
        table = np.asarray(ppc.get(table_name, np.zeros((0, idx_col + 1))), dtype=np.float64)
        device_topology = topology.devices.get(device_key) if topology is not None else None
        rows = (
            self._sorted_alive_ppc_rows(table, idx_col, device_topology.alive_mask)
            if device_topology is not None
            else np.asarray([], dtype=np.int64)
        )
        return table, device_topology, rows

    @staticmethod
    def _ppc_device_node_voltage_values(ppc: Dict, device_topology, rows: np.ndarray) -> np.ndarray:
        if rows.size == 0 or device_topology is None:
            return np.asarray([], dtype=np.float64)
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        node_pos = np.asarray(device_topology.node_pos, dtype=np.int32)[rows.astype(np.intp, copy=False)]
        voltage = np.ones(rows.size, dtype=np.float64)
        valid = (node_pos >= 0) & (node_pos < bus.shape[0])
        if np.any(valid):
            voltage[valid] = bus[node_pos[valid].astype(np.intp, copy=False), BUS_COLS["voltage"]]
        return voltage

    @staticmethod
    def _ppc_load_pseudo_power_arrays(ppc: Dict, rows: np.ndarray, voltage: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if rows.size == 0:
            empty = np.asarray([], dtype=np.float64)
            return empty, empty
        load = np.asarray(ppc["load"], dtype=np.float64)[rows.astype(np.intp, copy=False)]
        p = load[:, LOAD_COLS["pbase"]] * (
            load[:, LOAD_COLS["pv0"]]
            + load[:, LOAD_COLS["pv1"]] * voltage
            + load[:, LOAD_COLS["pv2"]] * voltage * voltage
        )
        q = load[:, LOAD_COLS["qbase"]] * (
            load[:, LOAD_COLS["qv0"]]
            + load[:, LOAD_COLS["qv1"]] * voltage
            + load[:, LOAD_COLS["qv2"]] * voltage * voltage
        )
        return p.astype(np.float64, copy=False), q.astype(np.float64, copy=False)

    @staticmethod
    def _ppc_generator_pseudo_power_arrays(ppc: Dict, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if rows.size == 0:
            empty = np.asarray([], dtype=np.float64)
            return empty, empty
        gen = np.asarray(ppc["gen"], dtype=np.float64)[rows.astype(np.intp, copy=False)]
        p = gen[:, GEN_COLS["p"]]
        q = gen[:, GEN_COLS["q"]]
        setpoint_mask = (np.abs(p) <= 1e-12) & (np.abs(q) <= 1e-12)
        if np.any(setpoint_mask):
            p = p.copy()
            q = q.copy()
            p[setpoint_mask] = gen[setpoint_mask, GEN_COLS["p_set"]]
            q[setpoint_mask] = gen[setpoint_mask, GEN_COLS["q_set"]]
        return p.astype(np.float64, copy=False), q.astype(np.float64, copy=False)

    def _ppc_terminal_voltage_pseudo_seed(self, ppc: Dict, device_topology, row: int) -> float:
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        topology = ppc.get("_topology_arrays")
        node_rows = (
            int(device_topology.i_node_pos[int(row)]),
            int(device_topology.j_node_pos[int(row)]),
        )
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "terminal voltage pseudo seed")
        for node_row in node_rows:
            if node_row < 0 or node_row >= len(topology.node_ids):
                continue
            measured = self._real_voltage_observation_value_for_node(int(topology.node_ids[node_row]))
            if measured is not None:
                return max(float(measured), self.voltage_floor)
        first_node_row = node_rows[0]
        if 0 <= first_node_row < bus.shape[0]:
            return max(float(bus[first_node_row, BUS_COLS["voltage"]] or 1.0), self.voltage_floor)
        return 1.0

    def _build_measurement_plan_lookup_arrays(self) -> None:
        ppc = self._ac_ppc_dict()
        topology = ppc.get("_topology_arrays")
        if topology is None:
            self._warn_required_runtime_missing("PPC topology arrays", "measurement plan lookup build")
        if not hasattr(self, "_ac_node_solver_pos_by_ppc_row"):
            self._build_ppc_state_index_arrays()

        bus_solver_pos = self._topology_bus_solver_pos(topology)
        node_solver_pos = getattr(self, "_ac_node_solver_pos_by_ppc_row", None)
        if node_solver_pos is None:
            raise RuntimeError("AC PPC solver-position arrays are not available")

        node_rows = np.flatnonzero(np.asarray(node_solver_pos, dtype=np.int32) >= 0).astype(np.int64, copy=False)
        node_plan_pos = node_solver_pos[node_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._ac_node_plan_pos = node_plan_pos

        def terminal_solver_positions(device_topology):
            i_bus = np.asarray(device_topology.i_bus_pos, dtype=np.int32)
            j_bus = np.asarray(device_topology.j_bus_pos, dtype=np.int32)
            i_pos = np.full(i_bus.shape, -1, dtype=np.int32)
            j_pos = np.full(j_bus.shape, -1, dtype=np.int32)
            i_valid = (i_bus >= 0) & (i_bus < bus_solver_pos.size)
            j_valid = (j_bus >= 0) & (j_bus < bus_solver_pos.size)
            if np.any(i_valid):
                i_pos[i_valid] = bus_solver_pos[i_bus[i_valid].astype(np.intp, copy=False)]
            if np.any(j_valid):
                j_pos[j_valid] = bus_solver_pos[j_bus[j_valid].astype(np.intp, copy=False)]
            return i_pos, j_pos

        def terminal_alive_rows(device_key: str):
            device_topology = topology.devices[device_key]
            i_pos, j_pos = terminal_solver_positions(device_topology)
            rows = np.flatnonzero(device_topology.alive_mask & (i_pos >= 0) & (j_pos >= 0)).astype(np.int64, copy=False)
            return rows, i_pos, j_pos

        branch = np.asarray(ppc["branch"], dtype=np.float64)
        branch_rows, branch_i_pos, branch_j_pos = terminal_alive_rows("branch")
        branch_table = branch[branch_rows.astype(np.intp, copy=False)] if branch_rows.size else branch[:0]
        br_cur_by_row = np.asarray(
            getattr(self, "_ac_branch_current_pos_by_ppc_row", np.full(branch.shape[0], -1, dtype=np.int32)),
            dtype=np.int64,
        )
        br_plan_cur = (
            br_cur_by_row[branch_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
            if branch_rows.size
            else np.asarray([], dtype=np.int64)
        )
        br_plan_ysh_from = np.zeros(branch_rows.size, dtype=np.complex128)
        br_plan_ysh_to = np.zeros(branch_rows.size, dtype=np.complex128)
        if branch_rows.size:
            yff, yft, ytf, ytt = matpower_branch_stamp_vectorized(
                branch_table[:, BRANCH_COLS["r"]],
                branch_table[:, BRANCH_COLS["x"]],
                branch_table[:, BRANCH_COLS["b"]],
            )
            br_is_zero = br_plan_cur >= 0
            if np.any(br_is_zero):
                # 小阻抗交流线路串联导纳清零，仅保留两端对地充电电纳 j*b/2 进入 Y 对角元
                half_jb = 0.5j * branch_table[br_is_zero, BRANCH_COLS["b"]]
                yff = np.array(yff, dtype=np.complex128, copy=True)
                yft = np.array(yft, dtype=np.complex128, copy=True)
                ytf = np.array(ytf, dtype=np.complex128, copy=True)
                ytt = np.array(ytt, dtype=np.complex128, copy=True)
                yff[br_is_zero] = half_jb
                yft[br_is_zero] = 0.0
                ytf[br_is_zero] = 0.0
                ytt[br_is_zero] = half_jb
                br_plan_ysh_from[br_is_zero] = half_jb
                br_plan_ysh_to[br_is_zero] = half_jb
        else:
            yff = yft = ytf = ytt = np.asarray([], dtype=np.complex128)
        self._ac_branch_plan_rows = branch_rows.astype(np.int64, copy=False)
        self._ac_branch_plan_i = branch_i_pos[branch_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._ac_branch_plan_j = branch_j_pos[branch_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._ac_branch_plan_yff = np.asarray(yff, dtype=np.complex128)
        self._ac_branch_plan_yft = np.asarray(yft, dtype=np.complex128)
        self._ac_branch_plan_ytf = np.asarray(ytf, dtype=np.complex128)
        self._ac_branch_plan_ytt = np.asarray(ytt, dtype=np.complex128)
        self._ac_branch_plan_current_pos = br_plan_cur
        self._ac_branch_plan_ysh_from = br_plan_ysh_from
        self._ac_branch_plan_ysh_to = br_plan_ysh_to

        transformer = np.asarray(ppc["transformer"], dtype=np.float64)
        transformer_rows, transformer_i_pos, transformer_j_pos = terminal_alive_rows("transformer")
        transformer_table = transformer[transformer_rows.astype(np.intp, copy=False)] if transformer_rows.size else transformer[:0]
        tr_cur_by_row = np.asarray(
            getattr(self, "_ac_transformer_current_pos_by_ppc_row", np.full(transformer.shape[0], -1, dtype=np.int32)),
            dtype=np.int64,
        )
        tr_plan_cur = (
            tr_cur_by_row[transformer_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
            if transformer_rows.size
            else np.asarray([], dtype=np.int64)
        )
        tr_plan_ysh_from = np.zeros(transformer_rows.size, dtype=np.complex128)
        tr_plan_ysh_to = np.zeros(transformer_rows.size, dtype=np.complex128)
        if transformer_rows.size:
            yff, yft, ytf, ytt = matpower_transformer_stamp_vectorized(
                transformer_table[:, TRANSFORMER_COLS["r"]],
                transformer_table[:, TRANSFORMER_COLS["x"]],
                transformer_table[:, TRANSFORMER_COLS["gt"]],
                transformer_table[:, TRANSFORMER_COLS["bt"]],
                transformer_table[:, TRANSFORMER_COLS["tap"]],
                transformer_table[:, TRANSFORMER_COLS["shift"]],
            )
            tr_is_zero = tr_plan_cur >= 0
            if np.any(tr_is_zero):
                # 单位变比零移相小阻抗变压器串联导纳清零，仅保留励磁导纳 gt + j*bt 进入 i 端 Y 对角元
                y_sh_tr = (
                    transformer_table[tr_is_zero, TRANSFORMER_COLS["gt"]]
                    + 1j * transformer_table[tr_is_zero, TRANSFORMER_COLS["bt"]]
                )
                yff = np.array(yff, dtype=np.complex128, copy=True)
                yft = np.array(yft, dtype=np.complex128, copy=True)
                ytf = np.array(ytf, dtype=np.complex128, copy=True)
                ytt = np.array(ytt, dtype=np.complex128, copy=True)
                yff[tr_is_zero] = y_sh_tr
                yft[tr_is_zero] = 0.0
                ytf[tr_is_zero] = 0.0
                ytt[tr_is_zero] = 0.0
                tr_plan_ysh_from[tr_is_zero] = y_sh_tr
        else:
            yff = yft = ytf = ytt = np.asarray([], dtype=np.complex128)
        self._ac_transformer_plan_rows = transformer_rows.astype(np.int64, copy=False)
        self._ac_transformer_plan_i = transformer_i_pos[transformer_rows.astype(np.intp, copy=False)].astype(
            np.int64,
            copy=False,
        )
        self._ac_transformer_plan_j = transformer_j_pos[transformer_rows.astype(np.intp, copy=False)].astype(
            np.int64,
            copy=False,
        )
        self._ac_transformer_plan_yff = np.asarray(yff, dtype=np.complex128)
        self._ac_transformer_plan_yft = np.asarray(yft, dtype=np.complex128)
        self._ac_transformer_plan_ytf = np.asarray(ytf, dtype=np.complex128)
        self._ac_transformer_plan_ytt = np.asarray(ytt, dtype=np.complex128)
        self._ac_transformer_plan_current_pos = tr_plan_cur
        self._ac_transformer_plan_ysh_from = tr_plan_ysh_from
        self._ac_transformer_plan_ysh_to = tr_plan_ysh_to

        three_winding_transformer = np.asarray(
            ppc.get(
                "three_winding_transformer",
                np.zeros((0, len(THREE_WINDING_TRANSFORMER_COLS))),
            ),
            dtype=np.float64,
        )
        three_topology = topology.devices.get("three_winding_transformer")
        if three_winding_transformer.size and three_topology is not None:
            three_rows = self._sorted_alive_ppc_rows(
                three_winding_transformer,
                THREE_WINDING_TRANSFORMER_COLS["idx"],
                three_topology.alive_mask,
            )
            i_bus = np.asarray(three_topology.i_bus_pos, dtype=np.int32)
            j_bus = np.asarray(three_topology.j_bus_pos, dtype=np.int32)
            k_bus = np.asarray(three_topology.k_bus_pos, dtype=np.int32)
            i_b = i_bus[three_rows]
            j_b = j_bus[three_rows]
            k_b = k_bus[three_rows]
            n_bus_map = int(bus_solver_pos.size)
            in_bounds = (
                (i_b >= 0) & (i_b < n_bus_map)
                & (j_b >= 0) & (j_b < n_bus_map)
                & (k_b >= 0) & (k_b < n_bus_map)
            )
            three_rows = three_rows[in_bounds]
            i_pos = bus_solver_pos[i_b[in_bounds].astype(np.intp, copy=False)]
            j_pos = bus_solver_pos[j_b[in_bounds].astype(np.intp, copy=False)]
            k_pos = bus_solver_pos[k_b[in_bounds].astype(np.intp, copy=False)]
            valid = (i_pos >= 0) & (j_pos >= 0) & (k_pos >= 0)
            three_rows = three_rows[valid]
            i_pos = i_pos[valid]
            j_pos = j_pos[valid]
            k_pos = k_pos[valid]
            table3 = three_winding_transformer[three_rows.astype(np.intp, copy=False)]
            cols3 = THREE_WINDING_TRANSFORMER_COLS
            y3 = three_winding_transformer_stamp_vectorized(
                table3[:, cols3["i_r"]],
                table3[:, cols3["i_x"]],
                table3[:, cols3["j_r"]],
                table3[:, cols3["j_x"]],
                table3[:, cols3["k_r"]],
                table3[:, cols3["k_x"]],
                table3[:, cols3["gt"]],
                table3[:, cols3["bt"]],
                table3[:, cols3["i_tap"]],
                table3[:, cols3["i_shift"]],
                table3[:, cols3["j_tap"]],
                table3[:, cols3["j_shift"]],
                table3[:, cols3["k_tap"]],
                table3[:, cols3["k_shift"]],
                zero_impedance_threshold=float(getattr(self, "zero_impedance_threshold", 0.0)),
            )
        else:
            three_rows = np.asarray([], dtype=np.int64)
            i_pos = j_pos = k_pos = np.asarray([], dtype=np.int32)
            y3 = np.zeros((0, 3, 3), dtype=np.complex128)
        self._ac_three_winding_transformer_plan_rows = np.asarray(three_rows, dtype=np.int64)
        self._ac_three_winding_transformer_plan_i = np.asarray(i_pos, dtype=np.int64)
        self._ac_three_winding_transformer_plan_j = np.asarray(j_pos, dtype=np.int64)
        self._ac_three_winding_transformer_plan_k = np.asarray(k_pos, dtype=np.int64)
        self._ac_three_winding_transformer_plan_y = np.asarray(y3, dtype=np.complex128)

        def zero_current_plan(device_key: str, name_key: str, current_pos_by_row: np.ndarray):
            rows, i_pos, j_pos = terminal_alive_rows(device_key)
            if rows.size:
                current_pos = np.asarray(current_pos_by_row, dtype=np.int32)[rows.astype(np.intp, copy=False)]
                valid = current_pos >= 0
                rows = rows[valid]
                i_values = i_pos[rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
                j_values = j_pos[rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
                current_pos = current_pos[valid].astype(np.int64, copy=False)
            else:
                i_values = j_values = current_pos = np.asarray([], dtype=np.int64)
            return rows, i_values, j_values, current_pos

        zero_rows, zero_i, zero_j, zero_current = zero_current_plan(
            "zero_branch",
            "zero_branch_name",
            getattr(self, "_ac_zero_branch_current_pos_by_ppc_row", np.asarray([], dtype=np.int32)),
        )
        self._ac_zero_branch_plan_rows = zero_rows
        self._ac_zero_branch_plan_i = zero_i
        self._ac_zero_branch_plan_j = zero_j
        self._ac_zero_branch_plan_current_pos = zero_current

        break_rows, break_i, break_j, break_current = zero_current_plan(
            "break",
            "break_name",
            getattr(self, "_ac_break_current_pos_by_ppc_row", np.asarray([], dtype=np.int32)),
        )
        self._ac_break_plan_rows = break_rows
        self._ac_break_plan_i = break_i
        self._ac_break_plan_j = break_j
        self._ac_break_plan_current_pos = break_current

        acac_rows, acac_i_pos, acac_j_pos = terminal_alive_rows("acac")
        if acac_rows.size:
            acac_state_index = np.asarray(
                getattr(self, "_ac_acac_state_index_by_ppc_row", np.asarray([], dtype=np.int32)),
                dtype=np.int32,
            )
            in_range = acac_rows < acac_state_index.size
            if np.any(in_range):
                acac_rows = acac_rows[in_range]
                state_values = acac_state_index[acac_rows.astype(np.intp, copy=False)]
                valid = state_values >= 0
                acac_rows = acac_rows[valid]
                acac_i_values = acac_i_pos[acac_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
                acac_j_values = acac_j_pos[acac_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
                acac_state_values = state_values[valid].astype(np.int64, copy=False)
            else:
                acac_rows = acac_i_values = acac_j_values = acac_state_values = np.asarray([], dtype=np.int64)
        else:
            acac_i_values = acac_j_values = acac_state_values = np.asarray([], dtype=np.int64)
        self._ac_acac_plan_i = acac_i_values
        self._ac_acac_plan_j = acac_j_values
        self._ac_acac_plan_index = acac_state_values
        acac_tbl_raw = np.asarray(ppc.get("acac", np.zeros((0, len(ACAC_COLS)))), dtype=np.float64)
        if acac_rows.size and acac_tbl_raw.shape[0] > 0:
            self._ac_acac_plan_r1 = acac_tbl_raw[acac_rows.astype(np.intp, copy=False), ACAC_COLS["r1"]].astype(
                np.float64, copy=True
            )
            self._ac_acac_plan_r2 = acac_tbl_raw[acac_rows.astype(np.intp, copy=False), ACAC_COLS["r2"]].astype(
                np.float64, copy=True
            )
        else:
            self._ac_acac_plan_r1 = np.asarray([], dtype=np.float64)
            self._ac_acac_plan_r2 = np.asarray([], dtype=np.float64)

        def single_solver_positions(device_topology):
            bus_pos = np.asarray(device_topology.bus_pos, dtype=np.int32)
            out = np.full(bus_pos.shape, -1, dtype=np.int32)
            valid = (bus_pos >= 0) & (bus_pos < bus_solver_pos.size)
            if np.any(valid):
                out[valid] = bus_solver_pos[bus_pos[valid].astype(np.intp, copy=False)]
            return out

        def single_plan(device_key: str, name_key: str, state_index_by_row: np.ndarray):
            device_topology = topology.devices[device_key]
            node_pos = single_solver_positions(device_topology)
            state_index = np.asarray(state_index_by_row, dtype=np.int32)
            rows = np.flatnonzero(
                device_topology.alive_mask
                & (node_pos >= 0)
                & (np.arange(node_pos.size, dtype=np.int64) < state_index.size)
            ).astype(np.int64, copy=False)
            if rows.size:
                state_values = state_index[rows.astype(np.intp, copy=False)]
                valid = state_values >= 0
                rows = rows[valid]
                state_values = state_values[valid].astype(np.int64, copy=False)
                node_values = node_pos[rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
            else:
                node_values = state_values = np.asarray([], dtype=np.int64)
            return rows, node_values, state_values

        gen_rows, gen_node_pos, gen_state_index = single_plan(
            "gen",
            "gen_name",
            getattr(self, "_ac_generator_state_index_by_ppc_row", np.asarray([], dtype=np.int32)),
        )
        self._ac_generator_plan_node_pos = gen_node_pos
        self._ac_generator_plan_index = gen_state_index

        load_rows, load_node_pos, load_state_index = single_plan(
            "load",
            "load_name",
            getattr(self, "_ac_load_state_index_by_ppc_row", np.asarray([], dtype=np.int32)),
        )
        self._ac_load_plan_node_pos = load_node_pos
        self._ac_load_plan_index = load_state_index

        self._ac_measurement_plan_rows_by_type_code = {
            DEVICE_TYPE_ACNode: node_rows,
            DEVICE_TYPE_ACBranch: branch_rows,
            DEVICE_TYPE_ACTransformer: transformer_rows,
            DEVICE_TYPE_ACThreeWindingTransformer: three_rows,
            DEVICE_TYPE_ACLoad: load_rows,
            DEVICE_TYPE_ACGenerator: gen_rows,
            DEVICE_TYPE_ACZeroBranch: zero_rows,
            DEVICE_TYPE_ACBreak: break_rows,
            DEVICE_TYPE_ACACConverter: acac_rows,
            DEVICE_TYPE_ACZeroBranchConstraint: zero_rows,
            DEVICE_TYPE_ACBreakConstraint: break_rows,
            DEVICE_TYPE_ACPowerBalance: node_rows,
        }
        plan_pos_by_row = {}
        for code, rows in self._ac_measurement_plan_rows_by_type_code.items():
            rows = np.asarray(rows, dtype=np.int64)
            table_size = 0
            if rows.size:
                table_size = max(table_size, int(rows.max()) + 1)
            lookup = np.full(table_size, -1, dtype=np.int64)
            if rows.size:
                lookup[rows.astype(np.intp, copy=False)] = np.arange(rows.size, dtype=np.int64)
            plan_pos_by_row[int(code)] = lookup
        self._ac_measurement_plan_pos_by_ppc_row = plan_pos_by_row
        table = getattr(getattr(self, "measurements", None), "table", None)
        present_device_codes = None
        if table is not None and getattr(table, "device_type_code", None) is not None:
            rows_by_code = getattr(table, "rows_by_device_type_code", None)
            if isinstance(rows_by_code, dict) and rows_by_code:
                present_device_codes = {int(code) for code in rows_by_code.keys()}
            else:
                present_device_codes = set(np.unique(np.asarray(table.device_type_code, dtype=np.int16)).astype(object, copy=False))
        self._ac_measurement_present_device_codes = present_device_codes
        self._ac_branch_transformer_plan_kind_by_type_code = {
            DEVICE_TYPE_ACBranch: _AC_TERMINAL_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACTransformer: _AC_TERMINAL_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACThreeWindingTransformer: _AC_THREE_TERMINAL_MEAS_TYPE_LOOKUP,
        }
        self._ac_zero_current_plan_kind_by_type_code = {
            DEVICE_TYPE_ACZeroBranch: _AC_ZERO_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACBreak: _AC_TERMINAL_MEAS_TYPE_LOOKUP,
        }
        if np.any(self._ac_branch_plan_current_pos >= 0):
            self._ac_zero_current_plan_kind_by_type_code[DEVICE_TYPE_ACBranch] = _AC_TERMINAL_MEAS_TYPE_LOOKUP
        if np.any(self._ac_transformer_plan_current_pos >= 0):
            self._ac_zero_current_plan_kind_by_type_code[DEVICE_TYPE_ACTransformer] = _AC_TERMINAL_MEAS_TYPE_LOOKUP
        self._ac_simple_plan_kind_by_type_code = {
            DEVICE_TYPE_ACNode: _AC_NODE_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACGenerator: _AC_GENERATOR_SIMPLE_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACLoad: _AC_LOAD_MEAS_TYPE_LOOKUP,
        }
        self._ac_generator_plan_kind_by_type_code = {
            DEVICE_TYPE_ACGenerator: _AC_GENERATOR_POWER_MEAS_TYPE_LOOKUP,
        }
        self._ac_acac_plan_kind_by_type_code = {
            DEVICE_TYPE_ACACConverter: _AC_ACAC_MEAS_TYPE_LOOKUP,
        }
        self._ac_balance_plan_kind_by_type_code = {
            DEVICE_TYPE_ACPowerBalance: _AC_BALANCE_MEAS_TYPE_LOOKUP,
        }
        self._ac_measurement_plan_kind_codes = {
            "branch_transformer": {
                code: _measurement_type_code_lookup(kind_map)
                for code, kind_map in self._ac_branch_transformer_plan_kind_by_type_code.items()
            },
            "zero_current": {
                code: _measurement_type_code_lookup(kind_map)
                for code, kind_map in self._ac_zero_current_plan_kind_by_type_code.items()
            },
            "simple": {
                code: _measurement_type_code_lookup(kind_map)
                for code, kind_map in self._ac_simple_plan_kind_by_type_code.items()
            },
            "generator": {
                code: _measurement_type_code_lookup(kind_map)
                for code, kind_map in self._ac_generator_plan_kind_by_type_code.items()
            },
            "acac": {
                code: _measurement_type_code_lookup(kind_map)
                for code, kind_map in self._ac_acac_plan_kind_by_type_code.items()
            },
            "balance": {
                code: _measurement_type_code_lookup(kind_map)
                for code, kind_map in self._ac_balance_plan_kind_by_type_code.items()
            },
        }

    def _measurement_kind_code_maps_for(
        self,
        meas_kind_by_type_code: Dict[int, Dict[str, int]],
    ) -> Dict[int, np.ndarray]:
        key = tuple(sorted((int(code), id(values)) for code, values in meas_kind_by_type_code.items()))
        cache = getattr(self, "_ac_measurement_custom_kind_code_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        result = {
            int(code): _measurement_type_code_lookup(kind_map)
            for code, kind_map in meas_kind_by_type_code.items()
        }
        self._ac_measurement_custom_kind_code_cache = (key, result)
        return result

    def _ensure_measurement_sequence_indexes(self, measurements: Sequence[Measurement]) -> MeasurementTable:
        table = _measurement_table_from_measurements(measurements)
        meas_type_code = getattr(table, "meas_type_code", None)
        device_pos = getattr(table, "device_pos", None)
        if (
            meas_type_code is not None
            and np.asarray(meas_type_code).size == int(table.idx.size)
            and device_pos is not None
            and np.asarray(device_pos).size == int(table.idx.size)
        ):
            return table
        device_pos = self._measurement_device_pos_array(table)
        table.device_pos = device_pos
        cache = getattr(table, "_device_pos_plan_cache", None)
        if cache is not None:
            cache.clear()
        cache = getattr(table, "_meas_kind_plan_cache", None)
        if cache is not None:
            cache.clear()
        try:
            measurements.table = table
        except AttributeError:
            pass
        key = (id(measurements), len(measurements))
        self._external_measurement_table_cache = (key, measurements, table)
        return table

    def _measurement_table_for_indexed_plan(self, measurements: Sequence[Measurement]) -> MeasurementTable:
        key = (id(measurements), len(measurements))
        cache = getattr(self, "_external_measurement_table_cache", None)
        if cache is not None and cache[0] == key and cache[1] is measurements:
            return cache[2]
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            return table
        return _measurement_table_from_measurements(measurements)

    def _ensure_measurement_plan_lookup_arrays(self) -> None:
        if not hasattr(self, "_ac_measurement_plan_pos_by_ppc_row"):
            self._build_measurement_plan_lookup_arrays()

    def _measurement_plan_table(
        self,
        measurements,
        meas_kind_by_type_code: Dict[int, Dict[str, int]],
        device_pos_by_type_code: Optional[Dict[int, Dict[str, int]]] = None,
    ):
        self._ensure_measurement_plan_lookup_arrays()
        return build_measurement_plan_table(
            measurements,
            device_pos_by_type_code={},
            device_pos_by_type_code_id={},
            meas_kind_by_type_code=meas_kind_by_type_code,
            meas_kind_code_by_type_code=self._measurement_kind_code_maps_for(meas_kind_by_type_code),
            require_index_arrays=True,
            table_builder=self._measurement_table_for_indexed_plan,
        )

    def _active_measurement_plan_tables(self, active_table: MeasurementTable) -> Dict[str, MeasurementPlanTable]:
        """Build all active measurement plan tables from one shared device-position pass."""
        self._ensure_measurement_plan_lookup_arrays()
        n_rows = int(active_table.idx.size)
        row = np.arange(n_rows, dtype=np.int64)
        device_type_code = np.asarray(active_table.device_type_code, dtype=np.int16)
        rows_by_code = rows_by_device_type_code(active_table)
        device_pos = self._measurement_device_pos_array(active_table)

        kind_maps = {
            "branch_transformer": self._ac_branch_transformer_plan_kind_by_type_code,
            "zero_current": self._ac_zero_current_plan_kind_by_type_code,
            "simple": self._ac_simple_plan_kind_by_type_code,
            "generator": self._ac_generator_plan_kind_by_type_code,
            "acac": self._ac_acac_plan_kind_by_type_code,
            "balance": self._ac_balance_plan_kind_by_type_code,
        }
        kind_arrays = {
            name: np.full(n_rows, -1, dtype=np.int16)
            for name in kind_maps
        }
        meas_type_code = getattr(active_table, "meas_type_code", None)
        if meas_type_code is not None:
            meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
            if meas_type_code.size != n_rows:
                meas_type_code = None
        if meas_type_code is None:
            warnings.warn(
                "AC SE active measurement plan requires meas_type_code; string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        kind_code_maps = getattr(self, "_ac_measurement_plan_kind_codes", {})
        for code_int, code_rows in rows_by_code.items():
            rows = np.asarray(code_rows, dtype=np.int64)
            if rows.size == 0:
                continue
            for plan_name, _maps_by_code in kind_maps.items():
                if meas_type_code is not None:
                    code_lookup = kind_code_maps.get(plan_name, {}).get(int(code_int))
                    if code_lookup is not None and code_lookup.size:
                        codes = meas_type_code[rows].astype(np.int64, copy=False)
                        values = np.full(rows.size, -1, dtype=np.int16)
                        in_range = (codes >= 0) & (codes < code_lookup.size)
                        if np.any(in_range):
                            values[in_range] = code_lookup[codes[in_range].astype(np.intp, copy=False)]
                        kind_arrays[plan_name][rows] = values

        result: Dict[str, MeasurementPlanTable] = {}
        for plan_name, meas_kind in kind_arrays.items():
            result[plan_name] = MeasurementPlanTable(
                table=active_table,
                row=row,
                device_type_code=device_type_code,
                meas_kind=meas_kind,
                device_pos=device_pos,
                handled=(meas_kind >= 0) & (device_pos >= 0),
            )
        return result

    def _branch_transformer_vector_plan(self, measurements: Optional[Sequence[Measurement]]) -> Dict[str, np.ndarray]:
        if measurements is None:
            active_plan = getattr(self, "_active_branch_transformer_vector_plan", None)
            if active_plan is not None:
                return active_plan
            plan = self._build_branch_transformer_vector_plan_from_table(
                self._active_measurement_plan_table("branch_transformer")
            )
            self._active_branch_transformer_vector_plan = plan
            return plan
        key = id(measurements)
        cached = self._branch_transformer_vector_plan_cache.get(key)
        if cached is not None and cached[0] is measurements:
            return cached[1]
        plan = self._build_branch_transformer_vector_plan(measurements)
        if len(self._branch_transformer_vector_plan_cache) > 16:
            self._branch_transformer_vector_plan_cache.clear()
        self._branch_transformer_vector_plan_cache[key] = (measurements, plan)
        return plan

    def _build_branch_transformer_vector_plan(self, measurements: Sequence[Measurement]) -> Dict[str, np.ndarray]:
        """Precompute ACBranch/ACTransformer row metadata for repeated h/H calls."""
        self._ensure_measurement_sequence_indexes(measurements)
        plan_table = self._measurement_plan_table(
            measurements,
            self._ac_branch_transformer_plan_kind_by_type_code,
        )
        return self._build_branch_transformer_vector_plan_from_table(plan_table)

    def _build_branch_transformer_vector_plan_from_table(self, plan_table: MeasurementPlanTable) -> Dict[str, np.ndarray]:
        row = plan_table.row
        code = plan_table.device_type_code
        kind = plan_table.meas_kind
        handled_mask = np.asarray(plan_table.handled, dtype=bool).copy()
        if not np.any(handled_mask):
            empty_i = np.array([], dtype=np.int64)
            empty_b = np.array([], dtype=bool)
            empty_c = np.array([], dtype=np.complex128)
            return {
                "handled_mask": handled_mask,
                "voltage_rows": empty_i,
                "voltage_pos": empty_i,
                "voltage_cols": empty_i,
                "voltage_values": np.array([], dtype=np.float64),
                "power_rows": empty_i,
                "power_is_p": empty_b,
                "power_own": empty_i,
                "power_other": empty_i,
                "power_third": empty_i,
                "power_own_angle_cols": empty_i,
                "power_other_angle_cols": empty_i,
                "power_third_angle_cols": empty_i,
                "power_own_voltage_cols": empty_i,
                "power_other_voltage_cols": empty_i,
                "power_third_voltage_cols": empty_i,
                "power_y_self": empty_c,
                "power_y_mutual": empty_c,
                "power_y_third": empty_c,
                "power_y_self_conj": empty_c,
                "power_y_mutual_conj": empty_c,
                "power_y_third_conj": empty_c,
                "power_has_third": False,
                "current_rows": empty_i,
                "current_own": empty_i,
                "current_other": empty_i,
                "current_third": empty_i,
                "current_own_angle_cols": empty_i,
                "current_other_angle_cols": empty_i,
                "current_third_angle_cols": empty_i,
                "current_own_voltage_cols": empty_i,
                "current_other_voltage_cols": empty_i,
                "current_third_voltage_cols": empty_i,
                "current_y_self": empty_c,
                "current_y_mutual": empty_c,
                "current_y_third": empty_c,
                "current_has_third": False,
            }

        def build_device_rows(device_code, device_pos, i_array, j_array, yff, yft, ytf, ytt, current_pos_array=None):
            rows = row[(code == device_code) & handled_mask]
            pos = device_pos[rows]
            if current_pos_array is not None and rows.size:
                is_zero_dev = current_pos_array[pos] >= 0
                if np.any(is_zero_dev):
                    handled_mask[rows[is_zero_dev]] = False
                    keep_reg = ~is_zero_dev
                    rows = rows[keep_reg]
                    pos = pos[keep_reg]
            row_kind = kind[rows]
            i = i_array[pos]
            j = j_array[pos]
            v_from = row_kind == MEAS_TYPE_V_FROM
            v_to = row_kind == MEAS_TYPE_V_TO
            p_from = row_kind == MEAS_TYPE_P_FROM
            q_from = row_kind == MEAS_TYPE_Q_FROM
            p_to = row_kind == MEAS_TYPE_P_TO
            q_to = row_kind == MEAS_TYPE_Q_TO
            i_from = row_kind == MEAS_TYPE_I_FROM
            i_to = row_kind == MEAS_TYPE_I_TO
            from_power = p_from | q_from
            to_power = p_to | q_to
            return {
                "voltage_rows": self._concat_plan_arrays((rows[v_from], rows[v_to]), np.int64),
                "voltage_pos": self._concat_plan_arrays((i[v_from], j[v_to]), np.int64),
                "power_rows": self._concat_plan_arrays((rows[from_power], rows[to_power]), np.int64),
                "power_is_p": self._concat_plan_arrays((p_from[from_power], p_to[to_power]), bool),
                "power_own": self._concat_plan_arrays((i[from_power], j[to_power]), np.int64),
                "power_other": self._concat_plan_arrays((j[from_power], i[to_power]), np.int64),
                "power_third": self._concat_plan_arrays((i[from_power], j[to_power]), np.int64),
                "power_y_self": self._concat_plan_arrays((yff[pos[from_power]], ytt[pos[to_power]]), np.complex128),
                "power_y_mutual": self._concat_plan_arrays((yft[pos[from_power]], ytf[pos[to_power]]), np.complex128),
                "power_y_third": np.zeros(np.count_nonzero(from_power) + np.count_nonzero(to_power), dtype=np.complex128),
                "current_rows": self._concat_plan_arrays((rows[i_from], rows[i_to]), np.int64),
                "current_own": self._concat_plan_arrays((i[i_from], j[i_to]), np.int64),
                "current_other": self._concat_plan_arrays((j[i_from], i[i_to]), np.int64),
                "current_third": self._concat_plan_arrays((i[i_from], j[i_to]), np.int64),
                "current_y_self": self._concat_plan_arrays((yff[pos[i_from]], ytt[pos[i_to]]), np.complex128),
                "current_y_mutual": self._concat_plan_arrays((yft[pos[i_from]], ytf[pos[i_to]]), np.complex128),
                "current_y_third": np.zeros(np.count_nonzero(i_from) + np.count_nonzero(i_to), dtype=np.complex128),
            }

        def build_three_winding_rows(device_pos):
            rows = row[(code == DEVICE_TYPE_ACThreeWindingTransformer) & handled_mask]
            pos = device_pos[rows]
            row_kind = kind[rows]
            terminal_pos = (
                self._ac_three_winding_transformer_plan_i[pos],
                self._ac_three_winding_transformer_plan_j[pos],
                self._ac_three_winding_transformer_plan_k[pos],
            )
            y = self._ac_three_winding_transformer_plan_y[pos]
            terminal_specs = (
                (
                    MEAS_TYPE_V_FROM,
                    MEAS_TYPE_P_FROM,
                    MEAS_TYPE_Q_FROM,
                    MEAS_TYPE_I_FROM,
                    0,
                    1,
                    2,
                ),
                (
                    MEAS_TYPE_V_TO,
                    MEAS_TYPE_P_TO,
                    MEAS_TYPE_Q_TO,
                    MEAS_TYPE_I_TO,
                    1,
                    0,
                    2,
                ),
                (
                    MEAS_TYPE_V_THIRD,
                    MEAS_TYPE_P_THIRD,
                    MEAS_TYPE_Q_THIRD,
                    MEAS_TYPE_I_THIRD,
                    2,
                    0,
                    1,
                ),
            )
            result = {
                "voltage_rows": [],
                "voltage_pos": [],
                "power_rows": [],
                "power_is_p": [],
                "power_own": [],
                "power_other": [],
                "power_third": [],
                "power_y_self": [],
                "power_y_mutual": [],
                "power_y_third": [],
                "current_rows": [],
                "current_own": [],
                "current_other": [],
                "current_third": [],
                "current_y_self": [],
                "current_y_mutual": [],
                "current_y_third": [],
            }
            for v_code, p_code, q_code, i_code, own_idx, other_idx, third_idx in terminal_specs:
                voltage_mask = row_kind == v_code
                p_mask = row_kind == p_code
                q_mask = row_kind == q_code
                power_mask = p_mask | q_mask
                current_mask = row_kind == i_code
                result["voltage_rows"].append(rows[voltage_mask])
                result["voltage_pos"].append(terminal_pos[own_idx][voltage_mask])
                result["power_rows"].append(rows[power_mask])
                result["power_is_p"].append(p_mask[power_mask])
                result["power_own"].append(terminal_pos[own_idx][power_mask])
                result["power_other"].append(terminal_pos[other_idx][power_mask])
                result["power_third"].append(terminal_pos[third_idx][power_mask])
                result["power_y_self"].append(y[power_mask, own_idx, own_idx])
                result["power_y_mutual"].append(y[power_mask, own_idx, other_idx])
                result["power_y_third"].append(y[power_mask, own_idx, third_idx])
                result["current_rows"].append(rows[current_mask])
                result["current_own"].append(terminal_pos[own_idx][current_mask])
                result["current_other"].append(terminal_pos[other_idx][current_mask])
                result["current_third"].append(terminal_pos[third_idx][current_mask])
                result["current_y_self"].append(y[current_mask, own_idx, own_idx])
                result["current_y_mutual"].append(y[current_mask, own_idx, other_idx])
                result["current_y_third"].append(y[current_mask, own_idx, third_idx])
            dtype_by_key = {
                "power_is_p": bool,
                "power_y_self": np.complex128,
                "power_y_mutual": np.complex128,
                "power_y_third": np.complex128,
                "current_y_self": np.complex128,
                "current_y_mutual": np.complex128,
                "current_y_third": np.complex128,
            }
            return {
                key: self._concat_plan_arrays(value, dtype_by_key.get(key, np.int64))
                for key, value in result.items()
            }

        branch_plan = build_device_rows(
            DEVICE_TYPE_ACBranch,
            plan_table.device_pos,
            self._ac_branch_plan_i,
            self._ac_branch_plan_j,
            self._ac_branch_plan_yff,
            self._ac_branch_plan_yft,
            self._ac_branch_plan_ytf,
            self._ac_branch_plan_ytt,
            getattr(self, "_ac_branch_plan_current_pos", None),
        )
        transformer_plan = build_device_rows(
            DEVICE_TYPE_ACTransformer,
            plan_table.device_pos,
            self._ac_transformer_plan_i,
            self._ac_transformer_plan_j,
            self._ac_transformer_plan_yff,
            self._ac_transformer_plan_yft,
            self._ac_transformer_plan_ytf,
            self._ac_transformer_plan_ytt,
            getattr(self, "_ac_transformer_plan_current_pos", None),
        )
        three_winding_plan = build_three_winding_rows(plan_table.device_pos)
        plans = (branch_plan, transformer_plan, three_winding_plan)
        voltage_rows = self._concat_plan_arrays(tuple(plan["voltage_rows"] for plan in plans), np.int64)
        voltage_pos = self._concat_plan_arrays(tuple(plan["voltage_pos"] for plan in plans), np.int64)
        power_rows = self._concat_plan_arrays(tuple(plan["power_rows"] for plan in plans), np.int64)
        power_is_p = self._concat_plan_arrays(tuple(plan["power_is_p"] for plan in plans), bool)
        power_own = self._concat_plan_arrays(tuple(plan["power_own"] for plan in plans), np.int64)
        power_other = self._concat_plan_arrays(tuple(plan["power_other"] for plan in plans), np.int64)
        power_third = self._concat_plan_arrays(tuple(plan["power_third"] for plan in plans), np.int64)
        power_y_self = self._concat_plan_arrays(tuple(plan["power_y_self"] for plan in plans), np.complex128)
        power_y_mutual = self._concat_plan_arrays(
            tuple(plan["power_y_mutual"] for plan in plans),
            np.complex128,
        )
        power_y_third = self._concat_plan_arrays(tuple(plan["power_y_third"] for plan in plans), np.complex128)
        current_rows = self._concat_plan_arrays(tuple(plan["current_rows"] for plan in plans), np.int64)
        current_own = self._concat_plan_arrays(tuple(plan["current_own"] for plan in plans), np.int64)
        current_other = self._concat_plan_arrays(tuple(plan["current_other"] for plan in plans), np.int64)
        current_third = self._concat_plan_arrays(tuple(plan["current_third"] for plan in plans), np.int64)
        current_y_self = self._concat_plan_arrays(
            tuple(plan["current_y_self"] for plan in plans),
            np.complex128,
        )
        current_y_mutual = self._concat_plan_arrays(
            tuple(plan["current_y_mutual"] for plan in plans),
            np.complex128,
        )
        current_y_third = self._concat_plan_arrays(
            tuple(plan["current_y_third"] for plan in plans),
            np.complex128,
        )
        return {
            "handled_mask": handled_mask,
            "voltage_rows": voltage_rows,
            "voltage_pos": voltage_pos,
            "voltage_cols": self.voltage_col[voltage_pos].astype(np.int64, copy=False),
            "voltage_values": np.ones(voltage_rows.size, dtype=np.float64),
            "power_rows": power_rows,
            "power_is_p": power_is_p,
            "power_own": power_own,
            "power_other": power_other,
            "power_third": power_third,
            "power_own_angle_cols": self.angle_col[power_own].astype(np.int64, copy=False),
            "power_other_angle_cols": self.angle_col[power_other].astype(np.int64, copy=False),
            "power_third_angle_cols": self.angle_col[power_third].astype(np.int64, copy=False),
            "power_own_voltage_cols": self.voltage_col[power_own].astype(np.int64, copy=False),
            "power_other_voltage_cols": self.voltage_col[power_other].astype(np.int64, copy=False),
            "power_third_voltage_cols": self.voltage_col[power_third].astype(np.int64, copy=False),
            "power_y_self": power_y_self,
            "power_y_mutual": power_y_mutual,
            "power_y_third": power_y_third,
            "power_y_self_conj": np.conj(power_y_self),
            "power_y_mutual_conj": np.conj(power_y_mutual),
            "power_y_third_conj": np.conj(power_y_third),
            "power_has_third": bool(np.any(power_y_third != 0.0)),
            "current_rows": current_rows,
            "current_own": current_own,
            "current_other": current_other,
            "current_third": current_third,
            "current_own_angle_cols": self.angle_col[current_own].astype(np.int64, copy=False),
            "current_other_angle_cols": self.angle_col[current_other].astype(np.int64, copy=False),
            "current_third_angle_cols": self.angle_col[current_third].astype(np.int64, copy=False),
            "current_own_voltage_cols": self.voltage_col[current_own].astype(np.int64, copy=False),
            "current_other_voltage_cols": self.voltage_col[current_other].astype(np.int64, copy=False),
            "current_third_voltage_cols": self.voltage_col[current_third].astype(np.int64, copy=False),
            "current_y_self": current_y_self,
            "current_y_mutual": current_y_mutual,
            "current_y_third": current_y_third,
            "current_has_third": bool(np.any(current_y_third != 0.0)),
        }

    def _fill_branch_transformer_values_vectorized(
        self,
        values: np.ndarray,
        plan: Dict[str, np.ndarray],
        voltage: np.ndarray,
        voltage_complex: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate ACBranch/ACTransformer terminal P/Q/V/I measurements."""
        voltage_rows = plan["voltage_rows"]
        if voltage_rows.size:
            values[voltage_rows] = voltage[plan["voltage_pos"]]

        rows = plan["power_rows"]
        if rows.size:
            own = plan["power_own"]
            other = plan["power_other"]
            has_third = bool(plan.get("power_has_third", True))
            if (
                NATIVE_IS_AVAILABLE is not None
                and NATIVE_IS_AVAILABLE()
                and NATIVE_EVAL_AC_BRANCH_POWER_VALUES is not None
                and rows.size >= 256
                and NATIVE_EVAL_AC_BRANCH_POWER_VALUES(
                    values,
                    rows,
                    own,
                    other,
                    plan["power_third"] if has_third else None,
                    plan["power_is_p"],
                    plan["power_y_self"],
                    plan["power_y_mutual"],
                    plan["power_y_third"] if has_third else None,
                    voltage_complex,
                    has_third,
                )
            ):
                pass
            else:
                v_own = voltage_complex[own]
                current = (
                    plan["power_y_self"] * v_own
                    + plan["power_y_mutual"] * voltage_complex[other]
                )
                if has_third:
                    current = current + plan["power_y_third"] * voltage_complex[plan["power_third"]]
                power = v_own * np.conj(current)
                values[rows] = np.where(plan["power_is_p"], power.real, power.imag)

        rows = plan["current_rows"]
        if rows.size:
            own = plan["current_own"]
            other = plan["current_other"]
            current = (
                plan["current_y_self"] * voltage_complex[own]
                + plan["current_y_mutual"] * voltage_complex[other]
            )
            if plan.get("current_has_third", True):
                current = current + plan["current_y_third"] * voltage_complex[plan["current_third"]]
            values[rows] = np.abs(current)

        return plan["handled_mask"]

    def evaluate(
        self,
        x: np.ndarray,
        measurement_plan_tables=None,
        *,
        out: Optional[np.ndarray] = None,
        measurements: Optional[object] = None,
    ) -> np.ndarray:
        # Common public keyword; retain the original plan keyword for callers
        # that already pass compiled AC measurement plans.
        if measurements is not None:
            if measurement_plan_tables is not None:
                raise TypeError('Pass either measurements or measurement_plan_tables, not both')
            measurement_plan_tables = measurements
        measurement_plan_tables = self._measurement_plan_tables_for(measurement_plan_tables)
        vector_plans = self._vector_plans_for_measurement_plan_tables(measurement_plan_tables)
        theta, voltage = self._unpack_state(x)
        switch_current = self._switch_current_from_state(x)
        voltage_complex = self._complex_voltage(theta, voltage)
        n_meas = self._measurement_count(measurement_plan_tables)
        active_vectorized = (
            self._measurement_plan_tables_are_active(measurement_plan_tables)
            and bool(getattr(self, "active_measurements_are_vectorized", False))
        )
        if out is None:
            values = np.empty(n_meas, dtype=np.float64) if active_vectorized else np.zeros(n_meas, dtype=np.float64)
        else:
            values = out
            if not active_vectorized:
                values.fill(0.0)
        vectorized_branch_rows = self._fill_branch_transformer_values_vectorized(
            values,
            vector_plans["branch_transformer"],
            voltage,
            voltage_complex,
        )
        vectorized_zero_rows = self._fill_zero_current_values_vectorized(
            values,
            vector_plans["zero_current"],
            theta,
            voltage,
            voltage_complex,
            switch_current,
        )
        vectorized_simple_rows = self._fill_simple_values_vectorized(
            values,
            vector_plans["simple"],
            x,
            theta,
            voltage,
        )
        vectorized_generator_rows = self._fill_generator_values_vectorized(
            values,
            vector_plans["generator"],
            x,
            voltage,
        )
        vectorized_acac_rows = self._fill_acac_values_vectorized(
            values,
            vector_plans["acac"],
            x,
            voltage,
        )
        vectorized_balance_rows = self._fill_balance_values_vectorized(
            values,
            vector_plans["balance"],
            x,
            voltage_complex,
            switch_current,
        )
        if active_vectorized:
            return values
        vectorized_rows = (
            vectorized_branch_rows
            | vectorized_zero_rows
            | vectorized_simple_rows
            | vectorized_generator_rows
            | vectorized_acac_rows
            | vectorized_balance_rows
        )
        if vectorized_rows.all():
            return values
        unhandled = np.flatnonzero(~vectorized_rows)
        warnings.warn(
            f"Skipped {int(unhandled.size)} unhandled AC SE evaluate rows; string fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )
        return values

    def _zero_current_vector_plan(self, measurements: Optional[Sequence[Measurement]]) -> Dict[str, np.ndarray]:
        if measurements is None:
            active_plan = getattr(self, "_active_zero_current_vector_plan", None)
            if active_plan is not None:
                return active_plan
            plan = self._build_zero_current_vector_plan_from_table(
                self._active_measurement_plan_table("zero_current")
            )
            self._active_zero_current_vector_plan = plan
            return plan
        key = id(measurements)
        cached = self._zero_current_vector_plan_cache.get(key)
        if cached is not None and cached[0] is measurements:
            return cached[1]
        plan = self._build_zero_current_vector_plan(measurements)
        if len(self._zero_current_vector_plan_cache) > 16:
            self._zero_current_vector_plan_cache.clear()
        self._zero_current_vector_plan_cache[key] = (measurements, plan)
        return plan

    def _build_zero_current_vector_plan(self, measurements: Sequence[Measurement]) -> Dict[str, np.ndarray]:
        """Precompute ACZeroBranch/ACBreak row metadata for explicit-current states."""
        self._ensure_measurement_sequence_indexes(measurements)
        plan_table = self._measurement_plan_table(
            measurements,
            self._ac_zero_current_plan_kind_by_type_code,
        )
        return self._build_zero_current_vector_plan_from_table(plan_table)

    def _build_zero_current_vector_plan_from_table(self, plan_table: MeasurementPlanTable) -> Dict[str, np.ndarray]:
        row = plan_table.row
        code = plan_table.device_type_code
        kind = plan_table.meas_kind
        handled_mask = np.asarray(plan_table.handled, dtype=bool).copy()
        if not np.any(handled_mask):
            empty_i = np.array([], dtype=np.int64)
            empty_b = np.array([], dtype=bool)
            empty_f = np.array([], dtype=np.float64)
            empty_c = np.array([], dtype=np.complex128)
            return {
                "handled_mask": handled_mask,
                "voltage_rows": empty_i,
                "voltage_pos": empty_i,
                "power_rows": empty_i,
                "power_is_p": empty_b,
                "power_pos": empty_i,
                "power_current_idx": empty_i,
                "power_sign": empty_f,
                "power_ysh": empty_c,
                "current_rows": empty_i,
                "current_idx": empty_i,
                "current_pos": empty_i,
                "current_sign": empty_f,
                "current_ysh": empty_c,
            }

        def build_device_rows(device_code, i_array, j_array, current_pos_array, ysh_from_array=None, ysh_to_array=None):
            rows = row[(code == device_code) & handled_mask]
            pos = plan_table.device_pos[rows]
            if rows.size:
                valid_zc = current_pos_array[pos] >= 0
                if not np.all(valid_zc):
                    handled_mask[rows[~valid_zc]] = False
                    rows = rows[valid_zc]
                    pos = pos[valid_zc]
            row_kind = kind[rows]
            i = i_array[pos]
            j = j_array[pos]
            current_pos = current_pos_array[pos]
            if ysh_from_array is not None and pos.size:
                ysh_f = ysh_from_array[pos]
                ysh_t = ysh_to_array[pos]
            else:
                ysh_f = np.zeros(pos.size, dtype=np.complex128)
                ysh_t = np.zeros(pos.size, dtype=np.complex128)
            v_from = row_kind == MEAS_TYPE_V_FROM
            v_to = row_kind == MEAS_TYPE_V_TO
            p_from = row_kind == MEAS_TYPE_P_FROM
            q_from = row_kind == MEAS_TYPE_Q_FROM
            p_to = row_kind == MEAS_TYPE_P_TO
            q_to = row_kind == MEAS_TYPE_Q_TO
            i_from = row_kind == MEAS_TYPE_I_FROM
            i_to = row_kind == MEAS_TYPE_I_TO
            from_power = p_from | q_from
            to_power = p_to | q_to
            return {
                "voltage_rows": self._concat_plan_arrays((rows[v_from], rows[v_to]), np.int64),
                "voltage_pos": self._concat_plan_arrays((i[v_from], j[v_to]), np.int64),
                "power_rows": self._concat_plan_arrays((rows[from_power], rows[to_power]), np.int64),
                "power_is_p": self._concat_plan_arrays((p_from[from_power], p_to[to_power]), bool),
                "power_pos": self._concat_plan_arrays((i[from_power], j[to_power]), np.int64),
                "power_current_idx": self._concat_plan_arrays(
                    (current_pos[from_power], current_pos[to_power]),
                    np.int64,
                ),
                "power_sign": self._concat_plan_arrays(
                    (
                        np.ones(np.count_nonzero(from_power), dtype=np.float64),
                        -np.ones(np.count_nonzero(to_power), dtype=np.float64),
                    ),
                    np.float64,
                ),
                "power_ysh": self._concat_plan_arrays((ysh_f[from_power], ysh_t[to_power]), np.complex128),
                "current_rows": self._concat_plan_arrays((rows[i_from], rows[i_to]), np.int64),
                "current_idx": self._concat_plan_arrays((current_pos[i_from], current_pos[i_to]), np.int64),
                "current_pos": self._concat_plan_arrays((i[i_from], j[i_to]), np.int64),
                "current_sign": self._concat_plan_arrays(
                    (
                        np.ones(np.count_nonzero(i_from), dtype=np.float64),
                        -np.ones(np.count_nonzero(i_to), dtype=np.float64),
                    ),
                    np.float64,
                ),
                "current_ysh": self._concat_plan_arrays((ysh_f[i_from], ysh_t[i_to]), np.complex128),
                "i": i,
                "j": j,
                "kind": row_kind,
            }

        plans = [
            build_device_rows(
                DEVICE_TYPE_ACZeroBranch,
                self._ac_zero_branch_plan_i,
                self._ac_zero_branch_plan_j,
                self._ac_zero_branch_plan_current_pos,
            ),
            build_device_rows(
                DEVICE_TYPE_ACBreak,
                self._ac_break_plan_i,
                self._ac_break_plan_j,
                self._ac_break_plan_current_pos,
            ),
        ]
        if DEVICE_TYPE_ACBranch in self._ac_zero_current_plan_kind_by_type_code:
            plans.append(
                build_device_rows(
                    DEVICE_TYPE_ACBranch,
                    self._ac_branch_plan_i,
                    self._ac_branch_plan_j,
                    self._ac_branch_plan_current_pos,
                    self._ac_branch_plan_ysh_from,
                    self._ac_branch_plan_ysh_to,
                )
            )
        if DEVICE_TYPE_ACTransformer in self._ac_zero_current_plan_kind_by_type_code:
            plans.append(
                build_device_rows(
                    DEVICE_TYPE_ACTransformer,
                    self._ac_transformer_plan_i,
                    self._ac_transformer_plan_j,
                    self._ac_transformer_plan_current_pos,
                    self._ac_transformer_plan_ysh_from,
                    self._ac_transformer_plan_ysh_to,
                )
            )
        return {
            "handled_mask": handled_mask,
            "voltage_rows": self._concat_plan_arrays(tuple(p["voltage_rows"] for p in plans), np.int64),
            "voltage_pos": self._concat_plan_arrays(tuple(p["voltage_pos"] for p in plans), np.int64),
            "power_rows": self._concat_plan_arrays(tuple(p["power_rows"] for p in plans), np.int64),
            "power_is_p": self._concat_plan_arrays(tuple(p["power_is_p"] for p in plans), bool),
            "power_pos": self._concat_plan_arrays(tuple(p["power_pos"] for p in plans), np.int64),
            "power_current_idx": self._concat_plan_arrays(tuple(p["power_current_idx"] for p in plans), np.int64),
            "power_sign": self._concat_plan_arrays(tuple(p["power_sign"] for p in plans), np.float64),
            "power_ysh": self._concat_plan_arrays(tuple(p["power_ysh"] for p in plans), np.complex128),
            "current_rows": self._concat_plan_arrays(tuple(p["current_rows"] for p in plans), np.int64),
            "current_idx": self._concat_plan_arrays(tuple(p["current_idx"] for p in plans), np.int64),
            "current_pos": self._concat_plan_arrays(tuple(p["current_pos"] for p in plans), np.int64),
            "current_sign": self._concat_plan_arrays(tuple(p["current_sign"] for p in plans), np.float64),
            "current_ysh": self._concat_plan_arrays(tuple(p["current_ysh"] for p in plans), np.complex128),
        }

    def _fill_zero_current_values_vectorized(
        self,
        values: np.ndarray,
        plan: Dict[str, np.ndarray],
        theta: np.ndarray,
        voltage: np.ndarray,
        voltage_complex: np.ndarray,
        switch_current: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate ACZeroBranch/ACBreak/小阻抗支路 P/Q/V/I measurements."""
        rows = plan["voltage_rows"]
        if rows.size:
            values[rows] = voltage[plan["voltage_pos"]]

        rows = plan["power_rows"]
        if rows.size:
            pos = plan["power_pos"]
            current = plan["power_sign"] * switch_current[plan["power_current_idx"]]
            ysh = plan.get("power_ysh")
            if ysh is not None and ysh.size == rows.size and np.any(ysh != 0.0):
                current = current + ysh * voltage_complex[pos]
            power = voltage_complex[pos] * np.conj(current)
            values[rows] = np.where(plan["power_is_p"], power.real, power.imag)

        rows = plan["current_rows"]
        if rows.size:
            ysh = plan.get("current_ysh")
            if ysh is not None and ysh.size == rows.size and np.any(ysh != 0.0):
                pos = plan["current_pos"]
                term_cur = plan["current_sign"] * switch_current[plan["current_idx"]] + ysh * voltage_complex[pos]
                values[rows] = np.abs(term_cur)
            else:
                values[rows] = np.abs(switch_current[plan["current_idx"]])

        return plan["handled_mask"]

    def _fill_zero_current_jacobian_vectorized(
        self,
        H: np.ndarray,
        plan: Dict[str, np.ndarray],
        voltage: np.ndarray,
        voltage_complex: np.ndarray,
        switch_current: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill ACZeroBranch/ACBreak/小阻抗支路 Jacobian rows from explicit current states."""
        rows = plan["voltage_rows"]
        if rows.size:
            self._add_indexed_values(
                H,
                rows,
                self.voltage_col[plan["voltage_pos"]],
                np.ones(rows.size, dtype=np.float64),
            )

        rows = plan["power_rows"]
        if rows.size:
            pos = plan["power_pos"]
            current_idx = plan["power_current_idx"]
            sign = plan["power_sign"]
            current = switch_current[current_idx]
            power_series = voltage_complex[pos] * np.conj(sign * current)
            is_p = plan["power_is_p"]

            dtheta = 1j * power_series
            dvoltage = np.zeros(rows.size, dtype=np.complex128)
            valid_voltage = np.abs(voltage[pos]) > 1e-12
            dvoltage[valid_voltage] = power_series[valid_voltage] / voltage[pos][valid_voltage]
            ysh = plan.get("power_ysh")
            if ysh is not None and ysh.size == rows.size and np.any(ysh != 0.0):
                dvoltage = dvoltage + 2.0 * np.conj(ysh) * voltage[pos]
            dcurrent_re = sign * voltage_complex[pos]
            dcurrent_im = -1j * sign * voltage_complex[pos]

            self._add_indexed_values(H, rows, self.angle_col[pos], np.where(is_p, dtheta.real, dtheta.imag))
            self._add_indexed_values(H, rows, self.voltage_col[pos], np.where(is_p, dvoltage.real, dvoltage.imag))
            self._add_indexed_values(
                H,
                rows,
                self.base_switch_re + current_idx,
                np.where(is_p, dcurrent_re.real, dcurrent_re.imag),
            )
            self._add_indexed_values(
                H,
                rows,
                self.base_switch_im + current_idx,
                np.where(is_p, dcurrent_im.real, dcurrent_im.imag),
            )

        rows = plan["current_rows"]
        if rows.size:
            current_idx = plan["current_idx"]
            ysh = plan.get("current_ysh")
            has_ysh = ysh is not None and ysh.size == rows.size and np.any(ysh != 0.0)
            if has_ysh:
                pos = plan["current_pos"]
                sign = plan["current_sign"]
                vc = voltage_complex[pos]
                term_cur = sign * switch_current[current_idx] + ysh * vc
                current_abs_smooth = np.hypot(np.abs(term_cur), 1e-10)
                dcurrent_re = sign * term_cur.real / current_abs_smooth
                dcurrent_im = sign * term_cur.imag / current_abs_smooth
                self._add_indexed_values(H, rows, self.base_switch_re + current_idx, dcurrent_re)
                self._add_indexed_values(H, rows, self.base_switch_im + current_idx, dcurrent_im)
                nz = ysh != 0.0
                if np.any(nz):
                    r_nz = rows[nz]
                    p_nz = pos[nz]
                    i_nz = term_cur[nz]
                    y_nz = ysh[nz]
                    vc_nz = vc[nz]
                    abs_nz = current_abs_smooth[nz]
                    v_nz = voltage[p_nz]
                    ejth = np.divide(vc_nz, v_nz, out=np.ones_like(vc_nz), where=np.abs(v_nz) > 1e-12)
                    dth = np.real(np.conj(i_nz) * (1j * y_nz * vc_nz)) / abs_nz
                    dv = np.real(np.conj(i_nz) * (y_nz * ejth)) / abs_nz
                    self._add_indexed_values(H, r_nz, self.angle_col[p_nz], dth)
                    self._add_indexed_values(H, r_nz, self.voltage_col[p_nz], dv)
            else:
                current = switch_current[current_idx]
                current_abs = np.abs(current)
                # 开关/断路器/零阻支路低电流双曲平滑，避免 current_abs<=1e-12 雅可比突变断崖
                current_abs_smooth = np.hypot(current_abs, 1e-10)
                dcurrent_re = current.real / current_abs_smooth
                dcurrent_im = current.imag / current_abs_smooth
                self._add_indexed_values(H, rows, self.base_switch_re + current_idx, dcurrent_re)
                self._add_indexed_values(H, rows, self.base_switch_im + current_idx, dcurrent_im)

        return plan["handled_mask"]

    def _add_indexed_values(
        self,
        H: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        values: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> None:
        # SparseJacobianBuilder.add_many handles dtype coercion and cols >= 0
        # filtering. The rows>=0 case happens only for a handful of pseudo
        # rows, so we still gate on that explicitly to keep behaviour identical.
        if hasattr(H, "add_many"):
            if mask is None:
                row_mask = rows >= 0
                if row_mask.all():
                    H.add_many(rows, cols, values)
                else:
                    H.add_many(rows, cols, values, row_mask)
            else:
                row_mask = (rows >= 0) & np.asarray(mask, dtype=bool)
                H.add_many(rows, cols, values, row_mask)
            return
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if mask is None:
            mask = (rows >= 0) & (cols >= 0)
        else:
            mask = np.asarray(mask, dtype=bool) & (rows >= 0) & (cols >= 0)
        if np.any(mask):
            np.add.at(H, (rows[mask], cols[mask]), values[mask])

    def _add_indexed_value_blocks(self, H: np.ndarray, blocks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        """Append several vectorized Jacobian write blocks with one sparse/dense scatter."""
        if not blocks:
            return
        if hasattr(H, "add_many"):
            for rows, cols, values in blocks:
                rows_array = np.asarray(rows)
                if not rows_array.size:
                    continue
                row_mask = rows_array >= 0
                if np.all(row_mask):
                    H.add_many(rows, cols, values)
                else:
                    H.add_many(rows, cols, values, row_mask)
            return
        row_parts = []
        col_parts = []
        value_parts = []
        for rows, cols, values in blocks:
            rows = np.asarray(rows)
            if rows.size == 0:
                continue
            row_parts.append(rows)
            col_parts.append(np.asarray(cols))
            value_parts.append(np.asarray(values))
        if not row_parts:
            return
        if len(row_parts) == 1:
            self._add_indexed_values(H, row_parts[0], col_parts[0], value_parts[0])
            return
        self._add_indexed_values(
            H,
            np.concatenate(row_parts),
            np.concatenate(col_parts),
            np.concatenate(value_parts),
        )

    @staticmethod
    def _complex_bincount(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
        if index.size == 0:
            return np.zeros(size, dtype=np.complex128)
        return (
            np.bincount(index, weights=values.real, minlength=size)
            + 1j * np.bincount(index, weights=values.imag, minlength=size)
        )

    def _fill_branch_transformer_jacobian_vectorized(
        self,
        H: np.ndarray,
        plan: Dict[str, np.ndarray],
        theta: np.ndarray,
        voltage: np.ndarray,
        voltage_complex: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill ACBranch/ACTransformer P/Q/V/I rows to reduce Python call overhead."""
        voltage_rows = plan["voltage_rows"]
        if voltage_rows.size:
            self._add_indexed_values(
                H,
                voltage_rows,
                plan["voltage_cols"],
                plan["voltage_values"],
            )

        rows = plan["power_rows"]
        if rows.size:
            own = plan["power_own"]
            other = plan["power_other"]
            y_self_conj = plan["power_y_self_conj"]
            y_mutual_conj = plan["power_y_mutual_conj"]
            has_third = bool(plan.get("power_has_third", True))
            is_p = plan["power_is_p"]
            own_angle_cols = plan["power_own_angle_cols"]
            other_angle_cols = plan["power_other_angle_cols"]
            own_voltage_cols = plan["power_own_voltage_cols"]
            other_voltage_cols = plan["power_other_voltage_cols"]

            native_done = False
            if (
                NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN is not None
                and NATIVE_IS_AVAILABLE is not None
                and NATIVE_IS_AVAILABLE()
                and rows.size >= 256
            ):
                m_pow = int(rows.size)
                third = plan["power_third"] if has_third else None
                y_third_conj = plan["power_y_third_conj"] if has_third else None
                if has_third:
                    third_angle_cols = plan["power_third_angle_cols"]
                    third_voltage_cols = plan["power_third_voltage_cols"]
                    block_checks = (
                        (own_angle_cols, None, m_pow),
                        (other_angle_cols, None, m_pow),
                        (third_angle_cols, None, m_pow),
                        (own_voltage_cols, None, m_pow),
                        (other_voltage_cols, None, m_pow),
                        (third_voltage_cols, None, m_pow),
                    )
                else:
                    block_checks = (
                        (own_angle_cols, None, m_pow),
                        (other_angle_cols, None, m_pow),
                        (own_voltage_cols, None, m_pow),
                        (other_voltage_cols, None, m_pow),
                    )
                claimed = H.try_claim_direct_scatter(block_checks) if hasattr(H, "try_claim_direct_scatter") else None
                if claimed is not None:
                    target_buf, slots_list = claimed
                    if has_third:
                        channels = (
                            (target_buf, slots_list[0]),
                            (target_buf, slots_list[1]),
                            (target_buf, slots_list[2]),
                            (target_buf, slots_list[3]),
                            (target_buf, slots_list[4]),
                            (target_buf, slots_list[5]),
                        )
                    else:
                        channels = (
                            (target_buf, slots_list[0]),
                            (target_buf, slots_list[1]),
                            (None, None),
                            (target_buf, slots_list[2]),
                            (target_buf, slots_list[3]),
                            (None, None),
                        )
                    native_done = NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN(
                        own, other, third, is_p, y_self_conj, y_mutual_conj, y_third_conj,
                        voltage, voltage_complex, has_third, channels,
                    )
                    if not native_done and hasattr(H, "rollback_last_direct_scatter"):
                        H.rollback_last_direct_scatter()
                else:
                    v0 = np.empty(m_pow, dtype=np.float64)
                    v1 = np.empty(m_pow, dtype=np.float64)
                    v3 = np.empty(m_pow, dtype=np.float64)
                    v4 = np.empty(m_pow, dtype=np.float64)
                    v2 = np.empty(m_pow, dtype=np.float64) if has_third else None
                    v5 = np.empty(m_pow, dtype=np.float64) if has_third else None
                    channels = (
                        (v0, None),
                        (v1, None),
                        (v2, None),
                        (v3, None),
                        (v4, None),
                        (v5, None),
                    )
                    if NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN(
                        own, other, third, is_p, y_self_conj, y_mutual_conj, y_third_conj,
                        voltage, voltage_complex, has_third, channels,
                    ):
                        native_done = True
                        if has_third:
                            if hasattr(H, "add_many"):
                                H.add_many(rows, own_angle_cols, v0)
                                H.add_many(rows, other_angle_cols, v1)
                                H.add_many(rows, third_angle_cols, v2)
                                H.add_many(rows, own_voltage_cols, v3)
                                H.add_many(rows, other_voltage_cols, v4)
                                H.add_many(rows, third_voltage_cols, v5)
                            else:
                                self._add_indexed_values(H, rows, own_angle_cols, v0)
                                self._add_indexed_values(H, rows, other_angle_cols, v1)
                                self._add_indexed_values(H, rows, third_angle_cols, v2)
                                self._add_indexed_values(H, rows, own_voltage_cols, v3)
                                self._add_indexed_values(H, rows, other_voltage_cols, v4)
                                self._add_indexed_values(H, rows, third_voltage_cols, v5)
                        else:
                            if hasattr(H, "add_many"):
                                H.add_many(rows, own_angle_cols, v0)
                                H.add_many(rows, other_angle_cols, v1)
                                H.add_many(rows, own_voltage_cols, v3)
                                H.add_many(rows, other_voltage_cols, v4)
                            else:
                                self._add_indexed_values(H, rows, own_angle_cols, v0)
                                self._add_indexed_values(H, rows, other_angle_cols, v1)
                                self._add_indexed_values(H, rows, own_voltage_cols, v3)
                                self._add_indexed_values(H, rows, other_voltage_cols, v4)

            if not native_done:
                v_conj_all = np.conj(voltage_complex)
                inv_v_all = 1.0 / np.maximum(voltage, 1e-12)
                v_own = voltage_complex[own]
                off_other = y_mutual_conj * v_own * v_conj_all[other]
                if has_third:
                    third = plan["power_third"]
                    off_third = plan["power_y_third_conj"] * v_own * v_conj_all[third]
                    off = off_other + off_third
                else:
                    off = off_other
                v_own_mag = voltage[own]
                dvoltage_own = 2.0 * y_self_conj * v_own_mag + off * inv_v_all[own]
                dvoltage_other = off_other * inv_v_all[other]
                v0 = np.where(is_p, -off.imag, off.real)
                v1 = np.where(is_p, off_other.imag, -off_other.real)
                v3 = np.where(is_p, dvoltage_own.real, dvoltage_own.imag)
                v4 = np.where(is_p, dvoltage_other.real, dvoltage_other.imag)
                if has_third:
                    dvoltage_third = off_third * inv_v_all[third]
                    third_angle_cols = plan["power_third_angle_cols"]
                    third_voltage_cols = plan["power_third_voltage_cols"]
                    v2 = np.where(is_p, off_third.imag, -off_third.real)
                    v5 = np.where(is_p, dvoltage_third.real, dvoltage_third.imag)
                    if hasattr(H, "add_many"):
                        H.add_many(rows, own_angle_cols, v0)
                        H.add_many(rows, other_angle_cols, v1)
                        H.add_many(rows, third_angle_cols, v2)
                        H.add_many(rows, own_voltage_cols, v3)
                        H.add_many(rows, other_voltage_cols, v4)
                        H.add_many(rows, third_voltage_cols, v5)
                    else:
                        self._add_indexed_values(H, rows, own_angle_cols, v0)
                        self._add_indexed_values(H, rows, other_angle_cols, v1)
                        self._add_indexed_values(H, rows, third_angle_cols, v2)
                        self._add_indexed_values(H, rows, own_voltage_cols, v3)
                        self._add_indexed_values(H, rows, other_voltage_cols, v4)
                        self._add_indexed_values(H, rows, third_voltage_cols, v5)
                else:
                    if hasattr(H, "add_many"):
                        H.add_many(rows, own_angle_cols, v0)
                        H.add_many(rows, other_angle_cols, v1)
                        H.add_many(rows, own_voltage_cols, v3)
                        H.add_many(rows, other_voltage_cols, v4)
                    else:
                        self._add_indexed_values(H, rows, own_angle_cols, v0)
                        self._add_indexed_values(H, rows, other_angle_cols, v1)
                        self._add_indexed_values(H, rows, own_voltage_cols, v3)
                        self._add_indexed_values(H, rows, other_voltage_cols, v4)

        rows = plan["current_rows"]
        if rows.size:
            own = plan["current_own"]
            other = plan["current_other"]
            y_self = plan["current_y_self"]
            y_mutual = plan["current_y_mutual"]
            has_third = bool(plan.get("current_has_third", True))
            own_angle_cols = plan["current_own_angle_cols"]
            other_angle_cols = plan["current_other_angle_cols"]
            own_voltage_cols = plan["current_own_voltage_cols"]
            other_voltage_cols = plan["current_other_voltage_cols"]

            native_cur_done = False
            if (
                NATIVE_FILL_AC_BRANCH_CURRENT_JACOBIAN is not None
                and NATIVE_IS_AVAILABLE is not None
                and NATIVE_IS_AVAILABLE()
                and rows.size >= 128
            ):
                m_cur = int(rows.size)
                third = plan["current_third"] if has_third else None
                y_third = plan["current_y_third"] if has_third else None
                if has_third:
                    third_angle_cols = plan["current_third_angle_cols"]
                    third_voltage_cols = plan["current_third_voltage_cols"]
                    block_checks_c = (
                        (own_angle_cols, None, m_cur),
                        (other_angle_cols, None, m_cur),
                        (third_angle_cols, None, m_cur),
                        (own_voltage_cols, None, m_cur),
                        (other_voltage_cols, None, m_cur),
                        (third_voltage_cols, None, m_cur),
                    )
                else:
                    block_checks_c = (
                        (own_angle_cols, None, m_cur),
                        (other_angle_cols, None, m_cur),
                        (own_voltage_cols, None, m_cur),
                        (other_voltage_cols, None, m_cur),
                    )
                claimed_c = H.try_claim_direct_scatter(block_checks_c) if hasattr(H, "try_claim_direct_scatter") else None
                if claimed_c is not None:
                    target_buf_c, slots_list_c = claimed_c
                    if has_third:
                        channels_c = (
                            (target_buf_c, slots_list_c[0]),
                            (target_buf_c, slots_list_c[1]),
                            (target_buf_c, slots_list_c[2]),
                            (target_buf_c, slots_list_c[3]),
                            (target_buf_c, slots_list_c[4]),
                            (target_buf_c, slots_list_c[5]),
                        )
                    else:
                        channels_c = (
                            (target_buf_c, slots_list_c[0]),
                            (target_buf_c, slots_list_c[1]),
                            (None, None),
                            (target_buf_c, slots_list_c[2]),
                            (target_buf_c, slots_list_c[3]),
                            (None, None),
                        )
                    native_cur_done = NATIVE_FILL_AC_BRANCH_CURRENT_JACOBIAN(
                        own, other, third, y_self, y_mutual, y_third,
                        theta, voltage, voltage_complex, has_third, channels_c,
                    )
                    if not native_cur_done and hasattr(H, "rollback_last_direct_scatter"):
                        H.rollback_last_direct_scatter()
                else:
                    v0 = np.empty(m_cur, dtype=np.float64)
                    v1 = np.empty(m_cur, dtype=np.float64)
                    v3 = np.empty(m_cur, dtype=np.float64)
                    v4 = np.empty(m_cur, dtype=np.float64)
                    v2 = np.empty(m_cur, dtype=np.float64) if has_third else None
                    v5 = np.empty(m_cur, dtype=np.float64) if has_third else None
                    channels_c = ((v0, None), (v1, None), (v2, None), (v3, None), (v4, None), (v5, None))
                    if NATIVE_FILL_AC_BRANCH_CURRENT_JACOBIAN(
                        own, other, third, y_self, y_mutual, y_third,
                        theta, voltage, voltage_complex, has_third, channels_c,
                    ):
                        native_cur_done = True
                        if has_third:
                            if hasattr(H, "add_many"):
                                H.add_many(rows, own_angle_cols, v0)
                                H.add_many(rows, other_angle_cols, v1)
                                H.add_many(rows, third_angle_cols, v2)
                                H.add_many(rows, own_voltage_cols, v3)
                                H.add_many(rows, other_voltage_cols, v4)
                                H.add_many(rows, third_voltage_cols, v5)
                            else:
                                self._add_indexed_values(H, rows, own_angle_cols, v0)
                                self._add_indexed_values(H, rows, other_angle_cols, v1)
                                self._add_indexed_values(H, rows, third_angle_cols, v2)
                                self._add_indexed_values(H, rows, own_voltage_cols, v3)
                                self._add_indexed_values(H, rows, other_voltage_cols, v4)
                                self._add_indexed_values(H, rows, third_voltage_cols, v5)
                        else:
                            if hasattr(H, "add_many"):
                                H.add_many(rows, own_angle_cols, v0)
                                H.add_many(rows, other_angle_cols, v1)
                                H.add_many(rows, own_voltage_cols, v3)
                                H.add_many(rows, other_voltage_cols, v4)
                            else:
                                self._add_indexed_values(H, rows, own_angle_cols, v0)
                                self._add_indexed_values(H, rows, other_angle_cols, v1)
                                self._add_indexed_values(H, rows, own_voltage_cols, v3)
                                self._add_indexed_values(H, rows, other_voltage_cols, v4)

            if not native_cur_done:
                # 精确计算单位相量 exp(j*theta)，避免在 V < min_current_voltage 时被截断分母压扁模长导致 d|I|/dV 失真
                pos_v_mask = voltage > 1e-12
                exp_all = np.where(
                    pos_v_mask,
                    voltage_complex / np.where(pos_v_mask, voltage, 1.0),
                    np.cos(theta) + 1j * np.sin(theta),
                )
                v_own = voltage_complex[own]
                v_other = voltage_complex[other]
                exp_own = exp_all[own]
                exp_other = exp_all[other]
                current = y_self * v_own + y_mutual * v_other
                if has_third:
                    third = plan["current_third"]
                    y_third = plan["current_y_third"]
                    v_third = voltage_complex[third]
                    exp_third = exp_all[third]
                    current = current + y_third * v_third
                current_abs = np.abs(current)
                # 低电流光滑分母保护：在 |I| -> 0 锥尖附近避免硬阶跃截断与方向抖动，正常电流下相对误差 < 1e-8
                smooth_denom = np.hypot(current_abs, 1e-7)
                valid = current_abs > 1e-14
                u_conj = np.zeros_like(current, dtype=np.complex128)
                u_conj[valid] = np.conj(current[valid]) / smooth_denom[valid]

                dtheta_own = 1j * y_self * v_own
                dtheta_other = 1j * y_mutual * v_other
                dvoltage_own = y_self * exp_own
                dvoltage_other = y_mutual * exp_other
                v0 = (u_conj * dtheta_own).real
                v1 = (u_conj * dtheta_other).real
                v3 = (u_conj * dvoltage_own).real
                v4 = (u_conj * dvoltage_other).real
                if has_third:
                    dtheta_third = 1j * y_third * v_third
                    dvoltage_third = y_third * exp_third
                    third_angle_cols = plan["current_third_angle_cols"]
                    third_voltage_cols = plan["current_third_voltage_cols"]
                    v2 = (u_conj * dtheta_third).real
                    v5 = (u_conj * dvoltage_third).real
                    if hasattr(H, "add_many"):
                        H.add_many(rows, own_angle_cols, v0)
                        H.add_many(rows, other_angle_cols, v1)
                        H.add_many(rows, third_angle_cols, v2)
                        H.add_many(rows, own_voltage_cols, v3)
                        H.add_many(rows, other_voltage_cols, v4)
                        H.add_many(rows, third_voltage_cols, v5)
                    else:
                        self._add_indexed_values(H, rows, own_angle_cols, v0)
                        self._add_indexed_values(H, rows, other_angle_cols, v1)
                        self._add_indexed_values(H, rows, third_angle_cols, v2)
                        self._add_indexed_values(H, rows, own_voltage_cols, v3)
                        self._add_indexed_values(H, rows, other_voltage_cols, v4)
                        self._add_indexed_values(H, rows, third_voltage_cols, v5)
                else:
                    if hasattr(H, "add_many"):
                        H.add_many(rows, own_angle_cols, v0)
                        H.add_many(rows, other_angle_cols, v1)
                        H.add_many(rows, own_voltage_cols, v3)
                        H.add_many(rows, other_voltage_cols, v4)
                    else:
                        self._add_indexed_values(H, rows, own_angle_cols, v0)
                        self._add_indexed_values(H, rows, other_angle_cols, v1)
                        self._add_indexed_values(H, rows, own_voltage_cols, v3)
                        self._add_indexed_values(H, rows, other_voltage_cols, v4)

        return plan["handled_mask"]

    def _simple_jacobian_plan(self, measurements: Optional[Sequence[Measurement]]) -> Dict[str, np.ndarray]:
        if measurements is None:
            active_plan = getattr(self, "_active_simple_jacobian_plan", None)
            if active_plan is not None:
                return active_plan
            plan = self._build_simple_jacobian_plan_from_table(
                self._active_measurement_plan_table("simple")
            )
            self._active_simple_jacobian_plan = plan
            return plan
        key = id(measurements)
        cached = self._simple_jacobian_plan_cache.get(key)
        if cached is not None and cached[0] is measurements:
            return cached[1]

        plan = self._build_simple_jacobian_plan(measurements)
        if len(self._simple_jacobian_plan_cache) > 16:
            self._simple_jacobian_plan_cache.clear()
        self._simple_jacobian_plan_cache[key] = (measurements, plan)
        return plan

    def _build_simple_jacobian_plan(self, measurements: Sequence[Measurement]) -> Dict[str, np.ndarray]:
        self._ensure_measurement_sequence_indexes(measurements)
        plan_table = self._measurement_plan_table(
            measurements,
            self._ac_simple_plan_kind_by_type_code,
        )
        return self._build_simple_jacobian_plan_from_table(plan_table)

    def _build_simple_jacobian_plan_from_table(self, plan_table: MeasurementPlanTable) -> Dict[str, np.ndarray]:
        row = plan_table.row
        code = plan_table.device_type_code
        kind = plan_table.meas_kind
        device_pos = plan_table.device_pos
        handled = np.asarray(plan_table.handled, dtype=bool).copy()
        if not np.any(handled):
            empty_i = np.array([], dtype=np.int64)
            empty_f = np.array([], dtype=np.float64)
            return {
                "handled_mask": handled,
                "scalar_rows": empty_i,
                "scalar_cols": empty_i,
                "scalar_values": empty_f,
                "value_voltage_rows": empty_i,
                "value_voltage_pos": empty_i,
                "load_rows": empty_i,
                "load_pos": empty_i,
                "load_index": empty_i,
                "load_kind": empty_i,
                "load_p_rows": empty_i,
                "load_p_cols": empty_i,
                "load_p_ones": empty_f,
                "load_q_rows": empty_i,
                "load_q_cols": empty_i,
                "load_q_ones": empty_f,
                "load_i_rows": empty_i,
                "load_i_pos": empty_i,
                "load_i_p_cols": empty_i,
                "load_i_q_cols": empty_i,
                "load_i_v_cols": empty_i,
            }

        node_rows = row[(code == DEVICE_TYPE_ACNode) & handled]
        node_pos = self._ac_node_plan_pos[device_pos[node_rows]]
        node_kind = kind[node_rows]
        node_v = node_kind == MEAS_TYPE_V

        gen_rows = row[(code == DEVICE_TYPE_ACGenerator) & handled]
        gen_pos = self._ac_generator_plan_node_pos[device_pos[gen_rows]]

        load_rows_all = row[(code == DEVICE_TYPE_ACLoad) & handled]
        load_plan_pos = device_pos[load_rows_all]
        load_node_pos = self._ac_load_plan_node_pos[load_plan_pos]
        load_kind_all = kind[load_rows_all]
        load_v = load_kind_all == MEAS_TYPE_V_LOAD
        load_state = load_kind_all != MEAS_TYPE_V_LOAD

        value_voltage_rows = self._concat_plan_arrays((node_rows[node_v], gen_rows, load_rows_all[load_v]), np.int64)
        value_voltage_pos = self._concat_plan_arrays((node_pos[node_v], gen_pos, load_node_pos[load_v]), np.int64)

        scalar_rows = value_voltage_rows
        scalar_cols = self.voltage_col[value_voltage_pos]
        scalar_values = np.ones(value_voltage_rows.size, dtype=np.float64)
        load_rows = self._int_array(load_rows_all[load_state])
        load_device_pos = load_plan_pos[load_state]
        load_pos = self._ac_load_plan_node_pos[load_device_pos]
        load_index = self._ac_load_plan_index[load_device_pos]
        load_kind = self._int_array(load_kind_all[load_state])
        # 编译期预拆分负荷 P/Q/I 量测的静态只读行号与状态列号，消灭每步布尔掩码与 add_many 快照比对
        p_m = load_kind == MEAS_TYPE_P_LOAD
        q_m = load_kind == MEAS_TYPE_Q_LOAD
        i_m = load_kind == MEAS_TYPE_I_LOAD
        load_p_rows = self._int_array(load_rows[p_m])
        load_p_cols = self._int_array(self.base_load_p + load_index[p_m])
        load_p_ones = np.ones(load_p_rows.size, dtype=np.float64)
        load_q_rows = self._int_array(load_rows[q_m])
        load_q_cols = self._int_array(self.base_load_q + load_index[q_m])
        load_q_ones = np.ones(load_q_rows.size, dtype=np.float64)
        load_i_rows = self._int_array(load_rows[i_m])
        load_i_pos = self._int_array(load_pos[i_m])
        load_i_idx = load_index[i_m]
        load_i_p_cols = self._int_array(self.base_load_p + load_i_idx)
        load_i_q_cols = self._int_array(self.base_load_q + load_i_idx)
        load_i_v_cols = self._int_array(self.voltage_col[load_i_pos]) if load_i_pos.size else np.array([], dtype=np.int64)
        return {
            "handled_mask": handled,
            "scalar_rows": scalar_rows,
            "scalar_cols": scalar_cols,
            "scalar_values": scalar_values,
            "value_voltage_rows": value_voltage_rows,
            "value_voltage_pos": value_voltage_pos,
            "load_rows": load_rows,
            "load_pos": load_pos,
            "load_index": load_index,
            "load_kind": load_kind,
            "load_p_rows": load_p_rows,
            "load_p_cols": load_p_cols,
            "load_p_ones": load_p_ones,
            "load_q_rows": load_q_rows,
            "load_q_cols": load_q_cols,
            "load_q_ones": load_q_ones,
            "load_i_rows": load_i_rows,
            "load_i_pos": load_i_pos,
            "load_i_p_cols": load_i_p_cols,
            "load_i_q_cols": load_i_q_cols,
            "load_i_v_cols": load_i_v_cols,
        }

    def _fill_simple_values_vectorized(
        self,
        values: np.ndarray,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        theta: np.ndarray,
        voltage: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate node, load, and generator-voltage rows."""
        rows = plan["value_voltage_rows"]
        if rows.size:
            values[rows] = voltage[plan["value_voltage_pos"]]

        load_p_rows = plan.get("load_p_rows")
        if load_p_rows is not None:
            if load_p_rows.size:
                values[load_p_rows] = x[plan["load_p_cols"]]
            load_q_rows = plan["load_q_rows"]
            if load_q_rows.size:
                values[load_q_rows] = x[plan["load_q_cols"]]
            load_i_rows = plan["load_i_rows"]
            if load_i_rows.size:
                vm_i = voltage[plan["load_i_pos"]]
                p_i = x[plan["load_i_p_cols"]]
                q_i = x[plan["load_i_q_cols"]]
                valid = np.abs(vm_i) > self.min_current_voltage
                i_vals = np.zeros(load_i_rows.size, dtype=np.float64)
                if np.any(valid):
                    i_vals[valid] = np.hypot(p_i[valid], q_i[valid]) / vm_i[valid]
                values[load_i_rows] = i_vals
            return plan["handled_mask"]

        rows = plan["load_rows"]
        if rows.size:
            pos = plan["load_pos"]
            load_idx = plan["load_index"]
            vm = voltage[pos]
            kind = plan["load_kind"]
            p = np.asarray(x[self.base_load_p + load_idx], dtype=np.float64)
            q = np.asarray(x[self.base_load_q + load_idx], dtype=np.float64)
            row_values = np.zeros(rows.size, dtype=np.float64)
            p_mask = kind == MEAS_TYPE_P_LOAD
            q_mask = kind == MEAS_TYPE_Q_LOAD
            i_mask = kind == MEAS_TYPE_I_LOAD
            row_values[p_mask] = p[p_mask]
            row_values[q_mask] = q[q_mask]
            if np.any(i_mask):
                i_idx = np.flatnonzero(i_mask)
                vm_i = vm[i_idx]
                valid = np.abs(vm_i) > self.min_current_voltage
                s_abs = np.hypot(p[i_idx], q[i_idx])
                row_values[i_idx[valid]] = s_abs[valid] / vm_i[valid]
            values[rows] = row_values

        return plan["handled_mask"]

    def _fill_simple_jacobian_vectorized(
        self,
        H: np.ndarray,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        voltage: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill node/load/generator-voltage and pseudo constraint Jacobian rows."""
        if plan["scalar_rows"].size:
            self._add_indexed_values(H, plan["scalar_rows"], plan["scalar_cols"], plan["scalar_values"])

        load_p_rows = plan.get("load_p_rows")
        if load_p_rows is not None:
            if load_p_rows.size:
                self._add_indexed_values(H, load_p_rows, plan["load_p_cols"], plan["load_p_ones"])
            load_q_rows = plan["load_q_rows"]
            if load_q_rows.size:
                self._add_indexed_values(H, load_q_rows, plan["load_q_cols"], plan["load_q_ones"])
            load_i_rows = plan["load_i_rows"]
            if load_i_rows.size:
                p_i = np.asarray(x[plan["load_i_p_cols"]], dtype=np.float64)
                q_i = np.asarray(x[plan["load_i_q_cols"]], dtype=np.float64)
                vm_i = voltage[plan["load_i_pos"]]
                s_abs = np.hypot(p_i, q_i)
                s_smooth = np.hypot(s_abs, 1e-10)
                valid = (s_abs > 1e-14) & (np.abs(vm_i) > self.min_current_voltage)
                self._add_indexed_values(
                    H,
                    load_i_rows,
                    plan["load_i_p_cols"],
                    np.divide(p_i, s_smooth * vm_i, out=np.zeros_like(p_i), where=valid),
                )
                self._add_indexed_values(
                    H,
                    load_i_rows,
                    plan["load_i_q_cols"],
                    np.divide(q_i, s_smooth * vm_i, out=np.zeros_like(q_i), where=valid),
                )
                self._add_indexed_values(
                    H,
                    load_i_rows,
                    plan["load_i_v_cols"],
                    np.divide(-s_abs, vm_i * vm_i, out=np.zeros_like(s_abs), where=valid),
                )
            return plan["handled_mask"]

        rows = plan["load_rows"]
        if rows.size:
            pos = plan["load_pos"]
            load_idx = plan["load_index"]
            vm = voltage[pos]
            kind = plan["load_kind"]
            p = np.asarray(x[self.base_load_p + load_idx], dtype=np.float64)
            q = np.asarray(x[self.base_load_q + load_idx], dtype=np.float64)
            p_mask = kind == MEAS_TYPE_P_LOAD
            q_mask = kind == MEAS_TYPE_Q_LOAD
            i_mask = kind == MEAS_TYPE_I_LOAD
            if np.any(p_mask):
                self._add_indexed_values(
                    H,
                    rows[p_mask],
                    self.base_load_p + load_idx[p_mask],
                    np.ones(np.count_nonzero(p_mask), dtype=np.float64),
                )
            if np.any(q_mask):
                self._add_indexed_values(
                    H,
                    rows[q_mask],
                    self.base_load_q + load_idx[q_mask],
                    np.ones(np.count_nonzero(q_mask), dtype=np.float64),
                )
            if np.any(i_mask):
                i_rows = rows[i_mask]
                i_idx = load_idx[i_mask]
                p_i = p[i_mask]
                q_i = q[i_mask]
                vm_i = vm[i_mask]
                s_abs = np.hypot(p_i, q_i)
                s_smooth = np.hypot(s_abs, 1e-10)
                valid = (s_abs > 1e-14) & (np.abs(vm_i) > self.min_current_voltage)
                self._add_indexed_values(
                    H,
                    i_rows,
                    self.base_load_p + i_idx,
                    np.divide(p_i, s_smooth * vm_i, out=np.zeros_like(p_i), where=valid),
                )
                self._add_indexed_values(
                    H,
                    i_rows,
                    self.base_load_q + i_idx,
                    np.divide(q_i, s_smooth * vm_i, out=np.zeros_like(q_i), where=valid),
                )
                self._add_indexed_values(
                    H,
                    i_rows,
                    self.voltage_col[pos[i_mask]],
                    np.divide(-s_abs, vm_i * vm_i, out=np.zeros_like(s_abs), where=valid),
                )

        return plan["handled_mask"]

    def _balance_measurement_plan(self, measurements: Optional[Sequence[Measurement]]) -> Dict[str, np.ndarray]:
        if measurements is None:
            active_plan = getattr(self, "_active_balance_measurement_plan", None)
            if active_plan is not None:
                return active_plan
            plan = self._build_balance_measurement_plan_from_table(
                self._active_measurement_plan_table("balance")
            )
            self._active_balance_measurement_plan = plan
            return plan
        key = id(measurements)
        cached = self._balance_measurement_plan_cache.get(key)
        if cached is not None and cached[0] is measurements:
            return cached[1]

        plan = self._build_balance_measurement_plan(measurements)
        if len(self._balance_measurement_plan_cache) > 16:
            self._balance_measurement_plan_cache.clear()
        self._balance_measurement_plan_cache[key] = (measurements, plan)
        return plan

    def _balance_y_arrays(self, pos: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos_array = np.asarray(pos, dtype=np.int64)
        if pos_array.size == 0:
            return (
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.complex128),
            )
        if issparse(getattr(self, "Y", None)):
            y_csr = self.Y.tocsr()
            indptr = y_csr.indptr
            if (
                pos_array[0] >= 0
                and pos_array[-1] + 1 < indptr.size
                and (pos_array.size == 1 or np.all(pos_array[1:] == pos_array[:-1] + 1))
            ):
                first = int(pos_array[0])
                last = int(pos_array[-1])
                row_indptr = indptr[first : last + 2]
                counts = np.diff(row_indptr).astype(np.int64, copy=False)
                total = int(counts.sum())
                if total == 0:
                    return (
                        np.array([], dtype=np.int32),
                        np.array([], dtype=np.int32),
                        np.array([], dtype=np.int64),
                        np.array([], dtype=np.complex128),
                    )
                start = int(row_indptr[0])
                end = int(row_indptr[-1])
                y_balance = np.repeat(np.arange(pos_array.size, dtype=np.int32), counts)
                y_nodes = y_csr.indices[start:end].astype(np.int32, copy=False)
                return (
                    y_balance,
                    y_nodes,
                    y_nodes.astype(np.int64, copy=False),
                    np.conj(y_csr.data[start:end]).astype(np.complex128, copy=False),
                )
        if issparse(self.Y) and getattr(self, "_y_row_nodes", None) is None:
            y_indptr = self.Y.indptr
            y_indices = self.Y.indices
            y_data_conj = getattr(self, "_y_data_conj", None)
            if y_data_conj is None:
                y_data_conj = np.conj(self.Y.data).astype(np.complex128, copy=False)
                self._y_data_conj = y_data_conj
            pos_intp = pos_array.astype(np.intp, copy=False)
            starts = y_indptr[pos_intp]
            ends = y_indptr[pos_intp + 1]
            counts = (ends - starts).astype(np.int64, copy=False)
            total = int(counts.sum())
            if total == 0:
                return (
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int64),
                    np.array([], dtype=np.complex128),
                )
            y_balance = np.repeat(np.arange(pos_array.size, dtype=np.int32), counts)
            y_nodes = np.empty(total, dtype=np.int32)
            y_conj = np.empty(total, dtype=np.complex128)
            offset = 0
            for s, e in zip(starts.tolist(), ends.tolist()):
                cnt = e - s
                if cnt <= 0:
                    continue
                nxt = offset + cnt
                y_nodes[offset:nxt] = y_indices[s:e]
                y_conj[offset:nxt] = y_data_conj[s:e]
                offset = nxt
            return y_balance, y_nodes, y_nodes.astype(np.int64, copy=False), y_conj

        counts = np.fromiter(
            (int(self._y_row_nodes[int(node_pos)].size) for node_pos in pos_array),
            dtype=np.int64,
            count=pos_array.size,
        )
        total = int(counts.sum())
        if total == 0:
            return (
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.complex128),
            )
        y_balance = np.repeat(np.arange(pos_array.size, dtype=np.int32), counts)
        y_nodes = np.empty(total, dtype=np.int32)
        y_conj = np.empty(total, dtype=np.complex128)
        offset = 0
        for node_pos, count in zip(pos_array, counts):
            count = int(count)
            if count == 0:
                continue
            end = offset + count
            y_nodes[offset:end] = self._y_row_nodes[int(node_pos)].astype(np.int32, copy=False)
            y_conj[offset:end] = self._y_row_y_conj[int(node_pos)].astype(np.complex128, copy=False)
            offset = end
        return y_balance, y_nodes, y_nodes.astype(np.int64, copy=False), y_conj

    def _build_balance_measurement_plan(self, measurements: Sequence[Measurement]) -> Dict[str, np.ndarray]:
        """Build the balance plan from a measurement sequence or table-backed active view."""
        self._ensure_measurement_plan_lookup_arrays()
        self._ensure_measurement_sequence_indexes(measurements)
        plan_table = self._measurement_plan_table(
            measurements,
            getattr(
                self,
                "_ac_balance_plan_kind_by_type_code",
                {DEVICE_TYPE_ACPowerBalance: _AC_BALANCE_MEAS_TYPE_LOOKUP},
            ),
        )
        plan = self._build_balance_measurement_plan_from_table(plan_table)
        if measurements is None:
            self._active_balance_measurement_plan = plan
        return plan

    def _build_balance_measurement_plan_from_table(self, plan_table: MeasurementPlanTable) -> Dict[str, np.ndarray]:
        """Build the balance plan from a precomputed measurement plan table."""
        rows = plan_table.row[
            (plan_table.device_type_code == DEVICE_TYPE_ACPowerBalance) & plan_table.handled
        ]
        if rows.size == 0:
            empty_i = np.array([], dtype=np.int64)
            empty_i32 = np.array([], dtype=np.int32)
            empty_c = np.array([], dtype=np.complex128)
            p_row_by_pos = np.empty(len(getattr(self, "nodes", ())), dtype=np.int32)
            q_row_by_pos = np.empty(len(getattr(self, "nodes", ())), dtype=np.int32)
            p_row_by_pos.fill(-1)
            q_row_by_pos.fill(-1)
            return {
                "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
                "rows": empty_i,
                "pos": empty_i,
                "pos_i64": empty_i,
                "kind": empty_i,
                "p_row_by_pos": p_row_by_pos,
                "q_row_by_pos": q_row_by_pos,
                "balance_pos": empty_i,
                "balance_pos_i64": empty_i,
                "y_balance": empty_i32,
                "y_nodes": empty_i32,
                "y_nodes_i64": empty_i,
                "y_conj": empty_c,
                "y_pos": empty_i,
                "p_rows_for_balance": empty_i32,
                "q_rows_for_balance": empty_i32,
                "balance_angle_cols": empty_i,
                "balance_voltage_cols": empty_i,
                "off_mask": np.array([], dtype=bool),
                "off_balance": empty_i32,
                "off_nodes_i64": empty_i,
                "off_y_pos": empty_i,
                "off_y_conj": empty_c,
                "off_theta_cols": empty_i,
                "off_voltage_cols": empty_i,
                "off_theta_p_rows": empty_i32,
                "off_theta_q_rows": empty_i32,
                "y_bal_ptr": None,
                "y_off_idx": empty_i32,
                "has_off": False,
                "off_theta_p_mask": None,
                "off_theta_q_mask": None,
                "balance_p_mask": None,
                "balance_q_mask": None,
                "switch_p_rows": empty_i32,
                "switch_q_rows": empty_i32,
                "switch_angle_cols": empty_i,
                "switch_voltage_cols": empty_i,
                "switch_re_cols": empty_i,
                "switch_im_cols": empty_i,
                "gen_p_rows": empty_i32,
                "gen_q_rows": empty_i32,
                "gen_p_cols": empty_i,
                "gen_q_cols": empty_i,
                "load_p_rows": empty_i32,
                "load_q_rows": empty_i32,
                "load_p_cols": empty_i,
                "load_q_cols": empty_i,
                "shunt_q_rows": empty_i32,
                "shunt_q_cols": empty_i,
                "acac_p_from_rows": empty_i32,
                "acac_q_from_rows": empty_i32,
                "acac_p_to_rows": empty_i32,
                "acac_q_to_rows": empty_i32,
                "acac_p_from_cols": empty_i,
                "acac_q_from_cols": empty_i,
                "acac_p_to_cols": empty_i,
                "acac_q_to_cols": empty_i,
            }
        device_pos = plan_table.device_pos[rows]
        pos = self._ac_node_plan_pos[device_pos]
        kind = plan_table.meas_kind[rows]
        p_row_by_pos = np.empty(self.n_nodes, dtype=np.int32)
        q_row_by_pos = np.empty(self.n_nodes, dtype=np.int32)
        p_row_by_pos.fill(-1)
        q_row_by_pos.fill(-1)
        dup_row_pairs: List[Tuple[int, int]] = []
        if rows.size:
            p_mask = kind == MEAS_TYPE_P_BALANCE
            q_mask = kind == MEAS_TYPE_Q_BALANCE
            p_pos_arr = pos[p_mask]
            p_rows_arr = rows[p_mask].astype(np.int32, copy=False)
            if p_pos_arr.size:
                if np.unique(p_pos_arr).size < p_pos_arr.size:
                    seen_p: Dict[int, int] = {}
                    for pp_i, rr_i in zip(p_pos_arr.tolist(), p_rows_arr.tolist()):
                        if pp_i in seen_p:
                            dup_row_pairs.append((seen_p[pp_i], rr_i))
                        else:
                            seen_p[pp_i] = rr_i
                            p_row_by_pos[pp_i] = rr_i
                else:
                    p_row_by_pos[p_pos_arr] = p_rows_arr
            q_pos_arr = pos[q_mask]
            q_rows_arr = rows[q_mask].astype(np.int32, copy=False)
            if q_pos_arr.size:
                if np.unique(q_pos_arr).size < q_pos_arr.size:
                    seen_q: Dict[int, int] = {}
                    for qp_i, rr_i in zip(q_pos_arr.tolist(), q_rows_arr.tolist()):
                        if qp_i in seen_q:
                            dup_row_pairs.append((seen_q[qp_i], rr_i))
                        else:
                            seen_q[qp_i] = rr_i
                            q_row_by_pos[qp_i] = rr_i
                else:
                    q_row_by_pos[q_pos_arr] = q_rows_arr

        balance_pos = np.flatnonzero((p_row_by_pos >= 0) | (q_row_by_pos >= 0)).astype(np.int64, copy=False)
        y_balance, y_nodes, y_nodes_i64, y_conj = self._balance_y_arrays(balance_pos)
        p_rows_for_balance = p_row_by_pos[balance_pos] if balance_pos.size else np.asarray([], dtype=np.int32)
        q_rows_for_balance = q_row_by_pos[balance_pos] if balance_pos.size else np.asarray([], dtype=np.int32)
        y_pos = balance_pos[y_balance] if y_balance.size else np.asarray([], dtype=np.int64)
        off_mask = y_nodes_i64 != y_pos if y_balance.size else np.asarray([], dtype=bool)
        off_balance = y_balance[off_mask] if off_mask.size else np.asarray([], dtype=np.int32)
        off_nodes_i64 = y_nodes_i64[off_mask] if off_mask.size else np.asarray([], dtype=np.int64)
        off_y_pos = y_pos[off_mask] if off_mask.size else np.asarray([], dtype=np.int64)
        off_y_conj = y_conj[off_mask] if off_mask.size else np.asarray([], dtype=np.complex128)
        angle_col = np.asarray(
            getattr(self, "angle_col", np.arange(int(getattr(self, "n_nodes", 0)), dtype=np.int64)),
            dtype=np.int64,
        )
        voltage_col = np.asarray(
            getattr(self, "voltage_col", np.arange(int(getattr(self, "n_nodes", 0)), dtype=np.int64)),
            dtype=np.int64,
        )
        def state_cols_for(cols: np.ndarray, positions: np.ndarray) -> np.ndarray:
            positions = np.asarray(positions, dtype=np.int64)
            out = np.empty(positions.size, dtype=np.int64)
            out.fill(-1)
            valid = (positions >= 0) & (positions < int(cols.size))
            if np.any(valid):
                out[valid] = cols[positions[valid].astype(np.intp, copy=False)]
            return out

        if int(getattr(self, "n_switch_current", 0)):
            switch_end_pos = self.switch_balance_end_pos
            switch_end_current_idx = self.switch_balance_end_current_idx
            switch_p_rows = p_row_by_pos[switch_end_pos]
            switch_q_rows = q_row_by_pos[switch_end_pos]
            switch_angle_cols = angle_col[switch_end_pos].astype(np.int64, copy=False)
            switch_voltage_cols = voltage_col[switch_end_pos].astype(np.int64, copy=False)
            switch_re_cols = (self.base_switch_re + switch_end_current_idx).astype(np.int64, copy=False)
            switch_im_cols = (self.base_switch_im + switch_end_current_idx).astype(np.int64, copy=False)
        else:
            switch_p_rows = switch_q_rows = np.asarray([], dtype=np.int32)
            switch_angle_cols = switch_voltage_cols = switch_re_cols = switch_im_cols = np.asarray([], dtype=np.int64)

        if int(getattr(self, "n_generator_power", 0)):
            gen_idx = self.generator_power_idx_array
            gen_node_pos = np.asarray(self._ac_generator_power_node_pos, dtype=np.int64)
            gen_p_rows = p_row_by_pos[gen_node_pos]
            gen_q_rows = q_row_by_pos[gen_node_pos]
            gen_p_cols = (self.base_gen_p + gen_idx).astype(np.int64, copy=False)
            gen_q_cols = (self.base_gen_q + gen_idx).astype(np.int64, copy=False)
        else:
            gen_p_rows = gen_q_rows = np.asarray([], dtype=np.int32)
            gen_p_cols = gen_q_cols = np.asarray([], dtype=np.int64)

        if int(getattr(self, "n_load_power", 0)):
            load_idx = self.load_power_idx_array
            load_node_pos = np.asarray(self._ac_load_power_node_pos, dtype=np.int64)
            load_p_rows = p_row_by_pos[load_node_pos]
            load_q_rows = q_row_by_pos[load_node_pos]
            load_p_cols = (self.base_load_p + load_idx).astype(np.int64, copy=False)
            load_q_cols = (self.base_load_q + load_idx).astype(np.int64, copy=False)
        else:
            load_p_rows = load_q_rows = np.asarray([], dtype=np.int32)
            load_p_cols = load_q_cols = np.asarray([], dtype=np.int64)

        if int(getattr(self, "n_shunt_q", 0)):
            shunt_q_rows = q_row_by_pos[self.shunt_q_pos_array]
            shunt_q_cols = (self.base_shunt_q + self.shunt_q_idx_array).astype(np.int64, copy=False)
        else:
            shunt_q_rows = np.asarray([], dtype=np.int32)
            shunt_q_cols = np.asarray([], dtype=np.int64)

        if int(getattr(self, "n_acac_power", 0)):
            acac_idx = self.acac_power_idx_array
            acac_i_pos = np.asarray(self._ac_acac_power_i_pos, dtype=np.int64)
            acac_j_pos = np.asarray(self._ac_acac_power_j_pos, dtype=np.int64)
            acac_p_from_rows = p_row_by_pos[acac_i_pos]
            acac_q_from_rows = q_row_by_pos[acac_i_pos]
            acac_p_to_rows = p_row_by_pos[acac_j_pos]
            acac_q_to_rows = q_row_by_pos[acac_j_pos]
            acac_p_from_cols = (self.base_acac_p_from + acac_idx).astype(np.int64, copy=False)
            acac_q_from_cols = (self.base_acac_q_from + acac_idx).astype(np.int64, copy=False)
            acac_p_to_cols = (self.base_acac_p_to + acac_idx).astype(np.int64, copy=False)
            acac_q_to_cols = (self.base_acac_q_to + acac_idx).astype(np.int64, copy=False)
        else:
            acac_p_from_rows = acac_q_from_rows = acac_p_to_rows = acac_q_to_rows = np.asarray([], dtype=np.int32)
            acac_p_from_cols = acac_q_from_cols = acac_p_to_cols = acac_q_to_cols = np.asarray([], dtype=np.int64)

        off_theta_p_rows = p_rows_for_balance[off_balance] if off_balance.size else np.asarray([], dtype=np.int32)
        off_theta_q_rows = q_rows_for_balance[off_balance] if off_balance.size else np.asarray([], dtype=np.int32)
        has_off = bool(off_balance.size > 0)
        # 预计算平衡节点级 CSR 指针与非对角槽位索引，供 OpenMP 原生平衡雅可比核零锁并行计算
        y_bal_ptr = None
        if y_balance.size > 0 and balance_pos.size > 0:
            if y_balance.size <= 1 or bool(np.all(y_balance[1:] >= y_balance[:-1])):
                counts_yb = np.bincount(y_balance, minlength=int(balance_pos.size))
                y_bal_ptr = np.empty(int(balance_pos.size) + 1, dtype=np.int64)
                y_bal_ptr[0] = 0
                np.cumsum(counts_yb, dtype=np.int64, out=y_bal_ptr[1:])
        y_off_idx = np.full(int(y_balance.size), -1, dtype=np.int32)
        if has_off:
            y_off_idx[off_mask] = np.arange(int(off_balance.size), dtype=np.int32)
        off_theta_p_mask = None if (off_theta_p_rows.size == 0 or bool(np.all(off_theta_p_rows >= 0))) else (off_theta_p_rows >= 0)
        off_theta_q_mask = None if (off_theta_q_rows.size == 0 or bool(np.all(off_theta_q_rows >= 0))) else (off_theta_q_rows >= 0)
        balance_p_mask = None if (p_rows_for_balance.size == 0 or bool(np.all(p_rows_for_balance >= 0))) else (p_rows_for_balance >= 0)
        balance_q_mask = None if (q_rows_for_balance.size == 0 or bool(np.all(q_rows_for_balance >= 0))) else (q_rows_for_balance >= 0)

        plan = {
            "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
            "rows": self._int_array(rows),
            "pos": self._int_array(pos),
            "pos_i64": np.asarray(pos, dtype=np.int64),
            "kind": self._int_array(kind),
            "p_row_by_pos": p_row_by_pos,
            "q_row_by_pos": q_row_by_pos,
            "balance_pos": balance_pos,
            "balance_pos_i64": np.asarray(balance_pos, dtype=np.int64),
            "y_balance": y_balance,
            "y_nodes": y_nodes,
            "y_nodes_i64": y_nodes_i64,
            "y_conj": y_conj,
            "y_pos": y_pos,
            "y_bal_ptr": y_bal_ptr,
            "y_off_idx": y_off_idx,
            "has_off": has_off,
            "p_rows_for_balance": p_rows_for_balance,
            "q_rows_for_balance": q_rows_for_balance,
            "balance_angle_cols": state_cols_for(angle_col, balance_pos),
            "balance_voltage_cols": state_cols_for(voltage_col, balance_pos),
            "off_mask": off_mask,
            "off_balance": off_balance,
            "off_nodes_i64": off_nodes_i64,
            "off_y_pos": off_y_pos,
            "off_y_conj": off_y_conj,
            "off_theta_cols": state_cols_for(angle_col, off_nodes_i64),
            "off_voltage_cols": state_cols_for(voltage_col, off_nodes_i64),
            "off_theta_p_rows": off_theta_p_rows,
            "off_theta_q_rows": off_theta_q_rows,
            "off_theta_p_mask": off_theta_p_mask,
            "off_theta_q_mask": off_theta_q_mask,
            "balance_p_mask": balance_p_mask,
            "balance_q_mask": balance_q_mask,
            "switch_p_rows": switch_p_rows,
            "switch_q_rows": switch_q_rows,
            "switch_angle_cols": switch_angle_cols,
            "switch_voltage_cols": switch_voltage_cols,
            "switch_re_cols": switch_re_cols,
            "switch_im_cols": switch_im_cols,
            "gen_p_rows": gen_p_rows,
            "gen_q_rows": gen_q_rows,
            "gen_p_cols": gen_p_cols,
            "gen_q_cols": gen_q_cols,
            "load_p_rows": load_p_rows,
            "load_q_rows": load_q_rows,
            "load_p_cols": load_p_cols,
            "load_q_cols": load_q_cols,
            "shunt_q_rows": shunt_q_rows,
            "shunt_q_cols": shunt_q_cols,
            "acac_p_from_rows": acac_p_from_rows,
            "acac_q_from_rows": acac_q_from_rows,
            "acac_p_to_rows": acac_p_to_rows,
            "acac_q_to_rows": acac_q_to_rows,
            "acac_p_from_cols": acac_p_from_cols,
            "acac_q_from_cols": acac_q_from_cols,
            "acac_p_to_cols": acac_p_to_cols,
            "acac_q_to_cols": acac_q_to_cols,
            "dup_row_pairs": dup_row_pairs,
        }
        return plan

    def _fill_balance_values_vectorized(
        self,
        values: np.ndarray,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        voltage_complex: np.ndarray,
        switch_current: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate nodal P/Q power-balance mismatch rows."""
        rows = plan["rows"]
        if rows.size == 0:
            return plan["handled_mask"]
        p_balance, q_balance = self._power_balance_totals(x, voltage_complex, switch_current)
        pos = plan["pos"]
        values[rows] = np.where(plan["kind"] == MEAS_TYPE_P_BALANCE, p_balance[pos], q_balance[pos])
        return plan["handled_mask"]

    def _fill_balance_jacobian_vectorized(
        self,
        H: np.ndarray,
        plan: Dict[str, np.ndarray],
        theta: np.ndarray,
        voltage: np.ndarray,
        voltage_complex: np.ndarray,
        switch_current: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill sparse nodal balance derivatives for network, switch and P/Q states."""
        rows = plan["rows"]
        if rows.size == 0:
            return plan["handled_mask"]

        pos = plan["pos_i64"]
        balance_pos = np.asarray(plan.get("balance_pos_i64", pos), dtype=np.int64)
        p_rows_for_balance = plan["p_rows_for_balance"]
        q_rows_for_balance = plan["q_rows_for_balance"]

        y_balance = plan["y_balance"]
        y_bal_ptr = plan.get("y_bal_ptr")
        native_bal_done = False
        if (
            NATIVE_FILL_AC_BALANCE_JACOBIAN is not None
            and NATIVE_IS_AVAILABLE is not None
            and NATIVE_IS_AVAILABLE()
            and y_bal_ptr is not None
            and y_balance.size > 0
            and balance_pos.size >= 128
        ):
            has_off = bool(plan.get("has_off", False))
            n_bal = int(balance_pos.size)
            n_off = int(plan["off_balance"].size) if has_off else 0
            bal_angle_cols = plan["balance_angle_cols"]
            bal_voltage_cols = plan["balance_voltage_cols"]
            bal_p_mask = plan.get("balance_p_mask")
            bal_q_mask = plan.get("balance_q_mask")
            if has_off:
                off_theta_cols = plan["off_theta_cols"]
                off_voltage_cols = plan["off_voltage_cols"]
                off_theta_p_rows = plan["off_theta_p_rows"]
                off_theta_q_rows = plan["off_theta_q_rows"]
                off_p_mask = plan.get("off_theta_p_mask")
                off_q_mask = plan.get("off_theta_q_mask")
                block_checks = (
                    (off_theta_cols, off_p_mask, n_off),
                    (off_theta_cols, off_q_mask, n_off),
                    (off_voltage_cols, off_p_mask, n_off),
                    (off_voltage_cols, off_q_mask, n_off),
                    (bal_angle_cols, bal_p_mask, n_bal),
                    (bal_angle_cols, bal_q_mask, n_bal),
                    (bal_voltage_cols, bal_p_mask, n_bal),
                    (bal_voltage_cols, bal_q_mask, n_bal),
                )
            else:
                block_checks = (
                    (bal_angle_cols, bal_p_mask, n_bal),
                    (bal_angle_cols, bal_q_mask, n_bal),
                    (bal_voltage_cols, bal_p_mask, n_bal),
                    (bal_voltage_cols, bal_q_mask, n_bal),
                )
            claimed = H.try_claim_direct_scatter(block_checks) if hasattr(H, "try_claim_direct_scatter") else None
            if claimed is not None:
                target_buf, slots_list = claimed
                if has_off:
                    channels = (
                        (target_buf, slots_list[0]),
                        (target_buf, slots_list[1]),
                        (target_buf, slots_list[2]),
                        (target_buf, slots_list[3]),
                        (target_buf, slots_list[4]),
                        (target_buf, slots_list[5]),
                        (target_buf, slots_list[6]),
                        (target_buf, slots_list[7]),
                    )
                else:
                    channels = (
                        (None, None),
                        (None, None),
                        (None, None),
                        (None, None),
                        (target_buf, slots_list[0]),
                        (target_buf, slots_list[1]),
                        (target_buf, slots_list[2]),
                        (target_buf, slots_list[3]),
                    )
                native_bal_done = NATIVE_FILL_AC_BALANCE_JACOBIAN(
                    balance_pos,
                    y_bal_ptr,
                    plan["y_nodes_i64"],
                    plan["y_pos"],
                    plan["y_conj"],
                    plan["y_off_idx"],
                    self._y_row_diag_conj,
                    voltage,
                    voltage_complex,
                    n_off,
                    channels,
                )
                if not native_bal_done and hasattr(H, "rollback_last_direct_scatter"):
                    H.rollback_last_direct_scatter()
            else:
                off_tp = np.empty(n_off, dtype=np.float64) if has_off else None
                off_tq = np.empty(n_off, dtype=np.float64) if has_off else None
                off_vp = np.empty(n_off, dtype=np.float64) if has_off else None
                off_vq = np.empty(n_off, dtype=np.float64) if has_off else None
                own_tp = np.empty(n_bal, dtype=np.float64)
                own_tq = np.empty(n_bal, dtype=np.float64)
                own_vp = np.empty(n_bal, dtype=np.float64)
                own_vq = np.empty(n_bal, dtype=np.float64)
                channels = (
                    (off_tp, None),
                    (off_tq, None),
                    (off_vp, None),
                    (off_vq, None),
                    (own_tp, None),
                    (own_tq, None),
                    (own_vp, None),
                    (own_vq, None),
                )
                if NATIVE_FILL_AC_BALANCE_JACOBIAN(
                    balance_pos,
                    y_bal_ptr,
                    plan["y_nodes_i64"],
                    plan["y_pos"],
                    plan["y_conj"],
                    plan["y_off_idx"],
                    self._y_row_diag_conj,
                    voltage,
                    voltage_complex,
                    n_off,
                    channels,
                ):
                    native_bal_done = True
                    if hasattr(H, "add_many"):
                        if has_off:
                            H.add_many(off_theta_p_rows, off_theta_cols, off_tp, off_p_mask)
                            H.add_many(off_theta_q_rows, off_theta_cols, off_tq, off_q_mask)
                            H.add_many(off_theta_p_rows, off_voltage_cols, off_vp, off_p_mask)
                            H.add_many(off_theta_q_rows, off_voltage_cols, off_vq, off_q_mask)
                        H.add_many(p_rows_for_balance, bal_angle_cols, own_tp, bal_p_mask)
                        H.add_many(q_rows_for_balance, bal_angle_cols, own_tq, bal_q_mask)
                        H.add_many(p_rows_for_balance, bal_voltage_cols, own_vp, bal_p_mask)
                        H.add_many(q_rows_for_balance, bal_voltage_cols, own_vq, bal_q_mask)
                    else:
                        if has_off:
                            self._add_indexed_value_blocks(
                                H,
                                (
                                    (off_theta_p_rows, off_theta_cols, off_tp),
                                    (off_theta_q_rows, off_theta_cols, off_tq),
                                    (off_theta_p_rows, off_voltage_cols, off_vp),
                                    (off_theta_q_rows, off_voltage_cols, off_vq),
                                ),
                            )
                        self._add_indexed_value_blocks(
                            H,
                            (
                                (p_rows_for_balance, bal_angle_cols, own_tp),
                                (q_rows_for_balance, bal_angle_cols, own_tq),
                                (p_rows_for_balance, bal_voltage_cols, own_vp),
                                (q_rows_for_balance, bal_voltage_cols, own_vq),
                            ),
                        )

        if not native_bal_done:
            if y_balance.size:
                y_nodes = plan["y_nodes_i64"]
                y_conj = plan["y_conj"]
                y_pos = plan["y_pos"]
                # 直接复用 voltage_complex 避免全网 20 万非零导纳元重复计算复指数 exp(1j*(theta_i - theta_k))
                inv_v_all = 1.0 / np.maximum(voltage, 1e-12)
                v_unit_all = voltage_complex * inv_v_all
                v_conj_all = np.conj(voltage_complex)
                y_voltage_term = y_conj * v_unit_all[y_pos] * v_conj_all[y_nodes]
                term = y_voltage_term * voltage[y_pos]

                off_sum = np.zeros(balance_pos.size, dtype=np.complex128)
                off_mask = plan["off_mask"]
                if off_mask.size and np.any(off_mask):
                    off_balance = plan["off_balance"]
                    off_term = term[off_mask]
                    off_sum = self._complex_bincount(off_balance, off_term, balance_pos.size)

                    theta_values = -1j * off_term
                    theta_cols = plan["off_theta_cols"]
                    theta_p_rows = plan["off_theta_p_rows"]
                    theta_q_rows = plan["off_theta_q_rows"]

                    voltage_values = off_term * inv_v_all[y_nodes[off_mask]]
                    voltage_cols = plan["off_voltage_cols"]
                    self._add_indexed_value_blocks(
                        H,
                        (
                            (
                                theta_p_rows,
                                theta_cols,
                                theta_values.real,
                            ),
                            (
                                theta_q_rows,
                                theta_cols,
                                theta_values.imag,
                            ),
                            (
                                theta_p_rows,
                                voltage_cols,
                                voltage_values.real,
                            ),
                            (
                                theta_q_rows,
                                voltage_cols,
                                voltage_values.imag,
                            ),
                        ),
                    )

                sum_all = self._complex_bincount(y_balance, y_voltage_term, balance_pos.size)
            else:
                off_sum = np.zeros(balance_pos.size, dtype=np.complex128)
                sum_all = np.zeros(balance_pos.size, dtype=np.complex128)

            own_theta_values = 1j * off_sum
            own_voltage_values = self._y_row_diag_conj[balance_pos] * voltage[balance_pos] + sum_all
            self._add_indexed_value_blocks(
                H,
                (
                    (
                        p_rows_for_balance,
                        plan["balance_angle_cols"],
                        own_theta_values.real,
                    ),
                    (
                        q_rows_for_balance,
                        plan["balance_angle_cols"],
                        own_theta_values.imag,
                    ),
                    (
                        p_rows_for_balance,
                        plan["balance_voltage_cols"],
                        own_voltage_values.real,
                    ),
                    (
                        q_rows_for_balance,
                        plan["balance_voltage_cols"],
                        own_voltage_values.imag,
                    ),
                ),
            )

        if int(getattr(self, "n_switch_current", 0)):
            end_pos = self.switch_balance_end_pos
            end_current_idx = self.switch_balance_end_current_idx
            sign = self.switch_balance_sign
            current = switch_current[end_current_idx] * sign
            s = voltage_complex[end_pos] * np.conj(current)
            dS_dtheta = 1j * s
            dS_dV = np.divide(s, voltage[end_pos], out=np.zeros_like(s), where=np.abs(voltage[end_pos]) > 1e-12)
            dS_dIr = sign * voltage_complex[end_pos]
            dS_dIi = -1j * sign * voltage_complex[end_pos]
            p_rows = plan["switch_p_rows"]
            q_rows = plan["switch_q_rows"]

            self._add_indexed_value_blocks(
                H,
                (
                    (p_rows, plan["switch_angle_cols"], dS_dtheta.real),
                    (q_rows, plan["switch_angle_cols"], dS_dtheta.imag),
                    (p_rows, plan["switch_voltage_cols"], dS_dV.real),
                    (q_rows, plan["switch_voltage_cols"], dS_dV.imag),
                    (p_rows, plan["switch_re_cols"], dS_dIr.real),
                    (q_rows, plan["switch_re_cols"], dS_dIr.imag),
                    (p_rows, plan["switch_im_cols"], dS_dIi.real),
                    (q_rows, plan["switch_im_cols"], dS_dIi.imag),
                ),
            )

        if int(getattr(self, "n_generator_power", 0)):
            self._add_indexed_value_blocks(
                H,
                (
                    (plan["gen_p_rows"], plan["gen_p_cols"], self.generator_balance_minus_ones),
                    (plan["gen_q_rows"], plan["gen_q_cols"], self.generator_balance_minus_ones),
                ),
            )

        if int(getattr(self, "n_load_power", 0)):
            self._add_indexed_value_blocks(
                H,
                (
                    (plan["load_p_rows"], plan["load_p_cols"], self.load_balance_ones),
                    (plan["load_q_rows"], plan["load_q_cols"], self.load_balance_ones),
                ),
            )

        if int(getattr(self, "n_shunt_q", 0)):
            self._add_indexed_value_blocks(
                H,
                (
                    (
                        plan["shunt_q_rows"],
                        plan["shunt_q_cols"],
                        self.shunt_balance_minus_ones,
                    ),
                ),
            )

        if int(getattr(self, "n_acac_power", 0)):
            self._add_indexed_value_blocks(
                H,
                (
                    (plan["acac_p_from_rows"], plan["acac_p_from_cols"], self.acac_balance_ones),
                    (plan["acac_q_from_rows"], plan["acac_q_from_cols"], self.acac_balance_ones),
                    (plan["acac_p_to_rows"], plan["acac_p_to_cols"], self.acac_balance_ones),
                    (plan["acac_q_to_rows"], plan["acac_q_to_cols"], self.acac_balance_ones),
                ),
            )

        return plan["handled_mask"]

    def _generator_measurement_plan(self, measurements: Optional[Sequence[Measurement]]) -> Dict[str, object]:
        if measurements is None:
            active_plan = getattr(self, "_active_generator_measurement_plan", None)
            if active_plan is not None:
                return active_plan
            plan = self._build_generator_measurement_plan_from_table(
                self._active_measurement_plan_table("generator")
            )
            self._active_generator_measurement_plan = plan
            return plan
        key = id(measurements)
        cached = self._generator_measurement_plan_cache.get(key)
        if cached is not None and cached[0] is measurements:
            return cached[1]

        plan = self._build_generator_measurement_plan(measurements)
        if len(self._generator_measurement_plan_cache) > 16:
            self._generator_measurement_plan_cache.clear()
        self._generator_measurement_plan_cache[key] = (measurements, plan)
        return plan

    def _build_generator_measurement_plan(self, measurements: Sequence[Measurement]) -> Dict[str, object]:
        self._ensure_measurement_sequence_indexes(measurements)
        plan_table = self._measurement_plan_table(
            measurements,
            self._ac_generator_plan_kind_by_type_code,
        )
        return self._build_generator_measurement_plan_from_table(plan_table)

    def _build_generator_measurement_plan_from_table(self, plan_table: MeasurementPlanTable) -> Dict[str, object]:
        rows = plan_table.row[
            (plan_table.device_type_code == DEVICE_TYPE_ACGenerator) & plan_table.handled
        ]
        if rows.size == 0:
            empty_i = np.array([], dtype=np.int64)
            return {
                "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
                "value_rows": empty_i,
                "value_kind": empty_i,
                "value_pos": empty_i,
                "value_index": empty_i,
            }
        device_pos = plan_table.device_pos[rows]
        return {
            "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
            "value_rows": self._int_array(rows),
            "value_kind": self._int_array(plan_table.meas_kind[rows]),
            "value_pos": self._ac_generator_plan_node_pos[device_pos],
            "value_index": self._ac_generator_plan_index[device_pos],
        }

    def _fill_generator_values_vectorized(
        self,
        values: np.ndarray,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        voltage: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate ACGenerator P/Q/I measurements from explicit P/Q states."""
        rows = plan["value_rows"]
        if rows.size == 0:
            return plan["handled_mask"]

        gen_idx = plan["value_index"]
        pos = plan["value_pos"]
        p = np.asarray(x[self.base_gen_p + gen_idx], dtype=np.float64)
        q = np.asarray(x[self.base_gen_q + gen_idx], dtype=np.float64)
        kind = plan["value_kind"]
        row_values = np.zeros(rows.size, dtype=np.float64)
        p_mask = kind == MEAS_TYPE_P_GEN
        q_mask = kind == MEAS_TYPE_Q_GEN
        i_mask = kind == MEAS_TYPE_I_GEN
        row_values[p_mask] = p[p_mask]
        row_values[q_mask] = q[q_mask]
        if np.any(i_mask):
            vm = voltage[pos[i_mask]]
            valid = np.abs(vm) > self.min_current_voltage
            current_values = np.zeros(np.count_nonzero(i_mask), dtype=np.float64)
            current_values[valid] = np.hypot(p[i_mask][valid], q[i_mask][valid]) / vm[valid]
            row_values[i_mask] = current_values
        values[rows] = row_values
        return plan["handled_mask"]

    def _fill_generator_jacobian_sparse(
        self,
        H,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        voltage: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill sparse generator P/Q/I rows from explicit P/Q states."""
        rows = plan["value_rows"]
        if rows.size == 0:
            return plan["handled_mask"]

        kind = plan["value_kind"]
        gen_idx = plan["value_index"]
        pos = plan["value_pos"]
        p = np.asarray(x[self.base_gen_p + gen_idx], dtype=np.float64)
        q = np.asarray(x[self.base_gen_q + gen_idx], dtype=np.float64)
        p_mask = kind == MEAS_TYPE_P_GEN
        q_mask = kind == MEAS_TYPE_Q_GEN
        i_mask = kind == MEAS_TYPE_I_GEN
        if np.any(p_mask):
            self._add_indexed_values(
                H,
                rows[p_mask],
                self.base_gen_p + gen_idx[p_mask],
                np.ones(np.count_nonzero(p_mask), dtype=np.float64),
            )
        if np.any(q_mask):
            self._add_indexed_values(
                H,
                rows[q_mask],
                self.base_gen_q + gen_idx[q_mask],
                np.ones(np.count_nonzero(q_mask), dtype=np.float64),
            )
        if np.any(i_mask):
            i_rows = rows[i_mask]
            i_idx = gen_idx[i_mask]
            vm = voltage[pos[i_mask]]
            p_i = p[i_mask]
            q_i = q[i_mask]
            s_abs = np.hypot(p_i, q_i)
            s_smooth = np.hypot(s_abs, 1e-7)
            valid = (np.abs(vm) > self.min_current_voltage) & (s_abs > 1e-14)
            self._add_indexed_values(
                H,
                i_rows,
                self.base_gen_p + i_idx,
                np.divide(p_i, s_smooth * vm, out=np.zeros_like(p_i), where=valid),
            )
            self._add_indexed_values(
                H,
                i_rows,
                self.base_gen_q + i_idx,
                np.divide(q_i, s_smooth * vm, out=np.zeros_like(q_i), where=valid),
            )
            self._add_indexed_values(
                H,
                i_rows,
                self.voltage_col[pos[i_mask]],
                np.divide(-s_abs, vm * vm, out=np.zeros_like(s_abs), where=valid),
            )

        return plan["handled_mask"]

    def _acac_measurement_plan(self, measurements: Optional[Sequence[Measurement]]) -> Dict[str, np.ndarray]:
        if measurements is None:
            active_plan = getattr(self, "_active_acac_measurement_plan", None)
            if active_plan is not None:
                return active_plan
            plan = self._build_acac_measurement_plan_from_table(
                self._active_measurement_plan_table("acac")
            )
            self._active_acac_measurement_plan = plan
            return plan
        key = id(measurements)
        cache = getattr(self, "_acac_measurement_plan_cache", {})
        cached = cache.get(key)
        if cached is not None and cached[0] is measurements:
            return cached[1]
        plan = self._build_acac_measurement_plan(measurements)
        if len(cache) > 16:
            cache.clear()
        cache[key] = (measurements, plan)
        self._acac_measurement_plan_cache = cache
        return plan

    def _build_acac_measurement_plan(self, measurements: Sequence[Measurement]) -> Dict[str, np.ndarray]:
        self._ensure_measurement_sequence_indexes(measurements)
        plan_table = self._measurement_plan_table(
            measurements,
            self._ac_acac_plan_kind_by_type_code,
        )
        return self._build_acac_measurement_plan_from_table(plan_table)

    def _build_acac_measurement_plan_from_table(self, plan_table: MeasurementPlanTable) -> Dict[str, np.ndarray]:
        rows = plan_table.row[
            (plan_table.device_type_code == DEVICE_TYPE_ACACConverter) & plan_table.handled
        ]
        if rows.size == 0:
            empty_i = np.array([], dtype=np.int64)
            return {
                "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
                "value_rows": empty_i,
                "value_kind": empty_i,
                "from_pos": empty_i,
                "to_pos": empty_i,
                "value_index": empty_i,
                "acac_pos": empty_i,
            }
        device_pos = plan_table.device_pos[rows]
        return {
            "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
            "value_rows": self._int_array(rows),
            "value_kind": self._int_array(plan_table.meas_kind[rows]),
            "from_pos": self._ac_acac_plan_i[device_pos],
            "to_pos": self._ac_acac_plan_j[device_pos],
            "value_index": self._ac_acac_plan_index[device_pos],
            "acac_pos": self._int_array(device_pos),
        }

    def _fill_acac_values_vectorized(
        self,
        values: np.ndarray,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        voltage: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate ACACConverter terminal P/Q/V/I measurements."""
        rows = plan["value_rows"]
        if rows.size == 0:
            return plan["handled_mask"]

        idx = plan["value_index"]
        from_pos = plan["from_pos"]
        to_pos = plan["to_pos"]
        kind = plan["value_kind"]
        p_from = np.asarray(x[self.base_acac_p_from + idx], dtype=np.float64)
        q_from = np.asarray(x[self.base_acac_q_from + idx], dtype=np.float64)
        p_to = np.asarray(x[self.base_acac_p_to + idx], dtype=np.float64)
        q_to = np.asarray(x[self.base_acac_q_to + idx], dtype=np.float64)
        row_values = np.zeros(rows.size, dtype=np.float64)
        row_values[kind == MEAS_TYPE_P_FROM] = p_from[kind == MEAS_TYPE_P_FROM]
        row_values[kind == MEAS_TYPE_Q_FROM] = q_from[kind == MEAS_TYPE_Q_FROM]
        row_values[kind == MEAS_TYPE_P_TO] = p_to[kind == MEAS_TYPE_P_TO]
        row_values[kind == MEAS_TYPE_Q_TO] = q_to[kind == MEAS_TYPE_Q_TO]
        from_voltage_mask = kind == MEAS_TYPE_V_FROM
        to_voltage_mask = kind == MEAS_TYPE_V_TO
        if np.any(from_voltage_mask):
            row_values[from_voltage_mask] = voltage[from_pos[from_voltage_mask]]
        if np.any(to_voltage_mask):
            row_values[to_voltage_mask] = voltage[to_pos[to_voltage_mask]]
        i_from_mask = kind == MEAS_TYPE_I_FROM
        if np.any(i_from_mask):
            vm = voltage[from_pos[i_from_mask]]
            valid = np.abs(vm) > self.min_current_voltage
            current_values = np.zeros(np.count_nonzero(i_from_mask), dtype=np.float64)
            current_values[valid] = np.hypot(p_from[i_from_mask][valid], q_from[i_from_mask][valid]) / vm[valid]
            row_values[i_from_mask] = current_values
        i_to_mask = kind == MEAS_TYPE_I_TO
        if np.any(i_to_mask):
            vm = voltage[to_pos[i_to_mask]]
            valid = np.abs(vm) > self.min_current_voltage
            current_values = np.zeros(np.count_nonzero(i_to_mask), dtype=np.float64)
            current_values[valid] = np.hypot(p_to[i_to_mask][valid], q_to[i_to_mask][valid]) / vm[valid]
            row_values[i_to_mask] = current_values
        loss_mask = kind == MEAS_TYPE_P_LOSS_BALANCE
        if np.any(loss_mask):
            acac_pos = plan.get("acac_pos")
            r1_arr = np.asarray(getattr(self, "_ac_acac_plan_r1", ()), dtype=np.float64)
            r2_arr = np.asarray(getattr(self, "_ac_acac_plan_r2", ()), dtype=np.float64)
            if acac_pos is not None and r1_arr.size > 0 and r2_arr.size > 0:
                lp = acac_pos[loss_mask]
                pf_l = p_from[loss_mask]
                qf_l = q_from[loss_mask]
                pt_l = p_to[loss_mask]
                qt_l = q_to[loss_mask]
                vf_l = voltage[from_pos[loss_mask]]
                vt_l = voltage[to_pos[loss_mask]]
                r1_l = r1_arr[lp]
                r2_l = r2_arr[lp]
                ok_f = np.abs(vf_l) > self.min_current_voltage
                ok_t = np.abs(vt_l) > self.min_current_voltage
                loss1 = np.zeros(lp.size, dtype=np.float64)
                loss2 = np.zeros(lp.size, dtype=np.float64)
                if np.any(ok_f):
                    loss1[ok_f] = r1_l[ok_f] * (pf_l[ok_f] ** 2 + qf_l[ok_f] ** 2) / (vf_l[ok_f] ** 2)
                if np.any(ok_t):
                    loss2[ok_t] = r2_l[ok_t] * (pt_l[ok_t] ** 2 + qt_l[ok_t] ** 2) / (vt_l[ok_t] ** 2)
                row_values[loss_mask] = pf_l + pt_l - loss1 - loss2
            else:
                row_values[loss_mask] = p_from[loss_mask] + p_to[loss_mask]
        values[rows] = row_values
        return plan["handled_mask"]

    def _fill_acac_jacobian_sparse(
        self,
        H,
        plan: Dict[str, np.ndarray],
        x: np.ndarray,
        voltage: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill sparse ACACConverter terminal P/Q/V/I measurement rows."""
        rows = plan["value_rows"]
        if rows.size == 0:
            return plan["handled_mask"]

        idx = plan["value_index"]
        from_pos = plan["from_pos"]
        to_pos = plan["to_pos"]
        kind = plan["value_kind"]
        p_from = np.asarray(x[self.base_acac_p_from + idx], dtype=np.float64)
        q_from = np.asarray(x[self.base_acac_q_from + idx], dtype=np.float64)
        p_to = np.asarray(x[self.base_acac_p_to + idx], dtype=np.float64)
        q_to = np.asarray(x[self.base_acac_q_to + idx], dtype=np.float64)

        for mask, col_base in (
            (kind == MEAS_TYPE_P_FROM, self.base_acac_p_from),
            (kind == MEAS_TYPE_Q_FROM, self.base_acac_q_from),
            (kind == MEAS_TYPE_P_TO, self.base_acac_p_to),
            (kind == MEAS_TYPE_Q_TO, self.base_acac_q_to),
        ):
            if np.any(mask):
                self._add_indexed_values(
                    H,
                    rows[mask],
                    col_base + idx[mask],
                    np.ones(np.count_nonzero(mask), dtype=np.float64),
                )

        v_from_mask = kind == MEAS_TYPE_V_FROM
        if np.any(v_from_mask):
            self._add_indexed_values(
                H,
                rows[v_from_mask],
                self.voltage_col[from_pos[v_from_mask]],
                np.ones(np.count_nonzero(v_from_mask), dtype=np.float64),
            )
        v_to_mask = kind == MEAS_TYPE_V_TO
        if np.any(v_to_mask):
            self._add_indexed_values(
                H,
                rows[v_to_mask],
                self.voltage_col[to_pos[v_to_mask]],
                np.ones(np.count_nonzero(v_to_mask), dtype=np.float64),
            )

        def add_current(mask: np.ndarray, p: np.ndarray, q: np.ndarray, node_pos: np.ndarray, p_col: int, q_col: int) -> None:
            if not np.any(mask):
                return
            i_rows = rows[mask]
            i_idx = idx[mask]
            vm = voltage[node_pos[mask]]
            p_i = p[mask]
            q_i = q[mask]
            s_abs = np.hypot(p_i, q_i)
            s_smooth = np.hypot(s_abs, 1e-7)
            valid = (np.abs(vm) > self.min_current_voltage) & (s_abs > 1e-14)
            self._add_indexed_values(
                H,
                i_rows,
                p_col + i_idx,
                np.divide(p_i, s_smooth * vm, out=np.zeros_like(p_i), where=valid),
            )
            self._add_indexed_values(
                H,
                i_rows,
                q_col + i_idx,
                np.divide(q_i, s_smooth * vm, out=np.zeros_like(q_i), where=valid),
            )
            self._add_indexed_values(
                H,
                i_rows,
                self.voltage_col[node_pos[mask]],
                np.divide(-s_abs, vm * vm, out=np.zeros_like(s_abs), where=valid),
            )

        add_current(
            kind == MEAS_TYPE_I_FROM,
            p_from,
            q_from,
            from_pos,
            self.base_acac_p_from,
            self.base_acac_q_from,
        )
        add_current(
            kind == MEAS_TYPE_I_TO,
            p_to,
            q_to,
            to_pos,
            self.base_acac_p_to,
            self.base_acac_q_to,
        )
        loss_mask = kind == MEAS_TYPE_P_LOSS_BALANCE
        if np.any(loss_mask):
            l_rows = rows[loss_mask]
            l_idx = idx[loss_mask]
            acac_pos = plan.get("acac_pos")
            r1_arr = np.asarray(getattr(self, "_ac_acac_plan_r1", ()), dtype=np.float64)
            r2_arr = np.asarray(getattr(self, "_ac_acac_plan_r2", ()), dtype=np.float64)
            dpf = np.ones(l_rows.size, dtype=np.float64)
            dpt = np.ones(l_rows.size, dtype=np.float64)
            dqf = np.zeros(l_rows.size, dtype=np.float64)
            dqt = np.zeros(l_rows.size, dtype=np.float64)
            dvf = np.zeros(l_rows.size, dtype=np.float64)
            dvt = np.zeros(l_rows.size, dtype=np.float64)
            if acac_pos is not None and r1_arr.size > 0 and r2_arr.size > 0:
                lp = acac_pos[loss_mask]
                pf_l = p_from[loss_mask]
                qf_l = q_from[loss_mask]
                pt_l = p_to[loss_mask]
                qt_l = q_to[loss_mask]
                vf_l = voltage[from_pos[loss_mask]]
                vt_l = voltage[to_pos[loss_mask]]
                r1_l = r1_arr[lp]
                r2_l = r2_arr[lp]
                ok_f = np.abs(vf_l) > self.min_current_voltage
                ok_t = np.abs(vt_l) > self.min_current_voltage
                if np.any(ok_f):
                    vf2 = vf_l[ok_f] * vf_l[ok_f]
                    dpf[ok_f] -= 2.0 * r1_l[ok_f] * pf_l[ok_f] / vf2
                    dqf[ok_f] -= 2.0 * r1_l[ok_f] * qf_l[ok_f] / vf2
                    dvf[ok_f] += 2.0 * r1_l[ok_f] * (pf_l[ok_f] ** 2 + qf_l[ok_f] ** 2) / (vf2 * vf_l[ok_f])
                if np.any(ok_t):
                    vt2 = vt_l[ok_t] * vt_l[ok_t]
                    dpt[ok_t] -= 2.0 * r2_l[ok_t] * pt_l[ok_t] / vt2
                    dqt[ok_t] -= 2.0 * r2_l[ok_t] * qt_l[ok_t] / vt2
                    dvt[ok_t] += 2.0 * r2_l[ok_t] * (pt_l[ok_t] ** 2 + qt_l[ok_t] ** 2) / (vt2 * vt_l[ok_t])
            self._add_indexed_values(H, l_rows, self.base_acac_p_from + l_idx, dpf)
            self._add_indexed_values(H, l_rows, self.base_acac_p_to + l_idx, dpt)
            # 固定模式 SparseJacobianBuilder 严禁依赖瞬态状态值动态跳过 chunk（平启动 P=Q=0 冻结 2 块，第 2 步变 6 块必抛 RuntimeError）
            self._add_indexed_values(H, l_rows, self.base_acac_q_from + l_idx, dqf)
            self._add_indexed_values(H, l_rows, self.base_acac_q_to + l_idx, dqt)
            self._add_indexed_values(H, l_rows, self.voltage_col[from_pos[loss_mask]], dvf)
            self._add_indexed_values(H, l_rows, self.voltage_col[to_pos[loss_mask]], dvt)
        return plan["handled_mask"]

    def _assemble_jacobian(
        self,
        x: np.ndarray,
        measurement_plan_tables=None,
        sparse: bool = False,
    ):
        """Assemble the WLS measurement Jacobian H = dh(x)/dx."""
        measurement_plan_tables = self._measurement_plan_tables_for(measurement_plan_tables)
        vector_plans = self._vector_plans_for_measurement_plan_tables(measurement_plan_tables)
        theta, voltage = self._unpack_state(x)
        switch_current = self._switch_current_from_state(x)
        voltage_complex = self._complex_voltage(theta, voltage)
        n_meas = self._measurement_count(measurement_plan_tables)
        active_plan_run = self._measurement_plan_tables_are_active(measurement_plan_tables)
        active_vectorized = active_plan_run and bool(getattr(self, "active_measurements_are_vectorized", False))
        if sparse and active_plan_run:
            H = self._jacobian_builder
            H.shape = (n_meas, self.n_state)
            H.size = H.shape[0] * H.shape[1]
            H.reset()
            obs_cache = getattr(self, "_observability_matrix_cache", None)
            if obs_cache is not None:
                obs_cache["H"] = None
        elif sparse:
            # Cache a fixed-pattern builder per `id(measurements)` so repeated
            # calls with the same measurements list (e.g. from a hybrid parent)
            # reuse the cached CSR pattern instead of rebuilding it each call.
            cache = getattr(self, "_external_jacobian_builder_cache", None)
            if cache is None:
                cache = {}
                self._external_jacobian_builder_cache = cache
            key = id(measurement_plan_tables)
            cached = cache.get(key)
            if cached is not None and cached[0] is measurement_plan_tables:
                H = cached[1]
                H.shape = (n_meas, self.n_state)
                H.size = H.shape[0] * H.shape[1]
                H.reset()
                obs_cache = getattr(self, "_observability_matrix_cache", None)
                if obs_cache is not None and obs_cache.get("H") is getattr(H, "_cached_csr_matrix", None):
                    obs_cache["H"] = None
            else:
                H = SparseJacobianBuilder((n_meas, self.n_state))
                # External plan tables (notably Hybrid's side blocks) retain
                # identity and row layout across Newton iterations.  Keep the
                # same fixed CSR pattern path as the active plan; callers that
                # replace the table receive a new builder through this cache.
                H._assume_fixed_pattern = True
                if len(cache) > 4:
                    cache.clear()
                cache[key] = (measurement_plan_tables, H)
        else:
            H = np.zeros((n_meas, self.n_state), dtype=np.float64)
        vectorized_branch_rows = self._fill_branch_transformer_jacobian_vectorized(
            H,
            vector_plans["branch_transformer"],
            theta,
            voltage,
            voltage_complex,
        )
        vectorized_simple_rows = self._fill_simple_jacobian_vectorized(
            H,
            vector_plans["simple"],
            x,
            voltage,
        )
        vectorized_zero_rows = self._fill_zero_current_jacobian_vectorized(
            H,
            vector_plans["zero_current"],
            voltage,
            voltage_complex,
            switch_current,
        )
        vectorized_generator_rows = self._fill_generator_jacobian_sparse(
            H,
            vector_plans["generator"],
            x,
            voltage,
        )
        vectorized_acac_rows = self._fill_acac_jacobian_sparse(
            H,
            vector_plans["acac"],
            x,
            voltage,
        )
        vectorized_balance_rows = self._fill_balance_jacobian_vectorized(
            H,
            vector_plans["balance"],
            theta,
            voltage,
            voltage_complex,
            switch_current,
        )
        dup_bal_pairs = vector_plans["balance"].get("dup_row_pairs")

        def _finalize_H_out(H_raw):
            H_out = H_raw.to_csr() if sparse else H_raw
            if dup_bal_pairs:
                if sparse:
                    H_lil = H_out.tolil(copy=True)
                    for src_r, dst_r in dup_bal_pairs:
                        H_lil.rows[dst_r] = list(H_lil.rows[src_r])
                        H_lil.data[dst_r] = list(H_lil.data[src_r])
                    H_out = H_lil.tocsr()
                else:
                    for src_r, dst_r in dup_bal_pairs:
                        H_out[dst_r, :] = H_out[src_r, :]
            if self.n_voltage > 0:
                raw_v_st = np.asarray(x[self.n_angle : self.n_angle + self.n_voltage], dtype=np.float64)
                if np.any(raw_v_st < float(self.voltage_floor)):
                    clamped_cols = self.n_angle + np.flatnonzero(raw_v_st < float(self.voltage_floor))
                    if sparse:
                        if H_out.nnz:
                            H_out = H_out.copy()
                            H_out.data[np.isin(H_out.indices, clamped_cols)] = 0.0
                    else:
                        H_out[:, clamped_cols] = 0.0
            return H_out

        if active_vectorized:
            return _finalize_H_out(H)
        vectorized_rows = (
            vectorized_branch_rows
            | vectorized_simple_rows
            | vectorized_zero_rows
            | vectorized_generator_rows
            | vectorized_acac_rows
            | vectorized_balance_rows
        )
        if vectorized_rows.all():
            return _finalize_H_out(H)
        unhandled = np.flatnonzero(~vectorized_rows)
        warnings.warn(
            f"Skipped {int(unhandled.size)} unhandled AC SE Jacobian rows; string fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _finalize_H_out(H)

    def _has_active_ac_current_measurements(self, measurement_plan_tables) -> bool:
        """判断当前量测计划表中是否存在任意交流电流量测行。"""
        vector_plans = self._vector_plans_for_measurement_plan_tables(measurement_plan_tables)
        bt_plan = vector_plans.get("branch_transformer")
        if bt_plan is not None and bt_plan["current_rows"].size > 0:
            return True
        zc_plan = vector_plans.get("zero_current")
        if zc_plan is not None and zc_plan["current_rows"].size > 0:
            return True
        simple_plan = vector_plans.get("simple")
        if simple_plan is not None and simple_plan["load_rows"].size > 0:
            if np.any(simple_plan["load_kind"] == MEAS_TYPE_I_LOAD):
                return True
        gen_plan = vector_plans.get("generator")
        if gen_plan is not None and gen_plan["value_rows"].size > 0:
            if np.any(gen_plan["value_kind"] == MEAS_TYPE_I_GEN):
                return True
        acac_plan = vector_plans.get("acac")
        if acac_plan is not None and acac_plan["value_rows"].size > 0:
            kind_ac = acac_plan["value_kind"]
            if np.any((kind_ac == MEAS_TYPE_I_FROM) | (kind_ac == MEAS_TYPE_I_TO)):
                return True
        return False

    def _perturbed_observability_probe_state(self, x: np.ndarray) -> np.ndarray:
        """构造确定性微小非零探测点，打破平启动 |I|=0 / |S|=0 处的雅可比假性零行。"""
        x_probe = np.asarray(x, dtype=np.float64).copy()
        n_ang = int(self.n_angle)
        if n_ang > 0:
            idx_a = np.arange(1, n_ang + 1, dtype=np.float64)
            delta_a = 1e-3 * np.sin(1.7 * idx_a + 0.5)
            small_a = np.abs(x_probe[:n_ang]) < 1e-6
            if np.any(small_a):
                x_probe[:n_ang][small_a] += delta_a[small_a]
        n_vol = int(self.n_voltage)
        if n_vol > 0:
            idx_v = np.arange(1, n_vol + 1, dtype=np.float64)
            delta_v = 1e-3 * np.cos(1.3 * idx_v + 0.3)
            x_probe[n_ang : self.base_switch_re] = np.clip(
                x_probe[n_ang : self.base_switch_re] + delta_v,
                max(float(self.voltage_floor), 0.2),
                max(float(self.voltage_max), 1.5),
            )
        if int(self.n_switch_current) > 0:
            re_s = x_probe[self.base_switch_re : self.base_switch_im]
            im_s = x_probe[self.base_switch_im : self.base_gen_p]
            zero_s = np.hypot(re_s, im_s) < 1e-6
            if np.any(zero_s):
                re_s[zero_s] = 1e-3
                im_s[zero_s] = 5e-4
        if int(self.n_generator_power) > 0:
            gp = x_probe[self.base_gen_p : self.base_gen_q]
            gq = x_probe[self.base_gen_q : self.base_load_p]
            zero_g = np.hypot(gp, gq) < 1e-6
            if np.any(zero_g):
                gp[zero_g] = 1e-3
                gq[zero_g] = 5e-4
        if int(self.n_load_power) > 0:
            lp = x_probe[self.base_load_p : self.base_load_q]
            lq = x_probe[self.base_load_q : self.base_shunt_q]
            zero_l = np.hypot(lp, lq) < 1e-6
            if np.any(zero_l):
                lp[zero_l] = 1e-3
                lq[zero_l] = 5e-4
        if int(self.n_acac_power) > 0:
            for base_p, base_q in (
                (self.base_acac_p_from, self.base_acac_q_from),
                (self.base_acac_p_to, self.base_acac_q_to),
            ):
                n_ac = int(self.n_acac_power)
                ap = x_probe[base_p : base_p + n_ac]
                aq = x_probe[base_q : base_q + n_ac]
                zero_ac = np.hypot(ap, aq) < 1e-6
                if np.any(zero_ac):
                    ap[zero_ac] = 1e-3
                    aq[zero_ac] = 5e-4
        return x_probe

    def _extract_ac_current_curvature_specs(
        self,
        measurement_plan_tables,
        *,
        row_map: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """预提取全部交流电流幅值测点元数据，供负残差锥尖二阶半正定曲率修正复用。"""
        vector_plans = self._vector_plans_for_measurement_plan_tables(measurement_plan_tables)
        rm = None if row_map is None else np.asarray(row_map, dtype=np.int64)

        def map_rows(local_rows: np.ndarray) -> np.ndarray:
            arr = np.asarray(local_rows, dtype=np.int64)
            return arr if rm is None else rm[arr]

        sw_spec = None
        if int(getattr(self, "n_switch_current", 0)) > 0:
            zc_plan = vector_plans.get("zero_current")
            if zc_plan is not None and zc_plan["current_rows"].size > 0:
                sw_rows = np.asarray(zc_plan["current_rows"], dtype=np.int64)
                sw_cidx = np.asarray(zc_plan["current_idx"], dtype=np.int64)
                sw_ysh = zc_plan.get("current_ysh")
                if sw_ysh is not None and sw_ysh.size == sw_rows.size and np.any(sw_ysh != 0.0):
                    pure_sw = sw_ysh == 0.0
                    sw_rows = sw_rows[pure_sw]
                    sw_cidx = sw_cidx[pure_sw]
                if sw_rows.size > 0:
                    sw_spec = (
                        map_rows(sw_rows),
                        int(self.base_switch_re) + sw_cidx,
                        int(self.base_switch_im) + sw_cidx,
                    )

        bt_spec = None
        bt_plan = vector_plans.get("branch_transformer")
        if bt_plan is not None and bt_plan["current_rows"].size > 0:
            bt_spec = {
                "rows": map_rows(bt_plan["current_rows"]),
                "own": bt_plan["current_own"],
                "other": bt_plan["current_other"],
                "third": bt_plan["current_third"],
                "y_self": bt_plan["current_y_self"],
                "y_mutual": bt_plan["current_y_mutual"],
                "y_third": bt_plan["current_y_third"],
                "own_angle_cols": bt_plan["current_own_angle_cols"],
                "other_angle_cols": bt_plan["current_other_angle_cols"],
                "third_angle_cols": bt_plan["current_third_angle_cols"],
                "own_voltage_cols": bt_plan["current_own_voltage_cols"],
                "other_voltage_cols": bt_plan["current_other_voltage_cols"],
                "third_voltage_cols": bt_plan["current_third_voltage_cols"],
                "has_third": bool(bt_plan.get("current_has_third", True)),
            }

        pq_rows_parts = []
        pq_col_p_parts = []
        pq_col_q_parts = []
        pq_node_pos_parts = []

        simple_plan = vector_plans.get("simple")
        if simple_plan is not None and simple_plan["load_rows"].size > 0:
            i_load_mask = simple_plan["load_kind"] == MEAS_TYPE_I_LOAD
            if np.any(i_load_mask):
                l_idx = np.asarray(simple_plan["load_index"][i_load_mask], dtype=np.int64)
                pq_rows_parts.append(map_rows(simple_plan["load_rows"][i_load_mask]))
                pq_col_p_parts.append(int(self.base_load_p) + l_idx)
                pq_col_q_parts.append(int(self.base_load_q) + l_idx)
                pq_node_pos_parts.append(np.asarray(simple_plan["load_pos"][i_load_mask], dtype=np.int64))

        gen_plan = vector_plans.get("generator")
        if gen_plan is not None and gen_plan["value_rows"].size > 0:
            i_gen_mask = gen_plan["value_kind"] == MEAS_TYPE_I_GEN
            if np.any(i_gen_mask):
                g_idx = np.asarray(gen_plan["value_index"][i_gen_mask], dtype=np.int64)
                pq_rows_parts.append(map_rows(gen_plan["value_rows"][i_gen_mask]))
                pq_col_p_parts.append(int(self.base_gen_p) + g_idx)
                pq_col_q_parts.append(int(self.base_gen_q) + g_idx)
                pq_node_pos_parts.append(np.asarray(gen_plan["value_pos"][i_gen_mask], dtype=np.int64))

        acac_plan = vector_plans.get("acac")
        if acac_plan is not None and acac_plan["value_rows"].size > 0:
            kind_ac = acac_plan["value_kind"]
            for mcode, pos_key, bp, bq in (
                (MEAS_TYPE_I_FROM, "from_pos", self.base_acac_p_from, self.base_acac_q_from),
                (MEAS_TYPE_I_TO, "to_pos", self.base_acac_p_to, self.base_acac_q_to),
            ):
                m_ac = kind_ac == mcode
                if np.any(m_ac):
                    a_idx = np.asarray(acac_plan["value_index"][m_ac], dtype=np.int64)
                    pq_rows_parts.append(map_rows(acac_plan["value_rows"][m_ac]))
                    pq_col_p_parts.append(int(bp) + a_idx)
                    pq_col_q_parts.append(int(bq) + a_idx)
                    pq_node_pos_parts.append(np.asarray(acac_plan[pos_key][m_ac], dtype=np.int64))

        pq_spec = None
        if pq_rows_parts:
            pq_spec = (
                np.concatenate(pq_rows_parts),
                np.concatenate(pq_col_p_parts),
                np.concatenate(pq_col_q_parts),
                np.concatenate(pq_node_pos_parts),
            )

        return {
            "switch": sw_spec,
            "branch": bt_spec,
            "pq_current": pq_spec,
            "has_any": bool(sw_spec is not None or bt_spec is not None or pq_spec is not None),
        }

    def _build_ac_current_curvature_matrix(
        self,
        specs: Dict[str, object],
        state_vec: np.ndarray,
        residual: np.ndarray,
        weight: np.ndarray,
        *,
        n_state: Optional[int] = None,
        include_regular_ac_curv: bool = True,
    ):
        """统一构造交流全系电流幅值测点（零阻/支路/两绕组/三绕组/负荷/发电机/ACAC）的精确秩 1 半正定二阶曲率列。"""
        if not specs or not specs.get("has_any", False):
            return None, False
        target_n_state = int(self.n_state if n_state is None else n_state)
        ac_x = state_vec[: self.n_state] if int(state_vec.size) > int(self.n_state) else state_vec
        parts = []
        sw_spec = specs.get("switch")
        if sw_spec is not None:
            sw_rows, col_re, col_im = sw_spec
            V_sw, has_sw = build_switch_current_curvature_columns(
                target_n_state,
                sw_rows,
                col_re,
                col_im,
                state_vec,
                residual,
                weight,
            )
            if has_sw and V_sw is not None:
                parts.append(V_sw)

        # 两级无量纲锥尖门控：前 3 步无回溯/阻尼时仅拦截极端高权强锥尖 (rho>=0.85 且 curv>10) 以保首步零重分解；
        # 进入常规曲率补全后，数学上所有负残差 r<0 的 ||I|| 二阶曲率 -w*r*∇²||I|| = w|r|/||I||*u_⊥u_⊥^T 恒严格半正定，
        # 全量启用（不再以 0.50 截断丢弃）以彻底消除稀疏盲区 50x~160x 曲率失配。
        reg_min_rel = 0.0 if include_regular_ac_curv else 0.85
        reg_min_curv = 1e-8 if include_regular_ac_curv else 10.0
        reg_light_gate = 0.0
        bt_spec = specs.get("branch")
        pq_spec = specs.get("pq_current")
        theta_c = None
        voltage_c = None
        v_complex_c = None

        if bt_spec is not None:
            # 快速预检：无活跃负残差时零开销跳过复电压展开
            bt_rows = bt_spec["rows"]
            if np.any((weight[bt_rows] > 0.0) & (residual[bt_rows] < 0.0)):
                theta_c, voltage_c = self._unpack_state(ac_x)
                v_complex_c = self._complex_voltage(theta_c, voltage_c)
                V_bt, has_bt = build_ac_branch_current_curvature_columns(
                    target_n_state,
                    bt_rows,
                    bt_spec["own"],
                    bt_spec["other"],
                    bt_spec["third"],
                    bt_spec["y_self"],
                    bt_spec["y_mutual"],
                    bt_spec["y_third"],
                    bt_spec["own_angle_cols"],
                    bt_spec["other_angle_cols"],
                    bt_spec["third_angle_cols"],
                    bt_spec["own_voltage_cols"],
                    bt_spec["other_voltage_cols"],
                    bt_spec["third_voltage_cols"],
                    bt_spec["has_third"],
                    voltage_c,
                    v_complex_c,
                    residual,
                    weight,
                    min_v=float(self.min_current_voltage),
                    min_curv=reg_min_curv,
                    min_rel_neg=reg_min_rel,
                    light_i_gate=reg_light_gate,
                )
                if has_bt and V_bt is not None:
                    parts.append(V_bt)

        if pq_spec is not None:
            pq_rows, col_p, col_q, node_pos = pq_spec
            if np.any((weight[pq_rows] > 0.0) & (residual[pq_rows] < 0.0)):
                if voltage_c is None:
                    _th_c, voltage_c = self._unpack_state(ac_x)
                V_pq, has_pq = build_converter_current_curvature_columns(
                    target_n_state,
                    pq_rows,
                    col_p,
                    col_q,
                    voltage_c[node_pos],
                    ac_x[col_p],
                    ac_x[col_q],
                    residual,
                    weight,
                    min_v=float(self.min_current_voltage),
                    min_curv=reg_min_curv,
                    min_rel_neg=reg_min_rel,
                    light_i_gate=reg_light_gate,
                )
                if has_pq and V_pq is not None:
                    parts.append(V_pq)

        if not parts:
            return None, False
        if len(parts) == 1:
            return parts[0], True
        return fast_csc_hstack_many(parts), True

    def observability_analysis(
        self,
        x: Optional[np.ndarray] = None,
        measurements: Optional[object] = None,
        H: Optional[np.ndarray] = None,
        normal_matrix: Optional[np.ndarray] = None,
        normal_factor_diag: Optional[np.ndarray] = None,
    ) -> ObservabilityResult:
        """Use the rank of H to identify whether all state variables are observable."""
        if (
            x is None
            and measurements is None
            and H is None
            and normal_matrix is None
            and normal_factor_diag is None
            and self._initial_observability_cache is not None
        ):
            cache = getattr(self, "_observability_matrix_cache", None)
            if cache is not None and cache.get("result") is self._initial_observability_cache:
                self._restore_active_lower_normal_plan_from_observability_cache(self._initial_observability_cache)
                return self._initial_observability_cache
            if cache is None and bool(getattr(self._initial_observability_cache, "observable", False)):
                return self._initial_observability_cache
        default_active_request = (
            x is None
            and measurements is None
            and H is None
            and normal_matrix is None
            and normal_factor_diag is None
        )
        external_H = H is not None
        x = self.initial_state() if x is None else x
        cache_x = x
        measurement_plan_tables = self._measurement_plan_tables_for(measurements)
        H = self.jacobian_sparse(x, measurement_plan_tables) if H is None else H
        measurement_count = self._measurement_count(measurement_plan_tables)
        if measurements is None:
            src_tbl_ac = getattr(self.active_measurements, "table", None)
        elif isinstance(measurements, dict):
            src_tbl_ac = self._common_measurement_plan_table(measurements).table
        else:
            src_tbl_ac = getattr(measurements, "table", None)
        ps_hint_ac = int(getattr(self, "targeted_observability_pseudo_count", 0)) if measurements is None else None
        if matrix_is_empty(H):
            is_obs_empty = int(self.n_state) == 0
            return enrich_observability_transparency(
                ObservabilityResult(is_obs_empty, 0, self.n_state, 0, self.n_state, np.array([]), []),
                measurement_table=src_tbl_ac,
                pseudo_count=0,
            )

        known_sr_ac: Optional[int] = None
        if (
            normal_matrix is None
            and normal_factor_diag is None
            and issparse(H)
            and int(H.shape[0]) >= int(self.n_state)
        ):
            structural_rank = sparse_structural_rank(observability_rank_rows(H))
            # 平启动 |I|=0 / |S|=0 导致交流电流量测雅可比假性零行时，用确定性微小非零探测点复核结构秩
            if (
                structural_rank < self.n_state
                and not external_H
                and self._has_active_ac_current_measurements(measurement_plan_tables)
            ):
                # 浅克隆原 H.data，避免固定模式 SparseJacobianBuilder 在探测未胜出时原地覆写原雅可比
                H_orig_obs = clone_csr_data_shallow(H)
                x_probe = self._perturbed_observability_probe_state(x)
                H_probe = self.jacobian_sparse(x_probe, measurement_plan_tables)
                probe_rank = sparse_structural_rank(observability_rank_rows(H_probe)) if issparse(H_probe) else 0
                if probe_rank > structural_rank:
                    H = clone_csr_data_shallow(H_probe)
                    cache_x = x_probe
                    structural_rank = probe_rank
                else:
                    H = H_orig_obs
            known_sr_ac = int(structural_rank)

        rank_H = observability_rank_rows(H)
        if known_sr_ac is None and rank_H.shape[0] < H.shape[0]:
            known_sr_ac = sparse_structural_rank(rank_H)
        rank, deficiency, s, weak_states = observability_rank_details(
            rank_H,
            self.n_state,
            normal_matrix=normal_matrix,
            normal_factor_diag=normal_factor_diag,
            known_structural_rank=known_sr_ac,
        )
        result = enrich_observability_transparency(
            ObservabilityResult(
                observable=rank == self.n_state,
                rank=rank,
                state_count=self.n_state,
                measurement_count=measurement_count,
                deficiency=max(0, deficiency),
                singular_values=s,
                weak_states=weak_states,
                numeric_deficiency=max(0, deficiency),
            ),
            measurement_table=src_tbl_ac,
            pseudo_count=ps_hint_ac,
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )
        if default_active_request:
            self._initial_observability_cache = result
        self._cache_observability_matrix(result, cache_x, measurement_plan_tables, H)
        return result

    def _has_structural_observability_certificate(self, H) -> bool:
        """Certify large sparse AC cases when numeric LU is conservative but structure is anchored."""
        rank = sparse_structural_rank(observability_rank_rows(H))
        if rank != self.n_state:
            return False
        return not unanchored_angle_state_indices(H, self.angle_col[self.angle_col >= 0])

    def estimate(
        self,
        measurements: Optional[object] = None,
        x0: Optional[np.ndarray] = None,
        verbose: bool = False,
        final_diagnostics: bool = True,
        observability: Optional[ObservabilityResult] = None,
        _defer_observability: bool = False,
        _weight_override: Optional[np.ndarray] = None,
        _value_override: Optional[np.ndarray] = None,
        _shared_aat_solver: Optional[CholmodAAtNormalEquationSolver] = None,
        _shared_aat_plan: Optional[CholmodAAtNormalEquationPlan] = None,
        _woodbury_removed_rows: Optional[Sequence[int]] = None,
        _woodbury_prev_weights: Optional[np.ndarray] = None,
        _woodbury_prev_H: Optional[object] = None,
        _coarse_bad_data_threshold: Optional[float] = None,
        _defer_factor_refresh: bool = False,
        _woodbury_u_cache: Optional[Dict] = None,
        _hint_lm_damping: float = 0.0,
        _skip_terminal_alm: bool = False,
        _max_iter_cap: Optional[int] = None,
        _allow_curvature_stall_handoff: bool = False,
        _allow_bdr_coarse_stop: Optional[bool] = None,
    ) -> EstimateResult:
        """Run weighted least squares with simple damping to avoid voltage divergence."""
        if not self._prepared:
            self.prepare()
        solve_profile_start = time.perf_counter() if self.profile_enabled else None
        source_measurements = None if measurements is None or isinstance(measurements, dict) else self._normalize_measurements(measurements)
        measurement_plan_tables = self._measurement_plan_tables_for(
            measurements if source_measurements is None else source_measurements
        )
        n_meas = self._measurement_count(measurement_plan_tables)
        effective_n_meas = (
            int(np.count_nonzero(np.asarray(_weight_override, dtype=np.float64) > 0.0))
            if _weight_override is not None
            else n_meas
        )
        if effective_n_meas < self.n_state:
            raise RuntimeError(f"Not enough valid measurements: {effective_n_meas} < {self.n_state}")

        x = self.initial_state() if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        if observability is None and not _defer_observability:
            start = time.perf_counter() if self.profile_enabled else None
            if (
                self._measurement_plan_tables_are_active(measurement_plan_tables)
                and x0 is None
                and _weight_override is None
                and self._observability_cache_allowed()
            ):
                observability = self.observability_analysis()
            else:
                observability = self.observability_analysis(x, measurement_plan_tables)
            if start is not None:
                self._record_profile_time("solve.observability", time.perf_counter() - start)
        observability_cache = (
            self._observability_matrix_cache_for(observability, measurement_plan_tables, x)
            if _weight_override is None
            else None
        )
        cached_initial_H = observability_cache.get("H") if observability_cache is not None else None
        z, weight = self._measurement_vectors(measurement_plan_tables)
        if _value_override is not None:
            z = np.asarray(_value_override, dtype=np.float64)
        weight_masked = _weight_override is not None
        if weight_masked:
            weight = np.asarray(_weight_override, dtype=np.float64)
        active_measurement_run = self._measurement_plan_tables_are_active(measurement_plan_tables)
        uniform_weight = (
            None
            if weight_masked
            else (self.active_uniform_weight if active_measurement_run else self._uniform_weight(weight))
        )
        weights_are_uniform = (
            False
            if weight_masked
            else (self.active_weights_are_uniform if active_measurement_run else uniform_weight is not None)
        )
        weighted_residual = None if (weights_are_uniform or (active_measurement_run and not weight_masked)) else np.empty_like(weight)
        converged = False
        max_correction = np.inf
        gn_step_raw = np.inf  # 末次计算的 GN 修正量（收敛质量分级用，不受驻点判据改写影响）
        conv_tag_e = [None]  # 收敛判据分类：False=严格判据（修正量/统计驻点证书）接受，True=驻点/停滞判据接受
        va_max_correction = np.inf
        objective = np.inf
        iteration = 0
        H = None
        gain = None
        stopped_at_linearization = False
        final_quantities_current = False
        normal_solver = NormalEquationSolver(assume_fixed_pattern=active_measurement_run)
        lower_normal_plan = (self._active_lower_normal_plan if active_measurement_run else None)
        if (
            active_measurement_run
            and observability_cache is not None
            and observability_cache.get("lower_normal_plan") is not None
        ):
            lower_normal_plan = observability_cache["lower_normal_plan"]
        if (
            self.profile_enabled
            and active_measurement_run
            and lower_normal_plan is not None
            and "solve.lower_normal_plan_build" not in self.profile_times
        ):
            self._record_profile_time("solve.lower_normal_plan_build", 0.0)
        normal_pattern = self._active_normal_pattern if active_measurement_run else None
        if observability_cache is not None and observability_cache.get("normal_pattern") is not None:
            normal_pattern = observability_cache["normal_pattern"]
        use_aat_normal_solver = self._aat_normal_solver_enabled()
        normal_assembly_plan = None if (active_measurement_run or use_aat_normal_solver) else self._active_normal_assembly_plan
        if (
            not active_measurement_run
            and not use_aat_normal_solver
            and observability_cache is not None
            and observability_cache.get("normal_assembly_plan") is not None
        ):
            normal_assembly_plan = observability_cache["normal_assembly_plan"]
        normal_assembly_plan_disabled = active_measurement_run or use_aat_normal_solver
        aat_plan = _shared_aat_plan if use_aat_normal_solver else None
        if aat_plan is not None:
            aat_plan.prepare_fixed_weights(weight)
        aat_solver = (
            _shared_aat_solver
            if (use_aat_normal_solver and _shared_aat_solver is not None and _shared_aat_solver.has_usable_backend())
            else (CholmodAAtNormalEquationSolver(assume_fixed_pattern=active_measurement_run) if use_aat_normal_solver else None)
        )

        if verbose:
            _print_iteration_header()

        flat_restart_enabled = False
        iteration_limit = self.max_iter

        # Pre-allocated buffers reused across iterations and line-search trials.
        # ``z_est_dirty`` tracks whether the main buffer already reflects the
        # current ``x`` (set True after an accepted line-search step swap).
        z_est = np.empty(n_meas, dtype=np.float64)
        residual = np.empty(n_meas, dtype=np.float64)
        cand_z_est = np.empty(n_meas, dtype=np.float64)
        cand_residual = np.empty(n_meas, dtype=np.float64)
        scale_profile = SEScaleProfile.for_problem(self.n_state, n_meas)
        wb_max_rank = scale_profile.woodbury_max_rank
        z_est_dirty = True  # True => z_est does not yet reflect current x
        frozen_steps = 0
        prev_max_correction = np.inf
        prev_rms_correction = np.inf
        va_prev_rms_correction = np.inf
        prev_step_accepted = False
        last_factor_x_disp = 0.0
        woodbury_tried = False
        wb_solver = None
        wb_steps = 0
        wb_local_shrunk = False
        factor_is_current_weights = True
        self._last_factor_snapshot = None
        force_lm_damping = 0.1 if bool(getattr(self, "_in_lv_bifurcation_escape", False)) else 0.0
        prev_step_damping = 0.0
        micro_step_streak = 0
        backtrack_streak = 0
        curvature_damping_active = False
        fullstep_osc_streak = 0
        aa_accel = AndersonAccelerator(m=5)
        tr_ctrl = NielsenTrustRegionController()
        curv_stagnation_streak = 0
        curv_stagnation_best_g = np.inf
        flat_valley_streak = 0
        box_kkt_stagnation_streak = 0
        cur_rhs_inf = np.inf
        last_undamped_spd_failed = False
        active_weight_mask = (weight > 0.0) if weight_masked else None
        coarse_stopped = False
        coarse_lb_sq: Optional[float] = None
        coarse_non_pseudo_mask: Optional[np.ndarray] = None
        if _coarse_bad_data_threshold is not None and float(_coarse_bad_data_threshold) > 0.0:
            coarse_lb_sq = max(2.0 * float(_coarse_bad_data_threshold), 8.0) ** 2
            coarse_table = self._common_measurement_plan_table(measurement_plan_tables).table
            coarse_non_pseudo_mask = (
                (~self._bad_data_protected_mask(coarse_table))
                & (weight > 0.0)
            )

        v_min_bound = float(self._effective_voltage_min())
        v_max_bound = float(self.voltage_max)
        a_min_bound = float(self.angle_min_rad)
        a_max_bound = float(self.angle_max_rad)

        # 预提取全部交流电流幅值测点（零阻/支路/两绕组/三绕组/负荷/发电机/ACAC），供负残差锥尖二阶半正定曲率修正复用
        ac_curv_specs = self._extract_ac_current_curvature_specs(measurement_plan_tables)
        has_ac_curv_specs = bool(ac_curv_specs.get("has_any", False))
        # 若平启动点因 |I|=0 / |S|=0 导致某些状态列在 H(x) 中全零覆盖缺失，自动施加确定性微小对称破缺以离开鞍点
        if has_ac_curv_specs and cached_initial_H is None and x0 is None:
            H_init_chk = self.jacobian_sparse(x, measurement_plan_tables)
            if issparse(H_init_chk) and int(H_init_chk.shape[0]) == n_meas:
                act_w_m = weight > 0.0
                col_deg = compute_active_column_degrees(H_init_chk, act_w_m, weight)
                if col_deg is not None and np.any(col_deg == 0):
                    x_brk = self._perturbed_observability_probe_state(x)
                    H_brk = self.jacobian_sparse(x_brk, measurement_plan_tables)
                    if issparse(H_brk):
                        col_deg_brk = compute_active_column_degrees(H_brk, act_w_m, weight)
                        if col_deg_brk is not None and int(np.count_nonzero(col_deg_brk > 0)) > int(np.count_nonzero(col_deg > 0)):
                            x = x_brk
                            cached_initial_H = H_brk

        def _dx_needs_lm_guard(dx_vec: np.ndarray, *, strict_step: bool = True) -> bool:
            """判断无阻尼步是否非有限或幅值剧烈过冲；健康幅值的贴墙跨界交由线搜索与活跃集投影处理。"""
            if dx_vec.size == 0:
                return False
            if not np.all(np.isfinite(dx_vec)):
                return True
            if self.base_switch_re > self.n_angle:
                dv_slice = dx_vec[self.n_angle : self.base_switch_re]
                max_dv = float(np.max(np.abs(dv_slice)))
                if max_dv > (0.50 if strict_step else 1.2):
                    return True
            if self.n_angle > 0:
                da_slice = dx_vec[: self.n_angle]
                max_da = float(np.max(np.abs(da_slice)))
                if max_da > (1.0 if strict_step else 2.0):
                    return True
            return False

        def _state_out_of_bounds(state_vec: np.ndarray) -> bool:
            """检查交流节点电压标幺值、相角及全部辅助状态（含开关支路电流）是否有限且在物理允许范围内。"""
            if not np.all(np.isfinite(state_vec)):
                return True
            v_part = state_vec[self.n_angle : self.base_switch_re]
            if v_part.size:
                if not np.all(np.isfinite(v_part)):
                    return True
                if float(v_part.min()) < v_min_bound or float(v_part.max()) > v_max_bound:
                    return True
            if self.n_angle > 0:
                a_part = state_vec[: self.n_angle]
                if not np.all(np.isfinite(a_part)):
                    return True
                if float(a_part.min()) < a_min_bound or float(a_part.max()) > a_max_bound:
                    return True
            return False

        wrap_ac_angles = (
            self.n_angle > 0
            and a_min_bound <= -np.pi + 1.0e-9
            and a_max_bound >= np.pi - 1.0e-9
        )
        ac_wrap_lo = max(a_min_bound + 1.0e-6, -1.25 * np.pi)
        ac_wrap_hi = min(a_max_bound - 1.0e-6, 1.25 * np.pi)

        def _wrap_ac_angles_s1(state_vec: np.ndarray) -> bool:
            """在 S¹ 圆周流形上对越过迟滞阈值（±225°）的交流相角执行 2π 主值折叠，消除 ±270° 假墙。"""
            if not wrap_ac_angles:
                return False
            a_part = state_vec[: self.n_angle]
            over_s1 = np.isfinite(a_part) & ((a_part < ac_wrap_lo) | (a_part > ac_wrap_hi))
            if not bool(np.any(over_s1)):
                return False
            old_vals = a_part[over_s1]
            new_vals = np.remainder(old_vals + np.pi, 2.0 * np.pi) - np.pi
            if not bool(np.any(np.abs(new_vals - old_vals) > 1.0)):
                return False
            a_part[over_s1] = new_vals
            return True

        if _state_out_of_bounds(x):
            # 仅当未强制指定外部 x0 时，初值相角越界先执行 2π 主值折叠、电压仍越界再回退至平直初值；
            # 外部显式传入的越界 x0 必须交由主循环边界守卫立即判定失败退出
            if self.n_angle > 0 and x0 is None:
                a_init = x[: self.n_angle]
                if np.all(np.isfinite(a_init)) and (float(a_init.min()) < a_min_bound or float(a_init.max()) > a_max_bound):
                    x = x.copy()
                    x[: self.n_angle] = np.remainder(a_init + np.pi, 2.0 * np.pi) - np.pi
                    cached_initial_H = None
                    z_est_dirty = True
            if _state_out_of_bounds(x) and x0 is None:
                x_flat_fb = self.initial_state(flat=True)
                if not _state_out_of_bounds(x_flat_fb):
                    x = x_flat_fb
                    cached_initial_H = None
                    z_est_dirty = True

        def _try_seed_zero_switch_currents(state_vec: np.ndarray) -> Tuple[np.ndarray, bool]:
            """在固定当前 (V, θ) 初值下，对全零的零阻抗支路电流子块执行一次稀疏线性最小二乘预初始化。

            由于功率平衡与支路有功/无功方程对开关电流 (I_re, I_im) 严格线性，仅需 ~2-20 ms
            即可将含大功率小阻抗归零支路网络的初始虚假功率不平衡降低数个数量级，避免第一步被
            虚假残差推偏或误触发平直回退。
            """
            sw_lo = int(self.base_switch_re)
            sw_hi = min(int(getattr(self, "base_gen_p", self.n_state)), int(state_vec.size))
            n_sw_cols = sw_hi - sw_lo
            if n_sw_cols <= 0 or _state_out_of_bounds(state_vec):
                return state_vec, False
            if float(np.max(np.abs(state_vec[sw_lo:sw_hi]))) > 1.0e-12:
                return state_vec, False
            try:
                from scipy.sparse import eye as _sp_eye
                from scipy.sparse.linalg import spsolve as _spsolve

                self.evaluate(state_vec, measurement_plan_tables, out=cand_z_est)
                self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                obj0 = self._weighted_objective(weight, cand_residual)
                if not np.isfinite(obj0) or obj0 <= 1.0e-6:
                    return state_vec, False
                H_seed = self.jacobian_sparse(state_vec, measurement_plan_tables)
                if not issparse(H_seed) or int(H_seed.shape[1]) < sw_hi:
                    return state_vec, False
                H_sw = H_seed[:, sw_lo:sw_hi].tocsc()
                if int(H_sw.nnz) == 0:
                    return state_vec, False
                G_sw = (H_sw.T.multiply(weight) @ H_sw).tocsc() + 1.0e-6 * _sp_eye(n_sw_cols, format="csc")
                rhs_sw = np.asarray(H_sw.T @ (weight * cand_residual), dtype=np.float64).ravel()
                i_sw = np.asarray(_spsolve(G_sw, rhs_sw), dtype=np.float64).ravel()
                if i_sw.size != n_sw_cols or not np.all(np.isfinite(i_sw)):
                    return state_vec, False
                if float(np.max(np.abs(i_sw))) > 5.0e3:
                    return state_vec, False
                cand_x = state_vec.copy()
                cand_x[sw_lo:sw_hi] = i_sw
                self.evaluate(cand_x, measurement_plan_tables, out=cand_z_est)
                self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                obj1 = self._weighted_objective(weight, cand_residual)
                if np.isfinite(obj1) and obj1 < 0.9 * obj0:
                    return cand_x, True
            except Exception:
                return state_vec, False
            return state_vec, False

        if self.n_switch_current > 0:
            x, _sw_seeded = _try_seed_zero_switch_currents(x)
            if _sw_seeded:
                cached_initial_H = None
                z_est_dirty = True

        if (not self.flat_start) and (x0 is None):
            severe_ac_warm = False
            if self.base_switch_re > self.n_angle:
                vp_ac = x[self.n_angle : self.base_switch_re]
                if vp_ac.size and (float(vp_ac.min()) < 0.88 or float(vp_ac.max()) > 1.12):
                    severe_ac_warm = True
            if (not severe_ac_warm) and self.n_angle > 0:
                ap_ac = x[: self.n_angle]
                if ap_ac.size and float(np.max(np.abs(ap_ac))) > 0.20:
                    severe_ac_warm = True
            if severe_ac_warm:
                x_flat_ac = self.initial_state(flat=True)
                if not _state_out_of_bounds(x_flat_ac):
                    self.evaluate(x, measurement_plan_tables, out=z_est)
                    self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
                    self.evaluate(x_flat_ac, measurement_plan_tables, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                    ac_tbl_init = self._common_measurement_plan_table(measurement_plan_tables).table
                    ac_prot_init = (
                        self._bad_data_protected_mask(ac_tbl_init)
                        if (ac_tbl_init is not None and int(ac_tbl_init.idx.size) == weight.size)
                        else (weight >= 1.0e8)
                    )
                    real_acm = (~ac_prot_init) & (weight > 0.0)
                    if np.any(real_acm):
                        w_acm = weight[real_acm]
                        obj_aw = float(np.dot(w_acm, residual[real_acm] * residual[real_acm]))
                        obj_af = float(np.dot(w_acm, cand_residual[real_acm] * cand_residual[real_acm]))
                        wr_aw = np.sqrt(w_acm) * np.abs(residual[real_acm])
                        wr_af = np.sqrt(w_acm) * np.abs(cand_residual[real_acm])
                        q75_aw = float(np.percentile(wr_aw, 75))
                        q75_af = float(np.percentile(wr_af, 75))
                        med_aw = float(np.median(wr_aw))
                        med_af = float(np.median(wr_af))
                        k85_ac = max(1, int(0.85 * wr_aw.size))
                        trim_aw = float(np.mean(np.partition(wr_aw, k85_ac - 1)[:k85_ac] ** 2))
                        trim_af = float(np.mean(np.partition(wr_af, k85_ac - 1)[:k85_ac] ** 2))
                        if np.isfinite(obj_af) and (
                            (obj_aw > 8.0 * max(obj_af, 1.0) and obj_aw > 1.0e3)
                            or (q75_aw > 1.8 * max(q75_af, 1.5) and q75_aw > 6.0)
                            or (trim_aw > 3.0 * max(trim_af, 1.5) and trim_aw > 12.0)
                            or (med_aw > 1.45 * max(med_af, 1.0) and med_aw > 3.0)
                        ):
                            x = x_flat_ac
                            cached_initial_H = None
                            z_est_dirty = True

        v_cols_box = (
            np.arange(self.n_angle, self.base_switch_re, dtype=np.intp)
            if self.base_switch_re > self.n_angle
            else np.empty(0, dtype=np.intp)
        )
        # 懒缓存全电压等级输配融合网的物理主配分隔边界提示（供大规模精确舒尔补分区并行与增量分片复用）
        if not hasattr(self, "_voltage_bbd_separator_hint_ready"):
            self._voltage_bbd_separator_hint = (
                build_electric_voltage_separator_hint(self) if int(self.n_state) >= 20000 else None
            )
            self._voltage_bbd_separator_hint_ready = True
        _part_sep_hint = self._voltage_bbd_separator_hint
        box_pin_cache: Dict = (
            {"partition_separator_hint": _part_sep_hint} if _part_sep_hint is not None else {}
        )
        curv_aat_solver: Optional[CholmodAAtNormalEquationSolver] = None
        gp_aat_solver: Optional[CholmodAAtNormalEquationSolver] = None
        ac_pq_start = int(
            getattr(
                self,
                "base_switch_re",
                getattr(self, "base_gen_p", self.n_state),
            )
        )
        ac_has_pq_block = bool(self.n_state > ac_pq_start)
        ac_n_sw = int(getattr(self, "n_switch_current", 0))
        ac_sw_re0 = int(self.base_switch_re)
        ac_sw_im0 = int(self.base_switch_im)
        ac_sw_i_pos = (
            np.asarray(getattr(self, "zero_current_i", ()), dtype=np.int64)
            if ac_n_sw > 0
            else np.empty(0, dtype=np.int64)
        )

        def _retract_ac_sw_currents(xo_r: np.ndarray, xn_r: np.ndarray) -> None:
            if ac_n_sw > 0 and ac_sw_i_pos.size == ac_n_sw:
                th_o_r, _ = self._unpack_state(xo_r)
                th_n_r, _ = self._unpack_state(xn_r)
                dth_r = np.remainder((th_n_r[ac_sw_i_pos] - th_o_r[ac_sw_i_pos]) + np.pi, 2.0 * np.pi) - np.pi
                c_r, s_r = np.cos(dth_r), np.sin(dth_r)
                ir_o = xo_r[ac_sw_re0 : ac_sw_re0 + ac_n_sw]
                ii_o = xo_r[ac_sw_im0 : ac_sw_im0 + ac_n_sw]
                br_r = ir_o + ((xn_r[ac_sw_re0 : ac_sw_re0 + ac_n_sw] - ir_o) + ii_o * dth_r)
                bi_r = ii_o + ((xn_r[ac_sw_im0 : ac_sw_im0 + ac_n_sw] - ii_o) - ir_o * dth_r)
                xn_r[ac_sw_re0 : ac_sw_re0 + ac_n_sw] = br_r * c_r - bi_r * s_r
                xn_r[ac_sw_im0 : ac_sw_im0 + ac_n_sw] = br_r * s_r + bi_r * c_r

        ac_sw_retract_fn = _retract_ac_sw_currents if ac_n_sw > 0 else None

        so2_gp_calls = 0
        so2_gp_miss_streak = 0
        so2_gp_cooldown_until = 0
        so2_gp_max_calls = 12 if (_max_iter_cap is None) else 4

        def _try_so2_and_exact_gp_ac(
            x_old: np.ndarray,
            cand_base: np.ndarray,
            cur_obj: float,
            *,
            rotate_sw: bool = True,
        ):
            """SO(2) 开关电流随母线相角同步协变旋转 + 新状态精确 H_pq(x_new) Golub-Pereyra 变分投影。"""
            nonlocal gp_aat_solver, so2_gp_calls, so2_gp_miss_streak, so2_gp_cooldown_until
            if not ac_has_pq_block:
                return None
            if so2_gp_calls >= so2_gp_max_calls:
                return None
            if so2_gp_miss_streak >= 3 and so2_gp_cooldown_until > 0:
                so2_gp_cooldown_until -= 1
                return None
            x_work = cand_base.copy()
            has_real_rot = False
            if rotate_sw and ac_n_sw > 0 and ac_sw_i_pos.size == ac_n_sw:
                th_old, _ = self._unpack_state(x_old)
                th_new, _ = self._unpack_state(x_work)
                dth = th_new[ac_sw_i_pos] - th_old[ac_sw_i_pos]
                if bool(np.any(np.abs(dth) > 1.0e-3)):
                    has_real_rot = True
                    c_r = np.cos(dth)
                    s_r = np.sin(dth)
                    ire0 = x_old[ac_sw_re0 : ac_sw_re0 + ac_n_sw]
                    iim0 = x_old[ac_sw_im0 : ac_sw_im0 + ac_n_sw]
                    x_work[ac_sw_re0 : ac_sw_re0 + ac_n_sw] = ire0 * c_r - iim0 * s_r
                    x_work[ac_sw_im0 : ac_sw_im0 + ac_n_sw] = ire0 * s_r + iim0 * c_r
            if rotate_sw and (not has_real_rot) and so2_gp_miss_streak >= 2:
                return None
            so2_gp_calls += 1
            if _state_out_of_bounds(x_work):
                so2_gp_miss_streak += 1
                if so2_gp_miss_streak >= 3:
                    so2_gp_cooldown_until = 6
                return None
            z_w = np.empty_like(z_est)
            r_w = np.empty_like(residual)
            self.evaluate(x_work, measurement_plan_tables, out=z_w)
            self._measurement_residual(z, z_w, measurement_plan_tables, out=r_w)
            obj_w = self._weighted_objective(weight, r_w)
            best_tuple = (
                (x_work, z_w, r_w, obj_w)
                if (np.isfinite(obj_w) and obj_w < cur_obj)
                else None
            )
            try:
                _jb_so2 = getattr(self, "_jacobian_builder", None)
                _cached_csr_so2 = getattr(_jb_so2, "_cached_csr_matrix", None)
                _saved_csr_data_so2 = (
                    _cached_csr_so2.data.copy()
                    if (_cached_csr_so2 is not None and hasattr(_cached_csr_so2, "data"))
                    else None
                )
                try:
                    H_new = self.jacobian_sparse(x_work, measurement_plan_tables)
                    if not issparse(H_new) or int(H_new.shape[1]) != int(self.n_state):
                        if best_tuple is not None and np.isfinite(cur_obj) and best_tuple[3] <= 0.995 * cur_obj:
                            so2_gp_miss_streak = 0
                        else:
                            so2_gp_miss_streak += 1
                            if so2_gp_miss_streak >= 3:
                                so2_gp_cooldown_until = 6
                        return best_tuple
                    H_pq = H_new.tocsc()[:, ac_pq_start:]
                finally:
                    if (
                        _cached_csr_so2 is not None
                        and _saved_csr_data_so2 is not None
                        and _cached_csr_so2.data.shape == _saved_csr_data_so2.shape
                    ):
                        _cached_csr_so2.data[:] = _saved_csr_data_so2
                w_pos = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                n_pq = int(self.n_state - ac_pq_start)
                rhs_pq = safe_weighted_normal_rhs(H_pq, w_pos, r_w)
                if gp_aat_solver is None:
                    gp_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="auto")
                sw_pos = np.sqrt(w_pos)
                A_pq = _row_weighted_sparse_matrix(H_pq, sw_pos).T.tocsc()
                dx_pq, _ = gp_aat_solver.solve(
                    A_pq,
                    rhs_pq,
                    return_factor_diag=False,
                    damping=1.0e-12,
                    auto_scale=False,
                )
                dx_pq = np.asarray(dx_pq, dtype=np.float64).ravel()
                if dx_pq.size == n_pq and np.all(np.isfinite(dx_pq)):
                    z_p = np.empty_like(z_est)
                    r_p = np.empty_like(residual)
                    ref_best = best_tuple[3] if best_tuple is not None else cur_obj
                    for pq_a in (1.0, 0.5):
                        x_p = x_work.copy()
                        x_p[ac_pq_start:] += pq_a * dx_pq
                        if _state_out_of_bounds(x_p):
                            continue
                        self.evaluate(x_p, measurement_plan_tables, out=z_p)
                        self._measurement_residual(z, z_p, measurement_plan_tables, out=r_p)
                        obj_p = self._weighted_objective(weight, r_p)
                        if np.isfinite(obj_p) and obj_p < ref_best:
                            best_tuple = (x_p, z_p.copy(), r_p.copy(), obj_p)
                            break
            except Exception:
                pass
            if best_tuple is not None and np.isfinite(cur_obj) and best_tuple[3] <= 0.995 * cur_obj:
                so2_gp_miss_streak = 0
            else:
                so2_gp_miss_streak += 1
                if so2_gp_miss_streak >= 3:
                    so2_gp_cooldown_until = 6
            return best_tuple
        curv_slot_state: Dict = self.__dict__.setdefault("_ac_curv_slot_state", {})  # 曲率列固定槽位（跨估计调用保留，维度变化自动重置）
        curv_slots_on = _ac_curv_slots_enabled()
        cur_tbl_nf = self._common_measurement_plan_table(measurement_plan_tables).table
        has_valid_tbl_nf = cur_tbl_nf is not None and int(cur_tbl_nf.idx.size) == n_meas
        nf_zi_rows = (
            np.flatnonzero(
                (np.asarray(cur_tbl_nf.device_type_code, dtype=np.int16) == DEVICE_TYPE_ACPowerBalance)
                & np.asarray(cur_tbl_nf.valid, dtype=bool)
                & (weight >= 1.0e4)
            )
            if has_valid_tbl_nf
            else np.empty(0, dtype=np.int64)
        )
        ac_bdr_coarse_allowed = (
            bool(_skip_terminal_alm or coarse_lb_sq is not None)
            if _allow_bdr_coarse_stop is None
            else bool(_allow_bdr_coarse_stop)
        )
        ac_bdr_non_prot = (
            ~self._bad_data_protected_mask(cur_tbl_nf)
            if (has_valid_tbl_nf and ac_bdr_coarse_allowed)
            else None
        )
        ac_tight_mask = (
            (
                (np.asarray(cur_tbl_nf.device_type_code, dtype=np.int16) == DEVICE_TYPE_ACPowerBalance)
                | (weight >= 1.0e7)
            )
            if (has_valid_tbl_nf and _allow_curvature_stall_handoff)
            else None
        )
        ac_constraint_col_mask = None
        if has_valid_tbl_nf and weight.size > 0 and float(np.max(weight)) >= 1.0e5:
            _dt_cm_ac = np.asarray(cur_tbl_nf.device_type_code, dtype=np.int16)
            _mt_cm_ac = np.asarray(cur_tbl_nf.meas_type_code, dtype=np.int16)
            _cm_ac = (
                ((_dt_cm_ac == DEVICE_TYPE_ACPowerBalance) | (_mt_cm_ac == MEAS_TYPE_P_LOSS_BALANCE))
                & (weight >= 1.0e5)
            )
            if np.any(_cm_ac) and not np.all(_cm_ac):
                ac_constraint_col_mask = _cm_ac
        boundary_proj_streak = 0
        lm_guard_streak = 0
        frozen_fail_count = 0
        noise_floor_streak = 0
        limit_cycle_streak = 0
        lc_tangent_polish_used = False
        bdr_inexact_streak = 0
        bdr_inexact_stopped = False
        curv_stall_streak = 0
        curv_stall_exited = False
        micro_damp_full_streak = 0
        micro_damp_resets = 0
        obj_window_ac: List[float] = []
        normal_operand = None
        gain = None
        aat_factor_touched = False
        prev_accepted_dx: Optional[np.ndarray] = None
        damped_flip_streak = 0
        # 复电压 (e, f) 流形唯一母线配对索引（零阻抗共母线去重），用于大相角/近零电压平滑回拉
        _ac_th_node = np.asarray(getattr(self, "angle_col", ()), dtype=np.int64)
        _ac_v_node = np.asarray(getattr(self, "voltage_col", ()), dtype=np.int64)
        if _ac_th_node.size > 0 and _ac_v_node.size == _ac_th_node.size:
            _both_ac = (_ac_th_node >= 0) & (_ac_v_node >= 0)
            _rth = _ac_th_node[_both_ac]
            _rv = _ac_v_node[_both_ac]
            _, _uidx = np.unique(_rth, return_index=True)
            ac_pair_th = _rth[_uidx]
            ac_pair_v = _rv[_uidx]
        else:
            ac_pair_th = np.empty(0, dtype=np.int64)
            ac_pair_v = np.empty(0, dtype=np.int64)
        ac_other_v = (
            np.setdiff1d(v_cols_box.astype(np.int64, copy=False), ac_pair_v)
            if v_cols_box.size > 0
            else np.empty(0, dtype=np.int64)
        )
        ac_plbfgs = PreconditionedLBFGS(memory=8)
        homotopy_restart_done = False
        weak_pseudo_homotopy_done = False
        frozen_polish_count = 0
        last_polish_iter = -100

        def _release_ac_local_pardiso() -> None:
            nonlocal curv_aat_solver, gp_aat_solver
            if box_pin_cache.get("solver") is not None:
                try:
                    box_pin_cache["solver"]._reset_pardiso()
                except Exception:
                    pass
            box_pin_cache.clear()
            if curv_aat_solver is not None:
                try:
                    curv_aat_solver._reset_pardiso()
                except Exception:
                    pass
                curv_aat_solver = None
            if gp_aat_solver is not None:
                try:
                    gp_aat_solver._reset_pardiso()
                except Exception:
                    pass
                gp_aat_solver = None

        def _try_ac_weak_pseudo_homotopy_continuation(
            cur_obj_ref: float,
            cur_iter_ref: int,
            *,
            require_converged: bool = False,
        ) -> Optional[EstimateResult]:
            """按需极弱伪量测权重同伦续拓（Proximal Pseudo-Weight Continuation）。

            当严格平启动存在大比例极弱伪量测（status==PSEUDO 且 0<w<5e-3，如 pw=1e-4）并在高权零注入
            弯曲流形上陷入慢爬/未收敛时：
            1. Stage 1 仅临时将极弱伪量测抬升至良态引导权重（V>=0.1, PQ>=0.01，真实量测与零注入不变），
               极速跨越大角度非线性弯曲流形进入真实物理盆地；
            2. Stage 2 100% 恢复原始精确权重，从引导点温启动执行精确 WLS 与微量岭切空间精修，
               仅在精确目标下严格收敛或目标显著更优时采纳，对正常 pw>=0.01 算例零触发、零开销。
            """
            nonlocal weak_pseudo_homotopy_done
            if (
                weak_pseudo_homotopy_done
                or bool(getattr(self, "_in_ac_pseudo_homotopy", False))
                or x0 is not None
                or (not self.flat_start)
                or _max_iter_cap is not None
                or _weight_override is not None
                or _value_override is not None
                or _allow_curvature_stall_handoff
                or ac_bdr_coarse_allowed
            ):
                return None
            tbl_ph = self._common_measurement_plan_table(measurement_plan_tables).table
            if tbl_ph is None or int(tbl_ph.idx.size) != weight.size:
                return None
            st_ph = np.asarray(tbl_ph.status_code, dtype=np.int16)
            mt_ph = np.asarray(tbl_ph.meas_type_code, dtype=np.int16)
            weak_p_mask = (st_ph == MEAS_STATUS_PSEUDO) & (weight > 0.0) & (weight < 5.0e-3)
            n_weak_p = int(np.count_nonzero(weak_p_mask))
            if n_weak_p < max(20, int(0.10 * max(int(self.n_nodes), 1))):
                return None
            weak_pseudo_homotopy_done = True
            v_types_ph = (
                MEAS_TYPE_V,
                MEAS_TYPE_V_GEN,
                MEAS_TYPE_V_LOAD,
                MEAS_TYPE_V_FROM,
                MEAS_TYPE_V_TO,
                MEAS_TYPE_V_THIRD,
            )
            is_v_ph = np.isin(mt_ph, v_types_ph)
            w_guide_ph = weight.copy()
            w_guide_ph[weak_p_mask & is_v_ph] = np.maximum(w_guide_ph[weak_p_mask & is_v_ph], 0.1)
            w_guide_ph[weak_p_mask & (~is_v_ph)] = np.maximum(w_guide_ph[weak_p_mask & (~is_v_ph)], 0.01)

            snap_ph = snapshot_electric_bdr_runtime(self)
            _jb_ph = getattr(self, "_jacobian_builder", None)
            _cached_csr_ph = getattr(_jb_ph, "_cached_csr_matrix", None) if _jb_ph is not None else None
            _saved_csr_data_ph = _cached_csr_ph.data.copy() if (_cached_csr_ph is not None and _cached_csr_ph.nnz > 0) else None
            accepted_ph = False
            self._in_ac_pseudo_homotopy = True
            try:
                res_s1 = self.estimate(
                    measurement_plan_tables,
                    x0=None,
                    verbose=False,
                    final_diagnostics=False,
                    observability=observability,
                    _defer_observability=True,
                    _weight_override=w_guide_ph,
                    _max_iter_cap=min(int(self.max_iter), 95),
                )
                if res_s1 is None or res_s1.x is None or not np.all(np.isfinite(res_s1.x)):
                    return None
                # 中间对数过渡步（仅 10 步轻度释放），避免权重骤降 1000 倍引发热启动首步大阻尼震荡
                x_warm = res_s1.x
                w_mid_ph = weight.copy()
                w_mid_ph[weak_p_mask & is_v_ph] = np.maximum(w_mid_ph[weak_p_mask & is_v_ph], 1.0e-2)
                w_mid_ph[weak_p_mask & (~is_v_ph)] = np.maximum(w_mid_ph[weak_p_mask & (~is_v_ph)], 1.0e-3)
                res_mid = self.estimate(
                    measurement_plan_tables,
                    x0=x_warm,
                    verbose=False,
                    final_diagnostics=False,
                    observability=observability,
                    _defer_observability=True,
                    _weight_override=w_mid_ph,
                    _max_iter_cap=10,
                )
                if res_mid is not None and res_mid.x is not None and np.all(np.isfinite(res_mid.x)):
                    x_warm = res_mid.x
                # 传 _weight_override=None 保持真实原生权重口径，允许内部正常执行幽灵分岔逃逸检测
                res_s2 = self.estimate(
                    measurement_plan_tables,
                    x0=x_warm,
                    verbose=verbose,
                    final_diagnostics=final_diagnostics,
                    observability=observability,
                    _defer_observability=True,
                    _weight_override=None,
                )
                if (
                    res_s2 is not None
                    and res_s2.x is not None
                    and np.all(np.isfinite(res_s2.x))
                    and np.isfinite(float(res_s2.objective))
                    and (not _state_out_of_bounds(res_s2.x))
                    and (
                        bool(res_s2.converged)
                        or ((not require_converged) and float(res_s2.objective) < 0.85 * float(cur_obj_ref))
                    )
                ):
                    if res_s2.observability is None:
                        res_s2.observability = observability
                    res_s2.iterations = int(res_s2.iterations) + int(cur_iter_ref)
                    accepted_ph = True
                    return res_s2
                return None
            except Exception:
                return None
            finally:
                self._in_ac_pseudo_homotopy = False
                if not accepted_ph:
                    if (
                        _cached_csr_ph is not None
                        and _saved_csr_data_ph is not None
                        and _cached_csr_ph.data.shape == _saved_csr_data_ph.shape
                    ):
                        _cached_csr_ph.data[:] = _saved_csr_data_ph
                    restore_electric_bdr_runtime(self, snap_ph, invalidate_factors=True)

        def _try_ac_zi_homotopy_restart(cur_full_obj: float):
            """按需两阶段零注入权重同伦续拓逃逸（w_zi: 20 -> 1e3 -> full）：
            仅在严格平启动且前段陷入高目标/贴墙/阻尼极坐标假盆地时触发，从平直初值以宽松零注入
            + 复电压流形回拉 + SO(2)/精确 GP 寻优，最后在真实全权重目标下严格择优，保证零回退。
            """
            nonlocal homotopy_restart_done
            if homotopy_restart_done or ac_constraint_col_mask is None:
                return None
            homotopy_restart_done = True
            _jb_hm = getattr(self, "_jacobian_builder", None)
            _cc_hm = getattr(_jb_hm, "_cached_csr_matrix", None)
            _sd_hm = _cc_hm.data.copy() if (_cc_hm is not None and hasattr(_cc_hm, "data")) else None
            accepted_hm = False
            try:
                x_h = self.initial_state(flat=True)
                if _state_out_of_bounds(x_h):
                    return None
                z_h = np.empty_like(z_est)
                r_h = np.empty_like(residual)
                w_base_pos = np.maximum(weight, 0.0)
                w_meas_only_h = np.where(ac_constraint_col_mask, 0.0, w_base_pos)
                hom_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="auto")
                hom_curv_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto")
                hom_gp_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="auto")
                a_cols_h = np.arange(0, self.n_angle, dtype=np.int64)
                n_st_h = int(self.n_state)

                def _hom_gp(xv: np.ndarray, w_c: np.ndarray, o_c: float):
                    if not ac_has_pq_block:
                        return xv, None, None, o_c
                    zt = np.empty_like(z_est)
                    rt = np.empty_like(residual)
                    self.evaluate(xv, measurement_plan_tables, out=zt)
                    self._measurement_residual(z, zt, measurement_plan_tables, out=rt)
                    H_t = self.jacobian_sparse(xv, measurement_plan_tables)
                    if not issparse(H_t) or int(H_t.shape[1]) != n_st_h:
                        return xv, zt, rt, o_c
                    H_pq_t = H_t.tocsc()[:, ac_pq_start:]
                    w_c_safe = np.where(np.isfinite(w_c) & (w_c > 0.0), w_c, 0.0)
                    sw_t = np.sqrt(w_c_safe)
                    A_pq_t = _row_weighted_sparse_matrix(H_pq_t, sw_t).T.tocsc()
                    rhs_pq_t = safe_weighted_normal_rhs(H_pq_t, w_c_safe, rt)
                    dy_t, _ = hom_gp_solver.solve(A_pq_t, rhs_pq_t, return_factor_diag=False, damping=1.0e-10, auto_scale=False)
                    dy_t = np.asarray(dy_t, dtype=np.float64).ravel()
                    if dy_t.size == n_st_h - ac_pq_start and np.all(np.isfinite(dy_t)):
                        for al_g in (1.0, 0.5):
                            xp = xv.copy()
                            xp[ac_pq_start:] += al_g * dy_t
                            self.evaluate(xp, measurement_plan_tables, out=zt)
                            self._measurement_residual(z, zt, measurement_plan_tables, out=rt)
                            op = self._weighted_objective(w_c, rt)
                            if np.isfinite(op) and op < o_c:
                                return xp, zt, rt, op
                    return xv, zt, rt, o_c

                for zi_cap, st_budget, st_tol_h in ((20.0, 25, 1.0e-2), (1.0e3, 25, 2.0e-3), (None, 5, 1.0e-4)):
                    w_stage = (
                        np.where(ac_constraint_col_mask, np.minimum(w_base_pos, float(zi_cap)), w_base_pos)
                        if zi_cap is not None
                        else w_base_pos
                    )
                    sw_stage = np.sqrt(w_stage)
                    self.evaluate(x_h, measurement_plan_tables, out=z_h)
                    self._measurement_residual(z, z_h, measurement_plan_tables, out=r_h)
                    o_h = self._weighted_objective(w_stage, r_h)
                    if ac_has_pq_block:
                        x_g, z_g, r_g, o_g = _hom_gp(x_h, w_stage, o_h)
                        if z_g is not None and o_g < o_h:
                            x_h, z_h, r_h, o_h = x_g, z_g, r_g, o_g
                    lam_h = 0.0
                    for st_i in range(1, st_budget + 1):
                        H_h = self.jacobian_sparse(x_h, measurement_plan_tables)
                        if not issparse(H_h):
                            break
                        H_h = H_h.tocsr()
                        A_h = _row_weighted_sparse_matrix(H_h, sw_stage).T.tocsc()
                        rhs_h = safe_weighted_normal_rhs(H_h, w_stage, r_h)
                        use_c_h = False
                        if has_ac_curv_specs:
                            Vc_h, okc_h = self._build_ac_current_curvature_matrix(
                                ac_curv_specs, x_h, r_h, w_stage, include_regular_ac_curv=(st_i >= 3)
                            )
                            if okc_h and Vc_h is not None:
                                A_h = fast_csc_hstack_pair(A_h, Vc_h)
                                use_c_h = True
                        slv_h = hom_curv_solver if use_c_h else hom_solver
                        if lam_h > 0.0:
                            dm_h = sparse_col_sq_sum(H_h, w_meas_only_h)
                            df_h = np.bincount(A_h.indices, weights=A_h.data * A_h.data, minlength=n_st_h)
                            pos_dm_h = dm_h[dm_h > 1.0e-6]
                            flr_h = 0.1 * float(np.median(pos_dm_h)) if pos_dm_h.size else 1.0
                            deff_h = np.where((dm_h <= 1.0e-6) & (df_h > 1.0e-12), np.maximum(dm_h, flr_h), np.maximum(dm_h, 1.0e-8 * df_h))
                            cs_h = np.where(df_h <= 1.0e-12, 1.0, 1.0 / np.sqrt(np.maximum(deff_h, 1.0e-12)))
                            A_sc_h = A_h.copy()
                            A_sc_h.data = A_h.data * cs_h[A_h.indices]
                            dx_sc_h, _ = slv_h.solve(A_sc_h, rhs_h * cs_h, return_factor_diag=False, damping=lam_h, auto_scale=False)
                            dx_h = np.asarray(dx_sc_h, dtype=np.float64) * cs_h
                        else:
                            dx_h, _ = slv_h.solve(A_h, rhs_h, return_factor_diag=False, damping=0.0, auto_scale=False)
                            dx_h = np.asarray(dx_h, dtype=np.float64)
                        if dx_h.size != n_st_h or not np.all(np.isfinite(dx_h)):
                            lam_h = min(100.0, max(lam_h * 10.0, 1.0e-3))
                            continue
                        mv_h = float(np.max(np.abs(dx_h[v_cols_box]))) if v_cols_box.size else 0.0
                        ma_h = float(np.max(np.abs(dx_h[a_cols_h]))) if a_cols_h.size else 0.0
                        if max(mv_h, ma_h) < st_tol_h and lam_h <= 1.0e-2:
                            break
                        sc_h = 1.0
                        if mv_h > 0.35:
                            sc_h = min(sc_h, 0.35 / mv_h)
                        if ma_h > 0.75:
                            sc_h = min(sc_h, 0.75 / ma_h)
                        acc_h = False
                        for i_try_h, a_h in enumerate((sc_h, 0.5 * sc_h, 0.25 * sc_h)):
                            xn_h = retract_complex_voltage_step(
                                x_h, dx_h, a_h, ac_pair_th, ac_pair_v,
                                other_v=ac_other_v, v_min=v_min_bound, v_max=v_max_bound,
                                a_min=a_min_bound, a_max=a_max_bound,
                            )
                            if ac_n_sw > 0 and ac_sw_i_pos.size == ac_n_sw:
                                th_o_h, _ = self._unpack_state(x_h)
                                th_n_h, _ = self._unpack_state(xn_h)
                                dth_h = th_n_h[ac_sw_i_pos] - th_o_h[ac_sw_i_pos]
                                cr_h, sr_h = np.cos(dth_h), np.sin(dth_h)
                                ir0_h = x_h[ac_sw_re0 : ac_sw_re0 + ac_n_sw]
                                ii0_h = x_h[ac_sw_im0 : ac_sw_im0 + ac_n_sw]
                                # 一阶切合 SO(2) 体坐标系协变回拉：完整保留 a_h * dx_h[sw] 切向步进
                                dr_body_h = (xn_h[ac_sw_re0 : ac_sw_re0 + ac_n_sw] - ir0_h) + ii0_h * dth_h
                                di_body_h = (xn_h[ac_sw_im0 : ac_sw_im0 + ac_n_sw] - ii0_h) - ir0_h * dth_h
                                br_h = ir0_h + dr_body_h
                                bi_h = ii0_h + di_body_h
                                xn_h[ac_sw_re0 : ac_sw_re0 + ac_n_sw] = br_h * cr_h - bi_h * sr_h
                                xn_h[ac_sw_im0 : ac_sw_im0 + ac_n_sw] = br_h * sr_h + bi_h * cr_h
                            if _state_out_of_bounds(xn_h):
                                continue
                            self.evaluate(xn_h, measurement_plan_tables, out=cand_z_est)
                            self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                            on_h = self._weighted_objective(w_stage, cand_residual)
                            if ac_has_pq_block and (
                                (not np.isfinite(on_h))
                                or on_h > o_h + max(1.0e-12, 1.0e-10 * (abs(o_h) + 1.0))
                                or (i_try_h == 0 and st_i <= 3 and on_h > 0.5 * o_h)
                            ):
                                xg2, zg2, rg2, og2 = _hom_gp(xn_h, w_stage, on_h if np.isfinite(on_h) else o_h)
                                if zg2 is not None and np.isfinite(og2) and og2 < (on_h if np.isfinite(on_h) else np.inf):
                                    xn_h, on_h = xg2, og2
                                    cand_z_est[:] = zg2
                                    cand_residual[:] = rg2
                            if np.isfinite(on_h) and on_h <= o_h + max(1.0e-12, 1.0e-10 * (abs(o_h) + 1.0)):
                                x_h = xn_h
                                z_h[:] = cand_z_est
                                r_h[:] = cand_residual
                                o_h = on_h
                                acc_h = True
                                lam_h = (0.0 if lam_h <= 1.0e-4 else lam_h * 0.25) if a_h >= 0.99 * sc_h else max(lam_h * 2.0, 1.0e-3)
                                break
                        if not acc_h:
                            lam_h = min(100.0, max(lam_h * 10.0, 1.0e-2))

                # 在真实全权重下执行 1 次精确 GP 投影并严格择优
                if _state_out_of_bounds(x_h):
                    return None
                self.evaluate(x_h, measurement_plan_tables, out=z_h)
                self._measurement_residual(z, z_h, measurement_plan_tables, out=r_h)
                obj_full_h = self._weighted_objective(weight, r_h)
                if ac_has_pq_block:
                    gp_fin = _try_so2_and_exact_gp_ac(x_h, x_h, obj_full_h if np.isfinite(obj_full_h) else cur_full_obj, rotate_sw=False)
                    if gp_fin is not None and np.isfinite(gp_fin[3]) and gp_fin[3] < (obj_full_h if np.isfinite(obj_full_h) else np.inf):
                        x_h, z_h, r_h, obj_full_h = gp_fin
                if np.isfinite(obj_full_h) and obj_full_h < 0.85 * cur_full_obj and not _state_out_of_bounds(x_h):
                    accepted_hm = True
                    return x_h, z_h, r_h, obj_full_h
            except Exception:
                return None
            finally:
                if (
                    (not accepted_hm)
                    and _cc_hm is not None
                    and _sd_hm is not None
                    and _cc_hm.data.shape == _sd_hm.shape
                ):
                    _cc_hm.data[:] = _sd_hm
            return None

        # 严格平启动存在显式功率/零阻抗开关线性子块时，先做 1 次 Golub-Pereyra 精确线性子块变分初始化，
        # 在固定 (V=1, θ=0) 下配平发荷/负荷/开关电流，防止首步巨大线性失配将核心 (V, θ) 踹入错误非凸盆地
        if (
            x0 is None
            and self.flat_start
            and ac_has_pq_block
            and not _state_out_of_bounds(x)
        ):
            self.evaluate(x, measurement_plan_tables, out=z_est)
            self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
            init_obj_gp = self._weighted_objective(weight, residual)
            if np.isfinite(init_obj_gp) and init_obj_gp > 1.0e1:
                gp_seed = _try_so2_and_exact_gp_ac(x, x, init_obj_gp, rotate_sw=False)
                if gp_seed is not None and gp_seed[3] < 0.95 * init_obj_gp:
                    x, z_gp0, r_gp0, objective = gp_seed
                    z_est[:] = z_gp0
                    residual[:] = r_gp0
                    z_est_dirty = False
                    cached_initial_H = None

        eff_iter_limit = (
            min(iteration_limit, max(1, int(_max_iter_cap)))
            if _max_iter_cap is not None
            else iteration_limit
        )
        step_damping = 0.0
        _bdr_plateau_state: dict = {"domain": "ac"}  # BDR 中间轮次残差空间平台早停状态（每次估计调用独立）
        iteration = 0
        while iteration < eff_iter_limit:
            iteration += 1
            if _state_out_of_bounds(x):
                final_quantities_current = False
                break
            step_damping = 0.0
            if z_est_dirty:
                start = time.perf_counter() if self.profile_enabled else None
                self.evaluate(x, measurement_plan_tables, out=z_est)
                if start is not None:
                    self._record_profile_time("solve.evaluate", time.perf_counter() - start)
                start = time.perf_counter() if self.profile_enabled else None
                self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
                objective = self._weighted_objective(weight, residual)
                if start is not None:
                    self._record_profile_time("solve.residual_objective", time.perf_counter() - start)
                z_est_dirty = False
            if active_weight_mask is not None:
                residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
            else:
                residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0

            used_frozen_step = False
            used_woodbury_step = False
            used_sw_curv = False
            used_box_pin_step = False
            used_lm_guard_step = False
            active_step_solver = None
            pinned_cols = np.empty(0, dtype=np.intp)
            cur_rhs_inf = np.inf
            rhs = None
            if (
                iteration == 1
                and not woodbury_tried
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
                and self.matrix_dump_dir is None
                and _woodbury_removed_rows is not None
                and _woodbury_prev_weights is not None
                and _woodbury_prev_H is not None
                and 1 <= len(_woodbury_removed_rows) <= wb_max_rank
                and issparse(_woodbury_prev_H)
                and int(_woodbury_prev_H.shape[0]) == n_meas
            ):
                woodbury_tried = True
                start = time.perf_counter() if self.profile_enabled else None
                rhs_wb = safe_weighted_normal_rhs(_woodbury_prev_H, weight, residual)
                dx_wb, wb_solver_cand = solve_woodbury_after_row_removal(
                    _woodbury_prev_H,
                    _woodbury_prev_weights,
                    _woodbury_removed_rows,
                    rhs_wb,
                    aat_solver.last_cholmod_factor,
                    max_batch=wb_max_rank,
                    return_solver=True,
                    u_col_cache=_woodbury_u_cache,
                )
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                if dx_wb is not None and (dx_wb.size == 0 or np.all(np.isfinite(dx_wb))):
                    corr_wb = float(np.max(np.abs(dx_wb))) if dx_wb.size else 0.0
                    dx = dx_wb
                    max_correction = corr_wb
                    gn_step_raw = max_correction
                    _va_end_wb = min(int(self.base_switch_re), int(dx.size))
                    va_max_correction = float(np.max(np.abs(dx[:_va_end_wb]))) if _va_end_wb > 0 else max_correction
                    H = _woodbury_prev_H
                    wb_solver = wb_solver_cand
                    wb_steps = 1
                    wb_local_shrunk = False
                    last_factor_x_disp = corr_wb
                    factor_is_current_weights = False
                    normal_operand = None
                    gain = None
                    used_woodbury_step = True
                    used_frozen_step = True
            elif (
                wb_solver is not None
                and H is not None
                and self.matrix_dump_dir is None
                and wb_steps < scale_profile.woodbury_max_steps
                and (
                    (prev_max_correction < 5e-2 and (last_factor_x_disp < 5e-2 or (wb_local_shrunk and last_factor_x_disp < 0.4)))
                    or (wb_steps == 1 and prev_rms_correction < 2e-3 and 5e-2 <= prev_max_correction < 0.35 and last_factor_x_disp < 0.35)
                )
            ):
                is_local_probe = (wb_steps == 1 and prev_max_correction >= 5e-2)
                start = time.perf_counter() if self.profile_enabled else None
                rhs_wb = safe_weighted_normal_rhs(H, weight, residual)
                dx_wb = wb_solver.solve(rhs_wb)
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                if dx_wb is not None and (dx_wb.size == 0 or np.all(np.isfinite(dx_wb))):
                    corr_wb = float(np.max(np.abs(dx_wb))) if dx_wb.size else 0.0
                    shrink_ok = (
                        (corr_wb < self.tol or (corr_wb <= 0.25 * prev_max_correction and corr_wb < 5e-2))
                        if is_local_probe
                        else (corr_wb < self.tol or corr_wb <= 0.45 * prev_max_correction)
                    )
                    if shrink_ok:
                        dx = dx_wb
                        max_correction = corr_wb
                        gn_step_raw = max_correction
                        _va_end_wb2 = min(int(self.base_switch_re), int(dx.size))
                        va_max_correction = float(np.max(np.abs(dx[:_va_end_wb2]))) if _va_end_wb2 > 0 else max_correction
                        wb_steps += 1
                        if is_local_probe:
                            wb_local_shrunk = True
                        last_factor_x_disp += corr_wb
                        normal_operand = None
                        gain = None
                        used_woodbury_step = True
                        used_frozen_step = True
                    else:
                        wb_solver = None
                else:
                    wb_solver = None
            local_warm_frozen = (
                weight_masked
                and prev_rms_correction < scale_profile.local_warm_frozen_max_rms
                and prev_max_correction < scale_profile.local_warm_frozen_max_dx
                and frozen_steps < scale_profile.local_warm_frozen_max_steps
            )
            if (
                not used_woodbury_step
                and frozen_fail_count < 2
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_plan is not None
                and H is not None
                and self.matrix_dump_dir is None
                and factor_is_current_weights
                and step_damping == 0.0
                and aat_solver.last_cholmod_factor is not None
                and prev_step_accepted
                and (
                    (prev_max_correction < 5e-2 and last_factor_x_disp < 0.15 and frozen_steps < scale_profile.frozen_max_steps)
                    or local_warm_frozen
                )
            ):
                start = time.perf_counter() if self.profile_enabled else None
                rhs_try = aat_plan.assemble_rhs_only(
                    residual,
                    weight,
                    uniform_weight=uniform_weight,
                    weights_are_uniform=weights_are_uniform,
                    assume_fixed_weights=True,
                    copy_rhs=False,
                )
                dx_try = aat_solver.solve_with_cached_factor(rhs_try)
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                if dx_try is not None and (dx_try.size == 0 or np.all(np.isfinite(dx_try))):
                    corr_try = float(np.max(np.abs(dx_try))) if dx_try.size else 0.0
                    shrink_gate = 0.35 if (local_warm_frozen and prev_max_correction >= 5e-2) else 0.45
                    if corr_try < self.tol or corr_try <= shrink_gate * prev_max_correction:
                        dx = dx_try
                        max_correction = corr_try
                        gn_step_raw = max_correction
                        _va_end_fr1 = min(int(self.base_switch_re), int(dx.size))
                        va_max_correction = float(np.max(np.abs(dx[:_va_end_fr1]))) if _va_end_fr1 > 0 else max_correction
                        used_frozen_step = True
                        frozen_steps += 1
                        last_factor_x_disp += corr_try
            elif (
                not used_woodbury_step
                and frozen_fail_count < 2
                and H is not None
                and self.matrix_dump_dir is None
                and normal_solver.last_linear_factor is not None
                and prev_step_accepted
                and factor_is_current_weights
                and (
                    (
                        prev_max_correction < scale_profile.frozen_newton_max_dx
                        and last_factor_x_disp < scale_profile.frozen_newton_max_disp
                        and frozen_steps < scale_profile.frozen_newton_max_steps
                    )
                    or local_warm_frozen
                )
            ):
                start = time.perf_counter() if self.profile_enabled else None
                rhs_try = safe_weighted_normal_rhs(H, weight, residual)
                dx_try = normal_solver.last_linear_factor(rhs_try)
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                if dx_try is not None and (dx_try.size == 0 or np.all(np.isfinite(dx_try))):
                    corr_try = float(np.max(np.abs(dx_try))) if dx_try.size else 0.0
                    shrink_gate = 0.35 if (local_warm_frozen and prev_max_correction >= 2e-2) else 0.45
                    if corr_try < self.tol or corr_try <= shrink_gate * prev_max_correction:
                        dx = dx_try
                        max_correction = corr_try
                        gn_step_raw = max_correction
                        _va_end_fr2 = min(int(self.base_switch_re), int(dx.size))
                        va_max_correction = float(np.max(np.abs(dx[:_va_end_fr2]))) if _va_end_fr2 > 0 else max_correction
                        used_frozen_step = True
                        frozen_steps += 1
                        last_factor_x_disp += corr_try

            if not used_frozen_step:
                if iteration == 1 and cached_initial_H is not None:
                    H = cached_initial_H
                    cached_initial_H = None
                else:
                    start = time.perf_counter() if self.profile_enabled else None
                    H = self._jacobian_sparse_work(x, measurement_plan_tables)
                    if start is not None:
                        self._record_profile_time("solve.jacobian", time.perf_counter() - start)
                if normal_assembly_plan is not None and not normal_assembly_plan.matches(H):
                    normal_assembly_plan = None
                    if active_measurement_run:
                        self._active_normal_assembly_plan = None
                    if observability_cache is not None:
                        observability_cache["normal_assembly_plan"] = None
                if lower_normal_plan is not None and not lower_normal_plan.matches(H):
                    lower_normal_plan = None
                    if active_measurement_run:
                        self._active_lower_normal_plan = None
                    if observability_cache is not None:
                        observability_cache["lower_normal_plan"] = None
                if (
                    active_measurement_run
                    and cholmod_lower_csc_available()
                    and not use_aat_normal_solver
                    and lower_normal_plan is None
                    and issparse(H)
                ):
                    start = time.perf_counter() if self.profile_enabled else None
                    lower_normal_plan = LowerNormalEquationCscPlan.from_jacobian(H)
                    if start is not None:
                        self._record_profile_time("solve.lower_normal_plan_build", time.perf_counter() - start)
                    self._active_lower_normal_plan = lower_normal_plan
                    if observability_cache is not None:
                        observability_cache["lower_normal_plan"] = lower_normal_plan
                if normal_assembly_plan is None and issparse(H) and not normal_assembly_plan_disabled:
                    if not NormalEquationAssemblyPlan.direct_assembly_is_reasonable(H):
                        normal_assembly_plan_disabled = True
                    else:
                        start = time.perf_counter() if self.profile_enabled else None
                        normal_assembly_plan = NormalEquationAssemblyPlan.from_jacobian(H)
                        if start is not None:
                            self._record_profile_time("solve.normal_assembly_plan_build", time.perf_counter() - start)
                        if active_measurement_run:
                            self._active_normal_assembly_plan = normal_assembly_plan
                        if observability_cache is not None:
                            observability_cache["normal_assembly_plan"] = normal_assembly_plan
                if (
                    not use_aat_normal_solver
                    and lower_normal_plan is None
                    and normal_pattern is None
                    and issparse(H)
                ):
                    start = time.perf_counter() if self.profile_enabled else None
                    normal_pattern = _normal_equation_structural_pattern(H)
                    if start is not None:
                        self._record_profile_time("solve.normal_pattern", time.perf_counter() - start)
                    if active_measurement_run:
                        self._active_normal_pattern = normal_pattern
                    if observability_cache is not None:
                        observability_cache["normal_pattern"] = normal_pattern
                normal_plan_can_weight_rhs = (
                    (lower_normal_plan is not None and active_measurement_run and not weight_masked)
                    or use_aat_normal_solver
                )
                if weighted_residual is not None and not normal_plan_can_weight_rhs:
                    np.multiply(weight, residual, out=weighted_residual)
                start = time.perf_counter() if self.profile_enabled else None
                normal_operand = None
                if use_aat_normal_solver and aat_solver is not None:
                    if (
                        aat_plan is not None
                        and not active_measurement_run
                        and not aat_plan.matches(H)
                    ):
                        aat_plan = None
                    if (
                        aat_plan is not None
                        and active_measurement_run
                        and (
                            not issparse(H)
                            or tuple(H.shape) != aat_plan.shape
                            or int(H.nnz) != int(aat_plan.h_indices.size)
                        )
                    ):
                        aat_plan = None
                    if aat_plan is None:
                        plan_start = time.perf_counter() if self.profile_enabled else None
                        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
                        aat_plan.prepare_fixed_weights(weight)
                        if plan_start is not None:
                            self._record_profile_time("solve.aat_plan_build", time.perf_counter() - plan_start)
                    normal_operand, rhs = aat_plan.assemble(
                        H,
                        residual,
                        weight,
                        uniform_weight=uniform_weight,
                        weights_are_uniform=weights_are_uniform,
                        weighted_residual=None,
                        assume_fixed_weights=True,
                        copy_rhs=False,
                        assume_pattern_matches=active_measurement_run,
                    )
                    gain = None
                elif lower_normal_plan is not None:
                    gain, rhs = lower_normal_plan.assemble(
                        H,
                        residual,
                        weight,
                        uniform_weight=uniform_weight,
                        weights_are_uniform=weights_are_uniform,
                        weighted_residual=None if normal_plan_can_weight_rhs else weighted_residual,
                        dense_gain_limit=0,
                        assume_fixed_weights=active_measurement_run and not weight_masked,
                        copy_rhs=False,
                    )
                else:
                    gain, rhs = build_normal_equations(
                        H,
                        residual,
                        weight,
                        uniform_weight=uniform_weight,
                        weights_are_uniform=weights_are_uniform,
                        weighted_residual=weighted_residual,
                        normal_pattern=normal_pattern,
                        assume_normal_pattern_matches=False,
                        normal_assembly_plan=normal_assembly_plan,
                    )
                if start is not None:
                    self._record_profile_time("solve.normal_equations", time.perf_counter() - start)
                if self.matrix_dump_dir is not None:
                    start = time.perf_counter() if self.profile_enabled else None
                    self._dump_iteration_matrices(iteration, H, weight, gain)
                    if start is not None:
                        self._record_profile_time("solve.matrix_dump", time.perf_counter() - start)
                start = time.perf_counter() if self.profile_enabled else None
                cur_rhs_inf = float(np.max(np.abs(rhs))) if rhs.size else 0.0
                step_damping = float(force_lm_damping)
                # 常规交流支路/变压器/发荷电流曲率按需唤醒：前 3 步无回溯/阻尼时保持主求解器固定符号模式零重分解
                allow_reg_ac_curv = (
                    iteration >= 4
                    or step_damping > 0.0
                    or backtrack_streak > 0
                    or micro_step_streak > 0
                    or fullstep_osc_streak > 0
                )
                def _accept_undamped_scaled_ac_step(dx_cand: np.ndarray) -> bool:
                    """无阻尼正定方向仅因局部幅值略超阈值时，按物理信赖域保形缩放试算 1 步；若目标显著下降则放行。"""
                    if dx_cand.size != x.size or not np.all(np.isfinite(dx_cand)):
                        return False
                    if not np.isfinite(objective) or objective <= 1.0e-6:
                        return False
                    sc = 1.0
                    if self.base_switch_re > self.n_angle:
                        mv = float(np.max(np.abs(dx_cand[self.n_angle : self.base_switch_re])))
                        if mv > 0.35:
                            sc = min(sc, 0.35 / mv)
                    if self.n_angle > 0:
                        ma = float(np.max(np.abs(dx_cand[: self.n_angle])))
                        if ma > 0.75:
                            sc = min(sc, 0.75 / ma)
                    sw_e = min(int(getattr(self, "base_gen_p", self.n_state)), int(dx_cand.size))
                    if sw_e > self.base_switch_re:
                        ms = float(np.max(np.abs(dx_cand[self.base_switch_re : sw_e])))
                        if ms > 1.0e3:
                            sc = min(sc, 1.0e3 / ms)
                    if sc < 0.05:
                        return False
                    cand_x_u = x + sc * dx_cand
                    if _state_out_of_bounds(cand_x_u):
                        return False
                    self.evaluate(cand_x_u, measurement_plan_tables, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                    cand_obj_u = self._weighted_objective(weight, cand_residual)
                    return bool(np.isfinite(cand_obj_u) and cand_obj_u < 0.75 * objective)

                active_step_solver = None
                pinned_cols = detect_active_box_pinned_cols(
                    x, rhs, v_cols_box, v_min_bound, v_max_bound, margin=1e-4
                )
                if pinned_cols.size > 0:
                    solve_operand = normal_operand
                    solve_gain = gain
                    if has_ac_curv_specs:
                        V_curv, has_sw_curv = self._build_ac_current_curvature_matrix(
                            ac_curv_specs,
                            x,
                            residual,
                            weight,
                            include_regular_ac_curv=allow_reg_ac_curv,
                        )
                        if has_sw_curv and V_curv is not None:
                            if solve_operand is not None:
                                solve_operand = fast_csc_hstack_pair(solve_operand, V_curv)
                            elif solve_gain is not None:
                                curv_term = V_curv @ V_curv.T
                                solve_gain = (solve_gain + curv_term).tocsc() if issparse(solve_gain) else (solve_gain + curv_term.toarray())
                            used_sw_curv = True
                    dx_pin, pin_ok, step_damping, _used_pin_lm = solve_box_pinned_with_lm_guard(
                        solve_operand,
                        solve_gain,
                        rhs,
                        pinned_cols,
                        step_damping=step_damping,
                        box_pin_cache=box_pin_cache,
                        needs_lm_guard_fn=_dx_needs_lm_guard,
                        constraint_col_mask=ac_constraint_col_mask,
                        lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                        accept_undamped_fn=_accept_undamped_scaled_ac_step,
                    )
                    if _used_pin_lm:
                        used_lm_guard_step = True
                    if pin_ok:
                        dx = dx_pin
                        used_box_pin_step = True
                        active_step_solver = box_pin_cache.get("solver")
                    else:
                        pinned_cols = np.empty(0, dtype=np.intp)
                if not used_box_pin_step:
                    if normal_operand is not None and aat_solver is not None:
                        solve_operand = normal_operand
                        direct_v_curv = None
                        if has_ac_curv_specs:
                            V_curv, has_sw_curv = self._build_ac_current_curvature_matrix(
                                ac_curv_specs,
                                x,
                                residual,
                                weight,
                                include_regular_ac_curv=allow_reg_ac_curv,
                            )
                            if has_sw_curv and V_curv is not None:
                                # PARDISO + C++17 原位叠加直通路径：免除槽位重排与百万级 hstack 拷贝；
                                # 仍使用独立 curv_aat_solver 隔离无阻尼失败预判计数与分区句柄，确保不污染主 aat_solver 轨迹；
                                # 对十万级以上超大规模极病态网（n_state >= 100000，如 3.4 万节点 14.5 万状态配输混联重载）
                                # 保持单遍累加防 1-ULP 盆地漂移；6.5 万状态以内（含 case19402_goc）全开直通提速。
                                can_direct_curv = bool(
                                    int(normal_operand.shape[0]) < 100000
                                    and aat_solver._should_use_pardiso(
                                        int(normal_operand.shape[0]),
                                        int(normal_operand.nnz),
                                        normal_operand,
                                    )
                                )
                                if can_direct_curv:
                                    direct_v_curv = V_curv
                                else:
                                    solve_operand = fast_csc_hstack_pair(
                                        normal_operand,
                                        pad_curvature_columns_to_slots(V_curv, curv_slot_state) if curv_slots_on else V_curv,
                                    )
                                used_sw_curv = True
                        eff_aat_solver = aat_solver
                        if used_sw_curv:
                            if curv_aat_solver is None:
                                curv_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
                            eff_aat_solver = curv_aat_solver
                        _prev_damp_ac = step_damping
                        if eff_aat_solver is aat_solver:
                            aat_factor_touched = True
                        dx, _, step_damping, _, _spd_fail_ac, _used_aat_lm = solve_aat_with_lm_guard(
                            eff_aat_solver,
                            solve_operand,
                            rhs,
                            step_damping=step_damping,
                            n_state=self.n_state,
                            needs_lm_guard_fn=_dx_needs_lm_guard,
                            constraint_col_mask=ac_constraint_col_mask,
                            lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                            accept_undamped_fn=_accept_undamped_scaled_ac_step,
                            extra_v_csc=direct_v_curv,
                        )
                        active_step_solver = eff_aat_solver
                        if _prev_damp_ac == 0.0:
                            last_undamped_spd_failed = _spd_fail_ac
                        if _used_aat_lm:
                            used_lm_guard_step = True
                    else:
                        solve_gain = gain
                        if has_ac_curv_specs and solve_gain is not None:
                            V_curv, has_sw_curv = self._build_ac_current_curvature_matrix(
                                ac_curv_specs,
                                x,
                                residual,
                                weight,
                                include_regular_ac_curv=allow_reg_ac_curv,
                            )
                            if has_sw_curv and V_curv is not None:
                                curv_term = V_curv @ V_curv.T
                                solve_gain = (solve_gain + curv_term).tocsc() if issparse(solve_gain) else (solve_gain + curv_term.toarray())
                                used_sw_curv = True
                        dx, _ = normal_solver.solve(
                            solve_gain,
                            rhs,
                            return_factor_diag=False,
                            damping=step_damping,
                        )
                        if step_damping == 0.0:
                            last_undamped_spd_failed = not (dx.size == 0 or bool(np.all(np.isfinite(dx))))
                        if step_damping == 0.0 and _dx_needs_lm_guard(dx, strict_step=True):
                            for beta_try in tr_ctrl.lm_guard_damping_ladder():
                                dx_lm, _ = normal_solver.solve(
                                    solve_gain,
                                    rhs,
                                    return_factor_diag=False,
                                    damping=beta_try,
                                )
                                if dx_lm.size == dx.size and np.all(np.isfinite(dx_lm)):
                                    dx = dx_lm
                                    step_damping = beta_try
                                    used_lm_guard_step = True
                                    if not _dx_needs_lm_guard(dx, strict_step=False):
                                        break
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                frozen_steps = 0
                wb_solver = None
                factor_is_current_weights = (not used_sw_curv) and (not used_box_pin_step) and (step_damping == 0.0)
                if factor_is_current_weights:
                    refined = refine_weighted_step(
                        H, weight, residual, dx,
                        reject=lambda d: _dx_needs_lm_guard(d) or _state_out_of_bounds(x + d),
                    )
                    if refined is not dx:
                        dx = refined
                        factor_is_current_weights = False
                if dx.size and not np.all(np.isfinite(dx)):
                    final_quantities_current = False
                    break
                max_correction = float(np.max(np.abs(dx))) if dx.size else 0.0
                gn_step_raw = max_correction
                va_end_corr = min(int(self.base_switch_re), int(dx.size))
                va_max_correction = float(np.max(np.abs(dx[:va_end_corr]))) if va_end_corr > 0 else max_correction
                last_factor_x_disp = max_correction

            damped_kkt_ok = False
            if (
                not used_frozen_step
                and step_damping > 0.0
                and max_correction < 1e-3
                and rhs is not None
                and rhs.size > 0
            ):
                diag_g = None
                if normal_operand is not None:
                    diag_g = (
                        aat_solver.unregularized_diagonal()
                        if (
                            aat_solver is not None
                            and not used_box_pin_step
                            and not used_sw_curv
                            and not used_frozen_step
                        )
                        else None
                    )
                    if diag_g is None:
                        diag_g = sparse_row_sq_sum(normal_operand)
                elif gain is not None:
                    diag_g = np.asarray(gain.diagonal() if issparse(gain) else np.diag(gain), dtype=np.float64).ravel()
                if diag_g is not None and diag_g.size == rhs.size:
                    rhs_kkt = rhs.copy() if pinned_cols.size > 0 else rhs
                    if pinned_cols.size > 0:
                        rhs_kkt[pinned_cols] = 0.0
                    cur_rhs_inf = float(np.max(np.abs(rhs_kkt) / np.maximum(diag_g, 1.0)))
                damped_kkt_ok = cur_rhs_inf <= max(1e-4, 100.0 * self.tol)
            if max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok):
                conv_tag_e[0] = False
                converged = True
                # 只有刚在 x 处组装且尚未应用修正量的迭代，才能直接交付该线性化。
                stopped_at_linearization = not used_frozen_step and factor_is_current_weights
                final_quantities_current = stopped_at_linearization
                if stopped_at_linearization:
                    last_factor_x_disp = 0.0
                if verbose:
                    _print_iteration(iteration, objective, residual_inf, max_correction, None, True)
                break

            # 记录 P-LBFGS 割线对并按需生成零额外分解拟二阶方向（复用当前步已分解好的 CHOLMOD/PARDISO 因子）
            dx_plbfgs_ac: Optional[np.ndarray] = None
            if not used_frozen_step and rhs is not None and rhs.size == self.n_state:
                ac_free_mask = None
                if pinned_cols.size > 0:
                    ac_free_mask = np.ones(self.n_state, dtype=bool)
                    ac_free_mask[pinned_cols] = False
                ac_plbfgs.observe(x, -rhs, active_mask=ac_free_mask)
                if (
                    iteration >= 6
                    and ac_plbfgs.pair_count >= 2
                    and active_step_solver is not None
                    and hasattr(active_step_solver, "solve_with_cached_factor_scaled")
                    and (
                        step_damping > 0.0
                        or backtrack_streak > 0
                        or fullstep_osc_streak > 0
                        or (np.isfinite(prev_max_correction) and prev_max_correction > 5.0e-3 and max_correction >= 0.75 * prev_max_correction)
                    )
                ):
                    dx_plbfgs_ac = ac_plbfgs.compute_direction(
                        -rhs,
                        active_step_solver.solve_with_cached_factor_scaled,
                        active_mask=ac_free_mask,
                    )

            accepted = False
            # 物理信赖域步长限幅：按方向保形缩放，防止单步过冲把弱可观测盲节点推入非物理区域
            step_scale = 1.0
            if self.base_switch_re > self.n_angle and dx.size >= self.base_switch_re:
                max_v_dx = float(np.max(np.abs(dx[self.n_angle : self.base_switch_re])))
                if max_v_dx > 0.35:
                    step_scale = min(step_scale, 0.35 / max_v_dx)
            if self.n_angle > 0 and dx.size >= self.n_angle:
                max_a_dx = float(np.max(np.abs(dx[: self.n_angle])))
                if max_a_dx > 0.75:
                    step_scale = min(step_scale, 0.75 / max_a_dx)
            sw_end_dx = min(int(getattr(self, "base_gen_p", self.n_state)), int(dx.size))
            if sw_end_dx > self.base_switch_re:
                # 零阻抗/闭合开关电流在固定 (V, θ) 下线性进入 KCL 与功率平衡方程，仅设防溢出宽界，避免大电网数百 p.u. 电流拖慢全网步长
                max_sw_dx = float(np.max(np.abs(dx[self.base_switch_re : sw_end_dx])))
                if max_sw_dx > 1.0e3:
                    step_scale = min(step_scale, 1.0e3 / max_sw_dx)
            if int(dx.size) > sw_end_dx:
                # 显式发荷/并联功率子块对量测与节点功率平衡方程严格线性（二阶导恒为 0），仅设防溢出宽界，避免硬卡大机组无功修正
                max_pq_dx = float(np.max(np.abs(dx[sw_end_dx:])))
                if max_pq_dx > 1.0e4:
                    step_scale = min(step_scale, 1.0e4 / max_pq_dx)
            base_step_scale = step_scale
            accepted_step = None
            used_boundary_proj = False
            used_angle_wrap = False
            used_so2_gp = False
            used_plbfgs_step = False
            added_wall_nodes = False
            nonfinite_candidates = 0
            oob_candidates = 0
            previous_objective = objective
            x_before_step = x
            sw_large_arc = False
            if ac_n_sw > 0 and ac_sw_i_pos.size == ac_n_sw and self.n_angle > 0:
                sw_mag_max = float(
                    np.max(
                        np.hypot(
                            x[ac_sw_re0 : ac_sw_re0 + ac_n_sw],
                            x[ac_sw_im0 : ac_sw_im0 + ac_n_sw],
                        )
                    )
                )
                da_step_ac = float(np.max(np.abs(dx[: self.n_angle]))) * base_step_scale
                if (sw_mag_max >= 10.0 and da_step_ac >= 0.04) or (sw_mag_max >= 100.0 and sw_mag_max * da_step_ac >= 1.0):
                    sw_large_arc = True
            # 目标函数 J = 0.5 * r^T W r，梯度 grad_J = -H^T W r = -rhs，用于 Armijo 二次插值回溯
            ls_slope = (
                -float(np.dot(rhs, dx))
                if (not used_frozen_step and rhs is not None and rhs.size == dx.size)
                else 0.0
            )
            # Backtracking keeps the weighted objective non-increasing on difficult cases.
            max_ls_trials = 1 if (used_frozen_step and not used_woodbury_step) else 20
            so2_gp_tried_ls = 0
            so2_gp_budget = 2
            for _ls_i in range(max_ls_trials):
                candidate = x + step_scale * dx
                cand_wrapped = _wrap_ac_angles_s1(candidate)
                if _state_out_of_bounds(candidate):
                    oob_candidates += 1
                    # 严禁为避开单个越界节点把全局步长压成贴墙微步空转：最多折半 3 次即尝试内点分数保正投影+SO(2)/精确GP接入
                    if oob_candidates >= 3:
                        if (
                            boundary_proj_streak < 6
                            and self.base_switch_re > self.n_angle
                        ):
                            proj_scales = (base_step_scale, step_scale) if base_step_scale > step_scale * 1.01 else (step_scale,)
                            prev_v_s = x[self.n_angle : self.base_switch_re]
                            v_frac_lo = np.maximum(v_min_bound + 1e-4, 0.5 * prev_v_s)
                            v_frac_hi = np.minimum(v_max_bound - 1e-4, 1.5 * prev_v_s)
                            for ps in proj_scales:
                                proj_cand = x + ps * dx
                                proj_wrapped = _wrap_ac_angles_s1(proj_cand)
                                v_slice = proj_cand[self.n_angle : self.base_switch_re]
                                np.clip(v_slice, v_frac_lo, v_frac_hi, out=v_slice)
                                np.clip(v_slice, v_min_bound + 1e-6, v_max_bound - 1e-6, out=v_slice)
                                if not _state_out_of_bounds(proj_cand):
                                    self.evaluate(proj_cand, measurement_plan_tables, out=cand_z_est)
                                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                                    proj_obj = self._weighted_objective(weight, cand_residual)
                                    # 若分数保正投影未能降目标，再尝试复电压 (e, f) 流形切向量回拉择优（只赢不输、绝不破坏步进）
                                    if ac_pair_th.size > 0 and (
                                        (not np.isfinite(proj_obj)) or proj_obj >= objective - max(1e-12, 1e-5 * (abs(objective) + 1.0))
                                    ):
                                        cv_cand = retract_complex_voltage_step(
                                            x, dx, ps, ac_pair_th, ac_pair_v,
                                            other_v=ac_other_v, v_min=v_min_bound, v_max=v_max_bound,
                                            a_min=a_min_bound, a_max=a_max_bound,
                                        )
                                        if not _state_out_of_bounds(cv_cand):
                                            z_cv = np.empty_like(z_est)
                                            r_cv = np.empty_like(residual)
                                            self.evaluate(cv_cand, measurement_plan_tables, out=z_cv)
                                            self._measurement_residual(z, z_cv, measurement_plan_tables, out=r_cv)
                                            cv_obj = self._weighted_objective(weight, r_cv)
                                            if np.isfinite(cv_obj) and cv_obj < (proj_obj if np.isfinite(proj_obj) else np.inf):
                                                proj_cand = cv_cand
                                                cand_z_est[:] = z_cv
                                                cand_residual[:] = r_cv
                                                proj_obj = cv_obj
                                                v_slice = proj_cand[self.n_angle : self.base_switch_re]
                                                proj_wrapped = bool(np.any(np.abs(proj_cand[: self.n_angle] - x[: self.n_angle]) > 1.5))
                                    proj_used_gp = False
                                    if ac_has_pq_block and so2_gp_tried_ls < so2_gp_budget and (
                                        (not np.isfinite(proj_obj)) or proj_obj >= objective - max(1e-12, 1e-5 * (abs(objective) + 1.0))
                                    ):
                                        so2_gp_tried_ls += 1
                                        gp_res = _try_so2_and_exact_gp_ac(x, proj_cand, min(objective, proj_obj) if np.isfinite(proj_obj) else objective)
                                        if gp_res is not None:
                                            proj_cand, z_gp, r_gp, proj_obj = gp_res
                                            cand_z_est[:] = z_gp
                                            cand_residual[:] = r_gp
                                            v_slice = proj_cand[self.n_angle : self.base_switch_re]
                                            proj_used_gp = True
                                    if np.isfinite(proj_obj) and proj_obj < objective - max(1e-12, 1e-5 * (abs(objective) + 1.0)):
                                        prev_wall = int(np.count_nonzero((prev_v_s <= v_min_bound + 1e-4) | (prev_v_s >= v_max_bound - 1e-4)))
                                        new_wall = int(np.count_nonzero((v_slice <= v_min_bound + 1e-4) | (v_slice >= v_max_bound - 1e-4)))
                                        x = proj_cand
                                        z_est, cand_z_est = cand_z_est, z_est
                                        residual, cand_residual = cand_residual, residual
                                        objective = proj_obj
                                        accepted_step = ps
                                        used_boundary_proj = True
                                        used_angle_wrap = proj_wrapped
                                        used_so2_gp = proj_used_gp
                                        added_wall_nodes = new_wall > prev_wall
                                        boundary_proj_streak = 0 if added_wall_nodes else (boundary_proj_streak + 1)
                                        accepted = True
                                        break
                        break
                    step_scale *= 0.5
                    continue
                start = time.perf_counter() if self.profile_enabled else None
                self.evaluate(candidate, measurement_plan_tables, out=cand_z_est)
                if start is not None:
                    self._record_profile_time("solve.line_search_evaluate", time.perf_counter() - start)
                start = time.perf_counter() if self.profile_enabled else None
                self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                candidate_objective = self._weighted_objective(weight, cand_residual)
                if start is not None:
                    self._record_profile_time("solve.line_search_residual_objective", time.perf_counter() - start)
                objective_tol = max(1e-12, 1e-10 * (abs(objective) + 1.0))
                # 当普通切空间步受阻或大开关电流弧偏显著时，启用 SO(2) 旋转 + 新点精确 Golub-Pereyra 变分投影择优
                if (
                    ac_has_pq_block
                    and (not used_frozen_step)
                    and so2_gp_tried_ls < so2_gp_budget
                    and (
                        sw_large_arc
                        or (not np.isfinite(candidate_objective))
                        or candidate_objective > objective + objective_tol
                        or (
                            _ls_i == 0
                            and (
                                (iteration == 1 and objective > 1.0e2)
                                or (max_correction >= 0.05 and candidate_objective > 0.85 * objective and objective > 1.0e-2)
                            )
                        )
                    )
                ):
                    so2_gp_tried_ls += 1
                    ref_o = candidate_objective if np.isfinite(candidate_objective) else objective
                    gp_need = (0.99 * ref_o) if (np.isfinite(candidate_objective) and candidate_objective <= objective + objective_tol) else (objective + objective_tol)
                    gp_res = _try_so2_and_exact_gp_ac(x, candidate, gp_need)
                    if gp_res is not None and gp_res[3] < gp_need:
                        candidate, z_gp, r_gp, candidate_objective = gp_res
                        cand_z_est[:] = z_gp
                        cand_residual[:] = r_gp
                        used_so2_gp = True
                finite_candidate = np.isfinite(candidate_objective)
                if not finite_candidate:
                    nonfinite_candidates += 1
                    if nonfinite_candidates >= 8:
                        break
                    step_scale *= 0.5
                    continue
                nonfinite_candidates = 0
                if finite_candidate and candidate_objective <= objective + objective_tol:
                    # 当存在零分解 P-LBFGS 拟二阶候选且普通步降幅有限时，与 P-LBFGS 试探步严格择优（只赢不输）
                    if (
                        _ls_i == 0
                        and dx_plbfgs_ac is not None
                        and candidate_objective > 0.25 * objective
                        and objective > 1.0e-6
                    ):
                        sc_lb = 1.0
                        if self.base_switch_re > self.n_angle:
                            mv_lb = float(np.max(np.abs(dx_plbfgs_ac[self.n_angle : self.base_switch_re])))
                            if mv_lb > 0.35:
                                sc_lb = min(sc_lb, 0.35 / mv_lb)
                        if self.n_angle > 0:
                            ma_lb = float(np.max(np.abs(dx_plbfgs_ac[: self.n_angle])))
                            if ma_lb > 0.75:
                                sc_lb = min(sc_lb, 0.75 / ma_lb)
                        best_lb_ac = None
                        best_lb_o = candidate_objective
                        z_lb_t = np.empty_like(z_est)
                        r_lb_t = np.empty_like(residual)
                        for al_lb in (sc_lb, 0.5 * sc_lb):
                            c_lb = x + al_lb * dx_plbfgs_ac
                            w_lb = _wrap_ac_angles_s1(c_lb)
                            if _state_out_of_bounds(c_lb):
                                continue
                            self.evaluate(c_lb, measurement_plan_tables, out=z_lb_t)
                            self._measurement_residual(z, z_lb_t, measurement_plan_tables, out=r_lb_t)
                            o_lb = self._weighted_objective(weight, r_lb_t)
                            if np.isfinite(o_lb) and o_lb < best_lb_o - max(1.0e-12, 1.0e-6 * (abs(objective) + 1.0)):
                                best_lb_o = o_lb
                                best_lb_ac = (c_lb, z_lb_t.copy(), r_lb_t.copy(), o_lb, w_lb)
                                break
                        if best_lb_ac is not None:
                            candidate, z_lb_w, r_lb_w, candidate_objective, cand_wrapped = best_lb_ac
                            cand_z_est[:] = z_lb_w
                            cand_residual[:] = r_lb_w
                            used_plbfgs_step = True
                        else:
                            ac_plbfgs.shrink_oldest()
                    x = candidate
                    # Swap so the accepted candidate becomes the main buffer.
                    z_est, cand_z_est = cand_z_est, z_est
                    residual, cand_residual = cand_residual, residual
                    objective = candidate_objective
                    accepted_step = step_scale
                    used_angle_wrap = cand_wrapped
                    accepted = True
                    break
                # 普通步首试探目标升高时，优先尝试 P-LBFGS 拟二阶方向与复电压流形回拉解围
                if _ls_i == 0 and dx_plbfgs_ac is not None:
                    sc_lb = 1.0
                    if self.base_switch_re > self.n_angle:
                        mv_lb = float(np.max(np.abs(dx_plbfgs_ac[self.n_angle : self.base_switch_re])))
                        if mv_lb > 0.35:
                            sc_lb = min(sc_lb, 0.35 / mv_lb)
                    if self.n_angle > 0:
                        ma_lb = float(np.max(np.abs(dx_plbfgs_ac[: self.n_angle])))
                        if ma_lb > 0.75:
                            sc_lb = min(sc_lb, 0.75 / ma_lb)
                    z_lb_t = np.empty_like(z_est)
                    r_lb_t = np.empty_like(residual)
                    lb_rescued = False
                    for al_lb in (sc_lb, 0.5 * sc_lb):
                        c_lb = x + al_lb * dx_plbfgs_ac
                        w_lb = _wrap_ac_angles_s1(c_lb)
                        if _state_out_of_bounds(c_lb):
                            continue
                        self.evaluate(c_lb, measurement_plan_tables, out=z_lb_t)
                        self._measurement_residual(z, z_lb_t, measurement_plan_tables, out=r_lb_t)
                        o_lb = self._weighted_objective(weight, r_lb_t)
                        if np.isfinite(o_lb) and o_lb <= objective + objective_tol:
                            x = c_lb
                            z_est[:] = z_lb_t
                            residual[:] = r_lb_t
                            objective = o_lb
                            accepted_step = al_lb
                            used_angle_wrap = w_lb
                            used_plbfgs_step = True
                            accepted = True
                            lb_rescued = True
                            break
                    if lb_rescued:
                        break
                    ac_plbfgs.shrink_oldest()
                if ls_slope < 0.0:
                    denom = 2.0 * (candidate_objective - objective - ls_slope * step_scale)
                    if np.isfinite(denom) and denom > 1e-30:
                        s_quad = (-ls_slope * step_scale * step_scale) / denom
                        # 避免首次轻微过冲即被二次插值一刀压至 0.1 引发高频阻尼乒乓：首步回溯保留至少 0.25 倍步长探测
                        min_frac = 0.25 if step_scale >= 0.99 * base_step_scale else 0.1
                        step_scale = float(np.clip(s_quad, min_frac * step_scale, 0.5 * step_scale))
                    else:
                        step_scale *= 0.5
                else:
                    step_scale *= 0.5
            if not accepted:
                aa_accel.reset()
                if used_frozen_step:
                    # 冻结因子或 Woodbury 试探未改善目标函数，立即退回精确雅可比与分解重试；连续失败 2 次则熔断冻结步防止乒乓
                    prev_step_accepted = False
                    if used_woodbury_step:
                        wb_solver = None
                    else:
                        frozen_fail_count += 1
                        frozen_steps = max(scale_profile.frozen_max_steps, scale_profile.local_warm_frozen_max_steps)
                    continue
                if force_lm_damping < 100.0 and ((normal_operand is not None and aat_solver is not None) or gain is not None):
                    if curvature_damping_active and step_damping > 0.0:
                        step_solver_lm = (
                            box_pin_cache.get("solver")
                            if used_box_pin_step
                            else ((curv_aat_solver if (used_sw_curv and curv_aat_solver is not None) else aat_solver) if normal_operand is not None else normal_solver)
                        )
                        diag_reg_lm = (
                            (
                                step_solver_lm.damping_metric_diagonal()
                                if hasattr(step_solver_lm, "damping_metric_diagonal")
                                else step_solver_lm.unregularized_diagonal()
                            )
                            if (step_solver_lm is not None and bool(getattr(step_solver_lm, "_last_factor_scaled", False)))
                            else None
                        )
                        tr_d, _ = tr_ctrl.update(
                            step_damping,
                            rhs,
                            dx,
                            0.0,
                            0.0,
                            current_obj=objective,
                            half_obj=True,
                            diag_reg=diag_reg_lm,
                            min_damping=0.0,
                            max_damping=100.0,
                            zero_cutoff=1e-6,
                        )
                        force_lm_damping = min(100.0, max(tr_d, step_damping * 4.0, 1e-2))
                        tr_ctrl._last_safe_nonzero = max(tr_ctrl._last_safe_nonzero, force_lm_damping)
                    else:
                        base_d = max(float(force_lm_damping), float(step_damping))
                        force_lm_damping = min(100.0, max(base_d * 10.0, 1e-2))
                        curvature_damping_active = True
                        tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                    lm_guard_streak = 0
                    damped_flip_streak = 0
                    backtrack_streak = 0
                    prev_step_accepted = False
                    continue
                _n_act_hom_e = max(int(effective_n_meas) if effective_n_meas else int(weight.size), 1)
                if (
                    not homotopy_restart_done
                    and self.flat_start
                    and x0 is None
                    and ac_constraint_col_mask is not None
                    and np.isfinite(objective)
                    and (2.0 * objective / float(_n_act_hom_e)) > 0.05
                ):
                    hom_res_esc = _try_ac_zi_homotopy_restart(objective)
                    if hom_res_esc is not None:
                        x, z_h_new, r_h_new, objective = hom_res_esc
                        z_est[:] = z_h_new
                        residual[:] = r_h_new
                        if eff_iter_limit - iteration < 12:
                            eff_iter_limit = min(iteration_limit, iteration + 12)
                        force_lm_damping = 0.0
                        curvature_damping_active = False
                        tr_ctrl.reset()
                        aa_accel.reset()
                        ac_plbfgs.reset()
                        if box_pin_cache.get("solver") is not None:
                            try:
                                box_pin_cache["solver"]._reset_pardiso()
                            except Exception:
                                pass
                        box_pin_cache.clear()
                        backtrack_streak = 0
                        micro_step_streak = 0
                        fullstep_osc_streak = 0
                        boundary_proj_streak = 0
                        lm_guard_streak = 0
                        damped_flip_streak = 0
                        curv_stagnation_streak = 0
                        curv_stagnation_best_g = np.inf
                        flat_valley_streak = 0
                        box_kkt_stagnation_streak = 0
                        micro_damp_full_streak = 0
                        micro_damp_resets = 0
                        prev_step_accepted = False
                        final_quantities_current = False
                        factor_is_current_weights = False
                        wb_solver = None
                        gain = None
                        last_factor_x_disp = float("inf")
                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                        normal_solver._last_superlu_factor = None
                        continue
                # 阻尼已达上限 (100.0) 即将退出前，若未用完冻结 H_0 P-LBFGS 抛光额度，尝试零分解抛光逃逸
                # 若距上次抛光较近，自动抬升预条件阻尼 β (0.01 -> 0.1) 以构造不同曲率尺度 H_0，避免重复失败
                if (
                    frozen_polish_count < 4
                    and (iteration - last_polish_iter) >= 3
                    and not ac_bdr_coarse_allowed
                    and not _state_out_of_bounds(x)
                ):
                    _esc_beta = 1.0e-1 if (iteration - last_polish_iter) < 15 else 1.0e-2
                    frozen_polish_count += 1
                    last_polish_iter = iteration
                    a_cols_pol_e = np.arange(0, self.n_angle, dtype=np.int64)

                    def _eval_zr_ac_pol_e(xv: np.ndarray):
                        zt = np.empty_like(z_est)
                        rt = np.empty_like(residual)
                        self.evaluate(xv, measurement_plan_tables, out=zt)
                        self._measurement_residual(z, zt, measurement_plan_tables, out=rt)
                        return zt, rt, float(self._weighted_objective(weight, rt))

                    def _safe_jac_ac_pol_e(xv: np.ndarray):
                        _jb = getattr(self, "_jacobian_builder", None)
                        _cc = getattr(_jb, "_cached_csr_matrix", None)
                        _sd = _cc.data.copy() if (_cc is not None and hasattr(_cc, "data")) else None
                        try:
                            hp = self.jacobian_sparse(xv, measurement_plan_tables)
                            return clone_csr_data_shallow(hp) if issparse(hp) else hp
                        finally:
                            if _cc is not None and _sd is not None and _cc.data.shape == _sd.shape:
                                _cc.data[:] = _sd

                    pol_esc = run_frozen_h0_plbfgs_polish(
                        x,
                        objective,
                        weight,
                        eval_zr_fn=_eval_zr_ac_pol_e,
                        jac_fn=_safe_jac_ac_pol_e,
                        v_cols=v_cols_box.astype(np.int64, copy=False),
                        a_cols=a_cols_pol_e,
                        v_min=v_min_bound,
                        v_max=v_max_bound,
                        oob_fn=_state_out_of_bounds,
                        wrap_angles_fn=_wrap_ac_angles_s1,
                        retract_fn=ac_sw_retract_fn,
                        constraint_col_mask=ac_constraint_col_mask,
                        gp_fn=(lambda xv, oc: _try_so2_and_exact_gp_ac(xv, xv, oc, rotate_sw=False)) if ac_has_pq_block else None,
                        beta=_esc_beta,
                        max_steps=40,
                        memory=12,
                    )
                    if pol_esc is not None:
                        x_pe, z_pe, r_pe, o_pe, kkt_pe, core_dx_pe = pol_esc
                        x = x_pe
                        z_est[:] = z_pe
                        residual[:] = r_pe
                        objective = o_pe
                        force_lm_damping = 0.0
                        curvature_damping_active = False
                        tr_ctrl.reset()
                        aa_accel.reset()
                        ac_plbfgs.reset()
                        prev_step_accepted = False
                        final_quantities_current = False
                        factor_is_current_weights = False
                        wb_solver = None
                        gain = None
                        last_factor_x_disp = float("inf")
                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                        normal_solver._last_superlu_factor = None
                        if (
                            np.isfinite(kkt_pe)
                            and kkt_pe <= max(5.0e-5, 50.0 * self.tol)
                            and np.isfinite(core_dx_pe)
                            and core_dx_pe <= 5.0e-3
                            and not _state_out_of_bounds(x)
                        ):
                            conv_tag_e[0] = True
                            converged = True
                            max_correction = min(max_correction, max(kkt_pe, core_dx_pe))
                            break
                        continue
                # 阻尼已达上限 (100.0) 且任意微步均无法再降目标函数：若核心电压/相角处于健康边界内
                # 且有效无约束方向的归一化梯度极小（扣除紧贴物理电压边界且指向墙外的有效不等式约束分量），
                # 确认已到达带约束局部极小驻点并优雅收敛
                if (
                    not _state_out_of_bounds(x)
                    and va_max_correction <= (0.1 if self.n_state > self.base_switch_re else 5e-3)
                    and rhs is not None
                    and rhs.size > 0
                ):
                    diag_g_st = (
                        aat_solver.unregularized_diagonal()
                        if (
                            normal_operand is not None
                            and aat_solver is not None
                            and not used_box_pin_step
                            and not used_sw_curv
                            and not used_frozen_step
                        )
                        else None
                    )
                    if diag_g_st is None and normal_operand is not None:
                        diag_g_st = sparse_row_sq_sum(normal_operand)
                    if diag_g_st is None and gain is not None:
                        diag_g_st = np.asarray(gain.diagonal() if issparse(gain) else np.diag(gain), dtype=np.float64).ravel()
                    if diag_g_st is not None and diag_g_st.size == rhs.size:
                        eff_rhs_st = rhs.copy()
                        if self.base_switch_re > self.n_angle:
                            v_slice_st = x[self.n_angle : self.base_switch_re]
                            r_v_st = eff_rhs_st[self.n_angle : self.base_switch_re]
                            v_lo_eff_ac = self._effective_voltage_min()
                            pin_lo = (v_slice_st <= v_lo_eff_ac + 1e-3) & (r_v_st < 0.0)
                            pin_hi = (v_slice_st >= float(self.voltage_max) - 1e-3) & (r_v_st > 0.0)
                            if np.any(pin_lo):
                                r_v_st[pin_lo] = 0.0
                            if np.any(pin_hi):
                                r_v_st[pin_hi] = 0.0
                        scaled_vec_st = np.abs(eff_rhs_st) / np.maximum(diag_g_st, 1.0)
                        va_end_st = min(int(self.base_switch_re), int(scaled_vec_st.size))
                        va_g_st = float(np.max(scaled_vec_st[:va_end_st])) if va_end_st > 0 else 0.0
                        sw_g_st = float(np.max(scaled_vec_st[va_end_st:])) if va_end_st < int(scaled_vec_st.size) else 0.0
                        if va_g_st <= max(1e-4, 100.0 * self.tol) and sw_g_st <= max(5e-3, 5000.0 * self.tol):
                            conv_tag_e[0] = True
                            converged = True
                            max_correction = min(max_correction, max(va_g_st, sw_g_st))
                        elif (
                            max_correction <= 5e-3
                            and va_g_st <= max(5e-4, 500.0 * self.tol)
                            and sw_g_st <= max(1e-2, 1.0e4 * self.tol)
                        ):
                            # 阻尼打满滞留分支须同时满足辅助状态梯度有界且无严重零注入功率平衡违约，防止未收敛滞留点误认证
                            zi_ok_st = True
                            _tbl_st = self._common_measurement_plan_table(measurement_plan_tables).table
                            if _tbl_st is not None and int(_tbl_st.idx.size) == n_meas:
                                _zi_r_st = select_tight_equality_rows(
                                    (np.asarray(_tbl_st.device_type_code, dtype=np.int16) == DEVICE_TYPE_ACPowerBalance)
                                    & np.asarray(_tbl_st.valid, dtype=bool),
                                    weight,
                                    min_hard_weight=1.0e4,
                                )
                                if _zi_r_st.size > 0 and float(np.max(np.abs(residual[_zi_r_st]))) > 1.0e-2:
                                    zi_ok_st = False
                            if zi_ok_st:
                                conv_tag_e[0] = True
                                converged = True
                final_quantities_current = factor_is_current_weights
                break

            if _state_out_of_bounds(x):
                final_quantities_current = False
                break

            if not used_boundary_proj:
                boundary_proj_streak = 0
            prev_step_accepted = (
                False
                if (used_woodbury_step or used_sw_curv or used_box_pin_step or used_so2_gp or used_plbfgs_step)
                else (True if (used_frozen_step or step_damping == 0.0) else False)
            )
            last_step_max_correction = prev_max_correction
            prev_max_correction = max_correction
            prev_rms_correction = float(np.sqrt(float(np.dot(dx, dx)) / dx.size)) if dx.size else 0.0
            va_end_rms = min(int(self.base_switch_re), int(dx.size))
            va_prev_rms_correction = (
                float(np.sqrt(float(np.dot(dx[:va_end_rms], dx[:va_end_rms])) / va_end_rms))
                if va_end_rms > 0
                else prev_rms_correction
            )
            objective_change = abs(previous_objective - objective)
            stagnation_tol = max(1e-14, 1e-10 * (abs(previous_objective) + 1.0))
            gn_actual_drop = previous_objective - objective
            if (
                accepted_step is not None
                and accepted_step >= 0.95
                and not used_boundary_proj
                and not used_angle_wrap
                and not used_so2_gp
                and not used_plbfgs_step
                and not used_frozen_step
                and max_correction > self.tol
            ):
                aa_ratio = (
                    (max_correction / last_step_max_correction)
                    if (np.isfinite(last_step_max_correction) and last_step_max_correction > 0.0)
                    else 0.0
                )
                def _eval_aa_ac(x_try: np.ndarray) -> float:
                    self.evaluate(x_try, measurement_plan_tables, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                    return float(self._weighted_objective(weight, cand_residual))

                aa_res = try_anderson_extrapolation_step(
                    aa_accel,
                    x_before_step,
                    x,
                    cur_objective=objective,
                    step_ratio=aa_ratio,
                    damping=step_damping,
                    eval_obj_fn=_eval_aa_ac,
                    allow_propose=(max_correction < 0.5),
                    out_of_bounds_fn=_state_out_of_bounds,
                )
                if aa_res is not None:
                    x, objective = aa_res
                    z_est, cand_z_est = cand_z_est, z_est
                    residual, cand_residual = cand_residual, residual
                    residual_inf = (
                        float(np.linalg.norm(residual[active_weight_mask], np.inf))
                        if (active_weight_mask is not None and effective_n_meas)
                        else (float(np.max(np.abs(residual))) if (active_weight_mask is None and residual.size) else 0.0)
                    )
                    objective_change = abs(previous_objective - objective)
                    prev_step_accepted = False
                    final_quantities_current = False
                    factor_is_current_weights = False
                    wb_solver = None
                    gain = None
                    last_factor_x_disp = float("inf")
                    if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                        aat_solver.invalidate_cached_factor()
                    normal_solver._last_superlu_factor = None
            else:
                aa_accel.reset()

            # 支柱 1：带退避倍率 ν 与反极限环下界记忆的 Nielsen (1999) 连续阻尼更新律（严格使用纯 GN/LM 单步降幅）
            if curvature_damping_active and step_damping > 0.0:
                step_solver_lm = (
                    box_pin_cache.get("solver")
                    if used_box_pin_step
                    else ((curv_aat_solver if (used_sw_curv and curv_aat_solver is not None) else aat_solver) if normal_operand is not None else normal_solver)
                )
                diag_reg_lm = (
                    (
                        step_solver_lm.damping_metric_diagonal()
                        if hasattr(step_solver_lm, "damping_metric_diagonal")
                        else step_solver_lm.unregularized_diagonal()
                    )
                    if (step_solver_lm is not None and bool(getattr(step_solver_lm, "_last_factor_scaled", False)))
                    else None
                )
                lm_drop_ac = clamp_favorable_lm_drop(
                    gn_actual_drop,
                    rhs,
                    dx,
                    diag_reg_lm,
                    step_scale=accepted_step if accepted_step is not None else 0.0,
                    step_damping=step_damping,
                    half_obj=True,
                )
                new_d, _rho_lm = tr_ctrl.update(
                    step_damping,
                    rhs,
                    dx,
                    lm_drop_ac,
                    accepted_step if accepted_step is not None else 0.0,
                    current_obj=objective,
                    half_obj=True,
                    diag_reg=diag_reg_lm,
                    min_damping=0.0,
                    max_damping=10.0,
                    zero_cutoff=1e-6,
                    dx_growing=(
                        max_correction > 1.2 * last_step_max_correction
                        and step_damping >= 0.99 * prev_step_damping
                    ),
                    rel_step_norm=max_correction,
                )
                prev_step_damping = step_damping
                force_lm_damping = new_d
                # 计算无贴墙自由电压子空间的平均共模梯度，识别极低阻抗网格在相对对角 LM 阻尼下的共模锁死态
                v_cm_grad_lm = 0.0
                if rhs is not None and self.base_switch_re > self.n_angle and rhs.size >= self.base_switch_re:
                    v_sl_cm = x[self.n_angle : self.base_switch_re]
                    r_sl_cm = rhs[self.n_angle : self.base_switch_re]
                    free_cm = ~(
                        ((v_sl_cm <= v_min_bound + 1e-3) & (r_sl_cm < 0.0))
                        | ((v_sl_cm >= v_max_bound - 1e-3) & (r_sl_cm > 0.0))
                    )
                    n_free_cm = int(np.count_nonzero(free_cm))
                    if n_free_cm > 0:
                        v_cm_grad_lm = abs(float(np.sum(r_sl_cm[free_cm]))) / max(float(n_free_cm) * 100.0, 100.0)
                if force_lm_damping <= 0.0:
                    curvature_damping_active = False
                    backtrack_streak = 0
                    fullstep_osc_streak = 0
                    micro_damp_full_streak = 0
                elif (
                    force_lm_damping > 0.0
                    and accepted_step is not None
                    and accepted_step >= 0.95
                    and objective < previous_objective
                    and (
                        force_lm_damping <= 1.0e-3
                        or (va_max_correction <= 1.5e-2 and v_cm_grad_lm > 2.0e-3)
                        or (
                            force_lm_damping <= 2.0
                            and va_max_correction <= 2.5e-2
                            and max_correction <= 1.05 * last_step_max_correction
                        )
                    )
                ):
                    micro_damp_full_streak += 1
                    need_md_streak = (
                        2
                        if (va_max_correction <= 1.5e-2 and v_cm_grad_lm > 2.0e-3)
                        else (4 if (va_max_correction <= 2.5e-2 and force_lm_damping > 1.0e-3) else 6)
                    )
                    if micro_damp_full_streak >= need_md_streak and micro_damp_resets < 8:
                        # 高权紧零注入/极低阻抗网格或大面积盲区弱伪量测下，相对对角阻尼会严重压扁切向步长；连续健康满步下降后分阶平滑释放恢复二阶收敛
                        if force_lm_damping <= 1.0e-5:
                            force_lm_damping = 0.0
                            curvature_damping_active = False
                            backtrack_streak = 0
                            fullstep_osc_streak = 0
                            tr_ctrl.reset()
                        else:
                            force_lm_damping = max(force_lm_damping * 0.05, 1.0e-6)
                            tr_ctrl._last_safe_nonzero = min(tr_ctrl._last_safe_nonzero, force_lm_damping)
                        micro_damp_full_streak = 0
                        micro_damp_resets += 1
                else:
                    micro_damp_full_streak = 0
                if abs(new_d - step_damping) > max(1e-12, 0.05 * max(new_d, step_damping)):
                    prev_step_accepted = False
                # 带阻尼满步若出现高幅值严格正负号反向之字形乒乓（常见于高权重异构开关电流谷底），适度抬升阻尼抑制震荡
                if (
                    accepted_step is not None
                    and accepted_step >= 0.8
                    and max_correction > 0.1
                    and max_correction >= 0.80 * last_step_max_correction
                    and prev_accepted_dx is not None
                    and prev_accepted_dx.size == dx.size
                ):
                    n_cur = float(np.linalg.norm(dx))
                    n_prev = float(np.linalg.norm(prev_accepted_dx))
                    if n_cur > 1e-12 and n_prev > 1e-12 and float(np.dot(dx, prev_accepted_dx)) < -0.5 * n_cur * n_prev:
                        damped_flip_streak += 1
                        if damped_flip_streak >= 6:
                            force_lm_damping = min(10.0, max(step_damping * 4.0, 1e-2))
                            curvature_damping_active = True
                            tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                            damped_flip_streak = 0
                            prev_step_accepted = False
                    else:
                        damped_flip_streak = 0
                else:
                    damped_flip_streak = 0
                if accepted_step is not None and accepted_step >= 0.5 and dx.size > 0:
                    prev_accepted_dx = dx.copy()
                else:
                    prev_accepted_dx = None
            elif used_lm_guard_step and step_damping > 0.0:
                # 连续 3 步无阻尼方向触发 LM 护栏拦截时，正式移交信赖域控制器管控，避免每轮白做无阻尼分解与绕过停滞检测
                lm_guard_streak += 1
                prev_step_damping = step_damping
                if lm_guard_streak >= 3:
                    force_lm_damping = min(10.0, max(float(step_damping), 1e-2))
                    curvature_damping_active = True
                    tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                    lm_guard_streak = 0
                    prev_step_accepted = False
            else:
                lm_guard_streak = 0
                prev_step_damping = step_damping

            # 固定核心非线性势态 (V, theta) 的线性子块（闭合开关/零阻抗支路电流 + 显式发荷/负荷功率）
            # Golub-Pereyra 精确最小二乘闭合投影：一步消除盲区环流与差模慢漂移拖尾
            pq_start = int(
                getattr(
                    self,
                    "base_switch_re",
                    getattr(self, "base_gen_p", self.n_state),
                )
            )
            if (
                ac_has_pq_block
                and (not used_so2_gp)
                and (step_damping > 0.0 or iteration >= 5)
                and H is not None
                and issparse(H)
                and dx.size == self.n_state
            ):
                core_max = float(np.max(np.abs(dx[:ac_pq_start]))) if ac_pq_start > 0 else 0.0
                pq_max = float(np.max(np.abs(dx[ac_pq_start:])))
                pq_dom_immediate = core_max <= 8.0e-2 and pq_max > max(5.0 * core_max, 5.0e-3)
                if pq_dom_immediate or (
                    (iteration % 2 == 0 or iteration == 3)
                    and (
                        (core_max <= 4.0e-2 and pq_max > max(2.5 * core_max, 5.0e-3))
                        or (step_damping > 0.0 and core_max <= 0.12 and pq_max > max(8.0 * core_max, 1.0))
                    )
                ):
                    gp_post = _try_so2_and_exact_gp_ac(
                        x,
                        x,
                        objective - max(1e-12, 1e-10 * (abs(objective) + 1.0)),
                        rotate_sw=False,
                    )
                    if gp_post is not None:
                        x, z_gp, r_gp, objective = gp_post
                        z_est[:] = z_gp
                        residual[:] = r_gp
                        objective_change = abs(previous_objective - objective)
                        prev_step_accepted = False
            if accepted_step is not None and accepted_step < 1e-3 and max_correction > 1e-2:
                micro_step_streak += 1
                fullstep_osc_streak = 0
                if (accepted_step < 1e-4 and objective_change <= stagnation_tol) or micro_step_streak >= 3:
                    if force_lm_damping >= 100.0:
                        final_quantities_current = factor_is_current_weights
                        break
                    force_lm_damping = min(100.0, max(force_lm_damping * 10.0, 1e-2))
                    curvature_damping_active = True
                    tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                    micro_step_streak = 0
                    backtrack_streak = 0
                    prev_step_accepted = False
            elif (
                accepted_step is not None
                and accepted_step < 0.5
                and accepted_step < 0.99 * base_step_scale
                and max_correction > 10.0 * self.tol
                and not added_wall_nodes
            ):
                micro_step_streak = 0
                fullstep_osc_streak = 0
                # 若当前折半步已带来显著目标下降（>8%），属于健康信赖域推进，仅轻记 1 分防过早砸入重阻尼锁死盲区
                strong_drop_bt = (
                    np.isfinite(previous_objective)
                    and previous_objective > 1.0e-9
                    and objective <= 0.92 * previous_objective
                )
                backtrack_streak += 1 if strong_drop_bt else 4
                if backtrack_streak >= 12 and ((normal_operand is not None and aat_solver is not None) or gain is not None):
                    if force_lm_damping < 10.0:
                        hint_base = min(2.0, max(0.1, float(_hint_lm_damping))) if float(_hint_lm_damping) > 0.0 else 0.1
                        force_lm_damping = min(10.0, max(force_lm_damping * 5.0, hint_base))
                        curvature_damping_active = True
                        tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                        prev_step_accepted = False
                    backtrack_streak = 0
            elif accepted_step is not None and accepted_step >= 0.5:
                micro_step_streak = 0
                if max_correction < 0.5 * last_step_max_correction:
                    backtrack_streak = 0
                    fullstep_osc_streak = 0
                else:
                    backtrack_streak = max(0, backtrack_streak - 1)
                    if (
                        (not curvature_damping_active)
                        and max_correction > 1e-2
                        and max_correction >= 0.85 * last_step_max_correction
                        and objective_change <= 1e-3 * (abs(previous_objective) + 1.0)
                    ):
                        fullstep_osc_streak += 1
                        if fullstep_osc_streak >= 4 and ((normal_operand is not None and aat_solver is not None) or gain is not None):
                            hint_base = min(2.0, max(0.1, float(_hint_lm_damping))) if float(_hint_lm_damping) > 0.0 else 0.1
                            force_lm_damping = min(10.0, max(force_lm_damping * 5.0, hint_base))
                            curvature_damping_active = True
                            tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                            backtrack_streak = 0
                            fullstep_osc_streak = 0
                            prev_step_accepted = False
                    else:
                        fullstep_osc_streak = 0
                if not curvature_damping_active:
                    force_lm_damping = 0.0
            elif accepted_step is not None and accepted_step >= 1e-2:
                micro_step_streak = 0
                if not curvature_damping_active:
                    force_lm_damping = 0.0
            damped_kkt_tol = max(5e-4, 500.0 * self.tol)
            damped_obj_tol = max(1e-12, 1e-7 * (abs(previous_objective) + 1.0))
            damped_kkt_stagnation_ok = (
                curvature_damping_active
                and step_damping > 0.0
                and cur_rhs_inf <= damped_kkt_tol
                and max_correction < 1e-3
                and objective_change <= damped_obj_tol
            )
            if (
                curvature_damping_active
                and max_correction < 1e-3
                and cur_rhs_inf > damped_kkt_tol
            ):
                if cur_rhs_inf < 0.85 * curv_stagnation_best_g:
                    curv_stagnation_best_g = cur_rhs_inf
                    curv_stagnation_streak = 0
                else:
                    curv_stagnation_streak += 1
                    if (
                        curv_stagnation_streak >= 12
                        and cur_rhs_inf <= max(1e-3, 1000.0 * self.tol)
                        and max_correction < 1e-3
                        and objective_change <= damped_obj_tol
                    ):
                        damped_kkt_stagnation_ok = True
                    elif curv_stagnation_streak >= (12 if cur_rhs_inf > 2e-3 else 40):
                        final_quantities_current = factor_is_current_weights
                        break
            elif max_correction >= 1e-3:
                curv_stagnation_streak = 0
                curv_stagnation_best_g = np.inf
            # 极高盲区平底谷驻点检测
            v_cm_grad_kkt = 0.0
            if rhs is not None and self.base_switch_re > self.n_angle and rhs.size >= self.base_switch_re:
                v_sl_k = x[self.n_angle : self.base_switch_re]
                r_sl_k = rhs[self.n_angle : self.base_switch_re]
                free_k = ~(
                    ((v_sl_k <= v_min_bound + 1e-3) & (r_sl_k < 0.0))
                    | ((v_sl_k >= v_max_bound - 1e-3) & (r_sl_k > 0.0))
                )
                n_free_k = int(np.count_nonzero(free_k))
                if n_free_k > 0:
                    v_cm_grad_kkt = abs(float(np.sum(r_sl_k[free_k]))) / max(float(n_free_k) * 100.0, 100.0)
            cm_balanced_ok = v_cm_grad_kkt <= max(5.0e-4, 50.0 * self.tol)
            if (
                not damped_kkt_stagnation_ok
                and cm_balanced_ok
                and curvature_damping_active
                and not used_frozen_step
                and step_damping > 0.0
                and max_correction < 5e-2
                and prev_rms_correction <= 1e-3
                and objective_change <= max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
                and rhs is not None
                and rhs.size > 0
            ):
                va_end = min(int(self.base_switch_re), int(dx.size))
                va_max_dx = float(np.max(np.abs(dx[:va_end]))) if va_end > 0 else max_correction
                diag_g_fv = None
                if normal_operand is not None:
                    diag_g_fv = (
                        aat_solver.unregularized_diagonal()
                        if (
                            aat_solver is not None
                            and not used_box_pin_step
                            and not used_sw_curv
                            and not used_frozen_step
                        )
                        else None
                    )
                    if diag_g_fv is None:
                        diag_g_fv = sparse_row_sq_sum(normal_operand)
                elif gain is not None:
                    diag_g_fv = np.asarray(gain.diagonal() if issparse(gain) else np.diag(gain), dtype=np.float64).ravel()
                if diag_g_fv is not None and diag_g_fv.size == rhs.size:
                    scaled_vec = np.abs(rhs) / np.maximum(diag_g_fv, 1.0)
                    scaled_g = float(np.max(scaled_vec))
                    va_scaled_g = float(np.max(scaled_vec[:va_end])) if va_end > 0 else scaled_g
                else:
                    scaled_g = cur_rhs_inf
                    va_scaled_g = cur_rhs_inf
                if (
                    va_max_dx <= 1e-3
                    and va_scaled_g <= max(1e-4, 100.0 * self.tol)
                    and scaled_g <= max(5e-3, 5000.0 * self.tol)
                ):
                    flat_valley_streak += 1
                    if flat_valley_streak >= 6:
                        damped_kkt_stagnation_ok = True
                else:
                    flat_valley_streak = 0
            else:
                flat_valley_streak = 0
            # 支柱 3：统一 Projected KKT 一阶最优性早停（无论是否带阻尼或贴墙，循环内外采用同一准则）
            va_end_bk = min(int(self.base_switch_re), int(dx.size))
            va_max_dx_bk = float(np.max(np.abs(dx[:va_end_bk]))) if va_end_bk > 0 else max_correction
            box_kkt_obj_tol = max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
            if (
                not damped_kkt_stagnation_ok
                and not used_frozen_step
                and va_max_dx_bk <= 2e-2
                and max_correction <= 0.1
                and objective_change <= box_kkt_obj_tol
                and rhs is not None
                and rhs.size == x.size
                and not _state_out_of_bounds(x)
            ):
                box_kkt_stagnation_streak += 1
                need_bk_streak = 3 if objective_change <= damped_obj_tol else 5
                if box_kkt_stagnation_streak >= need_bk_streak:
                    # 在当前推进后的新状态 x 处现算独立稀疏 H_bk_cur 与 rhs(x)，不污染外层共享 CSR 缓冲与 aat_solver
                    from secore.se_math import _row_weighted_sparse_matrix as _rw_sp_ac_bk

                    _bk_saved_h_data = H.data.copy() if (H is not None and issparse(H)) else None
                    H_bk_cur = clone_csr_data_shallow(self.jacobian_sparse(x, measurement_plan_tables))
                    if (
                        _bk_saved_h_data is not None
                        and H is not None
                        and issparse(H)
                        and H.data.size == _bk_saved_h_data.size
                    ):
                        H.data[:] = _bk_saved_h_data
                    w_pos_bk = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                    sw_pos_bk = np.sqrt(w_pos_bk)
                    r_safe_bk = np.where(w_pos_bk > 0.0, residual, 0.0)
                    H_bk_sw = _rw_sp_ac_bk(H_bk_cur, sw_pos_bk)
                    rhs_bk_cur = np.asarray(H_bk_sw.T @ (sw_pos_bk * r_safe_bk), dtype=np.float64).ravel()
                    diag_g_bk = sparse_col_sq_sum(H_bk_cur, w_pos_bk)
                    if diag_g_bk is not None and diag_g_bk.size == rhs_bk_cur.size and np.all(np.isfinite(rhs_bk_cur)):
                        core_cols_bk = np.arange(va_end_bk, dtype=np.intp) if va_end_bk > 0 else None
                        v_lo_eff_bk = self._effective_voltage_min()
                        va_g_bk, _ = projected_box_kkt_residual(
                            x, rhs_bk_cur, diag_g_bk, v_cols_box, v_lo_eff_bk, float(self.voltage_max), core_cols=core_cols_bk
                        )
                        aux_ok_bk = True
                        if rhs_bk_cur.size > va_end_bk:
                            aux_g_bk = float(np.max(np.abs(rhs_bk_cur[va_end_bk:]) / np.maximum(diag_g_bk[va_end_bk:], 1.0)))
                            aux_ok_bk = bool(aux_g_bk <= max(5e-3, 5000.0 * self.tol))
                        if va_g_bk <= max(1e-4, 100.0 * self.tol) and aux_ok_bk and cm_balanced_ok:
                            ac_tan_ok, _ = verify_tangent_kkt_converged(
                                x,
                                rhs_bk_cur,
                                H_bk_cur,
                                w_pos_bk,
                                v_cols_box,
                                v_lo_eff_bk,
                                float(self.voltage_max),
                                core_cols=core_cols_bk,
                                tol=self.tol,
                                box_pin_cache=box_pin_cache,
                                step_tol_mul=500.0,
                                aux_tol_mul=5000.0,
                                obj_cur=float(objective),
                            )
                            if ac_tan_ok:
                                damped_kkt_stagnation_ok = True
            else:
                box_kkt_stagnation_streak = 0
            practically_converged = (
                (used_frozen_step or step_damping == 0.0 or damped_kkt_ok)
                and max_correction < 10.0 * self.tol
                and objective_change <= stagnation_tol
            ) or damped_kkt_stagnation_ok

            if verbose:
                # `z_est`/`residual` already reflect the accepted candidate via swap.
                updated_residual_inf = (
                    float(np.linalg.norm(residual[active_weight_mask], np.inf))
                    if active_weight_mask is not None
                    else (float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0)
                )
                _print_iteration(
                    iteration,
                    objective,
                    updated_residual_inf,
                    max_correction,
                    accepted_step,
                    False,
                )

            weak_valley_converged = False
            if (
                (not practically_converged)
                and float(self.tol) < 1.0e-6
                and iteration >= 15
                and (not used_frozen_step)
                and step_damping == 0.0
                and np.isfinite(objective_change)
                and objective_change <= max(1.0e-12, 1.0e-11 * (abs(objective) + 1.0))
                and max_correction <= 1.0e-4
                and not _state_out_of_bounds(x)
                and H is not None
                and rhs is not None
            ):
                # tol=1e-8 极严容差下的能量加权弱谷底驻点判据：
                # 仅在强量测支撑列非空且全部强列步长 <= max(tol, 1e-7)、强列真实曲率 KKT <= max(1e-7, 10*tol)
                # 且全状态二次能量预测降幅 0.5*dot(rhs, dx) <= 1e-12 时精准收尾，严禁压扁弱列真实梯度或对全低权网误判
                dg_wv = sparse_col_sq_sum(H, np.maximum(weight, 0.0))
                if dg_wv.size == dx.size and rhs.size == dx.size:
                    strong_cols_wv = np.isfinite(dg_wv) & (dg_wv >= 1.0)
                    if bool(np.any(strong_cols_wv)):
                        strong_dx_ok = float(np.max(np.abs(dx[strong_cols_wv]))) <= max(float(self.tol), 1.0e-7)
                        if strong_dx_ok:
                            strong_kkt_wv = float(np.max(np.abs(rhs[strong_cols_wv]) / dg_wv[strong_cols_wv]))
                            pred_energy_wv = 0.5 * abs(float(np.dot(rhs, dx)))
                            if (
                                np.isfinite(strong_kkt_wv)
                                and strong_kkt_wv <= max(1.0e-7, 10.0 * float(self.tol))
                                and np.isfinite(pred_energy_wv)
                                and pred_energy_wv <= max(1.0e-12, 1.0e-11 * (abs(objective) + 1.0))
                            ):
                                weak_valley_converged = True

            if (max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok)) or practically_converged or weak_valley_converged:
                conv_tag_e[0] = not (max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok))
                converged = True
                if (
                    factor_is_current_weights
                    and use_aat_normal_solver
                    and aat_solver is not None
                    and aat_solver.last_cholmod_factor is not None
                    and last_factor_x_disp <= 5e-2
                ):
                    final_quantities_current = True
                break

            in_bdr_coarse_phase = ac_bdr_coarse_allowed
            if np.isfinite(objective):
                obj_window_ac.append(float(objective))
            _n_act_hom = max(int(effective_n_meas) if effective_n_meas else int(weight.size), 1)
            _hom_obj_high = bool(np.isfinite(objective) and (2.0 * objective / float(_n_act_hom)) > 0.05)
            _hom_local_maratos = False
            if (
                (not _hom_obj_high)
                and not homotopy_restart_done
                and not in_bdr_coarse_phase
                and self.flat_start
                and x0 is None
                and ac_constraint_col_mask is not None
                and iteration >= 18
                and np.isfinite(objective)
                and len(obj_window_ac) >= 11
                and objective > 0.70 * obj_window_ac[-11]
                and max_correction > 5.0e-3
            ):
                # 全尺度不变局部 Maratos 判据：避免大网海量健康量测稀释局部重载高压片区的未解大残差
                _non_zi_m = (~ac_constraint_col_mask) & (weight > 0.0)
                if np.any(_non_zi_m):
                    _u_non_zi = np.sqrt(weight[_non_zi_m]) * np.abs(residual[_non_zi_m])
                    if _u_non_zi.size and float(np.max(_u_non_zi)) > 4.0:
                        _hom_local_maratos = True
            _hom_coarse_deadlock = bool(
                in_bdr_coarse_phase
                and np.isfinite(objective)
                and (2.0 * objective / float(_n_act_hom)) > 0.05
                and (pinned_cols.size > 0 or step_damping >= 1.0e-2 or max_correction > 5.0e-3)
            )
            if (
                not homotopy_restart_done
                and (not in_bdr_coarse_phase or _hom_coarse_deadlock)
                and self.flat_start
                and x0 is None
                and ac_constraint_col_mask is not None
                and iteration >= 18
                and np.isfinite(objective)
                and (_hom_obj_high or _hom_local_maratos)
                and (
                    step_damping >= 1.0e-2
                    or pinned_cols.size > 0
                    or max_correction > 5.0e-3
                    or (len(obj_window_ac) >= 6 and objective > 0.85 * obj_window_ac[-6])
                )
            ):
                hom_res = _try_ac_zi_homotopy_restart(objective)
                if hom_res is not None:
                    x, z_h_new, r_h_new, objective = hom_res
                    z_est[:] = z_h_new
                    residual[:] = r_h_new
                    if eff_iter_limit - iteration < 12:
                        eff_iter_limit = min(iteration_limit, iteration + 12)
                    force_lm_damping = 0.0
                    curvature_damping_active = False
                    tr_ctrl.reset()
                    aa_accel.reset()
                    ac_plbfgs.reset()
                    if box_pin_cache.get("solver") is not None:
                        try:
                            box_pin_cache["solver"]._reset_pardiso()
                        except Exception:
                            pass
                    box_pin_cache.clear()
                    backtrack_streak = 0
                    micro_step_streak = 0
                    fullstep_osc_streak = 0
                    boundary_proj_streak = 0
                    lm_guard_streak = 0
                    damped_flip_streak = 0
                    curv_stagnation_streak = 0
                    curv_stagnation_best_g = np.inf
                    flat_valley_streak = 0
                    box_kkt_stagnation_streak = 0
                    micro_damp_full_streak = 0
                    micro_damp_resets = 0
                    prev_step_accepted = False
                    continue
            # 平启动大比例极弱伪量测早拦截同伦续拓：若 25 步仍在大幅相角慢爬，提前改道良态引导同伦避免空耗 200 步
            if (
                not weak_pseudo_homotopy_done
                and iteration == 25
                and not in_bdr_coarse_phase
                and max_correction > 0.50
                and len(obj_window_ac) >= 12
                and np.isfinite(objective)
                and objective > 0.45 * obj_window_ac[-11]
            ):
                ph_early = _try_ac_weak_pseudo_homotopy_continuation(float(objective), iteration)
                if ph_early is not None:
                    if bool(ph_early.converged):
                        _release_ac_local_pardiso()
                        return ph_early
                    if (
                        ph_early.x is not None
                        and np.all(np.isfinite(ph_early.x))
                        and np.isfinite(float(ph_early.objective))
                        and float(ph_early.objective) < 0.85 * float(objective)
                        and not _state_out_of_bounds(ph_early.x)
                    ):
                        x = ph_early.x.copy()
                        self.evaluate(x, measurement_plan_tables, out=z_est)
                        self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
                        objective = float(self._weighted_objective(weight, residual))
                        z_est_dirty = False
                        final_quantities_current = False
                        wb_solver = None
                        factor_is_current_weights = False
                        last_factor_x_disp = float("inf")
                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                        normal_solver._last_superlu_factor = None
                        force_lm_damping = 0.0
                        tr_ctrl.reset()
                        aa_accel.reset()
                        ac_plbfgs.reset()
                        continue
                else:
                    # 未采纳同伦续拓后，显式失效局部因子状态避免与递归内部缓存残留错配
                    factor_is_current_weights = False
                    last_factor_x_disp = float("inf")
                    if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                        aat_solver.invalidate_cached_factor()
                    normal_solver._last_superlu_factor = None
            # 后期强弯曲阻尼乒乓慢降区：触发冻结稳定预条件器 H_0 的零分解 P-LBFGS 尾部抛光（带冷却间隔，最多 4 次）
            if (
                frozen_polish_count < 4
                and (iteration - last_polish_iter) >= 18
                and not in_bdr_coarse_phase
                and iteration >= 65
                and len(obj_window_ac) >= 12
                and np.isfinite(objective)
                and objective > 0.985 * obj_window_ac[-11]
                and max_correction > self.tol
                and not _state_out_of_bounds(x)
            ):
                _pol_beta = (1.0e-2, 5.0e-2, 1.0e-1, 2.0e-1)[min(frozen_polish_count, 3)]
                frozen_polish_count += 1
                last_polish_iter = iteration
                a_cols_pol = np.arange(0, self.n_angle, dtype=np.int64)

                def _eval_zr_ac_pol(xv: np.ndarray):
                    zt = np.empty_like(z_est)
                    rt = np.empty_like(residual)
                    self.evaluate(xv, measurement_plan_tables, out=zt)
                    self._measurement_residual(z, zt, measurement_plan_tables, out=rt)
                    return zt, rt, float(self._weighted_objective(weight, rt))

                def _jac_ac_pol_safe(xv: np.ndarray):
                    _jb_pa = getattr(self, "_jacobian_builder", None)
                    _cc_pa = getattr(_jb_pa, "_cached_csr_matrix", None)
                    _sd_pa = _cc_pa.data.copy() if (_cc_pa is not None and hasattr(_cc_pa, "data")) else None
                    try:
                        H_pol_a = self.jacobian_sparse(xv, measurement_plan_tables)
                        return clone_csr_data_shallow(H_pol_a) if issparse(H_pol_a) else H_pol_a
                    finally:
                        if _cc_pa is not None and _sd_pa is not None and _cc_pa.data.shape == _sd_pa.shape:
                            _cc_pa.data[:] = _sd_pa

                pol_res = run_frozen_h0_plbfgs_polish(
                    x,
                    objective,
                    weight,
                    eval_zr_fn=_eval_zr_ac_pol,
                    jac_fn=_jac_ac_pol_safe,
                    v_cols=v_cols_box.astype(np.int64, copy=False),
                    a_cols=a_cols_pol,
                    v_min=v_min_bound,
                    v_max=v_max_bound,
                    oob_fn=_state_out_of_bounds,
                    wrap_angles_fn=_wrap_ac_angles_s1,
                    retract_fn=ac_sw_retract_fn,
                    constraint_col_mask=ac_constraint_col_mask,
                    gp_fn=(lambda xv, oc: _try_so2_and_exact_gp_ac(xv, xv, oc, rotate_sw=False)) if ac_has_pq_block else None,
                    beta=_pol_beta,
                    max_steps=45,
                    memory=12,
                )
                pol_updated_x_ac = False
                if pol_res is not None:
                    x_p, z_p, r_p, o_p, kkt_p, core_dx_p = pol_res
                    x = x_p
                    z_est[:] = z_p
                    residual[:] = r_p
                    objective = o_p
                    residual_inf = (
                        float(np.linalg.norm(residual[active_weight_mask], np.inf))
                        if (active_weight_mask is not None and effective_n_meas)
                        else (float(np.max(np.abs(residual))) if (active_weight_mask is None and residual.size) else 0.0)
                    )
                    pol_updated_x_ac = True
                    aa_accel.reset()
                    ac_plbfgs.reset()
                    prev_step_accepted = False
                    final_quantities_current = False
                    factor_is_current_weights = False
                    wb_solver = None
                    gain = None
                    last_factor_x_disp = float("inf")
                    if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                        aat_solver.invalidate_cached_factor()
                    normal_solver._last_superlu_factor = None
                    if (
                        np.isfinite(kkt_p)
                        and kkt_p <= max(5.0e-5, 50.0 * self.tol)
                        and np.isfinite(core_dx_p)
                        and core_dx_p <= 5.0e-3
                        and not _state_out_of_bounds(x)
                    ):
                        conv_tag_e[0] = True
                        converged = True
                        max_correction = min(max_correction, max(kkt_p, core_dx_p))
                        break
            else:
                pol_updated_x_ac = False
            if (
                in_bdr_coarse_phase
                and (step_damping == 0.0 or v_cm_grad_kkt <= 5.0e-3)
                and not used_woodbury_step
                and H is not None
                and not _state_out_of_bounds(x)
            ):
                if check_inexact_bdr_newton_stop(
                    iteration,
                    va_max_correction,
                    va_prev_rms_correction,
                    objective_change,
                    objective,
                    residual,
                    weight,
                    non_protected_mask=ac_bdr_non_prot,
                    base_threshold=float(self.params.bad_threshold),
                    min_iter=10,
                    plateau_state=_bdr_plateau_state,
                ):
                    bdr_inexact_streak += 1
                    if bdr_inexact_streak >= 2:
                        bdr_inexact_stopped = True
                        final_quantities_current = bool(
                            (not pol_updated_x_ac)
                            and factor_is_current_weights
                            and step_damping == 0.0
                            and (not curvature_damping_active)
                            and last_factor_x_disp <= 5.0e-2
                            and aat_solver is not None
                            and aat_solver.last_cholmod_factor is not None
                        )
                        break
                else:
                    bdr_inexact_streak = 0

            if iteration >= 18 and np.isfinite(objective):
                rel_obj_chg = abs(float(objective_change)) / max(abs(float(objective)), 1.0)
                zi_nf_ok = bool(nf_zi_rows.size == 0 or float(np.max(np.abs(residual[nf_zi_rows]))) <= 5.0e-3)
                if in_bdr_coarse_phase:
                    if rel_obj_chg <= 2.0e-4 and prev_rms_correction <= 2.5e-2 and max_correction <= 5.0e-2 and zi_nf_ok:
                        noise_floor_streak += 1
                        if noise_floor_streak >= 5 and iteration >= 22:
                            coarse_stopped = True
                            final_quantities_current = bool(
                                (not pol_updated_x_ac)
                                and factor_is_current_weights
                                and not used_box_pin_step
                                and step_damping == 0.0
                                and aat_solver is not None
                                and aat_solver.last_cholmod_factor is not None
                            )
                            break
                    else:
                        noise_floor_streak = 0
                elif (
                    iteration >= 32
                    and (not pol_updated_x_ac)
                    and rel_obj_chg <= 5.0e-6
                    and va_prev_rms_correction <= 3.0e-4
                    and va_max_correction <= 3.0e-3
                    and max_correction <= 5.0e-3
                    and zi_nf_ok
                    and not _state_out_of_bounds(x)
                ):
                    # 全尺度一致的噪声基底收敛核验：必须同时通过核心电压/相角与全部辅助状态的投影 KKT 一阶最优性校验
                    nf_kkt_ok = False
                    if rhs is not None and rhs.size == x.size and H is not None and issparse(H):
                        dg_nf_ac = (
                            aat_solver.unregularized_diagonal()
                            if (
                                normal_operand is not None
                                and aat_solver is not None
                                and not used_box_pin_step
                                and not used_sw_curv
                                and not used_frozen_step
                            )
                            else None
                        )
                        if dg_nf_ac is None:
                            dg_nf_ac = sparse_col_sq_sum(H, weight)
                        if dg_nf_ac.size == rhs.size:
                            va_end_nf = min(int(self.base_switch_re), int(rhs.size))
                            core_nf = np.arange(va_end_nf, dtype=np.intp) if va_end_nf > 0 else None
                            va_kkt_nf, _all_kkt_nf = projected_box_kkt_residual(
                                x, rhs, dg_nf_ac, v_cols_box, self._effective_voltage_min(), float(self.voltage_max), core_cols=core_nf
                            )
                            nf_kkt_ok = bool(
                                va_kkt_nf <= max(2e-4, 200.0 * self.tol)
                                and _all_kkt_nf <= max(1e-3, 1000.0 * self.tol)
                            )
                    if nf_kkt_ok:
                        noise_floor_streak += 1
                        if noise_floor_streak >= 5:
                            conv_tag_e[0] = True
                            converged = True
                            final_quantities_current = bool(
                                factor_is_current_weights
                                and use_aat_normal_solver
                                and aat_solver is not None
                                and aat_solver.last_cholmod_factor is not None
                                and last_factor_x_disp <= 5e-2
                            )
                            break
                    else:
                        noise_floor_streak = 0
                else:
                    noise_floor_streak = 0
                    ref_lc_ac = obj_window_ac[-11] if len(obj_window_ac) >= 11 else obj_window_ac[0]
                    lc_win_chg = abs(ref_lc_ac - float(objective)) / max(abs(ref_lc_ac), 1.0)
                    if (
                        iteration >= 32
                        and (rel_obj_chg <= 5.0e-4 or lc_win_chg <= 5.0e-3)
                        and va_prev_rms_correction <= 2.5e-2
                        and max_correction >= self.tol
                    ):
                        limit_cycle_streak += 1
                        if limit_cycle_streak >= 8:
                            if _allow_curvature_stall_handoff:
                                curv_stall_exited = True
                                break
                            # 终末阶段原位核验有界约束 KKT 一阶最优性与自由切空间牛顿步：
                            # 必须在当前 x 上重算 H(x)（禁止沿用旧状态 H(x_old) 混算新残差）并通过切空间核验
                            if weight.size == residual.size and not _state_out_of_bounds(x):
                                _jb_lc = getattr(self, "_jacobian_builder", None)
                                _cc_lc = getattr(_jb_lc, "_cached_csr_matrix", None)
                                _sd_lc = _cc_lc.data.copy() if (_cc_lc is not None and hasattr(_cc_lc, "data")) else None
                                try:
                                    H_lc_raw = self.jacobian_sparse(x, measurement_plan_tables)
                                    H_lc = clone_csr_data_shallow(H_lc_raw) if issparse(H_lc_raw) else H_lc_raw
                                finally:
                                    if _cc_lc is not None and _sd_lc is not None and _cc_lc.data.shape == _sd_lc.shape:
                                        _cc_lc.data[:] = _sd_lc
                                if H_lc is not None and H_lc.shape[0] == residual.size:
                                    rhs_lc_raw = safe_weighted_normal_rhs(H_lc, weight, residual)
                                    rhs_lc = rhs_lc_raw.copy()
                                    dg_lc = sparse_col_sq_sum(H_lc, weight)
                                    if rhs_lc.size == x.size and dg_lc.size == x.size:
                                        vc_lc = np.arange(self.n_angle, self.base_switch_re, dtype=np.int64)
                                        ac_lc = np.arange(self.n_angle, dtype=np.int64)
                                        v_lo_eff_lc = self._effective_voltage_min()
                                        if vc_lc.size:
                                            rhs_lc[vc_lc[(x[vc_lc] <= v_lo_eff_lc + 1e-4) & (rhs_lc[vc_lc] < 0.0)]] = 0.0
                                            rhs_lc[vc_lc[(x[vc_lc] >= float(self.voltage_max) - 1e-4) & (rhs_lc[vc_lc] > 0.0)]] = 0.0
                                        sv_lc = np.abs(rhs_lc) / np.maximum(dg_lc, 1.0)
                                        va_g_lc = max(
                                            float(np.max(sv_lc[vc_lc])) if vc_lc.size else 0.0,
                                            float(np.max(sv_lc[ac_lc])) if ac_lc.size else 0.0,
                                        )
                                        all_g_lc = float(np.max(sv_lc)) if sv_lc.size else 0.0
                                        sw_tol_lc = max(5e-3, 5000.0 * self.tol) if (self.n_state > self.base_switch_re) else max(5e-4, 500.0 * self.tol)
                                        strict_g_lc = bool(va_g_lc <= max(1e-4, 100.0 * self.tol) and all_g_lc <= sw_tol_lc)
                                        polish_g_lc = bool(
                                            (not strict_g_lc)
                                            and lc_win_chg <= 2.0e-3
                                            and va_g_lc <= max(2.0e-3, 2000.0 * self.tol)
                                            and all_g_lc <= max(sw_tol_lc, 5.0e-3)
                                        )
                                        if strict_g_lc or polish_g_lc:
                                            va_end_lc = min(int(self.base_switch_re), int(x.size))
                                            core_lc = np.arange(va_end_lc, dtype=np.intp) if va_end_lc > 0 else None
                                            if strict_g_lc:
                                                tan_ok_lc, tan_dx_lc = verify_tangent_kkt_converged(
                                                    x,
                                                    rhs_lc_raw,
                                                    H_lc,
                                                    weight,
                                                    vc_lc,
                                                    v_lo_eff_lc,
                                                    float(self.voltage_max),
                                                    core_cols=core_lc,
                                                    tol=self.tol,
                                                    box_pin_cache=box_pin_cache,
                                                    obj_cur=float(objective),
                                                )
                                                if tan_ok_lc:
                                                    conv_tag_e[0] = True
                                                    converged = True
                                                    max_correction = min(max_correction, max(va_g_lc, all_g_lc, tan_dx_lc))
                                                    break
                                            if (
                                                not lc_tangent_polish_used
                                                and not ac_bdr_coarse_allowed
                                                and not _allow_curvature_stall_handoff
                                                and _max_iter_cap is None
                                            ):
                                                lc_tangent_polish_used = True
                                                _sw_n_lc = int(getattr(self, "n_switch_current", 0))
                                                _sw_ip_lc = np.asarray(getattr(self, "zero_current_i", ()), dtype=np.intp)
                                                _sw_re_lc = int(getattr(self, "base_switch_re", x.size))
                                                _sw_im_lc = int(getattr(self, "base_switch_im", x.size))

                                                def _eval_zr_t_lc(xv_t: np.ndarray):
                                                    zt_t = np.empty_like(z_est)
                                                    rt_t = np.empty_like(residual)
                                                    self.evaluate(xv_t, measurement_plan_tables, out=zt_t)
                                                    self._measurement_residual(z, zt_t, measurement_plan_tables, out=rt_t)
                                                    return zt_t, rt_t, float(self._weighted_objective(weight, rt_t))

                                                def _jac_t_lc(xv_t: np.ndarray):
                                                    _jb_t = getattr(self, "_jacobian_builder", None)
                                                    _cc_t = getattr(_jb_t, "_cached_csr_matrix", None)
                                                    _sd_t = _cc_t.data.copy() if (_cc_t is not None and hasattr(_cc_t, "data")) else None
                                                    try:
                                                        hp_t = self.jacobian_sparse(xv_t, measurement_plan_tables)
                                                        return clone_csr_data_shallow(hp_t) if issparse(hp_t) else hp_t
                                                    finally:
                                                        if _cc_t is not None and _sd_t is not None and _cc_t.data.shape == _sd_t.shape:
                                                            _cc_t.data[:] = _sd_t

                                                def _retract_sw_t_lc(xo_t: np.ndarray, xn_t: np.ndarray) -> None:
                                                    if _sw_n_lc > 0 and _sw_ip_lc.size == _sw_n_lc:
                                                        th_o_t, _ = self._unpack_state(xo_t)
                                                        th_n_t, _ = self._unpack_state(xn_t)
                                                        dth_t = np.remainder((th_n_t[_sw_ip_lc] - th_o_t[_sw_ip_lc]) + np.pi, 2.0 * np.pi) - np.pi
                                                        c_t, s_t = np.cos(dth_t), np.sin(dth_t)
                                                        ir_o = xo_t[_sw_re_lc : _sw_re_lc + _sw_n_lc]
                                                        ii_o = xo_t[_sw_im_lc : _sw_im_lc + _sw_n_lc]
                                                        br_t = ir_o + ((xn_t[_sw_re_lc : _sw_re_lc + _sw_n_lc] - ir_o) + ii_o * dth_t)
                                                        bi_t = ii_o + ((xn_t[_sw_im_lc : _sw_im_lc + _sw_n_lc] - ii_o) - ir_o * dth_t)
                                                        xn_t[_sw_re_lc : _sw_re_lc + _sw_n_lc] = br_t * c_t - bi_t * s_t
                                                        xn_t[_sw_im_lc : _sw_im_lc + _sw_n_lc] = br_t * s_t + bi_t * c_t

                                                tpol_lc = run_tangent_box_newton_polish(
                                                    x,
                                                    residual,
                                                    float(objective),
                                                    weight,
                                                    eval_zr_fn=_eval_zr_t_lc,
                                                    jac_fn=_jac_t_lc,
                                                    v_cols=vc_lc,
                                                    v_min=v_lo_eff_lc,
                                                    v_max=float(self.voltage_max),
                                                    core_cols=core_lc,
                                                    oob_fn=_state_out_of_bounds,
                                                    wrap_angles_fn=_wrap_ac_angles_s1,
                                                    retract_fn=_retract_sw_t_lc if _sw_n_lc > 0 else None,
                                                    tol=self.tol,
                                                    max_steps=24,
                                                    step_tol_mul=5000.0,
                                                    aux_tol_mul=20000.0,
                                                    pin_margin=1.0e-4,
                                                    box_pin_cache=box_pin_cache,
                                                )
                                                if tpol_lc is not None:
                                                    xt_l, zt_l, rt_l, ot_l, _st_l, dx_t_l, conv_t_l = tpol_lc
                                                    if np.isfinite(ot_l) and ot_l <= float(objective) and not _state_out_of_bounds(xt_l):
                                                        x = xt_l
                                                        z_est[:] = zt_l
                                                        residual[:] = rt_l
                                                        objective = float(ot_l)
                                                        residual_inf = (
                                                            float(np.linalg.norm(residual[active_weight_mask], np.inf))
                                                            if (active_weight_mask is not None and effective_n_meas)
                                                            else (float(np.max(np.abs(residual))) if (active_weight_mask is None and residual.size) else 0.0)
                                                        )
                                                        final_quantities_current = False
                                                        wb_solver = None
                                                        factor_is_current_weights = False
                                                        last_factor_x_disp = float("inf")
                                                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                                            aat_solver.invalidate_cached_factor()
                                                        normal_solver._last_superlu_factor = None
                                                        aa_accel.reset()
                                                        tr_ctrl.reset()
                                                        if conv_t_l:
                                                            conv_tag_e[0] = True
                                                            converged = True
                                                            max_correction = min(max_correction, max(va_g_lc, dx_t_l))
                                                            break
                                limit_cycle_streak = 4
                    else:
                        limit_cycle_streak = 0
                    if _allow_curvature_stall_handoff:
                        if rel_obj_chg <= 1.0e-2:
                            curv_stall_streak += 1
                        else:
                            curv_stall_streak = 0
                        ref_obj_w = obj_window_ac[-11] if len(obj_window_ac) >= 11 else obj_window_ac[0]
                        win_rel_drop = abs(ref_obj_w - float(objective)) / max(abs(ref_obj_w), 1.0)
                        _sec_cmin = _ac_secant_stage_min_iter()
                        if _sec_cmin is not None and max(va_max_correction, max_correction) >= 0.10:
                            # 步长仍剧烈变动（>=0.10）、尚未稳定落入下一同伦阶梯收敛盆地时，保持 32 步完整镇定窗口（全尺度不变）
                            _sec_cmin = None
                        if check_residual_curvature_damping_stall(
                            iteration,
                            max(va_max_correction, max_correction),
                            self.tol,
                            step_damping,
                            accepted_step,
                            curv_stall_streak,
                            win_rel_drop,
                            residual,
                            weight,
                            tight_mask=ac_tight_mask,
                            min_iter=32,
                            min_streak=8,
                            snr_gate=7.0,
                            min_outlier_u=11.0,
                            already_convexified_stage=(int(_allow_curvature_stall_handoff) >= 2),
                            convexified_min_iter=_sec_cmin,
                        ):
                            curv_stall_exited = True
                            break

            coarse_v_healthy = True
            if v_cols_box.size > 0:
                xv_c = x[v_cols_box]
                coarse_v_healthy = (
                    float(np.min(xv_c)) > v_min_bound + 0.05
                    and float(np.max(xv_c)) < v_max_bound - 0.05
                )
            if (
                ac_bdr_coarse_allowed
                and coarse_lb_sq is not None
                and coarse_non_pseudo_mask is not None
                and coarse_v_healthy
                and iteration >= 2
                and not used_woodbury_step
                and prev_rms_correction < 2e-2
                and max_correction < 5e-2
                and objective_change <= 0.05 * (abs(float(objective)) + 1.0)
                and H is not None
                and (
                    (
                        use_aat_normal_solver
                        and aat_solver is not None
                        and (aat_solver.last_cholmod_factor is not None or bool(getattr(aat_solver, "_last_factor_scaled", False)))
                    )
                    or (normal_solver.last_linear_factor is not None)
                )
            ):
                # 前期仍存在大批显性大坏数据时，主体已稳定即可安全提前结束注定被废弃的尾部磨步；
                # 改用 sqrt(w) * |r| >= sqrt(coarse_lb_sq) 避免超大残差平方上溢与 0.0 * Inf = NaN
                _w_cs_ac = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                _r_cs_ac = np.where(_w_cs_ac > 0.0, np.abs(residual), 0.0)
                _lb_cs_ac = math.sqrt(max(float(coarse_lb_sq), 0.0))
                strong_bad_cnt = int(
                    np.count_nonzero(
                        (np.sqrt(_w_cs_ac) * _r_cs_ac >= _lb_cs_ac) & coarse_non_pseudo_mask
                    )
                )
                if strong_bad_cnt >= 10:
                    coarse_stopped = True
                    final_quantities_current = bool(
                        factor_is_current_weights and aat_solver is not None and aat_solver.last_cholmod_factor is not None
                    )
                    break
            if (
                ac_bdr_coarse_allowed
                and not used_woodbury_step
                and not _state_out_of_bounds(x)
                and H is not None
            ):
                ac_tbl_bdr = self._common_measurement_plan_table(measurement_plan_tables).table
                ac_non_prot = (
                    ~self._bad_data_protected_mask(ac_tbl_bdr)
                    if (ac_tbl_bdr is not None and int(ac_tbl_bdr.idx.size) == n_meas)
                    else coarse_non_pseudo_mask
                )
                if check_inexact_bdr_newton_stop(
                    iteration,
                    max_correction,
                    prev_rms_correction,
                    objective_change,
                    objective,
                    residual,
                    weight,
                    non_protected_mask=ac_non_prot,
                    base_threshold=float(self.params.bad_threshold),
                    min_iter=12,
                    plateau_state=_bdr_plateau_state,
                ):
                    ac_inexact_bdr_streak = locals().get("ac_inexact_bdr_streak", 0) + 1
                    if ac_inexact_bdr_streak >= 2:
                        coarse_stopped = True
                        final_quantities_current = bool(
                            factor_is_current_weights and aat_solver is not None and aat_solver.last_cholmod_factor is not None
                        )
                        break
                else:
                    ac_inexact_bdr_streak = 0

        if (
            not converged
            and not getattr(self, "_in_endgame_polish", False)
            and not coarse_stopped
            and not curv_stall_exited
            and not ac_bdr_coarse_allowed
            and not _allow_curvature_stall_handoff
            and not _skip_terminal_alm
            and _max_iter_cap is None
            and eff_iter_limit >= 40
            and not _state_out_of_bounds(x)
        ):
            # 终局大残差负曲率谷底收尾：仅在主循环未收敛退出时触发（对已收敛算例零开销、零扰动）。
            # 采用全对角均质阻尼 (constraint_col_mask=None) 打破零注入切平面锁死，若直达驻点则收敛；
            # 若显著越岭迁移至新盆地则接 1 次短程热续解，必要时再补 1 次全对角 P-LBFGS 驻点收尾。
            if z_est_dirty:
                self.evaluate(x, measurement_plan_tables, out=z_est)
                self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
                objective = self._weighted_objective(weight, residual)
                z_est_dirty = False
            if np.isfinite(objective):
                a_cols_eg = np.arange(0, self.n_angle, dtype=np.int64)
                va_end_eg = min(int(self.base_switch_re), int(self.n_state))
                core_cols_eg = np.arange(va_end_eg, dtype=np.intp) if va_end_eg > 0 else None
                va_kkt_lim_eg = max(1.0e-4, 100.0 * self.tol)
                all_kkt_lim_eg = max(5.0e-3, 5000.0 * self.tol)

                def _eval_zr_eg(xv: np.ndarray):
                    zt = np.empty_like(z_est)
                    rt = np.empty_like(residual)
                    self.evaluate(xv, measurement_plan_tables, out=zt)
                    self._measurement_residual(z, zt, measurement_plan_tables, out=rt)
                    return zt, rt, float(self._weighted_objective(weight, rt))

                def _safe_jac_eg(xv: np.ndarray):
                    _jb_eg = getattr(self, "_jacobian_builder", None)
                    _cc_eg = getattr(_jb_eg, "_cached_csr_matrix", None)
                    _sd_eg = _cc_eg.data.copy() if (_cc_eg is not None and hasattr(_cc_eg, "data")) else None
                    try:
                        hp = self.jacobian_sparse(xv, measurement_plan_tables)
                        return clone_csr_data_shallow(hp) if issparse(hp) else hp
                    finally:
                        if _cc_eg is not None and _sd_eg is not None and _cc_eg.data.shape == _sd_eg.shape:
                            _cc_eg.data[:] = _sd_eg

                def _check_eg_stationary(xv: np.ndarray, rv: np.ndarray, cdx_v: float) -> Tuple[bool, float, float]:
                    if _state_out_of_bounds(xv) or not (np.isfinite(cdx_v) and cdx_v <= 5.0e-3):
                        return False, np.inf, np.inf
                    H_eg = _safe_jac_eg(xv)
                    if not issparse(H_eg) or int(H_eg.shape[1]) != int(xv.size):
                        return False, np.inf, np.inf
                    H_eg_csr = H_eg.tocsr()
                    w_pos_eg = np.maximum(weight, 0.0)
                    rhs_eg = np.asarray(H_eg_csr.T @ (w_pos_eg * rv), dtype=np.float64).ravel()
                    dg_eg = sparse_col_sq_sum(H_eg_csr, w_pos_eg)
                    va_k, all_k = projected_box_kkt_residual(
                        xv, rhs_eg, dg_eg, v_cols_box, v_min_bound, v_max_bound, core_cols=core_cols_eg, margin=5.0e-4
                    )
                    ok_st = bool(
                        np.isfinite(va_k)
                        and np.isfinite(all_k)
                        and va_k <= va_kkt_lim_eg
                        and all_k <= all_kkt_lim_eg
                    )
                    if ok_st:
                        obj_eg_cur = 0.5 * float(np.dot(w_pos_eg, rv * rv))
                        tan_ok_eg, _ = verify_tangent_kkt_converged(
                            xv,
                            rhs_eg,
                            H_eg_csr,
                            w_pos_eg,
                            v_cols_box,
                            v_min_bound,
                            v_max_bound,
                            core_cols=core_cols_eg,
                            tol=self.tol,
                            box_pin_cache=box_pin_cache,
                            step_tol_mul=5000.0,
                            aux_tol_mul=20000.0,
                            pin_margin=5.0e-4,
                            obj_cur=obj_eg_cur,
                        )
                        ok_st = bool(tan_ok_eg)
                    return ok_st, va_k, all_k

                def _run_eg_polish(reanchors: int) -> Tuple[bool, bool]:
                    nonlocal x, objective, final_quantities_current, converged, max_correction, factor_is_current_weights, wb_solver, gain, last_factor_x_disp
                    pol = run_frozen_h0_plbfgs_polish(
                        x,
                        float(objective),
                        weight,
                        eval_zr_fn=_eval_zr_eg,
                        jac_fn=_safe_jac_eg,
                        v_cols=v_cols_box.astype(np.int64, copy=False),
                        a_cols=a_cols_eg,
                        v_min=v_min_bound,
                        v_max=v_max_bound,
                        oob_fn=_state_out_of_bounds,
                        wrap_angles_fn=_wrap_ac_angles_s1,
                        retract_fn=ac_sw_retract_fn,
                        constraint_col_mask=None,
                        gp_fn=None,
                        beta=2.0e-2,
                        max_steps=40,
                        max_extend_steps=60,
                        max_reanchors=int(reanchors),
                        memory=16,
                        va_end=va_end_eg,
                        endgame_mode=True,
                        tol=self.tol,
                    )
                    if pol is None:
                        return False, False
                    x_e, z_e, r_e, o_e, _k_e, cdx_e = pol
                    if not (np.isfinite(o_e) and o_e <= objective and not _state_out_of_bounds(x_e)):
                        return False, False
                    x = x_e
                    z_est[:] = z_e
                    residual[:] = r_e
                    objective = float(o_e)
                    final_quantities_current = False
                    factor_is_current_weights = False
                    wb_solver = None
                    gain = None
                    last_factor_x_disp = float("inf")
                    if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                        aat_solver.invalidate_cached_factor()
                    normal_solver._last_superlu_factor = None
                    ok_st, va_k_st, _all_k_st = _check_eg_stationary(x, residual, cdx_e)
                    if ok_st:
                        conv_tag_e[0] = True
                        converged = True
                        max_correction = min(max_correction, max(va_k_st, cdx_e))
                        return True, True
                    return True, False

                eg_total_iters = int(iteration)
                eg_tail_done = False
                for _eg_cyc in range(2):
                    obj_before_eg = float(objective)
                    moved_eg, hit_eg = _run_eg_polish(reanchors=3)
                    if hit_eg:
                        eg_tail_done = True
                        break
                    if not moved_eg:
                        eg_tail_done = True
                        break
                    if objective >= 0.98 * obj_before_eg:
                        # 未发生显著盆地迁移：说明已在局部谷底，补 1 次轻量全对角 P-LBFGS 驻点收尾后退出
                        _run_eg_polish(reanchors=4)
                        eg_tail_done = True
                        break
                    # 显著越岭迁移至新盆地：执行 1 次防递归短程热续解 (上限 80 步)，并用快照隔离共享缓存与 H.data
                    if H is not None and issparse(H):
                        H = clone_csr_data_shallow(H)
                    _eg_rt_snap = snapshot_electric_bdr_runtime(self)
                    _eg_adopted = False
                    self._in_endgame_polish = True
                    try:
                        eg_gn_res = self.estimate(
                            measurements,
                            x0=x.copy(),
                            verbose=verbose,
                            final_diagnostics=final_diagnostics,
                            observability=observability,
                            _defer_observability=_defer_observability,
                            _weight_override=_weight_override,
                            _value_override=_value_override,
                            _skip_terminal_alm=_skip_terminal_alm,
                            _max_iter_cap=80,
                        )
                        eg_total_iters += int(eg_gn_res.iterations)
                        if eg_gn_res.converged:
                            _eg_adopted = True
                            eg_gn_res.iterations = eg_total_iters
                            _release_ac_local_pardiso()
                            if solve_profile_start is not None:
                                self._record_profile_time("solve.total", time.perf_counter() - solve_profile_start)
                            return eg_gn_res
                        if (
                            np.isfinite(eg_gn_res.objective)
                            and eg_gn_res.objective < objective
                            and not _state_out_of_bounds(eg_gn_res.x)
                        ):
                            _eg_adopted = True
                            x = eg_gn_res.x.copy()
                            self.evaluate(x, measurement_plan_tables, out=z_est)
                            self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
                            objective = float(self._weighted_objective(weight, residual))
                            residual_inf = (
                                float(np.linalg.norm(residual[active_weight_mask], np.inf))
                                if (active_weight_mask is not None and effective_n_meas)
                                else (float(np.max(np.abs(residual))) if (active_weight_mask is None and residual.size) else 0.0)
                            )
                            final_quantities_current = False
                            wb_solver = None
                            factor_is_current_weights = False
                            last_factor_x_disp = float("inf")
                    finally:
                        self._in_endgame_polish = False
                        if not _eg_adopted:
                            restore_electric_bdr_runtime(self, _eg_rt_snap, invalidate_factors=True)
                            final_quantities_current = False
                            factor_is_current_weights = False
                            last_factor_x_disp = float("inf")
                            wb_solver = None
                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                        if normal_solver is not None and hasattr(normal_solver, "_last_superlu_factor"):
                            normal_solver._last_superlu_factor = None
                if not converged:
                    _sw_n_eg = int(getattr(self, "n_switch_current", 0))
                    _sw_ip_eg = np.asarray(getattr(self, "zero_current_i", ()), dtype=np.intp)
                    _sw_re_eg = int(getattr(self, "base_switch_re", x.size))
                    _sw_im_eg = int(getattr(self, "base_switch_im", x.size))

                    def _retract_sw_eg_tn(xo_t: np.ndarray, xn_t: np.ndarray) -> None:
                        if _sw_n_eg > 0 and _sw_ip_eg.size == _sw_n_eg:
                            th_o_t, _ = self._unpack_state(xo_t)
                            th_n_t, _ = self._unpack_state(xn_t)
                            dth_t = np.remainder((th_n_t[_sw_ip_eg] - th_o_t[_sw_ip_eg]) + np.pi, 2.0 * np.pi) - np.pi
                            c_t, s_t = np.cos(dth_t), np.sin(dth_t)
                            ir_o = xo_t[_sw_re_eg : _sw_re_eg + _sw_n_eg]
                            ii_o = xo_t[_sw_im_eg : _sw_im_eg + _sw_n_eg]
                            br_t = ir_o + ((xn_t[_sw_re_eg : _sw_re_eg + _sw_n_eg] - ir_o) + ii_o * dth_t)
                            bi_t = ii_o + ((xn_t[_sw_im_eg : _sw_im_eg + _sw_n_eg] - ii_o) - ir_o * dth_t)
                            xn_t[_sw_re_eg : _sw_re_eg + _sw_n_eg] = br_t * c_t - bi_t * s_t
                            xn_t[_sw_im_eg : _sw_im_eg + _sw_n_eg] = br_t * s_t + bi_t * c_t

                    tpol_eg = run_tangent_box_newton_polish(
                        x,
                        residual,
                        float(objective),
                        weight,
                        eval_zr_fn=_eval_zr_eg,
                        jac_fn=_safe_jac_eg,
                        v_cols=v_cols_box,
                        v_min=v_min_bound,
                        v_max=v_max_bound,
                        core_cols=core_cols_eg,
                        oob_fn=_state_out_of_bounds,
                        wrap_angles_fn=_wrap_ac_angles_s1,
                        retract_fn=_retract_sw_eg_tn if _sw_n_eg > 0 else None,
                        tol=self.tol,
                        max_steps=28,
                        step_tol_mul=5000.0,
                        aux_tol_mul=20000.0,
                        pin_margin=1.0e-4,
                        box_pin_cache=box_pin_cache,
                    )
                    if tpol_eg is not None:
                        xt_e, zt_e, rt_e, ot_e, _st_e, dx_t_e, conv_t_e = tpol_eg
                        if np.isfinite(ot_e) and ot_e <= float(objective) and not _state_out_of_bounds(xt_e):
                            x = xt_e
                            z_est[:] = zt_e
                            residual[:] = rt_e
                            objective = float(ot_e)
                            residual_inf = (
                                float(np.linalg.norm(residual[active_weight_mask], np.inf))
                                if (active_weight_mask is not None and effective_n_meas)
                                else (float(np.max(np.abs(residual))) if (active_weight_mask is None and residual.size) else 0.0)
                            )
                            final_quantities_current = False
                            wb_solver = None
                            factor_is_current_weights = False
                            last_factor_x_disp = float("inf")
                            if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                aat_solver.invalidate_cached_factor()
                            normal_solver._last_superlu_factor = None
                            if conv_t_e:
                                conv_tag_e[0] = True
                                converged = True
                                max_correction = min(max_correction, dx_t_e)
                if (not converged) and (not eg_tail_done) and (not _state_out_of_bounds(x)):
                    _run_eg_polish(reanchors=4)

        if (not converged) and (not weak_pseudo_homotopy_done) and _max_iter_cap is None:
            ph_tail = _try_ac_weak_pseudo_homotopy_continuation(float(objective), iteration, require_converged=True)
            if ph_tail is not None and bool(ph_tail.converged):
                _release_ac_local_pardiso()
                return ph_tail
            # 尾部同伦续拓未采纳时，强制使外层因子与缓存标志失效，杜绝下游复用脏雅可比/脏因子
            final_quantities_current = False
            factor_is_current_weights = False
            last_factor_x_disp = float("inf")
            if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                aat_solver.invalidate_cached_factor()
            normal_solver._last_superlu_factor = None

        if not converged and flat_restart_enabled and _max_iter_cap is None:
            _release_ac_local_pardiso()
            restart_result = self.estimate(
                measurements,
                x0=self._file_state(),
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                observability=observability,
            )
            restart_result.iterations += iteration
            return restart_result

        if z_est_dirty:
            start = time.perf_counter() if self.profile_enabled else None
            self.evaluate(x, measurement_plan_tables, out=z_est)
            if start is not None:
                self._record_profile_time("solve.evaluate", time.perf_counter() - start)
            start = time.perf_counter() if self.profile_enabled else None
            self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
            objective = self._weighted_objective(weight, residual)
            if start is not None:
                self._record_profile_time("solve.final_residual_objective", time.perf_counter() - start)
        alm_was_skipped = False
        alm_did_update_x = False
        projection_check = None

        def _try_run_ac_terminal_alm(*, refresh_jacobian: bool = False) -> None:
            nonlocal x, objective, residual_inf, final_quantities_current
            nonlocal alm_was_skipped, alm_did_update_x, wb_solver, H, gain, projection_check
            ac_tbl_alm = self._common_measurement_plan_table(measurement_plan_tables).table
            if ac_tbl_alm is None or int(ac_tbl_alm.idx.size) != n_meas:
                return
            ac_dt_alm = np.asarray(ac_tbl_alm.device_type_code, dtype=np.int16)
            ac_mt_alm = np.asarray(
                getattr(ac_tbl_alm, "meas_type_code", np.zeros(n_meas, dtype=np.int16)),
                dtype=np.int16,
            )
            ac_val_alm = np.asarray(ac_tbl_alm.valid, dtype=bool)
            ac_cons_mask = (
                (ac_dt_alm == DEVICE_TYPE_ACPowerBalance)
                | ((ac_dt_alm == DEVICE_TYPE_ACACConverter) & (ac_mt_alm == MEAS_TYPE_P_LOSS_BALANCE))
            )
            ac_zi_rows = select_tight_equality_rows(
                ac_cons_mask & ac_val_alm,
                weight,
                min_hard_weight=1.0e4,
            )
            if ac_zi_rows.size <= 0:
                return
            best_ac_zi = float(np.max(np.abs(residual[ac_zi_rows])))
            if not (np.isfinite(best_ac_zi) and best_ac_zi > 5.0e-5):
                return
            if _skip_terminal_alm:
                alm_was_skipped = True
                return

            def _clip_ac_alm(_xb_a: np.ndarray, raw_a: np.ndarray) -> np.ndarray:
                out_a = raw_a.copy()
                if self.base_switch_re > self.n_angle:
                    out_a[self.n_angle : self.base_switch_re] = np.clip(
                        out_a[self.n_angle : self.base_switch_re], v_min_bound, v_max_bound
                    )
                if self.n_angle > 0:
                    out_a[: self.n_angle] = np.clip(
                        out_a[: self.n_angle], a_min_bound, a_max_bound
                    )
                return out_a

            def _eval_ac_alm(cand_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                ze_a = np.empty_like(z_est)
                res_a = np.empty_like(residual)
                self.evaluate(cand_a, measurement_plan_tables, out=ze_a)
                self._measurement_residual(z, ze_a, measurement_plan_tables, out=res_a)
                return ze_a, res_a

            def _jac_ac_alm_safe(xv: np.ndarray):
                # 隔离共享 CSR 缓冲 data，防止 ALM 试算未采纳时污染外层 H.data
                H_alm_a = self.jacobian_sparse(xv, measurement_plan_tables)
                return clone_csr_data_shallow(H_alm_a) if issparse(H_alm_a) else H_alm_a

            projection_check = ElectricProjectionCheck()
            x_ap, ze_ap, res_ap, did_ap, _final_ac_zi = run_equilibrated_alm_manifold_projection(
                x,
                z_est,
                residual,
                weight,
                ac_zi_rows,
                evaluate_fn=_eval_ac_alm,
                jacobian_fn=_jac_ac_alm_safe,
                electric_check=projection_check,
                clip_bounds_fn=_clip_ac_alm,
                valid_state_fn=lambda xv: not _state_out_of_bounds(xv),
                tol_eq=1.0e-5,
                gamma=1.0e3,
                max_outer=(3 if not converged else 4),
                max_inner=3,
            )
            if did_ap:
                x = x_ap
                z_est[:] = ze_ap
                residual[:] = res_ap
                objective = self._weighted_objective(weight, residual)
                residual_inf = (
                    float(np.linalg.norm(residual[active_weight_mask], np.inf))
                    if active_weight_mask is not None
                    else (float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0)
                )
                final_quantities_current = False
                alm_did_update_x = True
                wb_solver = None
                if refresh_jacobian:
                    H = self.jacobian_sparse(x, measurement_plan_tables)
                    gain = (H.T @ (diags(weight) @ H)).tocsr() if self.n_state <= 5000 else None
            else:
                final_quantities_current = False

        # 有界约束 KKT 驻点核验（置于终末 ALM 投影与终末因子刷新之前，与 dc_se 保持一致，避免升格后因子与状态失配）
        hit_ac_iter_cap = bool(_max_iter_cap is not None and iteration >= eff_iter_limit)
        vc_chk_pre = np.arange(self.n_angle, self.base_switch_re, dtype=np.int64)
        v_lo_eff_fin = self._effective_voltage_min()
        has_ac_wall_pin = bool(
            vc_chk_pre.size
            and np.any(
                (x[vc_chk_pre] <= v_lo_eff_fin + 1e-3)
                | (x[vc_chk_pre] >= float(self.voltage_max) - 1e-3)
            )
        )
        has_sw_aux = bool(self.n_state > self.base_switch_re)
        if (
            (not converged)
            and (not coarse_stopped)
            and (not bdr_inexact_stopped)
            and (not curv_stall_exited)
            and ((not hit_ac_iter_cap) or ((not ac_bdr_coarse_allowed) and iteration >= 24))
            and (curvature_damping_active or step_damping > 0.0 or has_ac_wall_pin or ((not ac_bdr_coarse_allowed) and iteration >= 24))
            and iteration >= 3
            and np.isfinite(objective)
            and (
                va_max_correction <= (0.15 if (has_ac_wall_pin or has_sw_aux) else 5.0e-3)
                or force_lm_damping >= 100.0
                or ((not ac_bdr_coarse_allowed) and va_prev_rms_correction <= 5.0e-3)
            )
            and not _state_out_of_bounds(x)
        ):
            H_kkt = H if (final_quantities_current and H is not None) else self.jacobian_sparse(x, measurement_plan_tables)
            w_chk = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
            if H_kkt is not None and H_kkt.shape[0] == residual.size and w_chk.size == residual.size:
                r_chk_safe = np.where(w_chk > 0.0, residual, 0.0)
                rhs_chk_raw = np.asarray(H_kkt.T @ (w_chk * r_chk_safe), dtype=np.float64).ravel()
                rhs_chk = rhs_chk_raw.copy()
                dg_chk = sparse_col_sq_sum(H_kkt, w_chk)
                if rhs_chk.size == x.size and dg_chk.size == x.size:
                    vc_chk = vc_chk_pre
                    ac_chk = np.arange(self.n_angle, dtype=np.int64)
                    if vc_chk.size:
                        v_pin_lo = vc_chk[(x[vc_chk] <= v_lo_eff_fin + 1e-4) & (rhs_chk[vc_chk] < 0.0)]
                        v_pin_hi = vc_chk[(x[vc_chk] >= float(self.voltage_max) - 1e-4) & (rhs_chk[vc_chk] > 0.0)]
                        if v_pin_lo.size:
                            rhs_chk[v_pin_lo] = 0.0
                        if v_pin_hi.size:
                            rhs_chk[v_pin_hi] = 0.0
                    sv_chk = np.abs(rhs_chk) / np.maximum(dg_chk, 1.0)
                    va_g_chk = 0.0
                    if vc_chk.size:
                        va_g_chk = max(va_g_chk, float(np.max(sv_chk[vc_chk])))
                    if ac_chk.size:
                        va_g_chk = max(va_g_chk, float(np.max(sv_chk[ac_chk])))
                    all_g_chk = float(np.max(sv_chk)) if sv_chk.size else 0.0
                    sw_tol_chk = max(5e-3, 5000.0 * self.tol) if has_sw_aux else max(5e-4, 500.0 * self.tol)
                    if va_g_chk <= max(1e-4, 100.0 * self.tol) and all_g_chk <= sw_tol_chk:
                        va_end_fin = min(int(self.base_switch_re), int(x.size))
                        core_fin = np.arange(va_end_fin, dtype=np.intp) if va_end_fin > 0 else None
                        tan_ok_fin, tan_dx_fin = verify_tangent_kkt_converged(
                            x,
                            rhs_chk_raw,
                            H_kkt,
                            w_chk,
                            vc_chk,
                            v_lo_eff_fin,
                            float(self.voltage_max),
                            core_cols=core_fin,
                            tol=self.tol,
                            box_pin_cache=box_pin_cache,
                            step_tol_mul=5000.0,
                            aux_tol_mul=20000.0,
                            obj_cur=float(objective),
                        )
                        if tan_ok_fin:
                            conv_tag_e[0] = True
                            converged = True
                            max_correction = min(max_correction, max(va_g_chk, all_g_chk, tan_dx_fin))

        # 平启动伪局部极小值检测与抗粗差 2 步 Huber-IRLS 直流线性化相角 + 清洗实测电压凸热启逃逸：
        # 在重载/大相角/强边界漂移（如 case2869/case7336/case9241/sc4_boundary_shift）下，
        # 平启动 (V=1, θ=0) 可能掉入非凸伪局部驻点（哪怕相对权值下 obj 仅 10~150，局部也会爆发数十条假残差）；
        # 在首次平启动求解（含 BDR 首轮粗筛态）检测到低电压、大相角、高 J/dof 或局部残差集群爆发时，
        # 利用 2 步抗粗差 Huber-IRLS 直流有功子块线性求解全局凸相角 + 清洗实测电压重启动一次，严格择低目标值采纳。
        if (
            (converged or coarse_stopped)
            and not getattr(self, "_in_dc_hot_escape", False)
            and self.flat_start
            and x0 is None
            and self.n_angle > 0
            and np.isfinite(objective)
            and float(objective) > 1.0
        ):
            ac_tbl_esc = self._common_measurement_plan_table(measurement_plan_tables).table
            if ac_tbl_esc is not None and int(ac_tbl_esc.idx.size) == int(weight.size):
                esc_dt = np.asarray(ac_tbl_esc.device_type_code, dtype=np.int16)
                esc_mt = np.asarray(ac_tbl_esc.meas_type_code, dtype=np.int16)
                esc_st = measurement_table_status_code(ac_tbl_esc)
                real_esc_m = (
                    (weight > 0.5)
                    & (esc_st != MEAS_STATUS_PSEUDO)
                    & (esc_dt != DEVICE_TYPE_ACPowerBalance)
                )
                n_real_esc = int(np.count_nonzero(real_esc_m))
                dof_esc = max(n_real_esc - int(self.n_state), 1)
                _v_esc_cur = x[self.n_angle : self.base_switch_re] if self.base_switch_re > self.n_angle else np.empty(0)
                _low_v_flag = bool(_v_esc_cur.size and float(np.min(_v_esc_cur)) < 0.78)
                _big_a_flag = bool(self.n_angle > 0 and float(np.max(np.abs(x[: self.n_angle]))) > 1.15)
                _u_real_esc = np.sqrt(weight[real_esc_m]) * np.abs(residual[real_esc_m]) if n_real_esc > 0 else np.empty(0)
                _hi_res_flag = bool(_u_real_esc.size and float(np.percentile(_u_real_esc, 75.0)) > 4.0)
                _cluster_burst_flag = bool(
                    _u_real_esc.size >= 50
                    and float(np.max(_u_real_esc)) > 8.0
                    and int(np.count_nonzero(_u_real_esc > 3.5)) >= 6
                )
                _legacy_hi_obj = bool(
                    float(objective) > 500.0
                    and n_real_esc > int(self.n_state)
                    and (float(objective) / float(dof_esc)) > 15.0
                )
                _chi2_density_esc = (
                    (2.0 * float(objective) / float(n_real_esc))
                    if n_real_esc > 0
                    else float("inf")
                )
                # 已精确收敛且整体加权卡方密度极低（如欧洲万节点网自然大相角潮流真解 J/m < 0.5），
                # 单纯 |theta| > 1.15 rad 属于正常物理大跨度相角，严禁误触发昂贵 DC 重启动
                _big_a_suspicious = bool(
                    _big_a_flag
                    and (
                        (not converged)
                        or _hi_res_flag
                        or _cluster_burst_flag
                        or (_chi2_density_esc > 0.5)
                    )
                )
                _low_v_suspicious = bool(
                    _low_v_flag
                    and (
                        (not converged)
                        or _hi_res_flag
                        or (_chi2_density_esc > 0.5)
                    )
                )
                # BDR 坏数据检测模式下，少量粗差 (>=6 条) 属预期坏数据风暴而非相角错盆地，
                # 仅在未收敛、全局高卡方密度或非 BDR 纯估计模式下才由 _cluster_burst_flag 触发昂贵 DC 热启重算
                _cluster_burst_suspicious = bool(
                    _cluster_burst_flag
                    and (
                        (_coarse_bad_data_threshold is None)
                        or (not converged and not coarse_stopped)
                        or (_chi2_density_esc > 0.5)
                    )
                )
                _need_dc_esc = (
                    not (coarse_stopped and _chi2_density_esc <= 0.25)
                    and (
                        (_legacy_hi_obj and (_low_v_flag or _big_a_flag or _hi_res_flag))
                        or _low_v_suspicious
                        or _big_a_suspicious
                        or _cluster_burst_suspicious
                    )
                )
                if _need_dc_esc:
                    try:
                        if H is not None and issparse(H):
                            H = clone_csr_data_shallow(H)
                        _dc_esc_rt_snap = snapshot_electric_bdr_runtime(self)
                        _dc_esc_adopted = False
                        try:
                            x_dc_hot = self.initial_state(flat=True)
                            # 1) 实测有效 ACNode 电压幅值中位数清洗注入（抗单点坏电压表，严限于 [0.80, 1.25]）
                            v_lo_esc = max(0.80, float(v_min_bound))
                            v_hi_esc = min(1.25, float(v_max_bound))
                            v_meas_m = (
                                (esc_dt == DEVICE_TYPE_ACNode)
                                & (esc_mt == MEAS_TYPE_V)
                                & (esc_st != MEAS_STATUS_PSEUDO)
                                & (weight > 0.5)
                                & np.isfinite(z)
                                & (z >= v_lo_esc)
                                & (z <= v_hi_esc)
                            )
                            node_plan_pos_esc = getattr(self, "_ac_node_plan_pos", None)
                            if np.any(v_meas_m) and getattr(ac_tbl_esc, "device_pos", None) is not None and node_plan_pos_esc is not None:
                                _dp_esc = np.asarray(ac_tbl_esc.device_pos, dtype=np.int64)
                                _v_rows_e = np.flatnonzero(v_meas_m)
                                _n_nodes_e = int(self.n_nodes)
                                _v_buckets: Dict[int, List[float]] = {}
                                for _vr in _v_rows_e.tolist():
                                    _raw_dp = int(_dp_esc[_vr])
                                    if 0 <= _raw_dp < int(node_plan_pos_esc.size):
                                        _bp = int(node_plan_pos_esc[_raw_dp])
                                        if 0 <= _bp < _n_nodes_e:
                                            _v_buckets.setdefault(_bp, []).append(float(z[_vr]))
                                for _bp, _vlist in _v_buckets.items():
                                    _vc = int(self.voltage_col[_bp]) if _bp < self.voltage_col.size else -1
                                    if 0 <= _vc < x_dc_hot.size:
                                        x_dc_hot[_vc] = float(np.median(_vlist))
                            # 2) 2 步抗粗差 Huber-IRLS 直流线性化有功子块求解全局凸相角初值（免疫 7.5% 坏数据风暴）
                            p_mt_codes = (
                                MEAS_TYPE_P_FROM,
                                MEAS_TYPE_P_TO,
                                MEAS_TYPE_P_THIRD,
                                MEAS_TYPE_P_GEN,
                                MEAS_TYPE_P_LOAD,
                                MEAS_TYPE_P_BALANCE,
                            )
                            p_rows_e = np.flatnonzero(
                                np.isin(esc_mt, p_mt_codes)
                                & (esc_st != MEAS_STATUS_PSEUDO)
                                & (weight > 0.0)
                                & np.isfinite(z)
                            )
                            if p_rows_e.size >= self.n_angle:
                                z_dc0 = np.empty_like(z_est)
                                r_dc0 = np.empty_like(residual)
                                self.evaluate(x_dc_hot, measurement_plan_tables, out=z_dc0)
                                self._measurement_residual(z, z_dc0, measurement_plan_tables, out=r_dc0)
                                H_dc0 = self.jacobian_sparse(x_dc_hot, measurement_plan_tables)
                                if issparse(H_dc0) and int(H_dc0.shape[1]) >= self.n_angle:
                                    # 过滤对相角偏导恒为 0 的显式功率状态观测行（如 P_GEN/P_LOAD），防其拉偏 Huber MAD 尺度
                                    H_th_raw = H_dc0.tocsr()[p_rows_e, : self.n_angle]
                                    nz_th_m = np.diff(H_th_raw.indptr) > 0
                                    p_rows_nz = p_rows_e[nz_th_m]
                                    H_th_dc = H_th_raw[nz_th_m].tocsc() if p_rows_nz.size >= self.n_angle else None
                                    dth_dc = None
                                    if H_th_dc is not None:
                                        w_p_base = np.minimum(weight[p_rows_nz], 1.0e4)
                                        r_p_dc = np.asarray(r_dc0[p_rows_nz], dtype=np.float64)
                                        w_p_dc = w_p_base.copy()
                                        _th_solver = NormalEquationSolver(assume_fixed_pattern=True)
                                        try:
                                            for _irls_k in range(2):
                                                G_th = (H_th_dc.T @ (diags(w_p_dc) @ H_th_dc)).tocsc()
                                                dg_th = np.maximum(np.asarray(G_th.diagonal(), dtype=np.float64), 1.0)
                                                G_th = G_th + diags(1.0e-4 * dg_th, format="csc")
                                                rhs_th = np.asarray(H_th_dc.T @ (w_p_dc * r_p_dc), dtype=np.float64).ravel()
                                                dth_try, _ = _th_solver.solve(G_th, rhs_th, return_factor_diag=False)
                                                if dth_try is None or dth_try.size != self.n_angle or not np.all(np.isfinite(dth_try)):
                                                    break
                                                dth_dc = dth_try
                                                if _irls_k == 0:
                                                    # Huber-IRLS 抗粗差重权：按线性拟合残差中位绝对偏差自适应降权粗差有功量测
                                                    res_lin = r_p_dc - np.asarray(H_th_dc @ dth_dc, dtype=np.float64).ravel()
                                                    u_lin = np.sqrt(np.maximum(w_p_base, 1.0e-12)) * np.abs(res_lin)
                                                    mad_lin = max(1.4826 * float(np.median(u_lin)), 1.0)
                                                    k_hub = 2.5 * mad_lin
                                                    w_p_dc = np.where(u_lin > k_hub, w_p_base * (k_hub / np.maximum(u_lin, 1.0e-12)), w_p_base)
                                        finally:
                                            if hasattr(_th_solver, "_reset_pardiso"):
                                                _th_solver._reset_pardiso()
                                    if dth_dc is not None and dth_dc.size == self.n_angle and np.all(np.isfinite(dth_dc)):
                                        x_dc_hot[: self.n_angle] = np.clip(
                                            x_dc_hot[: self.n_angle] + dth_dc,
                                            float(a_min_bound),
                                            float(a_max_bound),
                                        )
                            if not _state_out_of_bounds(x_dc_hot):
                                # 先做 O(m) 初值目标健全性检查：若当前已收敛且直流线性初值把目标炸高 5 个量级以上，直接跳过无效重启动
                                _dc_hot_viable = True
                                if converged:
                                    _z_dch = np.empty_like(z_est)
                                    _r_dch = np.empty_like(residual)
                                    self.evaluate(x_dc_hot, measurement_plan_tables, out=_z_dch)
                                    self._measurement_residual(z, _z_dch, measurement_plan_tables, out=_r_dch)
                                    _obj_dch = float(self._weighted_objective(weight, _r_dch))
                                    if (not np.isfinite(_obj_dch)) or _obj_dch > max(1.0e5 * (float(objective) + 1.0), 1.0e7):
                                        _dc_hot_viable = False
                                if _dc_hot_viable:
                                    _esc_cap = (
                                        min(int(_max_iter_cap), 40)
                                        if _max_iter_cap is not None
                                        else min(int(self.max_iter), 40)
                                    )
                                    self._in_dc_hot_escape = True
                                    try:
                                        dc_esc_res = self.estimate(
                                            measurements,
                                            x0=x_dc_hot,
                                            verbose=verbose,
                                            final_diagnostics=final_diagnostics,
                                            observability=observability,
                                            _defer_observability=_defer_observability,
                                            _weight_override=_weight_override,
                                            _value_override=_value_override,
                                            _skip_terminal_alm=True,
                                            _max_iter_cap=_esc_cap,
                                            _coarse_bad_data_threshold=_coarse_bad_data_threshold,
                                        )
                                    finally:
                                        self._in_dc_hot_escape = False
                                    _dc_esc_better = (
                                        np.isfinite(dc_esc_res.objective)
                                        and (
                                            (
                                                (
                                                    dc_esc_res.converged
                                                    or ((not converged) and getattr(dc_esc_res, "_coarse_stopped", False))
                                                    or (not converged)
                                                )
                                                and float(dc_esc_res.objective) < float(objective) - 1.0e-4 * (abs(float(objective)) + 1.0)
                                            )
                                            or (
                                                dc_esc_res.converged
                                                and (not converged)
                                                and float(dc_esc_res.objective) <= 1.02 * float(objective)
                                            )
                                        )
                                    )
                                    if _dc_esc_better:
                                        _dc_esc_adopted = True
                                        if (
                                            (not _skip_terminal_alm)
                                            and bool(getattr(dc_esc_res, "_alm_skipped", False))
                                            and (not bool(getattr(dc_esc_res, "_coarse_stopped", False)))
                                        ):
                                            dc_esc_res = self._apply_ac_terminal_projection(
                                                dc_esc_res,
                                                measurement_plan_tables,
                                                weight,
                                                value_override=_value_override,
                                            )
                                        if solve_profile_start is not None:
                                            self._record_profile_time("solve.total", time.perf_counter() - solve_profile_start)
                                        return dc_esc_res
                        finally:
                            if not _dc_esc_adopted:
                                restore_electric_bdr_runtime(self, _dc_esc_rt_snap, invalidate_factors=True)
                                final_quantities_current = False
                                factor_is_current_weights = False
                                last_factor_x_disp = float("inf")
                                wb_solver = None
                                cached_cholmod_factor_override = None
                                if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                    aat_solver.invalidate_cached_factor()
                                if normal_solver is not None and hasattr(normal_solver, "_last_superlu_factor"):
                                    normal_solver._last_superlu_factor = None
                            else:
                                _release_ac_local_pardiso()
                    except Exception as _esc_exc:
                        warn_suppressed_exception("ACStateEstimator.dc_hot_escape", _esc_exc)

        # 交流全有效母线基尔霍夫功率守恒行终末增广拉格朗日（ALM）精修：不放大主迭代条件数即可消除混联与强粗差牵拉
        ac_alm_ready = (
            (
                converged
                or (
                    iteration >= 8
                    and np.isfinite(objective)
                    and (max_correction <= 1.0 or prev_rms_correction <= 5.0e-2)
                    and not _state_out_of_bounds(x)
                )
            )
            and (not coarse_stopped)
        )
        if ac_alm_ready:
            _try_run_ac_terminal_alm(refresh_jacobian=False)
        _release_ac_local_pardiso()
        # 平启动低电压-大相角分岔局部极小检测与重锚逃逸（置于终末因子刷新之前，避免先分解后逃逸浪费或失败回滚丢失终末因子）：
        if (
            self.flat_start
            and x0 is None
            and not getattr(self, "_in_lv_bifurcation_escape", False)
            and not coarse_stopped
            and _max_iter_cap is None
            and not bdr_inexact_stopped
            and np.isfinite(objective)
            and float(objective) > 1.0
            and self.n_nodes >= 10
            and self.voltage_col.size == self.n_nodes
        ):
            try:
                _th_lv, _v_lv = self._unpack_state(x)[:2]
                _nvm = self._node_voltage_measurements()
                if _nvm and _v_lv.size == self.n_nodes:
                    _id2pos_lv = {int(_bid): int(_p) for _p, _bid in enumerate(np.asarray(self._ac_node_ids, dtype=np.int64).tolist())}
                    _v_meas_arr = np.full(self.n_nodes, np.nan, dtype=np.float64)
                    for _bid_k, _vm_v in _nvm.items():
                        _ni = _id2pos_lv.get(int(_bid_k), -1)
                        if 0 <= _ni < self.n_nodes and np.isfinite(float(_vm_v)):
                            _v_meas_arr[_ni] = float(_vm_v)
                    _has_vm = np.isfinite(_v_meas_arr)
                    _lv_core = _has_vm & (_v_lv < 0.78) & (_v_meas_arr >= 0.85) & ((_v_meas_arr - _v_lv) > 0.22)
                    _n_lv_core = int(np.count_nonzero(_lv_core))
                    _n_healthy = int(np.count_nonzero(_v_lv >= 0.90))
                    # 仅在未收敛、或全局加权卡方密度显著偏高 (>0.25)、或低电压核心失配占比达标时触发重锚逃逸，
                    # 杜绝万节点极稀疏盲区已收敛极优解（J/dof ~ 0.005）因 2 个边缘低电压点白跑整套 130+ 步全尺寸重算
                    _lv_chi2_density = (2.0 * float(objective) / float(max(int(np.count_nonzero(weight > 0.5)), 1)))
                    _lv_worth_retry = bool(
                        (not converged)
                        or (_lv_chi2_density > 0.25)
                        or (_n_lv_core >= max(4, int(0.02 * self.n_nodes)) and float(objective) >= 50.0)
                    )
                    if _lv_worth_retry and _n_lv_core >= 2 and _n_healthy >= max(4, self.n_nodes // 4):
                        _x_reseed = self.initial_state().copy()
                        _vc_rs = self.voltage_col
                        _vm_pos = (_vc_rs >= 0) & _has_vm
                        if bool(np.any(_vm_pos)):
                            _x_reseed[_vc_rs[_vm_pos]] = np.clip(_v_meas_arr[_vm_pos], v_min_bound + 1e-4, v_max_bound - 1e-4)
                        if H is not None and issparse(H):
                            H = clone_csr_data_shallow(H)
                        _esc_rt_snap = snapshot_electric_bdr_runtime(self)
                        self._in_lv_bifurcation_escape = True
                        _esc_adopted = False
                        try:
                            _esc_res = self.estimate(
                                measurements=measurements,
                                x0=_x_reseed,
                                verbose=verbose,
                                final_diagnostics=final_diagnostics,
                                observability=observability,
                                _defer_observability=_defer_observability,
                                _weight_override=_weight_override,
                                _value_override=_value_override,
                                _hint_lm_damping=0.1,
                                _skip_terminal_alm=_skip_terminal_alm,
                                _max_iter_cap=_max_iter_cap,
                            )
                            if (
                                _esc_res is not None
                                and (_esc_res.converged or (not converged))
                                and np.isfinite(float(_esc_res.objective))
                                and float(_esc_res.objective) < 0.5 * float(objective)
                                and _esc_res.x is not None
                                and not _state_out_of_bounds(_esc_res.x)
                            ):
                                _esc_adopted = True
                                return _esc_res
                        finally:
                            self._in_lv_bifurcation_escape = False
                            if not _esc_adopted:
                                restore_electric_bdr_runtime(self, _esc_rt_snap, invalidate_factors=True)
                                final_quantities_current = False
                                factor_is_current_weights = False
                                last_factor_x_disp = float("inf")
                                wb_solver = None
                                cached_cholmod_factor_override = None
                                if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                    aat_solver.invalidate_cached_factor()
                                if normal_solver is not None and hasattr(normal_solver, "_last_superlu_factor"):
                                    normal_solver._last_superlu_factor = None
            except Exception as _esc_exc:
                warn_suppressed_exception("交流低电压分岔局部极小重锚逃逸", _esc_exc)
        factor_deferred = False
        inplace_factor_modified = bool(aat_factor_touched or factor_is_current_weights)
        # 冻结迭代的位移容差不能证明 H、增益和因子对应终态。
        if final_diagnostics and (
            not stopped_at_linearization or not final_quantities_current or H is None
            or bool(getattr(aat_solver, "_last_factor_scaled", False)) or step_damping > 0.0
        ):
            final_quantities_current = False
            gain = None
        if final_diagnostics and not final_quantities_current:
            start = time.perf_counter() if self.profile_enabled else None
            H = self.jacobian_sparse(x, measurement_plan_tables)
            if start is not None:
                self._record_profile_time("solve.jacobian", time.perf_counter() - start)
            if (
                _defer_factor_refresh
                and converged
                and not factor_is_current_weights
                and wb_solver is not None
                and last_factor_x_disp <= 5e-2
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
            ):
                # 跨轮持久锚点低秩 Woodbury：精确收敛且位移极小时延迟 CHOLMOD 数值分解，
                # 保留锚点 CHOLMOD 因子原封不动，并对外交付低秩 WoodburyRemovalSolver 供增量删行筛查复用。
                gain = None
                factor_deferred = True
            elif (
                ac_bdr_coarse_allowed
                and coarse_lb_sq is not None
                and coarse_non_pseudo_mask is not None
                and converged
                and factor_is_current_weights
                and prev_rms_correction < 2e-2
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
                and int(
                    np.count_nonzero(
                        np.abs(
                            residual[
                                coarse_non_pseudo_mask
                                & np.isfinite(weight)
                                & (weight > 0.0)
                                & np.isfinite(residual)
                            ]
                        )
                        * np.sqrt(
                            weight[
                                coarse_non_pseudo_mask
                                & np.isfinite(weight)
                                & (weight > 0.0)
                                & np.isfinite(residual)
                            ]
                        )
                        >= math.sqrt(max(float(coarse_lb_sq), 0.0))
                    )
                )
                >= 10
            ):
                # 前期批删轮已收敛但仍余大批显性大坏数据：当前因子下一轮立刻被批删丢弃，跳过冗余终末重分解
                gain = None
                coarse_stopped = True
                final_quantities_current = True
            else:
                aat_refreshed = False
                if (
                    use_aat_normal_solver
                    and aat_solver is not None
                    and aat_plan is not None
                ):
                    try:
                        start = time.perf_counter() if self.profile_enabled else None
                        normal_operand, _ = aat_plan.assemble(
                            H,
                            residual,
                            weight,
                            uniform_weight=uniform_weight,
                            weights_are_uniform=weights_are_uniform,
                            weighted_residual=None,
                            assume_fixed_weights=True,
                            copy_rhs=False,
                            assume_pattern_matches=active_measurement_run,
                        )
                        if aat_solver.refresh_unregularized_factor(normal_operand):
                            gain = None
                            final_quantities_current = True
                            aat_refreshed = True
                            inplace_factor_modified = True
                            last_factor_x_disp = 0.0
                            factor_is_current_weights = True
                            step_damping = 0.0
                            curvature_damping_active = False
                            alm_did_update_x = False
                            if start is not None:
                                self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                        elif hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                    except Exception:
                        aat_refreshed = False
                        if hasattr(aat_solver, "invalidate_cached_factor"):
                            try:
                                aat_solver.invalidate_cached_factor()
                            except Exception:
                                pass
                if not aat_refreshed:
                    if weighted_residual is not None:
                        np.multiply(weight, residual, out=weighted_residual)
                    start = time.perf_counter() if self.profile_enabled else None
                    if lower_normal_plan is not None:
                        gain, _ = lower_normal_plan.assemble(
                            H,
                            residual,
                            weight,
                            uniform_weight=uniform_weight,
                            weights_are_uniform=weights_are_uniform,
                            weighted_residual=weighted_residual,
                            dense_gain_limit=0,
                            assume_fixed_weights=active_measurement_run and not weight_masked,
                            copy_rhs=False,
                        )
                    else:
                        gain, _ = build_normal_equations(
                            H,
                            residual,
                            weight,
                            uniform_weight=uniform_weight,
                            weights_are_uniform=weights_are_uniform,
                            weighted_residual=weighted_residual,
                            normal_pattern=normal_pattern,
                            normal_assembly_plan=normal_assembly_plan,
                        )
                    if start is not None:
                        self._record_profile_time("solve.normal_equations", time.perf_counter() - start)
        elif not final_diagnostics:
            H = None
            gain = None
        if final_diagnostics and lower_normal_plan is not None and gain is not None:
            start = time.perf_counter() if self.profile_enabled else None
            gain = full_normal_equation_from_lower(gain)
            if start is not None:
                self._record_profile_time("solve.full_gain_from_lower", time.perf_counter() - start)

        if observability is None:
            if (converged and final_quantities_current and not coarse_stopped and not factor_deferred
                    and aat_solver is not None and aat_solver.last_cholmod_factor is not None):
                observability = build_fast_full_rank_observability(
                    self,
                    effective_n_meas=effective_n_meas,
                    measurement_table=self._common_measurement_plan_table(measurement_plan_tables).table,
                    use_targeted_pseudo_count=(measurements is None),
                )
            else:
                start = time.perf_counter() if self.profile_enabled else None
                obs_tables = (
                    self._slice_measurement_plan_tables(measurement_plan_tables, np.flatnonzero(active_weight_mask))
                    if active_weight_mask is not None
                    else measurement_plan_tables
                )
                observability = self.observability_analysis(x, obs_tables)
                if start is not None:
                    self._record_profile_time("solve.observability", time.perf_counter() - start)
        if solve_profile_start is not None:
            self._record_profile_time("solve.total", time.perf_counter() - solve_profile_start)
        result_table = self._common_measurement_plan_table(measurement_plan_tables).table
        residual_inf_val = (
            float(np.linalg.norm(residual[active_weight_mask], np.inf))
            if active_weight_mask is not None and effective_n_meas
            else (float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0)
        )
        est_res_out = finalize_electric_estimate_result(
            self,
            converged=converged,
            iteration=iteration,
            objective=objective,
            max_correction=max_correction,
            residual_inf=residual_inf_val,
            x=x,
            z_est=z_est,
            residual=residual,
            H=H,
            gain=gain,
            measurements=[],
            observability=observability,
            measurement_plan_tables=measurement_plan_tables,
            measurement_table=result_table,
            coarse_stopped=coarse_stopped,
            last_undamped_spd_failed=last_undamped_spd_failed,
            factor_deferred=factor_deferred,
            step_damping=step_damping,
            force_lm_damping=force_lm_damping,
            curvature_damping_active=curvature_damping_active,
            projection_check=projection_check,
            alm_was_skipped=alm_was_skipped,
            alm_did_update_x=alm_did_update_x,
            iter_capped=bool(bdr_inexact_stopped or (_max_iter_cap is not None and not converged and iteration >= eff_iter_limit)),
            bdr_inexact_stopped=bool(bdr_inexact_stopped),
            curv_stall_exited=curv_stall_exited,
            inplace_factor_modified=inplace_factor_modified,
            final_diagnostics=final_diagnostics,
            final_quantities_current=final_quantities_current,
            factor_is_current_weights=factor_is_current_weights,
            last_factor_x_disp=last_factor_x_disp,
            wb_solver=wb_solver,
            aat_solver=aat_solver,
            aat_plan=aat_plan,
            normal_solver=normal_solver,
        )
        if est_res_out is not None:
            # 收敛质量分级：记录末次计算的 GN 修正量与容差（不受驻点判据改写 max_correction 影响）
            est_res_out.final_step_rel = float(gn_step_raw)
            est_res_out.convergence_tol = float(self.tol)
            est_res_out.stall_accepted = conv_tag_e[0]
        if (
            not bool(getattr(self, "_in_ac_ghost_escape", False))
            and converged
            and (not coarse_stopped)
            and (not bdr_inexact_stopped)
            and (_max_iter_cap is None)
            and (_weight_override is None)
            and (_value_override is None)
        ):
            est_res_out = self._try_ac_low_voltage_ghost_branch_escape(
                est_res_out,
                measurement_plan_tables=measurement_plan_tables,
                result_table=result_table,
                verbose=verbose,
                final_diagnostics=final_diagnostics,
            )
        return est_res_out

    def _build_ac_ghost_branch_escape_state(
        self,
        x_ac: np.ndarray,
        *,
        H_mat=None,
        measurement_plan_tables=None,
        result_table=None,
        weight_override: Optional[np.ndarray] = None,
        value_override: Optional[np.ndarray] = None,
        anom_mode: str = "both",
    ):
        """构造 AC 低压/高压贴盒界幽灵分岔上分支翻转初值，供 AC / Hybrid / Multi-Energy 共用。

        参数 ``anom_mode`` 支持 ``"both"``（双侧异常联合翻转）与 ``"low_only"``（仅翻转低压贴下界分岔簇，
        防止无关高压贴上界节点拖累低压幽灵分岔逃逸被拒）。
        """
        if (
            x_ac is None
            or int(x_ac.size) < int(self.n_state)
            or not np.all(np.isfinite(x_ac[: self.n_state]))
            or getattr(self, "Y", None) is None
            or int(getattr(self, "n_nodes", 0)) <= 1
        ):
            return None
        x_sub = np.asarray(x_ac[: self.n_state], dtype=np.float64)
        th_cur, v_cur = self._unpack_state(x_sub)
        low_v_thr = max(float(self._effective_voltage_min()) + 0.05, 0.35)
        high_v_thr = min(float(self.voltage_max) - 0.05, 1.65)
        low_mask = np.isfinite(v_cur) & (v_cur <= low_v_thr)
        high_mask = np.isfinite(v_cur) & (v_cur >= high_v_thr)
        Y_csr = (
            self.Y
            if getattr(self.Y, "format", None) == "csr"
            else (self.Y.tocsr() if issparse(self.Y) else csr_matrix(self.Y))
        )
        # 反相中压幽灵分岔伪根检测：对电压偏低 (low_v_thr < V <= 0.72) 且与全部正常电压导纳邻接母线
        # 的加权平均相量夹角 >= 90° (cos(dTheta) <= 0，落入左半复平面反相分支) 的节点，纳入上分支翻转候选。
        phase_flip_mask = np.zeros(int(self.n_nodes), dtype=bool)
        mid_low_cands = np.flatnonzero(np.isfinite(v_cur) & np.isfinite(th_cur) & (v_cur > low_v_thr) & (v_cur <= 0.72))
        for u_ml in mid_low_cands.tolist():
            cols_u = Y_csr.indices[Y_csr.indptr[u_ml] : Y_csr.indptr[u_ml + 1]]
            vals_u = Y_csr.data[Y_csr.indptr[u_ml] : Y_csr.indptr[u_ml + 1]]
            ph_nb = 0.0j
            for c_j, y_ij in zip(cols_u, vals_u):
                c_j = int(c_j)
                if c_j == u_ml or not np.isfinite(v_cur[c_j]) or not (0.70 <= v_cur[c_j] <= 1.30):
                    continue
                ymag = float(abs(y_ij))
                if ymag <= 1.0e-12:
                    continue
                ph_nb += ymag * complex(np.cos(th_cur[c_j]), np.sin(th_cur[c_j]))
            if abs(ph_nb) > 1.0e-12:
                d_ang = float(abs(np.angle(complex(np.cos(th_cur[u_ml]), np.sin(th_cur[u_ml])) * np.conj(ph_nb))))
                if d_ang >= 0.5 * np.pi:
                    phase_flip_mask[u_ml] = True
        low_or_flip_mask = low_mask | phase_flip_mask
        if anom_mode == "low_only":
            anom_nodes = np.flatnonzero(low_or_flip_mask)
        else:
            anom_nodes = np.flatnonzero(low_or_flip_mask | high_mask)
        anom_cap = max(8, int(0.05 * int(self.n_nodes)))
        if int(self.n_nodes) <= 20:
            anom_cap = max(anom_cap, int(self.n_nodes) - 1)
        if anom_nodes.size == 0 or anom_nodes.size > anom_cap:
            return None

        # 构造 node_pos -> x 状态列映射
        v_node_to_col = np.full(int(self.n_nodes), -1, dtype=np.int64)
        if self._voltage_unpack_nodes.size:
            v_node_to_col[self._voltage_unpack_nodes] = int(self.n_angle) + self._voltage_unpack_cols
        th_node_to_col = np.full(int(self.n_nodes), -1, dtype=np.int64)
        if self._angle_unpack_nodes.size:
            th_node_to_col[self._angle_unpack_nodes] = self._angle_unpack_cols

        # 利用雅可比列检查是否存在强电压实测显式支撑该异常电压（final_diagnostics=False 缺 H 时即时求一次保底）
        H_eff = H_mat
        if H_eff is None and measurement_plan_tables is not None and result_table is not None:
            try:
                H_eff = self.jacobian_sparse(x_sub, measurement_plan_tables)
            except Exception:
                H_eff = None
        measured_extreme = set()
        if H_eff is not None and result_table is not None:
            H_csc = H_eff if getattr(H_eff, "format", None) == "csc" else (H_eff.tocsc() if issparse(H_eff) else csc_matrix(H_eff))
            mt_codes = np.asarray(result_table.meas_type_code, dtype=np.int16)
            w_arr = (
                np.asarray(weight_override, dtype=np.float64)
                if (weight_override is not None and np.asarray(weight_override).size == mt_codes.size)
                else np.asarray(result_table.weight, dtype=np.float64)
            )
            z_arr = (
                np.asarray(value_override, dtype=np.float64)
                if (value_override is not None and np.asarray(value_override).size == mt_codes.size)
                else np.asarray(result_table.value, dtype=np.float64)
            )
            v_types = (
                MEAS_TYPE_V,
                MEAS_TYPE_V_GEN,
                MEAS_TYPE_V_LOAD,
                MEAS_TYPE_V_FROM,
                MEAS_TYPE_V_TO,
                MEAS_TYPE_V_THIRD,
                MEAS_TYPE_V_AC,
            )
            for u in anom_nodes.tolist():
                vc = int(v_node_to_col[u])
                is_low_u = bool(low_or_flip_mask[u])
                if 0 <= vc < H_csc.shape[1]:
                    rows_vc = H_csc.indices[H_csc.indptr[vc] : H_csc.indptr[vc + 1]]
                    for r_i in rows_vc:
                        r_i = int(r_i)
                        if (
                            0 <= r_i < mt_codes.size
                            and int(mt_codes[r_i]) in v_types
                            and float(w_arr[r_i]) >= 1.0
                            and np.isfinite(float(z_arr[r_i]))
                            and ((is_low_u and float(z_arr[r_i]) < 0.72) or ((not is_low_u) and float(z_arr[r_i]) > 1.40))
                        ):
                            measured_extreme.add(u)
                            break

        # 闭合开关/零阻抗合并分量：同分量成员共享同一电压/相角状态列，按分量聚合邻接导纳并同步成员状态
        comp_by_pos = getattr(self, "zero_tie_component_by_pos", None)
        comp_dict = getattr(self, "zero_tie_components", None) or {}
        if comp_by_pos is not None and int(np.asarray(comp_by_pos).size) == int(self.n_nodes):
            comp_by_pos_arr = np.asarray(comp_by_pos, dtype=np.int32)
        else:
            comp_by_pos_arr = None

        def _comp_members(u_i: int) -> List[int]:
            if comp_by_pos_arr is not None:
                cid = int(comp_by_pos_arr[u_i])
                if isinstance(comp_dict, dict):
                    mems = comp_dict.get(cid)
                elif 0 <= cid < len(comp_dict):
                    mems = comp_dict[cid]
                else:
                    mems = None
                if mems is not None and len(mems) > 1:
                    return [int(m) for m in mems]
            return [int(u_i)]

        seen_cand_nodes: set = set()
        cand_groups: List[List[int]] = []
        for u in anom_nodes.tolist():
            u_i = int(u)
            if u_i in seen_cand_nodes or int(v_node_to_col[u_i]) < 0:
                continue
            mems = _comp_members(u_i)
            seen_cand_nodes.update(mems)
            if any(m in measured_extreme for m in mems):
                continue
            cand_groups.append(mems)
        if not cand_groups:
            return None

        v_work = v_cur.copy()
        th_work = th_cur.copy()
        flipped_nodes: List[int] = []
        remaining = list(cand_groups)
        # 最多 3 轮 BFS 将双侧贴盒界节点/反相节点/零阻抗分量（含串联叶子）投影回正常电压邻接母线的导纳加权平均相量
        for _ in range(3):
            next_rem: List[List[int]] = []
            progressed = False
            for mems in remaining:
                mem_set = set(mems)
                w_sum = 0.0
                v_acc = 0.0
                ph_acc = 0.0j
                for u in mems:
                    cols_u = Y_csr.indices[Y_csr.indptr[u] : Y_csr.indptr[u + 1]]
                    vals_u = Y_csr.data[Y_csr.indptr[u] : Y_csr.indptr[u + 1]]
                    for c_j, y_ij in zip(cols_u, vals_u):
                        c_j = int(c_j)
                        if c_j in mem_set or not np.isfinite(v_work[c_j]) or not (0.70 <= v_work[c_j] <= 1.30):
                            continue
                        ymag = float(abs(y_ij))
                        if ymag <= 1.0e-12:
                            continue
                        w_sum += ymag
                        v_acc += ymag * float(v_work[c_j])
                        ph_acc += ymag * complex(np.cos(th_work[c_j]), np.sin(th_work[c_j]))
                if w_sum > 0.0 and abs(ph_acc) > 1.0e-12:
                    v_new = float(np.clip(v_acc / w_sum, 0.90, 1.15))
                    th_new = float(np.angle(ph_acc))
                    for m in mems:
                        v_work[m] = v_new
                        # 严禁篡改相角参考母线（th_node_to_col[m] < 0）的锁定相角，避免污染后续 BFS 邻接相角
                        if int(th_node_to_col[m]) >= 0:
                            th_work[m] = th_new
                        flipped_nodes.append(m)
                    progressed = True
                else:
                    next_rem.append(mems)
            remaining = next_rem
            if not progressed or not remaining:
                break

        # 独立交流同步孤岛整体低压塌陷抬升：若整块由 HVDC/开断联络线隔开的交流同步孤岛全部塌陷至低压盒界，
        # 交流导纳矩阵内不存在正常电压邻接母线；将其统一抬升至物理上分支 1.0 p.u. 参与严格目标验收试算。
        if remaining:
            for mems in remaining:
                if all(bool(low_mask[m]) for m in mems):
                    for m in mems:
                        v_work[m] = 1.0
                        if int(th_node_to_col[m]) >= 0:
                            th_work[m] = 0.0
                        flipped_nodes.append(m)

        if not flipped_nodes:
            return None

        x_flip = x_sub.copy()
        for u in flipped_nodes:
            vc = int(v_node_to_col[u])
            if 0 <= vc < x_flip.size:
                x_flip[vc] = v_work[u]
            tc = int(th_node_to_col[u])
            if 0 <= tc < x_flip.size:
                x_flip[tc] = th_work[u]
        return x_flip, flipped_nodes, low_v_thr, high_v_thr

    def _try_ac_low_voltage_ghost_branch_escape(
        self,
        est_res: EstimateResult,
        *,
        measurement_plan_tables,
        result_table,
        verbose: bool = False,
        final_diagnostics: bool = True,
        weight_override: Optional[np.ndarray] = None,
        value_override: Optional[np.ndarray] = None,
    ) -> EstimateResult:
        """AC 低压/高压贴盒界幽灵分岔上分支相量翻转逃逸。

        当常规 WLS（含 BDR 终轮）收敛解中存在极少数节点掉入二次潮流贴盒下界或贴盒上界伪根且邻接正常电压母线、
        无强电压实测压制时，将其相量投影回正常电压邻接母线的导纳加权平均相量并执行快速精修；
        严格仅当翻转后解同样收敛、全部翻转节点回归安全电压带且全局 WLS 目标函数严格下降时才采纳。
        """
        if (
            est_res is None
            or not bool(est_res.converged)
            or est_res.x is None
            or not np.isfinite(float(est_res.objective))
        ):
            return est_res
        built = self._build_ac_ghost_branch_escape_state(
            est_res.x,
            H_mat=est_res.H,
            measurement_plan_tables=measurement_plan_tables,
            result_table=result_table,
            weight_override=weight_override,
            value_override=value_override,
            anom_mode="both",
        )
        if built is None:
            return est_res
        candidates = [built]
        # 若同时存在低压与高压贴界节点，全量翻转被高压簇拖累拒收时自动回退单独翻转低压幽灵分岔簇
        _, v_cur_gh = self._unpack_state(est_res.x)
        if (
            bool(np.any(v_cur_gh[built[1]] <= built[2]))
            and bool(np.any(v_cur_gh[built[1]] >= built[3]))
        ):
            built_low = self._build_ac_ghost_branch_escape_state(
                est_res.x,
                H_mat=est_res.H,
                measurement_plan_tables=measurement_plan_tables,
                result_table=result_table,
                weight_override=weight_override,
                value_override=value_override,
                anom_mode="low_only",
            )
            if built_low is not None:
                candidates.append(built_low)

        snap_gh = snapshot_electric_bdr_runtime(self)
        accepted_gh = False
        self._in_ac_ghost_escape = True
        try:
            old_obj = float(est_res.objective)
            obj_drop_min = max(1.0e-5, 1.0e-6 * abs(old_obj))
            th_old_gh, v_old_gh = self._unpack_state(est_res.x)
            for cand_i, (x_flip, flipped_nodes, low_v_thr, high_v_thr) in enumerate(candidates):
                if cand_i > 0:
                    restore_electric_bdr_runtime(self, snap_gh, invalidate_factors=False)
                try:
                    flip_res = self.estimate(
                        measurement_plan_tables,
                        x0=x_flip,
                        verbose=verbose,
                        final_diagnostics=final_diagnostics,
                        observability=est_res.observability,
                        _defer_observability=True,
                        _weight_override=weight_override,
                        _value_override=value_override,
                        _max_iter_cap=min(int(self.max_iter), 60),
                    )
                except Exception:
                    flip_res = None

                if (
                    flip_res is not None
                    and bool(flip_res.converged)
                    and flip_res.x is not None
                    and np.all(np.isfinite(flip_res.x))
                    and np.isfinite(float(flip_res.objective))
                ):
                    flip_obj = float(flip_res.objective)
                    _, v_after = self._unpack_state(flip_res.x)
                    vf_sel = v_after[flipped_nodes]
                    v_old_sel = v_old_gh[flipped_nodes]
                    # 严格下降直接验收；对纯低/反相盲区双解（无强实测且旧解全在异常低/反相态），允许等价目标值跃迁至物理上分支
                    strictly_better = flip_obj < old_obj - obj_drop_min
                    all_low_before = bool(np.all(v_old_sel <= 0.72))
                    iso_upper_equiv = (
                        all_low_before
                        and flip_obj <= old_obj + max(1.0e-4, 1.0e-4 * abs(old_obj))
                        and float(np.min(vf_sel)) >= 0.75
                        and float(np.max(vf_sel)) <= 1.25
                    )
                    if (
                        (strictly_better or iso_upper_equiv)
                        and float(np.min(vf_sel)) > max(low_v_thr + 0.20, 0.72)
                        and float(np.max(vf_sel)) < high_v_thr - 0.20
                    ):
                        if flip_res.observability is None:
                            flip_res.observability = est_res.observability
                        accepted_gh = True
                        return flip_res
            return est_res
        finally:
            self._in_ac_ghost_escape = False
            if not accepted_gh:
                restore_electric_bdr_runtime(self, snap_gh, invalidate_factors=False)

    def _apply_ac_terminal_projection(
        self,
        cur_res: EstimateResult,
        plan_tables,
        weight_vec: np.ndarray,
        value_override: Optional[np.ndarray] = None,
    ) -> EstimateResult:
        """独立作用于交流已收敛解的基尔霍夫功率守恒流形投影算子（保持原 converged 与迭代步数不丢失）。"""
        if cur_res is None or cur_res.x is None or cur_res.x.size != self.n_state or not np.all(np.isfinite(cur_res.x)):
            return cur_res
        tbl = self._common_measurement_plan_table(plan_tables).table
        if tbl is None or int(tbl.idx.size) != weight_vec.size:
            cur_res._alm_skipped = False
            return cur_res
        dt_arr = np.asarray(tbl.device_type_code, dtype=np.int16)
        mt_arr = np.asarray(
            getattr(tbl, "meas_type_code", np.zeros(weight_vec.size, dtype=np.int16)),
            dtype=np.int16,
        )
        val_arr = np.asarray(tbl.valid, dtype=bool)
        eq_rows = select_tight_equality_rows(
            (
                (dt_arr == DEVICE_TYPE_ACPowerBalance)
                | ((dt_arr == DEVICE_TYPE_ACACConverter) & (mt_arr == MEAS_TYPE_P_LOSS_BALANCE))
            )
            & val_arr,
            weight_vec,
            min_hard_weight=1.0e4,
        )
        if eq_rows.size == 0:
            cur_res._alm_skipped = False
            return cur_res

        z_vec = (
            np.asarray(value_override, dtype=np.float64)
            if (value_override is not None and np.asarray(value_override).size == weight_vec.size)
            else np.asarray(tbl.value, dtype=np.float64)
        )
        v_lo, v_hi = self._effective_voltage_min(), float(self.voltage_max)
        a_lo, a_hi = float(self.angle_min_rad), float(self.angle_max_rad)

        def _valid_ac(xv: np.ndarray) -> bool:
            if not np.all(np.isfinite(xv)):
                return False
            if self.base_switch_re > self.n_angle:
                vp = xv[self.n_angle : self.base_switch_re]
                if float(np.min(vp)) < v_lo or float(np.max(vp)) > v_hi:
                    return False
            if self.n_angle > 0:
                ap = xv[: self.n_angle]
                if float(np.min(ap)) < a_lo or float(np.max(ap)) > a_hi:
                    return False
            return True

        def _clip_ac(_xb: np.ndarray, raw_a: np.ndarray) -> np.ndarray:
            out_a = raw_a.copy()
            if self.base_switch_re > self.n_angle:
                out_a[self.n_angle : self.base_switch_re] = np.clip(out_a[self.n_angle : self.base_switch_re], v_lo, v_hi)
            if self.n_angle > 0:
                out_a[: self.n_angle] = np.clip(out_a[: self.n_angle], a_lo, a_hi)
            return out_a

        def _eval_ac(cand_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ze_a = np.empty(z_vec.size, dtype=np.float64)
            r_a = np.empty(z_vec.size, dtype=np.float64)
            self.evaluate(cand_a, plan_tables, out=ze_a)
            self._measurement_residual(z_vec, ze_a, plan_tables, out=r_a)
            return ze_a, r_a

        def _res_ac(zv: np.ndarray, zev: np.ndarray) -> np.ndarray:
            out_r = np.empty(zv.size, dtype=np.float64)
            self._measurement_residual(zv, zev, plan_tables, out=out_r)
            return out_r

        def _jac_ac_term_safe(xv: np.ndarray):
            H_t_a = self.jacobian_sparse(xv, plan_tables)
            return clone_csr_data_shallow(H_t_a) if issparse(H_t_a) else H_t_a

        return run_electric_terminal_alm_projection(
            self,
            cur_res,
            weight_vec=weight_vec,
            eq_rows=eq_rows,
            z_vec=z_vec,
            evaluate_and_residual_fn=_eval_ac,
            residual_from_z_est_fn=_res_ac,
            jacobian_fn=_jac_ac_term_safe,
            clip_bounds_fn=_clip_ac,
            valid_state_fn=_valid_ac,
            weighted_objective_fn=self._weighted_objective,
            tol_eq=1.0e-6,
            gamma=1.0e3,
            max_outer=5,
            max_inner=3,
            cholmod_key_by_H=False,
        )

    def _apply_ac_potential_to_flow_envelope(
        self,
        per_row_thr: Optional[np.ndarray],
        eff_threshold: float,
        measurement_table: Optional[MeasurementTable],
        *,
        H,
        residual: np.ndarray,
        normalized: np.ndarray,
        weights: np.ndarray,
        z_values: Optional[np.ndarray],
        z_est: Optional[np.ndarray],
        leverage: Optional[np.ndarray],
        protected_mask: Optional[np.ndarray] = None,
        critical_mask: Optional[np.ndarray] = None,
        active_mask: Optional[np.ndarray] = None,
        update_scale_memory: bool = False,
    ) -> Optional[np.ndarray]:
        """纯 AC 一阶雅可比势-流方差传播包络：抑制高交流电压噪声经低阻抗支路/变压器诱导的轻载 FP。"""
        n_rows = int(normalized.size)
        if (
            n_rows <= 0
            or float(eff_threshold) <= 0.0
            or H is None
            or not issparse(H)
            or measurement_table is None
            or z_values is None
            or z_est is None
            or int(np.asarray(z_values).size) != n_rows
            or int(np.asarray(z_est).size) != n_rows
            or getattr(measurement_table, "device_type_code", None) is None
            or getattr(measurement_table, "meas_type_code", None) is None
            or int(np.asarray(measurement_table.device_type_code).size) != n_rows
        ):
            return per_row_thr
        dt_env = np.asarray(measurement_table.device_type_code, dtype=np.int16)
        mt_env = np.asarray(measurement_table.meas_type_code, dtype=np.int16)
        not_prot = (~protected_mask) if (protected_mask is not None and protected_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        not_crit = (~critical_mask) if (critical_mask is not None and critical_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        act_m = np.asarray(active_mask, dtype=bool) if (active_mask is not None and active_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        elig_m = act_m & not_prot & not_crit
        ac_v_mask = (
            np.isin(mt_env, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
            & (weights > 0.5)
            & elig_m
        )
        ac_rate_rows = np.flatnonzero(
            (
                (
                    np.isin(
                        dt_env,
                        (
                            int(DEVICE_TYPE_ACBranch),
                            int(DEVICE_TYPE_ACTransformer),
                            int(DEVICE_TYPE_ACThreeWindingTransformer),
                            int(DEVICE_TYPE_ACZeroBranch),
                            int(DEVICE_TYPE_ACBreak),
                        ),
                    )
                    & np.isin(
                        mt_env,
                        (
                            int(MEAS_TYPE_P_FROM),
                            int(MEAS_TYPE_P_TO),
                            int(MEAS_TYPE_P_THIRD),
                            int(MEAS_TYPE_Q_FROM),
                            int(MEAS_TYPE_Q_TO),
                            int(MEAS_TYPE_Q_THIRD),
                            int(MEAS_TYPE_I_FROM),
                            int(MEAS_TYPE_I_TO),
                            int(MEAS_TYPE_I_THIRD),
                        ),
                    )
                )
                | (
                    (dt_env == int(DEVICE_TYPE_ACLoad))
                    & np.isin(mt_env, (int(MEAS_TYPE_I_LOAD), int(MEAS_TYPE_P_LOAD), int(MEAS_TYPE_Q_LOAD)))
                )
                | (
                    (dt_env == int(DEVICE_TYPE_ACGenerator))
                    & np.isin(mt_env, (int(MEAS_TYPE_I_GEN), int(MEAS_TYPE_P_GEN), int(MEAS_TYPE_Q_GEN)))
                )
            )
            & (weights > 0.0)
            & elig_m
        )
        if ac_rate_rows.size <= 0:
            return per_row_thr
        return apply_ac_jacobian_potential_to_flow_envelope(
            per_row_thr,
            float(eff_threshold),
            H,
            ac_v_mask=ac_v_mask,
            ac_rate_rows=ac_rate_rows,
            v_state_cols=np.asarray(getattr(self, "voltage_col", ()), dtype=np.intp),
            theta_state_cols=np.asarray(getattr(self, "angle_col", ()), dtype=np.intp),
            residual=np.asarray(residual, dtype=np.float64),
            normalized=normalized,
            weights=weights,
            z_values=np.asarray(z_values, dtype=np.float64),
            z_est=np.asarray(z_est, dtype=np.float64),
            leverage=leverage,
            bucket_scale_memory=getattr(self, "_bdr_bucket_scale_memory", None),
            update_scale_memory=update_scale_memory,
            mem_key_base=-51100,
        )

    def _estimate_with_bad_data_removal_impl(
        self,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: bool = False,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        base_threshold = float(self.params.bad_threshold if threshold is None else threshold)
        base_plan_tables = self._active_measurement_plan_tables_ref()
        base_table = self._common_measurement_plan_table(base_plan_tables).table
        base_weights = np.asarray(base_table.weight, dtype=np.float64)
        effective_base_weights = base_weights.copy()
        base_is_pseudo = self._bad_data_protected_mask(base_table)
        orig_base_is_pseudo = base_is_pseudo.copy()
        n_base = int(base_weights.size)
        n_real_meas = int(np.count_nonzero((~base_is_pseudo) & (base_weights > 0.0)))
        base_elec_groups = build_electric_measurement_group_ids(
            base_table,
            VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
            min_rows=1,
        )
        threshold, _ = compute_adaptive_bad_threshold(
            base_threshold,
            n_real_meas if n_real_meas > 0 else n_base,
        )
        cur_row_thr: Optional[np.ndarray] = None
        cur_row_thr_key: Optional[Tuple[int, int, float, int]] = None
        cur_row_thr_epoch: int = 0
        self._last_unmasked_pseudo_rows = set()

        def _extract_ac_factor(res_obj: Optional[EstimateResult]):
            return extract_electric_bdr_factor(self, res_obj)

        def _current_fast_row_thr(res_obj: EstimateResult, w_cur: np.ndarray, act_cur: np.ndarray) -> Optional[np.ndarray]:
            nonlocal cur_row_thr, cur_row_thr_key
            if res_obj.residual is not None and res_obj.residual.size:
                _r_abs_sum = float(np.sum(np.abs(res_obj.residual)))
                res_hash = int(_r_abs_sum * 1e6) if math.isfinite(_r_abs_sum) else 0
            else:
                res_hash = 0
            thr_key = (obj_id_key(res_obj), int(np.count_nonzero(act_cur)), float(np.sum(w_cur)), (cur_row_thr_epoch << 20) ^ (res_hash & 0xFFFFF))
            if cur_row_thr is not None and cur_row_thr_key == thr_key:
                return cur_row_thr
            r_thr, fast_norm_ac, fast_lev_ac, fast_crit_ac, z_vals_fast_ac, z_est_thr_fast_ac = (
                compute_electric_fast_row_thresholds(
                    res_obj,
                    w_cur,
                    act_cur,
                    n_base=n_base,
                    base_threshold=base_threshold,
                    base_is_pseudo=base_is_pseudo,
                    group_ids=base_elec_groups,
                    z_values=None,
                    bucket_scale_memory=getattr(self, "_bdr_bucket_scale_memory", None),
                )
            )
            if r_thr is None:
                cur_row_thr = None
                cur_row_thr_key = thr_key
                return None
            r_thr = self._apply_ac_potential_to_flow_envelope(
                r_thr,
                float(threshold),
                base_table,
                H=res_obj.H,
                residual=res_obj.residual,
                normalized=fast_norm_ac,
                weights=w_cur,
                z_values=z_vals_fast_ac,
                z_est=z_est_thr_fast_ac,
                leverage=fast_lev_ac,
                protected_mask=base_is_pseudo,
                critical_mask=fast_crit_ac,
                active_mask=act_cur,
                update_scale_memory=bool(res_obj.converged or getattr(res_obj, "_coarse_stopped", False)),
            )
            if cur_row_thr is not None and int(cur_row_thr.size) == n_base and int(r_thr.size) == n_base:
                merged_thr = cur_row_thr.copy()
                merged_thr[act_cur] = r_thr[act_cur]
                cur_row_thr = merged_thr
            else:
                cur_row_thr = r_thr
            cur_row_thr_key = thr_key
            return cur_row_thr

        _raw_max_remove, _raw_max_per_round = max_remove, max_remove_per_round
        _meas_cap_base = n_real_meas if n_real_meas > 0 else n_base
        (
            max_remove,
            max_remove_per_round,
            ext_max_remove,
            ext_max_per_round,
            burst_max_remove,
            burst_max_per_round,
        ) = resolve_electric_bdr_caps(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=getattr(self.params, "max_remove_ratio", None),
            per_round_ratio=getattr(self.params, "max_remove_per_round_ratio", None),
        )
        ext_norm_floor = max(6.0, 2.0 * float(threshold))
        active_mask = np.ones(n_base, dtype=bool)
        masked_weights = base_weights.copy()
        masked_values: Optional[np.ndarray] = None
        weight_boosted = False
        removed: List[BadDataItem] = []
        protected_keys: set = set()
        fast_final_verify = bool(getattr(self, "_bad_data_fast_final_verify", False))
        x0 = self.initial_state()
        # 前向零分解热启动净化：避免 estimate_with_bad_data_removal 显式传入严重污染热启动 x0
        # 绕过 estimate() 内置初值筛查，防止陷入畸变相角/电压盆地导致大批量误删健康测点
        if (not self.flat_start) and n_base > 0:
            chk_ac_bdr_warm = False
            if self.base_switch_re > self.n_angle:
                vp_bdr0 = x0[self.n_angle : self.base_switch_re]
                if vp_bdr0.size and (float(vp_bdr0.min()) < 0.88 or float(vp_bdr0.max()) > 1.12):
                    chk_ac_bdr_warm = True
            if (not chk_ac_bdr_warm) and self.n_angle > 0:
                ap_bdr0 = x0[: self.n_angle]
                if ap_bdr0.size and float(np.max(np.abs(ap_bdr0))) > 0.20:
                    chk_ac_bdr_warm = True
            if chk_ac_bdr_warm:
                x_flat_bdr0 = self.initial_state(flat=True)
                real_bdr_m = (~base_is_pseudo) & (base_weights > 0.0)
                if np.any(real_bdr_m):
                    z_bdr0 = np.asarray(base_table.value, dtype=np.float64)
                    ze_bw = np.empty(n_base, dtype=np.float64)
                    ze_bf = np.empty(n_base, dtype=np.float64)
                    rw_b0 = np.empty(n_base, dtype=np.float64)
                    rf_b0 = np.empty(n_base, dtype=np.float64)
                    self.evaluate(x0, base_plan_tables, out=ze_bw)
                    self._measurement_residual(z_bdr0, ze_bw, base_plan_tables, out=rw_b0)
                    self.evaluate(x_flat_bdr0, base_plan_tables, out=ze_bf)
                    self._measurement_residual(z_bdr0, ze_bf, base_plan_tables, out=rf_b0)
                    if np.all(np.isfinite(rf_b0[real_bdr_m])):
                        wb_rm = np.sqrt(base_weights[real_bdr_m])
                        wr_bw = wb_rm * np.abs(rw_b0[real_bdr_m])
                        wr_bf = wb_rm * np.abs(rf_b0[real_bdr_m])
                        med_bw = float(np.median(wr_bw))
                        med_bf = float(np.median(wr_bf))
                        q75_bw = float(np.percentile(wr_bw, 75))
                        q75_bf = float(np.percentile(wr_bf, 75))
                        k85_b = max(1, int(0.85 * wr_bw.size))
                        trim_bw = float(np.mean(np.partition(wr_bw, k85_b - 1)[:k85_b] ** 2))
                        trim_bf = float(np.mean(np.partition(wr_bf, k85_b - 1)[:k85_b] ** 2))
                        if (
                            not np.all(np.isfinite(rw_b0[real_bdr_m]))
                            or (med_bw > 1.65 * max(med_bf, 1.0) and med_bw > 4.0)
                            or (q75_bw > 2.0 * max(q75_bf, 1.5) and q75_bw > 7.5)
                            or (trim_bw > 3.2 * max(trim_bf, 1.5) and trim_bw > 14.0)
                        ):
                            x0 = x_flat_bdr0
        initial_obs = (
            self.observability_result
            if (
                self.observability_result is not None
                and int(getattr(self.observability_result, "measurement_count", -1)) == n_base
                and self._measurement_plan_tables_are_active(base_plan_tables)
            )
            else None
        )
        init_profile = SEScaleProfile.for_problem(self.n_state, n_base, multi_solve=(max_remove > 0))
        coarse_thr = float(threshold) if (init_profile.bdr_coarse_screen_enabled and max_remove > 0) else None
        init_aat_solver = (
            CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="auto", multi_solve=True)
            if (self._aat_normal_solver_enabled() and max_remove > 0)
            else None
        )
        init_iter_cap = (
            init_profile.resolve_iter_cap(init_profile.bdr_init_iter_cap, int(self.max_iter))
            if max_remove > 0
            else None
        )
        result = self.estimate(
            base_plan_tables,
            x0=(None if self.flat_start else x0),
            verbose=verbose,
            observability=initial_obs,
            _shared_aat_solver=init_aat_solver,
            _coarse_bad_data_threshold=coarse_thr,
            _skip_terminal_alm=(max_remove > 0),
            _max_iter_cap=init_iter_cap,
        )
        # 严重污染热启动（flat_start=False）首轮未收敛时，若当前尚无大批已显影的强坏数据，
        # 立即在原始全量测集上试探 1 次平启动，避免陷入错误局部盆地后在 BDR 中耗尽配额误删健康量测
        if (
            (not self.flat_start)
            and (not result.converged)
            and (not bool(getattr(result, "_coarse_stopped", False)))
            and not (
                max_remove > 0
                and result.residual is not None
                and int(np.count_nonzero((~base_is_pseudo) & (base_weights * (result.residual * result.residual) > 100.0))) >= 20
            )
        ):
            _snap_fi_ac = snapshot_electric_bdr_runtime(self)
            x_flat_init = self.initial_state(flat=True)
            try:
                flat_init_res = self.estimate(
                    base_plan_tables,
                    x0=x_flat_init,
                    verbose=verbose,
                    observability=initial_obs,
                    _shared_aat_solver=None,
                    _coarse_bad_data_threshold=coarse_thr,
                    _skip_terminal_alm=(max_remove > 0),
                    _max_iter_cap=init_iter_cap,
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _snap_fi_ac, invalidate_factors=True)
                raise
            prev_obj_i = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj_i = float(flat_init_res.objective) if np.isfinite(flat_init_res.objective) else float("inf")
            if flat_init_res.converged or (np.isfinite(flat_obj_i) and flat_obj_i < 0.5 * prev_obj_i):
                result = flat_init_res
                x0 = x_flat_init.copy()
            else:
                restore_electric_bdr_runtime(self, _snap_fi_ac)
        huber_warmup_items: Optional[List[BadDataItem]] = None
        ac_severe_init_state = False
        if (not result.converged) and result.x is not None and result.x.size == x0.size:
            ac_x0_already_flat = bool(self.flat_start) or np.allclose(
                x0, self.initial_state(flat=True), atol=1e-12, rtol=0.0
            )
            if not np.all(np.isfinite(result.x)):
                ac_severe_init_state = True
            elif not ac_x0_already_flat:
                if self.base_switch_re > self.n_angle:
                    vp_chk_i = result.x[self.n_angle : self.base_switch_re]
                    if vp_chk_i.size and (
                        float(vp_chk_i.min()) <= float(self._effective_voltage_min()) + 0.08
                        or float(vp_chk_i.max()) >= float(self.voltage_max) - 0.08
                    ):
                        ac_severe_init_state = True
                if (not ac_severe_init_state) and self.n_angle > 0:
                    ap_chk_i = result.x[: self.n_angle]
                    if ap_chk_i.size and float(np.max(np.abs(ap_chk_i))) >= 0.45:
                        ac_severe_init_state = True
            elif self.n_angle > 0:
                # 消除对绝对参考相角的硬阈值 1.20 rad 误判：大网长通道/边缘参考母线合法绝对相角可达 1.2~2.5 rad，
                # 仅在逼近相角物理限幅（翻象限/失稳），或在非低卡方粗收敛态下支路两端真实相角差超过 pi/2 时才判为严重畸变初态。
                _init_real_cnt = int(np.count_nonzero((~base_is_pseudo) & (base_weights > 0.5)))
                _init_chi2_dens = (
                    (2.0 * float(result.objective) / float(max(_init_real_cnt, 1)))
                    if np.isfinite(float(result.objective))
                    else float("inf")
                )
                _init_coarse_clean = bool(getattr(result, "_coarse_stopped", False)) and (_init_chi2_dens < 0.05)
                ap_chk_i = result.x[: self.n_angle]
                if ap_chk_i.size and (
                    float(ap_chk_i.min()) <= float(self.angle_min_rad) + 0.10
                    or float(ap_chk_i.max()) >= float(self.angle_max_rad) - 0.10
                ):
                    ac_severe_init_state = True
                elif (not _init_coarse_clean) and ap_chk_i.size and hasattr(self, "angle_col"):
                    _ac_chk = np.asarray(self.angle_col, dtype=np.int64)
                    for _bi_attr, _bj_attr in (
                        ("_ac_branch_plan_i", "_ac_branch_plan_j"),
                        ("_ac_transformer_plan_i", "_ac_transformer_plan_j"),
                    ):
                        _bi_raw = getattr(self, _bi_attr, None)
                        _bj_raw = getattr(self, _bj_attr, None)
                        if _bi_raw is None or _bj_raw is None:
                            continue
                        _bi_chk = np.asarray(_bi_raw, dtype=np.int64)
                        _bj_chk = np.asarray(_bj_raw, dtype=np.int64)
                        if _bi_chk.size > 0 and _bi_chk.size == _bj_chk.size:
                            _valid_e = (_bi_chk >= 0) & (_bi_chk < _ac_chk.size) & (_bj_chk >= 0) & (_bj_chk < _ac_chk.size)
                            if np.any(_valid_e):
                                _ci_chk = _ac_chk[_bi_chk[_valid_e]]
                                _cj_chk = _ac_chk[_bj_chk[_valid_e]]
                                _th_i = np.where((_ci_chk >= 0) & (_ci_chk < self.n_angle), ap_chk_i[np.clip(_ci_chk, 0, self.n_angle - 1)], 0.0)
                                _th_j = np.where((_cj_chk >= 0) & (_cj_chk < self.n_angle), ap_chk_i[np.clip(_cj_chk, 0, self.n_angle - 1)], 0.0)
                                _dth_s1 = np.abs(np.remainder((_th_i - _th_j) + np.pi, 2.0 * np.pi) - np.pi)
                                if float(np.max(_dth_s1)) > (0.5 * np.pi):
                                    ac_severe_init_state = True
                                    break
        init_rt_ac = getattr(self, "_last_estimate_aat_runtime", None)
        hub_solver_ac = (
            init_rt_ac[0]
            if (isinstance(init_rt_ac, tuple) and len(init_rt_ac) == 2 and init_rt_ac[0] is not None)
            else init_aat_solver
        )
        hub_plan_ac = init_rt_ac[1] if (isinstance(init_rt_ac, tuple) and len(init_rt_ac) == 2) else None
        base_z_ac_w = np.asarray(base_table.value, dtype=np.float64)
        # 偶对称高权电流幅值镜像伪根同伦逃逸：仅当存在高权 I 且多条 Q 大额反号时试算，严格全权重 obj < 0.5*obj0 方采纳
        result, x0, _hom_escaped_ac = try_current_magnitude_homotopy_escape(
            result,
            x0,
            meas_type_codes=getattr(base_table, "meas_type_code", None),
            base_weights=effective_base_weights,
            base_z=base_z_ac_w,
            threshold=threshold,
            estimate_with_weights_fn=lambda x_s, w_s, cap_s: self.estimate(
                base_plan_tables,
                x0=x_s,
                verbose=verbose,
                observability=initial_obs,
                _weight_override=w_s,
                _shared_aat_solver=None,
                _skip_terminal_alm=True,
                _max_iter_cap=(int(cap_s) if cap_s is not None else init_iter_cap),
            ),
            invalidate_factor_fn=self._invalidate_estimate_factor_caches,
        )
        result, x0, huber_warmup_items = run_initial_robust_warmup_stage(
            result,
            x0,
            evaluate_fn=lambda xv, out_z: self.evaluate(xv, base_plan_tables, out=out_z),
            residual_fn=lambda ze, out_r: self._measurement_residual(base_z_ac_w, ze, base_plan_tables, out=out_r),
            jacobian_fn=lambda xv: self.jacobian_sparse(xv, base_plan_tables),
            estimate_warm_fn=lambda x_seed: self.estimate(
                base_plan_tables,
                x0=x_seed,
                verbose=verbose,
                observability=initial_obs,
                _shared_aat_solver=None,
                _coarse_bad_data_threshold=coarse_thr,
                _skip_terminal_alm=True,
                _max_iter_cap=init_iter_cap,
            ),
            make_bad_item_fn=lambda rp, rv, scv, zv: BadDataItem(
                measurement=measurement_from_table_row(base_table, rp),
                residual=rv,
                normalized_residual=scv,
                estimated_value=zv,
                measured_value=float(base_table.value[rp]),
                row_pos=rp,
            ),
            base_weights=base_weights,
            base_is_pseudo=base_is_pseudo,
            base_z=base_z_ac_w,
            group_ids=base_elec_groups,
            v_cols=np.arange(self.n_angle, self.base_switch_re, dtype=np.intp),
            a_cols=np.arange(0, self.n_angle, dtype=np.intp),
            v_min=float(self._effective_voltage_min()),
            v_max=float(self.voltage_max),
            a_min_rad=float(self.angle_min_rad),
            a_max_rad=float(self.angle_max_rad),
            threshold=float(threshold),
            base_threshold=float(base_threshold),
            max_iter=int(self.max_iter),
            n_state=int(self.n_state),
            max_remove=int(max_remove),
            severe_init_state=bool(ac_severe_init_state),
            allow_coarse_skip=True,
            allow_partial_oob_usable=False,
            shared_aat_solver=hub_solver_ac,
            shared_aat_plan=hub_plan_ac,
            invalidate_factor_fn=self._invalidate_estimate_factor_caches,
            continue_healthy_fn=lambda x_cont: self.estimate(
                base_plan_tables,
                x0=x_cont,
                verbose=verbose,
                observability=initial_obs,
                _shared_aat_solver=None,
                _coarse_bad_data_threshold=coarse_thr,
                _skip_terminal_alm=True,
                _max_iter_cap=init_profile.resolve_iter_cap(init_profile.bdr_rescue_iter_cap, int(self.max_iter)),
                _allow_curvature_stall_handoff=True,
            ),
            estimate_weighted_fn=lambda x_seed, w_ov, m_cap=12, loc_aat=None: self.estimate(
                base_plan_tables,
                x0=x_seed,
                verbose=False,
                observability=initial_obs,
                _weight_override=w_ov,
                _shared_aat_solver=loc_aat,
                _skip_terminal_alm=True,
                _max_iter_cap=min(int(m_cap), int(self.max_iter)),
                _allow_bdr_coarse_stop=False,
            ),
            init_iter_cap=init_iter_cap,
            estimator=self,
        )
        if huber_warmup_items:
            result._coarse_stopped = False
        shared_runtime = getattr(self, "_last_estimate_aat_runtime", None)
        shared_aat_solver = shared_runtime[0] if isinstance(shared_runtime, tuple) and len(shared_runtime) == 2 else None
        shared_aat_plan = shared_runtime[1] if isinstance(shared_runtime, tuple) and len(shared_runtime) == 2 else None
        rm_profile = SEScaleProfile.for_problem(
            self.n_state,
            n_base,
            int(result.H.nnz) if issparse(result.H) else 0,
            multi_solve=True,
        )
        wb_max_rank = rm_profile.woodbury_max_rank

        cur_factor = _extract_ac_factor(result)
        anchor_state = WoodburyAnchorState()
        anchor_u_cache = anchor_state.u_cache

        def _reset_anchor(res_obj: EstimateResult, exact_fac, lev_arr) -> None:
            anchor_state.reset(res_obj, exact_fac, lev_arr, weights_arr=masked_weights)

        def _refresh_exact_factor_for_current() -> bool:
            """当当前解处于延迟低秩 Woodbury 状态时，在最新状态点补做 1 次精确 CHOLMOD 数值分解。"""
            nonlocal result, cur_factor
            ok_ref, result, cur_factor = refresh_electric_bdr_exact_factor(
                self,
                result,
                cur_factor,
                estimate_input=base_plan_tables,
                verbose=verbose,
                need_slice_finalize=need_slice_finalize,
                masked_weights=masked_weights,
                masked_values=masked_values,
                shared_aat_solver=shared_aat_solver,
                shared_aat_plan=shared_aat_plan,
                extract_factor_fn=_extract_ac_factor,
                key_by_H=False,
            )
            return ok_ref

        last_ext_exact_checked_len = -1

        def _ensure_exact_result(
            iter_cap: Optional[int] = None,
            *,
            allow_handoff: bool = False,
            skip_alm: bool = False,
            allow_coarse_stop: Optional[bool] = False,
        ) -> bool:
            """若当前解来自前期粗收敛早停或中间批删步数截断，则立即按原 tol 与用户指定 max_iter 严格精算，确保终轮零精度损失。"""
            nonlocal result, cur_factor, cur_leverage, full_normalized_valid, normalized
            if bool(getattr(result, "_robust_reweighted_converged", False)):
                return False
            need_refine = (
                getattr(result, "_coarse_stopped", False)
                or getattr(result, "_iter_capped", False)
                or ((not allow_handoff) and getattr(result, "_curv_stall_exited", False))
                or ((not skip_alm) and getattr(result, "_alm_skipped", False))
            )
            if not need_refine:
                return False
            refined = self.estimate(
                base_plan_tables,
                x0=result.x,
                verbose=verbose,
                _defer_observability=need_slice_finalize,
                _weight_override=masked_weights if need_slice_finalize else None,
                _value_override=masked_values,
                _shared_aat_solver=shared_aat_solver,
                _shared_aat_plan=shared_aat_plan,
                _skip_terminal_alm=skip_alm,
                _max_iter_cap=iter_cap,
                _allow_curvature_stall_handoff=allow_handoff,
                _allow_bdr_coarse_stop=allow_coarse_stop,
            )
            if bool(result.converged) and not bool(refined.converged):
                return False
            result = refined
            cur_factor = _extract_ac_factor(result)
            cur_leverage = None
            normalized = None
            full_normalized_valid = False
            _reset_anchor(result, cur_factor, None)
            return True

        need_slice_finalize = False
        demoted_pseudo_rows: set = set()
        init_scr = run_initial_electric_bad_data_screen(
            self,
            result=result,
            cur_factor=cur_factor,
            huber_warmup_items=huber_warmup_items,
            fast_init_screen_enabled=bool(rm_profile.fast_init_screen_enabled),
            max_remove=int(max_remove),
            base_weights=base_weights,
            active_mask=active_mask,
            base_is_pseudo=base_is_pseudo,
            base_table=base_table,
            base_measurements=None,
            threshold=float(threshold),
            base_threshold=float(base_threshold),
            cur_row_thr=cur_row_thr,
            current_fast_row_thr_fn=_current_fast_row_thr,
            anchor=anchor_state,
            masked_weights=masked_weights,
            shared_aat_solver=shared_aat_solver,
            shared_aat_plan=shared_aat_plan,
            key_by_H=False,
            ensure_exact_on_coarse_empty_fn=lambda: (
                _ensure_exact_result(
                    iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_mid_single_iter_cap, int(self.max_iter)),
                    allow_handoff=True,
                    skip_alm=True,
                    allow_coarse_stop=False,
                ),
                result,
                cur_factor,
            ),
        )
        result = init_scr["result"]
        cur_factor = init_scr["cur_factor"]
        cur_leverage = init_scr["cur_leverage"]
        bad_items = init_scr["bad_items"]
        normalized = init_scr["normalized"]
        full_normalized_valid = init_scr["full_normalized_valid"]
        cur_row_thr = init_scr["cur_row_thr"]

        def _prepare_woodbury_args(add_rows: Sequence[int], prev_x: np.ndarray, prev_H, prev_weights: np.ndarray):
            return anchor_state.prepare_args(
                add_rows,
                prev_x=prev_x,
                prev_H=prev_H,
                prev_weights=prev_weights,
                cur_factor=cur_factor,
                shared_aat_solver=shared_aat_solver,
                wb_max_rank=wb_max_rank,
            )

        def _run_ac_terminal_alm(cur_res: EstimateResult, cur_fac):
            need_fin_alm = bool(getattr(cur_res, "_alm_skipped", False))
            eff_w_ac = masked_weights if need_slice_finalize else base_weights
            if (
                (not need_fin_alm)
                and cur_res is not None
                and cur_res.residual is not None
                and cur_res.residual.size == eff_w_ac.size
            ):
                fin_tbl = self._common_measurement_plan_table(base_plan_tables).table
                if fin_tbl is not None and int(fin_tbl.idx.size) == eff_w_ac.size:
                    t_dt_f = np.asarray(fin_tbl.device_type_code, dtype=np.int16)
                    t_mt_f = np.asarray(
                        getattr(fin_tbl, "meas_type_code", np.zeros(eff_w_ac.size, dtype=np.int16)),
                        dtype=np.int16,
                    )
                    t_zi_r = np.flatnonzero(
                        (
                            (t_dt_f == DEVICE_TYPE_ACPowerBalance)
                            | ((t_dt_f == DEVICE_TYPE_ACACConverter) & (t_mt_f == MEAS_TYPE_P_LOSS_BALANCE))
                        )
                        & np.asarray(fin_tbl.valid, dtype=bool)
                        & (eff_w_ac > 1.0e4)
                    )
                    if t_zi_r.size > 0:
                        t_zi_err = float(np.max(np.abs(cur_res.residual[t_zi_r])))
                        if np.isfinite(t_zi_err) and t_zi_err > 5.0e-5:
                            need_fin_alm = True
            if need_fin_alm and (
                cur_res.converged
                or (np.isfinite(cur_res.objective) and float(cur_res.max_correction) <= 0.1)
            ):
                cur_res = self._apply_ac_terminal_projection(
                    cur_res,
                    base_plan_tables,
                    eff_w_ac,
                    value_override=masked_values,
                )
                cur_fac = _extract_ac_factor(cur_res)
            return cur_res, cur_fac

        def _finalize_masked_result(
            cur_res: EstimateResult,
            cur_fac,
            norm_arr,
            *,
            run_terminal_alm: bool = True,
            rebind_estimator_caches: bool = True,
        ):
            if (
                rebind_estimator_caches
                and cur_res is not None
                and bool(cur_res.converged)
                and not bool(getattr(self, "_in_ac_ghost_escape", False))
            ):
                _gh_esc_res = self._try_ac_low_voltage_ghost_branch_escape(
                    cur_res,
                    measurement_plan_tables=base_plan_tables,
                    result_table=base_table,
                    verbose=verbose,
                    final_diagnostics=True,
                    weight_override=masked_weights,
                    value_override=masked_values,
                )
                if _gh_esc_res is not cur_res:
                    cur_res = _gh_esc_res
                    cur_fac = _extract_ac_factor(cur_res)
                    norm_arr = None

            def _slice_ac(keep_rows: np.ndarray):
                s_tables = self._slice_measurement_plan_tables(base_plan_tables, keep_rows)
                s_tbl = self._common_measurement_plan_table(s_tables).table
                if demoted_pseudo_rows and s_tbl is not None and getattr(s_tbl, "status_code", None) is not None:
                    # 仅在切片终态表上标记退化伪量测，绝不原地污染共享 base_table
                    s_tbl.status_code = np.asarray(s_tbl.status_code, dtype=np.int16).copy()
                    for new_pos, old_row in enumerate(np.asarray(keep_rows, dtype=np.int64).tolist()):
                        if int(old_row) in demoted_pseudo_rows and new_pos < int(s_tbl.status_code.size):
                            s_tbl.status_code[new_pos] = MEAS_STATUS_PSEUDO
                return s_tbl, s_tables, cur_res.measurements

            return finalize_masked_electric_result(
                self,
                cur_res,
                cur_fac,
                norm_arr,
                need_slice_finalize=need_slice_finalize,
                active_mask=active_mask,
                n_base=n_base,
                masked_weights=masked_weights,
                masked_values=masked_values,
                weight_boosted=weight_boosted,
                slice_container_fn=_slice_ac,
                run_terminal_alm=run_terminal_alm,
                terminal_alm_fn=_run_ac_terminal_alm,
                sync_plan_tables_fn=None,
                cholmod_key_by_H=False,
                rebind_estimator_caches=rebind_estimator_caches,
            )

        round_idx = 0
        dynamic_batch_cap: Optional[int] = None
        batch_cooldown = 0
        batch_fail_streak = 0
        batch_ok_streak = 0
        unconverged_stall_rounds = 0
        unconverged_total_rounds = 0
        rescue_rounds = 0
        min_unconv_obj_drop = max(4.0, 0.5 * float(threshold) * float(threshold))

        def _unconv_obj_improved(prev_v: float, cur_v: float) -> bool:
            return bool(
                np.isfinite(cur_v)
                and (cur_v < 0.995 * prev_v or (prev_v - cur_v) >= min_unconv_obj_drop)
            )

        def _removal_causes_singularity(trial_res: EstimateResult, prev_res: EstimateResult) -> bool:
            """判定剔除坏数据试探是否导致原问题结构或数值奇异（防临界量测与临界对致奇异）。"""
            return check_electric_removal_singularity(
                trial_res,
                prev_res,
                n_state=self.n_state,
                n_base=n_base,
                active_mask=active_mask,
                masked_weights=masked_weights,
                check_coarse_stopped=True,
            )

        def _is_critical_leverage_row(row_pos: int) -> bool:
            """按无量纲相对冗余度 1 - w_i * H_ii <= 1e-4 检查是否为临界/准临界量测（经伪量测兜底解封行除外）。"""
            if int(row_pos) in getattr(self, "_last_unmasked_pseudo_rows", ()):
                return False
            return is_critical_leverage_row(cur_leverage, masked_weights, row_pos)

        def _can_warm_start_from(res_obj: EstimateResult) -> bool:
            """仅当当前状态健康、无贴墙电压/相角节点且无逃逸辅助功率/电流状态时才允许原样延续温启动。"""
            if not np.isfinite(float(res_obj.objective)):
                return False
            is_coarse = bool(getattr(res_obj, "_coarse_stopped", False)) or bool(getattr(res_obj, "_iter_capped", False))
            if not res_obj.converged and not is_coarse and not (float(res_obj.max_correction) < 1e-2):
                return False
            xv = res_obj.x
            if xv is None or xv.size == 0 or not np.all(np.isfinite(xv)):
                return False
            if self.base_switch_re > self.n_angle:
                vp = xv[self.n_angle : self.base_switch_re]
                if float(vp.min()) < float(self._effective_voltage_min()) + 0.03 or float(vp.max()) > float(self.voltage_max) - 0.03:
                    return False
            if self.n_angle > 0:
                ap = xv[: self.n_angle]
                if float(ap.min()) < float(self.angle_min_rad) + 0.1 or float(ap.max()) > float(self.angle_max_rad) - 0.1:
                    return False
            if self.n_state > self.base_switch_re and xv.size > self.base_switch_re:
                # 零阻抗开关/辅助潮流在超大规模高压电网中合法工作值可达数十至上百 p.u.，
                # 已收敛且无电压/相角贴墙时仅拦截真正数值溢出(>1e3)，未收敛态仅拦截明显发散(>200.0)，
                # 杜绝把已收敛高质量真解误判为逃逸而倒回冷平启动。
                _aux_lim = 1.0e3 if res_obj.converged else 200.0
                if float(np.max(np.abs(xv[self.base_switch_re :]))) > _aux_lim:
                    return False
            return True

        def _warm_start_x0(
            res_obj: EstimateResult,
            fallback_x0: np.ndarray,
            *,
            removed_rows: Optional[Sequence[int]] = None,
            H_csr=None,
        ) -> Tuple[np.ndarray, bool]:
            """构造删坏后重算初值：未收敛时全量复位贴墙母线电压跳出病态盆地；已收敛时仅局部复位与被删量测相邻的贴墙节点，避免反复打回远方无关活跃集。"""
            if _can_warm_start_from(res_obj):
                return res_obj.x, False
            xv = res_obj.x
            if (
                xv is None
                or xv.size == 0
                or not np.all(np.isfinite(xv))
                or not np.isfinite(float(res_obj.objective))
            ):
                return fallback_x0, True
            is_coarse = bool(getattr(res_obj, "_coarse_stopped", False)) or bool(getattr(res_obj, "_iter_capped", False))
            if not res_obj.converged and not is_coarse and not (float(res_obj.max_correction) < 1e-2):
                return fallback_x0, True
            if self.n_angle > 0:
                ap = xv[: self.n_angle]
                if float(ap.min()) < float(self.angle_min_rad) + 0.1 or float(ap.max()) > float(self.angle_max_rad) - 0.1:
                    return fallback_x0, True
            clean_x = None
            has_retained_wall = False
            if self.base_switch_re > self.n_angle:
                vp = xv[self.n_angle : self.base_switch_re]
                pin_mask = (vp < float(self._effective_voltage_min()) + 0.03) | (vp > float(self.voltage_max) - 0.03)
                if np.any(pin_mask):
                    reset_mask = pin_mask
                    if res_obj.converged and removed_rows and H_csr is not None and issparse(H_csr):
                        n_v_ac = int(self.base_switch_re - self.n_angle)
                        touched = np.zeros(n_v_ac, dtype=bool)
                        n_h_rows = int(H_csr.shape[0])
                        indptr_h = H_csr.indptr
                        indices_h = H_csr.indices
                        ang_to_v_local = np.full(int(self.n_angle), -1, dtype=np.int64)
                        if self.n_angle > 0 and hasattr(self, "angle_col") and hasattr(self, "voltage_col"):
                            a_col_arr = np.asarray(self.angle_col, dtype=np.int64)
                            v_col_arr = np.asarray(self.voltage_col, dtype=np.int64)
                            m_av = (a_col_arr >= 0) & (a_col_arr < self.n_angle) & (v_col_arr >= self.n_angle) & (v_col_arr < self.base_switch_re)
                            if np.any(m_av):
                                ang_to_v_local[a_col_arr[m_av]] = v_col_arr[m_av] - self.n_angle
                        for rp in removed_rows:
                            r_i = int(rp)
                            if 0 <= r_i < n_h_rows:
                                cols_r = indices_h[indptr_h[r_i] : indptr_h[r_i + 1]]
                                cols_a = cols_r[cols_r < self.n_angle]
                                if cols_a.size > 0:
                                    v_mapped = ang_to_v_local[cols_a]
                                    v_mapped = v_mapped[(v_mapped >= 0) & (v_mapped < n_v_ac)]
                                    if v_mapped.size > 0:
                                        touched[v_mapped] = True
                                cols_v = cols_r[(cols_r >= self.n_angle) & (cols_r < self.base_switch_re)] - self.n_angle
                                if cols_v.size > 0:
                                    touched[cols_v] = True
                        reset_mask = pin_mask & touched
                        has_retained_wall = bool(np.any(pin_mask & (~touched)))
                    if np.any(reset_mask):
                        clean_x = xv.copy()
                        v_nom = float(np.clip(1.0, float(self._effective_voltage_min()) + 0.05, float(self.voltage_max) - 0.05))
                        clean_x[self.n_angle : self.base_switch_re][reset_mask] = v_nom
            if self.n_state > self.base_switch_re and xv.size == fallback_x0.size:
                aux_cur = xv[self.base_switch_re :]
                aux_ref = fallback_x0[self.base_switch_re :]
                _aux_reset_lim = 1.0e3 if res_obj.converged else 200.0
                esc_mask = np.abs(aux_cur - aux_ref) > _aux_reset_lim
                if np.any(esc_mask):
                    if clean_x is None:
                        clean_x = xv.copy()
                    clean_x[self.base_switch_re :][esc_mask] = aux_ref[esc_mask]
            if clean_x is not None:
                return clean_x, True
            if has_retained_wall or res_obj.converged or is_coarse:
                return xv, True
            return fallback_x0, True

        def _try_boundary_node_rescue_once() -> bool:
            """当常规坏数据剔除结束仍未收敛且存在贴边电压节点或大幅逃逸辅助状态时，执行两级自救：
            1) 沿贴边/逃逸状态关联失衡方程反查被掩蔽的高杠杆真实坏数据（含零阻抗开关粗差）并安全剔除；
            2) 若无高杠杆坏数据失衡，仅对贴边盲节点自身的电压伪量测局部抬升权重（×10，上限 10.0）重算。
            """
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal need_slice_finalize, weight_boosted, shared_aat_solver, masked_values
            nonlocal unconverged_stall_rounds, unconverged_total_rounds
            nonlocal iter_capped_stall_rounds, consec_iter_capped_batch
            nonlocal unconv_exact_probe_used, unconv_exact_probe_failed, exact_curv_stall_hit
            if (
                result.converged
                or int(self.max_iter) < 5
                or result.H is None
                or not issparse(result.H)
                or int(result.H.shape[0]) != n_base
                or self.base_switch_re <= self.n_angle
            ):
                return False
            vx = result.x[self.n_angle : self.base_switch_re]
            ext_loc = np.flatnonzero(
                (vx <= float(self._effective_voltage_min()) + 0.02) | (vx >= float(self.voltage_max) - 0.02)
            )
            esc_aux_cols = (
                (np.flatnonzero(np.abs(result.x[self.base_switch_re :]) > 20.0) + self.base_switch_re).tolist()
                if (self.n_state > self.base_switch_re and result.x is not None and result.x.size > self.base_switch_re)
                else []
            )
            if ext_loc.size == 0 and not esc_aux_cols:
                return False
            ext_v_cols = (ext_loc + self.n_angle).tolist()
            ext_cols = ext_v_cols + esc_aux_cols
            if (
                result.x is not None
                and result.x.size == x0.size
                and np.all(np.isfinite(result.x))
                and np.isfinite(float(result.objective))
            ):
                rescue_x0 = result.x.copy()
                if ext_v_cols:
                    rescue_x0[ext_v_cols] = 1.0
                if esc_aux_cols:
                    rescue_x0[esc_aux_cols] = x0[esc_aux_cols]
            else:
                rescue_x0 = x0
            H_csc = result.H.tocsc()
            H_csr = result.H.tocsr()
            dt_arr = np.asarray(base_table.device_type_code, dtype=np.int16)
            mt_arr = np.asarray(base_table.meas_type_code, dtype=np.int16)
            st_arr = measurement_table_status_code(base_table)
            val_arr = np.asarray(base_table.value, dtype=np.float64)

            eff_rescue_cap = ext_max_remove if len(removed) >= max_remove else max_remove
            eff_rescue_round = ext_max_per_round if len(removed) >= max_remove else max_remove_per_round
            rescue_score_floor = ext_norm_floor if len(removed) >= max_remove else 0.0
            if len(removed) < eff_rescue_cap:
                # 跨分区按贴边/逃逸节点各自定位 Top-1 失衡关联高杠杆真实坏数据，支持大规模多分区一次批量解救
                per_bus_top: Dict[int, Tuple[float, int, Measurement]] = {}
                all_cand_map: Dict[int, Tuple[float, int, Measurement]] = {}
                # 优先使用物理可行性（边界 KKT）证书定位拉死电压墙的临界/唯一支撑源头粗差
                if ext_v_cols and result.residual is not None:
                    n_v_ac = int(self.base_switch_re - self.n_angle)
                    prot_cert_ac = (
                        (~active_mask)
                        | base_is_pseudo
                        | (dt_arr == DEVICE_TYPE_ACPowerBalance)
                        | (masked_weights <= 1e-3)
                        | (masked_weights > 1.0e5)
                    )
                    for item_c in collect_kkt_boundary_certificate_candidates(
                        H_csc,
                        result.residual,
                        masked_weights,
                        vx,
                        np.full(n_v_ac, float(self._effective_voltage_min()), dtype=np.float64),
                        np.full(n_v_ac, float(self.voltage_max), dtype=np.float64),
                        protected_mask=prot_cert_ac,
                        mt_arr=mt_arr,
                        voltage_pseudo_codes=VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
                        base_table=base_table,
                        protected_keys=protected_keys,
                        score_floor=max(float(threshold), rescue_score_floor),
                        col_offset=int(self.n_angle),
                        z_values=val_arr,
                        z_est=result.z_est,
                    ):
                        per_bus_top[item_c[1]] = item_c
                        all_cand_map[item_c[1]] = item_c
                for c_ext in ext_cols:
                    local_bal = []
                    for r in H_csc.indices[H_csc.indptr[c_ext] : H_csc.indptr[c_ext + 1]]:
                        r_i = int(r)
                        if (
                            active_mask[r_i]
                            and int(dt_arr[r_i]) == DEVICE_TYPE_ACPowerBalance
                            and abs(float(result.residual[r_i])) > 0.05
                        ):
                            local_bal.append(r_i)
                    nb_cols = {int(c_ext)} if c_ext >= self.base_switch_re else set()
                    for br in local_bal:
                        nb_cols.update(H_csr.indices[H_csr.indptr[br] : H_csr.indptr[br + 1]].tolist())
                    if not nb_cols:
                        continue
                    best_local: Optional[Tuple[float, int, Measurement]] = None
                    for c in nb_cols:
                        if c < self.base_switch_re:
                            continue
                        for r in H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]]:
                            r_i = int(r)
                            if (
                                active_mask[r_i]
                                and (not base_is_pseudo[r_i])
                                and int(dt_arr[r_i]) != DEVICE_TYPE_ACPowerBalance
                                and masked_weights[r_i] > 1.0e-3
                                and masked_weights[r_i] <= 1.0e5
                                and not _is_critical_leverage_row(r_i)
                            ):
                                meas_cand = measurement_from_table_row(base_table, r_i)
                                if (int(meas_cand.idx), str(meas_cand.name)) not in protected_keys:
                                    res_abs = abs(float(result.residual[r_i])) if result.residual is not None else 0.0
                                    score = res_abs * float(np.sqrt(masked_weights[r_i]))
                                    z_abs_r = abs(float(val_arr[r_i])) if np.isfinite(val_arr[r_i]) else 0.0
                                    ze_abs_r = (
                                        abs(float(result.z_est[r_i]))
                                        if (result.z_est is not None and r_i < result.z_est.size and np.isfinite(result.z_est[r_i]))
                                        else 0.0
                                    )
                                    rel_r = res_abs / max(z_abs_r, ze_abs_r, 1.0)
                                    if score < max(float(threshold), rescue_score_floor) or (rel_r < 0.02 and score < max(3.0 * float(threshold), 15.0)):
                                        continue
                                    item_t = (score, r_i, meas_cand)
                                    if best_local is None or score > best_local[0]:
                                        best_local = item_t
                                    prev_t = all_cand_map.get(r_i)
                                    if prev_t is None or score > prev_t[0]:
                                        all_cand_map[r_i] = item_t
                    if best_local is not None:
                        prev_b = per_bus_top.get(best_local[1])
                        if prev_b is None or best_local[0] > prev_b[0]:
                            per_bus_top[best_local[1]] = best_local
                if all_cand_map:
                    col_deg_rescue = compute_active_column_degrees(H_csr, active_mask, masked_weights)
                    prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                    rem_quota = min(eff_rescue_round, eff_rescue_cap - len(removed))
                    batch_cands = sorted(per_bus_top.values(), key=lambda item: item[0], reverse=True)[:rem_quota]
                    if len(batch_cands) >= 2 and col_deg_rescue is not None:
                        safe_b_idx, _ = filter_batch_preserving_column_coverage(
                            H_csr, [item[1] for item in batch_cands], col_deg_rescue
                        )
                        batch_cands = [batch_cands[p] for p in safe_b_idx]
                    batch_rescue_worsened = False
                    if len(batch_cands) >= 2 and (int(np.count_nonzero(active_mask)) - len(batch_cands)) >= self.n_state:
                        b_rows = [item[1] for item in batch_cands]
                        _bdr_rt_snap = snapshot_electric_bdr_runtime(self)
                        for r_i in b_rows:
                            masked_weights[r_i] = 0.0
                            active_mask[r_i] = False
                        try:
                            trial_res = self.estimate(
                                base_plan_tables,
                                x0=rescue_x0,
                                verbose=verbose,
                                _defer_observability=True,
                                _weight_override=masked_weights,
                                _value_override=masked_values,
                                _shared_aat_solver=shared_aat_solver,
                                _shared_aat_plan=shared_aat_plan,
                                _skip_terminal_alm=True,
                                _max_iter_cap=min(int(self.max_iter), 25),
                            )
                        except BaseException:
                            for r_i in b_rows:
                                masked_weights[r_i] = effective_base_weights[r_i]
                                active_mask[r_i] = True
                            restore_electric_bdr_runtime(self, _bdr_rt_snap, invalidate_factors=True)
                            shared_aat_solver = ensure_usable_aat_solver(
                                shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                            )
                            raise
                        trial_obj = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
                        # 未收敛边界救援必须按同保留子集基准 prev_kept_obj 校验，严禁仅靠删去高权正常量测自身残差造成虚假下降
                        if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                            _rb_arr = np.asarray(b_rows, dtype=np.intp)
                            _rb_contrib = 0.5 * float(np.dot(effective_base_weights[_rb_arr], np.asarray(result.residual[_rb_arr], dtype=np.float64) ** 2))
                            _prev_kept_rb = max(0.0, prev_obj - _rb_contrib) if np.isfinite(_rb_contrib) else prev_obj
                        else:
                            _prev_kept_rb = prev_obj
                        rejected = _removal_causes_singularity(trial_res, result) or (
                            (not trial_res.converged)
                            and (
                                (not _unconv_obj_improved(prev_obj, trial_obj))
                                or (np.isfinite(_prev_kept_rb) and trial_obj >= 0.90 * _prev_kept_rb)
                            )
                        )
                        if not rejected:
                            for _, r_i, meas_cand in batch_cands:
                                w_i = float(effective_base_weights[r_i])
                                r_val = float(result.residual[r_i])
                                removed.append(
                                    BadDataItem(
                                        measurement=meas_cand,
                                        residual=r_val,
                                        normalized_residual=float(abs(r_val) * np.sqrt(max(w_i, 0.0))),
                                        estimated_value=float(result.z_est[r_i]),
                                        measured_value=float(val_arr[r_i]),
                                        row_pos=r_i,
                                    )
                                )
                            need_slice_finalize = True
                            result = trial_res
                            cur_factor = _extract_ac_factor(result)
                            cur_leverage = None
                            _reset_anchor(result, cur_factor, None)
                            bad_items = []
                            normalized = None
                            full_normalized_valid = False
                            unconverged_stall_rounds = 0
                            iter_capped_stall_rounds = 0
                            consec_iter_capped_batch = 0
                            unconv_exact_probe_used = 0
                            unconv_exact_probe_failed = False
                            exact_curv_stall_hit = False
                            if result.converged:
                                unconverged_total_rounds = 0
                            return True
                        batch_rescue_worsened = bool((not trial_res.converged) and np.isfinite(prev_obj) and trial_obj >= prev_obj)
                        for r_i in b_rows:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                        restore_electric_bdr_runtime(
                            self,
                            _bdr_rt_snap,
                            invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                        )
                        cur_factor = None
                        full_normalized_valid = False
                        _reset_anchor(result, None, None)
                        shared_aat_solver = ensure_usable_aat_solver(
                            shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                        )
                    cand_real = sorted(all_cand_map.values(), key=lambda item: item[0], reverse=True)
                    rescue_worse_streak = 0
                    rescue_worse_lim = 1 if batch_rescue_worsened else 2
                    for _, r_i, meas_cand in cand_real[:6]:
                        if int(np.count_nonzero(active_mask)) - 1 < self.n_state:
                            protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                            continue
                        if col_deg_rescue is not None:
                            safe_s, _ = filter_batch_preserving_column_coverage(H_csr, [r_i], col_deg_rescue)
                            if not safe_s:
                                protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                                continue
                        _bdr_rt_snap_s = snapshot_electric_bdr_runtime(self)
                        masked_weights[r_i] = 0.0
                        active_mask[r_i] = False
                        try:
                            trial_res = self.estimate(
                                base_plan_tables,
                                x0=rescue_x0,
                                verbose=verbose,
                                _defer_observability=True,
                                _weight_override=masked_weights,
                                _value_override=masked_values,
                                _shared_aat_solver=shared_aat_solver,
                                _shared_aat_plan=shared_aat_plan,
                                _skip_terminal_alm=True,
                                _max_iter_cap=min(int(self.max_iter), 25),
                            )
                        except BaseException:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                            restore_electric_bdr_runtime(self, _bdr_rt_snap_s, invalidate_factors=True)
                            shared_aat_solver = ensure_usable_aat_solver(
                                shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                            )
                            raise
                        trial_obj = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
                        if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                            _rs_contrib = 0.5 * float(effective_base_weights[r_i]) * (float(result.residual[r_i]) ** 2)
                            _prev_kept_rs = max(0.0, prev_obj - _rs_contrib) if np.isfinite(_rs_contrib) else prev_obj
                        else:
                            _prev_kept_rs = prev_obj
                        rejected = _removal_causes_singularity(trial_res, result) or (
                            (not trial_res.converged)
                            and (
                                (not _unconv_obj_improved(prev_obj, trial_obj))
                                or (np.isfinite(_prev_kept_rs) and trial_obj >= 0.92 * _prev_kept_rs)
                            )
                        )
                        if rejected:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                            restore_electric_bdr_runtime(
                                self,
                                _bdr_rt_snap_s,
                                invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                            )
                            protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                            cur_factor = None
                            full_normalized_valid = False
                            _reset_anchor(result, None, None)
                            shared_aat_solver = ensure_usable_aat_solver(
                                shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                            )
                            if (not trial_res.converged) and np.isfinite(prev_obj) and trial_obj >= prev_obj:
                                rescue_worse_streak += 1
                                if rescue_worse_streak >= rescue_worse_lim:
                                    # 批删已恶化且单点试删继续恶化（或连续 2 次单点恶化），立即终止无效枚举
                                    break
                            else:
                                rescue_worse_streak = 0
                            continue
                        w_i = float(effective_base_weights[r_i])
                        r_val = float(result.residual[r_i])
                        removed.append(
                            BadDataItem(
                                measurement=meas_cand,
                                residual=r_val,
                                normalized_residual=float(abs(r_val) * np.sqrt(max(w_i, 0.0))),
                                estimated_value=float(result.z_est[r_i]),
                                measured_value=float(val_arr[r_i]),
                                row_pos=r_i,
                            )
                        )
                        need_slice_finalize = True
                        result = trial_res
                        cur_factor = _extract_ac_factor(result)
                        cur_leverage = None
                        _reset_anchor(result, cur_factor, None)
                        bad_items = []
                        normalized = None
                        full_normalized_valid = False
                        unconverged_stall_rounds = 0
                        iter_capped_stall_rounds = 0
                        consec_iter_capped_batch = 0
                        unconv_exact_probe_used = 0
                        unconv_exact_probe_failed = False
                        exact_curv_stall_hit = False
                        if result.converged:
                            unconverged_total_rounds = 0
                        return True

            v_lo_phys = float(self._effective_voltage_min())
            v_hi_phys = float(self.voltage_max)
            prev_obj_boost = float(result.objective) if np.isfinite(result.objective) else float("inf")
            prev_wall_cnt = len(ext_v_cols)
            saved_mw_b = masked_weights.copy()
            saved_ebw_b = effective_base_weights.copy()
            saved_mv_b = masked_values.copy() if masked_values is not None else None
            saved_wb_b = bool(weight_boosted)
            saved_nsf_b = bool(need_slice_finalize)
            saved_demoted_b = set(demoted_pseudo_rows)
            boosted = False
            for c in ext_cols:
                col_boosted = False
                col_rows = H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]]
                for r in col_rows:
                    r_i = int(r)
                    if (
                        active_mask[r_i]
                        and int(st_arr[r_i]) == MEAS_STATUS_PSEUDO
                        and int(mt_arr[r_i]) in VOLTAGE_PSEUDO_MEAS_TYPE_CODES
                    ):
                        cur_w = float(masked_weights[r_i])
                        new_w = min(10.0, max(cur_w * 10.0, 1.0))
                        if new_w > cur_w + 1e-12:
                            masked_weights[r_i] = new_w
                            effective_base_weights[r_i] = new_w
                            col_boosted = True
                            boosted = True
                # 若贴墙节点无电压伪量测可提权，但存在把节点电压直接拉死在物理极限墙上（如零电压 0.0 pu 或过压尖峰攻击）
                # 的极端离群真实 V 测点，将其退化为极弱标称电压伪量测 (V=1.0 pu, w=1e-4) 以保持列覆盖并解救发散节点
                if not col_boosted and result.residual is not None:
                    for r in col_rows:
                        r_i = int(r)
                        if (
                            active_mask[r_i]
                            and (not base_is_pseudo[r_i])
                            and int(mt_arr[r_i]) in VOLTAGE_PSEUDO_MEAS_TYPE_CODES
                            and masked_weights[r_i] > 1e-3
                        ):
                            w_r = float(masked_weights[r_i])
                            z_r = (
                                float(result.z_est[r_i]) + float(result.residual[r_i])
                                if (result.z_est is not None and r_i < result.z_est.size)
                                else 1.0
                            )
                            phys_oob = (z_r < v_lo_phys + 0.02) or (z_r > v_hi_phys - 0.02)
                            if phys_oob or (
                                abs(float(result.residual[r_i])) * np.sqrt(w_r) > max(2.0 * float(threshold), 8.0)
                            ):
                                masked_weights[r_i] = 1e-4
                                effective_base_weights[r_i] = 1e-4
                                if masked_values is None:
                                    base_z_vec, _ = self._measurement_vectors(base_plan_tables)
                                    masked_values = np.asarray(base_z_vec, dtype=np.float64).copy()
                                masked_values[r_i] = 1.0
                                demoted_pseudo_rows.add(int(r_i))
                                boosted = True
            if not boosted:
                return False
            weight_boosted = True
            need_slice_finalize = True
            _boost_rt_snap = snapshot_electric_bdr_runtime(self)
            try:
                trial_res = self.estimate(
                    base_plan_tables,
                    x0=rescue_x0,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=masked_weights,
                    _value_override=masked_values,
                    _shared_aat_solver=shared_aat_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _skip_terminal_alm=True,
                    _max_iter_cap=min(int(self.max_iter), 25),
                )
            except BaseException:
                masked_weights[:] = saved_mw_b
                effective_base_weights[:] = saved_ebw_b
                masked_values = saved_mv_b
                weight_boosted = saved_wb_b
                need_slice_finalize = saved_nsf_b
                demoted_pseudo_rows.clear()
                demoted_pseudo_rows.update(saved_demoted_b)
                restore_electric_bdr_runtime(self, _boost_rt_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                raise
            trial_obj_b = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
            trial_wall_cnt = prev_wall_cnt
            if (
                trial_res.x is not None
                and trial_res.x.size >= self.base_switch_re
                and self.base_switch_re > self.n_angle
            ):
                tv_b = trial_res.x[self.n_angle : self.base_switch_re]
                trial_wall_cnt = int(np.count_nonzero((tv_b <= v_lo_phys + 0.02) | (tv_b >= v_hi_phys - 0.02)))
            boost_worsened = (not trial_res.converged) and (
                (not np.isfinite(trial_obj_b))
                or (np.isfinite(prev_obj_boost) and trial_obj_b >= prev_obj_boost * 1.50)
                or (
                    np.isfinite(prev_obj_boost)
                    and trial_obj_b >= prev_obj_boost * 1.05
                    and trial_wall_cnt >= prev_wall_cnt
                )
            )
            if boost_worsened:
                # 伪量测提权/改值未改善贴墙且导致目标显著恶化：无损回滚避免污染后续割线凸化并终止无效自救
                masked_weights[:] = saved_mw_b
                effective_base_weights[:] = saved_ebw_b
                masked_values = saved_mv_b
                weight_boosted = saved_wb_b
                need_slice_finalize = saved_nsf_b
                demoted_pseudo_rows.clear()
                demoted_pseudo_rows.update(saved_demoted_b)
                restore_electric_bdr_runtime(
                    self,
                    _boost_rt_snap,
                    invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                return False
            if demoted_pseudo_rows:
                for _dr_ac in demoted_pseudo_rows:
                    if 0 <= _dr_ac < base_is_pseudo.size:
                        base_is_pseudo[_dr_ac] = True
            result = trial_res
            cur_factor = _extract_ac_factor(result)
            cur_leverage = None
            _reset_anchor(result, cur_factor, None)
            bad_items = []
            normalized = None
            full_normalized_valid = False
            unconverged_stall_rounds = 0
            iter_capped_stall_rounds = 0
            consec_iter_capped_batch = 0
            unconv_exact_probe_used = 0
            unconv_exact_probe_failed = False
            exact_curv_stall_hit = False
            if result.converged:
                unconverged_total_rounds = 0
            return True

        def _try_boundary_node_rescue() -> bool:
            """单次贴边自救会话：最多连续推进 2~3 个子步直至收敛、目标无改善或全网无贴边，并刷新安全锚定初值 x0。"""
            nonlocal x0
            any_progressed = False
            sub_lim = rm_profile.bdr_sub_batch_limit
            for _sub in range(sub_lim):
                prev_sub_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                if not _try_boundary_node_rescue_once():
                    break
                any_progressed = True
                if result.converged:
                    break
                cur_sub_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                if np.isfinite(prev_sub_obj) and cur_sub_obj >= prev_sub_obj:
                    break
            if any_progressed and _can_warm_start_from(result):
                x0 = result.x.copy()
            return any_progressed

        flat_fallback_tried = bool(self.flat_start)
        warm_cont_tried = False

        def _adopt_bdr_restart_result(new_res: EstimateResult) -> None:
            """统一采纳 BDR 热续解/平启动兜底结果并同步刷新因子、锚点与停滞计数。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal x0, unconverged_stall_rounds, unconverged_total_rounds
            nonlocal iter_capped_stall_rounds, consec_iter_capped_batch
            nonlocal unconv_exact_probe_used, unconv_exact_probe_failed, exact_curv_stall_hit
            result = new_res
            if _can_warm_start_from(result):
                x0 = result.x.copy()
            cur_factor = _extract_ac_factor(result)
            cur_leverage = None
            _reset_anchor(result, cur_factor, None)
            bad_items = []
            normalized = None
            full_normalized_valid = False
            unconverged_stall_rounds = 0
            unconverged_total_rounds = 0
            iter_capped_stall_rounds = 0
            consec_iter_capped_batch = 0
            unconv_exact_probe_used = 0
            unconv_exact_probe_failed = False
            exact_curv_stall_hit = False

        _base_dt_codes_ac = np.asarray(base_table.device_type_code, dtype=np.int16)
        _base_mt_codes_ac = np.asarray(base_table.meas_type_code, dtype=np.int16)
        _base_st_codes_ac = measurement_table_status_code(base_table)
        _base_non_zi_real_ac = (
            (_base_st_codes_ac != MEAS_STATUS_PSEUDO)
            & (~base_is_pseudo)
            & (_base_dt_codes_ac != DEVICE_TYPE_ACPowerBalance)
            & (_base_mt_codes_ac != MEAS_TYPE_P_LOSS_BALANCE)
        )

        def _build_active_real_mask(w_vec: np.ndarray) -> np.ndarray:
            return active_mask & _base_non_zi_real_ac & (w_vec > 1.0e-3) & (w_vec <= 1.0e5)

        def _try_warm_continuation() -> bool:
            """若在当前活跃量测集上跑满 max_iter 仍未收敛，局部复位贴墙电压与逃逸辅助状态后清零阻尼续跑一次。"""
            nonlocal warm_cont_tried, cur_factor, shared_aat_solver, full_normalized_valid
            if (
                result.converged
                or warm_cont_tried
                or int(getattr(result, "iterations", 0)) < min(20, int(self.max_iter))
            ):
                return False
            xv = result.x
            if xv is None or xv.size == 0 or not np.all(np.isfinite(xv)) or not np.isfinite(float(result.objective)):
                return False
            if self.n_angle > 0:
                ap = xv[: self.n_angle]
                if float(ap.min()) < float(self.angle_min_rad) + 0.1 or float(ap.max()) > float(self.angle_max_rad) - 0.1:
                    return False
            cont_x0 = xv.copy()
            if self.base_switch_re > self.n_angle:
                vp = cont_x0[self.n_angle : self.base_switch_re]
                pin_v_m = (vp < float(self._effective_voltage_min()) + 0.03) | (vp > float(self.voltage_max) - 0.03)
                if np.any(pin_v_m):
                    v_nom = float(np.clip(1.0, float(self._effective_voltage_min()) + 0.05, float(self.voltage_max) - 0.05))
                    cont_x0[self.n_angle : self.base_switch_re][pin_v_m] = v_nom
            if self.n_state > self.base_switch_re and xv.size == x0.size:
                esc_m = np.abs(cont_x0[self.base_switch_re :] - x0[self.base_switch_re :]) > 20.0
                if np.any(esc_m):
                    cont_x0[self.base_switch_re :][esc_m] = x0[self.base_switch_re :][esc_m]
            warm_cont_tried = True
            _ac_wc_snap = snapshot_electric_bdr_runtime(self)
            try:
                cont_res = self.estimate(
                    base_plan_tables,
                    x0=cont_x0,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=masked_weights,
                    _value_override=masked_values,
                    _shared_aat_solver=shared_aat_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _hint_lm_damping=0.0,
                    _skip_terminal_alm=True,
                    _max_iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter)),
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _ac_wc_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                raise
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            cont_obj = float(cont_res.objective) if np.isfinite(cont_res.objective) else float("inf")
            if not (cont_res.converged or (np.isfinite(cont_obj) and cont_obj < 0.95 * prev_obj)):
                restore_electric_bdr_runtime(
                    self,
                    _ac_wc_snap,
                    invalidate_factors=bool(getattr(cont_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                return False
            _adopt_bdr_restart_result(cont_res)
            return True

        def _try_flat_start_fallback() -> bool:
            """热启动叠加坏数据落入局部极小未收敛时，在当前活跃量测集上执行一次平启动兜底重算。"""
            nonlocal flat_fallback_tried, cur_factor, shared_aat_solver, full_normalized_valid
            if result.converged or flat_fallback_tried:
                return False
            flat_fallback_tried = True
            x_flat = self.initial_state(flat=True)
            _ac_fl_snap = snapshot_electric_bdr_runtime(self)
            try:
                flat_res = self.estimate(
                    base_plan_tables,
                    x0=x_flat,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=masked_weights,
                    _value_override=masked_values,
                    _shared_aat_solver=shared_aat_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _skip_terminal_alm=True,
                    _max_iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter)),
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _ac_fl_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                raise
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj = float(flat_res.objective) if np.isfinite(flat_res.objective) else float("inf")
            if not (flat_res.converged or (np.isfinite(flat_obj) and flat_obj < 0.8 * prev_obj)):
                restore_electric_bdr_runtime(
                    self,
                    _ac_fl_snap,
                    invalidate_factors=bool(getattr(flat_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                return False
            _adopt_bdr_restart_result(flat_res)
            return True

        def _prioritize_unconverged_candidates(cands: List[BadDataItem]) -> List[BadDataItem]:
            return prioritize_electric_bdr_candidates(cands, result, masked_weights, n_base, threshold, cur_row_thr)

        def _try_ac_secant_convexification(
            *,
            for_bdr_recovery: bool = False,
            c_seq: Optional[Sequence[float]] = None,
            prefer_flat_zi: bool = False,
        ) -> bool:
            """残余离群分桶定权 Cauchy-Lorentz 二次衰减割线凸化镇定（委托公共 se_bdr_engine）。

            ``c_seq`` 为空时使用完整三级阶梯 (3.6, 2.4, 1.8)；热启动于近稳健解时可仅传末级 ``(1.8,)``。
            当存在高权零注入约束且常规热启动割线受 Maratos 弯曲流形锁死未能收敛（或 ``prefer_flat_zi=True``）时，
            从平启动执行分桶 Cauchy 割线叠加零注入权同伦 ``(20 -> 1e3 -> full)`` 同步破壁。
            """
            nonlocal result, cur_factor, cur_leverage, normalized, full_normalized_valid, x0, masked_values, weight_boosted
            seq_use = tuple(c_seq) if c_seq else (3.6, 2.4, 1.8)
            stg_off = max(0, 3 - len(seq_use))
            real_sec_ac = _build_active_real_mask(masked_weights)
            zi_sec_ac = (
                active_mask
                & (_base_dt_codes_ac == DEVICE_TYPE_ACPowerBalance)
                & (masked_weights >= 1.0e5)
            )
            has_zi_sec = bool(np.any(zi_sec_ac) and not np.all(zi_sec_ac))

            _has_flat_zi_backup = bool(has_zi_sec and (not c_seq) and (not prefer_flat_zi))
            # 割线凸化多阶段共用独立局部 PARDISO/CHOLMOD/分区舒尔求解器与稀疏计划，免除每阶段重做 METIS 符号分析，
            # 同时与外层 BDR 持久因子完全隔离，退出时立即释放。
            if not hasattr(self, "_voltage_bbd_separator_hint_ready"):
                self._voltage_bbd_separator_hint = (
                    build_electric_voltage_separator_hint(self) if int(self.n_state) >= 20000 else None
                )
                self._voltage_bbd_separator_hint_ready = True
            _sec_local_solver = (
                CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=True,
                    ordering_method="auto",
                    partition_separator_hint=self._voltage_bbd_separator_hint,
                )
                if shared_aat_solver is not None
                else None
            )

            def _est_ac_sec(cx: np.ndarray, w_sec: np.ndarray, stg_i: int) -> EstimateResult:
                return self.estimate(
                    base_plan_tables,
                    x0=cx,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=w_sec,
                    _value_override=masked_values,
                    _shared_aat_solver=_sec_local_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _hint_lm_damping=0.0,
                    _skip_terminal_alm=True,
                    _max_iter_cap=None,
                    _allow_curvature_stall_handoff=(2 if ((stg_i + stg_off) < 2 or _has_flat_zi_backup) else False),
                    _allow_bdr_coarse_stop=False,
                )

            def _run_flat_zi_secant() -> Tuple[bool, EstimateResult, Optional[np.ndarray]]:
                # 从纯净平启动执行割线+零注入同伦时，屏蔽贴墙自救阶段可能产生的伪量测误提权/电压改值，
                # 防止高压重载区真实高电压节点被强提权至 w=10 的 V=1.0 伪量测锁死不收敛
                w_clean_zi = np.where(active_mask, base_weights, 0.0)
                real_clean_zi = _build_active_real_mask(w_clean_zi)
                zi_clean_ac = (
                    active_mask
                    & (_base_dt_codes_ac == DEVICE_TYPE_ACPowerBalance)
                    & (w_clean_zi >= 1.0e5)
                )
                x_fl_s = self.initial_state(flat=True)
                z_fl_s = np.asarray(base_table.value, dtype=np.float64)
                ze_fl_s = np.empty(n_base, dtype=np.float64)
                r_fl_s = np.empty(n_base, dtype=np.float64)
                self.evaluate(x_fl_s, base_plan_tables, out=ze_fl_s)
                self._measurement_residual(z_fl_s, ze_fl_s, base_plan_tables, out=r_fl_s)
                zi_caps_s: Tuple[Optional[float], ...] = (20.0, 1.0e3, None)

                def _est_ac_sec_zi(cx: np.ndarray, w_sec: np.ndarray, stg_i: int) -> EstimateResult:
                    is_fin = stg_i >= len(zi_caps_s) - 1
                    return self.estimate(
                        base_plan_tables,
                        x0=cx,
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=w_sec,
                        _value_override=None,
                        _shared_aat_solver=_sec_local_solver,
                        _shared_aat_plan=shared_aat_plan,
                        _hint_lm_damping=0.0,
                        _skip_terminal_alm=True,
                        _max_iter_cap=(None if is_fin else min(int(self.max_iter), 25)),
                        _allow_curvature_stall_handoff=(2 if not is_fin else False),
                        _allow_bdr_coarse_stop=False,
                    )

                ok_fz, res_fz = run_electric_secant_convexification(
                    self,
                    result,
                    masked_weights=w_clean_zi,
                    real_mask=real_clean_zi,
                    estimate_stage_fn=_est_ac_sec_zi,
                    c_mult_seq=(3.6, 2.4, 1.8),
                    min_real_rows=6,
                    min_bucket_size=4,
                    min_atten=1.0e-5,
                    bg_floor=0.15,
                    init_x=x_fl_s,
                    init_residual=r_fl_s,
                    zi_homotopy_mask=zi_clean_ac,
                    zi_cap_seq=zi_caps_s,
                )
                if ok_fz:
                    res_fz._flat_restarted_secant = True
                return ok_fz, res_fz, (w_clean_zi if ok_fz else None)

            ok_sec = False
            new_res = result
            clean_w_adopted: Optional[np.ndarray] = None
            # 若存在高权零注入且此前热启动求解已明确遭遇曲率流形卡死（_curv_stall_exited），
            # 直接优先执行平启动+零注入同伦割线（避免在已卡死的弯曲流形上白跑 3 轮热启动割线），
            # 未收敛时仍自动回退常规热启动割线，保障 100% 收敛覆盖。
            _auto_prefer_flat_zi = bool(
                prefer_flat_zi or (has_zi_sec and bool(getattr(result, "_curv_stall_exited", False)))
            )
            try:
                if _auto_prefer_flat_zi and has_zi_sec and not c_seq:
                    ok_sec, new_res, clean_w_adopted = _run_flat_zi_secant()
                if not ok_sec:
                    ok_sec, new_res = run_electric_secant_convexification(
                        self,
                        result,
                        masked_weights=masked_weights,
                        real_mask=real_sec_ac,
                        estimate_stage_fn=_est_ac_sec,
                        c_mult_seq=seq_use,
                        min_real_rows=6,
                        min_bucket_size=4,
                    )
                if (not ok_sec) and has_zi_sec and (not c_seq) and (not _auto_prefer_flat_zi):
                    ok_sec, new_res, clean_w_adopted = _run_flat_zi_secant()
            finally:
                if _sec_local_solver is not None and hasattr(_sec_local_solver, "_reset_pardiso"):
                    try:
                        _sec_local_solver._reset_pardiso()
                    except Exception:
                        pass
            if not ok_sec:
                return False
            if clean_w_adopted is not None:
                masked_weights[:] = clean_w_adopted
                effective_base_weights[:] = base_weights
                masked_values = None
                weight_boosted = False
                demoted_pseudo_rows.clear()
                base_is_pseudo[:] = orig_base_is_pseudo
            result = new_res
            if _can_warm_start_from(result):
                x0 = result.x.copy()
            cur_factor = None
            cur_leverage = None
            normalized = None
            _reset_anchor(result, None, None)
            full_normalized_valid = False
            return True

        micro_stall_streak = 0
        clean_under_tiny_streak = 0
        best_tail_peak_q = float("inf")
        unconv_bdr_recovery_used = 0
        defer_unconv_recov = 0
        defer_exact_failed = False
        defer_last_rob_obj = float("inf")
        cap_hit_rescued = False
        iter_capped_stall_rounds = 0
        consec_iter_capped_batch = 0
        unconv_exact_probe_used = 0
        unconv_exact_probe_failed = False
        exact_curv_stall_hit = False
        while True:
            if len(removed) >= burst_max_remove:
                if (not cap_hit_rescued) and rescue_rounds < 6 and _try_boundary_node_rescue_once():
                    cap_hit_rescued = True
                    rescue_rounds += 1
                    clean_under_tiny_streak = 0
                    continue
                if _try_flat_start_fallback():
                    clean_under_tiny_streak = 0
                    continue
                break
            if round_idx >= 20 and micro_stall_streak >= 4:
                break
            if clean_under_tiny_streak >= 2:
                break
            if (
                (not result.converged)
                and (not bool(getattr(result, "_coarse_stopped", False)))
                and (not bool(getattr(result, "_iter_capped", False)))
                and rescue_rounds < 6
                and unconverged_total_rounds >= 6
                and len(bad_items) < 32
                and _try_boundary_node_rescue()
            ):
                rescue_rounds += 1
                continue
            if (
                (not result.converged)
                and (not bool(getattr(result, "_coarse_stopped", False)))
                and (not bool(getattr(result, "_iter_capped", False)))
                and (unconverged_stall_rounds >= 8 or unconverged_total_rounds >= 20)
            ):
                if rescue_rounds < 6 and _try_boundary_node_rescue():
                    rescue_rounds += 1
                    continue
                break
            if (not result.converged) and (
                iter_capped_stall_rounds >= 4
                or consec_iter_capped_batch >= 10
                or (
                    unconv_exact_probe_used >= 1
                    and consec_iter_capped_batch >= 4
                    and (iter_capped_stall_rounds >= 2 or unconv_exact_probe_failed)
                )
            ):
                # 连续 4 轮中间截断停滞、累计 10 轮持续未收敛，或无截断探针已证失败仍持续未收敛达 4 轮：
                # 提前转入终段精确/稳健割线同伦求解，杜绝错盆地数十轮空转与数百条无辜测点雪崩误杀
                break
            if (
                (not result.converged)
                and round_idx >= 3
                and (_raw_max_remove is not None or self.params.max_remove is not None)
                and result.residual is not None
                and int(result.residual.size) == n_base
            ):
                # 坏数据风暴远超显式 max_remove 预算（残留 >5σ 粗差 >= 10×配额且 >=200 条）时，
                # 硬删循环在数学上不可能删尽，提前交由终段稳健割线+零注入同伦避免数十轮低效空转
                _storm_real_m = _build_active_real_mask(masked_weights)
                if np.any(_storm_real_m):
                    _storm_u = np.sqrt(masked_weights[_storm_real_m]) * np.abs(result.residual[_storm_real_m])
                    if int(np.count_nonzero(_storm_u > max(float(base_threshold), 5.0))) >= max(200, 10 * int(burst_max_remove)):
                        break
            if bdr_defer_unconv_enabled() and (not result.converged):
                # 未收敛态不依据未收敛残差删除：先无截断精确求解，仍不收敛则割线凸化稳健求解；均失败则停止删除。
                # 精算失败过一次后后续补救直接割线凸化；稳健收敛目标较上次补救下降 < 3% 视为停滞并停止删除。
                if defer_unconv_recov < 4:
                    defer_unconv_recov += 1
                    if not defer_exact_failed:
                        _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True, allow_coarse_stop=False)
                        if not result.converged:
                            defer_exact_failed = True
                    if not result.converged:
                        _sec_pre_w = masked_weights.copy()
                        _sec_pre_orig_obj = float("nan")
                        _sec_pre_jdof = float("inf")
                        if (
                            result.residual is not None
                            and int(result.residual.size) == n_base
                            and np.all(np.isfinite(result.residual))
                        ):
                            _sec_pre_r = np.asarray(result.residual, dtype=np.float64)
                            _sec_pre_orig_obj = 0.5 * float(np.dot(_sec_pre_w, _sec_pre_r * _sec_pre_r))
                            _sec_dof = max(1, int(np.count_nonzero(_sec_pre_w > 0.0)) - int(self.n_state))
                            _sec_pre_jdof = (2.0 * _sec_pre_orig_obj) / float(_sec_dof)
                        if defer_unconv_recov >= 2:
                            # 热启动于上一轮稳健收敛解附近：先仅执行末级割线 (c=1.8)，失败再回退完整三级阶梯
                            _try_ac_secant_convexification(for_bdr_recovery=True, c_seq=(1.8,))
                        if not result.converged:
                            _try_ac_secant_convexification(for_bdr_recovery=True)
                        if (
                            result.converged
                            and np.isfinite(_sec_pre_orig_obj)
                            and _sec_pre_jdof < 0.25
                            and result.residual is not None
                            and int(result.residual.size) == n_base
                            and np.all(np.isfinite(result.residual))
                        ):
                            _sec_new_r = np.asarray(result.residual, dtype=np.float64)
                            _sec_new_orig_obj = 0.5 * float(np.dot(_sec_pre_w, _sec_new_r * _sec_new_r))
                            if _sec_new_orig_obj > 1.35 * _sec_pre_orig_obj + 1.0:
                                # 低残差密度健康态被改权割线拉崩原始 WLS 目标：禁止拿割线假峰驱动 BDR 误删好量测，标记待终轮精确重解
                                setattr(result, "_secant_degraded_orig_wls", True)
                                bad_items = []
                                normalized = None
                                full_normalized_valid = False
                                break
                    bad_items = []
                    normalized = None
                    full_normalized_valid = False
                    if result.converged:
                        if _can_warm_start_from(result):
                            x0 = result.x.copy()
                        cur_rob_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                        stalled_rob = bool(np.isfinite(defer_last_rob_obj) and cur_rob_obj > 0.97 * defer_last_rob_obj)
                        defer_last_rob_obj = cur_rob_obj
                        if stalled_rob:
                            break
                        continue
                break
            round_idx += 1
            if verbose:
                print(
                    f"Bad-data removal round {round_idx}: "
                    f"measurements={int(np.count_nonzero(active_mask))}"
                )
            candidates = _prioritize_unconverged_candidates([
                item
                for item in bad_items
                if (int(item.measurement.idx), str(item.measurement.name)) not in protected_keys
                and not (0 <= int(getattr(item, "row_pos", -1)) < n_base and bool(base_is_pseudo[int(item.row_pos)]))
            ])
            if not candidates:
                if (getattr(result, "_coarse_stopped", False) or getattr(result, "_iter_capped", False)) and last_ext_exact_checked_len != len(removed):
                    last_ext_exact_checked_len = len(removed)
                    _ensure_exact_result(
                        iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter)),
                        allow_handoff=True,
                        skip_alm=True,
                    )
                if not result.converged and unconv_bdr_recovery_used < 1:
                    # 仅在纯 WLS 被截断未收敛时执行一次无截断同权 WLS 恢复（严禁将改权割线凸化解混入 WLS 杠杆 BDR），
                    # 若纯 WLS 收敛至无偏驻点则立刻刷新因子重检坏数据并续跑 BDR。
                    unconv_bdr_recovery_used += 1
                    _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True)
                    if result.converged:
                        unconverged_stall_rounds = 0
                        unconverged_total_rounds = 0
                        full_normalized_valid = False
                        if _can_warm_start_from(result):
                            x0 = result.x.copy()
                if not full_normalized_valid:
                    _refresh_exact_factor_for_current()
                    final_res, _ = _finalize_masked_result(
                        result, cur_factor, None, run_terminal_alm=False, rebind_estimator_caches=False
                    )
                    bad_items, sliced_norm_ac = self.identify_bad_data(final_res, base_threshold)
                    full_normalized_valid = True
                    # 将切片后的 row_pos 与精确杠杆缓存映射回基础表行号，供后续 Block Woodbury 传播复用
                    keep_rows_cur = np.flatnonzero(active_mask)
                    _raw_um_ac = getattr(self, "_last_unmasked_pseudo_rows", None)
                    if _raw_um_ac:
                        self._last_unmasked_pseudo_rows = {
                            int(keep_rows_cur[int(r_u)])
                            for r_u in _raw_um_ac
                            if 0 <= int(r_u) < int(keep_rows_cur.size)
                        }
                    if sliced_norm_ac is not None and int(np.asarray(sliced_norm_ac).size) == int(keep_rows_cur.size):
                        full_norm_ac = np.zeros(n_base, dtype=np.float64)
                        full_norm_ac[keep_rows_cur] = np.asarray(sliced_norm_ac, dtype=np.float64)
                        normalized = full_norm_ac
                    else:
                        normalized = None
                    lev_pair = getattr(self, "_last_leverage_cache", None)
                    if isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(final_res) and lev_pair[1] is not None:
                        full_lev = np.zeros(n_base, dtype=np.float64)
                        full_lev[keep_rows_cur] = lev_pair[1]
                        cur_leverage = full_lev
                    thr_pair = getattr(self, "_last_adaptive_bad_threshold", None)
                    if isinstance(thr_pair, tuple) and len(thr_pair) == 3 and thr_pair[0] == id(final_res):
                        if thr_pair[2] is not None:
                            if cur_row_thr is not None and int(np.asarray(cur_row_thr).size) == n_base:
                                full_thr = np.asarray(cur_row_thr, dtype=np.float64).copy()
                            else:
                                full_thr = np.full(n_base, float(thr_pair[1]), dtype=np.float64)
                            full_thr[keep_rows_cur] = thr_pair[2]
                            cur_row_thr = full_thr
                        elif cur_row_thr is not None and int(np.asarray(cur_row_thr).size) == n_base:
                            # 仅刷新活跃行标量门限，严禁清空已删行的历史欠标定低门限（防终解重纳入复活真粗差）
                            full_thr = np.asarray(cur_row_thr, dtype=np.float64).copy()
                            full_thr[keep_rows_cur] = float(thr_pair[1])
                            cur_row_thr = full_thr
                        else:
                            cur_row_thr = None
                    _reset_anchor(result, cur_factor, cur_leverage)
                    for item in bad_items:
                        item.row_pos = int(keep_rows_cur[int(item.row_pos)])
                    candidates = _prioritize_unconverged_candidates([
                        item
                        for item in bad_items
                        if (int(item.measurement.idx), str(item.measurement.name)) not in protected_keys
                        and not (0 <= int(getattr(item, "row_pos", -1)) < n_base and bool(base_is_pseudo[int(item.row_pos)]))
                    ])
                    if not candidates:
                        if getattr(result, "_alm_skipped", False) and last_ext_exact_checked_len != len(removed):
                            last_ext_exact_checked_len = len(removed)
                            _ensure_exact_result(
                                iter_cap=None,
                                allow_handoff=True,
                                skip_alm=False,
                            )
                            bad_items = []
                            continue
                        if result.converged:
                            if removed or bool(getattr(result, "_secant_degraded_orig_wls", False)) or bool(getattr(result, "_robust_reweighted_converged", False)):
                                # 已有被删测点或处于稳健改权收敛态时交由循环外统一执行后验重纳入、平启动重解与终端投影，不得提前绕过
                                break
                            final_res, final_norm_ac = _finalize_masked_result(result, cur_factor, normalized, run_terminal_alm=True)
                            populate_bad_data_device_names(bad_items, self.measurement_device_names)
                            populate_bad_data_device_names(removed, self.measurement_device_names)
                            self._last_bad_data_cache = (
                                (
                                    obj_id_key(final_res),
                                    float(base_threshold),
                                    list(bad_items),
                                    final_norm_ac,
                                    make_weakref_or_none(final_res),
                                )
                                if final_norm_ac is not None
                                else None
                            )
                            return final_res, removed
                        if rescue_rounds < 3 and _try_boundary_node_rescue():
                            rescue_rounds += 1
                            continue
                        break
                else:
                    if rescue_rounds < 3 and _try_boundary_node_rescue():
                        rescue_rounds += 1
                        continue
                    break

            extreme_only_mode = len(removed) >= max_remove
            severe_burst_only = len(removed) >= ext_max_remove
            if extreme_only_mode:
                cur_ext_floor = compute_robust_outlier_norm_floor(
                    result.residual,
                    masked_weights,
                    float(threshold),
                    protected_mask=base_is_pseudo,
                    n_state=self.n_state,
                )
                if severe_burst_only:
                    cur_ext_floor = max(cur_ext_floor, 10.0, 2.5 * float(threshold))

                def _pass_ac_ext(it_a: BadDataItem) -> bool:
                    rn_a = float(it_a.normalized_residual)
                    rp_a = int(getattr(it_a, "row_pos", -1))
                    rt_a = (
                        float(cur_row_thr[rp_a])
                        if (cur_row_thr is not None and 0 <= rp_a < cur_row_thr.size)
                        else float(threshold)
                    )
                    eff_rn_a = rn_a * (float(threshold) / rt_a) if rt_a > float(threshold) else rn_a
                    floor_a_use = min(cur_ext_floor, ext_norm_floor) if rt_a > float(threshold) else cur_ext_floor
                    if eff_rn_a >= floor_a_use:
                        return True
                    return bool(
                        (not severe_burst_only)
                        and base_elec_groups is not None
                        and 0 <= rp_a < base_elec_groups.size
                        and int(base_elec_groups[rp_a]) == 11
                        and (rn_a / max(rt_a, float(threshold), 1.0e-12)) >= 1.15
                    )

                candidates = [it for it in candidates if _pass_ac_ext(it)]
                if not candidates:
                    if (
                        (
                            getattr(result, "_coarse_stopped", False)
                            or getattr(result, "_iter_capped", False)
                            or getattr(result, "_alm_skipped", False)
                        )
                        and last_ext_exact_checked_len != len(removed)
                    ):
                        last_ext_exact_checked_len = len(removed)
                        need_alm_exit = bool(getattr(result, "_alm_skipped", False))
                        _ensure_exact_result(
                            iter_cap=(
                                None
                                if need_alm_exit
                                else rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter))
                            ),
                            allow_handoff=True,
                            skip_alm=(not need_alm_exit),
                        )
                        bad_items = []
                        continue
                    if not full_normalized_valid:
                        bad_items = []
                        continue
                    if rescue_rounds < 6 and _try_boundary_node_rescue():
                        rescue_rounds += 1
                        clean_under_tiny_streak = 0
                        continue
                    if _try_flat_start_fallback():
                        clean_under_tiny_streak = 0
                        continue
                    break

            def _apply_screen_outcome(
                add_rows: Sequence[int],
                prev_x_in: np.ndarray,
                prev_H_in,
                prev_weights_in: np.ndarray,
                trial_coarse: bool,
                used_anchor_wb: bool,
                wb_cum_rows: Optional[List[int]],
            ):
                """对已接受的批删/单删结果执行统一低成本筛查与精确复检兜底（委托公共 se_bdr_engine）。"""
                nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid, cur_row_thr
                nonlocal last_ext_exact_checked_len, cur_row_thr_epoch, cur_row_thr_key

                def _ref_fac(tf):
                    nonlocal cur_factor, result
                    cur_factor = tf
                    return _refresh_exact_factor_for_current(), cur_factor, result

                out_scr = apply_electric_bdr_screen_outcome(
                    self,
                    result=result,
                    cur_factor=cur_factor,
                    cur_leverage=cur_leverage,
                    anchor=anchor_state,
                    add_rows=add_rows,
                    prev_x_in=prev_x_in,
                    prev_H_in=prev_H_in,
                    prev_weights_in=prev_weights_in,
                    trial_coarse=trial_coarse,
                    used_anchor_wb=used_anchor_wb,
                    wb_cum_rows=wb_cum_rows,
                    wb_max_rank=wb_max_rank,
                    masked_weights=masked_weights,
                    active_mask=active_mask,
                    base_is_pseudo=base_is_pseudo,
                    base_table=base_table,
                    base_measurements=None,
                    n_base=n_base,
                    threshold=threshold,
                    base_threshold=base_threshold,
                    fast_final_verify=fast_final_verify,
                    extract_factor_fn=_extract_ac_factor,
                    current_fast_row_thr_fn=_current_fast_row_thr,
                    refresh_exact_factor_fn=_ref_fac,
                    finalize_for_identify_fn=lambda r, f: _finalize_masked_result(
                        r, f, None, run_terminal_alm=False, rebind_estimator_caches=False
                    )[0],
                    require_converged_for_fast_candidates=False,
                    last_exact_checked_len=last_ext_exact_checked_len,
                    removed_count=len(removed),
                    ensure_exact_step_fn=lambda: (
                        _ensure_exact_result(
                            iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter)),
                            allow_handoff=True,
                            skip_alm=True,
                        ),
                        result,
                        cur_factor,
                    ),
                )
                result = out_scr["result"]
                cur_factor = out_scr["cur_factor"]
                cur_leverage = out_scr["cur_leverage"]
                bad_items = out_scr["bad_items"]
                normalized = out_scr["normalized"]
                full_normalized_valid = out_scr["full_normalized_valid"]
                last_ext_exact_checked_len = out_scr["last_exact_checked_len"]
                if bdr_unconv_guard_enabled() and out_scr.get("has_row_thr"):
                    _new_rt = out_scr["cur_row_thr"]
                    _thr_pair_s = getattr(self, "_last_adaptive_bad_threshold", None)
                    _eff_thr_s = (
                        float(_thr_pair_s[1])
                        if (isinstance(_thr_pair_s, tuple) and len(_thr_pair_s) >= 2 and np.isfinite(float(_thr_pair_s[1])))
                        else float(threshold)
                    )
                    if (
                        _new_rt is not None
                        and cur_row_thr is not None
                        and int(np.asarray(_new_rt).size) == n_base
                        and int(np.asarray(cur_row_thr).size) == n_base
                    ):
                        _merged_rt = np.asarray(cur_row_thr, dtype=np.float64).copy()
                        _merged_rt[active_mask] = np.asarray(_new_rt, dtype=np.float64)[active_mask]
                        cur_row_thr = _merged_rt
                    elif _new_rt is None and cur_row_thr is not None and int(np.asarray(cur_row_thr).size) == n_base:
                        _merged_rt = np.asarray(cur_row_thr, dtype=np.float64).copy()
                        _merged_rt[active_mask] = _eff_thr_s
                        cur_row_thr = _merged_rt
                    else:
                        cur_row_thr = _new_rt
                    cur_row_thr_epoch += 1
                    cur_row_thr_key = None
                return out_scr["early_done"]

            accepted_removal = False
            early_clean_done = False
            started_with_full_norm = bool(full_normalized_valid)
            ac_dec_factor = cur_factor if cur_factor is not None else extract_electric_bdr_factor(self, result, allow_superlu=True)
            if (
                full_normalized_valid
                and len(candidates) >= 2
                and ac_dec_factor is not None
                and result.H is not None
                and int(result.H.shape[0]) == n_base
            ):
                ac_cand_map = {
                    int(it.row_pos): it
                    for it in candidates
                    if 0 <= int(getattr(it, "row_pos", -1)) < n_base and active_mask[int(it.row_pos)]
                }
                if len(ac_cand_map) >= 2:
                    ac_in_rows = [int(it.row_pos) for it in candidates if int(getattr(it, "row_pos", -1)) in ac_cand_map]
                    ac_in_norms = [float(ac_cand_map[r].normalized_residual) for r in ac_in_rows]
                    dec_rows, dec_norms = decorrelate_bad_data_candidates_one_step(
                        result.H,
                        result.residual,
                        masked_weights,
                        ac_in_rows,
                        ac_in_norms,
                        ac_dec_factor,
                        threshold,
                        is_pseudo=base_is_pseudo,
                        row_thresholds=cur_row_thr,
                        preserve_exact_unmasked=True,
                        converged=bool(
                            result.converged
                            and not getattr(result, "_iter_capped", False)
                            and not getattr(result, "_coarse_stopped", False)
                        ),
                    )
                    if dec_rows.size > 0:
                        reordered_ac: List[BadDataItem] = []
                        for r_d, n_d in zip(dec_rows.tolist(), dec_norms.tolist()):
                            it_d = ac_cand_map.get(int(r_d))
                            if it_d is not None:
                                reordered_ac.append(
                                    BadDataItem(
                                        measurement=it_d.measurement,
                                        residual=it_d.residual,
                                        normalized_residual=float(n_d),
                                        estimated_value=it_d.estimated_value,
                                        measured_value=it_d.measured_value,
                                        row_pos=it_d.row_pos,
                                    )
                                )
                        if reordered_ac:
                            candidates = _prioritize_unconverged_candidates(reordered_ac)
            _n_strong_ac = sum(1 for it in candidates if float(it.normalized_residual) >= ext_norm_floor)
            auto_burst_mode = (
                (_raw_max_remove is None and self.params.max_remove is None)
                and _meas_cap_base >= 300
                and burst_max_per_round > max_remove_per_round
                and _n_strong_ac > max_remove_per_round
            )
            auto_round_burst_ac = (
                (_raw_max_per_round is None and getattr(self.params, "max_remove_per_round", None) is None)
                and (not auto_burst_mode)
                and _meas_cap_base >= 80
                and _n_strong_ac >= max(int(max_remove_per_round) + 1, 4)
            )
            eff_total_cap = (
                burst_max_remove
                if (severe_burst_only or auto_burst_mode)
                else (ext_max_remove if extreme_only_mode else max_remove)
            )
            eff_round_cap = (
                burst_max_per_round
                if auto_burst_mode
                else (
                    max(int(burst_max_per_round), int(max_remove_per_round), 10)
                    if auto_round_burst_ac
                    else (ext_max_per_round if extreme_only_mode else max_remove_per_round)
                )
            )
            remaining_quota = eff_total_cap - len(removed)
            cur_H_csr = (
                (result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr())
                if (result.H is not None and issparse(result.H) and int(result.H.shape[0]) == n_base)
                else None
            )
            cur_col_degrees = (
                compute_active_column_degrees(cur_H_csr, active_mask, masked_weights)
                if cur_H_csr is not None
                else None
            )
            # 未收敛态交流电流幅值因果序保护：
            # 在超低阻交流网未收敛畸变态下，两端电压/相角撕裂会在轻载低阻支路上诱导出虚假巨额电流幅值 z_est >> z；
            # 若同轮仍存在功率/电压或爆冲型粗差元凶，暂缓删除此类被动轻载电流幅值候选，待元凶清除、相角收敛后再复检。
            # 豁免两类非被动真凶：
            # 1) 已通过有界截断损失证伪的健康 GNC 稳健移交态（_gnc_dom_handoff=True，非撕裂发散态）；
            # 2) 精确死表归零（|z| <= 1e-6）或同组超高权异构主凶（w >= 10*med_w），杜绝归零高权电流霸主被无限期雪藏而连杀周边好表。
            _is_gnc_handoff_ac = bool(getattr(result, "_gnc_dom_handoff", False))
            if (
                bdr_unconv_guard_enabled()
                and (not result.converged)
                and (not _is_gnc_handoff_ac)
                and len(candidates) >= 2
                and result.z_est is not None
                and int(np.asarray(result.z_est).size) == n_base
                and getattr(base_table, "meas_type_code", None) is not None
            ):
                _mt_ac_c = np.asarray(base_table.meas_type_code, dtype=np.int16)
                _zv_ac_c = np.asarray(base_table.value, dtype=np.float64)
                _ze_ac_c = np.asarray(result.z_est, dtype=np.float64)
                _i_mag_codes = (
                    int(MEAS_TYPE_I_FROM),
                    int(MEAS_TYPE_I_TO),
                    int(MEAS_TYPE_I_THIRD),
                    int(MEAS_TYPE_I_GEN),
                    int(MEAS_TYPE_I_LOAD),
                )
                _rw_pi_ac = masked_weights[active_mask & (masked_weights > 0.5) & (masked_weights <= 1.0e5)]
                _med_w_pi_ac = float(np.median(_rw_pi_ac)) if _rw_pi_ac.size >= 8 else 0.0
                _non_passive_i = [
                    it_c
                    for it_c in candidates
                    if not (
                        0 <= int(getattr(it_c, "row_pos", -1)) < n_base
                        and int(_mt_ac_c[int(it_c.row_pos)]) in _i_mag_codes
                        and float(_ze_ac_c[int(it_c.row_pos)]) >= 0.25
                        and 1.0e-6 < float(_zv_ac_c[int(it_c.row_pos)]) < 0.25 * float(_ze_ac_c[int(it_c.row_pos)])
                        and not (_med_w_pi_ac > 0.0 and float(masked_weights[int(it_c.row_pos)]) >= 10.0 * _med_w_pi_ac)
                    )
                ]
                if _non_passive_i and len(_non_passive_i) < len(candidates):
                    candidates = _non_passive_i
            # 多处坏数据并存时，在单步上限内按标准化残差降序做拓扑隔离安全批量剔除
            if batch_cooldown > 0:
                batch_cooldown -= 1
            elif len(candidates) >= 2 and remaining_quota >= 2 and eff_round_cap >= 2 and result.H is not None:
                valid_cands = [
                    item
                    for item in candidates
                    if 0 <= int(getattr(item, "row_pos", -1)) < n_base
                    and active_mask[int(getattr(item, "row_pos", -1))]
                    and not _is_critical_leverage_row(int(getattr(item, "row_pos", -1)))
                ]
                if cur_H_csr is not None and cur_col_degrees is not None and valid_cands:
                    usable_ac_p, single_deg_ac_p = partition_single_degree_critical_rows(
                        cur_H_csr,
                        [int(it.row_pos) for it in valid_cands],
                        cur_col_degrees,
                    )
                    if single_deg_ac_p:
                        sd_rows_ac = [int(valid_cands[sp_i].row_pos) for sp_i in single_deg_ac_p]
                        us_rows_ac = [int(valid_cands[up_i].row_pos) for up_i in usable_ac_p]
                        for sp_i in single_deg_ac_p:
                            m_sp = valid_cands[sp_i].measurement
                            protected_keys.add((int(m_sp.idx), str(m_sp.name)))
                        if not usable_ac_p:
                            norm_vec_ac = np.zeros(n_base, dtype=np.float64)
                            for it_c in valid_cands:
                                rp_c = int(it_c.row_pos)
                                if 0 <= rp_c < n_base:
                                    norm_vec_ac[rp_c] = float(it_c.normalized_residual)
                            re_ac = select_dominant_critical_outliers_for_reanchor(
                                cur_H_csr,
                                sd_rows_ac,
                                us_rows_ac,
                                norm_vec_ac,
                                masked_weights,
                                threshold,
                                row_thresholds=cur_row_thr,
                                protected_mask=base_is_pseudo,
                                residual=result.residual,
                            )
                            if re_ac:
                                prev_ac_obj = float(result.objective) if np.isfinite(result.objective) else np.inf
                                prev_ac_w = [(rc_i, float(masked_weights[rc_i]), float(effective_base_weights[rc_i])) for rc_i, _ in re_ac]
                                for rc_i, nw_i in re_ac:
                                    masked_weights[rc_i] = nw_i
                                    effective_base_weights[rc_i] = nw_i
                                re_x0, _ = _warm_start_x0(result, x0)
                                _ac_re_snap = snapshot_electric_bdr_runtime(self)
                                try:
                                    re_res_ac = self.estimate(
                                        base_plan_tables,
                                        x0=re_x0,
                                        verbose=verbose,
                                        _defer_observability=True,
                                        _weight_override=masked_weights,
                                        _value_override=masked_values,
                                        _shared_aat_solver=shared_aat_solver,
                                        _shared_aat_plan=shared_aat_plan,
                                        _skip_terminal_alm=True,
                                        _max_iter_cap=min(int(self.max_iter), 24),
                                    )
                                except BaseException:
                                    for rc_i, ow_m, ow_e in prev_ac_w:
                                        masked_weights[rc_i] = ow_m
                                        effective_base_weights[rc_i] = ow_e
                                    restore_electric_bdr_runtime(self, _ac_re_snap, invalidate_factors=True)
                                    shared_aat_solver = ensure_usable_aat_solver(
                                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                    )
                                    raise
                                if np.isfinite(re_res_ac.objective) and (
                                    not np.isfinite(prev_ac_obj) or re_res_ac.objective < 0.80 * prev_ac_obj
                                ):
                                    result = re_res_ac
                                    weight_boosted = True
                                    need_slice_finalize = True
                                    cur_factor = _extract_ac_factor(result)
                                    cur_leverage = None
                                    _reset_anchor(result, cur_factor, None)
                                    anchor_u_cache.clear()
                                    bad_items = []
                                    normalized = None
                                    full_normalized_valid = False
                                    continue
                                for rc_i, ow_m, ow_e in prev_ac_w:
                                    masked_weights[rc_i] = ow_m
                                    effective_base_weights[rc_i] = ow_e
                                restore_electric_bdr_runtime(
                                    self,
                                    _ac_re_snap,
                                    invalidate_factors=bool(getattr(re_res_ac, "_inplace_factor_modified", True)),
                                )
                                # 失败试算已原地修改 shared_aat_solver 因子，必须清空 cur_factor 与锚点并确保句柄可用
                                cur_factor = None
                                full_normalized_valid = False
                                _reset_anchor(result, None, None)
                                anchor_u_cache.clear()
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                    valid_cands = [valid_cands[up_i] for up_i in usable_ac_p]
                if len(valid_cands) >= 2:
                    cands_norms = [float(it.normalized_residual) for it in valid_cands]
                    batch_min_norm = float(threshold)
                    # 仅在求解已收敛态才允许在大规模网络中降至 min_hops=2 快速批剔；非收敛态严格守住 min_hops=3 防止残差涂抹引发连锁误删
                    use_fast_hops = bool(result.converged) and _meas_cap_base >= 300 and (
                        auto_burst_mode
                        or (_raw_max_remove is None and self.params.max_remove is None)
                        or (remaining_quota >= 6 and eff_round_cap >= 4)
                    )
                    # 常规 WLS 批删严格守住 min_hops >= 2 防紧邻残差涂抹；
                    # 唯对已通过有界截断损失证伪的强红降 GNC 去涂抹稳健移交态（_gnc_dom_handoff=True），
                    # 红降权重已消除粗差涂抹，允许 min_hops=1（依然严格阻断共享同一状态列并受列覆盖/拟阵满秩/二分回退三重护栏保护），
                    # 一次性联合清除全部已证伪高权霸主，杜绝漏网霸主在紧随其后的原权 WLS 中复辟反噬。
                    batch_hops = (
                        1
                        if _is_gnc_handoff_ac
                        else (
                            2
                            if (use_fast_hops and len(valid_cands) >= 6 and cands_norms[0] >= max(4.5, 1.2 * float(threshold)))
                            else 3
                        )
                    )
                    batch_max = min(eff_round_cap, remaining_quota)
                    if dynamic_batch_cap is not None:
                        batch_max = min(batch_max, dynamic_batch_cap)
                    batch_local = (
                        select_independent_bad_data_batch(
                            result.H,
                            [int(it.row_pos) for it in valid_cands],
                            cands_norms,
                            threshold,
                            min_batch_norm=batch_min_norm,
                            max_batch=batch_max,
                            min_hops=batch_hops,
                            allow_quantile_gate=bool(result.converged),
                            row_thresholds=cur_row_thr,
                            group_ids=base_elec_groups,
                        )
                        if batch_max >= 2
                        else []
                    )
                    # 删前 O(nnz) 列覆盖与横截拟阵结构满秩防奇异筛选
                    if len(batch_local) >= 2 and cur_H_csr is not None and cur_col_degrees is not None:
                        safe_pos, _ = filter_batch_preserving_column_coverage(
                            cur_H_csr,
                            [int(valid_cands[i].row_pos) for i in batch_local],
                            cur_col_degrees,
                        )
                        batch_local = [batch_local[p] for p in safe_pos]
                    if len(batch_local) >= 2 and cur_H_csr is not None:
                        rank_safe_p, perm_crit_p = filter_batch_preserving_structural_rank(
                            cur_H_csr,
                            active_mask,
                            masked_weights,
                            [int(valid_cands[i].row_pos) for i in batch_local],
                            baseline_col_deg=cur_col_degrees,
                        )
                        for pc_i in perm_crit_p:
                            m_pc = valid_cands[batch_local[pc_i]].measurement
                            protected_keys.add((int(m_pc.idx), str(m_pc.name)))
                        batch_local = [batch_local[ps_i] for ps_i in rank_safe_p]
                    if len(batch_local) >= 2 and (int(np.count_nonzero(active_mask)) - len(batch_local)) >= self.n_state:
                        orig_batch_items = [valid_cands[i] for i in batch_local]
                        trial_batch_items = orig_batch_items
                        # 批删试探失败时自动执行前/后半批二分故障隔离，避免单点临界对拖累整批退化为单删
                        for half_attempt in range(3):
                            batch_items = trial_batch_items
                            batch_rows = [int(it.row_pos) for it in batch_items]
                            prev_H = result.H
                            prev_weights = masked_weights.copy()
                            prev_x = result.x
                            for rp in batch_rows:
                                masked_weights[rp] = 0.0
                                active_mask[rp] = False
                            trial_x0, trial_sanitized = _warm_start_x0(
                                result, x0, removed_rows=batch_rows, H_csr=cur_H_csr
                            )
                            if result.converged and not trial_sanitized:
                                wb_rows, wb_prev_w, wb_prev_H, wb_defer, wb_used_anc = _prepare_woodbury_args(
                                    batch_rows, prev_x, prev_H, prev_weights
                                )
                            else:
                                wb_rows, wb_prev_w, wb_prev_H, wb_defer, wb_used_anc = None, None, None, False, False
                            # 剩余配额与待删显性强坏数据仍充足时，批删中间轮次安全复用粗收敛早停，避免无谓精磨
                            batch_coarse_thr = (
                                coarse_thr
                                if (
                                    coarse_thr is not None
                                    and half_attempt == 0
                                    and (remaining_quota - len(batch_rows)) >= 2
                                    and (len(valid_cands) - len(batch_rows)) >= 10
                                )
                                else None
                            )
                            rem_ac_cands = len(valid_cands) - len(batch_rows)
                            if rm_profile.bdr_skip_mid_alm and rem_ac_cands >= 4:
                                mid_ac_iter_cap = rm_profile.resolve_iter_cap(
                                    rm_profile.bdr_mid_burst_iter_cap if round_idx <= 16 else rm_profile.bdr_mid_batch_iter_cap,
                                    int(self.max_iter),
                                )
                            elif (
                                round_idx <= 20
                                and rem_ac_cands >= 8
                                and cands_norms[0] >= max(6.0, 1.5 * float(threshold))
                            ):
                                mid_ac_iter_cap = rm_profile.resolve_iter_cap(rm_profile.bdr_mid_batch_iter_cap, int(self.max_iter))
                            else:
                                mid_ac_iter_cap = rm_profile.resolve_iter_cap(rm_profile.bdr_init_iter_cap, int(self.max_iter)) if rm_profile.bdr_skip_mid_alm else None
                            _used_batch_probe = False
                            if consec_iter_capped_batch >= 3 and unconv_exact_probe_used == 0 and half_attempt == 0:
                                # 连续 3 轮未收敛截断后仅在首次试探执行 1 次中程精算探针（上限 64 步），
                                # 严禁在二分回退 (half_attempt >= 1) 或已证失败的后续轮次反复 200 步全预算空转
                                mid_ac_iter_cap = min(int(self.max_iter), 64) if int(self.max_iter) > 64 else None
                                batch_coarse_thr = None
                                unconv_exact_probe_used += 1
                                _used_batch_probe = True
                            _batch_rt_snap = snapshot_electric_bdr_runtime(self)
                            try:
                                trial_result = self.estimate(
                                    base_plan_tables,
                                    x0=trial_x0,
                                    verbose=verbose,
                                    _defer_observability=True,
                                    _weight_override=masked_weights,
                                    _value_override=masked_values,
                                    _shared_aat_solver=shared_aat_solver,
                                    _shared_aat_plan=shared_aat_plan,
                                    _woodbury_removed_rows=wb_rows,
                                    _woodbury_prev_weights=wb_prev_w,
                                    _woodbury_prev_H=wb_prev_H,
                                    _coarse_bad_data_threshold=batch_coarse_thr,
                                    _defer_factor_refresh=wb_defer and len(batch_rows) < 8,
                                    _woodbury_u_cache=anchor_u_cache,
                                    _hint_lm_damping=0.0 if trial_sanitized else float(getattr(result, "_final_lm_damping", 0.0)),
                                    _skip_terminal_alm=True,
                                    _max_iter_cap=mid_ac_iter_cap,
                                    _allow_bdr_coarse_stop=(False if _used_batch_probe else None),
                                )
                            except BaseException:
                                for rp in batch_rows:
                                    masked_weights[rp] = effective_base_weights[rp]
                                    active_mask[rp] = True
                                restore_electric_bdr_runtime(self, _batch_rt_snap, invalidate_factors=True)
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                                raise
                            trial_obs = getattr(trial_result, "observability", None)
                            trial_coarse_stopped = bool(getattr(trial_result, "_coarse_stopped", False))
                            trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                            cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                            # 同保留子集基准目标（扣除被删行在旧解处的加权残差贡献，消除仅靠删项引发的虚假目标下降）
                            if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                                _b_arr = np.asarray(batch_rows, dtype=np.intp)
                                _rm_contrib = 0.5 * float(np.dot(prev_weights[_b_arr], np.asarray(result.residual[_b_arr], dtype=np.float64) ** 2))
                                prev_kept_obj = max(0.0, prev_obj - _rm_contrib) if np.isfinite(_rm_contrib) else prev_obj
                            else:
                                prev_kept_obj = prev_obj
                            _mdx_trial_ac = float(getattr(trial_result, "max_correction", float("inf")))
                            trial_capped_ok = (
                                trial_iter_capped
                                and np.isfinite(cur_obj)
                                and (
                                    (cur_obj <= prev_kept_obj * 1.02 + 1e-6 and _mdx_trial_ac <= 5e-2)
                                    or (cur_obj <= prev_kept_obj * 0.85 and _mdx_trial_ac <= 0.25)
                                )
                            )
                            # 未收敛态若整批包含异构高权微偏测点（w >= 5*med_w 且 rel < 5%），
                            # 严禁仅靠删去高权测点自身残差伪造 prev_obj 下降，必须对同保留子集 prev_kept_obj 有真实改善 (<0.95)
                            _batch_has_hw_micro = False
                            if (not result.converged) and batch_items:
                                _rw_chk_b = prev_weights[(prev_weights > 0.5) & (prev_weights <= 1.0e5) & np.isfinite(prev_weights)]
                                if _rw_chk_b.size >= 8:
                                    _med_w_b = float(np.median(_rw_chk_b))
                                    if _med_w_b > 0.0:
                                        for _bit in batch_items:
                                            _brp = int(getattr(_bit, "row_pos", -1))
                                            _bw = float(prev_weights[_brp]) if 0 <= _brp < prev_weights.size else 0.0
                                            _br = abs(float(getattr(_bit, "residual", 0.0)))
                                            _bref = max(abs(float(getattr(_bit, "measured_value", 0.0))), abs(float(getattr(_bit, "estimated_value", 0.0))), 1.0)
                                            if _bw >= 5.0 * _med_w_b and (_br / _bref) < 0.05:
                                                _batch_has_hw_micro = True
                                                break
                            _unconv_batch_impr = (
                                (np.isfinite(cur_obj) and np.isfinite(prev_kept_obj) and cur_obj < 0.95 * prev_kept_obj)
                                if _batch_has_hw_micro
                                else _unconv_obj_improved(prev_obj, cur_obj)
                            )
                            trial_conv_rejected = (
                                (not trial_result.converged and not trial_coarse_stopped and not trial_capped_ok)
                                if result.converged
                                else (
                                    (not trial_result.converged and not trial_coarse_stopped and not trial_capped_ok)
                                    and (not _unconv_batch_impr)
                                )
                            )
                            batch_sing = _removal_causes_singularity(trial_result, result)
                            if batch_sing or trial_conv_rejected:
                                if _used_batch_probe and not trial_result.converged:
                                    unconv_exact_probe_failed = True
                                # 整批试探触发奇异/不可观测或发散，事务回滚运行时缓存与权重
                                for rp in batch_rows:
                                    masked_weights[rp] = prev_weights[rp]
                                    active_mask[rp] = True
                                _inv_b = bool(getattr(trial_result, "_inplace_factor_modified", True))
                                restore_electric_bdr_runtime(self, _batch_rt_snap, invalidate_factors=_inv_b)
                                if _inv_b:
                                    cur_factor = None
                                    full_normalized_valid = False
                                    _reset_anchor(result, None, None)
                                    anchor_u_cache.clear()
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                                batch_ok_streak = 0
                                (
                                    _cont_split,
                                    trial_batch_items,
                                    dynamic_batch_cap,
                                    batch_fail_streak,
                                    batch_cooldown,
                                ) = resolve_electric_batch_rejection_split(
                                    orig_batch_items,
                                    batch_items,
                                    half_attempt=half_attempt,
                                    dynamic_batch_cap=dynamic_batch_cap,
                                    batch_fail_streak=batch_fail_streak,
                                    result_converged=bool(result.converged),
                                    is_singular=bool(batch_sing),
                                    prev_obj=prev_obj,
                                    cur_obj=cur_obj,
                                )
                                if _cont_split:
                                    continue
                                break
                            batch_fail_streak = 0
                            batch_ok_streak += 1
                            if dynamic_batch_cap is not None and batch_ok_streak >= 2:
                                next_cap = dynamic_batch_cap * 2
                                dynamic_batch_cap = None if next_cap >= max_remove_per_round else next_cap
                                batch_ok_streak = 0
                            if trial_result.converged:
                                unconverged_stall_rounds = 0
                                unconverged_total_rounds = 0
                                iter_capped_stall_rounds = 0
                                consec_iter_capped_batch = 0
                                unconv_exact_probe_used = 0
                                unconv_exact_probe_failed = False
                                if _can_warm_start_from(trial_result):
                                    x0 = trial_result.x.copy()
                            elif trial_coarse_stopped or trial_iter_capped:
                                # 无论粗早停还是步数截断均属于未收敛中间态，统一累计 consec_iter_capped_batch，
                                # 杜绝 3 轮 cap -> 1 轮 crs 清零计数器的永动盲删死循环
                                consec_iter_capped_batch += 1
                                if not result.converged:
                                    unconverged_total_rounds += 1
                                if trial_coarse_stopped:
                                    unconverged_stall_rounds = 0
                                    iter_capped_stall_rounds = 0
                                else:
                                    if np.isfinite(cur_obj) and np.isfinite(prev_kept_obj) and cur_obj < 0.985 * prev_kept_obj:
                                        unconverged_stall_rounds = 0
                                        iter_capped_stall_rounds = 0
                                    else:
                                        iter_capped_stall_rounds += 1
                                if _can_warm_start_from(trial_result):
                                    x0 = trial_result.x.copy()
                            else:
                                consec_iter_capped_batch += 1
                                unconverged_total_rounds += 1
                                unconverged_stall_rounds = (
                                    0
                                    if (
                                        np.isfinite(cur_obj)
                                        and (cur_obj < 0.95 * prev_obj or (prev_obj - cur_obj) >= min_unconv_obj_drop)
                                    )
                                    else (unconverged_stall_rounds + 1)
                                )
                            if round_idx >= 16:
                                lead_it_a = batch_items[0]
                                rp_a0 = int(getattr(lead_it_a, "row_pos", -1))
                                rt_a0 = (
                                    float(cur_row_thr[rp_a0])
                                    if (cur_row_thr is not None and 0 <= rp_a0 < cur_row_thr.size)
                                    else float(threshold)
                                )
                                cur_peak_q_a = float(lead_it_a.normalized_residual) / max(rt_a0, float(threshold), 1.0e-12)
                                obj_abs_drop_a = (
                                    (prev_obj - cur_obj)
                                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                                    else 0.0
                                )
                                obj_rel_drop_a = (
                                    obj_abs_drop_a / max(abs(prev_obj), 1.0)
                                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                                    else 0.0
                                )
                                expected_chi2_drop_a = max(10.0, 0.5 * len(batch_rows) * (float(threshold) ** 2))
                                if (
                                    len(batch_rows) <= 5
                                    and obj_rel_drop_a < 0.005
                                    and obj_abs_drop_a < expected_chi2_drop_a
                                    and cur_peak_q_a >= 0.98 * best_tail_peak_q
                                ):
                                    micro_stall_streak += 1
                                else:
                                    if cur_peak_q_a < best_tail_peak_q:
                                        best_tail_peak_q = cur_peak_q_a
                                    if len(batch_rows) > 5 or obj_rel_drop_a >= 0.01 or obj_abs_drop_a >= expected_chi2_drop_a:
                                        micro_stall_streak = 0
                            for _it_f in batch_items:
                                _rp_f = int(getattr(_it_f, "row_pos", -1))
                                _it_f._effective_threshold = (
                                    float(cur_row_thr[_rp_f])
                                    if (cur_row_thr is not None and 0 <= _rp_f < cur_row_thr.size and np.isfinite(cur_row_thr[_rp_f]) and float(cur_row_thr[_rp_f]) > 0.0)
                                    else float(threshold)
                                )
                            removed.extend(batch_items)
                            need_slice_finalize = True
                            result = trial_result
                            early_done = _apply_screen_outcome(
                                batch_rows,
                                prev_x,
                                prev_H,
                                prev_weights,
                                trial_coarse_stopped or trial_iter_capped,
                                wb_used_anc,
                                wb_rows,
                            )
                            if early_done is not None:
                                early_clean_done = True
                                break
                            accepted_removal = True
                            break
            if early_clean_done:
                break
            if accepted_removal:
                continue
            single_rejects = 0
            for worst in candidates:
                remove_pos = int(getattr(worst, "row_pos", -1))
                if remove_pos < 0 or remove_pos >= n_base or not active_mask[remove_pos]:
                    warnings.warn(
                        "AC SE bad-data removal requires BadDataItem.row_pos; object-index fallback is disabled.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
                    cached_bad_early_ac = (
                        remap_bad_items_for_sliced_result(bad_items, active_mask, n_base)
                        if full_normalized_valid
                        else []
                    )
                    self._last_bad_data_cache = (
                        (
                            obj_id_key(final_res),
                            float(base_threshold),
                            cached_bad_early_ac,
                            final_norm,
                            make_weakref_or_none(final_res),
                        )
                        if (full_normalized_valid and final_norm is not None)
                        else None
                    )
                    populate_bad_data_device_names(bad_items, self.measurement_device_names)
                    populate_bad_data_device_names(removed, self.measurement_device_names)
                    return final_res, removed
                if int(np.count_nonzero(active_mask)) - 1 < self.n_state or _is_critical_leverage_row(remove_pos):
                    protected_keys.add((int(worst.measurement.idx), str(worst.measurement.name)))
                    continue
                if cur_H_csr is not None and cur_col_degrees is not None:
                    safe_single, _ = filter_batch_preserving_column_coverage(cur_H_csr, [remove_pos], cur_col_degrees)
                    if not safe_single:
                        protected_keys.add((int(worst.measurement.idx), str(worst.measurement.name)))
                        continue
                prev_H = result.H
                prev_weights = masked_weights.copy()
                prev_x = result.x
                masked_weights[remove_pos] = 0.0
                active_mask[remove_pos] = False
                trial_x0, trial_sanitized = _warm_start_x0(
                    result, x0, removed_rows=(remove_pos,), H_csr=cur_H_csr
                )
                if result.converged and not trial_sanitized:
                    wb_rows, wb_prev_w, wb_prev_H, wb_defer, wb_used_anc = _prepare_woodbury_args(
                        [remove_pos], prev_x, prev_H, prev_weights
                    )
                else:
                    wb_rows, wb_prev_w, wb_prev_H, wb_defer, wb_used_anc = None, None, None, False, False
                use_single_exact_probe = (
                    consec_iter_capped_batch >= 3
                    and unconv_exact_probe_used == 0
                    and single_rejects == 0
                )
                if use_single_exact_probe:
                    unconv_exact_probe_used += 1
                single_ac_iter_cap = (
                    (min(int(self.max_iter), 64) if int(self.max_iter) > 64 else None)
                    if use_single_exact_probe
                    else rm_profile.resolve_iter_cap(
                        rm_profile.bdr_mid_single_iter_cap,
                        int(self.max_iter),
                    )
                )
                _single_rt_snap = snapshot_electric_bdr_runtime(self)
                try:
                    trial_result = self.estimate(
                        base_plan_tables,
                        x0=trial_x0,
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=masked_weights,
                        _value_override=masked_values,
                        _shared_aat_solver=shared_aat_solver,
                        _shared_aat_plan=shared_aat_plan,
                        _woodbury_removed_rows=wb_rows,
                        _woodbury_prev_weights=wb_prev_w,
                        _woodbury_prev_H=wb_prev_H,
                        _defer_factor_refresh=wb_defer,
                        _woodbury_u_cache=anchor_u_cache,
                        _hint_lm_damping=0.0 if trial_sanitized else float(getattr(result, "_final_lm_damping", 0.0)),
                        _skip_terminal_alm=True,
                        _max_iter_cap=single_ac_iter_cap,
                        _allow_bdr_coarse_stop=(False if use_single_exact_probe else None),
                    )
                except BaseException:
                    masked_weights[remove_pos] = effective_base_weights[remove_pos]
                    active_mask[remove_pos] = True
                    restore_electric_bdr_runtime(self, _single_rt_snap, invalidate_factors=True)
                    shared_aat_solver = ensure_usable_aat_solver(
                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                    )
                    raise
                trial_coarse_stopped = bool(getattr(trial_result, "_coarse_stopped", False))
                trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                    _rm_s_ac = 0.5 * float(prev_weights[remove_pos]) * (float(result.residual[remove_pos]) ** 2)
                    prev_kept_s_ac = max(0.0, prev_obj - _rm_s_ac) if np.isfinite(_rm_s_ac) else prev_obj
                else:
                    prev_kept_s_ac = prev_obj
                single_capped_ok = (
                    trial_iter_capped
                    and np.isfinite(cur_obj)
                    and (cur_obj <= prev_kept_s_ac * 1.01 + 1e-6)
                    and float(getattr(trial_result, "max_correction", float("inf"))) <= 5e-2
                )
                _sa_dof_pre = max(int(np.count_nonzero(active_mask)) - int(self.n_state), 1)
                _clean_under_destab = bool(
                    result.converged
                    and (not trial_result.converged)
                    and np.isfinite(prev_obj)
                    and (prev_obj / float(_sa_dof_pre)) < 0.02
                    and float(worst.normalized_residual) < float(threshold)
                )
                single_conv_rejected = (
                    (
                        (not trial_result.converged and not trial_coarse_stopped and not single_capped_ok)
                        or _clean_under_destab
                    )
                    if result.converged
                    else (
                        (not trial_result.converged and not trial_coarse_stopped and not single_capped_ok)
                        and (not _unconv_obj_improved(prev_obj, cur_obj))
                    )
                )
                if _removal_causes_singularity(trial_result, result) or single_conv_rejected:
                    if use_single_exact_probe and not trial_result.converged:
                        unconv_exact_probe_failed = True
                    # 事务回滚临界量测、运行时缓存与权重，严防残留失败 trial 因子
                    masked_weights[remove_pos] = prev_weights[remove_pos]
                    active_mask[remove_pos] = True
                    protected_keys.add((int(worst.measurement.idx), str(worst.measurement.name)))
                    _inv_s = bool(getattr(trial_result, "_inplace_factor_modified", True))
                    restore_electric_bdr_runtime(self, _single_rt_snap, invalidate_factors=_inv_s)
                    if _inv_s:
                        cur_factor = None
                        full_normalized_valid = False
                        _reset_anchor(result, None, None)
                        anchor_u_cache.clear()
                    shared_aat_solver = ensure_usable_aat_solver(
                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                    )
                    single_rejects += 1
                    if single_rejects >= electric_single_reject_limit(
                        result_converged=bool(result.converged),
                        batch_fail_streak=batch_fail_streak,
                    ):
                        break
                    continue
                if trial_result.converged:
                    unconverged_stall_rounds = 0
                    unconverged_total_rounds = 0
                    iter_capped_stall_rounds = 0
                    consec_iter_capped_batch = 0
                    unconv_exact_probe_used = 0
                    unconv_exact_probe_failed = False
                    if _can_warm_start_from(trial_result):
                        x0 = trial_result.x.copy()
                elif trial_coarse_stopped or trial_iter_capped:
                    consec_iter_capped_batch += 1
                    unconverged_stall_rounds = 0
                    if not result.converged:
                        unconverged_total_rounds += 1
                    if trial_coarse_stopped:
                        iter_capped_stall_rounds = 0
                    else:
                        if np.isfinite(cur_obj) and np.isfinite(prev_kept_s_ac) and cur_obj < 0.985 * prev_kept_s_ac:
                            iter_capped_stall_rounds = 0
                        else:
                            iter_capped_stall_rounds += 1
                    if trial_iter_capped and _can_warm_start_from(trial_result):
                        x0 = trial_result.x.copy()
                else:
                    consec_iter_capped_batch += 1
                    unconverged_total_rounds += 1
                    unconverged_stall_rounds = (
                        0
                        if (
                            np.isfinite(cur_obj)
                            and (cur_obj < 0.95 * prev_obj or (prev_obj - cur_obj) >= min_unconv_obj_drop)
                        )
                        else (unconverged_stall_rounds + 1)
                    )
                if round_idx >= 16:
                    rt_sa0 = (
                        float(cur_row_thr[remove_pos])
                        if (cur_row_thr is not None and 0 <= remove_pos < cur_row_thr.size)
                        else float(threshold)
                    )
                    cur_sa_q = float(worst.normalized_residual) / max(rt_sa0, float(threshold), 1.0e-12)
                    sa_abs_drop = (
                        (prev_obj - cur_obj)
                        if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                        else 0.0
                    )
                    sa_rel_drop = (
                        sa_abs_drop / max(abs(prev_obj), 1.0)
                        if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                        else 0.0
                    )
                    sa_tiny_chi2 = (
                        sa_rel_drop < 0.015
                        and sa_abs_drop < max(0.8, 0.10 * (float(threshold) ** 2))
                        and float(worst.normalized_residual) < 0.5 * float(threshold)
                    )
                    if (sa_rel_drop < 0.005 and cur_sa_q >= 0.98 * best_tail_peak_q) or sa_tiny_chi2:
                        micro_stall_streak += 1
                    else:
                        best_tail_peak_q = min(best_tail_peak_q, cur_sa_q)
                        if sa_rel_drop >= 0.02 or sa_abs_drop >= max(4.5, 0.5 * (float(threshold) ** 2)):
                            micro_stall_streak = 0
                # 清洁态欠标定亚阈值尾部卡方止步（对齐 Woodbury 线性单点能量定理 Delta_J = 0.5 * r_N^2）：
                # 1) 常规净态 (J/dof < 0.05)：亚标称单删仅削减极微卡方 (<1.28 且 <5%) 连续 2 轮止步；
                # 2) 极净大网拟合态 (J/dof < 0.02)：仅靠欠标定下穿放行 (|r_N| < threshold) 且单删相对总目标降幅 < 5%、
                #    绝对降幅未超名义单点能量 0.55*tau^2（无非线性连锁粗差释放），连续 3 轮即收手阻断 20+ 条涂抹连坐误杀。
                _sa_dof_now = max(int(np.count_nonzero(active_mask)) - int(self.n_state), 1)
                _sa_drop_now = (
                    (prev_obj - cur_obj)
                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                    else float("inf")
                )
                _sa_rel_now = _sa_drop_now / max(abs(prev_obj), 1.0) if np.isfinite(_sa_drop_now) else float("inf")
                _sa_jdof_now = (cur_obj / float(_sa_dof_now)) if np.isfinite(cur_obj) else float("inf")
                if (
                    trial_result.converged
                    and np.isfinite(cur_obj)
                    and np.isfinite(_sa_drop_now)
                    and _sa_drop_now >= 0.0
                    and float(worst.normalized_residual) < float(threshold)
                    and _sa_rel_now < 0.05
                    and (
                        (_sa_jdof_now < 0.05 and _sa_drop_now < max(1.0, 0.08 * (float(threshold) ** 2)))
                        or (_sa_jdof_now < 0.02 and _sa_drop_now <= 0.55 * (float(threshold) ** 2))
                    )
                ):
                    clean_under_tiny_streak += 1
                else:
                    clean_under_tiny_streak = 0
                worst._effective_threshold = (
                    float(cur_row_thr[remove_pos])
                    if (cur_row_thr is not None and 0 <= remove_pos < cur_row_thr.size and np.isfinite(cur_row_thr[remove_pos]) and float(cur_row_thr[remove_pos]) > 0.0)
                    else float(threshold)
                )
                removed.append(worst)
                need_slice_finalize = True
                result = trial_result
                early_done = _apply_screen_outcome(
                    [remove_pos],
                    prev_x,
                    prev_H,
                    prev_weights,
                    trial_coarse_stopped or trial_iter_capped,
                    wb_used_anc,
                    wb_rows,
                )
                if early_done is not None:
                    early_clean_done = True
                    break
                accepted_removal = True
                break
            if early_clean_done:
                break
            if not accepted_removal:
                if (
                    not result.converged
                    and (bool(getattr(result, "_coarse_stopped", False)) or bool(getattr(result, "_iter_capped", False)))
                    and unconv_bdr_recovery_used < 1
                ):
                    # 未收敛粗解下试删全部被拒：先镇定基准解，再在收敛态重检坏数据；
                    # 若当前卡方密度温和（<0.5）且仅因 iter_capped 截断尚未收敛，直接放开步数上限一次镇定，
                    # 杜绝只需 40~60 步即自然收敛的大网因短 cap=32 反复假未收敛陷入十余轮边界救援与纯误杀。
                    unconv_bdr_recovery_used += 1
                    last_ext_exact_checked_len = len(removed)
                    _rec_real_cnt = int(np.count_nonzero(_build_active_real_mask(masked_weights)))
                    _rec_chi2_dens = (
                        (2.0 * float(result.objective) / float(max(_rec_real_cnt, 1)))
                        if np.isfinite(float(result.objective))
                        else float("inf")
                    )
                    _rec_iter_cap = (
                        None
                        if (bool(getattr(result, "_iter_capped", False)) and _rec_chi2_dens < 0.5)
                        else rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter))
                    )
                    _ensure_exact_result(
                        iter_cap=_rec_iter_cap,
                        allow_handoff=True,
                        skip_alm=True,
                        allow_coarse_stop=False,
                    )
                    bad_items = []
                    full_normalized_valid = False
                    if result.converged:
                        unconverged_stall_rounds = 0
                        unconverged_total_rounds = 0
                        exact_curv_stall_hit = False
                        if _can_warm_start_from(result):
                            x0 = result.x.copy()
                    elif _rec_iter_cap is None and bool(getattr(result, "_curv_stall_exited", False)):
                        # 无截断精确纯 WLS 已证陷入曲率停滞（典型如强零注入弯曲流形 Maratos 效应），
                        # 标记后若后续试删全部失败即直接移交终段零注入权同伦割线，不再重复 50+ 秒边界空转
                        exact_curv_stall_hit = True
                    continue
                if exact_curv_stall_hit and (not result.converged):
                    break
                if (not started_with_full_norm) and (not full_normalized_valid):
                    bad_items = []
                    continue
                if rescue_rounds < 3 and _try_boundary_node_rescue():
                    rescue_rounds += 1
                    continue
                if _try_warm_continuation():
                    continue
                if _try_flat_start_fallback():
                    continue
                break

        # 若退出 BDR 时仍未收敛且活跃真实测点中残留大批未剔除极端粗差（常见于显式小 max_remove 遇坏数据风暴），
        # 跳过必败的全量 200 步纯 WLS，直入稳健割线凸化（优先平启动+零注入同伦）防止多轮串联雪崩
        _cap_hit_heavy_outliers = False
        if (
            not result.converged
            and result.residual is not None
            and int(result.residual.size) == n_base
            and (
                len(removed) >= burst_max_remove
                or _raw_max_remove is not None
                or self.params.max_remove is not None
            )
        ):
            _real_chk_f = _build_active_real_mask(masked_weights)
            if np.any(_real_chk_f):
                _u_chk_f = np.sqrt(masked_weights[_real_chk_f]) * np.abs(result.residual[_real_chk_f])
                _cap_hit_heavy_outliers = (
                    int(np.count_nonzero(_u_chk_f > max(float(base_threshold), 3.0))) >= max(30, int(max_remove))
                )
        if (
            not (bdr_defer_unconv_enabled() and defer_exact_failed)
            and not _cap_hit_heavy_outliers
            and not unconv_exact_probe_failed
            and not exact_curv_stall_hit
        ):
            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True, allow_coarse_stop=False)
        _ac_sec_tried_final = False
        if not result.converged:
            _ac_sec_tried_final = True
            if bdr_defer_unconv_enabled() and defer_unconv_recov >= 1:
                # 未收敛不删除模式下终轮热启动于最近稳健解附近：先仅执行末级割线，失败再回退完整阶梯
                _try_ac_secant_convexification(c_seq=(1.8,))
            if not result.converged:
                _prefer_zi_final = bool(
                    _cap_hit_heavy_outliers
                    or len(removed) >= burst_max_remove
                    or weight_boosted
                    or masked_values is not None
                )
                _try_ac_secant_convexification(prefer_flat_zi=_prefer_zi_final)
        if (
            bdr_final_restart_enabled()
            and result.converged
            and bool(getattr(result, "_robust_reweighted_converged", False))
            and not bool(getattr(result, "_flat_restarted_secant", False))
            and (removed or bool(getattr(result, "_secant_degraded_orig_wls", False)))
            and not _cap_hit_heavy_outliers
        ):
            # 终轮平启动重解（统一委托 se_bdr_engine）：对全部 BDR 闭包状态建立事务快照，
            # 无论割线重解是否成功、是否被接受或抛出异常，未采纳时严格原子回滚闭包状态与锚点，杜绝半提交污染。
            _rs_closure_snap_ac = (
                result,
                cur_factor,
                cur_leverage,
                normalized,
                full_normalized_valid,
                x0.copy() if isinstance(x0, np.ndarray) else x0,
                masked_weights.copy(),
                effective_base_weights.copy(),
                masked_values.copy() if isinstance(masked_values, np.ndarray) else masked_values,
                bool(weight_boosted),
                set(demoted_pseudo_rows),
                base_is_pseudo.copy(),
                anchor_state.snapshot(),
            )

            def _restore_ac_rs_closure() -> None:
                nonlocal result, cur_factor, cur_leverage, normalized, full_normalized_valid, x0, masked_values, weight_boosted
                (
                    result,
                    cur_factor,
                    cur_leverage,
                    normalized,
                    full_normalized_valid,
                    x0,
                    _mw_snap,
                    _ebw_snap,
                    masked_values,
                    weight_boosted,
                    _dpr_snap,
                    _bip_snap,
                    _anc_snap,
                ) = _rs_closure_snap_ac
                masked_weights[:] = _mw_snap
                effective_base_weights[:] = _ebw_snap
                demoted_pseudo_rows.clear()
                demoted_pseudo_rows.update(_dpr_snap)
                base_is_pseudo[:] = _bip_snap
                anchor_state.restore(_anc_snap)

            def _ac_final_restart_secant(seed_in: EstimateResult, prefer_zi: bool) -> Tuple[bool, EstimateResult]:
                nonlocal result
                result = seed_in
                ok_r = _try_ac_secant_convexification(prefer_flat_zi=prefer_zi)
                out_r = result
                return ok_r, out_r

            rs_adopted = False
            rs_res = result
            try:
                rs_adopted, rs_res = run_electric_bdr_final_restart(
                    result,
                    flat_seed_estimate_fn=lambda: self.estimate(
                        base_plan_tables,
                        x0=self.initial_state(flat=True),
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=masked_weights,
                        _value_override=masked_values,
                        _shared_aat_solver=None,
                        _shared_aat_plan=None,
                        _skip_terminal_alm=True,
                        _max_iter_cap=28,
                    ),
                    secant_retry_fn=_ac_final_restart_secant,
                    real_mask=_build_active_real_mask(masked_weights),
                    weights=masked_weights,
                    already_flat_origin=bool(self.flat_start),
                    prefer_flat_zi_on_seed_fail=True,
                    estimator=self,
                )
            finally:
                if not rs_adopted:
                    _restore_ac_rs_closure()
            if rs_adopted:
                result = rs_res
                if _can_warm_start_from(result):
                    x0 = result.x.copy()
                cur_factor = None
                cur_leverage = None
                normalized = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
        _ac_final_restart_moved = False
        if not result.converged and not _cap_hit_heavy_outliers and _try_warm_continuation():
            _ac_final_restart_moved = True
            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True, allow_coarse_stop=False)
        if not result.converged and not _cap_hit_heavy_outliers and _try_flat_start_fallback():
            _ac_final_restart_moved = True
            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True, allow_coarse_stop=False)
        if not result.converged and (not _ac_sec_tried_final or _ac_final_restart_moved):
            _try_ac_secant_convexification()
        if not result.converged and not _cap_hit_heavy_outliers:
            _ensure_exact_result(iter_cap=None, allow_handoff=False, skip_alm=True, allow_coarse_stop=False)
        if not result.converged:
            # AC 终轮未收敛 Huber IRLS (k=4.5) 温/平双启稳健兜底（统一调用 se_bdr_engine）
            eff_z_ac_hb = masked_values if masked_values is not None else np.asarray(base_table.value, dtype=np.float64)
            eff_w_ac_hb = masked_weights if need_slice_finalize else effective_base_weights
            dt_ac_hb = np.asarray(base_table.device_type_code, dtype=np.int16)
            mt_ac_hb = np.asarray(base_table.meas_type_code, dtype=np.int16)
            real_ac_hb = (
                active_mask
                & (~base_is_pseudo)
                & (eff_w_ac_hb > 1.0e-3)
                & (eff_w_ac_hb <= 1.0e5)
                & (dt_ac_hb != DEVICE_TYPE_ACPowerBalance)
                & (mt_ac_hb != MEAS_TYPE_P_LOSS_BALANCE)
            )
            warm_ac_hb = _warm_start_x0(result, x0)[0] if result.x is not None else None
            flat_ac_hb = self.initial_state(flat=True)
            hb_ac_ok, result = run_terminal_huber_fallback_stage(
                result,
                seeds=[warm_ac_hb, flat_ac_hb],
                evaluate_fn=lambda xv, out_z: self.evaluate(xv, base_plan_tables, out=out_z),
                residual_fn=lambda ze, out_r: self._measurement_residual(eff_z_ac_hb, ze, base_plan_tables, out=out_r),
                jacobian_fn=lambda xv: self.jacobian_sparse(xv, base_plan_tables),
                estimate_final_fn=lambda x_hb, w_hb: self.estimate(
                    base_plan_tables,
                    x0=x_hb,
                    verbose=verbose,
                    _defer_observability=need_slice_finalize,
                    _weight_override=w_hb,
                    _value_override=masked_values,
                    _shared_aat_solver=None,
                    _shared_aat_plan=None,
                    _hint_lm_damping=0.0,
                    _skip_terminal_alm=True,
                    _max_iter_cap=None,
                    _allow_curvature_stall_handoff=False,
                    _allow_bdr_coarse_stop=False,
                ),
                eff_weights=eff_w_ac_hb,
                protected_mask=base_is_pseudo,
                reweight_real_mask=real_ac_hb,
                v_cols=np.arange(self.n_angle, self.n_angle + self.n_voltage, dtype=np.intp),
                a_cols=np.arange(0, self.n_angle, dtype=np.intp),
                v_min=float(self._effective_voltage_min()),
                v_max=float(self.voltage_max),
                a_min_rad=float(self.angle_min_rad),
                a_max_rad=float(self.angle_max_rad),
                max_iter=int(self.max_iter),
                huber_k=4.5,
                objective_scale=0.5,
                shared_aat_solver=None,
                shared_aat_plan=None,
                estimator=self,
            )
            if hb_ac_ok:
                cur_factor = None if bool(getattr(result, "_factor_deferred", False)) else _extract_ac_factor(result)
                full_normalized_valid = False
        # 终解后验一致性重纳入检验（统一调用 se_bdr_engine，隔离 trial 求解器并拍快照防被拒试算污染共享句柄）
        z_meas_ac_ra = np.asarray(base_table.value, dtype=np.float64)
        _snap_ac_ra = lambda: snapshot_electric_bdr_runtime(self)
        _rollback_ac_ra = lambda snap: restore_electric_bdr_runtime(self, snap)
        ra_ac_ok, result, removed, masked_weights, masked_values = run_post_bdr_re_inclusion_stage(
            result,
            removed,
            masked_weights=masked_weights,
            masked_values=masked_values,
            active_mask=active_mask,
            effective_base_weights=effective_base_weights,
            z_meas_base=z_meas_ac_ra,
            base_threshold=float(threshold),
            eval_residual_fn=lambda xv: self._measurement_residual(
                z_meas_ac_ra, self.evaluate(xv, base_plan_tables), base_plan_tables
            ),
            estimate_trial_fn=lambda x_seed, w_t, v_t: self.estimate(
                base_plan_tables,
                x0=x_seed,
                verbose=verbose,
                _defer_observability=True,
                _weight_override=w_t,
                _value_override=v_t,
                _shared_aat_solver=None,
                _shared_aat_plan=shared_aat_plan,
                _skip_terminal_alm=True,
                _max_iter_cap=int(self.max_iter),
                _allow_bdr_coarse_stop=False,
            ),
            snapshot_fn=_snap_ac_ra,
            rollback_fn=_rollback_ac_ra,
            objective_scale=0.5,
            row_thresholds=cur_row_thr,
            eval_z_est_fn=lambda xv: self.evaluate(xv, base_plan_tables),
        )
        if ra_ac_ok:
            if bool(getattr(result, "_factor_deferred", False)):
                cur_factor = None
                self._last_estimate_cholmod_factor = None
                self._last_estimate_linear_factor = None
                self._last_factor_snapshot = None
                self._last_leverage_cache = None
                self._last_adaptive_bad_threshold = None
                self._last_unmasked_pseudo_rows = set()
                if shared_aat_solver is not None and hasattr(shared_aat_solver, "invalidate_cached_factor"):
                    shared_aat_solver.invalidate_cached_factor()
                anchor_state.clear()
            else:
                cur_factor = _extract_ac_factor(result)
            need_slice_finalize = True
            # 严禁以加权残差下界 sqrt(w)*|r| 冒充精确归一化残差（高杠杆测点放大 1/sqrt(1-h_ii)），统一交终轮精确认证
            full_normalized_valid = False
        if not full_normalized_valid and result.converged and not bool(getattr(self, "_skip_post_bdr_factor_refresh", False)):
            _refresh_exact_factor_for_current()
        final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
        cached_bad_items_ac = (
            remap_bad_items_for_sliced_result(bad_items, active_mask, n_base)
            if full_normalized_valid
            else []
        )
        self._last_bad_data_cache = (
            (
                obj_id_key(final_res),
                float(base_threshold),
                cached_bad_items_ac,
                final_norm,
                make_weakref_or_none(final_res),
            )
            if (full_normalized_valid and final_norm is not None)
            else None
        )
        populate_bad_data_device_names(cached_bad_items_ac, self.measurement_device_names)
        populate_bad_data_device_names(bad_items, self.measurement_device_names)
        populate_bad_data_device_names(removed, self.measurement_device_names)
        return final_res, removed

    def apply_state(self, x: np.ndarray) -> None:
        theta, voltage = self._unpack_state(x)
        ppc = self._ac_ppc_dict()
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        topology = ppc.get("_topology_arrays")
        first_rows = np.asarray(getattr(self, "_ac_first_node_row_by_solver_pos", ()), dtype=np.int32)
        for solver_pos, row in enumerate(first_rows):
            row_int = int(row)
            if 0 <= row_int < bus.shape[0]:
                bus[row_int, BUS_COLS["angle"]] = float(theta[int(solver_pos)])
                bus[row_int, BUS_COLS["voltage"]] = float(voltage[int(solver_pos)])
        if topology is not None:
            node_solver_pos = np.asarray(getattr(self, "_ac_node_solver_pos_by_ppc_row", ()), dtype=np.int32)
            rows = np.flatnonzero((node_solver_pos >= 0) & (node_solver_pos < voltage.size)).astype(np.int64, copy=False)
            if rows.size:
                solver = node_solver_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)
                bus[rows.astype(np.intp, copy=False), BUS_COLS["angle"]] = theta[solver]
                bus[rows.astype(np.intp, copy=False), BUS_COLS["voltage"]] = voltage[solver]
        gen_rows = np.asarray(getattr(self, "_ac_generator_power_rows", ()), dtype=np.int64)
        if gen_rows.size:
            gen = np.asarray(ppc["gen"], dtype=np.float64)
            g_idx = gen_rows.astype(np.intp, copy=False)
            g_p = x[self.base_gen_p : self.base_gen_q]
            g_q = x[self.base_gen_q : self.base_load_p]
            gen[g_idx, GEN_COLS["p"]] = g_p
            gen[g_idx, GEN_COLS["q"]] = g_q
            g_npos = np.asarray(getattr(self, "_ac_generator_power_node_pos", ()), dtype=np.intp)
            if g_npos.size == g_idx.size:
                g_vm = voltage[g_npos]
                gen[g_idx, GEN_COLS["current"]] = np.divide(
                    np.hypot(g_p, g_q), g_vm, out=np.zeros_like(g_p), where=np.abs(g_vm) > 1e-12
                )
        load_rows = np.asarray(getattr(self, "_ac_load_power_rows", ()), dtype=np.int64)
        if load_rows.size:
            load = np.asarray(ppc["load"], dtype=np.float64)
            l_idx = load_rows.astype(np.intp, copy=False)
            l_p = x[self.base_load_p : self.base_load_q]
            l_q = x[self.base_load_q : self.base_shunt_q]
            load[l_idx, LOAD_COLS["p"]] = l_p
            load[l_idx, LOAD_COLS["q"]] = l_q
            l_npos = np.asarray(getattr(self, "_ac_load_power_node_pos", ()), dtype=np.intp)
            if l_npos.size == l_idx.size:
                l_vm = voltage[l_npos]
                load[l_idx, LOAD_COLS["current"]] = np.divide(
                    np.hypot(l_p, l_q), l_vm, out=np.zeros_like(l_p), where=np.abs(l_vm) > 1e-12
                )
        shunt_rows = np.asarray(getattr(self, "_ac_shunt_device_rows", ()), dtype=np.int64)
        if shunt_rows.size:
            shunt = np.asarray(ppc["shunt"], dtype=np.float64)
            row_idx = shunt_rows.astype(np.intp, copy=False)
            live_shunt = shunt[row_idx]
            control_type = live_shunt[:, SHUNT_COLS["control_type"]].astype(np.int64, copy=False)
            shunt_node_pos = self._required_array_attr(
                "_ac_shunt_device_node_pos",
                dtype=np.int32,
                context="apply_state",
            )
            vm = voltage[shunt_node_pos]
            vm2 = vm * vm
            g_set = live_shunt[:, SHUNT_COLS["g_set"]]
            b_set = live_shunt[:, SHUNT_COLS["b_set"]]
            admittance_control = (control_type == SHUNT_B) | (control_type == SHUNT_Z)
            admittance_p_mask = admittance_control | (g_set != 0.0)
            admittance_p = np.zeros(shunt_rows.size, dtype=np.float64)
            admittance_q = np.zeros(shunt_rows.size, dtype=np.float64)
            admittance_p[admittance_p_mask] = vm2[admittance_p_mask] * g_set[admittance_p_mask]
            admittance_q[admittance_control] = -vm2[admittance_control] * b_set[admittance_control]

            result_p = np.where(admittance_control, admittance_p, -admittance_p)
            result_q = np.where(admittance_control, admittance_q, -admittance_q)
            q_mask = control_type == SHUNT_Q
            result_q[q_mask] += live_shunt[q_mask, SHUNT_COLS["q_set"]]
            v_mask = control_type == SHUNT_V
            if np.any(v_mask):
                result_q[v_mask] += x[self.base_shunt_q : self.base_acac_p_from]
            result_current = np.divide(
                np.hypot(result_p, result_q),
                vm,
                out=np.zeros_like(result_p),
                where=np.abs(vm) > 1e-12,
            )
            shunt[row_idx, SHUNT_COLS["p"]] = result_p
            shunt[row_idx, SHUNT_COLS["q"]] = result_q
            shunt[row_idx, SHUNT_COLS["current"]] = result_current
        acac_rows = np.asarray(getattr(self, "_ac_acac_power_rows", ()), dtype=np.int64)
        if acac_rows.size and self.n_acac_power:
            acac = ppc.get("acac")
            if isinstance(acac, np.ndarray) and acac.size:
                acac_idx = acac_rows.astype(np.intp, copy=False)
                ac_ip = x[self.base_acac_p_from : self.base_acac_q_from]
                ac_iq = x[self.base_acac_q_from : self.base_acac_p_to]
                ac_jp = x[self.base_acac_p_to : self.base_acac_q_to]
                ac_jq = x[self.base_acac_q_to : self.n_state]
                acac[acac_idx, ACAC_COLS["i_p"]] = ac_ip
                acac[acac_idx, ACAC_COLS["i_q"]] = ac_iq
                acac[acac_idx, ACAC_COLS["j_p"]] = ac_jp
                acac[acac_idx, ACAC_COLS["j_q"]] = ac_jq
                ac_ipos = np.asarray(getattr(self, "_ac_acac_power_i_pos", ()), dtype=np.intp)
                ac_jpos = np.asarray(getattr(self, "_ac_acac_power_j_pos", ()), dtype=np.intp)
                if ac_ipos.size == acac_idx.size and "i_i" in ACAC_COLS:
                    vi_ac = voltage[ac_ipos]
                    acac[acac_idx, ACAC_COLS["i_i"]] = np.divide(
                        np.hypot(ac_ip, ac_iq), vi_ac, out=np.zeros_like(ac_ip), where=np.abs(vi_ac) > 1e-12
                    )
                if ac_jpos.size == acac_idx.size and "j_i" in ACAC_COLS:
                    vj_ac = voltage[ac_jpos]
                    acac[acac_idx, ACAC_COLS["j_i"]] = np.divide(
                        np.hypot(ac_jp, ac_jq), vj_ac, out=np.zeros_like(ac_jp), where=np.abs(vj_ac) > 1e-12
                    )

        voltage_complex = voltage * np.exp(1j * theta)
        if int(getattr(self, "n_switch_current", 0)) > 0:
            switch_current = self._switch_current_from_state(x)
            zero_i_all = np.asarray(getattr(self, "_ac_zero_current_i", ()), dtype=np.intp)
            zb_pos = np.asarray(getattr(self, "_ac_zero_branch_current_pos_by_ppc_row", ()), dtype=np.int64)
            zb_arr = ppc.get("zero_branch")
            if isinstance(zb_arr, np.ndarray) and zb_arr.size and zb_pos.size == zb_arr.shape[0]:
                zb_rows = np.flatnonzero((zb_pos >= 0) & (zb_pos < switch_current.size))
                if zb_rows.size:
                    c_pos = zb_pos[zb_rows].astype(np.intp, copy=False)
                    cur_zb = switch_current[c_pos]
                    s_zb = voltage_complex[zero_i_all[c_pos]] * np.conj(cur_zb)
                    zb_arr[zb_rows, ZERO_BRANCH_COLS["p"]] = s_zb.real
                    zb_arr[zb_rows, ZERO_BRANCH_COLS["q"]] = s_zb.imag
                    zb_arr[zb_rows, ZERO_BRANCH_COLS["current"]] = np.abs(cur_zb)
            bk_pos = np.asarray(getattr(self, "_ac_break_current_pos_by_ppc_row", ()), dtype=np.int64)
            bk_arr = ppc.get("break")
            if isinstance(bk_arr, np.ndarray) and bk_arr.size and bk_pos.size == bk_arr.shape[0]:
                bk_rows = np.flatnonzero((bk_pos >= 0) & (bk_pos < switch_current.size))
                if bk_rows.size:
                    c_pos = bk_pos[bk_rows].astype(np.intp, copy=False)
                    cur_bk = switch_current[c_pos]
                    s_bk = voltage_complex[zero_i_all[c_pos]] * np.conj(cur_bk)
                    bk_arr[bk_rows, BREAK_COLS["p"]] = s_bk.real
                    bk_arr[bk_rows, BREAK_COLS["q"]] = s_bk.imag
                    bk_arr[bk_rows, BREAK_COLS["current"]] = np.abs(cur_bk)

        br_rows = np.asarray(getattr(self, "_ac_branch_plan_rows", ()), dtype=np.intp)
        br_arr = ppc.get("branch")
        if isinstance(br_arr, np.ndarray) and br_arr.size and br_rows.size:
            vi = voltage_complex[self._ac_branch_plan_i]
            vj = voltage_complex[self._ac_branch_plan_j]
            i_from = self._ac_branch_plan_yff * vi + self._ac_branch_plan_yft * vj
            i_to = self._ac_branch_plan_ytf * vi + self._ac_branch_plan_ytt * vj
            br_cpos = np.asarray(getattr(self, "_ac_branch_plan_current_pos", ()), dtype=np.int64)
            if int(getattr(self, "n_switch_current", 0)) > 0 and br_cpos.size == br_rows.size:
                sz_mask = (br_cpos >= 0) & (br_cpos < switch_current.size)
                if np.any(sz_mask):
                    i_ser = switch_current[br_cpos[sz_mask].astype(np.intp, copy=False)]
                    i_from = i_from.copy()
                    i_to = i_to.copy()
                    i_from[sz_mask] = i_ser + self._ac_branch_plan_ysh_from[sz_mask] * vi[sz_mask]
                    i_to[sz_mask] = -i_ser + self._ac_branch_plan_ysh_to[sz_mask] * vj[sz_mask]
            s_from = vi * np.conj(i_from)
            s_to = vj * np.conj(i_to)
            br_arr[br_rows, BRANCH_COLS["i_p"]] = s_from.real
            br_arr[br_rows, BRANCH_COLS["i_q"]] = s_from.imag
            br_arr[br_rows, BRANCH_COLS["i_c"]] = np.abs(i_from)
            br_arr[br_rows, BRANCH_COLS["j_p"]] = s_to.real
            br_arr[br_rows, BRANCH_COLS["j_q"]] = s_to.imag
            br_arr[br_rows, BRANCH_COLS["j_c"]] = np.abs(i_to)

        tr_rows = np.asarray(getattr(self, "_ac_transformer_plan_rows", ()), dtype=np.intp)
        tr_arr = ppc.get("transformer")
        if isinstance(tr_arr, np.ndarray) and tr_arr.size and tr_rows.size:
            vi = voltage_complex[self._ac_transformer_plan_i]
            vj = voltage_complex[self._ac_transformer_plan_j]
            i_from = self._ac_transformer_plan_yff * vi + self._ac_transformer_plan_yft * vj
            i_to = self._ac_transformer_plan_ytf * vi + self._ac_transformer_plan_ytt * vj
            tr_cpos = np.asarray(getattr(self, "_ac_transformer_plan_current_pos", ()), dtype=np.int64)
            if int(getattr(self, "n_switch_current", 0)) > 0 and tr_cpos.size == tr_rows.size:
                sz_mask = (tr_cpos >= 0) & (tr_cpos < switch_current.size)
                if np.any(sz_mask):
                    i_ser = switch_current[tr_cpos[sz_mask].astype(np.intp, copy=False)]
                    i_from = i_from.copy()
                    i_to = i_to.copy()
                    i_from[sz_mask] = i_ser + self._ac_transformer_plan_ysh_from[sz_mask] * vi[sz_mask]
                    i_to[sz_mask] = -i_ser + self._ac_transformer_plan_ysh_to[sz_mask] * vj[sz_mask]
            s_from = vi * np.conj(i_from)
            s_to = vj * np.conj(i_to)
            tr_arr[tr_rows, TRANSFORMER_COLS["i_p"]] = s_from.real
            tr_arr[tr_rows, TRANSFORMER_COLS["i_q"]] = s_from.imag
            tr_arr[tr_rows, TRANSFORMER_COLS["i_c"]] = np.abs(i_from)
            tr_arr[tr_rows, TRANSFORMER_COLS["j_p"]] = s_to.real
            tr_arr[tr_rows, TRANSFORMER_COLS["j_q"]] = s_to.imag
            tr_arr[tr_rows, TRANSFORMER_COLS["j_c"]] = np.abs(i_to)

        t3_rows = np.asarray(getattr(self, "_ac_three_winding_transformer_plan_rows", ()), dtype=np.intp)
        t3_arr = ppc.get("three_winding_transformer")
        if isinstance(t3_arr, np.ndarray) and t3_arr.size and t3_rows.size:
            vi3 = voltage_complex[self._ac_three_winding_transformer_plan_i]
            vj3 = voltage_complex[self._ac_three_winding_transformer_plan_j]
            vk3 = voltage_complex[self._ac_three_winding_transformer_plan_k]
            y3_m = np.asarray(self._ac_three_winding_transformer_plan_y, dtype=np.complex128)
            v_stack = np.stack((vi3, vj3, vk3), axis=1)
            i_stack = np.einsum("nij,nj->ni", y3_m, v_stack)
            s_stack = v_stack * np.conj(i_stack)
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["i_p"]] = s_stack[:, 0].real
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["i_q"]] = s_stack[:, 0].imag
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["i_c"]] = np.abs(i_stack[:, 0])
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["j_p"]] = s_stack[:, 1].real
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["j_q"]] = s_stack[:, 1].imag
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["j_c"]] = np.abs(i_stack[:, 1])
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["k_p"]] = s_stack[:, 2].real
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["k_q"]] = s_stack[:, 2].imag
            t3_arr[t3_rows, THREE_WINDING_TRANSFORMER_COLS["k_c"]] = np.abs(i_stack[:, 2])

    def print_state(self, x: np.ndarray, limit: int = 20) -> None:
        theta, voltage = self._unpack_state(x)
        node_names = np.asarray(getattr(self, "_ac_node_names", np.asarray([], dtype=object)), dtype=object)
        print("Estimated states:")
        count = min(int(limit), int(self.n_nodes))
        for pos in range(count):
            name = str(node_names[pos]) if pos < node_names.size else f"bus_{pos + 1}"
            print(f"  {name:10s} V={voltage[pos]:.9f} theta={theta[pos]:.9f} rad")
        if self.n_nodes > limit:
            print(f"  ... {self.n_nodes - limit} more nodes")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AC weighted least-squares state estimation.")
    parser.add_argument("--case", default=str(DEFAULT_CASE), help="AC network E file.")
    parser.add_argument("--meas", default=str(DEFAULT_MEAS), help="Measurement E file.")
    parser.add_argument("--para", default=str(DEFAULT_SE_PARAMETER_FILE), help="State-estimation algorithm parameter file.")
    parser.add_argument("--tol", type=float, default=None, help="Override state correction convergence tolerance.")
    parser.add_argument("--max-iter", type=int, default=None, help="Override maximum WLS iterations.")
    parser.add_argument("--diff-step", type=float, default=None, help="Override derivative check step parameter.")
    parser.add_argument("--bad-threshold", type=float, default=None, help="Override normalized residual bad-data threshold.")
    parser.add_argument("--max-remove", type=int, default=None, help="Override maximum removed bad data count.")
    parser.add_argument(
        "--max-remove-per-round",
        type=int,
        default=None,
        help="Override maximum bad data removed per identification round.",
    )
    parser.add_argument("--flat-start", action="store_true", default=None, help="Use flat voltage start instead of E-file voltage/angle.")
    parser.add_argument("--remove-bad-data", action="store_true", help="Iteratively remove the largest bad datum.")
    parser.add_argument("--skip-bad-data", action="store_true", help="Skip post-estimation bad-data analysis.")
    parser.add_argument("--print-state", action="store_true", help="Print estimated node states.")
    parser.add_argument("--quiet", action="store_true", help="Suppress WLS iteration process output.")
    parser.add_argument("--profile", action="store_true", help="Print initialization profile timings.")
    parser.add_argument(
        "--matrix-dump-dir",
        default=None,
        help="Directory for per-iteration sparse triplet dumps: jN.txt, dN.txt, hN.txt.",
    )
    parser.add_argument(
        "--result-mode",
        default=None,
        choices=("full", "summary", "array", "none"),
        help="SEResult payload mode: full, summary, array, or none.",
    )
    parser.add_argument("--se-result", default=None, help="Write SEResult blocks to a new E file.")
    args = parser.parse_args(argv)

    estimator = ACStateEstimator(
        e_file=Path(args.case),
        meas_file=Path(args.meas),
        tol=args.tol,
        max_iter=args.max_iter,
        diff_step=args.diff_step,
        parameter_file=Path(args.para),
        flat_start=args.flat_start,
        profile=args.profile,
        auto_prepare=False,
        matrix_dump_dir=Path(args.matrix_dump_dir) if args.matrix_dump_dir else None,
    )
    estimator.prepare()

    bad_threshold = estimator.params.bad_threshold if args.bad_threshold is None else args.bad_threshold
    result_mode = args.result_mode if args.result_mode is not None else ("full" if args.se_result else "none")
    se_result = estimator.run(
        result_mode=result_mode,
        remove_bad_data=args.remove_bad_data,
        bad_threshold=bad_threshold,
        max_remove=args.max_remove,
        max_remove_per_round=args.max_remove_per_round,
        skip_bad_data=args.skip_bad_data,
        verbose=not args.quiet,
        final_diagnostics=not args.skip_bad_data,
    )
    _print_observability(estimator.observability_result)
    result = estimator.estimate_result
    removed = estimator.removed_bad_data
    if removed:
        print("Removed bad data:")
        for item in removed:
            print(f"  idx={item.measurement.idx} name={item.measurement.name} rn={item.normalized_residual:.3e}")

    print(
        "State estimation: "
        f"converged={result.converged}, "
        f"iter={result.iterations}, "
        f"objective={result.objective:.6e}, "
        f"max_dx={result.max_correction:.3e}, "
        f"norm_res={result.residual_inf:.3e}"
    )
    if not args.skip_bad_data:
        bad_items = estimator.bad_items
        normalized = estimator.normalized_residual
        _print_bad_data(bad_items, normalized, bad_threshold)
    else:
        bad_items = []
        normalized = np.array([], dtype=np.float64)

    if args.se_result and se_result is not None:
        se_result.write_e_file(Path(args.se_result))

    if args.print_state:
        estimator.print_state(result.x)
    if args.profile:
        print("Profile:")
        for name, value in sorted(estimator.profile_times.items()):
            print(f"  {name}={value:.6f}s")

    return 0 if result.converged and result.observability.observable else 1


if __name__ == "__main__":
    raise SystemExit(main())
