import argparse
import contextlib
import io
import math
import sys
import time
import warnings
from itertools import repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.sparse import coo_matrix, csr_matrix, hstack as sp_hstack, issparse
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
from ac_model import ACPowerNetwork
from ac_array_model import (
    ACAC_COLS,
    BRANCH_COLS,
    BUS_COLS,
    GEN_COLS,
    LOAD_COLS,
    BREAK_COLS,
    SHUNT_B,
    SHUNT_COLS,
    SHUNT_Q,
    SHUNT_V,
    SHUNT_Z,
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
    DEVICE_TYPE_NAMES,
    MEAS_TYPE_NAMES,
)
from algorithm_parameters import (
    DEFAULT_SE_PARAMETER_FILE,
    StateEstimationParameters,
    load_se_parameters,
    resolve_adaptive_bad_data_caps,
    resolve_auto_extreme_bad_data_caps,
    resolve_bad_data_limits,
    resolve_effective_pseudo_cap,
    resolve_severe_bad_data_burst_caps,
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
    measurement_from_table_row,
    populate_bad_data_device_names,
    measurement_table_bad_data_protected_mask,
    measurement_table_from_measurements,
    measurement_table_status_code,
    normalize_pseudo_measurement_arrays,
    print_iteration as _print_iteration,
    print_iteration_header as _print_iteration_header,
)
from secore.se_math import (
    AndersonAccelerator,
    NielsenTrustRegionController,
    nielsen_lm_damping_update,
    projected_box_kkt_residual,
    CHOLMOD_ANALYZE_AAT,
    CHOLMOD_CHOLESKY,
    CHOLMOD_CHOLESKY_AAT,
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    SEScaleProfile,
    SparseJacobianBuilder,
    apply_ac_jacobian_potential_to_flow_envelope,
    bound_infeasibility_certificate_rows,
    build_ac_branch_current_curvature_columns,
    build_converter_current_curvature_columns,
    build_electric_measurement_group_ids,
    build_normal_equations,
    build_switch_current_curvature_columns,
    check_active_structural_full_rank,
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    cholmod_lower_csc_available,
    compute_active_column_degrees,
    compute_adaptive_bad_threshold,
    compute_electric_lookahead_conjunctive_residuals,
    compute_normalized_residuals_for_bad_data,
    compute_robust_outlier_norm_floor,
    decorrelate_bad_data_candidates_one_step,
    deleted_prediction_magnitude_proxy,
    detect_active_box_pinned_cols,
    estimate_fast_jacobi_leverage,
    filter_batch_preserving_column_coverage,
    filter_batch_preserving_structural_rank,
    full_normal_equation_from_lower,
    inverse_gain_for_bad_data,
    is_aat_normal_solver_available,
    is_critical_leverage_row,
    matrix_is_empty,
    measurement_leverage,
    measurement_leverage_for_bad_data,
    LowerNormalEquationCscPlan,
    NormalEquationAssemblyPlan,
    NormalEquationSolver,
    _normal_equation_structural_pattern,
    observability_rank_details,
    observability_weak_direction,
    partition_single_degree_critical_rows,
    propagate_iqr_cleaned_voltage_prior,
    robust_half_normal_scale,
    run_equilibrated_alm_manifold_projection,
    run_huber_irls_warmup,
    screen_bad_data_after_removal,
    screen_huber_warmup_outliers,
    screen_initial_bad_data_fast,
    select_dominant_critical_outliers_for_reanchor,
    select_independent_bad_data_batch,
    select_island_fixed_voltage_reference_buses,
    solve_box_pinned_normal_equations,
    solve_woodbury_after_row_removal,
    sparse_structural_rank,
    targeted_redundancy_count,
    unanchored_angle_state_indices,
    unanchored_voltage_island_state_indices,
    unmask_pseudo_paired_gross_errors,
)
try:
    from secore.native_kernels import (
        complex_voltage_native as NATIVE_COMPLEX_VOLTAGE,
        eval_ac_branch_power_values_native as NATIVE_EVAL_AC_BRANCH_POWER_VALUES,
        fill_ac_balance_jacobian_native as NATIVE_FILL_AC_BALANCE_JACOBIAN,
        fill_ac_branch_power_jacobian_native as NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN,
        is_native_kernels_available as NATIVE_IS_AVAILABLE,
    )
except Exception:
    NATIVE_COMPLEX_VOLTAGE = None
    NATIVE_EVAL_AC_BRANCH_POWER_VALUES = None
    NATIVE_FILL_AC_BALANCE_JACOBIAN = None
    NATIVE_FILL_AC_BRANCH_POWER_JACOBIAN = None
    NATIVE_IS_AVAILABLE = None
from secore.state_metadata import StateMeta, state_labels_from_metadata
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
from secore.se_result import (
    SEResult,
    build_seresult_full_from_table,
    build_seresult_summary_from_table,
    normalize_seresult_result_mode,
)


DEFAULT_CASE = model_file("ac", "ieee39.e")
DEFAULT_MEAS = measurement_file("ac", "ieee39.meas")


_DEVICE_TYPE_CODES = DEVICE_TYPE_CODES

_AAT_NORMAL_SOLVER_MIN_STATE = 16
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
_PSEUDO_DEVICE_SUMMARY_TYPES = frozenset(
    (
        DEVICE_TYPE_ACGenerator,
        DEVICE_TYPE_ACLoad,
    )
)
_PSEUDO_MEASUREMENT_SUMMARY_TYPES = {
    DEVICE_TYPE_ACGenerator: frozenset((MEAS_TYPE_P_GEN, MEAS_TYPE_Q_GEN)),
    DEVICE_TYPE_ACLoad: frozenset((MEAS_TYPE_P_LOAD, MEAS_TYPE_Q_LOAD)),
    DEVICE_TYPE_ACZeroBranch: frozenset(
        (MEAS_TYPE_P_FROM, MEAS_TYPE_Q_FROM, MEAS_TYPE_V_FROM, MEAS_TYPE_I_FROM)
    ),
    DEVICE_TYPE_ACBreak: frozenset(
        (MEAS_TYPE_P_FROM, MEAS_TYPE_Q_FROM, MEAS_TYPE_V_FROM, MEAS_TYPE_I_FROM)
    ),
}

_MAX_MEAS_TYPE_CODE = max(MEAS_TYPE_CODES.values())
_TERMINAL_POWER_MEASUREMENT_TYPE_CODES = np.asarray(tuple(_TERMINAL_POWER_MEASUREMENT_TYPES), dtype=np.int16)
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


class _PackedMeasurementKeyCache:
    """Set-like packed-key cache that avoids materializing Python ints until required."""

    __slots__ = ("estimator", "_keys")

    def __init__(self, estimator: "ACStateEstimator") -> None:
        self.estimator = estimator
        self._keys = None

    def _key_array(self) -> np.ndarray:
        return np.asarray(getattr(self.estimator, "_active_measurement_key_array_cache", ()), dtype=np.int64).reshape(-1)

    def _materialize(self) -> set:
        keys = self._keys
        if keys is None:
            keys = set(self._key_array().astype(object, copy=False))
            self._keys = keys
        return keys

    def _update_materialized(self, key_array: np.ndarray) -> None:
        if self._keys is not None:
            self._keys.update(np.asarray(key_array, dtype=np.int64).astype(object, copy=False))

    def extend_array(self, keys) -> None:
        self.estimator._append_active_measurement_key_array_cache(keys)

    def __contains__(self, key) -> bool:
        keys = self._keys
        if keys is not None:
            return int(key) in keys
        return int(key) in self.estimator._active_measurement_key_set_ref()

    def __bool__(self) -> bool:
        keys = self._keys
        return bool(keys) if keys is not None else bool(self._key_array().size)

    def __len__(self) -> int:
        keys = self._keys
        return len(keys) if keys is not None else int(self._key_array().size)

    def __iter__(self):
        return iter(self._materialize())

    def __eq__(self, other) -> bool:
        return self._materialize() == other

    def add(self, key) -> None:
        self.extend_array(np.asarray([int(key)], dtype=np.int64))

    def update(self, keys) -> None:
        self.extend_array(keys)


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


def _file_cache_key(file_name: Path) -> Tuple[Path, int, int]:
    path = Path(file_name).resolve()
    stat = path.stat()
    return path, int(stat.st_mtime_ns), int(stat.st_size)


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


class ACStateEstimator:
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

    @staticmethod
    def _clear_meas_ppc_runtime_arrays(meas_ppc: Dict) -> None:
        """Drop estimator-local measurement runtime arrays copied from a shared file cache."""
        for key in (
            "device_pos",
            "scale",
            "from_pos",
            "to_pos",
            "available",
            "_ac_se_runtime_cache_key",
            "_mutable_runtime_arrays",
        ):
            meas_ppc.pop(key, None)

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
        if self._ac_node_ids.size:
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
            # Preserve numeric device/type indexes from table-backed inputs;
            # materializing their optional string fields can lose that data.
            table = measurements if isinstance(measurements, MeasurementTable) else measurements.table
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
            is_zero = zero_current_kind.astype(np.int8, copy=False) == 0
            zero_pos = plan_pos_for_states(zero_plan_by_current_pos, current_pos)
            break_pos = plan_pos_for_states(break_plan_by_current_pos, current_pos)
            current_device_pos = np.where(is_zero, zero_pos, break_pos).astype(np.int64, copy=False)
            current_device_type = np.where(is_zero, "ACZeroBranch", "ACBreak").astype(object)
            current_kind = np.where(is_zero, "zero_current", "break_current").astype(object)
            current_device_code = np.where(
                is_zero,
                DEVICE_TYPE_ACZeroBranch,
                DEVICE_TYPE_ACBreak,
            ).astype(np.int16, copy=False)
            prefix = np.where(is_zero, "I_Z_", "I_B_").astype(str)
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

    def _state_meta_arrays_ref(self) -> Dict[str, np.ndarray]:
        arrays = getattr(self, "_state_meta_arrays", None)
        if arrays is None:
            arrays = self._build_state_meta_arrays()
            self._state_meta_arrays = arrays
        return arrays

    def _build_state_meta(self) -> List[StateMeta]:
        arrays = self._state_meta_arrays_ref()
        row_count = int(np.asarray(arrays["kind"], dtype=object).size)
        state_meta = [None] * row_count
        for idx in range(row_count):
            state_meta[idx] = StateMeta(
                str(arrays["side"][idx]),
                str(arrays["kind"][idx]),
                str(arrays["device_type"][idx]),
                str(arrays["device_name"][idx]),
                terminal=str(arrays["terminal"][idx]),
                component=str(arrays["component"][idx]),
                legacy_label=str(arrays["legacy_label"][idx]),
                device_pos=int(arrays["device_pos"][idx]),
                device_type_code=int(arrays["device_type_code"][idx]),
                meas_type_code=int(arrays["meas_type_code"][idx]),
            )
        return state_meta

    @property
    def state_meta(self) -> List[StateMeta]:
        cache = getattr(self, "_state_meta_cache", None)
        if cache is None:
            cache = self._build_state_meta()
            self._state_meta_cache = cache
        return cache

    @state_meta.setter
    def state_meta(self, value) -> None:
        self._state_meta_cache = value
        self._state_labels_cache = None

    @property
    def state_labels(self) -> List[str]:
        cache = getattr(self, "_state_labels_cache", None)
        if cache is None:
            meta_cache = getattr(self, "_state_meta_cache", None)
            if meta_cache is None:
                labels = [str(label) for label in np.asarray(self._state_meta_arrays_ref()["legacy_label"], dtype=object)]
                cache = labels if all(labels) else state_labels_from_metadata(self.state_meta)
            else:
                labels = [meta.legacy_label for meta in meta_cache]
                cache = labels if all(labels) else state_labels_from_metadata(meta_cache)
            self._state_labels_cache = cache
        return cache

    @state_labels.setter
    def state_labels(self, value) -> None:
        self._state_labels_cache = value

    def finalize_prepare(
        self,
        *,
        prepare_active_measurements: bool = True,
        measurements_already_normalized: bool = False,
    ) -> "ACStateEstimator":
        if measurements_already_normalized:
            table = _measurement_table_from_measurements(self.measurements)
            self._invalidate_ac_angle_measurements_in_table(table)
            self.measurement_table = table
            self._record_profile_time("init.measurement_device_indexes", 0.0)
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
                self._cache_observability_matrix(
                    fast_observability,
                    initial_state,
                    active_plan_tables,
                    initial_h,
                    cache_lower_normal_plan=False,
                )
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

    def _record_profile_time(self, name: str, elapsed: float) -> None:
        if self.profile_enabled:
            self.profile_times[name] = self.profile_times.get(name, 0.0) + float(elapsed)

    @staticmethod
    def _write_sparse_triplet_file(
        path: Path,
        rows: np.ndarray,
        cols: np.ndarray,
        values: np.ndarray,
        shape: Tuple[int, int],
        label: str,
    ) -> None:
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("# sparse_triplet row col value\n")
            handle.write(f"# shape {int(shape[0])} {int(shape[1])} nnz {int(values.size)}\n")
            handle.write(f"# matrix {label}\n")
            if values.size == 0:
                return
            rows = rows + 1
            cols = cols + 1
            chunk_size = 200_000
            for start in range(0, int(values.size), chunk_size):
                end = min(start + chunk_size, int(values.size))
                block = np.column_stack((rows[start:end], cols[start:end], values[start:end]))
                np.savetxt(handle, block, fmt=("%d", "%d", "%.17e"))

    @staticmethod
    def _sparse_triplets_from_matrix(matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
        if issparse(matrix):
            coo = matrix.tocoo(copy=False)
            return coo.row, coo.col, coo.data, tuple(int(item) for item in matrix.shape)
        arr = np.asarray(matrix, dtype=np.float64)
        rows, cols = np.nonzero(arr)
        return rows, cols, arr[rows, cols], tuple(int(item) for item in arr.shape)

    @staticmethod
    def _sparse_matrix_stores_lower_triangle(matrix) -> bool:
        if not issparse(matrix) or matrix.shape[0] != matrix.shape[1]:
            return False
        csc = matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()
        counts = np.diff(csc.indptr).astype(np.int64, copy=False)
        cols = np.repeat(np.arange(int(csc.shape[1]), dtype=np.int64), counts)
        return bool(cols.size == 0 or np.all(csc.indices.astype(np.int64, copy=False) >= cols))

    def _dump_iteration_matrices(self, iteration: int, H, weight: np.ndarray, gain) -> None:
        dump_dir = self.matrix_dump_dir
        if dump_dir is None:
            return
        dump_dir = Path(dump_dir)
        rows, cols, values, shape = self._sparse_triplets_from_matrix(H)
        self._write_sparse_triplet_file(dump_dir / f"j{int(iteration)}.txt", rows, cols, values, shape, "jacobian")

        weight = np.asarray(weight, dtype=np.float64)
        diag = np.arange(int(weight.size), dtype=np.int64)
        self._write_sparse_triplet_file(
            dump_dir / f"d{int(iteration)}.txt",
            diag,
            diag,
            weight,
            (int(weight.size), int(weight.size)),
            "weight_diagonal",
        )

        info_matrix = full_normal_equation_from_lower(gain) if self._sparse_matrix_stores_lower_triangle(gain) else gain
        rows, cols, values, shape = self._sparse_triplets_from_matrix(info_matrix)
        self._write_sparse_triplet_file(
            dump_dir / f"h{int(iteration)}.txt",
            rows,
            cols,
            values,
            shape,
            "information_matrix",
        )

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

    def _warn_missing_required_active_measurements(self, context: str) -> None:
        warnings.warn(
            f"AC SE requires active_measurements during {context}; temporary rebuild fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _active_measurement_table_ref(self) -> MeasurementTable:
        table = getattr(self, "active_measurement_table", None)
        if table is None:
            active = getattr(self, "active_measurements", None)
            table = getattr(active, "table", None)
        if table is None:
            self._warn_missing_required_active_measurements("active measurement table access")
            raise RuntimeError("AC SE requires active_measurement_table for active array execution")
        return table

    def _active_measurement_count(self) -> int:
        return int(self._active_measurement_table_ref().idx.size)

    def _measurement_count(self, measurements_or_plan_tables=None) -> int:
        if measurements_or_plan_tables is None:
            return self._active_measurement_count()
        if isinstance(measurements_or_plan_tables, dict) or isinstance(measurements_or_plan_tables, MeasurementPlanTable):
            return int(self._common_measurement_plan_table(measurements_or_plan_tables).row.size)
        return len(measurements_or_plan_tables)

    def _active_measurement_plan_table(self, plan_name: str) -> MeasurementPlanTable:
        return self._active_measurement_plan_tables_ref()[plan_name]

    def _active_measurement_plan_tables_ref(self) -> Dict[str, MeasurementPlanTable]:
        plan_tables = getattr(self, "_active_measurement_plan_tables_cache", None)
        if plan_tables is None:
            plan_tables = self._active_measurement_plan_tables(self._active_measurement_table_ref())
            self._active_measurement_plan_tables_cache = plan_tables
        return plan_tables

    def _measurement_plan_tables_are_active(self, plan_tables: Dict[str, MeasurementPlanTable]) -> bool:
        return plan_tables is getattr(self, "_active_measurement_plan_tables_cache", None)

    @staticmethod
    def _common_measurement_plan_table(plan_tables) -> MeasurementPlanTable:
        if isinstance(plan_tables, MeasurementPlanTable):
            return plan_tables
        if not isinstance(plan_tables, dict) or not plan_tables:
            raise TypeError("AC SE measurement runtime requires MeasurementPlanTable objects")
        table = plan_tables.get("simple")
        if table is not None:
            return table
        return next(iter(plan_tables.values()))

    def _measurement_plan_tables_for(self, measurements_or_plan_tables=None) -> Dict[str, MeasurementPlanTable]:
        if isinstance(measurements_or_plan_tables, dict):
            return measurements_or_plan_tables
        if isinstance(measurements_or_plan_tables, MeasurementPlanTable):
            return {"simple": measurements_or_plan_tables}
        if measurements_or_plan_tables is None:
            return self._active_measurement_plan_tables_ref()
        measurements = self._normalize_measurements(measurements_or_plan_tables)
        if measurements is None:
            return self._active_measurement_plan_tables_ref()
        table = self._measurement_table_for_indexed_plan(measurements)
        return self._active_measurement_plan_tables(table)

    def install_measurement_runtime(self, measurements) -> Dict[str, MeasurementPlanTable]:
        """Install a delegated AC measurement block as the active array runtime."""
        plan_tables = self._measurement_plan_tables_for(measurements)
        common_table = self._common_measurement_plan_table(plan_tables).table
        self._jacobian_builder = SparseJacobianBuilder((len(measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._active_measurement_plan_tables_cache = plan_tables
        self.active_measurements = measurements
        self.active_measurement_table = common_table
        self.active_z = np.asarray(common_table.value, dtype=np.float64)
        self.active_weight = np.asarray(common_table.weight, dtype=np.float64)
        self._allow_nonflat_fast_observability_certificate = True
        self._active_branch_transformer_vector_plan = None
        self._active_zero_current_vector_plan = None
        self._active_simple_jacobian_plan = None
        self._active_balance_measurement_plan = None
        self._active_generator_measurement_plan = None
        self._active_acac_measurement_plan = None
        vector_plans = self._vector_plans_for_measurement_plan_tables(plan_tables)
        handled = np.zeros(len(measurements), dtype=bool)
        handled_valid = True
        for plan in vector_plans.values():
            plan_handled = np.asarray(plan.get("handled_mask", ()), dtype=bool)
            if plan_handled.size != handled.size:
                handled_valid = False
                break
            handled |= plan_handled
        self.active_measurements_are_vectorized = bool(handled_valid and np.all(handled))
        return plan_tables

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
            DEVICE_TYPE_ACACConverter: "acac_name",
        }
        plan_rows_by_code = getattr(self, "_ac_measurement_plan_rows_by_type_code", {}) or {}
        dead_names: Dict[int, set] = {}
        dead_scales: Dict[int, Dict[str, float]] = {}
        bus_arr = np.asarray(ppc.get("bus", np.zeros((0, len(BUS_COLS)))), dtype=np.float64)
        for code, name_key in name_key_by_code.items():
            all_names = np.asarray(ppc.get(name_key, ()), dtype=object)
            n_total = int(all_names.size)
            if n_total == 0:
                continue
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
            scale_map: Dict[str, float] = {}
            for r in dead_rows.tolist():
                nm = str(all_names[r])
                if not nm:
                    continue
                d_set.add(nm)
                if code == DEVICE_TYPE_ACNode and r < bus_arr.shape[0]:
                    vb = float(bus_arr[r, BUS_COLS["vbase"]])
                    if math.isfinite(vb) and vb > 0.0:
                        scale_map[nm] = float(self.u_scale) * vb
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

    def _vector_plans_for_measurement_plan_tables(
        self,
        plan_tables: Dict[str, MeasurementPlanTable],
    ) -> Dict[str, Dict[str, np.ndarray]]:
        if self._measurement_plan_tables_are_active(plan_tables):
            if getattr(self, "_active_branch_transformer_vector_plan", None) is None:
                self._active_branch_transformer_vector_plan = self._build_branch_transformer_vector_plan_from_table(
                    plan_tables["branch_transformer"]
                )
            if getattr(self, "_active_zero_current_vector_plan", None) is None:
                self._active_zero_current_vector_plan = self._build_zero_current_vector_plan_from_table(
                    plan_tables["zero_current"]
                )
            if getattr(self, "_active_simple_jacobian_plan", None) is None:
                self._active_simple_jacobian_plan = self._build_simple_jacobian_plan_from_table(
                    plan_tables["simple"]
                )
            if getattr(self, "_active_balance_measurement_plan", None) is None:
                self._active_balance_measurement_plan = self._build_balance_measurement_plan_from_table(
                    plan_tables["balance"]
                )
            if getattr(self, "_active_generator_measurement_plan", None) is None:
                self._active_generator_measurement_plan = self._build_generator_measurement_plan_from_table(
                    plan_tables["generator"]
                )
            if getattr(self, "_active_acac_measurement_plan", None) is None:
                self._active_acac_measurement_plan = self._build_acac_measurement_plan_from_table(
                    plan_tables["acac"]
                )
            return {
                "branch_transformer": self._active_branch_transformer_vector_plan,
                "zero_current": self._active_zero_current_vector_plan,
                "simple": self._active_simple_jacobian_plan,
                "balance": self._active_balance_measurement_plan,
                "generator": self._active_generator_measurement_plan,
                "acac": self._active_acac_measurement_plan,
            }
        return {
            "branch_transformer": self._build_branch_transformer_vector_plan_from_table(
                plan_tables["branch_transformer"]
            ),
            "zero_current": self._build_zero_current_vector_plan_from_table(plan_tables["zero_current"]),
            "simple": self._build_simple_jacobian_plan_from_table(plan_tables["simple"]),
            "balance": self._build_balance_measurement_plan_from_table(plan_tables["balance"]),
            "generator": self._build_generator_measurement_plan_from_table(plan_tables["generator"]),
            "acac": self._build_acac_measurement_plan_from_table(plan_tables["acac"]),
        }

    def _default_observability_cache_key(self) -> Tuple[object, ...]:
        return (
            _file_cache_key(self.e_file),
            _file_cache_key(self.meas_file),
            bool(self.flat_start),
            int(self.targeted_pseudo_measurement_max),
            float(self.targeted_pseudo_measurement_redundancy_ratio),
            int(self.targeted_pseudo_measurement_step),
            int(self._active_measurement_count()),
            int(self._max_measurement_idx),
            int(self.n_state),
        )

    def _observability_cache_allowed(self) -> bool:
        return "jacobian_sparse" not in getattr(self, "__dict__", {})

    def _aat_normal_solver_enabled(self) -> bool:
        if not is_aat_normal_solver_available():
            return False
        if self.matrix_dump_dir is not None:
            return False
        if int(getattr(self, "n_state", 0)) < _AAT_NORMAL_SOLVER_MIN_STATE:
            return False
        return bool(
            getattr(self, "_array_only_runtime", False)
            or getattr(self, "_array_only_estimate_result", False)
        )

    def _cache_observability_matrix(
        self,
        result: ObservabilityResult,
        x: np.ndarray,
        measurements: Sequence[Measurement],
        H,
        *,
        cache_lower_normal_plan: bool = True,
    ) -> None:
        lower_normal_plan = None
        if (
            cache_lower_normal_plan
            and self._measurement_plan_tables_are_active(measurements)
            and issparse(H)
            and cholmod_lower_csc_available()
            and not self._aat_normal_solver_enabled()
        ):
            lower_normal_plan = getattr(self, "_active_lower_normal_plan", None)
            if lower_normal_plan is not None and not lower_normal_plan.matches(H):
                lower_normal_plan = None
            if lower_normal_plan is None:
                start = time.perf_counter() if self.profile_enabled else None
                lower_normal_plan = LowerNormalEquationCscPlan.from_jacobian(H)
                if start is not None:
                    profile_key = (
                        "solve.lower_normal_plan_build"
                        if bool(getattr(self, "_prepared", False))
                        else "init.lower_normal_plan_build"
                    )
                    self._record_profile_time(profile_key, time.perf_counter() - start)
            active_weight = getattr(self, "active_weight", None)
            if active_weight is not None and np.asarray(active_weight).size == int(H.shape[0]):
                lower_normal_plan.prepare_fixed_weights(np.asarray(active_weight, dtype=np.float64))
            self._active_lower_normal_plan = lower_normal_plan
        self._observability_matrix_cache = {
            "result": result,
            "measurements": measurements,
            "x": np.asarray(x, dtype=np.float64).copy(),
            "H": H,
            "normal_pattern": None,
            "normal_assembly_plan": None,
            "lower_normal_plan": lower_normal_plan,
        }

    def _observability_matrix_cache_for(
        self,
        result: Optional[ObservabilityResult],
        measurements: Sequence[Measurement],
        x: np.ndarray,
    ):
        cache = getattr(self, "_observability_matrix_cache", None)
        if cache is None or cache.get("result") is not result:
            return None
        if cache.get("measurements") is not measurements:
            return None
        cached_x = cache.get("x")
        x_array = np.asarray(x, dtype=np.float64)
        if cached_x is None or cached_x.shape != x_array.shape or not np.array_equal(cached_x, x_array):
            return None
        return cache

    def _restore_active_lower_normal_plan_from_observability_cache(
        self,
        result: Optional[ObservabilityResult],
    ) -> None:
        cache = getattr(self, "_observability_matrix_cache", None)
        if cache is None or cache.get("result") is not result:
            return
        lower_normal_plan = cache.get("lower_normal_plan")
        if lower_normal_plan is not None:
            self._active_lower_normal_plan = lower_normal_plan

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
        if np.any(
            (~np.asarray(appended_table.valid, dtype=bool))
            | (np.asarray(appended_table.weight, dtype=np.float64) <= 0.0)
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
            self._active_simple_jacobian_plan = self._merge_active_plan_dict(
                previous_simple_plan,
                self._build_simple_jacobian_plan(appended_view),
                row_offset=row_offset,
                row_keys=(
                    "scalar_rows",
                    "value_voltage_rows",
                    "load_rows",
                ),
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
            self._active_balance_measurement_plan = self._merge_active_plan_dict(
                previous_balance_plan,
                self._build_balance_measurement_plan(appended_view),
                row_offset=row_offset,
                row_keys=("rows",),
                mapped_row_keys=("p_row_by_pos", "q_row_by_pos"),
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

    @staticmethod
    def _uniform_weight(weight: np.ndarray) -> Optional[float]:
        if weight.size == 0:
            return None
        first_weight = float(weight[0])
        return first_weight if bool(np.all(weight == first_weight)) else None

    def _measurement_residual(
        self,
        z: np.ndarray,
        z_est: np.ndarray,
        measurements: Sequence[Measurement],
        *,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if out is None:
            return np.subtract(z, z_est, dtype=np.float64)
        np.subtract(z, z_est, out=out)
        return out

    @staticmethod
    def _weighted_objective(weight: np.ndarray, residual: np.ndarray) -> float:
        return 0.5 * float(np.einsum("i,i,i->", weight, residual, residual, optimize=False))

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
            ACStateEstimator._apply_power_flow_seed_calc_state_to_network(network, ppc, calc)
            return True
        except Exception:
            return False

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
    def _row_by_idx(array: np.ndarray, idx_col: int) -> Dict[int, int]:
        if array is None or array.size == 0:
            return {}
        return {int(row[idx_col]): pos for pos, row in enumerate(array)}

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
                device_name_id = np.asarray(device_name_id, dtype=np.int64)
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

    def materialize_measurements(
        self,
        measurements: Optional[object] = None,
    ) -> MeasurementList:
        """将数组型量测视图物化为 MeasurementList，供诊断与兼容接口使用（与 DC/Hybrid SE 接口一致）。"""
        source = self.active_measurements if measurements is None else measurements
        table = getattr(source, "table", None)
        if table is None or int(table.idx.size) != len(source):
            return MeasurementList(list(source), normalized=getattr(source, "normalized", False))
        codes = np.asarray(table.device_type_code, dtype=np.int16)
        positions = self._measurement_device_pos_array(table)
        meas_codes = np.asarray(
            getattr(table, "meas_type_code", np.zeros(table.idx.size, dtype=np.int16)),
            dtype=np.int16,
        )
        name_arrays = self._measurement_name_arrays_by_type_code()
        status = measurement_table_status_code(table)
        rows = []
        for row in range(int(table.idx.size)):
            measurement = measurement_from_table_row(table, row)
            type_code = int(codes[row])
            meas_code = int(meas_codes[row]) if meas_codes.size == table.idx.size else 0
            device_pos = int(positions[row]) if positions.size == table.idx.size else -1
            measurement.device_type = DEVICE_TYPE_NAMES.get(type_code, measurement.device_type)
            measurement.meas_type = MEAS_TYPE_NAMES.get(meas_code, measurement.meas_type)
            names = np.asarray(name_arrays.get(type_code, ()), dtype=object)
            if 0 <= device_pos < names.size:
                measurement.device_name = str(names[device_pos])
            if not measurement.name or measurement.name.startswith("m"):
                prefix = "pseudo" if int(status[row]) == MEAS_STATUS_PSEUDO else "measurement"
                measurement.name = f"{prefix}_{measurement.meas_type.lower()}_{measurement.device_name}"
            rows.append(measurement)
        return MeasurementList(rows, table=table, normalized=getattr(source, "normalized", False))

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

    @staticmethod
    def _measurement_key_array_from_cache(measurement_keys) -> np.ndarray:
        if isinstance(measurement_keys, np.ndarray):
            keys = np.asarray(measurement_keys, dtype=np.int64).reshape(-1)
        elif isinstance(measurement_keys, _PackedMeasurementKeyCache):
            return measurement_keys._key_array()
        elif not measurement_keys:
            return np.empty(0, dtype=np.int64)
        else:
            keys = np.fromiter(
                (int(key) for key in measurement_keys),
                dtype=np.int64,
                count=len(measurement_keys),
            )
        if keys.size == 0:
            return keys.astype(np.int64, copy=False)
        return keys.astype(np.int64, copy=False)

    def _set_active_key_caches(self, measurement_keys: set) -> None:
        key_array = self._measurement_key_array_from_cache(measurement_keys)
        key_set = measurement_keys if isinstance(measurement_keys, set) else set(key_array.astype(object, copy=False))
        self._set_active_key_caches_from_array(key_array, key_set)

    def _set_active_key_caches_from_array(self, key_array: np.ndarray, key_set: Optional[set] = None) -> None:
        key_array = np.asarray(key_array, dtype=np.int64).reshape(-1)
        if key_set is None:
            key_set = _PackedMeasurementKeyCache(self)
            self._active_measurement_keys = key_set
            self._active_measurement_code_pos_cache = key_set
        else:
            self._active_measurement_keys = key_set
        self._active_measurement_code_pos_cache = key_set
        self._active_measurement_key_array_cache = key_array
        self._active_measurement_key_sorted_array_cache = None

    def _append_active_measurement_key_array_cache(self, measurement_keys) -> None:
        key_array = np.asarray(measurement_keys, dtype=np.int64).reshape(-1)
        if key_array.size == 0:
            return
        key_array = key_array.astype(np.int64, copy=False)
        current = getattr(self, "_active_measurement_key_array_cache", None)
        if current is None or np.asarray(current).size == 0:
            self._active_measurement_key_array_cache = key_array.copy()
        else:
            self._active_measurement_key_array_cache = np.concatenate(
                (
                    np.asarray(current, dtype=np.int64),
                    key_array,
                )
            )
        self._active_measurement_key_sorted_array_cache = None
        seen_cache_ids = set()
        for attr in (
            "_active_measurement_keys",
            "_active_measurement_code_pos_cache",
        ):
            cache = getattr(self, attr, None)
            cache_id = id(cache)
            if cache is None or cache_id in seen_cache_ids:
                continue
            seen_cache_ids.add(cache_id)
            if isinstance(cache, _PackedMeasurementKeyCache):
                cache._update_materialized(key_array)
            elif isinstance(cache, set):
                cache.update(key_array.astype(object, copy=False))

    @staticmethod
    def _active_measurement_key(device_type_code: int, device_pos: int, meas_type_code: int) -> int:
        return (
            (int(device_type_code) << (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS))
            | (int(device_pos) << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)
            | int(meas_type_code)
        )

    @staticmethod
    def _active_measurement_key_array(
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
    ) -> np.ndarray:
        type_values = np.asarray(device_type_code, dtype=np.int64)
        pos_values = np.asarray(device_pos, dtype=np.int64)
        meas_values = np.asarray(meas_type_code, dtype=np.int64)
        return (
            (type_values << (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS))
            | (pos_values << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)
            | meas_values
        )

    @staticmethod
    def _active_measurement_key_array_for_type(
        device_type_code: int,
        device_pos: np.ndarray,
        meas_type_code: int,
    ) -> np.ndarray:
        pos_values = np.asarray(device_pos, dtype=np.int64)
        return (
            (np.int64(int(device_type_code)) << (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS))
            | (pos_values << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)
            | np.int64(int(meas_type_code))
        )

    @staticmethod
    def _active_key_cache_from_arrays(
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
        active_mask: np.ndarray,
    ) -> set:
        keys = ACStateEstimator._active_key_array_from_arrays(
            device_type_code,
            device_pos,
            meas_type_code,
            active_mask,
        )
        return set(keys.astype(object, copy=False))

    @staticmethod
    def _active_key_array_from_arrays(
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        active_values = np.asarray(active_mask, dtype=bool)
        pos_all = np.asarray(device_pos, dtype=np.int64)
        if active_values.size == pos_all.size and active_values.size and bool(np.all(active_values)):
            valid_pos = pos_all >= 0
            if bool(np.all(valid_pos)):
                return ACStateEstimator._active_measurement_key_array(
                    device_type_code,
                    pos_all,
                    meas_type_code,
                ).astype(np.int64, copy=False)
        rows = np.flatnonzero(active_values).astype(np.int64, copy=False)
        if rows.size == 0:
            return np.empty(0, dtype=np.int64)
        pos_values = pos_all[rows]
        valid_pos = pos_values >= 0
        if not np.any(valid_pos):
            return np.empty(0, dtype=np.int64)
        return ACStateEstimator._active_measurement_key_array(
            np.asarray(device_type_code, dtype=np.int16)[rows][valid_pos],
            pos_values[valid_pos],
            np.asarray(meas_type_code, dtype=np.int16)[rows][valid_pos],
        ).astype(np.int64, copy=False)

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
        row_index = np.arange(int(table.idx.size), dtype=np.int64)
        node_best_weight = np.full(int(node_idx_by_pos.size), -np.inf, dtype=np.float64)
        node_best_value = np.zeros(int(node_idx_by_pos.size), dtype=np.float64)
        real_best_weight = np.full(int(node_idx_by_pos.size), -np.inf, dtype=np.float64)
        real_best_value = np.zeros(int(node_idx_by_pos.size), dtype=np.float64)
        table_weight = np.asarray(table.weight, dtype=np.float64)
        table_value = np.asarray(table.value, dtype=np.float64)

        sample_pos_chunks = []
        sample_val_chunks = []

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
                sample_val_chunks.append(values.astype(np.float64, copy=False))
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
        self._dual_tie_voltage_src_pos = (
            dual_src_chunks[0] if len(dual_src_chunks) == 1 else (np.concatenate(dual_src_chunks) if dual_src_chunks else np.empty(0, dtype=np.int32))
        )
        self._dual_tie_voltage_oth_pos = (
            dual_oth_chunks[0] if len(dual_oth_chunks) == 1 else (np.concatenate(dual_oth_chunks) if dual_oth_chunks else np.empty(0, dtype=np.int32))
        )
        self._dual_tie_voltage_val = (
            dual_val_chunks[0] if len(dual_val_chunks) == 1 else (np.concatenate(dual_val_chunks) if dual_val_chunks else np.empty(0, dtype=np.float64))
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

    def _power_flow_seed_rows_from_arrays(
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
                "ppc_row": np.empty(0, dtype=np.int64),
                "value": np.empty(0, dtype=np.float64),
            }

        if getattr(self, "flat_start", True):
            return empty_seed()
        seed_rows_mask = (
            (device_type_code == DEVICE_TYPE_ACNode)
            & (meas_type_code == MEAS_TYPE_V)
        ) | (
            (device_type_code == DEVICE_TYPE_ACGenerator)
            & np.isin(
                meas_type_code,
                (
                    MEAS_TYPE_P_GEN,
                    MEAS_TYPE_Q_GEN,
                    MEAS_TYPE_V_GEN,
                    MEAS_TYPE_I_GEN,
                ),
            )
        ) | (
            (device_type_code == DEVICE_TYPE_ACLoad)
            & np.isin(
                meas_type_code,
                (
                    MEAS_TYPE_P_LOAD,
                    MEAS_TYPE_Q_LOAD,
                    MEAS_TYPE_V_LOAD,
                    MEAS_TYPE_I_LOAD,
                ),
            )
        )
        seed_rows = np.flatnonzero(processable_mask & seed_rows_mask & (device_pos >= 0)).astype(np.int64, copy=False)
        if seed_rows.size == 0:
            return empty_seed()
        ppc_rows = self._measurement_ppc_rows_for_device_positions(device_type_code[seed_rows], device_pos[seed_rows])
        valid = ppc_rows >= 0
        if not np.any(valid):
            return empty_seed()
        rows = seed_rows[valid]
        return {
            "measurement_key": self._active_measurement_key_array(
                device_type_code[rows],
                device_pos[rows],
                meas_type_code[rows],
            ).astype(np.int64, copy=False),
            "ppc_row": ppc_rows[valid].astype(np.int64, copy=False),
            "value": np.asarray(table.value, dtype=np.float64)[rows],
        }

    def _measurement_runtime_array_cache_key(self) -> Tuple[object, ...]:
        return (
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
            value_array[processable_mask] = value_array[processable_mask] / scale_array[processable_mask]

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
            self.measurement_table = table
            self._refresh_measurement_summary_cache()
            self.meas_ppc["normalized"] = True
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
        if hasattr(self, "_active_measurement_code_pos_cache"):
            self._active_measurement_keys = self._active_measurement_code_pos_cache
            return self._active_measurement_code_pos_cache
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

    def _active_measurement_key_array_ref(self) -> np.ndarray:
        """Return active measurement keys as an int64 array for vectorized membership checks."""
        code_cache = getattr(self, "_active_measurement_code_pos_cache", None)
        if code_cache is not None and code_cache is not getattr(self, "_active_measurement_keys", None):
            key_array = self._measurement_key_array_from_cache(code_cache)
            self._active_measurement_key_array_cache = key_array
            return key_array
        key_array = getattr(self, "_active_measurement_key_array_cache", None)
        if key_array is not None:
            return np.asarray(key_array, dtype=np.int64)
        keys = self._active_measurement_keys_ref()
        key_array = self._measurement_key_array_from_cache(keys)
        self._active_measurement_key_array_cache = key_array
        return key_array

    def _active_measurement_key_sorted_array_ref(self) -> np.ndarray:
        """Return active measurement keys sorted once for repeated vector membership probes."""
        sorted_cache = getattr(self, "_active_measurement_key_sorted_array_cache", None)
        key_array = self._active_measurement_key_array_ref()
        cache_key = (id(key_array), int(np.asarray(key_array).size))
        if isinstance(sorted_cache, tuple) and len(sorted_cache) == 2 and sorted_cache[0] == cache_key:
            return sorted_cache[1]
        keys = np.asarray(key_array, dtype=np.int64).reshape(-1)
        sorted_keys = np.sort(keys) if keys.size else np.empty(0, dtype=np.int64)
        self._active_measurement_key_sorted_array_cache = (cache_key, sorted_keys)
        return sorted_keys

    def _active_measurement_key_set_ref(self) -> set:
        """Return active measurement keys as a Python set for O(1) single-key membership probes."""
        key_array = self._active_measurement_key_array_ref()
        cache_key = (id(key_array), int(np.asarray(key_array).size))
        cached = getattr(self, "_active_measurement_key_set_cache", None)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_key:
            return cached[1]
        keys = np.asarray(key_array, dtype=np.int64).reshape(-1)
        key_set = set(keys.tolist())
        self._active_measurement_key_set_cache = (cache_key, key_set)
        return key_set

    def _active_measurement_key_membership(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized membership against packed active measurement keys without np.isin uniquing."""
        probe = np.asarray(keys, dtype=np.int64).reshape(-1)
        if probe.size == 0:
            return np.zeros(0, dtype=bool)
        sorted_keys = self._active_measurement_key_sorted_array_ref()
        if sorted_keys.size == 0:
            return np.zeros(probe.size, dtype=bool)
        pos = np.searchsorted(sorted_keys, probe)
        in_range = pos < sorted_keys.size
        out = np.zeros(probe.size, dtype=bool)
        if np.any(in_range):
            idx = np.flatnonzero(in_range)
            out[idx] = sorted_keys[pos[idx].astype(np.intp, copy=False)] == probe[idx]
        return out

    def _next_measurement_idx(self) -> int:
        if not hasattr(self, "_max_measurement_idx"):
            self._refresh_measurement_summary_cache()
        return int(self._max_measurement_idx) + 1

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

    def _pseudo_measurement_table(
        self,
        names: Sequence[str],
        device_types: Sequence[str],
        device_names: Sequence[str],
        meas_types: Sequence[str],
        values: Sequence[float],
        weight: float,
        *,
        idx_start: int = 0,
        device_type_codes: Optional[Sequence[int]] = None,
        meas_type_codes: Optional[Sequence[int]] = None,
        device_positions: Optional[Sequence[int]] = None,
    ) -> MeasurementTable:
        row_count = max(
            len(values),
            len(names),
            0 if device_type_codes is None else len(device_type_codes),
            0 if meas_type_codes is None else len(meas_type_codes),
            0 if device_positions is None else len(device_positions),
        )
        if row_count == 0:
            empty_i64 = np.asarray([], dtype=np.int64)
            empty_obj = np.asarray([], dtype=object)
            empty_f = np.asarray([], dtype=np.float64)
            empty_b = np.asarray([], dtype=bool)
            empty_i16 = np.asarray([], dtype=np.int16)
            table = MeasurementTable(
                idx=empty_i64,
                name=empty_obj,
                device_type=empty_obj,
                device_name=empty_obj,
                meas_type=empty_obj,
                weight=empty_f,
                valid=empty_b,
                value=empty_f,
                device_type_code=empty_i16,
                angle_mask=empty_b,
                status_code=empty_i16,
                rows_by_device_type_code={},
                meas_type_code=empty_i16,
                device_pos=empty_i64,
            )
            return table

        def object_array_or_empty(values_array, field_name: str) -> np.ndarray:
            array = np.asarray(values_array, dtype=object)
            if array.size == row_count:
                return array
            if array.size == 0:
                return np.asarray([], dtype=object)
            raise ValueError(f"pseudo measurement {field_name} array size does not match row count")

        name_array = object_array_or_empty(names, "name")
        device_type_array = object_array_or_empty(device_types, "device_type")
        device_name_array = object_array_or_empty(device_names, "device_name")
        meas_type_array = object_array_or_empty(meas_types, "meas_type")
        if device_type_codes is None:
            raise ValueError("pseudo measurement device_type_code array is required; string fallback is disabled")
        else:
            device_type_code = np.asarray(device_type_codes, dtype=np.int16)
            if device_type_code.size != row_count:
                raise ValueError("pseudo measurement device_type_code array size does not match row count")
        if meas_type_codes is None:
            raise ValueError("pseudo measurement meas_type_code array is required; string fallback is disabled")
        else:
            meas_type_code = np.asarray(meas_type_codes, dtype=np.int16)
            if meas_type_code.size != row_count:
                raise ValueError("pseudo measurement meas_type_code array size does not match row count")
            if np.any(meas_type_code == MEAS_TYPE_AC_ANGLE_IGNORED):
                raise ValueError("AC angle pseudo-measurement generation is strictly prohibited")
        if device_positions is None:
            device_pos = None
        else:
            device_pos = np.asarray(device_positions, dtype=np.int64)
            if device_pos.size != row_count:
                raise ValueError("pseudo measurement device_pos array size does not match row count")
        explicit_weight_array = not np.isscalar(weight)
        weight_array = (
            np.full(row_count, float(weight), dtype=np.float64)
            if not explicit_weight_array
            else np.asarray(weight, dtype=np.float64)
        )
        if weight_array.size != row_count:
            raise ValueError("pseudo measurement weight array size does not match row count")
        value_array, weight_array = normalize_pseudo_measurement_arrays(
            meas_type_code,
            np.asarray(values, dtype=np.float64),
            weight_array,
            weight_v=self.pseudo_measurement_weight_v,
            weight_pq=self.pseudo_measurement_weight_pq,
            preserve_explicit_pq_weight=explicit_weight_array,
            preserve_valid_v_prior=True,
        )
        table = MeasurementTable(
            idx=np.arange(int(idx_start), int(idx_start) + row_count, dtype=np.int64),
            name=name_array,
            device_type=device_type_array,
            device_name=device_name_array,
            meas_type=meas_type_array,
            weight=weight_array,
            valid=np.ones(row_count, dtype=bool),
            value=value_array,
            device_type_code=device_type_code,
            angle_mask=np.zeros(row_count, dtype=bool),
            status_code=np.full(row_count, MEAS_STATUS_PSEUDO, dtype=np.int16),
            rows_by_device_type_code={
                int(code): np.flatnonzero(device_type_code == code).astype(np.int64, copy=False)
                for code in np.unique(device_type_code)
            },
            meas_type_code=meas_type_code,
            device_pos=device_pos,
        )
        return table

    def _append_pseudo_measurement_rows(
        self,
        next_idx: int,
        names: Sequence[str],
        device_types: Sequence[str],
        device_names: Sequence[str],
        meas_types: Sequence[str],
        values: Sequence[float],
        *,
        weights=None,
        record_summary: bool = True,
        device_type_codes: Optional[Sequence[int]] = None,
        meas_type_codes: Optional[Sequence[int]] = None,
        device_positions: Optional[Sequence[int]] = None,
    ) -> int:
        row_count = max(
            len(values),
            len(names),
            0 if device_type_codes is None else len(device_type_codes),
            0 if meas_type_codes is None else len(meas_type_codes),
            0 if device_positions is None else len(device_positions),
        )
        if row_count == 0:
            return next_idx
        weight_values = self.pseudo_measurement_weight_pq if weights is None else weights
        appended_table = self._pseudo_measurement_table(
            names,
            device_types,
            device_names,
            meas_types,
            values,
            weight_values,
            idx_start=next_idx,
            device_type_codes=device_type_codes,
            meas_type_codes=meas_type_codes,
            device_positions=device_positions,
        )
        self._append_pseudo_measurement_table(appended_table, record_summary=record_summary)
        return int(next_idx) + row_count

    def _append_pseudo_measurement_table(
        self,
        appended_table: MeasurementTable,
        *,
        record_summary: bool = True,
    ) -> MeasurementTable:
        row_count = int(appended_table.idx.size)
        if row_count == 0:
            return _measurement_table_from_measurements(self.measurements)
        base_table = _measurement_table_from_measurements(self.measurements)
        base_count = int(base_table.idx.size)
        total_count = base_count + row_count
        base_device_pos = getattr(base_table, "device_pos", None)
        if base_device_pos is not None:
            base_device_pos = np.asarray(base_device_pos, dtype=np.int64)
        appended_device_pos = getattr(appended_table, "device_pos", None)
        if appended_device_pos is not None:
            appended_device_pos = np.asarray(appended_device_pos, dtype=np.int64)
        combined_table = concat_measurement_tables(base_table, appended_table)
        rows_by_code = {
            int(code): np.asarray(rows, dtype=np.int64).copy()
            for code, rows in rows_by_device_type_code(base_table).items()
        }
        for code, rows in rows_by_device_type_code(appended_table).items():
            tail_rows = np.asarray(rows, dtype=np.int64) + base_count
            if int(code) in rows_by_code:
                rows_by_code[int(code)] = np.concatenate((rows_by_code[int(code)], tail_rows))
            else:
                rows_by_code[int(code)] = tail_rows
        combined_table.rows_by_device_type_code = rows_by_code
        combined_device_pos = getattr(combined_table, "device_pos", None)
        if combined_device_pos is None or np.asarray(combined_device_pos).size != total_count:
            combined_device_pos = np.empty(total_count, dtype=np.int64)
            combined_device_pos.fill(-1)
            if base_device_pos is not None and base_device_pos.size == base_count:
                combined_device_pos[:base_count] = base_device_pos
            if appended_device_pos is not None and appended_device_pos.size == row_count:
                combined_device_pos[base_count:total_count] = appended_device_pos
        else:
            combined_device_pos = np.asarray(combined_device_pos, dtype=np.int64)
        combined_table.device_pos = combined_device_pos
        invalid_device_pos_count = 0
        if base_count and (base_device_pos is None or base_device_pos.size != base_count):
            invalid_device_pos_count += base_count
        if appended_device_pos is None or appended_device_pos.size != row_count:
            invalid_device_pos_count += row_count
        else:
            invalid_device_pos_count += int(np.count_nonzero(appended_device_pos < 0))
        if invalid_device_pos_count:
            warnings.warn(
                (
                    "AC SE pseudo measurement append found "
                    f"{invalid_device_pos_count} rows without valid device_pos; "
                    "name-based device lookup is disabled."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
        self.measurements = self._measurement_sequence_from_table(
            combined_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self.measurement_table = combined_table
        if row_count:
            self._max_measurement_idx = int(np.max(appended_table.idx))
        if record_summary:
            tail_type = np.asarray(appended_table.device_type_code, dtype=np.int16)
            tail_meas = np.asarray(appended_table.meas_type_code, dtype=np.int16)
            tail_pos = (
                appended_device_pos
                if appended_device_pos is not None and appended_device_pos.size == row_count
                else np.full(row_count, -1, dtype=np.int64)
            )
            valid_tail = tail_pos >= 0
            if np.any(valid_tail):
                valid_type = tail_type[valid_tail].astype(np.int64, copy=False)
                valid_pos = tail_pos[valid_tail].astype(np.int64, copy=False)
                valid_meas = tail_meas[valid_tail].astype(np.int64, copy=False)
                measurement_keys = self._active_measurement_key_array(valid_type, valid_pos, valid_meas)
                self._append_active_measurement_key_array_cache(measurement_keys)
        return base_table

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

    def _real_voltage_observed_solver_pos_mask(self) -> np.ndarray:
        """Return solver-node positions covered by real voltage measurements, including zero-tie peers."""
        observed_pos_mask = getattr(self, "_real_voltage_observation_pos_mask_cache", None)
        cache_key = (
            id(observed_pos_mask),
            int(getattr(self, "n_nodes", 0)),
            id(getattr(self, "zero_tie_component_by_pos", None)),
            id(getattr(self, "zero_tie_component_offsets", None)),
        )
        cache = getattr(self, "_real_voltage_observed_solver_pos_mask_cache", None)
        if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == cache_key:
            return cache[1]
        n_nodes = int(getattr(self, "n_nodes", 0))
        if isinstance(observed_pos_mask, np.ndarray) and int(observed_pos_mask.size) == n_nodes:
            covered_voltage_pos = np.asarray(observed_pos_mask, dtype=bool).copy()
        else:
            observed_voltage = self._real_voltage_observation_nodes()
            covered_voltage_pos = np.zeros(n_nodes, dtype=bool)
            if observed_voltage:
                observed_node_idx = np.fromiter(
                    (int(node_idx) for node_idx in observed_voltage.keys()),
                    dtype=np.int64,
                    count=len(observed_voltage),
                )
                lookup_ids = np.asarray(getattr(self, "_ac_node_id_lookup_ids", ()), dtype=np.int64)
                lookup_pos = np.asarray(getattr(self, "_ac_node_id_lookup_pos", ()), dtype=np.int64)
                if lookup_ids.size and lookup_pos.size:
                    pos = np.searchsorted(lookup_ids, observed_node_idx)
                    in_range = pos < lookup_ids.size
                    if np.any(in_range):
                        idx = np.flatnonzero(in_range)
                        matched = lookup_ids[pos[idx].astype(np.intp, copy=False)] == observed_node_idx[idx]
                        if np.any(matched):
                            solver_pos = lookup_pos[pos[idx[matched]].astype(np.intp, copy=False)]
                            valid_solver = (solver_pos >= 0) & (solver_pos < covered_voltage_pos.size)
                            if np.any(valid_solver):
                                covered_voltage_pos[solver_pos[valid_solver].astype(np.intp, copy=False)] = True
        if not np.any(covered_voltage_pos):
            self._real_voltage_observed_solver_pos_mask_cache = (cache_key, covered_voltage_pos)
            return covered_voltage_pos
        component_by_pos = getattr(self, "zero_tie_component_by_pos", None)
        component_offsets = getattr(self, "zero_tie_component_offsets", None)
        if component_by_pos is not None and component_offsets is not None and covered_voltage_pos.size:
            component_by_pos = np.asarray(component_by_pos, dtype=np.int64)
            component_count = max(0, int(np.asarray(component_offsets, dtype=np.int64).size) - 1)
            valid_component = (
                component_count > 0
                and component_by_pos.size == covered_voltage_pos.size
                and np.all((component_by_pos >= 0) & (component_by_pos < component_count))
            )
            if valid_component:
                component_observed = np.zeros(component_count, dtype=bool)
                observed_pos = np.flatnonzero(covered_voltage_pos).astype(np.int64, copy=False)
                if observed_pos.size:
                    component_observed[component_by_pos[observed_pos.astype(np.intp, copy=False)].astype(np.intp, copy=False)] = True
                    covered_voltage_pos = component_observed[component_by_pos.astype(np.intp, copy=False)]
        self._real_voltage_observed_solver_pos_mask_cache = (cache_key, covered_voltage_pos)
        return covered_voltage_pos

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

        gen, gen_topology, gen_rows = self._ppc_sorted_alive_rows_for(ppc, "gen", "gen", GEN_COLS["idx"])
        gen_voltage = self._ppc_device_node_voltage_values(ppc, gen_topology, gen_rows)
        gen_p, gen_q = self._ppc_generator_pseudo_power_arrays(ppc, gen_rows)
        gen_plan_pos = self._plan_pos_for_ppc_rows(DEVICE_TYPE_ACGenerator, gen_rows, gen.shape[0])
        gen_node_pos = (
            np.asarray(gen_topology.node_pos, dtype=np.int32)[gen_rows.astype(np.intp, copy=False)]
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
            np.asarray(load_topology.node_pos, dtype=np.int32)[load_rows.astype(np.intp, copy=False)]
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
            acac_plan_pos = np.arange(acac_count, dtype=np.int64)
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

        return ObservabilityResult(
            observable=True,
            rank=n_state,
            state_count=n_state,
            measurement_count=measurement_count,
            deficiency=0,
            singular_values=np.array([], dtype=np.float64),
            weak_states=[],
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
            existing_keys = self._active_measurement_keys_ref()
            added = 0
            refreshed = False
            measurement_count_before = len(self.measurements)
            base_table_before = _measurement_table_from_measurements(self.measurements)
            remaining = batch_limit
            for state_idx, _score in observability.weak_states:
                if added >= remaining:
                    break
                next_idx, added_count = self._append_targeted_observability_pseudo(
                    next_idx,
                    state_idx,
                    existing_keys,
                    remaining - added,
                )
                added += added_count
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
                plan_tables = self._active_measurement_plan_tables()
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
                        H_v = H_obs.tocsr()[v_rows, self.n_angle : self.base_switch_re]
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
                    existing_keys = self._active_measurement_keys_ref()
                    measurement_count_before = len(self.measurements)
                    base_table_before = _measurement_table_from_measurements(self.measurements)
                    added_anchor = 0
                    for state_idx in unanchored_v_cols:
                        if added_anchor >= budget:
                            break
                        next_idx, cnt = self._append_targeted_observability_pseudo(
                            next_idx,
                            int(state_idx),
                            existing_keys,
                            budget - added_anchor,
                        )
                        added_anchor += cnt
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
            except Exception:
                pass
        if observability is not None:
            self._initial_observability_cache = observability
        return total_added

    def _add_weak_direction_observability_pseudo_measurements(
        self,
        observability: ObservabilityResult,
        max_add: int,
        refresh: bool = True,
    ) -> int:
        """Add the candidate pseudo rows that best observe the current weak direction."""
        if max_add <= 0:
            return 0
        candidates = self._observability_pseudo_candidate_measurements()
        if not candidates:
            return 0
        selected_rows = self._select_weak_direction_pseudo_candidates(observability, candidates, max_add)
        if selected_rows.size == 0:
            return 0
        next_idx = self._next_measurement_idx()
        base_table_before = _measurement_table_from_measurements(self.measurements)
        measurement_count_before = int(base_table_before.idx.size)
        candidate_table = getattr(candidates, "table", None)
        if candidate_table is None:
            return 0
        selected_table = measurement_table_take(candidate_table, selected_rows)
        selected_count = int(selected_table.idx.size)
        selected_table.idx = np.arange(next_idx, next_idx + selected_count, dtype=np.int64)
        self._append_pseudo_measurement_table(selected_table)
        if refresh:
            refreshed = self._incremental_update_active_measurement_indexes(
                MeasurementTableView(selected_table, normalized=True),
                source_row_start=measurement_count_before,
                master_table=base_table_before,
            )
            if not refreshed:
                self._refresh_active_measurement_indexes()
        return selected_count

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
            acac_plan_pos = np.arange(acac_rows.size, dtype=np.int64)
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

    def _select_weak_direction_pseudo_candidates(
        self,
        observability: ObservabilityResult,
        candidates: Sequence[Measurement],
        max_add: int,
    ) -> np.ndarray:
        if max_add <= 0 or not candidates:
            return np.asarray([], dtype=np.int64)
        candidate_count = int(len(candidates))
        x = self.initial_state()
        cache = self._observability_matrix_cache_for(observability, None, x)
        H = cache.get("H") if cache is not None else self.jacobian_sparse(x, None)
        direction = observability_weak_direction(H, self.n_state, observability.weak_states)
        if direction.size != self.n_state or not np.any(direction):
            return np.arange(min(int(max_add), candidate_count), dtype=np.int64)
        cache = getattr(self, "_weak_direction_candidate_jacobian_cache", None)
        table = getattr(candidates, "table", None)
        cache_key = (id(candidates), id(table), len(candidates), self.n_state)
        if cache is not None and cache.get("key") == cache_key and cache.get("candidates") is candidates:
            candidate_h = cache["H"]
        else:
            start = time.perf_counter() if self.profile_enabled else None
            candidate_h = self.jacobian_sparse(x, candidates)
            if start is not None:
                self._record_profile_time("init.weak_direction_candidate_jacobian", time.perf_counter() - start)
            self._weak_direction_candidate_jacobian_cache = {
                "key": cache_key,
                "candidates": candidates,
                "H": candidate_h,
            }
        start = time.perf_counter() if self.profile_enabled else None
        scores = np.abs(candidate_h @ direction)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if start is not None:
            self._record_profile_time("init.weak_direction_candidate_scores", time.perf_counter() - start)
        if scores.size != len(candidates) or not np.any(scores > 0.0):
            return np.arange(min(int(max_add), candidate_count), dtype=np.int64)
        positive = np.flatnonzero(scores > 0.0)
        if positive.size > max_add:
            top = positive[np.argpartition(-scores[positive], max_add - 1)[:max_add]]
            order = top[np.argsort(-scores[top], kind="stable")]
        else:
            order = positive[np.argsort(-scores[positive], kind="stable")]
        selected = np.asarray(order[:max_add], dtype=np.int64)
        if selected.size:
            return selected
        return np.arange(min(int(max_add), candidate_count), dtype=np.int64)

    def _rank_restoring_candidate_measurements(self) -> MeasurementTableView:
        """Build low-weight candidates from invalid real device rows, excluding node V and angles."""
        table = _measurement_table_from_measurements(self.measurements)
        device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
        meas_type_code = getattr(table, "meas_type_code", None)
        if meas_type_code is None or np.asarray(meas_type_code).size != int(table.idx.size):
            warnings.warn(
                "AC SE rank-restoring candidates require meas_type_code; string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            meas_type_code = np.zeros(int(table.idx.size), dtype=np.int16)
            table.meas_type_code = meas_type_code
        else:
            meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
        device_pos = getattr(table, "device_pos", None)
        if device_pos is None or np.asarray(device_pos).size != int(table.idx.size):
            warnings.warn(
                "AC SE rank-restoring candidates require measurement device_pos; "
                "name-based index rebuild is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            empty_table = self._pseudo_measurement_table(
                (),
                (),
                (),
                (),
                (),
                self.pseudo_measurement_weight_pq,
            )
            return MeasurementTableView(empty_table, normalized=True)
        else:
            device_pos = np.asarray(device_pos, dtype=np.int64)
        existing_key_array = self._active_measurement_key_array_ref()
        next_idx = self._next_measurement_idx()
        invalid_rows = np.flatnonzero(
            (~np.asarray(table.valid, dtype=bool))
            & (np.asarray(table.weight, dtype=np.float64) > 0.0)
        )
        if invalid_rows.size == 0:
            empty_table = self._pseudo_measurement_table(
                (),
                (),
                (),
                (),
                (),
                self.pseudo_measurement_weight_pq,
            )
            return MeasurementTableView(empty_table, normalized=True)
        available, scale, _from_pos, _to_pos = self._measurement_scale_for_codes(
            device_type_code[invalid_rows],
            device_pos[invalid_rows],
            meas_type_code[invalid_rows],
        )
        candidate_mask = (device_pos[invalid_rows] >= 0) & np.asarray(available, dtype=bool)
        candidate_mask &= meas_type_code[invalid_rows] != MEAS_TYPE_AC_ANGLE_IGNORED
        candidate_mask &= ~(
            (device_type_code[invalid_rows] == DEVICE_TYPE_ACNode)
            & (meas_type_code[invalid_rows] == MEAS_TYPE_V)
        )
        candidate_rows = invalid_rows[candidate_mask]
        if candidate_rows.size == 0:
            empty_table = self._pseudo_measurement_table(
                (),
                (),
                (),
                (),
                (),
                self.pseudo_measurement_weight_pq,
            )
            return MeasurementTableView(empty_table, normalized=True)
        keys = self._active_measurement_key_array(
            device_type_code[candidate_rows].astype(np.int64, copy=False),
            device_pos[candidate_rows].astype(np.int64, copy=False),
            meas_type_code[candidate_rows].astype(np.int64, copy=False),
        )
        keep = np.ones(candidate_rows.size, dtype=bool)
        if existing_key_array.size:
            keep &= ~self._active_measurement_key_membership(keys)
        if keys.size:
            _unique_keys, first_pos = np.unique(keys, return_index=True)
            first_mask = np.zeros(keys.size, dtype=bool)
            first_mask[first_pos.astype(np.intp, copy=False)] = True
            keep &= first_mask
        rows = candidate_rows[keep].astype(np.int64, copy=False)
        if rows.size == 0:
            empty_table = self._pseudo_measurement_table(
                (),
                (),
                (),
                (),
                (),
                self.pseudo_measurement_weight_pq,
            )
            return MeasurementTableView(empty_table, normalized=True)
        scale_rows = scale[candidate_mask][keep]
        values = np.divide(
            np.asarray(table.value, dtype=np.float64)[rows],
            scale_rows,
            out=np.zeros(rows.size, dtype=np.float64),
            where=np.abs(scale_rows) > 1e-12,
        )
        names = np.asarray([], dtype=object)
        device_types = np.asarray([], dtype=object)
        device_names = np.asarray([], dtype=object)
        meas_types = np.asarray([], dtype=object)
        candidate_table = self._pseudo_measurement_table(
            names,
            device_types,
            device_names,
            meas_types,
            values,
            self.pseudo_measurement_weight_pq,
            idx_start=next_idx,
            device_type_codes=device_type_code[rows],
            meas_type_codes=meas_type_code[rows],
            device_positions=device_pos[rows],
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

        matching = sp_maximum_bipartite_matching(combined_h, perm_type="row")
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

    def _add_structural_rank_restoring_pseudo_measurements(self, max_add: int) -> int:
        """Add only invalid real-measurement candidates that improve structural observability."""
        candidates = self._rank_restoring_candidate_measurements()
        selected_indices = self._rank_restoring_candidate_indices(candidates, max_add)
        if selected_indices.size == 0:
            return 0
        next_idx = self._next_measurement_idx()
        base_table_before = _measurement_table_from_measurements(self.measurements)
        measurement_count_before = int(base_table_before.idx.size)
        candidate_table = getattr(candidates, "table", None)
        if candidate_table is None:
            return 0
        selected_rows = np.asarray(selected_indices, dtype=np.int64)
        selected_table = measurement_table_take(candidate_table, selected_rows)
        selected_count = int(selected_table.idx.size)
        selected_table.idx = np.arange(next_idx, next_idx + selected_count, dtype=np.int64)
        self._append_pseudo_measurement_table(selected_table)
        refreshed = self._incremental_update_active_measurement_indexes(
            MeasurementTableView(selected_table, normalized=True),
            source_row_start=measurement_count_before,
            master_table=base_table_before,
        )
        if not refreshed:
            self._refresh_active_measurement_indexes()
        return selected_count

    def _append_targeted_observability_pseudo(
        self,
        next_idx: int,
        state_idx: int,
        existing_keys: set,
        max_add_or_unused,
        max_add: Optional[int] = None,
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
            return float(values[cols["p"]] or 0.0), float(values[cols["q"]] or 0.0)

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
        return next_idx, 0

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
        base_pos = np.asarray(getattr(self, "_real_voltage_sample_pos", np.empty(0, dtype=np.int32)), dtype=np.int64)
        base_val = np.asarray(getattr(self, "_real_voltage_sample_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        extra_pos = np.asarray(getattr(self, "_extra_voltage_sample_pos", np.empty(0, dtype=np.int32)), dtype=np.int64)
        extra_val = np.asarray(getattr(self, "_extra_voltage_sample_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        pos_parts = []
        val_parts = []
        if base_pos.size and base_val.size == base_pos.size:
            pos_parts.append(base_pos)
            val_parts.append(base_val)
        if extra_pos.size and extra_val.size == extra_pos.size:
            pos_parts.append(extra_pos)
            val_parts.append(extra_val)
        # 若断路器/开关/零阻抗支路两端分属不同拓扑母线，将其电压量测同时计入对端母线
        dual_src = np.asarray(getattr(self, "_dual_tie_voltage_src_pos", np.empty(0, dtype=np.int32)), dtype=np.int64)
        dual_oth = np.asarray(getattr(self, "_dual_tie_voltage_oth_pos", np.empty(0, dtype=np.int32)), dtype=np.int64)
        dual_val = np.asarray(getattr(self, "_dual_tie_voltage_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        if dual_src.size and dual_oth.size == dual_src.size and dual_val.size == dual_src.size:
            comp_arr = np.asarray(component_by_pos, dtype=np.int64)
            valid_d = (dual_src >= 0) & (dual_src < comp_arr.size) & (dual_oth >= 0) & (dual_oth < comp_arr.size)
            if np.any(valid_d):
                diff_comp = comp_arr[dual_src[valid_d]] != comp_arr[dual_oth[valid_d]]
                if np.any(diff_comp):
                    pos_parts.append(dual_oth[valid_d][diff_comp])
                    val_parts.append(dual_val[valid_d][diff_comp])
        if not pos_parts:
            return {}
        sample_pos = pos_parts[0] if len(pos_parts) == 1 else np.concatenate(pos_parts)
        sample_val = val_parts[0] if len(val_parts) == 1 else np.concatenate(val_parts)
        return select_island_fixed_voltage_reference_buses(
            sample_pos,
            sample_val,
            component_by_pos,
            n_components,
            np.asarray(getattr(self, "_ac_node_island_pos", np.empty(0, dtype=np.int32)), dtype=np.int64),
            island_alive_mask=np.asarray(getattr(self, "_ac_island_alive_mask", np.empty(0, dtype=bool)), dtype=bool),
            node_degree=np.asarray(getattr(self, "node_degree_array", np.empty(0, dtype=np.int32)), dtype=np.int64),
            node_ids=np.asarray(getattr(self, "_ac_node_ids", np.empty(0, dtype=np.int64)), dtype=np.int64),
            voltage_min=float(getattr(self, "voltage_min", self.voltage_floor)),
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
            stamp_mask = (
                (control_type == SHUNT_B)
                | (control_type == SHUNT_Z)
                | (np.abs(g_set) > 0.0)
            )
            y_values = g_set[stamp_mask] + 1j * b_set[stamp_mask]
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
        return self._pack_state(self.file_theta, self.file_voltage, rebase_angles=True)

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
        if NATIVE_COMPLEX_VOLTAGE is not None and theta.size >= 1024:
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
        zero_current_pos = np.full(zero_branch.shape[0], -1, dtype=np.int32)
        break_current_pos = np.full(breaker.shape[0], -1, dtype=np.int32)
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
        if zero_rows.size:
            zero_current_pos[zero_rows.astype(np.intp, copy=False)] = np.arange(zero_rows.size, dtype=np.int32)
        if break_rows.size:
            break_current_pos[break_rows.astype(np.intp, copy=False)] = (
                zero_rows.size + np.arange(break_rows.size, dtype=np.int32)
            )
        self._ac_zero_branch_current_pos_by_ppc_row = zero_current_pos
        self._ac_break_current_pos_by_ppc_row = break_current_pos
        self._ac_zero_current_names = np.concatenate((zero_names, break_names)).astype(object, copy=False)
        self._ac_zero_current_kind_code = np.concatenate(
            (
                np.zeros(zero_rows.size, dtype=np.int8),
                np.ones(break_rows.size, dtype=np.int8),
            )
        )
        self._ac_zero_current_i = np.concatenate((zero_i, break_i)).astype(np.int32, copy=False)
        self._ac_zero_current_j = np.concatenate((zero_j, break_j)).astype(np.int32, copy=False)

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
        if branch_rows.size:
            yff, yft, ytf, ytt = matpower_branch_stamp_vectorized(
                branch_table[:, BRANCH_COLS["r"]],
                branch_table[:, BRANCH_COLS["x"]],
                branch_table[:, BRANCH_COLS["b"]],
            )
        else:
            yff = yft = ytf = ytt = np.asarray([], dtype=np.complex128)
        self._ac_branch_plan_i = branch_i_pos[branch_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._ac_branch_plan_j = branch_j_pos[branch_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._ac_branch_plan_yff = np.asarray(yff, dtype=np.complex128)
        self._ac_branch_plan_yft = np.asarray(yft, dtype=np.complex128)
        self._ac_branch_plan_ytf = np.asarray(ytf, dtype=np.complex128)
        self._ac_branch_plan_ytt = np.asarray(ytt, dtype=np.complex128)

        transformer = np.asarray(ppc["transformer"], dtype=np.float64)
        transformer_rows, transformer_i_pos, transformer_j_pos = terminal_alive_rows("transformer")
        transformer_table = transformer[transformer_rows.astype(np.intp, copy=False)] if transformer_rows.size else transformer[:0]
        if transformer_rows.size:
            yff, yft, ytf, ytt = matpower_transformer_stamp_vectorized(
                transformer_table[:, TRANSFORMER_COLS["r"]],
                transformer_table[:, TRANSFORMER_COLS["x"]],
                transformer_table[:, TRANSFORMER_COLS["gt"]],
                transformer_table[:, TRANSFORMER_COLS["bt"]],
                transformer_table[:, TRANSFORMER_COLS["tap"]],
                transformer_table[:, TRANSFORMER_COLS["shift"]],
            )
        else:
            yff = yft = ytf = ytt = np.asarray([], dtype=np.complex128)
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
            i_pos = bus_solver_pos[i_bus[three_rows].astype(np.intp, copy=False)]
            j_pos = bus_solver_pos[j_bus[three_rows].astype(np.intp, copy=False)]
            k_pos = bus_solver_pos[k_bus[three_rows].astype(np.intp, copy=False)]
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
            )
        else:
            three_rows = np.asarray([], dtype=np.int64)
            i_pos = j_pos = k_pos = np.asarray([], dtype=np.int32)
            y3 = np.zeros((0, 3, 3), dtype=np.complex128)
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
        self._ac_zero_branch_plan_i = zero_i
        self._ac_zero_branch_plan_j = zero_j
        self._ac_zero_branch_plan_current_pos = zero_current

        break_rows, break_i, break_j, break_current = zero_current_plan(
            "break",
            "break_name",
            getattr(self, "_ac_break_current_pos_by_ppc_row", np.asarray([], dtype=np.int32)),
        )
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
        self._ac_simple_plan_kind_by_type_code = {
            DEVICE_TYPE_ACNode: _AC_NODE_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACGenerator: _AC_GENERATOR_SIMPLE_MEAS_TYPE_LOOKUP,
            DEVICE_TYPE_ACLoad: _AC_LOAD_MEAS_TYPE_LOOKUP,
        }
        self._ac_generator_plan_kind_by_type_code = {
            DEVICE_TYPE_ACGenerator: _AC_GENERATOR_POWER_MEAS_TYPE_LOOKUP,
        }
        self._ac_acac_plan_kind_by_type_code = {
            DEVICE_TYPE_ACACConverter: _AC_TERMINAL_MEAS_TYPE_LOOKUP,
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

    def _slice_measurement_plan_tables(
        self,
        plan_tables: Dict[str, MeasurementPlanTable],
        keep_rows: np.ndarray,
    ) -> Dict[str, MeasurementPlanTable]:
        """按保留行索引一次性切片量测计划表（供零权重掩码坏数据剔除收尾使用）。"""
        base_plan = self._common_measurement_plan_table(plan_tables)
        keep_idx = np.asarray(keep_rows, dtype=np.int64)
        shrunk_table = measurement_table_take(base_plan.table, keep_idx)
        row = np.arange(keep_idx.size, dtype=np.int64)
        shrunk: Dict[str, MeasurementPlanTable] = {}
        for name, plan in plan_tables.items():
            shrunk[name] = MeasurementPlanTable(
                table=shrunk_table,
                row=row,
                device_type_code=np.asarray(plan.device_type_code, dtype=np.int16)[keep_idx],
                meas_kind=np.asarray(plan.meas_kind, dtype=np.int16)[keep_idx],
                device_pos=np.asarray(plan.device_pos, dtype=np.int64)[keep_idx],
                handled=np.asarray(plan.handled, dtype=bool)[keep_idx],
            )
        return shrunk

    def _shrink_measurement_plan_tables(
        self,
        plan_tables: Dict[str, MeasurementPlanTable],
        removed_pos: int,
    ) -> Dict[str, MeasurementPlanTable]:
        base_plan = self._common_measurement_plan_table(plan_tables)
        n_rows = int(base_plan.row.size)
        pos = int(removed_pos)
        if pos < 0 or pos >= n_rows:
            raise IndexError("bad-data removal row position is out of range")
        keep_rows = np.concatenate(
            (
                np.arange(pos, dtype=np.int64),
                np.arange(pos + 1, n_rows, dtype=np.int64),
            )
        )
        shrunk_table = measurement_table_take(base_plan.table, keep_rows)
        row = np.arange(keep_rows.size, dtype=np.int64)
        shrunk: Dict[str, MeasurementPlanTable] = {}
        for name, plan in plan_tables.items():
            shrunk[name] = MeasurementPlanTable(
                table=shrunk_table,
                row=row,
                device_type_code=np.asarray(plan.device_type_code, dtype=np.int16)[keep_rows],
                meas_kind=np.asarray(plan.meas_kind, dtype=np.int16)[keep_rows],
                device_pos=np.asarray(plan.device_pos, dtype=np.int64)[keep_rows],
                handled=np.asarray(plan.handled, dtype=bool)[keep_rows],
            )
        return shrunk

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
            }

        def build_device_rows(device_code, device_pos, i_array, j_array, yff, yft, ytf, ytt):
            rows = row[(code == device_code) & handled_mask]
            pos = device_pos[rows]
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
                NATIVE_EVAL_AC_BRANCH_POWER_VALUES is not None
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
            return {
                "handled_mask": handled_mask,
                "voltage_rows": empty_i,
                "voltage_pos": empty_i,
                "power_rows": empty_i,
                "power_is_p": empty_b,
                "power_pos": empty_i,
                "power_current_idx": empty_i,
                "power_sign": empty_f,
                "current_rows": empty_i,
                "current_idx": empty_i,
            }

        def build_device_rows(device_code, i_array, j_array, current_pos_array):
            rows = row[(code == device_code) & handled_mask]
            pos = plan_table.device_pos[rows]
            row_kind = kind[rows]
            i = i_array[pos]
            j = j_array[pos]
            current_pos = current_pos_array[pos]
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
                "current_rows": self._concat_plan_arrays((rows[i_from], rows[i_to]), np.int64),
                "current_idx": self._concat_plan_arrays((current_pos[i_from], current_pos[i_to]), np.int64),
                "i": i,
                "j": j,
                "kind": row_kind,
            }

        zero_plan = build_device_rows(
            DEVICE_TYPE_ACZeroBranch,
            self._ac_zero_branch_plan_i,
            self._ac_zero_branch_plan_j,
            self._ac_zero_branch_plan_current_pos,
        )
        break_plan = build_device_rows(
            DEVICE_TYPE_ACBreak,
            self._ac_break_plan_i,
            self._ac_break_plan_j,
            self._ac_break_plan_current_pos,
        )
        return {
            "handled_mask": handled_mask,
            "voltage_rows": self._concat_plan_arrays((zero_plan["voltage_rows"], break_plan["voltage_rows"]), np.int64),
            "voltage_pos": self._concat_plan_arrays((zero_plan["voltage_pos"], break_plan["voltage_pos"]), np.int64),
            "power_rows": self._concat_plan_arrays((zero_plan["power_rows"], break_plan["power_rows"]), np.int64),
            "power_is_p": self._concat_plan_arrays((zero_plan["power_is_p"], break_plan["power_is_p"]), bool),
            "power_pos": self._concat_plan_arrays((zero_plan["power_pos"], break_plan["power_pos"]), np.int64),
            "power_current_idx": self._concat_plan_arrays(
                (zero_plan["power_current_idx"], break_plan["power_current_idx"]),
                np.int64,
            ),
            "power_sign": self._concat_plan_arrays((zero_plan["power_sign"], break_plan["power_sign"]), np.float64),
            "current_rows": self._concat_plan_arrays((zero_plan["current_rows"], break_plan["current_rows"]), np.int64),
            "current_idx": self._concat_plan_arrays((zero_plan["current_idx"], break_plan["current_idx"]), np.int64),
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
        """Batch-evaluate ACZeroBranch/ACBreak P/Q/V/I measurements."""
        rows = plan["voltage_rows"]
        if rows.size:
            values[rows] = voltage[plan["voltage_pos"]]

        rows = plan["power_rows"]
        if rows.size:
            pos = plan["power_pos"]
            current = plan["power_sign"] * switch_current[plan["power_current_idx"]]
            power = voltage_complex[pos] * np.conj(current)
            values[rows] = np.where(plan["power_is_p"], power.real, power.imag)

        rows = plan["current_rows"]
        if rows.size:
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
        """Batch-fill ACZeroBranch/ACBreak Jacobian rows from explicit current states."""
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
            power = voltage_complex[pos] * np.conj(sign * current)
            is_p = plan["power_is_p"]

            dtheta = 1j * power
            dvoltage = np.zeros(rows.size, dtype=np.complex128)
            valid_voltage = np.abs(voltage[pos]) > 1e-12
            dvoltage[valid_voltage] = power[valid_voltage] / voltage[pos][valid_voltage]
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
            current = switch_current[plan["current_idx"]]
            current_abs = np.abs(current)
            valid_current = current_abs > 1e-12
            dcurrent_re = np.zeros(rows.size, dtype=np.float64)
            dcurrent_im = np.zeros(rows.size, dtype=np.float64)
            dcurrent_re[valid_current] = current.real[valid_current] / current_abs[valid_current]
            dcurrent_im[valid_current] = current.imag[valid_current] / current_abs[valid_current]
            current_idx = plan["current_idx"]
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
            inv_v_all = 1.0 / np.maximum(voltage, max(float(self.min_current_voltage), 1e-12))
            v_own = voltage_complex[own]
            v_other = voltage_complex[other]
            exp_own = v_own * inv_v_all[own]
            exp_other = v_other * inv_v_all[other]
            current = y_self * v_own + y_mutual * v_other
            if has_third:
                third = plan["current_third"]
                y_third = plan["current_y_third"]
                v_third = voltage_complex[third]
                exp_third = v_third * inv_v_all[third]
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
            own_angle_cols = plan["current_own_angle_cols"]
            other_angle_cols = plan["current_other_angle_cols"]
            own_voltage_cols = plan["current_own_voltage_cols"]
            other_voltage_cols = plan["current_other_voltage_cols"]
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
        load_rows = load_rows_all[load_state]
        load_device_pos = load_plan_pos[load_state]
        return {
            "handled_mask": handled,
            "scalar_rows": scalar_rows,
            "scalar_cols": scalar_cols,
            "scalar_values": scalar_values,
            "value_voltage_rows": value_voltage_rows,
            "value_voltage_pos": value_voltage_pos,
            "load_rows": self._int_array(load_rows),
            "load_pos": self._ac_load_plan_node_pos[load_device_pos],
            "load_index": self._ac_load_plan_index[load_device_pos],
            "load_kind": self._int_array(load_kind_all[load_state]),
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
                s_smooth = np.hypot(s_abs, 1e-7)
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
        if rows.size:
            p_mask = kind == MEAS_TYPE_P_BALANCE
            q_mask = kind == MEAS_TYPE_Q_BALANCE
            p_row_by_pos[pos[p_mask]] = rows[p_mask].astype(np.int32, copy=False)
            q_row_by_pos[pos[q_mask]] = rows[q_mask].astype(np.int32, copy=False)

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
            }
        device_pos = plan_table.device_pos[rows]
        return {
            "handled_mask": np.asarray(plan_table.handled, dtype=bool).copy(),
            "value_rows": self._int_array(rows),
            "value_kind": self._int_array(plan_table.meas_kind[rows]),
            "from_pos": self._ac_acac_plan_i[device_pos],
            "to_pos": self._ac_acac_plan_j[device_pos],
            "value_index": self._ac_acac_plan_index[device_pos],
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
            # 低电流/零功率点与 ACBranch/ACTransformer 保持一致，采用双曲平滑避免 s_abs<=1e-12 处雅可比突变断崖
            s_smooth = np.hypot(s_abs, 1e-7)
            valid = np.abs(vm) > self.min_current_voltage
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
                np.divide(-s_smooth, vm * vm, out=np.zeros_like(s_smooth), where=valid),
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
                if obs_cache is not None:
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
        if active_vectorized:
            return H.to_csr() if sparse else H
        vectorized_rows = (
            vectorized_branch_rows
            | vectorized_simple_rows
            | vectorized_zero_rows
            | vectorized_generator_rows
            | vectorized_acac_rows
            | vectorized_balance_rows
        )
        if vectorized_rows.all():
            return H.to_csr() if sparse else H
        unhandled = np.flatnonzero(~vectorized_rows)
        warnings.warn(
            f"Skipped {int(unhandled.size)} unhandled AC SE Jacobian rows; string fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )
        return H.to_csr() if sparse else H

    def jacobian_sparse(self, x: np.ndarray, measurements: Optional[object] = None):
        """Assemble the WLS measurement Jacobian directly as sparse CSR triplets."""
        return self._assemble_jacobian(x, measurements, sparse=True)

    def jacobian(self, x: np.ndarray, measurements: Optional[object] = None) -> np.ndarray:
        """返回稠密量测雅可比矩阵（与 DC/Hybrid SE 接口保持一致）。"""
        H = self.jacobian_sparse(x, measurements)
        return H.toarray() if hasattr(H, "toarray") else np.asarray(H, dtype=np.float64)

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
                sw_cidx = np.asarray(zc_plan["current_idx"], dtype=np.int64)
                sw_spec = (
                    map_rows(zc_plan["current_rows"]),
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

        # 两级无量纲锥尖门控：前 3 步无回溯/阻尼时仅拦截极端高权强锥尖（rho>=0.85 且 curv>10），
        # 既保证极端锥尖首步不飞出真极小盆地，又在无噪/正常大网平启动中实现零冗余符号重分解。
        reg_min_rel = 0.50 if include_regular_ac_curv else 0.85
        reg_min_curv = 1e-2 if include_regular_ac_curv else 10.0
        reg_light_gate = 0.05 if include_regular_ac_curv else 0.0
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
        return sp_hstack(parts, format="csc"), True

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
        if matrix_is_empty(H):
            return ObservabilityResult(False, 0, self.n_state, 0, self.n_state, np.array([]), [])

        if (
            normal_matrix is None
            and normal_factor_diag is None
            and issparse(H)
            and int(H.shape[0]) >= int(self.n_state)
        ):
            structural_rank = sparse_structural_rank(H)
            # 平启动 |I|=0 / |S|=0 导致交流电流量测雅可比假性零行时，用确定性微小非零探测点复核结构秩
            if (
                structural_rank < self.n_state
                and not external_H
                and self._has_active_ac_current_measurements(measurement_plan_tables)
            ):
                x_probe = self._perturbed_observability_probe_state(x)
                H_probe = self.jacobian_sparse(x_probe, measurement_plan_tables)
                probe_rank = sparse_structural_rank(H_probe) if issparse(H_probe) else 0
                if probe_rank > structural_rank:
                    H = H_probe
                    cache_x = x_probe
                    structural_rank = probe_rank
            if structural_rank == self.n_state:
                unanchored_angles = unanchored_angle_state_indices(H, self.angle_col[self.angle_col >= 0])
                if not unanchored_angles:
                    result = ObservabilityResult(
                        observable=True,
                        rank=self.n_state,
                        state_count=self.n_state,
                        measurement_count=measurement_count,
                        deficiency=0,
                        singular_values=np.array([], dtype=np.float64),
                        weak_states=[],
                    )
                    if default_active_request:
                        self._initial_observability_cache = result
                    self._cache_observability_matrix(result, cache_x, measurement_plan_tables, H)
                    return result

        rank, deficiency, s, weak_states = observability_rank_details(
            H,
            self.n_state,
            normal_matrix=normal_matrix,
            normal_factor_diag=normal_factor_diag,
        )
        if deficiency > 0 and self._has_structural_observability_certificate(H):
            rank = self.n_state
            deficiency = 0
            weak_states = []
        result = ObservabilityResult(
            observable=rank == self.n_state,
            rank=rank,
            state_count=self.n_state,
            measurement_count=measurement_count,
            deficiency=max(0, deficiency),
            singular_values=s,
            weak_states=weak_states,
        )
        if default_active_request:
            self._initial_observability_cache = result
        self._cache_observability_matrix(result, cache_x, measurement_plan_tables, H)
        return result

    def _has_structural_observability_certificate(self, H) -> bool:
        """Certify large sparse AC cases when numeric LU is conservative but structure is anchored."""
        rank = sparse_structural_rank(H)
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

        x = self.initial_state() if x0 is None else x0.copy()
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
        va_max_correction = np.inf
        objective = np.inf
        iteration = 0
        H = None
        gain = None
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
        force_lm_damping = 0.0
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
                (~measurement_table_bad_data_protected_mask(coarse_table))
                & (weight > 0.0)
            )

        v_min_bound = float(self.voltage_min)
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
            """检查交流节点电压标幺值与相角是否超出物理允许范围。"""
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
                        measurement_table_bad_data_protected_mask(ac_tbl_init)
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
        box_pin_cache: Dict = {}
        curv_aat_solver: Optional[CholmodAAtNormalEquationSolver] = None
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
        ac_bdr_non_prot = (
            ~measurement_table_bad_data_protected_mask(cur_tbl_nf)
            if (has_valid_tbl_nf and (_skip_terminal_alm or coarse_lb_sq is not None))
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
        if has_valid_tbl_nf and weight.size > 0 and float(np.max(weight)) >= 1.0e6:
            _cm_ac = (
                (np.asarray(cur_tbl_nf.device_type_code, dtype=np.int16) == DEVICE_TYPE_ACPowerBalance)
                & (weight >= 1.0e6)
            )
            if np.any(_cm_ac) and not np.all(_cm_ac):
                ac_constraint_col_mask = _cm_ac
        boundary_proj_streak = 0
        lm_guard_streak = 0
        frozen_fail_count = 0
        noise_floor_streak = 0
        limit_cycle_streak = 0
        bdr_inexact_streak = 0
        bdr_inexact_stopped = False
        curv_stall_streak = 0
        curv_stall_exited = False
        micro_damp_full_streak = 0
        micro_damp_resets = 0
        obj_window_ac: List[float] = []
        normal_operand = None
        gain = None
        prev_accepted_dx: Optional[np.ndarray] = None
        damped_flip_streak = 0

        eff_iter_limit = (
            min(iteration_limit, max(1, int(_max_iter_cap)))
            if _max_iter_cap is not None
            else iteration_limit
        )
        step_damping = 0.0
        for iteration in range(1, eff_iter_limit + 1):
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
                rhs_wb = np.asarray(_woodbury_prev_H.T @ (weight * residual), dtype=np.float64).ravel()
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
                rhs_wb = np.asarray(H.T @ (weight * residual), dtype=np.float64).ravel()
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
                        prev_max_correction < (5e-2 if self.n_state >= 5000 else 2e-2)
                        and last_factor_x_disp < (0.15 if self.n_state >= 5000 else 0.10)
                        and frozen_steps < (4 if self.n_state >= 5000 else 3)
                    )
                    or local_warm_frozen
                )
            ):
                start = time.perf_counter() if self.profile_enabled else None
                rhs_try = np.asarray(H.T @ (weight * residual), dtype=np.float64).ravel()
                dx_try = normal_solver.last_linear_factor(rhs_try)
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                if dx_try is not None and (dx_try.size == 0 or np.all(np.isfinite(dx_try))):
                    corr_try = float(np.max(np.abs(dx_try))) if dx_try.size else 0.0
                    shrink_gate = 0.35 if (local_warm_frozen and prev_max_correction >= 2e-2) else 0.45
                    if corr_try < self.tol or corr_try <= shrink_gate * prev_max_correction:
                        dx = dx_try
                        max_correction = corr_try
                        used_frozen_step = True
                        frozen_steps += 1
                        last_factor_x_disp += corr_try

            if not used_frozen_step:
                if iteration == 1 and cached_initial_H is not None:
                    H = cached_initial_H
                    cached_initial_H = None
                else:
                    start = time.perf_counter() if self.profile_enabled else None
                    H = self.jacobian_sparse(x, measurement_plan_tables)
                    if start is not None:
                        self._record_profile_time("solve.jacobian", time.perf_counter() - start)
                if normal_assembly_plan is not None and not normal_assembly_plan.matches(H):
                    normal_assembly_plan = None
                    if active_measurement_run:
                        self._active_normal_assembly_plan = None
                    if observability_cache is not None:
                        observability_cache["normal_assembly_plan"] = None
                if lower_normal_plan is not None and (
                    not issparse(H)
                    or tuple(H.shape) != lower_normal_plan.shape
                    or int(H.nnz) != int(lower_normal_plan.h_indices.size)
                ):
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
                                solve_operand = sp_hstack([solve_operand, V_curv], format="csc")
                            elif solve_gain is not None:
                                curv_term = V_curv @ V_curv.T
                                solve_gain = (solve_gain + curv_term).tocsc() if issparse(solve_gain) else (solve_gain + curv_term.toarray())
                            used_sw_curv = True
                    dx_pin, pin_ok = solve_box_pinned_normal_equations(
                        solve_operand,
                        solve_gain,
                        rhs,
                        pinned_cols,
                        damping=step_damping,
                        solver_cache=box_pin_cache,
                    )
                    if pin_ok and step_damping == 0.0 and _dx_needs_lm_guard(dx_pin, strict_step=True):
                        for beta_try in tr_ctrl.lm_guard_damping_ladder():
                            dx_lm, lm_ok = solve_box_pinned_normal_equations(
                                solve_operand,
                                solve_gain,
                                rhs,
                                pinned_cols,
                                damping=beta_try,
                                solver_cache=box_pin_cache,
                            )
                            if lm_ok:
                                dx_pin = dx_lm
                                step_damping = beta_try
                                used_lm_guard_step = True
                                if not _dx_needs_lm_guard(dx_pin, strict_step=False):
                                    break
                    if not pin_ok:
                        for beta_try in (1e-2, 1e-1, 1.0, 10.0):
                            dx_lm, lm_ok = solve_box_pinned_normal_equations(
                                solve_operand,
                                solve_gain,
                                rhs,
                                pinned_cols,
                                damping=beta_try,
                                solver_cache=box_pin_cache,
                            )
                            if lm_ok:
                                dx_pin = dx_lm
                                pin_ok = True
                                step_damping = beta_try
                                break
                    if pin_ok:
                        dx = dx_pin
                        used_box_pin_step = True
                    else:
                        pinned_cols = np.empty(0, dtype=np.intp)
                if not used_box_pin_step:
                    if normal_operand is not None and aat_solver is not None:
                        solve_operand = normal_operand
                        if has_ac_curv_specs:
                            V_curv, has_sw_curv = self._build_ac_current_curvature_matrix(
                                ac_curv_specs,
                                x,
                                residual,
                                weight,
                                include_regular_ac_curv=allow_reg_ac_curv,
                            )
                            if has_sw_curv and V_curv is not None:
                                solve_operand = sp_hstack([normal_operand, V_curv], format="csc")
                                used_sw_curv = True
                        use_fast_lm_handoff = step_damping == 0.0 and self.n_state >= 500
                        eff_aat_solver = aat_solver
                        if used_sw_curv:
                            if curv_aat_solver is None:
                                curv_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
                            eff_aat_solver = curv_aat_solver
                        eff_cm_ac = ac_constraint_col_mask
                        if eff_cm_ac is not None and int(solve_operand.shape[1]) != int(eff_cm_ac.size):
                            if int(solve_operand.shape[1]) > int(eff_cm_ac.size):
                                eff_cm_ac = np.concatenate(
                                    (
                                        eff_cm_ac,
                                        np.zeros(int(solve_operand.shape[1]) - int(eff_cm_ac.size), dtype=bool),
                                    )
                                )
                            else:
                                eff_cm_ac = None
                        dx, _ = eff_aat_solver.solve(
                            solve_operand,
                            rhs,
                            return_factor_diag=False,
                            damping=step_damping,
                            allow_slow_fallback=not use_fast_lm_handoff,
                            constraint_col_mask=eff_cm_ac,
                        )
                        if step_damping == 0.0:
                            undamped_ok = (
                                (dx.size == 0 or bool(np.all(np.isfinite(dx))))
                                and getattr(eff_aat_solver, "_active_backend", None) in ("pardiso", "cholmod")
                            )
                            last_undamped_spd_failed = not undamped_ok
                        # 若无阻尼牛顿步出现非有限值、显著过冲或将弱盲节点推入低/过电压危险区，提前采用分级 LM 阻尼扶正方向
                        if step_damping == 0.0 and _dx_needs_lm_guard(dx, strict_step=True):
                            for beta_try in tr_ctrl.lm_guard_damping_ladder():
                                dx_lm, _ = eff_aat_solver.solve(
                                    solve_operand,
                                    rhs,
                                    return_factor_diag=False,
                                    damping=beta_try,
                                    allow_slow_fallback=(self.n_state < 500 or beta_try >= 10.0),
                                    constraint_col_mask=eff_cm_ac,
                                )
                                if dx_lm.size == dx.size and np.all(np.isfinite(dx_lm)):
                                    dx = dx_lm
                                    step_damping = beta_try
                                    used_lm_guard_step = True
                                    if not _dx_needs_lm_guard(dx, strict_step=False):
                                        break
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
                factor_is_current_weights = (not used_sw_curv) and (not used_box_pin_step)
                if dx.size and not np.all(np.isfinite(dx)):
                    final_quantities_current = False
                    break
                max_correction = float(np.max(np.abs(dx))) if dx.size else 0.0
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
                        if (aat_solver is not None and not used_box_pin_step)
                        else None
                    )
                    if diag_g is None:
                        diag_g = np.asarray(normal_operand.power(2).sum(axis=1), dtype=np.float64).ravel()
                elif gain is not None:
                    diag_g = np.asarray(gain.diagonal() if issparse(gain) else np.diag(gain), dtype=np.float64).ravel()
                if diag_g is not None and diag_g.size == rhs.size:
                    rhs_kkt = rhs.copy() if pinned_cols.size > 0 else rhs
                    if pinned_cols.size > 0:
                        rhs_kkt[pinned_cols] = 0.0
                    cur_rhs_inf = float(np.max(np.abs(rhs_kkt) / np.maximum(diag_g, 1.0)))
                damped_kkt_ok = cur_rhs_inf <= max(1e-4, 100.0 * self.tol)
            if max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok):
                converged = True
                final_quantities_current = factor_is_current_weights and ((not used_frozen_step) or (last_factor_x_disp <= 5e-2))
                if verbose:
                    _print_iteration(iteration, objective, residual_inf, max_correction, None, True)
                break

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
                max_sw_dx = float(np.max(np.abs(dx[self.base_switch_re : sw_end_dx])))
                if max_sw_dx > 15.0:
                    step_scale = min(step_scale, 15.0 / max_sw_dx)
            if int(dx.size) > sw_end_dx:
                # 显式发荷/并联功率子块对量测与节点功率平衡方程严格线性（二阶导恒为 0），仅设防溢出宽界，避免硬卡大机组无功修正
                max_pq_dx = float(np.max(np.abs(dx[sw_end_dx:])))
                if max_pq_dx > 1.0e4:
                    step_scale = min(step_scale, 1.0e4 / max_pq_dx)
            base_step_scale = step_scale
            accepted_step = None
            used_boundary_proj = False
            added_wall_nodes = False
            nonfinite_candidates = 0
            oob_candidates = 0
            previous_objective = objective
            x_before_step = x
            # 目标函数 J = 0.5 * r^T W r，梯度 grad_J = -H^T W r = -rhs，用于 Armijo 二次插值回溯
            ls_slope = (
                -float(np.dot(rhs, dx))
                if (not used_frozen_step and rhs is not None and rhs.size == dx.size)
                else 0.0
            )
            # Backtracking keeps the weighted objective non-increasing on difficult cases.
            max_ls_trials = 1 if (used_frozen_step and not used_woodbury_step) else 20
            for _ in range(max_ls_trials):
                candidate = x + step_scale * dx
                if _state_out_of_bounds(candidate):
                    oob_candidates += 1
                    # 严禁为避开单个越界节点把全局步长压成贴墙微步空转：最多折半 3 次即尝试投影接入活跃集或切向 LM 阻尼
                    if oob_candidates >= 3:
                        if (
                            boundary_proj_streak < 6
                            and self.base_switch_re > self.n_angle
                        ):
                            proj_scales = (base_step_scale, step_scale) if base_step_scale > step_scale * 1.01 else (step_scale,)
                            for ps in proj_scales:
                                proj_cand = x + ps * dx
                                v_slice = proj_cand[self.n_angle : self.base_switch_re]
                                np.clip(v_slice, v_min_bound + 1e-6, v_max_bound - 1e-6, out=v_slice)
                                if not _state_out_of_bounds(proj_cand):
                                    self.evaluate(proj_cand, measurement_plan_tables, out=cand_z_est)
                                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                                    proj_obj = self._weighted_objective(weight, cand_residual)
                                    if np.isfinite(proj_obj) and proj_obj < objective - max(1e-12, 1e-5 * (abs(objective) + 1.0)):
                                        prev_v_s = x[self.n_angle : self.base_switch_re]
                                        prev_wall = int(np.count_nonzero((prev_v_s <= v_min_bound + 1e-4) | (prev_v_s >= v_max_bound - 1e-4)))
                                        new_wall = int(np.count_nonzero((v_slice <= v_min_bound + 1e-4) | (v_slice >= v_max_bound - 1e-4)))
                                        x = proj_cand
                                        z_est, cand_z_est = cand_z_est, z_est
                                        residual, cand_residual = cand_residual, residual
                                        objective = proj_obj
                                        accepted_step = ps
                                        used_boundary_proj = True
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
                finite_candidate = np.isfinite(candidate_objective)
                if not finite_candidate:
                    nonfinite_candidates += 1
                    if nonfinite_candidates >= 8:
                        break
                    step_scale *= 0.5
                    continue
                nonfinite_candidates = 0
                objective_tol = max(1e-12, 1e-10 * (abs(objective) + 1.0))
                if finite_candidate and candidate_objective <= objective + objective_tol:
                    x = candidate
                    # Swap so the accepted candidate becomes the main buffer.
                    z_est, cand_z_est = cand_z_est, z_est
                    residual, cand_residual = cand_residual, residual
                    objective = candidate_objective
                    accepted_step = step_scale
                    accepted = True
                    break
                if ls_slope < 0.0:
                    denom = 2.0 * (candidate_objective - objective - ls_slope * step_scale)
                    if np.isfinite(denom) and denom > 1e-30:
                        s_quad = (-ls_slope * step_scale * step_scale) / denom
                        step_scale = float(np.clip(s_quad, 0.1 * step_scale, 0.5 * step_scale))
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
                            else (aat_solver if normal_operand is not None else normal_solver)
                        )
                        diag_reg_lm = (
                            step_solver_lm.unregularized_diagonal()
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
                            zero_cutoff=1e-3,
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
                        if (normal_operand is not None and aat_solver is not None)
                        else None
                    )
                    if diag_g_st is None and normal_operand is not None:
                        diag_g_st = np.asarray(normal_operand.power(2).sum(axis=1), dtype=np.float64).ravel()
                    if diag_g_st is None and gain is not None:
                        diag_g_st = np.asarray(gain.diagonal() if issparse(gain) else np.diag(gain), dtype=np.float64).ravel()
                    if diag_g_st is not None and diag_g_st.size == rhs.size:
                        eff_rhs_st = rhs.copy()
                        if self.base_switch_re > self.n_angle:
                            v_slice_st = x[self.n_angle : self.base_switch_re]
                            r_v_st = eff_rhs_st[self.n_angle : self.base_switch_re]
                            pin_lo = (v_slice_st <= float(self.voltage_floor) + 1e-3) & (r_v_st < 0.0)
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
                            converged = True
                            max_correction = min(max_correction, max(va_g_st, sw_g_st))
                        elif max_correction <= 5e-3 and va_g_st <= max(5e-4, 500.0 * self.tol):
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
                if (used_woodbury_step or used_sw_curv or used_box_pin_step)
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
                and not used_frozen_step
                and max_correction > self.tol
            ):
                aa_ratio = (
                    (max_correction / last_step_max_correction)
                    if (np.isfinite(last_step_max_correction) and last_step_max_correction > 0.0)
                    else 0.0
                )
                x_aa = aa_accel.update_and_propose(
                    x_before_step,
                    x,
                    step_ratio=aa_ratio,
                    damping=step_damping,
                    allow_propose=(max_correction < 0.5),
                )
                if x_aa is not None and not _state_out_of_bounds(x_aa):
                    self.evaluate(x_aa, measurement_plan_tables, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                    aa_obj = self._weighted_objective(weight, cand_residual)
                    if np.isfinite(aa_obj) and aa_obj < objective - max(1e-12, 1e-10 * (abs(objective) + 1.0)):
                        aa_jump = float(np.max(np.abs(x_aa - x))) if x_aa.size else 0.0
                        x = x_aa
                        z_est, cand_z_est = cand_z_est, z_est
                        residual, cand_residual = cand_residual, residual
                        objective = aa_obj
                        objective_change = abs(previous_objective - objective)
                        prev_step_accepted = False
                        aa_accel.on_accepted(step_norm=aa_jump)
                    else:
                        aa_accel.on_rejected()
                elif x_aa is not None:
                    aa_accel.on_rejected()
            else:
                aa_accel.reset()

            # 支柱 1：带退避倍率 ν 与反极限环下界记忆的 Nielsen (1999) 连续阻尼更新律（严格使用纯 GN/LM 单步降幅）
            if curvature_damping_active and step_damping > 0.0:
                step_solver_lm = (
                    box_pin_cache.get("solver")
                    if used_box_pin_step
                    else ((curv_aat_solver if used_sw_curv else aat_solver) if normal_operand is not None else normal_solver)
                )
                diag_reg_lm = (
                    step_solver_lm.unregularized_diagonal()
                    if (step_solver_lm is not None and bool(getattr(step_solver_lm, "_last_factor_scaled", False)))
                    else None
                )
                new_d, _rho_lm = tr_ctrl.update(
                    step_damping,
                    rhs,
                    dx,
                    gn_actual_drop,
                    accepted_step if accepted_step is not None else 0.0,
                    current_obj=objective,
                    half_obj=True,
                    diag_reg=diag_reg_lm,
                    min_damping=0.0,
                    max_damping=10.0,
                    zero_cutoff=1e-3,
                    dx_growing=(max_correction > 1.2 * last_step_max_correction),
                    rel_step_norm=max_correction,
                )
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
                    and (force_lm_damping <= 1.0e-3 or (va_max_correction <= 1.5e-2 and v_cm_grad_lm > 2.0e-3))
                ):
                    micro_damp_full_streak += 1
                    need_md_streak = 2 if (va_max_correction <= 1.5e-2 and v_cm_grad_lm > 2.0e-3) else 6
                    if micro_damp_full_streak >= need_md_streak and micro_damp_resets < 4:
                        # 高权紧零注入/极低阻抗网格下相对对角阻尼会严重压扁全网电压共模切向步长；连续健康满步下降后快速释放阻尼恢复二阶收敛
                        if force_lm_damping <= 5.0e-2:
                            force_lm_damping = 0.0
                            curvature_damping_active = False
                            backtrack_streak = 0
                            fullstep_osc_streak = 0
                            tr_ctrl.reset()
                        else:
                            force_lm_damping = max(force_lm_damping * 0.05, 1.0e-3)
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
                if lm_guard_streak >= 3:
                    force_lm_damping = min(10.0, max(float(step_damping), 1e-2))
                    curvature_damping_active = True
                    tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                    lm_guard_streak = 0
                    prev_step_accepted = False
            else:
                lm_guard_streak = 0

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
                self.n_state > pq_start
                and (step_damping > 0.0 or iteration >= 6)
                and H is not None
                and issparse(H)
                and (iteration % 2 == 0 or iteration == 3)
                and dx.size == self.n_state
            ):
                core_max = float(np.max(np.abs(dx[:pq_start]))) if pq_start > 0 else 0.0
                pq_max = float(np.max(np.abs(dx[pq_start:])))
                if (core_max <= 4.0e-2 and pq_max > max(2.5 * core_max, 8.0e-3)) or (
                    step_damping > 0.0 and core_max <= 0.12 and pq_max > max(8.0 * core_max, 1.0)
                ):
                    try:
                        from scipy.sparse import diags as sp_diags
                        from scipy.sparse.linalg import spsolve as sp_spsolve

                        H_pq = H.tocsc()[:, pq_start:]
                        w_pos = np.maximum(weight, 0.0)
                        WH_pq = H_pq.multiply(w_pos[:, None])
                        n_pq = int(self.n_state - pq_start)
                        G_pq = (H_pq.T @ WH_pq + sp_diags(np.full(n_pq, 1.0e-10, dtype=np.float64), format="csc")).tocsc()
                        rhs_pq = np.asarray(H_pq.T @ (w_pos * residual), dtype=np.float64).ravel()
                        dx_pq = np.asarray(sp_spsolve(G_pq, rhs_pq), dtype=np.float64).ravel()
                        if dx_pq.size == n_pq and np.all(np.isfinite(dx_pq)):
                            for pq_alpha in (1.0, 0.5):
                                x_pq = x.copy()
                                x_pq[pq_start:] += pq_alpha * dx_pq
                                self.evaluate(x_pq, measurement_plan_tables, out=cand_z_est)
                                self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                                pq_obj = self._weighted_objective(weight, cand_residual)
                                if np.isfinite(pq_obj) and pq_obj < objective - max(1e-12, 1e-10 * (abs(objective) + 1.0)):
                                    x = x_pq
                                    z_est, cand_z_est = cand_z_est, z_est
                                    residual, cand_residual = cand_residual, residual
                                    objective = pq_obj
                                    objective_change = abs(previous_objective - objective)
                                    prev_step_accepted = False
                                    break
                    except Exception:
                        pass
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
            elif accepted_step is not None and accepted_step < 0.5 and max_correction > 10.0 * self.tol and not added_wall_nodes:
                micro_step_streak = 0
                fullstep_osc_streak = 0
                backtrack_streak += 4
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
                    diag_g_fv = aat_solver.unregularized_diagonal() if aat_solver is not None else None
                    if diag_g_fv is None:
                        diag_g_fv = np.asarray(normal_operand.power(2).sum(axis=1), dtype=np.float64).ravel()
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
                    diag_g_bk = None
                    if normal_operand is not None:
                        diag_g_bk = aat_solver.unregularized_diagonal() if aat_solver is not None else None
                        if diag_g_bk is None:
                            diag_g_bk = np.asarray(normal_operand.power(2).sum(axis=1), dtype=np.float64).ravel()
                    elif gain is not None:
                        diag_g_bk = np.asarray(gain.diagonal() if issparse(gain) else np.diag(gain), dtype=np.float64).ravel()
                    if diag_g_bk is not None and diag_g_bk.size == rhs.size:
                        core_cols_bk = np.arange(va_end_bk, dtype=np.intp) if va_end_bk > 0 else None
                        va_g_bk, _ = projected_box_kkt_residual(
                            x, rhs, diag_g_bk, v_cols_box, float(self.voltage_floor), float(self.voltage_max), core_cols=core_cols_bk
                        )
                        if va_g_bk <= max(1e-4, 100.0 * self.tol) and cm_balanced_ok:
                            ac_tan_ok = True
                            if step_damping > 1e-4:
                                try:
                                    pin_ac = detect_active_box_pinned_cols(
                                        x, rhs, v_cols_box, float(self.voltage_floor), float(self.voltage_max), margin=1e-4
                                    )
                                    dx_u_ac = None
                                    if pin_ac.size > 0:
                                        dx_p_ac, ok_p_ac = solve_box_pinned_normal_equations(
                                            normal_operand, gain, rhs, pin_ac, damping=0.0, solver_cache=box_pin_cache
                                        )
                                        if ok_p_ac and dx_p_ac is not None and dx_p_ac.size == rhs.size:
                                            dx_u_ac = dx_p_ac
                                    elif normal_operand is not None and aat_solver is not None:
                                        dx_a_ac, _ = aat_solver.solve(
                                            normal_operand, rhs, return_factor_diag=False, damping=0.0, allow_slow_fallback=False
                                        )
                                        if dx_a_ac is not None and dx_a_ac.size == rhs.size:
                                            dx_u_ac = dx_a_ac
                                    elif gain is not None:
                                        dx_g_ac, _ = normal_solver.solve(gain, rhs, return_factor_diag=False)
                                        if dx_g_ac is not None and dx_g_ac.size == rhs.size:
                                            dx_u_ac = dx_g_ac
                                    if dx_u_ac is None or not np.all(np.isfinite(dx_u_ac)):
                                        ac_tan_ok = False
                                    else:
                                        va_u_ac = float(np.max(np.abs(dx_u_ac[:va_end_bk]))) if va_end_bk > 0 else float(np.max(np.abs(dx_u_ac)))
                                        ac_tan_ok = bool(va_u_ac <= max(5e-4, 500.0 * self.tol))
                                except Exception:
                                    ac_tan_ok = False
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

            if (max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok)) or practically_converged:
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

            in_bdr_coarse_phase = bool(_skip_terminal_alm or coarse_lb_sq is not None)
            if np.isfinite(objective):
                obj_window_ac.append(float(objective))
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
                ):
                    bdr_inexact_streak += 1
                    if bdr_inexact_streak >= 2:
                        bdr_inexact_stopped = True
                        final_quantities_current = bool(
                            factor_is_current_weights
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
                    if rel_obj_chg <= 2.0e-4 and prev_rms_correction <= 2.5e-2 and zi_nf_ok:
                        noise_floor_streak += 1
                        if noise_floor_streak >= 5 and iteration >= 22:
                            coarse_stopped = True
                            final_quantities_current = bool(
                                aat_solver is not None and aat_solver.last_cholmod_factor is not None
                            )
                            break
                    else:
                        noise_floor_streak = 0
                elif (
                    self.n_state >= 10000
                    and iteration >= 32
                    and rel_obj_chg <= 5.0e-6
                    and va_prev_rms_correction <= 3.0e-4
                    and va_max_correction <= 3.0e-3
                    and zi_nf_ok
                    and not _state_out_of_bounds(x)
                ):
                    noise_floor_streak += 1
                    if noise_floor_streak >= 5:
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
                    ref_lc_ac = obj_window_ac[-11] if len(obj_window_ac) >= 11 else obj_window_ac[0]
                    lc_win_chg = abs(ref_lc_ac - float(objective)) / max(abs(ref_lc_ac), 1.0)
                    if (_allow_curvature_stall_handoff or _weight_override is not None or self.n_state >= 10000) and (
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
                            # 终末阶段原位核验有界约束 KKT 一阶最优性：已达 KKT 驻点则立即精确收敛，否则继续推进不误截断
                            if H is not None and H.shape[0] == residual.size and weight.size == residual.size and not _state_out_of_bounds(x):
                                rhs_lc = np.asarray(H.T @ (weight * residual), dtype=np.float64)
                                dg_lc = (
                                    np.asarray(H.power(2).T @ weight, dtype=np.float64).ravel()
                                    if hasattr(H, "power")
                                    else np.asarray(np.sum((H * H) * weight[:, None], axis=0), dtype=np.float64).ravel()
                                )
                                if rhs_lc.size == x.size and dg_lc.size == x.size:
                                    vc_lc = np.arange(self.n_angle, self.base_switch_re, dtype=np.int64)
                                    ac_lc = np.arange(self.n_angle, dtype=np.int64)
                                    if vc_lc.size:
                                        rhs_lc[vc_lc[(x[vc_lc] <= float(self.voltage_floor) + 1e-4) & (rhs_lc[vc_lc] < 0.0)]] = 0.0
                                        rhs_lc[vc_lc[(x[vc_lc] >= float(self.voltage_max) - 1e-4) & (rhs_lc[vc_lc] > 0.0)]] = 0.0
                                    sv_lc = np.abs(rhs_lc) / np.maximum(dg_lc, 1.0)
                                    va_g_lc = max(
                                        float(np.max(sv_lc[vc_lc])) if vc_lc.size else 0.0,
                                        float(np.max(sv_lc[ac_lc])) if ac_lc.size else 0.0,
                                    )
                                    all_g_lc = float(np.max(sv_lc)) if sv_lc.size else 0.0
                                    sw_tol_lc = max(5e-3, 5000.0 * self.tol) if (self.n_state > self.base_switch_re) else max(5e-4, 500.0 * self.tol)
                                    if va_g_lc <= max(1e-4, 100.0 * self.tol) and all_g_lc <= sw_tol_lc:
                                        converged = True
                                        max_correction = min(max_correction, max(va_g_lc, all_g_lc))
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
                coarse_lb_sq is not None
                and coarse_non_pseudo_mask is not None
                and coarse_v_healthy
                and iteration >= 2
                and not used_woodbury_step
                and prev_rms_correction < 2e-2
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
                # 前期仍存在大批显性大坏数据时，主体已稳定即可安全提前结束注定被废弃的尾部磨步
                strong_bad_cnt = int(
                    np.count_nonzero(
                        (weight * (residual * residual) >= coarse_lb_sq) & coarse_non_pseudo_mask
                    )
                )
                if strong_bad_cnt >= 10:
                    coarse_stopped = True
                    final_quantities_current = bool(aat_solver is not None and aat_solver.last_cholmod_factor is not None)
                    break
            if (
                _skip_terminal_alm
                and not used_woodbury_step
                and not _state_out_of_bounds(x)
                and H is not None
            ):
                ac_tbl_bdr = self._common_measurement_plan_table(measurement_plan_tables).table
                ac_non_prot = (
                    ~measurement_table_bad_data_protected_mask(ac_tbl_bdr)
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
                ):
                    ac_inexact_bdr_streak = locals().get("ac_inexact_bdr_streak", 0) + 1
                    if ac_inexact_bdr_streak >= 2:
                        coarse_stopped = True
                        final_quantities_current = bool(aat_solver is not None and aat_solver.last_cholmod_factor is not None)
                        break
                else:
                    ac_inexact_bdr_streak = 0

        if not converged and flat_restart_enabled and not (self.n_state >= 10000 and iteration >= 18):
            restart_result = self.estimate(
                measurements,
                x0=self._file_state(),
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                observability=observability,
            )
            restart_result.iterations += iteration
            return restart_result

        if not final_quantities_current and z_est_dirty:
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
            ac_tbl_alm = self._common_measurement_plan_table(measurement_plan_tables).table
            if ac_tbl_alm is not None and int(ac_tbl_alm.idx.size) == n_meas:
                ac_dt_alm = np.asarray(ac_tbl_alm.device_type_code, dtype=np.int16)
                ac_val_alm = np.asarray(ac_tbl_alm.valid, dtype=bool)
                ac_alm_w_gate = 1.0e4 if (self.n_state >= 10000 and int(getattr(self, "n_load_power", 0)) == 0) else 0.0
                ac_zi_rows = np.flatnonzero(
                    (ac_dt_alm == DEVICE_TYPE_ACPowerBalance)
                    & ac_val_alm
                    & (weight > ac_alm_w_gate)
                )
                if ac_zi_rows.size > 0:
                    best_ac_zi = float(np.max(np.abs(residual[ac_zi_rows])))
                    if np.isfinite(best_ac_zi) and best_ac_zi > 5.0e-5:
                        if _skip_terminal_alm:
                            alm_was_skipped = True
                        else:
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

                            x_ap, ze_ap, res_ap, did_ap, final_ac_zi = run_equilibrated_alm_manifold_projection(
                                x,
                                z_est,
                                residual,
                                weight,
                                ac_zi_rows,
                                evaluate_fn=_eval_ac_alm,
                                jacobian_fn=lambda xv: self.jacobian_sparse(xv, measurement_plan_tables),
                                clip_bounds_fn=_clip_ac_alm,
                                valid_state_fn=lambda xv: not _state_out_of_bounds(xv),
                                tol_eq=1.0e-5,
                                gamma=1.0e3,
                                max_outer=(3 if (self.n_state >= 10000 and not converged) else 4),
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
        factor_deferred = False
        inplace_factor_modified = bool(factor_is_current_weights)
        if final_diagnostics and aat_solver is not None and bool(getattr(aat_solver, "_last_factor_scaled", False)):
            final_quantities_current = False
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
                coarse_lb_sq is not None
                and coarse_non_pseudo_mask is not None
                and converged
                and factor_is_current_weights
                and prev_rms_correction < 2e-2
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
                and int(
                    np.count_nonzero(
                        (weight * (residual * residual) >= coarse_lb_sq) & coarse_non_pseudo_mask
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
                            if start is not None:
                                self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                    except Exception:
                        aat_refreshed = False
                if not aat_refreshed:
                    can_reuse_lin_fac = (
                        self.n_state > 5000
                        and not alm_did_update_x
                        and factor_is_current_weights
                        and last_factor_x_disp <= 0.15
                        and (
                            normal_solver.last_linear_factor is not None
                            or (aat_solver is not None and aat_solver.last_linear_factor is not None)
                        )
                    )
                    if can_reuse_lin_fac:
                        gain = None
                    else:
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
                                assume_fixed_weights=active_measurement_run,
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
        elif lower_normal_plan is not None and gain is not None:
            start = time.perf_counter() if self.profile_enabled else None
            gain = full_normal_equation_from_lower(gain)
            if start is not None:
                self._record_profile_time("solve.full_gain_from_lower", time.perf_counter() - start)
        # 有界约束 KKT 驻点核验：仅针对非限步截断退出且确有阻尼/贴墙停滞的驻点，
        # 扣除贴死物理墙且搜索方向继续指向墙外的有效不等式约束分量后，核验核心与全状态归一化梯度均满足容差
        hit_ac_iter_cap = bool(_max_iter_cap is not None and iteration >= eff_iter_limit)
        vc_chk_pre = np.arange(self.n_angle, self.base_switch_re, dtype=np.int64)
        has_ac_wall_pin = bool(
            vc_chk_pre.size
            and np.any(
                (x[vc_chk_pre] <= float(self.voltage_floor) + 1e-3)
                | (x[vc_chk_pre] >= float(self.voltage_max) - 1e-3)
            )
        )
        has_sw_aux = bool(self.n_state > self.base_switch_re)
        if (
            (not converged)
            and (not coarse_stopped)
            and (not bdr_inexact_stopped)
            and (not curv_stall_exited)
            and ((not hit_ac_iter_cap) or (not _skip_terminal_alm and iteration >= 24))
            and (curvature_damping_active or step_damping > 0.0 or has_ac_wall_pin or (not _skip_terminal_alm and iteration >= 24))
            and iteration >= 3
            and np.isfinite(objective)
            and (
                va_max_correction <= (0.15 if (has_ac_wall_pin or has_sw_aux) else 5.0e-3)
                or force_lm_damping >= 100.0
                or (not _skip_terminal_alm and va_prev_rms_correction <= 5.0e-3)
            )
            and H is not None
            and not _state_out_of_bounds(x)
        ):
            w_chk = weight
            if H.shape[0] == residual.size and w_chk.size == residual.size:
                rhs_chk = np.asarray(H.T @ (w_chk * residual), dtype=np.float64)
                if hasattr(H, "power"):
                    dg_chk = np.asarray(H.power(2).T @ w_chk, dtype=np.float64).ravel()
                else:
                    dg_chk = np.asarray(np.sum((H * H) * w_chk[:, None], axis=0), dtype=np.float64).ravel()
                if rhs_chk.size == x.size and dg_chk.size == x.size:
                    vc_chk = vc_chk_pre
                    ac_chk = np.arange(self.n_angle, dtype=np.int64)
                    if vc_chk.size:
                        v_pin_lo = vc_chk[(x[vc_chk] <= float(self.voltage_floor) + 1e-4) & (rhs_chk[vc_chk] < 0.0)]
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
                        converged = True
                        max_correction = min(max_correction, max(va_g_chk, all_g_chk))
                        if _skip_terminal_alm:
                            alm_was_skipped = True
        if observability is None:
            if (converged or coarse_stopped) and aat_solver is not None and aat_solver.last_cholmod_factor is not None:
                observability = ObservabilityResult(
                    observable=True,
                    rank=self.n_state,
                    state_count=self.n_state,
                    measurement_count=effective_n_meas,
                    deficiency=0,
                    singular_values=np.array([], dtype=np.float64),
                    weak_states=[],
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
        result_measurements = []
        estimate_result = EstimateResult(
            converged=converged,
            iterations=iteration,
            objective=objective,
            max_correction=max_correction,
            residual_inf=(
                float(np.linalg.norm(residual[active_weight_mask], np.inf))
                if active_weight_mask is not None and effective_n_meas
                else (float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0)
            ),
            x=x,
            z_est=z_est.copy(),
            residual=residual.copy(),
            H=H,
            gain=gain,
            measurements=result_measurements,
            observability=observability,
            measurement_plan_tables=measurement_plan_tables,
            measurement_table=result_table,
        )
        if coarse_stopped:
            estimate_result._coarse_stopped = True
        if last_undamped_spd_failed:
            estimate_result._undamped_spd_failed = True
        if factor_deferred:
            estimate_result._factor_deferred = True
        _eff_end_damp_ac = max(float(step_damping), float(force_lm_damping) if curvature_damping_active else 0.0)
        if _eff_end_damp_ac > 0.0:
            estimate_result._final_lm_damping = _eff_end_damp_ac
        if alm_was_skipped:
            estimate_result._alm_skipped = True
        if bdr_inexact_stopped or (_max_iter_cap is not None and not converged and iteration >= eff_iter_limit):
            estimate_result._iter_capped = True
        if curv_stall_exited:
            estimate_result._curv_stall_exited = True
        estimate_result._inplace_factor_modified = inplace_factor_modified
        # 缓存收敛步的 CHOLMOD 因子或延迟低秩 Woodbury 求解器，供后续 identify_bad_data 与坏数据剔除跨轮复用
        if factor_deferred and wb_solver is not None:
            cached_factor = wb_solver
        elif final_diagnostics and final_quantities_current and aat_solver is not None and gain is None:
            cached_factor = aat_solver.last_cholmod_factor
        else:
            cached_factor = None
        lin_fac_cur = cached_factor
        if lin_fac_cur is None and not alm_did_update_x and factor_is_current_weights and last_factor_x_disp <= 0.15:
            if aat_solver is not None and aat_solver.last_linear_factor is not None:
                lin_fac_cur = aat_solver.last_linear_factor
            elif normal_solver.last_linear_factor is not None:
                lin_fac_cur = normal_solver.last_linear_factor
        self._last_estimate_cholmod_factor = (id(estimate_result), cached_factor) if cached_factor is not None else None
        self._last_estimate_linear_factor = (id(estimate_result), lin_fac_cur) if lin_fac_cur is not None else None
        self._last_estimate_aat_runtime = (aat_solver, aat_plan) if (aat_solver is not None and aat_plan is not None) else None
        _bdr_acc = getattr(self, "_bdr_iter_accum", None)
        if isinstance(_bdr_acc, list) and len(_bdr_acc) == 2:
            _bdr_acc[0] += int(iteration)
            _bdr_acc[1] += 1
        return estimate_result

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
        val_arr = np.asarray(tbl.valid, dtype=bool)
        ac_proj_w_gate = 1.0e4 if (self.n_state >= 10000 and int(getattr(self, "n_load_power", 0)) == 0) else 0.0
        eq_rows = np.flatnonzero((dt_arr == DEVICE_TYPE_ACPowerBalance) & val_arr & (weight_vec > ac_proj_w_gate))
        if eq_rows.size > 0 and ac_proj_w_gate <= 0.0:
            # 若存在高权紧零注入行 (>1e4) 与低权普通功率平衡行混排，优先专注闭合紧零注入流形，避免低权平衡行稀释拉格朗日乘子更新
            tight_eq_rows = np.flatnonzero((dt_arr == DEVICE_TYPE_ACPowerBalance) & val_arr & (weight_vec > 1.0e4))
            if tight_eq_rows.size > 0 and tight_eq_rows.size < eq_rows.size:
                eq_rows = tight_eq_rows
        if eq_rows.size == 0:
            cur_res._alm_skipped = False
            return cur_res

        z_vec = (
            np.asarray(value_override, dtype=np.float64)
            if (value_override is not None and np.asarray(value_override).size == weight_vec.size)
            else np.asarray(tbl.value, dtype=np.float64)
        )
        v_lo, v_hi = float(self.voltage_floor), float(self.voltage_max)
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

        ze0 = cur_res.z_est if (cur_res.z_est is not None and cur_res.z_est.size == z_vec.size) else _eval_ac(cur_res.x)[0]
        r0 = np.empty(z_vec.size, dtype=np.float64)
        self._measurement_residual(z_vec, ze0, plan_tables, out=r0)

        x_p, ze_p, r_p, did_p, final_eq_err = run_equilibrated_alm_manifold_projection(
            cur_res.x,
            ze0,
            r0,
            weight_vec,
            eq_rows,
            evaluate_fn=_eval_ac,
            jacobian_fn=lambda xv: self.jacobian_sparse(xv, plan_tables),
            clip_bounds_fn=_clip_ac,
            valid_state_fn=_valid_ac,
            tol_eq=1.0e-6,
            gamma=1.0e3,
            max_outer=5,
            max_inner=3,
        )
        cur_res._alm_skipped = False
        if did_p:
            cur_res.x = x_p
            cur_res.z_est = ze_p
            cur_res.residual = r_p
            cur_res.objective = self._weighted_objective(weight_vec, r_p)
            act_m = weight_vec > 0.0
            cur_res.residual_inf = float(np.linalg.norm(r_p[act_m], np.inf)) if np.any(act_m) else 0.0
            cur_res.H = self.jacobian_sparse(x_p, plan_tables)
            cur_res.gain = None
            if (not cur_res.converged) and final_eq_err <= 1.0e-4:
                cur_res.converged = True
            refreshed_fac = None
            rt_pair = getattr(self, "_last_estimate_aat_runtime", None)
            if isinstance(rt_pair, tuple) and len(rt_pair) == 2 and rt_pair[0] is not None and cur_res.H is not None:
                try:
                    sqrt_w_p = np.sqrt(np.maximum(weight_vec, 0.0))
                    A_csr_p = cur_res.H.T.tocsr(copy=True)
                    if A_csr_p.nnz > 0:
                        A_csr_p.data *= sqrt_w_p[A_csr_p.indices]
                    if rt_pair[0].refresh_unregularized_factor(A_csr_p.tocsc()):
                        refreshed_fac = rt_pair[0].last_cholmod_factor
                except Exception:
                    refreshed_fac = None
            self._last_estimate_cholmod_factor = (id(cur_res), refreshed_fac) if refreshed_fac is not None else None
            self._last_estimate_linear_factor = (id(cur_res), refreshed_fac) if refreshed_fac is not None else None
        return cur_res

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
            (dt_env == int(DEVICE_TYPE_ACNode))
            & np.isin(mt_env, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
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
                | ((dt_env == int(DEVICE_TYPE_ACLoad)) & (mt_env == int(MEAS_TYPE_I_LOAD)))
                | ((dt_env == int(DEVICE_TYPE_ACGenerator)) & (mt_env == int(MEAS_TYPE_I_GEN)))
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

    def identify_bad_data(self, result: EstimateResult, threshold: Optional[float] = None) -> Tuple[List[BadDataItem], np.ndarray]:
        """Return measurements whose normalized residual exceeds the bad-data threshold."""
        profile_start = time.perf_counter() if self.profile_enabled else None
        plan_tables = getattr(result, "measurement_plan_tables", None)
        if plan_tables is None:
            self._warn_required_runtime_missing(
                "measurement_plan_tables",
                "bad-data identification",
            )
        plan_table = self._common_measurement_plan_table(plan_tables)
        measurement_table = plan_table.table
        if measurement_table is None:
            self._warn_required_runtime_missing(
                "measurement_table",
                "bad-data identification",
            )
        base_threshold = float(self.params.bad_threshold if threshold is None else threshold)
        weights = np.asarray(measurement_table.weight, dtype=np.float64)
        is_pseudo = self._bad_data_protected_mask(measurement_table)
        n_eff_init = int(np.count_nonzero((~is_pseudo) & (weights > 0.0)))
        eff_threshold, _ = compute_adaptive_bad_threshold(base_threshold, n_eff_init)
        if result.residual.size and eff_threshold > 0.0:
            normalized_upper_bound = np.abs(result.residual) / np.sqrt(1e-12)
            if float(normalized_upper_bound.max()) <= float(eff_threshold):
                self._record_profile_time("bad_data.fast_residual_bound", 0.0)
                if profile_start is not None:
                    self._record_profile_time("bad_data.total", time.perf_counter() - profile_start)
                self._last_adaptive_bad_threshold = (id(result), float(eff_threshold), None)
                return [], normalized_upper_bound
        cached_pair = getattr(self, "_last_estimate_cholmod_factor", None)
        cached_factor = (
            cached_pair[1]
            if (
                isinstance(cached_pair, tuple)
                and len(cached_pair) == 2
                and cached_pair[0] == id(result)
                and not getattr(cached_pair[1], "is_woodbury_solver", False)
            )
            else None
        )
        lin_pair = getattr(self, "_last_estimate_linear_factor", None)
        cached_lin_factor = (
            lin_pair[1]
            if (
                isinstance(lin_pair, tuple)
                and len(lin_pair) == 2
                and lin_pair[0] == id(result)
                and not getattr(lin_pair[1], "is_woodbury_solver", False)
            )
            else cached_factor
        )
        if result.H is None:
            result.H = self.jacobian_sparse(result.x, plan_tables)
            cached_factor = None
            cached_lin_factor = None
        if result.gain is None and cached_factor is None and cached_lin_factor is None:
            result.gain, _ = build_normal_equations(
                result.H,
                result.residual,
                weights,
            )
        gain_inverse_start = time.perf_counter() if self.profile_enabled else None
        cached_aat_rt = getattr(self, "_last_estimate_aat_runtime", None)
        cached_aat_op = (
            cached_aat_rt[0].last_normal_operand
            if (
                cached_factor is not None
                and isinstance(cached_aat_rt, tuple)
                and len(cached_aat_rt) == 2
                and cached_aat_rt[0] is not None
                and cached_aat_rt[0].last_cholmod_factor is cached_factor
            )
            else None
        )
        leverage = measurement_leverage_for_bad_data(
            result.H,
            result.gain,
            cholmod_factor=cached_factor,
            aat_operand=cached_aat_op,
            linear_factor=cached_lin_factor,
            weights=weights,
            residual=result.residual,
            is_pseudo=is_pseudo,
        )
        if leverage is None and result.gain is None and self.n_state <= 5000:
            result.gain, _ = build_normal_equations(
                result.H,
                result.residual,
                weights,
            )
            leverage = measurement_leverage_for_bad_data(
                result.H,
                result.gain,
                weights=weights,
                residual=result.residual,
                is_pseudo=is_pseudo,
            )
        if gain_inverse_start is not None:
            self._record_profile_time("bad_data.gain_inverse", time.perf_counter() - gain_inverse_start)
        la_fac_ac = cached_lin_factor if cached_lin_factor is not None else (cached_factor if callable(cached_factor) else None)
        normalized, critical_mask, thr_conv_ac, _ac_la_used = compute_electric_lookahead_conjunctive_residuals(
            result.H,
            result.residual,
            weights,
            leverage,
            is_pseudo=is_pseudo,
            converged=bool(result.converged),
            factor=la_fac_ac,
            gain=result.gain,
            final_lm_damping=float(getattr(result, "_final_lm_damping", 0.0)),
            max_step_pu=0.5,
            allow_lookahead=bool(getattr(self, "BDR_NEWTON_LOOKAHEAD", True)),
        )
        unmasked_pp = unmask_pseudo_paired_gross_errors(
            result.H,
            result.residual,
            weights,
            leverage,
            normalized,
            critical_mask,
            is_pseudo=is_pseudo,
            z_values=np.asarray(measurement_table.value, dtype=np.float64),
        )
        self._last_unmasked_pseudo_rows = set(int(r) for r in unmasked_pp.tolist())
        n_eff_nc = int(np.count_nonzero((~is_pseudo) & (weights > 0.0) & (~critical_mask)))
        elec_group_ids = build_electric_measurement_group_ids(
            measurement_table,
            VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
        )
        z_vals_ac = np.asarray(measurement_table.value, dtype=np.float64)
        jac_norms_ac: Optional[np.ndarray] = None
        if result.H is not None and issparse(result.H) and int(result.H.shape[0]) == normalized.size:
            H_id_ac = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
            if H_id_ac.nnz > 0:
                jac_norms_ac = np.sqrt(np.asarray(H_id_ac.power(2).sum(axis=1)).ravel())
        z_est_thr_ac = deleted_prediction_magnitude_proxy(
            z_vals_ac,
            result.z_est,
            result.residual,
            weights,
            leverage,
        )
        eff_threshold, per_row_thr = compute_adaptive_bad_threshold(
            base_threshold,
            n_eff_nc if n_eff_nc > 0 else n_eff_init,
            normalized=normalized,
            weights=weights,
            residual=result.residual,
            active_mask=(weights > 0.0),
            protected_mask=is_pseudo,
            critical_mask=critical_mask,
            group_ids=elec_group_ids,
            z_values=z_vals_ac,
            z_est=z_est_thr_ac,
            leverage=leverage,
            jacobian_row_norms=jac_norms_ac,
            bucket_scale_memory=getattr(self, "_bdr_bucket_scale_memory", None),
            update_scale_memory=bool(getattr(self, "_bdr_update_scale_memory", False) or result.converged),
            converged=bool(thr_conv_ac),
            min_bucket_size=12 if elec_group_ids is not None else 30,
        )
        per_row_thr = self._apply_ac_potential_to_flow_envelope(
            per_row_thr,
            float(eff_threshold),
            measurement_table,
            H=result.H,
            residual=result.residual,
            normalized=normalized,
            weights=weights,
            z_values=z_vals_ac,
            z_est=result.z_est,
            leverage=leverage,
            protected_mask=is_pseudo,
            critical_mask=critical_mask,
            update_scale_memory=bool(getattr(self, "_bdr_update_scale_memory", False) or result.converged),
        )
        self._last_adaptive_bad_threshold = (id(result), float(eff_threshold), per_row_thr)

        bad_items = []
        hit_indices = (
            np.where(normalized > per_row_thr)[0]
            if per_row_thr is not None
            else np.where(normalized > eff_threshold)[0]
        )
        for idx in hit_indices:
            row_pos = int(idx)
            if is_pseudo is not None and row_pos < is_pseudo.size and bool(is_pseudo[row_pos]):
                continue
            meas = measurement_from_table_row(measurement_table, row_pos)
            bad_items.append(
                BadDataItem(
                    measurement=meas,
                    residual=float(result.residual[row_pos]),
                    normalized_residual=float(normalized[row_pos]),
                    estimated_value=float(result.z_est[row_pos]),
                    measured_value=float(measurement_table.value[row_pos]),
                    row_pos=row_pos,
                )
            )
        if per_row_thr is not None and len(bad_items) > 1:
            bad_items.sort(
                key=lambda item: float(item.normalized_residual)
                / max(float(per_row_thr[int(item.row_pos)]), 1.0e-12),
                reverse=True,
            )
        else:
            bad_items.sort(key=lambda item: item.normalized_residual, reverse=True)
        populate_bad_data_device_names(bad_items, self.measurement_device_names)
        self._last_leverage_cache = (id(result), leverage, cached_factor)
        if profile_start is not None:
            self._record_profile_time("bad_data.total", time.perf_counter() - profile_start)
        return bad_items, normalized

    def build_se_result(
        self,
        result: EstimateResult,
        bad_items: Optional[Sequence[BadDataItem]] = None,
        normalized_residual: Optional[Sequence[float]] = None,
        threshold: Optional[float] = None,
        result_mode: str = "full",
    ) -> Optional[SEResult]:
        """Build the structured state-estimation result snapshot after WLS."""
        mode = normalize_seresult_result_mode(result_mode)
        if mode in ("none", "array"):
            self.se_result = None
            return None
        if bad_items is None or normalized_residual is None:
            computed_bad_items, computed_normalized = self.identify_bad_data(result, threshold)
            if bad_items is None:
                bad_items = computed_bad_items
            if normalized_residual is None:
                normalized_residual = computed_normalized
        all_table = getattr(self.measurements, "table", None)
        prefilter_reasons = getattr(all_table, "prefilter_reason", getattr(self, "_prefilter_reasons", None))
        if mode == "summary":
            self.se_result = build_seresult_summary_from_table(
                result,
                bad_items=bad_items,
                all_measurement_table=all_table,
                active_source_rows=getattr(self, "active_measurement_rows", None),
                prefilter_reasons=prefilter_reasons,
            )
            return self.se_result
        self.se_result = build_seresult_full_from_table(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            all_measurement_table=all_table,
            active_source_rows=getattr(self, "active_measurement_rows", None),
            prefilter_reasons=prefilter_reasons,
        )
        return self.se_result

    def write_back(
        self,
        result: EstimateResult,
        *,
        bad_items: Optional[Sequence[BadDataItem]] = None,
        normalized_residual: Optional[Sequence[float]] = None,
        threshold: Optional[float] = None,
        result_mode: str = "full",
    ) -> Optional[SEResult]:
        """Store estimate_result / bad-data / se_result after run()."""
        self.estimate_result = result
        self.converged = bool(result.converged)
        self.iterations = int(result.iterations)
        if getattr(result, "observability", None) is not None:
            self.observability_result = result.observability
        if bad_items is None or normalized_residual is None:
            computed_bad_items, computed_normalized = self.identify_bad_data(result, threshold)
            if bad_items is None:
                bad_items = computed_bad_items
            if normalized_residual is None:
                normalized_residual = computed_normalized
        self.bad_items = list(bad_items)
        self.normalized_residual = np.asarray(normalized_residual, dtype=np.float64)
        return self.build_se_result(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            threshold=threshold,
            result_mode=result_mode,
        )

    def run(
        self,
        *,
        result_mode: str = "full",
        remove_bad_data: bool = False,
        bad_threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        skip_bad_data: bool = False,
        verbose: bool = False,
        final_diagnostics: bool = True,
        observability: Optional[ObservabilityResult] = None,
    ) -> Optional[SEResult]:
        mode = normalize_seresult_result_mode(result_mode)
        self._array_only_runtime = True
        if not self._prepared:
            self.prepare()
        threshold = self.params.bad_threshold if bad_threshold is None else bad_threshold
        needs_bad_data = not skip_bad_data
        if observability is None:
            observability = self.observability_analysis()
        self.observability_result = observability
        removed: List[BadDataItem] = []
        previous_array_only = bool(getattr(self, "_array_only_estimate_result", False))
        previous_fast_verify = bool(getattr(self, "_bad_data_fast_final_verify", False))
        self._array_only_estimate_result = True
        self._bad_data_fast_final_verify = mode in ("array", "none")
        try:
            if remove_bad_data:
                result, removed = self.estimate_with_bad_data_removal(
                    threshold,
                    max_remove=max_remove,
                    max_remove_per_round=max_remove_per_round,
                    verbose=verbose,
                )
            else:
                result = self.estimate(
                    verbose=verbose,
                    final_diagnostics=final_diagnostics and needs_bad_data,
                    observability=observability,
                )
        finally:
            self._array_only_estimate_result = previous_array_only
            self._bad_data_fast_final_verify = previous_fast_verify
            self._array_only_runtime = True
        populate_bad_data_device_names(removed, self.measurement_device_names)
        self.removed_bad_data = removed
        if skip_bad_data:
            bad_items = []
            normalized = np.array([], dtype=np.float64)
        else:
            cached_bad = getattr(self, "_last_bad_data_cache", None)
            if (
                isinstance(cached_bad, tuple)
                and len(cached_bad) == 4
                and cached_bad[0] == id(result)
                and float(cached_bad[1]) == float(threshold)
            ):
                bad_items, normalized = list(cached_bad[2]), cached_bad[3]
            else:
                bad_items, normalized = self.identify_bad_data(result, threshold)
        return self.write_back(
            result,
            bad_items=bad_items,
            normalized_residual=normalized,
            threshold=threshold,
            result_mode=mode,
        )

    def estimate_with_bad_data_removal(
        self,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: bool = False,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        prev_acc = getattr(self, "_bdr_iter_accum", None)
        prev_mem = getattr(self, "_bdr_bucket_scale_memory", None)
        prev_upd = getattr(self, "_bdr_update_scale_memory", False)
        acc = [0, 0]
        self._bdr_iter_accum = acc
        self._bdr_bucket_scale_memory = {}
        self._bdr_update_scale_memory = True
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
            self._bdr_iter_accum = prev_acc
            self._bdr_bucket_scale_memory = prev_mem
            self._bdr_update_scale_memory = prev_upd

    def _bad_data_protected_mask(self, table: MeasurementTable) -> np.ndarray:
        """返回硬物理约束及估计器内部自动合成伪量测的不可删保护掩码（保留外部输入伪量测的可辨识性）。"""
        prot = measurement_table_bad_data_protected_mask(table)
        max_raw = int(getattr(self, "_raw_input_max_idx", 0))
        idx_arr = np.asarray(table.idx, dtype=np.int64)
        if idx_arr.size == prot.size:
            st_arr = measurement_table_status_code(table)
            if st_arr.size == prot.size:
                prot = prot | ((st_arr == MEAS_STATUS_PSEUDO) & (idx_arr > max_raw))
        return prot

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
        n_base = int(base_weights.size)
        n_real_meas = int(np.count_nonzero((~base_is_pseudo) & (base_weights > 0.0)))
        base_elec_groups = build_electric_measurement_group_ids(
            base_table,
            VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
        )
        threshold, _ = compute_adaptive_bad_threshold(
            base_threshold,
            n_real_meas if n_real_meas > 0 else n_base,
        )
        cur_row_thr: Optional[np.ndarray] = None

        def _extract_ac_factor(res_obj: Optional[EstimateResult]):
            if res_obj is None:
                return None
            fp = getattr(self, "_last_estimate_cholmod_factor", None)
            if isinstance(fp, tuple) and len(fp) == 2 and fp[0] == id(res_obj) and fp[1] is not None:
                return fp[1]
            lp = getattr(self, "_last_estimate_linear_factor", None)
            if (
                isinstance(lp, tuple)
                and len(lp) == 2
                and lp[0] == id(res_obj)
                and lp[1] is not None
                and not getattr(lp[1], "is_superlu_factor", False)
            ):
                return lp[1]
            return None

        def _current_fast_row_thr(res_obj: EstimateResult, w_cur: np.ndarray, act_cur: np.ndarray) -> Optional[np.ndarray]:
            nonlocal cur_row_thr
            if cur_row_thr is not None:
                return cur_row_thr
            if res_obj.residual is None or res_obj.residual.size != n_base or base_threshold <= 0.0:
                return None
            fast_lev_ac = estimate_fast_jacobi_leverage(res_obj.H, w_cur, active_mask=act_cur)
            if fast_lev_ac is not None and fast_lev_ac.size == n_base:
                fast_norm_ac, fast_crit_ac = compute_normalized_residuals_for_bad_data(
                    np.asarray(res_obj.residual, dtype=np.float64),
                    w_cur,
                    fast_lev_ac,
                    is_pseudo=base_is_pseudo,
                    converged=bool(res_obj.converged),
                )
            else:
                fast_norm_ac = np.abs(np.asarray(res_obj.residual, dtype=np.float64)) * np.sqrt(np.maximum(w_cur, 0.0))
                fast_crit_ac = None
            n_eff_fast_ac = int(
                np.count_nonzero((~base_is_pseudo) & act_cur & (w_cur > 0.0) & (~fast_crit_ac if fast_crit_ac is not None else True))
            )
            z_vals_fast_ac = (
                (res_obj.z_est + res_obj.residual)
                if (res_obj.z_est is not None and res_obj.z_est.size == n_base)
                else None
            )
            jac_norms_fast_ac: Optional[np.ndarray] = None
            if res_obj.H is not None and issparse(res_obj.H) and int(res_obj.H.shape[0]) == n_base:
                H_fast_ac = res_obj.H if getattr(res_obj.H, "format", None) == "csr" else res_obj.H.tocsr()
                if H_fast_ac.nnz > 0:
                    jac_norms_fast_ac = np.sqrt(np.asarray(H_fast_ac.power(2).sum(axis=1)).ravel())
            z_est_thr_fast_ac = (
                deleted_prediction_magnitude_proxy(
                    z_vals_fast_ac,
                    res_obj.z_est,
                    res_obj.residual,
                    w_cur,
                    fast_lev_ac,
                )
                if (z_vals_fast_ac is not None and res_obj.z_est is not None)
                else res_obj.z_est
            )
            _, r_thr = compute_adaptive_bad_threshold(
                base_threshold,
                n_eff_fast_ac if n_eff_fast_ac > 0 else max(1, int(np.count_nonzero(act_cur & (w_cur > 0.0)))),
                normalized=fast_norm_ac,
                weights=w_cur,
                residual=res_obj.residual,
                active_mask=act_cur,
                protected_mask=base_is_pseudo,
                critical_mask=fast_crit_ac,
                group_ids=base_elec_groups,
                z_values=z_vals_fast_ac,
                z_est=z_est_thr_fast_ac,
                leverage=fast_lev_ac,
                jacobian_row_norms=jac_norms_fast_ac,
                bucket_scale_memory=getattr(self, "_bdr_bucket_scale_memory", None),
                update_scale_memory=bool(res_obj.converged or getattr(res_obj, "_coarse_stopped", False)),
                converged=bool(res_obj.converged),
                min_bucket_size=12 if base_elec_groups is not None else 30,
            )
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
            if r_thr is not None:
                cur_row_thr = r_thr
            return r_thr

        def _filter_fast_bad_items(
            items_in: List[BadDataItem],
            res_obj: EstimateResult,
            w_cur: np.ndarray,
            act_cur: np.ndarray,
        ) -> List[BadDataItem]:
            """在快速筛查路径上按物理量纲与异构权值分桶保守下界过滤失配高权桶假阳性。"""
            if not items_in or base_threshold <= 0.0:
                return items_in
            row_thr_use = _current_fast_row_thr(res_obj, w_cur, act_cur)
            if row_thr_use is None:
                return items_in
            return [
                it
                for it in items_in
                if 0 <= int(it.row_pos) < row_thr_use.size
                and float(it.normalized_residual) > float(row_thr_use[int(it.row_pos)])
            ]
        _raw_max_remove, _raw_max_per_round = max_remove, max_remove_per_round
        _meas_cap_base = n_real_meas if n_real_meas > 0 else n_base
        max_remove, max_remove_per_round = resolve_bad_data_limits(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
        )
        ext_max_remove, ext_max_per_round = resolve_adaptive_bad_data_caps(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
        )
        burst_max_remove, burst_max_per_round = resolve_severe_bad_data_burst_caps(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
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
                and self._measurement_plan_tables_are_active(base_plan_tables)
            )
            else None
        )
        # 对超大规模网络（n_state >= 2000）在首轮启用粗估早停：前期存在大批显性大残差点且主体已稳定时
        # 提前切入批量删坏，避免首轮注定被废弃的尾部磨步拖垮总耗时
        coarse_thr = float(threshold) if (self.n_state >= 2000 and max_remove > 0) else None
        init_aat_solver = (
            CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="auto", multi_solve=True)
            if (self._aat_normal_solver_enabled() and max_remove > 0)
            else None
        )
        _ac_init_cap = 28 if self.n_state >= 8000 else 32
        init_iter_cap = _ac_init_cap if (self.n_state >= 24 and max_remove > 0 and _ac_init_cap < int(self.max_iter)) else None
        result = self.estimate(
            base_plan_tables,
            x0=x0,
            verbose=verbose,
            observability=initial_obs,
            _shared_aat_solver=init_aat_solver,
            _coarse_bad_data_threshold=coarse_thr,
            _skip_terminal_alm=(max_remove > 0),
            _max_iter_cap=init_iter_cap,
        )
        # 严重污染热启动（flat_start=False）首轮未收敛时，立即在原始全量测集上试探 1 次平启动，
        # 避免陷入错误局部盆地后在 BDR 中耗尽配额误删健康量测
        if (
            (not self.flat_start)
            and (not result.converged)
            and (not bool(getattr(result, "_coarse_stopped", False)))
            and not (
                self.n_state >= 5000
                and max_remove > 0
                and result.residual is not None
                and int(np.count_nonzero((~base_is_pseudo) & (base_weights * (result.residual * result.residual) > 100.0))) >= 20
            )
        ):
            x_flat_init = self.initial_state(flat=True)
            flat_init_res = self.estimate(
                base_plan_tables,
                x0=x_flat_init,
                verbose=verbose,
                observability=initial_obs,
                _shared_aat_solver=init_aat_solver,
                _coarse_bad_data_threshold=coarse_thr,
                _skip_terminal_alm=(max_remove > 0),
                _max_iter_cap=init_iter_cap,
            )
            prev_obj_i = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj_i = float(flat_init_res.objective) if np.isfinite(flat_init_res.objective) else float("inf")
            if flat_init_res.converged or (np.isfinite(flat_obj_i) and flat_obj_i < 0.5 * prev_obj_i):
                result = flat_init_res
                x0 = x_flat_init.copy()
        huber_warmup_items: Optional[List[BadDataItem]] = None
        ac_severe_init_state = False
        if (not result.converged) and self.n_state >= 8000 and result.x is not None and result.x.size == x0.size:
            ac_x0_already_flat = bool(self.flat_start) or np.allclose(
                x0, self.initial_state(flat=True), atol=1e-12, rtol=0.0
            )
            if not np.all(np.isfinite(result.x)):
                ac_severe_init_state = True
            elif not ac_x0_already_flat:
                if self.base_switch_re > self.n_angle:
                    vp_chk_i = result.x[self.n_angle : self.base_switch_re]
                    if vp_chk_i.size and (
                        float(vp_chk_i.min()) <= float(self.voltage_min) + 0.08
                        or float(vp_chk_i.max()) >= float(self.voltage_max) - 0.08
                    ):
                        ac_severe_init_state = True
                if (not ac_severe_init_state) and self.n_angle > 0:
                    ap_chk_i = result.x[: self.n_angle]
                    if ap_chk_i.size and float(np.max(np.abs(ap_chk_i))) >= 0.45:
                        ac_severe_init_state = True
            elif self.n_angle > 0:
                ap_chk_i = result.x[: self.n_angle]
                if ap_chk_i.size and float(np.max(np.abs(ap_chk_i))) >= 1.20:
                    ac_severe_init_state = True
        conv_anomaly_ac = False
        if (
            result.converged
            and max_remove > 0
            and int(self.max_iter) >= 5
            and n_base > 0
            and result.residual is not None
            and result.residual.size == n_base
        ):
            real_hub_ac = (~base_is_pseudo) & (base_weights > 1.0e-3) & (base_weights <= 1.0e5)
            if int(np.count_nonzero(real_hub_ac)) >= 12:
                u_hub_ac = np.sqrt(base_weights[real_hub_ac]) * np.abs(result.residual[real_hub_ac])
                fin_u_ac = u_hub_ac[np.isfinite(u_hub_ac)]
                if fin_u_ac.size >= 12:
                    p85_u_ac = float(np.percentile(fin_u_ac, 85.0))
                    med_u_ac = float(np.median(fin_u_ac))
                    v_pin_anom_ac = False
                    if self.base_switch_re > self.n_angle and result.x is not None and result.x.size >= self.base_switch_re:
                        vp_a_ac = result.x[self.n_angle : self.base_switch_re]
                        v_pin_anom_ac = bool(
                            float(vp_a_ac.min()) <= float(self.voltage_min) + 0.04
                            or float(vp_a_ac.max()) >= float(self.voltage_max) - 0.04
                        )
                    if (
                        p85_u_ac > max(6.0, 2.0 * float(threshold))
                        and med_u_ac > max(2.2, 0.75 * float(threshold))
                    ) or (v_pin_anom_ac and p85_u_ac > max(4.0, 1.3 * float(threshold))):
                        conv_anomaly_ac = True
        if (
            (
                (not result.converged and (not bool(getattr(result, "_coarse_stopped", False)) or ac_severe_init_state))
                or conv_anomaly_ac
            )
            and max_remove > 0
            and int(self.max_iter) >= 5
            and n_base > 0
        ):
            base_z = np.asarray(base_table.value, dtype=np.float64)
            v_cols_arr = np.arange(self.n_angle, self.base_switch_re, dtype=np.intp)
            a_cols_arr = np.arange(0, self.n_angle, dtype=np.intp)
            init_rt = getattr(self, "_last_estimate_aat_runtime", None)
            hub_solver = (
                init_rt[0]
                if (isinstance(init_rt, tuple) and len(init_rt) == 2 and init_rt[0] is not None)
                else init_aat_solver
            )
            hub_plan = (
                init_rt[1]
                if (isinstance(init_rt, tuple) and len(init_rt) == 2)
                else None
            )
            prot_hub = base_is_pseudo | (base_weights > 1.0e5)
            warmup = run_huber_irls_warmup(
                lambda xv, out_z: self.evaluate(xv, base_plan_tables, out=out_z),
                lambda ze, out_r: self._measurement_residual(base_z, ze, base_plan_tables, out=out_r),
                lambda xv: self.jacobian_sparse(xv, base_plan_tables),
                x0,
                base_weights,
                prot_hub,
                v_cols=v_cols_arr,
                a_cols=a_cols_arr,
                v_min=float(self.voltage_min),
                v_max=float(self.voltage_max),
                a_min_rad=float(self.angle_min_rad),
                a_max_rad=float(self.angle_max_rad),
                max_iter=min(15, int(self.max_iter)),
                huber_k=3.0,
                shared_aat_solver=hub_solver,
                shared_aat_plan=hub_plan,
            )
            if warmup is not None:
                x_hub, r_hub, z_hub = warmup
                if np.all(np.isfinite(x_hub)):
                    v_hub_min = float(np.min(x_hub[v_cols_arr])) if v_cols_arr.size else 1.0
                    v_hub_max = float(np.max(x_hub[v_cols_arr])) if v_cols_arr.size else 1.0
                    hub_healthy = (
                        v_hub_min >= float(self.voltage_min) + 0.10
                        and v_hub_max <= float(self.voltage_max) - 0.10
                    )
                    cand_h, scores_h = screen_huber_warmup_outliers(
                        r_hub,
                        base_weights,
                        prot_hub,
                        base_threshold,
                        group_ids=base_elec_groups,
                        z_values=base_z,
                        z_est=z_hub,
                        hub_healthy=hub_healthy,
                        extreme_multiplier=2.5,
                        min_score=max(float(threshold) * 2.5, 8.0),
                    )
                    x_hub_safe = x_hub.copy()
                    if v_cols_arr.size:
                        x_hub_safe[v_cols_arr] = np.clip(
                            x_hub_safe[v_cols_arr],
                            float(self.voltage_min) + 0.05,
                            float(self.voltage_max) - 0.05,
                        )
                    if hub_healthy:
                        warm_res = self.estimate(
                            base_plan_tables,
                            x0=x_hub,
                            verbose=verbose,
                            observability=initial_obs,
                            _shared_aat_solver=init_aat_solver,
                            _coarse_bad_data_threshold=coarse_thr,
                            _skip_terminal_alm=True,
                            _max_iter_cap=init_iter_cap,
                        )
                        if not conv_anomaly_ac:
                            if warm_res.converged or (
                                np.isfinite(warm_res.objective)
                                and (not np.isfinite(result.objective) or warm_res.objective < result.objective)
                            ):
                                result = warm_res
                                if warm_res.converged:
                                    x0 = warm_res.x.copy()
                            else:
                                x0 = x_hub.copy()
                        elif warm_res.converged and np.isfinite(warm_res.objective) and warm_res.objective < 0.85 * float(result.objective):
                            result = warm_res
                            x0 = warm_res.x.copy()
                    if (hub_healthy or self.n_state >= 2000) and (
                        (not result.converged and (not bool(getattr(result, "_coarse_stopped", False)) or ac_severe_init_state))
                        or conv_anomaly_ac
                    ) and cand_h.size:
                        huber_warmup_items = [
                            BadDataItem(
                                measurement=measurement_from_table_row(base_table, int(rp)),
                                residual=float(r_hub[int(rp)]),
                                normalized_residual=float(sc_val),
                                estimated_value=float(z_hub[int(rp)]),
                                measured_value=float(base_table.value[int(rp)]),
                                row_pos=int(rp),
                            )
                            for rp, sc_val in zip(cand_h.tolist(), scores_h.tolist())
                        ]
                        if hub_healthy:
                            if result.H is None:
                                result.H = self.jacobian_sparse(x_hub, base_plan_tables)
                            result.x = x_hub.copy()
                            result.z_est = z_hub.copy()
                            result.residual = r_hub.copy()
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
        anchor_factor = None
        anchor_H = None
        anchor_weights = None
        anchor_x = None
        anchor_leverage = None
        anchor_removed_rows: List[int] = []
        anchor_u_cache: Dict = {}

        def _reset_anchor(res_obj: EstimateResult, exact_fac, lev_arr) -> None:
            nonlocal anchor_factor, anchor_H, anchor_weights, anchor_x, anchor_leverage, anchor_removed_rows
            anchor_u_cache.clear()
            if exact_fac is not None and not getattr(exact_fac, "is_woodbury_solver", False) and res_obj.H is not None:
                anchor_factor = exact_fac
                anchor_H = res_obj.H
                anchor_weights = masked_weights.copy()
                anchor_x = res_obj.x.copy()
                anchor_leverage = lev_arr
                anchor_removed_rows = []
            else:
                anchor_factor = None
                anchor_H = None
                anchor_weights = None
                anchor_x = None
                anchor_leverage = None
                anchor_removed_rows = []

        def _refresh_exact_factor_for_current() -> bool:
            """当当前解处于延迟低秩 Woodbury 状态时，在最新状态点补做 1 次精确 CHOLMOD 数值分解。"""
            nonlocal result, cur_factor, shared_aat_solver, shared_aat_plan
            if not getattr(result, "_factor_deferred", False) and not getattr(cur_factor, "is_woodbury_solver", False):
                return True
            if (
                result.H is not None
                and shared_aat_solver is not None
                and shared_aat_plan is not None
                and shared_aat_solver.last_cholmod_factor is not None
                and issparse(result.H)
                and tuple(result.H.shape) == shared_aat_plan.shape
                and int(result.H.nnz) == int(shared_aat_plan.h_indices.size)
            ):
                try:
                    t_ref = time.perf_counter() if self.profile_enabled else None
                    normal_operand, _ = shared_aat_plan.assemble(
                        result.H,
                        result.residual,
                        masked_weights,
                        uniform_weight=None,
                        weights_are_uniform=False,
                        weighted_residual=None,
                        assume_fixed_weights=False,
                        copy_rhs=False,
                        assume_pattern_matches=True,
                    )
                    shared_aat_solver.last_cholmod_factor.cholesky_AAt_inplace(normal_operand)
                    shared_aat_solver._last_normal_operand = normal_operand
                    cur_factor = shared_aat_solver.last_cholmod_factor
                    result._factor_deferred = False
                    result._inplace_factor_modified = True
                    self._last_estimate_cholmod_factor = (id(result), cur_factor)
                    if t_ref is not None:
                        self._record_profile_time("solve.linear_solve", time.perf_counter() - t_ref)
                    return True
                except Exception:
                    pass
            refined = self.estimate(
                base_plan_tables,
                x0=result.x,
                verbose=verbose,
                _defer_observability=need_slice_finalize,
                _weight_override=masked_weights if need_slice_finalize else None,
                _value_override=masked_values,
                _shared_aat_solver=shared_aat_solver,
                _shared_aat_plan=shared_aat_plan,
                _max_iter_cap=None,
            )
            result = refined
            cur_factor = _extract_ac_factor(result)
            return cur_factor is not None

        last_ext_exact_checked_len = -1

        def _ensure_exact_result(
            iter_cap: Optional[int] = None,
            *,
            allow_handoff: bool = False,
            skip_alm: bool = False,
        ) -> bool:
            """若当前解来自前期粗收敛早停或中间批删步数截断，则立即按原 tol 与用户指定 max_iter 严格精算，确保终轮零精度损失。"""
            nonlocal result, cur_factor, cur_leverage, full_normalized_valid, normalized
            need_refine = (
                getattr(result, "_coarse_stopped", False)
                or getattr(result, "_iter_capped", False)
                or ((not allow_handoff) and getattr(result, "_curv_stall_exited", False))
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
            )
            result = refined
            cur_factor = _extract_ac_factor(result)
            cur_leverage = None
            normalized = None
            full_normalized_valid = False
            _reset_anchor(result, cur_factor, None)
            return True

        need_slice_finalize = False
        cur_leverage = None
        normalized = None
        full_normalized_valid = False
        init_fast_done = False
        if huber_warmup_items:
            bad_items = huber_warmup_items
            normalized = None
            cur_leverage = None
            full_normalized_valid = False
            init_fast_done = True
        elif rm_profile.fast_init_screen_enabled and max_remove > 0 and cur_factor is not None and result.H is not None:
            init_screen_start = time.perf_counter() if self.profile_enabled else None
            init_r_thr = _current_fast_row_thr(result, base_weights, active_mask)
            init_status, init_rows, init_norms = screen_initial_bad_data_fast(
                result.residual,
                result.H,
                base_weights,
                base_is_pseudo,
                cur_factor,
                threshold,
                row_thresholds=init_r_thr,
            )
            if init_status == "fast_clean" and not getattr(result, "_coarse_stopped", False):
                bad_items = []
                normalized = init_norms
                cur_leverage = None
                full_normalized_valid = True
                init_fast_done = True
                if init_screen_start is not None:
                    self._record_profile_time("bad_data.total", time.perf_counter() - init_screen_start)
            elif init_status == "candidates":
                bad_items = []
                for r_pos, r_norm in zip(init_rows.tolist(), init_norms.tolist()):
                    meas = measurement_from_table_row(base_table, r_pos)
                    bad_items.append(
                        BadDataItem(
                            measurement=meas,
                            residual=float(result.residual[r_pos]),
                            normalized_residual=float(r_norm),
                            estimated_value=float(result.z_est[r_pos]),
                            measured_value=float(base_table.value[r_pos]),
                            row_pos=r_pos,
                        )
                    )
                bad_items = _filter_fast_bad_items(bad_items, result, base_weights, active_mask)
                normalized = None
                cur_leverage = None
                full_normalized_valid = False
                init_fast_done = bool(bad_items)
                if init_screen_start is not None:
                    dt = time.perf_counter() - init_screen_start
                    self._record_profile_time("bad_data.gain_inverse", dt)
                    self._record_profile_time("bad_data.total", dt)
        if not init_fast_done:
            if not getattr(result, "_coarse_stopped", False):
                bad_items, normalized = self.identify_bad_data(result, base_threshold)
            else:
                bad_items, normalized = self.identify_bad_data(result, base_threshold)
                if not bad_items:
                    _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True)
                    bad_items, normalized = self.identify_bad_data(result, base_threshold)
            lev_pair = getattr(self, "_last_leverage_cache", None)
            cur_leverage = lev_pair[1] if (isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(result)) else None
            thr_pair = getattr(self, "_last_adaptive_bad_threshold", None)
            if isinstance(thr_pair, tuple) and len(thr_pair) == 3 and thr_pair[0] == id(result):
                cur_row_thr = thr_pair[2]
            full_normalized_valid = True
        _reset_anchor(result, cur_factor, cur_leverage)

        def _prepare_woodbury_args(add_rows: Sequence[int], prev_x: np.ndarray, prev_H, prev_weights: np.ndarray):
            """决定本轮是否复用跨轮持久锚点低秩 Woodbury（累计移除 <=24 且相对锚点位移 <=5e-2）。"""
            add_list = [int(r) for r in add_rows]
            if (
                anchor_factor is not None
                and anchor_H is not None
                and anchor_weights is not None
                and anchor_x is not None
                and shared_aat_solver is not None
                and shared_aat_solver.last_cholmod_factor is anchor_factor
                and 1 <= len(anchor_removed_rows) + len(add_list) <= wb_max_rank
                and prev_x.size == anchor_x.size
            ):
                diff_anc = prev_x - anchor_x
                disp = float(np.max(np.abs(diff_anc))) if diff_anc.size else 0.0
                rms_disp = float(np.sqrt(float(np.dot(diff_anc, diff_anc)) / diff_anc.size)) if diff_anc.size else 0.0
                if disp <= 5e-2:
                    return anchor_removed_rows + add_list, anchor_weights, anchor_H, True, True
                if rms_disp <= 2e-3 and disp <= 0.35:
                    return anchor_removed_rows + add_list, anchor_weights, anchor_H, False, True
            if (
                cur_factor is not None
                and not getattr(cur_factor, "is_woodbury_solver", False)
                and prev_H is not None
                and 1 <= len(add_list) <= wb_max_rank
                and shared_aat_solver is not None
                and shared_aat_solver.last_cholmod_factor is cur_factor
            ):
                return add_list, prev_weights, prev_H, True, False
            return None, None, None, False, False

        def _finalize_masked_result(cur_res: EstimateResult, cur_fac, norm_arr, *, run_terminal_alm: bool = True):
            need_fin_alm = bool(getattr(cur_res, "_alm_skipped", False))
            eff_w_ac = masked_weights if need_slice_finalize else base_weights
            if (
                run_terminal_alm
                and (not need_fin_alm)
                and cur_res is not None
                and cur_res.residual is not None
                and cur_res.residual.size == eff_w_ac.size
            ):
                fin_tbl = self._common_measurement_plan_table(base_plan_tables).table
                if fin_tbl is not None and int(fin_tbl.idx.size) == eff_w_ac.size:
                    t_zi_r = np.flatnonzero(
                        (np.asarray(fin_tbl.device_type_code, dtype=np.int16) == DEVICE_TYPE_ACPowerBalance)
                        & np.asarray(fin_tbl.valid, dtype=bool)
                        & (eff_w_ac > 1.0e4)
                    )
                    if t_zi_r.size > 0:
                        t_zi_err = float(np.max(np.abs(cur_res.residual[t_zi_r])))
                        if np.isfinite(t_zi_err) and t_zi_err > 5.0e-5:
                            need_fin_alm = True
            if (
                run_terminal_alm
                and need_fin_alm
                and (
                    cur_res.converged
                    or (np.isfinite(cur_res.objective) and float(cur_res.max_correction) <= 0.1)
                )
            ):
                cur_res = self._apply_ac_terminal_projection(
                    cur_res,
                    base_plan_tables,
                    eff_w_ac,
                    value_override=masked_values,
                )
                cur_fac = None
            if not need_slice_finalize:
                return cur_res, norm_arr
            keep_rows = np.flatnonzero(active_mask)
            sliced_tables = self._slice_measurement_plan_tables(base_plan_tables, keep_rows)
            sliced_table = self._common_measurement_plan_table(sliced_tables).table
            if weight_boosted:
                synced_weights = masked_weights[keep_rows]
                sliced_table.weight[:] = synced_weights
                for plan_tbl in sliced_tables.values():
                    if getattr(plan_tbl, "table", None) is sliced_table and getattr(plan_tbl, "weight", None) is not None and plan_tbl.weight is not sliced_table.weight:
                        plan_tbl.weight[:] = synced_weights
            sliced_H = cur_res.H.tocsr()[keep_rows] if issparse(cur_res.H) else (cur_res.H[keep_rows] if cur_res.H is not None else None)
            sliced_res_vec = cur_res.residual[keep_rows].copy()
            sliced_z_est = cur_res.z_est[keep_rows].copy()
            obs = cur_res.observability
            if obs is not None and obs.measurement_count != int(keep_rows.size):
                obs = ObservabilityResult(
                    observable=obs.observable,
                    rank=obs.rank,
                    state_count=obs.state_count,
                    measurement_count=int(keep_rows.size),
                    deficiency=obs.deficiency,
                    singular_values=obs.singular_values,
                    weak_states=obs.weak_states,
                )
            final_res = EstimateResult(
                converged=cur_res.converged,
                iterations=cur_res.iterations,
                objective=cur_res.objective,
                max_correction=cur_res.max_correction,
                residual_inf=float(np.linalg.norm(sliced_res_vec, np.inf)) if sliced_res_vec.size else 0.0,
                x=cur_res.x,
                z_est=sliced_z_est,
                residual=sliced_res_vec,
                H=sliced_H,
                gain=cur_res.gain,
                measurements=cur_res.measurements,
                observability=obs,
                measurement_plan_tables=sliced_tables,
                measurement_table=sliced_table,
            )
            exact_fac_only = (
                cur_fac
                if (cur_fac is not None and not getattr(cur_fac, "is_woodbury_solver", False))
                else None
            )
            self._last_estimate_cholmod_factor = (id(final_res), exact_fac_only) if exact_fac_only is not None else None
            prev_lin_p = getattr(self, "_last_estimate_linear_factor", None)
            if isinstance(prev_lin_p, tuple) and len(prev_lin_p) == 2 and prev_lin_p[0] == id(cur_res) and prev_lin_p[1] is not None:
                self._last_estimate_linear_factor = (id(final_res), prev_lin_p[1])
            sliced_norm = norm_arr[keep_rows] if (norm_arr is not None and np.asarray(norm_arr).size == n_base) else norm_arr
            return final_res, sliced_norm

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
            t_obs = getattr(trial_res, "observability", None)
            if t_obs is not None and not t_obs.observable:
                return True
            prev_spd_bad = bool(getattr(prev_res, "_undamped_spd_failed", False))
            trial_spd_bad = bool(getattr(trial_res, "_undamped_spd_failed", False))
            skip_large_rank_chk = (
                self.n_state >= 5000
                and not trial_spd_bad
                and (
                    bool(getattr(trial_res, "_iter_capped", False))
                    or bool(getattr(trial_res, "_coarse_stopped", False))
                )
            )
            if (trial_spd_bad or (not trial_res.converged)) and not skip_large_rank_chk:
                H_chk = trial_res.H if trial_res.H is not None else prev_res.H
                if H_chk is not None and int(H_chk.shape[0]) == n_base:
                    if not check_active_structural_full_rank(H_chk, active_mask, masked_weights):
                        return True
            if trial_spd_bad and not prev_spd_bad:
                return True
            return False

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
                if float(vp.min()) < float(self.voltage_min) + 0.03 or float(vp.max()) > float(self.voltage_max) - 0.03:
                    return False
            if self.n_angle > 0:
                ap = xv[: self.n_angle]
                if float(ap.min()) < float(self.angle_min_rad) + 0.1 or float(ap.max()) > float(self.angle_max_rad) - 0.1:
                    return False
            if self.n_state > self.base_switch_re and xv.size > self.base_switch_re:
                if float(np.max(np.abs(xv[self.base_switch_re :]))) > 20.0:
                    return False
            return True

        def _warm_start_x0(res_obj: EstimateResult, fallback_x0: np.ndarray) -> Tuple[np.ndarray, bool]:
            """构造删坏后重算初值：局部复位贴墙母线电压与大幅逃逸的显式辅助功率/开关电流状态。"""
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
            if self.base_switch_re > self.n_angle:
                vp = xv[self.n_angle : self.base_switch_re]
                pin_mask = (vp < float(self.voltage_min) + 0.03) | (vp > float(self.voltage_max) - 0.03)
                if np.any(pin_mask):
                    clean_x = xv.copy()
                    v_nom = float(np.clip(1.0, float(self.voltage_min) + 0.05, float(self.voltage_max) - 0.05))
                    clean_x[self.n_angle : self.base_switch_re][pin_mask] = v_nom
            if self.n_state > self.base_switch_re and xv.size == fallback_x0.size:
                aux_cur = xv[self.base_switch_re :]
                aux_ref = fallback_x0[self.base_switch_re :]
                esc_mask = np.abs(aux_cur - aux_ref) > 15.0
                if np.any(esc_mask):
                    if clean_x is None:
                        clean_x = xv.copy()
                    clean_x[self.base_switch_re :][esc_mask] = aux_ref[esc_mask]
            if clean_x is not None:
                return clean_x, True
            return fallback_x0, True

        def _try_boundary_node_rescue_once() -> bool:
            """当常规坏数据剔除结束仍未收敛且存在贴边电压节点或大幅逃逸辅助状态时，执行两级自救：
            1) 沿贴边/逃逸状态关联失衡方程反查被掩蔽的高杠杆真实坏数据（含零阻抗开关粗差）并安全剔除；
            2) 若无高杠杆坏数据失衡，仅对贴边盲节点自身的电压伪量测局部抬升权重（×10，上限 10.0）重算。
            """
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal need_slice_finalize, weight_boosted, shared_aat_solver, masked_values
            nonlocal unconverged_stall_rounds, unconverged_total_rounds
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
                (vx <= float(self.voltage_min) + 0.02) | (vx >= float(self.voltage_max) - 0.02)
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
                    lo_cert_ac = np.full(n_v_ac, float(self.voltage_min), dtype=np.float64)
                    hi_cert_ac = np.full(n_v_ac, float(self.voltage_max), dtype=np.float64)
                    prot_cert_ac = (
                        (~active_mask)
                        | base_is_pseudo
                        | (dt_arr == DEVICE_TYPE_ACPowerBalance)
                        | (masked_weights <= 1e-3)
                        | (masked_weights > 1.0e5)
                    )
                    cert_rows_ac, cert_str_ac = bound_infeasibility_certificate_rows(
                        H_csc,
                        result.residual,
                        masked_weights,
                        vx,
                        lo_cert_ac,
                        hi_cert_ac,
                        protected_mask=prot_cert_ac,
                        col_offset=int(self.n_angle),
                        tol_rel=0.02,
                    )
                    for r_i in cert_rows_ac:
                        if int(mt_arr[r_i]) in VOLTAGE_PSEUDO_MEAS_TYPE_CODES:
                            continue
                        sc_cert = float(cert_str_ac[r_i])
                        if sc_cert > max(float(threshold), rescue_score_floor, 3.0):
                            meas_cand = measurement_from_table_row(base_table, r_i)
                            if (int(meas_cand.idx), str(meas_cand.name)) not in protected_keys:
                                item_c = (1.0e6 + sc_cert, r_i, meas_cand)
                                per_bus_top[r_i] = item_c
                                all_cand_map[r_i] = item_c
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
                                and masked_weights[r_i] > 0.0
                                and not _is_critical_leverage_row(r_i)
                            ):
                                meas_cand = measurement_from_table_row(base_table, r_i)
                                if (int(meas_cand.idx), str(meas_cand.name)) not in protected_keys:
                                    res_abs = abs(float(result.residual[r_i])) if result.residual is not None else 0.0
                                    score = max(abs(float(val_arr[r_i])), res_abs) * float(np.sqrt(masked_weights[r_i]))
                                    if score < rescue_score_floor:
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
                    if len(batch_cands) >= 2 and (int(np.count_nonzero(active_mask)) - len(batch_cands)) >= self.n_state:
                        b_rows = [item[1] for item in batch_cands]
                        for r_i in b_rows:
                            masked_weights[r_i] = 0.0
                            active_mask[r_i] = False
                        trial_res = self.estimate(
                            base_plan_tables,
                            x0=rescue_x0,
                            verbose=verbose,
                            _defer_observability=True,
                            _weight_override=masked_weights,
                            _value_override=masked_values,
                            _shared_aat_solver=shared_aat_solver,
                            _shared_aat_plan=shared_aat_plan,
                            _max_iter_cap=min(int(self.max_iter), 25),
                        )
                        trial_obj = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
                        rejected = _removal_causes_singularity(trial_res, result) or (
                            (not trial_res.converged) and (not _unconv_obj_improved(prev_obj, trial_obj))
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
                            fac_p = getattr(self, "_last_estimate_cholmod_factor", None)
                            cur_factor = fac_p[1] if (isinstance(fac_p, tuple) and len(fac_p) == 2 and fac_p[0] == id(result)) else None
                            cur_leverage = None
                            _reset_anchor(result, cur_factor, None)
                            bad_items = []
                            normalized = None
                            full_normalized_valid = False
                            unconverged_stall_rounds = 0
                            if result.converged:
                                unconverged_total_rounds = 0
                            return True
                        for r_i in b_rows:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                        if shared_aat_solver is not None and not shared_aat_solver.has_usable_backend():
                            shared_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
                    cand_real = sorted(all_cand_map.values(), key=lambda item: item[0], reverse=True)
                    for _, r_i, meas_cand in cand_real[:6]:
                        if int(np.count_nonzero(active_mask)) - 1 < self.n_state:
                            protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                            continue
                        if col_deg_rescue is not None:
                            safe_s, _ = filter_batch_preserving_column_coverage(H_csr, [r_i], col_deg_rescue)
                            if not safe_s:
                                protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                                continue
                        masked_weights[r_i] = 0.0
                        active_mask[r_i] = False
                        trial_res = self.estimate(
                            base_plan_tables,
                            x0=rescue_x0,
                            verbose=verbose,
                            _defer_observability=True,
                            _weight_override=masked_weights,
                            _value_override=masked_values,
                            _shared_aat_solver=shared_aat_solver,
                            _shared_aat_plan=shared_aat_plan,
                            _max_iter_cap=min(int(self.max_iter), 25),
                        )
                        trial_obj = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
                        rejected = _removal_causes_singularity(trial_res, result) or (
                            (not trial_res.converged) and (not _unconv_obj_improved(prev_obj, trial_obj))
                        )
                        if rejected:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                            protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                            if shared_aat_solver is not None and not shared_aat_solver.has_usable_backend():
                                shared_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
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
                        fac_p = getattr(self, "_last_estimate_cholmod_factor", None)
                        cur_factor = fac_p[1] if (isinstance(fac_p, tuple) and len(fac_p) == 2 and fac_p[0] == id(result)) else None
                        cur_leverage = None
                        _reset_anchor(result, cur_factor, None)
                        bad_items = []
                        normalized = None
                        full_normalized_valid = False
                        unconverged_stall_rounds = 0
                        if result.converged:
                            unconverged_total_rounds = 0
                        return True

            v_lo_phys = float(self.voltage_min)
            v_hi_phys = float(self.voltage_max)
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
                                boosted = True
            if not boosted:
                return False
            weight_boosted = True
            need_slice_finalize = True
            trial_res = self.estimate(
                base_plan_tables,
                x0=rescue_x0,
                verbose=verbose,
                _defer_observability=True,
                _weight_override=masked_weights,
                _value_override=masked_values,
                _shared_aat_solver=shared_aat_solver,
                _shared_aat_plan=shared_aat_plan,
                _max_iter_cap=min(int(self.max_iter), 25),
            )
            result = trial_res
            fac_p = getattr(self, "_last_estimate_cholmod_factor", None)
            cur_factor = fac_p[1] if (isinstance(fac_p, tuple) and len(fac_p) == 2 and fac_p[0] == id(result)) else None
            cur_leverage = None
            _reset_anchor(result, cur_factor, None)
            bad_items = []
            normalized = None
            full_normalized_valid = False
            unconverged_stall_rounds = 0
            if result.converged:
                unconverged_total_rounds = 0
            return True

        def _try_boundary_node_rescue() -> bool:
            """单次贴边自救会话：最多连续推进 2~3 个子步直至收敛或全网无贴边，并刷新安全锚定初值 x0。"""
            nonlocal x0
            any_progressed = False
            sub_lim = 2 if self.n_state >= 10000 else 3
            for _sub in range(sub_lim):
                if not _try_boundary_node_rescue_once():
                    break
                any_progressed = True
                if result.converged:
                    break
            if any_progressed and _can_warm_start_from(result):
                x0 = result.x.copy()
            return any_progressed

        flat_fallback_tried = bool(self.flat_start)
        warm_cont_tried = False

        def _try_warm_continuation() -> bool:
            """若在当前活跃量测集上跑满 max_iter 仍未收敛，局部复位贴墙电压与逃逸辅助状态后清零阻尼续跑一次。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal x0, warm_cont_tried, unconverged_stall_rounds, unconverged_total_rounds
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
                pin_v_m = (vp < float(self.voltage_min) + 0.03) | (vp > float(self.voltage_max) - 0.03)
                if np.any(pin_v_m):
                    v_nom = float(np.clip(1.0, float(self.voltage_min) + 0.05, float(self.voltage_max) - 0.05))
                    cont_x0[self.n_angle : self.base_switch_re][pin_v_m] = v_nom
            if self.n_state > self.base_switch_re and xv.size == x0.size:
                esc_m = np.abs(cont_x0[self.base_switch_re :] - x0[self.base_switch_re :]) > 20.0
                if np.any(esc_m):
                    cont_x0[self.base_switch_re :][esc_m] = x0[self.base_switch_re :][esc_m]
            warm_cont_tried = True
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
                _skip_terminal_alm=(self.n_state >= 5000),
                _max_iter_cap=(30 if (self.n_state >= 200 and 30 < int(self.max_iter)) else None),
            )
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            cont_obj = float(cont_res.objective) if np.isfinite(cont_res.objective) else float("inf")
            if not (cont_res.converged or (np.isfinite(cont_obj) and cont_obj < 0.95 * prev_obj)):
                return False
            result = cont_res
            if _can_warm_start_from(result):
                x0 = result.x.copy()
            fac_p = getattr(self, "_last_estimate_cholmod_factor", None)
            cur_factor = fac_p[1] if (isinstance(fac_p, tuple) and len(fac_p) == 2 and fac_p[0] == id(result)) else None
            cur_leverage = None
            _reset_anchor(result, cur_factor, None)
            bad_items = []
            normalized = None
            full_normalized_valid = False
            unconverged_stall_rounds = 0
            unconverged_total_rounds = 0
            return True

        def _try_flat_start_fallback() -> bool:
            """热启动叠加坏数据落入局部极小未收敛时，在当前活跃量测集上执行一次平启动兜底重算。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal x0, flat_fallback_tried, unconverged_stall_rounds, unconverged_total_rounds
            if result.converged or flat_fallback_tried:
                return False
            flat_fallback_tried = True
            x_flat = self.initial_state(flat=True)
            flat_res = self.estimate(
                base_plan_tables,
                x0=x_flat,
                verbose=verbose,
                _defer_observability=True,
                _weight_override=masked_weights,
                _value_override=masked_values,
                _shared_aat_solver=shared_aat_solver,
                _shared_aat_plan=shared_aat_plan,
                _skip_terminal_alm=(self.n_state >= 5000),
                _max_iter_cap=(36 if (self.n_state >= 200 and 36 < int(self.max_iter)) else None),
            )
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj = float(flat_res.objective) if np.isfinite(flat_res.objective) else float("inf")
            if not (flat_res.converged or (np.isfinite(flat_obj) and flat_obj < 0.8 * prev_obj)):
                return False
            result = flat_res
            if _can_warm_start_from(result):
                x0 = result.x.copy()
            fac_p = getattr(self, "_last_estimate_cholmod_factor", None)
            cur_factor = fac_p[1] if (isinstance(fac_p, tuple) and len(fac_p) == 2 and fac_p[0] == id(result)) else None
            cur_leverage = None
            _reset_anchor(result, cur_factor, None)
            bad_items = []
            normalized = None
            full_normalized_valid = False
            unconverged_stall_rounds = 0
            unconverged_total_rounds = 0
            return True

        def _prioritize_unconverged_candidates(cands: List[BadDataItem]) -> List[BadDataItem]:
            """未收敛态下抑制近临界健康测点因 1-h_ii -> 0 放大的假阳性，优先按加权残差 sqrt(w)*|r| 剔除显性坏数据。"""
            if result.converged or len(cands) <= 1:
                return cands
            scored = []
            for item in cands:
                rp = int(getattr(item, "row_pos", -1))
                w_i = float(masked_weights[rp]) if 0 <= rp < n_base else float(getattr(item.measurement, "weight", 0.0))
                r_i = (
                    float(result.residual[rp])
                    if (result.residual is not None and 0 <= rp < result.residual.size)
                    else float(item.residual)
                )
                scored.append((abs(r_i) * float(np.sqrt(max(w_i, 0.0))), item))
            strong = [pair for pair in scored if pair[0] > float(threshold)]
            chosen = strong if strong else scored
            chosen.sort(key=lambda pair: pair[0], reverse=True)
            return [pair[1] for pair in chosen]

        def _try_ac_secant_convexification(*, for_bdr_recovery: bool = False) -> bool:
            """残余离群分桶定权 Cauchy-Lorentz 二次衰减割线凸化镇定（无硬编码步数截断，严格遵守用户 max_iter）。"""
            nonlocal result, cur_factor, cur_leverage, normalized, full_normalized_valid, x0
            if (
                result.converged
                or result.x is None
                or not np.all(np.isfinite(result.x))
                or result.residual is None
                or result.residual.size != n_base
            ):
                return False
            dt_sec_ac = np.asarray(base_table.device_type_code, dtype=np.int16)
            st_sec_ac = measurement_table_status_code(base_table)
            real_sec_ac = (
                active_mask
                & (st_sec_ac != MEAS_STATUS_PSEUDO)
                & (dt_sec_ac != DEVICE_TYPE_ACPowerBalance)
                & (masked_weights > 1.0e-3)
                & (masked_weights <= 1.0e5)
            )
            if int(np.count_nonzero(real_sec_ac)) < 6:
                return False
            cur_x_sec = result.x
            cur_res_sec = result.residual
            w_work_sec = masked_weights.copy()
            r_idx_all = np.flatnonzero(real_sec_ac)
            b_ids_ac = np.floor(np.log10(np.maximum(w_work_sec[r_idx_all], 1.0e-12)) / 2.0).astype(np.int64)
            uniq_b_ac = np.unique(b_ids_ac)
            for stg_ac_i, c_mult_ac in enumerate((3.6, 2.4, 1.8)):
                any_out_ac = False
                for b_val in uniq_b_ac:
                    sub_rows = r_idx_all[b_ids_ac == b_val]
                    if sub_rows.size < 4:
                        continue
                    u_sub = np.sqrt(w_work_sec[sub_rows]) * np.abs(cur_res_sec[sub_rows])
                    bg_sub = max(1.0, robust_half_normal_scale(u_sub))
                    c_sub = c_mult_ac * bg_sub
                    out_sub = u_sub > c_sub
                    if not np.any(out_sub):
                        continue
                    any_out_ac = True
                    hit_r = sub_rows[out_sub]
                    ratio_sq = (u_sub[out_sub] / np.maximum(c_sub, 1.0e-12)) ** 2
                    atten_ac = np.maximum(1.0 / (1.0 + ratio_sq), 1.0e-4)
                    w_work_sec[hit_r] *= atten_ac
                if not any_out_ac:
                    break
                # 严禁开启 _skip_terminal_alm=True（否则会触发 coarse 非精确早停掐断割线凸化收敛）
                sec_ac_res = self.estimate(
                    base_plan_tables,
                    x0=cur_x_sec,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=w_work_sec,
                    _value_override=masked_values,
                    _shared_aat_solver=shared_aat_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _hint_lm_damping=0.0,
                    _skip_terminal_alm=False,
                    _max_iter_cap=None,
                    _allow_curvature_stall_handoff=(2 if stg_ac_i < 2 else False),
                )
                if sec_ac_res.converged:
                    sec_ac_res.objective = float(np.dot(masked_weights, sec_ac_res.residual * sec_ac_res.residual))
                    result = sec_ac_res
                    if _can_warm_start_from(result):
                        x0 = result.x.copy()
                    # 割线凸化使用软化权重 w_work_sec，用于 BDR 复检前必须清空缓存因子以便按真实 masked_weights 重建杠杆
                    if for_bdr_recovery:
                        cur_factor = None
                        cur_leverage = None
                        normalized = None
                        self._last_estimate_cholmod_factor = None
                        self._last_estimate_linear_factor = None
                        _reset_anchor(result, None, None)
                    else:
                        cur_factor = _extract_ac_factor(result)
                    full_normalized_valid = False
                    return True
                if sec_ac_res.x is not None and np.all(np.isfinite(sec_ac_res.x)) and sec_ac_res.residual is not None:
                    cur_x_sec = sec_ac_res.x
                    cur_res_sec = sec_ac_res.residual
            return False

        micro_stall_streak = 0
        best_tail_peak_q = float("inf")
        unconv_bdr_recovery_used = 0
        while True:
            if len(removed) >= burst_max_remove:
                if rescue_rounds < 6 and _try_boundary_node_rescue():
                    rescue_rounds += 1
                    continue
                if _try_flat_start_fallback():
                    continue
                break
            if self.n_state >= 10000 and round_idx >= 20 and micro_stall_streak >= 4:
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
                and (
                    (
                        (not bool(getattr(result, "_coarse_stopped", False)))
                        and (not bool(getattr(result, "_iter_capped", False)))
                        and (unconverged_stall_rounds >= 8 or unconverged_total_rounds >= 20)
                    )
                    or (self.n_state >= 5000 and round_idx >= 24)
                )
            ):
                if rescue_rounds < 6 and _try_boundary_node_rescue():
                    rescue_rounds += 1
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
                        iter_cap=(min(int(self.max_iter), 36) if (self.n_state >= 200 and 36 < int(self.max_iter)) else None),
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
                    final_res, _ = _finalize_masked_result(result, cur_factor, None, run_terminal_alm=False)
                    bad_items, normalized = self.identify_bad_data(final_res, base_threshold)
                    full_normalized_valid = True
                    # 将切片后的 row_pos 与精确杠杆缓存映射回基础表行号，供后续 Block Woodbury 传播复用
                    keep_rows_cur = np.flatnonzero(active_mask)
                    lev_pair = getattr(self, "_last_leverage_cache", None)
                    if isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(final_res) and lev_pair[1] is not None:
                        full_lev = np.zeros(n_base, dtype=np.float64)
                        full_lev[keep_rows_cur] = lev_pair[1]
                        cur_leverage = full_lev
                    thr_pair = getattr(self, "_last_adaptive_bad_threshold", None)
                    if isinstance(thr_pair, tuple) and len(thr_pair) == 3 and thr_pair[0] == id(final_res):
                        if thr_pair[2] is not None:
                            full_thr = np.full(n_base, float(thr_pair[1]), dtype=np.float64)
                            full_thr[keep_rows_cur] = thr_pair[2]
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
                        if result.converged:
                            final_res, _ = _finalize_masked_result(result, cur_factor, None, run_terminal_alm=True)
                            populate_bad_data_device_names(bad_items, self.measurement_device_names)
                            populate_bad_data_device_names(removed, self.measurement_device_names)
                            self._last_bad_data_cache = (id(final_res), float(base_threshold), list(bad_items), normalized)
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
                        (getattr(result, "_coarse_stopped", False) or getattr(result, "_iter_capped", False))
                        and last_ext_exact_checked_len != len(removed)
                    ):
                        last_ext_exact_checked_len = len(removed)
                        _ensure_exact_result(
                            iter_cap=(min(int(self.max_iter), 36) if (self.n_state >= 200 and 36 < int(self.max_iter)) else None),
                            allow_handoff=True,
                            skip_alm=True,
                        )
                        bad_items = []
                        continue
                    if not full_normalized_valid:
                        bad_items = []
                        continue
                    if rescue_rounds < 6 and _try_boundary_node_rescue():
                        rescue_rounds += 1
                        continue
                    if _try_flat_start_fallback():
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
                """对已接受的批删/单删结果执行低成本筛查，并在延迟 Woodbury 遇终轮认证时自动刷新精确因子。"""
                nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
                nonlocal anchor_factor, anchor_H, anchor_weights, anchor_x, anchor_leverage, anchor_removed_rows
                nonlocal last_ext_exact_checked_len
                trial_factor = _extract_ac_factor(result)
                trial_deferred = (
                    bool(getattr(result, "_factor_deferred", False))
                    and not bool(getattr(result, "_inplace_factor_modified", True))
                    and getattr(trial_factor, "is_woodbury_solver", False)
                )
                if trial_deferred:
                    if used_anchor_wb and wb_cum_rows is not None:
                        anchor_removed_rows = list(wb_cum_rows)
                    else:
                        # 刚从精确 cur_factor 起步进入延迟态，固化该精确因子为跨轮锚点
                        anchor_factor = cur_factor
                        anchor_H = prev_H_in
                        anchor_weights = prev_weights_in.copy()
                        anchor_x = prev_x_in.copy()
                        anchor_leverage = cur_leverage
                        anchor_removed_rows = [int(r) for r in add_rows]
                state_delta = float(np.max(np.abs(result.x - prev_x_in))) if prev_x_in.size else 0.0
                rem_arg = int(add_rows[0]) if len(add_rows) == 1 else list(add_rows)
                use_anc_direct_prop = (
                    trial_deferred
                    and anchor_leverage is not None
                    and anchor_factor is not None
                    and anchor_H is not None
                    and anchor_weights is not None
                    and anchor_x is not None
                    and len(anchor_removed_rows) > 0
                    and getattr(trial_factor, "_factor", None) is anchor_factor
                    and anchor_x.size == result.x.size
                )
                screen_start = time.perf_counter() if self.profile_enabled else None
                fast_r_thr = _current_fast_row_thr(result, masked_weights, active_mask)
                if use_anc_direct_prop:
                    anc_dx_vec = result.x - anchor_x
                    anc_dx_inf = float(np.max(np.abs(anc_dx_vec))) if anc_dx_vec.size else 0.0
                    anc_rem_arg = int(anchor_removed_rows[0]) if len(anchor_removed_rows) == 1 else list(anchor_removed_rows)
                    status, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
                        anchor_leverage,
                        anchor_H,
                        anchor_weights,
                        anc_rem_arg,
                        anchor_factor,
                        result.residual,
                        result.H,
                        masked_weights,
                        base_is_pseudo,
                        trial_factor,
                        threshold,
                        state_delta_inf=anc_dx_inf,
                        state_delta_vec=anc_dx_vec,
                        active_mask=active_mask,
                        row_thresholds=fast_r_thr,
                        keep_shape=True,
                        allow_fast_final_verify=fast_final_verify,
                        u_col_cache=anchor_u_cache,
                    )
                else:
                    status, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
                        cur_leverage,
                        prev_H_in,
                        prev_weights_in,
                        rem_arg,
                        cur_factor,
                        result.residual,
                        result.H,
                        masked_weights,
                        base_is_pseudo,
                        trial_factor,
                        threshold,
                        state_delta_inf=state_delta,
                        state_delta_vec=(result.x - prev_x_in) if prev_x_in.size else None,
                        active_mask=active_mask,
                        row_thresholds=fast_r_thr,
                        keep_shape=True,
                        allow_fast_final_verify=fast_final_verify,
                    )
                if status == "need_full" and trial_deferred:
                    # 延迟低秩态遇到潜在终轮/超差：先补做 1 次精确 CHOLMOD 数值分解，
                    # 再以精确因子从持久锚点一次性 Block Woodbury 传播复核，避免昂贵的全量选元求逆。
                    saved_anc_lev = anchor_leverage
                    saved_anc_H = anchor_H
                    saved_anc_w = anchor_weights
                    saved_anc_x = anchor_x
                    saved_anc_rows = list(anchor_removed_rows)
                    cur_factor = trial_factor
                    if _refresh_exact_factor_for_current():
                        trial_factor = cur_factor
                        trial_deferred = False
                        if (
                            saved_anc_lev is not None
                            and saved_anc_H is not None
                            and saved_anc_w is not None
                            and saved_anc_x is not None
                            and 1 <= len(saved_anc_rows) <= wb_max_rank
                        ):
                            anc_delta_vec = (result.x - saved_anc_x) if saved_anc_x.size == result.x.size else None
                            anc_delta_inf = float(np.max(np.abs(anc_delta_vec))) if (anc_delta_vec is not None and anc_delta_vec.size) else 0.0
                            anc_rem_arg = int(saved_anc_rows[0]) if len(saved_anc_rows) == 1 else saved_anc_rows
                            status, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
                                saved_anc_lev,
                                saved_anc_H,
                                saved_anc_w,
                                anc_rem_arg,
                                trial_factor,
                                result.residual,
                                result.H,
                                masked_weights,
                                base_is_pseudo,
                                trial_factor,
                                threshold,
                                state_delta_inf=anc_delta_inf,
                                state_delta_vec=anc_delta_vec,
                                active_mask=active_mask,
                                row_thresholds=fast_r_thr,
                                keep_shape=True,
                                allow_fast_final_verify=fast_final_verify,
                            )
                if status in ("fast_clean", "verified_clean") and not trial_coarse:
                    bad_items = []
                    normalized = hit_norms
                    cur_leverage = prop_lev
                    cur_factor = trial_factor
                    full_normalized_valid = True
                    if not trial_deferred:
                        _reset_anchor(result, cur_factor, cur_leverage)
                    if screen_start is not None:
                        dt = time.perf_counter() - screen_start
                        if status == "verified_clean":
                            self._record_profile_time("bad_data.gain_inverse", dt)
                        self._record_profile_time("bad_data.total", dt)
                    return None
                if status == "candidates":
                    bad_items = []
                    for r_pos, r_norm in zip(hit_rows.tolist(), hit_norms.tolist()):
                        meas = measurement_from_table_row(base_table, r_pos)
                        bad_items.append(
                            BadDataItem(
                                measurement=meas,
                                residual=float(result.residual[r_pos]),
                                normalized_residual=float(r_norm),
                                estimated_value=float(result.z_est[r_pos]),
                                measured_value=float(base_table.value[r_pos]),
                                row_pos=r_pos,
                            )
                        )
                    bad_items = _filter_fast_bad_items(bad_items, result, masked_weights, active_mask)
                    normalized = None
                    cur_leverage = prop_lev
                    cur_factor = trial_factor
                    full_normalized_valid = False
                    if not trial_deferred:
                        _reset_anchor(result, cur_factor, cur_leverage)
                    if screen_start is not None:
                        dt = time.perf_counter() - screen_start
                        self._record_profile_time("bad_data.gain_inverse", dt)
                        self._record_profile_time("bad_data.total", dt)
                    return None
                cur_factor = trial_factor
                if _refresh_exact_factor_for_current():
                    trial_factor = cur_factor
                keep_rows_cur = np.flatnonzero(active_mask)
                sliced_res, _ = _finalize_masked_result(result, trial_factor, None, run_terminal_alm=False)
                bad_items, normalized_sliced = self.identify_bad_data(sliced_res, base_threshold)
                if not bad_items and (getattr(result, "_coarse_stopped", False) or getattr(result, "_iter_capped", False)) and last_ext_exact_checked_len != len(removed):
                    last_ext_exact_checked_len = len(removed)
                    if _ensure_exact_result(
                        iter_cap=(min(int(self.max_iter), 36) if (self.n_state >= 200 and 36 < int(self.max_iter)) else None),
                        allow_handoff=True,
                        skip_alm=True,
                    ):
                        trial_factor = cur_factor
                        sliced_res, _ = _finalize_masked_result(result, trial_factor, None, run_terminal_alm=False)
                        bad_items, normalized_sliced = self.identify_bad_data(sliced_res, base_threshold)
                lev_pair = getattr(self, "_last_leverage_cache", None)
                if isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(sliced_res) and lev_pair[1] is not None:
                    full_lev = np.zeros(n_base, dtype=np.float64)
                    full_lev[keep_rows_cur] = lev_pair[1]
                    cur_leverage = full_lev
                else:
                    cur_leverage = None
                thr_pair = getattr(self, "_last_adaptive_bad_threshold", None)
                if isinstance(thr_pair, tuple) and len(thr_pair) == 3 and thr_pair[0] == id(sliced_res):
                    if thr_pair[2] is not None:
                        full_thr = np.full(n_base, float(thr_pair[1]), dtype=np.float64)
                        full_thr[keep_rows_cur] = thr_pair[2]
                        cur_row_thr = full_thr
                    else:
                        cur_row_thr = None
                cur_factor = trial_factor
                _reset_anchor(result, cur_factor, cur_leverage)
                if not bad_items:
                    if result.converged:
                        sliced_res, _ = _finalize_masked_result(result, cur_factor, None, run_terminal_alm=True)
                        self._last_bad_data_cache = (id(sliced_res), float(base_threshold), [], normalized_sliced)
                        return sliced_res
                    normalized = None
                    full_normalized_valid = True
                    return None
                for item in bad_items:
                    item.row_pos = int(keep_rows_cur[int(item.row_pos)])
                normalized = np.zeros(n_base, dtype=np.float64)
                normalized[keep_rows_cur] = normalized_sliced
                full_normalized_valid = True
                return None

            accepted_removal = False
            if (
                full_normalized_valid
                and len(candidates) >= 2
                and cur_factor is not None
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
                        cur_factor,
                        threshold,
                        is_pseudo=base_is_pseudo,
                        row_thresholds=cur_row_thr,
                        preserve_exact_unmasked=True,
                    )
                    if dec_rows.size > 0:
                        reordered_ac: List[BadDataItem] = []
                        for r_d, n_d in zip(dec_rows.tolist(), dec_norms.tolist()):
                            it_d = ac_cand_map.get(int(r_d))
                            if it_d is not None:
                                it_d.normalized_residual = float(n_d)
                                reordered_ac.append(it_d)
                        if reordered_ac:
                            candidates = _prioritize_unconverged_candidates(reordered_ac)
            auto_burst_mode = (
                (_raw_max_remove is None and self.params.max_remove is None)
                and _meas_cap_base >= 300
                and burst_max_per_round > max_remove_per_round
                and sum(1 for it in candidates if float(it.normalized_residual) >= ext_norm_floor) > max_remove_per_round
            )
            eff_total_cap = (
                burst_max_remove
                if (severe_burst_only or auto_burst_mode)
                else (ext_max_remove if extreme_only_mode else max_remove)
            )
            eff_round_cap = (
                burst_max_per_round
                if auto_burst_mode
                else (ext_max_per_round if extreme_only_mode else max_remove_per_round)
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
                            )
                            if re_ac:
                                prev_ac_obj = float(result.objective) if np.isfinite(result.objective) else np.inf
                                prev_ac_w = [(rc_i, float(masked_weights[rc_i]), float(effective_base_weights[rc_i])) for rc_i, _ in re_ac]
                                for rc_i, nw_i in re_ac:
                                    masked_weights[rc_i] = nw_i
                                    effective_base_weights[rc_i] = nw_i
                                re_x0, _ = _warm_start_x0(result, x0)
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
                                if np.isfinite(re_res_ac.objective) and (
                                    not np.isfinite(prev_ac_obj) or re_res_ac.objective < 0.80 * prev_ac_obj
                                ):
                                    result = re_res_ac
                                    need_slice_finalize = True
                                    fac_p_r = getattr(self, "_last_estimate_cholmod_factor", None)
                                    cur_factor = fac_p_r[1] if (isinstance(fac_p_r, tuple) and len(fac_p_r) == 2 and fac_p_r[0] == id(result)) else None
                                    cur_leverage = None
                                    _reset_anchor(result, cur_factor, None)
                                    bad_items = []
                                    normalized = None
                                    full_normalized_valid = False
                                    continue
                                for rc_i, ow_m, ow_e in prev_ac_w:
                                    masked_weights[rc_i] = ow_m
                                    effective_base_weights[rc_i] = ow_e
                    valid_cands = [valid_cands[up_i] for up_i in usable_ac_p]
                if len(valid_cands) >= 2:
                    cands_norms = [float(it.normalized_residual) for it in valid_cands]
                    batch_min_norm = float(threshold)
                    use_fast_hops = _meas_cap_base >= 300 and (
                        auto_burst_mode or (_raw_max_remove is None and self.params.max_remove is None)
                    )
                    batch_hops = (
                        1
                        if (use_fast_hops and len(valid_cands) >= 32 and cands_norms[0] >= max(10.0, 2.5 * float(threshold)))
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
                            trial_x0, trial_sanitized = _warm_start_x0(result, x0)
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
                            if self.n_state >= 5000 and rem_ac_cands >= 4:
                                mid_ac_iter_cap = min(int(self.max_iter), 12 if round_idx <= 16 else 18)
                            elif (
                                round_idx <= 20
                                and self.n_state >= 500
                                and rem_ac_cands >= 8
                                and cands_norms[0] >= max(6.0, 1.5 * float(threshold))
                            ):
                                mid_ac_iter_cap = min(int(self.max_iter), 22)
                            else:
                                mid_ac_iter_cap = min(int(self.max_iter), 28) if self.n_state >= 8000 else None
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
                            )
                            trial_obs = getattr(trial_result, "observability", None)
                            trial_coarse_stopped = bool(getattr(trial_result, "_coarse_stopped", False))
                            trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                            cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                            trial_capped_ok = trial_iter_capped and np.isfinite(cur_obj) and (cur_obj <= prev_obj * 1.02 + 1e-6)
                            trial_conv_rejected = (
                                (not trial_result.converged and not trial_coarse_stopped and not trial_capped_ok)
                                if result.converged
                                else (
                                    (not trial_result.converged and not trial_coarse_stopped and not trial_capped_ok)
                                    and (not _unconv_obj_improved(prev_obj, cur_obj))
                                )
                            )
                            if _removal_causes_singularity(trial_result, result) or trial_conv_rejected:
                                # 整批试探触发奇异/不可观测或发散，O(1) 回滚并折半收缩批删上限以拆分临界对
                                for rp in batch_rows:
                                    masked_weights[rp] = effective_base_weights[rp]
                                    active_mask[rp] = True
                                if getattr(trial_result, "_inplace_factor_modified", True):
                                    _reset_anchor(result, None, None)
                                if shared_aat_solver is not None and not shared_aat_solver.has_usable_backend():
                                    shared_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
                                batch_ok_streak = 0
                                split_mid = len(orig_batch_items) // 2
                                if half_attempt == 0 and split_mid >= 2:
                                    dynamic_batch_cap = max(2, split_mid)
                                    trial_batch_items = orig_batch_items[:split_mid]
                                    continue
                                if half_attempt == 1 and (len(orig_batch_items) - split_mid) >= 2:
                                    trial_batch_items = orig_batch_items[split_mid:]
                                    continue
                                dynamic_batch_cap = max(2, len(batch_items) // 2)
                                batch_fail_streak += 1
                                batch_cooldown = min(4, batch_fail_streak)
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
                                if _can_warm_start_from(trial_result):
                                    x0 = trial_result.x.copy()
                            elif trial_coarse_stopped or trial_iter_capped:
                                # 大批量粗早停或中间步数截断仅重置停滞计数，不递增未收敛惩罚计数
                                unconverged_stall_rounds = 0
                                if _can_warm_start_from(trial_result):
                                    x0 = trial_result.x.copy()
                            else:
                                unconverged_total_rounds += 1
                                unconverged_stall_rounds = (
                                    0
                                    if (
                                        np.isfinite(cur_obj)
                                        and (cur_obj < 0.95 * prev_obj or (prev_obj - cur_obj) >= min_unconv_obj_drop)
                                    )
                                    else (unconverged_stall_rounds + 1)
                                )
                            if self.n_state >= 10000 and round_idx >= 16:
                                lead_it_a = batch_items[0]
                                rp_a0 = int(getattr(lead_it_a, "row_pos", -1))
                                rt_a0 = (
                                    float(cur_row_thr[rp_a0])
                                    if (cur_row_thr is not None and 0 <= rp_a0 < cur_row_thr.size)
                                    else float(threshold)
                                )
                                cur_peak_q_a = float(lead_it_a.normalized_residual) / max(rt_a0, float(threshold), 1.0e-12)
                                obj_rel_drop_a = (
                                    (prev_obj - cur_obj) / max(abs(prev_obj), 1.0)
                                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                                    else 0.0
                                )
                                if len(batch_rows) <= 5 and obj_rel_drop_a < 0.005 and cur_peak_q_a >= 0.98 * best_tail_peak_q:
                                    micro_stall_streak += 1
                                else:
                                    if cur_peak_q_a < best_tail_peak_q:
                                        best_tail_peak_q = cur_peak_q_a
                                    if len(batch_rows) > 5 or obj_rel_drop_a >= 0.01:
                                        micro_stall_streak = 0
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
                                return early_done, removed
                            accepted_removal = True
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
                    self._last_bad_data_cache = (
                        (id(final_res), float(threshold), list(bad_items), final_norm)
                        if full_normalized_valid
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
                trial_x0, trial_sanitized = _warm_start_x0(result, x0)
                if result.converged and not trial_sanitized:
                    wb_rows, wb_prev_w, wb_prev_H, wb_defer, wb_used_anc = _prepare_woodbury_args(
                        [remove_pos], prev_x, prev_H, prev_weights
                    )
                else:
                    wb_rows, wb_prev_w, wb_prev_H, wb_defer, wb_used_anc = None, None, None, False, False
                single_ac_iter_cap = (
                    min(int(self.max_iter), 16 if self.n_state >= 5000 else 32)
                    if (self.n_state >= 200 and (16 if self.n_state >= 5000 else 32) < int(self.max_iter))
                    else None
                )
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
                )
                trial_obs = getattr(trial_result, "observability", None)
                trial_coarse_stopped = bool(getattr(trial_result, "_coarse_stopped", False))
                trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                single_capped_ok = (
                    trial_iter_capped
                    and np.isfinite(cur_obj)
                    and (cur_obj <= prev_obj * 1.01 + 1e-6)
                    and float(getattr(trial_result, "max_correction", float("inf"))) <= 5e-2
                )
                single_conv_rejected = (
                    (not trial_result.converged and not trial_coarse_stopped and not single_capped_ok)
                    if result.converged
                    else (
                        (not trial_result.converged and not trial_coarse_stopped and not single_capped_ok)
                        and (not _unconv_obj_improved(prev_obj, cur_obj))
                    )
                )
                if _removal_causes_singularity(trial_result, result) or single_conv_rejected:
                    # O(1) 零拷贝回滚临界量测并标记保护，严防排除坏数据导致原问题奇异
                    masked_weights[remove_pos] = effective_base_weights[remove_pos]
                    active_mask[remove_pos] = True
                    protected_keys.add((int(worst.measurement.idx), str(worst.measurement.name)))
                    if getattr(trial_result, "_inplace_factor_modified", True):
                        _reset_anchor(result, None, None)
                    if shared_aat_solver is not None and not shared_aat_solver.has_usable_backend():
                        shared_aat_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
                    single_rejects += 1
                    if single_rejects >= 12:
                        break
                    continue
                if trial_result.converged or trial_coarse_stopped or trial_iter_capped:
                    unconverged_stall_rounds = 0
                    if trial_result.converged or trial_coarse_stopped:
                        unconverged_total_rounds = 0
                    if (trial_result.converged or trial_iter_capped) and _can_warm_start_from(trial_result):
                        x0 = trial_result.x.copy()
                else:
                    unconverged_total_rounds += 1
                    unconverged_stall_rounds = (
                        0
                        if (
                            np.isfinite(cur_obj)
                            and (cur_obj < 0.95 * prev_obj or (prev_obj - cur_obj) >= min_unconv_obj_drop)
                        )
                        else (unconverged_stall_rounds + 1)
                    )
                if self.n_state >= 10000 and round_idx >= 16:
                    rt_sa0 = (
                        float(cur_row_thr[remove_pos])
                        if (cur_row_thr is not None and 0 <= remove_pos < cur_row_thr.size)
                        else float(threshold)
                    )
                    cur_sa_q = float(worst.normalized_residual) / max(rt_sa0, float(threshold), 1.0e-12)
                    sa_rel_drop = (
                        (prev_obj - cur_obj) / max(abs(prev_obj), 1.0)
                        if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                        else 0.0
                    )
                    if sa_rel_drop < 0.005 and cur_sa_q >= 0.98 * best_tail_peak_q:
                        micro_stall_streak += 1
                    else:
                        best_tail_peak_q = min(best_tail_peak_q, cur_sa_q)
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
                    return early_done, removed
                accepted_removal = True
                break
            if not accepted_removal:
                if not full_normalized_valid:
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

        _ensure_exact_result(iter_cap=None, allow_handoff=True)
        if not result.converged:
            _try_ac_secant_convexification()
        if not result.converged and _try_warm_continuation():
            _ensure_exact_result(iter_cap=None, allow_handoff=True)
        if not result.converged and _try_flat_start_fallback():
            _ensure_exact_result(iter_cap=None, allow_handoff=True)
        if not result.converged:
            _try_ac_secant_convexification()
        if not result.converged:
            _ensure_exact_result(iter_cap=None, allow_handoff=False)
        # 终解后验一致性重纳入检验（Posterior Consistency Re-admission）：
        # 拦截交流强非凸/前期暂态失衡引发的健康量测误删，在终解处以 sqrt(w)|r| <= 0.55*tau 回检并事务性恢复。
        if (
            result.converged
            and removed
            and result.x is not None
            and np.all(np.isfinite(result.x))
        ):
            tau_ac_ra = max(float(base_threshold), 3.0)
            try:
                z_post_ac = self.evaluate(result.x, base_plan_tables)
                z_meas_ac_ra = np.asarray(base_table.value, dtype=np.float64)
                r_post_ac = self._measurement_residual(z_meas_ac_ra, z_post_ac, base_plan_tables)
                ra_ac_pos: List[int] = []
                ra_ac_rows: List[int] = []
                for pos_i, it_ac in enumerate(removed):
                    r_idx_ac_ra = getattr(it_ac, "row_pos", None)
                    if r_idx_ac_ra is None:
                        continue
                    r_idx_ac_ra = int(r_idx_ac_ra)
                    if 0 <= r_idx_ac_ra < n_base and r_idx_ac_ra < r_post_ac.size and not active_mask[r_idx_ac_ra]:
                        w_orig_ac = float(effective_base_weights[r_idx_ac_ra])
                        if np.isfinite(w_orig_ac) and w_orig_ac > 0.0:
                            rp_ac = float(r_post_ac[r_idx_ac_ra])
                            if np.isfinite(rp_ac) and math.sqrt(w_orig_ac) * abs(rp_ac) <= 0.55 * tau_ac_ra:
                                ra_ac_pos.append(pos_i)
                                ra_ac_rows.append(r_idx_ac_ra)
                if ra_ac_rows:
                    w_ra_ac = masked_weights.copy()
                    v_ra_ac = masked_values.copy()
                    w_ra_ac[ra_ac_rows] = effective_base_weights[ra_ac_rows]
                    v_ra_ac[ra_ac_rows] = z_meas_ac_ra[ra_ac_rows]
                    ra_ac_res = self.estimate(
                        base_plan_tables,
                        x0=result.x.copy(),
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=w_ra_ac,
                        _value_override=v_ra_ac,
                        _shared_aat_solver=shared_aat_solver,
                        _shared_aat_plan=shared_aat_plan,
                        _skip_terminal_alm=False,
                        _max_iter_cap=min(int(self.max_iter), 20),
                    )
                    ra_ac_ok = False
                    if (
                        ra_ac_res.converged
                        and ra_ac_res.x is not None
                        and np.all(np.isfinite(ra_ac_res.x))
                        and ra_ac_res.residual is not None
                        and ra_ac_res.residual.size == n_base
                    ):
                        u_ra_ac = np.sqrt(np.maximum(effective_base_weights[ra_ac_rows], 0.0)) * np.abs(
                            ra_ac_res.residual[ra_ac_rows]
                        )
                        obj_cap_ac = max(
                            float(result.objective) * 1.5 + 1.0e-2,
                            float(result.objective) + 0.8 * float(len(ra_ac_rows)) * (tau_ac_ra * tau_ac_ra),
                        )
                        if (
                            np.all(np.isfinite(u_ra_ac))
                            and float(np.max(u_ra_ac)) <= 0.85 * tau_ac_ra
                            and np.isfinite(ra_ac_res.objective)
                            and float(ra_ac_res.objective) <= obj_cap_ac
                        ):
                            ra_ac_ok = True
                    if ra_ac_ok:
                        masked_weights = w_ra_ac
                        masked_values = v_ra_ac
                        active_mask[ra_ac_rows] = True
                        ra_drop_set_ac = set(ra_ac_pos)
                        removed = [it for pos_i, it in enumerate(removed) if pos_i not in ra_drop_set_ac]
                        result = ra_ac_res
                        cur_factor = _extract_ac_factor(result)
                        need_slice_finalize = True
                        full_normalized_valid = False
            except Exception:
                pass
        if not full_normalized_valid and result.converged:
            _refresh_exact_factor_for_current()
        final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
        self._last_bad_data_cache = (
            (id(final_res), float(base_threshold), list(bad_items), final_norm)
            if full_normalized_valid
            else None
        )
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
            gen[gen_rows.astype(np.intp, copy=False), GEN_COLS["p"]] = x[self.base_gen_p : self.base_gen_q]
            gen[gen_rows.astype(np.intp, copy=False), GEN_COLS["q"]] = x[self.base_gen_q : self.base_load_p]
        load_rows = np.asarray(getattr(self, "_ac_load_power_rows", ()), dtype=np.int64)
        if load_rows.size:
            load = np.asarray(ppc["load"], dtype=np.float64)
            load[load_rows.astype(np.intp, copy=False), LOAD_COLS["p"]] = x[self.base_load_p : self.base_load_q]
            load[load_rows.astype(np.intp, copy=False), LOAD_COLS["q"]] = x[self.base_load_q : self.base_shunt_q]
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
            admittance_mask = (
                (control_type == SHUNT_B)
                | (control_type == SHUNT_Z)
                | (g_set != 0.0)
            )
            admittance_p = np.zeros(shunt_rows.size, dtype=np.float64)
            admittance_q = np.zeros(shunt_rows.size, dtype=np.float64)
            admittance_p[admittance_mask] = vm2[admittance_mask] * g_set[admittance_mask]
            admittance_q[admittance_mask] = -vm2[admittance_mask] * b_set[admittance_mask]

            admittance_control = (control_type == SHUNT_B) | (control_type == SHUNT_Z)
            injection_control = ~admittance_control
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
            acac = np.asarray(ppc.get("acac", np.zeros((0, len(ACAC_COLS)))), dtype=np.float64)
            acac[acac_rows.astype(np.intp, copy=False), ACAC_COLS["i_p"]] = x[
                self.base_acac_p_from : self.base_acac_q_from
            ]
            acac[acac_rows.astype(np.intp, copy=False), ACAC_COLS["i_q"]] = x[
                self.base_acac_q_from : self.base_acac_p_to
            ]
            acac[acac_rows.astype(np.intp, copy=False), ACAC_COLS["j_p"]] = x[
                self.base_acac_p_to : self.base_acac_q_to
            ]
            acac[acac_rows.astype(np.intp, copy=False), ACAC_COLS["j_q"]] = x[
                self.base_acac_q_to : self.n_state
            ]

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


_ORIGINAL_AC_RUN_POWER_FLOW_SEED = ACStateEstimator._run_power_flow_seed


def _print_observability(result: ObservabilityResult) -> None:
    print(
        "Observability: "
        f"observable={result.observable}, "
        f"rank={result.rank}/{result.state_count}, "
        f"measurements={result.measurement_count}, "
        f"deficiency={result.deficiency}"
    )
    if result.weak_states:
        print("Weak/unobservable state candidates:")
        for label, score in result.weak_states:
            print(f"  {label}: {score:.3e}")


def _print_bad_data(items: Sequence[BadDataItem], normalized: np.ndarray, threshold: float, top: int = 10) -> None:
    max_norm = float(np.max(normalized)) if normalized.size else 0.0
    print(f"Bad data: threshold={threshold:.3f}, max_normalized_residual={max_norm:.3e}, count={len(items)}")
    for item in list(items)[:top]:
        meas = item.measurement
        print(
            f"  idx={meas.idx} name={meas.name} type={meas.meas_type} device={meas.device} "
            f"z={item.measured_value:.9g} h={item.estimated_value:.9g} "
            f"res={item.residual:.3e} rn={item.normalized_residual:.3e}"
        )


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
