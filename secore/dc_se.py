import argparse
import contextlib
import io
import math
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from copy import deepcopy
from scipy.sparse import coo_matrix, csc_matrix, diags, issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.csgraph import maximum_bipartite_matching as sp_maximum_bipartite_matching


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lfcore.common import dc_small_impedance_branch_mask, select_safe_zero_impedance_edges
from lfcore.dc_lf import DCPowerFlowCalc
from model import topology as network_topology
from model.dc_array_model import (
    BRANCH_COLS as DC_BRANCH_COLS,
    BREAK_COLS as DC_BREAK_COLS,
    BUS_COLS as DC_BUS_COLS,
    CTRL_I as DC_CTRL_I,
    CTRL_P as DC_CTRL_P,
    CTRL_V as DC_CTRL_V,
    DCDC_COLS as DC_DCDC_COLS,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
    SWITCH_COLS as DC_SWITCH_COLS,
    ZERO_BRANCH_COLS as DC_ZERO_BRANCH_COLS,
    sanitize_dc_voltage_setpoints,
)
from model.ppc_topology import build_dc_ppc_with_topology_from_e_file, ensure_dc_ppc_topology
from model.meas_array_model import (
    MEAS_COLS,
    attach_device_pos_from_name_arrays,
    build_meas_ppc_from_e_file,
    copy_meas_ppc,
    measurement_table_from_meas_ppc,
)
from model.meas_type import (
    DEVICE_TYPE_DCBreak,
    DEVICE_TYPE_DCBreakConstraint,
    DEVICE_TYPE_DCBranch,
    DEVICE_TYPE_DCDCConverter,
    DEVICE_TYPE_DCGenerator,
    DEVICE_TYPE_DCLoad,
    DEVICE_TYPE_DCNode,
    DEVICE_TYPE_DCPowerBalance,
    DEVICE_TYPE_DCSwitch,
    DEVICE_TYPE_DCZeroBranch,
    DEVICE_TYPE_DCZeroBranchConstraint,
    MEAS_TYPE_CODES,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_TO,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_P_BALANCE,
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_P_LOSS_BALANCE,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_V,
    MEAS_TYPE_V_FROM,
    MEAS_TYPE_V_GEN,
    MEAS_TYPE_V_LOAD,
    MEAS_TYPE_V_TO,
)
from model.meas_model import (
    BadDataItem,
    EstimateResult,
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    MeasurementTable,
    MeasurementTableView,
    ObservabilityResult,
    enrich_observability_transparency,
    measurement_from_table_row,
    populate_bad_data_device_names,
    measurement_table_status_code,
    print_iteration as _print_iteration,
    print_iteration_header as _print_iteration_header,
)
from algorithm_parameters import (
    DEFAULT_SE_PARAMETER_FILE,
    DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    StateEstimationParameters,
    load_se_parameters,
    resolve_effective_pseudo_cap,
)
from paths import measurement_file, model_file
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
)
from secore.se_math import (
    apply_falsifiable_scale_memory,
    AndersonAccelerator,
    NielsenTrustRegionController,
    projected_box_kkt_residual,
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    LowerNormalEquationCscPlan,
    NormalEquationAssemblyPlan,
    NormalEquationSolver,
    SEScaleProfile,
    SparseJacobianBuilder,
    sparse_col_sq_sum,
    sparse_row_sq_sum,
    _normal_equation_structural_pattern,
    apply_potential_to_rate_noise_envelope,
    build_electric_measurement_group_ids,
    build_normal_equations,
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    cholmod_lower_csc_available,
    clone_csr_data_shallow,
    safe_weighted_normal_rhs,
    refine_weighted_step,
    compute_active_column_degrees,
    compute_adaptive_bad_threshold,
    compute_robust_outlier_norm_floor,
    decorrelate_bad_data_candidates_one_step,
    detect_active_box_pinned_cols,
    filter_batch_preserving_collinear_voltage_anchors,
    filter_batch_preserving_column_coverage,
    filter_batch_preserving_structural_rank,
    full_normal_equation_from_lower,
    is_critical_leverage_row,
    is_sparse_matrix,
    make_weakref_or_none,
    matrix_is_empty,
    obj_id_key,
    observability_rank_details,
    observability_rank_rows,
    partition_single_degree_critical_rows,
    propagate_iqr_cleaned_voltage_prior,
    robust_half_normal_scale,
    ElectricProjectionCheck,
    run_equilibrated_alm_manifold_projection,
    run_huber_irls_warmup,  # noqa: F401  兼容测试 monkeypatch
    screen_initial_bad_data_fast,
    select_dominant_critical_outliers_for_reanchor,
    bdr_unconv_guard_enabled,
    bdr_defer_unconv_enabled,
    bdr_final_restart_enabled,
    filter_robust_state_gross_candidates,
    adaptive_hard_equality_weight,
    build_measurement_device_ids,
    select_independent_bad_data_batch,
    select_island_fixed_voltage_reference_buses,
    select_tight_equality_rows,
    solve_box_pinned_normal_equations,
    solve_woodbury_after_row_removal,
    clean_sparse_explicit_zeros,
    sparse_structural_rank,
    targeted_redundancy_count,
    unanchored_voltage_island_state_indices,
)
from secore.se_wls_solver import (
    build_fast_full_rank_observability,
    clamp_favorable_lm_drop,
    finalize_electric_estimate_result,
    solve_aat_with_lm_guard,
    solve_box_pinned_with_lm_guard,
    solve_pdas_box_step,
    try_anderson_extrapolation_step,
    verify_tangent_kkt_converged,
)
try:
    from secore.native_kernels import (
        eval_dc_branch_power_values_native as NATIVE_EVAL_DC_BRANCH_POWER_VALUES,
        is_native_kernels_available as NATIVE_IS_AVAILABLE,
    )
except Exception:
    NATIVE_EVAL_DC_BRANCH_POWER_VALUES = None
    NATIVE_IS_AVAILABLE = None
from secore.se_array_plan import (
    MeasurementPlanTable,
    append_active_measurement_view,
    build_active_measurement_view,
    concat_measurement_tables,
    measurement_table_take,
    rows_by_device_type_code,
)
from secore.se_electric_base import (
    BaseElectricStateEstimator,
    print_bad_data as _print_bad_data,
    print_observability as _print_observability,
)

DEFAULT_CASE = model_file("dc", "dc_net_30.e")
DEFAULT_MEAS = measurement_file("dc", "dc_net_30.meas")

_DC_TERMINAL_MEAS_TYPE_CODES = np.asarray(
    [MEAS_TYPE_P_FROM, MEAS_TYPE_V_FROM, MEAS_TYPE_I_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_V_TO, MEAS_TYPE_I_TO],
    dtype=np.int16,
)
_DC_DCDC_MEAS_TYPE_CODES = np.asarray(
    [
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_I_TO,
        MEAS_TYPE_P_LOSS_BALANCE,
    ],
    dtype=np.int16,
)
_DC_LOAD_MEAS_TYPE_CODES = np.asarray([MEAS_TYPE_P_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD], dtype=np.int16)
_DC_GEN_MEAS_TYPE_CODES = np.asarray([MEAS_TYPE_P_GEN, MEAS_TYPE_V_GEN, MEAS_TYPE_I_GEN], dtype=np.int16)
_DC_NODE_MEAS_TYPE_CODES = np.asarray([MEAS_TYPE_V], dtype=np.int16)
_DC_BALANCE_MEAS_TYPE_CODES = np.asarray([MEAS_TYPE_P_BALANCE], dtype=np.int16)
_MAX_MEAS_TYPE_CODE = max(MEAS_TYPE_CODES.values())
_VOLTAGE_MEASUREMENT_TYPE_CODES = np.asarray(
    [MEAS_TYPE_V, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_V_GEN, MEAS_TYPE_V_LOAD],
    dtype=np.int16,
)
_AAT_NORMAL_SOLVER_MIN_STATE = 16
_ACTIVE_DEVICE_KEY_POS_BITS = 40
_ACTIVE_MEASUREMENT_KEY_MEAS_BITS = 16


def _measurement_type_code_lookup(meas_type_codes: Sequence[int]) -> np.ndarray:
    lookup = np.full(_MAX_MEAS_TYPE_CODE + 1, -1, dtype=np.int16)
    for value in np.asarray(meas_type_codes, dtype=np.int16):
        code = int(value)
        if 0 <= int(code) < lookup.size:
            lookup[int(code)] = int(value)
    return lookup


def _is_voltage_measurement_type_code(meas_type_code: int) -> bool:
    code = int(meas_type_code)
    return (
        code == MEAS_TYPE_V
        or code == MEAS_TYPE_V_FROM
        or code == MEAS_TYPE_V_TO
        or code == MEAS_TYPE_V_GEN
        or code == MEAS_TYPE_V_LOAD
    )


class _NodeIndexedValueMap(Mapping):
    """Array-backed mapping from node idx to a cached scalar value."""

    __slots__ = ("_node_ids", "_values", "_dict")

    def __init__(self, node_idx_by_pos: np.ndarray, values_by_pos: np.ndarray, valid_mask: np.ndarray) -> None:
        node_idx_by_pos = np.asarray(node_idx_by_pos, dtype=np.int64)
        values_by_pos = np.asarray(values_by_pos)
        valid_mask = np.asarray(valid_mask, dtype=bool)
        valid = np.flatnonzero(valid_mask).astype(np.int64, copy=False)
        if valid.size:
            valid = valid[valid < min(node_idx_by_pos.size, values_by_pos.size)]
            self._node_ids = node_idx_by_pos[valid.astype(np.intp, copy=False)].astype(np.int64, copy=False)
            self._values = values_by_pos[valid.astype(np.intp, copy=False)]
        else:
            self._node_ids = np.empty(0, dtype=np.int64)
            self._values = np.empty(0, dtype=values_by_pos.dtype)
        self._dict = None

    @staticmethod
    def _scalar(value):
        return value.item() if hasattr(value, "item") else value

    def _materialize(self) -> Dict[int, object]:
        cache = self._dict
        if cache is None:
            cache = {
                int(node_idx): self._scalar(value)
                for node_idx, value in zip(self._node_ids, self._values)
            }
            self._dict = cache
        return cache

    def __getitem__(self, key: int):
        node_id = int(key)
        pos = int(np.searchsorted(self._node_ids, node_id))
        if pos < self._node_ids.size and int(self._node_ids[pos]) == node_id:
            return self._scalar(self._values[pos])
        raise KeyError(key)

    def __iter__(self):
        return iter(self._materialize())

    def __len__(self) -> int:
        return int(self._node_ids.size)

    def __bool__(self) -> bool:
        return bool(self._node_ids.size)

    def __contains__(self, key) -> bool:
        node_id = int(key)
        pos = int(np.searchsorted(self._node_ids, node_id))
        return bool(pos < self._node_ids.size and int(self._node_ids[pos]) == node_id)

    def get(self, key, default=None):
        node_id = int(key)
        pos = int(np.searchsorted(self._node_ids, node_id))
        if pos < self._node_ids.size and int(self._node_ids[pos]) == node_id:
            return self._scalar(self._values[pos])
        return default

    def __eq__(self, other) -> bool:
        return self._materialize() == other


def _measurement_table_from_array_view(measurements) -> MeasurementTable:
    if isinstance(measurements, MeasurementTable):
        return measurements
    if isinstance(measurements, dict) and measurements.get("format") == "meas_ppc_v1":
        return measurement_table_from_meas_ppc(measurements, include_strings=False)
    table = getattr(measurements, "table", None)
    if isinstance(table, MeasurementTable):
        return table
    raise RuntimeError(
        "DC SE requires PPC-backed MeasurementTable data; Measurement object parsing is disabled."
    )

def load_dc_ppc_from_e_file(file_name) -> Dict:
    """Read a DC E file into PPC with topology arrays attached."""
    return build_dc_ppc_with_topology_from_e_file(file_name)


class _LazyDCSENetwork(SimpleNamespace):
    """DC SE network namespace that builds its device/object graph lazily.

    Array-mode SE reads only the scalar scale factors (``p_base`` etc.) and the
    ppc/topology arrays, which are populated eagerly. The node and per-device
    ``SimpleNamespace`` graph plus the topology-derived dicts/alive-maps (used
    only by full-result write-back and external consumers) are built on first
    access of any of those attributes, so cold-start array runs avoid
    constructing ~10^5 throwaway objects.
    """

    def __getattr__(self, name):
        # Only called when normal attribute lookup fails. Skip dunder probes so
        # copy/pickle/introspection never force materialization.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        state = self.__dict__
        materialize = state.get("_materialize")
        if materialize is None or state.get("_materialized"):
            raise AttributeError(name)
        state["_materialized"] = True
        materialize(self)
        try:
            return state[name]
        except KeyError:
            raise AttributeError(name)


def _build_dc_se_ppc_namespace(ppc: Dict) -> SimpleNamespace:
    """Create the DC SE PPC namespace, deferring the device/object graph."""
    ensure_dc_ppc_topology(ppc)
    topology_arrays = ppc["_topology_arrays"]
    base = ppc["base"]

    def _materialize(network) -> None:
        node_ids = np.asarray(topology_arrays.node_ids, dtype=np.int64)
        bus_names = np.asarray(ppc.get("bus_name", ()), dtype=object)
        network.nodes = [
            SimpleNamespace(idx=int(node_id), name=str(bus_names[pos]) if pos < bus_names.size else f"bus_{int(node_id)}")
            for pos, node_id in enumerate(node_ids)
        ]

        def device_objects(table_key: str, name_key: str, cols: Dict[str, int]):
            table = np.asarray(ppc.get(table_key, np.zeros((0, len(cols)))), dtype=np.float64)
            names = np.asarray(ppc.get(name_key, ()), dtype=object)
            idx_col = int(cols.get("idx", 0))
            return [
                SimpleNamespace(
                    idx=int(table[row, idx_col]) if table.size else int(row),
                    name=str(names[row]) if row < names.size else f"{table_key}_{int(table[row, idx_col]) if table.size else int(row)}",
                )
                for row in range(int(table.shape[0]) if table.ndim == 2 else 0)
            ]

        network.branches = device_objects("branch", "branch_name", DC_BRANCH_COLS)
        network.generators = device_objects("gen", "gen_name", DC_GEN_COLS)
        network.loads = device_objects("load", "load_name", DC_LOAD_COLS)
        network.zero_branches = device_objects("zero_branch", "zero_branch_name", DC_ZERO_BRANCH_COLS)
        network.switches = device_objects("switch", "switch_name", DC_SWITCH_COLS)
        network.breakers = device_objects("break", "break_name", DC_SWITCH_COLS)
        network.dcdc_converters = device_objects("dcdc", "dcdc_name", DC_DCDC_COLS)
        network_topology.apply_dc_topology_arrays(network, topology_arrays, compact=True, populate_device_links=False)

    network = _LazyDCSENetwork(
        _se_lightweight=True,
        ppc=ppc,
        _array_model=ppc,
        base=base,
        topology=topology_arrays,
        _topology_arrays=topology_arrays,
        p_base=float(base["p_base"]),
        p_base_kW=float(base["p_base_kW"]),
        u_scale=float(base["u_scale"]),
        p_scale=float(base["p_scale"]),
        i_scale=float(base["i_scale"]),
    )
    network.__dict__["_materialize"] = _materialize
    network.__dict__["_materialized"] = False
    return network


class DCStateEstimator(BaseElectricStateEstimator):
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _active_measurement_code_pos_cache = None
    _active_measurement_plan = None
    _active_normal_assembly_plan = None
    _bad_data_fast_final_verify = False
    _bdr_bucket_scale_memory = None
    _branch_names = ()
    _break_i_pos = None
    _break_j_pos = None
    _break_names = ()
    _dc_kcl_jac_csr = None
    _dc_topology_arrays = None
    _dc_voltage_prior_cache = None
    _external_jacobian_builder_cache = None
    _generator_names = ()
    _generator_pos = None
    _in_dc_ghost_escape = False
    _last_adaptive_bad_threshold = None
    _last_estimate_aat_runtime = None
    _last_leverage_cache = None
    _load_names = ()
    _load_pos = None
    _measurement_plan_lookup_cache_key = None
    _node_name_by_pos = ()
    _observability_matrix_cache = None
    _power_flow_seed_rows = None
    _raw_node_solver_pos_alive = None
    _skip_post_bdr_factor_refresh = False
    _suppress_dc_ghost_escape = False
    _v_generator_local_pos = ()
    _v_generator_names = ()
    _voltage_state_nodes_cache = None
    _zero_branch_i_pos = None
    _zero_branch_j_pos = None
    _zero_branch_names = ()
    _zero_tie_components_cache = None
    active_measurement_rows = None
    active_measurements_are_vectorized = False
    node_index_map = ()
    targeted_observability_pseudo_count = 0
    targeted_pseudo_measurement_redundancy_ratio = 0.0
    targeted_pseudo_measurement_step = 10
    voltage_max = 1.9
    _bdr_enable_scale_memory: bool = False
    _estimator_label: str = "DC SE"
    _node_id_lookup_attr_pair: Tuple[str, str] = ("_node_idx_lookup_ids", "_node_idx_lookup_pos")
    _rank_restoring_node_device_type: int = DEVICE_TYPE_DCNode
    _rank_restoring_ignored_meas_type: Optional[int] = None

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
        network: Optional[object] = None,
        measurements: Optional[object] = None,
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
        self.matrix_dump_dir = None if matrix_dump_dir is None else Path(matrix_dump_dir)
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
        self.zero_impedance_threshold = float(getattr(self.params, "zero_impedance_threshold", DEFAULT_ZERO_IMPEDANCE_THRESHOLD))
        self.voltage_min = float(self.params.voltage_min)
        self.voltage_max = float(self.params.voltage_max)
        self.angle_min_deg = float(self.params.angle_min_deg)
        self.angle_max_deg = float(self.params.angle_max_deg)
        self.min_current_voltage = self.params.min_current_voltage

        self._prepared = False
        self._prepare_network = network
        self._prepare_measurements = measurements
        self._prepare_active_measurements = bool(prepare_active_measurements)
        self._prepare_defer_finalize = bool(defer_prepare_finalize)
        self._array_only_runtime = True
        self._array_only_estimate_result = True
        solver_name = str(power_flow_linear_solver).strip().lower() if power_flow_linear_solver is not None else ""
        self.power_flow_linear_solver = solver_name or None
        self.observability_result = None
        self._initial_observability_cache = None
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

    def _dc_ppc_dict(self) -> Dict:
        ppc = getattr(self.network, "ppc", None)
        if not isinstance(ppc, dict):
            ppc = getattr(self.network, "_array_model", None)
        if not isinstance(ppc, dict):
            raise RuntimeError("DC SE requires a PPC-backed DC network")
        sanitize_dc_voltage_setpoints(ppc)
        return ppc

    @staticmethod
    def _ppc_names_for_rows(names, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        names_array = np.asarray(names if names is not None else (), dtype=object)
        if names_array.size and rows.size and int(np.max(rows)) < names_array.size:
            return names_array[rows.astype(np.intp, copy=False)].astype(object, copy=False)
        return np.asarray([], dtype=object)

    @staticmethod
    def _ppc_names_for_rows_or_idx(names, rows: np.ndarray, prefix: str, idx_values: np.ndarray) -> np.ndarray:
        row_names = DCStateEstimator._ppc_names_for_rows(names, rows)
        if row_names.size:
            return row_names
        return np.asarray([f"{prefix}_{int(idx)}" for idx in np.asarray(idx_values, dtype=np.int64)], dtype=object)

    @staticmethod
    def _row_order_by_idx(table: np.ndarray, rows: np.ndarray, idx_col: int) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return rows
        order = np.argsort(table[rows.astype(np.intp, copy=False), int(idx_col)].astype(np.int64, copy=False), kind="stable")
        return rows[order].astype(np.int64, copy=False)

    def _build_array_device_context(self) -> None:
        """Build DC SE runtime arrays directly from PPC/topology without device objects."""
        ppc = self._dc_ppc_dict()
        topology_arrays = ppc.get("_topology_arrays", getattr(self.network, "topology", None))
        if topology_arrays is None:
            ensure_dc_ppc_topology(ppc)
            topology_arrays = ppc["_topology_arrays"]
        self._dc_ppc = ppc
        self._dc_topology_arrays = topology_arrays
        bus = np.asarray(ppc["bus"], dtype=np.float64)
        bus_names = np.asarray(ppc.get("bus_name", ()), dtype=object)
        active_bus_pos = np.flatnonzero(np.asarray(topology_arrays.bus_alive_mask, dtype=bool)).astype(np.int64, copy=False)
        if active_bus_pos.size == 0:
            raise RuntimeError("No alive DC nodes are available for state estimation")
        bus_solver_pos = np.full(int(topology_arrays.bus_ids.size), -1, dtype=np.int64)
        bus_solver_pos[active_bus_pos.astype(np.intp, copy=False)] = np.arange(active_bus_pos.size, dtype=np.int64)
        self._bus_solver_pos = bus_solver_pos
        self._topology_bus_pos_by_solver_pos = active_bus_pos
        first_node_offsets = topology_arrays.bus_node_offsets[active_bus_pos.astype(np.intp, copy=False)]
        first_node_rows = topology_arrays.bus_node_indices[first_node_offsets.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self.n_nodes = int(active_bus_pos.size)
        self._node_idx_by_pos = topology_arrays.bus_ids[active_bus_pos.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._node_name_by_pos = self._ppc_names_for_rows_or_idx(bus_names, first_node_rows, "bus", self._node_idx_by_pos)
        self._node_vbase_by_pos = bus[first_node_rows.astype(np.intp, copy=False), DC_BUS_COLS["vbase"]].astype(np.float64, copy=True)
        self._node_voltage_by_pos = bus[first_node_rows.astype(np.intp, copy=False), DC_BUS_COLS["voltage"]].astype(np.float64, copy=True)
        self._node_voltage_file_base_by_pos = self.u_scale * self._node_vbase_by_pos
        abs_vbase = np.abs(self._node_vbase_by_pos)
        current_base = np.ones(abs_vbase.size, dtype=np.float64)
        positive_vbase = abs_vbase > 1e-12
        if np.any(positive_vbase):
            current_base[positive_vbase] = self.p_base_kW / (1000.0 * abs_vbase[positive_vbase])
        self._node_current_file_base_by_pos = self.i_scale * current_base

        node_rows = np.arange(int(topology_arrays.node_ids.size), dtype=np.int64)
        raw_bus_pos = topology_arrays.node_to_bus_pos.astype(np.int64, copy=False)
        raw_solver_pos = np.full(raw_bus_pos.size, -1, dtype=np.int64)
        valid_raw_bus = (raw_bus_pos >= 0) & (raw_bus_pos < bus_solver_pos.size)
        raw_solver_pos[valid_raw_bus] = bus_solver_pos[raw_bus_pos[valid_raw_bus].astype(np.intp, copy=False)]
        alive_node_rows = node_rows[raw_solver_pos >= 0]
        raw_node_names = self._ppc_names_for_rows_or_idx(
            bus_names,
            alive_node_rows,
            "bus",
            topology_arrays.node_ids[alive_node_rows.astype(np.intp, copy=False)],
        )
        self._raw_node_rows_alive = alive_node_rows
        self._raw_node_names_alive = raw_node_names
        self._raw_node_idx_alive = topology_arrays.node_ids[alive_node_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._raw_node_solver_pos_alive = raw_solver_pos[alive_node_rows.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._dc_node_device_pos_by_solver_pos = np.full(self.n_nodes, -1, dtype=np.int64)
        valid_node_pos = (self._raw_node_solver_pos_alive >= 0) & (self._raw_node_solver_pos_alive < self.n_nodes)
        if np.any(valid_node_pos):
            self._dc_node_device_pos_by_solver_pos[
                self._raw_node_solver_pos_alive[valid_node_pos].astype(np.intp, copy=False)
            ] = np.flatnonzero(valid_node_pos).astype(np.int64, copy=False)
        node_lookup_order = np.argsort(self._raw_node_idx_alive, kind="stable")
        self._node_idx_lookup_ids = self._raw_node_idx_alive[node_lookup_order].astype(np.int64, copy=False)
        self._node_idx_lookup_pos = self._raw_node_solver_pos_alive[node_lookup_order].astype(np.int64, copy=False)

        def terminal_context(table_key: str, name_key: str, cols: Dict[str, int], prefix: str):
            table = np.asarray(ppc.get(table_key, np.zeros((0, len(cols)))), dtype=np.float64)
            topo = topology_arrays.devices.get(table_key)
            if table.size == 0 or topo is None:
                empty_i = np.asarray([], dtype=np.int64)
                empty_f = np.asarray([], dtype=np.float64)
                empty_o = np.asarray([], dtype=object)
                return empty_i, empty_o, empty_i, empty_i, empty_i, empty_i, empty_f
            alive_rows = np.flatnonzero(np.asarray(topo.alive_mask, dtype=bool)).astype(np.int64, copy=False)
            rows = self._row_order_by_idx(table, alive_rows, cols["idx"])
            if rows.size == 0:
                empty_i = np.asarray([], dtype=np.int64)
                empty_f = np.asarray([], dtype=np.float64)
                empty_o = np.asarray([], dtype=object)
                return empty_i, empty_o, empty_i, empty_i, empty_i, empty_i, empty_f
            row_pos = rows.astype(np.intp, copy=False)
            names = self._ppc_names_for_rows_or_idx(ppc.get(name_key), rows, prefix, table[row_pos, cols["idx"]])
            i_node = table[row_pos, cols["i_node"]].astype(np.int64, copy=False)
            j_node = table[row_pos, cols["j_node"]].astype(np.int64, copy=False)
            i_bus = topo.i_bus_pos[row_pos].astype(np.int64, copy=False)
            j_bus = topo.j_bus_pos[row_pos].astype(np.int64, copy=False)
            i_pos = bus_solver_pos[i_bus.astype(np.intp, copy=False)]
            j_pos = bus_solver_pos[j_bus.astype(np.intp, copy=False)]
            value = table[row_pos, cols["r"]].astype(np.float64, copy=False) if "r" in cols else np.zeros(rows.size)
            return rows, names, i_node, j_node, i_pos, j_pos, value

        (
            self._branch_rows,
            self._branch_names,
            self._branch_i_node,
            self._branch_j_node,
            self._branch_i_pos,
            self._branch_j_pos,
            self._branch_r,
        ) = terminal_context("branch", "branch_name", DC_BRANCH_COLS, "branch")
        (
            self._zero_branch_rows,
            self._zero_branch_names,
            self._zero_branch_i_node,
            self._zero_branch_j_node,
            self._zero_branch_i_pos,
            self._zero_branch_j_pos,
            _zero_unused,
        ) = terminal_context("zero_branch", "zero_branch_name", DC_ZERO_BRANCH_COLS, "zero_branch")
        (
            self._break_rows,
            self._break_names,
            self._break_i_node,
            self._break_j_node,
            self._break_i_pos,
            self._break_j_pos,
            _break_unused,
        ) = terminal_context("break", "break_name", DC_BREAK_COLS, "break")

        def single_context(table_key: str, name_key: str, cols: Dict[str, int], prefix: str):
            table = np.asarray(ppc.get(table_key, np.zeros((0, len(cols)))), dtype=np.float64)
            topo = topology_arrays.devices.get(table_key)
            if table.size == 0 or topo is None:
                empty_i = np.asarray([], dtype=np.int64)
                empty_o = np.asarray([], dtype=object)
                return table, empty_i, empty_o, empty_i, empty_i
            rows = self._row_order_by_idx(
                table,
                np.flatnonzero(np.asarray(topo.alive_mask, dtype=bool)).astype(np.int64, copy=False),
                cols["idx"],
            )
            if rows.size == 0:
                empty_i = np.asarray([], dtype=np.int64)
                empty_o = np.asarray([], dtype=object)
                return table, empty_i, empty_o, empty_i, empty_i
            row_pos = rows.astype(np.intp, copy=False)
            names = self._ppc_names_for_rows_or_idx(ppc.get(name_key), rows, prefix, table[row_pos, cols["idx"]])
            node_idx = table[row_pos, cols["node"]].astype(np.int64, copy=False)
            bus_pos = topo.bus_pos[row_pos].astype(np.int64, copy=False)
            solver_pos = bus_solver_pos[bus_pos.astype(np.intp, copy=False)]
            return table, rows, names, node_idx, solver_pos

        self._load_table, self._load_rows, self._load_names, self._load_node, self._load_pos = single_context(
            "load", "load_name", DC_LOAD_COLS, "load"
        )
        self._gen_table, self._generator_rows, self._generator_names, self._generator_node, self._generator_pos = single_context(
            "gen", "gen_name", DC_GEN_COLS, "gen"
        )

        dcdc = np.asarray(ppc.get("dcdc", np.zeros((0, len(DC_DCDC_COLS)))), dtype=np.float64)
        dcdc_topo = topology_arrays.devices.get("dcdc")
        if dcdc.size and dcdc_topo is not None:
            self._dcdc_rows = self._row_order_by_idx(
                dcdc,
                np.flatnonzero(np.asarray(dcdc_topo.alive_mask, dtype=bool)).astype(np.int64, copy=False),
                DC_DCDC_COLS["idx"],
            )
            row_pos = self._dcdc_rows.astype(np.intp, copy=False)
            self._dcdc_names = self._ppc_names_for_rows_or_idx(ppc.get("dcdc_name"), self._dcdc_rows, "dcdc", dcdc[row_pos, DC_DCDC_COLS["idx"]])
            self._dcdc_i_node = dcdc[row_pos, DC_DCDC_COLS["i_node"]].astype(np.int64, copy=False)
            self._dcdc_j_node = dcdc[row_pos, DC_DCDC_COLS["j_node"]].astype(np.int64, copy=False)
            self._dcdc_i_pos = bus_solver_pos[dcdc_topo.i_bus_pos[row_pos].astype(np.intp, copy=False)]
            self._dcdc_j_pos = bus_solver_pos[dcdc_topo.j_bus_pos[row_pos].astype(np.intp, copy=False)]
        else:
            self._dcdc_rows = np.asarray([], dtype=np.int64)
            self._dcdc_names = np.asarray([], dtype=object)
            self._dcdc_i_node = np.asarray([], dtype=np.int64)
            self._dcdc_j_node = np.asarray([], dtype=np.int64)
            self._dcdc_i_pos = np.asarray([], dtype=np.int64)
            self._dcdc_j_pos = np.asarray([], dtype=np.int64)

        # 与潮流引擎 DCPowerFlowCalc 严格对齐的小电阻直流支路安全归零筛选（防短接两个独立定压直流源）
        dc_thr = float(getattr(self, "zero_impedance_threshold", 0.0))
        cand_small_r = (
            dc_small_impedance_branch_mask(self._branch_r, dc_thr)
            & (self._branch_i_pos >= 0)
            & (self._branch_j_pos >= 0)
            & (self._branch_i_pos != self._branch_j_pos)
        )
        self._small_r_branch_mask = np.zeros(self._branch_r.size, dtype=bool)
        if np.any(cand_small_r) and self.n_nodes > 0:
            cand_pos_dc = np.flatnonzero(cand_small_r).astype(np.int64, copy=False)
            controlled_dc = np.zeros(self.n_nodes, dtype=bool)
            if self._generator_rows.size:
                g_ctrl_dc = self._gen_table[self._generator_rows.astype(np.intp, copy=False), DC_GEN_COLS["control_type"]].astype(
                    np.int8, copy=False
                )
                g_v_pos = self._generator_pos[g_ctrl_dc == DC_CTRL_V]
                g_v_pos = g_v_pos[(g_v_pos >= 0) & (g_v_pos < self.n_nodes)]
                if g_v_pos.size:
                    controlled_dc[g_v_pos] = True
            if self._dcdc_rows.size:
                dcdc_sub = dcdc[self._dcdc_rows.astype(np.intp, copy=False)]
                for pos_arr, c_col in ((self._dcdc_i_pos, "i_control_type"), (self._dcdc_j_pos, "j_control_type")):
                    vm_dc = dcdc_sub[:, DC_DCDC_COLS[c_col]].astype(np.int8, copy=False) == DC_CTRL_V
                    if np.any(vm_dc):
                        vp_dc = pos_arr[vm_dc]
                        vp_dc = vp_dc[(vp_dc >= 0) & (vp_dc < self.n_nodes)]
                        if vp_dc.size:
                            controlled_dc[vp_dc] = True
            if self._node_idx_lookup_ids.size:
                for ext_k in (
                    "_external_voltage_reference_node_ids",
                    "_external_voltage_control_node_ids",
                    "_external_dc_voltage_control_node_ids",
                ):
                    ext_ids = np.asarray(ppc.get(ext_k, ()), dtype=np.int64)
                    if not ext_ids.size:
                        continue
                    s_pos = np.searchsorted(self._node_idx_lookup_ids, ext_ids)
                    ok_s = (s_pos >= 0) & (s_pos < self._node_idx_lookup_ids.size)
                    ok_s[ok_s] &= self._node_idx_lookup_ids[s_pos[ok_s]] == ext_ids[ok_s]
                    if np.any(ok_s):
                        ep = self._node_idx_lookup_pos[s_pos[ok_s]]
                        ep = ep[(ep >= 0) & (ep < self.n_nodes)]
                        if ep.size:
                            controlled_dc[ep] = True
            ex_i_parts, ex_j_parts = [], []
            for a_arr, b_arr in (
                (self._zero_branch_i_pos, self._zero_branch_j_pos),
                (self._break_i_pos, self._break_j_pos),
            ):
                if a_arr.size:
                    vp = (a_arr >= 0) & (b_arr >= 0) & (a_arr != b_arr)
                    if np.any(vp):
                        ex_i_parts.append(a_arr[vp].astype(np.int32, copy=False))
                        ex_j_parts.append(b_arr[vp].astype(np.int32, copy=False))
            sw_topo_dc = topology_arrays.devices.get("switch")
            if sw_topo_dc is not None:
                sa = np.asarray(sw_topo_dc.alive_mask, dtype=bool)
                si = np.asarray(sw_topo_dc.i_bus_pos, dtype=np.int32)
                sj = np.asarray(sw_topo_dc.j_bus_pos, dtype=np.int32)
                sv = sa & (si >= 0) & (sj >= 0) & (si < bus_solver_pos.size) & (sj < bus_solver_pos.size)
                if np.any(sv):
                    sip = bus_solver_pos[si[sv].astype(np.intp, copy=False)]
                    sjp = bus_solver_pos[sj[sv].astype(np.intp, copy=False)]
                    vp = (sip >= 0) & (sjp >= 0) & (sip != sjp)
                    if np.any(vp):
                        ex_i_parts.append(sip[vp].astype(np.int32, copy=False))
                        ex_j_parts.append(sjp[vp].astype(np.int32, copy=False))
            ex_i_dc = np.concatenate(ex_i_parts) if ex_i_parts else np.empty(0, dtype=np.int32)
            ex_j_dc = np.concatenate(ex_j_parts) if ex_j_parts else np.empty(0, dtype=np.int32)
            force_zero_dc = np.abs(self._branch_r[cand_pos_dc]) <= 1e-12
            accepted_dc = select_safe_zero_impedance_edges(
                self.n_nodes,
                controlled_dc,
                ex_i_dc,
                ex_j_dc,
                self._branch_i_pos[cand_pos_dc].astype(np.int32, copy=False),
                self._branch_j_pos[cand_pos_dc].astype(np.int32, copy=False),
                force_zero_mask=force_zero_dc,
            )
            if np.any(accepted_dc):
                self._small_r_branch_mask[cand_pos_dc[accepted_dc]] = True
        self._small_r_branch_local_pos = np.flatnonzero(self._small_r_branch_mask).astype(np.int64, copy=False)

    def prepare(
        self,
        *,
        network: Optional[object] = None,
        measurements: Optional[object] = None,
        prepare_active_measurements: Optional[bool] = None,
        defer_prepare_finalize: Optional[bool] = None,
    ) -> "DCStateEstimator":
        if (
            self._prepared
            and network is None
            and measurements is None
            and prepare_active_measurements is None
            and defer_prepare_finalize is None
        ):
            return self
        if self._prepared:
            # 已 prepare 实例在显式覆盖参数时原子重建干净状态，彻底隔离旧拓扑与求解因子缓存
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
        if network is None:
            self.network = self._load_network(self.e_file)
        else:
            self.network = network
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
        elif isinstance(measurements, dict) and measurements.get("format") == "meas_ppc_v1":
            self.meas_ppc = measurements if measurements.get("_mutable_runtime_arrays") else copy_meas_ppc(measurements)
            self.meas_ppc["_mutable_runtime_arrays"] = True
            self.measurements = self._measurement_sequence_from_table(
                measurement_table_from_meas_ppc(self.meas_ppc, include_strings=False),
                normalized=bool(self.meas_ppc.get("normalized", False)),
            )
        elif isinstance(measurements, MeasurementTable):
            from model.meas_array_model import build_meas_ppc_from_table

            table_copy = deepcopy(measurements)
            is_norm = bool(getattr(measurements, "normalized", False))
            self.meas_ppc = build_meas_ppc_from_table(table_copy, source=str(self.meas_file), normalized=is_norm)
            self.measurements = self._measurement_sequence_from_table(table_copy, normalized=is_norm)
        else:
            table = getattr(measurements, "table", None)
            if isinstance(table, MeasurementTable):
                from model.meas_array_model import build_meas_ppc_from_table

                table_copy = deepcopy(table)
                is_norm = bool(getattr(measurements, "normalized", getattr(table, "normalized", False)))
                self.meas_ppc = build_meas_ppc_from_table(table_copy, source=str(self.meas_file), normalized=is_norm)
                self.measurements = self._measurement_sequence_from_table(table_copy, normalized=is_norm)
            else:
                raise TypeError(
                    "DC SE measurements must be a meas PPC dict or MeasurementTable; "
                    "Measurement object parsing is disabled."
                )
        self._record_profile_time("init.load_measurements", time.perf_counter() - stage_start)
        self.p_base = float(self.network.p_base)
        self.p_base_kW = float(self.network.p_base_kW)
        self.u_scale = float(self.network.u_scale)
        self.p_scale = float(self.network.p_scale)
        self.i_scale = float(self.network.i_scale)
        stage_start = time.perf_counter()
        self._build_array_device_context()
        self._record_profile_time("init.device_maps", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        self._attach_meas_ppc_device_pos()
        self._record_profile_time("init.measurement_device_pos", time.perf_counter() - stage_start)
        self._defer_prepare_finalize_pending = bool(defer_prepare_finalize)
        if defer_prepare_finalize:
            self.power_flow_seed_converged = False
            self.targeted_observability_pseudo_count = 0
            return self
        # Reference selection must see only active, unit-normalized real measurements.
        self.finalize_prepare(prepare_active_measurements=prepare_active_measurements)
        self._prepared = True
        self._record_profile_time("init.total", time.perf_counter() - profile_start)
        return self

    def _build_state_meta_arrays(self) -> Dict[str, np.ndarray]:
        n_state = int(getattr(self, "n_state", 0))
        side = np.full(n_state, "dc", dtype=object)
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

        voltage_state_pos = np.asarray(getattr(self, "voltage_state_pos", ()), dtype=np.int64)
        count = int(voltage_state_pos.size)
        if count:
            rows = slice(cursor, cursor + count)
            solver_pos = voltage_state_pos.astype(np.intp, copy=False)
            names = np.asarray(self._node_name_by_pos, dtype=object)[solver_pos]
            kind[rows] = "voltage"
            device_type[rows] = "DCNode"
            device_name[rows] = names
            component[rows] = "magnitude"
            legacy_label[rows] = np.char.add("V:", names.astype(str)).astype(object)
            local_device_pos = np.full(count, -1, dtype=np.int64)
            valid = voltage_state_pos < self._dc_node_device_pos_by_solver_pos.size
            if np.any(valid):
                local_device_pos[valid] = self._dc_node_device_pos_by_solver_pos[voltage_state_pos[valid].astype(np.intp, copy=False)]
            device_pos[rows] = local_device_pos
            device_type_code[rows] = DEVICE_TYPE_DCNode
            meas_type_code[rows] = MEAS_TYPE_V
            cursor += count

        zero_names = np.asarray(self._zero_branch_names, dtype=object)
        count = int(zero_names.size)
        if count:
            rows = slice(cursor, cursor + count)
            kind[rows] = "zero_current"
            device_type[rows] = "DCZeroBranch"
            device_name[rows] = zero_names
            component[rows] = "current"
            legacy_label[rows] = np.char.add("I_ZERO:", zero_names.astype(str)).astype(object)
            device_pos[rows] = np.arange(count, dtype=np.int64)
            device_type_code[rows] = DEVICE_TYPE_DCZeroBranch
            meas_type_code[rows] = MEAS_TYPE_I_FROM
            cursor += count

        break_names = np.asarray(self._break_names, dtype=object)
        count = int(break_names.size)
        if count:
            rows = slice(cursor, cursor + count)
            kind[rows] = "break_current"
            device_type[rows] = "DCBreak"
            device_name[rows] = break_names
            component[rows] = "current"
            legacy_label[rows] = np.char.add("I_BREAK:", break_names.astype(str)).astype(object)
            device_pos[rows] = np.arange(count, dtype=np.int64)
            device_type_code[rows] = DEVICE_TYPE_DCBreak
            meas_type_code[rows] = MEAS_TYPE_I_FROM
            cursor += count

        small_r_pos = np.asarray(getattr(self, "_small_r_branch_local_pos", ()), dtype=np.int64)
        count = int(small_r_pos.size)
        if count:
            rows = slice(cursor, cursor + count)
            branch_names_sub = np.asarray(self._branch_names, dtype=object)[small_r_pos.astype(np.intp, copy=False)]
            kind[rows] = "branch_zero_current"
            device_type[rows] = "DCBranch"
            device_name[rows] = branch_names_sub
            component[rows] = "current"
            legacy_label[rows] = np.char.add("I_LINE:", branch_names_sub.astype(str)).astype(object)
            device_pos[rows] = small_r_pos
            device_type_code[rows] = DEVICE_TYPE_DCBranch
            meas_type_code[rows] = MEAS_TYPE_I_FROM
            cursor += count

        dcdc_names = np.asarray(getattr(self, "_dcdc_names", ()), dtype=object)
        count = int(dcdc_names.size)
        if count:
            rows = slice(cursor, cursor + 2 * count)
            repeated_names = np.repeat(dcdc_names, 2)
            kind[rows] = np.tile(np.asarray(["dcdc_p_from", "dcdc_p_to"], dtype=object), count)
            device_type[rows] = "DCDCConverter"
            device_name[rows] = repeated_names
            terminal[rows] = np.tile(np.asarray(["from", "to"], dtype=object), count)
            component[rows] = "p"
            label_prefix = np.tile(np.asarray(["P_DCDC_FROM:", "P_DCDC_TO:"], dtype=object), count)
            legacy_label[rows] = np.char.add(label_prefix.astype(str), repeated_names.astype(str)).astype(object)
            device_pos[rows] = np.repeat(np.arange(count, dtype=np.int64), 2)
            device_type_code[rows] = DEVICE_TYPE_DCDCConverter
            meas_type_code[rows] = np.tile(np.asarray([MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO], dtype=np.int16), count)
            cursor += 2 * count

        vgen_names = np.asarray(self._v_generator_names, dtype=object)
        vgen_device_pos = np.asarray(self._v_generator_local_pos, dtype=np.int64)
        count = int(vgen_names.size)
        if count:
            rows = slice(cursor, cursor + count)
            kind[rows] = "v_generator_p"
            device_type[rows] = "DCGenerator"
            device_name[rows] = vgen_names
            component[rows] = "p"
            legacy_label[rows] = np.char.add("P_VGEN:", vgen_names.astype(str)).astype(object)
            device_pos[rows] = vgen_device_pos
            device_type_code[rows] = DEVICE_TYPE_DCGenerator
            meas_type_code[rows] = MEAS_TYPE_P_GEN
            cursor += count

        if cursor != n_state:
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

    @property
    def zero_tie_components(self) -> Tuple[np.ndarray, ...]:
        cache = self._zero_tie_components_cache
        if cache is None:
            offsets = np.asarray(getattr(self, "zero_tie_component_offsets", ()), dtype=np.int64)
            indices = np.asarray(getattr(self, "zero_tie_component_indices", ()), dtype=np.int32)
            if offsets.size <= 1:
                cache = ()
            else:
                cache = tuple(
                    indices[int(offsets[idx]) : int(offsets[idx + 1])]
                    for idx in range(int(offsets.size) - 1)
                )
            self._zero_tie_components_cache = cache
        return cache

    @zero_tie_components.setter
    def zero_tie_components(self, value) -> None:
        self._zero_tie_components_cache = value

    @property
    def voltage_state_nodes(self) -> Tuple[np.ndarray, ...]:
        cache = self._voltage_state_nodes_cache
        if cache is None:
            offsets = np.asarray(getattr(self, "voltage_state_node_offsets", ()), dtype=np.int64)
            indices = np.asarray(getattr(self, "voltage_state_node_indices", ()), dtype=np.int32)
            if offsets.size <= 1:
                cache = ()
            else:
                cache = tuple(
                    indices[int(offsets[idx]) : int(offsets[idx + 1])]
                    for idx in range(int(offsets.size) - 1)
                )
            self._voltage_state_nodes_cache = cache
        return cache

    @voltage_state_nodes.setter
    def voltage_state_nodes(self, value) -> None:
        self._voltage_state_nodes_cache = value

    def finalize_prepare(
        self,
        *,
        prepare_active_measurements: bool = True,
        measurements_already_normalized: bool = False,
    ) -> "DCStateEstimator":
        self._defer_prepare_finalize_pending = False
        if measurements_already_normalized:
            if hasattr(self.measurements, "normalized"):
                self.measurements.normalized = True
            _dc_tbl_n = getattr(self.measurements, "table", None)
            if _dc_tbl_n is not None:
                setattr(_dc_tbl_n, "normalized", True)
        self._disable_unavailable_measurements()
        stage_start = time.perf_counter()
        self._convert_measurements_to_pu()
        self._record_profile_time("init.convert_measurements_to_pu", time.perf_counter() - stage_start)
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
            self._record_profile_time("seed.total", time.perf_counter() - seed_start)
        stage_start = time.perf_counter()
        self.node_voltage_measurements = self._node_voltage_measurements()
        self.node_degrees = self._node_incident_degrees()
        self.references = self._select_reference_nodes()
        self._build_zero_tie_voltage_layout()
        gen_ctrl = self._gen_table[self._generator_rows.astype(np.intp, copy=False), DC_GEN_COLS["control_type"]].astype(np.int64, copy=False)
        self._v_generator_local_pos = np.flatnonzero(gen_ctrl == DC_CTRL_V).astype(np.int64, copy=False)
        self._v_generator_rows = self._generator_rows[self._v_generator_local_pos.astype(np.intp, copy=False)]
        self._v_generator_names = self._generator_names[self._v_generator_local_pos.astype(np.intp, copy=False)]
        self._generator_v_state_pos = np.full(self._generator_rows.size, -1, dtype=np.int64)
        if self._v_generator_local_pos.size:
            self._generator_v_state_pos[self._v_generator_local_pos.astype(np.intp, copy=False)] = np.arange(
                self._v_generator_local_pos.size,
                dtype=np.int64,
            )

        base_sw_count = int(self._zero_branch_names.size + self._break_names.size)
        small_r_pos = np.asarray(getattr(self, "_small_r_branch_local_pos", ()), dtype=np.int64)
        self._branch_switch_pos = np.full(self._branch_rows.size, -1, dtype=np.int64)
        if small_r_pos.size:
            self._branch_switch_pos[small_r_pos.astype(np.intp, copy=False)] = (
                base_sw_count + np.arange(small_r_pos.size, dtype=np.int64)
            )
        self.n_switch = int(base_sw_count + small_r_pos.size)
        self.n_dcdc_power = 2 * int(self._dcdc_names.size)
        self.n_v_generator = int(self._v_generator_names.size)
        self.switch_start = self.n_voltage
        self.dcdc_start = self.switch_start + self.n_switch
        self.v_generator_start = self.dcdc_start + self.n_dcdc_power
        self.n_state = self.v_generator_start + self.n_v_generator
        self._state_meta_arrays = None
        self._state_meta_cache = None
        self._state_labels_cache = None
        self._build_apply_state_index()
        self._build_initial_state_seed_arrays()
        self._build_measurement_plan_device_cache()
        self._record_profile_time("init.state_layout", time.perf_counter() - stage_start)
        self.targeted_observability_pseudo_count = 0
        self._observability_matrix_cache = None
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        raw_tbl_dc0 = getattr(self.measurements, "table", None)
        self._raw_input_max_idx = (
            int(np.max(raw_tbl_dc0.idx))
            if (raw_tbl_dc0 is not None and int(np.asarray(raw_tbl_dc0.idx).size) > 0)
            else 0
        )
        if prepare_active_measurements:
            stage_start = time.perf_counter()
            self._add_pseudo_power_measurements()
            self._add_power_balance_constraint_measurements()
            self._add_dcdc_loss_balance_constraints()
            self._record_profile_time("init.add_pseudo_measurements", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            self._refresh_active_measurement_indexes()
            self._record_profile_time("init.refresh_active_measurements", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            self.targeted_observability_pseudo_count = self._add_targeted_observability_pseudo_measurements()
            self._record_profile_time("init.targeted_observability_pseudo", time.perf_counter() - stage_start)
        else:
            empty_table = MeasurementTable(
                idx=np.asarray([], dtype=np.int64),
                name=np.asarray([], dtype=object),
                device_type=np.asarray([], dtype=object),
                device_name=np.asarray([], dtype=object),
                meas_type=np.asarray([], dtype=object),
                weight=np.asarray([], dtype=np.float64),
                valid=np.asarray([], dtype=bool),
                value=np.asarray([], dtype=np.float64),
                device_type_code=np.asarray([], dtype=np.int16),
                angle_mask=np.asarray([], dtype=bool),
                status_code=np.asarray([], dtype=np.int16),
                rows_by_device_type_code={},
                device_name_id=np.asarray([], dtype=np.int64),
                meas_type_code=np.asarray([], dtype=np.int16),
                device_pos=np.asarray([], dtype=np.int64),
            )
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
            self._active_normal_pattern = None
            self._active_normal_assembly_plan = None
            self._active_lower_normal_plan = None
            self._jacobian_builder = SparseJacobianBuilder((0, self.n_state))
            self._jacobian_builder._assume_fixed_pattern = True
            self._measurement_plan_cache = {}
            self._active_measurement_plan_tables_cache = self._active_measurement_plan_tables(empty_table)
            self._active_measurement_plan = self._measurement_plan(self._active_measurement_plan_tables_cache)
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._prepared = True
        return self

    def _warn_required_runtime_missing(self, name: str, context: str) -> None:
        message = f"DC SE requires {name} during {context}; object-network/no-PPC fallback is disabled."
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        raise RuntimeError(message)

    def _refresh_active_measurement_indexes(self) -> None:
        """Rebuild active measurement arrays and the vectorized measurement plan."""
        active_view = build_active_measurement_view(
            self.measurements,
            table_builder=_measurement_table_from_array_view,
            materialize_measurements=False,
        )
        self.measurement_table = active_view.source_table
        self._max_measurement_idx = int(self.measurement_table.idx.max()) if self.measurement_table.idx.size else 0
        self.active_measurements = active_view.measurements
        self.active_measurement_rows = active_view.source_rows
        self.active_measurement_table = active_view.table
        self.active_z = active_view.z
        self.active_weight = active_view.weight
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._active_rows_by_device_type_code = active_view.rows_by_device_type_code
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._real_voltage_observed_solver_pos_mask_cache = None
        self._invalidate_active_key_caches()
        self._weak_direction_candidate_jacobian_cache = None
        self._invalidate_estimate_factor_caches()
        self._last_bad_data_cache = None
        self._last_estimate_aat_runtime = None
        self._last_unmasked_pseudo_rows = set()
        self._measurement_plan_cache = {}
        self._active_measurement_plan_tables_cache = self._active_measurement_plan_tables(
            self.active_measurement_table
        )
        self._active_measurement_plan = self._measurement_plan(self._active_measurement_plan_tables_cache)
        handled_mask = self._active_measurement_plan.get("handled_mask")
        self.active_measurements_are_vectorized = bool(np.all(handled_mask)) if handled_mask is not None else False

    def _incremental_update_active_measurement_indexes(
        self,
        appended_measurements: object,
        *,
        source_row_start: Optional[int] = None,
        master_table: Optional[MeasurementTable] = None,
    ) -> bool:
        if not appended_measurements:
            return True
        if not hasattr(self, "active_measurements"):
            warnings.warn(
                "DC SE incremental active update requires active_measurements; full rebuild is required.",
                RuntimeWarning,
                stacklevel=2,
            )
            return False
        appended_table = _measurement_table_from_array_view(appended_measurements)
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
                "DC SE incremental active update requires appended measurement device_pos; "
                "name-based index rebuild is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            return False
        appended_device_pos = np.asarray(appended_device_pos, dtype=np.int64)
        if np.any(appended_device_pos < 0):
            warnings.warn(
                "DC SE incremental active update found appended rows without valid device_pos; "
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
                table_builder=_measurement_table_from_array_view,
                materialize_measurements=False,
            ),
            appended_view,
            source_row_start=source_row_start,
            base_source_rows=self.active_measurement_rows,
            table_builder=_measurement_table_from_array_view,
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
        self._measurement_plan_cache = {}
        self._active_measurement_plan_tables_cache = self._active_measurement_plan_tables(
            self.active_measurement_table
        )
        self._active_measurement_plan = self._measurement_plan(self._active_measurement_plan_tables_cache)
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        self._observability_matrix_cache = None
        self._weak_direction_candidate_jacobian_cache = None
        self._invalidate_estimate_factor_caches()
        self._last_bad_data_cache = None
        self._last_estimate_aat_runtime = None
        handled_mask = self._active_measurement_plan.get("handled_mask")
        self.active_measurements_are_vectorized = bool(np.all(handled_mask)) if handled_mask is not None else False
        return True

    @staticmethod
    def _populate_kind_masks(plan: Dict[str, np.ndarray]) -> None:
        """预计算各类量测的布尔掩码及按量测类型分组的紧凑切片计划，避免热循环中重复扫描与空分支计算。"""
        for key, max_kind in (
            ("branch_kind", MEAS_TYPE_I_TO),
            ("load_kind", MEAS_TYPE_I_LOAD),
            ("gen_kind", MEAS_TYPE_I_GEN),
            ("gen_ctrl", 2),
            ("switch_kind", MEAS_TYPE_I_TO),
            ("dcdc_kind", max(MEAS_TYPE_I_TO, MEAS_TYPE_P_LOSS_BALANCE)),
        ):
            kind = plan.get(key)
            if kind is None:
                continue
            mask_key = key.rsplit("_", 1)[0] + ("_ctrl_masks" if key.endswith("_ctrl") else "_kind_masks")
            plan[mask_key] = tuple((kind == k) for k in range(max_kind + 1))

        slices: Dict[str, object] = {}

        node_rows = plan.get("node_rows")
        if node_rows is not None and node_rows.size:
            slices["node_ones"] = np.ones(node_rows.size, dtype=np.float64)

        branch_rows = plan.get("branch_rows")
        if branch_rows is not None and branch_rows.size:
            b_masks = plan["branch_kind_masks"]
            b_i = plan["branch_i"]
            b_j = plan["branch_j"]
            b_ic = plan["branch_i_col"]
            b_jc = plan["branch_j_col"]
            b_inv_r = plan["branch_inv_r"]
            b_entries = {}
            for k in (
                MEAS_TYPE_P_FROM,
                MEAS_TYPE_V_FROM,
                MEAS_TYPE_I_FROM,
                MEAS_TYPE_P_TO,
                MEAS_TYPE_V_TO,
                MEAS_TYPE_I_TO,
            ):
                idx = np.flatnonzero(b_masks[k]).astype(np.intp, copy=False)
                if idx.size == 0:
                    continue
                inv_r_k = b_inv_r[idx]
                b_entries[k] = (
                    branch_rows[idx],
                    b_i[idx],
                    b_j[idx],
                    b_ic[idx],
                    b_jc[idx],
                    inv_r_k,
                    -inv_r_k if k in (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO) else None,
                    np.ones(idx.size, dtype=np.float64) if k in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO) else None,
                )
            slices["branch"] = b_entries

        load_rows = plan.get("load_rows")
        if load_rows is not None and load_rows.size:
            l_masks = plan["load_kind_masks"]
            l_pos = plan["load_pos"]
            l_col = plan["load_col"]
            l_pv0 = plan["load_pv0"]
            l_pv1 = plan["load_pv1"]
            l_pv2 = plan["load_pv2"]
            l_entries = {}
            for k in (MEAS_TYPE_P_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD):
                idx = np.flatnonzero(l_masks[k]).astype(np.intp, copy=False)
                if idx.size == 0:
                    continue
                l_entries[k] = (
                    load_rows[idx],
                    l_pos[idx],
                    l_col[idx],
                    l_pv0[idx],
                    l_pv1[idx],
                    l_pv2[idx],
                    np.ones(idx.size, dtype=np.float64) if k == MEAS_TYPE_V_LOAD else None,
                )
            slices["load"] = l_entries

        gen_rows = plan.get("gen_rows")
        if gen_rows is not None and gen_rows.size:
            g_masks = plan["gen_kind_masks"]
            g_ctrl = plan["gen_ctrl_masks"]
            g_pos = plan["gen_pos"]
            g_col = plan["gen_col"]
            g_pcol = plan["gen_p_col"]
            g_vgen = plan["gen_vgen_pos"]
            g_pset = plan["gen_p_set"]
            g_iset = plan["gen_i_set"]
            v_ctrl = g_ctrl[DC_CTRL_V]
            p_ctrl = g_ctrl[DC_CTRL_P]
            i_ctrl = g_ctrl[DC_CTRL_I]
            g_jac = {}
            idx_vg = np.flatnonzero(g_masks[MEAS_TYPE_V_GEN]).astype(np.intp, copy=False)
            if idx_vg.size:
                g_jac["v_gen"] = (gen_rows[idx_vg], g_col[idx_vg], np.ones(idx_vg.size, dtype=np.float64))
            idx_pv = np.flatnonzero(g_masks[MEAS_TYPE_P_GEN] & v_ctrl).astype(np.intp, copy=False)
            if idx_pv.size:
                g_jac["p_gen_v"] = (gen_rows[idx_pv], g_pcol[idx_pv], np.ones(idx_pv.size, dtype=np.float64))
            idx_pi = np.flatnonzero(g_masks[MEAS_TYPE_P_GEN] & i_ctrl).astype(np.intp, copy=False)
            if idx_pi.size:
                g_jac["p_gen_i"] = (gen_rows[idx_pi], g_col[idx_pi], g_iset[idx_pi])
            idx_iv = np.flatnonzero(g_masks[MEAS_TYPE_I_GEN] & v_ctrl).astype(np.intp, copy=False)
            if idx_iv.size:
                g_jac["i_gen_v"] = (
                    gen_rows[idx_iv],
                    g_pos[idx_iv],
                    g_col[idx_iv],
                    g_pcol[idx_iv],
                    g_vgen[idx_iv],
                )
            idx_ip = np.flatnonzero(g_masks[MEAS_TYPE_I_GEN] & p_ctrl).astype(np.intp, copy=False)
            if idx_ip.size:
                g_jac["i_gen_p"] = (gen_rows[idx_ip], g_pos[idx_ip], g_col[idx_ip], g_pset[idx_ip])
            slices["gen_jac"] = g_jac

        switch_rows = plan.get("switch_rows")
        if switch_rows is not None and switch_rows.size:
            s_masks = plan["switch_kind_masks"]
            s_i = plan["switch_i"]
            s_j = plan["switch_j"]
            s_ic = plan["switch_i_col"]
            s_jc = plan["switch_j_col"]
            s_col = plan["switch_col"]
            s_pos = plan["switch_pos"]
            s_entries = {}
            for k in (
                MEAS_TYPE_P_FROM,
                MEAS_TYPE_V_FROM,
                MEAS_TYPE_I_FROM,
                MEAS_TYPE_P_TO,
                MEAS_TYPE_V_TO,
                MEAS_TYPE_I_TO,
            ):
                idx = np.flatnonzero(s_masks[k]).astype(np.intp, copy=False)
                if idx.size == 0:
                    continue
                pos_k = s_pos[idx]
                valid_pos_k = pos_k >= 0
                if k in (MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_I_FROM):
                    const_k = np.ones(idx.size, dtype=np.float64)
                elif k == MEAS_TYPE_I_TO:
                    const_k = -np.ones(idx.size, dtype=np.float64)
                else:
                    const_k = None
                s_entries[k] = (
                    switch_rows[idx],
                    s_i[idx],
                    s_j[idx],
                    s_ic[idx],
                    s_jc[idx],
                    s_col[idx],
                    pos_k,
                    valid_pos_k,
                    bool(np.all(valid_pos_k)),
                    const_k,
                )
            slices["switch"] = s_entries

        dcdc_rows = plan.get("dcdc_rows")
        if dcdc_rows is not None and dcdc_rows.size:
            d_masks = plan["dcdc_kind_masks"]
            d_i = plan["dcdc_i"]
            d_j = plan["dcdc_j"]
            d_ic = plan["dcdc_i_col"]
            d_jc = plan["dcdc_j_col"]
            d_pc = plan["dcdc_p_col"]
            d_qc = plan["dcdc_q_col"]
            d_pos = plan["dcdc_pos"]
            d_entries = {}
            for k in (
                MEAS_TYPE_P_FROM,
                MEAS_TYPE_V_FROM,
                MEAS_TYPE_I_FROM,
                MEAS_TYPE_P_TO,
                MEAS_TYPE_V_TO,
                MEAS_TYPE_I_TO,
                MEAS_TYPE_P_LOSS_BALANCE,
            ):
                idx = np.flatnonzero(d_masks[k]).astype(np.intp, copy=False)
                if idx.size == 0:
                    continue
                conv_k = d_pos[idx]
                const_k = (
                    np.ones(idx.size, dtype=np.float64)
                    if k in (MEAS_TYPE_P_FROM, MEAS_TYPE_V_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_V_TO)
                    else None
                )
                d_entries[k] = (
                    dcdc_rows[idx],
                    d_i[idx],
                    d_j[idx],
                    d_ic[idx],
                    d_jc[idx],
                    d_pc[idx],
                    d_qc[idx],
                    2 * conv_k,
                    2 * conv_k + 1,
                    const_k,
                    conv_k,
                )
            slices["dcdc"] = d_entries

        plan["_kind_slices"] = slices

        # 冻结 DC 量测计划中的所有静态索引数组为只读，使 SparseJacobianBuilder.add_many 命中 O(1) 快路径
        def _freeze_plan_obj(obj) -> None:
            if isinstance(obj, np.ndarray):
                if obj.flags.writeable and (obj.base is None or obj.flags.owndata):
                    obj.flags.writeable = False
            elif isinstance(obj, dict):
                for _v in obj.values():
                    _freeze_plan_obj(_v)
            elif isinstance(obj, (tuple, list)):
                for _v in obj:
                    _freeze_plan_obj(_v)

        for _pk, _pv in plan.items():
            if _pk != "handled_mask":
                _freeze_plan_obj(_pv)

    def _normalize_measurements(self, measurements: Optional[object]):
        if measurements is None:
            return self.active_measurements
        if isinstance(measurements, dict) or isinstance(measurements, MeasurementPlanTable):
            return measurements
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            return measurements
        raise TypeError(
            "DC SE measurement runtime requires MeasurementPlanTable or MeasurementTableView; "
            "Measurement object iteration is disabled."
        )

    def _reset_subclass_measurement_plan_caches(self) -> None:
        self._active_measurement_plan = None
        self._measurement_plan_cache = {}

    def measurement_device_counts(self) -> Dict[int, int]:
        """Return DC measurement-device counts in DC plan order."""
        def size(name: str) -> int:
            return int(np.asarray(getattr(self, name, ())).size)

        zero_count = size("_zero_branch_names")
        break_count = size("_break_names")
        constraint_count = zero_count + break_count
        return {
            DEVICE_TYPE_DCNode: size("_raw_node_names_alive"),
            DEVICE_TYPE_DCBranch: size("_branch_names"),
            DEVICE_TYPE_DCBreak: break_count,
            DEVICE_TYPE_DCZeroBranch: zero_count,
            DEVICE_TYPE_DCGenerator: size("_generator_names"),
            DEVICE_TYPE_DCLoad: size("_load_names"),
            DEVICE_TYPE_DCDCConverter: size("_dcdc_names"),
            DEVICE_TYPE_DCZeroBranchConstraint: constraint_count,
            DEVICE_TYPE_DCBreakConstraint: constraint_count,
            DEVICE_TYPE_DCPowerBalance: int(getattr(self, "n_nodes", 0)),
        }

    def _dead_or_inactive_device_info(self) -> Tuple[Dict[int, set], Dict[int, Dict[str, float]]]:
        """按需返回原始 DC 模型中处于死岛或停运状态（未进入活岛求解计划）的设备名集合与电压基准。"""
        ppc = self._dc_ppc_dict()
        # DCSwitch 不进入求解器计划表，直接从拓扑 alive_mask 推导存活刀闸名，避免把全部合闸活刀闸误判为死设备
        _dc_topo_arr = ppc.get("_topology_arrays")
        _dc_sw_all = np.asarray(ppc.get("switch_name", ()), dtype=object)
        _dc_sw_alive_names: Any = ()
        if (
            _dc_topo_arr is not None
            and hasattr(_dc_topo_arr, "devices")
            and "switch" in _dc_topo_arr.devices
            and _dc_sw_all.size > 0
        ):
            _dc_sw_mask = np.asarray(_dc_topo_arr.devices["switch"].alive_mask, dtype=bool)
            if _dc_sw_mask.size == _dc_sw_all.size:
                _dc_sw_alive_names = _dc_sw_all[_dc_sw_mask]
        alive_by_code = {
            DEVICE_TYPE_DCNode: ("bus_name", getattr(self, "_raw_node_names_alive", ())),
            DEVICE_TYPE_DCBranch: ("branch_name", self._branch_names),
            DEVICE_TYPE_DCBreak: ("break_name", self._break_names),
            DEVICE_TYPE_DCSwitch: ("switch_name", _dc_sw_alive_names),
            DEVICE_TYPE_DCZeroBranch: ("zero_branch_name", self._zero_branch_names),
            DEVICE_TYPE_DCGenerator: ("gen_name", self._generator_names),
            DEVICE_TYPE_DCLoad: ("load_name", self._load_names),
            DEVICE_TYPE_DCDCConverter: ("dcdc_name", getattr(self, "_dcdc_names", ())),
        }
        dead_names: Dict[int, set] = {}
        dead_scales: Dict[int, Dict[str, object]] = {}
        bus_arr = np.asarray(ppc.get("bus", np.zeros((0, len(DC_BUS_COLS)))), dtype=np.float64)
        vbase_by_bus_id: Dict[int, float] = {}
        if bus_arr.ndim == 2 and bus_arr.shape[0] > 0:
            for b_r in range(bus_arr.shape[0]):
                vb_b = float(bus_arr[b_r, DC_BUS_COLS["vbase"]])
                if np.isfinite(vb_b) and vb_b > 0.0:
                    vbase_by_bus_id[int(bus_arr[b_r, DC_BUS_COLS["idx"]])] = float(self.u_scale) * vb_b
        node_ref_by_code = {
            DEVICE_TYPE_DCBranch: ("branch", (DC_BRANCH_COLS["i_node"],)),
            DEVICE_TYPE_DCBreak: ("break", (DC_BREAK_COLS["i_node"],)),
            DEVICE_TYPE_DCSwitch: ("switch", (DC_SWITCH_COLS["i_node"],)),
            DEVICE_TYPE_DCZeroBranch: ("zero_branch", (DC_ZERO_BRANCH_COLS["i_node"],)),
            DEVICE_TYPE_DCGenerator: ("gen", (DC_GEN_COLS["node"],)),
            DEVICE_TYPE_DCLoad: ("load", (DC_LOAD_COLS["node"],)),
            DEVICE_TYPE_DCDCConverter: ("dcdc", (DC_DCDC_COLS["i_node"], DC_DCDC_COLS["j_node"])),
        }
        for code, (name_key, alive_arr) in alive_by_code.items():
            all_names = np.asarray(ppc.get(name_key, ()), dtype=object)
            if all_names.size == 0:
                continue
            alive_set = {str(x) for x in np.asarray(alive_arr, dtype=object).tolist()}
            d_set = set()
            scale_map: Dict[str, object] = {}
            dev_tbl = None
            dev_node_cols: Tuple[int, ...] = ()
            if code in node_ref_by_code:
                tbl_k, dev_node_cols = node_ref_by_code[code]
                cand_tbl = np.asarray(ppc.get(tbl_k, ()), dtype=np.float64)
                if cand_tbl.ndim == 2 and dev_node_cols and cand_tbl.shape[1] > max(dev_node_cols):
                    dev_tbl = cand_tbl
            for r, raw_nm in enumerate(all_names.tolist()):
                nm = str(raw_nm)
                if not nm or nm in alive_set:
                    continue
                d_set.add(nm)
                if code == DEVICE_TYPE_DCNode and r < bus_arr.shape[0]:
                    vb = float(bus_arr[r, DC_BUS_COLS["vbase"]])
                    if np.isfinite(vb) and vb > 0.0:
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
        """Return DC measurement-device names in the same plan order as device_pos."""
        requested = None if requested_codes is None else {int(code) for code in requested_codes}
        constraint_names = np.concatenate(
            (
                np.asarray(self._zero_branch_names, dtype=object),
                np.asarray(self._break_names, dtype=object),
            )
        )
        names = {
            DEVICE_TYPE_DCNode: np.asarray(getattr(self, "_raw_node_names_alive", ()), dtype=object),
            DEVICE_TYPE_DCBranch: np.asarray(self._branch_names, dtype=object),
            DEVICE_TYPE_DCBreak: np.asarray(self._break_names, dtype=object),
            DEVICE_TYPE_DCZeroBranch: np.asarray(self._zero_branch_names, dtype=object),
            DEVICE_TYPE_DCGenerator: np.asarray(self._generator_names, dtype=object),
            DEVICE_TYPE_DCLoad: np.asarray(self._load_names, dtype=object),
            DEVICE_TYPE_DCDCConverter: np.asarray(getattr(self, "_dcdc_names", ()), dtype=object),
            DEVICE_TYPE_DCZeroBranchConstraint: constraint_names,
            DEVICE_TYPE_DCBreakConstraint: constraint_names,
            DEVICE_TYPE_DCPowerBalance: np.asarray(self._node_name_by_pos, dtype=object),
        }
        if requested is None:
            return names
        return {int(code): value for code, value in names.items() if int(code) in requested}

    def _vector_plans_for_measurement_plan_tables(self, plan_tables) -> Dict[str, Dict[str, np.ndarray]]:
        if self._measurement_plan_tables_are_active(plan_tables):
            plan = self._active_measurement_plan
            if plan is None:
                plan = self._measurement_plan(plan_tables)
                self._active_measurement_plan = plan
            return {"simple": plan}
        return {"simple": self._measurement_plan(plan_tables)}

    def _node_pos_from_idx(self, node_idx: int) -> int:
        lookup_ids = getattr(self, "_node_idx_lookup_ids", None)
        lookup_pos = getattr(self, "_node_idx_lookup_pos", None)
        if lookup_ids is None or lookup_pos is None:
            return -1
        ids = np.asarray(lookup_ids, dtype=np.int64)
        if ids.size == 0:
            return -1
        pos = int(np.searchsorted(ids, int(node_idx)))
        if pos < ids.size and int(ids[pos]) == int(node_idx):
            return int(np.asarray(lookup_pos, dtype=np.int64)[pos])
        return -1

    def _measurement_vectors(self, measurements) -> Tuple[np.ndarray, np.ndarray]:
        if measurements is None:
            table = self._active_measurement_table_ref()
            return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)
        if isinstance(measurements, dict) or isinstance(measurements, MeasurementPlanTable):
            table = self._common_measurement_plan_table(measurements).table
            return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)
        if measurements is self.active_measurements:
            return self.active_z, self.active_weight
        table = getattr(measurements, "table", None)
        if table is not None and len(table.value) == len(measurements):
            return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)
        raise TypeError(
            "DC SE measurement vectors require table-backed arrays; Measurement object iteration is disabled."
        )

    def _disable_unavailable_measurements(self) -> None:
        """Keep invalid/off-topology measurement rows out of unit conversion and WLS."""
        table = getattr(self.measurements, "table", None)
        table_valid = table.valid if table is not None and len(table.valid) == len(self.measurements) else None
        table_status = measurement_table_status_code(table) if table_valid is not None else None
        if table_valid is not None:
            device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
            precomputed_device_pos = getattr(table, "device_pos", None)
            if precomputed_device_pos is not None and np.asarray(precomputed_device_pos).size == len(table_valid):
                device_pos = np.asarray(precomputed_device_pos, dtype=np.int64)
            else:
                device_pos = self._measurement_device_pos_array(table)
            active = table_valid & (np.asarray(table.weight, dtype=np.float64) > 0.0)
            supported = np.isin(
                device_type_code,
                np.asarray(
                    [
                        DEVICE_TYPE_DCNode,
                        DEVICE_TYPE_DCBranch,
                        DEVICE_TYPE_DCBreak,
                        DEVICE_TYPE_DCZeroBranch,
                        DEVICE_TYPE_DCGenerator,
                        DEVICE_TYPE_DCLoad,
                        DEVICE_TYPE_DCDCConverter,
                        DEVICE_TYPE_DCPowerBalance,
                    ],
                    dtype=np.int16,
                ),
            )
            invalid_rows = np.flatnonzero(active & ((device_pos < 0) | ~supported))
            if invalid_rows.size:
                from secore.meas_prefilter import tag_dead_island_unavailable_rows

                dead_names_by_type, dead_scales_by_type = self._dead_or_inactive_device_info()
                tag_dead_island_unavailable_rows(
                    table,
                    invalid_rows,
                    self.params,
                    dead_device_names_by_type=dead_names_by_type,
                    dead_device_scales_by_type=dead_scales_by_type,
                    dead_power_scale=float(self.p_base),
                    dead_current_unit_factor=(
                        float(self.i_scale) * float(self.u_scale) * float(self.p_base_kW)
                        / (1000.0 * max(float(self.p_base), 1e-12))
                    ),
                )
                table_valid[invalid_rows] = False
                if table_status is not None:
                    table_status[invalid_rows] = MEAS_STATUS_INVALID
            return
        warnings.warn(
            "DC SE measurement availability requires a MeasurementTable with device_pos; object fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _node_voltage_measurements(self) -> Dict[int, float]:
        """Return valid real DCNode voltage measurements keyed by DC node index."""
        cached = getattr(self, "_node_voltage_measurement_cache", None)
        if cached is not None:
            return cached
        self._refresh_measurement_summary_cache()
        return getattr(self, "_node_voltage_measurement_cache", {})

    def _voltage_measurement_node_idx_from_pos(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> Optional[int]:
        """Return the DC node associated with a voltage measurement row."""
        pos = int(device_pos)
        if pos < 0:
            return None
        code = int(device_type_code)
        meas_code = int(meas_type_code)
        if code == DEVICE_TYPE_DCNode:
            if meas_code == MEAS_TYPE_V and pos < self._raw_node_idx_alive.size:
                return int(self._raw_node_idx_alive[pos])
            return None
        if code == DEVICE_TYPE_DCGenerator:
            if meas_code == MEAS_TYPE_V_GEN and pos < self._generator_node.size:
                return int(self._generator_node[pos])
            return None
        if code == DEVICE_TYPE_DCLoad:
            if meas_code == MEAS_TYPE_V_LOAD and pos < self._load_node.size:
                return int(self._load_node[pos])
            return None
        if code == DEVICE_TYPE_DCBranch:
            i_node, j_node = self._branch_i_node, self._branch_j_node
        elif code == DEVICE_TYPE_DCZeroBranch:
            i_node, j_node = self._zero_branch_i_node, self._zero_branch_j_node
        elif code == DEVICE_TYPE_DCBreak:
            i_node, j_node = self._break_i_node, self._break_j_node
        elif code == DEVICE_TYPE_DCDCConverter:
            i_node, j_node = self._dcdc_i_node, self._dcdc_j_node
        else:
            return None
        if pos >= i_node.size:
            return None
        if meas_code == MEAS_TYPE_V_FROM:
            return int(i_node[pos])
        if meas_code == MEAS_TYPE_V_TO:
            return int(j_node[pos])
        return None

    def voltage_measurement_node_idx(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> Optional[int]:
        """Return the DC node index associated with a voltage measurement row."""
        return self._voltage_measurement_node_idx_from_pos(
            device_type_code,
            device_pos,
            meas_type_code,
        )

    def _real_voltage_observation_nodes(self) -> Dict[int, float]:
        """Return nodes covered by real usable voltage measurements on any DC device."""
        cache = getattr(self, "_real_voltage_observation_node_cache", None)
        if cache is not None:
            return cache
        best: Dict[int, Tuple[float, float]] = {}
        table = getattr(self.measurements, "table", None)
        if table is not None and len(table.idx) == len(self.measurements):
            meas_type_code = self._ensure_table_meas_type_codes(table)
            device_pos = self._measurement_device_pos_array(table)
            device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
            status_code = measurement_table_status_code(table)
            voltage_mask = (
                np.asarray(table.valid, dtype=bool)
                & (np.asarray(table.weight, dtype=np.float64) > 0.0)
                & (status_code != MEAS_STATUS_PSEUDO)
                & np.isin(meas_type_code, _VOLTAGE_MEASUREMENT_TYPE_CODES)
                & (device_pos >= 0)
            )
            for row in np.flatnonzero(voltage_mask):
                node_idx = self._voltage_measurement_node_idx_from_pos(
                    int(device_type_code[row]),
                    int(device_pos[row]),
                    int(meas_type_code[row]),
                )
                if node_idx is None or self._node_pos_from_idx(node_idx) < 0:
                    continue
                weight = float(table.weight[row])
                current = best.get(int(node_idx))
                if current is None or weight > current[0]:
                    best[int(node_idx)] = (weight, float(table.value[row]))
        else:
            warnings.warn(
                "DC SE voltage observation scan requires a MeasurementTable with device_pos; object fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        cache = {node_idx: value for node_idx, (_weight, value) in best.items()}
        self._real_voltage_observation_node_cache = cache
        return cache

    def _real_voltage_observation_value_for_node(self, node_idx: Optional[int]) -> Optional[float]:
        """Return a real voltage value on the node or its compressed zero-tie component."""
        if node_idx is None:
            return None
        observed = self._real_voltage_observation_nodes()
        if node_idx in observed:
            return float(observed[node_idx])
        pos = self._node_pos_from_idx(node_idx)
        component_by_pos = getattr(self, "zero_tie_component_by_pos", None)
        component_offsets = getattr(self, "zero_tie_component_offsets", None)
        component_indices = getattr(self, "zero_tie_component_indices", None)
        if pos < 0 or component_by_pos is None or component_offsets is None or component_indices is None:
            return None
        component_idx = int(component_by_pos[int(pos)])
        if component_idx < 0 or component_idx + 1 >= int(np.asarray(component_offsets).size):
            return None
        start = int(component_offsets[component_idx])
        end = int(component_offsets[component_idx + 1])
        for member_pos in np.asarray(component_indices, dtype=np.int64)[start:end]:
            member_idx = int(self._node_idx_by_pos[int(member_pos)])
            if member_idx in observed:
                return float(observed[member_idx])
        return None

    def _voltage_pseudo_is_covered_by_pos(self, device_type_code: int, device_pos: int, meas_type_code: int) -> bool:
        """Check whether a voltage pseudo row is redundant because the node already has real V data."""
        node_idx = self._voltage_measurement_node_idx_from_pos(device_type_code, device_pos, meas_type_code)
        if node_idx is None:
            return False
        pos = self._node_pos_from_idx(int(node_idx))
        if pos < 0:
            return False
        covered = self._real_voltage_observed_solver_pos_mask()
        return bool(pos < covered.size and covered[int(pos)])

    def _node_incident_degrees(self) -> Dict[int, int]:
        """Count live DC topology terminals used when choosing island voltage references."""
        degrees = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=np.int64)
        for left, right in (
            (self._branch_i_pos, self._branch_j_pos),
            (self._zero_branch_i_pos, self._zero_branch_j_pos),
            (self._break_i_pos, self._break_j_pos),
        ):
            left = np.asarray(left, dtype=np.int64)
            right = np.asarray(right, dtype=np.int64)
            if left.size:
                valid = (left >= 0) & (left < degrees.size)
                if np.any(valid):
                    np.add.at(degrees, left[valid].astype(np.intp, copy=False), 1)
            if right.size:
                valid = (right >= 0) & (right < degrees.size)
                if np.any(valid):
                    np.add.at(degrees, right[valid].astype(np.intp, copy=False), 1)
        self._node_degree_by_pos = degrees
        return _NodeIndexedValueMap(self._node_idx_by_pos, degrees, np.ones(degrees.size, dtype=bool))

    def _select_reference_nodes(self) -> np.ndarray:
        """Choose one measured high-degree DC voltage reference per live DC topology island in O(N log N)."""
        n_nodes = int(getattr(self, "n_nodes", 0))
        measured_solver_mask = np.asarray(
            getattr(self, "_node_voltage_measurement_pos_mask_cache", np.zeros(n_nodes, dtype=bool)),
            dtype=bool,
        )
        if measured_solver_mask.size != n_nodes:
            voltage_measurements = self.node_voltage_measurements
            measured_node_idx = (
                np.fromiter(
                    (int(node_idx) for node_idx in voltage_measurements.keys()),
                    dtype=np.int64,
                    count=len(voltage_measurements),
                )
                if voltage_measurements
                else np.asarray([], dtype=np.int64)
            )
            measured_solver_mask = np.zeros(n_nodes, dtype=bool)
            if measured_node_idx.size:
                measured_solver_mask = np.isin(
                    np.asarray(self._node_idx_by_pos, dtype=np.int64),
                    measured_node_idx,
                    assume_unique=False,
                )
        degrees = np.asarray(getattr(self, "_node_degree_by_pos", np.zeros(n_nodes, dtype=np.int64)), dtype=np.int64)
        node_idx_by_pos = np.asarray(self._node_idx_by_pos, dtype=np.int64)
        topology_arrays = self._dc_topology_arrays
        bus_solver_pos = np.asarray(self._bus_solver_pos, dtype=np.int64)
        island_alive = np.asarray(topology_arrays.island_alive_mask, dtype=bool)
        n_islands = int(island_alive.size)
        if n_islands == 0 or not np.any(island_alive):
            return np.asarray([], dtype=np.int64)

        offsets = np.asarray(topology_arrays.island_bus_offsets, dtype=np.int64)
        bus_indices = np.asarray(topology_arrays.island_bus_indices, dtype=np.intp)
        island_counts = offsets[1 : n_islands + 1] - offsets[:n_islands]
        total_entries = int(bus_indices.size)
        if total_entries == 0:
            return np.asarray([], dtype=np.int64)

        # 向量化展开所有 (island_pos, solver_pos) 项，彻底消除多岛循环内反复 lexsort
        entry_island = np.repeat(np.arange(n_islands, dtype=np.int32), island_counts)
        entry_solver = bus_solver_pos[bus_indices]
        valid = island_alive[entry_island] & (entry_solver >= 0)
        if not np.any(valid):
            return np.asarray([], dtype=np.int64)
        v_isl = entry_island[valid]
        v_pos = entry_solver[valid]

        # 保持拓扑中每岛第一个有效 solver_pos 作为最终兜底
        first_all = np.empty(v_isl.size, dtype=bool)
        first_all[0] = True
        first_all[1:] = v_isl[1:] != v_isl[:-1]
        active_islands = v_isl[first_all]
        first_solver_pos = v_pos[first_all]

        best_measured = np.full(n_islands, -1, dtype=np.int64)
        if bool(np.any(measured_solver_mask)):
            m_mask = measured_solver_mask[v_pos.astype(np.intp, copy=False)]
            if np.any(m_mask):
                m_isl = v_isl[m_mask]
                m_pos = v_pos[m_mask]
                m_pos_intp = m_pos.astype(np.intp, copy=False)
                order_m = np.lexsort((node_idx_by_pos[m_pos_intp], -degrees[m_pos_intp], m_isl))
                s_isl_m = m_isl[order_m]
                s_pos_m = m_pos[order_m]
                first_m = np.empty(s_isl_m.size, dtype=bool)
                first_m[0] = True
                first_m[1:] = s_isl_m[1:] != s_isl_m[:-1]
                best_measured[s_isl_m[first_m]] = s_pos_m[first_m]

        chosen = best_measured[active_islands]
        need_fallback = chosen < 0
        if np.any(need_fallback):
            fb_islands = active_islands[need_fallback]
            ref_bus_arr = np.asarray(topology_arrays.island_reference_bus_pos, dtype=np.int64)[fb_islands]
            valid_bus = (ref_bus_arr >= 0) & (ref_bus_arr < bus_solver_pos.size)
            fb_solver = np.full(fb_islands.size, -1, dtype=np.int64)
            if np.any(valid_bus):
                fb_solver[valid_bus] = bus_solver_pos[ref_bus_arr[valid_bus].astype(np.intp, copy=False)]
            chosen[need_fallback] = np.where(fb_solver >= 0, fb_solver, first_solver_pos[need_fallback])
        return chosen.astype(np.int64, copy=False)

    def _build_zero_tie_voltage_layout(self) -> None:
        """Compress DC voltage states across explicit zero branches and breakers.

        Closed switches have already been contracted by PPC topology and do not
        appear as independent SE devices or constraints.
        """
        n = int(self.n_nodes)
        left_chunks = []
        right_chunks = []
        small_r_pos = np.asarray(getattr(self, "_small_r_branch_local_pos", ()), dtype=np.intp)
        small_r_i = self._branch_i_pos[small_r_pos] if small_r_pos.size else np.empty(0, dtype=np.int64)
        small_r_j = self._branch_j_pos[small_r_pos] if small_r_pos.size else np.empty(0, dtype=np.int64)
        for left, right in (
            (self._zero_branch_i_pos, self._zero_branch_j_pos),
            (self._break_i_pos, self._break_j_pos),
            (small_r_i, small_r_j),
        ):
            left = np.asarray(left, dtype=np.int64)
            right = np.asarray(right, dtype=np.int64)
            if left.size == 0:
                continue
            valid = (left >= 0) & (left < n) & (right >= 0) & (right < n)
            if np.any(valid):
                left_chunks.append(left[valid].astype(np.int32, copy=False))
                right_chunks.append(right[valid].astype(np.int32, copy=False))

        if left_chunks:
            graph_left = np.concatenate(left_chunks).astype(np.int32, copy=False)
            graph_right = np.concatenate(right_chunks).astype(np.int32, copy=False)
            graph = coo_matrix(
                (np.ones(graph_left.size, dtype=np.int8), (graph_left, graph_right)),
                shape=(n, n),
            )
            _component_count, roots = connected_components(graph, directed=False, return_labels=True)
            roots = roots.astype(np.int32, copy=False)
        else:
            roots = np.arange(n, dtype=np.int32)

        component_count = int(roots.max()) + 1 if roots.size else 0
        component_sizes = np.bincount(roots, minlength=component_count).astype(np.int64, copy=False)
        component_first = np.full(component_count, n, dtype=np.int64)
        if roots.size:
            np.minimum.at(component_first, roots.astype(np.intp, copy=False), np.arange(n, dtype=np.int64))
        component_order = np.argsort(component_first, kind="stable")
        if component_count and not np.array_equal(component_order, np.arange(component_count, dtype=component_order.dtype)):
            remap = np.empty(component_count, dtype=np.int32)
            remap[component_order.astype(np.intp, copy=False)] = np.arange(component_count, dtype=np.int32)
            roots = remap[roots.astype(np.intp, copy=False)]
            component_sizes = component_sizes[component_order.astype(np.intp, copy=False)]

        component_offsets = np.empty(component_count + 1, dtype=np.int64)
        component_offsets[0] = 0
        if component_count:
            component_offsets[1:] = np.cumsum(component_sizes, dtype=np.int64)
        component_indices = np.argsort(roots, kind="stable").astype(np.int32, copy=False)
        zero_tie_component_by_pos = roots.astype(np.int32, copy=False)
        offset = int(component_offsets[-1]) if component_offsets.size else 0
        self.zero_tie_component_offsets = component_offsets
        self.zero_tie_component_indices = component_indices[:offset]
        self._zero_tie_components_cache = None
        self.zero_tie_component_by_pos = zero_tie_component_by_pos

        component_sizes = np.diff(component_offsets).astype(np.int64, copy=False)
        self._has_zero_impedance_ties = bool(np.any(component_sizes > 1))
        component_first = component_indices[component_offsets[:-1].astype(np.intp, copy=False)].astype(np.int32, copy=False)
        component_for_pos = zero_tie_component_by_pos.astype(np.int64, copy=False)
        # 针对每个活动 DC 拓扑岛，将拥有合理有效电压量测数最多的拓扑母线设为定电压参考母线（电压值=稳健均值）
        fixed_voltage_by_component = np.full(component_count, np.nan, dtype=np.float64)
        fixed_v_by_comp = self._select_dc_fixed_voltage_components(component_for_pos, component_count)
        for comp_id, ref_v in fixed_v_by_comp.items():
            if 0 <= comp_id < component_count:
                fixed_voltage_by_component[comp_id] = max(float(ref_v), self.voltage_floor)
        fixed_component_mask = np.isfinite(fixed_voltage_by_component)
        state_components = np.flatnonzero(~fixed_component_mask).astype(np.int64, copy=False)
        state_index_by_component = np.full(component_count, -1, dtype=np.int32)
        if state_components.size:
            state_index_by_component[state_components.astype(np.intp, copy=False)] = np.arange(
                state_components.size,
                dtype=np.int32,
            )
        node_voltage_state = state_index_by_component[component_for_pos.astype(np.intp, copy=False)].astype(np.int32, copy=False)

        self.node_voltage_state = node_voltage_state
        self.voltage_state_pos = component_first[state_components.astype(np.intp, copy=False)].astype(np.int32, copy=False)
        component_for_ordered_nodes = component_for_pos[component_indices[:offset].astype(np.intp, copy=False)]
        variable_node_mask = ~fixed_component_mask[component_for_ordered_nodes.astype(np.intp, copy=False)]
        self.voltage_state_node_indices = component_indices[:offset][variable_node_mask].astype(np.int32, copy=False)
        variable_counts = component_sizes[state_components.astype(np.intp, copy=False)]
        self.voltage_state_node_offsets = np.empty(state_components.size + 1, dtype=np.int64)
        self.voltage_state_node_offsets[0] = 0
        if variable_counts.size:
            self.voltage_state_node_offsets[1:] = np.cumsum(variable_counts, dtype=np.int64)
        else:
            self.voltage_state_node_offsets = np.asarray([0], dtype=np.int64)
        self._voltage_state_nodes_cache = None
        self.voltage_col = node_voltage_state.copy()
        self.n_voltage = int(self.voltage_state_pos.size)
        self._voltage_expand_pos = self.voltage_state_node_indices.astype(np.int64, copy=False)
        self._voltage_expand_col = node_voltage_state[self._voltage_expand_pos.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        fixed_node_mask = fixed_component_mask[component_for_pos.astype(np.intp, copy=False)]
        if np.any(fixed_node_mask):
            self._ref_voltage_pos = np.flatnonzero(fixed_node_mask).astype(np.int64, copy=False)
            self._ref_voltage_value = fixed_voltage_by_component[
                component_for_pos[self._ref_voltage_pos.astype(np.intp, copy=False)].astype(np.intp, copy=False)
            ].astype(np.float64, copy=False)
            self.ref_voltages = {
                int(pos): float(value)
                for pos, value in zip(self._ref_voltage_pos, self._ref_voltage_value)
            }
        else:
            self.ref_voltages = {}
            self._ref_voltage_pos = np.array([], dtype=np.int64)
            self._ref_voltage_value = np.array([], dtype=np.float64)
        # 同步暴露定压参考节点与 solver_pos -> island_pos 映射（供无压锚直流岛豁免与结构认证使用）
        self._voltage_ref_nodes = self._ref_voltage_pos.copy()
        dc_node_isl = np.full(int(self.n_nodes), -1, dtype=np.int64)
        topo_arr = self._dc_topology_arrays
        bus_sp = np.asarray(getattr(self, "_bus_solver_pos", ()), dtype=np.int64)
        if topo_arr is not None and bus_sp.size > 0:
            isl_alive = np.asarray(topo_arr.island_alive_mask, dtype=bool)
            n_isls = int(isl_alive.size)
            offsets = np.asarray(topo_arr.island_bus_offsets, dtype=np.int64)
            bus_indices = np.asarray(topo_arr.island_bus_indices, dtype=np.intp)
            if n_isls > 0 and bus_indices.size > 0:
                isl_counts = offsets[1 : n_isls + 1] - offsets[:n_isls]
                ent_isl = np.repeat(np.arange(n_isls, dtype=np.int64), isl_counts)
                ent_sp = bus_sp[bus_indices]
                ok_sp = (ent_sp >= 0) & (ent_sp < int(self.n_nodes)) & isl_alive[ent_isl]
                if np.any(ok_sp):
                    dc_node_isl[ent_sp[ok_sp]] = ent_isl[ok_sp]
        self._dc_node_island_pos = dc_node_isl

    def _select_dc_fixed_voltage_components(
        self,
        component_by_pos: np.ndarray,
        n_components: int,
    ) -> Dict[int, float]:
        """针对每个活动 DC 拓扑岛，选出合理有效电压量测数最多的拓扑母线并求稳健均值。"""
        n_nodes = int(self._node_idx_by_pos.size)
        if n_nodes == 0 or n_components <= 0:
            return {}
        sample_pos, sample_val, sample_weights = self._voltage_reference_samples(component_by_pos)
        if not sample_pos.size:
            return {}

        # 构建每个 DC 求解节点所属的活动拓扑岛编号数组
        topology_arrays = self._dc_topology_arrays
        bus_solver_pos = np.asarray(getattr(self, "_bus_solver_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
        node_island_pos = np.full(n_nodes, -1, dtype=np.int64)
        island_alive = None
        if topology_arrays is not None and bus_solver_pos.size:
            island_alive = np.asarray(topology_arrays.island_alive_mask, dtype=bool)
            n_islands = int(island_alive.size)
            offsets = np.asarray(topology_arrays.island_bus_offsets, dtype=np.int64)
            bus_indices = np.asarray(topology_arrays.island_bus_indices, dtype=np.intp)
            if n_islands > 0 and bus_indices.size > 0:
                island_counts = offsets[1 : n_islands + 1] - offsets[:n_islands]
                entry_island = np.repeat(np.arange(n_islands, dtype=np.int64), island_counts)
                entry_solver = bus_solver_pos[bus_indices]
                valid_e = (entry_solver >= 0) & (entry_solver < n_nodes)
                if np.any(valid_e):
                    node_island_pos[entry_solver[valid_e].astype(np.intp, copy=False)] = entry_island[valid_e]
        return select_island_fixed_voltage_reference_buses(
            sample_pos,
            sample_val,
            component_by_pos,
            n_components,
            node_island_pos,
            sample_weights=sample_weights,
            island_alive_mask=island_alive,
            node_degree=np.asarray(getattr(self, "_node_degree_by_pos", np.zeros(n_nodes, dtype=np.int64)), dtype=np.int64),
            node_ids=np.asarray(self._node_idx_by_pos, dtype=np.int64),
            voltage_min=float(self._effective_voltage_min()),
            voltage_max=float(self.voltage_max),
        )

    @staticmethod
    def _int_array(values: Sequence[int]) -> np.ndarray:
        return np.asarray(values, dtype=np.int64)

    def _build_apply_state_index(self) -> None:
        """Cache device-to-state positions used when writing estimated values back to the model."""
        self._apply_branch_i = self._branch_i_pos.astype(np.int64, copy=False)
        self._apply_branch_j = self._branch_j_pos.astype(np.int64, copy=False)
        regular_br_mask = (np.abs(self._branch_r) > 1e-12) & (~np.asarray(getattr(self, "_small_r_branch_mask", np.zeros(self._branch_r.size, dtype=bool)), dtype=bool))
        self._apply_branch_inv_r = np.divide(
            1.0,
            self._branch_r,
            out=np.zeros_like(self._branch_r, dtype=np.float64),
            where=regular_br_mask,
        )
        self._apply_load_pos = self._load_pos.astype(np.int64, copy=False)
        load_rows = self._load_rows.astype(np.intp, copy=False)
        self._apply_load_pv0 = self._load_table[load_rows, DC_LOAD_COLS["pbase"]] * self._load_table[load_rows, DC_LOAD_COLS["pv0"]]
        self._apply_load_pv1 = self._load_table[load_rows, DC_LOAD_COLS["pbase"]] * self._load_table[load_rows, DC_LOAD_COLS["pv1"]]
        self._apply_load_pv2 = self._load_table[load_rows, DC_LOAD_COLS["pbase"]] * self._load_table[load_rows, DC_LOAD_COLS["pv2"]]
        gen_rows = self._generator_rows.astype(np.intp, copy=False)
        self._apply_generator_pos = self._generator_pos.astype(np.int64, copy=False)
        self._apply_generator_ctrl = self._gen_table[gen_rows, DC_GEN_COLS["control_type"]].astype(np.int64, copy=False)
        self._apply_generator_v_pos = self._generator_v_state_pos.astype(np.int64, copy=False)
        self._apply_generator_p_set = self._gen_table[gen_rows, DC_GEN_COLS["p_set"]].astype(np.float64, copy=False)
        self._apply_generator_i_set = self._gen_table[gen_rows, DC_GEN_COLS["i_set"]].astype(np.float64, copy=False)
        self._apply_break_i = self._break_i_pos.astype(np.int64, copy=False)
        self._apply_break_pos = np.arange(
            self._zero_branch_names.size,
            self._zero_branch_names.size + self._break_names.size,
            dtype=np.int64,
        )
        self._apply_zero_branch_i = self._zero_branch_i_pos.astype(np.int64, copy=False)
        self._apply_zero_branch_pos = np.arange(self._zero_branch_names.size, dtype=np.int64)
        self._apply_dcdc_i = self._dcdc_i_pos.astype(np.int64, copy=False)
        self._apply_dcdc_j = self._dcdc_j_pos.astype(np.int64, copy=False)
        self._apply_dcdc_pos = np.arange(self._dcdc_names.size, dtype=np.int64)

    def _build_measurement_plan_device_cache(self) -> None:
        """Cache per-device row-plan metadata shared by all measurement types."""
        node_solver_pos = self._raw_node_solver_pos_alive.astype(np.int64, copy=False)
        self._node_plan_node_pos = node_solver_pos
        self._node_plan_col = self.voltage_col[node_solver_pos.astype(np.intp, copy=False)].astype(np.int64, copy=False)

        self._branch_plan_i = self._branch_i_pos.astype(np.int64, copy=False)
        self._branch_plan_j = self._branch_j_pos.astype(np.int64, copy=False)
        self._branch_plan_i_col = self.voltage_col[self._branch_plan_i.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._branch_plan_j_col = self.voltage_col[self._branch_plan_j.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        regular_br_mask = (np.abs(self._branch_r) > 1e-12) & (~np.asarray(getattr(self, "_small_r_branch_mask", np.zeros(self._branch_r.size, dtype=bool)), dtype=bool))
        self._branch_plan_inv_r = np.divide(1.0, self._branch_r, out=np.zeros_like(self._branch_r), where=regular_br_mask)
        branch_sw_pos = np.asarray(getattr(self, "_branch_switch_pos", np.full(self._branch_rows.size, -1, dtype=np.int64)), dtype=np.int64)
        self._branch_plan_current_pos = branch_sw_pos
        self._branch_plan_current_col = np.where(branch_sw_pos >= 0, self.switch_start + branch_sw_pos, -1).astype(np.int64, copy=False)

        load_rows = self._load_rows.astype(np.intp, copy=False)
        self._load_plan_pos = self._load_pos.astype(np.int64, copy=False)
        self._load_plan_col = self.voltage_col[self._load_plan_pos.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._load_plan_pv0 = self._load_table[load_rows, DC_LOAD_COLS["pbase"]] * self._load_table[load_rows, DC_LOAD_COLS["pv0"]]
        self._load_plan_pv1 = self._load_table[load_rows, DC_LOAD_COLS["pbase"]] * self._load_table[load_rows, DC_LOAD_COLS["pv1"]]
        self._load_plan_pv2 = self._load_table[load_rows, DC_LOAD_COLS["pbase"]] * self._load_table[load_rows, DC_LOAD_COLS["pv2"]]

        gen_rows = self._generator_rows.astype(np.intp, copy=False)
        self._generator_plan_ctrl = self._gen_table[gen_rows, DC_GEN_COLS["control_type"]].astype(np.int64, copy=False)
        self._generator_plan_pos = self._generator_pos.astype(np.int64, copy=False)
        self._generator_plan_col = self.voltage_col[self._generator_plan_pos.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._generator_plan_vgen_pos = self._generator_v_state_pos.astype(np.int64, copy=False)
        self._generator_plan_p_col = np.where(
            self._generator_plan_vgen_pos >= 0,
            self.v_generator_start + self._generator_plan_vgen_pos,
            -1,
        ).astype(np.int64, copy=False)
        self._generator_plan_p_set = self._gen_table[gen_rows, DC_GEN_COLS["p_set"]].astype(np.float64, copy=False)
        self._generator_plan_i_set = self._gen_table[gen_rows, DC_GEN_COLS["i_set"]].astype(np.float64, copy=False)

        self._break_plan_i = self._break_i_pos.astype(np.int64, copy=False)
        self._break_plan_j = self._break_j_pos.astype(np.int64, copy=False)
        self._break_plan_i_col = self.voltage_col[self._break_plan_i.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._break_plan_j_col = self.voltage_col[self._break_plan_j.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._break_plan_current_pos = np.arange(self._zero_branch_names.size, self._zero_branch_names.size + self._break_names.size, dtype=np.int64)
        self._break_plan_current_col = self.switch_start + self._break_plan_current_pos

        self._zero_branch_plan_i = self._zero_branch_i_pos.astype(np.int64, copy=False)
        self._zero_branch_plan_j = self._zero_branch_j_pos.astype(np.int64, copy=False)
        self._zero_branch_plan_i_col = self.voltage_col[self._zero_branch_plan_i.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._zero_branch_plan_j_col = self.voltage_col[self._zero_branch_plan_j.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._zero_branch_plan_current_pos = np.arange(self._zero_branch_names.size, dtype=np.int64)
        self._zero_branch_plan_current_col = self.switch_start + self._zero_branch_plan_current_pos

        constraint_i = np.concatenate((self._zero_branch_i_pos, self._break_i_pos)).astype(np.int64, copy=False)
        constraint_j = np.concatenate((self._zero_branch_j_pos, self._break_j_pos)).astype(np.int64, copy=False)
        self._constraint_plan_i = constraint_i
        self._constraint_plan_j = constraint_j
        self._constraint_plan_i_col = self.voltage_col[constraint_i.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._constraint_plan_j_col = self.voltage_col[constraint_j.astype(np.intp, copy=False)].astype(np.int64, copy=False)

        self._dcdc_plan_i = self._dcdc_i_pos.astype(np.int64, copy=False)
        self._dcdc_plan_j = self._dcdc_j_pos.astype(np.int64, copy=False)
        self._dcdc_plan_i_col = self.voltage_col[self._dcdc_plan_i.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._dcdc_plan_j_col = self.voltage_col[self._dcdc_plan_j.astype(np.intp, copy=False)].astype(np.int64, copy=False)
        self._dcdc_plan_pos = np.arange(self._dcdc_names.size, dtype=np.int64)
        self._dcdc_plan_p_col = self.dcdc_start + 2 * self._dcdc_plan_pos
        self._dcdc_plan_q_col = self._dcdc_plan_p_col + 1
        dcdc_tbl_p = self._dc_ppc.get("dcdc", np.zeros((0, len(DC_DCDC_COLS)), dtype=np.float64))
        if self._dcdc_rows.size and dcdc_tbl_p.size:
            d_r_idx = self._dcdc_rows.astype(np.intp, copy=False)
            self._dcdc_plan_r1 = np.asarray(dcdc_tbl_p[d_r_idx, DC_DCDC_COLS["r1"]], dtype=np.float64)
            self._dcdc_plan_r2 = np.asarray(dcdc_tbl_p[d_r_idx, DC_DCDC_COLS["r2"]], dtype=np.float64)
        else:
            self._dcdc_plan_r1 = np.zeros(self._dcdc_names.size, dtype=np.float64)
            self._dcdc_plan_r2 = np.zeros(self._dcdc_names.size, dtype=np.float64)

        # 预构建直流母线节点电流守恒稀疏算子: I_bal = G_kcl @ V + A_sw @ I_sw = 0（纯线性常系数）
        n_nd = int(self.n_nodes)
        bi = self._branch_plan_i
        bj = self._branch_plan_j
        inv_r = self._branch_plan_inv_r
        valid_b = (bi >= 0) & (bi < n_nd) & (bj >= 0) & (bj < n_nd) & (bi != bj) & (inv_r > 0.0)
        if np.any(valid_b):
            bi_v = bi[valid_b]
            bj_v = bj[valid_b]
            g_v = inv_r[valid_b]
            g_rows = np.concatenate((bi_v, bi_v, bj_v, bj_v))
            g_cols = np.concatenate((bi_v, bj_v, bj_v, bi_v))
            g_vals = np.concatenate((g_v, -g_v, g_v, -g_v))
            self._dc_kcl_g_csr = coo_matrix((g_vals, (g_rows, g_cols)), shape=(n_nd, n_nd), dtype=np.float64).tocsr()
        else:
            self._dc_kcl_g_csr = coo_matrix((n_nd, n_nd), dtype=np.float64).tocsr()

        n_sw = int(self.n_switch)
        if n_sw > 0:
            small_r_pos = np.asarray(getattr(self, "_small_r_branch_local_pos", ()), dtype=np.intp)
            sw_br_i = self._branch_plan_i[small_r_pos] if small_r_pos.size else np.empty(0, dtype=np.int64)
            sw_br_j = self._branch_plan_j[small_r_pos] if small_r_pos.size else np.empty(0, dtype=np.int64)
            sw_i = np.concatenate((self._zero_branch_plan_i, self._break_plan_i, sw_br_i))
            sw_j = np.concatenate((self._zero_branch_plan_j, self._break_plan_j, sw_br_j))
            sw_p = np.arange(n_sw, dtype=np.int64)
            valid_sw = (sw_i >= 0) & (sw_i < n_nd) & (sw_j >= 0) & (sw_j < n_nd) & (sw_i != sw_j)
            if np.any(valid_sw):
                si_v = sw_i[valid_sw]
                sj_v = sw_j[valid_sw]
                sp_v = sw_p[valid_sw]
                self._dc_kcl_sw_csr = coo_matrix(
                    (
                        np.concatenate((np.ones(sp_v.size, dtype=np.float64), -np.ones(sp_v.size, dtype=np.float64))),
                        (np.concatenate((si_v, sj_v)), np.concatenate((sp_v, sp_v))),
                    ),
                    shape=(n_nd, n_sw),
                    dtype=np.float64,
                ).tocsr()
            else:
                self._dc_kcl_sw_csr = coo_matrix((n_nd, n_sw), dtype=np.float64).tocsr()
        else:
            self._dc_kcl_sw_csr = coo_matrix((n_nd, 0), dtype=np.float64).tocsr()

        j_row_parts = []
        j_col_parts = []
        j_val_parts = []
        if self._dc_kcl_g_csr.nnz > 0:
            g_coo = self._dc_kcl_g_csr.tocoo()
            v_cols = self.voltage_col[g_coo.col.astype(np.intp, copy=False)].astype(np.int64, copy=False)
            keep_vc = v_cols >= 0
            if np.any(keep_vc):
                j_row_parts.append(g_coo.row[keep_vc].astype(np.int64, copy=False))
                j_col_parts.append(v_cols[keep_vc])
                j_val_parts.append(np.asarray(g_coo.data[keep_vc], dtype=np.float64))
        if self._dc_kcl_sw_csr.nnz > 0:
            sw_coo = self._dc_kcl_sw_csr.tocoo()
            j_row_parts.append(sw_coo.row.astype(np.int64, copy=False))
            j_col_parts.append(sw_coo.col.astype(np.int64, copy=False) + int(self.switch_start))
            j_val_parts.append(np.asarray(sw_coo.data, dtype=np.float64))
        if j_row_parts:
            self._dc_kcl_jac_csr = coo_matrix(
                (np.concatenate(j_val_parts), (np.concatenate(j_row_parts), np.concatenate(j_col_parts))),
                shape=(n_nd, int(self.n_state)),
                dtype=np.float64,
            ).tocsr()
            self._dc_kcl_jac_csr.eliminate_zeros()
        else:
            self._dc_kcl_jac_csr = coo_matrix((n_nd, int(self.n_state)), dtype=np.float64).tocsr()

        self._build_measurement_plan_lookup_arrays()

    def _build_measurement_plan_lookup_arrays(self) -> None:
        cache_key = self._measurement_plan_lookup_cache_signature()
        if self._measurement_plan_lookup_cache_key == cache_key:
            return
        meas_kind_source = {
            DEVICE_TYPE_DCNode: _DC_NODE_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCBranch: _DC_TERMINAL_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCLoad: _DC_LOAD_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCGenerator: _DC_GEN_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCZeroBranch: _DC_TERMINAL_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCBreak: _DC_TERMINAL_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCDCConverter: _DC_DCDC_MEAS_TYPE_CODES,
            DEVICE_TYPE_DCPowerBalance: _DC_BALANCE_MEAS_TYPE_CODES,
        }
        self._measurement_plan_meas_kind_code_by_type_code = {
            int(code): _measurement_type_code_lookup(kind_map)
            for code, kind_map in meas_kind_source.items()
        }
        self._measurement_plan_lookup_cache_key = cache_key

    def _measurement_plan_lookup_cache_signature(self) -> Tuple[object, ...]:
        return ("dc_numeric_measurement_plan",)

    def _ensure_measurement_plan_lookup_arrays(self) -> None:
        if not hasattr(self, "_measurement_plan_meas_kind_code_by_type_code"):
            self._build_measurement_plan_lookup_arrays()

    def _measurement_name_arrays_by_type_code(self) -> Dict[int, np.ndarray]:
        constraint_names = np.concatenate(
            (
                np.asarray(self._zero_branch_names, dtype=object),
                np.asarray(self._break_names, dtype=object),
            )
        )
        return {
            DEVICE_TYPE_DCNode: np.asarray(getattr(self, "_raw_node_names_alive", ()), dtype=object),
            DEVICE_TYPE_DCBranch: np.asarray(self._branch_names, dtype=object),
            DEVICE_TYPE_DCBreak: np.asarray(self._break_names, dtype=object),
            DEVICE_TYPE_DCZeroBranch: np.asarray(self._zero_branch_names, dtype=object),
            DEVICE_TYPE_DCGenerator: np.asarray(self._generator_names, dtype=object),
            DEVICE_TYPE_DCLoad: np.asarray(self._load_names, dtype=object),
            DEVICE_TYPE_DCDCConverter: np.asarray(getattr(self, "_dcdc_names", ()), dtype=object),
            DEVICE_TYPE_DCZeroBranchConstraint: constraint_names,
            DEVICE_TYPE_DCBreakConstraint: constraint_names,
            DEVICE_TYPE_DCPowerBalance: np.asarray(self._node_name_by_pos, dtype=object),
        }

    def _attach_meas_ppc_device_pos(self) -> None:
        meas_ppc = getattr(self, "meas_ppc", None)
        if not isinstance(meas_ppc, dict):
            return
        name_arrays_by_code = self._measurement_name_arrays_by_type_code()
        device_pos = attach_device_pos_from_name_arrays(meas_ppc, name_arrays_by_code)
        table = getattr(getattr(self, "measurements", None), "table", None)
        if table is not None and int(getattr(table, "idx", np.asarray([])).size) == int(device_pos.size):
            table.device_pos = device_pos

    def _measurement_device_pos_array(
        self,
        table: MeasurementTable,
        device_pos_by_type_code: Optional[Dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        n_rows = int(table.idx.size)
        precomputed = getattr(table, "device_pos", None)
        has_precomputed = False
        if precomputed is not None and np.asarray(precomputed).size == n_rows:
            device_pos = np.asarray(precomputed, dtype=np.int64).copy()
            has_precomputed = True
        else:
            meas_ppc = getattr(self, "meas_ppc", None)
            ppc_device_pos = meas_ppc.get("device_pos") if isinstance(meas_ppc, dict) else None
            if isinstance(ppc_device_pos, np.ndarray) and int(ppc_device_pos.size) == n_rows:
                device_pos = np.asarray(ppc_device_pos, dtype=np.int64).copy()
                has_precomputed = True
            else:
                device_pos = np.empty(n_rows, dtype=np.int64)
                device_pos.fill(-1)
        if n_rows == 0 or np.all(device_pos >= 0):
            return device_pos
        # 仅当 device_pos 缺失，或处于 valid & (weight > 0) 且属受支持 DC 设备类型的活跃行仍未解析时告警；
        # 停运/死岛/已失活或 DCSwitch 行合法持有 device_pos == -1，严禁无差别误报刷屏。
        warn_needed = not has_precomputed
        if has_precomputed:
            v_arr_dp = np.asarray(getattr(table, "valid", np.ones(n_rows, dtype=bool)), dtype=bool)
            w_arr_dp = np.asarray(getattr(table, "weight", np.ones(n_rows, dtype=np.float64)), dtype=np.float64)
            dt_arr_dp = np.asarray(getattr(table, "device_type_code", np.zeros(n_rows, dtype=np.int16)), dtype=np.int16)
            sup_dt_dp = (
                DEVICE_TYPE_DCNode,
                DEVICE_TYPE_DCBranch,
                DEVICE_TYPE_DCBreak,
                DEVICE_TYPE_DCZeroBranch,
                DEVICE_TYPE_DCDCConverter,
                DEVICE_TYPE_DCGenerator,
                DEVICE_TYPE_DCLoad,
                DEVICE_TYPE_DCPowerBalance,
            )
            act_unresolved = (
                (device_pos < 0)
                & v_arr_dp
                & np.isfinite(w_arr_dp)
                & (w_arr_dp > 0.0)
                & np.isin(dt_arr_dp, sup_dt_dp)
            )
            warn_needed = bool(np.any(act_unresolved))
        if warn_needed:
            warnings.warn(
                "DC SE measurement device_pos contains unresolved rows; name-id/string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        table.device_pos = device_pos
        return device_pos

    @staticmethod
    def _ensure_table_meas_type_codes(table: MeasurementTable) -> np.ndarray:
        n_rows = int(table.idx.size)
        meas_type_code = getattr(table, "meas_type_code", None)
        if meas_type_code is not None:
            meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
            if meas_type_code.size == n_rows:
                if np.any(meas_type_code < 0):
                    warnings.warn(
                        "DC SE measurement meas_type_code contains unresolved rows; string fallback is disabled.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                table.meas_type_code = meas_type_code
                return meas_type_code
        warnings.warn(
            "DC SE measurement table is missing meas_type_code; string fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )
        meas_type_code = np.full(n_rows, -1, dtype=np.int16)
        table.meas_type_code = meas_type_code
        return meas_type_code

    def _measurement_table_for_indexed_plan(self, measurements: object) -> MeasurementTable:
        table = _measurement_table_from_array_view(measurements)
        self._ensure_table_meas_type_codes(table)
        table.device_pos = self._measurement_device_pos_array(table)
        return table

    def _active_measurement_plan_tables(self, active_table: MeasurementTable) -> Dict[str, MeasurementPlanTable]:
        """Build the DC active measurement plan table from one array pass."""
        self._ensure_measurement_plan_lookup_arrays()
        n_rows = int(active_table.idx.size)
        row = np.arange(n_rows, dtype=np.int64)
        device_type_code = np.asarray(active_table.device_type_code, dtype=np.int16)
        device_pos = self._measurement_device_pos_array(active_table)
        meas_type_code = self._ensure_table_meas_type_codes(active_table)
        meas_kind = np.full(n_rows, -1, dtype=np.int16)
        kind_code_maps = getattr(self, "_measurement_plan_meas_kind_code_by_type_code", {})
        for code_int, code_rows in rows_by_device_type_code(active_table).items():
            rows = np.asarray(code_rows, dtype=np.int64)
            if rows.size == 0:
                continue
            code_lookup = kind_code_maps.get(int(code_int))
            if code_lookup is None or code_lookup.size == 0:
                continue
            codes = meas_type_code[rows].astype(np.int64, copy=False)
            values = np.full(rows.size, -1, dtype=np.int16)
            in_range = (codes >= 0) & (codes < code_lookup.size)
            if np.any(in_range):
                values[in_range] = code_lookup[codes[in_range].astype(np.intp, copy=False)]
            meas_kind[rows] = values
        return {
            "simple": MeasurementPlanTable(
                table=active_table,
                row=row,
                device_type_code=device_type_code,
                meas_kind=meas_kind,
                device_pos=device_pos,
                handled=(meas_kind >= 0) & (device_pos >= 0),
            )
        }

    @staticmethod
    def _load_network(e_file: Path) -> SimpleNamespace:
        """Read the DC case and build topology references used by measurements."""
        ppc = load_dc_ppc_from_e_file(e_file)
        return _build_dc_se_ppc_namespace(ppc)

    @staticmethod
    def _run_power_flow_seed(network: object, params: StateEstimationParameters, e_file: Path) -> bool:
        seed_tol = max(float(params.power_flow_tol), 1e-6)
        ppc = DCStateEstimator._power_flow_seed_ppc_from_network(network)
        if ppc is None:
            return False
        from algorithm_parameters import PowerFlowParameters

        # 显式传入潮流参数对象，避免热启动种子求解在无 data/lf/lf.para 文件时触发 FileNotFoundError
        lf_params = PowerFlowParameters(
            tol=seed_tol,
            max_iter=int(params.power_flow_max_iter),
            min_voltage=float(params.power_flow_min_voltage),
            divergence_threshold=1e6,
            zero_impedance_threshold=float(getattr(params, "zero_impedance_threshold", DEFAULT_ZERO_IMPEDANCE_THRESHOLD)),
        )
        calc = DCPowerFlowCalc(
            ppc,
            parameters=lf_params,
            result_mode="none",
            linear_solver=getattr(network, "_se_power_flow_linear_solver", None),
        )
        calc.skip_lf_result = True
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = calc.run()
        except Exception:
            return False
        if rc != 0 or not calc.converged:
            return False
        DCStateEstimator._apply_power_flow_seed_calc_state_to_network(network, ppc, calc)
        return True

    @staticmethod
    def _copy_ppc_for_power_flow_seed(ppc):
        copied = dict(ppc)
        for key in (
            "bus",
            "branch",
            "load",
            "gen",
            "zero_branch",
            "switch",
            "break",
            "dcdc",
        ):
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
        if not (isinstance(source, dict) and source.get("format") == "dc_ppc_v1"):
            source = getattr(network, "_array_model", None)
        if not (isinstance(source, dict) and source.get("format") == "dc_ppc_v1"):
            return None
        ppc = DCStateEstimator._copy_ppc_for_power_flow_seed(source)
        seed_rows = getattr(network, "_se_power_flow_seed_rows", None)
        if seed_rows is not None:
            DCStateEstimator._apply_power_flow_seed_rows_to_ppc(ppc, seed_rows)
        return ppc

    @staticmethod
    def _apply_power_flow_seed_rows_to_ppc(ppc, seed_rows) -> None:
        bus = ppc.get("bus")
        if bus is None:
            return
        if not isinstance(seed_rows, dict):
            warnings.warn(
                "DC SE power-flow seed requires packed key arrays; row tuple fallback is disabled.",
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
                "DC SE power-flow seed requires same-sized measurement_key, ppc_row and value arrays.",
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
        dcdc = ppc.get("dcdc")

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
                bus_idx = bus[:, DC_BUS_COLS["idx"]].astype(np.int64, copy=False)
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
            bus[bus_rows, DC_BUS_COLS["voltage"]] = np.maximum(voltage_values[in_range][hit], 0.0)

        mask = (device_type == DEVICE_TYPE_DCNode) & (meas_type == MEAS_TYPE_V)
        rows, row_values = valid_rows(mask, bus.shape[0])
        if rows.size:
            bus[rows, DC_BUS_COLS["voltage"]] = np.maximum(row_values, 0.0)

        if isinstance(gen, np.ndarray) and gen.size:
            gen_device = device_type == DEVICE_TYPE_DCGenerator
            mask = gen_device & (meas_type == MEAS_TYPE_P_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                gen[rows, DC_GEN_COLS["p_set"]] = row_values
                gen[rows, DC_GEN_COLS["p"]] = row_values
            mask = gen_device & (meas_type == MEAS_TYPE_V_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                voltage = np.maximum(row_values, 0.0)
                gen[rows, DC_GEN_COLS["v_set"]] = voltage
                set_bus_voltage_by_idx(gen[rows, DC_GEN_COLS["node"]], voltage)
            mask = gen_device & (meas_type == MEAS_TYPE_I_GEN)
            rows, row_values = valid_rows(mask, gen.shape[0])
            if rows.size:
                gen[rows, DC_GEN_COLS["i_set"]] = row_values
                gen[rows, DC_GEN_COLS["current"]] = row_values

        if isinstance(load, np.ndarray) and load.size:
            load_device = device_type == DEVICE_TYPE_DCLoad
            mask = load_device & (meas_type == MEAS_TYPE_P_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                load[rows, DC_LOAD_COLS["pbase"]] = 1.0
                load[rows, DC_LOAD_COLS["pv0"]] = row_values
                load[rows, DC_LOAD_COLS["pv1"]] = 0.0
                load[rows, DC_LOAD_COLS["pv2"]] = 0.0
                load[rows, DC_LOAD_COLS["p"]] = row_values
            mask = load_device & (meas_type == MEAS_TYPE_V_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                set_bus_voltage_by_idx(load[rows, DC_LOAD_COLS["node"]], row_values)
            mask = load_device & (meas_type == MEAS_TYPE_I_LOAD)
            rows, row_values = valid_rows(mask, load.shape[0])
            if rows.size:
                load[rows, DC_LOAD_COLS["current"]] = row_values

        if isinstance(dcdc, np.ndarray) and dcdc.size:
            dcdc_device = device_type == DEVICE_TYPE_DCDCConverter
            mask = dcdc_device & (meas_type == MEAS_TYPE_P_FROM)
            rows, row_values = valid_rows(mask, dcdc.shape[0])
            if rows.size:
                dcdc[rows, DC_DCDC_COLS["p_set"]] = row_values
                dcdc[rows, DC_DCDC_COLS["i_p"]] = row_values
            mask = dcdc_device & (meas_type == MEAS_TYPE_P_TO)
            rows, row_values = valid_rows(mask, dcdc.shape[0])
            if rows.size:
                dcdc[rows, DC_DCDC_COLS["j_p"]] = row_values
            mask = dcdc_device & (meas_type == MEAS_TYPE_V_FROM)
            rows, row_values = valid_rows(mask, dcdc.shape[0])
            if rows.size:
                set_bus_voltage_by_idx(dcdc[rows, DC_DCDC_COLS["i_node"]], row_values)
            mask = dcdc_device & (meas_type == MEAS_TYPE_V_TO)
            rows, row_values = valid_rows(mask, dcdc.shape[0])
            if rows.size:
                set_bus_voltage_by_idx(dcdc[rows, DC_DCDC_COLS["j_node"]], row_values)
            mask = dcdc_device & (meas_type == MEAS_TYPE_I_FROM)
            rows, row_values = valid_rows(mask, dcdc.shape[0])
            if rows.size:
                dcdc[rows, DC_DCDC_COLS["i_set"]] = row_values
                dcdc[rows, DC_DCDC_COLS["i_c"]] = row_values
            mask = dcdc_device & (meas_type == MEAS_TYPE_I_TO)
            rows, row_values = valid_rows(mask, dcdc.shape[0])
            if rows.size:
                dcdc[rows, DC_DCDC_COLS["j_c"]] = row_values

    @staticmethod
    def _overlay_power_flow_seed_result_ppc(seed_ppc, result):
        if not isinstance(result, dict):
            return seed_ppc
        for key in (
            "bus",
            "branch",
            "load",
            "gen",
            "zero_branch",
            "switch",
            "break",
            "dcdc",
        ):
            value = result.get(key)
            if isinstance(value, np.ndarray):
                seed_ppc[key] = value
        return seed_ppc

    @staticmethod
    def _apply_power_flow_seed_ppc_to_network(network, ppc) -> None:
        network.ppc = ppc
        if hasattr(network, "_array_model"):
            network._array_model = ppc
        if hasattr(network, "topology"):
            network.topology = ppc.get("_topology_arrays", network.topology)

    @staticmethod
    def _apply_power_flow_seed_calc_state_to_network(network, ppc, calc) -> None:
        bus = ppc.get("bus")
        if hasattr(calc, "x") and hasattr(calc, "N"):
            voltage = np.asarray(calc.x[: calc.N], dtype=np.float64)
            if isinstance(bus, np.ndarray) and bus.size:
                active_bus_pos = getattr(calc, "_active_bus_pos", None)
                if isinstance(active_bus_pos, np.ndarray) and active_bus_pos.size == voltage.size:
                    rows = active_bus_pos.astype(np.intp, copy=False)
                    valid = (rows >= 0) & (rows < bus.shape[0])
                    if np.any(valid):
                        bus[rows[valid], DC_BUS_COLS["voltage"]] = voltage[valid]
                else:
                    node_pos = getattr(calc, "alive_node_dict", None)
                    if node_pos is not None and hasattr(node_pos, "get"):
                        bus[:, DC_BUS_COLS["voltage"]] = 0.0
                        for row, node_idx in enumerate(bus[:, DC_BUS_COLS["idx"]].astype(np.int64, copy=False)):
                            pos = node_pos.get(int(node_idx), -1)
                            if 0 <= int(pos) < voltage.size:
                                bus[row, DC_BUS_COLS["voltage"]] = voltage[int(pos)]
                    elif voltage.size == bus.shape[0]:
                        bus[:, DC_BUS_COLS["voltage"]] = voltage
            DCStateEstimator._apply_power_flow_seed_ppc_to_network(network, ppc)
            return
        result_ppc = DCStateEstimator._overlay_power_flow_seed_result_ppc(ppc, getattr(calc, "result", None))
        DCStateEstimator._apply_power_flow_seed_ppc_to_network(network, result_ppc)

    def _apply_measurement_seed_to_network(self) -> None:
        """Apply valid normalized measurements to network fields used by the LF seed."""
        seed_rows = self._power_flow_seed_rows
        if seed_rows is None:
            seed_rows = {
                "measurement_key": np.empty(0, dtype=np.int64),
                "ppc_row": np.empty(0, dtype=np.int64),
                "value": np.empty(0, dtype=np.float64),
            }
        setattr(self.network, "_se_power_flow_seed_rows", seed_rows)

    def _measurement_ppc_rows_for_device_positions(self, device_type_code: np.ndarray, device_pos: np.ndarray) -> np.ndarray:
        rows = np.full(np.asarray(device_pos).size, -1, dtype=np.int64)
        codes = np.asarray(device_type_code, dtype=np.int16)
        pos = np.asarray(device_pos, dtype=np.int64)

        def assign(code_value: int, source_rows: np.ndarray) -> None:
            mask = codes == int(code_value)
            if not np.any(mask):
                return
            local_pos = pos[mask]
            valid = (local_pos >= 0) & (local_pos < source_rows.size)
            selected = np.flatnonzero(mask)
            if np.any(valid):
                rows[selected[valid]] = source_rows[local_pos[valid].astype(np.intp, copy=False)]

        assign(DEVICE_TYPE_DCNode, self._raw_node_rows_alive)
        assign(DEVICE_TYPE_DCGenerator, self._generator_rows)
        assign(DEVICE_TYPE_DCLoad, self._load_rows)
        assign(DEVICE_TYPE_DCDCConverter, self._dcdc_rows)
        return rows

    @staticmethod
    def _values_for_plan_pos(plan_values: np.ndarray, device_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        values = np.asarray(plan_values, dtype=np.int64)
        pos = np.asarray(device_pos, dtype=np.int64)
        out = np.full(pos.size, -1, dtype=np.int64)
        valid = (pos >= 0) & (pos < values.size)
        if np.any(valid):
            out[valid] = values[pos[valid].astype(np.intp, copy=False)]
        return valid, out

    def _measurement_scale_for_codes(
        self,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
        rows_by_code: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        device_type_code = np.asarray(device_type_code, dtype=np.int16)
        device_pos = np.asarray(device_pos, dtype=np.int64)
        meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
        n_rows = int(device_type_code.size)
        available = np.zeros(n_rows, dtype=bool)
        scale = np.ones(n_rows, dtype=np.float64)
        from_pos = np.full(n_rows, -1, dtype=np.int64)
        to_pos = np.full(n_rows, -1, dtype=np.int64)
        n_nodes = int(self._node_voltage_file_base_by_pos.size)

        def rows_for(device_code: int) -> np.ndarray:
            if rows_by_code is not None:
                rows = rows_by_code.get(int(device_code))
                if rows is None:
                    return np.asarray([], dtype=np.int64)
                return np.asarray(rows, dtype=np.int64)
            return np.flatnonzero(device_type_code == int(device_code)).astype(np.int64, copy=False)

        def apply_node(rows: np.ndarray, node_pos_array: np.ndarray, voltage_code: int) -> None:
            if rows.size == 0:
                return
            valid_plan, node_pos = self._values_for_plan_pos(node_pos_array, device_pos[rows])
            valid_node = valid_plan & (node_pos >= 0) & (node_pos < n_nodes)
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            pos_valid = node_pos[valid_node].astype(np.intp, copy=False)
            kind = meas_type_code[rows_valid]
            voltage_mask = kind == int(voltage_code)
            if not np.any(voltage_mask):
                return
            selected = rows_valid[voltage_mask]
            from_pos[selected] = pos_valid[voltage_mask]
            available[selected] = True
            scale[selected] = self._node_voltage_file_base_by_pos[pos_valid[voltage_mask]]

        def apply_single(rows: np.ndarray, node_pos_array: np.ndarray, p_code: int, v_code: int, i_code: int) -> None:
            if rows.size == 0:
                return
            valid_plan, node_pos = self._values_for_plan_pos(node_pos_array, device_pos[rows])
            valid_node = valid_plan & (node_pos >= 0) & (node_pos < n_nodes)
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            pos_valid = node_pos[valid_node].astype(np.intp, copy=False)
            kind = meas_type_code[rows_valid]
            supported = (kind == int(p_code)) | (kind == int(v_code)) | (kind == int(i_code))
            if not np.any(supported):
                return
            selected = rows_valid[supported]
            selected_pos = pos_valid[supported]
            selected_kind = kind[supported]
            from_pos[selected] = selected_pos
            available[selected] = True
            scale[selected[selected_kind == int(p_code)]] = self.p_base
            voltage_mask = selected_kind == int(v_code)
            if np.any(voltage_mask):
                scale[selected[voltage_mask]] = self._node_voltage_file_base_by_pos[selected_pos[voltage_mask]]
            current_mask = selected_kind == int(i_code)
            if np.any(current_mask):
                scale[selected[current_mask]] = self._node_current_file_base_by_pos[selected_pos[current_mask]]

        def apply_terminal(rows: np.ndarray, i_pos_array: np.ndarray, j_pos_array: np.ndarray) -> None:
            if rows.size == 0:
                return
            i_valid_plan, i_pos = self._values_for_plan_pos(i_pos_array, device_pos[rows])
            j_valid_plan, j_pos = self._values_for_plan_pos(j_pos_array, device_pos[rows])
            valid_node = i_valid_plan & j_valid_plan & (i_pos >= 0) & (j_pos >= 0) & (i_pos < n_nodes) & (j_pos < n_nodes)
            rows_valid = rows[valid_node]
            if rows_valid.size == 0:
                return
            i_valid = i_pos[valid_node].astype(np.intp, copy=False)
            j_valid = j_pos[valid_node].astype(np.intp, copy=False)
            kind = meas_type_code[rows_valid]
            supported = (
                (kind == MEAS_TYPE_P_FROM)
                | (kind == MEAS_TYPE_P_TO)
                | (kind == MEAS_TYPE_V_FROM)
                | (kind == MEAS_TYPE_V_TO)
                | (kind == MEAS_TYPE_I_FROM)
                | (kind == MEAS_TYPE_I_TO)
                | (kind == MEAS_TYPE_P_LOSS_BALANCE)
            )
            if not np.any(supported):
                return
            selected = rows_valid[supported]
            selected_i = i_valid[supported]
            selected_j = j_valid[supported]
            selected_kind = kind[supported]
            from_pos[selected] = selected_i
            to_pos[selected] = selected_j
            available[selected] = True
            power_mask = (
                (selected_kind == MEAS_TYPE_P_FROM)
                | (selected_kind == MEAS_TYPE_P_TO)
                | (selected_kind == MEAS_TYPE_P_LOSS_BALANCE)
            )
            scale[selected[power_mask]] = self.p_base
            mask = selected_kind == MEAS_TYPE_V_FROM
            if np.any(mask):
                scale[selected[mask]] = self._node_voltage_file_base_by_pos[selected_i[mask]]
            mask = selected_kind == MEAS_TYPE_I_FROM
            if np.any(mask):
                scale[selected[mask]] = self._node_current_file_base_by_pos[selected_i[mask]]
            mask = selected_kind == MEAS_TYPE_V_TO
            if np.any(mask):
                scale[selected[mask]] = self._node_voltage_file_base_by_pos[selected_j[mask]]
            mask = selected_kind == MEAS_TYPE_I_TO
            if np.any(mask):
                scale[selected[mask]] = self._node_current_file_base_by_pos[selected_j[mask]]

        apply_node(rows_for(DEVICE_TYPE_DCNode), self._raw_node_solver_pos_alive, MEAS_TYPE_V)
        apply_terminal(rows_for(DEVICE_TYPE_DCBranch), self._branch_i_pos, self._branch_j_pos)
        apply_terminal(rows_for(DEVICE_TYPE_DCBreak), self._break_i_pos, self._break_j_pos)
        apply_terminal(rows_for(DEVICE_TYPE_DCZeroBranch), self._zero_branch_i_pos, self._zero_branch_j_pos)
        apply_terminal(rows_for(DEVICE_TYPE_DCDCConverter), self._dcdc_i_pos, self._dcdc_j_pos)
        apply_single(rows_for(DEVICE_TYPE_DCGenerator), self._generator_pos, MEAS_TYPE_P_GEN, MEAS_TYPE_V_GEN, MEAS_TYPE_I_GEN)
        apply_single(rows_for(DEVICE_TYPE_DCLoad), self._load_pos, MEAS_TYPE_P_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD)
        bal_rows_dc = rows_for(DEVICE_TYPE_DCPowerBalance)
        if bal_rows_dc.size:
            pos_b = device_pos[bal_rows_dc]
            n_dc_nodes_b = int(
                getattr(self, "n_nodes", 0)
                or int(getattr(self, "_node_voltage_file_base_by_pos", np.empty(0)).size)
                or len(self.node_index_map)
            )
            valid_b = (pos_b >= 0) & (pos_b < n_dc_nodes_b) & (meas_type_code[bal_rows_dc] == MEAS_TYPE_P_BALANCE)
            if np.any(valid_b):
                sel_b = bal_rows_dc[valid_b]
                available[sel_b] = True
                scale[sel_b] = self.p_base
                from_pos[sel_b] = pos_b[valid_b]
        return available, scale, from_pos, to_pos

    def _measurement_voltage_node_positions_from_codes(
        self,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        _available, _scale, from_pos, to_pos = self._measurement_scale_for_codes(
            device_type_code,
            device_pos,
            meas_type_code,
        )
        return from_pos, to_pos

    def _voltage_best_from_arrays(
        self,
        table: MeasurementTable,
        real_mask: np.ndarray,
        device_type_code: np.ndarray,
        meas_type_code: np.ndarray,
        from_pos: np.ndarray,
        to_pos: np.ndarray,
    ) -> Tuple[Mapping[int, float], Mapping[int, float]]:
        n_nodes = int(self._node_idx_by_pos.size)
        node_best_weight = np.full(n_nodes, -np.inf, dtype=np.float64)
        node_best_value = np.zeros(n_nodes, dtype=np.float64)
        real_best_weight = np.full(n_nodes, -np.inf, dtype=np.float64)
        real_best_value = np.zeros(n_nodes, dtype=np.float64)
        real_mask = self._reference_sample_mask(table, real_mask)
        row_index = np.arange(int(table.idx.size), dtype=np.int64)
        weight = np.asarray(table.weight, dtype=np.float64)
        value = np.asarray(table.value, dtype=np.float64)

        sample_pos_chunks = []
        sample_val_chunks = []
        sample_weight_chunks = []

        def update(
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
            in_range = (pos_values >= 0) & (pos_values < n_nodes)
            if not np.any(in_range):
                return
            rows_valid = rows[in_range]
            pos_valid = pos_values[in_range].astype(np.intp, copy=False)
            weights = weight[rows_valid]
            values = value[rows_valid]
            if collect_samples:
                sample_pos_chunks.append(pos_valid.astype(np.int32, copy=False))
                sample_val_chunks.append(values)
                sample_weight_chunks.append(weights)
            np.maximum.at(best_weight, pos_valid, weights)
            keep = weights >= best_weight[pos_valid]
            if np.any(keep):
                best_value[pos_valid[keep]] = values[keep]

        node_v_rows = row_index[real_mask & (device_type_code == DEVICE_TYPE_DCNode) & (meas_type_code == MEAS_TYPE_V)]
        update(node_v_rows, from_pos[node_v_rows], node_best_weight, node_best_value)
        update(node_v_rows, from_pos[node_v_rows], real_best_weight, real_best_value, collect_samples=True)
        gen_v_rows = row_index[real_mask & (device_type_code == DEVICE_TYPE_DCGenerator) & (meas_type_code == MEAS_TYPE_V_GEN)]
        load_v_rows = row_index[real_mask & (device_type_code == DEVICE_TYPE_DCLoad) & (meas_type_code == MEAS_TYPE_V_LOAD)]
        update(gen_v_rows, from_pos[gen_v_rows], real_best_weight, real_best_value, collect_samples=True)
        update(load_v_rows, from_pos[load_v_rows], real_best_weight, real_best_value, collect_samples=True)
        terminal_mask = (
            (device_type_code == DEVICE_TYPE_DCBranch)
            | (device_type_code == DEVICE_TYPE_DCZeroBranch)
            | (device_type_code == DEVICE_TYPE_DCBreak)
            | (device_type_code == DEVICE_TYPE_DCDCConverter)
        )
        v_from_rows = row_index[real_mask & terminal_mask & (meas_type_code == MEAS_TYPE_V_FROM)]
        v_to_rows = row_index[real_mask & terminal_mask & (meas_type_code == MEAS_TYPE_V_TO)]
        update(v_from_rows, from_pos[v_from_rows], real_best_weight, real_best_value, collect_samples=True)
        update(v_to_rows, to_pos[v_to_rows], real_best_weight, real_best_value, collect_samples=True)

        # 断路器/开关/零阻抗支路上的有效电压量测同时归属两端母线（若两端属不同拓扑母线则分别计入，同一母线不重复计数）
        dual_src_chunks = []
        dual_oth_chunks = []
        dual_val_chunks = []
        dual_weight_chunks = []
        tbl_dev_pos = getattr(table, "device_pos", None)
        if tbl_dev_pos is not None and int(np.asarray(tbl_dev_pos).size) == int(table.idx.size):
            dev_pos_arr = np.asarray(tbl_dev_pos, dtype=np.int64)
            for dev_code, i_arr, j_arr in (
                (DEVICE_TYPE_DCZeroBranch, self._zero_branch_i_pos, self._zero_branch_j_pos),
                (DEVICE_TYPE_DCBreak, self._break_i_pos, self._break_j_pos),
            ):
                i_plan = np.asarray(i_arr, dtype=np.int64)
                j_plan = np.asarray(j_arr, dtype=np.int64)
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
                    ok = v_s & v_o & (s_pos >= 0) & (s_pos < n_nodes) & (o_pos >= 0) & (o_pos < n_nodes)
                    if np.any(ok):
                        dual_src_chunks.append(s_pos[ok].astype(np.int32, copy=False))
                        dual_oth_chunks.append(o_pos[ok].astype(np.int32, copy=False))
                        dual_val_chunks.append(value[tie_rows[ok]].astype(np.float64, copy=False))
                        dual_weight_chunks.append(weight[tie_rows[ok]])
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
        self._node_voltage_measurement_pos_mask_cache = np.isfinite(node_best_weight)
        self._real_voltage_observation_pos_mask_cache = np.isfinite(real_best_weight)
        self._node_voltage_measurement_value_by_pos = node_best_value
        self._real_voltage_observation_value_by_pos = real_best_value
        self._real_voltage_observed_solver_pos_mask_cache = None
        return (
            _NodeIndexedValueMap(self._node_idx_by_pos, node_best_value, self._node_voltage_measurement_pos_mask_cache),
            _NodeIndexedValueMap(self._node_idx_by_pos, real_best_value, self._real_voltage_observation_pos_mask_cache),
        )

    _power_flow_seed_device_meas_rules = (
        (DEVICE_TYPE_DCNode, (MEAS_TYPE_V,)),
        (DEVICE_TYPE_DCGenerator, (MEAS_TYPE_P_GEN, MEAS_TYPE_V_GEN, MEAS_TYPE_I_GEN)),
        (DEVICE_TYPE_DCLoad, (MEAS_TYPE_P_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD)),
        (
            DEVICE_TYPE_DCDCConverter,
            (MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO),
        ),
    )

    def _measurement_runtime_array_cache_key(self) -> Tuple[object, ...]:
        return (
            obj_id_key(self),
            id(self._raw_node_solver_pos_alive),
            id(getattr(self, "_branch_i_pos", None)),
            id(getattr(self, "_branch_j_pos", None)),
            id(self._zero_branch_i_pos),
            id(self._zero_branch_j_pos),
            id(self._break_i_pos),
            id(self._break_j_pos),
            id(self._generator_pos),
            id(self._load_pos),
            id(getattr(self, "_dcdc_i_pos", None)),
            id(getattr(self, "_dcdc_j_pos", None)),
            float(getattr(self, "p_base", 0.0)),
            float(getattr(self, "u_scale", 0.0)),
            float(getattr(self, "i_scale", 0.0)),
        )

    @staticmethod
    def _cached_measurement_runtime_arrays(meas_ppc: Dict, n_rows: int, cache_key: Tuple[object, ...]):
        if meas_ppc.get("_dc_se_runtime_cache_key") != cache_key:
            return None
        arrays = tuple(meas_ppc.get(key) for key in ("device_pos", "available", "scale", "from_pos", "to_pos"))
        if any((not isinstance(value, np.ndarray)) or int(value.size) != int(n_rows) for value in arrays):
            return None
        return arrays

    def _normalize_measurements_to_pu_from_meas_ppc(self, table: MeasurementTable, meas_ppc: Dict) -> bool:
        meas = meas_ppc.get("meas")
        has_meas = isinstance(meas, np.ndarray) and meas.ndim == 2 and meas.shape[0] == table.idx.size
        cols = meas_ppc.get("meas_cols", MEAS_COLS)
        value = table.value
        valid = table.valid
        weight = table.weight
        status = measurement_table_status_code(table)
        n_rows = int(value.size)
        device_pos = getattr(table, "device_pos", None)
        if device_pos is not None:
            device_pos = np.asarray(device_pos, dtype=np.int64)
            if int(device_pos.size) != n_rows:
                device_pos = None
        if device_pos is None:
            ppc_device_pos = meas_ppc.get("device_pos")
            if isinstance(ppc_device_pos, np.ndarray) and int(ppc_device_pos.size) == n_rows:
                device_pos = np.asarray(ppc_device_pos, dtype=np.int64)
        device_type_code = meas_ppc.get("device_type_code_array")
        meas_type_code = meas_ppc.get("meas_type_code_array")
        if not isinstance(device_type_code, np.ndarray) and has_meas:
            device_type_code = meas[:, cols["device_type_code"]].astype(np.int16, copy=False)
        if not isinstance(meas_type_code, np.ndarray) and has_meas:
            meas_type_code = meas[:, cols["meas_type_code"]].astype(np.int16, copy=False)
        if isinstance(device_type_code, np.ndarray):
            device_type_code = np.asarray(device_type_code, dtype=np.int16)
        if isinstance(meas_type_code, np.ndarray):
            meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
        if device_pos is None or not isinstance(device_type_code, np.ndarray) or not isinstance(meas_type_code, np.ndarray):
            return False
        if device_pos.size != n_rows or device_type_code.size != n_rows or meas_type_code.size != n_rows:
            return False

        table.device_pos = device_pos
        table.device_type_code = device_type_code
        table.meas_type_code = meas_type_code
        self._ensure_measurement_plan_lookup_arrays()
        runtime_cache_key = self._measurement_runtime_array_cache_key()
        cached_runtime = self._cached_measurement_runtime_arrays(meas_ppc, n_rows, runtime_cache_key)
        if cached_runtime is None:
            available, scale, from_pos, to_pos = self._measurement_scale_for_codes(
                device_type_code,
                device_pos,
                meas_type_code,
                rows_by_code=rows_by_device_type_code(table),
            )
            runtime_copy = not bool(meas_ppc.get("_mutable_runtime_arrays", False))
            meas_ppc["device_pos"] = device_pos.astype(np.int64, copy=runtime_copy)
            meas_ppc["available"] = available.astype(bool, copy=runtime_copy)
            meas_ppc["scale"] = scale.astype(np.float64, copy=runtime_copy)
            meas_ppc["from_pos"] = from_pos.astype(np.int64, copy=runtime_copy)
            meas_ppc["to_pos"] = to_pos.astype(np.int64, copy=runtime_copy)
            meas_ppc["_dc_se_runtime_cache_key"] = runtime_cache_key
        else:
            device_pos, available, scale, from_pos, to_pos = cached_runtime
            device_pos = np.asarray(device_pos, dtype=np.int64)
            available = np.asarray(available, dtype=bool)
            scale = np.asarray(scale, dtype=np.float64)
            from_pos = np.asarray(from_pos, dtype=np.int64)
            to_pos = np.asarray(to_pos, dtype=np.int64)
        table.device_pos = device_pos
        table.available = available
        table.scale = scale
        table.from_pos = from_pos
        table.to_pos = to_pos

        candidate = valid & (weight > 0.0) & (status == MEAS_STATUS_NORMAL)
        unavailable = candidate & (~available)
        processable = candidate & available
        if np.any(processable):
            value[processable] = np.divide(
                value[processable],
                scale[processable],
                out=value[processable].copy(),
                where=np.abs(scale[processable]) > 1e-12,
            )
        table._normalized_row_mask = processable.copy()
        dead_names_by_type = None
        dead_scales_by_type = None
        if np.any(unavailable):
            dead_names_by_type, dead_scales_by_type = self._dead_or_inactive_device_info()
        from secore.meas_prefilter import (
            build_dc_device_limits_lookup,
            prefilter_electric_measurements,
        )

        dc_plan_rows_by_code = {
            DEVICE_TYPE_DCNode: getattr(self, "_raw_node_rows_alive", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCBranch: getattr(self, "_branch_rows", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCGenerator: getattr(self, "_generator_rows", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCLoad: getattr(self, "_load_rows", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCZeroBranch: getattr(self, "_zero_branch_rows", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCBreak: getattr(self, "_break_rows", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCSwitch: getattr(self, "_switch_rows", np.empty(0, dtype=np.int64)),
            DEVICE_TYPE_DCDCConverter: getattr(self, "_dcdc_rows", np.empty(0, dtype=np.int64)),
        }
        dc_device_limits = build_dc_device_limits_lookup(self._dc_ppc_dict(), dc_plan_rows_by_code)
        _pf_inv, pf_reasons = prefilter_electric_measurements(
            table,
            self.params,
            available_mask=available,
            raw_values=value,
            dead_device_names_by_type=dead_names_by_type,
            dead_device_scales_by_type=dead_scales_by_type,
            dead_power_scale=float(self.p_base),
            dead_current_unit_factor=(
                float(self.i_scale) * float(self.u_scale) * float(self.p_base_kW)
                / (1000.0 * max(float(self.p_base), 1e-12))
            ),
            side="dc",
            device_limits_lookup=dc_device_limits,
        )
        self._prefilter_reasons = pf_reasons
        processable = valid & (weight > 0.0) & available
        real_mask = processable & (status != MEAS_STATUS_PSEUDO)
        self.measurement_table = table
        active_key_array = self._active_key_array_from_arrays(
            device_type_code,
            device_pos,
            meas_type_code,
            processable,
        )
        self._set_active_key_caches_from_array(active_key_array)
        self._max_measurement_idx = int(table.idx.max()) if table.idx.size else 0
        self._node_voltage_measurement_cache, self._real_voltage_observation_node_cache = self._voltage_best_from_arrays(
            table,
            real_mask,
            device_type_code,
            meas_type_code,
            from_pos,
            to_pos,
        )
        self._power_flow_seed_rows = self._power_flow_seed_rows_from_arrays(
            table,
            processable,
            device_type_code,
            meas_type_code,
            device_pos,
        )
        try:
            self.measurements.normalized = True
        except AttributeError:
            pass
        meas_ppc["value_array"] = value
        meas_ppc["valid_array"] = valid
        meas_ppc["status_array"] = status
        if has_meas:
            meas[:, cols["value"]] = value.astype(np.float64, copy=False)
            meas[:, cols["valid"]] = valid.astype(np.float64, copy=False)
            meas[:, cols["status"]] = status.astype(np.float64, copy=False)
        meas_ppc["normalized"] = True
        object_count = list.__len__(self.measurements) if isinstance(self.measurements, list) else 0
        if object_count == n_rows and object_count > 0:
            for pos, meas_obj in enumerate(list.__iter__(self.measurements)):
                meas_obj.valid = bool(valid[pos])
                meas_obj.value = float(value[pos])
                meas_obj.status = int(status[pos])
        return True

    def _normalize_measurements_to_pu(self) -> None:
        table = _measurement_table_from_array_view(self.measurements)
        if getattr(self.measurements, "normalized", False):
            from secore.meas_prefilter import (
                build_dc_device_limits_lookup,
                prefilter_electric_measurements,
            )

            dc_plan_rows_by_code = {
                DEVICE_TYPE_DCNode: getattr(self, "_raw_node_rows_alive", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCBranch: getattr(self, "_branch_rows", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCGenerator: getattr(self, "_generator_rows", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCLoad: getattr(self, "_load_rows", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCZeroBranch: getattr(self, "_zero_branch_rows", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCBreak: getattr(self, "_break_rows", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCSwitch: getattr(self, "_switch_rows", np.empty(0, dtype=np.int64)),
                DEVICE_TYPE_DCDCConverter: getattr(self, "_dcdc_rows", np.empty(0, dtype=np.int64)),
            }
            dc_device_limits = build_dc_device_limits_lookup(self._dc_ppc_dict(), dc_plan_rows_by_code)
            avail_norm_dc, _, _, _ = self._measurement_scale_for_codes(
                table.device_type_code,
                table.device_pos,
                table.meas_type_code,
            )
            dead_names_dc, dead_scales_dc = self._dead_or_inactive_device_info()
            _pf_inv, pf_reasons = prefilter_electric_measurements(
                table,
                self.params,
                raw_values=table.value,
                available_mask=avail_norm_dc,
                dead_device_names_by_type=dead_names_dc,
                dead_device_scales_by_type=dead_scales_dc,
                dead_power_scale=float(self.p_base),
                dead_current_unit_factor=(
                    float(self.i_scale) * float(self.u_scale) * float(self.p_base_kW)
                    / (1000.0 * max(float(self.p_base), 1e-12))
                ),
                side="dc",
                device_limits_lookup=dc_device_limits,
                values_already_pu=True,
            )
            self._prefilter_reasons = pf_reasons
            if isinstance(getattr(self, "meas_ppc", None), dict):
                self.meas_ppc["normalized"] = True
                st_norm_dc = measurement_table_status_code(table)
                if "valid_array" in self.meas_ppc and np.asarray(self.meas_ppc["valid_array"]).size == table.valid.size:
                    self.meas_ppc["valid_array"][:] = table.valid
                if "status_array" in self.meas_ppc and np.asarray(self.meas_ppc["status_array"]).size == table.valid.size:
                    self.meas_ppc["status_array"][:] = st_norm_dc
                meas_mat_dc = self.meas_ppc.get("meas")
                if isinstance(meas_mat_dc, np.ndarray) and meas_mat_dc.ndim == 2 and meas_mat_dc.shape[0] == table.valid.size:
                    cols_dc = self.meas_ppc.get("meas_cols") or MEAS_COLS
                    if "valid" in cols_dc and cols_dc["valid"] < meas_mat_dc.shape[1]:
                        meas_mat_dc[:, cols_dc["valid"]] = table.valid.astype(np.float64, copy=False)
                    if "status" in cols_dc and cols_dc["status"] < meas_mat_dc.shape[1]:
                        meas_mat_dc[:, cols_dc["status"]] = st_norm_dc.astype(np.float64, copy=False)
            self.measurement_table = table
            self._refresh_measurement_summary_cache()
            return
        if isinstance(getattr(self, "meas_ppc", None), dict) and self._normalize_measurements_to_pu_from_meas_ppc(table, self.meas_ppc):
            return
        self.measurement_table = table
        self._set_active_key_caches(set())
        self._max_measurement_idx = int(table.idx.max()) if table.idx.size else 0
        self._node_voltage_measurement_cache = {}
        self._real_voltage_observation_node_cache = {}
        self._node_voltage_measurement_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
        self._real_voltage_observation_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
        self._node_voltage_measurement_value_by_pos = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=np.float64)
        self._real_voltage_observation_value_by_pos = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=np.float64)
        self._real_voltage_observed_solver_pos_mask_cache = None
        self._power_flow_seed_rows = {
            "measurement_key": np.empty(0, dtype=np.int64),
            "ppc_row": np.empty(0, dtype=np.int64),
            "value": np.empty(0, dtype=np.float64),
        }
        warnings.warn(
            "DC SE measurement normalization requires measurement PPC arrays; object/string fallback is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _convert_measurements_to_pu(self) -> None:
        self._normalize_measurements_to_pu()

    def _active_measurement_keys_ref(self) -> set:
        """Return active measurements as packed integer (device_type_code, device_pos, meas_type_code) keys."""
        code_cache = self._active_measurement_code_pos_cache
        if code_cache is not None:
            self._active_measurement_keys = code_cache
            self._active_measurement_key_cache = code_cache
            return code_cache
        keys = getattr(self, "_active_measurement_keys", None)
        if keys is None:
            self._refresh_measurement_summary_cache()
            keys = getattr(self, "_active_measurement_keys", None)
        return keys if keys is not None else set()

    # 伪量测表构造/追加的公共实现位于 BaseElectricStateEstimator，此处仅提供 DC 差异钩子
    def _measurement_table_snapshot(self) -> MeasurementTable:
        return _measurement_table_from_array_view(self.measurements)

    def _pseudo_append_base_table(self) -> Optional[MeasurementTable]:
        base_table = getattr(self.measurements, "table", None)
        if base_table is None:
            warnings.warn(
                "DC SE pseudo measurement append requires a PPC-backed measurement table; skipped table append.",
                RuntimeWarning,
                stacklevel=3,
            )
        return base_table

    def _after_pseudo_table_append(self) -> None:
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._weak_direction_candidate_jacobian_cache = None
        self._active_measurement_plan_tables_cache = None
        self._active_measurement_plan = None

    def _refresh_measurement_summary_cache(self) -> None:
        """Cache active measurement key sets and max row id for initialization scans."""
        node_voltage_best: Dict[int, float] = {}
        real_voltage_best: Dict[int, float] = {}
        table = getattr(self.measurements, "table", None)
        if table is not None and len(table.idx) == len(self.measurements):
            max_idx = int(table.idx.max()) if table.idx.size else 0
            active = np.asarray(table.valid, dtype=bool) & (np.asarray(table.weight, dtype=np.float64) > 0.0)
            device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
            meas_type_code = self._ensure_table_meas_type_codes(table)
            device_pos = self._measurement_device_pos_array(table)
            status_code = measurement_table_status_code(table)
            active_key_array = self._active_key_array_from_arrays(
                device_type_code,
                device_pos,
                meas_type_code,
                active,
            )
            from_pos, to_pos = self._measurement_voltage_node_positions_from_codes(
                device_type_code,
                device_pos,
                meas_type_code,
            )
            node_voltage_best, real_voltage_best = self._voltage_best_from_arrays(
                table,
                active & (status_code != MEAS_STATUS_PSEUDO),
                device_type_code,
                meas_type_code,
                from_pos,
                to_pos,
            )
        else:
            max_idx = 0
            warnings.warn(
                "DC SE measurement summary requires a MeasurementTable with device_pos; object fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        if table is not None and len(table.idx) == len(self.measurements):
            self._set_active_key_caches_from_array(active_key_array)
        else:
            self._set_active_key_caches(set())
        self._max_measurement_idx = max_idx
        self._node_voltage_measurement_cache = node_voltage_best
        self._real_voltage_observation_node_cache = real_voltage_best
        if table is None or len(table.idx) != len(self.measurements):
            self._node_voltage_measurement_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
            self._real_voltage_observation_pos_mask_cache = np.zeros(int(getattr(self, "n_nodes", 0)), dtype=bool)
            self._real_voltage_observed_solver_pos_mask_cache = None

    def _scaled_pseudo_pq_weight(self) -> float:
        """在高统计权重体系 (w=1/sigma^2, median >= 1e3) 下按 1e-3*median 标定弱功率伪量测权重。

        既对真实可观潮流保持 3 个数量级以上的松弛（零精度偏置），又避免原始法阵条件数跨度过大；
        旧单位权或常规百级权测试体系下自动维持原 pseudo_measurement_weight_pq 零回归。
        """
        base_w = float(self.pseudo_measurement_weight_pq)
        tbl = getattr(self.measurements, "table", None)
        if tbl is None or len(tbl.idx) == 0:
            return base_w
        w_arr = np.asarray(tbl.weight, dtype=np.float64)
        v_arr = np.asarray(tbl.valid, dtype=bool)
        st_arr = measurement_table_status_code(tbl)
        non_pseudo = (
            (np.asarray(st_arr, dtype=np.int16) != MEAS_STATUS_PSEUDO)
            if (st_arr is not None and np.asarray(st_arr).size == w_arr.size)
            else np.ones(w_arr.size, dtype=bool)
        )
        rw = w_arr[v_arr & non_pseudo & np.isfinite(w_arr) & (w_arr > 0.0) & (w_arr <= 1.0e6)]
        if rw.size > 0:
            med_w = float(np.median(rw))
            if med_w >= 1.0e3:
                return max(base_w, 1.0e-3 * med_w)
        return base_w

    def _add_pseudo_topology_measurements(self, next_idx: int) -> Tuple[int, set]:
        """Add weak P/V priors for unmeasured DC topology-device states."""
        topology_weight = self._scaled_pseudo_pq_weight()
        store_strings = False
        capacity = 2 * (self._zero_branch_names.size + self._break_names.size)
        pseudo_names = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_device_types = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_device_names = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_meas_types = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_device_type_codes = np.empty(capacity, dtype=np.int16)
        pseudo_device_positions = np.empty(capacity, dtype=np.int64)
        pseudo_meas_type_codes = np.empty(capacity, dtype=np.int16)
        pseudo_values = np.empty(capacity, dtype=np.float64)
        pseudo_weights = np.empty(capacity, dtype=np.float64)
        pseudo_count = 0
        added_key_chunks = []
        covered_voltage_pos = self._real_voltage_observed_solver_pos_mask()

        def append_rows(device_type_code: int, device_pos: np.ndarray, meas_type_code: int, values: np.ndarray) -> None:
            nonlocal pseudo_count
            count = int(device_pos.size)
            if count == 0:
                return
            end = pseudo_count + count
            pseudo_device_type_codes[pseudo_count:end] = int(device_type_code)
            pseudo_device_positions[pseudo_count:end] = device_pos.astype(np.int64, copy=False)
            pseudo_meas_type_codes[pseudo_count:end] = int(meas_type_code)
            pseudo_values[pseudo_count:end] = values.astype(np.float64, copy=False)
            pseudo_weights[pseudo_count:end] = topology_weight
            if store_strings:
                pseudo_names[pseudo_count:end] = ""
                pseudo_device_types[pseudo_count:end] = ""
                pseudo_device_names[pseudo_count:end] = ""
                pseudo_meas_types[pseudo_count:end] = ""
            added_key_chunks.append(
                self._active_measurement_key_array_for_type(
                    int(device_type_code),
                    device_pos.astype(np.int64, copy=False),
                    int(meas_type_code),
                )
            )
            pseudo_count = end

        for device_type_code, device_type, names, i_node, j_node, i_pos, p_values in (
            (
                DEVICE_TYPE_DCZeroBranch,
                "DCZeroBranch",
                self._zero_branch_names,
                self._zero_branch_i_node,
                self._zero_branch_j_node,
                self._zero_branch_i_pos,
                self._dc_ppc["zero_branch"][self._zero_branch_rows.astype(np.intp, copy=False), DC_ZERO_BRANCH_COLS["p"]]
                if self._zero_branch_rows.size and "p" in DC_ZERO_BRANCH_COLS
                else np.zeros(self._zero_branch_names.size, dtype=np.float64),
            ),
            (
                DEVICE_TYPE_DCBreak,
                "DCBreak",
                self._break_names,
                self._break_i_node,
                self._break_j_node,
                self._break_i_pos,
                self._dc_ppc["break"][self._break_rows.astype(np.intp, copy=False), DC_BREAK_COLS["p"]]
                if self._break_rows.size and "p" in DC_BREAK_COLS
                else np.zeros(self._break_names.size, dtype=np.float64),
            ),
        ):
            p_values = np.asarray(p_values, dtype=np.float64)
            device_count = int(names.size)
            if device_count == 0:
                continue
            device_pos = np.arange(device_count, dtype=np.int64)
            terminal_measured = np.zeros(device_count, dtype=bool)
            for meas_code in (MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO):
                keys = self._active_measurement_key_array_for_type(
                    int(device_type_code),
                    device_pos,
                    int(meas_code),
                )
                terminal_measured |= self._active_measurement_key_membership(keys)
            p_rows = device_pos[~terminal_measured]
            if p_rows.size:
                append_rows(int(device_type_code), p_rows, MEAS_TYPE_P_FROM, p_values[p_rows.astype(np.intp, copy=False)])

            i_pos_values = np.asarray(i_pos, dtype=np.int64)
            valid_i = (i_pos_values >= 0) & (i_pos_values < covered_voltage_pos.size)
            voltage_missing = np.ones(device_count, dtype=bool)
            if np.any(valid_i):
                voltage_missing[valid_i] = ~covered_voltage_pos[i_pos_values[valid_i].astype(np.intp, copy=False)]
            v_rows = device_pos[valid_i & voltage_missing]
            if v_rows.size:
                seed_pos = i_pos_values[v_rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)
                seed_values = np.maximum(self._node_voltage_by_pos[seed_pos], self.voltage_floor)
                append_rows(int(device_type_code), v_rows, MEAS_TYPE_V_FROM, seed_values)
        next_idx = self._append_pseudo_measurement_rows(
            next_idx,
            pseudo_names[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_device_types[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_device_names[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_meas_types[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_values[:pseudo_count],
            weights=pseudo_weights[:pseudo_count],
            device_type_codes=pseudo_device_type_codes[:pseudo_count],
            meas_type_codes=pseudo_meas_type_codes[:pseudo_count],
            device_positions=pseudo_device_positions[:pseudo_count],
        )
        added_keys = (
            set(np.concatenate(added_key_chunks).astype(object, copy=False))
            if added_key_chunks
            else set()
        )
        return next_idx, added_keys

    def _add_pseudo_power_measurements(self) -> None:
        """Add weak priors for devices whose file measurements are missing or invalid."""
        next_idx = self._next_measurement_idx()
        next_idx, topology_added_keys = self._add_pseudo_topology_measurements(next_idx)
        del topology_added_keys
        store_strings = False
        capacity = (
            2 * int(self._generator_names.size)
            + 2 * int(self._load_names.size)
            + 4 * int(self._dcdc_names.size)
            + int(getattr(self, "_raw_node_names_alive", np.empty(0)).size)
        )
        pseudo_names = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_device_types = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_device_names = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_meas_types = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        pseudo_device_type_codes = np.empty(capacity, dtype=np.int16)
        pseudo_device_positions = np.empty(capacity, dtype=np.int64)
        pseudo_meas_type_codes = np.empty(capacity, dtype=np.int16)
        pseudo_values = np.empty(capacity, dtype=np.float64)
        pseudo_count = 0

        def missing_rows(device_type_code: int, device_pos: np.ndarray, meas_type_code: int) -> np.ndarray:
            device_pos = np.asarray(device_pos, dtype=np.int64)
            if device_pos.size == 0:
                return np.empty(0, dtype=np.int64)
            keys = self._active_measurement_key_array_for_type(
                int(device_type_code),
                device_pos,
                int(meas_type_code),
            )
            return device_pos[~self._active_measurement_key_membership(keys)]

        def append_rows(device_type_code: int, device_pos: np.ndarray, meas_type_code: int, values: np.ndarray) -> None:
            nonlocal pseudo_count
            count = int(device_pos.size)
            if count == 0:
                return
            end = pseudo_count + count
            pseudo_device_type_codes[pseudo_count:end] = int(device_type_code)
            pseudo_device_positions[pseudo_count:end] = device_pos.astype(np.int64, copy=False)
            pseudo_meas_type_codes[pseudo_count:end] = int(meas_type_code)
            pseudo_values[pseudo_count:end] = values.astype(np.float64, copy=False)
            if store_strings:
                pseudo_names[pseudo_count:end] = ""
                pseudo_device_types[pseudo_count:end] = ""
                pseudo_device_names[pseudo_count:end] = ""
                pseudo_meas_types[pseudo_count:end] = ""
            pseudo_count = end

        covered_voltage_pos = self._real_voltage_observed_solver_pos_mask()
        pseudo_voltage_covered = np.asarray(covered_voltage_pos, dtype=bool).copy()
        for ref_v_pos in getattr(self, "ref_voltages", {}).keys():
            rp_int = int(ref_v_pos)
            if 0 <= rp_int < pseudo_voltage_covered.size:
                pseudo_voltage_covered[rp_int] = True

        def mark_dc_v_covered(solver_pos_arr: np.ndarray) -> None:
            sp = np.asarray(solver_pos_arr, dtype=np.int64)
            valid = (sp >= 0) & (sp < pseudo_voltage_covered.size)
            if np.any(valid):
                pseudo_voltage_covered[sp[valid].astype(np.intp, copy=False)] = True

        # 预计算全网同岛 IQR 清洗 + 拓扑 BFS 实测电压波前先验（用于无实测盲区全部伪电压，避免硬填 1.0 p.u. 引发系统偏置）
        dc_v_prior = self._build_dc_voltage_prior_by_pos(default_values=self._node_voltage_by_pos)

        def _dc_pseudo_v_for_pos(pos_arr: np.ndarray) -> np.ndarray:
            pos_i = np.asarray(pos_arr, dtype=np.intp)
            base_v = self._node_voltage_by_pos[pos_i].astype(np.float64, copy=True)
            if dc_v_prior.size == self._node_voltage_by_pos.size:
                if bool(getattr(self, "flat_start", False)):
                    return dc_v_prior[pos_i]
                is_nom = np.abs(base_v - 1.0) <= 1.0e-6
                if np.any(is_nom):
                    base_v[is_nom] = dc_v_prior[pos_i[is_nom]]
            return base_v

        gen_rows = self._generator_rows.astype(np.intp, copy=False)
        gen_table = self._gen_table
        gen_pos = np.arange(int(self._generator_names.size), dtype=np.int64)
        if gen_pos.size:
            gen_node_pos = self._generator_pos.astype(np.int64, copy=False)
            gen_p_values = gen_table[gen_rows, DC_GEN_COLS["p"]].astype(np.float64, copy=True)
            zero_p = gen_p_values == 0.0
            if np.any(zero_p):
                ctrl = gen_table[gen_rows, DC_GEN_COLS["control_type"]].astype(np.int64, copy=False)
                valid_v = (gen_node_pos >= 0) & (gen_node_pos < self._node_voltage_by_pos.size)
                current_ctrl = zero_p & (ctrl == DC_CTRL_I) & valid_v
                if np.any(current_ctrl):
                    gen_p_values[current_ctrl] = (
                        gen_table[gen_rows[current_ctrl], DC_GEN_COLS["i_set"]]
                        * self._node_voltage_by_pos[gen_node_pos[current_ctrl].astype(np.intp, copy=False)]
                    )
                set_ctrl = zero_p & ~current_ctrl
                if np.any(set_ctrl):
                    gen_p_values[set_ctrl] = gen_table[gen_rows[set_ctrl], DC_GEN_COLS["p_set"]]
            rows = missing_rows(DEVICE_TYPE_DCGenerator, gen_pos, MEAS_TYPE_P_GEN)
            append_rows(DEVICE_TYPE_DCGenerator, rows, MEAS_TYPE_P_GEN, gen_p_values[rows.astype(np.intp, copy=False)])
            valid_v = (gen_node_pos >= 0) & (gen_node_pos < covered_voltage_pos.size)
            rows = missing_rows(DEVICE_TYPE_DCGenerator, gen_pos, MEAS_TYPE_V_GEN)
            rows = rows[valid_v[rows.astype(np.intp, copy=False)] & ~covered_voltage_pos[gen_node_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)]]
            if rows.size:
                row_pos = gen_node_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)
                append_rows(DEVICE_TYPE_DCGenerator, rows, MEAS_TYPE_V_GEN, _dc_pseudo_v_for_pos(row_pos))
                mark_dc_v_covered(row_pos)

        load_rows = self._load_rows.astype(np.intp, copy=False)
        load_table = self._load_table
        load_pos = np.arange(int(self._load_names.size), dtype=np.int64)
        if load_pos.size:
            load_node_pos = self._load_pos.astype(np.int64, copy=False)
            valid_v = (load_node_pos >= 0) & (load_node_pos < self._node_voltage_by_pos.size)
            load_voltage = np.ones(load_pos.size, dtype=np.float64)
            if np.any(valid_v):
                load_voltage[valid_v] = self._node_voltage_by_pos[load_node_pos[valid_v].astype(np.intp, copy=False)]
            load_p_values = load_table[load_rows, DC_LOAD_COLS["p"]].astype(np.float64, copy=True)
            zero_p = load_p_values == 0.0
            if np.any(zero_p):
                load_p_values[zero_p] = load_table[load_rows[zero_p], DC_LOAD_COLS["pbase"]] * (
                    load_table[load_rows[zero_p], DC_LOAD_COLS["pv0"]]
                    + load_table[load_rows[zero_p], DC_LOAD_COLS["pv1"]] * load_voltage[zero_p]
                    + load_table[load_rows[zero_p], DC_LOAD_COLS["pv2"]] * load_voltage[zero_p] * load_voltage[zero_p]
                )
            rows = missing_rows(DEVICE_TYPE_DCLoad, load_pos, MEAS_TYPE_P_LOAD)
            append_rows(DEVICE_TYPE_DCLoad, rows, MEAS_TYPE_P_LOAD, load_p_values[rows.astype(np.intp, copy=False)])
            rows = missing_rows(DEVICE_TYPE_DCLoad, load_pos, MEAS_TYPE_V_LOAD)
            rows = rows[valid_v[rows.astype(np.intp, copy=False)] & ~covered_voltage_pos[load_node_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)]]
            if rows.size:
                l_pos = load_node_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)
                append_rows(DEVICE_TYPE_DCLoad, rows, MEAS_TYPE_V_LOAD, _dc_pseudo_v_for_pos(l_pos))
                mark_dc_v_covered(l_pos)

        dcdc_table = self._dc_ppc["dcdc"]
        dcdc_rows = self._dcdc_rows.astype(np.intp, copy=False)
        dcdc_pos = np.arange(int(self._dcdc_names.size), dtype=np.int64)
        if dcdc_pos.size:
            rows = missing_rows(DEVICE_TYPE_DCDCConverter, dcdc_pos, MEAS_TYPE_P_FROM)
            append_rows(DEVICE_TYPE_DCDCConverter, rows, MEAS_TYPE_P_FROM, dcdc_table[dcdc_rows[rows.astype(np.intp, copy=False)], DC_DCDC_COLS["i_p"]])
            rows = missing_rows(DEVICE_TYPE_DCDCConverter, dcdc_pos, MEAS_TYPE_P_TO)
            append_rows(DEVICE_TYPE_DCDCConverter, rows, MEAS_TYPE_P_TO, dcdc_table[dcdc_rows[rows.astype(np.intp, copy=False)], DC_DCDC_COLS["j_p"]])
            dcdc_i_pos = self._dcdc_i_pos.astype(np.int64, copy=False)
            dcdc_j_pos = self._dcdc_j_pos.astype(np.int64, copy=False)
            valid_i = (dcdc_i_pos >= 0) & (dcdc_i_pos < covered_voltage_pos.size)
            valid_j = (dcdc_j_pos >= 0) & (dcdc_j_pos < covered_voltage_pos.size)
            rows = missing_rows(DEVICE_TYPE_DCDCConverter, dcdc_pos, MEAS_TYPE_V_FROM)
            rows = rows[valid_i[rows.astype(np.intp, copy=False)] & ~covered_voltage_pos[dcdc_i_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)]]
            if rows.size:
                di_p = dcdc_i_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)
                append_rows(
                    DEVICE_TYPE_DCDCConverter,
                    rows,
                    MEAS_TYPE_V_FROM,
                    _dc_pseudo_v_for_pos(di_p),
                )
                mark_dc_v_covered(di_p)
            rows = missing_rows(DEVICE_TYPE_DCDCConverter, dcdc_pos, MEAS_TYPE_V_TO)
            rows = rows[valid_j[rows.astype(np.intp, copy=False)] & ~covered_voltage_pos[dcdc_j_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)]]
            if rows.size:
                dj_p = dcdc_j_pos[rows.astype(np.intp, copy=False)].astype(np.intp, copy=False)
                append_rows(
                    DEVICE_TYPE_DCDCConverter,
                    rows,
                    MEAS_TYPE_V_TO,
                    _dc_pseudo_v_for_pos(dj_p),
                )
                mark_dc_v_covered(dj_p)

        # 为不可观测区域中无任何真实电压观测且尚未覆盖伪电压的纯联络直流母线补充节点电压伪量测
        # （优先采用同连通岛 IQR 清洗 + 拓扑 BFS 实测波前传播先验，避免非标称运行工况硬填 1.0 p.u. 引发系统偏置）
        n_nodes_alive = int(getattr(self, "_raw_node_names_alive", np.empty(0)).size)
        if n_nodes_alive > 0 and pseudo_voltage_covered.size > 0:
            raw_solver_pos = np.asarray(self._raw_node_solver_pos_alive[:n_nodes_alive], dtype=np.int64)
            valid_n = (raw_solver_pos >= 0) & (raw_solver_pos < pseudo_voltage_covered.size)
            if np.any(valid_n):
                cand_dev = np.flatnonzero(valid_n).astype(np.int64, copy=False)
                cand_sp = raw_solver_pos[cand_dev]
                uncovered = ~pseudo_voltage_covered[cand_sp.astype(np.intp, copy=False)]
                if np.any(uncovered):
                    u_dev = cand_dev[uncovered]
                    u_sp = cand_sp[uncovered]
                    _, first_idx = np.unique(u_sp, return_index=True)
                    first_idx.sort()
                    rep_dev = missing_rows(DEVICE_TYPE_DCNode, u_dev[first_idx], MEAS_TYPE_V)
                    if rep_dev.size:
                        rep_sp = raw_solver_pos[rep_dev.astype(np.intp, copy=False)]
                        rep_vals = np.ones(rep_dev.size, dtype=np.float64)
                        ok_sp = (rep_sp >= 0) & (rep_sp < dc_v_prior.size)
                        if np.any(ok_sp):
                            rep_vals[ok_sp] = dc_v_prior[rep_sp[ok_sp].astype(np.intp, copy=False)]
                        append_rows(DEVICE_TYPE_DCNode, rep_dev, MEAS_TYPE_V, rep_vals)
        scaled_pq_w = self._scaled_pseudo_pq_weight()
        pseudo_w_arg = (
            np.full(pseudo_count, scaled_pq_w, dtype=np.float64)
            if scaled_pq_w > float(self.pseudo_measurement_weight_pq)
            else None
        )
        next_idx = self._append_pseudo_measurement_rows(
            next_idx,
            pseudo_names[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_device_types[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_device_names[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_meas_types[:pseudo_count] if store_strings else np.asarray([], dtype=object),
            pseudo_values[:pseudo_count],
            weights=pseudo_w_arg,
            device_type_codes=pseudo_device_type_codes[:pseudo_count],
            meas_type_codes=pseudo_meas_type_codes[:pseudo_count],
            device_positions=pseudo_device_positions[:pseudo_count],
        )

    def _build_dc_voltage_prior_by_pos(self, default_values: Optional[np.ndarray] = None) -> np.ndarray:
        """基于直流实测电压种子做 IQR 粗差清洗与同岛 O(N+E) 拓扑 BFS 波前传播，构造盲区节点伪电压先验。"""
        n_nodes = int(getattr(self, "n_nodes", 0))
        if n_nodes <= 0:
            return np.empty(0, dtype=np.float64)
        base_pos = np.asarray(getattr(self, "_real_voltage_sample_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
        base_val = np.asarray(getattr(self, "_real_voltage_sample_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        extra_pos = np.asarray(getattr(self, "_extra_voltage_sample_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
        extra_val = np.asarray(getattr(self, "_extra_voltage_sample_val", np.empty(0, dtype=np.float64)), dtype=np.float64)
        ref_pos = np.asarray(getattr(self, "_ref_voltage_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
        ref_val = np.asarray(getattr(self, "_ref_voltage_value", np.empty(0, dtype=np.float64)), dtype=np.float64)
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
        for ai_attr, aj_attr in (
            ("_branch_i_pos", "_branch_j_pos"),
            ("_break_i_pos", "_break_j_pos"),
            ("_zero_branch_i_pos", "_zero_branch_j_pos"),
            ("_dcdc_i_pos", "_dcdc_j_pos"),
        ):
            ai = np.asarray(getattr(self, ai_attr, np.empty(0, dtype=np.int64)), dtype=np.int64).ravel()
            aj = np.asarray(getattr(self, aj_attr, np.empty(0, dtype=np.int64)), dtype=np.int64).ravel()
            if ai.size > 0 and aj.size == ai.size:
                ei_parts.append(ai)
                ej_parts.append(aj)
        edge_i = np.concatenate(ei_parts) if ei_parts else np.empty(0, dtype=np.int64)
        edge_j = np.concatenate(ej_parts) if ej_parts else np.empty(0, dtype=np.int64)
        v_lo = max(float(getattr(self, "voltage_min", self.voltage_floor)) + 0.05, 0.70)
        v_hi = min(float(self.voltage_max) - 0.05, 1.35)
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

    def _add_power_balance_constraint_measurements(self) -> None:
        """为纯联络零注入直流拓扑母线追加行均衡紧 KCL 电流守恒约束 (G_kcl @ V + A_sw @ I_sw = 0)。"""
        node_count = int(getattr(self, "n_nodes", 0))
        jac_csr = self._dc_kcl_jac_csr
        if node_count <= 0 or jac_csr is None or jac_csr.shape[0] != node_count or jac_csr.nnz == 0:
            return

        has_ext = np.zeros(node_count, dtype=bool)
        for attr in ("_generator_pos", "_load_pos", "_dcdc_i_pos", "_dcdc_j_pos"):
            pos_arr = np.asarray(getattr(self, attr, ()), dtype=np.int64)
            if pos_arr.size:
                valid_p = pos_arr[(pos_arr >= 0) & (pos_arr < node_count)]
                if valid_p.size:
                    has_ext[valid_p] = True

        jac_deg = np.diff(jac_csr.indptr)
        zi_mask = (~has_ext) & (jac_deg > 0)
        if not np.any(zi_mask):
            return

        base_table = _measurement_table_from_array_view(self.measurements)
        base_count = int(base_table.idx.size)
        balance_code = int(DEVICE_TYPE_DCPowerBalance)

        jac_sq = np.zeros(node_count, dtype=np.float64)
        nz_r = np.flatnonzero(jac_deg > 0)
        if nz_r.size:
            jac_sq[nz_r] = np.add.reduceat(jac_csr.data * jac_csr.data, jac_csr.indptr[:-1][nz_r])
        jac_sq = np.maximum(jac_sq, 1.0)
        med_jac_sq = float(np.median(jac_sq[zi_mask]))

        min_stiff = 10.0
        p90_stiff = 100.0 * med_jac_sq
        max_stiff = p90_stiff
        med_w = 100.0
        max_w = 100.0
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
                is_br_flow = (bdt[real_m] == DEVICE_TYPE_DCBranch) & (
                    ~np.isin(bmt[real_m], (MEAS_TYPE_V, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO))
                )
                row_jac_est = np.where(is_br_flow, 0.5 * med_jac_sq, 1.0)
                real_stiff = rw * row_jac_est
                min_stiff = max(float(np.percentile(real_stiff, 5)), 1.0)
                p90_stiff = max(float(np.percentile(real_stiff, 90)), 100.0)
                max_stiff = float(np.max(real_stiff))

        # 精确区分电压测点 (||H||^2=1) 与支路潮流/电流测点 (||H||^2~0.5*jac_sq) 的真实行刚度，
        # 下界以中位数权重 med_w 定标并对超低阻母线放行至 1e5 安全地板，防止极端高精度 max_w 锁死法方程条件数
        ref_stiff = max(p90_stiff, 0.5 * max_stiff)
        cond_stiff_cap = min(max(5.0e7 * min_stiff, 5.0e3 * max_stiff), 1.0e11)
        target_stiff = min(max(1.0e4 * ref_stiff, 1.0e6), cond_stiff_cap)
        max_zi_w = min(max(1.5e7, 200.0 * max_w), 2.5e8)
        min_zi_w = min(max(1.0e5, 10.0 * med_w), max_zi_w)
        zi_floor = np.where(jac_sq > 1.0e4, 1.0e5, min_zi_w)
        node_zi_w = np.clip(target_stiff / jac_sq, zi_floor, max_zi_w)

        if base_count > 0:
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            existing_bal = np.flatnonzero((bdt == balance_code) & np.asarray(base_table.valid, dtype=bool))
            if existing_bal.size > 0:
                bdp = getattr(base_table, "device_pos", None)
                if bdp is not None and np.asarray(bdp).size == base_count:
                    bdp_arr = np.asarray(bdp, dtype=np.int64)
                    for r_b in existing_bal.tolist():
                        s_pos = int(bdp_arr[r_b])
                        if 0 <= s_pos < node_count and zi_mask[s_pos]:
                            if float(jac_sq[s_pos]) > 1.0e4:
                                base_table.weight[r_b] = float(node_zi_w[s_pos])
                            else:
                                base_table.weight[r_b] = max(float(base_table.weight[r_b]), float(node_zi_w[s_pos]))
                            zi_mask[s_pos] = False

        zi_pos = np.flatnonzero(zi_mask).astype(np.int64)
        if zi_pos.size == 0:
            return

        next_idx = self._next_measurement_idx()
        row_count = int(zi_pos.size)
        empty_obj = np.asarray([], dtype=object)
        balance_table = MeasurementTable(
            idx=np.arange(next_idx, next_idx + row_count, dtype=np.int64),
            name=empty_obj,
            device_type=empty_obj,
            device_name=empty_obj,
            meas_type=empty_obj,
            weight=node_zi_w[zi_pos].astype(np.float64, copy=True),
            valid=np.ones(row_count, dtype=bool),
            value=np.zeros(row_count, dtype=np.float64),
            device_type_code=np.full(row_count, balance_code, dtype=np.int16),
            angle_mask=np.zeros(row_count, dtype=bool),
            status_code=np.full(row_count, MEAS_STATUS_NORMAL, dtype=np.int16),
            rows_by_device_type_code={balance_code: np.arange(row_count, dtype=np.int64)},
            device_name_id=np.full(row_count, -1, dtype=np.int64),
            meas_type_code=np.full(row_count, MEAS_TYPE_P_BALANCE, dtype=np.int16),
            device_pos=zi_pos,
        )
        self._append_pseudo_measurement_table(balance_table, record_summary=False)

    def _add_dcdc_loss_balance_constraints(self) -> None:
        """为所有存活 DCDC 换流器追加双端口有功损耗守恒物理等式约束：
        P_i + P_j - r1 * (P_i / V_i)^2 - r2 * (P_j / V_j)^2 = 0。
        """
        n_dcdc = int(getattr(self, "_dcdc_names", np.empty(0)).size)
        self.n_dcdc = n_dcdc
        if n_dcdc <= 0:
            return
        base_table = _measurement_table_from_array_view(self.measurements)
        base_count = int(base_table.idx.size)
        existing_mask = np.zeros(n_dcdc, dtype=bool)
        if base_count > 0:
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            bmt = np.asarray(base_table.meas_type_code, dtype=np.int16)
            bval = np.asarray(base_table.valid, dtype=bool)
            bdp = getattr(base_table, "device_pos", None)
            if bdp is not None and np.asarray(bdp).size == base_count:
                hit = np.flatnonzero(bval & (bdt == DEVICE_TYPE_DCDCConverter) & (bmt == MEAS_TYPE_P_LOSS_BALANCE))
                if hit.size:
                    dp_hit = np.asarray(bdp, dtype=np.int64)[hit]
                    dp_hit = dp_hit[(dp_hit >= 0) & (dp_hit < n_dcdc)]
                    if dp_hit.size:
                        existing_mask[dp_hit] = True
        add_pos = np.flatnonzero(~existing_mask).astype(np.int64)
        if add_pos.size == 0:
            return
        # 权重取直流常规实测权重中位数的 100 倍（范围 [1e4, 1e6]），既确保强物理守恒又避免病态挤压
        loss_w = 1.0e5
        if base_count > 0:
            bw = np.asarray(base_table.weight, dtype=np.float64)
            bv = np.asarray(base_table.valid, dtype=bool)
            bst = measurement_table_status_code(base_table)
            bdt = np.asarray(base_table.device_type_code, dtype=np.int16)
            real_w = bw[bv & (bst == MEAS_STATUS_NORMAL) & (bdt != DEVICE_TYPE_DCPowerBalance) & np.isfinite(bw) & (bw > 0.0)]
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
            device_type_code=np.full(row_count, DEVICE_TYPE_DCDCConverter, dtype=np.int16),
            angle_mask=np.zeros(row_count, dtype=bool),
            status_code=np.full(row_count, MEAS_STATUS_NORMAL, dtype=np.int16),
            rows_by_device_type_code={int(DEVICE_TYPE_DCDCConverter): np.arange(row_count, dtype=np.int64)},
            device_name_id=np.full(row_count, -1, dtype=np.int64),
            meas_type_code=np.full(row_count, MEAS_TYPE_P_LOSS_BALANCE, dtype=np.int16),
            device_pos=add_pos,
        )
        self._append_pseudo_measurement_table(loss_table, record_summary=False)

    def _add_targeted_observability_pseudo_measurements(self) -> int:
        """Patch DC rank deficiencies and optional post-observability redundancy."""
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
        step = max(1, int(self.targeted_pseudo_measurement_step))
        redundancy_target = targeted_redundancy_count(
            getattr(self, "n_state", 0),
            self.targeted_pseudo_measurement_redundancy_ratio,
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
            # 使用底层真实 Python set 副本查重，并在单轮内收集全部待追加定向伪量测一次性拼接
            existing_keys = set(self._active_measurement_key_set_ref())
            added = 0
            refreshed = False
            measurement_count_before = len(self.measurements)
            base_table_before = _measurement_table_from_array_view(self.measurements)
            remaining = batch_limit
            pending_batch = {"dt": [], "dp": [], "mt": [], "val": []}
            # 向量化批量生成纯 DCNode 电压缺秩伪量测（大盲区 6k~13k 节点免数万次 Python 逐行查表）
            weak_list = observability.weak_states
            if (
                len(weak_list) >= 8
                and not getattr(self, "_has_zero_impedance_ties", False)
            ):
                arrays = self._state_meta_arrays_ref()
                meta_kind_arr = np.asarray(arrays["kind"], dtype=object)
                meta_dt_arr = np.asarray(arrays["device_type_code"], dtype=np.int16)
                meta_dp_arr = np.asarray(arrays["device_pos"], dtype=np.int64)
                n_meta = int(meta_kind_arr.size)
                weak_idx_arr = np.fromiter((int(s_i) for s_i, _ in weak_list), dtype=np.int64, count=len(weak_list))
                in_bounds = (weak_idx_arr >= 0) & (weak_idx_arr < n_meta)
                valid_w = weak_idx_arr[in_bounds]
                is_dc_v = (meta_dt_arr[valid_w] == DEVICE_TYPE_DCNode) & (meta_kind_arr[valid_w] == "voltage")
                v_states = valid_w[is_dc_v]
                other_states = valid_w[~is_dc_v]
                if v_states.size > 0 and added < remaining:
                    v_dp = meta_dp_arr[v_states]
                    v_ok = v_dp >= 0
                    if np.any(v_ok):
                        v_dp = v_dp[v_ok]
                        # 排除已被真实电压量测覆盖的节点
                        obs_nodes = self._real_voltage_observation_nodes()
                        if obs_nodes and self._raw_node_idx_alive.size > 0:
                            obs_sorted = np.fromiter(obs_nodes.keys(), dtype=np.int64, count=len(obs_nodes))
                            obs_sorted.sort()
                            in_alive = v_dp < self._raw_node_idx_alive.size
                            keep_uncov = np.ones(v_dp.size, dtype=bool)
                            if np.any(in_alive):
                                ia_idx = np.flatnonzero(in_alive)
                                nids = self._raw_node_idx_alive[v_dp[ia_idx]]
                                pos_o = np.searchsorted(obs_sorted, nids)
                                cov = (pos_o < obs_sorted.size) & (
                                    obs_sorted[np.minimum(pos_o, obs_sorted.size - 1)] == nids
                                )
                                keep_uncov[ia_idx[cov]] = False
                            v_dp = v_dp[keep_uncov]
                        if v_dp.size > 0:
                            v_dt = np.full(v_dp.size, DEVICE_TYPE_DCNode, dtype=np.int16)
                            v_mt = np.full(v_dp.size, MEAS_TYPE_V, dtype=np.int16)
                            v_keys = self._active_measurement_key_array(v_dt, v_dp, v_mt)
                            if existing_keys:
                                ex_sorted = np.fromiter(existing_keys, dtype=np.int64, count=len(existing_keys))
                                ex_sorted.sort()
                                pos_e = np.searchsorted(ex_sorted, v_keys)
                                not_in_ex = (v_keys >= 0) & ~(
                                    (pos_e < ex_sorted.size)
                                    & (ex_sorted[np.minimum(pos_e, ex_sorted.size - 1)] == v_keys)
                                )
                                v_dp = v_dp[not_in_ex]
                                v_keys = v_keys[not_in_ex]
                            if v_keys.size > 1:
                                _, first_i = np.unique(v_keys, return_index=True)
                                if first_i.size < v_keys.size:
                                    first_i.sort()
                                    v_dp = v_dp[first_i]
                                    v_keys = v_keys[first_i]
                            take_n = min(int(v_dp.size), remaining - added)
                            if take_n > 0:
                                v_dp = v_dp[:take_n]
                                v_keys = v_keys[:take_n]
                                node_pos_arr = np.full(take_n, -1, dtype=np.int64)
                                in_plan = v_dp < self._node_plan_node_pos.size
                                if np.any(in_plan):
                                    node_pos_arr[in_plan] = self._node_plan_node_pos[v_dp[in_plan]]
                                vals_arr = np.ones(take_n, dtype=np.float64)
                                in_v = (node_pos_arr >= 0) & (node_pos_arr < self._node_voltage_by_pos.size)
                                if np.any(in_v):
                                    dc_v_prior_t = self._build_dc_voltage_prior_by_pos(
                                        default_values=self._node_voltage_by_pos
                                    )
                                    vals_arr[in_v] = dc_v_prior_t[node_pos_arr[in_v]]
                                pending_batch["dt"].extend([DEVICE_TYPE_DCNode] * take_n)
                                pending_batch["dp"].extend(v_dp.tolist())
                                pending_batch["mt"].extend([MEAS_TYPE_V] * take_n)
                                pending_batch["val"].extend(vals_arr.tolist())
                                existing_keys.update(v_keys.tolist())
                                next_idx += take_n
                                added += take_n
                for state_idx in other_states.tolist():
                    if added >= remaining:
                        break
                    next_idx, added_count = self._append_targeted_observability_pseudo(
                        next_idx,
                        state_idx,
                        existing_keys,
                        remaining - added,
                        pending_batch=pending_batch,
                    )
                    added += added_count
            else:
                for state_idx, _score in weak_list:
                    if added >= remaining:
                        break
                    next_idx, added_count = self._append_targeted_observability_pseudo(
                        next_idx,
                        state_idx,
                        existing_keys,
                        remaining - added,
                        pending_batch=pending_batch,
                    )
                    added += added_count
            if pending_batch["val"]:
                self._append_pseudo_measurement_rows(
                    next_idx - len(pending_batch["val"]),
                    np.asarray([], dtype=object),
                    np.asarray([], dtype=object),
                    np.asarray([], dtype=object),
                    np.asarray([], dtype=object),
                    np.asarray(pending_batch["val"], dtype=np.float64),
                    device_type_codes=np.asarray(pending_batch["dt"], dtype=np.int16),
                    meas_type_codes=np.asarray(pending_batch["mt"], dtype=np.int16),
                    device_positions=np.asarray(pending_batch["dp"], dtype=np.int64),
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
                current_table = _measurement_table_from_array_view(self.measurements)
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
        # O(nnz) 检测不含任何电压量测锚点的纯功率孤立量测岛，每岛补 1 条低权重伪电压量测以消除直流标度病态
        if observability is not None and observability.observable and self.n_voltage > 1 and total_added < max_count:
            plan_tables = self._active_measurement_plan_tables_ref()
            active_tbl = self._common_measurement_plan_table(plan_tables).table
            obs_cache = self._observability_matrix_cache_for(observability, plan_tables, self.initial_state())
            H_obs = (
                obs_cache["H"]
                if (obs_cache is not None and obs_cache.get("H") is not None)
                else self.jacobian_sparse(self.initial_state(), plan_tables)
            )
            mt_dc_obs = np.asarray(active_tbl.meas_type_code, dtype=np.int16)
            v_rows = np.flatnonzero(np.isin(mt_dc_obs, tuple(VOLTAGE_PSEUDO_MEAS_TYPE_CODES)))
            anchored_parts_dc: List[np.ndarray] = []
            if v_rows.size > 0:
                H_v_dc = H_obs.tocsr()[v_rows, : self.n_voltage]
                if H_v_dc.nnz > 0:
                    anchored_parts_dc.append(np.unique(H_v_dc.indices).astype(np.int64))
            # 含定电压参考母线的直流活动岛天然具备电压绝对锚定（参考母线电压状态列为 -1，按岛号标记同岛状态列）
            dc_v_ref_nodes = np.asarray(getattr(self, "_voltage_ref_nodes", ()), dtype=np.int64)
            dc_node_isl = np.asarray(getattr(self, "_dc_node_island_pos", ()), dtype=np.int64)
            dc_v_st_pos = np.asarray(getattr(self, "voltage_state_pos", ()), dtype=np.int64)
            if dc_v_ref_nodes.size > 0 and dc_node_isl.size > 0 and dc_v_st_pos.size == int(self.n_voltage):
                ref_v_ok = dc_v_ref_nodes[(dc_v_ref_nodes >= 0) & (dc_v_ref_nodes < dc_node_isl.size)]
                ref_isls_dc = {int(x) for x in dc_node_isl[ref_v_ok].tolist() if int(x) >= 0}
                if ref_isls_dc:
                    st_isl_dc = dc_node_isl[dc_v_st_pos.astype(np.intp, copy=False)]
                    in_ref_dc = np.isin(st_isl_dc, list(ref_isls_dc))
                    if np.any(in_ref_dc):
                        anchored_parts_dc.append(np.flatnonzero(in_ref_dc).astype(np.int64))
            anchored_v = (
                np.unique(np.concatenate(anchored_parts_dc))
                if anchored_parts_dc
                else np.empty(0, dtype=np.int64)
            )
            unanchored_cols = unanchored_voltage_island_state_indices(
                H_obs,
                range(self.n_voltage),
                anchored_v,
            )
            if unanchored_cols:
                budget = max_count - total_added
                next_idx = self._next_measurement_idx()
                existing_keys = set(self._active_measurement_key_set_ref())
                measurement_count_before = len(self.measurements)
                base_table_before = _measurement_table_from_array_view(self.measurements)
                pending_anchor = {"dt": [], "dp": [], "mt": [], "val": []}
                added_anchor = 0
                for state_idx in unanchored_cols:
                    if added_anchor >= budget:
                        break
                    next_idx, cnt = self._append_targeted_observability_pseudo(
                        next_idx,
                        state_idx,
                        existing_keys,
                        budget - added_anchor,
                        pending_batch=pending_anchor,
                    )
                    added_anchor += cnt
                if pending_anchor["val"]:
                    self._append_pseudo_measurement_rows(
                        next_idx - len(pending_anchor["val"]),
                        np.asarray([], dtype=object),
                        np.asarray([], dtype=object),
                        np.asarray([], dtype=object),
                        np.asarray([], dtype=object),
                        np.asarray(pending_anchor["val"], dtype=np.float64),
                        device_type_codes=np.asarray(pending_anchor["dt"], dtype=np.int16),
                        meas_type_codes=np.asarray(pending_anchor["mt"], dtype=np.int16),
                        device_positions=np.asarray(pending_anchor["dp"], dtype=np.int64),
                    )
                    total_added += added_anchor
                    current_table = _measurement_table_from_array_view(self.measurements)
                    current_count = int(current_table.idx.size)
                    refreshed = False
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
                    observability = self.observability_analysis()
        if observability is not None:
            self._initial_observability_cache = observability
        return total_added

    def _observability_pseudo_candidate_measurements(
        self,
        allowed_device_type_codes: Optional[Sequence[int]] = None,
        allowed_meas_types_by_device: Optional[Dict[int, Sequence[int]]] = None,
    ) -> MeasurementTableView:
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
        # 延迟物化 Python set：向量化主路径走排序键数组二分查重，仅在其余小表分支按需物化 set
        existing_keys = None
        covered_v_mask = self._real_voltage_observed_solver_pos_mask()
        covered_v_size = int(covered_v_mask.size)
        candidate_keys = set()
        store_strings = False
        need_node = allowed_set is None or DEVICE_TYPE_DCNode in allowed_set
        need_load = allowed_set is None or DEVICE_TYPE_DCLoad in allowed_set
        need_gen = allowed_set is None or DEVICE_TYPE_DCGenerator in allowed_set
        need_branch = allowed_set is None or DEVICE_TYPE_DCBranch in allowed_set
        need_dcdc = allowed_set is None or DEVICE_TYPE_DCDCConverter in allowed_set
        capacity = (
            (int(self._raw_node_names_alive.size) if need_node else 0)
            + (2 * int(self._load_names.size) if need_load else 0)
            + (2 * int(self._generator_names.size) if need_gen else 0)
            + (2 * int(self._branch_names.size) if need_branch else 0)
            + (2 * int(self._dcdc_names.size) if need_dcdc else 0)
        )
        names = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        device_types = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        device_names = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        meas_types = np.empty(capacity, dtype=object) if store_strings else np.asarray([], dtype=object)
        device_type_codes = np.empty(capacity, dtype=np.int16)
        device_positions = np.empty(capacity, dtype=np.int64)
        meas_type_codes = np.empty(capacity, dtype=np.int16)
        values = np.empty(capacity, dtype=np.float64)
        count = 0

        def add_batch_numeric(
            device_type_code: int,
            device_pos_arr: np.ndarray,
            meas_type_code: int,
            val_arr: np.ndarray,
            solver_pos_arr: Optional[np.ndarray] = None,
        ) -> None:
            """向量化过滤并批量写入单类 DC 设备伪量测候选。"""
            nonlocal count
            dt_int = int(device_type_code)
            mt_int = int(meas_type_code)
            if dt_int <= 0 or mt_int <= 0:
                return
            if allowed_meas_map is not None:
                allowed_mts = allowed_meas_map.get(dt_int)
                if allowed_mts is None or mt_int not in allowed_mts:
                    return
            pos_arr = np.asarray(device_pos_arr, dtype=np.int64).reshape(-1)
            if pos_arr.size == 0:
                return
            vals = np.asarray(val_arr, dtype=np.float64).reshape(-1)
            sp_arr = None if solver_pos_arr is None else np.asarray(solver_pos_arr, dtype=np.int64).reshape(-1)
            keep = pos_arr >= 0
            if not np.any(keep):
                return
            if not np.all(keep):
                pos_arr = pos_arr[keep]
                vals = vals[keep]
                if sp_arr is not None:
                    sp_arr = sp_arr[keep]
            keys = self._active_measurement_key_array_for_type(dt_int, pos_arr, mt_int)
            keep2 = ~self._active_measurement_key_membership(keys)
            if _is_voltage_measurement_type_code(mt_int) and covered_v_size > 0 and sp_arr is not None:
                sp_ok = (sp_arr >= 0) & (sp_arr < covered_v_size)
                if np.any(sp_ok):
                    ok_idx = np.flatnonzero(sp_ok)
                    keep2[ok_idx[covered_v_mask[sp_arr[ok_idx]]]] = False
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
            n_add = int(pos_arr.size)
            end = count + n_add
            device_type_codes[count:end] = dt_int
            device_positions[count:end] = pos_arr
            meas_type_codes[count:end] = mt_int
            values[count:end] = vals
            count = end

        def add(
            device_type_code: int,
            device_pos: int,
            meas_type_code: int,
            value: float,
        ) -> None:
            nonlocal count, existing_keys
            device_type_code = int(device_type_code)
            device_pos = int(device_pos)
            meas_type_code = int(meas_type_code)
            if device_type_code <= 0 or device_pos < 0 or meas_type_code <= 0:
                return
            if allowed_meas_map is not None:
                allowed_mts = allowed_meas_map.get(device_type_code)
                if allowed_mts is None or meas_type_code not in allowed_mts:
                    return
            if existing_keys is None:
                existing_keys = self._active_measurement_key_set_ref()
            key = self._active_measurement_key(device_type_code, device_pos, meas_type_code)
            if key in existing_keys or key in candidate_keys:
                return
            if _is_voltage_measurement_type_code(meas_type_code):
                node_idx = self._voltage_measurement_node_idx_from_pos(device_type_code, device_pos, meas_type_code)
                if node_idx is not None:
                    pos = self._node_pos_from_idx(int(node_idx))
                    if 0 <= pos < covered_v_size and covered_v_mask[pos]:
                        return
            row = count
            if store_strings:
                names[row] = ""
                device_types[row] = ""
                device_names[row] = ""
                meas_types[row] = ""
            device_type_codes[row] = device_type_code
            device_positions[row] = device_pos
            meas_type_codes[row] = meas_type_code
            values[row] = float(value)
            count = row + 1
            candidate_keys.add(key)

        nv_size = int(self._node_voltage_by_pos.size)
        if need_node:
            n_nodes_alive = int(self._raw_node_names_alive.size)
            if n_nodes_alive > 0:
                node_pos_arr = np.asarray(self._raw_node_solver_pos_alive[:n_nodes_alive], dtype=np.int64)
                volt_arr = np.ones(n_nodes_alive, dtype=np.float64)
                v_ok = (node_pos_arr >= 0) & (node_pos_arr < nv_size)
                if np.any(v_ok):
                    volt_arr[v_ok] = self._node_voltage_by_pos[node_pos_arr[v_ok]]
                add_batch_numeric(
                    DEVICE_TYPE_DCNode,
                    np.arange(n_nodes_alive, dtype=np.int64),
                    MEAS_TYPE_V,
                    volt_arr,
                    solver_pos_arr=node_pos_arr,
                )

        if need_load:
            n_loads = int(self._load_names.size)
            if n_loads > 0:
                load_rows = self._load_rows[:n_loads].astype(np.intp, copy=False)
                node_pos_arr = np.asarray(self._load_pos[:n_loads], dtype=np.int64)
                volt_arr = np.ones(n_loads, dtype=np.float64)
                v_ok = (node_pos_arr >= 0) & (node_pos_arr < nv_size)
                if np.any(v_ok):
                    volt_arr[v_ok] = self._node_voltage_by_pos[node_pos_arr[v_ok]]
                lt = self._load_table[load_rows]
                p_vals = lt[:, DC_LOAD_COLS["p"]].copy()
                z_mask = p_vals == 0.0
                if np.any(z_mask):
                    vz = volt_arr[z_mask]
                    p_vals[z_mask] = lt[z_mask, DC_LOAD_COLS["pbase"]] * (
                        lt[z_mask, DC_LOAD_COLS["pv0"]]
                        + lt[z_mask, DC_LOAD_COLS["pv1"]] * vz
                        + lt[z_mask, DC_LOAD_COLS["pv2"]] * vz * vz
                    )
                dev_pos = np.arange(n_loads, dtype=np.int64)
                add_batch_numeric(DEVICE_TYPE_DCLoad, dev_pos, MEAS_TYPE_P_LOAD, p_vals)
                add_batch_numeric(DEVICE_TYPE_DCLoad, dev_pos, MEAS_TYPE_V_LOAD, volt_arr, solver_pos_arr=node_pos_arr)

        if need_gen:
            n_gens = int(self._generator_names.size)
            if n_gens > 0:
                gen_rows = self._generator_rows[:n_gens].astype(np.intp, copy=False)
                node_pos_arr = np.asarray(self._generator_pos[:n_gens], dtype=np.int64)
                volt_arr = np.ones(n_gens, dtype=np.float64)
                v_ok = (node_pos_arr >= 0) & (node_pos_arr < nv_size)
                if np.any(v_ok):
                    volt_arr[v_ok] = self._node_voltage_by_pos[node_pos_arr[v_ok]]
                gt = self._gen_table[gen_rows]
                p_vals = gt[:, DC_GEN_COLS["p"]].copy()
                z_mask = p_vals == 0.0
                if np.any(z_mask):
                    ctrl_z = gt[z_mask, DC_GEN_COLS["control_type"]].astype(np.int64, copy=False)
                    p_vals[z_mask] = np.where(
                        ctrl_z == DC_CTRL_I,
                        gt[z_mask, DC_GEN_COLS["i_set"]] * volt_arr[z_mask],
                        gt[z_mask, DC_GEN_COLS["p_set"]],
                    )
                dev_pos = np.arange(n_gens, dtype=np.int64)
                add_batch_numeric(DEVICE_TYPE_DCGenerator, dev_pos, MEAS_TYPE_P_GEN, p_vals)
                add_batch_numeric(DEVICE_TYPE_DCGenerator, dev_pos, MEAS_TYPE_V_GEN, volt_arr, solver_pos_arr=node_pos_arr)

        if need_branch:
            branch_table = np.asarray(self._dc_ppc.get("branch", np.zeros((0, len(DC_BRANCH_COLS)))), dtype=np.float64)
            branch_rows = self._branch_rows.astype(np.intp, copy=False)
            for device_pos in range(int(self._branch_names.size)):
                row = int(branch_rows[device_pos])
                if 0 <= row < branch_table.shape[0]:
                    add(DEVICE_TYPE_DCBranch, device_pos, MEAS_TYPE_P_FROM, float(branch_table[row, DC_BRANCH_COLS["i_p"]]))
                    add(DEVICE_TYPE_DCBranch, device_pos, MEAS_TYPE_P_TO, float(branch_table[row, DC_BRANCH_COLS["j_p"]]))

        if need_dcdc:
            dcdc_table = np.asarray(self._dc_ppc.get("dcdc", np.zeros((0, len(DC_DCDC_COLS)))), dtype=np.float64)
            dcdc_rows = self._dcdc_rows.astype(np.intp, copy=False)
            for device_pos in range(int(self._dcdc_names.size)):
                row = int(dcdc_rows[device_pos])
                if 0 <= row < dcdc_table.shape[0]:
                    add(DEVICE_TYPE_DCDCConverter, device_pos, MEAS_TYPE_P_FROM, float(dcdc_table[row, DC_DCDC_COLS["i_p"]]))
                    add(DEVICE_TYPE_DCDCConverter, device_pos, MEAS_TYPE_P_TO, float(dcdc_table[row, DC_DCDC_COLS["j_p"]]))

        _cand_topo_w = self._scaled_pseudo_pq_weight()
        candidate_table = self._pseudo_measurement_table(
            names[:count] if store_strings else np.asarray([], dtype=object),
            device_types[:count] if store_strings else np.asarray([], dtype=object),
            device_names[:count] if store_strings else np.asarray([], dtype=object),
            meas_types[:count] if store_strings else np.asarray([], dtype=object),
            values[:count],
            _cand_topo_w,
            device_type_codes=device_type_codes[:count],
            meas_type_codes=meas_type_codes[:count],
            device_positions=device_positions[:count],
        )
        return MeasurementTableView(candidate_table, normalized=True)

    def _rank_restoring_candidate_indices(self, candidates: object, max_add: int) -> np.ndarray:
        """Select candidate rows that participate in a higher structural-rank matching."""
        if max_add <= 0 or not candidates:
            return np.asarray([], dtype=np.int64)
        base_measurements = self.active_measurements
        x = self.initial_state()
        base_h = self.jacobian_sparse(x, base_measurements)
        base_rank = sparse_structural_rank(base_h)
        if base_rank is None or base_rank >= self.n_state:
            return np.asarray([], dtype=np.int64)

        base_table = _measurement_table_from_array_view(base_measurements)
        candidate_table = _measurement_table_from_array_view(candidates)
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
        if selected.size == 0:
            return np.asarray([], dtype=np.int64)
        selected = np.unique(selected)
        return selected[:max_add].astype(np.int64, copy=False)

    def _append_targeted_observability_pseudo(
        self,
        next_idx: int,
        state_idx: int,
        existing_keys: set,
        max_add_or_unused,
        max_add: Optional[int] = None,
        pending_batch: Optional[Dict[str, list]] = None,
    ) -> Tuple[int, int]:
        """Translate a weak compact DC state into the smallest useful pseudo measurement."""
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
            if (
                _is_voltage_measurement_type_code(target_meas_type_code)
                and self._voltage_pseudo_is_covered_by_pos(
                    target_device_type_code,
                    target_device_pos,
                    target_meas_type_code,
                )
            ):
                return next_idx, 0
            if key in existing_keys:
                return next_idx, 0
            if pending_batch is not None:
                pending_batch["dt"].append(target_device_type_code)
                pending_batch["dp"].append(target_device_pos)
                pending_batch["mt"].append(target_meas_type_code)
                pending_batch["val"].append(float(value))
                new_idx = next_idx + 1
            else:
                store_strings = False
                pseudo_name = f"pseudo_obs_{meas_type.lower()}_{device_name}" if store_strings else ""
                new_idx = self._append_pseudo_measurement_rows(
                    next_idx,
                    np.asarray([pseudo_name], dtype=object) if store_strings else np.asarray([], dtype=object),
                    np.asarray([device_type], dtype=object) if store_strings else np.asarray([], dtype=object),
                    np.asarray([device_name], dtype=object) if store_strings else np.asarray([], dtype=object),
                    np.asarray([meas_type], dtype=object) if store_strings else np.asarray([], dtype=object),
                    np.asarray([float(value)], dtype=np.float64),
                    device_type_codes=np.asarray([target_device_type_code], dtype=np.int16),
                    meas_type_codes=np.asarray([target_meas_type_code], dtype=np.int16),
                    device_positions=np.asarray([target_device_pos], dtype=np.int64),
                )
            existing_keys.add(key)
            added_total += 1
            return new_idx, 1

        if meta_kind == "voltage" and device_type_code == DEVICE_TYPE_DCNode:
            node_pos = int(self._node_plan_node_pos[device_pos]) if 0 <= device_pos < self._node_plan_node_pos.size else -1
            base_v = float(self._node_voltage_by_pos[node_pos] if 0 <= node_pos < self._node_voltage_by_pos.size else 1.0)
            value = base_v
            if 0 <= node_pos < int(getattr(self, "n_nodes", 0)) and (
                bool(getattr(self, "flat_start", False)) or abs(base_v - 1.0) <= 1.0e-6
            ):
                prior = self._dc_voltage_prior_cache
                if prior is None or int(prior.size) != int(getattr(self, "n_nodes", 0)):
                    prior = self._build_dc_voltage_prior_by_pos(default_values=self._node_voltage_by_pos)
                    self._dc_voltage_prior_cache = prior
                if 0 <= node_pos < prior.size:
                    value = float(prior[node_pos])
            return add(DEVICE_TYPE_DCNode, "DCNode", name, device_pos, MEAS_TYPE_V, "V", value)
        if meta_kind == "zero_current" and device_type_code == DEVICE_TYPE_DCZeroBranch:
            value = 0.0
            if self._zero_branch_rows.size and "current" in DC_ZERO_BRANCH_COLS:
                value = float(self._dc_ppc["zero_branch"][int(self._zero_branch_rows[device_pos]), DC_ZERO_BRANCH_COLS["current"]])
            return add(DEVICE_TYPE_DCZeroBranch, "DCZeroBranch", name, device_pos, MEAS_TYPE_I_FROM, "I_FROM", value)
        if meta_kind == "break_current" and device_type_code == DEVICE_TYPE_DCBreak:
            value = 0.0
            if self._break_rows.size and "current" in DC_BREAK_COLS:
                value = float(self._dc_ppc["break"][int(self._break_rows[device_pos]), DC_BREAK_COLS["current"]])
            return add(DEVICE_TYPE_DCBreak, "DCBreak", name, device_pos, MEAS_TYPE_I_FROM, "I_FROM", value)
        if meta_kind == "branch_zero_current" and device_type_code == DEVICE_TYPE_DCBranch:
            value = 0.0
            if self._branch_rows.size and "current" in DC_BRANCH_COLS:
                value = float(self._dc_ppc["branch"][int(self._branch_rows[device_pos]), DC_BRANCH_COLS["current"]])
            return add(DEVICE_TYPE_DCBranch, "DCBranch", name, device_pos, MEAS_TYPE_I_FROM, "I_FROM", value)
        if meta_kind == "dcdc_p_from" and device_type_code == DEVICE_TYPE_DCDCConverter:
            value = float(self._dc_ppc["dcdc"][int(self._dcdc_rows[device_pos]), DC_DCDC_COLS["i_p"]])
            return add(DEVICE_TYPE_DCDCConverter, "DCDCConverter", name, device_pos, MEAS_TYPE_P_FROM, "P_FROM", value)
        if meta_kind == "dcdc_p_to" and device_type_code == DEVICE_TYPE_DCDCConverter:
            value = float(self._dc_ppc["dcdc"][int(self._dcdc_rows[device_pos]), DC_DCDC_COLS["j_p"]])
            return add(DEVICE_TYPE_DCDCConverter, "DCDCConverter", name, device_pos, MEAS_TYPE_P_TO, "P_TO", value)
        if meta_kind == "v_generator_p" and device_type_code == DEVICE_TYPE_DCGenerator:
            value = float(self._gen_table[int(self._generator_rows[device_pos]), DC_GEN_COLS["p_set"]])
            return add(DEVICE_TYPE_DCGenerator, "DCGenerator", name, device_pos, MEAS_TYPE_P_GEN, "P_GEN", value)
        return next_idx, 0

    def initial_state(self, flat: Optional[bool] = None) -> np.ndarray:
        flat = self.flat_start if flat is None else bool(flat)
        seed = self._initial_state_flat if flat else self._initial_state_nonflat
        return seed.copy()

    def state_layout(self) -> Dict[str, object]:
        """Expose the canonical DC state layout for reuse by hybrid orchestration."""
        return {
            "state_labels": self.state_labels,
            "state_meta": self.state_meta,
            "voltage_col": self.voltage_col,
            "n_state": self.n_state,
            "references": self.references,
            "voltage_state_pos": self.voltage_state_pos,
            "zero_tie_component_by_pos": self.zero_tie_component_by_pos,
            "zero_tie_component_offsets": self.zero_tie_component_offsets,
            "zero_tie_component_indices": self.zero_tie_component_indices,
            "zero_tie_components": self.zero_tie_components,
        }

    def _build_initial_state_seed_arrays(self) -> None:
        flat = np.zeros(self.n_state, dtype=np.float64)
        flat[: self.n_voltage] = 1.0
        if self.n_v_generator:
            rows = self._v_generator_rows.astype(np.intp, copy=False)
            flat[self.v_generator_start :] = self._gen_table[rows, DC_GEN_COLS["p_set"]]

        nonflat = np.zeros(self.n_state, dtype=np.float64)
        if self.n_voltage:
            nonflat[: self.n_voltage] = self._node_voltage_by_pos[self.voltage_state_pos.astype(np.intp, copy=False)]
        if self.n_switch:
            zero_current = np.zeros(self.n_switch, dtype=np.float64)
            if self._zero_branch_rows.size and "current" in DC_ZERO_BRANCH_COLS:
                zero_current[: self._zero_branch_rows.size] = self._dc_ppc["zero_branch"][
                    self._zero_branch_rows.astype(np.intp, copy=False),
                    DC_ZERO_BRANCH_COLS["current"],
                ]
            if self._break_rows.size and "current" in DC_BREAK_COLS:
                offset = self._zero_branch_rows.size
                zero_current[offset : offset + self._break_rows.size] = self._dc_ppc["break"][
                    self._break_rows.astype(np.intp, copy=False),
                    DC_BREAK_COLS["current"],
                ]
            small_r_pos = np.asarray(getattr(self, "_small_r_branch_local_pos", ()), dtype=np.intp)
            if small_r_pos.size and "current" in DC_BRANCH_COLS:
                offset = self._zero_branch_rows.size + self._break_rows.size
                zero_current[offset : offset + small_r_pos.size] = self._dc_ppc["branch"][
                    self._branch_rows[small_r_pos].astype(np.intp, copy=False),
                    DC_BRANCH_COLS["current"],
                ]
            nonflat[self.switch_start : self.dcdc_start] = zero_current
        if self.n_dcdc_power:
            rows = self._dcdc_rows.astype(np.intp, copy=False)
            nonflat[self.dcdc_start : self.v_generator_start : 2] = self._dc_ppc["dcdc"][rows, DC_DCDC_COLS["i_p"]]
            nonflat[self.dcdc_start + 1 : self.v_generator_start : 2] = self._dc_ppc["dcdc"][rows, DC_DCDC_COLS["j_p"]]
        if self.n_v_generator:
            rows = self._v_generator_rows.astype(np.intp, copy=False)
            nonflat[self.v_generator_start :] = self._gen_table[rows, DC_GEN_COLS["p"]]
        self._initial_state_flat = flat
        self._initial_state_nonflat = nonflat

    def _unpack_state(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split WLS state into node voltages, switch currents, converter powers and V-gen powers."""
        state_voltage = np.asarray(x[: self.n_voltage], dtype=np.float64).copy()
        state_voltage[state_voltage < self.voltage_floor] = self.voltage_floor
        voltage = np.ones(int(self.n_nodes), dtype=np.float64)
        if self._voltage_expand_pos.size:
            voltage[self._voltage_expand_pos] = state_voltage[self._voltage_expand_col]
        if self._ref_voltage_pos.size:
            voltage[self._ref_voltage_pos] = self._ref_voltage_value
        switch_current = np.asarray(x[self.switch_start : self.dcdc_start], dtype=np.float64)
        dcdc_power = np.asarray(x[self.dcdc_start : self.v_generator_start], dtype=np.float64)
        v_generator_power = np.asarray(x[self.v_generator_start : self.n_state], dtype=np.float64)
        return voltage, switch_current, dcdc_power, v_generator_power

    @staticmethod
    def _plan_rows_for_device_code(
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
        device_type_code: int,
    ) -> np.ndarray:
        rows = plan_table.row[
            (np.asarray(plan_table.device_type_code, dtype=np.int16) == int(device_type_code))
            & np.asarray(handled, dtype=bool)
        ]
        return np.asarray(rows, dtype=np.int64)

    def _build_node_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        rows = self._plan_rows_for_device_code(plan_table, handled, DEVICE_TYPE_DCNode)
        device_pos = np.asarray(plan_table.device_pos, dtype=np.int64)[rows]
        return {
            "node_rows": self._int_array(rows),
            "node_pos": self._int_array(self._node_plan_node_pos[device_pos]),
            "node_col": self._int_array(self._node_plan_col[device_pos]),
        }

    def _build_branch_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        rows = self._plan_rows_for_device_code(plan_table, handled, DEVICE_TYPE_DCBranch)
        device_pos = np.asarray(plan_table.device_pos, dtype=np.int64)[rows]
        if rows.size:
            sw_pos = getattr(self, "_branch_plan_current_pos", None)
            if sw_pos is not None and sw_pos.size:
                keep_reg = sw_pos[device_pos] < 0
                if not np.all(keep_reg):
                    rows = rows[keep_reg]
                    device_pos = device_pos[keep_reg]
        return {
            "branch_rows": self._int_array(rows),
            "branch_kind": self._int_array(np.asarray(plan_table.meas_kind, dtype=np.int16)[rows]),
            "branch_i": self._int_array(self._branch_plan_i[device_pos]),
            "branch_j": self._int_array(self._branch_plan_j[device_pos]),
            "branch_i_col": self._int_array(self._branch_plan_i_col[device_pos]),
            "branch_j_col": self._int_array(self._branch_plan_j_col[device_pos]),
            "branch_inv_r": np.asarray(self._branch_plan_inv_r[device_pos], dtype=np.float64),
        }

    def _build_load_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        rows = self._plan_rows_for_device_code(plan_table, handled, DEVICE_TYPE_DCLoad)
        device_pos = np.asarray(plan_table.device_pos, dtype=np.int64)[rows]
        return {
            "load_rows": self._int_array(rows),
            "load_kind": self._int_array(np.asarray(plan_table.meas_kind, dtype=np.int16)[rows]),
            "load_pos": self._int_array(self._load_plan_pos[device_pos]),
            "load_col": self._int_array(self._load_plan_col[device_pos]),
            "load_pv0": np.asarray(self._load_plan_pv0[device_pos], dtype=np.float64),
            "load_pv1": np.asarray(self._load_plan_pv1[device_pos], dtype=np.float64),
            "load_pv2": np.asarray(self._load_plan_pv2[device_pos], dtype=np.float64),
        }

    def _build_generator_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        rows = self._plan_rows_for_device_code(plan_table, handled, DEVICE_TYPE_DCGenerator)
        device_pos = np.asarray(plan_table.device_pos, dtype=np.int64)[rows]
        return {
            "gen_rows": self._int_array(rows),
            "gen_kind": self._int_array(np.asarray(plan_table.meas_kind, dtype=np.int16)[rows]),
            "gen_ctrl": self._int_array(self._generator_plan_ctrl[device_pos]),
            "gen_pos": self._int_array(self._generator_plan_pos[device_pos]),
            "gen_col": self._int_array(self._generator_plan_col[device_pos]),
            "gen_p_col": self._int_array(self._generator_plan_p_col[device_pos]),
            "gen_vgen_pos": self._int_array(self._generator_plan_vgen_pos[device_pos]),
            "gen_p_set": np.asarray(self._generator_plan_p_set[device_pos], dtype=np.float64),
            "gen_i_set": np.asarray(self._generator_plan_i_set[device_pos], dtype=np.float64),
        }

    def _build_switch_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        row = np.asarray(plan_table.row, dtype=np.int64)
        device_type_code = np.asarray(plan_table.device_type_code, dtype=np.int16)
        meas_kind = np.asarray(plan_table.meas_kind, dtype=np.int16)
        device_pos = np.asarray(plan_table.device_pos, dtype=np.int64)

        def switch_plan_for_code(
            code: int,
            plan_i: np.ndarray,
            plan_j: np.ndarray,
            plan_i_col: np.ndarray,
            plan_j_col: np.ndarray,
            plan_current_col: np.ndarray,
            plan_current_pos: np.ndarray,
        ) -> Tuple[np.ndarray, ...]:
            rows = row[(device_type_code == int(code)) & handled]
            positions = device_pos[rows]
            kind = meas_kind[rows]
            current_pos = plan_current_pos[positions]
            keep = (current_pos >= 0) | (kind == MEAS_TYPE_V_FROM) | (kind == MEAS_TYPE_V_TO)
            if keep.size and not np.all(keep):
                handled[rows[~keep]] = False
            rows = rows[keep]
            positions = positions[keep]
            return (
                rows,
                kind[keep],
                plan_i[positions],
                plan_j[positions],
                plan_i_col[positions],
                plan_j_col[positions],
                plan_current_col[positions],
                current_pos[keep],
            )

        zero_switch = switch_plan_for_code(
            DEVICE_TYPE_DCZeroBranch,
            self._zero_branch_plan_i,
            self._zero_branch_plan_j,
            self._zero_branch_plan_i_col,
            self._zero_branch_plan_j_col,
            self._zero_branch_plan_current_col,
            self._zero_branch_plan_current_pos,
        )
        break_switch = switch_plan_for_code(
            DEVICE_TYPE_DCBreak,
            self._break_plan_i,
            self._break_plan_j,
            self._break_plan_i_col,
            self._break_plan_j_col,
            self._break_plan_current_col,
            self._break_plan_current_pos,
        )
        # 将小电阻直流支路的量测透明路由至开关电流计划（不修改 handled 避免干扰普通支路）
        br_rows = row[(device_type_code == int(DEVICE_TYPE_DCBranch)) & handled]
        if br_rows.size and getattr(self, "_branch_plan_current_pos", np.empty(0)).size:
            br_pos = device_pos[br_rows]
            br_cur = self._branch_plan_current_pos[br_pos]
            br_keep = br_cur >= 0
            br_rows = br_rows[br_keep]
            br_pos = br_pos[br_keep]
            br_cur = br_cur[br_keep]
            branch_switch = (
                br_rows,
                meas_kind[br_rows],
                self._branch_plan_i[br_pos],
                self._branch_plan_j[br_pos],
                self._branch_plan_i_col[br_pos],
                self._branch_plan_j_col[br_pos],
                self._branch_plan_current_col[br_pos],
                br_cur,
            )
        else:
            empty_sw = np.empty(0, dtype=np.int64)
            branch_switch = (empty_sw,) * 8
        switch_rows = np.concatenate((zero_switch[0], break_switch[0], branch_switch[0])).astype(np.int64, copy=False)
        switch_kind = np.concatenate((zero_switch[1], break_switch[1], branch_switch[1])).astype(np.int64, copy=False)
        switch_i = np.concatenate((zero_switch[2], break_switch[2], branch_switch[2])).astype(np.int64, copy=False)
        switch_j = np.concatenate((zero_switch[3], break_switch[3], branch_switch[3])).astype(np.int64, copy=False)
        switch_i_col = np.concatenate((zero_switch[4], break_switch[4], branch_switch[4])).astype(np.int64, copy=False)
        switch_j_col = np.concatenate((zero_switch[5], break_switch[5], branch_switch[5])).astype(np.int64, copy=False)
        switch_col = np.concatenate((zero_switch[6], break_switch[6], branch_switch[6])).astype(np.int64, copy=False)
        switch_pos = np.concatenate((zero_switch[7], break_switch[7], branch_switch[7])).astype(np.int64, copy=False)
        if switch_rows.size:
            order = np.argsort(switch_rows)
            switch_rows = switch_rows[order]
            switch_kind = switch_kind[order]
            switch_i = switch_i[order]
            switch_j = switch_j[order]
            switch_i_col = switch_i_col[order]
            switch_j_col = switch_j_col[order]
            switch_col = switch_col[order]
            switch_pos = switch_pos[order]
        return {
            "switch_rows": self._int_array(switch_rows),
            "switch_kind": self._int_array(switch_kind),
            "switch_i": self._int_array(switch_i),
            "switch_j": self._int_array(switch_j),
            "switch_i_col": self._int_array(switch_i_col),
            "switch_j_col": self._int_array(switch_j_col),
            "switch_col": self._int_array(switch_col),
            "switch_pos": self._int_array(switch_pos),
        }

    def _build_dcdc_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        rows = self._plan_rows_for_device_code(plan_table, handled, DEVICE_TYPE_DCDCConverter)
        device_pos = np.asarray(plan_table.device_pos, dtype=np.int64)[rows]
        return {
            "dcdc_rows": self._int_array(rows),
            "dcdc_kind": self._int_array(np.asarray(plan_table.meas_kind, dtype=np.int16)[rows]),
            "dcdc_i": self._int_array(self._dcdc_plan_i[device_pos]),
            "dcdc_j": self._int_array(self._dcdc_plan_j[device_pos]),
            "dcdc_i_col": self._int_array(self._dcdc_plan_i_col[device_pos]),
            "dcdc_j_col": self._int_array(self._dcdc_plan_j_col[device_pos]),
            "dcdc_p_col": self._int_array(self._dcdc_plan_p_col[device_pos]),
            "dcdc_q_col": self._int_array(self._dcdc_plan_q_col[device_pos]),
            "dcdc_pos": self._int_array(self._dcdc_plan_pos[device_pos]),
        }

    def _build_balance_vector_plan_from_table(
        self,
        plan_table: MeasurementPlanTable,
        handled: np.ndarray,
    ) -> Dict[str, object]:
        rows = self._plan_rows_for_device_code(plan_table, handled, DEVICE_TYPE_DCPowerBalance)
        if rows.size == 0:
            empty_i = self._int_array(())
            return {
                "balance_rows": empty_i,
                "balance_pos": empty_i,
                "balance_g_sub": None,
                "balance_sw_sub": None,
                "balance_jac_rows": empty_i,
                "balance_jac_cols": empty_i,
                "balance_jac_data": np.empty(0, dtype=np.float64),
            }
        pos = np.asarray(plan_table.device_pos, dtype=np.int64)[rows]
        g_sub = self._dc_kcl_g_csr[pos].tocsr()
        sw_sub = self._dc_kcl_sw_csr[pos].tocsr() if int(self.n_switch) > 0 else None
        jac_sub = self._dc_kcl_jac_csr[pos].tocoo()
        return {
            "balance_rows": self._int_array(rows),
            "balance_pos": self._int_array(pos),
            "balance_g_sub": g_sub,
            "balance_sw_sub": sw_sub,
            "balance_jac_rows": self._int_array(rows[jac_sub.row]),
            "balance_jac_cols": self._int_array(jac_sub.col),
            "balance_jac_data": np.asarray(jac_sub.data, dtype=np.float64),
        }

    def _measurement_plan(self, measurements_or_plan_tables) -> Dict[str, np.ndarray]:
        if isinstance(measurements_or_plan_tables, dict) or isinstance(measurements_or_plan_tables, MeasurementPlanTable):
            plan_table = self._common_measurement_plan_table(measurements_or_plan_tables)
            cache_ref = plan_table
        else:
            plan_table = None
            cache_ref = measurements_or_plan_tables
        key = id(cache_ref)
        cached = self._measurement_plan_cache.get(key)
        if cached is not None and cached[0] is cache_ref:
            return cached[1]

        if plan_table is None:
            indexed_table = self._measurement_table_for_indexed_plan(measurements_or_plan_tables)
            plan_table = self._active_measurement_plan_tables(indexed_table)["simple"]
        handled = np.asarray(plan_table.handled, dtype=bool).copy()
        plan = {"handled_mask": handled}
        plan.update(self._build_node_vector_plan_from_table(plan_table, handled))
        plan.update(self._build_branch_vector_plan_from_table(plan_table, handled))
        plan.update(self._build_load_vector_plan_from_table(plan_table, handled))
        plan.update(self._build_generator_vector_plan_from_table(plan_table, handled))
        plan.update(self._build_switch_vector_plan_from_table(plan_table, handled))
        plan.update(self._build_dcdc_vector_plan_from_table(plan_table, handled))
        plan.update(self._build_balance_vector_plan_from_table(plan_table, handled))
        # Precompute per-kind bool masks once. The fill_* helpers branch on
        # `kind == k` for each k in the relevant range; without these caches
        # every iteration re-evaluates the comparison even though `kind` is
        # immutable. Each mask is len(section_rows) so storage is trivial.
        self._populate_kind_masks(plan)
        if len(self._measurement_plan_cache) > 16:
            self._measurement_plan_cache.clear()
        self._measurement_plan_cache[key] = (cache_ref, plan)
        if self._measurement_plan_tables_are_active(measurements_or_plan_tables):
            self._active_measurement_plan = plan
        return plan

    def _fill_measurement_values_vectorized(
        self,
        values: np.ndarray,
        measurements: object,
        voltage: np.ndarray,
        switch_current: np.ndarray,
        dcdc_power: np.ndarray,
        v_generator_power: np.ndarray,
    ) -> np.ndarray:
        """Batch-evaluate common DC measurement rows without per-device Python calls."""
        plan = measurements if isinstance(measurements, dict) and "handled_mask" in measurements else self._measurement_plan(measurements)
        slices = plan.get("_kind_slices", {})

        rows = plan["node_rows"]
        if rows.size:
            values[rows] = voltage[plan["node_pos"]]

        b_entries = slices.get("branch")
        if b_entries:
            use_dc_native = bool(NATIVE_IS_AVAILABLE is not None and NATIVE_IS_AVAILABLE() and NATIVE_EVAL_DC_BRANCH_POWER_VALUES is not None)
            entry = b_entries.get(MEAS_TYPE_P_FROM)
            if entry is not None:
                k_rows, bi, bj, _, _, inv_r, _, _ = entry
                if not (use_dc_native and NATIVE_EVAL_DC_BRANCH_POWER_VALUES(values, k_rows, bi, bj, inv_r, voltage, 0)):
                    vi = voltage[bi]
                    values[k_rows] = vi * ((vi - voltage[bj]) * inv_r)
            entry = b_entries.get(MEAS_TYPE_V_FROM)
            if entry is not None:
                values[entry[0]] = voltage[entry[1]]
            entry = b_entries.get(MEAS_TYPE_I_FROM)
            if entry is not None:
                k_rows, bi, bj, _, _, inv_r, _, _ = entry
                if not (use_dc_native and NATIVE_EVAL_DC_BRANCH_POWER_VALUES(values, k_rows, bi, bj, inv_r, voltage, 2)):
                    values[k_rows] = (voltage[bi] - voltage[bj]) * inv_r
            entry = b_entries.get(MEAS_TYPE_P_TO)
            if entry is not None:
                k_rows, bi, bj, _, _, inv_r, _, _ = entry
                if not (use_dc_native and NATIVE_EVAL_DC_BRANCH_POWER_VALUES(values, k_rows, bi, bj, inv_r, voltage, 1)):
                    vj = voltage[bj]
                    values[k_rows] = -vj * ((voltage[bi] - vj) * inv_r)
            entry = b_entries.get(MEAS_TYPE_V_TO)
            if entry is not None:
                values[entry[0]] = voltage[entry[2]]
            entry = b_entries.get(MEAS_TYPE_I_TO)
            if entry is not None:
                k_rows, bi, bj, _, _, inv_r, _, _ = entry
                if not (use_dc_native and NATIVE_EVAL_DC_BRANCH_POWER_VALUES(values, k_rows, bi, bj, inv_r, voltage, 3)):
                    values[k_rows] = -((voltage[bi] - voltage[bj]) * inv_r)

        l_entries = slices.get("load")
        if l_entries:
            entry = l_entries.get(MEAS_TYPE_P_LOAD)
            if entry is not None:
                k_rows, pos, _, pv0, pv1, pv2, _ = entry
                v = voltage[pos]
                values[k_rows] = pv0 + pv1 * v + pv2 * v * v
            entry = l_entries.get(MEAS_TYPE_V_LOAD)
            if entry is not None:
                values[entry[0]] = voltage[entry[1]]
            entry = l_entries.get(MEAS_TYPE_I_LOAD)
            if entry is not None:
                k_rows, pos, _, pv0, pv1, pv2, _ = entry
                v = voltage[pos]
                p = pv0 + pv1 * v + pv2 * v * v
                out_i = np.zeros(k_rows.size, dtype=np.float64)
                valid = np.abs(v) > self.min_current_voltage
                if valid.all():
                    out_i = p / v
                elif valid.any():
                    out_i[valid] = p[valid] / v[valid]
                values[k_rows] = out_i

        rows = plan["gen_rows"]
        if rows.size:
            kind_masks = plan["gen_kind_masks"]
            ctrl_masks = plan["gen_ctrl_masks"]
            v = voltage[plan["gen_pos"]]
            v_ctrl = ctrl_masks[DC_CTRL_V]
            p_ctrl = ctrl_masks[DC_CTRL_P]
            i_ctrl = ctrl_masks[DC_CTRL_I]
            p = np.zeros(rows.size, dtype=np.float64)
            if v_ctrl.any():
                p[v_ctrl] = v_generator_power[plan["gen_vgen_pos"][v_ctrl]]
            if p_ctrl.any():
                p[p_ctrl] = plan["gen_p_set"][p_ctrl]
            if i_ctrl.any():
                p[i_ctrl] = plan["gen_i_set"][i_ctrl] * v[i_ctrl]
            m_i = kind_masks[MEAS_TYPE_I_GEN]
            if m_i.any():
                current = np.zeros(rows.size, dtype=np.float64)
                if i_ctrl.any():
                    current[i_ctrl] = plan["gen_i_set"][i_ctrl]
                derived_current = ~i_ctrl
                if derived_current.any():
                    v_d = v[derived_current]
                    p_d = p[derived_current]
                    valid = np.abs(v_d) > self.min_current_voltage
                    if valid.any():
                        idx = np.flatnonzero(derived_current)
                        current[idx[valid]] = p_d[valid] / v_d[valid]
                values[rows[m_i]] = current[m_i]
            m_p = kind_masks[MEAS_TYPE_P_GEN]
            if m_p.any():
                values[rows[m_p]] = p[m_p]
            m_v = kind_masks[MEAS_TYPE_V_GEN]
            if m_v.any():
                values[rows[m_v]] = v[m_v]

        s_entries = slices.get("switch")
        if s_entries:
            def _sw_cur(pos_k, valid_pos_k, all_valid):
                if all_valid:
                    return switch_current[pos_k]
                cur = np.zeros(pos_k.size, dtype=np.float64)
                if valid_pos_k.any():
                    cur[valid_pos_k] = switch_current[pos_k[valid_pos_k]]
                return cur

            entry = s_entries.get(MEAS_TYPE_P_FROM)
            if entry is not None:
                values[entry[0]] = voltage[entry[1]] * _sw_cur(entry[6], entry[7], entry[8])
            entry = s_entries.get(MEAS_TYPE_V_FROM)
            if entry is not None:
                values[entry[0]] = voltage[entry[1]]
            entry = s_entries.get(MEAS_TYPE_I_FROM)
            if entry is not None:
                values[entry[0]] = _sw_cur(entry[6], entry[7], entry[8])
            entry = s_entries.get(MEAS_TYPE_P_TO)
            if entry is not None:
                values[entry[0]] = -voltage[entry[2]] * _sw_cur(entry[6], entry[7], entry[8])
            entry = s_entries.get(MEAS_TYPE_V_TO)
            if entry is not None:
                values[entry[0]] = voltage[entry[2]]
            entry = s_entries.get(MEAS_TYPE_I_TO)
            if entry is not None:
                values[entry[0]] = -_sw_cur(entry[6], entry[7], entry[8])

        d_entries = slices.get("dcdc")
        if d_entries:
            entry = d_entries.get(MEAS_TYPE_P_FROM)
            if entry is not None:
                values[entry[0]] = dcdc_power[entry[7]]
            entry = d_entries.get(MEAS_TYPE_V_FROM)
            if entry is not None:
                values[entry[0]] = voltage[entry[1]]
            entry = d_entries.get(MEAS_TYPE_I_FROM)
            if entry is not None:
                k_rows = entry[0]
                v_f = voltage[entry[1]]
                p_f = dcdc_power[entry[7]]
                valid = np.abs(v_f) > self.min_current_voltage
                if valid.all():
                    values[k_rows] = p_f / v_f
                else:
                    tmp = np.zeros(k_rows.size, dtype=np.float64)
                    if valid.any():
                        tmp[valid] = p_f[valid] / v_f[valid]
                    values[k_rows] = tmp
            entry = d_entries.get(MEAS_TYPE_P_TO)
            if entry is not None:
                values[entry[0]] = dcdc_power[entry[8]]
            entry = d_entries.get(MEAS_TYPE_V_TO)
            if entry is not None:
                values[entry[0]] = voltage[entry[2]]
            entry = d_entries.get(MEAS_TYPE_I_TO)
            if entry is not None:
                k_rows = entry[0]
                v_t = voltage[entry[2]]
                p_t = dcdc_power[entry[8]]
                valid = np.abs(v_t) > self.min_current_voltage
                if valid.all():
                    values[k_rows] = p_t / v_t
                else:
                    tmp = np.zeros(k_rows.size, dtype=np.float64)
                    if valid.any():
                        tmp[valid] = p_t[valid] / v_t[valid]
                    values[k_rows] = tmp
            entry = d_entries.get(MEAS_TYPE_P_LOSS_BALANCE)
            if entry is not None:
                k_rows = entry[0]
                v_f = voltage[entry[1]]
                v_t = voltage[entry[2]]
                p_f = dcdc_power[entry[7]]
                p_t = dcdc_power[entry[8]]
                conv_k = entry[10]
                r1 = self._dcdc_plan_r1[conv_k]
                r2 = self._dcdc_plan_r2[conv_k]
                ok_f = np.abs(v_f) > self.min_current_voltage
                ok_t = np.abs(v_t) > self.min_current_voltage
                loss1 = np.zeros(k_rows.size, dtype=np.float64)
                loss2 = np.zeros(k_rows.size, dtype=np.float64)
                if np.any(ok_f):
                    loss1[ok_f] = r1[ok_f] * (p_f[ok_f] * p_f[ok_f]) / (v_f[ok_f] * v_f[ok_f])
                if np.any(ok_t):
                    loss2[ok_t] = r2[ok_t] * (p_t[ok_t] * p_t[ok_t]) / (v_t[ok_t] * v_t[ok_t])
                values[k_rows] = p_f + p_t - loss1 - loss2

        bal_rows = plan.get("balance_rows")
        if bal_rows is not None and bal_rows.size:
            g_sub = plan["balance_g_sub"]
            sw_sub = plan["balance_sw_sub"]
            bal_vals = np.asarray(g_sub @ voltage, dtype=np.float64)
            if sw_sub is not None and sw_sub.nnz > 0 and switch_current.size > 0:
                bal_vals = bal_vals + np.asarray(sw_sub @ switch_current, dtype=np.float64)
            values[bal_rows] = bal_vals

        return plan["handled_mask"]

    def evaluate(
        self,
        x: np.ndarray,
        measurement_plan_tables=None,
        *,
        out: Optional[np.ndarray] = None,
        measurements: Optional[object] = None,
    ) -> np.ndarray:
        """Evaluate h(x): estimated values for each active DC measurement."""
        if measurements is not None:
            if measurement_plan_tables is not None:
                raise TypeError('Pass either measurements or measurement_plan_tables, not both')
            measurement_plan_tables = measurements
        measurement_plan_tables = self._measurement_plan_tables_for(measurement_plan_tables)
        vector_plans = self._vector_plans_for_measurement_plan_tables(measurement_plan_tables)
        voltage, switch_current, dcdc_power, v_generator_power = self._unpack_state(x)
        n_meas = self._measurement_count(measurement_plan_tables)
        active_vectorized = (
            self._measurement_plan_tables_are_active(measurement_plan_tables)
            and bool(self.active_measurements_are_vectorized)
        )
        if out is None:
            values = np.empty(n_meas, dtype=np.float64) if active_vectorized else np.zeros(n_meas, dtype=np.float64)
        else:
            values = out
            if not active_vectorized:
                values.fill(0.0)
        vectorized_rows = self._fill_measurement_values_vectorized(
            values,
            vector_plans["simple"],
            voltage,
            switch_current,
            dcdc_power,
            v_generator_power,
        )
        if active_vectorized:
            return values
        if not np.all(vectorized_rows):
            missing = int(vectorized_rows.size - np.count_nonzero(vectorized_rows))
            warnings.warn(
                f"DC SE evaluate skipped {missing} non-vectorized measurement rows; object/string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        return values

    def _add_indexed_values(
        self,
        H,
        rows: np.ndarray,
        cols: np.ndarray,
        values: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> None:
        # SparseJacobianBuilder.add_many already handles dtype coercion and
        # cols >= 0 filtering; passing rows/cols straight through avoids the
        # int64/int32 round-trip that used to dominate this function's cost.
        if hasattr(H, "add_many"):
            if mask is None:
                H.add_many(rows, cols, values)
            else:
                H.add_many(rows, cols, values, mask)
            return
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if mask is None:
            mask = cols >= 0
        else:
            mask = np.asarray(mask, dtype=bool) & (cols >= 0)
        if np.any(mask):
            np.add.at(H, (rows[mask], cols[mask]), values[mask])

    def _fill_jacobian_vectorized(
        self,
        H,
        measurements: object,
        voltage: np.ndarray,
        switch_current: np.ndarray,
        dcdc_power: np.ndarray,
        v_generator_power: np.ndarray,
    ) -> np.ndarray:
        """Batch-fill sparse/dense DC measurement Jacobian rows."""
        plan = measurements if isinstance(measurements, dict) and "handled_mask" in measurements else self._measurement_plan(measurements)
        slices = plan.get("_kind_slices", {})

        rows = plan["node_rows"]
        if rows.size:
            self._add_indexed_values(H, rows, plan["node_col"], slices["node_ones"])

        b_entries = slices.get("branch")
        if b_entries:
            entry = b_entries.get(MEAS_TYPE_P_FROM)
            if entry is not None:
                k_rows, bi, bj, ic, jc, inv_r, _, _ = entry
                vi = voltage[bi]
                vj = voltage[bj]
                self._add_indexed_values(H, k_rows, ic, (2.0 * vi - vj) * inv_r)
                self._add_indexed_values(H, k_rows, jc, -vi * inv_r)
            entry = b_entries.get(MEAS_TYPE_V_FROM)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[3], entry[7])
            entry = b_entries.get(MEAS_TYPE_I_FROM)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[3], entry[5])
                self._add_indexed_values(H, entry[0], entry[4], entry[6])
            entry = b_entries.get(MEAS_TYPE_P_TO)
            if entry is not None:
                k_rows, bi, bj, ic, jc, inv_r, _, _ = entry
                vi = voltage[bi]
                vj = voltage[bj]
                self._add_indexed_values(H, k_rows, ic, -vj * inv_r)
                self._add_indexed_values(H, k_rows, jc, (-vi + 2.0 * vj) * inv_r)
            entry = b_entries.get(MEAS_TYPE_V_TO)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[4], entry[7])
            entry = b_entries.get(MEAS_TYPE_I_TO)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[3], entry[6])
                self._add_indexed_values(H, entry[0], entry[4], entry[5])

        l_entries = slices.get("load")
        if l_entries:
            entry = l_entries.get(MEAS_TYPE_P_LOAD)
            if entry is not None:
                k_rows, pos, col, _, pv1, pv2, _ = entry
                self._add_indexed_values(H, k_rows, col, pv1 + 2.0 * pv2 * voltage[pos])
            entry = l_entries.get(MEAS_TYPE_V_LOAD)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[2], entry[6])
            entry = l_entries.get(MEAS_TYPE_I_LOAD)
            if entry is not None:
                k_rows, pos, col, pv0, _, pv2, _ = entry
                v = voltage[pos]
                ok_v = np.abs(v) > self.min_current_voltage
                di_dv = np.zeros_like(v)
                np.divide(pv0, v * v, out=di_dv, where=ok_v)
                di_dv = np.where(ok_v, pv2 - di_dv, 0.0)
                self._add_indexed_values(H, k_rows, col, di_dv)

        g_jac = slices.get("gen_jac")
        if g_jac:
            entry = g_jac.get("v_gen")
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[1], entry[2])
            entry = g_jac.get("p_gen_v")
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[1], entry[2])
            entry = g_jac.get("p_gen_i")
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[1], entry[2])
            entry = g_jac.get("i_gen_v")
            if entry is not None:
                k_rows, pos, col, p_col, vgen_pos = entry
                v = voltage[pos]
                p = v_generator_power[vgen_pos]
                ok_v = np.abs(v) > self.min_current_voltage
                inv_v = np.zeros_like(v)
                np.divide(1.0, v, out=inv_v, where=ok_v)
                neg_p_v2 = np.zeros_like(v)
                np.divide(-p, v * v, out=neg_p_v2, where=ok_v)
                self._add_indexed_values(H, k_rows, p_col, inv_v)
                self._add_indexed_values(H, k_rows, col, neg_p_v2)
            entry = g_jac.get("i_gen_p")
            if entry is not None:
                k_rows, pos, col, p_set = entry
                v = voltage[pos]
                ok_v = np.abs(v) > self.min_current_voltage
                neg_p_v2 = np.zeros_like(v)
                np.divide(-p_set, v * v, out=neg_p_v2, where=ok_v)
                self._add_indexed_values(H, k_rows, col, neg_p_v2)

        s_entries = slices.get("switch")
        if s_entries:
            def _sw_cur(pos_k, valid_pos_k, all_valid):
                if all_valid:
                    return switch_current[pos_k]
                cur = np.zeros(pos_k.size, dtype=np.float64)
                if valid_pos_k.any():
                    cur[valid_pos_k] = switch_current[pos_k[valid_pos_k]]
                return cur

            entry = s_entries.get(MEAS_TYPE_P_FROM)
            if entry is not None:
                k_rows, si, _, ic, _, col, pos_k, valid_pos_k, all_valid, _ = entry
                self._add_indexed_values(H, k_rows, ic, _sw_cur(pos_k, valid_pos_k, all_valid))
                self._add_indexed_values(H, k_rows, col, voltage[si])
            entry = s_entries.get(MEAS_TYPE_V_FROM)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[3], entry[9])
            entry = s_entries.get(MEAS_TYPE_I_FROM)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[5], entry[9])
            entry = s_entries.get(MEAS_TYPE_P_TO)
            if entry is not None:
                k_rows, _, sj, _, jc, col, pos_k, valid_pos_k, all_valid, _ = entry
                self._add_indexed_values(H, k_rows, jc, -_sw_cur(pos_k, valid_pos_k, all_valid))
                self._add_indexed_values(H, k_rows, col, -voltage[sj])
            entry = s_entries.get(MEAS_TYPE_V_TO)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[4], entry[9])
            entry = s_entries.get(MEAS_TYPE_I_TO)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[5], entry[9])

        d_entries = slices.get("dcdc")
        if d_entries:
            entry = d_entries.get(MEAS_TYPE_P_FROM)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[5], entry[9])
            entry = d_entries.get(MEAS_TYPE_V_FROM)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[3], entry[9])
            entry = d_entries.get(MEAS_TYPE_I_FROM)
            if entry is not None:
                k_rows, di, _, ic, _, pc, _, p_idx, _, _, _ = entry
                v_from = voltage[di]
                p_from = dcdc_power[p_idx]
                ok_vf = np.abs(v_from) > self.min_current_voltage
                inv_vf = np.zeros_like(v_from)
                np.divide(1.0, v_from, out=inv_vf, where=ok_vf)
                neg_pf_v2 = np.zeros_like(v_from)
                np.divide(-p_from, v_from * v_from, out=neg_pf_v2, where=ok_vf)
                self._add_indexed_values(H, k_rows, pc, inv_vf)
                self._add_indexed_values(H, k_rows, ic, neg_pf_v2)
            entry = d_entries.get(MEAS_TYPE_P_TO)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[6], entry[9])
            entry = d_entries.get(MEAS_TYPE_V_TO)
            if entry is not None:
                self._add_indexed_values(H, entry[0], entry[4], entry[9])
            entry = d_entries.get(MEAS_TYPE_I_TO)
            if entry is not None:
                k_rows, _, dj, _, jc, _, qc, _, q_idx, _, _ = entry
                v_to = voltage[dj]
                p_to = dcdc_power[q_idx]
                ok_vt = np.abs(v_to) > self.min_current_voltage
                inv_vt = np.zeros_like(v_to)
                np.divide(1.0, v_to, out=inv_vt, where=ok_vt)
                neg_pt_v2 = np.zeros_like(v_to)
                np.divide(-p_to, v_to * v_to, out=neg_pt_v2, where=ok_vt)
                self._add_indexed_values(H, k_rows, qc, inv_vt)
                self._add_indexed_values(H, k_rows, jc, neg_pt_v2)
            entry = d_entries.get(MEAS_TYPE_P_LOSS_BALANCE)
            if entry is not None:
                k_rows, di, dj, ic, jc, pc, qc, p_idx, q_idx, _, conv_k = entry
                v_f = voltage[di]
                v_t = voltage[dj]
                p_f = dcdc_power[p_idx]
                p_t = dcdc_power[q_idx]
                r1 = self._dcdc_plan_r1[conv_k]
                r2 = self._dcdc_plan_r2[conv_k]
                ok_vf = np.abs(v_f) > self.min_current_voltage
                ok_vt = np.abs(v_t) > self.min_current_voltage
                dh_dpf = np.ones_like(p_f)
                dh_dpt = np.ones_like(p_t)
                dh_dvf = np.zeros_like(v_f)
                dh_dvt = np.zeros_like(v_t)
                if np.any(ok_vf):
                    vf2 = v_f[ok_vf] * v_f[ok_vf]
                    dh_dpf[ok_vf] -= 2.0 * r1[ok_vf] * p_f[ok_vf] / vf2
                    dh_dvf[ok_vf] = 2.0 * r1[ok_vf] * p_f[ok_vf] * p_f[ok_vf] / (vf2 * v_f[ok_vf])
                if np.any(ok_vt):
                    vt2 = v_t[ok_vt] * v_t[ok_vt]
                    dh_dpt[ok_vt] -= 2.0 * r2[ok_vt] * p_t[ok_vt] / vt2
                    dh_dvt[ok_vt] = 2.0 * r2[ok_vt] * p_t[ok_vt] * p_t[ok_vt] / (vt2 * v_t[ok_vt])
                self._add_indexed_values(H, k_rows, pc, dh_dpf)
                self._add_indexed_values(H, k_rows, qc, dh_dpt)
                self._add_indexed_values(H, k_rows, ic, dh_dvf)
                self._add_indexed_values(H, k_rows, jc, dh_dvt)

        bal_j_rows = plan.get("balance_jac_rows")
        if bal_j_rows is not None and bal_j_rows.size:
            self._add_indexed_values(H, bal_j_rows, plan["balance_jac_cols"], plan["balance_jac_data"])

        return plan["handled_mask"]

    def _assemble_jacobian(
        self,
        x: np.ndarray,
        measurement_plan_tables=None,
        sparse: bool = False,
    ):
        """Assemble analytical DC measurement sensitivities for WLS."""
        measurement_plan_tables = self._measurement_plan_tables_for(measurement_plan_tables)
        vector_plans = self._vector_plans_for_measurement_plan_tables(measurement_plan_tables)
        voltage, switch_current, dcdc_power, v_generator_power = self._unpack_state(x)
        n_meas = self._measurement_count(measurement_plan_tables)
        active_plan_run = self._measurement_plan_tables_are_active(measurement_plan_tables)
        active_vectorized = active_plan_run and bool(self.active_measurements_are_vectorized)
        if sparse and active_plan_run:
            H = self._jacobian_builder
            H.shape = (n_meas, self.n_state)
            H.size = H.shape[0] * H.shape[1]
            H.reset()
            obs_cache = self._observability_matrix_cache
            if obs_cache is not None:
                obs_cache["H"] = None
        elif sparse:
            # Cache a fixed-pattern builder per `id(measurements)` so repeated
            # calls (e.g. from a hybrid parent) reuse the CSR pattern instead
            # of rebuilding it each call.
            cache = self._external_jacobian_builder_cache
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
                obs_cache = self._observability_matrix_cache
                if obs_cache is not None and obs_cache.get("H") is getattr(H, "_cached_csr_matrix", None):
                    obs_cache["H"] = None
            else:
                H = SparseJacobianBuilder((n_meas, self.n_state))
                H._assume_fixed_pattern = True
                if len(cache) > 4:
                    cache.clear()
                cache[key] = (measurement_plan_tables, H)
        else:
            H = np.zeros((n_meas, self.n_state), dtype=np.float64)
        vectorized_rows = self._fill_jacobian_vectorized(
            H,
            vector_plans["simple"],
            voltage,
            switch_current,
            dcdc_power,
            v_generator_power,
        )
        def _finalize_dc_H(H_raw):
            H_out = H_raw.to_csr() if sparse else H_raw
            if self.n_voltage > 0:
                raw_v_st = np.asarray(x[: self.n_voltage], dtype=np.float64)
                if np.any(raw_v_st < float(self.voltage_floor)):
                    clamped_cols = np.flatnonzero(raw_v_st < float(self.voltage_floor))
                    if sparse:
                        if H_out.nnz:
                            H_out = H_out.copy()
                            H_out.data[np.isin(H_out.indices, clamped_cols)] = 0.0
                    else:
                        H_out[:, clamped_cols] = 0.0
            return H_out

        if active_vectorized:
            return _finalize_dc_H(H)
        if not np.all(vectorized_rows):
            missing = int(vectorized_rows.size - np.count_nonzero(vectorized_rows))
            warnings.warn(
                f"DC SE jacobian skipped {missing} non-vectorized measurement rows; object/string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        return _finalize_dc_H(H)

    def _fast_constructive_observability_certificate(self, measurements: Optional[object] = None) -> bool:
        """0 ms 严格充分条件直流构造性可观测性快检证书：
        仅当满足以下严格充分条件（零漏判）时返回 True：
        1. 每个直流电压状态均被直测电压覆盖，或从参考节点/直测电压出发沿带有效功率/电流测点的非零阻抗支路 BFS 可达；
        2. 若存在显式零阻支路/断路器、DCDC 变流器或定电压电源状态位，每个额外状态位均有对应有效直测功率/电流覆盖。
        """
        n_state = int(self.n_state)
        if n_state <= 0:
            return False
        src_meas = self.active_measurements if measurements is None else measurements
        if isinstance(src_meas, dict):
            try:
                act_tbl = self._common_measurement_plan_table(src_meas).table
            except Exception:
                act_tbl = None
        else:
            act_tbl = getattr(src_meas, "table", None)
        if (
            act_tbl is None
            or getattr(act_tbl, "device_type_code", None) is None
            or getattr(act_tbl, "meas_type_code", None) is None
            or getattr(act_tbl, "device_pos", None) is None
        ):
            return False
        dt_a = np.asarray(act_tbl.device_type_code, dtype=np.int16)
        mt_a = np.asarray(act_tbl.meas_type_code, dtype=np.int16)
        dp_a = np.asarray(act_tbl.device_pos, dtype=np.int64)
        w_a = np.asarray(act_tbl.weight, dtype=np.float64)
        v_a = np.asarray(act_tbl.valid, dtype=bool)
        if dt_a.size < n_state or dp_a.size != dt_a.size:
            return False
        st_a = measurement_table_status_code(act_tbl)
        ok_m = (
            v_a
            & ((st_a == MEAS_STATUS_NORMAL) | (st_a == MEAS_STATUS_PSEUDO))
            & np.isfinite(w_a)
            & (w_a > 0.0)
            & (dp_a >= 0)
        )
        avail_a = getattr(act_tbl, "available", None)
        if avail_a is not None and int(np.asarray(avail_a).size) == dt_a.size:
            ok_m &= np.asarray(avail_a, dtype=bool)
        if int(np.count_nonzero(ok_m)) < n_state:
            return False

        n_v = int(self.n_voltage)
        n_nodes = int(self.n_nodes)
        v_state_of_node = np.asarray(self.node_voltage_state, dtype=np.int64)
        if v_state_of_node.size != n_nodes:
            return False

        # 1) 标记直测电压覆盖的节点状态位
        node_known = v_state_of_node < 0  # 参考电压节点天然已知
        v_cov = np.zeros(n_v, dtype=bool)

        def _mark_nodes(node_idx_arr: np.ndarray) -> None:
            if node_idx_arr.size == 0:
                return
            valid_n = node_idx_arr[(node_idx_arr >= 0) & (node_idx_arr < n_nodes)]
            if valid_n.size == 0:
                return
            node_known[valid_n] = True
            cols = v_state_of_node[valid_n]
            cols = cols[(cols >= 0) & (cols < n_v)]
            if cols.size:
                v_cov[cols] = True

        m_nv = ok_m & (dt_a == DEVICE_TYPE_DCNode) & (mt_a == MEAS_TYPE_V)
        if np.any(m_nv):
            np_map = np.asarray(self._node_plan_node_pos, dtype=np.int64)
            dp = dp_a[m_nv]
            dp = dp[dp < np_map.size]
            if dp.size:
                _mark_nodes(np_map[dp])

        if not bool(np.all(v_cov)):
            m_bf = ok_m & (dt_a == DEVICE_TYPE_DCBranch) & (mt_a == MEAS_TYPE_V_FROM)
            if np.any(m_bf):
                dp = dp_a[m_bf]
                dp = dp[dp < self._branch_i_pos.size]
                if dp.size:
                    _mark_nodes(self._branch_i_pos[dp])
            m_bt = ok_m & (dt_a == DEVICE_TYPE_DCBranch) & (mt_a == MEAS_TYPE_V_TO)
            if np.any(m_bt):
                dp = dp_a[m_bt]
                dp = dp[dp < self._branch_j_pos.size]
                if dp.size:
                    _mark_nodes(self._branch_j_pos[dp])
            m_gv = ok_m & (dt_a == DEVICE_TYPE_DCGenerator) & (mt_a == MEAS_TYPE_V_GEN)
            if np.any(m_gv):
                dp = dp_a[m_gv]
                dp = dp[dp < self._generator_pos.size]
                if dp.size:
                    _mark_nodes(self._generator_pos[dp])
            m_lv = ok_m & (dt_a == DEVICE_TYPE_DCLoad) & (mt_a == MEAS_TYPE_V_LOAD)
            if np.any(m_lv):
                dp = dp_a[m_lv]
                dp = dp[dp < self._load_pos.size]
                if dp.size:
                    _mark_nodes(self._load_pos[dp])
            # 显式零阻支路/断路器/DCDC 的 V_FROM/V_TO 直测电压同样直接锚定端点节点电压
            for dt_tie, i_arr_t, j_arr_t in (
                (DEVICE_TYPE_DCZeroBranch, self._zero_branch_i_pos, self._zero_branch_j_pos),
                (DEVICE_TYPE_DCBreak, self._break_i_pos, self._break_j_pos),
                (DEVICE_TYPE_DCDCConverter, getattr(self, "_dcdc_i_pos", np.empty(0, dtype=np.int64)), getattr(self, "_dcdc_j_pos", np.empty(0, dtype=np.int64))),
            ):
                if i_arr_t.size == 0:
                    continue
                m_tf = ok_m & (dt_a == dt_tie) & (mt_a == MEAS_TYPE_V_FROM)
                if np.any(m_tf):
                    dp = dp_a[m_tf]
                    dp = dp[dp < i_arr_t.size]
                    if dp.size:
                        _mark_nodes(i_arr_t[dp])
                m_tt = ok_m & (dt_a == dt_tie) & (mt_a == MEAS_TYPE_V_TO)
                if np.any(m_tt):
                    dp = dp_a[m_tt]
                    dp = dp[dp < j_arr_t.size]
                    if dp.size:
                        _mark_nodes(j_arr_t[dp])

        # 将已知电压按零阻等价电压状态位同步扩散至所属节点
        if n_v > 0 and np.any(v_cov):
            valid_state_nodes = (v_state_of_node >= 0) & (v_state_of_node < n_v)
            if np.any(valid_state_nodes):
                node_known[valid_state_nodes] |= v_cov[v_state_of_node[valid_state_nodes]]

        # 若尚有未直测电压节点，沿带有效 P/I 测点的非零阻抗支路执行 O(|E|) BFS 生成树扩展（含零阻等价分量内扩散）
        if n_v > 0 and not bool(np.all(v_cov)) and np.any(node_known):
            m_bflow = (
                ok_m
                & (dt_a == DEVICE_TYPE_DCBranch)
                & (
                    (mt_a == MEAS_TYPE_P_FROM)
                    | (mt_a == MEAS_TYPE_P_TO)
                    | (mt_a == MEAS_TYPE_I_FROM)
                    | (mt_a == MEAS_TYPE_I_TO)
                )
            )
            if np.any(m_bflow):
                b_dp = np.unique(dp_a[m_bflow])
                b_dp = b_dp[b_dp < self._branch_i_pos.size]
                if b_dp.size:
                    # 仅保留非零电导支路，确保支路功率/电流对两端电压差严格满秩
                    r_arr = np.asarray(self._branch_r, dtype=np.float64) if hasattr(self, "_branch_r") else None
                    if r_arr is not None and r_arr.size >= self._branch_i_pos.size:
                        small_m = np.asarray(
                            getattr(self, "_small_r_branch_mask", np.zeros(r_arr.size, dtype=bool)),
                            dtype=bool,
                        )
                        b_dp = b_dp[np.isfinite(r_arr[b_dp]) & (np.abs(r_arr[b_dp]) > 1.0e-12) & (~small_m[b_dp])]
                    if b_dp.size:
                        adj: List[List[int]] = [[] for _ in range(n_nodes)]
                        u_arr = self._branch_i_pos[b_dp]
                        v_arr = self._branch_j_pos[b_dp]
                        for u_i, v_i in zip(u_arr.tolist(), v_arr.tolist()):
                            if 0 <= u_i < n_nodes and 0 <= v_i < n_nodes and u_i != v_i:
                                adj[u_i].append(v_i)
                                adj[v_i].append(u_i)
                        has_ties = bool(getattr(self, "_has_zero_impedance_ties", False))
                        vs_nodes = getattr(self, "voltage_state_node_indices", None)
                        vs_offs = getattr(self, "voltage_state_node_offsets", None)
                        queue = np.flatnonzero(node_known).tolist()
                        head = 0
                        while head < len(queue):
                            cur = queue[head]
                            head += 1
                            for nb in adj[cur]:
                                if not node_known[nb]:
                                    node_known[nb] = True
                                    col_nb = int(v_state_of_node[nb])
                                    if 0 <= col_nb < n_v:
                                        v_cov[col_nb] = True
                                        if has_ties and vs_nodes is not None and vs_offs is not None and (col_nb + 1) < vs_offs.size:
                                            for tie_n in vs_nodes[int(vs_offs[col_nb]) : int(vs_offs[col_nb + 1])].tolist():
                                                if not node_known[tie_n]:
                                                    node_known[tie_n] = True
                                                    queue.append(tie_n)
                                    queue.append(nb)
        if n_v > 0 and not bool(np.all(v_cov)):
            return False

        # 2) 非电压状态位严格直测覆盖校验（零阻支路/断路器、DCDC、定电压直流源）
        n_zb = int(self._zero_branch_names.size)
        if n_zb > 0:
            zb_cov = np.zeros(n_zb, dtype=bool)
            m_zb = ok_m & (dt_a == DEVICE_TYPE_DCZeroBranch) & (
                (mt_a == MEAS_TYPE_P_FROM) | (mt_a == MEAS_TYPE_P_TO) | (mt_a == MEAS_TYPE_I_FROM) | (mt_a == MEAS_TYPE_I_TO)
            )
            if np.any(m_zb):
                dp = dp_a[m_zb]
                zb_cov[dp[dp < n_zb]] = True
            if not bool(np.all(zb_cov)):
                return False

        n_bk = int(self._break_names.size)
        if n_bk > 0:
            bk_cov = np.zeros(n_bk, dtype=bool)
            m_bk = ok_m & (dt_a == DEVICE_TYPE_DCBreak) & (
                (mt_a == MEAS_TYPE_P_FROM) | (mt_a == MEAS_TYPE_P_TO) | (mt_a == MEAS_TYPE_I_FROM) | (mt_a == MEAS_TYPE_I_TO)
            )
            if np.any(m_bk):
                dp = dp_a[m_bk]
                bk_cov[dp[dp < n_bk]] = True
            if not bool(np.all(bk_cov)):
                return False

        # 小阻抗直流支路归零后生成的 branch_zero_current 状态位须有对应支路功率/电流直测覆盖，
        # 否则不能仅凭电压覆盖认证为满秩（避免跳过定向补盲导致 BDR 试算暴露零列奇异）。
        small_br_pos = np.asarray(
            getattr(self, "_small_r_branch_local_pos", np.empty(0, dtype=np.int64)),
            dtype=np.int64,
        )
        if small_br_pos.size > 0:
            n_br_total = int(self._branch_i_pos.size)
            small_br_valid = small_br_pos[(small_br_pos >= 0) & (small_br_pos < n_br_total)]
            if small_br_valid.size > 0:
                m_sbr = ok_m & (dt_a == DEVICE_TYPE_DCBranch) & (
                    (mt_a == MEAS_TYPE_P_FROM) | (mt_a == MEAS_TYPE_P_TO) | (mt_a == MEAS_TYPE_I_FROM) | (mt_a == MEAS_TYPE_I_TO)
                )
                if not np.any(m_sbr):
                    return False
                sbr_cov = np.zeros(n_br_total, dtype=bool)
                dp_sbr = dp_a[m_sbr]
                sbr_cov[dp_sbr[dp_sbr < n_br_total]] = True
                if not bool(np.all(sbr_cov[small_br_valid])):
                    return False

        n_dcdc = int(self._dcdc_names.size)
        if n_dcdc > 0:
            d_in = np.zeros(n_dcdc, dtype=bool)
            d_out = np.zeros(n_dcdc, dtype=bool)
            # 严格对齐 DCStateEstimator 实际支持并产生非零雅可比的 DCDC 量测类型（P_FROM/I_FROM 与 P_TO/I_TO）
            m_din = ok_m & (dt_a == DEVICE_TYPE_DCDCConverter) & (
                (mt_a == MEAS_TYPE_P_FROM) | (mt_a == MEAS_TYPE_I_FROM)
            )
            m_dout = ok_m & (dt_a == DEVICE_TYPE_DCDCConverter) & (
                (mt_a == MEAS_TYPE_P_TO) | (mt_a == MEAS_TYPE_I_TO)
            )
            if np.any(m_din):
                dp = dp_a[m_din]
                d_in[dp[dp < n_dcdc]] = True
            if np.any(m_dout):
                dp = dp_a[m_dout]
                d_out[dp[dp < n_dcdc]] = True
            if not (bool(np.all(d_in)) and bool(np.all(d_out))):
                return False

        n_vg = int(self.n_v_generator)
        if n_vg > 0:
            vg_cov = np.zeros(n_vg, dtype=bool)
            m_vg = ok_m & (dt_a == DEVICE_TYPE_DCGenerator) & ((mt_a == MEAS_TYPE_P_GEN) | (mt_a == MEAS_TYPE_I_GEN))
            if np.any(m_vg):
                dp = dp_a[m_vg]
                dp = dp[dp < self._generator_v_state_pos.size]
                if dp.size:
                    vp = self._generator_v_state_pos[dp]
                    vg_cov[vp[(vp >= 0) & (vp < n_vg)]] = True
            if not bool(np.all(vg_cov)):
                return False

        return True

    def observability_analysis(
        self,
        x: Optional[np.ndarray] = None,
        measurements: Optional[object] = None,
        H: Optional[np.ndarray] = None,
        normal_matrix: Optional[np.ndarray] = None,
        normal_factor_diag: Optional[np.ndarray] = None,
    ) -> ObservabilityResult:
        """Use singular values of H to locate unobservable DC state combinations."""
        if (
            x is None
            and measurements is None
            and H is None
            and normal_matrix is None
            and normal_factor_diag is None
            and self._initial_observability_cache is not None
        ):
            cache = self._observability_matrix_cache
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
        if measurements is None:
            src_tbl_for_obs = getattr(self.active_measurements, "table", None)
        elif isinstance(measurements, dict):
            src_tbl_for_obs = self._common_measurement_plan_table(measurements).table
        else:
            src_tbl_for_obs = getattr(measurements, "table", None)
        pseudo_cnt_hint = (
            int(self.targeted_observability_pseudo_count)
            if measurements is None
            else None
        )
        # 0 ms 直流构造性可观测性快检：仅在默认非奇异工作点（x is None）且无外部传入矩阵时启用
        if (
            x is None
            and H is None
            and normal_matrix is None
            and normal_factor_diag is None
            and self._fast_constructive_observability_certificate(measurements)
        ):
            if src_tbl_for_obs is not None and getattr(src_tbl_for_obs, "valid", None) is not None:
                v_fast = np.asarray(src_tbl_for_obs.valid, dtype=bool)
                w_fast = getattr(src_tbl_for_obs, "weight", None)
                if w_fast is not None and int(np.asarray(w_fast).size) == v_fast.size:
                    w_arr_f = np.asarray(w_fast, dtype=np.float64)
                    m_cnt_fast = int(np.count_nonzero(v_fast & np.isfinite(w_arr_f) & (w_arr_f > 0.0)))
                else:
                    m_cnt_fast = int(np.count_nonzero(v_fast))
            else:
                m_cnt_fast = self._measurement_count(measurements)
            fast_res = enrich_observability_transparency(
                ObservabilityResult(
                    observable=True,
                    rank=self.n_state,
                    state_count=self.n_state,
                    measurement_count=m_cnt_fast,
                    deficiency=0,
                    singular_values=np.array([], dtype=np.float64),
                    weak_states=[],
                ),
                measurement_table=src_tbl_for_obs,
                pseudo_count=pseudo_cnt_hint,
                pseudo_quota_max=self._effective_pseudo_quota_max(),
            )
            if default_active_request:
                self._initial_observability_cache = fast_res
                self._observability_matrix_cache = None
            return fast_res

        x = self.initial_state() if x is None else x
        measurement_plan_tables = self._measurement_plan_tables_for(measurements)
        H = self.jacobian_sparse(x, measurement_plan_tables) if H is None else H
        measurement_count = self._measurement_count(measurement_plan_tables)
        if matrix_is_empty(H):
            is_obs_empty = int(self.n_state) == 0
            return enrich_observability_transparency(
                ObservabilityResult(is_obs_empty, 0, self.n_state, 0, self.n_state, np.array([]), []),
                measurement_table=src_tbl_for_obs,
                pseudo_count=0,
            )

        known_sr_dc: Optional[int] = None
        if (
            normal_matrix is None
            and normal_factor_diag is None
            and is_sparse_matrix(H)
            and int(H.shape[0]) >= int(self.n_state)
        ):
            structural_rank = sparse_structural_rank(observability_rank_rows(H))
            known_sr_dc = int(structural_rank)

        rank_H = observability_rank_rows(H)
        if known_sr_dc is None and rank_H.shape[0] < H.shape[0]:
            known_sr_dc = sparse_structural_rank(rank_H)
        rank, deficiency, s, weak_states = observability_rank_details(
            rank_H,
            self.n_state,
            normal_matrix=normal_matrix,
            normal_factor_diag=normal_factor_diag,
            known_structural_rank=known_sr_dc,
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
            measurement_table=src_tbl_for_obs,
            pseudo_count=pseudo_cnt_hint,
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )
        if default_active_request:
            self._initial_observability_cache = result
        self._cache_observability_matrix(result, x, measurement_plan_tables, H)
        return result

    def _unanchored_dc_voltage_state_indices(self, H, measurements=None) -> List[int]:
        """返回无电压量测且无定压参考母线锚定的直流拓扑岛代表电压状态列索引。"""
        if self.n_voltage <= 0 or not is_sparse_matrix(H) or int(H.shape[1]) < int(self.n_voltage):
            return []
        H_csr = clean_sparse_explicit_zeros(H.tocsr())
        n_rows_h = int(H_csr.shape[0])
        anchored_parts: List[np.ndarray] = []
        v_rows = None
        src_m = measurements if measurements is not None else getattr(self, "active_measurements", None)
        if isinstance(src_m, dict):
            try:
                tbl = self._common_measurement_plan_table(src_m).table
            except Exception:
                tbl = None
        else:
            tbl = getattr(src_m, "table", None)
        if tbl is not None and int(tbl.meas_type_code.size) == n_rows_h:
            mt_arr = np.asarray(tbl.meas_type_code, dtype=np.int16)
            act_v_m = np.ones(n_rows_h, dtype=bool)
            if getattr(tbl, "valid", None) is not None and int(tbl.valid.size) == n_rows_h:
                act_v_m &= np.asarray(tbl.valid, dtype=bool)
            if getattr(tbl, "weight", None) is not None and int(tbl.weight.size) == n_rows_h:
                w_v_m = np.asarray(tbl.weight, dtype=np.float64)
                act_v_m &= np.isfinite(w_v_m) & (w_v_m > 0.0)
            v_rows = np.flatnonzero(act_v_m & np.isin(mt_arr, tuple(VOLTAGE_PSEUDO_MEAS_TYPE_CODES)))
        elif src_m is not None and isinstance(src_m, (list, tuple)) and len(src_m) == n_rows_h:
            v_names = {"V", "V_GEN", "V_LOAD", "V_FROM", "V_TO", "V_DC"}
            v_rows = np.asarray(
                [
                    idx
                    for idx, item in enumerate(src_m)
                    if bool(getattr(item, "valid", True))
                    and float(getattr(item, "weight", 0.0)) > 0.0
                    and str(getattr(item, "meas_type", "")).upper() in v_names
                ],
                dtype=np.int64,
            )
        elif n_rows_h > 0:
            # 外部仅传入裸 H 时兜底识别纯单节点电压量测行（仅在单电压列有非零元）
            row_nnz = np.diff(H_csr.indptr)
            one_rows = np.flatnonzero(row_nnz == 1)
            if one_rows.size > 0:
                one_cols = H_csr.indices[H_csr.indptr[one_rows]]
                v_rows = one_rows[one_cols < int(self.n_voltage)]
        if v_rows is not None and v_rows.size > 0:
            H_v = H_csr[v_rows, : self.n_voltage]
            if H_v.nnz > 0:
                anchored_parts.append(np.unique(H_v.indices).astype(np.int64))
        dc_v_ref_nodes = np.asarray(getattr(self, "_ref_voltage_pos", ()), dtype=np.int64)
        dc_node_isl = np.asarray(getattr(self, "_dc_node_island_pos", ()), dtype=np.int64)
        dc_v_st_pos = np.asarray(getattr(self, "voltage_state_pos", ()), dtype=np.int64)
        if dc_v_ref_nodes.size > 0 and dc_node_isl.size > 0 and dc_v_st_pos.size == int(self.n_voltage):
            ref_v_ok = dc_v_ref_nodes[(dc_v_ref_nodes >= 0) & (dc_v_ref_nodes < dc_node_isl.size)]
            ref_isls = {int(v) for v in dc_node_isl[ref_v_ok].tolist() if int(v) >= 0}
            if ref_isls:
                st_isl = dc_node_isl[dc_v_st_pos.astype(np.intp, copy=False)]
                in_ref = np.isin(st_isl, list(ref_isls))
                if np.any(in_ref):
                    anchored_parts.append(np.flatnonzero(in_ref).astype(np.int64))
        anchored_v = np.unique(np.concatenate(anchored_parts)) if anchored_parts else np.empty(0, dtype=np.int64)
        v_cols = np.arange(self.n_voltage, dtype=np.int64)
        return unanchored_voltage_island_state_indices(H_csr, v_cols, anchored_v)

    def _has_structural_observability_certificate(self, H, measurements=None) -> bool:
        """Certify DC observability when sparse structure covers every state and every DC island is voltage-anchored."""
        rank = sparse_structural_rank(observability_rank_rows(H))
        if rank != self.n_state:
            return False
        return not bool(self._unanchored_dc_voltage_state_indices(H, measurements=measurements))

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
        """Solve the weighted least-squares DC state estimate with damped Newton steps."""
        if not self._prepared:
            self.prepare()
        solve_profile_start = time.perf_counter() if self.profile_enabled else None
        source_measurements = (
            None
            if measurements is None or isinstance(measurements, dict) or isinstance(measurements, MeasurementPlanTable)
            else self._normalize_measurements(measurements)
        )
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
        objective = np.inf
        iteration = 0
        H = None
        gain = None
        stopped_at_linearization = False
        final_quantities_current = False
        normal_solver = NormalEquationSolver(assume_fixed_pattern=active_measurement_run)
        lower_normal_plan = self._active_lower_normal_plan if active_measurement_run else None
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
        normal_assembly_plan = (
            None
            if (active_measurement_run or use_aat_normal_solver)
            else self._active_normal_assembly_plan
        )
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
            else (
                CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=active_measurement_run,
                    two_level_factorization=True,
                )
                if use_aat_normal_solver
                else None
            )
        )

        if verbose:
            _print_iteration_header()

        # Pre-allocated buffers reused across iterations and line-search trials.
        # ``z_est_dirty`` tracks whether the main buffer already reflects the
        # current ``x`` after an accepted step swap.
        z_est = np.empty(n_meas, dtype=np.float64)
        residual = np.empty(n_meas, dtype=np.float64)
        cand_z_est = np.empty(n_meas, dtype=np.float64)
        cand_residual = np.empty(n_meas, dtype=np.float64)
        scale_profile = SEScaleProfile.for_problem(self.n_state, n_meas)
        wb_max_rank = scale_profile.woodbury_max_rank
        z_est_dirty = True
        frozen_steps = 0
        prev_max_correction = np.inf
        prev_rms_correction = np.inf
        prev_step_accepted = False
        last_factor_x_disp = 0.0
        force_lm_damping = 0.0
        step_damping = 0.0
        prev_step_damping = 0.0
        micro_step_streak = 0
        backtrack_streak = 0
        curvature_damping_active = False
        iso_tr_checked = False
        iso_tr_eligible = False
        iso_tr_active = False
        iso_mu = 0.0
        last_iso_mu = 0.0
        iso_probe_ladder = (10.0, 100.0, 500.0, 2500.0, 1.0e4, 1.0e5)
        used_iso_tr_step = False
        aa_accel = AndersonAccelerator(m=5)
        tr_ctrl = NielsenTrustRegionController()
        curv_stagnation_streak = 0
        curv_stagnation_best_g = np.inf
        box_kkt_stagnation_streak = 0
        tangent_undamp_escapes = 0
        cur_rhs_inf = np.inf
        last_undamped_spd_failed = False
        woodbury_tried = False
        wb_solver = None
        wb_steps = 0
        wb_local_shrunk = False
        factor_is_current_weights = True
        aat_factor_touched = False
        dc_curv_stall_exited = False
        self._last_factor_snapshot = None
        active_weight_mask = (weight > 0.0) if weight_masked else None
        dc_constraint_col_mask = None
        if weight.size > 0 and float(np.max(weight)) >= 1.0e5:
            _dc_tbl_c = self._common_measurement_plan_table(measurement_plan_tables).table
            if _dc_tbl_c is not None and int(_dc_tbl_c.idx.size) == weight.size:
                _dc_dt_c = np.asarray(_dc_tbl_c.device_type_code, dtype=np.int16)
                _dc_mt_c = np.asarray(_dc_tbl_c.meas_type_code, dtype=np.int16)
                _cm_dc = (
                    ((_dc_dt_c == DEVICE_TYPE_DCPowerBalance) | (_dc_mt_c == MEAS_TYPE_P_LOSS_BALANCE))
                    & (weight >= 1.0e5)
                )
                if np.any(_cm_dc) and not np.all(_cm_dc):
                    dc_constraint_col_mask = _cm_dc
        v_min_bound = float(self._effective_voltage_min())
        v_max_bound = float(self.voltage_max)

        def _dc_dx_needs_lm_guard(dx_vec: np.ndarray, *, strict_step: bool = True) -> bool:
            """判断直流无阻尼步是否非有限或幅值剧烈过冲；健康幅值的贴墙跨界交由线搜索与活跃集投影处理。"""
            if dx_vec.size == 0 or self.n_voltage <= 0:
                return False
            if not np.all(np.isfinite(dx_vec)):
                return True
            dv_slice = dx_vec[: self.n_voltage]
            max_dv = float(np.max(np.abs(dv_slice)))
            return max_dv > (0.35 if strict_step else 0.80)

        def _verify_dc_tangent_kkt_converged(
            x_vec: np.ndarray,
            rhs_vec: np.ndarray,
            norm_op_cur,
            gain_cur,
            step_damp_cur: float,
            *,
            step_tol_mul: float = 500.0,
            H_cur=None,
            obj_val: Optional[float] = None,
        ) -> Tuple[bool, float]:
            """委托统一无阻尼切空间 KKT 核验（独立求解，绝不覆写外层共享 aat_solver）。"""
            v_end_chk = min(int(self.n_voltage), int(rhs_vec.size))
            core_c = np.arange(v_end_chk, dtype=np.intp) if v_end_chk > 0 else None
            return verify_tangent_kkt_converged(
                x_vec,
                rhs_vec,
                norm_op=norm_op_cur,
                gain=gain_cur,
                H=H_cur,
                weight=weight,
                v_cols=v_cols_box,
                v_min=float(v_min_bound),
                v_max=float(v_max_bound),
                core_cols=core_c,
                tol=self.tol,
                step_tol_mul=float(step_tol_mul),
                aux_tol_mul=10.0 * float(step_tol_mul),
                pin_margin=1.0e-4,
                box_pin_cache=box_pin_cache,
                obj_cur=obj_val,
            )

        def _dc_state_out_of_bounds(state_vec: np.ndarray) -> bool:
            """检查直流节点电压标幺值是否超出物理允许范围（辅助开关电流不设硬墙以免阻塞零注入功率导流）。"""
            if not np.all(np.isfinite(state_vec)):
                return True
            if self.n_voltage > 0:
                v_part = state_vec[: self.n_voltage]
                if float(v_part.min()) < v_min_bound or float(v_part.max()) > v_max_bound:
                    return True
            return False

        if _dc_state_out_of_bounds(x) and x0 is None:
            # 仅当未显式传入外部 x0 时，越界热初值自动回退至健康平直初值；显式越界 x0 交由主循环边界守卫立即拦截
            x_flat_fb_dc = self.initial_state(flat=True)
            if not _dc_state_out_of_bounds(x_flat_fb_dc):
                x = x_flat_fb_dc
                cached_initial_H = None
                z_est_dirty = True

        if (not self.flat_start) and (x0 is None) and self.n_voltage > 0:
            vp_dc = x[: self.n_voltage]
            if vp_dc.size and (float(vp_dc.min()) < 0.82 or float(vp_dc.max()) > 1.18):
                x_flat_dc = self.initial_state(flat=True)
                if not _dc_state_out_of_bounds(x_flat_dc):
                    self.evaluate(x, measurement_plan_tables, out=z_est)
                    self._measurement_residual(z, z_est, measurement_plan_tables, out=residual)
                    self.evaluate(x_flat_dc, measurement_plan_tables, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                    dc_tbl_init = self._common_measurement_plan_table(measurement_plan_tables).table
                    dc_prot_init = (
                        self._bad_data_protected_mask(dc_tbl_init)
                        if (dc_tbl_init is not None and int(dc_tbl_init.idx.size) == weight.size)
                        else (weight >= 1.0e8)
                    )
                    real_dcm = (~dc_prot_init) & (weight > 0.0)
                    if np.any(real_dcm):
                        w_dcm = weight[real_dcm]
                        obj_dw = float(np.dot(w_dcm, residual[real_dcm] * residual[real_dcm]))
                        obj_df = float(np.dot(w_dcm, cand_residual[real_dcm] * cand_residual[real_dcm]))
                        wr_dw = np.sqrt(w_dcm) * np.abs(residual[real_dcm])
                        wr_df = np.sqrt(w_dcm) * np.abs(cand_residual[real_dcm])
                        q75_dw = float(np.percentile(wr_dw, 75))
                        q75_df = float(np.percentile(wr_df, 75))
                        med_dw = float(np.median(wr_dw))
                        med_df = float(np.median(wr_df))
                        k85_dc = max(1, int(0.85 * wr_dw.size))
                        trim_dw = float(np.mean(np.partition(wr_dw, k85_dc - 1)[:k85_dc] ** 2))
                        trim_df = float(np.mean(np.partition(wr_df, k85_dc - 1)[:k85_dc] ** 2))
                        if np.isfinite(obj_df) and (
                            (obj_dw > 10.0 * max(obj_df, 1.0) and obj_dw > 1.0e3)
                            or (q75_dw > 2.5 * max(q75_df, 1.0) and q75_dw > 8.0)
                            or (trim_dw > 4.0 * max(trim_df, 1.0) and trim_dw > 16.0)
                            or (med_dw > 1.8 * max(med_df, 1.0) and med_dw > 3.5)
                        ):
                            x = x_flat_dc
                            cached_initial_H = None
                            z_est_dirty = True

        v_cols_box = (
            np.arange(0, self.n_voltage, dtype=np.intp)
            if self.n_voltage > 0
            else np.empty(0, dtype=np.intp)
        )
        box_pin_cache: Dict = {}
        boundary_proj_streak = 0
        lm_guard_streak = 0
        frozen_fail_count = 0
        normal_operand = None
        gain = None
        dc_allow_bdr_coarse_stop = (
            bool(_skip_terminal_alm)
            if _allow_bdr_coarse_stop is None
            else bool(_allow_bdr_coarse_stop)
        )
        dc_tbl_bdr_pre = self._common_measurement_plan_table(measurement_plan_tables).table
        dc_bdr_non_prot = (
            ~self._bad_data_protected_mask(dc_tbl_bdr_pre)
            if (dc_allow_bdr_coarse_stop and dc_tbl_bdr_pre is not None and int(dc_tbl_bdr_pre.idx.size) == n_meas)
            else None
        )
        dc_inexact_bdr_streak = 0
        dc_bdr_inexact_stopped = False

        eff_dc_max_iter = (
            min(int(self.max_iter), max(1, int(_max_iter_cap)))
            if _max_iter_cap is not None
            else int(self.max_iter)
        )
        _bdr_plateau_state: dict = {"domain": "dc"}  # BDR 中间轮次残差空间平台早停状态（每次估计调用独立）
        for iteration in range(1, eff_dc_max_iter + 1):
            if _dc_state_out_of_bounds(x):
                final_quantities_current = False
                break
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
            used_box_pin_step = False
            used_lm_guard_step = False
            used_iso_tr_step = False
            pinned_cols = np.empty(0, dtype=np.intp)
            step_damping = 0.0
            cur_rhs_inf = np.inf
            rhs = None
            if (
                iteration == 1
                and not woodbury_tried
                and force_lm_damping == 0.0
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
                and self.matrix_dump_dir is None
                and _woodbury_removed_rows is not None
                and _woodbury_prev_weights is not None
                and _woodbury_prev_H is not None
                and 1 <= len(_woodbury_removed_rows) <= wb_max_rank
                and is_sparse_matrix(_woodbury_prev_H)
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
                and force_lm_damping == 0.0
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
                    (
                        prev_max_correction < scale_profile.frozen_newton_dc_max_dx
                        and last_factor_x_disp < scale_profile.frozen_newton_dc_max_disp
                        and frozen_steps < scale_profile.frozen_max_steps
                    )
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
                        prev_max_correction < scale_profile.frozen_newton_dc_mid_dx
                        and last_factor_x_disp < scale_profile.frozen_newton_dc_max_disp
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
                    and is_sparse_matrix(H)
                ):
                    start = time.perf_counter() if self.profile_enabled else None
                    lower_normal_plan = LowerNormalEquationCscPlan.from_jacobian(H)
                    if start is not None:
                        self._record_profile_time("solve.lower_normal_plan_build", time.perf_counter() - start)
                    self._active_lower_normal_plan = lower_normal_plan
                    if observability_cache is not None:
                        observability_cache["lower_normal_plan"] = lower_normal_plan
                if normal_assembly_plan is None and is_sparse_matrix(H) and not normal_assembly_plan_disabled:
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
                    and is_sparse_matrix(H)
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
                    if aat_plan is not None and not active_measurement_run and not aat_plan.matches(H):
                        aat_plan = None
                    if (
                        aat_plan is not None
                        and active_measurement_run
                        and (
                            not is_sparse_matrix(H)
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
                if not iso_tr_checked and self.n_voltage >= 64:
                    iso_tr_checked = True
                    _diag_spec = None
                    if normal_operand is not None and is_sparse_matrix(normal_operand) and normal_operand.nnz > 0:
                        _a_csc_sp = normal_operand if getattr(normal_operand, "format", None) == "csc" else normal_operand.tocsc()
                        _diag_spec = np.bincount(
                            _a_csc_sp.indices,
                            weights=_a_csc_sp.data * _a_csc_sp.data,
                            minlength=self.n_state,
                        )
                    elif gain is not None:
                        _diag_spec = np.asarray(
                            gain.diagonal() if is_sparse_matrix(gain) else np.diag(gain),
                            dtype=np.float64,
                        ).ravel()
                    if _diag_spec is not None and _diag_spec.size > 0:
                        _nz_sp = _diag_spec[_diag_spec > 1e-12]
                        if _nz_sp.size >= 2:
                            _d90_sp = float(np.percentile(_diag_spec, 90))
                            _ratio_sp = float(_nz_sp.max()) / float(_nz_sp.min())
                            # 纯数学多尺度刚度谱判据：高权低阻主导刚度 >= 1e7 且跨度 >= 7 量级时，
                            # Jacobi 相对阻尼 (G + lambda D) 会把主网冻结成微步，改用各向同性绝对信赖域 (G + mu I) + PDAS
                            iso_tr_eligible = (_d90_sp >= 1.0e7) and (_ratio_sp >= 1.0e7)
                step_damping = float(iso_mu if iso_tr_active else force_lm_damping)
                pinned_cols = detect_active_box_pinned_cols(
                    x, rhs, v_cols_box, v_min_bound, v_max_bound, margin=1e-4
                )

                def _solve_iso_pdas_with_probe(init_mu: float, need_damp_probe: bool) -> Tuple[Optional[np.ndarray], np.ndarray, bool, float, bool]:
                    """在各向同性绝对信赖域 (G + mu I) 下执行批量 PDAS 半光滑牛顿求解；过冲或失败时自动探测合适 mu。"""
                    nonlocal aat_factor_touched
                    if not need_damp_probe:
                        if aat_solver is not None and pinned_cols.size == 0:
                            aat_factor_touched = True
                        _dx_i, _pin_i, _up_i, _ok_i = solve_pdas_box_step(
                            normal_operand,
                            gain,
                            rhs,
                            x,
                            v_cols_box,
                            v_min_bound,
                            v_max_bound,
                            pinned_cols,
                            damping=float(init_mu),
                            auto_scale=False,
                            aat_solver=aat_solver,
                            normal_solver=normal_solver,
                            box_pin_cache=box_pin_cache,
                            max_passes=2,
                        )
                        if _ok_i and _dx_i is not None:
                            _mv_i = float(np.max(np.abs(_dx_i[: self.n_voltage]))) if self.n_voltage > 0 else 0.0
                            if init_mu > 0.0 or _mv_i <= 0.60:
                                return _dx_i, _pin_i, _up_i, float(init_mu), True
                    _cand_mus: List[float] = []
                    if last_iso_mu > 0.0:
                        _cand_mus.append(max(10.0, float(last_iso_mu)))
                    for _m_try in iso_probe_ladder:
                        if _m_try > float(init_mu) * 1.05 or init_mu <= 0.0:
                            _cand_mus.append(float(_m_try))
                    # 去重保序升序探测，优先尝试 last_iso_mu 及其以上阶梯
                    _seen_mu: List[float] = []
                    for _mv in _cand_mus:
                        if not any(abs(_mv - _s) <= 1e-9 * max(_mv, 1.0) for _s in _seen_mu):
                            _seen_mu.append(_mv)
                    _best_tuple = None
                    for _m_try in _seen_mu:
                        if aat_solver is not None and pinned_cols.size == 0:
                            aat_factor_touched = True
                        _dx_i, _pin_i, _up_i, _ok_i = solve_pdas_box_step(
                            normal_operand,
                            gain,
                            rhs,
                            x,
                            v_cols_box,
                            v_min_bound,
                            v_max_bound,
                            pinned_cols,
                            damping=_m_try,
                            auto_scale=False,
                            aat_solver=aat_solver,
                            normal_solver=normal_solver,
                            box_pin_cache=box_pin_cache,
                            max_passes=2,
                        )
                        if _ok_i and _dx_i is not None:
                            _best_tuple = (_dx_i, _pin_i, _up_i, _m_try, True)
                            _mv_i = float(np.max(np.abs(_dx_i[: self.n_voltage]))) if self.n_voltage > 0 else 0.0
                            if _mv_i <= 0.60:
                                return _best_tuple
                    if _best_tuple is not None:
                        return _best_tuple
                    return None, pinned_cols, False, float(init_mu), False

                if iso_tr_eligible and (iso_tr_active or pinned_cols.size > 0):
                    _dx_iso, _pin_iso, _up_iso, _mu_iso, _ok_iso = _solve_iso_pdas_with_probe(
                        iso_mu if iso_tr_active else 0.0,
                        need_damp_probe=False,
                    )
                    if _ok_iso and _dx_iso is not None:
                        dx = _dx_iso
                        pinned_cols = _pin_iso
                        used_box_pin_step = _up_iso
                        iso_mu = _mu_iso
                        step_damping = _mu_iso
                        iso_tr_active = True
                        used_iso_tr_step = True
                if not used_iso_tr_step:
                    if iso_tr_eligible and step_damping == 0.0 and pinned_cols.size == 0:
                        # 先试原生无阻尼满步：若健康不越界则零额外开销二阶收敛；若过冲/越界则直接切入各向同性绝对信赖域 + PDAS
                        if normal_operand is not None and aat_solver is not None:
                            aat_factor_touched = True
                            dx, _ = aat_solver.solve(
                                normal_operand,
                                rhs,
                                return_factor_diag=False,
                                damping=0.0,
                                allow_slow_fallback=(self.n_state < 500),
                                auto_scale=False,
                            )
                            _u_ok = bool(dx.size == 0 or np.all(np.isfinite(dx)))
                            _u_backend = getattr(aat_solver, "_active_backend", None)
                            _u_spd_fail = bool(getattr(aat_solver, "_last_spd_backend_failed", False))
                            last_undamped_spd_failed = not (
                                _u_ok
                                and (
                                    _u_backend in ("pardiso", "cholmod", "scipy")
                                    or (_u_backend == "fallback" and not _u_spd_fail)
                                    or (_u_backend is None and getattr(aat_solver, "last_linear_factor", None) is not None)
                                )
                            )
                        else:
                            dx, _ = normal_solver.solve(
                                gain,
                                rhs,
                                return_factor_diag=False,
                                damping=0.0,
                                auto_scale=False,
                            )
                            _u_ok = bool(dx.size == 0 or np.all(np.isfinite(dx)))
                            last_undamped_spd_failed = not _u_ok
                        _u_needs_guard = (not _u_ok) or _dc_dx_needs_lm_guard(dx, strict_step=True)
                        _u_oob = _u_ok and _dc_state_out_of_bounds(x + dx)
                        if _u_needs_guard or _u_oob:
                            _dx_iso, _pin_iso, _up_iso, _mu_iso, _ok_iso = _solve_iso_pdas_with_probe(
                                0.0,
                                need_damp_probe=bool(_u_needs_guard),
                            )
                            if _ok_iso and _dx_iso is not None:
                                dx = _dx_iso
                                pinned_cols = _pin_iso
                                used_box_pin_step = _up_iso
                                iso_mu = _mu_iso
                                step_damping = _mu_iso
                                iso_tr_active = True
                                used_iso_tr_step = True
                    else:
                        if pinned_cols.size > 0:
                            dx_pin, pin_ok, step_damping, _used_pin_lm = solve_box_pinned_with_lm_guard(
                                normal_operand,
                                gain,
                                rhs,
                                pinned_cols,
                                step_damping=step_damping,
                                box_pin_cache=box_pin_cache,
                                needs_lm_guard_fn=_dc_dx_needs_lm_guard,
                                lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                            )
                            if _used_pin_lm:
                                used_lm_guard_step = True
                            if pin_ok:
                                dx = dx_pin
                                used_box_pin_step = True
                            else:
                                pinned_cols = np.empty(0, dtype=np.intp)
                        if not used_box_pin_step:
                            if normal_operand is not None and aat_solver is not None:
                                _prev_damp_dc = step_damping
                                aat_factor_touched = True
                                dx, _, step_damping, _, _spd_fail_dc, _used_aat_lm = solve_aat_with_lm_guard(
                                    aat_solver,
                                    normal_operand,
                                    rhs,
                                    step_damping=step_damping,
                                    n_state=self.n_state,
                                    needs_lm_guard_fn=_dc_dx_needs_lm_guard,
                                    constraint_col_mask=dc_constraint_col_mask,
                                    lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                                )
                                if _prev_damp_dc == 0.0:
                                    last_undamped_spd_failed = _spd_fail_dc
                                if _used_aat_lm:
                                    used_lm_guard_step = True
                            else:
                                dx, _ = normal_solver.solve(
                                    gain,
                                    rhs,
                                    return_factor_diag=False,
                                    damping=step_damping,
                                )
                                if step_damping == 0.0:
                                    last_undamped_spd_failed = not (dx.size == 0 or bool(np.all(np.isfinite(dx))))
                                if step_damping == 0.0 and _dc_dx_needs_lm_guard(dx, strict_step=True):
                                    for beta_try in tr_ctrl.lm_guard_damping_ladder():
                                        dx_lm, _ = normal_solver.solve(
                                            gain,
                                            rhs,
                                            return_factor_diag=False,
                                            damping=beta_try,
                                        )
                                        if dx_lm.size == dx.size and np.all(np.isfinite(dx_lm)):
                                            dx = dx_lm
                                            step_damping = beta_try
                                            used_lm_guard_step = True
                                            if not _dc_dx_needs_lm_guard(dx, strict_step=False):
                                                break
                if start is not None:
                    self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                frozen_steps = 0
                wb_solver = None
                factor_is_current_weights = (not used_box_pin_step) and (step_damping == 0.0)
                if factor_is_current_weights and not used_iso_tr_step:
                    refined = refine_weighted_step(
                        H, weight, residual, dx,
                        reject=lambda d: _dc_dx_needs_lm_guard(d) or _dc_state_out_of_bounds(x + d),
                    )
                    if refined is not dx:
                        dx = refined
                        factor_is_current_weights = False
                max_correction = float(np.max(np.abs(dx))) if dx.size else 0.0
                gn_step_raw = max_correction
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
                        diag_g = sparse_row_sq_sum(normal_operand)
                elif gain is not None:
                    diag_g = np.asarray(gain.diagonal() if is_sparse_matrix(gain) else np.diag(gain), dtype=np.float64).ravel()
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

            accepted = False
            max_v_dx = (
                float(np.max(np.abs(dx[: self.n_voltage])))
                if (self.n_voltage > 0 and dx.size >= self.n_voltage and np.all(np.isfinite(dx[: self.n_voltage])))
                else 0.0
            )
            # 电压与辅助开关电流/功率步长安全信赖域：避免病态单步拍扁电压或引发双线性 V*I_sw 过冲振荡
            if used_iso_tr_step:
                # PDAS 协调步已在活跃集边界处精确消元，保留完整步长 1.0 并用 Fraction-to-the-Boundary 严格保可行
                step_scale = min(1.0, 0.90 / max_v_dx) if max_v_dx > 0.90 else 1.0
                if self.n_voltage > 0 and dx.size >= self.n_voltage and np.all(np.isfinite(dx[: self.n_voltage])):
                    _dv_ftb = dx[: self.n_voltage]
                    _xv_ftb = x[: self.n_voltage]
                    _neg_ftb = _dv_ftb < -1e-15
                    if np.any(_neg_ftb):
                        step_scale = min(
                            step_scale,
                            max(0.0, float(np.min((v_min_bound + 1e-7 - _xv_ftb[_neg_ftb]) / _dv_ftb[_neg_ftb]))),
                        )
                    _pos_ftb = _dv_ftb > 1e-15
                    if np.any(_pos_ftb):
                        step_scale = min(
                            step_scale,
                            max(0.0, float(np.min((v_max_bound - 1e-7 - _xv_ftb[_pos_ftb]) / _dv_ftb[_pos_ftb]))),
                        )
            else:
                step_scale = min(1.0, 0.35 / max_v_dx) if max_v_dx > 0.35 else 1.0
            if self.n_state > self.n_voltage and dx.size > self.n_voltage:
                aux_dx_slice = dx[self.n_voltage :]
                if np.all(np.isfinite(aux_dx_slice)):
                    max_aux_dx = float(np.max(np.abs(aux_dx_slice)))
                    if max_aux_dx > 12.0:
                        step_scale = min(step_scale, 12.0 / max_aux_dx)
            base_step_scale = step_scale
            accepted_step = None
            used_boundary_proj = False
            added_wall_nodes = False
            nonfinite_candidates = 0
            oob_candidates = 0
            previous_objective = objective
            x_before_step = x
            ls_slope = (
                -float(np.dot(rhs, dx))
                if (not used_frozen_step and rhs is not None and rhs.size == dx.size)
                else 0.0
            )
            # Backtracking keeps the weighted objective non-increasing on difficult cases.
            max_ls_trials = 1 if (used_frozen_step and not used_woodbury_step) else (10 if used_iso_tr_step else 20)
            if used_iso_tr_step and step_scale <= 1e-12:
                max_ls_trials = 0
            for _ in range(max_ls_trials):
                candidate = x + step_scale * dx
                if _dc_state_out_of_bounds(candidate):
                    oob_candidates += 1
                    # 严禁为避开单个越界节点把全局步长压成贴墙微步空转：最多折半 3 次即尝试投影接入活跃集或切向 LM 阻尼
                    if oob_candidates >= 3:
                        if (
                            not used_iso_tr_step
                            and boundary_proj_streak < 16
                            and self.n_voltage > 0
                        ):
                            proj_scales = (base_step_scale, step_scale) if base_step_scale > step_scale * 1.01 else (step_scale,)
                            for ps in proj_scales:
                                proj_cand = x + ps * dx
                                v_slice = proj_cand[: self.n_voltage]
                                np.clip(v_slice, v_min_bound + 1e-6, v_max_bound - 1e-6, out=v_slice)
                                if not _dc_state_out_of_bounds(proj_cand):
                                    self.evaluate(proj_cand, measurement_plan_tables, out=cand_z_est)
                                    self._measurement_residual(z, cand_z_est, measurement_plan_tables, out=cand_residual)
                                    proj_obj = self._weighted_objective(weight, cand_residual)
                                    if np.isfinite(proj_obj) and proj_obj < objective - max(1e-12, 1e-5 * (abs(objective) + 1.0)):
                                        prev_v_s = x[: self.n_voltage]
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
                if candidate_objective <= objective + objective_tol:
                    x = candidate
                    # Swap so the accepted candidate becomes the "main" buffer.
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
                    prev_step_accepted = False
                    if used_woodbury_step:
                        wb_solver = None
                    else:
                        frozen_fail_count += 1
                        frozen_steps = max(scale_profile.frozen_max_steps, scale_profile.local_warm_frozen_max_steps)
                    continue
                if iso_tr_eligible and (used_iso_tr_step or step_damping == 0.0) and iso_mu < 1.0e8:
                    iso_tr_active = True
                    iso_mu = min(1.0e8, max(float(iso_mu) * 5.0, 10.0))
                    prev_step_damping = step_damping
                    lm_guard_streak = 0
                    backtrack_streak = 0
                    prev_step_accepted = False
                    continue
                if force_lm_damping < 100.0 and ((normal_operand is not None and aat_solver is not None) or gain is not None):
                    if curvature_damping_active and step_damping > 0.0:
                        step_solver_lm = (
                            box_pin_cache.get("solver")
                            if used_box_pin_step
                            else (aat_solver if normal_operand is not None else normal_solver)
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
                    backtrack_streak = 0
                    prev_step_accepted = False
                    continue
                # 阻尼已达上限 (100.0) 且任意微步均无法再降目标函数：若所有直流节点电压处于健康边界内
                # 且有效自由方向归一化梯度极小（扣除紧贴物理电压边界且梯度指向墙外的有效不等式约束分量），
                # 确认已到达带盒约束局部极小驻点并优雅收敛，交回外层坏数据剔除
                if (
                    not _dc_state_out_of_bounds(x)
                    and max_correction <= 5e-3
                    and rhs is not None
                    and rhs.size > 0
                ):
                    diag_g_st = (
                        aat_solver.unregularized_diagonal()
                        if (
                            normal_operand is not None
                            and aat_solver is not None
                            and not used_box_pin_step
                            and not used_frozen_step
                        )
                        else None
                    )
                    if diag_g_st is None and normal_operand is not None:
                        diag_g_st = sparse_row_sq_sum(normal_operand)
                    if diag_g_st is None and gain is not None:
                        diag_g_st = np.asarray(gain.diagonal() if is_sparse_matrix(gain) else np.diag(gain), dtype=np.float64).ravel()
                    if diag_g_st is not None and diag_g_st.size == rhs.size:
                        eff_rhs_st = rhs.copy()
                        if self.n_voltage > 0:
                            v_slice_st = x[: self.n_voltage]
                            r_v_st = eff_rhs_st[: self.n_voltage]
                            pin_lo = (v_slice_st <= float(v_min_bound) + 1e-3) & (r_v_st < 0.0)
                            pin_hi = (v_slice_st >= float(v_max_bound) - 1e-3) & (r_v_st > 0.0)
                            if np.any(pin_lo):
                                r_v_st[pin_lo] = 0.0
                            if np.any(pin_hi):
                                r_v_st[pin_hi] = 0.0
                        scaled_vec_st = np.abs(eff_rhs_st) / np.maximum(diag_g_st, 1.0)
                        v_end_st = min(int(self.n_voltage), int(scaled_vec_st.size))
                        v_g_st = float(np.max(scaled_vec_st[:v_end_st])) if v_end_st > 0 else 0.0
                        if v_g_st <= max(5e-4, 500.0 * self.tol):
                            tan_ok_st, _ = _verify_dc_tangent_kkt_converged(
                                x, rhs, normal_operand, gain, step_damping, step_tol_mul=500.0, obj_val=objective
                            )
                            if tan_ok_st:
                                conv_tag_e[0] = True
                                converged = True
                final_quantities_current = factor_is_current_weights
                break

            if _dc_state_out_of_bounds(x):
                final_quantities_current = False
                break

            if not used_boundary_proj:
                boundary_proj_streak = 0
            prev_step_accepted = False if (used_woodbury_step or used_box_pin_step) else (True if (used_frozen_step or step_damping == 0.0) else False)
            last_step_max_correction = prev_max_correction
            prev_max_correction = max_correction
            prev_rms_correction = float(np.sqrt(float(np.dot(dx, dx)) / dx.size)) if dx.size else 0.0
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
                def _eval_aa_dc(x_try: np.ndarray) -> float:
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
                    eval_obj_fn=_eval_aa_dc,
                    allow_propose=(max_correction < 0.5),
                    out_of_bounds_fn=_dc_state_out_of_bounds,
                )
                if aa_res is not None:
                    x, objective = aa_res
                    z_est, cand_z_est = cand_z_est, z_est
                    residual, cand_residual = cand_residual, residual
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

            # 支柱 1：各向同性绝对信赖域 (G + mu I) + PDAS 更新律，或常规 Nielsen (1999) 连续阻尼更新律
            if used_iso_tr_step:
                al_iso = float(accepted_step) if accepted_step is not None else 0.0
                if rhs is not None and rhs.size == dx.size:
                    pred_iso = 0.5 * (
                        al_iso * (2.0 - al_iso) * float(np.dot(rhs, dx))
                        + (al_iso * al_iso) * float(step_damping) * float(np.dot(dx, dx))
                    )
                else:
                    pred_iso = 0.0
                rho_iso = (gn_actual_drop / pred_iso) if (np.isfinite(pred_iso) and pred_iso > 1e-30) else 1.0
                if step_damping > 0.0:
                    if al_iso >= 0.8:
                        last_iso_mu = float(step_damping)
                    if rho_iso < 0.25 or al_iso < 0.5:
                        iso_mu = min(1.0e8, max(float(step_damping) * 4.0, 1.0e-4))
                    elif rho_iso > 0.75 and al_iso >= 0.95:
                        iso_mu = (float(step_damping) * 0.15) if step_damping > 1.0e-3 else 0.0
                else:
                    if al_iso < 0.5:
                        iso_mu = min(1.0e8, max(float(last_iso_mu) * 0.5, 10.0))
                prev_step_damping = step_damping
                lm_guard_streak = 0
                backtrack_streak = 0
                micro_step_streak = 0
            elif curvature_damping_active and step_damping > 0.0:
                step_solver_lm = (
                    box_pin_cache.get("solver")
                    if used_box_pin_step
                    else (aat_solver if normal_operand is not None else normal_solver)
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
                lm_drop_dc = clamp_favorable_lm_drop(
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
                    lm_drop_dc,
                    accepted_step if accepted_step is not None else 0.0,
                    current_obj=objective,
                    half_obj=True,
                    diag_reg=diag_reg_lm,
                    min_damping=0.0,
                    max_damping=10.0,
                    zero_cutoff=1e-3,
                    dx_growing=(
                        max_correction > 1.2 * last_step_max_correction
                        and step_damping >= 0.99 * prev_step_damping
                    ),
                    rel_step_norm=max_correction,
                )
                prev_step_damping = step_damping
                force_lm_damping = new_d
                if force_lm_damping <= 0.0:
                    curvature_damping_active = False
                    backtrack_streak = 0
                    dc_micro_damp_streak = 0
                elif (
                    0.0 < force_lm_damping <= 1.0e-3
                    and accepted_step is not None
                    and accepted_step >= 0.95
                    and objective < previous_objective
                ):
                    dc_micro_damp_streak = locals().get("dc_micro_damp_streak", 0) + 1
                    dc_micro_damp_resets = locals().get("dc_micro_damp_resets", 0)
                    if dc_micro_damp_streak >= 6 and dc_micro_damp_resets < 2:
                        force_lm_damping = 0.0
                        curvature_damping_active = False
                        backtrack_streak = 0
                        tr_ctrl.reset()
                        dc_micro_damp_streak = 0
                        dc_micro_damp_resets += 1
                else:
                    dc_micro_damp_streak = 0
                if abs(new_d - step_damping) > max(1e-12, 0.05 * max(new_d, step_damping)):
                    prev_step_accepted = False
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
            if not used_iso_tr_step and accepted_step is not None and accepted_step < 1e-3 and max_correction > 1e-2:
                micro_step_streak += 1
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
            elif not used_iso_tr_step and accepted_step is not None and accepted_step < 0.5 and max_correction > 10.0 * self.tol and not added_wall_nodes:
                micro_step_streak = 0
                backtrack_streak += 4
                if backtrack_streak >= 12 and ((normal_operand is not None and aat_solver is not None) or gain is not None):
                    if force_lm_damping < 10.0:
                        force_lm_damping = min(10.0, max(force_lm_damping * 5.0, 1e-1))
                        curvature_damping_active = True
                        tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                        prev_step_accepted = False
                    backtrack_streak = 0
            elif accepted_step is not None and accepted_step >= 0.5:
                micro_step_streak = 0
                if max_correction < 0.5 * last_step_max_correction:
                    backtrack_streak = 0
                else:
                    backtrack_streak = max(0, backtrack_streak - 1)
                if not curvature_damping_active:
                    force_lm_damping = 0.0
            elif accepted_step is not None and accepted_step >= 1e-2:
                micro_step_streak = 0
                if not curvature_damping_active:
                    force_lm_damping = 0.0
            damped_kkt_stagnation_ok = (
                curvature_damping_active
                and step_damping > 0.0
                and cur_rhs_inf <= max(1e-4, 100.0 * self.tol)
                and max_correction < 5e-4
                and objective_change <= stagnation_tol
            )
            if (
                curvature_damping_active
                and max_correction < 1e-3
                and cur_rhs_inf > max(1e-4, 100.0 * self.tol)
            ):
                if cur_rhs_inf < 0.85 * curv_stagnation_best_g:
                    curv_stagnation_best_g = cur_rhs_inf
                    curv_stagnation_streak = 0
                else:
                    curv_stagnation_streak += 1
                    if curv_stagnation_streak >= 12:
                        final_quantities_current = factor_is_current_weights
                        break
            elif max_correction >= 1e-3:
                curv_stagnation_streak = 0
                curv_stagnation_best_g = np.inf
            # 支柱 3：统一 Projected KKT 一阶最优性早停（循环内外采用同一准则，核心电压与辅助开关状态标度解耦）
            v_end_bk = min(int(self.n_voltage), int(dx.size))
            v_max_dx_bk = float(np.max(np.abs(dx[:v_end_bk]))) if v_end_bk > 0 else max_correction
            aux_rel_dx_bk = (
                float(np.max(np.abs(dx[v_end_bk:]) / np.maximum(np.abs(x[v_end_bk:]), 1.0)))
                if dx.size > v_end_bk
                else 0.0
            )
            damped_obj_tol = max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
            if (
                not damped_kkt_stagnation_ok
                and not used_frozen_step
                and v_max_dx_bk <= 2e-2
                and aux_rel_dx_bk <= 0.1
                and objective_change <= damped_obj_tol
                and rhs is not None
                and rhs.size == x.size
                and not _dc_state_out_of_bounds(x)
            ):
                box_kkt_stagnation_streak += 1
                if box_kkt_stagnation_streak >= 3:
                    # 线搜索已将 x 推进到新点：现算独立稀疏 H_bk_cur 并恢复外层 H 缓冲，防止原地覆写共享 CSR 污染后续快照
                    from secore.se_math import _row_weighted_sparse_matrix as _rw_sp_dc_bk

                    _dc_bk_saved = H.data.copy() if (H is not None and is_sparse_matrix(H)) else None
                    H_bk_cur = clone_csr_data_shallow(self.jacobian_sparse(x, measurement_plan_tables))
                    if (
                        _dc_bk_saved is not None
                        and H is not None
                        and is_sparse_matrix(H)
                        and H.data.size == _dc_bk_saved.size
                    ):
                        H.data[:] = _dc_bk_saved
                    w_pos_bk = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                    sw_pos_bk = np.sqrt(w_pos_bk)
                    r_safe_bk = np.where(w_pos_bk > 0.0, residual, 0.0)
                    H_bk_sw = _rw_sp_dc_bk(H_bk_cur, sw_pos_bk)
                    rhs_bk_cur = np.asarray(H_bk_sw.T @ (sw_pos_bk * r_safe_bk), dtype=np.float64).ravel()
                    diag_g_bk = sparse_col_sq_sum(H_bk_cur, w_pos_bk)
                    if diag_g_bk is not None and diag_g_bk.size == rhs_bk_cur.size and np.all(np.isfinite(rhs_bk_cur)):
                        core_cols_bk = np.arange(v_end_bk, dtype=np.intp) if v_end_bk > 0 else None
                        v_g_bk, _ = projected_box_kkt_residual(
                            x, rhs_bk_cur, diag_g_bk, v_cols_box, float(v_min_bound), float(v_max_bound), core_cols=core_cols_bk
                        )
                        scaled_aux_ok = True
                        if rhs_bk_cur.size > v_end_bk:
                            scaled_aux_g = float(np.max(np.abs(rhs_bk_cur[v_end_bk:]) / np.maximum(diag_g_bk[v_end_bk:], 1.0)))
                            scaled_aux_ok = scaled_aux_g <= max(5e-3, 5000.0 * self.tol)
                        if v_g_bk <= max(1e-4, 100.0 * self.tol) and scaled_aux_ok:
                            tan_ok_bk, tan_dx_bk = _verify_dc_tangent_kkt_converged(
                                x,
                                rhs_bk_cur,
                                None,
                                None,
                                step_damping,
                                step_tol_mul=500.0,
                                H_cur=H_bk_cur,
                                obj_val=objective,
                            )
                            if tan_ok_bk:
                                damped_kkt_stagnation_ok = True
                            elif (
                                step_damping > 1e-4
                                and np.isfinite(tan_dx_bk)
                                and tangent_undamp_escapes < 2
                            ):
                                # 高阻尼在零注入流形上压死切空间推进：主动解除过阻尼并重启无阻尼二次收敛
                                tangent_undamp_escapes += 1
                                force_lm_damping = 0.0
                                curvature_damping_active = False
                                box_kkt_stagnation_streak = 0
                                tr_ctrl.reset()
            else:
                box_kkt_stagnation_streak = 0
            practically_converged = (
                (used_frozen_step or step_damping == 0.0 or damped_kkt_ok)
                and max_correction < 2.0 * self.tol
                and objective_change <= stagnation_tol
            ) or damped_kkt_stagnation_ok

            if verbose:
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
                conv_tag_e[0] = not (max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok))
                converged = True
                if (
                    factor_is_current_weights
                    and use_aat_normal_solver
                    and aat_solver is not None
                    and aat_solver.last_cholmod_factor is not None
                    and last_factor_x_disp <= 5e-3
                ):
                    final_quantities_current = True
                break

            if (
                dc_allow_bdr_coarse_stop
                and not used_woodbury_step
                and not _dc_state_out_of_bounds(x)
                and H is not None
            ):
                if check_inexact_bdr_newton_stop(
                    iteration,
                    max_correction,
                    prev_rms_correction,
                    objective_change,
                    objective,
                    residual,
                    weight,
                    non_protected_mask=dc_bdr_non_prot,
                    base_threshold=float(self.params.bad_threshold),
                    min_iter=10,
                    plateau_state=_bdr_plateau_state,
                ):
                    dc_inexact_bdr_streak += 1
                    if dc_inexact_bdr_streak >= 2:
                        dc_bdr_inexact_stopped = True
                        final_quantities_current = bool(
                            factor_is_current_weights
                            and last_factor_x_disp <= 5.0e-2
                            and aat_solver is not None
                            and aat_solver.last_cholmod_factor is not None
                        )
                        break
                else:
                    dc_inexact_bdr_streak = 0
            elif _allow_curvature_stall_handoff and np.isfinite(objective):
                dc_win_list = locals().get("_dc_obj_window", None)
                if dc_win_list is None:
                    _dc_obj_window = [float(objective)]
                else:
                    _dc_obj_window.append(float(objective))
                dc_rel_chg = abs(float(objective_change)) / max(abs(float(objective)), 1.0)
                if dc_rel_chg <= 1.0e-2:
                    dc_curv_streak = locals().get("dc_curv_streak", 0) + 1
                else:
                    dc_curv_streak = 0
                ref_dc_w = _dc_obj_window[-11] if len(_dc_obj_window) >= 11 else _dc_obj_window[0]
                dc_win_drop = abs(ref_dc_w - float(objective)) / max(abs(ref_dc_w), 1.0)
                dc_tbl_c = self._common_measurement_plan_table(measurement_plan_tables).table
                dc_tight_m = (
                    (
                        (np.asarray(dc_tbl_c.device_type_code, dtype=np.int16) == DEVICE_TYPE_DCPowerBalance)
                        | (weight >= 1.0e7)
                    )
                    if (dc_tbl_c is not None and int(dc_tbl_c.idx.size) == n_meas)
                    else None
                )
                if check_residual_curvature_damping_stall(
                    iteration,
                    max_correction,
                    self.tol,
                    step_damping,
                    accepted_step,
                    dc_curv_streak,
                    dc_win_drop,
                    residual,
                    weight,
                    tight_mask=dc_tight_m,
                    min_iter=32,
                    min_streak=10,
                ):
                    dc_curv_stall_exited = True
                    break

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
        if box_pin_cache.get("solver") is not None:
            try:
                box_pin_cache["solver"]._reset_pardiso()
            except Exception:
                pass
            box_pin_cache.clear()
        dc_bdr_was_inexact = bool(locals().get("dc_bdr_inexact_stopped", False))
        dc_curv_was_exited = bool(locals().get("dc_curv_stall_exited", False))
        # 有界约束 KKT 驻点核验：扣除紧贴 voltage_floor 下界或 voltage_max 上界且指向墙外的有效约束分量后，
        # 若全部核心电压归一化梯度均满足容差，确认已收敛至有界约束最优解
        if (
            (not converged)
            and (not dc_bdr_was_inexact)
            and (not dc_curv_was_exited)
            and iteration >= 3
            and np.isfinite(objective)
            and max_correction <= 2e-2
            and not _dc_state_out_of_bounds(x)
        ):
            if (not final_quantities_current) or H is None:
                H = self.jacobian_sparse(x, measurement_plan_tables)
                normal_operand = None
                gain = None
            if H is not None and H.shape[0] == residual.size and weight.size == residual.size:
                from secore.se_math import _row_weighted_sparse_matrix as _rw_sp_dc_fin

                w_fin_pos = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                sw_fin_pos = np.sqrt(w_fin_pos)
                r_fin_safe = np.where(w_fin_pos > 0.0, residual, 0.0)
                H_fin_sw = _rw_sp_dc_fin(H, sw_fin_pos)
                rhs_chk_orig = np.asarray(H_fin_sw.T @ (sw_fin_pos * r_fin_safe), dtype=np.float64).ravel()
                rhs_chk = rhs_chk_orig.copy()
                dg_chk = sparse_col_sq_sum(H, w_fin_pos)
                if rhs_chk.size == x.size and dg_chk.size == x.size and self.n_voltage > 0:
                    vc_chk = np.arange(0, self.n_voltage, dtype=np.int64)
                    v_lo_eff = self._effective_voltage_min()
                    v_pin_lo = vc_chk[(x[vc_chk] <= v_lo_eff + 1e-4) & (rhs_chk[vc_chk] < 0.0)]
                    v_pin_hi = vc_chk[(x[vc_chk] >= float(self.voltage_max) - 1e-4) & (rhs_chk[vc_chk] > 0.0)]
                    if v_pin_lo.size:
                        rhs_chk[v_pin_lo] = 0.0
                    if v_pin_hi.size:
                        rhs_chk[v_pin_hi] = 0.0
                    sv_chk = np.abs(rhs_chk[vc_chk]) / np.maximum(dg_chk[vc_chk], 1.0)
                    aux_g_ok = True
                    if self.n_voltage < rhs_chk.size:
                        aux_sv_chk = np.abs(rhs_chk[self.n_voltage :]) / np.maximum(dg_chk[self.n_voltage :], 1.0)
                        aux_g_ok = bool(float(np.max(aux_sv_chk)) <= max(5e-3, 5000.0 * self.tol))
                    if float(np.max(sv_chk)) <= max(1e-4, 100.0 * self.tol) and aux_g_ok:
                        if normal_operand is None and gain is None and H is not None:
                            normal_operand = H_fin_sw.T.tocsc()
                        try:
                            tan_ok_fin, _ = _verify_dc_tangent_kkt_converged(
                                x,
                                rhs_chk_orig,
                                normal_operand,
                                gain,
                                max(float(step_damping), float(force_lm_damping)),
                                step_tol_mul=500.0,
                                H_cur=H,
                                obj_val=objective,
                            )
                            if tan_ok_fin:
                                conv_tag_e[0] = True
                                converged = True
                        finally:
                            if box_pin_cache.get("solver") is not None:
                                try:
                                    box_pin_cache["solver"]._reset_pardiso()
                                except Exception:
                                    pass
                                box_pin_cache.clear()
        alm_was_skipped = False
        alm_did_update_x = False
        projection_check = None
        # 直流全有效母线基尔霍夫功率守恒逐行刚度均衡增广拉格朗日守恒流形投影（置于终末因子刷新之前，确保交付与投影终态严格一致的因子/gain）
        if converged and not dc_bdr_was_inexact:
            dc_tbl_alm = self._common_measurement_plan_table(measurement_plan_tables).table
            if dc_tbl_alm is not None and int(dc_tbl_alm.idx.size) == n_meas:
                dc_dt_alm = np.asarray(dc_tbl_alm.device_type_code, dtype=np.int16)
                dc_mt_alm = np.asarray(
                    getattr(dc_tbl_alm, "meas_type_code", np.zeros(n_meas, dtype=np.int16)),
                    dtype=np.int16,
                )
                dc_val_alm = np.asarray(dc_tbl_alm.valid, dtype=bool)
                dc_cons_alm = (dc_dt_alm == DEVICE_TYPE_DCPowerBalance) | (
                    (dc_dt_alm == DEVICE_TYPE_DCDCConverter) & (dc_mt_alm == MEAS_TYPE_P_LOSS_BALANCE)
                )
                _dc_hard_w = adaptive_hard_equality_weight(
                    weight,
                    dc_cons_alm,
                    dc_val_alm,
                    min_floor=1.0e4,
                    meas_ratio=5.0,
                )
                dc_zi_rows = select_tight_equality_rows(
                    dc_cons_alm & dc_val_alm,
                    weight,
                    min_hard_weight=_dc_hard_w,
                )
                if dc_zi_rows.size > 0:
                    best_dc_zi = float(np.max(np.abs(residual[dc_zi_rows])))
                    if np.isfinite(best_dc_zi) and best_dc_zi > 5.0e-5:
                        if _skip_terminal_alm:
                            alm_was_skipped = True
                        else:
                            v_lo_dc = self._effective_voltage_min()
                            v_hi_dc = float(self.voltage_max)

                            def _clip_dc_alm(_xb_d: np.ndarray, raw_d: np.ndarray) -> np.ndarray:
                                out_d = raw_d.copy()
                                if self.n_voltage > 0:
                                    out_d[: self.n_voltage] = np.clip(out_d[: self.n_voltage], v_lo_dc, v_hi_dc)
                                return out_d

                            def _eval_dc_alm(cand_d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                                ze_d = np.empty_like(z_est)
                                res_d = np.empty_like(residual)
                                self.evaluate(cand_d, measurement_plan_tables, out=ze_d)
                                self._measurement_residual(z, ze_d, measurement_plan_tables, out=res_d)
                                return ze_d, res_d

                            _dc_alm_jac_called = [False]

                            def _jac_dc_alm(xv: np.ndarray):
                                # 隔离共享 CSR 缓冲 data，避免 ALM 内部试算未采纳时覆写外层复用 H.data
                                _dc_alm_jac_called[0] = True
                                H_alm_d = self.jacobian_sparse(xv, measurement_plan_tables)
                                return clone_csr_data_shallow(H_alm_d) if is_sparse_matrix(H_alm_d) else H_alm_d

                            projection_check = ElectricProjectionCheck()
                            x_dp, ze_dp, res_dp, did_dp, _ = run_equilibrated_alm_manifold_projection(
                                x,
                                z_est,
                                residual,
                                weight,
                                dc_zi_rows,
                                evaluate_fn=_eval_dc_alm,
                                jacobian_fn=_jac_dc_alm,
                                electric_check=projection_check,
                                clip_bounds_fn=_clip_dc_alm,
                                valid_state_fn=lambda xv: not _dc_state_out_of_bounds(xv),
                                tol_eq=1.0e-5,
                                gamma=1.0e3,
                                max_outer=4,
                                max_inner=3,
                            )
                            if did_dp:
                                x = x_dp
                                z_est[:] = ze_dp
                                residual[:] = res_dp
                                objective = self._weighted_objective(weight, residual)
                                gain = None
                                final_quantities_current = False
                                alm_did_update_x = True
                                wb_solver = None
                            elif _dc_alm_jac_called[0]:
                                # 仅在 ALM 实际调用过 _jacobian_builder 时才强制终末刷新防止共享 CSR 污染
                                final_quantities_current = False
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
                # 跨轮持久锚点低秩 Woodbury：精确收敛且位移受控时延迟 CHOLMOD 数值分解，
                # 保留锚点 CHOLMOD 因子原封不动，并对外交付低秩 WoodburyRemovalSolver 供增量删行筛查复用。
                gain = None
                factor_deferred = True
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
            # 精确因子收敛或 Woodbury 低秩延迟分解收敛均严格保满秩，直接构造零成本满秩证书；
            # 中间 BDR 试算显式传 _defer_observability=True 时跳过全量 SVD，由下游与终轮封装兜底。
            if (
                converged
                and (
                    (
                        final_quantities_current
                        and not factor_deferred
                        and aat_solver is not None
                        and aat_solver.last_cholmod_factor is not None
                    )
                    or (factor_deferred and wb_solver is not None)
                )
            ):
                observability = build_fast_full_rank_observability(
                    self,
                    effective_n_meas=effective_n_meas,
                    measurement_table=self._common_measurement_plan_table(measurement_plan_tables).table,
                    use_targeted_pseudo_count=(measurements is None),
                )
            elif not _defer_observability:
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
            measurements=(),
            observability=observability,
            measurement_plan_tables=measurement_plan_tables,
            measurement_table=result_table,
            coarse_stopped=dc_bdr_was_inexact,
            last_undamped_spd_failed=last_undamped_spd_failed,
            factor_deferred=factor_deferred,
            step_damping=step_damping,
            force_lm_damping=force_lm_damping,
            curvature_damping_active=curvature_damping_active,
            projection_check=projection_check,
            alm_was_skipped=alm_was_skipped,
            alm_did_update_x=alm_did_update_x,
            iter_capped=bool(dc_bdr_was_inexact or (_max_iter_cap is not None and not converged and iteration >= eff_dc_max_iter)),
            curv_stall_exited=dc_curv_stall_exited,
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
            est_res_out.converged
            and not bool(_allow_bdr_coarse_stop)
            and not bool(self._in_dc_ghost_escape)
            and not bool(self._suppress_dc_ghost_escape)
        ):
            est_res_out = self._try_dc_ghost_branch_escape(
                est_res_out,
                measurement_plan_tables=measurement_plan_tables,
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                weight_override=_weight_override,
                value_override=_value_override,
            )
        return est_res_out

    def _build_dc_ghost_branch_escape_state(
        self,
        x_sub: np.ndarray,
        *,
        H_mat=None,
        col_offset: int = 0,
        result_table: Optional[MeasurementTable] = None,
        weight_override: Optional[np.ndarray] = None,
        value_override: Optional[np.ndarray] = None,
        anom_mode: str = "both",
    ) -> Optional[Tuple[np.ndarray, List[int], float, float]]:
        """构造直流子网双侧贴盒界幽灵分岔（V<=0.35 / V>=1.65）的上分支复位种子（纯 DC 与交直流共享）。"""
        if self.n_nodes <= 0 or self.n_voltage <= 0 or x_sub.size < self.n_state:
            return None
        v_cur = np.asarray(self._unpack_state(x_sub)[0], dtype=np.float64)
        if v_cur.size != int(self.n_nodes) or not np.all(np.isfinite(v_cur)):
            return None
        v_lo_box = float(self._effective_voltage_min())
        v_hi_box = float(self.voltage_max)
        low_v_thr = max(v_lo_box + 0.12, 0.35)
        high_v_thr = min(v_hi_box - 0.12, 1.65)
        low_mask = v_cur <= low_v_thr
        high_mask = v_cur >= high_v_thr
        if anom_mode == "low_only":
            anom_mask = low_mask
        elif anom_mode == "high_only":
            anom_mask = high_mask
        else:
            anom_mask = low_mask | high_mask
        anom_nodes = np.flatnonzero(anom_mask)
        if anom_nodes.size == 0:
            return None

        v_node_to_col = np.asarray(self.voltage_col, dtype=np.int64)
        if v_node_to_col.size != int(self.n_nodes):
            return None

        # 排除受强极端电压实测（w>=1.0 且 z<0.72 / z>1.40）显式支撑的真实异常节点
        measured_extreme: Set[int] = set()
        if H_mat is not None and result_table is not None:
            H_csc = H_mat if getattr(H_mat, "format", None) == "csc" else (H_mat.tocsc() if issparse(H_mat) else csc_matrix(H_mat))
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
            v_types = (MEAS_TYPE_V, MEAS_TYPE_V_GEN, MEAS_TYPE_V_LOAD, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO)
            for u in anom_nodes.tolist():
                vc = int(v_node_to_col[u])
                if vc < 0:
                    continue
                gcol = int(col_offset) + vc
                if 0 <= gcol < H_csc.shape[1]:
                    is_low_u = bool(low_mask[u])
                    rows_vc = H_csc.indices[H_csc.indptr[gcol] : H_csc.indptr[gcol + 1]]
                    for r_i in rows_vc:
                        r_i = int(r_i)
                        if (
                            0 <= r_i < mt_codes.size
                            and int(mt_codes[r_i]) in v_types
                            and float(w_arr[r_i]) >= 1.0
                            and np.isfinite(float(z_arr[r_i]))
                            and ((is_low_u and float(z_arr[r_i]) < 0.72) or ((not is_low_u) and float(z_arr[r_i]) > 1.40))
                        ):
                            measured_extreme.add(int(u))
                            break

        # 按零阻抗合并分量分组
        comp_by_pos = np.asarray(getattr(self, "zero_tie_component_by_pos", ()), dtype=np.int64)
        comp_offsets = np.asarray(getattr(self, "zero_tie_component_offsets", ()), dtype=np.int64)
        comp_indices = np.asarray(getattr(self, "zero_tie_component_indices", ()), dtype=np.int64)
        has_comp = comp_by_pos.size == int(self.n_nodes) and comp_offsets.size >= 2

        def _dc_comp_members(u_i: int) -> List[int]:
            if has_comp:
                cid = int(comp_by_pos[u_i])
                if 0 <= cid + 1 < comp_offsets.size:
                    s0, s1 = int(comp_offsets[cid]), int(comp_offsets[cid + 1])
                    if s1 - s0 > 1:
                        return [int(m) for m in comp_indices[s0:s1].tolist()]
            return [int(u_i)]

        seen_nodes: Set[int] = set()
        cand_groups: List[List[int]] = []
        for u in anom_nodes.tolist():
            u_i = int(u)
            if u_i in seen_nodes or int(v_node_to_col[u_i]) < 0:
                continue
            mems = _dc_comp_members(u_i)
            seen_nodes.update(mems)
            if any(m in measured_extreme for m in mems):
                continue
            cand_groups.append(mems)
        if not cand_groups:
            return None

        # 构建直流电导邻接表（支路 + 零阻支路/开关）
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(int(self.n_nodes))]
        bi = np.asarray(getattr(self, "_branch_i_pos", ()), dtype=np.int64)
        bj = np.asarray(getattr(self, "_branch_j_pos", ()), dtype=np.int64)
        br = np.asarray(getattr(self, "_branch_r", ()), dtype=np.float64)
        for k_e in range(int(bi.size)):
            u_e, v_e = int(bi[k_e]), int(bj[k_e])
            if 0 <= u_e < self.n_nodes and 0 <= v_e < self.n_nodes and u_e != v_e:
                rv = abs(float(br[k_e])) if k_e < br.size else 1.0
                g_e = 1.0 / max(rv, 1.0e-4) if np.isfinite(rv) else 1.0
                adj[u_e].append((v_e, g_e))
                adj[v_e].append((u_e, g_e))
        for ei_attr, ej_attr in (("_break_i_pos", "_break_j_pos"), ("_zero_branch_i_pos", "_zero_branch_j_pos")):
            ai = np.asarray(getattr(self, ei_attr, ()), dtype=np.int64)
            aj = np.asarray(getattr(self, ej_attr, ()), dtype=np.int64)
            for k_e in range(min(int(ai.size), int(aj.size))):
                u_e, v_e = int(ai[k_e]), int(aj[k_e])
                if 0 <= u_e < self.n_nodes and 0 <= v_e < self.n_nodes and u_e != v_e:
                    adj[u_e].append((v_e, 100.0))
                    adj[v_e].append((u_e, 100.0))

        v_work = v_cur.copy()
        flipped_nodes: List[int] = []
        remaining = list(cand_groups)
        for _ in range(3):
            next_rem: List[List[int]] = []
            progressed = False
            for mems in remaining:
                mem_set = set(mems)
                w_sum = 0.0
                v_acc = 0.0
                for u in mems:
                    for nb, g_e in adj[u]:
                        if nb in mem_set or not np.isfinite(v_work[nb]) or not (0.70 <= v_work[nb] <= 1.30):
                            continue
                        w_sum += g_e
                        v_acc += g_e * float(v_work[nb])
                if w_sum > 0.0:
                    v_new = float(np.clip(v_acc / w_sum, 0.90, 1.15))
                    for m in mems:
                        v_work[m] = v_new
                        flipped_nodes.append(m)
                    progressed = True
                else:
                    next_rem.append(mems)
            remaining = next_rem
            if not progressed or not remaining:
                break

        # 独立全塌陷低压直流孤岛（如多端 HVDC 全部直流母线落入 0.10 pu 下分支）整体抬升至 1.0 pu
        if remaining:
            for mems in remaining:
                if all(bool(low_mask[m]) for m in mems):
                    for m in mems:
                        v_work[m] = 1.0
                        flipped_nodes.append(m)

        if not flipped_nodes:
            return None

        x_flip = np.asarray(x_sub, dtype=np.float64).copy()
        for m in flipped_nodes:
            vc = int(v_node_to_col[m])
            if 0 <= vc < self.n_voltage:
                x_flip[vc] = float(v_work[m])
        return x_flip, flipped_nodes, float(low_v_thr), float(high_v_thr)

    def _try_dc_ghost_branch_escape(
        self,
        est_res: EstimateResult,
        *,
        measurement_plan_tables,
        verbose: bool = False,
        final_diagnostics: bool = True,
        weight_override: Optional[np.ndarray] = None,
        value_override: Optional[np.ndarray] = None,
    ) -> EstimateResult:
        """对纯直流已收敛解执行双侧贴盒界幽灵分岔上分支逃逸，严格事务验收否则 100% 原子回滚。"""
        if (
            est_res is None
            or not bool(est_res.converged)
            or est_res.x is None
            or not np.isfinite(float(est_res.objective))
        ):
            return est_res
        res_tbl = self._common_measurement_plan_table(measurement_plan_tables).table
        H_eff = est_res.H
        if H_eff is None and measurement_plan_tables is not None:
            try:
                H_eff = self.jacobian_sparse(est_res.x, measurement_plan_tables)
            except Exception:
                H_eff = None
        built = self._build_dc_ghost_branch_escape_state(
            est_res.x,
            H_mat=H_eff,
            result_table=res_tbl,
            weight_override=weight_override,
            value_override=value_override,
            anom_mode="both",
        )
        if built is None:
            return est_res
        v_cur_gh = np.asarray(self._unpack_state(est_res.x)[0], dtype=np.float64)
        candidates = [built]
        if bool(np.any(v_cur_gh[built[1]] <= built[2])) and bool(np.any(v_cur_gh[built[1]] >= built[3])):
            built_low = self._build_dc_ghost_branch_escape_state(
                est_res.x,
                H_mat=H_eff,
                result_table=res_tbl,
                weight_override=weight_override,
                value_override=value_override,
                anom_mode="low_only",
            )
            if built_low is not None:
                candidates.append(built_low)

        snap_gh = snapshot_electric_bdr_runtime(self)
        accepted_gh = False
        self._in_dc_ghost_escape = True
        try:
            old_obj = float(est_res.objective)
            obj_drop_min = max(1.0e-5, 1.0e-6 * abs(old_obj))
            for cand_i, (x_flip, flipped_nodes, low_v_thr, high_v_thr) in enumerate(candidates):
                if cand_i > 0:
                    restore_electric_bdr_runtime(self, snap_gh, invalidate_factors=False)
                try:
                    flip_res = self.estimate(
                        measurements=measurement_plan_tables,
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
                    v_after = np.asarray(self._unpack_state(flip_res.x)[0], dtype=np.float64)
                    vf_sel = v_after[flipped_nodes]
                    v_old_sel = v_cur_gh[flipped_nodes]
                    strictly_better = flip_obj < old_obj - obj_drop_min
                    iso_upper_equiv = (
                        bool(np.all(v_old_sel <= 0.72))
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
            self._in_dc_ghost_escape = False
            if not accepted_gh:
                restore_electric_bdr_runtime(self, snap_gh, invalidate_factors=False)

    def _apply_dc_terminal_projection(
        self,
        cur_res: EstimateResult,
        plan_tables,
        weight_vec: np.ndarray,
        value_override: Optional[np.ndarray] = None,
    ) -> EstimateResult:
        """独立作用于直流已收敛解的基尔霍夫功率守恒流形投影算子（保持原 converged 与迭代步数不丢失）。"""
        if cur_res is None or cur_res.x is None or cur_res.x.size != self.n_state or not np.all(np.isfinite(cur_res.x)):
            return cur_res
        tbl = self._common_measurement_plan_table(plan_tables).table
        if tbl is None or int(tbl.idx.size) != weight_vec.size:
            cur_res._alm_skipped = False
            return cur_res
        dt_arr = np.asarray(tbl.device_type_code, dtype=np.int16)
        mt_arr_alm = np.asarray(tbl.meas_type_code, dtype=np.int16)
        val_arr = np.asarray(tbl.valid, dtype=bool)
        _dc_def_cons = (dt_arr == DEVICE_TYPE_DCPowerBalance) | (mt_arr_alm == MEAS_TYPE_P_LOSS_BALANCE)
        _dc_def_hard_w = adaptive_hard_equality_weight(
            weight_vec,
            _dc_def_cons,
            val_arr,
            min_floor=1.0e4,
            meas_ratio=5.0,
        )
        eq_rows = select_tight_equality_rows(
            _dc_def_cons & val_arr,
            weight_vec,
            min_hard_weight=_dc_def_hard_w,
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

        def _valid_dc(xv: np.ndarray) -> bool:
            if not np.all(np.isfinite(xv)):
                return False
            if self.n_voltage > 0:
                vp = xv[: self.n_voltage]
                if float(np.min(vp)) < v_lo or float(np.max(vp)) > v_hi:
                    return False
            return True

        def _clip_dc(_xb: np.ndarray, raw_d: np.ndarray) -> np.ndarray:
            out_d = raw_d.copy()
            if self.n_voltage > 0:
                out_d[: self.n_voltage] = np.clip(out_d[: self.n_voltage], v_lo, v_hi)
            return out_d

        def _eval_dc(cand_d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ze_d = np.empty(z_vec.size, dtype=np.float64)
            r_d = np.empty(z_vec.size, dtype=np.float64)
            self.evaluate(cand_d, plan_tables, out=ze_d)
            self._measurement_residual(z_vec, ze_d, plan_tables, out=r_d)
            return ze_d, r_d

        def _res_dc(zv: np.ndarray, zev: np.ndarray) -> np.ndarray:
            out_r = np.empty(zv.size, dtype=np.float64)
            self._measurement_residual(zv, zev, plan_tables, out=out_r)
            return out_r

        return run_electric_terminal_alm_projection(
            self,
            cur_res,
            weight_vec=weight_vec,
            eq_rows=eq_rows,
            z_vec=z_vec,
            evaluate_and_residual_fn=_eval_dc,
            residual_from_z_est_fn=_res_dc,
            jacobian_fn=lambda xv: (
                clone_csr_data_shallow(h_alm) if is_sparse_matrix(h_alm := self.jacobian_sparse(xv, plan_tables)) else h_alm
            ),
            clip_bounds_fn=_clip_dc,
            valid_state_fn=_valid_dc,
            weighted_objective_fn=self._weighted_objective,
            tol_eq=1.0e-5,
            gamma=1.0e3,
            max_outer=4,
            max_inner=3,
            cholmod_key_by_H=False,
        )

    def _apply_dc_potential_to_flow_envelope(
        self,
        per_row_thr: Optional[np.ndarray],
        eff_threshold: float,
        measurement_table: Optional[MeasurementTable],
        *,
        state_x: Optional[np.ndarray],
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
        """纯 DC 欧姆势-流方差传播包络校准：抑制高直流电压噪声经低阻支路诱导的轻载功率/电流 FP。

        数学原理：
        当 DCNode 电压背景噪声显著超标（``dv_bg_scale > 1.50``）时，端点电压抖动经低阻直流支路
        电导 ``G_e = 1 / R_e`` 向正常轻载支路功率/电流测点诱导出量级为
        ``σ_{P,ind,e} = max(|V_i|, |V_j|, 0.5) * G_e * sqrt(2) * σ_{V,dc}``（电流为 ``G_e * sqrt(2) * σ_{V,dc}``）
        的物理表观残差。仅启用轻载诱导保护（``beta_light = 0.45, beta_same_sign = 0.0``），
        在无噪与常规 1σ 小噪下严格休眠，且对同号倍增、爆冲及反号真粗差零掩蔽。
        """
        n_rows = int(normalized.size)
        if (
            n_rows <= 0
            or float(eff_threshold) <= 0.0
            or measurement_table is None
            or z_values is None
            or z_est is None
            or int(np.asarray(z_values).size) != n_rows
            or int(np.asarray(z_est).size) != n_rows
            or getattr(measurement_table, "device_type_code", None) is None
            or getattr(measurement_table, "meas_type_code", None) is None
            or getattr(measurement_table, "device_pos", None) is None
            or int(np.asarray(measurement_table.device_pos).size) != n_rows
            or not hasattr(self, "_branch_plan_inv_r")
            or not hasattr(self, "_branch_plan_i_col")
            or not hasattr(self, "_branch_plan_j_col")
        ):
            return per_row_thr
        dt_env = np.asarray(measurement_table.device_type_code, dtype=np.int16)
        mt_env = np.asarray(measurement_table.meas_type_code, dtype=np.int16)
        dp_env = np.asarray(measurement_table.device_pos, dtype=np.int64)
        not_prot = (~protected_mask) if (protected_mask is not None and protected_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        not_crit = (~critical_mask) if (critical_mask is not None and critical_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        act_m = np.asarray(active_mask, dtype=bool) if (active_mask is not None and active_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        elig_m = act_m & not_prot & not_crit

        dc_v_m = (
            (dt_env == int(DEVICE_TYPE_DCNode))
            & np.isin(mt_env, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
            & (weights > 0.5)
            & elig_m
        )
        if int(np.count_nonzero(dc_v_m)) < 8:
            return per_row_thr
        dc_v_pos = dc_v_m & (normalized > 2.5e-2)
        dc_v_use = dc_v_pos if int(np.count_nonzero(dc_v_pos)) >= 8 else dc_v_m
        norm_dv = np.asarray(normalized[dc_v_use], dtype=np.float64)
        if leverage is not None and int(np.asarray(leverage).size) == n_rows:
            s_dv = np.clip(
                1.0 - weights[dc_v_use] * np.maximum(np.asarray(leverage, dtype=np.float64)[dc_v_use], 0.0),
                0.0,
                1.0,
            )
            eta_dv = np.sqrt(s_dv / np.maximum(0.98 * s_dv + 0.02, 1.0e-12))
            norm_dv = norm_dv / np.maximum(eta_dv, 0.25)
        dv_bg_scale = float(robust_half_normal_scale(norm_dv))
        sigma_v_dc = float(robust_half_normal_scale(np.abs(np.asarray(residual, dtype=np.float64)[dc_v_use])))
        n_dv_use = int(norm_dv.size)
        bdr_mem = self._bdr_bucket_scale_memory
        dv_bg_scale = apply_falsifiable_scale_memory(
            bdr_mem,
            -51301,
            dv_bg_scale,
            n_dv_use,
            update_scale_memory=False,
            min_store_gate=1.50,
            max_store_val=5000.0,
        )
        sigma_v_dc = apply_falsifiable_scale_memory(
            bdr_mem,
            -51302,
            sigma_v_dc,
            n_dv_use,
            update_scale_memory=False,
            min_store_gate=1.0e-4,
            max_store_val=100.0,
        )
        eff_dv_scale = max(dv_bg_scale, sigma_v_dc / 0.010)
        if not (eff_dv_scale > 1.50 and np.isfinite(sigma_v_dc) and sigma_v_dc > 1.0e-4):
            return per_row_thr
        if bdr_mem is not None and update_scale_memory:
            apply_falsifiable_scale_memory(
                bdr_mem, -51301, dv_bg_scale, n_dv_use, update_scale_memory=True, min_store_gate=0.0, max_store_val=5000.0
            )
            apply_falsifiable_scale_memory(
                bdr_mem, -51302, sigma_v_dc, n_dv_use, update_scale_memory=True, min_store_gate=0.0, max_store_val=100.0
            )

        dc_br_rows = np.flatnonzero(
            (dt_env == int(DEVICE_TYPE_DCBranch))
            & np.isin(
                mt_env,
                (int(MEAS_TYPE_P_FROM), int(MEAS_TYPE_P_TO), int(MEAS_TYPE_I_FROM), int(MEAS_TYPE_I_TO)),
            )
            & (weights > 0.0)
            & elig_m
        )
        if dc_br_rows.size <= 0:
            return per_row_thr
        inv_r_dc = np.asarray(self._branch_plan_inv_r, dtype=np.float64)
        ci_arr = np.asarray(self._branch_plan_i_col, dtype=np.intp)
        cj_arr = np.asarray(self._branch_plan_j_col, dtype=np.intp)
        bpos = dp_env[dc_br_rows]
        ok_b = (bpos >= 0) & (bpos < inv_r_dc.size)
        if not np.any(ok_b):
            return per_row_thr
        dc_br_rows = dc_br_rows[ok_b]
        bpos = bpos[ok_b]
        mt_b = mt_env[dc_br_rows]
        is_curr_b = (mt_b == int(MEAS_TYPE_I_FROM)) | (mt_b == int(MEAS_TYPE_I_TO))
        if state_x is not None and int(np.asarray(state_x).size) > 0:
            x_arr = np.asarray(state_x, dtype=np.float64)
            ci_b = ci_arr[bpos]
            cj_b = cj_arr[bpos]
            vi_b = np.where((ci_b >= 0) & (ci_b < x_arr.size), x_arr[np.clip(ci_b, 0, x_arr.size - 1)], 1.0)
            vj_b = np.where((cj_b >= 0) & (cj_b < x_arr.size), x_arr[np.clip(cj_b, 0, x_arr.size - 1)], 1.0)
            v_ref_b = np.maximum(np.maximum(np.abs(vi_b), np.abs(vj_b)), 0.5)
        else:
            v_ref_b = np.ones(bpos.size, dtype=np.float64)
        scale_b = np.where(is_curr_b, 1.0, v_ref_b)
        sig_ind = scale_b * inv_r_dc[bpos] * float(np.sqrt(2.0)) * sigma_v_dc
        return apply_potential_to_rate_noise_envelope(
            per_row_thr,
            float(eff_threshold),
            n_rows,
            rate_rows=dc_br_rows,
            induced_1sigma=sig_ind,
            weights=weights,
            z_values=np.asarray(z_values, dtype=np.float64),
            z_est=np.asarray(z_est, dtype=np.float64),
            leverage=leverage,
            pot_bg_scale=eff_dv_scale,
            beta_light=0.45,
            beta_same_sign=0.0,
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
        n_base = int(base_weights.size)
        n_real_meas = int(np.count_nonzero((~base_is_pseudo) & (base_weights > 0.0)))
        base_elec_groups = build_electric_measurement_group_ids(
            base_table,
            VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
            min_rows=1,
        )
        base_elec_device_ids = build_measurement_device_ids(base_table)
        threshold, _ = compute_adaptive_bad_threshold(
            base_threshold,
            n_real_meas if n_real_meas > 0 else n_base,
        )
        cur_row_thr: Optional[np.ndarray] = None
        cur_row_thr_key: Optional[Tuple[int, int, float, int]] = None
        cur_row_thr_epoch: int = 0
        demoted_pseudo_rows_dc: Set[int] = set()
        self._last_unmasked_pseudo_rows = set()

        def _extract_dc_factor(res_obj: Optional[EstimateResult]):
            return extract_electric_bdr_factor(self, res_obj)

        def _current_fast_row_thr(res_obj: EstimateResult, w_cur: np.ndarray, act_cur: np.ndarray) -> Optional[np.ndarray]:
            nonlocal cur_row_thr, cur_row_thr_key
            if res_obj.residual is not None and res_obj.residual.size:
                _r_abs_sum_d = float(np.sum(np.abs(res_obj.residual)))
                res_hash = int(_r_abs_sum_d * 1e6) if math.isfinite(_r_abs_sum_d) else 0
            else:
                res_hash = 0
            thr_key = (obj_id_key(res_obj), int(np.count_nonzero(act_cur)), float(np.sum(w_cur)), (cur_row_thr_epoch << 20) ^ (res_hash & 0xFFFFF))
            if cur_row_thr is not None and cur_row_thr_key == thr_key:
                return cur_row_thr
            r_thr, fast_norm_dc, fast_lev_dc, fast_crit_dc, z_vals_fast_dc, z_est_thr_fast_dc = (
                compute_electric_fast_row_thresholds(
                    res_obj,
                    w_cur,
                    act_cur,
                    n_base=n_base,
                    base_threshold=base_threshold,
                    base_is_pseudo=base_is_pseudo,
                    group_ids=base_elec_groups,
                    z_values=None,
                    bucket_scale_memory=self._bdr_bucket_scale_memory,
                )
            )
            if r_thr is None:
                cur_row_thr = None
                cur_row_thr_key = thr_key
                return None
            r_thr = self._apply_dc_potential_to_flow_envelope(
                r_thr,
                float(threshold),
                base_table,
                state_x=res_obj.x,
                residual=res_obj.residual,
                normalized=fast_norm_dc,
                weights=w_cur,
                z_values=z_vals_fast_dc,
                z_est=z_est_thr_fast_dc,
                leverage=fast_lev_dc,
                protected_mask=base_is_pseudo,
                critical_mask=fast_crit_dc,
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
        fast_final_verify = bool(self._bad_data_fast_final_verify)
        x0 = self.initial_state()
        initial_obs = (
            self.observability_result
            if (
                self.observability_result is not None
                and int(getattr(self.observability_result, "measurement_count", -1)) == n_base
                and self._measurement_plan_tables_are_active(base_plan_tables)
            )
            else None
        )
        init_aat_solver = (
            CholmodAAtNormalEquationSolver(
                assume_fixed_pattern=True,
                ordering_method="auto",
                multi_solve=True,
                two_level_factorization=True,
            )
            if (self._aat_normal_solver_enabled() and max_remove > 0)
            else None
        )
        init_dc_profile = SEScaleProfile.for_problem(self.n_state, n_base, multi_solve=(max_remove > 0))
        init_dc_iter_cap = (
            init_dc_profile.resolve_iter_cap(init_dc_profile.bdr_init_iter_cap, int(self.max_iter))
            if max_remove > 0
            else None
        )
        result = self.estimate(
            base_plan_tables,
            x0=x0,
            verbose=verbose,
            observability=initial_obs,
            _shared_aat_solver=init_aat_solver,
            _skip_terminal_alm=(max_remove > 0),
            _max_iter_cap=init_dc_iter_cap,
        )
        # 严重污染热启动（flat_start=False）首轮未收敛时，立即在原始全量测集上试探 1 次平启动，
        # 避免陷入错误局部盆地后在 BDR 中耗尽配额误删健康量测
        if (not self.flat_start) and (not result.converged):
            _snap_fi_dc = snapshot_electric_bdr_runtime(self)
            x_flat_init = self.initial_state(flat=True)
            try:
                flat_init_res = self.estimate(
                    base_plan_tables,
                    x0=x_flat_init,
                    verbose=verbose,
                    observability=initial_obs,
                    _shared_aat_solver=None,
                    _skip_terminal_alm=(max_remove > 0),
                    _max_iter_cap=init_dc_iter_cap,
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _snap_fi_dc, invalidate_factors=True)
                raise
            prev_obj_i = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj_i = float(flat_init_res.objective) if np.isfinite(flat_init_res.objective) else float("inf")
            if flat_init_res.converged or (np.isfinite(flat_obj_i) and flat_obj_i < 0.5 * prev_obj_i):
                result = flat_init_res
                x0 = x_flat_init.copy()
            else:
                restore_electric_bdr_runtime(self, _snap_fi_dc)
        huber_warmup_items: Optional[List[BadDataItem]] = None
        init_rt_dc = self._last_estimate_aat_runtime
        hub_solver_dc = (
            init_rt_dc[0]
            if (isinstance(init_rt_dc, tuple) and len(init_rt_dc) == 2 and init_rt_dc[0] is not None)
            else init_aat_solver
        )
        hub_plan_dc = init_rt_dc[1] if (isinstance(init_rt_dc, tuple) and len(init_rt_dc) == 2) else None
        base_z_dc_w = np.asarray(base_table.value, dtype=np.float64)
        result, x0, huber_warmup_items = run_initial_robust_warmup_stage(
            result,
            x0,
            evaluate_fn=lambda xv, out_z: self.evaluate(xv, base_plan_tables, out=out_z),
            residual_fn=lambda ze, out_r: self._measurement_residual(base_z_dc_w, ze, base_plan_tables, out=out_r),
            jacobian_fn=lambda xv: self.jacobian_sparse(xv, base_plan_tables),
            estimate_warm_fn=lambda x_seed: self.estimate(
                base_plan_tables,
                x0=x_seed,
                verbose=verbose,
                observability=initial_obs,
                _shared_aat_solver=None,
                _skip_terminal_alm=True,
                _max_iter_cap=init_dc_iter_cap,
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
            base_z=base_z_dc_w,
            group_ids=base_elec_groups,
            v_cols=np.arange(0, self.n_voltage, dtype=np.intp),
            a_cols=None,
            v_min=float(self._effective_voltage_min()),
            v_max=float(self.voltage_max),
            threshold=float(threshold),
            base_threshold=float(base_threshold),
            max_iter=int(self.max_iter),
            n_state=int(self.n_state),
            max_remove=int(max_remove),
            severe_init_state=False,
            allow_coarse_skip=False,
            allow_partial_oob_usable=False,
            shared_aat_solver=hub_solver_dc,
            shared_aat_plan=hub_plan_dc,
            invalidate_factor_fn=self._invalidate_estimate_factor_caches,
            continue_healthy_fn=lambda x_cont: self.estimate(
                base_plan_tables,
                x0=x_cont,
                verbose=verbose,
                observability=initial_obs,
                _shared_aat_solver=None,
                _skip_terminal_alm=True,
                _max_iter_cap=init_dc_profile.resolve_iter_cap(init_dc_profile.bdr_rescue_iter_cap, int(self.max_iter)),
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
            init_iter_cap=init_dc_iter_cap,
            estimator=self,
        )
        shared_runtime = self._last_estimate_aat_runtime
        shared_aat_solver = shared_runtime[0] if isinstance(shared_runtime, tuple) and len(shared_runtime) == 2 else None
        shared_aat_plan = shared_runtime[1] if isinstance(shared_runtime, tuple) and len(shared_runtime) == 2 else None
        rm_profile = SEScaleProfile.for_problem(
            self.n_state,
            n_base,
            int(result.H.nnz) if is_sparse_matrix(result.H) else 0,
            multi_solve=True,
        )
        wb_max_rank = rm_profile.woodbury_max_rank

        cur_factor = _extract_dc_factor(result)
        # 跨轮持久锚点：托管于公共 WoodburyAnchorState，消除手工 nonlocal 同步与回滚遗漏。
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
                extract_factor_fn=_extract_dc_factor,
                key_by_H=False,
            )
            return ok_ref

        need_slice_finalize = False
        cur_leverage = None
        normalized = None
        full_normalized_valid = False

        def _ensure_dc_exact_result(*, iter_cap: Optional[int] = None, skip_alm: bool = False) -> bool:
            nonlocal result, cur_factor, cur_leverage, full_normalized_valid, normalized
            if bool(getattr(result, "_robust_reweighted_converged", False)):
                return False
            if not (
                getattr(result, "_iter_capped", False)
                or getattr(result, "_coarse_stopped", False)
                or getattr(result, "_curv_stall_exited", False)
                or ((not skip_alm) and getattr(result, "_alm_skipped", False))
            ):
                return False
            refined = self.estimate(
                base_plan_tables,
                x0=result.x,
                verbose=verbose,
                observability=(None if need_slice_finalize else initial_obs),
                _defer_observability=True,
                _weight_override=masked_weights if need_slice_finalize else None,
                _value_override=masked_values,
                _shared_aat_solver=shared_aat_solver,
                _shared_aat_plan=shared_aat_plan,
                _max_iter_cap=iter_cap,
                _skip_terminal_alm=bool(skip_alm),
                _allow_curvature_stall_handoff=False,
                _allow_bdr_coarse_stop=False,
            )
            if bool(result.converged) and not bool(refined.converged):
                return False
            result = refined
            cur_factor = _extract_dc_factor(result)
            cur_leverage = None
            normalized = None
            full_normalized_valid = False
            _reset_anchor(result, cur_factor, None)
            return True

        init_dc_scr = run_initial_electric_bad_data_screen(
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
            ensure_exact_on_coarse_empty_fn=lambda: (_ensure_dc_exact_result(skip_alm=True), result, cur_factor),
        )
        result = init_dc_scr["result"]
        cur_factor = init_dc_scr["cur_factor"]
        cur_leverage = init_dc_scr["cur_leverage"]
        bad_items = init_dc_scr["bad_items"]
        normalized = init_dc_scr["normalized"]
        full_normalized_valid = init_dc_scr["full_normalized_valid"]
        cur_row_thr = init_dc_scr["cur_row_thr"]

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

        def _run_dc_terminal_alm(cur_res: EstimateResult, cur_fac):
            if cur_res.converged:
                eff_w_dc = masked_weights if need_slice_finalize else base_weights
                need_alm = bool(getattr(cur_res, "_alm_skipped", False))
                if (not need_alm) and cur_res.residual is not None and int(cur_res.residual.size) == int(eff_w_dc.size):
                    dc_dt_a = np.asarray(base_table.device_type_code, dtype=np.int16)
                    dc_mt_a = np.asarray(base_table.meas_type_code, dtype=np.int16)
                    dc_zi_m = (
                        ((dc_dt_a == DEVICE_TYPE_DCPowerBalance) | (dc_mt_a == MEAS_TYPE_P_LOSS_BALANCE))
                        & (eff_w_dc > 1.0e4)
                        & active_mask
                    )
                    if np.any(dc_zi_m):
                        zi_r = np.abs(cur_res.residual[dc_zi_m])
                        if np.all(np.isfinite(zi_r)) and float(np.max(zi_r)) > 5.0e-5:
                            need_alm = True
                if need_alm:
                    cur_res = self._apply_dc_terminal_projection(
                        cur_res,
                        base_plan_tables,
                        eff_w_dc,
                        value_override=masked_values,
                    )
                    cur_fac = _extract_dc_factor(cur_res)
            return cur_res, cur_fac

        def _finalize_masked_result(
            cur_res: EstimateResult,
            cur_fac,
            norm_arr,
            *,
            run_terminal_alm: bool = True,
            rebind_estimator_caches: bool = True,
        ):
            def _slice_dc(keep_rows: np.ndarray):
                s_tables = self._slice_measurement_plan_tables(base_plan_tables, keep_rows)
                tbl_s = self._common_measurement_plan_table(s_tables).table
                if demoted_pseudo_rows_dc and tbl_s is not None and hasattr(tbl_s, "status_code") and tbl_s.status_code is not None:
                    st_s = np.asarray(tbl_s.status_code, dtype=np.int16).copy()
                    for k_pos, orig_r in enumerate(keep_rows.tolist()):
                        if int(orig_r) in demoted_pseudo_rows_dc:
                            st_s[k_pos] = MEAS_STATUS_PSEUDO
                    tbl_s.status_code = st_s
                return tbl_s, s_tables, ()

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
                slice_container_fn=_slice_dc,
                run_terminal_alm=run_terminal_alm,
                terminal_alm_fn=_run_dc_terminal_alm,
                sync_plan_tables_fn=None,
                cholmod_key_by_H=False,
                rebind_estimator_caches=rebind_estimator_caches,
            )

        last_dc_exact_checked_len = -1
        # 一次性构建固定参考电压母线（ref_voltages）的直接电压行分量映射：
        # 挂载在 ref_voltages 上的多条共线电压表计（如 DCNode V + DCDCConverter V_TO）在雅可比中为零行，
        # 若一好一坏导致对称残差被跨轮/同批双双删光，离开 BDR 后 _refit_after_reference_removal 会丢失参考电压致亏秩。
        ref_v_groups_dc = np.full(n_base, -1, dtype=np.int64)
        if getattr(self, "ref_voltages", None):
            _dc_act_tbl = self._common_measurement_plan_table(base_plan_tables)
            _dc_dp_a = np.asarray(getattr(_dc_act_tbl, "device_pos", ()), dtype=np.int64)
            _dc_dt_a = np.asarray(base_table.device_type_code, dtype=np.int16)
            _dc_mt_a = np.asarray(base_table.meas_type_code, dtype=np.int16)
            _dc_comp_by_pos = np.asarray(getattr(self, "zero_tie_component_by_pos", ()), dtype=np.int64)
            _dc_v_state = np.asarray(getattr(self, "node_voltage_state", ()), dtype=np.int64)
            if (
                _dc_dp_a.size == n_base
                and _dc_dt_a.size == n_base
                and _dc_mt_a.size == n_base
                and _dc_comp_by_pos.size == int(self.n_nodes)
                and _dc_v_state.size == int(self.n_nodes)
            ):
                _dc_v_node = np.full(n_base, -1, dtype=np.int64)
                _dc_ok_dp = _dc_dp_a >= 0

                def _assign_dc_v_nodes(mask_arr: np.ndarray, pos_map: np.ndarray) -> None:
                    if pos_map.size == 0 or not np.any(mask_arr):
                        return
                    idx_r = np.flatnonzero(mask_arr)
                    dp_r = _dc_dp_a[idx_r]
                    in_b = dp_r < pos_map.size
                    if np.any(in_b):
                        _dc_v_node[idx_r[in_b]] = pos_map[dp_r[in_b]]

                _assign_dc_v_nodes(
                    _dc_ok_dp & (_dc_dt_a == DEVICE_TYPE_DCNode) & (_dc_mt_a == MEAS_TYPE_V),
                    np.asarray(getattr(self, "_node_plan_node_pos", ()), dtype=np.int64),
                )
                _assign_dc_v_nodes(
                    _dc_ok_dp & (_dc_dt_a == DEVICE_TYPE_DCBranch) & (_dc_mt_a == MEAS_TYPE_V_FROM),
                    np.asarray(getattr(self, "_branch_i_pos", ()), dtype=np.int64),
                )
                _assign_dc_v_nodes(
                    _dc_ok_dp & (_dc_dt_a == DEVICE_TYPE_DCBranch) & (_dc_mt_a == MEAS_TYPE_V_TO),
                    np.asarray(getattr(self, "_branch_j_pos", ()), dtype=np.int64),
                )
                _assign_dc_v_nodes(
                    _dc_ok_dp & (_dc_dt_a == DEVICE_TYPE_DCGenerator) & (_dc_mt_a == MEAS_TYPE_V_GEN),
                    np.asarray(getattr(self, "_generator_pos", ()), dtype=np.int64),
                )
                _assign_dc_v_nodes(
                    _dc_ok_dp & (_dc_dt_a == DEVICE_TYPE_DCLoad) & (_dc_mt_a == MEAS_TYPE_V_LOAD),
                    np.asarray(getattr(self, "_load_pos", ()), dtype=np.int64),
                )
                for _dt_t, _ia_t, _ja_t in (
                    (DEVICE_TYPE_DCZeroBranch, getattr(self, "_zero_branch_i_pos", ()), getattr(self, "_zero_branch_j_pos", ())),
                    (DEVICE_TYPE_DCBreak, getattr(self, "_break_i_pos", ()), getattr(self, "_break_j_pos", ())),
                    (DEVICE_TYPE_DCDCConverter, getattr(self, "_dcdc_i_pos", ()), getattr(self, "_dcdc_j_pos", ())),
                ):
                    _assign_dc_v_nodes(
                        _dc_ok_dp & (_dc_dt_a == _dt_t) & (_dc_mt_a == MEAS_TYPE_V_FROM),
                        np.asarray(_ia_t, dtype=np.int64),
                    )
                    _assign_dc_v_nodes(
                        _dc_ok_dp & (_dc_dt_a == _dt_t) & (_dc_mt_a == MEAS_TYPE_V_TO),
                        np.asarray(_ja_t, dtype=np.int64),
                    )
                _has_n = (_dc_v_node >= 0) & (_dc_v_node < int(self.n_nodes))
                if np.any(_has_n):
                    _r_idx = np.flatnonzero(_has_n)
                    _n_idx = _dc_v_node[_r_idx]
                    _is_ref_n = _dc_v_state[_n_idx] < 0
                    if np.any(_is_ref_n):
                        ref_v_groups_dc[_r_idx[_is_ref_n]] = _dc_comp_by_pos[_n_idx[_is_ref_n]]
        _has_ref_v_groups_dc = bool(np.any(ref_v_groups_dc >= 0))

        def _dc_ref_v_active_count(ref_comp_id: int) -> int:
            if ref_comp_id < 0 or not _has_ref_v_groups_dc:
                return 0
            return int(np.count_nonzero(active_mask & (masked_weights > 0.0) & (ref_v_groups_dc == ref_comp_id)))

        def _break_dc_ref_voltage_ties(cand_list: List[BadDataItem]) -> List[BadDataItem]:
            """对同一固定参考电压母线上残差几乎相等的对称候选（如好表+坏表均分参考电压），优先把偏离标称 1.0 p.u. 更大的坏表排在前面。"""
            if not _has_ref_v_groups_dc or len(cand_list) < 2:
                return cand_list
            z_cur_dc = masked_values if masked_values is not None else np.asarray(base_table.value, dtype=np.float64)
            # 先按固定参考分量聚合同残差水平（相对差 <= 1e-3）的共线候选并按 |z - 1.0| 降序重排其槽位
            by_grp: Dict[int, List[int]] = {}
            for pos_i, it_c in enumerate(cand_list):
                rp_c = int(getattr(it_c, "row_pos", -1))
                if 0 <= rp_c < n_base and int(ref_v_groups_dc[rp_c]) >= 0:
                    by_grp.setdefault(int(ref_v_groups_dc[rp_c]), []).append(pos_i)
            out_list = list(cand_list)
            for grp_id, slot_indices in by_grp.items():
                if len(slot_indices) < 2:
                    continue
                items_g = [out_list[s] for s in slot_indices]
                rn_max_g = max(float(it.normalized_residual) for it in items_g)
                rn_min_g = min(float(it.normalized_residual) for it in items_g)
                if (rn_max_g - rn_min_g) <= max(1.0e-4, 1.0e-3 * max(abs(rn_max_g), 1.0)):
                    def _badness_key(it_k: BadDataItem) -> Tuple[float, float]:
                        rp_k = int(getattr(it_k, "row_pos", -1))
                        zv_k = float(z_cur_dc[rp_k]) if (0 <= rp_k < z_cur_dc.size and np.isfinite(z_cur_dc[rp_k])) else 1.0
                        return (-abs(zv_k - 1.0), -float(it_k.normalized_residual))

                    items_g.sort(key=_badness_key)
                    for s_i, it_sorted in zip(slot_indices, items_g):
                        out_list[s_i] = it_sorted
            return out_list

        round_idx = 0
        dynamic_batch_cap: Optional[int] = None
        batch_cooldown = 0
        batch_fail_streak = 0
        batch_ok_streak = 0
        unconverged_stall_rounds = 0
        unconverged_total_rounds = 0
        iter_capped_stall_rounds = 0
        consec_iter_capped_batch = 0
        unconv_exact_probe_used = 0
        unconv_exact_probe_failed = False
        clean_under_tiny_streak = 0
        rescue_rounds = 0
        min_unconv_obj_drop = max(4.0, 0.5 * float(threshold) * float(threshold))

        def _unconv_obj_improved(prev_v: float, cur_v: float) -> bool:
            return bool(
                np.isfinite(cur_v)
                and (cur_v < 0.995 * prev_v or (prev_v - cur_v) >= min_unconv_obj_drop)
            )

        def _removal_causes_singularity(trial_res: EstimateResult, prev_res: EstimateResult) -> bool:
            """判定直流坏数据剔除试探是否导致原问题结构或数值奇异。"""
            return check_electric_removal_singularity(
                trial_res,
                prev_res,
                n_state=self.n_state,
                n_base=n_base,
                active_mask=active_mask,
                masked_weights=masked_weights,
                check_coarse_stopped=False,
            )

        def _is_critical_leverage_row(row_pos: int) -> bool:
            if int(row_pos) in getattr(self, "_last_unmasked_pseudo_rows", ()):
                return False
            return is_critical_leverage_row(cur_leverage, masked_weights, row_pos)

        def _can_warm_start_from(res_obj: EstimateResult) -> bool:
            """仅当当前直流状态健康且无贴墙电压节点（即使已收敛）时才允许原样延续温启动或刷新锚点 x0。"""
            if not np.isfinite(float(res_obj.objective)):
                return False
            is_capped = bool(getattr(res_obj, "_iter_capped", False))
            if not res_obj.converged and not is_capped and not (float(res_obj.max_correction) < 1e-2):
                return False
            xv = res_obj.x
            if xv is None or xv.size == 0 or not np.all(np.isfinite(xv)):
                return False
            if self.n_voltage > 0:
                vp = xv[: self.n_voltage]
                if float(vp.min()) < float(self._effective_voltage_min()) + 0.03 or float(vp.max()) > float(self.voltage_max) - 0.03:
                    return False
            if xv.size > self.n_voltage:
                _dc_aux_lim = 1.0e3 if res_obj.converged else 200.0
                if float(np.max(np.abs(xv[self.n_voltage :]))) > _dc_aux_lim:
                    return False
            return True

        def _warm_start_x0(
            res_obj: EstimateResult,
            fallback_x0: np.ndarray,
            *,
            removed_rows: Optional[Sequence[int]] = None,
            H_csr=None,
        ) -> Tuple[np.ndarray, bool]:
            """构造直流删坏后重算初值：未收敛时全量复位贴墙节点跳出病态盆地；已收敛时仅局部复位与被删量测相邻的贴墙节点，避免反复打回远方无关活跃集。"""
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
            is_capped = bool(getattr(res_obj, "_iter_capped", False))
            if not res_obj.converged and not is_capped and not (float(res_obj.max_correction) < 1e-2):
                return fallback_x0, True
            clean_x: Optional[np.ndarray] = None
            has_retained_wall = False
            if self.n_voltage > 0:
                vp = xv[: self.n_voltage]
                pin_mask = (vp < float(self._effective_voltage_min()) + 0.03) | (vp > float(self.voltage_max) - 0.03)
                if np.any(pin_mask):
                    reset_mask = pin_mask
                    if res_obj.converged and removed_rows and H_csr is not None and is_sparse_matrix(H_csr):
                        touched = np.zeros(self.n_voltage, dtype=bool)
                        n_h_rows = int(H_csr.shape[0])
                        indptr_h = H_csr.indptr
                        indices_h = H_csr.indices
                        for rp in removed_rows:
                            r_i = int(rp)
                            if 0 <= r_i < n_h_rows:
                                cols_r = indices_h[indptr_h[r_i] : indptr_h[r_i + 1]]
                                cols_v = cols_r[cols_r < self.n_voltage]
                                if cols_v.size > 0:
                                    touched[cols_v] = True
                        reset_mask = pin_mask & touched
                        has_retained_wall = bool(np.any(pin_mask & (~touched)))
                    if np.any(reset_mask):
                        clean_x = xv.copy()
                        v_nom = float(np.clip(1.0, float(self._effective_voltage_min()) + 0.05, float(self.voltage_max) - 0.05))
                        clean_x[: self.n_voltage][reset_mask] = v_nom
            if xv.size > self.n_voltage and xv.size == fallback_x0.size:
                _dc_aux_reset_lim = 1.0e3 if res_obj.converged else 200.0
                esc_m = np.abs(xv[self.n_voltage :]) > _dc_aux_reset_lim
                if np.any(esc_m):
                    if clean_x is None:
                        clean_x = xv.copy()
                    clean_x[self.n_voltage :][esc_m] = fallback_x0[self.n_voltage :][esc_m]
            if clean_x is not None:
                return clean_x, True
            if has_retained_wall or res_obj.converged or is_capped:
                return xv, True
            return fallback_x0, True

        def _adopt_dc_restart_result(new_res: EstimateResult, *, update_x0: bool = False, reset_total: bool = False) -> None:
            """统一采纳直流 BDR 自救/平启动兜底结果并同步刷新因子、锚点与停滞计数。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal x0, unconverged_stall_rounds, unconverged_total_rounds
            nonlocal iter_capped_stall_rounds, consec_iter_capped_batch
            nonlocal unconv_exact_probe_used, unconv_exact_probe_failed
            result = new_res
            if update_x0 and _can_warm_start_from(result):
                x0 = result.x.copy()
            cur_factor = _extract_dc_factor(result)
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
            if reset_total or result.converged:
                unconverged_total_rounds = 0

        def _try_dc_boundary_node_rescue_once() -> bool:
            """当直流常规坏数据剔除结束仍未收敛且存在贴边节点或逃逸开关列时，先剔除关联强功率粗差再局部提权自救。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal need_slice_finalize, weight_boosted, shared_aat_solver, masked_values
            nonlocal unconverged_stall_rounds, unconverged_total_rounds
            if (
                result.converged
                or int(self.max_iter) < 5
                or result.H is None
                or not is_sparse_matrix(result.H)
                or int(result.H.shape[0]) != n_base
                or self.n_voltage <= 0
            ):
                return False
            vx = result.x[: self.n_voltage]
            ext_v_cols = np.flatnonzero(
                (vx <= float(self._effective_voltage_min()) + 0.02) | (vx >= float(self.voltage_max) - 0.02)
            ).tolist()
            esc_aux_cols = (
                (np.flatnonzero(np.abs(result.x[self.n_voltage :]) > 20.0) + self.n_voltage).tolist()
                if (result.x is not None and result.x.size > self.n_voltage)
                else []
            )
            ext_cols = ext_v_cols + esc_aux_cols
            if not ext_cols:
                return False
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
            H_csr = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
            H_csc = result.H.tocsc()
            mt_arr = np.asarray(base_table.meas_type_code, dtype=np.int16)
            st_arr = measurement_table_status_code(base_table)
            val_arr = np.asarray(base_table.value, dtype=np.float64)
            if result.residual is not None and len(removed) < burst_max_remove:
                col_deg_dc = compute_active_column_degrees(H_csr, active_mask, masked_weights)
                cand_dc_map: Dict[int, Tuple[float, int]] = {}
                # 优先使用物理可行性（边界 KKT）证书定位拉死电压墙的临界/唯一支撑源头粗差
                dt_dc_c = np.asarray(base_table.device_type_code, dtype=np.int16)
                if ext_v_cols:
                    prot_cert_dc = (
                        (~active_mask)
                        | base_is_pseudo
                        | (dt_dc_c == DEVICE_TYPE_DCPowerBalance)
                        | (mt_arr == MEAS_TYPE_P_LOSS_BALANCE)
                        | (masked_weights <= 1e-3)
                        | (masked_weights > 1.0e5)
                    )
                    for sc_p, r_i, _ in collect_kkt_boundary_certificate_candidates(
                        H_csc,
                        result.residual,
                        masked_weights,
                        vx,
                        np.full(self.n_voltage, float(self._effective_voltage_min()), dtype=np.float64),
                        np.full(self.n_voltage, float(self.voltage_max), dtype=np.float64),
                        protected_mask=prot_cert_dc,
                        mt_arr=mt_arr,
                        voltage_pseudo_codes=VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
                        base_table=base_table,
                        protected_keys=protected_keys,
                        score_floor=float(threshold),
                        col_offset=0,
                        z_values=val_arr,
                        z_est=result.z_est,
                    ):
                        cand_dc_map[r_i] = (sc_p, r_i)
                for c_ext in ext_cols:
                    for r in H_csc.indices[H_csc.indptr[c_ext] : H_csc.indptr[c_ext + 1]]:
                        r_i = int(r)
                        if (
                            not active_mask[r_i]
                            or bool(base_is_pseudo[r_i])
                            or int(dt_dc_c[r_i]) == DEVICE_TYPE_DCPowerBalance
                            or int(mt_arr[r_i]) == MEAS_TYPE_P_LOSS_BALANCE
                            or int(mt_arr[r_i]) in VOLTAGE_PSEUDO_MEAS_TYPE_CODES
                        ):
                            continue
                        w_r = float(masked_weights[r_i])
                        if w_r <= 1e-3 or w_r > 1.0e5:
                            continue
                        res_abs_dc = abs(float(result.residual[r_i]))
                        wr_val = res_abs_dc * math.sqrt(w_r)
                        z_abs_dc = abs(float(val_arr[r_i])) if np.isfinite(val_arr[r_i]) else 0.0
                        ze_abs_dc = (
                            abs(float(result.z_est[r_i]))
                            if (result.z_est is not None and r_i < result.z_est.size and np.isfinite(result.z_est[r_i]))
                            else 0.0
                        )
                        rel_dc = res_abs_dc / max(z_abs_dc, ze_abs_dc, 1.0)
                        if wr_val > max(float(threshold), 3.0) and not (rel_dc < 0.02 and wr_val < max(3.0 * float(threshold), 15.0)):
                            score_dc = wr_val
                            meas_dc = measurement_from_table_row(base_table, r_i)
                            if (int(meas_dc.idx), str(meas_dc.name)) not in protected_keys:
                                prev_dc = cand_dc_map.get(r_i)
                                if prev_dc is None or score_dc > prev_dc[0]:
                                    cand_dc_map[r_i] = (score_dc, r_i)
                if cand_dc_map:
                    prev_dc_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                    for _, r_i in sorted(cand_dc_map.values(), key=lambda t: t[0], reverse=True)[:4]:
                        if int(np.count_nonzero(active_mask)) - 1 < self.n_state:
                            continue
                        safe_dc, _ = filter_batch_preserving_column_coverage(H_csr, [r_i], col_deg_dc)
                        if not safe_dc:
                            continue
                        meas_dc = measurement_from_table_row(base_table, r_i)
                        masked_weights[r_i] = 0.0
                        active_mask[r_i] = False
                        _dc_tr_snap = snapshot_electric_bdr_runtime(self)
                        try:
                            trial_dc_res = self.estimate(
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
                            restore_electric_bdr_runtime(self, _dc_tr_snap, invalidate_factors=True)
                            shared_aat_solver = ensure_usable_aat_solver(
                                shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                            )
                            raise
                        t_obj = float(trial_dc_res.objective) if np.isfinite(trial_dc_res.objective) else float("inf")
                        if np.isfinite(prev_dc_obj) and result.residual is not None and int(result.residual.size) == n_base:
                            _dc_rs_contrib = 0.5 * float(effective_base_weights[r_i]) * (float(result.residual[r_i]) ** 2)
                            _prev_kept_dc_r = max(0.0, prev_dc_obj - _dc_rs_contrib) if np.isfinite(_dc_rs_contrib) else prev_dc_obj
                        else:
                            _prev_kept_dc_r = prev_dc_obj
                        if _removal_causes_singularity(trial_dc_res, result) or (
                            (not trial_dc_res.converged)
                            and not (np.isfinite(t_obj) and t_obj < 0.92 * _prev_kept_dc_r)
                        ):
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                            protected_keys.add((int(meas_dc.idx), str(meas_dc.name)))
                            restore_electric_bdr_runtime(
                                self,
                                _dc_tr_snap,
                                invalidate_factors=bool(getattr(trial_dc_res, "_inplace_factor_modified", True)),
                            )
                            cur_factor = None
                            full_normalized_valid = False
                            _reset_anchor(result, None, None)
                            shared_aat_solver = ensure_usable_aat_solver(
                                shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                            )
                            continue
                        w_i = float(effective_base_weights[r_i])
                        r_val = float(result.residual[r_i])
                        removed.append(
                            BadDataItem(
                                measurement=meas_dc,
                                residual=r_val,
                                normalized_residual=float(abs(r_val) * math.sqrt(max(w_i, 0.0))),
                                estimated_value=float(result.z_est[r_i]),
                                measured_value=float(val_arr[r_i]),
                                row_pos=r_i,
                            )
                        )
                        need_slice_finalize = True
                        _adopt_dc_restart_result(trial_dc_res)
                        return True
            ext_cols = ext_v_cols
            if not ext_cols:
                return False
            v_lo_phys = float(self._effective_voltage_min())
            v_hi_phys = float(self.voltage_max)
            prev_obj_boost_dc = float(result.objective) if np.isfinite(result.objective) else float("inf")
            prev_wall_cnt_dc = len(ext_v_cols)
            saved_mw_dc = masked_weights.copy()
            saved_ebw_dc = effective_base_weights.copy()
            saved_mv_dc = masked_values.copy() if masked_values is not None else None
            saved_wb_dc = bool(weight_boosted)
            saved_nsf_dc = bool(need_slice_finalize)
            saved_demoted_dc = set(demoted_pseudo_rows_dc)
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
                # 若贴墙节点无电压伪量测可提权，但存在把节点电压直接拉死在物理极限墙上（如 vp_spike 上/下界攻击）
                # 的极端离群真实 V 测点，将其安全降权至极弱（1e-4，保持列覆盖且不突破 max_remove 配额）以解救发散节点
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
                            z_r = float(result.z_est[r_i]) + float(result.residual[r_i]) if (result.z_est is not None and r_i < result.z_est.size) else 1.0
                            phys_oob = (z_r < v_lo_phys + 0.02) or (z_r > v_hi_phys - 0.02)
                            if phys_oob:
                                # 退化为极弱标称电压伪量测 (V=1.0 pu, w=1e-4)：既保持单度节点列覆盖满秩，
                                # 又彻底解除物理越界/极端离群 V 测点把孤立节点电压死拉撞墙的问题
                                masked_weights[r_i] = 1e-4
                                effective_base_weights[r_i] = 1e-4
                                if masked_values is None:
                                    base_z_vec, _ = self._measurement_vectors(base_plan_tables)
                                    masked_values = np.asarray(base_z_vec, dtype=np.float64).copy()
                                masked_values[r_i] = 1.0
                                demoted_pseudo_rows_dc.add(int(r_i))
                                boosted = True
            if not boosted:
                return False
            weight_boosted = True
            need_slice_finalize = True
            _dc_bst_snap = snapshot_electric_bdr_runtime(self)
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
                masked_weights[:] = saved_mw_dc
                effective_base_weights[:] = saved_ebw_dc
                masked_values = saved_mv_dc
                weight_boosted = saved_wb_dc
                need_slice_finalize = saved_nsf_dc
                demoted_pseudo_rows_dc.clear()
                demoted_pseudo_rows_dc.update(saved_demoted_dc)
                restore_electric_bdr_runtime(self, _dc_bst_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                raise
            trial_obj_dc = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
            trial_wall_cnt_dc = prev_wall_cnt_dc
            if trial_res.x is not None and trial_res.x.size >= self.n_voltage and self.n_voltage > 0:
                tv_dc = trial_res.x[: self.n_voltage]
                trial_wall_cnt_dc = int(np.count_nonzero((tv_dc <= v_lo_phys + 0.02) | (tv_dc >= v_hi_phys - 0.02)))
            boost_worsened_dc = (not trial_res.converged) and (
                (not np.isfinite(trial_obj_dc))
                or (np.isfinite(prev_obj_boost_dc) and trial_obj_dc >= prev_obj_boost_dc * 1.50)
                or (
                    np.isfinite(prev_obj_boost_dc)
                    and trial_obj_dc >= prev_obj_boost_dc * 1.05
                    and trial_wall_cnt_dc >= prev_wall_cnt_dc
                )
            )
            if boost_worsened_dc:
                masked_weights[:] = saved_mw_dc
                effective_base_weights[:] = saved_ebw_dc
                masked_values = saved_mv_dc
                weight_boosted = saved_wb_dc
                need_slice_finalize = saved_nsf_dc
                demoted_pseudo_rows_dc.clear()
                demoted_pseudo_rows_dc.update(saved_demoted_dc)
                restore_electric_bdr_runtime(
                    self,
                    _dc_bst_snap,
                    invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                return False
            if demoted_pseudo_rows_dc:
                for _dr_dc in demoted_pseudo_rows_dc:
                    if 0 <= _dr_dc < base_is_pseudo.size:
                        base_is_pseudo[_dr_dc] = True
            _adopt_dc_restart_result(trial_res)
            return True

        def _try_dc_boundary_node_rescue() -> bool:
            """单次直流贴边自救会话：最多连续推进 3 个子步直至收敛或全网无贴边，并刷新安全锚定初值 x0。"""
            nonlocal x0
            any_progressed = False
            for _sub in range(3):
                if not _try_dc_boundary_node_rescue_once():
                    break
                any_progressed = True
                if result.converged:
                    break
            if any_progressed and _can_warm_start_from(result):
                x0 = result.x.copy()
            return any_progressed

        flat_fallback_tried = bool(self.flat_start)
        defer_unconv_recov = 0
        defer_exact_failed = False
        defer_last_rob_obj = float("inf")

        def _try_dc_flat_start_fallback() -> bool:
            """热启动叠加坏数据未收敛时，在当前活跃量测集上执行一次平启动兜底重算。"""
            nonlocal flat_fallback_tried, cur_factor, shared_aat_solver, full_normalized_valid
            if result.converged or flat_fallback_tried:
                return False
            flat_fallback_tried = True
            x_flat = self.initial_state(flat=True)
            _dc_flat_snap = snapshot_electric_bdr_runtime(self)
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
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _dc_flat_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                raise
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj = float(flat_res.objective) if np.isfinite(flat_res.objective) else float("inf")
            if not (flat_res.converged or (np.isfinite(flat_obj) and flat_obj < 0.8 * prev_obj)):
                restore_electric_bdr_runtime(
                    self,
                    _dc_flat_snap,
                    invalidate_factors=bool(getattr(flat_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(
                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                )
                return False
            _adopt_dc_restart_result(flat_res, update_x0=True, reset_total=True)
            return True

        def _prioritize_unconverged_candidates(cands: List[BadDataItem]) -> List[BadDataItem]:
            return prioritize_electric_bdr_candidates(cands, result, masked_weights, n_base, threshold, cur_row_thr)

        while True:
            if len(removed) >= burst_max_remove:
                if rescue_rounds < 6 and _try_dc_boundary_node_rescue():
                    rescue_rounds += 1
                    clean_under_tiny_streak = 0
                    continue
                if _try_dc_flat_start_fallback():
                    clean_under_tiny_streak = 0
                    continue
                break
            if clean_under_tiny_streak >= 2:
                break
            if (
                (not result.converged)
                and (not bool(getattr(result, "_iter_capped", False)))
                and rescue_rounds < 6
                and (unconverged_total_rounds >= 3 or unconverged_stall_rounds >= 2)
                and _try_dc_boundary_node_rescue()
            ):
                rescue_rounds += 1
                continue
            if (not result.converged) and (not bool(getattr(result, "_iter_capped", False))) and (unconverged_stall_rounds >= 8 or unconverged_total_rounds >= 20):
                if rescue_rounds < 6 and _try_dc_boundary_node_rescue():
                    rescue_rounds += 1
                    clean_under_tiny_streak = 0
                    continue
                if _try_dc_flat_start_fallback():
                    clean_under_tiny_streak = 0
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
                break
            if bdr_defer_unconv_enabled() and (not result.converged):
                # 未收敛态不依据未收敛残差删除：先无截断精确求解，仍不收敛则割线凸化稳健求解；均失败则停止删除
                if defer_unconv_recov < 4:
                    defer_unconv_recov += 1
                    if not defer_exact_failed:
                        _ensure_dc_exact_result(iter_cap=None, skip_alm=True)
                        if not result.converged:
                            defer_exact_failed = True
                    if not result.converged:
                        _sec_pre_w_dc = masked_weights.copy()
                        _sec_pre_orig_obj_dc = float("nan")
                        _sec_pre_jdof_dc = float("inf")
                        if (
                            result.residual is not None
                            and int(result.residual.size) == n_base
                            and np.all(np.isfinite(result.residual))
                        ):
                            _sec_pre_r_dc = np.asarray(result.residual, dtype=np.float64)
                            _sec_pre_orig_obj_dc = 0.5 * float(np.dot(_sec_pre_w_dc, _sec_pre_r_dc * _sec_pre_r_dc))
                            _sec_dof_dc = max(1, int(np.count_nonzero(_sec_pre_w_dc > 0.0)) - int(self.n_state))
                            _sec_pre_jdof_dc = (2.0 * _sec_pre_orig_obj_dc) / float(_sec_dof_dc)
                        dt_sec_dc_d = np.asarray(base_table.device_type_code, dtype=np.int16)
                        mt_sec_dc_d = np.asarray(base_table.meas_type_code, dtype=np.int16)
                        real_sec_dc_d = (
                            active_mask
                            & (~base_is_pseudo)
                            & (dt_sec_dc_d != DEVICE_TYPE_DCPowerBalance)
                            & (mt_sec_dc_d != MEAS_TYPE_P_LOSS_BALANCE)
                            & (masked_weights > 1.0e-3)
                            & (masked_weights <= 1.0e5)
                        )
                        ok_dc_d, new_dc_d = run_electric_secant_convexification(
                            self,
                            result,
                            masked_weights=masked_weights,
                            real_mask=real_sec_dc_d,
                            estimate_stage_fn=lambda cx, w_s, _i: self.estimate(
                                base_plan_tables,
                                x0=cx,
                                verbose=verbose,
                                _defer_observability=True,
                                _weight_override=w_s,
                                _value_override=masked_values,
                                _shared_aat_solver=None,
                                _shared_aat_plan=None,
                                _skip_terminal_alm=True,
                                _max_iter_cap=None,
                                _allow_bdr_coarse_stop=False,
                            ),
                            c_mult_seq=(3.8, 2.5),
                            min_real_rows=8,
                            min_bucket_size=6,
                        )
                        if ok_dc_d:
                            result = new_dc_d
                            cur_factor = None
                            cur_leverage = None
                            _reset_anchor(result, None, None)
                            if (
                                np.isfinite(_sec_pre_orig_obj_dc)
                                and _sec_pre_jdof_dc < 0.25
                                and result.residual is not None
                                and int(result.residual.size) == n_base
                                and np.all(np.isfinite(result.residual))
                            ):
                                _sec_new_r_dc = np.asarray(result.residual, dtype=np.float64)
                                _sec_new_orig_obj_dc = 0.5 * float(np.dot(_sec_pre_w_dc, _sec_new_r_dc * _sec_new_r_dc))
                                if _sec_new_orig_obj_dc > 1.35 * _sec_pre_orig_obj_dc + 1.0:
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
                        cur_rob_obj_dc = float(result.objective) if np.isfinite(result.objective) else float("inf")
                        stalled_rob_dc = bool(
                            np.isfinite(defer_last_rob_obj) and cur_rob_obj_dc > 0.97 * defer_last_rob_obj
                        )
                        defer_last_rob_obj = cur_rob_obj_dc
                        if stalled_rob_dc:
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
                _ensure_dc_exact_result(skip_alm=True)
                if not full_normalized_valid:
                    _refresh_exact_factor_for_current()
                    final_res, _ = _finalize_masked_result(
                        result, cur_factor, None, run_terminal_alm=False, rebind_estimator_caches=False
                    )
                    bad_items, sliced_norm_dc = self.identify_bad_data(final_res, base_threshold)
                    full_normalized_valid = True
                    keep_rows_cur = np.flatnonzero(active_mask)
                    _raw_um_dc = getattr(self, "_last_unmasked_pseudo_rows", None)
                    if _raw_um_dc:
                        self._last_unmasked_pseudo_rows = {
                            int(keep_rows_cur[int(r_u)])
                            for r_u in _raw_um_dc
                            if 0 <= int(r_u) < int(keep_rows_cur.size)
                        }
                    if sliced_norm_dc is not None and int(np.asarray(sliced_norm_dc).size) == int(keep_rows_cur.size):
                        full_norm_dc = np.zeros(n_base, dtype=np.float64)
                        full_norm_dc[keep_rows_cur] = np.asarray(sliced_norm_dc, dtype=np.float64)
                        normalized = full_norm_dc
                    else:
                        normalized = None
                    lev_pair = self._last_leverage_cache
                    if isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(final_res) and lev_pair[1] is not None:
                        full_lev = np.zeros(n_base, dtype=np.float64)
                        full_lev[keep_rows_cur] = lev_pair[1]
                        cur_leverage = full_lev
                    thr_pair = self._last_adaptive_bad_threshold
                    if isinstance(thr_pair, tuple) and len(thr_pair) == 3 and thr_pair[0] == id(final_res):
                        if thr_pair[2] is not None:
                            if cur_row_thr is not None and int(np.asarray(cur_row_thr).size) == n_base:
                                full_thr = np.asarray(cur_row_thr, dtype=np.float64).copy()
                            else:
                                full_thr = np.full(n_base, float(thr_pair[1]), dtype=np.float64)
                            full_thr[keep_rows_cur] = thr_pair[2]
                            cur_row_thr = full_thr
                        elif cur_row_thr is not None and int(np.asarray(cur_row_thr).size) == n_base:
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
                        if getattr(result, "_alm_skipped", False) and last_dc_exact_checked_len != len(removed):
                            last_dc_exact_checked_len = len(removed)
                            _ensure_dc_exact_result(iter_cap=None, skip_alm=False)
                            bad_items = []
                            continue
                        if result.converged:
                            if removed:
                                break
                            final_res, final_norm_dc = _finalize_masked_result(result, cur_factor, normalized, run_terminal_alm=True)
                            populate_bad_data_device_names(bad_items, self.measurement_device_names)
                            populate_bad_data_device_names(removed, self.measurement_device_names)
                            self._last_bad_data_cache = (
                                (
                                    obj_id_key(final_res),
                                    float(base_threshold),
                                    list(bad_items),
                                    final_norm_dc,
                                    make_weakref_or_none(final_res),
                                )
                                if final_norm_dc is not None
                                else None
                            )
                            return final_res, removed
                        if rescue_rounds < 6 and _try_dc_boundary_node_rescue():
                            rescue_rounds += 1
                            continue
                        break
                else:
                    if rescue_rounds < 6 and _try_dc_boundary_node_rescue():
                        rescue_rounds += 1
                        continue
                    break

            extreme_only_mode = len(removed) >= max_remove
            severe_burst_only_dc = len(removed) >= ext_max_remove
            if extreme_only_mode:
                cur_dc_ext_floor = compute_robust_outlier_norm_floor(
                    result.residual,
                    masked_weights,
                    float(threshold),
                    protected_mask=base_is_pseudo,
                    n_state=self.n_state,
                )
                if severe_burst_only_dc:
                    cur_dc_ext_floor = max(cur_dc_ext_floor, 10.0, 2.5 * float(threshold))

                def _pass_dc_ext(it_d: BadDataItem) -> bool:
                    rn_d = float(it_d.normalized_residual)
                    rp_d = int(getattr(it_d, "row_pos", -1))
                    rt_d = (
                        float(cur_row_thr[rp_d])
                        if (cur_row_thr is not None and 0 <= rp_d < cur_row_thr.size)
                        else float(threshold)
                    )
                    eff_rn_d = rn_d * (float(threshold) / rt_d) if rt_d > float(threshold) else rn_d
                    floor_d_use = min(cur_dc_ext_floor, ext_norm_floor) if rt_d > float(threshold) else cur_dc_ext_floor
                    if eff_rn_d >= floor_d_use:
                        return True
                    return bool(
                        (not severe_burst_only_dc)
                        and base_elec_groups is not None
                        and 0 <= rp_d < base_elec_groups.size
                        and int(base_elec_groups[rp_d]) in (11, 13)
                        and (rn_d / max(rt_d, float(threshold), 1.0e-12)) >= 1.15
                    )

                candidates = [it for it in candidates if _pass_dc_ext(it)]
                if not candidates:
                    if (
                        (
                            getattr(result, "_iter_capped", False)
                            or getattr(result, "_coarse_stopped", False)
                            or getattr(result, "_alm_skipped", False)
                        )
                        and last_dc_exact_checked_len != len(removed)
                    ):
                        last_dc_exact_checked_len = len(removed)
                        need_alm_dc = bool(getattr(result, "_alm_skipped", False))
                        _ensure_dc_exact_result(skip_alm=(not need_alm_dc))
                        bad_items = []
                        continue
                    if not full_normalized_valid:
                        bad_items = []
                        continue
                    if rescue_rounds < 6 and _try_dc_boundary_node_rescue():
                        rescue_rounds += 1
                        clean_under_tiny_streak = 0
                        continue
                    if _try_dc_flat_start_fallback():
                        clean_under_tiny_streak = 0
                        continue
                    break

            def _apply_screen_outcome(
                add_rows: Sequence[int],
                prev_x_in: np.ndarray,
                prev_H_in,
                prev_weights_in: np.ndarray,
                used_anchor_wb: bool,
                wb_cum_rows: Optional[List[int]],
            ):
                """对已接受的批删/单删结果执行统一低成本筛查与精确复检兜底（委托公共 se_bdr_engine）。"""
                nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid, cur_row_thr
                nonlocal last_dc_exact_checked_len, cur_row_thr_epoch, cur_row_thr_key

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
                    trial_coarse=bool(
                        getattr(result, "_coarse_stopped", False) or getattr(result, "_iter_capped", False)
                    ),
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
                    extract_factor_fn=_extract_dc_factor,
                    current_fast_row_thr_fn=_current_fast_row_thr,
                    refresh_exact_factor_fn=_ref_fac,
                    finalize_for_identify_fn=lambda r, f: _finalize_masked_result(
                        r, f, None, run_terminal_alm=False, rebind_estimator_caches=False
                    )[0],
                    require_converged_for_fast_candidates=False,
                    last_exact_checked_len=last_dc_exact_checked_len,
                    removed_count=len(removed),
                    ensure_exact_step_fn=lambda: (_ensure_dc_exact_result(skip_alm=True), result, cur_factor),
                )
                result = out_scr["result"]
                cur_factor = out_scr["cur_factor"]
                cur_leverage = out_scr["cur_leverage"]
                bad_items = out_scr["bad_items"]
                normalized = out_scr["normalized"]
                full_normalized_valid = out_scr["full_normalized_valid"]
                last_dc_exact_checked_len = out_scr["last_exact_checked_len"]
                if bdr_unconv_guard_enabled() and out_scr.get("has_row_thr"):
                    _new_rt = out_scr["cur_row_thr"]
                    _thr_pair_d = self._last_adaptive_bad_threshold
                    _eff_thr_d = (
                        float(_thr_pair_d[1])
                        if (isinstance(_thr_pair_d, tuple) and len(_thr_pair_d) >= 2 and np.isfinite(float(_thr_pair_d[1])))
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
                        _merged_rt[active_mask] = _eff_thr_d
                        cur_row_thr = _merged_rt
                    else:
                        cur_row_thr = _new_rt
                    cur_row_thr_epoch += 1
                    cur_row_thr_key = None
                return out_scr["early_done"]

            accepted_removal = False
            early_clean_done = False
            started_with_full_norm = bool(full_normalized_valid)
            dc_dec_factor = cur_factor if cur_factor is not None else extract_electric_bdr_factor(self, result, allow_superlu=True)
            if (
                full_normalized_valid
                and len(candidates) >= 2
                and dc_dec_factor is not None
                and result.H is not None
                and int(result.H.shape[0]) == n_base
            ):
                dc_cand_map = {
                    int(it.row_pos): it
                    for it in candidates
                    if 0 <= int(getattr(it, "row_pos", -1)) < n_base and active_mask[int(it.row_pos)]
                }
                if len(dc_cand_map) >= 2:
                    dc_in_rows = [int(it.row_pos) for it in candidates if int(getattr(it, "row_pos", -1)) in dc_cand_map]
                    dc_in_norms = [float(dc_cand_map[r].normalized_residual) for r in dc_in_rows]
                    dec_rows_dc, dec_norms_dc = decorrelate_bad_data_candidates_one_step(
                        result.H,
                        result.residual,
                        masked_weights,
                        dc_in_rows,
                        dc_in_norms,
                        dc_dec_factor,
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
                    if dec_rows_dc.size > 0:
                        reordered_dc: List[BadDataItem] = []
                        for r_d, n_d in zip(dec_rows_dc.tolist(), dec_norms_dc.tolist()):
                            it_d = dc_cand_map.get(int(r_d))
                            if it_d is not None:
                                reordered_dc.append(
                                    BadDataItem(
                                        measurement=it_d.measurement,
                                        residual=it_d.residual,
                                        normalized_residual=float(n_d),
                                        estimated_value=it_d.estimated_value,
                                        measured_value=it_d.measured_value,
                                        row_pos=it_d.row_pos,
                                    )
                                )
                        if reordered_dc:
                            candidates = _prioritize_unconverged_candidates(reordered_dc)
            if _has_ref_v_groups_dc and candidates:
                candidates = _break_dc_ref_voltage_ties(candidates)
                _kept_ref_cands: List[BadDataItem] = []
                for _it_rc in candidates:
                    _rp_rc = int(getattr(_it_rc, "row_pos", -1))
                    if (
                        0 <= _rp_rc < n_base
                        and int(ref_v_groups_dc[_rp_rc]) >= 0
                        and _dc_ref_v_active_count(int(ref_v_groups_dc[_rp_rc])) <= 1
                    ):
                        # 固定参考电压母线仅剩最后 1 条活跃直接电压表计时禁止删除（留待外层 _refit_after_reference_removal 用此表更新参考电压）
                        protected_keys.add((int(_it_rc.measurement.idx), str(_it_rc.measurement.name)))
                        continue
                    _kept_ref_cands.append(_it_rc)
                candidates = _kept_ref_cands
                if not candidates:
                    break
            _n_strong_dc = sum(1 for it in candidates if float(it.normalized_residual) >= ext_norm_floor)
            auto_burst_dc = (
                (_raw_max_remove is None and self.params.max_remove is None)
                and _meas_cap_base >= 300
                and burst_max_per_round > max_remove_per_round
                and _n_strong_dc > max_remove_per_round
            )
            auto_round_burst_dc = (
                (_raw_max_per_round is None and getattr(self.params, "max_remove_per_round", None) is None)
                and (not auto_burst_dc)
                and _meas_cap_base >= 80
                and _n_strong_dc >= max(int(max_remove_per_round) + 1, 4)
            )
            eff_total_cap = (
                burst_max_remove
                if (severe_burst_only_dc or auto_burst_dc)
                else (ext_max_remove if extreme_only_mode else max_remove)
            )
            eff_round_cap = (
                burst_max_per_round
                if auto_burst_dc
                else (
                    max(int(burst_max_per_round), int(max_remove_per_round), 10)
                    if auto_round_burst_dc
                    else (ext_max_per_round if extreme_only_mode else max_remove_per_round)
                )
            )
            remaining_quota = eff_total_cap - len(removed)
            cur_H_csr = (
                (result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr())
                if (result.H is not None and is_sparse_matrix(result.H) and int(result.H.shape[0]) == n_base)
                else None
            )
            cur_col_degrees = (
                compute_active_column_degrees(cur_H_csr, active_mask, masked_weights)
                if cur_H_csr is not None
                else None
            )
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
                    usable_dc_p, single_deg_dc_p = partition_single_degree_critical_rows(
                        cur_H_csr,
                        [int(it.row_pos) for it in valid_cands],
                        cur_col_degrees,
                    )
                    if single_deg_dc_p:
                        sd_rows_dc = [int(valid_cands[sp_i].row_pos) for sp_i in single_deg_dc_p]
                        us_rows_dc = [int(valid_cands[up_i].row_pos) for up_i in usable_dc_p]
                        for sp_i in single_deg_dc_p:
                            m_sp = valid_cands[sp_i].measurement
                            protected_keys.add((int(m_sp.idx), str(m_sp.name)))
                        if not usable_dc_p:
                            norm_vec_dc = np.zeros(n_base, dtype=np.float64)
                            for it_c in valid_cands:
                                rp_c = int(it_c.row_pos)
                                if 0 <= rp_c < n_base:
                                    norm_vec_dc[rp_c] = float(it_c.normalized_residual)
                            re_dc = select_dominant_critical_outliers_for_reanchor(
                                cur_H_csr,
                                sd_rows_dc,
                                us_rows_dc,
                                norm_vec_dc,
                                masked_weights,
                                threshold,
                                row_thresholds=cur_row_thr,
                                protected_mask=base_is_pseudo,
                                residual=result.residual,
                            )
                            if re_dc:
                                prev_dc_obj = float(result.objective) if np.isfinite(result.objective) else np.inf
                                prev_dc_w = [(rc_i, float(masked_weights[rc_i]), float(effective_base_weights[rc_i])) for rc_i, _ in re_dc]
                                for rc_i, nw_i in re_dc:
                                    masked_weights[rc_i] = nw_i
                                    effective_base_weights[rc_i] = nw_i
                                re_x0_d, _ = _warm_start_x0(result, x0)
                                _dc_re_snap = snapshot_electric_bdr_runtime(self)
                                try:
                                    re_res_dc = self.estimate(
                                        base_plan_tables,
                                        x0=re_x0_d,
                                        verbose=verbose,
                                        _defer_observability=True,
                                        _weight_override=masked_weights,
                                        _value_override=masked_values,
                                        _shared_aat_solver=shared_aat_solver,
                                        _shared_aat_plan=shared_aat_plan,
                                        _skip_terminal_alm=True,
                                        _max_iter_cap=min(int(self.max_iter), 20),
                                    )
                                except BaseException:
                                    for rc_i, ow_m, ow_e in prev_dc_w:
                                        masked_weights[rc_i] = ow_m
                                        effective_base_weights[rc_i] = ow_e
                                    restore_electric_bdr_runtime(self, _dc_re_snap, invalidate_factors=True)
                                    shared_aat_solver = ensure_usable_aat_solver(
                                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                    )
                                    raise
                                if np.isfinite(re_res_dc.objective) and (
                                    not np.isfinite(prev_dc_obj) or re_res_dc.objective < 0.80 * prev_dc_obj
                                ):
                                    result = re_res_dc
                                    weight_boosted = True
                                    need_slice_finalize = True
                                    cur_factor = _extract_dc_factor(result)
                                    cur_leverage = None
                                    _reset_anchor(result, cur_factor, None)
                                    anchor_u_cache.clear()
                                    bad_items = []
                                    normalized = None
                                    full_normalized_valid = False
                                    continue
                                for rc_i, ow_m, ow_e in prev_dc_w:
                                    masked_weights[rc_i] = ow_m
                                    effective_base_weights[rc_i] = ow_e
                                _inv_dr = bool(getattr(re_res_dc, "_inplace_factor_modified", True))
                                restore_electric_bdr_runtime(self, _dc_re_snap, invalidate_factors=_inv_dr)
                                cur_factor = None
                                full_normalized_valid = False
                                _reset_anchor(result, None, None)
                                anchor_u_cache.clear()
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                    valid_cands = [valid_cands[up_i] for up_i in usable_dc_p]
                if len(valid_cands) >= 2:
                    cands_norms = [float(it.normalized_residual) for it in valid_cands]
                    batch_min_norm = float(threshold)
                    # 仅在求解已收敛态才允许在大规模网络中降至 min_hops=2 快速批剔；非收敛态严格守住 min_hops=3 防连锁误删
                    use_fast_hops_dc = bool(result.converged) and _meas_cap_base >= 300 and (
                        auto_burst_dc
                        or (_raw_max_remove is None and self.params.max_remove is None)
                        or (remaining_quota >= 6 and eff_round_cap >= 4)
                    )
                    # 常规 WLS 批删严格守住 min_hops >= 2；对已去涂抹证伪的 GNC 稳健移交态允许 min_hops=1 联合清除全部已证伪高权霸主
                    batch_hops = (
                        1
                        if bool(getattr(result, "_gnc_dom_handoff", False))
                        else (
                            2
                            if (use_fast_hops_dc and len(valid_cands) >= 6 and cands_norms[0] >= max(4.5, 1.2 * float(threshold)))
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
                            device_ids=base_elec_device_ids,
                        )
                        if batch_max >= 2
                        else []
                    )
                    if len(batch_local) >= 2 and cur_H_csr is not None and cur_col_degrees is not None:
                        safe_pos, _ = filter_batch_preserving_column_coverage(
                            cur_H_csr,
                            [int(valid_cands[i].row_pos) for i in batch_local],
                            cur_col_degrees,
                        )
                        batch_local = [batch_local[p] for p in safe_pos]
                    if len(batch_local) >= 1 and cur_H_csr is not None:
                        safe_vpos, blocked_vpos = filter_batch_preserving_collinear_voltage_anchors(
                            cur_H_csr,
                            [int(valid_cands[i].row_pos) for i in batch_local],
                            active_mask,
                            masked_weights,
                            np.asarray(base_table.meas_type_code, dtype=np.int16),
                            VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
                            z_values=(masked_values if masked_values is not None else np.asarray(base_table.value, dtype=np.float64)),
                            ref_voltage_groups=(ref_v_groups_dc if _has_ref_v_groups_dc else None),
                        )
                        batch_local = [batch_local[p] for p in safe_vpos]
                    if len(batch_local) >= 2 and cur_H_csr is not None:
                        rank_safe_d, perm_crit_d = filter_batch_preserving_structural_rank(
                            cur_H_csr,
                            active_mask,
                            masked_weights,
                            [int(valid_cands[i].row_pos) for i in batch_local],
                            baseline_col_deg=cur_col_degrees,
                        )
                        for pc_i in perm_crit_d:
                            m_pc = valid_cands[batch_local[pc_i]].measurement
                            protected_keys.add((int(m_pc.idx), str(m_pc.name)))
                        batch_local = [batch_local[ps_i] for ps_i in rank_safe_d]
                    if len(batch_local) >= 2 and (int(np.count_nonzero(active_mask)) - len(batch_local)) >= self.n_state:
                        orig_batch_items = [valid_cands[i] for i in batch_local]
                        trial_batch_items = orig_batch_items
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
                            mid_dc_iter_cap = (
                                rm_profile.resolve_iter_cap(rm_profile.bdr_mid_burst_iter_cap, int(self.max_iter))
                                if (round_idx <= 8 and rm_profile.bdr_skip_mid_alm and (len(valid_cands) - len(batch_rows)) >= 32)
                                else None
                            )
                            _used_dc_probe = False
                            if consec_iter_capped_batch >= 3 and unconv_exact_probe_used == 0 and half_attempt == 0:
                                mid_dc_iter_cap = min(int(self.max_iter), 64) if int(self.max_iter) > 64 else None
                                unconv_exact_probe_used += 1
                                _used_dc_probe = True
                            _dc_batch_snap = snapshot_electric_bdr_runtime(self)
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
                                    _defer_factor_refresh=wb_defer and len(batch_rows) < 8,
                                    _woodbury_u_cache=anchor_u_cache,
                                    _skip_terminal_alm=True,
                                    _max_iter_cap=mid_dc_iter_cap,
                                    _allow_bdr_coarse_stop=(False if _used_dc_probe else None),
                                )
                            except BaseException:
                                for rp in batch_rows:
                                    masked_weights[rp] = effective_base_weights[rp]
                                    active_mask[rp] = True
                                restore_electric_bdr_runtime(self, _dc_batch_snap, invalidate_factors=True)
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                                raise
                            trial_obs = getattr(trial_result, "observability", None)
                            trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                            cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                            if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                                _b_arr_dc = np.asarray(batch_rows, dtype=np.intp)
                                _rm_c_dc = 0.5 * float(np.dot(prev_weights[_b_arr_dc], np.asarray(result.residual[_b_arr_dc], dtype=np.float64) ** 2))
                                prev_kept_obj = max(0.0, prev_obj - _rm_c_dc) if np.isfinite(_rm_c_dc) else prev_obj
                            else:
                                prev_kept_obj = prev_obj
                            trial_capped_ok = (
                                trial_iter_capped
                                and np.isfinite(cur_obj)
                                and (cur_obj <= prev_kept_obj * 1.02 + 1e-6)
                                and float(getattr(trial_result, "max_correction", float("inf"))) <= 5e-2
                            )
                            _batch_has_hw_micro_dc = False
                            if (not result.converged) and batch_items:
                                _rw_chk_dc = prev_weights[(prev_weights > 0.5) & (prev_weights <= 1.0e5) & np.isfinite(prev_weights)]
                                if _rw_chk_dc.size >= 8:
                                    _med_w_dc = float(np.median(_rw_chk_dc))
                                    if _med_w_dc > 0.0:
                                        for _bit_dc in batch_items:
                                            _brp_dc = int(getattr(_bit_dc, "row_pos", -1))
                                            _bw_dc = float(prev_weights[_brp_dc]) if 0 <= _brp_dc < prev_weights.size else 0.0
                                            _br_dc = abs(float(getattr(_bit_dc, "residual", 0.0)))
                                            _bref_dc = max(abs(float(getattr(_bit_dc, "measured_value", 0.0))), abs(float(getattr(_bit_dc, "estimated_value", 0.0))), 1.0)
                                            if _bw_dc >= 5.0 * _med_w_dc and (_br_dc / _bref_dc) < 0.05:
                                                _batch_has_hw_micro_dc = True
                                                break
                            _unconv_batch_impr_dc = (
                                (np.isfinite(cur_obj) and np.isfinite(prev_kept_obj) and cur_obj < 0.95 * prev_kept_obj)
                                if _batch_has_hw_micro_dc
                                else _unconv_obj_improved(prev_obj, cur_obj)
                            )
                            trial_conv_rejected = (
                                (not trial_result.converged and not trial_capped_ok)
                                if result.converged
                                else (
                                    (not trial_result.converged and not trial_capped_ok)
                                    and (not _unconv_batch_impr_dc)
                                )
                            )
                            batch_sing_dc = _removal_causes_singularity(trial_result, result)
                            if batch_sing_dc or trial_conv_rejected:
                                if _used_dc_probe and not trial_result.converged:
                                    unconv_exact_probe_failed = True
                                for rp in batch_rows:
                                    masked_weights[rp] = prev_weights[rp]
                                    active_mask[rp] = True
                                _inv_db = bool(getattr(trial_result, "_inplace_factor_modified", True))
                                restore_electric_bdr_runtime(self, _dc_batch_snap, invalidate_factors=_inv_db)
                                if _inv_db:
                                    cur_factor = None
                                    full_normalized_valid = False
                                    _reset_anchor(result, None, None)
                                    anchor_u_cache.clear()
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                                batch_ok_streak = 0
                                (
                                    _cont_split_dc,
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
                                    is_singular=bool(batch_sing_dc),
                                    prev_obj=prev_obj,
                                    cur_obj=cur_obj,
                                )
                                if _cont_split_dc:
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
                            elif trial_iter_capped:
                                consec_iter_capped_batch += 1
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
                        "DC SE bad-data removal requires BadDataItem.row_pos; object-index fallback is disabled.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
                    cached_bad_early_dc = (
                        remap_bad_items_for_sliced_result(bad_items, active_mask, n_base)
                        if full_normalized_valid
                        else []
                    )
                    self._last_bad_data_cache = (
                        (
                            obj_id_key(final_res),
                            float(base_threshold),
                            cached_bad_early_dc,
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
                if _has_ref_v_groups_dc and int(ref_v_groups_dc[remove_pos]) >= 0 and _dc_ref_v_active_count(int(ref_v_groups_dc[remove_pos])) <= 1:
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
                _dc_single_snap = snapshot_electric_bdr_runtime(self)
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
                        _skip_terminal_alm=True,
                    )
                except BaseException:
                    masked_weights[remove_pos] = effective_base_weights[remove_pos]
                    active_mask[remove_pos] = True
                    restore_electric_bdr_runtime(self, _dc_single_snap, invalidate_factors=True)
                    shared_aat_solver = ensure_usable_aat_solver(
                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                    )
                    raise
                trial_single_capped = bool(getattr(trial_result, "_iter_capped", False))
                prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                    _rm_s_dc = 0.5 * float(prev_weights[remove_pos]) * (float(result.residual[remove_pos]) ** 2)
                    prev_kept_s_dc = max(0.0, prev_obj - _rm_s_dc) if np.isfinite(_rm_s_dc) else prev_obj
                else:
                    prev_kept_s_dc = prev_obj
                single_capped_ok = (
                    trial_single_capped
                    and np.isfinite(cur_obj)
                    and (cur_obj <= prev_kept_s_dc * 1.02 + 1e-6)
                    and float(getattr(trial_result, "max_correction", float("inf"))) <= 5e-2
                )
                _sa_dof_pre_dc = max(int(np.count_nonzero(active_mask)) - int(self.n_state), 1)
                _clean_under_destab_dc = bool(
                    result.converged
                    and (not trial_result.converged)
                    and np.isfinite(prev_obj)
                    and (prev_obj / float(_sa_dof_pre_dc)) < 0.02
                    and float(worst.normalized_residual) < float(threshold)
                )
                single_conv_rejected = (
                    ((not trial_result.converged and not single_capped_ok) or _clean_under_destab_dc)
                    if result.converged
                    else ((not trial_result.converged and not single_capped_ok) and (not _unconv_obj_improved(prev_obj, cur_obj)))
                )
                if _removal_causes_singularity(trial_result, result) or single_conv_rejected:
                    masked_weights[remove_pos] = prev_weights[remove_pos]
                    active_mask[remove_pos] = True
                    protected_keys.add((int(worst.measurement.idx), str(worst.measurement.name)))
                    _inv_ds = bool(getattr(trial_result, "_inplace_factor_modified", True))
                    restore_electric_bdr_runtime(self, _dc_single_snap, invalidate_factors=_inv_ds)
                    if _inv_ds:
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
                elif trial_single_capped:
                    consec_iter_capped_batch += 1
                    unconverged_stall_rounds = 0
                    if not result.converged:
                        unconverged_total_rounds += 1
                    if np.isfinite(cur_obj) and np.isfinite(prev_kept_s_dc) and cur_obj < 0.985 * prev_kept_s_dc:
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
                _sa_dof_dc = max(int(np.count_nonzero(active_mask)) - int(self.n_state), 1)
                _sa_drop_dc = (prev_obj - cur_obj) if (np.isfinite(prev_obj) and np.isfinite(cur_obj)) else float("inf")
                _sa_rel_dc = _sa_drop_dc / max(abs(prev_obj), 1.0) if np.isfinite(_sa_drop_dc) else float("inf")
                _sa_jdof_dc = (cur_obj / float(_sa_dof_dc)) if np.isfinite(cur_obj) else float("inf")
                if (
                    trial_result.converged
                    and np.isfinite(cur_obj)
                    and np.isfinite(_sa_drop_dc)
                    and _sa_drop_dc >= 0.0
                    and float(worst.normalized_residual) < float(threshold)
                    and _sa_rel_dc < 0.05
                    and (
                        (_sa_jdof_dc < 0.05 and _sa_drop_dc < max(1.0, 0.08 * (float(threshold) ** 2)))
                        or (_sa_jdof_dc < 0.02 and _sa_drop_dc <= 0.55 * (float(threshold) ** 2))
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
                if (not started_with_full_norm) and (not full_normalized_valid):
                    bad_items = []
                    continue
                if rescue_rounds < 6 and _try_dc_boundary_node_rescue():
                    rescue_rounds += 1
                    clean_under_tiny_streak = 0
                    continue
                if _try_dc_flat_start_fallback():
                    clean_under_tiny_streak = 0
                    continue
                break
        if not defer_exact_failed:
            _ensure_dc_exact_result()
        if not result.converged and _try_dc_flat_start_fallback():
            _ensure_dc_exact_result()
        if not result.converged:
            dt_sec_dc = np.asarray(base_table.device_type_code, dtype=np.int16)
            mt_sec_dc = np.asarray(base_table.meas_type_code, dtype=np.int16)
            real_sec_dc = (
                active_mask
                & (~base_is_pseudo)
                & (dt_sec_dc != DEVICE_TYPE_DCPowerBalance)
                & (mt_sec_dc != MEAS_TYPE_P_LOSS_BALANCE)
                & (masked_weights > 1.0e-3)
                & (masked_weights <= 1.0e5)
            )
            ok_dc_sec, new_dc_res = run_electric_secant_convexification(
                self,
                result,
                masked_weights=masked_weights,
                real_mask=real_sec_dc,
                estimate_stage_fn=lambda cx, w_s, _i: self.estimate(
                    base_plan_tables,
                    x0=cx,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=w_s,
                    _value_override=masked_values,
                    _shared_aat_solver=None,
                    _shared_aat_plan=None,
                    _skip_terminal_alm=True,
                    _max_iter_cap=None,
                    _allow_bdr_coarse_stop=False,
                ),
                c_mult_seq=(3.8, 2.5),
                min_real_rows=8,
                min_bucket_size=6,
            )
            if ok_dc_sec:
                result = new_dc_res
                cur_factor = None
                _reset_anchor(result, None, None)
                full_normalized_valid = False
        if (
            bdr_final_restart_enabled()
            and result.converged
            and bool(getattr(result, "_robust_reweighted_converged", False))
            and not bool(getattr(result, "_flat_restarted_secant", False))
            and (removed or bool(getattr(result, "_secant_degraded_orig_wls", False)))
        ):
            # 终轮平启动重解（统一复用 se_bdr_engine.run_electric_bdr_final_restart，带目标劣化保护且允许终端 ALM）
            dt_rs_d = np.asarray(base_table.device_type_code, dtype=np.int16)
            mt_rs_d = np.asarray(base_table.meas_type_code, dtype=np.int16)
            real_rs_d = (
                active_mask
                & (~base_is_pseudo)
                & (dt_rs_d != DEVICE_TYPE_DCPowerBalance)
                & (mt_rs_d != MEAS_TYPE_P_LOSS_BALANCE)
                & (masked_weights > 1.0e-3)
                & (masked_weights <= 1.0e5)
            )
            rs_adopted_d, rs_res_d = run_electric_bdr_final_restart(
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
                secant_retry_fn=lambda seed_in, _prefer_zi: run_electric_secant_convexification(
                    self,
                    seed_in,
                    masked_weights=masked_weights,
                    real_mask=real_rs_d,
                    estimate_stage_fn=lambda cx, w_s, _i: self.estimate(
                        base_plan_tables,
                        x0=cx,
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=w_s,
                        _value_override=masked_values,
                        _shared_aat_solver=None,
                        _shared_aat_plan=None,
                        _skip_terminal_alm=True,
                        _max_iter_cap=None,
                        _allow_bdr_coarse_stop=False,
                    ),
                    c_mult_seq=(3.8, 2.5),
                    min_real_rows=8,
                    min_bucket_size=6,
                ),
                real_mask=real_rs_d,
                weights=masked_weights,
                already_flat_origin=bool(self.flat_start),
                prefer_flat_zi_on_seed_fail=False,
                estimator=self,
            )
            if rs_adopted_d:
                result = rs_res_d
                if _can_warm_start_from(result):
                    x0 = result.x.copy()
                cur_factor = None
                cur_leverage = None
                normalized = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
        if not result.converged:
            # DC 终轮未收敛 Huber IRLS (k=4.5) 温/平双启稳健兜底（统一调用 se_bdr_engine）
            eff_z_dc_hb = masked_values if masked_values is not None else np.asarray(base_table.value, dtype=np.float64)
            eff_w_dc_hb = masked_weights if need_slice_finalize else effective_base_weights
            dt_dc_hb = np.asarray(base_table.device_type_code, dtype=np.int16)
            mt_dc_hb = np.asarray(base_table.meas_type_code, dtype=np.int16)
            real_dc_hb = (
                active_mask
                & (~base_is_pseudo)
                & (eff_w_dc_hb > 1.0e-3)
                & (eff_w_dc_hb <= 1.0e5)
                & (dt_dc_hb != DEVICE_TYPE_DCPowerBalance)
                & (mt_dc_hb != MEAS_TYPE_P_LOSS_BALANCE)
            )
            warm_dc_hb = _warm_start_x0(result, x0)[0] if result.x is not None else None
            flat_dc_hb = self.initial_state(flat=True)
            hb_dc_ok, result = run_terminal_huber_fallback_stage(
                result,
                seeds=[warm_dc_hb, flat_dc_hb],
                evaluate_fn=lambda xv, out_z: self.evaluate(xv, base_plan_tables, out=out_z),
                residual_fn=lambda ze, out_r: self._measurement_residual(eff_z_dc_hb, ze, base_plan_tables, out=out_r),
                jacobian_fn=lambda xv: self.jacobian_sparse(xv, base_plan_tables),
                estimate_final_fn=lambda x_hb, w_hb: self.estimate(
                    base_plan_tables,
                    x0=x_hb,
                    verbose=verbose,
                    observability=(None if need_slice_finalize else initial_obs),
                    _defer_observability=True,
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
                eff_weights=eff_w_dc_hb,
                protected_mask=base_is_pseudo,
                reweight_real_mask=real_dc_hb,
                v_cols=np.arange(0, self.n_voltage, dtype=np.intp),
                a_cols=None,
                v_min=float(self._effective_voltage_min()),
                v_max=float(self.voltage_max),
                max_iter=int(self.max_iter),
                huber_k=4.5,
                objective_scale=0.5,
                shared_aat_solver=None,
                shared_aat_plan=None,
                estimator=self,
            )
            if hb_dc_ok:
                cur_factor = None if bool(getattr(result, "_factor_deferred", False)) else _extract_dc_factor(result)
                full_normalized_valid = False
        # 终解后验一致性重纳入检验（统一调用 se_bdr_engine，隔离 trial 求解器并拍快照防被拒试算污染共享句柄）
        z_meas_dc_ra = np.asarray(base_table.value, dtype=np.float64)
        _snap_dc_ra = lambda: snapshot_electric_bdr_runtime(self)
        _rollback_dc_ra = lambda snap: restore_electric_bdr_runtime(self, snap)
        ra_dc_ok, result, removed, masked_weights, masked_values = run_post_bdr_re_inclusion_stage(
            result,
            removed,
            masked_weights=masked_weights,
            masked_values=masked_values,
            active_mask=active_mask,
            effective_base_weights=effective_base_weights,
            z_meas_base=z_meas_dc_ra,
            base_threshold=float(threshold),
            eval_residual_fn=lambda xv: self._measurement_residual(
                z_meas_dc_ra, self.evaluate(xv, base_plan_tables), base_plan_tables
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
                _allow_bdr_coarse_stop=False,
                _max_iter_cap=int(self.max_iter),
            ),
            snapshot_fn=_snap_dc_ra,
            rollback_fn=_rollback_dc_ra,
            objective_scale=0.5,
            row_thresholds=cur_row_thr,
            eval_z_est_fn=lambda xv: self.evaluate(xv, base_plan_tables),
        )
        if ra_dc_ok:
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
                cur_factor = _extract_dc_factor(result)
            need_slice_finalize = True
            full_normalized_valid = False
        if result.converged and not bool(self._in_dc_ghost_escape):
            _gh_dc_res = self._try_dc_ghost_branch_escape(
                result,
                measurement_plan_tables=base_plan_tables,
                verbose=verbose,
                final_diagnostics=True,
                weight_override=masked_weights,
                value_override=masked_values,
            )
            if _gh_dc_res is not result:
                result = _gh_dc_res
                cur_factor = None if bool(getattr(result, "_factor_deferred", False)) else _extract_dc_factor(result)
                need_slice_finalize = True
                full_normalized_valid = False
        if not full_normalized_valid and result.converged and not bool(self._skip_post_bdr_factor_refresh):
            _refresh_exact_factor_for_current()
        # 终局满秩审计与最小关联回滚：防止跨轮删光变流器副边共线电压表计后因零潮流数值偏导退化导致终局亏秩
        if removed:
            try:
                _keep_chk0 = np.flatnonzero(active_mask)
                _chk_plan0 = self._slice_measurement_plan_tables(base_plan_tables, _keep_chk0)
                obs_rb = self.observability_analysis(result.x, _chk_plan0)
            except Exception:
                obs_rb = None
            if (
                obs_rb is not None
                and not bool(getattr(obs_rb, "observable", True))
                and int(getattr(obs_rb, "deficiency", 0) or 0) > 0
            ):
                # 必须以完整未屏蔽的 base_plan_tables 计算全量雅可比，才能获取已删行的列连接关系（result.H 中已删行可能为空行）
                try:
                    H_rb = self.jacobian_sparse(result.x, base_plan_tables)
                except Exception:
                    H_rb = None
                if H_rb is not None and is_sparse_matrix(H_rb) and int(H_rb.shape[0]) == n_base:
                    H_rb_csr = H_rb if getattr(H_rb, "format", None) == "csr" else H_rb.tocsr()
                    z_rb_arr = masked_values if masked_values is not None else np.asarray(base_table.value, dtype=np.float64)
                    restored_dc_any = False
                    for _rb_i in range(min(len(removed), 16)):
                        weak_cols_dc = {
                            int(c)
                            for c, _ in (getattr(obs_rb, "weak_states", None) or [])
                            if 0 <= int(c) < self.n_state
                        }
                        cands_rb: List[Tuple[float, int]] = []
                        for rem_idx in range(len(removed) - 1, -1, -1):
                            rp_i = int(getattr(removed[rem_idx], "row_pos", -1))
                            if not (0 <= rp_i < n_base) or active_mask[rp_i]:
                                continue
                            r_cols = H_rb_csr.indices[H_rb_csr.indptr[rp_i] : H_rb_csr.indptr[rp_i + 1]]
                            if weak_cols_dc and any(int(c) in weak_cols_dc for c in r_cols.tolist()):
                                # 同一弱电压节点被删掉多条共线电压表计时，优先恢复最接近标称电压 1.0 p.u. 的健康表计
                                mt_r = int(base_table.meas_type_code[rp_i])
                                dev_nom = (
                                    abs(float(z_rb_arr[rp_i]) - 1.0)
                                    if (mt_r in VOLTAGE_PSEUDO_MEAS_TYPE_CODES and np.isfinite(z_rb_arr[rp_i]))
                                    else 10.0 + float(len(removed) - rem_idx)
                                )
                                cands_rb.append((dev_nom, rem_idx))
                        if not cands_rb:
                            break
                        _, pick_rem_idx = min(cands_rb, key=lambda t: t[0])
                        rp_res = int(removed[pick_rem_idx].row_pos)
                        active_mask[rp_res] = True
                        masked_weights[rp_res] = effective_base_weights[rp_res]
                        removed.pop(pick_rem_idx)
                        restored_dc_any = True
                        keep_chk = np.flatnonzero(active_mask)
                        try:
                            chk_plan = self._slice_measurement_plan_tables(base_plan_tables, keep_chk)
                            obs_rb = self.observability_analysis(result.x, chk_plan)
                        except Exception:
                            break
                        if obs_rb is not None and bool(getattr(obs_rb, "observable", False)):
                            break
                    if restored_dc_any:
                        need_slice_finalize = True
                        full_normalized_valid = False
                        result = self.estimate(
                            base_plan_tables,
                            x0=(result.x if (result.x is not None and np.all(np.isfinite(result.x))) else x0),
                            verbose=verbose,
                            _defer_observability=True,
                            _weight_override=masked_weights,
                            _value_override=masked_values,
                            _shared_aat_solver=None,
                            _shared_aat_plan=shared_aat_plan,
                            _skip_terminal_alm=True,
                            _allow_bdr_coarse_stop=False,
                        )
                        cur_factor = None if bool(getattr(result, "_factor_deferred", False)) else _extract_dc_factor(result)
                        if result.converged and not bool(self._skip_post_bdr_factor_refresh):
                            _refresh_exact_factor_for_current()
        final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
        cached_bad_items_dc = (
            remap_bad_items_for_sliced_result(bad_items, active_mask, n_base)
            if full_normalized_valid
            else []
        )
        self._last_bad_data_cache = (
            (
                obj_id_key(final_res),
                float(base_threshold),
                cached_bad_items_dc,
                final_norm,
                make_weakref_or_none(final_res),
            )
            if (full_normalized_valid and final_norm is not None)
            else None
        )
        populate_bad_data_device_names(cached_bad_items_dc, self.measurement_device_names)
        populate_bad_data_device_names(bad_items, self.measurement_device_names)
        populate_bad_data_device_names(removed, self.measurement_device_names)
        return final_res, removed

    def apply_state(self, x: np.ndarray) -> None:
        """Write estimated voltages, currents and powers back to PPC arrays."""
        voltage, switch_current, dcdc_power, v_generator_power = self._unpack_state(x)
        ppc = self._dc_ppc
        bus = ppc.get("bus")
        if isinstance(bus, np.ndarray) and bus.size:
            raw_rows = self._raw_node_rows_alive.astype(np.intp, copy=False)
            raw_pos = self._raw_node_solver_pos_alive.astype(np.intp, copy=False)
            bus[raw_rows, DC_BUS_COLS["voltage"]] = voltage[raw_pos]

        if self._apply_branch_i.size:
            vi = voltage[self._apply_branch_i]
            vj = voltage[self._apply_branch_j]
            current = (vi - vj) * self._apply_branch_inv_r
            sw_pos = np.asarray(getattr(self, "_branch_switch_pos", ()), dtype=np.int64)
            if sw_pos.size == self._apply_branch_i.size and switch_current.size:
                sz_mask = (sw_pos >= 0) & (sw_pos < switch_current.size)
                if np.any(sz_mask):
                    current = current.copy()
                    current[sz_mask] = switch_current[sw_pos[sz_mask].astype(np.intp, copy=False)]
            p_from = vi * current
            p_to = -vj * current
            rows = self._branch_rows.astype(np.intp, copy=False)
            branch = ppc.get("branch")
            if isinstance(branch, np.ndarray) and branch.size:
                branch[rows, DC_BRANCH_COLS["i_p"]] = p_from
                branch[rows, DC_BRANCH_COLS["j_p"]] = p_to
                branch[rows, DC_BRANCH_COLS["current"]] = current

        if self._apply_load_pos.size:
            v = voltage[self._apply_load_pos]
            p = self._apply_load_pv0 + self._apply_load_pv1 * v + self._apply_load_pv2 * v * v
            current = np.zeros_like(p)
            np.divide(p, v, out=current, where=np.abs(v) > self.min_current_voltage)
            rows = self._load_rows.astype(np.intp, copy=False)
            load = ppc.get("load")
            if isinstance(load, np.ndarray) and load.size:
                load[rows, DC_LOAD_COLS["p"]] = p
                load[rows, DC_LOAD_COLS["current"]] = current

        if self._apply_generator_pos.size:
            v = voltage[self._apply_generator_pos]
            p = np.zeros(self._apply_generator_pos.size, dtype=np.float64)
            ctrl = self._apply_generator_ctrl
            v_mask = ctrl == DC_CTRL_V
            p_mask = ctrl == DC_CTRL_P
            i_mask = ctrl == DC_CTRL_I
            if np.any(v_mask):
                p[v_mask] = v_generator_power[self._apply_generator_v_pos[v_mask]]
            p[p_mask] = self._apply_generator_p_set[p_mask]
            p[i_mask] = self._apply_generator_i_set[i_mask] * v[i_mask]
            current = np.zeros_like(p)
            current[i_mask] = self._apply_generator_i_set[i_mask]
            derived = ~i_mask
            np.divide(
                p,
                v,
                out=current,
                where=derived & (np.abs(v) > self.min_current_voltage),
            )
            rows = self._generator_rows.astype(np.intp, copy=False)
            gen = ppc.get("gen")
            if isinstance(gen, np.ndarray) and gen.size:
                gen[rows, DC_GEN_COLS["p"]] = p
                gen[rows, DC_GEN_COLS["current"]] = current

        if self._apply_break_i.size:
            vi = voltage[self._apply_break_i]
            current = switch_current[self._apply_break_pos]
            p_from = vi * current
            rows = self._break_rows.astype(np.intp, copy=False)
            brk = ppc.get("break")
            if isinstance(brk, np.ndarray) and brk.size:
                brk[rows, DC_BREAK_COLS["p"]] = p_from
                brk[rows, DC_BREAK_COLS["current"]] = current

        if self._apply_zero_branch_i.size:
            vi = voltage[self._apply_zero_branch_i]
            current = switch_current[self._apply_zero_branch_pos]
            p_from = vi * current
            rows = self._zero_branch_rows.astype(np.intp, copy=False)
            zbr = ppc.get("zero_branch")
            if isinstance(zbr, np.ndarray) and zbr.size:
                zbr[rows, DC_ZERO_BRANCH_COLS["p"]] = p_from
                zbr[rows, DC_ZERO_BRANCH_COLS["current"]] = current

        if self._apply_dcdc_i.size:
            conv_pos = self._apply_dcdc_pos
            p_from = dcdc_power[2 * conv_pos]
            p_to = dcdc_power[2 * conv_pos + 1]
            v_from = voltage[self._apply_dcdc_i]
            v_to = voltage[self._apply_dcdc_j]
            i_from = np.zeros_like(p_from)
            i_to = np.zeros_like(p_to)
            np.divide(p_from, v_from, out=i_from, where=np.abs(v_from) > self.min_current_voltage)
            np.divide(p_to, v_to, out=i_to, where=np.abs(v_to) > self.min_current_voltage)
            rows = self._dcdc_rows.astype(np.intp, copy=False)
            dcdc = ppc.get("dcdc")
            if isinstance(dcdc, np.ndarray) and dcdc.size:
                dcdc[rows, DC_DCDC_COLS["i_p"]] = p_from
                dcdc[rows, DC_DCDC_COLS["j_p"]] = p_to
                dcdc[rows, DC_DCDC_COLS["i_c"]] = i_from
                dcdc[rows, DC_DCDC_COLS["j_c"]] = i_to

    def print_state(self, x: np.ndarray, limit: int = 20) -> None:
        voltage, switch_current, dcdc_power, v_generator_power = self._unpack_state(x)
        print("Estimated DC node voltages:")
        for pos, name in enumerate(self._node_name_by_pos[:limit]):
            print(f"  {str(name):10s} V={voltage[pos]:.9f}")
        if self.n_nodes > limit:
            print(f"  ... {self.n_nodes - limit} more nodes")

        if self._zero_branch_names.size:
            print("Estimated zero-branch currents:")
            for pos, name in enumerate(self._zero_branch_names[:limit]):
                print(f"  {str(name):10s} I={switch_current[pos]:.9f}")
            if self._zero_branch_names.size > limit:
                print(f"  ... {self._zero_branch_names.size - limit} more zero branches")
        if self._break_names.size:
            print("Estimated break currents:")
            offset = self._zero_branch_names.size
            for pos, name in enumerate(self._break_names[:limit]):
                print(f"  {str(name):10s} I={switch_current[offset + pos]:.9f}")
            if self._break_names.size > limit:
                print(f"  ... {self._break_names.size - limit} more breaks")

        if self._dcdc_names.size:
            print("Estimated DCDC port powers:")
            for pos, name in enumerate(self._dcdc_names[:limit]):
                base = 2 * pos
                print(f"  {str(name):10s} P_FROM={dcdc_power[base]:.9f} P_TO={dcdc_power[base + 1]:.9f}")
            if self._dcdc_names.size > limit:
                print(f"  ... {self._dcdc_names.size - limit} more DCDC converters")

        if self._v_generator_names.size:
            print("Estimated voltage-source generator powers:")
            for pos, name in enumerate(self._v_generator_names[:limit]):
                print(f"  {str(name):10s} P={v_generator_power[pos]:.9f}")
            if self._v_generator_names.size > limit:
                print(f"  ... {self._v_generator_names.size - limit} more voltage-source generators")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DC weighted least-squares state estimation.")
    parser.add_argument("--case", default=str(DEFAULT_CASE), help="DC network E file.")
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
    parser.add_argument("--flat-start", action="store_true", default=None, help="Use flat voltage start instead of power-flow seed.")
    parser.add_argument("--remove-bad-data", action="store_true", help="Iteratively remove the largest bad datum.")
    parser.add_argument("--print-state", action="store_true", help="Print estimated DC states.")
    parser.add_argument("--quiet", action="store_true", help="Suppress WLS iteration process output.")
    parser.add_argument("--profile", action="store_true", help="Print initialization profile timings.")
    parser.add_argument(
        "--result-mode",
        default=None,
        choices=("full", "summary", "array", "none"),
        help="SEResult payload mode: full, summary, array, or none.",
    )
    parser.add_argument("--se-result", default=None, help="Write SEResult blocks to a new E file.")
    args = parser.parse_args(argv)

    estimator = DCStateEstimator(
        e_file=Path(args.case),
        meas_file=Path(args.meas),
        tol=args.tol,
        max_iter=args.max_iter,
        diff_step=args.diff_step,
        parameter_file=Path(args.para),
        flat_start=args.flat_start,
        profile=args.profile,
        auto_prepare=False,
    )
    estimator.prepare()

    bad_threshold = estimator.params.bad_threshold if args.bad_threshold is None else args.bad_threshold
    effective_result_mode = args.result_mode if args.result_mode is not None else ("full" if args.se_result else "none")
    se_result = estimator.run(
        result_mode=effective_result_mode,
        remove_bad_data=args.remove_bad_data,
        bad_threshold=bad_threshold,
        max_remove=args.max_remove,
        max_remove_per_round=args.max_remove_per_round,
        verbose=not args.quiet,
    )
    _print_observability(estimator.observability_result)
    result = estimator.estimate_result
    removed = estimator.removed_bad_data
    if removed:
        print("Removed bad data:")
        for item in removed:
            print(f"  idx={item.measurement.idx} name={item.measurement.name} rn={item.normalized_residual:.3e}")
    bad_items = estimator.bad_items
    normalized = estimator.normalized_residual
    print(
        "State estimation: "
        f"converged={result.converged}, "
        f"iter={result.iterations}, "
        f"objective={result.objective:.6e}, "
        f"max_dx={result.max_correction:.3e}, "
        f"norm_res={result.residual_inf:.3e}"
    )
    _print_bad_data(bad_items, normalized, bad_threshold)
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
