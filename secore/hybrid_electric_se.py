"""交直流混联电侧状态估计 Mixin 引擎（AC + DC + DCACConverter 联合状态估计、补盲与坏数据辨识）。"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import (
    diags,
    eye as sparse_eye,
    hstack,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from algorithm_parameters import (
    resolve_adaptive_bad_data_caps,
    resolve_bad_data_limits,
    resolve_effective_pseudo_cap,
    resolve_severe_bad_data_burst_caps,
)
from paths import measurement_file, model_file
from efile_read import _read_efile_rows
from hybrid_lf import HybridPowerNetwork
from model.ac_array_model import (
    BRANCH_COLS as AC_BRANCH_COLS,
    BUS_COLS as AC_BUS_COLS,
    GEN_COLS as AC_GEN_COLS,
    LOAD_COLS as AC_LOAD_COLS,
    SWITCH_COLS as AC_SWITCH_COLS,
    TRANSFORMER_COLS as AC_TRANSFORMER_COLS,
    ZERO_BRANCH_COLS as AC_ZERO_BRANCH_COLS,
)
from model.hybrid_array_model import (
    DCAC_COLS,
    DCAC_AC_CONTROL_LABEL,
    DCAC_DC_CONTROL_LABEL,
    DCAC_DEVICE_TYPE_LABEL,
)
from model.dc_array_model import (
    BRANCH_COLS as DC_BRANCH_COLS,
    BUS_COLS as DC_BUS_COLS,
    CTRL_V as DC_CTRL_V,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
    SWITCH_COLS as DC_SWITCH_COLS,
    ZERO_BRANCH_COLS as DC_ZERO_BRANCH_COLS,
)
from model.ppc_topology import build_hybrid_ppc_with_topology_from_efile_rows
from model.meas_array_model import (
    attach_device_pos_from_name_arrays,
    sync_meas_ppc_from_measurement_table,
)
from model.meas_type import (
    DEVICE_TYPE_ACACConverter,
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_ACPowerBalance,
    DEVICE_TYPE_ACSwitch,
    DEVICE_TYPE_ACSwitchConstraint,
    DEVICE_TYPE_ACTransformer,
    DEVICE_TYPE_ACThreeWindingTransformer,
    DEVICE_TYPE_ACZeroBranch,
    DEVICE_TYPE_DCBreak,
    DEVICE_TYPE_DCBranch,
    DEVICE_TYPE_DCACConverter,
    DEVICE_TYPE_DCDCConverter,
    DEVICE_TYPE_DCGenerator,
    DEVICE_TYPE_DCLoad,
    DEVICE_TYPE_DCNode,
    DEVICE_TYPE_DCPowerBalance,
    DEVICE_TYPE_DCSwitch,
    DEVICE_TYPE_DCSwitchConstraint,
    DEVICE_TYPE_DCZeroBranch,
    DEVICE_TYPE_CODES,
    DEVICE_TYPE_NAMES,
    MEAS_TYPE_AC_ANGLE_IGNORED,
    MEAS_TYPE_I_AC,
    MEAS_TYPE_I_DC,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_TO,
    MEAS_TYPE_I_THIRD,
    MEAS_TYPE_P_AC,
    MEAS_TYPE_P_BALANCE,
    MEAS_TYPE_P_DC,
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_P_LOSS_BALANCE,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_P_THIRD,
    MEAS_TYPE_Q_AC,
    MEAS_TYPE_Q_BALANCE,
    MEAS_TYPE_Q_FROM,
    MEAS_TYPE_Q_GEN,
    MEAS_TYPE_Q_LOAD,
    MEAS_TYPE_Q_TO,
    MEAS_TYPE_Q_THIRD,
    MEAS_TYPE_V,
    MEAS_TYPE_V_AC,
    MEAS_TYPE_V_DC,
    MEAS_TYPE_V_FROM,
    MEAS_TYPE_V_TO,
    MEAS_TYPE_V_THIRD,
    MEAS_TYPE_V_GEN,
    MEAS_TYPE_V_LOAD,
    MEAS_TYPE_CODES,
    MEAS_TYPE_NAMES,
)
from model.meas_model import (
    BadDataItem,
    EstimateResult,
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    Measurement,
    MeasurementList,
    MeasurementTable,
    MeasurementTableView,
    ObservabilityResult,
    enrich_observability_transparency,
    TableBackedMeasurementList,
    is_pseudo_measurement,
    mark_measurement_pseudo,
    measurement_from_table_row,
    populate_bad_data_device_names,
    measurement_table_from_measurements,
    measurement_table_status_code,
    normalize_pseudo_measurement_arrays,
    print_iteration as _print_iteration,
    print_iteration_header as _print_iteration_header,
)
from secore.ac_se import (
    ACStateEstimator,
    _build_ac_se_ppc_namespace,
)
from secore.dc_se import DCStateEstimator, _build_dc_se_ppc_namespace
from secore.se_array_plan import (
    MeasurementPartitions,
    append_active_measurement_view,
    build_active_measurement_view,
    build_measurement_plan_table,
    concat_measurement_tables,
    copy_measurement_view,
    extend_measurement_partitions,
    measurement_table_take,
    partition_measurements_by_code,
    rows_by_device_type_code,
    take_measurement_view,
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
    restore_electric_bdr_runtime,
    run_electric_bdr_final_restart,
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
    apply_falsifiable_scale_memory,
    AndersonAccelerator,
    NielsenTrustRegionController,
    projected_box_kkt_residual,
    sparse_col_sq_sum,
    sparse_row_sq_sum,
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    NormalEquationSolver,
    SEScaleProfile,
    SparseJacobianBuilder,
    _normal_equation_structural_pattern,
    build_converter_current_curvature_columns,
    build_electric_measurement_group_ids,
    build_equilibrated_superlu_factor,
    build_normal_equations,
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    clone_csr_data_shallow,
    _row_weighted_sparse_matrix,
    safe_weighted_normal_rhs,
    refine_weighted_step,
    compute_active_column_degrees,
    compute_adaptive_bad_threshold,
    apply_ac_jacobian_potential_to_flow_envelope,
    apply_potential_to_rate_noise_envelope,
    compute_electric_lookahead_conjunctive_residuals,
    compute_normalized_residuals_for_bad_data,
    compute_robust_outlier_norm_floor,
    decorrelate_bad_data_candidates_one_step,
    deleted_prediction_magnitude_proxy,
    detect_active_box_pinned_cols,
    filter_batch_preserving_column_coverage,
    filter_batch_preserving_structural_rank,
    is_aat_normal_solver_available,
    is_critical_leverage_row,
    is_sparse_matrix,
    make_weakref_or_none,
    matrix_is_empty,
    measurement_leverage_for_bad_data,
    newton_lookahead_residual,
    match_obj_cache_entry,
    obj_id_key,
    observability_rank_details,
    observability_rank_rows,
    observability_weak_direction,
    partition_single_degree_critical_rows,
    robust_half_normal_scale,
    ElectricProjectionCheck,
    run_equilibrated_alm_manifold_projection,
    screen_initial_bad_data_fast,
    select_dominant_critical_outliers_for_reanchor,
    bdr_unconv_guard_enabled,
    bdr_defer_unconv_enabled,
    bdr_final_restart_enabled,
    filter_robust_state_gross_candidates,
    new_bdr_scale_memory,
    adaptive_hard_equality_weight,
    build_measurement_device_ids,
    scaled_chi2_anomaly_threshold,
    select_independent_bad_data_batch,
    select_tight_equality_rows,
    solve_box_pinned_normal_equations,
    solve_woodbury_after_row_removal,
    sparse_structural_rank,
    targeted_redundancy_count,
    unanchored_voltage_island_state_indices,
    unmask_pseudo_paired_gross_errors,
    warn_suppressed_exception,
)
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
from secore.se_electric_base import BaseElectricStateEstimator
from secore.se_result import (
    SEResult,
    build_seresult_full_from_table,
    build_seresult_summary_from_table,
    normalize_seresult_result_mode,
)
from secore.state_metadata import StateMeta, state_labels_from_metadata, state_meta_at


DEFAULT_CASE = model_file("hybrid", "qinling.e")
DEFAULT_MEAS = measurement_file("hybrid", "qinling.meas")


# 混联网的即时与延后投影必须同时保留显式负荷平衡行（权重 50），仅剔除极弱软平衡。
_HYBRID_BALANCE_MIN_WEIGHT = 10.0


def _hybrid_fallback_cap_guard_enabled() -> bool:
    """交直流混合网 BDR 兜底初值限步截断防空转守卫开关（环境变量 ``SE_HYBRID_FALLBACK_CAP_GUARD``，默认开启）。

    当删坏试探因当前解不可温启动而退回兜底初值（平启动或旧锚点），且在限步截断内目标函数仍明显高于
    当前深层解（``cur_obj > 1.05 * prev_obj``）时，跳过必败的半批平启动重试与连续单删平启动空转，
    同时避免把受截断连累的候选量测误加入永久保护集。
    """
    return str(os.environ.get("SE_HYBRID_FALLBACK_CAP_GUARD", "1")).strip().lower() not in ("0", "false", "off", "no")



def _measurement_table_from_measurements(measurements: Sequence[Measurement]):
    return measurement_table_from_measurements(
        measurements,
        device_type_codes=DEVICE_TYPE_CODES,
    )


class _SELightweightHybridNetwork(SimpleNamespace):
    @property
    def total_nodes(self) -> int:
        return _side_alive_node_count(getattr(self, "ac", None)) + _side_alive_node_count(getattr(self, "dc", None))

    def prepare(self, verbose: bool = True):
        return [], [], [], []

    def check_topology(self):
        return [], [], [], []


def _side_topology(side):
    if side is None:
        return None
    topology = getattr(side, "topology", None) or getattr(side, "_topology_arrays", None)
    if topology is not None:
        return topology
    ppc = getattr(side, "ppc", None)
    return ppc.get("_topology_arrays") if isinstance(ppc, dict) else None


def _side_alive_node_count(side) -> int:
    topology = _side_topology(side)
    if topology is not None:
        bus_alive = getattr(topology, "bus_alive_mask", None)
        if bus_alive is not None:
            return int(np.count_nonzero(np.asarray(bus_alive, dtype=bool)))
        node_alive = getattr(topology, "node_alive_mask", None)
        if node_alive is not None:
            return int(np.count_nonzero(np.asarray(node_alive, dtype=bool)))
    nodes = getattr(side, "nodes", None)
    if nodes is not None:
        return sum(1 for node in nodes if getattr(node, "is_alive", True))
    ppc = getattr(side, "ppc", None)
    bus = ppc.get("bus") if isinstance(ppc, dict) else None
    return int(np.asarray(bus).shape[0]) if isinstance(bus, np.ndarray) else 0


def _side_has_alive_nodes(side) -> bool:
    return _side_alive_node_count(side) > 0


def _side_alive_node_lookup(side) -> Dict[int, bool]:
    topology = _side_topology(side)
    if topology is not None:
        node_ids = getattr(topology, "node_ids", None)
        node_alive = getattr(topology, "node_alive_mask", None)
        if node_ids is not None and node_alive is not None:
            ids = np.asarray(node_ids, dtype=np.int64)
            alive = np.asarray(node_alive, dtype=bool)
            if ids.size == alive.size:
                return {int(idx): bool(flag) for idx, flag in zip(ids, alive)}
    node_dict = getattr(side, "node_dict", None)
    if isinstance(node_dict, dict):
        return {int(idx): bool(getattr(node, "is_alive", True)) for idx, node in node_dict.items()}
    return {}


def _build_se_dcac_converters(ppc: Dict) -> List[SimpleNamespace]:
    rows = np.asarray(ppc.get("dcac", np.zeros((0, len(DCAC_COLS)), dtype=np.float64)))
    n_rows = int(rows.shape[0]) if rows.ndim == 2 else 0
    if n_rows == 0:
        return []
    names = ppc.get("dcac_name")
    has_names = names is not None and len(names) == n_rows
    c_idx = rows[:, DCAC_COLS["idx"]].astype(np.int64, copy=False).tolist()
    c_ac_node = rows[:, DCAC_COLS["ac_node"]].astype(np.int64, copy=False).tolist()
    c_dc_node = rows[:, DCAC_COLS["dc_node"]].astype(np.int64, copy=False).tolist()
    c_r1 = rows[:, DCAC_COLS["r1"]].astype(np.float64, copy=False).tolist()
    c_r2 = rows[:, DCAC_COLS["r2"]].astype(np.float64, copy=False).tolist()
    c_ac_ctrl = rows[:, DCAC_COLS["ac_control_type"]].astype(np.int64, copy=False).tolist()
    c_dc_ctrl = rows[:, DCAC_COLS["dc_control_type"]].astype(np.int64, copy=False).tolist()
    c_p_ac_set = rows[:, DCAC_COLS["p_ac_set"]].astype(np.float64, copy=False).tolist()
    c_p_dc_set = rows[:, DCAC_COLS["p_dc_set"]].astype(np.float64, copy=False).tolist()
    c_q_ac_set = rows[:, DCAC_COLS["q_ac_set"]].astype(np.float64, copy=False).tolist()
    c_v_ac_set = rows[:, DCAC_COLS["v_ac_set"]].astype(np.float64, copy=False).tolist()
    c_v_dc_set = rows[:, DCAC_COLS["v_dc_set"]].astype(np.float64, copy=False).tolist()
    c_run_stat = rows[:, DCAC_COLS["run_stat"]].astype(np.int64, copy=False).tolist()
    c_dc_p = rows[:, DCAC_COLS["dc_p"]].astype(np.float64, copy=False).tolist()
    c_ac_p = rows[:, DCAC_COLS["ac_p"]].astype(np.float64, copy=False).tolist()
    c_ac_q = rows[:, DCAC_COLS["ac_q"]].astype(np.float64, copy=False).tolist()
    c_dc_i = rows[:, DCAC_COLS["dc_i"]].astype(np.float64, copy=False).tolist()
    c_ac_i = rows[:, DCAC_COLS["ac_i"]].astype(np.float64, copy=False).tolist()
    c_dev_type = rows[:, DCAC_COLS["dev_type"]].astype(np.int64, copy=False).tolist()
    name_list = (
        [str(v) if v is not None and str(v) else f"dcac_{idx}" for v, idx in zip(names, c_idx)]
        if has_names
        else [f"dcac_{idx}" for idx in c_idx]
    )
    ac_ctrl_get = DCAC_AC_CONTROL_LABEL.get
    dc_ctrl_get = DCAC_DC_CONTROL_LABEL.get
    dev_type_get = DCAC_DEVICE_TYPE_LABEL.get
    return [
        SimpleNamespace(
            idx=idx,
            name=name,
            ac_node=ac_node,
            dc_node=dc_node,
            r1=r1,
            r2=r2,
            ac_control_type=ac_ctrl_get(ac_ctrl, "NONE"),
            dc_control_type=dc_ctrl_get(dc_ctrl, "NONE"),
            p_ac_set=p_ac_set,
            p_dc_set=p_dc_set,
            q_ac_set=q_ac_set,
            v_ac_set=v_ac_set,
            v_dc_set=v_dc_set,
            run_stat=run_stat,
            dc_p=dc_p,
            ac_p=ac_p,
            ac_q=ac_q,
            dc_i=dc_i,
            ac_i=ac_i,
            dev_type=dev_type_get(dev_type, "DCACConverter"),
            ac_node_obj=None,
            dc_node_obj=None,
            ac_isl_obj=None,
            dc_isl_obj=None,
            hybrid_isl=0,
            hybrid_isl_obj=None,
            is_alive=False,
        )
        for (
            idx, name, ac_node, dc_node, r1, r2, ac_ctrl, dc_ctrl,
            p_ac_set, p_dc_set, q_ac_set, v_ac_set, v_dc_set,
            run_stat, dc_p, ac_p, ac_q, dc_i, ac_i, dev_type,
        ) in zip(
            c_idx, name_list, c_ac_node, c_dc_node, c_r1, c_r2, c_ac_ctrl, c_dc_ctrl,
            c_p_ac_set, c_p_dc_set, c_q_ac_set, c_v_ac_set, c_v_dc_set,
            c_run_stat, c_dc_p, c_ac_p, c_ac_q, c_dc_i, c_ac_i, c_dev_type,
        )
    ]


def _assign_se_converter_topology(network: _SELightweightHybridNetwork) -> None:
    # Converter node/island object links are unused by the array-mode SE path
    # (only the load-flow path consumes them, and it wires its own). Alive flags
    # are derived from the topology arrays via the side alive lookups, so this
    # avoids touching ``network.dc.node_dict`` and keeps the DC object graph
    # unmaterialized for hybrid cold starts.
    ac_alive = _side_alive_node_lookup(network.ac)
    dc_alive = _side_alive_node_lookup(network.dc)
    for conv in network.dcac_converters:
        conv.ac_node_obj = None
        conv.dc_node_obj = None
        conv.ac_isl_obj = None
        conv.dc_isl_obj = None
        conv.is_alive = bool(
            int(getattr(conv, "run_stat", 1)) == 1
            and ac_alive.get(int(conv.ac_node), False)
            and dc_alive.get(int(conv.dc_node), False)
        )


def _build_hybrid_se_network_from_ppc(ppc: Dict) -> _SELightweightHybridNetwork:
    ac_network = (
        _build_ac_se_ppc_namespace(ppc["ac"], Path(ppc["source"]) if ppc.get("source") else None)
        if ppc.get("ac") is not None else _empty_se_side(ppc["base"])
    )
    dc_network = (
        _build_dc_se_ppc_namespace(ppc["dc"])
        if ppc.get("dc") is not None else _empty_se_side(ppc["base"])
    )
    network = _SELightweightHybridNetwork(
        _se_lightweight=True,
        ac=ac_network,
        dc=dc_network,
        dcac_converters=_build_se_dcac_converters(ppc),
        hybrid_islands=[],
        ppc=ppc,
        _ac_ppc=ppc["ac"],
        _dc_ppc=ppc["dc"],
    )
    base = ppc["base"]
    network.p_base = float(base["p_base"])
    network.u_scale = float(base["u_scale"])
    network.p_scale = float(base["p_scale"])
    network.i_scale = float(base["i_scale"])
    network.p_base_kW = float(base["p_base_kW"])
    if ppc.get("multi_energy") is not None:
        network.multi_energy = ppc["multi_energy"]
    _assign_se_converter_topology(network)
    return network


def _detect_se_rows_kind(rows) -> str:
    has_ac = bool(rows.get("ACNode", {}).get("rows"))
    has_dc = bool(rows.get("DCNode", {}).get("rows"))
    has_dcac = bool(rows.get("DCACConverter", {}).get("rows"))
    if has_dcac or (has_ac and has_dc):
        return "hybrid"
    if has_ac:
        return "ac"
    if has_dc:
        return "dc"
    if any(
        bool(rows.get(f"{prefix}Node", {}).get("rows"))
        for prefix in ("Heat", "Gas", "Hydro", "Steam", "Water")
    ):
        return "fluid"
    return "hybrid"


def _empty_se_side(base: Dict) -> SimpleNamespace:
    return SimpleNamespace(
        _se_lightweight=True,
        ppc=None,
        base=base,
        topology=None,
        _topology_arrays=None,
        p_base=float(base.get("p_base", 1.0)),
        p_base_kW=float(base.get("p_base_kW", base.get("p_base", 1.0))),
        u_scale=float(base.get("u_scale", 1.0)),
        p_scale=float(base.get("p_scale", 1.0)),
        i_scale=float(base.get("i_scale", 1.0)),
        nodes=[],
        node_dict={},
    )


def _build_se_network_from_fluid_only(file_name) -> _SELightweightHybridNetwork:
    base = {
        "p_base": 1.0,
        "p_base_kW": 1.0,
        "u_scale": 1.0,
        "p_scale": 1.0,
        "i_scale": 1.0,
    }
    return _SELightweightHybridNetwork(
        _se_lightweight=True,
        ac=_empty_se_side(base),
        dc=_empty_se_side(base),
        dcac_converters=[],
        hybrid_islands=[],
        ppc={
            "format": "hybrid_ppc_v1",
            "source": str(Path(file_name).resolve()),
            "base": base,
            "ac": None,
            "dc": None,
        },
        _ac_ppc=None,
        _dc_ppc=None,
        p_base=1.0,
        p_base_kW=1.0,
        u_scale=1.0,
        p_scale=1.0,
        i_scale=1.0,
    )


class _HybridStateLabelSlice:
    __slots__ = ("_parent", "_start", "_stop", "_step")

    def __init__(self, parent, start: int, stop: int, step: int):
        self._parent = parent
        self._start = int(start)
        self._stop = int(stop)
        self._step = int(step)

    def __len__(self) -> int:
        return len(range(self._start, self._stop, self._step))

    def __iter__(self):
        for pos in range(self._start, self._stop, self._step):
            yield self._parent[pos]

    def __getitem__(self, key):
        values = range(self._start, self._stop, self._step)
        if isinstance(key, slice):
            sub = values[key]
            return _HybridStateLabelSlice(self._parent, sub.start, sub.stop, sub.step)
        return self._parent[values[int(key)]]

    def __contains__(self, value) -> bool:
        return any(label == value for label in self)

    def __eq__(self, other) -> bool:
        return list(self) == list(other)

    def index(self, value) -> int:
        for pos, label in enumerate(self):
            if label == value:
                return pos
        raise ValueError(f"{value!r} is not in state labels")


class _HybridStateLabelView:
    __slots__ = ("ac_n", "dc_n", "dcac_names", "dcac_start", "n_state", "_ac_arrays", "_dc_arrays")

    def __init__(self, ac_n: int, dc_n: int, dcac_names: Sequence[str]):
        self.ac_n = int(ac_n)
        self.dc_n = int(dc_n)
        self.dcac_names = tuple(str(name) for name in dcac_names)
        self.dcac_start = self.ac_n + self.dc_n
        self.n_state = self.dcac_start + 3 * len(self.dcac_names)
        self._ac_arrays = None
        self._dc_arrays = None

    def __len__(self) -> int:
        return self.n_state

    def _label_at(self, pos: int) -> str:
        if pos < self.ac_n:
            if self._ac_arrays is not None:
                return self._sub_label(self._ac_arrays, pos, "ac")
            return f"AC_STATE:{pos}"
        if pos < self.dcac_start:
            if self._dc_arrays is not None:
                return self._sub_label(self._dc_arrays, pos - self.ac_n, "dc")
            return f"DC_STATE:{pos - self.ac_n}"
        local = pos - self.dcac_start
        name = self.dcac_names[local // 3]
        kind = local % 3
        if kind == 0:
            return f"DCAC_P_DC:{name}"
        if kind == 1:
            return f"DCAC_P_AC:{name}"
        return f"DCAC_Q_AC:{name}"

    @staticmethod
    def _sub_label(arrays, pos: int, side: str) -> str:
        kind = str(arrays["kind"][pos])
        prefixes = (HybridElectricEstimatorMixin._AC_STATE_META_PREFIX_BY_KIND if side == "ac"
                    else HybridElectricEstimatorMixin._DC_STATE_META_PREFIX_BY_KIND)
        prefix = prefixes.get(kind)
        if prefix is None:
            if side == "ac" and kind in ("zero_current", "break_current"):
                prefix = "AC_I_RE" if arrays["component"][pos] == "re" else "AC_I_IM"
            else:
                prefix = f"{side.upper()}_{kind.upper()}"
        return f"{prefix}:{arrays['device_name'][pos]}"

    def __getitem__(self, key):
        if isinstance(key, slice):
            indices = range(self.n_state)[key]
            return _HybridStateLabelSlice(self, indices.start, indices.stop, indices.step)
        pos = int(key)
        if pos < 0:
            pos += self.n_state
        if pos < 0 or pos >= self.n_state:
            raise IndexError("state label index out of range")
        return self._label_at(pos)

    def __iter__(self):
        for pos in range(self.n_state):
            yield self._label_at(pos)

    def __contains__(self, value) -> bool:
        return any(label == value for label in self)

    def __eq__(self, other) -> bool:
        return list(self) == list(other)

    def index(self, value) -> int:
        for pos, label in enumerate(self):
            if label == value:
                return pos
        raise ValueError(f"{value!r} is not in state labels")


class _HybridStateSideView:
    __slots__ = ("ac_n", "dc_n", "hybrid_n", "n_state")

    def __init__(self, ac_n: int, dc_n: int, hybrid_n: int):
        self.ac_n = int(ac_n)
        self.dc_n = int(dc_n)
        self.hybrid_n = int(hybrid_n)
        self.n_state = self.ac_n + self.dc_n + self.hybrid_n

    def __len__(self) -> int:
        return self.n_state

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[pos] for pos in range(self.n_state)[key]]
        pos = int(key)
        if pos < 0:
            pos += self.n_state
        if pos < 0 or pos >= self.n_state:
            raise IndexError("state side index out of range")
        if pos < self.ac_n:
            return "ac"
        if pos < self.ac_n + self.dc_n:
            return "dc"
        if pos < self.n_state:
            return "hybrid"
        raise IndexError("state side index out of range")

    def __iter__(self):
        for _ in range(self.ac_n):
            yield "ac"
        for _ in range(self.dc_n):
            yield "dc"
        for _ in range(self.hybrid_n):
            yield "hybrid"


class _DelegatedSequenceView:
    __slots__ = ("_delegate", "_attr")

    def __init__(self, delegate, attr: str):
        self._delegate = delegate
        self._attr = str(attr)

    def _target(self):
        return getattr(self._delegate, self._attr)

    def __len__(self) -> int:
        n_state = getattr(self._delegate, "n_state", None)
        if self._attr in {"state_labels", "state_meta"} and n_state is not None:
            return int(n_state)
        return len(self._target())

    def __getitem__(self, key):
        return self._target()[key]

    def __iter__(self):
        return iter(self._target())

    def __contains__(self, value) -> bool:
        return value in self._target()

    def __eq__(self, other) -> bool:
        try:
            return list(self._target()) == list(other)
        except TypeError:
            return False


def _state_meta_from_arrays(arrays: Optional[Dict[str, np.ndarray]], pos: int) -> Optional[StateMeta]:
    if arrays is None:
        return None
    pos = int(pos)
    kind = np.asarray(arrays.get("kind", np.asarray([], dtype=object)), dtype=object)
    if not 0 <= pos < kind.size:
        return None
    return StateMeta(
        str(np.asarray(arrays.get("side", np.asarray([], dtype=object)), dtype=object)[pos]),
        str(kind[pos]),
        str(np.asarray(arrays.get("device_type", np.asarray([], dtype=object)), dtype=object)[pos]),
        str(np.asarray(arrays.get("device_name", np.asarray([], dtype=object)), dtype=object)[pos]),
        terminal=str(np.asarray(arrays.get("terminal", np.asarray([], dtype=object)), dtype=object)[pos]),
        component=str(np.asarray(arrays.get("component", np.asarray([], dtype=object)), dtype=object)[pos]),
        legacy_label=str(np.asarray(arrays.get("legacy_label", np.asarray([], dtype=object)), dtype=object)[pos]),
        device_pos=int(np.asarray(arrays.get("device_pos", np.asarray([], dtype=np.int64)), dtype=np.int64)[pos]),
        device_type_code=int(np.asarray(arrays.get("device_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)[pos]),
        meas_type_code=int(np.asarray(arrays.get("meas_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)[pos]),
    )


def _state_meta_from_estimator_arrays(estimator, pos: int) -> Optional[StateMeta]:
    if estimator is None:
        return None
    arrays_ref = getattr(estimator, "_state_meta_arrays_ref", None)
    if callable(arrays_ref):
        meta = _state_meta_from_arrays(arrays_ref(), pos)
        if meta is not None:
            return meta
    return state_meta_at(getattr(estimator, "state_meta", ()), int(pos))


class _HybridStateMetaView:
    __slots__ = ("_labels", "_ac_estimator", "_dc_estimator", "_ac_arrays", "_dc_arrays")

    def __init__(self, labels: _HybridStateLabelView, ac_estimator=None, dc_estimator=None):
        self._labels = labels
        self._ac_estimator = ac_estimator
        self._dc_estimator = dc_estimator
        ac_arrays_ref = getattr(ac_estimator, "_state_meta_arrays_ref", None)
        dc_arrays_ref = getattr(dc_estimator, "_state_meta_arrays_ref", None)
        self._ac_arrays = ac_arrays_ref() if callable(ac_arrays_ref) else None
        self._dc_arrays = dc_arrays_ref() if callable(dc_arrays_ref) else None

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[pos] for pos in range(len(self))[key]]
        pos = int(key)
        labels = self._labels
        if pos < 0:
            pos += len(labels)
        if pos < 0 or pos >= len(labels):
            raise IndexError("state metadata index out of range")
        if pos < labels.ac_n:
            meta = _state_meta_from_arrays(self._ac_arrays, pos)
            if meta is None:
                meta = _state_meta_from_estimator_arrays(self._ac_estimator, pos)
            if meta is not None:
                return HybridElectricEstimatorMixin._ac_sub_state_meta_to_hybrid(meta)
            return StateMeta("ac", "sub_state", "ACSubsystem", str(pos), legacy_label=labels[pos])
        if pos < labels.dcac_start:
            local = pos - labels.ac_n
            meta = _state_meta_from_arrays(self._dc_arrays, local)
            if meta is None:
                meta = _state_meta_from_estimator_arrays(self._dc_estimator, local)
            if meta is not None:
                return HybridElectricEstimatorMixin._dc_sub_state_meta_to_hybrid(meta)
            return StateMeta("dc", "sub_state", "DCSubsystem", str(local), legacy_label=labels[pos])
        local = pos - labels.dcac_start
        conv_pos = local // 3
        name = labels.dcac_names[conv_pos]
        kind = local % 3
        if kind == 0:
            return StateMeta("hybrid", "dcac_p_dc", "DCACConverter", name, terminal="dc", component="p", legacy_label=labels[pos], device_pos=conv_pos, device_type_code=DEVICE_TYPE_DCACConverter, meas_type_code=MEAS_TYPE_P_DC)
        if kind == 1:
            return StateMeta("hybrid", "dcac_p_ac", "DCACConverter", name, terminal="ac", component="p", legacy_label=labels[pos], device_pos=conv_pos, device_type_code=DEVICE_TYPE_DCACConverter, meas_type_code=MEAS_TYPE_P_AC)
        return StateMeta("hybrid", "dcac_q_ac", "DCACConverter", name, terminal="ac", component="q", legacy_label=labels[pos], device_pos=conv_pos, device_type_code=DEVICE_TYPE_DCACConverter, meas_type_code=MEAS_TYPE_Q_AC)

    def __iter__(self):
        for pos in range(len(self)):
            yield self[pos]




class HybridElectricEstimatorMixin(BaseElectricStateEstimator):
    """交直流混联电侧状态估计与坏数据辨识核心 Mixin（由 HybridStateEstimator 继承组合）。"""
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    BDR_NEWTON_LOOKAHEAD = True
    _ac_sub_estimator = None
    _active_measurement_source_count = None
    _active_measurement_source_table = None
    _array_only_estimate_result = False
    _bad_data_fast_final_verify = False
    _bdr_bucket_scale_memory = None
    _bdr_iter_accum = None
    _bdr_update_scale_memory = False
    _compatibility_device_views_ready = False
    _dc_sub_estimator = None
    _delegate_estimator = None
    _direct_delegate_fast_path = False
    _excluded_reference_idx = None
    _flat_state_cache_ready = False
    _fluid_only = False
    _in_hyb_dc_hot_escape = False
    _in_hyb_endgame_polish = False
    _in_hyb_ghost_escape = False
    _jacobian_builder = None
    _last_adaptive_bad_threshold = None
    _last_estimate_aat_runtime = None
    _last_estimate_cholmod_factor = None
    _last_estimate_linear_factor = None
    _last_factor_snapshot = None
    _last_leverage_cache = None
    _lazy_state_layout = False
    _measurement_device_pos_name_attach_count = -1
    _measurement_device_pos_populated_count = -1
    _measurements_normalized = False
    _observability_matrix_cache = None
    _power_flow_state_cache_ready = False
    _prepare_defer_finalize = False
    _raw_input_max_idx = 0
    _skip_post_bdr_factor_refresh = False
    _source_measurement_table = None
    _sub_estimators_enabled = False
    _sub_measurement_source_rows_by_side = None
    _sub_measurement_sources_by_side = None
    _sub_measurement_summary_attrs_by_side = None
    ac_n_state = None
    active_measurement_rows = None
    dc_n_state = None
    dc_state_slice = None
    dc_voltage_state_col = ()
    dcac_p_dc_state_col = None
    electric_state_count = 0
    hybrid_meas = None
    matrix_dump_dir = None
    min_current_voltage = 1e-06
    multi_energy_estimate_result = None
    observability_result = None
    pseudo_measurement_weight_pq = 0.01
    targeted_observability_pseudo_count = 0
    targeted_pseudo_measurement_redundancy_ratio = 0.0
    voltage_floor = 0.0

    @staticmethod
    def _load_network(e_file: Path) -> HybridPowerNetwork:
        efile_rows = _read_efile_rows(e_file)
        ppc = build_hybrid_ppc_with_topology_from_efile_rows(e_file, efile_rows)
        return _build_hybrid_se_network_from_ppc(ppc)

    def _initial_measurement_sources_by_side(self) -> Dict[str, List[Measurement]]:
        sources_by_side = self._sub_measurement_sources_by_side
        rows_by_side = self._sub_measurement_source_rows_by_side
        if sources_by_side is None or rows_by_side is None:
            partitions = partition_measurements_by_code(
                self.measurements,
                self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE,
                table_builder=_measurement_table_from_measurements,
                as_view=False,
                sides=("ac", "dc", "hybrid"),
            )
            sources_by_side = partitions.measurements
            self._sub_measurement_sources_by_side = sources_by_side
            self._sub_measurement_source_rows_by_side = partitions.rows
            self._sub_measurement_source_count = len(self.measurements)
        return sources_by_side

    def _measurements_for_sub_estimator(self, side: str, share_measurements: bool):
        if share_measurements and self._is_uncoupled_single_side(side):
            meas_ppc = getattr(self, "meas_ppc", None)
            if isinstance(meas_ppc, dict):
                return meas_ppc
            return self.measurements
        sources = self._initial_measurement_sources_by_side().get(side, ())
        defer_finalize = getattr(self, "network", None) is not None and self._defer_sub_prepare_finalize()
        if share_measurements or defer_finalize:
            return sources
        return copy_measurement_view(sources)

    def _defer_sub_prepare_finalize(self) -> bool:
        if self._prepare_defer_finalize:
            return True
        if self._is_uncoupled_single_side("ac") or self._is_uncoupled_single_side("dc"):
            return False
        has_ac = _side_has_alive_nodes(getattr(self.network, "ac", None))
        has_dc = _side_has_alive_nodes(getattr(self.network, "dc", None))
        return bool(has_ac and has_dc)

    @staticmethod
    def _has_alive_dcac_converters(network) -> bool:
        convs = getattr(network, "dcac_converters", None)
        if not convs:
            return False
        for c in convs:
            if int(getattr(c, "run_stat", 1)) == 1 and bool(getattr(c, "is_alive", True)):
                return True
        return False

    def _is_uncoupled_single_side(self, side: str) -> bool:
        if self._has_alive_dcac_converters(self.network):
            return False
        has_ac = _side_has_alive_nodes(getattr(self.network, "ac", None))
        has_dc = _side_has_alive_nodes(getattr(self.network, "dc", None))
        if side == "ac":
            return has_ac and not has_dc
        if side == "dc":
            return has_dc and not has_ac
        return False

    def _defer_sub_active_measurement_preparation(self) -> bool:
        if not getattr(self, '_prepare_active_measurements', True):
            return True
        has_ac = _side_has_alive_nodes(getattr(self.network, "ac", None))
        has_dc = _side_has_alive_nodes(getattr(self.network, "dc", None))
        has_coupling = self._has_alive_dcac_converters(self.network)
        return bool(self.flat_start and (has_coupling or (has_ac and has_dc)))

    def _sub_power_flow_linear_solver(self) -> Optional[str]:
        if self.power_flow_linear_solver:
            return self.power_flow_linear_solver
        has_dc = _side_has_alive_nodes(getattr(self.network, "dc", None))
        has_coupling = bool(getattr(self.network, "dcac_converters", None))
        return "umfpack" if has_dc or has_coupling else None

    def _install_dcac_external_voltage_controls_on_sub_ppc(self) -> None:
        """与潮流引擎 HybridPowerFlowCalc 对齐：将活跃 DCACConverter 的交/直流定压控制端写入子网 ppc，
        确保 AC/DC 状态估计小阻抗安全归零筛选与潮流引擎 100% 一致。
        """
        dcac_convs = getattr(self.network, "dcac_converters", None) or ()
        if not dcac_convs:
            return
        ac_net = getattr(self.network, "ac", None)
        dc_net = getattr(self.network, "dc", None)
        ac_ppc = getattr(ac_net, "ppc", None) if ac_net is not None else None
        dc_ppc = getattr(dc_net, "ppc", None) if dc_net is not None else None
        ac_v_ids = []
        dc_v_ids = []
        for conv in dcac_convs:
            if int(getattr(conv, "run_stat", 1) or 0) != 1:
                continue
            ac_ctrl = str(getattr(conv, "ac_control_type", "") or "").strip().upper()
            dc_ctrl = str(getattr(conv, "dc_control_type", "") or "").strip().upper()
            if ac_ctrl in {"PV", "PH"}:
                ac_node_i = int(getattr(conv, "ac_node", -1))
                if ac_node_i >= 0:
                    ac_v_ids.append(ac_node_i)
            if dc_ctrl == "V":
                dc_node_i = int(getattr(conv, "dc_node", -1))
                if dc_node_i >= 0:
                    dc_v_ids.append(dc_node_i)
        if isinstance(ac_ppc, dict) and ac_v_ids:
            prev_ac = np.asarray(ac_ppc.get("_external_voltage_control_node_ids", ()), dtype=np.int64)
            merged_ac = np.unique(np.concatenate((prev_ac, np.asarray(ac_v_ids, dtype=np.int64))))
            ac_ppc["_external_voltage_control_node_ids"] = merged_ac
        if isinstance(dc_ppc, dict) and dc_v_ids:
            prev_dc = np.asarray(dc_ppc.get("_external_dc_voltage_control_node_ids", ()), dtype=np.int64)
            merged_dc = np.unique(np.concatenate((prev_dc, np.asarray(dc_v_ids, dtype=np.int64))))
            dc_ppc["_external_dc_voltage_control_node_ids"] = merged_dc

    def _build_ac_sub_estimator(self) -> Optional[ACStateEstimator]:
        if not _side_has_alive_nodes(getattr(self.network, "ac", None)):
            return None
        self._install_dcac_external_voltage_controls_on_sub_ppc()
        reuse_loaded = True
        defer_active = reuse_loaded and self._defer_sub_active_measurement_preparation()
        defer_finalize = reuse_loaded and self._defer_sub_prepare_finalize()
        share_measurements = defer_active or (reuse_loaded and self._is_uncoupled_single_side("ac"))
        try:
            estimator = ACStateEstimator(
                e_file=self.e_file,
                meas_file=self.meas_file,
                tol=self.tol,
                max_iter=self.max_iter,
                diff_step=self.diff_step,
                flat_start=self.flat_start,
                parameters=self.params,
                network=self.network.ac if reuse_loaded else None,
                matrix_dump_dir=None if self.matrix_dump_dir is None else self.matrix_dump_dir / "ac",
                measurements=self._measurements_for_sub_estimator("ac", share_measurements) if reuse_loaded else None,
                prepare_active_measurements=not defer_active,
                defer_prepare_finalize=defer_finalize,
                profile=self.profile_enabled,
                auto_prepare=False,
                power_flow_linear_solver=self._sub_power_flow_linear_solver(),
            )
            estimator._excluded_reference_idx = self._excluded_reference_idx
            estimator.prepare()
            return estimator
        except RuntimeError as exc:
            if "No alive AC nodes" in str(exc):
                return None
            raise

    def _build_dc_sub_estimator(self) -> Optional[DCStateEstimator]:
        if not _side_has_alive_nodes(getattr(self.network, "dc", None)):
            return None
        self._install_dcac_external_voltage_controls_on_sub_ppc()
        reuse_loaded = True
        defer_active = reuse_loaded and self._defer_sub_active_measurement_preparation()
        defer_finalize = reuse_loaded and self._defer_sub_prepare_finalize()
        share_measurements = defer_active or (reuse_loaded and self._is_uncoupled_single_side("dc"))
        try:
            estimator = DCStateEstimator(
                e_file=self.e_file,
                meas_file=self.meas_file,
                tol=self.tol,
                max_iter=self.max_iter,
                diff_step=self.diff_step,
                flat_start=self.flat_start,
                parameters=self.params,
                network=self.network.dc if reuse_loaded else None,
                matrix_dump_dir=None if self.matrix_dump_dir is None else self.matrix_dump_dir / "dc",
                measurements=self._measurements_for_sub_estimator("dc", share_measurements) if reuse_loaded else None,
                prepare_active_measurements=not defer_active,
                defer_prepare_finalize=defer_finalize,
                profile=self.profile_enabled,
                auto_prepare=False,
                power_flow_linear_solver=self._sub_power_flow_linear_solver(),
            )
            estimator._excluded_reference_idx = self._excluded_reference_idx
            estimator.prepare()
            return estimator
        except RuntimeError as exc:
            if "No alive DC nodes" in str(exc):
                return None
            raise

    def _build_device_maps(self, *, install_views: bool = True) -> None:
        if hasattr(self, "_hybrid_converter_device_key_array_cache"):
            delattr(self, "_hybrid_converter_device_key_array_cache")
        self.dcac_converters = sorted(
            (
                conv
                for conv in getattr(self.network, "dcac_converters", [])
                if getattr(conv, "is_alive", False)
            ),
            key=lambda item: item.idx,
        )
        if install_views:
            self._link_converter_endpoint_nodes()

    def _link_converter_endpoint_nodes(self) -> None:
        """仅为交直流换流器端点挂载轻量节点视图，避免急切构建全网兼容设备列表。"""
        if not self.dcac_converters:
            return
        if self._compatibility_device_views_ready:
            ac_map = self.ac_node_by_idx
            dc_map = self.dc_node_by_idx
            for conv in self.dcac_converters:
                conv.ac_node_obj = ac_map.get(int(conv.ac_node))
                conv.dc_node_obj = dc_map.get(int(conv.dc_node))
            return
        net = getattr(self, "network", None)
        ac_ppc = getattr(net, "_ac_ppc", None)
        dc_ppc = getattr(net, "_dc_ppc", None)

        def _build_selected_nodes(ppc, cols, wanted_ids, ac_side: bool) -> Dict[int, SimpleNamespace]:
            if not isinstance(ppc, dict) or not wanted_ids:
                return {}
            table = np.asarray(ppc.get("bus", np.zeros((0, len(cols)))), dtype=np.float64)
            if table.ndim != 2 or table.shape[0] == 0:
                return {}
            bus_ids = table[:, cols["idx"]].astype(np.int64, copy=False)
            wanted_arr = np.unique(np.asarray(wanted_ids, dtype=np.int64))
            matches = np.flatnonzero(np.isin(bus_ids, wanted_arr))
            if matches.size == 0:
                return {}
            sel_ids = bus_ids[matches].tolist()
            sel_vbase = table[matches, cols["vbase"]].tolist()
            sel_v = table[matches, cols["voltage"]].tolist()
            sel_stat = table[matches, cols["run_stat"]].astype(np.int64, copy=False).tolist()
            raw_names = ppc.get("bus_name", ())
            if len(raw_names) == int(table.shape[0]):
                sel_names = [
                    str(raw_names[pos]) if raw_names[pos] is not None else f"bus_{idx_val}"
                    for pos, idx_val in zip(matches.tolist(), sel_ids)
                ]
            else:
                sel_names = [f"bus_{idx_val}" for idx_val in sel_ids]
            if ac_side:
                sel_ang = table[matches, cols["angle"]].tolist()
                return {
                    idx_val: SimpleNamespace(
                        idx=idx_val,
                        name=name_val,
                        vbase=vb_val,
                        voltage=v_val,
                        run_stat=st_val,
                        is_alive=(st_val == 1),
                        angle=ang_val,
                    )
                    for idx_val, name_val, vb_val, v_val, st_val, ang_val in zip(
                        sel_ids, sel_names, sel_vbase, sel_v, sel_stat, sel_ang
                    )
                }
            return {
                idx_val: SimpleNamespace(
                    idx=idx_val,
                    name=name_val,
                    vbase=vb_val,
                    voltage=v_val,
                    run_stat=st_val,
                    is_alive=(st_val == 1),
                )
                for idx_val, name_val, vb_val, v_val, st_val in zip(
                    sel_ids, sel_names, sel_vbase, sel_v, sel_stat
                )
            }

        ac_wanted = [int(conv.ac_node) for conv in self.dcac_converters]
        dc_wanted = [int(conv.dc_node) for conv in self.dcac_converters]
        ac_map = _build_selected_nodes(ac_ppc, AC_BUS_COLS, ac_wanted, ac_side=True)
        dc_map = _build_selected_nodes(dc_ppc, DC_BUS_COLS, dc_wanted, ac_side=False)
        for conv in self.dcac_converters:
            conv.ac_node_obj = ac_map.get(int(conv.ac_node))
            conv.dc_node_obj = dc_map.get(int(conv.dc_node))

    @staticmethod
    def _compat_names(ppc: Dict, name_key: str, table: np.ndarray, prefix: str) -> np.ndarray:
        names = np.asarray(ppc.get(name_key, ()), dtype=object)
        count = int(table.shape[0]) if table.ndim == 2 else 0
        if names.size == count:
            return names.astype(str, copy=False)
        idx = table[:, 0].astype(np.int64, copy=False) if count else np.asarray([], dtype=np.int64)
        return np.asarray([f"{prefix}_{int(value)}" for value in idx], dtype=object)

    @classmethod
    def _compat_devices(
        cls,
        ppc: Dict,
        table_key: str,
        name_key: str,
        cols: Dict[str, int],
        prefix: str,
        attr_cols: Dict[str, str],
    ) -> List[SimpleNamespace]:
        table = np.asarray(ppc.get(table_key, np.zeros((0, len(cols)))), dtype=np.float64)
        if table.ndim != 2 or table.shape[0] == 0:
            return []
        names = cls._compat_names(ppc, name_key, table, prefix)
        # Convert each column once, instead of indexing/casting every field of
        # every device in Python. Lists keep the legacy Python scalar types.
        integer_attrs = {"idx", "node", "i_node", "j_node", "run_stat", "status"}
        attrs = tuple(attr_cols)
        columns = [
            (table[:, cols[attr_cols[attr]]] if attr_cols[attr] in cols else np.zeros(table.shape[0]))
            .astype(np.int64 if attr in integer_attrs else np.float64).tolist()
            for attr in attrs
        ]
        devices = []
        for name, row_values in zip(names, zip(*columns)):
            values = dict(zip(attrs, row_values))
            values["is_alive"] = bool(
                values.get("run_stat", 1) == 1
                and values.get("status", 1) == 1
            )
            values["name"] = str(name if name is not None else values["idx"])
            devices.append(SimpleNamespace(**values))
        return devices

    @classmethod
    def _compat_nodes(
        cls,
        ppc: Dict,
        cols: Dict[str, int],
        *,
        ac_side: bool,
    ) -> List[SimpleNamespace]:
        table = np.asarray(ppc.get("bus", np.zeros((0, len(cols)))), dtype=np.float64)
        if table.ndim != 2 or table.shape[0] == 0:
            return []
        names = cls._compat_names(ppc, "bus_name", table, "bus")
        nodes = []
        ids = table[:, cols['idx']].astype(np.int64).tolist()
        vbases = table[:, cols['vbase']].tolist()
        voltages = table[:, cols['voltage']].tolist()
        statuses = table[:, cols['run_stat']].astype(np.int64).tolist()
        angles = table[:, cols['angle']].tolist() if ac_side else [0.0] * len(ids)
        for idx, name, vbase, voltage, status, angle in zip(ids, names, vbases, voltages, statuses, angles):
            values = {
                "idx": idx,
                "name": str(name if name is not None else idx),
                "vbase": vbase,
                "voltage": voltage,
                "run_stat": status,
                "is_alive": status == 1,
            }
            if ac_side:
                values["angle"] = angle
            nodes.append(SimpleNamespace(**values))
        return nodes

    @staticmethod
    def _link_compat_nodes(devices: Sequence[SimpleNamespace], nodes_by_idx: Dict[int, SimpleNamespace]) -> None:
        for device in devices:
            if hasattr(device, "node"):
                device.node_obj = nodes_by_idx.get(int(device.node))
            if hasattr(device, "i_node"):
                device.i_node_obj = nodes_by_idx.get(int(device.i_node))
            if hasattr(device, "j_node"):
                device.j_node_obj = nodes_by_idx.get(int(device.j_node))

    @staticmethod
    def _compat_reference_nodes(estimator, node_ids: np.ndarray, nodes_by_idx: Dict[int, SimpleNamespace]):
        if estimator is None:
            return []
        references = np.asarray(getattr(estimator, "references", ()), dtype=np.int64)
        valid = references[(references >= 0) & (references < node_ids.size)]
        return [
            nodes_by_idx[int(node_ids[int(pos)])]
            for pos in valid
            if int(node_ids[int(pos)]) in nodes_by_idx
        ]

    def _install_compatibility_device_views(self) -> None:
        """Expose lightweight legacy lookup views without rebuilding network objects."""
        if self._compatibility_device_views_ready:
            return
        ac_ppc = getattr(getattr(self, "network", None), "_ac_ppc", None)
        dc_ppc = getattr(getattr(self, "network", None), "_dc_ppc", None)

        self.ac_nodes = self._compat_nodes(ac_ppc, AC_BUS_COLS, ac_side=True) if isinstance(ac_ppc, dict) else []
        self.dc_nodes = self._compat_nodes(dc_ppc, DC_BUS_COLS, ac_side=False) if isinstance(dc_ppc, dict) else []
        self.ac_node_by_name = {node.name: node for node in self.ac_nodes}
        self.ac_node_by_idx = {node.idx: node for node in self.ac_nodes}
        self.dc_node_by_name = {node.name: node for node in self.dc_nodes}
        self.dc_node_by_idx = {node.idx: node for node in self.dc_nodes}

        if isinstance(ac_ppc, dict):
            self.ac_branches = self._compat_devices(
                ac_ppc, "branch", "branch_name", AC_BRANCH_COLS, "branch",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "run_stat": "run_stat"},
            )
            self.ac_transformers = self._compat_devices(
                ac_ppc, "transformer", "transformer_name", AC_TRANSFORMER_COLS, "transformer",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "run_stat": "run_stat"},
            )
            self.ac_zero_branches = self._compat_devices(
                ac_ppc, "zero_branch", "zero_branch_name", AC_ZERO_BRANCH_COLS, "zero_branch",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "run_stat": "run_stat", "p": "p", "q": "q"},
            )
            self.ac_breakers = self._compat_devices(
                ac_ppc, "break", "break_name", AC_SWITCH_COLS, "break",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "status": "status", "run_stat": "run_stat", "p": "p", "q": "q"},
            )
            self.ac_generators = self._compat_devices(
                ac_ppc, "gen", "gen_name", AC_GEN_COLS, "generator",
                {"idx": "idx", "node": "node", "run_stat": "run_stat", "p": "p", "q": "q"},
            )
            self.ac_loads = self._compat_devices(
                ac_ppc, "load", "load_name", AC_LOAD_COLS, "load",
                {"idx": "idx", "node": "node", "run_stat": "run_stat", "p": "p", "q": "q"},
            )
        else:
            self.ac_branches = self.ac_transformers = self.ac_zero_branches = self.ac_breakers = []
            self.ac_generators = self.ac_loads = []

        if isinstance(dc_ppc, dict):
            self.dc_branches = self._compat_devices(
                dc_ppc, "branch", "branch_name", DC_BRANCH_COLS, "branch",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "run_stat": "run_stat"},
            )
            self.dc_zero_branches = self._compat_devices(
                dc_ppc, "zero_branch", "zero_branch_name", DC_ZERO_BRANCH_COLS, "zero_branch",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "run_stat": "run_stat", "p": "p"},
            )
            self.dc_breakers = self._compat_devices(
                dc_ppc, "break", "break_name", DC_SWITCH_COLS, "break",
                {"idx": "idx", "i_node": "i_node", "j_node": "j_node", "status": "status", "run_stat": "run_stat", "p": "p"},
            )
            self.dc_generators = self._compat_devices(
                dc_ppc, "gen", "gen_name", DC_GEN_COLS, "generator",
                {"idx": "idx", "node": "node", "run_stat": "run_stat", "p": "p"},
            )
            self.dc_loads = self._compat_devices(
                dc_ppc, "load", "load_name", DC_LOAD_COLS, "load",
                {"idx": "idx", "node": "node", "run_stat": "run_stat", "p": "p"},
            )
        else:
            self.dc_branches = self.dc_zero_branches = self.dc_breakers = []
            self.dc_generators = self.dc_loads = []

        for devices, nodes in (
            (self.ac_branches, self.ac_node_by_idx),
            (self.ac_transformers, self.ac_node_by_idx),
            (self.ac_zero_branches, self.ac_node_by_idx),
            (self.ac_breakers, self.ac_node_by_idx),
            (self.ac_generators, self.ac_node_by_idx),
            (self.ac_loads, self.ac_node_by_idx),
            (self.dc_branches, self.dc_node_by_idx),
            (self.dc_zero_branches, self.dc_node_by_idx),
            (self.dc_breakers, self.dc_node_by_idx),
            (self.dc_generators, self.dc_node_by_idx),
            (self.dc_loads, self.dc_node_by_idx),
        ):
            self._link_compat_nodes(devices, nodes)

        ac = self._ac_sub_estimator
        dc = self._dc_sub_estimator
        ac_ids = np.asarray(getattr(ac, "_ac_node_ids", ()), dtype=np.int64)
        dc_ids = np.asarray(getattr(dc, "_node_idx_by_pos", ()), dtype=np.int64)
        self.ac_reference_nodes = self._compat_reference_nodes(ac, ac_ids, self.ac_node_by_idx)
        self.dc_reference_nodes = self._compat_reference_nodes(dc, dc_ids, self.dc_node_by_idx)

        self.ac_branch_by_name = {item.name: item for item in self.ac_branches}
        self.ac_zero_branch_by_name = {item.name: item for item in self.ac_zero_branches}
        self.ac_generator_by_name = {item.name: item for item in self.ac_generators}
        self.ac_load_by_name = {item.name: item for item in self.ac_loads}
        self.dc_zero_branch_by_name = {item.name: item for item in self.dc_zero_branches}
        self.dc_generator_by_name = {item.name: item for item in self.dc_generators}
        self.dc_load_by_name = {item.name: item for item in self.dc_loads}
        all_dcac = getattr(getattr(self, "network", None), "dcac_converters", self.dcac_converters)
        self.dcac_by_name = {item.name: item for item in all_dcac}

        if getattr(self, "network", None) is not None:
            if getattr(self.network, "ac", None) is not None:
                self.network.ac.alive_buses = [node for node in self.ac_nodes if node.is_alive]
            if getattr(self.network, "dc", None) is not None:
                self.network.dc.alive_buses = [node for node in self.dc_nodes if node.is_alive]

        for conv in self.dcac_converters:
            conv.ac_node_obj = self.ac_node_by_idx.get(int(conv.ac_node))
            conv.dc_node_obj = self.dc_node_by_idx.get(int(conv.dc_node))
        self._compatibility_device_views_ready = True

    def _try_delegate_uncoupled_single_side(self) -> bool:
        if self.dcac_converters:
            return False
        if self._ac_sub_estimator is not None and self._dc_sub_estimator is None:
            if not getattr(self._ac_sub_estimator, "_active_measurements_prepared", True) or (
                getattr(self._ac_sub_estimator, "active_z", None) is not None
                and int(np.asarray(self._ac_sub_estimator.active_z).size) == 0
                and len(getattr(self._ac_sub_estimator, "measurements", ()) or ()) > 0
            ):
                if hasattr(self._ac_sub_estimator, "finalize_prepare"):
                    self._ac_sub_estimator.finalize_prepare(prepare_active_measurements=True)
            self._adopt_delegate(self._ac_sub_estimator, "ac")
            return True
        if self._dc_sub_estimator is not None and self._ac_sub_estimator is None:
            if not getattr(self._dc_sub_estimator, "_active_measurements_prepared", True) or (
                getattr(self._dc_sub_estimator, "active_z", None) is not None
                and int(np.asarray(self._dc_sub_estimator.active_z).size) == 0
                and len(getattr(self._dc_sub_estimator, "measurements", ()) or ()) > 0
            ):
                if hasattr(self._dc_sub_estimator, "finalize_prepare"):
                    self._dc_sub_estimator.finalize_prepare(prepare_active_measurements=True)
            self._adopt_delegate(self._dc_sub_estimator, "dc")
            return True
        return False

    def _adopt_delegate(self, delegate, side: str) -> None:
        direct_delegate = bool(self._direct_delegate_fast_path)
        self._delegate_estimator = delegate
        self._sub_estimators_enabled = True
        self.calc = self._calc_adapter()
        self.measurements = delegate.measurements
        self.active_measurements = delegate.active_measurements
        self.active_z = delegate.active_z
        self.active_weight = delegate.active_weight
        delegate_state_labels = _DelegatedSequenceView(delegate, "state_labels") if direct_delegate else delegate.state_labels
        delegate_state_meta = _DelegatedSequenceView(delegate, "state_meta") if direct_delegate else getattr(delegate, "state_meta", [])
        self.state_meta = delegate_state_meta
        self.state_labels = delegate_state_labels
        self.ac_state_labels = delegate_state_labels if side == "ac" else []
        self.dc_state_labels = delegate_state_labels if side == "dc" else []
        self.ac_state_layout = (
            {"state_labels": delegate_state_labels, "n_state": int(delegate.n_state)}
            if direct_delegate and side == "ac"
            else delegate.state_layout() if side == "ac" else {"state_labels": [], "n_state": 0}
        )
        self.dc_state_layout = (
            {
                "state_labels": delegate_state_labels,
                "voltage_col": getattr(delegate, "voltage_col", np.array([], dtype=np.int32)),
                "n_state": delegate.n_state,
                "references": getattr(delegate, "references", []),
            }
            if side == "dc"
            else {"state_labels": [], "n_state": 0}
        )
        self.n_state = int(delegate.n_state)
        self.ac_n_state = int(delegate.n_state) if side == "ac" else 0
        self.dc_n_state = int(delegate.n_state) if side == "dc" else 0
        self.hybrid_n_state = 0
        self.dc_state_start = self.ac_n_state
        self.hybrid_state_start = self.ac_n_state + self.dc_n_state
        self.state_sides = _HybridStateSideView(self.ac_n_state, self.dc_n_state, 0)
        raw_delegate_v_cols = np.asarray(
            getattr(delegate, "voltage_cols", getattr(delegate, "voltage_col", [])),
            dtype=np.int32,
        )
        self.voltage_cols = (
            np.unique(raw_delegate_v_cols[raw_delegate_v_cols >= 0]).astype(np.int32, copy=False)
            if raw_delegate_v_cols.size
            else np.array([], dtype=np.int32)
        )
        self.power_flow_state = np.array([], dtype=np.float64)
        self.flat_state = np.array([], dtype=np.float64)
        self._initial_state_cache_ready = False
        self.dc_reference_nodes = getattr(delegate, "references", []) if side == "dc" else []
        self.ac_reference_nodes = getattr(delegate, "references", []) if side == "ac" else []
        self.dc_node_voltage_measurements = getattr(delegate, "node_voltage_measurements", {}) if side == "dc" else {}
        self.ac_node_voltage_measurements = getattr(delegate, "_node_voltage_measurement_cache", {}) if side == "ac" else {}
        self.ac_theta_state_col = getattr(delegate, "angle_col", np.array([], dtype=np.int32)) if side == "ac" else np.array([], dtype=np.int32)
        self.ac_voltage_state_col = getattr(delegate, "voltage_col", np.array([], dtype=np.int32)) if side == "ac" else np.array([], dtype=np.int32)
        self.dc_voltage_state_col = getattr(delegate, "voltage_col", np.array([], dtype=np.int32)) if side == "dc" else np.array([], dtype=np.int32)
        self.targeted_observability_pseudo_count = getattr(delegate, "targeted_observability_pseudo_count", 0)
        # 无论快路径还是非快路径单侧委托，均同步继承原始输入最大量测 idx，防止外部 PSEUDO 量测全被误保护
        _src_tbl_ad = self._source_measurement_table
        _src_max_ad = (
            int(np.max(_src_tbl_ad.idx))
            if (_src_tbl_ad is not None and int(np.asarray(_src_tbl_ad.idx).size) > 0)
            else 0
        )
        self._raw_input_max_idx = max(
            int(self._raw_input_max_idx),
            int(getattr(delegate, "_raw_input_max_idx", 0)),
            _src_max_ad,
        )
        if direct_delegate:
            empty_rows = np.array([], dtype=np.int32)
            self.ac_meas_rows = empty_rows
            self.dc_meas_rows = empty_rows
            self.hybrid_meas_rows = empty_rows
            self.ac_meas = []
            self.dc_meas = []
            self.hybrid_meas = []
            self._active_ac_sub_measurements = []
            self._active_dc_sub_measurements = []
            self._active_ac_sub_rows = empty_rows
            self._active_dc_sub_rows = empty_rows
            self._active_ac_hybrid_rows = empty_rows
            self._active_dc_hybrid_rows = empty_rows
            self._active_ac_delegated_row_mask = np.array([], dtype=bool)
            self._active_dc_delegated_row_mask = np.array([], dtype=bool)
        else:
            self._adopt_delegate_active_partition(side)
        self.active_measurement_rows = getattr(delegate, "active_measurement_rows", None)
        self._prefilter_reasons = getattr(delegate, "_prefilter_reasons", None)
        if side == "ac":
            self.ac_state_cols = np.arange(self.n_state, dtype=np.int32)
            self.dc_state_cols = np.array([], dtype=np.int32)
            self.hybrid_state_cols = np.array([], dtype=np.int32)
            self.ac_vars = self.state_labels
            self.dc_vars = []
            self.hybrid_vars = []
            self.ac_state_slice = slice(0, self.n_state)
            self.dc_state_slice = slice(self.n_state, self.n_state)
            self.hybrid_state_slice = slice(self.n_state, self.n_state)
        else:
            self.ac_state_cols = np.array([], dtype=np.int32)
            self.dc_state_cols = np.arange(self.n_state, dtype=np.int32)
            self.hybrid_state_cols = np.array([], dtype=np.int32)
            self.ac_vars = []
            self.dc_vars = self.state_labels
            self.hybrid_vars = []
            self.ac_state_slice = slice(0, 0)
            self.dc_state_slice = slice(0, self.n_state)
            self.hybrid_state_slice = slice(self.n_state, self.n_state)
        self._link_converter_endpoint_nodes()

    def _adopt_delegate_active_partition(self, side: str) -> None:
        count = len(self.active_measurements)
        rows = np.arange(count, dtype=np.int32)
        empty_rows = np.array([], dtype=np.int32)
        if side == "ac":
            self.ac_meas_rows = rows
            self.dc_meas_rows = empty_rows
            self.hybrid_meas_rows = empty_rows
            self.ac_meas = self.active_measurements
            self.dc_meas = []
            self.hybrid_meas = []
            self._active_ac_hybrid_rows = rows.copy()
            self._active_dc_hybrid_rows = empty_rows
        elif side == "dc":
            self.ac_meas_rows = empty_rows
            self.dc_meas_rows = rows
            self.hybrid_meas_rows = empty_rows
            self.ac_meas = []
            self.dc_meas = self.active_measurements
            self.hybrid_meas = []
            self._active_ac_hybrid_rows = empty_rows
            self._active_dc_hybrid_rows = rows.copy()
        else:
            self._partition_active_measurements()
            return
        self._active_ac_sub_measurements = self.ac_meas
        self._active_dc_sub_measurements = self.dc_meas
        self._active_ac_sub_rows = np.arange(len(self.ac_meas), dtype=np.int32)
        self._active_dc_sub_rows = np.arange(len(self.dc_meas), dtype=np.int32)
        self._active_ac_delegated_row_mask = np.zeros(count, dtype=bool)
        self._active_dc_delegated_row_mask = np.zeros(count, dtype=bool)
        if side == "ac" and count:
            self._active_ac_delegated_row_mask[:] = True
        elif side == "dc" and count:
            self._active_dc_delegated_row_mask[:] = True

    def _delegate(self):
        return self._delegate_estimator if self._sub_estimators_enabled else None

    class _ACCalcAdapter:
        def __init__(self, estimator: ACStateEstimator):
            self.estimator = estimator
            ids = np.asarray(getattr(estimator, "_ac_node_id_lookup_ids", ()), dtype=np.int64)
            pos = np.asarray(getattr(estimator, "_ac_node_id_lookup_pos", ()), dtype=np.int64)
            self.node_pos = {int(idx): int(value) for idx, value in zip(ids, pos) if int(value) >= 0}
            self.N = int(getattr(estimator, "n_nodes", len(self.node_pos)))

        def _extract_state_vars(self, x, update_cache=False):
            theta, voltage = self.estimator._unpack_state(np.asarray(x, dtype=np.float64))
            return theta, voltage, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    class _DCCalcAdapter:
        def __init__(self, estimator: DCStateEstimator):
            self.estimator = estimator
            ids = np.asarray(getattr(estimator, "_node_idx_lookup_ids", ()), dtype=np.int64)
            pos = np.asarray(getattr(estimator, "_node_idx_lookup_pos", ()), dtype=np.int64)
            self.node_pos = {int(idx): int(value) for idx, value in zip(ids, pos) if int(value) >= 0}
            self.alive_node_dict = self.node_pos
            self.N = int(getattr(estimator, "n_nodes", len(self.node_pos)))

    def _calc_adapter(self):
        ac_calc = self._ACCalcAdapter(self._ac_sub_estimator) if self._ac_sub_estimator is not None else None
        dc_calc = self._DCCalcAdapter(self._dc_sub_estimator) if self._dc_sub_estimator is not None else None
        return SimpleNamespace(
            ac_calc=ac_calc,
            dc_calc=dc_calc,
            ac_size=int(getattr(self._ac_sub_estimator, "n_state", 0) or 0),
            dc_size=int(getattr(self._dc_sub_estimator, "n_state", 0) or 0),
            total_vars=int(getattr(self._ac_sub_estimator, "n_state", 0) or 0)
            + int(getattr(self._dc_sub_estimator, "n_state", 0) or 0)
            + 3 * len(getattr(self, "dcac_converters", []))
        )

    def _partition_active_measurements(self) -> None:
        partitions = partition_measurements_by_code(
            self.active_measurements,
            self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE,
            table_builder=_measurement_table_from_measurements,
            as_view=False,
            sides=("ac", "dc", "hybrid"),
        )
        self.ac_meas_rows = partitions.rows["ac"].astype(np.int32, copy=False)
        self.dc_meas_rows = partitions.rows["dc"].astype(np.int32, copy=False)
        self.hybrid_meas_rows = partitions.rows["hybrid"].astype(np.int32, copy=False)
        self.ac_meas = partitions.measurements["ac"]
        self.dc_meas = partitions.measurements["dc"]
        self.hybrid_meas = partitions.measurements["hybrid"]
        self._active_measurement_blocks = {
            "ac": self._MeasurementSideBlock(
                self.ac_meas_rows,
                self.ac_meas,
                self._sub_measurement_plan_tables(self._ac_sub_estimator, self.ac_meas),
            ),
            "dc": self._MeasurementSideBlock(
                self.dc_meas_rows,
                self.dc_meas,
                self._sub_measurement_plan_tables(self._dc_sub_estimator, self.dc_meas),
            ),
            "hybrid": self._MeasurementSideBlock(self.hybrid_meas_rows, self.hybrid_meas),
        }
        self._active_ac_hybrid_rows = self.ac_meas_rows.copy()
        self._active_dc_hybrid_rows = self.dc_meas_rows.copy()
        self._active_ac_sub_measurements = list(self.ac_meas)
        self._active_dc_sub_measurements = list(self.dc_meas)
        self._active_ac_sub_rows = np.arange(len(self.ac_meas), dtype=np.int32)
        self._active_dc_sub_rows = np.arange(len(self.dc_meas), dtype=np.int32)
        self._active_ac_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        self._active_dc_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        if self._active_ac_hybrid_rows.size:
            self._active_ac_delegated_row_mask[self._active_ac_hybrid_rows] = True
        if self._active_dc_hybrid_rows.size:
            self._active_dc_delegated_row_mask[self._active_dc_hybrid_rows] = True

    def _measurement_blocks_for(
        self,
        measurements: Sequence[Measurement],
    ) -> Dict[str, "HybridStateEstimator._MeasurementSideBlock"]:
        if measurements is self.active_measurements:
            return self._active_measurement_blocks
        partitions = partition_measurements_by_code(
            measurements,
            self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE,
            table_builder=_measurement_table_from_measurements,
            as_view=False,
            sides=("ac", "dc", "hybrid"),
        )
        return {
            "ac": self._MeasurementSideBlock(
                partitions.rows["ac"].astype(np.int32, copy=False),
                partitions.measurements["ac"],
            ),
            "dc": self._MeasurementSideBlock(
                partitions.rows["dc"].astype(np.int32, copy=False),
                partitions.measurements["dc"],
            ),
            "hybrid": self._MeasurementSideBlock(
                partitions.rows["hybrid"].astype(np.int32, copy=False),
                partitions.measurements["hybrid"],
            ),
        }

    @staticmethod
    def _sub_measurement_plan_tables(estimator, measurements: Sequence[Measurement]):
        if estimator is None or len(measurements) == 0:
            return None
        return estimator.install_measurement_runtime(measurements)

    @staticmethod
    def _sub_measurement_runtime_input(block: "HybridStateEstimator._MeasurementSideBlock"):
        return block.plan_tables if block.plan_tables is not None else block.measurements

    def _partition_state_variables(self) -> None:
        if (
            self.ac_n_state is not None
            and self.dc_n_state is not None
            and getattr(self, "hybrid_n_state", None) is not None
        ):
            ac_n = int(self.ac_n_state)
            dc_n = int(self.dc_n_state)
            hybrid_n = int(self.hybrid_n_state)
            dc_start = int(getattr(self, "dc_state_start", ac_n))
            hybrid_start = int(getattr(self, "hybrid_state_start", dc_start + dc_n))
            self.ac_state_cols = np.arange(ac_n, dtype=np.int32)
            self.dc_state_cols = dc_start + np.arange(dc_n, dtype=np.int32)
            self.hybrid_state_cols = hybrid_start + np.arange(hybrid_n, dtype=np.int32)
            if self._lazy_state_layout:
                self.ac_vars = self.state_labels[:ac_n]
                self.dc_vars = self.state_labels[dc_start : dc_start + dc_n]
                self.hybrid_vars = self.state_labels[hybrid_start : hybrid_start + hybrid_n]
            else:
                self.ac_vars = list(self.state_labels[:ac_n])
                self.dc_vars = list(self.state_labels[dc_start : dc_start + dc_n])
                self.hybrid_vars = list(self.state_labels[hybrid_start : hybrid_start + hybrid_n])
            self.ac_state_slice = slice(0, ac_n)
            self.dc_state_slice = slice(dc_start, dc_start + dc_n)
            self.hybrid_state_slice = slice(hybrid_start, hybrid_start + hybrid_n)
            return
        self.ac_state_cols = np.asarray(
            [idx for idx, side in enumerate(self.state_sides) if side == "ac"],
            dtype=np.int32,
        )
        self.dc_state_cols = np.asarray(
            [idx for idx, side in enumerate(self.state_sides) if side == "dc"],
            dtype=np.int32,
        )
        self.hybrid_state_cols = np.asarray(
            [idx for idx, side in enumerate(self.state_sides) if side == "hybrid"],
            dtype=np.int32,
        )
        self.ac_vars = [self.state_labels[idx] for idx in self.ac_state_cols]
        self.dc_vars = [self.state_labels[idx] for idx in self.dc_state_cols]
        self.hybrid_vars = [self.state_labels[idx] for idx in self.hybrid_state_cols]
        self.ac_state_slice = self._cols_to_slice(self.ac_state_cols)
        self.dc_state_slice = self._cols_to_slice(self.dc_state_cols)
        self.hybrid_state_slice = self._cols_to_slice(self.hybrid_state_cols)

    @staticmethod
    def _cols_to_slice(cols: np.ndarray) -> slice:
        if cols.size == 0:
            return slice(0, 0)
        return slice(int(cols[0]), int(cols[-1]) + 1)

    def _measurement_device_count_by_type_code(self) -> Dict[int, int]:
        ac = self._ac_sub_estimator
        dc = self._dc_sub_estimator
        counts: Dict[int, int] = {}
        if ac is not None:
            counts.update(ac.measurement_device_counts())
        if dc is not None:
            counts.update(dc.measurement_device_counts())
        counts[DEVICE_TYPE_DCACConverter] = int(len(getattr(self, "dcac_converters", ())))
        return counts

    def _dead_or_inactive_device_info(self) -> Tuple[Dict[int, set], Dict[int, Dict[str, float]]]:
        """按需聚合 AC / DC 子估计器及换流器中处于死岛或停运状态的设备名集合与电压基准。"""
        dead_names: Dict[int, set] = {}
        dead_scales: Dict[int, Dict[str, float]] = {}
        for sub in (self._ac_sub_estimator, self._dc_sub_estimator):
            if sub is None:
                continue
            fn = getattr(sub, "_dead_or_inactive_device_info", None)
            if callable(fn):
                sub_names, sub_scales = fn()
                for code, name_set in sub_names.items():
                    dead_names.setdefault(int(code), set()).update(name_set)
                for code, scale_map in sub_scales.items():
                    dead_scales.setdefault(int(code), {}).update(scale_map)
        all_convs = getattr(getattr(self, "network", None), "dcac_converters", ()) or ()
        if all_convs:
            alive_names = {str(conv.name) for conv in getattr(self, "dcac_converters", ())}
            dead_convs = [conv for conv in all_convs if str(conv.name) not in alive_names]
            if dead_convs:
                dead_conv_names = {str(conv.name) for conv in dead_convs}
                dead_names.setdefault(int(DEVICE_TYPE_DCACConverter), set()).update(dead_conv_names)
                ac_sub = self._ac_sub_estimator
                dc_sub = self._dc_sub_estimator
                ac_u_sc = float(getattr(ac_sub, "u_scale", getattr(self, "u_scale", 1.0))) if ac_sub is not None else float(getattr(self, "u_scale", 1.0))
                dc_u_sc = float(getattr(dc_sub, "u_scale", getattr(self, "u_scale", 1.0))) if dc_sub is not None else float(getattr(self, "u_scale", 1.0))
                ac_nids = np.asarray([int(conv.ac_node) for conv in dead_convs], dtype=np.int64)
                dc_nids = np.asarray([int(conv.dc_node) for conv in dead_convs], dtype=np.int64)
                ac_vbs = self._ac_voltage_base_array(ac_nids) * ac_u_sc
                dc_vbs = self._dc_voltage_base_array(dc_nids) * dc_u_sc
                sc_map = dead_scales.setdefault(int(DEVICE_TYPE_DCACConverter), {})
                for conv_d, v_ac_s, v_dc_s in zip(dead_convs, ac_vbs.tolist(), dc_vbs.tolist()):
                    sc_map[str(conv_d.name)] = (
                        float(v_ac_s) if (np.isfinite(v_ac_s) and abs(v_ac_s) > 1e-12) else 1.0,
                        float(v_dc_s) if (np.isfinite(v_dc_s) and abs(v_dc_s) > 1e-12) else 1.0,
                    )
        return dead_names, dead_scales

    def _disable_unavailable_measurements(self) -> None:
        device_count_by_code = self._measurement_device_count_by_type_code()
        unsupported_switch_codes = {
            DEVICE_TYPE_ACSwitch,
            DEVICE_TYPE_ACSwitchConstraint,
            DEVICE_TYPE_DCSwitch,
            DEVICE_TYPE_DCSwitchConstraint,
        }
        table = getattr(self.measurements, "table", None)
        if table is not None:
            table_size = int(table.idx.size)
            disabled_rows = []
            if table_size:
                valid = np.asarray(table.valid, dtype=bool)
                weight = np.asarray(table.weight, dtype=np.float64)
                active = valid & (weight > 0.0)
                known = np.zeros(table_size, dtype=bool)
                rows_by_code = getattr(table, "rows_by_device_type_code", None)
                if rows_by_code is None:
                    rows_by_code = rows_by_device_type_code(table)
                device_pos = getattr(table, "device_pos", None)
                has_device_pos = device_pos is not None and np.asarray(device_pos).size == table_size
                if has_device_pos:
                    device_pos = np.asarray(device_pos, dtype=np.int64)

                for code in unsupported_switch_codes:
                    rows = rows_by_code.get(int(code))
                    rows = np.asarray(rows, dtype=np.int64) if rows is not None else np.asarray([], dtype=np.int64)
                    if rows.size:
                        rows = rows[active[rows]]
                        if rows.size:
                            known[rows] = True
                            disabled_rows.append(rows)

                for code, device_count in device_count_by_code.items():
                    rows = rows_by_code.get(int(code))
                    rows = np.asarray(rows, dtype=np.int64) if rows is not None else np.asarray([], dtype=np.int64)
                    if rows.size == 0:
                        continue
                    rows = rows[active[rows]]
                    if rows.size == 0:
                        continue
                    known[rows] = True
                    if int(device_count) <= 0 or not has_device_pos:
                        disabled_rows.append(rows)
                        continue
                    pos = device_pos[rows.astype(np.intp, copy=False)]
                    available = (pos >= 0) & (pos < int(device_count))
                    if not np.all(available):
                        disabled_rows.append(rows[~available])

                unknown_active = np.flatnonzero(active & ~known)
                if unknown_active.size:
                    disabled_rows.append(unknown_active)

                if disabled_rows:
                    rows = np.concatenate(disabled_rows).astype(np.int64, copy=False)
                    from secore.meas_prefilter import tag_dead_island_unavailable_rows

                    dead_names_by_type, dead_scales_by_type = self._dead_or_inactive_device_info()
                    p_base_hyb = max(float(self._power_file_base()), 1e-12)
                    ac_sub = self._ac_sub_estimator
                    dc_sub = self._dc_sub_estimator
                    ac_i_fac = (
                        float(ac_sub.i_scale) * float(ac_sub.u_scale) * float(ac_sub.p_base_kW) / (1000.0 * p_base_hyb)
                        if ac_sub is not None
                        else 1.0e-3
                    )
                    dc_i_fac = (
                        float(dc_sub.i_scale) * float(dc_sub.u_scale) * float(dc_sub.p_base_kW) / (1000.0 * p_base_hyb)
                        if dc_sub is not None
                        else ac_i_fac
                    )
                    tag_dead_island_unavailable_rows(
                        table,
                        rows,
                        self.params,
                        dead_device_names_by_type=dead_names_by_type,
                        dead_device_scales_by_type=dead_scales_by_type,
                        dead_power_scale=float(self._power_file_base()),
                        dead_current_unit_factor=(ac_i_fac, dc_i_fac),
                    )
                    table.valid[rows] = False
                    measurement_table_status_code(table)[rows] = MEAS_STATUS_INVALID
            return

    def _sub_attrs_snapshot(self, estimator) -> Dict[str, object]:
        names = (
            "measurements",
            "measurement_table",
            "_active_device_key_cache",
            "_active_measurement_key_cache",
            "_max_measurement_idx",
            "_node_voltage_measurement_cache",
            "_real_power_measurement_seed_cache",
            "_has_valid_angle_measurements",
        )
        return {name: getattr(estimator, name) for name in names if hasattr(estimator, name)}

    @staticmethod
    def _restore_sub_attrs(estimator, snapshot: Dict[str, object]) -> None:
        for name, value in snapshot.items():
            setattr(estimator, name, value)

    @staticmethod
    def _max_measurement_idx_fast(measurements: Sequence[Measurement]) -> int:
        table = getattr(measurements, "table", None)
        if table is None or int(np.asarray(getattr(table, "idx", np.asarray([]))).size) != len(measurements):
            warnings.warn(
                "Hybrid SE requires table-backed measurements for max idx; Measurement object scan is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 0
        return int(np.asarray(table.idx, dtype=np.int64).max()) if int(table.idx.size) else 0

    @classmethod
    def _activity_key_sets_from_table(cls, table, active_mask: np.ndarray) -> Tuple[set, set]:
        row_count = int(np.asarray(getattr(table, "idx", np.asarray([]))).size)
        device_pos = getattr(table, "device_pos", None)
        meas_type_code = getattr(table, "meas_type_code", None)
        if device_pos is not None and meas_type_code is not None:
            device_type_code = np.asarray(table.device_type_code, dtype=np.int64)
            device_pos = np.asarray(device_pos, dtype=np.int64)
            meas_type_code = np.asarray(meas_type_code, dtype=np.int64)
            if device_type_code.size == row_count and device_pos.size == row_count and meas_type_code.size == row_count:
                active = np.asarray(active_mask, dtype=bool)
                valid_device = active & (device_type_code > 0) & (device_pos >= 0)
                measured_devices = set(
                    cls._packed_device_key_array(
                        device_type_code[valid_device],
                        device_pos[valid_device],
                    ).tolist()
                )
                valid_measurement = valid_device & (meas_type_code > 0)
                active_keys = set(
                    cls._packed_measurement_key_array(
                        device_type_code[valid_measurement],
                        device_pos[valid_measurement],
                        meas_type_code[valid_measurement],
                    ).tolist()
                )
                return measured_devices, active_keys
        return set(), set()

    def _sub_measurement_summary_attrs(
        self,
        measurements: Sequence[Measurement],
        max_idx: Optional[int] = None,
        voltage_node_mapper=None,
    ) -> Dict[str, object]:
        cached_attrs = self._cached_sub_measurement_summary_attrs(
            measurements,
            max_idx=max_idx,
            voltage_node_mapper=voltage_node_mapper,
        )
        if cached_attrs is not None:
            return cached_attrs
        active_device_keys = set()
        active_measurement_keys = set()
        voltage_best: Dict[int, Tuple[float, float]] = {}
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            active = table.valid & (table.weight > 0.0)
            active_device_keys, active_measurement_keys = self._activity_key_sets_from_table(table, active)
            if voltage_node_mapper is not None and np.any(active):
                status_code = measurement_table_status_code(table)
                meas_type_code = np.asarray(getattr(table, "meas_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)
                device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
                device_pos = self._hybrid_measurement_device_pos_array(table)
                if meas_type_code.size != table.idx.size or device_pos.size != table.idx.size:
                    self._warn_missing_device_pos("sub_summary_voltage", 0)
                    meas_type_code = np.asarray([], dtype=np.int16)
                voltage_codes = np.asarray(
                    [MEAS_TYPE_V, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_V_THIRD, MEAS_TYPE_V_GEN, MEAS_TYPE_V_LOAD, MEAS_TYPE_V_DC, MEAS_TYPE_V_AC],
                    dtype=np.int16,
                )
                voltage_mask = (
                    active
                    & (status_code != MEAS_STATUS_PSEUDO)
                    & np.isin(meas_type_code, voltage_codes)
                    & (device_pos >= 0)
                )
                for row in np.flatnonzero(voltage_mask):
                    node_idx = voltage_node_mapper(
                        int(device_type_code[int(row)]),
                        int(device_pos[int(row)]),
                        int(meas_type_code[int(row)]),
                    )
                    if node_idx is not None:
                        weight = float(table.weight[row])
                        current = voltage_best.get(int(node_idx))
                        if current is None or weight > current[0]:
                            voltage_best[int(node_idx)] = (weight, float(table.value[row]))
        else:
            self._warn_missing_device_pos("sub_summary_no_table", 0)
        attrs = {
            "_active_device_key_cache": active_device_keys,
            "_active_measurement_key_cache": active_measurement_keys,
            "_max_measurement_idx": int(max_idx) if max_idx is not None else self._max_measurement_idx_fast(self.measurements),
        }
        if voltage_node_mapper is not None:
            attrs["_real_voltage_observation_node_cache"] = {
                node_idx: value for node_idx, (_weight, value) in voltage_best.items()
            }
        return attrs

    @staticmethod
    def _copy_summary_attrs(attrs: Dict[str, object]) -> Dict[str, object]:
        copied = {}
        for name, value in attrs.items():
            if name == "_real_voltage_observation_node_cache":
                copied[name] = value
            elif isinstance(value, set):
                copied[name] = set(value)
            elif isinstance(value, dict):
                copied[name] = dict(value)
            else:
                copied[name] = value
        return copied

    def _cache_sub_measurement_summary_attrs(self, side: str, attrs: Dict[str, object]) -> None:
        if not attrs:
            return
        cache = self._sub_measurement_summary_attrs_by_side
        if cache is None:
            cache = {}
            self._sub_measurement_summary_attrs_by_side = cache
        cache[side] = self._copy_summary_attrs(attrs)

    def _cached_sub_measurement_summary_attrs(
        self,
        measurements: Sequence[Measurement],
        *,
        max_idx: Optional[int] = None,
        voltage_node_mapper=None,
    ) -> Optional[Dict[str, object]]:
        cache_by_side = self._sub_measurement_summary_attrs_by_side
        sources_by_side = self._sub_measurement_sources_by_side
        if not cache_by_side or not sources_by_side:
            return None
        side = None
        for candidate_side, source in sources_by_side.items():
            if measurements is source:
                side = candidate_side
                break
        if side is None:
            return None
        side_attrs = cache_by_side.get(side, {})
        if voltage_node_mapper is not None and "_real_voltage_observation_node_cache" not in side_attrs:
            return None
        summary_attrs = getattr(self, "_sub_measurement_global_summary_attrs", None)
        if summary_attrs is None:
            summary_attrs = {
                "source_count": len(self.measurements),
            }
            self._sub_measurement_global_summary_attrs = summary_attrs
        attrs = {
            "_active_device_key_cache": set(),
            "_active_measurement_key_cache": set(),
            "_max_measurement_idx": (
                int(max_idx)
                if max_idx is not None
                else self._max_measurement_idx_fast(self.measurements)
            ),
        }
        if "_real_voltage_observation_node_cache" in side_attrs:
            attrs["_real_voltage_observation_node_cache"] = side_attrs["_real_voltage_observation_node_cache"]
        return attrs

    def _sub_measurement_context(
        self,
        measurements: Sequence[Measurement],
        *,
        refresh_summary: bool = True,
        summary_measurements: Optional[Sequence[Measurement]] = None,
        summary_max_idx: Optional[int] = None,
        summary_voltage_node_mapper=None,
    ) -> "HybridStateEstimator._SubEstimatorMeasurementContext":
        summary_attrs = None
        if summary_measurements is not None:
            summary_attrs = self._sub_measurement_summary_attrs(
                summary_measurements,
                summary_max_idx,
                voltage_node_mapper=summary_voltage_node_mapper,
            )
        elif not refresh_summary:
            summary_attrs = {}
        return self._SubEstimatorMeasurementContext(measurements=measurements, summary_attrs=summary_attrs)

    def _apply_sub_measurement_context(
        self,
        estimator,
        context: "HybridStateEstimator._SubEstimatorMeasurementContext",
    ) -> None:
        estimator.measurements = context.measurements
        if context.summary_attrs is None:
            refresh = getattr(estimator, "_refresh_measurement_summary_cache", None)
            if callable(refresh):
                refresh()
            return
        for name, value in context.summary_attrs.items():
            setattr(estimator, name, value)

    def _invoke_sub_estimator_methods(
        self,
        estimator,
        context: "HybridStateEstimator._SubEstimatorMeasurementContext",
        method_names: Sequence[str],
        *args,
        preserve_max_idx: bool = False,
        capture_attrs: Sequence[str] = (),
        captured_attrs: Optional[Dict[str, object]] = None,
    ):
        if estimator is None:
            return None
        snapshot = self._sub_attrs_snapshot(estimator)
        max_idx = None
        result = None
        try:
            self._apply_sub_measurement_context(estimator, context)
            for index, method_name in enumerate(method_names):
                method = getattr(estimator, method_name, None)
                if not callable(method):
                    continue
                if index == 0:
                    result = method(*args)
                else:
                    method()
            if captured_attrs is not None:
                captured_attrs.clear()
                captured_attrs.update(
                    {
                        name: getattr(estimator, name)
                        for name in capture_attrs
                        if hasattr(estimator, name)
                    }
                )
            max_idx = getattr(estimator, "_max_measurement_idx", None)
            return result
        finally:
            self._restore_sub_attrs(estimator, snapshot)
            if preserve_max_idx and max_idx is not None:
                estimator._max_measurement_idx = max_idx

    def _call_sub_with_measurements(
        self,
        estimator,
        measurements: List[Measurement],
        method_name: str,
        *args,
        refresh_summary: bool = True,
        preserve_max_idx: bool = False,
        summary_measurements: Optional[Sequence[Measurement]] = None,
        summary_max_idx: Optional[int] = None,
        capture_attrs: Sequence[str] = (),
        captured_attrs: Optional[Dict[str, object]] = None,
    ):
        context = self._sub_measurement_context(
            measurements,
            refresh_summary=refresh_summary,
            summary_measurements=summary_measurements,
            summary_max_idx=summary_max_idx,
        )
        return self._invoke_sub_estimator_methods(
            estimator,
            context,
            (method_name,),
            *args,
            preserve_max_idx=preserve_max_idx,
            capture_attrs=capture_attrs,
            captured_attrs=captured_attrs,
        )

    def _call_sub_sequence_with_measurements(
        self,
        estimator,
        measurements: List[Measurement],
        method_names: Sequence[str],
        *,
        refresh_summary: bool = True,
        preserve_max_idx: bool = False,
        summary_measurements: Optional[Sequence[Measurement]] = None,
        summary_max_idx: Optional[int] = None,
        summary_voltage_node_mapper=None,
        capture_attrs: Sequence[str] = (),
        captured_attrs: Optional[Dict[str, object]] = None,
    ) -> None:
        context = self._sub_measurement_context(
            measurements,
            refresh_summary=refresh_summary,
            summary_measurements=summary_measurements,
            summary_max_idx=summary_max_idx,
            summary_voltage_node_mapper=summary_voltage_node_mapper,
        )
        self._invoke_sub_estimator_methods(
            estimator,
            context,
            tuple(method_names),
            preserve_max_idx=preserve_max_idx,
            capture_attrs=capture_attrs,
            captured_attrs=captured_attrs,
        )

    def _adopt_sub_measurement_update(self, captured_attrs: Dict[str, object]) -> bool:
        """Adopt a sub-estimator MeasurementList when it replaced the shared view."""
        updated = captured_attrs.get("measurements")
        if updated is None or updated is self.measurements:
            return False
        table = captured_attrs.get("measurement_table")
        if table is None:
            table = getattr(updated, "table", None)
        self.measurements = updated
        if table is not None:
            self.measurement_table = table
            try:
                self.measurements.table = table
            except AttributeError:
                pass
        self._invalidate_measurement_activity_summary()
        return True

    def _meas_ppc_for_source_rows(self, source_rows: np.ndarray) -> Dict:
        meas_ppc = getattr(self, "meas_ppc", None)
        if not isinstance(meas_ppc, dict):
            return {}
        rows = np.asarray(source_rows, dtype=np.int64)
        row_count = int(rows.size)
        out = dict(meas_ppc)
        full_count = int(np.asarray(meas_ppc.get("idx_array", np.asarray([]))).size)
        for key in (
            "idx_array",
            "weight_array",
            "valid_array",
            "value_array",
            "status_array",
            "device_type_code_array",
            "device_name_id_array",
            "meas_type_code_array",
            "angle_mask_array",
            "device_pos",
            "scale",
            "from_pos",
            "to_pos",
            "available",
            "name",
            "device_type",
            "device_name",
            "meas_type",
        ):
            value = meas_ppc.get(key)
            if isinstance(value, np.ndarray) and int(value.shape[0]) == full_count:
                out[key] = value[rows.astype(np.intp, copy=False)].copy()
        meas = meas_ppc.get("meas")
        if isinstance(meas, np.ndarray) and meas.ndim == 2 and int(meas.shape[0]) == full_count:
            out["meas"] = meas[rows.astype(np.intp, copy=False), :].copy()
        device_type_code = out.get("device_type_code_array")
        if isinstance(device_type_code, np.ndarray) and int(device_type_code.size) == row_count:
            out["rows_by_device_type_code"] = {
                int(code): np.flatnonzero(device_type_code == code).astype(np.int64, copy=False)
                for code in np.unique(device_type_code)
            }
        else:
            out["rows_by_device_type_code"] = {}
        out["_mutable_runtime_arrays"] = True
        out["normalized"] = bool(meas_ppc.get("normalized", False))
        return out

    @staticmethod
    def _sub_voltage_node_mapper(estimator):
        mapper = getattr(estimator, "voltage_measurement_node_idx", None)
        if not callable(mapper):
            return None

        def voltage_node_mapper(device_type_code: int, device_pos: int, meas_type_code: int):
            node_idx = mapper(device_type_code, device_pos, meas_type_code)
            return None if node_idx is None else int(node_idx)

        return voltage_node_mapper

    def _convert_measurements_to_pu(self) -> None:
        """Delegate AC/DC normalization and normalize only converter rows locally."""
        self._invalidate_measurement_activity_summary()
        if self._measurements_normalized:
            # 已标幺化量测同样必须执行幂等预过滤（仅跳过物理->标幺除法），拦截 NaN/极端越界/异常状态码
            sources_n = self._initial_measurement_sources_by_side()
            if self._ac_sub_estimator is not None and sources_n.get("ac") is not None:
                if hasattr(sources_n["ac"], "normalized"):
                    sources_n["ac"].normalized = True
                self._call_sub_with_measurements(
                    self._ac_sub_estimator,
                    sources_n["ac"],
                    "_convert_measurements_to_pu",
                    refresh_summary=False,
                )
            if self._dc_sub_estimator is not None and sources_n.get("dc") is not None:
                if hasattr(sources_n["dc"], "normalized"):
                    sources_n["dc"].normalized = True
                self._call_sub_with_measurements(
                    self._dc_sub_estimator,
                    sources_n["dc"],
                    "_convert_measurements_to_pu",
                    refresh_summary=False,
                )
            if sources_n.get("hybrid") is not None:
                self._convert_hybrid_measurements_to_pu(sources_n["hybrid"], already_normalized=True)
            # 必须把分区表上的预过滤结果（NaN/Inf/越界/异常状态置 invalid）原子回写主表与 meas_ppc
            self._sync_measurement_table_from_partition_tables(sources_n)
            main_tbl_n = getattr(self.measurements, "table", None)
            if isinstance(getattr(self, "meas_ppc", None), dict) and main_tbl_n is not None:
                sync_meas_ppc_from_measurement_table(self.meas_ppc, main_tbl_n)
            return
        sources = self._initial_measurement_sources_by_side()
        converted_by_sub = getattr(self, "_sub_measurements_converted_by_side", {})
        if not converted_by_sub.get("ac", False):
            captured_summary: Dict[str, object] = {}
            self._call_sub_with_measurements(
                self._ac_sub_estimator,
                sources["ac"],
                "_convert_measurements_to_pu",
                refresh_summary=False,
                capture_attrs=self._SUB_MEASUREMENT_SUMMARY_ATTRS,
                captured_attrs=captured_summary,
            )
            self._cache_sub_measurement_summary_attrs("ac", captured_summary)
            if not self._sub_estimator_updates_measurement_table(self._ac_sub_estimator):
                self._sync_partition_table_from_objects(sources["ac"])
            converted_by_sub["ac"] = True
            if hasattr(sources["ac"], "normalized"):
                sources["ac"].normalized = True
            if self._ac_sub_estimator is not None and hasattr(self._ac_sub_estimator.measurements, "normalized"):
                self._ac_sub_estimator.measurements.normalized = True
        if not converted_by_sub.get("dc", False):
            captured_summary = {}
            dc_rows = (
                np.asarray(self._sub_measurement_source_rows_by_side.get("dc", np.asarray([], dtype=np.int64)), dtype=np.int64)
                if isinstance(self._sub_measurement_source_rows_by_side, dict)
                else np.asarray([], dtype=np.int64)
            )
            dc_table = getattr(sources["dc"], "table", None)
            normalized_by_ppc = False
            if self._dc_sub_estimator is not None and dc_table is not None and dc_rows.size == int(dc_table.idx.size):
                dc_meas_ppc = self._meas_ppc_for_source_rows(dc_rows)
                normalize_from_ppc = getattr(self._dc_sub_estimator, "_normalize_measurements_to_pu_from_meas_ppc", None)
                if callable(normalize_from_ppc) and dc_meas_ppc:
                    self._dc_sub_estimator.meas_ppc = dc_meas_ppc
                    self._dc_sub_estimator.measurements = sources["dc"]
                    normalized_by_ppc = bool(normalize_from_ppc(dc_table, dc_meas_ppc))
                    captured_summary = {
                        name: getattr(self._dc_sub_estimator, name)
                        for name in self._SUB_MEASUREMENT_SUMMARY_ATTRS
                        if hasattr(self._dc_sub_estimator, name)
                    }
            if not normalized_by_ppc:
                self._call_sub_with_measurements(
                    self._dc_sub_estimator,
                    sources["dc"],
                    "_convert_measurements_to_pu",
                    refresh_summary=False,
                    capture_attrs=self._SUB_MEASUREMENT_SUMMARY_ATTRS,
                    captured_attrs=captured_summary,
                )
            self._cache_sub_measurement_summary_attrs("dc", captured_summary)
            if not self._sub_estimator_updates_measurement_table(self._dc_sub_estimator):
                self._sync_partition_table_from_objects(sources["dc"])
            converted_by_sub["dc"] = True
            if hasattr(sources["dc"], "normalized"):
                sources["dc"].normalized = True
            if self._dc_sub_estimator is not None and hasattr(self._dc_sub_estimator.measurements, "normalized"):
                self._dc_sub_estimator.measurements.normalized = True
        self._convert_hybrid_measurements_to_pu(sources["hybrid"])
        self._sync_measurement_table_from_partition_tables(sources)
        if hasattr(self.measurements, "normalized"):
            self.measurements.normalized = True
        self._measurements_normalized = True
        if getattr(self, "meas_ppc", None) is not None and getattr(self.measurements, "table", None) is not None:
            self.meas_ppc["normalized"] = True
            sync_meas_ppc_from_measurement_table(self.meas_ppc, self.measurements.table)

    def _measurement_name_arrays_by_type_code(self, requested_codes=None) -> Dict[int, np.ndarray]:
        requested = None if requested_codes is None else {int(code) for code in requested_codes}
        out: Dict[int, np.ndarray] = {}
        ac = self._ac_sub_estimator
        if ac is not None:
            out.update(ac.measurement_device_names(requested))
        dc = self._dc_sub_estimator
        if dc is not None:
            out.update(dc.measurement_device_names(requested))
        if requested is None or DEVICE_TYPE_DCACConverter in requested:
            out[DEVICE_TYPE_DCACConverter] = np.asarray([conv.name for conv in self.dcac_converters], dtype=object)
        return out

    def _populate_measurement_device_pos_from_sub_estimators(
        self,
        *,
        force: bool = False,
        name_attach_codes=None,
    ) -> None:
        table = getattr(self.measurements, "table", None)
        if table is None or len(table.idx) != len(self.measurements):
            return
        n_rows = int(table.idx.size)
        if n_rows == 0:
            table.device_pos = np.asarray([], dtype=np.int64)
            return
        meas_ppc = getattr(self, "meas_ppc", None)
        existing_device_pos = getattr(table, "device_pos", None)
        if existing_device_pos is not None and np.asarray(existing_device_pos).size == n_rows:
            device_pos = np.asarray(existing_device_pos, dtype=np.int64).copy()
        else:
            ppc_device_pos = meas_ppc.get("device_pos") if isinstance(meas_ppc, dict) else None
            if isinstance(ppc_device_pos, np.ndarray) and int(ppc_device_pos.size) == n_rows:
                device_pos = np.asarray(ppc_device_pos, dtype=np.int64).copy()
            else:
                device_pos = np.full(n_rows, -1, dtype=np.int64)

        sources_by_side = self._sub_measurement_sources_by_side
        rows_by_side = self._sub_measurement_source_rows_by_side
        source_count = int(getattr(self, "_sub_measurement_source_count", -1))
        can_reuse_partitions = (
            isinstance(sources_by_side, dict)
            and isinstance(rows_by_side, dict)
            and source_count == n_rows
        )
        if can_reuse_partitions:
            estimators = {"ac": self._ac_sub_estimator, "dc": self._dc_sub_estimator}
            for side, source in sources_by_side.items():
                estimator = estimators.get(side)
                estimator_measurements = getattr(estimator, "measurements", None) if estimator is not None else None
                source_table = getattr(estimator_measurements, "table", None)
                if source_table is None:
                    source_table = getattr(source, "table", None)
                rows = rows_by_side.get(side)
                source_pos = getattr(source_table, "device_pos", None) if source_table is not None else None
                if source_table is None or rows is None or source_pos is None:
                    continue
                rows = np.asarray(rows, dtype=np.int64)
                source_pos = np.asarray(source_pos, dtype=np.int64)
                if rows.size != source_pos.size or rows.size != int(getattr(source_table, "idx", np.asarray([])).size):
                    continue
                valid_rows = (rows >= 0) & (rows < n_rows) & (source_pos >= 0)
                if np.any(valid_rows):
                    device_pos[rows[valid_rows].astype(np.intp, copy=False)] = source_pos[
                        valid_rows
                    ].astype(np.int64, copy=False)

        previous_count = int(self._measurement_device_pos_populated_count)
        unresolved = device_pos < 0
        name_attach_done_count = int(self._measurement_device_pos_name_attach_count)
        should_attach = bool(force and np.any(unresolved) and name_attach_done_count != n_rows)
        if not should_attach and previous_count < 0:
            should_attach = bool(np.any(unresolved))

        if should_attach and isinstance(meas_ppc, dict):
            meas_ppc["device_pos"] = device_pos.copy()
            codes = np.asarray(getattr(table, "device_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)
            unresolved_codes = (
                np.unique(codes[unresolved])
                if codes.size == n_rows and np.any(unresolved)
                else np.asarray([], dtype=np.int16)
            )
            if name_attach_codes is not None:
                allowed_codes = np.asarray(tuple(int(code) for code in name_attach_codes), dtype=np.int16)
                unresolved_codes = unresolved_codes[np.isin(unresolved_codes, allowed_codes)]
            device_pos = attach_device_pos_from_name_arrays(
                meas_ppc,
                self._measurement_name_arrays_by_type_code(unresolved_codes),
            )
            if name_attach_codes is None:
                self._measurement_device_pos_name_attach_count = n_rows

        table.device_pos = device_pos
        cache = getattr(table, "_device_pos_plan_cache", None)
        if cache is not None:
            cache.clear()
        if can_reuse_partitions:
            for side, source in sources_by_side.items():
                source_table = getattr(source, "table", None)
                rows = rows_by_side.get(side)
                if source_table is None or rows is None:
                    continue
                rows = np.asarray(rows, dtype=np.int64)
                if rows.size == int(getattr(source_table, "idx", np.asarray([])).size):
                    sub_dp_copy = device_pos[rows.astype(np.intp, copy=False)].astype(np.int64, copy=True)
                    source_table.device_pos = sub_dp_copy
                    source_cache = getattr(source_table, "_device_pos_plan_cache", None)
                    if source_cache is not None:
                        source_cache.clear()
                    # 同步给子估计器自身深拷贝的 measurements.table，避免已归一化路径还原出全 -1 副本
                    sub_est = self._ac_sub_estimator if side == "ac" else (self._dc_sub_estimator if side == "dc" else None)
                    sub_est_tbl = getattr(getattr(sub_est, "measurements", None), "table", None)
                    if sub_est_tbl is not None and int(getattr(sub_est_tbl, "idx", np.asarray([])).size) == int(rows.size):
                        sub_est_tbl.device_pos = sub_dp_copy.copy()
                        sub_est_cache = getattr(sub_est_tbl, "_device_pos_plan_cache", None)
                        if sub_est_cache is not None:
                            sub_est_cache.clear()
        if isinstance(getattr(self, "meas_ppc", None), dict):
            self.meas_ppc["device_pos"] = device_pos
        if not can_reuse_partitions:
            self._sub_measurement_sources_by_side = None
            self._sub_measurement_source_rows_by_side = None
        self._sub_measurement_source_count = n_rows
        self._measurement_device_pos_populated_count = n_rows

    def _attach_converter_voltage_samples_to_sub_estimators(self) -> None:
        """提取 DCACConverter 上真实有效的 V_AC / V_DC 标幺量测并透传给 AC/DC 子估计器参与定电压母线竞选与求平均。"""
        for sub in (self._ac_sub_estimator, self._dc_sub_estimator):
            if sub is not None:
                sub._extra_voltage_sample_pos = np.empty(0, dtype=np.int32)
                sub._extra_voltage_sample_val = np.empty(0)
                sub._extra_voltage_sample_weight = np.empty(0)
        table = getattr(self.measurements, "table", None)
        if table is None or int(getattr(table.idx, "size", 0)) == 0:
            return
        status_code = measurement_table_status_code(table)
        weights = np.asarray(table.weight, dtype=np.float64)
        valid_mask = (
            np.asarray(table.valid, dtype=bool)
            & (status_code == MEAS_STATUS_NORMAL)
            & np.isfinite(weights) & (weights > 0.0)
        )
        if not np.any(valid_mask):
            return
        code = np.asarray(table.device_type_code, dtype=np.int16)
        meas_code = np.asarray(getattr(table, "meas_type_code", np.empty(0, dtype=np.int16)), dtype=np.int16)
        if meas_code.size != code.size:
            return
        dev_pos = self._hybrid_measurement_device_pos_array(table)
        val_arr = np.asarray(table.value, dtype=np.float64)
        valid_mask = self._reference_sample_mask(table, valid_mask)
        dcac_valid = valid_mask & (code == DEVICE_TYPE_DCACConverter) & (dev_pos >= 0)
        if not np.any(dcac_valid):
            return
        self._ensure_hybrid_converter_node_cache()
        dcac_ac_node = np.asarray(getattr(self, "_dcac_ac_node", np.empty(0, dtype=np.int64)), dtype=np.int64)
        dcac_dc_node = np.asarray(getattr(self, "_dcac_dc_node", np.empty(0, dtype=np.int64)), dtype=np.int64)

        if self._ac_sub_estimator is not None and dcac_ac_node.size:
            ac_rows = np.flatnonzero(dcac_valid & (meas_code == MEAS_TYPE_V_AC))
            if ac_rows.size:
                d_idx = dev_pos[ac_rows]
                in_r = (d_idx >= 0) & (d_idx < dcac_ac_node.size)
                if np.any(in_r):
                    ac_rows = ac_rows[in_r]
                    node_ids = dcac_ac_node[d_idx[in_r].astype(np.intp, copy=False)]
                    ac = self._ac_sub_estimator
                    ids = np.asarray(getattr(ac, "_ac_node_id_lookup_ids", np.empty(0, dtype=np.int64)), dtype=np.int64)
                    pos = np.asarray(getattr(ac, "_ac_node_id_lookup_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
                    if ids.size and pos.size == ids.size:
                        loc = np.searchsorted(ids, node_ids)
                        ok = (loc >= 0) & (loc < ids.size)
                        if np.any(ok):
                            ok_locs = loc[ok].astype(np.intp, copy=False)
                            ok[ok] = ids[ok_locs] == node_ids[ok]
                        if np.any(ok):
                            ac._extra_voltage_sample_pos = pos[loc[ok].astype(np.intp, copy=False)].astype(np.int32, copy=False)
                            ac._extra_voltage_sample_val = val_arr[ac_rows[ok]]
                            ac._extra_voltage_sample_weight = weights[ac_rows[ok]]

        if self._dc_sub_estimator is not None and dcac_dc_node.size:
            dc_rows = np.flatnonzero(dcac_valid & (meas_code == MEAS_TYPE_V_DC))
            if dc_rows.size:
                d_idx = dev_pos[dc_rows]
                in_r = (d_idx >= 0) & (d_idx < dcac_dc_node.size)
                if np.any(in_r):
                    dc_rows = dc_rows[in_r]
                    node_ids = dcac_dc_node[d_idx[in_r].astype(np.intp, copy=False)]
                    dc = self._dc_sub_estimator
                    # 优先使用全存活原始直流节点映射表，确保经闭合开关/零阻抗支路合并的非代表节点也能匹配至 solver_pos
                    dc_lookup_ids = np.asarray(
                        getattr(dc, "_node_idx_lookup_ids", np.empty(0, dtype=np.int64)),
                        dtype=np.int64,
                    )
                    dc_lookup_pos = np.asarray(
                        getattr(dc, "_node_idx_lookup_pos", np.empty(0, dtype=np.int64)),
                        dtype=np.int64,
                    )
                    if dc_lookup_ids.size and dc_lookup_pos.size == dc_lookup_ids.size:
                        loc = np.searchsorted(dc_lookup_ids, node_ids)
                        ok = (loc >= 0) & (loc < dc_lookup_ids.size)
                        if np.any(ok):
                            ok_locs = loc[ok].astype(np.intp, copy=False)
                            ok[ok] = dc_lookup_ids[ok_locs] == node_ids[ok]
                        if np.any(ok):
                            dc._extra_voltage_sample_pos = dc_lookup_pos[loc[ok].astype(np.intp, copy=False)].astype(np.int32, copy=False)
                            dc._extra_voltage_sample_val = val_arr[dc_rows[ok]]
                            dc._extra_voltage_sample_weight = weights[dc_rows[ok]]
                    else:
                        dc_ids = np.asarray(getattr(dc, "_node_idx_by_pos", np.empty(0, dtype=np.int64)), dtype=np.int64)
                        if dc_ids.size:
                            order = np.argsort(dc_ids)
                            sorted_ids = dc_ids[order]
                            loc = np.searchsorted(sorted_ids, node_ids)
                            ok = (loc >= 0) & (loc < sorted_ids.size)
                            if np.any(ok):
                                ok_locs = loc[ok].astype(np.intp, copy=False)
                                ok[ok] = sorted_ids[ok_locs] == node_ids[ok]
                            if np.any(ok):
                                dc._extra_voltage_sample_pos = order[loc[ok].astype(np.intp, copy=False)].astype(np.int32, copy=False)
                                dc._extra_voltage_sample_val = val_arr[dc_rows[ok]]
                                dc._extra_voltage_sample_weight = weights[dc_rows[ok]]

    def _finalize_sub_estimators_after_measurement_prepare(self) -> None:
        self._attach_converter_voltage_samples_to_sub_estimators()
        if self._ac_sub_estimator is not None and (
            getattr(self._ac_sub_estimator, "_defer_prepare_finalize_pending", False)
            or getattr(self._ac_sub_estimator, "_prepare_defer_finalize", False)
            or not hasattr(self._ac_sub_estimator, "voltage_col")
        ):
            self._ac_sub_estimator.finalize_prepare(
                prepare_active_measurements=False,
                measurements_already_normalized=True,
            )
            if bool(self._compatibility_device_views_ready):
                ac_ids = np.asarray(getattr(self._ac_sub_estimator, "_ac_node_ids", ()), dtype=np.int64)
                self.ac_reference_nodes = self._compat_reference_nodes(
                    self._ac_sub_estimator,
                    ac_ids,
                    getattr(self, "ac_node_by_idx", {}),
                )
        if self._dc_sub_estimator is not None and (
            getattr(self._dc_sub_estimator, "_defer_prepare_finalize_pending", False)
            or getattr(self._dc_sub_estimator, "_prepare_defer_finalize", False)
            or not hasattr(self._dc_sub_estimator, "voltage_col")
        ):
            self._dc_sub_estimator.finalize_prepare(
                prepare_active_measurements=False,
                measurements_already_normalized=True,
            )

    @staticmethod
    def _sub_estimator_updates_measurement_table(estimator) -> bool:
        return isinstance(estimator, (ACStateEstimator, DCStateEstimator))

    @staticmethod
    def _sync_partition_table_from_objects(measurements: Sequence[Measurement]) -> bool:
        table = getattr(measurements, "table", None)
        if table is None or len(table.idx) != len(measurements):
            return False
        for pos, meas in enumerate(measurements):
            table.valid[pos] = bool(meas.valid)
            table.weight[pos] = float(meas.weight)
            table.value[pos] = float(meas.value)
        return True

    def _hybrid_measurement_device_pos_array(self, table) -> np.ndarray:
        row_count = int(np.asarray(getattr(table, "idx", np.asarray([]))).size)
        device_pos = getattr(table, "device_pos", None)
        if device_pos is not None and np.asarray(device_pos).size == row_count:
            return np.asarray(device_pos, dtype=np.int64)
        meas_ppc = getattr(self, "meas_ppc", None)
        ppc_device_pos = meas_ppc.get("device_pos") if isinstance(meas_ppc, dict) else None
        if isinstance(ppc_device_pos, np.ndarray) and int(ppc_device_pos.size) == row_count:
            device_pos = np.asarray(ppc_device_pos, dtype=np.int64)
            table.device_pos = device_pos
            return device_pos
        device_pos = np.full(row_count, -1, dtype=np.int64)
        table.device_pos = device_pos
        return device_pos

    def _convert_hybrid_measurements_to_pu(
        self,
        measurements: Sequence[Measurement],
        *,
        already_normalized: bool = False,
    ) -> None:
        table = getattr(measurements, "table", None)
        has_table = table is not None and len(table.idx) == len(measurements)
        if not has_table:
            self._warn_missing_device_pos("convert_hybrid_measurements_no_table", DEVICE_TYPE_DCACConverter)
            return

        is_already_pu = bool(already_normalized or getattr(measurements, "normalized", False))
        raw_values_before_scale = np.asarray(table.value, dtype=np.float64).copy()
        status = measurement_table_status_code(table)
        active = (
            np.asarray(table.valid, dtype=bool)
            & (np.asarray(table.weight, dtype=np.float64) > 0.0)
            & (status == MEAS_STATUS_NORMAL)
        )
        if (not is_already_pu) and np.any(active):
            scale = np.ones(table.value.size, dtype=np.float64)
            code = np.asarray(table.device_type_code, dtype=np.int16)
            meas_code = np.asarray(getattr(table, "meas_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)
            if meas_code.size != table.value.size:
                meas_code = np.zeros(table.value.size, dtype=np.int16)
            device_pos = self._hybrid_measurement_device_pos_array(table)
            self._ensure_hybrid_converter_scale_cache()

            n_dcac_conv = len(self.dcac_converters)
            dcac_rows = np.flatnonzero(
                active
                & (code == DEVICE_TYPE_DCACConverter)
                & (device_pos >= 0)
                & (device_pos < n_dcac_conv)
            )
            if dcac_rows.size:
                dcac_pos = device_pos[dcac_rows].astype(np.intp, copy=False)
                scale_vals = np.ones(dcac_rows.size, dtype=np.float64)
                dcac_meas = meas_code[dcac_rows]
                power_mask = (
                    (dcac_meas == MEAS_TYPE_P_DC)
                    | (dcac_meas == MEAS_TYPE_P_AC)
                    | (dcac_meas == MEAS_TYPE_Q_AC)
                    | (dcac_meas == MEAS_TYPE_P_LOSS_BALANCE)
                )
                scale_vals[power_mask] = self._power_file_base()
                mask = dcac_meas == MEAS_TYPE_V_DC
                scale_vals[mask] = self._dcac_dc_v_file_scale_by_pos[dcac_pos[mask]]
                mask = dcac_meas == MEAS_TYPE_I_DC
                scale_vals[mask] = self._dcac_dc_i_file_scale_by_pos[dcac_pos[mask]]
                mask = dcac_meas == MEAS_TYPE_V_AC
                scale_vals[mask] = self._dcac_ac_v_file_scale_by_pos[dcac_pos[mask]]
                mask = dcac_meas == MEAS_TYPE_I_AC
                scale_vals[mask] = self._dcac_ac_i_file_scale_by_pos[dcac_pos[mask]]
                scale[dcac_rows] = scale_vals

            table.value[active] = np.divide(
                table.value[active],
                scale[active],
                out=table.value[active].copy(),
                where=np.abs(scale[active]) > 1e-12,
            )

        from secore.meas_prefilter import (
            build_hybrid_dcac_device_limits_lookup,
            prefilter_electric_measurements,
        )

        net_obj = getattr(self, "network", None)
        hybrid_ppc = getattr(net_obj, "ppc", None)
        ac_ppc = getattr(net_obj, "_ac_ppc", None)
        if ac_ppc is None and self._ac_sub_estimator is not None:
            ac_ppc = self._ac_sub_estimator._ac_ppc_dict()
        dc_ppc = getattr(net_obj, "_dc_ppc", None)
        if dc_ppc is None and self._dc_sub_estimator is not None:
            dc_ppc = self._dc_sub_estimator._dc_ppc_dict()
        dcac_device_limits = build_hybrid_dcac_device_limits_lookup(
            hybrid_ppc,
            ac_ppc,
            dc_ppc,
            getattr(self, "dcac_converters", ()),
        )
        ac_i_fac = 1.0e-3
        dc_i_fac = 1.0e-3
        ac_sub = self._ac_sub_estimator
        if ac_sub is not None:
            ac_i_fac = (
                float(getattr(ac_sub, "i_scale", 1.0))
                * float(getattr(ac_sub, "u_scale", 1.0))
                * float(getattr(ac_sub, "p_base_kW", 1000.0))
                / (1000.0 * max(float(getattr(ac_sub, "p_base", 1.0)), 1e-12))
            )
        dc_sub = self._dc_sub_estimator
        if dc_sub is not None:
            dc_i_fac = (
                float(getattr(dc_sub, "i_scale", 1.0))
                * float(getattr(dc_sub, "u_scale", 1.0))
                * float(getattr(dc_sub, "p_base_kW", 1000.0))
                / (1000.0 * max(float(getattr(dc_sub, "p_base", 1.0)), 1e-12))
            )
        prefilter_electric_measurements(
            table,
            self.params,
            raw_values=raw_values_before_scale,
            dead_power_scale=float(self._power_file_base()),
            dead_current_unit_factor=(ac_i_fac, dc_i_fac),
            side="hybrid",
            device_limits_lookup=dcac_device_limits,
            values_already_pu=is_already_pu,
        )
        object_count = list.__len__(measurements) if isinstance(measurements, list) else 0
        if object_count == table.value.size and object_count > 0:
            for pos, meas in enumerate(list.__iter__(measurements)):
                meas.value = float(table.value[pos])
                meas.valid = bool(table.valid[pos])
                meas.status = int(status[pos])
        else:
            source = getattr(measurements, "source", None)
            source_rows = getattr(measurements, "rows", None)
            source_count = list.__len__(source) if isinstance(source, list) else 0
            if source_count > 0 and source_rows is not None:
                for pos, source_row in enumerate(source_rows):
                    source[int(source_row)].value = float(table.value[pos])
                    source[int(source_row)].valid = bool(table.valid[pos])
                    source[int(source_row)].status = int(status[pos])

    def _sync_measurement_table_from_partition_tables(
        self,
        sources: Dict[str, Sequence[Measurement]],
    ) -> None:
        master_table = getattr(self.measurements, "table", None)
        if master_table is None or len(master_table.idx) != len(self.measurements):
            self._sync_measurement_table_from_objects()
            return
        rows_by_side = self._sub_measurement_source_rows_by_side
        if rows_by_side is None:
            self._sync_measurement_table_from_objects()
            return
        for side, measurements in sources.items():
            rows = np.asarray(rows_by_side.get(side, ()), dtype=np.int64)
            table = getattr(measurements, "table", None)
            if table is None or len(table.idx) != len(measurements) or rows.size != len(measurements):
                self._sync_measurement_table_from_objects()
                return
            if rows.size == 0:
                continue
            # A side partition may reject additional rows, but it must not
            # reactivate rows already rejected by Hybrid-level ownership or
            # device-position validation.
            prev_valid = np.asarray(master_table.valid[rows], dtype=bool)
            part_valid = np.asarray(table.valid, dtype=bool)
            master_table.valid[rows] = prev_valid & part_valid
            master_table.weight[rows] = table.weight
            master_table.value[rows] = table.value
            master_status = measurement_table_status_code(master_table)
            part_status = measurement_table_status_code(table)
            newly_rejected = prev_valid & (~part_valid)
            if np.any(newly_rejected):
                master_status[rows[newly_rejected]] = part_status[newly_rejected]
            part_reasons = getattr(table, "prefilter_reason", None)
            if isinstance(part_reasons, np.ndarray) and int(part_reasons.size) == rows.size:
                from secore.meas_prefilter import ensure_prefilter_reason_array

                master_reasons = ensure_prefilter_reason_array(master_table)
                fill_mask = (master_reasons[rows] == "") & (part_reasons != "")
                if np.any(fill_mask):
                    master_reasons[rows[fill_mask]] = part_reasons[fill_mask]
        master_reasons_final = getattr(master_table, "prefilter_reason", None)
        if master_reasons_final is not None:
            self._prefilter_reasons = master_reasons_final

    def _sync_measurement_table_from_objects(self) -> None:
        table = getattr(self.measurements, "table", None)
        if table is None or len(table.idx) != len(self.measurements):
            return
        for pos, meas in enumerate(self.measurements):
            table.valid[pos] = bool(meas.valid)
            table.weight[pos] = float(meas.weight)
            table.value[pos] = float(meas.value)

    @staticmethod
    def _lookup_node_values_by_idx(
        node_idx: np.ndarray,
        ids: np.ndarray,
        pos: np.ndarray,
        values: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.ones(nodes.size, dtype=np.float64)
        matched_rows = np.zeros(nodes.size, dtype=bool)
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if nodes.size == 0 or ids.size == 0 or pos.size == 0 or values.size == 0:
            return out, matched_rows
        loc = np.searchsorted(ids, nodes)
        in_range = loc < ids.size
        if not np.any(in_range):
            return out, matched_rows
        rows = np.flatnonzero(in_range)
        loc_rows = loc[rows].astype(np.intp, copy=False)
        matched = ids[loc_rows] == nodes[rows]
        if not np.any(matched):
            return out, matched_rows
        matched_row_idx = rows[matched]
        value_pos = pos[loc[matched_row_idx].astype(np.intp, copy=False)]
        valid = (value_pos >= 0) & (value_pos < values.size)
        if np.any(valid):
            final_rows = matched_row_idx[valid]
            out[final_rows] = values[value_pos[valid].astype(np.intp, copy=False)]
            matched_rows[final_rows] = True
        return out, matched_rows

    def _ac_voltage_base_array(self, node_idx: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.ones(nodes.size, dtype=np.float64)
        matched = np.zeros(nodes.size, dtype=bool)
        estimator = self._ac_sub_estimator
        if estimator is not None and nodes.size:
            out, matched = self._lookup_node_values_by_idx(
                nodes,
                getattr(estimator, "_ac_node_id_lookup_ids", np.asarray([], dtype=np.int64)),
                getattr(estimator, "_ac_node_id_lookup_pos", np.asarray([], dtype=np.int64)),
                getattr(estimator, "_ac_node_vbase_by_pos", np.asarray([], dtype=np.float64)),
            )
        if nodes.size and not np.all(matched):
            node_dict = getattr(getattr(self.network, "ac", None), "node_dict", {})
            for row in np.flatnonzero(~matched):
                node = node_dict.get(int(nodes[int(row)]))
                if node is not None:
                    out[int(row)] = float(getattr(node, "vbase", 1.0) or 1.0)
        return out

    def _dc_voltage_base_array(self, node_idx: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.ones(nodes.size, dtype=np.float64)
        matched = np.zeros(nodes.size, dtype=bool)
        estimator = self._dc_sub_estimator
        if estimator is not None and nodes.size:
            out, matched = self._lookup_node_values_by_idx(
                nodes,
                getattr(estimator, "_node_idx_lookup_ids", np.asarray([], dtype=np.int64)),
                getattr(estimator, "_node_idx_lookup_pos", np.asarray([], dtype=np.int64)),
                getattr(estimator, "_node_vbase_by_pos", np.asarray([], dtype=np.float64)),
            )
        if nodes.size and not np.all(matched):
            node_dict = getattr(getattr(self.network, "dc", None), "node_dict", {})
            for row in np.flatnonzero(~matched):
                node = node_dict.get(int(nodes[int(row)]))
                if node is not None:
                    out[int(row)] = float(getattr(node, "vbase", 1.0) or 1.0)
        return out

    def _ac_current_base_array(self, node_idx: np.ndarray) -> np.ndarray:
        voltage_base = self._ac_voltage_base_array(node_idx)
        current = np.ones(voltage_base.size, dtype=np.float64)
        valid = np.abs(voltage_base) > 1e-12
        if np.any(valid):
            current[valid] = self.p_base_kW / (1000.0 * np.sqrt(3.0) * np.abs(voltage_base[valid]))
        return self.i_scale * current

    def _dc_current_base_array(self, node_idx: np.ndarray) -> np.ndarray:
        voltage_base = self._dc_voltage_base_array(node_idx)
        current = np.ones(voltage_base.size, dtype=np.float64)
        dc_sub = self._dc_sub_estimator
        dc_p_base_kw = float(getattr(dc_sub, "p_base_kW", self.p_base_kW)) if dc_sub is not None else float(self.p_base_kW)
        dc_i_scale = float(getattr(dc_sub, "i_scale", self.i_scale)) if dc_sub is not None else float(self.i_scale)
        valid = np.abs(voltage_base) > 1e-12
        if np.any(valid):
            current[valid] = dc_p_base_kw / (1000.0 * np.abs(voltage_base[valid]))
        return dc_i_scale * current

    def _ensure_hybrid_converter_node_cache(self) -> None:
        dcac_count = len(self.dcac_converters)
        if (
            getattr(self, "_dcac_count", None) == dcac_count
            and hasattr(self, "_dcac_dc_node")
            and hasattr(self, "_dcac_ac_node")
        ):
            return
        self._dcac_count = dcac_count
        self._dcac_dc_node = np.asarray([int(conv.dc_node) for conv in self.dcac_converters], dtype=np.int64)
        self._dcac_ac_node = np.asarray([int(conv.ac_node) for conv in self.dcac_converters], dtype=np.int64)
        if hasattr(self, "_hybrid_converter_scale_cache_key"):
            delattr(self, "_hybrid_converter_scale_cache_key")

    def _ensure_hybrid_converter_scale_cache(self) -> None:
        self._ensure_hybrid_converter_node_cache()
        ac_sub = self._ac_sub_estimator
        dc_sub = self._dc_sub_estimator
        ac_u_scale = float(getattr(ac_sub, "u_scale", getattr(self, "u_scale", 1.0))) if ac_sub is not None else float(getattr(self, "u_scale", 1.0))
        dc_u_scale = float(getattr(dc_sub, "u_scale", getattr(self, "u_scale", 1.0))) if dc_sub is not None else float(getattr(self, "u_scale", 1.0))
        dc_p_base_kw = float(getattr(dc_sub, "p_base_kW", getattr(self, "p_base_kW", 1.0))) if dc_sub is not None else float(getattr(self, "p_base_kW", 1.0))
        dc_i_scale = float(getattr(dc_sub, "i_scale", getattr(self, "i_scale", 1.0))) if dc_sub is not None else float(getattr(self, "i_scale", 1.0))
        cache_key = (
            int(self._dcac_count),
            float(getattr(self, "p_base_kW", 1.0)),
            ac_u_scale,
            float(getattr(self, "i_scale", 1.0)),
            dc_p_base_kw,
            dc_u_scale,
            dc_i_scale,
        )
        if getattr(self, "_hybrid_converter_scale_cache_key", None) == cache_key:
            return
        dcac_dc_v = self._dc_voltage_base_array(self._dcac_dc_node)
        dcac_ac_v = self._ac_voltage_base_array(self._dcac_ac_node)
        self._dcac_dc_v_file_scale_by_pos = dc_u_scale * dcac_dc_v
        self._dcac_ac_v_file_scale_by_pos = ac_u_scale * dcac_ac_v
        self._dcac_dc_i_file_scale_by_pos = self._dc_current_base_array(self._dcac_dc_node)
        self._dcac_ac_i_file_scale_by_pos = self._ac_current_base_array(self._dcac_ac_node)
        self._hybrid_converter_scale_cache_key = cache_key

    def _power_file_base(self) -> float:
        return self.p_base

    def _measurement_spec(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
        value: float,
        device_name: str = "",
    ) -> "_HybridConverterMeasurementSpec":
        device_type_code = int(device_type_code)
        meas_type_code = int(meas_type_code)
        pos_value = int(device_pos)
        if device_type_code <= 0 or meas_type_code <= 0 or pos_value < 0:
            self._warn_missing_device_pos("measurement_spec", device_type_code, device_name, meas_type_code)
        device_type = DEVICE_TYPE_NAMES.get(device_type_code, "")
        meas_type = MEAS_TYPE_NAMES.get(meas_type_code, "")
        return self._HybridConverterMeasurementSpec(
            device_type,
            device_name,
            meas_type,
            float(value),
            device_type_code,
            pos_value,
            meas_type_code,
        )

    def _pseudo_measurement_table_from_objects(
        self,
        measurements: Sequence[Measurement],
    ) -> MeasurementTable:
        count = len(measurements)
        idx = np.empty(count, dtype=np.int64)
        name = np.empty(count, dtype=object)
        device_type = np.empty(count, dtype=object)
        device_name = np.empty(count, dtype=object)
        meas_type = np.empty(count, dtype=object)
        weight = np.empty(count, dtype=np.float64)
        valid = np.ones(count, dtype=bool)
        value = np.empty(count, dtype=np.float64)
        device_type_code = np.empty(count, dtype=np.int16)
        meas_type_code = np.empty(count, dtype=np.int16)
        device_pos = np.empty(count, dtype=np.int64)
        angle_mask = np.zeros(count, dtype=bool)
        status_code = np.full(count, MEAS_STATUS_PSEUDO, dtype=np.int16)
        name_ids = np.full(count, -1, dtype=np.int64)
        rows_by_code: Dict[int, List[int]] = {}
        for pos, measurement in enumerate(measurements):
            idx[pos] = int(measurement.idx)
            name[pos] = measurement.name
            device_type[pos] = measurement.device_type
            device_name[pos] = measurement.device_name
            meas_type[pos] = measurement.meas_type
            weight[pos] = float(measurement.weight)
            valid[pos] = bool(measurement.valid)
            value[pos] = float(measurement.value)
            type_code = int(getattr(measurement, "device_type_code", 0))
            kind_code = int(getattr(measurement, "meas_type_code", 0))
            pos_value = int(getattr(measurement, "device_pos", -1))
            if type_code <= 0 or kind_code <= 0 or pos_value < 0:
                self._warn_missing_device_pos(
                    "pseudo_table",
                    type_code,
                    getattr(measurement, "device_name", ""),
                    kind_code,
                )
            device_type_code[pos] = type_code
            meas_type_code[pos] = kind_code
            device_pos[pos] = pos_value
            rows_by_code.setdefault(type_code, []).append(pos)
        value, weight = normalize_pseudo_measurement_arrays(
            meas_type_code,
            value,
            weight,
            weight_v=self.pseudo_measurement_weight_v,
            weight_pq=self.pseudo_measurement_weight_pq,
            preserve_explicit_pq_weight=False,
            preserve_valid_v_prior=True,
        )
        return MeasurementTable(
            idx=idx,
            name=name,
            device_type=device_type,
            device_name=device_name,
            meas_type=meas_type,
            weight=weight,
            valid=valid,
            value=value,
            device_type_code=device_type_code,
            angle_mask=angle_mask,
            status_code=status_code,
            rows_by_device_type_code={
                int(code): np.asarray(rows, dtype=np.int64)
                for code, rows in rows_by_code.items()
            },
            device_name_id=name_ids,
            meas_type_code=meas_type_code,
            device_pos=device_pos,
        )

    def _append_pseudo_measurement_objects(
        self,
        measurements: Sequence[Measurement],
    ) -> MeasurementTable:
        if not measurements:
            return MeasurementTable(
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
                device_name_id=np.asarray([], dtype=np.int64),
                meas_type_code=np.asarray([], dtype=np.int16),
                device_pos=np.asarray([], dtype=np.int64),
            )
        tail_table = self._pseudo_measurement_table_from_objects(measurements)
        master_table = getattr(self.measurements, "table", None)
        if master_table is None or int(master_table.idx.size) != len(self.measurements):
            master_table = _measurement_table_from_measurements(self.measurements)
        new_table = concat_measurement_tables(master_table, tail_table)
        self.measurement_table = new_table
        self.measurements = TableBackedMeasurementList(
            new_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self._invalidate_measurement_activity_summary(preserve_real_voltage_cache=True)
        return tail_table

    def _measurement_table_with_string_columns(self, table: MeasurementTable) -> MeasurementTable:
        count = int(table.idx.size)
        if (
            int(np.asarray(table.name, dtype=object).size) == count
            and int(np.asarray(table.device_type, dtype=object).size) == count
            and int(np.asarray(table.device_name, dtype=object).size) == count
            and int(np.asarray(table.meas_type, dtype=object).size) == count
        ):
            return table
        idx = np.asarray(table.idx, dtype=np.int64)
        device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
        meas_type_code = np.asarray(getattr(table, "meas_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)
        device_pos = np.asarray(getattr(table, "device_pos", np.asarray([], dtype=np.int64)), dtype=np.int64)
        if meas_type_code.size != count:
            meas_type_code = np.zeros(count, dtype=np.int16)
        if device_pos.size != count:
            device_pos = np.full(count, -1, dtype=np.int64)
        name = (
            np.asarray(table.name, dtype=object)
            if int(np.asarray(table.name, dtype=object).size) == count
            else np.asarray([f"m{int(value)}" for value in idx], dtype=object)
        )
        device_type = (
            np.asarray(table.device_type, dtype=object)
            if int(np.asarray(table.device_type, dtype=object).size) == count
            else np.asarray([DEVICE_TYPE_NAMES.get(int(code), "") for code in device_type_code], dtype=object)
        )
        device_name = (
            np.asarray(table.device_name, dtype=object)
            if int(np.asarray(table.device_name, dtype=object).size) == count
            else self._device_name_array_from_table(table, device_type_code, device_pos)
        )
        meas_type = (
            np.asarray(table.meas_type, dtype=object)
            if int(np.asarray(table.meas_type, dtype=object).size) == count
            else np.asarray([MEAS_TYPE_NAMES.get(int(code), "") for code in meas_type_code], dtype=object)
        )
        return MeasurementTable(
            idx=idx,
            name=name,
            device_type=device_type,
            device_name=device_name,
            meas_type=meas_type,
            weight=np.asarray(table.weight, dtype=np.float64),
            valid=np.asarray(table.valid, dtype=bool),
            value=np.asarray(table.value, dtype=np.float64),
            device_type_code=device_type_code,
            angle_mask=np.asarray(table.angle_mask, dtype=bool),
            status_code=measurement_table_status_code(table).copy(),
            rows_by_device_type_code=getattr(table, "rows_by_device_type_code", None),
            device_name_id=getattr(table, "device_name_id", None),
            meas_type_code=meas_type_code,
            device_pos=device_pos,
        )

    def _device_name_array_from_table(
        self,
        table: MeasurementTable,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
    ) -> np.ndarray:
        device_name_id = getattr(table, "device_name_id", None)
        meas_ppc = getattr(self, "meas_ppc", {})
        device_names = meas_ppc.get("device_names") if isinstance(meas_ppc, dict) else None
        if device_name_id is not None and isinstance(device_names, np.ndarray):
            ids = np.asarray(device_name_id, dtype=np.int64)
            names = np.asarray(device_names, dtype=object)
            if ids.size == int(device_type_code.size) and names.size:
                out = np.empty(ids.size, dtype=object)
                out[:] = ""
                valid = (ids >= 0) & (ids < names.size)
                if np.any(valid):
                    out[valid] = names[ids[valid].astype(np.intp, copy=False)]
                missing = ~valid
                if np.any(missing):
                    fallback = self._device_name_array_from_type_pos(device_type_code[missing], device_pos[missing])
                    out[missing] = fallback
                return out
        return self._device_name_array_from_type_pos(device_type_code, device_pos)

    def _device_name_array_from_type_pos(
        self,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
    ) -> np.ndarray:
        names = np.empty(int(device_type_code.size), dtype=object)
        names[:] = ""
        type_codes = np.asarray(device_type_code, dtype=np.int16)
        positions = np.asarray(device_pos, dtype=np.int64)
        names_by_code = self._measurement_name_arrays_by_type_code(np.unique(type_codes))
        for code in np.unique(type_codes):
            rows = np.flatnonzero(type_codes == code)
            code_names = np.asarray(names_by_code.get(int(code), ()), dtype=object)
            row_pos = positions[rows]
            valid = (row_pos >= 0) & (row_pos < code_names.size)
            if np.any(valid):
                names[rows[valid]] = code_names[row_pos[valid].astype(np.intp, copy=False)]
            if np.any(~valid):
                names[rows[~valid]] = np.asarray(
                    [f"pos:{int(value)}" for value in row_pos[~valid]],
                    dtype=object,
                )
        return names

    def _add_pseudo_power_measurements(self) -> int:
        """Delegate AC/DC pseudo rows, then add missing converter-device pseudo rows."""
        if self._ac_sub_estimator is not None:
            add_balance = getattr(self._ac_sub_estimator, "_add_power_balance_constraint_measurements", None)
            add_zloop = getattr(self._ac_sub_estimator, "_add_zero_impedance_loop_rank_pseudo_measurements", None)
            add_acac_loss = getattr(self._ac_sub_estimator, "_add_acac_loss_balance_constraints", None)
            methods = ["_add_pseudo_power_measurements"]
            if callable(add_balance):
                methods.append("_add_power_balance_constraint_measurements")
            if callable(add_zloop):
                methods.append("_add_zero_impedance_loop_rank_pseudo_measurements")
            if callable(add_acac_loss):
                methods.append("_add_acac_loss_balance_constraints")
            max_idx = self._max_measurement_idx_fast(self.measurements)
            self._call_sub_sequence_with_measurements(
                self._ac_sub_estimator,
                self.measurements,
                methods,
                preserve_max_idx=True,
                summary_measurements=self._initial_measurement_sources_by_side()["ac"],
                summary_max_idx=max_idx,
                summary_voltage_node_mapper=self._sub_voltage_node_mapper(self._ac_sub_estimator),
                capture_attrs=("measurements", "measurement_table", "_max_measurement_idx"),
                captured_attrs=(captured_attrs := {}),
            )
            self._adopt_sub_measurement_update(captured_attrs)
        if self._dc_sub_estimator is not None:
            add_constraints = getattr(self._dc_sub_estimator, "_add_zero_branch_constraint_measurements", None)
            add_dc_balance = getattr(self._dc_sub_estimator, "_add_power_balance_constraint_measurements", None)
            add_dcdc_loss = getattr(self._dc_sub_estimator, "_add_dcdc_loss_balance_constraints", None)
            methods = ["_add_pseudo_power_measurements"]
            if callable(add_constraints):
                methods.append("_add_zero_branch_constraint_measurements")
            if callable(add_dc_balance):
                methods.append("_add_power_balance_constraint_measurements")
            if callable(add_dcdc_loss):
                methods.append("_add_dcdc_loss_balance_constraints")
            max_idx = self._max_measurement_idx_fast(self.measurements)
            self._call_sub_sequence_with_measurements(
                self._dc_sub_estimator,
                self.measurements,
                methods,
                summary_measurements=self._initial_measurement_sources_by_side()["dc"],
                summary_max_idx=max_idx,
                summary_voltage_node_mapper=self._sub_voltage_node_mapper(self._dc_sub_estimator),
                capture_attrs=("measurements", "measurement_table", "_max_measurement_idx"),
                captured_attrs=(captured_attrs := {}),
            )
            self._adopt_sub_measurement_update(captured_attrs)
        # 保留并耦合换流器所在零注入 AC/DC 母线的精确 KCL 守恒方程 + 换流器有功损耗守恒方程，
        # 不再在可观测性分析前无条件注入 DCACConverter 假功率伪量测，真实欠秩换流器由后续数值秩分析按需精准补盲。
        self._add_dcac_loss_balance_constraints()
        self.converter_pseudo_measurement_count = 0
        return 0

    def _disable_coupled_ac_power_balance_rows(self) -> None:
        coupled_pos = self._converter_coupled_ac_device_positions()
        if coupled_pos.size == 0:
            return
        table = getattr(self.measurements, "table", None)
        if table is not None:
            table_size = int(table.idx.size)
            if table_size:
                rows_by_code = getattr(table, "rows_by_device_type_code", None) or {}
                balance_code = int(DEVICE_TYPE_ACPowerBalance)
                balance_rows = rows_by_code.get(balance_code)
                if balance_rows is None:
                    balance_rows = np.flatnonzero(np.asarray(table.device_type_code, dtype=np.int16) == balance_code)
                else:
                    balance_rows = np.asarray(balance_rows, dtype=np.int64)
                if balance_rows.size:
                    matched = np.zeros(balance_rows.size, dtype=bool)
                    device_pos = getattr(table, "device_pos", None)
                    if device_pos is not None and np.asarray(device_pos).size == table_size:
                        matched |= np.isin(
                            np.asarray(device_pos, dtype=np.int64)[balance_rows.astype(np.intp, copy=False)],
                            coupled_pos,
                        )
                    else:
                        self._warn_missing_device_pos("disable_coupled_ac_power_balance", balance_code)
                    if np.any(matched):
                        disable_rows = balance_rows[matched]
                        table.valid[disable_rows] = False
                        measurement_table_status_code(table)[disable_rows] = MEAS_STATUS_INVALID
                        self._invalidate_measurement_activity_summary()
            return
        self._warn_missing_device_pos("disable_coupled_ac_power_balance_no_table", DEVICE_TYPE_ACPowerBalance)

    def _disable_coupled_dc_power_balance_rows(self) -> None:
        """禁用外接了交直流换流器的直流母线上的纯零注入 DCPowerBalance 行。"""
        if not self.dcac_converters or self._dc_sub_estimator is None:
            return
        dcac_dc_nodes = np.asarray(getattr(self, "_dcac_dc_node", ()), dtype=np.int64)
        if dcac_dc_nodes.size == 0:
            dcac_dc_nodes = np.asarray([int(conv.dc_node) for conv in self.dcac_converters], dtype=np.int64)
        coupled_pos = self._dc_node_pos_for_idx_array(dcac_dc_nodes)
        coupled_pos = np.unique(coupled_pos[coupled_pos >= 0])
        if coupled_pos.size == 0:
            return
        table = getattr(self.measurements, "table", None)
        if table is None or int(table.idx.size) == 0:
            return
        table_size = int(table.idx.size)
        rows_by_code = getattr(table, "rows_by_device_type_code", None) or {}
        balance_code = int(DEVICE_TYPE_DCPowerBalance)
        balance_rows = rows_by_code.get(balance_code)
        if balance_rows is None:
            balance_rows = np.flatnonzero(np.asarray(table.device_type_code, dtype=np.int16) == balance_code)
        else:
            balance_rows = np.asarray(balance_rows, dtype=np.int64)
        if balance_rows.size == 0:
            return
        device_pos = getattr(table, "device_pos", None)
        if device_pos is not None and np.asarray(device_pos).size == table_size:
            matched = np.isin(
                np.asarray(device_pos, dtype=np.int64)[balance_rows.astype(np.intp, copy=False)],
                coupled_pos,
            )
            if np.any(matched):
                disable_rows = balance_rows[matched]
                table.valid[disable_rows] = False
                measurement_table_status_code(table)[disable_rows] = MEAS_STATUS_INVALID
                self._invalidate_measurement_activity_summary()

    def _add_dcac_loss_balance_constraints(self) -> None:
        """为每台活跃 DCACConverter 追加有功损耗守恒紧约束: V_dc^2*V_ac^2*(P_dc+P_ac) - r1*P_dc^2*V_ac^2 - r2*(P_ac^2+Q_ac^2)*V_dc^2 = 0。"""
        n_conv = len(self.dcac_converters)
        if n_conv == 0:
            return
        master_table = getattr(self.measurements, "table", None)
        if master_table is None or int(master_table.idx.size) != len(self.measurements):
            master_table = _measurement_table_from_measurements(self.measurements)
        n_master = int(master_table.idx.size)

        need_conv = np.ones(n_conv, dtype=bool)
        med_w = 100.0
        if n_master > 0:
            dt_m = np.asarray(master_table.device_type_code, dtype=np.int16)
            mt_m = np.asarray(
                getattr(master_table, "meas_type_code", np.zeros(n_master, dtype=np.int16)),
                dtype=np.int16,
            )
            val_m = np.asarray(master_table.valid, dtype=bool)
            st_m = measurement_table_status_code(master_table)
            w_m = np.asarray(master_table.weight, dtype=np.float64)
            real_m = (
                val_m
                & (st_m == MEAS_STATUS_NORMAL)
                & (dt_m != DEVICE_TYPE_ACPowerBalance)
                & (dt_m != DEVICE_TYPE_DCPowerBalance)
                & (mt_m != MEAS_TYPE_P_LOSS_BALANCE)
                & np.isfinite(w_m)
                & (w_m > 0.0)
            )
            if np.any(real_m):
                med_w = float(np.median(w_m[real_m]))
            loss_w = float(np.clip(max(2.0e3 * med_w, 5.0e3), 1.0e3, 5.0e5))

            exist_loss = np.flatnonzero(
                val_m & (dt_m == DEVICE_TYPE_DCACConverter) & (mt_m == MEAS_TYPE_P_LOSS_BALANCE)
            )
            if exist_loss.size > 0:
                dp_m = getattr(master_table, "device_pos", None)
                if dp_m is not None and np.asarray(dp_m).size == n_master:
                    dp_arr_m = np.asarray(dp_m, dtype=np.int64)
                    for r_l in exist_loss.tolist():
                        cp = int(dp_arr_m[r_l])
                        if 0 <= cp < n_conv:
                            master_table.weight[r_l] = max(float(master_table.weight[r_l]), loss_w)
                            need_conv[cp] = False
        else:
            loss_w = 5.0e4

        add_pos = np.flatnonzero(need_conv).astype(np.int64)
        count = int(add_pos.size)
        if count == 0:
            return
        next_idx = self._max_measurement_idx_fast(self.measurements) + 1
        need_strings = int(np.asarray(master_table.name, dtype=object).size) == n_master and n_master > 0
        if need_strings:
            conv_names = [self.dcac_converters[int(p)].name for p in add_pos.tolist()]
            name_arr = np.asarray([f"constraint_dcac_loss_{cn}" for cn in conv_names], dtype=object)
            dt_str_arr = np.full(count, "DCACConverter", dtype=object)
            dn_str_arr = np.asarray(conv_names, dtype=object)
            mt_str_arr = np.full(count, "P_LOSS_BALANCE", dtype=object)
        else:
            empty_obj = np.asarray([], dtype=object)
            name_arr = dt_str_arr = dn_str_arr = mt_str_arr = empty_obj

        loss_table = MeasurementTable(
            idx=np.arange(next_idx, next_idx + count, dtype=np.int64),
            name=name_arr,
            device_type=dt_str_arr,
            device_name=dn_str_arr,
            meas_type=mt_str_arr,
            weight=np.full(count, loss_w, dtype=np.float64),
            valid=np.ones(count, dtype=bool),
            value=np.zeros(count, dtype=np.float64),
            device_type_code=np.full(count, DEVICE_TYPE_DCACConverter, dtype=np.int16),
            angle_mask=np.zeros(count, dtype=bool),
            status_code=np.full(count, MEAS_STATUS_NORMAL, dtype=np.int16),
            rows_by_device_type_code={int(DEVICE_TYPE_DCACConverter): np.arange(count, dtype=np.int64)},
            device_name_id=np.full(count, -1, dtype=np.int64),
            meas_type_code=np.full(count, MEAS_TYPE_P_LOSS_BALANCE, dtype=np.int16),
            device_pos=add_pos,
        )
        new_table = concat_measurement_tables(master_table, loss_table)
        self.measurement_table = new_table
        self.measurements = TableBackedMeasurementList(
            new_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self._invalidate_measurement_activity_summary(preserve_real_voltage_cache=True)

    def _add_hybrid_pseudo_measurements(self) -> int:
        n_conv = len(self.dcac_converters)
        if n_conv == 0:
            self.converter_pseudo_measurement_count = 0
            return 0
        measured_devices = self._active_hybrid_converter_measurement_devices()
        converter_keys = self._hybrid_converter_device_key_array()
        if converter_keys.size == n_conv and measured_devices:
            if len(measured_devices) >= n_conv and all(int(key) in measured_devices for key in converter_keys):
                return
            measured_sorted = np.fromiter(measured_devices, dtype=np.int64, count=len(measured_devices))
            if measured_sorted.size > 1:
                measured_sorted.sort()
            pos_hit = np.searchsorted(measured_sorted, converter_keys)
            in_measured = (pos_hit < measured_sorted.size) & (
                measured_sorted[np.minimum(pos_hit, measured_sorted.size - 1)] == converter_keys
            )
            missing_pos = np.flatnonzero(~in_measured)
        else:
            missing_pos = np.arange(n_conv, dtype=np.int64)
        if missing_pos.size == 0:
            return

        # 预取真实电压观测节点，对 V_DC / V_AC 做 O(1) 覆盖判定，避免逐条构建 spec 与重复扫描
        ac_obs_nodes = self._real_voltage_observation_nodes("ac")
        dc_obs_nodes = self._real_voltage_observation_nodes("dc")
        ac_has_zero_ties = bool(getattr(self._ac_sub_estimator, "_has_zero_impedance_ties", False)) if self._ac_sub_estimator is not None else False
        dc_has_zero_ties = bool(getattr(self._dc_sub_estimator, "_has_zero_impedance_ties", False)) if self._dc_sub_estimator is not None else False
        _raw_dcac_dc = getattr(self, "_dcac_dc_node", None)
        _raw_dcac_ac = getattr(self, "_dcac_ac_node", None)
        dcac_dc_nodes = (
            np.asarray(_raw_dcac_dc, dtype=np.int64)
            if (_raw_dcac_dc is not None and len(_raw_dcac_dc) == n_conv)
            else np.asarray([int(getattr(conv, "dc_node", -1)) for conv in self.dcac_converters], dtype=np.int64)
        )
        dcac_ac_nodes = (
            np.asarray(_raw_dcac_ac, dtype=np.int64)
            if (_raw_dcac_ac is not None and len(_raw_dcac_ac) == n_conv)
            else np.asarray([int(getattr(conv, "ac_node", -1)) for conv in self.dcac_converters], dtype=np.int64)
        )
        voltage_covered = self._voltage_pseudo_is_covered_by_code

        # 复用 AC/DC 子估计器的 IQR 清洗 + 拓扑 BFS 实测电压波前传播先验，消除非标称电压工况下的 1.0 pu 系统偏置
        ac_v_prior_arr = None
        if self._ac_sub_estimator is not None:
            ac_v_prior_arr = getattr(self._ac_sub_estimator, "_ac_voltage_prior_cache", None)
            if ac_v_prior_arr is None and hasattr(self._ac_sub_estimator, "_build_ac_voltage_prior_by_pos"):
                try:
                    ac_v_prior_arr = self._ac_sub_estimator._build_ac_voltage_prior_by_pos(
                        default_values=getattr(self._ac_sub_estimator, "file_voltage", None)
                    )
                except Exception:
                    ac_v_prior_arr = None
        dc_v_prior_arr = None
        if self._dc_sub_estimator is not None:
            dc_v_prior_arr = getattr(self._dc_sub_estimator, "_dc_voltage_prior_cache", None)
            if dc_v_prior_arr is None and hasattr(self._dc_sub_estimator, "_build_dc_voltage_prior_by_pos"):
                try:
                    dc_v_prior_arr = self._dc_sub_estimator._build_dc_voltage_prior_by_pos(
                        default_values=getattr(self._dc_sub_estimator, "_node_voltage_by_pos", None)
                    )
                except Exception:
                    dc_v_prior_arr = None

        converters = self.dcac_converters
        dp_list: List[int] = []
        mt_list: List[int] = []
        val_list: List[float] = []
        for pos in missing_pos.tolist():
            conv = converters[pos]
            p_dc = float(getattr(conv, "dc_p", 0.0) or 0.0)
            p_ac = float(getattr(conv, "ac_p", 0.0) or 0.0)
            q_ac = float(getattr(conv, "ac_q", 0.0) or 0.0)
            dp_list.extend((pos, pos, pos))
            mt_list.extend((MEAS_TYPE_P_DC, MEAS_TYPE_P_AC, MEAS_TYPE_Q_AC))
            val_list.extend((p_dc, p_ac, q_ac))
            if not dc_has_zero_ties and pos < dcac_dc_nodes.size:
                v_dc_cov = int(dcac_dc_nodes[pos]) in dc_obs_nodes
            else:
                v_dc_cov = voltage_covered(DEVICE_TYPE_DCACConverter, pos, MEAS_TYPE_V_DC)
            if not v_dc_cov:
                dc_node_obj = getattr(conv, "dc_node_obj", None)
                v_dc = float(getattr(dc_node_obj, "voltage", 1.0) or 1.0)
                if dc_v_prior_arr is not None and pos < dcac_dc_nodes.size:
                    dn_pos = self._dc_node_pos_for_idx(int(dcac_dc_nodes[pos]))
                    if 0 <= dn_pos < int(dc_v_prior_arr.size) and np.isfinite(dc_v_prior_arr[dn_pos]) and float(dc_v_prior_arr[dn_pos]) > 0.0:
                        v_dc = float(dc_v_prior_arr[dn_pos])
                dp_list.append(pos)
                mt_list.append(MEAS_TYPE_V_DC)
                val_list.append(v_dc)
            if not ac_has_zero_ties and pos < dcac_ac_nodes.size:
                v_ac_cov = int(dcac_ac_nodes[pos]) in ac_obs_nodes
            else:
                v_ac_cov = voltage_covered(DEVICE_TYPE_DCACConverter, pos, MEAS_TYPE_V_AC)
            if not v_ac_cov:
                ac_node_obj = getattr(conv, "ac_node_obj", None)
                v_ac = float(getattr(ac_node_obj, "voltage", 1.0) or 1.0)
                if ac_v_prior_arr is not None and pos < dcac_ac_nodes.size:
                    an_pos = self._ac_node_pos_for_idx(int(dcac_ac_nodes[pos]))
                    if 0 <= an_pos < int(ac_v_prior_arr.size) and np.isfinite(ac_v_prior_arr[an_pos]) and float(ac_v_prior_arr[an_pos]) > 0.0:
                        v_ac = float(ac_v_prior_arr[an_pos])
                dp_list.append(pos)
                mt_list.append(MEAS_TYPE_V_AC)
                val_list.append(v_ac)

        count = len(dp_list)
        if count == 0:
            self.converter_pseudo_measurement_count = 0
            return 0
        next_idx = self._max_measurement_idx_fast(self.measurements) + 1
        mt_arr = np.asarray(mt_list, dtype=np.int16)
        dp_arr = np.asarray(dp_list, dtype=np.int64)
        dt_arr = np.full(count, DEVICE_TYPE_DCACConverter, dtype=np.int16)
        values_arr, weights_arr = normalize_pseudo_measurement_arrays(
            mt_arr,
            np.asarray(val_list, dtype=np.float64),
            np.full(count, self.pseudo_measurement_weight_pq, dtype=np.float64),
            weight_v=self.pseudo_measurement_weight_v,
            weight_pq=self.pseudo_measurement_weight_pq,
            preserve_explicit_pq_weight=False,
            preserve_valid_v_prior=True,
        )
        master_table = getattr(self.measurements, "table", None)
        if master_table is None or int(master_table.idx.size) != len(self.measurements):
            master_table = _measurement_table_from_measurements(self.measurements)
        need_strings = int(np.asarray(master_table.name, dtype=object).size) == int(master_table.idx.size) and int(master_table.idx.size) > 0
        if need_strings:
            mt_label_map = {
                MEAS_TYPE_P_DC: "P_DC",
                MEAS_TYPE_P_AC: "P_AC",
                MEAS_TYPE_Q_AC: "Q_AC",
                MEAS_TYPE_V_DC: "V_DC",
                MEAS_TYPE_V_AC: "V_AC",
            }
            conv_names = [converters[p].name for p in dp_list]
            mt_labels = [mt_label_map[m] for m in mt_list]
            name_arr = np.asarray([f"pseudo_{ml.lower()}_{cn}" for ml, cn in zip(mt_labels, conv_names)], dtype=object)
            dt_str_arr = np.full(count, "DCACConverter", dtype=object)
            dn_str_arr = np.asarray(conv_names, dtype=object)
            mt_str_arr = np.asarray(mt_labels, dtype=object)
        else:
            empty_obj = np.asarray([], dtype=object)
            name_arr = dt_str_arr = dn_str_arr = mt_str_arr = empty_obj
        tail_table = MeasurementTable(
            idx=np.arange(next_idx, next_idx + count, dtype=np.int64),
            name=name_arr,
            device_type=dt_str_arr,
            device_name=dn_str_arr,
            meas_type=mt_str_arr,
            weight=weights_arr,
            valid=np.ones(count, dtype=bool),
            value=values_arr,
            device_type_code=dt_arr,
            angle_mask=np.zeros(count, dtype=bool),
            status_code=np.full(count, MEAS_STATUS_PSEUDO, dtype=np.int16),
            rows_by_device_type_code={int(DEVICE_TYPE_DCACConverter): np.arange(count, dtype=np.int64)},
            device_name_id=np.full(count, -1, dtype=np.int64),
            meas_type_code=mt_arr,
            device_pos=dp_arr,
        )
        new_table = concat_measurement_tables(master_table, tail_table)
        self.measurement_table = new_table
        self.measurements = TableBackedMeasurementList(
            new_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self._invalidate_measurement_activity_summary(preserve_real_voltage_cache=True)
        self.converter_pseudo_measurement_count = int(count)
        return int(count)

    def _hybrid_converter_device_key_array(self) -> np.ndarray:
        cached = getattr(self, "_hybrid_converter_device_key_array_cache", None)
        expected_size = len(self.dcac_converters)
        if cached is not None and int(np.asarray(cached).size) == expected_size:
            return cached
        parts = []
        if self.dcac_converters:
            parts.append(
                self._packed_device_key_array(
                    np.full(len(self.dcac_converters), DEVICE_TYPE_DCACConverter, dtype=np.int64),
                    np.arange(len(self.dcac_converters), dtype=np.int64),
                )
            )
        keys = np.concatenate(parts).astype(np.int64, copy=False) if parts else np.empty(0, dtype=np.int64)
        self._hybrid_converter_device_key_array_cache = keys
        return keys

    def _active_hybrid_converter_measurement_devices(self) -> set:
        table = getattr(self.measurements, "table", None)
        if table is not None and len(table.idx) == len(self.measurements):
            source_count = int(getattr(self, "_sub_measurement_source_count", len(self.measurements)))
            return self._active_hybrid_converter_measurement_devices_from_table(table, row_limit=source_count)
        sources_by_side = self._sub_measurement_sources_by_side
        if sources_by_side is None:
            return self._active_hybrid_converter_measurement_devices_from(self.measurements)
        return self._active_hybrid_converter_measurement_devices_from(sources_by_side.get("hybrid", ()))

    def _active_hybrid_converter_measurement_devices_from_table(self, table, row_limit: Optional[int] = None) -> set:
        row_count = int(table.idx.size)
        limit = row_count if row_limit is None else max(0, min(int(row_limit), row_count))
        if limit <= 0:
            return set()
        active = (
            np.asarray(table.valid[:limit], dtype=bool)
            & (np.asarray(table.weight[:limit], dtype=np.float64) > 0.0)
        )
        if not np.any(active):
            return set()
        code = np.asarray(table.device_type_code[:limit], dtype=np.int64)
        device_pos = self._hybrid_measurement_device_pos_array(table)[:limit]
        converter_rows = active & (code == DEVICE_TYPE_DCACConverter)
        if not np.any(converter_rows):
            return set()
        converter_mask = converter_rows & (device_pos >= 0)
        if np.any(converter_mask):
            return set(self._packed_device_key_array(code[converter_mask], device_pos[converter_mask]).tolist())
        self._warn_missing_device_pos("active_hybrid_converter_measurement_devices", DEVICE_TYPE_DCACConverter)
        return set()

    def _active_hybrid_converter_measurement_devices_from(self, measurements: Sequence[Measurement]) -> set:
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            return self._active_hybrid_converter_measurement_devices_from_table(table)
        self._warn_missing_device_pos("active_hybrid_converter_measurement_devices_sequence", DEVICE_TYPE_DCACConverter)
        return set()

    # Module-style constants reused across the 60K+ per-converter state-meta
    # rebuilds during prepare; previously the dicts were re-created on every
    # call which dominated state-layout construction for large grids.
    _AC_STATE_META_PREFIX_BY_KIND = {
        "angle": "AC_THETA",
        "voltage": "AC_V",
        "generator_p": "AC_GEN_P",
        "generator_q": "AC_GEN_Q",
        "load_p": "AC_LOAD_P",
        "load_q": "AC_LOAD_Q",
        "shunt_q": "AC_Q_SHUNT",
    }
    _DC_STATE_META_PREFIX_BY_KIND = {
        "voltage": "DC_V",
        "zero_current": "DC_I",
        "break_current": "DC_I",
        "dcdc_p_from": "DCDC_P_FROM",
        "dcdc_p_to": "DCDC_P_TO",
        "v_generator_p": "DC_VGEN_P",
    }

    @classmethod
    def _ac_sub_state_meta_to_hybrid(cls, meta: StateMeta) -> StateMeta:
        kind = meta.kind
        prefix = cls._AC_STATE_META_PREFIX_BY_KIND.get(kind)
        if prefix is None:
            if kind == "zero_current" or kind == "break_current":
                prefix = "AC_I_RE" if meta.component == "re" else "AC_I_IM"
            else:
                prefix = f"AC_{kind.upper()}"
        device_name = meta.device_name
        # Construct StateMeta inline (rather than going through
        # `with_legacy_label`) to skip one Python-level function call per state.
        return StateMeta(
            "ac",
            kind,
            meta.device_type,
            device_name,
            terminal=meta.terminal,
            component=meta.component,
            legacy_label=f"{prefix}:{device_name}",
            device_pos=meta.device_pos,
            device_type_code=meta.device_type_code,
            meas_type_code=meta.meas_type_code,
        )

    @classmethod
    def _dc_sub_state_meta_to_hybrid(cls, meta: StateMeta) -> StateMeta:
        kind = meta.kind
        prefix = cls._DC_STATE_META_PREFIX_BY_KIND.get(kind)
        if prefix is None:
            prefix = f"DC_{kind.upper()}"
        device_name = meta.device_name
        return StateMeta(
            "dc",
            kind,
            meta.device_type,
            device_name,
            terminal=meta.terminal,
            component=meta.component,
            legacy_label=f"{prefix}:{device_name}",
            device_pos=meta.device_pos,
            device_type_code=meta.device_type_code,
            meas_type_code=meta.meas_type_code,
        )

    def _build_state_layout(self) -> None:
        ac_n = int(getattr(self._ac_sub_estimator, "n_state", 0) or 0)
        dc_n = int(getattr(self._dc_sub_estimator, "n_state", 0) or 0)
        dcac_count = len(self.dcac_converters)
        hybrid_n = 3 * dcac_count
        self.ac_n_state = ac_n
        self.dc_n_state = dc_n
        self.hybrid_n_state = hybrid_n
        self.dc_state_start = ac_n
        self.hybrid_state_start = ac_n + dc_n
        self.dcac_state_start = ac_n + dc_n
        self.n_state = ac_n + dc_n + hybrid_n
        # Keep the public metadata sequence lazy for every non-empty Hybrid
        # layout.  Materializing one StateMeta plus several string/NumPy
        # conversions per AC/DC state made medium cases pay the same O(n)
        # object cost as large cases; the array-backed view preserves indexed
        # access and only materializes metadata that a caller actually reads.
        lazy_state_layout = self.n_state > 0
        self._lazy_state_layout = bool(lazy_state_layout)
        if lazy_state_layout:
            labels = _HybridStateLabelView(
                ac_n,
                dc_n,
                (conv.name for conv in self.dcac_converters),
            )
            self.state_labels = labels
            self.state_meta = _HybridStateMetaView(labels, self._ac_sub_estimator, self._dc_sub_estimator)
            # 全尺度一致绑定惰性数组引用（O(1) 零拷贝，仅在按索引访问时按需格式化真实设备标签）
            labels._ac_arrays = self.state_meta._ac_arrays
            labels._dc_arrays = self.state_meta._dc_arrays
            self.state_sides = _HybridStateSideView(ac_n, dc_n, hybrid_n)
            self.ac_state_labels = labels[:ac_n]
            self.dc_state_labels = labels[ac_n : ac_n + dc_n]
            self.ac_state_layout = {"state_labels": self.ac_state_labels, "n_state": ac_n}
            self.dc_state_layout = {"state_labels": self.dc_state_labels, "n_state": dc_n}
            self.dcac_p_dc_state_col = self.dcac_state_start + 3 * np.arange(dcac_count, dtype=np.int32)
            self.dcac_p_ac_state_col = self.dcac_p_dc_state_col + 1
            self.dcac_q_ac_state_col = self.dcac_p_dc_state_col + 2
            self._finish_state_layout_arrays()
            return
        self.state_meta = []
        self.state_labels = []
        self.state_sides = []
        self.ac_state_labels = []
        self.dc_state_labels = []
        self.ac_state_layout = {"state_labels": self.ac_state_labels, "n_state": 0}
        self.dc_state_layout = {"state_labels": self.dc_state_labels, "n_state": 0}
        self.dcac_p_dc_state_col = np.empty(0, dtype=np.int32)
        self.dcac_p_ac_state_col = np.empty(0, dtype=np.int32)
        self.dcac_q_ac_state_col = np.empty(0, dtype=np.int32)
        self._finish_state_layout_arrays()

    def _finish_state_layout_arrays(self) -> None:
        self.ac_reference_nodes = getattr(self._ac_sub_estimator, "references", []) if self._ac_sub_estimator is not None else []
        self.dc_reference_nodes = getattr(self._dc_sub_estimator, "references", []) if self._dc_sub_estimator is not None else []
        self.ac_node_voltage_measurements = (
            getattr(self._ac_sub_estimator, "_node_voltage_measurement_cache", {})
            if self._ac_sub_estimator is not None
            else {}
        )
        self.dc_node_voltage_measurements = (
            getattr(self._dc_sub_estimator, "node_voltage_measurements", {})
            if self._dc_sub_estimator is not None
            else {}
        )
        self.ac_theta_state_col = (
            np.asarray(getattr(self._ac_sub_estimator, "angle_col", []), dtype=np.int32)
            if self._ac_sub_estimator is not None
            else np.array([], dtype=np.int32)
        )
        self.ac_voltage_state_col = (
            np.asarray(getattr(self._ac_sub_estimator, "voltage_col", []), dtype=np.int32)
            if self._ac_sub_estimator is not None
            else np.array([], dtype=np.int32)
        )
        if self._dc_sub_estimator is not None:
            dc_voltage_col = np.asarray(getattr(self._dc_sub_estimator, "voltage_col", []), dtype=np.int32)
            self.dc_voltage_state_col = np.where(dc_voltage_col >= 0, dc_voltage_col + self.dc_state_start, -1).astype(
                np.int32,
                copy=False,
            )
        else:
            self.dc_voltage_state_col = np.array([], dtype=np.int32)
        voltage_col_parts = []
        if self.ac_voltage_state_col.size:
            voltage_col_parts.append(self.ac_voltage_state_col[self.ac_voltage_state_col >= 0].astype(np.int32, copy=False))
        if self.dc_voltage_state_col.size:
            voltage_col_parts.append(self.dc_voltage_state_col[self.dc_voltage_state_col >= 0].astype(np.int32, copy=False))
        self.voltage_cols = (
            np.unique(np.concatenate(voltage_col_parts)).astype(np.int32, copy=False)
            if voltage_col_parts
            else np.array([], dtype=np.int32)
        )
        self._build_hybrid_converter_array_cache()
        self._partition_state_variables()
        self._link_converter_endpoint_nodes()

    def _build_hybrid_converter_array_cache(self) -> None:
        self._ensure_hybrid_converter_node_cache()
        self._dcac_dc_v_col_by_pos = self._dc_voltage_cols_for_nodes(self._dcac_dc_node)
        self._dcac_ac_v_col_by_pos = self._ac_voltage_cols_for_nodes(self._dcac_ac_node)
        self._dcac_dc_v_default_by_pos = self._dc_voltage_defaults_for_nodes(self._dcac_dc_node)
        self._dcac_ac_v_default_by_pos = self._ac_voltage_defaults_for_nodes(self._dcac_ac_node)
        self._dcac_r1_by_pos = np.asarray(
            [float(getattr(conv, "r1", 0.0) or 0.0) for conv in self.dcac_converters],
            dtype=np.float64,
        )
        self._dcac_r2_by_pos = np.asarray(
            [float(getattr(conv, "r2", 0.0) or 0.0) for conv in self.dcac_converters],
            dtype=np.float64,
        )
        flat_parts = []
        nonflat_parts = []
        if self._dcac_count:
            dcac_flat = np.zeros(3 * self._dcac_count, dtype=np.float64)
            # Terminal powers are always positive into the converter. A
            # lossless seed therefore has P_DC == -P_AC.
            p_ac_set = np.asarray(
                [float(getattr(conv, "p_ac_set", 0.0) or 0.0) for conv in self.dcac_converters],
                dtype=np.float64,
            )
            p_dc_set = np.asarray(
                [float(getattr(conv, "p_dc_set", 0.0) or 0.0) for conv in self.dcac_converters],
                dtype=np.float64,
            )
            dc_p_control = np.asarray(
                [str(getattr(conv, "dc_control_type", "NONE")).upper() == "P" for conv in self.dcac_converters],
                dtype=bool,
            )
            dcac_flat[0::3] = np.where(dc_p_control, p_dc_set, -p_ac_set)
            dcac_flat[1::3] = np.where(dc_p_control, -p_dc_set, p_ac_set)
            dcac_flat[2::3] = np.asarray(
                [float(getattr(conv, "q_ac_set", 0.0) or 0.0) for conv in self.dcac_converters],
                dtype=np.float64,
            )
            dcac_nonflat = np.empty(3 * self._dcac_count, dtype=np.float64)
            dcac_nonflat[0::3] = np.asarray(
                [float(getattr(conv, "dc_p", 0.0) or 0.0) for conv in self.dcac_converters],
                dtype=np.float64,
            )
            dcac_nonflat[1::3] = np.asarray(
                [float(getattr(conv, "ac_p", 0.0) or 0.0) for conv in self.dcac_converters],
                dtype=np.float64,
            )
            dcac_nonflat[2::3] = np.asarray(
                [float(getattr(conv, "ac_q", 0.0) or 0.0) for conv in self.dcac_converters],
                dtype=np.float64,
            )
            flat_parts.append(dcac_flat)
            nonflat_parts.append(dcac_nonflat)
        self._hybrid_seed_flat_base = (
            np.concatenate(flat_parts).astype(np.float64, copy=False)
            if flat_parts
            else np.zeros(self.hybrid_n_state, dtype=np.float64)
        )
        self._hybrid_seed_nonflat_base = (
            np.concatenate(nonflat_parts).astype(np.float64, copy=False)
            if nonflat_parts
            else np.zeros(self.hybrid_n_state, dtype=np.float64)
        )

    def _refresh_active_measurement_state_layout(self) -> None:
        self._invalidate_measurement_activity_summary()
        active_view = build_active_measurement_view(
            self.measurements,
            table_builder=_measurement_table_from_measurements,
            materialize_measurements=False,
        )
        partitions = partition_measurements_by_code(
            active_view.measurements,
            self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE,
            table_builder=_measurement_table_from_measurements,
            rows_by_device_type_code=active_view.rows_by_device_type_code,
            as_view=True,
            sides=("ac", "dc", "hybrid"),
        )

        self.active_measurements = active_view.measurements
        self.active_measurement_rows = active_view.source_rows
        self._active_measurement_source_count = len(self.measurements)
        self._active_measurement_source_table = active_view.source_table
        self.ac_meas_rows = partitions.rows["ac"].astype(np.int32, copy=False)
        self.dc_meas_rows = partitions.rows["dc"].astype(np.int32, copy=False)
        self.hybrid_meas_rows = partitions.rows["hybrid"].astype(np.int32, copy=False)
        self.ac_meas = partitions.measurements["ac"]
        self.dc_meas = partitions.measurements["dc"]
        self.hybrid_meas = partitions.measurements["hybrid"]
        self._active_ac_hybrid_rows = self.ac_meas_rows.copy()
        self._active_dc_hybrid_rows = self.dc_meas_rows.copy()
        self._active_ac_sub_measurements = self.ac_meas
        self._active_dc_sub_measurements = self.dc_meas
        self._active_ac_sub_rows = np.arange(len(self.ac_meas), dtype=np.int32)
        self._active_dc_sub_rows = np.arange(len(self.dc_meas), dtype=np.int32)
        self._active_ac_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        self._active_dc_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        if self._active_ac_hybrid_rows.size:
            self._active_ac_delegated_row_mask[self._active_ac_hybrid_rows] = True
        if self._active_dc_hybrid_rows.size:
            self._active_dc_delegated_row_mask[self._active_dc_hybrid_rows] = True
        self._active_measurement_blocks = {
            "ac": self._MeasurementSideBlock(
                self.ac_meas_rows,
                self.ac_meas,
                self._sub_measurement_plan_tables(self._ac_sub_estimator, self.ac_meas),
            ),
            "dc": self._MeasurementSideBlock(
                self.dc_meas_rows,
                self.dc_meas,
                self._sub_measurement_plan_tables(self._dc_sub_estimator, self.dc_meas),
            ),
            "hybrid": self._MeasurementSideBlock(self.hybrid_meas_rows, self.hybrid_meas),
        }
        self._active_hybrid_measurement_plan = self._build_hybrid_measurement_plan(
            self._active_measurement_blocks["hybrid"],
            side_blocks=self._active_measurement_blocks,
        )
        self.active_z = active_view.z
        self.active_weight = active_view.weight
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._active_normal_pattern = None
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._sub_jacobian_stamp_cache = {}
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._weak_direction_candidate_jacobian_cache = None
        self._last_estimate_cholmod_factor = None
        self._last_estimate_linear_factor = None
        self._last_factor_snapshot = None
        self._last_bad_data_cache = None
        self._last_leverage_cache = None
        self._last_estimate_aat_runtime = None
        self._last_adaptive_bad_threshold = None
        self._last_unmasked_pseudo_rows = set()
        self._invalidate_real_voltage_seed_cache()
        self._rebuild_initial_state_cache()

    def _invalidate_estimate_factor_caches(self) -> None:
        """清空基类全部估计因子/诊断缓存及混联/多能专属 4 项缓存槽位。"""
        super()._invalidate_estimate_factor_caches()
        self._last_adaptive_bad_groups = None
        self._last_decoupled_thermal_bad_rows = None
        self._last_me_bdr_secant_cache = None
        self._last_me_critical_mask = None

    @staticmethod
    def _preserve_incremental_appended_string_fields(
        table: MeasurementTable,
        base_count: int,
        appended_table: MeasurementTable,
    ) -> None:
        total_count = int(table.idx.size)
        base_count = int(base_count)
        appended_count = int(appended_table.idx.size)
        if base_count < 0 or base_count + appended_count != total_count:
            return
        for field_name in ("name", "device_type", "device_name", "meas_type"):
            values = np.asarray(getattr(table, field_name), dtype=object)
            if values.size == total_count:
                continue
            appended_values = np.asarray(getattr(appended_table, field_name), dtype=object)
            if appended_values.size != appended_count:
                continue
            merged = np.empty(total_count, dtype=object)
            merged[:base_count] = ""
            merged[base_count:] = appended_values
            setattr(table, field_name, merged)

    def _incremental_update_active_measurement_state_layout(
        self,
        appended_measurements: Sequence[Measurement],
    ) -> bool:
        if not appended_measurements:
            return True
        if not hasattr(self, "active_measurements"):
            return False
        if any(
            (not meas.valid) or (not np.isfinite(float(meas.weight))) or float(meas.weight) <= 0.0
            for meas in appended_measurements
        ):
            return False
        master_table = getattr(self.measurements, "table", None)
        active_table = getattr(self.active_measurements, "table", None)
        if master_table is None or active_table is None:
            return False
        appended_count = len(appended_measurements)
        source_row_start = len(self.measurements) - appended_count
        if source_row_start < 0:
            return False
        if len(active_table.idx) != len(self.active_measurements):
            return False
        master_size = int(master_table.idx.size)
        if master_size == len(self.measurements):
            appended_rows = np.arange(source_row_start, master_size, dtype=np.int64)
            appended_table = measurement_table_take(master_table, appended_rows)
            base_table = measurement_table_take(master_table, np.arange(source_row_start, dtype=np.int64))
        elif master_size == source_row_start:
            appended_table = _measurement_table_from_measurements(appended_measurements)
            base_table = master_table
        else:
            return False

        appended_list = MeasurementList(
            list(appended_measurements),
            appended_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self.measurements.table = (
            master_table
            if master_size == len(self.measurements)
            else concat_measurement_tables(base_table, appended_list.table)
        )

        active_start = len(self.active_measurements)
        active_view = append_active_measurement_view(
            build_active_measurement_view(
                self.active_measurements,
                table_builder=_measurement_table_from_measurements,
                materialize_measurements=False,
            ),
            appended_list,
            source_row_start=source_row_start,
            base_source_rows=self.active_measurement_rows,
            table_builder=_measurement_table_from_measurements,
            materialize_measurements=False,
        )
        self._preserve_incremental_appended_string_fields(active_view.table, active_start, appended_list.table)
        self.active_measurements = active_view.measurements
        self.active_measurement_rows = active_view.source_rows
        self._active_measurement_source_count = len(self.measurements)
        self._active_measurement_source_table = self.measurements.table
        partitions = extend_measurement_partitions(
            self._active_measurement_blocks_as_partitions(),
            appended_list,
            self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE,
            row_offset=active_start,
            table_builder=_measurement_table_from_measurements,
            sides=("ac", "dc", "hybrid"),
        )
        self.ac_meas_rows = np.asarray(partitions.rows["ac"], dtype=np.int32)
        self.dc_meas_rows = np.asarray(partitions.rows["dc"], dtype=np.int32)
        self.hybrid_meas_rows = np.asarray(partitions.rows["hybrid"], dtype=np.int32)
        self.ac_meas = partitions.measurements["ac"]
        self.dc_meas = partitions.measurements["dc"]
        self.hybrid_meas = partitions.measurements["hybrid"]
        self._active_ac_hybrid_rows = self.ac_meas_rows.copy()
        self._active_dc_hybrid_rows = self.dc_meas_rows.copy()
        self._active_ac_sub_measurements = self.ac_meas
        self._active_dc_sub_measurements = self.dc_meas
        self._active_ac_sub_rows = np.arange(len(self.ac_meas), dtype=np.int32)
        self._active_dc_sub_rows = np.arange(len(self.dc_meas), dtype=np.int32)
        self._active_ac_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        self._active_dc_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        if self._active_ac_hybrid_rows.size:
            self._active_ac_delegated_row_mask[self._active_ac_hybrid_rows] = True
        if self._active_dc_hybrid_rows.size:
            self._active_dc_delegated_row_mask[self._active_dc_hybrid_rows] = True
        self._active_measurement_blocks = {
            "ac": self._MeasurementSideBlock(
                self.ac_meas_rows,
                self.ac_meas,
                self._sub_measurement_plan_tables(self._ac_sub_estimator, self.ac_meas),
            ),
            "dc": self._MeasurementSideBlock(
                self.dc_meas_rows,
                self.dc_meas,
                self._sub_measurement_plan_tables(self._dc_sub_estimator, self.dc_meas),
            ),
            "hybrid": self._MeasurementSideBlock(self.hybrid_meas_rows, self.hybrid_meas),
        }
        self._active_hybrid_measurement_plan = self._build_hybrid_measurement_plan(
            self._active_measurement_blocks["hybrid"],
            side_blocks=self._active_measurement_blocks,
        )
        self.active_z = np.asarray(self.active_measurements.table.value, dtype=np.float64)
        self.active_weight = np.asarray(self.active_measurements.table.weight, dtype=np.float64)
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._active_normal_pattern = None
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._sub_jacobian_stamp_cache = {}
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._weak_direction_candidate_jacobian_cache = None
        self._last_estimate_cholmod_factor = None
        self._last_estimate_linear_factor = None
        self._last_factor_snapshot = None
        self._last_bad_data_cache = None
        self._last_leverage_cache = None
        self._last_estimate_aat_runtime = None
        self._last_adaptive_bad_threshold = None
        self._last_unmasked_pseudo_rows = set()
        if self._has_real_voltage_seed_measurement(appended_measurements):
            self._invalidate_real_voltage_seed_cache()
            self._invalidate_initial_state_cache()
        self._invalidate_measurement_activity_summary()
        return True

    def _active_measurement_blocks_as_partitions(self):
        return MeasurementPartitions(
            measurements={"ac": self.ac_meas, "dc": self.dc_meas, "hybrid": self.hybrid_meas},
            rows={
                "ac": np.asarray(self.ac_meas_rows, dtype=np.int64),
                "dc": np.asarray(self.dc_meas_rows, dtype=np.int64),
                "hybrid": np.asarray(self.hybrid_meas_rows, dtype=np.int64),
            },
        )

    @classmethod
    def _empty_hybrid_code_bucket(cls) -> "HybridStateEstimator._HybridCodeBucket":
        return cls._HybridCodeBucket(
            rows=np.array([], dtype=np.int32),
            hx_p=np.array([], dtype=np.int32),
            hx_q=np.array([], dtype=np.int32),
            jcol_p=np.array([], dtype=np.int32),
            jcol_q=np.array([], dtype=np.int32),
            v_default=np.array([], dtype=np.float64),
            v_use_x=np.array([], dtype=bool),
            v_x_index=np.array([], dtype=np.int32),
            v_jcol=np.array([], dtype=np.int32),
            v_any_x=False,
        )

    def _empty_hybrid_loss_bucket(self) -> "HybridStateEstimator._HybridLossBucket":
        empty_i32 = np.array([], dtype=np.int32)
        empty_f64 = np.array([], dtype=np.float64)
        empty_b = np.array([], dtype=bool)
        return self._HybridLossBucket(
            rows=empty_i32,
            hx_p_dc=empty_i32,
            hx_p_ac=empty_i32,
            hx_q_ac=empty_i32,
            jcol_p_dc=empty_i32,
            jcol_p_ac=empty_i32,
            jcol_q_ac=empty_i32,
            r1=empty_f64,
            r2=empty_f64,
            dc_v_default=empty_f64,
            dc_v_use_x=empty_b,
            dc_v_x_index=empty_i32,
            dc_v_jcol=empty_i32,
            dc_v_any_x=False,
            ac_v_default=empty_f64,
            ac_v_use_x=empty_b,
            ac_v_x_index=empty_i32,
            ac_v_jcol=empty_i32,
            ac_v_any_x=False,
        )

    def _empty_hybrid_measurement_plan(self) -> "HybridStateEstimator._HybridMeasurementPlan":
        empty_i32 = np.array([], dtype=np.int32)
        empty_i8 = np.array([], dtype=np.int8)
        empty_f64 = np.array([], dtype=np.float64)
        buckets = [self._empty_hybrid_code_bucket() for _ in range(7)]
        return self._HybridMeasurementPlan(
            dcac_rows=empty_i32,
            dcac_codes=empty_i8,
            dcac_pos=empty_i32,
            dcac_dc_v_col=empty_i32,
            dcac_ac_v_col=empty_i32,
            dcac_dc_v_default=empty_f64,
            dcac_ac_v_default=empty_f64,
            dcac_p_dc=buckets[0],
            dcac_p_ac=buckets[1],
            dcac_q_ac=buckets[2],
            dcac_v_dc=buckets[3],
            dcac_i_dc=buckets[4],
            dcac_v_ac=buckets[5],
            dcac_i_ac=buckets[6],
            dcac_loss=self._empty_hybrid_loss_bucket(),
        )

    def _build_coupled_balance_buckets(
        self,
        side_blocks: Optional[Dict[str, "HybridStateEstimator._MeasurementSideBlock"]],
    ) -> Tuple[
        "HybridStateEstimator._HybridCodeBucket",
        "HybridStateEstimator._HybridCodeBucket",
        "HybridStateEstimator._HybridCodeBucket",
    ]:
        """构造换流器耦合零注入 AC/DC 母线 KCL 叠加桶（AC: +P_ac/+Q_ac，DC: +P_dc/V_dc）。"""
        empty_b = self._empty_hybrid_code_bucket()
        if side_blocks is None or not getattr(self, "_dcac_count", 0):
            return empty_b, empty_b, empty_b
        n_conv = int(self._dcac_count)
        dcac_ac_node = np.asarray(getattr(self, "_dcac_ac_node", np.empty(0, dtype=np.int64)), dtype=np.int64)
        dcac_dc_node = np.asarray(getattr(self, "_dcac_dc_node", np.empty(0, dtype=np.int64)), dtype=np.int64)
        if dcac_ac_node.size != n_conv or dcac_dc_node.size != n_conv:
            return empty_b, empty_b, empty_b

        ac_p_bucket = empty_b
        ac_q_bucket = empty_b
        ac_block = side_blocks.get("ac")
        ac_sub = self._ac_sub_estimator
        if ac_block is not None and ac_sub is not None and len(ac_block.measurements) > 0:
            ac_tbl = getattr(ac_block.measurements, "table", None)
            if ac_tbl is not None and int(ac_tbl.idx.size) == int(ac_block.rows.size):
                dt_ac = np.asarray(ac_tbl.device_type_code, dtype=np.int16)
                bal_loc = np.flatnonzero(dt_ac == int(DEVICE_TYPE_ACPowerBalance))
                if bal_loc.size > 0:
                    ids_ac = np.asarray(getattr(ac_sub, "_ac_node_id_lookup_ids", ()), dtype=np.int64)
                    pos_ac = np.asarray(getattr(ac_sub, "_ac_node_id_lookup_pos", ()), dtype=np.int64)
                    plan_pos_ac = np.asarray(getattr(ac_sub, "_ac_node_plan_pos", ()), dtype=np.int64)
                    if ids_ac.size > 0 and pos_ac.size == ids_ac.size:
                        loc_c = np.searchsorted(ids_ac, dcac_ac_node)
                        ok_c = (loc_c >= 0) & (loc_c < ids_ac.size)
                        if np.any(ok_c):
                            ok_c[ok_c] = ids_ac[loc_c[ok_c]] == dcac_ac_node[ok_c]
                        conv_by_ac_solver: Dict[int, List[int]] = {}
                        for ci in np.flatnonzero(ok_c).tolist():
                            sp = int(pos_ac[loc_c[ci]])
                            if sp >= 0:
                                conv_by_ac_solver.setdefault(sp, []).append(int(ci))
                        if conv_by_ac_solver:
                            dp_ac = np.asarray(ac_tbl.device_pos, dtype=np.int64)[bal_loc]
                            mt_ac = np.asarray(ac_tbl.meas_type_code, dtype=np.int16)[bal_loc]
                            g_rows_ac = np.asarray(ac_block.rows, dtype=np.int32)[bal_loc]
                            p_rows: List[int] = []
                            p_cpos: List[int] = []
                            q_rows: List[int] = []
                            q_cpos: List[int] = []
                            for k_b in range(int(bal_loc.size)):
                                dp_i = int(dp_ac[k_b])
                                if dp_i < 0:
                                    continue
                                sp_i = int(plan_pos_ac[dp_i]) if (plan_pos_ac.size > dp_i) else dp_i
                                c_list = conv_by_ac_solver.get(sp_i)
                                if not c_list:
                                    continue
                                gr_i = int(g_rows_ac[k_b])
                                mt_i = int(mt_ac[k_b])
                                if mt_i == int(MEAS_TYPE_P_BALANCE):
                                    for ci in c_list:
                                        p_rows.append(gr_i)
                                        p_cpos.append(ci)
                                elif mt_i == int(MEAS_TYPE_Q_BALANCE):
                                    for ci in c_list:
                                        q_rows.append(gr_i)
                                        q_cpos.append(ci)
                            empty_i32 = np.array([], dtype=np.int32)
                            empty_f64 = np.array([], dtype=np.float64)
                            empty_b_arr = np.array([], dtype=bool)
                            if p_rows:
                                cp_arr = np.asarray(p_cpos, dtype=np.int32)
                                ac_p_bucket = self._HybridCodeBucket(
                                    rows=np.asarray(p_rows, dtype=np.int32),
                                    hx_p=(3 * cp_arr + 1).astype(np.int32, copy=False),
                                    hx_q=empty_i32,
                                    jcol_p=self.dcac_p_ac_state_col[cp_arr].astype(np.int32, copy=False),
                                    jcol_q=empty_i32,
                                    v_default=empty_f64,
                                    v_use_x=empty_b_arr,
                                    v_x_index=empty_i32,
                                    v_jcol=empty_i32,
                                    v_any_x=False,
                                )
                            if q_rows:
                                cq_arr = np.asarray(q_cpos, dtype=np.int32)
                                ac_q_bucket = self._HybridCodeBucket(
                                    rows=np.asarray(q_rows, dtype=np.int32),
                                    hx_p=(3 * cq_arr + 2).astype(np.int32, copy=False),
                                    hx_q=empty_i32,
                                    jcol_p=self.dcac_q_ac_state_col[cq_arr].astype(np.int32, copy=False),
                                    jcol_q=empty_i32,
                                    v_default=empty_f64,
                                    v_use_x=empty_b_arr,
                                    v_x_index=empty_i32,
                                    v_jcol=empty_i32,
                                    v_any_x=False,
                                )

        dc_i_bucket = empty_b
        dc_block = side_blocks.get("dc")
        dc_sub = self._dc_sub_estimator
        if dc_block is not None and dc_sub is not None and len(dc_block.measurements) > 0:
            dc_tbl = getattr(dc_block.measurements, "table", None)
            if dc_tbl is not None and int(dc_tbl.idx.size) == int(dc_block.rows.size):
                dt_dc = np.asarray(dc_tbl.device_type_code, dtype=np.int16)
                bal_loc_d = np.flatnonzero(dt_dc == int(DEVICE_TYPE_DCPowerBalance))
                if bal_loc_d.size > 0:
                    dc_c_pos_arr = self._dc_node_pos_for_idx_array(dcac_dc_node)
                    conv_by_dc_pos: Dict[int, List[int]] = {}
                    for ci, sp_d in enumerate(dc_c_pos_arr.tolist()):
                        if int(sp_d) >= 0:
                            conv_by_dc_pos.setdefault(int(sp_d), []).append(int(ci))
                    if conv_by_dc_pos:
                        dp_dc = np.asarray(dc_tbl.device_pos, dtype=np.int64)[bal_loc_d]
                        g_rows_dc = np.asarray(dc_block.rows, dtype=np.int32)[bal_loc_d]
                        d_rows: List[int] = []
                        d_cpos: List[int] = []
                        for k_d in range(int(bal_loc_d.size)):
                            c_list_d = conv_by_dc_pos.get(int(dp_dc[k_d]))
                            if not c_list_d:
                                continue
                            gr_d = int(g_rows_dc[k_d])
                            for ci in c_list_d:
                                d_rows.append(gr_d)
                                d_cpos.append(ci)
                        if d_rows:
                            cd_arr = np.asarray(d_cpos, dtype=np.int32)
                            v_col_d = self._dcac_dc_v_col_by_pos[cd_arr].astype(np.int32, copy=False)
                            v_def_d = self._dcac_dc_v_default_by_pos[cd_arr].astype(np.float64, copy=False)
                            v_use_d = v_col_d >= 0
                            v_xi_d = (v_col_d[v_use_d] - int(self.dc_state_start)).astype(np.int32, copy=False)
                            v_jc_d = v_col_d.astype(np.int32, copy=False)
                            empty_i32 = np.array([], dtype=np.int32)
                            dc_i_bucket = self._HybridCodeBucket(
                                rows=np.asarray(d_rows, dtype=np.int32),
                                hx_p=(3 * cd_arr).astype(np.int32, copy=False),
                                hx_q=empty_i32,
                                jcol_p=self.dcac_p_dc_state_col[cd_arr].astype(np.int32, copy=False),
                                jcol_q=empty_i32,
                                v_default=v_def_d,
                                v_use_x=v_use_d,
                                v_x_index=v_xi_d,
                                v_jcol=v_jc_d,
                                v_any_x=bool(np.any(v_use_d)),
                            )
        return ac_p_bucket, ac_q_bucket, dc_i_bucket

    def _build_hybrid_measurement_plan(
        self,
        block: "HybridStateEstimator._MeasurementSideBlock",
        *,
        side_blocks: Optional[Dict[str, "HybridStateEstimator._MeasurementSideBlock"]] = None,
    ) -> "HybridStateEstimator._HybridMeasurementPlan":
        coupled_ac_p, coupled_ac_q, coupled_dc_i = self._build_coupled_balance_buckets(side_blocks)
        if len(block.measurements) == 0:
            empty_plan = self._empty_hybrid_measurement_plan()
            if coupled_ac_p.rows.size or coupled_ac_q.rows.size or coupled_dc_i.rows.size:
                return self._HybridMeasurementPlan(
                    dcac_rows=empty_plan.dcac_rows,
                    dcac_codes=empty_plan.dcac_codes,
                    dcac_pos=empty_plan.dcac_pos,
                    dcac_dc_v_col=empty_plan.dcac_dc_v_col,
                    dcac_ac_v_col=empty_plan.dcac_ac_v_col,
                    dcac_dc_v_default=empty_plan.dcac_dc_v_default,
                    dcac_ac_v_default=empty_plan.dcac_ac_v_default,
                    dcac_p_dc=empty_plan.dcac_p_dc,
                    dcac_p_ac=empty_plan.dcac_p_ac,
                    dcac_q_ac=empty_plan.dcac_q_ac,
                    dcac_v_dc=empty_plan.dcac_v_dc,
                    dcac_i_dc=empty_plan.dcac_i_dc,
                    dcac_v_ac=empty_plan.dcac_v_ac,
                    dcac_i_ac=empty_plan.dcac_i_ac,
                    dcac_loss=empty_plan.dcac_loss,
                    coupled_ac_p_bal=coupled_ac_p,
                    coupled_ac_q_bal=coupled_ac_q,
                    coupled_dc_i_bal=coupled_dc_i,
                )
            return empty_plan
        dcac_code = int(DEVICE_TYPE_DCACConverter)
        meas_kind_code_by_type_code = {
            dcac_code: self._measurement_kind_code_lookup(self._DCAC_MEASUREMENT_CODE),
        }
        plan_table = build_measurement_plan_table(
            block.measurements,
            device_pos_by_type_code={},
            meas_kind_by_type_code={
                dcac_code: self._DCAC_MEASUREMENT_CODE,
            },
            meas_kind_code_by_type_code=meas_kind_code_by_type_code,
            require_index_arrays=True,
            table_builder=_measurement_table_from_measurements,
        )

        dcac_mask = plan_table.handled & (plan_table.device_type_code == dcac_code)
        dcac_local_rows = plan_table.row[dcac_mask].astype(np.int64, copy=False)
        dcac_pos = plan_table.device_pos[dcac_mask].astype(np.int32, copy=False)
        dcac_rows = block.rows[dcac_local_rows].astype(np.int32, copy=False)
        dcac_codes = plan_table.meas_kind[dcac_mask].astype(np.int8, copy=False)
        dcac_dc_v_col = self._dcac_dc_v_col_by_pos[dcac_pos] if dcac_pos.size else np.array([], dtype=np.int32)
        dcac_ac_v_col = self._dcac_ac_v_col_by_pos[dcac_pos] if dcac_pos.size else np.array([], dtype=np.int32)
        dcac_dc_v_default = (
            self._dcac_dc_v_default_by_pos[dcac_pos] if dcac_pos.size else np.array([], dtype=np.float64)
        )
        dcac_ac_v_default = (
            self._dcac_ac_v_default_by_pos[dcac_pos] if dcac_pos.size else np.array([], dtype=np.float64)
        )

        # Per-code buckets pre-slice all per-iteration indexing arrays so that
        # evaluate/jacobian can run without recomputing `codes == k` masks or
        # filtering invalid voltage columns. v_col-related fields default to
        # empty for codes that don't read a voltage state.
        dc_state_start = int(self.dc_state_start)

        def _empty_bucket() -> "HybridStateEstimator._HybridCodeBucket":
            return self._HybridCodeBucket(
                rows=np.array([], dtype=np.int32),
                hx_p=np.array([], dtype=np.int32),
                hx_q=np.array([], dtype=np.int32),
                jcol_p=np.array([], dtype=np.int32),
                jcol_q=np.array([], dtype=np.int32),
                v_default=np.array([], dtype=np.float64),
                v_use_x=np.array([], dtype=bool),
                v_x_index=np.array([], dtype=np.int32),
                v_jcol=np.array([], dtype=np.int32),
                v_any_x=False,
            )

        def _voltage_fields(
            cols_subset: np.ndarray,
            defaults_subset: np.ndarray,
            offset: int,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
            """Pack voltage-gather info: (default, use_x, x_index, jcol, any_x)."""
            if cols_subset.size == 0:
                return (
                    np.array([], dtype=np.float64),
                    np.array([], dtype=bool),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int32),
                    False,
                )
            cols_int = cols_subset.astype(np.int32, copy=False)
            use_x = cols_int >= 0
            any_x = bool(use_x.any())
            x_index = (cols_int[use_x] - int(offset)).astype(np.int32, copy=False) if any_x else np.array([], dtype=np.int32)
            return (
                defaults_subset.astype(np.float64, copy=False),
                use_x,
                x_index,
                cols_int,
                any_x,
            )

        def _build_dcac_linear_power_bucket(code: int, hx_offset: int, state_col_arr: np.ndarray) -> "HybridStateEstimator._HybridCodeBucket":
            """For DCAC codes 1/2/3: identity observation of a hybrid power state."""
            if dcac_pos.size == 0:
                return _empty_bucket()
            mask = dcac_codes == code
            if not mask.any():
                return _empty_bucket()
            pos_k = dcac_pos[mask]
            rows_k = dcac_rows[mask]
            hx_p = (3 * pos_k.astype(np.int32, copy=False) + hx_offset).astype(np.int32, copy=False)
            jcol_p = state_col_arr[pos_k].astype(np.int32, copy=False)
            return self._HybridCodeBucket(
                rows=rows_k,
                hx_p=hx_p,
                hx_q=np.array([], dtype=np.int32),
                jcol_p=jcol_p,
                jcol_q=np.array([], dtype=np.int32),
                v_default=np.array([], dtype=np.float64),
                v_use_x=np.array([], dtype=bool),
                v_x_index=np.array([], dtype=np.int32),
                v_jcol=np.array([], dtype=np.int32),
                v_any_x=False,
            )

        def _build_voltage_only_bucket(
            codes_arr: np.ndarray,
            rows_arr: np.ndarray,
            v_col_full: np.ndarray,
            v_default_full: np.ndarray,
            code: int,
            offset: int,
        ) -> "HybridStateEstimator._HybridCodeBucket":
            """Build a direct DCAC terminal-voltage observation bucket."""
            if codes_arr.size == 0:
                return _empty_bucket()
            mask = codes_arr == code
            if not mask.any():
                return _empty_bucket()
            rows_k = rows_arr[mask]
            v_default, v_use_x, v_x_index, v_jcol, v_any_x = _voltage_fields(
                v_col_full[mask], v_default_full[mask], offset,
            )
            return self._HybridCodeBucket(
                rows=rows_k,
                hx_p=np.array([], dtype=np.int32),
                hx_q=np.array([], dtype=np.int32),
                jcol_p=np.array([], dtype=np.int32),
                jcol_q=np.array([], dtype=np.int32),
                v_default=v_default,
                v_use_x=v_use_x,
                v_x_index=v_x_index,
                v_jcol=v_jcol,
                v_any_x=v_any_x,
            )

        def _build_dcac_i_dc_bucket() -> "HybridStateEstimator._HybridCodeBucket":
            """DCAC code 5: i_dc = p_dc / v_dc."""
            if dcac_pos.size == 0:
                return _empty_bucket()
            mask = dcac_codes == 5
            if not mask.any():
                return _empty_bucket()
            pos_k = dcac_pos[mask]
            rows_k = dcac_rows[mask]
            hx_p = (3 * pos_k.astype(np.int32, copy=False)).astype(np.int32, copy=False)
            jcol_p = self.dcac_p_dc_state_col[pos_k].astype(np.int32, copy=False)
            v_default, v_use_x, v_x_index, v_jcol, v_any_x = _voltage_fields(
                dcac_dc_v_col[mask], dcac_dc_v_default[mask], dc_state_start,
            )
            return self._HybridCodeBucket(
                rows=rows_k, hx_p=hx_p, hx_q=np.array([], dtype=np.int32),
                jcol_p=jcol_p, jcol_q=np.array([], dtype=np.int32),
                v_default=v_default, v_use_x=v_use_x, v_x_index=v_x_index,
                v_jcol=v_jcol, v_any_x=v_any_x,
            )

        def _build_dcac_i_ac_bucket() -> "HybridStateEstimator._HybridCodeBucket":
            """DCAC code 7: i_ac = hypot(p_ac, q_ac) / v_ac."""
            if dcac_pos.size == 0:
                return _empty_bucket()
            mask = dcac_codes == 7
            if not mask.any():
                return _empty_bucket()
            pos_k = dcac_pos[mask]
            rows_k = dcac_rows[mask]
            hx_p = (3 * pos_k.astype(np.int32, copy=False) + 1).astype(np.int32, copy=False)
            hx_q = (3 * pos_k.astype(np.int32, copy=False) + 2).astype(np.int32, copy=False)
            jcol_p = self.dcac_p_ac_state_col[pos_k].astype(np.int32, copy=False)
            jcol_q = self.dcac_q_ac_state_col[pos_k].astype(np.int32, copy=False)
            v_default, v_use_x, v_x_index, v_jcol, v_any_x = _voltage_fields(
                dcac_ac_v_col[mask], dcac_ac_v_default[mask], 0,
            )
            return self._HybridCodeBucket(
                rows=rows_k, hx_p=hx_p, hx_q=hx_q,
                jcol_p=jcol_p, jcol_q=jcol_q,
                v_default=v_default, v_use_x=v_use_x, v_x_index=v_x_index,
                v_jcol=v_jcol, v_any_x=v_any_x,
            )

        dcac_p_dc_bucket = _build_dcac_linear_power_bucket(1, 0, self.dcac_p_dc_state_col)
        dcac_p_ac_bucket = _build_dcac_linear_power_bucket(2, 1, self.dcac_p_ac_state_col)
        dcac_q_ac_bucket = _build_dcac_linear_power_bucket(3, 2, self.dcac_q_ac_state_col)
        dcac_v_dc_bucket = _build_voltage_only_bucket(
            dcac_codes, dcac_rows, dcac_dc_v_col, dcac_dc_v_default, 4, dc_state_start,
        )
        dcac_i_dc_bucket = _build_dcac_i_dc_bucket()
        dcac_v_ac_bucket = _build_voltage_only_bucket(
            dcac_codes, dcac_rows, dcac_ac_v_col, dcac_ac_v_default, 6, 0,
        )
        dcac_i_ac_bucket = _build_dcac_i_ac_bucket()

        def _build_dcac_loss_bucket() -> "HybridStateEstimator._HybridLossBucket":
            """DCAC code 8: vd^2*va^2*(p_dc+p_ac) - r1*p_dc^2*va^2 - r2*(p_ac^2+q_ac^2)*vd^2 = 0."""
            if dcac_pos.size == 0:
                return self._empty_hybrid_loss_bucket()
            mask = dcac_codes == 8
            if not mask.any():
                return self._empty_hybrid_loss_bucket()
            pos_k = dcac_pos[mask]
            rows_k = dcac_rows[mask]
            p3 = 3 * pos_k.astype(np.int32, copy=False)
            dc_v_def, dc_v_use, dc_v_xi, dc_v_jc, dc_v_any = _voltage_fields(
                dcac_dc_v_col[mask], dcac_dc_v_default[mask], dc_state_start,
            )
            ac_v_def, ac_v_use, ac_v_xi, ac_v_jc, ac_v_any = _voltage_fields(
                dcac_ac_v_col[mask], dcac_ac_v_default[mask], 0,
            )
            return self._HybridLossBucket(
                rows=rows_k,
                hx_p_dc=p3.astype(np.int32, copy=False),
                hx_p_ac=(p3 + 1).astype(np.int32, copy=False),
                hx_q_ac=(p3 + 2).astype(np.int32, copy=False),
                jcol_p_dc=self.dcac_p_dc_state_col[pos_k].astype(np.int32, copy=False),
                jcol_p_ac=self.dcac_p_ac_state_col[pos_k].astype(np.int32, copy=False),
                jcol_q_ac=self.dcac_q_ac_state_col[pos_k].astype(np.int32, copy=False),
                r1=self._dcac_r1_by_pos[pos_k].astype(np.float64, copy=False),
                r2=self._dcac_r2_by_pos[pos_k].astype(np.float64, copy=False),
                dc_v_default=dc_v_def,
                dc_v_use_x=dc_v_use,
                dc_v_x_index=dc_v_xi,
                dc_v_jcol=dc_v_jc,
                dc_v_any_x=dc_v_any,
                ac_v_default=ac_v_def,
                ac_v_use_x=ac_v_use,
                ac_v_x_index=ac_v_xi,
                ac_v_jcol=ac_v_jc,
                ac_v_any_x=ac_v_any,
            )

        dcac_loss_bucket = _build_dcac_loss_bucket()

        return self._HybridMeasurementPlan(
            dcac_rows=dcac_rows,
            dcac_codes=dcac_codes,
            dcac_pos=dcac_pos,
            dcac_dc_v_col=dcac_dc_v_col,
            dcac_ac_v_col=dcac_ac_v_col,
            dcac_dc_v_default=dcac_dc_v_default,
            dcac_ac_v_default=dcac_ac_v_default,
            dcac_p_dc=dcac_p_dc_bucket,
            dcac_p_ac=dcac_p_ac_bucket,
            dcac_q_ac=dcac_q_ac_bucket,
            dcac_v_dc=dcac_v_dc_bucket,
            dcac_i_dc=dcac_i_dc_bucket,
            dcac_v_ac=dcac_v_ac_bucket,
            dcac_i_ac=dcac_i_ac_bucket,
            dcac_loss=dcac_loss_bucket,
            coupled_ac_p_bal=coupled_ac_p,
            coupled_ac_q_bal=coupled_ac_q,
            coupled_dc_i_bal=coupled_dc_i,
        )

    def _hybrid_measurement_plan_for(
        self,
        measurements: Sequence[Measurement],
        blocks: Optional[Dict[str, "HybridStateEstimator._MeasurementSideBlock"]] = None,
    ) -> "HybridStateEstimator._HybridMeasurementPlan":
        if measurements is self.active_measurements:
            return self._active_hybrid_measurement_plan
        side_blocks = self._measurement_blocks_for(measurements) if blocks is None else blocks
        return self._build_hybrid_measurement_plan(side_blocks["hybrid"], side_blocks=side_blocks)

    def _build_hybrid_seed_measurement_plan(
        self,
        measurements: Sequence[Measurement],
    ) -> "HybridStateEstimator._HybridSeedMeasurementPlan":
        dcac_code = int(DEVICE_TYPE_DCACConverter)
        kind_lookup = np.full(max(MEAS_TYPE_P_DC, MEAS_TYPE_P_AC, MEAS_TYPE_Q_AC) + 1, -1, dtype=np.int16)
        kind_lookup[MEAS_TYPE_P_DC] = 0
        kind_lookup[MEAS_TYPE_P_AC] = 1
        kind_lookup[MEAS_TYPE_Q_AC] = 2
        plan_table = build_measurement_plan_table(
            measurements,
            device_pos_by_type_code={},
            meas_kind_by_type_code={},
            meas_kind_code_by_type_code={dcac_code: kind_lookup},
            require_index_arrays=True,
            table_builder=_measurement_table_from_measurements,
        )
        active_mask = (
            plan_table.handled
            & np.asarray(plan_table.table.valid, dtype=bool)
            & (np.asarray(plan_table.table.weight, dtype=np.float64) > 0.0)
        )
        dcac_mask = active_mask & (plan_table.device_type_code == dcac_code)

        dcac_rows = plan_table.row[dcac_mask].astype(np.int64, copy=False)
        dcac_state_col = (
            3 * plan_table.device_pos[dcac_mask].astype(np.int64, copy=False)
            + plan_table.meas_kind[dcac_mask].astype(np.int64, copy=False)
        )
        return self._HybridSeedMeasurementPlan(
            measurement_row=dcac_rows,
            state_col=dcac_state_col,
        )

    def _hybrid_converter_measurement_specs(
        self,
        source: str = "flow",
    ) -> List["_HybridConverterMeasurementSpec"]:
        specs: List["HybridStateEstimator._HybridConverterMeasurementSpec"] = []
        def spec(device_type_code: int, device_name: str, meas_type_code: int, value: float, device_pos: int) -> "HybridStateEstimator._HybridConverterMeasurementSpec":
            return self._measurement_spec(device_type_code, int(device_pos), meas_type_code, value, str(device_name))

        for pos, conv in enumerate(self.dcac_converters):
            p_dc = float(getattr(conv, "dc_p", 0.0) or 0.0) if source == "pseudo" else float(getattr(conv, "i_p", 0.0) or 0.0)
            p_ac = float(getattr(conv, "ac_p", 0.0) or 0.0) if source == "pseudo" else float(getattr(conv, "j_p", 0.0) or 0.0)
            q_ac = float(getattr(conv, "ac_q", 0.0) or 0.0) if source == "pseudo" else float(getattr(conv, "j_q", 0.0) or 0.0)
            specs.extend(
                (
                    spec(DEVICE_TYPE_DCACConverter, conv.name, MEAS_TYPE_P_DC, p_dc, pos),
                    spec(DEVICE_TYPE_DCACConverter, conv.name, MEAS_TYPE_P_AC, p_ac, pos),
                    spec(DEVICE_TYPE_DCACConverter, conv.name, MEAS_TYPE_Q_AC, q_ac, pos),
                    spec(
                        DEVICE_TYPE_DCACConverter,
                        conv.name,
                        MEAS_TYPE_V_DC,
                        float(getattr(getattr(conv, "dc_node_obj", None), "voltage", 1.0) or 1.0),
                        pos,
                    ),
                    spec(
                        DEVICE_TYPE_DCACConverter,
                        conv.name,
                        MEAS_TYPE_V_AC,
                        float(getattr(getattr(conv, "ac_node_obj", None), "voltage", 1.0) or 1.0),
                        pos,
                    ),
                )
            )
        return specs

    def state_layout(self) -> Dict[str, object]:
        return {
            "state_labels": self.state_labels,
            "state_meta": self.state_meta,
            "state_sides": self.state_sides,
            "ac_state_slice": self.ac_state_slice,
            "dc_state_slice": self.dc_state_slice,
            "hybrid_state_slice": self.hybrid_state_slice,
            "n_state": self.n_state,
        }

    def _hybrid_seed_vector(self, flat: Optional[bool] = None) -> np.ndarray:
        flat = self.flat_start if flat is None else bool(flat)
        base = self._hybrid_seed_flat_base if flat else self._hybrid_seed_nonflat_base
        x = base.copy()
        self._seed_hybrid_power_states_from_measurements(x)
        return x

    def _seed_hybrid_power_states_from_measurements(self, x: np.ndarray) -> None:
        measurements = self.hybrid_meas or self.measurements
        if measurements is self.hybrid_meas and hasattr(self, "_active_hybrid_measurement_plan"):
            plan = self._active_hybrid_measurement_plan
            dcac_mask = (plan.dcac_codes >= 1) & (plan.dcac_codes <= 3)
            if not np.any(dcac_mask):
                return
            state_col = (
                3 * plan.dcac_pos[dcac_mask].astype(np.int64, copy=False)
                + plan.dcac_codes[dcac_mask].astype(np.int64, copy=False)
                - 1
            )
            rows = plan.dcac_rows[dcac_mask].astype(np.int64, copy=False)
            x[state_col] = self.active_z[rows]
            return
        seed_plan = self._hybrid_seed_measurement_plan_for(measurements)
        if seed_plan.measurement_row.size == 0:
            return
        table = getattr(measurements, "table", None)
        if table is None or len(table.idx) != len(measurements):
            table = _measurement_table_from_measurements(measurements)
            try:
                measurements.table = table
            except AttributeError:
                pass
        x[seed_plan.state_col] = np.asarray(table.value, dtype=np.float64)[seed_plan.measurement_row]

    def _hybrid_seed_measurement_plan_for(
        self,
        measurements: Sequence[Measurement],
    ) -> "HybridStateEstimator._HybridSeedMeasurementPlan":
        tbl_ref = getattr(measurements, "table", None)
        key = (obj_id_key(measurements), obj_id_key(tbl_ref) if tbl_ref is not None else None, len(measurements))
        cached = self._hybrid_seed_measurement_plan_cache.get(key)
        if cached is not None:
            return cached
        plan = self._build_hybrid_seed_measurement_plan(measurements)
        if len(self._hybrid_seed_measurement_plan_cache) >= 8:
            self._hybrid_seed_measurement_plan_cache.clear()
        self._hybrid_seed_measurement_plan_cache[key] = plan
        return plan

    # Keep the opt-in diagnostic format identical to the standalone estimators.
    _write_sparse_triplet_file = staticmethod(ACStateEstimator._write_sparse_triplet_file)
    _sparse_triplets_from_matrix = staticmethod(ACStateEstimator._sparse_triplets_from_matrix)
    _sparse_matrix_stores_lower_triangle = staticmethod(ACStateEstimator._sparse_matrix_stores_lower_triangle)
    _dump_iteration_matrices = ACStateEstimator._dump_iteration_matrices

    def initial_state(self, flat: Optional[bool] = None) -> np.ndarray:
        delegate = self._delegate()
        if delegate is not None:
            return delegate.initial_state(flat=flat)
        flat = self.flat_start if flat is None else bool(flat)
        cache_ready = (
            bool(self._flat_state_cache_ready)
            if flat
            else bool(self._power_flow_state_cache_ready)
        )
        if self._initial_state_cache_ready and cache_ready:
            cached = self.flat_state if flat else self.power_flow_state
            if cached.size == getattr(self, "n_state", 0):
                return cached.copy()
        if hasattr(self, "active_measurements") and getattr(self, "n_state", 0) > 0:
            self._rebuild_initial_state_cache(flat=flat)
            cached = self.flat_state if flat else self.power_flow_state
            if cached.size == getattr(self, "n_state", 0):
                return cached.copy()
        return self._build_initial_state(flat=flat)

    def _build_initial_state(self, flat: bool) -> np.ndarray:
        parts = []
        if self._ac_sub_estimator is not None:
            parts.append(self._ac_sub_estimator.initial_state(flat=flat))
        if self._dc_sub_estimator is not None:
            parts.append(self._dc_sub_estimator.initial_state(flat=flat))
        parts.append(self._hybrid_seed_vector(flat=flat))
        x = np.concatenate(parts) if parts else np.array([], dtype=np.float64)
        if not flat:
            self._seed_state_from_real_voltage_measurements(x)
        return x

    def _rebuild_initial_state_cache(self, flat: Optional[bool] = None) -> None:
        flat = self.flat_start if flat is None else bool(flat)
        if flat:
            self.flat_state = self._build_initial_state(flat=True)
            self._flat_state_cache_ready = True
        else:
            self.power_flow_state = self._build_initial_state(flat=False)
            self._power_flow_state_cache_ready = True
        self._initial_state_cache_ready = True

    def _invalidate_initial_state_cache(self) -> None:
        self._initial_state_cache_ready = False
        self._flat_state_cache_ready = False
        self._power_flow_state_cache_ready = False
        self._hybrid_seed_measurement_plan_cache = {}
        self._real_voltage_seed_cache = {}

    def _seed_state_from_real_voltage_measurements(self, x: np.ndarray) -> None:
        """Seed coupled voltage states from converter-side real voltage rows."""
        measurements = self.hybrid_meas
        if measurements is None:
            measurements = getattr(self, "active_measurements", self.measurements)
        cols, values = self._real_voltage_seed_arrays(measurements)
        if cols.size:
            x[cols] = values

    def _invalidate_real_voltage_seed_cache(self) -> None:
        self._real_voltage_seed_cache = {}

    @staticmethod
    def _has_real_voltage_seed_measurement(measurements: Sequence[Measurement]) -> bool:
        voltage_codes = {
            MEAS_TYPE_V,
            MEAS_TYPE_V_FROM,
            MEAS_TYPE_V_TO,
            MEAS_TYPE_V_THIRD,
            MEAS_TYPE_V_GEN,
            MEAS_TYPE_V_LOAD,
            MEAS_TYPE_V_DC,
            MEAS_TYPE_V_AC,
        }
        for meas in measurements:
            if (
                bool(getattr(meas, "valid", True))
                and float(getattr(meas, "weight", 0.0)) > 0.0
                and not is_pseudo_measurement(meas)
                and int(getattr(meas, "meas_type_code", 0)) in voltage_codes
            ):
                return True
        return False

    def _real_voltage_seed_arrays(self, measurements: Sequence[Measurement]) -> Tuple[np.ndarray, np.ndarray]:
        tbl_ref = getattr(measurements, "table", None)
        key = (obj_id_key(measurements), obj_id_key(tbl_ref) if tbl_ref is not None else None, len(measurements))
        cached = self._real_voltage_seed_cache.get(key)
        if cached is not None:
            return cached
        if len(self._real_voltage_seed_cache) >= 8:
            self._real_voltage_seed_cache.clear()
        if measurements is self.hybrid_meas and hasattr(self, "_active_hybrid_measurement_plan"):
            result = self._real_voltage_seed_arrays_from_active_hybrid_plan()
            self._real_voltage_seed_cache[key] = result
            return result
        best: Dict[int, Tuple[float, float]] = {}
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            status_code = measurement_table_status_code(table)
            active_real = (
                np.asarray(table.valid, dtype=bool)
                & (np.asarray(table.weight, dtype=np.float64) > 0.0)
                & (status_code != MEAS_STATUS_PSEUDO)
            )
            meas_type_code = np.asarray(getattr(table, "meas_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)
            device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
            device_pos = self._hybrid_measurement_device_pos_array(table)
            if meas_type_code.size == table.idx.size and device_pos.size == table.idx.size:
                voltage_codes = np.asarray(
                    [MEAS_TYPE_V, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_V_THIRD, MEAS_TYPE_V_GEN, MEAS_TYPE_V_LOAD, MEAS_TYPE_V_DC, MEAS_TYPE_V_AC],
                    dtype=np.int16,
                )
                rows = np.flatnonzero(active_real & np.isin(meas_type_code, voltage_codes) & (device_pos >= 0))
                for row in rows:
                    side, node_idx = self._voltage_measurement_side_node_idx_from_code(
                        int(device_type_code[int(row)]),
                        int(device_pos[int(row)]),
                        int(meas_type_code[int(row)]),
                    )
                    if side == "ac" and node_idx is not None:
                        col = self._ac_voltage_col_for_node(int(node_idx))
                    elif side == "dc" and node_idx is not None:
                        col = self._dc_voltage_col_for_node(int(node_idx))
                    else:
                        continue
                    if col < 0:
                        continue
                    weight = float(table.weight[int(row)])
                    current = best.get(col)
                    if current is None or weight > current[0]:
                        best[col] = (weight, float(table.value[int(row)]))
        else:
            self._warn_missing_device_pos("real_voltage_seed_no_table", DEVICE_TYPE_ACNode)
        if best:
            cols = np.fromiter(best.keys(), dtype=np.int32, count=len(best))
            values = np.fromiter((item[1] for item in best.values()), dtype=np.float64, count=len(best))
        else:
            cols = np.array([], dtype=np.int32)
            values = np.array([], dtype=np.float64)
        self._real_voltage_seed_cache[key] = (cols, values)
        return cols, values

    def _real_voltage_seed_arrays_from_active_hybrid_plan(self) -> Tuple[np.ndarray, np.ndarray]:
        plan = self._active_hybrid_measurement_plan
        active_table = getattr(self.active_measurements, "table", None)
        status_code = (
            measurement_table_status_code(active_table)
            if active_table is not None and len(active_table.idx) == len(self.active_measurements)
            else None
        )
        row_chunks = []
        col_chunks = []

        def append_rows(mask: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> None:
            if status_code is not None and np.any(mask):
                selected_rows = rows[mask]
                mask_indices = np.flatnonzero(mask)
                real_mask = status_code[selected_rows.astype(np.int64, copy=False)] != MEAS_STATUS_PSEUDO
                selected_rows = selected_rows[real_mask]
                selected_cols = cols[mask_indices[real_mask]]
            else:
                selected_rows = rows[mask]
                selected_cols = cols[mask]
            valid_col = selected_cols >= 0
            if np.any(valid_col):
                row_chunks.append(selected_rows[valid_col].astype(np.int64, copy=False))
                col_chunks.append(selected_cols[valid_col].astype(np.int32, copy=False))

        append_rows(plan.dcac_codes == self._DCAC_MEASUREMENT_CODE[MEAS_TYPE_V_DC], plan.dcac_rows, plan.dcac_dc_v_col)
        append_rows(plan.dcac_codes == self._DCAC_MEASUREMENT_CODE[MEAS_TYPE_V_AC], plan.dcac_rows, plan.dcac_ac_v_col)
        if not row_chunks:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

        rows = np.concatenate(row_chunks).astype(np.int64, copy=False)
        cols = np.concatenate(col_chunks).astype(np.int32, copy=False)
        order = np.argsort(rows, kind="stable")
        rows = rows[order]
        cols = cols[order]
        values = self.active_z[rows]
        weights = self.active_weight[rows]
        best: Dict[int, Tuple[float, float]] = {}
        for col, weight, value in zip(cols, weights, values):
            col_int = int(col)
            current = best.get(col_int)
            if current is None or float(weight) > current[0]:
                best[col_int] = (float(weight), float(value))
        if not best:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        return (
            np.fromiter(best.keys(), dtype=np.int32, count=len(best)),
            np.fromiter((item[1] for item in best.values()), dtype=np.float64, count=len(best)),
        )

    def _split_state(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        ac_x = x[: self.ac_n_state]
        dc_x = x[self.dc_state_start : self.dc_state_start + self.dc_n_state]
        hybrid_x = x[self.hybrid_state_start :]
        return ac_x, dc_x, hybrid_x

    def _converter_coupled_ac_device_positions(self) -> np.ndarray:
        node_ids = []
        dcac_ac_node = np.asarray(getattr(self, "_dcac_ac_node", np.asarray([], dtype=np.int64)), dtype=np.int64)
        if dcac_ac_node.size:
            node_ids.extend(dcac_ac_node.tolist())
        else:
            node_ids.extend(int(conv.ac_node) for conv in self.dcac_converters)
        if not node_ids or self._ac_sub_estimator is None:
            return np.asarray([], dtype=np.int64)
        ac = self._ac_sub_estimator
        ids = np.asarray(getattr(ac, "_ac_node_id_lookup_ids", np.asarray([], dtype=np.int64)), dtype=np.int64)
        pos = np.asarray(getattr(ac, "_ac_node_id_lookup_pos", np.asarray([], dtype=np.int64)), dtype=np.int64)
        if ids.size == 0 or pos.size != ids.size:
            return np.asarray([], dtype=np.int64)
        query = np.unique(np.asarray(node_ids, dtype=np.int64))
        loc = np.searchsorted(ids, query)
        valid = (loc >= 0) & (loc < ids.size)
        if np.any(valid):
            valid_locs = loc[valid].astype(np.intp, copy=False)
            valid[valid] = ids[valid_locs] == query[valid]
        if not np.any(valid):
            return np.asarray([], dtype=np.int64)
        solver_pos = pos[loc[valid].astype(np.intp, copy=False)].astype(np.int64, copy=False)
        plan_pos = np.asarray(getattr(ac, "_ac_node_plan_pos", np.asarray([], dtype=np.int64)), dtype=np.int64)
        node_count = int(getattr(ac, "n_nodes", 0) or 0)
        if plan_pos.size and node_count > 0:
            valid_solver = solver_pos[(solver_pos >= 0) & (solver_pos < node_count)]
            if valid_solver.size:
                mapped = np.flatnonzero(np.isin(plan_pos, valid_solver)).astype(np.int64, copy=False)
                if mapped.size:
                    return np.unique(mapped)
        return np.unique(solver_pos)

    def _real_voltage_observation_nodes(self, side: str) -> Dict[int, float]:
        """Return side nodes covered by real usable voltage measurements on any device."""
        cache_name = f"_{side}_real_voltage_observation_node_cache"
        cache = getattr(self, cache_name, None)
        if cache is not None:
            return cache
        if side == "ac":
            sub_cache = getattr(self._ac_sub_estimator, "_real_voltage_observation_node_cache", None)
        else:
            sub_cache = getattr(self._dc_sub_estimator, "_real_voltage_observation_node_cache", None)
        best: Dict[int, Tuple[float, float]] = {}
        if isinstance(sub_cache, dict):
            for node_idx, value in sub_cache.items():
                best[int(node_idx)] = (float("inf"), float(value))
        table = getattr(self.measurements, "table", None)
        if table is not None and len(table.idx) == len(self.measurements):
            status_code = measurement_table_status_code(table)
            active_real = (
                np.asarray(table.valid, dtype=bool)
                & (np.asarray(table.weight, dtype=np.float64) > 0.0)
                & (status_code != MEAS_STATUS_PSEUDO)
            )
            device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
            meas_type_code = np.asarray(getattr(table, "meas_type_code", np.asarray([], dtype=np.int16)), dtype=np.int16)
            device_pos = self._hybrid_measurement_device_pos_array(table)
            if meas_type_code.size == table.idx.size and device_pos.size == table.idx.size:
                voltage_codes = np.asarray(
                    [MEAS_TYPE_V, MEAS_TYPE_V_FROM, MEAS_TYPE_V_TO, MEAS_TYPE_V_THIRD, MEAS_TYPE_V_GEN, MEAS_TYPE_V_LOAD, MEAS_TYPE_V_DC, MEAS_TYPE_V_AC],
                    dtype=np.int16,
                )
                voltage_rows = np.flatnonzero(active_real & np.isin(meas_type_code, voltage_codes) & (device_pos >= 0))
                if voltage_rows.size:
                    row_dev = device_type_code[voltage_rows]
                    row_meas = meas_type_code[voltage_rows]
                    row_pos = device_pos[voltage_rows]
                    row_weights = np.asarray(table.weight, dtype=np.float64)[voltage_rows]
                    row_values = np.asarray(table.value, dtype=np.float64)[voltage_rows]

                    # 向量化处理最常见的 ACNode/DCNode 电压量测，仅对非节点电压量测走逐行回退
                    handled = np.zeros(voltage_rows.size, dtype=bool)
                    if side == "ac" and self._ac_sub_estimator is not None:
                        fast_mask = (row_dev == DEVICE_TYPE_ACNode) & (row_meas == MEAS_TYPE_V)
                        if np.any(fast_mask):
                            handled |= fast_mask
                            plan_pos = np.asarray(getattr(self._ac_sub_estimator, "_ac_node_plan_pos", ()), dtype=np.int64)
                            node_ids = np.asarray(getattr(self._ac_sub_estimator, "_ac_node_ids", ()), dtype=np.int64)
                            f_pos = row_pos[fast_mask]
                            in_plan = f_pos < plan_pos.size
                            if np.any(in_plan):
                                solver_pos = plan_pos[f_pos[in_plan].astype(np.intp, copy=False)]
                                in_node = (solver_pos >= 0) & (solver_pos < node_ids.size)
                                if np.any(in_node):
                                    n_ids = node_ids[solver_pos[in_node].astype(np.intp, copy=False)]
                                    f_w = row_weights[fast_mask][in_plan][in_node]
                                    f_v = row_values[fast_mask][in_plan][in_node]
                                    if not best and n_ids.size > 0:
                                        # 绝大多数场景每个节点仅 1 条节点电压量测：直接检测无重复后零排序快写
                                        if n_ids.size == 1 or np.unique(n_ids).size == n_ids.size:
                                            best = {
                                                nid: (w_val, v_val)
                                                for nid, w_val, v_val in zip(n_ids.tolist(), f_w.tolist(), f_v.tolist())
                                            }
                                        else:
                                            order = np.argsort(f_w, kind="mergesort")
                                            for nid, w_val, v_val in zip(n_ids[order].tolist(), f_w[order].tolist(), f_v[order].tolist()):
                                                best[nid] = (w_val, v_val)
                                    else:
                                        order = np.argsort(f_w, kind="mergesort")
                                        for nid, w_val, v_val in zip(n_ids[order].tolist(), f_w[order].tolist(), f_v[order].tolist()):
                                            cur = best.get(nid)
                                            if cur is None or w_val > cur[0]:
                                                best[nid] = (w_val, v_val)
                        # 向量化处理 DCACConverter 的 V_AC 电压量测，跳过肯定属于 DC 侧的 DCNode/V_DC
                        conv_ac_mask = (row_dev == DEVICE_TYPE_DCACConverter) & (row_meas == MEAS_TYPE_V_AC)
                        if np.any(conv_ac_mask):
                            handled |= conv_ac_mask
                            conv_ac_nodes = np.asarray(getattr(self, "_dcac_ac_node", ()), dtype=np.int64)
                            c_pos = row_pos[conv_ac_mask]
                            in_conv = c_pos < conv_ac_nodes.size
                            if np.any(in_conv):
                                n_ids = conv_ac_nodes[c_pos[in_conv].astype(np.intp, copy=False)]
                                c_w = row_weights[conv_ac_mask][in_conv]
                                c_v = row_values[conv_ac_mask][in_conv]
                                for nid, w_val, v_val in zip(n_ids.tolist(), c_w.tolist(), c_v.tolist()):
                                    cur = best.get(nid)
                                    if cur is None or w_val > cur[0]:
                                        best[nid] = (w_val, v_val)
                        handled |= (row_dev == DEVICE_TYPE_DCNode) | ((row_dev == DEVICE_TYPE_DCACConverter) & (row_meas == MEAS_TYPE_V_DC))
                    elif side == "dc" and self._dc_sub_estimator is not None:
                        fast_mask = (row_dev == DEVICE_TYPE_DCNode) & (row_meas == MEAS_TYPE_V)
                        if np.any(fast_mask):
                            handled |= fast_mask
                            node_ids = np.asarray(getattr(self._dc_sub_estimator, "_raw_node_idx_alive", ()), dtype=np.int64)
                            f_pos = row_pos[fast_mask]
                            in_node = f_pos < node_ids.size
                            if np.any(in_node):
                                n_ids = node_ids[f_pos[in_node].astype(np.intp, copy=False)]
                                f_w = row_weights[fast_mask][in_node]
                                f_v = row_values[fast_mask][in_node]
                                order = np.argsort(f_w, kind="mergesort")
                                for nid, w_val, v_val in zip(n_ids[order].tolist(), f_w[order].tolist(), f_v[order].tolist()):
                                    cur = best.get(nid)
                                    if cur is None or w_val > cur[0]:
                                        best[nid] = (w_val, v_val)
                        # 向量化处理 DCACConverter 的 V_DC 电压量测，跳过肯定属于 AC 侧的 ACNode/V_AC
                        conv_dc_mask = (row_dev == DEVICE_TYPE_DCACConverter) & (row_meas == MEAS_TYPE_V_DC)
                        if np.any(conv_dc_mask):
                            handled |= conv_dc_mask
                            conv_dc_nodes = np.asarray(getattr(self, "_dcac_dc_node", ()), dtype=np.int64)
                            c_pos = row_pos[conv_dc_mask]
                            in_conv = c_pos < conv_dc_nodes.size
                            if np.any(in_conv):
                                n_ids = conv_dc_nodes[c_pos[in_conv].astype(np.intp, copy=False)]
                                c_w = row_weights[conv_dc_mask][in_conv]
                                c_v = row_values[conv_dc_mask][in_conv]
                                for nid, w_val, v_val in zip(n_ids.tolist(), c_w.tolist(), c_v.tolist()):
                                    cur = best.get(nid)
                                    if cur is None or w_val > cur[0]:
                                        best[nid] = (w_val, v_val)
                        handled |= (row_dev == DEVICE_TYPE_ACNode) | ((row_dev == DEVICE_TYPE_DCACConverter) & (row_meas == MEAS_TYPE_V_AC))

                    rem_idx = np.flatnonzero(~handled)
                    for idx in rem_idx.tolist():
                        side_value, node_idx = self._voltage_measurement_side_node_idx_from_code(
                            int(row_dev[idx]),
                            int(row_pos[idx]),
                            int(row_meas[idx]),
                        )
                        if side_value != side or node_idx is None:
                            continue
                        w_val = float(row_weights[idx])
                        cur = best.get(int(node_idx))
                        if cur is None or w_val > cur[0]:
                            best[int(node_idx)] = (w_val, float(row_values[idx]))
        else:
            self._warn_missing_device_pos("real_voltage_observation_no_table", DEVICE_TYPE_ACNode if side == "ac" else DEVICE_TYPE_DCNode)
        cache = {node_idx: value for node_idx, (_weight, value) in best.items()}
        setattr(self, cache_name, cache)
        return cache

    def _real_voltage_observation_value_for_side_node(
        self,
        side: str,
        node_idx: Optional[int],
    ) -> Optional[float]:
        """Return a real side voltage on the node or its compressed zero-tie component."""
        if node_idx is None:
            return None
        observed = self._real_voltage_observation_nodes(side)
        if node_idx in observed:
            return float(observed[node_idx])
        estimator = self._ac_sub_estimator if side == "ac" else self._dc_sub_estimator
        node_pos = getattr(estimator, "node_pos", {})
        pos = node_pos.get(node_idx)
        component_by_pos = getattr(estimator, "zero_tie_component_by_pos", None)
        components = getattr(estimator, "zero_tie_components", None)
        nodes = getattr(estimator, "nodes", None)
        if pos is None or component_by_pos is None or not components or nodes is None:
            return None
        cid_v = int(component_by_pos[int(pos)])
        if isinstance(components, dict):
            component = components.get(cid_v)
        elif 0 <= cid_v < len(components):
            component = components[cid_v]
        else:
            component = None
        if not component:
            return None
        for member_pos in component:
            member_idx = nodes[int(member_pos)].idx
            if member_idx in observed:
                return float(observed[member_idx])
        return None

    def _voltage_measurement_side_node_idx_from_code(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> Tuple[Optional[str], Optional[int]]:
        pos = int(device_pos)
        if pos < 0:
            return None, None
        code = int(device_type_code)
        meas_code = int(meas_type_code)
        if code == DEVICE_TYPE_DCACConverter:
            if meas_code == MEAS_TYPE_V_AC:
                nodes = np.asarray(getattr(self, "_dcac_ac_node", ()), dtype=np.int64)
                return ("ac", int(nodes[pos])) if pos < nodes.size else (None, None)
            if meas_code == MEAS_TYPE_V_DC:
                nodes = np.asarray(getattr(self, "_dcac_dc_node", ()), dtype=np.int64)
                return ("dc", int(nodes[pos])) if pos < nodes.size else (None, None)
            return None, None

        side = self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE.get(code)
        estimator = self._ac_sub_estimator if side == "ac" else self._dc_sub_estimator if side == "dc" else None
        if estimator is None:
            return None, None
        node_idx = estimator.voltage_measurement_node_idx(code, pos, meas_code)
        if node_idx is None:
            return None, None
        return side, int(node_idx)

    def voltage_measurement_node_idx(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> Optional[int]:
        """返回电压量测对应的节点编号（与 AC/DC SE 接口保持一致）。"""
        delegate = self._delegate()
        if delegate is not None:
            return delegate.voltage_measurement_node_idx(device_type_code, device_pos, meas_type_code)
        _, node_idx = self._voltage_measurement_side_node_idx_from_code(
            device_type_code,
            device_pos,
            meas_type_code,
        )
        return node_idx

    def _voltage_pseudo_is_covered_by_code(
        self,
        device_type_code: int,
        device_pos: int,
        meas_type_code: int,
    ) -> bool:
        side, node_idx = self._voltage_measurement_side_node_idx_from_code(
            device_type_code,
            device_pos,
            meas_type_code,
        )
        if side is None or node_idx is None:
            return False
        return self._real_voltage_observation_value_for_side_node(side, node_idx) is not None

    def _active_measurement_keys(self) -> set:
        return set(self._measurement_activity_summary().active_keys)

    def _invalidate_measurement_activity_summary(self, *, preserve_real_voltage_cache: bool = False) -> None:
        if hasattr(self, "_measurement_activity_summary_cache"):
            delattr(self, "_measurement_activity_summary_cache")
        if hasattr(self, "_sub_measurement_global_summary_attrs"):
            self._sub_measurement_global_summary_attrs = None
        if hasattr(self, "_observability_pseudo_candidate_cache"):
            delattr(self, "_observability_pseudo_candidate_cache")
        if not preserve_real_voltage_cache:
            if hasattr(self, "_ac_real_voltage_observation_node_cache"):
                delattr(self, "_ac_real_voltage_observation_node_cache")
            if hasattr(self, "_dc_real_voltage_observation_node_cache"):
                delattr(self, "_dc_real_voltage_observation_node_cache")

    def _measurement_activity_summary(self) -> "_MeasurementActivitySummary":
        cache = getattr(self, "_measurement_activity_summary_cache", None)
        if cache is not None:
            return cache
        table = getattr(self.measurements, "table", None)
        if table is None or len(table.idx) != len(self.measurements):
            table = _measurement_table_from_measurements(self.measurements)
            try:
                self.measurements.table = table
            except AttributeError:
                pass
        active_table = self._current_active_measurement_table(table)
        if active_table is not None:
            max_idx = int(np.asarray(table.idx, dtype=np.int64).max()) if table.idx.size else 0
            active_mask = np.asarray(active_table.valid, dtype=bool) & (
                np.asarray(active_table.weight, dtype=np.float64) > 0.0
            )
            measured_devices, active_keys = self._activity_key_sets_from_table(active_table, active_mask)
            cache = self._MeasurementActivitySummary(
                max_idx=max_idx,
                measured_devices=measured_devices,
                active_keys=active_keys,
            )
            self._measurement_activity_summary_cache = cache
            return cache
        idx = np.asarray(table.idx, dtype=np.int64)
        valid = np.asarray(table.valid, dtype=bool)
        weight = np.asarray(table.weight, dtype=np.float64)
        active_mask = valid & (weight > 0.0)
        max_idx = int(idx.max()) if idx.size else 0
        measured_devices, active_keys = self._activity_key_sets_from_table(table, active_mask)
        cache = self._MeasurementActivitySummary(max_idx=max_idx, measured_devices=measured_devices, active_keys=active_keys)
        self._measurement_activity_summary_cache = cache
        return cache

    def _materialize_positions_and_names(
        self,
        table: MeasurementTable,
        codes: np.ndarray,
    ) -> Tuple[np.ndarray, dict]:
        return (
            self._hybrid_measurement_device_pos_array(table),
            self._measurement_name_arrays_by_type_code(np.unique(codes)),
        )

    def _current_active_measurement_table(self, source_table):
        active_measurements = getattr(self, "active_measurements", None)
        active_table = getattr(active_measurements, "table", None)
        if active_measurements is None or active_table is None:
            return None
        if len(active_table.idx) != len(active_measurements):
            return None
        if self._active_measurement_source_count != len(self.measurements):
            return None
        if self._active_measurement_source_table is not source_table:
            return None
        return active_table

    def _next_measurement_idx(self) -> int:
        return int(self._measurement_activity_summary().max_idx) + 1

    def _hybrid_direct_state_coverage_ok(self) -> bool:
        hybrid_n = int(getattr(self, "hybrid_n_state", 0))
        if hybrid_n <= 0:
            return True
        plan = getattr(self, "_active_hybrid_measurement_plan", None)
        if plan is None:
            return False
        start = int(getattr(self, "hybrid_state_start", 0))
        stop = start + hybrid_n
        covered = np.zeros(hybrid_n, dtype=bool)
        # 1) 一对一直接量测桶：每条量测唯一固定 1 个换流器状态列，保证独立满秩
        for bucket in (plan.dcac_p_dc, plan.dcac_p_ac, plan.dcac_q_ac):
            if bucket is None:
                continue
            cols = np.asarray(bucket.jcol_p, dtype=np.int64)
            valid = (cols >= start) & (cols < stop)
            if np.any(valid):
                covered[(cols[valid] - start).astype(np.intp, copy=False)] = True
        if bool(np.all(covered)):
            return True
        # 2) 母线耦合 KCL 平衡方程桶：单条母线方程 (row) 至多提供 1 个独立自由度；
        #    仅当该方程上尚未被直接量测覆盖的独立换流器状态列恰好为 1 个时才可标记为覆盖。
        #    若 >= 2 台并联换流器共享同一母线平衡方程且均缺乏直接量测，严禁签发虚假满秩证书，
        #    必须回退真实 observability_analysis() 精准检出并联分配差零空间并定向补盲。
        for bucket in (
            getattr(plan, "coupled_dc_i_bal", None),
            getattr(plan, "coupled_ac_p_bal", None),
            getattr(plan, "coupled_ac_q_bal", None),
        ):
            if bucket is None:
                continue
            cols = np.asarray(bucket.jcol_p, dtype=np.int64)
            rows = np.asarray(getattr(bucket, "rows", ()), dtype=np.int64)
            if cols.size == 0 or rows.size != cols.size:
                continue
            valid = (cols >= start) & (cols < stop)
            if not np.any(valid):
                continue
            v_rows = rows[valid]
            v_lcols = (cols[valid] - start).astype(np.int64, copy=False)
            uncov_by_row: Dict[int, set] = {}
            for r_i, lc_i in zip(v_rows.tolist(), v_lcols.tolist()):
                if not covered[lc_i]:
                    s_r = uncov_by_row.get(r_i)
                    if s_r is None:
                        uncov_by_row[r_i] = {lc_i}
                    else:
                        s_r.add(lc_i)
            for s_r in uncov_by_row.values():
                if len(s_r) == 1:
                    covered[next(iter(s_r))] = True
        return bool(np.all(covered))

    def _sub_block_observable_fast_certificate(
        self,
        estimator,
        block: "HybridStateEstimator._MeasurementSideBlock",
    ) -> bool:
        sub_n_state = int(getattr(estimator, "n_state", 0) or 0) if estimator is not None else 0
        if sub_n_state <= 0:
            return True
        if block is None or block.plan_tables is None or len(block.measurements) < sub_n_state:
            return False
        cached = getattr(estimator, "_initial_observability_cache", None)
        if (
            cached is not None
            and bool(getattr(cached, "observable", False))
            and int(getattr(cached, "state_count", -1)) == sub_n_state
        ):
            return True
        fast_builder = getattr(estimator, "_fast_active_observability_certificate", None)
        if callable(fast_builder):
            fast_result = fast_builder()
            if (
                fast_result is not None
                and bool(getattr(fast_result, "observable", False))
                and int(getattr(fast_result, "state_count", -1)) == sub_n_state
            ):
                return True
        if isinstance(estimator, DCStateEstimator) and self._dc_sub_direct_observability_certificate(estimator, block):
            return True
        try:
            result = estimator.observability_analysis(
                estimator.initial_state(),
                self._sub_measurement_runtime_input(block),
            )
        except Exception:
            return False
        return bool(getattr(result, "observable", False)) and int(getattr(result, "rank", -1)) == sub_n_state

    @staticmethod
    def _dc_sub_direct_observability_certificate(
        estimator: DCStateEstimator,
        block: "HybridStateEstimator._MeasurementSideBlock",
    ) -> bool:
        n_state = int(getattr(estimator, "n_state", 0) or 0)
        if n_state <= 0:
            return True
        if block is None or block.plan_tables is None or len(block.measurements) < n_state:
            return False
        try:
            plan = estimator._vector_plans_for_measurement_plan_tables(block.plan_tables)["simple"]
        except Exception:
            return False
        handled = np.asarray(plan.get("handled_mask", ()), dtype=bool)
        if handled.size != len(block.measurements) or not np.all(handled):
            return False
        covered = np.zeros(n_state, dtype=bool)

        def mark(cols, mask=None) -> None:
            values = np.asarray(cols, dtype=np.int64)
            valid = (values >= 0) & (values < n_state)
            if mask is not None:
                mask_values = np.asarray(mask, dtype=bool)
                if mask_values.size != values.size:
                    return
                valid &= mask_values
            if np.any(valid):
                covered[values[valid].astype(np.intp, copy=False)] = True

        def mask_at(masks, code: int, size: int) -> np.ndarray:
            if isinstance(masks, (tuple, list)) and 0 <= int(code) < len(masks):
                values = np.asarray(masks[int(code)], dtype=bool)
                if values.size == int(size):
                    return values
            return np.zeros(int(size), dtype=bool)

        mark(plan.get("node_col", ()))
        branch_size = np.asarray(plan.get("branch_i_col", ())).size
        branch_kind_masks = plan.get("branch_kind_masks", ())
        mark(plan.get("branch_i_col", ()), mask_at(branch_kind_masks, MEAS_TYPE_V_FROM, branch_size))
        mark(plan.get("branch_j_col", ()), mask_at(branch_kind_masks, MEAS_TYPE_V_TO, branch_size))
        load_size = np.asarray(plan.get("load_col", ())).size
        mark(plan.get("load_col", ()), mask_at(plan.get("load_kind_masks", ()), MEAS_TYPE_V_LOAD, load_size))
        gen_size = np.asarray(plan.get("gen_col", ())).size
        gen_kind_masks = plan.get("gen_kind_masks", ())
        gen_ctrl_masks = plan.get("gen_ctrl_masks", ())
        mark(plan.get("gen_col", ()), mask_at(gen_kind_masks, MEAS_TYPE_V_GEN, gen_size))
        mark(
            plan.get("gen_p_col", ()),
            mask_at(gen_kind_masks, MEAS_TYPE_P_GEN, gen_size) & mask_at(gen_ctrl_masks, DC_CTRL_V, gen_size),
        )
        switch_size = np.asarray(plan.get("switch_col", ())).size
        switch_kind_masks = plan.get("switch_kind_masks", ())
        switch_i_mask = mask_at(switch_kind_masks, MEAS_TYPE_I_FROM, switch_size) | mask_at(
            switch_kind_masks,
            MEAS_TYPE_I_TO,
            switch_size,
        )
        mark(plan.get("switch_col", ()), switch_i_mask)
        mark(plan.get("switch_i_col", ()), mask_at(switch_kind_masks, MEAS_TYPE_V_FROM, switch_size))
        mark(plan.get("switch_j_col", ()), mask_at(switch_kind_masks, MEAS_TYPE_V_TO, switch_size))
        dcdc_size = np.asarray(plan.get("dcdc_p_col", ())).size
        dcdc_kind_masks = plan.get("dcdc_kind_masks", ())
        mark(plan.get("dcdc_p_col", ()), mask_at(dcdc_kind_masks, MEAS_TYPE_P_FROM, dcdc_size))
        mark(plan.get("dcdc_q_col", ()), mask_at(dcdc_kind_masks, MEAS_TYPE_P_TO, dcdc_size))
        mark(plan.get("dcdc_i_col", ()), mask_at(dcdc_kind_masks, MEAS_TYPE_V_FROM, dcdc_size))
        mark(plan.get("dcdc_j_col", ()), mask_at(dcdc_kind_masks, MEAS_TYPE_V_TO, dcdc_size))
        return bool(np.all(covered))

    def _fast_active_observability_certificate(self) -> Optional[ObservabilityResult]:
        if not hasattr(self, "active_measurements") or not hasattr(self, "_active_measurement_blocks"):
            return None
        n_state = int(getattr(self, "n_state", 0) or 0)
        if n_state <= 0:
            return None
        measurement_count = len(self.active_measurements)
        if measurement_count < n_state:
            return None
        if targeted_redundancy_count(
            n_state,
            self.targeted_pseudo_measurement_redundancy_ratio,
        ) > 0:
            return None
        if not self._hybrid_direct_state_coverage_ok():
            return None
        blocks = self._active_measurement_blocks
        if not self._sub_block_observable_fast_certificate(self._ac_sub_estimator, blocks.get("ac")):
            return None
        if not self._sub_block_observable_fast_certificate(self._dc_sub_estimator, blocks.get("dc")):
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
            pseudo_count=int(self.targeted_observability_pseudo_count) or None,
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )

    def _add_required_missing_pseudo_measurements(self) -> int:
        """Add all required pseudo rows for missing P/Q/V topology states without a max-count cap."""
        delegate = self._delegate()
        if delegate is not None:
            return 0
        active_keys_raw = self._measurement_activity_summary().active_keys
        existing_sorted = np.fromiter(active_keys_raw, dtype=np.int64, count=len(active_keys_raw))
        if existing_sorted.size > 1:
            existing_sorted.sort()
        # AC 侧、DC 侧与 DCACConverter 换流器设备类型码完全互斥，各自内部已完成保序去重，
        # 无需将数万条 AC/DC 键装箱进 Python set 再跨侧全量排序查重。
        allowed_codes_by_device = {
            DEVICE_TYPE_ACGenerator: (MEAS_TYPE_P_GEN, MEAS_TYPE_Q_GEN),
            DEVICE_TYPE_ACLoad: (MEAS_TYPE_P_LOAD, MEAS_TYPE_Q_LOAD),
            DEVICE_TYPE_ACZeroBranch: (MEAS_TYPE_P_FROM, MEAS_TYPE_Q_FROM),
            DEVICE_TYPE_ACBreak: (MEAS_TYPE_P_FROM, MEAS_TYPE_Q_FROM),
            DEVICE_TYPE_DCGenerator: (MEAS_TYPE_P_GEN,),
            DEVICE_TYPE_DCLoad: (MEAS_TYPE_P_LOAD,),
            DEVICE_TYPE_DCZeroBranch: (MEAS_TYPE_P_FROM,),
            DEVICE_TYPE_DCBreak: (MEAS_TYPE_P_FROM,),
            DEVICE_TYPE_DCACConverter: (MEAS_TYPE_P_DC, MEAS_TYPE_P_AC, MEAS_TYPE_Q_AC),
            DEVICE_TYPE_ACNode: (MEAS_TYPE_V,),
            DEVICE_TYPE_DCNode: (MEAS_TYPE_V,),
        }

        dt_chunks: List[np.ndarray] = []
        dp_chunks: List[np.ndarray] = []
        mt_chunks: List[np.ndarray] = []
        val_chunks: List[np.ndarray] = []
        next_idx = self._next_measurement_idx()
        pack_key_array = self._packed_measurement_key_array
        voltage_covered = self._voltage_pseudo_is_covered_by_code
        # 预取真实电压观测集合并转为排序数组，供后续全向量化查重
        ac_obs_nodes = self._real_voltage_observation_nodes("ac")
        dc_obs_nodes = self._real_voltage_observation_nodes("dc")
        ac_obs_sorted = np.fromiter(ac_obs_nodes, dtype=np.int64, count=len(ac_obs_nodes))
        if ac_obs_sorted.size > 1:
            ac_obs_sorted.sort()
        dc_obs_sorted = np.fromiter(dc_obs_nodes, dtype=np.int64, count=len(dc_obs_nodes))
        if dc_obs_sorted.size > 1:
            dc_obs_sorted.sort()
        ac_plan_pos = (
            np.asarray(getattr(self._ac_sub_estimator, "_ac_node_plan_pos", ()), dtype=np.int64)
            if self._ac_sub_estimator is not None
            else np.empty(0, dtype=np.int64)
        )
        ac_node_ids = (
            np.asarray(getattr(self._ac_sub_estimator, "_ac_node_ids", ()), dtype=np.int64)
            if self._ac_sub_estimator is not None
            else np.empty(0, dtype=np.int64)
        )
        dc_node_ids = (
            np.asarray(getattr(self._dc_sub_estimator, "_raw_node_idx_alive", ()), dtype=np.int64)
            if self._dc_sub_estimator is not None
            else np.empty(0, dtype=np.int64)
        )
        ac_has_zero_ties = bool(getattr(self._ac_sub_estimator, "_has_zero_impedance_ties", False)) if self._ac_sub_estimator is not None else False
        dc_has_zero_ties = bool(getattr(self._dc_sub_estimator, "_has_zero_impedance_ties", False)) if self._dc_sub_estimator is not None else False

        allowed_device_type_codes = frozenset(allowed_codes_by_device.keys())

        def append_from_side_estimator(side: str, estimator) -> None:
            if estimator is None:
                return
            candidates = estimator._observability_pseudo_candidate_measurements(
                allowed_device_type_codes=allowed_device_type_codes,
                allowed_meas_types_by_device=allowed_codes_by_device,
            )
            table = getattr(candidates, "table", None)
            if table is None:
                raise RuntimeError(f"{side.upper()} observability candidates must expose an array measurement table")
            row_count = int(table.idx.size)
            if row_count == 0:
                return
            dt_arr = np.asarray(table.device_type_code, dtype=np.int16)
            dp_arr = np.asarray(table.device_pos, dtype=np.int64)
            mt_arr = np.asarray(table.meas_type_code, dtype=np.int16)
            val_arr = np.asarray(table.value, dtype=np.float64)
            if not (dt_arr.size == dp_arr.size == mt_arr.size == val_arr.size == row_count):
                raise RuntimeError(f"{side.upper()} observability candidate arrays have inconsistent sizes")
            keep = np.zeros(row_count, dtype=bool)
            for dt_code, mt_codes in allowed_codes_by_device.items():
                dt_mask = dt_arr == dt_code
                if not np.any(dt_mask):
                    continue
                mt_mask = np.zeros(row_count, dtype=bool)
                for mt_code in mt_codes:
                    mt_mask |= mt_arr == mt_code
                keep |= dt_mask & mt_mask
            keep &= (dt_arr > 0) & (mt_arr > 0) & (dp_arr >= 0)
            selected = np.flatnonzero(keep)
            if selected.size == 0:
                return
            sel_dt = dt_arr[selected]
            sel_dp = dp_arr[selected]
            sel_mt = mt_arr[selected]
            sel_val = val_arr[selected]
            cand_keys = pack_key_array(sel_dt, sel_dp, sel_mt)
            valid_mask = cand_keys >= 0
            # 向量化排除已存在的有效量测键（AC/DC 两侧设备类型码完全互斥，无需跨侧查重）
            if existing_sorted.size > 0 and np.any(valid_mask):
                pos = np.searchsorted(existing_sorted, cand_keys)
                in_existing = (pos < existing_sorted.size) & (
                    existing_sorted[np.minimum(pos, existing_sorted.size - 1)] == cand_keys
                )
                valid_mask &= ~in_existing
            if not np.any(valid_mask):
                return
            sel_dt = sel_dt[valid_mask]
            sel_dp = sel_dp[valid_mask]
            sel_mt = sel_mt[valid_mask]
            sel_val = sel_val[valid_mask]
            cand_keys = cand_keys[valid_mask]
            # 向量化过滤已被真实电压量测覆盖的节点电压伪量测
            v_rows = np.flatnonzero(sel_mt == MEAS_TYPE_V)
            if v_rows.size > 0:
                v_keep = np.ones(sel_dt.size, dtype=bool)
                v_dt = sel_dt[v_rows]
                v_dp = sel_dp[v_rows]
                ac_v_local = np.flatnonzero(v_dt == DEVICE_TYPE_ACNode)
                if ac_v_local.size > 0:
                    if not ac_has_zero_ties:
                        if ac_obs_sorted.size > 0:
                            dp_sub = v_dp[ac_v_local]
                            in_range = (dp_sub >= 0) & (dp_sub < ac_plan_pos.size)
                            if np.any(in_range):
                                ir_idx = np.flatnonzero(in_range)
                                sp = ac_plan_pos[dp_sub[ir_idx]]
                                sp_ok = (sp >= 0) & (sp < ac_node_ids.size)
                                if np.any(sp_ok):
                                    nids = ac_node_ids[sp[sp_ok]]
                                    pos_n = np.searchsorted(ac_obs_sorted, nids)
                                    hit_n = (pos_n < ac_obs_sorted.size) & (
                                        ac_obs_sorted[np.minimum(pos_n, ac_obs_sorted.size - 1)] == nids
                                    )
                                    v_keep[v_rows[ac_v_local[ir_idx[sp_ok][hit_n]]]] = False
                    else:
                        for loc in ac_v_local.tolist():
                            if voltage_covered(DEVICE_TYPE_ACNode, int(v_dp[loc]), MEAS_TYPE_V):
                                v_keep[v_rows[loc]] = False
                dc_v_local = np.flatnonzero(v_dt == DEVICE_TYPE_DCNode)
                if dc_v_local.size > 0:
                    if not dc_has_zero_ties:
                        if dc_obs_sorted.size > 0:
                            dp_sub = v_dp[dc_v_local]
                            in_range = (dp_sub >= 0) & (dp_sub < dc_node_ids.size)
                            if np.any(in_range):
                                ir_idx = np.flatnonzero(in_range)
                                nids = dc_node_ids[dp_sub[ir_idx]]
                                pos_n = np.searchsorted(dc_obs_sorted, nids)
                                hit_n = (pos_n < dc_obs_sorted.size) & (
                                    dc_obs_sorted[np.minimum(pos_n, dc_obs_sorted.size - 1)] == nids
                                )
                                v_keep[v_rows[dc_v_local[ir_idx[hit_n]]]] = False
                    else:
                        for loc in dc_v_local.tolist():
                            if voltage_covered(DEVICE_TYPE_DCNode, int(v_dp[loc]), MEAS_TYPE_V):
                                v_keep[v_rows[loc]] = False
                other_v_local = np.flatnonzero((v_dt != DEVICE_TYPE_ACNode) & (v_dt != DEVICE_TYPE_DCNode))
                for loc in other_v_local.tolist():
                    if voltage_covered(int(v_dt[loc]), int(v_dp[loc]), MEAS_TYPE_V):
                        v_keep[v_rows[loc]] = False
                if not np.all(v_keep):
                    sel_dt = sel_dt[v_keep]
                    sel_dp = sel_dp[v_keep]
                    sel_mt = sel_mt[v_keep]
                    sel_val = sel_val[v_keep]
                    cand_keys = cand_keys[v_keep]
            if cand_keys.size == 0:
                return
            # 候选表内保序去重
            if cand_keys.size > 1:
                _, first_idx = np.unique(cand_keys, return_index=True)
                if first_idx.size < cand_keys.size:
                    first_idx.sort()
                    sel_dt = sel_dt[first_idx]
                    sel_dp = sel_dp[first_idx]
                    sel_mt = sel_mt[first_idx]
                    sel_val = sel_val[first_idx]
                    cand_keys = cand_keys[first_idx]
            dt_chunks.append(sel_dt)
            dp_chunks.append(sel_dp)
            mt_chunks.append(sel_mt)
            val_chunks.append(sel_val)

        append_from_side_estimator("ac", self._ac_sub_estimator)
        append_from_side_estimator("dc", self._dc_sub_estimator)

        n_conv = len(self.dcac_converters)
        if n_conv > 0:
            # 已被耦合母线 KCL 守恒方程（ACPowerBalance / DCPowerBalance）绑定的换流器可由实测与损耗方程自然观测，
            # 严禁在满测点工况无条件塞入假功率伪量测；仅对未绑定任何耦合 KCL 方程的换流器补齐缺失功率候选。
            cur_plan_req = getattr(self, "_active_hybrid_measurement_plan", None)
            kcl_covered_conv = np.zeros(n_conv, dtype=bool)
            if cur_plan_req is not None:
                for _kb in (
                    getattr(cur_plan_req, "coupled_ac_p_bal", None),
                    getattr(cur_plan_req, "coupled_ac_q_bal", None),
                    getattr(cur_plan_req, "coupled_dc_i_bal", None),
                ):
                    if _kb is not None and getattr(_kb, "hx_p", None) is not None and _kb.hx_p.size > 0:
                        _cp_k = (np.asarray(_kb.hx_p, dtype=np.int64) // 3)
                        _cp_k = _cp_k[(_cp_k >= 0) & (_cp_k < n_conv)]
                        if _cp_k.size > 0:
                            kcl_covered_conv[_cp_k] = True
            uncov_convs = np.flatnonzero(~kcl_covered_conv).astype(np.int64)
            if uncov_convs.size > 0:
                c_dp = np.repeat(uncov_convs, 3)
                c_dt = np.full(uncov_convs.size * 3, DEVICE_TYPE_DCACConverter, dtype=np.int16)
                c_mt = np.tile(np.asarray([MEAS_TYPE_P_DC, MEAS_TYPE_P_AC, MEAS_TYPE_Q_AC], dtype=np.int16), uncov_convs.size)
                c_keys = pack_key_array(c_dt, c_dp, c_mt)
                c_keep = c_keys >= 0
                if existing_sorted.size > 0 and np.any(c_keep):
                    c_pos = np.searchsorted(existing_sorted, c_keys)
                    c_in = (c_pos < existing_sorted.size) & (
                        existing_sorted[np.minimum(c_pos, existing_sorted.size - 1)] == c_keys
                    )
                    c_keep &= ~c_in
                missing_conv_idx = np.flatnonzero(c_keep)
                if missing_conv_idx.size > 0:
                    sel_dp = c_dp[missing_conv_idx]
                    sel_mt = c_mt[missing_conv_idx]
                    converters = self.dcac_converters
                    sel_val = np.empty(missing_conv_idx.size, dtype=np.float64)
                    for k, (p_i, m_i) in enumerate(zip(sel_dp.tolist(), sel_mt.tolist())):
                        conv = converters[p_i]
                        if m_i == MEAS_TYPE_P_DC:
                            sel_val[k] = float(getattr(conv, "dc_p", 0.0) or 0.0)
                        elif m_i == MEAS_TYPE_P_AC:
                            sel_val[k] = float(getattr(conv, "ac_p", 0.0) or 0.0)
                        else:
                            sel_val[k] = float(getattr(conv, "ac_q", 0.0) or 0.0)
                    dt_chunks.append(c_dt[missing_conv_idx])
                    dp_chunks.append(sel_dp)
                    mt_chunks.append(sel_mt)
                    val_chunks.append(sel_val)
        if not dt_chunks:
            return 0
        device_type_arr = dt_chunks[0] if len(dt_chunks) == 1 else np.concatenate(dt_chunks)
        device_pos_arr = dp_chunks[0] if len(dp_chunks) == 1 else np.concatenate(dp_chunks)
        meas_type_arr = mt_chunks[0] if len(mt_chunks) == 1 else np.concatenate(mt_chunks)
        values_arr = val_chunks[0] if len(val_chunks) == 1 else np.concatenate(val_chunks)
        count = int(device_type_arr.size)
        if count == 0:
            return 0
        non_angle_keep = meas_type_arr != MEAS_TYPE_AC_ANGLE_IGNORED
        if not np.all(non_angle_keep):
            device_type_arr = device_type_arr[non_angle_keep]
            device_pos_arr = device_pos_arr[non_angle_keep]
            meas_type_arr = meas_type_arr[non_angle_keep]
            values_arr = values_arr[non_angle_keep]
            count = int(device_type_arr.size)
            if count == 0:
                return 0
        values_arr, weights_arr = normalize_pseudo_measurement_arrays(
            meas_type_arr,
            values_arr.astype(np.float64, copy=False),
            np.full(count, self.pseudo_measurement_weight_pq, dtype=np.float64),
            weight_v=self.pseudo_measurement_weight_v,
            weight_pq=self.pseudo_measurement_weight_pq,
            preserve_explicit_pq_weight=False,
            preserve_valid_v_prior=True,
        )
        tail_table = MeasurementTable(
            idx=np.arange(next_idx, next_idx + count, dtype=np.int64),
            name=np.asarray([], dtype=object),
            device_type=np.asarray([], dtype=object),
            device_name=np.asarray([], dtype=object),
            meas_type=np.asarray([], dtype=object),
            weight=weights_arr,
            valid=np.ones(count, dtype=bool),
            value=values_arr,
            device_type_code=device_type_arr.astype(np.int16, copy=False),
            angle_mask=np.zeros(count, dtype=bool),
            status_code=np.full(count, MEAS_STATUS_PSEUDO, dtype=np.int16),
            device_name_id=np.full(count, -1, dtype=np.int64),
            meas_type_code=meas_type_arr.astype(np.int16, copy=False),
            device_pos=device_pos_arr.astype(np.int64, copy=False),
        )
        master_table = getattr(self.measurements, "table", None)
        if master_table is None or int(master_table.idx.size) != len(self.measurements):
            master_table = _measurement_table_from_measurements(self.measurements)
        self.measurement_table = concat_measurement_tables(master_table, tail_table)
        self.measurements = TableBackedMeasurementList(
            self.measurement_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self._invalidate_measurement_activity_summary(preserve_real_voltage_cache=True)
        self._refresh_active_measurement_state_layout()
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        return count

    def _add_targeted_observability_pseudo_measurements(self) -> int:
        """Patch remaining hybrid rank deficiencies via weak-direction targeted pseudo measurements."""
        delegate = self._delegate()
        if delegate is not None:
            return int(getattr(delegate, "targeted_observability_pseudo_count", 0))
        raw_pmax_h = int(getattr(self, "targeted_pseudo_measurement_max", 0))
        explicit_pmax_h = bool(getattr(self.params, "_explicit_pseudo_max", False)) or (
            raw_pmax_h != int(self.params.targeted_pseudo_measurement_max)
        )
        max_add = resolve_effective_pseudo_cap(
            raw_pmax_h,
            int(getattr(self, "n_state", 0)),
            explicit_override=explicit_pmax_h,
        )
        fast_observability = self._fast_active_observability_certificate()
        if fast_observability is not None:
            self._initial_observability_cache = fast_observability
            return 0
        observability = self.observability_analysis()
        if max_add <= 0:
            self._initial_observability_cache = observability
            return 0

        total_added = 0
        # 优先按零空间弱方向分批精准定向补盲（严守 resolve_effective_pseudo_cap 配置上限）
        for _round in range(12):
            if observability.observable:
                break
            remaining_budget = max_add - total_added
            if remaining_budget <= 0:
                break
            self._observability_pseudo_candidate_cache = None
            candidates = self._observability_pseudo_candidate_measurements()
            if not candidates:
                break
            deficiency = max(1, int(getattr(observability, "deficiency", 1) or 1))
            batch_limit = min(remaining_budget, max(4, min(64, 2 * deficiency)))
            picked = self._select_weak_direction_pseudo_candidates(observability, candidates, batch_limit)
            if not picked:
                break
            existing_keys = set(self._active_measurement_keys())
            next_idx = self._next_measurement_idx()
            selected = []
            for candidate in picked:
                if len(selected) >= remaining_budget:
                    break
                device_type_code = int(getattr(candidate, "device_type_code", 0))
                meas_type_code = int(getattr(candidate, "meas_type_code", 0))
                device_pos = int(getattr(candidate, "device_pos", -1))
                if device_type_code <= 0 or meas_type_code <= 0 or device_pos < 0:
                    continue
                key = self._packed_measurement_key(device_type_code, device_pos, meas_type_code)
                if key < 0 or key in existing_keys:
                    continue
                if self._voltage_pseudo_is_covered_by_code(device_type_code, device_pos, meas_type_code):
                    continue
                candidate.idx = next_idx
                next_idx += 1
                candidate.device_type_code = device_type_code
                candidate.meas_type_code = meas_type_code
                candidate.device_pos = device_pos
                mark_measurement_pseudo(candidate)
                selected.append(candidate)
                existing_keys.add(key)
            if not selected:
                break
            measurement_count_before = len(self.measurements)
            self._append_pseudo_measurement_objects(selected)
            appended = self.measurements[measurement_count_before:]
            if not self._incremental_update_active_measurement_state_layout(appended):
                self._refresh_active_measurement_state_layout()
            total_added += len(selected)
            self._observability_matrix_cache = None
            self._observability_pseudo_candidate_cache = None
            observability = self.observability_analysis()
            if observability.observable:
                self._initial_observability_cache = observability
                break

        # 若多轮定向补盲后仍未满秩且尚有剩余预算与候选，在预算上限内补齐兜底
        remaining_budget = max_add - total_added
        if not observability.observable and remaining_budget > 0:
            self._observability_pseudo_candidate_cache = None
            candidates = self._observability_pseudo_candidate_measurements()
            existing_keys = set(self._active_measurement_keys())
            next_idx = self._next_measurement_idx()
            selected = []
            for candidate in candidates:
                if len(selected) >= remaining_budget:
                    break
                device_type_code = int(getattr(candidate, "device_type_code", 0))
                meas_type_code = int(getattr(candidate, "meas_type_code", 0))
                device_pos = int(getattr(candidate, "device_pos", -1))
                if device_type_code <= 0 or meas_type_code <= 0 or device_pos < 0:
                    continue
                key = self._packed_measurement_key(device_type_code, device_pos, meas_type_code)
                if key < 0 or key in existing_keys:
                    continue
                if self._voltage_pseudo_is_covered_by_code(device_type_code, device_pos, meas_type_code):
                    continue
                candidate.idx = next_idx
                next_idx += 1
                candidate.device_type_code = device_type_code
                candidate.meas_type_code = meas_type_code
                candidate.device_pos = device_pos
                mark_measurement_pseudo(candidate)
                selected.append(candidate)
                existing_keys.add(key)
            if selected:
                measurement_count_before = len(self.measurements)
                self._append_pseudo_measurement_objects(selected)
                appended = self.measurements[measurement_count_before:]
                if not self._incremental_update_active_measurement_state_layout(appended):
                    self._refresh_active_measurement_state_layout()
                total_added += len(selected)
                self._observability_matrix_cache = None
                self._observability_pseudo_candidate_cache = None
                observability = self.observability_analysis()

        # 纯功率无压锚孤岛检测：即便表观已满秩，若交流/直流侧存在仅有功率/支路量测而无电压锚定的独立连通分量，
        # 在剩余预算内为其各补 1 条 IQR+BFS 先验弱电压伪量测，杜绝标度漂移与病态奇异。
        remaining_anchor_budget = max_add - total_added
        if remaining_anchor_budget > 0 and self.voltage_cols.size > 0:
            H_obs_hyb = clone_csr_data_shallow(
                self.jacobian_sparse(self.initial_state(flat=True), self.active_measurements)
            )
            v_cols_all = np.asarray(self.voltage_cols, dtype=np.int64)
            act_tbl_h = getattr(self.active_measurements, "table", None)
            anchored_parts: List[np.ndarray] = []
            if act_tbl_h is not None and int(act_tbl_h.idx.size) > 0:
                mt_h = np.asarray(act_tbl_h.meas_type_code, dtype=np.int16)
                val_h = np.asarray(act_tbl_h.valid, dtype=bool) & (np.asarray(act_tbl_h.weight, dtype=np.float64) > 0.0)
                v_type_tuple = tuple(VOLTAGE_PSEUDO_MEAS_TYPE_CODES) + (MEAS_TYPE_V_AC, MEAS_TYPE_V_DC)
                v_meas_mask = val_h & np.isin(mt_h, v_type_tuple)
                if np.any(v_meas_mask):
                    H_v_sub = H_obs_hyb[np.flatnonzero(v_meas_mask), :]
                    if H_v_sub.nnz > 0:
                        anchored_parts.append(np.unique(H_v_sub.indices.astype(np.int64, copy=False)))
            # 排除含定电压参考母线（AC/DC 固定电压节点）所在拓扑岛，避免重复施加伪电压锚定
            if self._ac_sub_estimator is not None:
                ac_v_ref_nodes = np.asarray(getattr(self._ac_sub_estimator, "_voltage_ref_nodes", ()), dtype=np.int64)
                ac_node_isl = np.asarray(getattr(self._ac_sub_estimator, "_ac_node_island_pos", ()), dtype=np.int64)
                ac_v_col_ref = np.asarray(getattr(self, "ac_voltage_state_col", ()), dtype=np.int64)
                if ac_v_ref_nodes.size > 0 and ac_node_isl.size > 0 and ac_v_col_ref.size > 0:
                    ref_ok_a = ac_v_ref_nodes[(ac_v_ref_nodes >= 0) & (ac_v_ref_nodes < ac_node_isl.size)]
                    ref_isls_a = {int(v) for v in ac_node_isl[ref_ok_a].tolist() if int(v) >= 0}
                    if ref_isls_a:
                        n_lim_a = min(ac_node_isl.size, ac_v_col_ref.size)
                        in_ref_a = np.isin(ac_node_isl[:n_lim_a], list(ref_isls_a)) & (ac_v_col_ref[:n_lim_a] >= 0)
                        if np.any(in_ref_a):
                            anchored_parts.append(ac_v_col_ref[:n_lim_a][in_ref_a])
            if self._dc_sub_estimator is not None:
                dc_v_ref_nodes = np.asarray(
                    getattr(self._dc_sub_estimator, "_ref_voltage_pos", getattr(self._dc_sub_estimator, "_voltage_ref_nodes", ())),
                    dtype=np.int64,
                )
                dc_node_isl = np.asarray(getattr(self._dc_sub_estimator, "_dc_node_island_pos", ()), dtype=np.int64)
                dc_v_col_ref = np.asarray(self.dc_voltage_state_col, dtype=np.int64)
                if dc_v_ref_nodes.size > 0 and dc_node_isl.size > 0 and dc_v_col_ref.size > 0:
                    ref_ok_d = dc_v_ref_nodes[(dc_v_ref_nodes >= 0) & (dc_v_ref_nodes < dc_node_isl.size)]
                    ref_isls_d = {int(v) for v in dc_node_isl[ref_ok_d].tolist() if int(v) >= 0}
                    if ref_isls_d:
                        n_lim_d = min(dc_node_isl.size, dc_v_col_ref.size)
                        in_ref_d = np.isin(dc_node_isl[:n_lim_d], list(ref_isls_d)) & (dc_v_col_ref[:n_lim_d] >= 0)
                        if np.any(in_ref_d):
                            anchored_parts.append(dc_v_col_ref[:n_lim_d][in_ref_d])
            anchored_v = np.unique(np.concatenate(anchored_parts)) if anchored_parts else np.empty(0, dtype=np.int64)
            unanchored_v_cols = unanchored_voltage_island_state_indices(H_obs_hyb, v_cols_all, anchored_v)
            if unanchored_v_cols:
                ac_v_col_arr = np.asarray(getattr(self, "ac_voltage_state_col", ()), dtype=np.int64)
                dc_v_col_arr = np.asarray(self.dc_voltage_state_col, dtype=np.int64)
                ac_col_to_pos = {int(c): int(p) for p, c in enumerate(ac_v_col_arr.tolist()) if int(c) >= 0}
                dc_col_to_pos = {int(c): int(p) for p, c in enumerate(dc_v_col_arr.tolist()) if int(c) >= 0}
                ac_v_prior = (
                    self._ac_sub_estimator._build_ac_voltage_prior_by_pos(
                        default_values=getattr(self._ac_sub_estimator, "file_voltage", None)
                    )
                    if (self._ac_sub_estimator is not None and hasattr(self._ac_sub_estimator, "_build_ac_voltage_prior_by_pos"))
                    else None
                )
                dc_v_prior = (
                    self._dc_sub_estimator._build_dc_voltage_prior_by_pos(
                        default_values=getattr(self._dc_sub_estimator, "_node_voltage_by_pos", None)
                    )
                    if (self._dc_sub_estimator is not None and hasattr(self._dc_sub_estimator, "_build_dc_voltage_prior_by_pos"))
                    else None
                )
                ac_names_dict = (
                    self._ac_sub_estimator.measurement_device_names((DEVICE_TYPE_ACNode,))
                    if self._ac_sub_estimator is not None
                    else {}
                )
                ac_node_names = np.asarray(ac_names_dict.get(DEVICE_TYPE_ACNode, ()), dtype=object) if isinstance(ac_names_dict, dict) else np.asarray(ac_names_dict, dtype=object)
                dc_names_dict = (
                    self._dc_sub_estimator.measurement_device_names((DEVICE_TYPE_DCNode,))
                    if self._dc_sub_estimator is not None
                    else {}
                )
                dc_node_names = np.asarray(dc_names_dict.get(DEVICE_TYPE_DCNode, ()), dtype=object) if isinstance(dc_names_dict, dict) else np.asarray(dc_names_dict, dtype=object)
                # 建立压缩 solver_pos -> 未压缩 device_pos (plan_pos) 反向映射，避免零阻合并后母线错位
                ac_solver_to_dev = {}
                if self._ac_sub_estimator is not None:
                    ac_plan_pos = np.asarray(getattr(self._ac_sub_estimator, "_ac_node_plan_pos", ()), dtype=np.int64)
                    for d_i, s_i in enumerate(ac_plan_pos.tolist()):
                        if int(s_i) >= 0 and int(s_i) not in ac_solver_to_dev:
                            ac_solver_to_dev[int(s_i)] = int(d_i)
                dc_solver_to_dev = {}
                if self._dc_sub_estimator is not None:
                    dc_plan_pos = np.asarray(getattr(self._dc_sub_estimator, "_node_plan_node_pos", ()), dtype=np.int64)
                    for d_i, s_i in enumerate(dc_plan_pos.tolist()):
                        if int(s_i) >= 0 and int(s_i) not in dc_solver_to_dev:
                            dc_solver_to_dev[int(s_i)] = int(d_i)
                existing_keys = set(self._active_measurement_keys())
                next_idx = self._next_measurement_idx()
                anchor_objs: List[Measurement] = []
                for st_col in unanchored_v_cols:
                    if len(anchor_objs) >= remaining_anchor_budget:
                        break
                    c_int = int(st_col)
                    if c_int in ac_col_to_pos and self._ac_sub_estimator is not None:
                        npos = ac_col_to_pos[c_int]
                        dev_pos = ac_solver_to_dev.get(npos, npos)
                        key = self._packed_measurement_key(DEVICE_TYPE_ACNode, dev_pos, MEAS_TYPE_V)
                        if key < 0 or key in existing_keys:
                            continue
                        v_val = float(ac_v_prior[npos]) if (ac_v_prior is not None and npos < ac_v_prior.size and np.isfinite(ac_v_prior[npos]) and ac_v_prior[npos] > 0.0) else 1.0
                        n_name = str(ac_node_names[dev_pos]) if 0 <= dev_pos < ac_node_names.size else f"ac_{dev_pos}"
                        m_obj = Measurement(next_idx, f"pseudo_island_v_ac_{dev_pos}", "ACNode", n_name, "V", self.pseudo_measurement_weight_v, True, v_val, status=MEAS_STATUS_PSEUDO)
                        m_obj.device_type_code = DEVICE_TYPE_ACNode
                        m_obj.meas_type_code = MEAS_TYPE_V
                        m_obj.device_pos = dev_pos
                        next_idx += 1
                        anchor_objs.append(m_obj)
                        existing_keys.add(key)
                    elif c_int in dc_col_to_pos and self._dc_sub_estimator is not None:
                        npos = dc_col_to_pos[c_int]
                        dev_pos = dc_solver_to_dev.get(npos, npos)
                        key = self._packed_measurement_key(DEVICE_TYPE_DCNode, dev_pos, MEAS_TYPE_V)
                        if key < 0 or key in existing_keys:
                            continue
                        v_val = float(dc_v_prior[npos]) if (dc_v_prior is not None and npos < dc_v_prior.size and np.isfinite(dc_v_prior[npos]) and dc_v_prior[npos] > 0.0) else 1.0
                        n_name = str(dc_node_names[dev_pos]) if 0 <= dev_pos < dc_node_names.size else f"dc_{dev_pos}"
                        m_obj = Measurement(next_idx, f"pseudo_island_v_dc_{dev_pos}", "DCNode", n_name, "V", self.pseudo_measurement_weight_v, True, v_val, status=MEAS_STATUS_PSEUDO)
                        m_obj.device_type_code = DEVICE_TYPE_DCNode
                        m_obj.meas_type_code = MEAS_TYPE_V
                        m_obj.device_pos = dev_pos
                        next_idx += 1
                        anchor_objs.append(m_obj)
                        existing_keys.add(key)
                if anchor_objs:
                    mc_b = len(self.measurements)
                    self._append_pseudo_measurement_objects(anchor_objs)
                    appended_a = self.measurements[mc_b:]
                    if not self._incremental_update_active_measurement_state_layout(appended_a):
                        self._refresh_active_measurement_state_layout()
                    total_added += len(anchor_objs)
                    self._observability_matrix_cache = None
                    self._observability_pseudo_candidate_cache = None
                    observability = self.observability_analysis()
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
        if len(candidates) <= max_add:
            selected = list(candidates[:max_add])
        else:
            selected = self._select_weak_direction_pseudo_candidates(observability, candidates, max_add)
        if not selected:
            return 0
        next_idx = self._next_measurement_idx()
        valid_selected: List[Measurement] = []
        for candidate in selected:
            candidate.device_type_code = int(getattr(candidate, "device_type_code", 0))
            candidate.meas_type_code = int(getattr(candidate, "meas_type_code", 0))
            device_pos = int(getattr(candidate, "device_pos", -1))
            if candidate.device_type_code <= 0 or candidate.meas_type_code <= 0 or device_pos < 0:
                self._warn_missing_device_pos(
                    "weak_direction_candidate",
                    candidate.device_type_code,
                    candidate.device_name,
                    candidate.meas_type_code,
                )
                continue
            candidate.idx = next_idx
            next_idx += 1
            candidate.device_pos = device_pos
            mark_measurement_pseudo(candidate)
            valid_selected.append(candidate)
        if not valid_selected:
            return 0
        measurement_count_before = len(self.measurements)
        self._append_pseudo_measurement_objects(valid_selected)
        if refresh:
            appended = self.measurements[measurement_count_before:]
            if not self._incremental_update_active_measurement_state_layout(appended):
                self._refresh_active_measurement_state_layout()
        return len(valid_selected)

    def _observability_pseudo_candidate_measurements(self) -> List[Measurement]:
        """Build low-weight candidate pseudo rows for weak-direction observability repair."""
        cache = getattr(self, "_observability_pseudo_candidate_cache", None)
        if cache is not None:
            return cache
        existing_keys = self._active_measurement_keys()
        candidates: List[Measurement] = []

        def add(
            device_name: str,
            value: float,
            device_type_code: int,
            device_pos: int = -1,
            meas_type_code: int = 0,
        ) -> None:
            device_type_code = int(device_type_code)
            meas_type_code = int(meas_type_code)
            device_pos = int(device_pos)
            if device_type_code <= 0 or meas_type_code <= 0 or device_pos < 0:
                self._warn_missing_device_pos("observability_candidate", device_type_code, device_name, meas_type_code)
                return
            key = self._packed_measurement_key(device_type_code, int(device_pos), meas_type_code)
            device_type = DEVICE_TYPE_NAMES.get(device_type_code, "")
            meas_type = MEAS_TYPE_NAMES.get(meas_type_code, "")
            pseudo_name = f"pseudo_obs_{meas_type.lower()}_{device_name}"
            if self._voltage_pseudo_is_covered_by_code(device_type_code, device_pos, meas_type_code):
                return
            if key < 0 or key in existing_keys:
                return
            candidates.append(
                Measurement(
                    0,
                    pseudo_name,
                    device_type,
                    device_name,
                    meas_type,
                    self.pseudo_measurement_weight_pq,
                    True,
                    float(value),
                    MEAS_STATUS_PSEUDO,
                    device_type_code=device_type_code,
                    meas_type_code=meas_type_code,
                    device_pos=device_pos,
                )
            )
            existing_keys.add(key)

        for spec in self._side_observability_pseudo_specs("ac"):
            add(
                spec.device_name,
                spec.value,
                spec.device_type_code,
                spec.device_pos,
                spec.meas_type_code,
            )
        for spec in self._side_observability_pseudo_specs("dc"):
            add(
                spec.device_name,
                spec.value,
                spec.device_type_code,
                spec.device_pos,
                spec.meas_type_code,
            )

        for spec in self._hybrid_converter_measurement_specs(source="flow"):
            add(
                spec.device_name,
                spec.value,
                spec.device_type_code,
                spec.device_pos,
                spec.meas_type_code,
            )

        self._observability_pseudo_candidate_cache = candidates
        return candidates

    def _select_weak_direction_pseudo_candidates(
        self,
        observability: ObservabilityResult,
        candidates: Sequence[Measurement],
        max_add: int,
    ) -> List[Measurement]:
        if max_add <= 0 or not candidates:
            return []
        x = self.initial_state()
        cache = self._observability_matrix_cache_for(observability, self.active_measurements, x)
        H = cache["H"] if (cache is not None and cache.get("H") is not None) else self.jacobian_sparse(x, self.active_measurements)
        direction = observability_weak_direction(H, self.n_state, observability.weak_states)
        if direction.size != self.n_state or not np.any(direction):
            return list(candidates[:max_add])
        candidate_h = None
        if cache is not None:
            candidate_cache = cache.setdefault("candidate_jacobians", {})
            signature = self._measurement_signature(candidates)
            candidate_h = candidate_cache.get(signature)
        if candidate_h is None:
            candidate_h = self.jacobian_sparse(x, candidates)
            if cache is not None:
                candidate_cache[signature] = candidate_h
        scores = np.abs(candidate_h @ direction)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if scores.size != len(candidates) or not np.any(scores > 0.0):
            return list(candidates[:max_add])
        order = np.argsort(-scores, kind="stable")
        selected = [candidates[int(pos)] for pos in order[:max_add] if scores[int(pos)] > 0.0]
        return selected or list(candidates[:max_add])

    def _side_observability_pseudo_specs(
        self,
        side: str,
    ) -> List["_HybridConverterMeasurementSpec"]:
        estimator = self._ac_sub_estimator if side == "ac" else self._dc_sub_estimator if side == "dc" else None
        if estimator is None:
            return []
        candidates = estimator._observability_pseudo_candidate_measurements()
        table = getattr(candidates, "table", None)
        if table is None:
            raise RuntimeError(f"{side.upper()} observability candidates must expose an array measurement table")
        row_count = int(table.idx.size)
        if row_count == 0:
            return []
        device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
        device_pos = np.asarray(table.device_pos, dtype=np.int64)
        meas_type_code = np.asarray(table.meas_type_code, dtype=np.int16)
        values = np.asarray(table.value, dtype=np.float64)
        if not all(array.size == row_count for array in (device_type_code, device_pos, meas_type_code, values)):
            raise RuntimeError(f"{side.upper()} observability candidate arrays have inconsistent sizes")
        names_by_code = self._measurement_name_arrays_by_type_code(np.unique(device_type_code))
        table_names = np.asarray(table.device_name, dtype=object)
        specs: List["HybridStateEstimator._HybridConverterMeasurementSpec"] = []
        for row in range(row_count):
            code = int(device_type_code[row])
            pos = int(device_pos[row])
            names = np.asarray(names_by_code.get(code, ()), dtype=object)
            if 0 <= pos < names.size:
                device_name = str(names[pos])
            elif table_names.size == row_count:
                device_name = str(table_names[row])
            else:
                device_name = ""
            specs.append(
                self._measurement_spec(
                    code,
                    pos,
                    int(meas_type_code[row]),
                    float(values[row]),
                    device_name,
                )
            )
        return specs

    def _normalize_measurements(self, measurements: Optional[Sequence[Measurement]]) -> List[Measurement]:
        if measurements is None:
            return self.active_measurements
        table = getattr(measurements, "table", None)
        if table is not None and int(np.asarray(getattr(table, "idx", np.asarray([]))).size) == len(measurements):
            return measurements
        if isinstance(measurements, list):
            return measurements
        raise RuntimeError("Hybrid SE requires table-backed measurements; Measurement object iteration is disabled.")

    def _measurement_table(self, measurements: Sequence[Measurement]):
        table = getattr(measurements, "table", None)
        if table is not None and len(table.idx) == len(measurements):
            return table
        table = _measurement_table_from_measurements(measurements)
        if isinstance(measurements, MeasurementList):
            measurements.table = table
        return table

    def _measurement_vectors(self, measurements: Sequence[Measurement]) -> Tuple[np.ndarray, np.ndarray]:
        if measurements is self.active_measurements:
            return self.active_z, self.active_weight
        table = self._measurement_table(measurements)
        return np.asarray(table.value, dtype=np.float64), np.asarray(table.weight, dtype=np.float64)

    @staticmethod
    def _measurement_signature(measurements: Sequence[Measurement]) -> Tuple[Tuple[int, int, int, float, float, bool], ...]:
        return tuple(
            (
                int(getattr(meas, "device_type_code", 0)),
                int(getattr(meas, "device_pos", -1)),
                int(getattr(meas, "meas_type_code", 0)),
                float(meas.value),
                float(meas.weight),
                bool(meas.valid),
            )
            for meas in measurements
        )

    def _cache_observability_matrix(
        self,
        result: ObservabilityResult,
        x: np.ndarray,
        measurements: Sequence[Measurement],
        H,
    ) -> None:
        self._observability_matrix_cache = {
            "result": result,
            "measurements": measurements,
            "x": np.asarray(x, dtype=np.float64).copy(),
            "H": H,
            "normal_pattern": None,
            "candidate_jacobians": {},
        }

    @staticmethod
    def _lookup_node_pos_by_idx(node_idx: int, ids: np.ndarray, pos: np.ndarray) -> int:
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.int64)
        if ids.size == 0 or pos.size == 0:
            return -1
        loc = int(np.searchsorted(ids, int(node_idx)))
        if loc >= ids.size or int(ids[loc]) != int(node_idx):
            return -1
        value = int(pos[loc])
        return value if value >= 0 else -1

    @staticmethod
    def _lookup_node_pos_array_by_idx(node_idx: np.ndarray, ids: np.ndarray, pos: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.full(nodes.size, -1, dtype=np.int64)
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.int64)
        if nodes.size == 0 or ids.size == 0 or pos.size == 0:
            return out
        loc = np.searchsorted(ids, nodes)
        in_range = loc < ids.size
        if np.any(in_range):
            rows = np.flatnonzero(in_range)
            matched = ids[loc[rows].astype(np.intp, copy=False)] == nodes[rows]
            if np.any(matched):
                matched_rows = rows[matched]
                values = pos[loc[matched_rows].astype(np.intp, copy=False)]
                valid = values >= 0
                out[matched_rows[valid]] = values[valid]
        return out

    def _ac_node_pos_for_idx(self, node_idx: int) -> int:
        ac = self._ac_sub_estimator
        if ac is None:
            return -1
        return self._lookup_node_pos_by_idx(
            int(node_idx),
            getattr(ac, "_ac_node_id_lookup_ids", np.asarray([], dtype=np.int64)),
            getattr(ac, "_ac_node_id_lookup_pos", np.asarray([], dtype=np.int64)),
        )

    def _ac_node_pos_for_idx_array(self, node_idx: np.ndarray) -> np.ndarray:
        ac = self._ac_sub_estimator
        if ac is None:
            return np.full(np.asarray(node_idx, dtype=np.int64).size, -1, dtype=np.int64)
        return self._lookup_node_pos_array_by_idx(
            node_idx,
            getattr(ac, "_ac_node_id_lookup_ids", np.asarray([], dtype=np.int64)),
            getattr(ac, "_ac_node_id_lookup_pos", np.asarray([], dtype=np.int64)),
        )

    @staticmethod
    def _measurement_kind_code_lookup(kind_by_code: Dict[int, int]) -> np.ndarray:
        if not kind_by_code:
            return np.asarray([], dtype=np.int16)
        valid_codes = [int(code) for code in kind_by_code if int(code) >= 0]
        if not valid_codes:
            return np.asarray([], dtype=np.int16)
        lookup = np.empty(max(valid_codes) + 1, dtype=np.int16)
        lookup.fill(-1)
        for code, kind in kind_by_code.items():
            code = int(code)
            if code >= 0:
                lookup[code] = int(kind)
        return lookup

    def _dc_node_pos_for_idx(self, node_idx: int) -> int:
        dc = self._dc_sub_estimator
        if dc is None:
            return -1
        return self._lookup_node_pos_by_idx(
            int(node_idx),
            getattr(dc, "_node_idx_lookup_ids", np.asarray([], dtype=np.int64)),
            getattr(dc, "_node_idx_lookup_pos", np.asarray([], dtype=np.int64)),
        )

    def _dc_node_pos_for_idx_array(self, node_idx: np.ndarray) -> np.ndarray:
        dc = self._dc_sub_estimator
        if dc is None:
            return np.full(np.asarray(node_idx, dtype=np.int64).size, -1, dtype=np.int64)
        return self._lookup_node_pos_array_by_idx(
            node_idx,
            getattr(dc, "_node_idx_lookup_ids", np.asarray([], dtype=np.int64)),
            getattr(dc, "_node_idx_lookup_pos", np.asarray([], dtype=np.int64)),
        )

    def _ac_voltage_col_for_node(self, node_idx: int) -> int:
        ac = self._ac_sub_estimator
        pos = self._ac_node_pos_for_idx(int(node_idx))
        if ac is None or pos < 0:
            return -1
        col = int(ac.voltage_col[pos])
        return col if col >= 0 else -1

    def _ac_voltage_cols_for_nodes(self, node_idx: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.full(nodes.size, -1, dtype=np.int32)
        ac = self._ac_sub_estimator
        if ac is None or nodes.size == 0:
            return out
        pos = self._ac_node_pos_for_idx_array(nodes)
        voltage_col = np.asarray(getattr(ac, "voltage_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
        rows = np.flatnonzero((pos >= 0) & (pos < voltage_col.size))
        if rows.size:
            cols = voltage_col[pos[rows].astype(np.intp, copy=False)]
            valid = cols >= 0
            out[rows[valid]] = cols[valid]
        return out

    def _ac_voltage_defaults_for_nodes(self, node_idx: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.ones(nodes.size, dtype=np.float64)
        ac = self._ac_sub_estimator
        if ac is None or nodes.size == 0:
            return out
        pos = self._ac_node_pos_for_idx_array(nodes)
        valid_pos = pos >= 0
        file_voltage = getattr(ac, "file_voltage", None)
        if file_voltage is not None:
            voltage = np.asarray(file_voltage, dtype=np.float64)
            rows = np.flatnonzero(valid_pos & (pos < voltage.size))
            if rows.size:
                values = voltage[pos[rows].astype(np.intp, copy=False)]
                out[rows] = np.where(values != 0.0, values, 1.0)
        self._apply_reference_voltages(pos, getattr(ac, "ref_voltages", {}), out)
        invalid_rows = np.flatnonzero(~valid_pos)
        node_dict = getattr(getattr(self.network, "ac", None), "node_dict", {})
        for row in invalid_rows:
            node = node_dict.get(int(nodes[row]))
            out[row] = float(getattr(node, "voltage", 1.0) or 1.0)
        return out

    @staticmethod
    def _apply_reference_voltages(pos: np.ndarray, references, out: np.ndarray) -> None:
        """Apply reference overrides in one batch, without one scan per reference."""
        if not references or pos.size == 0:
            return
        reference_pos = np.fromiter(references, dtype=np.int64, count=len(references))
        values = np.fromiter(references.values(), dtype=np.float64, count=len(references))
        order = np.argsort(reference_pos)
        reference_pos = reference_pos[order]
        loc = np.searchsorted(reference_pos, pos)
        rows = np.flatnonzero((pos >= 0) & (loc < reference_pos.size))
        matched = reference_pos[loc[rows]] == pos[rows]
        rows = rows[matched]
        out[rows] = values[order[loc[rows]]]

    def _dc_voltage_defaults_for_nodes(self, node_idx: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.ones(nodes.size, dtype=np.float64)
        dc = self._dc_sub_estimator
        if dc is None or nodes.size == 0:
            return out
        pos = self._dc_node_pos_for_idx_array(nodes)
        valid_pos = pos >= 0
        node_voltage = getattr(dc, "_node_voltage_by_pos", None)
        if node_voltage is not None:
            voltage = np.asarray(node_voltage, dtype=np.float64)
            rows = np.flatnonzero(valid_pos & (pos < voltage.size))
            if rows.size:
                values = voltage[pos[rows].astype(np.intp, copy=False)]
                out[rows] = np.where(values != 0.0, values, 1.0)
        self._apply_reference_voltages(pos, getattr(dc, "ref_voltages", {}), out)
        invalid_rows = np.flatnonzero(~valid_pos)
        if invalid_rows.size:
            node_dict = getattr(getattr(self.network, "dc", None), "node_dict", {})
            for row in invalid_rows:
                node = node_dict.get(int(nodes[row]))
                out[row] = float(getattr(node, "voltage", 1.0) or 1.0)
        return out

    def _dc_voltage_col_for_node(self, node_idx: int) -> int:
        dc = self._dc_sub_estimator
        pos = self._dc_node_pos_for_idx(int(node_idx))
        if dc is None or pos < 0:
            return -1
        col = int(dc.voltage_col[pos])
        return self.dc_state_start + col if col >= 0 else -1

    def _dc_voltage_cols_for_nodes(self, node_idx: np.ndarray) -> np.ndarray:
        nodes = np.asarray(node_idx, dtype=np.int64)
        out = np.full(nodes.size, -1, dtype=np.int32)
        dc = self._dc_sub_estimator
        if dc is None or nodes.size == 0:
            return out
        pos = self._dc_node_pos_for_idx_array(nodes)
        voltage_col = np.asarray(getattr(dc, "voltage_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
        rows = np.flatnonzero((pos >= 0) & (pos < voltage_col.size))
        if rows.size:
            cols = voltage_col[pos[rows].astype(np.intp, copy=False)]
            valid = cols >= 0
            out[rows[valid]] = (self.dc_state_start + cols[valid]).astype(np.int32, copy=False)
        return out

    def _evaluate_hybrid_measurements(
        self,
        values: np.ndarray,
        ac_x: np.ndarray,
        dc_x: np.ndarray,
        hybrid_x: np.ndarray,
        plan: "HybridStateEstimator._HybridMeasurementPlan",
    ) -> None:
        min_v = self.min_current_voltage
        v_floor = float(self.voltage_floor)

        def _gather_voltage(x: np.ndarray, bucket) -> np.ndarray:
            out = bucket.v_default.copy()
            if bucket.v_any_x:
                out[bucket.v_use_x] = np.maximum(x[bucket.v_x_index], v_floor)
            return out

        # DCAC identity codes (1 P_DC, 2 P_AC, 3 Q_AC).
        for bucket in (plan.dcac_p_dc, plan.dcac_p_ac, plan.dcac_q_ac):
            if bucket.rows.size:
                values[bucket.rows] = hybrid_x[bucket.hx_p]

        # DCAC voltage-only codes (4 V_DC, 6 V_AC).
        for bucket, source_x in (
            (plan.dcac_v_dc, dc_x),
            (plan.dcac_v_ac, ac_x),
        ):
            if bucket.rows.size:
                values[bucket.rows] = _gather_voltage(source_x, bucket)

        # DCAC code 5 — I_DC = P_DC / V_DC.
        bucket = plan.dcac_i_dc
        if bucket.rows.size:
            p_dc_k = hybrid_x[bucket.hx_p]
            v_dc_k = _gather_voltage(dc_x, bucket)
            out = np.zeros(bucket.rows.size, dtype=np.float64)
            np.divide(p_dc_k, v_dc_k, out=out, where=np.abs(v_dc_k) > min_v)
            values[bucket.rows] = out

        # DCAC code 7 — I_AC = hypot(P_AC, Q_AC) / V_AC.
        bucket = plan.dcac_i_ac
        if bucket.rows.size:
            p_ac_k = hybrid_x[bucket.hx_p]
            q_ac_k = hybrid_x[bucket.hx_q]
            v_ac_k = _gather_voltage(ac_x, bucket)
            out = np.zeros(bucket.rows.size, dtype=np.float64)
            np.divide(np.hypot(p_ac_k, q_ac_k), v_ac_k, out=out, where=np.abs(v_ac_k) > min_v)
            values[bucket.rows] = out

        # DCAC code 8 — converter active-power loss balance equation.
        lb = plan.dcac_loss
        if lb.rows.size:
            p_dc_k = hybrid_x[lb.hx_p_dc]
            p_ac_k = hybrid_x[lb.hx_p_ac]
            q_ac_k = hybrid_x[lb.hx_q_ac]
            vd = lb.dc_v_default.copy()
            if lb.dc_v_any_x:
                vd[lb.dc_v_use_x] = np.maximum(dc_x[lb.dc_v_x_index], v_floor)
            va = lb.ac_v_default.copy()
            if lb.ac_v_any_x:
                va[lb.ac_v_use_x] = np.maximum(ac_x[lb.ac_v_x_index], v_floor)
            vd2 = vd * vd
            va2 = va * va
            values[lb.rows] = (
                vd2 * va2 * (p_dc_k + p_ac_k)
                - lb.r1 * p_dc_k * p_dc_k * va2
                - lb.r2 * (p_ac_k * p_ac_k + q_ac_k * q_ac_k) * vd2
            )

        # 换流器耦合零注入母线精确 KCL 叠加（使用 np.add.at 精确支持多换流器并联同一母线）
        for c_bal_b in (plan.coupled_ac_p_bal, plan.coupled_ac_q_bal):
            if c_bal_b is not None and c_bal_b.rows.size:
                np.add.at(values, c_bal_b.rows, hybrid_x[c_bal_b.hx_p])
        c_dc_b = plan.coupled_dc_i_bal
        if c_dc_b is not None and c_dc_b.rows.size:
            p_dc_b = hybrid_x[c_dc_b.hx_p]
            v_dc_b = _gather_voltage(dc_x, c_dc_b)
            i_dc_b = np.zeros(c_dc_b.rows.size, dtype=np.float64)
            np.divide(p_dc_b, v_dc_b, out=i_dc_b, where=np.abs(v_dc_b) > min_v)
            np.add.at(values, c_dc_b.rows, i_dc_b)

    def evaluate(
        self,
        x: np.ndarray,
        measurement_plan_tables=None,
        *,
        out: Optional[np.ndarray] = None,
        measurements: Optional[object] = None,
    ) -> np.ndarray:
        # Keep the AC/DC legacy plan keyword and the common measurements
        # keyword interchangeable.  Rejecting both avoids silently evaluating
        # one plan while the caller believes the other was selected.
        if measurements is not None:
            if measurement_plan_tables is not None:
                raise TypeError("Pass either measurements or measurement_plan_tables, not both")
            measurement_plan_tables = measurements
        measurements = measurement_plan_tables
        delegate = self._delegate()
        if delegate is not None:
            return delegate.evaluate(x, measurements, out=out)
        measurements = self._normalize_measurements(measurements)
        ac_x, dc_x, hybrid_x = self._split_state(x)
        n_meas = len(measurements)
        if out is None:
            values = np.zeros(n_meas, dtype=np.float64)
        else:
            values = out
            values.fill(0.0)
        blocks = self._measurement_blocks_for(measurements)
        ac_block = blocks["ac"]
        dc_block = blocks["dc"]
        if ac_block.measurements and self._ac_sub_estimator is not None:
            values[ac_block.rows] = self._ac_sub_estimator.evaluate(
                ac_x,
                self._sub_measurement_runtime_input(ac_block),
            )
        if dc_block.measurements and self._dc_sub_estimator is not None:
            values[dc_block.rows] = self._dc_sub_estimator.evaluate(
                dc_x,
                self._sub_measurement_runtime_input(dc_block),
            )
        self._evaluate_hybrid_measurements(
            values,
            ac_x,
            dc_x,
            hybrid_x,
            self._hybrid_measurement_plan_for(measurements, blocks),
        )
        return values

    def _jacobian_sparse_work(self, x: np.ndarray, measurements: Optional[object] = None):
        delegate = self._delegate()
        if delegate is not None:
            return delegate._jacobian_sparse_work(x, measurements)
        measurements = self._normalize_measurements(measurements)
        ac_x, dc_x, hybrid_x = self._split_state(x)
        shape = (len(measurements), self.n_state)
        is_active = measurements is self.active_measurements
        H = self._jacobian_builder if is_active else SparseJacobianBuilder(shape)
        if is_active and getattr(H, "shape", None) != shape:
            H = SparseJacobianBuilder(shape)
            H._assume_fixed_pattern = True
            self._jacobian_builder = H
        H.reset()
        if is_active:
            obs_cache = self._observability_matrix_cache
            if obs_cache is not None and obs_cache.get("H") is getattr(H, "_cached_csr_matrix", None):
                obs_cache["H"] = None
        blocks = self._measurement_blocks_for(measurements)
        self._append_sub_jacobian(H, self._ac_sub_estimator, ac_x, blocks["ac"], 0, "ac" if is_active else None)
        self._append_sub_jacobian(H, self._dc_sub_estimator, dc_x, blocks["dc"], self.dc_state_start, "dc" if is_active else None)
        self._append_hybrid_jacobian_plan(
            H,
            ac_x,
            dc_x,
            hybrid_x,
            self._hybrid_measurement_plan_for(measurements, blocks),
        )
        return H.to_csr()

    def _append_sub_jacobian(
        self,
        target,
        estimator,
        sub_x: np.ndarray,
        block: "HybridStateEstimator._MeasurementSideBlock",
        col_offset: int,
        cache_key: Optional[str] = None,
    ) -> None:
        """Stamp the sub-estimator's CSR jacobian into ``target``.

        When ``cache_key`` is provided (i.e. the parent is operating on its
        active measurements), the remapped row/column index arrays are cached
        after the first call. Subsequent calls skip the CSR→COO conversion,
        the row gather via ``block.rows[csr_rows]`` and the column offset
        arithmetic — only the freshly-computed ``sub_csr.data`` is stamped.

        Cache invalidation is driven by ``_refresh_active_measurement_state_layout``
        and friends, which reset ``self._sub_jacobian_stamp_cache`` whenever the
        active partition changes. We additionally guard against unexpected
        pattern shifts by checking the child CSR structure on every reuse.
        """
        if estimator is None or len(block.measurements) == 0:
            return
        # The child estimator installs a fixed-pattern SparseJacobianBuilder
        # for this delegated measurement block. Keep that mode enabled: after
        # the first iteration the child refreshes only CSR data while retaining
        # its symbolic sparse structure. Forcing dynamic mode here rebuilt the
        # COO/CSR pattern on every Hybrid WLS iteration.
        sub_csr = estimator._jacobian_sparse_work(sub_x, self._sub_measurement_runtime_input(block))
        if sub_csr.nnz == 0:
            return
        cache_store = self._sub_jacobian_stamp_cache if cache_key is not None else None
        cached = cache_store.get(cache_key) if cache_store is not None else None
        if cached is not None and self._sub_jacobian_pattern_matches(cached, sub_csr, block.rows, col_offset):
            # Valid CSR columns and the checked stamp already guarantee the
            # fixed chunk has no negative/masked indices. Refresh values only.
            if not target._try_append_fixed_data_chunk(sub_csr.data):
                target.add_many(cached["parent_rows"], cached["parent_cols"], sub_csr.data)
            return

        # Cold path: derive row indices from indptr without going through tocoo().
        indptr = np.asarray(sub_csr.indptr)
        indices = np.asarray(sub_csr.indices)
        sub_rows = np.repeat(
            np.arange(sub_csr.shape[0], dtype=np.int64),
            np.diff(indptr).astype(np.int64, copy=False),
        )
        parent_rows = block.rows[sub_rows].astype(np.int32, copy=False)
        parent_cols = (indices.astype(np.int32, copy=False) + np.int32(col_offset))
        # 冻结子雅可比静态坐标索引为只读，使 SparseJacobianBuilder.add_many 走 O(1) 身份短路
        if parent_rows.base is None or parent_rows.flags.owndata:
            parent_rows.flags.writeable = False
        else:
            parent_rows = parent_rows.copy()
            parent_rows.flags.writeable = False
        if parent_cols.base is None or parent_cols.flags.owndata:
            parent_cols.flags.writeable = False
        else:
            parent_cols = parent_cols.copy()
            parent_cols.flags.writeable = False
        target.add_many(parent_rows, parent_cols, sub_csr.data)
        if cache_store is not None:
            cache_store[cache_key] = {
                "parent_rows": parent_rows,
                "parent_cols": parent_cols,
                "nnz": int(sub_csr.nnz),
                "shape": tuple(int(item) for item in sub_csr.shape),
                "indptr": sub_csr.indptr,
                "indices": sub_csr.indices,
                "col_offset": int(col_offset),
                "block_rows": block.rows,
            }

    @staticmethod
    def _sub_jacobian_pattern_matches(
        cached: Dict[str, object],
        sub_csr,
        block_rows: Optional[np.ndarray] = None,
        col_offset: Optional[int] = None,
    ) -> bool:
        """Return whether a cached child-to-parent stamp is still valid."""
        if int(cached.get("nnz", -1)) != int(sub_csr.nnz):
            return False
        if tuple(cached.get("shape", ())) != tuple(int(item) for item in sub_csr.shape):
            return False
        if col_offset is not None and int(cached.get("col_offset", -1)) != int(col_offset):
            return False
        if block_rows is not None:
            cached_rows = cached.get("block_rows")
            if cached_rows is not block_rows and (
                cached_rows is None or not np.array_equal(cached_rows, block_rows)
            ):
                return False
        cached_indptr = cached.get("indptr")
        cached_indices = cached.get("indices")
        if cached_indptr is sub_csr.indptr and cached_indices is sub_csr.indices:
            return True
        return bool(
            cached_indptr is not None
            and cached_indices is not None
            and np.array_equal(cached_indptr, sub_csr.indptr)
            and np.array_equal(cached_indices, sub_csr.indices)
        )

    def _append_hybrid_jacobian_plan(
        self,
        target,
        ac_x: np.ndarray,
        dc_x: np.ndarray,
        hybrid_x: np.ndarray,
        plan: "HybridStateEstimator._HybridMeasurementPlan",
    ) -> None:
        min_v = self.min_current_voltage
        v_floor = float(self.voltage_floor)

        def _gather_voltage_and_active(x: np.ndarray, bucket) -> Tuple[np.ndarray, np.ndarray]:
            out = bucket.v_default.copy()
            v_active = np.zeros(out.size, dtype=bool)
            if bucket.v_any_x:
                raw_v = x[bucket.v_x_index]
                out[bucket.v_use_x] = np.maximum(raw_v, v_floor)
                v_active[bucket.v_use_x] = raw_v >= v_floor
            return out, v_active

        def _stamp_identity_power(bucket) -> None:
            """Identity derivative: 1.0 at jcol_p for every row."""
            if bucket.rows.size:
                target.add_many(
                    bucket.rows,
                    bucket.jcol_p,
                    np.ones(bucket.rows.size, dtype=np.float64),
                )

        def _stamp_identity_voltage(bucket, x_for_v) -> None:
            """Identity derivative: 1.0 at v_jcol where v_use_x and not clamped by voltage_floor."""
            if bucket.rows.size and bucket.v_any_x:
                raw_v = x_for_v[bucket.v_x_index]
                dv = np.where(raw_v >= v_floor, 1.0, 0.0)
                target.add_many(
                    bucket.rows_v,
                    bucket.v_jcol_v,
                    dv,
                )

        def _stamp_current_dc(bucket, x_for_v) -> None:
            """I_DC = p_dc / v_dc. Keep fixed sparse pattern across iterations."""
            if not bucket.rows.size:
                return
            p_dc_k = hybrid_x[bucket.hx_p]
            v_dc_k, v_act = _gather_voltage_and_active(x_for_v, bucket)
            valid = np.abs(v_dc_k) > min_v
            inv_v = np.zeros(bucket.rows.size, dtype=np.float64)
            np.divide(1.0, v_dc_k, out=inv_v, where=valid)
            target.add_many(bucket.rows, bucket.jcol_p, inv_v)
            if bucket.v_any_x:
                vm = bucket.v_use_x
                v_sel = v_dc_k[vm]
                val_vm = valid[vm] & v_act[vm]
                di_dv = np.zeros(v_sel.size, dtype=np.float64)
                np.divide(-p_dc_k[vm], v_sel * v_sel, out=di_dv, where=val_vm)
                target.add_many(bucket.rows_v, bucket.v_jcol_v, di_dv)

        def _stamp_current_ac(bucket, x_for_v) -> None:
            """I = hypot(p, q) / v. Keep fixed sparse pattern across iterations."""
            if not bucket.rows.size:
                return
            p_k = hybrid_x[bucket.hx_p]
            q_k = hybrid_x[bucket.hx_q]
            v_k, v_act = _gather_voltage_and_active(x_for_v, bucket)
            s_k = np.hypot(p_k, q_k)
            s_smooth = np.hypot(s_k, 1e-7)
            valid = (np.abs(v_k) > min_v) & (s_k > 1e-14)
            s_v = s_smooth * v_k
            dp = np.zeros(bucket.rows.size, dtype=np.float64)
            dq = np.zeros(bucket.rows.size, dtype=np.float64)
            np.divide(p_k, s_v, out=dp, where=valid)
            np.divide(q_k, s_v, out=dq, where=valid)
            target.add_many(bucket.rows, bucket.jcol_p, dp)
            target.add_many(bucket.rows, bucket.jcol_q, dq)
            if bucket.v_any_x:
                vm = bucket.v_use_x
                v_sel = v_k[vm]
                val_vm = valid[vm] & v_act[vm]
                di_dv = np.zeros(v_sel.size, dtype=np.float64)
                np.divide(-s_k[vm], v_sel * v_sel, out=di_dv, where=val_vm)
                target.add_many(bucket.rows_v, bucket.v_jcol_v, di_dv)

        # DCAC linear codes (1/2/3 — identity on power state; 4/6 — identity on voltage state).
        _stamp_identity_power(plan.dcac_p_dc)
        _stamp_identity_power(plan.dcac_p_ac)
        _stamp_identity_power(plan.dcac_q_ac)
        _stamp_identity_voltage(plan.dcac_v_dc, dc_x)
        _stamp_identity_voltage(plan.dcac_v_ac, ac_x)
        # DCAC nonlinear codes.
        _stamp_current_dc(plan.dcac_i_dc, dc_x)
        _stamp_current_ac(plan.dcac_i_ac, ac_x)
        lb = plan.dcac_loss
        if lb.rows.size:
            p_dc_k = hybrid_x[lb.hx_p_dc]
            p_ac_k = hybrid_x[lb.hx_p_ac]
            q_ac_k = hybrid_x[lb.hx_q_ac]
            vd = lb.dc_v_default.copy()
            vd_act = np.zeros(vd.size, dtype=bool)
            if lb.dc_v_any_x:
                raw_vd = dc_x[lb.dc_v_x_index]
                vd[lb.dc_v_use_x] = np.maximum(raw_vd, v_floor)
                vd_act[lb.dc_v_use_x] = raw_vd >= v_floor
            va = lb.ac_v_default.copy()
            va_act = np.zeros(va.size, dtype=bool)
            if lb.ac_v_any_x:
                raw_va = ac_x[lb.ac_v_x_index]
                va[lb.ac_v_use_x] = np.maximum(raw_va, v_floor)
                va_act[lb.ac_v_use_x] = raw_va >= v_floor
            vd2 = vd * vd
            va2 = va * va
            target.add_many(lb.rows, lb.jcol_p_dc, va2 * (vd2 - 2.0 * lb.r1 * p_dc_k))
            target.add_many(lb.rows, lb.jcol_p_ac, vd2 * (va2 - 2.0 * lb.r2 * p_ac_k))
            target.add_many(lb.rows, lb.jcol_q_ac, -2.0 * lb.r2 * q_ac_k * vd2)
            if lb.dc_v_any_x:
                m_dc = lb.dc_v_use_x
                dh_dvd = np.where(
                    vd_act[m_dc],
                    2.0 * vd[m_dc] * (
                        va2[m_dc] * (p_dc_k[m_dc] + p_ac_k[m_dc])
                        - lb.r2[m_dc] * (p_ac_k[m_dc] * p_ac_k[m_dc] + q_ac_k[m_dc] * q_ac_k[m_dc])
                    ),
                    0.0,
                )
                target.add_many(lb.rows_dc, lb.dc_v_jcol_v, dh_dvd)
            if lb.ac_v_any_x:
                m_ac = lb.ac_v_use_x
                dh_dva = np.where(
                    va_act[m_ac],
                    2.0 * va[m_ac] * (
                        vd2[m_ac] * (p_dc_k[m_ac] + p_ac_k[m_ac])
                        - lb.r1[m_ac] * p_dc_k[m_ac] * p_dc_k[m_ac]
                    ),
                    0.0,
                )
                target.add_many(lb.rows_ac, lb.ac_v_jcol_v, dh_dva)

        # 换流器耦合零注入母线精确 KCL 解析雅可比叠加（AC: +1 on P_ac/Q_ac，DC: +1/V_dc on P_dc, -P_dc/V_dc^2 on V_dc）
        if plan.coupled_ac_p_bal is not None and plan.coupled_ac_p_bal.rows.size:
            _stamp_identity_power(plan.coupled_ac_p_bal)
        if plan.coupled_ac_q_bal is not None and plan.coupled_ac_q_bal.rows.size:
            _stamp_identity_power(plan.coupled_ac_q_bal)
        if plan.coupled_dc_i_bal is not None and plan.coupled_dc_i_bal.rows.size:
            _stamp_current_dc(plan.coupled_dc_i_bal, dc_x)

    def observability_analysis(
        self,
        x: Optional[np.ndarray] = None,
        measurements: Optional[object] = None,
        H: Optional[np.ndarray] = None,
        normal_matrix: Optional[np.ndarray] = None,
        normal_factor_diag: Optional[np.ndarray] = None,
    ) -> ObservabilityResult:
        if self.fluid_estimators and measurements is None and normal_matrix is None and normal_factor_diag is None:
            return self._multi_energy_observability_analysis(x=x, H=H)
        delegate = self._delegate()
        if delegate is not None:
            return delegate.observability_analysis(x, measurements, H, normal_matrix, normal_factor_diag)
        default_active_request = (
            x is None
            and measurements is None
            and H is None
            and normal_matrix is None
            and normal_factor_diag is None
        )
        if (
            default_active_request
            and self._initial_observability_cache is not None
        ):
            return self._initial_observability_cache
        measurements = self._normalize_measurements(measurements)
        external_H = H is not None
        x = self.initial_state() if x is None else x
        cache_x = x
        H = self.jacobian_sparse(x, measurements) if H is None else H
        if matrix_is_empty(H):
            is_obs_empty = int(self.n_state) == 0
            result = ObservabilityResult(is_obs_empty, 0, self.n_state, 0, self.n_state, np.array([]), [])
            if default_active_request:
                self._initial_observability_cache = result
            return result
        known_sr_hyb: Optional[int] = None
        if (
            normal_matrix is None
            and normal_factor_diag is None
            and is_sparse_matrix(H)
            and int(H.shape[0]) >= int(self.n_state)
        ):
            structural_rank = sparse_structural_rank(observability_rank_rows(H))
            # 平启动交流 |I|=0 / |S|=0 或 DCAC 换流器 |I_AC|=0 / |I_DC|=0 导致假性零行时，
            # 对 AC 与换流器状态块做微小非零确定性探测复核结构秩
            if structural_rank < self.n_state and not external_H:
                blks_obs = self._measurement_blocks_for(measurements)
                ac_sub_obs = self._ac_sub_estimator
                has_ac_cur_obs = False
                if ac_sub_obs is not None and int(self.ac_n_state) > 0:
                    ac_blk_obs = blks_obs["ac"]
                    if len(ac_blk_obs.measurements) > 0:
                        ac_pt_obs = ac_sub_obs._measurement_plan_tables_for(
                            self._sub_measurement_runtime_input(ac_blk_obs)
                        )
                        has_ac_cur_obs = bool(ac_sub_obs._has_active_ac_current_measurements(ac_pt_obs))
                has_hyb_cur_obs = False
                hyb_blk_obs = blks_obs.get("hybrid")
                if hyb_blk_obs is not None and len(hyb_blk_obs.measurements) > 0:
                    hyb_tbl_o = getattr(hyb_blk_obs.measurements, "table", None)
                    if hyb_tbl_o is not None and getattr(hyb_tbl_o, "meas_type_code", None) is not None:
                        mt_hyb_o = np.asarray(hyb_tbl_o.meas_type_code, dtype=np.int16)
                        has_hyb_cur_obs = bool(np.any((mt_hyb_o == MEAS_TYPE_I_AC) | (mt_hyb_o == MEAS_TYPE_I_DC)))
                    else:
                        has_hyb_cur_obs = any(
                            str(getattr(m, "meas_type", "")).upper() in ("I_AC", "I_DC")
                            for m in hyb_blk_obs.measurements
                        )
                if has_ac_cur_obs or has_hyb_cur_obs:
                    H_orig_hyb_obs = clone_csr_data_shallow(H)
                    x_probe = x.copy()
                    if has_ac_cur_obs and ac_sub_obs is not None and int(self.ac_n_state) > 0:
                        x_probe[: self.ac_n_state] = ac_sub_obs._perturbed_observability_probe_state(
                            x[: self.ac_n_state]
                        )
                    if has_hyb_cur_obs and int(self.hybrid_state_start) < int(self.n_state):
                        n_hs = int(self.n_state) - int(self.hybrid_state_start)
                        hs_idx = np.arange(n_hs, dtype=np.float64)
                        x_probe[self.hybrid_state_start :] = x_probe[self.hybrid_state_start :] + 1.0e-3 * (
                            1.0 + 0.1 * ((hs_idx % 7.0) - 3.0)
                        )
                    H_probe = self.jacobian_sparse(x_probe, measurements)
                    probe_rank = sparse_structural_rank(observability_rank_rows(H_probe)) if is_sparse_matrix(H_probe) else 0
                    if probe_rank > structural_rank:
                        H = clone_csr_data_shallow(H_probe)
                        cache_x = x_probe
                        structural_rank = probe_rank
                    else:
                        H = H_orig_hyb_obs
            known_sr_hyb = int(structural_rank)

        rank_H = observability_rank_rows(H)
        if known_sr_hyb is None and rank_H.shape[0] < H.shape[0]:
            known_sr_hyb = sparse_structural_rank(rank_H)
        rank, deficiency, s, weak_states = observability_rank_details(
            rank_H,
            self.n_state,
            normal_matrix=normal_matrix,
            normal_factor_diag=normal_factor_diag,
            known_structural_rank=known_sr_hyb,
        )
        src_tbl_hy = getattr(measurements, "table", None)
        ps_hint_hy = int(self.targeted_observability_pseudo_count) if default_active_request else None
        result = enrich_observability_transparency(
            ObservabilityResult(
                observable=rank == self.n_state,
                rank=rank,
                state_count=self.n_state,
                measurement_count=len(measurements),
                deficiency=max(0, deficiency),
                singular_values=s,
                weak_states=weak_states,
                numeric_deficiency=max(0, deficiency),
            ),
            measurement_table=src_tbl_hy,
            pseudo_count=ps_hint_hy,
            pseudo_quota_max=self._effective_pseudo_quota_max(),
        )
        self._cache_observability_matrix(result, cache_x, measurements, H)
        if default_active_request:
            self._initial_observability_cache = result
        return result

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
        if not self._prepared:
            self.prepare()
        if not self._prepare_active_measurements and measurements is None:
            self.finalize_prepare(prepare_active_measurements=True)
        if self.fluid_estimators and measurements is None:
            return self._estimate_multi_energy(
                x0=x0,
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                observability=observability,
                _hint_lm_damping=_hint_lm_damping,
                _max_iter_cap=_max_iter_cap,
                _skip_terminal_alm=_skip_terminal_alm,
                _allow_curvature_stall_handoff=_allow_curvature_stall_handoff,
            )
        solve_profile_start = time.perf_counter() if self.profile_enabled else None
        delegate = self._delegate()
        if delegate is not None:
            array_only_result = bool(self._array_only_estimate_result)
            previous_delegate_array_only = bool(getattr(delegate, "_array_only_estimate_result", False))
            delegate._array_only_estimate_result = array_only_result
            try:
                try:
                    result = delegate.estimate(
                        measurements,
                        x0,
                        verbose=verbose,
                        final_diagnostics=final_diagnostics,
                        observability=observability,
                        _defer_observability=_defer_observability,
                        _weight_override=_weight_override,
                        _value_override=_value_override,
                        _shared_aat_solver=_shared_aat_solver,
                        _shared_aat_plan=_shared_aat_plan,
                        _woodbury_removed_rows=_woodbury_removed_rows,
                        _woodbury_prev_weights=_woodbury_prev_weights,
                        _woodbury_prev_H=_woodbury_prev_H,
                        _coarse_bad_data_threshold=_coarse_bad_data_threshold,
                        _defer_factor_refresh=_defer_factor_refresh,
                        _woodbury_u_cache=_woodbury_u_cache,
                        _hint_lm_damping=_hint_lm_damping,
                        _skip_terminal_alm=_skip_terminal_alm,
                        _max_iter_cap=_max_iter_cap,
                        _allow_curvature_stall_handoff=_allow_curvature_stall_handoff,
                        _allow_bdr_coarse_stop=_allow_bdr_coarse_stop,
                    )
                except TypeError as exc:
                    if "unexpected keyword argument" not in str(exc):
                        raise
                    try:
                        result = delegate.estimate(
                            measurements,
                            x0,
                            verbose=verbose,
                            final_diagnostics=final_diagnostics,
                            observability=observability,
                        )
                    except TypeError as exc2:
                        if "final_diagnostics" not in str(exc2):
                            raise
                        result = delegate.estimate(
                            measurements,
                            x0,
                            verbose=verbose,
                            observability=observability,
                        )
            finally:
                delegate._array_only_estimate_result = previous_delegate_array_only
            if array_only_result:
                result.measurements = []
            if solve_profile_start is not None:
                self._record_profile_time("solve.total", time.perf_counter() - solve_profile_start)
            return result
        measurements = self._normalize_measurements(measurements)
        n_meas = len(measurements)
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
            if measurements is self.active_measurements and x0 is None and _weight_override is None:
                observability = self.observability_analysis()
            else:
                observability = self.observability_analysis(x, measurements)
            if start is not None:
                self._record_profile_time("solve.observability", time.perf_counter() - start)
        observability_cache = (
            self._observability_matrix_cache_for(observability, measurements, x)
            if _weight_override is None
            else None
        )
        cached_initial_H = observability_cache.get("H") if observability_cache is not None else None
        z, weight = self._measurement_vectors(measurements)
        if _value_override is not None:
            z = np.asarray(_value_override, dtype=np.float64)
        weight_masked = _weight_override is not None
        if weight_masked:
            weight = np.asarray(_weight_override, dtype=np.float64)
        active_measurement_run = measurements is self.active_measurements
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
        weighted_residual = None if weights_are_uniform else np.empty_like(weight)
        normal_solver = NormalEquationSolver(assume_fixed_pattern=active_measurement_run)
        normal_pattern = self._active_normal_pattern if active_measurement_run else None
        if observability_cache is not None and observability_cache.get("normal_pattern") is not None:
            normal_pattern = observability_cache["normal_pattern"]
        use_aat_normal_solver = (
            self.matrix_dump_dir is None
            and is_aat_normal_solver_available()
            and self.n_state >= 16
        )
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
        aat_plan = _shared_aat_plan if use_aat_normal_solver else None
        if aat_plan is not None:
            aat_plan.prepare_fixed_weights(weight)
        if verbose:
            _print_iteration_header()
        converged = False
        objective = np.inf
        max_correction = np.inf
        gn_step_raw = np.inf  # 末次计算的 GN 修正量（收敛质量分级用，不受驻点判据改写影响）
        conv_tag_e = [None]  # 收敛判据分类：False=严格判据（修正量/统计驻点证书）接受，True=驻点/停滞判据接受
        residual_inf = np.inf
        H = None
        gain = None
        iteration = 0
        # Pre-allocate evaluation/residual buffers and reuse them across iterations
        # and line-search candidates. On acceptance we swap pointers so the accepted
        # vectors become the "main" buffers without copying.
        z_est = np.empty(n_meas, dtype=np.float64)
        residual = np.empty(n_meas, dtype=np.float64)
        cand_z_est = np.empty(n_meas, dtype=np.float64)
        cand_residual = np.empty(n_meas, dtype=np.float64)
        scale_profile = SEScaleProfile.for_problem(self.n_state, n_meas)
        wb_max_rank = scale_profile.woodbury_max_rank
        z_est_dirty = True
        stopped_at_linearization = False
        final_quantities_current = False
        last_solved_via_aat = False
        self._last_estimate_cholmod_factor = None
        self._last_factor_snapshot = None
        frozen_steps = 0
        prev_max_correction = np.inf
        prev_rms_correction = np.inf
        prev_step_accepted = False
        last_factor_x_disp = 0.0
        woodbury_tried = False
        wb_solver = None
        wb_steps = 0
        wb_local_shrunk = False
        factor_is_current_weights = True
        force_lm_damping = 0.0
        prev_step_damping = 0.0
        micro_step_streak = 0
        slow_micro_streak = 0
        high_damp_flat_streak = 0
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
            coarse_table = getattr(measurements, "table", None)
            if coarse_table is not None and int(coarse_table.idx.size) == n_meas:
                coarse_non_pseudo_mask = (
                    (~self._bad_data_protected_mask(coarse_table))
                    & (weight > 0.0)
                )
            else:
                coarse_non_pseudo_mask = weight > 0.0

        v_cols = np.unique(np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.int32))
        raw_ac_theta_cols = np.asarray(getattr(self, "ac_theta_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
        a_cols = (
            np.unique(raw_ac_theta_cols[raw_ac_theta_cols >= 0]).astype(np.int32, copy=False)
            if raw_ac_theta_cols.size
            else np.asarray([], dtype=np.int32)
        )
        v_min_bound = float(self._effective_voltage_min())
        v_max_bound = float(self.voltage_max)
        a_min_bound = float(self.angle_min_rad)
        a_max_bound = float(self.angle_max_rad)

        def _hybrid_dx_needs_lm_guard(dx_vec: np.ndarray, *, strict_step: bool = True) -> bool:
            """判断交直流混合无阻尼步是否非有限或幅值剧烈过冲；健康幅值的贴墙跨界交由线搜索与活跃集投影处理。"""
            if dx_vec.size == 0:
                return False
            if not np.all(np.isfinite(dx_vec)):
                return True
            if v_cols.size:
                dv_slice = dx_vec[v_cols]
                max_dv = float(np.max(np.abs(dv_slice)))
                if max_dv > (0.50 if strict_step else 1.2):
                    return True
            if a_cols.size:
                da_slice = dx_vec[a_cols]
                max_da = float(np.max(np.abs(da_slice)))
                if max_da > (1.0 if strict_step else 2.0):
                    return True
            return False

        def _hybrid_state_out_of_bounds(state_vec: np.ndarray) -> bool:
            """检查交直流混合电网全部状态（电压、相角及开关/换流器辅助状态）是否有限且在物理允许范围内。"""
            if not np.all(np.isfinite(state_vec)):
                return True
            if v_cols.size:
                v_part = state_vec[v_cols]
                if not np.all(np.isfinite(v_part)):
                    return True
                if float(v_part.min()) < v_min_bound or float(v_part.max()) > v_max_bound:
                    return True
            if a_cols.size:
                a_part = state_vec[a_cols]
                if not np.all(np.isfinite(a_part)):
                    return True
                if float(a_part.min()) < a_min_bound or float(a_part.max()) > a_max_bound:
                    return True
            return False

        wrap_hyb_angles = (
            a_cols.size > 0
            and a_min_bound <= -np.pi + 1.0e-9
            and a_max_bound >= np.pi - 1.0e-9
        )
        hyb_wrap_lo = max(a_min_bound + 1.0e-6, -1.25 * np.pi)
        hyb_wrap_hi = min(a_max_bound - 1.0e-6, 1.25 * np.pi)

        def _wrap_hyb_angles_s1(state_vec: np.ndarray) -> bool:
            """在 S¹ 圆周流形上对越过迟滞阈值（±225°）的交流相角执行 2π 主值折叠，消除 ±270° 假墙。"""
            if not wrap_hyb_angles:
                return False
            a_part = state_vec[a_cols]
            over_s1 = np.isfinite(a_part) & ((a_part < hyb_wrap_lo) | (a_part > hyb_wrap_hi))
            if not bool(np.any(over_s1)):
                return False
            old_vals = a_part[over_s1]
            new_vals = np.remainder(old_vals + np.pi, 2.0 * np.pi) - np.pi
            if not bool(np.any(np.abs(new_vals - old_vals) > 1.0)):
                return False
            a_wrapped = a_part.copy()
            a_wrapped[over_s1] = new_vals
            state_vec[a_cols] = a_wrapped
            return True

        if _hybrid_state_out_of_bounds(x) and x0 is None:
            # 仅当未强制指定外部 x0 时，初值相角越界先执行 2π 主值折叠、电压仍越界再回退至平直初值；
            # 外部显式传入的越界 x0 必须交由主循环边界守卫立即判定失败退出
            if a_cols.size > 0:
                a_init_h = x[a_cols]
                if np.all(np.isfinite(a_init_h)) and (
                    float(a_init_h.min()) < a_min_bound or float(a_init_h.max()) > a_max_bound
                ):
                    x = x.copy()
                    x[a_cols] = np.remainder(a_init_h + np.pi, 2.0 * np.pi) - np.pi
                    cached_initial_H = None
                    z_est_dirty = True
            if _hybrid_state_out_of_bounds(x):
                x_flat_fb_h = self.initial_state(flat=True)
                if not _hybrid_state_out_of_bounds(x_flat_fb_h):
                    x = x_flat_fb_h
                    cached_initial_H = None
                    z_est_dirty = True

        if (not self.flat_start) and (x0 is None):
            severe_hyb_warm = False
            if v_cols.size:
                vp_h = x[v_cols]
                if float(vp_h.min()) < 0.82 or float(vp_h.max()) > 1.18:
                    severe_hyb_warm = True
            if (not severe_hyb_warm) and a_cols.size:
                ap_h = x[a_cols]
                if float(np.max(np.abs(ap_h))) > 0.35:
                    severe_hyb_warm = True
            if severe_hyb_warm:
                x_flat_h = self.initial_state(flat=True)
                if not _hybrid_state_out_of_bounds(x_flat_h):
                    self.evaluate(x, measurements, out=z_est)
                    self._measurement_residual(z, z_est, measurements, out=residual)
                    self.evaluate(x_flat_h, measurements, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurements, out=cand_residual)
                    hyb_tbl_init = self._measurement_table(measurements)
                    hyb_prot_init = (
                        self._bad_data_protected_mask(hyb_tbl_init)
                        if (hyb_tbl_init is not None and int(hyb_tbl_init.idx.size) == weight.size)
                        else (weight >= 1.0e8)
                    )
                    real_hm = (~hyb_prot_init) & (weight > 0.0)
                    if np.any(real_hm):
                        w_hm = weight[real_hm]
                        obj_hw = float(np.dot(w_hm, residual[real_hm] * residual[real_hm]))
                        obj_hf = float(np.dot(w_hm, cand_residual[real_hm] * cand_residual[real_hm]))
                        wr_hw = np.sqrt(w_hm) * np.abs(residual[real_hm])
                        wr_hf = np.sqrt(w_hm) * np.abs(cand_residual[real_hm])
                        q75_hw = float(np.percentile(wr_hw, 75))
                        q75_hf = float(np.percentile(wr_hf, 75))
                        med_hw = float(np.median(wr_hw))
                        med_hf = float(np.median(wr_hf))
                        k85_h = max(1, int(0.85 * wr_hw.size))
                        trim_hw = float(np.mean(np.partition(wr_hw, k85_h - 1)[:k85_h] ** 2))
                        trim_hf = float(np.mean(np.partition(wr_hf, k85_h - 1)[:k85_h] ** 2))
                        if np.isfinite(obj_hf) and (
                            (obj_hw > 10.0 * max(obj_hf, 1.0) and obj_hw > 1.0e3)
                            or (q75_hw > 2.5 * max(q75_hf, 1.0) and q75_hw > 8.0)
                            or (trim_hw > 4.0 * max(trim_hf, 1.0) and trim_hw > 16.0)
                            or (med_hw > 1.8 * max(med_hf, 1.0) and med_hw > 3.5)
                        ):
                            x = x_flat_h
                            cached_initial_H = None
                            z_est_dirty = True

        # 预提取交流子系统全系电流幅值测点（零阻/支路/两绕组/三绕组/负荷/发电机/ACAC），供负残差锥尖二阶半正定曲率修正使用
        hyb_curv_blocks = self._measurement_blocks_for(measurements)
        ac_sub = self._ac_sub_estimator
        ac_curv_specs: Dict[str, object] = {}
        if ac_sub is not None and int(self.ac_n_state) > 0:
            ac_block = hyb_curv_blocks["ac"]
            if len(ac_block.measurements) > 0:
                ac_plan_tables = ac_sub._measurement_plan_tables_for(self._sub_measurement_runtime_input(ac_block))
                ac_curv_specs = ac_sub._extract_ac_current_curvature_specs(
                    ac_plan_tables,
                    row_map=np.asarray(ac_block.rows, dtype=np.int64),
                )
        has_ac_curv_specs = bool(ac_curv_specs.get("has_any", False))
        # 若平启动点因交流电流量测 |I|=0 / |S|=0 导致某些状态列全零覆盖缺失，自动施加确定性微小对称破缺
        if has_ac_curv_specs and cached_initial_H is None and x0 is None and ac_sub is not None and int(self.ac_n_state) > 0:
            H_init_chk = self.jacobian_sparse(x, measurements)
            if is_sparse_matrix(H_init_chk) and int(H_init_chk.shape[0]) == n_meas:
                act_w_m = weight > 0.0
                col_deg = compute_active_column_degrees(H_init_chk, act_w_m, weight)
                if col_deg is not None and np.any(col_deg == 0):
                    x_brk = x.copy()
                    x_brk[: self.ac_n_state] = ac_sub._perturbed_observability_probe_state(x[: self.ac_n_state])
                    H_brk = self.jacobian_sparse(x_brk, measurements)
                    if is_sparse_matrix(H_brk):
                        col_deg_brk = compute_active_column_degrees(H_brk, act_w_m, weight)
                        if col_deg_brk is not None and int(np.count_nonzero(col_deg_brk > 0)) > int(np.count_nonzero(col_deg > 0)):
                            x = x_brk
                            cached_initial_H = H_brk

        # 预提取换流器交流电流幅值测点桶（I_AC = hypot(P_AC, Q_AC) / V_AC），供负残差锥尖二阶曲率修正复用
        conv_i_ac_bucket = self._hybrid_measurement_plan_for(measurements, hyb_curv_blocks).dcac_i_ac
        curv_aat_solver: Optional[CholmodAAtNormalEquationSolver] = None

        def _build_hybrid_curvature_matrix(state_vec: np.ndarray, *, include_regular_ac_curv: bool = True):
            parts = []
            if has_ac_curv_specs and ac_sub is not None:
                V_ac_curv, has_ac_curv = ac_sub._build_ac_current_curvature_matrix(
                    ac_curv_specs,
                    state_vec,
                    residual,
                    weight,
                    n_state=self.n_state,
                    include_regular_ac_curv=include_regular_ac_curv,
                )
                if has_ac_curv and V_ac_curv is not None:
                    parts.append(V_ac_curv)
            if conv_i_ac_bucket.rows.size > 0:
                ac_x_c, _dc_x_c, hyb_x_c = self._split_state(state_vec)
                v_ac_c = conv_i_ac_bucket.v_default.copy()
                if conv_i_ac_bucket.v_any_x:
                    v_ac_c[conv_i_ac_bucket.v_use_x] = ac_x_c[conv_i_ac_bucket.v_x_index]
                # 前 3 步无阻尼仅拦截极端强锥尖；常规阶段按无量纲相对曲率比 rho=-r/|I|>=1%（轻载半放宽至 0.5%）
                # 启用精确半正定二阶曲率，兼顾轻载二次收敛、尾段精算与常规带噪区零冗余符号重分析
                conv_min_rel = 1.0e-2 if include_regular_ac_curv else 0.85
                conv_min_curv = 1e-8 if include_regular_ac_curv else 10.0
                conv_light_gate = 0.05 if include_regular_ac_curv else 0.0
                V_conv, has_conv = build_converter_current_curvature_columns(
                    self.n_state,
                    conv_i_ac_bucket.rows,
                    conv_i_ac_bucket.jcol_p,
                    conv_i_ac_bucket.jcol_q,
                    v_ac_c,
                    hyb_x_c[conv_i_ac_bucket.hx_p],
                    hyb_x_c[conv_i_ac_bucket.hx_q],
                    residual,
                    weight,
                    min_v=float(self.min_current_voltage),
                    min_curv=conv_min_curv,
                    min_rel_neg=conv_min_rel,
                    light_i_gate=conv_light_gate,
                )
                if has_conv and V_conv is not None:
                    parts.append(V_conv)
            if not parts:
                return None, False
            if len(parts) == 1:
                return parts[0], True
            return hstack(parts, format="csc"), True

        cur_hyb_tbl_nf = getattr(measurements, "table", None)
        has_valid_hyb_tbl = cur_hyb_tbl_nf is not None and int(cur_hyb_tbl_nf.idx.size) == n_meas
        nf_hyb_zi_rows = (
            np.flatnonzero(
                np.isin(np.asarray(cur_hyb_tbl_nf.device_type_code, dtype=np.int16), (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                & np.asarray(cur_hyb_tbl_nf.valid, dtype=bool)
                & (weight >= 1.0e4)
            )
            if has_valid_hyb_tbl
            else np.empty(0, dtype=np.int64)
        )
        # 约束感知 Marquardt 阻尼掩码：排除高权零注入与换流器损耗守恒行，避免阻尼对角元被 1e5~1e8 约束量纲淹没
        hyb_constraint_col_mask = None
        if has_valid_hyb_tbl and weight.size > 0 and float(np.max(weight)) >= 1.0e5:
            _cm_hyb = (
                (
                    np.isin(
                        np.asarray(cur_hyb_tbl_nf.device_type_code, dtype=np.int16),
                        (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance),
                    )
                    | (np.asarray(cur_hyb_tbl_nf.meas_type_code, dtype=np.int16) == MEAS_TYPE_P_LOSS_BALANCE)
                )
                & (weight >= 1.0e5)
            )
            if np.any(_cm_hyb) and not np.all(_cm_hyb):
                hyb_constraint_col_mask = _cm_hyb
        # 将 BDR 中间粗早停开关与终轮 ALM 跳过标记解耦，杜绝终轮严格精算误触发粗早停截断
        eff_bdr_coarse_stop = (
            bool(_skip_terminal_alm)
            if _allow_bdr_coarse_stop is None
            else bool(_allow_bdr_coarse_stop)
        )
        hyb_bdr_non_prot = (
            ~self._bad_data_protected_mask(cur_hyb_tbl_nf)
            if (has_valid_hyb_tbl and (eff_bdr_coarse_stop or coarse_lb_sq is not None))
            else None
        )
        hyb_tight_mask = (
            (
                np.isin(np.asarray(cur_hyb_tbl_nf.device_type_code, dtype=np.int16), (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                | (weight >= 1.0e7)
            )
            if (has_valid_hyb_tbl and _allow_curvature_stall_handoff)
            else None
        )
        box_pin_cache: Dict = {"two_level_factorization": True}
        aat_factor_touched = False
        boundary_proj_streak = 0
        frozen_fail_count = 0
        noise_floor_streak = 0
        lm_guard_streak = 0
        hyb_bdr_inexact_streak = 0
        hyb_bdr_inexact_stopped = False
        hyb_curv_stall_streak = 0
        hyb_curv_stall_exited = False
        hyb_obj_window: List[float] = []
        normal_operand = None
        gain = None

        hyb_pq_parts = []
        if ac_sub is not None:
            # 固定非线性势态 (V_ac, theta_ac) 后，闭合断路器/零阻抗支路电流 [base_switch_re:base_gen_p)
            # 与显式发荷/负荷功率列均严格线性进入功率与零注入方程，统一纳入 Golub-Pereyra 线性投影子块
            ac_pq_s = int(
                getattr(
                    ac_sub,
                    "base_switch_re",
                    getattr(ac_sub, "base_gen_p", self.ac_n_state),
                )
            )
            if int(self.ac_n_state) > ac_pq_s:
                hyb_pq_parts.append(np.arange(ac_pq_s, int(self.ac_n_state), dtype=np.int64))
        dc_sub_p = self._dc_sub_estimator
        if dc_sub_p is not None:
            dc_pq_local = int(getattr(dc_sub_p, "dcdc_start", self.dc_n_state))
            if int(self.dc_n_state) > dc_pq_local:
                hyb_pq_parts.append(
                    np.arange(
                        int(self.dc_state_start) + dc_pq_local,
                        int(self.dc_state_start) + int(self.dc_n_state),
                        dtype=np.int64,
                    )
                )
        if int(self.n_state) > int(self.hybrid_state_start):
            hyb_pq_parts.append(np.arange(int(self.hybrid_state_start), int(self.n_state), dtype=np.int64))
        hyb_pq_cols = np.concatenate(hyb_pq_parts) if hyb_pq_parts else np.empty(0, dtype=np.int64)
        if hyb_pq_cols.size > 0:
            hyb_core_mask = np.ones(int(self.n_state), dtype=bool)
            hyb_core_mask[hyb_pq_cols] = False
            hyb_core_cols = np.flatnonzero(hyb_core_mask)
        else:
            hyb_core_cols = np.arange(int(self.n_state), dtype=np.int64)

        hyb_gp_solver: Optional[CholmodAAtNormalEquationSolver] = None
        hyb_n_sw = int(getattr(ac_sub, "n_switch_current", 0)) if ac_sub is not None else 0
        hyb_sw_re0 = int(getattr(ac_sub, "base_switch_re", 0)) if ac_sub is not None else 0
        hyb_sw_im0 = int(getattr(ac_sub, "base_switch_im", 0)) if ac_sub is not None else 0
        hyb_sw_i_pos = (
            np.asarray(getattr(ac_sub, "zero_current_i", ()), dtype=np.int64)
            if (ac_sub is not None and hyb_n_sw > 0)
            else np.empty(0, dtype=np.int64)
        )

        hyb_so2_gp_miss_streak = 0
        hyb_so2_gp_cooldown_until = 0

        def _try_so2_and_exact_gp_hyb(
            x_old: np.ndarray,
            cand_base: np.ndarray,
            cur_obj: float,
            *,
            rotate_sw: bool = True,
        ):
            """交直流混联 SO(2) 开关电流协变旋转 + 新状态精确 H_pq(x_new) Golub-Pereyra 变分投影。"""
            nonlocal hyb_gp_solver, hyb_so2_gp_miss_streak, hyb_so2_gp_cooldown_until
            if hyb_pq_cols.size == 0:
                return None
            # 自适应连败退避冷却：不设硬上限以防误杀高频受益算例，仅在连续 >= 6 次完全无改善空跑后渐进冷却
            if hyb_so2_gp_cooldown_until > 0:
                hyb_so2_gp_cooldown_until -= 1
                return None
            x_work = cand_base.copy()
            if rotate_sw and ac_sub is not None and hyb_n_sw > 0 and hyb_sw_i_pos.size == hyb_n_sw:
                th_old, _ = ac_sub._unpack_state(x_old[: self.ac_n_state])
                th_new, _ = ac_sub._unpack_state(x_work[: self.ac_n_state])
                dth = th_new[hyb_sw_i_pos] - th_old[hyb_sw_i_pos]
                if bool(np.any(np.abs(dth) > 1.0e-6)):
                    c_r = np.cos(dth)
                    s_r = np.sin(dth)
                    ire0 = x_old[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw]
                    iim0 = x_old[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw]
                    x_work[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] = ire0 * c_r - iim0 * s_r
                    x_work[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] = ire0 * s_r + iim0 * c_r
            if _hybrid_state_out_of_bounds(x_work):
                hyb_so2_gp_miss_streak += 1
                if hyb_so2_gp_miss_streak >= 6:
                    hyb_so2_gp_cooldown_until = min(12, 2 * (hyb_so2_gp_miss_streak - 5))
                return None
            z_w = np.empty_like(z_est)
            r_w = np.empty_like(residual)
            self.evaluate(x_work, measurements, out=z_w)
            self._measurement_residual(z, z_w, measurements, out=r_w)
            obj_w = self._weighted_objective(weight, r_w)
            best_tuple = (
                (x_work, z_w, r_w, obj_w)
                if (np.isfinite(obj_w) and obj_w < cur_obj)
                else None
            )
            try:
                _jb_h = self._jacobian_builder
                _cc_h = getattr(_jb_h, "_cached_csr_matrix", None)
                _sd_h = _cc_h.data.copy() if (_cc_h is not None and hasattr(_cc_h, "data")) else None
                try:
                    H_new = self.jacobian_sparse(x_work, measurements)
                    if not is_sparse_matrix(H_new) or int(H_new.shape[1]) != int(self.n_state):
                        if best_tuple is not None:
                            hyb_so2_gp_miss_streak = 0
                            hyb_so2_gp_cooldown_until = 0
                        else:
                            hyb_so2_gp_miss_streak += 1
                            if hyb_so2_gp_miss_streak >= 6:
                                hyb_so2_gp_cooldown_until = min(12, 2 * (hyb_so2_gp_miss_streak - 5))
                        return best_tuple
                    H_pq_h = H_new.tocsc()[:, hyb_pq_cols]
                finally:
                    if _cc_h is not None and _sd_h is not None and _cc_h.data.shape == _sd_h.shape:
                        _cc_h.data[:] = _sd_h
                w_pos_h = np.maximum(weight, 0.0)
                n_pq_h = int(hyb_pq_cols.size)
                rhs_pq_h = np.asarray(H_pq_h.T @ (w_pos_h * r_w), dtype=np.float64).ravel()
                if hyb_gp_solver is None:
                    hyb_gp_solver = CholmodAAtNormalEquationSolver(
                        assume_fixed_pattern=True, ordering_method="auto", two_level_factorization=True
                    )
                sw_pos_h = np.sqrt(w_pos_h)
                A_pq_h = _row_weighted_sparse_matrix(H_pq_h, sw_pos_h).T.tocsc()
                dx_pq_h, _ = hyb_gp_solver.solve(
                    A_pq_h,
                    rhs_pq_h,
                    return_factor_diag=False,
                    damping=1.0e-12,
                    auto_scale=False,
                )
                dx_pq_h = np.asarray(dx_pq_h, dtype=np.float64).ravel()
                if dx_pq_h.size == n_pq_h and np.all(np.isfinite(dx_pq_h)):
                    z_p = np.empty_like(z_est)
                    r_p = np.empty_like(residual)
                    ref_best = best_tuple[3] if best_tuple is not None else cur_obj
                    for pq_a_h in (1.0, 0.5):
                        x_p = x_work.copy()
                        x_p[hyb_pq_cols] += pq_a_h * dx_pq_h
                        self.evaluate(x_p, measurements, out=z_p)
                        self._measurement_residual(z, z_p, measurements, out=r_p)
                        obj_p = self._weighted_objective(weight, r_p)
                        if np.isfinite(obj_p) and obj_p < ref_best:
                            best_tuple = (x_p, z_p.copy(), r_p.copy(), obj_p)
                            break
            except Exception:
                pass
            if best_tuple is not None:
                hyb_so2_gp_miss_streak = 0
                hyb_so2_gp_cooldown_until = 0
            else:
                hyb_so2_gp_miss_streak += 1
                if hyb_so2_gp_miss_streak >= 6:
                    hyb_so2_gp_cooldown_until = min(12, 2 * (hyb_so2_gp_miss_streak - 5))
            return best_tuple

        # 交直流混联中交流非参考母线的复电压 (e, f) 流形唯一配对索引
        if ac_sub is not None and int(self.ac_n_state) > 0:
            _hth_node = np.asarray(getattr(ac_sub, "angle_col", ()), dtype=np.int64)
            _hv_node = np.asarray(getattr(ac_sub, "voltage_col", ()), dtype=np.int64)
            if _hth_node.size > 0 and _hv_node.size == _hth_node.size:
                _both_h = (_hth_node >= 0) & (_hv_node >= 0)
                _rth_h = _hth_node[_both_h]
                _rv_h = _hv_node[_both_h]
                _, _uidx_h = np.unique(_rth_h, return_index=True)
                hyb_pair_th = _rth_h[_uidx_h]
                hyb_pair_v = _rv_h[_uidx_h]
            else:
                hyb_pair_th = np.empty(0, dtype=np.int64)
                hyb_pair_v = np.empty(0, dtype=np.int64)
        else:
            hyb_pair_th = np.empty(0, dtype=np.int64)
            hyb_pair_v = np.empty(0, dtype=np.int64)
        hyb_other_v = (
            np.setdiff1d(v_cols.astype(np.int64, copy=False), hyb_pair_v)
            if v_cols.size > 0
            else np.empty(0, dtype=np.int64)
        )
        hyb_plbfgs = PreconditionedLBFGS(memory=8)
        hyb_homotopy_restart_done = False
        hyb_frozen_polish_count = 0
        hyb_last_polish_iter = -100
        hyb_polish_stall_count = 0
        hyb_dc_hot_tried = False
        hyb_micro_damp_streak = 0
        hyb_micro_damp_resets = 0

        def _try_hyb_dc_hot_escape(
            *,
            cur_converged: bool,
            require_strict_converged: bool = False,
        ) -> Optional[EstimateResult]:
            """交直流混联平启动伪局部极小值检测与 2 步 Huber-IRLS 交流凸相角 + 清洗实测电压热启逃逸。

            支持在首次平启动高残差深度停滞时于主循环中段提前尝试一次（严格要求收敛且目标大幅下降才采纳），
            或在主循环结束后执行兜底逃逸；全程带幂等标志 ``hyb_dc_hot_tried``，失败时原子回滚运行时快照。
            """
            nonlocal hyb_dc_hot_tried, H, final_quantities_current, factor_is_current_weights
            nonlocal last_factor_x_disp, wb_solver
            hyb_tbl_esc = getattr(measurements, "table", None)
            if (
                hyb_dc_hot_tried
                or self._in_hyb_dc_hot_escape
                or not self.flat_start
                or x0 is not None
                or a_cols.size < 20
                or not np.isfinite(objective)
                or float(objective) <= 1.0
                or hyb_tbl_esc is None
                or int(hyb_tbl_esc.idx.size) != n_meas
            ):
                return None
            _he_dt = np.asarray(hyb_tbl_esc.device_type_code, dtype=np.int16)
            _he_mt = np.asarray(hyb_tbl_esc.meas_type_code, dtype=np.int16)
            _he_st = measurement_table_status_code(hyb_tbl_esc)
            _he_real = (
                (weight > 0.5)
                & (_he_st != MEAS_STATUS_PSEUDO)
                & (~np.isin(_he_dt, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
            )
            _n_he_real = int(np.count_nonzero(_he_real))
            _v_he_cur = x[v_cols] if v_cols.size else np.empty(0)
            _he_low_v = bool(_v_he_cur.size and float(np.min(_v_he_cur)) < 0.78)
            _he_big_a = bool(a_cols.size and float(np.max(np.abs(x[a_cols]))) > 1.15)
            _he_u_real = np.sqrt(weight[_he_real]) * np.abs(residual[_he_real]) if _n_he_real > 0 else np.empty(0)
            _he_max_u = float(np.max(_he_u_real)) if _he_u_real.size else 0.0
            _he_dof = max(1, int(np.count_nonzero(weight > 0.0)) - int(self.n_state))
            _he_jdof = (2.0 * float(objective)) / float(_he_dof)
            _he_chi2_thr = scaled_chi2_anomaly_threshold(weight, _he_real)
            _he_u_thr = (
                max(6.0, 1.5 * math.sqrt(2.0 * math.log(max(2 * _n_he_real, 20))))
                if _he_chi2_thr >= 1.0
                else 3.5
            )
            _he_res_anom = bool(_he_max_u > _he_u_thr or _he_jdof > _he_chi2_thr)
            _he_v_collapse = bool(_v_he_cur.size and float(np.min(_v_he_cur)) < 0.60)
            _he_burst_u = max(8.0, _he_u_thr)
            _he_burst = bool(
                _he_u_real.size >= 50
                and _he_max_u > _he_burst_u
                and int(np.count_nonzero(_he_u_real > _he_u_thr)) >= 6
            )
            if require_strict_converged:
                if not (_he_burst or _he_v_collapse or _he_jdof > _he_chi2_thr or ((_he_low_v or _he_big_a) and _he_res_anom)):
                    return None
            else:
                if not ((not cur_converged) or _he_burst or _he_v_collapse or ((_he_low_v or _he_big_a) and _he_res_anom)):
                    return None
            hyb_dc_hot_tried = True
            try:
                if H is not None and is_sparse_matrix(H):
                    H = clone_csr_data_shallow(H)
                _hyb_esc_snap = snapshot_electric_bdr_runtime(self)
                _hyb_esc_adopted = False
                try:
                    x_hyb_hot = self.initial_state(flat=True)
                    z_h0 = np.empty_like(z_est)
                    self.evaluate(x_hyb_hot, measurements, out=z_h0)
                    H_h0 = self.jacobian_sparse(x_hyb_hot, measurements)
                    if is_sparse_matrix(H_h0):
                        H_h0_csr = H_h0.tocsr()
                        # 1) 基于雅可比结构直接定位交直流节点电压测点对应的唯一电压状态列，中位数清洗注入
                        v_col_set = set(int(c) for c in v_cols.tolist())
                        v_lo_hyb = max(0.80, float(v_min_bound))
                        v_hi_hyb = min(1.25, float(v_max_bound))
                        v_rows_h = np.flatnonzero(
                            np.isin(_he_mt, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
                            & (_he_st != MEAS_STATUS_PSEUDO)
                            & (weight > 0.5)
                            & np.isfinite(z)
                            & (z >= v_lo_hyb)
                            & (z <= v_hi_hyb)
                        )
                        if v_rows_h.size > 0 and v_col_set:
                            _vh_buckets: Dict[int, List[float]] = {}
                            _ip_h = H_h0_csr.indptr
                            _ic_h = H_h0_csr.indices
                            for _vr in v_rows_h.tolist():
                                _cs = _ic_h[_ip_h[_vr] : _ip_h[_vr + 1]]
                                if _cs.size == 1:
                                    _c0 = int(_cs[0])
                                    if _c0 in v_col_set:
                                        _vh_buckets.setdefault(_c0, []).append(float(z[_vr]))
                            for _vc, _vlist in _vh_buckets.items():
                                x_hyb_hot[_vc] = float(np.median(_vlist))
                        # 2) 2 步抗粗差 Huber-IRLS 交流有功子块凸相角初始化（仅保留对 AC 相角列非零的有效 AC 有功行，过滤 DC 功率残差污染）
                        p_mt_h = tuple(
                            int(c)
                            for c in (
                                MEAS_TYPE_CODES.get("P_FROM"),
                                MEAS_TYPE_CODES.get("P_TO"),
                                MEAS_TYPE_CODES.get("P_THIRD"),
                                MEAS_TYPE_CODES.get("P_GEN"),
                                MEAS_TYPE_CODES.get("P_LOAD"),
                                MEAS_TYPE_CODES.get("P_BALANCE"),
                            )
                            if c is not None
                        )
                        p_rows_h = np.flatnonzero(
                            np.isin(_he_mt, p_mt_h)
                            & (_he_st != MEAS_STATUS_PSEUDO)
                            & (weight > 0.0)
                            & np.isfinite(z)
                        )
                        if p_rows_h.size >= int(a_cols.size):
                            self.evaluate(x_hyb_hot, measurements, out=z_h0)
                            r_h0 = z - z_h0
                            H_h1 = self.jacobian_sparse(x_hyb_hot, measurements)
                            if is_sparse_matrix(H_h1):
                                H_th_raw = H_h1.tocsr()[p_rows_h][:, a_cols]
                                ac_nz_mask = np.diff(H_th_raw.indptr) > 0
                                if int(np.count_nonzero(ac_nz_mask)) >= int(a_cols.size):
                                    p_rows_ac = p_rows_h[ac_nz_mask]
                                    H_th_h = H_th_raw[ac_nz_mask].tocsc()
                                    w_ph_base = np.minimum(weight[p_rows_ac], 1.0e4)
                                    r_ph = np.asarray(r_h0[p_rows_ac], dtype=np.float64)
                                    w_ph = w_ph_base.copy()
                                    dth_h = None
                                    _th_h_solver = NormalEquationSolver(assume_fixed_pattern=True)
                                    try:
                                        for _ik_h in range(2):
                                            G_th_h = (H_th_h.T @ (diags(w_ph) @ H_th_h)).tocsc()
                                            dg_th_h = np.maximum(np.asarray(G_th_h.diagonal(), dtype=np.float64), 1.0)
                                            G_th_h = G_th_h + diags(1.0e-6 * dg_th_h, format="csc")
                                            rhs_th_h = np.asarray(H_th_h.T @ (w_ph * r_ph), dtype=np.float64).ravel()
                                            dth_try_h, _ = _th_h_solver.solve(G_th_h, rhs_th_h, return_factor_diag=False)
                                            if dth_try_h is None or dth_try_h.size != a_cols.size or not np.all(np.isfinite(dth_try_h)):
                                                break
                                            dth_h = dth_try_h
                                            if _ik_h == 0:
                                                res_lin_h = r_ph - np.asarray(H_th_h @ dth_h, dtype=np.float64).ravel()
                                                u_lin_h = np.sqrt(np.maximum(w_ph_base, 1.0e-12)) * np.abs(res_lin_h)
                                                mad_lin_h = max(1.4826 * float(np.median(u_lin_h)), 1.0)
                                                k_hub_h = 2.5 * mad_lin_h
                                                w_ph = np.where(u_lin_h > k_hub_h, w_ph_base * (k_hub_h / np.maximum(u_lin_h, 1.0e-12)), w_ph_base)
                                    finally:
                                        if hasattr(_th_h_solver, "_reset_pardiso"):
                                            _th_h_solver._reset_pardiso()
                                    if dth_h is not None and dth_h.size == a_cols.size and np.all(np.isfinite(dth_h)):
                                        x_hyb_hot[a_cols] = np.clip(
                                            x_hyb_hot[a_cols] + dth_h,
                                            float(a_min_bound),
                                            float(a_max_bound),
                                        )
                    if not _hybrid_state_out_of_bounds(x_hyb_hot):
                        self._in_hyb_dc_hot_escape = True
                        try:
                            hyb_esc_res = self.estimate(
                                measurements,
                                x0=x_hyb_hot,
                                verbose=verbose,
                                final_diagnostics=final_diagnostics,
                                observability=observability,
                                _defer_observability=_defer_observability,
                                _weight_override=_weight_override,
                                _value_override=_value_override,
                                _skip_terminal_alm=_skip_terminal_alm,
                                _max_iter_cap=_max_iter_cap,
                                _coarse_bad_data_threshold=_coarse_bad_data_threshold,
                            )
                        finally:
                            self._in_hyb_dc_hot_escape = False
                        if require_strict_converged:
                            _esc_ok = bool(
                                hyb_esc_res.converged
                                and np.isfinite(hyb_esc_res.objective)
                                and float(hyb_esc_res.objective) < 0.85 * float(objective)
                            )
                        else:
                            _esc_ok = bool(
                                np.isfinite(hyb_esc_res.objective)
                                and (
                                    (
                                        (
                                            hyb_esc_res.converged
                                            or ((not cur_converged) and getattr(hyb_esc_res, "_coarse_stopped", False))
                                            or (not cur_converged)
                                        )
                                        and float(hyb_esc_res.objective) < float(objective) - 1.0e-4 * (abs(float(objective)) + 1.0)
                                    )
                                    or (
                                        hyb_esc_res.converged
                                        and (not cur_converged)
                                        and float(hyb_esc_res.objective) <= 1.02 * float(objective)
                                    )
                                )
                            )
                        if _esc_ok:
                            _hyb_esc_adopted = True
                            if solve_profile_start is not None:
                                self._record_profile_time("solve.total", time.perf_counter() - solve_profile_start)
                            return hyb_esc_res
                finally:
                    if not _hyb_esc_adopted:
                        restore_electric_bdr_runtime(self, _hyb_esc_snap, invalidate_factors=True)
                        final_quantities_current = False
                        factor_is_current_weights = False
                        last_factor_x_disp = float("inf")
                        wb_solver = None
                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                        if normal_solver is not None and hasattr(normal_solver, "_last_superlu_factor"):
                            normal_solver._last_superlu_factor = None
                    else:
                        _pin_h_esc = box_pin_cache.get("solver") if isinstance(box_pin_cache, dict) else None
                        if _pin_h_esc is not None and hasattr(_pin_h_esc, "_reset_pardiso"):
                            _pin_h_esc._reset_pardiso()
                        if curv_aat_solver is not None and hasattr(curv_aat_solver, "_reset_pardiso"):
                            curv_aat_solver._reset_pardiso()
            except Exception as _he_exc:
                warn_suppressed_exception("HybridStateEstimator.dc_hot_escape", _he_exc)
            return None

        def _try_hyb_zi_homotopy_restart(cur_full_obj: float):
            """交直流按需两阶段零注入权重同伦续拓逃逸（w_zi: 20 -> 1e3 -> full）：
            仅在严格平启动且前段陷入高目标/贴墙/阻尼极坐标假盆地时触发，从平直初值以宽松零注入
            + 复电压流形回拉 + SO(2)/精确 GP 寻优，最后在真实全权重下严格择优，确保零回退。
            """
            nonlocal hyb_homotopy_restart_done
            if hyb_homotopy_restart_done or hyb_constraint_col_mask is None:
                return None
            hyb_homotopy_restart_done = True
            _jb_hm = self._jacobian_builder
            _cc_hm = getattr(_jb_hm, "_cached_csr_matrix", None)
            _sd_hm = _cc_hm.data.copy() if (_cc_hm is not None and hasattr(_cc_hm, "data")) else None
            accepted_hm = False
            hom_solver = None
            hom_curv_solver = None
            hom_gp_solver = None
            try:
                x_h = self.initial_state(flat=True)
                if _hybrid_state_out_of_bounds(x_h):
                    return None
                z_h = np.empty_like(z_est)
                r_h = np.empty_like(residual)
                w_base_pos = np.maximum(weight, 0.0)
                w_meas_only_h = np.where(hyb_constraint_col_mask, 0.0, w_base_pos)
                hom_solver = CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=True, ordering_method="auto", two_level_factorization=True
                )
                hom_curv_solver = CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=False, ordering_method="auto", two_level_factorization=True
                )
                hom_gp_solver = CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=True, ordering_method="auto", two_level_factorization=True
                )
                n_st_h = int(self.n_state)
                hom_gp_miss_streak = 0
                hom_gp_cooldown = 0

                def _hom_gp_h(xv: np.ndarray, w_c: np.ndarray, o_c: float, *, force: bool = False):
                    nonlocal hom_gp_miss_streak, hom_gp_cooldown
                    if hyb_pq_cols.size == 0:
                        return xv, None, None, o_c
                    if (not force) and hom_gp_cooldown > 0:
                        hom_gp_cooldown -= 1
                        return xv, None, None, o_c
                    zt = np.empty_like(z_est)
                    rt = np.empty_like(residual)
                    self.evaluate(xv, measurements, out=zt)
                    self._measurement_residual(z, zt, measurements, out=rt)
                    H_t = self.jacobian_sparse(xv, measurements)
                    if not is_sparse_matrix(H_t) or int(H_t.shape[1]) != n_st_h:
                        return xv, zt, rt, o_c
                    H_pq_t = H_t.tocsc()[:, hyb_pq_cols]
                    w_c_safe = np.where(np.isfinite(w_c) & (w_c > 0.0), w_c, 0.0)
                    sw_t = np.sqrt(w_c_safe)
                    A_pq_t = _row_weighted_sparse_matrix(H_pq_t, sw_t).T.tocsc()
                    rhs_pq_t = safe_weighted_normal_rhs(H_pq_t, w_c_safe, rt)
                    dy_t, _ = hom_gp_solver.solve(A_pq_t, rhs_pq_t, return_factor_diag=False, damping=1.0e-10, auto_scale=False)
                    dy_t = np.asarray(dy_t, dtype=np.float64).ravel()
                    if dy_t.size == hyb_pq_cols.size and np.all(np.isfinite(dy_t)):
                        for al_g in (1.0, 0.5):
                            xp = xv.copy()
                            xp[hyb_pq_cols] += al_g * dy_t
                            self.evaluate(xp, measurements, out=zt)
                            self._measurement_residual(z, zt, measurements, out=rt)
                            op = self._weighted_objective(w_c, rt)
                            if np.isfinite(op) and op < o_c:
                                if op <= 0.995 * o_c:
                                    hom_gp_miss_streak = 0
                                else:
                                    hom_gp_miss_streak += 1
                                    if hom_gp_miss_streak >= 3:
                                        hom_gp_cooldown = 4
                                return xp, zt, rt, op
                    hom_gp_miss_streak += 1
                    if hom_gp_miss_streak >= 3:
                        hom_gp_cooldown = 4
                    return xv, zt, rt, o_c

                for zi_cap, st_budget, st_tol_h in ((20.0, 16, 1.0e-2), (1.0e3, 16, 2.0e-3)):
                    hom_gp_miss_streak = 0
                    hom_gp_cooldown = 0
                    w_stage = np.where(hyb_constraint_col_mask, np.minimum(w_base_pos, zi_cap), w_base_pos)
                    sw_stage = np.sqrt(w_stage)
                    self.evaluate(x_h, measurements, out=z_h)
                    self._measurement_residual(z, z_h, measurements, out=r_h)
                    o_h = self._weighted_objective(w_stage, r_h)
                    if hyb_pq_cols.size > 0:
                        x_g, z_g, r_g, o_g = _hom_gp_h(x_h, w_stage, o_h, force=True)
                        if z_g is not None and o_g < o_h:
                            x_h, z_h, r_h, o_h = x_g, z_g, r_g, o_g
                    lam_h = 0.0
                    for st_i in range(1, st_budget + 1):
                        H_h = self.jacobian_sparse(x_h, measurements)
                        if not is_sparse_matrix(H_h):
                            break
                        H_h = H_h.tocsr()
                        A_h = _row_weighted_sparse_matrix(H_h, sw_stage).T.tocsc()
                        rhs_h = safe_weighted_normal_rhs(H_h, w_stage, r_h)
                        use_c_h = False
                        direct_vc_h = None
                        if has_ac_curv_specs and ac_sub is not None:
                            Vc_h, okc_h = ac_sub._build_ac_current_curvature_matrix(
                                ac_curv_specs, x_h, r_h, w_stage, n_state=n_st_h, include_regular_ac_curv=(st_i >= 3)
                            )
                            if okc_h and Vc_h is not None:
                                can_direct_ch = bool(
                                    n_st_h < 100000
                                    and hom_curv_solver._should_use_pardiso(n_st_h, int(A_h.nnz), A_h)
                                )
                                if can_direct_ch:
                                    direct_vc_h = Vc_h
                                else:
                                    A_h = hstack([A_h, Vc_h], format="csc")
                                use_c_h = True
                        slv_h = hom_curv_solver if use_c_h else hom_solver
                        if lam_h > 0.0:
                            dm_h = sparse_col_sq_sum(H_h, w_meas_only_h)
                            df_h = np.bincount(A_h.indices, weights=A_h.data * A_h.data, minlength=n_st_h)
                            if direct_vc_h is not None and int(direct_vc_h.nnz) > 0:
                                df_h = df_h + np.bincount(
                                    direct_vc_h.indices, weights=direct_vc_h.data * direct_vc_h.data, minlength=n_st_h
                                )
                            pos_dm_h = dm_h[dm_h > 1.0e-6]
                            flr_h = 0.1 * float(np.median(pos_dm_h)) if pos_dm_h.size else 1.0
                            deff_h = np.where((dm_h <= 1.0e-6) & (df_h > 1.0e-12), np.maximum(dm_h, flr_h), np.maximum(dm_h, 1.0e-8 * df_h))
                            cs_h = np.where(df_h <= 1.0e-12, 1.0, 1.0 / np.sqrt(np.maximum(deff_h, 1.0e-12)))
                            A_sc_h = A_h.copy()
                            A_sc_h.data = A_h.data * cs_h[A_h.indices]
                            vc_sc_h = None
                            if direct_vc_h is not None:
                                vc_sc_h = direct_vc_h.copy()
                                vc_sc_h.data = direct_vc_h.data * cs_h[direct_vc_h.indices]
                            dx_sc_h, _ = slv_h.solve(
                                A_sc_h,
                                rhs_h * cs_h,
                                return_factor_diag=False,
                                damping=lam_h,
                                auto_scale=False,
                                extra_v_csc=vc_sc_h,
                            )
                            dx_h = np.asarray(dx_sc_h, dtype=np.float64) * cs_h
                        else:
                            dx_h, _ = slv_h.solve(
                                A_h,
                                rhs_h,
                                return_factor_diag=False,
                                damping=0.0,
                                auto_scale=False,
                                extra_v_csc=direct_vc_h,
                            )
                            dx_h = np.asarray(dx_h, dtype=np.float64)
                        if dx_h.size != n_st_h or not np.all(np.isfinite(dx_h)):
                            lam_h = min(100.0, max(lam_h * 10.0, 1.0e-3))
                            continue
                        mv_h = float(np.max(np.abs(dx_h[v_cols]))) if v_cols.size else 0.0
                        ma_h = float(np.max(np.abs(dx_h[a_cols]))) if a_cols.size else 0.0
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
                                x_h, dx_h, a_h, hyb_pair_th, hyb_pair_v,
                                other_v=hyb_other_v, v_min=v_min_bound, v_max=v_max_bound,
                                a_min=a_min_bound, a_max=a_max_bound,
                            )
                            if ac_sub is not None and hyb_n_sw > 0 and hyb_sw_i_pos.size == hyb_n_sw:
                                th_o_h, _ = ac_sub._unpack_state(x_h[: self.ac_n_state])
                                th_n_h, _ = ac_sub._unpack_state(xn_h[: self.ac_n_state])
                                dth_h = th_n_h[hyb_sw_i_pos] - th_o_h[hyb_sw_i_pos]
                                cr_h, sr_h = np.cos(dth_h), np.sin(dth_h)
                                ir0_h = x_h[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw]
                                ii0_h = x_h[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw]
                                # 一阶切合 SO(2) 体坐标系协变回拉：完整保留 a_h * dx_h[sw] 切向步进
                                dr_body_h = (xn_h[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] - ir0_h) + ii0_h * dth_h
                                di_body_h = (xn_h[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] - ii0_h) - ir0_h * dth_h
                                br_h = ir0_h + dr_body_h
                                bi_h = ii0_h + di_body_h
                                xn_h[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] = br_h * cr_h - bi_h * sr_h
                                xn_h[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] = br_h * sr_h + bi_h * cr_h
                            if _hybrid_state_out_of_bounds(xn_h):
                                continue
                            self.evaluate(xn_h, measurements, out=cand_z_est)
                            self._measurement_residual(z, cand_z_est, measurements, out=cand_residual)
                            on_h = self._weighted_objective(w_stage, cand_residual)
                            if hyb_pq_cols.size > 0 and (
                                (not np.isfinite(on_h))
                                or on_h > o_h + max(1.0e-12, 1.0e-10 * (abs(o_h) + 1.0))
                                or (i_try_h == 0 and st_i <= 3 and on_h > 0.5 * o_h)
                            ):
                                xg2, zg2, rg2, og2 = _hom_gp_h(xn_h, w_stage, on_h if np.isfinite(on_h) else o_h)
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

                if _hybrid_state_out_of_bounds(x_h):
                    return None
                self.evaluate(x_h, measurements, out=z_h)
                self._measurement_residual(z, z_h, measurements, out=r_h)
                obj_full_h = self._weighted_objective(weight, r_h)
                if hyb_pq_cols.size > 0:
                    gp_fin = _try_so2_and_exact_gp_hyb(x_h, x_h, obj_full_h if np.isfinite(obj_full_h) else cur_full_obj, rotate_sw=False)
                    if gp_fin is not None and np.isfinite(gp_fin[3]) and gp_fin[3] < (obj_full_h if np.isfinite(obj_full_h) else np.inf):
                        x_h, z_h, r_h, obj_full_h = gp_fin
                if np.isfinite(obj_full_h) and obj_full_h < 0.85 * cur_full_obj and not _hybrid_state_out_of_bounds(x_h):
                    accepted_hm = True
                    return x_h, z_h, r_h, obj_full_h
            except Exception:
                return None
            finally:
                for _hs_hyb in (hom_solver, hom_curv_solver, hom_gp_solver):
                    if _hs_hyb is not None and hasattr(_hs_hyb, "_reset_pardiso"):
                        try:
                            _hs_hyb._reset_pardiso()
                        except Exception:
                            pass
                if (
                    (not accepted_hm)
                    and _cc_hm is not None
                    and _sd_hm is not None
                    and _cc_hm.data.shape == _sd_hm.shape
                ):
                    _cc_hm.data[:] = _sd_hm
            return None

        # 严格平启动存在显式功率/零阻抗开关/换流器线性子块时，先做 1 次 Golub-Pereyra 精确线性变分初始化
        if (
            x0 is None
            and self.flat_start
            and hyb_pq_cols.size > 0
            and not _hybrid_state_out_of_bounds(x)
        ):
            self.evaluate(x, measurements, out=z_est)
            self._measurement_residual(z, z_est, measurements, out=residual)
            init_obj_gph = self._weighted_objective(weight, residual)
            _hyb_gp_init_thr = 1.0e2 if int(x.size) <= 5000 else 1.0e7
            if np.isfinite(init_obj_gph) and init_obj_gph > _hyb_gp_init_thr:
                gp_seed_h = _try_so2_and_exact_gp_hyb(x, x, init_obj_gph, rotate_sw=False)
                if gp_seed_h is not None and gp_seed_h[3] < 0.95 * init_obj_gph:
                    x, z_gp0, r_gp0, objective = gp_seed_h
                    z_est[:] = z_gp0
                    residual[:] = r_gp0
                    z_est_dirty = False
                    cached_initial_H = None

        eff_hyb_max_iter = (
            min(int(self.max_iter), max(1, int(_max_iter_cap)))
            if _max_iter_cap is not None
            else int(self.max_iter)
        )
        step_damping = 0.0
        hyb_limit_cycle_streak = 0
        _bdr_plateau_state: dict = {"domain": "hybrid_electric"}  # BDR 中间轮次残差空间平台早停状态（每次估计调用独立）
        iteration = 0
        while iteration < eff_hyb_max_iter:
            iteration += 1
            if _hybrid_state_out_of_bounds(x):
                final_quantities_current = False
                break
            step_damping = 0.0
            # An accepted line-search candidate already contains h(x) and its
            # residual. Re-evaluate only after an untested fallback step.
            if z_est_dirty:
                start = time.perf_counter() if self.profile_enabled else None
                self.evaluate(x, measurements, out=z_est)
                if start is not None:
                    self._record_profile_time("solve.evaluate", time.perf_counter() - start)
                start = time.perf_counter() if self.profile_enabled else None
                self._measurement_residual(z, z_est, measurements, out=residual)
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
            active_step_solver_h = None
            pinned_cols = np.empty(0, dtype=np.intp)
            cur_rhs_inf = np.inf
            rhs = None
            solved_via_aat = False
            if (
                iteration == 1
                and not woodbury_tried
                and use_aat_normal_solver
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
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
                    solved_via_aat = True
            elif (
                wb_solver is not None
                and H is not None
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
                        solved_via_aat = True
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
                        used_frozen_step = True
                        solved_via_aat = True
                        frozen_steps += 1
                        last_factor_x_disp += corr_try
            elif (
                not used_woodbury_step
                and frozen_fail_count < 2
                and H is not None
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
                        used_frozen_step = True
                        solved_via_aat = False
                        frozen_steps += 1
                        last_factor_x_disp += corr_try

            if not used_frozen_step:
                if iteration == 1 and cached_initial_H is not None:
                    H = cached_initial_H
                    cached_initial_H = None
                else:
                    start = time.perf_counter() if self.profile_enabled else None
                    H = self._jacobian_sparse_work(x, measurements)
                    if start is not None:
                        self._record_profile_time("solve.jacobian", time.perf_counter() - start)

                if use_aat_normal_solver and aat_solver is not None and is_sparse_matrix(H):
                    start = time.perf_counter() if self.profile_enabled else None
                    if aat_plan is not None and not active_measurement_run and not aat_plan.matches(H):
                        aat_plan = None
                    if aat_plan is not None and active_measurement_run and (
                        tuple(H.shape) != aat_plan.shape or int(H.nnz) != int(aat_plan.h_indices.size)
                    ):
                        aat_plan = None
                    if aat_plan is None:
                        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
                        aat_plan.prepare_fixed_weights(weight)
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
                    if start is not None:
                        self._record_profile_time("solve.normal_equations", time.perf_counter() - start)
                    start = time.perf_counter() if self.profile_enabled else None
                    cur_rhs_inf = float(np.max(np.abs(rhs))) if rhs.size else 0.0
                    step_damping = float(force_lm_damping)
                    pinned_cols = detect_active_box_pinned_cols(
                        x, rhs, v_cols, v_min_bound, v_max_bound, margin=1e-4
                    )
                    try:
                        solve_operand = normal_operand
                        allow_reg_ac_curv_h = (
                            iteration >= 4
                            or step_damping > 0.0
                            or backtrack_streak > 0
                            or micro_step_streak > 0
                            or fullstep_osc_streak > 0
                        )
                        V_curv, has_any_curv = _build_hybrid_curvature_matrix(
                            x,
                            include_regular_ac_curv=allow_reg_ac_curv_h,
                        )
                        if has_any_curv and V_curv is not None:
                            solve_operand = hstack([normal_operand, V_curv], format="csc")
                            used_sw_curv = True
                        def _accept_undamped_scaled_hyb_step(dx_cand: np.ndarray) -> bool:
                            """无阻尼正定方向仅因局部幅值略超阈值时，保形缩放试算 1 步；若目标显著下降则放行。"""
                            if dx_cand.size != x.size or not np.all(np.isfinite(dx_cand)):
                                return False
                            if not np.isfinite(objective) or objective <= 1.0e-6:
                                return False
                            sc = 1.0
                            if v_cols.size:
                                mv = float(np.max(np.abs(dx_cand[v_cols])))
                                if mv > 0.35:
                                    sc = min(sc, 0.35 / mv)
                            if a_cols.size:
                                ma = float(np.max(np.abs(dx_cand[a_cols])))
                                if ma > 0.75:
                                    sc = min(sc, 0.75 / ma)
                            if sc < 0.05:
                                return False
                            cand_x_u = x + sc * dx_cand
                            if _hybrid_state_out_of_bounds(cand_x_u):
                                return False
                            self.evaluate(cand_x_u, measurements, out=cand_z_est)
                            self._measurement_residual(z, cand_z_est, measurements, out=cand_residual)
                            cand_obj_u = self._weighted_objective(weight, cand_residual)
                            return bool(np.isfinite(cand_obj_u) and cand_obj_u < 0.75 * objective)

                        if pinned_cols.size > 0:
                            dx_pin, pin_ok, step_damping, _used_pin_lm_h = solve_box_pinned_with_lm_guard(
                                solve_operand,
                                None,
                                rhs,
                                pinned_cols,
                                step_damping=step_damping,
                                box_pin_cache=box_pin_cache,
                                needs_lm_guard_fn=_hybrid_dx_needs_lm_guard,
                                constraint_col_mask=hyb_constraint_col_mask,
                                lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                                accept_undamped_fn=_accept_undamped_scaled_hyb_step,
                            )
                            if _used_pin_lm_h:
                                used_lm_guard_step = True
                            if pin_ok:
                                dx = dx_pin
                                normal_factor_diag = None
                                solved_via_aat = True
                                used_box_pin_step = True
                                active_step_solver_h = box_pin_cache.get("solver")
                            else:
                                pinned_cols = np.empty(0, dtype=np.intp)
                        if not used_box_pin_step:
                            eff_aat_solver = aat_solver
                            if used_sw_curv:
                                if curv_aat_solver is None:
                                    curv_aat_solver = CholmodAAtNormalEquationSolver(
                                        assume_fixed_pattern=False, two_level_factorization=True
                                    )
                                eff_aat_solver = curv_aat_solver
                            _prev_damp_hyb = step_damping
                            if eff_aat_solver is aat_solver:
                                aat_factor_touched = True
                            dx, normal_factor_diag, step_damping, _aat_ok_h, _spd_fail_h, _used_aat_lm_h = solve_aat_with_lm_guard(
                                eff_aat_solver,
                                solve_operand,
                                rhs,
                                step_damping=step_damping,
                                n_state=self.n_state,
                                needs_lm_guard_fn=_hybrid_dx_needs_lm_guard,
                                constraint_col_mask=hyb_constraint_col_mask,
                                lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                                check_solved_before_guard=True,
                                accept_undamped_fn=_accept_undamped_scaled_hyb_step,
                            )
                            active_step_solver_h = eff_aat_solver
                            if _used_aat_lm_h:
                                used_lm_guard_step = True
                            if _aat_ok_h:
                                solved_via_aat = True
                            if _prev_damp_hyb == 0.0:
                                last_undamped_spd_failed = _spd_fail_h
                    except Exception:
                        use_aat_normal_solver = False
                        aat_solver = None
                        aat_plan = None
                        normal_operand = None
                        active_step_solver_h = None
                        used_sw_curv = False
                        used_box_pin_step = False
                        pinned_cols = np.empty(0, dtype=np.intp)
                    if start is not None:
                        self._record_profile_time("solve.linear_solve", time.perf_counter() - start)

                if not solved_via_aat:
                    if normal_pattern is None and is_sparse_matrix(H):
                        normal_pattern = _normal_equation_structural_pattern(H)
                        if active_measurement_run:
                            self._active_normal_pattern = normal_pattern
                        if observability_cache is not None:
                            observability_cache["normal_pattern"] = normal_pattern
                    if weighted_residual is not None:
                        np.multiply(weight, residual, out=weighted_residual)
                    start = time.perf_counter() if self.profile_enabled else None
                    gain, rhs = build_normal_equations(
                        H,
                        residual,
                        weight,
                        uniform_weight=uniform_weight,
                        weights_are_uniform=weights_are_uniform,
                        weighted_residual=weighted_residual,
                        normal_pattern=normal_pattern,
                        assume_normal_pattern_matches=active_measurement_run,
                    )
                    if start is not None:
                        self._record_profile_time("solve.normal_equations", time.perf_counter() - start)
                    if self.matrix_dump_dir is not None:
                        self._dump_iteration_matrices(iteration, H, weight, gain)
                    start = time.perf_counter() if self.profile_enabled else None
                    cur_rhs_inf = float(np.max(np.abs(rhs))) if rhs.size else 0.0
                    step_damping = float(force_lm_damping)
                    solve_gain = gain
                    if solve_gain is not None:
                        allow_reg_ac_curv_h = (
                            iteration >= 4
                            or step_damping > 0.0
                            or backtrack_streak > 0
                            or micro_step_streak > 0
                            or fullstep_osc_streak > 0
                        )
                        V_curv, has_any_curv = _build_hybrid_curvature_matrix(
                            x,
                            include_regular_ac_curv=allow_reg_ac_curv_h,
                        )
                        if has_any_curv and V_curv is not None:
                            curv_term = V_curv @ V_curv.T
                            solve_gain = (
                                (solve_gain + curv_term).tocsc()
                                if is_sparse_matrix(solve_gain)
                                else (solve_gain + curv_term.toarray())
                            )
                            used_sw_curv = True
                    pinned_cols = detect_active_box_pinned_cols(
                        x, rhs, v_cols, v_min_bound, v_max_bound, margin=1e-4
                    )
                    if pinned_cols.size > 0 and solve_gain is not None:
                        dx_pin, pin_ok, step_damping, _used_pin_lm_g = solve_box_pinned_with_lm_guard(
                            None,
                            solve_gain,
                            rhs,
                            pinned_cols,
                            step_damping=step_damping,
                            box_pin_cache=box_pin_cache,
                            needs_lm_guard_fn=_hybrid_dx_needs_lm_guard,
                            lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder(),
                        )
                        if _used_pin_lm_g:
                            used_lm_guard_step = True
                        if pin_ok:
                            dx = dx_pin
                            normal_factor_diag = None
                            used_box_pin_step = True
                        else:
                            pinned_cols = np.empty(0, dtype=np.intp)
                    if not used_box_pin_step:
                        _prev_damp_ns_h = float(step_damping)
                        dx, normal_factor_diag = normal_solver.solve(
                            solve_gain,
                            rhs,
                            return_factor_diag=final_diagnostics,
                            damping=step_damping,
                        )
                        _ns_undamped_ok = bool(dx.size == self.n_state and (dx.size == 0 or np.all(np.isfinite(dx))))
                        if _prev_damp_ns_h == 0.0:
                            last_undamped_spd_failed = not _ns_undamped_ok
                        if step_damping == 0.0 and _hybrid_dx_needs_lm_guard(dx, strict_step=True):
                            for beta_try in tr_ctrl.lm_guard_damping_ladder():
                                dx_lm, diag_lm = normal_solver.solve(
                                    solve_gain,
                                    rhs,
                                    return_factor_diag=final_diagnostics,
                                    damping=beta_try,
                                )
                                if dx_lm.size == dx.size and np.all(np.isfinite(dx_lm)):
                                    dx = dx_lm
                                    normal_factor_diag = diag_lm
                                    step_damping = beta_try
                                    used_lm_guard_step = True
                                    if not _hybrid_dx_needs_lm_guard(dx, strict_step=False):
                                        break
                    if start is not None:
                        self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                    if dx.size and not np.all(np.isfinite(dx)):
                        diag_scale = 1.0
                        fallback_solver = NormalEquationSolver()
                        try:
                            if is_sparse_matrix(gain):
                                diag_values = np.asarray(gain.diagonal(), dtype=np.float64)
                                finite_diag = diag_values[np.isfinite(diag_values) & (diag_values > 0.0)]
                                if finite_diag.size:
                                    diag_scale = float(np.median(finite_diag))
                                identity = sparse_eye(gain.shape[0], format="csc", dtype=np.float64)
                                for damping_factor in (1e-10, 1e-8, 1e-6, 1e-4):
                                    damped_gain = gain + identity * (diag_scale * damping_factor)
                                    dx_candidate, normal_factor_diag = fallback_solver.solve(
                                        damped_gain,
                                        rhs,
                                        return_factor_diag=final_diagnostics,
                                    )
                                    if dx_candidate.size == 0 or np.all(np.isfinite(dx_candidate)):
                                        dx = dx_candidate
                                        step_damping = max(float(step_damping), float(diag_scale * damping_factor))
                                        self._record_profile_time("solve.damped_normal_fallback", damping_factor)
                                        break
                            else:
                                diag_values = np.diag(gain)
                                finite_diag = diag_values[np.isfinite(diag_values) & (diag_values > 0.0)]
                                if finite_diag.size:
                                    diag_scale = float(np.median(finite_diag))
                                for damping_factor in (1e-10, 1e-8, 1e-6, 1e-4):
                                    damped_gain = np.array(gain, dtype=np.float64, copy=True)
                                    damped_gain[np.diag_indices_from(damped_gain)] += diag_scale * damping_factor
                                    dx_candidate, normal_factor_diag = fallback_solver.solve(
                                        damped_gain,
                                        rhs,
                                        return_factor_diag=final_diagnostics,
                                    )
                                    if dx_candidate.size == 0 or np.all(np.isfinite(dx_candidate)):
                                        dx = dx_candidate
                                        step_damping = max(float(step_damping), float(diag_scale * damping_factor))
                                        self._record_profile_time("solve.damped_normal_fallback", damping_factor)
                                        break
                        finally:
                            if hasattr(fallback_solver, "_reset_pardiso"):
                                try:
                                    fallback_solver._reset_pardiso()
                                except Exception:
                                    pass
                            if hasattr(fallback_solver, "_cholmod_factor"):
                                fallback_solver._cholmod_factor = None
                frozen_steps = 0
                wb_solver = None
                factor_is_current_weights = (not used_sw_curv) and (not used_box_pin_step) and (step_damping == 0.0)
                if factor_is_current_weights:
                    refined = refine_weighted_step(
                        H, weight, residual, dx,
                        reject=lambda d: _hybrid_dx_needs_lm_guard(d) or _hybrid_state_out_of_bounds(x + d),
                    )
                    if refined is not dx:
                        dx = refined
                        factor_is_current_weights = False
                if dx.size and not np.all(np.isfinite(dx)):
                    final_quantities_current = False
                    break
                max_correction = float(np.max(np.abs(dx))) if dx.size else 0.0
                gn_step_raw = max_correction
                last_factor_x_disp = max_correction

            last_solved_via_aat = solved_via_aat
            damped_kkt_ok = False
            if (
                not used_frozen_step
                and step_damping > 0.0
                and max_correction < 1e-3
                and rhs is not None
                and rhs.size > 0
            ):
                diag_g = None
                if solved_via_aat and normal_operand is not None:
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
            # 记录交直流 P-LBFGS 割线对并按需生成零额外分解拟二阶方向
            dx_plbfgs_hyb: Optional[np.ndarray] = None
            if not used_frozen_step and rhs is not None and rhs.size == self.n_state:
                hyb_free_mask = None
                if pinned_cols.size > 0:
                    hyb_free_mask = np.ones(self.n_state, dtype=bool)
                    hyb_free_mask[pinned_cols] = False
                hyb_plbfgs.observe(x, -rhs, active_mask=hyb_free_mask)
                _hyb_plbfgs_dx_floor = 5.0e-6 if int(self.n_state) < 2000 else 5.0e-3
                _hyb_plbfgs_ratio = 0.70 if int(self.n_state) < 2000 else 0.75
                if (
                    iteration >= 6
                    and hyb_plbfgs.pair_count >= 2
                    and active_step_solver_h is not None
                    and hasattr(active_step_solver_h, "solve_with_cached_factor_scaled")
                    and (
                        step_damping > 0.0
                        or backtrack_streak > 0
                        or fullstep_osc_streak > 0
                        or (np.isfinite(prev_max_correction) and prev_max_correction > _hyb_plbfgs_dx_floor and max_correction >= _hyb_plbfgs_ratio * prev_max_correction)
                    )
                ):
                    dx_plbfgs_hyb = hyb_plbfgs.compute_direction(
                        -rhs,
                        active_step_solver_h.solve_with_cached_factor_scaled,
                        active_mask=hyb_free_mask,
                    )
            # 物理信赖域步长限幅：防止单步过冲把盲节点电压或相角推入非物理发散区域
            step_scale = 1.0
            if v_cols.size and dx.size:
                max_v_dx = float(np.max(np.abs(dx[v_cols])))
                if max_v_dx > 0.35:
                    step_scale = min(step_scale, 0.35 / max_v_dx)
            if a_cols.size and dx.size:
                max_a_dx = float(np.max(np.abs(dx[a_cols])))
                if max_a_dx > 0.75:
                    step_scale = min(step_scale, 0.75 / max_a_dx)
            base_step_scale = step_scale
            accepted = False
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
            sw_large_arc_h = False
            if ac_sub is not None and hyb_n_sw > 0 and hyb_sw_i_pos.size == hyb_n_sw and a_cols.size > 0:
                sw_mag_h = float(
                    np.max(
                        np.hypot(
                            x[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw],
                            x[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw],
                        )
                    )
                )
                da_step_h = float(np.max(np.abs(dx[a_cols]))) * base_step_scale
                if (sw_mag_h >= 10.0 and da_step_h >= 0.04) or (sw_mag_h >= 100.0 and sw_mag_h * da_step_h >= 1.0):
                    sw_large_arc_h = True
            ls_slope = (
                -float(np.dot(rhs, dx))
                if (not used_frozen_step and rhs is not None and rhs.size == dx.size)
                else 0.0
            )
            max_ls_trials = 1 if (used_frozen_step and not used_woodbury_step) else 16
            so2_gp_tried_h = 0
            so2_gp_budget_h = 2
            for _attempt in range(max_ls_trials):
                candidate = x + step_scale * dx
                cand_wrapped = _wrap_hyb_angles_s1(candidate)
                if _hybrid_state_out_of_bounds(candidate):
                    oob_candidates += 1
                    # 严禁为避开单个越界节点把全局步长压成贴墙微步空转：最多折半 3 次即尝试内点分数保正投影+SO(2)/精确GP接入
                    if oob_candidates >= 3:
                        if (
                            boundary_proj_streak < 6
                            and v_cols.size
                        ):
                            proj_scales = (base_step_scale, step_scale) if base_step_scale > step_scale * 1.01 else (step_scale,)
                            prev_v_s = x[v_cols]
                            v_frac_lo_h = np.maximum(v_min_bound + 1e-4, 0.5 * prev_v_s)
                            v_frac_hi_h = np.minimum(v_max_bound - 1e-4, 1.5 * prev_v_s)
                            for ps in proj_scales:
                                proj_cand = x + ps * dx
                                proj_wrapped = _wrap_hyb_angles_s1(proj_cand)
                                pv = np.clip(proj_cand[v_cols], v_frac_lo_h, v_frac_hi_h)
                                proj_cand[v_cols] = np.clip(pv, v_min_bound + 1e-6, v_max_bound - 1e-6)
                                if not _hybrid_state_out_of_bounds(proj_cand):
                                    self.evaluate(proj_cand, measurements, out=cand_z_est)
                                    self._measurement_residual(z, cand_z_est, measurements, out=cand_residual)
                                    proj_obj = self._weighted_objective(weight, cand_residual)
                                    if hyb_pair_th.size > 0 and (
                                        (not np.isfinite(proj_obj)) or proj_obj >= objective - max(1e-12, 1e-5 * (abs(objective) + 1.0))
                                    ):
                                        cv_cand = retract_complex_voltage_step(
                                            x, dx, ps, hyb_pair_th, hyb_pair_v,
                                            other_v=hyb_other_v, v_min=v_min_bound, v_max=v_max_bound,
                                            a_min=a_min_bound, a_max=a_max_bound,
                                        )
                                        if not _hybrid_state_out_of_bounds(cv_cand):
                                            z_cv = np.empty_like(z_est)
                                            r_cv = np.empty_like(residual)
                                            self.evaluate(cv_cand, measurements, out=z_cv)
                                            self._measurement_residual(z, z_cv, measurements, out=r_cv)
                                            cv_obj = self._weighted_objective(weight, r_cv)
                                            if np.isfinite(cv_obj) and cv_obj < (proj_obj if np.isfinite(proj_obj) else np.inf):
                                                proj_cand = cv_cand
                                                cand_z_est[:] = z_cv
                                                cand_residual[:] = r_cv
                                                proj_obj = cv_obj
                                                proj_wrapped = bool(a_cols.size > 0 and np.any(np.abs(proj_cand[a_cols] - x[a_cols]) > 1.5))
                                    proj_used_gp_h = False
                                    if hyb_pq_cols.size > 0 and so2_gp_tried_h < so2_gp_budget_h and (
                                        (not np.isfinite(proj_obj)) or proj_obj >= objective - max(1e-12, 1e-5 * (abs(objective) + 1.0))
                                    ):
                                        so2_gp_tried_h += 1
                                        gp_res_h = _try_so2_and_exact_gp_hyb(x, proj_cand, min(objective, proj_obj) if np.isfinite(proj_obj) else objective)
                                        if gp_res_h is not None:
                                            proj_cand, z_gph, r_gph, proj_obj = gp_res_h
                                            cand_z_est[:] = z_gph
                                            cand_residual[:] = r_gph
                                            proj_used_gp_h = True
                                    if np.isfinite(proj_obj) and proj_obj < objective - max(1e-12, 1e-5 * (abs(objective) + 1.0)):
                                        new_v_s = proj_cand[v_cols]
                                        prev_wall = int(np.count_nonzero((prev_v_s <= v_min_bound + 1e-4) | (prev_v_s >= v_max_bound - 1e-4)))
                                        new_wall = int(np.count_nonzero((new_v_s <= v_min_bound + 1e-4) | (new_v_s >= v_max_bound - 1e-4)))
                                        x = proj_cand
                                        objective = proj_obj
                                        z_est, cand_z_est = cand_z_est, z_est
                                        residual, cand_residual = cand_residual, residual
                                        if active_weight_mask is not None:
                                            residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                                        else:
                                            residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                        accepted_step = ps
                                        used_boundary_proj = True
                                        used_angle_wrap = proj_wrapped
                                        used_so2_gp = proj_used_gp_h
                                        added_wall_nodes = new_wall > prev_wall
                                        boundary_proj_streak = 0 if added_wall_nodes else (boundary_proj_streak + 1)
                                        accepted = True
                                        break
                        break
                    step_scale *= 0.5
                    continue
                start = time.perf_counter() if self.profile_enabled else None
                self.evaluate(candidate, measurements, out=cand_z_est)
                if start is not None:
                    self._record_profile_time("solve.evaluate", time.perf_counter() - start)
                start = time.perf_counter() if self.profile_enabled else None
                self._measurement_residual(z, cand_z_est, measurements, out=cand_residual)
                candidate_objective = self._weighted_objective(weight, cand_residual)
                if start is not None:
                    self._record_profile_time("solve.residual_objective", time.perf_counter() - start)
                objective_tol = max(1e-12, 1e-10 * (abs(objective) + 1.0))
                if (
                    hyb_pq_cols.size > 0
                    and (not used_frozen_step)
                    and so2_gp_tried_h < so2_gp_budget_h
                    and (
                        sw_large_arc_h
                        or (not np.isfinite(candidate_objective))
                        or candidate_objective > objective + objective_tol
                        or (
                            _attempt == 0
                            and (
                                (iteration == 1 and objective > 1.0e2 and candidate_objective > 0.25 * objective)
                                or (max_correction >= 0.05 and candidate_objective > 0.85 * objective and objective > 1.0e-2)
                            )
                        )
                    )
                ):
                    so2_gp_tried_h += 1
                    ref_oh = candidate_objective if np.isfinite(candidate_objective) else objective
                    gp_need_h = (0.99 * ref_oh) if (np.isfinite(candidate_objective) and candidate_objective <= objective + objective_tol) else (objective + objective_tol)
                    gp_res_h = _try_so2_and_exact_gp_hyb(x, candidate, gp_need_h)
                    if gp_res_h is not None and gp_res_h[3] < gp_need_h:
                        candidate, z_gph, r_gph, candidate_objective = gp_res_h
                        cand_z_est[:] = z_gph
                        cand_residual[:] = r_gph
                        used_so2_gp = True
                if np.isfinite(candidate_objective) and candidate_objective <= objective + objective_tol:
                    if (
                        _attempt == 0
                        and dx_plbfgs_hyb is not None
                        and candidate_objective > 0.25 * objective
                        and objective > 1.0e-6
                    ):
                        sc_lb = 1.0
                        if v_cols.size:
                            mv_lb = float(np.max(np.abs(dx_plbfgs_hyb[v_cols])))
                            if mv_lb > 0.35:
                                sc_lb = min(sc_lb, 0.35 / mv_lb)
                        if a_cols.size:
                            ma_lb = float(np.max(np.abs(dx_plbfgs_hyb[a_cols])))
                            if ma_lb > 0.75:
                                sc_lb = min(sc_lb, 0.75 / ma_lb)
                        best_lb_h = None
                        best_lb_o = candidate_objective
                        z_lb_t = np.empty_like(z_est)
                        r_lb_t = np.empty_like(residual)
                        for al_lb in (sc_lb, 0.5 * sc_lb):
                            c_lb = x + al_lb * dx_plbfgs_hyb
                            w_lb = _wrap_hyb_angles_s1(c_lb)
                            if _hybrid_state_out_of_bounds(c_lb):
                                continue
                            self.evaluate(c_lb, measurements, out=z_lb_t)
                            self._measurement_residual(z, z_lb_t, measurements, out=r_lb_t)
                            o_lb = self._weighted_objective(weight, r_lb_t)
                            _hyb_plbfgs_rel_tol = 1.0e-10 if int(self.n_state) < 2000 else 1.0e-6
                            if np.isfinite(o_lb) and o_lb < best_lb_o - max(1.0e-12, _hyb_plbfgs_rel_tol * (abs(objective) + 1.0)):
                                best_lb_o = o_lb
                                best_lb_h = (c_lb, z_lb_t.copy(), r_lb_t.copy(), o_lb, w_lb)
                                break
                        if best_lb_h is not None:
                            candidate, z_lb_w, r_lb_w, candidate_objective, cand_wrapped = best_lb_h
                            cand_z_est[:] = z_lb_w
                            cand_residual[:] = r_lb_w
                            used_plbfgs_step = True
                        else:
                            hyb_plbfgs.shrink_oldest()
                    x = candidate
                    objective = candidate_objective
                    # Swap the accepted candidate buffers into the main role.
                    z_est, cand_z_est = cand_z_est, z_est
                    residual, cand_residual = cand_residual, residual
                    if active_weight_mask is not None:
                        residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                    else:
                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                    accepted_step = step_scale
                    used_angle_wrap = cand_wrapped
                    accepted = True
                    break
                if _attempt == 0 and dx_plbfgs_hyb is not None:
                    sc_lb = 1.0
                    if v_cols.size:
                        mv_lb = float(np.max(np.abs(dx_plbfgs_hyb[v_cols])))
                        if mv_lb > 0.35:
                            sc_lb = min(sc_lb, 0.35 / mv_lb)
                    if a_cols.size:
                        ma_lb = float(np.max(np.abs(dx_plbfgs_hyb[a_cols])))
                        if ma_lb > 0.75:
                            sc_lb = min(sc_lb, 0.75 / ma_lb)
                    z_lb_t = np.empty_like(z_est)
                    r_lb_t = np.empty_like(residual)
                    lb_rescued_h = False
                    for al_lb in (sc_lb, 0.5 * sc_lb):
                        c_lb = x + al_lb * dx_plbfgs_hyb
                        w_lb = _wrap_hyb_angles_s1(c_lb)
                        if _hybrid_state_out_of_bounds(c_lb):
                            continue
                        self.evaluate(c_lb, measurements, out=z_lb_t)
                        self._measurement_residual(z, z_lb_t, measurements, out=r_lb_t)
                        o_lb = self._weighted_objective(weight, r_lb_t)
                        if np.isfinite(o_lb) and o_lb <= objective + objective_tol:
                            x = c_lb
                            objective = o_lb
                            z_est[:] = z_lb_t
                            residual[:] = r_lb_t
                            if active_weight_mask is not None:
                                residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                            else:
                                residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                            accepted_step = al_lb
                            used_angle_wrap = w_lb
                            used_plbfgs_step = True
                            accepted = True
                            lb_rescued_h = True
                            break
                    if lb_rescued_h:
                        break
                    hyb_plbfgs.shrink_oldest()
                if not np.isfinite(candidate_objective):
                    nonfinite_candidates += 1
                    if nonfinite_candidates >= 4:
                        break
                    step_scale *= 0.5
                    continue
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
                if force_lm_damping < 100.0 and ((solved_via_aat and aat_solver is not None) or gain is not None):
                    if curvature_damping_active and step_damping > 0.0:
                        step_solver_lm = (
                            box_pin_cache.get("solver")
                            if used_box_pin_step
                            else ((curv_aat_solver if used_sw_curv else aat_solver) if solved_via_aat else normal_solver)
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
                    slow_micro_streak = 0
                    fullstep_osc_streak = 0
                    backtrack_streak = 0
                    prev_step_accepted = False
                    continue
                # 阻尼已达上限 (100.0) 且任意微步均无法再降目标函数：若核心电压/相角处于健康边界内
                # 且有效无约束方向的归一化梯度极小（扣除紧贴 voltage_floor 且指向墙外的有效不等式约束分量），
                # 确认已到达局部极小驻点并优雅收敛
                if (
                    not _hybrid_state_out_of_bounds(x)
                    and max_correction <= 5e-3
                    and rhs is not None
                    and rhs.size > 0
                ):
                    diag_g_st = (
                        aat_solver.unregularized_diagonal()
                        if (
                            solved_via_aat
                            and aat_solver is not None
                            and not used_box_pin_step
                            and not used_sw_curv
                            and not used_frozen_step
                        )
                        else None
                    )
                    if diag_g_st is None and solved_via_aat and normal_operand is not None:
                        diag_g_st = sparse_row_sq_sum(normal_operand)
                    if diag_g_st is None and gain is not None:
                        diag_g_st = np.asarray(gain.diagonal() if is_sparse_matrix(gain) else np.diag(gain), dtype=np.float64).ravel()
                    if diag_g_st is not None and diag_g_st.size == rhs.size:
                        eff_rhs_st = rhs.copy()
                        if v_cols.size:
                            v_lo_eff_h = self._effective_voltage_min()
                            v_pin_lo = v_cols[(x[v_cols] <= v_lo_eff_h + 1e-3) & (eff_rhs_st[v_cols] < 0.0)]
                            v_pin_hi = v_cols[(x[v_cols] >= float(self.voltage_max) - 1e-3) & (eff_rhs_st[v_cols] > 0.0)]
                            if v_pin_lo.size:
                                eff_rhs_st[v_pin_lo] = 0.0
                            if v_pin_hi.size:
                                eff_rhs_st[v_pin_hi] = 0.0
                        scaled_vec_st = np.abs(eff_rhs_st) / np.maximum(diag_g_st, 1.0)
                        va_g_st = 0.0
                        if v_cols.size:
                            va_g_st = max(va_g_st, float(np.max(scaled_vec_st[v_cols])))
                        if a_cols.size:
                            va_g_st = max(va_g_st, float(np.max(scaled_vec_st[a_cols])))
                        if va_g_st <= max(5e-4, 500.0 * self.tol):
                            conv_tag_e[0] = True
                            converged = True
                final_quantities_current = factor_is_current_weights
                if verbose:
                    _print_iteration(iteration, objective, residual_inf, max_correction, step_scale, converged)
                break
            if _hybrid_state_out_of_bounds(x):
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
                def _eval_aa_hyb(x_try: np.ndarray) -> float:
                    self.evaluate(x_try, measurements, out=cand_z_est)
                    self._measurement_residual(z, cand_z_est, measurements, out=cand_residual)
                    return float(self._weighted_objective(weight, cand_residual))

                aa_res = try_anderson_extrapolation_step(
                    aa_accel,
                    x_before_step,
                    x,
                    cur_objective=objective,
                    step_ratio=aa_ratio,
                    damping=step_damping,
                    eval_obj_fn=_eval_aa_hyb,
                    allow_propose=(max_correction < 0.5),
                    out_of_bounds_fn=_hybrid_state_out_of_bounds,
                )
                if aa_res is not None:
                    x, objective = aa_res
                    z_est, cand_z_est = cand_z_est, z_est
                    residual, cand_residual = cand_residual, residual
                    objective_change = abs(previous_objective - objective)
                    if active_weight_mask is not None:
                        residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                    else:
                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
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
                    else ((curv_aat_solver if used_sw_curv else aat_solver) if solved_via_aat else normal_solver)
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
                lm_drop_hyb = clamp_favorable_lm_drop(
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
                    lm_drop_hyb,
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
                core_dx_lm = (
                    float(np.max(np.abs(dx[hyb_core_cols])))
                    if (hyb_core_cols.size > 0 and dx.size == self.n_state)
                    else float(max_correction)
                )
                good_quad_lm = (
                    accepted_step is not None
                    and accepted_step >= 0.95
                    and np.isfinite(_rho_lm)
                    and 0.75 <= float(_rho_lm) <= 1.25
                )
                if (
                    curvature_damping_active
                    and max_correction > 1.65 * last_step_max_correction
                    and max_correction > 1.0
                    and (core_dx_lm > 0.20 or not good_quad_lm)
                ):
                    # 仅当非线性核心势态 (V, θ) 逆势剧烈膨胀或二次模型增益比失配时才判定为逼近负曲率共振奇点；
                    # 避免将核心已稳态 (core_dx <= 0.2) 且 ρ≈1 的线性功率列健康信赖域释放误判为共振而反复打回阻尼
                    force_lm_damping = min(10.0, max(float(force_lm_damping), float(step_damping) * 1.5, 1.0e-2))
                if force_lm_damping <= 0.0:
                    curvature_damping_active = False
                    backtrack_streak = 0
                    fullstep_osc_streak = 0
                    hyb_micro_damp_streak = 0
                elif (
                    force_lm_damping > 0.0
                    and accepted_step is not None
                    and accepted_step >= 0.95
                    and objective < previous_objective
                    and max_correction <= 1.05 * last_step_max_correction
                    and (
                        force_lm_damping <= 1.0e-3
                        or (force_lm_damping <= 2.0 and core_dx_lm <= 2.5e-2)
                    )
                ):
                    hyb_micro_damp_streak += 1
                    need_h_md = 4 if (force_lm_damping > 1.0e-3 and core_dx_lm <= 2.5e-2) else 6
                    if hyb_micro_damp_streak >= need_h_md and hyb_micro_damp_resets < 6:
                        if force_lm_damping <= 1.0e-5:
                            force_lm_damping = 0.0
                            curvature_damping_active = False
                            backtrack_streak = 0
                            fullstep_osc_streak = 0
                            tr_ctrl.reset()
                        else:
                            force_lm_damping = max(force_lm_damping * 0.05, 1.0e-6)
                            tr_ctrl._last_safe_nonzero = min(tr_ctrl._last_safe_nonzero, force_lm_damping)
                        hyb_micro_damp_streak = 0
                        hyb_micro_damp_resets += 1
                else:
                    hyb_micro_damp_streak = 0
                if abs(new_d - step_damping) > max(1e-12, 0.05 * max(new_d, step_damping)):
                    prev_step_accepted = False
            elif used_lm_guard_step and step_damping > 0.0:
                # 连续 3 步无阻尼方向触发 LM 护栏拦截时，正式移交信赖域控制器管控，杜绝每轮双倍分解与阻尼清零循环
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

            # 固定核心非线性态 (V_ac, theta_ac, I_sw, V_dc) 的显式功率辅助子块精确最小二乘闭合投影（Golub-Pereyra 可分离变量投影）：
            # 一步精确消去盲区同母线多发荷/负荷差模方向在弱伪量测或 LM 阻尼压制下的巨幅摆动与长尾慢漂移
            if (
                hyb_pq_cols.size > 0
                and (not used_so2_gp)
                and (step_damping > 0.0 or iteration >= 6)
                and H is not None
                and is_sparse_matrix(H)
                and dx.size == self.n_state
            ):
                core_max_h = float(np.max(np.abs(dx[hyb_core_cols]))) if hyb_core_cols.size else 0.0
                pq_max_h = float(np.max(np.abs(dx[hyb_pq_cols])))
                core_settled_pq_dom = core_max_h <= 8.0e-2 and pq_max_h > max(5.0 * core_max_h, 5.0e-3)
                if core_settled_pq_dom or (
                    (iteration % 3 == 0)
                    and (
                        (core_max_h <= 1.5e-2 and pq_max_h > max(2.5 * core_max_h, 8.0e-3))
                        or (core_max_h <= 8.0e-2 and pq_max_h > max(8.0 * core_max_h, 0.5))
                    )
                ):
                    gp_post_h = _try_so2_and_exact_gp_hyb(
                        x,
                        x,
                        objective - max(1e-12, 1e-10 * (abs(objective) + 1.0)),
                        rotate_sw=False,
                    )
                    if gp_post_h is not None:
                        x, z_gph, r_gph, objective = gp_post_h
                        z_est[:] = z_gph
                        residual[:] = r_gph
                        objective_change = abs(previous_objective - objective)
                        if active_weight_mask is not None:
                            residual_inf = (
                                float(np.linalg.norm(residual[active_weight_mask], np.inf))
                                if effective_n_meas
                                else 0.0
                            )
                        else:
                            residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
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
                if accepted_step < 0.05 and objective_change <= max(1e-12, 1e-4 * (abs(previous_objective) + 1.0)):
                    slow_micro_streak += 1
                    if slow_micro_streak >= 10 and ((solved_via_aat and aat_solver is not None) or gain is not None):
                        micro_cap = 100.0 if float(force_lm_damping) >= 9.9 else 10.0
                        force_lm_damping = min(micro_cap, max(float(force_lm_damping) * 5.0, 1.0))
                        curvature_damping_active = True
                        tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                        slow_micro_streak = 0
                        prev_step_accepted = False
                else:
                    slow_micro_streak = 0
                strong_drop_bt_h = (
                    np.isfinite(previous_objective)
                    and previous_objective > 1.0e-9
                    and objective <= 0.92 * previous_objective
                )
                backtrack_streak += 1 if strong_drop_bt_h else 4
                if backtrack_streak >= 12 and ((solved_via_aat and aat_solver is not None) or gain is not None):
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
                        and max_correction > 1e-3
                        and max_correction >= 0.85 * last_step_max_correction
                        and objective_change <= 1e-3 * (abs(previous_objective) + 1.0)
                    ):
                        fullstep_osc_streak += 1
                        if fullstep_osc_streak >= 4 and ((solved_via_aat and aat_solver is not None) or gain is not None):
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
            _hyb_small_free = (
                int(self.n_state) < 2000
                and iteration < max(eff_hyb_max_iter - 8, 12)
                and pinned_cols.size == 0
                and not bool(eff_bdr_coarse_stop or coarse_lb_sq is not None)
            )
            _hyb_curv_step_lim = 4.0e-5 if _hyb_small_free else 1e-3
            damped_kkt_stagnation_ok = (
                curvature_damping_active
                and step_damping > 0.0
                and cur_rhs_inf <= damped_kkt_tol
                and max_correction < _hyb_curv_step_lim
                and objective_change <= damped_obj_tol
            )
            if (
                curvature_damping_active
                and max_correction < _hyb_curv_step_lim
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
                        and max_correction < _hyb_curv_step_lim
                        and objective_change <= damped_obj_tol
                    ):
                        damped_kkt_stagnation_ok = True
                    elif (
                        curv_stagnation_streak >= (12 if cur_rhs_inf > 2e-3 else 40)
                        and (
                            accepted_step is None
                            or accepted_step < 0.5
                            or objective_change <= max(1e-10, 1e-6 * (abs(previous_objective) + 1.0))
                        )
                    ):
                        final_quantities_current = factor_is_current_weights
                        break
            elif max_correction >= _hyb_curv_step_lim:
                curv_stagnation_streak = 0
                curv_stagnation_best_g = np.inf
            # 极高盲区平底谷驻点检测
            if (
                not damped_kkt_stagnation_ok
                and curvature_damping_active
                and not used_frozen_step
                and step_damping > 0.0
                and max_correction < 5e-2
                and prev_rms_correction <= 1e-3
                and objective_change <= max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
                and rhs is not None
                and rhs.size > 0
            ):
                va_max_dx = 0.0
                if v_cols.size and dx.size:
                    va_max_dx = max(va_max_dx, float(np.max(np.abs(dx[v_cols]))))
                if a_cols.size and dx.size:
                    va_max_dx = max(va_max_dx, float(np.max(np.abs(dx[a_cols]))))
                if not v_cols.size and not a_cols.size:
                    va_max_dx = max_correction
                diag_g_fv = None
                if solved_via_aat and normal_operand is not None:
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
                    diag_g_fv = np.asarray(gain.diagonal() if is_sparse_matrix(gain) else np.diag(gain), dtype=np.float64).ravel()
                if diag_g_fv is not None and diag_g_fv.size == rhs.size:
                    scaled_vec = np.abs(rhs) / np.maximum(diag_g_fv, 1.0)
                    scaled_g = float(np.max(scaled_vec))
                    va_scaled_g = 0.0
                    if v_cols.size:
                        va_scaled_g = max(va_scaled_g, float(np.max(scaled_vec[v_cols])))
                    if a_cols.size:
                        va_scaled_g = max(va_scaled_g, float(np.max(scaled_vec[a_cols])))
                    if not v_cols.size and not a_cols.size:
                        va_scaled_g = scaled_g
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
            # 高阻尼微步平底谷检测：必须经投影盒约束 KKT 一阶最优性复验，严禁将高梯度回溯卡死误报为收敛
            if (
                (not damped_kkt_stagnation_ok)
                and step_damping >= 1.0
                and accepted_step is not None
                and (accepted_step * max_correction) <= 1e-2
                and objective_change <= max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
                and not _hybrid_state_out_of_bounds(x)
            ):
                high_damp_flat_streak += 1
                if high_damp_flat_streak >= 8 and H is not None and rhs is not None:
                    dg_hd = sparse_col_sq_sum(H, np.maximum(weight, 0.0))
                    if dg_hd.size == x.size and rhs.size == x.size:
                        core_cols_hd = (
                            np.concatenate([v_cols, a_cols])
                            if (v_cols.size > 0 and a_cols.size > 0)
                            else (v_cols if v_cols.size > 0 else (a_cols if a_cols.size > 0 else None))
                        )
                        va_k_hd, all_k_hd = projected_box_kkt_residual(
                            x, rhs, dg_hd, v_cols, v_min_bound, v_max_bound, core_cols=core_cols_hd, margin=5.0e-4
                        )
                        if (
                            np.isfinite(va_k_hd)
                            and np.isfinite(all_k_hd)
                            and va_k_hd <= max(5.0e-4, 500.0 * self.tol)
                            and all_k_hd <= max(5.0e-3, 5000.0 * self.tol)
                        ):
                            damped_kkt_stagnation_ok = True
            else:
                high_damp_flat_streak = 0
            # 支柱 3：统一 Projected KKT 一阶最优性早停（无论是否带阻尼或贴墙，循环内外采用同一准则）
            va_max_dx_bk = 0.0
            if v_cols.size and dx.size:
                va_max_dx_bk = max(va_max_dx_bk, float(np.max(np.abs(dx[v_cols]))))
            if a_cols.size and dx.size:
                va_max_dx_bk = max(va_max_dx_bk, float(np.max(np.abs(dx[a_cols]))))
            if not v_cols.size and not a_cols.size:
                va_max_dx_bk = max_correction
            box_kkt_obj_tol = max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
            # 仅在非 BDR 粗解轮次且既无盒约束锁死又无阻尼受阻（健康自由全步推进中）时，
            # 禁止在 max_correction > 2*tol 时提前以宽松 KKT 截胡，放行再走 1~2 步二次收敛至 tol 以内。
            _hyb_is_coarse_now = bool(eff_bdr_coarse_stop or coarse_lb_sq is not None)
            _hyb_free_healthy = (
                (not _hyb_is_coarse_now)
                and (pinned_cols.size == 0)
                and (step_damping == 0.0)
                and (not curvature_damping_active)
                and (accepted_step is not None and accepted_step >= 0.5)
                and (np.isfinite(last_step_max_correction) and max_correction < 0.35 * last_step_max_correction)
            )
            _hyb_allow_early_box_kkt = (
                (not _hyb_free_healthy) or (max_correction <= 2.0 * self.tol)
            ) and ((not _hyb_small_free) or (max_correction <= max(4.0e-5, 40.0 * self.tol)))
            if (
                not damped_kkt_stagnation_ok
                and not used_frozen_step
                and _hyb_allow_early_box_kkt
                and va_max_dx_bk <= 2e-2
                and max_correction <= 0.1
                and objective_change <= box_kkt_obj_tol
                and rhs is not None
                and rhs.size == x.size
                and not _hybrid_state_out_of_bounds(x)
            ):
                box_kkt_stagnation_streak += 1
                need_bk_streak = 3 if objective_change <= damped_obj_tol else 5
                if box_kkt_stagnation_streak >= need_bk_streak:
                    # 在当前推进后的新状态 x 处现算独立稀疏 H_bk_cur 并恢复外层 H 缓冲，防止原地覆写共享 CSR 污染后续快照
                    from secore.se_math import (
                        _row_weighted_sparse_matrix as _rw_sp_hyb_bk,
                        clone_csr_data_shallow as _clone_csr_hyb_bk,
                    )

                    _hyb_bk_saved = H.data.copy() if (H is not None and is_sparse_matrix(H)) else None
                    H_bk_cur = _clone_csr_hyb_bk(self.jacobian_sparse(x, measurements))
                    if (
                        _hyb_bk_saved is not None
                        and H is not None
                        and is_sparse_matrix(H)
                        and H.data.size == _hyb_bk_saved.size
                    ):
                        H.data[:] = _hyb_bk_saved
                    w_pos_bk = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                    sw_pos_bk = np.sqrt(w_pos_bk)
                    r_safe_bk = np.where(w_pos_bk > 0.0, residual, 0.0)
                    H_bk_sw = _rw_sp_hyb_bk(H_bk_cur, sw_pos_bk)
                    rhs_bk_cur = np.asarray(H_bk_sw.T @ (sw_pos_bk * r_safe_bk), dtype=np.float64).ravel()
                    diag_g_bk = sparse_col_sq_sum(H_bk_cur, w_pos_bk)
                    if diag_g_bk is not None and diag_g_bk.size == rhs_bk_cur.size and np.all(np.isfinite(rhs_bk_cur)):
                        core_cols_bk = (
                            np.concatenate([v_cols, a_cols])
                            if (v_cols.size and a_cols.size)
                            else (v_cols if v_cols.size else (a_cols if a_cols.size else None))
                        )
                        v_lo_eff_bk = self._effective_voltage_min()
                        va_g_bk, _ = projected_box_kkt_residual(
                            x, rhs_bk_cur, diag_g_bk, v_cols, v_lo_eff_bk, float(self.voltage_max), core_cols=core_cols_bk
                        )
                        aux_ok_bk = True
                        if core_cols_bk is not None and core_cols_bk.size < rhs_bk_cur.size:
                            aux_mask_bk = np.ones(rhs_bk_cur.size, dtype=bool)
                            aux_mask_bk[core_cols_bk] = False
                            aux_g_bk = float(np.max(np.abs(rhs_bk_cur[aux_mask_bk]) / np.maximum(diag_g_bk[aux_mask_bk], 1.0)))
                            aux_ok_bk = bool(aux_g_bk <= max(5e-3, 5000.0 * self.tol))
                        if va_g_bk <= max(1e-4, 100.0 * self.tol) and aux_ok_bk:
                            hyb_tan_ok, _ = verify_tangent_kkt_converged(
                                x,
                                rhs_bk_cur,
                                H_bk_cur,
                                w_pos_bk,
                                v_cols,
                                v_lo_eff_bk,
                                float(self.voltage_max),
                                core_cols=core_cols_bk,
                                tol=self.tol,
                                box_pin_cache=box_pin_cache,
                                step_tol_mul=500.0,
                                aux_tol_mul=5000.0,
                                obj_cur=float(objective),
                            )
                            if hyb_tan_ok:
                                damped_kkt_stagnation_ok = True
            else:
                box_kkt_stagnation_streak = 0
            practically_converged = (
                (used_frozen_step or step_damping == 0.0 or damped_kkt_ok)
                and max_correction < 2.0 * self.tol
                and objective_change <= stagnation_tol
            ) or damped_kkt_stagnation_ok
            if verbose:
                _print_iteration(iteration, objective, residual_inf, max_correction, accepted_step, False)
            if (max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok)) or practically_converged:
                conv_tag_e[0] = not (max_correction < self.tol and (used_frozen_step or step_damping == 0.0 or damped_kkt_ok))
                converged = True
                if (
                    factor_is_current_weights
                    and last_solved_via_aat
                    and aat_solver is not None
                    and aat_solver.last_cholmod_factor is not None
                    and last_factor_x_disp <= 5e-2
                ):
                    final_quantities_current = True
                break
            in_hyb_coarse_phase = bool(eff_bdr_coarse_stop or coarse_lb_sq is not None)
            if np.isfinite(objective):
                hyb_obj_window.append(float(objective))
            _n_act_hom_h = max(int(effective_n_meas) if effective_n_meas else int(weight.size), 1)
            _hyb_hom_thr = scaled_chi2_anomaly_threshold(weight)
            _hyb_coarse_deadlock = bool(
                in_hyb_coarse_phase
                and np.isfinite(objective)
                and (2.0 * objective / float(_n_act_hom_h)) > _hyb_hom_thr
                and (pinned_cols.size > 0 or step_damping >= 1.0e-2 or max_correction > 5.0e-3)
            )
            if (
                not hyb_homotopy_restart_done
                and (not in_hyb_coarse_phase or _hyb_coarse_deadlock)
                and self.flat_start
                and x0 is None
                and hyb_constraint_col_mask is not None
                and iteration >= 18
                and np.isfinite(objective)
                and (2.0 * objective / float(_n_act_hom_h)) > _hyb_hom_thr
                and (
                    step_damping >= 1.0e-2
                    or pinned_cols.size > 0
                    or max_correction > 5.0e-3
                    or (len(hyb_obj_window) >= 6 and objective > 0.85 * hyb_obj_window[-6])
                )
            ):
                hom_res_h = _try_hyb_zi_homotopy_restart(objective)
                if hom_res_h is not None:
                    x, z_h_new, r_h_new, objective = hom_res_h
                    z_est[:] = z_h_new
                    residual[:] = r_h_new
                    if eff_hyb_max_iter - iteration < 12:
                        eff_hyb_max_iter = min(int(self.max_iter), iteration + 12)
                    if active_weight_mask is not None:
                        residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                    else:
                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                    force_lm_damping = 0.0
                    curvature_damping_active = False
                    tr_ctrl.reset()
                    aa_accel.reset()
                    hyb_plbfgs.reset()
                    if box_pin_cache.get("solver") is not None:
                        try:
                            box_pin_cache["solver"]._reset_pardiso()
                        except Exception:
                            pass
                    box_pin_cache.clear()
                    box_pin_cache["two_level_factorization"] = True
                    backtrack_streak = 0
                    micro_step_streak = 0
                    slow_micro_streak = 0
                    fullstep_osc_streak = 0
                    boundary_proj_streak = 0
                    lm_guard_streak = 0
                    curv_stagnation_streak = 0
                    curv_stagnation_best_g = np.inf
                    flat_valley_streak = 0
                    box_kkt_stagnation_streak = 0
                    micro_damp_full_streak = 0
                    micro_damp_resets = 0
                    prev_step_accepted = False
                    continue
            # 后期强弯曲阻尼乒乓慢降区：触发冻结稳定预条件器 H_0 的零分解 P-LBFGS 尾部抛光（对齐 ac_se 预算，最多 4 次，带冷却退避）
            if (
                hyb_frozen_polish_count < 4
                and (iteration - hyb_last_polish_iter) >= 18
                and not in_hyb_coarse_phase
                and iteration >= 65
                and len(hyb_obj_window) >= 12
                and np.isfinite(objective)
                and objective > 0.985 * hyb_obj_window[-11]
                and max_correction > self.tol
                and not _hybrid_state_out_of_bounds(x)
            ):
                _pol_beta_h = (1.0e-2, 5.0e-2, 1.0e-1, 2.0e-1)[min(hyb_frozen_polish_count, 3)]
                hyb_frozen_polish_count += 1
                hyb_last_polish_iter = iteration
                _obj_before_hpol = float(objective)

                def _eval_zr_hyb_pol(xv: np.ndarray):
                    zt = np.empty_like(z_est)
                    rt = np.empty_like(residual)
                    self.evaluate(xv, measurements, out=zt)
                    self._measurement_residual(z, zt, measurements, out=rt)
                    return zt, rt, float(self._weighted_objective(weight, rt))

                def _retract_sw_hyb_pol(xo: np.ndarray, xn: np.ndarray) -> None:
                    if ac_sub is not None and hyb_n_sw > 0 and hyb_sw_i_pos.size == hyb_n_sw:
                        th_o, _ = ac_sub._unpack_state(xo[: self.ac_n_state])
                        th_n, _ = ac_sub._unpack_state(xn[: self.ac_n_state])
                        dth_p = np.remainder((th_n[hyb_sw_i_pos] - th_o[hyb_sw_i_pos]) + np.pi, 2.0 * np.pi) - np.pi
                        if bool(np.any(np.abs(dth_p) > 1.0e-6)):
                            cr_p, sr_p = np.cos(dth_p), np.sin(dth_p)
                            ir0 = xo[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw]
                            ii0 = xo[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw]
                            # 精确一阶切合 SO(2) 李群回拉：I_new = (I_0 + ΔI_lin - j I_0 Δθ) e^{jΔθ}
                            # 泰勒展开至一阶严格等于 I_0 + ΔI_lin（保证严格下降性），同时精确消除大开关电流二阶向心弧偏
                            dr_body = (xn[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] - ir0) + ii0 * dth_p
                            di_body = (xn[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] - ii0) - ir0 * dth_p
                            br = ir0 + dr_body
                            bi = ii0 + di_body
                            xn[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] = br * cr_p - bi * sr_p
                            xn[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] = br * sr_p + bi * cr_p

                def _safe_jac_hyb_pol(xv: np.ndarray):
                    hp = self._jacobian_sparse_work(xv, measurements)
                    return clone_csr_data_shallow(hp) if is_sparse_matrix(hp) else hp

                _w_hp_pos = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                _n_hp_st = int(self.n_state)

                def _grad_hyb_pol(xv: np.ndarray, rv: np.ndarray, need_diag: bool):
                    Hg = self._jacobian_sparse_work(xv, measurements)
                    if not is_sparse_matrix(Hg) or int(Hg.shape[1]) != _n_hp_st:
                        return None
                    Hg_csr = Hg if getattr(Hg, "format", None) == "csr" else Hg.tocsr()
                    rhs_g = safe_weighted_normal_rhs(Hg_csr, _w_hp_pos, rv)
                    dg_g = sparse_col_sq_sum(Hg_csr, _w_hp_pos) if need_diag else None
                    return rhs_g, dg_g

                _cc_hp = getattr(self._jacobian_builder, "_cached_csr_matrix", None)
                _sd_hp = _cc_hp.data.copy() if (_cc_hp is not None and hasattr(_cc_hp, "data")) else None
                try:
                    pol_res_h = run_frozen_h0_plbfgs_polish(
                        x,
                        objective,
                        weight,
                        eval_zr_fn=_eval_zr_hyb_pol,
                        jac_fn=_safe_jac_hyb_pol,
                        grad_fn=_grad_hyb_pol,
                        v_cols=v_cols.astype(np.int64, copy=False),
                        a_cols=a_cols.astype(np.int64, copy=False),
                        v_min=v_min_bound,
                        v_max=v_max_bound,
                        oob_fn=_hybrid_state_out_of_bounds,
                        wrap_angles_fn=_wrap_hyb_angles_s1,
                        retract_fn=_retract_sw_hyb_pol if hyb_n_sw > 0 else None,
                        constraint_col_mask=hyb_constraint_col_mask,
                        gp_fn=(lambda xv, oc: _try_so2_and_exact_gp_hyb(xv, xv, oc, rotate_sw=False)) if hyb_pq_cols.size > 0 else None,
                        beta=_pol_beta_h,
                        max_steps=45,
                        max_extend_steps=50,
                        max_reanchors=1,
                        memory=12,
                    )
                finally:
                    if _cc_hp is not None and _sd_hp is not None and _cc_hp.data.shape == _sd_hp.shape:
                        _cc_hp.data[:] = _sd_hp
                pol_updated_x_hyb = False
                if pol_res_h is not None:
                    x_p, z_p, r_p, o_p, kkt_p, core_dx_p = pol_res_h
                    x = x_p
                    z_est[:] = z_p
                    residual[:] = r_p
                    objective = o_p
                    if abs(_obj_before_hpol - float(o_p)) <= 5.0e-4 * max(abs(_obj_before_hpol), 1.0):
                        hyb_polish_stall_count += 1
                        hyb_last_polish_iter = iteration + 18
                    else:
                        hyb_polish_stall_count = 0
                    if active_weight_mask is not None:
                        residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                    else:
                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                    pol_updated_x_hyb = True
                    aa_accel.reset()
                    hyb_plbfgs.reset()
                    prev_step_accepted = False
                    final_quantities_current = False
                    factor_is_current_weights = False
                    wb_solver = None
                    gain = None
                    last_factor_x_disp = float("inf")
                    if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                        aat_solver.invalidate_cached_factor()
                    normal_solver._last_superlu_factor = None
                    _hyb_pol_dx_lim = 4.0e-5 if _hyb_small_free else 5.0e-3
                    if (
                        np.isfinite(kkt_p)
                        and kkt_p <= max(5.0e-5, 50.0 * self.tol)
                        and np.isfinite(core_dx_p)
                        and core_dx_p <= _hyb_pol_dx_lim
                        and not _hybrid_state_out_of_bounds(x)
                    ):
                        conv_tag_e[0] = True
                        converged = True
                        max_correction = min(max_correction, max(kkt_p, core_dx_p))
                        break
                else:
                    hyb_polish_stall_count += 1
                    hyb_last_polish_iter = iteration + 18
            else:
                pol_updated_x_hyb = False
            if (
                in_hyb_coarse_phase
                and not used_woodbury_step
                and H is not None
                and not _hybrid_state_out_of_bounds(x)
            ):
                if check_inexact_bdr_newton_stop(
                    iteration,
                    max_correction,
                    prev_rms_correction,
                    objective_change,
                    objective,
                    residual,
                    weight,
                    non_protected_mask=hyb_bdr_non_prot,
                    base_threshold=float(self.params.bad_threshold),
                    min_iter=10,
                    plateau_state=_bdr_plateau_state,
                ):
                    hyb_bdr_inexact_streak += 1
                    if hyb_bdr_inexact_streak >= 2:
                        hyb_bdr_inexact_stopped = True
                        final_quantities_current = bool(
                            (not pol_updated_x_hyb)
                            and factor_is_current_weights
                            and step_damping == 0.0
                            and (not curvature_damping_active)
                            and last_factor_x_disp <= 5.0e-2
                            and last_solved_via_aat
                            and aat_solver is not None
                            and aat_solver.last_cholmod_factor is not None
                        )
                        break
                else:
                    hyb_bdr_inexact_streak = 0
            if iteration >= 18 and np.isfinite(objective):
                rel_obj_chg = abs(float(objective_change)) / max(abs(float(objective)), 1.0)
                zi_hyb_nf_ok = bool(nf_hyb_zi_rows.size == 0 or float(np.max(np.abs(residual[nf_hyb_zi_rows]))) <= 5.0e-3)
                if in_hyb_coarse_phase:
                    if rel_obj_chg <= 2.0e-4 and prev_rms_correction <= 2.5e-2 and max_correction <= 5.0e-2 and zi_hyb_nf_ok:
                        noise_floor_streak += 1
                        if noise_floor_streak >= 5 and iteration >= 22:
                            coarse_stopped = True
                            final_quantities_current = bool(
                                (not pol_updated_x_hyb)
                                and factor_is_current_weights
                                and not used_box_pin_step
                                and step_damping == 0.0
                                and last_solved_via_aat
                                and aat_solver is not None
                                and aat_solver.last_cholmod_factor is not None
                            )
                            break
                    else:
                        noise_floor_streak = 0
                elif (
                    iteration >= 32
                    and (not pol_updated_x_hyb)
                    and rel_obj_chg <= 5.0e-6
                    and prev_rms_correction <= 3.0e-4
                    and max_correction <= 2.5e-2
                    and zi_hyb_nf_ok
                    and not _hybrid_state_out_of_bounds(x)
                ):
                    va_nf_ok = False
                    if rhs is not None and rhs.size == x.size and H is not None and is_sparse_matrix(H):
                        va_dx_nf = max(
                            float(np.max(np.abs(dx[v_cols]))) if (v_cols.size and dx.size) else 0.0,
                            float(np.max(np.abs(dx[a_cols]))) if (a_cols.size and dx.size) else 0.0,
                        )
                        if va_dx_nf <= 3.0e-3:
                            dg_nf = (
                                aat_solver.unregularized_diagonal()
                                if (
                                    solved_via_aat
                                    and aat_solver is not None
                                    and not used_box_pin_step
                                    and not used_sw_curv
                                    and not used_frozen_step
                                )
                                else None
                            )
                            if dg_nf is None:
                                dg_nf = sparse_col_sq_sum(H, weight)
                            if dg_nf.size == rhs.size:
                                _, all_kkt_nf = projected_box_kkt_residual(
                                    x, rhs, dg_nf, v_cols, self._effective_voltage_min(), float(self.voltage_max)
                                )
                                va_nf_ok = bool(all_kkt_nf <= max(2.0e-4, 200.0 * self.tol))
                    if va_nf_ok:
                        noise_floor_streak += 1
                        _hyb_nf_can_stop = (not _hyb_small_free) or (max_correction <= max(4.0e-5, 40.0 * self.tol))
                        if noise_floor_streak >= 5 and _hyb_nf_can_stop:
                            conv_tag_e[0] = True
                            converged = True
                            final_quantities_current = bool(
                                factor_is_current_weights
                                and last_solved_via_aat
                                and aat_solver is not None
                                and aat_solver.last_cholmod_factor is not None
                                and last_factor_x_disp <= 5e-2
                            )
                            break
                        if noise_floor_streak >= 5 and not _hyb_nf_can_stop:
                            noise_floor_streak = 0
                    else:
                        noise_floor_streak = 0
                else:
                    noise_floor_streak = 0
                    ref_lc_hyb = hyb_obj_window[-11] if len(hyb_obj_window) >= 11 else hyb_obj_window[0]
                    lc_hyb_chg = abs(ref_lc_hyb - float(objective)) / max(abs(ref_lc_hyb), 1.0)
                    if (
                        iteration >= 32
                        and (rel_obj_chg <= 5.0e-4 or lc_hyb_chg <= 5.0e-3)
                        and prev_rms_correction <= 2.5e-2
                        and max_correction >= self.tol
                    ):
                        hyb_limit_cycle_streak += 1
                        if hyb_limit_cycle_streak >= 8:
                            if _allow_curvature_stall_handoff:
                                hyb_curv_stall_exited = True
                                break
                            if weight.size == residual.size and not _hybrid_state_out_of_bounds(x):
                                _jb_hlc = self._jacobian_builder
                                _cc_hlc = getattr(_jb_hlc, "_cached_csr_matrix", None)
                                _sd_hlc = _cc_hlc.data.copy() if (_cc_hlc is not None and hasattr(_cc_hlc, "data")) else None
                                try:
                                    H_hlc_raw = self.jacobian_sparse(x, measurements)
                                    H_hlc = clone_csr_data_shallow(H_hlc_raw) if is_sparse_matrix(H_hlc_raw) else H_hlc_raw
                                finally:
                                    if _cc_hlc is not None and _sd_hlc is not None and _cc_hlc.data.shape == _sd_hlc.shape:
                                        _cc_hlc.data[:] = _sd_hlc
                                if H_hlc is not None and H_hlc.shape[0] == residual.size:
                                    rhs_hlc_raw = safe_weighted_normal_rhs(H_hlc, weight, residual)
                                    rhs_hlc = rhs_hlc_raw.copy()
                                    dg_hlc = sparse_col_sq_sum(H_hlc, weight)
                                    if rhs_hlc.size == x.size and dg_hlc.size == x.size:
                                        v_lo_eff_hlc = self._effective_voltage_min()
                                        if v_cols.size:
                                            rhs_hlc[v_cols[(x[v_cols] <= v_lo_eff_hlc + 1e-4) & (rhs_hlc[v_cols] < 0.0)]] = 0.0
                                            rhs_hlc[v_cols[(x[v_cols] >= float(self.voltage_max) - 1e-4) & (rhs_hlc[v_cols] > 0.0)]] = 0.0
                                        sv_hlc = np.abs(rhs_hlc) / np.maximum(dg_hlc, 1.0)
                                        va_g_hlc = max(
                                            float(np.max(sv_hlc[v_cols])) if v_cols.size else 0.0,
                                            float(np.max(sv_hlc[a_cols])) if a_cols.size else 0.0,
                                        )
                                        core_g_hlc = float(np.max(sv_hlc[hyb_core_cols])) if hyb_core_cols.size else va_g_hlc
                                        all_g_hlc = float(np.max(sv_hlc)) if sv_hlc.size else 0.0
                                        rms_g_hlc = float(np.sqrt(np.mean(sv_hlc * sv_hlc))) if sv_hlc.size else 0.0
                                        if va_g_hlc <= max(1e-4, 100.0 * self.tol) and (
                                            all_g_hlc <= max(5e-4, 500.0 * self.tol)
                                            or (
                                                core_g_hlc <= max(2e-4, 200.0 * self.tol)
                                                and rms_g_hlc <= max(5e-5, 50.0 * self.tol)
                                                and zi_hyb_nf_ok
                                            )
                                        ):
                                            va_cols_hlc = np.concatenate((v_cols, a_cols)).astype(np.intp, copy=False) if (v_cols.size or a_cols.size) else None
                                            tan_ok_hlc, tan_dx_hlc = verify_tangent_kkt_converged(
                                                x,
                                                rhs_hlc_raw,
                                                H_hlc,
                                                weight,
                                                v_cols,
                                                v_lo_eff_hlc,
                                                float(self.voltage_max),
                                                core_cols=va_cols_hlc,
                                                tol=self.tol,
                                                box_pin_cache=box_pin_cache,
                                                obj_cur=float(objective),
                                            )
                                            _hlc_step_est = max(va_g_hlc, core_g_hlc, tan_dx_hlc)
                                            _hlc_can_stop = (not _hyb_small_free) or (min(max_correction, _hlc_step_est) <= max(4.0e-5, 40.0 * self.tol))
                                            if tan_ok_hlc and _hlc_can_stop:
                                                conv_tag_e[0] = True
                                                converged = True
                                                max_correction = min(max_correction, _hlc_step_est)
                                                break
                                hyb_limit_cycle_streak = 4
                    else:
                        hyb_limit_cycle_streak = 0
                # 首次无界平启动陷入高残差伪谷深度停滞（连续 20 步几乎无降幅且已触发限幅环或中段抛光停滞）：
                # 就地提前尝试一次 2 步 Huber-IRLS 直流凸相角热启逃逸；仅当逃逸严格收敛且目标大幅改善才采纳返回，
                # 否则原子回滚并继续完成后续迭代与终局抛光，确保零收敛退化。
                if (
                    not hyb_dc_hot_tried
                    and not in_hyb_coarse_phase
                    and _max_iter_cap is None
                    and self.flat_start
                    and x0 is None
                    and not self._in_hyb_dc_hot_escape
                    and iteration >= 65
                    and len(hyb_obj_window) >= 21
                    and np.isfinite(objective)
                    and abs(hyb_obj_window[-21] - float(objective)) <= 5.0e-3 * max(abs(hyb_obj_window[-21]), 1.0)
                    and (hyb_limit_cycle_streak >= 8 or hyb_polish_stall_count >= 1)
                ):
                    _early_hyb_esc = _try_hyb_dc_hot_escape(
                        cur_converged=False,
                        require_strict_converged=True,
                    )
                    if _early_hyb_esc is not None:
                        return _early_hyb_esc
                if _allow_curvature_stall_handoff:
                    if rel_obj_chg <= 1.0e-2:
                        hyb_curv_stall_streak += 1
                    else:
                        hyb_curv_stall_streak = 0
                    ref_hyb_w = hyb_obj_window[-11] if len(hyb_obj_window) >= 11 else hyb_obj_window[0]
                    hyb_win_drop = abs(ref_hyb_w - float(objective)) / max(abs(ref_hyb_w), 1.0)
                    if check_residual_curvature_damping_stall(
                        iteration,
                        max_correction,
                        self.tol,
                        step_damping,
                        accepted_step,
                        hyb_curv_stall_streak,
                        hyb_win_drop,
                        residual,
                        weight,
                        tight_mask=hyb_tight_mask,
                        min_iter=32,
                        min_streak=8,
                        snr_gate=7.0,
                        min_outlier_u=11.0,
                        already_convexified_stage=(int(_allow_curvature_stall_handoff) >= 2),
                    ):
                        hyb_curv_stall_exited = True
                        break
            coarse_v_healthy = True
            if v_cols.size > 0:
                xv_c = x[v_cols]
                coarse_v_healthy = (
                    float(np.min(xv_c)) > float(v_min_bound) + 0.05
                    and float(np.max(xv_c)) < float(self.voltage_max) - 0.05
                )
            if (
                accepted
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
                    used_box_pin_step
                    or (
                        last_solved_via_aat
                        and aat_solver is not None
                        and (aat_solver.last_cholmod_factor is not None or bool(getattr(aat_solver, "_last_factor_scaled", False)))
                    )
                    or (normal_solver.last_linear_factor is not None)
                )
            ):
                # 前期仍存在大批显性大坏数据时，主体已稳定即可安全提前结束注定被废弃的尾部磨步；
                # 改用 sqrt(w) * |r| >= sqrt(coarse_lb_sq) 避免大残差平方上溢与 0.0 * Inf = NaN
                _w_cs_h = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                _r_cs_h = np.where(_w_cs_h > 0.0, np.abs(residual), 0.0)
                _lb_cs_h = math.sqrt(max(float(coarse_lb_sq), 0.0))
                strong_bad_cnt = int(
                    np.count_nonzero(
                        (np.sqrt(_w_cs_h) * _r_cs_h >= _lb_cs_h) & coarse_non_pseudo_mask
                    )
                )
                if strong_bad_cnt >= 10:
                    coarse_stopped = True
                    final_quantities_current = bool(
                        factor_is_current_weights and not used_box_pin_step and step_damping == 0.0
                    )
                    break

        if z_est_dirty:
            start = time.perf_counter() if self.profile_enabled else None
            self.evaluate(x, measurements, out=z_est)
            if start is not None:
                self._record_profile_time("solve.evaluate", time.perf_counter() - start)
            start = time.perf_counter() if self.profile_enabled else None
            self._measurement_residual(z, z_est, measurements, out=residual)
            objective = self._weighted_objective(weight, residual)
            act_w_mask_fin = weight > 0.0
            residual_inf = (
                float(np.linalg.norm(residual[act_w_mask_fin], np.inf))
                if (residual.size and np.any(act_w_mask_fin))
                else 0.0
            )
            if start is not None:
                self._record_profile_time("solve.final_residual_objective", time.perf_counter() - start)
        # 有界约束 KKT 驻点核验：仅针对非限步截断退出且确有阻尼/贴墙停滞的驻点，
        # 扣除紧贴物理墙且指向墙外的有效不等式约束分量后，核验核心与全状态归一化梯度均满足容差
        hit_hyb_iter_cap = bool(_max_iter_cap is not None and iteration >= eff_hyb_max_iter)
        v_lo_eff_hfin = self._effective_voltage_min()
        has_hyb_wall_pin = bool(
            v_cols.size
            and np.any(
                (x[v_cols] <= v_lo_eff_hfin + 1e-3)
                | (x[v_cols] >= float(self.voltage_max) - 1e-3)
            )
        )
        if (
            (not converged)
            and (not coarse_stopped)
            and (not hyb_bdr_inexact_stopped)
            and (not hyb_curv_stall_exited)
            and ((not hit_hyb_iter_cap) or (not eff_bdr_coarse_stop and iteration >= 24))
            and (curvature_damping_active or step_damping > 0.0 or has_hyb_wall_pin or (not eff_bdr_coarse_stop and iteration >= 24))
            and iteration >= 3
            and np.isfinite(objective)
            and (
                max_correction <= (0.15 if has_hyb_wall_pin else 5.0e-3)
                or force_lm_damping >= 100.0
                or (not eff_bdr_coarse_stop and prev_rms_correction <= 5.0e-3)
            )
            and not _hybrid_state_out_of_bounds(x)
        ):
            H_kkt_hyb = H if (final_quantities_current and H is not None) else self.jacobian_sparse(x, measurements)
            if H_kkt_hyb is not None and H_kkt_hyb.shape[0] == residual.size and weight.size == residual.size:
                rhs_chk_raw = safe_weighted_normal_rhs(H_kkt_hyb, weight, residual)
                rhs_chk = rhs_chk_raw.copy()
                dg_chk = sparse_col_sq_sum(H_kkt_hyb, weight)
                if rhs_chk.size == x.size and dg_chk.size == x.size:
                    if v_cols.size:
                        v_pin_lo = v_cols[(x[v_cols] <= v_lo_eff_hfin + 1e-4) & (rhs_chk[v_cols] < 0.0)]
                        v_pin_hi = v_cols[(x[v_cols] >= float(self.voltage_max) - 1e-4) & (rhs_chk[v_cols] > 0.0)]
                        if v_pin_lo.size:
                            rhs_chk[v_pin_lo] = 0.0
                        if v_pin_hi.size:
                            rhs_chk[v_pin_hi] = 0.0
                    sv_chk = np.abs(rhs_chk) / np.maximum(dg_chk, 1.0)
                    va_g_chk = 0.0
                    if v_cols.size:
                        va_g_chk = max(va_g_chk, float(np.max(sv_chk[v_cols])))
                    if a_cols.size:
                        va_g_chk = max(va_g_chk, float(np.max(sv_chk[a_cols])))
                    all_g_chk = float(np.max(sv_chk)) if sv_chk.size else 0.0
                    if va_g_chk <= max(1e-4, 100.0 * self.tol) and all_g_chk <= max(5e-4, 500.0 * self.tol):
                        va_cols_hfin = np.concatenate((v_cols, a_cols)).astype(np.intp, copy=False) if (v_cols.size or a_cols.size) else None
                        tan_ok_hfin, tan_dx_hfin = verify_tangent_kkt_converged(
                            x,
                            rhs_chk_raw,
                            H_kkt_hyb,
                            weight,
                            v_cols,
                            v_lo_eff_hfin,
                            float(self.voltage_max),
                            core_cols=va_cols_hfin,
                            tol=self.tol,
                            box_pin_cache=box_pin_cache,
                            step_tol_mul=5000.0,
                            aux_tol_mul=20000.0,
                            obj_cur=float(objective),
                        )
                        if tan_ok_hfin:
                            conv_tag_e[0] = True
                            converged = True
                            max_correction = min(max_correction, max(va_g_chk, all_g_chk, tan_dx_hfin))
        if (
            (not converged)
            and (not self._in_hyb_endgame_polish)
            and (not coarse_stopped)
            and (not hyb_bdr_inexact_stopped)
            and (not hyb_curv_stall_exited)
            and (not eff_bdr_coarse_stop)
            and (not _allow_curvature_stall_handoff)
            and (not _skip_terminal_alm)
            and (_max_iter_cap is None)
            and eff_hyb_max_iter >= 40
            and np.isfinite(objective)
            and not _hybrid_state_out_of_bounds(x)
        ):
            # 终局大残差负曲率谷底收尾（与 ACStateEstimator 对等，仅在主循环未收敛时触发，对已收敛算例零开销）：
            # 采用全对角均质阻尼 (constraint_col_mask=None) 打破零注入/换流器切平面锁死，直达有界 KKT 驻点
            def _eval_zr_hyb_eg(xv: np.ndarray):
                zt = np.empty_like(z_est)
                rt = np.empty_like(residual)
                self.evaluate(xv, measurements, out=zt)
                self._measurement_residual(z, zt, measurements, out=rt)
                return zt, rt, float(self._weighted_objective(weight, rt))

            def _retract_sw_hyb_eg(xo: np.ndarray, xn: np.ndarray) -> None:
                if ac_sub is not None and hyb_n_sw > 0 and hyb_sw_i_pos.size == hyb_n_sw:
                    th_o, _ = ac_sub._unpack_state(xo[: self.ac_n_state])
                    th_n, _ = ac_sub._unpack_state(xn[: self.ac_n_state])
                    dth_p = np.remainder((th_n[hyb_sw_i_pos] - th_o[hyb_sw_i_pos]) + np.pi, 2.0 * np.pi) - np.pi
                    if bool(np.any(np.abs(dth_p) > 1.0e-6)):
                        cr_p, sr_p = np.cos(dth_p), np.sin(dth_p)
                        ir0 = xo[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw]
                        ii0 = xo[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw]
                        dr_body = (xn[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] - ir0) + ii0 * dth_p
                        di_body = (xn[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] - ii0) - ir0 * dth_p
                        br = ir0 + dr_body
                        bi = ii0 + di_body
                        xn[hyb_sw_re0 : hyb_sw_re0 + hyb_n_sw] = br * cr_p - bi * sr_p
                        xn[hyb_sw_im0 : hyb_sw_im0 + hyb_n_sw] = br * sr_p + bi * cr_p

            def _safe_jac_hyb_eg(xv: np.ndarray):
                _jb = self._jacobian_builder
                _cc = getattr(_jb, "_cached_csr_matrix", None)
                _sd = _cc.data.copy() if (_cc is not None and hasattr(_cc, "data")) else None
                try:
                    hp = self.jacobian_sparse(xv, measurements)
                    return clone_csr_data_shallow(hp) if is_sparse_matrix(hp) else hp
                finally:
                    if _cc is not None and _sd is not None and _cc.data.shape == _sd.shape:
                        _cc.data[:] = _sd

            def _check_hyb_eg_stationary(xv: np.ndarray, rv: np.ndarray, cdx_v: float) -> Tuple[bool, float]:
                if _hybrid_state_out_of_bounds(xv) or not (np.isfinite(cdx_v) and cdx_v <= 5.0e-3):
                    return False, np.inf
                H_eg = _safe_jac_hyb_eg(xv)
                if not is_sparse_matrix(H_eg) or int(H_eg.shape[0]) != rv.size or int(H_eg.shape[1]) != xv.size:
                    return False, np.inf
                H_eg_csr = H_eg.tocsr()
                w_pos_eg = np.maximum(weight, 0.0)
                rhs_eg_raw = np.asarray(H_eg_csr.T @ (w_pos_eg * rv), dtype=np.float64).ravel()
                rhs_eg = rhs_eg_raw.copy()
                dg_eg = sparse_col_sq_sum(H_eg_csr, w_pos_eg)
                if v_cols.size:
                    v_p_lo = v_cols[(xv[v_cols] <= v_lo_eff_hfin + 5.0e-4) & (rhs_eg[v_cols] < 0.0)]
                    v_p_hi = v_cols[(xv[v_cols] >= float(self.voltage_max) - 5.0e-4) & (rhs_eg[v_cols] > 0.0)]
                    if v_p_lo.size:
                        rhs_eg[v_p_lo] = 0.0
                    if v_p_hi.size:
                        rhs_eg[v_p_hi] = 0.0
                sv_eg = np.abs(rhs_eg) / np.maximum(dg_eg, 1.0)
                va_k = 0.0
                if v_cols.size:
                    va_k = max(va_k, float(np.max(sv_eg[v_cols])))
                if a_cols.size:
                    va_k = max(va_k, float(np.max(sv_eg[a_cols])))
                all_k = float(np.max(sv_eg)) if sv_eg.size else 0.0
                ok_st = bool(
                    np.isfinite(va_k)
                    and np.isfinite(all_k)
                    and va_k <= max(1.0e-4, 100.0 * self.tol)
                    and all_k <= max(5.0e-3, 5000.0 * self.tol)
                )
                if ok_st:
                    va_cols_heg = np.concatenate((v_cols, a_cols)).astype(np.intp, copy=False) if (v_cols.size or a_cols.size) else None
                    obj_heg_cur = 0.5 * float(np.dot(w_pos_eg, rv * rv))
                    tan_ok_heg, _ = verify_tangent_kkt_converged(
                        xv,
                        rhs_eg_raw,
                        H_eg_csr,
                        w_pos_eg,
                        v_cols,
                        v_lo_eff_hfin,
                        float(self.voltage_max),
                        core_cols=va_cols_heg,
                        tol=self.tol,
                        box_pin_cache=box_pin_cache,
                        step_tol_mul=5000.0,
                        aux_tol_mul=20000.0,
                        pin_margin=5.0e-4,
                        obj_cur=obj_heg_cur,
                    )
                    ok_st = bool(tan_ok_heg)
                return ok_st, va_k

            hyb_core_eg = np.concatenate((v_cols, a_cols)).astype(np.intp, copy=False) if (v_cols.size or a_cols.size) else None
            _w_heg_pos = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
            _n_heg_st = int(self.n_state)

            def _grad_hyb_eg(xv: np.ndarray, rv: np.ndarray, need_diag: bool):
                Hg = self._jacobian_sparse_work(xv, measurements)
                if not is_sparse_matrix(Hg) or int(Hg.shape[1]) != _n_heg_st:
                    return None
                Hg_csr = Hg if getattr(Hg, "format", None) == "csr" else Hg.tocsr()
                rhs_g = safe_weighted_normal_rhs(Hg_csr, _w_heg_pos, rv)
                dg_g = sparse_col_sq_sum(Hg_csr, _w_heg_pos) if need_diag else None
                return rhs_g, dg_g

            for _eg_reanchors in (9, 15):
                _cc_heg = getattr(self._jacobian_builder, "_cached_csr_matrix", None)
                _sd_heg = _cc_heg.data.copy() if (_cc_heg is not None and hasattr(_cc_heg, "data")) else None
                try:
                    pol_eg = run_frozen_h0_plbfgs_polish(
                        x,
                        float(objective),
                        weight,
                        eval_zr_fn=_eval_zr_hyb_eg,
                        jac_fn=_safe_jac_hyb_eg,
                        grad_fn=_grad_hyb_eg,
                        v_cols=v_cols.astype(np.int64, copy=False),
                        a_cols=a_cols.astype(np.int64, copy=False),
                        v_min=v_min_bound,
                        v_max=v_max_bound,
                        oob_fn=_hybrid_state_out_of_bounds,
                        wrap_angles_fn=_wrap_hyb_angles_s1,
                        retract_fn=_retract_sw_hyb_eg if hyb_n_sw > 0 else None,
                        constraint_col_mask=None,
                        gp_fn=None,
                        beta=2.0e-2,
                        max_steps=100,
                        max_extend_steps=100,
                        max_reanchors=int(_eg_reanchors),
                        memory=20,
                        core_cols=hyb_core_eg,
                        endgame_mode=True,
                        tol=self.tol,
                    )
                finally:
                    if _cc_heg is not None and _sd_heg is not None and _cc_heg.data.shape == _sd_heg.shape:
                        _cc_heg.data[:] = _sd_heg
                if pol_eg is None:
                    break
                x_e, z_e, r_e, o_e, _k_e, cdx_e = pol_eg
                if not (np.isfinite(o_e) and o_e <= objective and not _hybrid_state_out_of_bounds(x_e)):
                    break
                obj_before_eg = float(objective)
                x = x_e
                z_est[:] = z_e
                residual[:] = r_e
                objective = float(o_e)
                if active_weight_mask is not None:
                    residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                else:
                    residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                final_quantities_current = False
                factor_is_current_weights = False
                wb_solver = None
                gain = None
                last_factor_x_disp = float("inf")
                if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                    aat_solver.invalidate_cached_factor()
                normal_solver._last_superlu_factor = None
                ok_st, va_k_st = _check_hyb_eg_stationary(x, residual, cdx_e)
                if ok_st:
                    conv_tag_e[0] = True
                    converged = True
                    max_correction = min(max_correction, max(va_k_st, cdx_e))
                    break
                if objective < 0.98 * obj_before_eg:
                    # 显著越岭迁移至新盆地：执行 1 次防递归短程热续解，并用快照隔离共享缓存与 H.data
                    if H is not None and is_sparse_matrix(H):
                        H = clone_csr_data_shallow(H)
                    _hyb_eg_snap = snapshot_electric_bdr_runtime(self)
                    _hyb_eg_adopted = False
                    self._in_hyb_endgame_polish = True
                    try:
                        eg_res_h = self.estimate(
                            measurements,
                            x0=x.copy(),
                            verbose=verbose,
                            final_diagnostics=final_diagnostics,
                            _defer_observability=_defer_observability,
                            _weight_override=_weight_override,
                            _value_override=_value_override,
                            _max_iter_cap=120,
                            _skip_terminal_alm=True,
                        )
                        if (
                            eg_res_h is not None
                            and eg_res_h.x.size == x.size
                            and np.all(np.isfinite(eg_res_h.x))
                            and np.isfinite(eg_res_h.objective)
                            and eg_res_h.objective <= objective
                            and not _hybrid_state_out_of_bounds(eg_res_h.x)
                        ):
                            _hyb_eg_adopted = True
                            x = eg_res_h.x.copy()
                            z_est[:] = eg_res_h.z_est
                            residual[:] = eg_res_h.residual
                            objective = float(eg_res_h.objective)
                            residual_inf = float(eg_res_h.residual_inf)
                            final_quantities_current = False
                            wb_solver = None
                            factor_is_current_weights = False
                            last_factor_x_disp = float("inf")
                            if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                aat_solver.invalidate_cached_factor()
                            if normal_solver is not None and hasattr(normal_solver, "_last_superlu_factor"):
                                normal_solver._last_superlu_factor = None
                            if eg_res_h.converged:
                                conv_tag_e[0] = getattr(eg_res_h, "stall_accepted", None)
                                converged = True
                                max_correction = float(eg_res_h.max_correction)
                                gn_step_raw = float(getattr(eg_res_h, "final_step_rel", gn_step_raw))
                                break
                    finally:
                        self._in_hyb_endgame_polish = False
                        if not _hyb_eg_adopted:
                            restore_electric_bdr_runtime(self, _hyb_eg_snap, invalidate_factors=True)
                            final_quantities_current = False
                            factor_is_current_weights = False
                            last_factor_x_disp = float("inf")
                            wb_solver = None
                            if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                aat_solver.invalidate_cached_factor()
                            if normal_solver is not None and hasattr(normal_solver, "_last_superlu_factor"):
                                normal_solver._last_superlu_factor = None
            if not converged:
                tpol_hyb = run_tangent_box_newton_polish(
                    x,
                    residual,
                    float(objective),
                    weight,
                    eval_zr_fn=_eval_zr_hyb_eg,
                    jac_fn=_safe_jac_hyb_eg,
                    v_cols=v_cols,
                    v_min=v_lo_eff_hfin,
                    v_max=float(self.voltage_max),
                    core_cols=hyb_core_eg,
                    oob_fn=_hybrid_state_out_of_bounds,
                    wrap_angles_fn=_wrap_hyb_angles_s1,
                    retract_fn=_retract_sw_hyb_eg if hyb_n_sw > 0 else None,
                    tol=self.tol,
                    max_steps=28,
                    step_tol_mul=5000.0,
                    aux_tol_mul=20000.0,
                    pin_margin=1.0e-4,
                    box_pin_cache=box_pin_cache,
                )
                if tpol_hyb is not None:
                    xt_h, zt_h, rt_h, ot_h, _st_h, dx_t_h, conv_t_h = tpol_hyb
                    if np.isfinite(ot_h) and ot_h <= float(objective) and not _hybrid_state_out_of_bounds(xt_h):
                        x = xt_h
                        z_est[:] = zt_h
                        residual[:] = rt_h
                        objective = float(ot_h)
                        if active_weight_mask is not None:
                            residual_inf = float(np.linalg.norm(residual[active_weight_mask], np.inf)) if effective_n_meas else 0.0
                        else:
                            residual_inf = float(np.max(np.abs(residual))) if residual.size else 0.0
                        final_quantities_current = False
                        factor_is_current_weights = False
                        last_factor_x_disp = float("inf")
                        cached_cholmod_factor = None
                        if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                        normal_solver._last_superlu_factor = None
                        if conv_t_h:
                            conv_tag_e[0] = True
                            converged = True
                            max_correction = min(max_correction, dx_t_h)
        # 交直流混联平启动伪局部极小值检测与 2 步 Huber-IRLS 交流凸直流相角 + 清洗实测电压热启逃逸（幂等调用封装闭包）
        if converged or coarse_stopped or (_max_iter_cap is None):
            _post_hyb_esc = _try_hyb_dc_hot_escape(
                cur_converged=bool(converged),
                require_strict_converged=False,
            )
            if _post_hyb_esc is not None:
                return _post_hyb_esc

        alm_was_skipped = False
        alm_did_update_x = False
        projection_check = None
        # 交直流混合网全有效母线功率平衡与换流器损耗守恒终末增广拉格朗日（ALM）精修：不放大主迭代条件数即可精确闭合守恒约束
        hyb_tbl = getattr(measurements, "table", None)
        hyb_alm_ready = (
            (
                converged
                or (
                    iteration >= 8
                    and np.isfinite(objective)
                    and (max_correction <= 1.0 or prev_rms_correction <= 5.0e-2)
                    and not _hybrid_state_out_of_bounds(x)
                )
            )
            and (not coarse_stopped)
            and hyb_tbl is not None
            and int(hyb_tbl.idx.size) == n_meas
        )
        if hyb_alm_ready:
            hyb_dt_arr = np.asarray(hyb_tbl.device_type_code, dtype=np.int16)
            hyb_mt_arr = np.asarray(
                getattr(hyb_tbl, "meas_type_code", np.zeros(n_meas, dtype=np.int16)),
                dtype=np.int16,
            )
            hyb_val_arr = np.asarray(hyb_tbl.valid, dtype=bool)
            hyb_cons_mask = (
                np.isin(hyb_dt_arr, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                | (
                    np.isin(
                        hyb_dt_arr,
                        (DEVICE_TYPE_DCACConverter, DEVICE_TYPE_DCDCConverter, DEVICE_TYPE_ACACConverter),
                    )
                    & (hyb_mt_arr == MEAS_TYPE_P_LOSS_BALANCE)
                )
            )
            _hyb_hard_w = adaptive_hard_equality_weight(
                weight,
                hyb_cons_mask,
                hyb_val_arr,
                min_floor=_HYBRID_BALANCE_MIN_WEIGHT,
                meas_ratio=5.0,
            )
            hyb_zi_rows = select_tight_equality_rows(
                hyb_cons_mask & hyb_val_arr,
                weight,
                min_hard_weight=_hyb_hard_w,
            )
            if hyb_zi_rows.size > 0:
                best_hyb_zi = float(np.max(np.abs(residual[hyb_zi_rows])))
                if np.isfinite(best_hyb_zi) and best_hyb_zi > 5.0e-5:
                    if _skip_terminal_alm:
                        alm_was_skipped = True
                    else:
                        def _clip_hyb_alm(_x_base_h: np.ndarray, raw_h: np.ndarray) -> np.ndarray:
                            out_h = raw_h.copy()
                            if v_cols.size:
                                out_h[v_cols] = np.clip(out_h[v_cols], v_min_bound, v_max_bound)
                            if a_cols.size:
                                out_h[a_cols] = np.clip(out_h[a_cols], a_min_bound, a_max_bound)
                            return out_h

                        def _eval_hyb_alm(cand_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                            ze_h = np.empty_like(z_est)
                            res_h = np.empty_like(residual)
                            self.evaluate(cand_h, measurements, out=ze_h)
                            self._measurement_residual(z, ze_h, measurements, out=res_h)
                            return ze_h, res_h

                        _hyb_alm_jac_called = [False]

                        def _jac_hyb_alm(xv: np.ndarray):
                            # 隔离共享 CSR 缓冲，避免 ALM 试算未采纳时污染外层 H.data
                            _hyb_alm_jac_called[0] = True
                            H_alm_h = self.jacobian_sparse(xv, measurements)
                            return clone_csr_data_shallow(H_alm_h) if is_sparse_matrix(H_alm_h) else H_alm_h

                        projection_check = ElectricProjectionCheck()
                        x_hp, ze_hp, res_hp, did_hp, final_hyb_zi = run_equilibrated_alm_manifold_projection(
                            x,
                            z_est,
                            residual,
                            weight,
                            hyb_zi_rows,
                            evaluate_fn=_eval_hyb_alm,
                            jacobian_fn=_jac_hyb_alm,
                            electric_check=projection_check,
                            clip_bounds_fn=_clip_hyb_alm,
                            valid_state_fn=lambda xv: not _hybrid_state_out_of_bounds(xv),
                            tol_eq=1.0e-5,
                            gamma=1.0e3,
                            max_outer=(3 if not converged else 4),
                            max_inner=3,
                        )
                        if did_hp:
                            x = x_hp
                            z_est[:] = ze_hp
                            residual[:] = res_hp
                            objective = self._weighted_objective(weight, residual)
                            residual_inf = (
                                float(np.linalg.norm(residual[active_weight_mask], np.inf))
                                if active_weight_mask is not None
                                else (float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0)
                            )
                            final_quantities_current = False
                            alm_did_update_x = True
                            wb_solver = None
                        elif _hyb_alm_jac_called[0]:
                            final_quantities_current = False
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
        cached_cholmod_factor = None
        factor_deferred = False
        inplace_factor_modified = bool(aat_factor_touched or factor_is_current_weights)
        # 冻结迭代的位移容差不能证明 H、增益和因子对应终态。
        if final_diagnostics and (
            not stopped_at_linearization or not final_quantities_current or H is None
            or bool(getattr(aat_solver, "_last_factor_scaled", False)) or step_damping > 0.0
        ):
            final_quantities_current = False
            gain = None
        if final_diagnostics:
            if not final_quantities_current or H is None:
                start = time.perf_counter() if self.profile_enabled else None
                H = self.jacobian_sparse(x, measurements)
                if start is not None:
                    self._record_profile_time("solve.jacobian", time.perf_counter() - start)
                if (
                    _defer_factor_refresh
                    and converged
                    and not factor_is_current_weights
                    and wb_solver is not None
                    and last_factor_x_disp <= 5e-2
                    and last_solved_via_aat
                    and aat_solver is not None
                    and aat_solver.last_cholmod_factor is not None
                ):
                    # 跨轮持久锚点低秩 Woodbury：延迟 CHOLMOD 数值分解，保留锚点原封不动，交付低秩求解器供筛查复用
                    gain = None
                    factor_deferred = True
                    cached_cholmod_factor = wb_solver
                    self._last_estimate_cholmod_factor = (obj_id_key(H), cached_cholmod_factor)
                elif (
                    eff_bdr_coarse_stop
                    and coarse_lb_sq is not None
                    and coarse_non_pseudo_mask is not None
                    and converged
                    and factor_is_current_weights
                    and prev_rms_correction < 2e-2
                    and last_solved_via_aat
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
                    cached_cholmod_factor = aat_solver.last_cholmod_factor
                    self._last_estimate_cholmod_factor = (obj_id_key(H), cached_cholmod_factor)
                elif (
                    last_solved_via_aat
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
                            cached_cholmod_factor = aat_solver.last_cholmod_factor
                            final_quantities_current = True
                            inplace_factor_modified = True
                            last_factor_x_disp = 0.0
                            factor_is_current_weights = True
                            step_damping = 0.0
                            curvature_damping_active = False
                            alm_did_update_x = False
                            self._last_estimate_cholmod_factor = (obj_id_key(H), cached_cholmod_factor)
                            if start is not None:
                                self._record_profile_time("solve.linear_solve", time.perf_counter() - start)
                        elif hasattr(aat_solver, "invalidate_cached_factor"):
                            aat_solver.invalidate_cached_factor()
                    except Exception:
                        if hasattr(aat_solver, "invalidate_cached_factor"):
                            try:
                                aat_solver.invalidate_cached_factor()
                            except Exception:
                                pass
            elif (
                last_solved_via_aat
                and aat_solver is not None
                and aat_solver.last_cholmod_factor is not None
            ):
                cached_cholmod_factor = aat_solver.last_cholmod_factor
                self._last_estimate_cholmod_factor = (obj_id_key(H), cached_cholmod_factor)
            if gain is None and cached_cholmod_factor is None:
                if normal_pattern is None and is_sparse_matrix(H):
                    normal_pattern = _normal_equation_structural_pattern(H)
                    if active_measurement_run:
                        self._active_normal_pattern = normal_pattern
                if weighted_residual is not None:
                    np.multiply(weight, residual, out=weighted_residual)
                start = time.perf_counter() if self.profile_enabled else None
                gain, _rhs = build_normal_equations(
                    H,
                    residual,
                    weight,
                    uniform_weight=uniform_weight,
                    weights_are_uniform=weights_are_uniform,
                    weighted_residual=weighted_residual,
                    normal_pattern=normal_pattern,
                    assume_normal_pattern_matches=active_measurement_run,
                )
                if start is not None:
                    self._record_profile_time("solve.normal_equations", time.perf_counter() - start)
        else:
            H = None
            gain = None
        if observability is None:
            # 精确因子收敛或 Woodbury 低秩延迟分解收敛均严格保满秩，直接构造零成本满秩证书；
            # 中间 BDR 试算显式传 _defer_observability=True 时跳过全量 SVD，由下游与终轮封装兜底。
            if (
                converged
                and not coarse_stopped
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
                    measurement_table=getattr(measurements, "table", None),
                    use_targeted_pseudo_count=active_measurement_run,
                )
            elif not _defer_observability:
                start = time.perf_counter() if self.profile_enabled else None
                obs_meas = (
                    take_measurement_view(measurements, np.flatnonzero(active_weight_mask).astype(np.int64, copy=False))
                    if active_weight_mask is not None
                    else measurements
                )
                observability = self.observability_analysis(x, obs_meas)
                if start is not None:
                    self._record_profile_time("solve.observability", time.perf_counter() - start)
        if solve_profile_start is not None:
            self._record_profile_time("solve.total", time.perf_counter() - solve_profile_start)
        array_only_result = bool(self._array_only_estimate_result)
        result_measurements = []
        if not array_only_result:
            table = getattr(measurements, "table", None)
            result_measurements = measurements if table is not None and int(table.idx.size) == len(measurements) else list(measurements)
        act_w_mask_ret = weight > 0.0
        residual_inf = (
            float(np.linalg.norm(residual[act_w_mask_ret], np.inf))
            if (residual.size and np.any(act_w_mask_ret))
            else 0.0
        )
        pre_proj_converged_hyb = bool(converged)
        est_res_out = finalize_electric_estimate_result(
            self,
            converged=converged,
            iteration=iteration,
            objective=objective,
            max_correction=max_correction,
            residual_inf=residual_inf,
            x=x,
            z_est=z_est,
            residual=residual,
            H=H,
            gain=gain,
            measurements=result_measurements,
            observability=observability,
            measurement_table=getattr(measurements, "table", None),
            coarse_stopped=coarse_stopped,
            last_undamped_spd_failed=last_undamped_spd_failed,
            factor_deferred=factor_deferred,
            step_damping=step_damping,
            force_lm_damping=force_lm_damping,
            curvature_damping_active=curvature_damping_active,
            projection_check=projection_check,
            alm_was_skipped=alm_was_skipped,
            alm_did_update_x=alm_did_update_x,
            iter_capped=bool(
                hyb_bdr_inexact_stopped
                or (_max_iter_cap is not None and not converged and iteration >= min(int(self.max_iter), max(1, int(_max_iter_cap))))
            ),
            bdr_inexact_stopped=bool(hyb_bdr_inexact_stopped),
            curv_stall_exited=hyb_curv_stall_exited,
            inplace_factor_modified=inplace_factor_modified,
            final_diagnostics=final_diagnostics,
            final_quantities_current=final_quantities_current,
            factor_is_current_weights=factor_is_current_weights,
            last_factor_x_disp=last_factor_x_disp,
            aat_solver=aat_solver,
            aat_plan=aat_plan,
            normal_solver=normal_solver,
            cached_cholmod_factor_override=cached_cholmod_factor,
            cholmod_cache_key_by_h=True,
            require_current_weights_for_snap=True,
        )
        if est_res_out is not None:
            # 收敛质量分级：记录末次计算的 GN 修正量与容差（不受驻点判据改写 max_correction 影响）
            est_res_out.final_step_rel = float(gn_step_raw)
            est_res_out.convergence_tol = float(self.tol)
            est_res_out.stall_accepted = conv_tag_e[0]
        _proj_vetoed_hyb = bool(
            est_res_out is not None
            and pre_proj_converged_hyb
            and not bool(est_res_out.converged)
        )
        if (
            not bool(self._in_hyb_ghost_escape)
            and (bool(est_res_out is not None and est_res_out.converged) or _proj_vetoed_hyb)
            and (not coarse_stopped)
            and (not hyb_bdr_inexact_stopped)
            and (_max_iter_cap is None)
            and (_weight_override is None)
            and (_value_override is None)
        ):
            est_res_out = self._try_hybrid_ac_ghost_branch_escape(
                est_res_out,
                measurements=measurements,
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                allow_proj_vetoed=_proj_vetoed_hyb,
            )
        return est_res_out

    def _try_hybrid_ac_ghost_branch_escape(
        self,
        est_res: EstimateResult,
        *,
        measurements,
        verbose: bool = False,
        final_diagnostics: bool = True,
        weight_override: Optional[np.ndarray] = None,
        value_override: Optional[np.ndarray] = None,
        allow_proj_vetoed: bool = False,
    ) -> EstimateResult:
        """交直流混联交流与直流子网双侧贴盒界幽灵分岔上分支翻转逃逸（AC 与 DC 联合/独立对齐）。"""
        ac_sub = self._ac_sub_estimator
        dc_sub = self._dc_sub_estimator
        if (
            (ac_sub is None and dc_sub is None)
            or est_res is None
            or (not bool(est_res.converged) and not bool(allow_proj_vetoed))
            or est_res.x is None
            or not np.isfinite(float(est_res.objective))
        ):
            return est_res
        ac_n = int(getattr(ac_sub, "n_state", 0)) if ac_sub is not None else 0
        has_ac = ac_sub is not None and ac_n > 0 and int(est_res.x.size) >= ac_n
        dc_sl = self.dc_state_slice
        dc_start = int(dc_sl.start) if dc_sl is not None else 0
        dc_stop = int(dc_sl.stop) if dc_sl is not None else 0
        dc_n = max(0, dc_stop - dc_start)
        has_dc = (
            dc_sub is not None
            and hasattr(dc_sub, "_build_dc_ghost_branch_escape_state")
            and dc_n > 0
            and dc_n == int(getattr(dc_sub, "n_state", 0))
            and 0 <= dc_start < dc_stop <= int(est_res.x.size)
        )
        if not has_ac and not has_dc:
            return est_res
        res_tbl = getattr(measurements, "table", None)
        H_sub = None
        if est_res.H is not None:
            H_sub = est_res.H
        elif res_tbl is not None:
            try:
                H_sub = self.jacobian_sparse(est_res.x, measurements)
            except Exception:
                H_sub = None

        ac_built = None
        ac_built_low = None
        v_ac_cur = None
        if has_ac:
            ac_built = ac_sub._build_ac_ghost_branch_escape_state(
                est_res.x[:ac_n],
                H_mat=H_sub,
                result_table=res_tbl,
                weight_override=weight_override,
                value_override=value_override,
                anom_mode="both",
            )
            if ac_built is not None:
                _, v_ac_cur = ac_sub._unpack_state(est_res.x[:ac_n])
                if bool(np.any(v_ac_cur[ac_built[1]] <= ac_built[2])) and bool(np.any(v_ac_cur[ac_built[1]] >= ac_built[3])):
                    ac_built_low = ac_sub._build_ac_ghost_branch_escape_state(
                        est_res.x[:ac_n],
                        H_mat=H_sub,
                        result_table=res_tbl,
                        weight_override=weight_override,
                        value_override=value_override,
                        anom_mode="low_only",
                    )

        dc_built = None
        dc_built_low = None
        v_dc_cur = None
        if has_dc:
            dc_built = dc_sub._build_dc_ghost_branch_escape_state(
                est_res.x[dc_start:dc_stop],
                H_mat=H_sub,
                col_offset=dc_start,
                result_table=res_tbl,
                weight_override=weight_override,
                value_override=value_override,
                anom_mode="both",
            )
            if dc_built is not None:
                v_dc_cur = np.asarray(dc_sub._unpack_state(est_res.x[dc_start:dc_stop])[0], dtype=np.float64)
                if bool(np.any(v_dc_cur[dc_built[1]] <= dc_built[2])) and bool(np.any(v_dc_cur[dc_built[1]] >= dc_built[3])):
                    dc_built_low = dc_sub._build_dc_ghost_branch_escape_state(
                        est_res.x[dc_start:dc_stop],
                        H_mat=H_sub,
                        col_offset=dc_start,
                        result_table=res_tbl,
                        weight_override=weight_override,
                        value_override=value_override,
                        anom_mode="low_only",
                    )

        if ac_built is None and dc_built is None:
            return est_res

        candidates = []
        if ac_built is not None and dc_built is not None:
            candidates.append((ac_built, dc_built))
            if ac_built_low is not None or dc_built_low is not None:
                candidates.append((ac_built_low or ac_built, dc_built_low or dc_built))
            candidates.append((ac_built, None))
            candidates.append((None, dc_built))
        elif ac_built is not None:
            candidates.append((ac_built, None))
            if ac_built_low is not None:
                candidates.append((ac_built_low, None))
        else:
            candidates.append((None, dc_built))
            if dc_built_low is not None:
                candidates.append((None, dc_built_low))

        snap_gh = snapshot_electric_bdr_runtime(self)
        accepted_gh = False
        self._in_hyb_ghost_escape = True
        try:
            old_obj = float(est_res.objective)
            obj_drop_min = max(1.0e-5, 1.0e-6 * abs(old_obj))
            for cand_i, (ac_c, dc_c) in enumerate(candidates):
                if cand_i > 0:
                    restore_electric_bdr_runtime(self, snap_gh, invalidate_factors=False)
                x_flip = np.asarray(est_res.x, dtype=np.float64).copy()
                if ac_c is not None:
                    x_flip[:ac_n] = ac_c[0]
                if dc_c is not None:
                    x_flip[dc_start:dc_stop] = dc_c[0]
                try:
                    flip_res = self.estimate(
                        measurements=measurements,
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
                    strictly_better = flip_obj < old_obj - obj_drop_min
                    all_old_low = True
                    all_new_iso_band = True
                    all_new_safe = True
                    if ac_c is not None:
                        _, v_ac_after = ac_sub._unpack_state(flip_res.x[:ac_n])
                        vf_ac = v_ac_after[ac_c[1]]
                        vo_ac = v_ac_cur[ac_c[1]]
                        all_old_low = all_old_low and bool(np.all(vo_ac <= 0.72))
                        all_new_iso_band = (
                            all_new_iso_band
                            and float(np.min(vf_ac)) >= 0.75
                            and float(np.max(vf_ac)) <= 1.25
                        )
                        all_new_safe = (
                            all_new_safe
                            and float(np.min(vf_ac)) > max(ac_c[2] + 0.20, 0.72)
                            and float(np.max(vf_ac)) < ac_c[3] - 0.20
                        )
                    if dc_c is not None:
                        v_dc_after = np.asarray(dc_sub._unpack_state(flip_res.x[dc_start:dc_stop])[0], dtype=np.float64)
                        vf_dc = v_dc_after[dc_c[1]]
                        vo_dc = v_dc_cur[dc_c[1]]
                        all_old_low = all_old_low and bool(np.all(vo_dc <= 0.72))
                        all_new_iso_band = (
                            all_new_iso_band
                            and float(np.min(vf_dc)) >= 0.75
                            and float(np.max(vf_dc)) <= 1.25
                        )
                        all_new_safe = (
                            all_new_safe
                            and float(np.min(vf_dc)) > max(dc_c[2] + 0.20, 0.72)
                            and float(np.max(vf_dc)) < dc_c[3] - 0.20
                        )
                    iso_upper_equiv = (
                        all_old_low
                        and flip_obj <= old_obj + max(1.0e-4, 1.0e-4 * abs(old_obj))
                        and all_new_iso_band
                    )
                    proj_veto_recovered_h = bool(
                        allow_proj_vetoed
                        and (not bool(est_res.converged))
                        and flip_obj <= old_obj + max(1.0e-3, 1.0e-2 * abs(old_obj))
                    )
                    if (strictly_better or iso_upper_equiv or proj_veto_recovered_h) and all_new_safe:
                        if flip_res.observability is None:
                            flip_res.observability = est_res.observability
                        accepted_gh = True
                        return flip_res
            return est_res
        finally:
            self._in_hyb_ghost_escape = False
            if not accepted_gh:
                restore_electric_bdr_runtime(self, snap_gh, invalidate_factors=False)

    def _apply_hybrid_terminal_projection(
        self,
        cur_res: EstimateResult,
        measurements,
        weight_vec: np.ndarray,
        value_override: Optional[np.ndarray] = None,
    ) -> EstimateResult:
        """独立作用于交直流混联已收敛解的守恒流形投影算子（保持原 converged 与迭代步数不越界）。"""
        if cur_res is None or cur_res.x is None or cur_res.x.size != self.n_state or not np.all(np.isfinite(cur_res.x)):
            return cur_res
        tbl = getattr(measurements, "table", None)
        if tbl is None or int(tbl.idx.size) != weight_vec.size:
            cur_res._alm_skipped = False
            return cur_res
        dt_arr = np.asarray(tbl.device_type_code, dtype=np.int16)
        mt_arr = np.asarray(getattr(tbl, "meas_type_code", np.zeros(weight_vec.size, dtype=np.int16)), dtype=np.int16)
        val_arr = np.asarray(tbl.valid, dtype=bool)
        cons_mask = (
            np.isin(dt_arr, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
            | (
                np.isin(dt_arr, (DEVICE_TYPE_DCACConverter, DEVICE_TYPE_DCDCConverter, DEVICE_TYPE_ACACConverter))
                & (mt_arr == MEAS_TYPE_P_LOSS_BALANCE)
            )
        )
        _hyb_def_hard_w = adaptive_hard_equality_weight(
            weight_vec,
            cons_mask,
            val_arr,
            min_floor=_HYBRID_BALANCE_MIN_WEIGHT,
            meas_ratio=5.0,
        )
        eq_rows = select_tight_equality_rows(
            cons_mask & val_arr,
            weight_vec,
            min_hard_weight=_hyb_def_hard_w,
            soft_gap_ratio=1.0e3,
        )
        if eq_rows.size == 0:
            cur_res._alm_skipped = False
            return cur_res

        z_vec = (
            np.asarray(value_override, dtype=np.float64)
            if (value_override is not None and np.asarray(value_override).size == weight_vec.size)
            else np.asarray(tbl.value, dtype=np.float64)
        )
        v_cols = np.asarray(getattr(self, "voltage_cols", ()), dtype=np.int32)
        raw_ac_th = np.asarray(getattr(self, "ac_theta_state_col", ()), dtype=np.int32)
        a_cols = raw_ac_th[raw_ac_th >= 0] if raw_ac_th.size else np.empty(0, dtype=np.int32)
        v_lo, v_hi = self._effective_voltage_min(), float(self.voltage_max)
        a_lo, a_hi = float(self.angle_min_rad), float(self.angle_max_rad)

        def _valid_h(xv: np.ndarray) -> bool:
            if not np.all(np.isfinite(xv)):
                return False
            if v_cols.size and (float(np.min(xv[v_cols])) < v_lo or float(np.max(xv[v_cols])) > v_hi):
                return False
            if a_cols.size and (float(np.min(xv[a_cols])) < a_lo or float(np.max(xv[a_cols])) > a_hi):
                return False
            return True

        def _clip_h(_xb: np.ndarray, raw_h: np.ndarray) -> np.ndarray:
            out_h = raw_h.copy()
            if v_cols.size:
                out_h[v_cols] = np.clip(out_h[v_cols], v_lo, v_hi)
            if a_cols.size:
                out_h[a_cols] = np.clip(out_h[a_cols], a_lo, a_hi)
            return out_h

        def _eval_h(cand_h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ze_h = np.empty(z_vec.size, dtype=np.float64)
            r_h = np.empty(z_vec.size, dtype=np.float64)
            self.evaluate(cand_h, measurements, out=ze_h)
            self._measurement_residual(z_vec, ze_h, measurements, out=r_h)
            return ze_h, r_h

        def _res_h(zv: np.ndarray, zev: np.ndarray) -> np.ndarray:
            out_r = np.empty(zv.size, dtype=np.float64)
            self._measurement_residual(zv, zev, measurements, out=out_r)
            return out_r

        return run_electric_terminal_alm_projection(
            self,
            cur_res,
            weight_vec=weight_vec,
            eq_rows=eq_rows,
            z_vec=z_vec,
            evaluate_and_residual_fn=_eval_h,
            residual_from_z_est_fn=_res_h,
            jacobian_fn=lambda xv: (
                clone_csr_data_shallow(h_alm) if is_sparse_matrix(h_alm := self.jacobian_sparse(xv, measurements)) else h_alm
            ),
            clip_bounds_fn=_clip_h,
            valid_state_fn=_valid_h,
            weighted_objective_fn=self._weighted_objective,
            tol_eq=1.0e-6,
            gamma=1.0e3,
            max_outer=5,
            max_inner=3,
            cholmod_key_by_H=True,
        )

    def _apply_cross_channel_envelopes(
        self,
        per_row_thr: Optional[np.ndarray],
        eff_threshold: float,
        measurement_table: Optional[MeasurementTable],
        *,
        group_ids: Optional[np.ndarray],
        is_multi_energy_result: bool,
        H,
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
        """统一应用多能流体、低阻直流与低阻抗交流跨通道势-率方差传播包络。

        1) 多能流体子域：压力背景噪声超标时按 q = c * sqrt(|Δπ|) 传播至管道流量；
        2) 直流子网：DCNode:V 满足双条件门控 (dv_bg_scale > 1.50 or sigma_v_dc > 0.015) 时，
           按欧姆律传播至 DCBranch 功率/电流（仅轻载保护 beta_light=0.45, beta_same_sign=0.0）；
        3) 交流子网：ACNode:V 满足双条件门控 (av_bg_scale > 1.50 or sigma_v_ac > 0.015) 时，
           按稀疏雅可比一阶灵敏度传播至 ACBranch/ACTransformer/ACThreeWindingTransformer 功率/电流
           （仅轻载保护 beta_light=0.45, beta_same_sign=0.0）。
        """
        n_rows = int(normalized.size)
        if (
            n_rows <= 0
            or float(eff_threshold) <= 0.0
            or measurement_table is None
            or z_values is None
            or z_est is None
            or state_x is None
            or int(np.asarray(z_values).size) != n_rows
            or int(np.asarray(z_est).size) != n_rows
            or getattr(measurement_table, "device_type_code", None) is None
            or getattr(measurement_table, "meas_type_code", None) is None
            or int(np.asarray(measurement_table.device_type_code).size) != n_rows
        ):
            return per_row_thr

        dt_env = np.asarray(measurement_table.device_type_code, dtype=np.int16)
        mt_env = np.asarray(measurement_table.meas_type_code, dtype=np.int16)
        raw_dp_env = getattr(measurement_table, "device_pos", None)
        dp_env = (
            np.asarray(raw_dp_env, dtype=np.int64)
            if (raw_dp_env is not None and int(np.asarray(raw_dp_env).size) == n_rows)
            else None
        )
        not_prot = (~protected_mask) if (protected_mask is not None and protected_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        not_crit = (~critical_mask) if (critical_mask is not None and critical_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        act_m = np.asarray(active_mask, dtype=bool) if (active_mask is not None and active_mask.size == n_rows) else np.ones(n_rows, dtype=bool)
        elig_m = act_m & not_prot & not_crit
        bdr_mem_env = self._bdr_bucket_scale_memory
        res_arr = np.asarray(residual, dtype=np.float64)
        zv_arr = np.asarray(z_values, dtype=np.float64)
        ze_arr = np.asarray(z_est, dtype=np.float64)
        x_arr = np.asarray(state_x, dtype=np.float64)

        # 1) 多能流体势-流包络
        if dp_env is not None and is_multi_energy_result and group_ids is not None and getattr(self, "fluid_estimators", None):
            for dom_base_e, fk_env in ((20, "gas"), (30, "heat"), (40, "hydro"), (50, "steam"), (60, "water")):
                fest_e = self.fluid_estimators.get(fk_env)
                sl_e = self.fluid_state_slices.get(fk_env) if hasattr(self, "fluid_state_slices") else None
                if fest_e is None or sl_e is None or fest_e.n_potential <= 0:
                    continue
                pot_x_e = np.asarray(x_arr[sl_e.start : sl_e.start + fest_e.n_potential], dtype=np.float64)
                per_row_thr = fest_e.apply_fluid_potential_to_flow_envelope(
                    per_row_thr,
                    float(eff_threshold),
                    pot_x=pot_x_e,
                    pot_mask=(group_ids == (dom_base_e + 1)) & (weights > 0.5) & elig_m,
                    flow_mask=(group_ids == (dom_base_e + 2)) & (weights > 0.0) & elig_m,
                    device_type_codes=dt_env,
                    device_pos=dp_env,
                    residual=res_arr,
                    normalized=normalized,
                    weights=weights,
                    z_values=zv_arr,
                    z_est=ze_arr,
                    leverage=leverage,
                    bucket_scale_memory=bdr_mem_env,
                    update_scale_memory=update_scale_memory,
                    mem_key_base=-50000 - dom_base_e * 10,
                )

        # 2) 低阻直流支路欧姆势-流包络（双条件门控 + 仅轻载保护）
        dc_sub_env = self._dc_sub_estimator
        if dp_env is not None and dc_sub_env is not None and hasattr(dc_sub_env, "_branch_plan_inv_r"):
            dc_v_m = (
                (dt_env == int(DEVICE_TYPE_DCNode))
                & np.isin(mt_env, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
                & (weights > 0.5)
                & elig_m
            )
            if int(np.count_nonzero(dc_v_m)) >= 8:
                dc_v_pos = dc_v_m & (normalized > 2.5e-2)
                dc_v_use = dc_v_pos if int(np.count_nonzero(dc_v_pos)) >= 8 else dc_v_m
                norm_dv = np.asarray(normalized[dc_v_use], dtype=np.float64)
                if leverage is not None and int(np.asarray(leverage).size) == n_rows:
                    s_dv = np.clip(1.0 - weights[dc_v_use] * np.maximum(np.asarray(leverage, dtype=np.float64)[dc_v_use], 0.0), 0.0, 1.0)
                    eta_dv = np.sqrt(s_dv / np.maximum(0.98 * s_dv + 0.02, 1.0e-12))
                    norm_dv = norm_dv / np.maximum(eta_dv, 0.25)
                dv_bg_scale = float(robust_half_normal_scale(norm_dv))
                sigma_v_dc = float(robust_half_normal_scale(np.abs(res_arr[dc_v_use])))
                n_dv_use = int(norm_dv.size)
                dv_bg_scale = apply_falsifiable_scale_memory(
                    bdr_mem_env,
                    -51301,
                    dv_bg_scale,
                    n_dv_use,
                    update_scale_memory=False,
                    min_store_gate=1.50,
                    max_store_val=5000.0,
                )
                sigma_v_dc = apply_falsifiable_scale_memory(
                    bdr_mem_env,
                    -51302,
                    sigma_v_dc,
                    n_dv_use,
                    update_scale_memory=False,
                    min_store_gate=1.0e-4,
                    max_store_val=100.0,
                )
                eff_dv_scale = max(dv_bg_scale, sigma_v_dc / 0.010)
                if eff_dv_scale > 1.50 and np.isfinite(sigma_v_dc) and sigma_v_dc > 1.0e-4:
                    if bdr_mem_env is not None and update_scale_memory:
                        apply_falsifiable_scale_memory(
                            bdr_mem_env, -51301, dv_bg_scale, n_dv_use, update_scale_memory=True, min_store_gate=0.0, max_store_val=5000.0
                        )
                        apply_falsifiable_scale_memory(
                            bdr_mem_env, -51302, sigma_v_dc, n_dv_use, update_scale_memory=True, min_store_gate=0.0, max_store_val=100.0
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
                    if dc_br_rows.size > 0:
                        inv_r_dc = np.asarray(dc_sub_env._branch_plan_inv_r, dtype=np.float64)
                        bi_dc = np.asarray(dc_sub_env._branch_plan_i, dtype=np.intp)
                        bj_dc = np.asarray(dc_sub_env._branch_plan_j, dtype=np.intp)
                        dc_c_env = np.asarray(self.dc_voltage_state_col, dtype=np.intp)
                        bpos = dp_env[dc_br_rows]
                        ok_b = (bpos >= 0) & (bpos < inv_r_dc.size)
                        if np.any(ok_b) and x_arr.size > 0:
                            dc_br_rows = dc_br_rows[ok_b]
                            bpos = bpos[ok_b]
                            mt_b = mt_env[dc_br_rows]
                            is_curr_b = (mt_b == int(MEAS_TYPE_I_FROM)) | (mt_b == int(MEAS_TYPE_I_TO))
                            ci_b = dc_c_env[bi_dc[bpos]]
                            cj_b = dc_c_env[bj_dc[bpos]]
                            vi_b = np.where((ci_b >= 0) & (ci_b < x_arr.size), x_arr[np.clip(ci_b, 0, x_arr.size - 1)], 1.0)
                            vj_b = np.where((cj_b >= 0) & (cj_b < x_arr.size), x_arr[np.clip(cj_b, 0, x_arr.size - 1)], 1.0)
                            v_ref_b = np.maximum(np.maximum(np.abs(vi_b), np.abs(vj_b)), 0.5)
                            scale_b = np.where(is_curr_b, 1.0, v_ref_b)
                            sig_p_dc_ind = scale_b * inv_r_dc[bpos] * float(np.sqrt(2.0)) * sigma_v_dc
                            per_row_thr = apply_potential_to_rate_noise_envelope(
                                per_row_thr,
                                float(eff_threshold),
                                n_rows,
                                rate_rows=dc_br_rows,
                                induced_1sigma=sig_p_dc_ind,
                                weights=weights,
                                z_values=zv_arr,
                                z_est=ze_arr,
                                leverage=leverage,
                                pot_bg_scale=eff_dv_scale,
                                beta_light=0.45,
                                beta_same_sign=0.0,
                            )

        # 3) 低阻抗交流支路/变压器一阶雅可比势-流包络（双条件门控 + 仅轻载保护）
        ac_v_cols_env = np.asarray(getattr(self, "ac_voltage_state_col", ()), dtype=np.intp)
        if H is not None and is_sparse_matrix(H) and ac_v_cols_env.size > 0:
            ac_v_m = (
                (dt_env == int(DEVICE_TYPE_ACNode))
                & np.isin(mt_env, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
                & (weights > 0.5)
                & elig_m
            )
            if int(np.count_nonzero(ac_v_m)) >= 8:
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
                if ac_rate_rows.size > 0:
                    per_row_thr = apply_ac_jacobian_potential_to_flow_envelope(
                        per_row_thr,
                        float(eff_threshold),
                        H,
                        ac_v_mask=ac_v_m,
                        ac_rate_rows=ac_rate_rows,
                        v_state_cols=ac_v_cols_env,
                        theta_state_cols=np.asarray(getattr(self, "ac_theta_state_col", ()), dtype=np.intp),
                        residual=res_arr,
                        normalized=normalized,
                        weights=weights,
                        z_values=zv_arr,
                        z_est=ze_arr,
                        leverage=leverage,
                        bucket_scale_memory=bdr_mem_env,
                        update_scale_memory=update_scale_memory,
                        mem_key_base=-51100,
                    )
        return per_row_thr

    def identify_bad_data(
        self,
        result: EstimateResult,
        threshold: Optional[float] = None,
    ) -> Tuple[List[BadDataItem], np.ndarray]:
        profile_start = time.perf_counter() if self.profile_enabled else None
        # 多能耦合模式的结果（含全局联合结果与各流体子网局部切片）严禁委派给单侧 AC/DC 子估计器；
        # 不可用 measurement_plan_tables is None 反向推断，因为纯电侧混合结果同样不填充该字段。
        has_fluid_subnets = bool(getattr(self, "fluid_estimators", None))
        is_multi_energy_result = has_fluid_subnets and (
            bool(getattr(result, "_is_multi_energy", False))
            or result is self.multi_energy_estimate_result
            or getattr(result, "multi_energy_rows", None) is not None
            or (
                int(getattr(self, "multi_energy_state_count", -2)) > 0
                and int(getattr(result.x, "size", -1)) == int(getattr(self, "multi_energy_state_count", -2))
                and int(getattr(self, "multi_energy_state_count", -2)) != int(getattr(self, "n_state", -3))
            )
        )
        delegate = None if is_multi_energy_result else self._delegate()
        if delegate is not None:
            return delegate.identify_bad_data(result, threshold)
        base_threshold = float(self.params.bad_threshold if threshold is None else threshold)
        measurement_table = getattr(result, "measurement_table", None)
        table_weight = getattr(measurement_table, "weight", None)
        if table_weight is not None and np.asarray(table_weight).size == result.residual.size:
            weights = np.asarray(table_weight, dtype=np.float64)
        else:
            _z, weights = self._measurement_vectors(result.measurements)
        is_pseudo = np.zeros(result.residual.size, dtype=bool)
        if measurement_table is not None and int(measurement_table.idx.size) == result.residual.size:
            is_pseudo = self._bad_data_protected_mask(
                measurement_table,
                is_multi_energy=is_multi_energy_result,
            )
        n_eff_init = (
            int(np.count_nonzero((~is_pseudo) & (weights > 0.0)))
            if is_pseudo is not None
            else int(np.count_nonzero(weights > 0.0))
        )
        eff_threshold, _ = compute_adaptive_bad_threshold(base_threshold, n_eff_init)
        if result.residual.size and eff_threshold > 0.0 and np.all(np.isfinite(result.residual)):
            if is_pseudo is not None:
                cand_h = (~is_pseudo) & (weights > 0.0) & np.isfinite(weights)
            else:
                cand_h = (weights > 0.0) & np.isfinite(weights)
            if np.any(cand_h):
                r_cand_h = np.abs(result.residual[cand_h])
                w_cand_h = weights[cand_h]
                omega_floor_h = np.minimum(1e-12, 1e-12 / np.maximum(w_cand_h, 1.0))
                max_upper_h = float(np.max(r_cand_h / np.sqrt(omega_floor_h)))
                max_lower_h = float(np.max(r_cand_h * np.sqrt(w_cand_h)))
            else:
                max_upper_h = 0.0
                max_lower_h = 0.0
            # 若弱伪量测（w <= 1）存在显著残差，说明相邻高杠杆真实测点可能发生粗差成对掩蔽，禁止早退以进入解封检测
            weak_pseudo_active_h = is_pseudo & (weights > 0.0) & (weights <= 1.0)
            has_large_pseudo_res_h = (
                bool(np.any(np.abs(result.residual[weak_pseudo_active_h]) > 0.05))
                if np.any(weak_pseudo_active_h)
                else False
            )
            if (not has_large_pseudo_res_h) and max_upper_h <= float(eff_threshold) and max_lower_h <= float(eff_threshold):
                self._record_profile_time("bad_data.fast_residual_bound", 0.0)
                if profile_start is not None:
                    self._record_profile_time("bad_data.total", time.perf_counter() - profile_start)
                self._last_leverage_cache = None
                self._last_adaptive_bad_threshold = (obj_id_key(result), float(eff_threshold), None)
                self._last_unmasked_pseudo_rows = set()
                _w_fr_h = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
                _r_fr_h = np.where((~is_pseudo) & (_w_fr_h > 0.0), np.abs(result.residual), 0.0)
                return [], _r_fr_h * np.sqrt(_w_fr_h)
        cached_factor_entry = self._last_estimate_cholmod_factor
        _snap_h = self._last_factor_snapshot

        def _valid_hyb_exact_factor(fac) -> bool:
            if fac is None or getattr(fac, "is_woodbury_solver", False):
                return False
            if bool(getattr(fac, "_closed", False)):
                return False
            if not bool(getattr(fac, "_factorized", True)):
                return False
            return True

        _factor_entry_hit = False
        if (
            cached_factor_entry is not None
            and _snap_h is not None
            and result.H is not None
            and not bool(getattr(result, "_factor_deferred", False))
            and _valid_hyb_exact_factor(cached_factor_entry[1])
            and _snap_h.factor is cached_factor_entry[1]
            and _snap_h.matches(result.H)
            and (match_obj_cache_entry(cached_factor_entry, result.H) or match_obj_cache_entry(cached_factor_entry, result))
        ):
            _factor_entry_hit = True
        cached_factor = cached_factor_entry[1] if _factor_entry_hit else None
        if cached_factor is None and result.H is not None and not bool(getattr(result, "_factor_deferred", False)):
            _tr_snap_h = getattr(result, "_transient_factor_snapshot", None)
            _tr_fac_h = getattr(result, "_transient_exact_factor", None)
            if (
                _tr_snap_h is not None
                and _tr_fac_h is not None
                and _valid_hyb_exact_factor(_tr_fac_h)
                and _tr_snap_h.factor is _tr_fac_h
                and _tr_snap_h.matches(result.H)
            ):
                cached_factor = _tr_fac_h
        lin_pair = self._last_estimate_linear_factor
        cached_lin_factor = (
            lin_pair[1]
            if (
                lin_pair is not None
                and _snap_h is not None
                and result.H is not None
                and not bool(getattr(result, "_factor_deferred", False))
                and _valid_hyb_exact_factor(lin_pair[1])
                and _snap_h.factor is lin_pair[1]
                and _snap_h.matches(result.H)
                and match_obj_cache_entry(lin_pair, result)
            )
            else cached_factor
        )
        effective_n_state = (
            int(result.H.shape[1])
            if result.H is not None
            else int(self.multi_energy_state_count if is_multi_energy_result else self.n_state)
        )
        if result.H is not None:
            H = result.H
        elif is_multi_energy_result:
            me_rows = getattr(result, "multi_energy_rows", None)
            H_full = self._multi_energy_jacobian_sparse(result.x)
            H = H_full[me_rows] if me_rows is not None else H_full
            cached_factor = None
            cached_lin_factor = None
        else:
            if len(result.measurements) == result.residual.size:
                jacobian_measurements = result.measurements
            elif measurement_table is not None and int(measurement_table.idx.size) == result.residual.size:
                jacobian_measurements = MeasurementTableView(measurement_table, normalized=True)
            else:
                jacobian_measurements = getattr(self, "active_measurements", result.measurements)
            H = self.jacobian_sparse(result.x, jacobian_measurements)
            cached_factor = None
            cached_lin_factor = None
        gain = result.gain
        gain_inverse_start = time.perf_counter() if self.profile_enabled else None
        cached_aat_rt = self._last_estimate_aat_runtime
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
        me_scales = getattr(result, "_state_base_scales", None)
        H_lev = None
        use_pu_lev = (
            is_multi_energy_result
            and me_scales is not None
            and np.asarray(me_scales).size == int(H.shape[1])
        )
        if use_pu_lev:
            # 杠杆率尺度不变恒等式：H G^-1 H^T == H_pu G_pu^-1 H_pu^T，在良态标幺空间求逆/复用缓存因子
            s_vec = np.asarray(me_scales, dtype=np.float64)
            me_sec_mod_any = False
            self._last_me_bdr_secant_cache = None
            if is_sparse_matrix(H):
                H_csr_l = H if getattr(H, "format", None) == "csr" else H.tocsr()
                if self.fluid_estimators and result.x is not None:
                    sel_me_rows = np.asarray(
                        getattr(result, "multi_energy_rows", np.arange(self.multi_energy_measurement_count, dtype=np.int64)),
                        dtype=np.int64,
                    )
                    if sel_me_rows.size == int(H_csr_l.shape[0]):
                        for fk_sec, fest_sec in self.fluid_estimators.items():
                            if not fest_sec._mixed_active() or fest_sec.n_passive_flow <= 0:
                                continue
                            sl_sec = self.fluid_state_slices.get(fk_sec)
                            ms_sec = self.fluid_measurement_slices.get(fk_sec)
                            if sl_sec is None or ms_sec is None:
                                continue
                            plan_sec = fest_sec._get_compiled_meas_plan(fest_sec.active_measurements)
                            sub_law_r = np.asarray(plan_sec.get("law_rows", ()), dtype=np.int64)
                            sub_law_p = np.asarray(plan_sec.get("law_pidx", ()), dtype=np.int64)
                            if sub_law_r.size == 0 or sub_law_r.size != sub_law_p.size:
                                continue
                            g_law_r = int(ms_sec.start) + sub_law_r
                            pos_loc = np.searchsorted(sel_me_rows, g_law_r)
                            in_sel = (pos_loc < sel_me_rows.size) & (sel_me_rows[np.minimum(pos_loc, max(sel_me_rows.size - 1, 0))] == g_law_r)
                            if not np.any(in_sel):
                                continue
                            H_csr_l, sub_did_mod = fest_sec._apply_bdr_secant_floor_to_jacobian(
                                H_csr_l,
                                result.x[sl_sec],
                                result.residual,
                                weights,
                                is_pseudo,
                                float(base_threshold),
                                col_offset=int(sl_sec.start),
                                law_local_rows=pos_loc[in_sel],
                                law_pidx=sub_law_p[in_sel],
                            )
                            if sub_did_mod:
                                me_sec_mod_any = True
                if me_sec_mod_any:
                    cached_factor = None
                    cached_lin_factor = None
                    cached_aat_op = None
                    gain = None
                H_lev = H_csr_l.copy()
                if H_lev.nnz > 0:
                    H_lev.data = H_csr_l.data * s_vec[H_csr_l.indices]
            else:
                H_lev = np.asarray(H, dtype=np.float64) * s_vec[None, :]
            lev_weights = weights
            if is_pseudo is not None and np.any(is_pseudo):
                h_lev_sq = sparse_row_sq_sum(H_lev)
                real_l_m = (~is_pseudo) & np.isfinite(weights) & (weights > 0.0) & (weights <= 1.0e7)
                real_l_e = weights[real_l_m] * h_lev_sq[real_l_m]
                val_l_e = real_l_e[np.isfinite(real_l_e) & (real_l_e > 1.0e-12) & (real_l_e < 1.0e13)]
                ref_l_e = max(float(np.percentile(val_l_e, 85)), 100.0) if val_l_e.size else 100.0
                lev_e_cap = min(max(1.0e6 * ref_l_e, 1.0e8), 2.5e10)
                ps_idx = np.flatnonzero(is_pseudo & ((weights * h_lev_sq) > lev_e_cap))
                if ps_idx.size > 0:
                    lev_weights = weights.copy()
                    lev_weights[ps_idx] = np.minimum(
                        lev_weights[ps_idx],
                        np.maximum(1.0, lev_e_cap / np.maximum(h_lev_sq[ps_idx], 1.0e-12)),
                    )
                    # 权重已按伪量测杠杆上限截断：必须同步清空绑定旧权重的精确因子与增益缓存，
                    # 确保杠杆矩阵 G_lev = H_lev^T W_lev H_lev 与 lev_weights 严格自洽
                    cached_factor = None
                    cached_lin_factor = None
                    cached_aat_op = None
                    gain = None
            if gain is not None:
                if is_sparse_matrix(gain):
                    D_s = diags(s_vec, format="csc")
                    gain_lev = (D_s @ gain.tocsc() @ D_s).tocsr()
                else:
                    gain_lev = np.asarray(gain, dtype=np.float64) * s_vec[:, None] * s_vec[None, :]
            elif cached_factor is None and cached_lin_factor is None:
                gain_lev, _rhs = build_normal_equations(H_lev, result.residual, lev_weights)
                if me_sec_mod_any and is_sparse_matrix(gain_lev):
                    eq_me_fac = build_equilibrated_superlu_factor(gain_lev.tocsc())
                    if eq_me_fac is not None:
                        cached_lin_factor = eq_me_fac
                        self._last_me_bdr_secant_cache = (obj_id_key(result), H_csr_l, eq_me_fac)
            else:
                gain_lev = None
        else:
            H_lev = H
            lev_weights = weights
            if gain is None and cached_factor is None and cached_lin_factor is None:
                gain, _rhs = build_normal_equations(H, result.residual, weights)
            gain_lev = gain
        leverage = measurement_leverage_for_bad_data(
            H_lev,
            gain_lev,
            cholmod_factor=cached_factor,
            aat_operand=cached_aat_op,
            linear_factor=cached_lin_factor,
            weights=lev_weights,
            residual=result.residual,
            is_pseudo=is_pseudo,
            dense_state_limit=256 if is_multi_energy_result else 5000,
            sparse_threshold=256 if is_multi_energy_result else None,
            sparse_state_limit=500_000 if is_multi_energy_result else None,
        )
        if leverage is None and gain_lev is None:
            # 极少数极端情况稀疏杠杆回退时再兜底构造良态标幺增益矩阵
            gain_fb, _rhs = build_normal_equations(H_lev, result.residual, lev_weights)
            leverage = measurement_leverage_for_bad_data(
                H_lev,
                gain_fb,
                weights=lev_weights,
                residual=result.residual,
                is_pseudo=is_pseudo,
            )
        if gain_inverse_start is not None:
            self._record_profile_time("bad_data.gain_inverse", time.perf_counter() - gain_inverse_start)
        # 截断（非驻点）估计双层自适应前瞻合取检验：
        # - 多能流体耦合网：沿用标幺牛顿前瞻合取检验（max_step_pu=2.0）与标准 gamma=0.02；
        # - 纯电交直流混合网：采用统一双层自适应算子（无阻尼/弱阻尼良态行牛顿前瞻合取 max_step_pu=0.5 保留 GLRT，
        #   大阻尼或越界回退行无缝退守保守动态收缩 gamma=0.35）。
        if is_multi_energy_result:
            res_for_id = np.asarray(result.residual, dtype=np.float64)
            me_lookahead_used = False
            if (
                leverage is not None
                and not bool(getattr(result, "converged", False))
                and bool(self.BDR_NEWTON_LOOKAHEAD)
            ):
                la_fac_me = cached_lin_factor if cached_lin_factor is not None else (cached_factor if callable(cached_factor) else None)
                la_gain_use = gain_lev
                if la_fac_me is None and la_gain_use is None and H_lev is not None:
                    try:
                        la_gain_use, _ = build_normal_equations(H_lev, result.residual, lev_weights)
                    except Exception:
                        la_gain_use = None
                try:
                    r_la_me = newton_lookahead_residual(H_lev, result.residual, lev_weights, factor=la_fac_me, gain_pu=la_gain_use)
                except Exception:
                    r_la_me = None
                if r_la_me is not None and r_la_me.size == res_for_id.size:
                    res_for_id = r_la_me
                    me_lookahead_used = True
            use_conv_shrink = True
            normalized, critical_mask = compute_normalized_residuals_for_bad_data(
                result.residual,
                weights,
                leverage,
                is_pseudo=is_pseudo,
                converged=True,
            )
            if me_lookahead_used:
                # 暂态稳健合取检验：当前残差与牛顿前瞻（预测驻点）残差同时显著才判为粗差
                normalized_la_me, _crit_la_me = compute_normalized_residuals_for_bad_data(
                    res_for_id,
                    weights,
                    leverage,
                    is_pseudo=is_pseudo,
                    converged=True,
                )
                normalized = np.minimum(normalized, normalized_la_me)
        else:
            la_fac_hyb = cached_lin_factor if cached_lin_factor is not None else (cached_factor if callable(cached_factor) else None)
            normalized, critical_mask, use_conv_shrink, _hyb_la_used = compute_electric_lookahead_conjunctive_residuals(
                H_lev,
                result.residual,
                weights,
                leverage,
                is_pseudo=is_pseudo,
                converged=bool(result.converged),
                factor=la_fac_hyb,
                gain=gain_lev,
                final_lm_damping=float(getattr(result, "_final_lm_damping", 0.0)),
                max_step_pu=0.5,
                allow_lookahead=bool(self.BDR_NEWTON_LOOKAHEAD),
            )
        z_vals_hyb = (
            np.asarray(measurement_table.value, dtype=np.float64)
            if (measurement_table is not None and int(measurement_table.value.size) == result.residual.size)
            else None
        )
        unmasked_pp = unmask_pseudo_paired_gross_errors(
            H_lev if H_lev is not None else result.H,
            result.residual,
            weights,
            leverage,
            normalized,
            critical_mask,
            is_pseudo=is_pseudo,
            z_values=z_vals_hyb,
        )
        self._last_unmasked_pseudo_rows = set(int(r) for r in unmasked_pp.tolist())
        # 固定流量解耦纯热力稳健 IRLS 粗差显影（覆盖纯热网、纯蒸汽网及多能耦合网热/汽子网）：
        # 不修改耦合雅可比 dim_w_cap，仅在纯热力线性子空间以强守恒权重穿透高权自掩蔽与跨场杠杆隐身；
        # 严格在 compute_adaptive_bad_threshold 之后注入其自标定得分，防止被显影出的高分反过来撑爆同组桶阈值引发自我掩蔽。
        me_thermal_quiet_good: set[int] = set()
        me_thermal_bad_lps: set[int] = set()
        me_thermal_bad_score_map: Dict[int, float] = {}
        if is_multi_energy_result and result.x is not None and bool(getattr(self, "fluid_estimators", None)):
            me_rows_dec = getattr(result, "multi_energy_rows", None)
            if me_rows_dec is not None:
                me_rows_arr = np.asarray(me_rows_dec, dtype=np.int64)
            else:
                me_rows_arr = np.arange(normalized.size, dtype=np.int64)
            g_to_loc_dec = {int(gr): int(lp) for lp, gr in enumerate(me_rows_arr.tolist())}
            for fk_dec, fest_dec in self.fluid_estimators.items():
                if not (bool(getattr(fest_dec.network, "thermal", False)) or bool(getattr(fest_dec.network, "steam", False))):
                    continue
                f_sl_dec = self.fluid_state_slices.get(fk_dec)
                f_ms_dec = self.fluid_measurement_slices.get(fk_dec)
                if f_sl_dec is None or f_ms_dec is None:
                    continue
                f_start_d, f_stop_d = int(f_ms_dec.start), int(f_ms_dec.stop)
                f_cnt_d = f_stop_d - f_start_d
                if f_cnt_d <= 0 or int(f_sl_dec.stop) > int(result.x.size):
                    continue
                f_tbl_d = getattr(getattr(fest_dec, "active_measurements", None), "table", None)
                if f_tbl_d is None or int(f_tbl_d.value.size) != f_cnt_d:
                    continue
                w_f_cur = np.zeros(f_cnt_d, dtype=np.float64)
                z_f_cur = np.asarray(f_tbl_d.value, dtype=np.float64).copy()
                prot_f_cur = np.ones(f_cnt_d, dtype=bool)
                for r_loc_f in range(f_cnt_d):
                    lp_me = g_to_loc_dec.get(f_start_d + r_loc_f)
                    if lp_me is not None and 0 <= lp_me < normalized.size:
                        w_f_cur[r_loc_f] = float(weights[lp_me])
                        if z_vals_hyb is not None and lp_me < z_vals_hyb.size:
                            z_f_cur[r_loc_f] = float(z_vals_hyb[lp_me])
                        prot_f_cur[r_loc_f] = bool(is_pseudo[lp_me]) if is_pseudo is not None else False
                th_bad_sc, th_quiet_loc = fest_dec._decoupled_thermal_irls_bad_scores(
                    np.asarray(result.x[f_sl_dec], dtype=np.float64),
                    z_f_cur,
                    w_f_cur,
                    prot_f_cur,
                )
                if th_bad_sc:
                    for r_f_b, sc_f_b in th_bad_sc.items():
                        lp_b = g_to_loc_dec.get(f_start_d + int(r_f_b))
                        if lp_b is not None and 0 <= lp_b < normalized.size and weights[lp_b] > 0.0:
                            if is_pseudo is None or not bool(is_pseudo[lp_b]):
                                critical_mask[lp_b] = False
                                me_thermal_bad_lps.add(lp_b)
                                prev_sc_b = me_thermal_bad_score_map.get(lp_b, 0.0)
                                if float(sc_f_b) > prev_sc_b:
                                    me_thermal_bad_score_map[lp_b] = float(sc_f_b)
                    for r_f_q in th_quiet_loc:
                        lp_q = g_to_loc_dec.get(f_start_d + int(r_f_q))
                        if lp_q is not None and 0 <= lp_q < normalized.size:
                            me_thermal_quiet_good.add(lp_q)
        self._last_decoupled_thermal_bad_rows = (obj_id_key(result), me_thermal_bad_lps)
        self._last_me_critical_mask = (obj_id_key(result), np.asarray(critical_mask, dtype=bool).copy())
        n_eff_nc = (
            int(np.count_nonzero((~is_pseudo) & (weights > 0.0) & (~critical_mask)))
            if is_pseudo is not None
            else int(np.count_nonzero((weights > 0.0) & (~critical_mask)))
        )
        me_group_ids: Optional[np.ndarray] = None
        if (
            is_multi_energy_result
            and measurement_table is not None
            and getattr(measurement_table, "device_type_code", None) is not None
            and getattr(measurement_table, "meas_type_code", None) is not None
            and int(np.asarray(measurement_table.device_type_code).size) == normalized.size
            and int(np.asarray(measurement_table.meas_type_code).size) == normalized.size
        ):
            # 多能混合表跨能域 + 跨物理量纲分组：隔离电侧标幺值（含 AC 11/12 与 DC 13/14 解耦）与各流体有名值
            dt_me = np.asarray(measurement_table.device_type_code, dtype=np.int16)
            mt_me = np.asarray(measurement_table.meas_type_code, dtype=np.int16)
            me_group_ids = np.full(normalized.size, 12, dtype=np.int64)
            is_v_me = np.isin(mt_me, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
            me_group_ids[is_v_me] = 11
            ac_codes_me = tuple(int(code) for name, code in DEVICE_TYPE_CODES.items() if name.startswith("AC"))
            dc_codes_me = tuple(
                int(code)
                for name, code in DEVICE_TYPE_CODES.items()
                if name.startswith("DC") and not name.startswith("DCAC")
            )
            if ac_codes_me and dc_codes_me:
                is_ac_me = np.isin(dt_me, ac_codes_me)
                is_dc_me = np.isin(dt_me, dc_codes_me)
                real_m_me = (weights > 0.5) & ((~is_pseudo) if is_pseudo is not None else True)
                if int(np.count_nonzero(is_ac_me & real_m_me)) >= 48 and int(np.count_nonzero(is_dc_me & real_m_me)) >= 48:
                    me_group_ids[is_dc_me] = np.where(is_v_me[is_dc_me], 13, 14)
            p_c = tuple(int(MEAS_TYPE_CODES[k]) for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO") if k in MEAS_TYPE_CODES)
            f_c = tuple(int(MEAS_TYPE_CODES[k]) for k in ("FLOW", "FLOW_FROM", "FLOW_TO") if k in MEAS_TYPE_CODES)
            h_c = tuple(int(MEAS_TYPE_CODES[k]) for k in ("ENTHALPY", "H_FROM", "H_TO") if k in MEAS_TYPE_CODES)
            q_c = tuple(int(MEAS_TYPE_CODES[k]) for k in ("HEAT", "HEAT_PRIMARY", "HEAT_SECONDARY") if k in MEAS_TYPE_CODES)
            tr_c = tuple(int(MEAS_TYPE_CODES[k]) for k in ("T_RETURN", "TR_FROM", "TR_TO") if k in MEAS_TYPE_CODES)
            eq_c = tuple(
                int(MEAS_TYPE_CODES[k])
                for k in ("PIPE_LAW", "REG_LAW", "FLOW_BALANCE", "TS_BALANCE", "TR_BALANCE", "H_BALANCE", "P_LOSS_BALANCE")
                if k in MEAS_TYPE_CODES
            )
            sub_k = np.full(normalized.size, 3, dtype=np.int64)
            if p_c:
                sub_k[np.isin(mt_me, p_c)] = 1
            if f_c:
                sub_k[np.isin(mt_me, f_c)] = 2
            if h_c:
                sub_k[np.isin(mt_me, h_c)] = 4
            if q_c:
                sub_k[np.isin(mt_me, q_c)] = 5
            if tr_c:
                sub_k[np.isin(mt_me, tr_c)] = 6
            if eq_c:
                sub_k[np.isin(mt_me, eq_c)] = 7
            for dom_base, prefix_s in ((20, "Gas"), (30, "Heat"), (40, "Hydro"), (50, "Steam"), (60, "Water")):
                dom_codes = [int(code) for name, code in DEVICE_TYPE_CODES.items() if name.startswith(prefix_s)]
                if dom_codes:
                    dm = np.isin(dt_me, dom_codes)
                    if np.any(dm):
                        me_group_ids[dm] = dom_base + sub_k[dm]
        elif not is_multi_energy_result:
            me_group_ids = build_electric_measurement_group_ids(
                measurement_table,
                VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
            )

        z_vals_id = (
            np.asarray(measurement_table.value, dtype=np.float64)
            if (measurement_table is not None and int(np.asarray(measurement_table.value).size) == normalized.size)
            else (result.z_est + result.residual if (result.z_est is not None and result.residual is not None) else None)
        )
        jac_row_norms_id: Optional[np.ndarray] = None
        if H is not None and is_sparse_matrix(H) and int(H.shape[0]) == normalized.size:
            H_id_me = H if getattr(H, "format", None) == "csr" else H.tocsr()
            if H_id_me.nnz > 0:
                sc_id_me = getattr(result, "_state_base_scales", None)
                if sc_id_me is not None and np.asarray(sc_id_me).size == int(H_id_me.shape[1]):
                    sc_arr_me = np.asarray(sc_id_me, dtype=np.float64)
                    jac_row_norms_id = np.sqrt(sparse_row_sq_sum(H_id_me, sc_arr_me * sc_arr_me))
                else:
                    jac_row_norms_id = np.sqrt(sparse_row_sq_sum(H_id_me))
        z_est_thr_id = (
            deleted_prediction_magnitude_proxy(z_vals_id, result.z_est, result.residual, weights, leverage)
            if (z_vals_id is not None and result.z_est is not None and result.residual is not None)
            else result.z_est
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
            group_ids=me_group_ids,
            z_values=z_vals_id,
            z_est=z_est_thr_id,
            leverage=leverage,
            jacobian_row_norms=jac_row_norms_id,
            bucket_scale_memory=self._bdr_bucket_scale_memory,
            update_scale_memory=bool(self._bdr_update_scale_memory or result.converged),
            converged=bool(
                use_conv_shrink
                and not getattr(result, "_iter_capped", False)
                and not getattr(result, "_coarse_stopped", False)
            ),
            min_bucket_size=8 if me_group_ids is not None else 30,
        )
        # 跨通道势-率方差传播包络（多能流体 + 低阻直流 + 低阻抗交流）
        per_row_thr = self._apply_cross_channel_envelopes(
            per_row_thr,
            float(eff_threshold),
            measurement_table,
            group_ids=me_group_ids,
            is_multi_energy_result=is_multi_energy_result,
            H=H,
            state_x=result.x,
            residual=result.residual,
            normalized=normalized,
            weights=weights,
            z_values=z_vals_id,
            z_est=z_est_thr_id,
            leverage=leverage,
            protected_mask=is_pseudo,
            critical_mask=critical_mask,
            update_scale_memory=bool(self._bdr_update_scale_memory or result.converged),
        )
        if me_thermal_bad_score_map:
            # 经纯热力学守恒闭合验证的 IRLS 显影分已自带稳健尺度学生化，在自适应门限之后注入，
            # 并封顶其逐行门限防止被未收敛热力残差拖偏撑大的桶阈值二次屏蔽
            th_irls_thr_cap = max(float(eff_threshold), 6.0)
            for _lp_tb, _sc_tb in me_thermal_bad_score_map.items():
                if 0 <= _lp_tb < normalized.size:
                    if _sc_tb > float(normalized[_lp_tb]):
                        normalized[_lp_tb] = float(_sc_tb)
                    if per_row_thr is not None and float(per_row_thr[_lp_tb]) > th_irls_thr_cap:
                        per_row_thr[_lp_tb] = th_irls_thr_cap
        self._last_adaptive_bad_threshold = (obj_id_key(result), float(eff_threshold), per_row_thr)
        self._last_adaptive_bad_groups = (obj_id_key(result), me_group_ids)
        if me_thermal_quiet_good:
            for _lp_qg in me_thermal_quiet_good:
                if 0 <= _lp_qg < normalized.size:
                    normalized[_lp_qg] = 0.0
        bad_items: List[BadDataItem] = []
        hit_indices = (
            np.where(normalized > per_row_thr)[0]
            if per_row_thr is not None
            else np.where(normalized > eff_threshold)[0]
        )
        for idx in hit_indices:
            row_pos = int(idx)
            if is_pseudo is not None and row_pos < is_pseudo.size and bool(is_pseudo[row_pos]):
                continue
            meas = (
                measurement_from_table_row(measurement_table, row_pos)
                if measurement_table is not None
                else result.measurements[row_pos]
            )
            measured_value = (
                float(measurement_table.value[row_pos])
                if measurement_table is not None
                else float(meas.value)
            )
            bad_items.append(
                BadDataItem(
                    measurement=meas,
                    residual=float(result.residual[idx]),
                    normalized_residual=float(normalized[idx]),
                    estimated_value=float(result.z_est[idx]),
                    measured_value=measured_value,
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
        self._last_leverage_cache = (obj_id_key(result), leverage, cached_factor)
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
        delegate = self._delegate()
        if delegate is not None and not (self.fluid_estimators and result is self.multi_energy_estimate_result):
            self.se_result = delegate.build_se_result(
                result,
                bad_items=bad_items,
                normalized_residual=normalized_residual,
                threshold=threshold,
                result_mode=mode,
            )
            return self.se_result
        if self.fluid_estimators and result is self.multi_energy_estimate_result:
            if bad_items is None or normalized_residual is None:
                computed_bad_items, computed_normalized = self.identify_bad_data(result, threshold)
                if bad_items is None:
                    bad_items = computed_bad_items
                if normalized_residual is None:
                    normalized_residual = computed_normalized
            self.se_result = self._build_result_from_table(
                result,
                bad_items=bad_items,
                normalized_residual=np.asarray(normalized_residual, dtype=np.float64),
                result_mode=mode,
                all_measurement_table=self._multi_energy_measurement_table,
            )
            return self.se_result
        if bad_items is None or normalized_residual is None:
            computed_bad_items, computed_normalized = self.identify_bad_data(result, threshold)
            if bad_items is None:
                bad_items = computed_bad_items
            if normalized_residual is None:
                normalized_residual = computed_normalized
        all_table = getattr(self.measurements, "table", None)
        prefilter_reasons = getattr(all_table, "prefilter_reason", getattr(self, "_prefilter_reasons", None))
        active_src_rows = self.active_measurement_rows
        if mode == "summary":
            self.se_result = build_seresult_summary_from_table(
                result,
                bad_items=bad_items,
                all_measurement_table=all_table,
                active_source_rows=active_src_rows,
                prefilter_reasons=prefilter_reasons,
            )
            return self.se_result
        self.se_result = build_seresult_full_from_table(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            all_measurement_table=all_table,
            active_source_rows=active_src_rows,
            prefilter_reasons=prefilter_reasons,
        )
        return self.se_result

    def apply_state(self, x: np.ndarray) -> None:
        """Apply an estimated hybrid state vector back to the underlying network arrays."""
        if not self._prepared:
            self.prepare()
        x_arr = np.asarray(x, dtype=np.float64)
        delegate = self._delegate()
        if delegate is not None:
            elec_n = int(getattr(delegate, "n_state", x_arr.size))
            delegate.apply_state(x_arr[:elec_n] if x_arr.size > elec_n else x_arr)
            if (
                getattr(self, "fluid_estimators", None)
                and getattr(self, "fluid_state_slices", None)
                and int(x_arr.size) == int(getattr(self, "multi_energy_state_count", -1))
            ):
                for fk_a, fest_a in self.fluid_estimators.items():
                    sl_a = self.fluid_state_slices.get(fk_a)
                    if sl_a is not None and hasattr(fest_a, "_write_back_state"):
                        fest_a._write_back_state(x_arr[sl_a])
            return
        if self._ac_sub_estimator is not None and self.ac_n_state > 0:
            self._ac_sub_estimator.apply_state(x_arr[: self.ac_n_state])
        if self._dc_sub_estimator is not None and self.dc_n_state > 0:
            self._dc_sub_estimator.apply_state(
                x_arr[self.dc_state_start : self.dc_state_start + self.dc_n_state]
            )
        if self.dcac_converters and self.dcac_p_dc_state_col is not None and len(self.dcac_p_dc_state_col) == len(self.dcac_converters):
            n_conv = len(self.dcac_converters)
            p_dc = x_arr[self.dcac_p_dc_state_col]
            p_ac = x_arr[self.dcac_p_ac_state_col]
            q_ac = x_arr[self.dcac_q_ac_state_col]
            dc_v_cols = np.asarray(getattr(self, "_dcac_dc_v_col_by_pos", np.full(n_conv, -1, dtype=np.int32)), dtype=np.int32)
            ac_v_cols = np.asarray(getattr(self, "_dcac_ac_v_col_by_pos", np.full(n_conv, -1, dtype=np.int32)), dtype=np.int32)
            v_dc = np.asarray(getattr(self, "_dcac_dc_v_default_by_pos", np.ones(n_conv, dtype=np.float64)), dtype=np.float64).copy()
            v_ac = np.asarray(getattr(self, "_dcac_ac_v_default_by_pos", np.ones(n_conv, dtype=np.float64)), dtype=np.float64).copy()
            v_floor_ap = float(self.voltage_floor or 0.0)
            has_dc_v = dc_v_cols >= 0
            if np.any(has_dc_v):
                v_dc[has_dc_v] = np.maximum(x_arr[dc_v_cols[has_dc_v]], v_floor_ap)
            has_ac_v = ac_v_cols >= 0
            if np.any(has_ac_v):
                v_ac[has_ac_v] = np.maximum(x_arr[ac_v_cols[has_ac_v]], v_floor_ap)
            min_v = float(self.min_current_voltage or 1e-6)
            i_dc = np.zeros(n_conv, dtype=np.float64)
            np.divide(p_dc, v_dc, out=i_dc, where=np.abs(v_dc) > min_v)
            i_ac = np.zeros(n_conv, dtype=np.float64)
            np.divide(np.hypot(p_ac, q_ac), v_ac, out=i_ac, where=np.abs(v_ac) > min_v)
            for pos, conv in enumerate(self.dcac_converters):
                conv.dc_p = float(p_dc[pos])
                conv.ac_p = float(p_ac[pos])
                conv.ac_q = float(q_ac[pos])
                conv.dc_i = float(i_dc[pos])
                conv.ac_i = float(i_ac[pos])
            ppc = getattr(self.network, "ppc", None)
            dcac_arr = ppc.get("dcac") if isinstance(ppc, dict) else None
            if isinstance(dcac_arr, np.ndarray) and dcac_arr.ndim == 2 and dcac_arr.shape[0] > 0:
                idx_to_row = {
                    int(dcac_arr[r, DCAC_COLS["idx"]]): r
                    for r in range(int(dcac_arr.shape[0]))
                }
                for pos, conv in enumerate(self.dcac_converters):
                    row_i = idx_to_row.get(int(getattr(conv, "idx", -1)))
                    if row_i is not None:
                        dcac_arr[row_i, DCAC_COLS["dc_p"]] = float(p_dc[pos])
                        dcac_arr[row_i, DCAC_COLS["ac_p"]] = float(p_ac[pos])
                        dcac_arr[row_i, DCAC_COLS["ac_q"]] = float(q_ac[pos])
                        dcac_arr[row_i, DCAC_COLS["dc_i"]] = float(i_dc[pos])
                        dcac_arr[row_i, DCAC_COLS["ac_i"]] = float(i_ac[pos])
        if (
            getattr(self, "fluid_estimators", None)
            and getattr(self, "fluid_state_slices", None)
            and int(x_arr.size) == int(getattr(self, "multi_energy_state_count", -1))
        ):
            for fk_a, fest_a in self.fluid_estimators.items():
                sl_a = self.fluid_state_slices.get(fk_a)
                if sl_a is not None and hasattr(fest_a, "_write_back_state"):
                    fest_a._write_back_state(x_arr[sl_a])

    def install_measurement_runtime(self, measurements):
        """安装混合量测视图为当前活跃数组运行时（与 AC/DC SE 接口保持一致）。"""
        if not self._prepared:
            self.prepare()
        delegate = self._delegate()
        if delegate is not None:
            rt = delegate.install_measurement_runtime(measurements)
            self.active_measurements = delegate.active_measurements
            self.active_z = delegate.active_z
            self.active_weight = delegate.active_weight
            self.active_uniform_weight = getattr(delegate, "active_uniform_weight", None)
            self.active_weights_are_uniform = bool(getattr(delegate, "active_weights_are_uniform", False))
            self._initial_observability_cache = None
            self._observability_matrix_cache = None
            self._last_estimate_cholmod_factor = None
            self._last_estimate_linear_factor = None
            self._last_factor_snapshot = None
            self._last_bad_data_cache = None
            self._last_leverage_cache = None
            self._last_adaptive_bad_threshold = None
            self._last_estimate_aat_runtime = None
            self._last_unmasked_pseudo_rows = set()
            self._last_adaptive_bad_groups = None
            self._last_me_critical_mask = None
            self._last_decoupled_thermal_bad_rows = set()
            if hasattr(self, "_invalidate_active_key_caches"):
                self._invalidate_active_key_caches()
            return rt
        normalized = self._normalize_measurements(measurements)
        table = getattr(normalized, "table", None)
        if table is None or int(table.idx.size) != len(normalized):
            table = _measurement_table_from_measurements(normalized)
            normalized = MeasurementTableView(table, normalized=True)
        by_code = rows_by_device_type_code(table)
        partitions = partition_measurements_by_code(
            normalized,
            self._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE,
            table_builder=_measurement_table_from_measurements,
            rows_by_device_type_code=by_code,
            as_view=True,
            sides=("ac", "dc", "hybrid"),
        )
        self.active_measurements = normalized
        self.active_measurement_table = table
        self.active_measurement_rows = None
        self.ac_meas_rows = partitions.rows["ac"].astype(np.int32, copy=False)
        self.dc_meas_rows = partitions.rows["dc"].astype(np.int32, copy=False)
        self.hybrid_meas_rows = partitions.rows["hybrid"].astype(np.int32, copy=False)
        self.ac_meas = partitions.measurements["ac"]
        self.dc_meas = partitions.measurements["dc"]
        self.hybrid_meas = partitions.measurements["hybrid"]
        self._active_ac_hybrid_rows = self.ac_meas_rows.copy()
        self._active_dc_hybrid_rows = self.dc_meas_rows.copy()
        self._active_ac_sub_measurements = self.ac_meas
        self._active_dc_sub_measurements = self.dc_meas
        self._active_ac_sub_rows = np.arange(len(self.ac_meas), dtype=np.int32)
        self._active_dc_sub_rows = np.arange(len(self.dc_meas), dtype=np.int32)
        self._active_ac_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        self._active_dc_delegated_row_mask = np.zeros(len(self.active_measurements), dtype=bool)
        if self._active_ac_hybrid_rows.size:
            self._active_ac_delegated_row_mask[self._active_ac_hybrid_rows] = True
        if self._active_dc_hybrid_rows.size:
            self._active_dc_delegated_row_mask[self._active_dc_hybrid_rows] = True
        self._active_measurement_blocks = {
            "ac": self._MeasurementSideBlock(
                self.ac_meas_rows,
                self.ac_meas,
                self._sub_measurement_plan_tables(self._ac_sub_estimator, self.ac_meas),
            ),
            "dc": self._MeasurementSideBlock(
                self.dc_meas_rows,
                self.dc_meas,
                self._sub_measurement_plan_tables(self._dc_sub_estimator, self.dc_meas),
            ),
            "hybrid": self._MeasurementSideBlock(self.hybrid_meas_rows, self.hybrid_meas),
        }
        self._active_hybrid_measurement_plan = self._build_hybrid_measurement_plan(
            self._active_measurement_blocks["hybrid"],
            side_blocks=self._active_measurement_blocks,
        )
        self.active_z = np.asarray(table.value, dtype=np.float64)
        self.active_weight = np.asarray(table.weight, dtype=np.float64)
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._active_normal_pattern = None
        self._jacobian_builder = SparseJacobianBuilder((len(self.active_measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._sub_jacobian_stamp_cache = {}
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._weak_direction_candidate_jacobian_cache = None
        self._last_estimate_cholmod_factor = None
        self._last_estimate_linear_factor = None
        self._last_factor_snapshot = None
        self._last_bad_data_cache = None
        self._last_leverage_cache = None
        self._last_adaptive_bad_threshold = None
        self._last_estimate_aat_runtime = None
        self._last_unmasked_pseudo_rows = set()
        self._last_adaptive_bad_groups = None
        self._last_me_critical_mask = None
        self._last_decoupled_thermal_bad_rows = set()
        self._measurement_activity_summary_cache = None
        self._invalidate_real_voltage_seed_cache()
        if hasattr(self, "_invalidate_active_key_caches"):
            self._invalidate_active_key_caches()
        return self._active_measurement_blocks

    def measurement_device_counts(self) -> Dict[int, int]:
        """Return measurement device counts keyed by device_type_code, matching AC/DC SE."""
        delegate = self._delegate()
        if delegate is not None:
            return delegate.measurement_device_counts()
        counts: Dict[int, int] = {}
        if self._ac_sub_estimator is not None:
            counts.update(self._ac_sub_estimator.measurement_device_counts())
        if self._dc_sub_estimator is not None:
            counts.update(self._dc_sub_estimator.measurement_device_counts())
        counts[DEVICE_TYPE_DCACConverter] = len(getattr(self, "dcac_converters", ()))
        return counts

    def measurement_device_names(self, requested_codes=None) -> Dict[int, np.ndarray]:
        """Return measurement device name arrays keyed by device_type_code, matching AC/DC SE."""
        delegate = self._delegate()
        if delegate is not None:
            return delegate.measurement_device_names(requested_codes)
        if requested_codes is None:
            codes = list(self.measurement_device_counts().keys())
        else:
            codes = [int(code) for code in requested_codes]
        return self._measurement_name_arrays_by_type_code(codes)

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
        if not self._prepared:
            self.prepare()
        if not self._prepare_active_measurements:
            self.finalize_prepare(prepare_active_measurements=True)
        if self.fluid_estimators:
            return self._run_multi_energy(
                result_mode=result_mode,
                remove_bad_data=remove_bad_data,
                bad_threshold=bad_threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                skip_bad_data=skip_bad_data,
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                observability=observability,
            )
        electric_result = self._run_electric(
            result_mode=result_mode,
            remove_bad_data=remove_bad_data,
            bad_threshold=bad_threshold,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            skip_bad_data=skip_bad_data,
            verbose=verbose,
            final_diagnostics=final_diagnostics,
            observability=observability,
        )
        self.fluid_se_rc = {}
        self.fluid_se_errors = {}
        self._build_multi_energy_result(electric_result)
        return electric_result

    def _run_electric(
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
        if not self._prepared:
            self.prepare()
        if self._fluid_only:
            return None
        mode = normalize_seresult_result_mode(result_mode)
        threshold = self.params.bad_threshold if bad_threshold is None else bad_threshold
        array_only = mode == "array"
        delegate = self._delegate()
        if delegate is not None:
            previous_measurements = delegate.measurements
            result = delegate.run(
                result_mode=mode,
                remove_bad_data=remove_bad_data,
                bad_threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                skip_bad_data=skip_bad_data,
                verbose=verbose,
                final_diagnostics=final_diagnostics,
                observability=observability,
            )
            if delegate.measurements is not previous_measurements:
                self._adopt_delegate(delegate, "ac" if isinstance(delegate, ACStateEstimator) else "dc")
                self.meas_ppc = delegate.meas_ppc
            self.observability_result = getattr(delegate, "observability_result", None)
            self.estimate_result = getattr(delegate, "estimate_result", None)
            self.converged = bool(getattr(delegate, "converged", getattr(self.estimate_result, "converged", False)))
            self.iterations = int(getattr(delegate, "iterations", getattr(self.estimate_result, "iterations", 0)))
            self.removed_bad_data = list(getattr(delegate, "removed_bad_data", []) or [])
            self.bad_items = list(getattr(delegate, "bad_items", []) or [])
            self.normalized_residual = np.asarray(
                getattr(delegate, "normalized_residual", np.array([], dtype=np.float64)),
                dtype=np.float64,
            )
            self.active_measurements = getattr(delegate, "active_measurements", self.active_measurements)
            self.active_z = getattr(delegate, "active_z", self.active_z)
            self.active_weight = getattr(delegate, "active_weight", self.active_weight)
            if hasattr(delegate, "active_measurement_table"):
                self.active_measurement_table = delegate.active_measurement_table
            self.se_result = getattr(delegate, "se_result", None)
            return result
        return self._run_electric_lifecycle(
            mode=mode,
            threshold=threshold,
            remove_bad_data=remove_bad_data,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            skip_bad_data=skip_bad_data,
            verbose=verbose,
            final_diagnostics=final_diagnostics,
            observability=observability,
            array_only_estimate_result=array_only,
            keep_array_only_runtime=False,
        )

    def estimate_with_bad_data_removal(
        self,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: bool = False,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        if self.fluid_estimators:
            threshold_value = self.params.bad_threshold if threshold is None else float(threshold)
            return self._estimate_multi_energy_with_bad_data_removal(
                threshold=threshold_value,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
            )
        delegate = self._delegate()
        if delegate is not None:
            previous_measurements = delegate.measurements
            res_del, rem_del = delegate.estimate_with_bad_data_removal(
                threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
            )
            if delegate.measurements is not previous_measurements:
                self._adopt_delegate(delegate, "ac" if isinstance(delegate, ACStateEstimator) else "dc")
                self.meas_ppc = delegate.meas_ppc
            self.active_measurements = getattr(delegate, "active_measurements", self.active_measurements)
            self.active_z = getattr(delegate, "active_z", self.active_z)
            self.active_weight = getattr(delegate, "active_weight", self.active_weight)
            if hasattr(delegate, "active_measurement_table"):
                self.active_measurement_table = delegate.active_measurement_table
            self.removed_bad_data = list(rem_del) if rem_del is not None else []
            self.estimate_result = res_del
            self.converged = bool(getattr(res_del, "converged", False))
            self.iterations = int(getattr(res_del, "iterations", 0))
            self.observability_result = getattr(res_del, "observability", getattr(delegate, "observability_result", None))
            del_bd_cache = getattr(delegate, "_last_bad_data_cache", None)
            self._last_bad_data_cache = del_bd_cache
            if (
                isinstance(del_bd_cache, tuple)
                and len(del_bd_cache) >= 4
                and del_bd_cache[0] == obj_id_key(res_del)
            ):
                self.bad_items = list(del_bd_cache[2] or ())
                self.normalized_residual = (
                    np.asarray(del_bd_cache[3], dtype=np.float64)
                    if del_bd_cache[3] is not None
                    else np.asarray(getattr(delegate, "normalized_residual", ()), dtype=np.float64)
                )
            else:
                self.bad_items = list(getattr(delegate, "bad_items", ()) or ())
                self.normalized_residual = np.asarray(getattr(delegate, "normalized_residual", ()), dtype=np.float64)
            return res_del, rem_del
        prev_acc = self._bdr_iter_accum
        prev_mem = self._bdr_bucket_scale_memory
        prev_upd = self._bdr_update_scale_memory
        self._restore_reference_inputs()
        saved_obs_bdr = self.observability_result
        # 交直流耦合零注入 BDR 粗筛期无直测换流器临时 Tikhonov 零锚（一次性 O(n_conv) 绑定活动计划缓存，
        # 复用 AC/DC 子块零重建开销，finally 原子还原全部活动属性与 observability_result，零外部污染）：
        _bdr_reg_snap = None
        _bdr_conv_reg_orig_base = int(len(self.active_measurements))
        _bdr_conv_reg_count = 0
        _n_dcac_bdr = len(getattr(self, "dcac_converters", ()))
        _orig_act_meas = self.active_measurements
        _orig_act_tbl = getattr(_orig_act_meas, "table", None)
        if (
            _n_dcac_bdr > 0
            and _orig_act_tbl is not None
            and int(_orig_act_tbl.idx.size) == _bdr_conv_reg_orig_base
            and _bdr_conv_reg_orig_base > 0
        ):
            _dt_b0 = np.asarray(_orig_act_tbl.device_type_code, dtype=np.int16)
            _mt_b0 = np.asarray(_orig_act_tbl.meas_type_code, dtype=np.int16)
            _dp_b0 = np.asarray(_orig_act_tbl.device_pos, dtype=np.int64)
            _has_conv_pq = (_dt_b0 == int(DEVICE_TYPE_DCACConverter)) & np.isin(
                _mt_b0, (MEAS_TYPE_P_DC, MEAS_TYPE_P_AC, MEAS_TYPE_Q_AC)
            )
            _meas_conv_pos = set(int(p) for p in _dp_b0[_has_conv_pq].tolist() if int(p) >= 0)
            _unmeas_convs = [p for p in range(_n_dcac_bdr) if p not in _meas_conv_pos]
            if _unmeas_convs:
                _reg_w = min(0.01, max(1.0e-4, float(self.pseudo_measurement_weight_pq)))
                _bdr_conv_reg_count = 3 * len(_unmeas_convs)
                _next_reg_idx = max(int(np.max(_orig_act_tbl.idx)) + 1, int(self._next_measurement_idx()))
                _reg_dp = np.repeat(np.asarray(_unmeas_convs, dtype=np.int64), 3)
                _reg_dt = np.full(_bdr_conv_reg_count, DEVICE_TYPE_DCACConverter, dtype=np.int16)
                _reg_mt = np.tile(
                    np.asarray([MEAS_TYPE_P_DC, MEAS_TYPE_P_AC, MEAS_TYPE_Q_AC], dtype=np.int16),
                    len(_unmeas_convs),
                )
                _reg_tail = MeasurementTable(
                    idx=np.arange(_next_reg_idx, _next_reg_idx + _bdr_conv_reg_count, dtype=np.int64),
                    name=np.asarray([], dtype=object),
                    device_type=np.asarray([], dtype=object),
                    device_name=np.asarray([], dtype=object),
                    meas_type=np.asarray([], dtype=object),
                    weight=np.full(_bdr_conv_reg_count, _reg_w, dtype=np.float64),
                    valid=np.ones(_bdr_conv_reg_count, dtype=bool),
                    value=np.zeros(_bdr_conv_reg_count, dtype=np.float64),
                    device_type_code=_reg_dt,
                    angle_mask=np.zeros(_bdr_conv_reg_count, dtype=bool),
                    status_code=np.full(_bdr_conv_reg_count, MEAS_STATUS_PSEUDO, dtype=np.int16),
                    device_name_id=np.full(_bdr_conv_reg_count, -1, dtype=np.int64),
                    meas_type_code=_reg_mt,
                    device_pos=_reg_dp,
                )
                _bdr_reg_snap = (
                    self.active_measurements,
                    getattr(self, "active_measurement_table", None),
                    self.hybrid_meas_rows,
                    self.hybrid_meas,
                    self._active_ac_delegated_row_mask,
                    self._active_dc_delegated_row_mask,
                    self._active_measurement_blocks,
                    self._active_hybrid_measurement_plan,
                    self.active_z,
                    self.active_weight,
                    self.active_uniform_weight,
                    self.active_weights_are_uniform,
                    self._active_normal_pattern,
                    self._jacobian_builder,
                    self._sub_jacobian_stamp_cache,
                )
                _ext_tbl = concat_measurement_tables(_orig_act_tbl, _reg_tail)
                _ext_meas = TableBackedMeasurementList(
                    _ext_tbl,
                    normalized=getattr(_orig_act_meas, "normalized", False),
                )
                _tail_rows = np.arange(
                    _bdr_conv_reg_orig_base,
                    _bdr_conv_reg_orig_base + _bdr_conv_reg_count,
                    dtype=np.int32,
                )
                _ext_hyb_rows = (
                    np.concatenate([self.hybrid_meas_rows, _tail_rows]).astype(np.int32, copy=False)
                    if self.hybrid_meas_rows.size
                    else _tail_rows
                )
                _orig_hyb_tbl = getattr(self.hybrid_meas, "table", None)
                if _orig_hyb_tbl is not None and int(_orig_hyb_tbl.idx.size) == len(self.hybrid_meas):
                    _ext_hyb_tbl = concat_measurement_tables(_orig_hyb_tbl, _reg_tail)
                elif len(self.hybrid_meas) > 0:
                    _ext_hyb_tbl = concat_measurement_tables(
                        measurement_table_from_measurements(self.hybrid_meas),
                        _reg_tail,
                    )
                else:
                    _ext_hyb_tbl = _reg_tail
                _ext_hyb_meas = TableBackedMeasurementList(
                    _ext_hyb_tbl,
                    normalized=getattr(_orig_act_meas, "normalized", False),
                )
                self.active_measurements = _ext_meas
                self.active_measurement_table = _ext_tbl
                self.hybrid_meas_rows = _ext_hyb_rows
                self.hybrid_meas = _ext_hyb_meas
                _n_ext = _bdr_conv_reg_orig_base + _bdr_conv_reg_count
                _ac_dm = np.zeros(_n_ext, dtype=bool)
                _dc_dm = np.zeros(_n_ext, dtype=bool)
                if self._active_ac_hybrid_rows.size:
                    _ac_dm[self._active_ac_hybrid_rows] = True
                if self._active_dc_hybrid_rows.size:
                    _dc_dm[self._active_dc_hybrid_rows] = True
                self._active_ac_delegated_row_mask = _ac_dm
                self._active_dc_delegated_row_mask = _dc_dm
                self._active_measurement_blocks = {
                    "ac": _bdr_reg_snap[6]["ac"],
                    "dc": _bdr_reg_snap[6]["dc"],
                    "hybrid": self._MeasurementSideBlock(_ext_hyb_rows, _ext_hyb_meas),
                }
                self._active_hybrid_measurement_plan = self._build_hybrid_measurement_plan(
                    self._active_measurement_blocks["hybrid"],
                    side_blocks=self._active_measurement_blocks,
                )
                self.active_z = np.asarray(_ext_tbl.value, dtype=np.float64)
                self.active_weight = np.asarray(_ext_tbl.weight, dtype=np.float64)
                self.active_uniform_weight = self._uniform_weight(self.active_weight)
                self.active_weights_are_uniform = self.active_uniform_weight is not None
                self._active_normal_pattern = None
                self._jacobian_builder = SparseJacobianBuilder((_n_ext, self.n_state))
                self._jacobian_builder._assume_fixed_pattern = True
                self._sub_jacobian_stamp_cache = {}
        acc = [0, 0]
        self._bdr_iter_accum = acc
        self._bdr_bucket_scale_memory = new_bdr_scale_memory()
        # 尊重调用方/默认策略（仅收敛轮才写 scale_memory，严禁硬编码 True 导致未收敛轮畸变残差污染记忆）
        self._bdr_update_scale_memory = bool(prev_upd)
        try:
            res_h, rem_h = self._estimate_hybrid_with_bad_data_removal_impl(
                threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
                _conv_reg_orig_base=_bdr_conv_reg_orig_base,
                _conv_reg_count=_bdr_conv_reg_count,
            )
            if res_h is not None:
                res_h.total_iterations = max(int(res_h.iterations), int(acc[0]))
                res_h.bdr_rounds = max(1, int(acc[1]))
        finally:
            self._bdr_iter_accum = prev_acc
            self._bdr_bucket_scale_memory = prev_mem
            self._bdr_update_scale_memory = prev_upd
            if _bdr_reg_snap is not None:
                (
                    self.active_measurements,
                    self.active_measurement_table,
                    self.hybrid_meas_rows,
                    self.hybrid_meas,
                    self._active_ac_delegated_row_mask,
                    self._active_dc_delegated_row_mask,
                    self._active_measurement_blocks,
                    self._active_hybrid_measurement_plan,
                    self.active_z,
                    self.active_weight,
                    self.active_uniform_weight,
                    self.active_weights_are_uniform,
                    self._active_normal_pattern,
                    self._jacobian_builder,
                    self._sub_jacobian_stamp_cache,
                ) = _bdr_reg_snap
                # 清理扩充行数关联的观测矩阵、下三角装配计划与 AAT 运行时缓存，避免退出 BDR 后维度错位
                self._observability_matrix_cache = None
                self._active_lower_normal_plan = None
                self._last_estimate_aat_runtime = None
                self._last_estimate_cholmod_factor = None
                self._last_estimate_linear_factor = None
                self._last_factor_snapshot = None
            if saved_obs_bdr is not None:
                self.observability_result = saved_obs_bdr
        return self._refit_after_reference_removal(res_h, rem_h, verbose), rem_h

    def _estimate_hybrid_with_bad_data_removal_impl(
        self,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: bool = False,
        *,
        _conv_reg_orig_base: Optional[int] = None,
        _conv_reg_count: int = 0,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        base_threshold = float(self.params.bad_threshold if threshold is None else threshold)
        base_measurements = self.active_measurements
        base_table = getattr(base_measurements, "table", None)
        n_conv_reg = int(_conv_reg_count)
        n_orig_base = int(len(base_measurements) - n_conv_reg) if _conv_reg_orig_base is None else int(_conv_reg_orig_base)
        base_weights = (
            np.asarray(base_table.weight, dtype=np.float64)
            if base_table is not None and int(base_table.idx.size) == len(base_measurements)
            else self._measurement_vectors(base_measurements)[1]
        )
        base_is_pseudo = (
            self._bad_data_protected_mask(base_table, is_multi_energy=False)
            if base_table is not None and int(base_table.idx.size) == len(base_measurements)
            else np.zeros(base_weights.size, dtype=bool)
        )
        if n_conv_reg > 0 and base_is_pseudo.size >= n_orig_base + n_conv_reg:
            base_is_pseudo[n_orig_base:] = True
        orig_base_is_pseudo = base_is_pseudo.copy()
        n_base = int(base_weights.size)
        n_real_meas = (
            int(np.count_nonzero((~base_is_pseudo) & (base_weights > 0.0)))
            if base_is_pseudo is not None
            else int(np.count_nonzero(base_weights > 0.0))
        )
        threshold, _ = compute_adaptive_bad_threshold(
            base_threshold,
            n_real_meas if n_real_meas > 0 else n_base,
        )
        base_hyb_groups = build_electric_measurement_group_ids(
            base_table,
            VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
            min_rows=1,
        )
        base_hyb_device_ids = build_measurement_device_ids(base_table)
        cur_row_thr: Optional[np.ndarray] = None
        cur_row_thr_key: Optional[Tuple[int, int, float, int]] = None
        cur_row_thr_epoch: int = 0
        demoted_pseudo_rows_h: Set[int] = set()
        self._last_unmasked_pseudo_rows = set()

        def _extract_hyb_factor(res_obj: Optional[EstimateResult]):
            return extract_electric_bdr_factor(self, res_obj, key_by_H=True)

        def _current_fast_row_thr(res_obj: EstimateResult, w_cur: np.ndarray, act_cur: np.ndarray) -> Optional[np.ndarray]:
            nonlocal cur_row_thr, cur_row_thr_key
            if res_obj.residual is not None and res_obj.residual.size:
                _r_abs_sum_h = float(np.sum(np.abs(res_obj.residual)))
                res_hash = int(_r_abs_sum_h * 1e6) if np.isfinite(_r_abs_sum_h) else 0
            else:
                res_hash = 0
            thr_key = (obj_id_key(res_obj), int(np.count_nonzero(act_cur)), float(np.sum(w_cur)), (cur_row_thr_epoch << 20) ^ (res_hash & 0xFFFFF))
            if cur_row_thr is not None and cur_row_thr_key == thr_key:
                return cur_row_thr
            z_tbl_v = (
                masked_values
                if (masked_values is not None and int(masked_values.size) == n_base)
                else (
                    np.asarray(base_table.value, dtype=np.float64)
                    if (base_table is not None and int(base_table.value.size) == n_base)
                    else None
                )
            )
            r_thr, fast_norm, fast_lev, fast_crit, z_vals_fast, z_est_thr_fast = (
                compute_electric_fast_row_thresholds(
                    res_obj,
                    w_cur,
                    act_cur,
                    n_base=n_base,
                    base_threshold=base_threshold,
                    base_is_pseudo=base_is_pseudo,
                    group_ids=base_hyb_groups,
                    z_values=z_tbl_v,
                    bucket_scale_memory=self._bdr_bucket_scale_memory,
                )
            )
            if r_thr is None:
                cur_row_thr = None
                cur_row_thr_key = thr_key
                return None
            r_thr = self._apply_cross_channel_envelopes(
                r_thr,
                float(threshold),
                base_table,
                group_ids=base_hyb_groups,
                is_multi_energy_result=False,
                H=res_obj.H,
                state_x=res_obj.x,
                residual=res_obj.residual,
                normalized=fast_norm,
                weights=w_cur,
                z_values=z_vals_fast,
                z_est=z_est_thr_fast,
                leverage=fast_lev,
                protected_mask=base_is_pseudo,
                critical_mask=fast_crit,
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
        _h_total_ratio = getattr(self.params, "max_remove_ratio", None)
        _h_round_ratio = getattr(self.params, "max_remove_per_round_ratio", None)
        max_remove, max_remove_per_round = resolve_bad_data_limits(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=_h_total_ratio,
            per_round_ratio=_h_round_ratio,
        )
        ext_max_remove, ext_max_per_round = resolve_adaptive_bad_data_caps(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=_h_total_ratio,
            per_round_ratio=_h_round_ratio,
        )
        burst_max_remove, burst_max_per_round = resolve_severe_bad_data_burst_caps(
            _meas_cap_base,
            max_remove=_raw_max_remove,
            max_remove_per_round=_raw_max_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=_h_total_ratio,
            per_round_ratio=_h_round_ratio,
        )
        ext_norm_floor = max(6.0, 2.0 * float(threshold))
        effective_base_weights = base_weights.copy()
        active_mask = np.ones(n_base, dtype=bool)
        masked_weights = base_weights.copy()
        masked_values: Optional[np.ndarray] = None
        weight_boosted = False
        removed: List[BadDataItem] = []
        protected_keys: set = set()
        fast_final_verify = bool(self._bad_data_fast_final_verify)
        x0 = self.initial_state()
        if (not self.flat_start) and n_base > 0:
            v_cols_hyb0 = np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.intp)
            raw_th_hyb0 = np.asarray(getattr(self, "ac_theta_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
            a_cols_hyb0 = raw_th_hyb0[raw_th_hyb0 >= 0].astype(np.intp, copy=False) if raw_th_hyb0.size else np.empty(0, dtype=np.intp)
            chk_hyb_warm = False
            if v_cols_hyb0.size:
                vp_h0 = x0[v_cols_hyb0]
                if float(vp_h0.min()) < 0.88 or float(vp_h0.max()) > 1.12:
                    chk_hyb_warm = True
            if (not chk_hyb_warm) and a_cols_hyb0.size:
                if float(np.max(np.abs(x0[a_cols_hyb0]))) > 0.20:
                    chk_hyb_warm = True
            if chk_hyb_warm:
                x_flat_hyb0 = self.initial_state(flat=True)
                real_hyb_m = (
                    (~base_is_pseudo) & (base_weights > 0.0)
                    if base_is_pseudo is not None
                    else (base_weights > 0.0) & (base_weights < 1.0e8)
                )
                if np.any(real_hyb_m):
                    z_hyb0 = (
                        np.asarray(base_table.value, dtype=np.float64)
                        if base_table is not None
                        else np.asarray([float(m.value) for m in base_measurements], dtype=np.float64)
                    )
                    ze_hw = np.empty(n_base, dtype=np.float64)
                    ze_hf = np.empty(n_base, dtype=np.float64)
                    rw_h0 = np.empty(n_base, dtype=np.float64)
                    rf_h0 = np.empty(n_base, dtype=np.float64)
                    self.evaluate(x0, base_measurements, out=ze_hw)
                    self._measurement_residual(z_hyb0, ze_hw, base_measurements, out=rw_h0)
                    self.evaluate(x_flat_hyb0, base_measurements, out=ze_hf)
                    self._measurement_residual(z_hyb0, ze_hf, base_measurements, out=rf_h0)
                    if np.all(np.isfinite(rf_h0[real_hyb_m])):
                        wh_rm = np.sqrt(base_weights[real_hyb_m])
                        wr_hw = wh_rm * np.abs(rw_h0[real_hyb_m])
                        wr_hf = wh_rm * np.abs(rf_h0[real_hyb_m])
                        med_hw = float(np.median(wr_hw))
                        med_hf = float(np.median(wr_hf))
                        q75_hw = float(np.percentile(wr_hw, 75))
                        q75_hf = float(np.percentile(wr_hf, 75))
                        if (
                            not np.all(np.isfinite(rw_h0[real_hyb_m]))
                            or (med_hw > 1.35 * max(med_hf, 1.0) and med_hw > 3.0)
                            or (q75_hw > 1.6 * max(q75_hf, 1.5) and q75_hw > 6.0)
                        ):
                            x0 = x_flat_hyb0
        if (
            self.observability_result is not None
            and int(getattr(self.observability_result, "measurement_count", -1)) == n_base
        ):
            initial_obs = self.observability_result
        elif (
            n_conv_reg > 0
            and self.observability_result is not None
            and bool(getattr(self.observability_result, "observable", False))
            and int(getattr(self.observability_result, "measurement_count", -1)) == n_orig_base
        ):
            initial_obs = ObservabilityResult(
                observable=True,
                rank=int(self.n_state),
                state_count=int(self.n_state),
                measurement_count=int(n_base),
                deficiency=0,
                singular_values=np.array([], dtype=np.float64),
                weak_states=[],
            )
        else:
            initial_obs = None
        init_profile = SEScaleProfile.for_problem(self.n_state, n_base, multi_solve=(max_remove > 0))
        coarse_thr = float(threshold) if (init_profile.bdr_coarse_screen_enabled and max_remove > 0) else None
        init_aat_solver = (
            CholmodAAtNormalEquationSolver(
                assume_fixed_pattern=True,
                ordering_method="auto",
                multi_solve=True,
                two_level_factorization=True,
            )
            if (
                init_profile.use_aat_normal_solver
                and is_aat_normal_solver_available()
                and max_remove > 0
            )
            else None
        )
        init_hyb_iter_cap = (
            init_profile.resolve_iter_cap(init_profile.bdr_init_iter_cap, int(self.max_iter))
            if max_remove > 0
            else None
        )
        result = self.estimate(
            measurements=base_measurements,
            x0=(None if self.flat_start else x0),
            verbose=verbose,
            observability=initial_obs,
            _shared_aat_solver=init_aat_solver,
            _coarse_bad_data_threshold=coarse_thr,
            _skip_terminal_alm=(max_remove > 0),
            _max_iter_cap=init_hyb_iter_cap,
        )
        # 严重污染热启动（flat_start=False）首轮未收敛时，立即在原始全量测集上试探 1 次平启动，
        # 避免陷入错误局部盆地后在 BDR 中耗尽配额误删健康量测
        if (
            (not self.flat_start)
            and (not result.converged)
            and (not bool(getattr(result, "_coarse_stopped", False)))
        ):
            _snap_fi_hyb = snapshot_electric_bdr_runtime(self)
            x_flat_init = self.initial_state(flat=True)
            try:
                flat_init_res = self.estimate(
                    measurements=base_measurements,
                    x0=x_flat_init,
                    verbose=verbose,
                    observability=initial_obs,
                    _shared_aat_solver=None,
                    _coarse_bad_data_threshold=coarse_thr,
                    _skip_terminal_alm=(max_remove > 0),
                    _max_iter_cap=init_hyb_iter_cap,
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _snap_fi_hyb, invalidate_factors=True)
                raise
            prev_obj_i = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj_i = float(flat_init_res.objective) if np.isfinite(flat_init_res.objective) else float("inf")
            if flat_init_res.converged or (np.isfinite(flat_obj_i) and flat_obj_i < 0.5 * prev_obj_i):
                result = flat_init_res
                x0 = x_flat_init.copy()
            else:
                restore_electric_bdr_runtime(self, _snap_fi_hyb)
        huber_warmup_items: Optional[List[BadDataItem]] = None
        hyb_severe_init_state = False
        if (not result.converged) and result.x is not None and result.x.size == x0.size:
            hyb_x0_already_flat = bool(self.flat_start) or np.allclose(
                x0, self.initial_state(flat=True), atol=1e-12, rtol=0.0
            )
            v_chk_h = np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.intp)
            raw_th_h = np.asarray(getattr(self, "ac_theta_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
            a_chk_h = raw_th_h[raw_th_h >= 0].astype(np.intp, copy=False) if raw_th_h.size else np.empty(0, dtype=np.intp)
            if not np.all(np.isfinite(result.x)):
                hyb_severe_init_state = True
            elif not hyb_x0_already_flat:
                if v_chk_h.size and (
                    float(result.x[v_chk_h].min()) <= float(self._effective_voltage_min()) + 0.08
                    or float(result.x[v_chk_h].max()) >= float(self.voltage_max) - 0.08
                ):
                    hyb_severe_init_state = True
                if (not hyb_severe_init_state) and a_chk_h.size and float(np.max(np.abs(result.x[a_chk_h]))) >= 0.45:
                    hyb_severe_init_state = True
            elif a_chk_h.size:
                # 消除对绝对参考相角的硬阈值 1.20 rad 误判：仅在逼近相角物理限幅或支路两端相角差超 pi/2 时判为严重畸变
                ap_h_vals = result.x[a_chk_h]
                if (
                    float(ap_h_vals.min()) <= float(self.angle_min_rad) + 0.10
                    or float(ap_h_vals.max()) >= float(self.angle_max_rad) - 0.10
                ):
                    hyb_severe_init_state = True
                elif raw_th_h.size > 0:
                    _ac_sub_chk = self._ac_sub_estimator
                    for _src_obj, _bi_attr, _bj_attr in (
                        (_ac_sub_chk, "_ac_branch_plan_i", "_ac_branch_plan_j"),
                        (_ac_sub_chk, "_ac_transformer_plan_i", "_ac_transformer_plan_j"),
                        (self, "_ac_branch_plan_i", "_ac_branch_plan_j"),
                    ):
                        if _src_obj is None:
                            continue
                        _bi_raw = getattr(_src_obj, _bi_attr, None)
                        _bj_raw = getattr(_src_obj, _bj_attr, None)
                        if _bi_raw is None or _bj_raw is None:
                            continue
                        _bi_h = np.asarray(_bi_raw, dtype=np.int64)
                        _bj_h = np.asarray(_bj_raw, dtype=np.int64)
                        if _bi_h.size > 0 and _bi_h.size == _bj_h.size:
                            _valid_eh = (_bi_h >= 0) & (_bi_h < raw_th_h.size) & (_bj_h >= 0) & (_bj_h < raw_th_h.size)
                            if np.any(_valid_eh):
                                _ci_h = raw_th_h[_bi_h[_valid_eh]]
                                _cj_h = raw_th_h[_bj_h[_valid_eh]]
                                _ti_h = np.where((_ci_h >= 0) & (_ci_h < result.x.size), result.x[np.clip(_ci_h, 0, result.x.size - 1)], 0.0)
                                _tj_h = np.where((_cj_h >= 0) & (_cj_h < result.x.size), result.x[np.clip(_cj_h, 0, result.x.size - 1)], 0.0)
                                _dth_s1_h = np.abs(np.remainder((_ti_h - _tj_h) + np.pi, 2.0 * np.pi) - np.pi)
                                if float(np.max(_dth_s1_h)) > (0.5 * np.pi):
                                    hyb_severe_init_state = True
                                    break
        base_z_hyb_w = (
            np.asarray(base_table.value, dtype=np.float64)
            if base_table is not None
            else np.asarray([float(m.value) for m in base_measurements], dtype=np.float64)
        )
        v_cols_arr_h = np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.intp)
        raw_ac_th_h = np.asarray(getattr(self, "ac_theta_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
        a_cols_arr_h = raw_ac_th_h[raw_ac_th_h >= 0].astype(np.intp, copy=False) if raw_ac_th_h.size else np.empty(0, dtype=np.intp)
        init_rt_h = self._last_estimate_aat_runtime
        hub_solver_h = (
            init_rt_h[0]
            if (isinstance(init_rt_h, tuple) and len(init_rt_h) == 2 and init_rt_h[0] is not None)
            else init_aat_solver
        )
        hub_plan_h = init_rt_h[1] if (isinstance(init_rt_h, tuple) and len(init_rt_h) == 2) else None
        def _make_hyb_warm_item(rp_i: int, rv: float, scv: float, zv: float) -> BadDataItem:
            meas = measurement_from_table_row(base_table, rp_i) if base_table is not None else base_measurements[rp_i]
            measured_val = float(base_table.value[rp_i]) if base_table is not None else float(meas.value)
            return BadDataItem(
                measurement=meas,
                residual=rv,
                normalized_residual=scv,
                estimated_value=zv,
                measured_value=measured_val,
                row_pos=rp_i,
            )
        # 偶对称高权电流幅值镜像伪根同伦逃逸：仅当存在高权 I 且多条 Q 大额反号时试算，严格全权重 obj < 0.5*obj0 方采纳
        result, x0, _hom_escaped_hyb = try_current_magnitude_homotopy_escape(
            result,
            x0,
            meas_type_codes=getattr(base_table, "meas_type_code", None) if base_table is not None else None,
            base_weights=effective_base_weights,
            base_z=base_z_hyb_w,
            threshold=threshold,
            estimate_with_weights_fn=lambda x_s, w_s, cap_s: self.estimate(
                measurements=base_measurements,
                x0=x_s,
                verbose=verbose,
                observability=initial_obs,
                _weight_override=w_s,
                _shared_aat_solver=None,
                _skip_terminal_alm=True,
                _max_iter_cap=(int(cap_s) if cap_s is not None else init_hyb_iter_cap),
            ),
            invalidate_factor_fn=self._invalidate_estimate_factor_caches,
        )
        result, x0, huber_warmup_items = run_initial_robust_warmup_stage(
            result,
            x0,
            evaluate_fn=lambda xv, out_z: self.evaluate(xv, base_measurements, out=out_z),
            residual_fn=lambda ze, out_r: self._measurement_residual(base_z_hyb_w, ze, base_measurements, out=out_r),
            jacobian_fn=lambda xv: self.jacobian_sparse(xv, base_measurements),
            estimate_warm_fn=lambda x_seed: self.estimate(
                measurements=base_measurements,
                x0=x_seed,
                verbose=verbose,
                observability=initial_obs,
                _shared_aat_solver=None,
                _coarse_bad_data_threshold=coarse_thr,
                _skip_terminal_alm=True,
                _max_iter_cap=init_hyb_iter_cap,
            ),
            make_bad_item_fn=_make_hyb_warm_item,
            base_weights=base_weights,
            base_is_pseudo=base_is_pseudo,
            base_z=base_z_hyb_w,
            group_ids=base_hyb_groups,
            v_cols=v_cols_arr_h,
            a_cols=a_cols_arr_h,
            v_min=float(self._effective_voltage_min()),
            v_max=float(self.voltage_max),
            a_min_rad=float(self.angle_min_rad),
            a_max_rad=float(self.angle_max_rad),
            threshold=float(threshold),
            base_threshold=float(base_threshold),
            max_iter=int(self.max_iter),
            n_state=int(self.n_state),
            max_remove=int(max_remove),
            severe_init_state=bool(hyb_severe_init_state),
            allow_coarse_skip=True,
            allow_partial_oob_usable=True,
            shared_aat_solver=hub_solver_h,
            shared_aat_plan=hub_plan_h,
            invalidate_factor_fn=self._invalidate_estimate_factor_caches,
            continue_healthy_fn=lambda x_cont: self.estimate(
                measurements=base_measurements,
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
                measurements=base_measurements,
                x0=x_seed,
                verbose=False,
                observability=initial_obs,
                _weight_override=w_ov,
                _shared_aat_solver=loc_aat,
                _skip_terminal_alm=True,
                _max_iter_cap=min(int(m_cap), int(self.max_iter)),
                _allow_bdr_coarse_stop=False,
            ),
            init_iter_cap=init_hyb_iter_cap,
            estimator=self,
        )
        if huber_warmup_items:
            result._coarse_stopped = False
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

        cur_factor = _extract_hyb_factor(result)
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
                estimate_input=base_measurements,
                use_keyword_measurements=True,
                verbose=verbose,
                need_slice_finalize=need_slice_finalize,
                masked_weights=masked_weights,
                masked_values=masked_values,
                shared_aat_solver=shared_aat_solver,
                shared_aat_plan=shared_aat_plan,
                extract_factor_fn=_extract_hyb_factor,
                key_by_H=True,
            )
            return ok_ref

        last_hyb_exact_checked_len = -1

        def _ensure_exact_result(
            iter_cap: Optional[int] = None,
            *,
            allow_handoff: bool = False,
            skip_alm: bool = False,
            allow_coarse_stop: Optional[bool] = False,
        ) -> bool:
            """若当前解来自前期粗收敛早停、步数截断或跳过终端 ALM 投影，则立即严格精算，确保终轮零精度损失。"""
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
            is_final_exact = (iter_cap is None) if allow_coarse_stop is None else (not bool(allow_coarse_stop))
            refined = self.estimate(
                measurements=base_measurements,
                x0=result.x,
                verbose=verbose,
                observability=(None if need_slice_finalize else initial_obs),
                _defer_observability=True,
                _weight_override=masked_weights if need_slice_finalize else None,
                _value_override=masked_values,
                _shared_aat_solver=shared_aat_solver,
                _shared_aat_plan=shared_aat_plan,
                _skip_terminal_alm=bool(skip_alm),
                _max_iter_cap=iter_cap,
                _allow_curvature_stall_handoff=allow_handoff,
                _allow_bdr_coarse_stop=(not is_final_exact),
            )
            if bool(result.converged) and not bool(refined.converged):
                return False
            result = refined
            cur_factor = _extract_hyb_factor(result)
            cur_leverage = None
            normalized = None
            full_normalized_valid = False
            _reset_anchor(result, cur_factor, None)
            return True

        need_slice_finalize = False
        init_hyb_scr = run_initial_electric_bad_data_screen(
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
            base_measurements=base_measurements,
            threshold=float(threshold),
            base_threshold=float(base_threshold),
            cur_row_thr=cur_row_thr,
            current_fast_row_thr_fn=_current_fast_row_thr,
            anchor=anchor_state,
            masked_weights=masked_weights,
            shared_aat_solver=shared_aat_solver,
            shared_aat_plan=shared_aat_plan,
            key_by_H=True,
            ensure_exact_on_coarse_empty_fn=lambda: (
                _ensure_exact_result(
                    iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter)),
                    allow_handoff=True,
                    skip_alm=True,
                    allow_coarse_stop=False,
                ),
                result,
                cur_factor,
            ),
        )
        result = init_hyb_scr["result"]
        cur_factor = init_hyb_scr["cur_factor"]
        cur_leverage = init_hyb_scr["cur_leverage"]
        bad_items = init_hyb_scr["bad_items"]
        normalized = init_hyb_scr["normalized"]
        full_normalized_valid = init_hyb_scr["full_normalized_valid"]
        cur_row_thr = init_hyb_scr["cur_row_thr"]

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

        def _run_hyb_terminal_alm(cur_res: EstimateResult, cur_fac):
            if (
                cur_res is not None
                and cur_res.x is not None
                and np.all(np.isfinite(cur_res.x))
                and (
                    cur_res.converged
                    or (np.isfinite(cur_res.objective) and float(cur_res.max_correction) <= 0.1)
                )
            ):
                eff_w_fin = masked_weights if need_slice_finalize else base_weights
                need_hyb_alm = bool(getattr(cur_res, "_alm_skipped", False))
                if (
                    not need_hyb_alm
                    and base_table is not None
                    and int(base_table.idx.size) == eff_w_fin.size
                    and cur_res.residual is not None
                    and cur_res.residual.size == eff_w_fin.size
                ):
                    dt_fin = np.asarray(base_table.device_type_code, dtype=np.int16)
                    mt_fin = np.asarray(base_table.meas_type_code, dtype=np.int16)
                    val_fin = np.asarray(base_table.valid, dtype=bool)
                    tight_fin_rows = np.flatnonzero(
                        (
                            np.isin(dt_fin, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                            | (
                                np.isin(dt_fin, (DEVICE_TYPE_DCACConverter, DEVICE_TYPE_DCDCConverter, DEVICE_TYPE_ACACConverter))
                                & (mt_fin == MEAS_TYPE_P_LOSS_BALANCE)
                            )
                        )
                        & val_fin
                        & (eff_w_fin > 1.0e4)
                    )
                    if tight_fin_rows.size > 0:
                        _r_fin_t = np.abs(cur_res.residual[tight_fin_rows])
                        if np.all(np.isfinite(_r_fin_t)) and float(np.max(_r_fin_t)) > 5.0e-5:
                            need_hyb_alm = True
                if need_hyb_alm:
                    cur_res = self._apply_hybrid_terminal_projection(
                        cur_res,
                        base_measurements,
                        eff_w_fin,
                        value_override=masked_values,
                    )
                    cur_fac = _extract_hyb_factor(cur_res)
            return cur_res, cur_fac

        conv_reg_unloaded = False

        def _unload_bdr_conv_reg(*, polish_exact: bool = False) -> None:
            """卸载 BDR 粗筛期临时换流器零锚并可选执行无偏精确收口，保证终解 100% 无偏且不泄漏尾行。"""
            nonlocal conv_reg_unloaded, need_slice_finalize, full_normalized_valid, cur_factor, cur_leverage, result, x0
            if n_conv_reg <= 0 or conv_reg_unloaded:
                return
            snap_ul = snapshot_electric_bdr_runtime(self)
            prev_act_tail = active_mask[n_orig_base:].copy()
            prev_w_tail = masked_weights[n_orig_base:].copy()
            prev_ew_tail = effective_base_weights[n_orig_base:].copy()
            prev_need_slice = need_slice_finalize
            prev_full_norm = full_normalized_valid
            prev_cur_fac = cur_factor
            prev_cur_lev = cur_leverage
            prev_anc_state = (
                anchor_state.factor,
                anchor_state.factor_version,
                anchor_state.H,
                anchor_state.weights.copy() if anchor_state.weights is not None else None,
                anchor_state.x.copy() if anchor_state.x is not None else None,
                anchor_state.leverage,
                list(anchor_state.removed_rows),
            )

            conv_reg_unloaded = True
            active_mask[n_orig_base:] = False
            masked_weights[n_orig_base:] = 0.0
            effective_base_weights[n_orig_base:] = 0.0
            need_slice_finalize = True
            full_normalized_valid = False
            cur_factor = None
            cur_leverage = None
            anchor_state.reset(result, None, None, weights_arr=masked_weights)
            self._invalidate_estimate_factor_caches()
            if polish_exact and result is not None and result.x is not None and np.all(np.isfinite(result.x)):
                try:
                    ul_res = self.estimate(
                        measurements=base_measurements,
                        x0=result.x.copy(),
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=masked_weights,
                        _value_override=masked_values,
                        _shared_aat_solver=None,
                        _shared_aat_plan=shared_aat_plan,
                        _skip_terminal_alm=True,
                        _max_iter_cap=min(int(self.max_iter), 40),
                        _allow_bdr_coarse_stop=False,
                    )
                except Exception:
                    ul_res = None
                if (
                    ul_res is not None
                    and ul_res.x is not None
                    and np.all(np.isfinite(ul_res.x))
                    and np.isfinite(ul_res.objective)
                    and (ul_res.converged or (not result.converged and ul_res.objective <= float(result.objective) * 1.05 + 1.0e-6))
                ):
                    result = ul_res
                    x0 = result.x.copy()
                    cur_factor = _extract_hyb_factor(result)
                else:
                    # 卸载后无法保持稳定收敛或目标改善：完整原子回滚尾行与状态，且因前置已销毁共享因子缓存，
                    # 严禁将已失效僵尸因子句柄重新赋回 cur_factor / anchor_state.factor
                    restore_electric_bdr_runtime(self, snap_ul, invalidate_factors=True)
                    active_mask[n_orig_base:] = prev_act_tail
                    masked_weights[n_orig_base:] = prev_w_tail
                    effective_base_weights[n_orig_base:] = prev_ew_tail
                    conv_reg_unloaded = False
                    need_slice_finalize = prev_need_slice or True
                    full_normalized_valid = prev_full_norm
                    cur_factor = None
                    cur_leverage = prev_cur_lev
                    anchor_state.reset(result, None, None, weights_arr=masked_weights)

        def _col_degrees_without_temp_conv_reg(H_mat_deg) -> Optional[np.ndarray]:
            """计算有效列度：BDR 粗筛期若挂载了临时换流器零锚尾行 (n_orig_base:)，对真实量测已覆盖的列
            严格排除临时零锚计数，杜绝借助临时零锚掩护偷删换流器临界量测并在终局卸载后暴露亏秩。"""
            if H_mat_deg is None:
                return None
            deg_all = compute_active_column_degrees(H_mat_deg, active_mask, masked_weights)
            if deg_all is None or n_conv_reg <= 0 or conv_reg_unloaded or n_orig_base <= 0:
                return deg_all
            act_no_reg = active_mask.copy()
            act_no_reg[n_orig_base:] = False
            deg_real = compute_active_column_degrees(H_mat_deg, act_no_reg, masked_weights)
            if deg_real is None or deg_real.shape != deg_all.shape:
                return deg_all
            return np.where(deg_real > 0, deg_real, deg_all)

        def _restore_removed_rows_for_unloaded_rank(cur_res_r: EstimateResult) -> Tuple[EstimateResult, bool]:
            """终局卸载临时换流器零锚后若真实量测出现结构/数值亏秩（如临界对或耦合临界组被联删），
            从 removed 中逆序精准回滚与亏秩状态列关联的最小已删量测集并重解，确保交付结果严格满秩。"""
            nonlocal need_slice_finalize, full_normalized_valid, cur_factor, cur_leverage, x0
            if cur_res_r is None or not removed:
                return cur_res_r, False
            act_real_chk = active_mask.copy()
            if n_conv_reg > 0:
                act_real_chk[n_orig_base:] = False
            keep_idx_chk = np.flatnonzero(act_real_chk)
            if keep_idx_chk.size < self.n_state:
                return cur_res_r, False
            try:
                obs_chk = self.observability_analysis(
                    cur_res_r.x if (cur_res_r.x is not None and np.all(np.isfinite(cur_res_r.x))) else None,
                    take_measurement_view(base_measurements, keep_idx_chk),
                )
            except Exception:
                return cur_res_r, False
            if obs_chk is None or bool(getattr(obs_chk, "observable", True)):
                return cur_res_r, False
            H_ref_r = cur_res_r.H if (cur_res_r.H is not None and is_sparse_matrix(cur_res_r.H)) else None
            if H_ref_r is None or int(H_ref_r.shape[0]) != n_base:
                try:
                    H_ref_r = self.jacobian_sparse(cur_res_r.x, base_measurements)
                except Exception:
                    H_ref_r = None
            if H_ref_r is None or not is_sparse_matrix(H_ref_r) or int(H_ref_r.shape[0]) != n_base:
                return cur_res_r, False
            H_ref_csr = H_ref_r if getattr(H_ref_r, "format", None) == "csr" else H_ref_r.tocsr()
            restored_any = False
            for _rb_pass in range(min(len(removed), 16)):
                weak_cols = {int(c) for c, _ in (getattr(obs_chk, "weak_states", None) or []) if 0 <= int(c) < self.n_state}
                # 定位所有在亏秩弱方向列（或其邻接 1 跳状态列）上有非零雅可比元的已删行，逆序优先恢复（越晚删越易是低残差临界行）
                picked_pos: Optional[int] = None
                if weak_cols:
                    for rem_i in range(len(removed) - 1, -1, -1):
                        rp_i = int(getattr(removed[rem_i], "row_pos", -1))
                        if not (0 <= rp_i < n_orig_base) or active_mask[rp_i]:
                            continue
                        row_cols = H_ref_csr.indices[H_ref_csr.indptr[rp_i] : H_ref_csr.indptr[rp_i + 1]]
                        if any(int(c) in weak_cols for c in row_cols.tolist()):
                            picked_pos = rem_i
                            break
                    if picked_pos is None:
                        # 换流器 Q_ac/P_ac/P_dc 通过交流母线功率平衡与周边支路/负荷耦合：向 1 跳邻接行扩展查找
                        H_ref_csc = H_ref_csr.tocsc()
                        adj_cols = set(weak_cols)
                        for wc in list(weak_cols):
                            c_rows = H_ref_csc.indices[H_ref_csc.indptr[wc] : H_ref_csc.indptr[wc + 1]]
                            for cr in c_rows.tolist():
                                if cr < n_orig_base:
                                    for c2 in H_ref_csr.indices[H_ref_csr.indptr[cr] : H_ref_csr.indptr[cr + 1]].tolist():
                                        adj_cols.add(int(c2))
                        for rem_i in range(len(removed) - 1, -1, -1):
                            rp_i = int(getattr(removed[rem_i], "row_pos", -1))
                            if not (0 <= rp_i < n_orig_base) or active_mask[rp_i]:
                                continue
                            row_cols = H_ref_csr.indices[H_ref_csr.indptr[rp_i] : H_ref_csr.indptr[rp_i + 1]]
                            if any(int(c) in adj_cols for c in row_cols.tolist()):
                                picked_pos = rem_i
                                break
                if picked_pos is None:
                    # 保底逆序恢复最近删除的原始行
                    for rem_i in range(len(removed) - 1, -1, -1):
                        rp_i = int(getattr(removed[rem_i], "row_pos", -1))
                        if 0 <= rp_i < n_orig_base and not active_mask[rp_i]:
                            picked_pos = rem_i
                            break
                if picked_pos is None:
                    break
                rp_restore = int(removed[picked_pos].row_pos)
                active_mask[rp_restore] = True
                masked_weights[rp_restore] = effective_base_weights[rp_restore]
                removed.pop(picked_pos)
                restored_any = True
                act_real_chk[rp_restore] = True
                keep_idx_chk = np.flatnonzero(act_real_chk)
                try:
                    obs_chk = self.observability_analysis(
                        cur_res_r.x if (cur_res_r.x is not None and np.all(np.isfinite(cur_res_r.x))) else None,
                        take_measurement_view(base_measurements, keep_idx_chk),
                    )
                except Exception:
                    break
                if obs_chk is not None and bool(getattr(obs_chk, "observable", False)):
                    break
            if not restored_any:
                return cur_res_r, False
            if n_conv_reg > 0:
                active_mask[n_orig_base:] = False
                masked_weights[n_orig_base:] = 0.0
                effective_base_weights[n_orig_base:] = 0.0
            need_slice_finalize = True
            full_normalized_valid = False
            cur_factor = None
            cur_leverage = None
            self._invalidate_estimate_factor_caches()
            try:
                rb_res = self.estimate(
                    measurements=base_measurements,
                    x0=cur_res_r.x.copy() if (cur_res_r.x is not None and np.all(np.isfinite(cur_res_r.x))) else x0,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=masked_weights,
                    _value_override=masked_values,
                    _shared_aat_solver=None,
                    _shared_aat_plan=shared_aat_plan,
                    _skip_terminal_alm=True,
                    _max_iter_cap=min(int(self.max_iter), 60),
                    _allow_bdr_coarse_stop=False,
                )
            except Exception:
                rb_res = None
            if rb_res is not None and rb_res.x is not None and np.all(np.isfinite(rb_res.x)) and np.isfinite(rb_res.objective):
                x0 = rb_res.x.copy()
                cur_factor = _extract_hyb_factor(rb_res)
                return rb_res, True
            return cur_res_r, True

        def _finalize_masked_result(
            cur_res: EstimateResult,
            cur_fac,
            norm_arr,
            *,
            run_terminal_alm: bool = True,
            rebind_estimator_caches: bool = True,
        ):
            nonlocal result, cur_factor, conv_reg_unloaded
            orig_is_main = cur_res is result
            if rebind_estimator_caches and n_conv_reg > 0 and not conv_reg_unloaded:
                _unload_bdr_conv_reg(polish_exact=bool(orig_is_main and cur_res is not None and cur_res.converged))
                if orig_is_main and cur_res is not result and result is not None:
                    cur_res = result
                    cur_fac = cur_factor
                    norm_arr = None
                else:
                    # _unload_bdr_conv_reg 已失效共享因子缓存，即便未替换 result 也严禁将僵尸句柄 cur_fac 重新写回缓存
                    cur_fac = None
            if rebind_estimator_caches and n_conv_reg > 0 and cur_res is not None and removed:
                # 终局切片剥离临时换流器零锚尾行前，若卸载失败（conv_reg_unloaded=False）、无阻尼 SPD 失败，
                # 或卸载后仅靠 LM 阻尼/驻点收敛（可能掩盖被联删的组合临界组亏秩），必须核验真实满秩并
                # 逆序回滚最小关联已删测点保满秩，严禁直接硬砍尾行对外交付 def > 0 的残缺解。
                _need_unload_rank_chk = bool(
                    (not conv_reg_unloaded)
                    or bool(getattr(cur_res, "_undamped_spd_failed", False))
                    or str(getattr(cur_res, "convergence_mode", "") or "") != "strict"
                )
                if _need_unload_rank_chk:
                    rb_cur, did_rb = _restore_removed_rows_for_unloaded_rank(cur_res)
                    if did_rb:
                        cur_res = rb_cur
                        cur_fac = _extract_hyb_factor(cur_res)
                        norm_arr = None
                        if orig_is_main:
                            result = cur_res
                            cur_factor = cur_fac
                        conv_reg_unloaded = True
            if (
                rebind_estimator_caches
                and cur_res is not None
                and bool(cur_res.converged)
                and not bool(self._in_hyb_ghost_escape)
            ):
                _gh_hyb_res = self._try_hybrid_ac_ghost_branch_escape(
                    cur_res,
                    measurements=base_measurements,
                    verbose=verbose,
                    final_diagnostics=True,
                    weight_override=masked_weights,
                    value_override=masked_values,
                )
                if _gh_hyb_res is not cur_res:
                    cur_res = _gh_hyb_res
                    cur_fac = _extract_hyb_factor(cur_res)
                    norm_arr = None
            # 最终对外切片强制过滤掉任何临时换流器正则尾行（若回退保留尾行权重，则同步清 cur_fac/norm_arr 防杠杆错配）
            eff_active_fin = active_mask
            eff_need_slice = need_slice_finalize
            if rebind_estimator_caches and n_conv_reg > 0:
                if not conv_reg_unloaded and bool(np.any(active_mask[n_orig_base:])):
                    cur_fac = None
                    norm_arr = None
                eff_active_fin = active_mask.copy()
                eff_active_fin[n_orig_base:] = False
                eff_need_slice = True
            array_only_result = bool(self._array_only_estimate_result)

            def _slice_hyb(keep_rows: np.ndarray):
                s_meas = take_measurement_view(base_measurements, keep_rows)
                tbl_s = getattr(s_meas, "table", None)
                if demoted_pseudo_rows_h and tbl_s is not None and hasattr(tbl_s, "status_code") and tbl_s.status_code is not None:
                    st_s = np.asarray(tbl_s.status_code, dtype=np.int16).copy()
                    for k_pos, orig_r in enumerate(keep_rows.tolist()):
                        if int(orig_r) in demoted_pseudo_rows_h:
                            st_s[k_pos] = MEAS_STATUS_PSEUDO
                    tbl_s.status_code = st_s
                return tbl_s, None, ([] if array_only_result else s_meas)

            return finalize_masked_electric_result(
                self,
                cur_res,
                cur_fac,
                norm_arr,
                need_slice_finalize=eff_need_slice,
                active_mask=eff_active_fin,
                n_base=n_base,
                masked_weights=masked_weights,
                masked_values=masked_values,
                weight_boosted=weight_boosted,
                slice_container_fn=_slice_hyb,
                run_terminal_alm=run_terminal_alm,
                terminal_alm_fn=_run_hyb_terminal_alm,
                sync_plan_tables_fn=None,
                cholmod_key_by_H=True,
                rebind_estimator_caches=rebind_estimator_caches,
            )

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
        rescue_rounds = 0
        min_unconv_obj_drop = max(4.0, 0.5 * float(threshold) * float(threshold))

        def _unconv_obj_improved(prev_v: float, cur_v: float) -> bool:
            return bool(
                np.isfinite(cur_v)
                and (cur_v < 0.995 * prev_v or (prev_v - cur_v) >= min_unconv_obj_drop)
            )

        def _removal_causes_singularity(trial_res: EstimateResult, prev_res: EstimateResult) -> bool:
            """判定交直流混合坏数据剔除试探是否导致原问题结构或数值奇异。"""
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
            if int(row_pos) in getattr(self, "_last_unmasked_pseudo_rows", ()):
                return False
            return is_critical_leverage_row(cur_leverage, masked_weights, row_pos)

        def _can_warm_start_from(res_obj: EstimateResult) -> bool:
            """仅当当前混合电网状态健康且无贴墙电压/相角节点（即使已收敛）时才允许原样延续温启动或刷新锚点 x0。"""
            if not np.isfinite(float(res_obj.objective)):
                return False
            is_coarse = bool(getattr(res_obj, "_coarse_stopped", False)) or bool(getattr(res_obj, "_iter_capped", False))
            if not res_obj.converged and not is_coarse and not (float(res_obj.max_correction) < 1e-2):
                return False
            xv = res_obj.x
            if xv is None or xv.size == 0 or not np.all(np.isfinite(xv)):
                return False
            v_cols = np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.int32)
            if v_cols.size:
                vp = xv[v_cols]
                if float(vp.min()) < float(self._effective_voltage_min()) + 0.03 or float(vp.max()) > float(self.voltage_max) - 0.03:
                    return False
            raw_ac_th = np.asarray(getattr(self, "ac_theta_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
            a_cols = raw_ac_th[raw_ac_th >= 0] if raw_ac_th.size else np.empty(0, dtype=np.int32)
            if a_cols.size:
                ap = xv[a_cols]
                if float(ap.min()) < float(self.angle_min_rad) + 0.1 or float(ap.max()) > float(self.angle_max_rad) - 0.1:
                    return False
            aux_mask_h = np.ones(int(xv.size), dtype=bool)
            if v_cols.size:
                aux_mask_h[v_cols] = False
            if a_cols.size:
                aux_mask_h[a_cols] = False
            if np.any(aux_mask_h):
                _hyb_aux_lim = 1.0e3 if res_obj.converged else 200.0
                if float(np.max(np.abs(xv[aux_mask_h]))) > _hyb_aux_lim:
                    return False
            return True

        def _warm_start_x0(
            res_obj: EstimateResult,
            fallback_x0: np.ndarray,
            *,
            removed_rows: Optional[Sequence[int]] = None,
            H_csr=None,
        ) -> Tuple[np.ndarray, bool]:
            """构造混合电网删坏后重算初值：未收敛时全量复位贴墙电压跳出低电压盆地；已收敛时仅局部复位与被删量测相邻的贴墙节点。"""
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
            raw_ac_th = np.asarray(getattr(self, "ac_theta_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
            a_cols = raw_ac_th[raw_ac_th >= 0] if raw_ac_th.size else np.empty(0, dtype=np.int32)
            if a_cols.size:
                ap = xv[a_cols]
                if float(ap.min()) < float(self.angle_min_rad) + 0.1 or float(ap.max()) > float(self.angle_max_rad) - 0.1:
                    return fallback_x0, True
            v_cols = np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.int32)
            clean_x_h: Optional[np.ndarray] = None
            has_retained_wall = False
            if v_cols.size:
                vp = xv[v_cols]
                pin_mask = (vp < float(self._effective_voltage_min()) + 0.03) | (vp > float(self.voltage_max) - 0.03)
                if np.any(pin_mask):
                    reset_mask = pin_mask
                    if res_obj.converged and removed_rows and H_csr is not None and is_sparse_matrix(H_csr):
                        touched_state = np.zeros(int(xv.size), dtype=bool)
                        n_h_rows = int(H_csr.shape[0])
                        indptr_h = H_csr.indptr
                        indices_h = H_csr.indices
                        for rp in removed_rows:
                            r_i = int(rp)
                            if 0 <= r_i < n_h_rows:
                                cols_r = indices_h[indptr_h[r_i] : indptr_h[r_i + 1]]
                                if cols_r.size > 0:
                                    touched_state[cols_r] = True
                        # 同步把被删行触及的交流相角列映射回同母线交流电压列，防止相角耦合行关联的贴墙母线漏复位
                        raw_ac_v_w = np.asarray(getattr(self, "ac_voltage_state_col", np.asarray([], dtype=np.int32)), dtype=np.int32)
                        if raw_ac_th.size > 0 and raw_ac_v_w.size == raw_ac_th.size:
                            _m_av_h = (raw_ac_th >= 0) & (raw_ac_th < touched_state.size) & (raw_ac_v_w >= 0) & (raw_ac_v_w < touched_state.size)
                            if np.any(_m_av_h):
                                _th_touched = touched_state[raw_ac_th[_m_av_h]]
                                if np.any(_th_touched):
                                    touched_state[raw_ac_v_w[_m_av_h][_th_touched]] = True
                        touched_v = touched_state[v_cols]
                        reset_mask = pin_mask & touched_v
                        has_retained_wall = bool(np.any(pin_mask & (~touched_v)))
                    if np.any(reset_mask):
                        clean_x_h = xv.copy()
                        v_nom = float(np.clip(1.0, float(self._effective_voltage_min()) + 0.05, float(self.voltage_max) - 0.05))
                        clean_x_h[v_cols[reset_mask]] = v_nom
            if xv.size == fallback_x0.size:
                aux_mask_w = np.ones(int(xv.size), dtype=bool)
                if v_cols.size:
                    aux_mask_w[v_cols] = False
                if a_cols.size:
                    aux_mask_w[a_cols] = False
                _hyb_aux_reset_lim = 1.0e3 if res_obj.converged else 200.0
                esc_h = aux_mask_w & (np.abs(xv - fallback_x0) > _hyb_aux_reset_lim)
                if np.any(esc_h):
                    if clean_x_h is None:
                        clean_x_h = xv.copy()
                    clean_x_h[esc_h] = fallback_x0[esc_h]
            if clean_x_h is not None:
                return clean_x_h, True
            if has_retained_wall or res_obj.converged or is_coarse:
                return xv, True
            return fallback_x0, True

        def _adopt_bdr_restart_result(new_res: EstimateResult, *, update_x0: bool = True) -> None:
            """统一采纳交直流 BDR 自救/续解/兜底结果并同步刷新因子、锚点与停滞计数。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal x0, unconverged_stall_rounds, unconverged_total_rounds
            nonlocal iter_capped_stall_rounds, consec_iter_capped_batch
            nonlocal unconv_exact_probe_used, unconv_exact_probe_failed
            result = new_res
            if update_x0 and _can_warm_start_from(result):
                x0 = result.x.copy()
            cur_factor = _extract_hyb_factor(result)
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
            if result.converged:
                unconverged_total_rounds = 0

        def _try_hybrid_boundary_node_rescue_once() -> bool:
            """当交直流混合常规坏数据剔除结束仍未收敛且存在贴边电压节点时，执行两级自救：
            1) 沿贴边节点 1 跳失衡交流功率平衡方程反查高杠杆真实坏数据并安全剔除；
            2) 若无高杠杆坏数据失衡，仅对贴边盲节点自身的电压伪量测局部抬升权重（×10，上限 10.0）重算。
            """
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal need_slice_finalize, weight_boosted, shared_aat_solver, masked_values
            nonlocal unconverged_stall_rounds, unconverged_total_rounds
            if (
                result.converged
                or int(self.max_iter) < 5
                or result.H is None
                or not is_sparse_matrix(result.H)
                or int(result.H.shape[0]) != n_base
                or base_table is None
            ):
                return False
            v_cols = np.asarray(getattr(self, "voltage_cols", np.asarray([], dtype=np.int32)), dtype=np.int32)
            if v_cols.size == 0:
                return False
            vx = result.x[v_cols]
            ext_cols = v_cols[
                (vx <= float(self._effective_voltage_min()) + 0.02) | (vx >= float(self.voltage_max) - 0.02)
            ].tolist()
            if not ext_cols:
                return False
            if (
                result.x is not None
                and result.x.size == x0.size
                and np.all(np.isfinite(result.x))
                and np.isfinite(float(result.objective))
            ):
                rescue_x0 = result.x.copy()
                rescue_x0[ext_cols] = 1.0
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
            if len(removed) < eff_rescue_cap and base_is_pseudo is not None:
                ac_gen_start = int(getattr(self._ac_sub_estimator, "base_gen_p", self.ac_n_state)) if self._ac_sub_estimator is not None else self.ac_n_state
                per_bus_top: Dict[int, Tuple[float, int, Measurement]] = {}
                all_cand_map: Dict[int, Tuple[float, int, Measurement]] = {}
                # KKT 边界物理可行性证书：利用贴墙节点定向外推梯度精准锁定把电压拉死在上下界上的源头坏数据（覆盖 AC+DC 全电压列）
                if result.residual is not None and v_cols.size > 0:
                    n_all_st = int(result.H.shape[1])
                    lo_cert_h = np.full(n_all_st, -np.inf, dtype=np.float64)
                    hi_cert_h = np.full(n_all_st, np.inf, dtype=np.float64)
                    lo_cert_h[v_cols] = float(self._effective_voltage_min())
                    hi_cert_h[v_cols] = float(self.voltage_max)
                    prot_cert_h = (
                        (~active_mask)
                        | base_is_pseudo
                        | np.isin(dt_arr, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                        | (mt_arr == MEAS_TYPE_P_LOSS_BALANCE)
                        | (masked_weights <= 1e-3)
                        | (masked_weights > 1.0e5)
                    )
                    for item_c in collect_kkt_boundary_certificate_candidates(
                        H_csc,
                        result.residual,
                        masked_weights,
                        result.x,
                        lo_cert_h,
                        hi_cert_h,
                        protected_mask=prot_cert_h,
                        mt_arr=mt_arr,
                        voltage_pseudo_codes=VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
                        base_table=base_table,
                        protected_keys=protected_keys,
                        score_floor=float(threshold),
                        col_offset=0,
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
                            and int(dt_arr[r_i]) in (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)
                            and abs(float(result.residual[r_i])) > 0.05
                        ):
                            local_bal.append(r_i)
                    if not local_bal:
                        continue
                    nb_cols = set()
                    for br in local_bal:
                        nb_cols.update(H_csr.indices[H_csr.indptr[br] : H_csr.indptr[br + 1]].tolist())
                    best_local: Optional[Tuple[float, int, Measurement]] = None
                    for c in nb_cols:
                        if not ((ac_gen_start <= c < self.ac_n_state) or (c >= self.ac_n_state)):
                            continue
                        for r in H_csc.indices[H_csc.indptr[c] : H_csc.indptr[c + 1]]:
                            r_i = int(r)
                            if (
                                active_mask[r_i]
                                and (not base_is_pseudo[r_i])
                                and int(dt_arr[r_i]) not in (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)
                                and int(mt_arr[r_i]) != MEAS_TYPE_P_LOSS_BALANCE
                                and masked_weights[r_i] > 1.0e-3
                                and masked_weights[r_i] <= 1.0e5
                                and not _is_critical_leverage_row(r_i)
                            ):
                                meas_cand = measurement_from_table_row(base_table, r_i)
                                if (int(meas_cand.idx), str(meas_cand.name)) not in protected_keys:
                                    res_abs_h = abs(float(result.residual[r_i])) if result.residual is not None else 0.0
                                    score = res_abs_h * float(np.sqrt(masked_weights[r_i]))
                                    z_abs_h = abs(float(val_arr[r_i])) if np.isfinite(val_arr[r_i]) else 0.0
                                    ze_abs_h = (
                                        abs(float(result.z_est[r_i]))
                                        if (result.z_est is not None and r_i < result.z_est.size and np.isfinite(result.z_est[r_i]))
                                        else 0.0
                                    )
                                    rel_h = res_abs_h / max(z_abs_h, ze_abs_h, 1.0)
                                    if score < float(threshold) or (rel_h < 0.02 and score < max(3.0 * float(threshold), 15.0)):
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
                    col_deg_rescue = _col_degrees_without_temp_conv_reg(H_csr)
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
                        _hb_snap = snapshot_electric_bdr_runtime(self)
                        for r_i in b_rows:
                            masked_weights[r_i] = 0.0
                            active_mask[r_i] = False
                        try:
                            trial_res = self.estimate(
                                measurements=base_measurements,
                                x0=rescue_x0,
                                verbose=verbose,
                                _defer_observability=True,
                                _weight_override=masked_weights,
                                _value_override=masked_values,
                                _shared_aat_solver=shared_aat_solver,
                                _shared_aat_plan=shared_aat_plan,
                                _skip_terminal_alm=True,
                                _max_iter_cap=min(int(self.max_iter), 22),
                            )
                        except BaseException:
                            for r_i in b_rows:
                                masked_weights[r_i] = effective_base_weights[r_i]
                                active_mask[r_i] = True
                            restore_electric_bdr_runtime(self, _hb_snap, invalidate_factors=True)
                            shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                            raise
                        trial_obj = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
                        if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                            _hb_arr = np.asarray(b_rows, dtype=np.intp)
                            _hb_contrib = 0.5 * float(np.dot(effective_base_weights[_hb_arr], np.asarray(result.residual[_hb_arr], dtype=np.float64) ** 2))
                            _prev_kept_hb = max(0.0, prev_obj - _hb_contrib) if np.isfinite(_hb_contrib) else prev_obj
                        else:
                            _prev_kept_hb = prev_obj
                        rejected = _removal_causes_singularity(trial_res, result) or (
                            (not trial_res.converged)
                            and (
                                (not _unconv_obj_improved(prev_obj, trial_obj))
                                or (np.isfinite(_prev_kept_hb) and trial_obj >= 0.90 * _prev_kept_hb)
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
                            _adopt_bdr_restart_result(trial_res, update_x0=False)
                            return True
                        batch_rescue_worsened = bool((not trial_res.converged) and np.isfinite(prev_obj) and trial_obj >= prev_obj)
                        for r_i in b_rows:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                        restore_electric_bdr_runtime(
                            self,
                            _hb_snap,
                            invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                        )
                        cur_factor = None
                        full_normalized_valid = False
                        _reset_anchor(result, None, None)
                        shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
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
                        _hs_snap = snapshot_electric_bdr_runtime(self)
                        masked_weights[r_i] = 0.0
                        active_mask[r_i] = False
                        try:
                            trial_res = self.estimate(
                                measurements=base_measurements,
                                x0=rescue_x0,
                                verbose=verbose,
                                _defer_observability=True,
                                _weight_override=masked_weights,
                                _value_override=masked_values,
                                _shared_aat_solver=shared_aat_solver,
                                _shared_aat_plan=shared_aat_plan,
                                _skip_terminal_alm=True,
                                _max_iter_cap=min(int(self.max_iter), 22),
                            )
                        except BaseException:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                            restore_electric_bdr_runtime(self, _hs_snap, invalidate_factors=True)
                            shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                            raise
                        trial_obj = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
                        if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                            _hs_contrib = 0.5 * float(effective_base_weights[r_i]) * (float(result.residual[r_i]) ** 2)
                            _prev_kept_hs = max(0.0, prev_obj - _hs_contrib) if np.isfinite(_hs_contrib) else prev_obj
                        else:
                            _prev_kept_hs = prev_obj
                        rejected = _removal_causes_singularity(trial_res, result) or (
                            (not trial_res.converged)
                            and (
                                (not _unconv_obj_improved(prev_obj, trial_obj))
                                or (np.isfinite(_prev_kept_hs) and trial_obj >= 0.92 * _prev_kept_hs)
                            )
                        )
                        if rejected:
                            masked_weights[r_i] = effective_base_weights[r_i]
                            active_mask[r_i] = True
                            protected_keys.add((int(meas_cand.idx), str(meas_cand.name)))
                            restore_electric_bdr_runtime(
                                self,
                                _hs_snap,
                                invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                            )
                            cur_factor = None
                            full_normalized_valid = False
                            _reset_anchor(result, None, None)
                            shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                            if (not trial_res.converged) and np.isfinite(prev_obj) and trial_obj >= prev_obj:
                                rescue_worse_streak += 1
                                if rescue_worse_streak >= rescue_worse_lim:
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
                        _adopt_bdr_restart_result(trial_res, update_x0=False)
                        return True

            v_lo_phys = float(self._effective_voltage_min())
            v_hi_phys = float(self.voltage_max)
            prev_obj_boost = float(result.objective) if np.isfinite(result.objective) else float("inf")
            prev_wall_cnt = len(ext_cols)
            saved_mw_b = masked_weights.copy()
            saved_ebw_b = effective_base_weights.copy()
            saved_mv_b = masked_values.copy() if masked_values is not None else None
            saved_wb_b = bool(weight_boosted)
            saved_nsf_b = bool(need_slice_finalize)
            saved_demoted_h = set(demoted_pseudo_rows_h)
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
                            and (base_is_pseudo is None or (not base_is_pseudo[r_i]))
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
                                # 退化为极弱标称电压伪量测 (V=1.0 pu, w=1e-4)：保持单度节点列覆盖满秩并解除贴墙拉扯
                                masked_weights[r_i] = 1e-4
                                effective_base_weights[r_i] = 1e-4
                                if masked_values is None:
                                    base_z_vec, _ = self._measurement_vectors(base_measurements)
                                    masked_values = np.asarray(base_z_vec, dtype=np.float64).copy()
                                masked_values[r_i] = 1.0
                                demoted_pseudo_rows_h.add(int(r_i))
                                boosted = True
            if not boosted:
                return False
            weight_boosted = True
            need_slice_finalize = True
            _hbst_snap = snapshot_electric_bdr_runtime(self)
            try:
                trial_res = self.estimate(
                    measurements=base_measurements,
                    x0=rescue_x0,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=masked_weights,
                    _value_override=masked_values,
                    _shared_aat_solver=shared_aat_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _skip_terminal_alm=True,
                    _max_iter_cap=min(int(self.max_iter), 22),
                )
            except BaseException:
                masked_weights[:] = saved_mw_b
                effective_base_weights[:] = saved_ebw_b
                masked_values = saved_mv_b
                weight_boosted = saved_wb_b
                need_slice_finalize = saved_nsf_b
                demoted_pseudo_rows_h.clear()
                demoted_pseudo_rows_h.update(saved_demoted_h)
                restore_electric_bdr_runtime(self, _hbst_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                raise
            trial_obj_b = float(trial_res.objective) if np.isfinite(trial_res.objective) else float("inf")
            trial_wall_cnt = prev_wall_cnt
            if trial_res.x is not None and v_cols.size > 0 and trial_res.x.size > int(np.max(v_cols)):
                tv_b = trial_res.x[v_cols]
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
                masked_weights[:] = saved_mw_b
                effective_base_weights[:] = saved_ebw_b
                masked_values = saved_mv_b
                weight_boosted = saved_wb_b
                need_slice_finalize = saved_nsf_b
                demoted_pseudo_rows_h.clear()
                demoted_pseudo_rows_h.update(saved_demoted_h)
                restore_electric_bdr_runtime(
                    self,
                    _hbst_snap,
                    invalidate_factors=bool(getattr(trial_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                return False
            if demoted_pseudo_rows_h and base_is_pseudo is not None:
                for _dr_h in demoted_pseudo_rows_h:
                    if 0 <= _dr_h < base_is_pseudo.size:
                        base_is_pseudo[_dr_h] = True
            _adopt_bdr_restart_result(trial_res, update_x0=False)
            return True

        def _try_hybrid_boundary_node_rescue() -> bool:
            """单次混合电网贴边自救会话：最多连续推进 2~3 个子步直至收敛或全网无贴边，并刷新安全锚定初值 x0。"""
            nonlocal x0
            any_progressed = False
            sub_lim = rm_profile.bdr_sub_batch_limit
            for _sub in range(sub_lim):
                if not _try_hybrid_boundary_node_rescue_once():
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
            """若在当前活跃量测集上跑满 max_iter 仍未收敛但状态健康，以当前解清零阻尼温启动续跑一次。"""
            nonlocal result, cur_factor, cur_leverage, bad_items, normalized, full_normalized_valid
            nonlocal x0, warm_cont_tried, unconverged_stall_rounds, unconverged_total_rounds, shared_aat_solver
            if (
                result.converged
                or warm_cont_tried
                or int(getattr(result, "iterations", 0)) < min(20, int(self.max_iter))
                or not _can_warm_start_from(result)
            ):
                return False
            warm_cont_tried = True
            _hwc_snap = snapshot_electric_bdr_runtime(self)
            try:
                cont_res = self.estimate(
                    measurements=base_measurements,
                    x0=result.x.copy(),
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=masked_weights,
                    _value_override=masked_values,
                    _shared_aat_solver=shared_aat_solver,
                    _shared_aat_plan=shared_aat_plan,
                    _hint_lm_damping=0.0,
                    _skip_terminal_alm=True,
                    _max_iter_cap=rm_profile.resolve_iter_cap(rm_profile.bdr_mid_single_iter_cap, int(self.max_iter)),
                )
            except BaseException:
                restore_electric_bdr_runtime(self, _hwc_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                raise
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            cont_obj = float(cont_res.objective) if np.isfinite(cont_res.objective) else float("inf")
            if not (cont_res.converged or (np.isfinite(cont_obj) and cont_obj < 0.95 * prev_obj)):
                restore_electric_bdr_runtime(
                    self,
                    _hwc_snap,
                    invalidate_factors=bool(getattr(cont_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                return False
            _adopt_bdr_restart_result(cont_res, update_x0=True)
            return True

        def _try_flat_start_fallback() -> bool:
            """热启动叠加坏数据落入局部极小未收敛时，在当前活跃量测集上执行一次平启动兜底重算。"""
            nonlocal flat_fallback_tried, cur_factor, shared_aat_solver, full_normalized_valid
            if result.converged or flat_fallback_tried:
                return False
            flat_fallback_tried = True
            x_flat = self.initial_state(flat=True)
            _hfl_snap = snapshot_electric_bdr_runtime(self)
            try:
                flat_res = self.estimate(
                    measurements=base_measurements,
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
                restore_electric_bdr_runtime(self, _hfl_snap, invalidate_factors=True)
                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                raise
            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
            flat_obj = float(flat_res.objective) if np.isfinite(flat_res.objective) else float("inf")
            if not (flat_res.converged or (np.isfinite(flat_obj) and flat_obj < 0.8 * prev_obj)):
                restore_electric_bdr_runtime(
                    self,
                    _hfl_snap,
                    invalidate_factors=bool(getattr(flat_res, "_inplace_factor_modified", True)),
                )
                cur_factor = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                return False
            _adopt_bdr_restart_result(flat_res, update_x0=True)
            return True

        def _prioritize_unconverged_candidates(cands: List[BadDataItem]) -> List[BadDataItem]:
            return prioritize_electric_bdr_candidates(cands, result, masked_weights, n_base, threshold, cur_row_thr)

        def _try_hybrid_secant_convexification(
            *,
            for_bdr_recovery: bool = False,
            c_seq: Optional[Sequence[float]] = None,
            prefer_flat_zi: bool = False,
        ) -> bool:
            """交直流混合网分桶定权 Cauchy-Lorentz 割线凸化同伦镇定（委托公共 se_bdr_engine）。

            ``c_seq`` 为空时使用完整三级阶梯 (3.6, 2.4, 1.8)；热启动于近稳健解时可仅传末级 ``(1.8,)``。
            当存在高权零注入约束且常规热启动割线受弯曲流形锁死未能收敛（或 ``prefer_flat_zi=True``）时，
            从平启动执行分桶 Cauchy 割线叠加零注入权同伦 ``(20 -> 1e3 -> full)`` 同步破壁。
            """
            nonlocal result, cur_factor, cur_leverage, normalized, full_normalized_valid, x0, masked_values, weight_boosted
            seq_use_h = tuple(c_seq) if c_seq else (3.6, 2.4, 1.8)
            stg_off_h = max(0, 3 - len(seq_use_h))

            def _build_hyb_real_sec_mask(w_vec_in: np.ndarray, is_ps_in: Optional[np.ndarray]) -> np.ndarray:
                m_out = active_mask & (w_vec_in > 1.0e-3) & (w_vec_in <= 1.0e5)
                if base_table is not None and int(base_table.idx.size) == n_base:
                    dt_sec_h = np.asarray(base_table.device_type_code, dtype=np.int16)
                    mt_sec_h = np.asarray(base_table.meas_type_code, dtype=np.int16)
                    st_sec_h = measurement_table_status_code(base_table)
                    m_out &= (
                        (st_sec_h != MEAS_STATUS_PSEUDO)
                        & (~np.isin(dt_sec_h, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
                        & (mt_sec_h != MEAS_TYPE_P_LOSS_BALANCE)
                    )
                if is_ps_in is not None and is_ps_in.size == n_base:
                    m_out &= ~is_ps_in
                return m_out

            real_sec_m = _build_hyb_real_sec_mask(masked_weights, base_is_pseudo)
            if base_table is not None and int(base_table.idx.size) == n_base:
                _dt_zi_h = np.asarray(base_table.device_type_code, dtype=np.int16)
                zi_sec_h = (
                    active_mask
                    & np.isin(_dt_zi_h, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                    & (masked_weights >= 1.0e5)
                )
            else:
                zi_sec_h = np.zeros(n_base, dtype=bool)
            has_zi_sec_h = bool(np.any(zi_sec_h) and not np.all(zi_sec_h))
            _has_flat_zi_backup_h = bool(has_zi_sec_h and (not c_seq) and (not prefer_flat_zi))

            def _est_hyb_sec(cx: np.ndarray, w_sec: np.ndarray, stg_i: int) -> EstimateResult:
                return self.estimate(
                    measurements=base_measurements,
                    x0=cx,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=w_sec,
                    _value_override=masked_values,
                    _shared_aat_solver=None,
                    _shared_aat_plan=None,
                    _hint_lm_damping=0.0,
                    _skip_terminal_alm=True,
                    _max_iter_cap=None,
                    _allow_curvature_stall_handoff=(2 if ((stg_i + stg_off_h) < 2 or _has_flat_zi_backup_h) else False),
                    _allow_bdr_coarse_stop=False,
                )

            def _run_flat_zi_secant() -> Tuple[bool, EstimateResult, Optional[np.ndarray]]:
                w_clean_zi = np.where(active_mask, base_weights, 0.0)
                real_clean_zi = _build_hyb_real_sec_mask(w_clean_zi, orig_base_is_pseudo)
                zi_clean_h = (
                    active_mask
                    & np.isin(_dt_zi_h, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                    & (w_clean_zi >= 1.0e5)
                )
                x_fl_s = self.initial_state(flat=True)
                z_fl_s = (
                    np.asarray(base_table.value, dtype=np.float64)
                    if (base_table is not None and int(base_table.value.size) == n_base)
                    else np.asarray(self._measurement_vectors(base_measurements)[0], dtype=np.float64)
                )
                ze_fl_s = np.empty(n_base, dtype=np.float64)
                r_fl_s = np.empty(n_base, dtype=np.float64)
                self.evaluate(x_fl_s, base_measurements, out=ze_fl_s)
                self._measurement_residual(z_fl_s, ze_fl_s, base_measurements, out=r_fl_s)
                zi_caps_s: Tuple[Optional[float], ...] = (20.0, 1.0e3, None)

                def _est_hyb_sec_zi(cx: np.ndarray, w_sec: np.ndarray, stg_i: int) -> EstimateResult:
                    is_fin = stg_i >= len(zi_caps_s) - 1
                    return self.estimate(
                        measurements=base_measurements,
                        x0=cx,
                        verbose=verbose,
                        _defer_observability=True,
                        _weight_override=w_sec,
                        _value_override=None,
                        _shared_aat_solver=None,
                        _shared_aat_plan=None,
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
                    estimate_stage_fn=_est_hyb_sec_zi,
                    c_mult_seq=(3.6, 2.4, 1.8),
                    min_real_rows=6,
                    min_bucket_size=4,
                    min_atten=1.0e-5,
                    bg_floor=0.15,
                    init_x=x_fl_s,
                    init_residual=r_fl_s,
                    zi_homotopy_mask=zi_clean_h,
                    zi_cap_seq=zi_caps_s,
                )
                if ok_fz:
                    res_fz._flat_restarted_secant = True
                return ok_fz, res_fz, (w_clean_zi if ok_fz else None)

            ok_sec = False
            new_res = result
            clean_w_adopted: Optional[np.ndarray] = None
            if prefer_flat_zi and has_zi_sec_h and not c_seq:
                ok_sec, new_res, clean_w_adopted = _run_flat_zi_secant()
            if not ok_sec:
                ok_sec, new_res = run_electric_secant_convexification(
                    self,
                    result,
                    masked_weights=masked_weights,
                    real_mask=real_sec_m,
                    estimate_stage_fn=_est_hyb_sec,
                    c_mult_seq=seq_use_h,
                    min_real_rows=6,
                    min_bucket_size=6,
                )
            if (not ok_sec) and has_zi_sec_h and (not c_seq) and (not prefer_flat_zi):
                ok_sec, new_res, clean_w_adopted = _run_flat_zi_secant()
            if not ok_sec:
                return False
            if clean_w_adopted is not None:
                masked_weights[:] = clean_w_adopted
                effective_base_weights[:] = base_weights
                masked_values = None
                weight_boosted = False
                demoted_pseudo_rows_h.clear()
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
        while True:
            if len(removed) >= burst_max_remove:
                if rescue_rounds < 6 and _try_hybrid_boundary_node_rescue():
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
                if n_conv_reg > 0 and not conv_reg_unloaded:
                    clean_under_tiny_streak = 0
                    _unload_bdr_conv_reg(polish_exact=True)
                    if conv_reg_unloaded:
                        bad_items = []
                        continue
                break
            if (
                (not result.converged)
                and (not bool(getattr(result, "_coarse_stopped", False)))
                and (not bool(getattr(result, "_iter_capped", False)))
                and rescue_rounds < 6
                and (unconverged_total_rounds >= 3 or unconverged_stall_rounds >= 2)
                and _try_hybrid_boundary_node_rescue()
            ):
                rescue_rounds += 1
                continue
            if (
                (not result.converged)
                and (not bool(getattr(result, "_coarse_stopped", False)))
                and (not bool(getattr(result, "_iter_capped", False)))
                and (unconverged_stall_rounds >= 8 or unconverged_total_rounds >= 20)
            ):
                if rescue_rounds < 6 and _try_hybrid_boundary_node_rescue():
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
                # 连续多轮被截断且目标无实质进展、累计 10 轮未收敛，或中程精算探针已证失败仍持续未收敛达 4 轮，立即转终局稳健求解
                break
            if (
                (not result.converged)
                and len(removed) >= max(4, int(burst_max_remove) // 4)
                and result.residual is not None
                and int(result.residual.size) == n_base
            ):
                _hyb_storm_m = active_mask & (~base_is_pseudo) & (masked_weights > 1.0e-3) & (masked_weights <= 1.0e5)
                if np.any(_hyb_storm_m):
                    _hyb_storm_u = np.sqrt(masked_weights[_hyb_storm_m]) * np.abs(result.residual[_hyb_storm_m])
                    if int(np.count_nonzero(_hyb_storm_u > max(float(base_threshold), 5.0))) >= max(200, 10 * int(burst_max_remove)):
                        break
            if bdr_defer_unconv_enabled() and (not result.converged):
                # 未收敛态不依据未收敛残差删除：先无截断精确求解，仍不收敛则割线凸化稳健求解；均失败则停止删除。
                # 精算失败过一次后后续补救直接割线凸化；稳健收敛目标较上次补救下降 < 3% 视为停滞并停止删除。
                if defer_unconv_recov < 4:
                    defer_unconv_recov += 1
                    if not defer_exact_failed:
                        _ensure_exact_result(None, allow_handoff=True, skip_alm=True)
                        if not result.converged:
                            defer_exact_failed = True
                    if not result.converged:
                        _hsec_pre_w = masked_weights.copy()
                        _hsec_pre_orig_obj = float("nan")
                        _hsec_pre_jdof = float("inf")
                        if (
                            result.residual is not None
                            and int(result.residual.size) == n_base
                            and np.all(np.isfinite(result.residual))
                        ):
                            _hsec_pre_r = np.asarray(result.residual, dtype=np.float64)
                            _hsec_pre_orig_obj = 0.5 * float(np.dot(_hsec_pre_w, _hsec_pre_r * _hsec_pre_r))
                            _hsec_dof = max(1, int(np.count_nonzero(_hsec_pre_w > 0.0)) - int(self.n_state))
                            _hsec_pre_jdof = (2.0 * _hsec_pre_orig_obj) / float(_hsec_dof)
                        if defer_unconv_recov >= 2:
                            # 热启动于上一轮稳健收敛解附近：先仅执行末级割线 (c=1.8)，失败再回退完整三级阶梯
                            _try_hybrid_secant_convexification(for_bdr_recovery=True, c_seq=(1.8,))
                        if not result.converged:
                            _try_hybrid_secant_convexification(for_bdr_recovery=True)
                        if (
                            result.converged
                            and np.isfinite(_hsec_pre_orig_obj)
                            and _hsec_pre_jdof < 0.25
                            and result.residual is not None
                            and int(result.residual.size) == n_base
                            and np.all(np.isfinite(result.residual))
                        ):
                            _hsec_new_r = np.asarray(result.residual, dtype=np.float64)
                            _hsec_new_orig_obj = 0.5 * float(np.dot(_hsec_pre_w, _hsec_new_r * _hsec_new_r))
                            if _hsec_new_orig_obj > 1.35 * _hsec_pre_orig_obj + 1.0:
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
            candidates = _prioritize_unconverged_candidates([
                item
                for item in bad_items
                if (int(item.measurement.idx), str(item.measurement.name)) not in protected_keys
                and not (
                    base_is_pseudo is not None
                    and item.row_pos is not None
                    and 0 <= int(item.row_pos) < n_base
                    and bool(base_is_pseudo[int(item.row_pos)])
                )
            ])
            if not candidates:
                if (getattr(result, "_coarse_stopped", False) or getattr(result, "_iter_capped", False)) and last_hyb_exact_checked_len != len(removed):
                    last_hyb_exact_checked_len = len(removed)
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
                    bad_items, sliced_norm_hyb = self.identify_bad_data(final_res, base_threshold)
                    full_normalized_valid = True
                    keep_rows_cur = np.flatnonzero(active_mask)
                    _raw_um_h = getattr(self, "_last_unmasked_pseudo_rows", None)
                    if _raw_um_h:
                        self._last_unmasked_pseudo_rows = {
                            int(keep_rows_cur[int(r_u)])
                            for r_u in _raw_um_h
                            if 0 <= int(r_u) < int(keep_rows_cur.size)
                        }
                    if sliced_norm_hyb is not None and int(np.asarray(sliced_norm_hyb).size) == int(keep_rows_cur.size):
                        full_norm_hyb = np.zeros(n_base, dtype=np.float64)
                        full_norm_hyb[keep_rows_cur] = np.asarray(sliced_norm_hyb, dtype=np.float64)
                        normalized = full_norm_hyb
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
                        and not (
                            base_is_pseudo is not None
                            and item.row_pos is not None
                            and 0 <= int(item.row_pos) < n_base
                            and bool(base_is_pseudo[int(item.row_pos)])
                        )
                    ])
                    if not candidates:
                        if n_conv_reg > 0 and not conv_reg_unloaded:
                            _unload_bdr_conv_reg(polish_exact=True)
                            if conv_reg_unloaded:
                                bad_items = []
                                continue
                        if getattr(result, "_alm_skipped", False) and last_hyb_exact_checked_len != len(removed):
                            last_hyb_exact_checked_len = len(removed)
                            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=False)
                            bad_items = []
                            continue
                        if result.converged:
                            if removed or bool(getattr(result, "_secant_degraded_orig_wls", False)) or bool(getattr(result, "_robust_reweighted_converged", False)):
                                break
                            final_res, final_norm_hyb = _finalize_masked_result(result, cur_factor, normalized, run_terminal_alm=True)
                            populate_bad_data_device_names(bad_items, self.measurement_device_names)
                            populate_bad_data_device_names(removed, self.measurement_device_names)
                            self._last_bad_data_cache = (
                                (
                                    obj_id_key(final_res),
                                    float(base_threshold),
                                    list(bad_items),
                                    final_norm_hyb,
                                    make_weakref_or_none(final_res),
                                )
                                if final_norm_hyb is not None
                                else None
                            )
                            return final_res, removed
                        if rescue_rounds < 6 and _try_hybrid_boundary_node_rescue():
                            rescue_rounds += 1
                            continue
                        break
                else:
                    if rescue_rounds < 6 and _try_hybrid_boundary_node_rescue():
                        rescue_rounds += 1
                        continue
                    break

            extreme_only_mode = len(removed) >= max_remove
            severe_burst_only_hyb = len(removed) >= ext_max_remove
            if extreme_only_mode:
                cur_hyb_ext_floor = compute_robust_outlier_norm_floor(
                    result.residual,
                    masked_weights,
                    float(threshold),
                    protected_mask=base_is_pseudo,
                    n_state=self.n_state,
                )
                if severe_burst_only_hyb:
                    cur_hyb_ext_floor = max(cur_hyb_ext_floor, 10.0, 2.5 * float(threshold))

                def _pass_hyb_ext(it_h: BadDataItem) -> bool:
                    rn_h = float(it_h.normalized_residual)
                    rp_h = int(getattr(it_h, "row_pos", -1))
                    rt_h = (
                        float(cur_row_thr[rp_h])
                        if (cur_row_thr is not None and 0 <= rp_h < cur_row_thr.size)
                        else float(threshold)
                    )
                    eff_rn_h = rn_h * (float(threshold) / rt_h) if rt_h > float(threshold) else rn_h
                    floor_h_use = min(cur_hyb_ext_floor, ext_norm_floor) if rt_h > float(threshold) else cur_hyb_ext_floor
                    if eff_rn_h >= floor_h_use:
                        return True
                    return bool(
                        (not severe_burst_only_hyb)
                        and base_hyb_groups is not None
                        and 0 <= rp_h < base_hyb_groups.size
                        and int(base_hyb_groups[rp_h]) in (11, 13)
                        and (rn_h / max(rt_h, float(threshold), 1.0e-12)) >= 1.15
                    )

                candidates = [it for it in candidates if _pass_hyb_ext(it)]
                if not candidates:
                    if (
                        (
                            getattr(result, "_coarse_stopped", False)
                            or getattr(result, "_iter_capped", False)
                            or getattr(result, "_alm_skipped", False)
                        )
                        and last_hyb_exact_checked_len != len(removed)
                    ):
                        last_hyb_exact_checked_len = len(removed)
                        need_alm_hyb = bool(getattr(result, "_alm_skipped", False))
                        _ensure_exact_result(
                            iter_cap=(
                                None
                                if need_alm_hyb
                                else rm_profile.resolve_iter_cap(rm_profile.bdr_rescue_iter_cap, int(self.max_iter))
                            ),
                            allow_handoff=True,
                            skip_alm=(not need_alm_hyb),
                        )
                        bad_items = []
                        continue
                    if not full_normalized_valid:
                        bad_items = []
                        continue
                    if rescue_rounds < 6 and _try_hybrid_boundary_node_rescue():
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
                nonlocal last_hyb_exact_checked_len, cur_row_thr_epoch, cur_row_thr_key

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
                    base_measurements=base_measurements,
                    n_base=n_base,
                    threshold=threshold,
                    base_threshold=base_threshold,
                    fast_final_verify=fast_final_verify,
                    extract_factor_fn=_extract_hyb_factor,
                    current_fast_row_thr_fn=_current_fast_row_thr,
                    refresh_exact_factor_fn=_ref_fac,
                    finalize_for_identify_fn=lambda r, f: _finalize_masked_result(
                        r, f, None, run_terminal_alm=False, rebind_estimator_caches=False
                    )[0],
                    require_converged_for_fast_candidates=True,
                    last_exact_checked_len=last_hyb_exact_checked_len,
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
                last_hyb_exact_checked_len = out_scr["last_exact_checked_len"]
                if bdr_unconv_guard_enabled() and out_scr.get("has_row_thr"):
                    _new_rt = out_scr["cur_row_thr"]
                    _thr_pair_h = self._last_adaptive_bad_threshold
                    _eff_thr_h = (
                        float(_thr_pair_h[1])
                        if (isinstance(_thr_pair_h, tuple) and len(_thr_pair_h) >= 2 and np.isfinite(float(_thr_pair_h[1])))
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
                        _merged_rt[active_mask] = _eff_thr_h
                        cur_row_thr = _merged_rt
                    else:
                        cur_row_thr = _new_rt
                    cur_row_thr_epoch += 1
                    cur_row_thr_key = None
                return out_scr["early_done"]
            accepted_removal = False
            early_clean_done = False
            started_with_full_norm = bool(full_normalized_valid)
            hyb_dec_factor = (
                cur_factor
                if cur_factor is not None
                else extract_electric_bdr_factor(self, result, key_by_H=True, allow_superlu=True)
            )
            if (
                full_normalized_valid
                and len(candidates) >= 2
                and hyb_dec_factor is not None
                and result.H is not None
                and int(result.H.shape[0]) == n_base
            ):
                hyb_cand_map = {
                    int(it.row_pos): it
                    for it in candidates
                    if it.row_pos is not None and 0 <= int(it.row_pos) < n_base and active_mask[int(it.row_pos)]
                }
                if len(hyb_cand_map) >= 2:
                    hyb_in_rows = [int(it.row_pos) for it in candidates if it.row_pos is not None and int(it.row_pos) in hyb_cand_map]
                    hyb_in_norms = [float(hyb_cand_map[r].normalized_residual) for r in hyb_in_rows]
                    dec_rows_hyb, dec_norms_hyb = decorrelate_bad_data_candidates_one_step(
                        result.H,
                        result.residual,
                        masked_weights,
                        hyb_in_rows,
                        hyb_in_norms,
                        hyb_dec_factor,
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
                    if dec_rows_hyb.size > 0:
                        reordered_hyb: List[BadDataItem] = []
                        for r_d, n_d in zip(dec_rows_hyb.tolist(), dec_norms_hyb.tolist()):
                            it_d = hyb_cand_map.get(int(r_d))
                            if it_d is not None:
                                reordered_hyb.append(
                                    BadDataItem(
                                        measurement=it_d.measurement,
                                        residual=it_d.residual,
                                        normalized_residual=float(n_d),
                                        estimated_value=it_d.estimated_value,
                                        measured_value=it_d.measured_value,
                                        row_pos=it_d.row_pos,
                                    )
                                )
                        if reordered_hyb:
                            candidates = _prioritize_unconverged_candidates(reordered_hyb)
            _n_strong_hyb = sum(1 for it in candidates if float(it.normalized_residual) >= ext_norm_floor)
            _severe_unconv_flood_hyb = bool(
                (not result.converged)
                and (not bool(getattr(result, "_coarse_stopped", False)))
                and float(getattr(result, "max_correction", 0.0)) > 1.0
                and len(candidates) >= 200
            )
            auto_burst_hyb = (
                (_raw_max_remove is None and self.params.max_remove is None)
                and (not _severe_unconv_flood_hyb)
                and _meas_cap_base >= 300
                and burst_max_per_round > max_remove_per_round
                and _n_strong_hyb > max_remove_per_round
            )
            auto_round_burst_hyb = (
                (_raw_max_per_round is None and getattr(self.params, "max_remove_per_round", None) is None)
                and (not _severe_unconv_flood_hyb)
                and (not auto_burst_hyb)
                and _meas_cap_base >= 80
                and _n_strong_hyb >= max(int(max_remove_per_round) + 1, 4)
            )
            eff_total_cap = (
                burst_max_remove
                if (severe_burst_only_hyb or auto_burst_hyb)
                else (ext_max_remove if extreme_only_mode else max_remove)
            )
            eff_round_cap = (
                burst_max_per_round
                if auto_burst_hyb
                else (
                    max(int(burst_max_per_round), int(max_remove_per_round), 10)
                    if auto_round_burst_hyb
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
                _col_degrees_without_temp_conv_reg(cur_H_csr)
                if cur_H_csr is not None
                else None
            )
            # 未收敛态交流支路电流幅值因果序保护（与 ac_se 对齐，严格限定交流支路/变压器非负幅值测点）
            _is_gnc_handoff_hyb = bool(getattr(result, "_gnc_dom_handoff", False))
            if (
                bdr_unconv_guard_enabled()
                and (not result.converged)
                and (not _is_gnc_handoff_hyb)
                and len(candidates) >= 2
                and result.z_est is not None
                and int(np.asarray(result.z_est).size) == n_base
                and getattr(base_table, "meas_type_code", None) is not None
                and getattr(base_table, "device_type_code", None) is not None
            ):
                _mt_hyb_c = np.asarray(base_table.meas_type_code, dtype=np.int16)
                _dt_hyb_c = np.asarray(base_table.device_type_code, dtype=np.int16)
                _zv_hyb_c = (
                    masked_values
                    if (masked_values is not None and int(masked_values.size) == n_base)
                    else np.asarray(base_table.value, dtype=np.float64)
                )
                _ze_hyb_c = np.asarray(result.z_est, dtype=np.float64)
                _ac_i_dt = (
                    int(DEVICE_TYPE_ACBranch),
                    int(DEVICE_TYPE_ACTransformer),
                    int(DEVICE_TYPE_ACThreeWindingTransformer),
                )
                _ac_i_mt = (int(MEAS_TYPE_I_FROM), int(MEAS_TYPE_I_TO), int(MEAS_TYPE_I_THIRD))
                _rw_pi_hyb = masked_weights[active_mask & (masked_weights > 0.5) & (masked_weights <= 1.0e5)]
                _med_w_pi_hyb = float(np.median(_rw_pi_hyb)) if _rw_pi_hyb.size >= 8 else 0.0
                _non_passive_hi = [
                    it_c
                    for it_c in candidates
                    if not (
                        it_c.row_pos is not None
                        and 0 <= int(it_c.row_pos) < n_base
                        and int(_dt_hyb_c[int(it_c.row_pos)]) in _ac_i_dt
                        and int(_mt_hyb_c[int(it_c.row_pos)]) in _ac_i_mt
                        and float(_ze_hyb_c[int(it_c.row_pos)]) >= 0.25
                        and 1.0e-6 < float(_zv_hyb_c[int(it_c.row_pos)]) < 0.25 * float(_ze_hyb_c[int(it_c.row_pos)])
                        and not (_med_w_pi_hyb > 0.0 and float(masked_weights[int(it_c.row_pos)]) >= 10.0 * _med_w_pi_hyb)
                    )
                ]
                if _non_passive_hi and len(_non_passive_hi) < len(candidates):
                    candidates = _non_passive_hi
            if batch_cooldown > 0:
                batch_cooldown -= 1
            elif len(candidates) >= 2 and remaining_quota >= 2 and eff_round_cap >= 2 and result.H is not None:
                valid_cands = [
                    item
                    for item in candidates
                    if item.row_pos is not None
                    and 0 <= int(item.row_pos) < n_base
                    and active_mask[int(item.row_pos)]
                    and not _is_critical_leverage_row(int(item.row_pos))
                ]
                if cur_H_csr is not None and cur_col_degrees is not None and valid_cands:
                    usable_hyb_p, single_deg_hyb_p = partition_single_degree_critical_rows(
                        cur_H_csr,
                        [int(it.row_pos) for it in valid_cands],
                        cur_col_degrees,
                    )
                    if single_deg_hyb_p:
                        sd_rows_h = [int(valid_cands[sp_i].row_pos) for sp_i in single_deg_hyb_p]
                        us_rows_h = [int(valid_cands[up_i].row_pos) for up_i in usable_hyb_p]
                        for sp_i in single_deg_hyb_p:
                            m_sp = valid_cands[sp_i].measurement
                            protected_keys.add((int(m_sp.idx), str(m_sp.name)))
                        if not usable_hyb_p:
                            norm_vec_h = np.zeros(n_base, dtype=np.float64)
                            for it_c in valid_cands:
                                rp_c = int(it_c.row_pos)
                                if 0 <= rp_c < n_base:
                                    norm_vec_h[rp_c] = float(it_c.normalized_residual)
                            re_hyb = select_dominant_critical_outliers_for_reanchor(
                                cur_H_csr,
                                sd_rows_h,
                                us_rows_h,
                                norm_vec_h,
                                masked_weights,
                                threshold,
                                row_thresholds=cur_row_thr,
                                protected_mask=base_is_pseudo,
                                residual=result.residual,
                            )
                            if re_hyb:
                                prev_h_obj = float(result.objective) if np.isfinite(result.objective) else np.inf
                                prev_h_w = [(rc_i, float(masked_weights[rc_i]), float(effective_base_weights[rc_i])) for rc_i, _ in re_hyb]
                                for rc_i, nw_i in re_hyb:
                                    masked_weights[rc_i] = nw_i
                                    effective_base_weights[rc_i] = nw_i
                                re_x0_h, _ = _warm_start_x0(result, x0)
                                _hre_snap = snapshot_electric_bdr_runtime(self)
                                try:
                                    re_res_h = self.estimate(
                                        measurements=base_measurements,
                                        x0=re_x0_h,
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
                                    for rc_i, ow_m, ow_e in prev_h_w:
                                        masked_weights[rc_i] = ow_m
                                        effective_base_weights[rc_i] = ow_e
                                    restore_electric_bdr_runtime(self, _hre_snap, invalidate_factors=True)
                                    shared_aat_solver = ensure_usable_aat_solver(
                                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                    )
                                    raise
                                if np.isfinite(re_res_h.objective) and (
                                    not np.isfinite(prev_h_obj) or re_res_h.objective < 0.80 * prev_h_obj
                                ):
                                    result = re_res_h
                                    weight_boosted = True
                                    need_slice_finalize = True
                                    cur_factor = _extract_hyb_factor(result)
                                    cur_leverage = None
                                    _reset_anchor(result, cur_factor, None)
                                    anchor_u_cache.clear()
                                    bad_items = []
                                    normalized = None
                                    full_normalized_valid = False
                                    continue
                                for rc_i, ow_m, ow_e in prev_h_w:
                                    masked_weights[rc_i] = ow_m
                                    effective_base_weights[rc_i] = ow_e
                                restore_electric_bdr_runtime(
                                    self,
                                    _hre_snap,
                                    invalidate_factors=bool(getattr(re_res_h, "_inplace_factor_modified", True)),
                                )
                                cur_factor = None
                                full_normalized_valid = False
                                _reset_anchor(result, None, None)
                                anchor_u_cache.clear()
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                    valid_cands = [valid_cands[up_i] for up_i in usable_hyb_p]
                if len(valid_cands) >= 2:
                    cands_norms = [float(it.normalized_residual) for it in valid_cands]
                    batch_min_norm = float(threshold)
                    # 仅在求解已收敛态才允许在大规模网络中降至 min_hops=2 快速批剔；非收敛态严格守住 min_hops=3 防连锁误删
                    use_fast_hops_hyb = bool(result.converged) and _meas_cap_base >= 300 and (
                        auto_burst_hyb
                        or (_raw_max_remove is None and self.params.max_remove is None)
                        or (remaining_quota >= 6 and eff_round_cap >= 4)
                    )
                    # 常规 WLS 批删严格守住 min_hops >= 2；对已去涂抹证伪的 GNC 稳健移交态允许 min_hops=1 联合清除全部已证伪高权霸主
                    batch_hops = (
                        1
                        if bool(getattr(result, "_gnc_dom_handoff", False))
                        else (
                            2
                            if (use_fast_hops_hyb and len(valid_cands) >= 6 and cands_norms[0] >= max(4.5, 1.2 * float(threshold)))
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
                            group_ids=base_hyb_groups,
                            device_ids=base_hyb_device_ids,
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
                            rem_hyb_cands = len(valid_cands) - len(batch_rows)
                            if rm_profile.bdr_skip_mid_alm and rem_hyb_cands >= 4:
                                mid_hyb_iter_cap = rm_profile.resolve_iter_cap(
                                    rm_profile.bdr_mid_burst_iter_cap if round_idx <= 12 else rm_profile.bdr_mid_batch_iter_cap,
                                    int(self.max_iter),
                                )
                            elif (
                                round_idx <= 20
                                and rem_hyb_cands >= 8
                                and cands_norms[0] >= max(6.0, 1.5 * float(threshold))
                            ):
                                mid_hyb_iter_cap = rm_profile.resolve_iter_cap(rm_profile.bdr_mid_batch_iter_cap, int(self.max_iter))
                            else:
                                mid_hyb_iter_cap = rm_profile.resolve_iter_cap(rm_profile.bdr_init_iter_cap, int(self.max_iter))
                            _used_hyb_probe = False
                            if consec_iter_capped_batch >= 3 and unconv_exact_probe_used == 0 and half_attempt == 0:
                                # 连续 3 轮未收敛截断后仅在首次试探执行 1 次中程精算探针（上限 64 步），避免二分回退与后续轮次反复 200 步空转
                                mid_hyb_iter_cap = min(int(self.max_iter), 64) if int(self.max_iter) > 64 else None
                                batch_coarse_thr = None
                                unconv_exact_probe_used += 1
                                _used_hyb_probe = True
                            _hyb_batch_snap = snapshot_electric_bdr_runtime(self)
                            try:
                                trial_result = self.estimate(
                                    measurements=base_measurements,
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
                                    _max_iter_cap=mid_hyb_iter_cap,
                                    _allow_bdr_coarse_stop=(False if _used_hyb_probe else None),
                                )
                            except BaseException:
                                for rp in batch_rows:
                                    masked_weights[rp] = effective_base_weights[rp]
                                    active_mask[rp] = True
                                restore_electric_bdr_runtime(self, _hyb_batch_snap, invalidate_factors=True)
                                shared_aat_solver = ensure_usable_aat_solver(
                                    shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                                )
                                raise
                            trial_obs = getattr(trial_result, "observability", None)
                            trial_coarse_stopped = bool(getattr(trial_result, "_coarse_stopped", False))
                            trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                            prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                            cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                            if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                                _b_arr_h = np.asarray(batch_rows, dtype=np.intp)
                                _rm_c_h = 0.5 * float(np.dot(prev_weights[_b_arr_h], np.asarray(result.residual[_b_arr_h], dtype=np.float64) ** 2))
                                prev_kept_obj = max(0.0, prev_obj - _rm_c_h) if np.isfinite(_rm_c_h) else prev_obj
                            else:
                                prev_kept_obj = prev_obj
                            _mdx_trial_hyb = float(getattr(trial_result, "max_correction", float("inf")))
                            trial_capped_ok = (
                                trial_iter_capped
                                and np.isfinite(cur_obj)
                                and (
                                    (cur_obj <= prev_kept_obj * 1.02 + 1e-6 and _mdx_trial_hyb <= 5e-2)
                                    or (cur_obj <= prev_kept_obj * 0.85 and _mdx_trial_hyb <= 0.25)
                                )
                            )
                            _batch_has_hw_micro_h = False
                            if (not result.converged) and batch_items:
                                _rw_chk_h = prev_weights[(prev_weights > 0.5) & (prev_weights <= 1.0e5) & np.isfinite(prev_weights)]
                                if _rw_chk_h.size >= 8:
                                    _med_w_h = float(np.median(_rw_chk_h))
                                    if _med_w_h > 0.0:
                                        for _bit_h in batch_items:
                                            _brp_h = int(getattr(_bit_h, "row_pos", -1))
                                            _bw_h = float(prev_weights[_brp_h]) if 0 <= _brp_h < prev_weights.size else 0.0
                                            _br_h = abs(float(getattr(_bit_h, "residual", 0.0)))
                                            _bref_h = max(abs(float(getattr(_bit_h, "measured_value", 0.0))), abs(float(getattr(_bit_h, "estimated_value", 0.0))), 1.0)
                                            if _bw_h >= 5.0 * _med_w_h and (_br_h / _bref_h) < 0.05:
                                                _batch_has_hw_micro_h = True
                                                break
                            # 未收敛态批量删测必须对同保留子集基准目标 prev_kept_obj 实现真实显著改善，
                            # 严禁拿含被删行自身残差平方的 prev_obj 对比伪造改善。
                            if _batch_has_hw_micro_h:
                                _unconv_batch_impr_h = bool(
                                    np.isfinite(cur_obj) and np.isfinite(prev_kept_obj) and cur_obj < 0.95 * prev_kept_obj
                                )
                            else:
                                _unconv_batch_impr_h = bool(
                                    np.isfinite(cur_obj)
                                    and np.isfinite(prev_kept_obj)
                                    and (
                                        (_unconv_obj_improved(prev_kept_obj, cur_obj) and cur_obj < 0.92 * prev_kept_obj)
                                        or (prev_kept_obj <= min_unconv_obj_drop and cur_obj <= 0.5 * prev_kept_obj + 1.0e-6)
                                    )
                                )
                            trial_conv_rejected = (
                                (not trial_result.converged and not trial_coarse_stopped and not trial_capped_ok)
                                if result.converged
                                else (
                                    (not trial_result.converged and not trial_coarse_stopped and not trial_capped_ok)
                                    and (not _unconv_batch_impr_h)
                                )
                            )
                            batch_sing = _removal_causes_singularity(trial_result, result)
                            if batch_sing or trial_conv_rejected:
                                if _used_hyb_probe and not trial_result.converged:
                                    unconv_exact_probe_failed = True
                                for rp in batch_rows:
                                    masked_weights[rp] = prev_weights[rp]
                                    active_mask[rp] = True
                                _inv_hb = bool(getattr(trial_result, "_inplace_factor_modified", True))
                                restore_electric_bdr_runtime(self, _hyb_batch_snap, invalidate_factors=_inv_hb)
                                if _inv_hb:
                                    cur_factor = None
                                    full_normalized_valid = False
                                    _reset_anchor(result, None, None)
                                    anchor_u_cache.clear()
                                shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                                batch_ok_streak = 0
                                _hyb_fb_hopeless = bool(
                                    _hybrid_fallback_cap_guard_enabled()
                                    and (not batch_sing)
                                    and (trial_x0 is x0)
                                    and trial_iter_capped
                                    and np.isfinite(prev_obj)
                                    and np.isfinite(cur_obj)
                                    and cur_obj > prev_obj * 1.05
                                )
                                (
                                    _cont_split_h,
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
                                    fallback_cap_hopeless=_hyb_fb_hopeless,
                                )
                                if _cont_split_h:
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
                                lead_it_b = batch_items[0]
                                rp_b0 = int(getattr(lead_it_b, "row_pos", -1))
                                rt_b0 = (
                                    float(cur_row_thr[rp_b0])
                                    if (cur_row_thr is not None and 0 <= rp_b0 < cur_row_thr.size)
                                    else float(threshold)
                                )
                                cur_peak_q = float(lead_it_b.normalized_residual) / max(rt_b0, float(threshold), 1.0e-12)
                                obj_abs_drop = (
                                    (prev_obj - cur_obj)
                                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                                    else 0.0
                                )
                                obj_rel_drop = (
                                    obj_abs_drop / max(abs(prev_obj), 1.0)
                                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                                    else 0.0
                                )
                                expected_chi2_drop_h = max(10.0, 0.5 * len(batch_rows) * (float(threshold) ** 2))
                                if (
                                    len(batch_rows) <= 5
                                    and obj_rel_drop < 0.005
                                    and obj_abs_drop < expected_chi2_drop_h
                                    and cur_peak_q >= 0.98 * best_tail_peak_q
                                ):
                                    micro_stall_streak += 1
                                else:
                                    if cur_peak_q < best_tail_peak_q:
                                        best_tail_peak_q = cur_peak_q
                                    if len(batch_rows) > 5 or obj_rel_drop >= 0.01 or obj_abs_drop >= expected_chi2_drop_h:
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
                if n_conv_reg > 0 and not conv_reg_unloaded:
                    _unload_bdr_conv_reg(polish_exact=True)
                    if conv_reg_unloaded:
                        early_clean_done = False
                        bad_items = []
                        continue
                break
            if accepted_removal:
                continue
            single_rejects = 0
            clean_destab_rejects = 0
            for worst in candidates:
                if worst.row_pos is not None and 0 <= int(worst.row_pos) < n_base and active_mask[int(worst.row_pos)]:
                    remove_pos = int(worst.row_pos)
                else:
                    warnings.warn(
                        "Hybrid SE bad-data removal requires valid BadDataItem.row_pos; object-index fallback is disabled.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
                    _eff_mask_early = active_mask.copy()
                    if n_conv_reg > 0:
                        _eff_mask_early[n_orig_base:] = False
                    cached_bad_early_hyb = (
                        remap_bad_items_for_sliced_result(bad_items, _eff_mask_early, n_base)
                        if (full_normalized_valid and final_norm is not None)
                        else []
                    )
                    self._last_bad_data_cache = (
                        (
                            obj_id_key(final_res),
                            float(base_threshold),
                            cached_bad_early_hyb,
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
                use_single_hyb_probe = (
                    consec_iter_capped_batch >= 3
                    and unconv_exact_probe_used == 0
                    and single_rejects == 0
                )
                if use_single_hyb_probe:
                    unconv_exact_probe_used += 1
                single_hyb_iter_cap = (
                    (min(int(self.max_iter), 64) if int(self.max_iter) > 64 else None)
                    if use_single_hyb_probe
                    else rm_profile.resolve_iter_cap(
                        rm_profile.bdr_mid_single_iter_cap,
                        int(self.max_iter),
                    )
                )
                _hyb_single_snap = snapshot_electric_bdr_runtime(self)
                try:
                    trial_result = self.estimate(
                        measurements=base_measurements,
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
                        _max_iter_cap=single_hyb_iter_cap,
                        _allow_bdr_coarse_stop=(False if use_single_hyb_probe else None),
                    )
                except BaseException:
                    masked_weights[remove_pos] = effective_base_weights[remove_pos]
                    active_mask[remove_pos] = True
                    restore_electric_bdr_runtime(self, _hyb_single_snap, invalidate_factors=True)
                    shared_aat_solver = ensure_usable_aat_solver(
                        shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan
                    )
                    raise
                trial_coarse_stopped = bool(getattr(trial_result, "_coarse_stopped", False))
                trial_iter_capped = bool(getattr(trial_result, "_iter_capped", False))
                prev_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                cur_obj = float(trial_result.objective) if np.isfinite(trial_result.objective) else float("inf")
                if np.isfinite(prev_obj) and result.residual is not None and int(result.residual.size) == n_base:
                    _rm_s_hyb = 0.5 * float(prev_weights[remove_pos]) * (float(result.residual[remove_pos]) ** 2)
                    prev_kept_s_hyb = max(0.0, prev_obj - _rm_s_hyb) if np.isfinite(_rm_s_hyb) else prev_obj
                else:
                    prev_kept_s_hyb = prev_obj
                single_capped_ok = (
                    trial_iter_capped
                    and np.isfinite(cur_obj)
                    and (cur_obj <= prev_kept_s_hyb * 1.01 + 1e-6)
                    and float(getattr(trial_result, "max_correction", float("inf"))) <= 5e-2
                )
                _sa_dof_pre_h = max(int(np.count_nonzero(active_mask)) - int(self.n_state), 1)
                _clean_under_destab_h = bool(
                    result.converged
                    and (not trial_result.converged)
                    and np.isfinite(prev_obj)
                    and (prev_obj / float(_sa_dof_pre_h)) < 0.02
                    and float(worst.normalized_residual) < float(threshold)
                )
                single_conv_rejected = (
                    (
                        (not trial_result.converged and not trial_coarse_stopped and not single_capped_ok)
                        or _clean_under_destab_h
                    )
                    if result.converged
                    else (
                        (not trial_result.converged and not trial_coarse_stopped and not single_capped_ok)
                        and (not _unconv_obj_improved(prev_obj, cur_obj))
                    )
                )
                single_sing = _removal_causes_singularity(trial_result, result)
                if single_sing or single_conv_rejected:
                    if use_single_hyb_probe and not trial_result.converged:
                        unconv_exact_probe_failed = True
                    # 事务回滚临界量测、历史权重与运行时因子缓存，严防残留失败试算因子
                    masked_weights[remove_pos] = prev_weights[remove_pos]
                    active_mask[remove_pos] = True
                    fallback_cap_hopeless = (
                        _hybrid_fallback_cap_guard_enabled()
                        and (not single_sing)
                        and (trial_x0 is x0)
                        and trial_iter_capped
                        and np.isfinite(prev_obj)
                        and np.isfinite(cur_obj)
                        and cur_obj > prev_obj * 1.05
                    )
                    if not fallback_cap_hopeless:
                        protected_keys.add((int(worst.measurement.idx), str(worst.measurement.name)))
                    _inv_hs = bool(getattr(trial_result, "_inplace_factor_modified", True))
                    restore_electric_bdr_runtime(self, _hyb_single_snap, invalidate_factors=_inv_hs)
                    if _inv_hs:
                        cur_factor = None
                        full_normalized_valid = False
                        _reset_anchor(result, None, None)
                        anchor_u_cache.clear()
                    shared_aat_solver = ensure_usable_aat_solver(shared_aat_solver, assume_fixed_pattern=True, estimator=self, plan=shared_aat_plan)
                    if fallback_cap_hopeless:
                        # 兜底初值限步截断追不上当前目标时立即退出单删循环，杜绝连续 12 次重复平启动空转与误加保护
                        break
                    single_rejects += 1
                    if _clean_under_destab_h:
                        clean_destab_rejects += 1
                        if clean_destab_rejects >= 3:
                            break
                    else:
                        clean_destab_rejects = 0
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
                        if np.isfinite(cur_obj) and np.isfinite(prev_kept_s_hyb) and cur_obj < 0.985 * prev_kept_s_hyb:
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
                    rt_s0 = (
                        float(cur_row_thr[remove_pos])
                        if (cur_row_thr is not None and 0 <= remove_pos < cur_row_thr.size)
                        else float(threshold)
                    )
                    cur_s_q = float(worst.normalized_residual) / max(rt_s0, float(threshold), 1.0e-12)
                    s_abs_drop = (
                        (prev_obj - cur_obj)
                        if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                        else 0.0
                    )
                    s_rel_drop = (
                        s_abs_drop / max(abs(prev_obj), 1.0)
                        if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                        else 0.0
                    )
                    s_tiny_chi2 = (
                        s_rel_drop < 0.015
                        and s_abs_drop < max(0.8, 0.10 * (float(threshold) ** 2))
                        and float(worst.normalized_residual) < 0.5 * float(threshold)
                    )
                    if (s_rel_drop < 0.005 and cur_s_q >= 0.98 * best_tail_peak_q) or s_tiny_chi2:
                        micro_stall_streak += 1
                    else:
                        best_tail_peak_q = min(best_tail_peak_q, cur_s_q)
                        if s_rel_drop >= 0.02 or s_abs_drop >= max(4.5, 0.5 * (float(threshold) ** 2)):
                            micro_stall_streak = 0
                # 交直流清洁态欠标定亚阈值尾部卡方止步（与 ac_se / dc_se 对齐 Woodbury 线性单点能量定理）
                _hyb_dof_now = max(int(np.count_nonzero(active_mask)) - int(self.n_state), 1)
                _hyb_drop_now = (
                    (prev_obj - cur_obj)
                    if (np.isfinite(prev_obj) and np.isfinite(cur_obj))
                    else float("inf")
                )
                _hyb_rel_now = _hyb_drop_now / max(abs(prev_obj), 1.0) if np.isfinite(_hyb_drop_now) else float("inf")
                _hyb_jdof_now = (cur_obj / float(_hyb_dof_now)) if np.isfinite(cur_obj) else float("inf")
                if (
                    trial_result.converged
                    and np.isfinite(cur_obj)
                    and np.isfinite(_hyb_drop_now)
                    and _hyb_drop_now >= 0.0
                    and float(worst.normalized_residual) < float(threshold)
                    and _hyb_rel_now < 0.05
                    and (
                        (_hyb_jdof_now < 0.05 and _hyb_drop_now < max(1.0, 0.08 * (float(threshold) ** 2)))
                        or (_hyb_jdof_now < 0.02 and _hyb_drop_now <= 0.55 * (float(threshold) ** 2))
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
                if n_conv_reg > 0 and not conv_reg_unloaded:
                    _unload_bdr_conv_reg(polish_exact=True)
                    if conv_reg_unloaded:
                        early_clean_done = False
                        bad_items = []
                        continue
                break
            if not accepted_removal:
                if (not started_with_full_norm) and (not full_normalized_valid):
                    bad_items = []
                    continue
                if n_conv_reg > 0 and not conv_reg_unloaded:
                    _unload_bdr_conv_reg(polish_exact=True)
                    if conv_reg_unloaded:
                        bad_items = []
                        continue
                if rescue_rounds < 6 and _try_hybrid_boundary_node_rescue():
                    rescue_rounds += 1
                    continue
                if _try_warm_continuation():
                    continue
                if _try_flat_start_fallback():
                    continue
                break

        _unload_bdr_conv_reg(polish_exact=True)
        if not (bdr_defer_unconv_enabled() and defer_exact_failed) and not unconv_exact_probe_failed:
            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True)
        _hyb_sec_tried_final = False
        if not result.converged:
            _hyb_sec_tried_final = True
            if bdr_defer_unconv_enabled() and defer_unconv_recov >= 1:
                # 未收敛不删除模式下终轮热启动于最近稳健解附近：先仅执行末级割线，失败再回退完整阶梯
                _try_hybrid_secant_convexification(c_seq=(1.8,))
            if not result.converged:
                _prefer_zi_final_h = bool(
                    len(removed) >= burst_max_remove
                    or weight_boosted
                    or masked_values is not None
                )
                _try_hybrid_secant_convexification(prefer_flat_zi=_prefer_zi_final_h)
        if (
            bdr_final_restart_enabled()
            and result.converged
            and bool(getattr(result, "_robust_reweighted_converged", False))
            and not bool(getattr(result, "_flat_restarted_secant", False))
            and (removed or bool(getattr(result, "_secant_degraded_orig_wls", False)))
        ):
            # 终轮平启动重解（统一委托 se_bdr_engine，与 ac_se 对齐）：对全部 BDR 闭包状态建立事务快照，
            # 无论割线重解是否成功、是否被接受或抛出异常，未采纳时严格原子回滚闭包状态与锚点，杜绝半提交污染。
            _non_pseudo_rs = (~base_is_pseudo) if base_is_pseudo is not None else np.ones(n_base, dtype=bool)
            _hyb_real_rs = active_mask & _non_pseudo_rs & (masked_weights > 1.0e-3) & (masked_weights <= 1.0e5)
            _rs_closure_snap_hyb = (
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
                set(demoted_pseudo_rows_h),
                base_is_pseudo.copy(),
                anchor_state.snapshot(),
            )

            def _restore_hyb_rs_closure() -> None:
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
                ) = _rs_closure_snap_hyb
                masked_weights[:] = _mw_snap
                effective_base_weights[:] = _ebw_snap
                demoted_pseudo_rows_h.clear()
                demoted_pseudo_rows_h.update(_dpr_snap)
                base_is_pseudo[:] = _bip_snap
                anchor_state.restore(_anc_snap)

            def _hyb_final_restart_secant(seed_in: EstimateResult, prefer_zi: bool) -> Tuple[bool, EstimateResult]:
                nonlocal result
                result = seed_in
                ok_rh = _try_hybrid_secant_convexification(prefer_flat_zi=prefer_zi)
                out_rh = result
                return ok_rh, out_rh

            rs_h_adopted = False
            rs_h_res = result
            try:
                rs_h_adopted, rs_h_res = run_electric_bdr_final_restart(
                    result,
                    flat_seed_estimate_fn=lambda: self.estimate(
                        measurements=base_measurements,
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
                    secant_retry_fn=_hyb_final_restart_secant,
                    real_mask=_hyb_real_rs,
                    weights=masked_weights,
                    already_flat_origin=bool(self.flat_start),
                    prefer_flat_zi_on_seed_fail=True,
                    estimator=self,
                )
            finally:
                if not rs_h_adopted:
                    _restore_hyb_rs_closure()
            if rs_h_adopted:
                result = rs_h_res
                if _can_warm_start_from(result):
                    x0 = result.x.copy()
                cur_factor = None
                cur_leverage = None
                normalized = None
                full_normalized_valid = False
                _reset_anchor(result, None, None)
        _hyb_final_restart_moved = False
        if not result.converged and _try_warm_continuation():
            _hyb_final_restart_moved = True
            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True)
        if not result.converged and _try_flat_start_fallback():
            _hyb_final_restart_moved = True
            _ensure_exact_result(iter_cap=None, allow_handoff=True, skip_alm=True)
        if not result.converged and (not _hyb_sec_tried_final or _hyb_final_restart_moved):
            _try_hybrid_secant_convexification()
        if not result.converged:
            _ensure_exact_result(iter_cap=None, allow_handoff=False, skip_alm=True)
        if not result.converged:
            # 交直流终轮 Huber IRLS (k=4.5) 温/平双启稳健兜底（统一调用 se_bdr_engine）
            eff_z_hub = masked_values if masked_values is not None else base_z_hyb_w
            eff_w_hub = masked_weights if need_slice_finalize else effective_base_weights
            v_cols_hb = np.asarray(getattr(self, "voltage_cols", ()), dtype=np.intp)
            raw_th_hb = np.asarray(getattr(self, "ac_theta_state_col", ()), dtype=np.int32)
            a_cols_hb = raw_th_hb[raw_th_hb >= 0].astype(np.intp, copy=False) if raw_th_hb.size else np.empty(0, dtype=np.intp)
            warm_hb_x0 = _warm_start_x0(result, x0)[0] if result.x is not None else None
            flat_hb_x0 = self.initial_state(flat=True)
            real_hb = active_mask & (eff_w_hub > 1.0e-3) & (eff_w_hub <= 1.0e5)
            if base_table is not None and int(base_table.idx.size) == n_base:
                dt_hb = np.asarray(base_table.device_type_code, dtype=np.int16)
                mt_hb = np.asarray(base_table.meas_type_code, dtype=np.int16)
                real_hb &= (
                    (~np.isin(dt_hb, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
                    & (mt_hb != MEAS_TYPE_P_LOSS_BALANCE)
                )
            if base_is_pseudo is not None and base_is_pseudo.size == n_base:
                real_hb &= ~base_is_pseudo
            hb_hyb_ok, result = run_terminal_huber_fallback_stage(
                result,
                seeds=[warm_hb_x0, flat_hb_x0],
                evaluate_fn=lambda xv, out_z: self.evaluate(xv, base_measurements, out=out_z),
                residual_fn=lambda ze, out_r: self._measurement_residual(eff_z_hub, ze, base_measurements, out=out_r),
                jacobian_fn=lambda xv: self.jacobian_sparse(xv, base_measurements),
                estimate_final_fn=lambda x_hb, w_hb: self.estimate(
                    measurements=base_measurements,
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
                eff_weights=eff_w_hub,
                protected_mask=base_is_pseudo,
                reweight_real_mask=real_hb,
                v_cols=v_cols_hb,
                a_cols=a_cols_hb,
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
            if hb_hyb_ok:
                cur_factor = None if bool(getattr(result, "_factor_deferred", False)) else _extract_hyb_factor(result)
                full_normalized_valid = False
        # 终解后验一致性重纳入检验（统一调用 se_bdr_engine）
        if base_table is not None:
            z_meas_h_ra = np.asarray(base_table.value, dtype=np.float64)
            _snap_hy_ra = lambda: snapshot_electric_bdr_runtime(self)
            _rollback_hy_ra = lambda snap: restore_electric_bdr_runtime(self, snap)
            ra_h_ok, result, removed, masked_weights, masked_values = run_post_bdr_re_inclusion_stage(
                result,
                removed,
                masked_weights=masked_weights,
                masked_values=masked_values,
                active_mask=active_mask,
                effective_base_weights=effective_base_weights,
                z_meas_base=z_meas_h_ra,
                base_threshold=float(threshold),
                eval_residual_fn=lambda xv: self._measurement_residual(
                    z_meas_h_ra, self.evaluate(xv, base_measurements), base_measurements
                ),
                estimate_trial_fn=lambda x_seed, w_t, v_t: self.estimate(
                    measurements=base_measurements,
                    x0=x_seed,
                    verbose=verbose,
                    _defer_observability=True,
                    _weight_override=w_t,
                    _value_override=v_t,
                    _shared_aat_solver=None,
                    _shared_aat_plan=shared_aat_plan,
                    _skip_terminal_alm=True,
                    _max_iter_cap=min(int(self.max_iter), 80),
                    _allow_bdr_coarse_stop=False,
                ),
                snapshot_fn=_snap_hy_ra,
                rollback_fn=_rollback_hy_ra,
                objective_scale=0.5,
                row_thresholds=cur_row_thr,
                eval_z_est_fn=lambda xv: self.evaluate(xv, base_measurements),
            )
            if ra_h_ok:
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
                    cur_factor = _extract_hyb_factor(result)
                need_slice_finalize = True
                # 严禁以加权残差下界 sqrt(w)*|r| 冒充精确归一化残差，统一交终轮精确认证
                full_normalized_valid = False
        if not full_normalized_valid and result.converged and not bool(self._skip_post_bdr_factor_refresh):
            _refresh_exact_factor_for_current()
        final_res, final_norm = _finalize_masked_result(result, cur_factor, normalized)
        _eff_mask_end = active_mask.copy()
        if n_conv_reg > 0:
            _eff_mask_end[n_orig_base:] = False
        cached_bad_items_hyb = (
            remap_bad_items_for_sliced_result(bad_items, _eff_mask_end, n_base)
            if (full_normalized_valid and final_norm is not None)
            else []
        )
        self._last_bad_data_cache = (
            (
                obj_id_key(final_res),
                float(base_threshold),
                cached_bad_items_hyb,
                final_norm,
                make_weakref_or_none(final_res),
            )
            if (full_normalized_valid and final_norm is not None)
            else None
        )
        populate_bad_data_device_names(cached_bad_items_hyb, self.measurement_device_names)
        populate_bad_data_device_names(bad_items, self.measurement_device_names)
        populate_bad_data_device_names(removed, self.measurement_device_names)
        return final_res, removed

    def print_state(self, x: np.ndarray, limit: int = 20) -> None:
        x_arr = np.asarray(x, dtype=np.float64)
        if getattr(self, "fluid_estimators", None) and (
            self._fluid_only
            or x_arr.size == int(getattr(self, "multi_energy_state_count", -1))
        ):
            if not self._fluid_only and int(self.electric_state_count) > 0:
                el_x = x_arr[self.electric_state_slice]
                delegate = self._delegate()
                if delegate is not None:
                    delegate.print_state(el_x, limit=limit)
                else:
                    ac_x, dc_x, hybrid_x = self._split_state(el_x)
                    if self._ac_sub_estimator is not None:
                        print("Estimated AC subsystem state:")
                        self._ac_sub_estimator.print_state(ac_x, limit=limit)
                    if self._dc_sub_estimator is not None:
                        print("Estimated DC subsystem state:")
                        self._dc_sub_estimator.print_state(dc_x, limit=limit)
                    if self.dcac_converters:
                        print("Estimated DCAC converter states:")
                        for k, conv in enumerate(self.dcac_converters[:limit]):
                            base = 3 * k
                            print(
                                f"  {conv.name:14s} "
                                f"P_DC={hybrid_x[base]:.9f} P_AC={hybrid_x[base + 1]:.9f} Q_AC={hybrid_x[base + 2]:.9f}"
                            )
            for fname, fest in self.fluid_estimators.items():
                f_sl = getattr(self, "fluid_state_slices", {}).get(fname)
                if f_sl is not None and f_sl.stop <= x_arr.size:
                    fx = x_arr[f_sl]
                    print(f"Estimated {fname} subsystem state (first {min(limit, fx.size)}/{fx.size}):")
                    labels = getattr(fest, "state_labels", None) or []
                    for idx_s in range(min(limit, fx.size)):
                        lbl = labels[idx_s] if idx_s < len(labels) else f"x[{idx_s}]"
                        print(f"  {lbl:24s} = {float(fx[idx_s]):.9f}")
            c_sl = getattr(self, "multi_energy_coupling_state_slice", slice(0, 0))
            if c_sl.stop > c_sl.start and c_sl.stop <= x_arr.size:
                cx = x_arr[c_sl]
                print(f"Estimated coupling states ({cx.size}):")
                for idx_c in range(min(limit, cx.size)):
                    print(f"  coupling_state[{idx_c}] = {float(cx[idx_c]):.9f}")
            return
        delegate = self._delegate()
        if delegate is not None:
            delegate.print_state(x_arr, limit=limit)
            return
        ac_x, dc_x, hybrid_x = self._split_state(x_arr)
        if self._ac_sub_estimator is not None:
            print("Estimated AC subsystem state:")
            self._ac_sub_estimator.print_state(ac_x, limit=limit)
        if self._dc_sub_estimator is not None:
            print("Estimated DC subsystem state:")
            self._dc_sub_estimator.print_state(dc_x, limit=limit)
        if self.dcac_converters:
            print("Estimated DCAC converter states:")
            for k, conv in enumerate(self.dcac_converters[:limit]):
                base = 3 * k
                print(
                    f"  {conv.name:14s} "
                    f"P_DC={hybrid_x[base]:.9f} P_AC={hybrid_x[base + 1]:.9f} Q_AC={hybrid_x[base + 2]:.9f}"
                )
