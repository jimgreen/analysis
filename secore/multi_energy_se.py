"""多能耦合状态估计 Mixin 引擎（电-气-热-水-蒸汽全能域联合状态估计与坏数据辨识）。"""
from __future__ import annotations

import os
import sys
import zlib
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import (
    coo_matrix,
    csc_matrix,
    csr_matrix,
    diags,
)
from scipy.sparse.linalg import spsolve
try:
    from scipy.sparse import _sparsetools as _sp_tools
except Exception:
    _sp_tools = None


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scipy.sparse import hstack as sp_hstack, vstack as sp_vstack

from algorithm_parameters import (
    resolve_adaptive_bad_data_caps,
    resolve_bad_data_limits,
    resolve_severe_bad_data_burst_caps,
)
from model.multi_energy_model import (
    electric_heat_balance_residual,
    gas_electric_balance_residual,
    gas_electric_dependent_value,
    gas_heat_balance_residual,
    hydrogen_electric_balance_residual,
    hydrogen_electric_dependent_value,
    steam_electric_balance_residual,
    steam_electric_dependent_value,
    water_electric_balance_residual,
    water_electric_dependent_value,
)
from model.ac_array_model import (
    GEN_COLS as AC_GEN_COLS,
    LOAD_COLS as AC_LOAD_COLS,
)
from model.dc_array_model import (
    BUS_COLS as DC_BUS_COLS,
    CTRL_I as DC_CTRL_I,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
)
from model.meas_type import (
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACPowerBalance,
    DEVICE_TYPE_DCACConverter,
    DEVICE_TYPE_DCDCConverter,
    DEVICE_TYPE_DCGenerator,
    DEVICE_TYPE_DCLoad,
    DEVICE_TYPE_DCPowerBalance,
    DEVICE_TYPE_CODES,
    DEVICE_TYPE_NAMES,
    MEAS_TYPE_FLOW_BALANCE,
    MEAS_TYPE_PIPE_LAW,
    MEAS_TYPE_REG_LAW,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_P_LOSS_BALANCE,
    MEAS_TYPE_CODES,
    MEAS_TYPE_NAMES,
)
from model.meas_model import (
    CONVERGENCE_MODE_NONE,
    CONVERGENCE_MODE_STRICT,
    BadDataItem,
    EstimateResult,
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    MEAS_STATUS_REMOVED,
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    Measurement,
    MeasurementList,
    MeasurementTable,
    ObservabilityResult,
    enrich_observability_transparency,
    worst_convergence_mode,
    TableBackedMeasurementList,
    measurement_from_table_row,
    populate_bad_data_device_names,
    measurement_table_bad_data_protected_mask,
    measurement_table_from_measurements,
    measurement_table_status_code,
    print_iteration as _print_iteration,
    print_iteration_header as _print_iteration_header,
)
from secore.gas_se import GasStateEstimator
from secore.heat_se import HeatStateEstimator
from secore.hydro_se import HydroStateEstimator
from secore.meas_prefilter import (
    ensure_prefilter_reason_array,
    prefilter_multi_energy_coupling_measurements,
)
from secore.steam_se import SteamStateEstimator
from secore.water_se import WaterStateEstimator
try:
    from secore.native_kernels import (
        aat_diag_and_non_constraint_diag_native as NATIVE_AAT_DIAG_PAIR,
        is_native_kernels_available as IS_NATIVE_KERNELS_AVAILABLE,
        me_domain_consistent_damp_diag_native as NATIVE_ME_DAMP_DIAG,
    )
except Exception:
    NATIVE_AAT_DIAG_PAIR = None
    IS_NATIVE_KERNELS_AVAILABLE = lambda: False  # noqa: E731
    NATIVE_ME_DAMP_DIAG = None
from secore.se_array_plan import (
    concat_many_measurement_tables,
    concat_measurement_tables,
    measurement_table_take,
)
from secore.se_bdr_engine import (
    build_bucketed_cauchy_secant_weights,
    build_fluid_physical_group_ids,
    detect_converged_residual_anomaly,
    extract_bound_factor,
    restore_electric_bdr_runtime,
    run_fast_bdr_screen_stage,
    run_general_hetero_dominance_gnc_screen,
    run_transactional_post_bdr_re_inclusion,
    snapshot_electric_bdr_runtime,
    try_scaled_woodbury_tail_warm_start,
)
from secore.se_math import (
    AndersonAccelerator,
    NielsenTrustRegionController,
    projected_box_kkt_residual,
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    NormalEquationSolver,
    SEScaleProfile,
    sparse_col_sq_sum,
    sparse_row_sq_sum,
    _normal_equation_structural_pattern,
    build_canonical_csc_fast,
    build_canonical_csr_fast,
    build_converter_current_curvature_columns,
    build_normal_equations,
    fast_csc_hstack_many,
    fast_csc_hstack_pair,
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    compute_active_column_degrees,
    compute_robust_outlier_norm_floor,
    compute_schweppe_gm_weights,
    decorrelate_bad_data_candidates_one_step,
    filter_batch_preserving_column_coverage,
    filter_batch_preserving_structural_rank,
    is_sparse_matrix,
    matrix_is_empty,
    bound_infeasibility_certificate_rows,
    observability_rank_details,
    partition_single_degree_critical_rows,
    robust_half_normal_scale,
    run_equilibrated_alm_manifold_projection,
    select_dominant_critical_outliers_for_reanchor,
    bdr_unconv_guard_enabled,
    bdr_defer_unconv_enabled,
    new_bdr_scale_memory,
    select_independent_bad_data_batch,
    solve_box_pinned_normal_equations,
    sparse_structural_rank,
    unanchored_angle_state_indices,
    obj_id_key,
    tag_aat_operand_version,
    warn_suppressed_exception,
)
from secore.se_wls_solver import (
    SolveFactorSnapshot,
    clamp_favorable_lm_drop,
    make_factor_snapshot,
    resolve_estimator_pseudo_quota_max,
    try_anderson_extrapolation_step,
)
from secore.se_result import (
    SEResult,
    build_seresult_full_from_table,
    build_seresult_summary_from_table,
    normalize_seresult_result_mode,
)
from secore.state_metadata import state_meta_at
from secore.hybrid_electric_se import _measurement_table_from_measurements


def _me_sanitize_guard_enabled() -> bool:
    """多能 BDR 试探温启动净化守卫开关（环境变量 ``SE_ME_SANITIZE_GUARD``，缺省开启，``0`` 关闭）。"""
    return os.environ.get("SE_ME_SANITIZE_GUARD", "1").strip() != "0"


def _prefer_raw_warm_start(j_raw: float, j_sanitized: float, ratio: float = 2.0) -> bool:
    """判断是否应弃用净化后的温启动点而改用原始点。

    删除量测只会使 WLS 最优目标不增，试探失败若与所删子集无关，往往源于温启动点被破坏：
    净化（复位极端电压/流体真空坑节点）若使试探行加权目标恶化超过 ``ratio`` 倍，说明复位打破了已建立的
    紧零注入平衡，试探会在限步内无法恢复并被误拒，此时应采用原始点。
    """
    if not np.isfinite(j_raw):
        return False
    return (not np.isfinite(j_sanitized)) or (j_sanitized > float(ratio) * j_raw)

@dataclass
class MultiEnergySEResult:
    electric: Optional[SEResult] = None
    fluids: Dict[str, SEResult] = field(default_factory=dict)
    fluid_estimators: Dict[str, object] = field(default_factory=dict)
    couplings: List[object] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    converged: bool = False
    observable: bool = False
    pseudo_quota_exceeded: bool = False

    @property
    def bad_data_count(self) -> int:
        if self.electric is not None:
            el_cnt = len(getattr(self.electric, "bad_data", ()))
        else:
            el_cnt = int(getattr(self, "_electric_bad_data_count", 0))
        cpl_cnt = int(getattr(self, "_coupling_bad_data_count", 0))
        return (
            el_cnt
            + cpl_cnt
            + sum(len(getattr(estimator, "bad_data", ())) for estimator in self.fluid_estimators.values())
        )

    @property
    def removed_bad_data_count(self) -> int:
        return int(getattr(self, "_removed_bad_data_count", 0))

    @property
    def convergence_mode(self) -> str:
        """全系统收敛质量分级：未收敛为 ``none``，否则取电气与各流体子结果分级的最差者。"""
        if not bool(self.converged):
            return CONVERGENCE_MODE_NONE
        modes = []
        if self.electric is not None:
            modes.append(getattr(getattr(self.electric, "statistics", None), "convergence_mode", ""))
        for sr in self.fluids.values():
            modes.append(getattr(getattr(sr, "statistics", None), "convergence_mode", ""))
        return worst_convergence_mode(modes)


@dataclass(frozen=True)
class _MultiEnergySEEndpoint:
    provider: str
    row: int
    domain: str
    device_type: str
    device_idx: int
    device_type_code: int
    meas_type_code: int
    device_pos: int


@dataclass(frozen=True)
class _MultiEnergySECouplingPlan:
    coupling: object
    t1: _MultiEnergySEEndpoint
    t2: _MultiEnergySEEndpoint
    t1_scale: float
    t2_scale: float
    normalization: float
    measurement_row: int
    control_col: int = -1
    prior_measurement_row: int = -1
    prior_state_col: int = -1
    controlled_prior_measurement_row: int = -1
    controlled_prior_state_col: int = -1
    electric_heat: bool = False
    gas_heat: bool = False
    hydrogen_electric: bool = False
    gas_electric: bool = False
    steam_electric: bool = False
    water_electric: bool = False
    controlled: Optional[_MultiEnergySEEndpoint] = None
    dependent: Optional[_MultiEnergySEEndpoint] = None
    electric: Optional[_MultiEnergySEEndpoint] = None
    gas: Optional[_MultiEnergySEEndpoint] = None
    heat_flow: Optional[_MultiEnergySEEndpoint] = None
    heat_temperature: Optional[_MultiEnergySEEndpoint] = None
    controlled_setpoint: float = 0.0
    controlled_measurement_rows: Tuple[int, ...] = ()
    dependent_measurement_rows: Tuple[int, ...] = ()
    heat_supply_measurement_rows: Tuple[int, ...] = ()
    heat_power_measurement_rows: Tuple[int, ...] = ()
    electric_setpoint: float = 0.0
    gas_setpoint: float = 0.0
    return_temperature_col: int = -1
    supply_temperature_set: float = 0.0
    heat_capacity: float = 1.0
    power_scale: float = 1.0
    steam_enthalpy_col: int = -1
    condensate_enthalpy: float = 0.0
    controlled_has_state: bool = False
    t1_dir_sign: float = 1.0
    t2_dir_sign: float = 1.0
    dependent_setpoint: float = 0.0



class MultiEnergyEstimatorMixin:
    """多能耦合状态估计与坏数据辨识核心 Mixin（由 HybridStateEstimator 继承组合）。"""
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    CERT_PSEUDO_PRIOR = True
    _ac_sub_estimator = None
    _active_fluid_phys_states = None
    _bdr_bucket_scale_memory = None
    _bdr_iter_accum = None
    _bdr_shared_aat_holder = None
    _bdr_shared_pin_solver_cache = None
    _bdr_update_scale_memory = False
    _dc_sub_estimator = None
    _empty_csr_by_width = None
    _fluid_only = False
    _in_me_ac_ghost_escape = False
    _in_me_decoupled_escape = False
    _initial_observability_cache = None
    _me_active_z_rows_cache = None
    _me_fluid_bounds_cache = None
    _last_adaptive_bad_groups = None
    _last_adaptive_bad_threshold = None
    _last_decoupled_thermal_bad_rows = None
    _last_estimate_aat_runtime = None
    _last_estimate_cholmod_factor = None
    _last_estimate_linear_factor = None
    _last_factor_snapshot = None
    _last_leverage_cache = None
    _last_me_bdr_secant_cache = None
    _last_me_critical_mask = None
    _me_coupling_jac_csr_cache = None
    _me_jac_coupling_static_cache = None
    _me_local_block_csr_cache = None
    _me_last_endpoint_val_cache = None
    _me_fluid_endpoint_plan_cache = None
    _me_el_ep_direct_cache = None
    _multi_energy_coupling_prefilter_dropped = ()
    _multi_energy_coupling_temp_bounds = (-40.0, 280.0)
    _multi_energy_electric_endpoint_plan = None
    _multi_energy_endpoint_measurements = None
    _multi_energy_fluid_compressible_potential_cols = None
    _multi_energy_fluid_hyd_col_mask = None
    _multi_energy_internal_pseudo_ids = None
    _multi_energy_measurement_table = None
    _multi_energy_reanchored_pseudo_ids = None
    _multi_energy_tbal_global_mask = None
    _raw_input_max_idx = 0
    _source_measurement_table = None
    dc_state_slice = None
    electric_estimate_result = None
    matrix_dump_dir = None
    multi_energy = None
    multi_energy_estimate_result = None
    multi_energy_observability_result = None
    observability_result = None
    params = None
    profile_enabled = False
    pseudo_measurement_weight_pq = 0.01

    def _prepare_fluid_estimators(self) -> None:
        if self.fluid_estimators or not self.multi_energy.fluid_networks:
            return
        # Reuse the already parsed table-backed source.  The array parser keeps
        # a compact device-name dictionary, so fluid estimators can materialize
        # only their rows without a second file read or a second full object
        # parse.  This is per-estimator data, not a process-wide file cache.
        source_table = self._source_measurement_table
        if source_table is None:
            source_table = getattr(getattr(self, "measurements", None), "table", None)
        if source_table is None:
            _, source = self._prepare_measurement_source()
            source_table = source.table
        estimator_types = {
            "heat": HeatStateEstimator,
            "gas": GasStateEstimator,
            "hydro": HydroStateEstimator,
            "steam": SteamStateEstimator,
            "water": WaterStateEstimator,
        }
        can_slice_table_fast = (
            source_table is not None
            and getattr(source_table, "device_type_code", None) is not None
            and getattr(source_table, "meas_type_code", None) is not None
            and getattr(source_table, "device_name_id", None) is not None
            and getattr(source_table, "device_names", None) is not None
            and int(np.asarray(source_table.device_type_code).size) == int(source_table.idx.size)
        )
        all_measurements = None
        if not can_slice_table_fast:
            all_measurements = [
                measurement_from_table_row(source_table, row)
                for row in range(int(source_table.idx.size))
            ]
        else:
            src_dt_arr = np.asarray(source_table.device_type_code, dtype=np.int16)
        for name, network in self.multi_energy.fluid_networks.items():
            prefix = network.prefix
            if can_slice_table_fast:
                dom_dt_codes = [
                    int(code)
                    for dt_name, code in DEVICE_TYPE_CODES.items()
                    if dt_name.startswith(prefix) or (network.thermal and dt_name == "HeatExchanger")
                ]
                sub_rows = np.flatnonzero(np.isin(src_dt_arr, np.asarray(dom_dt_codes, dtype=np.int16)))
                if np.any(src_dt_arr == 0) and int(np.asarray(source_table.device_type).size) == int(source_table.idx.size):
                    dt_str_arr = np.asarray(source_table.device_type, dtype=object)
                    extra_zero = np.flatnonzero(
                        (src_dt_arr == 0)
                        & np.fromiter(
                            (str(s).startswith(prefix) or (network.thermal and str(s) == "HeatExchanger") for s in dt_str_arr.tolist()),
                            dtype=bool,
                            count=int(dt_str_arr.size),
                        )
                    )
                    if extra_zero.size:
                        sub_rows = np.union1d(sub_rows, extra_zero)
                sub_table = measurement_table_take(source_table, sub_rows)
                sub_table.device_names = np.asarray(source_table.device_names, dtype=object).copy()
                measurements = TableBackedMeasurementList(sub_table, normalized=False)
            else:
                measurements = [
                    measurement
                    for measurement in all_measurements
                    if str(measurement.device_type).startswith(prefix)
                    or (network.thermal and str(measurement.device_type) == "HeatExchanger")
                ]
            estimator = estimator_types[name](
                network,
                measurements=measurements,
                parameters=self.params,
                flat_start=self.flat_start,
                tol=self.tol,
                max_iter=self.max_iter,
                verbose=False,
                profile=bool(self.profile_enabled),
                matrix_dump_dir=(
                    None
                    if self.matrix_dump_dir is None
                    else Path(self.matrix_dump_dir) / name
                ),
            )
            # 多能联合求解直接继承流体子估计器的混合列式（无源流量状态 q + PIPE_LAW 本构行），
            # 通过 base_supply_temperature 热力列边界与约束感知阻尼实现联合线性流量平衡精确闭合
            estimator.prepare()
            self.fluid_estimators[name] = estimator

    def _add_multi_energy_warning(self, message: str) -> None:
        if message not in self.multi_energy.warnings:
            self.multi_energy.warnings.append(message)

    def _electric_endpoint_measurement(self, terminal) -> Tuple[Optional[Measurement], str]:
        domain = str(terminal.domain)
        device_type = str(terminal.device_type)
        is_load = device_type.endswith("Load")
        is_source = device_type.endswith(("Generator", "Unit", "Source"))
        if domain not in {"ac", "dc"} or (not is_load and not is_source):
            return None, f"unsupported electric endpoint type {device_type}"

        ppc = getattr(self.network, "ppc", {}) or {}
        side_ppc = ppc.get(domain)
        if not isinstance(side_ppc, dict):
            return None, f"{domain} endpoint has no active estimator block"
        if domain == "ac":
            estimator = self._ac_sub_estimator
            table_key = "load" if is_load else "gen"
            columns = AC_LOAD_COLS if is_load else AC_GEN_COLS
            device_type_code = DEVICE_TYPE_ACLoad if is_load else DEVICE_TYPE_ACGenerator
            meas_type = "P_LOAD" if is_load else "P_GEN"
            meas_type_code = MEAS_TYPE_P_LOAD if is_load else MEAS_TYPE_P_GEN
        else:
            estimator = self._dc_sub_estimator
            table_key = "load" if is_load else "gen"
            columns = DC_LOAD_COLS if is_load else DC_GEN_COLS
            device_type_code = DEVICE_TYPE_DCLoad if is_load else DEVICE_TYPE_DCGenerator
            meas_type = "P_LOAD" if is_load else "P_GEN"
            meas_type_code = MEAS_TYPE_P_LOAD if is_load else MEAS_TYPE_P_GEN
        if estimator is None:
            return None, f"{domain} endpoint has no active state estimator"

        table = np.asarray(side_ppc.get(table_key, ()), dtype=np.float64)
        if table.ndim != 2 or table.size == 0:
            return None, f"missing {device_type} idx={int(terminal.device_idx)}"
        rows = np.flatnonzero(
            table[:, columns["idx"]].astype(np.int64, copy=False)
            == int(terminal.device_idx)
        )
        if rows.size == 0:
            return None, f"missing {device_type} idx={int(terminal.device_idx)}"
        table_row = int(rows[0])
        run_stat_col = columns.get("run_stat")
        if run_stat_col is not None and int(table[table_row, run_stat_col]) != 1:
            return None, f"inactive {device_type} idx={int(terminal.device_idx)}"

        if domain == "ac":
            positions = estimator._plan_pos_for_ppc_rows(
                device_type_code,
                np.asarray([table_row], dtype=np.int64),
                table.shape[0],
            )
            device_pos = int(positions[0]) if positions.size else -1
        else:
            active_rows = np.asarray(
                estimator._load_rows if is_load else estimator._generator_rows,
                dtype=np.int64,
            )
            positions = np.flatnonzero(active_rows == table_row)
            device_pos = int(positions[0]) if positions.size else -1
        if device_pos < 0:
            return None, f"{device_type} idx={int(terminal.device_idx)} is outside the live topology"

        measurement = Measurement(
            0,
            f"coupling_endpoint_{domain}_{device_type_code}_{device_pos}",
            "ACLoad" if domain == "ac" and is_load else
            "ACGenerator" if domain == "ac" else
            "DCLoad" if is_load else "DCGenerator",
            "",
            meas_type,
            1.0,
            True,
            0.0,
            status=MEAS_STATUS_PSEUDO,
            device_type_code=device_type_code,
            meas_type_code=meas_type_code,
            device_pos=device_pos,
        )
        return measurement, ""

    _FLUID_DEVICE_TYPE_ALIASES = {
        "HeatSource2": "HeatSource",
        "HeatLoad2": "HeatLoad",
        "HeatStorage2": "HeatStorage",
    }

    @classmethod
    def _normalize_fluid_device_type(cls, device_type: str) -> str:
        dt = str(device_type)
        return cls._FLUID_DEVICE_TYPE_ALIASES.get(dt, dt)

    def _fluid_endpoint_measurement(self, terminal) -> Tuple[Optional[Measurement], str]:
        domain = str(terminal.domain)
        estimator = self.fluid_estimators.get(domain)
        if estimator is None:
            return None, f"{domain} endpoint has no active state estimator"
        device_type = self._normalize_fluid_device_type(terminal.device_type)
        is_load = device_type.endswith("Load")
        is_storage = device_type.endswith("Storage")
        is_source = device_type.endswith(("Source", "Unit", "Generator")) or is_storage
        is_edge_ctrl = device_type.endswith(("Pump", "Compressor", "PressureReducer"))
        if not is_load and not is_source and not is_edge_ctrl:
            return None, f"unsupported fluid endpoint type {device_type}"
        if is_load:
            positions = [
                pos
                for pos, device in enumerate(estimator.network.loads)
                if int(device.idx) == int(terminal.device_idx)
            ]
        elif is_edge_ctrl:
            target_edge_kind = (
                "pump"
                if device_type.endswith("Pump")
                else ("pressure_reducer" if device_type.endswith("PressureReducer") else "compressor")
            )
            positions = [
                pos
                for pos, edge in enumerate(estimator.network.edges)
                if str(getattr(edge, "kind", "")) == target_edge_kind
                and int(edge.idx) == int(terminal.device_idx)
            ]
        else:
            positions = [
                pos
                for pos, device in enumerate(estimator.network.sources)
                if bool(estimator.network.source_is_storage[pos]) == is_storage
                and int(device.idx) == int(terminal.device_idx)
            ]
        if not positions:
            return None, f"missing {device_type} idx={int(terminal.device_idx)}"
        device_pos = int(positions[0])
        if is_load:
            runtime_device_type = f"{estimator.network.prefix}Load"
        elif is_edge_ctrl:
            runtime_device_type = estimator._controller_device_type()
        elif is_storage:
            runtime_device_type = f"{estimator.network.prefix}Storage"
        else:
            runtime_device_type = f"{estimator.network.prefix}Source"
        measurement = Measurement(
            0,
            f"coupling_endpoint_{domain}_{device_pos}",
            runtime_device_type,
            "",
            "FLOW",
            1.0,
            True,
            0.0,
            status=MEAS_STATUS_PSEUDO,
            device_type_code=int(DEVICE_TYPE_CODES.get(runtime_device_type, 0)),
            meas_type_code=int(MEAS_TYPE_CODES.get("FLOW", 0)),
            device_pos=device_pos,
        )
        return measurement, ""

    def _heat_source_temperature_measurement(
        self,
        terminal,
    ) -> Tuple[Optional[Measurement], str]:
        norm_dt = self._normalize_fluid_device_type(terminal.device_type)
        if str(terminal.domain) != "heat" or not norm_dt.endswith(
            ("Source", "Storage")
        ):
            return None, "electric heating requires a HeatSource or HeatStorage endpoint"
        flow_measurement, reason = self._fluid_endpoint_measurement(terminal)
        if flow_measurement is None:
            return None, reason
        measurement = Measurement(
            0,
            f"coupling_endpoint_heat_temperature_{int(flow_measurement.device_pos)}",
            str(flow_measurement.device_type),
            "",
            "T_SUPPLY",
            1.0,
            True,
            0.0,
            status=MEAS_STATUS_PSEUDO,
            device_type_code=int(flow_measurement.device_type_code),
            meas_type_code=int(MEAS_TYPE_CODES.get("T_SUPPLY", 0)),
            device_pos=int(flow_measurement.device_pos),
        )
        return measurement, ""

    def _resolve_multi_energy_se_endpoint(self, terminal) -> Tuple[Optional[Measurement], str]:
        if str(terminal.domain) in {"ac", "dc"}:
            return self._electric_endpoint_measurement(terminal)
        return self._fluid_endpoint_measurement(terminal)

    def _multi_energy_terminal_setpoint(self, terminal) -> float:
        domain = str(terminal.domain)
        device_type = self._normalize_fluid_device_type(terminal.device_type)
        is_load = device_type.endswith("Load")
        is_storage = device_type.endswith("Storage")
        if domain in {"ac", "dc"}:
            side_ppc = (getattr(self.network, "ppc", {}) or {}).get(domain, {})
            table_key = "load" if is_load else "gen"
            columns = (
                AC_LOAD_COLS if domain == "ac" and is_load else
                AC_GEN_COLS if domain == "ac" else
                DC_LOAD_COLS if is_load else DC_GEN_COLS
            )
            table = np.asarray(side_ppc.get(table_key, ()), dtype=np.float64)
            if table.ndim != 2 or table.size == 0:
                raise ValueError(f"missing {device_type} idx={int(terminal.device_idx)}")
            rows = np.flatnonzero(
                table[:, columns["idx"]].astype(np.int64, copy=False)
                == int(terminal.device_idx)
            )
            if rows.size == 0:
                raise ValueError(f"missing {device_type} idx={int(terminal.device_idx)}")
            row_idx = int(rows[0])
            if is_load:
                pbase_val = float(table[row_idx, columns["pbase"]])
                zip_sum = (
                    float(table[row_idx, columns["pv0"]])
                    + float(table[row_idx, columns["pv1"]])
                    + float(table[row_idx, columns["pv2"]])
                )
                if np.isfinite(zip_sum) and abs(zip_sum) > 1.0e-12:
                    return pbase_val * zip_sum
                return pbase_val
            if domain == "dc" and "control_type" in columns and "i_set" in columns:
                if int(table[row_idx, columns["control_type"]]) == DC_CTRL_I:
                    v_init = 1.0
                    dc_bus_tbl = np.asarray(side_ppc.get("bus", ()), dtype=np.float64)
                    node_col = columns.get("node")
                    if (
                        node_col is not None
                        and dc_bus_tbl.ndim == 2
                        and dc_bus_tbl.size > 0
                        and "idx" in DC_BUS_COLS
                        and "voltage" in DC_BUS_COLS
                    ):
                        node_id_dc = int(table[row_idx, node_col])
                        b_rows = np.flatnonzero(dc_bus_tbl[:, DC_BUS_COLS["idx"]].astype(np.int64, copy=False) == node_id_dc)
                        if b_rows.size > 0:
                            v_cand = float(dc_bus_tbl[int(b_rows[0]), DC_BUS_COLS["voltage"]])
                            if np.isfinite(v_cand) and v_cand > 0.0:
                                v_init = v_cand
                    return float(table[row_idx, columns["i_set"]]) * v_init
            return float(table[row_idx, columns["p_set"]])

        estimator = self.fluid_estimators[domain]
        network = estimator.network
        if is_load:
            positions = [
                pos
                for pos, device in enumerate(network.loads)
                if int(device.idx) == int(terminal.device_idx)
            ]
            if not positions:
                raise ValueError(f"missing {device_type} idx={int(terminal.device_idx)}")
            return float(network.load_flow_set[int(positions[0])])
        if device_type.endswith(("Pump", "Compressor", "PressureReducer")):
            target_edge_kind = (
                "pump"
                if device_type.endswith("Pump")
                else ("pressure_reducer" if device_type.endswith("PressureReducer") else "compressor")
            )
            positions = [
                pos
                for pos, edge in enumerate(network.edges)
                if str(getattr(edge, "kind", "")) == target_edge_kind
                and int(edge.idx) == int(terminal.device_idx)
            ]
            if not positions:
                raise ValueError(f"missing {device_type} idx={int(terminal.device_idx)}")
            return float(network.edge_flow_set[int(positions[0])])
        positions = [
            pos
            for pos, device in enumerate(network.sources)
            if bool(network.source_is_storage[pos]) == is_storage
            and int(device.idx) == int(terminal.device_idx)
        ]
        if not positions:
            raise ValueError(f"missing {device_type} idx={int(terminal.device_idx)}")
        return float(network.source_flow_set[int(positions[0])])

    def _multi_energy_endpoint_measurement_rows(
        self,
        endpoint: _MultiEnergySEEndpoint,
        meas_type_code: Optional[int] = None,
    ) -> Tuple[int, ...]:
        if endpoint.provider == "electric":
            measurements = self.active_measurements
            measurement_slice = self.electric_measurement_slice
        else:
            measurements = self.fluid_estimators[endpoint.provider].active_measurements
            measurement_slice = self.fluid_measurement_slices[endpoint.provider]
        table = getattr(measurements, "table", None)
        if table is None or getattr(table, "device_pos", None) is None:
            target_mt = endpoint.meas_type_code if meas_type_code is None else int(meas_type_code)
            matched_rows = [
                int(measurement_slice.start + i)
                for i, m in enumerate(measurements)
                if int(getattr(m, "device_type_code", -1)) == int(endpoint.device_type_code)
                and int(getattr(m, "meas_type_code", -1)) == int(target_mt)
                and int(getattr(m, "device_pos", -1)) == int(endpoint.device_pos)
            ]
            return tuple(matched_rows)
        mask = (
            (np.asarray(table.device_type_code, dtype=np.int64) == endpoint.device_type_code)
            & (
                np.asarray(table.meas_type_code, dtype=np.int64)
                == (
                    endpoint.meas_type_code
                    if meas_type_code is None
                    else int(meas_type_code)
                )
            )
            & (np.asarray(table.device_pos, dtype=np.int64) == endpoint.device_pos)
        )
        return tuple(
            (measurement_slice.start + np.flatnonzero(mask)).astype(np.int64).tolist()
        )

    def _multi_energy_measured_state_prior_value(
        self,
        state_col: int,
        fallback: float,
    ) -> float:
        """Return a direct electric-state measurement without using device names."""
        state_col = int(state_col)
        if not self.electric_state_slice.start <= state_col < self.electric_state_slice.stop:
            return float(fallback)
        meta = state_meta_at(
            self.state_meta,
            state_col - self.electric_state_slice.start,
        )
        if meta is None:
            return float(fallback)
        device_type_code = int(getattr(meta, "device_type_code", -1))
        device_pos = int(getattr(meta, "device_pos", -1))
        meas_type_code = int(getattr(meta, "meas_type_code", -1))
        if min(device_type_code, device_pos, meas_type_code) < 0:
            return float(fallback)

        table = self.active_measurements.table
        table_meas_type = getattr(table, "meas_type_code", None)
        table_device_pos = getattr(table, "device_pos", None)
        if table_meas_type is None or table_device_pos is None:
            return float(fallback)
        mask = (
            np.asarray(table.valid, dtype=bool)
            & (np.asarray(table.device_type_code, dtype=np.int64) == device_type_code)
            & (np.asarray(table_device_pos, dtype=np.int64) == device_pos)
            & (np.asarray(table_meas_type, dtype=np.int64) == meas_type_code)
            & np.isfinite(np.asarray(table.value, dtype=np.float64))
        )
        rows = np.flatnonzero(mask)
        if rows.size == 0:
            return float(fallback)
        best_row = int(rows[np.argmax(np.asarray(table.weight, dtype=np.float64)[rows])])
        return float(table.value[best_row])

    def _prepare_multi_energy_se_layout(self) -> None:
        if self._multi_energy_se_layout_ready or not self.fluid_estimators:
            return

        for estimator in self.fluid_estimators.values():
            estimator.analyze_observability(add_pseudo=True)

        self.electric_state_count = 0 if self._fluid_only else int(self.n_state)
        self.electric_state_slice = slice(0, self.electric_state_count)
        state_offset = self.electric_state_count
        self.fluid_state_slices: Dict[str, slice] = {}
        for name, estimator in self.fluid_estimators.items():
            self.fluid_state_slices[name] = slice(
                state_offset,
                state_offset + int(estimator.state_count),
            )
            state_offset += int(estimator.state_count)
        self.multi_energy_state_count = state_offset

        self.electric_measurement_count = 0 if self._fluid_only else len(self.active_measurements)
        self.electric_measurement_slice = slice(0, self.electric_measurement_count)
        measurement_offset = self.electric_measurement_count
        self.fluid_measurement_slices: Dict[str, slice] = {}
        for name, estimator in self.fluid_estimators.items():
            count = len(estimator.active_measurements)
            self.fluid_measurement_slices[name] = slice(
                measurement_offset,
                measurement_offset + count,
            )
            measurement_offset += count

        endpoint_measurements: Dict[str, MeasurementList] = {
            "electric": MeasurementList()
        }
        endpoint_measurements.update(
            {name: MeasurementList() for name in self.fluid_estimators}
        )
        endpoint_cache: Dict[Tuple[str, str, int, str], _MultiEnergySEEndpoint] = {}

        def register(
            terminal,
            endpoint_kind: str = "flow",
        ) -> Tuple[Optional[_MultiEnergySEEndpoint], str]:
            key = (
                str(terminal.domain),
                str(terminal.device_type),
                int(terminal.device_idx),
                str(endpoint_kind),
            )
            cached = endpoint_cache.get(key)
            if cached is not None:
                return cached, ""
            measurement, reason = (
                self._heat_source_temperature_measurement(terminal)
                if endpoint_kind == "temperature"
                else self._resolve_multi_energy_se_endpoint(terminal)
            )
            if measurement is None:
                return None, reason
            provider = "electric" if str(terminal.domain) in {"ac", "dc"} else str(terminal.domain)
            rows = endpoint_measurements[provider]
            endpoint = _MultiEnergySEEndpoint(
                provider=provider,
                row=len(rows),
                domain=str(terminal.domain),
                device_type=str(terminal.device_type),
                device_idx=int(terminal.device_idx),
                device_type_code=int(measurement.device_type_code),
                meas_type_code=int(measurement.meas_type_code),
                device_pos=int(measurement.device_pos),
            )
            rows.append(measurement)
            endpoint_cache[key] = endpoint
            return endpoint, ""

        pending = []
        for coupling in self.multi_energy.couplings:
            if not coupling.active or not coupling.supports_energy_balance:
                continue
            electric_scale = float(getattr(self.network, "p_base_kW", self.p_base_kW))
            if coupling.is_electric_heat_control or coupling.is_gas_heat_control:
                is_eh = bool(coupling.is_electric_heat_control)
                coeff_chk = coupling.e2h_coeff if is_eh else coupling.g2h_coeff
                try:
                    coeff_val = float(coeff_chk)
                except (TypeError, ValueError):
                    coeff_val = float("nan")
                if not (np.isfinite(coeff_val) and coeff_val > 0.0):
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: invalid {'e2h_coeff' if is_eh else 'g2h_coeff'}={coeff_chk}"
                    )
                    continue
                src_terminal = coupling.electric_terminal if is_eh else coupling.gas_terminal
                heat_terminal = coupling.heat_terminal
                if src_terminal is None or heat_terminal is None:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: missing {'electric' if is_eh else 'gas'} or heat endpoint"
                    )
                    continue
                src_ep, reason = register(src_terminal)
                if src_ep is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                heat_flow, reason = register(heat_terminal)
                if heat_flow is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                heat_temperature, reason = register(heat_terminal, "temperature")
                if heat_temperature is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                heat_estimator = self.fluid_estimators["heat"]
                heat_network = heat_estimator.network
                source_pos = int(heat_flow.device_pos)
                supply_node = int(heat_network.source_supply_node_pos[source_pos])
                # 仅当该供水节点为纯源端单热源节点（无多热源共点、无上游混流管道、无换热器出口注入，节点度 <= 1）时，
                # 热源出口温度严格等于节点混合供温；混流节点保持独立耦合出口温度列
                _ht_deg_supply = int(
                    np.count_nonzero(np.asarray(heat_network.edge_i, dtype=np.int64) == supply_node)
                    + np.count_nonzero(np.asarray(heat_network.edge_j, dtype=np.int64) == supply_node)
                )
                _exch_sec_s = getattr(heat_network, "exchanger_secondary_supply", None)
                _exch_pri_r = getattr(heat_network, "exchanger_primary_return", None)
                _ht_exch_out_supply = (
                    (int(np.count_nonzero(np.asarray(_exch_sec_s, dtype=np.int64) == supply_node)) if _exch_sec_s is not None and len(_exch_sec_s) > 0 else 0)
                    + (int(np.count_nonzero(np.asarray(_exch_pri_r, dtype=np.int64) == supply_node)) if _exch_pri_r is not None and len(_exch_pri_r) > 0 else 0)
                )
                supply_node_single_source = (
                    int(
                        np.count_nonzero(
                            np.asarray(heat_network.source_supply_node_pos, dtype=np.int64) == supply_node
                        )
                    )
                    == 1
                    and _ht_deg_supply <= 1
                    and _ht_exch_out_supply == 0
                )
                return_node = int(heat_network.source_return_node_pos[source_pos])
                return_temperature_col = (
                    self.fluid_state_slices["heat"].start
                    + heat_estimator.base_temperature
                    + int(heat_network.return_temperature_state_by_node[return_node])
                )
                src_setpoint = float(self._multi_energy_terminal_setpoint(src_terminal))
                supply_temperature_set = float(
                    heat_network.source_supply_temperature_set[source_pos]
                )
                fixed_src_ctrl = (str(coupling.control_type or "").strip().upper() == ("P" if is_eh else "FLOW"))
                controlled = src_ep if fixed_src_ctrl else heat_temperature
                dependent = heat_temperature if fixed_src_ctrl else src_ep
                t1 = src_ep if coupling.t1 == src_terminal else heat_temperature
                t2 = heat_temperature if coupling.t2 == heat_terminal else src_ep
                pending.append(
                    SimpleNamespace(
                        coupling=coupling,
                        t1=t1,
                        t2=t2,
                        t1_scale=1.0,
                        t2_scale=1.0,
                        electric_heat=is_eh,
                        gas_heat=not is_eh,
                        hydrogen_electric=False,
                        gas_electric=False,
                        steam_electric=False,
                        water_electric=False,
                        controlled=controlled,
                        dependent=dependent,
                        electric=src_ep if is_eh else None,
                        gas=None if is_eh else src_ep,
                        heat_flow=heat_flow,
                        heat_temperature=heat_temperature,
                        electric_setpoint=src_setpoint if is_eh else 0.0,
                        gas_setpoint=0.0 if is_eh else src_setpoint,
                        supply_temperature_set=supply_temperature_set,
                        controlled_setpoint=src_setpoint if fixed_src_ctrl else supply_temperature_set,
                        dependent_setpoint=0.0,
                        return_temperature_col=return_temperature_col,
                        supply_node_single_source=supply_node_single_source,
                        heat_capacity=max(
                            float(heat_network.medium.heat_capacity),
                            1.0e-12,
                        ),
                        power_scale=electric_scale if is_eh else 1.0,
                        steam_enthalpy_col=-1,
                        condensate_enthalpy=0.0,
                    )
                )
                continue
            t1, reason = register(coupling.t1)
            if t1 is None:
                self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                continue
            t2, reason = register(coupling.t2)
            if t2 is None:
                self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                continue
            if (
                coupling.is_hydrogen_electric_control
                or coupling.is_gas_electric_control
                or coupling.is_steam_electric_control
                or coupling.is_water_electric_control
            ):
                controlled_terminal = coupling.controlled_terminal
                dependent_terminal = coupling.dependent_terminal
                controlled = t1 if coupling.t1 == controlled_terminal else t2
                dependent = t1 if coupling.t1 == dependent_terminal else t2
                controlled_setpoint = self._multi_energy_terminal_setpoint(
                    controlled_terminal
                )
                steam_enthalpy_col = -1
                condensate_enthalpy = 0.0
                try:
                    if coupling.is_hydrogen_electric_control:
                        dependent_setpoint = hydrogen_electric_dependent_value(
                            coupling,
                            controlled_setpoint,
                            electric_scale,
                        )
                    elif coupling.is_gas_electric_control:
                        dependent_setpoint = gas_electric_dependent_value(
                            coupling,
                            controlled_setpoint,
                            electric_scale,
                        )
                    elif coupling.is_water_electric_control:
                        dependent_setpoint = water_electric_dependent_value(
                            coupling,
                            controlled_setpoint,
                            electric_scale,
                        )
                    else:
                        steam_endpoint = t1 if t1.domain == "steam" else t2
                        steam_estimator = self.fluid_estimators["steam"]
                        steam_network = steam_estimator.network
                        device_pos = int(steam_endpoint.device_pos)
                        dt_st_norm = str(steam_endpoint.device_type or "").strip()
                        if dt_st_norm.endswith("Load"):
                            if not (0 <= device_pos < len(steam_network.load_supply_node_pos)):
                                raise ValueError(f"Steam load device_pos {device_pos} out of range")
                            steam_node = int(steam_network.load_supply_node_pos[device_pos])
                            condensate_enthalpy = float(
                                steam_network.load_condensate_enthalpy[device_pos]
                            )
                        elif (
                            dt_st_norm in steam_estimator._source_device_types()
                            or dt_st_norm in ("SteamUnit", "SteamGenerator", "SteamSource")
                            or dt_st_norm.endswith(("Source", "Unit", "Generator"))
                        ):
                            if not (0 <= device_pos < len(steam_network.source_supply_node_pos)):
                                raise ValueError(f"Steam source device_pos {device_pos} out of range")
                            steam_node = int(steam_network.source_supply_node_pos[device_pos])
                            condensate_enthalpy = float(
                                steam_network.medium.feedwater_enthalpy
                            )
                        else:
                            # 边控设备（如 PressureReducer / Valve / Pipe）取出口节点作为蒸汽比焓节点，防下标越界
                            if not (0 <= device_pos < len(steam_network.edge_j)):
                                raise ValueError(f"Steam edge device_pos {device_pos} out of range")
                            steam_node = int(steam_network.edge_j[device_pos])
                            condensate_enthalpy = float(
                                steam_network.medium.feedwater_enthalpy
                            )
                        steam_enthalpy_col = (
                            self.fluid_state_slices["steam"].start
                            + steam_estimator.base_enthalpy
                            + steam_node
                        )
                        safe_h_init = max(
                            float(steam_network.node_enthalpy[steam_node]),
                            condensate_enthalpy + 1.0e-3,
                        )
                        dependent_setpoint = steam_electric_dependent_value(
                            coupling,
                            controlled_setpoint,
                            electric_scale,
                            safe_h_init,
                            condensate_enthalpy,
                        )
                except ValueError as _exc_cpl_sp:
                    self._add_multi_energy_warning(
                        f"Skipped coupling {coupling.table_name}[{coupling.idx}] due to invalid setpoint/coefficient: {_exc_cpl_sp}"
                    )
                    continue
                pending.append(
                    SimpleNamespace(
                        coupling=coupling,
                        t1=t1,
                        t2=t2,
                        t1_scale=1.0,
                        t2_scale=1.0,
                        electric_heat=False,
                        gas_heat=False,
                        hydrogen_electric=coupling.is_hydrogen_electric_control,
                        gas_electric=coupling.is_gas_electric_control,
                        steam_electric=coupling.is_steam_electric_control,
                        water_electric=coupling.is_water_electric_control,
                        controlled=controlled,
                        dependent=dependent,
                        controlled_setpoint=float(controlled_setpoint),
                        dependent_setpoint=float(dependent_setpoint),
                        electric=None,
                        gas=None,
                        heat_flow=None,
                        heat_temperature=None,
                        electric_setpoint=0.0,
                        gas_setpoint=0.0,
                        return_temperature_col=-1,
                        supply_temperature_set=0.0,
                        heat_capacity=1.0,
                        power_scale=electric_scale,
                        steam_enthalpy_col=steam_enthalpy_col,
                        condensate_enthalpy=condensate_enthalpy,
                    )
                )
                continue
            factor = float(coupling.energy_factor)
            # 项 E2：双流体耦合严禁两端同乘 factor 导致约掉；电-流耦合电端乘 electric_scale、流体端乘 factor
            t1_is_elec = t1.domain in {"ac", "dc"}
            t2_is_elec = t2.domain in {"ac", "dc"}
            if t1_is_elec and t2_is_elec:
                gen_t1_scale = electric_scale
                gen_t2_scale = electric_scale
            elif t1_is_elec and not t2_is_elec:
                gen_t1_scale = electric_scale
                gen_t2_scale = factor
            elif not t1_is_elec and t2_is_elec:
                gen_t1_scale = factor
                gen_t2_scale = electric_scale
            else:
                f1_custom = getattr(coupling, "t1_energy_factor", None)
                f2_custom = getattr(coupling, "t2_energy_factor", None)
                gen_t1_scale = float(f1_custom) if f1_custom is not None else factor
                gen_t2_scale = float(f2_custom) if f2_custom is not None else 1.0
            t1_sp_gen = float(self._multi_energy_terminal_setpoint(coupling.t1))
            t2_sp_gen = float(self._multi_energy_terminal_setpoint(coupling.t2))
            pending.append(
                SimpleNamespace(
                    coupling=coupling,
                    t1=t1,
                    t2=t2,
                    t1_scale=gen_t1_scale,
                    t2_scale=gen_t2_scale,
                    electric_heat=False,
                    gas_heat=False,
                    hydrogen_electric=False,
                    gas_electric=False,
                    steam_electric=False,
                    water_electric=False,
                    controlled=t1,
                    dependent=t2,
                    controlled_setpoint=t1_sp_gen,
                    dependent_setpoint=t2_sp_gen,
                    electric=None,
                    gas=None,
                    heat_flow=None,
                    heat_temperature=None,
                    electric_setpoint=0.0,
                    gas_setpoint=0.0,
                    return_temperature_col=-1,
                    supply_temperature_set=0.0,
                    heat_capacity=1.0,
                    power_scale=electric_scale,
                    steam_enthalpy_col=-1,
                    condensate_enthalpy=0.0,
                )
            )

        for measurements in endpoint_measurements.values():
            measurements.table = _measurement_table_from_measurements(measurements)
        self._multi_energy_endpoint_measurements = endpoint_measurements
        el_ep_meas = endpoint_measurements.get("electric")
        el_delegate = self._delegate() if hasattr(self, "_delegate") else None
        if (
            el_ep_meas
            and getattr(el_ep_meas, "table", None) is not None
            and el_delegate is not None
            and hasattr(el_delegate, "_active_measurement_plan_tables")
        ):
            self._multi_energy_electric_endpoint_plan = el_delegate._active_measurement_plan_tables(el_ep_meas.table)
        else:
            self._multi_energy_electric_endpoint_plan = None
        self._multi_energy_se_layout_ready = True

        initial_state = self._multi_energy_initial_state()
        self._me_el_ep_direct_cache = None
        endpoint_values, endpoint_jacobians = self._multi_energy_endpoint_runtime(
            initial_state,
            with_jacobian=True,
        )
        # 预编译电侧纯直接状态列端点快路径（如 ACGenerator/ACLoad/DCGenerator/DCLoad 的 P/Q 功率量测）：
        # 当全部电侧耦合端点均为恒等状态投影 h_i(x) = x[c_i] 时，运行期 O(1) 直读并复用只读单位 CSR，0-ULP 跳过完整电侧评价与雅可比装配。
        if el_ep_meas and "electric" in endpoint_values and "electric" in endpoint_jacobians:
            _el_ep_j0 = endpoint_jacobians["electric"]
            _el_ep_v0 = endpoint_values["electric"]
            _el_x0_loc = initial_state[self.electric_state_slice]
            _el_width = int(self.electric_state_slice.stop - self.electric_state_slice.start)
            _el_direct_dt = ("ACGenerator", "ACLoad", "DCGenerator", "DCLoad")
            _el_direct_mt = ("P_GEN", "Q_GEN", "P_LOAD", "Q_LOAD")
            _el_cols: List[int] = []
            _el_all_direct = len(el_ep_meas) > 0 and int(_el_ep_j0.shape[0]) == len(el_ep_meas)
            if _el_all_direct:
                _j_csr = _el_ep_j0.tocsr()
                _j_ip = _j_csr.indptr
                _j_idx = _j_csr.indices
                _j_dat = _j_csr.data
                for _ri, _em in enumerate(el_ep_meas):
                    if str(_em.device_type) not in _el_direct_dt or str(_em.meas_type) not in _el_direct_mt:
                        _el_all_direct = False
                        break
                    _s0 = int(_j_ip[_ri])
                    _s1 = int(_j_ip[_ri + 1])
                    if (_s1 - _s0) != 1 or float(_j_dat[_s0]) != 1.0:
                        _el_all_direct = False
                        break
                    _col = int(_j_idx[_s0])
                    if not (0 <= _col < _el_width) or float(_el_ep_v0[_ri]) != float(_el_x0_loc[_col]):
                        _el_all_direct = False
                        break
                    _el_cols.append(_col)
            if _el_all_direct:
                _n_ep = len(_el_cols)
                _cols_i32 = np.asarray(_el_cols, dtype=np.int32)
                _cols_idx = np.asarray(_el_cols, dtype=np.intp)
                _ep_jac_const = build_canonical_csr_fast(
                    np.ones(_n_ep, dtype=np.float64),
                    _cols_i32,
                    np.arange(_n_ep + 1, dtype=np.int32),
                    (_n_ep, _el_width),
                    has_sorted_indices=True,
                    has_canonical_format=True,
                )
                self._me_el_ep_direct_cache = (
                    (id(el_ep_meas), _n_ep, _el_width),
                    el_ep_meas,
                    _cols_idx,
                    _ep_jac_const,
                )

        def direct_endpoint_state_col(endpoint: _MultiEnergySEEndpoint) -> int:
            """Return the existing state column for an identity endpoint row."""
            endpoint_row = endpoint_jacobians[endpoint.provider].getrow(endpoint.row)
            if endpoint_row.nnz != 1 or not np.isclose(
                endpoint_row.data[0],
                1.0,
                rtol=0.0,
                atol=1.0e-12,
            ):
                return -1
            local_col = int(endpoint_row.indices[0])
            if endpoint.provider != "electric":
                f_est = self.fluid_estimators.get(endpoint.provider)
                if f_est is not None and bool(getattr(f_est, "_layout_mixed", False)):
                    # 严禁将耦合控制列绑定到流体混合列式的被动管段流量区间 [base_passive_flow, base_supply_temperature)
                    base_pf = int(getattr(f_est, "base_passive_flow", f_est.state_count))
                    base_ts = int(getattr(f_est, "base_supply_temperature", f_est.state_count))
                    if base_pf <= local_col < base_ts:
                        return -1
            state_slice = (
                self.electric_state_slice
                if endpoint.provider == "electric"
                else self.fluid_state_slices[endpoint.provider]
            )
            state_col = state_slice.start + local_col
            endpoint_value = float(endpoint_values[endpoint.provider][endpoint.row])
            return (
                state_col
                if np.isclose(
                    initial_state[state_col],
                    endpoint_value,
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )
                else -1
            )

        real_w_samples = []
        for table in self._multi_energy_local_measurement_tables():
            if table.weight.size:
                prot_m = measurement_table_bad_data_protected_mask(table)
                w_arr = np.asarray(table.weight, dtype=np.float64)
                valid_m = np.asarray(table.valid, dtype=bool) & (~prot_m) & np.isfinite(w_arr) & (w_arr > 0.0)
                if np.any(valid_m):
                    real_w_samples.append(w_arr[valid_m])
        if real_w_samples:
            all_real_w = np.concatenate(real_w_samples)
            real_w_med = float(np.median(all_real_w))
            real_w_p90 = float(np.percentile(all_real_w, 90))
        else:
            real_w_med = 1.0
            real_w_p90 = 1.0
        self.multi_energy_coupling_weight = float(np.clip(max(1.0e6, 100.0 * real_w_p90), 1.0e6, 2.5e7))
        self.multi_energy_coupling_prior_weight = float(np.clip(real_w_med, 1.0, 200.0))
        control_measurements = MeasurementList()
        control_initial = []
        used_heat_ctrl_cols = set()
        prepared = []
        for item in pending:
            coupling = item.coupling
            t1 = item.t1
            t2 = item.t2
            t1_scale = item.t1_scale
            t2_scale = item.t2_scale
            if item.electric_heat or item.gas_heat:
                is_eh = bool(item.electric_heat)
                source_flow = float(
                    endpoint_values[item.heat_flow.provider][item.heat_flow.row]
                )
                t_return = float(initial_state[item.return_temperature_col])
                coefficient = float(coupling.e2h_coeff if is_eh else coupling.g2h_coeff)
                p_scale_h = float(item.power_scale) if is_eh else 1.0
                src_sp_h = float(item.electric_setpoint if is_eh else item.gas_setpoint)
                fixed_src_ctrl = (str(coupling.control_type or "").strip().upper() == ("P" if is_eh else "FLOW"))
                if fixed_src_ctrl:
                    raw_dep_t = (
                        t_return
                        + src_sp_h * p_scale_h * coefficient / (source_flow * item.heat_capacity)
                        if abs(source_flow) > 1.0e-12
                        else item.supply_temperature_set
                    )
                    # 合理工业高温区间（<=600°C）严格保留能量守恒真值确保与潮流同构；
                    # 仅在极微流量导致除零飞逸（>600°C）时回落至防爆初值 260°C。
                    if -100.0 <= raw_dep_t <= 600.0:
                        dependent_setpoint = float(raw_dep_t)
                    else:
                        dependent_setpoint = float(np.clip(raw_dep_t, -40.0, 260.0))
                    thermal_gap = dependent_setpoint - t_return
                else:
                    denom_h = p_scale_h * float(coefficient or 0.0)
                    dependent_setpoint = (
                        source_flow
                        * item.heat_capacity
                        * (item.supply_temperature_set - t_return)
                        / denom_h
                        if abs(denom_h) > 1.0e-12
                        else src_sp_h
                    )
                    thermal_gap = item.supply_temperature_set - t_return
                normalization = max(
                    1.0,
                    abs(src_sp_h * p_scale_h * coefficient),
                    abs(source_flow * item.heat_capacity * thermal_gap),
                )
                # 项 E1 双向实时状态耦合：
                # - 若受控端在子域雅可比中具备非零状态依赖（如电端功率、压控源流量、热源供温），直接实时耦合而不清零测点行；
                # - P/FLOW 控制下从动量为独立热源出口供温 T_out（在多支路汇流节点不同于混合节点供温），分配耦合区独立列；
                # - T_OUT 控制下若从动端为单位列复用单位列，若为多状态非线性端直接用子域实时函数（control_col=-1），
                #   仅当从动端在子域为恒定常量（nnz==0，如恒流气负荷）时才分配耦合区独立列。
                ctrl_ep_row = endpoint_jacobians[item.controlled.provider].getrow(item.controlled.row)
                is_t_out_ctrl = str(coupling.control_type or "").strip().upper() == "T_OUT"
                # T_OUT 控制下，仅当供水节点为单热源无混流纯源端节点时，节点温度才等于热源出口温度；
                # 多热源或中间混流节点处须按热源自身设定温度 supply_temperature_set 参与耦合平衡。
                ctrl_has_state = bool(
                    ctrl_ep_row.nnz > 0
                    and ((not is_t_out_ctrl) or bool(getattr(item, "supply_node_single_source", False)))
                )
                dep_ep_row = endpoint_jacobians[item.dependent.provider].getrow(item.dependent.row)
                if is_t_out_ctrl:
                    reused_col = direct_endpoint_state_col(item.dependent)
                    if reused_col >= 0:
                        control_col = reused_col
                    elif dep_ep_row.nnz > 0:
                        control_col = -1
                    else:
                        control_col = self.multi_energy_state_count + len(control_initial)
                        control_initial.append(float(dependent_setpoint))
                else:
                    reused_t_col = direct_endpoint_state_col(item.heat_temperature)
                    if (
                        reused_t_col >= 0
                        and bool(getattr(item, "supply_node_single_source", False))
                        and reused_t_col not in used_heat_ctrl_cols
                    ):
                        control_col = reused_t_col
                        used_heat_ctrl_cols.add(reused_t_col)
                    else:
                        control_col = self.multi_energy_state_count + len(control_initial)
                        control_initial.append(float(dependent_setpoint))
                is_new_coupling_col = control_col >= self.multi_energy_state_count
                controlled_measurement_rows = (
                    self._multi_energy_endpoint_measurement_rows(item.controlled)
                )
                dependent_measurement_rows = (
                    self._multi_energy_endpoint_measurement_rows(item.dependent)
                )
                # 仅在单热源无混流节点（未新辟独立出口温度列）时覆写节点供温量测行；
                # 混流节点处节点供温与单源出口温不同，严禁覆写制造虚假残差。
                heat_supply_measurement_rows = (
                    ()
                    if is_new_coupling_col
                    else self._multi_energy_endpoint_measurement_rows(item.heat_temperature)
                )
                heat_power_measurement_rows = (
                    self._multi_energy_endpoint_measurement_rows(
                        item.heat_flow,
                        MEAS_TYPE_CODES["HEAT"],
                    )
                )
                prior_measurement_row = -1
                if is_new_coupling_col:
                    prior_measurement_row = measurement_offset + len(control_measurements)
                    control_measurements.append(
                        Measurement(
                            prior_measurement_row + 1,
                            f"coupling_state_prior_{coupling.table_name}_{coupling.idx}",
                            str(coupling.table_name),
                            str(coupling.name),
                            "COUPLING_STATE_PRIOR",
                            # 为所有新建耦合状态列无条件挂接极微保秩先验（<=1e-7），零干扰真实传感器同时杜绝零流或 BDR 删表失锚亏秩
                            min(float(self.multi_energy_coupling_prior_weight), 1.0e-7),
                            True,
                            float(dependent_setpoint),
                            status=MEAS_STATUS_PSEUDO,
                        )
                    )
                controlled_prior_measurement_row = -1
                controlled_prior_state_col = -1
                prepared.append(
                    SimpleNamespace(
                        coupling=coupling,
                        t1=t1,
                        t2=t2,
                        t1_scale=1.0,
                        t2_scale=1.0,
                        normalization=float(normalization),
                        control_col=control_col,
                        prior_measurement_row=prior_measurement_row,
                        controlled_prior_measurement_row=controlled_prior_measurement_row,
                        controlled_prior_state_col=controlled_prior_state_col,
                        electric_heat=is_eh,
                        gas_heat=not is_eh,
                        hydrogen_electric=False,
                        gas_electric=False,
                        steam_electric=False,
                        water_electric=False,
                        controlled=item.controlled,
                        dependent=item.dependent,
                        electric=item.electric if is_eh else None,
                        gas=None if is_eh else item.gas,
                        heat_flow=item.heat_flow,
                        heat_temperature=item.heat_temperature,
                        controlled_setpoint=float(item.controlled_setpoint),
                        controlled_measurement_rows=controlled_measurement_rows,
                        dependent_measurement_rows=dependent_measurement_rows,
                        heat_supply_measurement_rows=heat_supply_measurement_rows,
                        heat_power_measurement_rows=heat_power_measurement_rows,
                        return_temperature_col=item.return_temperature_col,
                        supply_temperature_set=item.supply_temperature_set,
                        heat_capacity=item.heat_capacity,
                        power_scale=p_scale_h,
                        electric_setpoint=item.electric_setpoint if is_eh else 0.0,
                        gas_setpoint=0.0 if is_eh else item.gas_setpoint,
                        steam_enthalpy_col=-1,
                        condensate_enthalpy=0.0,
                        controlled_has_state=ctrl_has_state,
                        t1_dir_sign=1.0,
                        t2_dir_sign=1.0,
                        dependent_setpoint=float(dependent_setpoint),
                    )
                )
                continue
            t1_value = float(endpoint_values[t1.provider][t1.row])
            t2_value = float(endpoint_values[t2.provider][t2.row])
            direct_fluid_electric = (
                item.hydrogen_electric
                or item.gas_electric
                or item.steam_electric
                or item.water_electric
            )
            dependent_setpoint = float(item.dependent_setpoint)
            if item.steam_electric:
                _h_init_raw = (
                    float(initial_state[item.steam_enthalpy_col])
                    if item.steam_enthalpy_col >= 0
                    else float(item.condensate_enthalpy) + 2000.0
                )
                safe_h_layout = max(
                    _h_init_raw,
                    float(item.condensate_enthalpy) + 1.0e-3,
                )
                try:
                    dependent_setpoint = steam_electric_dependent_value(
                        coupling,
                        item.controlled_setpoint,
                        item.power_scale,
                        safe_h_layout,
                        item.condensate_enthalpy,
                    )
                except ValueError:
                    dependent_setpoint = float(getattr(item, "dependent_setpoint", 0.0))
            endpoint = item.dependent if direct_fluid_electric else t1
            endpoint_value = (
                float(endpoint_values[endpoint.provider][endpoint.row])
                if direct_fluid_electric
                else t1_value
            )
            if direct_fluid_electric:
                # steam_electric / gas_electric / hydrogen_electric / water_electric 残差均为 (dependent_value - expected)，
                # 归一化必须采用与残差同量纲的 (endpoint_value, dependent_setpoint)，严禁混用 kW 有名值导致权重坍塌
                normalization = max(1.0, abs(endpoint_value), abs(dependent_setpoint))
            else:
                # 项 E2：平启动零流时纳入设定值尺度，防止 normalization 退化为 1.0
                normalization = max(
                    1.0,
                    abs(t1_value * t1_scale),
                    abs(t2_value * t2_scale),
                    abs(float(item.controlled_setpoint) * t1_scale),
                    abs(float(item.dependent_setpoint) * t2_scale),
                )
            endpoint_row = endpoint_jacobians[endpoint.provider].getrow(endpoint.row)
            ctrl_has_state = False
            if direct_fluid_electric and item.controlled is not None:
                ctrl_ep_row_d = endpoint_jacobians[item.controlled.provider].getrow(item.controlled.row)
                ctrl_has_state = bool(ctrl_ep_row_d.nnz > 0)
            controlled_measurement_rows = (
                self._multi_energy_endpoint_measurement_rows(item.controlled)
                if item.controlled is not None
                else ()
            )
            dependent_measurement_rows = (
                self._multi_energy_endpoint_measurement_rows(item.dependent)
                if item.dependent is not None
                else ()
            )
            control_col = -1
            prior_measurement_row = -1
            reused_unit_state_col = direct_endpoint_state_col(endpoint) if direct_fluid_electric else -1
            if reused_unit_state_col >= 0:
                control_col = reused_unit_state_col
            elif endpoint_row.nnz == 0:
                # 仅当端点在子域为静态常量（nnz==0，如恒流流体负荷）时在耦合区分配自由状态列；
                # 若 endpoint_row.nnz > 0（非单位多状态非线性函数），保持 control_col=-1 实现真正的跨能域双向实时耦合
                control_col = self.multi_energy_state_count + len(control_initial)
                control_initial.append(
                    dependent_setpoint if direct_fluid_electric else t1_value
                )
                if not direct_fluid_electric:
                    # 无条件为新分配耦合状态列挂接极微保秩先验（<=1e-7），杜绝零流或 BDR 删表致失锚亏秩
                    prior_measurement_row = measurement_offset + len(control_measurements)
                    control_measurements.append(
                        Measurement(
                            prior_measurement_row + 1,
                            f"coupling_control_{coupling.table_name}_{coupling.idx}",
                            str(coupling.table_name),
                            str(coupling.name),
                            "T1_CONTROL",
                            min(float(self.multi_energy_coupling_prior_weight), 1.0e-7),
                            True,
                            t1_value,
                            status=MEAS_STATUS_PSEUDO,
                        )
                    )
            prior_state_col = -1
            if (
                direct_fluid_electric
                and control_col >= self.multi_energy_state_count
            ):
                prior_measurement_row = measurement_offset + len(control_measurements)
                control_measurements.append(
                    Measurement(
                        prior_measurement_row + 1,
                        f"coupling_state_prior_{coupling.table_name}_{coupling.idx}",
                        str(coupling.table_name),
                        str(coupling.name),
                        "COUPLING_STATE_PRIOR",
                        min(float(self.multi_energy_coupling_prior_weight), 1.0e-7),
                        True,
                        float(dependent_setpoint),
                        status=MEAS_STATUS_PSEUDO,
                    )
                )
            # 项 E2：通用耦合带符号定向正向（由非零设定值或初始端值确定物理方向，默认 +1.0）
            t1_ref_sign_v = float(item.controlled_setpoint) if abs(float(item.controlled_setpoint)) > 1.0e-9 else t1_value
            t2_ref_sign_v = float(item.dependent_setpoint) if abs(float(item.dependent_setpoint)) > 1.0e-9 else t2_value
            t1_dir_sign = -1.0 if (not direct_fluid_electric and t1_ref_sign_v < -1.0e-9) else 1.0
            t2_dir_sign = -1.0 if (not direct_fluid_electric and t2_ref_sign_v < -1.0e-9) else 1.0
            prepared.append(
                SimpleNamespace(
                    coupling=coupling,
                    t1=t1,
                    t2=t2,
                    t1_scale=float(t1_scale),
                    t2_scale=float(t2_scale),
                    normalization=float(normalization),
                    control_col=control_col,
                    prior_measurement_row=prior_measurement_row,
                    prior_state_col=prior_state_col,
                    electric_heat=False,
                    gas_heat=False,
                    hydrogen_electric=item.hydrogen_electric,
                    gas_electric=item.gas_electric,
                    steam_electric=item.steam_electric,
                    water_electric=item.water_electric,
                    controlled=item.controlled,
                    dependent=item.dependent,
                    controlled_setpoint=item.controlled_setpoint,
                    dependent_setpoint=item.dependent_setpoint,
                    controlled_measurement_rows=controlled_measurement_rows,
                    dependent_measurement_rows=dependent_measurement_rows,
                    electric=None,
                    gas=None,
                    heat_flow=None,
                    heat_temperature=None,
                    return_temperature_col=-1,
                    supply_temperature_set=0.0,
                    heat_capacity=1.0,
                    power_scale=item.power_scale,
                    electric_setpoint=0.0,
                    gas_setpoint=0.0,
                    steam_enthalpy_col=item.steam_enthalpy_col,
                    condensate_enthalpy=item.condensate_enthalpy,
                    controlled_has_state=ctrl_has_state,
                    t1_dir_sign=t1_dir_sign,
                    t2_dir_sign=t2_dir_sign,
                )
            )

        self._multi_energy_coupling_state_initial = np.asarray(control_initial, dtype=np.float64)
        self.multi_energy_coupling_state_slice = slice(
            self.multi_energy_state_count,
            self.multi_energy_state_count + len(control_initial),
        )
        self.multi_energy_state_count = self.multi_energy_coupling_state_slice.stop
        self.multi_energy_control_measurement_slice = slice(
            measurement_offset,
            measurement_offset + len(control_measurements),
        )
        energy_measurement_offset = self.multi_energy_control_measurement_slice.stop
        energy_measurements = MeasurementList()
        self.multi_energy_se_coupling_plans = []
        for item in prepared:
            coupling = item.coupling
            measurement_row = energy_measurement_offset + len(energy_measurements)
            self.multi_energy_se_coupling_plans.append(
                _MultiEnergySECouplingPlan(
                    coupling=coupling,
                    t1=item.t1,
                    t2=item.t2,
                    t1_scale=item.t1_scale,
                    t2_scale=item.t2_scale,
                    normalization=item.normalization,
                    measurement_row=measurement_row,
                    control_col=item.control_col,
                    prior_measurement_row=item.prior_measurement_row,
                    prior_state_col=getattr(item, "prior_state_col", -1),
                    controlled_prior_measurement_row=getattr(
                        item, "controlled_prior_measurement_row", -1
                    ),
                    controlled_prior_state_col=getattr(
                        item, "controlled_prior_state_col", -1
                    ),
                    electric_heat=item.electric_heat,
                    gas_heat=item.gas_heat,
                    hydrogen_electric=item.hydrogen_electric,
                    gas_electric=item.gas_electric,
                    steam_electric=item.steam_electric,
                    water_electric=item.water_electric,
                    controlled=item.controlled,
                    dependent=item.dependent,
                    electric=item.electric,
                    gas=item.gas,
                    heat_flow=item.heat_flow,
                    heat_temperature=item.heat_temperature,
                    controlled_setpoint=item.controlled_setpoint,
                    controlled_measurement_rows=item.controlled_measurement_rows,
                    dependent_measurement_rows=item.dependent_measurement_rows,
                    heat_supply_measurement_rows=getattr(
                        item,
                        "heat_supply_measurement_rows",
                        (),
                    ),
                    heat_power_measurement_rows=getattr(
                        item,
                        "heat_power_measurement_rows",
                        (),
                    ),
                    electric_setpoint=item.electric_setpoint,
                    gas_setpoint=item.gas_setpoint,
                    return_temperature_col=item.return_temperature_col,
                    supply_temperature_set=item.supply_temperature_set,
                    heat_capacity=item.heat_capacity,
                    power_scale=item.power_scale,
                    steam_enthalpy_col=item.steam_enthalpy_col,
                    condensate_enthalpy=item.condensate_enthalpy,
                    controlled_has_state=bool(getattr(item, "controlled_has_state", False)),
                    t1_dir_sign=float(getattr(item, "t1_dir_sign", 1.0)),
                    t2_dir_sign=float(getattr(item, "t2_dir_sign", 1.0)),
                    dependent_setpoint=float(getattr(item, "dependent_setpoint", 0.0)),
                )
            )
            energy_measurements.append(
                Measurement(
                    measurement_row + 1,
                    f"coupling_{coupling.table_name}_{coupling.idx}",
                    str(coupling.table_name),
                    str(coupling.name),
                    "ENERGY_BALANCE",
                    self.multi_energy_coupling_weight,
                    True,
                    0.0,
                    status=MEAS_STATUS_NORMAL,
                )
            )
        coupling_measurements = MeasurementList([*control_measurements, *energy_measurements])
        coupling_measurements.table = _measurement_table_from_measurements(coupling_measurements)
        self._multi_energy_coupling_measurements = coupling_measurements
        self.multi_energy_coupling_measurement_slice = slice(
            energy_measurement_offset,
            energy_measurement_offset + len(energy_measurements),
        )
        self.multi_energy_measurement_count = energy_measurement_offset + len(energy_measurements)
        self._multi_energy_measurement_table = self._build_multi_energy_measurement_table()
        self._multi_energy_z = np.asarray(self._multi_energy_measurement_table.value, dtype=np.float64)
        self._multi_energy_weight = np.asarray(self._multi_energy_measurement_table.weight, dtype=np.float64)
        # 多能耦合设备双端量测前置轻量物理预过滤（极端能量守恒倍率冲突 / 非有限值拦截）
        me_st_vec = measurement_table_status_code(self._multi_energy_measurement_table)
        saved_pf_w = self._multi_energy_weight.copy()
        saved_pf_v = np.asarray(self._multi_energy_measurement_table.valid, dtype=bool).copy()
        saved_pf_st = np.asarray(me_st_vec, dtype=np.int16).copy()
        cpl_pf_cnt, cpl_pf_dropped = prefilter_multi_energy_coupling_measurements(
            self.multi_energy_se_coupling_plans,
            self._multi_energy_z,
            self._multi_energy_weight,
            self._multi_energy_measurement_table.valid,
            me_st_vec,
            self.params,
        )
        if cpl_pf_cnt > 0:
            # 剔除后复检全局结构秩：若预过滤剔除导致系统结构亏秩，则回滚导致亏秩的耦合预过滤行以守住可观测性
            kept_rows_pf = np.flatnonzero(
                np.isfinite(self._multi_energy_weight) & (self._multi_energy_weight > 0.0)
            ).astype(np.int64, copy=False)
            try:
                H_pf_chk = self._multi_energy_jacobian_sparse(self._multi_energy_initial_state())[kept_rows_pf]
                if sparse_structural_rank(H_pf_chk) < int(self.multi_energy_state_count):
                    # 逐行试探保秩回滚，仅保留不破坏结构满秩的剔除项
                    kept_drops: List[Tuple[int, str]] = []
                    self._multi_energy_weight[:] = saved_pf_w
                    self._multi_energy_measurement_table.valid[:] = saved_pf_v
                    me_st_vec[:] = saved_pf_st
                    for r_drop, rsn_drop in cpl_pf_dropped:
                        ri_d = int(r_drop)
                        prev_w_d = float(self._multi_energy_weight[ri_d])
                        prev_v_d = bool(self._multi_energy_measurement_table.valid[ri_d])
                        prev_s_d = int(me_st_vec[ri_d])
                        self._multi_energy_weight[ri_d] = 0.0
                        self._multi_energy_measurement_table.valid[ri_d] = False
                        me_st_vec[ri_d] = MEAS_STATUS_INVALID
                        act_try = np.flatnonzero(
                            np.isfinite(self._multi_energy_weight) & (self._multi_energy_weight > 0.0)
                        )
                        H_try = self._multi_energy_jacobian_sparse(self._multi_energy_initial_state())[act_try]
                        if sparse_structural_rank(H_try) == int(self.multi_energy_state_count):
                            kept_drops.append((ri_d, rsn_drop))
                        else:
                            self._multi_energy_weight[ri_d] = prev_w_d
                            self._multi_energy_measurement_table.valid[ri_d] = prev_v_d
                            me_st_vec[ri_d] = prev_s_d
                    cpl_pf_dropped = kept_drops
                    cpl_pf_cnt = len(kept_drops)
            except Exception:
                pass
        self._multi_energy_coupling_prefilter_dropped = cpl_pf_dropped
        if cpl_pf_cnt > 0:
            self._multi_energy_measurement_table.weight = self._multi_energy_weight
            self._multi_energy_measurement_table.status_code = me_st_vec
            me_reasons = ensure_prefilter_reason_array(self._multi_energy_measurement_table)
            for r_drop, rsn_drop in cpl_pf_dropped:
                if 0 <= int(r_drop) < int(me_reasons.size):
                    me_reasons[int(r_drop)] = rsn_drop
        voltage_cols = []
        angle_cols = []
        if self.electric_state_count:
            raw_me_v = np.asarray(self.voltage_cols, dtype=np.int64)
            if raw_me_v.size:
                voltage_cols.extend(np.unique(raw_me_v[raw_me_v >= 0]).tolist())
            raw_me_a = np.asarray(getattr(self, "ac_theta_state_col", ()), dtype=np.int64)
            if raw_me_a.size:
                angle_cols.extend(np.unique(raw_me_a[raw_me_a >= 0]).tolist())
        self._multi_energy_voltage_cols = np.asarray(voltage_cols, dtype=np.int64)
        self._multi_energy_angle_cols = np.asarray(angle_cols, dtype=np.int64)
        var_temp_cpl_plans = [
            plan
            for plan in self.multi_energy_se_coupling_plans
            if (
                (plan.electric_heat and str(plan.coupling.control_type or "").strip().upper() == "P")
                or (plan.gas_heat and str(plan.coupling.control_type or "").strip().upper() == "FLOW")
            )
        ]
        cpl_temp_cols = [
            int(plan.control_col)
            for plan in var_temp_cpl_plans
            if (
                self.multi_energy_coupling_state_slice.start
                <= int(plan.control_col)
                < self.multi_energy_coupling_state_slice.stop
            )
        ]
        self._multi_energy_coupling_temp_cols = np.asarray(cpl_temp_cols, dtype=np.int64)
        cpl_t_lo, cpl_t_hi = -40.0, 280.0
        heat_est_ref = self.fluid_estimators.get("heat")
        if heat_est_ref is not None and heat_est_ref.base_enthalpy > heat_est_ref.base_temperature:
            h_lo_b, h_hi_b = heat_est_ref.state_bounds()
            if h_lo_b.size > heat_est_ref.base_temperature:
                # 定功率电/气制热耦合热源的出口供水温度由能量守恒自由决定，不可被热网内部普通节点的极值上界反向钳位
                cpl_t_lo = min(cpl_t_lo, float(np.min(h_lo_b[heat_est_ref.base_temperature : heat_est_ref.base_enthalpy])))
                cpl_t_hi = max(cpl_t_hi, float(np.max(h_hi_b[heat_est_ref.base_temperature : heat_est_ref.base_enthalpy])))
        # 同时涵盖独立耦合温度列与单热源复用热网供温列（control_col 位于 heat 切片），确保单热源耦合也能扩界
        cpl_init_vals: List[float] = []
        cpl_offset = int(self.multi_energy_coupling_state_slice.start)
        for plan in var_temp_cpl_plans:
            col_c = int(plan.control_col)
            if (
                self._multi_energy_coupling_state_initial.size > 0
                and 0 <= (col_c - cpl_offset) < int(self._multi_energy_coupling_state_initial.size)
            ):
                val_t = float(self._multi_energy_coupling_state_initial[col_c - cpl_offset])
            else:
                val_t = float(getattr(plan, "dependent_setpoint", np.nan))
            if np.isfinite(val_t):
                cpl_init_vals.append(val_t)
        # 仅当存在低温耦合热源（如真实制冷/低温源）时才下压热网温度物理下界，避免默认 -40°C 冲毁供/回水离散最小值原理
        cpl_t_lo_for_heat: Optional[float] = None
        if cpl_init_vals:
            max_cpl_t = float(max(cpl_init_vals))
            min_cpl_t = float(min(cpl_init_vals))
            if np.isfinite(max_cpl_t):
                # 正常高源温工况（260 < max_cpl_t <= 600°C）自适应扩界至 750°C 确保与潮流同构；
                # 微流飞逸回落工况（max_cpl_t <= 260°C）维持 <=350°C 物理防爆上限
                if max_cpl_t > 260.0:
                    cpl_t_hi = max(cpl_t_hi, min(750.0, max_cpl_t * 1.25 + 40.0))
                else:
                    cpl_t_hi = max(cpl_t_hi, min(350.0, max_cpl_t * 1.25))
            if np.isfinite(min_cpl_t):
                cpl_t_lo = min(cpl_t_lo, max(-100.0, min_cpl_t - 40.0))
                if min_cpl_t < 40.0:
                    cpl_t_lo_for_heat = max(-100.0, min_cpl_t - 40.0)
        self._multi_energy_coupling_temp_bounds = (cpl_t_lo, cpl_t_hi)
        # 若存在任意定功率电制热 / 定流量气制热等变温耦合热源（含单热源复用热网列），同步耦合源温上下界给热网子估计器
        if heat_est_ref is not None and var_temp_cpl_plans and np.isfinite(cpl_t_hi):
            prev_cpl_hi = getattr(heat_est_ref, "_coupling_temperature_upper", None)
            prev_cpl_lo = getattr(heat_est_ref, "_coupling_temperature_lower", None)
            changed_heat_bnd = False
            if prev_cpl_hi is None or abs(float(prev_cpl_hi) - float(cpl_t_hi)) > 1e-9:
                heat_est_ref._coupling_temperature_upper = float(cpl_t_hi)
                changed_heat_bnd = True
            if cpl_t_lo_for_heat is not None and np.isfinite(cpl_t_lo_for_heat):
                if prev_cpl_lo is None or abs(float(prev_cpl_lo) - float(cpl_t_lo_for_heat)) > 1e-9:
                    heat_est_ref._coupling_temperature_lower = float(cpl_t_lo_for_heat)
                    changed_heat_bnd = True
            elif prev_cpl_lo is not None:
                heat_est_ref._coupling_temperature_lower = None
                changed_heat_bnd = True
            if changed_heat_bnd:
                heat_est_ref._cached_state_bounds = None
        # 对挂有注流耦合器的流体域关闭离散最大值原理压力硬上界（防止压控/电制氢/电抽水等注流边界打破无源最大原则），
        # 并对蒸汽耦合域同步耦合比焓上界
        inj_fluid_domains: set = set()
        for plan_inj in self.multi_energy_se_coupling_plans:
            for ep_inj in (getattr(plan_inj, "t1", None), getattr(plan_inj, "t2", None), getattr(plan_inj, "dependent", None)):
                dom_inj = getattr(ep_inj, "domain", None)
                dt_inj = self._normalize_fluid_device_type(str(getattr(ep_inj, "device_type", "") or "").strip())
                if dom_inj in self.fluid_estimators and dt_inj.endswith(("Source", "Unit", "Generator", "Pump", "Compressor", "Electrolyzer", "Storage")):
                    inj_fluid_domains.add(dom_inj)
        for fname_inj, fest_inj in self.fluid_estimators.items():
            want_inj = fname_inj in inj_fluid_domains
            if bool(getattr(fest_inj, "_has_coupling_injection", False)) != want_inj:
                fest_inj._has_coupling_injection = want_inj
                fest_inj._cached_state_bounds = None
        steam_est_ref = self.fluid_estimators.get("steam")
        if steam_est_ref is not None and steam_est_ref.network.steam:
            st_cpl_plans = [p for p in self.multi_energy_se_coupling_plans if getattr(p, "steam_electric", False)]
            if st_cpl_plans:
                st_h_vals = [
                    float(steam_est_ref.network.node_enthalpy[int(p.steam_enthalpy_col - self.fluid_state_slices["steam"].start - steam_est_ref.base_enthalpy)])
                    for p in st_cpl_plans
                    if getattr(p, "steam_enthalpy_col", -1) >= 0
                    and 0 <= int(p.steam_enthalpy_col - self.fluid_state_slices["steam"].start - steam_est_ref.base_enthalpy) < len(steam_est_ref.network.node_enthalpy)
                ]
                st_h_fin = [v for v in st_h_vals if np.isfinite(v) and v > 0.0]
                if st_h_fin:
                    cpl_h_hi = max(st_h_fin) * 1.25 + 60.0
                    prev_h_hi = getattr(steam_est_ref, "_coupling_enthalpy_upper", None)
                    if prev_h_hi is None or abs(float(prev_h_hi) - float(cpl_h_hi)) > 1e-9:
                        steam_est_ref._coupling_enthalpy_upper = float(cpl_h_hi)
                        steam_est_ref._cached_state_bounds = None
        tbal_g_mask = np.zeros(self.multi_energy_measurement_count, dtype=bool)
        hyd_c_mask = np.zeros(self.multi_energy_state_count, dtype=bool)
        for fname_t, fest_t in self.fluid_estimators.items():
            f_ms_t = self.fluid_measurement_slices.get(fname_t)
            f_sl_t = self.fluid_state_slices.get(fname_t)
            if (
                f_ms_t is not None
                and f_sl_t is not None
                and (fest_t.network.thermal or fest_t.network.steam)
                and fest_t.base_supply_temperature > 0
            ):
                hyd_c_mask[f_sl_t.start : f_sl_t.start + fest_t.base_supply_temperature] = True
                tbp_me = fest_t._get_compiled_meas_plan(fest_t.active_measurements).get("tbal_plan")
                if tbp_me is not None and int(tbp_me["rows"].size) > 0:
                    tb_r_g = f_ms_t.start + np.asarray(tbp_me["rows"], dtype=np.int64)
                    tb_r_g = tb_r_g[(tb_r_g >= f_ms_t.start) & (tb_r_g < f_ms_t.stop)]
                    if tb_r_g.size:
                        tbal_g_mask[tb_r_g] = True
        self._multi_energy_tbal_global_mask = tbal_g_mask
        self._multi_energy_fluid_hyd_col_mask = hyd_c_mask
        self._multi_energy_fluid_potential_cols = np.concatenate(
            [
                np.arange(state_slice.start, state_slice.start + estimator.n_potential, dtype=np.int64)
                for name, estimator in self.fluid_estimators.items()
                for state_slice in (self.fluid_state_slices[name],)
            ]
        ) if self.fluid_estimators else np.asarray([], dtype=np.int64)
        self._multi_energy_fluid_compressible_potential_cols = np.concatenate(
            [
                np.arange(state_slice.start, state_slice.start + estimator.n_potential, dtype=np.int64)
                for name, estimator in self.fluid_estimators.items()
                if float(estimator.network.potential_power) > 1.0
                for state_slice in (self.fluid_state_slices[name],)
            ]
        ) if any(float(est.network.potential_power) > 1.0 for est in self.fluid_estimators.values()) else np.asarray([], dtype=np.int64)
        self._multi_energy_observability_cache = None

    @staticmethod
    def _fluid_table_with_string_columns(table: MeasurementTable) -> MeasurementTable:
        n_rows = int(table.idx.size)
        if (
            n_rows == 0
            or (
                int(np.asarray(table.device_name).size) == n_rows
                and int(np.asarray(table.device_type).size) == n_rows
                and int(np.asarray(table.meas_type).size) == n_rows
                and int(np.asarray(table.name).size) == n_rows
            )
        ):
            return table
        out = copy(table)
        if int(np.asarray(out.name).size) != n_rows:
            out.name = np.asarray([f"m{int(v)}" for v in np.asarray(out.idx, dtype=np.int64).tolist()], dtype=object)
        if int(np.asarray(out.device_type).size) != n_rows:
            dtc = np.asarray(out.device_type_code, dtype=np.int16)
            out.device_type = np.asarray([DEVICE_TYPE_NAMES.get(int(c), "") for c in dtc.tolist()], dtype=object)
        if int(np.asarray(out.meas_type).size) != n_rows:
            mtc = np.asarray(getattr(out, "meas_type_code", ()), dtype=np.int16)
            if mtc.size == n_rows:
                out.meas_type = np.asarray([MEAS_TYPE_NAMES.get(int(c), "") for c in mtc.tolist()], dtype=object)
            else:
                out.meas_type = np.full(n_rows, "", dtype=object)
        if int(np.asarray(out.device_name).size) != n_rows:
            dn_id = getattr(out, "device_name_id", None)
            dn_dict = getattr(out, "device_names", None)
            if dn_id is not None and dn_dict is not None and int(np.asarray(dn_id).size) == n_rows:
                dn_arr = np.asarray(dn_dict, dtype=object)
                n_dn = int(dn_arr.size)
                ids = np.asarray(dn_id, dtype=np.int64)
                out.device_name = np.asarray(
                    [str(dn_arr[i]) if 0 <= i < n_dn else "" for i in ids.tolist()],
                    dtype=object,
                )
            else:
                out.device_name = np.full(n_rows, "", dtype=object)
        return out

    def _multi_energy_local_measurement_tables(self) -> List[MeasurementTable]:
        tables = []
        if not self._fluid_only:
            tables.append(
                self._measurement_table_with_string_columns(
                    self._measurement_table(self.active_measurements)
                )
            )
        tables.extend(
            self._fluid_table_with_string_columns(
                measurement_table_from_measurements(estimator.active_measurements)
            )
            for estimator in self.fluid_estimators.values()
        )
        return tables

    def _build_multi_energy_measurement_table(self) -> MeasurementTable:
        tables = self._multi_energy_local_measurement_tables()
        internal_pseudo_chunks: List[np.ndarray] = []
        tab_cursor = 0
        if not self._fluid_only and tab_cursor < len(tables):
            e_tab = tables[tab_cursor]
            tab_cursor += 1
            e_idx = np.asarray(e_tab.idx, dtype=np.int64)
            e_st = measurement_table_status_code(e_tab)
            max_e_raw = int(self._raw_input_max_idx)
            internal_pseudo_chunks.append((e_st == MEAS_STATUS_PSEUDO) & (e_idx > max_e_raw))
        for estimator in self.fluid_estimators.values():
            if tab_cursor >= len(tables):
                break
            f_tab = tables[tab_cursor]
            tab_cursor += 1
            f_idx = np.asarray(f_tab.idx, dtype=np.int64)
            f_st = measurement_table_status_code(f_tab)
            max_f_raw = int(getattr(estimator, "_raw_input_max_idx", 0))
            internal_pseudo_chunks.append((f_st == MEAS_STATUS_PSEUDO) & (f_idx > max_f_raw))
        ctrl_tbl = self._multi_energy_coupling_measurements.table
        # 多能耦合内部合成行（ENERGY_BALANCE / T1_CONTROL / COUPLING_STATE_PRIOR）全部标记为内部受保护行
        internal_pseudo_chunks.append(np.ones(int(ctrl_tbl.idx.size), dtype=bool))
        tables.append(ctrl_tbl)
        combined = concat_many_measurement_tables(tables)
        if getattr(combined, "device_pos", None) is None and any(getattr(t, "device_pos", None) is not None for t in tables):
            dp_chunks = [
                np.asarray(t.device_pos, dtype=np.int64)
                if (getattr(t, "device_pos", None) is not None and int(np.asarray(t.device_pos).size) == int(t.idx.size))
                else np.full(int(t.idx.size), -1, dtype=np.int64)
                for t in tables
            ]
            combined.device_pos = np.concatenate(dp_chunks) if dp_chunks else np.empty(0, dtype=np.int64)
        me_int_pseudo_mask = (
            np.concatenate(internal_pseudo_chunks)
            if internal_pseudo_chunks
            else np.zeros(int(combined.idx.size), dtype=bool)
        )
        # 严格保留真实非伪量测行的原始文件 idx，仅对跨子网伪量测/内部守恒约束/耦合附加行顺延分配全局唯一 idx
        raw_idx = np.asarray(combined.idx, dtype=np.int64).copy()
        st_arr = measurement_table_status_code(combined)
        syn_constraint_mask = measurement_table_bad_data_protected_mask(combined)
        ctrl_n = int(self._multi_energy_coupling_measurements.table.idx.size)
        real_lim = max(0, raw_idx.size - ctrl_n)
        seen_real: set = set()
        keep_real = np.zeros(raw_idx.size, dtype=bool)
        for pos_i in range(real_lim):
            if int(st_arr[pos_i]) == MEAS_STATUS_PSEUDO or bool(syn_constraint_mask[pos_i]):
                continue
            id_v = int(raw_idx[pos_i])
            if id_v > 0 and id_v not in seen_real:
                seen_real.add(id_v)
                keep_real[pos_i] = True
        max_src_idx = 0
        for cand_tbl in (
            self._source_measurement_table,
            getattr(getattr(self, "measurements", None), "table", None),
        ):
            if cand_tbl is not None and getattr(cand_tbl, "idx", None) is not None and int(cand_tbl.idx.size) > 0:
                max_src_idx = max(max_src_idx, int(np.max(cand_tbl.idx)))
        next_syn_id = max((max(seen_real) if seen_real else 0), max_src_idx) + 1
        need_syn = ~keep_real
        n_syn = int(np.count_nonzero(need_syn))
        if n_syn > 0:
            raw_idx[need_syn] = np.arange(next_syn_id, next_syn_id + n_syn, dtype=np.int64)
        combined.idx = raw_idx
        if me_int_pseudo_mask.size == raw_idx.size and np.any(me_int_pseudo_mask):
            self._multi_energy_internal_pseudo_ids = np.unique(raw_idx[me_int_pseudo_mask])
        else:
            self._multi_energy_internal_pseudo_ids = np.empty(0, dtype=np.int64)
        return combined

    def _bad_data_protected_mask(self, table: MeasurementTable, *, is_multi_energy: bool = False) -> np.ndarray:
        """返回硬物理约束及估计器内部自动合成伪量测的不可删保护掩码（保留外部文件测试伪量测的可辨识性）。"""
        prot = measurement_table_bad_data_protected_mask(table)
        idx_arr = np.asarray(table.idx, dtype=np.int64)
        if idx_arr.size != prot.size:
            return prot
        st_arr = measurement_table_status_code(table)
        if st_arr.size != prot.size:
            return prot
        if is_multi_energy:
            me_ids = self._multi_energy_internal_pseudo_ids
            reanch_me = self._multi_energy_reanchored_pseudo_ids
            dyn_m = np.zeros(idx_arr.size, dtype=bool)
            if me_ids is not None and int(np.asarray(me_ids).size) > 0:
                dyn_m |= np.isin(idx_arr, me_ids)
            if reanch_me:
                dyn_m |= np.isin(idx_arr, np.asarray(sorted(reanch_me), dtype=np.int64))
            if np.any(dyn_m):
                prot = prot | ((st_arr == MEAS_STATUS_PSEUDO) & dyn_m)
        else:
            max_raw = int(self._raw_input_max_idx)
            prot = prot | ((st_arr == MEAS_STATUS_PSEUDO) & (idx_arr > max_raw))
        return prot

    def _multi_energy_initial_state(self, *, flat: bool = False) -> np.ndarray:
        parts = []
        if not self._fluid_only:
            if flat:
                try:
                    parts.append(np.asarray(self.initial_state(flat=True), dtype=np.float64))
                except TypeError:
                    parts.append(np.asarray(self.initial_state(), dtype=np.float64))
            else:
                parts.append(np.asarray(self.initial_state(), dtype=np.float64))
        for estimator in self.fluid_estimators.values():
            if flat:
                parts.append(np.asarray(estimator.initial_state(flat_start=True), dtype=np.float64))
            else:
                parts.append(np.asarray(estimator.initial_state(), dtype=np.float64))
        coupling_initial = np.asarray(
            getattr(self, "_multi_energy_coupling_state_initial", np.asarray([], dtype=np.float64)),
            dtype=np.float64,
        )
        if coupling_initial.size:
            parts.append(coupling_initial.copy())
        return np.concatenate(parts) if parts else np.asarray([], dtype=np.float64)

    def _multi_energy_endpoint_runtime(
        self,
        x: np.ndarray,
        *,
        with_jacobian: bool,
        fluid_local_x: Optional[Dict[str, np.ndarray]] = None,
    ):
        values = {}
        jacobians = {}
        fluid_phys_states = self._active_fluid_phys_states
        ep_map = self._multi_energy_endpoint_measurements
        ep_map_sig = (id(ep_map), tuple((k, id(v), len(v)) for k, v in ep_map.items()))
        reuse_vals = None
        if with_jacobian:
            ev_cache = self._me_last_endpoint_val_cache
            if (
                ev_cache is not None
                and ev_cache[0] == ep_map_sig
                and ev_cache[1].shape == x.shape
                and (x.size == 0 or (ev_cache[1][0] == x[0] and ev_cache[1][-1] == x[-1]))
                and np.array_equal(ev_cache[1], x)
            ):
                # 紧随 _evaluate_multi_energy(x) 在完全同一状态上组装雅可比时，0-ULP 复用已算端点值，免除重复 evaluate
                reuse_vals = ev_cache[2]
        for provider, measurements in ep_map.items():
            if not measurements:
                values[provider] = np.asarray([], dtype=np.float64)
                if with_jacobian:
                    state_slice = (
                        self.electric_state_slice
                        if provider == "electric"
                        else self.fluid_state_slices[provider]
                    )
                    width = int(state_slice.stop - state_slice.start)
                    empty_cache = self._empty_csr_by_width
                    if empty_cache is None:
                        empty_cache = {}
                        self._empty_csr_by_width = empty_cache
                    empty_mat = empty_cache.get(width)
                    if empty_mat is None:
                        empty_mat = csr_matrix((0, width), dtype=np.float64)
                        empty_cache[width] = empty_mat
                    jacobians[provider] = empty_mat
                continue
            if provider == "electric":
                local_x = x[self.electric_state_slice]
                el_dir = self._me_el_ep_direct_cache
                if (
                    el_dir is not None
                    and el_dir[1] is measurements
                    and el_dir[0] == (id(measurements), len(measurements), int(local_x.size))
                ):
                    if reuse_vals is not None and provider in reuse_vals:
                        values[provider] = reuse_vals[provider]
                    else:
                        values[provider] = np.asarray(local_x[el_dir[2]], dtype=np.float64).copy()
                    if with_jacobian:
                        jacobians[provider] = el_dir[3]
                else:
                    el_ep_input = self._multi_energy_electric_endpoint_plan
                    if el_ep_input is None:
                        el_ep_input = measurements
                    if reuse_vals is not None and provider in reuse_vals:
                        values[provider] = reuse_vals[provider]
                    else:
                        values[provider] = self.evaluate(local_x, el_ep_input)
                    if with_jacobian:
                        jacobians[provider] = self.jacobian_sparse(local_x, el_ep_input)
            else:
                estimator = self.fluid_estimators[provider]
                local_x = (
                    fluid_local_x[provider]
                    if (fluid_local_x is not None and provider in fluid_local_x)
                    else x[self.fluid_state_slices[provider]]
                )
                ps_in = fluid_phys_states.get(provider) if fluid_phys_states is not None else None
                trusted_ps = bool(ps_in is not None and fluid_local_x is not None and provider in fluid_local_x)
                ep_cache = self._me_fluid_endpoint_plan_cache
                if ep_cache is None:
                    ep_cache = {}
                    self._me_fluid_endpoint_plan_cache = ep_cache
                ep_key = (
                    id(measurements),
                    len(measurements),
                    id(estimator.network),
                    bool(estimator._layout_mixed),
                )
                ep_entry = ep_cache.get(provider)
                if ep_entry is not None and ep_entry[0] == ep_key and ep_entry[1] is measurements:
                    ep_plan = ep_entry[2]
                else:
                    ep_plan = estimator._get_compiled_meas_plan(measurements)
                    ep_cache[provider] = (ep_key, measurements, ep_plan)
                if reuse_vals is not None and provider in reuse_vals:
                    values[provider] = reuse_vals[provider]
                else:
                    values[provider] = estimator.evaluate(
                        local_x,
                        measurements,
                        _phys_state=ps_in,
                        _compiled_plan=ep_plan,
                        _trusted_phys=trusted_ps,
                    )
                if with_jacobian:
                    jacobians[provider] = estimator.jacobian_sparse(
                        local_x,
                        measurements,
                        _phys_state=ps_in,
                        _compiled_plan=ep_plan,
                        _trusted_phys=trusted_ps,
                    )
        if not with_jacobian:
            self._me_last_endpoint_val_cache = (ep_map_sig, x.copy(), values)
        return values, jacobians

    @staticmethod
    def _direct_coupling_expected_and_derivs(
        plan: _MultiEnergySECouplingPlan,
        ctrl_val: float,
        state: np.ndarray,
    ) -> Tuple[float, float, float]:
        """计算 4 类直控电-流耦合（氢/气/水/汽）的从动端光滑期望值及 (d_exp/d_ctrl, d_exp/d_h)。

        在 ctrl_val >= 0 时与 model.multi_energy_model.*_dependent_value 完全恒等，
        同时对迭代试探中的微小负值保持线性光滑不抛 ValueError。
        """
        coupling = plan.coupling
        p_scale = float(plan.power_scale)
        ctrl_type = str(getattr(coupling, "control_type", "P") or "P").upper()
        c_val = float(ctrl_val)
        if plan.steam_electric:
            coeff = float(coupling.steam_electric_coeff)
            has_h_col = int(plan.steam_enthalpy_col) >= 0 and int(plan.steam_enthalpy_col) < int(state.size)
            raw_dh = (
                (float(state[plan.steam_enthalpy_col]) - float(plan.condensate_enthalpy))
                if has_h_col
                else 2000.0
            )
            safe_dh = max(raw_dh, 1.0e-3)
            dh_kw = safe_dh / 3.6
            is_e2s = str(getattr(coupling, "steam_electric_direction", "E2S") or "E2S").upper() == "E2S"
            if ctrl_type == "P":
                gain = (p_scale * coeff / dh_kw) if is_e2s else (p_scale / (dh_kw * coeff))
                expected = c_val * gain
                d_exp_dh = (-expected / raw_dh) if (has_h_col and raw_dh > 1.0e-3) else 0.0
            else:
                gain = (dh_kw / (coeff * p_scale)) if is_e2s else (dh_kw * coeff / p_scale)
                expected = c_val * gain
                d_exp_dh = (expected / raw_dh) if (has_h_col and raw_dh > 1.0e-3) else 0.0
            return expected, gain, d_exp_dh
        if plan.hydrogen_electric:
            coeff = float(coupling.hydrogen_electric_coeff)
            is_e2f = str(getattr(coupling, "hydrogen_electric_direction", "E2H") or "E2H").upper() == "E2H"
        elif plan.gas_electric:
            coeff = float(coupling.gas_electric_coeff)
            is_e2f = str(getattr(coupling, "gas_electric_direction", "E2G") or "E2G").upper() == "E2G"
        else:
            coeff = float(coupling.water_electric_coeff)
            is_e2f = str(getattr(coupling, "water_electric_direction", "E2W") or "E2W").upper() == "E2W"
        if ctrl_type == "P":
            gain = (p_scale * coeff) if is_e2f else (p_scale / coeff)
        else:
            gain = (1.0 / (coeff * p_scale)) if is_e2f else (coeff / p_scale)
        return c_val * gain, gain, 0.0

    def _is_new_coupling_control_col(self, control_col: int) -> bool:
        """判断 control_col 是否为耦合状态区新建的独立自由列（而非子域既有状态列）。"""
        c_sl = getattr(self, "multi_energy_coupling_state_slice", None)
        if c_sl is None:
            return False
        return int(c_sl.start) <= int(control_col) < int(c_sl.stop)

    def _effective_heat_source_return_temperature(
        self,
        plan: _MultiEnergySECouplingPlan,
        state: np.ndarray,
        source_flow: float,
    ) -> Tuple[float, bool]:
        """返回电-热/气-热耦合热源端用于热功率计算的回水温度及是否为反向充热固定回水设定温（与 fluid_se 一致）。"""
        t_ret = float(state[plan.return_temperature_col])
        if source_flow < -1.0e-9 and plan.heat_flow is not None:
            fest = self.fluid_estimators.get(plan.heat_flow.provider)
            pos = int(getattr(plan.heat_flow, "device_pos", -1))
            if fest is not None and 0 <= pos < len(fest.network.sources):
                net = fest.network
                sn = int(net.source_supply_node_pos[pos])
                rn = int(net.source_return_node_pos[pos])
                is_rev_ret = (
                    bool(net.source_explicit_return[pos])
                    if bool(net.source_is_storage[pos])
                    else (
                        int(net.return_temperature_state_by_node[rn])
                        != int(net.supply_temperature_state_by_node[sn])
                    )
                )
                if is_rev_ret:
                    t_rset = float(net.source_return_temperature_set[pos])
                    if np.isfinite(t_rset):
                        return t_rset, True
        return t_ret, False

    def _evaluate_multi_energy(self, x: np.ndarray) -> np.ndarray:
        self._prepare_multi_energy_se_layout()
        state = np.asarray(x, dtype=np.float64)
        values = np.empty(self.multi_energy_measurement_count, dtype=np.float64)
        if self.electric_measurement_count:
            values[self.electric_measurement_slice] = self.evaluate(
                state[self.electric_state_slice],
                self.active_measurements,
            )
        has_ep_me = bool(self._multi_energy_endpoint_measurements)
        fluid_phys_ev = {} if has_ep_me else None
        fluid_lx_ev = {} if has_ep_me else None
        for name, estimator in self.fluid_estimators.items():
            lx_ev = state[self.fluid_state_slices[name]]
            values[self.fluid_measurement_slices[name]] = estimator.evaluate(lx_ev)
            if fluid_phys_ev is not None:
                fluid_lx_ev[name] = lx_ev
                if estimator._pipe_law_secant_q is None:
                    _ps_e = estimator._fluid_phys_eval_cache
                    if _ps_e is not None:
                        fluid_phys_ev[name] = _ps_e
        self._active_fluid_phys_states = fluid_phys_ev
        try:
            endpoint_values, _endpoint_jacobians = self._multi_energy_endpoint_runtime(
                state,
                with_jacobian=False,
                fluid_local_x=fluid_lx_ev,
            )
        finally:
            self._active_fluid_phys_states = None
        for plan in self.multi_energy_se_coupling_plans:
            is_new_col = self._is_new_coupling_control_col(plan.control_col)
            if plan.electric_heat or plan.gas_heat:
                is_eh = bool(plan.electric_heat)
                if plan.prior_measurement_row >= 0 and plan.control_col >= 0:
                    values[plan.prior_measurement_row] = float(state[plan.control_col])
                if plan.controlled_prior_measurement_row >= 0 and plan.controlled_prior_state_col >= 0:
                    values[plan.controlled_prior_measurement_row] = float(
                        state[plan.controlled_prior_state_col]
                    )
                source_flow = float(
                    endpoint_values[plan.heat_flow.provider][plan.heat_flow.row]
                )
                t_return, _is_rev_ret_ev = self._effective_heat_source_return_temperature(
                    plan, state, source_flow
                )
                fixed_src_ctrl = (str(plan.coupling.control_type or "").strip().upper() == ("P" if is_eh else "FLOW"))
                src_ep = plan.electric if is_eh else plan.gas
                if fixed_src_ctrl:
                    if (
                        getattr(plan, "controlled_has_state", False)
                        and src_ep is not None
                        and src_ep.provider in endpoint_values
                    ):
                        src_val = float(endpoint_values[src_ep.provider][src_ep.row])
                    else:
                        src_val = plan.electric_setpoint if is_eh else plan.gas_setpoint
                    t_out = float(state[plan.control_col])
                    if (not is_new_col) and plan.heat_supply_measurement_rows:
                        values[
                            np.asarray(plan.heat_supply_measurement_rows, dtype=np.int64)
                        ] = t_out
                    if plan.heat_power_measurement_rows:
                        t_ret_hp, _ = self._effective_heat_source_return_temperature(plan, state, source_flow)
                        values[
                            np.asarray(plan.heat_power_measurement_rows, dtype=np.int64)
                        ] = source_flow * plan.heat_capacity * (t_out - t_ret_hp)
                else:
                    if (
                        getattr(plan, "controlled_has_state", False)
                        and plan.heat_temperature is not None
                        and plan.heat_temperature.provider in endpoint_values
                    ):
                        t_out = float(
                            endpoint_values[plan.heat_temperature.provider][plan.heat_temperature.row]
                        )
                    else:
                        t_out = plan.supply_temperature_set
                    if plan.control_col >= 0:
                        src_val = float(state[plan.control_col])
                    elif src_ep is not None and src_ep.provider in endpoint_values:
                        src_val = float(endpoint_values[src_ep.provider][src_ep.row])
                    else:
                        src_val = plan.electric_setpoint if is_eh else plan.gas_setpoint
                    if is_new_col and plan.dependent_measurement_rows:
                        values[np.asarray(plan.dependent_measurement_rows, dtype=np.int64)] = src_val
                if is_eh:
                    bal_res = electric_heat_balance_residual(
                        plan.coupling,
                        src_val,
                        source_flow,
                        t_out,
                        t_return,
                        plan.heat_capacity,
                        plan.power_scale,
                    )
                else:
                    bal_res = gas_heat_balance_residual(
                        plan.coupling,
                        src_val,
                        source_flow,
                        t_out,
                        t_return,
                        plan.heat_capacity,
                    )
                values[plan.measurement_row] = bal_res / plan.normalization
                continue
            if plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric:
                dependent_value = (
                    float(state[plan.control_col])
                    if plan.control_col >= 0
                    else float(
                        endpoint_values[plan.dependent.provider][plan.dependent.row]
                    )
                )
                if plan.prior_measurement_row >= 0:
                    prior_col = (
                        plan.prior_state_col
                        if plan.prior_state_col >= 0
                        else plan.control_col
                    )
                    values[plan.prior_measurement_row] = float(state[prior_col])
                if is_new_col and plan.dependent_measurement_rows:
                    values[np.asarray(plan.dependent_measurement_rows, dtype=np.int64)] = (
                        dependent_value
                    )
                if (
                    plan.controlled is not None
                    and getattr(plan, "controlled_has_state", False)
                    and plan.controlled.provider in endpoint_values
                ):
                    controlled_value = float(
                        endpoint_values[plan.controlled.provider][plan.controlled.row]
                    )
                else:
                    controlled_value = float(plan.controlled_setpoint)
                if plan.steam_electric and plan.steam_enthalpy_col >= 0:
                    safe_h_steam = max(
                        float(state[plan.steam_enthalpy_col]),
                        float(plan.condensate_enthalpy) + 1.0e-3,
                    )
                    _ = safe_h_steam
                expected, _d_ctrl, _d_h = self._direct_coupling_expected_and_derivs(
                    plan,
                    controlled_value,
                    state,
                )
                coupling_residual = dependent_value - expected
                values[plan.measurement_row] = coupling_residual / plan.normalization
                continue
            if plan.control_col >= 0:
                t1_value = float(state[plan.control_col])
                if plan.prior_measurement_row >= 0:
                    values[plan.prior_measurement_row] = t1_value
                if is_new_col and plan.controlled_measurement_rows:
                    values[np.asarray(plan.controlled_measurement_rows, dtype=np.int64)] = t1_value
            else:
                t1_value = float(endpoint_values[plan.t1.provider][plan.t1.row])
            t2_value = float(endpoint_values[plan.t2.provider][plan.t2.row])
            s1_dir = float(getattr(plan, "t1_dir_sign", 1.0))
            s2_dir = float(getattr(plan, "t2_dir_sign", 1.0))
            values[plan.measurement_row] = (
                (s2_dir * t2_value) * plan.t2_scale
                - float(plan.coupling.efficiency) * (s1_dir * t1_value) * plan.t1_scale
            ) / plan.normalization
        return values

    @staticmethod
    def _append_multi_energy_endpoint_jacobian(
        rows: List[int],
        cols: List[int],
        data: List[float],
        *,
        target_row: int,
        endpoint: _MultiEnergySEEndpoint,
        endpoint_jacobians: Dict[str, csr_matrix],
        state_slice: slice,
        scale: float,
    ) -> None:
        ep_jac = endpoint_jacobians[endpoint.provider]
        r_idx = int(endpoint.row)
        start, stop = int(ep_jac.indptr[r_idx]), int(ep_jac.indptr[r_idx + 1])
        if stop <= start:
            return
        rows.extend([target_row] * (stop - start))
        cols.extend((state_slice.start + ep_jac.indices[start:stop]).tolist())
        data.extend((scale * ep_jac.data[start:stop]).tolist())

    def _assemble_fast_block_diag_csr(
        self,
        local_blocks: List[csr_matrix],
        total_cols: int,
    ) -> csr_matrix:
        """O(nnz) 直接拼接块对角 CSR 矩阵并缓存全局 (indptr, indices)，彻底消除每步 block_diag + hstack 重建开销。"""
        if not local_blocks:
            return csr_matrix((0, int(total_cols)), dtype=np.float64)
        csr_blocks = [
            b if getattr(b, "format", None) == "csr" else b.tocsr()
            for b in local_blocks
        ]
        # 检查所有子块稀疏结构 (shape, nnz, 底层 indptr/indices 缓冲区首地址) 是否与缓存完全一致
        # 注：scipy csr_matrix(..., copy=False) 会对 indices 创建轻量视图，必须用底层内存地址而非 wrapper id()
        sig = tuple(
            (
                int(b.shape[0]),
                int(b.shape[1]),
                int(b.indptr[-1]) if b.indptr.size > 0 else 0,
                int(b.data.size),
                bool(getattr(b, "has_sorted_indices", False)),
                bool(getattr(b, "has_canonical_format", False)),
                int(b.indptr.__array_interface__["data"][0]),
                int(b.indices.__array_interface__["data"][0]),
            )
            for b in csr_blocks
        )
        cache = self._me_local_block_csr_cache
        if cache is not None and cache["sig"] == sig and cache["total_cols"] == int(total_cols):
            total_nnz = cache["total_nnz"]
            out_data = np.empty(total_nnz, dtype=np.float64)
            for b, (s_off, e_off) in zip(csr_blocks, cache["data_slices"]):
                if e_off > s_off:
                    out_data[s_off:e_off] = b.data[: e_off - s_off]
            return build_canonical_csr_fast(
                out_data,
                cache["indices"],
                cache["indptr"],
                (cache["total_rows"], int(total_cols)),
                has_sorted_indices=cache["sorted"],
                has_canonical_format=cache["canonical"],
            )

        total_rows = sum(int(b.shape[0]) for b in csr_blocks)
        total_nnz = sum(int(b.indptr[-1]) if b.indptr.size > 0 else 0 for b in csr_blocks)
        indptr = np.empty(total_rows + 1, dtype=np.int32)
        indices = np.empty(total_nnz, dtype=np.int32)
        out_data = np.empty(total_nnz, dtype=np.float64)
        indptr[0] = 0
        row_off = 0
        col_off = 0
        nnz_off = 0
        data_slices: List[Tuple[int, int]] = []
        all_sorted = True
        all_canonical = True
        for b in csr_blocks:
            nr, nc = int(b.shape[0]), int(b.shape[1])
            nnz_b = int(b.indptr[-1]) if b.indptr.size > 0 else 0
            if nr > 0:
                indptr[row_off + 1 : row_off + nr + 1] = b.indptr[1:] + nnz_off
            if nnz_b > 0:
                indices[nnz_off : nnz_off + nnz_b] = b.indices[:nnz_b] + col_off
                out_data[nnz_off : nnz_off + nnz_b] = b.data[:nnz_b]
            data_slices.append((nnz_off, nnz_off + nnz_b))
            all_sorted = all_sorted and bool(getattr(b, "has_sorted_indices", False))
            all_canonical = all_canonical and bool(getattr(b, "has_canonical_format", False))
            row_off += nr
            col_off += nc
            nnz_off += nnz_b
        # 冻结全局缓存 CSR 索引，防止调用方原地修改污染后续迭代
        indptr.setflags(write=False)
        indices.setflags(write=False)
        # 持有子块底层结构数组引用，防止临时数组 GC 后内存地址被复用导致签名碰撞
        src_refs = tuple(
            (
                b.indptr.base if b.indptr.base is not None else b.indptr,
                b.indices.base if b.indices.base is not None else b.indices,
            )
            for b in csr_blocks
        )
        self._me_local_block_csr_cache = {
            "sig": sig,
            "src_refs": src_refs,
            "total_rows": total_rows,
            "total_cols": int(total_cols),
            "total_nnz": total_nnz,
            "indptr": indptr,
            "indices": indices,
            "data_slices": data_slices,
            "sorted": all_sorted,
            "canonical": all_canonical,
        }
        return build_canonical_csr_fast(
            out_data,
            indices,
            indptr,
            (total_rows, int(total_cols)),
            has_sorted_indices=all_sorted,
            has_canonical_format=all_canonical,
        )

    def _build_multi_energy_superset_jacobian(self, x: np.ndarray) -> csr_matrix:
        """构造全正（+1.0）多能结构超集雅可比，覆盖电侧零导数结构位、混合列式流体动态恢复/对流换向及全部耦合行。"""
        self._prepare_multi_energy_se_layout()
        state = np.asarray(x, dtype=np.float64)
        local_blocks = []
        if not self._fluid_only:
            elec_blk = self.jacobian_sparse(state[self.electric_state_slice], self.active_measurements).copy()
            if elec_blk.nnz > 0:
                elec_blk.data[:] = 1.0
            local_blocks.append(elec_blk)
        for name, estimator in self.fluid_estimators.items():
            sub_x = state[self.fluid_state_slices[name]]
            sup_fn = getattr(estimator, "build_mixed_superset_jacobian", None)
            if callable(sup_fn):
                fl_blk = sup_fn(sub_x)
            else:
                fl_blk = estimator.jacobian_sparse(sub_x).copy()
                if fl_blk.nnz > 0:
                    fl_blk.data[:] = 1.0
            local_blocks.append(fl_blk)
        local_sup = self._assemble_fast_block_diag_csr(
            local_blocks, self.multi_energy_state_count
        ).copy()
        if local_sup.nnz > 0:
            local_sup.data[:] = 1.0
        full_sup = self._multi_energy_jacobian_sparse(state).copy()
        if full_sup.nnz > 0:
            full_sup.data[:] = 1.0
        n_full_r = int(full_sup.shape[0])
        n_loc_r = int(local_sup.shape[0])
        if n_loc_r < n_full_r:
            pad_indptr = np.empty(n_full_r + 1, dtype=local_sup.indptr.dtype)
            pad_indptr[: n_loc_r + 1] = local_sup.indptr
            pad_indptr[n_loc_r + 1 :] = local_sup.indptr[-1]
            local_sup = csr_matrix(
                (local_sup.data, local_sup.indices, pad_indptr),
                shape=full_sup.shape,
                copy=False,
            )
        H_union = (full_sup + local_sup).tocsr()
        if H_union.nnz > 0:
            H_union.data[:] = 1.0
        return H_union

    def _multi_energy_jacobian_sparse(self, x: np.ndarray) -> csr_matrix:
        self._prepare_multi_energy_se_layout()
        state = np.asarray(x, dtype=np.float64)
        local_blocks = []
        if not self._fluid_only:
            local_blocks.append(
                self.jacobian_sparse(state[self.electric_state_slice], self.active_measurements)
            )
        has_ep_j = bool(self._multi_energy_endpoint_measurements)
        fluid_phys_j = {} if has_ep_j else None
        fluid_lx_j = {} if has_ep_j else None
        for name, estimator in self.fluid_estimators.items():
            lx_j = state[self.fluid_state_slices[name]]
            local_blocks.append(estimator.jacobian_sparse(lx_j))
            if fluid_phys_j is not None:
                fluid_lx_j[name] = lx_j
                if estimator._pipe_law_secant_q is None:
                    _ps_j = estimator._fluid_phys_eval_cache
                    if _ps_j is not None:
                        fluid_phys_j[name] = _ps_j
        local_jacobian = self._assemble_fast_block_diag_csr(
            local_blocks, self.multi_energy_state_count
        )
        self._active_fluid_phys_states = fluid_phys_j
        try:
            endpoint_values, endpoint_jacobians = self._multi_energy_endpoint_runtime(
                state,
                with_jacobian=True,
                fluid_local_x=fluid_lx_j,
            )
        finally:
            self._active_fluid_phys_states = None
        # 在 CSR 矩阵 indptr/data 上 O(1) 原位清零被耦合方程接管的局部行并一次性叠加预编译/动态 COO 覆写项，
        # 彻底消除 tolil() 转换、每步重复集合去重以及 getrow() 临时稀疏矩阵对象构造开销
        plans_cur = self.multi_energy_se_coupling_plans
        lj_shape = local_jacobian.shape
        n_lj_rows = int(lj_shape[0])
        st_cache = self._me_jac_coupling_static_cache
        if (
            st_cache is None
            or st_cache.get("plans") is not plans_cur
            or st_cache.get("n_plans") != len(plans_cur)
            or st_cache.get("shape") != lj_shape
        ):
            raw_clr: List[int] = []
            st_ov_r: List[int] = []
            # 按 plans_cur 顺序采用“后者覆写”映射去重（与 _evaluate_multi_energy 覆写语义逐行严格一阶一致，杜绝 COO 累加翻倍）
            st_ov_map: Dict[int, Tuple[int, float]] = {}
            hp_owner: Dict[int, Any] = {}
            for plan in plans_cur:
                is_new_col = self._is_new_coupling_control_col(plan.control_col)
                if plan.electric_heat or plan.gas_heat:
                    is_eh = bool(plan.electric_heat)
                    fixed_src_ctrl = (str(plan.coupling.control_type or "").strip().upper() == ("P" if is_eh else "FLOW"))
                    if fixed_src_ctrl:
                        if (not is_new_col) and plan.heat_supply_measurement_rows:
                            raw_clr.extend(plan.heat_supply_measurement_rows)
                            c_col_i = int(plan.control_col)
                            for row in plan.heat_supply_measurement_rows:
                                r_int = int(row)
                                hp_owner.pop(r_int, None)
                                st_ov_map[r_int] = (c_col_i, 1.0)
                        if plan.heat_power_measurement_rows:
                            raw_clr.extend(plan.heat_power_measurement_rows)
                            for row in plan.heat_power_measurement_rows:
                                r_int = int(row)
                                st_ov_map.pop(r_int, None)
                                hp_owner[r_int] = plan
                    elif is_new_col and plan.dependent_measurement_rows:
                        raw_clr.extend(plan.dependent_measurement_rows)
                        c_col_i = int(plan.control_col)
                        for row in plan.dependent_measurement_rows:
                            r_int = int(row)
                            hp_owner.pop(r_int, None)
                            st_ov_map[r_int] = (c_col_i, 1.0)
                elif (
                    plan.hydrogen_electric
                    or plan.gas_electric
                    or plan.steam_electric
                    or plan.water_electric
                ):
                    if is_new_col and plan.dependent_measurement_rows:
                        raw_clr.extend(plan.dependent_measurement_rows)
                        c_col_i = int(plan.control_col)
                        for row in plan.dependent_measurement_rows:
                            r_int = int(row)
                            hp_owner.pop(r_int, None)
                            st_ov_map[r_int] = (c_col_i, 1.0)
                elif is_new_col and plan.controlled_measurement_rows:
                    raw_clr.extend(plan.controlled_measurement_rows)
                    c_col_i = int(plan.control_col)
                    for row in plan.controlled_measurement_rows:
                        r_int = int(row)
                        hp_owner.pop(r_int, None)
                        st_ov_map[r_int] = (c_col_i, 1.0)
            st_ov_r = list(st_ov_map.keys())
            st_ov_c = [st_ov_map[r][0] for r in st_ov_r]
            st_ov_d = [st_ov_map[r][1] for r in st_ov_r]
            hp_by_plan: Dict[int, Tuple[Any, List[int]]] = {}
            for r_hp, pl_hp in hp_owner.items():
                pid = id(pl_hp)
                if pid not in hp_by_plan:
                    hp_by_plan[pid] = (pl_hp, [])
                hp_by_plan[pid][1].append(r_hp)
            hp_plans = list(hp_by_plan.values())
            valid_clr = sorted({int(r) for r in raw_clr if 0 <= int(r) < n_lj_rows})
            hp_tuple = tuple(hp_plans)
            st_ov_csr = None
            if valid_clr and not hp_tuple and st_ov_r:
                st_ov_csr = coo_matrix(
                    (
                        np.asarray(st_ov_d, dtype=np.float64),
                        (np.asarray(st_ov_r, dtype=np.int32), np.asarray(st_ov_c, dtype=np.int32)),
                    ),
                    shape=lj_shape,
                ).tocsr()
            st_cache = {
                "plans": plans_cur,
                "n_plans": len(plans_cur),
                "shape": lj_shape,
                "clear_rows": tuple(valid_clr),
                "has_any_clear": bool(raw_clr),
                "st_ov_r": tuple(st_ov_r),
                "st_ov_c": tuple(st_ov_c),
                "st_ov_d": tuple(st_ov_d),
                "hp_plans": hp_tuple,
                "st_ov_csr": st_ov_csr,
            }
            self._me_jac_coupling_static_cache = st_cache

        if st_cache["has_any_clear"]:
            hp_plans_t = st_cache["hp_plans"]
            st_ov_csr_c = st_cache["st_ov_csr"]
            did_fast_fuse = False
            if (not hp_plans_t) and (st_ov_csr_c is not None):
                lj_ip = local_jacobian.indptr
                lj_idx = local_jacobian.indices
                lj_dat = local_jacobian.data
                lj_nnz = int(lj_idx.size)
                # 8 槽 LRU 模板缓存：彻底消除流体流向/阀门在少数稀疏结构间交替时反复触发 searchsorted 与稀疏加法
                ftpl_lru = st_cache.get("fused_tpl_lru")
                if ftpl_lru is None:
                    ftpl_lru = []
                    st_cache["fused_tpl_lru"] = ftpl_lru
                ftpl_matched = None
                if ftpl_lru:
                    f0 = ftpl_lru[0]
                    if (
                        f0[0] == lj_shape
                        and f0[1] == lj_nnz
                        and (
                            (not lj_ip.flags.writeable and f0[2] is lj_ip)
                            or (
                                (lj_ip.size == 0 or (lj_ip[0] == f0[4][0] and lj_ip[-1] == f0[4][-1]))
                                and np.array_equal(lj_ip, f0[4])
                            )
                        )
                        and (
                            (not lj_idx.flags.writeable and f0[3] is lj_idx)
                            or (
                                (lj_idx.size == 0 or (lj_idx[0] == f0[5][0] and lj_idx[-1] == f0[5][-1]))
                                and np.array_equal(lj_idx, f0[5])
                            )
                        )
                    ):
                        ftpl_matched = f0
                lj_crc_key = None
                if ftpl_matched is None and len(ftpl_lru) > 1:
                    ip_c_f = np.ascontiguousarray(lj_ip)
                    idx_c_f = np.ascontiguousarray(lj_idx)
                    lj_crc_key = (
                        zlib.crc32(memoryview(ip_c_f)) & 0xFFFFFFFF,
                        zlib.crc32(memoryview(idx_c_f)) & 0xFFFFFFFF,
                    )
                    for i_f in range(1, len(ftpl_lru)):
                        fi = ftpl_lru[i_f]
                        if (
                            fi[0] == lj_shape
                            and fi[1] == lj_nnz
                            and fi[12] == lj_crc_key
                            and np.array_equal(lj_ip, fi[4])
                            and np.array_equal(lj_idx, fi[5])
                        ):
                            ftpl_matched = ftpl_lru.pop(i_f)
                            ftpl_lru.insert(0, ftpl_matched)
                            break
                if ftpl_matched is not None:
                    _, _, _, _, _, _, out_ip, out_idx, lj_src_pos, lj_dst_pos, ov_dst_pos, ov_vals, _ = ftpl_matched
                    out_dat = np.empty(out_idx.size, dtype=np.float64)
                    if lj_src_pos.size:
                        out_dat[lj_dst_pos] = lj_dat[lj_src_pos]
                    if ov_dst_pos.size:
                        out_dat[ov_dst_pos] = ov_vals
                    local_jacobian = build_canonical_csr_fast(
                        out_dat,
                        out_idx,
                        out_ip,
                        lj_shape,
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    )
                    if local_jacobian.nnz > 0 and np.any(out_dat == 0.0):
                        local_jacobian = local_jacobian.copy()
                        local_jacobian.eliminate_zeros()
                    did_fast_fuse = True
                else:
                    # 首次遇此稀疏结构：在独立副本上按原逻辑融合，同时编译供后续步 O(nnz) 零加法直写的槽位模板
                    lj_work_dat = lj_dat.copy()
                    clr_mask_rows = np.zeros(n_lj_rows, dtype=bool)
                    for ri in st_cache["clear_rows"]:
                        clr_mask_rows[ri] = True
                        s_ptr = int(lj_ip[ri])
                        e_ptr = int(lj_ip[ri + 1])
                        if e_ptr > s_ptr:
                            lj_work_dat[s_ptr:e_ptr] = 0.0
                    # 用全一掩码构造保留结构 + 覆写结构超集，确保即使某步个别数据偶发为 0 模板仍覆盖完整拓扑
                    lj_keep_rows = np.repeat(np.arange(n_lj_rows, dtype=np.int32), np.diff(lj_ip))
                    lj_keep_pos = np.flatnonzero(~clr_mask_rows[lj_keep_rows]).astype(np.intp, copy=False)
                    lj_sup_dat = np.zeros(lj_nnz, dtype=np.float64)
                    if lj_keep_pos.size:
                        lj_sup_dat[lj_keep_pos] = 1.0
                    lj_sup = build_canonical_csr_fast(
                        lj_sup_dat,
                        lj_idx,
                        lj_ip,
                        lj_shape,
                        has_sorted_indices=bool(getattr(local_jacobian, "has_sorted_indices", True)),
                        has_canonical_format=bool(getattr(local_jacobian, "has_canonical_format", True)),
                    )
                    ov_sup = build_canonical_csr_fast(
                        np.ones(st_ov_csr_c.indices.size, dtype=np.float64),
                        st_ov_csr_c.indices,
                        st_ov_csr_c.indptr,
                        lj_shape,
                        has_sorted_indices=bool(getattr(st_ov_csr_c, "has_sorted_indices", True)),
                        has_canonical_format=bool(getattr(st_ov_csr_c, "has_canonical_format", True)),
                    )
                    fused_sup = (lj_sup + ov_sup).tocsr()
                    fused_sup.eliminate_zeros()
                    fused_sup.sort_indices()
                    out_ip = fused_sup.indptr.astype(np.int32, copy=True)
                    out_idx = fused_sup.indices.astype(np.int32, copy=True)
                    out_ip.flags.writeable = False
                    out_idx.flags.writeable = False
                    n_c64 = np.int64(lj_shape[1])
                    out_rows = np.repeat(np.arange(n_lj_rows, dtype=np.int64), np.diff(out_ip))
                    out_lin = out_rows * n_c64 + out_idx.astype(np.int64, copy=False)
                    if lj_keep_pos.size:
                        lj_lin = lj_keep_rows[lj_keep_pos].astype(np.int64) * n_c64 + lj_idx[lj_keep_pos].astype(np.int64)
                        lj_dst_pos = np.searchsorted(out_lin, lj_lin).astype(np.intp, copy=False)
                    else:
                        lj_dst_pos = np.empty(0, dtype=np.intp)
                    ov_rows_arr = np.repeat(np.arange(n_lj_rows, dtype=np.int64), np.diff(st_ov_csr_c.indptr))
                    if ov_rows_arr.size:
                        ov_lin = ov_rows_arr * n_c64 + st_ov_csr_c.indices.astype(np.int64, copy=False)
                        ov_dst_pos = np.searchsorted(out_lin, ov_lin).astype(np.intp, copy=False)
                        ov_vals = np.ascontiguousarray(st_ov_csr_c.data, dtype=np.float64)
                    else:
                        ov_dst_pos = np.empty(0, dtype=np.intp)
                        ov_vals = np.empty(0, dtype=np.float64)
                    if lj_crc_key is None:
                        ip_c_f = np.ascontiguousarray(lj_ip)
                        idx_c_f = np.ascontiguousarray(lj_idx)
                        lj_crc_key = (
                            zlib.crc32(memoryview(ip_c_f)) & 0xFFFFFFFF,
                            zlib.crc32(memoryview(idx_c_f)) & 0xFFFFFFFF,
                        )
                    new_tpl = (
                        lj_shape,
                        lj_nnz,
                        lj_ip if not lj_ip.flags.writeable else None,
                        lj_idx if not lj_idx.flags.writeable else None,
                        lj_ip.copy(),
                        lj_idx.copy(),
                        out_ip,
                        out_idx,
                        lj_keep_pos,
                        lj_dst_pos,
                        ov_dst_pos,
                        ov_vals,
                        lj_crc_key,
                    )
                    ftpl_lru.insert(0, new_tpl)
                    if len(ftpl_lru) > 8:
                        ftpl_lru.pop()
                    out_dat = np.empty(out_idx.size, dtype=np.float64)
                    if lj_keep_pos.size:
                        out_dat[lj_dst_pos] = lj_dat[lj_keep_pos]
                    if ov_dst_pos.size:
                        out_dat[ov_dst_pos] = ov_vals
                    local_jacobian = build_canonical_csr_fast(
                        out_dat,
                        out_idx,
                        out_ip,
                        lj_shape,
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    )
                    if local_jacobian.nnz > 0 and np.any(out_dat == 0.0):
                        local_jacobian = local_jacobian.copy()
                        local_jacobian.eliminate_zeros()
                    did_fast_fuse = True
            if not did_fast_fuse:
                lj_indptr = local_jacobian.indptr
                lj_data = local_jacobian.data
                for ri in st_cache["clear_rows"]:
                    s_ptr = int(lj_indptr[ri])
                    e_ptr = int(lj_indptr[ri + 1])
                    if e_ptr > s_ptr:
                        lj_data[s_ptr:e_ptr] = 0.0
                if not hp_plans_t:
                    if st_ov_csr_c is not None:
                        local_jacobian = (local_jacobian + st_ov_csr_c).tocsr()
                else:
                    ov_rows = list(st_cache["st_ov_r"])
                    ov_cols = list(st_cache["st_ov_c"])
                    ov_data = list(st_cache["st_ov_d"])
                    for plan, owned_hp_rows in hp_plans_t:
                        source_flow = float(
                            endpoint_values[plan.heat_flow.provider][plan.heat_flow.row]
                        )
                        t_ret_hp, use_fixed_ret = self._effective_heat_source_return_temperature(plan, state, source_flow)
                        variable_outlet = (
                            plan.electric_heat and str(plan.coupling.control_type or "").strip().upper() == "P"
                        ) or (
                            plan.gas_heat and str(plan.coupling.control_type or "").strip().upper() == "FLOW"
                        )
                        t_out = (
                            float(state[plan.control_col])
                            if variable_outlet
                            else plan.supply_temperature_set
                        )
                        ep_jac = endpoint_jacobians[plan.heat_flow.provider]
                        ep_r = int(plan.heat_flow.row)
                        flow_start, flow_stop = int(ep_jac.indptr[ep_r]), int(ep_jac.indptr[ep_r + 1])
                        flow_slice = self.fluid_state_slices[plan.heat_flow.provider]
                        flow_cols = (
                            flow_slice.start + ep_jac.indices[flow_start:flow_stop]
                        ).tolist()
                        flow_data = (
                            plan.heat_capacity
                            * (t_out - t_ret_hp)
                            * ep_jac.data[flow_start:flow_stop]
                        ).tolist()
                        extra_terms = (0 if use_fixed_ret else 1) + (1 if variable_outlet else 0)
                        for row in owned_hp_rows:
                            r_int = int(row)
                            ov_rows.extend([r_int] * (len(flow_cols) + extra_terms))
                            ov_cols.extend(flow_cols)
                            ov_data.extend(flow_data)
                            if not use_fixed_ret:
                                ov_cols.append(int(plan.return_temperature_col))
                                ov_data.append(-source_flow * plan.heat_capacity)
                            if variable_outlet:
                                ov_cols.append(int(plan.control_col))
                                ov_data.append(source_flow * plan.heat_capacity)
                    if ov_rows:
                        ov_csr = coo_matrix(
                            (
                                np.asarray(ov_data, dtype=np.float64),
                                (np.asarray(ov_rows, dtype=np.int32), np.asarray(ov_cols, dtype=np.int32)),
                            ),
                            shape=lj_shape,
                        ).tocsr()
                        local_jacobian = (local_jacobian + ov_csr).tocsr()
                if local_jacobian.nnz > 0 and np.any(local_jacobian.data == 0.0):
                    # 拷贝后再消除显式零，避免原地修改 _me_local_block_csr_cache 中的共享 indptr/indices
                    local_jacobian = local_jacobian.copy()
                    local_jacobian.eliminate_zeros()
        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []
        added_row_offset = self.multi_energy_control_measurement_slice.start
        for plan in self.multi_energy_se_coupling_plans:
            local_row = plan.measurement_row - added_row_offset
            if plan.electric_heat or plan.gas_heat:
                is_eh = bool(plan.electric_heat)
                if plan.prior_measurement_row >= 0 and plan.control_col >= 0:
                    rows.append(plan.prior_measurement_row - added_row_offset)
                    cols.append(plan.control_col)
                    data.append(1.0)
                if plan.controlled_prior_measurement_row >= 0 and plan.controlled_prior_state_col >= 0:
                    rows.append(plan.controlled_prior_measurement_row - added_row_offset)
                    cols.append(plan.controlled_prior_state_col)
                    data.append(1.0)
                source_flow = float(
                    endpoint_values[plan.heat_flow.provider][plan.heat_flow.row]
                )
                t_return, is_rev_ret_jac = self._effective_heat_source_return_temperature(
                    plan, state, source_flow
                )
                fixed_src_ctrl = (str(plan.coupling.control_type or "").strip().upper() == ("P" if is_eh else "FLOW"))
                src_ep = plan.electric if is_eh else plan.gas
                src_deriv = (
                    plan.power_scale * float(plan.coupling.e2h_coeff)
                    if is_eh
                    else float(plan.coupling.g2h_coeff)
                )
                if fixed_src_ctrl:
                    t_out = float(state[plan.control_col])
                    # 出口供温列偏导
                    rows.append(local_row)
                    cols.append(plan.control_col)
                    data.append(-source_flow * plan.heat_capacity / plan.normalization)
                    # 受控电/气端实时状态偏导（双向耦合）
                    if (
                        getattr(plan, "controlled_has_state", False)
                        and src_ep is not None
                        and src_ep.provider in endpoint_jacobians
                    ):
                        src_slice = (
                            self.electric_state_slice
                            if src_ep.provider == "electric"
                            else self.fluid_state_slices[src_ep.provider]
                        )
                        self._append_multi_energy_endpoint_jacobian(
                            rows,
                            cols,
                            data,
                            target_row=local_row,
                            endpoint=src_ep,
                            endpoint_jacobians=endpoint_jacobians,
                            state_slice=src_slice,
                            scale=src_deriv / plan.normalization,
                        )
                else:
                    if (
                        getattr(plan, "controlled_has_state", False)
                        and plan.heat_temperature is not None
                        and plan.heat_temperature.provider in endpoint_values
                    ):
                        t_out = float(
                            endpoint_values[plan.heat_temperature.provider][plan.heat_temperature.row]
                        )
                        ht_slice = self.fluid_state_slices[plan.heat_temperature.provider]
                        self._append_multi_energy_endpoint_jacobian(
                            rows,
                            cols,
                            data,
                            target_row=local_row,
                            endpoint=plan.heat_temperature,
                            endpoint_jacobians=endpoint_jacobians,
                            state_slice=ht_slice,
                            scale=-source_flow * plan.heat_capacity / plan.normalization,
                        )
                    else:
                        t_out = plan.supply_temperature_set
                    if plan.control_col >= 0:
                        rows.append(local_row)
                        cols.append(plan.control_col)
                        data.append(src_deriv / plan.normalization)
                    elif src_ep is not None and src_ep.provider in endpoint_jacobians:
                        src_slice = (
                            self.electric_state_slice
                            if src_ep.provider == "electric"
                            else self.fluid_state_slices[src_ep.provider]
                        )
                        self._append_multi_energy_endpoint_jacobian(
                            rows,
                            cols,
                            data,
                            target_row=local_row,
                            endpoint=src_ep,
                            endpoint_jacobians=endpoint_jacobians,
                            state_slice=src_slice,
                            scale=src_deriv / plan.normalization,
                        )
                flow_slice = self.fluid_state_slices[plan.heat_flow.provider]
                self._append_multi_energy_endpoint_jacobian(
                    rows,
                    cols,
                    data,
                    target_row=local_row,
                    endpoint=plan.heat_flow,
                    endpoint_jacobians=endpoint_jacobians,
                    state_slice=flow_slice,
                    scale=(
                        -plan.heat_capacity
                        * (t_out - t_return)
                        / plan.normalization
                    ),
                )
                if not is_rev_ret_jac:
                    rows.append(local_row)
                    cols.append(plan.return_temperature_col)
                    data.append(source_flow * plan.heat_capacity / plan.normalization)
                continue
            if plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric:
                if plan.prior_measurement_row >= 0:
                    rows.append(plan.prior_measurement_row - added_row_offset)
                    cols.append(
                        plan.prior_state_col
                        if plan.prior_state_col >= 0
                        else plan.control_col
                    )
                    data.append(1.0)
                if plan.control_col >= 0:
                    rows.append(local_row)
                    cols.append(plan.control_col)
                    data.append(1.0 / plan.normalization)
                else:
                    dependent_slice = (
                        self.electric_state_slice
                        if plan.dependent.provider == "electric"
                        else self.fluid_state_slices[plan.dependent.provider]
                    )
                    self._append_multi_energy_endpoint_jacobian(
                        rows,
                        cols,
                        data,
                        target_row=local_row,
                        endpoint=plan.dependent,
                        endpoint_jacobians=endpoint_jacobians,
                        state_slice=dependent_slice,
                        scale=1.0 / plan.normalization,
                    )
                ctrl_live = bool(
                    plan.controlled is not None
                    and getattr(plan, "controlled_has_state", False)
                    and plan.controlled.provider in endpoint_values
                )
                controlled_value = (
                    float(endpoint_values[plan.controlled.provider][plan.controlled.row])
                    if ctrl_live
                    else float(plan.controlled_setpoint)
                )
                _exp_val, d_exp_d_ctrl, d_exp_d_h = self._direct_coupling_expected_and_derivs(
                    plan,
                    controlled_value,
                    state,
                )
                if ctrl_live and plan.controlled.provider in endpoint_jacobians:
                    ctrl_slice = (
                        self.electric_state_slice
                        if plan.controlled.provider == "electric"
                        else self.fluid_state_slices[plan.controlled.provider]
                    )
                    self._append_multi_energy_endpoint_jacobian(
                        rows,
                        cols,
                        data,
                        target_row=local_row,
                        endpoint=plan.controlled,
                        endpoint_jacobians=endpoint_jacobians,
                        state_slice=ctrl_slice,
                        scale=-d_exp_d_ctrl / plan.normalization,
                    )
                if plan.steam_electric and plan.steam_enthalpy_col >= 0:
                    rows.append(local_row)
                    cols.append(plan.steam_enthalpy_col)
                    data.append(-d_exp_d_h / plan.normalization)
                continue
            if plan.control_col >= 0 and plan.prior_measurement_row >= 0:
                prior_row = plan.prior_measurement_row - added_row_offset
                rows.append(prior_row)
                cols.append(plan.control_col)
                data.append(1.0)
            s1_dir = float(getattr(plan, "t1_dir_sign", 1.0))
            s2_dir = float(getattr(plan, "t2_dir_sign", 1.0))
            t1_slice = (
                self.electric_state_slice
                if plan.t1.provider == "electric"
                else self.fluid_state_slices[plan.t1.provider]
            )
            t2_slice = (
                self.electric_state_slice
                if plan.t2.provider == "electric"
                else self.fluid_state_slices[plan.t2.provider]
            )
            if plan.control_col >= 0:
                rows.append(local_row)
                cols.append(plan.control_col)
                data.append(
                    -float(plan.coupling.efficiency)
                    * s1_dir
                    * plan.t1_scale
                    / plan.normalization
                )
            else:
                self._append_multi_energy_endpoint_jacobian(
                    rows,
                    cols,
                    data,
                    target_row=local_row,
                    endpoint=plan.t1,
                    endpoint_jacobians=endpoint_jacobians,
                    state_slice=t1_slice,
                    scale=(
                        -float(plan.coupling.efficiency)
                        * s1_dir
                        * plan.t1_scale
                        / plan.normalization
                    ),
                )
            self._append_multi_energy_endpoint_jacobian(
                rows,
                cols,
                data,
                target_row=local_row,
                endpoint=plan.t2,
                endpoint_jacobians=endpoint_jacobians,
                state_slice=t2_slice,
                scale=s2_dir * plan.t2_scale / plan.normalization,
            )
        n_coup_rows = int(self.multi_energy_measurement_count - added_row_offset)
        if n_coup_rows <= 0:
            return local_jacobian
        c_rows_arr = np.asarray(rows, dtype=np.int32)
        c_cols_arr = np.asarray(cols, dtype=np.int32)
        c_data_arr = np.asarray(data, dtype=np.float64)
        c_shape = (n_coup_rows, self.multi_energy_state_count)
        n_c_ent = int(c_rows_arr.size)
        coupling_jacobian = None
        if n_c_ent == 0:
            empty_ip = np.zeros(n_coup_rows + 1, dtype=np.int32)
            empty_idx = np.empty(0, dtype=np.int32)
            empty_dat = np.empty(0, dtype=np.float64)
            coupling_jacobian = build_canonical_csr_fast(
                empty_dat,
                empty_idx,
                empty_ip,
                c_shape,
                has_sorted_indices=True,
                has_canonical_format=True,
            )
        else:
            cc = self._me_coupling_jac_csr_cache
            if (
                cc is not None
                and cc["shape"] == c_shape
                and cc["n_ent"] == n_c_ent
                and np.array_equal(c_rows_arr, cc["r_ref"])
                and np.array_equal(c_cols_arr, cc["c_ref"])
            ):
                slot = cc.get("slot")
                if slot is None:
                    c_ip = cc["indptr"]
                    c_idx = cc["indices"]
                    c_nnz = int(c_idx.size)
                    n_c64 = np.int64(self.multi_energy_state_count)
                    pat_rows = np.repeat(np.arange(n_coup_rows, dtype=np.int64), np.diff(c_ip))
                    pat_lin = pat_rows * n_c64 + c_idx.astype(np.int64, copy=False)
                    lin = c_rows_arr.astype(np.int64, copy=False) * n_c64 + c_cols_arr.astype(np.int64, copy=False)
                    slot = np.searchsorted(pat_lin, lin).astype(np.intp, copy=False)
                    cc["slot"] = slot
                    cc["nnz"] = c_nnz
                    cc["has_dups"] = c_nnz < n_c_ent
                c_nnz = cc["nnz"]
                if cc["has_dups"]:
                    c_csr_data = np.bincount(slot, weights=c_data_arr, minlength=c_nnz).astype(np.float64, copy=False)
                else:
                    c_csr_data = np.empty(c_nnz, dtype=np.float64)
                    c_csr_data[slot] = c_data_arr
                if c_nnz == 0 or not (c_csr_data == 0.0).any():
                    coupling_jacobian = build_canonical_csr_fast(
                        c_csr_data,
                        cc["indices"],
                        cc["indptr"],
                        c_shape,
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    )
            if coupling_jacobian is None:
                coupling_jacobian = coo_matrix(
                    (c_data_arr, (c_rows_arr, c_cols_arr)),
                    shape=c_shape,
                ).tocsr()
                coupling_jacobian.sort_indices()
                if coupling_jacobian.nnz > 0 and (coupling_jacobian.data == 0.0).any():
                    coupling_jacobian.eliminate_zeros()
                else:
                    c_ip_ro = coupling_jacobian.indptr.copy()
                    c_idx_ro = coupling_jacobian.indices.copy()
                    c_ip_ro.flags.writeable = False
                    c_idx_ro.flags.writeable = False
                    self._me_coupling_jac_csr_cache = {
                        "shape": c_shape,
                        "n_ent": n_c_ent,
                        "r_ref": c_rows_arr.copy(),
                        "c_ref": c_cols_arr.copy(),
                        "indptr": c_ip_ro,
                        "indices": c_idx_ro,
                        "slot": None,
                        "nnz": int(c_idx_ro.size),
                        "has_dups": int(c_idx_ro.size) < n_c_ent,
                    }
        n_l_rows = int(local_jacobian.shape[0])
        n_l_nnz = int(local_jacobian.nnz)
        n_c_nnz = int(coupling_jacobian.nnz)
        out_indptr = np.empty(n_l_rows + n_coup_rows + 1, dtype=np.int32)
        out_indptr[: n_l_rows + 1] = local_jacobian.indptr
        out_indptr[n_l_rows + 1 :] = coupling_jacobian.indptr[1:] + n_l_nnz
        out_indices = np.empty(n_l_nnz + n_c_nnz, dtype=np.int32)
        out_data = np.empty(n_l_nnz + n_c_nnz, dtype=np.float64)
        if n_l_nnz > 0:
            out_indices[:n_l_nnz] = local_jacobian.indices
            out_data[:n_l_nnz] = local_jacobian.data
        if n_c_nnz > 0:
            out_indices[n_l_nnz:] = coupling_jacobian.indices
            out_data[n_l_nnz:] = coupling_jacobian.data
        return build_canonical_csr_fast(
            out_data,
            out_indices,
            out_indptr,
            (n_l_rows + n_coup_rows, self.multi_energy_state_count),
            has_sorted_indices=bool(
                getattr(local_jacobian, "has_sorted_indices", False)
                and getattr(coupling_jacobian, "has_sorted_indices", False)
            ),
            has_canonical_format=bool(
                getattr(local_jacobian, "has_canonical_format", False)
                and getattr(coupling_jacobian, "has_canonical_format", False)
            ),
        )

    def _apply_multi_energy_state_bounds(
        self,
        x: np.ndarray,
        ref_x: Optional[np.ndarray] = None,
        *,
        restore_pipe_law: bool = True,
    ) -> np.ndarray:
        if self._multi_energy_voltage_cols.size:
            vc_b = self._multi_energy_voltage_cols
            eff_v_floor = float(self._effective_voltage_min())
            if ref_x is not None and ref_x.size == x.size:
                # 交流电压内点分数保正护栏：防止平启动首步将薄弱母线一步拍死到有效电压下界引发死锁
                v_ref = ref_x[vc_b]
                v_ok_ref = np.isfinite(v_ref) & (v_ref >= eff_v_floor) & (v_ref <= self.voltage_max)
                if v_ok_ref.any():
                    v_lo_f = np.where(v_ok_ref, np.maximum(eff_v_floor, 0.5 * v_ref), eff_v_floor)
                    v_hi_f = np.where(v_ok_ref, np.minimum(self.voltage_max, 1.5 * v_ref), self.voltage_max)
                    x[vc_b] = np.clip(x[vc_b], v_lo_f, v_hi_f)
            x[vc_b] = np.clip(
                x[vc_b],
                eff_v_floor,
                self.voltage_max,
            )
        me_ang_c = getattr(self, "_multi_energy_angle_cols", None)
        if me_ang_c is not None and me_ang_c.size:
            a_lo = float(self.angle_min_rad)
            a_hi = float(self.angle_max_rad)
            if a_lo <= -np.pi + 1.0e-9 and a_hi >= np.pi - 1.0e-9:
                # 交流相角属于 S¹ 圆周流形：超迟滞阈值（±225°）时执行 2π 主值折叠而非截断钉墙，
                # 既避免在 ±180° 处抖动污染 Anderson 加速，又杜绝迭代撞上 ±270° 假墙
                a_vals = x[me_ang_c]
                wrap_lo = max(a_lo + 1.0e-6, -1.25 * np.pi)
                wrap_hi = min(a_hi - 1.0e-6, 1.25 * np.pi)
                over_s1 = np.isfinite(a_vals) & ((a_vals < wrap_lo) | (a_vals > wrap_hi))
                if over_s1.any():
                    a_vals = a_vals.copy()
                    a_vals[over_s1] = np.remainder(a_vals[over_s1] + np.pi, 2.0 * np.pi) - np.pi
                    x[me_ang_c] = a_vals
            else:
                x[me_ang_c] = np.clip(x[me_ang_c], a_lo, a_hi)
        cpl_t_cols = getattr(self, "_multi_energy_coupling_temp_cols", None)
        if cpl_t_cols is not None and cpl_t_cols.size:
            cpl_t_lo, cpl_t_hi = self._multi_energy_coupling_temp_bounds
            x[cpl_t_cols] = np.clip(x[cpl_t_cols], cpl_t_lo, cpl_t_hi)
        if self._multi_energy_fluid_potential_cols.size:
            pot_cols_me = self._multi_energy_fluid_potential_cols
            pot_vals_me = x[pot_cols_me]
            if (pot_vals_me < 1.0e-12).any():
                x[pot_cols_me] = np.maximum(pot_vals_me, 1.0e-12)
        comp_cols = self._multi_energy_fluid_compressible_potential_cols
        if ref_x is not None and comp_cols is not None and comp_cols.size:
            # 可压缩流体（Steam/Gas, u = P^2）防穿零逐分量保正下界，避免多压级节点首步跌入 1e-12 真空奇点
            comp_vals = x[comp_cols]
            comp_floor = np.maximum(1.0e-12, 0.25 * ref_x[comp_cols])
            if (comp_vals < comp_floor).any():
                x[comp_cols] = np.maximum(comp_vals, comp_floor)
        fb_cache = self._me_fluid_bounds_cache
        if fb_cache is not None:
            for sl, lo_f, hi_f, tie_fn in fb_cache:
                sub_x = x[sl]
                np.clip(sub_x, lo_f, hi_f, out=sub_x)
                # 先完成势能保正截断再施加零注入悬空子树绑定与本构恢复，保证流量与最终势能严格一致
                if tie_fn is not None:
                    x[sl] = tie_fn(sub_x, restore_pipe_law=restore_pipe_law)
        else:
            for fname, estimator in self.fluid_estimators.items():
                sl = self.fluid_state_slices.get(fname)
                bounds_fn = getattr(estimator, "state_bounds", None)
                if sl is not None and callable(bounds_fn):
                    try:
                        lo_f, hi_f = bounds_fn(readonly=True)
                    except TypeError:
                        lo_f, hi_f = bounds_fn()
                    if lo_f.size == (sl.stop - sl.start):
                        x[sl] = np.clip(x[sl], lo_f, hi_f)
                        # 先完成势能保正截断再施加零注入悬空子树绑定与本构恢复，保证流量与最终势能严格一致
                        tie_fn = getattr(estimator, "_apply_state_ties", None)
                        if callable(tie_fn):
                            x[sl] = tie_fn(x[sl], restore_pipe_law=restore_pipe_law)
        return x

    def _multi_energy_measurement_residual(
        self,
        z_est: np.ndarray,
        *,
        measurement_rows: Optional[np.ndarray] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        zc = self._me_active_z_rows_cache
        if zc is not None and measurement_rows is zc[0]:
            z = zc[1]
        else:
            rows = None if measurement_rows is None else np.asarray(measurement_rows, dtype=np.int64)
            z = self._multi_energy_z if rows is None else self._multi_energy_z[rows]
        if out is None:
            return z - z_est
        return np.subtract(z, z_est, out=out)

    def _multi_energy_observability_analysis(
        self,
        x: Optional[np.ndarray] = None,
        H=None,
        measurement_rows: Optional[np.ndarray] = None,
    ) -> ObservabilityResult:
        self._prepare_multi_energy_se_layout()
        state = self._multi_energy_initial_state() if x is None else np.asarray(x, dtype=np.float64)
        if measurement_rows is None:
            cpl_dropped = self._multi_energy_coupling_prefilter_dropped
            if cpl_dropped:
                w_all_me = np.asarray(self._multi_energy_weight, dtype=np.float64)
                rows = np.flatnonzero(np.isfinite(w_all_me) & (w_all_me > 0.0)).astype(np.int64, copy=False)
            else:
                rows = np.arange(self.multi_energy_measurement_count, dtype=np.int64)
        else:
            rows = np.asarray(measurement_rows, dtype=np.int64)
        # 0 ms 构造性可观测快检证书：全量活跃行且电侧与所有流体子网均已各自独立满秩可观时，
        # 块对角子网雅可比按行增广（耦合方程不引入新状态列）必然保持全局满列秩，安全跳过全网二分图匹配。
        if (
            H is None
            and int(self.multi_energy_state_count) > 0
            and int(rows.size) == int(self.multi_energy_measurement_count)
            and int(rows.size) >= int(self.multi_energy_state_count)
        ):
            el_ok = True
            if int(self.electric_state_count) > 0:
                obs_el = self._initial_observability_cache or self.observability_result
                if obs_el is None and self._delegate() is not None:
                    obs_el = getattr(self._delegate(), "_initial_observability_cache", None) or getattr(self._delegate(), "observability_result", None)
                el_ok = bool(
                    obs_el is not None
                    and bool(getattr(obs_el, "observable", False))
                    and int(getattr(obs_el, "rank", -1)) == int(self.electric_state_count)
                )
            fl_ok = True
            fl_state_sum = 0
            for f_est_c in self.fluid_estimators.values():
                obs_fc = getattr(f_est_c, "observability", None)
                f_sc = int(getattr(f_est_c, "state_count", 0))
                fl_state_sum += f_sc
                if not (
                    obs_fc is not None
                    and bool(getattr(obs_fc, "observable", False))
                    and int(getattr(obs_fc, "rank", -1)) == f_sc
                ):
                    fl_ok = False
                    break
            has_cpl_pf_drop = bool(self._multi_energy_coupling_prefilter_dropped)
            has_cleared_local_rows = any(
                self._is_new_coupling_control_col(getattr(p, "control_col", -1))
                and (
                    bool(getattr(p, "dependent_measurement_rows", ()))
                    or bool(getattr(p, "heat_power_measurement_rows", ()))
                    or bool(getattr(p, "heat_supply_measurement_rows", ()))
                )
                for p in getattr(self, "multi_energy_se_coupling_plans", ())
            )
            if (
                el_ok
                and fl_ok
                and (not has_cpl_pf_drop)
                and (not has_cleared_local_rows)
                and (int(self.electric_state_count) + fl_state_sum == int(self.multi_energy_state_count))
            ):
                sub_num_def = 0
                sub_struct_cert = False
                if not self._fluid_only:
                    el_obs_c = self._initial_observability_cache
                    if el_obs_c is not None:
                        sub_num_def += int(getattr(el_obs_c, "numeric_deficiency", 0) or 0)
                        sub_struct_cert = sub_struct_cert or bool(getattr(el_obs_c, "structural_certified", False))
                for _fe in self.fluid_estimators.values():
                    _fo = getattr(_fe, "observability", None)
                    if _fo is not None:
                        sub_num_def += int(getattr(_fo, "numeric_deficiency", 0) or 0)
                        sub_struct_cert = sub_struct_cert or bool(getattr(_fo, "structural_certified", False))
                result = enrich_observability_transparency(
                    ObservabilityResult(
                        True,
                        self.multi_energy_state_count,
                        self.multi_energy_state_count,
                        int(rows.size),
                        0,
                        np.asarray([], dtype=np.float64),
                        [],
                        numeric_deficiency=sub_num_def,
                        structural_certified=sub_struct_cert,
                    ),
                    measurement_table=self._multi_energy_measurement_table,
                    pseudo_quota_max=resolve_estimator_pseudo_quota_max(self),
                )
                self.multi_energy_observability_result = result
                self._multi_energy_observability_cache = {
                    "result": result,
                    "x": state.copy(),
                    "H": None,
                    "measurement_rows": rows.copy(),
                }
                return result
        jacobian = self._multi_energy_jacobian_sparse(state) if H is None else H
        if jacobian.shape[0] != rows.size:
            jacobian = jacobian[rows]
        measurement_count = int(rows.size)
        if matrix_is_empty(jacobian):
            result = ObservabilityResult(
                False,
                0,
                self.multi_energy_state_count,
                measurement_count,
                self.multi_energy_state_count,
                np.asarray([], dtype=np.float64),
                [],
            )
        else:
            structural_rank = sparse_structural_rank(jacobian)
            me_ang_obs_cols = np.asarray(getattr(self, "_multi_energy_angle_cols", ()), dtype=np.int64)
            me_unanchored_angles = (
                unanchored_angle_state_indices(jacobian, me_ang_obs_cols)
                if (not self._fluid_only and me_ang_obs_cols.size > 0 and structural_rank == self.multi_energy_state_count)
                else []
            )
            if structural_rank == self.multi_energy_state_count and not me_unanchored_angles:
                result = ObservabilityResult(
                    True,
                    self.multi_energy_state_count,
                    self.multi_energy_state_count,
                    measurement_count,
                    0,
                    np.asarray([], dtype=np.float64),
                    [],
                )
            elif structural_rank == self.multi_energy_state_count and me_unanchored_angles:
                # 结构满秩但交流相角岛缺少参考锚定，按真实缺秩上报
                defic_ang = len(me_unanchored_angles)
                result = ObservabilityResult(
                    False,
                    max(0, self.multi_energy_state_count - defic_ang),
                    self.multi_energy_state_count,
                    measurement_count,
                    defic_ang,
                    np.asarray([], dtype=np.float64),
                    [(int(c), 0.0) for c in me_unanchored_angles],
                )
            else:
                # 跨能域可观测秩明细诊断：先在混合列式本构非退化斜率下评估（消除 q=0 驻点 ∂律/∂q≈q_s/c² 假奇异），
                # 再右乘正定状态特征基准 D_x、左乘正定行二范数归一化 D_row^{-1}（严格保秩且统一跨能域量纲至 O(1)）
                jac_work = jacobian
                if H is None and self.fluid_estimators:
                    saved_iters = {}
                    for fn_k, f_est in self.fluid_estimators.items():
                        saved_iters[fn_k] = getattr(f_est, "_cur_solve_iter", 99)
                        f_est._cur_solve_iter = 1
                    try:
                        jac_work = self._multi_energy_jacobian_sparse(state)
                        if jac_work.shape[0] != rows.size:
                            jac_work = jac_work[rows]
                    finally:
                        for fn_k, f_est in self.fluid_estimators.items():
                            f_est._cur_solve_iter = saved_iters[fn_k]
                if is_sparse_matrix(jac_work) and jac_work.nnz > 0:
                    dx_obs = np.maximum(self._multi_energy_state_base_scales(state), 1.0e-6)
                    jac_eq = jac_work @ diags(dx_obs, format="csr")
                    row_norms = np.sqrt(sparse_row_sq_sum(jac_eq))
                    inv_rn = np.where(row_norms > 0.0, 1.0 / np.maximum(row_norms, 1.0e-30), 1.0)
                    jac_eq = diags(inv_rn, format="csr") @ jac_eq
                else:
                    jac_eq = jac_work
                rank, deficiency, singular_values, weak_states = observability_rank_details(
                    jac_eq,
                    self.multi_energy_state_count,
                )
                result = ObservabilityResult(
                    rank == self.multi_energy_state_count,
                    rank,
                    self.multi_energy_state_count,
                    measurement_count,
                    max(0, deficiency),
                    singular_values,
                    weak_states,
                    numeric_deficiency=max(0, deficiency),
                )
        enrich_observability_transparency(
            result,
            measurement_table=self._multi_energy_measurement_table,
            pseudo_quota_max=resolve_estimator_pseudo_quota_max(self),
        )
        self.multi_energy_observability_result = result
        self._multi_energy_observability_cache = {
            "result": result,
            "x": state.copy(),
            "H": jacobian,
            "measurement_rows": rows.copy(),
        }
        return result

    def _multi_energy_state_base_scales(self, x_ref: Optional[np.ndarray] = None) -> np.ndarray:
        """构造电-气-热-水-蒸汽多能联合状态基准向量 D_x（电侧保持 1.0，流体与耦合变量按物理特征值标幺化）。"""
        n_total = int(self.multi_energy_state_count)
        scales = np.ones(n_total, dtype=np.float64)
        if n_total <= 0:
            return scales
        # 各流体子域直接复用各自物理基准（势能 p^k、受控流量、供回水温度、蒸汽比焓），电侧已是标幺值保持 1.0
        for name, estimator in self.fluid_estimators.items():
            sl = self.fluid_state_slices.get(name)
            if sl is None:
                continue
            sub_fn = getattr(estimator, "state_base_scales", None)
            if callable(sub_fn):
                sub_scales = np.asarray(sub_fn(), dtype=np.float64)
                if sub_scales.size == (sl.stop - sl.start):
                    scales[sl] = np.maximum(sub_scales, 1e-6)
        # 耦合控制状态按初值特征幅值归一（下限 1.0）
        c_sl = getattr(self, "multi_energy_coupling_state_slice", slice(0, 0))
        if c_sl.stop > c_sl.start:
            c_init = getattr(self, "_multi_energy_coupling_state_initial", None)
            if c_init is not None and np.asarray(c_init).size == (c_sl.stop - c_sl.start):
                scales[c_sl] = np.maximum(np.abs(np.asarray(c_init, dtype=np.float64)), 1.0)
            elif x_ref is not None and np.asarray(x_ref).size >= c_sl.stop:
                scales[c_sl] = np.maximum(np.abs(np.asarray(x_ref[c_sl], dtype=np.float64)), 1.0)
        return scales

    def _estimate_multi_energy(
        self,
        *,
        x0: Optional[np.ndarray] = None,
        measurement_rows: Optional[np.ndarray] = None,
        verbose: bool = False,
        final_diagnostics: bool = True,
        observability: Optional[ObservabilityResult] = None,
        _hint_lm_damping: float = 0.0,
        _max_iter_cap: Optional[int] = None,
        _huber_irls_k: Optional[float] = None,
        _skip_terminal_alm: bool = False,
        _allow_bdr_inexact_stop: bool = False,
        _allow_curvature_stall_handoff: bool = False,
        _trial_target_obj: Optional[float] = None,
    ) -> EstimateResult:
        _saved_fl_snaps = {
            fk_e: fest_e.snapshot_runtime_state()
            for fk_e, fest_e in getattr(self, "fluid_estimators", {}).items()
            if hasattr(fest_e, "snapshot_runtime_state")
        }
        _prev_me_z_rows_cache = self._me_active_z_rows_cache
        _prev_me_fluid_bounds_cache = self._me_fluid_bounds_cache
        me_pin_cache_is_shared = True
        me_pin_solver_cache: Dict = {}
        aat_solver = None
        try:
            self._prepare_multi_energy_se_layout()
            # 在单次 _estimate_multi_energy 作用域内预建只读流体状态边界与绑定函数缓存（finally 自动还原），
            # 消除 _apply_multi_energy_state_bounds 每步重复键扫描与数万次数组拷贝
            _fb_items = []
            for _fn_b, _est_b in self.fluid_estimators.items():
                _sl_b = self.fluid_state_slices.get(_fn_b)
                _bfn_b = getattr(_est_b, "state_bounds", None)
                if _sl_b is not None and callable(_bfn_b):
                    try:
                        _lo_b, _hi_b = _bfn_b(readonly=True)
                    except TypeError:
                        _lo_b, _hi_b = _bfn_b()
                    if _lo_b.size == (_sl_b.stop - _sl_b.start):
                        _tfn_b = getattr(_est_b, "_apply_state_ties", None)
                        _fb_items.append((_sl_b, _lo_b, _hi_b, _tfn_b if callable(_tfn_b) else None))
            self._me_fluid_bounds_cache = tuple(_fb_items)
            x = self._multi_energy_initial_state() if x0 is None else np.asarray(x0, dtype=np.float64).copy()
            if x.size != self.multi_energy_state_count:
                raise ValueError(
                    f"multi-energy initial state has {x.size} values; expected {self.multi_energy_state_count}"
                )
            if measurement_rows is None:
                cpl_dropped = self._multi_energy_coupling_prefilter_dropped
                if cpl_dropped:
                    w_all_me = np.asarray(self._multi_energy_weight, dtype=np.float64)
                    rows = np.flatnonzero(np.isfinite(w_all_me) & (w_all_me > 0.0)).astype(np.int64, copy=False)
                else:
                    rows = np.arange(self.multi_energy_measurement_count, dtype=np.int64)
            else:
                rows = np.asarray(measurement_rows, dtype=np.int64)
            # 在单次 _estimate_multi_energy 内部作用域缓存活跃行量测值切片，免去上千次全长花式索引拷贝（finally 自动还原）
            self._me_active_z_rows_cache = (rows, np.ascontiguousarray(self._multi_energy_z[rows], dtype=np.float64))
            _n_me_meas_total = int(self.multi_energy_measurement_count)
            _rows_is_full_identity = bool(
                rows.size == _n_me_meas_total
                and (
                    _n_me_meas_total == 0
                    or (
                        int(rows[0]) == 0
                        and int(rows[-1]) == _n_me_meas_total - 1
                        and np.array_equal(rows, np.arange(_n_me_meas_total, dtype=np.int64))
                    )
                )
            )
            _me_row_slice_cache = [None]

            def _jac_rows_fast(x_vec: np.ndarray) -> csr_matrix:
                """零冗余行抽取多能雅可比：全行恒等零拷贝，子集行按固定稀疏模式复用抽取映射。"""
                H_full = self._multi_energy_jacobian_sparse(x_vec)
                if _rows_is_full_identity and int(H_full.shape[0]) == _n_me_meas_total:
                    return H_full
                if getattr(H_full, "format", None) != "csr":
                    return H_full[rows]
                h_ip = H_full.indptr
                h_idx = H_full.indices
                h_nnz = int(h_idx.size)
                h_shape = H_full.shape
                rc = _me_row_slice_cache[0]
                if (
                    rc is not None
                    and rc[0] == h_shape
                    and rc[1] == h_nnz
                    and (
                        (not h_ip.flags.writeable and rc[2] is h_ip)
                        or (
                            (h_ip.size == 0 or (h_ip[0] == rc[4][0] and h_ip[-1] == rc[4][-1]))
                            and np.array_equal(h_ip, rc[4])
                        )
                    )
                    and (
                        (not h_idx.flags.writeable and rc[3] is h_idx)
                        or (
                            (h_idx.size == 0 or (h_idx[0] == rc[5][0] and h_idx[-1] == rc[5][-1]))
                            and np.array_equal(h_idx, rc[5])
                        )
                    )
                ):
                    _, _, _, _, _, _, sub_ip, sub_idx, src_pos, h_sorted, h_canon = rc
                    sub_dat = H_full.data[src_pos] if src_pos.size else np.empty(0, dtype=np.float64)
                    return build_canonical_csr_fast(
                        sub_dat,
                        sub_idx,
                        sub_ip,
                        (int(rows.size), int(h_shape[1])),
                        has_sorted_indices=h_sorted,
                        has_canonical_format=h_canon,
                    )
                # 首次构建此稀疏模式的向量化行抽取索引映射 src_pos
                r_starts = h_ip[rows]
                r_lens = h_ip[rows + 1] - r_starts
                sub_ip = np.empty(int(rows.size) + 1, dtype=np.int32)
                sub_ip[0] = 0
                np.cumsum(r_lens, out=sub_ip[1:])
                tot_sub = int(sub_ip[-1])
                if tot_sub > 0:
                    nz_r = r_lens > 0
                    src_pos = np.repeat(r_starts[nz_r] - sub_ip[:-1][nz_r], r_lens[nz_r]) + np.arange(tot_sub, dtype=np.intp)
                    sub_idx = np.ascontiguousarray(h_idx[src_pos], dtype=np.int32)
                    sub_dat = np.ascontiguousarray(H_full.data[src_pos], dtype=np.float64)
                else:
                    src_pos = np.empty(0, dtype=np.intp)
                    sub_idx = np.empty(0, dtype=np.int32)
                    sub_dat = np.empty(0, dtype=np.float64)
                sub_ip.flags.writeable = False
                sub_idx.flags.writeable = False
                h_sorted = bool(getattr(H_full, "has_sorted_indices", True))
                h_canon = bool(getattr(H_full, "has_canonical_format", True))
                _me_row_slice_cache[0] = (
                    h_shape,
                    h_nnz,
                    h_ip if not h_ip.flags.writeable else None,
                    h_idx if not h_idx.flags.writeable else None,
                    h_ip.copy(),
                    h_idx.copy(),
                    sub_ip,
                    sub_idx,
                    src_pos,
                    h_sorted,
                    h_canon,
                )
                return build_canonical_csr_fast(
                    sub_dat,
                    sub_idx,
                    sub_ip,
                    (int(rows.size), int(h_shape[1])),
                    has_sorted_indices=h_sorted,
                    has_canonical_format=h_canon,
                )
            observability = observability or self._multi_energy_observability_analysis(
                x,
                measurement_rows=rows,
            )
            cached_H = None
            cache = self._multi_energy_observability_cache
            if cache is not None and cache.get("result") is observability:
                cached_x = np.asarray(cache.get("x"), dtype=np.float64)
                cached_rows = np.asarray(cache.get("measurement_rows"), dtype=np.int64)
                if (
                    cached_x.shape == x.shape
                    and np.array_equal(cached_x, x)
                    and np.array_equal(cached_rows, rows)
                ):
                    cached_H = cache.get("H")

            n_me_state = int(self.multi_energy_state_count)
            target_me_weight = np.asarray(self._multi_energy_weight[rows], dtype=np.float64).copy()
            weight = target_me_weight
            me_dt_slice = np.asarray(self._multi_energy_measurement_table.device_type_code, dtype=np.int16)[rows]
            me_mt_slice = np.asarray(self._multi_energy_measurement_table.meas_type_code, dtype=np.int16)[rows]
            me_zi_local = np.flatnonzero((me_mt_slice == MEAS_TYPE_FLOW_BALANCE) & (target_me_weight > 100.0))
            me_elec_zi_local = np.flatnonzero(
                (
                    np.isin(me_dt_slice, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                    & (target_me_weight >= 1.0e4)
                )
                | (
                    np.isin(me_dt_slice, (DEVICE_TYPE_DCACConverter, DEVICE_TYPE_DCDCConverter))
                    & (me_mt_slice == MEAS_TYPE_P_LOSS_BALANCE)
                    & (target_me_weight > 100.0)
                )
            )
            me_cpl_sl = getattr(self, "multi_energy_coupling_measurement_slice", slice(0, 0))
            me_cpl_zi_local = (
                np.flatnonzero((rows >= int(me_cpl_sl.start)) & (rows < int(me_cpl_sl.stop)) & (target_me_weight > 100.0))
                if int(me_cpl_sl.stop) > int(me_cpl_sl.start)
                else np.empty(0, dtype=np.int64)
            )
            me_bdr_prot_local = (
                self._bad_data_protected_mask(
                    measurement_table_take(self._multi_energy_measurement_table, rows),
                    is_multi_energy=True,
                )
                if (_allow_bdr_inexact_stop or _allow_curvature_stall_handoff)
                else None
            )
            me_tight_local_mask: Optional[np.ndarray] = None
            if _allow_curvature_stall_handoff:
                me_tight_local_mask = np.zeros(rows.size, dtype=bool)
                if me_zi_local.size > 0:
                    me_tight_local_mask[me_zi_local] = True
                if me_elec_zi_local.size > 0:
                    me_tight_local_mask[me_elec_zi_local] = True
                if me_cpl_zi_local.size > 0:
                    me_tight_local_mask[me_cpl_zi_local] = True
                if me_bdr_prot_local is not None and me_bdr_prot_local.size == rows.size:
                    me_tight_local_mask |= me_bdr_prot_local
            me_curv_stall_streak = 0
            me_curv_stall_exited = False
            me_obj_window: List[float] = []
            me_zi_softened = bool(me_zi_local.size > 0)
            if me_zi_softened and x0 is not None and _huber_irls_k is None:
                # 外部热启动（如 BDR 中间批删重估）若流体势场已拉开压差且零注入基本闭合，
                # 严禁将全网数万个已闭合零注入一刀切降权 500 倍破坏守恒流形导致限步试算目标暴涨误拒
                warm_pot_spread = True
                warm_zi_ok = True
                for fk_w, fest_w in self.fluid_estimators.items():
                    sl_w = self.fluid_state_slices.get(fk_w)
                    if sl_w is not None and fest_w.n_potential > 1:
                        pot_w = x[sl_w][: fest_w.n_potential]
                        if float(np.ptp(pot_w)) <= 1.0e-6 * max(float(np.median(np.abs(pot_w))), 1.0):
                            warm_pot_spread = False
                            break
                if warm_pot_spread:
                    ze_w_chk = self._evaluate_multi_energy(x)[rows]
                    res_w_chk = np.empty(rows.size, dtype=np.float64)
                    self._multi_energy_measurement_residual(ze_w_chk, measurement_rows=rows, out=res_w_chk)
                    f_ref_w = 1.0
                    for fk_w, fest_w in self.fluid_estimators.items():
                        sl_w = self.fluid_state_slices.get(fk_w)
                        if sl_w is not None:
                            _, fl_w_arr, _ = fest_w._flow_state_arrays(x[sl_w], need_derivative=False)
                            if fl_w_arr.size:
                                f_ref_w = max(f_ref_w, float(np.percentile(np.abs(fl_w_arr), 80)))
                    max_zi_w_rel = float(np.max(np.abs(res_w_chk[me_zi_local]))) / max(f_ref_w, 1.0)
                    if np.isfinite(max_zi_w_rel) and max_zi_w_rel <= 0.25:
                        me_zi_softened = False
                    else:
                        warm_zi_ok = False
                if not warm_pot_spread or not warm_zi_ok:
                    me_zi_softened = True
            if me_zi_softened:
                weight = target_me_weight.copy()
                weight[me_zi_local] = np.minimum(
                    target_me_weight[me_zi_local],
                    np.maximum(50.0, 2.0e-3 * target_me_weight[me_zi_local]),
                )
            uniform_weight = self._uniform_weight(weight)
            weights_are_uniform = uniform_weight is not None
            weighted_residual = None if weights_are_uniform else np.empty_like(weight)
            # CholmodAAtNormalEquationSolver 内部已遵守 get_linear_solver_preference() 并在无 MKL/CHOLMOD 时
            # 自动回退至标幺列均衡 SuperLU，因此 n>=64 始终启用该标幺管线以维持多能数值条件数
            use_aat = n_me_state >= 64
            shared_aat_holder = self._bdr_shared_aat_holder
            if use_aat and isinstance(shared_aat_holder, dict):
                aat_solver = shared_aat_holder.get("solver")
                if aat_solver is None or not aat_solver.has_usable_backend():
                    if aat_solver is not None and hasattr(aat_solver, "_reset_pardiso"):
                        try:
                            aat_solver._reset_pardiso()
                        except Exception:
                            pass
                    aat_solver = CholmodAAtNormalEquationSolver(
                        assume_fixed_pattern=False, ordering_method="auto", multi_solve=True
                    )
                    shared_aat_holder["solver"] = aat_solver
                elif hasattr(aat_solver, "reset_undamped_prediction_state"):
                    aat_solver.reset_undamped_prediction_state()
            else:
                aat_solver = (
                    CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto", multi_solve=True)
                    if use_aat
                    else None
                )
            aat_plan: Optional[CholmodAAtNormalEquationPlan] = None
            normal_solver = NormalEquationSolver(assume_fixed_pattern=False)
            normal_pattern = None
            z_est = np.empty(rows.size, dtype=np.float64)
            residual = np.empty_like(z_est)
            candidate_z_est = np.empty_like(z_est)
            candidate_residual = np.empty_like(z_est)
            converged = False
            objective = np.inf
            residual_inf = np.inf
            max_correction = np.inf
            conv_tag_me = [None]  # 收敛判据分类：False=严格判据（修正量/统计驻点证书）接受，True=驻点/停滞判据接受
            scaled_correction = np.inf
            iteration = 0
            H = None
            gain = None
            evaluated_at_final_x = False
            z_est_valid = False
            if verbose:
                _print_iteration_header()

            me_v_cols = np.asarray(getattr(self, "_multi_energy_voltage_cols", np.asarray([], dtype=np.int64)), dtype=np.int64)
            me_a_cols = np.asarray(getattr(self, "_multi_energy_angle_cols", np.asarray([], dtype=np.int64)), dtype=np.int64)
            me_v_min = float(self._effective_voltage_min())
            me_v_max = float(self.voltage_max)
            me_a_min = float(self.angle_min_rad)
            me_a_max = float(self.angle_max_rad)

            me_fluid_bound_slices: List[Tuple[slice, np.ndarray, np.ndarray]] = []
            for fname, estimator in self.fluid_estimators.items():
                sl = self.fluid_state_slices.get(fname)
                bounds_fn = getattr(estimator, "state_bounds", None)
                if sl is not None and callable(bounds_fn):
                    lo_f, hi_f = bounds_fn()
                    if lo_f.size == (sl.stop - sl.start):
                        me_fluid_bound_slices.append((sl, lo_f, hi_f))
            me_box_lo = np.full(n_me_state, -np.inf, dtype=np.float64)
            me_box_hi = np.full(n_me_state, np.inf, dtype=np.float64)
            if me_v_cols.size:
                me_box_lo[me_v_cols] = me_v_min
                me_box_hi[me_v_cols] = float(self.voltage_max)
            me_ang_box = getattr(self, "_multi_energy_angle_cols", None)
            if me_ang_box is not None and me_ang_box.size:
                if not (float(self.angle_min_rad) <= -np.pi + 1.0e-9 and float(self.angle_max_rad) >= np.pi - 1.0e-9):
                    me_box_lo[me_ang_box] = float(self.angle_min_rad)
                    me_box_hi[me_ang_box] = float(self.angle_max_rad)
            cpl_t_box = getattr(self, "_multi_energy_coupling_temp_cols", None)
            if cpl_t_box is not None and cpl_t_box.size:
                c_lo_b, c_hi_b = self._multi_energy_coupling_temp_bounds
                me_box_lo[cpl_t_box] = float(c_lo_b)
                me_box_hi[cpl_t_box] = float(c_hi_b)
            for sl_b, lo_fb, hi_fb in me_fluid_bound_slices:
                me_box_lo[sl_b] = np.maximum(me_box_lo[sl_b], lo_fb)
                me_box_hi[sl_b] = np.minimum(me_box_hi[sl_b], hi_fb)
            if self._multi_energy_fluid_potential_cols.size:
                me_box_lo[self._multi_energy_fluid_potential_cols] = np.maximum(
                    me_box_lo[self._multi_energy_fluid_potential_cols], 1.0e-12
                )
            x = self._apply_multi_energy_state_bounds(x)
            me_state_scales = self._multi_energy_state_base_scales(x)
            if (not self.flat_start) and (x0 is None):
                severe_warm = False
                if me_v_cols.size:
                    vp_w = x[me_v_cols]
                    if float(vp_w.min()) < 0.88 or float(vp_w.max()) > 1.12:
                        severe_warm = True
                if (not severe_warm) and me_a_cols.size:
                    ap_w = x[me_a_cols]
                    if float(np.max(np.abs(ap_w))) > 0.20:
                        severe_warm = True
                x_flat_me = x.copy()
                el_sl = getattr(self, "electric_state_slice", slice(0, 0))
                if el_sl.stop > el_sl.start and not self._fluid_only:
                    deleg_f = self._delegate()
                    x_flat_me[el_sl] = (
                        deleg_f.initial_state(flat=True)
                        if deleg_f is not None
                        else self.initial_state(flat=True)
                    )
                for fname, f_est in self.fluid_estimators.items():
                    f_sl = self.fluid_state_slices.get(fname)
                    if f_sl is not None and f_sl.stop > f_sl.start:
                        x_flat_me[f_sl] = f_est.initial_state(flat_start=True)
                        if not severe_warm:
                            fl_diff = np.max(np.abs(x[f_sl] - x_flat_me[f_sl]) / np.maximum(me_state_scales[f_sl], 1.0))
                            if float(fl_diff) > 0.25:
                                severe_warm = True
                if severe_warm:
                    x_flat_me = self._apply_multi_energy_state_bounds(x_flat_me)
                    real_m = (
                        (target_me_weight > 0.0)
                        & (me_mt_slice != MEAS_TYPE_FLOW_BALANCE)
                        & (~np.isin(me_dt_slice, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
                        & (target_me_weight <= 1.0e6)
                    )
                    if np.any(real_m):
                        r_w = self._multi_energy_measurement_residual(self._evaluate_multi_energy(x)[rows], measurement_rows=rows)
                        r_f = self._multi_energy_measurement_residual(self._evaluate_multi_energy(x_flat_me)[rows], measurement_rows=rows)
                        w_rm = target_me_weight[real_m]
                        obj_w_r = float(np.dot(w_rm, r_w[real_m] * r_w[real_m]))
                        obj_f_r = float(np.dot(w_rm, r_f[real_m] * r_f[real_m]))
                        wr_w = np.sqrt(w_rm) * np.abs(r_w[real_m])
                        wr_f = np.sqrt(w_rm) * np.abs(r_f[real_m])
                        q75_w = float(np.percentile(wr_w, 75))
                        q75_f = float(np.percentile(wr_f, 75))
                        med_w = float(np.median(wr_w))
                        med_f = float(np.median(wr_f))
                        k85_me = max(1, int(0.85 * wr_w.size))
                        trim_w = float(np.mean(np.partition(wr_w, k85_me - 1)[:k85_me] ** 2))
                        trim_f = float(np.mean(np.partition(wr_f, k85_me - 1)[:k85_me] ** 2))
                        if np.isfinite(obj_f_r) and (
                            (obj_w_r > 8.0 * max(obj_f_r, 1.0) and obj_w_r > 1.0e3)
                            or (q75_w > 1.8 * max(q75_f, 1.5) and q75_w > 6.0)
                            or (trim_w > 3.0 * max(trim_f, 1.5) and trim_w > 12.0)
                            or (med_w > 1.45 * max(med_f, 1.0) and med_w > 3.0)
                        ):
                            x = x_flat_me
                            me_state_scales = self._multi_energy_state_base_scales(x)
                            cached_H = None

            for _fk_m0, _fest_m0 in self.fluid_estimators.items():
                _fest_m0._frozen_restore_mask = None
                _fest_m0._pipe_law_cliff_guard = None
                _fest_m0._pipe_law_secant_q = None
                _fest_m0._invalidate_phys_eval_cache()
                _fest_m0._cur_solve_iter = 1
                _fsl_m0 = self.fluid_state_slices.get(_fk_m0)
                if _fsl_m0 is not None and _fest_m0._mixed_active():
                    _fest_m0._refresh_pipe_law_sigma(x[_fsl_m0])
                    cached_H = None

            me_non_pot_mask = np.ones(n_me_state, dtype=bool)
            if self._multi_energy_fluid_potential_cols.size:
                me_non_pot_mask[self._multi_energy_fluid_potential_cols] = False
            c_sl_np = getattr(self, "multi_energy_coupling_state_slice", slice(0, 0))
            if c_sl_np.stop > c_sl_np.start:
                me_non_pot_mask[c_sl_np] = False
            me_flat_abs_ref = np.maximum(np.maximum(1.0, me_state_scales), np.abs(x))
            for _fk_r, _fest_r in self.fluid_estimators.items():
                _fsl_r = self.fluid_state_slices.get(_fk_r)
                if _fsl_r is not None and _fsl_r.stop > _fsl_r.start:
                    _f_flat_r = _fest_r.initial_state(flat_start=True)
                    if _f_flat_r.size == (_fsl_r.stop - _fsl_r.start):
                        me_flat_abs_ref[_fsl_r] = np.maximum(
                            np.maximum(1.0, me_state_scales[_fsl_r]),
                            np.abs(_f_flat_r),
                        )

            def _me_pot_dyn_ratio(state_vec: np.ndarray) -> np.ndarray:
                grow_r = np.abs(state_vec) / me_flat_abs_ref
                for _fk_s, _fest_s in self.fluid_estimators.items():
                    _sl_s = self.fluid_state_slices.get(_fk_s)
                    if _sl_s is not None and _fest_s.n_potential > 0:
                        _pot_sl = slice(_sl_s.start, _sl_s.start + _fest_s.n_potential)
                        _sub_max_g = float(np.max(grow_r[_pot_sl]))
                        if _sub_max_g > 2.0:
                            grow_r[_pot_sl] = np.maximum(grow_r[_pot_sl], 0.5 * _sub_max_g)
                return grow_r

            cpl_t_cols_me = getattr(self, "_multi_energy_coupling_temp_cols", np.empty(0, dtype=np.int64))
            cpl_t_lo_me, cpl_t_hi_me = self._multi_energy_coupling_temp_bounds
            me_th_col_mask = np.zeros(n_me_state, dtype=bool)
            me_pf_col_mask = np.zeros(n_me_state, dtype=bool)
            me_reg_cpl_flow_mask = np.zeros(n_me_state, dtype=bool)
            # 逐支路水力本构物理通流不变量步长底线：对混合列式无源支路 q_e，取 c_e * sqrt(pi_base)，
            # 保证无论管径相差多少数量级，单步流量变化引发的本构压降增量恒为 Δ(q²/c²) ≤ O(pi_base)
            me_flow_step_floor = np.zeros(n_me_state, dtype=np.float64)
            for _fk_th, _fest_th in self.fluid_estimators.items():
                _sl_th = self.fluid_state_slices.get(_fk_th)
                _th_off = int(getattr(_fest_th, "base_supply_temperature", _fest_th.n_potential))
                if _sl_th is not None:
                    if _fest_th.state_count > _th_off:
                        me_th_col_mask[_sl_th.start + _th_off : _sl_th.stop] = True
                    _n_pf_th = int(getattr(_fest_th, "n_passive_flow", 0))
                    if _n_pf_th > 0 and _fest_th._mixed_active():
                        _fnet_th = _fest_th.network
                        _pe_th = np.asarray(_fnet_th.passive_edge_pos, dtype=np.int64)
                        if _pe_th.size == _n_pf_th:
                            _pi_b_th, _ = _fest_th._pipe_law_parameters()
                            _c_th = np.maximum(np.asarray(_fnet_th.edge_conductance[_pe_th], dtype=np.float64), 1.0e-12)
                            # 与 alm_projection_state_scales 对齐物理额定压降系数 0.1*pi_base，
                            # 严格保证 1.5 倍单步流量增量引起的本构压降 <= 0.225*pi_base，杜绝高压气/汽网首步过冲穿零
                            _q_phys_th = _c_th * float(np.sqrt(max(0.1 * float(_pi_b_th), 1.0e-6)))
                            _pf_c0 = _sl_th.start + int(getattr(_fest_th, "base_passive_flow", _fest_th.n_potential))
                            me_flow_step_floor[_pf_c0 : _pf_c0 + _n_pf_th] = _q_phys_th
                            me_pf_col_mask[_pf_c0 : _pf_c0 + _n_pf_th] = True
            if cpl_t_cols_me.size > 0:
                me_th_col_mask[cpl_t_cols_me[(cpl_t_cols_me >= 0) & (cpl_t_cols_me < n_me_state)]] = True
            # 耦合层非温度状态（CHP/P2H/电锅炉/制氢等线性耦合流量与热功率）亦豁免非线性 1.5 步长截断
            _cpl_sl_step = getattr(self, "multi_energy_coupling_state_slice", slice(0, 0))
            if _cpl_sl_step.stop > _cpl_sl_step.start:
                _cpl_idx_step = np.arange(max(0, int(_cpl_sl_step.start)), min(n_me_state, int(_cpl_sl_step.stop)), dtype=np.int64)
                me_reg_cpl_flow_mask[_cpl_idx_step] = ~me_th_col_mask[_cpl_idx_step]
            # 预提取多能流电侧线性辅助子块（零阻抗开关电流 + 发电/负荷显式功率 + 交直流混联辅助列），
            # 供受阻时新点精确 Golub-Pereyra 变分投影，并在非线性步长限幅中豁免线性辅助变量杜绝匀速龟爬
            me_el_pq_cols = np.empty(0, dtype=np.int64)
            me_el_sw_n = 0
            me_el_sw_re0 = 0
            me_el_sw_im0 = 0
            me_el_sw_i_pos = np.empty(0, dtype=np.int64)
            me_ac_sub_gp = self._ac_sub_estimator if (not self._fluid_only and int(self.electric_state_slice.start) == 0) else None
            if me_ac_sub_gp is not None:
                _pq_parts_me = []
                _ac_pq0 = int(getattr(me_ac_sub_gp, "base_switch_re", getattr(me_ac_sub_gp, "base_gen_p", me_ac_sub_gp.n_state)))
                if int(me_ac_sub_gp.n_state) > _ac_pq0:
                    _pq_parts_me.append(np.arange(_ac_pq0, int(me_ac_sub_gp.n_state), dtype=np.int64))
                _el_end_gp = int(self.electric_state_slice.stop)
                _hyb_s_gp = int(getattr(self, "hybrid_state_start", _el_end_gp))
                if _el_end_gp > _hyb_s_gp and self._delegate() is None:
                    _pq_parts_me.append(np.arange(_hyb_s_gp, _el_end_gp, dtype=np.int64))
                if _pq_parts_me:
                    me_el_pq_cols = np.concatenate(_pq_parts_me)
                me_el_sw_n = int(getattr(me_ac_sub_gp, "n_switch_current", 0))
                me_el_sw_re0 = int(getattr(me_ac_sub_gp, "base_switch_re", 0))
                me_el_sw_im0 = int(getattr(me_ac_sub_gp, "base_switch_im", 0))
                if me_el_sw_n > 0:
                    me_el_sw_i_pos = np.asarray(getattr(me_ac_sub_gp, "zero_current_i", ()), dtype=np.int64)
            me_el_lin_mask = np.zeros(n_me_state, dtype=bool)
            if me_el_pq_cols.size > 0:
                me_el_lin_mask[me_el_pq_cols[(me_el_pq_cols >= 0) & (me_el_pq_cols < n_me_state)]] = True
            # 同步豁免纯直流子域中的线性功率辅助列（仅保留直流电压参与非线性步长限幅）
            me_dc_sub_gp = self._dc_sub_estimator if (not self._fluid_only) else None
            if me_dc_sub_gp is not None:
                _dc_off_gp = int(getattr(self, "dc_state_start", 0)) if self._delegate() is None else int(self.electric_state_slice.start)
                _dc_v_cnt = int(getattr(me_dc_sub_gp, "n_nodes", getattr(me_dc_sub_gp, "n_state", 0)))
                _dc_tot_cnt = int(getattr(me_dc_sub_gp, "n_state", _dc_v_cnt))
                if _dc_tot_cnt > _dc_v_cnt and (_dc_off_gp + _dc_tot_cnt) <= int(self.electric_state_slice.stop):
                    me_el_lin_mask[_dc_off_gp + _dc_v_cnt : _dc_off_gp + _dc_tot_cnt] = True
            me_core_step_mask = (~me_th_col_mask) & (~me_pf_col_mask) & (~me_el_lin_mask)
            me_el_gp_solver: Optional[CholmodAAtNormalEquationSolver] = None
            tbal_g_me = self._multi_energy_tbal_global_mask
            hyd_c_me = self._multi_energy_fluid_hyd_col_mask
            me_tbal_row_mask: Optional[np.ndarray] = None
            if (
                tbal_g_me is not None
                and hyd_c_me is not None
                and tbal_g_me.size == self.multi_energy_measurement_count
                and hyd_c_me.size == n_me_state
            ):
                sub_tb = tbal_g_me[rows]
                if bool(np.any(sub_tb)) and bool(np.any(hyd_c_me)):
                    me_tbal_row_mask = sub_tb

            def _me_state_out_of_bounds(state_vec: np.ndarray) -> bool:
                if not np.all(np.isfinite(state_vec)):
                    return True
                if me_v_cols.size:
                    v_part = state_vec[me_v_cols]
                    if float(v_part.min()) < me_v_min or float(v_part.max()) > me_v_max:
                        return True
                if me_a_cols.size:
                    a_part = state_vec[me_a_cols]
                    if float(a_part.min()) < me_a_min or float(a_part.max()) > me_a_max:
                        return True
                if cpl_t_cols_me.size:
                    ct_part = state_vec[cpl_t_cols_me]
                    if float(ct_part.min()) < cpl_t_lo_me - 1e-6 or float(ct_part.max()) > cpl_t_hi_me + 1e-6:
                        return True
                for sl, lo_f, hi_f in me_fluid_bound_slices:
                    f_part = state_vec[sl]
                    if bool(np.any(f_part < lo_f - 1e-6)) or bool(np.any(f_part > hi_f + 1e-6)):
                        return True
                return False
            # 辅助护栏与倍增驻点门限基准容差：防止用户放宽 tol（如 1e-5）时被 10x~5000x 倍率线性放大引发粗态伪收敛或早退
            tol_guard = min(float(self.tol), 1.0e-7)
            if me_zi_softened or me_elec_zi_local.size > 0:
                H_me_init = cached_H if cached_H is not None else _jac_rows_fast(x)
                H_me_csr = H_me_init if getattr(H_me_init, "format", None) == "csr" else H_me_init.tocsr()
                H_me_pu = H_me_csr.copy()
                if H_me_pu.nnz > 0:
                    H_me_pu.data = H_me_csr.data * me_state_scales[H_me_csr.indices]
                me_init_sq = sparse_row_sq_sum(H_me_pu)
                me_ctrl_s_init = int(self.multi_energy_control_measurement_slice.start)
                me_real_mask = (rows < me_ctrl_s_init) & (me_mt_slice != MEAS_TYPE_PIPE_LAW) & (me_mt_slice != MEAS_TYPE_REG_LAW)
                if me_zi_local.size > 0:
                    me_real_mask[me_zi_local] = False
                if me_elec_zi_local.size > 0:
                    me_real_mask[me_elec_zi_local] = False
                me_real_e = target_me_weight[me_real_mask] * me_init_sq[me_real_mask]
                me_valid_e = me_real_e[np.isfinite(me_real_e) & (me_real_e > 1e-12) & (me_real_e < 1e13)]
                me_soft_ref_e = (
                    max(float(np.percentile(me_valid_e, 85)), 0.25 * float(np.max(me_valid_e)))
                    if me_valid_e.size
                    else 100.0
                )
                # 跨能域法方程条件数安全封顶：仅限制超低阻电侧紧平衡罚项在主牛顿循环中的标幺刚度比（流体零注入平启动含零压差瞬态高导数，严禁永久压低其目标紧权重）
                me_el_zi_capped = False
                if me_elec_zi_local.size > 0:
                    me_cond_e_cap = min(max(1.0e5 * max(me_soft_ref_e, 100.0), 1.0e8), 2.5e10)
                    el_zi_sq = np.maximum(me_init_sq[me_elec_zi_local], 1.0e-12)
                    over_cond_m = (target_me_weight[me_elec_zi_local] * el_zi_sq) > me_cond_e_cap
                    if np.any(over_cond_m):
                        ov_loc = me_elec_zi_local[over_cond_m]
                        target_me_weight[ov_loc] = np.minimum(
                            target_me_weight[ov_loc],
                            np.maximum(1.0, me_cond_e_cap / el_zi_sq[over_cond_m]),
                        )
                        me_el_zi_capped = True
                        if not me_zi_softened:
                            weight = target_me_weight
                elec_flat_soft_loc = np.empty(0, dtype=np.int64)
                if x0 is None and _huber_irls_k is None and me_elec_zi_local.size > 0:
                    el_sq_init = np.maximum(me_init_sq[me_elec_zi_local], 1.0e-12)
                    el_spike_m = (target_me_weight[me_elec_zi_local] * el_sq_init) > (500.0 * max(me_soft_ref_e, 100.0))
                    if np.any(el_spike_m):
                        elec_flat_soft_loc = me_elec_zi_local[el_spike_m]
                if me_zi_softened:
                    me_zi_max_e = float(np.max(target_me_weight[me_zi_local] * me_init_sq[me_zi_local]))
                    is_me_short_alm_polish = (
                        (x0 is not None)
                        and (_max_iter_cap is not None and int(_max_iter_cap) <= 6)
                        and (not _skip_terminal_alm)
                        and (_huber_irls_k is None)
                    )
                    if is_me_short_alm_polish or ((x0 is not None) and np.isfinite(me_zi_max_e) and me_zi_max_e <= 5000.0 * max(me_soft_ref_e, 100.0)):
                        weight = target_me_weight
                        me_zi_softened = False
                    elif x0 is not None:
                        # 外部热启动仅对自身刚度超阈的极少数近零压差奇异零注入行做局部封顶软化，保持其余正常零注入紧权重不变
                        me_zi_sq = np.maximum(me_init_sq[me_zi_local], 1e-12)
                        me_zi_row_e = target_me_weight[me_zi_local] * me_zi_sq
                        me_spike_cap = 5000.0 * max(me_soft_ref_e, 100.0)
                        me_spike_m = me_zi_row_e > me_spike_cap
                        if np.any(me_spike_m):
                            weight = target_me_weight.copy()
                            sp_loc = me_zi_local[me_spike_m]
                            weight[sp_loc] = np.minimum(
                                target_me_weight[sp_loc],
                                np.maximum(1.0, (500.0 * max(me_soft_ref_e, 100.0)) / me_zi_sq[me_spike_m]),
                            )
                        else:
                            weight = target_me_weight
                            me_zi_softened = False
                    else:
                        weight = target_me_weight.copy()
                        weight[me_zi_local] = np.minimum(
                            target_me_weight[me_zi_local],
                            np.maximum(1e-12, (0.15 * me_soft_ref_e) / np.maximum(me_init_sq[me_zi_local], 1e-12)),
                        )
                        if elec_flat_soft_loc.size > 0:
                            weight[elec_flat_soft_loc] = np.minimum(
                                target_me_weight[elec_flat_soft_loc],
                                np.maximum(1.0, (50.0 * max(me_soft_ref_e, 100.0)) / np.maximum(me_init_sq[elec_flat_soft_loc], 1e-12)),
                            )
                elif elec_flat_soft_loc.size > 0:
                    weight = target_me_weight.copy()
                    weight[elec_flat_soft_loc] = np.minimum(
                        target_me_weight[elec_flat_soft_loc],
                        np.maximum(1.0, (50.0 * max(me_soft_ref_e, 100.0)) / np.maximum(me_init_sq[elec_flat_soft_loc], 1e-12)),
                    )
                    me_zi_softened = True
                uniform_weight = self._uniform_weight(weight)
                weights_are_uniform = uniform_weight is not None
                weighted_residual = None if weights_are_uniform else np.empty_like(weight)

            me_pipe_law_mask = me_mt_slice == MEAS_TYPE_PIPE_LAW
            has_me_pipe_law = bool(np.any(me_pipe_law_mask))
            me_hard_eq_base = (
                me_pipe_law_mask
                | (me_mt_slice == MEAS_TYPE_FLOW_BALANCE)
                | np.isin(me_dt_slice, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
            )

            # 按物理同质子块切分多能状态切片，并预绑定所属流体子域键与被动管道区间，免去每步重复切片查找与双遍 np.median
            me_damp_blocks: List[Tuple[slice, Optional[str]]] = []
            me_fluid_pot_specs: List[Tuple[str, int, int]] = []
            me_passive_flow_specs: List[Tuple[str, Any, int, int]] = []
            if int(self.electric_state_slice.stop) > int(self.electric_state_slice.start):
                me_damp_blocks.append((self.electric_state_slice, None))
            for _fk_db, _fest_db in self.fluid_estimators.items():
                _sl_db = self.fluid_state_slices.get(_fk_db)
                if _sl_db is None:
                    continue
                _b0 = int(_sl_db.start)
                _n_pot = int(_fest_db.n_potential)
                if _n_pot > 0:
                    _p_end = min(n_me_state, _b0 + _n_pot)
                    me_damp_blocks.append((slice(_b0, _b0 + _n_pot), _fk_db))
                    if _p_end > _b0:
                        me_fluid_pot_specs.append((_fk_db, _b0, _p_end))
                _b_pf = int(getattr(_fest_db, "base_passive_flow", _n_pot))
                _b_ts = int(getattr(_fest_db, "base_supply_temperature", _fest_db.state_count))
                if _b_pf > _n_pot:
                    me_damp_blocks.append((slice(_b0 + _n_pot, _b0 + _b_pf), _fk_db))
                if _b_ts > _b_pf:
                    me_damp_blocks.append((slice(_b0 + _b_pf, _b0 + _b_ts), _fk_db))
                if int(_fest_db.state_count) > _b_ts:
                    me_damp_blocks.append((slice(_b0 + _b_ts, int(_sl_db.stop)), _fk_db))
                _n_pf_spec = int(getattr(_fest_db, "n_passive_flow", 0))
                if _n_pf_spec > 0:
                    _c0_pf = _b0 + _b_pf
                    _c1_pf = _b0 + _b_ts
                    if _c1_pf <= n_me_state and (_c1_pf - _c0_pf) == _n_pf_spec:
                        me_passive_flow_specs.append((_fk_db, _fest_db, _c0_pf, _c1_pf))
            if int(self.multi_energy_coupling_state_slice.stop) > int(self.multi_energy_coupling_state_slice.start):
                me_damp_blocks.append((self.multi_energy_coupling_state_slice, None))

            # 预编译静态分块元数据供 C++17 单遍无分配阻尼度量核使用（免每步 15+ 次 Python np.median）
            _me_pot_keys: List[str] = [fk for fk, _, _ in me_fluid_pot_specs]
            _me_pot_key_to_idx: Dict[str, int] = {fk: idx for idx, fk in enumerate(_me_pot_keys)}
            _me_pot_span_to_idx: Dict[Tuple[int, int], int] = {
                (p0, p1): idx for idx, (_, p0, p1) in enumerate(me_fluid_pot_specs)
            }
            _me_pot_starts = np.array([p0 for _, p0, _ in me_fluid_pot_specs], dtype=np.int32)
            _me_pot_stops = np.array([p1 for _, _, p1 in me_fluid_pot_specs], dtype=np.int32)
            _me_blk_starts = np.array([int(sl.start) for sl, _ in me_damp_blocks], dtype=np.int32)
            _me_blk_stops = np.array([int(sl.stop) for sl, _ in me_damp_blocks], dtype=np.int32)
            _me_blk_owner_pot = np.array(
                [_me_pot_key_to_idx.get(fk, -1) if fk is not None else -1 for _, fk in me_damp_blocks],
                dtype=np.int32,
            )
            _me_blk_pot_idx = np.array(
                [
                    _me_pot_span_to_idx.get((int(sl.start), int(sl.stop)), -1)
                    if (isinstance(sl, slice) and sl.step is None)
                    else -1
                    for sl, _ in me_damp_blocks
                ],
                dtype=np.int32,
            )
            _me_pot_med_buf = np.empty(len(_me_pot_keys), dtype=np.float64)
            _me_pot_has_buf = np.empty(len(_me_pot_keys), dtype=np.uint8)

            def _me_domain_consistent_damp_diag(d_m_in: np.ndarray, diag_full_in: np.ndarray) -> np.ndarray:
                """约束感知分域一致阻尼度量：
                1) 有真实量测或伪量测支撑的列（d_m > 1e-6）严格保留其真实量测曲率 d_m，绝不被硬约束罚权放大锁喉，也不抬升伪量测；
                2) 完全无量测覆盖的纯硬约束盲区列（d_m <= 1e-6 且活跃）按同物理子块受测列的中位量测曲率施加统一标幺信赖域底线
                   （若整块纯盲则优先参考所属流体子域势能块的中位量测曲率），彻底杜绝盲区近奇异节点/管道因阻尼塌缩或硬罚权锁喉。
                """
                if NATIVE_ME_DAMP_DIAG is not None and IS_NATIVE_KERNELS_AVAILABLE():
                    out_nat = np.empty(int(d_m_in.size), dtype=np.float64)
                    if NATIVE_ME_DAMP_DIAG(
                        d_m_in,
                        diag_full_in,
                        _me_pot_starts,
                        _me_pot_stops,
                        _me_blk_starts,
                        _me_blk_stops,
                        _me_blk_owner_pot,
                        _me_blk_pot_idx,
                        out_nat,
                        _me_pot_med_buf,
                        _me_pot_has_buf,
                    ):
                        fluid_pot_ref_nat: Dict[str, Optional[float]] = {
                            _me_pot_keys[i]: (float(_me_pot_med_buf[i]) if _me_pot_has_buf[i] else None)
                            for i in range(len(_me_pot_keys))
                        }
                        return _me_passive_flow_damp_floor(
                            out_nat, d_m_in, fluid_pot_ref=fluid_pot_ref_nat, inplace=True
                        )
                out_d = np.maximum(d_m_in, 1.0e-8 * diag_full_in)
                fluid_pot_ref: Dict[str, Optional[float]] = {}
                pot_slice_ref: Dict[Tuple[int, int], Optional[float]] = {}
                for _fk_pr, _p0_pr, _p1_pr in me_fluid_pot_specs:
                    _dm_p = d_m_in[_p0_pr:_p1_pr]
                    _pos_p = _dm_p > 1.0e-6
                    _med_pr = float(np.median(_dm_p[_pos_p])) if bool(np.any(_pos_p)) else None
                    fluid_pot_ref[_fk_pr] = _med_pr
                    pot_slice_ref[(_p0_pr, _p1_pr)] = _med_pr
                for _sl_b, _fk_owner in me_damp_blocks:
                    _dm_s = d_m_in[_sl_b]
                    _dg_s = diag_full_in[_sl_b]
                    if _dm_s.size == 0:
                        continue
                    _sl_key = (int(_sl_b.start), int(_sl_b.stop)) if isinstance(_sl_b, slice) and _sl_b.step is None else None
                    if _sl_key is not None and _sl_key in pot_slice_ref:
                        _med_cached = pot_slice_ref[_sl_key]
                        _has_pos = _med_cached is not None
                    else:
                        _pos = _dm_s > 1.0e-6
                        _has_pos = bool(np.any(_pos))
                        _med_cached = float(np.median(_dm_s[_pos])) if _has_pos else None
                    if _has_pos:
                        _med_b = float(_med_cached)
                        # 尺度不变相对信息盲区判据：受硬等式强耦合（diag_full > 10·d_m）但仅具微弱交叉敏度
                        # （d_m < max(1e-6, 1e-3·d_med)）的伪满秩列统一施加受 diag_full 封顶的分块一致信赖域底线，
                        # 既绝不抬升无硬约束的弱伪量测列，又根除热/汽/水盲区管段阻尼塌缩诱发天文爆步
                        _rel_thr = max(1.0e-6, 1.0e-3 * _med_b)
                        _blind = (
                            ((_dm_s <= 1.0e-6) | ((_dm_s < _rel_thr) & (_dg_s > 10.0 * np.maximum(_dm_s, 1.0e-15))))
                            & (_dg_s > 1.0e-12)
                        )
                        if bool(np.any(_blind)):
                            _d_flr = np.minimum(0.25 * _med_b, _dg_s)
                            _out_s = out_d[_sl_b]
                            out_d[_sl_b] = np.where(_blind, np.maximum(_out_s, _d_flr), _out_s)
                    else:
                        _blind = (_dm_s <= 1.0e-6) & (_dg_s > 1.0e-12)
                        if bool(np.any(_blind)):
                            _ref_p_b = fluid_pot_ref.get(_fk_owner) if _fk_owner is not None else None
                            _out_s = out_d[_sl_b]
                            if _ref_p_b is not None:
                                _d_flr = np.minimum(0.25 * _ref_p_b, _dg_s)
                                out_d[_sl_b] = np.where(_blind, np.maximum(_out_s, _d_flr), _out_s)
                            else:
                                out_d[_sl_b] = np.where(_blind, _dg_s, _out_s)
                return _me_passive_flow_damp_floor(out_d, d_m_in, fluid_pot_ref=fluid_pot_ref, inplace=True)

            def _me_passive_flow_damp_floor(
                d_in: np.ndarray,
                d_m_ref: Optional[np.ndarray] = None,
                *,
                fluid_pot_ref: Optional[Dict[str, Optional[float]]] = None,
                inplace: bool = False,
            ) -> np.ndarray:
                """零流奇异被动管道列物理信赖域底线（按同子域量测中位曲率封顶，杜绝非零流切向锁死）。"""
                if not has_me_pipe_law or not me_passive_flow_specs:
                    return d_in
                out_d = d_in if inplace else d_in.copy()
                for _fk_pf, _fest_pf, _c0, _c1 in me_passive_flow_specs:
                    if not _fest_pf._mixed_active():
                        continue
                    if fluid_pot_ref is not None:
                        _meas_ref_pf = fluid_pot_ref.get(_fk_pf)
                    else:
                        _meas_ref_pf = None
                        if d_m_ref is not None and int(_fest_pf.n_potential) > 0:
                            _sl_pf = self.fluid_state_slices[_fk_pf]
                            _p0 = int(_sl_pf.start)
                            _p1 = min(n_me_state, _p0 + int(_fest_pf.n_potential))
                            if _p1 > _p0:
                                _dm_pot_me = d_m_ref[_p0:_p1]
                                _pos_pot_me = _dm_pot_me > 1.0e-6
                                if bool(np.any(_pos_pot_me)):
                                    _meas_ref_pf = float(np.median(_dm_pot_me[_pos_pot_me]))
                    _q_cur = x[_c0:_c1]
                    _sc_q = me_state_scales[_c0:_c1]
                    _d_ref = _fest_pf.passive_flow_damping_floor(_q_cur, _sc_q, meas_ref_diag=_meas_ref_pf)
                    np.maximum(out_d[_c0:_c1], _d_ref, out=out_d[_c0:_c1])
                return out_d

            _me_solve_state: Dict[str, Any] = {
                "clean_unscaled": False,
                "H_eff": None,
                "causal_truncated": False,
                "h0_scale": None,
                "fallback_damping": 0.0,
            }

            # 预提取多能流电侧全系电流幅值测点（零阻/支路/变压器/负荷/发电机/ACAC/换流器 I_AC），
            # 在标幺联合正规方程中注入精确半正定二阶锥曲率 V_pu @ V_pu^T，消除电-气/电-热/电-氢联合网稀疏盲区曲率失配
            me_ac_sub = None
            me_ac_curv_specs: Dict[str, object] = {}
            me_conv_i_ac_spec = None
            if (
                not self._fluid_only
                and int(self.electric_state_slice.start) == 0
                and self._ac_sub_estimator is not None
            ):
                _ac_sub_c = self._ac_sub_estimator
                _n_el_meas = len(self.active_measurements)
                if _n_el_meas > 0 and int(getattr(_ac_sub_c, "n_state", 0)) > 0:
                    _el_g2l = np.full(_n_el_meas, -1, dtype=np.int64)
                    _el_in_rows = rows < _n_el_meas
                    if bool(np.any(_el_in_rows)):
                        _el_g2l[rows[_el_in_rows]] = np.flatnonzero(_el_in_rows)
                        _raw_specs: Dict[str, object] = {}
                        _deleg_c = self._delegate()
                        if _deleg_c is _ac_sub_c:
                            _ac_pt_me = _ac_sub_c._measurement_plan_tables_for(self.active_measurements)
                            _raw_specs = _ac_sub_c._extract_ac_current_curvature_specs(_ac_pt_me, row_map=_el_g2l)
                        else:
                            _hyb_blk_me = self._measurement_blocks_for(self.active_measurements)
                            _ac_blk_me = _hyb_blk_me["ac"]
                            if len(_ac_blk_me.measurements) > 0:
                                _ac_pt_me = _ac_sub_c._measurement_plan_tables_for(
                                    self._sub_measurement_runtime_input(_ac_blk_me)
                                )
                                _ac_rm_me = _el_g2l[np.asarray(_ac_blk_me.rows, dtype=np.int64)]
                                _raw_specs = _ac_sub_c._extract_ac_current_curvature_specs(_ac_pt_me, row_map=_ac_rm_me)
                            _conv_bkt = self._hybrid_measurement_plan_for(self.active_measurements, _hyb_blk_me).dcac_i_ac
                            if _conv_bkt.rows.size > 0:
                                _conv_loc = _el_g2l[np.asarray(_conv_bkt.rows, dtype=np.int64)]
                                _conv_ok = _conv_loc >= 0
                                if bool(np.any(_conv_ok)):
                                    me_conv_i_ac_spec = (_conv_bkt, _conv_loc, _conv_ok)
                        if _raw_specs.get("has_any", False):
                            _filt_specs: Dict[str, object] = {"switch": None, "branch": None, "pq_current": None}
                            _sw_s = _raw_specs.get("switch")
                            if _sw_s is not None:
                                _r, _c1, _c2 = _sw_s
                                _m = _r >= 0
                                if bool(np.any(_m)):
                                    _filt_specs["switch"] = (_r[_m], _c1[_m], _c2[_m])
                            _bt_s = _raw_specs.get("branch")
                            if _bt_s is not None:
                                _r = _bt_s["rows"]
                                _m = _r >= 0
                                if bool(np.any(_m)):
                                    _filt_specs["branch"] = {
                                        k: (v[_m] if isinstance(v, np.ndarray) and v.shape[0] == _r.shape[0] else v)
                                        for k, v in _bt_s.items()
                                    }
                            _pq_s = _raw_specs.get("pq_current")
                            if _pq_s is not None:
                                _r, _cp, _cq, _np_pos = _pq_s
                                _m = _r >= 0
                                if bool(np.any(_m)):
                                    _filt_specs["pq_current"] = (_r[_m], _cp[_m], _cq[_m], _np_pos[_m])
                            _filt_specs["has_any"] = bool(
                                _filt_specs["switch"] is not None
                                or _filt_specs["branch"] is not None
                                or _filt_specs["pq_current"] is not None
                            )
                            if _filt_specs["has_any"]:
                                me_ac_curv_specs = _filt_specs
                                me_ac_sub = _ac_sub_c

            has_me_ac_curv = bool(me_ac_curv_specs.get("has_any", False) or me_conv_i_ac_spec is not None)

            def _build_me_ac_curvature_pu(
                state_vec: np.ndarray,
                res_cur: np.ndarray,
                damping_val: float,
                pinned_mask: Optional[np.ndarray],
            ):
                """在标幺状态空间构造多能流电侧精确半正定电流锥曲率因子 V_pu = D_x * V_curv。"""
                if not has_me_ac_curv:
                    return None, None
                include_reg = bool(iteration >= 3 or damping_val > 0.0 or backtrack_streak > 0)
                parts = []
                if me_ac_sub is not None and me_ac_curv_specs.get("has_any", False):
                    V_ac, ok_ac = me_ac_sub._build_ac_current_curvature_matrix(
                        me_ac_curv_specs,
                        state_vec,
                        res_cur,
                        weight,
                        n_state=n_me_state,
                        include_regular_ac_curv=include_reg,
                    )
                    if ok_ac and V_ac is not None:
                        parts.append(V_ac)
                if me_conv_i_ac_spec is not None:
                    _cb, _cloc, _cok = me_conv_i_ac_spec
                    _ac_xc, _dc_xc, _hyb_xc = self._split_state(state_vec[self.electric_state_slice])
                    _vac_c = _cb.v_default.copy()
                    if _cb.v_any_x:
                        _vac_c[_cb.v_use_x] = _ac_xc[_cb.v_x_index]
                    V_cv, ok_cv = build_converter_current_curvature_columns(
                        n_me_state,
                        _cloc[_cok],
                        _cb.jcol_p[_cok],
                        _cb.jcol_q[_cok],
                        _vac_c[_cok],
                        _hyb_xc[_cb.hx_p[_cok]],
                        _hyb_xc[_cb.hx_q[_cok]],
                        res_cur,
                        weight,
                        min_v=float(self.min_current_voltage),
                        min_curv=1e-8 if include_reg else 10.0,
                        min_rel_neg=0.0 if include_reg else 0.85,
                        light_i_gate=0.0,
                    )
                    if ok_cv and V_cv is not None:
                        parts.append(V_cv)
                if not parts:
                    return None, None
                V_mat = parts[0].copy() if len(parts) == 1 else fast_csc_hstack_many(parts)
                if getattr(V_mat, "format", None) != "csc":
                    V_mat = V_mat.tocsc()
                if V_mat.nnz == 0:
                    return None, None
                has_p = pinned_mask is not None and bool(np.any(pinned_mask))
                sc_v = np.where(pinned_mask, 0.0, me_state_scales) if has_p else me_state_scales
                V_mat.data = V_mat.data * sc_v[V_mat.indices]
                curv_d = np.bincount(V_mat.indices, weights=V_mat.data * V_mat.data, minlength=n_me_state)
                return V_mat, curv_d

            def _solve_me_step(
                H_cur,
                res_cur: np.ndarray,
                damping_val: float,
                pinned_mask: Optional[np.ndarray] = None,
            ):
                """在电-气-热-水统一无量纲标幺状态空间 x_pu = x / D_x 下组装求解正规方程，再还原物理增量 dx = D_x * dx_pu。"""
                nonlocal aat_plan, normal_pattern, gain
                _me_solve_state["clean_unscaled"] = False
                _me_solve_state["H_eff"] = None
                _me_solve_state["causal_truncated"] = False
                _me_solve_state["h0_scale"] = None
                _me_solve_state["fallback_damping"] = 0.0
                has_pin = pinned_mask is not None and bool(pinned_mask.any())
                V_curv_pu, curv_diag_pu = _build_me_ac_curvature_pu(x, res_cur, damping_val, pinned_mask)
                has_curv_cols = V_curv_pu is not None and curv_diag_pu is not None
                _me_solve_state["diag_g_full"] = None
                if (
                    tbal_causal_active
                    and me_tbal_row_mask is not None
                    and hyd_c_me is not None
                    and is_sparse_matrix(H_cur)
                    and H_cur.nnz > 0
                    and int(H_cur.shape[0]) == me_tbal_row_mask.size
                    and int(H_cur.shape[1]) == hyd_c_me.size
                ):
                    # 物理单向因果 Gauss-Newton 算子（Hydraulic -> Thermal Causal Decoupling）：
                    # 与单域 FluidStateEstimator 对齐，阻断多能联合雅可比中热/汽节点混合守恒残差对水力压力势能列的反向寄生导数，
                    # 消除偏置初值微流奇点拖垮多侧 10 万维联合正规方程及蒸汽压力漂移，且保持稀疏 indices/indptr 恒定零重编译
                    H_csr_c = H_cur if getattr(H_cur, "format", None) == "csr" else H_cur.tocsr()
                    _hc_cache = _me_solve_state.get("_hyd_cross_cache")
                    if (
                        _hc_cache is not None
                        and _hc_cache[0] == H_csr_c.shape
                        and _hc_cache[1] == int(H_csr_c.nnz)
                        and (
                            (not H_csr_c.indptr.flags.writeable and _hc_cache[2] is H_csr_c.indptr)
                            or np.array_equal(_hc_cache[2], H_csr_c.indptr)
                        )
                        and (
                            (not H_csr_c.indices.flags.writeable and _hc_cache[3] is H_csr_c.indices)
                            or np.array_equal(_hc_cache[3], H_csr_c.indices)
                        )
                    ):
                        hyd_cross_me, _has_hyd_cross = _hc_cache[4], _hc_cache[5]
                    else:
                        row_ids_me = np.repeat(np.arange(int(H_csr_c.shape[0]), dtype=np.intp), np.diff(H_csr_c.indptr))
                        hyd_cross_me = me_tbal_row_mask[row_ids_me] & hyd_c_me[H_csr_c.indices]
                        _has_hyd_cross = bool(hyd_cross_me.any())
                        _me_solve_state["_hyd_cross_cache"] = (
                            H_csr_c.shape,
                            int(H_csr_c.nnz),
                            H_csr_c.indptr if not H_csr_c.indptr.flags.writeable else H_csr_c.indptr.copy(),
                            H_csr_c.indices if not H_csr_c.indices.flags.writeable else H_csr_c.indices.copy(),
                            hyd_cross_me,
                            _has_hyd_cross,
                        )
                    if _has_hyd_cross:
                        d_trunc = H_csr_c.data.copy()
                        d_trunc[hyd_cross_me] = 0.0
                        H_cur = build_canonical_csr_fast(
                            d_trunc,
                            H_csr_c.indices,
                            H_csr_c.indptr,
                            H_csr_c.shape,
                            has_sorted_indices=bool(getattr(H_csr_c, "has_sorted_indices", True)),
                            has_canonical_format=bool(getattr(H_csr_c, "has_canonical_format", True)),
                        )
                        _me_solve_state["causal_truncated"] = True
                if use_aat and aat_solver is not None and is_sparse_matrix(H_cur) and H_cur.nnz > 0:
                    H_csr = H_cur if getattr(H_cur, "format", None) == "csr" else H_cur.tocsr()
                    if not H_csr.has_sorted_indices:
                        H_csr.sort_indices()
                    if aat_plan is None or not aat_plan.matches(H_csr):
                        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H_csr)
                    A_csc, rhs_vec = aat_plan.assemble(
                        H_csr,
                        res_cur,
                        weight,
                        assume_fixed_weights=False,
                        copy_rhs=False,
                        assume_pattern_matches=True,
                    )
                    # 统一标幺化：A_pu = D_x * A_csc，rhs_pu = D_x * rhs_vec（零拷贝共享只读 indices/indptr，消除每步深拷贝）
                    a_pu_data = A_csc.data * me_state_scales[A_csc.indices]
                    rhs_pu = rhs_vec * me_state_scales
                    pinned_cols_me = np.flatnonzero(pinned_mask).astype(np.intp, copy=False) if has_pin else np.empty(0, dtype=np.intp)
                    if has_pin:
                        a_pu_data[pinned_mask[A_csc.indices]] = 0.0
                        rhs_pu = np.where(pinned_mask, 0.0, rhs_pu)
                    A_pu = build_canonical_csc_fast(
                        a_pu_data,
                        A_csc.indices,
                        A_csc.indptr,
                        A_csc.shape,
                        has_sorted_indices=bool(getattr(A_csc, "has_sorted_indices", True)),
                        has_canonical_format=bool(getattr(A_csc, "has_canonical_format", True)),
                    )
                    # 全硬等式约束感知阻尼度量：优先调用 C++17 单遍核同步产出 diag_pu 与 d_m_pu，
                    # 消除每步 sq_pu / keep_m / 双遍 np.bincount 分配
                    me_hard_eq_cur = (weight > 1.0e6) | (me_hard_eq_base & (weight > 1.0e4))
                    has_me_hard_eq = bool(
                        int(A_pu.shape[1]) == me_hard_eq_cur.size and me_hard_eq_cur.any()
                    )
                    diag_pu = None
                    d_m_pu = None
                    c_idx_me = None
                    if has_me_hard_eq:
                        _ac_cache = _me_solve_state.get("_a_col_of_cache")
                        if (
                            _ac_cache is not None
                            and _ac_cache[0] == A_pu.shape
                            and _ac_cache[1] == int(A_pu.nnz)
                            and (
                                (not A_pu.indptr.flags.writeable and _ac_cache[2] is A_pu.indptr)
                                or np.array_equal(_ac_cache[2], A_pu.indptr)
                            )
                        ):
                            col_of_m = _ac_cache[3]
                        else:
                            col_of_m = np.repeat(np.arange(int(A_pu.shape[1]), dtype=np.int64), np.diff(A_pu.indptr))
                            _me_solve_state["_a_col_of_cache"] = (
                                A_pu.shape,
                                int(A_pu.nnz),
                                A_pu.indptr if not A_pu.indptr.flags.writeable else A_pu.indptr.copy(),
                                col_of_m,
                            )
                        _ci_cache = _me_solve_state.get("_me_c_idx_cache")
                        if (
                            _ci_cache is not None
                            and _ci_cache[0] is col_of_m
                            and _ci_cache[1].shape == me_hard_eq_cur.shape
                            and np.array_equal(_ci_cache[1], me_hard_eq_cur)
                        ):
                            c_idx_me = _ci_cache[2]
                        else:
                            c_idx_me = np.flatnonzero(me_hard_eq_cur[col_of_m]).astype(np.int32, copy=False)
                            _me_solve_state["_me_c_idx_cache"] = (
                                col_of_m,
                                me_hard_eq_cur.copy(),
                                c_idx_me,
                            )
                    if NATIVE_AAT_DIAG_PAIR is not None and IS_NATIVE_KERNELS_AVAILABLE():
                        dg_buf = np.empty(n_me_state, dtype=np.float64)
                        dm_buf = np.empty(n_me_state, dtype=np.float64) if has_me_hard_eq else None
                        if NATIVE_AAT_DIAG_PAIR(A_pu.indices, a_pu_data, c_idx_me if has_me_hard_eq else None, n_me_state, dg_buf, dm_buf):
                            diag_pu = dg_buf
                            d_m_pu = dm_buf
                    if diag_pu is None:
                        sq_pu = a_pu_data * a_pu_data
                        diag_pu = np.bincount(
                            A_pu.indices,
                            weights=sq_pu,
                            minlength=n_me_state,
                        )
                        if has_me_hard_eq:
                            keep_m = ~me_hard_eq_cur[col_of_m]
                            d_m_pu = np.bincount(
                                A_pu.indices[keep_m],
                                weights=sq_pu[keep_m],
                                minlength=n_me_state,
                            )
                    if has_me_hard_eq and d_m_pu is not None:
                        if has_curv_cols:
                            diag_pu = diag_pu + curv_diag_pu
                            d_m_pu = d_m_pu + curv_diag_pu
                        damp_diag_pu = _me_domain_consistent_damp_diag(d_m_pu, diag_pu)
                    else:
                        if has_curv_cols:
                            diag_pu = diag_pu + curv_diag_pu
                        damp_diag_pu = diag_pu
                    if has_curv_cols:
                        A_pu = fast_csc_hstack_pair(A_pu, V_curv_pu)
                    _me_sc2 = np.maximum(me_state_scales * me_state_scales, 1e-24)
                    _me_solve_state["diag_g_full"] = diag_pu / _me_sc2
                    diag_g = damp_diag_pu / _me_sc2
                    dead_th_mask = me_th_col_mask & (diag_pu <= 1.0e-6)
                    weak_th_mask = me_th_col_mask & (diag_pu <= 1.0e-3)
                    # 无阻尼步 SPD 分解失败时，SuperLU 慢速回退解出的步长必被下方“非有限/超大步长”检查判废并转入
                    # 阻尼重试；大网直接返回 NaN 进入同一重试路径，免除无效的数百毫秒级 SuperLU 分解
                    allow_slow_undamped = n_me_state < 500
                    eff_me_damp = damping_val
                    _deg_pf_cols = np.flatnonzero(me_pf_col_mask & (diag_pu <= 1.0e-10))
                    if eff_me_damp <= 0.0 and _deg_pf_cols.size > 0:
                        # 零流无源管段已被黎曼流形精确回拉接管，仅对其自身追加极小局部对角柱 (+1e-6) 保持因子正定，
                        # 严禁因此给全网健康电/水/气自由度误施 eff_me_damp=1e-4 全局阻尼导致蜗牛慢爬
                        _n_dpf = int(_deg_pf_cols.size)
                        _E_dpf = build_canonical_csc_fast(
                            np.full(_n_dpf, 1.0e-3, dtype=np.float64),
                            _deg_pf_cols.astype(np.int32, copy=False),
                            np.arange(_n_dpf + 1, dtype=np.int32),
                            (n_me_state, _n_dpf),
                            has_sorted_indices=True,
                            has_canonical_format=True,
                        )
                        A_pu = fast_csc_hstack_pair(A_pu, _E_dpf)
                        has_curv_cols = True
                    tag_aat_operand_version(A_pu)
                    if not has_pin and eff_me_damp <= 0.0 and ((~dead_th_mask) & (~me_pf_col_mask) & (diag_pu <= 1e-10)).any():
                        eff_me_damp = 1e-4
                        _me_solve_state["fallback_damping"] = float(eff_me_damp)
                    if eff_me_damp > 0.0:
                        zero_mask_me = (diag_pu <= 1e-12) | dead_th_mask
                        col_scale = np.where(zero_mask_me, 1.0, 1.0 / np.sqrt(np.maximum(damp_diag_pu, 1.0e-12)))
                        A_scaled = build_canonical_csc_fast(
                            A_pu.data * col_scale[A_pu.indices],
                            A_pu.indices,
                            A_pu.indptr,
                            A_pu.shape,
                            has_sorted_indices=bool(getattr(A_pu, "has_sorted_indices", True)),
                            has_canonical_format=bool(getattr(A_pu, "has_canonical_format", True)),
                        )
                        tag_aat_operand_version(A_scaled)
                        rhs_scaled = np.where(zero_mask_me, 0.0, rhs_pu * col_scale)
                        if pinned_cols_me.size > 0:
                            dx_scaled, ok_pin_me = solve_box_pinned_normal_equations(
                                A_scaled,
                                None,
                                rhs_scaled,
                                pinned_cols_me,
                                damping=eff_me_damp,
                                solver_cache=me_pin_solver_cache,
                                auto_scale=False,
                            )
                            if not ok_pin_me:
                                dx_scaled, _ = aat_solver.solve(
                                    A_scaled,
                                    rhs_scaled,
                                    return_factor_diag=False,
                                    damping=eff_me_damp,
                                    auto_scale=False,
                                )
                        else:
                            dx_scaled, _ = aat_solver.solve(
                                A_scaled,
                                rhs_scaled,
                                return_factor_diag=False,
                                damping=eff_me_damp,
                                auto_scale=False,
                            )
                        dx_pu = np.where(zero_mask_me, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                        if pinned_cols_me.size == 0:
                            _me_solve_state["h0_scale"] = np.where(zero_mask_me, 0.0, me_state_scales * col_scale)
                        wth_d = weak_th_mask & (~zero_mask_me)
                        if wth_d.any():
                            sh_w = diag_pu[wth_d] / (diag_pu[wth_d] + 1.0e-2)
                            dx_pu[wth_d] *= sh_w
                            rhs_vec = rhs_vec.copy()
                            rhs_vec[wth_d] *= sh_w
                    else:
                        if pinned_cols_me.size > 0:
                            dx_raw, ok_pin_me = solve_box_pinned_normal_equations(
                                A_pu,
                                None,
                                rhs_pu,
                                pinned_cols_me,
                                damping=0.0,
                                solver_cache=me_pin_solver_cache,
                                auto_scale=False,
                            )
                            if not ok_pin_me:
                                dx_raw, _ = aat_solver.solve(
                                    A_pu,
                                    rhs_pu,
                                    return_factor_diag=False,
                                    damping=1.0e-8,
                                )
                        else:
                            dx_raw, _ = aat_solver.solve(
                                A_pu,
                                rhs_pu,
                                return_factor_diag=False,
                                damping=0.0,
                                allow_slow_fallback=allow_slow_undamped,
                            )
                            _me_solve_state["h0_scale"] = me_state_scales
                            has_weak_th_u = bool(weak_th_mask.any())
                            has_dead_th_u = bool(dead_th_mask.any())
                            if (
                                (not has_pin)
                                and (not has_curv_cols)
                                and (not has_weak_th_u)
                                and (not has_dead_th_u)
                            ):
                                _me_solve_state["clean_unscaled"] = True
                                _me_solve_state["H_eff"] = H_csr
                        dx_pu = np.asarray(dx_raw, dtype=np.float64)
                        if dx_pu.size and weak_th_mask.any():
                            dx_pu = dx_pu.copy()
                            dx_pu[dead_th_mask] = 0.0
                            wth = weak_th_mask & (~dead_th_mask)
                            has_wth_u = bool(wth.any())
                            if has_wth_u:
                                sh_w = diag_pu[wth] / (diag_pu[wth] + 1.0e-2)
                                dx_pu[wth] *= sh_w
                            rhs_vec = rhs_vec.copy()
                            rhs_vec[dead_th_mask] = 0.0
                            if has_wth_u:
                                rhs_vec[wth] *= sh_w
                        # 仅对确已由本构恢复 (_restore_pipe_law) 覆写接管的无源管段或零列退化管段放宽检查；
                        # 严禁将环状微流未恢复管段的奇异爆冲暴力 clip 成 ±24 kg/s 虚假环流，此类爆冲必须进入微阻尼重算安全方向
                        _deg_pf_mask = np.zeros(n_me_state, dtype=bool)
                        has_deg_pf_m = _deg_pf_cols.size > 0
                        if has_deg_pf_m:
                            _deg_pf_mask[_deg_pf_cols] = True
                        _restored_pf_mask = np.zeros(n_me_state, dtype=bool)
                        if me_pf_col_mask.any():
                            for _fk_rm, _fest_rm in self.fluid_estimators.items():
                                _sl_rm = self.fluid_state_slices.get(_fk_rm)
                                if _sl_rm is None or not _fest_rm._mixed_active():
                                    continue
                                _c0_rm = int(_sl_rm.start + _fest_rm.base_passive_flow)
                                _c1_rm = int(_sl_rm.start + _fest_rm.base_supply_temperature)
                                if _c1_rm <= n_me_state and _c1_rm > _c0_rm:
                                    _frz_rm = _fest_rm._frozen_restore_mask
                                    if _frz_rm is not None and int(_frz_rm.size) == (_c1_rm - _c0_rm):
                                        _restored_pf_mask[_c0_rm:_c1_rm] = _frz_rm
                                    else:
                                        _q_cl_rm, _d_cl_rm = _fest_rm._classic_passive_flow_and_deriv(
                                            x[int(_sl_rm.start) : int(_sl_rm.start) + int(_fest_rm.n_potential)]
                                        )
                                        _rm_vec = _fest_rm._pipe_law_restore_mask(_q_cl_rm, _d_cl_rm)
                                        if _rm_vec.size == (_c1_rm - _c0_rm):
                                            _restored_pf_mask[_c0_rm:_c1_rm] = _rm_vec
                        has_rest_pf_m = bool(_restored_pf_mask.any())
                        _skip_pf_chk = _deg_pf_mask | _restored_pf_mask
                        _has_skip_pf = has_deg_pf_m or has_rest_pf_m
                        _chk_m = ~_skip_pf_chk if _has_skip_pf else slice(None)
                        if dx_pu.size and _has_skip_pf and np.isfinite(dx_pu[_chk_m]).all():
                            if has_deg_pf_m:
                                dx_deg = dx_pu[_deg_pf_mask]
                                if not np.isfinite(dx_deg).all() or (np.abs(dx_deg) > 10.0).any():
                                    dx_pu = dx_pu.copy()
                                    dx_pu[_deg_pf_mask] = 0.0
                            if has_rest_pf_m:
                                _pf_cap_pu = np.maximum(
                                    10.0,
                                    2.0 * me_flow_step_floor[_restored_pf_mask] / np.maximum(me_state_scales[_restored_pf_mask], 1.0e-12),
                                )
                                dx_rest = dx_pu[_restored_pf_mask]
                                if not np.isfinite(dx_rest).all() or (np.abs(dx_rest) > _pf_cap_pu).any():
                                    dx_pu = dx_pu.copy()
                                    dx_pu[_restored_pf_mask] = np.clip(
                                        np.where(np.isfinite(dx_rest), dx_rest, 0.0),
                                        -_pf_cap_pu,
                                        _pf_cap_pu,
                                    )
                        _dyn_den = np.maximum(1.0, _me_pot_dyn_ratio(x))
                        _core_blowup = bool(
                            dx_pu.size
                            and (
                                (not np.isfinite(dx_pu[_chk_m]).all())
                                or float(np.max(np.abs(dx_pu[_chk_m]) / _dyn_den[_chk_m])) > 200.0
                            )
                        )
                        if _core_blowup:
                            _me_solve_state["clean_unscaled"] = False
                            _me_solve_state["H_eff"] = None
                            _me_solve_state["h0_scale"] = None
                            zero_mask_me = (diag_pu <= 1e-12) | dead_th_mask
                            col_scale = np.where(zero_mask_me, 1.0, 1.0 / np.sqrt(np.maximum(damp_diag_pu, 1.0e-12)))
                            A_scaled = A_pu.copy()
                            A_scaled.data = A_pu.data * col_scale[A_pu.indices]
                            tag_aat_operand_version(A_scaled)
                            rhs_scaled = np.where(zero_mask_me, 0.0, rhs_pu * col_scale)
                            for _fb_d in (1.0e-5, 1.0e-3):
                                dx_scaled, _ = aat_solver.solve(
                                    A_scaled,
                                    rhs_scaled,
                                    return_factor_diag=False,
                                    damping=_fb_d,
                                    auto_scale=False,
                                )
                                dx_pu_fb = np.where(zero_mask_me, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                                if np.isfinite(dx_pu_fb).all() and (
                                    _fb_d >= 1.0e-3 or float(np.max(np.abs(dx_pu_fb[_chk_m]) / _dyn_den[_chk_m])) <= 200.0
                                ):
                                    dx_pu = dx_pu_fb
                                    _me_solve_state["h0_scale"] = (
                                        np.where(zero_mask_me, 0.0, me_state_scales * col_scale)
                                        if not has_pin
                                        else None
                                    )
                                    _me_solve_state["fallback_damping"] = float(_fb_d)
                                    break
                    if dead_th_mask.any():
                        rhs_vec = np.where(dead_th_mask, 0.0, rhs_vec)
                    dx_out = dx_pu * me_state_scales
                    return dx_out, rhs_vec, diag_g

                # 中小规模同样在标幺状态空间 H_pu = H * D_x 组装良态正规方程
                if is_sparse_matrix(H_cur):
                    H_csr_s = H_cur if getattr(H_cur, "format", None) == "csr" else H_cur.tocsr()
                    H_pu = H_csr_s.copy()
                    if H_pu.nnz > 0:
                        sc_eff = np.where(pinned_mask, 0.0, me_state_scales) if has_pin else me_state_scales
                        H_pu.data = H_csr_s.data * sc_eff[H_csr_s.indices]
                else:
                    sc_eff = np.where(pinned_mask, 0.0, me_state_scales) if has_pin else me_state_scales
                    H_pu = np.asarray(H_cur, dtype=np.float64) * sc_eff[None, :]
                if weighted_residual is not None:
                    np.multiply(weight, res_cur, out=weighted_residual)
                gain_pu, rhs_pu = build_normal_equations(
                    H_pu,
                    res_cur,
                    weight,
                    uniform_weight=uniform_weight,
                    weights_are_uniform=weights_are_uniform,
                    weighted_residual=weighted_residual,
                    normal_pattern=None,
                    assume_normal_pattern_matches=False,
                )
                rhs_vec = rhs_pu / np.maximum(me_state_scales, 1e-12)
                gain = None
                d_m_pu_s: Optional[np.ndarray] = None
                me_hard_eq_cur_s = (weight > 1.0e6) | (me_hard_eq_base & (weight > 1.0e4))
                if int(H_pu.shape[0]) == me_hard_eq_cur_s.size and me_hard_eq_cur_s.any():
                    w_m_sub = np.where(me_hard_eq_cur_s, 0.0, weight)
                    if is_sparse_matrix(H_pu):
                        d_m_pu_s = sparse_col_sq_sum(H_pu, w_m_sub)
                    else:
                        d_m_pu_s = np.sum((np.asarray(H_pu, dtype=np.float64) ** 2) * w_m_sub[:, None], axis=0)
                if has_curv_cols:
                    curv_g_pu = (V_curv_pu @ V_curv_pu.T)
                    if is_sparse_matrix(gain_pu):
                        gain_pu = (gain_pu + curv_g_pu).tocsc()
                    else:
                        gain_pu = np.asarray(gain_pu, dtype=np.float64) + curv_g_pu.toarray()
                    if d_m_pu_s is not None:
                        d_m_pu_s = d_m_pu_s + curv_diag_pu
                if is_sparse_matrix(gain_pu):
                    diag_pu = np.asarray(gain_pu.diagonal(), dtype=np.float64)
                    damp_diag_pu = (
                        _me_domain_consistent_damp_diag(d_m_pu_s, diag_pu)
                        if d_m_pu_s is not None
                        else diag_pu
                    )
                    _me_sc2_s = np.maximum(me_state_scales * me_state_scales, 1e-24)
                    _me_solve_state["diag_g_full"] = diag_pu / _me_sc2_s
                    diag_g = damp_diag_pu / _me_sc2_s
                    dead_th_s = me_th_col_mask & (diag_pu <= 1.0e-6)
                    if dead_th_s.any():
                        rhs_vec = np.where(dead_th_s, 0.0, rhs_vec)
                    zero_diag_mask = (diag_pu <= 1e-12) | dead_th_s | (pinned_mask if has_pin else False)
                    if damping_val > 0.0 or zero_diag_mask.any():
                        col_scale = np.where(zero_diag_mask, 1.0, 1.0 / np.sqrt(np.maximum(damp_diag_pu, 1.0e-12)))
                        g_csc = gain_pu if getattr(gain_pu, "format", None) == "csc" else gain_pu.tocsc()
                        scaled_g = g_csc.copy()
                        if scaled_g.nnz > 0:
                            col_of_g = np.repeat(np.arange(int(scaled_g.shape[1]), dtype=np.intp), np.diff(scaled_g.indptr))
                            scaled_g.data = g_csc.data * col_scale[g_csc.indices] * col_scale[col_of_g]
                        eff_damp = float(damping_val) if damping_val > 0.0 else 0.0
                        diag_add = np.where(zero_diag_mask, 1.0 + eff_damp, eff_damp)
                        damped_g = (scaled_g + diags(diag_add, format="csc")).tocsc()
                        rhs_scaled = np.where(zero_diag_mask, 0.0, rhs_pu * col_scale)
                        dx_scaled, _ = normal_solver.solve(damped_g, rhs_scaled, return_factor_diag=False)
                        dx_pu = np.where(zero_diag_mask, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                    else:
                        dx_pu, _ = normal_solver.solve(gain_pu, rhs_pu, return_factor_diag=False)
                        if (not has_pin) and (not has_curv_cols):
                            _me_solve_state["clean_unscaled"] = True
                else:
                    diag_pu = np.asarray(np.diag(gain_pu), dtype=np.float64)
                    damp_diag_pu = (
                        _me_domain_consistent_damp_diag(d_m_pu_s, diag_pu)
                        if d_m_pu_s is not None
                        else diag_pu
                    )
                    _me_sc2_s = np.maximum(me_state_scales * me_state_scales, 1e-24)
                    _me_solve_state["diag_g_full"] = diag_pu / _me_sc2_s
                    diag_g = damp_diag_pu / _me_sc2_s
                    dead_th_s = me_th_col_mask & (diag_pu <= 1.0e-6)
                    if dead_th_s.any():
                        rhs_vec = np.where(dead_th_s, 0.0, rhs_vec)
                    zero_diag_mask = (diag_pu <= 1e-12) | dead_th_s | (pinned_mask if has_pin else False)
                    if damping_val > 0.0 or zero_diag_mask.any():
                        col_scale = np.where(zero_diag_mask, 1.0, 1.0 / np.sqrt(np.maximum(damp_diag_pu, 1.0e-12)))
                        scaled_g = np.asarray(gain_pu, dtype=np.float64) * col_scale[:, None] * col_scale[None, :]
                        eff_damp = float(damping_val) if damping_val > 0.0 else 0.0
                        scaled_g[np.diag_indices_from(scaled_g)] += np.where(zero_diag_mask, 1.0 + eff_damp, eff_damp)
                        rhs_scaled = np.where(zero_diag_mask, 0.0, rhs_pu * col_scale)
                        dx_scaled, _ = normal_solver.solve(scaled_g, rhs_scaled, return_factor_diag=False)
                        dx_pu = np.where(zero_diag_mask, 0.0, np.asarray(dx_scaled, dtype=np.float64) * col_scale)
                    else:
                        dx_pu, _ = normal_solver.solve(gain_pu, rhs_pu, return_factor_diag=False)
                        if (not has_pin) and (not has_curv_cols):
                            _me_solve_state["clean_unscaled"] = True
                dx_raw = np.asarray(dx_pu, dtype=np.float64) * me_state_scales
                return dx_raw, rhs_vec, diag_g

            tbal_causal_active = True
            force_lm_damping = min(1.0, max(0.0, float(_hint_lm_damping)))
            last_used_damping = 0.0
            backtrack_streak = 0
            fullstep_osc_streak = 0
            stagnation_streak = 0
            high_damp_stagnation_streak = 0
            high_damp_slow_streak = 0
            low_progress_streak = 0
            damp_cycle_count = 0
            min_cycle_damping = 0.0
            # 残差曲率阻尼极限环检测器：追踪刚成功迈出全步的最小安全阻尼与零阻尼悬崖回溯次数，
            # 破除"无阻尼悬崖回溯(step=0.01) -> 拍回1e-2窒息步长 -> 衰减回0 -> 再次悬崖回溯"的周期性8步死循环
            last_fullstep_damp = 0.0
            zero_damp_cliff_count = 0
            cycle_lock_ref_dx = np.inf
            last_accepted_max_correction = np.inf
            singular_wall_hits = 0
            singular_wall_floor = 0.0
            cycle_slow_streak = 0
            healthy_fullstep_streak = 0
            me_clamp_mono_streak = 0
            tbal_high_damp_stall_streak = 0

            def _try_block_decoupled_reanchor(max_obj_ratio: Optional[float] = None):
                """分域解耦热重锚（Block-Decoupled Domain Warm Re-Anchor）：分别独立求解电域与未删测流体域
                投影至各自物理吸引域，再执行 1 次全耦合联合精算并严格按收敛与目标门槛单调验收。"""
                try:
                    x_dec = x.copy()
                    dec_updated = False
                    el_sl_d = self.electric_state_slice
                    el_len_d = int(el_sl_d.stop - el_sl_d.start)
                    deleg_d = self._delegate()
                    el_est_d = deleg_d if deleg_d is not None else self
                    n_el_meas_d = len(self.active_measurements)
                    if el_est_d is not None and el_len_d > 0 and n_el_meas_d > 0:
                        el_rows_d = rows[rows < n_el_meas_d]
                        if el_rows_d.size > 0:
                            el_meas_d = None
                            if el_rows_d.size == n_el_meas_d and np.array_equal(el_rows_d, np.arange(n_el_meas_d, dtype=np.intp)):
                                el_meas_d = self.active_measurements
                            else:
                                # 必须从电侧自有 active_measurements.table 切片（保留完整 device_pos 与标幺口径），
                                # 严禁从缺少 device_pos 的多能合并表切片，避免触发 AC SE 未处理行跳过警告
                                src_el_tbl = getattr(self.active_measurements, "table", None)
                                if src_el_tbl is not None and int(src_el_tbl.idx.size) == n_el_meas_d:
                                    el_tbl_d = measurement_table_take(src_el_tbl, el_rows_d)
                                    el_meas_d = TableBackedMeasurementList(
                                        el_tbl_d,
                                        normalized=bool(getattr(self.active_measurements, "normalized", True)),
                                    )
                            el_w_d = np.asarray(self._multi_energy_weight[el_rows_d], dtype=np.float64)
                            el_z_d = np.asarray(self._multi_energy_z[el_rows_d], dtype=np.float64)
                            el_snap_d = snapshot_electric_bdr_runtime(el_est_d)
                            el_saved_res_d = getattr(el_est_d, "estimate_result", None)
                            try:
                                el_res_d = (
                                    el_est_d.estimate(
                                        el_meas_d,
                                        x0=None,
                                        verbose=False,
                                        final_diagnostics=False,
                                        _weight_override=el_w_d,
                                        _value_override=el_z_d,
                                    )
                                    if el_meas_d is not None
                                    else None
                                )
                            finally:
                                restore_electric_bdr_runtime(el_est_d, el_snap_d)
                                if hasattr(el_est_d, "estimate_result"):
                                    el_est_d.estimate_result = el_saved_res_d
                            if (
                                el_res_d is not None
                                and el_res_d.x.size == el_len_d
                                and np.all(np.isfinite(el_res_d.x))
                            ):
                                x_dec[el_sl_d] = el_res_d.x
                                dec_updated = True
                    for fk_d, fest_d in self.fluid_estimators.items():
                        f_sl_d = self.fluid_state_slices.get(fk_d)
                        f_ms_d = self.fluid_measurement_slices.get(fk_d)
                        if f_sl_d is None or f_ms_d is None:
                            continue
                        f_len_d = int(f_sl_d.stop - f_sl_d.start)
                        f_start_d, f_stop_d = int(f_ms_d.start), int(f_ms_d.stop)
                        f_cnt_d = f_stop_d - f_start_d
                        f_rows_d = rows[(rows >= f_start_d) & (rows < f_stop_d)]
                        if f_len_d > 0 and f_cnt_d > 0 and f_rows_d.size > 0:
                            f_w_ov = np.zeros(f_cnt_d, dtype=np.float64)
                            f_loc_d = (f_rows_d - f_start_d).astype(np.intp, copy=False)
                            f_w_ov[f_loc_d] = np.asarray(self._multi_energy_weight[f_rows_d], dtype=np.float64)
                            f_tbl_d = getattr(getattr(fest_d, "active_measurements", None), "table", None)
                            f_z_saved = None
                            if f_tbl_d is not None and int(f_tbl_d.value.size) == f_cnt_d:
                                f_z_me = np.asarray(self._multi_energy_z[f_start_d:f_stop_d], dtype=np.float64)
                                if not np.array_equal(f_tbl_d.value, f_z_me):
                                    f_z_saved = f_tbl_d.value.copy()
                                    f_tbl_d.value[:] = f_z_me
                            snap_d = fest_d.snapshot_runtime_state()
                            try:
                                obs_f_d = getattr(fest_d, "observability", None)
                                if obs_f_d is None:
                                    obs_f_d = fest_d.analyze_observability(add_pseudo=False)
                                f_res_d = fest_d.estimate(
                                    observability=obs_f_d,
                                    _weight_override=f_w_ov,
                                    _max_iter_cap=60,
                                    _skip_terminal_alm=True,
                                    _write_back=False,
                                )
                            finally:
                                if f_z_saved is not None and f_tbl_d is not None:
                                    f_tbl_d.value[:] = f_z_saved
                                fest_d.restore_runtime_state(snap_d)
                            if (
                                f_res_d is not None
                                and f_res_d.x.size == f_len_d
                                and np.all(np.isfinite(f_res_d.x))
                            ):
                                x_dec[f_sl_d] = f_res_d.x
                                dec_updated = True
                    if dec_updated:
                        x_dec = self._apply_multi_energy_state_bounds(x_dec)
                        # 仅拦截非有限值或溢出级（>1e16）灾难性拼装，允许紧等式耦合初值经解耦热启动收敛
                        _z_dec_chk = self._evaluate_multi_energy(x_dec)[rows]
                        _r_dec_chk = np.empty_like(_z_dec_chk)
                        self._multi_energy_measurement_residual(_z_dec_chk, measurement_rows=rows, out=_r_dec_chk)
                        _obj_dec_chk = self._weighted_objective(weight, _r_dec_chk)
                        if (not np.isfinite(_obj_dec_chk)) or float(_obj_dec_chk) > 1.0e16:
                            dec_updated = False
                    if dec_updated:
                        dec_fl_snaps = {
                            _fk_ds: _fe_ds.snapshot_runtime_state()
                            for _fk_ds, _fe_ds in self.fluid_estimators.items()
                        }
                        dec_saved_fs = self._last_factor_snapshot
                        dec_saved_cf = self._last_estimate_cholmod_factor
                        dec_saved_lf = self._last_estimate_linear_factor
                        dec_saved_rt = self._last_estimate_aat_runtime
                        dec_saved_er = self.multi_energy_estimate_result
                        dec_saved_obs = self.multi_energy_observability_result
                        dec_saved_obs_cache = getattr(self, "_multi_energy_observability_cache", None)
                        self._in_me_decoupled_escape = True
                        esc_me = None
                        _dec_adopted = False
                        try:
                            esc_me = self._estimate_multi_energy(
                                measurement_rows=measurement_rows,
                                x0=x_dec,
                                verbose=verbose,
                                final_diagnostics=final_diagnostics,
                                observability=observability,
                            )
                            # 当前主求解未收敛而解耦逃逸已严格收敛时，允许其目标处于同量级可行邻域内 (<= 1.50 * obj + 10.0)
                            # 即予以采纳；若为迭代中途高阻尼死锁提前试探，则按严苛比例门槛 max_obj_ratio（如 0.5）验收。
                            if max_obj_ratio is not None:
                                _esc_obj_cap = float(max_obj_ratio) * float(objective)
                            else:
                                _esc_obj_cap = max(
                                    objective + max(1.0e-8, 1.0e-6 * (abs(objective) + 1.0)),
                                    1.50 * float(objective) + 10.0,
                                )
                            if (
                                esc_me is not None
                                and esc_me.converged
                                and np.isfinite(esc_me.objective)
                                and esc_me.objective <= _esc_obj_cap
                            ):
                                _dec_adopted = True
                                if not me_pin_cache_is_shared:
                                    _me_pin_s = me_pin_solver_cache.get("solver")
                                    if _me_pin_s is not None and hasattr(_me_pin_s, "_reset_pardiso"):
                                        try:
                                            _me_pin_s._reset_pardiso()
                                        except Exception:
                                            pass
                                    me_pin_solver_cache.clear()
                                return esc_me
                        finally:
                            self._in_me_decoupled_escape = False
                            if not _dec_adopted:
                                # 解耦逃逸被拒或任何异常退出（含 BaseException）均无条件回滚流体掩码、多能因子缓存与可观测性状态
                                for _fk_ds, _st_ds in dec_fl_snaps.items():
                                    _fe_ds = self.fluid_estimators.get(_fk_ds)
                                    if _fe_ds is not None:
                                        _fe_ds.restore_runtime_state(_st_ds)
                                if aat_solver is not None and hasattr(aat_solver, "invalidate_cached_factor"):
                                    try:
                                        aat_solver.invalidate_cached_factor()
                                    except Exception:
                                        pass
                                _dec_shared_h = self._bdr_shared_aat_holder
                                if _dec_shared_h is not None:
                                    self._last_factor_snapshot = None
                                    self._last_estimate_cholmod_factor = None
                                    self._last_estimate_linear_factor = None
                                    self._last_estimate_aat_runtime = None
                                else:
                                    self._last_factor_snapshot = dec_saved_fs
                                    self._last_estimate_cholmod_factor = dec_saved_cf
                                    self._last_estimate_linear_factor = dec_saved_lf
                                    self._last_estimate_aat_runtime = dec_saved_rt
                                self.multi_energy_estimate_result = dec_saved_er
                                self.multi_energy_observability_result = dec_saved_obs
                                if hasattr(self, "_multi_energy_observability_cache"):
                                    self._multi_energy_observability_cache = dec_saved_obs_cache
                except Exception as exc:
                    warn_suppressed_exception("MultiEnergyStateEstimator.decoupled_escape", exc)
                return None
            max_damp_dead_streak = 0
            me_heavy_damp_reanchor_streak = 0
            me_early_decoupled_tried = False
            used_me_frozen_step = False
            x_iter_start = x
            me_bdr_inexact_streak = 0
            me_bdr_inexact_stopped = False
            me_el_zi_capped = False
            scaled_correction = np.inf
            me_alm_skipped = False
            me_aa = AndersonAccelerator(m=5)
            me_tr_ctrl = NielsenTrustRegionController()
            shared_me_pin_cache = self._bdr_shared_pin_solver_cache
            me_pin_cache_is_shared = isinstance(shared_me_pin_cache, dict)
            me_pin_solver_cache: Dict = shared_me_pin_cache if me_pin_cache_is_shared else {}
            _me_th_col_cache: Optional[Tuple[int, np.ndarray, np.ndarray]] = None
            _me_th_indef_solver: Optional[Any] = None
            from secore.mkl_pardiso import (
                MKLPardisoSymIndefFactor as _ME_MKLPardisoSymIndefFactor,
                is_mkl_pardiso_available as _me_mkl_indef_avail,
            )
            from secore.native_kernels import (
                is_native_kernels_available as _me_nat_avail,
                upper_csr_from_symmetric_csr_native as _me_nat_upper_csr,
            )
            from scipy.sparse import triu as _sp_triu_me

            def _solve_me_thermal_subspace(H_full_mat, res_vec_in: np.ndarray, th_cols_idx: np.ndarray) -> Optional[np.ndarray]:
                """求解热力/比焓子块正规方程 (H_th^T W H_th + diag(reg)) d_th = H_th^T W r。

                近零流热力/比焓子块条件数可达 1e14-1e16：对 n_th >= 120 优先复用选主元对称不定
                MKL PARDISO (mtype=-2, 缩放+加权匹配+2步迭代精化) 跳过每步重复 SuperLU COLAMD 符号重排，
                并经 SpMV 相对残差护栏校验，失败或小维无缝回退 SuperLU (spsolve) 保障满精度。
                """
                nonlocal _me_th_col_cache, _me_th_indef_solver
                n_th_sub = int(th_cols_idx.size)
                if n_th_sub == 0:
                    return None
                h_fmt = getattr(H_full_mat, "format", None)
                n_rows_h, n_cols_h = int(H_full_mat.shape[0]), int(H_full_mat.shape[1])
                H_th_csc = None
                if h_fmt == "csr" and n_cols_h > 0:
                    # 复用固定 th_cols_idx 的列映射表，免去每步重分配 np.full(n_cols_h, -1) 与单调校验
                    col_map = None
                    if (
                        _me_th_col_cache is not None
                        and _me_th_col_cache[0] == n_cols_h
                        and _me_th_col_cache[1].size == n_th_sub
                        and (
                            th_cols_idx is _me_th_col_cache[1]
                            or np.array_equal(th_cols_idx, _me_th_col_cache[1])
                        )
                    ):
                        col_map = _me_th_col_cache[2]
                    else:
                        th_i = np.asarray(th_cols_idx, dtype=np.intp)
                        if (
                            th_i.ndim == 1
                            and int(th_i[0]) >= 0
                            and int(th_i[-1]) < n_cols_h
                            and (n_th_sub == 1 or bool((th_i[1:] > th_i[:-1]).all()))
                        ):
                            col_map = np.full(n_cols_h, -1, dtype=np.int32)
                            col_map[th_i] = np.arange(n_th_sub, dtype=np.int32)
                            _me_th_col_cache = (n_cols_h, th_i.copy(), col_map)
                    if col_map is not None:
                        h_ip = H_full_mat.indptr
                        h_nnz_full = int(h_ip[-1]) if h_ip.size else 0
                        mapped = col_map[H_full_mat.indices[:h_nnz_full]]
                        keep = mapped >= 0
                        sub_cols = mapped[keep]
                        sub_data = np.asarray(H_full_mat.data[:h_nnz_full], dtype=np.float64)[keep]
                        sub_ip = np.empty(n_rows_h + 1, dtype=np.int32)
                        sub_ip[0] = 0
                        if keep.size:
                            csum = np.empty(keep.size + 1, dtype=np.int32)
                            csum[0] = 0
                            np.cumsum(keep, dtype=np.int32, out=csum[1:])
                            sub_ip[1:] = csum[h_ip[1:]]
                        else:
                            sub_ip[1:] = 0
                        H_th_csr = build_canonical_csr_fast(
                            sub_data,
                            sub_cols,
                            sub_ip,
                            (n_rows_h, n_th_sub),
                            has_sorted_indices=bool(getattr(H_full_mat, "has_sorted_indices", False)),
                            has_canonical_format=bool(getattr(H_full_mat, "has_canonical_format", False)),
                        )
                        if _sp_tools is not None:
                            _nnz_th = int(sub_ip[-1])
                            _csc_ip = np.empty(n_th_sub + 1, dtype=np.int32)
                            _csc_idx = np.empty(_nnz_th, dtype=np.int32)
                            _csc_dat = np.empty(_nnz_th, dtype=np.float64)
                            _sp_tools.csr_tocsc(
                                n_rows_h,
                                n_th_sub,
                                sub_ip,
                                sub_cols,
                                sub_data,
                                _csc_ip,
                                _csc_idx,
                                _csc_dat,
                            )
                            H_th_csc = build_canonical_csc_fast(
                                _csc_dat,
                                _csc_idx,
                                _csc_ip,
                                (n_rows_h, n_th_sub),
                                has_sorted_indices=True,
                                has_canonical_format=bool(getattr(H_full_mat, "has_canonical_format", False)),
                            )
                        else:
                            H_th_csc = H_th_csr.tocsc()
                if H_th_csc is None:
                    H_th_csc = H_full_mat[:, th_cols_idx].tocsc()
                    H_th_csr = None
                if not getattr(H_th_csc, "has_canonical_format", True):
                    H_th_csc = H_th_csc.copy()
                    H_th_csc.sum_duplicates()
                    H_th_csr = None
                ht_ip = H_th_csc.indptr
                ht_nnz = int(ht_ip[-1]) if ht_ip.size else 0
                ht_idx = H_th_csc.indices[:ht_nnz]
                ht_dat = np.asarray(H_th_csc.data[:ht_nnz], dtype=np.float64)
                if _sp_tools is not None and ht_ip.dtype == np.int32 and ht_idx.dtype == np.int32:
                    rhs_sub = np.zeros(n_th_sub, dtype=np.float64)
                    _sp_tools.csr_matvec(n_th_sub, n_rows_h, ht_ip, ht_idx, ht_dat, weight * res_vec_in, rhs_sub)
                else:
                    rhs_sub = np.asarray(H_th_csc.T @ (weight * res_vec_in), dtype=np.float64).ravel()
                if rhs_sub.size != n_th_sub or not np.isfinite(rhs_sub).all():
                    return None
                # 严格保持左乘权重顺序 (H_th^T W) H_th，杜绝 1e15 病态蒸汽子块因乘法结合律 1 ULP 差异引发 BDR 漂移；
                # 通过零拷贝转置视图直接构造加权 CSR，跳过 SciPy .multiply(weight) 的广播构造与 get_index_dtype 扫描
                H_th_w_csr = build_canonical_csr_fast(
                    ht_dat * weight[ht_idx],
                    ht_idx,
                    ht_ip,
                    (n_th_sub, n_rows_h),
                    has_sorted_indices=bool(getattr(H_th_csc, "has_sorted_indices", False)),
                    has_canonical_format=True,
                )
                G_sub_raw = (H_th_w_csr @ H_th_csr) if (H_th_csr is not None) else (H_th_w_csr @ H_th_csc)
                if _sp_tools is not None and G_sub_raw.format == "csr" and G_sub_raw.indptr.dtype == np.int32:
                    _g_nnz_r = int(G_sub_raw.indptr[-1])
                    _gc_ip = np.empty(n_th_sub + 1, dtype=np.int32)
                    _gc_idx = np.empty(_g_nnz_r, dtype=np.int32)
                    _gc_dat = np.empty(_g_nnz_r, dtype=np.float64)
                    _sp_tools.csr_tocsc(
                        n_th_sub,
                        n_th_sub,
                        G_sub_raw.indptr,
                        G_sub_raw.indices,
                        G_sub_raw.data,
                        _gc_ip,
                        _gc_idx,
                        _gc_dat,
                    )
                    G_sub = build_canonical_csc_fast(
                        _gc_dat,
                        _gc_idx,
                        _gc_ip,
                        (n_th_sub, n_th_sub),
                        has_sorted_indices=True,
                        has_canonical_format=bool(getattr(G_sub_raw, "has_canonical_format", True)),
                    )
                else:
                    G_sub = G_sub_raw.tocsc()
                g_ip = G_sub.indptr
                g_nnz = int(g_ip[-1]) if g_ip.size else 0
                g_idx = G_sub.indices[:g_nnz]
                g_dat = G_sub.data
                if g_nnz > 0 and bool(getattr(G_sub, "has_canonical_format", False)):
                    g_cols = np.repeat(np.arange(n_th_sub, dtype=g_idx.dtype), np.diff(g_ip))
                    diag_pos = np.flatnonzero(g_idx == g_cols)
                else:
                    diag_pos = np.empty(0, dtype=np.intp)
                if diag_pos.size == n_th_sub:
                    # 全部对角槽位均存在：直接原位叠加正则化对角元，免去 diags() 与整矩阵稀疏加法（0-ULP 逐位等价）
                    dg_sub = g_dat[diag_pos]
                    reg_sub = np.where(dg_sub <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(dg_sub, 1.0))
                    g_dat[diag_pos] = dg_sub + reg_sub
                    G_reg = G_sub
                else:
                    dg_sub = np.asarray(G_sub.diagonal(), dtype=np.float64)
                    reg_sub = np.where(dg_sub <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(dg_sub, 1.0))
                    G_reg = G_sub + diags(reg_sub, 0, format="csc")
                # 近零流热力/比焓子块条件数可达 1e14-1e16 且近树状极稀疏：经实测列全选主元 SuperLU (spsolve)
                # 兼顾满精度与零 METIS 开销，直接求解保障热/汽 BDR 与目标零退化
                d_sub = np.atleast_1d(
                    np.asarray(spsolve(G_reg if getattr(G_reg, "format", None) == "csc" else G_reg.tocsc(), rhs_sub), dtype=np.float64)
                ).ravel()
                if d_sub.size == n_th_sub and np.isfinite(d_sub).all():
                    return d_sub
                return None
            if (
                use_aat
                and aat_solver is not None
                and n_me_state >= 3000
                and getattr(aat_solver, "_pardiso_upper_pattern", None) is None
            ):
                from secore.mkl_pardiso import is_mkl_pardiso_available as _me_mkl_ok, pardiso_superset_reuse_enabled as _me_sup_ok
                if _me_sup_ok() and _me_mkl_ok():
                    # 首次大网多能求解一次性以全正联合结构超集预种 PARDISO 符号因子（覆盖电侧零导数结构位与
                    # 气/水/热混合列式动态本构恢复及对流换向），并向盒约束求解器共享拓扑模式，消除运行期重复 phase=11
                    try:
                        H_me_sup = self._build_multi_energy_superset_jacobian(x)
                        if aat_solver.seed_pardiso_upper_pattern(H_me_sup.T.tocsc()):
                            seeded_pat = getattr(aat_solver, "_pardiso_upper_pattern", None)
                            if seeded_pat is not None and "solver" not in me_pin_solver_cache:
                                pin_seed_me = CholmodAAtNormalEquationSolver(
                                    assume_fixed_pattern=False, ordering_method="auto"
                                )
                                if pin_seed_me.seed_pardiso_upper_pattern(upper_pattern=seeded_pat):
                                    me_pin_solver_cache["key"] = (None, int(n_me_state))
                                    me_pin_solver_cache["solver"] = pin_seed_me
                    except Exception:
                        pass
            me_lbfgs_s: List[np.ndarray] = []
            me_lbfgs_y: List[np.ndarray] = []
            me_lbfgs_prev_x: Optional[np.ndarray] = None
            me_lbfgs_prev_g: Optional[np.ndarray] = None
            me_lbfgs_mem = 10

            me_so2_gp_calls = 0
            me_so2_gp_fail_streak = 0
            me_so2_gp_cooldown = 0
            me_so2_gp_norot_fail = 0
            me_so2_gp_max_calls = 4 if _max_iter_cap is not None else 12

            def _try_me_el_so2_gp(x_old: np.ndarray, cand_base: np.ndarray, cur_obj: float):
                """多能流电侧 SO(2) 开关电流协变旋转 + 新状态精确 H_pq(x_new) 变分投影择优（带收益冷却与预算上限）。"""
                nonlocal me_el_gp_solver, me_so2_gp_calls, me_so2_gp_fail_streak, me_so2_gp_cooldown, me_so2_gp_norot_fail
                if me_el_pq_cols.size == 0 or me_so2_gp_calls >= me_so2_gp_max_calls or me_so2_gp_cooldown > 0:
                    return None
                x_w = cand_base.copy()
                has_sw_rot = False
                if me_ac_sub_gp is not None and me_el_sw_n > 0 and me_el_sw_i_pos.size == me_el_sw_n:
                    th_o, _ = me_ac_sub_gp._unpack_state(x_old[: me_ac_sub_gp.n_state])
                    th_n, _ = me_ac_sub_gp._unpack_state(x_w[: me_ac_sub_gp.n_state])
                    dth = th_n[me_el_sw_i_pos] - th_o[me_el_sw_i_pos]
                    if bool(np.any(np.abs(dth) > 1.0e-6)):
                        has_sw_rot = bool(np.max(np.abs(dth)) > 1.0e-3)
                        c_r, s_r = np.cos(dth), np.sin(dth)
                        ire0 = x_old[me_el_sw_re0 : me_el_sw_re0 + me_el_sw_n]
                        iim0 = x_old[me_el_sw_im0 : me_el_sw_im0 + me_el_sw_n]
                        x_w[me_el_sw_re0 : me_el_sw_re0 + me_el_sw_n] = ire0 * c_r - iim0 * s_r
                        x_w[me_el_sw_im0 : me_el_sw_im0 + me_el_sw_n] = ire0 * s_r + iim0 * c_r
                if (not has_sw_rot) and me_so2_gp_norot_fail >= 2:
                    return None
                if _me_state_out_of_bounds(x_w):
                    return None
                me_so2_gp_calls += 1
                z_w = self._evaluate_multi_energy(x_w)[rows]
                r_w = np.empty_like(candidate_residual)
                self._multi_energy_measurement_residual(z_w, measurement_rows=rows, out=r_w)
                obj_w = self._weighted_objective(weight, r_w)
                best_t = (x_w, z_w, r_w, obj_w) if (np.isfinite(obj_w) and obj_w < cur_obj) else None
                try:
                    H_new = _jac_rows_fast(x_w)
                    if not is_sparse_matrix(H_new) or int(H_new.shape[1]) != n_me_state:
                        if best_t is None or best_t[3] > cur_obj * 0.995:
                            me_so2_gp_fail_streak += 1
                            if not has_sw_rot:
                                me_so2_gp_norot_fail += 1
                            if me_so2_gp_fail_streak >= 2:
                                me_so2_gp_cooldown = 6
                                me_so2_gp_fail_streak = 0
                        else:
                            me_so2_gp_fail_streak = 0
                            me_so2_gp_norot_fail = 0
                        return best_t
                    H_pq_m = H_new.tocsc()[:, me_el_pq_cols]
                    w_pos_m = np.maximum(weight, 0.0)
                    rhs_pq_m = np.asarray(H_pq_m.T @ (w_pos_m * r_w), dtype=np.float64).ravel()
                    if me_el_gp_solver is None:
                        me_el_gp_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto")
                    sw_m = np.sqrt(w_pos_m)
                    A_pq_m = H_pq_m.T.multiply(sw_m[None, :]).tocsc()
                    dx_pq_m, _ = me_el_gp_solver.solve(
                        A_pq_m,
                        rhs_pq_m,
                        return_factor_diag=False,
                        damping=1.0e-12,
                        auto_scale=False,
                    )
                    dx_pq_m = np.asarray(dx_pq_m, dtype=np.float64).ravel()
                    if dx_pq_m.size == me_el_pq_cols.size and np.all(np.isfinite(dx_pq_m)):
                        ref_b = best_t[3] if best_t is not None else cur_obj
                        for a_gp in (1.0, 0.5):
                            x_p = x_w.copy()
                            x_p[me_el_pq_cols] += a_gp * dx_pq_m
                            if _me_state_out_of_bounds(x_p):
                                continue
                            z_p = self._evaluate_multi_energy(x_p)[rows]
                            r_p = np.empty_like(candidate_residual)
                            self._multi_energy_measurement_residual(z_p, measurement_rows=rows, out=r_p)
                            obj_p = self._weighted_objective(weight, r_p)
                            if np.isfinite(obj_p) and obj_p < ref_b:
                                best_t = (x_p, z_p, r_p, obj_p)
                                break
                except Exception:
                    pass
                if best_t is not None and np.isfinite(cur_obj) and best_t[3] < cur_obj * 0.995:
                    me_so2_gp_fail_streak = 0
                    me_so2_gp_norot_fail = 0
                else:
                    me_so2_gp_fail_streak += 1
                    if not has_sw_rot:
                        me_so2_gp_norot_fail += 1
                    if me_so2_gp_fail_streak >= 2:
                        me_so2_gp_cooldown = 6
                        me_so2_gp_fail_streak = 0
                return best_t
            curvature_damping_active = force_lm_damping > 0.0
            tried_undamped_escape = False
            undamped_escape_cycles = 0
            prev_scaled_correction = np.inf
            prev_step_damping = 0.0
            prev_accepted_step_pu: Optional[np.ndarray] = None
            self._last_estimate_cholmod_factor = None
            self._last_factor_snapshot = None

            me_zi_mid_bridged = False
            me_zi_bridge_start_iter = 0

            def _activate_me_tight_zi(cur_iter: int = 0) -> None:
                """从多能软启动阶段切换至目标零注入紧权重（若平启动奇异导数曾将流体软权重压至近似零且零注入失衡显著，先经温和桥接预对齐）。"""
                nonlocal weight, uniform_weight, weights_are_uniform, weighted_residual, me_zi_softened, me_zi_mid_bridged, me_zi_bridge_start_iter
                nonlocal force_lm_damping, curvature_damping_active, backtrack_streak, fullstep_osc_streak
                nonlocal stagnation_streak, high_damp_stagnation_streak
                nonlocal high_damp_slow_streak, low_progress_streak, cycle_slow_streak, tried_undamped_escape, undamped_escape_cycles
                nonlocal z_est_valid, prev_accepted_step_pu, healthy_fullstep_streak, min_cycle_damping
                nonlocal singular_wall_hits, singular_wall_floor
                if (
                    not me_zi_mid_bridged
                    and (_max_iter_cap is None or int(_max_iter_cap) > 24)
                    and me_zi_local.size > 0
                    and float(np.min(weight[me_zi_local])) < 1e-2
                ):
                    cur_me_eval = self._evaluate_multi_energy(x)[rows]
                    cur_me_res = self._multi_energy_measurement_residual(cur_me_eval, measurement_rows=rows)
                    low_zi_mask = weight[me_zi_local] < 1e-2
                    low_zi_rows = me_zi_local[low_zi_mask]
                    if low_zi_rows.size > 0 and np.all(np.isfinite(cur_me_res[low_zi_rows])) and float(np.max(np.abs(cur_me_res[low_zi_rows]))) > 1.0:
                        me_zi_mid_bridged = True
                        me_zi_bridge_start_iter = int(cur_iter) if cur_iter > 0 else int(iteration)
                        me_zi_softened = True
                        me_real_b = np.ones(target_me_weight.size, dtype=bool)
                        me_real_b[me_zi_local] = False
                        pos_me_w = target_me_weight[me_real_b & (target_me_weight > 0.0) & (target_me_weight <= 1e6)]
                        mid_me_w = float(np.clip(np.median(pos_me_w), 1.0, 100.0)) if pos_me_w.size else 10.0
                        prev_me_zi_w = weight[low_zi_rows].copy()
                        weight = target_me_weight.copy()
                        weight[low_zi_rows] = np.minimum(
                            target_me_weight[low_zi_rows],
                            np.maximum(prev_me_zi_w, mid_me_w),
                        )
                    else:
                        weight = target_me_weight
                        me_zi_softened = False
                else:
                    weight = target_me_weight
                    me_zi_softened = False
                uniform_weight = self._uniform_weight(weight)
                weights_are_uniform = uniform_weight is not None
                weighted_residual = None if weights_are_uniform else np.empty_like(weight)
                force_lm_damping = 0.0
                min_cycle_damping = 0.0
                singular_wall_hits = 0
                singular_wall_floor = 0.0
                healthy_fullstep_streak = 0
                me_clamp_mono_streak = 0
                me_aa.reset()
                me_tr_ctrl.reset()
                curvature_damping_active = False
                backtrack_streak = 0
                fullstep_osc_streak = 0
                stagnation_streak = 0
                high_damp_stagnation_streak = 0
                high_damp_slow_streak = 0
                low_progress_streak = 0
                cycle_slow_streak = 0
                tried_undamped_escape = False
                undamped_escape_cycles = 0
                prev_accepted_step_pu = None
                z_est_valid = False

            def _need_release_tbal_causal() -> bool:
                """统一判定热混合平衡单向因果截断是否需要释放及启用完整耦合 KKT 梯度。"""
                if me_tbal_row_mask is None or not bool(np.any(me_tbal_row_mask)):
                    return False
                tbal_r = residual[me_tbal_row_mask]
                tbal_w = weight[me_tbal_row_mask]
                if tbal_r.size == 0 or not np.all(np.isfinite(tbal_r)):
                    return False
                tbal_u = np.sqrt(np.maximum(tbal_w, 0.0)) * np.abs(tbal_r)
                tbal_u_max = float(np.max(tbal_u))
                has_steam_fl = "steam" in (self.fluid_estimators or {})
                if (not has_steam_fl) and tbal_u.size >= 20:
                    return not (float(np.percentile(tbal_u, 90.0)) <= 3.0 and tbal_u_max <= 25.0)
                return tbal_u_max > 2.0

            def _release_tbal_causal_if_inconsistent(cur_iter: int) -> bool:
                """单向因果截断雅可比 (J_th=0) 收敛前核验热平衡自洽性：若仍存在显著热平衡违背，解除截断恢复完整精确解析雅可比。"""
                nonlocal tbal_causal_active, force_lm_damping, min_cycle_damping, curvature_damping_active
                nonlocal stagnation_streak, high_damp_stagnation_streak, high_damp_slow_streak
                nonlocal low_progress_streak, cycle_slow_streak, tried_undamped_escape, backtrack_streak
                nonlocal me_prev_factor_clean_unscaled, me_last_H_frozen, me_last_H_eff_frozen
                nonlocal me_prev_step_clean_undamped, me_frozen_steps, me_last_factor_x_disp
                if (
                    not tbal_causal_active
                    or cur_iter >= eff_me_limit_ref
                    or not _need_release_tbal_causal()
                ):
                    return False
                tbal_causal_active = False
                force_lm_damping = 0.0
                min_cycle_damping = 0.0
                curvature_damping_active = False
                stagnation_streak = 0
                high_damp_stagnation_streak = 0
                high_damp_slow_streak = 0
                low_progress_streak = 0
                cycle_slow_streak = 0
                tried_undamped_escape = False
                backtrack_streak = 0
                # 解除单向因果截断时必须立即失效旧截断版冻结因子，防止大网下轮复用旧因子触发假收敛
                me_prev_factor_clean_unscaled = False
                me_last_H_frozen = None
                me_last_H_eff_frozen = None
                me_prev_step_clean_undamped = False
                me_frozen_steps = 0
                me_last_factor_x_disp = 0.0
                me_aa.reset()
                return True

            eff_me_limit_ref = (
                min(int(self.max_iter), max(1, int(_max_iter_cap)))
                if _max_iter_cap is not None
                else int(self.max_iter)
            )

            me_huber_base_w: Optional[np.ndarray] = None
            me_huber_real_mask: Optional[np.ndarray] = None
            if _huber_irls_k is not None and float(_huber_irls_k) > 0.0:
                me_huber_base_w = target_me_weight.copy()
                ctrl_s_me = int(self.multi_energy_control_measurement_slice.start)
                sub_tbl_hub = measurement_table_take(self._multi_energy_measurement_table, rows)
                st_slice_me = measurement_table_status_code(sub_tbl_hub)
                mt_slice_hub = np.asarray(sub_tbl_hub.meas_type_code, dtype=np.int16)
                dt_slice_hub = np.asarray(sub_tbl_hub.device_type_code, dtype=np.int16)
                th_bal_me = tuple(
                    int(MEAS_TYPE_CODES[k]) for k in ("TS_BALANCE", "TR_BALANCE", "H_BALANCE", "REG_LAW") if k in MEAS_TYPE_CODES
                )
                non_zi_hub = (
                    (mt_slice_hub != MEAS_TYPE_FLOW_BALANCE)
                    & (~np.isin(dt_slice_hub, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
                    & (mt_slice_hub != MEAS_TYPE_P_LOSS_BALANCE)
                    & (~np.isin(mt_slice_hub, th_bal_me) if th_bal_me else True)
                )
                me_huber_real_mask = (
                    (rows < ctrl_s_me)
                    & non_zi_hub
                    & (st_slice_me != MEAS_STATUS_PSEUDO)
                    & (me_huber_base_w > 0.0)
                    & (me_huber_base_w <= 4.0e4)
                )
            eff_hyb_max_iter = (
                min(int(self.max_iter), max(1, int(_max_iter_cap)))
                if _max_iter_cap is not None
                else int(self.max_iter)
            )
            step_damping = 0.0
            me_irls_frozen = False
            me_irls_warmup_cap = 14
            me_frozen_steps = 0
            me_frozen_fail_count = 0
            me_last_factor_x_disp = 0.0
            me_prev_step_clean_undamped = False
            me_prev_factor_clean_unscaled = False
            me_last_H_frozen = None
            me_last_H_eff_frozen = None
            me_last_diag_g_frozen: Optional[np.ndarray] = None
            me_vp_cached_H = None
            me_vp_cached_x: Optional[np.ndarray] = None
            _bdr_plateau_state: dict = {"domain": "multi_energy"}  # BDR 中间轮次残差空间平台早停状态（每次估计调用独立）
            for iteration in range(1, eff_hyb_max_iter + 1):
                if me_so2_gp_cooldown > 0:
                    me_so2_gp_cooldown -= 1
                if _me_state_out_of_bounds(x):
                    break
                me_mixed_refreshed = False
                for _fk_it, _fest_it in self.fluid_estimators.items():
                    _fest_it._cur_solve_iter = iteration
                    if _fest_it._mixed_active() and iteration in (2, 4):
                        _fsl_it = self.fluid_state_slices.get(_fk_it)
                        if _fsl_it is not None:
                            _fest_it._refresh_pipe_law_sigma(x[_fsl_it])
                            z_est_valid = False
                            me_mixed_refreshed = True
                if me_mixed_refreshed:
                    me_aa.reset()
                    me_tr_ctrl.reset()
                    me_lbfgs_s.clear()
                    me_lbfgs_y.clear()
                    me_lbfgs_prev_x = None
                    me_lbfgs_prev_g = None
                    me_vp_cached_H = None
                    me_vp_cached_x = None
                H = None
                if not z_est_valid:
                    z_est[:] = self._evaluate_multi_energy(x)[rows]
                    self._multi_energy_measurement_residual(
                        z_est,
                        measurement_rows=rows,
                        out=residual,
                    )
                    objective = self._weighted_objective(weight, residual)
                    residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                    z_est_valid = True
                if (
                    me_huber_base_w is not None
                    and me_huber_real_mask is not None
                    and not me_irls_frozen
                ):
                    if me_zi_softened or iteration <= me_irls_warmup_cap:
                        hk_m = float(_huber_irls_k)
                        if iteration == 1 and cached_H is not None:
                            H = cached_H
                            cached_H = None
                        else:
                            H = _jac_rows_fast(x)
                        H_mgm = H
                        if is_sparse_matrix(H) and H.nnz > 0 and me_state_scales.size == int(H.shape[1]):
                            H_csr_m = H if getattr(H, "format", None) == "csr" else H.tocsr()
                            H_mgm = H_csr_m.copy()
                            H_mgm.data = H_csr_m.data * me_state_scales[H_csr_m.indices]
                        base_cur_mw = weight if me_zi_softened else me_huber_base_w
                        w_mgm_eff, w_mgm_changed = compute_schweppe_gm_weights(
                            H_mgm,
                            residual,
                            me_huber_base_w,
                            me_huber_real_mask,
                            hk_m,
                            current_weights=base_cur_mw,
                        )
                        if w_mgm_changed and not np.array_equal(w_mgm_eff, weight):
                            weight = w_mgm_eff
                            uniform_weight = None
                            weights_are_uniform = False
                            if weighted_residual is None:
                                weighted_residual = np.empty_like(weight)
                            objective = self._weighted_objective(weight, residual)
                    else:
                        # 两阶段定权 IRLS：热身步结束后冻结鲁棒权重为定权光滑 WLS，释放前期变权重遗留的周期微阻尼锁
                        me_irls_frozen = True
                        min_cycle_damping = 0.0
                        singular_wall_hits = 0
                        singular_wall_floor = 0.0
                        damp_cycle_count = 0
                        force_lm_damping = min(force_lm_damping, 1.0e-4)
                step_damping = float(force_lm_damping)
                dx = None
                rhs = None
                diag_g = None
                used_me_frozen_step = False
                me_extrapolated_this_iter = False
                # 主迭代冻结因子（严格限定上步为无缩放无阻尼纯净分解、沿用因果一致化 H_eff 且核验盒边界无外推贴边）
                if (
                    H is None
                    and use_aat
                    and aat_solver is not None
                    and n_me_state >= 500
                    and step_damping == 0.0
                    and me_huber_base_w is None
                    and not me_mixed_refreshed
                    and not me_zi_softened
                    and me_prev_factor_clean_unscaled
                    and me_last_H_frozen is not None
                    and me_last_H_eff_frozen is not None
                    and me_prev_step_clean_undamped
                    and prev_scaled_correction < 5e-2
                    and me_last_factor_x_disp < 0.12
                    and me_frozen_steps < 3
                    and me_frozen_fail_count < 2
                ):
                    rhs_me_try = np.asarray(me_last_H_eff_frozen.T @ (weight * residual), dtype=np.float64).ravel()
                    if rhs_me_try.size == n_me_state:
                        dx_pu_me_try = aat_solver.solve_with_cached_factor(rhs_me_try * me_state_scales)
                        if dx_pu_me_try is not None and dx_pu_me_try.size == n_me_state and np.all(np.isfinite(dx_pu_me_try)):
                            dx_me_try = dx_pu_me_try * me_state_scales
                            me_fixed_sc_f = np.maximum(1.0, me_state_scales)
                            bt_f = 1.0e-5 * me_fixed_sc_f
                            pin_out_f = (
                                (np.isfinite(me_box_lo) & (x <= me_box_lo + bt_f) & (dx_me_try < 0.0))
                                | (np.isfinite(me_box_hi) & (x >= me_box_hi - bt_f) & (dx_me_try > 0.0))
                            )
                            if not bool(np.any(pin_out_f)):
                                sc_me_try = float(np.max(np.abs(dx_me_try) / me_fixed_sc_f))
                                if sc_me_try < self.tol or sc_me_try <= 0.45 * prev_scaled_correction:
                                    H = me_last_H_frozen
                                    dx = dx_me_try
                                    rhs = rhs_me_try
                                    diag_g = me_last_diag_g_frozen
                                    used_me_frozen_step = True
                                else:
                                    me_frozen_fail_count += 1
                if not used_me_frozen_step:
                    if H is None:
                        if iteration == 1 and cached_H is not None:
                            H = cached_H
                            cached_H = None
                        elif (
                            me_vp_cached_H is not None
                            and me_vp_cached_x is not None
                            and (not me_zi_softened)
                            and x.shape == me_vp_cached_x.shape
                            and np.array_equal(x, me_vp_cached_x)
                        ):
                            # 0-ULP 复用上轮热力变量投影未采纳时已装配的完整稀疏雅可比
                            H = me_vp_cached_H
                        else:
                            H = _jac_rows_fast(x)
                    me_vp_cached_H = None
                    me_vp_cached_x = None
                    try:
                        _me_solve_state["fallback_damping"] = 0.0
                        dx, rhs, diag_g = _solve_me_step(H, residual, step_damping)
                        _fb_d_me = float(_me_solve_state.get("fallback_damping", 0.0))
                        if np.isfinite(_fb_d_me) and _fb_d_me > step_damping:
                            step_damping = _fb_d_me
                    except Exception:
                        dx = None
                if dx is None or (dx.size and not np.all(np.isfinite(dx))):
                    for beta_try in (1e-4, 1e-2, 1e-1, 1.0, 10.0):
                        if beta_try <= step_damping:
                            continue
                        try:
                            dx_try, rhs_try, diag_try = _solve_me_step(H, residual, beta_try)
                            if dx_try.size == n_me_state and np.all(np.isfinite(dx_try)):
                                dx, rhs, diag_g = dx_try, rhs_try, diag_try
                                step_damping = beta_try
                                force_lm_damping = beta_try
                                break
                        except Exception:
                            continue
                if dx is None or (dx.size and not np.all(np.isfinite(dx))):
                    break

                last_used_damping = step_damping
                me_fixed_scale = np.maximum(1.0, me_state_scales)
                dx_orig_for_slope_me = dx
                # 仅在非 BDR 纯估计的紧本构阶段且任一混合流体无源管道切线步长发生近零流除零爆冲 (>8 sc 且 >8x 精确回拉步长) 时，
                # 将真正爆冲的纯从属列纳入局部精确回拉；BDR 阶段禁用防粗差污染压差直接传导并抹平 PIPE_LAW 残差
                me_slave_pf_map: Dict[str, np.ndarray] = {}
                _me_cand_slave_map: Dict[str, np.ndarray] = {}
                _in_bdr_sl_me = bool(
                    _allow_bdr_inexact_stop
                    or (self._bdr_iter_accum is not None)
                    or (self._bdr_shared_aat_holder is not None)
                )
                if (
                    (not _in_bdr_sl_me)
                    and (not me_zi_softened)
                    and bool(self.fluid_estimators)
                    and has_me_pipe_law
                    and H is not None
                    and is_sparse_matrix(H)
                    and dx.size == n_me_state
                ):
                    for _fk_sl, _fest_sl in self.fluid_estimators.items():
                        _sl_sl = self.fluid_state_slices.get(_fk_sl)
                        if _sl_sl is None or (not _fest_sl._mixed_active()) or int(getattr(_fest_sl, "n_passive_flow", 0)) <= 0:
                            continue
                        _g0_chk = int(_sl_sl.start) + int(_fest_sl.base_passive_flow)
                        _g1_chk = _g0_chk + int(_fest_sl.n_passive_flow)
                        if float(np.max(np.abs(dx[_g0_chk:_g1_chk]) / me_fixed_scale[_g0_chk:_g1_chk])) <= 8.0:
                            continue
                        _sm_sl = _fest_sl._find_slave_passive_flow_mask(
                            H,
                            col_offset=int(_sl_sl.start),
                            pipe_law_row_mask=me_pipe_law_mask,
                        )
                        if _sm_sl.size > 0 and bool(np.any(_sm_sl)):
                            _me_cand_slave_map[_fk_sl] = _sm_sl

                def _retract_me_slave_pf(cand_vec: np.ndarray, mask_map: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
                    use_map = me_slave_pf_map if mask_map is None else mask_map
                    if not use_map:
                        return cand_vec
                    out_sv = cand_vec.copy()
                    for _fk_sv, _sm_sv in use_map.items():
                        _fest_sv = self.fluid_estimators[_fk_sv]
                        _sl_sv = self.fluid_state_slices[_fk_sv]
                        _bfn_sv = getattr(_fest_sv, "state_bounds", None)
                        _lo_sv, _hi_sv = _bfn_sv() if callable(_bfn_sv) else (None, None)
                        out_sv[_sl_sv] = _fest_sv._retract_masked_pipe_flows_exact(
                            out_sv[_sl_sv], _sm_sv, state_lo=_lo_sv, state_hi=_hi_sv
                        )
                    return out_sv

                if _me_cand_slave_map and dx.size == n_me_state:
                    _x_sl_me_try = self._apply_multi_energy_state_bounds(x + dx, ref_x=x)
                    _x_sl_me_ret = _retract_me_slave_pf(_x_sl_me_try, _me_cand_slave_map)
                    _dx_sl_upd = None
                    for _fk_sr, _sm_sr in _me_cand_slave_map.items():
                        _fest_sr = self.fluid_estimators[_fk_sr]
                        _sl_sr = self.fluid_state_slices[_fk_sr]
                        _g0_sr = int(_sl_sr.start) + int(_fest_sr.base_passive_flow)
                        _g1_sr = _g0_sr + int(_fest_sr.n_passive_flow)
                        _dq_ex_m = _x_sl_me_ret[_g0_sr:_g1_sr] - x[_g0_sr:_g1_sr]
                        _dq_tn_m = dx[_g0_sr:_g1_sr]
                        _sc_sl_m = me_fixed_scale[_g0_sr:_g1_sr]
                        _blow_m = _sm_sr & (np.abs(_dq_tn_m) > np.maximum(8.0 * np.abs(_dq_ex_m), 8.0 * _sc_sl_m))
                        if bool(np.any(_blow_m)):
                            me_slave_pf_map[_fk_sr] = _blow_m
                            if _dx_sl_upd is None:
                                _dx_sl_upd = dx.copy()
                            _dx_sl_upd[_g0_sr:_g1_sr][_blow_m] = _dq_ex_m[_blow_m]
                    if _dx_sl_upd is not None:
                        dx = _dx_sl_upd
                # 全能域盒约束积极集消元与投影 KKT 清零：
                # 当任意电/气/热/水状态已紧贴物理上下界且搜索方向继续推向界外时，固定贴墙列重解一步使相邻自由节点真实接管守恒配平，
                # 并将贴墙分量的投影步长与墙外投影梯度置 0，根除僵尸常数步长触发的阻尼锯齿极限环与零注入截断破缺。
                box_tol_me = 1.0e-5 * me_fixed_scale
                at_box_lo = np.isfinite(me_box_lo) & (x <= me_box_lo + box_tol_me)
                at_box_hi = np.isfinite(me_box_hi) & (x >= me_box_hi - box_tol_me)
                active_box_pin = np.zeros(n_me_state, dtype=bool)
                # 缓存未 pin 的真实全量正规阵对角元，防止积极集重解覆写 _me_solve_state["diag_g_full"] 致 kkt_inf 虚高
                _diag_g_full_unpinned = _me_solve_state.get("diag_g_full")
                if _diag_g_full_unpinned is not None:
                    _diag_g_full_unpinned = np.asarray(_diag_g_full_unpinned, dtype=np.float64).copy()
                if dx.size == n_me_state and (bool(np.any(at_box_lo)) or bool(np.any(at_box_hi))):
                    raw_bp_mask = (at_box_lo & (dx < 0.0)) | (at_box_hi & (dx > 0.0))
                    n_raw_bp = int(np.count_nonzero(raw_bp_mask))
                    raw_scaled_step = float(np.max(np.abs(dx) / me_fixed_scale)) if dx.size else 0.0
                    is_mid_bdr_fast = bool(_allow_bdr_inexact_stop and _max_iter_cap is not None)
                    # 贴边集规模可控（<=5%）且处于局部细化/阻尼受阻阶段时启用积极集约化重解（全尺度一致，避免早期大步长无谓重解）
                    allow_bp_resolve = (
                        n_raw_bp > 0
                        and n_raw_bp < n_me_state
                        and n_raw_bp <= max(64, int(0.05 * n_me_state))
                        and (
                            (not is_mid_bdr_fast and (raw_scaled_step < 0.5 or step_damping > 0.0 or backtrack_streak >= 1))
                            or (is_mid_bdr_fast and (raw_scaled_step < 0.05 or backtrack_streak >= 2))
                        )
                    )
                    if allow_bp_resolve:
                        for _bp_pass in range(2):
                            new_bp = (~active_box_pin) & ((at_box_lo & (dx < 0.0)) | (at_box_hi & (dx > 0.0)))
                            if not bool(np.any(new_bp)):
                                break
                            active_box_pin |= new_bp
                            if int(np.count_nonzero(active_box_pin)) >= n_me_state:
                                break
                            try:
                                dx_bp, _, _ = _solve_me_step(H, residual, step_damping, pinned_mask=active_box_pin)
                                if dx_bp is not None and dx_bp.size == n_me_state and np.all(np.isfinite(dx_bp)):
                                    dx = dx_bp
                                    dx_orig_for_slope_me = dx_bp
                                    if _me_cand_slave_map:
                                        _x_sl_bp_try = self._apply_multi_energy_state_bounds(x + dx, ref_x=x)
                                        _x_sl_bp_ret = _retract_me_slave_pf(_x_sl_bp_try, _me_cand_slave_map)
                                        _dx_bp_upd = None
                                        me_slave_pf_map = {}
                                        for _fk_sbp, _sm_sbp in _me_cand_slave_map.items():
                                            _fest_sbp = self.fluid_estimators[_fk_sbp]
                                            _sl_sbp = self.fluid_state_slices[_fk_sbp]
                                            _g0_sbp = int(_sl_sbp.start) + int(_fest_sbp.base_passive_flow)
                                            _g1_sbp = _g0_sbp + int(_fest_sbp.n_passive_flow)
                                            _dq_ex_bp = _x_sl_bp_ret[_g0_sbp:_g1_sbp] - x[_g0_sbp:_g1_sbp]
                                            _dq_tn_bp = dx[_g0_sbp:_g1_sbp]
                                            _sc_sl_bp = me_fixed_scale[_g0_sbp:_g1_sbp]
                                            _blow_bp = _sm_sbp & (np.abs(_dq_tn_bp) > np.maximum(8.0 * np.abs(_dq_ex_bp), 8.0 * _sc_sl_bp))
                                            if bool(np.any(_blow_bp)):
                                                me_slave_pf_map[_fk_sbp] = _blow_bp
                                                if _dx_bp_upd is None:
                                                    _dx_bp_upd = dx.copy()
                                                _dx_bp_upd[_g0_sbp:_g1_sbp][_blow_bp] = _dq_ex_bp[_blow_bp]
                                        if _dx_bp_upd is not None:
                                            dx = _dx_bp_upd
                                    _fb_bp_d = float(_me_solve_state.get("fallback_damping", 0.0))
                                    if _fb_bp_d > step_damping:
                                        step_damping = _fb_bp_d
                                else:
                                    break
                            except Exception:
                                break
                rhs_true_me = rhs
                if (
                    tbal_causal_active
                    and H is not None
                    and bool(np.any(me_th_col_mask))
                    and _need_release_tbal_causal()
                ):
                    # 与 _release_tbal_causal_if_inconsistent 共用同一判据，确保求解器与 KKT 考卷严格一致杜绝死锁
                    try:
                        rhs_true_me = np.asarray(H.T @ (weight * residual), dtype=np.float64).ravel()
                    except Exception:
                        rhs_true_me = rhs
                eff_dx = dx
                eff_rhs = rhs_true_me
                if dx.size == n_me_state and (bool(np.any(at_box_lo)) or bool(np.any(at_box_hi))):
                    pinned_dx = active_box_pin | (at_box_lo & (dx < 0.0)) | (at_box_hi & (dx > 0.0))
                    if bool(np.any(pinned_dx)):
                        eff_dx = dx.copy()
                        eff_dx[pinned_dx] = 0.0
                    if rhs_true_me is not None and rhs_true_me.size == n_me_state:
                        pinned_rhs = (at_box_lo & (rhs_true_me < 0.0)) | (at_box_hi & (rhs_true_me > 0.0))
                        if bool(np.any(pinned_rhs)):
                            eff_rhs = rhs_true_me.copy()
                            eff_rhs[pinned_rhs] = 0.0
                max_correction = float(np.max(np.abs(eff_dx))) if eff_dx.size else 0.0
                scaled_correction = (
                    float(np.max(np.abs(eff_dx) / me_fixed_scale))
                    if eff_dx.size
                    else 0.0
                )
                _diag_g_kkt = _diag_g_full_unpinned if _diag_g_full_unpinned is not None else _me_solve_state.get("diag_g_full")
                if _diag_g_kkt is None or int(np.asarray(_diag_g_kkt).size) != n_me_state:
                    _diag_g_kkt = diag_g
                if rhs_true_me is not None and _diag_g_kkt is not None and rhs_true_me.size > 0:
                    _, kkt_inf = projected_box_kkt_residual(
                        x,
                        rhs_true_me,
                        _diag_g_kkt,
                        np.arange(n_me_state, dtype=np.intp),
                        me_box_lo,
                        me_box_hi,
                        margin=box_tol_me,
                        state_scales=me_fixed_scale,
                        diag_floor=1e-12,
                    )
                else:
                    kkt_inf = np.inf
                pred_drop_me = (
                    float(np.dot(eff_rhs, eff_dx))
                    if (eff_rhs is not None and eff_rhs.size == eff_dx.size and np.all(np.isfinite(eff_dx)))
                    else 0.0
                )
                conv_obj_tol_me = max(1e-12, 1e-9 * (abs(objective) + 1.0))
                me_soft_gate = max(5e-4, 50.0 * tol_guard) if me_zi_mid_bridged else max(1.0e-5, 10.0 * tol_guard)
                me_soft_limit_base = max(6, min(12, int(0.22 * eff_hyb_max_iter)))
                # 当大跨度平启动仍处于高速下降主干道（scaled_correction > 1.0 且近 4 步降幅 > 10%）时，
                # 延后紧零注入/本构硬切至多至 0.45*cap（至多 18 步），避免中途拉满 1e8 权重触发弯曲流形 Maratos 死锁
                me_soft_fast_drop = bool(
                    scaled_correction > 1.0
                    and len(me_obj_window) >= 4
                    and np.isfinite(objective)
                    and (me_obj_window[-4] - float(objective)) > 0.10 * max(abs(me_obj_window[-4]), 1.0)
                )
                me_soft_limit_eff = (
                    max(me_soft_limit_base, min(18, int(0.45 * eff_hyb_max_iter)))
                    if me_soft_fast_drop
                    else me_soft_limit_base
                )
                me_soft_init_done = bool(
                    me_zi_softened and (not me_zi_mid_bridged) and iteration >= me_soft_limit_eff
                )
                me_bridge_done = bool(
                    me_zi_mid_bridged and me_zi_softened and (iteration - me_zi_bridge_start_iter) >= max(8, min(14, int(0.25 * eff_hyb_max_iter)))
                )
                if me_soft_init_done or me_bridge_done or (
                    me_zi_softened
                    and iteration >= 2
                    and pred_drop_me <= max(1e-6, (1e-3 if me_zi_mid_bridged else 1e-4) * (abs(objective) + 1.0))
                    and (
                        (scaled_correction < me_soft_gate and kkt_inf <= max(1e-3, 500.0 * tol_guard))
                        or (
                            step_damping > 0.0
                            and scaled_correction < max(me_soft_gate, 5e-5, 50.0 * tol_guard)
                            and kkt_inf <= max(1e-3, 500.0 * tol_guard)
                        )
                    )
                ):
                    _activate_me_tight_zi(iteration)
                    continue
                if (
                    step_damping == 0.0
                    and scaled_correction < self.tol
                    and kkt_inf <= max(1e-5, 10.0 * tol_guard)
                    and pred_drop_me <= conv_obj_tol_me
                ):
                    if me_zi_softened and iteration < eff_hyb_max_iter:
                        _activate_me_tight_zi(iteration)
                        continue
                    if _release_tbal_causal_if_inconsistent(iteration):
                        continue
                    conv_tag_me[0] = False
                    converged = True
                    evaluated_at_final_x = not used_me_frozen_step
                    if verbose:
                        _print_iteration(iteration, objective, residual_inf, max_correction, None, True)
                    break
                if (
                    step_damping <= 1.0e-5
                    and (not me_zi_softened)
                    and np.isfinite(pred_drop_me)
                    and 0.0 <= pred_drop_me <= 5.0e-4
                    and kkt_inf <= max(1.0e-3, 1000.0 * tol_guard)
                ):
                    # Mahalanobis 统计驻点证书（Fisher 信息 SNR² 核心子空间守卫，与 FluidStateEstimator 严格对齐）：
                    # 全步预测卡方降幅 rhs^T dx <= 5e-4（不足 0.022σ）时，仅校验有有效观测支撑的核心状态（G_jj * scale_j^2 >= 1.0），
                    # 防止 1e-4 极弱伪量测盲区自由度的无代价横跳阻断驻点认证引发 200 步空转。
                    core_rel_ok_me = True
                    if dx is not None and dx.size == n_me_state and _diag_g_kkt is not None and int(np.asarray(_diag_g_kkt).size) == n_me_state:
                        dg_me_c = np.asarray(_diag_g_kkt, dtype=np.float64)
                        snr2_me = np.where(np.isfinite(dg_me_c) & (dg_me_c > 0.0), dg_me_c, 0.0) * (me_fixed_scale * me_fixed_scale)
                        strong_me = snr2_me >= 1.0
                        if np.any(strong_me):
                            core_rel_me = float(np.max(np.abs(dx[strong_me]) / me_fixed_scale[strong_me]))
                            core_rel_ok_me = bool(core_rel_me <= max(5.0e-2, 5000.0 * tol_guard))
                    else:
                        core_rel_ok_me = bool(scaled_correction < max(5.0e-3, 500.0 * tol_guard))
                    if core_rel_ok_me:
                        if _release_tbal_causal_if_inconsistent(iteration):
                            continue
                        conv_tag_me[0] = False
                        converged = True
                        evaluated_at_final_x = not used_me_frozen_step
                        if verbose:
                            _print_iteration(iteration, objective, residual_inf, max_correction, None, True)
                        break
                if (
                    step_damping == 0.0
                    and not me_zi_softened
                    and iteration >= 8
                    and scaled_correction < self.tol
                    and pred_drop_me <= max(1.0e-2, 2.0e-4 * (abs(objective) + 1.0))
                ) or (
                    step_damping > 0.0
                    and scaled_correction < max(1.0e-5, 10.0 * tol_guard)
                    and kkt_inf <= max(1.0e-4, 100.0 * tol_guard)
                    and pred_drop_me <= max(1.0e-8, 1.0e-7 * (abs(objective) + 1.0))
                ):
                    if me_zi_softened and iteration < eff_hyb_max_iter:
                        _activate_me_tight_zi(iteration)
                        continue
                    if _release_tbal_causal_if_inconsistent(iteration):
                        continue
                    conv_tag_me[0] = False
                    converged = True
                    evaluated_at_final_x = not used_me_frozen_step
                    if verbose:
                        _print_iteration(iteration, objective, residual_inf, max_correction, None, True)
                    break

                accepted = False
                stationary = False
                used_cross_zero_halving = False
                step_scale = 1.0
                me_hit_dyn_clamp = False
                if me_v_cols.size and dx.size:
                    max_v_dx = float(np.max(np.abs(dx[me_v_cols])))
                    if max_v_dx > 0.35:
                        step_scale = min(step_scale, 0.35 / max_v_dx)
                if me_a_cols.size and dx.size:
                    max_a_dx = float(np.max(np.abs(dx[me_a_cols])))
                    if max_a_dx > 0.75:
                        step_scale = min(step_scale, 0.75 / max_a_dx)
                if dx.size:
                    grow_ratio_me = _me_pot_dyn_ratio(x)
                    dyn_step_scale = np.maximum(
                        np.where(
                            grow_ratio_me > 1.15,
                            3.0 * grow_ratio_me * me_flat_abs_ref,
                            me_fixed_scale,
                        ),
                        me_flow_step_floor,
                    )
                    if bool(np.any(me_th_col_mask)):
                        th_scaled_dx = float(np.max(np.abs(dx[me_th_col_mask]) / dyn_step_scale[me_th_col_mask]))
                        if th_scaled_dx > 1.5:
                            dx = dx.copy()
                            dx[me_th_col_mask] *= 1.5 / th_scaled_dx
                    dyn_scaled_correction = (
                        float(np.max(np.abs(dx[me_core_step_mask]) / dyn_step_scale[me_core_step_mask]))
                        if bool(np.any(me_core_step_mask))
                        else float(np.max(np.abs(dx) / dyn_step_scale))
                    )
                    # 连续 >= 6 步处于静态 1.5 限幅钳位且目标持续严格单调下降时，平滑指数放宽有效步长上限，
                    # 消除解耦热重锚/大跨度量纲耦合变量的匀速龟爬（前 5 步严格维持 1.5 防止含粗差首步暴冲）
                    me_dyn_step_cap = (
                        min(1000.0, 1.5 * (2.0 ** min(me_clamp_mono_streak - 5, 10)))
                        if me_clamp_mono_streak >= 6
                        else 1.5
                    )
                    me_hit_dyn_clamp = bool(dyn_scaled_correction > 1.5)
                    if dyn_scaled_correction > me_dyn_step_cap:
                        step_scale = min(step_scale, me_dyn_step_cap / dyn_scaled_correction)

                # 识别可压缩管网零流量死胡同 sign(du)*sqrt(|du|)=0 的 2x 跨零过冲翻转，施加 0.5 阻尼步直落根邻域
                cur_dx_pu = (dx / me_fixed_scale) if dx.size else np.empty(0, dtype=np.float64)
                if prev_accepted_step_pu is not None and cur_dx_pu.size == prev_accepted_step_pu.size and cur_dx_pu.size > 0:
                    n_cur_pu = float(np.linalg.norm(cur_dx_pu))
                    n_prev_pu = float(np.linalg.norm(prev_accepted_step_pu))
                    if (
                        n_cur_pu > 1e-6
                        and n_prev_pu > 1e-6
                        and 0.35 * n_prev_pu <= n_cur_pu <= 2.8 * n_prev_pu
                        and float(np.dot(cur_dx_pu, prev_accepted_step_pu)) < -0.70 * n_cur_pu * n_prev_pu
                    ):
                        step_scale = min(step_scale, 0.5)
                        used_cross_zero_halving = True
                        if force_lm_damping > 0.1:
                            force_lm_damping = 0.05

                previous_objective = objective
                obj_tol = max(1e-12, 1e-10 * (abs(objective) + 1.0))
                # 线搜索方向导数须与实际生成 dx 的有效梯度 rhs 及原始切线方向对齐，确保下降性校验严格自洽
                ls_slope = (
                    -float(np.dot(rhs, dx_orig_for_slope_me))
                    if (rhs is not None and rhs.size == dx_orig_for_slope_me.size)
                    else 0.0
                )
                init_step_scale = float(step_scale)
                ls_backtracked = False
                nonfinite_trials = 0
                causal_sync_tried = False
                best_core_cand = None
                best_core_obj = np.inf
                has_tbal_causal = (
                    tbal_causal_active
                    and me_tbal_row_mask is not None
                    and bool(np.any(me_tbal_row_mask))
                    and bool(np.any(me_th_col_mask))
                )
                core_obj_base = (
                    float(np.dot(weight[~me_tbal_row_mask], residual[~me_tbal_row_mask] ** 2))
                    if has_tbal_causal
                    else np.inf
                )
                has_mixed_fluid_retract = any(
                    bool(getattr(fe_r, "_mixed_active", lambda: False)()) and int(getattr(fe_r, "n_passive_flow", 0)) > 0
                    for fe_r in self.fluid_estimators.values()
                )
                # 更新 P-LBFGS 历史（在完整状态切空间学习非零残差强二阶曲率，不人为清零无源流量列，避免 H_0 中 PIPE_LAW 焊死压势步长）
                _me_in_homotopy_lb = bool(has_mixed_fluid_retract and iteration <= 10)
                if (
                    me_zi_softened
                    or me_mixed_refreshed
                    or _me_in_homotopy_lb
                    or bool(used_me_frozen_step)
                    or (me_huber_base_w is not None and not me_irls_frozen)
                    or bool(_me_solve_state.get("causal_truncated", False))
                ):
                    me_lbfgs_s.clear()
                    me_lbfgs_y.clear()
                    me_lbfgs_prev_x = None
                    me_lbfgs_prev_g = None
                elif rhs is not None and rhs.size == n_me_state and np.all(np.isfinite(rhs)):
                    cur_g_lbfgs = -rhs
                    if me_lbfgs_prev_x is not None and me_lbfgs_prev_g is not None:
                        s_lb = x - me_lbfgs_prev_x
                        y_lb = cur_g_lbfgs - me_lbfgs_prev_g
                        if bool(np.any(active_box_pin)):
                            s_lb = np.where(active_box_pin, 0.0, s_lb)
                            y_lb = np.where(active_box_pin, 0.0, y_lb)
                        sy_lb = float(np.dot(s_lb, y_lb))
                        sn_lb = float(np.linalg.norm(s_lb))
                        yn_lb = float(np.linalg.norm(y_lb))
                        if np.isfinite(sy_lb) and sy_lb > 1.0e-10 * sn_lb * yn_lb and sn_lb > 1.0e-12:
                            me_lbfgs_s.append(s_lb)
                            me_lbfgs_y.append(y_lb)
                            if len(me_lbfgs_s) > me_lbfgs_mem:
                                me_lbfgs_s.pop(0)
                                me_lbfgs_y.pop(0)
                    me_lbfgs_prev_x = x.copy()
                    me_lbfgs_prev_g = cur_g_lbfgs.copy()

                # 每轮迭代前显式重置本轮起算点与 GP 探针缓存，杜绝 P-LBFGS / 因果同步跳过常规线搜索时跨迭代复用陈旧探针与 (x, dx) 错配
                x_iter_start = x
                me_gp_probe_cands: List[Tuple[float, np.ndarray]] = []
                # 受阻强弯曲谷 P-LBFGS 拟二阶方向加速（零额外分解：直接复用当前步 CHOLMOD/PARDISO 因子作为精确预条件器 H_0）
                h0_sc_lb = _me_solve_state.get("h0_scale")
                if (
                    not me_zi_softened
                    and iteration >= 10
                    and use_aat
                    and aat_solver is not None
                    and h0_sc_lb is not None
                    and len(me_lbfgs_s) >= 2
                    and (
                        step_damping > 0.0
                        or backtrack_streak > 0
                        or cycle_slow_streak >= 3
                        or (iteration >= 18 and np.isfinite(last_accepted_max_correction) and last_accepted_max_correction > 1.0e-3)
                    )
                    and rhs is not None
                    and rhs.size == n_me_state
                ):
                    try:
                        has_pin_lb = bool(np.any(active_box_pin))
                        q_lb = np.where(active_box_pin, 0.0, -rhs) if has_pin_lb else (-rhs.copy())
                        m_lb = len(me_lbfgs_s)
                        a_lb = [0.0] * m_lb
                        rho_lb = [0.0] * m_lb
                        for _i_lb in range(m_lb - 1, -1, -1):
                            _sy = float(np.dot(me_lbfgs_s[_i_lb], me_lbfgs_y[_i_lb]))
                            if _sy > 1.0e-14:
                                rho_lb[_i_lb] = 1.0 / _sy
                                _ai = rho_lb[_i_lb] * float(np.dot(me_lbfgs_s[_i_lb], q_lb))
                                a_lb[_i_lb] = _ai
                                q_lb = q_lb - _ai * me_lbfgs_y[_i_lb]
                        z_lb_raw = aat_solver.solve_with_cached_factor_scaled(q_lb * h0_sc_lb)
                        if z_lb_raw is not None and z_lb_raw.size == n_me_state and np.all(np.isfinite(z_lb_raw)):
                            z_lb = np.asarray(z_lb_raw, dtype=np.float64) * h0_sc_lb
                            if has_pin_lb:
                                z_lb = np.where(active_box_pin, 0.0, z_lb)
                            for _i_lb in range(m_lb):
                                if rho_lb[_i_lb] > 0.0:
                                    _bi = rho_lb[_i_lb] * float(np.dot(me_lbfgs_y[_i_lb], z_lb))
                                    z_lb = z_lb + me_lbfgs_s[_i_lb] * (a_lb[_i_lb] - _bi)
                            dx_lb = -z_lb
                            if has_pin_lb:
                                dx_lb[active_box_pin] = 0.0
                            # 严格下降性校验：rhs^T dx_lb = -g^T dx_lb > 0，且比普通步明显更有潜力时做快速线搜索择优
                            if np.all(np.isfinite(dx_lb)) and float(np.dot(rhs, dx_lb)) > 1.0e-12 * max(1.0, abs(pred_drop_me)):
                                lb_sc = 1.0
                                if me_v_cols.size:
                                    _mv_lb = float(np.max(np.abs(dx_lb[me_v_cols])))
                                    if _mv_lb > 0.35:
                                        lb_sc = min(lb_sc, 0.35 / _mv_lb)
                                if me_a_cols.size:
                                    _ma_lb = float(np.max(np.abs(dx_lb[me_a_cols])))
                                    if _ma_lb > 0.75:
                                        lb_sc = min(lb_sc, 0.75 / _ma_lb)

                                def _retract_lb_cand(cand_vec: np.ndarray) -> np.ndarray:
                                    if not has_mixed_fluid_retract:
                                        return cand_vec
                                    out_v = cand_vec.copy()
                                    for _fk_r, _fest_r in self.fluid_estimators.items():
                                        _sl_r = self.fluid_state_slices.get(_fk_r)
                                        _rfn = getattr(_fest_r, "_retract_all_pipe_flows_exact", None)
                                        if _sl_r is not None and _rfn is not None and _fest_r._mixed_active():
                                            _sub_r = out_v[_sl_r].copy()
                                            _bfn_r = getattr(_fest_r, "state_bounds", None)
                                            _lo_r, _hi_r = _bfn_r() if callable(_bfn_r) else (None, None)
                                            out_v[_sl_r] = _rfn(_sub_r, state_lo=_lo_r, state_hi=_hi_r)
                                    return self._apply_multi_energy_state_bounds(out_v, ref_x=x)

                                # 先算普通步在首试探点目标，再与 P-LBFGS 步择优（不抢占常规快收步，只在显著更优时采用）
                                cand_std0 = _retract_lb_cand(self._apply_multi_energy_state_bounds(x + step_scale * dx, ref_x=x))
                                obj_std0 = np.inf
                                if not _me_state_out_of_bounds(cand_std0):
                                    _z0 = self._evaluate_multi_energy(cand_std0)[rows]
                                    _r0 = np.empty_like(candidate_residual)
                                    self._multi_energy_measurement_residual(_z0, measurement_rows=rows, out=_r0)
                                    obj_std0 = self._weighted_objective(weight, _r0)
                                best_lb_cand = None
                                best_lb_obj = min(objective, obj_std0) if np.isfinite(obj_std0) else objective
                                for _al_lb in (lb_sc, 0.5 * lb_sc, 0.25 * lb_sc):
                                    c_lb = _retract_lb_cand(self._apply_multi_energy_state_bounds(x + _al_lb * dx_lb, ref_x=x))
                                    if _me_state_out_of_bounds(c_lb):
                                        continue
                                    z_lb_e = self._evaluate_multi_energy(c_lb)[rows]
                                    r_lb_e = np.empty_like(candidate_residual)
                                    self._multi_energy_measurement_residual(z_lb_e, measurement_rows=rows, out=r_lb_e)
                                    o_lb_e = self._weighted_objective(weight, r_lb_e)
                                    if np.isfinite(o_lb_e) and o_lb_e < best_lb_obj - max(1e-12, 1e-6 * (abs(objective) + 1.0)):
                                        best_lb_obj = o_lb_e
                                        best_lb_cand = (c_lb, z_lb_e, r_lb_e, o_lb_e, _al_lb)
                                        break
                                if best_lb_cand is not None:
                                    c_lb, z_lb_e, r_lb_e, o_lb_e, _al_lb = best_lb_cand
                                    actual_abs_dx = float(np.max(np.abs(c_lb - x))) if x.size else 0.0
                                    actual_scaled_dx = (
                                        float(np.max(np.abs(c_lb - x) / np.maximum(np.abs(x), 1.0)))
                                        if x.size
                                        else 0.0
                                    )
                                    last_accepted_max_correction = actual_abs_dx
                                    prev_accepted_step_pu = (c_lb - x) / me_fixed_scale if x.size else None
                                    x = c_lb
                                    z_est[:] = z_lb_e
                                    residual[:] = r_lb_e
                                    objective = o_lb_e
                                    residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                    step_scale = float(_al_lb)
                                    accepted = True
                                    ls_backtracked = False
                    except Exception:
                        pass

                if not accepted:
                  for _attempt in range(20):
                    raw_candidate = x + step_scale * dx
                    if not np.all(np.isfinite(raw_candidate)):
                        nonfinite_trials += 1
                        if nonfinite_trials >= 10:
                            break
                        step_scale *= 0.5
                        continue
                    # 先投影下界（如 voltage_floor / 流体势能防穿零下界 / 蒸汽焓下界），避免电压贴近下界轻碰时在 it=1 误判越界
                    candidate = self._apply_multi_energy_state_bounds(raw_candidate, ref_x=x)
                    if me_slave_pf_map:
                        candidate = _retract_me_slave_pf(candidate)
                    if _me_state_out_of_bounds(candidate):
                        step_scale *= 0.5
                        continue
                    candidate_z_est[:] = self._evaluate_multi_energy(candidate)[rows]
                    self._multi_energy_measurement_residual(
                        candidate_z_est,
                        measurement_rows=rows,
                        out=candidate_residual,
                    )
                    candidate_objective = self._weighted_objective(weight, candidate_residual)
                    # 多能流流体子块黎曼流形精确回拉择优：消除可压缩气/氢/水管道 10^8 罚函数四次壁垒
                    if has_mixed_fluid_retract and (
                        (not np.isfinite(candidate_objective))
                        or candidate_objective > objective + obj_tol
                        or (step_scale >= 0.5 and candidate_objective > 0.5 * objective and objective > 1.0e-6)
                    ):
                        cand_ret_me = candidate.copy()
                        retracted_any = False
                        for fname_r, fest_r in self.fluid_estimators.items():
                            sl_r = self.fluid_state_slices.get(fname_r)
                            rfn = getattr(fest_r, "_retract_all_pipe_flows_exact", None)
                            if sl_r is not None and callable(rfn) and getattr(fest_r, "_mixed_active", lambda: False)():
                                bfn_r = getattr(fest_r, "state_bounds", None)
                                lo_r, hi_r = bfn_r() if callable(bfn_r) else (None, None)
                                cand_ret_me[sl_r] = rfn(cand_ret_me[sl_r], state_lo=lo_r, state_hi=hi_r)
                                retracted_any = True
                        if retracted_any:
                            ret_z_me = self._evaluate_multi_energy(cand_ret_me)[rows]
                            ret_res_me = np.empty_like(candidate_residual)
                            self._multi_energy_measurement_residual(ret_z_me, measurement_rows=rows, out=ret_res_me)
                            ret_obj_me = self._weighted_objective(weight, ret_res_me)
                            if np.isfinite(ret_obj_me) and (
                                (not np.isfinite(candidate_objective)) or ret_obj_me < candidate_objective
                            ):
                                candidate = cand_ret_me
                                candidate_z_est[:] = ret_z_me
                                candidate_residual[:] = ret_res_me
                                candidate_objective = ret_obj_me
                    # 电侧线性子块 SO(2) 旋转 + 新点精确 Golub-Pereyra 变分投影择优（仅在受阻前 2 次试探时触发）
                    if (
                        me_el_pq_cols.size > 0
                        and _attempt <= 1
                        and (
                            (not np.isfinite(candidate_objective))
                            or candidate_objective > objective + obj_tol
                        )
                    ):
                        gp_me_res = _try_me_el_so2_gp(
                            x,
                            candidate,
                            min(objective + obj_tol, candidate_objective) if np.isfinite(candidate_objective) else (objective + obj_tol),
                        )
                        if gp_me_res is not None and gp_me_res[3] < (candidate_objective if np.isfinite(candidate_objective) else np.inf):
                            candidate, z_gpm, r_gpm, candidate_objective = gp_me_res
                            candidate_z_est[:] = z_gpm
                            candidate_residual[:] = r_gpm
                    if (
                        bool(np.any(me_th_col_mask))
                        and (not me_zi_softened)
                        and (not _allow_bdr_inexact_stop)
                        and len(me_gp_probe_cands) < 2
                        and 0.005 <= step_scale <= 0.30
                        and np.isfinite(candidate_objective)
                        and candidate_objective > objective + obj_tol
                    ):
                        me_gp_probe_cands.append((float(step_scale), candidate.copy()))
                    if has_tbal_causal and np.isfinite(candidate_objective):
                        cand_core_obj = float(
                            np.dot(weight[~me_tbal_row_mask], candidate_residual[~me_tbal_row_mask] ** 2)
                        )
                        if np.isfinite(cand_core_obj) and cand_core_obj < core_obj_base - max(1e-12, 1e-8 * (abs(core_obj_base) + 1.0)):
                            if cand_core_obj < best_core_obj:
                                best_core_obj = cand_core_obj
                                best_core_cand = (candidate.copy(), float(step_scale), candidate_residual.copy())
                    if np.isfinite(candidate_objective) and candidate_objective <= objective + obj_tol:
                        x_iter_start = x
                        relative_objective_change = abs(objective - candidate_objective) / max(1.0, abs(objective))
                        actual_abs_dx = float(np.max(np.abs(candidate - x))) if x.size else 0.0
                        actual_scaled_dx = (
                            float(np.max(np.abs(candidate - x) / np.maximum(np.abs(x), 1.0)))
                            if x.size
                            else 0.0
                        )
                        last_accepted_max_correction = actual_abs_dx
                        prev_accepted_step_pu = (candidate - x) / me_fixed_scale if x.size else None
                        x = candidate
                        z_est, candidate_z_est = candidate_z_est, z_est
                        residual, candidate_residual = candidate_residual, residual
                        objective = candidate_objective
                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                        accepted = True
                        ls_backtracked = bool(_attempt > 0)
                        # 仅当有效步长未坍塌 (step_scale >= 0.1) 且接近驻点邻域或梯度已消散时才认证 stationary，
                        # 严防 20 次回溯缩至 2^-20 的高梯度线搜索受阻点被误报为 converged=True
                        stationary = bool(
                            step_damping == 0.0
                            and step_scale >= 0.1
                            and relative_objective_change < tol_guard
                            and scaled_correction < np.sqrt(tol_guard)
                            and (
                                scaled_correction < max(self.tol, 10.0 * tol_guard)
                                or kkt_inf <= max(1.0e-4, 100.0 * tol_guard)
                            )
                        )
                        break
                    if ls_slope < 0.0 and np.isfinite(candidate_objective):
                        denom = 2.0 * (candidate_objective - objective - ls_slope * step_scale)
                        if np.isfinite(denom) and denom > 1e-30:
                            s_quad = (-ls_slope * step_scale * step_scale) / denom
                            step_scale = float(np.clip(s_quad, 0.1 * step_scale, 0.5 * step_scale))
                        else:
                            step_scale *= 0.5
                    else:
                        step_scale *= 0.5

                # 块下三角因果前向热力同步（Exact Block Lower-Triangular Forward-Substitution）：
                # 当单向因果解耦令水力/电侧核心目标严格下降、但热平衡交叉敏感度 J_th·Δx_h 暂时抬高标量总目标致线搜索受阻时，
                # 固定新水力状态 x_h + αΔx_h 对热力温度子块做 1 步精确线性前代重解以吸收到达温度变化，恢复严格全局下降性。
                if (
                    has_tbal_causal
                    and best_core_cand is not None
                    and ((not accepted) or step_scale < 0.05)
                    and not causal_sync_tried
                ):
                    causal_sync_tried = True
                    try:
                        cand_h_sync, step_h_sync, res_h_sync = best_core_cand
                        th_cols_sync = np.flatnonzero(me_th_col_mask)
                        if th_cols_sync.size > 0:
                            H_sync_full = _jac_rows_fast(cand_h_sync)
                            d_th = _solve_me_thermal_subspace(H_sync_full, res_h_sync, th_cols_sync)
                            if d_th is not None and np.all(np.isfinite(d_th)):
                                # 严格限幅防近零流盲节点温度飞升
                                d_th_cap = np.minimum(25.0, 0.25 * me_fixed_scale[th_cols_sync])
                                d_th = np.clip(d_th, -d_th_cap, d_th_cap)
                                for a_th in (1.0, 0.5):
                                    cand_sync = cand_h_sync.copy()
                                    cand_sync[th_cols_sync] = cand_h_sync[th_cols_sync] + a_th * d_th
                                    cand_sync = self._apply_multi_energy_state_bounds(cand_sync, ref_x=cand_h_sync)
                                    if _me_state_out_of_bounds(cand_sync):
                                        continue
                                    candidate_z_est[:] = self._evaluate_multi_energy(cand_sync)[rows]
                                    self._multi_energy_measurement_residual(
                                        candidate_z_est,
                                        measurement_rows=rows,
                                        out=candidate_residual,
                                    )
                                    sync_obj = self._weighted_objective(weight, candidate_residual)
                                    ref_cmp_obj = objective if accepted else previous_objective
                                    if np.isfinite(sync_obj) and sync_obj < ref_cmp_obj * (0.995 if accepted else 1.0) - max(1e-12, 1e-10 * (abs(ref_cmp_obj) + 1.0)):
                                        _x_base_sync_me = x_iter_start if accepted else x
                                        actual_abs_dx = float(np.max(np.abs(cand_sync - _x_base_sync_me))) if x.size else 0.0
                                        actual_scaled_dx = (
                                            float(np.max(np.abs(cand_sync - _x_base_sync_me) / np.maximum(np.abs(_x_base_sync_me), 1.0)))
                                            if x.size
                                            else 0.0
                                        )
                                        last_accepted_max_correction = actual_abs_dx
                                        prev_accepted_step_pu = (cand_sync - _x_base_sync_me) / me_fixed_scale if x.size else None
                                        x = cand_sync
                                        z_est, candidate_z_est = candidate_z_est, z_est
                                        residual, candidate_residual = candidate_residual, residual
                                        objective = sync_obj
                                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                        step_scale = max(step_scale, step_h_sync)
                                        accepted = True
                                        stationary = False
                                        me_prev_factor_clean_unscaled = False
                                        me_last_H_frozen = None
                                        me_last_H_eff_frozen = None
                                        _me_solve_state["clean_unscaled"] = False
                                        _me_solve_state["H_eff"] = None
                                        break
                    except Exception as _sup_exc:
                        warn_suppressed_exception("多能热力因果同步试探", _sup_exc)

                # 通用线搜索受阻/微步坍塌时的精确 Golub-Pereyra 热力/比焓变量投影排雷（不依赖单向因果开启）：
                # 消除跨零微流管道瞬间激活死节点迎风门控 (q_in: 0- -> 0+) 造成的垂直温差悬崖。
                _me_acc_drop = (float(previous_objective) - float(objective)) if accepted else 0.0
                if (
                    bool(np.any(me_th_col_mask))
                    and (not me_zi_softened)
                    and (not _allow_bdr_inexact_stop)
                    and ((not accepted) or (step_scale < 0.02 and _me_acc_drop < 1.0e-3 * (abs(previous_objective) + 1.0)))
                    and me_gp_probe_cands
                    and (_huber_irls_k is None or me_irls_frozen)
                ):
                    _th_gp_cols_me = np.flatnonzero(me_th_col_mask)
                    _ref_gp_obj_me = float(objective) if accepted else float(previous_objective)
                    _x_base_gp_me = x_iter_start if accepted else x
                    for _st_gp_me, _cand_gp_me0 in reversed(me_gp_probe_cands):
                        try:
                            _z_gp0 = self._evaluate_multi_energy(_cand_gp_me0)[rows]
                            _r_gp0 = np.empty_like(candidate_residual)
                            self._multi_energy_measurement_residual(_z_gp0, measurement_rows=rows, out=_r_gp0)
                            _H_gp_me = _jac_rows_fast(_cand_gp_me0)
                            _d_th_gp = _solve_me_thermal_subspace(_H_gp_me, _r_gp0, _th_gp_cols_me)
                            if _d_th_gp is None or _d_th_gp.size != _th_gp_cols_me.size or not np.all(np.isfinite(_d_th_gp)):
                                continue
                            _cand_gp_me = _cand_gp_me0.copy()
                            _cand_gp_me[_th_gp_cols_me] = _cand_gp_me0[_th_gp_cols_me] + _d_th_gp
                            _cand_gp_me = self._apply_multi_energy_state_bounds(_cand_gp_me, ref_x=_cand_gp_me0)
                            if _me_state_out_of_bounds(_cand_gp_me):
                                continue
                            candidate_z_est[:] = self._evaluate_multi_energy(_cand_gp_me)[rows]
                            self._multi_energy_measurement_residual(candidate_z_est, measurement_rows=rows, out=candidate_residual)
                            _gp_obj_me = self._weighted_objective(weight, candidate_residual)
                            _gp_need_drop_me = (
                                max(1.0e-12, 1.0e-3 * (abs(_ref_gp_obj_me) + 1.0))
                                if accepted
                                else max(1.0e-12, 1.0e-6 * (abs(_ref_gp_obj_me) + 1.0))
                            )
                            if np.isfinite(_gp_obj_me) and _gp_obj_me < _ref_gp_obj_me - _gp_need_drop_me:
                                x_iter_start = _x_base_gp_me
                                actual_abs_dx = float(np.max(np.abs(_cand_gp_me - _x_base_gp_me))) if x.size else 0.0
                                actual_scaled_dx = (
                                    float(np.max(np.abs(_cand_gp_me - _x_base_gp_me) / np.maximum(np.abs(_x_base_gp_me), 1.0)))
                                    if x.size
                                    else 0.0
                                )
                                last_accepted_max_correction = actual_abs_dx
                                prev_accepted_step_pu = (_cand_gp_me - _x_base_gp_me) / me_fixed_scale if x.size else None
                                x = _cand_gp_me
                                z_est, candidate_z_est = candidate_z_est, z_est
                                residual, candidate_residual = candidate_residual, residual
                                objective = _gp_obj_me
                                residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                step_scale = max(step_scale, float(_st_gp_me))
                                accepted = True
                                stationary = False
                                me_prev_factor_clean_unscaled = False
                                me_last_H_frozen = None
                                me_last_H_eff_frozen = None
                                _me_solve_state["clean_unscaled"] = False
                                _me_solve_state["H_eff"] = None
                                break
                        except Exception as _gp_me_exc:
                            warn_suppressed_exception("多能线搜索受阻GP热力投影", _gp_me_exc)
                            continue

                # 多能联合混合列式二次本构奇点 Predictor-Corrector 精确割线重解：
                # 纯估计轮次允许双向割线跨越微步反转悬崖；BDR 全程仅线搜索受阻时启用单向近零起跳割线，杜绝跨零反转将含粗差支路零流隔离。
                _in_bdr_me = bool(
                    _allow_bdr_inexact_stop
                    or (self._bdr_iter_accum is not None)
                    or (self._bdr_shared_aat_holder is not None)
                )
                _sec_trigger_me = (not accepted) if _in_bdr_me else ((not accepted) or step_scale < 1e-2)
                if (
                    (not _allow_bdr_inexact_stop)
                    and has_mixed_fluid_retract
                    and has_me_pipe_law
                    and _sec_trigger_me
                    and dx is not None
                    and dx.size == n_me_state
                    and np.all(np.isfinite(dx))
                ):
                    _x_pc_base = x_iter_start if accepted else x
                    _sec_me_set: List = []
                    for _fk_pc, _fest_pc in self.fluid_estimators.items():
                        _sl_pc = self.fluid_state_slices.get(_fk_pc)
                        if _sl_pc is None or (not _fest_pc._mixed_active()) or int(getattr(_fest_pc, "n_passive_flow", 0)) <= 0:
                            continue
                        _g0_pc = int(_sl_pc.start) + int(_fest_pc.base_passive_flow)
                        _g1_pc = _g0_pc + int(_fest_pc.n_passive_flow)
                        _sec_ov_pc = _fest_pc._compute_pipe_law_secant_override(
                            _x_pc_base[_sl_pc],
                            dx[_sl_pc],
                            me_fixed_scale[_g0_pc:_g1_pc],
                            slave_mask=me_slave_pf_map.get(_fk_pc),
                            ratio_threshold=4.0,
                            allow_reversal=(not _in_bdr_me),
                        )
                        if _sec_ov_pc is not None:
                            _fest_pc._pipe_law_secant_q = _sec_ov_pc
                            _sec_me_set.append(_fest_pc)
                    if _sec_me_set:
                        try:
                            _H_sec_me = _jac_rows_fast(_x_pc_base)
                            _r_pc_base = residual if (not accepted) else (
                                self._multi_energy_measurement_residual(
                                    self._evaluate_multi_energy(_x_pc_base)[rows], measurement_rows=rows
                                )
                            )
                            _dx_sec_me = None
                            _rhs_sec_me = None
                            _diag_sec_me = None
                            _damp_sec_me = float(step_damping)
                            _pc_damps_m = []
                            for _bd_m in (float(step_damping), max(float(step_damping), 1e-4), max(float(step_damping), 1e-2)):
                                if _bd_m not in _pc_damps_m:
                                    _pc_damps_m.append(_bd_m)
                            for _b_pc_me in _pc_damps_m:
                                try:
                                    me_prev_factor_clean_unscaled = False
                                    me_last_H_frozen = None
                                    me_last_H_eff_frozen = None
                                    _dxt_m, _rhst_m, _diagt_m = _solve_me_step(
                                        _H_sec_me,
                                        _r_pc_base,
                                        _b_pc_me,
                                        pinned_mask=(active_box_pin if bool(np.any(active_box_pin)) else None),
                                    )
                                    if _dxt_m.size == n_me_state and np.all(np.isfinite(_dxt_m)):
                                        _dx_sec_me, _rhs_sec_me, _diag_sec_me, _damp_sec_me = _dxt_m, _rhst_m, _diagt_m, _b_pc_me
                                        break
                                except Exception:
                                    continue
                            if _dx_sec_me is not None:
                                _ref_pc_me = float(objective) if accepted else float(previous_objective)
                                _pc_st_me = 1.0
                                for _ in range(10):
                                    _cand_pc_me = self._apply_multi_energy_state_bounds(_x_pc_base + _pc_st_me * _dx_sec_me, ref_x=_x_pc_base)
                                    if me_slave_pf_map:
                                        _cand_pc_me = _retract_me_slave_pf(_cand_pc_me)
                                    if _me_state_out_of_bounds(_cand_pc_me):
                                        _pc_st_me *= 0.5
                                        continue
                                    candidate_z_est[:] = self._evaluate_multi_energy(_cand_pc_me)[rows]
                                    self._multi_energy_measurement_residual(candidate_z_est, measurement_rows=rows, out=candidate_residual)
                                    _o_pc_me = self._weighted_objective(weight, candidate_residual)
                                    _need_pc_margin_me = max(
                                        obj_tol,
                                        float(previous_objective - _ref_pc_me),
                                        1.0e-3 * (abs(previous_objective) + 1.0),
                                    ) if accepted else obj_tol
                                    _ok_pc_me = np.isfinite(_o_pc_me) and (_o_pc_me < _ref_pc_me - _need_pc_margin_me)
                                    if _ok_pc_me:
                                        x_iter_start = _x_pc_base
                                        actual_abs_dx = float(np.max(np.abs(_cand_pc_me - _x_pc_base))) if x.size else 0.0
                                        actual_scaled_dx = (
                                            float(np.max(np.abs(_cand_pc_me - _x_pc_base) / np.maximum(np.abs(_x_pc_base), 1.0)))
                                            if x.size
                                            else 0.0
                                        )
                                        last_accepted_max_correction = actual_abs_dx
                                        prev_accepted_step_pu = (_cand_pc_me - _x_pc_base) / me_fixed_scale if x.size else None
                                        x = _cand_pc_me
                                        z_est, candidate_z_est = candidate_z_est, z_est
                                        residual, candidate_residual = candidate_residual, residual
                                        objective = _o_pc_me
                                        residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                        dx = _dx_sec_me
                                        rhs = _rhs_sec_me
                                        diag_g = _diag_sec_me
                                        step_damping = _damp_sec_me
                                        last_used_damping = step_damping
                                        step_scale = float(_pc_st_me)
                                        eff_dx = dx.copy() if bool(np.any(active_box_pin)) else dx
                                        if bool(np.any(active_box_pin)):
                                            eff_dx[active_box_pin] = 0.0
                                        eff_rhs = rhs
                                        max_correction = float(np.max(np.abs(eff_dx))) if eff_dx.size else 0.0
                                        scaled_correction = (
                                            float(np.max(np.abs(eff_dx) / me_fixed_scale))
                                            if eff_dx.size
                                            else 0.0
                                        )
                                        accepted = True
                                        stationary = False
                                        break
                                    _pc_st_me *= 0.5
                        except Exception as _sup_exc:
                            warn_suppressed_exception("多能管段割线预校正试探", _sup_exc)
                        finally:
                            for _fest_cl in _sec_me_set:
                                _fest_cl._pipe_law_secant_q = None
                            me_prev_factor_clean_unscaled = False
                            me_last_H_frozen = None
                            me_last_H_eff_frozen = None
                            _me_solve_state["clean_unscaled"] = False
                            _me_solve_state["H_eff"] = None

                if not accepted:
                    prev_accepted_step_pu = None
                    healthy_fullstep_streak = 0
                    me_clamp_mono_streak = 0
                    me_aa.reset()
                    if prev_step_damping > 0.0 and step_damping < prev_step_damping:
                        damp_cycle_count += 1
                    if (
                        iteration >= 30
                        and damp_cycle_count >= 2
                        and step_damping == 0.0
                        and scaled_correction > 200.0
                    ):
                        # 仅在经历多轮周期阻尼放松后仍反复在无阻尼步撞上近似奇异墙（线搜索全败且方向爆冲 >200）时，
                        # 锁定温和安全阻尼底线 2e-4（不干扰平启动，也不以大阻尼压偏低阻支路）
                        singular_wall_hits += 1
                        if singular_wall_hits >= 2:
                            singular_wall_floor = max(singular_wall_floor, 2.0e-4)
                            min_cycle_damping = max(min_cycle_damping, singular_wall_floor)
                    if tried_undamped_escape:
                        if me_zi_softened and iteration < eff_hyb_max_iter:
                            _activate_me_tight_zi()
                            continue
                        # 投影可行步与 Clarke 次微分驻点准则：
                        # 1) BDR 中间限步轮次 (_skip_terminal_alm 且 _max_iter_cap 非空) 若未达紧邻域，标为非精确截断移交外层清扫，杜绝未收敛态误开分位数批删；
                        # 2) 终轮完整精算 (_max_iter_cap 为空) 在经历高阻尼负梯度驻点后，若无阻尼二阶脱困连 2^-20 微步均无法下降，
                        #    证明已抵达平方根流量/迎风开关的分段光滑 Clarke 次微分局部极小驻点 (0 in partial_C f)，予以认证并交终末投影闭合守恒
                        is_mid_bdr_capped = bool(_allow_bdr_inexact_stop and _max_iter_cap is not None)
                        proj_probe_me = (
                            self._apply_multi_energy_state_bounds(x + dx, ref_x=x)
                            if (dx is not None and dx.size == x.size and np.all(np.isfinite(dx)))
                            else None
                        )
                        proj_scaled_corr = (
                            float(np.max(np.abs(proj_probe_me - x) / me_fixed_scale))
                            if (proj_probe_me is not None and x.size > 0)
                            else scaled_correction
                        )
                        if (
                            proj_scaled_corr <= max(5e-3, 500.0 * tol_guard)
                            or (
                                kkt_inf <= max(2e-3, 2000.0 * tol_guard)
                                and proj_scaled_corr <= 5.0
                            )
                        ):
                            conv_tag_me[0] = True
                            converged = True
                            last_acc_dx = last_accepted_max_correction
                            if last_acc_dx is not None and np.isfinite(last_acc_dx):
                                max_correction = float(last_acc_dx)
                            elif proj_probe_me is not None and x.size > 0:
                                max_correction = float(np.max(np.abs(proj_probe_me - x)))
                            evaluated_at_final_x = True
                            break
                        if (
                            _allow_bdr_inexact_stop
                            and is_mid_bdr_capped
                            and iteration >= 8
                            and scaled_correction <= 0.5
                            and max_correction <= 10.0
                        ):
                            me_bdr_inexact_stopped = True
                            evaluated_at_final_x = True
                            break
                        if (
                            has_tbal_causal
                            and tbal_causal_active
                            and step_damping == 0.0
                            and kkt_inf > max(1.0e-2, 1000.0 * tol_guard)
                        ):
                            # 单向因果截断雅可比在微流热-水耦合邻域失去下降性：切回完整解析雅可比恢复严格一阶下降，同时清空旧因果冻结因子
                            tbal_causal_active = False
                            force_lm_damping = 0.0
                            min_cycle_damping = 0.0
                            curvature_damping_active = False
                            tried_undamped_escape = False
                            backtrack_streak = 0
                            me_prev_factor_clean_unscaled = False
                            me_last_H_frozen = None
                            me_last_H_eff_frozen = None
                            me_prev_step_clean_undamped = False
                            me_aa.reset()
                            continue
                        # 无阻尼逃逸未达一阶驻点（如流体微流支路跨零），恢复自适应阻尼继续推进，严禁在一阶梯度未消散时虚假报收敛
                        tried_undamped_escape = False
                    if force_lm_damping < 1.0e4:
                        force_lm_damping = min(1.0e4, max(force_lm_damping * 10.0, 1e-2))
                        curvature_damping_active = True
                        backtrack_streak = 0
                        continue
                    if me_zi_softened and iteration < eff_hyb_max_iter:
                        _activate_me_tight_zi()
                        continue
                    if scaled_correction <= max(5e-3, 500.0 * tol_guard) or (
                        kkt_inf <= max(2e-3, 2000.0 * tol_guard) and scaled_correction <= 5.0
                    ):
                        conv_tag_me[0] = True
                        converged = True
                    evaluated_at_final_x = True
                    break

                obj_change = abs(previous_objective - objective)
                pure_me_gn_drop = float(previous_objective - objective)
                dyn_aa_scale_me = np.maximum(me_fixed_scale, np.abs(x))
                dyn_aa_rel_me = float(np.max(np.abs(eff_dx) / dyn_aa_scale_me)) if eff_dx.size else 0.0
                # 满步 Anderson 二阶外推：打破紧零注入零空间与非零残差 [tol, 10*tol] 尾部线性慢爬
                if (
                    step_scale >= 0.95
                    and not used_cross_zero_halving
                    and scaled_correction > self.tol
                    and dyn_aa_rel_me < 0.5
                ):
                    aa_ratio_me = (
                        (scaled_correction / prev_scaled_correction)
                        if (np.isfinite(prev_scaled_correction) and prev_scaled_correction > 0.0)
                        else 0.0
                    )
                    # 直接使用本轮起点：上方已将 x 更新为新状态，故用 prev_accepted_step_pu 还原步前状态
                    if prev_accepted_step_pu is not None and prev_accepted_step_pu.size == x.size:
                        x_prev_me = x - prev_accepted_step_pu * me_fixed_scale

                        def _eval_aa_me(x_try: np.ndarray) -> float:
                            candidate_z_est[:] = self._evaluate_multi_energy(x_try)[rows]
                            self._multi_energy_measurement_residual(
                                candidate_z_est,
                                measurement_rows=rows,
                                out=candidate_residual,
                            )
                            return float(self._weighted_objective(weight, candidate_residual))

                        def _project_aa_me(x_prop: np.ndarray) -> np.ndarray:
                            xp = self._apply_multi_energy_state_bounds(x_prop, ref_x=x)
                            if has_mixed_fluid_retract:
                                xp = xp.copy()
                                for _fk_aa, _fest_aa in self.fluid_estimators.items():
                                    _sl_aa = self.fluid_state_slices.get(_fk_aa)
                                    _rfn_aa = getattr(_fest_aa, "_retract_all_pipe_flows_exact", None)
                                    if _sl_aa is not None and _rfn_aa is not None and _fest_aa._mixed_active():
                                        _bfn_aa = getattr(_fest_aa, "state_bounds", None)
                                        _lo_aa, _hi_aa = _bfn_aa() if callable(_bfn_aa) else (None, None)
                                        xp[_sl_aa] = _rfn_aa(xp[_sl_aa].copy(), state_lo=_lo_aa, state_hi=_hi_aa)
                                xp = self._apply_multi_energy_state_bounds(xp, ref_x=x)
                            return xp

                        aa_me_res = try_anderson_extrapolation_step(
                            me_aa,
                            x_prev_me,
                            x,
                            cur_objective=objective,
                            step_ratio=aa_ratio_me,
                            damping=step_damping,
                            eval_obj_fn=_eval_aa_me,
                            allow_propose=True,
                            dyn_scale=dyn_aa_scale_me,
                            project_fn=_project_aa_me,
                            out_of_bounds_fn=_me_state_out_of_bounds,
                        )
                        if aa_me_res is not None:
                            x, objective = aa_me_res
                            z_est, candidate_z_est = candidate_z_est, z_est
                            residual, candidate_residual = candidate_residual, residual
                            residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                            obj_change = abs(previous_objective - objective)
                            _x_ref_post = x_iter_start
                            if x.size:
                                actual_abs_dx = float(np.max(np.abs(x - _x_ref_post)))
                                actual_scaled_dx = float(np.max(np.abs(x - _x_ref_post) / np.maximum(np.abs(_x_ref_post), 1.0)))
                                last_accepted_max_correction = actual_abs_dx
                                prev_accepted_step_pu = (x - _x_ref_post) / me_fixed_scale
                            stationary = False
                            me_prev_factor_clean_unscaled = False
                            me_prev_step_clean_undamped = False
                            me_last_H_frozen = None
                            _me_solve_state["clean_unscaled"] = False
                            _me_solve_state["H_eff"] = None
                            me_extrapolated_this_iter = True
                else:
                    me_aa.reset()

                # 全流体子网（不可压缩 π=P 与可压缩 π=P²）势能差零空间共模精确对齐步：
                # 消除跨能域联合阻尼下高管导差分项对全子网基准压力共模模态的压制效应
                if (step_damping > 0.0 or step_scale < 0.9) and H is not None and z_est_valid:
                    for _fk_cm, _fest_cm in self.fluid_estimators.items():
                        _sl_cm = self.fluid_state_slices.get(_fk_cm)
                        if _sl_cm is None or _fest_cm.n_potential < 2:
                            continue
                        _c0_cm = int(_sl_cm.start)
                        _c1_cm = _c0_cm + int(_fest_cm.n_potential)
                        _px_cm = x[_c0_cm:_c1_cm]
                        _lo_cm = np.maximum(me_box_lo[_c0_cm:_c1_cm], 1.0e-12) + 1.0e-5 * me_fixed_scale[_c0_cm:_c1_cm]
                        _hi_cm = me_box_hi[_c0_cm:_c1_cm] - 1.0e-5 * me_fixed_scale[_c0_cm:_c1_cm]
                        if int(np.count_nonzero((_px_cm > _lo_cm) & (_px_cm < _hi_cm))) < 2:
                            continue
                        _v_cm = np.zeros(n_me_state, dtype=np.float64)
                        _v_cm[_c0_cm:_c1_cm] = 1.0
                        _hv_cm = np.asarray(H @ _v_cm, dtype=np.float64).ravel()
                        _c_cm = float(np.dot(weight, _hv_cm * _hv_cm))
                        _g_cm = float(np.dot(weight * residual, _hv_cm))
                        _sc_cm = max(float(np.median(me_fixed_scale[_c0_cm:_c1_cm])), 1.0)
                        if _c_cm > 1.0e-12 and abs(_g_cm / _c_cm) / _sc_cm > max(1.0e-5, 10.0 * self.tol):
                            _min_px_cm = float(np.min(_px_cm))
                            _neg_cap_cm = -max(0.4 * _min_px_cm, 1.0e-6) if _min_px_cm > 0.0 else -0.5 * _sc_cm
                            _d_cm = float(np.clip(_g_cm / _c_cm, max(-0.5 * _sc_cm, _neg_cap_cm), 0.5 * _sc_cm))
                            for _a_cm in (1.0, 0.5, 0.25):
                                _cand_cm = self._apply_multi_energy_state_bounds(x + (_a_cm * _d_cm) * _v_cm, ref_x=x)
                                if _me_state_out_of_bounds(_cand_cm):
                                    continue
                                candidate_z_est[:] = self._evaluate_multi_energy(_cand_cm)[rows]
                                self._multi_energy_measurement_residual(candidate_z_est, measurement_rows=rows, out=candidate_residual)
                                _cm_obj = self._weighted_objective(weight, candidate_residual)
                                if np.isfinite(_cm_obj) and _cm_obj < objective - max(1.0e-12, 1.0e-10 * (abs(objective) + 1.0)):
                                    x = _cand_cm
                                    z_est, candidate_z_est = candidate_z_est, z_est
                                    residual, candidate_residual = candidate_residual, residual
                                    objective = _cm_obj
                                    residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                    obj_change = abs(previous_objective - objective)
                                    _x_ref_cm = x_iter_start
                                    if x.size:
                                        actual_abs_dx = float(np.max(np.abs(x - _x_ref_cm)))
                                        actual_scaled_dx = float(np.max(np.abs(x - _x_ref_cm) / np.maximum(np.abs(_x_ref_cm), 1.0)))
                                        last_accepted_max_correction = actual_abs_dx
                                        prev_accepted_step_pu = (x - _x_ref_cm) / me_fixed_scale
                                    stationary = False
                                    me_aa.reset()
                                    me_prev_factor_clean_unscaled = False
                                    me_prev_step_clean_undamped = False
                                    me_last_H_frozen = None
                                    _me_solve_state["clean_unscaled"] = False
                                    _me_solve_state["H_eff"] = None
                                    me_extrapolated_this_iter = True
                                    break

                # Golub-Pereyra 精确热力/比焓变量投影步（Variable Projection for Separable NLLS）：
                # 在热/蒸汽网中，给定水力状态 (π, q) 时，节点温度/比焓平衡方程关于热力状态完全仿射线性；
                # 当水力 PIPE_LAW 非线性迫使全局标量阻尼升至 step_damping >= 1.0 时，热力/比焓子块会被同一大阻尼连带冻死百倍，
                # 固定当前水力状态对热力/比焓子块执行 1 步无阻尼稀疏 SPD 最小二乘变量投影，严格受盒约束与目标单调下降检验保护。
                if (
                    step_damping >= 1.0
                    and (not me_zi_softened)
                    and bool(np.any(me_th_col_mask))
                    and (_huber_irls_k is None or me_irls_frozen)
                ):
                    _th_vp_cols = np.flatnonzero(me_th_col_mask)
                    if _th_vp_cols.size > 0:
                        try:
                            _H_vp_all = _jac_rows_fast(x)
                            _vp_accepted = False
                            _d_vp = _solve_me_thermal_subspace(_H_vp_all, residual, _th_vp_cols)
                            if _d_vp is not None and _d_vp.size == _th_vp_cols.size and np.all(np.isfinite(_d_vp)):
                                    _vp_rel = float(np.max(np.abs(_d_vp) / me_fixed_scale[_th_vp_cols]))
                                    if _vp_rel > max(1.0e-5, 10.0 * self.tol):
                                        for _a_vp in (1.0, 0.5):
                                            _cand_vp = x.copy()
                                            _cand_vp[_th_vp_cols] = x[_th_vp_cols] + _a_vp * _d_vp
                                            _cand_vp = self._apply_multi_energy_state_bounds(_cand_vp, ref_x=x)
                                            if _me_state_out_of_bounds(_cand_vp):
                                                continue
                                            candidate_z_est[:] = self._evaluate_multi_energy(_cand_vp)[rows]
                                            self._multi_energy_measurement_residual(
                                                candidate_z_est, measurement_rows=rows, out=candidate_residual
                                            )
                                            _vp_obj = self._weighted_objective(weight, candidate_residual)
                                            if np.isfinite(_vp_obj) and _vp_obj < objective - max(1.0e-12, 1.0e-9 * (abs(objective) + 1.0)):
                                                x = _cand_vp
                                                z_est, candidate_z_est = candidate_z_est, z_est
                                                residual, candidate_residual = candidate_residual, residual
                                                objective = _vp_obj
                                                residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                                                obj_change = abs(previous_objective - objective)
                                                _x_ref_vp = x_iter_start
                                                if x.size:
                                                    actual_abs_dx = float(np.max(np.abs(x - _x_ref_vp)))
                                                    actual_scaled_dx = float(np.max(np.abs(x - _x_ref_vp) / np.maximum(np.abs(_x_ref_vp), 1.0)))
                                                    last_accepted_max_correction = actual_abs_dx
                                                    prev_accepted_step_pu = (x - _x_ref_vp) / me_fixed_scale
                                                stationary = False
                                                me_aa.reset()
                                                me_prev_factor_clean_unscaled = False
                                                me_prev_step_clean_undamped = False
                                                me_last_H_frozen = None
                                                _me_solve_state["clean_unscaled"] = False
                                                _me_solve_state["H_eff"] = None
                                                me_extrapolated_this_iter = True
                                                _vp_accepted = True
                                                break
                            if (
                                not _vp_accepted
                                and iteration >= 12
                                and (me_huber_base_w is None or me_irls_frozen)
                            ):
                                me_vp_cached_H = _H_vp_all
                                me_vp_cached_x = x.copy()
                        except Exception:
                            pass

                # actual_scaled_dx 已在投影后按 ||candidate - x|| 精确计算，准确识别贴墙零位移驻点
                # 自适应阻尼调节：识别香蕉谷交替回溯与满步慢发散，并按阻尼放松倍率归一化 LM 负曲率极点共振守卫
                # （未陷入阻尼周期震荡且减半阻尼后目标实质下降时，||dx|| 合理翻倍属正常正则释放，绝不误触发共振自锁；
                #   一旦出现阻尼放松-回溯周期震荡 damp_cycle_count >= 2，则立即恢复严格共振守卫以根除负曲率极限环）
                damp_relax_factor_me = (
                    min(2.5, max(1.0, float(prev_step_damping) / max(float(step_damping), 1.0e-12)))
                    if (
                        damp_cycle_count < 2
                        and prev_step_damping > 0.0
                        and step_damping < prev_step_damping
                        and step_scale >= 0.9
                        and (not ls_backtracked)
                        and objective < previous_objective
                        and obj_change > 1e-4 * (abs(previous_objective) + 1.0)
                    )
                    else 1.0
                )
                dx_is_growing_me = bool(
                    np.isfinite(prev_scaled_correction)
                    and prev_scaled_correction > max(self.tol, 1.0e-5)
                    and scaled_correction > (1.15 * damp_relax_factor_me) * prev_scaled_correction
                )
                if step_damping > 0.0:
                    # 多能联合目标继承 0.5 * sum(w * r^2) 口径，信赖域预测降幅必须传 half_obj=True 对齐
                    me_lm_drop = clamp_favorable_lm_drop(
                        pure_me_gn_drop,
                        eff_rhs,
                        eff_dx,
                        diag_g,
                        step_scale=step_scale,
                        step_damping=step_damping,
                        half_obj=True,
                    )
                    # 高权本构流形 (PIPE_LAW) Marquardt 过阻尼死锁优先切空间脱困
                    if (
                        step_damping >= 100.0
                        and step_scale < 1e-2
                        and bool(np.any(me_pipe_law_mask))
                        and obj_change <= max(1e-10, 5e-3 * (abs(previous_objective) + 1.0))
                        and (not tried_undamped_escape)
                        and undamped_escape_cycles < 3
                    ):
                        force_lm_damping = 0.0
                        min_cycle_damping = 0.0
                        me_tr_ctrl.reset()
                        curvature_damping_active = False
                        tried_undamped_escape = True
                        backtrack_streak = 0
                    else:
                        eff_damp_floor = max(min_cycle_damping, singular_wall_floor)
                        force_lm_damping, _rho_me = me_tr_ctrl.update(
                            step_damping,
                            eff_rhs,
                            eff_dx,
                            me_lm_drop,
                            step_scale,
                            current_obj=objective,
                            half_obj=True,
                            diag_reg=diag_g,
                            min_damping=eff_damp_floor,
                            max_damping=1.0e4,
                            zero_cutoff=1e-4 if curvature_damping_active else 1e-6,
                            dx_growing=dx_is_growing_me,
                            cliff_step=1e-2,
                            cliff_bump=10.0,
                            rel_step_norm=scaled_correction,
                        )
                        if force_lm_damping <= 0.0:
                            curvature_damping_active = False
                            backtrack_streak = 0
                        elif step_scale >= 0.9 and not used_cross_zero_halving and objective < previous_objective and not dx_is_growing_me:
                            healthy_fullstep_streak += 1
                            if step_damping > 0.0:
                                last_fullstep_damp = (
                                    float(step_damping)
                                    if last_fullstep_damp <= 0.0
                                    else min(last_fullstep_damp, float(step_damping))
                                )
                            if (
                                min_cycle_damping > singular_wall_floor
                                and healthy_fullstep_streak >= 4
                                and (
                                    zero_damp_cliff_count < 2
                                    or scaled_correction <= 0.25 * cycle_lock_ref_dx
                                )
                            ):
                                min_cycle_damping = max(singular_wall_floor, min_cycle_damping * 0.1)
                                healthy_fullstep_streak = 0
                                if singular_wall_floor <= 0.0 and min_cycle_damping < 1e-7:
                                    min_cycle_damping = 0.0
                            elif (
                                min_cycle_damping >= 0.5
                                and min_cycle_damping > singular_wall_floor
                                and healthy_fullstep_streak >= 6
                            ):
                                # 过阻尼信任域平滑松弛：仅当锁死在真正高阻尼 (>=0.5) 且连续 6 步健康满步单调下降无回溯时，
                                # 以温和几何倍率 (0.5x) 逐步下探真实曲率安全边界 λ*，打破高阻尼上百步线性龟爬，
                                # 同时避免低阻尼 (<0.5) 精细谷底过早松弛引发重复触崖。
                                min_cycle_damping = max(singular_wall_floor, min_cycle_damping * 0.5)
                                force_lm_damping = min(force_lm_damping, max(min_cycle_damping * 1.5, singular_wall_floor))
                                healthy_fullstep_streak = 0
                                if singular_wall_floor <= 0.0 and min_cycle_damping < 1e-7:
                                    min_cycle_damping = 0.0
                        else:
                            healthy_fullstep_streak = 0
                        if step_scale >= 0.5 or used_cross_zero_halving or (not ls_backtracked and objective < previous_objective):
                            backtrack_streak = max(0, backtrack_streak - 1)
                            if (
                                scaled_correction > max(self.tol, 1e-5)
                                and scaled_correction >= 0.95 * prev_scaled_correction
                                and obj_change <= 1e-4 * (abs(previous_objective) + 1.0)
                            ):
                                fullstep_osc_streak += 1
                                if fullstep_osc_streak >= 4:
                                    force_lm_damping = min(100.0, max(force_lm_damping * 5.0, 0.1))
                                    curvature_damping_active = True
                                    fullstep_osc_streak = 0
                            else:
                                fullstep_osc_streak = 0
                        else:
                            backtrack_streak += 2
                            fullstep_osc_streak = 0
                            if prev_step_damping > 0.0 and step_damping < prev_step_damping:
                                damp_cycle_count += 1
                                if step_scale < 0.05 and last_fullstep_damp > 0.0:
                                    zero_damp_cliff_count += 1
                                    if zero_damp_cliff_count >= 2:
                                        # 锁定非零残差曲率阻尼下界至已验证安全的最小全步阻尼，杜绝反复撞墙
                                        min_cycle_damping = max(min_cycle_damping, last_fullstep_damp)
                                        cycle_lock_ref_dx = min(cycle_lock_ref_dx, min(max(scaled_correction, 1e-4), 1.0))
                                        force_lm_damping = min(
                                            100.0,
                                            max(min_cycle_damping, min(force_lm_damping, 3.0 * last_fullstep_damp)),
                                        )
                else:
                    if step_scale >= 0.5 or used_cross_zero_halving or (not ls_backtracked and objective < previous_objective):
                        backtrack_streak = max(0, backtrack_streak - 1)
                        if (
                            scaled_correction > max(self.tol, 1e-5)
                            and scaled_correction >= 0.95 * prev_scaled_correction
                            and obj_change <= 1e-4 * (abs(previous_objective) + 1.0)
                        ):
                            fullstep_osc_streak += 1
                            if fullstep_osc_streak >= 4:
                                force_lm_damping = 0.1
                                me_tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                                curvature_damping_active = True
                                fullstep_osc_streak = 0
                        else:
                            fullstep_osc_streak = 0
                    else:
                        fullstep_osc_streak = 0
                        healthy_fullstep_streak = 0
                        backtrack_streak += 2
                        if backtrack_streak >= 4 or step_scale < 1e-2:
                            if prev_step_damping > 0.0 and step_scale < 0.05:
                                zero_damp_cliff_count += 1
                                damp_cycle_count += 1
                            if zero_damp_cliff_count >= 2 and last_fullstep_damp > 0.0:
                                # 检测到无阻尼悬崖周期性极限环：直接锁定在安全全步阻尼邻域而非粗暴拍回 1e-2 窒息 30x 步长
                                min_cycle_damping = max(min_cycle_damping, last_fullstep_damp)
                                cycle_lock_ref_dx = min(cycle_lock_ref_dx, min(max(scaled_correction, 1e-4), 1.0))
                                force_lm_damping = min(100.0, max(2.0 * last_fullstep_damp, min_cycle_damping, singular_wall_floor))
                            else:
                                force_lm_damping = min(100.0, max(1e-2, min_cycle_damping, singular_wall_floor))
                            me_tr_ctrl.notify_damping_activated(force_lm_damping, objective)
                            curvature_damping_active = True
                            backtrack_streak = 0
                prev_scaled_correction = scaled_correction
                prev_step_damping = float(step_damping)
                if (
                    me_hit_dyn_clamp
                    and (not ls_backtracked)
                    and np.isfinite(objective)
                    and np.isfinite(previous_objective)
                    and objective < previous_objective
                ):
                    me_clamp_mono_streak += 1
                else:
                    me_clamp_mono_streak = 0
                for _fk_up, _fest_up in self.fluid_estimators.items():
                    if _fest_up._mixed_active():
                        _fsl_up = self.fluid_state_slices.get(_fk_up)
                        if _fsl_up is not None:
                            _fest_up._update_pipe_law_restore_mask(x[_fsl_up])
                if used_me_frozen_step:
                    me_frozen_steps += 1
                    me_last_factor_x_disp += actual_scaled_dx
                else:
                    me_frozen_steps = 0
                    me_last_factor_x_disp = 0.0
                    me_prev_factor_clean_unscaled = bool(_me_solve_state["clean_unscaled"]) and (not me_extrapolated_this_iter)
                    me_last_H_frozen = H if me_prev_factor_clean_unscaled else None
                    me_last_H_eff_frozen = _me_solve_state["H_eff"] if me_prev_factor_clean_unscaled else None
                    if diag_g is not None:
                        me_last_diag_g_frozen = diag_g
                me_prev_step_clean_undamped = bool(
                    step_damping == 0.0
                    and step_scale >= 0.95
                    and not bool(np.any(active_box_pin))
                    and not me_zi_softened
                    and not used_cross_zero_halving
                    and me_prev_factor_clean_unscaled
                )

                # 单向因果截断 (tbal_causal_active) 热-水力梯度冲突早释放：
                # 仅在单向因果截断下连续 5 步深陷高阻尼微步停滞 (damp>=50, step<1e-3) 且热平衡显著不自洽时，
                # 提前切回完整解析雅可比，避免轻度阻尼过渡阶段过早破坏因果平滑路径。
                if (
                    has_tbal_causal
                    and tbal_causal_active
                    and step_damping >= 50.0
                    and step_scale < 1.0e-3
                    and obj_change <= max(1e-10, 1.0e-3 * (abs(previous_objective) + 1.0))
                ):
                    tbal_high_damp_stall_streak += 1
                    if tbal_high_damp_stall_streak >= 5 and _release_tbal_causal_if_inconsistent(iteration):
                        tbal_high_damp_stall_streak = 0
                        continue
                else:
                    tbal_high_damp_stall_streak = 0

                # 顶限阻尼 (5e3-1e4) 零进展平台早收敛/早切离：
                # 仅在无截断终轮已完成 3 次无阻尼脱困试探后，若连续 12 步顶着天花板阻尼微步死停（相对目标变化 <= 1e-7），
                # 避免原地空转数十步，按低位移认证非光滑驻点或交由外层精算/重启脱困。
                if (
                    _max_iter_cap is None
                    and (not me_zi_softened)
                    and (_huber_irls_k is None or me_irls_frozen)
                    and step_damping >= 5.0e3
                    and step_scale < 5.0e-4
                    and undamped_escape_cycles >= 3
                    and obj_change <= max(1e-12, 1.0e-7 * (abs(previous_objective) + 1.0))
                ):
                    max_damp_dead_streak += 1
                    if max_damp_dead_streak >= 12 and len(me_obj_window) >= 13:
                        _ref_md12 = float(me_obj_window[-13])
                        _win_md12 = abs(_ref_md12 - float(objective)) / max(abs(_ref_md12), 1.0)
                        if _win_md12 <= 1.0e-6:
                            if (
                                (not _allow_bdr_inexact_stop)
                                and actual_scaled_dx <= max(1.0e-3, 1000.0 * tol_guard)
                                and kkt_inf <= max(5.0e-2, 5000.0 * tol_guard)
                            ):
                                stationary = True
                            else:
                                break
                else:
                    max_damp_dead_streak = 0

                # 带阻尼稳态停滞、平底谷与高阻尼非光滑脊线脱困检测（与单域流体求解器保持一致）
                rel_obj_tol_high_damp = max(1e-12, 1e-5 * (abs(previous_objective) + 1.0))
                rel_obj_tol_slow = max(1e-12, 5e-4 * (abs(previous_objective) + 1.0))
                rel_obj_tol_flat = max(1e-12, 1e-6 * (abs(previous_objective) + 1.0))
                if obj_change <= rel_obj_tol_flat:
                    low_progress_streak += 1
                else:
                    low_progress_streak = 0
                if (step_damping > 0.0 or min_cycle_damping > 0.0 or step_scale < 0.9) and obj_change <= max(
                    1e-10, 2e-3 * (abs(previous_objective) + 1.0)
                ):
                    cycle_slow_streak += 1
                else:
                    cycle_slow_streak = 0
                if tried_undamped_escape:
                    if (
                        obj_change <= max(1e-10, 5e-4 * (abs(previous_objective) + 1.0))
                        or (step_scale < 0.5 and obj_change <= max(1e-10, 5e-3 * (abs(previous_objective) + 1.0)))
                    ):
                        is_mid_bdr_acc = bool(_allow_bdr_inexact_stop and _max_iter_cap is not None)
                        undamped_escape_cycles += 1
                        ref_me_esc = me_obj_window[-8] if len(me_obj_window) >= 8 else (me_obj_window[0] if me_obj_window else float(objective))
                        esc_win_drop = abs(ref_me_esc - float(objective)) / max(abs(ref_me_esc), 1.0)
                        proj_probe_acc = (
                            self._apply_multi_energy_state_bounds(x + dx, ref_x=x)
                            if (dx is not None and dx.size == x.size and np.all(np.isfinite(dx)))
                            else None
                        )
                        proj_scaled_acc = (
                            float(np.max(np.abs(proj_probe_acc - x) / me_fixed_scale))
                            if (proj_probe_acc is not None and x.size > 0)
                            else scaled_correction
                        )
                        if (
                            proj_scaled_acc <= max(5e-3, 500.0 * tol_guard)
                            or kkt_inf <= max(2e-3, 2000.0 * tol_guard)
                            or (
                                (undamped_escape_cycles >= 2 or (iteration >= 28 and esc_win_drop <= 5.0e-3))
                                and not me_zi_softened
                                and not _allow_bdr_inexact_stop
                                and _max_iter_cap is None
                                and obj_change <= max(1e-10, 5e-4 * (abs(previous_objective) + 1.0))
                                and (
                                    proj_scaled_acc <= max(5e-2, 5000.0 * tol_guard)
                                    or (
                                        kkt_inf <= max(1.0e-2, 1000.0 * tol_guard)
                                        and np.isfinite(pred_drop_me)
                                        and 0.0 <= pred_drop_me <= max(1e-2, 1e-3 * (abs(previous_objective) + 1.0))
                                    )
                                    or (
                                        undamped_escape_cycles >= 3
                                        and np.isfinite(pred_drop_me)
                                        and 0.0 <= pred_drop_me <= 5.0e-3
                                    )
                                )
                            )
                        ):
                            if (
                                _allow_curvature_stall_handoff
                                and int(_allow_curvature_stall_handoff) <= 2
                                and (
                                    (undamped_escape_cycles == 1 and proj_scaled_acc > max(5e-3, 500.0 * tol_guard))
                                    or (
                                        int(_allow_curvature_stall_handoff) == 1
                                        and iteration <= 12
                                        and proj_scaled_acc > 1.0
                                        and kkt_inf > 1.0
                                    )
                                )
                            ):
                                me_curv_stall_exited = True
                                break
                            stationary = True
                        elif (
                            _allow_bdr_inexact_stop
                            and is_mid_bdr_acc
                            and iteration >= 8
                            and scaled_correction <= 0.5
                            and max_correction <= 10.0
                        ):
                            me_bdr_inexact_stopped = True
                            break
                        else:
                            tried_undamped_escape = False
                            force_lm_damping = max(force_lm_damping, 1e-2)
                            curvature_damping_active = True
                    else:
                        tried_undamped_escape = False
                        stagnation_streak = 0
                        high_damp_stagnation_streak = 0
                        high_damp_slow_streak = 0
                        low_progress_streak = 0
                        cycle_slow_streak = 0
                elif (
                    step_damping > 0.0
                    and scaled_correction < 1e-3
                    and kkt_inf <= max(5e-4, 500.0 * tol_guard)
                    and obj_change <= max(1e-12, 1e-7 * (abs(previous_objective) + 1.0))
                ):
                    stationary = True
                elif (
                    not (step_scale < 0.05 and force_lm_damping > step_damping)
                    and obj_change <= max(1e-12, 1e-8 * (abs(previous_objective) + 1.0))
                    and actual_scaled_dx <= max(1e-5, 10.0 * tol_guard)
                ):
                    stagnation_streak += 1
                    if stagnation_streak >= 3:
                        if step_damping > 0.0 and undamped_escape_cycles < 3:
                            force_lm_damping = 0.0
                            curvature_damping_active = False
                            tried_undamped_escape = True
                            stagnation_streak = 0
                            high_damp_stagnation_streak = 0
                            high_damp_slow_streak = 0
                        else:
                            stationary = True
                elif step_damping >= 1.0 and obj_change <= rel_obj_tol_high_damp:
                    stagnation_streak = 0
                    high_damp_stagnation_streak += 1
                    high_damp_slow_streak += 1
                    if high_damp_stagnation_streak >= 6:
                        if undamped_escape_cycles < 3:
                            force_lm_damping = 0.0
                            curvature_damping_active = False
                            tried_undamped_escape = True
                            high_damp_stagnation_streak = 0
                            high_damp_slow_streak = 0
                        else:
                            # 对齐 FluidStateEstimator：3 次无阻尼二阶脱困均撞非光滑折线壁垒后，
                            # 若终轮无截断精算已达严格低步长平台（窗口降幅 <= 1e-3 且实际相对位移 <= 1e-3），认证非光滑驻点
                            _ref_hd = me_obj_window[-17] if len(me_obj_window) >= 17 else me_obj_window[0]
                            _win_hd = abs(_ref_hd - float(objective)) / max(abs(_ref_hd), 1.0)
                            if (
                                not me_zi_softened
                                and _max_iter_cap is None
                                and not _allow_bdr_inexact_stop
                                and _win_hd <= 1.0e-3
                                and actual_scaled_dx <= max(1.0e-3, 1000.0 * tol_guard)
                            ):
                                stationary = True
                            high_damp_stagnation_streak = 0
                            high_damp_slow_streak = 0
                elif (step_damping >= 1.0 or (curvature_damping_active and step_damping >= 0.1)) and obj_change <= rel_obj_tol_slow:
                    stagnation_streak = 0
                    high_damp_stagnation_streak = 0
                    high_damp_slow_streak += 1
                    slow_limit = 12 if step_damping >= 1.0 else 16
                    if high_damp_slow_streak >= slow_limit:
                        if undamped_escape_cycles < 3:
                            force_lm_damping = 0.0
                            curvature_damping_active = False
                            tried_undamped_escape = True
                        else:
                            _ref_hs = me_obj_window[-17] if len(me_obj_window) >= 17 else me_obj_window[0]
                            _win_hs = abs(_ref_hs - float(objective)) / max(abs(_ref_hs), 1.0)
                            if (
                                not me_zi_softened
                                and _max_iter_cap is None
                                and not _allow_bdr_inexact_stop
                                and _win_hs <= 1.0e-3
                                and actual_scaled_dx <= max(1.0e-3, 1000.0 * tol_guard)
                            ):
                                stationary = True
                        high_damp_slow_streak = 0
                elif low_progress_streak >= 10 or cycle_slow_streak >= 8:
                    # 连续 10 步目标函数 6 位以上无实质变化，或阻尼/回溯护栏下连续 8 步缓慢停滞，触发脱困确认
                    low_progress_streak = 0
                    cycle_slow_streak = 0
                    if step_damping > 0.0 and undamped_escape_cycles < 3:
                        force_lm_damping = 0.0
                        curvature_damping_active = False
                        tried_undamped_escape = True
                    elif (
                        (
                            (step_scale >= 0.25 and scaled_correction <= max(2.0e-2, 2000.0 * tol_guard))
                            or (step_damping == 0.0 and actual_scaled_dx <= max(1.0e-3, 1000.0 * tol_guard) and kkt_inf <= max(1.0e-2, 1000.0 * tol_guard))
                        )
                        or (
                            kkt_inf <= max(1.0e-2, 1000.0 * tol_guard)
                            and np.isfinite(pred_drop_me)
                            and 0.0 <= pred_drop_me <= max(1.0e-2, 1.0e-3 * (abs(previous_objective) + 1.0))
                        )
                        or (
                            step_damping == 0.0
                            and np.isfinite(pred_drop_me)
                            and 0.0 <= pred_drop_me <= 5.0e-3
                        )
                    ):
                        stationary = True
                    elif step_damping > 0.0 and iteration < eff_hyb_max_iter:
                        # 阻尼态下梯度与未截断牛顿步仍远未消散：释放循环阻尼下界继续推进，严禁将小步长截断伪装为驻点收敛
                        force_lm_damping = 0.0
                        min_cycle_damping = 0.0
                        me_tr_ctrl.reset()
                        curvature_damping_active = False
                        tried_undamped_escape = True
                else:
                    stagnation_streak = 0
                    high_damp_stagnation_streak = 0
                    high_damp_slow_streak = 0

                # 弱谷底能量加权驻点判据：当所有强量测支撑列步长已收敛且目标函数与 KKT 均达双精度平台时，
                # 消除仅由弱伪量测/微流零空间数值舍入引起的长尾无效慢爬
                if (
                    (not stationary)
                    and iteration >= 25
                    and step_damping == 0.0
                    and step_scale >= 0.9
                    and (not me_zi_softened)
                    and (_huber_irls_k is None or me_irls_frozen)
                    and diag_g is not None
                    and diag_g.size == x.size
                    and actual_scaled_dx <= max(1.0e-5, 100.0 * tol_guard)
                    and obj_change <= max(1.0e-12, 1.0e-11 * (abs(previous_objective) + 1.0))
                    and kkt_inf <= max(1.0e-6, 100.0 * tol_guard)
                ):
                    # 必须在标幺缩放空间 (diag_g * me_state_scales^2) 判别强量测列，防止高压气/氢/蒸汽压头列被物理量纲误踢出
                    diag_pu_wv = diag_g * np.maximum(me_state_scales * me_state_scales, 1.0)
                    strong_cols_me = np.isfinite(diag_pu_wv) & (diag_pu_wv >= 1.0)
                    if bool(np.any(strong_cols_me)):
                        strong_denom_me = np.maximum(
                            np.maximum(me_state_scales[strong_cols_me], np.abs(x[strong_cols_me])),
                            1.0,
                        )
                        strong_dx_me = float(np.max(np.abs(eff_dx[strong_cols_me]) / strong_denom_me))
                        if strong_dx_me <= max(self.tol, 1.0e-7):
                            stationary = True

                # 大残差非线性最小二乘（如 4σ 强噪 + 15% 系统偏置）Gauss-Newton 渐近慢爬驻点认证：
                # 当无截断迭代超过 100 步、24 步窗口总相对目标下降 <= 5e-4 且单步相对变化 <= 2e-5、
                # 实际缩放步长 <= 0.05 且物理守恒等式残差已闭合时，确认已达 GN 一阶大残差平台驻点，避免无意义空跑满 200 步
                asym_large_res_stationary = False
                if (
                    (not stationary)
                    and iteration >= 100
                    and _max_iter_cap is None
                    and (not _allow_bdr_inexact_stop)
                    and (not me_zi_softened)
                    and (_huber_irls_k is None or me_irls_frozen)
                    and step_scale >= 0.1
                    and np.isfinite(objective)
                    and float(objective) > 1.0
                    and len(me_obj_window) >= 25
                    and actual_scaled_dx <= 0.05
                    and (obj_change / max(abs(previous_objective), 1.0)) <= 2.0e-5
                ):
                    _ref_asym_24 = float(me_obj_window[-25])
                    _win_asym_24 = abs(_ref_asym_24 - float(objective)) / max(abs(_ref_asym_24), 1.0)
                    if _win_asym_24 <= 5.0e-4:
                        _eq_asym_ok = True
                        if me_zi_local.size > 0 and float(np.max(np.abs(residual[me_zi_local]))) > 1.0e-3:
                            _eq_asym_ok = False
                        if _eq_asym_ok and me_elec_zi_local.size > 0 and float(np.max(np.abs(residual[me_elec_zi_local]))) > 1.0e-3:
                            _eq_asym_ok = False
                        if _eq_asym_ok and me_cpl_zi_local.size > 0 and float(np.max(np.abs(residual[me_cpl_zi_local]))) > 1.0e-2:
                            _eq_asym_ok = False
                        if _eq_asym_ok:
                            stationary = True
                            asym_large_res_stationary = True

                if stationary:
                    if me_zi_softened and iteration < eff_hyb_max_iter:
                        _activate_me_tight_zi()
                        continue
                    if _release_tbal_causal_if_inconsistent(iteration):
                        stationary = False
                        continue
                    # 防止单向因果微步卡死、高阻尼微步截断或 BDR 中间限步轮次将未消散的大梯度状态误报为 converged=True
                    if (
                        (not asym_large_res_stationary)
                        and (step_scale < 0.1 or (step_damping > 0.0 and scaled_correction > max(5.0e-2, 5000.0 * tol_guard)))
                        and kkt_inf > max(1.0e-2, 1000.0 * tol_guard)
                    ):
                        if has_tbal_causal and tbal_causal_active and iteration < eff_hyb_max_iter:
                            # 解除单向因果截断、恢复完整精确耦合雅可比，消除热-水耦合微步梯度冲突
                            tbal_causal_active = False
                            stationary = False
                            force_lm_damping = 0.0
                            min_cycle_damping = 0.0
                            curvature_damping_active = False
                            stagnation_streak = 0
                            low_progress_streak = 0
                            cycle_slow_streak = 0
                            tried_undamped_escape = False
                            me_prev_factor_clean_unscaled = False
                            me_last_H_frozen = None
                            me_last_H_eff_frozen = None
                            me_prev_step_clean_undamped = False
                            me_frozen_steps = 0
                            me_last_factor_x_disp = 0.0
                            me_aa.reset()
                            continue
                        if _allow_bdr_inexact_stop or _max_iter_cap is not None:
                            stationary = False
                            if _allow_bdr_inexact_stop and _max_iter_cap is not None and iteration >= 8 and scaled_correction <= 0.5:
                                me_bdr_inexact_stopped = True
                            break
                        if step_damping > 0.0 and iteration < eff_hyb_max_iter and undamped_escape_cycles < 5:
                            stationary = False
                            force_lm_damping = 0.0
                            min_cycle_damping = 0.0
                            me_tr_ctrl.reset()
                            curvature_damping_active = False
                            tried_undamped_escape = True
                            stagnation_streak = 0
                            low_progress_streak = 0
                            cycle_slow_streak = 0
                            me_aa.reset()
                            continue
                        if iteration < eff_hyb_max_iter and undamped_escape_cycles < 8:
                            # 仍有迭代预算时切换温和 LM 阻尼重整而非中途断气返回 converged=False
                            stationary = False
                            force_lm_damping = max(1.0e-2, 0.1 * float(step_damping)) if step_damping > 0.0 else 1.0e-2
                            min_cycle_damping = 0.0
                            me_tr_ctrl.reset()
                            curvature_damping_active = True
                            tried_undamped_escape = False
                            undamped_escape_cycles += 1
                            stagnation_streak = 0
                            low_progress_streak = 0
                            cycle_slow_streak = 0
                            me_aa.reset()
                            continue
                        # 无阻尼微步卡死或脱困耗尽后仍存大梯度未消散：严禁穿透至 converged=True，交由后续兜底链路接管
                        stationary = False
                        break
                    if step_scale < 1.0:
                        last_acc_dx_s = last_accepted_max_correction
                        if last_acc_dx_s is not None and np.isfinite(last_acc_dx_s):
                            max_correction = float(last_acc_dx_s)
                    conv_tag_me[0] = True
                    converged = True
                    if verbose:
                        _print_iteration(iteration, objective, residual_inf, max_correction, step_scale, True)
                    break
                if verbose:
                    _print_iteration(iteration, objective, residual_inf, max_correction, step_scale, False)

                if np.isfinite(objective):
                    me_obj_window.append(float(objective))

                # 完整无截断精算下的高阻尼真死锁提前脱困：当电-流耦合主循环连续 >= 25 步困在重阻尼 (step_damping >= 50.0)
                # 且近 25 步目标总降幅 < 15%、目标仍高 (>100.0) 时，提前试探 1 次分域解耦热重锚；
                # 严格要求返回收敛且目标腰斩 (<0.5x) 才采纳，否则原子回滚继续原迭代（正常低阻尼算例零触发）。
                if step_damping >= 50.0:
                    me_heavy_damp_reanchor_streak += 1
                else:
                    me_heavy_damp_reanchor_streak = 0
                if (
                    (not me_early_decoupled_tried)
                    and me_heavy_damp_reanchor_streak >= 25
                    and iteration >= 65
                    and (not self._in_me_decoupled_escape)
                    and (not self._fluid_only)
                    and bool(self.fluid_estimators)
                    and (_max_iter_cap is None)
                    and (_huber_irls_k is None)
                    and (not _allow_bdr_inexact_stop)
                    and (not _allow_curvature_stall_handoff)
                    and (not _skip_terminal_alm)
                    and (not me_zi_softened)
                    and np.isfinite(objective)
                    and float(objective) > 100.0
                    and len(me_obj_window) >= 26
                ):
                    _ref_hd25 = float(me_obj_window[-26])
                    if np.isfinite(_ref_hd25) and (_ref_hd25 - float(objective)) < 0.15 * max(abs(_ref_hd25), 1.0):
                        me_early_decoupled_tried = True
                        _esc_early_me = _try_block_decoupled_reanchor(max_obj_ratio=0.5)
                        if _esc_early_me is not None:
                            return _esc_early_me
                        me_prev_factor_clean_unscaled = False
                        me_last_H_frozen = None
                        me_last_H_eff_frozen = None
                        me_frozen_steps = 0

                # GNC 试删目标停滞早停：仅在显式提供基准参考目标 _trial_target_obj (= _ref_obj_gm) 时启用。
                # 严格物理死卡判据：仅当基准本身已处高粗差场 (>1000)、运行 >= 16 步、近 8 步目标几乎纹丝不动 (降幅 <= 0.1%)、
                # 当前目标仍 >= 0.95x 基准（远未达到 0.88x 验收线）且状态仍远未收敛 (scaled_correction > 0.05) 时早退，
                # 彻底斩断 seu_hs1_35 / dhn_3g_mm_221 / steam_gaslib135 连续 4-5 次死卡 1e5-1e9 空跑 40 步，同时零误杀。
                if (
                    _trial_target_obj is not None
                    and float(_trial_target_obj) > 1000.0
                    and (not me_zi_softened)
                    and np.isfinite(objective)
                    and iteration >= 16
                    and len(me_obj_window) >= 9
                    and float(objective) >= 0.95 * float(_trial_target_obj)
                    and scaled_correction > 5.0e-2
                ):
                    _ref_tr8 = float(me_obj_window[-9])
                    if np.isfinite(_ref_tr8) and (_ref_tr8 - float(objective)) <= 1.0e-3 * max(abs(_ref_tr8), 1.0):
                        break

                if (
                    _allow_bdr_inexact_stop
                    and (_huber_irls_k is None or me_irls_frozen)
                    and (not me_zi_softened)
                    and z_est_valid
                ):
                    rel_rms_me = (
                        float(np.sqrt(np.mean((dx / np.maximum(me_state_scales, 1.0)) ** 2)))
                        if (dx is not None and dx.size > 0)
                        else scaled_correction
                    )
                    me_real_bdr_m = (
                        (target_me_weight > 0.0)
                        & (target_me_weight <= 1.0e9)
                        & (me_mt_slice != MEAS_TYPE_FLOW_BALANCE)
                        & (me_mt_slice != MEAS_TYPE_PIPE_LAW)
                        & (me_mt_slice != MEAS_TYPE_REG_LAW)
                        & (~np.isin(me_dt_slice, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
                    )
                    if me_bdr_prot_local is not None and me_bdr_prot_local.size == target_me_weight.size:
                        me_real_bdr_m &= ~me_bdr_prot_local
                    if check_inexact_bdr_newton_stop(
                        iteration,
                        actual_scaled_dx,
                        rel_rms_me,
                        obj_change,
                        objective,
                        residual,
                        target_me_weight,
                        non_protected_mask=me_real_bdr_m,
                        base_threshold=float(self.params.bad_threshold),
                        min_iter=12,
                        plateau_state=_bdr_plateau_state,
                    ):
                        me_bdr_inexact_streak += 1
                        if me_bdr_inexact_streak >= 2:
                            me_bdr_inexact_stopped = True
                            break
                    else:
                        me_bdr_inexact_streak = 0
                elif (
                    _allow_curvature_stall_handoff
                    and (_huber_irls_k is None or me_irls_frozen)
                    and (not me_zi_softened)
                    and z_est_valid
                    and np.isfinite(objective)
                ):
                    me_rel_chg = abs(float(obj_change)) / max(abs(float(objective)), 1.0)
                    if me_rel_chg <= 1.0e-2:
                        me_curv_stall_streak += 1
                    elif me_rel_chg <= 0.15:
                        # 漏桶衰减：防止 Anderson 每隔 2~3 步抠掉 2%~10% 目标将停滞计数清零、导致高残差锯齿慢爬上百步
                        me_curv_stall_streak = max(0, me_curv_stall_streak - 1)
                    else:
                        me_curv_stall_streak = 0
                    ref_me_w = me_obj_window[-11] if len(me_obj_window) >= 11 else me_obj_window[0]
                    me_win_rel_drop = abs(ref_me_w - float(objective)) / max(abs(ref_me_w), 1.0)
                    eff_curv_streak = me_curv_stall_streak
                    if (
                        _huber_irls_k is None
                        and int(_allow_curvature_stall_handoff) == 1
                        and iteration >= 40
                        and len(me_obj_window) >= 17
                    ):
                        ref_me_16 = me_obj_window[-17]
                        win16_drop = abs(ref_me_16 - float(objective)) / max(abs(ref_me_16), 1.0)
                        if win16_drop <= 2.0e-2:
                            eff_curv_streak = max(eff_curv_streak, 8)
                            me_win_rel_drop = min(me_win_rel_drop, win16_drop)
                        if iteration >= 48 and len(me_obj_window) >= 25:
                            ref_me_24 = me_obj_window[-25]
                            win24_drop = abs(ref_me_24 - float(objective)) / max(abs(ref_me_24), 1.0)
                            # 仅当当前确实存在高残差/主导粗差曲率污染（避免把低目标值无粗差正常慢收敛提前砍死转入无效 Huber/割线空转）
                            _non_t_curv_m = (target_me_weight > 2.0e-3) & (~me_tight_local_mask)
                            _has_curv_outlier = bool(
                                np.any(_non_t_curv_m)
                                and float(np.max(np.sqrt(target_me_weight[_non_t_curv_m]) * np.abs(residual[_non_t_curv_m]))) > 11.0
                            )
                            if _has_curv_outlier and win24_drop <= 5.0e-3 and scaled_correction > max(1.0e-4, 100.0 * tol_guard):
                                me_curv_stall_exited = True
                                break
                            # 热启动渐近超慢线性爬行与微步拖尾停滞移交：仅在存在显著残差曲率或仍处高目标值时移交下游兜底
                            if (
                                x0 is not None
                                and _has_curv_outlier
                                and iteration >= 56
                                and win24_drop <= 5.0e-2
                                and scaled_correction > max(1.0e-5, 10.0 * tol_guard)
                                and (step_damping > 0.0 or step_scale < 0.9)
                            ):
                                me_curv_stall_exited = True
                                break
                    skip_handoff3_healthy = False
                    if int(_allow_curvature_stall_handoff) >= 3 and len(me_obj_window) >= 17:
                        ref_me_h3 = me_obj_window[-17]
                        win16_h3 = (ref_me_h3 - float(objective)) / max(abs(ref_me_h3), 1.0)
                        if np.isfinite(win16_h3) and win16_h3 > 2.5e-1:
                            skip_handoff3_healthy = True
                    if (not skip_handoff3_healthy) and check_residual_curvature_damping_stall(
                        iteration,
                        scaled_correction,
                        self.tol,
                        step_damping,
                        step_scale,
                        eff_curv_streak,
                        me_win_rel_drop,
                        residual,
                        target_me_weight,
                        tight_mask=me_tight_local_mask,
                        min_iter=(60 if int(_allow_curvature_stall_handoff) >= 3 else 30),
                        min_streak=8,
                        snr_gate=7.0,
                        min_outlier_u=11.0,
                        already_convexified_stage=(int(_allow_curvature_stall_handoff) >= 2),
                    ):
                        me_curv_stall_exited = True
                        break

            has_mixed_fluid_end = False
            for _fk_end, _fest_end in self.fluid_estimators.items():
                _fest_end._cur_solve_iter = 99
                _fsl_end = self.fluid_state_slices.get(_fk_end)
                if _fsl_end is not None and _fest_end._mixed_active():
                    has_mixed_fluid_end = True
                    if _fest_end._freeze_pipe_law_restore_mask(x[_fsl_end]):
                        z_est_valid = False
                        evaluated_at_final_x = False
            # 割线同伦期内（iteration <= 10）早收敛时，末步 H 含人工同伦伪导数，强制在终态以真实物理雅可比重算 H
            if has_mixed_fluid_end and iteration <= 10:
                evaluated_at_final_x = False

            if me_zi_softened:
                weight = target_me_weight
                uniform_weight = self._uniform_weight(weight)
                weights_are_uniform = uniform_weight is not None
                weighted_residual = None if weights_are_uniform else np.empty_like(weight)
                z_est_valid = False
                evaluated_at_final_x = False
                last_used_damping = max(last_used_damping, 1e-6)
            if not z_est_valid:
                z_est[:] = self._evaluate_multi_energy(x)[rows]
                self._multi_energy_measurement_residual(
                    z_est,
                    measurement_rows=rows,
                    out=residual,
                )
                objective = self._weighted_objective(weight, residual)
                residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
            me_bdr_was_inexact = bool(me_bdr_inexact_stopped)
            if (
                (not me_bdr_was_inexact)
                and (not me_curv_stall_exited)
                and (not me_zi_softened)
                and (_huber_irls_k is None or me_irls_frozen)
                and (last_used_damping == 0.0)
                and scaled_correction < self.tol
            ):
                conv_tag_me[0] = False
                converged = True

            # 多能子系统（流体流量平衡 + 电侧纯联络零注入）逐行刚度均衡增广拉格朗日守恒流形投影
            me_alm_ready = (
                (not me_bdr_was_inexact)
                and (not me_curv_stall_exited)
                and (
                    converged
                    or (
                        (_huber_irls_k is None or me_irls_frozen)
                        and iteration >= min(8, eff_hyb_max_iter)
                        and np.isfinite(objective)
                        and scaled_correction <= 0.25
                        and np.all(np.isfinite(x))
                    )
                )
            )
            if me_alm_ready and (me_zi_local.size > 0 or me_elec_zi_local.size > 0 or me_cpl_zi_local.size > 0):
                f_ref_me = 1.0
                for fk_a, fest_a in self.fluid_estimators.items():
                    sl_a = self.fluid_state_slices.get(fk_a)
                    if sl_a is not None:
                        _, fl_a, _ = fest_a._flow_state_arrays(x[sl_a], need_derivative=False)
                        if fl_a.size:
                            f_ref_me = max(f_ref_me, float(np.percentile(np.abs(fl_a), 80)))
                alm_zi_parts = []
                alm_zi_scales = []
                need_me_alm = False
                if me_zi_local.size > 0:
                    fl_zi_err = float(np.max(np.abs(residual[me_zi_local])))
                    if np.isfinite(fl_zi_err) and fl_zi_err > 1.0e-5 * f_ref_me:
                        need_me_alm = True
                    alm_zi_parts.append(me_zi_local)
                    alm_zi_scales.append(np.full(me_zi_local.size, f_ref_me, dtype=np.float64))
                if me_elec_zi_local.size > 0:
                    el_zi_err = float(np.max(np.abs(residual[me_elec_zi_local])))
                    if np.isfinite(el_zi_err) and el_zi_err > 5.0e-5:
                        need_me_alm = True
                    alm_zi_parts.append(me_elec_zi_local)
                    alm_zi_scales.append(np.ones(me_elec_zi_local.size, dtype=np.float64))
                if me_cpl_zi_local.size > 0:
                    cpl_ref_me = self._coupling_row_alm_scales(x, rows[me_cpl_zi_local])
                    cpl_zi_err = float(np.max(np.abs(residual[me_cpl_zi_local]) / np.maximum(cpl_ref_me, 1.0e-12)))
                    if np.isfinite(cpl_zi_err) and cpl_zi_err > 1.0e-5:
                        need_me_alm = True
                    alm_zi_parts.append(me_cpl_zi_local)
                    alm_zi_scales.append(cpl_ref_me)
                alm_zi_rows = np.concatenate(alm_zi_parts) if alm_zi_parts else np.empty(0, dtype=np.int64)
                alm_zi_ref = np.concatenate(alm_zi_scales) if alm_zi_scales else np.empty(0, dtype=np.float64)
                best_me_zi = float(np.max(np.abs(residual[alm_zi_rows]) / alm_zi_ref)) if alm_zi_rows.size else 0.0
                if need_me_alm and alm_zi_rows.size > 0 and np.isfinite(best_me_zi) and _skip_terminal_alm:
                    need_me_alm = False
                    me_alm_skipped = True
                else:
                    me_alm_skipped = False
                if need_me_alm and alm_zi_rows.size > 0 and np.isfinite(best_me_zi):
                    _me_cand_valid, _clip_me_alm, _eval_me_alm, _jac_me_alm = self._build_multi_energy_alm_callbacks(
                        rows,
                        v_cols=me_v_cols,
                        a_cols=me_a_cols,
                        v_lo=me_v_min,
                        v_hi=me_v_max,
                        a_lo=float(self.angle_min_rad),
                        a_hi=float(self.angle_max_rad),
                        sub_tbal_mask=me_tbal_row_mask,
                        hyd_col_mask=hyd_c_me,
                        relative_potential_floor=0.10,
                    )
                    x_mp, ze_mp, res_mp, did_mp, final_me_zi = run_equilibrated_alm_manifold_projection(
                        x,
                        z_est,
                        residual,
                        weight,
                        alm_zi_rows,
                        evaluate_fn=_eval_me_alm,
                        jacobian_fn=_jac_me_alm,
                        eq_scales=alm_zi_ref,
                        state_scales=me_state_scales,
                        clip_bounds_fn=_clip_me_alm,
                        valid_state_fn=_me_cand_valid,
                        tol_eq=1.0e-6,
                        gamma=5.0e3,
                        max_outer=5,
                        max_inner=3,
                    )
                    if did_mp:
                        # 若水力 ALM 投影微调流向导致热网/蒸汽网热平衡失配，逐域试探线性热力重投影：
                        # 仅当未破坏跨能域等式且目标不恶化时提交该域温度更新，否则仅保留水力 ALM 投影，并重算终态等式违约度 final_me_zi。
                        _obj_before_mp = float(self._weighted_objective(weight, residual))
                        _obj_hyd_only = float(self._weighted_objective(weight, res_mp))
                        _zi_hyd_only = float(np.max(np.abs(res_mp[alm_zi_rows]) / np.maximum(alm_zi_ref, 1.0e-12))) if alm_zi_rows.size else float(final_me_zi)
                        for _fk_tr, _fest_tr in self.fluid_estimators.items():
                            _sl_tr = self.fluid_state_slices.get(_fk_tr)
                            _msl_tr = self.fluid_measurement_slices.get(_fk_tr)
                            if _sl_tr is not None and _msl_tr is not None and hasattr(_fest_tr, "reproject_thermal_balance_for_state"):
                                _m_len_tr = int(_msl_tr.stop - _msl_tr.start)
                                if _m_len_tr > 0:
                                    _w_dom_tr = np.zeros(_m_len_tr, dtype=np.float64)
                                    _z_dom_tr = np.asarray(self._multi_energy_z[_msl_tr], dtype=np.float64).copy()
                                    _in_dom_m = (rows >= _msl_tr.start) & (rows < _msl_tr.stop)
                                    if np.any(_in_dom_m):
                                        _w_dom_tr[rows[_in_dom_m] - _msl_tr.start] = weight[_in_dom_m]
                                    _x_th_re = _fest_tr.reproject_thermal_balance_for_state(
                                        x_mp[_sl_tr], z_in=_z_dom_tr, w_in=_w_dom_tr
                                    )
                                    if _x_th_re is not None:
                                        _x_try_tr = x_mp.copy()
                                        _x_try_tr[_sl_tr] = _x_th_re
                                        _ze_try_tr, _res_try_tr = _eval_me_alm(_x_try_tr)
                                        _obj_try_tr = float(self._weighted_objective(weight, _res_try_tr))
                                        _zi_try_tr = (
                                            float(np.max(np.abs(_res_try_tr[alm_zi_rows]) / np.maximum(alm_zi_ref, 1.0e-12)))
                                            if alm_zi_rows.size
                                            else _zi_hyd_only
                                        )
                                        if (
                                            np.isfinite(_obj_try_tr)
                                            and np.isfinite(_zi_try_tr)
                                            and _obj_try_tr <= max(_obj_hyd_only * 1.05 + 1.0, _obj_before_mp * 1.05 + 1.0)
                                            and _zi_try_tr <= max(_zi_hyd_only * 1.05 + 1.0e-5, 1.0e-4)
                                        ):
                                            x_mp, ze_mp, res_mp = _x_try_tr, _ze_try_tr, _res_try_tr
                                            _obj_hyd_only = _obj_try_tr
                                            _zi_hyd_only = _zi_try_tr
                        _pre_rf_obj_mp = float(self._weighted_objective(weight, res_mp))
                        _pre_rf_zi_mp = (
                            float(np.max(np.abs(res_mp[alm_zi_rows]) / np.maximum(alm_zi_ref, 1.0e-12)))
                            if alm_zi_rows.size
                            else 0.0
                        )
                        _pre_rf_snaps_mp = {
                            fk_rf: fest_rf.snapshot_runtime_state()
                            for fk_rf, fest_rf in self.fluid_estimators.items()
                            if fest_rf._mixed_active() and hasattr(fest_rf, "snapshot_runtime_state")
                        }
                        any_fl_refrozen = False
                        for fk_rf, fest_rf in self.fluid_estimators.items():
                            sl_rf = self.fluid_state_slices.get(fk_rf)
                            if sl_rf is not None and fest_rf._mixed_active():
                                if fest_rf._freeze_pipe_law_restore_mask(x_mp[sl_rf], preserve_existing=False):
                                    any_fl_refrozen = True
                        if any_fl_refrozen:
                            ze_rf_mp, res_rf_mp = _eval_me_alm(x_mp)
                            _rf_obj_mp = float(self._weighted_objective(weight, res_rf_mp))
                            _rf_zi_mp = (
                                float(np.max(np.abs(res_rf_mp[alm_zi_rows]) / np.maximum(alm_zi_ref, 1.0e-12)))
                                if alm_zi_rows.size
                                else 0.0
                            )
                            if (
                                np.isfinite(_rf_obj_mp)
                                and np.isfinite(_rf_zi_mp)
                                and _rf_obj_mp <= max(_pre_rf_obj_mp * 2.0 + 10.0, _pre_rf_obj_mp + 50.0)
                                and _rf_zi_mp <= max(_pre_rf_zi_mp * 2.0 + 1.0e-5, 1.0e-4)
                            ):
                                ze_mp, res_mp = ze_rf_mp, res_rf_mp
                                final_me_zi = _rf_zi_mp
                            else:
                                # 重冻翻转本构掩码引发跳崖/零注入撕裂：原子回退至投影闭合态的冻结掩码，保住守恒自洽
                                for fk_rf, snap_rf in _pre_rf_snaps_mp.items():
                                    fest_rf = self.fluid_estimators.get(fk_rf)
                                    if fest_rf is not None:
                                        fest_rf.restore_runtime_state(snap_rf)
                                any_fl_refrozen = False
                        if alm_zi_rows.size:
                            final_me_zi = float(np.max(np.abs(res_mp[alm_zi_rows]) / np.maximum(alm_zi_ref, 1.0e-12)))
                        _obj_after_mp = float(self._weighted_objective(weight, res_mp))
                        # 破坏性投影防回退守卫（在重冻之后统一检验，杜绝 5x * 2x 叠加绕过总出口红线）
                        _mp_exploded = (
                            (not np.isfinite(_obj_after_mp))
                            or (
                                np.isfinite(_obj_before_mp)
                                and _obj_after_mp > max(_obj_before_mp * 5.0 + 50.0, _obj_before_mp + 500.0)
                                and (best_me_zi <= 1.0e-2 or _obj_after_mp > _obj_before_mp * 20.0 + 1000.0)
                            )
                        )
                        if _mp_exploded:
                            if any_fl_refrozen:
                                for fk_rf, snap_rf in _pre_rf_snaps_mp.items():
                                    fest_rf = self.fluid_estimators.get(fk_rf)
                                    if fest_rf is not None:
                                        fest_rf.restore_runtime_state(snap_rf)
                        else:
                            x = x_mp
                            z_est[:] = ze_mp
                            residual[:] = res_mp
                            objective = self._weighted_objective(weight, residual)
                            residual_inf = float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0
                            evaluated_at_final_x = False
                            last_used_damping = max(last_used_damping, 1e-6)
                            if (
                                not converged
                                and not me_bdr_was_inexact
                                and not me_curv_stall_exited
                                and _max_iter_cap is None
                                and iteration >= 8
                                and scaled_correction <= max(10.0 * tol_guard, 1.0e-4)
                                and max_correction <= max(100.0 * tol_guard, 1.0e-2)
                                and final_me_zi <= 1.0e-4
                            ):
                                conv_tag_me[0] = True
                                converged = True

            # 跨能域平启动未收敛兜底：分域解耦热重锚（Block-Decoupled Domain Warm Re-Anchor）
            # 当电-流体共享全局步长与全局阻尼导致某域早期大步长将另一域扭入高残差局部极小或阻尼慢爬通道时，
            # 先分别独立求解电域与未删测流体域投影至各自物理吸引域，再执行 1 次全耦合联合精算并严格按目标单调验收。
            # 对已收敛算例零触发、零开销。
            if (
                (not converged)
                and (not self._in_me_decoupled_escape)
                and (not self._fluid_only)
                and bool(self.fluid_estimators)
                and (not me_bdr_was_inexact)
                and (not me_curv_stall_exited)
                and (_max_iter_cap is None)
                and (_huber_irls_k is None)
                and (not _allow_bdr_inexact_stop)
                and (not _allow_curvature_stall_handoff)
                and (not _skip_terminal_alm)
                and np.isfinite(objective)
            ):
                _esc_out_me = _try_block_decoupled_reanchor()
                if _esc_out_me is not None:
                    return _esc_out_me

            # 若未在最终点求雅可比且需要诊断，则在最终点补求 H 与 gain（无阻尼收敛时直接复用 aat 因子）
            if not evaluated_at_final_x:
                if final_diagnostics or H is None:
                    H = _jac_rows_fast(x)
                    gain = None
            _me_fac_exact_full_h = bool(
                _huber_irls_k is None
                and last_used_damping == 0.0
                and evaluated_at_final_x
                and me_frozen_steps == 0
                and (not has_mixed_fluid_end or iteration > 10)
                and _me_solve_state["clean_unscaled"]
                and (not _me_solve_state["causal_truncated"])
                and H is not None
            )
            lin_fac_me = None
            if _huber_irls_k is not None:
                gain = None
                lin_fac_me = None
                _me_fac_exact_full_h = False
            if _me_fac_exact_full_h:
                if use_aat and aat_solver is not None and aat_solver.last_linear_factor is not None:
                    lin_fac_me = aat_solver.last_linear_factor
                elif (not use_aat) and normal_solver.last_linear_factor is not None:
                    lin_fac_me = normal_solver.last_linear_factor
            if (_huber_irls_k is None) and final_diagnostics and gain is None and H is not None and lin_fac_me is None:
                if not (use_aat and aat_solver is not None and _me_fac_exact_full_h and aat_solver.last_cholmod_factor is not None):
                    normal_pattern = _normal_equation_structural_pattern(H)
                    if weighted_residual is not None:
                        np.multiply(weight, residual, out=weighted_residual)
                    gain, _rhs = build_normal_equations(
                        H,
                        residual,
                        weight,
                        uniform_weight=uniform_weight,
                        weights_are_uniform=weights_are_uniform,
                        weighted_residual=weighted_residual,
                        normal_pattern=normal_pattern,
                        assume_normal_pattern_matches=False,
                    )
            if use_aat and aat_solver is not None:
                self._last_estimate_aat_runtime = (aat_solver, aat_plan)
            if use_aat and aat_solver is not None and _me_fac_exact_full_h:
                _me_cached_fac = aat_solver.last_cholmod_factor
                if _me_cached_fac is None:
                    _me_cached_fac = aat_solver.last_linear_factor
                self._last_estimate_cholmod_factor = (obj_id_key(H), _me_cached_fac) if _me_cached_fac is not None else None
                self._last_factor_snapshot = (
                    make_factor_snapshot(H, aat_solver, _me_cached_fac, is_unscaled_undamped=True)
                    if _me_cached_fac is not None
                    else None
                )
            else:
                self._last_estimate_cholmod_factor = None
                self._last_factor_snapshot = None

            if not me_pin_cache_is_shared:
                _me_pin_s = me_pin_solver_cache.get("solver")
                if _me_pin_s is not None and hasattr(_me_pin_s, "_reset_pardiso"):
                    try:
                        _me_pin_s._reset_pardiso()
                    except Exception:
                        pass
                me_pin_solver_cache.clear()

            me_res_table = measurement_table_take(self._multi_energy_measurement_table, rows)
            # 同步 BDR 期间可能生效的局部覆写权重与量测值，确保 result.measurement_table.value - z_est == residual
            # 若求解期启用了电侧条件数封顶，则使 gain/因子与 me_res_table.weight 严格保持同口径
            eff_res_weight = (
                np.asarray(target_me_weight, dtype=np.float64).copy()
                if (me_el_zi_capped and _huber_irls_k is None)
                else np.asarray(self._multi_energy_weight[rows], dtype=np.float64).copy()
            )
            me_res_table.weight = eff_res_weight
            me_res_table.value = np.asarray(self._multi_energy_z[rows], dtype=np.float64).copy()
            # 若初态/删前旧点上的可观测性分析因临时零流退化呈 observable=False，
            # 迭代收敛到真实流场终态 x 后必须在终态重核可观测性，严禁用旧点 H(x_old) 的奇异性否定终态满秩真解
            if (not bool(observability.observable)) and x is not None and np.all(np.isfinite(x)):
                try:
                    _fin_obs_me = self._multi_energy_observability_analysis(
                        x,
                        measurement_rows=rows,
                    )
                    if _fin_obs_me is not None:
                        observability = _fin_obs_me
                except Exception:
                    pass
            result = EstimateResult(
                converged=bool(converged and observability.observable),
                iterations=int(iteration),
                objective=float(objective),
                max_correction=float(max_correction),
                residual_inf=float(residual_inf),
                x=x,
                z_est=z_est.copy(),
                residual=residual.copy(),
                H=H,
                gain=gain,
                measurements=[],
                observability=observability,
                measurement_table=me_res_table,
                # 收敛质量分级：联合迭代末次计算的尺度归一 GN 修正量（与主/尾部严格判据同口径）
                final_step_rel=float(scaled_correction),
                convergence_tol=float(self.tol),
                stall_accepted=conv_tag_me[0],
            )
            result._is_multi_energy = True
            result._solver_converged = bool(converged)
            if me_alm_skipped:
                result._alm_skipped = True
            if me_bdr_was_inexact or (
                _max_iter_cap is not None and not converged and iteration >= min(int(self.max_iter), max(1, int(_max_iter_cap)))
            ):
                result._iter_capped = True
            if me_obj_window and np.isfinite(objective):
                ref_tail_obj = float(me_obj_window[-8] if len(me_obj_window) >= 8 else me_obj_window[0])
                if np.isfinite(ref_tail_obj) and ref_tail_obj > float(objective):
                    result._last_window_rel_drop = (ref_tail_obj - float(objective)) / max(abs(ref_tail_obj), 1.0)
                else:
                    result._last_window_rel_drop = 0.0
            else:
                result._last_window_rel_drop = 0.0
            self._last_estimate_linear_factor = (obj_id_key(result), lin_fac_me) if lin_fac_me is not None else None
            result.multi_energy_rows = rows.copy()
            result._final_lm_damping = float(force_lm_damping)
            result._state_base_scales = me_state_scales
            self.multi_energy_estimate_result = result
            _bdr_acc = self._bdr_iter_accum
            if isinstance(_bdr_acc, list) and len(_bdr_acc) == 2:
                _bdr_acc[0] += int(iteration)
                _bdr_acc[1] += 1
            if (
                not bool(self._in_me_ac_ghost_escape)
                and result.converged
                and (not self._fluid_only)
                and (not me_bdr_was_inexact)
                and (not me_curv_stall_exited)
                and (_max_iter_cap is None)
                and (_huber_irls_k is None)
                and (not _allow_bdr_inexact_stop)
                and (not _skip_terminal_alm)
            ):
                result = self._try_multi_energy_ac_ghost_branch_escape(
                    result,
                    rows=rows,
                    verbose=verbose,
                    final_diagnostics=final_diagnostics,
                )
            return result

        except BaseException:
            if not me_pin_cache_is_shared:
                _me_pin_exc = me_pin_solver_cache.get("solver")
                if _me_pin_exc is not None and hasattr(_me_pin_exc, "_reset_pardiso"):
                    try:
                        _me_pin_exc._reset_pardiso()
                    except Exception:
                        pass
                me_pin_solver_cache.clear()
            _aat_exc = aat_solver
            if _aat_exc is not None and hasattr(_aat_exc, "invalidate_cached_factor"):
                try:
                    _aat_exc.invalidate_cached_factor()
                except Exception:
                    pass
            self._last_factor_snapshot = None
            self._last_estimate_cholmod_factor = None
            self._last_estimate_linear_factor = None
            self._last_estimate_aat_runtime = None
            for fk_e, snap_e in _saved_fl_snaps.items():
                fest_e = self.fluid_estimators.get(fk_e)
                if fest_e is not None and hasattr(fest_e, "restore_runtime_state"):
                    fest_e.restore_runtime_state(snap_e)
            raise
        finally:
            if "_me_th_indef_solver" in locals() and _me_th_indef_solver is not None:
                try:
                    _me_th_indef_solver.close()
                except Exception:
                    pass
                _me_th_indef_solver = None
            self._me_active_z_rows_cache = _prev_me_z_rows_cache
            self._me_fluid_bounds_cache = _prev_me_fluid_bounds_cache
            for _fest_fin in self.fluid_estimators.values():
                _fest_fin._cur_solve_iter = 99

    def _try_multi_energy_ac_ghost_branch_escape(
        self,
        est_res: EstimateResult,
        *,
        rows: np.ndarray,
        verbose: bool = False,
        final_diagnostics: bool = True,
    ) -> EstimateResult:
        """多能耦合交流与直流子域双侧贴盒界幽灵分岔上分支翻转逃逸（对齐 AC / DC / Hybrid）。"""
        if (
            est_res is None
            or not bool(est_res.converged)
            or est_res.x is None
            or not np.isfinite(float(est_res.objective))
            or bool(self._fluid_only)
        ):
            return est_res
        el_sl = getattr(self, "electric_state_slice", None)
        if el_sl is None:
            return est_res
        el_start = int(el_sl.start)
        el_stop = int(el_sl.stop)
        if el_stop <= el_start or el_stop > int(est_res.x.size):
            return est_res
        deleg = self._delegate() if hasattr(self, "_delegate") else None
        ac_sub = None
        ac_start = el_start
        dc_sub = None
        dc_start = el_start
        if deleg is not None:
            if hasattr(deleg, "_build_ac_ghost_branch_escape_state"):
                ac_sub = deleg
            if hasattr(deleg, "_build_dc_ghost_branch_escape_state"):
                dc_sub = deleg
        else:
            if self._ac_sub_estimator is not None and hasattr(
                self._ac_sub_estimator, "_build_ac_ghost_branch_escape_state"
            ):
                ac_sub = self._ac_sub_estimator
            if self._dc_sub_estimator is not None and hasattr(
                self._dc_sub_estimator, "_build_dc_ghost_branch_escape_state"
            ):
                dc_sub = self._dc_sub_estimator
                dc_sl_h = self.dc_state_slice
                dc_rel = int(dc_sl_h.start) if dc_sl_h is not None else int(getattr(self, "dc_state_start", 0))
                dc_start = el_start + dc_rel

        ac_n = int(getattr(ac_sub, "n_state", 0)) if ac_sub is not None else 0
        has_ac = ac_sub is not None and ac_n > 0 and (ac_start + ac_n) <= el_stop
        dc_n = int(getattr(dc_sub, "n_state", 0)) if dc_sub is not None else 0
        has_dc = dc_sub is not None and dc_n > 0 and (dc_start + dc_n) <= el_stop
        if not has_ac and not has_dc:
            return est_res

        res_tbl = getattr(est_res, "measurement_table", None)
        ac_built = None
        ac_built_low = None
        v_ac_cur = None
        if has_ac:
            H_ac = (
                est_res.H[:, ac_start : ac_start + ac_n]
                if (est_res.H is not None and int(est_res.H.shape[1]) >= ac_start + ac_n)
                else None
            )
            ac_built = ac_sub._build_ac_ghost_branch_escape_state(
                est_res.x[ac_start : ac_start + ac_n],
                H_mat=H_ac,
                result_table=res_tbl,
                anom_mode="both",
            )
            if ac_built is not None:
                _, v_ac_cur = ac_sub._unpack_state(est_res.x[ac_start : ac_start + ac_n])
                if bool(np.any(v_ac_cur[ac_built[1]] <= ac_built[2])) and bool(np.any(v_ac_cur[ac_built[1]] >= ac_built[3])):
                    ac_built_low = ac_sub._build_ac_ghost_branch_escape_state(
                        est_res.x[ac_start : ac_start + ac_n],
                        H_mat=H_ac,
                        result_table=res_tbl,
                        anom_mode="low_only",
                    )

        dc_built = None
        dc_built_low = None
        v_dc_cur = None
        if has_dc:
            H_dc_full = est_res.H if (est_res.H is not None and int(est_res.H.shape[1]) >= dc_start + dc_n) else None
            dc_built = dc_sub._build_dc_ghost_branch_escape_state(
                est_res.x[dc_start : dc_start + dc_n],
                H_mat=H_dc_full,
                col_offset=dc_start,
                result_table=res_tbl,
                anom_mode="both",
            )
            if dc_built is not None:
                v_dc_cur = np.asarray(dc_sub._unpack_state(est_res.x[dc_start : dc_start + dc_n])[0], dtype=np.float64)
                if bool(np.any(v_dc_cur[dc_built[1]] <= dc_built[2])) and bool(np.any(v_dc_cur[dc_built[1]] >= dc_built[3])):
                    dc_built_low = dc_sub._build_dc_ghost_branch_escape_state(
                        est_res.x[dc_start : dc_start + dc_n],
                        H_mat=H_dc_full,
                        col_offset=dc_start,
                        result_table=res_tbl,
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

        snap_fl = {
            _fk: _fe.snapshot_runtime_state()
            for _fk, _fe in self.fluid_estimators.items()
        }
        snap_me = (
            self._last_factor_snapshot,
            self._last_estimate_cholmod_factor,
            self._last_estimate_linear_factor,
            self._last_estimate_aat_runtime,
            self.multi_energy_estimate_result,
            self.multi_energy_observability_result,
            getattr(self, "_multi_energy_observability_cache", None),
        )
        accepted_gh = False
        self._in_me_ac_ghost_escape = True
        try:
            old_obj = float(est_res.objective)
            obj_drop_min = max(1.0e-5, 1.0e-6 * abs(old_obj))
            for cand_i, (ac_c, dc_c) in enumerate(candidates):
                if cand_i > 0:
                    for _fk, _st in snap_fl.items():
                        _fe = self.fluid_estimators.get(_fk)
                        if _fe is not None:
                            _fe.restore_runtime_state(_st)
                x_flip = np.asarray(est_res.x, dtype=np.float64).copy()
                if ac_c is not None:
                    x_flip[ac_start : ac_start + ac_n] = ac_c[0]
                if dc_c is not None:
                    x_flip[dc_start : dc_start + dc_n] = dc_c[0]
                try:
                    flip_res = self._estimate_multi_energy(
                        x0=x_flip,
                        measurement_rows=rows,
                        verbose=verbose,
                        final_diagnostics=final_diagnostics,
                        observability=est_res.observability,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=min(int(self.max_iter), 60),
                        _skip_terminal_alm=False,
                        _allow_bdr_inexact_stop=False,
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
                        _, v_ac_after = ac_sub._unpack_state(flip_res.x[ac_start : ac_start + ac_n])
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
                        v_dc_after = np.asarray(dc_sub._unpack_state(flip_res.x[dc_start : dc_start + dc_n])[0], dtype=np.float64)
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
                    if (strictly_better or iso_upper_equiv) and all_new_safe:
                        if flip_res.observability is None:
                            flip_res.observability = est_res.observability
                        accepted_gh = True
                        return flip_res
            return est_res
        finally:
            self._in_me_ac_ghost_escape = False
            if not accepted_gh:
                for _fk, _st in snap_fl.items():
                    _fe = self.fluid_estimators.get(_fk)
                    if _fe is not None:
                        _fe.restore_runtime_state(_st)
                _gh_sh_h = self._bdr_shared_aat_holder
                if _gh_sh_h is not None:
                    _gh_sh_s = _gh_sh_h.get("solver") if isinstance(_gh_sh_h, dict) else None
                    if _gh_sh_s is not None and hasattr(_gh_sh_s, "invalidate_cached_factor"):
                        _gh_sh_s.invalidate_cached_factor()
                    self._last_factor_snapshot = None
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_estimate_aat_runtime = None
                else:
                    (
                        self._last_factor_snapshot,
                        self._last_estimate_cholmod_factor,
                        self._last_estimate_linear_factor,
                        self._last_estimate_aat_runtime,
                    ) = snap_me[:4]
                self.multi_energy_estimate_result = snap_me[4]
                self.multi_energy_observability_result = snap_me[5]
                self._multi_energy_observability_cache = snap_me[6]

    def _coupling_row_alm_scales(self, x: np.ndarray, global_rows: np.ndarray) -> np.ndarray:
        """为跨能域 ENERGY_BALANCE 耦合行计算与物理能量/流量量纲对齐的 ALM 等式尺度。"""
        rows_g = np.asarray(global_rows, dtype=np.int64)
        scales = np.ones(rows_g.size, dtype=np.float64)
        if rows_g.size == 0:
            return scales
        plan_by_row = {
            int(p.measurement_row): p
            for p in getattr(self, "multi_energy_se_coupling_plans", ())
        }
        for i, gr in enumerate(rows_g.tolist()):
            plan = plan_by_row.get(int(gr))
            if plan is None:
                continue
            norm = max(float(getattr(plan, "normalization", 1.0)), 1.0e-12)
            if getattr(plan, "steam_electric", False):
                coeff = max(float(getattr(plan.coupling, "steam_electric_coeff", 1.0) or 1.0), 1.0e-6)
                p_scale = max(float(getattr(plan, "power_scale", 1.0)), 1.0)
                if getattr(plan.coupling, "control_type", "P") == "FLOW":
                    # 行残差为电功率 pu / norm，折算 kW 能量残差增益为 p_scale * coeff * norm
                    gain_kw = norm * p_scale * (coeff if getattr(plan.coupling, "steam_electric_direction", "E2S") == "E2S" else 1.0)
                    if plan.control_col >= 0 and plan.control_col < x.size:
                        ref_kw = max(abs(float(x[plan.control_col])) * p_scale, 1.0)
                    else:
                        _sp_kw = abs(float(getattr(plan, "dependent_setpoint", 0.0))) * p_scale
                        ref_kw = max(_sp_kw, p_scale, 1.0)
                    scales[i] = float(np.clip(ref_kw / max(gain_kw, 1.0), 1.0e-5, 1.0))
                else:
                    h_col = int(getattr(plan, "steam_enthalpy_col", -1))
                    h_val = float(x[h_col]) if (0 <= h_col < x.size) else (float(getattr(plan, "condensate_enthalpy", 0.0)) + 2500.0)
                    dh_kw = max((h_val - float(getattr(plan, "condensate_enthalpy", 0.0))) / 3.6, 1.0)
                    gain_kw = norm * dh_kw * (1.0 if getattr(plan.coupling, "steam_electric_direction", "E2S") == "E2S" else coeff)
                    ref_kw = max(abs(float(getattr(plan, "controlled_setpoint", 0.0))) * p_scale, 1.0)
                    scales[i] = float(np.clip(ref_kw / max(gain_kw, 1.0), 1.0e-5, 1.0))
            elif (
                getattr(plan, "gas_electric", False)
                or getattr(plan, "hydrogen_electric", False)
                or getattr(plan, "water_electric", False)
            ):
                if getattr(plan, "gas_electric", False):
                    dir_attr, coeff_attr = "gas_electric_direction", "gas_electric_coeff"
                elif getattr(plan, "hydrogen_electric", False):
                    dir_attr, coeff_attr = "hydrogen_electric_direction", "hydrogen_electric_coeff"
                else:
                    dir_attr, coeff_attr = "water_electric_direction", "water_electric_coeff"
                dir_c = str(getattr(plan.coupling, dir_attr, "") or "").upper()
                coeff_c = max(
                    float(getattr(plan.coupling, coeff_attr, 1.0) or 1.0),
                    1.0e-6,
                )
                p_scale = max(float(getattr(plan, "power_scale", 1.0)), 1.0)
                if getattr(plan.coupling, "control_type", "P") == "FLOW":
                    # FLOW 控制：残差 (P_dep - P_exp)/norm 始终处于电功率 pu 尺度，物理误差 dP_kW = r * norm * p_scale
                    gain_c = norm * p_scale
                    if plan.control_col >= 0 and plan.control_col < x.size:
                        ref_kw = max(abs(float(x[plan.control_col])) * p_scale, 1.0)
                    else:
                        _sp_kw = abs(float(getattr(plan, "dependent_setpoint", 0.0))) * p_scale
                        ref_kw = max(_sp_kw, p_scale, 1.0)
                    scales[i] = float(np.clip(ref_kw / max(gain_c, 1.0), 1.0e-5, 1.0))
                else:
                    # P 控制：从动量为流体流量 f，残差 r = (f_dep - f_exp) / norm
                    # G2E/H2E/W2E：dP_kW = r * norm * coeff_c；E2G/E2H/E2W：df = r * norm，ref_f = P_kW * coeff_c
                    if dir_c in ("G2E", "H2E", "W2E"):
                        ref_kw = max(abs(float(getattr(plan, "controlled_setpoint", 0.0))) * p_scale, 1.0)
                        scales[i] = float(np.clip(ref_kw / max(norm * coeff_c, 1.0), 1.0e-5, 1.0))
                    else:
                        ref_f = max(abs(float(getattr(plan, "controlled_setpoint", 0.0))) * p_scale * coeff_c, 1.0)
                        scales[i] = float(np.clip(ref_f / max(norm, 1.0), 1.0e-5, 1.0))
        return scales

    def _build_multi_energy_alm_callbacks(
        self,
        rows_arr: np.ndarray,
        *,
        v_cols: np.ndarray,
        a_cols: np.ndarray,
        v_lo: float,
        v_hi: float,
        a_lo: float,
        a_hi: float,
        sub_tbal_mask: Optional[np.ndarray],
        hyd_col_mask: Optional[np.ndarray],
        relative_potential_floor: float = 0.0,
    ):
        """构造多能全系统 ALM 投影共享的状态合法性、盒限裁剪、求值与块下三角去交叉雅可比回调。"""
        n_rows = int(rows_arr.size)

        s1_angle_wrap = (a_lo <= -np.pi + 1.0e-9) and (a_hi >= np.pi - 1.0e-9)

        def _valid_fn(c_vec: np.ndarray) -> bool:
            if not np.all(np.isfinite(c_vec)):
                return False
            if v_cols.size and (float(np.min(c_vec[v_cols])) < v_lo or float(np.max(c_vec[v_cols])) > v_hi):
                return False
            if a_cols.size and (not s1_angle_wrap) and (float(np.min(c_vec[a_cols])) < a_lo or float(np.max(c_vec[a_cols])) > a_hi):
                return False
            for fk_c, fest_c in self.fluid_estimators.items():
                sl_c = self.fluid_state_slices.get(fk_c)
                if sl_c is not None and fest_c.n_potential > 0:
                    if np.any(c_vec[sl_c][: fest_c.n_potential] < 1.0e-12):
                        return False
            return True

        def _clip_fn(x_base_m: np.ndarray, raw_m: np.ndarray) -> np.ndarray:
            out_m = self._apply_multi_energy_state_bounds(raw_m, restore_pipe_law=False)
            for fk_c, fest_c in self.fluid_estimators.items():
                sl_c = self.fluid_state_slices.get(fk_c)
                if sl_c is not None and fest_c.n_potential > 0:
                    if relative_potential_floor > 0.0:
                        p_floor = np.maximum(1.0e-12, relative_potential_floor * x_base_m[sl_c][: fest_c.n_potential])
                    else:
                        p_floor = 1.0e-12
                    out_m[sl_c][: fest_c.n_potential] = np.maximum(out_m[sl_c][: fest_c.n_potential], p_floor)
            return out_m

        def _eval_fn(cand_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ze_m = self._evaluate_multi_energy(cand_m)[rows_arr]
            r_m = np.empty(n_rows, dtype=np.float64)
            self._multi_energy_measurement_residual(ze_m, measurement_rows=rows_arr, out=r_m)
            return ze_m, r_m

        def _jac_fn(xv: np.ndarray):
            H_m = self._multi_energy_jacobian_sparse(xv)[rows_arr]
            if (
                sub_tbal_mask is not None
                and hyd_col_mask is not None
                and is_sparse_matrix(H_m)
                and H_m.nnz > 0
                and int(H_m.shape[0]) == sub_tbal_mask.size
                and int(H_m.shape[1]) == hyd_col_mask.size
            ):
                H_m_csr = H_m if getattr(H_m, "format", None) == "csr" else H_m.tocsr()
                r_ids_m = np.repeat(np.arange(int(H_m_csr.shape[0]), dtype=np.intp), np.diff(H_m_csr.indptr))
                cross_m = sub_tbal_mask[r_ids_m] & hyd_col_mask[H_m_csr.indices]
                if np.any(cross_m):
                    H_m = H_m_csr.copy()
                    H_m.data[cross_m] = 0.0
            return H_m

        return _valid_fn, _clip_fn, _eval_fn, _jac_fn
    def _apply_multi_energy_terminal_projection(
        self,
        res: EstimateResult,
        rows: np.ndarray,
        *,
        allow_robust_kkt_cert: bool = False,
    ) -> EstimateResult:
        """独立作用于多能已收敛解的守恒流形投影算子（同时闭合各流体流量平衡与电侧零注入，保持 converged 不丢失）。"""
        _saved_it_w = {
            fk_w: getattr(fest_w, "_cur_solve_iter", 99)
            for fk_w, fest_w in getattr(self, "fluid_estimators", {}).items()
        }
        _saved_snaps_w = {
            fk_w: fest_w.snapshot_runtime_state()
            for fk_w, fest_w in getattr(self, "fluid_estimators", {}).items()
            if hasattr(fest_w, "snapshot_runtime_state")
        }
        try:
            n_me_st = int(self.multi_energy_state_count)
            if res is None or res.x is None or res.x.size != n_me_st or not np.all(np.isfinite(res.x)):
                return res
            rows_arr = np.asarray(rows, dtype=np.int64)
            w_cur = np.asarray(self._multi_energy_weight[rows_arr], dtype=np.float64)
            tbl_slice = measurement_table_take(self._multi_energy_measurement_table, rows_arr)
            mt_s = np.asarray(tbl_slice.meas_type_code, dtype=np.int16)
            dt_s = np.asarray(tbl_slice.device_type_code, dtype=np.int16)
            val_s = np.asarray(tbl_slice.valid, dtype=bool)
            fl_zi = np.flatnonzero((mt_s == MEAS_TYPE_FLOW_BALANCE) & val_s & (w_cur > 100.0))
            el_zi = np.flatnonzero(
                val_s
                & (
                    (
                        np.isin(dt_s, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
                        & (w_cur >= 1.0e4)
                    )
                    | (
                        np.isin(dt_s, (DEVICE_TYPE_DCACConverter, DEVICE_TYPE_DCDCConverter))
                        & (mt_s == MEAS_TYPE_P_LOSS_BALANCE)
                        & (w_cur > 100.0)
                    )
                )
            )
            cpl_sl_p = getattr(self, "multi_energy_coupling_measurement_slice", slice(0, 0))
            cpl_zi = (
                np.flatnonzero(
                    val_s
                    & (rows_arr >= int(cpl_sl_p.start))
                    & (rows_arr < int(cpl_sl_p.stop))
                    & (w_cur > 100.0)
                )
                if int(cpl_sl_p.stop) > int(cpl_sl_p.start)
                else np.empty(0, dtype=np.int64)
            )
            if fl_zi.size == 0 and el_zi.size == 0 and cpl_zi.size == 0:
                res._alm_skipped = False
                return res

            row_f_scale = np.ones(rows_arr.size, dtype=np.float64)
            any_mixed_frozen = False
            saved_fluid_iters = {
                fk_p: getattr(fest_p, "_cur_solve_iter", 99)
                for fk_p, fest_p in self.fluid_estimators.items()
            }
            saved_fluid_snaps = {
                fk_p: fest_p.snapshot_runtime_state()
                for fk_p, fest_p in self.fluid_estimators.items()
                if fest_p._mixed_active()
            }
            for fk_p, fest_p in self.fluid_estimators.items():
                fest_p._cur_solve_iter = 99
                sl_p = self.fluid_state_slices.get(fk_p)
                ms_p = self.fluid_measurement_slices.get(fk_p)
                if sl_p is not None and fest_p._mixed_active():
                    fest_p._freeze_pipe_law_restore_mask(res.x[sl_p])
                    any_mixed_frozen = True
                if sl_p is not None and ms_p is not None:
                    _, fl_v, _ = fest_p._flow_state_arrays(res.x[sl_p], need_derivative=False)
                    f_dom = min(max(float(np.median(np.abs(fl_v))) if fl_v.size else 1.0, 1.0e-2), 10.0)
                    dom_m = (rows_arr >= ms_p.start) & (rows_arr < ms_p.stop)
                    row_f_scale[dom_m] = f_dom
            parts, scales = [], []
            if fl_zi.size > 0:
                parts.append(fl_zi)
                scales.append(row_f_scale[fl_zi])
            if el_zi.size > 0:
                parts.append(el_zi)
                scales.append(np.ones(el_zi.size, dtype=np.float64))
            if cpl_zi.size > 0:
                parts.append(cpl_zi)
                scales.append(self._coupling_row_alm_scales(res.x, rows_arr[cpl_zi]))
            eq_rows = np.concatenate(parts)
            eq_sc = np.concatenate(scales)

            me_scales = getattr(res, "_state_base_scales", None)
            if me_scales is None or np.asarray(me_scales).size != n_me_st:
                me_scales = np.ones(n_me_st, dtype=np.float64)
                for fk_s, fest_s in self.fluid_estimators.items():
                    sl_s = self.fluid_state_slices.get(fk_s)
                    if sl_s is not None:
                        me_scales[sl_s] = fest_s.state_base_scales()

            me_v_cols = np.asarray(getattr(self, "_multi_energy_voltage_cols", ()), dtype=np.int64)
            me_a_cols = np.asarray(getattr(self, "_multi_energy_angle_cols", ()), dtype=np.int64)
            v_lo, v_hi = float(self._effective_voltage_min()), float(self.voltage_max)
            a_lo, a_hi = float(self.angle_min_rad), float(self.angle_max_rad)

            # 冻结混合列式恢复掩码后必须按同一冻结模型重算基线 ze0，严禁复用旧掩码缓存导致 ALM 线搜索失配
            ze0 = (
                self._evaluate_multi_energy(res.x)[rows_arr]
                if (any_mixed_frozen or res.z_est is None or res.z_est.size != rows_arr.size)
                else res.z_est
            )
            r0 = np.empty(rows_arr.size, dtype=np.float64)
            self._multi_energy_measurement_residual(ze0, measurement_rows=rows_arr, out=r0)

            tbal_g_p = self._multi_energy_tbal_global_mask
            hyd_c_p = self._multi_energy_fluid_hyd_col_mask
            sub_tbal_p = (
                tbal_g_p[rows_arr]
                if (
                    tbal_g_p is not None
                    and hyd_c_p is not None
                    and tbal_g_p.size == self.multi_energy_measurement_count
                    and hyd_c_p.size == n_me_st
                    and bool(np.any(tbal_g_p[rows_arr]))
                    and bool(np.any(hyd_c_p))
                )
                else None
            )
            _valid_fn, _clip_fn, _eval_fn, _jac_term_p = self._build_multi_energy_alm_callbacks(
                rows_arr,
                v_cols=me_v_cols,
                a_cols=me_a_cols,
                v_lo=v_lo,
                v_hi=v_hi,
                a_lo=a_lo,
                a_hi=a_hi,
                sub_tbal_mask=sub_tbal_p,
                hyd_col_mask=hyd_c_p,
                relative_potential_floor=0.0,
            )

            _obj_entry_me_p = (
                float(res.objective)
                if (getattr(res, "objective", None) is not None and np.isfinite(float(res.objective)))
                else float(self._weighted_objective(w_cur, r0))
            )
            init_eq_err = float(np.max(np.abs(r0[eq_rows]) / np.maximum(eq_sc, 1.0e-12))) if eq_rows.size > 0 else 0.0
            if np.isfinite(init_eq_err) and init_eq_err <= 1.0e-6:
                x_p, ze_p, r_p, did_p, final_me_zi = res.x, ze0, r0, False, init_eq_err
            else:
                x_p, ze_p, r_p, did_p, final_me_zi = run_equilibrated_alm_manifold_projection(
                    res.x,
                    ze0,
                    r0,
                    w_cur,
                    eq_rows,
                    evaluate_fn=_eval_fn,
                    jacobian_fn=_jac_term_p,
                    eq_scales=eq_sc,
                    state_scales=me_scales,
                    clip_bounds_fn=_clip_fn,
                    valid_state_fn=_valid_fn,
                    tol_eq=1.0e-6,
                    gamma=5.0e3,
                    max_outer=6,
                    max_inner=4,
                )
                if did_p:
                    # 全局 ALM 微调水力流量后立即同步热力/比焓平衡重投影，防止冻结温度场与新流向脱节引发百倍热平衡撕裂；
                    # 若热力同步后总物理目标仍发生核爆，则放弃全局 ALM 步并交由下方自带热力同步与严格目标守卫的分域块投影安全闭合。
                    _obj_base_gp = min(_obj_entry_me_p, float(self._weighted_objective(w_cur, r0)))
                    _obj_hyd_gp = float(self._weighted_objective(w_cur, r_p))
                    _zi_hyd_gp = (
                        float(np.max(np.abs(r_p[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
                        if eq_rows.size
                        else float(final_me_zi)
                    )
                    for _fk_tg, _fest_tg in self.fluid_estimators.items():
                        _sl_tg = self.fluid_state_slices.get(_fk_tg)
                        _msl_tg = self.fluid_measurement_slices.get(_fk_tg)
                        if _sl_tg is not None and _msl_tg is not None and hasattr(_fest_tg, "reproject_thermal_balance_for_state"):
                            _m_len_tg = int(_msl_tg.stop - _msl_tg.start)
                            if _m_len_tg > 0:
                                _w_dom_tg = np.zeros(_m_len_tg, dtype=np.float64)
                                _z_dom_tg = np.asarray(self._multi_energy_z[_msl_tg], dtype=np.float64).copy()
                                _in_dom_tg = (rows_arr >= _msl_tg.start) & (rows_arr < _msl_tg.stop)
                                if np.any(_in_dom_tg):
                                    _w_dom_tg[rows_arr[_in_dom_tg] - _msl_tg.start] = w_cur[_in_dom_tg]
                                _x_th_tg = _fest_tg.reproject_thermal_balance_for_state(
                                    x_p[_sl_tg], z_in=_z_dom_tg, w_in=_w_dom_tg
                                )
                                if _x_th_tg is not None:
                                    _x_try_tg = x_p.copy()
                                    _x_try_tg[_sl_tg] = _x_th_tg
                                    _ze_try_tg, _r_try_tg = _eval_fn(_x_try_tg)
                                    _obj_try_tg = float(self._weighted_objective(w_cur, _r_try_tg))
                                    _zi_try_tg = (
                                        float(np.max(np.abs(_r_try_tg[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
                                        if eq_rows.size
                                        else _zi_hyd_gp
                                    )
                                    if (
                                        np.isfinite(_obj_try_tg)
                                        and np.isfinite(_zi_try_tg)
                                        and _obj_try_tg <= max(_obj_hyd_gp * 1.05 + 1.0, _obj_base_gp * 1.05 + 1.0)
                                        and _zi_try_tg <= max(_zi_hyd_gp * 1.05 + 1.0e-5, 1.0e-4)
                                    ):
                                        x_p, ze_p, r_p = _x_try_tg, _ze_try_tg, _r_try_tg
                                        _obj_hyd_gp = _obj_try_tg
                                        _zi_hyd_gp = _zi_try_tg
                                        final_me_zi = _zi_try_tg
                    _gp_exploded = (
                        (not np.isfinite(_obj_hyd_gp))
                        or (
                            np.isfinite(_obj_base_gp)
                            and _obj_hyd_gp > max(_obj_base_gp * 5.0 + 50.0, _obj_base_gp + 500.0)
                            and (init_eq_err <= 1.0e-2 or _obj_hyd_gp > _obj_base_gp * 20.0 + 1000.0)
                        )
                    )
                    if _gp_exploded:
                        x_p, ze_p, r_p, did_p, final_me_zi = res.x, ze0, r0, False, init_eq_err
            # 跨能域耦合感知块可分流形投影（Coupling-Aware Block-Separable Manifold Projection）：
            # 1) 电侧子块投影显式纳入所有触碰电侧状态列的跨能域耦合方程（如电制气/燃气轮机/电锅炉），在保持跨能域能量转换守恒的切空间上闭合 AC/DC 紧零注入；
            # 2) 各子块采用局部影响域单调接受准则（仅校验因当前切片更新而实际发生残差变化的等式约束不恶化），杜绝异能域既有卡墙残差连坐否决本域精确闭合。
            cur_x_blk = x_p if did_p else res.x
            cur_ze_blk = ze_p if did_p else ze0
            cur_r_blk = r_p if did_p else r0
            if el_zi.size > 0 and fl_zi.size > 0 and self.electric_state_slice.stop > self.electric_state_slice.start:
                el_err_cur = float(np.max(np.abs(cur_r_blk[el_zi])))
                if np.isfinite(el_err_cur) and el_err_cur > 1.0e-5:
                    el_sl_p = self.electric_state_slice
                    el_m_stop = int(self.electric_measurement_slice.stop)
                    el_mask_p = rows_arr < el_m_stop
                    H_el_chk = _jac_term_p(cur_x_blk)
                    if getattr(H_el_chk, "format", None) != "csr":
                        H_el_chk = H_el_chk.tocsr()
                    if H_el_chk.nnz > 0 and int(H_el_chk.shape[0]) == rows_arr.size:
                        r_id_e = np.repeat(np.arange(int(H_el_chk.shape[0]), dtype=np.intp), np.diff(H_el_chk.indptr))
                        m_el_nz = (H_el_chk.indices >= int(el_sl_p.start)) & (H_el_chk.indices < int(el_sl_p.stop)) & (np.abs(H_el_chk.data) > 0.0)
                        if np.any(m_el_nz):
                            el_mask_p[r_id_e[m_el_nz]] = True
                    el_mask_p[el_zi] = True
                    el_loc_rows = np.flatnonzero(el_mask_p)
                    el_zi_loc = np.searchsorted(el_loc_rows, el_zi)
                    el_g_rows = rows_arr[el_loc_rows]
                    x_el_buf = cur_x_blk.copy()
                    v_loc_cols = me_v_cols[(me_v_cols >= el_sl_p.start) & (me_v_cols < el_sl_p.stop)] - el_sl_p.start
                    a_loc_cols = me_a_cols[(me_a_cols >= el_sl_p.start) & (me_a_cols < el_sl_p.stop)] - el_sl_p.start

                    el_s1_wrap = (a_lo <= -np.pi + 1.0e-9) and (a_hi >= np.pi - 1.0e-9)

                    def _clip_el_sub(_xb_e: np.ndarray, raw_e: np.ndarray) -> np.ndarray:
                        out_e = raw_e.copy()
                        if v_loc_cols.size:
                            out_e[v_loc_cols] = np.clip(out_e[v_loc_cols], v_lo, v_hi)
                        if a_loc_cols.size:
                            if el_s1_wrap:
                                av_e = out_e[a_loc_cols]
                                over_e = np.isfinite(av_e) & ((av_e < -1.25 * np.pi) | (av_e > 1.25 * np.pi))
                                if np.any(over_e):
                                    av_e = av_e.copy()
                                    av_e[over_e] = np.remainder(av_e[over_e] + np.pi, 2.0 * np.pi) - np.pi
                                    out_e[a_loc_cols] = av_e
                            else:
                                out_e[a_loc_cols] = np.clip(out_e[a_loc_cols], a_lo, a_hi)
                        return out_e

                    def _valid_el_sub(cand_e: np.ndarray) -> bool:
                        if not np.all(np.isfinite(cand_e)):
                            return False
                        if v_loc_cols.size and (float(np.min(cand_e[v_loc_cols])) < v_lo or float(np.max(cand_e[v_loc_cols])) > v_hi):
                            return False
                        if a_loc_cols.size and (not el_s1_wrap) and (float(np.min(cand_e[a_loc_cols])) < a_lo or float(np.max(cand_e[a_loc_cols])) > a_hi):
                            return False
                        return True

                    def _eval_el_sub(cand_e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                        x_el_buf[el_sl_p] = cand_e
                        ze_e = self._evaluate_multi_energy(x_el_buf)[el_g_rows]
                        r_e = np.empty(el_g_rows.size, dtype=np.float64)
                        self._multi_energy_measurement_residual(ze_e, measurement_rows=el_g_rows, out=r_e)
                        return ze_e, r_e

                    def _jac_el_sub(cand_e: np.ndarray):
                        x_el_buf[el_sl_p] = cand_e
                        H_e = self._multi_energy_jacobian_sparse(x_el_buf)[el_g_rows]
                        H_e_csr = H_e if getattr(H_e, "format", None) == "csr" else H_e.tocsr()
                        return H_e_csr[:, el_sl_p].tocsr()

                    x_el_sub, _, _, did_el_p, fin_el_zi = run_equilibrated_alm_manifold_projection(
                        cur_x_blk[el_sl_p],
                        cur_ze_blk[el_loc_rows],
                        cur_r_blk[el_loc_rows],
                        w_cur[el_loc_rows],
                        el_zi_loc,
                        evaluate_fn=_eval_el_sub,
                        jacobian_fn=_jac_el_sub,
                        eq_scales=np.ones(el_zi.size, dtype=np.float64),
                        state_scales=me_scales[el_sl_p],
                        clip_bounds_fn=_clip_el_sub,
                        valid_state_fn=_valid_el_sub,
                        tol_eq=1.0e-6,
                        gamma=5.0e3,
                        max_outer=6,
                        max_inner=4,
                    )
                    if did_el_p and fin_el_zi < el_err_cur * 0.90:
                        x_el_p = cur_x_blk.copy()
                        x_el_p[el_sl_p] = x_el_sub
                        ze_el_p, r_el_p = _eval_fn(x_el_p)
                        fl_sc_chk = np.maximum(row_f_scale[fl_zi], 1.0e-12)
                        fl_before_v = np.abs(cur_r_blk[fl_zi]) / fl_sc_chk
                        fl_after_v = np.abs(r_el_p[fl_zi]) / fl_sc_chk
                        changed_fl = np.abs(fl_after_v - fl_before_v) > 1.0e-9
                        fl_ok = True
                        if np.any(changed_fl):
                            fl_ok = bool(
                                np.all(np.isfinite(fl_after_v[changed_fl]))
                                and float(np.max(fl_after_v[changed_fl])) <= max(float(np.max(fl_before_v[changed_fl])) * 1.05 + 1.0e-5, 1.0e-4)
                            )
                        if fl_ok and cpl_zi.size > 0:
                            cpl_sc_e = np.maximum(self._coupling_row_alm_scales(cur_x_blk, rows_arr[cpl_zi]), 1.0e-12)
                            cpl_before_e = np.abs(cur_r_blk[cpl_zi]) / cpl_sc_e
                            cpl_after_e = np.abs(r_el_p[cpl_zi]) / cpl_sc_e
                            changed_cpl_e = np.abs(cpl_after_e - cpl_before_e) > 1.0e-9
                            if np.any(changed_cpl_e):
                                fl_ok = bool(
                                    np.all(np.isfinite(cpl_after_e[changed_cpl_e]))
                                    and float(np.max(cpl_after_e[changed_cpl_e])) <= max(float(np.max(cpl_before_e[changed_cpl_e])) * 1.05 + 1.0e-5, 1.0e-4)
                                )
                        if fl_ok:
                            cur_x_blk, cur_ze_blk, cur_r_blk = x_el_p, ze_el_p, r_el_p
                            x_p, ze_p, r_p, did_p = x_el_p, ze_el_p, r_el_p, True
                            final_me_zi = float(np.max(np.abs(r_p[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
            # 逐流体子网水-热块下三角解耦流形投影：
            # 剥离异能域无关测量行与本域热力/比焓平衡行（T_BALANCE / ENTHALPY）对滤子的干扰，
            # 仅在该流体子域纯水力状态切片与纯水力（含关联耦合）测量子集上独立闭合紧流量守恒。
            if fl_zi.size > 0 and len(self.fluid_estimators) >= 1:
                for fk_b, fest_b in self.fluid_estimators.items():
                    ms_b = self.fluid_measurement_slices.get(fk_b)
                    sl_b = self.fluid_state_slices.get(fk_b)
                    if ms_b is None or sl_b is None:
                        continue
                    dom_fl_zi = fl_zi[(rows_arr[fl_zi] >= ms_b.start) & (rows_arr[fl_zi] < ms_b.stop)]
                    if dom_fl_zi.size == 0:
                        continue
                    # 大流量域 (f_dom > 1) 按绝对尺度 1.0 考核防止绝对残差漏过 1e-5，微流域 (f_dom < 1) 维持相对高精度
                    dom_sc = np.minimum(np.maximum(row_f_scale[dom_fl_zi], 1.0e-12), 1.0)
                    dom_err_cur = float(np.max(np.abs(cur_r_blk[dom_fl_zi]) / dom_sc))
                    if not np.isfinite(dom_err_cur) or dom_err_cur <= 1.0e-5:
                        continue
                    n_hyd_b = min(
                        int(getattr(fest_b, "base_supply_temperature", fest_b.n_potential)),
                        max(0, int(sl_b.stop - sl_b.start)),
                    )
                    if n_hyd_b <= 0:
                        continue
                    hyd_c0 = int(sl_b.start)
                    hyd_c1 = hyd_c0 + n_hyd_b
                    th_c1 = int(sl_b.stop)
                    H_blk_csr = _jac_term_p(cur_x_blk)
                    if getattr(H_blk_csr, "format", None) != "csr":
                        H_blk_csr = H_blk_csr.tocsr()
                    n_r_blk = int(H_blk_csr.shape[0])
                    touches_hyd = np.zeros(n_r_blk, dtype=bool)
                    touches_th = np.zeros(n_r_blk, dtype=bool)
                    if H_blk_csr.nnz > 0:
                        r_id_b = np.repeat(np.arange(n_r_blk, dtype=np.intp), np.diff(H_blk_csr.indptr))
                        c_id_b = H_blk_csr.indices
                        m_hyd_nz = (c_id_b >= hyd_c0) & (c_id_b < hyd_c1) & (np.abs(H_blk_csr.data) > 0.0)
                        if np.any(m_hyd_nz):
                            touches_hyd[r_id_b[m_hyd_nz]] = True
                        if th_c1 > hyd_c1:
                            m_th_nz = (c_id_b >= hyd_c1) & (c_id_b < th_c1) & (np.abs(H_blk_csr.data) > 0.0)
                            if np.any(m_th_nz):
                                touches_th[r_id_b[m_th_nz]] = True
                    loc_mask_b = touches_hyd & (~touches_th)
                    if sub_tbal_p is not None and sub_tbal_p.size == n_r_blk:
                        loc_mask_b &= ~sub_tbal_p
                    loc_mask_b[dom_fl_zi] = True
                    loc_rows_b = np.flatnonzero(loc_mask_b)
                    dom_zi_loc = np.searchsorted(loc_rows_b, dom_fl_zi)
                    hyd_sl_b = slice(hyd_c0, hyd_c1)
                    x_buf_b = cur_x_blk.copy()
                    lo_b, hi_b = fest_b.state_bounds()
                    hyd_lo_b = lo_b[:n_hyd_b].copy()
                    hyd_hi_b = hi_b[:n_hyd_b].copy()
                    if fest_b.n_potential > 0:
                        hyd_lo_b[: fest_b.n_potential] = np.maximum(hyd_lo_b[: fest_b.n_potential], 1.0e-12)
                    sub_global_rows_b = rows_arr[loc_rows_b]

                    def _clip_dom_hyd(_xb_d: np.ndarray, raw_d: np.ndarray) -> np.ndarray:
                        out_d = fest_b._apply_state_ties(np.clip(raw_d, hyd_lo_b, hyd_hi_b), restore_pipe_law=False)
                        if fest_b.n_potential > 0:
                            out_d[: fest_b.n_potential] = np.maximum(out_d[: fest_b.n_potential], 1.0e-12)
                        return out_d

                    def _eval_dom_hyd(cand_d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                        x_buf_b[hyd_sl_b] = cand_d
                        ze_d = self._evaluate_multi_energy(x_buf_b)[sub_global_rows_b]
                        r_d = np.empty(sub_global_rows_b.size, dtype=np.float64)
                        self._multi_energy_measurement_residual(ze_d, measurement_rows=sub_global_rows_b, out=r_d)
                        return ze_d, r_d

                    def _jac_dom_hyd(cand_d: np.ndarray):
                        x_buf_b[hyd_sl_b] = cand_d
                        H_d = self._multi_energy_jacobian_sparse(x_buf_b)[sub_global_rows_b]
                        H_d_csr = H_d if getattr(H_d, "format", None) == "csr" else H_d.tocsr()
                        return H_d_csr[:, hyd_sl_b].tocsr()

                    dom_hyd_scales = (
                        fest_b.alm_projection_state_scales(cur_x_blk[sl_b])[:n_hyd_b]
                        if hasattr(fest_b, "alm_projection_state_scales")
                        else me_scales[hyd_sl_b]
                    )
                    x_hyd_res, _, _, did_fl_p, fin_dom_zi = run_equilibrated_alm_manifold_projection(
                        cur_x_blk[hyd_sl_b],
                        cur_ze_blk[loc_rows_b],
                        cur_r_blk[loc_rows_b],
                        w_cur[loc_rows_b],
                        dom_zi_loc,
                        evaluate_fn=_eval_dom_hyd,
                        jacobian_fn=_jac_dom_hyd,
                        eq_scales=dom_sc,
                        state_scales=dom_hyd_scales,
                        clip_bounds_fn=_clip_dom_hyd,
                        tol_eq=1.0e-6,
                        gamma=5.0e3,
                        max_outer=6,
                        max_inner=4,
                    )
                    if did_fl_p and fin_dom_zi < dom_err_cur * 0.90:
                        x_fl_hyd = cur_x_blk.copy()
                        x_fl_hyd[hyd_sl_b] = x_hyd_res
                        x_fl_p = x_fl_hyd.copy()
                        _th_applied_b = False
                        if hasattr(fest_b, "reproject_thermal_balance_for_state"):
                            _m_len_b = int(ms_b.stop - ms_b.start)
                            if _m_len_b > 0:
                                _w_dom_b = np.zeros(_m_len_b, dtype=np.float64)
                                _z_dom_b = np.asarray(self._multi_energy_z[ms_b], dtype=np.float64).copy()
                                _in_b_m = (rows_arr >= ms_b.start) & (rows_arr < ms_b.stop)
                                if np.any(_in_b_m):
                                    _w_dom_b[rows_arr[_in_b_m] - ms_b.start] = w_cur[_in_b_m]
                                _x_th_b = fest_b.reproject_thermal_balance_for_state(
                                    x_fl_p[sl_b], z_in=_z_dom_b, w_in=_w_dom_b
                                )
                                if _x_th_b is not None:
                                    x_fl_p[sl_b] = _x_th_b
                                    _th_applied_b = True
                        _obj_b_before = float(self._weighted_objective(w_cur, cur_r_blk))
                        other_mask = ~np.isin(eq_rows, dom_fl_zi)

                        def _check_dom_proj_cand(x_cand_b: np.ndarray) -> Tuple[bool, np.ndarray, np.ndarray]:
                            ze_cb, r_cb = _eval_fn(x_cand_b)
                            obj_cb = float(self._weighted_objective(w_cur, r_cb))
                            ok_cb = bool(
                                np.isfinite(obj_cb)
                                and (
                                    (not np.isfinite(_obj_b_before))
                                    or obj_cb <= max(_obj_b_before * 3.0 + 25.0, _obj_b_before + 100.0)
                                    or (dom_err_cur > 5.0e-4 and obj_cb <= max(_obj_b_before * 10.0 + 200.0, _obj_b_before + 500.0))
                                )
                            )
                            if ok_cb and np.any(other_mask):
                                oth_rows = eq_rows[other_mask]
                                oth_sc = np.maximum(eq_sc[other_mask], 1.0e-12)
                                oth_before_v = np.abs(cur_r_blk[oth_rows]) / oth_sc
                                oth_after_v = np.abs(r_cb[oth_rows]) / oth_sc
                                changed_oth = np.abs(oth_after_v - oth_before_v) > 1.0e-9
                                if np.any(changed_oth):
                                    ok_cb = bool(
                                        np.all(np.isfinite(oth_after_v[changed_oth]))
                                        and float(np.max(oth_after_v[changed_oth])) <= max(float(np.max(oth_before_v[changed_oth])) * 1.05 + 1.0e-5, 1.0e-4)
                                    )
                            return ok_cb, ze_cb, r_cb

                        other_ok, ze_fl_p, r_fl_p = _check_dom_proj_cand(x_fl_p)
                        if (not other_ok) and _th_applied_b:
                            # 热力重投影破坏跨能域等式时，仅回退热力重投影、独立复核纯水力 ALM 投影
                            other_ok, ze_fl_p, r_fl_p = _check_dom_proj_cand(x_fl_hyd)
                            if other_ok:
                                x_fl_p = x_fl_hyd
                        if other_ok:
                            cur_x_blk, cur_ze_blk, cur_r_blk = x_fl_p, ze_fl_p, r_fl_p
                            x_p, ze_p, r_p, did_p = x_fl_p, ze_fl_p, r_fl_p, True
                            final_me_zi = float(np.max(np.abs(r_p[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
            # 跨能域耦合能量平衡终态微调收口：若前置分域水力/电侧子块投影轻微带动热网回水温度、流量或蒸汽比焓，
            # 导致专属耦合控制列上的 ENERGY_BALANCE 偏离 1e-6，则按耦合等式切空间一步精确闭合（仅接受不恶化电/流体守恒的更新）。
            if cpl_zi.size > 0:
                cpl_sc_post = self._coupling_row_alm_scales(cur_x_blk, rows_arr[cpl_zi])
                cpl_err_post = float(np.max(np.abs(cur_r_blk[cpl_zi]) / np.maximum(cpl_sc_post, 1.0e-12)))
                if np.isfinite(cpl_err_post) and cpl_err_post > 1.0e-6:
                    x_cpl_p = cur_x_blk.copy()
                    cpl_moved = False
                    H_cpl_chk = _jac_term_p(cur_x_blk)
                    if getattr(H_cpl_chk, "format", None) != "csc":
                        H_cpl_chk = H_cpl_chk.tocsc()
                    for idx_cl, cpl_loc in enumerate(cpl_zi.tolist()):
                        if abs(float(cur_r_blk[cpl_loc])) <= 1.0e-6 * max(float(cpl_sc_post[idx_cl]), 1.0e-12):
                            continue
                        g_row_c = int(rows_arr[cpl_loc])
                        for plan_c in getattr(self, "multi_energy_se_coupling_plans", ()):
                            if int(plan_c.measurement_row) != g_row_c or int(plan_c.control_col) < 0:
                                continue
                            cc = int(plan_c.control_col)
                            col_c = H_cpl_chk.getcol(cc)
                            h_diag_c = float(H_cpl_chk[cpl_loc, cc])
                            # 专属自由控制列（仅连接耦合方程与可选的极弱先验/派生表项，且不连接任何电/流体紧守恒行）一步精确闭合
                            touches_other_eq = bool(np.any(np.isin(col_c.indices, eq_rows[eq_rows != cpl_loc])))
                            if (not touches_other_eq) and abs(h_diag_c) > 1.0e-12:
                                dx_c = float(cur_r_blk[cpl_loc]) / h_diag_c
                                if np.isfinite(dx_c) and abs(dx_c) > 0.0:
                                    x_cpl_p[cc] += dx_c
                                    cpl_moved = True
                            break
                    if cpl_moved:
                        x_cpl_p = _clip_fn(cur_x_blk, x_cpl_p)
                        if _valid_fn(x_cpl_p):
                            ze_cpl_p, r_cpl_p = _eval_fn(x_cpl_p)
                            new_cpl_err = float(np.max(np.abs(r_cpl_p[cpl_zi]) / np.maximum(cpl_sc_post, 1.0e-12)))
                            non_cpl_ok = True
                            non_cpl_eq = np.setdiff1d(eq_rows, cpl_zi)
                            if non_cpl_eq.size > 0:
                                nc_sc = np.maximum(row_f_scale[non_cpl_eq], 1.0e-12)
                                nc_before = np.abs(cur_r_blk[non_cpl_eq]) / nc_sc
                                nc_after = np.abs(r_cpl_p[non_cpl_eq]) / nc_sc
                                nc_chg = np.abs(nc_after - nc_before) > 1.0e-9
                                if np.any(nc_chg):
                                    non_cpl_ok = bool(
                                        np.all(np.isfinite(nc_after[nc_chg]))
                                        and float(np.max(nc_after[nc_chg])) <= max(float(np.max(nc_before[nc_chg])) * 1.05 + 1.0e-5, 1.0e-4)
                                    )
                            if non_cpl_ok and np.isfinite(new_cpl_err) and new_cpl_err < cpl_err_post:
                                cur_x_blk, cur_ze_blk, cur_r_blk = x_cpl_p, ze_cpl_p, r_cpl_p
                                x_p, ze_p, r_p, did_p = x_cpl_p, ze_cpl_p, r_cpl_p, True
                                final_me_zi = float(np.max(np.abs(r_p[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
            res._alm_skipped = False
            if not did_p:
                for fk_rs, snap_rs in saved_fluid_snaps.items():
                    fest_rs = self.fluid_estimators.get(fk_rs)
                    if fest_rs is not None:
                        fest_rs.restore_runtime_state(snap_rs)
            if did_p:
                _obj_init_me_p = float(self._weighted_objective(w_cur, r0))
                _pre_rf_obj_p = float(self._weighted_objective(w_cur, r_p))
                _pre_rf_zi_p = (
                    float(np.max(np.abs(r_p[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
                    if eq_rows.size
                    else 0.0
                )
                _pre_rf_snaps_p = {
                    fk_fp: fest_fp.snapshot_runtime_state()
                    for fk_fp, fest_fp in self.fluid_estimators.items()
                    if fest_fp._mixed_active() and hasattr(fest_fp, "snapshot_runtime_state")
                }
                mask_changed_me = False
                for fk_fp, fest_fp in self.fluid_estimators.items():
                    sl_fp = self.fluid_state_slices.get(fk_fp)
                    if sl_fp is not None and fest_fp._mixed_active():
                        if fest_fp._freeze_pipe_law_restore_mask(x_p[sl_fp], preserve_existing=False):
                            mask_changed_me = True
                if mask_changed_me:
                    ze_rf_p, r_rf_p = _eval_fn(x_p)
                    _rf_obj_p = float(self._weighted_objective(w_cur, r_rf_p))
                    _rf_zi_p = (
                        float(np.max(np.abs(r_rf_p[eq_rows]) / np.maximum(eq_sc, 1.0e-12)))
                        if eq_rows.size
                        else 0.0
                    )
                    if (
                        np.isfinite(_rf_obj_p)
                        and np.isfinite(_rf_zi_p)
                        and _rf_obj_p <= max(_pre_rf_obj_p * 2.0 + 10.0, _pre_rf_obj_p + 50.0)
                        and _rf_zi_p <= max(_pre_rf_zi_p * 2.0 + 1.0e-5, 1.0e-4)
                    ):
                        ze_p, r_p = ze_rf_p, r_rf_p
                        final_me_zi = _rf_zi_p
                        _pre_rf_obj_p = _rf_obj_p
                    else:
                        # 重冻掩码翻转导致跳崖撕裂（如热网高刚度支路瞬间切换经典平方根流量）：回滚至投影闭合时的冻结掩码
                        for fk_fp, snap_fp in _pre_rf_snaps_p.items():
                            fest_fp = self.fluid_estimators.get(fk_fp)
                            if fest_fp is not None:
                                fest_fp.restore_runtime_state(snap_fp)
                # 总出口无条件防爆守卫：严禁终端投影以压降微小流平衡误差为名，将已收敛低目标解（含热平衡/比焓）放大核爆覆写回主结果
                _obj_ref_me_p = min(_obj_entry_me_p, _obj_init_me_p) if np.isfinite(_obj_entry_me_p) else _obj_init_me_p
                if (
                    (not np.isfinite(_pre_rf_obj_p))
                    or (
                        np.isfinite(_obj_ref_me_p)
                        and _pre_rf_obj_p > max(_obj_ref_me_p * 5.0 + 100.0, _obj_ref_me_p + 500.0)
                        and (init_eq_err <= 1.0e-2 or _pre_rf_obj_p > _obj_ref_me_p * 20.0 + 1000.0)
                    )
                ):
                    for fk_rs, snap_rs in saved_fluid_snaps.items():
                        fest_rs = self.fluid_estimators.get(fk_rs)
                        if fest_rs is not None:
                            fest_rs.restore_runtime_state(snap_rs)
                    did_p = False
                    final_me_zi = init_eq_err
            if not did_p:
                final_me_zi = init_eq_err
            if did_p:
                res.x = x_p
                res.z_est = ze_p
                res.residual = r_p
                res.objective = float(self._weighted_objective(w_cur, r_p))
                res.residual_inf = float(np.linalg.norm(r_p, np.inf)) if r_p.size else 0.0
                res.H = self._multi_energy_jacobian_sparse(x_p)[rows_arr]
                res.gain = None
                refreshed_me_fac = None
                rt_me = self._last_estimate_aat_runtime
                if isinstance(rt_me, tuple) and len(rt_me) == 2 and rt_me[0] is not None and res.H is not None:
                    try:
                        H_csr_p = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                        H_pu_p = H_csr_p.copy()
                        if H_pu_p.nnz > 0:
                            H_pu_p.data = H_csr_p.data * me_scales[H_csr_p.indices]
                        w_fac_p = w_cur.copy()
                        if eq_rows.size > 0:
                            h_sq_p = np.maximum(sparse_row_sq_sum(H_pu_p), 1.0e-12)
                            non_eq_f = np.ones(rows_arr.size, dtype=bool)
                            non_eq_f[eq_rows] = False
                            re_e_p = w_fac_p[non_eq_f] * h_sq_p[non_eq_f]
                            re_v_p = re_e_p[np.isfinite(re_e_p) & (re_e_p > 1.0e-12) & (re_e_p < 1.0e13)]
                            ref_e_p = max(float(np.percentile(re_v_p, 85)), 100.0) if re_v_p.size else 100.0
                            cap_e_p = min(max(1.0e6 * ref_e_p, 1.0e8), 2.5e10)
                            w_fac_p[eq_rows] = np.minimum(w_fac_p[eq_rows], np.maximum(1.0, cap_e_p / h_sq_p[eq_rows]))
                        w_fac_capped_me = bool(
                            eq_rows.size > 0 and np.any(w_fac_p[eq_rows] < 0.99 * w_cur[eq_rows])
                        )
                        sqrt_w_p = np.sqrt(np.maximum(w_fac_p, 0.0))
                        A_csr_p = H_pu_p.T.tocsr(copy=True)
                        if A_csr_p.nnz > 0:
                            A_csr_p.data *= sqrt_w_p[A_csr_p.indices]
                        if rt_me[0].refresh_unregularized_factor(A_csr_p.tocsc()):
                            refreshed_me_fac = rt_me[0].last_cholmod_factor
                            if refreshed_me_fac is None:
                                refreshed_me_fac = rt_me[0].last_linear_factor
                    except Exception:
                        refreshed_me_fac = None
                        w_fac_capped_me = False
                else:
                    w_fac_capped_me = False
                self._last_estimate_cholmod_factor = (
                    (obj_id_key(res.H), refreshed_me_fac)
                    if (refreshed_me_fac is not None and not w_fac_capped_me)
                    else None
                )
                self._last_estimate_linear_factor = (
                    (obj_id_key(res), refreshed_me_fac)
                    if (refreshed_me_fac is not None and not w_fac_capped_me)
                    else None
                )
                # 原地更新 res.x / residual / H 后必须失效绑定旧 id(res) 的阈值、杠杆、临界掩码、解耦热力与割线缓存，防止下游命中投影前脏缓存
                for _cache_attr in (
                    "_last_adaptive_bad_threshold",
                    "_last_adaptive_bad_groups",
                    "_last_leverage_cache",
                    "_last_me_critical_mask",
                    "_last_decoupled_thermal_bad_rows",
                ):
                    _c_val = getattr(self, _cache_attr, None)
                    if isinstance(_c_val, tuple) and len(_c_val) >= 1 and _c_val[0] == id(res):
                        setattr(self, _cache_attr, None)
                _sec_c = self._last_me_bdr_secant_cache
                if isinstance(_sec_c, tuple) and len(_sec_c) >= 1 and _sec_c[0] == id(res):
                    self._last_me_bdr_secant_cache = None
                self._last_factor_snapshot = (
                    make_factor_snapshot(
                        res.H,
                        rt_me[0] if (isinstance(rt_me, tuple) and len(rt_me) == 2) else None,
                        refreshed_me_fac,
                        is_unscaled_undamped=(not w_fac_capped_me),
                    )
                    if (res.H is not None and refreshed_me_fac is not None)
                    else None
                )
                self.multi_energy_estimate_result = res
            if (
                (not res.converged)
                and int(self.max_iter) >= 5
                and np.isfinite(final_me_zi)
                and final_me_zi <= 2.0e-3
                and _valid_fn(res.x)
            ):
                H_chk_m = res.H if res.H is not None else self._multi_energy_jacobian_sparse(res.x)[rows_arr]
                r_chk_m = res.residual if (res.residual is not None and res.residual.size == rows_arr.size) else r0
                if H_chk_m is not None and int(H_chk_m.shape[0]) == rows_arr.size and int(H_chk_m.shape[1]) == n_me_st:
                    H_csr_m = H_chk_m if getattr(H_chk_m, "format", None) == "csr" else H_chk_m.tocsr()
                    sc_m = np.maximum(np.asarray(me_scales, dtype=np.float64), 1.0e-9)
                    w_kkt_m = w_cur.copy()
                    if allow_robust_kkt_cert:
                        non_eq_m = np.ones(rows_arr.size, dtype=bool)
                        non_eq_m[eq_rows] = False
                        cand_k_m = non_eq_m & np.isfinite(w_kkt_m) & (w_kkt_m > 0.0) & (w_kkt_m <= 1.0e7) & np.isfinite(r_chk_m)
                        if int(np.count_nonzero(cand_k_m)) >= 12:
                            hw_k = cand_k_m & (w_kkt_m > 0.5)
                            st_k = hw_k if int(np.count_nonzero(hw_k)) >= max(12, int(0.25 * np.count_nonzero(cand_k_m))) else cand_k_m
                            u_k = np.sqrt(w_kkt_m[cand_k_m]) * np.abs(r_chk_m[cand_k_m])
                            bg_k = max(1.0, robust_half_normal_scale(np.sqrt(w_kkt_m[st_k]) * np.abs(r_chk_m[st_k])))
                            c_k = 2.8 * bg_k
                            out_k = u_k > c_k
                            if np.any(out_k):
                                idx_k = np.flatnonzero(cand_k_m)[out_k]
                                w_kkt_m[idx_k] *= np.maximum(1.0 / (1.0 + (u_k[out_k] / np.maximum(c_k, 1.0e-12)) ** 2), 1.0e-4)
                    # 若含热力/蒸汽温度或比焓列且存在迎风跨零停滞残余梯度，在水力冻结态执行 2 步纯线性热力子空间精确消元
                    th_free_m = np.zeros(n_me_st, dtype=bool)
                    for fk_t, fest_t in self.fluid_estimators.items():
                        sl_t = self.fluid_state_slices.get(fk_t)
                        n_hyd_t = int(getattr(fest_t, "base_temperature", fest_t.state_count))
                        if sl_t is not None and fest_t.state_count > n_hyd_t:
                            th_free_m[sl_t.start + n_hyd_t : sl_t.stop] = True
                    if np.any(th_free_m):
                        th_cols = np.flatnonzero(th_free_m)
                        for _th_it in range(2):
                            H_th = H_csr_m[:, th_cols].tocsc()
                            if H_th.nnz == 0:
                                break
                            sc_th = sc_m[th_cols]
                            H_th_pu = H_th.copy()
                            H_th_pu.data *= np.repeat(sc_th, np.diff(H_th_pu.indptr))
                            rhs_th = np.asarray(H_th_pu.T @ (w_kkt_m * r_chk_m), dtype=np.float64).ravel()
                            dg_th = sparse_col_sq_sum(H_th_pu, w_kkt_m)
                            if float(np.max(np.abs(rhs_th) / np.maximum(dg_th, 1.0))) <= 1.0e-5:
                                break
                            G_th = (H_th_pu.T @ H_th_pu.multiply(w_kkt_m[:, None])).tocsc()
                            G_th = G_th + diags(np.maximum(1.0e-8 * dg_th, 1.0e-10), format="csc")
                            try:
                                du_th, _ = NormalEquationSolver(assume_fixed_pattern=False).solve(G_th, rhs_th, return_factor_diag=False)
                                if du_th is not None and du_th.size == th_cols.size and np.all(np.isfinite(du_th)):
                                    base_th_obj = float(np.dot(w_kkt_m, r_chk_m * r_chk_m))
                                    th_acc = False
                                    for a_th in (1.0, 0.5, 0.25, 0.1):
                                        cand_th = res.x.copy()
                                        cand_th[th_cols] += a_th * du_th * sc_th
                                        cand_th = _clip_fn(res.x, cand_th)
                                        if not _valid_fn(cand_th):
                                            continue
                                        ze_th, r_th = _eval_fn(cand_th)
                                        eq_sc_safe = np.maximum(eq_sc, 1.0e-12) if eq_rows.size > 0 else np.empty(0, dtype=np.float64)
                                        eq_th_max = (
                                            float(np.max(np.abs(r_th[eq_rows]) / eq_sc_safe))
                                            if eq_rows.size > 0
                                            else 0.0
                                        )
                                        eq_cur_max = (
                                            float(np.max(np.abs(r_chk_m[eq_rows]) / eq_sc_safe))
                                            if eq_rows.size > 0
                                            else 0.0
                                        )
                                        eq_th_ok = eq_rows.size == 0 or eq_th_max <= max(2.0e-3, eq_cur_max * 1.05)
                                        if eq_th_ok and float(np.dot(w_kkt_m, r_th * r_th)) < base_th_obj:
                                            res.x = cand_th
                                            res.z_est = ze_th
                                            res.residual = r_th
                                            res.objective = float(self._weighted_objective(w_cur, r_th))
                                            res.residual_inf = float(np.linalg.norm(r_th, np.inf)) if r_th.size else 0.0
                                            res.H = self._multi_energy_jacobian_sparse(cand_th)[rows_arr]
                                            res.gain = None
                                            res._factor_deferred = True
                                            if eq_rows.size > 0:
                                                final_me_zi = eq_th_max
                                            # 热力子空间消元原地更新了 res.x / res.H，必须同步失效所有绑定旧 id(res) 的因子、阈值、杠杆与割线缓存
                                            self._last_estimate_cholmod_factor = None
                                            self._last_estimate_linear_factor = None
                                            self._last_factor_snapshot = None
                                            self._last_estimate_aat_runtime = None
                                            for _th_ca in (
                                                "_last_adaptive_bad_threshold",
                                                "_last_adaptive_bad_groups",
                                                "_last_leverage_cache",
                                                "_last_me_critical_mask",
                                                "_last_me_bdr_secant_cache",
                                                "_last_decoupled_thermal_bad_rows",
                                            ):
                                                _th_cv = getattr(self, _th_ca, None)
                                                if isinstance(_th_cv, tuple) and len(_th_cv) >= 1 and _th_cv[0] == id(res):
                                                    setattr(self, _th_ca, None)
                                            H_csr_m = res.H if getattr(res.H, "format", None) == "csr" else res.H.tocsr()
                                            r_chk_m = r_th
                                            th_acc = True
                                            break
                                    if th_acc:
                                        continue
                            except Exception as _sup_exc:
                                warn_suppressed_exception("多能热力子空间 KKT 修正试探", _sup_exc)
                            break
                    H_pu_m = H_csr_m.copy()
                    if H_pu_m.nnz > 0:
                        H_pu_m.data = H_csr_m.data * sc_m[H_csr_m.indices]
                    # 计算带等式约束流形上的真实拉格朗日 KKT 残差 g_L = H_neq^T W_neq r_neq + H_eq^T lambda*：
                    # 将高权 PIPE_LAW 管道本构行一并纳入等式流形集合，杜绝 1e6~1e8 本构权重撑爆 diag_pu_m 导致切空间 KKT 虚小；
                    # 求解稀疏正定正规对偶系统 (H_eq H_eq^T + delta * I) lambda* = -H_eq g_neq，消除 5,000 行截断以支撑十万维全能域流形认证
                    law_kkt_rows_m = np.flatnonzero(((mt_s == MEAS_TYPE_PIPE_LAW) | (mt_s == MEAS_TYPE_REG_LAW)) & val_s & (w_cur > 100.0))
                    kkt_eq_rows_m = (
                        np.unique(np.concatenate((eq_rows, law_kkt_rows_m)).astype(np.int64))
                        if law_kkt_rows_m.size > 0
                        else eq_rows
                    )
                    w_neq_m = w_kkt_m.copy()
                    w_neq_m[kkt_eq_rows_m] = 0.0
                    rhs_pu_m = np.asarray(H_pu_m.T @ (w_neq_m * r_chk_m), dtype=np.float64).ravel()
                    if kkt_eq_rows_m.size > 0:
                        try:
                            H_eq_pu = H_pu_m[kkt_eq_rows_m].tocsr()
                            if H_eq_pu.nnz > 0:
                                rhs_eq_dual = -np.asarray(H_eq_pu @ rhs_pu_m, dtype=np.float64).ravel()
                                G_dual = (H_eq_pu @ H_eq_pu.T).tocsc()
                                reg_dual = np.maximum(1.0e-9 * np.asarray(G_dual.diagonal(), dtype=np.float64), 1.0e-10)
                                G_dual = G_dual + diags(reg_dual, format="csc")
                                lam_star, _ = NormalEquationSolver(assume_fixed_pattern=False).solve(
                                    G_dual, rhs_eq_dual, return_factor_diag=False
                                )
                                if lam_star is not None and lam_star.size == kkt_eq_rows_m.size and np.all(np.isfinite(lam_star)):
                                    rhs_pu_m = rhs_pu_m + np.asarray(H_eq_pu.T @ lam_star, dtype=np.float64).ravel()
                        except Exception:
                            pass
                    # 切空间 KKT 分子与分母严格同口径采用非等式权重 w_neq_m，杜绝硬等式权重 1e6~1e8 人为压小 KKT 梯度比误翻收敛
                    diag_pu_m = sparse_col_sq_sum(H_pu_m, w_neq_m)
                    if me_v_cols.size:
                        vp_m = res.x[me_v_cols]
                        v_pin_m = me_v_cols[((vp_m <= v_lo + 1.0e-4) & (rhs_pu_m[me_v_cols] < 0.0)) | ((vp_m >= v_hi - 1.0e-4) & (rhs_pu_m[me_v_cols] > 0.0))]
                        if v_pin_m.size:
                            rhs_pu_m[v_pin_m] = 0.0
                    if me_a_cols.size:
                        ap_m = res.x[me_a_cols]
                        a_pin_m = me_a_cols[((ap_m <= a_lo + 1.0e-4) & (rhs_pu_m[me_a_cols] < 0.0)) | ((ap_m >= a_hi - 1.0e-4) & (rhs_pu_m[me_a_cols] > 0.0))]
                        if a_pin_m.size:
                            rhs_pu_m[a_pin_m] = 0.0
                    cpl_t_k = getattr(self, "_multi_energy_coupling_temp_cols", np.empty(0, dtype=np.int64))
                    if cpl_t_k.size:
                        ct_lo_k, ct_hi_k = self._multi_energy_coupling_temp_bounds
                        ct_v_k = res.x[cpl_t_k]
                        ct_tol_k = 1.0e-4 * sc_m[cpl_t_k]
                        ct_pin_k = cpl_t_k[((ct_v_k <= float(ct_lo_k) + ct_tol_k) & (rhs_pu_m[cpl_t_k] < 0.0)) | ((ct_v_k >= float(ct_hi_k) - ct_tol_k) & (rhs_pu_m[cpl_t_k] > 0.0))]
                        if ct_pin_k.size:
                            rhs_pu_m[ct_pin_k] = 0.0
                    for fk_k, fest_k in self.fluid_estimators.items():
                        sl_k = self.fluid_state_slices.get(fk_k)
                        b_fn_k = getattr(fest_k, "state_bounds", None)
                        if sl_k is not None and callable(b_fn_k):
                            lo_k, hi_k = b_fn_k()
                            if lo_k.size == (sl_k.stop - sl_k.start):
                                lo_eff_k = lo_k.copy()
                                if fest_k.n_potential > 0:
                                    lo_eff_k[: fest_k.n_potential] = np.maximum(lo_eff_k[: fest_k.n_potential], 1.0e-12)
                                xf_k = res.x[sl_k]
                                tol_k = 1.0e-4 * sc_m[sl_k]
                                f_pin_k = ((xf_k <= lo_eff_k + tol_k) & (rhs_pu_m[sl_k] < 0.0)) | ((xf_k >= hi_k - tol_k) & (rhs_pu_m[sl_k] > 0.0))
                                if np.any(f_pin_k):
                                    rhs_pu_m[sl_k][f_pin_k] = 0.0
                    kkt_me_sc = float(np.max(np.abs(rhs_pu_m) / np.maximum(diag_pu_m, 1.0))) if rhs_pu_m.size else 0.0
                    pipe_law_kkt_ok_m = (
                        law_kkt_rows_m.size == 0
                        or float(np.max(np.sqrt(np.maximum(w_cur[law_kkt_rows_m], 0.0)) * np.abs(r_chk_m[law_kkt_rows_m]))) <= 5.0
                    )
                    obs_me_kkt = getattr(res, "observability", None)
                    if pipe_law_kkt_ok_m and kkt_me_sc <= max(5.0e-4, 500.0 * float(self.tol)) and (obs_me_kkt is None or bool(obs_me_kkt.observable)):
                        res.converged = True
                        res.max_correction = min(float(res.max_correction), kkt_me_sc)
                        res.stall_accepted = True  # 终端 KKT 驻点认证接受（非修正量严格判据）
                        self.multi_energy_estimate_result = res
            for fk_p, old_it_p in saved_fluid_iters.items():
                fest_p = self.fluid_estimators.get(fk_p)
                if fest_p is not None:
                    fest_p._cur_solve_iter = old_it_p
            return res
        except BaseException:
            for fk_w, snap_w in _saved_snaps_w.items():
                fest_w = self.fluid_estimators.get(fk_w)
                if fest_w is not None and hasattr(fest_w, "restore_runtime_state"):
                    fest_w.restore_runtime_state(snap_w)
            raise
        finally:
            for fk_w, old_it_w in _saved_it_w.items():
                fest_w = self.fluid_estimators.get(fk_w)
                if fest_w is not None:
                    fest_w._cur_solve_iter = old_it_w

    @staticmethod
    def _local_observability_result(
        H,
        state_count: int,
        measurement_count: int,
        *,
        weights: Optional[np.ndarray] = None,
        col_scales: Optional[np.ndarray] = None,
    ) -> ObservabilityResult:
        if state_count == 0:
            return ObservabilityResult(True, 0, 0, measurement_count, 0, np.asarray([]), [])
        H_eval = H
        if is_sparse_matrix(H_eval) and H_eval.nnz > 0:
            H_csr = H_eval if getattr(H_eval, "format", None) == "csr" else H_eval.tocsr()
            # 严格保秩的 Ruiz 行-列双边 L2 均衡（rank(D_r H D_c) ≡ rank(H)）：
            # 先滤除权重 <= 0 的失效行，再做 2 轮行/列单位范数均衡，同时消除 PIPE_LAW 预除 1e4 与 1e-4 弱伪量测
            # 引起的 1e12 量级尺差扭曲，且绝不掩盖真实全零列或结构缺秩。
            H_eq = H_csr.copy()
            if weights is not None and int(np.asarray(weights).size) == int(H_eq.shape[0]):
                w_arr = np.asarray(weights, dtype=np.float64)
                zero_w_rows = (~np.isfinite(w_arr)) | (w_arr <= 0.0)
                if bool(np.any(zero_w_rows)):
                    r_ids_z = np.repeat(np.arange(int(H_eq.shape[0]), dtype=np.intp), np.diff(H_eq.indptr))
                    H_eq.data[zero_w_rows[r_ids_z]] = 0.0
                    H_eq.eliminate_zeros()
            if H_eq.nnz > 0:
                H_eq.sum_duplicates()
                H_eq.eliminate_zeros()
            if H_eq.nnz > 0:
                n_r_eq, n_c_eq = int(H_eq.shape[0]), int(H_eq.shape[1])
                r_ids_eq = np.repeat(np.arange(n_r_eq, dtype=np.intp), np.diff(H_eq.indptr))
                for _ in range(2):
                    # 缩放 L2 范数防 >=1e155 平方上溢为 inf 后清零失秩
                    abs_d = np.abs(H_eq.data)
                    r_max = np.zeros(n_r_eq, dtype=np.float64)
                    np.maximum.at(r_max, r_ids_eq, abs_d)
                    r_scale = np.where(r_max > 0.0, r_max, 1.0)
                    r_u = abs_d / r_scale[r_ids_eq]
                    r_norm = r_scale * np.sqrt(np.bincount(r_ids_eq, weights=r_u * r_u, minlength=n_r_eq))
                    r_inv = np.where((r_max > 0.0) & np.isfinite(r_norm) & (r_norm > 0.0), 1.0 / np.maximum(r_norm, 1.0e-300), 0.0)
                    H_eq.data *= r_inv[r_ids_eq]
                    abs_d2 = np.abs(H_eq.data)
                    c_max = np.zeros(n_c_eq, dtype=np.float64)
                    np.maximum.at(c_max, H_eq.indices, abs_d2)
                    c_scale = np.where(c_max > 0.0, c_max, 1.0)
                    c_u = abs_d2 / c_scale[H_eq.indices]
                    c_norm = c_scale * np.sqrt(np.bincount(H_eq.indices, weights=c_u * c_u, minlength=n_c_eq))
                    c_inv = np.where((c_max > 0.0) & np.isfinite(c_norm) & (c_norm > 0.0), 1.0 / np.maximum(c_norm, 1.0e-300), 0.0)
                    H_eq.data *= c_inv[H_eq.indices]
                H_eval = H_eq
        rank, deficiency, singular_values, weak_states = observability_rank_details(H_eval, state_count)
        return ObservabilityResult(
            rank == state_count,
            rank,
            state_count,
            measurement_count,
            max(0, deficiency),
            singular_values,
            weak_states,
            numeric_deficiency=max(0, deficiency),
        )

    def _multi_energy_local_result(
        self,
        global_result: EstimateResult,
        measurement_slice: slice,
        state_slice: slice,
        measurement_table: MeasurementTable,
    ) -> EstimateResult:
        selected_rows = np.asarray(
            getattr(
                global_result,
                "multi_energy_rows",
                np.arange(self.multi_energy_measurement_count, dtype=np.int64),
            ),
            dtype=np.int64,
        )
        selected_positions = np.flatnonzero(
            (selected_rows >= measurement_slice.start)
            & (selected_rows < measurement_slice.stop)
        )
        local_rows = selected_rows[selected_positions] - measurement_slice.start
        local_table = measurement_table_take(measurement_table, local_rows)
        # 继承全局结果表中实际生效的权重、量测值与有效状态，避免局部 gain/objective 沿用 BDR 前旧表
        g_tbl = getattr(global_result, "measurement_table", None)
        if g_tbl is not None and int(g_tbl.idx.size) == int(selected_rows.size):
            if int(g_tbl.weight.size) == int(selected_rows.size):
                local_table.weight = np.asarray(g_tbl.weight[selected_positions], dtype=np.float64).copy()
            if int(g_tbl.value.size) == int(selected_rows.size):
                local_table.value = np.asarray(g_tbl.value[selected_positions], dtype=np.float64).copy()
            if int(g_tbl.valid.size) == int(selected_rows.size):
                local_table.valid = np.asarray(g_tbl.valid[selected_positions], dtype=bool).copy()
            g_st = getattr(g_tbl, "status_code", None)
            if g_st is not None and int(np.asarray(g_st).size) == int(selected_rows.size):
                local_table.status_code = np.asarray(g_st[selected_positions], dtype=np.int16).copy()
        weights = np.asarray(local_table.weight, dtype=np.float64)
        state_len = int(state_slice.stop - state_slice.start)
        if global_result.H is not None:
            H = global_result.H[selected_positions, state_slice].tocsr()
        else:
            H = csr_matrix((int(selected_positions.size), state_len), dtype=np.float64)
        if global_result.H is not None and state_len <= 5000:
            gain, _rhs = build_normal_equations(
                H,
                global_result.residual[selected_positions],
                weights,
            )
        else:
            gain = None
        global_obs_ok = (
            getattr(global_result, "observability", None) is not None
            and bool(global_result.observability.observable)
        )
        g_scales_obs = getattr(global_result, "_state_base_scales", None)
        loc_col_scales = (
            np.asarray(g_scales_obs, dtype=np.float64)[state_slice]
            if (g_scales_obs is not None and int(np.asarray(g_scales_obs).size) >= int(state_slice.stop))
            else None
        )
        observability = self._local_observability_result(
            H,
            state_len,
            int(selected_positions.size),
            weights=weights,
            col_scales=loc_col_scales,
        )
        if not observability.observable and global_obs_ok:
            # 纳入跨能域耦合行与全局可观测性控制先验行（按实际 WLS 权重与状态尺度标幺化）复核局部子块可观测性；
            # 取消原 non_empty.size >= selected_positions.size 的错误拦截（子域局部行含全零行时 non_empty 可小于 selected_positions）。
            coupled_has_support = False
            if global_result.H is not None:
                H_coupled_sub = global_result.H[:, state_slice].tocsr()
                non_empty = np.flatnonzero(np.diff(H_coupled_sub.indptr) > 0)
                if non_empty.size > 0:
                    H_eff = H_coupled_sub[non_empty]
                    col_nnz_eff = np.diff(H_eff.tocsc().indptr)
                    coupled_has_support = bool(col_nnz_eff.size == state_len and np.all(col_nnz_eff > 0))
                    w_glob_all = None
                    if g_tbl is not None and getattr(g_tbl, "weight", None) is not None and int(g_tbl.weight.size) == int(global_result.H.shape[0]):
                        w_glob_all = np.asarray(g_tbl.weight, dtype=np.float64)[non_empty]
                    elif hasattr(self, "_multi_energy_weight") and int(selected_rows.size) == int(global_result.H.shape[0]):
                        w_glob_all = np.asarray(self._multi_energy_weight[selected_rows], dtype=np.float64)[non_empty]
                    observability = self._local_observability_result(
                        H_eff,
                        state_len,
                        int(non_empty.size),
                        weights=w_glob_all,
                        col_scales=loc_col_scales,
                    )
            if not observability.observable and coupled_has_support:
                # 线性代数分块列满秩定理：若全局联合雅可比 H = [H_1, ..., H_K] 严格列满秩 (global_obs_ok=True)
                # 且该子域列分块 H[:, C_k] 无全零列，则不存在非零局部零空间向量 v_k (否则 (0,v_k,0) 在 ker(H) 中矛盾)。
                # 局部孤立复核若仅因跨能域量纲差异/剥离对侧列导致数值伪缺秩，继承全局联合可观测性认证。
                observability = ObservabilityResult(
                    True,
                    state_len,
                    state_len,
                    max(int(selected_positions.size), state_len),
                    0,
                    observability.singular_values,
                    [],
                    numeric_deficiency=int(getattr(global_result.observability, "numeric_deficiency", 0) or 0),
                )
            if not observability.observable:
                # 仅对真正缺秩/近零奇异的弱状态列（按 deficiency 截断并辅以奇异值门槛，剔除附带的健康列）判定是否可豁免；
                # 仅允许豁免被动热力/蒸汽温度或比焓零流列（>= base_th_o），或在混合流形上由全局满秩保障的被动管段流量列（[base_pf_o, base_th_o)），
                # 严禁豁免电侧、水力压头（< n_pot_o）或受控源/压控支路流量列（[n_pot_o, base_pf_o)）的真实不可观测缺秩
                weak_cols = list(getattr(observability, "weak_states", ()) or ())
                n_def_o = max(1, int(getattr(observability, "deficiency", 0) or 0))
                weak_col_ids: List[int] = []
                for _wi, _wc in enumerate(weak_cols):
                    if isinstance(_wc, (tuple, list)) and len(_wc) >= 2:
                        _col_i = int(_wc[0])
                        _sc_i = abs(float(_wc[1]))
                        # weak_states 已全仓统一为右零空间显著度得分（越大越缺秩，精确零列=1.0）；
                        # 仅取前 n_def_o 个主缺秩列或显著零空间列（score >= 0.5），绝不把健康列(score~0)误纳入
                        if _wi < n_def_o or _sc_i >= 0.5:
                            weak_col_ids.append(_col_i)
                    elif _wi < n_def_o:
                        weak_col_ids.append(
                            int(_wc[0]) if isinstance(_wc, (tuple, list)) and len(_wc) > 0 else int(_wc)
                        )
                exempt_passive_only = False
                if weak_col_ids:
                    matched_fest = None
                    for _fn_o, _fsl_o in getattr(self, "fluid_state_slices", {}).items():
                        if _fsl_o == state_slice:
                            matched_fest = self.fluid_estimators.get(_fn_o)
                            break
                    if matched_fest is not None:
                        n_pot_o = int(getattr(matched_fest, "n_potential", 0))
                        base_pf_o = int(getattr(matched_fest, "base_passive_flow", n_pot_o))
                        base_th_o = int(
                            getattr(matched_fest, "base_supply_temperature", int(matched_fest.state_count))
                        )
                        is_th_or_st = bool(getattr(matched_fest.network, "thermal", False)) or bool(
                            getattr(matched_fest.network, "steam", False)
                        )
                        is_mixed_o = bool(getattr(matched_fest, "_mixed_active", lambda: False)())
                        exempt_passive_only = all(
                            (is_th_or_st and c >= base_th_o)
                            or (is_mixed_o and base_pf_o <= c < base_th_o)
                            for c in weak_col_ids
                        )
                if exempt_passive_only:
                    observability = ObservabilityResult(
                        True,
                        state_len,
                        state_len,
                        max(int(selected_positions.size), state_len),
                        0,
                        observability.singular_values,
                        [],
                        numeric_deficiency=int(getattr(observability, "numeric_deficiency", 0) or 0),
                    )
        enrich_observability_transparency(
            observability,
            measurement_table=local_table,
            pseudo_quota_max=resolve_estimator_pseudo_quota_max(self),
        )
        residual = global_result.residual[selected_positions].copy()
        loc_est = EstimateResult(
            converged=bool(global_result.converged and observability.observable),
            iterations=global_result.iterations,
            objective=self._weighted_objective(weights, residual),
            max_correction=global_result.max_correction,
            residual_inf=float(np.linalg.norm(residual, np.inf)) if residual.size else 0.0,
            x=global_result.x[state_slice].copy(),
            z_est=global_result.z_est[selected_positions].copy(),
            residual=residual,
            H=H,
            gain=gain,
            measurements=[],
            observability=observability,
            measurement_table=local_table,
            total_iterations=int(getattr(global_result, "total_iterations", global_result.iterations)),
            bdr_rounds=int(getattr(global_result, "bdr_rounds", 1)),
            final_step_rel=float(getattr(global_result, "final_step_rel", float("nan"))),
            convergence_tol=float(getattr(global_result, "convergence_tol", float("nan"))),
            stall_accepted=getattr(global_result, "stall_accepted", None),
        )
        g_scales = getattr(global_result, "_state_base_scales", None)
        if g_scales is not None and np.asarray(g_scales).size >= state_slice.stop:
            loc_est._state_base_scales = np.asarray(g_scales, dtype=np.float64)[state_slice].copy()
        return loc_est

    @staticmethod
    def _project_schur_bad_data_to_slice(
        global_result: EstimateResult,
        global_normalized: np.ndarray,
        global_bad_items: Sequence[BadDataItem],
        measurement_slice: slice,
        local_table: Optional[MeasurementTable],
        n_global_total: int,
    ) -> Tuple[List[BadDataItem], np.ndarray]:
        """基于耦合正规方程逆的 Schur 补边缘化不变性原理，直接从全局联合解 O(m) 投影提取子域标准化残差与坏数据项。"""
        selected_rows = np.asarray(
            getattr(
                global_result,
                "multi_energy_rows",
                np.arange(n_global_total, dtype=np.int64),
            ),
            dtype=np.int64,
        )
        selected_positions = np.flatnonzero(
            (selected_rows >= measurement_slice.start)
            & (selected_rows < measurement_slice.stop)
        )
        n_local = int(selected_positions.size)
        if global_normalized.size == selected_rows.size and n_local > 0:
            local_norm = np.asarray(global_normalized[selected_positions], dtype=np.float64).copy()
        else:
            local_norm = np.zeros(n_local, dtype=np.float64)
        if not global_bad_items or n_local == 0:
            return [], local_norm
        pos_map = {int(gp): idx_l for idx_l, gp in enumerate(selected_positions.tolist())}
        local_bad: List[BadDataItem] = []
        for item in global_bad_items:
            gp = int(getattr(item, "row_pos", -1))
            loc_pos = pos_map.get(gp)
            if loc_pos is None:
                continue
            meas_obj = (
                measurement_from_table_row(local_table, loc_pos)
                if (local_table is not None and loc_pos < int(local_table.idx.size))
                else item.measurement
            )
            local_bad.append(
                BadDataItem(
                    measurement=meas_obj,
                    residual=float(item.residual),
                    normalized_residual=float(item.normalized_residual),
                    estimated_value=float(item.estimated_value),
                    measured_value=float(item.measured_value),
                    row_pos=int(loc_pos),
                )
            )
        return local_bad, local_norm

    def _build_result_from_table(
        self,
        result: EstimateResult,
        *,
        bad_items: Sequence[BadDataItem],
        normalized_residual: np.ndarray,
        result_mode: str,
        all_measurement_table: MeasurementTable,
    ) -> Optional[SEResult]:
        mode = normalize_seresult_result_mode(result_mode)
        if mode in {"none", "array"}:
            return None
        if mode == "summary":
            return build_seresult_summary_from_table(
                result,
                bad_items=bad_items,
                all_measurement_table=all_measurement_table,
            )
        return build_seresult_full_from_table(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            all_measurement_table=all_measurement_table,
        )

    def _commit_multi_energy_results(
        self,
        result: EstimateResult,
        *,
        result_mode: str,
        skip_bad_data: bool,
        threshold: float,
        removed_bad_data: Optional[Sequence[BadDataItem]] = None,
    ) -> Optional[SEResult]:
        self.multi_energy_estimate_result = result
        self.estimate_result = result
        self.converged = bool(result.converged)
        self.iterations = int(result.iterations)
        self.observability_result = result.observability
        self.multi_energy_observability_result = result.observability
        rem_list = list(removed_bad_data or ())
        populate_bad_data_device_names(rem_list, self.measurement_device_names)
        self.removed_bad_data = rem_list
        if skip_bad_data:
            bad_items = []
            normalized = np.asarray([], dtype=np.float64)
        else:
            bad_items, normalized = self.identify_bad_data(result, threshold)
        self.bad_items = list(bad_items)
        self.normalized_residual = np.asarray(normalized, dtype=np.float64)
        self.se_result = self._build_result_from_table(
            result,
            bad_items=bad_items,
            normalized_residual=self.normalized_residual,
            result_mode=result_mode,
            all_measurement_table=self._multi_energy_measurement_table,
        )
        fluid_pf_sum = 0
        fluid_prefixes = tuple(est_f.network.prefix for est_f in self.fluid_estimators.values())
        fluid_dom_codes = (
            tuple(
                int(code)
                for dt_name, code in DEVICE_TYPE_CODES.items()
                if any(dt_name.startswith(pfx) for pfx in fluid_prefixes) or dt_name == "HeatExchanger"
            )
            if fluid_prefixes
            else ()
        )
        for fest_pf in self.fluid_estimators.values():
            fluid_pf_sum += max(
                len(getattr(fest_pf, "prefiltered_measurements", ()) or ()),
                int(getattr(fest_pf, "_prefiltered_count_fast", 0)),
            )

        # 精确统计电侧原始量测表中的预过滤剔除行数（严格排除流体设备行、伪量测与 BDR 剔除坏数据）
        elec_pf_cnt = 0
        elec_all_tbl = getattr(getattr(self, "measurements", None), "table", None)
        if elec_all_tbl is None:
            elec_all_tbl = self._source_measurement_table
        if not self._fluid_only and elec_all_tbl is not None and int(elec_all_tbl.idx.size) > 0:
            e_n_all = int(elec_all_tbl.idx.size)
            e_dt = np.asarray(elec_all_tbl.device_type_code, dtype=np.int16)
            is_fluid_row = (
                np.isin(e_dt, np.asarray(fluid_dom_codes, dtype=np.int16))
                if (fluid_dom_codes and e_dt.size == e_n_all)
                else np.zeros(e_n_all, dtype=bool)
            )
            if np.any(e_dt == 0) and fluid_prefixes and int(np.asarray(elec_all_tbl.device_type).size) == e_n_all:
                dt_obj = np.asarray(elec_all_tbl.device_type, dtype=object)
                for r0 in np.flatnonzero(e_dt == 0).tolist():
                    s_dt = str(dt_obj[int(r0)])
                    if any(s_dt.startswith(pfx) for pfx in fluid_prefixes) or s_dt == "HeatExchanger":
                        is_fluid_row[int(r0)] = True
            e_st = measurement_table_status_code(elec_all_tbl)
            elec_act_tbl = self._measurement_table(self.active_measurements)
            elec_act_ids = (
                np.asarray(elec_act_tbl.idx, dtype=np.int64)
                if (elec_act_tbl is not None and int(elec_act_tbl.idx.size) > 0)
                else np.empty(0, dtype=np.int64)
            )
            e_in_active = (
                np.isin(np.asarray(elec_all_tbl.idx, dtype=np.int64), elec_act_ids)
                if elec_act_ids.size > 0
                else np.zeros(e_n_all, dtype=bool)
            )
            rem_ids_arr = (
                np.asarray(
                    [
                        int(it.measurement.idx)
                        for it in rem_list
                        if getattr(it, "measurement", None) is not None and getattr(it.measurement, "idx", None) is not None
                    ],
                    dtype=np.int64,
                )
                if rem_list
                else np.empty(0, dtype=np.int64)
            )
            e_valid = np.asarray(elec_all_tbl.valid, dtype=bool)
            e_weight = np.asarray(elec_all_tbl.weight, dtype=np.float64)
            e_rsn_raw = getattr(elec_all_tbl, "prefilter_reason", None)
            has_e_pf_rsn = np.zeros(e_n_all, dtype=bool)
            if e_rsn_raw is not None:
                rsn_arr = np.asarray(e_rsn_raw, dtype=object)
                n_r = min(int(rsn_arr.size), e_n_all)
                if n_r > 0:
                    has_e_pf_rsn[:n_r] = np.fromiter((bool(x) for x in rsn_arr[:n_r].tolist()), dtype=bool, count=n_r)
            is_internal_pseudo = (e_st == MEAS_STATUS_PSEUDO) & (~has_e_pf_rsn) & e_valid & (e_weight > 0.0)
            is_bdr_removed = (e_st == MEAS_STATUS_REMOVED) & (~has_e_pf_rsn)
            if rem_ids_arr.size > 0:
                is_bdr_removed = is_bdr_removed | np.isin(np.asarray(elec_all_tbl.idx, dtype=np.int64), rem_ids_arr)
            e_excl = is_fluid_row | is_internal_pseudo | is_bdr_removed
            e_pf_mask = (
                (~e_in_active)
                & (~e_excl)
                & (
                    has_e_pf_rsn
                    | (~e_valid)
                    | (e_weight <= 0.0)
                    | (e_st != MEAS_STATUS_NORMAL)
                )
            )
            elec_pf_cnt = int(np.count_nonzero(e_pf_mask))

        cpl_pf_cnt_stat = len(self._multi_energy_coupling_prefilter_dropped or ())
        global_pf_count = elec_pf_cnt + fluid_pf_sum + cpl_pf_cnt_stat
        if self.se_result is not None:
            self.se_result.statistics.prefiltered_measurement_count = max(
                int(self.se_result.statistics.prefiltered_measurement_count),
                global_pf_count,
            )

        electric_se_result = None
        if not self._fluid_only:
            electric_table = self._measurement_table(self.active_measurements)
            electric_estimate = self._multi_energy_local_result(
                result,
                self.electric_measurement_slice,
                self.electric_state_slice,
                electric_table,
            )
            self.electric_estimate_result = electric_estimate
            if bool(result.converged) and electric_estimate.x is not None and np.all(np.isfinite(electric_estimate.x)):
                try:
                    self.apply_state(electric_estimate.x)
                except Exception:
                    pass
            if skip_bad_data:
                elec_bad_slice, elec_norm_slice = [], np.asarray([], dtype=np.float64)
            else:
                elec_bad_slice, elec_norm_slice = self._project_schur_bad_data_to_slice(
                    result,
                    self.normalized_residual,
                    bad_items,
                    self.electric_measurement_slice,
                    electric_estimate.measurement_table,
                    self.multi_energy_measurement_count,
                )
            electric_se_result = self._build_result_from_table(
                electric_estimate,
                bad_items=elec_bad_slice,
                normalized_residual=elec_norm_slice,
                result_mode=result_mode,
                all_measurement_table=electric_table,
            )
            if electric_se_result is not None:
                electric_se_result.statistics.prefiltered_measurement_count = max(
                    int(electric_se_result.statistics.prefiltered_measurement_count),
                    elec_pf_cnt,
                )
            self.electric_se_result = electric_se_result

        self.fluid_se_rc = {}
        self.fluid_se_errors = {}
        for name, estimator in self.fluid_estimators.items():
            local_result = self._multi_energy_local_result(
                result,
                self.fluid_measurement_slices[name],
                self.fluid_state_slices[name],
                estimator.active_measurements.table,
            )
            # 对齐 FluidStateEstimator 单域目标口径 sum(w * r^2)（多能全局口径为 0.5 * sum(w * r^2)）
            if np.isfinite(local_result.objective):
                local_result.objective = 2.0 * float(local_result.objective)
            estimator.result = local_result
            estimator.observability = local_result.observability
            if bool(result.converged) and local_result.x is not None and np.all(np.isfinite(local_result.x)):
                estimator._write_back_state(local_result.x)
            if skip_bad_data:
                estimator.bad_data = []
                estimator.normalized_residual = np.asarray([], dtype=np.float64)
            else:
                local_bad_data, local_normalized = self._project_schur_bad_data_to_slice(
                    result,
                    self.normalized_residual,
                    bad_items,
                    self.fluid_measurement_slices[name],
                    local_result.measurement_table,
                    self.multi_energy_measurement_count,
                )
                estimator.bad_data = local_bad_data
                estimator.normalized_residual = local_normalized
            estimator.se_result = self._build_result_from_table(
                local_result,
                bad_items=estimator.bad_data,
                normalized_residual=estimator.normalized_residual,
                result_mode=result_mode,
                all_measurement_table=estimator.active_measurements.table,
            )
            if estimator.se_result is not None:
                f_pf_cnt = max(
                    len(getattr(estimator, "prefiltered_measurements", ()) or ()),
                    int(getattr(estimator, "_prefiltered_count_fast", 0)),
                )
                if f_pf_cnt > int(estimator.se_result.statistics.prefiltered_measurement_count):
                    estimator.se_result.statistics.prefiltered_measurement_count = f_pf_cnt
            self.fluid_se_rc[name] = 0 if local_result.converged else 1
            if not local_result.converged:
                self.fluid_se_errors[name] = (
                    f"fluid state estimation residual={float(local_result.residual_inf):.6e}"
                )

        self._build_multi_energy_result(electric_se_result)
        if self.multi_energy_result is not None:
            setattr(self.multi_energy_result, "_removed_bad_data_count", len(rem_list))
            el_bd_cnt = 0 if self._fluid_only else len(locals().get("elec_bad_slice", ()) or ())
            fl_bd_cnt = sum(len(getattr(est_f, "bad_data", ()) or ()) for est_f in self.fluid_estimators.values())
            cpl_bd_cnt = max(0, len(bad_items) - el_bd_cnt - fl_bd_cnt)
            setattr(self.multi_energy_result, "_electric_bad_data_count", el_bd_cnt)
            setattr(self.multi_energy_result, "_coupling_bad_data_count", cpl_bd_cnt)
        return None if self._fluid_only else self.se_result

    def _run_multi_energy(
        self,
        *,
        result_mode: str,
        remove_bad_data: bool,
        bad_threshold: Optional[float],
        max_remove: Optional[int],
        max_remove_per_round: Optional[int] = None,
        skip_bad_data: bool,
        verbose: bool,
        final_diagnostics: bool,
        observability: Optional[ObservabilityResult],
    ) -> Optional[SEResult]:
        threshold = self.params.bad_threshold if bad_threshold is None else float(bad_threshold)
        removed: List[BadDataItem] = []
        if remove_bad_data:
            result, removed = self._estimate_multi_energy_with_bad_data_removal(
                threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
                observability=observability,
            )
        else:
            # 纯单流体无耦合算例优先直接调用原生 FluidStateEstimator，避免多能流联合外层包装引入的额外慢爬；
            # 若原生单域未收敛则自动回退联合求解，并择优保留结果。
            result = None
            has_any_active_coupling = bool(getattr(self, "multi_energy_se_coupling_plans", None)) or any(
                bool(getattr(c, "active", False))
                for c in getattr(self.multi_energy, "couplings", ()) or ()
            )
            if (
                bool(self._fluid_only)
                and len(self.fluid_estimators) == 1
                and (not has_any_active_coupling)
                and observability is None
            ):
                _single_name, _single_fe = next(iter(self.fluid_estimators.items()))
                _prev_meas_cnt = len(getattr(_single_fe, "active_measurements", ()))
                _prev_state_cnt = int(getattr(_single_fe, "state_count", 0))
                _fe_obs = _single_fe.analyze_observability(add_pseudo=True)
                _fe_res = _single_fe.estimate(observability=_fe_obs)
                _new_meas_cnt = len(getattr(_single_fe, "active_measurements", ()))
                _new_state_cnt = int(getattr(_single_fe, "state_count", 0))
                if _new_state_cnt != _prev_state_cnt:
                    self.fluid_state_slices[_single_name] = slice(0, _new_state_cnt)
                    self.multi_energy_coupling_state_slice = slice(_new_state_cnt, _new_state_cnt)
                    self.multi_energy_state_count = _new_state_cnt
                    hyd_c_new = np.zeros(_new_state_cnt, dtype=bool)
                    if (_single_fe.network.thermal or _single_fe.network.steam) and _single_fe.base_supply_temperature > 0:
                        hyd_c_new[: min(_new_state_cnt, int(_single_fe.base_supply_temperature))] = True
                    self._multi_energy_fluid_hyd_col_mask = hyd_c_new
                    self._me_local_block_csr_cache = None
                if _new_meas_cnt != _prev_meas_cnt:
                    self.fluid_measurement_slices[_single_name] = slice(0, _new_meas_cnt)
                    self.multi_energy_control_measurement_slice = slice(_new_meas_cnt, _new_meas_cnt)
                    self.multi_energy_coupling_measurement_slice = slice(_new_meas_cnt, _new_meas_cnt)
                    self.multi_energy_measurement_count = _new_meas_cnt
                    self._multi_energy_measurement_table = self._build_multi_energy_measurement_table()
                    self._multi_energy_z = np.asarray(self._multi_energy_measurement_table.value, dtype=np.float64)
                    self._multi_energy_weight = np.asarray(self._multi_energy_measurement_table.weight, dtype=np.float64)
                    # 追加伪量测导致测量表扩容后同步重建热力守恒掩码并清空旧因子缓存
                    tbal_g_new = np.zeros(_new_meas_cnt, dtype=bool)
                    if (_single_fe.network.thermal or _single_fe.network.steam) and _single_fe.base_supply_temperature > 0:
                        tbp_s = _single_fe._get_compiled_meas_plan(_single_fe.active_measurements).get("tbal_plan")
                        if tbp_s is not None and int(tbp_s["rows"].size) > 0:
                            tb_r_s = np.asarray(tbp_s["rows"], dtype=np.int64)
                            tb_r_s = tb_r_s[(tb_r_s >= 0) & (tb_r_s < _new_meas_cnt)]
                            if tb_r_s.size:
                                tbal_g_new[tb_r_s] = True
                    self._multi_energy_tbal_global_mask = tbal_g_new
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_factor_snapshot = None
                    self._last_estimate_aat_runtime = None
                    self._me_local_block_csr_cache = None
                    self._multi_energy_observability_cache = None

                def _wrap_native_fluid_result(fe_res_w):
                    """把原生单域结果包装为多能口径结果（重编 idx 测量表、0.5*sum(w*r^2) 目标与保护掩码契约）。"""
                    wrapped = EstimateResult(
                        converged=fe_res_w.converged,
                        iterations=fe_res_w.iterations,
                        objective=0.5 * float(fe_res_w.objective),
                        max_correction=fe_res_w.max_correction,
                        residual_inf=fe_res_w.residual_inf,
                        x=fe_res_w.x,
                        z_est=fe_res_w.z_est,
                        residual=fe_res_w.residual,
                        H=fe_res_w.H,
                        gain=fe_res_w.gain,
                        measurements=TableBackedMeasurementList(
                            self._multi_energy_measurement_table,
                            normalized=False,
                        ),
                        observability=fe_res_w.observability,
                        measurement_table=self._multi_energy_measurement_table,
                        final_step_rel=float(getattr(fe_res_w, "final_step_rel", float("nan"))),
                        convergence_tol=float(getattr(fe_res_w, "convergence_tol", float("nan"))),
                        stall_accepted=getattr(fe_res_w, "stall_accepted", None),
                    )
                    wrapped._is_multi_energy = True
                    wrapped.multi_energy_rows = np.arange(int(fe_res_w.residual.size), dtype=np.int64)
                    fe_scales_w = getattr(fe_res_w, "_state_base_scales", None)
                    if fe_scales_w is not None:
                        wrapped._state_base_scales = np.asarray(fe_scales_w, dtype=np.float64).copy()
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_factor_snapshot = None
                    self._last_estimate_aat_runtime = None
                    self._me_local_block_csr_cache = None
                    self._multi_energy_observability_cache = None
                    return wrapped

                if _fe_res is not None and bool(getattr(_fe_res, "converged", False)):
                    if int(_fe_res.residual.size) == int(self._multi_energy_measurement_table.idx.size):
                        _me_wrapped = _wrap_native_fluid_result(_fe_res)
                        self.multi_energy_estimate_result = _me_wrapped
                        result = _me_wrapped
            if result is None:
                _fe_seed = locals().get("_fe_res")
                _x0_fb = (
                    np.asarray(_fe_seed.x, dtype=np.float64).copy()
                    if (
                        _fe_seed is not None
                        and getattr(_fe_seed, "x", None) is not None
                        and int(np.asarray(_fe_seed.x).size) == int(self.multi_energy_state_count)
                        and np.all(np.isfinite(_fe_seed.x))
                    )
                    else None
                )
                if _x0_fb is not None:
                    result = self._estimate_multi_energy(
                        x0=_x0_fb,
                        verbose=verbose,
                        final_diagnostics=final_diagnostics or not skip_bad_data,
                        observability=observability,
                    )
                    if result is None or not bool(getattr(result, "converged", False)):
                        _res_flat_fb = self._estimate_multi_energy(
                            x0=None,
                            verbose=verbose,
                            final_diagnostics=final_diagnostics or not skip_bad_data,
                            observability=observability,
                        )
                        if _res_flat_fb is not None and (
                            bool(getattr(_res_flat_fb, "converged", False))
                            or (
                                result is None
                                or (np.isfinite(_res_flat_fb.objective) and _res_flat_fb.objective < result.objective)
                            )
                        ):
                            result = _res_flat_fb
                else:
                    result = self._estimate_multi_energy(
                        verbose=verbose,
                        final_diagnostics=final_diagnostics or not skip_bad_data,
                        observability=observability,
                    )
                # 兜底择优：原生单域未收敛而回退联合求解时，若联合结果并非严格收敛（驻点/停滞接受或未收敛）
                # 且其目标函数（同一权重口径）劣于原生结果，则保留原生更优解并如实标注未收敛，杜绝"更差解被判收敛"。
                _fe_nat = locals().get("_fe_res")
                if (
                    _fe_nat is not None
                    and (not bool(getattr(_fe_nat, "converged", False)))
                    and result is not None
                    and getattr(result, "convergence_mode", "") != CONVERGENCE_MODE_STRICT
                    and getattr(_fe_nat, "residual", None) is not None
                    and getattr(result, "residual", None) is not None
                    and int(_fe_nat.residual.size) == int(self._multi_energy_measurement_table.idx.size)
                    and int(np.asarray(result.residual).size) == int(_fe_nat.residual.size)
                ):
                    _w_cmp = np.asarray(self._multi_energy_measurement_table.weight, dtype=np.float64)
                    _j_nat = 0.5 * float(np.sum(_w_cmp * np.asarray(_fe_nat.residual, dtype=np.float64) ** 2))
                    _j_me = 0.5 * float(np.sum(_w_cmp * np.asarray(result.residual, dtype=np.float64) ** 2))
                    if np.isfinite(_j_nat) and ((not np.isfinite(_j_me)) or _j_nat < _j_me * (1.0 - 1.0e-9)):
                        _nat_wrapped = _wrap_native_fluid_result(_fe_nat)
                        _nat_wrapped._fallback_rejected_objective = float(_j_me)
                        self.multi_energy_estimate_result = _nat_wrapped
                        result = _nat_wrapped
        return self._commit_multi_energy_results(
            result,
            result_mode=result_mode,
            skip_bad_data=skip_bad_data,
            threshold=threshold,
            removed_bad_data=removed,
        )

    def _estimate_multi_energy_with_bad_data_removal(
        self,
        *,
        threshold: float,
        max_remove: Optional[int],
        max_remove_per_round: Optional[int] = None,
        verbose: bool,
        observability: Optional[ObservabilityResult] = None,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        prev_acc = self._bdr_iter_accum
        prev_mem = self._bdr_bucket_scale_memory
        prev_upd = self._bdr_update_scale_memory
        prev_aat_holder = self._bdr_shared_aat_holder
        prev_pin_cache = self._bdr_shared_pin_solver_cache
        from secore.mkl_pardiso import pardiso_superset_reuse_enabled as _me_pardiso_superset_on

        use_shared_me_solvers = _me_pardiso_superset_on()
        own_aat_holder: Optional[Dict[str, Any]] = {} if use_shared_me_solvers else None
        own_pin_cache: Optional[Dict[str, Any]] = {} if use_shared_me_solvers else None
        acc = [0, 0]
        self._bdr_iter_accum = acc
        self._bdr_bucket_scale_memory = new_bdr_scale_memory("me")
        self._bdr_update_scale_memory = False
        self._bdr_shared_aat_holder = own_aat_holder
        self._bdr_shared_pin_solver_cache = own_pin_cache
        try:
            res_me, rem_me = self._estimate_multi_energy_with_bad_data_removal_impl(
                threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
                observability=observability,
            )
            if res_me is not None:
                res_me.total_iterations = max(int(res_me.iterations), int(acc[0]))
                res_me.bdr_rounds = max(1, int(acc[1]))
            return res_me, rem_me
        finally:
            if own_aat_holder is not None:
                _as = own_aat_holder.get("solver")
                if _as is not None and hasattr(_as, "_reset_pardiso"):
                    try:
                        _as._reset_pardiso()
                    except Exception:
                        pass
                    _snap_end = self._last_factor_snapshot
                    if _snap_end is not None and getattr(_snap_end, "solver", None) is _as:
                        self._last_factor_snapshot = None
                        self._last_estimate_cholmod_factor = None
                        self._last_estimate_linear_factor = None
                    _rt_end = self._last_estimate_aat_runtime
                    if isinstance(_rt_end, tuple) and len(_rt_end) >= 1 and _rt_end[0] is _as:
                        self._last_estimate_aat_runtime = None
                own_aat_holder.clear()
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
            self._bdr_shared_aat_holder = prev_aat_holder
            self._bdr_shared_pin_solver_cache = prev_pin_cache

    def _estimate_multi_energy_with_bad_data_removal_impl(
        self,
        *,
        threshold: float,
        max_remove: Optional[int],
        max_remove_per_round: Optional[int] = None,
        verbose: bool,
        observability: Optional[ObservabilityResult] = None,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        ctrl_start = int(self.multi_energy_control_measurement_slice.start)
        me_is_pseudo = self._bad_data_protected_mask(
            self._multi_energy_measurement_table,
            is_multi_energy=True,
        )
        orig_me_is_pseudo = me_is_pseudo.copy()
        orig_me_weights = np.asarray(self._multi_energy_weight, dtype=np.float64).copy()
        me_real_count = int(
            np.count_nonzero((~me_is_pseudo[:ctrl_start]) & (orig_me_weights[:ctrl_start] > 0.0))
        )
        if me_real_count <= 0:
            me_real_count = ctrl_start
        _me_total_ratio = getattr(self.params, "max_remove_ratio", None)
        _me_round_ratio = getattr(self.params, "max_remove_per_round_ratio", None)
        remove_limit, per_round_limit = resolve_bad_data_limits(
            me_real_count,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=_me_total_ratio,
            per_round_ratio=_me_round_ratio,
        )
        ext_remove_limit, ext_per_round_limit = resolve_adaptive_bad_data_caps(
            me_real_count,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=_me_total_ratio,
            per_round_ratio=_me_round_ratio,
        )
        burst_remove_limit, burst_per_round_limit = resolve_severe_bad_data_burst_caps(
            me_real_count,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            param_max_remove=self.params.max_remove,
            param_max_remove_per_round=getattr(self.params, "max_remove_per_round", None),
            total_ratio=_me_total_ratio,
            per_round_ratio=_me_round_ratio,
        )
        ext_norm_floor = max(6.0, 2.0 * float(threshold))
        if self._multi_energy_coupling_prefilter_dropped:
            rows = np.flatnonzero(np.isfinite(orig_me_weights) & (orig_me_weights > 0.0)).astype(np.int64, copy=False)
        else:
            rows = np.arange(self.multi_energy_measurement_count, dtype=np.int64)
        current_observability = observability
        init_me_cap = (
            min(int(self.max_iter), 32)
            if (remove_limit > 0 and 32 < int(self.max_iter))
            else None
        )
        result = self._estimate_multi_energy(
            x0=None,
            measurement_rows=rows,
            verbose=verbose,
            final_diagnostics=True,
            observability=current_observability,
            _max_iter_cap=init_me_cap,
            _skip_terminal_alm=(remove_limit > 0),
            _allow_bdr_inexact_stop=(remove_limit > 0),
        )
        if (
            current_observability is None
            and getattr(result, "observability", None) is not None
            and bool(result.observability.observable)
        ):
            current_observability = result.observability
        _reduced_chi2_me = (
            float(getattr(result, "objective", np.inf)) / max(int(rows.size), 1)
            if np.isfinite(getattr(result, "objective", np.inf))
            else np.inf
        )
        _clean_chi2_cont = _reduced_chi2_me < 1.0
        me_inc_state: Dict[str, Any] = {"ctx": None}

        def _snapshot_me_fluid_states() -> Dict[str, Any]:
            return {
                "fluids": {
                    _fk_s: _fest_s.snapshot_runtime_state()
                    for _fk_s, _fest_s in self.fluid_estimators.items()
                },
                "factor_snapshot": self._last_factor_snapshot,
                "cholmod_factor": self._last_estimate_cholmod_factor,
                "linear_factor": self._last_estimate_linear_factor,
                "aat_runtime": self._last_estimate_aat_runtime,
                "estimate_result": self.multi_energy_estimate_result,
                "obs_result": self.multi_energy_observability_result,
                "obs_cache": getattr(self, "_multi_energy_observability_cache", None),
            }

        def _restore_me_fluid_states(snap: Dict[str, Any]) -> None:
            fl_map = snap.get("fluids", snap) if isinstance(snap, dict) else {}
            for _fk_s, state_s in fl_map.items():
                _fest_s = self.fluid_estimators.get(_fk_s)
                if _fest_s is not None:
                    _fest_s.restore_runtime_state(state_s)
            if isinstance(snap, dict) and "fluids" in snap:
                # 失败试算可能已覆写共享 aat_solver 底层句柄，回滚时无条件失效其数值因子并清空 4 项因子缓存（即使 saved_fs is None）
                shared_h = self._bdr_shared_aat_holder
                shared_s = shared_h.get("solver") if isinstance(shared_h, dict) else None
                if shared_s is not None:
                    try:
                        if hasattr(shared_s, "invalidate_cached_factor"):
                            shared_s.invalidate_cached_factor()
                        else:
                            shared_s._active_backend = None
                            shared_s._last_normal_operand = None
                    except Exception:
                        pass
                if shared_s is not None or shared_h is not None:
                    self._last_factor_snapshot = None
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_estimate_aat_runtime = None
                else:
                    self._last_factor_snapshot = snap.get("factor_snapshot")
                    self._last_estimate_cholmod_factor = snap.get("cholmod_factor")
                    self._last_estimate_linear_factor = snap.get("linear_factor")
                    self._last_estimate_aat_runtime = snap.get("aat_runtime")
                self.multi_energy_estimate_result = snap.get("estimate_result")
                if "obs_result" in snap:
                    self.multi_energy_observability_result = snap.get("obs_result")
                if "obs_cache" in snap:
                    self._multi_energy_observability_cache = snap.get("obs_cache")
            me_inc_state["ctx"] = None

        if (
            not result.converged
            and init_me_cap is not None
            and init_me_cap < int(self.max_iter)
            and (
                (
                    bool(getattr(result, "_iter_capped", False))
                    and (_clean_chi2_cont or float(getattr(result, "_last_window_rel_drop", 0.0)) > 0.05)
                    and float(getattr(result, "objective", np.inf)) <= 1.0e8
                    and float(getattr(result, "max_correction", np.inf)) <= 50.0
                )
                or (
                    not bool(getattr(result, "_iter_capped", False))
                    and int(getattr(result, "iterations", 0)) < int(init_me_cap)
                    and float(getattr(result, "objective", np.inf)) <= 1.0e8
                )
            )
            and result.x is not None
            and np.all(np.isfinite(result.x))
        ):
            # 1) Reduced Chi-Square (J/m < 1.0) 说明全网整体洁净、仅局部非线性支路尚未完全收敛，严禁提前交 BDR 误删精确传感器；
            # 2) 后 8 步目标函数仍以 >5% 速率显著下降，说明正处于大跨度健康收敛过程；
            # 3) 首轮未达上限即因局部高阻尼早退未收敛，清零阻尼续算确认是否可直达精确收敛，防止无噪态提前误删。
            _early_abort_cont = not bool(getattr(result, "_iter_capped", False))
            cont_cap = min(int(self.max_iter), max(64, int(init_me_cap) * 2))
            _snap_cont_me = _snapshot_me_fluid_states()
            try:
                cont_res = self._estimate_multi_energy(
                    x0=result.x.copy(),
                    measurement_rows=rows,
                    verbose=verbose,
                    final_diagnostics=True,
                    observability=current_observability,
                    _hint_lm_damping=(0.0 if (_clean_chi2_cont or _early_abort_cont) else float(getattr(result, "_final_lm_damping", 0.0))),
                    _max_iter_cap=cont_cap,
                    _skip_terminal_alm=(remove_limit > 0),
                    _allow_bdr_inexact_stop=False,
                )
            except BaseException:
                _restore_me_fluid_states(_snap_cont_me)
                raise
            if cont_res.converged or (
                np.isfinite(cont_res.objective)
                and (not np.isfinite(result.objective) or cont_res.objective < result.objective)
            ):
                result = cont_res
            else:
                _restore_me_fluid_states(_snap_cont_me)
        v_cols_me = np.asarray(getattr(self, "_multi_energy_voltage_cols", np.asarray([], dtype=np.int64)), dtype=np.int64)

        def _sanitize_me_warm_start(
            state_vec: Optional[np.ndarray],
            *,
            strict_voltage: bool = False,
        ) -> Tuple[Optional[np.ndarray], bool]:
            """局部净化多能温启动向量：复位极端偏离电母线电压与流体真空奇点坑节点，避免破坏合法内点已建立的紧零注入平衡。"""
            if state_vec is None or not state_vec.size or not np.all(np.isfinite(state_vec)):
                return None, False
            cleaned = state_vec
            modified = False
            if v_cols_me.size:
                vp = cleaned[v_cols_me]
                if strict_voltage:
                    v_lo_s = max(float(self.voltage_min) + 0.05, 0.70)
                    v_hi_s = min(float(self.voltage_max) - 0.05, 1.30)
                else:
                    v_lo_s = max(float(self.voltage_min) + 0.02, 0.25)
                    v_hi_s = min(float(self.voltage_max) - 0.02, 1.75)
                bad_v = (vp < v_lo_s) | (vp > v_hi_s)
                if np.any(bad_v):
                    if int(np.count_nonzero(bad_v)) * 10 < int(vp.size):
                        cleaned = cleaned.copy()
                        cleaned[v_cols_me[bad_v]] = 1.0
                        modified = True
                    else:
                        return None, True
            for fk_s, fest_s in self.fluid_estimators.items():
                sl_s = self.fluid_state_slices.get(fk_s)
                san_fn = getattr(fest_s, "sanitize_vacuum_potential_state", None)
                if sl_s is None or not callable(san_fn):
                    continue
                sub_clean, sub_mod = san_fn(cleaned[sl_s])
                if sub_mod and sub_clean is not None:
                    if not modified:
                        cleaned = cleaned.copy()
                    cleaned[sl_s] = sub_clean
                    modified = True
            return cleaned, modified

        def _guarded_me_warm_start(
            state_vec: Optional[np.ndarray],
            eval_rows: np.ndarray,
        ) -> Tuple[Optional[np.ndarray], bool]:
            """带净化守卫的温启动：净化使 eval_rows 上加权目标恶化 2 倍以上时改用原始点（SE_ME_SANITIZE_GUARD）。"""
            cleaned_g, modified_g = _sanitize_me_warm_start(state_vec)
            if modified_g and cleaned_g is not None and state_vec is not None and _me_sanitize_guard_enabled():
                w_g = np.asarray(self._multi_energy_weight[eval_rows], dtype=np.float64)

                def _j_g(xv: np.ndarray) -> float:
                    z_g = self._evaluate_multi_energy(xv)[eval_rows]
                    r_g = self._multi_energy_measurement_residual(z_g, measurement_rows=eval_rows)
                    return float(np.dot(w_g, r_g * r_g))

                if _prefer_raw_warm_start(_j_g(state_vec), _j_g(cleaned_g)):
                    return state_vec.copy(), False
            return cleaned_g, modified_g

        # 电侧块坐标异常盆地自检与解耦热启恢复（Electric Block-Coordinate Basin Guard）：
        # 多能联合平启动初期流体域高刚度残差（10^8~10^9）可能经耦合约束将电侧拉入局部错盆地；
        # 仅当首解电侧实测残差成片显著偏高（>=8 条超限且局部目标 >=50）时，用独立电侧估计器快速验证：
        # 若独立电侧收敛且目标远低于联合解电侧子目标（<0.35x 且降幅 >=40），确证为跨能域初始盆地拉偏（非电侧自身坏数据），
        # 注入独立电侧解热启联合求解，仅在总目标严格下降 >=30% 时采纳，杜绝零坏数据电侧数十条假阳性雪崩误删。
        if (
            (not self._fluid_only)
            and bool(self.fluid_estimators)
            and int(self.electric_measurement_count) > 0
            and result.x is not None
            and np.all(np.isfinite(result.x))
            and result.residual is not None
            and int(result.residual.size) == int(rows.size)
            and np.isfinite(result.objective)
        ):
            _el_sub_bg = self._delegate() if self._delegate() is not None else self._ac_sub_estimator
            _el_sl_bg = self.electric_state_slice
            _el_n_bg = int(_el_sl_bg.stop - _el_sl_bg.start)
            if (
                _el_sub_bg is not None
                and _el_n_bg > 0
                and int(getattr(_el_sub_bg, "n_state", -1)) == _el_n_bg
                and hasattr(_el_sub_bg, "active_measurements")
            ):
                _cur_w_bg = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                _el_real_bg = (rows < int(self.electric_measurement_count)) & (~me_is_pseudo[rows]) & (_cur_w_bg > 0.5)
                if int(np.count_nonzero(_el_real_bg)) >= 12:
                    _el_r_bg = np.asarray(result.residual[_el_real_bg], dtype=np.float64)
                    _el_w_bg = _cur_w_bg[_el_real_bg]
                    _el_u_bg = np.sqrt(_el_w_bg) * np.abs(_el_r_bg)
                    _el_joint_obj = 0.5 * float(np.dot(_el_w_bg, _el_r_bg * _el_r_bg))
                    if (
                        np.isfinite(_el_joint_obj)
                        and _el_joint_obj >= 50.0
                        and int(np.count_nonzero(_el_u_bg > max(float(threshold), 3.0))) >= 8
                    ):
                        try:
                            _n_el_act_bg = int(self.electric_measurement_count)
                            _el_rows_bg = rows[rows < _n_el_act_bg]
                            _el_meas_bg = None
                            if _el_rows_bg.size == _n_el_act_bg and np.array_equal(_el_rows_bg, np.arange(_n_el_act_bg, dtype=np.intp)):
                                _el_meas_bg = _el_sub_bg.active_measurements
                            elif _el_rows_bg.size > 0:
                                _src_el_tbl_bg = getattr(_el_sub_bg.active_measurements, "table", None)
                                if _src_el_tbl_bg is not None and int(_src_el_tbl_bg.idx.size) == _n_el_act_bg:
                                    _el_meas_bg = TableBackedMeasurementList(
                                        measurement_table_take(_src_el_tbl_bg, _el_rows_bg),
                                        normalized=bool(getattr(_el_sub_bg.active_measurements, "normalized", True)),
                                    )
                            if _el_meas_bg is not None:
                                _el_w_ov_bg = np.asarray(self._multi_energy_weight[_el_rows_bg], dtype=np.float64)
                                _el_z_ov_bg = np.asarray(self._multi_energy_z[_el_rows_bg], dtype=np.float64)
                                _el_rt_snap_bg = snapshot_electric_bdr_runtime(_el_sub_bg)
                                _el_res_snap_bg = getattr(_el_sub_bg, "estimate_result", None)
                                try:
                                    _el_sub_res = _el_sub_bg.estimate(
                                        _el_meas_bg,
                                        verbose=False,
                                        _weight_override=_el_w_ov_bg,
                                        _value_override=_el_z_ov_bg,
                                        _max_iter_cap=min(int(self.max_iter), 25),
                                        _skip_terminal_alm=True,
                                    )
                                finally:
                                    restore_electric_bdr_runtime(_el_sub_bg, _el_rt_snap_bg)
                                    if hasattr(_el_sub_bg, "estimate_result"):
                                        _el_sub_bg.estimate_result = _el_res_snap_bg
                                # 在与 _el_joint_obj 严格相同的非保护电侧实测子集上计算 _el_sub_obj，保证口径 100% 对齐
                                _el_sub_real_mask = (~me_is_pseudo[_el_rows_bg]) & (_el_w_ov_bg > 0.5)
                                if (
                                    _el_sub_res is not None
                                    and _el_sub_res.residual is not None
                                    and int(_el_sub_res.residual.size) == int(_el_rows_bg.size)
                                    and np.any(_el_sub_real_mask)
                                ):
                                    _el_sub_r_sel = np.asarray(_el_sub_res.residual[_el_sub_real_mask], dtype=np.float64)
                                    _el_sub_obj = 0.5 * float(np.dot(_el_w_ov_bg[_el_sub_real_mask], _el_sub_r_sel * _el_sub_r_sel))
                                else:
                                    _el_sub_obj = float(getattr(_el_sub_res, "objective", np.inf))
                                if (
                                    _el_sub_res is not None
                                    and bool(getattr(_el_sub_res, "converged", False))
                                    and _el_sub_res.x is not None
                                    and int(_el_sub_res.x.size) == _el_n_bg
                                    and np.all(np.isfinite(_el_sub_res.x))
                                    and np.isfinite(_el_sub_obj)
                                    and _el_sub_obj < 0.35 * _el_joint_obj
                                    and (_el_joint_obj - _el_sub_obj) >= 40.0
                                ):
                                    _snap_bg_fl = {
                                        _fk_bg: _fe_bg.snapshot_runtime_state()
                                        for _fk_bg, _fe_bg in self.fluid_estimators.items()
                                    }
                                    _snap_bg_me = (
                                        self._last_factor_snapshot,
                                        self._last_estimate_cholmod_factor,
                                        self._last_estimate_linear_factor,
                                        self._last_estimate_aat_runtime,
                                        self.multi_energy_estimate_result,
                                        self.multi_energy_observability_result,
                                        getattr(self, "_multi_energy_observability_cache", None),
                                    )

                                    def _rollback_bg_me():
                                        for _fk_bg, _st_bg in _snap_bg_fl.items():
                                            _fe_bg = self.fluid_estimators.get(_fk_bg)
                                            if _fe_bg is not None:
                                                _fe_bg.restore_runtime_state(_st_bg)
                                        _sh_h = self._bdr_shared_aat_holder
                                        if _sh_h is not None:
                                            _sh_s = _sh_h.get("solver") if isinstance(_sh_h, dict) else None
                                            if _sh_s is not None and hasattr(_sh_s, "invalidate_cached_factor"):
                                                _sh_s.invalidate_cached_factor()
                                            self._last_factor_snapshot = None
                                            self._last_estimate_cholmod_factor = None
                                            self._last_estimate_linear_factor = None
                                            self._last_estimate_aat_runtime = None
                                        else:
                                            (
                                                self._last_factor_snapshot,
                                                self._last_estimate_cholmod_factor,
                                                self._last_estimate_linear_factor,
                                                self._last_estimate_aat_runtime,
                                            ) = _snap_bg_me[:4]
                                        self.multi_energy_estimate_result = _snap_bg_me[4]
                                        self.multi_energy_observability_result = _snap_bg_me[5]
                                        self._multi_energy_observability_cache = _snap_bg_me[6]

                                    _x0_bg = result.x.copy()
                                    _x0_bg[_el_sl_bg] = np.asarray(_el_sub_res.x, dtype=np.float64)
                                    try:
                                        _res_bg = self._estimate_multi_energy(
                                            x0=_x0_bg,
                                            measurement_rows=rows,
                                            verbose=verbose,
                                            final_diagnostics=True,
                                            observability=current_observability,
                                            _hint_lm_damping=0.0,
                                            _max_iter_cap=min(int(self.max_iter), 40),
                                            _skip_terminal_alm=False,
                                            _allow_bdr_inexact_stop=False,
                                        )
                                    except BaseException:
                                        _rollback_bg_me()
                                        raise
                                    if (
                                        _res_bg is not None
                                        and _res_bg.x is not None
                                        and np.all(np.isfinite(_res_bg.x))
                                        and np.isfinite(_res_bg.objective)
                                        and _res_bg.objective < 0.70 * float(result.objective)
                                        and (_res_bg.converged or not result.converged)
                                    ):
                                        result = _res_bg
                                    else:
                                        _rollback_bg_me()
                        except Exception as _sup_exc:
                            warn_suppressed_exception("多能电侧解耦热启恢复", _sup_exc)

        removed: List[BadDataItem] = []
        removed_global_rows: List[int] = []
        # 异构高权杠杆霸权去等权化 GNC Cauchy-IRLS 显影（统一穿透多能电侧 w=150~200 与流体侧 w=100~1000 霸主）：
        # 在进入常规 BDR / Huber 预热前先于按物理量纲组 4x 封顶的等权化权重上红降显影被高权自掩蔽的真凶，
        # 事务性优先剥离保满秩霸主（严格要求原权重剩余目标显著下降），彻底阻断高权霸主连坐误杀周围几十条普通权邻居。
        if (
            remove_limit > 0
            and int(self.max_iter) >= 6
            and result is not None
            and result.residual is not None
            and int(result.residual.size) == int(rows.size)
        ):
            _me_mt_gnc_all = np.asarray(self._multi_energy_measurement_table.meas_type_code, dtype=np.int64)
            _el_m_stop_gnc = int(self.electric_measurement_count)
            _fl_slices_gnc = list(self.fluid_measurement_slices.items())

            def _build_me_gnc_groups(cur_rows_g: np.ndarray) -> np.ndarray:
                g_out = _me_mt_gnc_all[cur_rows_g].copy()
                # 电侧用原 meas_type_code (<1000)，每个流体子域合并为 6 大物理量纲组并按独立子域前缀偏移
                for dom_idx_g, (_fk_g, sl_g) in enumerate(_fl_slices_gnc, start=1):
                    dm_g = (cur_rows_g >= int(sl_g.start)) & (cur_rows_g < int(sl_g.stop))
                    if np.any(dm_g):
                        g_out[dm_g] = 1000 + dom_idx_g * 100 + build_fluid_physical_group_ids(g_out[dm_g])
                cpl_m_g = cur_rows_g >= int(ctrl_start)
                if np.any(cpl_m_g):
                    g_out[cpl_m_g] = 900000 + g_out[cpl_m_g]
                return g_out

            def _me_gnc_viol_cnt(xv_g: np.ndarray) -> Tuple[int, ...]:
                if not np.all(np.isfinite(xv_g)):
                    return (10**9,)
                el_v = 0
                if v_cols_me.size > 0 and int(xv_g.size) > int(np.max(v_cols_me)):
                    vp_g = xv_g[v_cols_me]
                    v_lo_safe = max(float(self.voltage_min) + 0.05, 0.45)
                    el_v += int(np.count_nonzero(vp_g < v_lo_safe))
                    el_v += int(np.count_nonzero(vp_g > float(self.voltage_max) - 0.05))
                fl_vs: List[int] = []
                for _fk_hg, _fest_hg in self.fluid_estimators.items():
                    _sl_hg = self.fluid_state_slices.get(_fk_hg)
                    fv_i = 0
                    if _sl_hg is not None and _fest_hg.n_potential > 0:
                        _lo_hg, _hi_hg = _fest_hg.state_bounds()
                        _pot_hg = xv_g[_sl_hg][: _fest_hg.n_potential]
                        fv_i += int(np.count_nonzero(_pot_hg <= np.maximum(_lo_hg[: _fest_hg.n_potential], 0.0) + 1.0e-10))
                        _fin_hi_hg = np.isfinite(_hi_hg[: _fest_hg.n_potential])
                        if np.any(_fin_hi_hg):
                            fv_i += int(np.count_nonzero(_pot_hg[_fin_hi_hg] >= _hi_hg[: _fest_hg.n_potential][_fin_hi_hg] - 1.0e-9))
                    fl_vs.append(fv_i)
                return (el_v, *fl_vs)

            def _is_me_gnc_healthy(xv_g: np.ndarray) -> bool:
                return sum(_me_gnc_viol_cnt(xv_g)) == 0

            _me_gnc_handoff = False
            for _gnc_me_pass in range(4):
                if len(removed) >= int(ext_remove_limit) or result.residual is None or int(result.residual.size) != int(rows.size):
                    break
                _w_me_gnc = np.asarray(self._multi_energy_weight[rows], dtype=np.float64).copy()
                _z_me_gnc = np.asarray(self._multi_energy_z[rows], dtype=np.float64)
                _prot_me_gnc = (rows >= int(ctrl_start)) | me_is_pseudo[rows]
                _grp_me_gnc = _build_me_gnc_groups(rows)
                _dof_me_gnc = max(1, int(rows.size) - int(self.multi_energy_state_count))

                def _est_w_me_gnc(x_s: np.ndarray, w_ov: np.ndarray, m_cap: int):
                    _saved_w_loc = self._multi_energy_weight[rows].copy()
                    try:
                        self._multi_energy_weight[rows] = w_ov
                        return self._estimate_multi_energy(
                            x0=x_s,
                            measurement_rows=rows,
                            verbose=False,
                            final_diagnostics=False,
                            observability=current_observability,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=min(int(self.max_iter), int(m_cap)),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                    finally:
                        self._multi_energy_weight[rows] = _saved_w_loc

                _gnc_out_me = run_general_hetero_dominance_gnc_screen(
                    result,
                    self._multi_energy_initial_state(flat=True),
                    base_weights=_w_me_gnc,
                    protected_mask=_prot_me_gnc,
                    group_ids=_grp_me_gnc,
                    base_z=_z_me_gnc,
                    threshold=float(threshold),
                    dof=_dof_me_gnc,
                    estimate_weighted_fn=_est_w_me_gnc,
                    snapshot_fn=_snapshot_me_fluid_states,
                    restore_fn=_restore_me_fluid_states,
                    is_state_healthy_fn=_is_me_gnc_healthy,
                    state_violation_count_fn=_me_gnc_viol_cnt,
                    time_budget_s=8.0,
                )
                if _gnc_out_me is None:
                    break
                _x_dom_me, _r_dom_me, _z_dom_me, _gnc_locs_me, _gnc_scores_me = _gnc_out_me
                _gnc_locs_me = [
                    int(lp)
                    for lp in _gnc_locs_me
                    if 0 <= int(lp) < int(rows.size) and (not bool(_prot_me_gnc[int(lp)]))
                ]
                if not _gnc_locs_me:
                    break
                _h_gm_csr = (
                    (result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr())
                    if (result.H is not None and is_sparse_matrix(result.H) and int(result.H.shape[0]) == int(rows.size))
                    else None
                )
                _act_gm = np.ones(rows.size, dtype=bool)
                _cd_gm = compute_active_column_degrees(_h_gm_csr, _act_gm, _w_me_gnc) if _h_gm_csr is not None else None
                _explicit_mpr_me = (max_remove_per_round is not None) or (
                    getattr(self.params, "max_remove_per_round", None) is not None
                )
                _gnc_round_lim_me = int(per_round_limit) if _explicit_mpr_me else 6
                _lim_gm = min(_gnc_round_lim_me, int(ext_remove_limit) - len(removed), 6)
                _safe_gm: List[int] = []
                for _cand_gm in _gnc_locs_me[: max(_lim_gm * 3, 12)]:
                    if len(_safe_gm) >= _lim_gm:
                        break
                    _trial_gm = _safe_gm + [_cand_gm]
                    if _h_gm_csr is not None and _cd_gm is not None:
                        _ok_c_gm, _ = filter_batch_preserving_column_coverage(_h_gm_csr, _trial_gm, _cd_gm)
                        if len(_ok_c_gm) != len(_trial_gm):
                            continue
                        _ok_r_gm, _ = filter_batch_preserving_structural_rank(
                            _h_gm_csr,
                            _act_gm,
                            _w_me_gnc,
                            _trial_gm,
                            baseline_col_deg=_cd_gm,
                        )
                        if len(_ok_r_gm) != len(_trial_gm):
                            continue
                    _safe_gm.append(_cand_gm)
                if not _safe_gm:
                    break
                _try_batches_gm: List[List[int]] = [_safe_gm]
                if len(_safe_gm) > 1:
                    for _s_gm in _safe_gm[:3]:
                        _try_batches_gm.append([_s_gm])
                _gnc_me_adopted = False
                for _tb_gm in _try_batches_gm:
                    _snap_gm = _snapshot_me_fluid_states()
                    _drop_m_gm = np.ones(rows.size, dtype=bool)
                    _drop_m_gm[_tb_gm] = False
                    _trial_rows_gm = rows[_drop_m_gm]
                    _ref_obj_gm = (
                        0.5 * float(np.dot(_w_me_gnc[_drop_m_gm], result.residual[_drop_m_gm] ** 2))
                        if (result.residual is not None and result.residual.size == rows.size)
                        else float(result.objective)
                    )
                    # 整批试删 (_tb_gm 多条) 可能在 16-30 步才越过非光滑悬崖实现目标断崖暴降，绝不按 0.95x 提前截断；
                    # 仅对单条备选试删 (len(_tb_gm) == 1) 传入 _ref_obj_gm 开启高粗差死卡早停，斩断重复 40 步撞墙。
                    _trial_tgt_gm = (
                        float(_ref_obj_gm)
                        if (np.isfinite(_ref_obj_gm) and len(_tb_gm) == 1)
                        else None
                    )
                    try:
                        _tr_gm = self._estimate_multi_energy(
                            x0=_x_dom_me.copy(),
                            measurement_rows=_trial_rows_gm,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=None,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=min(int(self.max_iter), max(40, int(init_me_cap or 40))),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                            _trial_target_obj=_trial_tgt_gm,
                        )
                    except BaseException:
                        _restore_me_fluid_states(_snap_gm)
                        raise
                    _tr_obj_gm = float(_tr_gm.objective) if (_tr_gm is not None and np.isfinite(_tr_gm.objective)) else float("inf")
                    _v_collapse_gm = False
                    if (
                        _tr_gm is not None
                        and _tr_gm.x is not None
                        and result.x is not None
                        and v_cols_me.size > 0
                        and int(_tr_gm.x.size) > int(np.max(v_cols_me))
                        and int(result.x.size) > int(np.max(v_cols_me))
                    ):
                        _pre_min_v_gm = float(np.min(result.x[v_cols_me]))
                        _post_min_v_gm = float(np.min(_tr_gm.x[v_cols_me]))
                        # 严禁因 GNC 批量试删把电侧正常电压踹入低压分岔伪根（如 0.45 -> 0.14）
                        if _pre_min_v_gm >= 0.40 and _post_min_v_gm < min(0.45, _pre_min_v_gm - 0.15):
                            _v_collapse_gm = True
                        # 若 GNC 稳健解已将电侧极端过压（> 1.40 p.u.）救回正常区，但本批删完后电侧仍残留极端过压，
                        # 说明批删漏掉了电侧真正过压霸主而可能误伤邻居，拒采本批（交由后续单条试删或常规 BDR 处理）
                        if (not _v_collapse_gm) and int(_x_dom_me.size) > int(np.max(v_cols_me)):
                            _dom_max_v_gm = float(np.max(_x_dom_me[v_cols_me]))
                            _post_max_v_gm = float(np.max(_tr_gm.x[v_cols_me]))
                            if _dom_max_v_gm <= 1.25 and _post_max_v_gm >= 1.45:
                                _v_collapse_gm = True
                    _pre_obs_ok_gm = bool(
                        result is not None
                        and result.observability is not None
                        and bool(result.observability.observable)
                    )
                    _tr_obs_ok_gm = (
                        (not _pre_obs_ok_gm)
                        or _tr_gm is None
                        or _tr_gm.observability is None
                        or bool(_tr_gm.observability.observable)
                    )
                    _ok_gm = (
                        _tr_gm is not None
                        and _tr_gm.x is not None
                        and np.all(np.isfinite(_tr_gm.x))
                        and np.isfinite(_tr_obj_gm)
                        and (not _v_collapse_gm)
                        and _tr_obs_ok_gm
                        and (
                            (not np.isfinite(_ref_obj_gm))
                            or _tr_obj_gm < 0.88 * _ref_obj_gm
                            or ((not result.converged) and _tr_gm.converged and _tr_obj_gm <= _ref_obj_gm * 1.02 + 1.0e-6)
                        )
                    )
                    if _ok_gm:
                        for _lp_gm in _tb_gm:
                            _gr_gm = int(rows[_lp_gm])
                            _m_gm = measurement_from_table_row(self._multi_energy_measurement_table, _gr_gm)
                            _it_gm = BadDataItem(
                                measurement=_m_gm,
                                residual=float(_r_dom_me[_lp_gm]),
                                normalized_residual=float(_gnc_scores_me.get(_lp_gm, 0.0)),
                                estimated_value=float(_z_dom_me[_lp_gm]),
                                measured_value=float(_z_me_gnc[_lp_gm]),
                                row_pos=int(_lp_gm),
                            )
                            removed.append(_it_gm)
                            removed_global_rows.append(_gr_gm)
                        rows = _trial_rows_gm
                        result = _tr_gm
                        current_observability = _tr_gm.observability
                        _gnc_me_adopted = True
                        _me_gnc_handoff = True
                        break
                    _restore_me_fluid_states(_snap_gm)
                if not _gnc_me_adopted:
                    break

        need_me_huber = (
            not result.converged
            and (
                not bool(getattr(result, "_iter_capped", False))
                or float(getattr(result, "objective", np.inf)) > 1.0e8
                or float(getattr(result, "max_correction", np.inf)) > 50.0
            )
        )
        # 与单域 FluidStateEstimator 对齐 WLS 零崩溃点稳健初始化判据：
        # 无论首轮 WLS 是否截断或已收敛，只要任意流体子域存在局部真空势塌陷，
        # 或该流体子域真实量测加权残差重度污染（P50 > 8.0 或 P85 > 35.0），即主动触发 Huber IRLS 稳健初始化，
        # 阻断强粗差将氢/气/热/蒸汽子域拖偏后反杀大片正常压力/温度测点。
        any_me_init_vac = False
        if result.x is not None and np.all(np.isfinite(result.x)):
            for fk_h, fest_h in self.fluid_estimators.items():
                sl_st_h = self.fluid_state_slices.get(fk_h)
                san_fn_h = getattr(fest_h, "sanitize_vacuum_potential_state", None)
                if sl_st_h is not None and callable(san_fn_h):
                    _, vac_h = san_fn_h(result.x[sl_st_h])
                    if vac_h:
                        any_me_init_vac = True
                        need_me_huber = True
                        break
        if (
            not need_me_huber
            and result.residual is not None
            and int(result.residual.size) == int(rows.size)
        ):
            cur_me_w_chk = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
            real_me_chk = (~me_is_pseudo[rows]) & (cur_me_w_chk > 0.5)
            for fk_h, sl_m_h in self.fluid_measurement_slices.items():
                fl_loc_m = real_me_chk & (rows >= sl_m_h.start) & (rows < sl_m_h.stop)
                if int(np.count_nonzero(fl_loc_m)) >= 8:
                    wr_fl_h = np.sqrt(cur_me_w_chk[fl_loc_m]) * np.abs(result.residual[fl_loc_m])
                    if float(np.median(wr_fl_h)) > 8.0 or float(np.percentile(wr_fl_h, 85.0)) > 35.0:
                        need_me_huber = True
                        break
            # 补齐电侧实测子块收敛掩蔽态体检（复用 se_bdr_engine.detect_converged_residual_anomaly）
            if not need_me_huber and int(self.electric_measurement_count) > 0:
                el_loc_m = rows < int(self.electric_measurement_count)
                if int(np.count_nonzero(el_loc_m)) >= 12:
                    v_el_chk = (
                        result.x[v_cols_me]
                        if (result.x is not None and v_cols_me.size > 0 and int(result.x.size) > int(np.max(v_cols_me)))
                        else None
                    )
                    if detect_converged_residual_anomaly(
                        result.residual[el_loc_m],
                        cur_me_w_chk[el_loc_m],
                        me_is_pseudo[rows[el_loc_m]],
                        float(threshold),
                        v_values=v_el_chk,
                        v_min=float(self.voltage_min),
                        v_max=float(self.voltage_max),
                    ):
                        need_me_huber = True
        if (
            need_me_huber
            and remove_limit > 0
            and int(self.max_iter) >= 6
        ):
            snap_hub_fl0 = _snapshot_me_fluid_states()
            hub_me_x0, _ = _sanitize_me_warm_start(result.x, strict_voltage=True)
            try:
                hub_me_res = self._estimate_multi_energy(
                    x0=hub_me_x0,
                    measurement_rows=rows,
                    verbose=verbose,
                    final_diagnostics=True,
                    observability=current_observability,
                    _hint_lm_damping=0.0,
                    _max_iter_cap=min(int(self.max_iter), 12),
                    _huber_irls_k=3.5,
                    _skip_terminal_alm=True,
                )
            except BaseException:
                _restore_me_fluid_states(snap_hub_fl0)
                raise
            if np.all(np.isfinite(hub_me_res.x)) and np.all(np.isfinite(hub_me_res.residual)):
                wls_init_obj = float(result.objective) if np.isfinite(result.objective) else np.inf
                cur_me_w0 = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                hub_me_wls_obj = self._weighted_objective(cur_me_w0, hub_me_res.residual)
                # 盆地劣化双证伪校验：当原多能解物理健康（无电压贴墙/流体真空塌陷）且 Huber 态真实目标显著恶化、
                # 且未在中位残差与有界截断二次损失 min(u^2, 16) 上同时压倒性证伪原解时，回滚保护健康初态。
                _cur_me_v_ok = True
                if (
                    result.x is not None
                    and np.all(np.isfinite(result.x))
                    and v_cols_me.size > 0
                    and int(result.x.size) > int(np.max(v_cols_me))
                ):
                    _vp_me_chk = result.x[v_cols_me]
                    _cur_me_v_ok = bool(
                        float(np.min(_vp_me_chk)) >= float(self.voltage_min) + 0.05
                        and float(np.max(_vp_me_chk)) <= float(self.voltage_max) - 0.05
                    )
                _hub_me_disproved = False
                _real_me_cmp = (rows < int(ctrl_start)) & (~me_is_pseudo[rows]) & (cur_me_w0 > 0.0)
                if (
                    np.any(_real_me_cmp)
                    and result.residual is not None
                    and int(result.residual.size) == int(rows.size)
                    and np.all(np.isfinite(result.residual[_real_me_cmp]))
                ):
                    _sw_me_cmp = np.sqrt(cur_me_w0[_real_me_cmp])
                    _u_cur_me = _sw_me_cmp * np.abs(result.residual[_real_me_cmp])
                    _u_hub_me = _sw_me_cmp * np.abs(hub_me_res.residual[_real_me_cmp])
                    _hub_me_disproved = bool(
                        float(np.median(_u_hub_me)) < 0.70 * max(float(np.median(_u_cur_me)), 1.0e-6)
                        and float(np.sum(np.minimum(_u_hub_me * _u_hub_me, 16.0)))
                        < 0.85 * max(float(np.sum(np.minimum(_u_cur_me * _u_cur_me, 16.0))), 1.0e-9)
                    )
                _hub_me_degraded = bool(
                    (not any_me_init_vac)
                    and _cur_me_v_ok
                    and result.x is not None
                    and np.all(np.isfinite(result.x))
                    and np.isfinite(wls_init_obj)
                    and (not _hub_me_disproved)
                    and (
                        (bool(result.converged) and hub_me_wls_obj > max(1.5 * wls_init_obj + 10.0, wls_init_obj + 50.0))
                        or (hub_me_wls_obj > max(5.0 * wls_init_obj + 100.0, wls_init_obj + 500.0))
                    )
                )
                if _hub_me_degraded:
                    _restore_me_fluid_states(snap_hub_fl0)
                else:
                    hub_me_res.objective = hub_me_wls_obj
                    hub_me_res.gain = None
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_factor_snapshot = None
                    self._last_estimate_aat_runtime = None
                    if getattr(self, "_bdr_shared_aat_holder", None) is not None:
                        _sh_hm0 = self._bdr_shared_aat_holder
                        if isinstance(_sh_hm0, dict):
                            _s_hm0 = _sh_hm0.get("solver")
                            if _s_hm0 is not None and hasattr(_s_hm0, "invalidate_cached_factor"):
                                _s_hm0.invalidate_cached_factor()
                        elif hasattr(_sh_hm0, "invalidate_cached_factor"):
                            _sh_hm0.invalidate_cached_factor()
                    hub_me_res._from_huber_warmup = True
                    hub_me_res._wls_init_obj = wls_init_obj
                    result = hub_me_res
            else:
                _restore_me_fluid_states(snap_hub_fl0)
        if remove_limit <= 0 or (not result.converged and not (result.observability.observable and np.isfinite(result.objective))):
            return result, removed

        blocked_global_rows: set = set()
        structural_protected_rows: set = set()
        reanchored_me_global_rows: set = set()
        tried_reanchor_me_global_rows: set = set()
        need_identify = True
        bad_items: List[BadDataItem] = []
        normalized = np.empty(0, dtype=np.float64)
        col_degrees: Optional[np.ndarray] = None
        local_to_item: Dict[int, BadDataItem] = {}
        unconverged_streak = 0 if (result.converged or bool(getattr(result, "_iter_capped", False))) else 1
        unconverged_total_rounds = 0 if (result.converged or bool(getattr(result, "_iter_capped", False))) else 1
        failed_trial_solves = 0
        consecutive_me_rejected = 0
        me_rescue_rounds = 0
        me_flat_rebaseline_tried = False
        me_scale_mem_clear_tries = 0
        orig_me_z = np.asarray(self._multi_energy_z, dtype=np.float64).copy()
        me_mt_arr = np.asarray(self._multi_energy_measurement_table.meas_type_code, dtype=np.int16)

        def _try_me_boundary_node_rescue() -> bool:
            """多能耦合贴墙节点自救：对拉死电压至上/下界的极端离群真实 V 测点安全降权至 1e-4 并平启动重估。"""
            nonlocal result, need_identify, unconverged_streak, unconverged_total_rounds, failed_trial_solves
            if (
                result.converged
                or not v_cols_me.size
                or result.x is None
                or result.H is None
                or result.residual is None
                or not is_sparse_matrix(result.H)
            ):
                return False
            vx = result.x[v_cols_me]
            v_lo_p = float(self._effective_voltage_min())
            v_hi_p = float(self.voltage_max)
            ext_v_cols = v_cols_me[(vx <= v_lo_p + 0.02) | (vx >= v_hi_p - 0.02)]
            if not ext_v_cols.size:
                return False
            H_csc = result.H.tocsc()
            downweighted = False
            saved_rescue_rows: Dict[int, Tuple[float, float]] = {}
            for c_val in ext_v_cols.tolist():
                c_i = int(c_val)
                if c_i < 0 or c_i >= H_csc.shape[1]:
                    continue
                for r_l in H_csc.indices[H_csc.indptr[c_i] : H_csc.indptr[c_i + 1]]:
                    l_i = int(r_l)
                    if l_i < 0 or l_i >= rows.size:
                        continue
                    g_i = int(rows[l_i])
                    if g_i >= ctrl_start or me_is_pseudo[g_i]:
                        continue
                    if int(me_mt_arr[g_i]) not in VOLTAGE_PSEUDO_MEAS_TYPE_CODES:
                        continue
                    w_cur = float(self._multi_energy_weight[g_i])
                    if w_cur <= 1e-3:
                        continue
                    z_cur = (
                        float(result.z_est[l_i]) + float(result.residual[l_i])
                        if (result.z_est is not None and l_i < result.z_est.size)
                        else 1.0
                    )
                    phys_oob = (z_cur < v_lo_p + 0.02) or (z_cur > v_hi_p - 0.02)
                    if phys_oob or (
                        abs(float(result.residual[l_i])) * np.sqrt(w_cur) > max(2.0 * float(threshold), 8.0)
                    ):
                        # 退化为极弱标称电压伪量测 (V=1.0 pu, w=1e-4)，既保持列覆盖满秩又解除贴墙拉扯
                        if g_i not in saved_rescue_rows:
                            saved_rescue_rows[g_i] = (
                                float(self._multi_energy_weight[g_i]),
                                float(self._multi_energy_z[g_i]),
                            )
                        self._multi_energy_weight[g_i] = 1e-4
                        self._multi_energy_z[g_i] = 1.0
                        downweighted = True
            if not downweighted:
                return False
            init_rescue_obj = float(result.objective) if np.isfinite(result.objective) else np.inf
            if (
                result.residual is not None
                and result.z_est is not None
                and int(result.residual.size) == int(rows.size)
                and int(result.z_est.size) == int(rows.size)
                and np.all(np.isfinite(result.residual))
                and np.all(np.isfinite(result.z_est))
            ):
                r_init_resc = np.asarray(result.residual, dtype=np.float64).copy()
                g_to_l_resc = {int(rows[idx_l]): idx_l for idx_l in range(rows.size)}
                for g_mod in saved_rescue_rows:
                    l_mod = g_to_l_resc.get(int(g_mod))
                    if l_mod is not None:
                        r_init_resc[l_mod] = float(self._multi_energy_z[g_mod]) - float(result.z_est[l_mod])
                w_init_resc = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                init_rescue_obj = 0.5 * float(np.dot(w_init_resc, r_init_resc * r_init_resc))
            snap_rescue_fl = _snapshot_me_fluid_states()
            snap_rescue_me = (
                self._last_factor_snapshot,
                self._last_estimate_cholmod_factor,
                self._last_estimate_linear_factor,
                self._last_estimate_aat_runtime,
                self.multi_energy_estimate_result,
                self.multi_energy_observability_result,
                getattr(self, "_multi_energy_observability_cache", None),
            )

            def _rollback_rescue_me():
                for g_i, (orig_w_r, orig_z_r) in saved_rescue_rows.items():
                    self._multi_energy_weight[g_i] = orig_w_r
                    self._multi_energy_z[g_i] = orig_z_r
                _restore_me_fluid_states(snap_rescue_fl)
                _sh_hr = self._bdr_shared_aat_holder
                if _sh_hr is not None:
                    _sh_sr = _sh_hr.get("solver") if isinstance(_sh_hr, dict) else None
                    if _sh_sr is not None and hasattr(_sh_sr, "invalidate_cached_factor"):
                        _sh_sr.invalidate_cached_factor()
                    self._last_factor_snapshot = None
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_estimate_aat_runtime = None
                else:
                    (
                        self._last_factor_snapshot,
                        self._last_estimate_cholmod_factor,
                        self._last_estimate_linear_factor,
                        self._last_estimate_aat_runtime,
                    ) = snap_rescue_me[:4]
                self.multi_energy_estimate_result = snap_rescue_me[4]
                self.multi_energy_observability_result = snap_rescue_me[5]
                self._multi_energy_observability_cache = snap_rescue_me[6]

            try:
                rescue_res = self._estimate_multi_energy(
                    x0=None,
                    measurement_rows=rows,
                    verbose=verbose,
                    final_diagnostics=True,
                    observability=current_observability,
                    _hint_lm_damping=0.0,
                    _max_iter_cap=min(int(self.max_iter), 36),
                    _skip_terminal_alm=True,
                )
            except BaseException:
                _rollback_rescue_me()
                raise
            resc_obj = float(rescue_res.objective) if np.isfinite(rescue_res.objective) else np.inf
            resc_worsened = np.isfinite(init_rescue_obj) and resc_obj > max(init_rescue_obj * 1.5, init_rescue_obj + 10.0)
            if (not resc_worsened) and (
                rescue_res.converged
                or (
                    np.isfinite(resc_obj)
                    and (
                        not np.isfinite(result.objective)
                        or resc_obj < min(float(result.objective), init_rescue_obj * 1.05 + 1.0e-6)
                    )
                )
            ):
                result = rescue_res
                for g_mod_ok in saved_rescue_rows:
                    reanchored_me_global_rows.add(int(g_mod_ok))
                    me_is_pseudo[int(g_mod_ok)] = True
                need_identify = True
                unconverged_streak = 0
                if result.converged:
                    unconverged_total_rounds = 0
                failed_trial_solves = 0
                me_inc_state["ctx"] = None
                return True
            _rollback_rescue_me()
            return False

        cur_me_struct_rank: Optional[int] = None
        unlocked_me_full_solve = False
        me_round_idx = 0
        me_scale_profile = SEScaleProfile.for_problem(
            int(self.multi_energy_state_count), int(rows.size), multi_solve=True
        )
        auto_large_me_round_cap = (
            64
            if (
                max_remove is None
                and self.params.max_remove is None
                and me_scale_profile.bdr_fluid_round_guard > 0
            )
            else 0
        )
        me_inc_state["ctx"] = None

        def _try_me_feasibility_certificate() -> bool:
            """边界 KKT 物理可行性证书：流体状态贴硬边界时，其上的临界强残差行交由保秩软重锚（不依赖已归零的归一化残差）。"""
            nonlocal result, need_identify, unconverged_streak, consecutive_me_rejected, failed_trial_solves
            nonlocal me_capped_stall_streak, me_micro_stall_streak
            if result is None or result.H is None or result.x is None or result.residual is None:
                return False
            if int(result.residual.size) != int(rows.size):
                return False
            n_me = int(self.multi_energy_state_count)
            lo_me = np.full(n_me, -np.inf, dtype=np.float64)
            hi_me = np.full(n_me, np.inf, dtype=np.float64)
            for fk_c, fest_c in self.fluid_estimators.items():
                sl_c = self.fluid_state_slices.get(fk_c)
                bfn_c = getattr(fest_c, "state_bounds", None)
                if sl_c is None or not callable(bfn_c):
                    continue
                lo_f_c, hi_f_c = bfn_c()
                if lo_f_c.size != (sl_c.stop - sl_c.start):
                    continue
                lo_me[sl_c] = lo_f_c
                hi_me[sl_c] = hi_f_c
                if fest_c.n_potential > 0:
                    pot_sl = slice(sl_c.start, sl_c.start + fest_c.n_potential)
                    pot_sc_me = np.asarray(fest_c.state_base_scales(), dtype=np.float64)[: fest_c.n_potential]
                    lo_me[pot_sl] = np.maximum(
                        lo_me[pot_sl],
                        np.maximum(1.0e-12, float(getattr(fest_c, "CERT_COLLAPSE_RATIO", 1.0e-4)) * pot_sc_me),
                    )
            if not (np.any(np.isfinite(lo_me)) or np.any(np.isfinite(hi_me))):
                return False
            cm_pair_me = self._last_me_critical_mask
            crit_me = cm_pair_me[1] if (isinstance(cm_pair_me, tuple) and len(cm_pair_me) == 2 and cm_pair_me[0] == id(result)) else None
            cur_w_c = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
            rows_loc_c, strength_c = bound_infeasibility_certificate_rows(
                result.H,
                result.residual,
                cur_w_c,
                result.x,
                lo_me,
                hi_me,
                critical_mask=crit_me,
                protected_mask=me_is_pseudo[rows],
            )
            # 混合列式下 PIPE_LAW 将贴边界节点势能列的 KKT 乘子传递至邻接无源支路流量列 q_col
            for fk_mc, fest_mc in self.fluid_estimators.items():
                sl_mc = self.fluid_state_slices.get(fk_mc)
                if sl_mc is None or not fest_mc._mixed_active() or fest_mc.n_potential <= 0 or fest_mc.n_passive_flow <= 0:
                    continue
                pot_x_mc = np.asarray(result.x[sl_mc.start : sl_mc.start + fest_mc.n_potential], dtype=np.float64)
                lo_p_mc = lo_me[sl_mc.start : sl_mc.start + fest_mc.n_potential]
                hi_p_mc = hi_me[sl_mc.start : sl_mc.start + fest_mc.n_potential]
                tol_lo_mc = 1.0e-12 + 1.0e-6 * np.maximum(np.abs(lo_p_mc), 1.0)
                tol_hi_mc = 1.0e-12 + 1.0e-6 * np.maximum(np.abs(np.where(np.isfinite(hi_p_mc), hi_p_mc, 0.0)), 1.0)
                act_pot_mc = (pot_x_mc <= lo_p_mc + tol_lo_mc) | (np.isfinite(hi_p_mc) & (pot_x_mc >= hi_p_mc - tol_hi_mc))
                if not np.any(act_pot_mc):
                    continue
                pe_mc = fest_mc.network.passive_edge_pos
                inc_mc = act_pot_mc[fest_mc.network.edge_i[pe_mc]] | act_pot_mc[fest_mc.network.edge_j[pe_mc]]
                if not np.any(inc_mc):
                    continue
                H_csc_mc = result.H if getattr(result.H, "format", None) == "csc" else result.H.tocsc()
                usable_mc = (~me_is_pseudo[rows]) & np.isfinite(cur_w_c) & (cur_w_c > 0.0) & np.isfinite(result.residual)
                crit_arr_mc = np.asarray(crit_me, dtype=bool) if (crit_me is not None and np.asarray(crit_me).size == cur_w_c.size) else np.zeros(cur_w_c.size, dtype=bool)
                seen_mc = set(rows_loc_c)
                for pidx_mc in np.flatnonzero(inc_mc).tolist():
                    q_col_mc = int(sl_mc.start) + int(fest_mc.base_passive_flow) + int(pidx_mc)
                    if 0 <= q_col_mc < int(H_csc_mc.shape[1]):
                        rr_qm = H_csc_mc.indices[H_csc_mc.indptr[q_col_mc] : H_csc_mc.indptr[q_col_mc + 1]]
                        vv_qm = H_csc_mc.data[H_csc_mc.indptr[q_col_mc] : H_csc_mc.indptr[q_col_mc + 1]]
                        sup_qm = [int(rq) for rq, vq in zip(rr_qm.tolist(), vv_qm.tolist()) if usable_mc[int(rq)] and vq != 0.0]
                        sole_qm = len(sup_qm) == 1
                        for rq in sup_qm:
                            if sole_qm or bool(crit_arr_mc[rq]):
                                st_qm = float(np.sqrt(cur_w_c[rq]) * abs(result.residual[rq]))
                                if st_qm > float(threshold):
                                    strength_c[rq] = max(float(strength_c[rq]), st_qm)
                                    if rq not in seen_mc:
                                        seen_mc.add(rq)
                                        rows_loc_c.append(rq)
            rows_loc_c = [
                int(lc)
                for lc in rows_loc_c
                if int(rows[int(lc)]) < ctrl_start
                and int(rows[int(lc)]) not in reanchored_me_global_rows
                and int(rows[int(lc)]) not in tried_reanchor_me_global_rows
            ]
            if not rows_loc_c:
                return False
            thr_pair_c = self._last_adaptive_bad_threshold
            row_thr_c = thr_pair_c[2] if (isinstance(thr_pair_c, tuple) and len(thr_pair_c) == 3 and thr_pair_c[0] == id(result)) else None
            pairs_c = select_dominant_critical_outliers_for_reanchor(
                result.H,
                rows_loc_c,
                [],
                strength_c,
                cur_w_c,
                threshold,
                row_thresholds=row_thr_c,
                protected_mask=me_is_pseudo[rows],
                min_eff_ratio=2.5,
                residual=result.residual,
            )
            if not pairs_c:
                for lc in rows_loc_c:
                    tried_reanchor_me_global_rows.add(int(rows[lc]))
                return False
            ext_m_c = (me_mt_arr[rows] != MEAS_TYPE_PIPE_LAW) & (me_mt_arr[rows] != MEAS_TYPE_REG_LAW)
            prev_obj_c = (
                0.5 * float(np.dot(cur_w_c[ext_m_c], result.residual[ext_m_c] ** 2))
                if (result.residual is not None and result.residual.size == rows.size and np.any(ext_m_c))
                else (float(result.objective) if np.isfinite(result.objective) else np.inf)
            )
            prev_w_c = {int(rows[lp]): float(self._multi_energy_weight[int(rows[lp])]) for lp, _ in pairs_c}
            prev_z_c = {int(rows[lp]): float(self._multi_energy_z[int(rows[lp])]) for lp, _ in pairs_c}
            prev_pseudo_c = {int(rows[lp]): bool(me_is_pseudo[int(rows[lp])]) for lp, _ in pairs_c}
            n_removed_before_c = len(removed)
            # 证书后补伪量测（零压降先验）：度为 1 的塌陷叶子管段上的不可行临界流量量测，
            # 以伪量测 q = 0（伪量测权重、受保护）替代，其唯一解 Δ = 0 使叶子压力回到所接节点，不借用任何真值 / 标称负荷
            tbl_me_c = self._multi_energy_measurement_table
            mt_all_c = np.asarray(tbl_me_c.meas_type_code, dtype=np.int16)
            flow_codes_c = tuple(int(MEAS_TYPE_CODES[k]) for k in ("FLOW", "FLOW_FROM", "FLOW_TO") if k in MEAS_TYPE_CODES)
            H_c_csr = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
            leaf_cols_c = set()
            for fk_l, fest_l in self.fluid_estimators.items():
                sl_l = self.fluid_state_slices.get(fk_l)
                if sl_l is None or fest_l.n_potential <= 0:
                    continue
                try:
                    deg_l = np.diff(fest_l.network.incidence.tocsr().indptr)
                except Exception:
                    continue
                pot_l = result.x[sl_l.start : sl_l.start + fest_l.n_potential]
                lo_l = lo_me[sl_l.start : sl_l.start + fest_l.n_potential]
                coll_mask_l = (deg_l[: pot_l.size] == 1) & (pot_l <= lo_l * (1.0 + 1.0e-9) + 1.0e-12)
                coll_l = np.flatnonzero(coll_mask_l)
                leaf_cols_c.update(int(sl_l.start + c) for c in coll_l.tolist())
                if fest_l._mixed_active() and fest_l.n_passive_flow > 0 and coll_l.size > 0:
                    pe_l = fest_l.network.passive_edge_pos
                    inc_leaf_e = coll_mask_l[fest_l.network.edge_i[pe_l]] | coll_mask_l[fest_l.network.edge_j[pe_l]]
                    for pidx_l in np.flatnonzero(inc_leaf_e).tolist():
                        leaf_cols_c.add(int(sl_l.start + fest_l.base_passive_flow + pidx_l))
            pseudo_w_c = float(self.pseudo_measurement_weight_pq)
            ts_code_c = int(MEAS_TYPE_CODES.get("T_SUPPLY", -9999))
            tr_code_c = int(MEAS_TYPE_CODES.get("T_RETURN", -9999))
            t_exp_code_c = int(MEAS_TYPE_CODES.get("TEMPERATURE", -9999))
            h_code_c = int(MEAS_TYPE_CODES.get("ENTHALPY", -9999))
            reanchored_before_c = set(reanchored_me_global_rows)
            # 预构建热网温度与蒸汽网比焓邻域辅助映射，用于活跃盒约束（Active Box-KKT）下伪临界行的客观物理裁决
            heat_box_ctx_c: List[Tuple[slice, slice, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
            steam_box_ctx_c: List[Tuple[slice, slice, Any, np.ndarray, float]] = []
            for fk_ht, fest_ht in self.fluid_estimators.items():
                sl_ht_s = self.fluid_state_slices.get(fk_ht)
                sl_ht_m = self.fluid_measurement_slices.get(fk_ht)
                if sl_ht_s is None or sl_ht_m is None:
                    continue
                net_ht = fest_ht.network
                if bool(getattr(net_ht, "steam", False)):
                    bh_st = int(fest_ht.base_enthalpy)
                    sc_st = int(fest_ht.state_count)
                    if sc_st > bh_st:
                        h_nodes_st = np.asarray(result.x[sl_ht_s.start + bh_st : sl_ht_s.start + sc_st], dtype=np.float64)
                        med_h_st = float(np.median(h_nodes_st)) if h_nodes_st.size else 3000.0
                        mad_h_st = (
                            max(1.4826 * float(np.median(np.abs(h_nodes_st - med_h_st))), 5.0)
                            if h_nodes_st.size
                            else 5.0
                        )
                        steam_box_ctx_c.append((sl_ht_s, sl_ht_m, fest_ht, h_nodes_st, mad_h_st))
                if not bool(getattr(net_ht, "thermal", False)):
                    continue
                bt_ht = int(fest_ht.base_temperature)
                bh_ht = int(fest_ht.base_enthalpy)
                if bh_ht <= bt_ht:
                    continue
                t_state_ht = np.asarray(result.x[sl_ht_s.start + bt_ht : sl_ht_s.start + bh_ht], dtype=np.float64)
                ts_idx_ht = np.asarray(net_ht.supply_temperature_state_by_node, dtype=np.int64)
                tr_idx_ht = np.asarray(net_ht.return_temperature_state_by_node, dtype=np.int64)
                exp_ret_ht = np.asarray(getattr(net_ht, "node_explicit_return", np.zeros(ts_idx_ht.size, dtype=bool)), dtype=bool)
                imp_mask_ht = (~exp_ret_ht) & (ts_idx_ht != tr_idx_ht)
                ts_nodes_ht = t_state_ht[ts_idx_ht]
                tr_nodes_ht = t_state_ht[tr_idx_ht]
                ts_stat_ht = ts_nodes_ht[imp_mask_ht] if np.any(imp_mask_ht) else ts_nodes_ht
                tr_stat_ht = tr_nodes_ht[imp_mask_ht] if np.any(imp_mask_ht) else tr_nodes_ht
                med_ts_ht = float(np.median(ts_stat_ht)) if ts_stat_ht.size else 80.0
                med_tr_ht = float(np.median(tr_stat_ht)) if tr_stat_ht.size else 50.0
                mad_ts_ht = (
                    max(1.4826 * float(np.median(np.abs(ts_stat_ht - med_ts_ht))), 1.0)
                    if ts_stat_ht.size
                    else 1.0
                )
                mad_tr_ht = (
                    max(1.4826 * float(np.median(np.abs(tr_stat_ht - med_tr_ht))), 1.0)
                    if tr_stat_ht.size
                    else 1.0
                )
                heat_box_ctx_c.append(
                    (sl_ht_s, sl_ht_m, fest_ht, ts_nodes_ht, tr_nodes_ht, ts_idx_ht, tr_idx_ht, mad_ts_ht, mad_tr_ht)
                )
            for lp, nw in pairs_c:
                gr = int(rows[lp])
                reanchored_me_global_rows.add(gr)
                row_cols_c = set(int(c) for c in H_c_csr.indices[H_c_csr.indptr[lp] : H_c_csr.indptr[lp + 1]].tolist())
                mt_gr_c = int(mt_all_c[gr])
                handled_thermal_box_c = False
                if (
                    heat_box_ctx_c
                    and mt_gr_c in (ts_code_c, tr_code_c, t_exp_code_c)
                    and float(strength_c[lp]) >= max(10.0, 3.0 * float(threshold))
                ):
                    z_meas_c = float(self._multi_energy_z[gr])
                    for (
                        sl_ht_s,
                        sl_ht_m,
                        fest_ht,
                        ts_nodes_ht,
                        tr_nodes_ht,
                        ts_idx_ht,
                        tr_idx_ht,
                        mad_ts_ht,
                        mad_tr_ht,
                    ) in heat_box_ctx_c:
                        if not (int(sl_ht_m.start) <= gr < int(sl_ht_m.stop)):
                            continue
                        bt_ht = int(fest_ht.base_temperature)
                        bh_ht = int(fest_ht.base_enthalpy)
                        t_cols_hit = [
                            c for c in row_cols_c if (int(sl_ht_s.start) + bt_ht) <= c < (int(sl_ht_s.start) + bh_ht)
                        ]
                        if len(t_cols_hit) != 1:
                            continue
                        t_col_g = int(t_cols_hit[0])
                        t_loc_idx = t_col_g - (int(sl_ht_s.start) + bt_ht)
                        is_tr_meas = mt_gr_c == tr_code_c
                        match_nodes = np.flatnonzero((tr_idx_ht if is_tr_meas else ts_idx_ht) == t_loc_idx)
                        if match_nodes.size == 0:
                            continue
                        node_p_ht = int(match_nodes[0])
                        lo_col_ht = float(lo_me[t_col_g])
                        hi_col_ht = float(hi_me[t_col_g])
                        net_ht = fest_ht.network
                        is_explicit_ret_node = bool(
                            getattr(net_ht, "node_explicit_return", None) is not None
                            and node_p_ht < len(net_ht.node_explicit_return)
                            and net_ht.node_explicit_return[node_p_ht]
                        ) or (int(ts_idx_ht[node_p_ht]) == int(tr_idx_ht[node_p_ht]))
                        # 铁证 2：1 跳拓扑邻域与全网鲁棒一致性检验（先过滤合法节点下标，避免越界）
                        ei_ht = np.asarray(net_ht.edge_i, dtype=np.int64)
                        ej_ht = np.asarray(net_ht.edge_j, dtype=np.int64)
                        nb_nodes_ht = np.unique(
                            np.concatenate((ej_ht[ei_ht == node_p_ht], ei_ht[ej_ht == node_p_ht]))
                        )
                        ref_arr_ht = tr_nodes_ht if is_tr_meas else ts_nodes_ht
                        opp_arr_ht = ts_nodes_ht if is_tr_meas else tr_nodes_ht
                        mad_ref_ht = mad_tr_ht if is_tr_meas else mad_ts_ht
                        mad_opp_ht = mad_ts_ht if is_tr_meas else mad_tr_ht
                        nb_nodes_ht = nb_nodes_ht[
                            (nb_nodes_ht != node_p_ht)
                            & (nb_nodes_ht >= 0)
                            & (nb_nodes_ht < ref_arr_ht.size)
                        ]
                        nb_vals_ht = ref_arr_ht[nb_nodes_ht] if nb_nodes_ht.size else np.empty(0, dtype=np.float64)
                        t_nb_med = float(np.median(nb_vals_ht)) if nb_vals_ht.size else float(np.median(ref_arr_ht))
                        if not np.isfinite(t_nb_med):
                            continue
                        # 铁证 1：仅对隐式双通道节点（ts != tr）且对侧通道自身与邻域一致时，才启用同节点热力学顺序冲突裁决
                        thermo_order_conflict = False
                        if (not is_explicit_ret_node) and mt_gr_c in (ts_code_c, tr_code_c):
                            ts_self = float(ts_nodes_ht[node_p_ht])
                            tr_self = float(tr_nodes_ht[node_p_ht])
                            opp_nb_vals = opp_arr_ht[nb_nodes_ht] if nb_nodes_ht.size else np.empty(0, dtype=np.float64)
                            opp_nb_med = float(np.median(opp_nb_vals)) if opp_nb_vals.size else float(np.median(opp_arr_ht))
                            opp_self = ts_self if is_tr_meas else tr_self
                            opp_trusted = np.isfinite(opp_nb_med) and (abs(opp_self - opp_nb_med) <= max(15.0, 6.0 * mad_opp_ht))
                            if opp_trusted:
                                thermo_order_conflict = (
                                    (is_tr_meas and z_meas_c > ts_self + 5.0)
                                    or ((not is_tr_meas) and z_meas_c < tr_self - 5.0)
                                )
                        isolated_box_outlier = False
                        if np.isfinite(lo_col_ht) and np.isfinite(hi_col_ht) and hi_col_ht > lo_col_ht:
                            margin_ht = max(5.0, 0.08 * (hi_col_ht - lo_col_ht))
                            if (lo_col_ht + margin_ht) <= t_nb_med <= (hi_col_ht - margin_ht):
                                if abs(z_meas_c - t_nb_med) >= max(15.0, 6.0 * mad_ref_ht):
                                    isolated_box_outlier = True
                        if thermo_order_conflict or isolated_box_outlier:
                            t_anchor = t_nb_med
                            if np.isfinite(lo_col_ht) and np.isfinite(hi_col_ht) and hi_col_ht > lo_col_ht + 1.0e-2:
                                t_anchor = float(np.clip(t_anchor, lo_col_ht + 1.0e-3, hi_col_ht - 1.0e-3))
                            try:
                                meas_obj_c = measurement_from_table_row(tbl_me_c, gr)
                                removed.append(
                                    BadDataItem(
                                        measurement=meas_obj_c,
                                        residual=float(result.residual[lp]),
                                        normalized_residual=float(strength_c[lp]),
                                        estimated_value=float(result.z_est[lp]) if result.z_est is not None else float("nan"),
                                        measured_value=z_meas_c,
                                        row_pos=int(lp),
                                    )
                                )
                                removed_global_rows.append(-1)
                            except Exception:
                                pass
                            self._multi_energy_z[gr] = t_anchor
                            self._multi_energy_weight[gr] = min(float(self._multi_energy_weight[gr]), 1.0e-4)
                            me_is_pseudo[gr] = True
                            handled_thermal_box_c = True
                        break
                if (
                    (not handled_thermal_box_c)
                    and steam_box_ctx_c
                    and mt_gr_c in (h_code_c, t_exp_code_c)
                    and float(strength_c[lp]) >= max(10.0, 3.0 * float(threshold))
                ):
                    # 蒸汽比焓/蒸汽温度离散最大值原理 Active Box-KKT 邻域物理裁决（与热网温度同构）：
                    # 单点孤立撞穿蒸汽比焓物理包络且 1-hop 邻域中位比焓位于包络安全内点并偏离显著时，
                    # 客观判定为单度粗差并记入 removed，再以邻域中位比焓（或对应温度）保秩弱锚
                    z_meas_h = float(self._multi_energy_z[gr])
                    for sl_st_s, sl_st_m, fest_st, h_nodes_st, mad_h_st in steam_box_ctx_c:
                        if not (int(sl_st_m.start) <= gr < int(sl_st_m.stop)):
                            continue
                        bh_st = int(fest_st.base_enthalpy)
                        sc_st = int(fest_st.state_count)
                        h_cols_r = [c for c in row_cols_c if (int(sl_st_s.start) + bh_st) <= c < (int(sl_st_s.start) + sc_st)]
                        if len(h_cols_r) != 1:
                            break
                        h_col_g = int(h_cols_r[0])
                        node_p_st = h_col_g - (int(sl_st_s.start) + bh_st)
                        if not (0 <= node_p_st < h_nodes_st.size):
                            break
                        lo_col_st = float(lo_me[h_col_g])
                        hi_col_st = float(hi_me[h_col_g])
                        net_st = fest_st.network
                        ei_st = np.asarray(net_st.edge_i, dtype=np.int64)
                        ej_st = np.asarray(net_st.edge_j, dtype=np.int64)
                        nb_st = np.unique(np.concatenate((ej_st[ei_st == node_p_st], ei_st[ej_st == node_p_st])))
                        nb_st = nb_st[(nb_st != node_p_st) & (nb_st >= 0) & (nb_st < h_nodes_st.size)]
                        nb_vals_st = h_nodes_st[nb_st] if nb_st.size else h_nodes_st
                        h_nb_med = float(np.median(nb_vals_st)) if nb_vals_st.size else 3000.0
                        cp_st = max(float(net_st.medium.heat_capacity), 1.0e-12)
                        t_ref_st = float(net_st.medium.reference_temperature)
                        h_ref_st = float(net_st.medium.reference_enthalpy)
                        z_h_cmp_st = z_meas_h if mt_gr_c == h_code_c else (h_ref_st + (z_meas_h - t_ref_st) * cp_st)
                        if np.isfinite(lo_col_st) and np.isfinite(hi_col_st) and hi_col_st > lo_col_st:
                            margin_st = max(30.0, 0.05 * (hi_col_st - lo_col_st))
                            if (lo_col_st + margin_st) <= h_nb_med <= (hi_col_st - margin_st):
                                if abs(z_h_cmp_st - h_nb_med) >= max(80.0, 6.0 * mad_h_st):
                                    h_anchor = float(np.clip(h_nb_med, lo_col_st + 1.0e-2, hi_col_st - 1.0e-2))
                                    z_anchor_st = h_anchor if mt_gr_c == h_code_c else (t_ref_st + (h_anchor - h_ref_st) / cp_st)
                                    try:
                                        meas_obj_st = measurement_from_table_row(tbl_me_c, gr)
                                        removed.append(
                                            BadDataItem(
                                                measurement=meas_obj_st,
                                                residual=float(result.residual[lp]),
                                                normalized_residual=float(strength_c[lp]),
                                                estimated_value=float(result.z_est[lp]) if result.z_est is not None else float("nan"),
                                                measured_value=z_meas_h,
                                                row_pos=int(lp),
                                            )
                                        )
                                        removed_global_rows.append(-1)
                                    except Exception:
                                        pass
                                    self._multi_energy_z[gr] = z_anchor_st
                                    self._multi_energy_weight[gr] = min(float(self._multi_energy_weight[gr]), 1.0e-4)
                                    me_is_pseudo[gr] = True
                                    handled_thermal_box_c = True
                        break
                if handled_thermal_box_c:
                    continue
                if bool(self.CERT_PSEUDO_PRIOR) and flow_codes_c and mt_gr_c in flow_codes_c and (row_cols_c & leaf_cols_c):
                    try:
                        meas_obj_c = measurement_from_table_row(tbl_me_c, gr)
                        removed.append(
                            BadDataItem(
                                measurement=meas_obj_c,
                                residual=float(result.residual[lp]),
                                normalized_residual=float(strength_c[lp]),
                                estimated_value=float(result.z_est[lp]) if result.z_est is not None else float("nan"),
                                measured_value=float(self._multi_energy_z[gr]),
                                row_pos=int(lp),
                            )
                        )
                        removed_global_rows.append(-1)
                    except Exception:
                        pass
                    self._multi_energy_z[gr] = 0.0
                    self._multi_energy_weight[gr] = min(float(self._multi_energy_weight[gr]), pseudo_w_c)
                    me_is_pseudo[gr] = True
                else:
                    self._multi_energy_weight[gr] = nw
            x0_c, san_c = _guarded_me_warm_start(result.x, rows)
            cap_c = me_scale_profile.resolve_iter_cap(me_scale_profile.bdr_reanchor_iter_cap, int(self.max_iter))
            snap_cert_fl = _snapshot_me_fluid_states()
            try:
                res_c = self._estimate_multi_energy(
                    x0=x0_c,
                    measurement_rows=rows,
                    verbose=verbose,
                    final_diagnostics=True,
                    observability=current_observability,
                    _hint_lm_damping=0.0 if (x0_c is None or san_c) else float(getattr(result, "_final_lm_damping", 0.0)),
                    _max_iter_cap=cap_c,
                    _skip_terminal_alm=True,
                    _allow_bdr_inexact_stop=True,
                )
            except BaseException:
                for gr, old_w in prev_w_c.items():
                    self._multi_energy_weight[gr] = old_w
                for gr, old_z in prev_z_c.items():
                    self._multi_energy_z[gr] = old_z
                for gr, old_p in prev_pseudo_c.items():
                    me_is_pseudo[gr] = old_p
                del removed[n_removed_before_c:]
                del removed_global_rows[n_removed_before_c:]
                reanchored_me_global_rows.intersection_update(reanchored_before_c)
                _restore_me_fluid_states(snap_cert_fl)
                raise
            new_w_c = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
            new_obj_c = (
                0.5 * float(np.dot(new_w_c[ext_m_c], res_c.residual[ext_m_c] ** 2))
                if (res_c.residual is not None and res_c.residual.size == rows.size and np.any(ext_m_c))
                else float(res_c.objective)
            )
            expected_cert_drop_c = max(50.0, 0.5 * len(pairs_c) * (float(threshold) ** 2))
            if (
                np.isfinite(new_obj_c)
                and res_c.x is not None
                and np.all(np.isfinite(res_c.x))
                and (
                    not np.isfinite(prev_obj_c)
                    or new_obj_c < 0.85 * prev_obj_c
                    or (prev_obj_c - new_obj_c) >= expected_cert_drop_c
                )
            ):
                result = res_c
                if result.converged or bool(getattr(result, "_iter_capped", False)):
                    unconverged_streak = 0
                me_capped_stall_streak = 0
                me_micro_stall_streak = 0
                consecutive_me_rejected = 0
                failed_trial_solves = 0
                me_inc_state["ctx"] = None
                need_identify = True
                return True
            for gr, old_w in prev_w_c.items():
                self._multi_energy_weight[gr] = old_w
            for gr, old_z in prev_z_c.items():
                self._multi_energy_z[gr] = old_z
            for gr, old_p in prev_pseudo_c.items():
                me_is_pseudo[gr] = old_p
            del removed[n_removed_before_c:]
            del removed_global_rows[n_removed_before_c:]
            reanchored_me_global_rows.intersection_update(reanchored_before_c)
            _restore_me_fluid_states(snap_cert_fl)
            return False

        me_micro_stall_streak = 0
        me_clean_under_tiny_streak = 0
        me_capped_stall_streak = 0
        me_cert_early_rounds = 0
        last_me_abs_drop = 0.0
        me_fast_screen_used = False
        me_need_final_full_verify = False
        me_global_row_thr = np.full(int(self.multi_energy_measurement_count), np.nan, dtype=np.float64)
        me_global_group_ids: Optional[np.ndarray] = None
        last_me_removed_locals: Optional[List[int]] = None
        # 分桶 Cauchy-Lorentz 割线凸化稳健求解（终轮兜底与循环内未收敛稳健补救共用，按调用时刻的 rows 动态绑定）
        def _me_secant_core(
            seed_res: EstimateResult,
            *,
            final_unbounded: bool = False,
            unbounded_last: bool = False,
        ) -> EstimateResult:
            if (
                seed_res.converged
                or seed_res.x is None
                or not np.all(np.isfinite(seed_res.x))
                or seed_res.residual is None
                or seed_res.residual.size != rows.size
            ):
                return seed_res
            w_rows_cur = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
            sub_tbl_sec = measurement_table_take(self._multi_energy_measurement_table, rows)
            st_rows_cur = measurement_table_status_code(sub_tbl_sec)
            mt_rows_cur = np.asarray(sub_tbl_sec.meas_type_code, dtype=np.int16)
            dt_rows_cur = np.asarray(sub_tbl_sec.device_type_code, dtype=np.int16)
            ctrl_s_sec = int(self.multi_energy_control_measurement_slice.start)
            eq_mt_codes_sec = tuple(
                c
                for c in (
                    MEAS_TYPE_FLOW_BALANCE,
                    MEAS_TYPE_P_LOSS_BALANCE,
                    MEAS_TYPE_PIPE_LAW,
                    MEAS_TYPE_REG_LAW,
                    MEAS_TYPE_CODES.get("TS_BALANCE"),
                    MEAS_TYPE_CODES.get("TR_BALANCE"),
                    MEAS_TYPE_CODES.get("H_BALANCE"),
                )
                if c is not None
            )
            non_zi_sec = (
                (rows < ctrl_s_sec)
                & (~np.isin(mt_rows_cur, eq_mt_codes_sec))
                & (~np.isin(dt_rows_cur, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance)))
            )
            real_sec_me = non_zi_sec & (st_rows_cur != MEAS_STATUS_PSEUDO) & (w_rows_cur > 0.0) & (w_rows_cur <= 1.0e7)
            if int(np.count_nonzero(real_sec_me)) < 4:
                return seed_res
            stat_sec_me = real_sec_me
            saved_rows_w = w_rows_cur.copy()
            w_work_me = w_rows_cur.copy()
            cur_x_me = seed_res.x
            cur_r_me = seed_res.residual
            out_res_me = seed_res
            snap_sec_me_init = _snapshot_me_fluid_states()
            sec_me_improved = False
            try:
                c_mult_seq = (1.8,) if final_unbounded else (3.8, 2.5, 1.8)
                sec_idx_me = np.flatnonzero(real_sec_me)
                wb_me = np.floor(np.log10(np.maximum(saved_rows_w[sec_idx_me], 1.0e-12))).astype(np.int64)
                for stg_me_i, c_mult_me in enumerate(c_mult_seq):
                    w_prev_me = w_work_me.copy()
                    if not build_bucketed_cauchy_secant_weights(
                        w_work_me,
                        cur_r_me,
                        sec_idx_me,
                        c_mult_me,
                        bucket_width=1.0,
                        min_bucket_size=4,
                        min_atten=1.0e-6,
                        stat_mask=stat_sec_me,
                        fallback_global=True,
                        fixed_bucket_ids=wb_me,
                    ):
                        break
                    snap_stg_me = _snapshot_me_fluid_states()
                    self._multi_energy_weight[rows] = w_work_me
                    _handoff_me = (
                        False
                        if (final_unbounded or (unbounded_last and stg_me_i >= len(c_mult_seq) - 1))
                        else (2 if stg_me_i < 2 else 3)
                    )
                    sec_me_fin = self._estimate_multi_energy(
                        x0=cur_x_me,
                        measurement_rows=rows,
                        verbose=verbose,
                        final_diagnostics=True,
                        observability=current_observability,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=None,
                        _skip_terminal_alm=True,
                        _allow_bdr_inexact_stop=False,
                        _allow_curvature_stall_handoff=_handoff_me,
                    )
                    if sec_me_fin.residual is not None and sec_me_fin.residual.size == saved_rows_w.size:
                        sec_me_fin.objective = float(
                            self._weighted_objective(saved_rows_w, sec_me_fin.residual)
                        )
                    _sec_tbl_m = getattr(sec_me_fin, "measurement_table", None)
                    if (
                        _sec_tbl_m is not None
                        and getattr(_sec_tbl_m, "weight", None) is not None
                        and int(np.asarray(_sec_tbl_m.weight).size) == int(saved_rows_w.size)
                    ):
                        _sec_tbl_m.weight = saved_rows_w.copy()
                    # 割线降权结果对应的 gain/因子与原始权重口径不一致，禁止下游与原始权重混算杠杆率
                    sec_me_fin.gain = None
                    sec_me_fin._factor_deferred = True
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_factor_snapshot = None
                    self._last_estimate_aat_runtime = None
                    if self._bdr_shared_aat_holder is not None:
                        _sh_sm = self._bdr_shared_aat_holder
                        if isinstance(_sh_sm, dict):
                            _s_sm = _sh_sm.get("solver")
                            if _s_sm is not None and hasattr(_s_sm, "invalidate_cached_factor"):
                                _s_sm.invalidate_cached_factor()
                        elif hasattr(_sh_sm, "invalidate_cached_factor"):
                            _sh_sm.invalidate_cached_factor()
                    if sec_me_fin.converged:
                        sec_me_fin._robust_reweighted_converged = True
                        out_res_me = sec_me_fin
                        sec_me_improved = True
                        break
                    if (
                        sec_me_fin.x is not None
                        and np.all(np.isfinite(sec_me_fin.x))
                        and sec_me_fin.residual is not None
                        and np.isfinite(sec_me_fin.objective)
                        and (not np.isfinite(out_res_me.objective) or sec_me_fin.objective < out_res_me.objective)
                    ):
                        cur_x_me = sec_me_fin.x
                        cur_r_me = sec_me_fin.residual
                        out_res_me = sec_me_fin
                        sec_me_improved = True
                    else:
                        w_work_me = w_prev_me
                        _restore_me_fluid_states(snap_stg_me)
                if not sec_me_improved:
                    _restore_me_fluid_states(snap_sec_me_init)
            finally:
                self._multi_energy_weight[rows] = saved_rows_w
            return out_res_me

        me_defer_recov = 0
        me_defer_exact_failed = False
        me_defer_last_rob_obj = float("inf")
        me_exact_exit_refinements = 0
        me_spurious_flat_escape_tried = False
        # 缓存最近一次针对 (len(removed), id(result)) 执行过的无截断终端精算及其流体状态快照，
        # 避免 _try_me_exact_alm_before_exit 回滚或采纳后立刻在主循环外重复空跑一模一样的热启满迭代
        me_last_exact_exit_cache: Optional[Tuple[int, int, EstimateResult, Optional[Dict[str, Any]]]] = None

        def _try_me_exact_alm_before_exit() -> bool:
            """退出 BDR 主循环前，若当前解曾跳过终端 ALM 精确投影或受迭代步数截断，先精算复核再决定退出。"""
            nonlocal result, need_identify, me_fast_screen_used, me_need_final_full_verify, me_exact_exit_refinements, me_last_exact_exit_cache
            if me_exact_exit_refinements >= 2:
                return False
            if (
                me_last_exact_exit_cache is not None
                and me_last_exact_exit_cache[0] == len(removed)
                and me_last_exact_exit_cache[1] == id(result)
            ):
                return False
            need_alm_proj = bool(getattr(result, "_alm_skipped", False))
            need_full_solve = bool(getattr(result, "_iter_capped", False)) or (not result.converged)
            if not (need_alm_proj or need_full_solve):
                return False
            me_exact_exit_refinements += 1
            prev_r = None if result.residual is None else np.asarray(result.residual, dtype=np.float64).copy()
            prev_w = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
            real_m_prev = (prev_w > 0.5) & (~me_is_pseudo[rows])
            prev_med_wr = (
                float(np.median(np.sqrt(prev_w[real_m_prev]) * np.abs(prev_r[real_m_prev])))
                if (prev_r is not None and prev_r.size == prev_w.size and np.any(real_m_prev))
                else np.nan
            )
            snap_ex_me = _snapshot_me_fluid_states()
            # 若当前解已收敛仅缺终端 ALM 投影，限制热启复算最多 20 步（已收敛点 1~3 步即可进入 ALM 投影），避免 200 步空转
            alm_only_cap = 20 if (result.converged and (not need_full_solve)) else None
            ex_res = self._estimate_multi_energy(
                x0=_guarded_me_warm_start(result.x, rows)[0] if result.x is not None else None,
                measurement_rows=rows,
                verbose=verbose,
                final_diagnostics=True,
                observability=current_observability,
                _max_iter_cap=alm_only_cap,
                _skip_terminal_alm=False,
                _allow_bdr_inexact_stop=False,
            )
            ex_me_bad = (
                ex_res.x is None
                or not np.all(np.isfinite(ex_res.x))
                or not np.isfinite(ex_res.objective)
                or (result.converged and (not ex_res.converged))
                or (
                    (not result.converged)
                    and (not ex_res.converged)
                    and np.isfinite(result.objective)
                    and ex_res.objective > result.objective * 1.05 + 1e-6
                )
            )
            if ex_me_bad:
                # 仅无截断 (alm_only_cap is None) 失败结果才写入无截断缓存；回滚时同步清空多能/电侧脏因子缓存
                if alm_only_cap is None:
                    snap_ex_after = _snapshot_me_fluid_states()
                    me_last_exact_exit_cache = (len(removed), id(result), ex_res, snap_ex_after)
                _restore_me_fluid_states(snap_ex_me)
                self._last_factor_snapshot = None
                self._last_estimate_cholmod_factor = None
                self._last_estimate_linear_factor = None
                self._last_estimate_aat_runtime = None
                return False
            prev_obj_ex = float(result.objective) if np.isfinite(result.objective) else np.inf
            result = ex_res
            if alm_only_cap is None or bool(ex_res.converged):
                me_last_exact_exit_cache = (len(removed), id(result), result, None)
            cur_r = None if result.residual is None else np.asarray(result.residual, dtype=np.float64)
            # 若精算/ALM 投影显著降低了非保护量测的残差中位数（证明此前系半成品等式违约伪残差污染），释放脏尺度记忆
            changed_meaningfully = True
            if (
                prev_r is not None
                and cur_r is not None
                and cur_r.size == prev_w.size
                and np.any(real_m_prev)
                and np.isfinite(prev_med_wr)
            ):
                cur_med_wr = float(np.median(np.sqrt(prev_w[real_m_prev]) * np.abs(cur_r[real_m_prev])))
                if cur_med_wr < 0.85 * prev_med_wr or (
                    len(removed) == 0 and not np.allclose(prev_r, cur_r, rtol=1e-4, atol=1e-6)
                ):
                    mem_bdr = self._bdr_bucket_scale_memory
                    if isinstance(mem_bdr, dict):
                        mem_bdr.clear()
                elif (
                    alm_only_cap is not None
                    and abs(float(result.objective) - prev_obj_ex) <= 1.0e-6 * (abs(prev_obj_ex) + 1.0)
                    and cur_med_wr >= 0.995 * prev_med_wr
                ):
                    changed_meaningfully = False
            me_inc_state["ctx"] = None
            me_fast_screen_used = False
            me_need_final_full_verify = True
            if not changed_meaningfully:
                return False
            need_identify = True
            return True

        def _try_me_spurious_flat_escape() -> bool:
            """删坏后热启动高残差伪局部极小值平启动逃逸：当删去严重粗差后热启残留巨幅目标且 BDR 停转时，
            试探一次全平启动重算，仅当目标函数至少折半（< 0.5x）时采纳并重启新一轮 BDR 辨识。"""
            nonlocal result, need_identify, me_fast_screen_used, me_need_final_full_verify, me_spurious_flat_escape_tried, me_last_exact_exit_cache
            if me_spurious_flat_escape_tried or len(removed) <= 0:
                return False
            if result.x is None or (not np.isfinite(result.objective)):
                return False
            w_cur_sp = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
            n_real_sp = int(np.count_nonzero((w_cur_sp > 0.5) & (~me_is_pseudo[rows])))
            if float(result.objective) <= max(500.0, 25.0 * max(n_real_sp, 1)):
                return False
            me_spurious_flat_escape_tried = True
            snap_sp_me = _snapshot_me_fluid_states()
            try:
                esc_res = self._estimate_multi_energy(
                    x0=self._multi_energy_initial_state(flat=True),
                    measurement_rows=rows,
                    verbose=verbose,
                    final_diagnostics=True,
                    observability=current_observability,
                    _max_iter_cap=None,
                    _skip_terminal_alm=False,
                    _allow_bdr_inexact_stop=False,
                )
            except Exception:
                _restore_me_fluid_states(snap_sp_me)
                self._last_factor_snapshot = None
                self._last_estimate_cholmod_factor = None
                self._last_estimate_linear_factor = None
                self._last_estimate_aat_runtime = None
                return False
            if (
                esc_res.x is None
                or (not np.all(np.isfinite(esc_res.x)))
                or (not np.isfinite(esc_res.objective))
                or (result.converged and (not esc_res.converged))
                or float(esc_res.objective) >= 0.5 * float(result.objective)
            ):
                _restore_me_fluid_states(snap_sp_me)
                self._last_factor_snapshot = None
                self._last_estimate_cholmod_factor = None
                self._last_estimate_linear_factor = None
                self._last_estimate_aat_runtime = None
                return False
            result = esc_res
            me_last_exact_exit_cache = (len(removed), id(result), result, None)
            mem_bdr = self._bdr_bucket_scale_memory
            if isinstance(mem_bdr, dict):
                mem_bdr.clear()
            me_inc_state["ctx"] = None
            me_fast_screen_used = False
            me_need_final_full_verify = True
            need_identify = True
            return True

        try:
            while len(removed) < burst_remove_limit:
                if bdr_defer_unconv_enabled("me") and (not result.converged):
                    # 未收敛态不依据未收敛残差删除：先执行无截断、无早停精确求解，仍不收敛则分桶割线稳健求解；
                    # 对齐 ac_se.py：稳健收敛目标实质下降时允许续跑清毒（最多 10 轮），停滞 (> 0.97×) 则立即止损。
                    if me_defer_recov >= 10:
                        break
                    me_defer_recov += 1
                    _msec_pre_w = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                    _msec_pre_orig_obj = float("nan")
                    _msec_pre_jdof = float("inf")
                    if (
                        result.residual is not None
                        and int(result.residual.size) == rows.size
                        and np.all(np.isfinite(result.residual))
                    ):
                        _msec_pre_r = np.asarray(result.residual, dtype=np.float64)
                        _msec_pre_orig_obj = 0.5 * float(np.dot(_msec_pre_w, _msec_pre_r * _msec_pre_r))
                        _msec_dof = max(1, int(np.count_nonzero(_msec_pre_w > 0.0)) - int(self.multi_energy_state_count))
                        _msec_pre_jdof = (2.0 * _msec_pre_orig_obj) / float(_msec_dof)
                    if not (me_defer_exact_failed and np.isfinite(_msec_pre_jdof) and _msec_pre_jdof > 20.0):
                        snap_rec_me = _snapshot_me_fluid_states()
                        rec_me = self._estimate_multi_energy(
                            x0=_guarded_me_warm_start(result.x, rows)[0] if result.x is not None else None,
                            measurement_rows=rows,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=current_observability,
                            _hint_lm_damping=float(getattr(result, "_final_lm_damping", 0.0)),
                            _max_iter_cap=None,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if rec_me.converged or (
                            np.isfinite(rec_me.objective)
                            and (not np.isfinite(result.objective) or rec_me.objective < result.objective)
                        ):
                            result = rec_me
                        else:
                            _restore_me_fluid_states(snap_rec_me)
                        if not result.converged:
                            me_defer_exact_failed = True
                        else:
                            me_defer_exact_failed = False
                    if not result.converged:
                        # 无截断精算仍不收敛：分桶割线凸化稳健求解，获得稳健收敛解后再判别（失败无损回滚）
                        if (
                            result.residual is not None
                            and int(result.residual.size) == rows.size
                            and np.all(np.isfinite(result.residual))
                        ):
                            _msec_pre_r = np.asarray(result.residual, dtype=np.float64)
                            _msec_pre_orig_obj = 0.5 * float(np.dot(_msec_pre_w, _msec_pre_r * _msec_pre_r))
                            _msec_dof = max(1, int(np.count_nonzero(_msec_pre_w > 0.0)) - int(self.multi_energy_state_count))
                            _msec_pre_jdof = (2.0 * _msec_pre_orig_obj) / float(_msec_dof)
                        snap_sec_rec = _snapshot_me_fluid_states()
                        sec_rec_me = _me_secant_core(result, unbounded_last=True)
                        if sec_rec_me.converged:
                            result = sec_rec_me
                            if (
                                np.isfinite(_msec_pre_orig_obj)
                                and _msec_pre_jdof < 0.25
                                and result.residual is not None
                                and int(result.residual.size) == rows.size
                                and np.all(np.isfinite(result.residual))
                            ):
                                _msec_new_r = np.asarray(result.residual, dtype=np.float64)
                                _msec_new_orig_obj = 0.5 * float(np.dot(_msec_pre_w, _msec_new_r * _msec_new_r))
                                if _msec_new_orig_obj > 1.35 * _msec_pre_orig_obj + 1.0:
                                    # 低残差密度健康态被改权割线拉崩原始 WLS 目标：禁止拿割线假峰驱动 BDR 误删好量测
                                    break
                        else:
                            _restore_me_fluid_states(snap_sec_rec)
                    if not result.converged:
                        break
                    cur_me_rob_obj = float(result.objective) if np.isfinite(result.objective) else float("inf")
                    if (
                        me_defer_recov >= 4
                        and np.isfinite(me_defer_last_rob_obj)
                        and cur_me_rob_obj > 0.97 * me_defer_last_rob_obj
                    ):
                        break
                    me_defer_last_rob_obj = cur_me_rob_obj
                    me_inc_state["ctx"] = None
                    last_me_removed_locals = None
                    blocked_global_rows.clear()
                    consecutive_me_rejected = 0
                    failed_trial_solves = 0
                    unconverged_streak = 0
                    unconverged_total_rounds = 0
                    need_identify = True
                me_round_idx += 1
                if need_identify:
                    self._bdr_update_scale_memory = bool(
                        result.converged
                        or (
                            not bool(getattr(result, "_from_huber_warmup", False))
                            and (bool(getattr(result, "_iter_capped", False)) or me_round_idx >= 2)
                        )
                    )
                    me_fast_hit_ok = False
                    # 大网多能中间收敛轮快速精准筛查（优先标幺删行增量杠杆传播，回落标幺免费下界+多右端精确回代）
                    prev_me_thr_pair = self._last_adaptive_bad_threshold
                    prev_me_row_thr = None
                    if rows.size > 0:
                        cand_g_thr = me_global_row_thr[rows]
                        if np.all(np.isfinite(cand_g_thr)) and np.all(cand_g_thr > 0.0):
                            prev_me_row_thr = cand_g_thr
                    snap_me_cur = self._last_factor_snapshot
                    cached_me_fac = (
                        snap_me_cur.get_factor(result.H, require_unscaled_undamped=True)
                        if isinstance(snap_me_cur, SolveFactorSnapshot)
                        else None
                    )
                    if cached_me_fac is None:
                        cached_me_pair = self._last_estimate_cholmod_factor
                        cached_me_fac = extract_bound_factor(cached_me_pair, result.H)
                    if (
                        me_scale_profile.fast_init_screen_enabled
                        and me_round_idx >= 2
                        and not me_need_final_full_verify
                        and result.converged
                        and result.H is not None
                        and result.residual is not None
                        and cached_me_fac is not None
                        and prev_me_row_thr is not None
                        and int(result.H.shape[0]) == int(rows.size)
                    ):
                        st_sc_me = getattr(result, "_state_base_scales", None)
                        cur_w_fs = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                        tbl_me_fs = self._multi_energy_measurement_table
                        prop_me_holder: List[Any] = []
                        cur_inc_me = me_inc_state["ctx"]
                        inc_dx_me = (
                            (result.x - cur_inc_me["x"])
                            if (
                                cur_inc_me is not None
                                and result.x is not None
                                and cur_inc_me.get("x") is not None
                                and result.x.size == cur_inc_me["x"].size
                            )
                            else None
                        )
                        me_fast_hit_ok, me_fast_screen_used, bad_items_fs, norm_me_fs = run_fast_bdr_screen_stage(
                            H=result.H,
                            residual=result.residual,
                            weights=cur_w_fs,
                            is_protected=me_is_pseudo[rows],
                            factor=cached_me_fac,
                            state_scales=st_sc_me,
                            threshold=float(threshold),
                            row_thresholds=prev_me_row_thr,
                            max_candidates=int(me_scale_profile.screen_primary_cap),
                            active_mask=None,
                            prev_leverage=cur_inc_me["lev"] if cur_inc_me is not None else None,
                            prev_H=cur_inc_me["H"] if cur_inc_me is not None else None,
                            prev_weights=cur_inc_me["w"] if cur_inc_me is not None else None,
                            prev_factor=cur_inc_me["fac"] if cur_inc_me is not None else None,
                            prev_state_scales=cur_inc_me["scales"] if cur_inc_me is not None else None,
                            removed_local_rows=last_me_removed_locals,
                            state_delta_vec=inc_dx_me,
                            allow_fast_final_verify=False,
                            prop_lev_out=prop_me_holder,
                            make_bad_item_fn=lambda lp_int, rn_v: BadDataItem(
                                measurement=(
                                    measurement_from_table_row(tbl_me_fs, int(rows[lp_int]))
                                    if (tbl_me_fs is not None and int(rows[lp_int]) < int(tbl_me_fs.idx.size))
                                    else Measurement(
                                        int(rows[lp_int]),
                                        f"me_row_{int(rows[lp_int])}",
                                        "",
                                        "",
                                        "",
                                        float(self._multi_energy_weight[int(rows[lp_int])]),
                                        True,
                                        float(self._multi_energy_z[int(rows[lp_int])]),
                                    )
                                ),
                                residual=float(result.residual[lp_int]),
                                normalized_residual=rn_v,
                                estimated_value=float(result.z_est[lp_int]) if result.z_est is not None else float("nan"),
                                measured_value=float(self._multi_energy_z[int(rows[lp_int])]),
                                row_pos=lp_int,
                            ),
                        )
                        if me_fast_hit_ok:
                            bad_items = bad_items_fs
                            if norm_me_fs is not None:
                                normalized = norm_me_fs
                            if bad_items:
                                prev_me_scalar_thr = (
                                    float(prev_me_thr_pair[1])
                                    if (isinstance(prev_me_thr_pair, tuple) and len(prev_me_thr_pair) >= 2)
                                    else float(threshold)
                                )
                                self._last_adaptive_bad_threshold = (obj_id_key(result), prev_me_scalar_thr, prev_me_row_thr)
                                if me_global_group_ids is not None and rows.size > 0:
                                    self._last_adaptive_bad_groups = (obj_id_key(result), me_global_group_ids[rows])
                        if prop_me_holder and prop_me_holder[0] is not None and st_sc_me is not None:
                            me_inc_state["ctx"] = {
                                "lev": prop_me_holder[0],
                                "H": result.H,
                                "w": cur_w_fs.copy(),
                                "fac": cached_me_fac,
                                "scales": np.asarray(st_sc_me, dtype=np.float64).copy(),
                                "x": result.x.copy() if result.x is not None else None,
                            }
                        elif me_fast_hit_ok:
                            # 快筛命中但未产出传播杠杆时立即清空旧基准，杜绝跨轮行数/行号错位
                            me_inc_state["ctx"] = None
                    if not me_fast_hit_ok:
                        bad_items, normalized = self.identify_bad_data(result, threshold)
                        me_fast_screen_used = False
                        me_need_final_full_verify = False
                        cur_thr_p = self._last_adaptive_bad_threshold
                        if (
                            isinstance(cur_thr_p, tuple)
                            and len(cur_thr_p) == 3
                            and cur_thr_p[2] is not None
                            and int(cur_thr_p[2].size) == int(rows.size)
                        ):
                            me_global_row_thr[rows] = np.asarray(cur_thr_p[2], dtype=np.float64)
                        cur_grp_p = self._last_adaptive_bad_groups
                        if (
                            isinstance(cur_grp_p, tuple)
                            and len(cur_grp_p) == 2
                            and cur_grp_p[1] is not None
                            and int(np.asarray(cur_grp_p[1]).size) == int(rows.size)
                        ):
                            grp_arr_cur = np.asarray(cur_grp_p[1])
                            if me_global_group_ids is None:
                                me_global_group_ids = np.empty(
                                    int(self.multi_energy_measurement_count),
                                    dtype=grp_arr_cur.dtype,
                                )
                            me_global_group_ids[rows] = grp_arr_cur
                        me_lev_p = self._last_leverage_cache
                        st_sc_id_me = getattr(result, "_state_base_scales", None)
                        if (
                            isinstance(me_lev_p, tuple)
                            and len(me_lev_p) >= 2
                            and me_lev_p[0] == id(result)
                            and me_lev_p[1] is not None
                            and int(np.asarray(me_lev_p[1]).size) == int(rows.size)
                            and result.H is not None
                            and cached_me_fac is not None
                            and st_sc_id_me is not None
                        ):
                            me_inc_state["ctx"] = {
                                "lev": np.asarray(me_lev_p[1], dtype=np.float64),
                                "H": result.H,
                                "w": np.asarray(self._multi_energy_weight[rows], dtype=np.float64).copy(),
                                "fac": cached_me_fac,
                                "scales": np.asarray(st_sc_id_me, dtype=np.float64).copy(),
                                "x": result.x.copy() if result.x is not None else None,
                            }
                        else:
                            me_inc_state["ctx"] = None
                    last_me_removed_locals = None
                    cur_w = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                    cur_act = np.ones(rows.size, dtype=bool)
                    col_degrees = (
                        compute_active_column_degrees(result.H, cur_act, cur_w)
                        if result.H is not None
                        else None
                    )
                    cur_me_struct_rank = None
                    local_to_item = {int(it.row_pos): it for it in bad_items}
                    need_identify = False
                    # 抢先解除活跃盒约束（Active Box-KKT）伪临界死残差底噪，防止单点贴盒粗差拖死全网目标与 BDR 相对降幅
                    if (
                        me_cert_early_rounds < 4
                        and result.x is not None
                        and result.residual is not None
                        and np.isfinite(result.objective)
                        and float(result.objective) >= 1.0e4
                        and any(
                            bool(getattr(fest_ec.network, "thermal", False))
                            for fest_ec in self.fluid_estimators.values()
                        )
                    ):
                        cm_early = self._last_me_critical_mask
                        crit_early = (
                            cm_early[1]
                            if (isinstance(cm_early, tuple) and len(cm_early) == 2 and cm_early[0] == id(result))
                            else None
                        )
                        if crit_early is not None and int(np.asarray(crit_early).size) == int(rows.size):
                            crit_real_e = (
                                np.asarray(crit_early, dtype=bool)
                                & (rows < ctrl_start)
                                & (~me_is_pseudo[rows])
                                & (cur_w > 0.0)
                            )
                            if np.any(crit_real_e):
                                dead_crit_obj = 0.5 * float(
                                    np.dot(cur_w[crit_real_e], result.residual[crit_real_e] ** 2)
                                )
                                if dead_crit_obj >= max(1.0e4, 0.15 * float(result.objective)):
                                    me_cert_early_rounds += 1
                                    if _try_me_feasibility_certificate():
                                        continue
                if not bad_items:
                    if me_fast_screen_used:
                        me_fast_screen_used = False
                        me_need_final_full_verify = True
                        need_identify = True
                        continue
                    if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                        me_rescue_rounds += 1
                        continue
                    if _try_me_feasibility_certificate():
                        continue
                    if _try_me_exact_alm_before_exit():
                        continue
                    if _try_me_spurious_flat_escape():
                        continue
                    # 污染尺度记忆死锁清盘复检：若前置坏数据风暴把小桶 scale_memory 抬升锁死，导致终态残留
                    # 显著高目标 (J/dof > 2.0) 且无记忆重检可检出确凿强离群项，释放污染记忆并续跑 BDR
                    _cur_mem_me = self._bdr_bucket_scale_memory
                    if (
                        me_scale_mem_clear_tries < 2
                        and result.converged
                        and len(removed) > 0
                        and isinstance(_cur_mem_me, dict)
                        and len(_cur_mem_me) > 0
                        and np.isfinite(result.objective)
                    ):
                        _dof_me_clr = max(1, int(rows.size) - int(self.multi_energy_state_count))
                        _jdof_me_clr = (2.0 * float(result.objective)) / float(_dof_me_clr)
                        if _jdof_me_clr > 2.0:
                            me_scale_mem_clear_tries += 1
                            _saved_mem_me = dict(_cur_mem_me)
                            _saved_upd_me = self._bdr_update_scale_memory
                            try:
                                self._bdr_bucket_scale_memory = {}
                                self._bdr_update_scale_memory = False
                                _chk_items_me, _chk_norm_me = self.identify_bad_data(result, threshold)
                                _chk_thr_p = self._last_adaptive_bad_threshold
                                _chk_rthr = (
                                    _chk_thr_p[2]
                                    if (isinstance(_chk_thr_p, tuple) and len(_chk_thr_p) == 3 and _chk_thr_p[0] == id(result))
                                    else None
                                )
                                _has_strong_unmasked = False
                                for _ci_m in _chk_items_me:
                                    _lp_m = int(_ci_m.row_pos)
                                    if 0 <= _lp_m < rows.size:
                                        _gr_m = int(rows[_lp_m])
                                        if (
                                            _gr_m < ctrl_start
                                            and _gr_m not in blocked_global_rows
                                            and _gr_m not in structural_protected_rows
                                            and not bool(me_is_pseudo[_gr_m])
                                        ):
                                            _rt_m = (
                                                float(_chk_rthr[_lp_m])
                                                if (_chk_rthr is not None and _lp_m < _chk_rthr.size and np.isfinite(_chk_rthr[_lp_m]) and float(_chk_rthr[_lp_m]) > 0.0)
                                                else float(threshold)
                                            )
                                            if float(_ci_m.normalized_residual) >= 1.25 * _rt_m:
                                                _has_strong_unmasked = True
                                                break
                                if _has_strong_unmasked:
                                    bad_items = _chk_items_me
                                    normalized = _chk_norm_me
                                    if _chk_rthr is not None and int(_chk_rthr.size) == int(rows.size):
                                        me_global_row_thr[rows] = np.asarray(_chk_rthr, dtype=np.float64)
                                    self._bdr_update_scale_memory = _saved_upd_me
                                    me_inc_state["ctx"] = None
                                    need_identify = False
                                else:
                                    self._bdr_bucket_scale_memory = _saved_mem_me
                                    self._bdr_update_scale_memory = _saved_upd_me
                            except Exception:
                                self._bdr_bucket_scale_memory = _saved_mem_me
                                self._bdr_update_scale_memory = _saved_upd_me
                            if bad_items:
                                local_to_item = {int(it.row_pos): it for it in bad_items}
                            else:
                                break
                        else:
                            break
                    else:
                        break
                if not bad_items:
                    break

                extreme_only_me = len(removed) >= remove_limit
                severe_burst_only_me = len(removed) >= ext_remove_limit
                cur_me_ext_floor = (
                    compute_robust_outlier_norm_floor(
                        result.residual,
                        np.asarray(self._multi_energy_weight[rows], dtype=np.float64),
                        float(threshold),
                        protected_mask=me_is_pseudo[rows],
                        n_state=int(self.multi_energy_state_count),
                    )
                    if extreme_only_me
                    else ext_norm_floor
                )
                if severe_burst_only_me:
                    cur_me_ext_floor = max(cur_me_ext_floor, 10.0, 2.5 * float(threshold))
                elif extreme_only_me and result.residual is not None:
                    _w_me_fl = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                    _r_me_fl = np.asarray(result.residual, dtype=np.float64).ravel()
                    if _r_me_fl.size == _w_me_fl.size:
                        _m_me_fl = (
                            np.isfinite(_r_me_fl)
                            & np.isfinite(_w_me_fl)
                            & (_w_me_fl > 1e-3)
                            & (_w_me_fl <= 1.0e6)
                            & (~me_is_pseudo[rows])
                        )
                        if np.any(_m_me_fl):
                            _u_me_fl = np.sqrt(_w_me_fl[_m_me_fl]) * np.abs(_r_me_fl[_m_me_fl])
                            _dof_me_fl = max(1, int(rows.size) - int(self.multi_energy_state_count))
                            _chi2_me_fl = float(np.dot(_u_me_fl, _u_me_fl))
                            if _chi2_me_fl / float(_dof_me_fl) > 2.5 and float(np.median(_u_me_fl)) < 0.15:
                                cur_me_ext_floor = min(cur_me_ext_floor, max(3.5, 1.25 * float(threshold)))
                me_thr_pair_cur = self._last_adaptive_bad_threshold
                me_row_thr_cur = (
                    me_thr_pair_cur[2]
                    if (isinstance(me_thr_pair_cur, tuple) and len(me_thr_pair_cur) == 3 and me_thr_pair_cur[0] == id(result))
                    else None
                )
                me_grp_pair_cur = self._last_adaptive_bad_groups
                me_grp_vec_cur = (
                    me_grp_pair_cur[1]
                    if (isinstance(me_grp_pair_cur, tuple) and len(me_grp_pair_cur) == 2 and me_grp_pair_cur[0] == id(result))
                    else None
                )
                _me_bounded_pot_groups = {11, 13, 23, 33, 36, 43, 53, 54, 63}
                cand_locals: List[int] = []
                for item in bad_items:
                    lpos = int(item.row_pos)
                    raw_item_norm = float(item.normalized_residual)
                    rt_raw_me = (
                        float(me_row_thr_cur[lpos])
                        if (me_row_thr_cur is not None and 0 <= lpos < me_row_thr_cur.size)
                        else float(threshold)
                    )
                    row_t_me = rt_raw_me if (np.isfinite(rt_raw_me) and rt_raw_me > 0.0) else float(threshold)
                    eff_q_me = raw_item_norm / max(row_t_me, 1.0e-12)
                    eff_item_norm = raw_item_norm * (float(threshold) / max(row_t_me, 1.0e-12))
                    me_floor_use = (
                        min(cur_me_ext_floor, ext_norm_floor)
                        if abs(row_t_me - float(threshold)) > 1.0e-9 * max(float(threshold), 1.0)
                        else cur_me_ext_floor
                    )
                    if extreme_only_me and eff_item_norm < me_floor_use:
                        is_bounded_pot_hit = (
                            (not severe_burst_only_me)
                            and me_grp_vec_cur is not None
                            and 0 <= lpos < me_grp_vec_cur.size
                            and int(me_grp_vec_cur[lpos]) in _me_bounded_pot_groups
                            and eff_q_me >= 1.15
                        )
                        if not is_bounded_pot_hit:
                            continue
                    if 0 <= lpos < rows.size:
                        grow = int(rows[lpos])
                        if (
                            grow < ctrl_start
                            and grow not in blocked_global_rows
                            and grow not in structural_protected_rows
                            and not bool(me_is_pseudo[grow])
                        ):
                            cand_locals.append(lpos)
                if not cand_locals:
                    if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                        me_rescue_rounds += 1
                        continue
                    if _try_me_feasibility_certificate():
                        continue
                    if (structural_protected_rows - reanchored_me_global_rows) and _try_reanchor_me_critical_outliers([]):
                        continue
                    if _try_me_exact_alm_before_exit():
                        continue
                    if _try_me_spurious_flat_escape():
                        continue
                    break

                if len(cand_locals) >= 2 and result.H is not None and int(result.H.shape[1]) > 0:
                    me_fac_e = self._last_estimate_cholmod_factor
                    me_c_fac = (
                        me_fac_e[1]
                        if (me_fac_e is not None and me_fac_e[0] == id(result.H) and not getattr(me_fac_e[1], "is_woodbury_solver", False))
                        else None
                    )
                    me_lin_p = self._last_estimate_linear_factor
                    me_l_fac = (
                        me_lin_p[1]
                        if (isinstance(me_lin_p, tuple) and len(me_lin_p) == 2 and me_lin_p[0] == id(result) and not getattr(me_lin_p[1], "is_woodbury_solver", False))
                        else me_c_fac
                    )
                    H_for_me_dec = result.H
                    sec_me_cache = self._last_me_bdr_secant_cache
                    if isinstance(sec_me_cache, tuple) and len(sec_me_cache) == 3 and sec_me_cache[0] == id(result):
                        H_for_me_dec = sec_me_cache[1]
                        if sec_me_cache[2] is not None:
                            me_l_fac = sec_me_cache[2]
                    if me_l_fac is not None:
                        me_sc_v = getattr(result, "_state_base_scales", None)
                        me_cur_w_v = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                        me_thr_pair = self._last_adaptive_bad_threshold
                        me_row_thr = (
                            me_thr_pair[2]
                            if (isinstance(me_thr_pair, tuple) and len(me_thr_pair) == 3 and me_thr_pair[0] == id(result))
                            else None
                        )
                        dec_r_me, dec_n_me = decorrelate_bad_data_candidates_one_step(
                            H_for_me_dec,
                            result.residual,
                            me_cur_w_v,
                            cand_locals,
                            [float(normalized[p]) for p in cand_locals],
                            me_l_fac,
                            threshold,
                            is_pseudo=me_is_pseudo[rows],
                            state_scales=(
                                np.asarray(me_sc_v, dtype=np.float64)
                                if (me_sc_v is not None and np.asarray(me_sc_v).size == int(result.H.shape[1]))
                                else None
                            ),
                            row_thresholds=me_row_thr,
                            preserve_exact_unmasked=True,
                        )
                        if dec_r_me.size > 0:
                            cand_locals = [int(p) for p in dec_r_me.tolist()]
                            if dec_n_me.size == dec_r_me.size:
                                normalized = np.array(normalized, dtype=np.float64, copy=True)
                                for _p_dec, _n_dec in zip(cand_locals, dec_n_me.tolist()):
                                    if 0 <= _p_dec < normalized.size and np.isfinite(_n_dec):
                                        normalized[_p_dec] = float(_n_dec)

                def _try_reanchor_me_critical_outliers(
                    usable_loc_list: Sequence[int],
                    crit_locs_override: Optional[Sequence[int]] = None,
                    norm_override: Optional[np.ndarray] = None,
                ) -> bool:
                    """对多能耦合网中不可硬删但经 1-hop 局部主导性认证（或边界 KKT 物理可行性证书）为源头强粗差的临界行执行保秩软重锚。"""
                    nonlocal result, need_identify, unconverged_streak, consecutive_me_rejected, failed_trial_solves
                    norm_use_me = normalized if norm_override is None else np.asarray(norm_override, dtype=np.float64)
                    if result.H is None or norm_use_me.size != rows.size:
                        return False
                    if crit_locs_override is not None:
                        crit_locs = [
                            int(lc)
                            for lc in crit_locs_override
                            if 0 <= int(lc) < rows.size
                            and int(rows[int(lc)]) < ctrl_start
                            and int(rows[int(lc)]) not in reanchored_me_global_rows
                            and int(rows[int(lc)]) not in tried_reanchor_me_global_rows
                        ]
                    else:
                        if not structural_protected_rows:
                            return False
                        g_to_loc = {int(rows[idx_l]): idx_l for idx_l in range(rows.size)}
                        crit_locs = [
                            g_to_loc[gr]
                            for gr in structural_protected_rows
                            if gr in g_to_loc
                            and gr < ctrl_start
                            and gr not in reanchored_me_global_rows
                            and gr not in tried_reanchor_me_global_rows
                        ]
                    if not crit_locs:
                        return False
                    cur_w_loc = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                    re_me_pairs = select_dominant_critical_outliers_for_reanchor(
                        result.H,
                        crit_locs,
                        usable_loc_list,
                        norm_use_me,
                        cur_w_loc,
                        threshold,
                        row_thresholds=me_row_thr_cur,
                        protected_mask=me_is_pseudo[rows],
                        residual=result.residual,
                    )
                    if not re_me_pairs:
                        return False
                    ext_m_re = (me_mt_arr[rows] != MEAS_TYPE_PIPE_LAW) & (me_mt_arr[rows] != MEAS_TYPE_REG_LAW)
                    prev_me_obj = (
                        0.5 * float(np.dot(cur_w_loc[ext_m_re], result.residual[ext_m_re] ** 2))
                        if (result.residual is not None and result.residual.size == rows.size and np.any(ext_m_re))
                        else (float(result.objective) if np.isfinite(result.objective) else np.inf)
                    )
                    prev_g_w = {int(rows[lp_r]): float(self._multi_energy_weight[int(rows[lp_r])]) for lp_r, _ in re_me_pairs}
                    for lp_r, nw_r in re_me_pairs:
                        gr_r = int(rows[lp_r])
                        tried_reanchor_me_global_rows.add(gr_r)
                        self._multi_energy_weight[gr_r] = nw_r
                    warm_re_x0, warm_re_san = _guarded_me_warm_start(result.x, rows)
                    re_me_cap = me_scale_profile.resolve_iter_cap(me_scale_profile.bdr_reanchor_iter_cap, int(self.max_iter))
                    snap_re_fl = _snapshot_me_fluid_states()
                    try:
                        re_me_res = self._estimate_multi_energy(
                            x0=warm_re_x0,
                            measurement_rows=rows,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=current_observability,
                            _hint_lm_damping=0.0 if (warm_re_x0 is None or warm_re_san) else float(getattr(result, "_final_lm_damping", 0.0)),
                            _max_iter_cap=re_me_cap,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=True,
                        )
                    except BaseException:
                        for gr_r, old_w_r in prev_g_w.items():
                            self._multi_energy_weight[gr_r] = old_w_r
                        _restore_me_fluid_states(snap_re_fl)
                        me_inc_state["ctx"] = None
                        raise
                    new_w_re = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                    init_me_obj = (
                        0.5 * float(np.dot(new_w_re[ext_m_re], result.residual[ext_m_re] ** 2))
                        if (
                            result.residual is not None
                            and result.residual.size == rows.size
                            and np.all(np.isfinite(result.residual))
                            and np.any(ext_m_re)
                        )
                        else prev_me_obj
                    )
                    new_me_obj = (
                        0.5 * float(np.dot(new_w_re[ext_m_re], re_me_res.residual[ext_m_re] ** 2))
                        if (re_me_res.residual is not None and re_me_res.residual.size == rows.size and np.any(ext_m_re))
                        else float(re_me_res.objective)
                    )
                    re_me_accept_cap = (
                        max(0.80 * prev_me_obj, min(prev_me_obj - 1.0e-3, init_me_obj * 1.02 + 1.0e-6))
                        if np.isfinite(prev_me_obj)
                        else np.inf
                    )
                    if (
                        np.isfinite(new_me_obj)
                        and re_me_res.x is not None
                        and np.all(np.isfinite(re_me_res.x))
                        and (not np.isfinite(prev_me_obj) or new_me_obj < re_me_accept_cap)
                    ):
                        for lp_r, _ in re_me_pairs:
                            reanchored_me_global_rows.add(int(rows[lp_r]))
                        result = re_me_res
                        if result.converged or bool(getattr(result, "_iter_capped", False)):
                            unconverged_streak = 0
                        consecutive_me_rejected = 0
                        failed_trial_solves = 0
                        me_inc_state["ctx"] = None
                        need_identify = True
                        return True
                    for gr_r, old_w_r in prev_g_w.items():
                        self._multi_energy_weight[gr_r] = old_w_r
                    _restore_me_fluid_states(snap_re_fl)
                    me_inc_state["ctx"] = None
                    return False

                if result.H is not None and col_degrees is not None and cand_locals:
                    usable_me_p, single_deg_me_p = partition_single_degree_critical_rows(
                        result.H,
                        cand_locals,
                        col_degrees,
                    )
                    for sp_i in single_deg_me_p:
                        structural_protected_rows.add(int(rows[cand_locals[sp_i]]))
                    cand_locals = [cand_locals[up_i] for up_i in usable_me_p]
                    if not cand_locals:
                        if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                            me_rescue_rounds += 1
                            continue
                        if _try_me_feasibility_certificate():
                            continue
                        if (structural_protected_rows - reanchored_me_global_rows) and _try_reanchor_me_critical_outliers([]):
                            continue
                        break

                if me_row_thr_cur is not None and me_row_thr_cur.size == normalized.size:
                    cand_eff_ratios = [
                        float(normalized[p])
                        / max(
                            float(me_row_thr_cur[p])
                            if (np.isfinite(me_row_thr_cur[p]) and float(me_row_thr_cur[p]) > 0.0)
                            else float(threshold),
                            1.0e-12,
                        )
                        for p in cand_locals
                    ]
                else:
                    cand_eff_ratios = [float(normalized[p]) / max(float(threshold), 1.0e-12) for p in cand_locals]

                max_q_rem_cur = max(cand_eff_ratios) if cand_eff_ratios else 0.0
                if auto_large_me_round_cap > 0 and (
                    result.converged
                    or bool(getattr(result, "_iter_capped", False))
                    or bool(getattr(result, "_coarse_stopped", False))
                    or me_round_idx > auto_large_me_round_cap
                ):
                    if me_round_idx > auto_large_me_round_cap or (me_round_idx > 25 and max_q_rem_cur < 2.2):
                        break
                if me_clean_under_tiny_streak >= 2:
                    break
                if (
                    (not result.converged)
                    and (
                        (me_round_idx >= 12 and me_micro_stall_streak >= 4)
                        or (
                            bdr_unconv_guard_enabled()
                            and me_round_idx >= 5
                            and me_capped_stall_streak >= 2
                            and not (max_q_rem_cur >= 10.0 and last_me_abs_drop >= 1.0)
                        )
                    )
                ):
                    # 停滞熔断前先排查是否存在未释放的活跃盒约束（Active Box-KKT）伪临界死底噪
                    if _try_me_feasibility_certificate():
                        continue
                    # 多能网限步态连续停滞时移交终轮无截断精算 + 终端 ALM 投影与割线凸化（全尺度一致）
                    break
                if (not result.converged) and me_round_idx >= 12:
                    strong_pairs = [(lp, rq) for lp, rq in zip(cand_locals, cand_eff_ratios) if rq >= 1.35]
                    if not strong_pairs:
                        break
                    cand_locals = [lp for lp, _ in strong_pairs]
                    cand_eff_ratios = [rq for _, rq in strong_pairs]

                _n_strong_me = sum(
                    1 for rq in cand_eff_ratios if rq >= max(1.8, ext_norm_floor / max(float(threshold), 1.0))
                )
                auto_burst_me = (
                    (max_remove is None and self.params.max_remove is None)
                    and me_real_count >= 300
                    and burst_per_round_limit > per_round_limit
                    and _n_strong_me > per_round_limit
                )
                auto_round_burst_me = (
                    (max_remove_per_round is None and getattr(self.params, "max_remove_per_round", None) is None)
                    and (not auto_burst_me)
                    and me_real_count >= 80
                    and _n_strong_me >= max(int(per_round_limit) + 1, 3)
                )
                eff_limit_me = (
                    burst_remove_limit
                    if (severe_burst_only_me or auto_burst_me)
                    else (ext_remove_limit if extreme_only_me else remove_limit)
                )
                eff_round_me = (
                    burst_per_round_limit
                    if auto_burst_me
                    else (
                        max(int(per_round_limit), 6)
                        if auto_round_burst_me
                        else (ext_per_round_limit if extreme_only_me else per_round_limit)
                    )
                )
                remaining = eff_limit_me - len(removed)
                batch_limit = max(1, min(eff_round_me, remaining))
                # 流体势→流物理因果优先级护栏：在气/热/氢/汽/水任一流体域中，若高置信度压力粗差（势变量，
                # 尤其是高权重压力粗差）与同域管道流量（通量变量）同时超阈值，优先清除源头强压力粗差、
                # 本轮暂缓删除易被压差放大连坐的管道流量候选（若流量真坏将在下一轮立刻暴露，零漏检风险）。
                _me_grp_pf = self._last_adaptive_bad_groups
                _me_grp_arr_pf = (
                    _me_grp_pf[1]
                    if (isinstance(_me_grp_pf, tuple) and len(_me_grp_pf) == 2 and _me_grp_pf[0] == id(result))
                    else None
                )
                if _me_grp_arr_pf is not None and _me_grp_arr_pf.size == normalized.size and len(cand_locals) >= 2:
                    _strong_p_domains: Dict[int, float] = {}
                    for _k_pf, _lp_pf in enumerate(cand_locals):
                        _g_pf = int(_me_grp_arr_pf[_lp_pf])
                        if _g_pf >= 20 and (_g_pf % 10) == 1 and cand_eff_ratios[_k_pf] >= 2.5:
                            _dom_pf = _g_pf - 1
                            _w_pf = float(self._multi_energy_weight[int(rows[_lp_pf])])
                            _strong_p_domains[_dom_pf] = max(_strong_p_domains.get(_dom_pf, 0.0), _w_pf)
                    if _strong_p_domains:
                        _defer_flow_idx = set()
                        for _k_pf, _lp_pf in enumerate(cand_locals):
                            _g_pf = int(_me_grp_arr_pf[_lp_pf])
                            if _g_pf >= 20 and (_g_pf % 10) == 2 and (_g_pf - 2) in _strong_p_domains:
                                _dom_pf = _g_pf - 2
                                _w_q = float(self._multi_energy_weight[int(rows[_lp_pf])])
                                _z_q = abs(float(self._multi_energy_z[int(rows[_lp_pf])]))
                                _ze_q = (
                                    abs(float(result.z_est[_lp_pf]))
                                    if (result.z_est is not None and _lp_pf < result.z_est.size)
                                    else _z_q
                                )
                                if _strong_p_domains[_dom_pf] >= 5.0 * max(_w_q, 1e-12) or _ze_q > 5.0 * max(_z_q, 0.05):
                                    _defer_flow_idx.add(_k_pf)
                        if _defer_flow_idx and len(_defer_flow_idx) < len(cand_locals):
                            _kept_pf = [_k for _k in range(len(cand_locals)) if _k not in _defer_flow_idx]
                            cand_locals = [cand_locals[_k] for _k in _kept_pf]
                            cand_eff_ratios = [cand_eff_ratios[_k] for _k in _kept_pf]
                if result.H is not None and len(cand_locals) >= 2 and batch_limit >= 2:
                    # 物理相对偏离因果序保护：当候选池中存在大物理偏离强粗差（相对误差 >=25% 且 |r_N| >= max(12, 3*thr)）时，
                    # 严禁抢先删除物理相对偏离 <5% 的高权主机/联络线测点（防止高权好测点替 10x 巨型粗差背锅引发全网雪崩误杀）
                    if result.z_est is not None and int(np.asarray(result.z_est).size) == int(rows.size):
                        _th_dec_pair = self._last_decoupled_thermal_bad_rows
                        _th_dec_bad_set = (
                            _th_dec_pair[1]
                            if (isinstance(_th_dec_pair, tuple) and len(_th_dec_pair) == 2 and _th_dec_pair[0] == id(result))
                            else set()
                        )
                        _gross_phys_c = []
                        _tiny_rel_c = set()
                        _gross_rn_gate = max(12.0, 3.0 * float(threshold))
                        for _k_cp, _lp_cp in enumerate(cand_locals):
                            if _lp_cp in _th_dec_bad_set:
                                _gross_phys_c.append(_k_cp)
                                continue
                            _gr_cp = int(rows[_lp_cp])
                            _zv_cp = abs(float(self._multi_energy_z[_gr_cp]))
                            _ze_cp = abs(float(result.z_est[_lp_cp]))
                            _rv_cp = abs(float(result.residual[_lp_cp]))
                            _ref_cp = max(_zv_cp, _ze_cp, 1.0)
                            _rel_cp = _rv_cp / _ref_cp
                            _rn_cp = float(normalized[_lp_cp])
                            if _rel_cp >= 0.25 and _rn_cp >= _gross_rn_gate:
                                _gross_phys_c.append(_k_cp)
                            elif _rel_cp < 0.05 and float(self._multi_energy_weight[_gr_cp]) >= 20.0:
                                _tiny_rel_c.add(_k_cp)
                        if _gross_phys_c and _tiny_rel_c:
                            _kept_cp = [_k for _k in range(len(cand_locals)) if _k not in _tiny_rel_c]
                            if _kept_cp:
                                cand_locals = [cand_locals[_k] for _k in _kept_cp]
                                cand_eff_ratios = [cand_eff_ratios[_k] for _k in _kept_cp]
                    me_grp_pair = self._last_adaptive_bad_groups
                    me_grp_cur = (
                        me_grp_pair[1]
                        if (isinstance(me_grp_pair, tuple) and len(me_grp_pair) == 2 and me_grp_pair[0] == id(result))
                        else None
                    )
                    if me_grp_cur is not None and me_grp_cur.size == normalized.size and len(cand_locals) >= 2:
                        if (
                            bdr_unconv_guard_enabled()
                            and (not result.converged)
                            and result.z_est is not None
                            and int(np.asarray(result.z_est).size) == int(rows.size)
                            and len(cand_locals) >= 2
                        ):
                            # 未收敛态交流支路电流幅值因果序保护（与 ac_se / hybrid_electric_se 对齐）
                            _me_dt_all = np.asarray(self._multi_energy_measurement_table.device_type_code, dtype=np.int16)
                            _ac_i_dt_me = tuple(
                                int(c)
                                for c in (
                                    DEVICE_TYPE_CODES.get("ACBranch"),
                                    DEVICE_TYPE_CODES.get("ACTransformer"),
                                    DEVICE_TYPE_CODES.get("ACThreeWindingTransformer"),
                                )
                                if c is not None
                            )
                            _ac_i_mt_me = tuple(
                                int(c)
                                for c in (
                                    MEAS_TYPE_CODES.get("I_FROM"),
                                    MEAS_TYPE_CODES.get("I_TO"),
                                    MEAS_TYPE_CODES.get("I_THIRD"),
                                )
                                if c is not None
                            )
                            if _ac_i_dt_me and _ac_i_mt_me:
                                _ac_i_w_pool = [
                                    float(self._multi_energy_weight[int(rows[lp_m])])
                                    for lp_m in cand_locals
                                    if int(_me_dt_all[int(rows[lp_m])]) in _ac_i_dt_me
                                    and int(me_mt_arr[int(rows[lp_m])]) in _ac_i_mt_me
                                ]
                                _ac_i_w_med = float(np.median(_ac_i_w_pool)) if _ac_i_w_pool else 2.0
                                # 对称对齐 ac_se / hybrid_electric_se：死表归零电流（z <= 1e-4）与高权电流主凶严禁被动保护豁免
                                _non_pass_me_i = [
                                    k_m
                                    for k_m, lp_m in enumerate(cand_locals)
                                    if not (
                                        int(_me_dt_all[int(rows[lp_m])]) in _ac_i_dt_me
                                        and int(me_mt_arr[int(rows[lp_m])]) in _ac_i_mt_me
                                        and float(result.z_est[lp_m]) >= 0.25
                                        and 1.0e-4 < float(self._multi_energy_z[int(rows[lp_m])]) < 0.25 * float(result.z_est[lp_m])
                                        and float(self._multi_energy_weight[int(rows[lp_m])]) < max(50.0, 10.0 * _ac_i_w_med)
                                    )
                                ]
                                if _non_pass_me_i and len(_non_pass_me_i) < len(cand_locals):
                                    cand_locals = [cand_locals[k_m] for k_m in _non_pass_me_i]
                                    cand_eff_ratios = [cand_eff_ratios[k_m] for k_m in _non_pass_me_i]
                        if (not result.converged) and me_round_idx <= 8:
                            # 水-热因果序：未收敛初期若电侧或流体压力/流量通道存在强粗差，暂缓被动对流温度/比焓通道
                            non_adv_me = [
                                k_m
                                for k_m, lp_m in enumerate(cand_locals)
                                if not (int(me_grp_cur[lp_m]) >= 20 and (int(me_grp_cur[lp_m]) % 10) in (3, 4, 6))
                                and cand_eff_ratios[k_m] >= 1.5
                            ]
                            if non_adv_me and max(cand_eff_ratios[k_m] for k_m in non_adv_me) >= 2.0:
                                cand_locals = [cand_locals[k_m] for k_m in non_adv_me]
                                cand_eff_ratios = [cand_eff_ratios[k_m] for k_m in non_adv_me]
                        if len(cand_locals) >= 2 and result.x is not None:
                            H_me_adv = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
                            for fk_adv, fest_adv in self.fluid_estimators.items():
                                if not (fest_adv.network.steam or fest_adv.network.thermal):
                                    continue
                                sl_adv = self.fluid_state_slices.get(fk_adv)
                                if sl_adv is None or len(cand_locals) < 2:
                                    continue
                                kept_me_adv = fest_adv._filter_advective_downstream_swamping(
                                    H_me_adv,
                                    cand_locals,
                                    cand_eff_ratios,
                                    result.residual,
                                    result.x[sl_adv],
                                    col_offset=int(sl_adv.start),
                                )
                                if 0 < len(kept_me_adv) < len(cand_locals):
                                    cand_locals = [cand_locals[k_m] for k_m in kept_me_adv]
                                    cand_eff_ratios = [cand_eff_ratios[k_m] for k_m in kept_me_adv]
                    raw_cand_norms = [float(normalized[p]) for p in cand_locals]
                    has_adv_cand_me = bool(
                        me_grp_cur is not None
                        and me_grp_cur.size == normalized.size
                        and any(int(me_grp_cur[lp_m]) >= 20 and (int(me_grp_cur[lp_m]) % 10) in (3, 4, 6) for lp_m in cand_locals)
                    )
                    use_fast_hops_me = me_real_count >= 300 and (
                        auto_burst_me or (max_remove is None and self.params.max_remove is None)
                    )
                    sel_idx = select_independent_bad_data_batch(
                        result.H,
                        cand_locals,
                        raw_cand_norms,
                        threshold,
                        min_batch_norm=float(threshold),
                        max_batch=batch_limit,
                        min_hops=(
                            2
                            if ((not has_adv_cand_me) and use_fast_hops_me and len(cand_locals) >= 6 and cand_eff_ratios[0] >= 1.2)
                            else 3
                        ),
                        allow_quantile_gate=bool(result.converged),
                        row_thresholds=me_row_thr_cur,
                        group_ids=me_grp_cur,
                    )
                    selected_locals = [cand_locals[k] for k in sel_idx] if sel_idx else [cand_locals[0]]
                else:
                    selected_locals = [cand_locals[0]]

                # 列覆盖可观测性保护：禁止把任意状态列的全部支撑量测删空
                if result.H is not None and col_degrees is not None:
                    safe_pos, _ = filter_batch_preserving_column_coverage(result.H, selected_locals, col_degrees)
                    safe_locals = [selected_locals[k] for k in safe_pos]
                    if not safe_locals:
                        probe = cand_locals[: min(len(cand_locals), 20)]
                        p_pos, _ = filter_batch_preserving_column_coverage(result.H, probe, col_degrees)
                        if p_pos:
                            safe_locals = [probe[p_pos[0]]]
                else:
                    safe_locals = selected_locals
                if not safe_locals:
                    if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                        me_rescue_rounds += 1
                        continue
                    break

                # 横截拟阵基保持批量满秩前置筛选：按需惰性计算基线结构秩，免去无冲突轮次全图二分匹配
                trial_locals = list(safe_locals)
                if result.H is not None and trial_locals:
                    cur_w = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                    cur_act_m = np.ones(rows.size, dtype=bool)
                    if cur_me_struct_rank is None:
                        act_me_base = np.flatnonzero(cur_w > 0.0)
                        H_me_csr = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
                        cur_me_struct_rank = int(sparse_structural_rank(H_me_csr[act_me_base])) if act_me_base.size else 0
                    rank_safe_pos, perm_crit_pos = filter_batch_preserving_structural_rank(
                        result.H,
                        cur_act_m,
                        cur_w,
                        trial_locals,
                        baseline_rank=cur_me_struct_rank,
                        baseline_col_deg=col_degrees,
                    )
                    for pc_i in perm_crit_pos:
                        structural_protected_rows.add(int(rows[trial_locals[pc_i]]))
                    trial_locals = [trial_locals[ps_i] for ps_i in rank_safe_pos]
                if not trial_locals:
                    if _try_reanchor_me_critical_outliers([]):
                        continue
                    # 当前批次全部因结构临界保护转入 structural_protected_rows，并非 WLS 试删失败，
                    # 直接重回主循环过滤其余非临界坏数据候选（直至 cand_locals 耗尽自然退出）。
                    continue

                # 带回滚与有界二分隔离的重估：杜绝 7 级折半重分解空转与 _iter_capped 绕过熔断
                orig_me_locals = list(trial_locals)
                me_batches: List[List[int]] = [orig_me_locals]
                if len(orig_me_locals) >= 4:
                    mid_me = len(orig_me_locals) // 2
                    me_batches.append(orig_me_locals[:mid_me])
                    me_batches.append(orig_me_locals[mid_me:])
                if len(orig_me_locals) >= 2:
                    me_batches.append([orig_me_locals[0]])

                accepted_trial = False
                any_wls_tried_me = False
                snap_me_batch_fl = _snapshot_me_fluid_states()
                for me_b_idx, cur_me_locals in enumerate(me_batches):
                    if me_b_idx > 0:
                        _restore_me_fluid_states(snap_me_batch_fl)
                    trial_locals = cur_me_locals
                    drop_mask = np.ones(rows.size, dtype=bool)
                    drop_mask[trial_locals] = False
                    trial_rows = rows[drop_mask]
                    if not me_scale_profile.bdr_skip_mid_alm:
                        trial_obs = self._multi_energy_observability_analysis(
                            result.x,
                            measurement_rows=trial_rows,
                        )
                        # 保秩判据：若删前基线已因无关零流列暂时缺秩（cur_me_struct_rank < state_count），
                        # 只要本次试删不引起秩进一步下降，不得把无关真坏数据误判为结构临界行
                        base_rk_req = (
                            int(cur_me_struct_rank)
                            if (cur_me_struct_rank is not None and 0 < int(cur_me_struct_rank) < int(self.multi_energy_state_count))
                            else int(self.multi_energy_state_count)
                        )
                        if (not trial_obs.observable) and int(trial_obs.rank) < base_rk_req:
                            if len(trial_locals) == 1:
                                structural_protected_rows.add(int(rows[trial_locals[0]]))
                            continue
                    else:
                        trial_obs = ObservabilityResult(
                            observable=True,
                            rank=int(self.multi_energy_state_count),
                            state_count=int(self.multi_energy_state_count),
                            measurement_count=int(trial_rows.size),
                            deficiency=0,
                            singular_values=np.array([], dtype=np.float64),
                            weak_states=[],
                        )
                    any_wls_tried_me = True
                    # 净化守卫：净化复位若使试探行加权目标恶化 2 倍以上（打破已建立的紧零注入平衡），改用原始温启动点
                    warm_me_x0, warm_me_sanitized = _guarded_me_warm_start(result.x, trial_rows)
                    use_warm = warm_me_x0 is not None
                    # 受控尾段 Woodbury 一步热启动：收敛态小批量精删时先在标幺空间做 1 步精确 Woodbury 预测，仅目标严格改善时采纳
                    if (
                        use_warm
                        and result.converged
                        and not warm_me_sanitized
                        and len(trial_locals) <= min(12, int(me_scale_profile.woodbury_max_rank))
                        and result.H is not None
                        and result.residual is not None
                    ):
                        _wb_snap_me = self._last_factor_snapshot
                        wb_me_fac = (
                            _wb_snap_me.get_factor(result.H, require_unscaled_undamped=True)
                            if isinstance(_wb_snap_me, SolveFactorSnapshot)
                            else extract_bound_factor(self._last_estimate_cholmod_factor, result.H)
                        )
                        wb_me_sc = getattr(result, "_state_base_scales", None)
                        if wb_me_fac is not None and wb_me_sc is not None and np.asarray(wb_me_sc).size == int(result.H.shape[1]):
                            cur_w_wb = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                            w_tr_wb = np.asarray(self._multi_energy_weight[trial_rows], dtype=np.float64)
                            def _wb_apply_me(xc: np.ndarray) -> Optional[np.ndarray]:
                                return self._apply_multi_energy_state_bounds(xc, ref_x=warm_me_x0)
                            def _wb_obj_me(xc: np.ndarray) -> float:
                                z_wb = self._evaluate_multi_energy(xc)[trial_rows]
                                r_wb = self._multi_energy_measurement_residual(z_wb, measurement_rows=trial_rows)
                                return float(np.dot(w_tr_wb, r_wb * r_wb))
                            cand_wb_me = try_scaled_woodbury_tail_warm_start(
                                wb_me_fac,
                                result.H,
                                result.residual,
                                cur_w_wb,
                                trial_locals,
                                wb_me_sc,
                                warm_me_x0,
                                _wb_apply_me,
                                _wb_obj_me,
                            )
                            if cand_wb_me is not None:
                                warm_me_x0 = cand_wb_me
                    hint_damp = (
                        0.0
                        if (not use_warm or warm_me_sanitized)
                        else float(getattr(result, "_final_lm_damping", 0.0))
                    )
                    rem_me_cands = len(cand_locals) - len(trial_locals)
                    top_me_norm = float(normalized[cand_locals[0]]) if cand_locals else 0.0
                    mid_me_cap = (
                        me_scale_profile.resolve_iter_cap(me_scale_profile.bdr_mid_batch_iter_cap, int(self.max_iter))
                        if (
                            ((not result.converged) and me_scale_profile.bdr_fluid_round_guard > 0 and me_scale_profile.bdr_fluid_round_guard <= 32)
                            or (me_round_idx <= 8 and me_scale_profile.bdr_skip_mid_alm and rem_me_cands >= 32)
                            or (
                                rem_me_cands >= 8
                                and top_me_norm >= max(6.0, 1.5 * float(threshold))
                            )
                        )
                        else me_scale_profile.resolve_iter_cap(me_scale_profile.bdr_rescue_iter_cap, int(self.max_iter))
                    )
                    trial_res = self._estimate_multi_energy(
                        x0=warm_me_x0,
                        measurement_rows=trial_rows,
                        verbose=verbose,
                        final_diagnostics=True,
                        observability=trial_obs,
                        _hint_lm_damping=hint_damp,
                        _max_iter_cap=mid_me_cap,
                        _skip_terminal_alm=True,
                        _allow_bdr_inexact_stop=True,
                    )
                    # 在剔除 trial_locals 后的同一剩余行集上统一计算参考目标与试算目标，杜绝跨行集虚低误判
                    keep_ref_mask = np.ones(rows.size, dtype=bool)
                    if trial_locals:
                        keep_ref_mask[trial_locals] = False
                    ref_me_obj = (
                        max(float(result.objective), float(getattr(result, "_wls_init_obj", result.objective)))
                        if bool(getattr(result, "_from_huber_warmup", False))
                        else float(result.objective)
                    )
                    ext_ref_m = keep_ref_mask & (me_mt_arr[rows] != MEAS_TYPE_PIPE_LAW) & (me_mt_arr[rows] != MEAS_TYPE_REG_LAW)
                    ext_tri_m = (me_mt_arr[trial_rows] != MEAS_TYPE_PIPE_LAW) & (me_mt_arr[trial_rows] != MEAS_TYPE_REG_LAW)
                    ext_ref_obj = (
                        0.5 * float(np.dot(self._multi_energy_weight[rows[ext_ref_m]], result.residual[ext_ref_m] ** 2))
                        if (result.residual is not None and result.residual.size == rows.size and np.any(ext_ref_m))
                        else ref_me_obj
                    )
                    if bool(getattr(result, "_from_huber_warmup", False)):
                        ext_ref_obj = max(ext_ref_obj, ref_me_obj)

                    def _trial_ext_obj(cand_res: EstimateResult) -> float:
                        return (
                            0.5 * float(np.dot(self._multi_energy_weight[trial_rows[ext_tri_m]], cand_res.residual[ext_tri_m] ** 2))
                            if (cand_res.residual is not None and cand_res.residual.size == trial_rows.size and np.any(ext_tri_m))
                            else float(cand_res.objective)
                        )

                    trial_me_capped = bool(getattr(trial_res, "_iter_capped", False))
                    ext_tri_obj = _trial_ext_obj(trial_res)
                    # 在同一剩余行集上比较，并显式构造平启动初值重试脱困：
                    # 当首轮已被多条共轭巨型粗差拉爆时，限步(10步)温启试删常因 LM 瞬态目标虚升而被误拒；
                    # 对高显著性顶峰坏数据（top_me_norm >= 10.0），即便 trial_me_capped 为真但目标不降反升，
                    # 也放宽步数预算并允许一次平启动重试打破共轭绑架。
                    _severe_capped_rise = bool(
                        trial_me_capped
                        and top_me_norm >= 10.0
                        and np.isfinite(ext_ref_obj)
                        and (not np.isfinite(ext_tri_obj) or ext_tri_obj >= ext_ref_obj * 1.02)
                    )
                    need_me_flat = use_warm and (
                        (
                            (not trial_res.converged and not trial_me_capped)
                            and (
                                not np.isfinite(trial_res.objective)
                                or not np.isfinite(ext_tri_obj)
                                or (np.isfinite(ext_ref_obj) and ext_tri_obj >= ext_ref_obj)
                                or (len(cand_locals) <= len(trial_locals))
                                or bool(getattr(result, "_from_huber_warmup", False))
                            )
                        )
                        or _severe_capped_rise
                    )
                    if need_me_flat:
                        snap_me_flat = _snapshot_me_fluid_states()
                        flat_cap_me = (
                            min(int(self.max_iter), max(int(mid_me_cap), 40))
                            if _severe_capped_rise
                            else mid_me_cap
                        )
                        flat_res = self._estimate_multi_energy(
                            x0=self._multi_energy_initial_state(flat=True),
                            measurement_rows=trial_rows,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=trial_obs,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=flat_cap_me,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=True,
                        )
                        flat_ext_obj = _trial_ext_obj(flat_res)
                        if flat_res.converged or (
                            np.isfinite(flat_ext_obj)
                            and (not np.isfinite(ext_tri_obj) or flat_ext_obj < ext_tri_obj)
                        ):
                            trial_res = flat_res
                            ext_tri_obj = flat_ext_obj
                        else:
                            _restore_me_fluid_states(snap_me_flat)
                    trial_me_capped = bool(getattr(trial_res, "_iter_capped", False))
                    # 分离非紧零注入实测目标（统一 0.5 口径、同一剩余行集）：防止中间限步试算刚切入紧零注入罚权产生瞬态罚项尖峰
                    non_zi_ref_m = keep_ref_mask & (~me_is_pseudo[rows])
                    non_zi_trial_m = ~me_is_pseudo[trial_rows]
                    real_ref_obj = (
                        0.5 * float(np.dot(self._multi_energy_weight[rows[non_zi_ref_m]], result.residual[non_zi_ref_m] ** 2))
                        if (result.residual is not None and result.residual.size == rows.size and np.any(non_zi_ref_m))
                        else ext_ref_obj
                    )
                    real_trial_obj = (
                        0.5 * float(np.dot(self._multi_energy_weight[trial_rows[non_zi_trial_m]], trial_res.residual[non_zi_trial_m] ** 2))
                        if (trial_res.residual is not None and trial_res.residual.size == trial_rows.size and np.any(non_zi_trial_m))
                        else ext_tri_obj
                    )
                    real_capped_improved = (
                        trial_me_capped
                        and np.isfinite(real_trial_obj)
                        and np.isfinite(real_ref_obj)
                        and real_trial_obj <= real_ref_obj * 0.995 + 1e-6
                    )
                    capped_tol_mult = 1.12 if warm_me_sanitized else 1.02
                    # 当试删精确收敛且总加权目标函数发生压倒性下降（腰斩以上，且非管阻目标远小于原总目标），
                    # 允许采纳，避免原残差高度集中于 PIPE_LAW 守恒项或待删行时被 ext_ref_obj 误判一票否决
                    _total_obj_major_drop = bool(
                        trial_res.converged
                        and np.isfinite(result.objective)
                        and np.isfinite(trial_res.objective)
                        and float(result.objective) > 10.0
                        and float(trial_res.objective) <= 0.5 * float(result.objective)
                        and float(ext_tri_obj) <= max(float(ext_ref_obj) * 1.05 + 1e-6, 0.25 * float(result.objective))
                    )
                    trial_ok = (
                        np.isfinite(trial_res.objective)
                        and np.isfinite(ext_tri_obj)
                        and (
                            trial_res.converged
                            or (trial_me_capped and ext_tri_obj <= ext_ref_obj * capped_tol_mult + 1e-6)
                            or real_capped_improved
                            or (not result.converged and (ext_tri_obj < ext_ref_obj or real_trial_obj < real_ref_obj * 0.98))
                        )
                        and (
                            not result.converged
                            or ext_tri_obj <= ext_ref_obj * 1.05 + 1e-6
                            or real_capped_improved
                            or _total_obj_major_drop
                        )
                    )
                    if trial_ok:
                        prev_obj_accepted = float(result.objective)
                        _all_trial_under_nom = True
                        for lp in trial_locals:
                            _it_me = local_to_item[lp]
                            _rt_me_lp = (
                                float(me_row_thr_cur[lp])
                                if (
                                    me_row_thr_cur is not None
                                    and 0 <= lp < me_row_thr_cur.size
                                    and np.isfinite(me_row_thr_cur[lp])
                                    and float(me_row_thr_cur[lp]) > 0.0
                                )
                                else float(threshold)
                            )
                            _it_me._effective_threshold = _rt_me_lp
                            if float(_it_me.normalized_residual) >= float(threshold):
                                _all_trial_under_nom = False
                            removed.append(_it_me)
                            removed_global_rows.append(int(rows[lp]))
                        rows = trial_rows
                        result = trial_res
                        current_observability = trial_obs
                        # 多能清洁态亚标称微弱尾删止步防线（防止 J/dof < 0.05 时沿欠标定尾部连删几十条正常测点）
                        _me_dof_now = max(int(rows.size) - int(self.multi_energy_state_count), 1)
                        _me_drop_cur = (
                            (prev_obj_accepted - float(result.objective))
                            if (np.isfinite(prev_obj_accepted) and np.isfinite(result.objective))
                            else float("inf")
                        )
                        _me_rel_cur = _me_drop_cur / max(abs(prev_obj_accepted), 1.0) if np.isfinite(_me_drop_cur) else float("inf")
                        _me_jdof_now = (float(result.objective) / float(_me_dof_now)) if np.isfinite(result.objective) else float("inf")
                        if (
                            result.converged
                            and np.isfinite(result.objective)
                            and _all_trial_under_nom
                            and (
                                (
                                    _me_jdof_now < 0.05
                                    and _me_drop_cur < max(0.5 * len(trial_locals), 0.04 * len(trial_locals) * (float(threshold) ** 2))
                                    and _me_rel_cur < 0.025
                                )
                                or (
                                    _me_jdof_now < 0.01
                                    and _me_drop_cur <= 0.275 * len(trial_locals) * (float(threshold) ** 2)
                                    and _me_rel_cur < 0.05
                                )
                            )
                        ):
                            me_clean_under_tiny_streak += 1
                        else:
                            me_clean_under_tiny_streak = 0
                        if result.converged:
                            unconverged_streak = 0
                            unconverged_total_rounds = 0
                            me_micro_stall_streak = 0
                            me_capped_stall_streak = 0
                        elif bool(getattr(result, "_iter_capped", False)):
                            unconverged_streak = 0
                        else:
                            unconverged_total_rounds += 1
                            if np.isfinite(prev_obj_accepted) and result.objective <= 0.85 * prev_obj_accepted:
                                # 删坏后目标函数显著下降，说明正在精准剔除真坏数据，重置连续未收敛停滞计数
                                unconverged_streak = 0
                            else:
                                unconverged_streak += 1
                        me_abs_drop = (
                            (prev_obj_accepted - float(result.objective))
                            if (np.isfinite(prev_obj_accepted) and np.isfinite(result.objective))
                            else 0.0
                        )
                        last_me_abs_drop = me_abs_drop
                        if not result.converged:
                            me_rel_drop = (
                                me_abs_drop / max(abs(prev_obj_accepted), 1.0)
                                if (np.isfinite(prev_obj_accepted) and np.isfinite(result.objective))
                                else 0.0
                            )
                            # 底噪平移不变 Woodbury 卡方改善下界：只要清除真粗差带来显著绝对卡方下降，绝不被高静态底噪误判停滞
                            me_expected_chi2_drop = max(10.0, 0.5 * len(trial_locals) * (float(threshold) ** 2))
                            if bdr_unconv_guard_enabled():
                                if (
                                    bool(getattr(result, "_iter_capped", False))
                                    and me_rel_drop < 0.005
                                    and me_abs_drop < me_expected_chi2_drop
                                ):
                                    me_capped_stall_streak += 1
                                else:
                                    me_capped_stall_streak = 0
                            if me_round_idx >= 10:
                                if me_rel_drop < 0.008 and me_abs_drop < me_expected_chi2_drop:
                                    me_micro_stall_streak += 1
                                else:
                                    me_micro_stall_streak = 0
                        failed_trial_solves = 0
                        consecutive_me_rejected = 0
                        last_me_removed_locals = [int(lp) for lp in trial_locals]
                        need_identify = True
                        accepted_trial = True
                        break
                    if not trial_res.converged and not trial_me_capped:
                        failed_trial_solves += 1
                        if failed_trial_solves >= 4:
                            # 连续多次非限步删坏重估均不收敛，立即熔断回滚
                            break
                    if me_b_idx == 2 and len(orig_me_locals) >= 4:
                        continue

                if not accepted_trial:
                    _restore_me_fluid_states(snap_me_batch_fl)
                    top_rej_g = int(rows[orig_me_locals[0]])
                    if not any_wls_tried_me:
                        # 全部试删批次均因破坏可观测性被前置拦截（一次 WLS 都未执行）：
                        # 将队首临界量测登记为 structural_protected_rows 并尝试保秩软重锚，严禁误计入
                        # consecutive_me_rejected 导致主循环提前腰斩而放过后续几十条非临界巨型坏数据。
                        structural_protected_rows.add(top_rej_g)
                        if _try_reanchor_me_critical_outliers(
                            [orig_me_locals[0]],
                            crit_locs_override=[orig_me_locals[0]],
                        ):
                            continue
                        continue
                    if top_rej_g in structural_protected_rows and _try_reanchor_me_critical_outliers(
                        [orig_me_locals[0]],
                        crit_locs_override=[orig_me_locals[0]],
                    ):
                        continue
                    blocked_global_rows.add(top_rej_g)
                    consecutive_me_rejected += 1
                    if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                        me_rescue_rounds += 1
                        consecutive_me_rejected = 0
                        continue
                    if (
                        (not result.converged and not bool(getattr(result, "_iter_capped", False)))
                        or len(blocked_global_rows) >= 8
                        or consecutive_me_rejected >= 2
                        or failed_trial_solves >= 4
                    ):
                        # 多粗差共轭绑架脱困：若当前仍未收敛且残留极端粗差峰（>= 10x 阈值），
                        # 拒绝立即 break 放弃巨型坏数据，先尝试分桶 Cauchy-Lorentz 割线凸化稳健重估重建可靠残差序
                        _sec_reb_cnt = int(locals().get("_me_secant_rebind_cnt", 0))
                        if (
                            (not result.converged)
                            and max_q_rem_cur >= 10.0
                            and _sec_reb_cnt < 2
                        ):
                            _me_secant_rebind_cnt = _sec_reb_cnt + 1
                            snap_reb_me = _snapshot_me_fluid_states()
                            sec_reb_res = _me_secant_core(result, unbounded_last=True)
                            if (
                                sec_reb_res is not result
                                and sec_reb_res.x is not None
                                and np.all(np.isfinite(sec_reb_res.x))
                                and (
                                    sec_reb_res.converged
                                    or (
                                        np.isfinite(sec_reb_res.objective)
                                        and (not np.isfinite(result.objective) or sec_reb_res.objective < result.objective)
                                    )
                                )
                            ):
                                result = sec_reb_res
                                blocked_global_rows.clear()
                                consecutive_me_rejected = 0
                                failed_trial_solves = 0
                                me_inc_state["ctx"] = None
                                need_identify = True
                                continue
                            _restore_me_fluid_states(snap_reb_me)
                        if bool(getattr(result, "_iter_capped", False)) and not unlocked_me_full_solve:
                            unlocked_me_full_solve = True
                            snap_me_unlock = _snapshot_me_fluid_states()
                            mid_me_unlock = self._estimate_multi_energy(
                                x0=_guarded_me_warm_start(result.x, rows)[0],
                                measurement_rows=rows,
                                verbose=verbose,
                                final_diagnostics=True,
                                observability=current_observability,
                                _hint_lm_damping=float(getattr(result, "_final_lm_damping", 0.0)),
                                _max_iter_cap=min(int(self.max_iter), 36),
                                _skip_terminal_alm=True,
                            )
                            me_unlock_ok = mid_me_unlock.converged or (
                                (not result.converged)
                                and np.isfinite(mid_me_unlock.objective)
                                and (not np.isfinite(result.objective) or mid_me_unlock.objective < result.objective)
                            )
                            if me_unlock_ok:
                                result = mid_me_unlock
                                blocked_global_rows.clear()
                                consecutive_me_rejected = 0
                                failed_trial_solves = 0
                                need_identify = True
                                continue
                            _restore_me_fluid_states(snap_me_unlock)
                        # 未收敛试删受阻时先尝试一次平启动 Huber 重建基线解，防止温启动首轮被拒即熔断
                        if (not result.converged) and (not me_flat_rebaseline_tried):
                            me_flat_rebaseline_tried = True
                            snap_me_rb = _snapshot_me_fluid_states()
                            rb_me_res = self._estimate_multi_energy(
                                x0=self._multi_energy_initial_state(flat=True),
                                measurement_rows=rows,
                                verbose=verbose,
                                final_diagnostics=True,
                                observability=current_observability,
                                _hint_lm_damping=0.0,
                                _max_iter_cap=min(int(self.max_iter), 40),
                                _huber_irls_k=3.0,
                                _skip_terminal_alm=True,
                                _allow_bdr_inexact_stop=False,
                            )
                            if rb_me_res.x is not None and np.all(np.isfinite(rb_me_res.x)) and rb_me_res.residual is not None:
                                rb_me_wls_obj = float(self._weighted_objective(self._multi_energy_weight[rows], rb_me_res.residual))
                                if rb_me_res.converged or (
                                    np.isfinite(rb_me_wls_obj)
                                    and (not np.isfinite(result.objective) or rb_me_wls_obj < float(result.objective))
                                ):
                                    rb_me_res.objective = rb_me_wls_obj
                                    rb_me_res._from_huber_warmup = True
                                    rb_me_res._wls_init_obj = float(result.objective) if np.isfinite(result.objective) else rb_me_wls_obj
                                    rb_me_res.gain = None
                                    rb_me_res._factor_deferred = True
                                    # 平启动 Huber 重建会留下降权因子，清空全部多能因子缓存并失效共享 AAT 句柄防脏复用
                                    self._last_factor_snapshot = None
                                    self._last_estimate_cholmod_factor = None
                                    self._last_estimate_linear_factor = None
                                    self._last_estimate_aat_runtime = None
                                    _sh_rb = self._bdr_shared_aat_holder
                                    if isinstance(_sh_rb, dict) and _sh_rb.get("solver") is not None and hasattr(_sh_rb["solver"], "invalidate_cached_factor"):
                                        try:
                                            _sh_rb["solver"].invalidate_cached_factor()
                                        except Exception:
                                            pass
                                    result = rb_me_res
                                    blocked_global_rows.clear()
                                    consecutive_me_rejected = 0
                                    failed_trial_solves = 0
                                    me_inc_state["ctx"] = None
                                    need_identify = True
                                    continue
                            _restore_me_fluid_states(snap_me_rb)
                        break
                    continue
                if unconverged_streak >= 3 or unconverged_total_rounds >= 10:
                    if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                        me_rescue_rounds += 1
                        continue
                    break
            if (not result.converged) and me_rescue_rounds < 4 and _try_me_boundary_node_rescue():
                me_rescue_rounds += 1
            _try_me_feasibility_certificate()

            def _try_me_rank_reanchor(
                target_res: EstimateResult,
                *,
                allow_unconverged: bool = False,
            ) -> Tuple[bool, EstimateResult]:
                """事务性流体子域失锚缺秩检测与安全标称伪先验重锚闭环。

                在发现某流体子域终态雅可比出现真实数值缺秩时，按无源管段连通分量扩展失锚子岛，
                用安全标称/零压降邻域先验以极弱伪量测权 (1e-4) 补锚并无截断精算收口；
                若全子域已满秩则毫秒直返，若试算未收敛或仍缺秩则 100% 原子回滚。
                """
                nonlocal rows, removed, removed_global_rows
                if (
                    target_res is None
                    or target_res.H is None
                    or target_res.x is None
                    or not np.all(np.isfinite(target_res.x))
                    or not self.fluid_estimators
                ):
                    return False, target_res
                if not allow_unconverged:
                    obs_ok_entry = (
                        bool(target_res.converged)
                        or (
                            target_res.observability is not None
                            and not bool(target_res.observability.observable)
                            and (
                                bool(getattr(target_res, "_solver_converged", False))
                                or np.isfinite(float(getattr(target_res, "objective", np.nan)))
                            )
                        )
                    )
                    if not obs_ok_entry:
                        return False, target_res

                _rk_rows_snap = rows.copy()
                _rk_removed_len = len(removed)
                _rk_rem_gr_len = len(removed_global_rows)
                _rk_w_snap = self._multi_energy_weight.copy()
                _rk_z_snap = self._multi_energy_z.copy()
                _rk_pseudo_snap = me_is_pseudo.copy()
                _rk_reanch_snap = set(reanchored_me_global_rows)
                _rk_fluid_snap = _snapshot_me_fluid_states()
                _rk_me_res_snap = self.multi_energy_estimate_result

                _cpl_pf_drop = {
                    int(g_d[0]) if isinstance(g_d, (tuple, list)) else int(g_d)
                    for g_d in (self._multi_energy_coupling_prefilter_dropped or ())
                }
                _tbl_rk_all = self._multi_energy_measurement_table
                _mt_rk_all = (
                    np.asarray(_tbl_rk_all.meas_type_code, dtype=np.int16)
                    if (_tbl_rk_all is not None and getattr(_tbl_rk_all, "meas_type_code", None) is not None)
                    else None
                )
                _p_codes_rk = {
                    int(MEAS_TYPE_CODES[k])
                    for k in ("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO")
                    if k in MEAS_TYPE_CODES
                }
                rem_valid_pool = sorted(
                    {
                        int(gr_p)
                        for gr_p in removed_global_rows
                        if 0 <= int(gr_p) < ctrl_start
                        and int(gr_p) not in _cpl_pf_drop
                        and float(orig_me_weights[int(gr_p)]) > 0.0
                    }
                )
                added_rank_anchors: List[int] = []
                patched_flat_rows: set = set()
                reset_state_cols: List[Any] = []
                x_flat_anchor: Optional[np.ndarray] = None
                z_flat_anchor: Optional[np.ndarray] = None
                H_full_flat_anchor = None
                H_full_cur_anchor = None
                _g_sc_rk = getattr(target_res, "_state_base_scales", None)
                for _fk_rk, _fest_rk in self.fluid_estimators.items():
                    _fsl_rk = self.fluid_state_slices.get(_fk_rk)
                    _msl_rk = self.fluid_measurement_slices.get(_fk_rk)
                    if _fsl_rk is None or _msl_rk is None:
                        continue
                    _st_len_rk = int(_fsl_rk.stop - _fsl_rk.start)
                    if _st_len_rk <= 0:
                        continue
                    _loc_sc_rk = (
                        np.asarray(_g_sc_rk, dtype=np.float64)[_fsl_rk]
                        if (_g_sc_rk is not None and int(np.asarray(_g_sc_rk).size) >= int(_fsl_rk.stop))
                        else None
                    )
                    _n_pot_rk = int(getattr(_fest_rk, "n_potential", 0))
                    _net_rk = _fest_rk.network
                    for _rk_pass in range(6):
                        if not added_rank_anchors:
                            _H_cur_rk = target_res.H
                        else:
                            if H_full_cur_anchor is None:
                                H_full_cur_anchor = self._multi_energy_jacobian_sparse(target_res.x).tocsr()
                            if patched_flat_rows and H_full_flat_anchor is not None:
                                _patch_mask_rk = np.isin(rows, np.fromiter(patched_flat_rows, dtype=np.int64))
                                if np.any(_patch_mask_rk):
                                    _keep_diag_rk = diags((~_patch_mask_rk).astype(np.float64), format="csr")
                                    _patch_diag_rk = diags(_patch_mask_rk.astype(np.float64), format="csr")
                                    _H_cur_rk = (_keep_diag_rk @ H_full_cur_anchor[rows] + _patch_diag_rk @ H_full_flat_anchor[rows]).tocsr()
                                else:
                                    _H_cur_rk = H_full_cur_anchor[rows]
                            else:
                                _H_cur_rk = H_full_cur_anchor[rows]
                        _H_sub_rk = _H_cur_rk[:, _fsl_rk].tocsr()
                        _ne_rk = np.flatnonzero(np.diff(_H_sub_rk.indptr) > 0)
                        _w_sub_rk = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)[_ne_rk] if _ne_rk.size else np.empty(0, dtype=np.float64)
                        _obs_rk = self._local_observability_result(
                            _H_sub_rk[_ne_rk] if _ne_rk.size else _H_sub_rk,
                            _st_len_rk,
                            int(_ne_rk.size),
                            weights=_w_sub_rk,
                            col_scales=_loc_sc_rk,
                        )
                        if _obs_rk.observable:
                            break
                        if H_full_flat_anchor is None:
                            x_flat_anchor = self._multi_energy_initial_state(flat=True)
                            z_flat_anchor = self._evaluate_multi_energy(x_flat_anchor)
                            H_full_flat_anchor = self._multi_energy_jacobian_sparse(x_flat_anchor).tocsr()
                        _weak_vec = np.zeros(_st_len_rk, dtype=np.float64)
                        _weak_pot_seeds: List[int] = []
                        _col_abs_sum_rk = np.asarray(np.abs(_H_sub_rk).sum(axis=0), dtype=np.float64).ravel()
                        if _col_abs_sum_rk.size == _st_len_rk:
                            _true_zcols_rk = np.flatnonzero((~np.isfinite(_col_abs_sum_rk)) | (_col_abs_sum_rk <= 1.0e-12))
                            for _zc_i in _true_zcols_rk.tolist():
                                _weak_vec[int(_zc_i)] = 1.0
                                if int(_zc_i) < _n_pot_rk:
                                    _weak_pot_seeds.append(int(_zc_i))
                        _n_def_rk = max(1, int(getattr(_obs_rk, "deficiency", 0) or (_st_len_rk - int(_obs_rk.rank))))
                        for _w_idx_rk, _w_item in enumerate(getattr(_obs_rk, "weak_states", ()) or ()):
                            if isinstance(_w_item, (list, tuple)) and len(_w_item) >= 2:
                                _wc_i = int(_w_item[0])
                                _raw_sc = abs(float(_w_item[1]))
                                if _w_idx_rk >= _n_def_rk and _raw_sc < 0.5 and _raw_sc > 1.0e-12:
                                    continue
                                _wv_i = 1.0 if _raw_sc <= 1.0e-12 else _raw_sc
                            else:
                                if _w_idx_rk >= _n_def_rk:
                                    continue
                                _wc_i = int(_w_item)
                                _wv_i = 1.0
                            if 0 <= _wc_i < _st_len_rk:
                                _weak_vec[_wc_i] = max(_weak_vec[_wc_i], _wv_i)
                                if _wc_i < _n_pot_rk:
                                    _weak_pot_seeds.append(_wc_i)
                        _comp_nodes: List[int] = []
                        if _weak_pot_seeds and _n_pot_rk > 0:
                            _adj_rk: List[List[int]] = [[] for _ in range(_n_pot_rk)]
                            _pe_rk = np.asarray(getattr(_net_rk, "passive_edge_pos", ()), dtype=np.int64)
                            _ei_rk = np.asarray(_net_rk.edge_i, dtype=np.int64)
                            _ej_rk = np.asarray(_net_rk.edge_j, dtype=np.int64)
                            for _pe_i in _pe_rk.tolist():
                                _u_r, _v_r = int(_ei_rk[_pe_i]), int(_ej_rk[_pe_i])
                                if 0 <= _u_r < _n_pot_rk and 0 <= _v_r < _n_pot_rk:
                                    _adj_rk[_u_r].append(_v_r)
                                    _adj_rk[_v_r].append(_u_r)
                            _vis_rk = set(_weak_pot_seeds)
                            _q_rk = list(_weak_pot_seeds)
                            while _q_rk:
                                _u_r = _q_rk.pop()
                                for _v_r in _adj_rk[_u_r]:
                                    if _v_r not in _vis_rk:
                                        _vis_rk.add(_v_r)
                                        _q_rk.append(_v_r)
                            _comp_nodes = sorted(_vis_rk)
                            _direct_weak_mask_rk = _weak_vec > 0.0
                            if np.any(_direct_weak_mask_rk):
                                _weak_vec[_direct_weak_mask_rk] *= 100.0
                            for _cn_i in _comp_nodes:
                                if _weak_vec[_cn_i] <= 0.0:
                                    _weak_vec[_cn_i] = 0.05
                        if not np.any(_weak_vec > 0.0):
                            break
                        _cands_rk_set = {
                            gr_c for gr_c in rem_valid_pool
                            if int(_msl_rk.start) <= gr_c < int(_msl_rk.stop)
                            and gr_c not in added_rank_anchors
                        }
                        _has_collapsed_pot = any(
                            float(target_res.x[int(_fsl_rk.start) + _cn_i])
                            <= 1.0e-9 * max(float(abs(x_flat_anchor[int(_fsl_rk.start) + _cn_i])), 1.0)
                            for _cn_i in _comp_nodes
                        )
                        if _has_collapsed_pot and _mt_rk_all is not None:
                            _cur_nnz_sub = np.diff(_H_sub_rk.indptr)
                            _zero_loc_sub = np.flatnonzero(_cur_nnz_sub == 0)
                            for _zl_i in _zero_loc_sub.tolist():
                                _gr_z = int(rows[_zl_i])
                                if (
                                    int(_msl_rk.start) <= _gr_z < int(_msl_rk.stop)
                                    and _gr_z not in added_rank_anchors
                                    and not bool(me_is_pseudo[_gr_z])
                                    and int(_mt_rk_all[_gr_z]) in _p_codes_rk
                                ):
                                    _cands_rk_set.add(_gr_z)
                        _cands_rk = sorted(_cands_rk_set)
                        if not _cands_rk:
                            break
                        _H_cand_sub = H_full_flat_anchor[_cands_rk, _fsl_rk].tocsr()
                        _scores_rk = np.asarray(np.abs(_H_cand_sub) @ _weak_vec, dtype=np.float64).ravel()
                        _nnz_cands = np.diff(_H_cand_sub.indptr)
                        _best_i = -1
                        _best_sc = 0.0
                        for _ci_rk in range(len(_cands_rk)):
                            _sc_v = float(_scores_rk[_ci_rk])
                            if _sc_v <= 1.0e-12:
                                continue
                            _bonus = 10.0 if int(_nnz_cands[_ci_rk]) == 1 else 1.0
                            if _sc_v * _bonus > _best_sc:
                                _best_sc = _sc_v * _bonus
                                _best_i = _ci_rk
                        if _best_i < 0:
                            break
                        _gr_pick = int(_cands_rk[_best_i])
                        _was_active_zero = bool(_gr_pick in set(rows.tolist()))
                        if _was_active_zero:
                            try:
                                _meas_rk_obj = measurement_from_table_row(_tbl_rk_all, _gr_pick)
                                removed.append(
                                    BadDataItem(
                                        measurement=_meas_rk_obj,
                                        residual=0.0,
                                        normalized_residual=float(max(threshold * 2.0, 10.0)),
                                        estimated_value=float(z_flat_anchor[_gr_pick]) if z_flat_anchor is not None else 0.0,
                                        measured_value=float(self._multi_energy_z[_gr_pick]),
                                        row_pos=-1,
                                    )
                                )
                                removed_global_rows.append(-1)
                            except Exception:
                                pass
                        _z_prior = float(z_flat_anchor[_gr_pick]) if (z_flat_anchor is not None and np.isfinite(z_flat_anchor[_gr_pick])) else 0.0
                        _picked_cols_rk = H_full_flat_anchor.indices[
                            H_full_flat_anchor.indptr[_gr_pick] : H_full_flat_anchor.indptr[_gr_pick + 1]
                        ]
                        _picked_loc_pots = [
                            int(c_p) - int(_fsl_rk.start)
                            for c_p in _picked_cols_rk.tolist()
                            if int(_fsl_rk.start) <= int(c_p) < int(_fsl_rk.start) + _n_pot_rk
                        ]
                        _reset_override_val: Dict[int, float] = {}
                        if len(_picked_loc_pots) == 1 and _mt_rk_all is not None and int(_mt_rk_all[_gr_pick]) in _p_codes_rk:
                            _lp_pot = _picked_loc_pots[0]
                            _g_pot_col = int(_fsl_rk.start) + _lp_pot
                            _pe_nb = np.asarray(getattr(_net_rk, "passive_edge_pos", ()), dtype=np.int64)
                            _ei_nb = np.asarray(_net_rk.edge_i, dtype=np.int64)
                            _ej_nb = np.asarray(_net_rk.edge_j, dtype=np.int64)
                            _nb_pots = []
                            for _pei in _pe_nb.tolist():
                                _ui, _vj = int(_ei_nb[_pei]), int(_ej_nb[_pei])
                                if _ui == _lp_pot and 0 <= _vj < _n_pot_rk:
                                    _nb_pots.append(_vj)
                                elif _vj == _lp_pot and 0 <= _ui < _n_pot_rk:
                                    _nb_pots.append(_ui)
                            _healthy_nb_vals = [
                                float(target_res.x[int(_fsl_rk.start) + _nbi])
                                for _nbi in _nb_pots
                                if float(_weak_vec[_nbi]) < 1.0
                                and np.isfinite(target_res.x[int(_fsl_rk.start) + _nbi])
                                and float(target_res.x[int(_fsl_rk.start) + _nbi]) > 1.0e-6
                            ]
                            if _healthy_nb_vals:
                                _pot_nb_med = float(np.median(_healthy_nb_vals))
                                _reset_override_val[_g_pot_col] = _pot_nb_med
                                _x_tmp_p = target_res.x.copy()
                                _x_tmp_p[_g_pot_col] = _pot_nb_med
                                try:
                                    _z_tmp_p = self._evaluate_multi_energy(_x_tmp_p)
                                    if _z_tmp_p is not None and _gr_pick < _z_tmp_p.size and np.isfinite(_z_tmp_p[_gr_pick]):
                                        _z_prior = float(_z_tmp_p[_gr_pick])
                                except Exception:
                                    pass
                        self._multi_energy_z[_gr_pick] = _z_prior
                        self._multi_energy_weight[_gr_pick] = 1.0e-4
                        me_is_pseudo[_gr_pick] = True
                        reanchored_me_global_rows.add(_gr_pick)
                        added_rank_anchors.append(_gr_pick)
                        if not _was_active_zero:
                            rows = np.unique(np.concatenate([rows, np.asarray([_gr_pick], dtype=np.int64)]))
                        for _cn_i in _comp_nodes:
                            _g_col_cn = int(_fsl_rk.start) + _cn_i
                            if float(target_res.x[_g_col_cn]) <= 1.0e-9 * max(float(abs(x_flat_anchor[_g_col_cn])), 1.0):
                                reset_state_cols.append((_g_col_cn, float(x_flat_anchor[_g_col_cn])))
                        for _g_col_ov, _v_ov in _reset_override_val.items():
                            reset_state_cols.append((_g_col_ov, _v_ov))
                        if H_full_cur_anchor is None:
                            H_full_cur_anchor = self._multi_energy_jacobian_sparse(target_res.x).tocsr()
                        patched_flat_rows.add(_gr_pick)
                if not added_rank_anchors:
                    return False, target_res
                _rk_fac_snap = (
                    self._last_factor_snapshot,
                    self._last_estimate_cholmod_factor,
                    self._last_estimate_linear_factor,
                    self._last_estimate_aat_runtime,
                    self.multi_energy_observability_result,
                    getattr(self, "_multi_energy_observability_cache", None),
                )
                _x0_rk = target_res.x.copy()
                if reset_state_cols and x_flat_anchor is not None:
                    _reset_col_set = set()
                    for _rc_item in reset_state_cols:
                        if isinstance(_rc_item, tuple):
                            _rc_i, _rc_v = int(_rc_item[0]), float(_rc_item[1])
                        else:
                            _rc_i, _rc_v = int(_rc_item), float(x_flat_anchor[int(_rc_item)])
                        _x0_rk[_rc_i] = _rc_v
                        _reset_col_set.add(_rc_i)
                    for _fn_r, _fe_r in self.fluid_estimators.items():
                        _fsl_r = self.fluid_state_slices.get(_fn_r)
                        if (
                            _fsl_r is not None
                            and _fe_r._mixed_active()
                            and hasattr(_fe_r, "_retract_all_pipe_flows_exact")
                            and any(_fsl_r.start <= _rc_i < _fsl_r.stop for _rc_i in _reset_col_set)
                        ):
                            _flo_r, _fhi_r = _fe_r.state_bounds()
                            _x0_rk[_fsl_r] = _fe_r._retract_all_pipe_flows_exact(
                                _x0_rk[_fsl_r], state_lo=_flo_r, state_hi=_fhi_r
                            )
                _rk_adopted = False
                _rk_out_res = target_res
                try:
                    for _seed_idx_rk, _x_seed_rk in enumerate((_x0_rk, x_flat_anchor)):
                        if _x_seed_rk is None:
                            continue
                        _proj_rk = None
                        if _seed_idx_rk > 0:
                            _restore_me_fluid_states(_rk_fluid_snap)
                        _res_rk = self._estimate_multi_energy(
                            x0=_x_seed_rk,
                            measurement_rows=rows,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=None,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=None,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if _res_rk is not None and np.isfinite(_res_rk.objective) and _res_rk.x is not None and np.all(np.isfinite(_res_rk.x)):
                            _proj_rk = self._apply_multi_energy_terminal_projection(
                                _res_rk,
                                rows,
                                allow_robust_kkt_cert=True,
                            )
                        if (
                            _proj_rk is not None
                            and bool(getattr(_proj_rk, "converged", False))
                            and (_proj_rk.observability is None or bool(_proj_rk.observability.observable))
                        ):
                            _rk_out_res = _proj_rk
                            _rk_adopted = True
                            break
                finally:
                    if not _rk_adopted:
                        rows = _rk_rows_snap
                        del removed[_rk_removed_len:]
                        del removed_global_rows[_rk_rem_gr_len:]
                        self._multi_energy_weight[:] = _rk_w_snap
                        self._multi_energy_z[:] = _rk_z_snap
                        me_is_pseudo[:] = _rk_pseudo_snap
                        reanchored_me_global_rows.clear()
                        reanchored_me_global_rows.update(_rk_reanch_snap)
                        _restore_me_fluid_states(_rk_fluid_snap)
                        _rk_sh_h = self._bdr_shared_aat_holder
                        if _rk_sh_h is not None:
                            _rk_sh_s = _rk_sh_h.get("solver") if isinstance(_rk_sh_h, dict) else None
                            if _rk_sh_s is not None and hasattr(_rk_sh_s, "invalidate_cached_factor"):
                                _rk_sh_s.invalidate_cached_factor()
                            self._last_factor_snapshot = None
                            self._last_estimate_cholmod_factor = None
                            self._last_estimate_linear_factor = None
                            self._last_estimate_aat_runtime = None
                        else:
                            (
                                self._last_factor_snapshot,
                                self._last_estimate_cholmod_factor,
                                self._last_estimate_linear_factor,
                                self._last_estimate_aat_runtime,
                            ) = _rk_fac_snap[:4]
                        self.multi_energy_observability_result = _rk_fac_snap[4]
                        self._multi_energy_observability_cache = _rk_fac_snap[5]
                        self.multi_energy_estimate_result = _rk_me_res_snap
                return _rk_adopted, _rk_out_res

            # 终轮精确求解严格服从用户指定的单轮迭代次数上限 self.max_iter（默认 200 次），不设人为硬截断；
            # 移除微型多能网 state_count >= 16 硬门槛，保证 4~15 维微型多能网同样享有完整的割线凸化与 Huber IRLS 稳健恢复链。
            if getattr(result, "_iter_capped", False) or (not result.converged):
                snap_me_final_all = _snapshot_me_fluid_states()
                if (
                    me_last_exact_exit_cache is not None
                    and me_last_exact_exit_cache[0] == len(removed)
                    and me_last_exact_exit_cache[1] == id(result)
                ):
                    alm_me_res = me_last_exact_exit_cache[2]
                    if me_last_exact_exit_cache[3] is not None:
                        _restore_me_fluid_states(me_last_exact_exit_cache[3])
                else:
                    alm_me_res = self._estimate_multi_energy(
                        x0=_guarded_me_warm_start(result.x, rows)[0] if result.x is not None else None,
                        measurement_rows=rows,
                        verbose=verbose,
                        final_diagnostics=True,
                        observability=current_observability,
                        _max_iter_cap=None,
                        _skip_terminal_alm=False,
                        _allow_curvature_stall_handoff=True,
                    )

                _snapshot_fluid_masks = _snapshot_me_fluid_states
                _restore_fluid_masks = _restore_me_fluid_states

                def _try_me_secant_safe(
                    seed_in: EstimateResult,
                    *,
                    final_unbounded: bool = False,
                    accept_better_unconverged: bool = False,
                ) -> EstimateResult:
                    """带流体运行时状态事务快照保护的割线凸化：仅在采纳结果时保留流体状态，杜绝状态与掩码脱节。"""
                    _snap_sec = _snapshot_fluid_masks()
                    _res_sec = _me_secant_core(seed_in, final_unbounded=final_unbounded)
                    keep_sec = bool(_res_sec.converged) or (
                        accept_better_unconverged
                        and np.isfinite(_res_sec.objective)
                        and (not np.isfinite(seed_in.objective) or _res_sec.objective < seed_in.objective)
                    )
                    if not keep_sec:
                        _restore_fluid_masks(_snap_sec)
                        return seed_in
                    return _res_sec

                # 优先检测是否因 BDR 剔除临界量测引发局部流体子域数值缺秩：若确已缺秩，
                # 立即先补弱锚点恢复满秩收敛，免除在奇异欠秩系统上徒劳空跑平启动/Huber/割线 4 轮满迭代。
                if not alm_me_res.converged:
                    _rk_early_ok, _rk_early_res = _try_me_rank_reanchor(alm_me_res, allow_unconverged=True)
                    if _rk_early_ok:
                        alm_me_res = _rk_early_res
                # 若温启动终解本身存在越界/奇点坑污染，跳过脏温启动上的 3 级割线空转，先试平启动再做单次割线凸化
                _, _warm_dirty_fin = (
                    _sanitize_me_warm_start(alm_me_res.x, strict_voltage=True)
                    if (not alm_me_res.converged and alm_me_res.x is not None)
                    else (None, False)
                )
                _warm_sec_skipped = False
                _warm_sec_tried_id: Optional[int] = None
                if not alm_me_res.converged:
                    if _warm_dirty_fin or not np.isfinite(alm_me_res.objective):
                        _warm_sec_skipped = True
                    else:
                        _warm_sec_tried_id = id(alm_me_res)
                        sec_warm_me = _try_me_secant_safe(alm_me_res)
                        if sec_warm_me.converged:
                            alm_me_res = sec_warm_me
                if not alm_me_res.converged:
                    snap_me_fin_flat = _snapshot_fluid_masks()
                    flat_me_fin = self._estimate_multi_energy(
                        x0=self._multi_energy_initial_state(flat=True),
                        measurement_rows=rows,
                        verbose=verbose,
                        final_diagnostics=True,
                        observability=current_observability,
                        _hint_lm_damping=0.0,
                        _max_iter_cap=None,
                        _skip_terminal_alm=False,
                        _allow_curvature_stall_handoff=True,
                    )
                    if flat_me_fin.converged or (
                        np.isfinite(flat_me_fin.objective)
                        and (not np.isfinite(alm_me_res.objective) or flat_me_fin.objective < alm_me_res.objective)
                    ):
                        alm_me_res = flat_me_fin
                    else:
                        _restore_fluid_masks(snap_me_fin_flat)
                    # 若平启动未采纳导致 alm_me_res 与上一步已试割线对象相同，禁止重复空跑完全一致的 3 级割线凸化
                    if (not alm_me_res.converged) and (_warm_sec_tried_id is None or id(alm_me_res) != _warm_sec_tried_id):
                        alm_me_res = _try_me_secant_safe(
                            alm_me_res,
                            accept_better_unconverged=bool(_warm_sec_skipped),
                        )
                if not alm_me_res.converged:
                    # 优先从已净化温启动点启用 Huber IRLS，仅在温启动不健康或仍未收敛时回退平启动
                    warm_hub_x0 = _sanitize_me_warm_start(alm_me_res.x)[0] if alm_me_res.x is not None else None
                    hub_seeds_me = (
                        [warm_hub_x0, self._multi_energy_initial_state(flat=True)]
                        if warm_hub_x0 is not None
                        else [self._multi_energy_initial_state(flat=True)]
                    )
                    for hub_seed_idx, x0_hub_me in enumerate(hub_seeds_me):
                        snap_me_hub = _snapshot_fluid_masks()
                        hub_is_warm_with_fallback = bool(hub_seed_idx == 0 and len(hub_seeds_me) > 1)
                        hub_me_fin = self._estimate_multi_energy(
                            x0=x0_hub_me,
                            measurement_rows=rows,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=current_observability,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=None,
                            _huber_irls_k=4.5,
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                            _allow_curvature_stall_handoff=(3 if hub_is_warm_with_fallback else False),
                        )
                        if hub_me_fin.converged:
                            hub_me_fin.objective = float(
                                self._weighted_objective(self._multi_energy_weight[rows], hub_me_fin.residual)
                            )
                            # Huber IRLS 衰减权构造的 gain/因子与原始权重口径不一致，强制失效防杠杆失真
                            hub_me_fin.gain = None
                            hub_me_fin._factor_deferred = True
                            hub_me_fin._robust_reweighted_converged = True
                            self._last_estimate_cholmod_factor = None
                            self._last_estimate_linear_factor = None
                            self._last_factor_snapshot = None
                            self._last_estimate_aat_runtime = None
                            if self._bdr_shared_aat_holder is not None:
                                _sh_hmf = self._bdr_shared_aat_holder
                                if isinstance(_sh_hmf, dict):
                                    _s_hmf = _sh_hmf.get("solver")
                                    if _s_hmf is not None and hasattr(_s_hmf, "invalidate_cached_factor"):
                                        _s_hmf.invalidate_cached_factor()
                                elif hasattr(_sh_hmf, "invalidate_cached_factor"):
                                    _sh_hmf.invalidate_cached_factor()
                            alm_me_res = hub_me_fin
                            break
                        _restore_fluid_masks(snap_me_hub)
                if not alm_me_res.converged:
                    # Huber IRLS (k=4.5) 仍未收敛时，以当前最优解执行无截断割线凸化 (c_mult=1.8) 终极精算收口
                    sec_fin_ub = _try_me_secant_safe(alm_me_res, final_unbounded=True)
                    if sec_fin_ub.converged:
                        alm_me_res = sec_fin_ub
                adopt_alm_me = alm_me_res.converged or (
                    (not result.converged)
                    and np.isfinite(alm_me_res.objective)
                    and (not np.isfinite(result.objective) or alm_me_res.objective < result.objective)
                )
                _was_conv_before_fin = bool(getattr(result, "converged", False))
                if adopt_alm_me:
                    result = alm_me_res
                    # 终轮割线/Huber 降权收敛，或从主循环未收敛态经收尾平启动/割线首次脱困收敛后，
                    # 若原权重或热力/蒸汽守恒 IRLS 暴露出显著残留粗差，执行至多 6 轮受限 BDR 补扫以清净粗差
                    if (
                        (bool(getattr(result, "_robust_reweighted_converged", False)) or (not _was_conv_before_fin))
                        and result.converged
                        and result.residual is not None
                        and int(result.residual.size) == int(rows.size)
                        and len(removed) < int(ext_remove_limit)
                    ):
                        for _post_rob_pass in range(6):
                            if len(removed) >= int(ext_remove_limit):
                                break
                            _cur_w_pr = self._multi_energy_weight[rows]
                            _cur_u_pr = np.sqrt(np.maximum(_cur_w_pr, 0.0)) * np.abs(result.residual)
                            _unprot_pr = (rows < ctrl_start) & (~me_is_pseudo[rows]) & (_cur_w_pr > 0.0)
                            if reanchored_me_global_rows:
                                _unprot_pr = _unprot_pr & (~np.isin(rows, list(reanchored_me_global_rows)))
                            if not bool(np.any(_unprot_pr)):
                                break
                            # 同步接入解耦热力/蒸汽守恒 IRLS 显影：穿透终轮 Huber/割线收敛后残留的高杠杆自掩蔽比焓/温度粗差
                            _pr_th_irls_hits: set[int] = set()
                            if result.x is not None and bool(getattr(self, "fluid_estimators", None)):
                                _g2loc_pr = {int(gr_p): int(lp_p) for lp_p, gr_p in enumerate(rows.tolist())}
                                for _fk_pr, _fest_pr in self.fluid_estimators.items():
                                    if not (bool(getattr(_fest_pr.network, "thermal", False)) or bool(getattr(_fest_pr.network, "steam", False))):
                                        continue
                                    _fsl_pr = self.fluid_state_slices.get(_fk_pr)
                                    _fms_pr = self.fluid_measurement_slices.get(_fk_pr)
                                    if _fsl_pr is None or _fms_pr is None or int(_fsl_pr.stop) > int(result.x.size):
                                        continue
                                    _fs_pr, _fe_pr = int(_fms_pr.start), int(_fms_pr.stop)
                                    _fc_pr = _fe_pr - _fs_pr
                                    _ftbl_pr = getattr(getattr(_fest_pr, "active_measurements", None), "table", None)
                                    if _fc_pr <= 0 or _ftbl_pr is None or int(_ftbl_pr.value.size) != _fc_pr:
                                        continue
                                    _wf_pr = np.zeros(_fc_pr, dtype=np.float64)
                                    _zf_pr = np.asarray(_ftbl_pr.value, dtype=np.float64).copy()
                                    _pf_pr = np.ones(_fc_pr, dtype=bool)
                                    for _rl_pr in range(_fc_pr):
                                        _lp_pr = _g2loc_pr.get(_fs_pr + _rl_pr)
                                        if _lp_pr is not None and 0 <= _lp_pr < rows.size:
                                            _wf_pr[_rl_pr] = float(_cur_w_pr[_lp_pr])
                                            _zf_pr[_rl_pr] = float(self._multi_energy_z[int(rows[_lp_pr])])
                                            _pf_pr[_rl_pr] = bool(me_is_pseudo[int(rows[_lp_pr])])
                                    _tbs_pr, _ = _fest_pr._decoupled_thermal_irls_bad_scores(
                                        np.asarray(result.x[_fsl_pr], dtype=np.float64),
                                        _zf_pr,
                                        _wf_pr,
                                        _pf_pr,
                                    )
                                    for _rfb_pr, _scb_pr in _tbs_pr.items():
                                        _lpb_pr = _g2loc_pr.get(_fs_pr + int(_rfb_pr))
                                        if _lpb_pr is not None and 0 <= _lpb_pr < rows.size and bool(_unprot_pr[_lpb_pr]):
                                            _pr_th_irls_hits.add(_lpb_pr)
                                            if float(_scb_pr) > float(_cur_u_pr[_lpb_pr]):
                                                _cur_u_pr[_lpb_pr] = float(_scb_pr)
                            _u_unp_pr = np.where(_unprot_pr, _cur_u_pr, -1.0)
                            _pr_gate = max(6.0, 2.0 * float(threshold))
                            _cand_locs_pr = np.flatnonzero(np.isfinite(_u_unp_pr) & (_u_unp_pr > _pr_gate))
                            if _cand_locs_pr.size == 0:
                                break
                            _cand_order_pr = _cand_locs_pr[np.argsort(-_u_unp_pr[_cand_locs_pr])]
                            # 严格列覆盖 + 稀疏结构秩守卫：遍历候选找出首个删后保持满结构秩的测点
                            _best_loc_pr = -1
                            _h_pr_csr = (
                                (result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr())
                                if (result.H is not None and is_sparse_matrix(result.H) and int(result.H.shape[0]) == int(rows.size))
                                else None
                            )
                            _act_pr = np.ones(rows.size, dtype=bool)
                            _cd_pr = compute_active_column_degrees(_h_pr_csr, _act_pr, _cur_w_pr) if _h_pr_csr is not None else None
                            _base_rank_pr = int(sparse_structural_rank(_h_pr_csr)) if _h_pr_csr is not None else 0
                            for _loc_try in _cand_order_pr[:16].tolist():
                                if _h_pr_csr is not None and _cd_pr is not None:
                                    _safe_pr, _ = filter_batch_preserving_column_coverage(_h_pr_csr, [_loc_try], _cd_pr)
                                    if not _safe_pr:
                                        continue
                                    _keep_try = np.ones(rows.size, dtype=bool)
                                    _keep_try[_loc_try] = False
                                    if int(sparse_structural_rank(_h_pr_csr[_keep_try])) < _base_rank_pr:
                                        continue
                                _best_loc_pr = int(_loc_try)
                                break
                            if _best_loc_pr < 0:
                                break
                            _best_u_pr = float(_u_unp_pr[_best_loc_pr])
                            _cand_g_pr = int(rows[_best_loc_pr])
                            _trial_rows_pr = np.delete(rows, _best_loc_pr)
                            _snap_pr = _snapshot_fluid_masks()
                            try:
                                _res_pr = self._estimate_multi_energy(
                                    x0=result.x.copy(),
                                    measurement_rows=_trial_rows_pr,
                                    verbose=verbose,
                                    final_diagnostics=True,
                                    observability=None,
                                    _hint_lm_damping=0.0,
                                    _max_iter_cap=min(int(self.max_iter), 60),
                                    _skip_terminal_alm=False,
                                    _allow_bdr_inexact_stop=False,
                                )
                            except BaseException:
                                _restore_me_fluid_states(_snap_pr)
                                me_inc_state["ctx"] = None
                                raise
                            # 同剩余子集基准目标验收：扣除被删行本身残差平方贡献，严禁机械删项放行残余恶化解
                            _obj_pr_cur = float(self._weighted_objective(_cur_w_pr, result.residual))
                            _rm_pr_c = 0.5 * float(_cur_w_pr[_best_loc_pr]) * (float(result.residual[_best_loc_pr]) ** 2)
                            _kept_pr_cur = max(0.0, _obj_pr_cur - _rm_pr_c) if np.isfinite(_rm_pr_c) else _obj_pr_cur
                            if (
                                _res_pr.converged
                                and np.isfinite(_res_pr.objective)
                                and _res_pr.objective <= _kept_pr_cur * 1.005 + 1.0e-6
                                and _res_pr.objective < _obj_pr_cur * 0.995
                            ):
                                _m_obj_pr = measurement_from_table_row(self._multi_energy_measurement_table, _cand_g_pr)
                                _z_est_pr = (
                                    float(result.z_est[_best_loc_pr])
                                    if (result.z_est is not None and _best_loc_pr < result.z_est.size)
                                    else float(_m_obj_pr.value)
                                )
                                removed.append(
                                    BadDataItem(
                                        measurement=_m_obj_pr,
                                        residual=float(result.residual[_best_loc_pr]),
                                        normalized_residual=_best_u_pr,
                                        estimated_value=_z_est_pr,
                                        measured_value=float(self._multi_energy_z[_cand_g_pr]),
                                        row_pos=int(_best_loc_pr),
                                    )
                                )
                                removed_global_rows.append(_cand_g_pr)
                                rows = _trial_rows_pr
                                result = _res_pr
                                if (not _pr_th_irls_hits) and (not bool(getattr(result, "_robust_reweighted_converged", False))):
                                    # 原始权重精解已收敛且残差健康时即刻闭合（若本轮刚移除解耦热力显影粗差则进入下轮复核是否仍有残余守恒违约）
                                    _u_after_pr = np.sqrt(np.maximum(self._multi_energy_weight[rows], 0.0)) * np.abs(result.residual)
                                    _unp_after_pr = (rows < ctrl_start) & (~me_is_pseudo[rows]) & (self._multi_energy_weight[rows] > 0.0)
                                    if (not bool(np.any(_unp_after_pr))) or float(np.max(_u_after_pr[_unp_after_pr])) <= max(6.0, 2.0 * float(threshold)):
                                        break
                            else:
                                _restore_fluid_masks(_snap_pr)
                                me_inc_state["ctx"] = None
                                break
                else:
                    _restore_fluid_masks(snap_me_final_all)
            # 终解后验一致性重纳入检验（统一调用 se_bdr_engine）：
            # 提前定义重纳入事务闭环辅助函数，避免未收敛有限解经终端流形投影翻转 converged=True 后触发 UnboundLocalError
            _me_ra_ctx: Dict[str, Any] = {}

            def _snap_me_ra():
                return (
                    {
                        _fk_ra: _fest_ra.snapshot_runtime_state()
                        for _fk_ra, _fest_ra in self.fluid_estimators.items()
                    },
                    self._last_factor_snapshot,
                    self._last_estimate_cholmod_factor,
                    self._last_estimate_linear_factor,
                    self._last_estimate_aat_runtime,
                    self.multi_energy_estimate_result,
                    self.multi_energy_observability_result,
                    getattr(self, "_multi_energy_observability_cache", None),
                )

            def _run_me_ra_trial(ra_glob_rows: List[int]):
                _me_ra_ctx.clear()
                _saved_w_ra = self._multi_energy_weight[ra_glob_rows].copy()
                _saved_z_ra = self._multi_energy_z[ra_glob_rows].copy()
                trial_ra_rows = np.unique(np.concatenate([rows, np.asarray(ra_glob_rows, dtype=np.int64)]))
                _me_ra_ctx["saved_w"] = _saved_w_ra
                _me_ra_ctx["saved_z"] = _saved_z_ra
                _me_ra_ctx["trial_rows"] = trial_ra_rows
                _me_ra_ctx["rows"] = ra_glob_rows
                self._multi_energy_weight[ra_glob_rows] = orig_me_weights[ra_glob_rows]
                self._multi_energy_z[ra_glob_rows] = orig_me_z[ra_glob_rows]
                _tr_ra = self._estimate_multi_energy(
                    x0=(
                        np.asarray(_me_ra_ctx["x0_override"], dtype=np.float64).copy()
                        if _me_ra_ctx.get("x0_override") is not None
                        else result.x.copy()
                    ),
                    measurement_rows=trial_ra_rows,
                    verbose=verbose,
                    final_diagnostics=True,
                    observability=None,
                    _hint_lm_damping=0.0,
                    _max_iter_cap=min(int(self.max_iter), 60),
                    _skip_terminal_alm=True,
                    _allow_bdr_inexact_stop=False,
                )
                # 原子事务闭环：在返回给重纳入验收器前即刻执行终端流形投影，
                # 严防跳过 ALM 的虚低目标蒙混过关、正式提交后一闭合流形即引发热平衡/目标核爆。
                if (
                    _tr_ra is not None
                    and _tr_ra.x is not None
                    and np.all(np.isfinite(_tr_ra.x))
                    and (_tr_ra.converged or np.isfinite(_tr_ra.objective))
                ):
                    _tr_ra = self._apply_multi_energy_terminal_projection(
                        _tr_ra,
                        trial_ra_rows,
                        allow_robust_kkt_cert=True,
                    )
                return _tr_ra

            def _rollback_me_ra(snap_ra):
                ra_glob_rows = _me_ra_ctx.get("rows", [])
                if ra_glob_rows:
                    self._multi_energy_weight[ra_glob_rows] = _me_ra_ctx["saved_w"]
                    self._multi_energy_z[ra_glob_rows] = _me_ra_ctx["saved_z"]
                fluid_snap_ra, saved_fs, saved_cf, saved_lf, saved_rt, saved_er, saved_or, saved_oc = snap_ra
                for _fk_ra, state_ra in fluid_snap_ra.items():
                    _fest_ra = self.fluid_estimators.get(_fk_ra)
                    if _fest_ra is not None:
                        _fest_ra.restore_runtime_state(state_ra)
                if self._bdr_shared_aat_holder is not None:
                    # 共享 aat_solver 已被再纳入试探原位覆写，回滚时显式失效底层缓存因子并清空旧因子快照
                    _ra_sh_h = self._bdr_shared_aat_holder
                    _ra_sh_s = _ra_sh_h.get("solver") if isinstance(_ra_sh_h, dict) else None
                    if _ra_sh_s is not None and hasattr(_ra_sh_s, "invalidate_cached_factor"):
                        _ra_sh_s.invalidate_cached_factor()
                    self._last_factor_snapshot = None
                    self._last_estimate_cholmod_factor = None
                    self._last_estimate_linear_factor = None
                    self._last_estimate_aat_runtime = None
                else:
                    self._last_factor_snapshot = saved_fs
                    self._last_estimate_cholmod_factor = saved_cf
                    self._last_estimate_linear_factor = saved_lf
                    self._last_estimate_aat_runtime = saved_rt
                self.multi_energy_estimate_result = saved_er
                self.multi_energy_observability_result = saved_or
                self._multi_energy_observability_cache = saved_oc

            def _eval_me_ra_resid(xv_ra: np.ndarray) -> np.ndarray:
                # 统一调用 _multi_energy_measurement_residual 保留 AC 相角 [-π, π] 圆周折返
                z_ra_full = self._evaluate_multi_energy(xv_ra)
                saved_z_ra = self._multi_energy_z
                try:
                    self._multi_energy_z = orig_me_z
                    return self._multi_energy_measurement_residual(z_ra_full)
                finally:
                    self._multi_energy_z = saved_z_ra

            _ra_me_row_thr = None
            if me_global_row_thr is not None:
                _rt_tmp_me = np.asarray(me_global_row_thr, dtype=np.float64).copy()
                _bad_rt_me = (~np.isfinite(_rt_tmp_me)) | (_rt_tmp_me <= 0.0)
                if np.any(_bad_rt_me):
                    _rt_tmp_me[_bad_rt_me] = float(threshold)
                _ra_me_row_thr = _rt_tmp_me

            # 先闭合基线解的终端守恒流形投影，再在精确流形上统一执行最多 2 轮原子事务后验洗冤重纳入：
            # 1) 基线与重纳入试探均处于同一闭合流形（严格苹果对苹果），根除“已投影试探对比未投影基线”导致的健康测点洗冤误拒；
            # 2) 重纳入试探已在 _run_me_ra_trial 内闭合流形并联合验收，消除重复 ALM 投影开销及提交后流形核爆无回滚风险。
            if result.converged or (np.isfinite(result.objective) and np.all(np.isfinite(result.x))):
                result = self._apply_multi_energy_terminal_projection(
                    result,
                    rows,
                    allow_robust_kkt_cert=True,
                )
            def _run_me_post_bdr_reinclusion(*, exclude_reanchored: bool = False) -> bool:
                """对当前已收敛多能解执行最多 2 轮事务性终解后验一致性重纳入。"""
                nonlocal result, removed, removed_global_rows, rows
                if not (
                    result.converged
                    and removed
                    and len(removed_global_rows) == len(removed)
                    and result.x is not None
                    and np.all(np.isfinite(result.x))
                ):
                    return False
                excl_set = set(reanchored_me_global_rows) if (exclude_reanchored and reanchored_me_global_rows) else None
                any_accepted = False
                for _ra_pass_me in range(2):
                    if not (
                        result.converged
                        and removed
                        and len(removed_global_rows) == len(removed)
                        and result.x is not None
                        and np.all(np.isfinite(result.x))
                    ):
                        break
                    ra_me_ok, ra_me_res, ra_pos_list, ra_glob_acc = run_transactional_post_bdr_re_inclusion(
                        result,
                        removed_global_rows,
                        orig_weights=orig_me_weights,
                        orig_z=orig_me_z,
                        base_threshold=float(threshold),
                        eval_z_post_fn=self._evaluate_multi_energy,
                        eval_residual_fn=_eval_me_ra_resid,
                        run_trial_fn=_run_me_ra_trial,
                        extract_trial_residuals_fn=lambda tr_r, r_rows: (
                            tr_r.residual[np.searchsorted(_me_ra_ctx["trial_rows"], np.asarray(r_rows, dtype=np.int64))]
                            if tr_r.residual is not None
                            else None
                        ),
                        excluded_rows=excl_set,
                        snapshot_fn=_snap_me_ra,
                        rollback_fn=_rollback_me_ra,
                        row_thresholds=_ra_me_row_thr,
                    )
                    if not ra_me_ok:
                        break
                    any_accepted = True
                    ra_drop = set(ra_pos_list)
                    reanchored_me_global_rows.difference_update(ra_glob_acc)
                    removed = [it for idx_r, it in enumerate(removed) if idx_r not in ra_drop]
                    removed_global_rows = [gr_v for idx_r, gr_v in enumerate(removed_global_rows) if idx_r not in ra_drop]
                    rows = _me_ra_ctx["trial_rows"]
                    result = ra_me_res
                return any_accepted

            me_reinc_attempted = bool(result.converged and removed)
            _run_me_post_bdr_reinclusion(exclude_reanchored=bool(reanchored_me_global_rows))
            _pp_th_adopted = False
            # 终端水力守恒流形投影后热力/蒸汽守恒残余粗差闭环：
            # 当水力流形投影闭合零流/微流后，原先被弱流掩蔽的高杠杆温度/比焓粗差会瞬间暴露出显著
            # TS_BALANCE/TR_BALANCE/H_BALANCE 违约；若解耦热力 IRLS 检出此类确定性粗差且移除后保持满秩并显著降目标，
            # 事务性剔除并重做终端投影闭环（投影后无热力守恒冲突时微秒直返，零额外开销）。
            if (
                result.converged
                and result.x is not None
                and np.all(np.isfinite(result.x))
                and result.residual is not None
                and int(result.residual.size) == int(rows.size)
                and len(removed) < int(ext_remove_limit)
                and any(
                    bool(getattr(_f_pp.network, "thermal", False)) or bool(getattr(_f_pp.network, "steam", False))
                    for _f_pp in self.fluid_estimators.values()
                )
            ):
                for _pp_th_pass in range(4):
                    if len(removed) >= int(ext_remove_limit):
                        break
                    _cur_w_pp = self._multi_energy_weight[rows]
                    _unp_pp = (rows < ctrl_start) & (~me_is_pseudo[rows]) & (_cur_w_pp > 0.0)
                    if reanchored_me_global_rows:
                        _unp_pp = _unp_pp & (~np.isin(rows, list(reanchored_me_global_rows)))
                    if not bool(np.any(_unp_pp)):
                        break
                    _g2loc_pp = {int(gr_p): int(lp_p) for lp_p, gr_p in enumerate(rows.tolist())}
                    _pp_scores: Dict[int, float] = {}
                    for _fk_pp, _fest_pp in self.fluid_estimators.items():
                        if not (bool(getattr(_fest_pp.network, "thermal", False)) or bool(getattr(_fest_pp.network, "steam", False))):
                            continue
                        _fsl_pp = self.fluid_state_slices.get(_fk_pp)
                        _fms_pp = self.fluid_measurement_slices.get(_fk_pp)
                        if _fsl_pp is None or _fms_pp is None or int(_fsl_pp.stop) > int(result.x.size):
                            continue
                        _fs_pp, _fe_pp = int(_fms_pp.start), int(_fms_pp.stop)
                        _fc_pp = _fe_pp - _fs_pp
                        _ftbl_pp = getattr(getattr(_fest_pp, "active_measurements", None), "table", None)
                        if _fc_pp <= 0 or _ftbl_pp is None or int(_ftbl_pp.value.size) != _fc_pp:
                            continue
                        _wf_pp = np.zeros(_fc_pp, dtype=np.float64)
                        _zf_pp = np.asarray(_ftbl_pp.value, dtype=np.float64).copy()
                        _pf_pp = np.ones(_fc_pp, dtype=bool)
                        for _rl_pp in range(_fc_pp):
                            _lp_pp = _g2loc_pp.get(_fs_pp + _rl_pp)
                            if _lp_pp is not None and 0 <= _lp_pp < rows.size:
                                _wf_pp[_rl_pp] = float(_cur_w_pp[_lp_pp])
                                _zf_pp[_rl_pp] = float(self._multi_energy_z[int(rows[_lp_pp])])
                                _pf_pp[_rl_pp] = bool(me_is_pseudo[int(rows[_lp_pp])])
                        _tbs_pp, _ = _fest_pp._decoupled_thermal_irls_bad_scores(
                            np.asarray(result.x[_fsl_pp], dtype=np.float64),
                            _zf_pp,
                            _wf_pp,
                            _pf_pp,
                        )
                        for _rfb_pp, _scb_pp in _tbs_pp.items():
                            _lpb_pp = _g2loc_pp.get(_fs_pp + int(_rfb_pp))
                            if _lpb_pp is not None and 0 <= _lpb_pp < rows.size and bool(_unp_pp[_lpb_pp]):
                                if float(_scb_pp) > _pp_scores.get(_lpb_pp, 0.0):
                                    _pp_scores[_lpb_pp] = float(_scb_pp)
                    if not _pp_scores:
                        break
                    _cand_ord_pp = sorted(_pp_scores.keys(), key=lambda lp_k: _pp_scores[lp_k], reverse=True)
                    _h_pp_csr = (
                        (result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr())
                        if (result.H is not None and is_sparse_matrix(result.H) and int(result.H.shape[0]) == int(rows.size))
                        else None
                    )
                    _cd_pp = compute_active_column_degrees(_h_pp_csr, np.ones(rows.size, dtype=bool), _cur_w_pp) if _h_pp_csr is not None else None
                    _base_rk_pp = int(sparse_structural_rank(_h_pp_csr)) if _h_pp_csr is not None else 0
                    _pick_loc_pp = -1
                    for _lt_pp in _cand_ord_pp[:8]:
                        if _h_pp_csr is not None and _cd_pp is not None:
                            _ok_pp, _ = filter_batch_preserving_column_coverage(_h_pp_csr, [_lt_pp], _cd_pp)
                            if not _ok_pp:
                                continue
                            _kp_pp = np.ones(rows.size, dtype=bool)
                            _kp_pp[_lt_pp] = False
                            if int(sparse_structural_rank(_h_pp_csr[_kp_pp])) < _base_rk_pp:
                                continue
                        _pick_loc_pp = int(_lt_pp)
                        break
                    if _pick_loc_pp < 0:
                        break
                    _cand_g_pp = int(rows[_pick_loc_pp])
                    _trial_rows_pp = np.delete(rows, _pick_loc_pp)
                    _snap_pp = _snapshot_me_fluid_states()
                    _snap_pp_fac = (
                        self._last_factor_snapshot,
                        self._last_estimate_cholmod_factor,
                        self._last_estimate_linear_factor,
                        self._last_estimate_aat_runtime,
                        self.multi_energy_observability_result,
                        self._multi_energy_observability_cache,
                    )
                    _snap_pp_res = self.multi_energy_estimate_result

                    def _rollback_pp_th_trial() -> None:
                        _restore_me_fluid_states(_snap_pp)
                        _pp_sh_h = self._bdr_shared_aat_holder
                        if _pp_sh_h is not None:
                            _pp_sh_s = _pp_sh_h.get("solver") if isinstance(_pp_sh_h, dict) else None
                            if _pp_sh_s is not None and hasattr(_pp_sh_s, "invalidate_cached_factor"):
                                _pp_sh_s.invalidate_cached_factor()
                            self._last_factor_snapshot = None
                            self._last_estimate_cholmod_factor = None
                            self._last_estimate_linear_factor = None
                            self._last_estimate_aat_runtime = None
                        else:
                            (
                                self._last_factor_snapshot,
                                self._last_estimate_cholmod_factor,
                                self._last_estimate_linear_factor,
                                self._last_estimate_aat_runtime,
                            ) = _snap_pp_fac[:4]
                        self.multi_energy_observability_result = _snap_pp_fac[4]
                        self._multi_energy_observability_cache = _snap_pp_fac[5]
                        self.multi_energy_estimate_result = _snap_pp_res
                        me_inc_state["ctx"] = None

                    try:
                        _res_pp = self._estimate_multi_energy(
                            x0=result.x.copy(),
                            measurement_rows=_trial_rows_pp,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=None,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=min(int(self.max_iter), 60),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if _res_pp is not None and np.isfinite(_res_pp.objective) and _res_pp.x is not None and np.all(np.isfinite(_res_pp.x)):
                            _res_pp = self._apply_multi_energy_terminal_projection(
                                _res_pp,
                                _trial_rows_pp,
                                allow_robust_kkt_cert=True,
                            )
                    except BaseException:
                        _rollback_pp_th_trial()
                        raise
                    _obj_pp_cur = float(result.objective) if np.isfinite(result.objective) else np.inf
                    _w_pp_row = float(self._multi_energy_weight[_cand_g_pp])
                    _rm_pp_c = 0.5 * _w_pp_row * (float(result.residual[_pick_loc_pp]) ** 2)
                    _kept_pp_cur = max(0.0, _obj_pp_cur - _rm_pp_c) if (np.isfinite(_obj_pp_cur) and np.isfinite(_rm_pp_c)) else _obj_pp_cur
                    if (
                        _res_pp is not None
                        and bool(_res_pp.converged)
                        and np.isfinite(_res_pp.objective)
                        and float(_res_pp.objective) <= _kept_pp_cur * 1.005 + 1.0e-6
                        and (
                            float(_res_pp.objective) < _obj_pp_cur * 0.995
                            or (_obj_pp_cur - float(_res_pp.objective)) >= max(8.0, 0.25 * (float(threshold) ** 2))
                        )
                    ):
                        _m_pp = measurement_from_table_row(self._multi_energy_measurement_table, _cand_g_pp)
                        _ze_pp = (
                            float(result.z_est[_pick_loc_pp])
                            if (result.z_est is not None and _pick_loc_pp < result.z_est.size)
                            else float(_m_pp.value)
                        )
                        removed.append(
                            BadDataItem(
                                measurement=_m_pp,
                                residual=float(result.residual[_pick_loc_pp]),
                                normalized_residual=float(_pp_scores[_pick_loc_pp]),
                                estimated_value=_ze_pp,
                                measured_value=float(self._multi_energy_z[_cand_g_pp]),
                                row_pos=int(_pick_loc_pp),
                            )
                        )
                        removed_global_rows.append(_cand_g_pp)
                        rows = _trial_rows_pp
                        result = _res_pp
                        _pp_th_adopted = True
                    else:
                        _rollback_pp_th_trial()
                        break
            # 多能热网终态热力学第二定律严重倒挂（T_s < T_r - 5°C）事务性消缺闭环：
            # 对齐单流体路径，针对无换热器/无储热的常规供热子域清剿叶端/微流高权供回水温度粗差
            if (
                result.converged
                and result.x is not None
                and np.all(np.isfinite(result.x))
                and result.residual is not None
                and int(result.residual.size) == int(rows.size)
                and len(removed) < int(ext_remove_limit)
                and self.fluid_estimators
            ):
                _tried_inv_me: set = set()
                for _inv_me_pass in range(8):
                    if len(removed) >= int(ext_remove_limit):
                        break
                    _rows_pos_inv = {int(gr_i): int(lp_i) for lp_i, gr_i in enumerate(rows.tolist())}
                    _me_inv_cands = []
                    for _fk_inv, _fest_inv in self.fluid_estimators.items():
                        if not bool(getattr(_fest_inv.network, "thermal", False)):
                            continue
                        _fsl_inv = self.fluid_state_slices.get(_fk_inv)
                        _fms_inv = self.fluid_measurement_slices.get(_fk_inv)
                        if _fsl_inv is None or _fms_inv is None or int(_fsl_inv.stop) > int(result.x.size):
                            continue
                        _fs_inv, _fe_inv = int(_fms_inv.start), int(_fms_inv.stop)
                        _fc_inv = _fe_inv - _fs_inv
                        if _fc_inv <= 0:
                            continue
                        _act_loc_inv = np.asarray(
                            [(_fs_inv + _li) in _rows_pos_inv for _li in range(_fc_inv)],
                            dtype=bool,
                        )
                        _w_loc_inv = np.asarray(self._multi_energy_weight[_fs_inv:_fe_inv], dtype=np.float64)
                        _z_loc_inv = np.asarray(self._multi_energy_z[_fs_inv:_fe_inv], dtype=np.float64)
                        _ps_loc_inv = np.asarray(me_is_pseudo[_fs_inv:_fe_inv], dtype=bool)
                        _sub_cands = _fest_inv._find_terminal_ts_tr_inversion_bad_rows(
                            np.asarray(result.x[_fsl_inv], dtype=np.float64),
                            active_mask=_act_loc_inv,
                            weight_vec=_w_loc_inv,
                            is_pseudo_mask=_ps_loc_inv,
                            z_vec=_z_loc_inv,
                            min_inversion_c=5.0,
                        )
                        for _r_loc_i, _dep_i, _t_anc_i, _scol_loc_i, _nd_i, _is_sup_i in _sub_cands:
                            _gr_i = _fs_inv + int(_r_loc_i)
                            if _gr_i in _tried_inv_me or _gr_i in reanchored_me_global_rows:
                                continue
                            _lp_i = _rows_pos_inv.get(_gr_i, -1)
                            if _lp_i < 0:
                                continue
                            _me_inv_cands.append(
                                (
                                    float(_dep_i),
                                    int(_gr_i),
                                    int(_lp_i),
                                    float(_t_anc_i),
                                    int(_fsl_inv.start) + int(_scol_loc_i),
                                    _fk_inv,
                                    int(_nd_i),
                                )
                            )
                    if not _me_inv_cands:
                        break
                    _me_inv_cands.sort(key=lambda item: item[0], reverse=True)
                    _old_dep_m, _gr_inv_m, _lp_inv_m, _t_anc_m, _g_scol_m, _fk_inv_m, _nd_inv_m = _me_inv_cands[0]
                    _tried_inv_me.add(_gr_inv_m)
                    _h_inv_m_csr = (
                        (result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr())
                        if (result.H is not None and is_sparse_matrix(result.H) and int(result.H.shape[0]) == int(rows.size))
                        else None
                    )
                    _can_del_inv_m = True
                    if _h_inv_m_csr is not None:
                        _act_m_inv = np.ones(rows.size, dtype=bool)
                        _w_m_inv = np.asarray(self._multi_energy_weight[rows], dtype=np.float64)
                        _cd_m_inv = compute_active_column_degrees(_h_inv_m_csr, _act_m_inv, _w_m_inv)
                        _ok_cm, _ = filter_batch_preserving_column_coverage(_h_inv_m_csr, [_lp_inv_m], _cd_m_inv)
                        if not _ok_cm:
                            _can_del_inv_m = False
                        else:
                            _ok_rm, _ = filter_batch_preserving_structural_rank(
                                _h_inv_m_csr,
                                _act_m_inv,
                                _w_m_inv,
                                [_lp_inv_m],
                                baseline_col_deg=_cd_m_inv,
                            )
                            if not _ok_rm:
                                _can_del_inv_m = False
                    _w_inv_m_save = float(self._multi_energy_weight[_gr_inv_m])
                    _z_inv_m_save = float(self._multi_energy_z[_gr_inv_m])
                    _ps_inv_m_save = bool(me_is_pseudo[_gr_inv_m])
                    _snap_fl_inv_m = _snapshot_me_fluid_states()
                    _snap_res_inv_m = (
                        self.multi_energy_estimate_result,
                        self._last_factor_snapshot,
                        self._last_estimate_cholmod_factor,
                        self._last_estimate_linear_factor,
                        self._last_estimate_aat_runtime,
                    )

                    def _rollback_inv_m_trial() -> None:
                        self._multi_energy_weight[_gr_inv_m] = _w_inv_m_save
                        self._multi_energy_z[_gr_inv_m] = _z_inv_m_save
                        me_is_pseudo[_gr_inv_m] = _ps_inv_m_save
                        _restore_me_fluid_states(_snap_fl_inv_m)
                        (
                            self.multi_energy_estimate_result,
                            self._last_factor_snapshot,
                            self._last_estimate_cholmod_factor,
                            self._last_estimate_linear_factor,
                            self._last_estimate_aat_runtime,
                        ) = _snap_res_inv_m
                        _sh_im = self._bdr_shared_aat_holder
                        if isinstance(_sh_im, dict) and _sh_im.get("solver") is not None:
                            _sh_im["solver"].invalidate_cached_factor()
                        me_inc_state["ctx"] = None

                    _obj_inv_m_cur = float(result.objective) if np.isfinite(result.objective) else np.inf
                    _rm_inv_mc = 0.5 * _w_inv_m_save * (float(result.residual[_lp_inv_m]) ** 2)
                    _kept_inv_m = max(0.0, _obj_inv_m_cur - _rm_inv_mc) if (np.isfinite(_obj_inv_m_cur) and np.isfinite(_rm_inv_mc)) else _obj_inv_m_cur
                    _x_seed_inv_m = np.asarray(result.x, dtype=np.float64).copy()
                    if 0 <= _g_scol_m < int(_x_seed_inv_m.size):
                        _x_seed_inv_m[_g_scol_m] = float(_t_anc_m)
                    if _can_del_inv_m:
                        _trial_rows_inv_m = np.delete(rows, _lp_inv_m)
                    else:
                        _trial_rows_inv_m = rows
                        self._multi_energy_weight[_gr_inv_m] = min(_w_inv_m_save, 1.0e-4)
                        self._multi_energy_z[_gr_inv_m] = float(_t_anc_m)
                        me_is_pseudo[_gr_inv_m] = True
                    try:
                        _res_inv_m = self._estimate_multi_energy(
                            x0=_x_seed_inv_m,
                            measurement_rows=_trial_rows_inv_m,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=None,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=int(self.max_iter),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if _res_inv_m is not None and np.isfinite(_res_inv_m.objective) and _res_inv_m.x is not None and np.all(np.isfinite(_res_inv_m.x)):
                            _res_inv_m = self._apply_multi_energy_terminal_projection(
                                _res_inv_m,
                                _trial_rows_inv_m,
                                allow_robust_kkt_cert=True,
                            )
                    except BaseException:
                        _rollback_inv_m_trial()
                        raise
                    _inv_m_accept = False
                    if (
                        _res_inv_m is not None
                        and bool(_res_inv_m.converged)
                        and _res_inv_m.x is not None
                        and np.all(np.isfinite(_res_inv_m.x))
                        and np.isfinite(_res_inv_m.objective)
                        and float(_res_inv_m.objective) <= _kept_inv_m * 1.01 + 1.0e-4
                    ):
                        _fest_chk = self.fluid_estimators[_fk_inv_m]
                        _fsl_chk = self.fluid_state_slices[_fk_inv_m]
                        _x_f_after = _res_inv_m.x[_fsl_chk]
                        _t_f_after = _x_f_after[_fest_chk.base_temperature : _fest_chk.base_enthalpy]
                        _new_dep_m = float(
                            _t_f_after[_fest_chk.network.return_temperature_state_by_node[_nd_inv_m]]
                            - _t_f_after[_fest_chk.network.supply_temperature_state_by_node[_nd_inv_m]]
                        )
                        if _new_dep_m <= max(2.0, 0.25 * _old_dep_m):
                            _inv_m_accept = True
                    if _inv_m_accept:
                        _m_inv_m = measurement_from_table_row(self._multi_energy_measurement_table, _gr_inv_m)
                        _ze_inv_m = (
                            float(result.z_est[_lp_inv_m])
                            if (result.z_est is not None and _lp_inv_m < result.z_est.size)
                            else float(_t_anc_m)
                        )
                        removed.append(
                            BadDataItem(
                                measurement=_m_inv_m,
                                residual=float(_z_inv_m_save - float(_t_anc_m)),
                                normalized_residual=float(max(float(threshold) + 1.0, abs(_z_inv_m_save - float(_t_anc_m)) * float(np.sqrt(max(_w_inv_m_save, 1.0e-12))))),
                                estimated_value=_ze_inv_m,
                                measured_value=float(_z_inv_m_save),
                                row_pos=int(_lp_inv_m),
                            )
                        )
                        if _can_del_inv_m:
                            removed_global_rows.append(_gr_inv_m)
                            rows = _trial_rows_inv_m
                        else:
                            removed_global_rows.append(-1)
                            reanchored_me_global_rows.add(_gr_inv_m)
                        result = _res_inv_m
                        _pp_th_adopted = True
                    else:
                        _rollback_inv_m_trial()
            # BDR 删后保秩弱先验补锚闭环（Post-BDR Lost-Anchor Sub-Island Closure）：
            # 置于终端守恒流形投影之后，确保投影闭合零流量/边界后新暴露的失锚孤岛也能被精确捕获。
            _rk_post_adopted, result = _try_me_rank_reanchor(result, allow_unconverged=False)
            # BDR 终态水力无锚漂浮空洞图拉普拉斯调和复位 + 事务性 Post-BDR 复苏闭环：
            # 根治高权坏压先误杀邻域好压/好流、后删自身导致整片负荷子图失锚滞留于爆管伪态并锁死重纳入的隐患。
            _hv_post_adopted = False
            if (
                result.converged
                and removed
                and len(removed_global_rows) == len(removed)
                and result.x is not None
                and np.all(np.isfinite(result.x))
                and self.fluid_estimators
            ):
                for _hv_pass in range(2):
                    if not (result.converged and removed and len(removed_global_rows) == len(removed)):
                        break
                    x_harm_me = result.x.copy()
                    any_hv_void = False
                    _rows_set_hv = set(int(gr_v) for gr_v in rows.tolist())
                    for _fk_hv, _fest_hv in self.fluid_estimators.items():
                        _fsl_hv = self.fluid_state_slices.get(_fk_hv)
                        _fms_hv = self.fluid_measurement_slices.get(_fk_hv)
                        if _fsl_hv is None or _fms_hv is None or int(_fsl_hv.stop) > int(x_harm_me.size):
                            continue
                        _fs_hv, _fe_hv = int(_fms_hv.start), int(_fms_hv.stop)
                        _fc_hv = _fe_hv - _fs_hv
                        if _fc_hv <= 0:
                            continue
                        _rem_loc_hv = [
                            int(gr_v) - _fs_hv
                            for gr_v in removed_global_rows
                            if _fs_hv <= int(gr_v) < _fe_hv
                        ]
                        if not _rem_loc_hv:
                            continue
                        _act_loc_hv = np.asarray(
                            [(_fs_hv + _li) in _rows_set_hv for _li in range(_fc_hv)],
                            dtype=bool,
                        )
                        _w_loc_hv = np.asarray(self._multi_energy_weight[_fs_hv:_fe_hv], dtype=np.float64)
                        _ps_loc_hv = np.asarray(me_is_pseudo[_fs_hv:_fe_hv], dtype=bool)
                        _hv_out = _fest_hv.build_hydraulic_void_harmonic_seed(
                            x_harm_me[_fsl_hv],
                            active_mask=_act_loc_hv,
                            removed_local_rows=_rem_loc_hv,
                            weight_vec=_w_loc_hv,
                            is_pseudo_mask=_ps_loc_hv,
                        )
                        if _hv_out is not None:
                            _xh_dom, _, _ = _hv_out
                            x_harm_me[_fsl_hv] = _xh_dom
                            any_hv_void = True
                    if not any_hv_void:
                        break
                    # 1) 优先以调和复位种子驱动事务性 Post-BDR 重纳入，救回被爆管伪态遮蔽的空洞健康压力/流量测点
                    _hv_probe_res = copy(result)
                    _hv_probe_res.x = x_harm_me
                    _hv_excl = set(reanchored_me_global_rows) if reanchored_me_global_rows else None
                    _me_ra_ctx["x0_override"] = x_harm_me
                    try:
                        _hv_ra_ok, _hv_ra_res, _hv_ra_pos, _hv_ra_glob = run_transactional_post_bdr_re_inclusion(
                            _hv_probe_res,
                            removed_global_rows,
                            orig_weights=orig_me_weights,
                            orig_z=orig_me_z,
                            base_threshold=float(threshold),
                            eval_z_post_fn=self._evaluate_multi_energy,
                            eval_residual_fn=_eval_me_ra_resid,
                            run_trial_fn=_run_me_ra_trial,
                            extract_trial_residuals_fn=lambda tr_r, r_rows: (
                                tr_r.residual[np.searchsorted(_me_ra_ctx["trial_rows"], np.asarray(r_rows, dtype=np.int64))]
                                if tr_r.residual is not None
                                else None
                            ),
                            excluded_rows=_hv_excl,
                            snapshot_fn=_snap_me_ra,
                            rollback_fn=_rollback_me_ra,
                            ratio=0.70,
                            row_thresholds=_ra_me_row_thr,
                        )
                    finally:
                        _me_ra_ctx.pop("x0_override", None)
                    if _hv_ra_ok:
                        _hv_drop = set(_hv_ra_pos)
                        reanchored_me_global_rows.difference_update(_hv_ra_glob)
                        removed = [it for idx_r, it in enumerate(removed) if idx_r not in _hv_drop]
                        removed_global_rows = [gr_v for idx_r, gr_v in enumerate(removed_global_rows) if idx_r not in _hv_drop]
                        rows = _me_ra_ctx["trial_rows"]
                        result = _hv_ra_res
                        _hv_post_adopted = True
                        continue
                    # 2) 若空洞内无被误杀测点，以调和复位种子精算当前保留集合，脱离高流爆管滞留伪谷
                    _snap_hv_clean = _snap_me_ra()
                    _me_ra_ctx["rows"] = []
                    _hv_clean_ok = False
                    try:
                        _res_hv_c = self._estimate_multi_energy(
                            x0=x_harm_me.copy(),
                            measurement_rows=rows,
                            verbose=verbose,
                            final_diagnostics=True,
                            observability=None,
                            _hint_lm_damping=0.0,
                            _max_iter_cap=min(int(self.max_iter), 60),
                            _skip_terminal_alm=True,
                            _allow_bdr_inexact_stop=False,
                        )
                        if (
                            _res_hv_c is not None
                            and _res_hv_c.x is not None
                            and np.all(np.isfinite(_res_hv_c.x))
                            and (_res_hv_c.converged or np.isfinite(_res_hv_c.objective))
                        ):
                            _res_hv_c = self._apply_multi_energy_terminal_projection(
                                _res_hv_c,
                                rows,
                                allow_robust_kkt_cert=True,
                            )
                        _obj_cur_hv = float(result.objective) if np.isfinite(result.objective) else float("inf")
                        _obs_ok_hv = (
                            _res_hv_c is not None
                            and (_res_hv_c.observability is None or bool(_res_hv_c.observability.observable))
                        )
                        if (
                            _res_hv_c is not None
                            and bool(_res_hv_c.converged)
                            and _obs_ok_hv
                            and np.isfinite(_res_hv_c.objective)
                            and float(_res_hv_c.objective) <= _obj_cur_hv * 1.002 + 1.0e-4
                        ):
                            result = _res_hv_c
                            _hv_post_adopted = True
                            _hv_clean_ok = True
                    except Exception as _hv_exc:  # noqa: BLE001
                        warn_suppressed_exception("多能水力无锚空洞调和复位精算", _hv_exc)
                    finally:
                        if not _hv_clean_ok:
                            _rollback_me_ra(_snap_hv_clean)
                    break
            # BDR 终态接入对称的交流子域双侧贴盒界幽灵分岔上分支翻转逃逸
            _res_before_gh = result
            if (
                result.converged
                and (not self._fluid_only)
                and not bool(self._in_me_ac_ghost_escape)
            ):
                result = self._try_multi_energy_ac_ghost_branch_escape(
                    result,
                    rows=rows,
                    verbose=verbose,
                    final_diagnostics=True,
                )
            _gh_post_adopted = result is not _res_before_gh
            # 若终态热力投影/水力空洞复位/重锚/AC幽灵逃逸显著跃迁、或此前跳过后验重纳入，
            # 在最终稳态上补跑事务性 Post-BDR 重纳入，救回中期被连坐误删的终态健康量测。
            if result.converged and removed and (
                _pp_th_adopted or _hv_post_adopted or _rk_post_adopted or _gh_post_adopted or (not me_reinc_attempted)
            ):
                _run_me_post_bdr_reinclusion(exclude_reanchored=True)
            # 在 finally 复原 self._multi_energy_weight / z 之前，将最终生效的权重、量测值与伪量测状态
            # 原子同步到 result.measurement_table，保证导出表 value - z_est == residual 严格自洽
            self._multi_energy_reanchored_pseudo_ids = set()
            res_tbl_fin = getattr(result, "measurement_table", None)
            if res_tbl_fin is not None and int(res_tbl_fin.idx.size) == int(rows.size):
                res_tbl_fin.weight = np.asarray(self._multi_energy_weight[rows], dtype=np.float64).copy()
                res_tbl_fin.value = np.asarray(self._multi_energy_z[rows], dtype=np.float64).copy()
                if me_is_pseudo.size == self._multi_energy_weight.size:
                    st_fin = measurement_table_status_code(res_tbl_fin).copy()
                    # 仅将 BDR 期动态退化/重锚的真实测点标记为 PSEUDO，严禁把原始硬物理守恒约束误标为伪量测
                    promoted_global = np.asarray(me_is_pseudo, dtype=bool) & (~orig_me_is_pseudo)
                    if reanchored_me_global_rows:
                        for _rg_idx in reanchored_me_global_rows:
                            if 0 <= int(_rg_idx) < promoted_global.size:
                                promoted_global[int(_rg_idx)] = True
                    cert_promoted = promoted_global[rows] & (st_fin != MEAS_STATUS_PSEUDO)
                    if np.any(cert_promoted):
                        st_fin[cert_promoted] = MEAS_STATUS_PSEUDO
                        res_tbl_fin.status_code = st_fin
                    all_promoted_rows = promoted_global[rows]
                    if np.any(all_promoted_rows):
                        self._multi_energy_reanchored_pseudo_ids.update(
                            int(v) for v in np.asarray(res_tbl_fin.idx[all_promoted_rows], dtype=np.int64).tolist()
                        )
                if result.z_est is not None and int(result.z_est.size) == int(rows.size):
                    # 通过 _multi_energy_measurement_residual 计算终态残差，严格保持 AC 相角圆周折返语义
                    res_wrapped_fin = np.empty(rows.size, dtype=np.float64)
                    self._multi_energy_measurement_residual(result.z_est, measurement_rows=rows, out=res_wrapped_fin)
                    result.residual = res_wrapped_fin
                    result.residual_inf = float(np.max(np.abs(result.residual))) if result.residual.size else 0.0
        finally:
            self._multi_energy_weight[:] = orig_me_weights
            self._multi_energy_z[:] = orig_me_z

        populate_bad_data_device_names(removed, self.measurement_device_names)
        return result, removed

    def _build_multi_energy_coupling_results(self) -> List[object]:
        plan_by_key = {
            (plan.coupling.table_name, int(plan.coupling.idx)): plan
            for plan in self.multi_energy_se_coupling_plans
        }
        endpoint_values = {}
        if self.multi_energy_estimate_result is not None and self._multi_energy_se_layout_ready:
            endpoint_values, _endpoint_jacobians = self._multi_energy_endpoint_runtime(
                self.multi_energy_estimate_result.x,
                with_jacobian=False,
            )
        results = []
        for coupling in self.multi_energy.couplings:
            plan = plan_by_key.get((coupling.table_name, int(coupling.idx)))
            domains_ready = all(
                terminal.domain in {"ac", "dc"}
                or terminal.domain in self.fluid_estimators
                for terminal in (coupling.t1, coupling.t2)
            )
            t1_value = None
            t2_value = None
            residual = None
            source_flow = None
            t_out = None
            t_return = None
            if not coupling.active:
                status = "inactive"
            elif plan is not None and endpoint_values:
                if plan.electric_heat or plan.gas_heat:
                    is_eh = bool(plan.electric_heat)
                    source_flow = float(
                        endpoint_values[plan.heat_flow.provider][plan.heat_flow.row]
                    )
                    t_return, _is_rev_ret_diag = self._effective_heat_source_return_temperature(
                        plan, self.multi_energy_estimate_result.x, source_flow
                    )
                    fixed_src_ctrl = (str(coupling.control_type or "").strip().upper() == ("P" if is_eh else "FLOW"))
                    src_ep_ref = plan.electric if is_eh else plan.gas
                    if fixed_src_ctrl:
                        if (
                            getattr(plan, "controlled_has_state", False)
                            and src_ep_ref is not None
                            and src_ep_ref.provider in endpoint_values
                        ):
                            src_value = float(endpoint_values[src_ep_ref.provider][src_ep_ref.row])
                        else:
                            src_value = plan.electric_setpoint if is_eh else plan.gas_setpoint
                        t_out = float(self.multi_energy_estimate_result.x[plan.control_col])
                    else:
                        if (
                            getattr(plan, "controlled_has_state", False)
                            and plan.heat_temperature is not None
                            and plan.heat_temperature.provider in endpoint_values
                        ):
                            t_out = float(
                                endpoint_values[plan.heat_temperature.provider][plan.heat_temperature.row]
                            )
                        else:
                            t_out = plan.supply_temperature_set
                        if plan.control_col >= 0:
                            src_value = float(self.multi_energy_estimate_result.x[plan.control_col])
                        elif src_ep_ref is not None and src_ep_ref.provider in endpoint_values:
                            src_value = float(endpoint_values[src_ep_ref.provider][src_ep_ref.row])
                        else:
                            src_value = plan.electric_setpoint if is_eh else plan.gas_setpoint
                    if plan.t1 == src_ep_ref:
                        t1_value, t2_value = src_value, t_out
                    else:
                        t1_value, t2_value = t_out, src_value
                    if is_eh:
                        residual = electric_heat_balance_residual(
                            coupling,
                            src_value,
                            source_flow,
                            t_out,
                            t_return,
                            plan.heat_capacity,
                            plan.power_scale,
                        )
                    else:
                        residual = gas_heat_balance_residual(
                            coupling,
                            src_value,
                            source_flow,
                            t_out,
                            t_return,
                            plan.heat_capacity,
                        )
                elif plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric:
                    dependent_value = (
                        float(self.multi_energy_estimate_result.x[plan.control_col])
                        if plan.control_col >= 0
                        else float(
                            endpoint_values[plan.dependent.provider][plan.dependent.row]
                        )
                    )
                    if (
                        plan.controlled is not None
                        and getattr(plan, "controlled_has_state", False)
                        and plan.controlled.provider in endpoint_values
                    ):
                        controlled_value = float(
                            endpoint_values[plan.controlled.provider][plan.controlled.row]
                        )
                    else:
                        controlled_value = float(plan.controlled_setpoint)
                    if plan.t1 == plan.controlled:
                        t1_value, t2_value = controlled_value, dependent_value
                    else:
                        t1_value, t2_value = dependent_value, controlled_value
                    electric_value = (
                        t1_value if plan.t1.domain in {"ac", "dc"} else t2_value
                    )
                    if plan.hydrogen_electric:
                        fluid_value = t1_value if plan.t1.domain == "hydro" else t2_value
                        residual = hydrogen_electric_balance_residual(
                            coupling,
                            electric_value,
                            fluid_value,
                            plan.power_scale,
                        )
                    elif plan.gas_electric:
                        fluid_value = t1_value if plan.t1.domain == "gas" else t2_value
                        residual = gas_electric_balance_residual(
                            coupling,
                            electric_value,
                            fluid_value,
                            plan.power_scale,
                        )
                    elif plan.water_electric:
                        fluid_value = t1_value if plan.t1.domain == "water" else t2_value
                        residual = water_electric_balance_residual(
                            coupling,
                            electric_value,
                            fluid_value,
                            plan.power_scale,
                        )
                    else:
                        fluid_value = t1_value if plan.t1.domain == "steam" else t2_value
                        _h_res_raw = (
                            float(self.multi_energy_estimate_result.x[plan.steam_enthalpy_col])
                            if int(plan.steam_enthalpy_col) >= 0
                            else float(plan.condensate_enthalpy) + 2000.0
                        )
                        safe_h_res = max(
                            _h_res_raw,
                            float(plan.condensate_enthalpy) + 1.0e-3,
                        )
                        residual = steam_electric_balance_residual(
                            coupling,
                            electric_value,
                            fluid_value,
                            safe_h_res,
                            plan.condensate_enthalpy,
                            plan.power_scale,
                        )
                else:
                    t1_value = (
                        float(self.multi_energy_estimate_result.x[plan.control_col])
                        if plan.control_col >= 0
                        else float(endpoint_values[plan.t1.provider][plan.t1.row])
                    )
                    t2_value = float(endpoint_values[plan.t2.provider][plan.t2.row])
                    s1_dir = float(getattr(plan, "t1_dir_sign", 1.0))
                    s2_dir = float(getattr(plan, "t2_dir_sign", 1.0))
                    residual = (
                        (s2_dir * t2_value) * plan.t2_scale
                        - float(coupling.efficiency) * (s1_dir * t1_value) * plan.t1_scale
                    )
                normalized_tolerance = max(
                    10.0 * self.tol,
                    3.0 / np.sqrt(max(self.multi_energy_coupling_weight, 1.0)),
                )
                phys_norm = float(plan.normalization)
                # 仅在残差本身为 kW 能量单位（steam_electric，或 gas/hydrogen/water_electric 的 G2E/H2E/W2E 方向）时按 kW 尺度对齐；
                # E2G / E2H / E2W 方向返回流体流量残差，不可按电功率 kW 虚放大容差，应按流体流量尺度对齐。
                gas_dir_u = str(getattr(coupling, "gas_electric_direction", "") or "").upper()
                hydro_dir_u = str(getattr(coupling, "hydrogen_electric_direction", "") or "").upper()
                water_dir_u = str(getattr(coupling, "water_electric_direction", "") or "").upper()
                is_kw_residual = bool(
                    plan.steam_electric
                    or (plan.gas_electric and gas_dir_u != "E2G")
                    or (plan.hydrogen_electric and hydro_dir_u != "E2H")
                    or (plan.water_electric and water_dir_u != "E2W")
                )
                if is_kw_residual and plan.power_scale > 1.0:
                    e_kw = abs(float(electric_value)) * float(plan.power_scale)
                    # 仅当 plan.normalization 为电功率 p.u. 尺度（dependent 为电侧端，如 FLOW 控模式）时才乘 power_scale；
                    # 若为 P 控模式，dependent 为流体流量，plan.normalization 已经是流量尺度，绝不可乘 power_scale 虚放大容差！
                    dep_is_electric = bool(
                        plan.dependent is not None and getattr(plan.dependent, "domain", None) in {"ac", "dc"}
                    )
                    if dep_is_electric:
                        phys_norm = max(phys_norm, e_kw, float(plan.power_scale) * float(plan.normalization))
                    else:
                        phys_norm = max(e_kw, float(plan.power_scale))
                elif (plan.gas_electric or plan.hydrogen_electric or plan.water_electric) and not is_kw_residual:
                    phys_norm = max(phys_norm, abs(float(fluid_value)))
                tolerance = max(1.0e-7, normalized_tolerance * phys_norm)
                status = "balanced" if abs(residual) <= tolerance else "mismatch"
            elif domains_ready:
                status = "associated"
            else:
                status = "unavailable"
            results.append(
                SimpleNamespace(
                    coupling=coupling,
                    table_name=coupling.table_name,
                    idx=coupling.idx,
                    name=coupling.name,
                    active=coupling.active,
                    control_type=coupling.control_type,
                    e2h_coeff=coupling.e2h_coeff,
                    h2e_coeff=coupling.h2e_coeff,
                    e2g_coeff=coupling.e2g_coeff,
                    g2e_coeff=coupling.g2e_coeff,
                    e2s_coeff=coupling.e2s_coeff,
                    s2e_coeff=coupling.s2e_coeff,
                    e2w_coeff=getattr(coupling, "e2w_coeff", None),
                    w2e_coeff=getattr(coupling, "w2e_coeff", None),
                    g2h_coeff=coupling.g2h_coeff,
                    efficiency=coupling.efficiency,
                    energy_factor=coupling.energy_factor,
                    t1_value=t1_value,
                    t2_value=t2_value,
                    source_flow=(
                        source_flow
                        if plan is not None and (plan.electric_heat or plan.gas_heat) and endpoint_values
                        else None
                    ),
                    supply_temperature=(
                        t_out
                        if plan is not None and (plan.electric_heat or plan.gas_heat) and endpoint_values
                        else None
                    ),
                    return_temperature=(
                        t_return
                        if plan is not None and (plan.electric_heat or plan.gas_heat) and endpoint_values
                        else None
                    ),
                    residual=residual,
                    status=status,
                )
            )
        return results

    def _build_multi_energy_result(self, electric_result: Optional[SEResult]) -> MultiEnergySEResult:
        fluid_results = {
            name: estimator.se_result
            for name, estimator in self.fluid_estimators.items()
            if getattr(estimator, "se_result", None) is not None
        }
        has_any_domain = (not self._fluid_only) or bool(self.fluid_estimators)
        electric_converged = self._fluid_only or bool(
            self.estimate_result is not None and self.estimate_result.converged
        )
        electric_observable = self._fluid_only or bool(
            self.observability_result is not None and self.observability_result.observable
        )
        fluid_converged = all(
            self.fluid_se_rc.get(name, 1) == 0
            and getattr(estimator, "result", None) is not None
            and estimator.result.converged
            for name, estimator in self.fluid_estimators.items()
        )
        fluid_observable = all(
            getattr(estimator, "result", None) is not None
            and estimator.result.observability.observable
            for estimator in self.fluid_estimators.values()
        )
        me_obs_q = self.multi_energy_observability_result
        me_joint_observable = (me_obs_q is None) or bool(getattr(me_obs_q, "observable", True))
        # 跨能域汇总伪量测总数配额告警：即便单一子域各自未满配额，跨子域合计超额也须同步点亮透明告警
        quota_max = int(getattr(self.params, "targeted_pseudo_measurement_max", 0) or 0)
        cross_domain_quota_exceeded = False
        if quota_max > 0:
            sub_pseudo_sum = 0
            el_est_q = self.electric_estimate_result
            el_obs_q = (
                getattr(el_est_q, "observability", None)
                if el_est_q is not None
                else None
            )
            if el_obs_q is None:
                el_obs_q = self.observability_result
            if (not self._fluid_only) and el_obs_q is not None and el_obs_q is not me_obs_q:
                sub_pseudo_sum += int(getattr(el_obs_q, "pseudo_filled_state_count", 0) or 0)
                if bool(getattr(el_obs_q, "pseudo_quota_exceeded", False)):
                    cross_domain_quota_exceeded = True
            for est_q in self.fluid_estimators.values():
                f_res_q = getattr(est_q, "result", None)
                f_obs_q = getattr(f_res_q, "observability", None) if f_res_q is not None else getattr(est_q, "observability", None)
                if f_obs_q is not None:
                    sub_pseudo_sum += int(getattr(f_obs_q, "pseudo_filled_state_count", 0) or 0)
                    if bool(getattr(f_obs_q, "pseudo_quota_exceeded", False)):
                        cross_domain_quota_exceeded = True
            if me_obs_q is not None:
                me_filled_cnt = int(getattr(me_obs_q, "pseudo_filled_state_count", 0) or 0)
                sub_pseudo_sum = max(sub_pseudo_sum, me_filled_cnt)
                if bool(getattr(me_obs_q, "pseudo_quota_exceeded", False)):
                    cross_domain_quota_exceeded = True
            if sub_pseudo_sum > quota_max:
                cross_domain_quota_exceeded = True
            if cross_domain_quota_exceeded:
                if el_obs_q is not None:
                    el_obs_q.pseudo_quota_exceeded = True
                if me_obs_q is not None:
                    me_obs_q.pseudo_quota_exceeded = True
        result = MultiEnergySEResult(
            electric=electric_result,
            fluids=fluid_results,
            fluid_estimators=dict(self.fluid_estimators),
            couplings=self._build_multi_energy_coupling_results(),
            warnings=list(self.multi_energy.warnings),
            errors=dict(self.fluid_se_errors),
            converged=bool(has_any_domain and electric_converged and fluid_converged),
            observable=bool(has_any_domain and electric_observable and fluid_observable and me_joint_observable),
            pseudo_quota_exceeded=bool(cross_domain_quota_exceeded),
        )
        self.multi_energy_result = result
        if self.se_result is not None:
            self.se_result.multi_energy = result
        return result
