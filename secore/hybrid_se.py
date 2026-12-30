from __future__ import annotations

import argparse
import sys
import time
import warnings
from copy import copy, deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
for path in (ROOT_DIR, ROOT_DIR / "model", ROOT_DIR / "lfcore"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from algorithm_parameters import (
    DEFAULT_SE_PARAMETER_FILE,
    StateEstimationParameters,
    load_se_parameters,
)
from paths import measurement_file, model_file
from efile_read import _read_efile_rows
from model.multi_energy_model import (
    MultiEnergyContext,
    attach_multi_energy_context,
    build_multi_energy_context_from_rows,
)
from model.ppc_topology import (
    build_ac_ppc_with_topology_from_efile_rows,
    build_dc_ppc_with_topology_from_efile_rows,
    build_hybrid_ppc_with_topology_from_efile_rows,
)
from model.meas_array_model import (
    build_meas_ppc_from_e_file,
    copy_meas_ppc,
    measurement_list_from_meas_ppc,
)
from model.meas_type import (
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACBreakConstraint,
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_ACACConverter,
    DEVICE_TYPE_ACPowerBalance,
    DEVICE_TYPE_ACSwitch,
    DEVICE_TYPE_ACSwitchConstraint,
    DEVICE_TYPE_ACTransformer,
    DEVICE_TYPE_ACThreeWindingTransformer,
    DEVICE_TYPE_ACZeroBranch,
    DEVICE_TYPE_ACZeroBranchConstraint,
    DEVICE_TYPE_DCBreak,
    DEVICE_TYPE_DCBreakConstraint,
    DEVICE_TYPE_DCBranch,
    DEVICE_TYPE_DCDCConverter,
    DEVICE_TYPE_DCACConverter,
    DEVICE_TYPE_DCGenerator,
    DEVICE_TYPE_DCLoad,
    DEVICE_TYPE_DCNode,
    DEVICE_TYPE_DCPowerBalance,
    DEVICE_TYPE_DCSwitch,
    DEVICE_TYPE_DCSwitchConstraint,
    DEVICE_TYPE_DCZeroBranch,
    DEVICE_TYPE_DCZeroBranchConstraint,
    MEAS_TYPE_I_AC,
    MEAS_TYPE_I_DC,
    MEAS_TYPE_P_AC,
    MEAS_TYPE_P_DC,
    MEAS_TYPE_P_LOSS_BALANCE,
    MEAS_TYPE_Q_AC,
    MEAS_TYPE_V_AC,
    MEAS_TYPE_V_DC,
)
from model.meas_model import (
    BadDataItem,
    EstimateResult,
    Measurement,
    MeasurementTable,
    ObservabilityResult,
    TableBackedMeasurementList,
)
from secore.ac_se import (
    ACStateEstimator,
    _build_ac_se_ppc_namespace,
)
from secore.dc_se import DCStateEstimator, _build_dc_se_ppc_namespace
from secore.se_array_plan import take_measurement_view
from secore.se_electric_base import print_bad_data as _print_bad_data, print_observability
from secore.state_metadata import StateMeta


DEFAULT_CASE = model_file("hybrid", "qinling.e")
DEFAULT_MEAS = measurement_file("hybrid", "qinling.meas")


from secore.hybrid_electric_se import (
    HybridElectricEstimatorMixin,
    _SELightweightHybridNetwork,
    _build_hybrid_se_network_from_ppc,
    _build_se_network_from_fluid_only,
    _detect_se_rows_kind,
    _empty_se_side,
    _measurement_table_from_measurements,
    _side_has_alive_nodes,
)
from secore.multi_energy_se import (
    MultiEnergyEstimatorMixin,
    MultiEnergySEResult,
    _MultiEnergySECouplingPlan,
)

class HybridStateEstimator(MultiEnergyEstimatorMixin, HybridElectricEstimatorMixin):
    """AC/DC and fluid-network state-estimation orchestrator.

    AC and DC device rows are normalized, evaluated and differentiated by
    ACStateEstimator/DCStateEstimator.  This class owns only measurement
    partitioning, global WLS assembly and converter-side rows. Heat, gas,
    hydrogen and steam measurements are partitioned by device ownership and
    delegated to their specialized sparse WLS estimators.

    For a coupled hybrid network, the side estimators are measurement-model
    providers only: they do not run independent WLS iterations.  All AC, DC
    and converter states are assembled into one state vector, one sparse H,
    and one global normal equation solved jointly in each iteration.
    Multi-energy coupling rows remain in this layer for endpoint validation
    and aggregate result reporting.
    """
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _defer_prepare_finalize_pending = False
    _direct_delegate_fast_path = False
    _measurements_normalized = False
    _missing_device_pos_warning_keys = None
    _prepare_measurements = None
    _prepare_network = None
    _prepared = False
    _raw_input_max_idx = 0
    _source_measurement_table = None

    _MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE = {
        DEVICE_TYPE_ACNode: "ac",
        DEVICE_TYPE_ACBranch: "ac",
        DEVICE_TYPE_ACTransformer: "ac",
        DEVICE_TYPE_ACThreeWindingTransformer: "ac",
        DEVICE_TYPE_ACBreak: "ac",
        DEVICE_TYPE_ACSwitch: "ac",
        DEVICE_TYPE_ACZeroBranch: "ac",
        DEVICE_TYPE_ACGenerator: "ac",
        DEVICE_TYPE_ACLoad: "ac",
        DEVICE_TYPE_ACPowerBalance: "ac",
        DEVICE_TYPE_ACZeroBranchConstraint: "ac",
        DEVICE_TYPE_ACSwitchConstraint: "ac",
        DEVICE_TYPE_ACBreakConstraint: "ac",
        DEVICE_TYPE_ACACConverter: "ac",
        DEVICE_TYPE_DCNode: "dc",
        DEVICE_TYPE_DCBranch: "dc",
        DEVICE_TYPE_DCBreak: "dc",
        DEVICE_TYPE_DCSwitch: "dc",
        DEVICE_TYPE_DCZeroBranch: "dc",
        DEVICE_TYPE_DCZeroBranchConstraint: "dc",
        DEVICE_TYPE_DCSwitchConstraint: "dc",
        DEVICE_TYPE_DCBreakConstraint: "dc",
        DEVICE_TYPE_DCGenerator: "dc",
        DEVICE_TYPE_DCLoad: "dc",
        DEVICE_TYPE_DCDCConverter: "dc",
        DEVICE_TYPE_DCPowerBalance: "dc",
        DEVICE_TYPE_DCACConverter: "hybrid",
    }
    _DCAC_MEASUREMENT_CODE = {
        MEAS_TYPE_P_DC: 1,
        MEAS_TYPE_P_AC: 2,
        MEAS_TYPE_Q_AC: 3,
        MEAS_TYPE_V_DC: 4,
        MEAS_TYPE_I_DC: 5,
        MEAS_TYPE_V_AC: 6,
        MEAS_TYPE_I_AC: 7,
        MEAS_TYPE_P_LOSS_BALANCE: 8,
    }
    _SUB_MEASUREMENT_SUMMARY_ATTRS = (
        "_active_device_key_cache",
        "_active_measurement_key_cache",
        "_max_measurement_idx",
        "_node_voltage_measurement_cache",
        "_real_voltage_observation_node_cache",
        "_real_power_measurement_seed_cache",
        "_has_valid_angle_measurements",
    )

    @dataclass(frozen=True)
    class _MeasurementSideBlock:
        rows: np.ndarray
        measurements: Sequence[Measurement]
        plan_tables: Optional[object] = None

    @dataclass(frozen=True)
    class _SubEstimatorMeasurementContext:
        measurements: Sequence[Measurement]
        summary_attrs: Optional[Dict[str, object]]

    @dataclass(frozen=True)
    class _HybridCodeBucket:
        """Pre-sliced state/jacobian info for a single (device-type, measurement-code) pair.

        Built once at plan construction; consumed every iteration by
        `_evaluate_hybrid_measurements` and `_append_hybrid_jacobian_plan` so they
        avoid per-iteration `codes == k` masks, column-validity filtering and
        default-template copies.
        """
        rows: np.ndarray         # int32, global measurement rows
        hx_p: np.ndarray         # int32, primary hybrid_x index (e.g. 3*pos for DCAC P_DC)
        hx_q: np.ndarray         # int32, secondary hybrid_x index (used by hypot codes)
        jcol_p: np.ndarray       # int32, jacobian col for the primary power state
        jcol_q: np.ndarray       # int32, jacobian col for the secondary power state
        v_default: np.ndarray    # float64, len == rows.size, default voltage per row
        v_use_x: np.ndarray      # bool,    len == rows.size, True where voltage comes from x
        v_x_index: np.ndarray    # int32,   filtered (len == v_use_x.sum()), index into x
        v_jcol: np.ndarray       # int32,   len == rows.size, voltage jacobian col (only valid where v_use_x)
        v_any_x: bool            # True iff v_use_x has any True entries
        rows_v: np.ndarray = field(init=False)
        v_jcol_v: np.ndarray = field(init=False)

        def __post_init__(self) -> None:
            def _ro(a: np.ndarray) -> np.ndarray:
                if a.flags.writeable:
                    if not (a.base is None or a.flags.owndata):
                        a = a.copy()
                    a.flags.writeable = False
                return a

            rows_ro = _ro(self.rows)
            v_jcol_ro = _ro(self.v_jcol)
            object.__setattr__(self, "rows", rows_ro)
            object.__setattr__(self, "jcol_p", _ro(self.jcol_p))
            object.__setattr__(self, "jcol_q", _ro(self.jcol_q))
            object.__setattr__(self, "v_jcol", v_jcol_ro)
            if self.v_any_x:
                object.__setattr__(self, "rows_v", _ro(rows_ro[self.v_use_x]))
                object.__setattr__(self, "v_jcol_v", _ro(v_jcol_ro[self.v_use_x]))
            else:
                empty_i32 = np.array([], dtype=np.int32)
                empty_i32.flags.writeable = False
                object.__setattr__(self, "rows_v", empty_i32)
                object.__setattr__(self, "v_jcol_v", empty_i32)

    @dataclass(frozen=True)
    class _HybridLossBucket:
        rows: np.ndarray
        hx_p_dc: np.ndarray
        hx_p_ac: np.ndarray
        hx_q_ac: np.ndarray
        jcol_p_dc: np.ndarray
        jcol_p_ac: np.ndarray
        jcol_q_ac: np.ndarray
        r1: np.ndarray
        r2: np.ndarray
        dc_v_default: np.ndarray
        dc_v_use_x: np.ndarray
        dc_v_x_index: np.ndarray
        dc_v_jcol: np.ndarray
        dc_v_any_x: bool
        ac_v_default: np.ndarray
        ac_v_use_x: np.ndarray
        ac_v_x_index: np.ndarray
        ac_v_jcol: np.ndarray
        ac_v_any_x: bool
        rows_dc: np.ndarray = field(init=False)
        dc_v_jcol_v: np.ndarray = field(init=False)
        rows_ac: np.ndarray = field(init=False)
        ac_v_jcol_v: np.ndarray = field(init=False)

        def __post_init__(self) -> None:
            def _ro(a: np.ndarray) -> np.ndarray:
                if a.flags.writeable:
                    if not (a.base is None or a.flags.owndata):
                        a = a.copy()
                    a.flags.writeable = False
                return a

            rows_ro = _ro(self.rows)
            dc_jc_ro = _ro(self.dc_v_jcol)
            ac_jc_ro = _ro(self.ac_v_jcol)
            object.__setattr__(self, "rows", rows_ro)
            object.__setattr__(self, "jcol_p_dc", _ro(self.jcol_p_dc))
            object.__setattr__(self, "jcol_p_ac", _ro(self.jcol_p_ac))
            object.__setattr__(self, "jcol_q_ac", _ro(self.jcol_q_ac))
            object.__setattr__(self, "dc_v_jcol", dc_jc_ro)
            object.__setattr__(self, "ac_v_jcol", ac_jc_ro)
            empty_i32 = np.array([], dtype=np.int32)
            empty_i32.flags.writeable = False
            if self.dc_v_any_x:
                object.__setattr__(self, "rows_dc", _ro(rows_ro[self.dc_v_use_x]))
                object.__setattr__(self, "dc_v_jcol_v", _ro(dc_jc_ro[self.dc_v_use_x]))
            else:
                object.__setattr__(self, "rows_dc", empty_i32)
                object.__setattr__(self, "dc_v_jcol_v", empty_i32)
            if self.ac_v_any_x:
                object.__setattr__(self, "rows_ac", _ro(rows_ro[self.ac_v_use_x]))
                object.__setattr__(self, "ac_v_jcol_v", _ro(ac_jc_ro[self.ac_v_use_x]))
            else:
                object.__setattr__(self, "rows_ac", empty_i32)
                object.__setattr__(self, "ac_v_jcol_v", empty_i32)

    @dataclass(frozen=True)
    class _HybridMeasurementPlan:
        dcac_rows: np.ndarray
        dcac_codes: np.ndarray
        dcac_pos: np.ndarray
        dcac_dc_v_col: np.ndarray
        dcac_ac_v_col: np.ndarray
        dcac_dc_v_default: np.ndarray
        dcac_ac_v_default: np.ndarray
        # Per-code buckets (indexed by 1-based measurement code).
        # DCAC: 1=P_DC 2=P_AC 3=Q_AC 4=V_DC 5=I_DC 6=V_AC 7=I_AC 8=P_LOSS_BALANCE
        dcac_p_dc: "HybridStateEstimator._HybridCodeBucket"
        dcac_p_ac: "HybridStateEstimator._HybridCodeBucket"
        dcac_q_ac: "HybridStateEstimator._HybridCodeBucket"
        dcac_v_dc: "HybridStateEstimator._HybridCodeBucket"
        dcac_i_dc: "HybridStateEstimator._HybridCodeBucket"
        dcac_v_ac: "HybridStateEstimator._HybridCodeBucket"
        dcac_i_ac: "HybridStateEstimator._HybridCodeBucket"
        dcac_loss: "HybridStateEstimator._HybridLossBucket"
        # 换流器耦合零注入母线精确 KCL 叠加桶（AC P/Q 功率平衡与 DC 电流平衡）
        coupled_ac_p_bal: Optional["HybridStateEstimator._HybridCodeBucket"] = None
        coupled_ac_q_bal: Optional["HybridStateEstimator._HybridCodeBucket"] = None
        coupled_dc_i_bal: Optional["HybridStateEstimator._HybridCodeBucket"] = None

    @dataclass(frozen=True)
    class _HybridSeedMeasurementPlan:
        measurement_row: np.ndarray
        state_col: np.ndarray

    @dataclass(frozen=True)
    class _HybridConverterMeasurementSpec:
        device_type: str
        device_name: str
        meas_type: str
        value: float
        device_type_code: int = 0
        device_pos: int = -1
        meas_type_code: int = 0

    @dataclass(frozen=True)
    class _MeasurementActivitySummary:
        max_idx: int
        measured_devices: set
        active_keys: set

    _ACTIVE_KEY_MEAS_BITS = 16
    _ACTIVE_KEY_POS_BITS = 32

    @staticmethod
    def _packed_measurement_key(device_type_code: int, device_pos: int, meas_type_code: int) -> int:
        if int(device_type_code) <= 0 or int(device_pos) < 0 or int(meas_type_code) <= 0:
            return -1
        return (
            (int(device_type_code) << (HybridStateEstimator._ACTIVE_KEY_POS_BITS + HybridStateEstimator._ACTIVE_KEY_MEAS_BITS))
            | (int(device_pos) << HybridStateEstimator._ACTIVE_KEY_MEAS_BITS)
            | int(meas_type_code)
        )

    @staticmethod
    def _packed_device_key_array(device_type_code: np.ndarray, device_pos: np.ndarray) -> np.ndarray:
        type_values = np.asarray(device_type_code, dtype=np.int64)
        pos_values = np.asarray(device_pos, dtype=np.int64)
        return (type_values << HybridStateEstimator._ACTIVE_KEY_POS_BITS) | pos_values

    @staticmethod
    def _packed_measurement_key_array(
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
    ) -> np.ndarray:
        type_values = np.asarray(device_type_code, dtype=np.int64)
        pos_values = np.asarray(device_pos, dtype=np.int64)
        meas_values = np.asarray(meas_type_code, dtype=np.int64)
        return (
            (type_values << (HybridStateEstimator._ACTIVE_KEY_POS_BITS + HybridStateEstimator._ACTIVE_KEY_MEAS_BITS))
            | (pos_values << HybridStateEstimator._ACTIVE_KEY_MEAS_BITS)
            | meas_values
        )

    def _warn_missing_device_pos(
        self,
        context: str,
        device_type_code: int,
        device_name: object = "",
        meas_type_code: int = 0,
    ) -> None:
        key = (str(context), int(device_type_code), int(meas_type_code))
        seen = self._missing_device_pos_warning_keys
        if seen is None:
            seen = set()
            self._missing_device_pos_warning_keys = seen
        if key in seen:
            return
        seen.add(key)
        warnings.warn(
            "Hybrid SE measurement row missing device_pos; string/name-id fallback is disabled "
            f"(context={context}, device_type_code={int(device_type_code)}, "
            f"device_name={device_name}, meas_type_code={int(meas_type_code)}).",
            RuntimeWarning,
            stacklevel=2,
        )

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
        self.voltage_min = float(self.params.voltage_min)
        self.voltage_max = float(self.params.voltage_max)
        self.angle_min_deg = float(self.params.angle_min_deg)
        self.angle_max_deg = float(self.params.angle_max_deg)
        self.angle_min_rad = float(np.deg2rad(self.angle_min_deg))
        self.angle_max_rad = float(np.deg2rad(self.angle_max_deg))
        self.min_current_voltage = self.params.min_current_voltage
        solver_name = str(power_flow_linear_solver).strip().lower() if power_flow_linear_solver is not None else ""
        self.power_flow_linear_solver = solver_name or None

        self._prepared = False
        self._prepare_network = network
        self._prepare_measurements = measurements
        self._prepare_active_measurements = bool(prepare_active_measurements)
        self._prepare_defer_finalize = bool(defer_prepare_finalize)
        self.observability_result = None
        self.estimate_result = None
        self.converged = False
        self.iterations = 0
        self.removed_bad_data: List[BadDataItem] = []
        self.bad_items: List[BadDataItem] = []
        self.normalized_residual = np.array([], dtype=np.float64)
        self.se_result = None
        self._last_bad_data_cache = None
        self._real_voltage_seed_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._hybrid_seed_measurement_plan_cache: Dict[
            Tuple[int, int], HybridStateEstimator._HybridSeedMeasurementPlan
        ] = {}
        self.power_flow_state = np.array([], dtype=np.float64)
        self.flat_state = np.array([], dtype=np.float64)
        self._initial_state_cache_ready = False
        self.multi_energy = MultiEnergyContext()
        self._fluid_only = False
        self.fluid_estimators: Dict[str, object] = {}
        self.fluid_se_rc: Dict[str, int] = {}
        self.fluid_se_errors: Dict[str, str] = {}
        self.multi_energy_result = MultiEnergySEResult()
        self.multi_energy_se_coupling_plans: List[_MultiEnergySECouplingPlan] = []
        self.multi_energy_estimate_result: Optional[EstimateResult] = None
        self.multi_energy_observability_result: Optional[ObservabilityResult] = None
        self._multi_energy_se_layout_ready = False
        self._state_labels_cache: Sequence[str] = []
        self._state_meta_cache: Sequence[StateMeta] = []
        self._last_estimate_cholmod_factor = None
        self._compatibility_device_views_ready = False
        if auto_prepare:
            self.prepare()

    _COMPAT_VIEW_ATTRS = frozenset(
        {
            "ac_nodes",
            "dc_nodes",
            "ac_node_by_name",
            "ac_node_by_idx",
            "dc_node_by_name",
            "dc_node_by_idx",
            "ac_branches",
            "ac_transformers",
            "ac_zero_branches",
            "ac_breakers",
            "ac_generators",
            "ac_loads",
            "dc_branches",
            "dc_zero_branches",
            "dc_breakers",
            "dc_generators",
            "dc_loads",
            "ac_reference_nodes",
            "dc_reference_nodes",
            "ac_branch_by_name",
            "ac_zero_branch_by_name",
            "ac_generator_by_name",
            "ac_load_by_name",
            "dc_zero_branch_by_name",
            "dc_generator_by_name",
            "dc_load_by_name",
            "dcac_by_name",
        }
    )

    def __getattr__(self, name: str):
        # 兼容视图属性改为按需懒加载，避免在 prepare() 阶段无谓构造全网 SimpleNamespace 对象
        if name in self._COMPAT_VIEW_ATTRS:
            self._install_compatibility_device_views()
            return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def state_labels(self):
        return getattr(self, "_state_labels_cache", [])

    @state_labels.setter
    def state_labels(self, value) -> None:
        self._state_labels_cache = value

    @property
    def state_meta(self):
        return getattr(self, "_state_meta_cache", [])

    @state_meta.setter
    def state_meta(self, value) -> None:
        self._state_meta_cache = value

    def prepare(
        self,
        *,
        network: Optional[object] = None,
        measurements: Optional[object] = None,
        prepare_active_measurements: Optional[bool] = None,
        defer_prepare_finalize: Optional[bool] = None,
    ) -> "HybridStateEstimator":
        """Prepare arrays using the same staged options as AC/DC estimators.

        ``defer_prepare_finalize`` stops before state layout; finish that stage
        with ``finalize_prepare``. ``prepare_active_measurements=False`` builds
        the state layout but leaves the active measurement runtime empty.
        """
        if (
            self._prepared
            and network is None
            and measurements is None
            and prepare_active_measurements is None
            and defer_prepare_finalize is None
        ):
            return self
        if self._prepared:
            # Explicit overrides rebuild into a fresh instance. Publish only a
            # fully prepared replacement, so old topology/measurement plans do
            # not survive a changed input (or an unsuccessful preparation).
            replacement = type(self)(
                e_file=self.e_file, meas_file=self.meas_file, parameters=self.params,
                profile=self.profile_enabled, auto_prepare=False,
                matrix_dump_dir=self.matrix_dump_dir,
                power_flow_linear_solver=self.power_flow_linear_solver,
                network=network if network is not None else self._prepare_network,
                measurements=measurements if measurements is not None else self._prepare_measurements,
                prepare_active_measurements=(self._prepare_active_measurements if prepare_active_measurements is None
                                             else prepare_active_measurements),
                defer_prepare_finalize=(self._prepare_defer_finalize if defer_prepare_finalize is None
                                        else defer_prepare_finalize),
            )
            replacement.prepare()
            self.__dict__.clear()
            self.__dict__.update(replacement.__dict__)
            return self
        if network is not None:
            self._prepare_network = network
        if measurements is not None:
            self._prepare_measurements = measurements
        if prepare_active_measurements is not None:
            self._prepare_active_measurements = bool(prepare_active_measurements)
        if defer_prepare_finalize is not None:
            self._prepare_defer_finalize = bool(defer_prepare_finalize)
        result = self._prepare_electric()
        if self._prepared and self._prepare_active_measurements:
            stage_start = time.perf_counter()
            self._prepare_fluid_estimators()
            self._record_profile_time("init.prepare_fluid_estimators", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            self._prepare_multi_energy_se_layout()
            self._record_profile_time("init.multi_energy_se_layout", time.perf_counter() - stage_start)
        return result

    def _prepare_measurement_source(self):
        """Return a private, table-backed measurement source for preparation."""
        source = self._prepare_measurements
        if source is None:
            meas_ppc = build_meas_ppc_from_e_file(
                self.meas_file,
                include_strings=False,
                include_matrix=False,
            )
            return meas_ppc, measurement_list_from_meas_ppc(meas_ppc)
        if isinstance(source, dict):
            meas_ppc = copy_meas_ppc(source)
            return meas_ppc, measurement_list_from_meas_ppc(meas_ppc)
        if isinstance(source, MeasurementTable):
            table = source
        else:
            # 统一通过 measurement_table_from_measurements 合并 TableBackedMeasurementList 的内存修改、尾部追加及切片视图
            from model.meas_model import measurement_table_from_measurements
            table = measurement_table_from_measurements(source)
        from model.meas_array_model import build_meas_ppc_from_table

        table_copy = deepcopy(table)
        is_norm = bool(getattr(source, "normalized", getattr(table, "normalized", False)))
        meas_ppc = build_meas_ppc_from_table(
            table_copy,
            source=str(getattr(self, "meas_file", "") or ""),
            normalized=is_norm,
        )
        measurements = TableBackedMeasurementList(
            table_copy,
            normalized=is_norm,
        )
        return meas_ppc, measurements

    @staticmethod
    def _snapshot_measurement_table(table: MeasurementTable) -> MeasurementTable:
        """Copy only runtime-mutated columns for the fluid-side source.

        Electric preparation changes validity, weights, values and status
        codes.  The topology/name/code arrays are immutable during prepare and
        can be shared, avoiding a second full object/string-array copy while
        keeping the fluid source isolated from electric-side mutations.
        """
        snapshot = copy(table)
        for field_name in (
            "weight",
            "valid",
            "value",
            "status_code",
            "device_pos",
            "device_type_code",
            "prefilter_reason",
            "device_names",
        ):
            values = getattr(table, field_name, None)
            if values is not None:
                setattr(snapshot, field_name, np.asarray(values).copy())
        return snapshot

    def _prepare_electric(self) -> "HybridStateEstimator":
        if self._prepared:
            return self
        profile_start = time.perf_counter()
        stage_start = time.perf_counter()
        supplied_network = self._prepare_network
        if supplied_network is not None:
            self.network = supplied_network
            supplied_me_ctx = None
            if isinstance(supplied_network, dict):
                if supplied_network.get('format') != 'hybrid_ppc_v1':
                    raise TypeError('Hybrid SE network dictionary must be a hybrid PPC')
                supplied_me_ctx = supplied_network.get("multi_energy")
                ppc_copy = deepcopy(supplied_network)
                if supplied_me_ctx is not None and ppc_copy.get("multi_energy") is None:
                    ppc_copy["multi_energy"] = supplied_me_ctx
                self.network = _build_hybrid_se_network_from_ppc(ppc_copy)
            if not hasattr(self.network, 'ac') or not hasattr(self.network, 'dc'):
                raise TypeError('Hybrid SE network must expose AC and DC sides')
            has_ac = _side_has_alive_nodes(getattr(self.network, "ac", None))
            has_dc = _side_has_alive_nodes(getattr(self.network, "dc", None))
            has_coupling = bool(getattr(self.network, "dcac_converters", None))
            if not has_ac and not has_dc and not has_coupling:
                self._fluid_only = True
                rows_kind = "fluid"
            elif (has_ac and has_dc) or has_coupling:
                rows_kind = "hybrid"
            elif has_ac:
                rows_kind = "ac"
            else:
                rows_kind = "dc"
            net_me_ctx = getattr(self.network, "multi_energy", None)
            self.multi_energy = (
                net_me_ctx
                if net_me_ctx is not None
                else (supplied_me_ctx if supplied_me_ctx is not None else MultiEnergyContext())
            )
        else:
            efile_rows = _read_efile_rows(self.e_file)
            self.multi_energy = build_multi_energy_context_from_rows(
                efile_rows,
                source=self.e_file,
            )
            rows_kind = _detect_se_rows_kind(efile_rows)
            if rows_kind == "ac":
                ac_ppc = build_ac_ppc_with_topology_from_efile_rows(self.e_file, efile_rows)
                base = ac_ppc["base"]
                self.network = _SELightweightHybridNetwork(
                    _se_lightweight=True,
                    ac=_build_ac_se_ppc_namespace(ac_ppc, self.e_file),
                    dc=_empty_se_side(base),
                    dcac_converters=[],
                    hybrid_islands=[],
                    ppc={"format": "hybrid_ppc_v1", "source": str(Path(self.e_file).resolve()), "base": base, "ac": ac_ppc, "dc": None},
                    _ac_ppc=ac_ppc,
                    _dc_ppc=None,
                )
            elif rows_kind == "dc":
                dc_ppc = build_dc_ppc_with_topology_from_efile_rows(self.e_file, efile_rows)
                base = dc_ppc["base"]
                self.network = _SELightweightHybridNetwork(
                    _se_lightweight=True,
                    ac=_empty_se_side(base),
                    dc=_build_dc_se_ppc_namespace(dc_ppc),
                    dcac_converters=[],
                    hybrid_islands=[],
                    ppc={"format": "hybrid_ppc_v1", "source": str(Path(self.e_file).resolve()), "base": base, "ac": None, "dc": dc_ppc},
                    _ac_ppc=None,
                    _dc_ppc=dc_ppc,
                )
            elif rows_kind == "fluid":
                self.network = _build_se_network_from_fluid_only(self.e_file)
                self._fluid_only = True
            else:
                self.network = _build_hybrid_se_network_from_ppc(
                    build_hybrid_ppc_with_topology_from_efile_rows(self.e_file, efile_rows)
                )
        attach_multi_energy_context(self.network, self.multi_energy)
        if rows_kind in ("ac", "dc"):
            net_ppc = getattr(self.network, "ppc", None)
            base = net_ppc.get("base") if isinstance(net_ppc, dict) else None
            if isinstance(base, dict):
                self.network.p_base = float(base["p_base"])
                self.network.u_scale = float(base["u_scale"])
                self.network.p_scale = float(base["p_scale"])
                self.network.i_scale = float(base["i_scale"])
                self.network.p_base_kW = float(base["p_base_kW"])
        self._record_profile_time("init.load_network", time.perf_counter() - stage_start)
        self.p_base = float(getattr(self.network, "p_base", 1.0))
        self.p_base_kW = float(getattr(self.network, "p_base_kW", self.p_base))
        self.u_scale = float(getattr(self.network, "u_scale", 1.0))
        self.p_scale = float(getattr(self.network, "p_scale", 1.0))
        self.i_scale = float(getattr(self.network, "i_scale", 1.0))
        # Keep the original table-backed measurement source available for
        # fluid estimators.  It is owned by this estimator and lets pure-fluid
        # and coupled cases share one parse without depending on the later
        # active/pseudo-measurement table.
        if not hasattr(self, "measurements"):
            stage_start = time.perf_counter()
            self.meas_ppc, self.measurements = self._prepare_measurement_source()
            # Keep an estimator-private snapshot.  Electric-side preparation
            # mutates ``self.measurements.table`` (status/value/active rows),
            # while fluid preparation must see the original measurement
            # validity and names.  The snapshot removes the old second file
            # parse without allowing those mutations to leak across domains.
            self._source_measurement_table = self._snapshot_measurement_table(self.measurements.table)
            self._record_profile_time("init.load_measurements", time.perf_counter() - stage_start)
        else:
            source_table = getattr(self.measurements, "table", None)
            self._source_measurement_table = (
                None if source_table is None else self._snapshot_measurement_table(source_table)
            )
        if self._fluid_only:
            self._ac_sub_estimator = None
            self._dc_sub_estimator = None
            self._delegate_estimator = None
            max_raw_fl = 0
            for cand_tbl_fl in (
                self._source_measurement_table,
                getattr(getattr(self, "measurements", None), "table", None),
            ):
                if cand_tbl_fl is not None and getattr(cand_tbl_fl, "idx", None) is not None and int(np.asarray(cand_tbl_fl.idx).size) > 0:
                    max_raw_fl = max(max_raw_fl, int(np.max(cand_tbl_fl.idx)))
            self._raw_input_max_idx = max_raw_fl
            if not hasattr(self, "dcac_converters"):
                self.dcac_converters = ()
            self._prepared = not self._prepare_defer_finalize
            self._defer_prepare_finalize_pending = self._prepare_defer_finalize
            self._record_profile_time("init.total", time.perf_counter() - profile_start)
            return self
        if rows_kind in ("ac", "dc"):
            return self._prepare_uncoupled_direct_delegate(rows_kind, profile_start)
        self._sub_measurement_sources_by_side = None
        self._sub_measurement_source_rows_by_side = None
        self._sub_measurement_summary_attrs_by_side = {}
        self._sub_measurement_global_summary_attrs = None
        self._sub_measurements_converted_by_side = {"ac": False, "dc": False}
        self._measurements_normalized = bool(getattr(self.measurements, "normalized", False))

        self._sub_estimators_enabled = False
        self._delegate_estimator = None
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        stage_start = time.perf_counter()
        self._ac_sub_estimator = self._build_ac_sub_estimator()
        self._dc_sub_estimator = self._build_dc_sub_estimator()
        self._record_profile_time("init.prepare_sub_estimators", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        # Compatibility object views are only needed after the unified state
        # layout is known. Avoid constructing the large legacy object lists
        # before that point; _finish_state_layout_arrays() installs them once.
        self._build_device_maps(install_views=False)
        self._record_profile_time("init.device_maps", time.perf_counter() - stage_start)
        self._populate_measurement_device_pos_from_sub_estimators(force=True)

        if self._prepare_defer_finalize:
            self._defer_prepare_finalize_pending = True
            self._record_profile_time('init.total', time.perf_counter() - profile_start)
            return self
        if self._try_delegate_uncoupled_single_side():
            self._prepared = True
            self._record_profile_time("init.total", time.perf_counter() - profile_start)
            return self
        return self._finalize_electric_prepare(profile_start)

    def finalize_prepare(
        self, *, prepare_active_measurements: bool = True,
        measurements_already_normalized: bool = False,
    ) -> "HybridStateEstimator":
        """Complete a deferred preparation without reading network files again."""
        if self._prepared and not self._defer_prepare_finalize_pending:
            if (not bool(getattr(self, "_prepare_active_measurements", False))) and bool(prepare_active_measurements):
                # 此前以 prepare_active_measurements=False 完成构造，如今补全电侧活跃量测与流体/多能估计器布局
                self._prepare_active_measurements = True
                if measurements_already_normalized and not self._fluid_only:
                    self.measurements.normalized = True
                    _hyb_tbl_n2 = getattr(self.measurements, "table", None)
                    if _hyb_tbl_n2 is not None:
                        setattr(_hyb_tbl_n2, "normalized", True)
                    self._measurements_normalized = True
                    if isinstance(self.meas_ppc, dict):
                        self.meas_ppc["normalized"] = True
                if not self._fluid_only:
                    if self._direct_delegate_fast_path:
                        side = self._direct_delegate_side
                        delegate = self._ac_sub_estimator if side == "ac" else self._dc_sub_estimator
                        delegate.finalize_prepare(
                            prepare_active_measurements=True,
                            measurements_already_normalized=bool(
                                measurements_already_normalized or self._measurements_normalized
                            ),
                        )
                        self._adopt_delegate(delegate, side)
                        self._build_device_maps(install_views=False)
                        self.meas_ppc = getattr(delegate, "meas_ppc", self.meas_ppc)
                        _del_raw_max = int(getattr(delegate, "_raw_input_max_idx", 0) or 0)
                        if _del_raw_max > int(self._raw_input_max_idx or 0):
                            self._raw_input_max_idx = _del_raw_max
                    else:
                        if not self._try_delegate_uncoupled_single_side():
                            self._finalize_electric_prepare(time.perf_counter())
                stage_start = time.perf_counter()
                self._prepare_fluid_estimators()
                self._record_profile_time("init.prepare_fluid_estimators", time.perf_counter() - stage_start)
                stage_start = time.perf_counter()
                self._prepare_multi_energy_se_layout()
                self._record_profile_time("init.multi_energy_se_layout", time.perf_counter() - stage_start)
            return self
        self._prepare_active_measurements = bool(prepare_active_measurements)
        self._prepare_defer_finalize = False
        if not hasattr(self, 'network'):
            return self.prepare()
        if measurements_already_normalized and not self._fluid_only:
            self.measurements.normalized = True
            _hyb_tbl_n = getattr(self.measurements, "table", None)
            if _hyb_tbl_n is not None:
                setattr(_hyb_tbl_n, "normalized", True)
            self._measurements_normalized = True
            if isinstance(self.meas_ppc, dict):
                self.meas_ppc['normalized'] = True
        if self._direct_delegate_fast_path:
            side = self._direct_delegate_side
            delegate = self._ac_sub_estimator if side == 'ac' else self._dc_sub_estimator
            delegate.finalize_prepare(
                prepare_active_measurements=prepare_active_measurements,
                measurements_already_normalized=measurements_already_normalized,
            )
            self._adopt_delegate(delegate, side)
            self._build_device_maps(install_views=False)
            self.meas_ppc = getattr(delegate, 'meas_ppc', self.meas_ppc)
            self._raw_input_max_idx = max(
                int(self._raw_input_max_idx),
                int(getattr(delegate, "_raw_input_max_idx", 0)),
                int(np.max(self._source_measurement_table.idx))
                if (
                    self._source_measurement_table is not None
                    and int(np.asarray(self._source_measurement_table.idx).size) > 0
                )
                else 0,
            )
            self._prepared = True
        elif not self._fluid_only:
            if self._try_delegate_uncoupled_single_side():
                self._prepared = True
            else:
                self._finalize_electric_prepare(time.perf_counter())
        else:
            self._prepared = True
        self._defer_prepare_finalize_pending = False
        if prepare_active_measurements:
            stage_start = time.perf_counter()
            self._prepare_fluid_estimators()
            self._record_profile_time("init.prepare_fluid_estimators", time.perf_counter() - stage_start)
            stage_start = time.perf_counter()
            self._prepare_multi_energy_se_layout()
            self._record_profile_time("init.multi_energy_se_layout", time.perf_counter() - stage_start)
        return self

    def _finalize_electric_prepare(self, profile_start: float) -> "HybridStateEstimator":
        stage_start = time.perf_counter()
        self._disable_unavailable_measurements()
        self._convert_measurements_to_pu()
        self._record_profile_time("init.convert_measurements_to_pu", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        self._finalize_sub_estimators_after_measurement_prepare()
        self._build_device_maps(install_views=False)
        self._populate_measurement_device_pos_from_sub_estimators(force=True)
        self._record_profile_time("init.finalize_sub_estimators", time.perf_counter() - stage_start)
        max_raw_hyb = 0
        for cand_tbl_h in (
            self._source_measurement_table,
            getattr(getattr(self, "measurements", None), "table", None),
        ):
            if cand_tbl_h is not None and getattr(cand_tbl_h, "idx", None) is not None and int(np.asarray(cand_tbl_h.idx).size) > 0:
                max_raw_hyb = max(max_raw_hyb, int(np.max(cand_tbl_h.idx)))
        self._raw_input_max_idx = max_raw_hyb
        stage_start = time.perf_counter()
        self.converter_pseudo_measurement_count = 0
        if self._prepare_active_measurements:
            conv_ps_added = self._add_pseudo_power_measurements()
            self.converter_pseudo_measurement_count = int(conv_ps_added or 0)
            self._populate_measurement_device_pos_from_sub_estimators()
        self._record_profile_time("init.add_pseudo_measurements", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        self._build_state_layout()
        self._record_profile_time("init.state_layout", time.perf_counter() - stage_start)
        self.calc = self._calc_adapter()
        self.targeted_observability_pseudo_count = 0
        if not self._prepare_active_measurements:
            source = self.measurements
            self.measurements = take_measurement_view(source, np.array([], dtype=np.int64))
            try:
                self._refresh_active_measurement_state_layout()
            finally:
                self.measurements = source
            self._prepared = True
            self._defer_prepare_finalize_pending = False
            self._record_profile_time('init.total', time.perf_counter() - profile_start)
            return self
        stage_start = time.perf_counter()
        self._refresh_active_measurement_state_layout()
        self._record_profile_time("init.refresh_active_measurements", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        fast_observability = self._fast_active_observability_certificate()
        if fast_observability is not None:
            self._initial_observability_cache = fast_observability
            self.required_pseudo_measurement_count = int(self.converter_pseudo_measurement_count)
        else:
            self.required_pseudo_measurement_count = int(self.converter_pseudo_measurement_count) + int(
                self._add_required_missing_pseudo_measurements()
            )
        self._record_profile_time("init.required_missing_pseudo", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        self.targeted_observability_pseudo_count = self._add_targeted_observability_pseudo_measurements()
        self._record_profile_time("init.targeted_observability_pseudo", time.perf_counter() - stage_start)
        self.ac_angle_reference_anchor_count = 0
        self._prepared = True
        self._defer_prepare_finalize_pending = False
        self._record_profile_time("init.total", time.perf_counter() - profile_start)
        return self

    def _prepare_uncoupled_direct_delegate(self, side: str, profile_start: float) -> "HybridStateEstimator":
        if not hasattr(self, "measurements") or self.measurements is None:
            stage_start = time.perf_counter()
            self.meas_ppc, self.measurements = self._prepare_measurement_source()
            self._record_profile_time("init.load_measurements", time.perf_counter() - stage_start)
        if isinstance(self.meas_ppc, dict):
            self.meas_ppc["_mutable_runtime_arrays"] = True
        self._sub_measurement_sources_by_side = None
        self._sub_measurement_source_rows_by_side = None
        self._sub_measurement_summary_attrs_by_side = {}
        self._sub_measurement_global_summary_attrs = None
        self._sub_measurements_converted_by_side = {"ac": False, "dc": False}
        self._measurements_normalized = bool(getattr(self.measurements, "normalized", False))
        self._sub_estimators_enabled = False
        self._delegate_estimator = None
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self.dcac_converters = []

        stage_start = time.perf_counter()
        self._direct_delegate_fast_path = True
        self._direct_delegate_side = side
        if side == "ac":
            self._dc_sub_estimator = None
            self._ac_sub_estimator = ACStateEstimator(
                e_file=self.e_file,
                meas_file=self.meas_file,
                tol=self.tol,
                max_iter=self.max_iter,
                diff_step=self.diff_step,
                flat_start=self.flat_start,
                parameters=self.params,
                network=self.network.ac,
                matrix_dump_dir=None if self.matrix_dump_dir is None else self.matrix_dump_dir / "ac",
                measurements=self.meas_ppc if isinstance(self.meas_ppc, dict) else self.measurements,
                prepare_active_measurements=self._prepare_active_measurements,
                defer_prepare_finalize=self._prepare_defer_finalize,
                profile=self.profile_enabled,
                auto_prepare=False,
                power_flow_linear_solver=self._sub_power_flow_linear_solver(),
            )
            self._ac_sub_estimator.prepare()
            delegate = self._ac_sub_estimator
        elif side == "dc":
            self._ac_sub_estimator = None
            self._dc_sub_estimator = DCStateEstimator(
                e_file=self.e_file,
                meas_file=self.meas_file,
                tol=self.tol,
                max_iter=self.max_iter,
                diff_step=self.diff_step,
                flat_start=self.flat_start,
                parameters=self.params,
                network=self.network.dc,
                matrix_dump_dir=None if self.matrix_dump_dir is None else self.matrix_dump_dir / "dc",
                measurements=self.meas_ppc if isinstance(self.meas_ppc, dict) else self.measurements,
                prepare_active_measurements=self._prepare_active_measurements,
                defer_prepare_finalize=self._prepare_defer_finalize,
                profile=self.profile_enabled,
                auto_prepare=False,
                power_flow_linear_solver=self._sub_power_flow_linear_solver(),
            )
            self._dc_sub_estimator.prepare()
            delegate = self._dc_sub_estimator
        else:
            raise ValueError(f"Unsupported direct delegate side: {side}")
        self._record_profile_time("init.prepare_sub_estimators", time.perf_counter() - stage_start)
        if self._prepare_defer_finalize:
            self._defer_prepare_finalize_pending = True
            self._record_profile_time('init.total', time.perf_counter() - profile_start)
            return self
        stage_start = time.perf_counter()
        self._build_device_maps(install_views=False)
        self._record_profile_time("init.device_maps", time.perf_counter() - stage_start)
        stage_start = time.perf_counter()
        self._adopt_delegate(delegate, side)
        self.meas_ppc = getattr(delegate, "meas_ppc", self.meas_ppc)
        max_raw_dir = int(getattr(delegate, "_raw_input_max_idx", 0))
        for cand_tbl_d in (
            self._source_measurement_table,
            getattr(getattr(self, "measurements", None), "table", None),
        ):
            if cand_tbl_d is not None and getattr(cand_tbl_d, "idx", None) is not None and int(np.asarray(cand_tbl_d.idx).size) > 0:
                max_raw_dir = max(max_raw_dir, int(np.max(cand_tbl_d.idx)))
        self._raw_input_max_idx = max_raw_dir
        self._record_profile_time("init.adopt_delegate", time.perf_counter() - stage_start)
        self._prepared = True
        self._record_profile_time("init.total", time.perf_counter() - profile_start)
        return self



def _print_observability(result: ObservabilityResult) -> None:
    print_observability(result, weak_limit=10)


def _profile_time_items(estimator: HybridStateEstimator) -> List[Tuple[str, float]]:
    items = list(getattr(estimator, "profile_times", {}).items())
    delegate = estimator._delegate()
    if delegate is not None:
        items.extend(
            (f"delegate.{name}", value)
            for name, value in getattr(delegate, "profile_times", {}).items()
        )
    else:
        for side, sub_estimator in (
            ("ac", getattr(estimator, "_ac_sub_estimator", None)),
            ("dc", getattr(estimator, "_dc_sub_estimator", None)),
        ):
            items.extend(
                (f"{side}.{name}", value)
                for name, value in getattr(sub_estimator, "profile_times", {}).items()
            )
    for side, sub_estimator in estimator.fluid_estimators.items():
        items.extend(
            (f"{side}.{name}", value)
            for name, value in getattr(sub_estimator, "profile_times", {}).items()
        )
    return sorted(items)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hybrid electric/heat/gas/hydrogen/steam weighted least-squares state estimation."
    )
    parser.add_argument("--case", default=str(DEFAULT_CASE), help="Hybrid network E file.")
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
    parser.add_argument("--flat-start", action="store_true", default=None, help="Use flat hybrid state.")
    parser.add_argument("--remove-bad-data", action="store_true", help="Iteratively remove the largest bad datum.")
    parser.add_argument("--print-state", action="store_true", help="Print estimated states.")
    parser.add_argument("--quiet", action="store_true", help="Suppress WLS iteration process output.")
    parser.add_argument("--profile", action="store_true", help="Print initialization profile timings.")
    parser.add_argument(
        "--result-mode",
        default=None,
        choices=("full", "summary", "array", "none"),
        help="SEResult payload mode: full, summary, array, or none.",
    )
    parser.add_argument(
        "--power-flow-linear-solver",
        default=None,
        help="Sparse solver used by AC/DC load-flow seeds. Default: umfpack for hybrid cases with DC/coupling.",
    )
    args = parser.parse_args(argv)

    estimator = HybridStateEstimator(
        e_file=Path(args.case),
        meas_file=Path(args.meas),
        tol=args.tol,
        max_iter=args.max_iter,
        diff_step=args.diff_step,
        flat_start=args.flat_start,
        parameter_file=Path(args.para),
        profile=args.profile,
        auto_prepare=False,
        power_flow_linear_solver=args.power_flow_linear_solver,
    )
    estimator.prepare()
    bad_threshold = estimator.params.bad_threshold if args.bad_threshold is None else args.bad_threshold
    estimator.run(
        result_mode=args.result_mode if args.result_mode is not None else "none",
        remove_bad_data=args.remove_bad_data,
        bad_threshold=bad_threshold,
        max_remove=args.max_remove,
        max_remove_per_round=args.max_remove_per_round,
        verbose=not args.quiet,
    )
    if estimator.observability_result is not None:
        _print_observability(estimator.observability_result)
    result = estimator.estimate_result
    removed = estimator.removed_bad_data
    if removed:
        print("Removed bad data:")
        for item in removed:
            print(f"  idx={item.measurement.idx} name={item.measurement.name} rn={item.normalized_residual:.3e}")
    bad_items = estimator.bad_items
    normalized = estimator.normalized_residual
    if result is not None:
        print(
            "State estimation: "
            f"converged={result.converged}, iterations={result.iterations}, "
            f"objective={result.objective:.6e}, max_dx={result.max_correction:.3e}, "
            f"residual_inf={result.residual_inf:.3e}"
        )
        _print_bad_data(bad_items, normalized, bad_threshold)
    if estimator.fluid_estimators:
        print("Fluid state estimation:")
        fluid_errs = getattr(estimator, "fluid_se_errors", {}) or {}
        for name, fluid_estimator in estimator.fluid_estimators.items():
            fluid_result = getattr(fluid_estimator, "result", None)
            if fluid_result is None:
                err_msg = fluid_errs.get(name, "no result")
                print(f"  {name}: error={err_msg}")
                continue
            obs_f = getattr(fluid_result, "observability", None)
            obs_str = (
                f"observable={obs_f.observable}, rank={obs_f.rank}/{obs_f.state_count}"
                if obs_f is not None
                else "observable=N/A"
            )
            print(
                f"  {name}: converged={fluid_result.converged}, "
                f"{obs_str}, "
                f"iterations={fluid_result.iterations}, residual={fluid_result.residual_inf:.6e}, "
                f"bad_data={len(getattr(fluid_estimator, 'bad_data', ()) or ())}"
            )
    if estimator.multi_energy_result.couplings:
        print("Multi-energy couplings:")
        for item in estimator.multi_energy_result.couplings:
            print(f"  {item.table_name}:{item.name}: status={item.status}")
    print(
        "Multi-energy result: "
        f"converged={estimator.multi_energy_result.converged}, "
        f"observable={estimator.multi_energy_result.observable}"
    )
    if args.print_state and result is not None:
        estimator.print_state(result.x)
    if args.profile:
        print("Profile:")
        for name, value in _profile_time_items(estimator):
            print(f"  {name}={value:.6f}s")
    return 0 if estimator.multi_energy_result.converged and estimator.multi_energy_result.observable else 1


if __name__ == "__main__":
    raise SystemExit(main())
