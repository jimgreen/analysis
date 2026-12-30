import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
LFCORE_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
for path in (ROOT_DIR, LFCORE_DIR, MODEL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from .ac_lf import (
        ACLFResult,
        AC_NODE_TYPE_PQ,
        ACPowerFlowCalc,
        ac_node_type_label,
        coo_matrix,
        csc_matrix,
        csr_matrix,
    )
except ImportError:  # pragma: no cover - direct script import path
    from ac_lf import (
        ACLFResult,
        AC_NODE_TYPE_PQ,
        ACPowerFlowCalc,
        ac_node_type_label,
        coo_matrix,
        csc_matrix,
        csr_matrix,
    )
from itertools import starmap
try:
    from lfcore.common import (
        DCACPortResult,
        LazyResultDict,
        invalidate_lf_solution,
        lf_input_signature,
        require_finite_lf_values,
        allocate_limited_residual,
        build_group_share_metadata as _build_group_share_metadata,
        device_key as _lf_device_key,
        normalize_result_mode as _normalize_lf_result_mode,
        result_name_list,
    )
except ImportError:  # pragma: no cover - direct script import path
    from common import (
        DCACPortResult,
        LazyResultDict,
        invalidate_lf_solution,
        lf_input_signature,
        require_finite_lf_values,
        build_group_share_metadata as _build_group_share_metadata,
        device_key as _lf_device_key,
        normalize_result_mode as _normalize_lf_result_mode,
        result_name_list,
    )
try:
    from lfcore.solver_common import (
        AdaptiveNewtonFactor as _AdaptiveNewtonFactor,
        OPTIONAL_SPARSE_MISSING as _AC_OPTIONAL_SPARSE_MISSING,
        OPTIONAL_SPARSE_SOLVERS as _AC_OPTIONAL_SPARSE_SOLVERS,
        factor_jacobian as _factor_jacobian,
        make_reusable_factorizer as _make_reusable_factorizer,
        resolve_linear_solver as _resolve_linear_solver,
        run_sparse_lm_fallback as _run_sparse_lm_fallback,
    )
    from lfcore.ill_conditioned_solver import (
        ESPRConfig as _ESPRConfig,
        ESPRDiagnostics as _ESPRDiagnostics,
        run_espr_newton_hybrid as _run_espr_newton_hybrid,
    )
except ImportError:  # pragma: no cover - direct script import path
    from solver_common import (
        AdaptiveNewtonFactor as _AdaptiveNewtonFactor,
        OPTIONAL_SPARSE_MISSING as _AC_OPTIONAL_SPARSE_MISSING,
        OPTIONAL_SPARSE_SOLVERS as _AC_OPTIONAL_SPARSE_SOLVERS,
        factor_jacobian as _factor_jacobian,
        make_reusable_factorizer as _make_reusable_factorizer,
        resolve_linear_solver as _resolve_linear_solver,
        run_sparse_lm_fallback as _run_sparse_lm_fallback,
    )
    from ill_conditioned_solver import (
        ESPRConfig as _ESPRConfig,
        ESPRDiagnostics as _ESPRDiagnostics,
        run_espr_newton_hybrid as _run_espr_newton_hybrid,
    )
from scipy.sparse.linalg import spsolve as _scipy_spsolve
try:
    from .dc_lf import DCLFResult, DCPowerFlowCalc
    from .gas_lf import GasPowerFlowCalc
    from .heat_lf import HeatPowerFlowCalc
    from .hydro_lf import HydroPowerFlowCalc
    from .steam_lf import SteamPowerFlowCalc
    from .water_lf import WaterPowerFlowCalc
except ImportError:  # pragma: no cover - direct script import path
    from dc_lf import DCLFResult, DCPowerFlowCalc
    from gas_lf import GasPowerFlowCalc
    from heat_lf import HeatPowerFlowCalc
    from hydro_lf import HydroPowerFlowCalc
    from steam_lf import SteamPowerFlowCalc
    from water_lf import WaterPowerFlowCalc
from scipy.sparse import block_diag
try:
    from ._sparse_pattern import (
        apply_raw_sum_plan,
        build_compressed_pattern_from_raw_coords,
        build_raw_sum_plan,
    )
except ImportError:  # pragma: no cover - direct script import path
    from _sparse_pattern import (
        apply_raw_sum_plan,
        build_compressed_pattern_from_raw_coords,
        build_raw_sum_plan,
    )
from algorithm_parameters import DEFAULT_LF_PARAMETER_FILE, PowerFlowParameters, load_lf_parameters
from paths import model_file
from hybrid_model import HybridPowerNetwork
from model.multi_energy_model import (
    EnergyCoupling,
    MultiEnergyContext,
    attach_multi_energy_context,
    build_multi_energy_context_from_rows,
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
from ac_array_model import (
    ACAC_COLS,
    ACAC_SIDE_CONTROL_LABEL,
    BRANCH_COLS as AC_BRANCH_COLS,
    BREAK_COLS as AC_BREAK_COLS,
    BUS_COLS as AC_BUS_COLS,
    CTRL_SLACK as AC_CTRL_SLACK,
    GEN_COLS as AC_GEN_COLS,
    LOAD_COLS as AC_LOAD_COLS,
    SHUNT_COLS as AC_SHUNT_COLS,
    SWITCH_COLS as AC_SWITCH_COLS,
    THREE_WINDING_TRANSFORMER_COLS as AC_THREE_WINDING_TRANSFORMER_COLS,
    TRANSFORMER_COLS as AC_TRANSFORMER_COLS,
    ZERO_BRANCH_COLS as AC_ZERO_BRANCH_COLS,
    build_ac_ppc_from_network,
    build_ac_ppc_from_mat_file,
)
from dc_array_model import (
    BRANCH_COLS as DC_BRANCH_COLS,
    BREAK_COLS as DC_BREAK_COLS,
    BUS_COLS as DC_BUS_COLS,
    CTRL_I as DC_CTRL_I,
    CTRL_V as DC_CTRL_V,
    DCDC_COLS as DC_DCDC_COLS,
    DCDC_SIDE_CONTROL_LABEL,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
    SWITCH_COLS as DC_SWITCH_COLS,
    ZERO_BRANCH_COLS as DC_ZERO_BRANCH_COLS,
    build_dc_ppc_from_network,
    dcdc_legacy_control_label,
)
from efile_read import _read_efile_rows
from hybrid_array_model import (
    DCAC_COLS,
    DCAC_AC_CONTROL_CODE,
    DCAC_AC_CONTROL_LABEL,
    DCAC_DC_CONTROL_CODE,
    DCAC_DC_CONTROL_LABEL,
    DCAC_DEVICE_TYPE_LABEL,
    build_hybrid_ppc_only_from_efile_rows,
    sanitize_dcac_voltage_setpoints,
    validate_dcac_control_types,
)
from model.setpoint_validation import sanitize_fixed_setpoints
from model.switching_status import apply_lf_closed_status_boundaries
from model.ppc_topology import (
    build_ac_ppc_with_topology_from_e_file,
    build_ac_ppc_with_topology_from_efile_rows,
    build_dc_ppc_with_topology_from_e_file,
    build_dc_ppc_with_topology_from_efile_rows,
    build_hybrid_ppc_with_topology_from_efile_rows,
    ensure_ac_ppc_topology,
    ensure_dc_ppc_topology,
    ensure_hybrid_ppc_topology,
)


DEFAULT_HYBRID_EFILE = model_file("hybrid", "hybrid_net_40.e")


def _node_count(network_part) -> int:
    try:
        return len(getattr(network_part, "nodes", []))
    except TypeError:
        return 0


def _ppc_has_operational_nodes(ppc, network_part) -> bool:
    topology = ppc.get("_topology_arrays") if isinstance(ppc, dict) else None
    node_alive = getattr(topology, "node_alive_mask", None)
    if node_alive is not None:
        return bool(np.any(np.asarray(node_alive, dtype=bool)))
    nodes = getattr(network_part, "nodes", ())
    alive_states = [getattr(node, "is_alive", None) for node in nodes]
    if any(state is not None for state in alive_states):
        return any(bool(state) for state in alive_states)
    return _node_count(network_part) > 0


def _zero_result_table_spec(columns, dynamic_names):
    return (
        max(columns.values()) + 1 if columns else 0,
        tuple(columns[name] for name in dynamic_names),
    )


def _zero_table_columns(ppc, key, table_spec):
    canonical_width, columns = table_spec
    source = None if ppc is None else ppc.get(key)
    if source is None:
        return np.zeros((0, canonical_width), dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 2:
        return np.zeros((0, canonical_width), dtype=np.float64)
    result = source.copy()
    if result.size and columns:
        existing_columns = [
            column
            for column in columns
            if 0 <= column < result.shape[1]
        ]
        if existing_columns:
            result[:, existing_columns] = 0.0
    return result


_AC_ZERO_RESULT_TABLE_SPECS = {
    "bus": _zero_result_table_spec(AC_BUS_COLS, ("voltage", "angle")),
    "gen": _zero_result_table_spec(AC_GEN_COLS, ("p", "q", "current")),
    "load": _zero_result_table_spec(AC_LOAD_COLS, ("p", "q", "current")),
    "shunt": _zero_result_table_spec(AC_SHUNT_COLS, ("p", "q", "current")),
    "branch": _zero_result_table_spec(
        AC_BRANCH_COLS,
        ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c"),
    ),
    "transformer": _zero_result_table_spec(
        AC_TRANSFORMER_COLS,
        ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c"),
    ),
    "three_winding_transformer": _zero_result_table_spec(
        AC_THREE_WINDING_TRANSFORMER_COLS,
        ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c", "k_p", "k_q", "k_c"),
    ),
    "zero_branch": _zero_result_table_spec(AC_ZERO_BRANCH_COLS, ("p", "q", "current")),
    "switch": _zero_result_table_spec(AC_SWITCH_COLS, ("p", "q", "current")),
    "break": _zero_result_table_spec(AC_BREAK_COLS, ("p", "q", "current")),
    "acac": _zero_result_table_spec(ACAC_COLS, ("i_p", "i_q", "j_p", "j_q", "i_i", "j_i")),
}

_DC_ZERO_RESULT_TABLE_SPECS = {
    "bus": _zero_result_table_spec(DC_BUS_COLS, ("voltage",)),
    "branch": _zero_result_table_spec(DC_BRANCH_COLS, ("i_p", "j_p", "current")),
    "load": _zero_result_table_spec(DC_LOAD_COLS, ("p", "current")),
    "gen": _zero_result_table_spec(DC_GEN_COLS, ("p", "current")),
    "zero_branch": _zero_result_table_spec(DC_ZERO_BRANCH_COLS, ("p", "current")),
    "switch": _zero_result_table_spec(DC_SWITCH_COLS, ("p", "current")),
    "break": _zero_result_table_spec(DC_BREAK_COLS, ("p", "current")),
    "dcdc": _zero_result_table_spec(DC_DCDC_COLS, ("i_p", "j_p", "i_c", "j_c")),
}


def _zero_subgrid_result(ppc, table_specs):
    if not isinstance(ppc, dict):
        return None
    return {
        key: _zero_table_columns(ppc, key, table_spec)
        for key, table_spec in table_specs.items()
    }


_AC_SKIPPED_OBJECT_ATTRS = {
    "nodes": ("voltage", "angle"),
    "generators": ("p", "q", "current"),
    "loads": ("p", "q", "current"),
    "shunt_compensators": ("p", "q", "current"),
    "branches": ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c"),
    "transformers": ("i_p", "i_q", "i_c", "j_p", "j_q", "j_c"),
    "three_winding_transformers": (
        "i_p",
        "i_q",
        "i_c",
        "j_p",
        "j_q",
        "j_c",
        "k_p",
        "k_q",
        "k_c",
    ),
    "zero_branches": ("p", "q", "current"),
    "switches": ("p", "q", "current"),
    "breakers": ("p", "q", "current"),
    "acac_converters": ("i_p", "i_q", "j_p", "j_q", "i_i", "j_i"),
}

_DC_SKIPPED_OBJECT_ATTRS = {
    "nodes": ("voltage",),
    "generators": ("p", "current"),
    "loads": ("p", "current"),
    "branches": ("i_p", "j_p", "current"),
    "zero_branches": ("p", "current"),
    "switches": ("p", "current"),
    "breakers": ("p", "current"),
    "dcdc_converters": ("i_p", "j_p", "i_c", "j_c"),
}


def _zero_skipped_object_side(network_part, attribute_map):
    for collection_name, attributes in attribute_map.items():
        for device in getattr(network_part, collection_name, ()):
            if hasattr(device, "is_alive"):
                device.is_alive = False
            for attribute in attributes:
                setattr(device, attribute, 0.0)


def _default_hybrid_linear_solver(has_dc: bool) -> str:
    return "pyklu"


def _array_device(idx, name=None, **values):
    return SimpleNamespace(idx=int(idx), name=str(name if name is not None else idx), **values)


class _LightweightHybridNetwork(SimpleNamespace):
    @property
    def total_nodes(self) -> int:
        return len(self.ac.nodes) + len(self.dc.nodes)

    @property
    def acac_converters(self):
        """Compatibility view; ACAC storage and calculation belong to the AC side."""
        return self.ac.acac_converters


class _PpcACNodeList:
    def __init__(self, facade, ppc):
        self.facade = facade
        self.ppc = ppc

    def __len__(self):
        return int(self.ppc["bus"].shape[0])

    def __bool__(self):
        return len(self) > 0

    def _row_device(self, pos: int, result, names, alive_mask):
        row = result["bus"][pos]
        is_alive_v = (
            bool(alive_mask[pos])
            if (alive_mask is not None and pos < len(alive_mask))
            else (int(row[AC_BUS_COLS["run_stat"]]) == 1)
        )
        return _array_device(
            row[AC_BUS_COLS["idx"]],
            None if names is None else names[pos],
            vbase=float(self.ppc["bus"][pos, AC_BUS_COLS["vbase"]]),
            voltage=float(row[AC_BUS_COLS["voltage"]]),
            angle=float(row[AC_BUS_COLS["angle"]]),
            run_stat=int(row[AC_BUS_COLS["run_stat"]]),
            is_alive=is_alive_v,
        )

    def __getitem__(self, index):
        result = getattr(self.facade, "result", None) or self.ppc
        names = self.ppc.get("bus_name")
        topo = self.ppc.get("_topology_arrays")
        alive_mask = getattr(topo, "node_alive_mask", None) if topo is not None else None
        size = len(self)
        if isinstance(index, slice):
            return [self._row_device(pos, result, names, alive_mask) for pos in range(*index.indices(size))]
        pos = int(index)
        if pos < 0:
            pos += size
        if pos < 0 or pos >= size:
            raise IndexError("AC node index out of range")
        return self._row_device(pos, result, names, alive_mask)

    def __iter__(self):
        result = getattr(self.facade, "result", None) or self.ppc
        names = self.ppc.get("bus_name")
        topo = self.ppc.get("_topology_arrays")
        alive_mask = getattr(topo, "node_alive_mask", None) if topo is not None else None
        for pos in range(len(self)):
            yield self._row_device(pos, result, names, alive_mask)


class _PpcDCNodeList:
    def __init__(self, facade, ppc):
        self.facade = facade
        self.ppc = ppc

    def __len__(self):
        return int(self.ppc["bus"].shape[0]) if self.ppc is not None else 0

    def __bool__(self):
        return len(self) > 0

    def _row_device(self, pos: int, result, names, alive_mask):
        row = result["bus"][pos]
        is_alive_v = (
            bool(alive_mask[pos])
            if (alive_mask is not None and pos < len(alive_mask))
            else (int(row[DC_BUS_COLS["run_stat"]]) == 1)
        )
        return _array_device(
            row[DC_BUS_COLS["idx"]],
            None if names is None else names[pos],
            vbase=float(self.ppc["bus"][pos, DC_BUS_COLS["vbase"]]),
            voltage=float(row[DC_BUS_COLS["voltage"]]),
            run_stat=int(row[DC_BUS_COLS["run_stat"]]),
            is_alive=is_alive_v,
        )

    def __getitem__(self, index):
        size = len(self)
        if self.ppc is None:
            if isinstance(index, slice):
                return []
            raise IndexError("DC node index out of range")
        result = getattr(self.facade, "result", None) or self.ppc
        names = self.ppc.get("bus_name")
        topo = self.ppc.get("_topology_arrays")
        alive_mask = getattr(topo, "node_alive_mask", None) if topo is not None else None
        if isinstance(index, slice):
            return [self._row_device(pos, result, names, alive_mask) for pos in range(*index.indices(size))]
        pos = int(index)
        if pos < 0:
            pos += size
        if pos < 0 or pos >= size:
            raise IndexError("DC node index out of range")
        return self._row_device(pos, result, names, alive_mask)

    def __iter__(self):
        if self.ppc is None:
            return
        result = getattr(self.facade, "result", None) or self.ppc
        names = self.ppc.get("bus_name")
        topo = self.ppc.get("_topology_arrays")
        alive_mask = getattr(topo, "node_alive_mask", None) if topo is not None else None
        for pos in range(len(self)):
            yield self._row_device(pos, result, names, alive_mask)


class _PpcDeviceList:
    def __init__(self, facade, ppc, table_key, name_key, cols):
        self.facade = facade
        self.ppc = ppc
        self.table_key = table_key
        self.name_key = name_key
        self.cols = cols

    def __len__(self):
        table = self.ppc.get(self.table_key)
        return 0 if table is None else int(table.shape[0])

    def __bool__(self):
        return len(self) > 0

    def __iter__(self):
        table = self.ppc.get(self.table_key)
        if table is None:
            return
        result = getattr(self.facade, "result", None) or self.ppc
        result_table = result.get(self.table_key, table)
        names = self.ppc.get(self.name_key)
        node_by_idx = {int(node.idx): node for node in self.facade.nodes}
        topology = self.ppc.get("_topology_arrays")
        device_topology = None if topology is None else topology.devices.get(self.table_key)
        alive_mask = None if device_topology is None else np.asarray(device_topology.alive_mask, dtype=bool)
        for pos, source_row in enumerate(table):
            row = result_table[pos] if pos < len(result_table) else source_row
            name = None if names is None or pos >= len(names) else names[pos]
            alive = None if alive_mask is None or pos >= alive_mask.size else bool(alive_mask[pos])
            yield _ppc_device(
                source_row,
                row,
                name,
                self.cols,
                node_by_idx,
                table_key=self.table_key,
                alive=alive,
            )

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self)[index]
        return list(self)[int(index)]


def _ppc_device(static_row, row, name, cols, node_by_idx, *, table_key=None, alive=None):
    int_fields = {
        "idx",
        "node",
        "i_node",
        "j_node",
        "k_node",
        "status",
        "closed_status_set",
        "closed_status",
        "run_stat",
        "control_type",
        "ac_control_type",
        "dc_control_type",
        "i_control_type",
        "j_control_type",
    }
    static_fields = {
        "node",
        "i_node",
        "j_node",
        "k_node",
        "r",
        "x",
        "b",
        "gt",
        "bt",
        "tap",
        "shift",
        "i_r",
        "i_x",
        "j_r",
        "j_x",
        "k_r",
        "k_x",
        "i_tap",
        "i_shift",
        "j_tap",
        "j_shift",
        "k_tap",
        "k_shift",
    }
    values = {}
    for attr, col in cols.items():
        source = static_row if attr in static_fields else row
        value = source[col]
        values[attr] = int(value) if attr in int_fields else float(value)
    if "node" in values:
        values["node_obj"] = node_by_idx.get(int(values["node"]))
    if "i_node" in values:
        values["i_node_obj"] = node_by_idx.get(int(values["i_node"]))
    if "j_node" in values:
        values["j_node_obj"] = node_by_idx.get(int(values["j_node"]))
    if "k_node" in values:
        values["k_node_obj"] = node_by_idx.get(int(values["k_node"]))
    run_stat = int(values.get("run_stat", 1))
    status = int(values.get("closed_status", values.get("status", 1)))
    values["is_alive"] = (run_stat == 1 and status == 1) if alive is None else bool(alive)
    if table_key == "dcdc":
        values["i_control_type"] = DCDC_SIDE_CONTROL_LABEL.get(values["i_control_type"], "P")
        values["j_control_type"] = DCDC_SIDE_CONTROL_LABEL.get(values["j_control_type"], "NONE")
        values["control_type"] = dcdc_legacy_control_label(
            values["i_control_type"],
            values["j_control_type"],
        )
    return _array_device(values.pop("idx", 0), name, **values)


class _PpcConverterList:
    def __init__(self, ppc, table_key, name_key, cols, label_map, field_specs, *, facade=None):
        self.ppc = ppc
        self.table_key = table_key
        self.name_key = name_key
        self.cols = cols
        self.label_map = label_map
        self.field_specs = field_specs
        self.facade = facade

    def __len__(self):
        table = self.ppc.get(self.table_key)
        return 0 if table is None else int(table.shape[0])

    def __bool__(self):
        return len(self) > 0

    def _item_at(self, pos):
        table = self.ppc.get(self.table_key)
        if table is None:
            raise IndexError(pos)
        size = int(table.shape[0])
        if pos < 0:
            pos += size
        if pos < 0 or pos >= size:
            raise IndexError(pos)
        result = getattr(self.facade, "result", None) if self.facade is not None else None
        result_table = table if not result else result.get(self.table_key, table)
        row = result_table[pos] if pos < len(result_table) else table[pos]
        names = self.ppc.get(self.name_key)
        name = None if names is None or pos >= len(names) else names[pos]
        values = {}
        for attr, col_name, kind in self.field_specs:
            raw = row[self.cols[col_name]]
            if kind == "int":
                values[attr] = int(raw)
            elif kind == "control":
                values[attr] = self.label_map.get(int(raw), "")
            elif kind == "acac_side":
                values[attr] = ACAC_SIDE_CONTROL_LABEL.get(int(raw), "")
            elif kind == "ac_control":
                values[attr] = DCAC_AC_CONTROL_LABEL.get(int(raw), "")
            elif kind == "dc_control":
                values[attr] = DCAC_DC_CONTROL_LABEL.get(int(raw), "")
            elif kind == "dcac_device_type":
                values[attr] = DCAC_DEVICE_TYPE_LABEL.get(int(raw), "DCACConverter")
            elif kind == "none":
                values[attr] = None
            else:
                values[attr] = float(raw)
        topo = self.ppc.get("_topology_arrays")
        dev_topo = getattr(topo, "devices", {}).get(self.table_key) if topo is not None else None
        alive_mask = getattr(dev_topo, "alive_mask", None) if dev_topo is not None else None
        if alive_mask is not None and pos < len(alive_mask):
            values["is_alive"] = bool(alive_mask[pos])
        else:
            is_run = int(row[self.cols["run_stat"]]) == 1
            if is_run and self.table_key == "dcac":
                # 混合 ppc 模式下联合校验 AC 侧与 DC 侧节点拓扑带电状态，任一侧死岛即判不存活
                ac_topo = self.ppc.get("ac", {}).get("_topology_arrays") if isinstance(self.ppc.get("ac"), dict) else None
                dc_topo = self.ppc.get("dc", {}).get("_topology_arrays") if isinstance(self.ppc.get("dc"), dict) else None

                def _topo_node_alive(topo_obj, node_id_val: int) -> bool:
                    # 兼容 GridTopologyArrays（字段为 node_ids / node_alive_mask）及历史映射接口
                    id_map = getattr(topo_obj, "node_id_to_pos", None)
                    if not isinstance(id_map, dict):
                        id_map = getattr(topo_obj, "_cached_node_id_to_pos", None)
                        if not isinstance(id_map, dict):
                            raw_ids = getattr(topo_obj, "node_ids", None)
                            if raw_ids is not None:
                                id_map = {int(nid): idx for idx, nid in enumerate(np.asarray(raw_ids, dtype=np.int64).tolist())}
                                try:
                                    setattr(topo_obj, "_cached_node_id_to_pos", id_map)
                                except Exception:
                                    pass
                            else:
                                id_map = {}
                    pos_m = id_map.get(int(node_id_val))
                    if pos_m is None:
                        return False
                    alive_arr = getattr(topo_obj, "node_alive_mask", None)
                    if alive_arr is None:
                        alive_arr = getattr(topo_obj, "node_alive", None)
                    if alive_arr is not None:
                        return 0 <= pos_m < len(alive_arr) and bool(alive_arr[pos_m])
                    return True

                if ac_topo is not None and "ac_node" in self.cols:
                    if not _topo_node_alive(ac_topo, int(row[self.cols["ac_node"]])):
                        is_run = False
                if is_run and dc_topo is not None and "dc_node" in self.cols:
                    if not _topo_node_alive(dc_topo, int(row[self.cols["dc_node"]])):
                        is_run = False
            values["is_alive"] = is_run
        return _array_device(row[self.cols["idx"]], name, **values)

    def __iter__(self):
        for pos in range(len(self)):
            yield self._item_at(pos)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self._item_at(pos) for pos in range(start, stop, step)]
        return self._item_at(int(index))


def _lightweight_ac_network(ac_ppc):
    network = SimpleNamespace(
        _lf_lightweight=True,
        ppc=ac_ppc,
        result=None,
        islands=[],
        node_dict={},
    )
    network.nodes = _PpcACNodeList(network, ac_ppc)
    network.branches = _PpcDeviceList(network, ac_ppc, "branch", "branch_name", AC_BRANCH_COLS)
    network.transformers = _PpcDeviceList(network, ac_ppc, "transformer", "transformer_name", AC_TRANSFORMER_COLS)
    network.three_winding_transformers = _PpcDeviceList(
        network,
        ac_ppc,
        "three_winding_transformer",
        "three_winding_transformer_name",
        AC_THREE_WINDING_TRANSFORMER_COLS,
    )
    network.generators = _PpcDeviceList(network, ac_ppc, "gen", "gen_name", AC_GEN_COLS)
    network.loads = _PpcDeviceList(network, ac_ppc, "load", "load_name", AC_LOAD_COLS)
    network.shunt_compensators = _PpcDeviceList(network, ac_ppc, "shunt", "shunt_name", AC_SHUNT_COLS)
    network.zero_branches = _PpcDeviceList(network, ac_ppc, "zero_branch", "zero_branch_name", AC_ZERO_BRANCH_COLS)
    network.switches = _PpcDeviceList(network, ac_ppc, "switch", "switch_name", AC_SWITCH_COLS)
    network.breakers = _PpcDeviceList(network, ac_ppc, "break", "break_name", AC_BREAK_COLS)
    network.acac_converters = _PpcConverterList(
        ac_ppc,
        "acac",
        "acac_name",
        ACAC_COLS,
        None,
        (
            ("i_node", "i_node", "int"),
            ("j_node", "j_node", "int"),
            ("r1", "r1", "float"),
            ("r2", "r2", "float"),
            ("i_control_type", "i_control_type", "acac_side"),
            ("j_control_type", "j_control_type", "acac_side"),
            ("p_set", "p_set", "float"),
            ("i_q_set", "i_q_set", "float"),
            ("j_q_set", "j_q_set", "float"),
            ("i_v_set", "i_v_set", "float"),
            ("j_v_set", "j_v_set", "float"),
            ("run_stat", "run_stat", "int"),
            ("i_p", "i_p", "float"),
            ("i_q", "i_q", "float"),
            ("j_p", "j_p", "float"),
            ("j_q", "j_q", "float"),
            ("i_i", "i_i", "float"),
            ("j_i", "j_i", "float"),
            ("i_node_obj", "idx", "none"),
            ("j_node_obj", "idx", "none"),
        ),
        facade=network,
    )
    return network


def _lightweight_dc_network(dc_ppc=None):
    if dc_ppc is None:
        network = SimpleNamespace(
            _lf_lightweight=True,
            ppc=None,
            result=None,
            branches=[],
            loads=[],
            generators=[],
            zero_branches=[],
            switches=[],
            breakers=[],
            dcdc_converters=[],
            islands=[],
            node_dict={},
        )
        network.nodes = _PpcDCNodeList(network, None)
        return network
    network = SimpleNamespace(
        _lf_lightweight=True,
        ppc=dc_ppc,
        result=None,
        islands=[],
        node_dict={},
    )
    network.nodes = _PpcDCNodeList(network, dc_ppc)
    network.branches = _PpcDeviceList(network, dc_ppc, "branch", "branch_name", DC_BRANCH_COLS)
    network.loads = _PpcDeviceList(network, dc_ppc, "load", "load_name", DC_LOAD_COLS)
    network.generators = _PpcDeviceList(network, dc_ppc, "gen", "gen_name", DC_GEN_COLS)
    network.zero_branches = _PpcDeviceList(network, dc_ppc, "zero_branch", "zero_branch_name", DC_ZERO_BRANCH_COLS)
    network.switches = _PpcDeviceList(network, dc_ppc, "switch", "switch_name", DC_SWITCH_COLS)
    network.breakers = _PpcDeviceList(network, dc_ppc, "break", "break_name", DC_BREAK_COLS)
    network.dcdc_converters = _PpcDeviceList(network, dc_ppc, "dcdc", "dcdc_name", DC_DCDC_COLS)
    return network


def _detect_lf_rows_kind(rows) -> str:
    """Classify already-loaded E rows before choosing array-only or full hybrid loading."""
    has_ac = bool(rows.get("ACNode", {}).get("rows"))
    has_dc = bool(rows.get("DCNode", {}).get("rows"))
    has_hybrid_converter = bool(rows.get("DCACConverter", {}).get("rows"))
    if has_hybrid_converter or (has_ac and has_dc):
        return "hybrid"
    if has_ac:
        return "ac"
    if has_dc:
        return "dc"
    if any(
        bool(rows.get(f"{prefix}Node", {}).get("rows"))
        for prefix in ("Heat", "Gas", "Hydro", "H2", "Hydrogen", "Steam", "Water")
    ):
        return "fluid"
    return "hybrid"


def _build_lf_network_from_fluid_only(file_name) -> _LightweightHybridNetwork:
    ac_network = SimpleNamespace(
        _lf_lightweight=True,
        ppc=None,
        result=None,
        nodes=[],
        branches=[],
        transformers=[],
        three_winding_transformers=[],
        generators=[],
        loads=[],
        shunt_compensators=[],
        zero_branches=[],
        switches=[],
        breakers=[],
        acac_converters=[],
        islands=[],
        node_dict={},
    )
    dc_network = SimpleNamespace(
        _lf_lightweight=True,
        ppc=None,
        result=None,
        nodes=[],
        branches=[],
        generators=[],
        loads=[],
        zero_branches=[],
        switches=[],
        breakers=[],
        dcdc_converters=[],
        islands=[],
        node_dict={},
    )
    network = _LightweightHybridNetwork(
        _lf_lightweight=True,
        ac=ac_network,
        dc=dc_network,
        dcac_converters=[],
        hybrid_islands=[],
        _ac_ppc=None,
        _dc_ppc=None,
        p_base=1.0,
        p_base_kW=1.0,
        u_scale=1.0,
        p_scale=1.0,
        i_scale=1.0,
        source=str(Path(file_name).resolve()),
    )
    return network


def _build_lf_network_from_single_ac_file(file_name, rows=None) -> _LightweightHybridNetwork:
    ac_ppc = (
        build_ac_ppc_with_topology_from_e_file(file_name)
        if rows is None
        else build_ac_ppc_with_topology_from_efile_rows(file_name, rows)
    )
    apply_lf_closed_status_boundaries(ac_ppc, AC_SWITCH_COLS)
    ensure_ac_ppc_topology(ac_ppc)
    return _build_lf_network_from_single_ac_ppc(file_name, ac_ppc)


def _build_lf_network_from_single_ac_ppc(file_name, ac_ppc) -> _LightweightHybridNetwork:
    base = ac_ppc["base"]
    ac_network = _lightweight_ac_network(ac_ppc)
    dc_network = _lightweight_dc_network()
    network = _LightweightHybridNetwork(
        _lf_lightweight=True,
        ac=ac_network,
        dc=dc_network,
        dcac_converters=[],
        hybrid_islands=[],
    )
    network.ppc = {
        "format": "hybrid_ppc_v1",
        "source": str(file_name),
        "base": base,
        "ac": ac_ppc,
        "dc": None,
    }
    network._ac_ppc = ac_ppc
    network.p_base = float(base["p_base"])
    network.u_scale = float(base["u_scale"])
    network.p_scale = float(base["p_scale"])
    network.i_scale = float(base["i_scale"])
    network.p_base_kW = float(base["p_base_kW"])
    return network


def _build_lf_network_from_single_dc_file(file_name, rows=None) -> _LightweightHybridNetwork:
    dc_ppc = (
        build_dc_ppc_with_topology_from_e_file(file_name)
        if rows is None
        else build_dc_ppc_with_topology_from_efile_rows(file_name, rows)
    )
    base = dc_ppc["base"]
    ac_network = _lightweight_ac_network(
        {
            "base": {
                "p_base": float(base["p_base"]),
                "u_scale": float(base["u_scale"]),
                "p_scale": float(base["p_scale"]),
                "i_scale": float(base["i_scale"]),
                "p_base_kW": float(base["p_base_kW"]),
            },
            "bus": np.zeros((0, len(AC_BUS_COLS)), dtype=np.float64),
        }
    )
    dc_network = _lightweight_dc_network(dc_ppc)
    network = _LightweightHybridNetwork(
        _lf_lightweight=True,
        ac=ac_network,
        dc=dc_network,
        dcac_converters=[],
        hybrid_islands=[],
    )
    apply_lf_closed_status_boundaries(dc_ppc, DC_SWITCH_COLS)
    ensure_dc_ppc_topology(dc_ppc)
    network.ppc = {"format": "hybrid_ppc_v1", "source": str(file_name), "base": dc_ppc["base"], "ac": None, "dc": dc_ppc}
    network._dc_ppc = dc_ppc
    network.p_base = float(base["p_base"])
    network.u_scale = float(base["u_scale"])
    network.p_scale = float(base["p_scale"])
    network.i_scale = float(base["i_scale"])
    network.p_base_kW = float(base["p_base_kW"])
    return network


def _build_lf_network_from_hybrid_rows(file_name, rows) -> _LightweightHybridNetwork:
    ppc = build_hybrid_ppc_only_from_efile_rows(file_name, rows)
    return _build_lf_network_from_hybrid_ppc(ppc)


def _build_lf_network_from_hybrid_ppc(ppc) -> _LightweightHybridNetwork:
    """Prepare topology on a private, writable hybrid snapshot."""
    apply_lf_closed_status_boundaries(ppc["ac"], AC_SWITCH_COLS)
    apply_lf_closed_status_boundaries(ppc["dc"], DC_SWITCH_COLS)
    ensure_hybrid_ppc_topology(ppc)
    ppc["_fresh_hybrid_topology"] = True
    ac_network = _lightweight_ac_network(ppc["ac"])
    dc_network = _lightweight_dc_network(ppc["dc"])
    network = _LightweightHybridNetwork(
        _lf_lightweight=True,
        ac=ac_network,
        dc=dc_network,
        dcac_converters=_PpcConverterList(
            ppc,
            "dcac",
            "dcac_name",
            DCAC_COLS,
            None,
            (
                ("ac_node", "ac_node", "int"),
                ("dc_node", "dc_node", "int"),
                ("r1", "r1", "float"),
                ("r2", "r2", "float"),
                ("ac_control_type", "ac_control_type", "ac_control"),
                ("dc_control_type", "dc_control_type", "dc_control"),
                ("p_ac_set", "p_ac_set", "float"),
                ("p_dc_set", "p_dc_set", "float"),
                ("q_ac_set", "q_ac_set", "float"),
                ("v_ac_set", "v_ac_set", "float"),
                ("v_dc_set", "v_dc_set", "float"),
                ("run_stat", "run_stat", "int"),
                ("dc_p", "dc_p", "float"),
                ("ac_p", "ac_p", "float"),
                ("ac_q", "ac_q", "float"),
                ("dc_i", "dc_i", "float"),
                ("ac_i", "ac_i", "float"),
                ("dev_type", "dev_type", "dcac_device_type"),
                ("ac_node_obj", "idx", "none"),
                ("dc_node_obj", "idx", "none"),
            ),
        ),
        hybrid_islands=[],
    )
    network.ppc = ppc
    network._ac_ppc = ppc["ac"]
    network._dc_ppc = ppc["dc"]
    base = ppc["base"]
    network.p_base = float(base["p_base"])
    network.u_scale = float(base["u_scale"])
    network.p_scale = float(base["p_scale"])
    network.i_scale = float(base["i_scale"])
    network.p_base_kW = float(base["p_base_kW"])
    return network


def _read_lf_network_from_efile_rows(file_name, efile_rows) -> HybridPowerNetwork:
    file_kind = _detect_lf_rows_kind(efile_rows)
    if file_kind == "ac":
        network = _build_lf_network_from_single_ac_file(file_name, efile_rows)
    elif file_kind == "dc":
        network = _build_lf_network_from_single_dc_file(file_name, efile_rows)
    elif file_kind == "fluid":
        network = _build_lf_network_from_fluid_only(file_name)
    else:
        network = _build_lf_network_from_hybrid_rows(file_name, efile_rows)
    # Electric-only LF files do not contain fluid devices or cross-energy
    # coupling tables.  Avoid constructing an intermediate E-file model for
    # those cases; the empty context has the same public contract and keeps
    # all multi-energy work opt-in by input content.
    from model.multi_energy_model import (
        FLUID_SYSTEM_PREFIXES as _ME_FLUID_PREFIXES,
        _COUPLING_TABLE_RE as _ME_COUPLING_RE,
    )

    _fluid_prefixes_lower = tuple(p.lower() for p in _ME_FLUID_PREFIXES) + ("h2", "hydrogen")
    has_multi_energy_rows = any(
        str(key).lower().startswith(_fluid_prefixes_lower)
        or (_ME_COUPLING_RE.match(str(key)) is not None)
        for key, value in efile_rows.items()
        if value.get("rows")
    )
    context = (
        build_multi_energy_context_from_rows(efile_rows, source=file_name)
        if has_multi_energy_rows
        else MultiEnergyContext(source=Path(file_name))
    )
    return attach_multi_energy_context(network, context)


def _read_lf_network_from_file(file_name) -> HybridPowerNetwork:
    path = Path(file_name)
    if path.suffix.lower() in {".m", ".mat"}:
        ac_ppc = build_ac_ppc_from_mat_file(path)
        ac_ppc["source"] = str(path.resolve())
        return _build_lf_network_from_single_ac_ppc(path, ensure_ac_ppc_topology(ac_ppc))

    efile_rows = _read_efile_rows(file_name)
    return _read_lf_network_from_efile_rows(file_name, efile_rows)


@dataclass
class DCACLFResult:
    dcac_converters: dict = field(default_factory=dict)


@dataclass
class HybridLFResult:
    arrays: dict = field(default_factory=dict)
    network: Optional[HybridPowerNetwork] = None
    ac_network: Any = None
    dc_network: Any = None
    calc: Optional["HybridPowerFlowCalc"] = None
    ac_calc: Optional[ACPowerFlowCalc] = None
    dc_calc: Optional[DCPowerFlowCalc] = None
    rc: int = -1
    ac_warnings: List[str] = field(default_factory=list)
    ac_errors: List[str] = field(default_factory=list)
    dc_warnings: List[str] = field(default_factory=list)
    dc_errors: List[str] = field(default_factory=list)
    ac: Optional[ACLFResult] = None
    dc: Optional[DCLFResult] = None
    dcac: DCACLFResult = field(default_factory=DCACLFResult)
    fluid: Dict[str, object] = field(default_factory=dict)
    fluid_calcs: Dict[str, object] = field(default_factory=dict)
    fluid_warnings: List[str] = field(default_factory=list)
    fluid_errors: Dict[str, str] = field(default_factory=dict)
    couplings: List[object] = field(default_factory=list)

    @property
    def lf_result(self) -> "HybridLFResult":
        return self

    @property
    def total_nodes(self) -> int:
        return 0 if self.network is None else self.network.total_nodes

    @property
    def total_fluid_nodes(self) -> int:
        context = None if self.network is None else getattr(self.network, "multi_energy", None)
        return 0 if context is None else int(context.total_fluid_nodes)

    @property
    def total_energy_nodes(self) -> int:
        return self.total_nodes + self.total_fluid_nodes

    @property
    def converged(self) -> bool:
        return (
            self.rc == 0
            and self.calc is not None
            and self.calc.converged
            and not self.ac_errors
            and not self.dc_errors
            and not self.fluid_errors
        )

    @property
    def global_jacobian_shape(self) -> Tuple[int, int]:
        return (0, 0) if self.calc is None else self.calc.last_jacobian_shape

    @property
    def has_ac(self) -> bool:
        return self.ac_network is not None and len(self.ac_network.nodes) > 0

    @property
    def has_dc(self) -> bool:
        return self.dc_network is not None and len(self.dc_network.nodes) > 0

    @property
    def has_dcac(self) -> bool:
        return self.network is not None and len(self.network.dcac_converters) > 0

class HybridPowerFlowCalc:
    """统一交直流 Newton 求解器。

    AC、DC 子网和 DC/AC 换流器变量在同一个全局状态向量中求解。
    ACACConverter 由 ACPowerFlowCalc 作为交流侧设备处理；本类只拼接
    AC、DC 子块和 DCACConverter 的跨域耦合方程。

    混联网中 ACPowerFlowCalc/DCPowerFlowCalc 只作为方程和导数提供器，
    不分别执行潮流迭代。每次 Newton 迭代只形成一个全局残差向量和一个
    全局稀疏 Jacobian，并对完整线性方程组做一次联合求解。

    Hybrid LF 继承 AC/DC 两侧的控制语义：同一 AC 或 DC 母线上若存在
    多个定压设备，可在 LF 中做代表控制方程和功率分摊。

    Heat、gas、hydrogen 和 steam 子模块只提供各自的状态、残差和稀疏
    Jacobian。本类把电气、流体和跨能源耦合块拼成一个全局 Newton 问题，
    每次迭代只做一次联合线性求解。仅当耦合表给出能量换算因子时才增加
    跨域控制状态和能量平衡方程，否则保留为已校验的端点关联。
    """
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _dcac_result_table = None
    _fixed_fluid_endpoint_targets = None
    _global_jac_ac_uses_raw = False
    _global_jac_dc_uses_raw = False
    _last_row_fp_floor = None
    _last_row_inv_scale = None
    _saved_fluid_endpoint_values = None
    base_mva = 100.0
    dcac_devices = ()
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
        self.network = network
        self.island = island
        self.target_island = island
        self.params = (parameters or load_lf_parameters(parameter_file)).with_overrides(
            tol=tol,
            max_iter=max_iter,
            min_voltage=min_voltage,
        )
        self.tol = self.params.tol
        self.max_iter = self.params.max_iter
        self.min_voltage = self.params.min_voltage
        self.verbose = bool(verbose)
        self.solver_mode = str(solver_mode or "auto").strip().lower()
        self.espr_config = espr_config
        self.espr_diagnostics: Optional[_ESPRDiagnostics] = None
        self.result_mode = self._normalize_result_mode(result_mode)
        self.keep_node_objects = False
        hybrid_ppc = getattr(network, "ppc", None)
        if isinstance(hybrid_ppc, dict) and ("ac" in hybrid_ppc or "dc" in hybrid_ppc):
            if not hybrid_ppc.pop("_fresh_hybrid_topology", False):
                ensure_hybrid_ppc_topology(hybrid_ppc)
        elif not getattr(network, "_lf_lightweight", False):
            topo = getattr(network, "topo", None)
            if callable(topo):
                topo()
        self._ac_ppc = getattr(network, "_ac_ppc", None) or getattr(network.ac, "ppc", None)
        self._dc_ppc = getattr(network, "_dc_ppc", None) or getattr(network.dc, "ppc", None)
        self.has_ac = _ppc_has_operational_nodes(self._ac_ppc, network.ac)
        self.has_dc = _ppc_has_operational_nodes(self._dc_ppc, network.dc)
        self._skipped_ac_result = None
        if not self.has_ac:
            ac_result_source = self._ac_ppc
            if ac_result_source is None and not getattr(network.ac, "_lf_lightweight", False):
                ac_result_source = build_ac_ppc_from_network(network.ac)
            self._skipped_ac_result = _zero_subgrid_result(
                ac_result_source,
                _AC_ZERO_RESULT_TABLE_SPECS,
            )
        self._skipped_dc_result = None
        if not self.has_dc:
            dc_result_source = self._dc_ppc
            if dc_result_source is None and not getattr(network.dc, "_lf_lightweight", False):
                dc_result_source = build_dc_ppc_from_network(network.dc)
            self._skipped_dc_result = _zero_subgrid_result(
                dc_result_source,
                _DC_ZERO_RESULT_TABLE_SPECS,
            )
        # Hybrid 含 DC 网络时，PyKLU 在部分非对称/耦合矩阵上会失败；未显式指定时
        # 默认走 UMFPACK，若本机未安装则由 solver_common 回退到 SciPy/SuperLU。
        solver_name = str(linear_solver).strip().lower() if linear_solver is not None else ""
        self.linear_solver = solver_name or _default_hybrid_linear_solver(self.has_dc)
        self._linear_solver_resolved, self._linear_solver_fn = _resolve_linear_solver(self.linear_solver)
        # 实例级可选求解器黑名单: 失败时只在本实例回退 scipy, 不污染模块缓存。
        self._instance_solver_blacklist: set = set()
        self.ac_calc = self._build_ac_subcalc()
        self.dc_calc = self._build_dc_subcalc()
        self.converged = False
        self.iterations = 0
        self.normF = np.inf
        self.failure_reason = ""
        self.x = np.array([], dtype=np.float64)
        self.ac_size = 0
        self.dc_size = 0
        self.ac_eq = 0
        self.dc_eq = 0
        self.dcac_start = 0
        self.dcac_eq_start = 0
        self.dcac_converters = []
        self.N_dcac = 0
        self.total_vars = 0
        self.total_eq = 0
        self.electric_vars = 0
        self.electric_eq = 0
        self.dc_G = None
        self.last_jacobian_shape = (0, 0)
        self._residual_work = np.array([], dtype=np.float64)
        self._electric_residual_work = np.array([], dtype=np.float64)
        self._converter_ppc_mode = bool(
            getattr(network, "_lf_lightweight", False)
            and isinstance(getattr(network, "ppc", None), dict)
        )
        self._source_signatures = self._electric_source_signatures()
        self._clear_converter_outputs()
        needs_ac_node_lookup = (
            not self._converter_ppc_mode
            and bool(getattr(network, "dcac_converters", []))
        )
        needs_dc_node_lookup = (
            not self._converter_ppc_mode
            and bool(getattr(network, "dcac_converters", []))
        )
        self._ac_node_obj_by_idx = (
            {int(node.idx): node for node in getattr(network.ac, "nodes", [])}
            if needs_ac_node_lookup
            else {}
        )
        self._dc_node_obj_by_idx = (
            {int(node.idx): node for node in getattr(network.dc, "nodes", [])}
            if needs_dc_node_lookup
            else {}
        )
        self._clear_dcac_arrays()
        self._clear_converter_jacobian_structure()
        self._clear_global_jacobian_pattern()
        self.lf_result = None
        self._single_ac_newton_block = False
        self._single_dc_newton_block = False
        self.result = {}
        self.multi_energy: MultiEnergyContext = (
            getattr(network, "multi_energy", None) or MultiEnergyContext()
        )
        self.fluid_calcs = self._build_fluid_subcalcs()
        self.fluid_state_slices: Dict[str, slice] = {}
        self.fluid_eq_slices: Dict[str, slice] = {}
        self.energy_coupling_plans: List[object] = []
        self.energy_coupling_state_slice = slice(0, 0)
        self.energy_coupling_eq_slice = slice(0, 0)
        self.fluid_rc: Dict[str, int] = {}
        self.fluid_errors: Dict[str, str] = {}
        self.coupling_results: List[object] = []
        self.electric_converged = False
        self._prepared = False

    @property
    def ppc(self):
        """暴露底层的混合网络 PPC 字典（与 ACPowerFlowCalc.ppc / DCPowerFlowCalc.ppc 接口保持一致）。"""
        return getattr(self.network, "ppc", None)

    @ppc.setter
    def ppc(self, value) -> None:
        if self.network is not None:
            self.network.ppc = value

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
    ) -> "HybridPowerFlowCalc":
        """Build a lightweight PPC-backed hybrid solver directly from file.

        Accepted inputs:
        - `.e` named-unit/network files

        This path uses `_read_lf_network_from_file()`, which returns a `_LightweightHybridNetwork`
        backed by PPC arrays and lightweight facades. It avoids `HybridPowerNetwork.read_from_file()`
        and the expensive Python object graph construction (tens of thousands of AC/DC node objects),
        while remaining API-compatible for LF array-mode workloads.
        """
        path = Path(file_name)
        if path.suffix.lower() != ".e":
            raise ValueError(f"HybridPowerFlowCalc.from_file_fast() only supports .e files, got: {path}")
        network = _read_lf_network_from_file(path)
        return cls(
            network,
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
        return _normalize_lf_result_mode(result_mode, "Hybrid")

    def _build_ac_subcalc(self):
        if not self.has_ac:
            return None
        source = self._ac_ppc if self._ac_ppc is not None else self.network.ac
        calc = ACPowerFlowCalc(
            source,
            parameters=self.params,
            keep_node_objects=False,
            linear_solver=self.linear_solver,
            result_mode="array",
            verbose=self.verbose,
            solver_mode=self.solver_mode,
            espr_config=self.espr_config,
        )
        calc._network_writeback = self.network.ac
        return calc

    def _build_dc_subcalc(self):
        if not self.has_dc:
            return None
        source = self._dc_ppc if self._dc_ppc is not None else self.network.dc
        calc = DCPowerFlowCalc(
            source,
            parameters=self.params,
            keep_node_objects=False,
            linear_solver=self.linear_solver,
            result_mode="array",
            verbose=self.verbose,
        )
        if not getattr(self.network.dc, "_lf_lightweight", False):
            calc._network_writeback = self.network.dc
        return calc

    def _build_fluid_subcalcs(self) -> Dict[str, object]:
        calc_types = {
            "heat": HeatPowerFlowCalc,
            "gas": GasPowerFlowCalc,
            "hydro": HydroPowerFlowCalc,
            "steam": SteamPowerFlowCalc,
            "water": WaterPowerFlowCalc,
        }
        return {
            name: calc_types[name](
                network,
                parameters=self.params,
                linear_solver="scipy",
                result_mode=self.result_mode,
                verbose=self.verbose,
            )
            for name, network in self.multi_energy.fluid_networks.items()
        }

    def _add_multi_energy_warning(self, message: str) -> None:
        if message not in self.multi_energy.warnings:
            self.multi_energy.warnings.append(message)

    @staticmethod
    def _device_row_by_idx(table: np.ndarray, columns: Dict[str, int], device_idx: int) -> int:
        if table.ndim != 2 or table.size == 0:
            return -1
        rows = np.flatnonzero(
            table[:, columns["idx"]].astype(np.int64, copy=False) == int(device_idx)
        )
        return int(rows[0]) if rows.size else -1

    def _resolve_energy_endpoint(
        self,
        terminal,
        *,
        adjustable: bool,
        allow_missing_fluid_balance: bool = False,
    ):
        domain = str(terminal.domain)
        device_type = str(terminal.device_type)
        # 归一化双管显式回水热网别名，防止 HeatSource2/HeatLoad2/HeatStorage2 因后缀 '2' 被拒接
        norm_device_type = {
            "HeatSource2": "HeatSource",
            "HeatLoad2": "HeatLoad",
            "HeatStorage2": "HeatStorage",
        }.get(device_type, device_type)
        is_load = norm_device_type.endswith("Load")
        is_storage = norm_device_type.endswith("Storage")
        is_source = norm_device_type.endswith(("Source", "Generator", "Unit")) or is_storage
        if not is_load and not is_source:
            return None, f"unsupported endpoint type {device_type}"

        if domain in {"ac", "dc"}:
            calc = self.ac_calc if domain == "ac" else self.dc_calc
            ppc = self._ac_ppc if domain == "ac" else self._dc_ppc
            if calc is None or not isinstance(ppc, dict):
                return None, f"{domain} endpoint has no active solver block"
            if domain == "ac":
                columns = AC_LOAD_COLS if is_load else AC_GEN_COLS
            else:
                columns = DC_LOAD_COLS if is_load else DC_GEN_COLS
            table_key = "load" if is_load else "gen"
            table = np.asarray(ppc.get(table_key, ()), dtype=np.float64)
            row = self._device_row_by_idx(table, columns, terminal.device_idx)
            if row < 0 or int(table[row, columns["run_stat"]]) != 1:
                return None, f"missing or inactive {device_type} idx={terminal.device_idx}"
            node_id = int(table[row, columns["node"]])
            solver_pos = (
                self._ac_solver_pos(node_id)
                if domain == "ac"
                else self._dc_solver_pos(node_id)
            )
            if solver_pos < 0:
                return None, f"{device_type} idx={terminal.device_idx} is outside the live topology"
            if domain == "ac":
                balance_row = int(self._ac_balance_rows([solver_pos])[0][0])
                state_voltage_col = int(self.ac_calc.v_col_by_node[solver_pos])
            else:
                local_row = int(self.dc_calc.node_eq[solver_pos])
                balance_row = -1 if local_row < 0 else self.ac_eq + local_row
                state_voltage_col = self.ac_size + solver_pos
            if adjustable and balance_row < 0:
                return None, (
                    f"{device_type} idx={terminal.device_idx} is a reference endpoint; "
                    "its power cannot be released as a coupling control"
                )
            return SimpleNamespace(
                domain=domain,
                device_type=device_type,
                device_idx=int(terminal.device_idx),
                kind="load" if is_load else "source",
                table_key=table_key,
                table=table,
                columns=columns,
                row=row,
                solver_pos=solver_pos,
                balance_row=balance_row,
                state_voltage_col=state_voltage_col,
                correction_sign=1.0 if is_load else -1.0,
                energy_scale=float(getattr(self.network, "p_base_kW", 1.0)),
            ), ""

        calc = self.fluid_calcs.get(domain)
        if calc is None:
            return None, f"{domain} endpoint has no active solver block"
        network = calc.network
        if is_load:
            positions = [
                pos
                for pos, device in enumerate(network.loads)
                if int(device.idx) == int(terminal.device_idx)
            ]
        else:
            positions = [
                pos
                for pos, device in enumerate(network.sources)
                if bool(network.source_is_storage[pos]) == is_storage
                and int(device.idx) == int(terminal.device_idx)
            ]
        if not positions:
            norm_dt_excl = (
                device_type[:-1]
                if device_type in ("HeatSource2", "HeatLoad2", "HeatNode2", "HeatStorage2")
                else device_type
            )
            if (
                (device_type, int(terminal.device_idx)) in calc.excluded_device_keys
                or (norm_dt_excl, int(terminal.device_idx)) in calc.excluded_device_keys
            ):
                return None, (
                    f"{device_type} idx={terminal.device_idx} was excluded with a "
                    "zero-flow heat hydraulic island before global load flow"
                )
            return None, f"missing {device_type} idx={terminal.device_idx}"
        device_pos = int(positions[0])
        if is_load:
            node_pos = int(network.load_node_pos[device_pos])
            explicit_return = bool(network.load_explicit_return[device_pos])
            pressure_controlled = False
        else:
            node_pos = int(network.source_node_pos[device_pos])
            explicit_return = bool(network.source_explicit_return[device_pos])
            pressure_controlled = bool(
                network.source_is_pressure_controlled[device_pos]
            )
        if adjustable and network.thermal:
            return None, (
                f"{device_type} idx={terminal.device_idx} changes transport energy equations; "
                "use a non-reference gas/hydrogen endpoint as coupling control"
            )
        if adjustable and network.steam and not is_load:
            return None, (
                f"{device_type} idx={terminal.device_idx} changes the steam enthalpy boundary; "
                "use a steam load as the released endpoint"
            )
        if adjustable and explicit_return:
            return None, (
                f"{device_type} idx={terminal.device_idx} has explicit return flow and "
                "cannot yet be released as one scalar coupling control"
            )
        if adjustable and pressure_controlled:
            return None, (
                f"{device_type} idx={terminal.device_idx} is pressure-controlled; "
                "use it as the dependent endpoint, not the released endpoint"
            )
        local_row = int(network.balance_row_by_node[node_pos])
        if adjustable and local_row < 0 and not allow_missing_fluid_balance:
            return None, f"{device_type} idx={terminal.device_idx} has no hydraulic balance row"
        return SimpleNamespace(
            domain=domain,
            device_type=device_type,
            device_idx=int(terminal.device_idx),
            kind="load" if is_load else "storage" if is_storage else "source",
            device_pos=device_pos,
            solver_pos=node_pos,
            balance_row=(
                -1 if local_row < 0 else self.fluid_eq_slices[domain].start + local_row
            ),
            correction_sign=-1.0 if is_load else 1.0,
            energy_scale=1.0,
        ), ""

    def _energy_endpoint_value_and_derivative(self, endpoint, x: np.ndarray):
        domain = endpoint.domain
        if domain == "ac":
            if endpoint.kind == "source":
                return float(endpoint.table[endpoint.row, endpoint.columns["p_set"]]), (), ()
            ac_x = x[: self.ac_size]
            _theta, voltage, _phi_re, _phi_im = self.ac_calc._extract_state_vars(
                ac_x,
                update_cache=False,
            )
            value_v = float(voltage[endpoint.solver_pos])
            row = endpoint.table[endpoint.row]
            pbase = float(row[endpoint.columns["pbase"]])
            pv0 = float(row[endpoint.columns["pv0"]])
            pv1 = float(row[endpoint.columns["pv1"]])
            pv2 = float(row[endpoint.columns["pv2"]])
            value = pbase * (pv0 + pv1 * value_v + pv2 * value_v * value_v)
            if endpoint.state_voltage_col < 0:
                return value, (), ()
            derivative = pbase * (pv1 + 2.0 * pv2 * value_v)
            return value, (endpoint.state_voltage_col,), (derivative,)

        if domain == "dc":
            if endpoint.kind == "source":
                ctrl_dc = int(endpoint.table[endpoint.row, endpoint.columns["control_type"]])
                if ctrl_dc == DC_CTRL_I:
                    value_v = float(x[self.ac_size + endpoint.solver_pos])
                    i_set = float(endpoint.table[endpoint.row, endpoint.columns["i_set"]])
                    return i_set * value_v, (endpoint.state_voltage_col,), (i_set,)
                return float(endpoint.table[endpoint.row, endpoint.columns["p_set"]]), (), ()
            value_v = float(x[self.ac_size + endpoint.solver_pos])
            row = endpoint.table[endpoint.row]
            pbase = float(row[endpoint.columns["pbase"]])
            pv0 = float(row[endpoint.columns["pv0"]])
            pv1 = float(row[endpoint.columns["pv1"]])
            pv2 = float(row[endpoint.columns["pv2"]])
            value = pbase * (pv0 + pv1 * value_v + pv2 * value_v * value_v)
            derivative = pbase * (pv1 + 2.0 * pv2 * value_v)
            return value, (endpoint.state_voltage_col,), (derivative,)

        calc = self.fluid_calcs[domain]
        network = calc.network
        if endpoint.kind == "load":
            return float(network.load_flow_set[endpoint.device_pos]), (), ()
        if not bool(network.source_is_pressure_controlled[endpoint.device_pos]):
            return float(network.source_flow_set[endpoint.device_pos]), (), ()
        state_slice = self.fluid_state_slices[domain]
        source_flow, source_jacobian = calc.source_flows_and_jacobian(x[state_slice])
        derivative = source_jacobian.getrow(endpoint.device_pos).tocoo()
        columns = tuple((state_slice.start + derivative.col).tolist())
        return (
            float(source_flow[endpoint.device_pos]),
            columns,
            tuple(derivative.data.tolist()),
        )

    def _energy_endpoint_setpoint(self, endpoint) -> float:
        if endpoint.domain in {"ac", "dc"}:
            if endpoint.kind == "load":
                pbase = float(endpoint.table[endpoint.row, endpoint.columns["pbase"]])
                pv_cols = [endpoint.columns[k] for k in ("pv0", "pv1", "pv2") if k in endpoint.columns]
                if pv_cols:
                    zip_sum = float(sum(float(endpoint.table[endpoint.row, c]) for c in pv_cols))
                    # 与 multi_energy_se.py 对齐：省略 ZIP 系数（pv0=pv1=pv2=0）时按 pbase 理解基准功率
                    return pbase if abs(zip_sum) <= 1.0e-12 else (pbase * zip_sum)
                return pbase
            if endpoint.domain == "dc" and "control_type" in endpoint.columns and "i_set" in endpoint.columns:
                if int(endpoint.table[endpoint.row, endpoint.columns["control_type"]]) == DC_CTRL_I:
                    v_init = 1.0
                    if self.dc_calc is not None and hasattr(self.dc_calc, "x") and self.dc_calc.x is not None:
                        if 0 <= int(endpoint.solver_pos) < int(len(self.dc_calc.x)):
                            v_cand = float(self.dc_calc.x[int(endpoint.solver_pos)])
                            if np.isfinite(v_cand) and v_cand > 0.0:
                                v_init = v_cand
                    return float(endpoint.table[endpoint.row, endpoint.columns["i_set"]]) * v_init
            return float(endpoint.table[endpoint.row, endpoint.columns["p_set"]])
        network = self.fluid_calcs[endpoint.domain].network
        if endpoint.kind == "load":
            return float(network.load_flow_set[endpoint.device_pos])
        return float(network.source_flow_set[endpoint.device_pos])

    def _restore_fixed_fluid_endpoint_values(self) -> None:
        """恢复多能耦合准备阶段覆写过的流体固定端点初值，防止重复准备或二次求解污染原网络。"""
        saved = self._saved_fluid_endpoint_values
        if not saved:
            return
        for (domain, kind, device_pos), (solver_pos, orig_val) in list(saved.items()):
            calc = self.fluid_calcs.get(domain)
            if calc is None:
                continue
            network = calc.network
            if kind == "load":
                cur_val = float(network.load_flow_set[device_pos])
                network.load_flow_set[device_pos] = orig_val
                network.demand[solver_pos] += orig_val - cur_val
                network.loads[device_pos].flow_set = orig_val
            else:
                cur_val = float(network.source_flow_set[device_pos])
                network.source_flow_set[device_pos] = orig_val
                network.fixed_injection[solver_pos] += orig_val - cur_val
                network.sources[device_pos].flow_set = orig_val
        saved.clear()

    def _reapply_fixed_fluid_endpoint_values(self) -> None:
        """在同实例二次 run() 时重施准备阶段记录的固定流体端点目标值，确保复跑一致性。"""
        targets = self._fixed_fluid_endpoint_targets
        if not targets:
            return
        for endpoint, target_val in targets.values():
            self._set_fixed_fluid_endpoint_value(endpoint, target_val, record_target=False)

    def _set_fixed_fluid_endpoint_value(self, endpoint, value: float, *, record_target: bool = True) -> None:
        network = self.fluid_calcs[endpoint.domain].network
        value = float(value)
        saved = self._saved_fluid_endpoint_values
        if saved is None:
            saved = {}
            self._saved_fluid_endpoint_values = saved
        snap_key = (str(endpoint.domain), str(endpoint.kind), int(endpoint.device_pos))
        if record_target:
            targets = self._fixed_fluid_endpoint_targets
            if targets is None:
                targets = {}
                self._fixed_fluid_endpoint_targets = targets
            targets[snap_key] = (endpoint, value)
        if endpoint.kind == "load":
            old_value = float(network.load_flow_set[endpoint.device_pos])
            saved.setdefault(snap_key, (int(endpoint.solver_pos), old_value))
            network.load_flow_set[endpoint.device_pos] = value
            network.demand[endpoint.solver_pos] += value - old_value
            network.loads[endpoint.device_pos].flow_set = value
            return
        old_value = float(network.source_flow_set[endpoint.device_pos])
        saved.setdefault(snap_key, (int(endpoint.solver_pos), old_value))
        network.source_flow_set[endpoint.device_pos] = value
        network.fixed_injection[endpoint.solver_pos] += value - old_value
        network.sources[endpoint.device_pos].flow_set = value

    def _prepare_energy_coupling_plans(
        self,
        uncoupled_state: np.ndarray,
        state_offset: int,
        eq_offset: int,
    ) -> np.ndarray:
        self._restore_fixed_fluid_endpoint_values()
        self._fixed_fluid_endpoint_targets = {}
        self.energy_coupling_plans = []
        initial = []
        released_endpoints = set()

        def _norm_released_key(ep, control_dim: str) -> tuple[str, str, int, str]:
            dt_raw = str(ep.device_type)
            dt_norm = (
                dt_raw[:-1]
                if dt_raw in ("HeatSource2", "HeatLoad2", "HeatNode2", "HeatStorage2")
                else dt_raw
            )
            return (str(ep.domain), dt_norm, int(ep.device_idx), str(control_dim))
        for coupling in self.multi_energy.couplings:
            if not coupling.active or not coupling.supports_energy_balance:
                continue
            if coupling.is_electric_heat_control:
                electric_terminal = coupling.electric_terminal
                heat_terminal = coupling.heat_terminal
                if electric_terminal is None or heat_terminal is None:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: missing electric or heat endpoint"
                    )
                    continue
                electric, reason = self._resolve_energy_endpoint(
                    electric_terminal,
                    adjustable=(coupling.control_type == "T_OUT"),
                )
                if electric is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                if coupling.control_type == "P" and electric.balance_row < 0:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: P control requires a non-slack electric endpoint with balance row"
                    )
                    continue
                heat, reason = self._resolve_energy_endpoint(
                    heat_terminal,
                    adjustable=False,
                )
                if heat is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                if heat.domain != "heat" or heat.kind not in {"source", "storage"}:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: heat endpoint must be a HeatSource or HeatStorage"
                    )
                    continue
                adjustable_kind = "temperature" if coupling.control_type == "P" else "power"
                adjustable = heat if adjustable_kind == "temperature" else electric
                key = _norm_released_key(
                    adjustable,
                    "temperature" if adjustable_kind == "temperature" else "flow_power",
                )
                if key in released_endpoints:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: endpoint {key} is already controlled by another coupling"
                    )
                    continue

                heat_calc = self.fluid_calcs["heat"]
                heat_network = heat_calc.network
                source_pos = int(heat.device_pos)
                supply_node = int(heat_network.source_supply_node_pos[source_pos])
                return_node = int(heat_network.source_return_node_pos[source_pos])
                heat_state_slice = self.fluid_state_slices["heat"]
                supply_state_idx = int(heat_network.supply_temperature_state_by_node[supply_node])
                supply_temperature_col = (
                    heat_state_slice.start
                    + heat_calc.base_temperature
                    + supply_state_idx
                )
                return_temperature_col = (
                    heat_state_slice.start
                    + heat_calc.base_temperature
                    + int(heat_network.return_temperature_state_by_node[return_node])
                )
                heat_temperature_eq_row = (
                    self.fluid_eq_slices["heat"].start
                    + heat_calc.hydraulic_state_count
                    + supply_state_idx
                )
                fixed_temp_match = np.flatnonzero(
                    heat_network.fixed_temperature_state_pos == supply_state_idx
                )
                heat_temperature_is_fixed_state = bool(fixed_temp_match.size > 0)
                fixed_temperature_value = (
                    float(heat_network.fixed_temperature[int(fixed_temp_match[0])])
                    if heat_temperature_is_fixed_state
                    else float(heat_network.source_supply_temperature_set[source_pos])
                )
                electric_setpoint = self._energy_endpoint_setpoint(electric)
                source_flow, _flow_cols, _flow_derivatives = (
                    self._energy_endpoint_value_and_derivative(heat, uncoupled_state)
                )
                t_return = float(uncoupled_state[return_temperature_col])
                supply_temperature_set = float(
                    heat_network.source_supply_temperature_set[source_pos]
                )
                coefficient = float(coupling.e2h_coeff)
                heat_capacity = max(float(heat_network.medium.heat_capacity), 1.0e-12)
                power_scale = float(getattr(self.network, "p_base_kW", 1.0))
                if coupling.control_type == "P":
                    # 功率控制的电转热：供水出口温度由耦合功率决定，不构成热回路温度锚点（供潮流物理一致性诊断识别）
                    _pc_sources = getattr(heat_calc, "power_controlled_thermal_sources", None)
                    if _pc_sources is None:
                        _pc_sources = set()
                        heat_calc.power_controlled_thermal_sources = _pc_sources
                    _pc_sources.add(int(source_pos))
                if coupling.control_type == "P":
                    initial_value = (
                        t_return
                        + electric_setpoint * power_scale * coefficient
                        / (source_flow * heat_capacity)
                        if abs(source_flow) > 1.0e-12
                        else supply_temperature_set
                    )
                    controlled_setpoint = electric_setpoint
                else:
                    initial_value = (
                        source_flow
                        * heat_capacity
                        * (supply_temperature_set - t_return)
                        / (power_scale * coefficient)
                    )
                    controlled_setpoint = supply_temperature_set
                energy_scale = max(
                    1.0,
                    abs(electric_setpoint * power_scale * coefficient),
                    abs(
                        source_flow
                        * heat_capacity
                        * (supply_temperature_set - t_return)
                    ),
                )
                plan_pos = len(self.energy_coupling_plans)
                self.energy_coupling_plans.append(
                    SimpleNamespace(
                        coupling=coupling,
                        t1=electric if coupling.t1 == electric_terminal else heat,
                        t2=heat if coupling.t2 == heat_terminal else electric,
                        electric=electric,
                        heat=heat,
                        controlled=(electric if coupling.control_type == "P" else heat),
                        dependent=(heat if coupling.control_type == "P" else electric),
                        adjustable=adjustable,
                        adjustable_kind=adjustable_kind,
                        controlled_setpoint=float(controlled_setpoint),
                        electric_setpoint=float(electric_setpoint),
                        supply_temperature_set=supply_temperature_set,
                        supply_temperature_col=supply_temperature_col,
                        return_temperature_col=return_temperature_col,
                        heat_temperature_eq_row=heat_temperature_eq_row,
                        heat_temperature_is_fixed_state=heat_temperature_is_fixed_state,
                        fixed_temperature_value=fixed_temperature_value,
                        heat_capacity=heat_capacity,
                        power_scale=power_scale,
                        state_col=state_offset + plan_pos,
                        eq_row=eq_offset + plan_pos,
                        normalization=energy_scale,
                        electric_heat=True,
                        gas_heat=False,
                        hydrogen_electric=False,
                        gas_electric=False,
                        steam_electric=False,
                        water_electric=False,
                    )
                )
                released_endpoints.add(key)
                initial.append(float(initial_value))
                continue
            if coupling.is_gas_heat_control:
                gas_terminal = coupling.gas_terminal
                heat_terminal = coupling.heat_terminal
                if gas_terminal is None or heat_terminal is None:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: missing gas or heat endpoint"
                    )
                    continue
                gas, reason = self._resolve_energy_endpoint(
                    gas_terminal,
                    adjustable=coupling.control_type == "T_OUT",
                )
                if gas is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                if coupling.control_type == "FLOW" and gas.kind != "load":
                    gas_net = self.fluid_calcs[gas.domain].network
                    if bool(gas_net.source_is_pressure_controlled[gas.device_pos]):
                        self._add_multi_energy_warning(
                            f"{coupling.table_name}:{coupling.name}: FLOW control requires a flow-controlled gas endpoint"
                        )
                        continue
                heat, reason = self._resolve_energy_endpoint(
                    heat_terminal,
                    adjustable=False,
                )
                if heat is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                if heat.domain != "heat" or heat.kind not in {"source", "storage"}:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: heat endpoint must be a HeatSource or HeatStorage"
                    )
                    continue
                adjustable_kind = (
                    "temperature" if coupling.control_type == "FLOW" else "gas_flow"
                )
                adjustable = heat if adjustable_kind == "temperature" else gas
                key = _norm_released_key(
                    adjustable,
                    "temperature" if adjustable_kind == "temperature" else "flow_power",
                )
                if key in released_endpoints:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: endpoint {key} is already controlled by another coupling"
                    )
                    continue

                heat_calc = self.fluid_calcs["heat"]
                heat_network = heat_calc.network
                source_pos = int(heat.device_pos)
                supply_node = int(heat_network.source_supply_node_pos[source_pos])
                return_node = int(heat_network.source_return_node_pos[source_pos])
                heat_state_slice = self.fluid_state_slices["heat"]
                supply_state_idx = int(heat_network.supply_temperature_state_by_node[supply_node])
                supply_temperature_col = (
                    heat_state_slice.start
                    + heat_calc.base_temperature
                    + supply_state_idx
                )
                return_temperature_col = (
                    heat_state_slice.start
                    + heat_calc.base_temperature
                    + int(heat_network.return_temperature_state_by_node[return_node])
                )
                heat_temperature_eq_row = (
                    self.fluid_eq_slices["heat"].start
                    + heat_calc.hydraulic_state_count
                    + supply_state_idx
                )
                fixed_temp_match = np.flatnonzero(
                    heat_network.fixed_temperature_state_pos == supply_state_idx
                )
                heat_temperature_is_fixed_state = bool(fixed_temp_match.size > 0)
                fixed_temperature_value = (
                    float(heat_network.fixed_temperature[int(fixed_temp_match[0])])
                    if heat_temperature_is_fixed_state
                    else float(heat_network.source_supply_temperature_set[source_pos])
                )
                gas_setpoint = self._energy_endpoint_setpoint(gas)
                heat_flow, _flow_cols, _flow_derivatives = (
                    self._energy_endpoint_value_and_derivative(heat, uncoupled_state)
                )
                t_return = float(uncoupled_state[return_temperature_col])
                supply_temperature_set = float(
                    heat_network.source_supply_temperature_set[source_pos]
                )
                coefficient = float(coupling.g2h_coeff)
                heat_capacity = max(float(heat_network.medium.heat_capacity), 1.0e-12)
                if coupling.control_type == "FLOW":
                    # 燃气流量控制的气转热：供水出口温度由耦合热量决定，不构成热回路温度锚点
                    _pc_sources = getattr(heat_calc, "power_controlled_thermal_sources", None)
                    if _pc_sources is None:
                        _pc_sources = set()
                        heat_calc.power_controlled_thermal_sources = _pc_sources
                    _pc_sources.add(int(source_pos))
                if coupling.control_type == "FLOW":
                    initial_value = (
                        t_return
                        + gas_setpoint * coefficient / (heat_flow * heat_capacity)
                        if abs(heat_flow) > 1.0e-12
                        else supply_temperature_set
                    )
                    controlled_setpoint = gas_setpoint
                else:
                    initial_value = (
                        heat_flow
                        * heat_capacity
                        * (supply_temperature_set - t_return)
                        / coefficient
                    )
                    controlled_setpoint = supply_temperature_set
                energy_scale = max(
                    1.0,
                    abs(gas_setpoint * coefficient),
                    abs(
                        heat_flow
                        * heat_capacity
                        * (supply_temperature_set - t_return)
                    ),
                )
                plan_pos = len(self.energy_coupling_plans)
                self.energy_coupling_plans.append(
                    SimpleNamespace(
                        coupling=coupling,
                        t1=gas if coupling.t1 == gas_terminal else heat,
                        t2=heat if coupling.t2 == heat_terminal else gas,
                        gas=gas,
                        heat=heat,
                        controlled=(gas if coupling.control_type == "FLOW" else heat),
                        dependent=(heat if coupling.control_type == "FLOW" else gas),
                        adjustable=adjustable,
                        adjustable_kind=adjustable_kind,
                        controlled_setpoint=float(controlled_setpoint),
                        gas_setpoint=float(gas_setpoint),
                        supply_temperature_set=supply_temperature_set,
                        supply_temperature_col=supply_temperature_col,
                        return_temperature_col=return_temperature_col,
                        heat_temperature_eq_row=heat_temperature_eq_row,
                        heat_temperature_is_fixed_state=heat_temperature_is_fixed_state,
                        fixed_temperature_value=fixed_temperature_value,
                        heat_capacity=heat_capacity,
                        state_col=state_offset + plan_pos,
                        eq_row=eq_offset + plan_pos,
                        normalization=energy_scale,
                        electric_heat=False,
                        gas_heat=True,
                        hydrogen_electric=False,
                        gas_electric=False,
                        steam_electric=False,
                        water_electric=False,
                    )
                )
                released_endpoints.add(key)
                initial.append(float(initial_value))
                continue
            if (
                coupling.is_hydrogen_electric_control
                or coupling.is_gas_electric_control
                or coupling.is_steam_electric_control
                or coupling.is_water_electric_control
            ):
                dependent_terminal = coupling.dependent_terminal
                controlled_terminal = coupling.controlled_terminal
                if dependent_terminal is None or controlled_terminal is None:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: missing electric or fluid endpoint"
                    )
                    continue
                t1_is_dependent = coupling.t1 == dependent_terminal
                t1, reason = self._resolve_energy_endpoint(
                    coupling.t1,
                    adjustable=t1_is_dependent,
                    allow_missing_fluid_balance=(
                        t1_is_dependent and coupling.t1.domain not in {"ac", "dc"}
                    ),
                )
                if t1 is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                t2, reason = self._resolve_energy_endpoint(
                    coupling.t2,
                    adjustable=not t1_is_dependent,
                    allow_missing_fluid_balance=(
                        not t1_is_dependent and coupling.t2.domain not in {"ac", "dc"}
                    ),
                )
                if t2 is None:
                    self._add_multi_energy_warning(f"{coupling.table_name}:{coupling.name}: {reason}")
                    continue
                dependent = t1 if t1_is_dependent else t2
                controlled = t2 if t1_is_dependent else t1
                if controlled.balance_row < 0 and controlled.domain in {"ac", "dc"}:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: controlled endpoint has no balance row"
                    )
                    continue
                if controlled.domain not in {"ac", "dc"} and controlled.kind != "load":
                    controlled_network = self.fluid_calcs[controlled.domain].network
                    if bool(
                        controlled_network.source_is_pressure_controlled[
                            controlled.device_pos
                        ]
                    ):
                        self._add_multi_energy_warning(
                            f"{coupling.table_name}:{coupling.name}: FLOW control requires a flow-controlled fluid endpoint"
                        )
                        continue
                key = _norm_released_key(dependent, "flow_power")
                if key in released_endpoints:
                    self._add_multi_energy_warning(
                        f"{coupling.table_name}:{coupling.name}: endpoint {key} is already controlled by another coupling"
                    )
                    continue
                controlled_setpoint = self._energy_endpoint_setpoint(controlled)
                power_scale = float(getattr(self.network, "p_base_kW", 1.0))
                steam_enthalpy_col = -1
                condensate_enthalpy = 0.0
                if coupling.is_hydrogen_electric_control:
                    dependent_initial = hydrogen_electric_dependent_value(
                        coupling,
                        controlled_setpoint,
                        power_scale,
                    )
                elif coupling.is_gas_electric_control:
                    dependent_initial = gas_electric_dependent_value(
                        coupling,
                        controlled_setpoint,
                        power_scale,
                    )
                elif coupling.is_water_electric_control:
                    dependent_initial = water_electric_dependent_value(
                        coupling,
                        controlled_setpoint,
                        power_scale,
                    )
                else:
                    steam = t1 if t1.domain == "steam" else t2
                    steam_calc = self.fluid_calcs["steam"]
                    steam_network = steam_calc.network
                    if steam.kind == "load":
                        steam_node = int(
                            steam_network.load_supply_node_pos[steam.device_pos]
                        )
                        condensate_enthalpy = float(
                            steam_network.load_condensate_enthalpy[steam.device_pos]
                        )
                    else:
                        steam_node = int(
                            steam_network.source_supply_node_pos[steam.device_pos]
                        )
                        condensate_enthalpy = float(
                            steam_network.medium.feedwater_enthalpy
                        )
                    steam_enthalpy_col = (
                        self.fluid_state_slices["steam"].start
                        + steam_calc.base_enthalpy
                        + steam_node
                    )
                    dependent_initial = steam_electric_dependent_value(
                        coupling,
                        controlled_setpoint,
                        power_scale,
                        float(uncoupled_state[steam_enthalpy_col]),
                        condensate_enthalpy,
                    )
                if dependent.domain not in {"ac", "dc"} and dependent.balance_row < 0 and not coupling.is_steam_electric_control:
                    self._set_fixed_fluid_endpoint_value(dependent, dependent_initial)
                # steam_electric / gas_electric / hydrogen_electric / water_electric 残差均为 (controlled_value - expected)（pu 或 t/h），
                # 归一化必须采用与残差同量纲的 (dependent_initial)，严禁混用 kW 有名值导致残差缩小 1000~10000 倍假收敛
                normalization = max(1.0, abs(float(dependent_initial)))
                plan_pos = len(self.energy_coupling_plans)
                self.energy_coupling_plans.append(
                    SimpleNamespace(
                        coupling=coupling,
                        t1=t1,
                        t2=t2,
                        controlled=controlled,
                        dependent=dependent,
                        adjustable=dependent,
                        controlled_setpoint=float(controlled_setpoint),
                        state_col=state_offset + plan_pos,
                        eq_row=eq_offset + plan_pos,
                        normalization=normalization,
                        power_scale=power_scale,
                        steam_enthalpy_col=steam_enthalpy_col,
                        condensate_enthalpy=condensate_enthalpy,
                        electric_heat=False,
                        gas_heat=False,
                        hydrogen_electric=coupling.is_hydrogen_electric_control,
                        gas_electric=coupling.is_gas_electric_control,
                        steam_electric=coupling.is_steam_electric_control,
                        water_electric=coupling.is_water_electric_control,
                    )
                )
                released_endpoints.add(key)
                initial.append(float(dependent_initial))
                continue
            t1, t1_adjustable_reason = self._resolve_energy_endpoint(
                coupling.t1,
                adjustable=True,
            )
            t2 = None
            if t1 is not None:
                adjustable = t1
                t2, reason = self._resolve_energy_endpoint(
                    coupling.t2,
                    adjustable=False,
                )
            else:
                t1, reason = self._resolve_energy_endpoint(
                    coupling.t1,
                    adjustable=False,
                )
                t1_is_fixed_hydrogen_storage = bool(
                    t1 is not None
                    and t1.domain == "hydro"
                    and t1.kind == "storage"
                    and self.fluid_calcs["hydro"]
                    .network.source_is_pressure_controlled[t1.device_pos]
                )
                if t1_is_fixed_hydrogen_storage:
                    t2, reason = self._resolve_energy_endpoint(
                        coupling.t2,
                        adjustable=True,
                    )
                    adjustable = t2
                else:
                    adjustable = None
                    reason = t1_adjustable_reason
            if t1 is None or t2 is None or adjustable is None:
                detail = reason or t1_adjustable_reason
                self._add_multi_energy_warning(
                    f"{coupling.table_name}:{coupling.name}: {detail}"
                )
                continue
            key = _norm_released_key(adjustable, "flow_power")
            if key in released_endpoints:
                self._add_multi_energy_warning(
                    f"{coupling.table_name}:{coupling.name}: endpoint {key} is already controlled by another coupling"
                )
                continue
            t1_value, _columns, _derivatives = self._energy_endpoint_value_and_derivative(
                t1,
                uncoupled_state,
            )
            both_fluid = (t1.domain not in {"ac", "dc"}) and (t2.domain not in {"ac", "dc"})
            t1.energy_scale = (
                float(getattr(self.network, "p_base_kW", 1.0))
                if t1.domain in {"ac", "dc"}
                else float(coupling.energy_factor)
            )
            t2.energy_scale = (
                float(getattr(self.network, "p_base_kW", 1.0))
                if t2.domain in {"ac", "dc"}
                else (1.0 if both_fluid else float(coupling.energy_factor))
            )
            t2_value, _columns, _derivatives = self._energy_endpoint_value_and_derivative(
                t2,
                uncoupled_state,
            )
            adjustable_value = t1_value if adjustable is t1 else t2_value
            normalization = max(
                1.0,
                abs(t1_value * t1.energy_scale),
                abs(t2_value * t2.energy_scale),
            )
            plan_pos = len(self.energy_coupling_plans)
            self.energy_coupling_plans.append(
                SimpleNamespace(
                    coupling=coupling,
                    t1=t1,
                    t2=t2,
                    adjustable=adjustable,
                    state_col=state_offset + plan_pos,
                    eq_row=eq_offset + plan_pos,
                    normalization=normalization,
                    electric_heat=False,
                    gas_heat=False,
                    hydrogen_electric=False,
                    gas_electric=False,
                    steam_electric=False,
                    water_electric=False,
                )
            )
            released_endpoints.add(key)
            initial.append(float(adjustable_value))
        return np.asarray(initial, dtype=np.float64)

    def _apply_energy_coupling_terms(
        self,
        x: np.ndarray,
        residual: np.ndarray,
        jacobian,
        *,
        jacobian_format: str,
    ):
        if not self.energy_coupling_plans:
            return jacobian
        rows = []
        cols = []
        data = []
        for plan in self.energy_coupling_plans:
            controlled_value = float(x[plan.state_col])
            if plan.electric_heat:
                electric_base, electric_cols, electric_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.electric, x)
                )
                source_flow, flow_cols, flow_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.heat, x)
                )
                t_return = float(x[plan.return_temperature_col])
                if plan.coupling.control_type == "P":
                    electric_power = plan.electric_setpoint
                    t_out = controlled_value
                    electric_target = plan.electric_setpoint
                else:
                    electric_power = controlled_value
                    t_out = plan.supply_temperature_set
                    electric_target = controlled_value

                if plan.electric.balance_row >= 0:
                    residual[plan.electric.balance_row] += (
                        plan.electric.correction_sign * (electric_target - electric_base)
                    )
                if plan.coupling.control_type == "P":
                    if source_flow <= 1.0e-10:
                        # 零流/反向充热时必须先进入固定出口设定温锚定保护（包含 HeatStorage），
                        # 严禁因 heat_temperature_is_fixed_state=True 绕过零流保护引发严格奇异或非物理负温伪解
                        residual[plan.eq_row] = (t_out - plan.supply_temperature_set) / max(
                            abs(plan.supply_temperature_set), 1.0
                        )
                        if jacobian is not None:
                            if plan.electric.balance_row >= 0:
                                for column, derivative in zip(electric_cols, electric_derivatives):
                                    rows.append(plan.electric.balance_row)
                                    cols.append(int(column))
                                    data.append(-plan.electric.correction_sign * float(derivative))
                            rows.append(plan.eq_row)
                            cols.append(plan.state_col)
                            data.append(1.0 / max(abs(plan.supply_temperature_set), 1.0))
                        continue
                    if getattr(plan, "heat_temperature_is_fixed_state", False):
                        ref_t_fixed = float(getattr(plan, "fixed_temperature_value", plan.supply_temperature_set))
                        boundary_delta = controlled_value - ref_t_fixed
                        residual[plan.heat_temperature_eq_row] -= boundary_delta
                    else:
                        boundary_delta = controlled_value - plan.supply_temperature_set
                        residual[plan.heat_temperature_eq_row] -= source_flow * boundary_delta
                residual[plan.eq_row] = electric_heat_balance_residual(
                    plan.coupling,
                    electric_power,
                    source_flow,
                    t_out,
                    t_return,
                    plan.heat_capacity,
                    plan.power_scale,
                ) / plan.normalization
                if jacobian is None:
                    continue

                if plan.electric.balance_row >= 0:
                    for column, derivative in zip(electric_cols, electric_derivatives):
                        rows.append(plan.electric.balance_row)
                        cols.append(int(column))
                        data.append(-plan.electric.correction_sign * float(derivative))
                    if plan.coupling.control_type == "T_OUT":
                        rows.append(plan.electric.balance_row)
                        cols.append(plan.state_col)
                        data.append(plan.electric.correction_sign)

                if plan.coupling.control_type == "P":
                    if getattr(plan, "heat_temperature_is_fixed_state", False):
                        rows.append(plan.heat_temperature_eq_row)
                        cols.append(plan.state_col)
                        data.append(-1.0)
                    elif source_flow > 1.0e-10:
                        rows.append(plan.heat_temperature_eq_row)
                        cols.append(plan.state_col)
                        data.append(-source_flow)
                        for column, derivative in zip(flow_cols, flow_derivatives):
                            rows.append(plan.heat_temperature_eq_row)
                            cols.append(int(column))
                            data.append(
                                -(controlled_value - plan.supply_temperature_set)
                                * float(derivative)
                            )

                thermal_gap = t_out - t_return
                for column, derivative in zip(flow_cols, flow_derivatives):
                    rows.append(plan.eq_row)
                    cols.append(int(column))
                    data.append(
                        -plan.heat_capacity
                        * thermal_gap
                        * float(derivative)
                        / plan.normalization
                    )
                rows.append(plan.eq_row)
                cols.append(plan.return_temperature_col)
                data.append(source_flow * plan.heat_capacity / plan.normalization)
                rows.append(plan.eq_row)
                cols.append(plan.state_col)
                data.append(
                    -source_flow * plan.heat_capacity / plan.normalization
                    if plan.coupling.control_type == "P"
                    else plan.power_scale
                    * float(plan.coupling.e2h_coeff)
                    / plan.normalization
                )
                continue
            if plan.gas_heat:
                gas_base, gas_cols, gas_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.gas, x)
                )
                heat_flow, flow_cols, flow_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.heat, x)
                )
                t_return = float(x[plan.return_temperature_col])
                if plan.coupling.control_type == "FLOW":
                    gas_flow = plan.gas_setpoint
                    t_out = controlled_value
                    gas_target = plan.gas_setpoint
                else:
                    gas_flow = controlled_value
                    t_out = plan.supply_temperature_set
                    gas_target = controlled_value

                if plan.gas.balance_row >= 0:
                    residual[plan.gas.balance_row] += (
                        plan.gas.correction_sign * (gas_target - gas_base)
                    )
                if plan.coupling.control_type == "FLOW":
                    if heat_flow <= 1.0e-10:
                        # 零流/反向充热时必须先进入固定出口设定温锚定保护（包含 HeatStorage），
                        # 严禁因 heat_temperature_is_fixed_state=True 绕过零流保护引发严格奇异或非物理负温伪解
                        residual[plan.eq_row] = (t_out - plan.supply_temperature_set) / max(
                            abs(plan.supply_temperature_set), 1.0
                        )
                        if jacobian is not None:
                            if plan.gas.balance_row >= 0:
                                for column, derivative in zip(gas_cols, gas_derivatives):
                                    rows.append(plan.gas.balance_row)
                                    cols.append(int(column))
                                    data.append(-plan.gas.correction_sign * float(derivative))
                            rows.append(plan.eq_row)
                            cols.append(plan.state_col)
                            data.append(1.0 / max(abs(plan.supply_temperature_set), 1.0))
                        continue
                    if getattr(plan, "heat_temperature_is_fixed_state", False):
                        ref_t_fixed = float(getattr(plan, "fixed_temperature_value", plan.supply_temperature_set))
                        boundary_delta = controlled_value - ref_t_fixed
                        residual[plan.heat_temperature_eq_row] -= boundary_delta
                    else:
                        boundary_delta = controlled_value - plan.supply_temperature_set
                        residual[plan.heat_temperature_eq_row] -= heat_flow * boundary_delta
                residual[plan.eq_row] = gas_heat_balance_residual(
                    plan.coupling,
                    gas_flow,
                    heat_flow,
                    t_out,
                    t_return,
                    plan.heat_capacity,
                ) / plan.normalization
                if jacobian is None:
                    continue

                if plan.gas.balance_row >= 0:
                    for column, derivative in zip(gas_cols, gas_derivatives):
                        rows.append(plan.gas.balance_row)
                        cols.append(int(column))
                        data.append(-plan.gas.correction_sign * float(derivative))
                    if plan.coupling.control_type == "T_OUT":
                        rows.append(plan.gas.balance_row)
                        cols.append(plan.state_col)
                        data.append(plan.gas.correction_sign)
                if plan.coupling.control_type == "FLOW":
                    if getattr(plan, "heat_temperature_is_fixed_state", False):
                        rows.append(plan.heat_temperature_eq_row)
                        cols.append(plan.state_col)
                        data.append(-1.0)
                    elif heat_flow > 1.0e-10:
                        rows.append(plan.heat_temperature_eq_row)
                        cols.append(plan.state_col)
                        data.append(-heat_flow)
                        for column, derivative in zip(flow_cols, flow_derivatives):
                            rows.append(plan.heat_temperature_eq_row)
                            cols.append(int(column))
                            data.append(
                                -(controlled_value - plan.supply_temperature_set)
                                * float(derivative)
                            )
                thermal_gap = t_out - t_return
                for column, derivative in zip(flow_cols, flow_derivatives):
                    rows.append(plan.eq_row)
                    cols.append(int(column))
                    data.append(
                        -plan.heat_capacity
                        * thermal_gap
                        * float(derivative)
                        / plan.normalization
                    )
                rows.append(plan.eq_row)
                cols.append(plan.return_temperature_col)
                data.append(heat_flow * plan.heat_capacity / plan.normalization)
                rows.append(plan.eq_row)
                cols.append(plan.state_col)
                data.append(
                    -heat_flow * plan.heat_capacity / plan.normalization
                    if plan.coupling.control_type == "FLOW"
                    else float(plan.coupling.g2h_coeff) / plan.normalization
                )
                continue
            if plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric:
                controlled_base, controlled_cols, controlled_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.controlled, x)
                )
                controlled_correction = plan.controlled_setpoint - controlled_base
                if plan.controlled.balance_row >= 0:
                    residual[plan.controlled.balance_row] += (
                        plan.controlled.correction_sign * controlled_correction
                    )
                dependent_base, dependent_cols, dependent_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.dependent, x)
                )
                dependent_correction = controlled_value - dependent_base
                if plan.dependent.balance_row >= 0:
                    residual[plan.dependent.balance_row] += (
                        plan.dependent.correction_sign * dependent_correction
                    )
                if plan.hydrogen_electric:
                    expected = hydrogen_electric_dependent_value(
                        plan.coupling,
                        plan.controlled_setpoint,
                        plan.power_scale,
                    )
                    residual[plan.eq_row] = (
                        controlled_value - expected
                    ) / plan.normalization
                elif plan.gas_electric:
                    expected = gas_electric_dependent_value(
                        plan.coupling,
                        plan.controlled_setpoint,
                        plan.power_scale,
                    )
                    residual[plan.eq_row] = (
                        controlled_value - expected
                    ) / plan.normalization
                elif plan.water_electric:
                    expected = water_electric_dependent_value(
                        plan.coupling,
                        plan.controlled_setpoint,
                        plan.power_scale,
                    )
                    residual[plan.eq_row] = (
                        controlled_value - expected
                    ) / plan.normalization
                else:
                    steam_enthalpy = float(x[plan.steam_enthalpy_col])
                    try:
                        expected = steam_electric_dependent_value(
                            plan.coupling,
                            plan.controlled_setpoint,
                            plan.power_scale,
                            steam_enthalpy,
                            plan.condensate_enthalpy,
                        )
                    except ValueError:
                        # 试探步比焓短暂跌穿凝结水焓时返回 NaN，让线搜索减半或 LM 回退安全收缩
                        residual[plan.eq_row] = np.nan
                        continue
                    residual[plan.eq_row] = (
                        controlled_value - expected
                    ) / plan.normalization
                if jacobian is None:
                    continue
                for endpoint, columns, derivatives in (
                    (plan.controlled, controlled_cols, controlled_derivatives),
                    (plan.dependent, dependent_cols, dependent_derivatives),
                ):
                    if endpoint.balance_row < 0:
                        continue
                    for column, derivative in zip(columns, derivatives):
                        rows.append(endpoint.balance_row)
                        cols.append(int(column))
                        data.append(-endpoint.correction_sign * float(derivative))
                if plan.dependent.balance_row >= 0:
                    rows.append(plan.dependent.balance_row)
                    cols.append(plan.state_col)
                    data.append(plan.dependent.correction_sign)
                rows.append(plan.eq_row)
                cols.append(plan.state_col)
                if not plan.steam_electric:
                    data.append(1.0 / plan.normalization)
                else:
                    enthalpy_gap = (
                        float(x[plan.steam_enthalpy_col])
                        - plan.condensate_enthalpy
                    )
                    safe_gap = (
                        enthalpy_gap
                        if abs(enthalpy_gap) > 1.0e-9
                        else (1.0e-9 if enthalpy_gap >= 0.0 else -1.0e-9)
                    )
                    expected = steam_electric_dependent_value(
                        plan.coupling,
                        plan.controlled_setpoint,
                        plan.power_scale,
                        float(x[plan.steam_enthalpy_col]),
                        plan.condensate_enthalpy,
                    )
                    data.append(1.0 / plan.normalization)
                    rows.append(plan.eq_row)
                    cols.append(plan.steam_enthalpy_col)
                    enthalpy_derivative = (
                        expected / safe_gap
                        if plan.coupling.control_type == "P"
                        else -expected / safe_gap
                    )
                    data.append(enthalpy_derivative / plan.normalization)
                    # 定压蒸汽源节点（balance_row < 0）上的耦合流量增量已直接注入蒸汽水力-热力系统：
                    # 补齐压控源分摊流量变化对节点混合比焓方程的精确解析偏导 dF_h / d(state_col)
                    if (
                        plan.dependent.domain == "steam"
                        and plan.dependent.balance_row < 0
                        and "steam" in self.fluid_calcs
                        and "steam" in self.fluid_eq_slices
                    ):
                        steam_calc_j = self.fluid_calcs["steam"]
                        steam_net_j = steam_calc_j.network
                        if plan.dependent.kind == "load":
                            node_p_j = int(steam_net_j.load_node_pos[int(plan.dependent.device_pos)])
                            sign_dj = 1.0
                        elif plan.dependent.kind in {"source", "storage"}:
                            node_p_j = int(steam_net_j.source_node_pos[int(plan.dependent.device_pos)])
                            sign_dj = -1.0
                        else:
                            node_p_j = -1
                            sign_dj = 0.0
                        if node_p_j >= 0 and sign_dj != 0.0:
                            ps_all_j = np.flatnonzero(steam_net_j.source_is_pressure_controlled).astype(np.int64)
                            if steam_net_j.pressure_source_groups:
                                grp_set_j = {
                                    int(sp_g)
                                    for grp_arr_j in steam_net_j.pressure_source_groups
                                    for sp_g in np.asarray(grp_arr_j, dtype=np.int64).tolist()
                                }
                                ps_all_j = np.asarray([sp for sp in ps_all_j.tolist() if sp not in grp_set_j], dtype=np.int64)
                            pos_node_j = ps_all_j[steam_net_j.source_node_pos[ps_all_j] == node_p_j] if ps_all_j.size else np.empty(0, dtype=np.int64)
                            if pos_node_j.size:
                                steam_st_j = x[self.fluid_state_slices["steam"]]
                                _, ef_j, _ = steam_calc_j._state_potential_and_flow(steam_st_j, return_derivative=False)
                                neb_j = np.asarray(steam_net_j.incidence @ ef_j, dtype=np.float64)
                                # 含所有同节点定压蒸汽-电耦合增量的当前净需求目标
                                net_dem_j = float(steam_net_j.demand[node_p_j])
                                net_fix_j = float(steam_net_j.fixed_injection[node_p_j])
                                for p_other in self.energy_coupling_plans:
                                    if p_other.steam_electric and p_other.dependent.domain == "steam" and p_other.dependent.balance_row < 0:
                                        if p_other.dependent.kind == "load" and int(steam_net_j.load_node_pos[int(p_other.dependent.device_pos)]) == node_p_j:
                                            base_o = float(steam_net_j.load_flow_set[int(p_other.dependent.device_pos)])
                                            net_dem_j += float(x[p_other.state_col]) - base_o
                                        elif p_other.dependent.kind in {"source", "storage"} and int(steam_net_j.source_node_pos[int(p_other.dependent.device_pos)]) == node_p_j:
                                            base_o = float(steam_net_j.source_flow_set[int(p_other.dependent.device_pos)])
                                            net_fix_j += float(x[p_other.state_col]) - base_o
                                tgt_j = float(net_dem_j - net_fix_j - neb_j[node_p_j])
                                alloc_j, shares_j = steam_calc_j._allocation_shares(
                                    steam_net_j.source_flow_set[pos_node_j],
                                    tgt_j,
                                    steam_net_j.source_flow_min[pos_node_j],
                                    steam_net_j.source_flow_max[pos_node_j],
                                    steam_net_j.source_alpha[pos_node_j],
                                )
                                h_eq_row_j = self.fluid_eq_slices["steam"].stop - len(steam_net_j.nodes) + node_p_j
                                h_node_j = float(x[plan.steam_enthalpy_col])
                                deriv_h_q = 0.0
                                for loc_k, sp_k in enumerate(pos_node_j.tolist()):
                                    if float(alloc_j[loc_k]) > 1.0e-12:
                                        deriv_h_q += sign_dj * float(shares_j[loc_k]) * (h_node_j - float(steam_net_j.source_enthalpy_set[sp_k]))
                                if abs(deriv_h_q) > 0.0:
                                    rows.append(h_eq_row_j)
                                    cols.append(plan.state_col)
                                    data.append(deriv_h_q)
                continue
            base_value, base_cols, base_derivatives = (
                self._energy_endpoint_value_and_derivative(plan.adjustable, x)
            )
            correction = controlled_value - base_value
            residual[plan.adjustable.balance_row] += (
                plan.adjustable.correction_sign * correction
            )
            if jacobian is not None:
                rows.append(plan.adjustable.balance_row)
                cols.append(plan.state_col)
                data.append(plan.adjustable.correction_sign)
                for column, derivative in zip(base_cols, base_derivatives):
                    rows.append(plan.adjustable.balance_row)
                    cols.append(int(column))
                    data.append(
                        -plan.adjustable.correction_sign * float(derivative)
                    )

            if plan.adjustable is plan.t1:
                t1_value = controlled_value
                t2_value, other_cols, other_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.t2, x)
                )
            else:
                t1_value, other_cols, other_derivatives = (
                    self._energy_endpoint_value_and_derivative(plan.t1, x)
                )
                t2_value = controlled_value
            efficiency = float(plan.coupling.efficiency)
            residual[plan.eq_row] = (
                abs(t2_value) * plan.t2.energy_scale
                - efficiency * abs(t1_value) * plan.t1.energy_scale
            ) / plan.normalization
            if jacobian is None:
                continue
            rows.append(plan.eq_row)
            cols.append(plan.state_col)
            if plan.adjustable is plan.t1:
                controlled_sign = 1.0 if t1_value >= 0.0 else -1.0
                data.append(
                    -efficiency
                    * controlled_sign
                    * plan.t1.energy_scale
                    / plan.normalization
                )
                other_scale = plan.t2.energy_scale
                other_sign = 1.0 if t2_value >= 0.0 else -1.0
            else:
                controlled_sign = 1.0 if t2_value >= 0.0 else -1.0
                data.append(
                    controlled_sign
                    * plan.t2.energy_scale
                    / plan.normalization
                )
                other_scale = -efficiency * plan.t1.energy_scale
                other_sign = 1.0 if t1_value >= 0.0 else -1.0
            for column, derivative in zip(other_cols, other_derivatives):
                rows.append(plan.eq_row)
                cols.append(int(column))
                data.append(
                    other_sign
                    * other_scale
                    * float(derivative)
                    / plan.normalization
                )

        if jacobian is None or not rows:
            return jacobian
        correction = coo_matrix(
            (
                np.asarray(data, dtype=np.float64),
                (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(self.total_eq, self.total_vars),
        )
        jacobian = jacobian + correction.asformat(jacobian_format)
        return jacobian.asformat(jacobian_format)

    def _apply_final_energy_endpoint_value(self, endpoint, value, ac_result, dc_result) -> None:
        value = float(value)
        if endpoint.domain in {"ac", "dc"}:
            result = ac_result if endpoint.domain == "ac" else dc_result
            if isinstance(result, dict) and endpoint.table_key in result:
                res_tbl = result[endpoint.table_key]
                old_p = float(res_tbl[endpoint.row, endpoint.columns["p"]])
                res_tbl[endpoint.row, endpoint.columns["p"]] = value
                # 同步刷新耦合电侧端点的电流幅值（绝不原地篡改调用方原始 PPC 输入表）
                if "current" in endpoint.columns and "bus" in result:
                    node_col = endpoint.columns.get("node")
                    if node_col is not None:
                        node_id = int(res_tbl[endpoint.row, node_col])
                        bus_tbl = result["bus"]
                        bus_idx_col = AC_BUS_COLS["idx"] if endpoint.domain == "ac" else DC_BUS_COLS["idx"]
                        bus_v_col = AC_BUS_COLS["voltage"] if endpoint.domain == "ac" else DC_BUS_COLS["voltage"]
                        matches = np.flatnonzero(bus_tbl[:, bus_idx_col].astype(np.int64, copy=False) == node_id)
                        if matches.size:
                            vm = float(bus_tbl[int(matches[0]), bus_v_col])
                            if vm > 1.0e-6:
                                if endpoint.domain == "dc":
                                    # 直流电流保持有符号约定 I = P / V
                                    res_tbl[endpoint.row, endpoint.columns["current"]] = float(value / vm)
                                else:
                                    q_val = float(res_tbl[endpoint.row, endpoint.columns["q"]]) if "q" in endpoint.columns else 0.0
                                    res_tbl[endpoint.row, endpoint.columns["current"]] = float(np.hypot(value, q_val) / vm)
                # 同步修正同母线（含经闭合开关/零阻抗支路合并后的拓扑母线）Slack 发电机的平衡有功及电流，确保节点功率严格守恒
                delta_p = value - old_p
                if abs(delta_p) > 1.0e-12 and "gen" in result and "bus" in result:
                    node_col = endpoint.columns.get("node")
                    calc = self.ac_calc if endpoint.domain == "ac" else self.dc_calc
                    if node_col is not None and calc is not None:
                        node_id = int(res_tbl[endpoint.row, node_col])
                        gen_tbl = result["gen"]
                        gen_cols = AC_GEN_COLS if endpoint.domain == "ac" else DC_GEN_COLS
                        bus_tbl = result["bus"]
                        bus_idx_col = AC_BUS_COLS["idx"] if endpoint.domain == "ac" else DC_BUS_COLS["idx"]
                        bus_v_col = AC_BUS_COLS["voltage"] if endpoint.domain == "ac" else DC_BUS_COLS["voltage"]
                        # 解析与 node_id 同属同一拓扑合并母线的全部原始节点 ID 集合
                        same_bus_node_ids = {node_id}
                        calc_ppc = getattr(calc, "ppc", None)
                        topo_dom = (
                            calc_ppc.get("_topology_arrays")
                            if isinstance(calc_ppc, dict)
                            else None
                        )
                        if topo_dom is None:
                            topo_dom = (getattr(self.network, "ppc", {}) or {}).get(endpoint.domain, {}).get("_topology_arrays")
                        if topo_dom is not None and hasattr(topo_dom, "node_ids") and hasattr(topo_dom, "node_to_bus_pos"):
                            t_nids = np.asarray(topo_dom.node_ids, dtype=np.int64)
                            t_bpos = np.asarray(topo_dom.node_to_bus_pos, dtype=np.int64)
                            m_nid = np.flatnonzero(t_nids == node_id)
                            if m_nid.size and t_bpos[int(m_nid[0])] >= 0:
                                target_bp = int(t_bpos[int(m_nid[0])])
                                same_bus_node_ids = {int(v) for v in t_nids[t_bpos == target_bp].tolist()}
                        gen_node_ids = gen_tbl[:, gen_cols["node"]].astype(np.int64, copy=False)
                        on_same_bus = (
                            np.isin(gen_node_ids, np.asarray(list(same_bus_node_ids), dtype=np.int64))
                            if len(same_bus_node_ids) > 1
                            else (gen_node_ids == node_id)
                        )
                        # 负荷增加 (+delta_p) 时同母线平衡机需多发 +delta_p；非平衡机发电增加 (+delta_p) 时平衡机少发 -delta_p
                        slack_sign = 1.0 if endpoint.kind == "load" else -1.0
                        if endpoint.domain == "ac":
                            auto_slack_rows = set()
                            if self.ac_calc is not None and getattr(self.ac_calc, "ppc_auto_slack_mask", None) is not None:
                                auto_rows_arr = self.ac_calc.ppc_gen_rows[np.asarray(self.ac_calc.ppc_auto_slack_mask, dtype=bool)]
                                auto_slack_rows = {int(r) for r in auto_rows_arr.tolist()}
                            is_slack_ctrl = (
                                gen_tbl[:, gen_cols["control_type"]].astype(np.int64, copy=False) == AC_CTRL_SLACK
                            )
                            if auto_slack_rows:
                                is_auto_mask = np.isin(np.arange(gen_tbl.shape[0], dtype=np.int64), list(auto_slack_rows))
                                is_slack_ctrl = is_slack_ctrl | is_auto_mask
                            slack_rows = np.flatnonzero(
                                on_same_bus
                                & (gen_tbl[:, gen_cols["run_stat"]] == 1)
                                & is_slack_ctrl
                            )
                        else:
                            slack_rows = np.flatnonzero(
                                on_same_bus
                                & (gen_tbl[:, gen_cols["run_stat"]] == 1)
                                & (gen_tbl[:, gen_cols["control_type"]].astype(np.int64, copy=False) == DC_CTRL_V)
                            )
                        if endpoint.kind in {"source", "gen"}:
                            slack_rows = slack_rows[slack_rows != endpoint.row]
                        if slack_rows.size:
                            from lfcore.common import allocate_limited_residual, optional_ppc_vector

                            matches = np.flatnonzero(bus_tbl[:, bus_idx_col].astype(np.int64, copy=False) == node_id)
                            vm = float(bus_tbl[int(matches[0]), bus_v_col]) if matches.size else 1.0
                            cur_sp = gen_tbl[slack_rows, gen_cols["p"]].astype(np.float64, copy=True)
                            target_sp = float(np.sum(cur_sp)) + slack_sign * delta_p
                            if endpoint.domain == "dc":
                                dc_ppc_ref = getattr(self.dc_calc, "ppc", None) if self.dc_calc is not None else self._dc_ppc
                                p_lo = optional_ppc_vector(dc_ppc_ref, "_gen_p_min", gen_tbl.shape[0])[slack_rows]
                                p_hi = optional_ppc_vector(dc_ppc_ref, "_gen_p_max", gen_tbl.shape[0])[slack_rows]
                                alphas = optional_ppc_vector(dc_ppc_ref, "_gen_alpha", gen_tbl.shape[0], default=1.0)[slack_rows]
                            else:
                                ac_ppc_ref = getattr(self.ac_calc, "ppc", None) if self.ac_calc is not None else self._ac_ppc
                                p_lo = optional_ppc_vector(ac_ppc_ref, "_gen_p_min", gen_tbl.shape[0])[slack_rows]
                                p_hi = (
                                    gen_tbl[slack_rows, gen_cols["p_max"]].astype(np.float64, copy=False)
                                    if "p_max" in gen_cols
                                    else np.full(slack_rows.size, np.inf, dtype=np.float64)
                                )
                                alphas = (
                                    gen_tbl[slack_rows, gen_cols["alpha"]].astype(np.float64, copy=False)
                                    if "alpha" in gen_cols
                                    else np.ones(slack_rows.size, dtype=np.float64)
                                )
                            alloc_sp = allocate_limited_residual(
                                cur_sp,
                                target_sp,
                                lower=p_lo,
                                upper=p_hi,
                                alpha=alphas,
                            )
                            for s_row, new_sp in zip(slack_rows.tolist(), alloc_sp.tolist()):
                                gen_tbl[s_row, gen_cols["p"]] = float(new_sp)
                                if "current" in gen_cols and vm > 1.0e-6:
                                    if endpoint.domain == "dc":
                                        gen_tbl[s_row, gen_cols["current"]] = float(new_sp / vm)
                                    else:
                                        sq = float(gen_tbl[s_row, gen_cols["q"]]) if "q" in gen_cols else 0.0
                                        gen_tbl[s_row, gen_cols["current"]] = float(np.hypot(new_sp, sq) / vm)
            return

        calc = self.fluid_calcs[endpoint.domain]
        result = calc.lf_result
        network = calc.network
        if endpoint.kind == "load":
            pos_ld = int(endpoint.device_pos)
            old_ld_flow = (
                float(result.arrays["load_flow"][pos_ld])
                if ("load_flow" in result.arrays and pos_ld < len(result.arrays["load_flow"]))
                else float(network.load_flow_set[pos_ld])
            )
            if "load_flow" in result.arrays:
                result.arrays["load_flow"][pos_ld] = value
            new_ld_hp = None
            if network.steam and getattr(calc, "enthalpy", None) is not None and calc.enthalpy.size > int(network.load_node_pos[pos_ld]):
                h_node = float(calc.enthalpy[int(network.load_node_pos[pos_ld])])
                h_cond = float(network.load_condensate_enthalpy[pos_ld])
                # 蒸汽流量 t/h、比焓 kJ/kg、热功率 kW：Q = m_dot * Δh / 3.6
                new_ld_hp = float(value * (h_node - h_cond) / 3.6)
            elif network.thermal and getattr(calc, "supply_temperature", None) is not None and getattr(calc, "return_temperature", None) is not None:
                ts_ld = float(calc.supply_temperature[int(network.load_supply_node_pos[pos_ld])])
                tr_ld = float(calc.return_temperature[int(network.load_return_node_pos[pos_ld])])
                new_ld_hp = float(value * float(network.medium.heat_capacity) * (ts_ld - tr_ld))
            if new_ld_hp is not None and "load_heat_power" in result.arrays:
                result.arrays["load_heat_power"][pos_ld] = new_ld_hp
            name = str(network.load_name[pos_ld])
            if name in result.loads:
                result.loads[name].flow = value
                if new_ld_hp is not None:
                    result.loads[name].heat_power = new_ld_hp
            # 辅助函数：将同节点净缺口增量按 alpha 与流量限幅精确分配到同节点压控源并同步写回热功率
            def _adjust_colocated_pressure_sources(node_pos_adj: int, delta_demand: float, exclude_src_pos: int = -1) -> None:
                p_mask = (network.source_node_pos == node_pos_adj) & network.source_is_pressure_controlled
                if exclude_src_pos >= 0 and exclude_src_pos < p_mask.size:
                    p_mask = p_mask.copy()
                    p_mask[exclude_src_pos] = False
                p_srcs = np.flatnonzero(p_mask)
                if p_srcs.size == 0:
                    return
                cur_sf = np.asarray(calc.source_flow[p_srcs], dtype=np.float64)
                target_total = float(np.sum(cur_sf)) + float(delta_demand)
                new_sf_vec = allocate_limited_residual(
                    cur_sf,
                    target_total,
                    lower=network.source_flow_min[p_srcs],
                    upper=network.source_flow_max[p_srcs],
                    alpha=network.source_alpha[p_srcs],
                )
                for sp_i, new_sf_val in zip(p_srcs.tolist(), new_sf_vec.tolist()):
                    new_sf = float(new_sf_val)
                    calc.source_flow[sp_i] = new_sf
                    if "source_flow" in result.arrays:
                        result.arrays["source_flow"][sp_i] = new_sf
                    new_sp_hp = None
                    if network.steam and getattr(calc, "enthalpy", None) is not None and calc.enthalpy.size > int(network.source_node_pos[sp_i]):
                        fw = float(network.medium.feedwater_enthalpy)
                        hs = float(network.source_enthalpy_set[sp_i]) if new_sf >= 0.0 else float(calc.enthalpy[int(network.source_node_pos[sp_i])])
                        new_sp_hp = float(new_sf * (hs - fw) / 3.6)
                    elif network.thermal and getattr(calc, "supply_temperature", None) is not None and getattr(calc, "return_temperature", None) is not None:
                        ts_sp_set = float(network.source_supply_temperature_set[sp_i]) if sp_i < len(network.source_supply_temperature_set) else float("nan")
                        ts_sp = (
                            ts_sp_set
                            if (new_sf >= 0.0 and np.isfinite(ts_sp_set))
                            else float(calc.supply_temperature[int(network.source_supply_node_pos[sp_i])])
                        )
                        tr_sp = float(calc.return_temperature[int(network.source_return_node_pos[sp_i])])
                        if new_sf < -1.0e-10 and calc._reverse_source_returns_to_return_circuit(sp_i):
                            tr_sp = float(network.source_return_temperature_set[sp_i])
                        new_sp_hp = float(new_sf * float(network.medium.heat_capacity) * (ts_sp - tr_sp))
                    if new_sp_hp is not None:
                        if "source_heat_power" in result.arrays:
                            result.arrays["source_heat_power"][sp_i] = new_sp_hp
                        if bool(network.source_is_storage[sp_i]) and "storage_heat_power" in result.arrays:
                            st_rows_sp = np.flatnonzero(network.storage_source_pos == sp_i)
                            if st_rows_sp.size:
                                result.arrays["storage_heat_power"][int(st_rows_sp[0])] = new_sp_hp
                    if bool(network.source_is_storage[sp_i]) and "storage_flow" in result.arrays:
                        st_rows_sp = np.flatnonzero(network.storage_source_pos == sp_i)
                        if st_rows_sp.size:
                            result.arrays["storage_flow"][int(st_rows_sp[0])] = new_sf
                    s_nm = str(network.source_name[sp_i])
                    s_col = result.storages if bool(network.source_is_storage[sp_i]) else result.sources
                    if s_nm in s_col:
                        s_col[s_nm].flow = new_sf
                        if new_sp_hp is not None:
                            s_col[s_nm].heat_power = new_sp_hp

            # 若该负荷与压控源同节点（balance_row < 0），负荷流量变化增量由同节点压控源按限幅分配承担；
            # 若为 steam_electric 耦合，则该增量已在 commit_state 前的蒸汽水力-热力联立中精确计入 source_flow 与比焓，禁止二次重复叠加
            delta_ld = float(value) - old_ld_flow
            already_in_steam_commit = bool(
                network.steam
                and any(
                    getattr(p_ck, "steam_electric", False)
                    and getattr(p_ck, "dependent", None) is endpoint
                    for p_ck in getattr(self, "energy_coupling_plans", ())
                )
            )
            if endpoint.balance_row < 0 and abs(delta_ld) > 1.0e-12 and not already_in_steam_commit:
                _adjust_colocated_pressure_sources(int(network.load_node_pos[pos_ld]), delta_ld)
            return

        pos_src = int(endpoint.device_pos)
        old_src_flow = float(calc.source_flow[pos_src])
        calc.source_flow[pos_src] = value
        if "source_flow" in result.arrays:
            result.arrays["source_flow"][pos_src] = value
        storage_rows = (
            np.flatnonzero(network.storage_source_pos == pos_src)
            if endpoint.kind == "storage"
            else np.empty(0, dtype=np.int64)
        )
        if endpoint.kind == "storage" and "storage_flow" in result.arrays and storage_rows.size:
            result.arrays["storage_flow"][int(storage_rows[0])] = value
        new_src_hp = None
        if network.steam and getattr(calc, "enthalpy", None) is not None and calc.enthalpy.size > int(network.source_node_pos[pos_src]):
            feedwater = float(network.medium.feedwater_enthalpy)
            h_src = float(network.source_enthalpy_set[pos_src]) if value >= 0.0 else float(calc.enthalpy[int(network.source_node_pos[pos_src])])
            new_src_hp = float(value * (h_src - feedwater) / 3.6)
        elif network.thermal and getattr(calc, "supply_temperature", None) is not None and getattr(calc, "return_temperature", None) is not None:
            # 正向热源优先按自身出口供水设定温计算热功率，与 fluid_lf.py._write_back 严格同口径
            ts_set_src = (
                float(network.source_supply_temperature_set[pos_src])
                if pos_src < len(network.source_supply_temperature_set)
                else float("nan")
            )
            ts_src = (
                ts_set_src
                if (value >= 0.0 and np.isfinite(ts_set_src))
                else float(calc.supply_temperature[int(network.source_supply_node_pos[pos_src])])
            )
            tr_src = float(calc.return_temperature[int(network.source_return_node_pos[pos_src])])
            if value < -1.0e-10 and calc._reverse_source_returns_to_return_circuit(pos_src):
                tr_src = float(network.source_return_temperature_set[pos_src])
            new_src_hp = float(value * float(network.medium.heat_capacity) * (ts_src - tr_src))
        if new_src_hp is not None:
            if "source_heat_power" in result.arrays:
                result.arrays["source_heat_power"][pos_src] = new_src_hp
            if endpoint.kind == "storage" and "storage_heat_power" in result.arrays and storage_rows.size:
                result.arrays["storage_heat_power"][int(storage_rows[0])] = new_src_hp
        collection = result.storages if endpoint.kind == "storage" else result.sources
        name = str(network.source_name[pos_src])
        if name in collection:
            collection[name].flow = value
            if new_src_hp is not None:
                collection[name].heat_power = new_src_hp
        # 若从属流量源与同节点压控源并列（balance_row < 0），流量源注入增加量需从同节点其他压控源扣减以严守节点流量守恒；
        # 若为 steam_electric 耦合，该增量已在蒸汽水力-热力联立 commit_state 中计入，严禁二次重复扣减
        delta_src = float(value) - old_src_flow
        already_in_steam_commit_src = bool(
            network.steam
            and any(
                getattr(p_ck, "steam_electric", False)
                and getattr(p_ck, "dependent", None) is endpoint
                for p_ck in getattr(self, "energy_coupling_plans", ())
            )
        )
        if endpoint.balance_row < 0 and abs(delta_src) > 1.0e-12 and not already_in_steam_commit_src:
            src_node = int(network.source_node_pos[pos_src])
            p_mask_s = (network.source_node_pos == src_node) & network.source_is_pressure_controlled
            if 0 <= pos_src < p_mask_s.size:
                p_mask_s = p_mask_s.copy()
                p_mask_s[pos_src] = False
            p_srcs_s = np.flatnonzero(p_mask_s)
            if p_srcs_s.size > 0:
                cur_sf_s = np.asarray(calc.source_flow[p_srcs_s], dtype=np.float64)
                target_total_s = float(np.sum(cur_sf_s)) - delta_src
                new_sf_s_vec = allocate_limited_residual(
                    cur_sf_s,
                    target_total_s,
                    lower=network.source_flow_min[p_srcs_s],
                    upper=network.source_flow_max[p_srcs_s],
                    alpha=network.source_alpha[p_srcs_s],
                )
                for sp_i, new_sf_val in zip(p_srcs_s.tolist(), new_sf_s_vec.tolist()):
                    new_sf = float(new_sf_val)
                    calc.source_flow[sp_i] = new_sf
                    if "source_flow" in result.arrays:
                        result.arrays["source_flow"][sp_i] = new_sf
                    new_sp_hp = None
                    if network.steam and getattr(calc, "enthalpy", None) is not None and calc.enthalpy.size > int(network.source_node_pos[sp_i]):
                        fw = float(network.medium.feedwater_enthalpy)
                        hs = float(network.source_enthalpy_set[sp_i]) if new_sf >= 0.0 else float(calc.enthalpy[int(network.source_node_pos[sp_i])])
                        new_sp_hp = float(new_sf * (hs - fw) / 3.6)
                    elif network.thermal and getattr(calc, "supply_temperature", None) is not None and getattr(calc, "return_temperature", None) is not None:
                        ts_sp_set = float(network.source_supply_temperature_set[sp_i]) if sp_i < len(network.source_supply_temperature_set) else float("nan")
                        ts_sp = (
                            ts_sp_set
                            if (new_sf >= 0.0 and np.isfinite(ts_sp_set))
                            else float(calc.supply_temperature[int(network.source_supply_node_pos[sp_i])])
                        )
                        tr_sp = float(calc.return_temperature[int(network.source_return_node_pos[sp_i])])
                        if new_sf < -1.0e-10 and calc._reverse_source_returns_to_return_circuit(sp_i):
                            tr_sp = float(network.source_return_temperature_set[sp_i])
                        new_sp_hp = float(new_sf * float(network.medium.heat_capacity) * (ts_sp - tr_sp))
                    if new_sp_hp is not None:
                        if "source_heat_power" in result.arrays:
                            result.arrays["source_heat_power"][sp_i] = new_sp_hp
                        if bool(network.source_is_storage[sp_i]) and "storage_heat_power" in result.arrays:
                            st_rows_sp = np.flatnonzero(network.storage_source_pos == sp_i)
                            if st_rows_sp.size:
                                result.arrays["storage_heat_power"][int(st_rows_sp[0])] = new_sp_hp
                    if bool(network.source_is_storage[sp_i]) and "storage_flow" in result.arrays:
                        st_rows_sp = np.flatnonzero(network.storage_source_pos == sp_i)
                        if st_rows_sp.size:
                            result.arrays["storage_flow"][int(st_rows_sp[0])] = new_sf
                    s_nm = str(network.source_name[sp_i])
                    s_col = result.storages if bool(network.source_is_storage[sp_i]) else result.sources
                    if s_nm in s_col:
                        s_col[s_nm].flow = new_sf
                        if new_sp_hp is not None:
                            s_col[s_nm].heat_power = new_sp_hp

    def _apply_final_coupling_endpoint_controls(self, ac_result, dc_result) -> None:
        for plan in self.energy_coupling_plans:
            if plan.electric_heat:
                electric_power = (
                    plan.electric_setpoint
                    if plan.coupling.control_type == "P"
                    else float(self.x[plan.state_col])
                )
                t_out = (
                    float(self.x[plan.state_col])
                    if plan.coupling.control_type == "P"
                    else plan.supply_temperature_set
                )
                self._apply_final_energy_endpoint_value(
                    plan.electric,
                    electric_power,
                    ac_result,
                    dc_result,
                )
                heat_calc = self.fluid_calcs["heat"]
                heat_result = heat_calc.lf_result
                source_pos = int(plan.heat.device_pos)
                if heat_result is not None:
                    heat_result.arrays.setdefault(
                        "source_t_out",
                        np.full(
                            len(heat_calc.network.sources),
                            np.nan,
                            dtype=np.float64,
                        ),
                    )[source_pos] = t_out
                    sf_e = float(heat_calc.source_flow[source_pos])
                    tr_e = float(heat_calc.return_temperature[int(heat_calc.network.source_return_node_pos[source_pos])])
                    if sf_e < -1.0e-10 and heat_calc._reverse_source_returns_to_return_circuit(source_pos):
                        tr_e = float(heat_calc.network.source_return_temperature_set[source_pos])
                    hp_e = float(sf_e * float(heat_calc.network.medium.heat_capacity) * (t_out - tr_e)) if sf_e > 1.0e-10 else None
                    if hp_e is not None:
                        if "source_heat_power" in heat_result.arrays:
                            heat_result.arrays["source_heat_power"][source_pos] = hp_e
                        st_rows_e = np.flatnonzero(heat_calc.network.storage_source_pos == source_pos)
                        if plan.heat.kind == "storage" and "storage_heat_power" in heat_result.arrays and st_rows_e.size:
                            heat_result.arrays["storage_heat_power"][int(st_rows_e[0])] = hp_e
                    source_name = str(heat_calc.network.source_name[source_pos])
                    collection = (
                        heat_result.storages
                        if plan.heat.kind == "storage"
                        else heat_result.sources
                    )
                    if source_name in collection:
                        collection[source_name].t_out = t_out
                        if hp_e is not None:
                            collection[source_name].heat_power = hp_e
                continue
            if plan.gas_heat:
                gas_flow = (
                    plan.gas_setpoint
                    if plan.coupling.control_type == "FLOW"
                    else float(self.x[plan.state_col])
                )
                t_out = (
                    float(self.x[plan.state_col])
                    if plan.coupling.control_type == "FLOW"
                    else plan.supply_temperature_set
                )
                self._apply_final_energy_endpoint_value(
                    plan.gas,
                    gas_flow,
                    ac_result,
                    dc_result,
                )
                heat_calc = self.fluid_calcs["heat"]
                heat_result = heat_calc.lf_result
                source_pos = int(plan.heat.device_pos)
                if heat_result is not None:
                    heat_result.arrays.setdefault(
                        "source_t_out",
                        np.full(
                            len(heat_calc.network.sources),
                            np.nan,
                            dtype=np.float64,
                        ),
                    )[source_pos] = t_out
                    sf_g = float(heat_calc.source_flow[source_pos])
                    tr_g = float(heat_calc.return_temperature[int(heat_calc.network.source_return_node_pos[source_pos])])
                    if sf_g < -1.0e-10 and heat_calc._reverse_source_returns_to_return_circuit(source_pos):
                        tr_g = float(heat_calc.network.source_return_temperature_set[source_pos])
                    hp_g = float(sf_g * float(heat_calc.network.medium.heat_capacity) * (t_out - tr_g)) if sf_g > 1.0e-10 else None
                    if hp_g is not None:
                        if "source_heat_power" in heat_result.arrays:
                            heat_result.arrays["source_heat_power"][source_pos] = hp_g
                        st_rows_g = np.flatnonzero(heat_calc.network.storage_source_pos == source_pos)
                        if plan.heat.kind == "storage" and "storage_heat_power" in heat_result.arrays and st_rows_g.size:
                            heat_result.arrays["storage_heat_power"][int(st_rows_g[0])] = hp_g
                    source_name = str(heat_calc.network.source_name[source_pos])
                    collection = (
                        heat_result.storages
                        if plan.heat.kind == "storage"
                        else heat_result.sources
                    )
                    if source_name in collection:
                        collection[source_name].t_out = t_out
                        if hp_g is not None:
                            collection[source_name].heat_power = hp_g
                continue
            if plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric:
                self._apply_final_energy_endpoint_value(
                    plan.controlled,
                    plan.controlled_setpoint,
                    ac_result,
                    dc_result,
                )
                self._apply_final_energy_endpoint_value(
                    plan.dependent,
                    self.x[plan.state_col],
                    ac_result,
                    dc_result,
                )
            else:
                self._apply_final_energy_endpoint_value(
                    plan.adjustable,
                    self.x[plan.state_col],
                    ac_result,
                    dc_result,
                )

    def _clear_converter_outputs(self):
        # 绝不原地篡改调用方输入 ppc["dcac"]，仅重置对象模式设备缓存
        if not self._converter_ppc_mode:
            for conv in getattr(self.network, "dcac_converters", ()):
                conv.is_alive = False
                for name in ("dc_p", "ac_p", "ac_q", "dc_i", "ac_i"):
                    setattr(conv, name, 0.0)

    def _sync_sub_result_modes(self) -> None:
        if self.ac_calc is not None:
            self.ac_calc.result_mode = "array"
            self.ac_calc.keep_node_objects = False
        if self.dc_calc is not None:
            self.dc_calc.result_mode = "array"
            self.dc_calc.keep_node_objects = False

    def _dcac_side_alive_node_id_sets(self) -> tuple[Optional[set[int]], Optional[set[int]]]:
        """提取交直流两侧当前拓扑存活节点 ID 集合，防止将任一侧停运/失电的 DCAC 换流器误注册为定压控制源。"""
        ac_alive: Optional[set[int]] = None
        dc_alive: Optional[set[int]] = None
        if self._converter_ppc_mode:
            ac_ppc = self.network.ppc.get("ac") if isinstance(self.network.ppc, dict) else None
            dc_ppc = self.network.ppc.get("dc") if isinstance(self.network.ppc, dict) else None
            if isinstance(ac_ppc, dict):
                ac_topo = ac_ppc.get("_topology_arrays")
                if ac_topo is not None and hasattr(ac_topo, "node_ids") and hasattr(ac_topo, "node_alive_mask"):
                    ac_alive = set(np.asarray(ac_topo.node_ids, dtype=np.int64)[np.asarray(ac_topo.node_alive_mask, dtype=bool)].tolist())
            if isinstance(dc_ppc, dict):
                dc_topo = dc_ppc.get("_topology_arrays")
                if dc_topo is not None and hasattr(dc_topo, "node_ids") and hasattr(dc_topo, "node_alive_mask"):
                    dc_alive = set(np.asarray(dc_topo.node_ids, dtype=np.int64)[np.asarray(dc_topo.node_alive_mask, dtype=bool)].tolist())
        else:
            ac_net = getattr(self.network, "ac", None)
            dc_net = getattr(self.network, "dc", None)
            if ac_net is not None and getattr(ac_net, "nodes", None):
                ac_alive = {int(n.idx) for n in ac_net.nodes if bool(getattr(n, "is_alive", True))}
            if dc_net is not None and getattr(dc_net, "nodes", None):
                dc_alive = {int(n.idx) for n in dc_net.nodes if bool(getattr(n, "is_alive", True))}
        return ac_alive, dc_alive

    def _install_ac_converter_voltage_control_nodes(self):
        """Expose converter V-control terminals to the AC topology-aware LF layout."""
        if self.ac_calc is None:
            return
        ac_alive, dc_alive = self._dcac_side_alive_node_id_sets()
        controlled_nodes = []
        if self._converter_ppc_mode:
            dcac = np.asarray(self.network.ppc.get("dcac", ()), dtype=np.float64)
            if dcac.size:
                run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int8, copy=False) == 1
                ac_control = dcac[:, DCAC_COLS["ac_control_type"]].astype(np.int8, copy=False)
                mask = run & np.isin(
                    ac_control,
                    (DCAC_AC_CONTROL_CODE["PV"], DCAC_AC_CONTROL_CODE["PH"]),
                )
                if np.any(mask):
                    ac_ids = dcac[mask, DCAC_COLS["ac_node"]].astype(np.int64, copy=False)
                    dc_ids = dcac[mask, DCAC_COLS["dc_node"]].astype(np.int64, copy=False)
                    kept = [
                        int(a_id)
                        for a_id, d_id in zip(ac_ids.tolist(), dc_ids.tolist())
                        if (ac_alive is None or int(a_id) in ac_alive)
                        and (dc_alive is None or int(d_id) in dc_alive)
                    ]
                    if kept:
                        controlled_nodes.append(np.asarray(kept, dtype=np.int64))

        else:
            for conv in self.network.dcac_converters:
                if (
                    conv.run_stat == 1
                    and str(conv.ac_control_type).upper() in {"PV", "PH"}
                    and (ac_alive is None or int(conv.ac_node) in ac_alive)
                    and (dc_alive is None or int(conv.dc_node) in dc_alive)
                ):
                    controlled_nodes.append(np.asarray([conv.ac_node], dtype=np.int64))

        if controlled_nodes:
            self.ac_calc.ppc["_external_voltage_control_node_ids"] = np.unique(
                np.concatenate(controlled_nodes)
            ).astype(np.int64, copy=False)
        else:
            self.ac_calc.ppc.pop("_external_voltage_control_node_ids", None)

    def _install_dc_converter_voltage_control_nodes(self):
        """将 DCAC 换流器 DC 侧定压控制节点注入 DC 子求解器，防止零阻抗母线组缩并合并受控定压端。"""
        if self.dc_calc is None:
            return
        ac_alive, dc_alive = self._dcac_side_alive_node_id_sets()
        controlled_nodes = []
        if self._converter_ppc_mode:
            dcac = np.asarray(self.network.ppc.get("dcac", ()), dtype=np.float64)
            if dcac.size:
                run = dcac[:, DCAC_COLS["run_stat"]].astype(np.int8, copy=False) == 1
                dc_control = dcac[:, DCAC_COLS["dc_control_type"]].astype(np.int8, copy=False)
                mask = run & (dc_control == DCAC_DC_CONTROL_CODE["V"])
                if np.any(mask):
                    ac_ids = dcac[mask, DCAC_COLS["ac_node"]].astype(np.int64, copy=False)
                    dc_ids = dcac[mask, DCAC_COLS["dc_node"]].astype(np.int64, copy=False)
                    kept = [
                        int(d_id)
                        for a_id, d_id in zip(ac_ids.tolist(), dc_ids.tolist())
                        if (ac_alive is None or int(a_id) in ac_alive)
                        and (dc_alive is None or int(d_id) in dc_alive)
                    ]
                    if kept:
                        controlled_nodes.append(np.asarray(kept, dtype=np.int64))
        else:
            for conv in self.network.dcac_converters:
                if (
                    conv.run_stat == 1
                    and str(getattr(conv, "dc_control_type", "")).upper() == "V"
                    and (ac_alive is None or int(conv.ac_node) in ac_alive)
                    and (dc_alive is None or int(conv.dc_node) in dc_alive)
                ):
                    controlled_nodes.append(np.asarray([conv.dc_node], dtype=np.int64))

        if controlled_nodes:
            self.dc_calc.ppc["_external_dc_voltage_control_node_ids"] = np.unique(
                np.concatenate(controlled_nodes)
            ).astype(np.int64, copy=False)
        else:
            self.dc_calc.ppc.pop("_external_dc_voltage_control_node_ids", None)

    def _electric_source_signatures(self):
        if not self._converter_ppc_mode:
            return None
        ppc = self.network.ppc
        return tuple(lf_input_signature(t) if t is not None else None
                     for t in (ppc.get("ac"), ppc.get("dc"), ppc))

    def _refresh_electric_sources(self, signatures):
        """An edited outer side supersedes its local snapshot, including skipped islands."""
        ppc = self.network.ppc
        ensure_hybrid_ppc_topology(ppc)
        ac, dc = ppc.get("ac"), ppc.get("dc")
        has_ac = ac is not None and _ppc_has_operational_nodes(ac, self.network.ac)
        has_dc = dc is not None and _ppc_has_operational_nodes(dc, self.network.dc)
        if signatures[0] != self._source_signatures[0] or has_ac != self.has_ac:
            self._ac_ppc, self.has_ac = ac, has_ac
            self._skipped_ac_result = None if has_ac else _zero_subgrid_result(ac, _AC_ZERO_RESULT_TABLE_SPECS)
            self.ac_calc = self._build_ac_subcalc()
        if signatures[1] != self._source_signatures[1] or has_dc != self.has_dc:
            self._dc_ppc, self.has_dc = dc, has_dc
            self._skipped_dc_result = None if has_dc else _zero_subgrid_result(dc, _DC_ZERO_RESULT_TABLE_SPECS)
            self.dc_calc = self._build_dc_subcalc()
        self._source_signatures = self._electric_source_signatures()

    def _electric_input_signature(self, *, prepared=False):
        # 联立求解不调用子求解器的 run()，必须在此处检测电侧输入变化。
        sides = tuple(
            sub._prepared_input_signature if prepared else lf_input_signature(sub.ppc)
            for sub in (self.ac_calc, self.dc_calc) if sub is not None
        )
        return sides

    def _invalidate_electric_solution(self, exc):
        invalidate_lf_solution(self)
        self.electric_converged = False
        self.failure_reason = str(exc)
        for sub in (self.ac_calc, self.dc_calc):
            if sub is not None:
                invalidate_lf_solution(sub)
                sub.failure_reason = str(exc)

    def prepare(self) -> None:
        try:
            sources = self._electric_source_signatures()
            changed = sources != self._source_signatures
            if not changed and self._prepared and self._prepared_electric_signature == self._electric_input_signature():
                return
            self._prepared = False
            invalidate_lf_solution(self)
            self.electric_converged = False
            if changed:
                self._refresh_electric_sources(sources)
            self._prepare_system()
            self._source_signatures = self._electric_source_signatures()
            self._prepared_electric_signature = self._electric_input_signature(prepared=True)
            self._prepared = True
        except Exception as exc:
            self._prepared = False
            self.x = np.empty(0, dtype=np.float64)
            self._invalidate_electric_solution(exc)
            raise

    def _prepare_system(self) -> None:
        electric_x = self._prepare_electric().copy()
        self.electric_vars = int(self.total_vars)
        self.electric_eq = int(self.total_eq)
        self._electric_residual_work = self._residual_work
        state_parts = [electric_x] if electric_x.size else []
        state_offset = self.electric_vars
        eq_offset = self.electric_eq
        self.fluid_state_slices = {}
        self.fluid_eq_slices = {}
        for name, calc in self.fluid_calcs.items():
            calc.result_mode = self.result_mode
            calc.verbose = self.verbose
            if not calc.prepared:
                calc.prepare()
            state_slice = slice(state_offset, state_offset + calc.total_vars)
            eq_slice = slice(eq_offset, eq_offset + calc.total_eq)
            self.fluid_state_slices[name] = state_slice
            self.fluid_eq_slices[name] = eq_slice
            state_parts.append(calc.x.copy())
            state_offset = state_slice.stop
            eq_offset = eq_slice.stop
        uncoupled_state = (
            np.concatenate(state_parts) if state_parts else np.empty(0, dtype=np.float64)
        )
        coupling_initial = self._prepare_energy_coupling_plans(
            uncoupled_state,
            state_offset,
            eq_offset,
        )
        if coupling_initial.size:
            state_parts.append(coupling_initial)
            self.energy_coupling_state_slice = slice(
                state_offset,
                state_offset + coupling_initial.size,
            )
            self.energy_coupling_eq_slice = slice(
                eq_offset,
                eq_offset + coupling_initial.size,
            )
            state_offset = self.energy_coupling_state_slice.stop
            eq_offset = self.energy_coupling_eq_slice.stop
        else:
            self.energy_coupling_state_slice = slice(state_offset, state_offset)
            self.energy_coupling_eq_slice = slice(eq_offset, eq_offset)
        self.x = np.concatenate(state_parts) if state_parts else np.empty(0, dtype=np.float64)
        self.total_vars = int(state_offset)
        self.total_eq = int(eq_offset)
        self.last_jacobian_shape = (self.total_eq, self.total_vars)
        if self.fluid_calcs:
            self._single_ac_newton_block = False
            self._single_dc_newton_block = False
        if self.verbose:
            fluid_vars = self.total_vars - self.electric_vars
            print(
                "Multi-energy prepare:",
                f"electric_vars={self.electric_vars}",
                f"fluid_vars={fluid_vars}",
                f"total_vars={self.total_vars}",
                f"total_eq={self.total_eq}",
            )

    def _prepare_electric(self):
        """Build the global hybrid state vector and block equation layout.

        调用方无需先对 HybridPowerNetwork 显式执行 `prepare()` 或 `topo()`；
        HybridPowerFlowCalc.prepare() 会直接准备 AC/DC 子求解器和全局状态布局。
        """
        self._sync_sub_result_modes()
        self.ac_size = self.ac_eq = self.dc_size = self.dc_eq = 0
        self.dc_G = None
        self._single_ac_newton_block = self._single_dc_newton_block = False
        if self._converter_ppc_mode:
            # 构造后到首次 prepare 之间也允许修改输入。用实际子表校验拓扑签名，
            # 避免在替换表或变更投运状态后沿用构造时的设备行号。
            topology_ppc = dict(self.network.ppc)
            for key, sub, cols in (("ac", self.ac_calc, AC_SWITCH_COLS), ("dc", self.dc_calc, DC_SWITCH_COLS)):
                if sub is not None:
                    topology_ppc[key] = sub.ppc
                    sub.ppc.pop("_setpoints_preverified", None)
                if topology_ppc.get(key) is not None:
                    apply_lf_closed_status_boundaries(topology_ppc[key], cols)
            ensure_hybrid_ppc_topology(topology_ppc)
            self.network.ppc.pop("_setpoints_preverified", None)
            sanitize_dcac_voltage_setpoints(self.network.ppc)
        self._install_ac_converter_voltage_control_nodes()
        self._install_dc_converter_voltage_control_nodes()
        parts = []
        coupled_subsolvers = bool(self.ac_calc is not None and self.dc_calc is not None)
        if self.ac_calc is not None:
            if self._converter_ppc_mode and self.ac_calc.ppc.get("_topology_arrays") is not None:
                self.ac_calc.ppc["_topology_preverified"] = True
            self.ac_calc._defer_csc_pattern = coupled_subsolvers
            self.ac_calc.verbose = self.verbose
            self.ac_calc.prepare()
            self.ac_size = self.ac_calc.total_vars
            self.ac_eq = self.ac_calc.total_eq
            parts.append(self.ac_calc.x.copy())
        if self.dc_calc is not None:
            if self._converter_ppc_mode and self.dc_calc.ppc.get("_topology_arrays") is not None:
                self.dc_calc.ppc["_topology_preverified"] = True
            self.dc_calc._defer_csc_pattern = coupled_subsolvers
            self.dc_calc.prepare()
            self.dc_G = self.dc_calc.G
            dc_x = self.dc_calc.x
            self.dc_size = self.dc_calc.total_vars
            self.dc_eq = self.dc_calc.total_eq
            parts.append(dc_x.copy())
        self._prepare_dcac_converters()
        if not parts:
            self.dcac_start = self.dcac_eq_start = 0
            self._clear_converter_jacobian_structure()
            self._clear_global_jacobian_pattern()
            self.x = np.empty(0, dtype=np.float64)
            self.total_vars = 0
            self.total_eq = 0
            self.electric_vars = 0
            self.electric_eq = 0
            self.last_jacobian_shape = (0, 0)
            self._residual_work = np.empty(0, dtype=np.float64)
            return self.x
        # 全局变量布局：[AC 内部变量（含 ACAC）][DC 内部变量][每台 DCAC: Pdc, Pac, Qac]
        self.dcac_start = self.ac_size + self.dc_size
        dcac_x = self._initial_dcac_x()
        if dcac_x.size:
            parts.append(dcac_x)
        self.dcac_eq_start = self.ac_eq + self.dc_eq
        self.x = np.concatenate(parts)
        self.total_vars = self.x.size
        self.total_eq = self.dcac_eq_start + self.N_dcac * 3
        self.electric_vars = int(self.total_vars)
        self.electric_eq = int(self.total_eq)
        # Variable/equation order is block diagonal first, then converter coupling rows.
        self.last_jacobian_shape = (self.total_eq, self.total_vars)
        self._residual_work = np.empty(self.total_eq, dtype=np.float64)
        self._single_ac_newton_block = (
            self.ac_calc is not None
            and self.dc_calc is None
            and self.N_dcac == 0
            and self.ac_size == self.total_vars
            and self.ac_eq == self.total_eq
        )
        self._single_dc_newton_block = (
            self.dc_calc is not None
            and self.ac_calc is None
            and self.N_dcac == 0
            and self.dc_size == self.total_vars
            and self.dc_eq == self.total_eq
        )
        self._cache_converter_jacobian_structure()
        if self._single_ac_newton_block or self._single_dc_newton_block:
            self._clear_global_jacobian_pattern()
        else:
            self._cache_global_jacobian_pattern()
        if self.verbose:
            print(
                "Hybrid prepare:",
                f"ac_vars={self.ac_size}",
                f"dc_vars={self.dc_size}",
                f"dcac_vars={self.N_dcac * 3}",
                f"total_vars={self.x.size}",
                f"total_eq={self.last_jacobian_shape[0]}",
            )
        return self.x

    def _split_x(self, x):
        """Return AC, DC and DCAC slices from the global Newton vector."""
        ac_x = x[:self.ac_size]
        dc_x = x[self.ac_size:self.ac_size + self.dc_size]
        dcac_x = x[self.dcac_start:self.dcac_start + self.N_dcac * 3]
        return ac_x, dc_x, dcac_x

    def _prepare_dcac_converters(self):
        """Validate live DCAC converters and map terminal nodes to AC/DC solver indices."""
        self.dcac_converters = []
        self.N_dcac = 0
        self._clear_dcac_arrays()
        if not self.has_ac or not self.has_dc:
            return
        if self._converter_ppc_mode:
            self._prepare_dcac_converters_from_ppc()
            return
        for conv in self.network.dcac_converters:
            conv.is_alive = False
            if conv.run_stat != 1:
                continue
            # The array-backed AC solver may expose an empty legacy ``node_pos``
            # dictionary while its dense topology lookup is fully prepared.
            # Resolve both object and PPC-backed paths through the same solver
            # position helpers so ordinary and ``from_file_fast`` calls keep
            # identical DCAC participation semantics.
            ac_pos = self._ac_solver_pos(conv.ac_node)
            if ac_pos < 0:
                continue
            dc_pos = self._dc_solver_pos(conv.dc_node)
            if dc_pos < 0:
                continue
            conv.ac_node_obj = self._ac_node_obj_by_idx.get(int(conv.ac_node))
            conv.dc_node_obj = self._dc_node_obj_by_idx.get(int(conv.dc_node))
            ac_ctrl, dc_ctrl = validate_dcac_control_types(
                getattr(conv, "ac_control_type", "NONE"),
                getattr(conv, "dc_control_type", "NONE"),
            )
            if ac_ctrl in {"PV", "PH"}:
                value, _ = sanitize_fixed_setpoints(
                    np.asarray([conv.v_ac_set], dtype=np.float64),
                    np.asarray([True]),
                    device_type="DCACConverter",
                    field="v_ac_set",
                    indices=np.asarray([conv.idx]),
                    side="ac",
                )
                conv.v_ac_set = float(value[0])
            if dc_ctrl == "V":
                value, _ = sanitize_fixed_setpoints(
                    np.asarray([conv.v_dc_set], dtype=np.float64),
                    np.asarray([True]),
                    device_type="DCACConverter",
                    field="v_dc_set",
                    indices=np.asarray([conv.idx]),
                    side="dc",
                )
                conv.v_dc_set = float(value[0])
            self._validate_dcac_ac_terminal_control(conv.idx, ac_pos, ac_ctrl)
            self._validate_dcac_dc_terminal_control(conv.idx, dc_pos, dc_ctrl)
            conv.is_alive = True
            self.dcac_converters.append((conv, ac_pos, dc_pos))
        self.N_dcac = len(self.dcac_converters)
        self._cache_dcac_arrays()

    def _ac_solver_pos(self, node_id: int) -> int:
        node_id = int(node_id)
        lookup = getattr(self.ac_calc, "_active_node_solver_lookup", None)
        if isinstance(lookup, np.ndarray) and lookup.size and 0 <= node_id < lookup.size:
            pos = int(lookup[node_id])
            if pos >= 0:
                return pos
        pos = self.ac_calc.node_pos.get(node_id) if getattr(self.ac_calc, "node_pos", None) else None
        if pos is not None:
            return int(pos)
        active_ids = getattr(self.ac_calc, "ppc_node_idx", np.array([], dtype=np.int64))
        if active_ids.size:
            matches = np.flatnonzero(active_ids.astype(np.int64, copy=False) == node_id)
            if matches.size:
                return int(matches[0])
        return -1

    def _dc_solver_pos(self, node_id: int) -> int:
        return int(self.dc_calc.alive_node_dict.get(int(node_id), -1))

    def _ac_balance_rows(self, positions):
        """Map AC solver positions to the P/Q balance rows that still exist."""
        positions = np.asarray(positions, dtype=np.int32)
        p_rows = np.asarray(self.ac_calc.theta_idx, dtype=np.int32)[positions]
        v_idx = np.asarray(self.ac_calc.V_idx, dtype=np.int32)[positions]
        q_rows = np.full(positions.size, -1, dtype=np.int32)
        active_q = v_idx >= 0
        q_rows[active_q] = self.ac_calc.n_theta + v_idx[active_q]
        return p_rows, q_rows

    def _validate_dcac_ac_terminal_control(self, converter_idx, ac_pos, ac_control_type):
        """Reject only duplicate AC voltage controls after topology grouping (including ACAC PV/PH)."""
        if ac_control_type not in {"PV", "PH"}:
            return
        ac_pos_i = int(ac_pos)
        node_type = self.ac_calc.node_type[ac_pos_i]
        if node_type != AC_NODE_TYPE_PQ:
            current_type = ac_node_type_label(node_type)
            raise ValueError(
                f"DCACConverter[{converter_idx}] 的 AC 端 {ac_control_type} 控制与"
                f"拓扑后母线已有的 {current_type} 控制重复"
            )
        if getattr(self.ac_calc, "N_acac", 0) > 0:
            v_i_m = getattr(self.ac_calc, "acac_v_i_mask", None)
            v_j_m = getattr(self.ac_calc, "acac_v_j_mask", None)
            conflict_i = v_i_m is not None and np.any(v_i_m) and np.any(self.ac_calc.acac_i_pos[v_i_m] == ac_pos_i)
            conflict_j = v_j_m is not None and np.any(v_j_m) and np.any(self.ac_calc.acac_j_pos[v_j_m] == ac_pos_i)
            if conflict_i or conflict_j:
                raise ValueError(
                    f"DCACConverter[{converter_idx}] 的 AC 端 {ac_control_type} 控制与"
                    f"母线 pos={ac_pos_i} 上 ACACConverter 的定压(PV/PH)控制重复"
                )

    def _validate_dcac_dc_terminal_control(self, converter_idx, dc_pos, dc_control_type):
        """Reject duplicate DC voltage controls on DC Slack or DCDC voltage-controlled buses."""
        if dc_control_type != "V" or self.dc_calc is None:
            return
        dc_pos_i = int(dc_pos)
        slack_nodes = getattr(self.dc_calc, "slack_node_arr", None)
        if slack_nodes is not None and slack_nodes.size and np.any(slack_nodes == dc_pos_i):
            raise ValueError(
                f"DCACConverter[{converter_idx}] 的 DC 端 V 控制与 DC 母线 pos={dc_pos_i} 已有的 Slack 定压控制重复"
            )
        if getattr(self.dc_calc, "N_dcdc", 0) > 0:
            i_v = getattr(self.dc_calc, "dcdc_i_ctrl_v_mask", None)
            j_v = getattr(self.dc_calc, "dcdc_j_ctrl_v_mask", None)
            conflict_i = i_v is not None and np.any(i_v) and np.any(self.dc_calc.dcdc_i[i_v] == dc_pos_i)
            conflict_j = j_v is not None and np.any(j_v) and np.any(self.dc_calc.dcdc_j[j_v] == dc_pos_i)
            if conflict_i or conflict_j:
                raise ValueError(
                    f"DCACConverter[{converter_idx}] 的 DC 端 V 控制与 DC 母线 pos={dc_pos_i} 已有的 DCDC 定压控制重复"
                )

    def _prepare_dcac_converters_from_ppc(self):
        table = self.network.ppc.get("dcac")
        if table is None or table.size == 0:
            return
        run_status = table[:, DCAC_COLS["run_stat"]]
        invalid_status = np.flatnonzero(~np.isfinite(run_status))
        if invalid_status.size:
            int(run_status[invalid_status[0]])  # Preserve scalar ValueError/OverflowError.
        rows = np.flatnonzero(np.trunc(run_status) == 1)
        candidates = table[rows]
        terminal_ids = candidates[:, [DCAC_COLS["ac_node"], DCAC_COLS["dc_node"]]]
        invalid_terminal = np.flatnonzero(~np.isfinite(terminal_ids))
        if invalid_terminal.size:
            int(terminal_ids.flat[invalid_terminal[0]])

        def terminal_positions(node_ids, lookup, fallback):
            positions = np.full(node_ids.size, -1, dtype=np.int32)
            if isinstance(lookup, np.ndarray) and lookup.size:
                # int() truncates toward zero, including IDs in (-1, 0).
                # Only cast in-range IDs; large IDs retain Python int fallback.
                valid = (node_ids > -1) & (node_ids < lookup.size)
                positions[valid] = lookup[node_ids[valid].astype(np.intp)]
            # Preserve scalar fallbacks for custom maps and IDs not in the
            # dense topology map, including grouped buses and inactive nodes.
            missing = np.flatnonzero(positions < 0)
            for pos in missing:
                positions[pos] = fallback(int(node_ids[pos]))
            return positions

        ac_pos = terminal_positions(
            candidates[:, DCAC_COLS["ac_node"]],
            getattr(self.ac_calc, "_active_node_solver_lookup", None),
            self._ac_solver_pos,
        )
        # Resolve DC positions only after filtering missing AC terminals.
        valid_ac = ac_pos >= 0
        rows, candidates, ac_pos = rows[valid_ac], candidates[valid_ac], ac_pos[valid_ac]
        dc_pos = terminal_positions(
            candidates[:, DCAC_COLS["dc_node"]],
            getattr(self.dc_calc, "_alive_node_lookup", None),
            self._dc_solver_pos,
        )
        valid = dc_pos >= 0
        rows, candidates = rows[valid], candidates[valid]
        ac_pos, dc_pos = ac_pos[valid], dc_pos[valid]
        ac_control_values = candidates[:, DCAC_COLS["ac_control_type"]].astype(np.int8, copy=False)
        dc_control_values = candidates[:, DCAC_COLS["dc_control_type"]].astype(np.int8, copy=False)
        # The common PQ/NONE converter layout has no voltage-control conflict
        # to validate.  Handle it in bulk; retain the scalar validation path
        # for every other combination so invalid modes and duplicate PV/PH
        # controls keep their existing exceptions.
        if np.all(
            (ac_control_values == DCAC_AC_CONTROL_CODE["PQ"])
            & (dc_control_values == DCAC_DC_CONTROL_CODE["NONE"])
        ):
            ac_control_codes = ac_control_values.copy()
            dc_control_codes = dc_control_values.copy()
        else:
            ac_control_codes = []
            dc_control_codes = []
            # Retain row order and the existing per-terminal conflict
            # validation; NumPy scalar conversion and node lookup are done in
            # bulk above.
            for idx, ac_solver_pos, ac_control_code, dc_control_code in zip(
                candidates[:, DCAC_COLS["idx"]].tolist(), ac_pos.tolist(),
                ac_control_values.tolist(), dc_control_values.tolist(),
            ):
                ac_lbl_raw = DCAC_AC_CONTROL_LABEL.get(int(ac_control_code))
                dc_lbl_raw = DCAC_DC_CONTROL_LABEL.get(int(dc_control_code))
                if ac_lbl_raw is None:
                    raise ValueError(f"未知 DCACConverter ac_control_type 编码: {int(ac_control_code)}")
                if dc_lbl_raw is None:
                    raise ValueError(f"未知 DCACConverter dc_control_type 编码: {int(dc_control_code)}")
                ac_ctrl_label, dc_ctrl_label = validate_dcac_control_types(
                    ac_lbl_raw,
                    dc_lbl_raw,
                )
                self._validate_dcac_ac_terminal_control(int(idx), ac_solver_pos, ac_ctrl_label)
                self._validate_dcac_dc_terminal_control(
                    int(idx),
                    int(dc_pos[len(ac_control_codes)]),
                    dc_ctrl_label,
                )
                ac_control_codes.append(DCAC_AC_CONTROL_CODE[ac_ctrl_label])
                dc_control_codes.append(DCAC_DC_CONTROL_CODE[dc_ctrl_label])
        self.N_dcac = len(rows)
        if self.N_dcac == 0:
            return
        self.dcac_row_pos = np.asarray(rows, dtype=np.int32)
        active = table[self.dcac_row_pos]
        self.dcac_idx = active[:, DCAC_COLS["idx"]].astype(np.int32, copy=True)
        names = self.network.ppc.get("dcac_name", np.asarray([], dtype=object))
        self.dcac_names = np.asarray(names[self.dcac_row_pos], dtype=object) if len(names) else np.asarray(
            [str(idx) for idx in self.dcac_idx],
            dtype=object,
        )
        self.dcac_ac_pos = np.asarray(ac_pos, dtype=np.int32)
        self.dcac_dc_pos = np.asarray(dc_pos, dtype=np.int32)
        self.dcac_ac_control_code = np.asarray(ac_control_codes, dtype=np.int8)
        self.dcac_dc_control_code = np.asarray(dc_control_codes, dtype=np.int8)
        self.dcac_r1 = active[:, DCAC_COLS["r1"]].astype(np.float64, copy=True)
        self.dcac_r2 = active[:, DCAC_COLS["r2"]].astype(np.float64, copy=True)
        self.dcac_v_dc_set = active[:, DCAC_COLS["v_dc_set"]].astype(np.float64, copy=True)
        self.dcac_v_ac_set = active[:, DCAC_COLS["v_ac_set"]].astype(np.float64, copy=True)
        self.dcac_p_ac_set = active[:, DCAC_COLS["p_ac_set"]].astype(np.float64, copy=True)
        self.dcac_p_dc_set = active[:, DCAC_COLS["p_dc_set"]].astype(np.float64, copy=True)
        self.dcac_q_ac_set = active[:, DCAC_COLS["q_ac_set"]].astype(np.float64, copy=True)
        self.dcac_ac_p_row, self.dcac_ac_q_row = self._ac_balance_rows(self.dcac_ac_pos)
        self.dcac_ac_p_eq_mask = self.dcac_ac_p_row >= 0
        self.dcac_ac_q_eq_mask = self.dcac_ac_q_row >= 0
        self.dcac_dc_eq = np.asarray([self.dc_calc.node_eq[int(pos)] for pos in self.dcac_dc_pos], dtype=np.int32)
        self.dcac_dc_eq_mask = self.dcac_dc_eq >= 0
        self.dcac_ac_theta_set = self.ac_calc.ppc_node_angle[self.dcac_ac_pos].astype(np.float64, copy=True)
        self.dcac_ac_theta_col = self.dcac_ac_p_row.copy()
        self.dcac_ac_v_col = self.dcac_ac_q_row.copy()
        self.dcac_dc_v_col = self.ac_size + self.dcac_dc_pos

    def _clear_dcac_arrays(self):
        self.dcac_devices = []
        self.dcac_row_pos = np.array([], dtype=np.int32)
        self.dcac_idx = np.array([], dtype=np.int32)
        self.dcac_names = np.array([], dtype=object)
        self.dcac_ac_pos = np.array([], dtype=np.int32)
        self.dcac_dc_pos = np.array([], dtype=np.int32)
        self.dcac_ac_control_code = np.array([], dtype=np.int8)
        self.dcac_dc_control_code = np.array([], dtype=np.int8)
        self.dcac_r1 = np.array([], dtype=np.float64)
        self.dcac_r2 = np.array([], dtype=np.float64)
        self.dcac_v_dc_set = np.array([], dtype=np.float64)
        self.dcac_v_ac_set = np.array([], dtype=np.float64)
        self.dcac_p_ac_set = np.array([], dtype=np.float64)
        self.dcac_p_dc_set = np.array([], dtype=np.float64)
        self.dcac_q_ac_set = np.array([], dtype=np.float64)
        self.dcac_ac_p_row = np.array([], dtype=np.int32)
        self.dcac_ac_q_row = np.array([], dtype=np.int32)
        self.dcac_ac_p_eq_mask = np.array([], dtype=bool)
        self.dcac_ac_q_eq_mask = np.array([], dtype=bool)
        self.dcac_dc_eq = np.array([], dtype=np.int32)
        self.dcac_dc_eq_mask = np.array([], dtype=bool)
        self.dcac_ac_theta_set = np.array([], dtype=np.float64)
        self.dcac_ac_theta_col = np.array([], dtype=np.int32)
        self.dcac_ac_v_col = np.array([], dtype=np.int32)
        self.dcac_dc_v_col = np.array([], dtype=np.int32)

    def _cache_dcac_arrays(self):
        """Cache DCAC converter metadata as arrays for residual/Jacobian assembly."""
        if not self.dcac_converters:
            self._clear_dcac_arrays()
            return
        self.dcac_ac_pos = np.asarray([item[1] for item in self.dcac_converters], dtype=np.int32)
        self.dcac_dc_pos = np.asarray([item[2] for item in self.dcac_converters], dtype=np.int32)
        convs = [item[0] for item in self.dcac_converters]
        control_pairs = [
            validate_dcac_control_types(conv.ac_control_type, conv.dc_control_type)
            for conv in convs
        ]
        self.dcac_ac_control_code = np.asarray(
            [DCAC_AC_CONTROL_CODE[ac_control] for ac_control, _dc_control in control_pairs],
            dtype=np.int8,
        )
        self.dcac_dc_control_code = np.asarray(
            [DCAC_DC_CONTROL_CODE[dc_control] for _ac_control, dc_control in control_pairs],
            dtype=np.int8,
        )
        self.dcac_devices = convs
        self.dcac_r1 = np.asarray([conv.r1 for conv in convs], dtype=np.float64)
        self.dcac_r2 = np.asarray([conv.r2 for conv in convs], dtype=np.float64)
        self.dcac_v_dc_set = np.asarray([conv.v_dc_set for conv in convs], dtype=np.float64)
        self.dcac_v_ac_set = np.asarray([conv.v_ac_set for conv in convs], dtype=np.float64)
        self.dcac_p_ac_set = np.asarray([conv.p_ac_set for conv in convs], dtype=np.float64)
        self.dcac_p_dc_set = np.asarray([conv.p_dc_set for conv in convs], dtype=np.float64)
        self.dcac_q_ac_set = np.asarray([conv.q_ac_set for conv in convs], dtype=np.float64)
        self.dcac_ac_p_row, self.dcac_ac_q_row = self._ac_balance_rows(self.dcac_ac_pos)
        self.dcac_ac_p_eq_mask = self.dcac_ac_p_row >= 0
        self.dcac_ac_q_eq_mask = self.dcac_ac_q_row >= 0
        self.dcac_dc_eq = np.asarray([self.dc_calc.node_eq[int(pos)] for pos in self.dcac_dc_pos], dtype=np.int32)
        self.dcac_dc_eq_mask = self.dcac_dc_eq >= 0
        self.dcac_ac_theta_set = self.ac_calc.ppc_node_angle[self.dcac_ac_pos].astype(np.float64, copy=True)
        self.dcac_ac_theta_col = self.dcac_ac_p_row.copy()
        self.dcac_ac_v_col = self.dcac_ac_q_row.copy()
        self.dcac_dc_v_col = self.ac_size + self.dcac_dc_pos

    def _clear_converter_jacobian_structure(self):
        """Reset cached sparse row/column patterns for converter Jacobian terms."""
        self.dcac_dc_p_col = np.array([], dtype=np.int32)
        self.dcac_ac_p_col = np.array([], dtype=np.int32)
        self.dcac_ac_q_col = np.array([], dtype=np.int32)
        self.dcac_eq_loss = np.array([], dtype=np.int32)
        self.dcac_eq_ctrl_1 = np.array([], dtype=np.int32)
        self.dcac_eq_ctrl_2 = np.array([], dtype=np.int32)
        self.dcac_loss_rows = np.array([], dtype=np.int32)
        self.dcac_loss_cols = np.array([], dtype=np.int32)
        self.dcac_dc_eq_rows = np.array([], dtype=np.int32)
        self.dcac_dc_eq_cols = np.array([], dtype=np.int32)
        self.dcac_ctrl_dc_v_mask = np.array([], dtype=bool)
        self.dcac_ctrl_ac_v_mask = np.array([], dtype=bool)
        self.dcac_ctrl_ac_p_mask = np.array([], dtype=bool)
        self.dcac_ctrl_dc_p_mask = np.array([], dtype=bool)
        self.dcac_ctrl_q_mask = np.array([], dtype=bool)
        self.dcac_ctrl_ac_theta_mask = np.array([], dtype=bool)
        self.dcac_dcv_avg_set = np.array([], dtype=np.float64)
        self.dcac_dcv_rep_mask = np.array([], dtype=bool)
        self.dcac_dcv_share_mask = np.array([], dtype=bool)
        self.dcac_dcv_ref_idx = np.array([], dtype=np.int32)
        self.dcac_acv_v_avg_set = np.array([], dtype=np.float64)
        self.dcac_acv_theta_avg_set = np.array([], dtype=np.float64)
        self.dcac_acv_rep_mask = np.array([], dtype=bool)
        self.dcac_acv_share_mask = np.array([], dtype=bool)
        self.dcac_acv_ref_idx = np.array([], dtype=np.int32)
        self.dcac_ones = np.array([], dtype=np.float64)
        self.dcac_dc_eq_ones = np.array([], dtype=np.float64)
        self.dcac_ctrl_rows = np.array([], dtype=np.int32)
        self.dcac_ctrl_cols = np.array([], dtype=np.int32)
        self.dcac_ctrl_data = np.array([], dtype=np.float64)

    def _clear_global_jacobian_pattern(self):
        self.global_jac_raw_data = np.array([], dtype=np.float64)
        self._global_jac_raw_rows = np.array([], dtype=np.int32)
        self._global_jac_raw_cols = np.array([], dtype=np.int32)
        self.global_jac_raw_to_csr_pos = np.array([], dtype=np.intp)
        self.global_jac_csr_indices = np.array([], dtype=np.int32)
        self.global_jac_csr_indptr = np.array([], dtype=np.int32)
        self.global_jac_csr_data = np.array([], dtype=np.float64)
        self.global_jac_csr_sum_plan = build_raw_sum_plan(self.global_jac_raw_to_csr_pos, 0)
        self.global_jac_raw_to_csc_pos = np.array([], dtype=np.intp)
        self.global_jac_csc_indices = np.array([], dtype=np.int32)
        self.global_jac_csc_indptr = np.array([], dtype=np.int32)
        self.global_jac_csc_data = np.array([], dtype=np.float64)
        self._global_jac_csc_matrix = None
        self.global_jac_csc_sum_plan = build_raw_sum_plan(self.global_jac_raw_to_csc_pos, 0)
        self._dcac_loss_work = np.array([], dtype=np.float64)
        self.global_jac_ac_slice = slice(0, 0)
        self.global_jac_dc_slice = slice(0, 0)
        self.global_jac_dcac_ac_p_slice = slice(0, 0)
        self.global_jac_dcac_ac_q_slice = slice(0, 0)
        self.global_jac_dcac_dc_eq_slice = slice(0, 0)
        self.global_jac_dcac_loss_slice = slice(0, 0)
        self.global_jac_dcac_ctrl_slice = slice(0, 0)

    def _cache_converter_jacobian_structure(self):
        """Precompute converter Jacobian row/column indices once per prepared case."""
        self._clear_converter_jacobian_structure()
        if self.N_dcac:
            idx = np.arange(self.N_dcac, dtype=np.int32)
            self.dcac_dc_p_col = self.dcac_start + 3 * idx
            self.dcac_ac_p_col = self.dcac_dc_p_col + 1
            self.dcac_ac_q_col = self.dcac_dc_p_col + 2
            self.dcac_eq_loss = self.dcac_eq_start + 3 * idx
            self.dcac_eq_ctrl_1 = self.dcac_eq_loss + 1
            self.dcac_eq_ctrl_2 = self.dcac_eq_loss + 2

            # ACV 表示 AC 侧成网定压：第一控制方程固定电压幅值，
            # 第二控制方程固定相角；DCV/ACP 保持原有定 Q 方程。
            variable_ac_v = self.dcac_ac_v_col >= 0
            self.dcac_loss_rows = np.concatenate(
                (
                    self.dcac_eq_loss,
                    self.dcac_eq_loss,
                    self.dcac_eq_loss,
                    self.dcac_eq_loss[variable_ac_v],
                    self.dcac_eq_loss,
                )
            ).astype(np.int32, copy=False)
            self.dcac_loss_cols = np.concatenate(
                (
                    self.dcac_dc_p_col,
                    self.dcac_ac_p_col,
                    self.dcac_ac_q_col,
                    self.dcac_ac_v_col[variable_ac_v],
                    self.dcac_dc_v_col,
                )
            ).astype(np.int32, copy=False)

            if self.dcac_dc_eq_mask.any():
                self.dcac_dc_eq_rows = self.ac_eq + self.dcac_dc_eq[self.dcac_dc_eq_mask]
                self.dcac_dc_eq_cols = self.dcac_dc_p_col[self.dcac_dc_eq_mask]
                self.dcac_dc_eq_ones = np.ones(self.dcac_dc_eq_rows.size, dtype=np.float64)
            self.dcac_ctrl_dc_v_mask = (
                (self.dcac_ac_control_code == DCAC_AC_CONTROL_CODE["PQ"])
                & (self.dcac_dc_control_code == DCAC_DC_CONTROL_CODE["V"])
            )
            self.dcac_ctrl_ac_v_mask = (
                (self.dcac_ac_control_code == DCAC_AC_CONTROL_CODE["PH"])
                & (self.dcac_dc_control_code == DCAC_DC_CONTROL_CODE["NONE"])
            )
            self.dcac_ctrl_ac_p_mask = (
                (self.dcac_ac_control_code == DCAC_AC_CONTROL_CODE["PQ"])
                & (self.dcac_dc_control_code == DCAC_DC_CONTROL_CODE["NONE"])
            )
            self.dcac_ctrl_dc_p_mask = (
                (self.dcac_ac_control_code == DCAC_AC_CONTROL_CODE["NONE"])
                & (self.dcac_dc_control_code == DCAC_DC_CONTROL_CODE["P"])
            )
            self.dcac_ctrl_ac_theta_mask = self.dcac_ctrl_ac_v_mask.copy()
            self.dcac_ctrl_q_mask = ~self.dcac_ctrl_ac_theta_mask
            (
                self.dcac_dcv_avg_set,
                self.dcac_dcv_rep_mask,
                self.dcac_dcv_share_mask,
                self.dcac_dcv_ref_idx,
            ) = _build_group_share_metadata(self.dcac_dc_pos, self.dcac_v_dc_set, self.dcac_ctrl_dc_v_mask)
            (
                self.dcac_acv_v_avg_set,
                self.dcac_acv_rep_mask,
                self.dcac_acv_share_mask,
                self.dcac_acv_ref_idx,
            ) = _build_group_share_metadata(self.dcac_ac_pos, self.dcac_v_ac_set, self.dcac_ctrl_ac_v_mask)
            (
                self.dcac_acv_theta_avg_set,
                _theta_rep,
                _theta_share,
                _theta_ref,
            ) = _build_group_share_metadata(self.dcac_ac_pos, self.dcac_ac_theta_set, self.dcac_ctrl_ac_v_mask)
            # 对并联 AC 定压定相角换流器组的相角设定值改用圆均值 atan2(sum(sin), sum(cos))，杜绝跨 ±π 线性均值反相 180°
            if np.any(self.dcac_ctrl_ac_v_mask):
                _acv_g_map: Dict[int, List[int]] = {}
                for _gi_t in np.flatnonzero(self.dcac_ctrl_ac_v_mask).tolist():
                    _acv_g_map.setdefault(int(self.dcac_ac_pos[_gi_t]), []).append(int(_gi_t))
                for _g_members in _acv_g_map.values():
                    if len(_g_members) >= 2:
                        _th_arr = self.dcac_ac_theta_set[_g_members]
                        _th_circ = float(np.arctan2(np.sum(np.sin(_th_arr)), np.sum(np.cos(_th_arr))))
                        self.dcac_acv_theta_avg_set[_g_members] = _th_circ
            self.dcac_acv_rep_mask = self.dcac_acv_rep_mask | _theta_rep
            self.dcac_acv_share_mask = self.dcac_acv_share_mask | _theta_share
            self.dcac_acv_ref_idx = _theta_ref
            self.dcac_ones = np.ones(self.N_dcac, dtype=np.float64)
            ctrl_rows = []
            ctrl_cols = []
            ctrl_data = []
            if np.any(self.dcac_ctrl_ac_p_mask):
                idx_mask = np.flatnonzero(self.dcac_ctrl_ac_p_mask).astype(np.int32, copy=False)
                ctrl_rows.append(self.dcac_eq_ctrl_1[idx_mask])
                ctrl_cols.append(self.dcac_ac_p_col[idx_mask])
                ctrl_data.append(np.ones(idx_mask.size, dtype=np.float64))
            if np.any(self.dcac_ctrl_dc_p_mask):
                idx_mask = np.flatnonzero(self.dcac_ctrl_dc_p_mask).astype(np.int32, copy=False)
                ctrl_rows.append(self.dcac_eq_ctrl_1[idx_mask])
                ctrl_cols.append(self.dcac_dc_p_col[idx_mask])
                ctrl_data.append(np.ones(idx_mask.size, dtype=np.float64))
            if np.any(self.dcac_dcv_rep_mask):
                idx_mask = np.flatnonzero(self.dcac_dcv_rep_mask).astype(np.int32, copy=False)
                ctrl_rows.append(self.dcac_eq_ctrl_1[idx_mask])
                ctrl_cols.append(self.dcac_dc_v_col[idx_mask])
                ctrl_data.append(np.ones(idx_mask.size, dtype=np.float64))
            if np.any(self.dcac_dcv_share_mask):
                idx_mask = np.flatnonzero(self.dcac_dcv_share_mask).astype(np.int32, copy=False)
                ref = self.dcac_dcv_ref_idx[idx_mask]
                rows = np.repeat(self.dcac_eq_ctrl_1[idx_mask], 2)
                cols = np.empty(2 * idx_mask.size, dtype=np.int32)
                data = np.empty(2 * idx_mask.size, dtype=np.float64)
                cols[0::2] = self.dcac_dc_p_col[idx_mask]
                cols[1::2] = self.dcac_dc_p_col[ref]
                data[0::2] = 1.0
                data[1::2] = -1.0
                ctrl_rows.append(rows)
                ctrl_cols.append(cols)
                ctrl_data.append(data)
            if np.any(self.dcac_acv_rep_mask):
                idx_mask = np.flatnonzero(self.dcac_acv_rep_mask).astype(np.int32, copy=False)
                ctrl_rows.append(np.repeat(self.dcac_eq_ctrl_1[idx_mask], 1))
                ctrl_cols.append(self.dcac_ac_v_col[idx_mask])
                ctrl_data.append(np.ones(idx_mask.size, dtype=np.float64))
            if np.any(self.dcac_acv_share_mask):
                idx_mask = np.flatnonzero(self.dcac_acv_share_mask).astype(np.int32, copy=False)
                ref = self.dcac_acv_ref_idx[idx_mask]
                rows = np.repeat(self.dcac_eq_ctrl_1[idx_mask], 2)
                cols = np.empty(2 * idx_mask.size, dtype=np.int32)
                data = np.empty(2 * idx_mask.size, dtype=np.float64)
                cols[0::2] = self.dcac_ac_p_col[idx_mask]
                cols[1::2] = self.dcac_ac_p_col[ref]
                data[0::2] = 1.0
                data[1::2] = -1.0
                ctrl_rows.append(rows)
                ctrl_cols.append(cols)
                ctrl_data.append(data)
            q_mask = self.dcac_ctrl_q_mask & ~self.dcac_ctrl_ac_v_mask
            if np.any(q_mask):
                idx_mask = np.flatnonzero(q_mask).astype(np.int32, copy=False)
                ctrl_rows.append(self.dcac_eq_ctrl_2[idx_mask])
                ctrl_cols.append(self.dcac_ac_q_col[idx_mask])
                ctrl_data.append(np.ones(idx_mask.size, dtype=np.float64))
            if np.any(self.dcac_acv_rep_mask):
                idx_mask = np.flatnonzero(self.dcac_acv_rep_mask).astype(np.int32, copy=False)
                ctrl_rows.append(self.dcac_eq_ctrl_2[idx_mask])
                ctrl_cols.append(self.dcac_ac_theta_col[idx_mask])
                ctrl_data.append(np.ones(idx_mask.size, dtype=np.float64))
            if np.any(self.dcac_acv_share_mask):
                idx_mask = np.flatnonzero(self.dcac_acv_share_mask).astype(np.int32, copy=False)
                ref = self.dcac_acv_ref_idx[idx_mask]
                rows = np.repeat(self.dcac_eq_ctrl_2[idx_mask], 2)
                cols = np.empty(2 * idx_mask.size, dtype=np.int32)
                data = np.empty(2 * idx_mask.size, dtype=np.float64)
                cols[0::2] = self.dcac_ac_q_col[idx_mask]
                cols[1::2] = self.dcac_ac_q_col[ref]
                data[0::2] = 1.0
                data[1::2] = -1.0
                ctrl_rows.append(rows)
                ctrl_cols.append(cols)
                ctrl_data.append(data)
            if ctrl_rows:
                self.dcac_ctrl_rows = np.concatenate(ctrl_rows).astype(np.int32, copy=False)
                self.dcac_ctrl_cols = np.concatenate(ctrl_cols).astype(np.int32, copy=False)
                self.dcac_ctrl_data = np.concatenate(ctrl_data).astype(np.float64, copy=False)

    @staticmethod
    def _rows_from_csr_indptr(indptr):
        return np.repeat(np.arange(len(indptr) - 1, dtype=np.int32), np.diff(indptr))

    @staticmethod
    def _cols_from_csc_indptr(indptr):
        return np.repeat(np.arange(len(indptr) - 1, dtype=np.int32), np.diff(indptr))

    def _sub_jacobian_pattern(self, calc, is_dc=False):
        if calc is None or getattr(calc, "total_eq", 0) == 0 or getattr(calc, "total_vars", 0) == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
        # 优先直接复用子求解器 raw COO 坐标，避免先做子块 CSC 排序归约再拆回 COO
        if is_dc:
            raw_rows = getattr(calc, "_dc_jac_raw_rows", None)
            raw_cols = getattr(calc, "_dc_jac_raw_cols", None)
            if raw_rows is not None and raw_cols is not None and raw_rows.size:
                self._global_jac_dc_uses_raw = True
                return raw_rows.astype(np.int32, copy=False), raw_cols.astype(np.int32, copy=False)
            self._global_jac_dc_uses_raw = False
            if hasattr(calc, "_dc_jac_csc_indices") and calc._dc_jac_csc_indices.size:
                return (
                    calc._dc_jac_csc_indices.astype(np.int32, copy=True),
                    self._cols_from_csc_indptr(calc._dc_jac_csc_indptr),
                )
        else:
            raw_rows = getattr(calc, "_full_jac_raw_rows", None)
            raw_cols = getattr(calc, "_full_jac_raw_cols", None)
            if raw_rows is not None and raw_cols is not None and raw_rows.size:
                self._global_jac_ac_uses_raw = True
                return raw_rows.astype(np.int32, copy=False), raw_cols.astype(np.int32, copy=False)
            std_rows = getattr(calc, "standard_jac_rows", None)
            std_cols = getattr(calc, "standard_jac_cols", None)
            if (
                std_rows is not None
                and std_cols is not None
                and std_rows.size
                and getattr(calc, "N_phi", 0) == 0
                and getattr(calc, "N_acac", 0) == 0
            ):
                self._global_jac_ac_uses_raw = True
                return std_rows.astype(np.int32, copy=False), std_cols.astype(np.int32, copy=False)
            self._global_jac_ac_uses_raw = False
        if hasattr(calc, "full_jac_csc_indices") and calc.full_jac_csc_indices.size:
            return (
                calc.full_jac_csc_indices.astype(np.int32, copy=True),
                self._cols_from_csc_indptr(calc.full_jac_csc_indptr),
            )
        if hasattr(calc, "standard_jac_csc_indices") and calc.standard_jac_csc_indices.size:
            return (
                calc.standard_jac_csc_indices.astype(np.int32, copy=True),
                self._cols_from_csc_indptr(calc.standard_jac_csc_indptr),
            )
        if is_dc and hasattr(calc, "_dc_jac_csr_indices") and calc._dc_jac_csr_indices.size:
            return (
                self._rows_from_csr_indptr(calc._dc_jac_csr_indptr),
                calc._dc_jac_csr_indices.astype(np.int32, copy=True),
            )
        if hasattr(calc, "full_jac_csr_indices") and calc.full_jac_csr_indices.size:
            return (
                self._rows_from_csr_indptr(calc.full_jac_csr_indptr),
                calc.full_jac_csr_indices.astype(np.int32, copy=True),
            )
        if hasattr(calc, "standard_jac_csr_indices") and calc.standard_jac_csr_indices.size:
            return (
                self._rows_from_csr_indptr(calc.standard_jac_csr_indptr),
                calc.standard_jac_csr_indices.astype(np.int32, copy=True),
            )
        jac = calc.get_jacobi(calc.x)
        jac = jac.tocsr()
        return self._rows_from_csr_indptr(jac.indptr), jac.indices.astype(np.int32, copy=True)

    def _sub_jacobian_cached_values(self, calc, is_dc=False):
        """Return values aligned with the raw/CSC pattern selected above."""
        if is_dc and self._global_jac_dc_uses_raw:
            data = getattr(calc, "_dc_jac_raw_data", None)
            if data is not None and np.asarray(data).size:
                return np.asarray(data, dtype=np.float64)
        if (not is_dc) and self._global_jac_ac_uses_raw:
            full_data = getattr(calc, "full_jac_raw_data", None)
            if full_data is not None and np.asarray(full_data).size:
                return np.asarray(full_data, dtype=np.float64)
            std_data = getattr(calc, "standard_jac_data", None)
            if std_data is not None and np.asarray(std_data).size:
                return np.asarray(std_data, dtype=np.float64)
        candidates = []
        if is_dc:
            candidates.append(("_dc_jac_csc_indices", "_dc_jac_csc_data"))
        candidates.extend(
            (
                ("full_jac_csc_indices", "full_jac_csc_data"),
                ("standard_jac_csc_indices", "standard_jac_csc_data"),
            )
        )
        for index_name, data_name in candidates:
            indices = getattr(calc, index_name, None)
            data = getattr(calc, data_name, None)
            if indices is not None and data is not None and np.asarray(indices).size:
                return np.asarray(data, dtype=np.float64)
        return None

    def _cache_global_jacobian_pattern(self):
        """Precompute global hybrid Jacobian CSR pattern for repeated Newton iterations."""
        self._clear_global_jacobian_pattern()
        if self.electric_eq == 0 or self.electric_vars == 0:
            return

        rows_parts = []
        cols_parts = []
        raw_count = 0

        def add_part(name, rows, cols):
            nonlocal raw_count
            rows = np.asarray(rows, dtype=np.int32)
            cols = np.asarray(cols, dtype=np.int32)
            if rows.size != cols.size:
                raise ValueError(f"Hybrid Jacobian pattern part {name!r} has mismatched row/column lengths")
            part_slice = slice(raw_count, raw_count + rows.size)
            setattr(self, f"global_jac_{name}_slice", part_slice)
            raw_count += rows.size
            if rows.size:
                rows_parts.append(rows)
                cols_parts.append(cols)

        if self.ac_calc is not None:
            ac_rows, ac_cols = self._sub_jacobian_pattern(self.ac_calc, is_dc=False)
            add_part("ac", ac_rows, ac_cols)
        if self.dc_calc is not None:
            dc_rows, dc_cols = self._sub_jacobian_pattern(self.dc_calc, is_dc=True)
            add_part("dc", dc_rows + self.ac_eq, dc_cols + self.ac_size)

        if self.N_dcac:
            add_part(
                "dcac_ac_p",
                self.dcac_ac_p_row[self.dcac_ac_p_eq_mask],
                self.dcac_ac_p_col[self.dcac_ac_p_eq_mask],
            )
            add_part(
                "dcac_ac_q",
                self.dcac_ac_q_row[self.dcac_ac_q_eq_mask],
                self.dcac_ac_q_col[self.dcac_ac_q_eq_mask],
            )
            add_part("dcac_dc_eq", self.dcac_dc_eq_rows, self.dcac_dc_eq_cols)
            add_part("dcac_loss", self.dcac_loss_rows, self.dcac_loss_cols)
            add_part("dcac_ctrl", self.dcac_ctrl_rows, self.dcac_ctrl_cols)

        self.global_jac_raw_data = np.empty(raw_count, dtype=np.float64)
        if raw_count == 0:
            self.global_jac_csr_indptr = np.zeros(self.electric_eq + 1, dtype=np.int32)
            self.global_jac_csc_indptr = np.zeros(self.electric_vars + 1, dtype=np.int32)
            return

        raw_rows = np.concatenate(rows_parts)
        raw_cols = np.concatenate(cols_parts)
        self._global_jac_raw_rows = raw_rows
        self._global_jac_raw_cols = raw_cols
        # 预填 DCAC 静态常数段，迭代时仅更新损耗方程动态偏导
        if self.N_dcac:
            for part_slice in (
                self.global_jac_dcac_ac_p_slice,
                self.global_jac_dcac_ac_q_slice,
                self.global_jac_dcac_dc_eq_slice,
            ):
                if self._slice_len(part_slice):
                    self.global_jac_raw_data[part_slice] = 1.0
            if self._slice_len(self.global_jac_dcac_ctrl_slice):
                self.global_jac_raw_data[self.global_jac_dcac_ctrl_slice] = self.dcac_ctrl_data
        # 仅预构建 NR 求解所需的 CSC 模式；CSR 模式在 get_jacobi(x) 首次需要时懒构建
        (
            self.global_jac_csc_indices,
            self.global_jac_csc_indptr,
            self.global_jac_raw_to_csc_pos,
        ) = build_compressed_pattern_from_raw_coords(raw_cols, raw_rows, self.electric_vars)
        self.global_jac_csc_data = np.empty(self.global_jac_csc_indices.size, dtype=np.float64)
        self.global_jac_csc_sum_plan = build_raw_sum_plan(self.global_jac_raw_to_csc_pos, self.global_jac_csc_data.size)

    def _ensure_global_csr_pattern(self):
        """按需懒构建全局混联雅可比的 CSR 压缩模式并缓存。"""
        if self.global_jac_raw_to_csr_pos.size or not self._global_jac_raw_rows.size:
            return
        (
            self.global_jac_csr_indices,
            self.global_jac_csr_indptr,
            self.global_jac_raw_to_csr_pos,
        ) = build_compressed_pattern_from_raw_coords(
            self._global_jac_raw_rows,
            self._global_jac_raw_cols,
            self.electric_eq,
        )
        self.global_jac_csr_data = np.empty(self.global_jac_csr_indices.size, dtype=np.float64)
        self.global_jac_csr_sum_plan = build_raw_sum_plan(
            self.global_jac_raw_to_csr_pos,
            self.global_jac_csr_data.size,
        )

    def _initial_dcac_x(self):
        if self.N_dcac == 0:
            return np.array([], dtype=np.float64)
        x = np.zeros(self.N_dcac * 3, dtype=np.float64)
        # Terminal powers are always positive into the converter, independent
        # of descriptive converter metadata.
        ac_p_control = (
            (self.dcac_ac_control_code == DCAC_AC_CONTROL_CODE["PQ"])
            & (self.dcac_dc_control_code == DCAC_DC_CONTROL_CODE["NONE"])
        )
        dc_p_control = (
            (self.dcac_ac_control_code == DCAC_AC_CONTROL_CODE["NONE"])
            & (self.dcac_dc_control_code == DCAC_DC_CONTROL_CODE["P"])
        )
        ac_p = np.where(ac_p_control, self.dcac_p_ac_set, 0.0)
        dc_p = np.where(dc_p_control, self.dcac_p_dc_set, -ac_p)
        x[0::3] = dc_p
        x[1::3] = np.where(dc_p_control, -dc_p, ac_p)
        x[2::3] = self.dcac_q_ac_set
        return x

    def _cached_state_values(self, ac_x, dc_x):
        """Reuse AC sub-solver state cache only when it belongs to the current ac_x."""
        ac_theta = ac_V = None
        dc_V = None
        if self.ac_calc is not None:
            cache = getattr(self.ac_calc, "_cache", {})
            state_owner = getattr(self.ac_calc, "_state_x_obj", None)
            ac_theta = cache.get("theta") if state_owner is ac_x else None
            ac_V = cache.get("V") if state_owner is ac_x else None
            if ac_theta is None or ac_V is None:
                ac_theta, ac_V, _, _ = self.ac_calc._extract_state_vars(ac_x)
        if self.dc_calc is not None:
            dc_V = dc_x[:self.dc_calc.N]
        return ac_theta, ac_V, dc_V

    def _append_dcac_residuals(self, ac_f, dc_f, dcac_x, ac_theta, ac_V, dc_V, out=None):
        """Mutate AC/DC nodal residuals and return DC/AC converter residual rows."""
        dcac = dcac_x.reshape(self.N_dcac, 3)
        dc_p = dcac[:, 0]
        ac_p = dcac[:, 1]
        ac_q = dcac[:, 2]
        # DCAC terminal powers are positive from each grid into the converter,
        # so both terminal values enter the existing nodal residuals directly.
        # bincount 比 np.add.at 显著更快；ac_f / dc_f 是预分配的全局 F 切片，
        # 这里用 += 把贡献加进去。
        if np.any(self.dcac_ac_p_eq_mask):
            ac_f += np.bincount(
                self.dcac_ac_p_row[self.dcac_ac_p_eq_mask],
                weights=ac_p[self.dcac_ac_p_eq_mask],
                minlength=ac_f.size,
            )
        if np.any(self.dcac_ac_q_eq_mask):
            ac_f += np.bincount(
                self.dcac_ac_q_row[self.dcac_ac_q_eq_mask],
                weights=ac_q[self.dcac_ac_q_eq_mask],
                minlength=ac_f.size,
            )
        if self.dcac_dc_eq_mask.any():
            dc_eq_active = self.dcac_dc_eq[self.dcac_dc_eq_mask]
            dc_p_active = dc_p[self.dcac_dc_eq_mask]
            dc_f += np.bincount(dc_eq_active, weights=dc_p_active, minlength=dc_f.size)

        va = ac_V[self.dcac_ac_pos]
        vd = dc_V[self.dcac_dc_pos]
        va2 = va * va
        vd2 = vd * vd
        dcac_f = out if out is not None else np.empty(self.N_dcac * 3, dtype=np.float64)
        # r1+r2 converter loss equation in per-unit power/voltage variables.
        dcac_f[0::3] = (
            vd2 * va2 * (dc_p + ac_p)
            - self.dcac_r1 * dc_p * dc_p * va2
            - self.dcac_r2 * (ac_p * ac_p + ac_q * ac_q) * vd2
        )
        f_ctrl = dcac_f[1::3]
        f_ctrl[self.dcac_ctrl_ac_p_mask] = (
            ac_p[self.dcac_ctrl_ac_p_mask] - self.dcac_p_ac_set[self.dcac_ctrl_ac_p_mask]
        )
        f_ctrl[self.dcac_ctrl_dc_p_mask] = (
            dc_p[self.dcac_ctrl_dc_p_mask] - self.dcac_p_dc_set[self.dcac_ctrl_dc_p_mask]
        )
        f_ctrl[self.dcac_dcv_rep_mask] = vd[self.dcac_dcv_rep_mask] - self.dcac_dcv_avg_set[self.dcac_dcv_rep_mask]
        if np.any(self.dcac_dcv_share_mask):
            share_idx = np.flatnonzero(self.dcac_dcv_share_mask).astype(np.int32, copy=False)
            ref = self.dcac_dcv_ref_idx[share_idx]
            f_ctrl[share_idx] = dc_p[share_idx] - dc_p[ref]
        f_ctrl[self.dcac_acv_rep_mask] = va[self.dcac_acv_rep_mask] - self.dcac_acv_v_avg_set[self.dcac_acv_rep_mask]
        if np.any(self.dcac_acv_share_mask):
            share_idx = np.flatnonzero(self.dcac_acv_share_mask).astype(np.int32, copy=False)
            ref = self.dcac_acv_ref_idx[share_idx]
            f_ctrl[share_idx] = ac_p[share_idx] - ac_p[ref]
        dcac_f[1::3] = f_ctrl
        f_second = dcac_f[2::3]
        f_second[self.dcac_ctrl_q_mask] = ac_q[self.dcac_ctrl_q_mask] - self.dcac_q_ac_set[self.dcac_ctrl_q_mask]
        f_second[self.dcac_acv_rep_mask] = (
            ac_theta[self.dcac_ac_pos[self.dcac_acv_rep_mask]]
            - self.dcac_acv_theta_avg_set[self.dcac_acv_rep_mask]
        )
        if np.any(self.dcac_acv_share_mask):
            share_idx = np.flatnonzero(self.dcac_acv_share_mask).astype(np.int32, copy=False)
            ref = self.dcac_acv_ref_idx[share_idx]
            f_second[share_idx] = ac_q[share_idx] - ac_q[ref]
        dcac_f[2::3] = f_second
        return dcac_f

    def _fill_residual_work(self, ac_f, dc_f, dcac_x, ac_theta, ac_V, dc_V):
        """Fill the preallocated global residual vector and return it."""
        if self._electric_residual_work.size != self.electric_eq:
            self._electric_residual_work = np.empty(self.electric_eq, dtype=np.float64)
        F = self._electric_residual_work
        ac_view = None
        dc_view = None
        if self.ac_eq:
            ac_view = F[:self.ac_eq]
            ac_view[:] = ac_f
        if self.dc_eq:
            dc_view = F[self.ac_eq:self.ac_eq + self.dc_eq]
            dc_view[:] = dc_f
        if self.N_dcac:
            dcac_view = F[self.dcac_eq_start:self.electric_eq]
            self._append_dcac_residuals(ac_view, dc_view, dcac_x, ac_theta, ac_V, dc_V, out=dcac_view)
        return F

    def _get_electric_f(self, x: np.ndarray) -> np.ndarray:
        """Assemble AC/DC residuals and DCAC coupling equations."""
        # 纯 AC/纯 DC 文件没有跨域耦合时，直接复用子求解器残差，避免全局向量拆装。
        if self._single_ac_newton_block:
            return self.ac_calc._get_f_work(x)
        if self._single_dc_newton_block:
            return self.dc_calc._get_f_work(x)
        ac_x, dc_x, dcac_x = self._split_x(x)
        ac_f = None
        dc_f = None
        if self.ac_calc is not None:
            ac_f = self.ac_calc._get_f_work(ac_x)
        if self.dc_calc is not None:
            dc_f = self.dc_calc._get_f_work(dc_x)
        ac_theta = ac_V = dc_V = None
        if self.N_dcac:
            ac_theta, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)
        return self._fill_residual_work(ac_f, dc_f, dcac_x, ac_theta, ac_V, dc_V)

    def _get_electric_jacobi(self, x: np.ndarray) -> csr_matrix:
        """Build the global sparse Jacobian from sub-solver blocks plus converter couplings."""
        # 单块 Newton 的 Jacobian 与子系统完全一致，不需要再包一层 hybrid CSR。
        if self._single_ac_newton_block:
            jac = self.ac_calc._get_jacobi_work(x)
            self.last_jacobian_shape = jac.shape
            return jac
        if self._single_dc_newton_block:
            jac = self.dc_calc._get_jacobi_work(x)
            self.last_jacobian_shape = jac.shape
            return jac
        _residual, jac = self._build_electric_newton_system(
            x,
            return_jacobian=True,
            jacobian_format="csr",
        )
        return jac

    @staticmethod
    def _slice_len(part_slice):
        return int(part_slice.stop - part_slice.start)

    @staticmethod
    def _jacobian_values(jac_or_data):
        if jac_or_data is None:
            return None
        if getattr(jac_or_data, "format", None) is not None:
            return jac_or_data.data
        return np.asarray(jac_or_data, dtype=np.float64)

    def _fill_dcac_global_jacobian_data(self, raw, dcac_x, ac_V, dc_V):
        if not self.N_dcac:
            return
        dcac = dcac_x.reshape(self.N_dcac, 3)
        dc_p = dcac[:, 0]
        ac_p = dcac[:, 1]
        ac_q = dcac[:, 2]

        va = ac_V[self.dcac_ac_pos]
        vd = dc_V[self.dcac_dc_pos]
        va2 = va * va
        vd2 = vd * vd
        dc_p2 = dc_p * dc_p
        ac_i2_num = ac_p * ac_p + ac_q * ac_q
        d_va = 2.0 * va * vd2 * (dc_p + ac_p) - 2.0 * self.dcac_r1 * dc_p2 * va
        loss_size = int(self.global_jac_dcac_loss_slice.stop - self.global_jac_dcac_loss_slice.start)
        if self._dcac_loss_work.size != loss_size:
            self._dcac_loss_work = np.empty(loss_size, dtype=np.float64)
        loss = self._dcac_loss_work
        cursor = 0
        for values in (
            vd2 * va2 - 2.0 * self.dcac_r1 * dc_p * va2,
            vd2 * va2 - 2.0 * self.dcac_r2 * ac_p * vd2,
            -2.0 * self.dcac_r2 * ac_q * vd2,
            d_va[self.dcac_ac_q_eq_mask],
            2.0 * vd * va2 * (dc_p + ac_p) - 2.0 * self.dcac_r2 * ac_i2_num * vd,
        ):
            stop = cursor + values.size
            loss[cursor:stop] = values
            cursor = stop
        raw[self.global_jac_dcac_loss_slice] = loss

    def _assemble_jacobian_from_precomputed_pattern(
        self,
        ac_x,
        dc_x,
        dcac_x,
        ac_j=None,
        dc_j=None,
        ac_V=None,
        dc_V=None,
        *,
        matrix_format="csr",
    ):
        if self.global_jac_raw_data.size == 0:
            return None
        raw = self.global_jac_raw_data
        if ac_j is not None and self._slice_len(self.global_jac_ac_slice):
            raw[self.global_jac_ac_slice] = self._jacobian_values(ac_j)
        if dc_j is not None and self._slice_len(self.global_jac_dc_slice):
            raw[self.global_jac_dc_slice] = self._jacobian_values(dc_j)

        if self.N_dcac and (ac_V is None or dc_V is None):
            _, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)
        self._fill_dcac_global_jacobian_data(raw, dcac_x, ac_V, dc_V)

        if matrix_format == "csc":
            apply_raw_sum_plan(self.global_jac_csc_data, raw, self.global_jac_csc_sum_plan)
            if self._global_jac_csc_matrix is None:
                self._global_jac_csc_matrix = csc_matrix(
                    (self.global_jac_csc_data, self.global_jac_csc_indices, self.global_jac_csc_indptr),
                    shape=(self.electric_eq, self.electric_vars),
                    copy=False,
                )
            jac = self._global_jac_csc_matrix
        else:
            self._ensure_global_csr_pattern()
            apply_raw_sum_plan(self.global_jac_csr_data, raw, self.global_jac_csr_sum_plan)
            jac = csr_matrix(
                (self.global_jac_csr_data, self.global_jac_csr_indices, self.global_jac_csr_indptr),
                shape=(self.electric_eq, self.electric_vars),
                copy=False,
            )
        self.last_jacobian_shape = jac.shape
        return jac

    def _assemble_jacobian(self, ac_x, dc_x, dcac_x, ac_j=None, dc_j=None, ac_V=None, dc_V=None, *, matrix_format="csr"):
        """Build the global sparse Jacobian from prepared sub-solver blocks."""
        precomputed = self._assemble_jacobian_from_precomputed_pattern(
            ac_x,
            dc_x,
            dcac_x,
            ac_j=ac_j,
            dc_j=dc_j,
            ac_V=ac_V,
            dc_V=dc_V,
            matrix_format=matrix_format,
        )
        if precomputed is not None:
            return precomputed

        row_parts = []
        col_parts = []
        data_parts = []
        if ac_j is not None:
            ac_coo = ac_j.tocoo()
            row_parts.append(ac_coo.row)
            col_parts.append(ac_coo.col)
            data_parts.append(ac_coo.data)
        target_shape = (self.electric_eq, self.electric_vars)
        if dc_j is not None:
            dc_coo = dc_j.tocoo()
            row_parts.append(dc_coo.row + self.ac_eq)
            col_parts.append(dc_coo.col + self.ac_size)
            data_parts.append(dc_coo.data)

        if self.N_dcac and (ac_V is None or dc_V is None):
            _, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)
        if self.N_dcac:
            self._append_dcac_jacobian_terms(row_parts, col_parts, data_parts, dcac_x, ac_V, dc_V)

        if row_parts:
            rows = np.concatenate(row_parts)
            cols = np.concatenate(col_parts)
            data = np.concatenate(data_parts)
            nonzero = data != 0.0
            if not np.all(nonzero):
                rows = rows[nonzero]
                cols = cols[nonzero]
                data = data[nonzero]
            jac = coo_matrix((data, (rows, cols)), shape=target_shape).tocsr()
        else:
            jac = coo_matrix(target_shape, dtype=np.float64).tocsr()
        if matrix_format == "csc":
            jac = jac.tocsc()
        self.last_jacobian_shape = jac.shape
        return jac

    def _build_electric_newton_system(
        self,
        x: np.ndarray,
        *,
        return_jacobian=True,
        jacobian_format="csc",
    ):
        """Build one global residual/Jacobian while reusing AC/DC equation caches."""
        if self._single_ac_newton_block:
            F, J = self.ac_calc._build_newton_system(
                x,
                return_jacobian=return_jacobian,
                jacobian_format=jacobian_format,
            )
            if J is not None:
                self.last_jacobian_shape = J.shape
            return F, J
        if self._single_dc_newton_block:
            F, J = self.dc_calc._build_newton_system(
                x,
                return_jacobian=return_jacobian,
                jacobian_format=jacobian_format,
            )
            if J is not None:
                self.last_jacobian_shape = J.shape
            return F, J
        ac_x, dc_x, dcac_x = self._split_x(x)
        ac_f = ac_j = None
        dc_f = dc_j = None
        if self.ac_calc is not None:
            if return_jacobian:
                ac_sub_fmt = "raw" if self._global_jac_ac_uses_raw else "csc"
                ac_f, ac_j = self.ac_calc._build_newton_system(
                    ac_x,
                    return_jacobian=False,
                    jacobian_format=ac_sub_fmt,
                )
            else:
                ac_f = self.ac_calc._get_f_work(ac_x)
            if return_jacobian and ac_j is None and self._slice_len(self.global_jac_ac_slice):
                ac_j = self._sub_jacobian_cached_values(self.ac_calc, is_dc=False)
            if return_jacobian and (
                ac_j is None
                or (
                    self.global_jac_raw_data.size == 0
                    and getattr(ac_j, "tocoo", None) is None
                )
            ):
                ac_j = self.ac_calc._get_jacobi_work(ac_x)
        if self.dc_calc is not None:
            if return_jacobian:
                dc_sub_fmt = "raw" if self._global_jac_dc_uses_raw else "csc"
                dc_f, dc_j = self.dc_calc._build_newton_system(
                    dc_x,
                    return_jacobian=False,
                    jacobian_format=dc_sub_fmt,
                )
            else:
                dc_f = self.dc_calc._get_f_work(dc_x)
            if return_jacobian and dc_j is None and self._slice_len(self.global_jac_dc_slice):
                dc_j = self._sub_jacobian_cached_values(self.dc_calc, is_dc=True)
            if return_jacobian and (
                dc_j is None
                or (
                    self.global_jac_raw_data.size == 0
                    and getattr(dc_j, "tocoo", None) is None
                )
            ):
                dc_j = self.dc_calc._get_jacobi_work(dc_x)

        ac_theta = ac_V = dc_V = None
        if self.N_dcac:
            ac_theta, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)

        F = self._fill_residual_work(ac_f, dc_f, dcac_x, ac_theta, ac_V, dc_V)
        if not return_jacobian:
            return F, None
        J = self._assemble_jacobian(
            ac_x,
            dc_x,
            dcac_x,
            ac_j,
            dc_j,
            ac_V,
            dc_V,
            matrix_format=jacobian_format,
        )
        return F, J

    def _build_electric_jacobian_from_cached_state(
        self,
        x: np.ndarray,
        *,
        jacobian_format="csc",
    ):
        """Build the electric Jacobian directly from the AC/DC state cached during residual evaluation."""
        if self._single_ac_newton_block:
            ac = self.ac_calc
            theta, V, phi_re, phi_im = ac._extract_state_vars(x, update_cache=False)
            J = ac._get_jacobi_from_cached_state(
                theta,
                V,
                phi_re,
                phi_im,
                Sbus=ac._last_Sbus,
                matrix_format=jacobian_format,
                build_matrix=True,
            )
            self.last_jacobian_shape = J.shape
            return J
        if self._single_dc_newton_block:
            dc = self.dc_calc
            terms = getattr(dc, "_last_terms", None)
            if terms is None:
                terms = dc._eval_newton_terms(dc.G, x)
            J = dc._get_jacobi_from_terms(
                dc.G,
                x,
                terms,
                matrix_format=jacobian_format,
                build_matrix=True,
            )
            self.last_jacobian_shape = J.shape
            return J

        ac_x, dc_x, dcac_x = self._split_x(x)
        ac_j = None
        dc_j = None
        if self.ac_calc is not None:
            ac = self.ac_calc
            need_matrix = self.global_jac_raw_data.size == 0
            ac_sub_fmt = "raw" if (not need_matrix and self._global_jac_ac_uses_raw) else "csc"
            theta, V, phi_re, phi_im = ac._extract_state_vars(ac_x, update_cache=False)
            ac_j = ac._get_jacobi_from_cached_state(
                theta,
                V,
                phi_re,
                phi_im,
                Sbus=ac._last_Sbus,
                matrix_format=ac_sub_fmt,
                build_matrix=need_matrix,
            )
            if ac_j is None and self._slice_len(self.global_jac_ac_slice):
                ac_j = self._sub_jacobian_cached_values(ac, is_dc=False)
            if ac_j is None or (need_matrix and getattr(ac_j, "tocoo", None) is None):
                ac_j = ac._get_jacobi_work(ac_x)
        if self.dc_calc is not None:
            dc = self.dc_calc
            need_matrix = self.global_jac_raw_data.size == 0
            dc_sub_fmt = "raw" if (not need_matrix and self._global_jac_dc_uses_raw) else "csc"
            terms = getattr(dc, "_last_terms", None)
            if terms is None:
                terms = dc._eval_newton_terms(dc.G, dc_x)
            dc_j = dc._get_jacobi_from_terms(
                dc.G,
                dc_x,
                terms,
                matrix_format=dc_sub_fmt,
                build_matrix=need_matrix,
            )
            if dc_j is None and self._slice_len(self.global_jac_dc_slice):
                dc_j = self._sub_jacobian_cached_values(dc, is_dc=True)
            if dc_j is None or (need_matrix and getattr(dc_j, "tocoo", None) is None):
                dc_j = dc._get_jacobi_work(dc_x)

        ac_V = dc_V = None
        if self.N_dcac:
            _ac_theta, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)

        return self._assemble_jacobian(
            ac_x,
            dc_x,
            dcac_x,
            ac_j,
            dc_j,
            ac_V,
            dc_V,
            matrix_format=jacobian_format,
        )

    def _build_newton_system(
        self,
        x: np.ndarray,
        *,
        return_jacobian=True,
        jacobian_format="csc",
        thermal_only_jacobian: bool = False,
    ):
        """Assemble every energy-domain block into one sparse Newton system."""
        if not self.fluid_calcs:
            return self._build_electric_newton_system(
                x,
                return_jacobian=return_jacobian,
                jacobian_format=jacobian_format,
            )

        residual_parts = []
        jacobian_blocks = []
        if self.electric_eq:
            need_elec_j = bool(return_jacobian and not thermal_only_jacobian)
            electric_f, electric_j = self._build_electric_newton_system(
                x[: self.electric_vars],
                return_jacobian=need_elec_j,
                jacobian_format="csc",
            )
            residual_parts.append(np.asarray(electric_f, dtype=np.float64).copy())
            if return_jacobian:
                jacobian_blocks.append(
                    electric_j
                    if need_elec_j
                    else csc_matrix((self.electric_eq, self.electric_vars), dtype=np.float64)
                )

        for name, calc in self.fluid_calcs.items():
            state = x[self.fluid_state_slices[name]]
            is_th_calc = bool(
                getattr(calc.network, "steam", False) or getattr(calc.network, "thermal", False)
            )
            need_fl_j = bool(return_jacobian and (not thermal_only_jacobian or is_th_calc))
            # 定压蒸汽源节点（balance_row < 0）上的蒸汽-电耦合流量增量在牛顿评估期间临时同步至 demand/fixed_injection，
            # 确保压控源出力与节点混流比焓方程在耦合求解期实时闭环（try/finally 原子还原，不污染基准网络）
            _saved_steam_dem = None
            _saved_steam_fix = None
            if name == "steam" and self.energy_coupling_plans:
                _s_net = calc.network
                for _p_st in self.energy_coupling_plans:
                    if _p_st.steam_electric and _p_st.dependent.domain == "steam" and _p_st.dependent.balance_row < 0:
                        if _saved_steam_dem is None:
                            _saved_steam_dem = _s_net.demand.copy()
                            _saved_steam_fix = _s_net.fixed_injection.copy()
                        _q_cur_st = float(x[_p_st.state_col])
                        if _p_st.dependent.kind == "load":
                            _lp_st = int(_p_st.dependent.device_pos)
                            _np_st = int(_s_net.load_node_pos[_lp_st])
                            _s_net.demand[_np_st] += _q_cur_st - float(_s_net.load_flow_set[_lp_st])
                        elif _p_st.dependent.kind in {"source", "storage"}:
                            _sp_st = int(_p_st.dependent.device_pos)
                            _np_st = int(_s_net.source_node_pos[_sp_st])
                            _s_net.fixed_injection[_np_st] += _q_cur_st - float(_s_net.source_flow_set[_sp_st])
            try:
                residual, jacobian = calc._build_newton_system(
                    state,
                    return_jacobian=need_fl_j,
                    jacobian_format="csc",
                )
            finally:
                if _saved_steam_dem is not None:
                    calc.network.demand[:] = _saved_steam_dem
                    calc.network.fixed_injection[:] = _saved_steam_fix
            residual_parts.append(np.asarray(residual, dtype=np.float64))
            if return_jacobian:
                jacobian_blocks.append(
                    jacobian
                    if need_fl_j
                    else csc_matrix((calc.total_eq, calc.total_vars), dtype=np.float64)
                )

        coupling_count = len(self.energy_coupling_plans)
        if coupling_count:
            residual_parts.append(np.zeros(coupling_count, dtype=np.float64))
            if return_jacobian:
                jacobian_blocks.append(
                    coo_matrix((coupling_count, coupling_count), dtype=np.float64)
                )

        residual = (
            np.concatenate(residual_parts)
            if residual_parts
            else np.empty(0, dtype=np.float64)
        )
        if not return_jacobian:
            self._apply_energy_coupling_terms(
                x,
                residual,
                None,
                jacobian_format=jacobian_format,
            )
            return residual, None
        jacobian = block_diag(jacobian_blocks, format=jacobian_format)
        jacobian = self._apply_energy_coupling_terms(
            x,
            residual,
            jacobian,
            jacobian_format=jacobian_format,
        )
        self.last_jacobian_shape = jacobian.shape
        return residual, jacobian

    def get_f(self, x: np.ndarray) -> np.ndarray:
        """Return a residual snapshot independent of the Newton workspace."""
        return self._build_newton_system(x, return_jacobian=False)[0].copy()

    def get_jacobi(self, x: np.ndarray) -> csr_matrix:
        """Return an independent CSR snapshot, including its index arrays."""
        _, jac = self._build_newton_system(x, return_jacobian=True, jacobian_format="csr")
        return jac.copy()

    def _append_dcac_jacobian_terms(self, row_parts, col_parts, data_parts, dcac_x, ac_V, dc_V):
        """Append DC/AC converter Jacobian entries to global COO buffers."""
        n = self.N_dcac
        dcac = dcac_x.reshape(n, 3)
        dc_p = dcac[:, 0]
        ac_p = dcac[:, 1]
        ac_q = dcac[:, 2]

        if np.any(self.dcac_ac_p_eq_mask):
            row_parts.append(self.dcac_ac_p_row[self.dcac_ac_p_eq_mask])
            col_parts.append(self.dcac_ac_p_col[self.dcac_ac_p_eq_mask])
            data_parts.append(self.dcac_ones[self.dcac_ac_p_eq_mask])
        if np.any(self.dcac_ac_q_eq_mask):
            row_parts.append(self.dcac_ac_q_row[self.dcac_ac_q_eq_mask])
            col_parts.append(self.dcac_ac_q_col[self.dcac_ac_q_eq_mask])
            data_parts.append(self.dcac_ones[self.dcac_ac_q_eq_mask])
        if self.dcac_dc_eq_rows.size:
            row_parts.append(self.dcac_dc_eq_rows)
            col_parts.append(self.dcac_dc_eq_cols)
            data_parts.append(self.dcac_dc_eq_ones)

        va = ac_V[self.dcac_ac_pos]
        vd = dc_V[self.dcac_dc_pos]
        va2 = va * va
        vd2 = vd * vd
        dc_p2 = dc_p * dc_p
        ac_i2_num = ac_p * ac_p + ac_q * ac_q
        d_va = 2.0 * va * vd2 * (dc_p + ac_p) - 2.0 * self.dcac_r1 * dc_p2 * va
        loss_data = np.concatenate(
            (
                vd2 * va2 - 2.0 * self.dcac_r1 * dc_p * va2,
                vd2 * va2 - 2.0 * self.dcac_r2 * ac_p * vd2,
                -2.0 * self.dcac_r2 * ac_q * vd2,
                d_va[self.dcac_ac_q_eq_mask],
                2.0 * vd * va2 * (dc_p + ac_p) - 2.0 * self.dcac_r2 * ac_i2_num * vd,
            )
        )
        row_parts.append(self.dcac_loss_rows)
        col_parts.append(self.dcac_loss_cols)
        data_parts.append(loss_data)

        if self.dcac_ctrl_rows.size:
            row_parts.append(self.dcac_ctrl_rows)
            col_parts.append(self.dcac_ctrl_cols)
            data_parts.append(self.dcac_ctrl_data)

    def _single_block(self):
        if self._single_ac_newton_block:
            return "ac", self.ac_calc, self.ac_eq, self.ac_size
        if self._single_dc_newton_block:
            return "dc", self.dc_calc, self.dc_eq, self.dc_size
        return None, None, 0, 0

    def _hybrid_summary(self):
        summary = {
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "normF": float(self.normF),
        }
        if self.failure_reason:
            summary["failure_reason"] = self.failure_reason
        return summary

    def _ac_array_summary(self, ac_result):
        if not ac_result:
            return None
        bus = ac_result.get("bus")
        if bus is None:
            return None
        return {
            "node_id": bus[:, AC_BUS_COLS["idx"]].astype(np.int64, copy=True),
            "voltage": bus[:, AC_BUS_COLS["voltage"]].copy(),
            "angle": bus[:, AC_BUS_COLS["angle"]].copy(),
            "summary": {
                "converged": bool(self.converged),
                "iterations": int(self.iterations),
                "normF": float(self.normF),
            },
        }

    def _dc_array_summary(self, dc_result):
        if not dc_result:
            return None
        bus = dc_result.get("bus")
        if bus is None:
            return None
        return {
            "node_id": bus[:, DC_BUS_COLS["idx"]].astype(np.int64, copy=True),
            "voltage": bus[:, DC_BUS_COLS["voltage"]].copy(),
            "summary": {
                "converged": bool(self.converged),
                "iterations": int(self.iterations),
                "normF": float(self.normF),
            },
        }

    def _set_array_result(self, ac_result, dc_result, dcac_result=None):
        self.result = {
            "ac": ac_result,
            "dc": dc_result,
            "dcac": (
                np.zeros((0, 5), dtype=np.float64)
                if dcac_result is None
                else dcac_result
            ),
            "summary": self._hybrid_summary(),
        }

    def _sync_single_subsolver_result(self, kind):
        ac_result = self.ac_calc.result if kind == "ac" else self._skipped_ac_result
        dc_result = self.dc_calc.result if kind == "dc" else self._skipped_dc_result
        if kind == "ac" and (
            self.result_mode == "full"
            or getattr(self.network.ac, "_lf_lightweight", False)
        ):
            self._write_ac_ppc_result_to_network()
        elif kind == "dc" and (
            self.result_mode == "full"
            or getattr(self.network.dc, "_lf_lightweight", False)
        ):
            self._write_dc_ppc_result_to_network()
        self._write_skipped_results_to_network()

        if self.result_mode == "full":
            self._set_array_result(ac_result, dc_result)
            self.lf_result = (
                None if self.skip_lf_result else self._build_lf_result()
            )
        elif self.result_mode == "array":
            self._set_array_result(ac_result, dc_result)
            self.lf_result = None
        elif self.result_mode == "summary":
            summary = self._hybrid_summary()
            self.result = {
                "ac": self._ac_array_summary(ac_result),
                "dc": self._dc_array_summary(dc_result),
                "hybrid": summary,
                "summary": summary,
            }
            self.lf_result = None
        else:
            self.result = {}
            self.lf_result = None

    def _write_skipped_results_to_network(self):
        if self.ac_calc is None:
            if self._skipped_ac_result is not None:
                self.network.ac.result = self._skipped_ac_result
            if not getattr(self.network.ac, "_lf_lightweight", False):
                _zero_skipped_object_side(self.network.ac, _AC_SKIPPED_OBJECT_ATTRS)
        if self.dc_calc is None:
            if self._skipped_dc_result is not None:
                self.network.dc.result = self._skipped_dc_result
            if not getattr(self.network.dc, "_lf_lightweight", False):
                _zero_skipped_object_side(self.network.dc, _DC_SKIPPED_OBJECT_ATTRS)

    def _finish_empty_system(self) -> int:
        self.converged = True
        self.iterations = 0
        self.normF = 0.0
        self.failure_reason = ""
        self._write_skipped_results_to_network()
        if self.result_mode == "none":
            self.result = {}
            self.lf_result = None
        elif self.result_mode == "summary":
            summary = self._hybrid_summary()
            self.result = {
                "ac": self._ac_array_summary(self._skipped_ac_result),
                "dc": self._dc_array_summary(self._skipped_dc_result),
                "hybrid": summary,
                "summary": summary,
            }
            self.lf_result = None
        else:
            self._set_array_result(self._skipped_ac_result, self._skipped_dc_result)
            self.lf_result = None if self.result_mode == "array" else self._build_lf_result()
        return 0

    @staticmethod
    def _call_subsolver_without_object_writeback(subcalc, callback):
        network_writeback = getattr(subcalc, "_network_writeback", None)
        subcalc._network_writeback = None
        try:
            return callback()
        finally:
            subcalc._network_writeback = network_writeback

    def _run_single_subsolver(self, kind, subcalc, eq_count, var_count):
        subcalc.verbose = self.verbose
        subcalc.result_mode = "array"
        subcalc.keep_node_objects = False
        subcalc.skip_lf_result = True
        rc = self._call_subsolver_without_object_writeback(
            subcalc,
            subcalc._run_newton_raphson,
        )
        self.x = subcalc.x
        self.converged = bool(subcalc.converged)
        self.iterations = int(subcalc.iterations)
        self.normF = float(subcalc.normF)
        self.failure_reason = str(getattr(subcalc, "failure_reason", "") or "")
        self.last_jacobian_shape = (eq_count, var_count)
        self._sync_single_subsolver_result(kind)
        return rc

    def run(self, result_mode=None) -> int:
        try:
            if self._prepared:
                self._reapply_fixed_fluid_endpoint_values()
            electric_rc = self._run_electric(result_mode=result_mode)
            return self._finish_multi_energy_run(electric_rc)
        except Exception as exc:
            self._invalidate_electric_solution(exc)
            raise
        finally:
            # 求解结束或异常退出后恢复耦合准备阶段临时覆写的流体固定端点设定值，防止污染原网络对象
            self._restore_fixed_fluid_endpoint_values()

    def _run_electric(self, result_mode=None) -> int:
        """Execute unified Newton iterations over the full hybrid state vector."""
        if result_mode is not None:
            self.result_mode = self._normalize_result_mode(result_mode)
            self._sync_sub_result_modes()
        self.prepare()
        if (
            self.total_vars == 0
            and self.total_eq == 0
            and self.ac_calc is None
            and self.dc_calc is None
        ):
            if self.fluid_calcs:
                self.converged = True
                self.iterations = 0
                self.normF = 0.0
                self.failure_reason = ""
                self._write_back()
                return 0
            return self._finish_empty_system()
        return self._run_newton_raphson()

    def _finish_multi_energy_run(self, electric_rc: int) -> int:
        global_converged = bool(self.converged)
        if self.electric_eq:
            electric_f = self.get_f(self.x)[: self.electric_eq]
            self.electric_converged = bool(
                np.linalg.norm(electric_f, np.inf) < self.tol
            )
        else:
            self.electric_converged = True
        self.fluid_rc = {}
        self.fluid_errors = {}
        for name, calc in self.fluid_calcs.items():
            rc = 0 if calc.converged else 1
            self.fluid_rc[name] = rc
            if rc != 0 or not calc.converged:
                self.fluid_errors[name] = str(
                    getattr(calc, "failure_reason", "") or "fluid load flow did not converge"
                )
        fluids_converged = all(
            rc == 0 and self.fluid_calcs[name].converged
            for name, rc in self.fluid_rc.items()
        )
        self.converged = bool(global_converged and self.electric_converged and fluids_converged)
        self.coupling_results = self._build_energy_coupling_results()
        self._attach_multi_energy_results()
        if self.fluid_errors:
            details = "; ".join(f"{name}: {reason}" for name, reason in self.fluid_errors.items())
            self.failure_reason = "; ".join(
                item for item in (self.failure_reason, details) if item
            )
        if electric_rc == 0 and self.converged:
            return 0
        return electric_rc if electric_rc != 0 else 1

    def _terminal_result_value(self, terminal) -> Tuple[Optional[float], str]:
        domain = terminal.domain
        device_type = terminal.device_type
        device_idx = int(terminal.device_idx)
        if domain in self.fluid_calcs:
            calc = self.fluid_calcs[domain]
            network = calc.network
            # 归一化双回路热网设备别名（HeatSource2/HeatLoad2/HeatNode2/HeatStorage2）
            norm_dt_tr = (
                device_type[:-1]
                if device_type in ("HeatSource2", "HeatLoad2", "HeatNode2", "HeatStorage2")
                else device_type
            )
            if norm_dt_tr.endswith(("Source", "Storage")):
                for pos, device in enumerate(network.sources):
                    is_storage = norm_dt_tr.endswith("Storage")
                    if (
                        bool(network.source_is_storage[pos]) == is_storage
                        and int(device.idx) == device_idx
                    ):
                        return float(calc.source_flow[pos]), "flow"
            if norm_dt_tr.endswith("Load"):
                lf_res_tr = getattr(calc, "lf_result", None)
                lf_arrays_tr = getattr(lf_res_tr, "arrays", None) if lf_res_tr is not None else None
                load_flow_res = lf_arrays_tr.get("load_flow") if isinstance(lf_arrays_tr, dict) else None
                for pos, device in enumerate(network.loads):
                    if int(device.idx) == device_idx:
                        if load_flow_res is not None and pos < len(load_flow_res):
                            return float(load_flow_res[pos]), "flow"
                        return float(network.load_flow_set[pos]), "flow"
            if norm_dt_tr.endswith("Node"):
                for pos, device in enumerate(network.nodes):
                    if int(device.idx) == device_idx:
                        return float(calc.pressure[pos]), "pressure"
            # 支持受控流体边设备（*Pump / *Compressor / *PressureReducer / *Valve / *Pipe）结果查询
            edge_kind_targets = None
            if norm_dt_tr.endswith("Pump"):
                edge_kind_targets = {"PUMP", "CONTROLLER"}
            elif norm_dt_tr.endswith("Compressor"):
                edge_kind_targets = {"COMPRESSOR", "CONTROLLER"}
            elif norm_dt_tr.endswith("PressureReducer"):
                edge_kind_targets = {"PRESSURE_REDUCER", "PRESSUREREDUCER", "CONTROLLER"}
            elif norm_dt_tr.endswith("Valve"):
                edge_kind_targets = {"VALVE"}
            elif norm_dt_tr.endswith("Pipe"):
                edge_kind_targets = {"PIPE"}
            if edge_kind_targets is not None:
                for pos, edge in enumerate(network.edges):
                    if str(getattr(edge, "kind", "")).upper() in edge_kind_targets and int(edge.idx) == device_idx:
                        if pos < len(calc.edge_flow):
                            return float(calc.edge_flow[pos]), "flow"
            return None, ""
        if domain not in {"ac", "dc"}:
            return None, ""
        if domain == "ac":
            table_key = "load" if device_type == "ACLoad" else "gen"
            columns = AC_LOAD_COLS if table_key == "load" else AC_GEN_COLS
            sub_res = getattr(self.ac_calc, "result", None) if self.ac_calc is not None else None
            ppc = sub_res if (isinstance(sub_res, dict) and table_key in sub_res) else self._ac_ppc
        else:
            table_key = "load" if device_type == "DCLoad" else "gen"
            columns = DC_LOAD_COLS if table_key == "load" else DC_GEN_COLS
            sub_res = getattr(self.dc_calc, "result", None) if self.dc_calc is not None else None
            ppc = sub_res if (isinstance(sub_res, dict) and table_key in sub_res) else self._dc_ppc
        if not isinstance(ppc, dict):
            return None, ""
        table = np.asarray(ppc.get(table_key, ()), dtype=np.float64)
        if table.ndim != 2 or table.size == 0:
            return None, ""
        idx_col = columns.get("idx", 0)
        p_col = columns.get("p")
        if p_col is None:
            return None, ""
        rows = np.flatnonzero(table[:, idx_col].astype(np.int64, copy=False) == device_idx)
        if rows.size == 0:
            return None, ""
        return float(table[int(rows[0]), p_col]), "pu"

    def _build_energy_coupling_results(self) -> List[object]:
        results = []
        plans = {
            (plan.coupling.table_name, int(plan.coupling.idx)): plan
            for plan in self.energy_coupling_plans
        }
        for coupling in self.multi_energy.couplings:
            plan = plans.get((coupling.table_name, int(coupling.idx)))
            electric_value = None
            source_flow = None
            t_out = None
            t_return = None
            if plan is None:
                t1_value, t1_unit = self._terminal_result_value(coupling.t1)
                t2_value, t2_unit = self._terminal_result_value(coupling.t2)
            elif plan.electric_heat:
                electric_value = (
                    plan.electric_setpoint
                    if coupling.control_type == "P"
                    else float(self.x[plan.state_col])
                )
                t_out = (
                    float(self.x[plan.state_col])
                    if coupling.control_type == "P"
                    else plan.supply_temperature_set
                )
                source_flow, _columns, _derivatives = self._energy_endpoint_value_and_derivative(
                    plan.heat,
                    self.x,
                )
                t_return = float(self.x[plan.return_temperature_col])
                if plan.t1 is plan.electric:
                    t1_value, t2_value = electric_value, t_out
                    t1_unit, t2_unit = "pu", "degC"
                else:
                    t1_value, t2_value = t_out, electric_value
                    t1_unit, t2_unit = "degC", "pu"
            elif plan.gas_heat:
                gas_value = (
                    plan.gas_setpoint
                    if coupling.control_type == "FLOW"
                    else float(self.x[plan.state_col])
                )
                t_out = (
                    float(self.x[plan.state_col])
                    if coupling.control_type == "FLOW"
                    else plan.supply_temperature_set
                )
                source_flow, _columns, _derivatives = self._energy_endpoint_value_and_derivative(
                    plan.heat,
                    self.x,
                )
                t_return = float(self.x[plan.return_temperature_col])
                if plan.t1 is plan.gas:
                    t1_value, t2_value = gas_value, t_out
                    t1_unit, t2_unit = "Nm3/h", "degC"
                else:
                    t1_value, t2_value = t_out, gas_value
                    t1_unit, t2_unit = "degC", "Nm3/h"
            elif plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric:
                dependent_value = float(self.x[plan.state_col])
                controlled_value = float(plan.controlled_setpoint)
                if plan.t1 is plan.controlled:
                    t1_value, t2_value = controlled_value, dependent_value
                else:
                    t1_value, t2_value = dependent_value, controlled_value
                fluid_unit = "t/h" if plan.steam_electric else ("kg/s" if plan.water_electric else "Nm3/h")
                t1_unit = "pu" if plan.t1.domain in {"ac", "dc"} else fluid_unit
                t2_unit = "pu" if plan.t2.domain in {"ac", "dc"} else fluid_unit
            else:
                if plan.adjustable is plan.t1:
                    t1_value = float(self.x[plan.state_col])
                    t2_value, _columns, _derivatives = (
                        self._energy_endpoint_value_and_derivative(
                            plan.t2,
                            self.x,
                        )
                    )
                else:
                    t1_value, _columns, _derivatives = (
                        self._energy_endpoint_value_and_derivative(
                            plan.t1,
                            self.x,
                        )
                    )
                    t2_value = float(self.x[plan.state_col])
                t1_unit = "pu" if plan.t1.domain in {"ac", "dc"} else "flow"
                t2_unit = "pu" if plan.t2.domain in {"ac", "dc"} else "flow"
            residual = None
            status = "inactive" if not coupling.active else "linked"
            if coupling.active and (t1_value is None or t2_value is None):
                status = "unavailable"
            elif coupling.active and coupling.is_electric_heat_control and plan is not None:
                residual = electric_heat_balance_residual(
                    coupling,
                    electric_value,
                    source_flow,
                    t_out,
                    t_return,
                    plan.heat_capacity,
                    plan.power_scale,
                )
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active and coupling.is_gas_heat_control and plan is not None:
                gas_value = t1_value if coupling.t1.domain == "gas" else t2_value
                residual = gas_heat_balance_residual(
                    coupling,
                    gas_value,
                    source_flow,
                    t_out,
                    t_return,
                    plan.heat_capacity,
                )
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active and coupling.is_hydrogen_electric_control and plan is not None:
                electric_value = t1_value if coupling.t1.domain in {"ac", "dc"} else t2_value
                hydro_value = t1_value if coupling.t1.domain == "hydro" else t2_value
                residual = hydrogen_electric_balance_residual(
                    coupling,
                    electric_value,
                    hydro_value,
                    float(getattr(self.network, "p_base_kW", 1.0)),
                )
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active and coupling.is_gas_electric_control and plan is not None:
                electric_value = t1_value if coupling.t1.domain in {"ac", "dc"} else t2_value
                gas_value = t1_value if coupling.t1.domain == "gas" else t2_value
                residual = gas_electric_balance_residual(
                    coupling,
                    electric_value,
                    gas_value,
                    float(getattr(self.network, "p_base_kW", 1.0)),
                )
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active and coupling.is_water_electric_control and plan is not None:
                electric_value = t1_value if coupling.t1.domain in {"ac", "dc"} else t2_value
                water_value = t1_value if coupling.t1.domain == "water" else t2_value
                residual = water_electric_balance_residual(
                    coupling,
                    electric_value,
                    water_value,
                    float(getattr(self.network, "p_base_kW", 1.0)),
                )
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active and coupling.is_steam_electric_control and plan is not None:
                electric_value = t1_value if coupling.t1.domain in {"ac", "dc"} else t2_value
                steam_value = t1_value if coupling.t1.domain == "steam" else t2_value
                residual = steam_electric_balance_residual(
                    coupling,
                    electric_value,
                    steam_value,
                    float(self.x[plan.steam_enthalpy_col]),
                    plan.condensate_enthalpy,
                    plan.power_scale,
                )
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active and (
                coupling.is_electric_heat_control
                or coupling.is_gas_heat_control
                or coupling.is_hydrogen_electric_control
                or coupling.is_gas_electric_control
                or coupling.is_water_electric_control
                or coupling.is_steam_electric_control
            ):
                status = "unavailable"
            elif coupling.active and coupling.supports_energy_balance and coupling.energy_factor is not None:
                factor = float(coupling.energy_factor)
                eff = 1.0 if coupling.efficiency is None else float(coupling.efficiency)
                both_fluid_b = (t1_unit != "pu") and (t2_unit != "pu")
                t1_energy = (
                    abs(t1_value) * self.network.p_base_kW
                    if t1_unit == "pu"
                    else abs(t1_value) * factor
                )
                t2_energy = (
                    abs(t2_value) * self.network.p_base_kW
                    if t2_unit == "pu"
                    else abs(t2_value) * (1.0 if both_fluid_b else factor)
                )
                residual = t2_energy - t1_energy * eff
                status = "balanced" if abs(residual) <= max(self.tol, 1e-9) else "mismatch"
            elif coupling.active:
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
                    g2h_coeff=coupling.g2h_coeff,
                    e2w_coeff=coupling.e2w_coeff,
                    w2e_coeff=coupling.w2e_coeff,
                    t1_value=t1_value,
                    t1_unit=t1_unit,
                    t2_value=t2_value,
                    t2_unit=t2_unit,
                    efficiency=coupling.efficiency,
                    energy_factor=coupling.energy_factor,
                    source_flow=source_flow,
                    t_out=t_out,
                    t_return=t_return,
                    residual=residual,
                    status=status,
                )
            )
        return results

    def _attach_multi_energy_results(self) -> None:
        # Keep the electric-only result contract compact.  In particular,
        # ``none`` must remain an empty result and array/summary modes must not
        # grow fluid-only keys when no fluid solver or coupling is present.
        if self.result_mode == "none":
            return
        if not self.fluid_calcs and not self.coupling_results:
            return
        fluid_results = {
            name: calc.lf_result for name, calc in self.fluid_calcs.items()
        }
        fluid_summary = {
            name: {
                "converged": bool(calc.converged),
                "iterations": int(calc.iterations),
                "residual": float(calc.normF),
                "nodes": len(calc.network.nodes),
                "edges": len(calc.network.edges),
                "dead_islands": len(
                    calc.hydraulic_presolve.get("dead_island_ids", ())
                ),
            }
            for name, calc in self.fluid_calcs.items()
        }
        if isinstance(self.result, dict):
            self.result["fluids"] = fluid_summary
            self.result["couplings"] = self.coupling_results
        if self.result_mode == "full" and self.lf_result is None:
            self.lf_result = self._build_lf_result()
        if self.lf_result is not None:
            self.lf_result.rc = 0 if self.converged else -1
            self.lf_result.fluid = fluid_results
            self.lf_result.fluid_calcs = dict(self.fluid_calcs)
            self.lf_result.fluid_warnings = list(self.multi_energy.warnings)
            self.lf_result.fluid_errors = dict(self.fluid_errors)
            self.lf_result.couplings = list(self.coupling_results)

    def _run_newton_raphson(self) -> int:
        """Solve the complete hybrid Jacobian; delegate only uncoupled one-side files."""
        kind, subcalc, eq_count, var_count = self._single_block()
        if subcalc is not None:
            return self._run_single_subsolver(kind, subcalc, eq_count, var_count)

        self.converged = False
        self.iterations = 0
        self.failure_reason = ""
        self.espr_diagnostics = None
        x_start = self.x.copy()
        x = self.x.copy()

        # 显式 ESPR-Newton 高可靠模式（交直流走 ESPR-Newton，含流体多能流走 ME-ESPR-Newton）
        if (
            self.solver_mode == "espr"
            and self.total_vars > 0
            and self.total_vars == self.total_eq
        ):
            if not self.fluid_calcs:
                ok_e, x_e, F_e, nf_e, diag_e = _run_espr_newton_hybrid(
                    self,
                    x_start,
                    tol=float(self.tol),
                    config=self.espr_config,
                )
            else:
                from lfcore.multi_energy_ill_solver import MEESPRConfig, run_me_espr_newton

                me_cfg = self.espr_config if isinstance(self.espr_config, MEESPRConfig) else None
                ok_e, x_e, F_e, nf_e, diag_e = run_me_espr_newton(
                    self,
                    x_start,
                    tol=float(self.tol),
                    config=me_cfg,
                )
            self.espr_diagnostics = diag_e
            self.iterations = int(diag_e.iterations)
            self.normF = float(nf_e)
            self.x = x_e
            if ok_e:
                self.converged = True
                self.failure_reason = ""
                if self.ac_calc is not None and F_e.size >= self.ac_eq:
                    self.ac_calc.iterations = self.iterations
                    self.ac_calc.normF = float(np.linalg.norm(F_e[:self.ac_eq], np.inf)) if self.ac_eq else 0.0
                if self.dc_calc is not None and F_e.size >= self.ac_eq + self.dc_eq:
                    self.dc_calc.iterations = self.iterations
                    self.dc_calc.normF = (
                        float(np.linalg.norm(F_e[self.ac_eq:self.ac_eq + self.dc_eq], np.inf))
                        if self.dc_eq
                        else 0.0
                    )
                for fn_name, f_calc in self.fluid_calcs.items():
                    f_sl = self.fluid_eq_slices[fn_name]
                    f_calc.iterations = self.iterations
                    f_calc.normF = float(np.linalg.norm(F_e[f_sl], np.inf)) if (f_sl.stop <= F_e.size and f_sl.stop > f_sl.start) else 0.0
                self._write_back()
                return 0
            self.converged = False
            self.failure_reason = diag_e.failure_reason
            self._write_back()
            return -1
        resolved_name = self._linear_solver_resolved
        solver_fn = self._linear_solver_fn
        reusable_factorizer = None

        # 若本实例已把 KLU/UMFPACK 加入黑名单, 直接走 scipy, 避免重复触发失败路径。
        if self._instance_solver_blacklist and resolved_name in self._instance_solver_blacklist:
            resolved_name = "scipy"
            solver_fn = _scipy_spsolve
            self._linear_solver_resolved = "scipy"
            self._linear_solver_fn = _scipy_spsolve

        def bounded_candidate(candidate):
            candidate = np.asarray(candidate, dtype=np.float64).copy()
            for name, calc in self.fluid_calcs.items():
                if calc.total_vars == 0:
                    continue
                count = int(calc.network.free_node_pos.size)
                if count:
                    state_slice = self.fluid_state_slices[name]
                    start = state_slice.start
                    candidate[start : start + count] = np.maximum(
                        candidate[start : start + count],
                        calc._minimum_potential(),
                    )
                if calc.network.steam:
                    state_slice = self.fluid_state_slices[name]
                    enthalpy_start = state_slice.start + calc.base_enthalpy
                    enthalpy_stop = state_slice.stop
                    minimum_enthalpy = max(
                        float(calc.network.medium.feedwater_enthalpy),
                        float(np.max(calc.network.load_condensate_enthalpy))
                        if calc.network.load_condensate_enthalpy.size
                        else -np.inf,
                    ) + 1.0e-6
                    raw_max_h = max(
                        float(np.max(calc.network.source_enthalpy_set))
                        if calc.network.source_enthalpy_set.size
                        else -np.inf,
                        float(np.max(calc.network.node_enthalpy))
                        if calc.network.node_enthalpy.size
                        else -np.inf,
                    )
                    # 允许双线性质量-比焓联合牛顿过渡步存在合理上超调裕度，杜绝等温源场零裕度硬截断锁死线搜索步长
                    maximum_enthalpy = max(raw_max_h + 500.0, minimum_enthalpy + 100.0)
                    candidate[enthalpy_start:enthalpy_stop] = np.clip(
                        candidate[enthalpy_start:enthalpy_stop],
                        minimum_enthalpy,
                        maximum_enthalpy,
                    )
            if self.energy_coupling_state_slice.stop > self.energy_coupling_state_slice.start:
                for plan in self.energy_coupling_plans:
                    # 仅对单向非负功率/流量型耦合施加下界 0.0；允许储能/双向自定义耦合与温度状态自由收敛
                    if (
                        plan.hydrogen_electric
                        or plan.gas_electric
                        or plan.steam_electric
                        or plan.water_electric
                        or (plan.electric_heat and plan.coupling.control_type == "T_OUT")
                        or (plan.gas_heat and plan.coupling.control_type == "T_OUT")
                    ):
                        if candidate[plan.state_col] < 0.0:
                            candidate[plan.state_col] = 0.0
            return candidate

        adaptive_factor = _AdaptiveNewtonFactor() if not self.fluid_calcs else None
        n_vars = int(x.size)
        cached_fluid_f = None

        def sync_sub_norms(residual_vec):
            ac_f = residual_vec[:self.ac_eq]
            dc_f = residual_vec[self.ac_eq:self.ac_eq + self.dc_eq]
            ac_norm = float(np.linalg.norm(ac_f, np.inf)) if ac_f.size else 0.0
            dc_norm = float(np.linalg.norm(dc_f, np.inf)) if dc_f.size else 0.0
            if self.ac_calc is not None:
                self.ac_calc.iterations = self.iterations
                self.ac_calc.normF = ac_norm
            if self.dc_calc is not None:
                self.dc_calc.iterations = self.iterations
                self.dc_calc.normF = dc_norm
            fluid_norms = {}
            for name, calc in self.fluid_calcs.items():
                fluid_f = residual_vec[self.fluid_eq_slices[name]]
                fluid_norm = float(np.linalg.norm(fluid_f, np.inf)) if fluid_f.size else 0.0
                fluid_norms[name] = fluid_norm
                calc.iterations = self.iterations
                calc.normF = fluid_norm
            return ac_norm, dc_norm, fluid_norms

        F = np.empty(0, dtype=np.float64)
        cached_row_inv_scale: Optional[np.ndarray] = None
        cached_row_fp_floor: Optional[np.ndarray] = None
        self._last_row_fp_floor = None
        # 构建跨量纲热功率方程掩码、流体水力方程掩码与电功率基准折算因子（1 pu = p_base_mw * 1e3 kW）：
        # 1) 蒸汽/热力能量传输及热耦合方程采用有名值 kW，双线性乘积 q*h 在机器精度下的固有舍入底噪约为 1e-6~1e-4 kW；
        # 2) 高压可压缩气网（u = P^2 ~ 10^13 Pa^2）等流体水力方程受 Higham 一阶向后误差条件数 |J|max(|x|,1)*eps 制约。
        p_base_kw = float(getattr(self.network, "p_base_kW", 0.0) or 0.0)
        if p_base_kw <= 0.0:
            for sub_net in (getattr(self.network, "ac", None), getattr(self.network, "dc", None)):
                if sub_net is None:
                    continue
                sub_kw = float(getattr(sub_net, "p_base_kW", 0.0) or 0.0)
                if sub_kw > 0.0:
                    p_base_kw = sub_kw
                    break
                sub_pb = float(getattr(sub_net, "p_base", 0.0) or 0.0)
                sub_ps = float(getattr(sub_net, "p_scale", 1.0) or 1.0)
                if sub_pb > 0.0 and sub_ps > 0.0:
                    p_base_kw = sub_pb / sub_ps
                    break
        p_base_mw = (p_base_kw / 1.0e3) if p_base_kw > 0.0 else 100.0
        kw_to_pu_scale = 1.0 / max(p_base_mw * 1.0e3, 1.0e3)
        elec_v_floor = max(float(getattr(self.params, "min_voltage", 0.05)), 1.0e-6)

        def _electric_voltages_valid(x_vec: np.ndarray) -> bool:
            if self.ac_calc is not None and self.ac_size > 0 and self.ac_calc.n_V > 0:
                v_ac = x_vec[self.ac_calc.n_theta : self.ac_calc.n_theta + self.ac_calc.n_V]
                if not np.all(np.isfinite(v_ac)) or bool(np.any(v_ac <= elec_v_floor)):
                    return False
            if self.dc_calc is not None and self.dc_size > 0 and self.dc_calc.N > 0:
                v_dc = x_vec[self.ac_size : self.ac_size + self.dc_calc.N]
                if not np.all(np.isfinite(v_dc)) or bool(np.any(v_dc <= elec_v_floor)):
                    return False
            return True

        def _apply_electric_positive_step(x_cur: np.ndarray, d_vec: np.ndarray) -> np.ndarray:
            step_scale = 1.0
            if self.ac_calc is not None and self.ac_size > 0 and self.ac_calc.n_V > 0:
                s0 = int(self.ac_calc.n_theta)
                s1 = s0 + int(self.ac_calc.n_V)
                vc = x_cur[s0:s1]
                dv = d_vec[s0:s1]
                cr = (vc > elec_v_floor) & ((vc - dv) <= elec_v_floor) & (dv > 0.0)
                if np.any(cr):
                    step_scale = min(step_scale, float(np.clip(0.85 * float(np.min((vc[cr] - elec_v_floor) / dv[cr])), 1.0e-12, 1.0)))
            if self.dc_calc is not None and self.dc_size > 0 and self.dc_calc.N > 0:
                d0 = int(self.ac_size)
                d1 = d0 + int(self.dc_calc.N)
                vc = x_cur[d0:d1]
                dv = d_vec[d0:d1]
                cr = (vc > elec_v_floor) & ((vc - dv) <= elec_v_floor) & (dv > 0.0)
                if np.any(cr):
                    step_scale = min(step_scale, float(np.clip(0.85 * float(np.min((vc[cr] - elec_v_floor) / dv[cr])), 1.0e-12, 1.0)))
            return x_cur - step_scale * d_vec
        thermal_kw_mask: Optional[np.ndarray] = None
        fluid_hyd_mask: Optional[np.ndarray] = None
        if self.fluid_calcs and self.total_eq > 0:
            t_mask = np.zeros(int(self.total_eq), dtype=bool)
            h_mask = np.zeros(int(self.total_eq), dtype=bool)
            for s_name, s_calc in self.fluid_calcs.items():
                e_sl = self.fluid_eq_slices[s_name]
                n_hyd = min(int(s_calc.hydraulic_state_count), max(0, int(e_sl.stop - e_sl.start)))
                if n_hyd > 0:
                    h_mask[e_sl.start : e_sl.start + n_hyd] = True
                if getattr(s_calc.network, "steam", False) or getattr(s_calc.network, "thermal", False):
                    if e_sl.stop > e_sl.start + n_hyd:
                        t_mask[e_sl.start + n_hyd : e_sl.stop] = True
            for plan in self.energy_coupling_plans:
                eq_r = int(plan.eq_row)
                if 0 <= eq_r < int(self.total_eq):
                    if getattr(plan, "electric_heat", False) or getattr(plan, "gas_heat", False):
                        t_mask[eq_r] = True
                    elif (
                        getattr(plan, "gas_electric", False)
                        or getattr(plan, "hydrogen_electric", False)
                        or getattr(plan, "steam_electric", False)
                        or getattr(plan, "water_electric", False)
                    ):
                        h_mask[eq_r] = True
            if np.any(t_mask):
                thermal_kw_mask = t_mask
            if np.any(h_mask):
                fluid_hyd_mask = h_mask

        _ulp_unit = 16.0 * float(np.finfo(np.float64).eps)
        _hyd_fp_cap = max(float(self.tol) * 50.0, 5.0e-5)

        def _update_row_conditioning(J_mat, x_vec: np.ndarray) -> None:
            nonlocal cached_row_inv_scale, cached_row_fp_floor
            if not self.fluid_calcs or J_mat is None or J_mat.shape[0] != int(self.total_eq):
                return
            j_sq = np.asarray(J_mat.power(2).sum(axis=1)).ravel()
            cached_row_inv_scale = 1.0 / np.maximum(np.sqrt(np.maximum(j_sq, 0.0)), 1.0)
            self._last_row_inv_scale = cached_row_inv_scale
            self._last_kw_to_pu_scale = kw_to_pu_scale
            if fluid_hyd_mask is not None and J_mat.shape[1] == x_vec.size:
                x_mag = np.maximum(np.abs(x_vec), 1.0)
                cond_r = np.asarray(np.abs(J_mat) @ x_mag, dtype=np.float64).ravel()
                fp_vec = np.zeros(int(self.total_eq), dtype=np.float64)
                fp_vec[fluid_hyd_mask] = np.minimum(cond_r[fluid_hyd_mask] * _ulp_unit, _hyd_fp_cap)
                cached_row_fp_floor = fp_vec
                self._last_row_fp_floor = fp_vec

        def _is_physically_converged(
            vec: np.ndarray,
            row_inv_sc: Optional[np.ndarray],
            row_fp_fl: Optional[np.ndarray] = None,
        ) -> bool:
            if vec.size == 0:
                return True
            raw_inf = float(np.linalg.norm(vec, np.inf))
            if not np.isfinite(raw_inf):
                return False
            if raw_inf < self.tol:
                return True
            if not self.fluid_calcs or row_inv_sc is None or row_inv_sc.size != vec.size:
                return False
            has_th = thermal_kw_mask is not None and thermal_kw_mask.size == vec.size
            if has_th:
                th_inf_kw = float(np.linalg.norm(vec[thermal_kw_mask], np.inf))
                # 热力能量残差折合系统标幺功率必须低于 tol，且有名值残差本身不超过毫瓦~瓦级双精度舍入底噪带
                if th_inf_kw * kw_to_pu_scale >= self.tol or th_inf_kw > max(self.tol * 100.0, 1.0e-3):
                    return False
                non_th_mask = ~thermal_kw_mask
            else:
                non_th_mask = np.ones(vec.size, dtype=bool)
            if np.any(non_th_mask):
                abs_non_th = np.abs(vec[non_th_mask])
                if float(np.max(abs_non_th)) >= self.tol:
                    if row_fp_fl is None or row_fp_fl.size != vec.size:
                        return False
                    row_allow = np.maximum(float(self.tol), row_fp_fl[non_th_mask])
                    if bool(np.any(abs_non_th > row_allow)):
                        return False
            eq_inf = float(np.linalg.norm(vec * row_inv_sc, np.inf))
            return bool(np.isfinite(eq_inf) and eq_inf < self.tol)

        for it in range(self.max_iter):
            if it == 0:
                F, J = self._build_newton_system(x)
                if self.fluid_calcs and J is not None and J.shape[0] == F.size:
                    _update_row_conditioning(J, x)
            elif cached_fluid_f is not None:
                F = cached_fluid_f
                cached_fluid_f = None
                J = None
            else:
                F, J = self._build_newton_system(x, return_jacobian=False)
            self.iterations = it + 1
            self.normF = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

            if adaptive_factor is not None:
                rollback_x = adaptive_factor.check_rollback(self.normF)
                if rollback_x is not None:
                    x = rollback_x
                    F, J = self._build_newton_system(x, return_jacobian=False)
                    self.normF = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

            merit_norm = float(np.linalg.norm(F)) if self.fluid_calcs else 0.0

            if it == 0 and not self._validate_initial_jacobian_columns(J):
                sync_sub_norms(F)
                self.converged = False
                self.x = x
                if self.verbose:
                    print(self.failure_reason)
                self._write_back()
                return -1

            if self.verbose:
                ac_norm, dc_norm, fluid_norms = sync_sub_norms(F)
                print(
                    f"Iter {it + 1}: |F| = {self.normF:.2e}, "
                    f"|F_ac| = {ac_norm:.2e}, "
                    f"|F_dc| = {dc_norm:.2e}, "
                    + ", ".join(
                        f"|F_{name}| = {value:.2e}"
                        for name, value in fluid_norms.items()
                    )
                )

            if _is_physically_converged(F, cached_row_inv_scale, cached_row_fp_floor):
                if not _electric_voltages_valid(x):
                    sync_sub_norms(F)
                    self.converged = False
                    self.x = x
                    self.failure_reason = "electric voltage fell below min_voltage (non-physical negative/collapsed root)"
                    self._write_back()
                    return -1
                if self._has_dcdc_loss_infeasible():
                    sync_sub_norms(F)
                    self.converged = False
                    self.x = x
                    self.failure_reason = "DCDC loss equation has no real root (power transfer exceeds limit)"
                    self._write_back()
                    return -1
                sync_sub_norms(F)
                if self.verbose:
                    print(f"收敛于第 {it + 1} 次迭代")
                self.converged = True
                self.x = x
                self._write_back()
                return 0

            # 发散 / 非有限残差提前终止，避免空跑后续迭代。
            # 注意：多能模式下蒸汽/热力能量方程采用有名值 kW（1 pu = 100 MW = 1e5 kW），
            # 大管径蒸汽网初始不平衡量可达 1e6~1e7 kW（仅相当于电侧 10~100 pu），需按物理功率量纲对齐发散门限。
            div_thr = float(self.params.divergence_threshold)
            if self.fluid_calcs and div_thr >= 1.0:
                ac_n, dc_n, fl_ns = sync_sub_norms(F)
                elec_over = max(ac_n, dc_n) > div_thr
                fluid_over = max(fl_ns.values(), default=0.0) > (div_thr * 1e5)
                is_diverged = (not np.isfinite(self.normF)) or elec_over or fluid_over or (self.normF > div_thr * 1e5)
            else:
                is_diverged = (not np.isfinite(self.normF)) or (self.normF > div_thr)
            if is_diverged:
                initial_diverged = (it == 0)
                # 先拷贝当前残差，防止 LM 回退内部复用共享 _electric_residual_work 覆写 F 导致失败时子网范数错配
                F_saved = F.copy()
                if (
                    (not initial_diverged)
                    and int(self.max_iter) >= 3
                    and self._try_sparse_lm_fallback(
                        x_start,
                        bounded_candidate=bounded_candidate if self.fluid_calcs else None,
                        sync_sub_norms=sync_sub_norms,
                        is_converged_fn=(
                            (lambda f_vec: _is_physically_converged(f_vec, cached_row_inv_scale, cached_row_fp_floor))
                            if self.fluid_calcs
                            else None
                        ),
                        on_jacobian_fn=(_update_row_conditioning if self.fluid_calcs else None),
                    )
                ):
                    return 0
                sync_sub_norms(F_saved)
                self.failure_reason = f"第 {it + 1} 次迭代残差发散 (|F|={self.normF:.2e})"
                if self.verbose:
                    print(self.failure_reason)
                self.x = x
                self._write_back()
                return -1

            if adaptive_factor is not None and adaptive_factor.can_reuse(self.normF, n_vars):
                try:
                    delta = adaptive_factor.solve_reused(F, x, self.normF)
                    if np.all(np.isfinite(delta)):
                        x = _apply_electric_positive_step(x, delta)
                        continue
                except (RuntimeError, ValueError, ArithmeticError):
                    pass
                adaptive_factor.reset()

            if J is None:
                if not self.fluid_calcs:
                    J = self._build_electric_jacobian_from_cached_state(x, jacobian_format="csc")
                else:
                    _, J = self._build_newton_system(x, return_jacobian=True)
            col_eq_scale: Optional[np.ndarray] = None
            J_solve = J
            F_solve = F
            if self.fluid_calcs and J is not None and J.shape[0] == F.size and J.shape[0] == J.shape[1]:
                _update_row_conditioning(J, x)
                j_row_sq = np.asarray(J.power(2).sum(axis=1)).ravel()
                # 先行后列双侧精确对角均衡 (J_tilde = D_r * J * D_c)：
                # 消除微流热传输交叉导数 (~1e9) 与微流对角元 (~1e-6) 达 10^15 倍跨度引发的 SuperLU 跨能域错选主元与水力精度污染。
                r_inv = 1.0 / np.maximum(np.sqrt(np.maximum(j_row_sq, 0.0)), 1.0e-6)
                J_csc_eq = (J if getattr(J, "format", None) == "csc" else J.tocsc()).copy()
                if J_csc_eq.nnz > 0:
                    J_csc_eq.data *= r_inv[J_csc_eq.indices]
                    c_sq = np.asarray(J_csc_eq.power(2).sum(axis=0)).ravel()
                    col_eq_scale = 1.0 / np.maximum(np.sqrt(np.maximum(c_sq, 0.0)), 1.0e-6)
                    col_nnz = np.diff(J_csc_eq.indptr)
                    J_csc_eq.data *= np.repeat(col_eq_scale, col_nnz)
                J_solve = J_csc_eq
                F_solve = F * r_inv

            try:
                # 多能流体耦合下流向反转与微流切换会动态改变雅可比非零结构，仅在纯电固定结构模式复用符号分析
                if reusable_factorizer is None and not self.fluid_calcs:
                    reusable_factorizer = _make_reusable_factorizer(J_solve, resolved_name)
                factor = (
                    reusable_factorizer.factor(J_solve)
                    if reusable_factorizer is not None
                    else _factor_jacobian(J_solve, resolved_name, solver_fn)
                )
                delta = factor.solve(F_solve)
                if col_eq_scale is not None:
                    delta = np.asarray(delta, dtype=np.float64) * col_eq_scale
                if adaptive_factor is not None:
                    adaptive_factor.update_factor(factor, self.normF)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                # 可选稀疏求解器失败时, 只在本实例回退到 scipy, 避免污染模块缓存。
                if resolved_name not in {"scipy", "superlu", "default"}:
                    self._instance_solver_blacklist.add(resolved_name)
                    if self.verbose:
                        print(f"[hybrid_lf] 可选稀疏求解器 {resolved_name!r} 失败，回退到 scipy: {exc}")
                reusable_factorizer = None
                if adaptive_factor is not None:
                    adaptive_factor.reset()
                resolved_name = "scipy"
                solver_fn = _scipy_spsolve
                self._linear_solver_resolved = "scipy"
                self._linear_solver_fn = _scipy_spsolve
                try:
                    delta = _scipy_spsolve(J_solve, F_solve)
                except Exception:
                    delta = np.full(F_solve.shape, np.nan, dtype=np.float64)
                if col_eq_scale is not None:
                    delta = np.asarray(delta, dtype=np.float64) * col_eq_scale
            if not np.all(np.isfinite(delta)):
                self.failure_reason = f"第 {it + 1} 次迭代线性求解返回非有限修正量"
                self.x = x
                self._write_back()
                return -1
            if not self.fluid_calcs:
                x = _apply_electric_positive_step(x, delta)
                continue
            # 方程定义为 F(x)=0，Newton 方向为 -J^{-1}F。针对多能耦合中蒸汽/热力热焓方程（10^3 kW 级）
            # 与质量/标幺电功率方程（10^-2 级）并存的跨量纲失配，构建雅可比行二范数均衡价值函数做线搜索。
            use_eq_merit = (
                cached_row_inv_scale is not None
                and cached_row_inv_scale.size == F.size
            )
            eq_merit_norm = (
                float(np.linalg.norm(F * cached_row_inv_scale))
                if (use_eq_merit and F.size)
                else merit_norm
            )
            has_thermal_sub = any(
                getattr(c.network, "steam", False) or getattr(c.network, "thermal", False)
                for c in self.fluid_calcs.values()
            )
            # 进线搜索前缓存当前接受态 x 对应的 DCDC 损耗可行性标志，防止线搜索内 candidate 评估将其覆写
            cur_dcdc_infeasible = bool(self._has_dcdc_loss_infeasible())
            accepted = False
            step = 1.0
            for _ls_idx in range(24):
                # 启用多能流体时同步对电侧切片施加正界电压阻尼，防单步跨越负压奇异区
                candidate = bounded_candidate(_apply_electric_positive_step(x, step * delta))
                candidate_f, _ = self._build_newton_system(
                    candidate,
                    return_jacobian=False,
                )
                candidate_merit = (
                    float(np.linalg.norm(candidate_f))
                    if candidate_f.size
                    else 0.0
                )
                cand_inf = float(np.linalg.norm(candidate_f, np.inf)) if candidate_f.size else 0.0
                cand_eq_merit = (
                    float(np.linalg.norm(candidate_f * cached_row_inv_scale))
                    if (use_eq_merit and candidate_f.size)
                    else candidate_merit
                )
                merit_decreased = (
                    (np.isfinite(candidate_merit) and candidate_merit < merit_norm)
                    or _is_physically_converged(candidate_f, cached_row_inv_scale, cached_row_fp_floor)
                    or (
                        use_eq_merit
                        and np.isfinite(cand_eq_merit)
                        and np.isfinite(cand_inf)
                        and (
                            cand_inf < self.tol
                            or (cand_eq_merit < 0.995 * eq_merit_norm and cand_inf < 0.98 * self.normF)
                        )
                    )
                )
                if (not merit_decreased) and _ls_idx <= 4 and has_thermal_sub:
                    # 块三角双线性热力变量精确投影（Golub-Pereyra Variable Projection）：
                    # 针对微流量管道 q ~ 0 处双线性乘积 q*h 或 q*cp*T 的二阶交叉过冲（dx_th ~ O(1/q)），
                    # 在当前候选电侧与水力流量场上精确消去线性迎风比焓/温度及定功率热耦合出口温度子系统。
                    cand_proj = candidate.copy()
                    proj_ok = False
                    try:
                        th_rows_l = []
                        th_cols_l = []
                        for s_name, s_calc in self.fluid_calcs.items():
                            if s_calc.total_vars <= s_calc.hydraulic_state_count:
                                continue
                            if not (getattr(s_calc.network, "steam", False) or getattr(s_calc.network, "thermal", False)):
                                continue
                            s_sl = self.fluid_state_slices[s_name]
                            e_sl = self.fluid_eq_slices[s_name]
                            n_hyd = int(s_calc.hydraulic_state_count)
                            th_cols_l.append(np.arange(s_sl.start + n_hyd, s_sl.stop, dtype=np.int64))
                            th_rows_l.append(np.arange(e_sl.start + n_hyd, e_sl.stop, dtype=np.int64))
                        for plan in self.energy_coupling_plans:
                            if (plan.electric_heat and plan.coupling.control_type == "P") or (
                                plan.gas_heat and plan.coupling.control_type == "FLOW"
                            ):
                                th_cols_l.append(np.asarray([int(plan.state_col)], dtype=np.int64))
                                th_rows_l.append(np.asarray([int(plan.eq_row)], dtype=np.int64))
                        if th_rows_l:
                            th_rows = np.concatenate(th_rows_l)
                            th_cols = np.concatenate(th_cols_l)
                            if th_rows.size == th_cols.size and th_rows.size > 0:
                                f_full_p, j_full_p = self._build_newton_system(
                                    cand_proj,
                                    return_jacobian=True,
                                    jacobian_format="csr",
                                    thermal_only_jacobian=True,
                                )
                                j_csr_p = j_full_p if getattr(j_full_p, "format", None) == "csr" else j_full_p.tocsr()
                                j_th_sub = j_csr_p[th_rows][:, th_cols].tocsc()
                                d_th_exact = _scipy_spsolve(j_th_sub, f_full_p[th_rows])
                                if np.all(np.isfinite(d_th_exact)):
                                    cand_proj[th_cols] -= d_th_exact
                                    proj_ok = True
                    except Exception:
                        proj_ok = False
                    if proj_ok:
                        cand_proj = bounded_candidate(cand_proj)
                        proj_f, _ = self._build_newton_system(cand_proj, return_jacobian=False)
                        proj_merit = float(np.linalg.norm(proj_f)) if proj_f.size else 0.0
                        proj_inf = float(np.linalg.norm(proj_f, np.inf)) if proj_f.size else 0.0
                        proj_eq = (
                            float(np.linalg.norm(proj_f * cached_row_inv_scale))
                            if (use_eq_merit and proj_f.size)
                            else proj_merit
                        )
                        if (
                            (np.isfinite(proj_merit) and proj_merit < merit_norm)
                            or _is_physically_converged(proj_f, cached_row_inv_scale, cached_row_fp_floor)
                            or (
                                use_eq_merit
                                and np.isfinite(proj_eq)
                                and np.isfinite(proj_inf)
                                and (proj_inf < self.tol or (proj_eq < 0.995 * eq_merit_norm and proj_inf < 0.98 * self.normF))
                            )
                        ):
                            candidate = cand_proj
                            candidate_f = proj_f
                            merit_decreased = True
                if merit_decreased:
                    x = candidate
                    cached_fluid_f = candidate_f
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                # 若刷新最新雅可比行条件数后当前点已抵达双精度向后误差底噪收敛域，需同步通过电侧正压与 DCDC 损耗可行性门控
                if (
                    _is_physically_converged(F, cached_row_inv_scale, cached_row_fp_floor)
                    and _electric_voltages_valid(x)
                    and (not cur_dcdc_infeasible)
                ):
                    sync_sub_norms(F)
                    self.converged = True
                    self.x = x
                    self._write_back()
                    return 0
                F_saved_ls = F.copy()
                if int(self.max_iter) >= 3 and self._try_sparse_lm_fallback(
                    x,
                    bounded_candidate=bounded_candidate if self.fluid_calcs else None,
                    sync_sub_norms=sync_sub_norms,
                    is_converged_fn=(
                        (lambda f_vec: _is_physically_converged(f_vec, cached_row_inv_scale, cached_row_fp_floor))
                        if self.fluid_calcs
                        else None
                    ),
                    on_jacobian_fn=(_update_row_conditioning if self.fluid_calcs else None),
                ):
                    return 0
                sync_sub_norms(F_saved_ls)
                self.failure_reason = "global Newton line search could not reduce the residual"
                self.x = x
                self._write_back()
                return -1

        # 退出循环前评估末步更新态 x 的真实残差，避免已收敛解误判失败及 self.x / self.normF 错位
        if self.max_iter > 0:
            F_end, _ = self._build_newton_system(x, return_jacobian=False)
            if F_end.size:
                F = F_end
                self.normF = float(np.linalg.norm(F, np.inf))
                if (
                    (np.isfinite(self.normF) and self.normF < self.tol)
                    or (self.fluid_calcs and _is_physically_converged(F, cached_row_inv_scale, cached_row_fp_floor))
                ):
                    if not _electric_voltages_valid(x):
                        sync_sub_norms(F)
                        self.converged = False
                        self.x = x
                        self.failure_reason = "electric voltage fell below min_voltage (non-physical negative/collapsed root)"
                        self._write_back()
                        return -1
                    if self._has_dcdc_loss_infeasible():
                        sync_sub_norms(F)
                        self.converged = False
                        self.x = x
                        self.failure_reason = "DCDC loss equation has no real root (power transfer exceeds limit)"
                        self._write_back()
                        return -1
                    sync_sub_norms(F)
                    self.converged = True
                    self.x = x
                    self._write_back()
                    return 0

        F_saved_end = F.copy()
        if int(self.max_iter) >= 3 and self._try_sparse_lm_fallback(
            x_start if not self.fluid_calcs else x,
            bounded_candidate=bounded_candidate if self.fluid_calcs else None,
            sync_sub_norms=sync_sub_norms,
            is_converged_fn=(
                (lambda f_vec: _is_physically_converged(f_vec, cached_row_inv_scale, cached_row_fp_floor))
                if self.fluid_calcs
                else None
            ),
            on_jacobian_fn=(_update_row_conditioning if self.fluid_calcs else None),
        ):
            return 0

        sync_sub_norms(F_saved_end)
        self.failure_reason = f"未在最大迭代次数 {self.max_iter} 内收敛 (|F|={self.normF:.2e})"
        if self.verbose:
            print(f"达到最大迭代次数 {self.max_iter}，未收敛")
        self.x = x
        self._write_back()
        return -1

    def _has_dcdc_loss_infeasible(self) -> bool:
        return self.dc_calc is not None and self.dc_calc.has_infeasible_dcdc_loss()

    def _try_sparse_lm_fallback(
        self,
        x_init: np.ndarray,
        *,
        bounded_candidate=None,
        sync_sub_norms=None,
        is_converged_fn=None,
        on_jacobian_fn=None,
    ) -> bool:
        """在常规全局牛顿发散或线搜索停滞时，优先路由至交直流 ESPR-Newton 高可靠引擎，必要时再回退稀疏 LM。"""
        if x_init.size == 0 or int(self.total_vars) != int(self.total_eq):
            return False

        # auto 模式下，纯交直流优先启用 ESPR-Newton，含流体多能流优先启用 ME-ESPR-Newton
        if self.solver_mode == "auto":
            if not self.fluid_calcs:
                ok_e, x_e, F_e, nf_e, diag_e = _run_espr_newton_hybrid(
                    self,
                    x_init,
                    tol=float(self.tol),
                    config=self.espr_config,
                )
            else:
                from lfcore.multi_energy_ill_solver import MEESPRConfig, run_me_espr_newton

                me_cfg = self.espr_config if isinstance(self.espr_config, MEESPRConfig) else None
                ok_e, x_e, F_e, nf_e, diag_e = run_me_espr_newton(
                    self,
                    x_init,
                    tol=float(self.tol),
                    config=me_cfg,
                )
            self.espr_diagnostics = diag_e
            if ok_e:
                self.converged = True
                self.x = x_e
                self.normF = float(nf_e)
                self.iterations = int(self.iterations + diag_e.iterations)
                self.failure_reason = ""
                if sync_sub_norms is not None:
                    sync_sub_norms(F_e)
                self._write_back()
                return True
            if diag_e.homotopy_status in ("unsolvable_snb", "unsolvable_limit"):
                self.converged = False
                self.iterations = int(self.iterations + diag_e.iterations)
                self.failure_reason = diag_e.failure_reason
                return False
        v_parts = []
        a_parts = []
        if self.ac_calc is not None and self.ac_size > 0:
            if self.ac_calc.n_theta > 0:
                a_parts.append(np.arange(0, self.ac_calc.n_theta, dtype=np.int64))
            if self.ac_calc.n_V > 0:
                v_parts.append(np.arange(self.ac_calc.n_theta, self.ac_calc.n_theta + self.ac_calc.n_V, dtype=np.int64))
        if self.dc_calc is not None and self.dc_size > 0:
            dc_v = (
                np.asarray(self.dc_calc.unknown_nodes, dtype=np.int64)
                if hasattr(self.dc_calc, "unknown_nodes")
                else np.arange(self.dc_calc.N, dtype=np.int64)
            )
            if dc_v.size:
                v_parts.append(int(self.ac_size) + dc_v)
        v_idx = np.concatenate(v_parts) if v_parts else np.empty(0, dtype=np.int64)
        a_idx = np.concatenate(a_parts) if a_parts else np.empty(0, dtype=np.int64)

        def _eval_res(cand_x: np.ndarray) -> np.ndarray:
            f_vec, _ = self._build_newton_system(cand_x, return_jacobian=False)
            return f_vec

        def _eval_jac(cand_x: np.ndarray):
            _, j_mat = self._build_newton_system(cand_x, return_jacobian=True)
            if on_jacobian_fn is not None and j_mat is not None:
                on_jacobian_fn(j_mat, cand_x)
            return j_mat

        lm_starts = [x_init]
        if v_idx.size or a_idx.size:
            x_flat = x_init.copy()
            if a_idx.size:
                x_flat[a_idx] = 0.0
            if v_idx.size:
                x_flat[v_idx] = 1.0
            if float(np.linalg.norm(x_init - x_flat, np.inf)) > 0.15:
                lm_starts.append(x_flat)

        for lm_x0 in lm_starts:
            lm_ok, lm_x, lm_F, lm_norm, lm_iters = _run_sparse_lm_fallback(
                lm_x0,
                _eval_res,
                _eval_jac,
                tol=float(self.tol),
                max_iter=max(int(self.max_iter) * 2, 60),
                voltage_indices=v_idx,
                angle_indices=a_idx,
                min_voltage=float(getattr(self.params, "min_voltage", 0.05)),
                candidate_projector=bounded_candidate,
                is_converged_fn=is_converged_fn,
                verbose=bool(self.verbose),
                tag="hybrid_lf",
            )
            if lm_ok:
                v_floor_lm = max(float(getattr(self.params, "min_voltage", 0.05)), 1.0e-6)
                if v_idx.size and (not np.all(np.isfinite(lm_x[v_idx])) or bool(np.any(lm_x[v_idx] <= v_floor_lm))):
                    continue
                _eval_res(lm_x)
                if self._has_dcdc_loss_infeasible():
                    self.converged = False
                    self.x = lm_x
                    self.normF = float(lm_norm)
                    self.iterations = int(self.iterations + lm_iters)
                    self.failure_reason = "DCDC loss equation has no real root (power transfer exceeds limit)"
                    continue
                self.converged = True
                self.x = lm_x
                self.normF = float(lm_norm)
                self.iterations = int(self.iterations + lm_iters)
                self.failure_reason = ""
                if sync_sub_norms is not None:
                    sync_sub_norms(lm_F)
                self._write_back()
                return True
        return False

    def _validate_initial_jacobian_columns(self, jacobian, tol=1e-14):
        """Reject states missing from the complete coupled Newton system.

        AC/DC subblocks can be rank deficient when converter or multi-energy
        controls close their state directions in the coupling block.  Only the
        assembled global Jacobian is valid for this diagnostic.
        """
        csc = jacobian if getattr(jacobian, "format", None) == "csc" else jacobian.tocsc()
        column_nnz = np.diff(csc.indptr)
        empty_columns = np.flatnonzero(column_nnz == 0)
        nonempty_columns = np.flatnonzero(column_nnz)
        zero_numeric_columns = np.empty(0, dtype=np.int64)
        if nonempty_columns.size:
            # CSC stores each column contiguously.  Empty columns have no data,
            # so reduceat over the starts of non-empty columns computes the
            # per-column maximum without a Python loop.
            starts = csc.indptr[:-1][nonempty_columns]
            max_abs = np.maximum.reduceat(np.abs(csc.data), starts)
            zero_numeric_columns = nonempty_columns[max_abs <= tol]
        zero_columns = np.union1d(empty_columns, zero_numeric_columns)
        if zero_columns.size == 0:
            return True

        labels = [self._global_state_label(int(col)) for col in zero_columns]
        self.failure_reason = (
            "初始雅可比矩阵存在零列，以下状态缺少独立控制方程: "
            + ", ".join(labels)
        )
        return False

    def _global_state_label(self, column):
        """Return a compact diagnostic label for a global Newton state column."""
        column = int(column)
        if column < self.electric_vars and column < self.ac_size:
            return f"AC_state[{column}]"
        dc_stop = self.ac_size + self.dc_size
        if column < self.electric_vars and column < dc_stop:
            local = column - self.ac_size
            if self.dc_calc is not None and local < self.dc_calc.N:
                node_ids = sorted(
                    int(node_id)
                    for node_id, solver_pos in self.dc_calc.alive_node_dict.items()
                    if int(solver_pos) == local
                )
                if len(node_ids) == 1:
                    return f"V_DC(node {node_ids[0]})"
                if node_ids:
                    return "V_DC(nodes " + ",".join(str(node_id) for node_id in node_ids) + ")"
            return f"DC_state[{local}]"
        if column < self.electric_vars:
            return f"DCAC_state[{column - self.dcac_start}]"
        for name, state_slice in self.fluid_state_slices.items():
            if state_slice.start <= column < state_slice.stop:
                calc = self.fluid_calcs[name]
                local = column - state_slice.start
                n_pot = int(calc.network.free_node_pos.size)
                if local < n_pot:
                    return f"{name}_pressure_potential[{local}]"
                if local < calc.base_temperature:
                    return f"{name}_regulated_flow[{local - n_pot}]"
                if calc.network.thermal and local < calc.base_enthalpy:
                    return f"{name}_temperature[{local - calc.base_temperature}]"
                if calc.network.steam:
                    return f"{name}_enthalpy[{local - calc.base_enthalpy}]"
                return f"{name}_state[{local}]"
        for plan in self.energy_coupling_plans:
            if int(plan.state_col) == column:
                suffix = (
                    plan.adjustable_kind.upper()
                    if plan.electric_heat or plan.gas_heat
                    else "DEPENDENT"
                    if plan.hydrogen_electric or plan.gas_electric or plan.steam_electric or plan.water_electric
                    else "T1"
                )
                return f"Coupling:{plan.coupling.table_name}:{plan.coupling.name}:{suffix}"
        return f"global_state[{column}]"

    def _write_summary_result(self):
        x = self.x
        ac_x, dc_x, dcac_x = self._split_x(x)
        ac_result = None
        dc_result = None
        if self.ac_calc is not None:
            self._set_ac_dcac_power_injections(dcac_x)
            self.ac_calc.x = ac_x
            self.ac_calc.converged = self.converged
            self.ac_calc.iterations = self.iterations
            self.ac_calc._write_summary_result()
            ac_result = self.ac_calc.result
        if self.dc_calc is not None:
            self.dc_calc.x = dc_x
            self.dc_calc.converged = self.converged
            self.dc_calc.iterations = self.iterations
            self.dc_calc._write_summary_result()
            dc_result = self.dc_calc.result
        summary = self._hybrid_summary()
        self.result = {
            "ac": ac_result,
            "dc": dc_result,
            "hybrid": summary,
            "summary": summary,
        }
        self.lf_result = None

    def write_array_result_to_network(self, network=None) -> None:
        """Copy array results to a hybrid network without rebuilding solver state."""
        target = self.network if network is None else network
        if target is None or not self.result:
            return
        ac_net = getattr(target, "ac", None)
        dc_net = getattr(target, "dc", None)
        if self.ac_calc is not None and ac_net is not None and self.ac_calc.result:
            self.ac_calc.write_array_result_to_network(ac_net)
        if self.dc_calc is not None and dc_net is not None and self.dc_calc.result:
            self.dc_calc.write_array_result_to_network(dc_net)
        # 同步回写 DCAC 换流器潮流解（同时覆盖 PPC 轻量化容器与对象列表双路径）
        dcac_res_tbl = self._dcac_result_table
        dcac_target = getattr(target, "dcac_converters", None)
        if dcac_res_tbl is not None and dcac_target is not None:
            if hasattr(dcac_target, "ppc") and isinstance(dcac_target.ppc, dict):
                dcac_target.ppc = {**dcac_target.ppc, "dcac": dcac_res_tbl.copy()}
            elif isinstance(dcac_target, (list, tuple)):
                by_idx = {int(dcac_res_tbl[r, DCAC_COLS["idx"]]): r for r in range(int(dcac_res_tbl.shape[0]))}
                for pos_c, conv in enumerate(dcac_target):
                    c_idx = getattr(conv, "idx", None)
                    row_r = by_idx.get(int(c_idx)) if c_idx is not None else (pos_c if pos_c < int(dcac_res_tbl.shape[0]) else None)
                    if row_r is not None:
                        conv.dc_p = float(dcac_res_tbl[row_r, DCAC_COLS["dc_p"]])
                        conv.ac_p = float(dcac_res_tbl[row_r, DCAC_COLS["ac_p"]])
                        conv.ac_q = float(dcac_res_tbl[row_r, DCAC_COLS["ac_q"]])
                        conv.dc_i = float(dcac_res_tbl[row_r, DCAC_COLS["dc_i"]])
                        conv.ac_i = float(dcac_res_tbl[row_r, DCAC_COLS["ac_i"]])
        elif self.N_dcac and isinstance(self.result, dict) and self.result.get("dcac") is not None and dcac_target is not None:
            dcac_arr = np.asarray(self.result["dcac"], dtype=np.float64)
            if dcac_arr.ndim == 2 and dcac_arr.shape[1] >= 5 and isinstance(dcac_target, (list, tuple)):
                if len(dcac_target) == len(self.dcac_devices) and dcac_arr.shape[0] == len(self.dcac_devices):
                    for conv, row_v in zip(dcac_target, dcac_arr):
                        conv.dc_p = float(row_v[0])
                        conv.ac_p = float(row_v[1])
                        conv.ac_q = float(row_v[2])
                        conv.dc_i = float(row_v[3])
                        conv.ac_i = float(row_v[4])
                elif hasattr(self, "dcac_row_pos") and self.dcac_row_pos.size == dcac_arr.shape[0]:
                    for r_pos, row_v in zip(self.dcac_row_pos.tolist(), dcac_arr):
                        if 0 <= int(r_pos) < len(dcac_target):
                            conv = dcac_target[int(r_pos)]
                            conv.dc_p = float(row_v[0])
                            conv.ac_p = float(row_v[1])
                            conv.ac_q = float(row_v[2])
                            conv.dc_i = float(row_v[3])
                            conv.ac_i = float(row_v[4])
        if getattr(target, "_lf_lightweight", False):
            target.result = self.result

    def _write_dc_ppc_result_to_network(self) -> None:
        result = self.dc_calc.result if self.dc_calc is not None else None
        if not result:
            return
        self.dc_calc.write_array_result_to_network(self.network.dc)

    def _write_ac_ppc_result_to_network(self) -> None:
        """Delegate AC array-result writeback to ACPowerFlowCalc."""
        if self.ac_calc is None or not self.ac_calc.result:
            return
        self.ac_calc.write_array_result_to_network(self.network.ac)

    def _write_back_ppc(self):
        """Compatibility helper matching AC/DC naming.

        Hybrid LF delegates PPC write-back to the AC/DC subcalculators after splitting
        the global state vector. This helper prepares that state and triggers the PPC-only
        write-back path on each subsolver without building the final HybridLFResult.
        """
        x = self.x
        ac_x, dc_x, dcac_x = self._split_x(x)
        if self.ac_calc is not None:
            self._set_ac_dcac_power_injections(dcac_x)
            self.ac_calc.x = ac_x
            self.ac_calc.converged = self.converged
            self.ac_calc.iterations = self.iterations
            self.ac_calc._write_back_ppc()
        if self.dc_calc is not None:
            self._set_dc_converter_power_injections(dcac_x)
            self.dc_calc.x = dc_x
            self.dc_calc.converged = self.converged
            self.dc_calc.iterations = self.iterations
            self.dc_calc._write_back_ppc()

    def _write_back(self):
        """Write final global state back into AC, DC and converter model objects."""
        if self.converged:
            require_finite_lf_values("Hybrid", state=self.x)
            if not self.fluid_calcs and self.result_mode in ("none", "summary"):
                ac_x, dc_x, _ = self._split_x(self.x)
                if self.ac_calc is not None:
                    self.ac_calc._validate_summary_state(ac_x)
                if self.dc_calc is not None:
                    self.dc_calc._validate_summary_state(dc_x)
        # 纯电气混联的 none/summary 模式跳过昂贵的子网全表数组回写，但同步子求解器收敛态与迭代数
        if not self.fluid_calcs:
            if self.result_mode in ("none", "summary"):
                if self.ac_calc is not None:
                    self.ac_calc.converged = self.converged
                    self.ac_calc.iterations = self.iterations
                if self.dc_calc is not None:
                    self.dc_calc.converged = self.converged
                    self.dc_calc.iterations = self.iterations
            if self.result_mode == "none":
                self.result = {}
                self.lf_result = None
                return
            if self.result_mode == "summary":
                self._write_summary_result()
                return
        x = self.x
        ac_x, dc_x, dcac_x = self._split_x(x)
        ac_result = self._skipped_ac_result
        dc_result = self._skipped_dc_result

        if self.ac_calc is not None:
            self._set_ac_dcac_power_injections(dcac_x)
            self.ac_calc.x = ac_x
            self.ac_calc.converged = self.converged
            self.ac_calc.iterations = self.iterations
            self.ac_calc.result_mode = "array"
            self.ac_calc.keep_node_objects = False
            self.ac_calc.skip_lf_result = True
            self._call_subsolver_without_object_writeback(
                self.ac_calc,
                self.ac_calc._write_back,
            )
            ac_result = self.ac_calc.result
        if self.dc_calc is not None:
            self._set_dc_converter_power_injections(dcac_x)
            self.dc_calc.x = dc_x
            self.dc_calc.converged = self.converged
            self.dc_calc.iterations = self.iterations
            self.dc_calc.result_mode = "array"
            self.dc_calc.keep_node_objects = False
            self.dc_calc.skip_lf_result = True
            self._call_subsolver_without_object_writeback(
                self.dc_calc,
                self.dc_calc._write_back,
            )
            dc_result = self.dc_calc.result

        global_f = self.get_f(x) if self.fluid_calcs else np.empty(0, dtype=np.float64)
        # 多能耦合热/蒸汽传输精确线性后代精修（Golub-Pereyra Variable Projection）：
        # 固定已收敛的电侧与水力流量场后，热网温度/蒸汽比焓传输及定功率耦合出口温度方程严格线性；
        # 当水力压差条件数放宽收敛判据或极微流支路质量加权掩盖真实温差时，补做 1 步精确线性后代求解消除残余温差。
        if self.converged and self.fluid_calcs and global_f.size:
            try:
                th_rows_wb = []
                th_cols_wb = []
                for s_name, s_calc in self.fluid_calcs.items():
                    if s_calc.total_vars <= s_calc.hydraulic_state_count:
                        continue
                    if not (getattr(s_calc.network, "steam", False) or getattr(s_calc.network, "thermal", False)):
                        continue
                    s_sl = self.fluid_state_slices[s_name]
                    e_sl = self.fluid_eq_slices[s_name]
                    n_hyd_wb = int(s_calc.hydraulic_state_count)
                    th_cols_wb.append(np.arange(s_sl.start + n_hyd_wb, s_sl.stop, dtype=np.int64))
                    th_rows_wb.append(np.arange(e_sl.start + n_hyd_wb, e_sl.stop, dtype=np.int64))
                for plan in self.energy_coupling_plans:
                    if (plan.electric_heat and plan.coupling.control_type == "P") or (
                        plan.gas_heat and plan.coupling.control_type == "FLOW"
                    ):
                        th_cols_wb.append(np.asarray([int(plan.state_col)], dtype=np.int64))
                        th_rows_wb.append(np.asarray([int(plan.eq_row)], dtype=np.int64))
                if th_rows_wb:
                    th_r_arr = np.concatenate(th_rows_wb)
                    th_c_arr = np.concatenate(th_cols_wb)
                    if th_r_arr.size == th_c_arr.size and th_r_arr.size > 0:
                        old_th_inf = float(np.linalg.norm(global_f[th_r_arr], np.inf))
                        if np.isfinite(old_th_inf) and old_th_inf > 1.0e-10:
                            f_wb_p, j_wb_p = self._build_newton_system(
                                x,
                                return_jacobian=True,
                                jacobian_format="csr",
                                thermal_only_jacobian=True,
                            )
                            j_wb_csr = j_wb_p if getattr(j_wb_p, "format", None) == "csr" else j_wb_p.tocsr()
                            j_th_wb = j_wb_csr[th_r_arr][:, th_c_arr].tocsc()
                            d_th_wb = _scipy_spsolve(j_th_wb, f_wb_p[th_r_arr])
                            if np.all(np.isfinite(d_th_wb)) and float(np.max(np.abs(d_th_wb))) > 1.0e-10:
                                x_ref_wb = x.copy()
                                x_ref_wb[th_c_arr] -= d_th_wb
                                # 对蒸汽比焓与能量耦合变量施加物理下界投影，防止精修步越界触发 ValueError 被吞
                                for s_name_p, s_calc_p in self.fluid_calcs.items():
                                    if getattr(s_calc_p.network, "steam", False) and s_calc_p.total_vars > 0:
                                        st_sl_p = self.fluid_state_slices[s_name_p]
                                        h_s = st_sl_p.start + s_calc_p.base_enthalpy
                                        h_e = st_sl_p.stop
                                        min_h_p = max(
                                            float(s_calc_p.network.medium.feedwater_enthalpy),
                                            float(np.max(s_calc_p.network.load_condensate_enthalpy))
                                            if s_calc_p.network.load_condensate_enthalpy.size
                                            else -np.inf,
                                        ) + 1.0e-6
                                        x_ref_wb[h_s:h_e] = np.maximum(x_ref_wb[h_s:h_e], min_h_p)
                                if self.energy_coupling_state_slice.stop > self.energy_coupling_state_slice.start:
                                    for plan_p in self.energy_coupling_plans:
                                        if (
                                            plan_p.hydrogen_electric
                                            or plan_p.gas_electric
                                            or plan_p.steam_electric
                                            or plan_p.water_electric
                                            or (plan_p.electric_heat and plan_p.coupling.control_type == "T_OUT")
                                            or (plan_p.gas_heat and plan_p.coupling.control_type == "T_OUT")
                                        ):
                                            if x_ref_wb[plan_p.state_col] < 0.0:
                                                x_ref_wb[plan_p.state_col] = 0.0
                                f_ref_wb = self.get_f(x_ref_wb)
                                new_th_inf = float(np.linalg.norm(f_ref_wb[th_r_arr], np.inf))
                                old_glob_inf = float(np.linalg.norm(global_f, np.inf)) if global_f.size else 0.0
                                new_glob_inf = float(np.linalg.norm(f_ref_wb, np.inf)) if f_ref_wb.size else 0.0
                                if (
                                    np.isfinite(new_th_inf)
                                    and new_th_inf < old_th_inf
                                    and np.isfinite(new_glob_inf)
                                    and new_glob_inf <= max(old_glob_inf * 1.05, float(self.tol))
                                ):
                                    x = x_ref_wb
                                    self.x = x
                                    global_f = f_ref_wb
                                    self.normF = new_glob_inf
            except (RuntimeError, ValueError, ArithmeticError):
                pass
        fp_fl_wb = self._last_row_fp_floor
        row_inv_wb = self._last_row_inv_scale
        kw_to_pu_wb = float(getattr(self, "_last_kw_to_pu_scale", 1.0 / (max(float(self.base_mva), 1.0) * 1000.0)))
        for name, calc in self.fluid_calcs.items():
            state = x[self.fluid_state_slices[name]]
            eq_sl_wb = self.fluid_eq_slices[name]
            fluid_f = global_f[eq_sl_wb]
            fluid_norm = np.linalg.norm(fluid_f, np.inf) if fluid_f.size else 0.0
            n_hyd_sub = min(int(getattr(calc, "hydraulic_state_count", fluid_f.size)), fluid_f.size)
            hyd_norm = float(np.linalg.norm(fluid_f[:n_hyd_sub], np.inf)) if (fluid_f.size and n_hyd_sub > 0) else 0.0
            hyd_fp_ok = hyd_norm < self.tol
            if (not hyd_fp_ok) and n_hyd_sub > 0 and fp_fl_wb is not None and fp_fl_wb.size == global_f.size:
                hyd_allow_wb = np.maximum(float(self.tol), fp_fl_wb[eq_sl_wb][:n_hyd_sub])
                hyd_fp_ok = bool(np.all(np.abs(fluid_f[:n_hyd_sub]) <= hyd_allow_wb))
            th_fp_ok = True
            if n_hyd_sub < fluid_f.size:
                th_f_sub = fluid_f[n_hyd_sub:]
                th_norm_sub = float(np.linalg.norm(th_f_sub, np.inf))
                th_fp_ok = th_norm_sub < self.tol
                if not th_fp_ok:
                    # 与主循环 _is_physically_converged 同源：kW 残差折合标幺 < tol、绝对残差 <= max(100*tol, 1e-3) 且行均衡残差 < tol
                    if (
                        np.isfinite(th_norm_sub)
                        and th_norm_sub * kw_to_pu_wb < float(self.tol)
                        and th_norm_sub <= max(float(self.tol) * 100.0, 1.0e-3)
                    ):
                        if row_inv_wb is not None and row_inv_wb.size == global_f.size:
                            th_eq_inf = float(np.linalg.norm(th_f_sub * row_inv_wb[eq_sl_wb][n_hyd_sub:], np.inf))
                            th_fp_ok = bool(np.isfinite(th_eq_inf) and th_eq_inf < float(self.tol))
                        else:
                            th_fp_ok = True
                    elif fp_fl_wb is not None and fp_fl_wb.size == global_f.size:
                        th_allow_wb = np.maximum(float(self.tol), fp_fl_wb[eq_sl_wb][n_hyd_sub:])
                        th_fp_ok = bool(np.all(np.abs(th_f_sub) <= th_allow_wb))
            sub_conv = bool(
                self.converged
                and (
                    fluid_norm < self.tol
                    or (hyd_fp_ok and th_fp_ok)
                )
            )
            calc.result_mode = self.result_mode
            calc.verbose = self.verbose
            _wb_st_dem = None
            _wb_st_fix = None
            if name == "steam" and self.energy_coupling_plans:
                _s_net_wb = calc.network
                for _p_st_wb in self.energy_coupling_plans:
                    if _p_st_wb.steam_electric and _p_st_wb.dependent.domain == "steam" and _p_st_wb.dependent.balance_row < 0:
                        if _wb_st_dem is None:
                            _wb_st_dem = _s_net_wb.demand.copy()
                            _wb_st_fix = _s_net_wb.fixed_injection.copy()
                        _q_fin_st = float(self.x[_p_st_wb.state_col])
                        if _p_st_wb.dependent.kind == "load":
                            _lp_wb = int(_p_st_wb.dependent.device_pos)
                            _np_wb = int(_s_net_wb.load_node_pos[_lp_wb])
                            _s_net_wb.demand[_np_wb] += _q_fin_st - float(_s_net_wb.load_flow_set[_lp_wb])
                        elif _p_st_wb.dependent.kind in {"source", "storage"}:
                            _sp_wb = int(_p_st_wb.dependent.device_pos)
                            _np_wb = int(_s_net_wb.source_node_pos[_sp_wb])
                            _s_net_wb.fixed_injection[_np_wb] += _q_fin_st - float(_s_net_wb.source_flow_set[_sp_wb])
            try:
                calc.commit_state(
                    state,
                    converged=sub_conv,
                    iterations=self.iterations,
                    normF=fluid_norm,
                )
            finally:
                if _wb_st_dem is not None:
                    calc.network.demand[:] = _wb_st_dem
                    calc.network.fixed_injection[:] = _wb_st_fix
            # 汇总流体潮流物理一致性诊断告警到多能告警列表（先清除该流体上一轮的诊断告警）
            _pc_prefix = str(getattr(calc, "PHYSICAL_CHECK_PREFIX", "[physical-check] "))
            _fluid_tag = f"{name}: {_pc_prefix}"
            self.multi_energy.warnings[:] = [
                w for w in self.multi_energy.warnings if not str(w).startswith(_fluid_tag)
            ]
            for _w in list(getattr(calc.network, "warnings", []) or []):
                if str(_w).startswith(_pc_prefix):
                    self._add_multi_energy_warning(f"{name}: {_w}")

        self._apply_final_coupling_endpoint_controls(ac_result, dc_result)

        # 多能耦合终态端点控制可能改写 ac_result / dc_result 的 gen / load 及同母线平衡机出力，
        # 需重算缩并闭合开关/断路器/零阻抗支路 KCL 潮流，确保耦合功率在物理母线间严格守恒。
        if self.energy_coupling_plans:
            if self.ac_calc is not None and isinstance(ac_result, dict) and ac_result:
                self.ac_calc._backfill_collapsed_ac_zero_edges(
                    bus=ac_result["bus"],
                    gen=ac_result["gen"],
                    load=ac_result["load"],
                    shunt=ac_result["shunt"],
                    branch=ac_result["branch"],
                    transformer=ac_result["transformer"],
                    three_winding_transformer=ac_result["three_winding_transformer"],
                    zero_branch=ac_result["zero_branch"],
                    switch=ac_result["switch"],
                    breaker=ac_result["break"],
                    acac=ac_result["acac"],
                )
            if self.dc_calc is not None and isinstance(dc_result, dict) and dc_result:
                self.dc_calc._backfill_collapsed_dc_zero_edges(
                    bus=dc_result["bus"],
                    branch=dc_result["branch"],
                    load=dc_result["load"],
                    gen=dc_result["gen"],
                    zero_branch=dc_result["zero_branch"],
                    switch=dc_result["switch"],
                    breaker=dc_result["break"],
                    dcdc=dc_result["dcdc"],
                    node_lookup=self.dc_calc._alive_node_lookup_array(),
                )

        self._write_skipped_results_to_network()

        dcac_result = np.zeros((self.N_dcac, 5), dtype=np.float64)
        ac_V = dc_V = None
        if self.N_dcac:
            _, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)
        if self.N_dcac:
            dcac = dcac_x.reshape(self.N_dcac, 3)
            dcac_result[:, 0] = dcac[:, 0]
            dcac_result[:, 1] = dcac[:, 1]
            dcac_result[:, 2] = dcac[:, 2]
            dc_v = dc_V[self.dcac_dc_pos]
            ac_v = ac_V[self.dcac_ac_pos]
            dcac_result[:, 3] = np.divide(
                dcac[:, 0],
                dc_v,
                out=np.zeros(self.N_dcac, dtype=np.float64),
                where=np.abs(dc_v) > self.params.min_voltage,
            )
            dcac_result[:, 4] = np.divide(
                np.hypot(dcac[:, 1], dcac[:, 2]),
                ac_v,
                out=np.zeros(self.N_dcac, dtype=np.float64),
                where=np.abs(ac_v) > self.params.min_voltage,
            )
        if self.result_mode == "none":
            self.result = {}
            self.lf_result = None
            return
        if self.result_mode == "summary":
            summary = self._hybrid_summary()
            self.result = {
                "ac": self._ac_array_summary(ac_result),
                "dc": self._dc_array_summary(dc_result),
                "hybrid": summary,
                "summary": summary,
            }
            self.lf_result = None
            return
        # 无论 array 还是 full 模式、无论 N_dcac 是否为 0，在 PPC 模式下始终构建 19 列 DCAC_COLS 完整结果副本，
        # 先清零全部结果列（覆盖停运与死岛行）再填入活跃换流器解，并通过正确属性 dcac_list.ppc 绑定只读副本，绝不原地污染输入 ppc["dcac"]
        self._dcac_result_table = None
        if self._converter_ppc_mode and isinstance(getattr(self.network, "ppc", None), dict):
            raw_dcac_tbl = self.network.ppc.get("dcac")
            if raw_dcac_tbl is not None and raw_dcac_tbl.size:
                dcac_out = raw_dcac_tbl.copy()
                dcac_out[:, DCAC_COLS["dc_p"]] = 0.0
                dcac_out[:, DCAC_COLS["ac_p"]] = 0.0
                dcac_out[:, DCAC_COLS["ac_q"]] = 0.0
                dcac_out[:, DCAC_COLS["dc_i"]] = 0.0
                dcac_out[:, DCAC_COLS["ac_i"]] = 0.0
                if self.N_dcac and self.dcac_row_pos.size:
                    dcac_out[self.dcac_row_pos, DCAC_COLS["dc_p"]] = dcac_result[:, 0]
                    dcac_out[self.dcac_row_pos, DCAC_COLS["ac_p"]] = dcac_result[:, 1]
                    dcac_out[self.dcac_row_pos, DCAC_COLS["ac_q"]] = dcac_result[:, 2]
                    dcac_out[self.dcac_row_pos, DCAC_COLS["dc_i"]] = dcac_result[:, 3]
                    dcac_out[self.dcac_row_pos, DCAC_COLS["ac_i"]] = dcac_result[:, 4]
                self._dcac_result_table = dcac_out
                dcac_list = getattr(self.network, "dcac_converters", None)
                if dcac_list is not None and hasattr(dcac_list, "ppc") and isinstance(dcac_list.ppc, dict):
                    dcac_list.ppc = {**dcac_list.ppc, "dcac": dcac_out}

        if self.result_mode == "array":
            self._set_array_result(ac_result, dc_result, dcac_result)
            self.lf_result = None
            return

        self._set_array_result(ac_result, dc_result, dcac_result)
        skip_lf_result = self.skip_lf_result
        if self.ac_calc is not None:
            self._write_ac_ppc_result_to_network()
        if self.dc_calc is not None:
            self._write_dc_ppc_result_to_network()
        if self.N_dcac and not self._converter_ppc_mode:
            dc_p = dcac_result[:, 0]
            ac_p = dcac_result[:, 1]
            ac_q = dcac_result[:, 2]
            dc_i = dcac_result[:, 3]
            ac_i = dcac_result[:, 4]
            dc_v = dc_V[self.dcac_dc_pos]
            ac_v = ac_V[self.dcac_ac_pos]
            for conv, p_dc, p_ac, q_ac, i_dc, i_ac in zip(self.dcac_devices, dc_p, ac_p, ac_q, dc_i, ac_i):
                conv.dc_p = float(p_dc)
                conv.ac_p = float(p_ac)
                conv.ac_q = float(q_ac)
                conv.dc_i = float(i_dc)
                conv.ac_i = float(i_ac)
            for conv, dcv, acv in zip(self.dcac_devices, dc_v, ac_v):
                if getattr(conv, "dc_node_obj", None) is not None:
                    conv.dc_node_obj.voltage = float(dcv)
                if getattr(conv, "ac_node_obj", None) is not None:
                    conv.ac_node_obj.voltage = float(acv)
        if skip_lf_result:
            self.lf_result = None
        else:
            self.lf_result = self._build_lf_result(ac_V, dc_V)

    def _set_ac_dcac_power_injections(self, dcac_x) -> None:
        """Expose DCAC AC-terminal powers to AC writeback."""
        if self.ac_calc is None:
            return
        if self.N_dcac == 0:
            self.ac_calc._external_ac_p_injection = None
            self.ac_calc._external_ac_q_injection = None
            self.ac_calc._external_ac_bus_p_injection = None
            self.ac_calc._external_ac_bus_q_injection = None
            return

        p = np.zeros(self.ac_calc.N, dtype=np.float64)
        q = np.zeros(self.ac_calc.N, dtype=np.float64)
        dcac = dcac_x.reshape(self.N_dcac, 3)
        p += np.bincount(self.dcac_ac_pos, weights=dcac[:, 1], minlength=self.ac_calc.N)
        q += np.bincount(self.dcac_ac_pos, weights=dcac[:, 2], minlength=self.ac_calc.N)

        self.ac_calc._external_ac_p_injection = p
        self.ac_calc._external_ac_q_injection = q
        # 同步记录原始物理母线行维度的换流器交流注入（兼容 PPC 与对象双模式），供闭合开关潮流反算精确计入
        ac_bus_tbl = self.ac_calc.ppc.get("bus")
        dcac_tbl = (getattr(self.network, "ppc", {}) or {}).get("dcac") if self._converter_ppc_mode else None
        if ac_bus_tbl is not None and ac_bus_tbl.size:
            n_ac_bus = int(ac_bus_tbl.shape[0])
            ac_node_ids_arr = None
            if self._converter_ppc_mode and dcac_tbl is not None and dcac_tbl.size and self.dcac_row_pos.size == self.N_dcac:
                ac_node_ids_arr = dcac_tbl[self.dcac_row_pos, DCAC_COLS["ac_node"]]
            elif not self._converter_ppc_mode and len(self.dcac_devices) == self.N_dcac:
                ac_node_ids_arr = np.asarray([int(c.ac_node) for c in self.dcac_devices], dtype=np.int64)
            if ac_node_ids_arr is not None:
                ac_node_rows = self.ac_calc._ppc_node_rows(ac_node_ids_arr, allow_missing=True)
                ok_ac = (ac_node_rows >= 0) & (ac_node_rows < n_ac_bus)
                bp = np.zeros(n_ac_bus, dtype=np.float64)
                bq = np.zeros(n_ac_bus, dtype=np.float64)
                if np.any(ok_ac):
                    np.add.at(bp, ac_node_rows[ok_ac], dcac[ok_ac, 1])
                    np.add.at(bq, ac_node_rows[ok_ac], dcac[ok_ac, 2])
                self.ac_calc._external_ac_bus_p_injection = bp
                self.ac_calc._external_ac_bus_q_injection = bq
            else:
                self.ac_calc._external_ac_bus_p_injection = None
                self.ac_calc._external_ac_bus_q_injection = None
        else:
            self.ac_calc._external_ac_bus_p_injection = None
            self.ac_calc._external_ac_bus_q_injection = None

    def _set_dc_converter_power_injections(self, dcac_x) -> None:
        """Expose final DC-side converter injections to DC result writeback."""
        if self.dc_calc is None:
            return
        if self.N_dcac == 0:
            self.dc_calc._external_dc_p_injection = None
            self.dc_calc._external_dc_bus_p_injection = None
            return

        dcac = dcac_x.reshape(self.N_dcac, 3)
        self.dc_calc._external_dc_p_injection = np.bincount(
            self.dcac_dc_pos,
            weights=dcac[:, 0],
            minlength=self.dc_calc.N,
        )
        dc_bus_tbl = self.dc_calc.ppc.get("bus")
        dcac_tbl = (getattr(self.network, "ppc", {}) or {}).get("dcac") if self._converter_ppc_mode else None
        if dc_bus_tbl is not None and dc_bus_tbl.size:
            n_dc_bus = int(dc_bus_tbl.shape[0])
            dc_nids = None
            if self._converter_ppc_mode and dcac_tbl is not None and dcac_tbl.size and self.dcac_row_pos.size == self.N_dcac:
                dc_nids = dcac_tbl[self.dcac_row_pos, DCAC_COLS["dc_node"]].astype(np.int64, copy=False).tolist()
            elif not self._converter_ppc_mode and len(self.dcac_devices) == self.N_dcac:
                dc_nids = [int(c.dc_node) for c in self.dcac_devices]
            if dc_nids is not None:
                id_to_r = {int(bid): r for r, bid in enumerate(dc_bus_tbl[:, DC_BUS_COLS["idx"]].astype(np.int64, copy=False).tolist())}
                bp_dc = np.zeros(n_dc_bus, dtype=np.float64)
                for k_d, nid in enumerate(dc_nids):
                    r_d = id_to_r.get(int(nid))
                    if r_d is not None:
                        bp_dc[r_d] += float(dcac[k_d, 0])
                self.dc_calc._external_dc_bus_p_injection = bp_dc
            else:
                self.dc_calc._external_dc_bus_p_injection = None
        else:
            self.dc_calc._external_dc_bus_p_injection = None

    @staticmethod
    def _ppc_converter_key(names, row_pos, idx) -> str:
        if names is not None and row_pos < len(names):
            name = str(names[row_pos])
            if name:
                return name
        return str(int(idx))

    def _build_ppc_converter_lf_result(self, result: HybridLFResult, ac_V=None, dc_V=None) -> None:
        """Build the Hybrid-owned DCAC full-result dictionary from PPC tables."""
        ppc = getattr(self.network, "ppc", {}) or {}
        if self.N_dcac and (ac_V is None or dc_V is None):
            ac_x, dc_x, _dcac_x = self._split_x(self.x)
            _theta, ac_V, dc_V = self._cached_state_values(ac_x, dc_x)

        dcac_table = self._dcac_result_table
        if dcac_table is None:
            dcac_table = ppc.get("dcac")
        if dcac_table is not None and dcac_table.size:
            dc_v_by_row = np.zeros(dcac_table.shape[0], dtype=np.float64)
            ac_v_by_row = np.zeros(dcac_table.shape[0], dtype=np.float64)
            if self.dcac_row_pos.size and dc_V is not None and ac_V is not None:
                dc_v_by_row[self.dcac_row_pos] = dc_V[self.dcac_dc_pos]
                ac_v_by_row[self.dcac_row_pos] = ac_V[self.dcac_ac_pos]
            names = ppc.get("dcac_name")
            active = dcac_table[:, DCAC_COLS["run_stat"]] == 1
            active_rows = np.flatnonzero(active)
            if active_rows.size == 0:
                return
            # 拷贝活动换流器快照数组并延迟构造结果对象字典
            active_table = dcac_table[active_rows].copy()
            dc_v_active = dc_v_by_row[active_rows].copy()
            ac_v_active = ac_v_by_row[active_rows].copy()
            total_rows = int(dcac_table.shape[0])

            def _build_dcac_dict():
                if names is not None and len(names) == total_rows:
                    row_names = result_name_list(names, total_rows)
                    keys = [
                        row_names[pos] or str(int(active_table[k, DCAC_COLS["idx"]]))
                        for k, pos in enumerate(active_rows.tolist())
                    ]
                else:
                    keys = [str(int(val)) for val in active_table[:, DCAC_COLS["idx"]].tolist()]
                return zip(
                    keys,
                    starmap(
                        DCACPortResult,
                        zip(
                            active_table[:, DCAC_COLS["dc_p"]].tolist(),
                            active_table[:, DCAC_COLS["dc_i"]].tolist(),
                            dc_v_active.tolist(),
                            active_table[:, DCAC_COLS["ac_p"]].tolist(),
                            active_table[:, DCAC_COLS["ac_q"]].tolist(),
                            active_table[:, DCAC_COLS["ac_i"]].tolist(),
                            ac_v_active.tolist(),
                        ),
                    ),
                )

            result.dcac.dcac_converters = LazyResultDict(_build_dcac_dict, int(active_rows.size))

    def _build_lf_result(self, ac_V=None, dc_V=None) -> HybridLFResult:
        ac_result = self.ac_calc._build_lf_result_from_ppc() if self.ac_calc is not None else None
        dc_result = self.dc_calc._build_lf_result_from_ppc() if self.dc_calc is not None else None
        result = HybridLFResult(
            arrays=dict(self.result),
            network=self.network,
            ac_network=self.network.ac,
            dc_network=self.network.dc,
            calc=self,
            ac_calc=self.ac_calc,
            dc_calc=self.dc_calc,
            rc=0 if self.converged else -1,
            ac=ac_result,
            dc=dc_result,
        )
        if self._converter_ppc_mode:
            self._build_ppc_converter_lf_result(result, ac_V, dc_V)
            return result

        for conv in getattr(self.network, "dcac_converters", []):
            if getattr(conv, "run_stat", 1) != 1:
                continue
            dc_v = float(getattr(conv.dc_node_obj, "voltage", 0.0) or 0.0)
            ac_v = float(getattr(conv.ac_node_obj, "voltage", 0.0) or 0.0)
            result.dcac.dcac_converters[_lf_device_key(conv)] = SimpleNamespace(
                i_p=float(getattr(conv, "dc_p", 0.0) or 0.0),
                i_c=float(getattr(conv, "dc_i", 0.0) or 0.0),
                i_v=dc_v,
                j_p=float(getattr(conv, "ac_p", 0.0) or 0.0),
                j_q=float(getattr(conv, "ac_q", 0.0) or 0.0),
                j_c=float(getattr(conv, "ac_i", 0.0) or 0.0),
                j_v=ac_v,
            )
        return result

    def _build_lf_result_from_ppc(self) -> HybridLFResult:
        """Compatibility helper matching AC/DC naming.

        Hybrid LF already stores PPC-backed AC/DC sub-results before building the
        final HybridLFResult, so this delegates to `_build_lf_result()`.
        """
        return self._build_lf_result()


def print_hybrid_result(calc: HybridPowerFlowCalc, rc: int) -> None:
    result = calc.lf_result
    if result is None:
        print(f"收敛状态: {'已收敛' if calc.converged else '未收敛'}, 返回码: {rc}, iter={calc.iterations}, normF={calc.normF:.3e}")
        if calc.failure_reason:
            print(f"失败原因: {calc.failure_reason}")
        return
    print("\n=== 多能系统联合潮流计算结果 ===")
    print(
        f"节点总数: {result.total_energy_nodes} "
        f"(AC={len(result.ac_network.nodes)}, DC={len(result.dc_network.nodes)}, "
        f"流体={result.total_fluid_nodes})"
    )

    print("\n1. AC 节点电压:")
    for node in result.ac_network.nodes:
        print(f"   AC 节点 {node.idx}: V={node.voltage:.6f} pu, angle={node.angle:.6f} rad")

    print("\n2. DC 节点电压:")
    for node in result.dc_network.nodes:
        print(f"   DC 节点 {node.idx}: V={node.voltage:.6f} pu")

    print("\n3. AC 发电机:")
    for gen in result.ac_network.generators:
        print(f"   AC 发电机 {gen.idx} 节点 {gen.node}: P={gen.p:.6f} pu, Q={gen.q:.6f} pu")

    print("\n4. DC 发电机:")
    for gen in result.dc_network.generators:
        print(f"   DC 发电机 {gen.idx} 节点 {gen.node}: P={gen.p:.6f} pu, I={gen.current:.6f} pu")

    print("\n5. DC/DC 变流器:")
    for conv in result.dc_network.dcdc_converters:
        print(
            f"   DCDC {conv.idx} {conv.i_node}->{conv.j_node} "
            f"控制:i={conv.i_control_type},j={conv.j_control_type}: "
            f"Pi={conv.i_p:.6f} pu, Pj={conv.j_p:.6f} pu, loss={conv.i_p + conv.j_p:.6f} pu"
        )

    print("\n6. DC/AC 逆变器:")
    for conv in result.network.dcac_converters:
        print(
            f"   DCAC {conv.idx} {conv.dc_node}->AC{conv.ac_node} "
            f"控制:AC={conv.ac_control_type},DC={conv.dc_control_type}: "
            f"Pdc={conv.dc_p:.6f} pu, Pac={conv.ac_p:.6f} pu, Qac={conv.ac_q:.6f} pu, "
            f"loss={conv.dc_p + conv.ac_p:.6f} pu"
        )

    print("\n7. AC/AC 柔性互联:")
    for conv in result.ac_network.acac_converters:
        print(
            f"   ACAC {conv.idx} AC{conv.i_node}->AC{conv.j_node} "
            f"控制:i={conv.i_control_type},j={conv.j_control_type}: "
            f"Pi={conv.i_p:.6f} pu, Qi={conv.i_q:.6f} pu, "
            f"Pj={conv.j_p:.6f} pu, Qj={conv.j_q:.6f} pu, "
            f"loss={conv.i_p + conv.j_p:.6f} pu"
        )

    if result.ac is not None:
        print("\n7.1 AC 零阻抗支路:")
        for name, tie in result.ac.zero_branches.items():
            print(
                f"   {name}: P={tie.i_p:.6f} pu, Q={tie.i_q:.6f} pu, "
                f"I={tie.i_c:.6f} pu, V={tie.i_v:.6f} pu"
            )

        print("\n7.2 AC 刀闸:")
        for name, tie in result.ac.breakers.items():
            print(
                f"   {name}: P={tie.i_p:.6f} pu, Q={tie.i_q:.6f} pu, "
                f"I={tie.i_c:.6f} pu, V={tie.i_v:.6f} pu"
            )

    if result.dc is not None:
        print("\n7.3 DC 零阻抗支路:")
        for name, tie in result.dc.zero_branches.items():
            print(
                f"   {name}: P={tie.i_p:.6f} pu, I={tie.i_c:.6f} pu, "
                f"V={tie.i_v:.6f} pu"
            )

        print("\n7.4 DC 刀闸:")
        for name, tie in result.dc.breakers.items():
            print(
                f"   {name}: P={tie.i_p:.6f} pu, I={tie.i_c:.6f} pu, "
                f"V={tie.i_v:.6f} pu"
            )

    print("\n8. 收敛信息:")
    if result.ac_calc is not None:
        print(f"   AC: {'已收敛' if result.ac_calc.converged else '未收敛'}, iter={result.ac_calc.iterations}, normF={result.ac_calc.normF:.3e}")
    else:
        print("   AC: 文件中无 AC 子网")
    if result.dc_calc is not None:
        print(f"   DC: {'已收敛' if result.dc_calc.converged else '未收敛'}, iter={result.dc_calc.iterations}, normF={result.dc_calc.normF:.3e}")
    else:
        print("   DC: 文件中无 DC 子网")
    print(
        f"   Hybrid: {'已收敛' if result.converged else '未收敛'}, "
        f"返回码: {rc}, iter={calc.iterations}, normF={calc.normF:.3e}"
    )

    ac_gen = sum(gen.p for gen in result.ac_network.generators)
    ac_load = sum(load.p for load in result.ac_network.loads)
    dc_gen = sum(gen.p for gen in result.dc_network.generators)
    dc_load = sum(load.p for load in result.dc_network.loads)
    print("\n9. 功率汇总:")
    print(f"   AC: gen={ac_gen:.6f} pu, load={ac_load:.6f} pu, diff={ac_gen - ac_load:.6f} pu")
    print(f"   DC: gen={dc_gen:.6f} pu, load={dc_load:.6f} pu, diff={dc_gen - dc_load:.6f} pu")

    if result.fluid_calcs:
        print("\n10. 流体网络:")
        for name, fluid_calc in result.fluid_calcs.items():
            print(
                f"   {name}: {'已收敛' if fluid_calc.converged else '未收敛'}, "
                f"nodes={len(fluid_calc.network.nodes)}, edges={len(fluid_calc.network.edges)}, "
                f"iter={fluid_calc.iterations}, normF={fluid_calc.normF:.3e}"
            )
    if result.couplings:
        print("\n11. 多能耦合设备:")
        for item in result.couplings:
            print(
                f"   {item.table_name}:{item.name}: status={item.status}, "
                f"t1={item.t1_value} {item.t1_unit}, t2={item.t2_value} {item.t2_unit}, "
                f"residual={item.residual}"
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid electric/heat/gas/hydrogen/steam power flow")
    parser.add_argument("file", nargs="?", default=str(DEFAULT_HYBRID_EFILE), help="Hybrid E file path")
    parser.add_argument("--para", default=str(DEFAULT_LF_PARAMETER_FILE), help="Power-flow algorithm parameter file.")
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--min-voltage", type=float, default=None)
    parser.add_argument(
        "--linear-solver",
        default=None,
        help="Sparse linear solver. Default: umfpack for hybrid cases with DC network, pyklu for AC-only cases.",
    )
    parser.add_argument("--result-mode", choices=("full", "array", "summary", "none"), default="full")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    network = _read_lf_network_from_file(args.file)
    calc = HybridPowerFlowCalc(
        network,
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
        print_hybrid_result(calc, rc)
    elif not args.quiet:
        print(f"收敛状态: {'已收敛' if calc.converged else '未收敛'}, iter={calc.iterations}, normF={calc.normF:.3e}")
        for name, fluid_calc in calc.fluid_calcs.items():
            print(
                f"{name}: {'已收敛' if fluid_calc.converged else '未收敛'}, "
                f"iter={fluid_calc.iterations}, normF={fluid_calc.normF:.3e}"
            )
        if calc.failure_reason:
            print(f"失败原因: {calc.failure_reason}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
