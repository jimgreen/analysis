"""Array-oriented steady-state models for heat, gas, and hydrogen networks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

from efile_read import _read_efile_rows, efile_factory_from_file, efile_factory_from_rows
from paths import resolve_project_file
from model.effective_state import propagate_composite_run_states
from model.setpoint_validation import sanitize_fixed_setpoints


PRESSURE_CONTROL = "PRESSURE"
FLOW_CONTROL = "FLOW"
PASSIVE_CONTROL = "PASSIVE"
RATIO_CONTROL = "RATIO"
GAIN_CONTROL = "GAIN"
CLOSED_CONTROL = "CLOSED"


_MISSING_CELL_TOKENS = frozenset({"", "-", "--", "n/a", "na", "none", "null", "nan"})
_CONTROL_TYPE_ALIASES = {
    "P": PRESSURE_CONTROL,
    "V": PRESSURE_CONTROL,
    "PRESSURE": PRESSURE_CONTROL,
    "SLACK": PRESSURE_CONTROL,
    "Q": FLOW_CONTROL,
    "M": FLOW_CONTROL,
    "MASS": FLOW_CONTROL,
    "FLOW": FLOW_CONTROL,
    "FIXED_FLOW": FLOW_CONTROL,
    "OPEN": PASSIVE_CONTROL,
    "PASSIVE": PASSIVE_CONTROL,
    "NONE": PASSIVE_CONTROL,
    "RATIO": RATIO_CONTROL,
    "GAIN": GAIN_CONTROL,
    "BOOST": GAIN_CONTROL,
    "CLOSED": CLOSED_CONTROL,
    "OFF": CLOSED_CONTROL,
}


def _is_missing_cell(value) -> bool:
    if value is None:
        return True
    t = type(value)
    if t is float or t is int:
        return False
    if t is str:
        return value.strip().lower() in _MISSING_CELL_TOKENS
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_CELL_TOKENS
    return False


def _float(row, name: str, default: float = 0.0) -> float:
    d = getattr(row, "__dict__", None)
    value = d.get(name, default) if d is not None else getattr(row, name, default)
    if value is None:
        return float(default)
    t = type(value)
    if t is float:
        return value
    if t is int:
        return float(value)
    if _is_missing_cell(value):
        return float(default)
    return float(value)


def _int(row, name: str, default: int = 0) -> int:
    d = getattr(row, "__dict__", None)
    value = d.get(name, default) if d is not None else getattr(row, name, default)
    if value is None:
        return int(default)
    t = type(value)
    if t is int:
        return value
    if _is_missing_cell(value):
        return int(default)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        num = float(value)
        if not np.isfinite(num):
            return int(default)
        return int(num)


def _optional_int(row, name: str) -> Optional[int]:
    d = getattr(row, "__dict__", None)
    value = d.get(name, None) if d is not None else getattr(row, name, None)
    if value is None:
        return None
    if type(value) is int:
        return value
    if _is_missing_cell(value):
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        num = float(value)
        if not np.isfinite(num):
            return None
        return int(num)


def _optional_int_alias(row, *names: str) -> Optional[int]:
    d = getattr(row, "__dict__", None)
    if d is not None:
        for name in names:
            value = d.get(name)
            if value is None:
                continue
            if type(value) is int:
                return value
            if not _is_missing_cell(value):
                if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                    return int(value)
                try:
                    return int(value)
                except (TypeError, ValueError):
                    num = float(value)
                    if np.isfinite(num):
                        return int(num)
        return None
    for name in names:
        value = _optional_int(row, name)
        if value is not None:
            return value
    return None


def _prefix_aliases(prefix: str) -> tuple[str, ...]:
    if prefix == "Hydro":
        return ("Hydro", "H2", "Hydrogen")
    return (prefix,)


def _model_rows(model, *table_names: str):
    for table_name in table_names:
        yield from getattr(model, table_name, ()) or ()


def _optional_float_alias(row, *names: str, default: float = np.nan) -> float:
    d = getattr(row, "__dict__", None)
    if d is not None:
        for name in names:
            value = d.get(name)
            if value is None:
                continue
            t = type(value)
            if t is float:
                return value
            if t is int:
                return float(value)
            if not _is_missing_cell(value):
                return float(value)
        return float(default)
    for name in names:
        value = getattr(row, name, None)
        if not _is_missing_cell(value):
            return float(value)
    return float(default)


def _text(row, name: str, default: str = "") -> str:
    d = getattr(row, "__dict__", None)
    value = d.get(name, default) if d is not None else getattr(row, name, default)
    if value is None or value == "":
        return str(default)
    return value if type(value) is str else str(value)


def normalize_control_type(value, default: str = PASSIVE_CONTROL) -> str:
    text = str(value or default).strip().upper()
    return _CONTROL_TYPE_ALIASES.get(text, text)


def _source_uses_explicit_return(item: "FluidSource") -> bool:
    return item.supply_node is not None and item.return_node is not None


def _load_uses_explicit_return(item: "FluidLoad") -> bool:
    return item.supply_node is not None and item.return_node is not None


def _exchanger_primary_is_explicit(item: "HeatExchanger") -> bool:
    return item.primary_supply_node is not None and item.primary_return_node is not None


def _exchanger_secondary_is_explicit(item: "HeatExchanger") -> bool:
    return item.secondary_return_node is not None and item.secondary_supply_node is not None


@dataclass(slots=True)
class FluidMedium:
    density: float = 0.8
    compressibility: float = 1.0
    molar_mass: float = 0.018
    temperature: float = 288.15
    heat_capacity: float = 4.186
    ambient_temperature: float = 20.0
    flow_factor: Optional[float] = None
    reference_temperature: float = 100.0
    reference_enthalpy: float = 2676.0
    ambient_enthalpy: float = 419.0
    feedwater_enthalpy: float = 419.0

    def conductance_factor(self, *, potential_power: int) -> float:
        if potential_power != 2:
            return 1.0
        if self.flow_factor is not None:
            ff = float(self.flow_factor)
            if not np.isfinite(ff) or ff <= 0.0:
                raise ValueError(f"FluidMedium.flow_factor must be finite and positive, got {self.flow_factor!r}")
            return max(ff, 1e-12)
        z = float(self.compressibility)
        temperature = float(self.temperature)
        molar_mass = float(self.molar_mass)
        if not (np.isfinite(z) and z > 0.0 and np.isfinite(temperature) and temperature > 0.0 and np.isfinite(molar_mass) and molar_mass > 0.0):
            raise ValueError(
                f"FluidMedium parameters (compressibility={z!r}, temperature={temperature!r}, molar_mass={molar_mass!r}) must be finite and positive"
            )
        return float(np.sqrt((molar_mass / 0.018) * (288.15 / max(temperature, 1e-12)) / max(z, 1e-12)))


@dataclass(slots=True)
class FluidNode:
    idx: int
    name: str
    pressure: float
    supply_temperature: float = 80.0
    return_temperature: float = 50.0
    enthalpy: float = 2800.0
    temperature: float = 100.0
    run_stat: int = 1
    pressure_min: float = np.nan
    pressure_max: float = np.nan
    temperature_min: float = np.nan
    temperature_max: float = np.nan
    supply_temperature_min: float = np.nan
    supply_temperature_max: float = np.nan
    return_temperature_min: float = np.nan
    return_temperature_max: float = np.nan
    enthalpy_min: float = np.nan
    enthalpy_max: float = np.nan


@dataclass(slots=True)
class FluidSource:
    idx: int
    name: str
    node: Optional[int]
    control_type: str
    pressure_set: float
    flow_set: float = 0.0
    alpha: float = 1.0
    flow_min: float = -np.inf
    flow_max: float = np.inf
    supply_temperature: float = 80.0
    supply_temperature_set: Optional[float] = None
    return_temperature_set: float = 50.0
    enthalpy_set: float = 3000.0
    run_stat: int = 1
    supply_node: Optional[int] = None
    return_node: Optional[int] = None
    pressure_min: float = np.nan
    pressure_max: float = np.nan
    temperature_min: float = np.nan
    temperature_max: float = np.nan
    supply_temperature_min: float = np.nan
    supply_temperature_max: float = np.nan
    return_temperature_min: float = np.nan
    return_temperature_max: float = np.nan
    enthalpy_min: float = np.nan
    enthalpy_max: float = np.nan
    heat_min: float = np.nan
    heat_max: float = np.nan

    def __post_init__(self) -> None:
        if self.supply_temperature_set is None:
            self.supply_temperature_set = float(self.supply_temperature)
        else:
            self.supply_temperature_set = float(self.supply_temperature_set)
            self.supply_temperature = self.supply_temperature_set
        self.return_temperature_set = float(self.return_temperature_set)


@dataclass(slots=True)
class FluidStorage(FluidSource):
    """Bidirectional source equivalent; positive flow discharges to the network.

    In an explicit-return heat network, discharge injects at the supply port and
    charge injects the cooled medium at the return port.
    """


@dataclass(slots=True)
class FluidLoad:
    idx: int
    name: str
    node: Optional[int]
    flow_set: float
    heat_power: float = 0.0
    condensate_enthalpy: float = 419.0
    run_stat: int = 1
    supply_node: Optional[int] = None
    return_node: Optional[int] = None
    flow_min: float = np.nan
    flow_max: float = np.nan
    pressure_min: float = np.nan
    pressure_max: float = np.nan
    temperature_min: float = np.nan
    temperature_max: float = np.nan
    supply_temperature_min: float = np.nan
    supply_temperature_max: float = np.nan
    return_temperature_min: float = np.nan
    return_temperature_max: float = np.nan
    enthalpy_min: float = np.nan
    enthalpy_max: float = np.nan
    heat_min: float = np.nan
    heat_max: float = np.nan


@dataclass(slots=True)
class FluidEdge:
    idx: int
    name: str
    i_node: int
    j_node: int
    kind: str
    control_type: str = PASSIVE_CONTROL
    conductance: float = 1.0
    flow_set: float = 0.0
    ratio: float = 1.0
    pressure_gain: float = 0.0
    heat_loss: float = 0.0
    run_stat: int = 1
    flow_min: float = np.nan
    flow_max: float = np.nan
    pressure_min: float = np.nan
    pressure_max: float = np.nan
    temperature_min: float = np.nan
    temperature_max: float = np.nan
    enthalpy_min: float = np.nan
    enthalpy_max: float = np.nan
    heat_min: float = np.nan
    heat_max: float = np.nan
    flow: float = 0.0


@dataclass(slots=True)
class HeatExchanger:
    idx: int
    name: str
    i_node: Optional[int]
    j_node: Optional[int]
    control_type: str
    primary_flow: float
    secondary_flow: float
    heat_set: float = 0.0
    effectiveness: float = 1.0
    heat_loss: float = 0.0
    run_stat: int = 1
    primary_supply_node: Optional[int] = None
    primary_return_node: Optional[int] = None
    secondary_return_node: Optional[int] = None
    secondary_supply_node: Optional[int] = None
    flow_min: float = np.nan
    flow_max: float = np.nan
    heat_min: float = np.nan
    heat_max: float = np.nan
    temperature_min: float = np.nan
    temperature_max: float = np.nan


@dataclass
class FluidNetwork:
    prefix: str
    potential_power: int
    thermal: bool = False
    steam: bool = False
    medium: FluidMedium = field(default_factory=FluidMedium)
    nodes: List[FluidNode] = field(default_factory=list)
    sources: List[FluidSource] = field(default_factory=list)
    storages: List[FluidStorage] = field(default_factory=list)
    loads: List[FluidLoad] = field(default_factory=list)
    pipes: List[FluidEdge] = field(default_factory=list)
    valves: List[FluidEdge] = field(default_factory=list)
    controllers: List[FluidEdge] = field(default_factory=list)
    heat_exchangers: List[HeatExchanger] = field(default_factory=list)
    explicit_return: bool = False
    source: Optional[Path] = None

    def _record_setpoint_corrections(self, corrections) -> None:
        existing = getattr(self, "setpoint_corrections", [])
        known = {
            (
                item.get("device_type"),
                item.get("index"),
                item.get("field"),
                item.get("original"),
                item.get("replacement"),
            )
            for item in existing
        }
        for item in corrections:
            key = (
                item.get("device_type"),
                item.get("index"),
                item.get("field"),
                item.get("original"),
                item.get("replacement"),
            )
            if key not in known:
                existing.append(item)
                known.add(key)
        self.setpoint_corrections = existing

    def _sanitize_node_initial_boundaries(self, live_nodes) -> None:
        node_indices = np.asarray([node.idx for node in live_nodes], dtype=np.int64)
        pressure = np.asarray([node.pressure for node in live_nodes], dtype=np.float64)
        pressure, corrections = sanitize_fixed_setpoints(
            pressure,
            np.ones(pressure.size, dtype=bool),
            fallback=1.0,
            minimum=np.finfo(np.float64).eps,
            maximum=np.inf,
            device_type=f"{self.prefix}Node",
            field="pressure",
            indices=node_indices,
        )
        for pos, value in enumerate(pressure.tolist()):
            live_nodes[pos].pressure = float(value)
        self._record_setpoint_corrections(corrections)

        if self.thermal:
            temperature_specs = (
                ("supply_temperature", 80.0),
                ("return_temperature", 50.0),
                ("temperature", 80.0),
            )
            for field_name, default in temperature_specs:
                values = np.asarray(
                    [getattr(node, field_name) for node in live_nodes],
                    dtype=np.float64,
                )
                fallback = default
                if field_name == "temperature":
                    fallback = np.asarray(
                        [node.supply_temperature for node in live_nodes],
                        dtype=np.float64,
                    )
                values, corrections = sanitize_fixed_setpoints(
                    values,
                    np.ones(values.size, dtype=bool),
                    fallback=fallback,
                    minimum=np.finfo(np.float64).eps,
                    maximum=np.inf,
                    default_fallback=default,
                    device_type=f"{self.prefix}Node",
                    field=field_name,
                    indices=node_indices,
                )
                for pos, value in enumerate(values.tolist()):
                    setattr(live_nodes[pos], field_name, float(value))
                self._record_setpoint_corrections(corrections)

        if self.steam:
            enthalpy = np.asarray(
                [node.enthalpy for node in live_nodes],
                dtype=np.float64,
            )
            enthalpy, corrections = sanitize_fixed_setpoints(
                enthalpy,
                np.ones(enthalpy.size, dtype=bool),
                fallback=3000.0,
                minimum=np.finfo(np.float64).eps,
                maximum=np.inf,
                default_fallback=3000.0,
                device_type=f"{self.prefix}Node",
                field="enthalpy",
                indices=node_indices,
            )
            for pos, value in enumerate(enthalpy.tolist()):
                live_nodes[pos].enthalpy = float(value)
            self._record_setpoint_corrections(corrections)

    def _sanitize_source_boundaries(self) -> None:
        source_indices = np.asarray([item.idx for item in self.sources], dtype=np.int64)
        pressure_fallback = self.node_pressure[self.source_node_pos]
        pressure, corrections = sanitize_fixed_setpoints(
            self.source_pressure_set,
            self.source_is_pressure_controlled,
            fallback=pressure_fallback,
            minimum=np.finfo(np.float64).eps,
            maximum=np.inf,
            default_fallback=1.0,
            device_type=f"{self.prefix}Source",
            field="pressure_set",
            indices=source_indices,
        )
        self.source_pressure_set = pressure
        for pos, value in enumerate(pressure.tolist()):
            self.sources[pos].pressure_set = float(value)
        self._record_setpoint_corrections(corrections)

        if self.steam:
            enthalpy_fallback = self.node_enthalpy[self.source_node_pos]
            enthalpy, corrections = sanitize_fixed_setpoints(
                self.source_enthalpy_set,
                np.ones(self.source_enthalpy_set.size, dtype=bool),
                fallback=enthalpy_fallback,
                minimum=np.finfo(np.float64).eps,
                maximum=np.inf,
                default_fallback=3000.0,
                device_type=f"{self.prefix}Source",
                field="enthalpy_set",
                indices=source_indices,
            )
            self.source_enthalpy_set = enthalpy
            for pos, value in enumerate(enthalpy.tolist()):
                self.sources[pos].enthalpy_set = float(value)
            self._record_setpoint_corrections(corrections)

        if not self.thermal:
            return
        temperature_specs = (
            (
                "supply_temperature_set",
                self.source_supply_temperature_set,
                self.source_supply_node_pos,
                self.supply_temperature_state_by_node,
            ),
            (
                "return_temperature_set",
                self.source_return_temperature_set,
                self.source_return_node_pos,
                self.return_temperature_state_by_node,
            ),
        )
        for field_name, values, node_positions, state_by_node in temperature_specs:
            fallback = self.initial_temperature_state[state_by_node[node_positions]]
            default = 80.0 if field_name == "supply_temperature_set" else 50.0
            values, corrections = sanitize_fixed_setpoints(
                values,
                np.ones(values.size, dtype=bool),
                fallback=fallback,
                minimum=np.finfo(np.float64).eps,
                maximum=np.inf,
                default_fallback=default,
                device_type=f"{self.prefix}Source",
                field=field_name,
                indices=source_indices,
            )
            setattr(self, f"source_{field_name}", values)
            for pos, value in enumerate(values.tolist()):
                setattr(self.sources[pos], field_name, float(value))
                if field_name == "supply_temperature_set":
                    self.sources[pos].supply_temperature = float(value)
            self._record_setpoint_corrections(corrections)
        self.source_supply_temperature = self.source_supply_temperature_set

    def prepare(self) -> "FluidNetwork":
        known_sources = {id(item) for item in self.sources}
        self.sources.extend(
            item for item in self.storages if id(item) not in known_sources
        )
        all_nodes_before = list(self.nodes)
        all_sources_before = list(self.sources)
        all_loads_before = list(self.loads)
        all_exchangers_before = list(self.heat_exchangers)
        live_nodes = [node for node in self.nodes if int(node.run_stat) == 1]
        if not live_nodes:
            raise RuntimeError(f"{self.prefix} network has no live nodes")
        seen_node_idx = set()
        for node in live_nodes:
            n_idx = int(node.idx)
            if n_idx in seen_node_idx:
                raise ValueError(f"{self.prefix} network contains duplicate live node idx {n_idx}")
            seen_node_idx.add(n_idx)
        self._sanitize_node_initial_boundaries(live_nodes)
        self.nodes = live_nodes
        self.node_idx = np.asarray([node.idx for node in live_nodes], dtype=np.int64)
        self.node_name = np.asarray([node.name for node in live_nodes], dtype=object)
        self.node_pressure = np.asarray([node.pressure for node in live_nodes], dtype=np.float64)
        self.node_temperature = np.asarray([node.temperature for node in live_nodes], dtype=np.float64)
        self.node_supply_temperature = np.asarray(
            [node.supply_temperature for node in live_nodes], dtype=np.float64
        )
        self.node_return_temperature = np.asarray(
            [node.return_temperature for node in live_nodes], dtype=np.float64
        )
        self.node_enthalpy = np.asarray([node.enthalpy for node in live_nodes], dtype=np.float64)
        self.node_pos_by_idx = {int(idx): pos for pos, idx in enumerate(self.node_idx.tolist())}
        self.node_pos_by_name = {str(name): pos for pos, name in enumerate(self.node_name.tolist())}

        if self.thermal:
            self.sources = [
                item
                for item in self.sources
                if int(item.run_stat) == 1
                and (
                    (
                        _source_uses_explicit_return(item)
                        and item.supply_node is not None
                        and item.return_node is not None
                        and int(item.supply_node) in self.node_pos_by_idx
                        and int(item.return_node) in self.node_pos_by_idx
                    )
                    or (
                        not _source_uses_explicit_return(item)
                        and item.node is not None
                        and int(item.node) in self.node_pos_by_idx
                    )
                )
            ]
            self.loads = [
                item
                for item in self.loads
                if int(item.run_stat) == 1
                and (
                    (
                        _load_uses_explicit_return(item)
                        and item.supply_node is not None
                        and item.return_node is not None
                        and int(item.supply_node) in self.node_pos_by_idx
                        and int(item.return_node) in self.node_pos_by_idx
                    )
                    or (
                        not _load_uses_explicit_return(item)
                        and item.node is not None
                        and int(item.node) in self.node_pos_by_idx
                    )
                )
            ]
            valid_exchangers = []
            for item in self.heat_exchangers:
                if int(item.run_stat) != 1:
                    continue
                p_sup = item.primary_supply_node if _exchanger_primary_is_explicit(item) else item.i_node
                p_ret = item.primary_return_node if _exchanger_primary_is_explicit(item) else item.i_node
                s_ret = item.secondary_return_node if _exchanger_secondary_is_explicit(item) else item.j_node
                s_sup = item.secondary_supply_node if _exchanger_secondary_is_explicit(item) else item.j_node
                if (
                    p_sup is not None
                    and p_ret is not None
                    and s_ret is not None
                    and s_sup is not None
                    and int(p_sup) in self.node_pos_by_idx
                    and int(p_ret) in self.node_pos_by_idx
                    and int(s_ret) in self.node_pos_by_idx
                    and int(s_sup) in self.node_pos_by_idx
                ):
                    valid_exchangers.append(item)
            self.heat_exchangers = valid_exchangers
        else:
            self.sources = [
                item
                for item in self.sources
                if int(item.run_stat) == 1 and item.node is not None and int(item.node) in self.node_pos_by_idx
            ]
            self.loads = [
                item
                for item in self.loads
                if int(item.run_stat) == 1 and item.node is not None and int(item.node) in self.node_pos_by_idx
            ]
            self.heat_exchangers = []
        self.storages = [
            item for item in self.sources if isinstance(item, FluidStorage)
        ]
        all_edges = [*self.pipes, *self.valves, *self.controllers]
        # 过滤自环边 (i_node == j_node) 及空端点，防止无效零贡献边混入水力/热力求解
        self.edges = [
            edge
            for edge in all_edges
            if int(edge.run_stat) == 1
            and normalize_control_type(edge.control_type) != CLOSED_CONTROL
            and edge.i_node is not None
            and edge.j_node is not None
            and int(edge.i_node) != int(edge.j_node)
            and int(edge.i_node) in self.node_pos_by_idx
            and int(edge.j_node) in self.node_pos_by_idx
        ]
        # 记录停运/关闭/关联停运节点的非活跃流体设备名，供量测预过滤识别死岛/停运异常
        inactive_by_type: Dict[str, set] = {}
        live_node_names = {str(n.name) for n in live_nodes}
        dead_nodes = {str(n.name) for n in all_nodes_before if str(n.name) not in live_node_names}
        if dead_nodes:
            inactive_by_type[f"{self.prefix}Node"] = dead_nodes
        live_src_ids = {id(item) for item in self.sources}
        for item in all_sources_before:
            if id(item) not in live_src_ids:
                dtype = f"{self.prefix}Storage" if isinstance(item, FluidStorage) else f"{self.prefix}Source"
                inactive_by_type.setdefault(dtype, set()).add(str(item.name))
        live_load_ids = {id(item) for item in self.loads}
        for item in all_loads_before:
            if id(item) not in live_load_ids:
                inactive_by_type.setdefault(f"{self.prefix}Load", set()).add(str(item.name))
        live_exch_ids = {id(item) for item in self.heat_exchangers}
        for item in all_exchangers_before:
            if id(item) not in live_exch_ids:
                inactive_by_type.setdefault("HeatExchanger", set()).add(str(item.name))
        live_edge_ids = {id(edge) for edge in self.edges}
        ctrl_type = (
            f"{self.prefix}Pump"
            if (self.thermal or self.prefix == "Water")
            else (f"{self.prefix}PressureReducer" if self.steam else f"{self.prefix}Compressor")
        )
        for edge in all_edges:
            if id(edge) not in live_edge_ids:
                kind = str(getattr(edge, "kind", "PIPE")).upper()
                if kind == "PIPE":
                    dtype = f"{self.prefix}Pipe"
                elif kind == "VALVE":
                    dtype = f"{self.prefix}Valve"
                else:
                    dtype = ctrl_type
                inactive_by_type.setdefault(dtype, set()).add(str(edge.name))
        self.inactive_device_names_by_type = inactive_by_type
        self.edge_name = np.asarray([edge.name for edge in self.edges], dtype=object)
        self.edge_kind = np.asarray([edge.kind for edge in self.edges], dtype=object)
        self.edge_control_type = np.asarray(
            [normalize_control_type(edge.control_type) for edge in self.edges], dtype=object
        )
        known_edge_controls = {PASSIVE_CONTROL, FLOW_CONTROL, RATIO_CONTROL, GAIN_CONTROL, CLOSED_CONTROL}
        for edge, ctrl in zip(self.edges, self.edge_control_type.tolist()):
            if ctrl not in known_edge_controls:
                raise ValueError(f"{self.prefix} edge {edge.name} has unknown control_type {edge.control_type!r}")
        self.edge_i = np.asarray(
            [self.node_pos_by_idx[int(edge.i_node)] for edge in self.edges], dtype=np.int64
        )
        self.edge_j = np.asarray(
            [self.node_pos_by_idx[int(edge.j_node)] for edge in self.edges], dtype=np.int64
        )
        factor = self.medium.conductance_factor(potential_power=self.potential_power)

        def _finite_ge(val: float, floor: float, label: str) -> float:
            vf = float(val)
            if not np.isfinite(vf):
                raise ValueError(f"{self.prefix} {label} must be finite, got {val!r}")
            return max(vf, floor)

        def _finite_clamp(val: float, lo: float, hi: float, label: str) -> float:
            vf = float(val)
            if not np.isfinite(vf):
                raise ValueError(f"{self.prefix} {label} must be finite, got {val!r}")
            return min(max(vf, lo), hi)

        self.edge_conductance = np.asarray(
            [_finite_ge(float(edge.conductance) * factor, 1e-12, f"edge {edge.name} conductance") for edge in self.edges],
            dtype=np.float64,
        )
        self.edge_flow_set = np.asarray(
            [_finite_ge(edge.flow_set, -np.inf, f"edge {edge.name} flow_set") for edge in self.edges],
            dtype=np.float64,
        )
        self.edge_ratio = np.asarray(
            [_finite_ge(edge.ratio, 1e-12, f"edge {edge.name} ratio") for edge in self.edges],
            dtype=np.float64,
        )
        self.edge_pressure_gain = np.asarray(
            [_finite_ge(edge.pressure_gain, -np.inf, f"edge {edge.name} pressure_gain") for edge in self.edges],
            dtype=np.float64,
        )
        self.edge_heat_loss = np.asarray(
            [_finite_ge(edge.heat_loss, 0.0, f"edge {edge.name} heat_loss") for edge in self.edges],
            dtype=np.float64,
        )
        self.edge_pos_by_name = {str(name): pos for pos, name in enumerate(self.edge_name.tolist())}

        self.passive_edge_pos = np.flatnonzero(self.edge_control_type == PASSIVE_CONTROL).astype(np.int64)
        self.fixed_flow_edge_pos = np.flatnonzero(self.edge_control_type == FLOW_CONTROL).astype(np.int64)
        regulated_mask = np.isin(self.edge_control_type, (RATIO_CONTROL, GAIN_CONTROL))
        self.regulated_edge_pos = np.flatnonzero(regulated_mask).astype(np.int64)

        n_node = len(self.nodes)
        n_edge = len(self.edges)
        if n_edge:
            cols = np.repeat(np.arange(n_edge, dtype=np.int64), 2)
            rows = np.empty(2 * n_edge, dtype=np.int64)
            rows[0::2] = self.edge_i
            rows[1::2] = self.edge_j
            values = np.tile(np.asarray([-1.0, 1.0]), n_edge)
            self.incidence = coo_matrix((values, (rows, cols)), shape=(n_node, n_edge)).tocsr()
        else:
            self.incidence = csr_matrix((n_node, 0), dtype=np.float64)

        if n_edge:
            # 直接由边端点构造无向邻接矩阵求连通分量，避免高开销的 |A|@|A|^T 稀疏乘法
            pressure_adjacency = coo_matrix(
                (np.ones(n_edge, dtype=np.int8), (self.edge_i, self.edge_j)),
                shape=(n_node, n_node),
            ).tocsr()
            self.island_count, self.node_island = connected_components(
                pressure_adjacency, directed=False
            )
        else:
            self.island_count = n_node
            self.node_island = np.arange(n_node, dtype=np.int32)

        if self.thermal:
            topology_i = self.edge_i.tolist()
            topology_j = self.edge_j.tolist()
            for item in self.sources:
                if _source_uses_explicit_return(item):
                    topology_i.append(self.node_pos_by_idx[int(item.return_node)])
                    topology_j.append(self.node_pos_by_idx[int(item.supply_node)])
            for item in self.loads:
                if _load_uses_explicit_return(item):
                    topology_i.append(self.node_pos_by_idx[int(item.supply_node)])
                    topology_j.append(self.node_pos_by_idx[int(item.return_node)])
            for item in self.heat_exchangers:
                if _exchanger_primary_is_explicit(item):
                    topology_i.append(self.node_pos_by_idx[int(item.primary_supply_node)])
                    topology_j.append(self.node_pos_by_idx[int(item.primary_return_node)])
                if _exchanger_secondary_is_explicit(item):
                    topology_i.append(self.node_pos_by_idx[int(item.secondary_return_node)])
                    topology_j.append(self.node_pos_by_idx[int(item.secondary_supply_node)])
            if topology_i:
                ti_arr = np.asarray(topology_i, dtype=np.int64)
                tj_arr = np.asarray(topology_j, dtype=np.int64)
                adjacency = coo_matrix(
                    (np.ones(ti_arr.size, dtype=np.int8), (ti_arr, tj_arr)),
                    shape=(n_node, n_node),
                ).tocsr()
                self.thermal_circuit_count, self.node_thermal_circuit = connected_components(
                    adjacency, directed=False
                )
            else:
                self.thermal_circuit_count = n_node
                self.node_thermal_circuit = np.arange(n_node, dtype=np.int32)
        else:
            self.thermal_circuit_count = int(self.island_count)
            self.node_thermal_circuit = self.node_island.copy()

        if self.thermal:
            island_modes: Dict[int, bool] = {}

            def register_node_mode(node_idx: int, explicit: bool, device_name: str) -> None:
                node_pos = self.node_pos_by_idx[int(node_idx)]
                island = int(self.node_island[node_pos])
                previous = island_modes.get(island)
                if previous is not None and previous != bool(explicit):
                    raise ValueError(
                        f"heat hydraulic island {island} mixes explicit and implicit return models; "
                        f"conflict found at {device_name}"
                    )
                island_modes[island] = bool(explicit)

            for item in self.sources:
                explicit = _source_uses_explicit_return(item)
                if explicit:
                    register_node_mode(int(item.supply_node), True, item.name)
                    register_node_mode(int(item.return_node), True, item.name)
                else:
                    register_node_mode(int(item.node), False, item.name)
            for item in self.loads:
                explicit = _load_uses_explicit_return(item)
                if explicit:
                    register_node_mode(int(item.supply_node), True, item.name)
                    register_node_mode(int(item.return_node), True, item.name)
                else:
                    register_node_mode(int(item.node), False, item.name)
            for item in self.heat_exchangers:
                primary_explicit = _exchanger_primary_is_explicit(item)
                secondary_explicit = _exchanger_secondary_is_explicit(item)
                if primary_explicit:
                    register_node_mode(int(item.primary_supply_node), True, item.name)
                    register_node_mode(int(item.primary_return_node), True, item.name)
                else:
                    register_node_mode(int(item.i_node), False, item.name)
                if secondary_explicit:
                    register_node_mode(int(item.secondary_return_node), True, item.name)
                    register_node_mode(int(item.secondary_supply_node), True, item.name)
                else:
                    register_node_mode(int(item.j_node), False, item.name)
            default_island_explicit = bool(island_modes) and all(island_modes.values())
            self.node_explicit_return = np.asarray(
                [island_modes.get(int(island), default_island_explicit) for island in self.node_island.tolist()],
                dtype=bool,
            )
            self.explicit_return = bool(np.any(self.node_explicit_return))
            self.mixed_return = bool(
                self.explicit_return and np.any(~self.node_explicit_return)
            )
            self.supply_temperature_state_by_node = np.arange(n_node, dtype=np.int64)
            self.return_temperature_state_by_node = self.supply_temperature_state_by_node.copy()
            implicit_nodes = np.flatnonzero(~self.node_explicit_return).astype(np.int64)
            self.return_temperature_state_by_node[implicit_nodes] = (
                n_node + np.arange(implicit_nodes.size, dtype=np.int64)
            )
            self.temperature_state_count = n_node + implicit_nodes.size
            self.initial_temperature_state = np.empty(
                self.temperature_state_count, dtype=np.float64
            )
            self.initial_temperature_state[:n_node] = np.where(
                self.node_explicit_return,
                self.node_temperature,
                self.node_supply_temperature,
            )
            if implicit_nodes.size:
                self.initial_temperature_state[n_node:] = self.node_return_temperature[
                    implicit_nodes
                ]
        else:
            self.node_explicit_return = np.zeros(n_node, dtype=bool)
            self.mixed_return = False
            self.supply_temperature_state_by_node = np.empty(0, dtype=np.int64)
            self.return_temperature_state_by_node = np.empty(0, dtype=np.int64)
            self.temperature_state_count = 0
            self.initial_temperature_state = np.empty(0, dtype=np.float64)

        if self.thermal:
            self.source_explicit_return = np.asarray(
                [_source_uses_explicit_return(item) for item in self.sources], dtype=bool
            )
            self.load_explicit_return = np.asarray(
                [_load_uses_explicit_return(item) for item in self.loads], dtype=bool
            )
            self.source_supply_node_pos = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.supply_node if explicit else item.node)
                    ]
                    for item, explicit in zip(self.sources, self.source_explicit_return.tolist())
                ],
                dtype=np.int64,
            )
            self.source_return_node_pos = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.return_node if explicit else item.node)
                    ]
                    for item, explicit in zip(self.sources, self.source_explicit_return.tolist())
                ],
                dtype=np.int64,
            )
            self.load_supply_node_pos = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.supply_node if explicit else item.node)
                    ]
                    for item, explicit in zip(self.loads, self.load_explicit_return.tolist())
                ],
                dtype=np.int64,
            )
            self.load_return_node_pos = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.return_node if explicit else item.node)
                    ]
                    for item, explicit in zip(self.loads, self.load_explicit_return.tolist())
                ],
                dtype=np.int64,
            )
            self.source_node_pos = self.source_supply_node_pos
            self.load_node_pos = self.load_supply_node_pos
        else:
            self.source_explicit_return = np.zeros(len(self.sources), dtype=bool)
            self.load_explicit_return = np.zeros(len(self.loads), dtype=bool)
            self.source_node_pos = np.asarray(
                [self.node_pos_by_idx[int(item.node)] for item in self.sources], dtype=np.int64
            )
            self.load_node_pos = np.asarray(
                [self.node_pos_by_idx[int(item.node)] for item in self.loads], dtype=np.int64
            )
            self.source_supply_node_pos = self.source_node_pos
            self.source_return_node_pos = self.source_node_pos
            self.load_supply_node_pos = self.load_node_pos
            self.load_return_node_pos = self.load_node_pos
        self.source_name = np.asarray([item.name for item in self.sources], dtype=object)
        self.source_is_storage = np.asarray(
            [isinstance(item, FluidStorage) for item in self.sources],
            dtype=bool,
        )
        self.storage_source_pos = np.flatnonzero(self.source_is_storage).astype(np.int64)
        self.storage_name = self.source_name[self.storage_source_pos]
        self.load_name = np.asarray([item.name for item in self.loads], dtype=object)
        self.source_pos_by_name = {str(name): pos for pos, name in enumerate(self.source_name.tolist())}
        self.storage_pos_by_name = {
            str(self.source_name[pos]): int(pos)
            for pos in self.storage_source_pos.tolist()
        }
        self.load_pos_by_name = {str(name): pos for pos, name in enumerate(self.load_name.tolist())}
        self.source_control_type = np.asarray(
            [normalize_control_type(item.control_type, FLOW_CONTROL) for item in self.sources], dtype=object
        )
        self.source_is_pressure_controlled = (
            self.source_control_type == PRESSURE_CONTROL
        )
        if self.prefix == "Hydro":
            # A connected hydrogen tank fixes its node pressure regardless of
            # the legacy source-flow control field. Its flow becomes the
            # balancing output required to hold that pressure.
            self.source_is_pressure_controlled |= self.source_is_storage
        self.source_pressure_set = np.asarray([item.pressure_set for item in self.sources], dtype=np.float64)
        self.source_flow_set = np.asarray(
            [_finite_ge(item.flow_set, -np.inf, f"source {item.name} flow_set") for item in self.sources],
            dtype=np.float64,
        )
        self.source_alpha = np.asarray(
            [_finite_ge(item.alpha, 0.0, f"source {item.name} alpha") for item in self.sources],
            dtype=np.float64,
        )
        self.source_flow_min = np.asarray([item.flow_min for item in self.sources], dtype=np.float64)
        self.source_flow_max = np.asarray([item.flow_max for item in self.sources], dtype=np.float64)
        self.source_supply_temperature_set = np.asarray(
            [item.supply_temperature_set for item in self.sources], dtype=np.float64
        )
        self.source_return_temperature_set = np.asarray(
            [item.return_temperature_set for item in self.sources], dtype=np.float64
        )
        # Compatibility view for thermal transport code and existing result APIs.
        self.source_supply_temperature = self.source_supply_temperature_set
        self.source_enthalpy_set = np.asarray([item.enthalpy_set for item in self.sources], dtype=np.float64)
        self._sanitize_source_boundaries()
        self.load_flow_set = np.asarray(
            [_finite_ge(item.flow_set, 0.0, f"load {item.name} flow_set") for item in self.loads],
            dtype=np.float64,
        )
        self.load_heat_power = np.asarray(
            [_finite_ge(item.heat_power, 0.0, f"load {item.name} heat_power") for item in self.loads],
            dtype=np.float64,
        )
        self.load_condensate_enthalpy = np.asarray(
            [
                _finite_ge(item.condensate_enthalpy, -np.inf, f"load {item.name} condensate_enthalpy")
                for item in self.loads
            ],
            dtype=np.float64,
        )
        self.exchanger_name = np.asarray([item.name for item in self.heat_exchangers], dtype=object)
        self.exchanger_pos_by_name = {
            str(name): pos for pos, name in enumerate(self.exchanger_name.tolist())
        }
        if self.thermal:
            self.exchanger_primary_explicit = np.asarray(
                [_exchanger_primary_is_explicit(item) for item in self.heat_exchangers], dtype=bool
            )
            self.exchanger_secondary_explicit = np.asarray(
                [_exchanger_secondary_is_explicit(item) for item in self.heat_exchangers], dtype=bool
            )
            self.exchanger_primary_supply = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.primary_supply_node if explicit else item.i_node)
                    ]
                    for item, explicit in zip(
                        self.heat_exchangers, self.exchanger_primary_explicit.tolist()
                    )
                ],
                dtype=np.int64,
            )
            self.exchanger_primary_return = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.primary_return_node if explicit else item.i_node)
                    ]
                    for item, explicit in zip(
                        self.heat_exchangers, self.exchanger_primary_explicit.tolist()
                    )
                ],
                dtype=np.int64,
            )
            self.exchanger_secondary_return = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.secondary_return_node if explicit else item.j_node)
                    ]
                    for item, explicit in zip(
                        self.heat_exchangers, self.exchanger_secondary_explicit.tolist()
                    )
                ],
                dtype=np.int64,
            )
            self.exchanger_secondary_supply = np.asarray(
                [
                    self.node_pos_by_idx[
                        int(item.secondary_supply_node if explicit else item.j_node)
                    ]
                    for item, explicit in zip(
                        self.heat_exchangers, self.exchanger_secondary_explicit.tolist()
                    )
                ],
                dtype=np.int64,
            )
            self.exchanger_i = self.exchanger_primary_supply
            self.exchanger_j = self.exchanger_secondary_return
        else:
            self.exchanger_primary_explicit = np.zeros(0, dtype=bool)
            self.exchanger_secondary_explicit = np.zeros(0, dtype=bool)
            self.exchanger_i = np.asarray(
                [self.node_pos_by_idx[int(item.i_node)] for item in self.heat_exchangers], dtype=np.int64
            )
            self.exchanger_j = np.asarray(
                [self.node_pos_by_idx[int(item.j_node)] for item in self.heat_exchangers], dtype=np.int64
            )
        self.exchanger_control_type = np.asarray(
            [str(item.control_type).strip().upper() for item in self.heat_exchangers], dtype=object
        )
        self.exchanger_primary_flow = np.asarray(
            [_finite_ge(item.primary_flow, 0.0, f"exchanger {item.name} primary_flow") for item in self.heat_exchangers],
            dtype=np.float64,
        )
        self.exchanger_secondary_flow = np.asarray(
            [_finite_ge(item.secondary_flow, 0.0, f"exchanger {item.name} secondary_flow") for item in self.heat_exchangers],
            dtype=np.float64,
        )
        self.exchanger_heat_set = np.asarray(
            [_finite_ge(item.heat_set, 0.0, f"exchanger {item.name} heat_set") for item in self.heat_exchangers],
            dtype=np.float64,
        )
        self.exchanger_effectiveness = np.asarray(
            [_finite_clamp(item.effectiveness, 0.0, 1.0, f"exchanger {item.name} effectiveness") for item in self.heat_exchangers],
            dtype=np.float64,
        )
        self.exchanger_heat_loss = np.asarray(
            [_finite_clamp(item.heat_loss, 0.0, 1.0, f"exchanger {item.name} heat_loss") for item in self.heat_exchangers],
            dtype=np.float64,
        )

        self.warnings = [
            (
                f"{item['device_type']}[{item['index']}] {item['field']} "
                f"was {item['original']!r}; using {item['replacement']:.6g}"
            )
            for item in getattr(self, "setpoint_corrections", [])
        ]
        fixed_temperature_by_state: Dict[int, List[float]] = {}
        if self.thermal:
            for source_pos in self.storage_source_pos.tolist():
                supply_node = int(self.source_supply_node_pos[source_pos])
                return_node = int(self.source_return_node_pos[source_pos])
                supply_state = int(
                    self.supply_temperature_state_by_node[supply_node]
                )
                return_state = int(
                    self.return_temperature_state_by_node[return_node]
                )
                fixed_temperature_by_state.setdefault(supply_state, []).append(
                    float(self.source_supply_temperature_set[source_pos])
                )
                fixed_temperature_by_state.setdefault(return_state, []).append(
                    float(self.source_return_temperature_set[source_pos])
                )
        self.fixed_temperature_state_pos = np.asarray(
            sorted(fixed_temperature_by_state), dtype=np.int64
        )
        self.fixed_temperature = np.asarray(
            [
                np.mean(fixed_temperature_by_state[int(state)])
                for state in self.fixed_temperature_state_pos.tolist()
            ],
            dtype=np.float64,
        )
        if self.fixed_temperature_state_pos.size:
            self.initial_temperature_state[
                self.fixed_temperature_state_pos
            ] = self.fixed_temperature
        for state, values in fixed_temperature_by_state.items():
            if len(values) <= 1:
                continue
            self.warnings.append(
                f"temperature state {state} has {len(values)} HeatStorage anchors; "
                f"using average temperature {np.mean(values):.6f}"
            )

        self.fixed_injection = np.zeros(n_node, dtype=np.float64)
        self.demand = np.zeros(n_node, dtype=np.float64)
        flow_sources = np.flatnonzero(
            (self.source_control_type == FLOW_CONTROL)
            & ~self.source_is_pressure_controlled
        )
        if self.thermal:
            if flow_sources.size:
                explicit = flow_sources[self.source_explicit_return[flow_sources]]
                implicit = flow_sources[~self.source_explicit_return[flow_sources]]
                if explicit.size:
                    np.add.at(
                        self.fixed_injection,
                        self.source_return_node_pos[explicit],
                        -self.source_flow_set[explicit],
                    )
                    np.add.at(
                        self.fixed_injection,
                        self.source_supply_node_pos[explicit],
                        self.source_flow_set[explicit],
                    )
                if implicit.size:
                    np.add.at(
                        self.fixed_injection,
                        self.source_node_pos[implicit],
                        self.source_flow_set[implicit],
                    )
            if self.load_node_pos.size:
                explicit = np.flatnonzero(self.load_explicit_return)
                implicit = np.flatnonzero(~self.load_explicit_return)
                if explicit.size:
                    np.add.at(
                        self.fixed_injection,
                        self.load_supply_node_pos[explicit],
                        -self.load_flow_set[explicit],
                    )
                    np.add.at(
                        self.fixed_injection,
                        self.load_return_node_pos[explicit],
                        self.load_flow_set[explicit],
                    )
                if implicit.size:
                    np.add.at(self.demand, self.load_node_pos[implicit], self.load_flow_set[implicit])
            if self.exchanger_i.size:
                primary_explicit = np.flatnonzero(self.exchanger_primary_explicit)
                primary_implicit = np.flatnonzero(~self.exchanger_primary_explicit)
                secondary_explicit = np.flatnonzero(self.exchanger_secondary_explicit)
                secondary_implicit = np.flatnonzero(~self.exchanger_secondary_explicit)
                if primary_explicit.size:
                    np.add.at(
                        self.fixed_injection,
                        self.exchanger_primary_supply[primary_explicit],
                        -self.exchanger_primary_flow[primary_explicit],
                    )
                    np.add.at(
                        self.fixed_injection,
                        self.exchanger_primary_return[primary_explicit],
                        self.exchanger_primary_flow[primary_explicit],
                    )
                if primary_implicit.size:
                    np.add.at(
                        self.demand,
                        self.exchanger_primary_supply[primary_implicit],
                        self.exchanger_primary_flow[primary_implicit],
                    )
                if secondary_explicit.size:
                    np.add.at(
                        self.fixed_injection,
                        self.exchanger_secondary_return[secondary_explicit],
                        -self.exchanger_secondary_flow[secondary_explicit],
                    )
                    np.add.at(
                        self.fixed_injection,
                        self.exchanger_secondary_supply[secondary_explicit],
                        self.exchanger_secondary_flow[secondary_explicit],
                    )
                if secondary_implicit.size:
                    np.add.at(
                        self.fixed_injection,
                        self.exchanger_secondary_supply[secondary_implicit],
                        self.exchanger_secondary_flow[secondary_implicit],
                    )
        else:
            if flow_sources.size:
                np.add.at(
                    self.fixed_injection,
                    self.source_node_pos[flow_sources],
                    self.source_flow_set[flow_sources],
                )
            if self.load_node_pos.size:
                np.add.at(self.demand, self.load_node_pos, self.load_flow_set)

        pressure_sources = np.flatnonzero(
            self.source_is_pressure_controlled
        ).astype(np.int64)
        fixed_pressure_by_node: Dict[int, List[float]] = {}
        for source_pos in pressure_sources.tolist():
            node_pos = int(self.source_node_pos[source_pos])
            fixed_pressure_by_node.setdefault(node_pos, []).append(float(self.source_pressure_set[source_pos]))
        for node_pos, values in fixed_pressure_by_node.items():
            if len(values) <= 1:
                continue
            self.warnings.append(
                f"node {self.node_name[node_pos]} has {len(values)} pressure anchors; "
                f"using average pressure {np.mean(values):.6f}"
            )
        n_isl = int(self.island_count)
        if n_isl > 0:
            isl_has_anchor = np.zeros(n_isl, dtype=bool)
            if fixed_pressure_by_node:
                anchored_nodes = np.fromiter(fixed_pressure_by_node.keys(), dtype=np.int64, count=len(fixed_pressure_by_node))
                isl_has_anchor[self.node_island[anchored_nodes]] = True
            if not np.all(isl_has_anchor):
                # O(N) 一次扫描确定各无源岛首个节点，避免 O(islands * N) 重复全扫
                first_node_by_isl = np.full(n_isl, -1, dtype=np.int64)
                for nd_pos, isl_id in enumerate(self.node_island.tolist()):
                    if first_node_by_isl[isl_id] < 0:
                        first_node_by_isl[isl_id] = nd_pos
                for island in np.flatnonzero(~isl_has_anchor).tolist():
                    anchor = int(first_node_by_isl[island])
                    if anchor >= 0:
                        fixed_pressure_by_node[anchor] = [float(self.node_pressure[anchor])]
                        self.warnings.append(
                            f"island {island} has no pressure-controlled source; node {self.node_name[anchor]} is the pressure anchor"
                        )
        # 显式回水热网单水力岛闭环满秩护栏：当供回水经旁通/循环泵等连通为同一水力岛，且岛内全部定压节点
        # 均属显式回水定压源（导致其回水端也在同岛且全岛 100% 节点进入 balance_node_pos，ΣF_k≡0 恒等欠秩）时，
        # 自动将首个显式回水定压源的回水端节点（与双岛回水锚定完全对称）锚定为回水基准压力节点。
        if self.thermal and pressure_sources.size > 0 and n_isl > 0:
            explicit_ps = pressure_sources[self.source_explicit_return[pressure_sources]]
            if explicit_ps.size > 0:
                ps_supply_set = {int(self.source_supply_node_pos[p]) for p in explicit_ps.tolist()}
                fixed_by_isl: Dict[int, List[int]] = {}
                for nd_p in fixed_pressure_by_node:
                    isl_p = int(self.node_island[nd_p])
                    fixed_by_isl.setdefault(isl_p, []).append(int(nd_p))
                ps_by_isl: Dict[int, List[int]] = {}
                for src_p in explicit_ps.tolist():
                    s_nd = int(self.source_supply_node_pos[src_p])
                    isl_s = int(self.node_island[s_nd])
                    ps_by_isl.setdefault(isl_s, []).append(int(src_p))
                for isl_id, src_list in ps_by_isl.items():
                    isl_fixed = fixed_by_isl.get(isl_id, [])
                    # 若岛内已有任何非显式定压源供水节点的定压锚点，则全岛不会全部进入 balance_node_pos，天然满秩
                    if not isl_fixed or any(nd_f not in ps_supply_set for nd_f in isl_fixed):
                        continue
                    # 检查该岛所有显式定压源的回水端是否也全在本岛内（构成封闭质量守恒回路）
                    if all(int(self.node_island[int(self.source_return_node_pos[sp])]) == isl_id for sp in src_list):
                        ret_anchor = -1
                        for sp in src_list:
                            cand_r = int(self.source_return_node_pos[sp])
                            if cand_r not in fixed_pressure_by_node:
                                ret_anchor = cand_r
                                break
                        if ret_anchor < 0:
                            isl_nodes = np.flatnonzero(self.node_island == isl_id).tolist()
                            for cand_n in isl_nodes:
                                if int(cand_n) not in fixed_pressure_by_node:
                                    ret_anchor = int(cand_n)
                                    break
                        if ret_anchor >= 0:
                            fixed_pressure_by_node[ret_anchor] = [float(self.node_pressure[ret_anchor])]
                            self.warnings.append(
                                f"island {isl_id} forms a closed explicit-return hydraulic loop; "
                                f"node {self.node_name[ret_anchor]} is anchored as return pressure reference"
                            )
        self.fixed_node_pos = np.asarray(sorted(fixed_pressure_by_node), dtype=np.int64)
        self.fixed_pressure = np.asarray(
            [np.mean(fixed_pressure_by_node[int(pos)]) for pos in self.fixed_node_pos], dtype=np.float64
        )
        self.fixed_potential = self.fixed_pressure ** int(self.potential_power)
        fixed_mask = np.zeros(n_node, dtype=bool)
        fixed_mask[self.fixed_node_pos] = True
        self.free_node_pos = np.flatnonzero(~fixed_mask).astype(np.int64)
        self.free_state_by_node = np.full(n_node, -1, dtype=np.int64)
        self.free_state_by_node[self.free_node_pos] = np.arange(self.free_node_pos.size, dtype=np.int64)
        self.regulated_state_by_edge = np.full(n_edge, -1, dtype=np.int64)
        self.regulated_state_by_edge[self.regulated_edge_pos] = (
            self.free_node_pos.size + np.arange(self.regulated_edge_pos.size, dtype=np.int64)
        )
        if self.thermal:
            explicit_pressure_sources = pressure_sources[
                self.source_explicit_return[pressure_sources]
            ]
            self.pressure_source_group_nodes = np.asarray(
                sorted(
                    {
                        int(self.source_supply_node_pos[pos])
                        for pos in explicit_pressure_sources.tolist()
                    }
                ),
                dtype=np.int64,
            )
            self.pressure_source_groups = [
                explicit_pressure_sources[
                    self.source_supply_node_pos[explicit_pressure_sources] == int(node_pos)
                ].astype(np.int64)
                for node_pos in self.pressure_source_group_nodes.tolist()
            ]
            self.pressure_source_group_by_source = np.full(len(self.sources), -1, dtype=np.int64)
            for group_pos, source_positions in enumerate(self.pressure_source_groups):
                self.pressure_source_group_by_source[source_positions] = group_pos
            balance_nodes = np.concatenate((self.free_node_pos, self.pressure_source_group_nodes))
            self.balance_node_pos = np.asarray(sorted(set(balance_nodes.tolist())), dtype=np.int64)
            self.balance_row_by_node = np.full(n_node, -1, dtype=np.int64)
            self.balance_row_by_node[self.balance_node_pos] = np.arange(
                self.balance_node_pos.size, dtype=np.int64
            )
        else:
            self.pressure_source_group_nodes = np.empty(0, dtype=np.int64)
            self.pressure_source_groups = []
            self.pressure_source_group_by_source = np.full(len(self.sources), -1, dtype=np.int64)
            self.balance_node_pos = self.free_node_pos.copy()
            self.balance_row_by_node = self.free_state_by_node.copy()
        self.prepared = True
        self._build_device_limit_arrays()
        return self

    def _build_device_limit_arrays(self) -> None:
        """汇总活网各流体设备的状态限值向量，供状态估计量测预过滤零拷贝向量化查询。"""
        def _collect(items, field_names) -> Dict[str, np.ndarray]:
            out: Dict[str, np.ndarray] = {}
            if not items:
                return out
            for fname in field_names:
                arr = np.asarray([float(getattr(it, fname, np.nan)) for it in items], dtype=np.float64)
                if np.any(np.isfinite(arr)):
                    out[fname] = arr
            return out

        self.device_limits: Dict[str, Dict[str, np.ndarray]] = {
            "node": _collect(
                self.nodes,
                (
                    "pressure_min", "pressure_max",
                    "temperature_min", "temperature_max",
                    "supply_temperature_min", "supply_temperature_max",
                    "return_temperature_min", "return_temperature_max",
                    "enthalpy_min", "enthalpy_max",
                ),
            ),
            "source": _collect(
                self.sources,
                (
                    "flow_min", "flow_max",
                    "pressure_min", "pressure_max",
                    "temperature_min", "temperature_max",
                    "supply_temperature_min", "supply_temperature_max",
                    "return_temperature_min", "return_temperature_max",
                    "enthalpy_min", "enthalpy_max",
                    "heat_min", "heat_max",
                ),
            ),
            "load": _collect(
                self.loads,
                (
                    "flow_min", "flow_max",
                    "pressure_min", "pressure_max",
                    "temperature_min", "temperature_max",
                    "supply_temperature_min", "supply_temperature_max",
                    "return_temperature_min", "return_temperature_max",
                    "enthalpy_min", "enthalpy_max",
                    "heat_min", "heat_max",
                ),
            ),
            "edge": _collect(
                self.edges,
                (
                    "flow_min", "flow_max",
                    "pressure_min", "pressure_max",
                    "temperature_min", "temperature_max",
                    "enthalpy_min", "enthalpy_max",
                    "heat_min", "heat_max",
                ),
            ),
            "exchanger": _collect(
                self.heat_exchangers,
                (
                    "flow_min", "flow_max",
                    "heat_min", "heat_max",
                    "temperature_min", "temperature_max",
                ),
            ),
        }

    def initial_potential(self) -> np.ndarray:
        pressure = np.maximum(self.node_pressure, 1e-6)
        potential = pressure ** int(self.potential_power)
        if self.fixed_node_pos.size:
            potential[self.fixed_node_pos] = self.fixed_potential
        return potential


def _medium_from_model(model, prefix: str, thermal: bool, steam: bool = False) -> FluidMedium:
    is_liquid = bool(thermal or prefix == "Water")
    default_density = 998.0 if is_liquid else (4.0 if steam else (0.08375 if prefix == "Hydro" else 0.8))
    default_heat_capacity = 2.08 if steam else 4.186
    rows = list(_model_rows(model, *(f"{alias}Medium" for alias in _prefix_aliases(prefix))))
    if not rows:
        return FluidMedium(
            density=default_density,
            molar_mass=0.002016 if prefix == "Hydro" else 0.018,
            heat_capacity=default_heat_capacity,
        )
    row = rows[0]
    flow_factor_value = getattr(row, "flow_factor", None)
    return FluidMedium(
        density=_float(row, "density", default_density),
        compressibility=_float(row, "compressibility", 1.0),
        molar_mass=_float(row, "molar_mass", 0.002016 if prefix == "Hydro" else 0.018),
        temperature=_float(row, "temperature", 288.15),
        heat_capacity=_float(row, "heat_capacity", default_heat_capacity),
        ambient_temperature=_float(row, "ambient_temperature", 20.0),
        flow_factor=None if _is_missing_cell(flow_factor_value) else float(flow_factor_value),
        reference_temperature=_float(row, "reference_temperature", 100.0),
        reference_enthalpy=_float(row, "reference_enthalpy", 2676.0),
        ambient_enthalpy=_float(row, "ambient_enthalpy", 419.0),
        feedwater_enthalpy=_float(row, "feedwater_enthalpy", 419.0),
    )


def _collect_present_keys(rows) -> Optional[frozenset]:
    """一次性探测同表所有行对象的实际属性键并集（含 __dict__ 才启用快速跳过），彻底免去缺失限值列的上万次查询。"""
    if not rows:
        return frozenset()
    key_set: set = set()
    for r in rows:
        d = getattr(r, "__dict__", None)
        if d is None:
            return None
        key_set.update(d.keys())
    return frozenset(key_set)


def _opt_float_if_present(row, present_keys: Optional[frozenset], *names: str, default: float = np.nan) -> float:
    if present_keys is not None and not any(n in present_keys for n in names):
        return float(default)
    return _optional_float_alias(row, *names, default=default)


def _parse_nodes(model, prefix: str, thermal: bool) -> List[FluidNode]:
    rows = list(_model_rows(model, *(f"{alias}Node" for alias in _prefix_aliases(prefix))))
    if not rows:
        return []
    pkeys = _collect_present_keys(rows)
    has_pmin = pkeys is None or ("pressure_min" in pkeys or "p_min" in pkeys)
    has_pmax = pkeys is None or ("pressure_max" in pkeys or "p_max" in pkeys)
    has_tmin = pkeys is None or ("temperature_min" in pkeys or "temp_min" in pkeys or "t_min" in pkeys)
    has_tmax = pkeys is None or ("temperature_max" in pkeys or "temp_max" in pkeys or "t_max" in pkeys)
    has_tsmin = pkeys is None or ("supply_temperature_min" in pkeys or "ts_min" in pkeys or "t_supply_min" in pkeys)
    has_tsmax = pkeys is None or ("supply_temperature_max" in pkeys or "ts_max" in pkeys or "t_supply_max" in pkeys)
    has_trmin = pkeys is None or ("return_temperature_min" in pkeys or "tr_min" in pkeys or "t_return_min" in pkeys)
    has_trmax = pkeys is None or ("return_temperature_max" in pkeys or "tr_max" in pkeys or "t_return_max" in pkeys)
    has_hmin = pkeys is None or ("enthalpy_min" in pkeys or "h_min" in pkeys)
    has_hmax = pkeys is None or ("enthalpy_max" in pkeys or "h_max" in pkeys)
    pref_l = prefix.lower()
    nodes = []
    for row in rows:
        idx_v = _int(row, "idx")
        nodes.append(
            FluidNode(
                idx=idx_v,
                name=_text(row, "name", f"{pref_l}_node_{idx_v}"),
                pressure=_float(row, "pressure", _float(row, "p_set", 1.0)),
                supply_temperature=_float(row, "supply_temperature", 80.0 if thermal else 20.0),
                return_temperature=_float(row, "return_temperature", 50.0 if thermal else 20.0),
                enthalpy=_float(row, "enthalpy", 2800.0),
                temperature=_float(
                    row,
                    "temperature",
                    _float(row, "supply_temperature", 80.0) if thermal else 100.0,
                ),
                run_stat=_int(row, "run_stat", 1),
                pressure_min=_optional_float_alias(row, "pressure_min", "p_min") if has_pmin else np.nan,
                pressure_max=_optional_float_alias(row, "pressure_max", "p_max") if has_pmax else np.nan,
                temperature_min=_optional_float_alias(row, "temperature_min", "temp_min", "t_min") if has_tmin else np.nan,
                temperature_max=_optional_float_alias(row, "temperature_max", "temp_max", "t_max") if has_tmax else np.nan,
                supply_temperature_min=_optional_float_alias(row, "supply_temperature_min", "ts_min", "t_supply_min") if has_tsmin else np.nan,
                supply_temperature_max=_optional_float_alias(row, "supply_temperature_max", "ts_max", "t_supply_max") if has_tsmax else np.nan,
                return_temperature_min=_optional_float_alias(row, "return_temperature_min", "tr_min", "t_return_min") if has_trmin else np.nan,
                return_temperature_max=_optional_float_alias(row, "return_temperature_max", "tr_max", "t_return_max") if has_trmax else np.nan,
                enthalpy_min=_optional_float_alias(row, "enthalpy_min", "h_min") if has_hmin else np.nan,
                enthalpy_max=_optional_float_alias(row, "enthalpy_max", "h_max") if has_hmax else np.nan,
            )
        )
    return nodes


def _parse_sources(model, prefix: str, thermal: bool) -> List[FluidSource]:
    sources = []
    table_names = [f"{alias}Source" for alias in _prefix_aliases(prefix)]
    if prefix == "Hydro":
        table_names.extend(["HydroUnit", "H2Unit", "HydrogenUnit"])
    if thermal and prefix == "Heat":
        table_names.append("HeatSource2")
    for row in _model_rows(model, *table_names):
        legacy_temperature = _float(
            row,
            "supply_temperature",
            80.0 if thermal else 20.0,
        )
        supply_temperature_set = _float(
            row,
            "supply_temperature_set",
            legacy_temperature,
        )
        return_temperature_set = _float(
            row,
            "return_temperature_set",
            _float(row, "return_temperature", 50.0 if thermal else 20.0),
        )
        sources.append(
            FluidSource(
                idx=_int(row, "idx"),
                name=_text(row, "name", f"{prefix.lower()}_source_{_int(row, 'idx')}"),
                node=_optional_int(row, "node"),
                control_type=normalize_control_type(_text(row, "control_type", PRESSURE_CONTROL)),
                pressure_set=_float(row, "pressure_set", _float(row, "p_set", 1.0)),
                flow_set=_float(row, "flow_set", 0.0),
                alpha=_float(row, "alpha", 1.0),
                flow_min=_float(row, "flow_min", -np.inf),
                flow_max=_float(row, "flow_max", np.inf),
                supply_temperature=supply_temperature_set,
                supply_temperature_set=supply_temperature_set,
                return_temperature_set=return_temperature_set,
                enthalpy_set=_float(row, "enthalpy_set", _float(row, "h_set", 3000.0)),
                run_stat=_int(row, "run_stat", 1),
                supply_node=_optional_int_alias(row, "supply_node", "i_node"),
                return_node=_optional_int_alias(row, "return_node", "j_node"),
                pressure_min=_optional_float_alias(row, "pressure_min", "p_min"),
                pressure_max=_optional_float_alias(row, "pressure_max", "p_max"),
                temperature_min=_optional_float_alias(row, "temperature_min", "temp_min", "t_min"),
                temperature_max=_optional_float_alias(row, "temperature_max", "temp_max", "t_max"),
                supply_temperature_min=_optional_float_alias(row, "supply_temperature_min", "ts_min", "t_supply_min"),
                supply_temperature_max=_optional_float_alias(row, "supply_temperature_max", "ts_max", "t_supply_max"),
                return_temperature_min=_optional_float_alias(row, "return_temperature_min", "tr_min", "t_return_min"),
                return_temperature_max=_optional_float_alias(row, "return_temperature_max", "tr_max", "t_return_max"),
                enthalpy_min=_optional_float_alias(row, "enthalpy_min", "h_min"),
                enthalpy_max=_optional_float_alias(row, "enthalpy_max", "h_max"),
                heat_min=_optional_float_alias(row, "heat_min", "heat_power_min"),
                heat_max=_optional_float_alias(row, "heat_max", "heat_power_max"),
            )
        )
    return sources


def _parse_storages(model, prefix: str, thermal: bool) -> List[FluidStorage]:
    storages = []
    node_pressure_by_idx = {
        _int(node, "idx"): _float(
            node,
            "pressure",
            _float(node, "p_set", 1.0),
        )
        for node in _model_rows(model, *(f"{alias}Node" for alias in _prefix_aliases(prefix)))
        if _int(node, "run_stat", 1) == 1
    }
    storage_table_names = [f"{alias}Storage" for alias in _prefix_aliases(prefix)]
    if thermal and prefix == "Heat":
        storage_table_names.append("HeatStorage2")
    for row in _model_rows(model, *storage_table_names):
        max_charge_flow = abs(_float(row, "max_charge_flow", np.inf))
        max_discharge_flow = abs(_float(row, "max_discharge_flow", np.inf))
        legacy_temperature = _float(
            row,
            "supply_temperature",
            80.0 if thermal else 20.0,
        )
        supply_temperature_set = _float(
            row,
            "supply_temperature_set",
            legacy_temperature,
        )
        return_temperature_set = _float(
            row,
            "return_temperature_set",
            _float(row, "return_temperature", 50.0 if thermal else 20.0),
        )
        node_idx = _optional_int(row, "node")
        pressure_set = _float(
            row,
            "pressure_set",
            _float(row, "p_set", np.nan),
        )
        if not np.isfinite(pressure_set) or pressure_set <= 0.0:
            pressure_node_idx = (
                _optional_int_alias(row, "supply_node", "i_node")
                if node_idx is None
                else node_idx
            )
            pressure_set = float(node_pressure_by_idx.get(pressure_node_idx, 1.0))
        storages.append(
            FluidStorage(
                idx=_int(row, "idx"),
                name=_text(row, "name", f"{prefix.lower()}_storage_{_int(row, 'idx')}"),
                node=node_idx,
                control_type=normalize_control_type(
                    _text(row, "control_type", FLOW_CONTROL),
                    FLOW_CONTROL,
                ),
                pressure_set=pressure_set,
                flow_set=_float(row, "flow_set", _float(row, "mass_flow", 0.0)),
                alpha=_float(row, "alpha", 1.0),
                flow_min=_float(row, "flow_min", -max_charge_flow),
                flow_max=_float(row, "flow_max", max_discharge_flow),
                supply_temperature=supply_temperature_set,
                supply_temperature_set=supply_temperature_set,
                return_temperature_set=return_temperature_set,
                enthalpy_set=_float(row, "enthalpy_set", _float(row, "h_set", 3000.0)),
                run_stat=_int(row, "run_stat", 1),
                supply_node=_optional_int_alias(row, "supply_node", "i_node"),
                return_node=_optional_int_alias(row, "return_node", "j_node"),
                pressure_min=_optional_float_alias(row, "pressure_min", "p_min"),
                pressure_max=_optional_float_alias(row, "pressure_max", "p_max"),
                temperature_min=_optional_float_alias(row, "temperature_min", "temp_min", "t_min"),
                temperature_max=_optional_float_alias(row, "temperature_max", "temp_max", "t_max"),
                supply_temperature_min=_optional_float_alias(row, "supply_temperature_min", "ts_min", "t_supply_min"),
                supply_temperature_max=_optional_float_alias(row, "supply_temperature_max", "ts_max", "t_supply_max"),
                return_temperature_min=_optional_float_alias(row, "return_temperature_min", "tr_min", "t_return_min"),
                return_temperature_max=_optional_float_alias(row, "return_temperature_max", "tr_max", "t_return_max"),
                enthalpy_min=_optional_float_alias(row, "enthalpy_min", "h_min"),
                enthalpy_max=_optional_float_alias(row, "enthalpy_max", "h_max"),
                heat_min=_optional_float_alias(row, "heat_min", "heat_power_min"),
                heat_max=_optional_float_alias(row, "heat_max", "heat_power_max"),
            )
        )
    return storages


def _parse_loads(model, prefix: str) -> List[FluidLoad]:
    table_names = [f"{alias}Load" for alias in _prefix_aliases(prefix)]
    if prefix == "Heat":
        table_names.append("HeatLoad2")
    rows = list(_model_rows(model, *table_names))
    if not rows:
        return []
    pkeys = _collect_present_keys(rows)
    has_fmin = pkeys is None or ("flow_min" in pkeys)
    has_fmax = pkeys is None or ("flow_max" in pkeys)
    has_pmin = pkeys is None or ("pressure_min" in pkeys or "p_min" in pkeys)
    has_pmax = pkeys is None or ("pressure_max" in pkeys or "p_max" in pkeys)
    has_tmin = pkeys is None or ("temperature_min" in pkeys or "temp_min" in pkeys or "t_min" in pkeys)
    has_tmax = pkeys is None or ("temperature_max" in pkeys or "temp_max" in pkeys or "t_max" in pkeys)
    has_tsmin = pkeys is None or ("supply_temperature_min" in pkeys or "ts_min" in pkeys or "t_supply_min" in pkeys)
    has_tsmax = pkeys is None or ("supply_temperature_max" in pkeys or "ts_max" in pkeys or "t_supply_max" in pkeys)
    has_trmin = pkeys is None or ("return_temperature_min" in pkeys or "tr_min" in pkeys or "t_return_min" in pkeys)
    has_trmax = pkeys is None or ("return_temperature_max" in pkeys or "tr_max" in pkeys or "t_return_max" in pkeys)
    has_hmin = pkeys is None or ("enthalpy_min" in pkeys or "h_min" in pkeys)
    has_hmax = pkeys is None or ("enthalpy_max" in pkeys or "h_max" in pkeys)
    has_qmin = pkeys is None or ("heat_min" in pkeys or "heat_power_min" in pkeys)
    has_qmax = pkeys is None or ("heat_max" in pkeys or "heat_power_max" in pkeys)
    pref_l = prefix.lower()
    loads = []
    for row in rows:
        idx_v = _int(row, "idx")
        loads.append(
            FluidLoad(
                idx=idx_v,
                name=_text(row, "name", f"{pref_l}_load_{idx_v}"),
                node=_optional_int(row, "node"),
                flow_set=_float(row, "flow_set", _float(row, "mass_flow", 0.0)),
                heat_power=_float(row, "heat_power", 0.0),
                condensate_enthalpy=_float(row, "condensate_enthalpy", 419.0),
                run_stat=_int(row, "run_stat", 1),
                supply_node=_optional_int_alias(row, "supply_node", "i_node"),
                return_node=_optional_int_alias(row, "return_node", "j_node"),
                flow_min=_optional_float_alias(row, "flow_min") if has_fmin else np.nan,
                flow_max=_optional_float_alias(row, "flow_max") if has_fmax else np.nan,
                pressure_min=_optional_float_alias(row, "pressure_min", "p_min") if has_pmin else np.nan,
                pressure_max=_optional_float_alias(row, "pressure_max", "p_max") if has_pmax else np.nan,
                temperature_min=_optional_float_alias(row, "temperature_min", "temp_min", "t_min") if has_tmin else np.nan,
                temperature_max=_optional_float_alias(row, "temperature_max", "temp_max", "t_max") if has_tmax else np.nan,
                supply_temperature_min=_optional_float_alias(row, "supply_temperature_min", "ts_min", "t_supply_min") if has_tsmin else np.nan,
                supply_temperature_max=_optional_float_alias(row, "supply_temperature_max", "ts_max", "t_supply_max") if has_tsmax else np.nan,
                return_temperature_min=_optional_float_alias(row, "return_temperature_min", "tr_min", "t_return_min") if has_trmin else np.nan,
                return_temperature_max=_optional_float_alias(row, "return_temperature_max", "tr_max", "t_return_max") if has_trmax else np.nan,
                enthalpy_min=_optional_float_alias(row, "enthalpy_min", "h_min") if has_hmin else np.nan,
                enthalpy_max=_optional_float_alias(row, "enthalpy_max", "h_max") if has_hmax else np.nan,
                heat_min=_optional_float_alias(row, "heat_min", "heat_power_min") if has_qmin else np.nan,
                heat_max=_optional_float_alias(row, "heat_max", "heat_power_max") if has_qmax else np.nan,
            )
        )
    return loads


def _parse_edges(model, prefix: str, block_suffix: str, kind: str, default_control: str) -> List[FluidEdge]:
    rows = list(_model_rows(model, *(f"{alias}{block_suffix}" for alias in _prefix_aliases(prefix))))
    if not rows:
        return []
    pkeys = _collect_present_keys(rows)
    has_fmin = pkeys is None or ("flow_min" in pkeys)
    has_fmax = pkeys is None or ("flow_max" in pkeys)
    has_pmin = pkeys is None or ("pressure_min" in pkeys or "p_min" in pkeys)
    has_pmax = pkeys is None or ("pressure_max" in pkeys or "p_max" in pkeys)
    has_tmin = pkeys is None or ("temperature_min" in pkeys or "temp_min" in pkeys or "t_min" in pkeys)
    has_tmax = pkeys is None or ("temperature_max" in pkeys or "temp_max" in pkeys or "t_max" in pkeys)
    has_hmin = pkeys is None or ("enthalpy_min" in pkeys or "h_min" in pkeys)
    has_hmax = pkeys is None or ("enthalpy_max" in pkeys or "h_max" in pkeys)
    has_qmin = pkeys is None or ("heat_min" in pkeys or "heat_power_min" in pkeys)
    has_qmax = pkeys is None or ("heat_max" in pkeys or "heat_power_max" in pkeys)
    pref_l = prefix.lower()
    edges = []
    for row in rows:
        i_node = _optional_int(row, "i_node")
        j_node = _optional_int(row, "j_node")
        if i_node is None or j_node is None:
            continue
        idx_v = _int(row, "idx")
        edges.append(
            FluidEdge(
                idx=idx_v,
                name=_text(row, "name", f"{pref_l}_{kind}_{idx_v}"),
                i_node=i_node,
                j_node=j_node,
                kind=kind,
                control_type=normalize_control_type(_text(row, "control_type", default_control), default_control),
                conductance=_float(row, "conductance", 1.0),
                flow_set=_float(row, "flow_set", 0.0),
                ratio=_float(row, "ratio", 1.0),
                pressure_gain=_float(row, "pressure_gain", _float(row, "gain", 0.0)),
                heat_loss=_float(row, "heat_loss", 0.0),
                run_stat=_int(row, "run_stat", 1),
                flow_min=_optional_float_alias(row, "flow_min") if has_fmin else np.nan,
                flow_max=_optional_float_alias(row, "flow_max") if has_fmax else np.nan,
                pressure_min=_optional_float_alias(row, "pressure_min", "p_min") if has_pmin else np.nan,
                pressure_max=_optional_float_alias(row, "pressure_max", "p_max") if has_pmax else np.nan,
                temperature_min=_optional_float_alias(row, "temperature_min", "temp_min", "t_min") if has_tmin else np.nan,
                temperature_max=_optional_float_alias(row, "temperature_max", "temp_max", "t_max") if has_tmax else np.nan,
                enthalpy_min=_optional_float_alias(row, "enthalpy_min", "h_min") if has_hmin else np.nan,
                enthalpy_max=_optional_float_alias(row, "enthalpy_max", "h_max") if has_hmax else np.nan,
                heat_min=_optional_float_alias(row, "heat_min", "heat_power_min") if has_qmin else np.nan,
                heat_max=_optional_float_alias(row, "heat_max", "heat_power_max") if has_qmax else np.nan,
            )
        )
    return edges


def _parse_heat_exchangers(model) -> List[HeatExchanger]:
    exchangers = []
    for row in getattr(model, "HeatExchanger", ()) or ():
        exchangers.append(
            HeatExchanger(
                idx=_int(row, "idx"),
                name=_text(row, "name", f"heat_exchanger_{_int(row, 'idx')}"),
                i_node=_optional_int(row, "i_node"),
                j_node=_optional_int(row, "j_node"),
                control_type=_text(row, "control_type", "EFFECTIVENESS").strip().upper(),
                primary_flow=_float(row, "primary_flow", _float(row, "i_flow", 0.0)),
                secondary_flow=_float(row, "secondary_flow", _float(row, "j_flow", 0.0)),
                heat_set=_float(row, "heat_set", 0.0),
                effectiveness=_float(row, "effectiveness", 1.0),
                heat_loss=_float(row, "heat_loss", 0.0),
                run_stat=_int(row, "run_stat", 1),
                primary_supply_node=_optional_int(row, "primary_supply_node"),
                primary_return_node=_optional_int(row, "primary_return_node"),
                secondary_return_node=_optional_int(row, "secondary_return_node"),
                secondary_supply_node=_optional_int(row, "secondary_supply_node"),
                flow_min=_optional_float_alias(row, "flow_min"),
                flow_max=_optional_float_alias(row, "flow_max"),
                heat_min=_optional_float_alias(row, "heat_min", "heat_power_min"),
                heat_max=_optional_float_alias(row, "heat_max", "heat_power_max"),
                temperature_min=_optional_float_alias(row, "temperature_min", "temp_min", "t_min"),
                temperature_max=_optional_float_alias(row, "temperature_max", "temp_max", "t_max"),
            )
        )
    return exchangers


def _validate_heat_ports(
    sources: Sequence[FluidSource],
    loads: Sequence[FluidLoad],
    exchangers: Sequence[HeatExchanger],
) -> bool:
    any_explicit = False

    def register(name: str, implicit_ports, explicit_ports) -> None:
        nonlocal any_explicit
        any_implicit = any(value is not None for value in implicit_ports)
        all_implicit = all(value is not None for value in implicit_ports)
        any_explicit_port = any(value is not None for value in explicit_ports)
        all_explicit = all(value is not None for value in explicit_ports)
        valid_implicit = all_implicit and not any_explicit_port
        valid_explicit = all_explicit and not any_implicit
        if valid_implicit == valid_explicit:
            raise ValueError(
                f"{name} must define exactly one complete heat-port layout: "
                "node/i_node+j_node for implicit return, or explicit supply/return ports"
            )
        any_explicit = any_explicit or valid_explicit

    for item in sources:
        if int(item.run_stat) == 1:
            register(item.name, (item.node,), (item.supply_node, item.return_node))
    for item in loads:
        if int(item.run_stat) == 1:
            register(item.name, (item.node,), (item.supply_node, item.return_node))
    for item in exchangers:
        if int(item.run_stat) == 1:
            register(
                f"{item.name} primary side",
                (item.i_node,),
                (item.primary_supply_node, item.primary_return_node),
            )
            register(
                f"{item.name} secondary side",
                (item.j_node,),
                (item.secondary_return_node, item.secondary_supply_node),
            )
    return any_explicit


def build_fluid_network_from_model(
    model,
    *,
    prefix: str,
    potential_power: int,
    thermal: bool = False,
    steam: bool = False,
    controller_suffix: Optional[str] = None,
    source: Optional[Path] = None,
) -> FluidNetwork:
    is_liquid = bool(thermal or prefix == "Water")
    controller_suffix = controller_suffix or ("Pump" if is_liquid else "Compressor")
    sources = _parse_sources(model, prefix, thermal)
    storages = _parse_storages(model, prefix, thermal)
    loads = _parse_loads(model, prefix)
    heat_exchangers = _parse_heat_exchangers(model) if thermal else []
    network = FluidNetwork(
        prefix=prefix,
        potential_power=int(potential_power),
        thermal=bool(thermal),
        steam=bool(steam),
        medium=_medium_from_model(model, prefix, thermal, steam),
        nodes=_parse_nodes(model, prefix, thermal),
        sources=sources,
        storages=storages,
        loads=loads,
        pipes=_parse_edges(model, prefix, "Pipe", "pipe", PASSIVE_CONTROL),
        valves=_parse_edges(model, prefix, "Valve", "valve", PASSIVE_CONTROL),
        controllers=_parse_edges(
            model,
            prefix,
            controller_suffix,
            "pump" if is_liquid else ("pressure_reducer" if steam else "compressor"),
            GAIN_CONTROL if is_liquid else RATIO_CONTROL,
        ),
        heat_exchangers=heat_exchangers,
        explicit_return=(
            _validate_heat_ports([*sources, *storages], loads, heat_exchangers)
            if thermal
            else False
        ),
        source=source,
    )
    return network.prepare()


def load_fluid_network_from_e_file(
    file_name,
    *,
    prefix: str,
    potential_power: int,
    thermal: bool = False,
    steam: bool = False,
    controller_suffix: Optional[str] = None,
) -> FluidNetwork:
    path = resolve_project_file(file_name).resolve()
    raw_rows = _read_efile_rows(path)
    effective_rows, _propagated = propagate_composite_run_states(raw_rows)
    model = efile_factory_from_rows(effective_rows)
    return build_fluid_network_from_model(
        model,
        prefix=prefix,
        potential_power=potential_power,
        thermal=thermal,
        steam=steam,
        controller_suffix=controller_suffix,
        source=path,
    )


def iter_device_names(network: FluidNetwork) -> Iterable[str]:
    yield from network.node_name.tolist()
    yield from network.edge_name.tolist()
    yield from network.source_name.tolist()
    yield from network.load_name.tolist()
