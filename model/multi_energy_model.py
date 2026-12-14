"""Shared E-file facade for electric, heat, gas, hydrogen, and steam systems."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

from efile_read import _read_efile_rows, efile_factory_from_rows
from model.gas_model import build_gas_network_from_model
from model.heat_model import build_heat_network_from_model
from model.hydro_model import build_hydro_network_from_model
from model.steam_model import build_steam_network_from_model
from model.water_model import build_water_network_from_model
from model.effective_state import propagate_composite_run_states


FLUID_SYSTEM_PREFIXES = ("Heat", "Gas", "Hydro", "Steam", "Water")
FLUID_SYSTEM_TABLE_PREFIXES = ("Heat", "Gas", "Hydro", "H2", "Hydrogen", "Steam", "Water")
_FLUID_PREFIX_ALIASES = {
    "Heat": ("Heat",),
    "Gas": ("Gas",),
    "Hydro": ("Hydro", "H2", "Hydrogen"),
    "Steam": ("Steam",),
    "Water": ("Water",),
}
FLUID_SYSTEM_KEYS = tuple(prefix.lower() for prefix in FLUID_SYSTEM_PREFIXES)
HYDROGEN_ELECTRIC_CONTROL_TYPES = frozenset(("P", "FLOW"))
GAS_ELECTRIC_CONTROL_TYPES = frozenset(("P", "FLOW"))
STEAM_ELECTRIC_CONTROL_TYPES = frozenset(("P", "FLOW"))
WATER_ELECTRIC_CONTROL_TYPES = frozenset(("P", "FLOW"))
ELECTRIC_HEAT_CONTROL_TYPES = frozenset(("P", "T_OUT"))
GAS_HEAT_CONTROL_TYPES = frozenset(("FLOW", "T_OUT"))

_NETWORK_BUILDERS = {
    "heat": build_heat_network_from_model,
    "gas": build_gas_network_from_model,
    "hydro": build_hydro_network_from_model,
    "steam": build_steam_network_from_model,
    "water": build_water_network_from_model,
}
_DOMAIN_ALIASES = {
    "ace": "ac",
    "ac": "ac",
    "dce": "dc",
    "dc": "dc",
    "heat": "heat",
    "gas": "gas",
    "hydro": "hydro",
    "h2": "hydro",
    "hydrogen": "hydro",
    "steam": "steam",
    "water": "water",
}
_COUPLING_TABLE_RE = re.compile(
    r"^(AcE|DcE|Heat|Gas|Hydro|H2|Hydrogen|Steam|Water)2"
    r"(AcE|DcE|Heat|Gas|Hydro|H2|Hydrogen|Steam|Water)(?:\d+)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnergyTerminal:
    domain: str
    device_type: str
    device_idx: int
    reference_field: str


@dataclass(frozen=True)
class EnergyCoupling:
    table_name: str
    idx: int
    name: str
    run_stat: int
    t1: EnergyTerminal
    t2: EnergyTerminal
    efficiency: float = 1.0
    e2h_coeff: Optional[float] = None
    h2e_coeff: Optional[float] = None
    e2g_coeff: Optional[float] = None
    g2e_coeff: Optional[float] = None
    e2s_coeff: Optional[float] = None
    s2e_coeff: Optional[float] = None
    e2w_coeff: Optional[float] = None
    w2e_coeff: Optional[float] = None
    g2h_coeff: Optional[float] = None
    energy_factor: Optional[float] = None
    control_type: str = "MONITOR"
    active: bool = True

    @property
    def supports_energy_balance(self) -> bool:
        def _pos_finite(v: Optional[float]) -> bool:
            return v is not None and bool(math.isfinite(float(v))) and float(v) > 0.0

        if self.is_electric_heat_control:
            return _pos_finite(self.e2h_coeff)
        if self.is_hydrogen_electric_control:
            return _pos_finite(self.hydrogen_electric_coeff)
        if self.is_gas_electric_control:
            return _pos_finite(self.gas_electric_coeff)
        if self.is_steam_electric_control:
            return _pos_finite(self.steam_electric_coeff)
        if self.is_water_electric_control:
            return _pos_finite(self.water_electric_coeff)
        if self.is_gas_heat_control:
            return _pos_finite(self.g2h_coeff)
        return _pos_finite(self.energy_factor)

    def _effective_domains(self) -> Tuple[Optional[str], Optional[str]]:
        """优先依据实际端点域 t1.domain / t2.domain 推导耦合方向，缺失时回退表名正则解析。"""
        d1 = _normalize_domain(getattr(self.t1, "domain", "")) if self.t1 is not None else None
        d2 = _normalize_domain(getattr(self.t2, "domain", "")) if self.t2 is not None else None
        if d1 and d2:
            return d1, d2
        match = _COUPLING_TABLE_RE.match(self.table_name)
        if match is None:
            return d1, d2
        return d1 or _normalize_domain(match.group(1)), d2 or _normalize_domain(match.group(2))

    @property
    def hydrogen_electric_direction(self) -> Optional[str]:
        source_domain, target_domain = self._effective_domains()
        if source_domain in {"ac", "dc"} and target_domain == "hydro":
            return "E2H"
        if source_domain == "hydro" and target_domain in {"ac", "dc"}:
            return "H2E"
        return None

    @property
    def is_hydrogen_electric_control(self) -> bool:
        return (
            self.hydrogen_electric_direction is not None
            and self.control_type in HYDROGEN_ELECTRIC_CONTROL_TYPES
        )

    @property
    def gas_electric_direction(self) -> Optional[str]:
        source_domain, target_domain = self._effective_domains()
        if source_domain in {"ac", "dc"} and target_domain == "gas":
            return "E2G"
        if source_domain == "gas" and target_domain in {"ac", "dc"}:
            return "G2E"
        return None

    @property
    def is_gas_electric_control(self) -> bool:
        return (
            self.gas_electric_direction is not None
            and self.control_type in GAS_ELECTRIC_CONTROL_TYPES
        )

    @property
    def steam_electric_direction(self) -> Optional[str]:
        source_domain, target_domain = self._effective_domains()
        if source_domain in {"ac", "dc"} and target_domain == "steam":
            return "E2S"
        if source_domain == "steam" and target_domain in {"ac", "dc"}:
            return "S2E"
        return None

    @property
    def is_steam_electric_control(self) -> bool:
        return (
            self.steam_electric_direction is not None
            and self.control_type in STEAM_ELECTRIC_CONTROL_TYPES
        )

    @property
    def water_electric_direction(self) -> Optional[str]:
        source_domain, target_domain = self._effective_domains()
        if source_domain in {"ac", "dc"} and target_domain == "water":
            return "E2W"
        if source_domain == "water" and target_domain in {"ac", "dc"}:
            return "W2E"
        return None

    @property
    def is_water_electric_control(self) -> bool:
        return (
            self.water_electric_direction is not None
            and self.control_type in WATER_ELECTRIC_CONTROL_TYPES
        )

    @property
    def electric_heat_direction(self) -> Optional[str]:
        source_domain, target_domain = self._effective_domains()
        if source_domain in {"ac", "dc"} and target_domain == "heat":
            return "E2HEAT"
        return None

    @property
    def is_electric_heat_control(self) -> bool:
        return (
            self.electric_heat_direction is not None
            and self.control_type in ELECTRIC_HEAT_CONTROL_TYPES
        )

    @property
    def gas_heat_direction(self) -> Optional[str]:
        source_domain, target_domain = self._effective_domains()
        return "G2HEAT" if source_domain == "gas" and target_domain == "heat" else None

    @property
    def is_gas_heat_control(self) -> bool:
        return (
            self.gas_heat_direction is not None
            and self.control_type in GAS_HEAT_CONTROL_TYPES
        )

    @property
    def hydrogen_electric_coeff(self) -> Optional[float]:
        if self.hydrogen_electric_direction == "E2H":
            return self.e2h_coeff
        if self.hydrogen_electric_direction == "H2E":
            return self.h2e_coeff
        return None

    @property
    def gas_electric_coeff(self) -> Optional[float]:
        if self.gas_electric_direction == "E2G":
            return self.e2g_coeff
        if self.gas_electric_direction == "G2E":
            return self.g2e_coeff
        return None

    @property
    def steam_electric_coeff(self) -> Optional[float]:
        if self.steam_electric_direction == "E2S":
            return self.e2s_coeff
        if self.steam_electric_direction == "S2E":
            return self.s2e_coeff
        return None

    @property
    def water_electric_coeff(self) -> Optional[float]:
        if self.water_electric_direction == "E2W":
            return self.e2w_coeff
        if self.water_electric_direction == "W2E":
            return self.w2e_coeff
        return None

    @property
    def electric_terminal(self) -> Optional[EnergyTerminal]:
        for terminal in (self.t1, self.t2):
            if terminal.domain in {"ac", "dc"}:
                return terminal
        return None

    @property
    def hydro_terminal(self) -> Optional[EnergyTerminal]:
        for terminal in (self.t1, self.t2):
            if terminal.domain == "hydro":
                return terminal
        return None

    @property
    def gas_terminal(self) -> Optional[EnergyTerminal]:
        for terminal in (self.t1, self.t2):
            if terminal.domain == "gas":
                return terminal
        return None

    @property
    def steam_terminal(self) -> Optional[EnergyTerminal]:
        for terminal in (self.t1, self.t2):
            if terminal.domain == "steam":
                return terminal
        return None

    @property
    def heat_terminal(self) -> Optional[EnergyTerminal]:
        for terminal in (self.t1, self.t2):
            if terminal.domain == "heat":
                return terminal
        return None

    @property
    def water_terminal(self) -> Optional[EnergyTerminal]:
        for terminal in (self.t1, self.t2):
            if terminal.domain == "water":
                return terminal
        return None

    @property
    def controlled_terminal(self) -> Optional[EnergyTerminal]:
        if self.is_electric_heat_control:
            return self.electric_terminal if self.control_type == "P" else self.heat_terminal
        if self.is_gas_heat_control:
            return self.gas_terminal if self.control_type == "FLOW" else self.heat_terminal
        if self.is_hydrogen_electric_control:
            fluid_terminal = self.hydro_terminal
        elif self.is_gas_electric_control:
            fluid_terminal = self.gas_terminal
        elif self.is_steam_electric_control:
            fluid_terminal = self.steam_terminal
        elif self.is_water_electric_control:
            fluid_terminal = self.water_terminal
        else:
            return None
        return self.electric_terminal if self.control_type == "P" else fluid_terminal

    @property
    def dependent_terminal(self) -> Optional[EnergyTerminal]:
        if self.is_electric_heat_control:
            return self.heat_terminal if self.control_type == "P" else self.electric_terminal
        if self.is_gas_heat_control:
            return self.heat_terminal if self.control_type == "FLOW" else self.gas_terminal
        if self.is_hydrogen_electric_control:
            fluid_terminal = self.hydro_terminal
        elif self.is_gas_electric_control:
            fluid_terminal = self.gas_terminal
        elif self.is_steam_electric_control:
            fluid_terminal = self.steam_terminal
        elif self.is_water_electric_control:
            fluid_terminal = self.water_terminal
        else:
            return None
        return fluid_terminal if self.control_type == "P" else self.electric_terminal


@dataclass
class MultiEnergyContext:
    source: Optional[Path] = None
    model: Optional[object] = None
    fluid_networks: Dict[str, object] = field(default_factory=dict)
    couplings: List[EnergyCoupling] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def total_fluid_nodes(self) -> int:
        return sum(len(network.nodes) for network in self.fluid_networks.values())

    @property
    def active_couplings(self) -> List[EnergyCoupling]:
        return [coupling for coupling in self.couplings if coupling.active]


def _text(row, name: str, default: str = "") -> str:
    value = getattr(row, name, default)
    return str(default if value in (None, "") else value)


_MISSING_CELL_TOKENS = frozenset({"", "-", "--", "n/a", "na", "none", "null", "nan"})


def _is_missing_cell(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_CELL_TOKENS
    return False


def _float(row, names: Sequence[str], default: Optional[float]) -> Optional[float]:
    for name in names:
        value = getattr(row, name, None)
        if not _is_missing_cell(value):
            return float(value)
    return default


def _int(row, name: str, default: int = 0) -> int:
    value = getattr(row, name, default)
    if _is_missing_cell(value):
        return int(default)
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        num = float(value)
        if not math.isfinite(num):
            return int(default)
        return int(num)


def _normalize_domain(token: str) -> Optional[str]:
    return _DOMAIN_ALIASES.get(str(token).lower())


def normalize_energy_coupling_control_type(value: str) -> str:
    token = str(value or "MONITOR").strip().upper().replace("-", "_")
    aliases = {
        "POWER": "P",
        "P_SET": "P",
        "CONST_P": "P",
        "GAS_FLOW": "FLOW",
        "H2_FLOW": "FLOW",
        "FLOW_SET": "FLOW",
        "CONST_FLOW": "FLOW",
        "OUTLET_TEMPERATURE": "T_OUT",
        "T_OUT_SET": "T_OUT",
        "CONST_T_OUT": "T_OUT",
        "TEMPERATURE": "T_OUT",
        "NONE": "MONITOR",
    }
    return aliases.get(token, token)


def hydrogen_electric_dependent_value(
    coupling: EnergyCoupling,
    controlled_value: float,
    p_base_kw: float,
) -> float:
    """Convert the active endpoint setpoint into the dependent endpoint value.

    Electric endpoint values use per-unit power, fluid endpoint values use Nm3/h.
    Electrolyzers use ``e2h_coeff`` in Nm3/kWh; fuel cells use
    ``h2e_coeff`` in kWh/Nm3.
    """
    if not coupling.is_hydrogen_electric_control:
        raise ValueError(f"{coupling.table_name}:{coupling.name} is not P/FLOW controlled")
    coefficient = coupling.hydrogen_electric_coeff
    power_base = float(p_base_kw)
    value = float(controlled_value)
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2h_coeff" if coupling.hydrogen_electric_direction == "E2H" else "h2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if not math.isfinite(power_base) or power_base <= 0.0:
        raise ValueError("electric power base must be positive")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{coupling.table_name}:{coupling.name} setpoint must be non-negative")

    if coupling.control_type == "P":
        power_kw = value * power_base
        return (
            power_kw * coefficient
            if coupling.hydrogen_electric_direction == "E2H"
            else power_kw / coefficient
        )

    return (
        value / coefficient / power_base
        if coupling.hydrogen_electric_direction == "E2H"
        else value * coefficient / power_base
    )


def hydrogen_electric_balance_residual(
    coupling: EnergyCoupling,
    electric_power_pu: float,
    hydro_flow: float,
    p_base_kw: float,
) -> float:
    """Return the dimensional conversion mismatch for an electric/H2 device."""
    power_kw = float(electric_power_pu) * float(p_base_kw)
    flow = float(hydro_flow)
    coefficient = coupling.hydrogen_electric_coeff
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2h_coeff" if coupling.hydrogen_electric_direction == "E2H" else "h2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if coupling.hydrogen_electric_direction == "E2H":
        return flow - power_kw * coefficient
    if coupling.hydrogen_electric_direction == "H2E":
        return power_kw - flow * coefficient
    raise ValueError(f"{coupling.table_name}:{coupling.name} is not an electric/H2 coupling")


def gas_electric_dependent_value(
    coupling: EnergyCoupling,
    controlled_value: float,
    p_base_kw: float,
) -> float:
    """Convert a P/FLOW gas-electric setpoint into its dependent endpoint."""
    if not coupling.is_gas_electric_control:
        raise ValueError(f"{coupling.table_name}:{coupling.name} is not P/FLOW controlled")
    coefficient = coupling.gas_electric_coeff
    power_base = float(p_base_kw)
    value = float(controlled_value)
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2g_coeff" if coupling.gas_electric_direction == "E2G" else "g2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if not math.isfinite(power_base) or power_base <= 0.0:
        raise ValueError("electric power base must be positive")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{coupling.table_name}:{coupling.name} setpoint must be non-negative")

    if coupling.control_type == "P":
        power_kw = value * power_base
        return (
            power_kw * coefficient
            if coupling.gas_electric_direction == "E2G"
            else power_kw / coefficient
        )
    return (
        value / coefficient / power_base
        if coupling.gas_electric_direction == "E2G"
        else value * coefficient / power_base
    )


def gas_electric_balance_residual(
    coupling: EnergyCoupling,
    electric_power_pu: float,
    gas_flow: float,
    p_base_kw: float,
) -> float:
    """Return gas/electric conversion mismatch in flow or kW units."""
    power_kw = float(electric_power_pu) * float(p_base_kw)
    flow = float(gas_flow)
    coefficient = coupling.gas_electric_coeff
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2g_coeff" if coupling.gas_electric_direction == "E2G" else "g2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if coupling.gas_electric_direction == "E2G":
        return flow - power_kw * coefficient
    if coupling.gas_electric_direction == "G2E":
        return power_kw - flow * coefficient
    raise ValueError(f"{coupling.table_name}:{coupling.name} is not an electric/gas coupling")


def water_electric_dependent_value(
    coupling: EnergyCoupling,
    controlled_value: float,
    p_base_kw: float,
) -> float:
    """将电-水泵站（E2W）或水力发电（W2E）的受控端设定值换算为从属端数值。

    电侧使用标幺有功功率，水侧使用体积/质量流量；``e2w_coeff`` 表示单位电功率
    驱动供水流量（(kg/s)/kW 或 m3/(h·kW)），``w2e_coeff`` 表示单位水流量发电功率。
    """
    if not coupling.is_water_electric_control:
        raise ValueError(f"{coupling.table_name}:{coupling.name} is not P/FLOW controlled")
    coefficient = coupling.water_electric_coeff
    power_base = float(p_base_kw)
    value = float(controlled_value)
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2w_coeff" if coupling.water_electric_direction == "E2W" else "w2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if not math.isfinite(power_base) or power_base <= 0.0:
        raise ValueError("electric power base must be positive")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{coupling.table_name}:{coupling.name} setpoint must be non-negative")

    if coupling.control_type == "P":
        power_kw = value * power_base
        return (
            power_kw * coefficient
            if coupling.water_electric_direction == "E2W"
            else power_kw / coefficient
        )
    return (
        value / coefficient / power_base
        if coupling.water_electric_direction == "E2W"
        else value * coefficient / power_base
    )


def water_electric_balance_residual(
    coupling: EnergyCoupling,
    electric_power_pu: float,
    water_flow: float,
    p_base_kw: float,
) -> float:
    """返回电-水耦合设备的流量或电功率平衡残差。"""
    power_kw = float(electric_power_pu) * float(p_base_kw)
    flow = float(water_flow)
    coefficient = coupling.water_electric_coeff
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2w_coeff" if coupling.water_electric_direction == "E2W" else "w2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if coupling.water_electric_direction == "E2W":
        return flow - power_kw * coefficient
    if coupling.water_electric_direction == "W2E":
        return power_kw - flow * coefficient
    raise ValueError(f"{coupling.table_name}:{coupling.name} is not an electric/water coupling")


def steam_electric_dependent_value(
    coupling: EnergyCoupling,
    controlled_value: float,
    p_base_kw: float,
    steam_enthalpy: float,
    condensate_enthalpy: float,
) -> float:
    """Convert a steam/electric setpoint using mass flow and specific enthalpy.

    Steam flow is interpreted as t/h and enthalpy as kJ/kg. ``e2s_coeff`` and
    ``s2e_coeff`` are dimensionless conversion efficiencies.
    """
    if not coupling.is_steam_electric_control:
        raise ValueError(f"{coupling.table_name}:{coupling.name} is not P/FLOW controlled")
    coefficient = coupling.steam_electric_coeff
    power_base = float(p_base_kw)
    value = float(controlled_value)
    enthalpy_power = (
        float(steam_enthalpy) - float(condensate_enthalpy)
    ) / 3.6
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2s_coeff" if coupling.steam_electric_direction == "E2S" else "s2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if not math.isfinite(power_base) or power_base <= 0.0:
        raise ValueError("electric power base must be positive")
    if not math.isfinite(enthalpy_power) or enthalpy_power <= 0.0:
        raise ValueError(
            f"{coupling.table_name}:{coupling.name} steam enthalpy must exceed condensate enthalpy"
        )
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{coupling.table_name}:{coupling.name} setpoint must be non-negative")

    if coupling.control_type == "P":
        power_kw = value * power_base
        return (
            power_kw * coefficient / enthalpy_power
            if coupling.steam_electric_direction == "E2S"
            else power_kw / (enthalpy_power * coefficient)
        )
    return (
        value * enthalpy_power / coefficient / power_base
        if coupling.steam_electric_direction == "E2S"
        else value * enthalpy_power * coefficient / power_base
    )


def steam_electric_balance_residual(
    coupling: EnergyCoupling,
    electric_power_pu: float,
    steam_flow: float,
    steam_enthalpy: float,
    condensate_enthalpy: float,
    p_base_kw: float,
) -> float:
    """Return steam/electric conversion mismatch in kW."""
    power_kw = float(electric_power_pu) * float(p_base_kw)
    steam_kw = (
        float(steam_flow)
        * (float(steam_enthalpy) - float(condensate_enthalpy))
        / 3.6
    )
    coefficient = coupling.steam_electric_coeff
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        field = "e2s_coeff" if coupling.steam_electric_direction == "E2S" else "s2e_coeff"
        raise ValueError(f"{coupling.table_name}:{coupling.name} {field} must be positive")
    if coupling.steam_electric_direction == "E2S":
        return steam_kw - power_kw * coefficient
    if coupling.steam_electric_direction == "S2E":
        return power_kw - steam_kw * coefficient
    raise ValueError(f"{coupling.table_name}:{coupling.name} is not an electric/steam coupling")


def gas_heat_balance_residual(
    coupling: EnergyCoupling,
    gas_flow: float,
    heat_flow: float,
    supply_temperature: float,
    return_temperature: float,
    heat_capacity: float,
) -> float:
    """Return gas input minus delivered heat in kW."""
    if not coupling.is_gas_heat_control:
        raise ValueError(f"{coupling.table_name}:{coupling.name} is not gas/heat controlled")
    coefficient = coupling.g2h_coeff
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        raise ValueError(f"{coupling.table_name}:{coupling.name} g2h_coeff must be positive")
    return (
        float(gas_flow) * float(coefficient)
        - float(heat_flow)
        * float(heat_capacity)
        * (float(supply_temperature) - float(return_temperature))
    )


def electric_heat_balance_residual(
    coupling: EnergyCoupling,
    electric_power_pu: float,
    source_flow: float,
    t_out: float,
    t_return: float,
    heat_capacity: float,
    p_base_kw: float,
) -> float:
    """Return electric input minus delivered heat in kW."""
    if not coupling.is_electric_heat_control:
        raise ValueError(f"{coupling.table_name}:{coupling.name} is not an electric/heat coupling")
    coefficient = coupling.e2h_coeff
    if coefficient is None or not math.isfinite(float(coefficient)) or float(coefficient) <= 0.0:
        raise ValueError(f"{coupling.table_name}:{coupling.name} e2h_coeff must be positive")
    return (
        float(electric_power_pu) * float(p_base_kw) * float(coefficient)
        - float(source_flow)
        * float(heat_capacity)
        * (float(t_out) - float(t_return))
    )


def _domain_from_reference_field(reference_field: str, fallback: str) -> str:
    token = "".join(char for char in reference_field.lower() if char.isalnum())
    token = token.removeprefix("idx").removesuffix("t1").removesuffix("t2")
    for prefix, domain in (
        ("ace", "ac"),
        ("ac", "ac"),
        ("dce", "dc"),
        ("dc", "dc"),
        ("hydrogen", "hydro"),
        ("hydro", "hydro"),
        ("h2", "hydro"),
        ("heat", "heat"),
        ("gas", "gas"),
        ("steam", "steam"),
        ("water", "water"),
    ):
        if token.startswith(prefix):
            return domain
    return fallback


def _endpoint_device_type(domain: str, reference_field: str) -> str:
    token = "".join(char for char in reference_field.lower() if char.isalnum())
    token = token.removeprefix("idx").removesuffix("t1").removesuffix("t2")
    if domain == "ac":
        return "ACLoad" if "load" in token else "ACGenerator"
    if domain == "dc":
        return "DCLoad" if "load" in token else "DCGenerator"
    prefix = "Hydro" if domain == "hydro" else domain.capitalize()
    if domain == "heat" and "load2" in token:
        return "HeatLoad2"
    if domain == "heat" and "source2" in token:
        return "HeatSource2"
    if domain == "heat" and "storage2" in token:
        return "HeatStorage2"
    if "load" in token:
        return f"{prefix}Load"
    if "storage" in token or "tank" in token:
        return f"{prefix}Storage"
    if "pump" in token:
        return f"{prefix}Pump"
    if "compressor" in token or "comp" in token:
        return f"{prefix}Compressor"
    return f"{prefix}Source"


def _endpoint_reference_fields(row) -> Tuple[Optional[str], Optional[str]]:
    names = tuple(vars(row))
    t1_fields = [name for name in names if name.lower().startswith("idx_") and name.lower().endswith("_t1")]
    t2_fields = [name for name in names if name.lower().startswith("idx_") and name.lower().endswith("_t2")]
    if t1_fields and t2_fields:
        return t1_fields[0], t2_fields[0]
    index_fields = [
        name
        for name in names
        if name.lower().startswith("idx_") and name.lower() not in {"idx", "index"}
    ]
    return (index_fields[0], index_fields[1]) if len(index_fields) >= 2 else (None, None)


def _device_row_by_idx(model, device_type: str, device_idx: int):
    table_names = {
        "ACGenerator": ("ACGenerator", "ACUnit"),
        "ACUnit": ("ACUnit", "ACGenerator"),
        "DCGenerator": ("DCGenerator", "DCUnit"),
        "DCUnit": ("DCUnit", "DCGenerator"),
        "HeatSource": ("HeatSource", "HeatSource2"),
        "HeatSource2": ("HeatSource2", "HeatSource"),
        "HeatLoad": ("HeatLoad", "HeatLoad2"),
        "HeatLoad2": ("HeatLoad2", "HeatLoad"),
        "HeatStorage": ("HeatStorage", "HeatStorage2"),
        "HeatStorage2": ("HeatStorage2", "HeatStorage"),
        "HydroSource": ("HydroSource", "H2Source", "HydrogenSource", "HydroUnit"),
        "HydroLoad": ("HydroLoad", "H2Load", "HydrogenLoad"),
        "HydroStorage": ("HydroStorage", "H2Storage", "HydrogenStorage"),
        "HydroCompressor": ("HydroCompressor", "H2Compressor", "HydrogenCompressor"),
        "H2Compressor": ("H2Compressor", "HydroCompressor", "HydrogenCompressor"),
        "HydrogenCompressor": ("HydrogenCompressor", "HydroCompressor", "H2Compressor"),
        "GasSource": ("GasSource", "GasUnit"),
        "SteamSource": ("SteamSource", "SteamUnit"),
        "WaterSource": ("WaterSource", "WaterUnit"),
    }.get(device_type, (device_type,))
    for table_name in table_names:
        for row in getattr(model, table_name, ()) or ():
            if _int(row, "idx", -1) == int(device_idx):
                return row
    return None


def _parse_couplings(model) -> Tuple[List[EnergyCoupling], List[str]]:
    couplings: List[EnergyCoupling] = []
    warnings: List[str] = []
    for table_name, rows in vars(model).items():
        if not isinstance(rows, list):
            continue
        match = _COUPLING_TABLE_RE.match(table_name)
        if match is None:
            continue
        t1_domain = _normalize_domain(match.group(1))
        t2_domain = _normalize_domain(match.group(2))
        if t1_domain is None or t2_domain is None:
            continue
        for position, row in enumerate(rows):
            t1_field, t2_field = _endpoint_reference_fields(row)
            if t1_field is None or t2_field is None:
                warnings.append(
                    f"{table_name} row {position + 1} has no two endpoint index fields"
                )
                continue
            row_t1_domain = _domain_from_reference_field(t1_field, t1_domain)
            row_t2_domain = _domain_from_reference_field(t2_field, t2_domain)
            t1_idx = _int(row, t1_field, -1)
            t2_idx = _int(row, t2_field, -1)
            t1_type = _endpoint_device_type(row_t1_domain, t1_field)
            t2_type = _endpoint_device_type(row_t2_domain, t2_field)
            t1_row = _device_row_by_idx(model, t1_type, t1_idx)
            t2_row = _device_row_by_idx(model, t2_type, t2_idx)
            coupling_idx = _int(row, "idx", position + 1)
            coupling_name = _text(row, "name", f"{table_name}_{coupling_idx}")
            if t1_row is None:
                warnings.append(
                    f"{table_name}:{coupling_name} references missing {t1_type} idx={t1_idx}"
                )
            if t2_row is None:
                warnings.append(
                    f"{table_name}:{coupling_name} references missing {t2_type} idx={t2_idx}"
                )
            row_alive = _int(row, "run_stat", 1) == 1
            endpoints_alive = all(
                endpoint is not None and _int(endpoint, "run_stat", 1) == 1
                for endpoint in (t1_row, t2_row)
            )
            eff_t1_dom = row_t1_domain or t1_domain
            eff_t2_dom = row_t2_domain or t2_domain
            direction = None
            for fluid_domain, token in (("hydro", "H"), ("gas", "G"), ("steam", "S"), ("water", "W")):
                if eff_t1_dom in {"ac", "dc"} and eff_t2_dom == fluid_domain:
                    direction = f"E2{token}"
                    break
                if eff_t1_dom == fluid_domain and eff_t2_dom in {"ac", "dc"}:
                    direction = f"{token}2E"
                    break
            electric_heat = eff_t1_dom in {"ac", "dc"} and eff_t2_dom == "heat"
            gas_heat = eff_t1_dom == "gas" and eff_t2_dom == "heat"
            coefficient_field = {
                "E2H": "e2h_coeff",
                "H2E": "h2e_coeff",
                "E2G": "e2g_coeff",
                "G2E": "g2e_coeff",
                "E2S": "e2s_coeff",
                "S2E": "s2e_coeff",
                "E2W": "e2w_coeff",
                "W2E": "w2e_coeff",
            }.get(direction)
            if electric_heat:
                coefficient_field = "e2h_coeff"
            elif gas_heat:
                coefficient_field = "g2h_coeff"
            coefficient = (
                _float(row, (coefficient_field,), None)
                if coefficient_field is not None
                else None
            )
            default_control_type = (
                "P"
                if electric_heat and coefficient is not None
                else "FLOW"
                if gas_heat and coefficient is not None
                else
                "FLOW"
                if direction in {"E2H", "E2G", "E2S", "E2W"} and coefficient is not None
                else "P"
                if direction in {"H2E", "G2E", "S2E", "W2E"} and coefficient is not None
                else "MONITOR"
            )
            control_type = normalize_energy_coupling_control_type(
                _text(row, "control_type", default_control_type)
            )
            direct_control = (
                (direction in {"E2H", "H2E"} and control_type in HYDROGEN_ELECTRIC_CONTROL_TYPES)
                or (direction in {"E2G", "G2E"} and control_type in GAS_ELECTRIC_CONTROL_TYPES)
                or (direction in {"E2S", "S2E"} and control_type in STEAM_ELECTRIC_CONTROL_TYPES)
                or (direction in {"E2W", "W2E"} and control_type in WATER_ELECTRIC_CONTROL_TYPES)
                or (electric_heat and control_type in ELECTRIC_HEAT_CONTROL_TYPES)
                or (gas_heat and control_type in GAS_HEAT_CONTROL_TYPES)
            )
            coeff_valid = True
            if direct_control and (
                coefficient is None
                or not math.isfinite(float(coefficient))
                or float(coefficient) <= 0.0
            ):
                coeff_valid = False
                unit = (
                    "kWh/kWh"
                    if electric_heat
                    else "kWh/Nm3"
                    if direction == "G2E" or gas_heat
                    else "Nm3/kWh"
                    if direction == "E2G"
                    else "dimensionless"
                    if direction in {"E2S", "S2E"}
                    else "flow/kW"
                    if direction == "E2W"
                    else "kW/flow"
                    if direction == "W2E"
                    else "Nm3/kWh"
                    if direction == "E2H"
                    else "kWh/Nm3"
                )
                warnings.append(
                    f"{table_name}:{coupling_name} requires positive {coefficient_field} ({unit})"
                )
                coefficient = 0.0
            generic_efficiency = _float(
                row,
                ("efficiency", "eta", "conversion_efficiency"),
                1.0,
            )
            couplings.append(
                EnergyCoupling(
                    table_name=table_name,
                    idx=coupling_idx,
                    name=coupling_name,
                    run_stat=_int(row, "run_stat", 1),
                    t1=EnergyTerminal(row_t1_domain, t1_type, t1_idx, t1_field),
                    t2=EnergyTerminal(row_t2_domain, t2_type, t2_idx, t2_field),
                    efficiency=float(generic_efficiency),
                    e2h_coeff=(
                        float(coefficient)
                        if (direction == "E2H" or electric_heat) and coefficient is not None
                        else None
                    ),
                    h2e_coeff=(
                        float(coefficient)
                        if direction == "H2E" and coefficient is not None
                        else None
                    ),
                    e2g_coeff=(
                        float(coefficient)
                        if direction == "E2G" and coefficient is not None
                        else None
                    ),
                    g2e_coeff=(
                        float(coefficient)
                        if direction == "G2E" and coefficient is not None
                        else None
                    ),
                    e2s_coeff=(
                        float(coefficient)
                        if direction == "E2S" and coefficient is not None
                        else None
                    ),
                    s2e_coeff=(
                        float(coefficient)
                        if direction == "S2E" and coefficient is not None
                        else None
                    ),
                    e2w_coeff=(
                        float(coefficient)
                        if direction == "E2W" and coefficient is not None
                        else None
                    ),
                    w2e_coeff=(
                        float(coefficient)
                        if direction == "W2E" and coefficient is not None
                        else None
                    ),
                    g2h_coeff=(
                        float(coefficient)
                        if gas_heat and coefficient is not None
                        else None
                    ),
                    energy_factor=_float(
                        row,
                        ("energy_factor", "conversion_factor", "heating_value", "calorific_value"),
                        None,
                    ),
                    control_type=control_type,
                    active=bool(row_alive and endpoints_alive and coeff_valid),
                )
            )
    return couplings, warnings


def build_multi_energy_context_from_model(model, source=None) -> MultiEnergyContext:
    source_path = None if source is None else Path(source)
    networks: Dict[str, object] = {}
    warnings: List[str] = []
    for key, prefix in zip(FLUID_SYSTEM_KEYS, FLUID_SYSTEM_PREFIXES):
        prefix_aliases = _FLUID_PREFIX_ALIASES.get(prefix, (prefix,))
        if not any(getattr(model, f"{alias}Node", ()) or () for alias in prefix_aliases):
            continue
        try:
            networks[key] = _NETWORK_BUILDERS[key](model, source=source_path)
        except (RuntimeError, ValueError) as exc:
            warnings.append(f"{prefix} network is unavailable: {exc}")
    couplings, coupling_warnings = _parse_couplings(model)
    warnings.extend(coupling_warnings)
    return MultiEnergyContext(
        source=source_path,
        model=model,
        fluid_networks=networks,
        couplings=couplings,
        warnings=warnings,
    )


def build_multi_energy_context_from_rows(rows, source=None) -> MultiEnergyContext:
    source_path = None if source is None else Path(source)
    if not isinstance(rows, dict) or not rows:
        return MultiEnergyContext(source=source_path)

    def _table_has_rows(table) -> bool:
        if isinstance(table, dict):
            return bool(table.get("rows"))
        return bool(table)

    def _base_table_name(raw_name: object) -> str:
        s = str(raw_name).strip()
        if "::" in s:
            s = s.split("::", 1)[0].strip()
        return s

    fluid_node_names = frozenset(f"{alias}Node" for alias in FLUID_SYSTEM_TABLE_PREFIXES)
    # 快速检测：纯电网不含任何流体节点表（含 H2/Hydrogen 别名表及 ::Part 分段表）或多能耦合表时直接短路
    has_fluid = any(
        _table_has_rows(table) and _base_table_name(name) in fluid_node_names
        for name, table in rows.items()
    )
    has_coupling = any(
        _table_has_rows(table) and _COUPLING_TABLE_RE.match(_base_table_name(name)) is not None
        for name, table in rows.items()
    )
    if not has_fluid and not has_coupling:
        return MultiEnergyContext(source=source_path)

    effective_rows, overrides = propagate_composite_run_states(rows)
    # 若不存在跨电耦合表，仅实例化流体表与基准表，避免无谓物化庞大的 AC/DC 电表
    if not has_coupling:
        filtered_rows = {
            name: table
            for name, table in effective_rows.items()
            if _base_table_name(name) in ("Model", "PowerBase")
            or _base_table_name(name).startswith(FLUID_SYSTEM_TABLE_PREFIXES)
        }
    else:
        filtered_rows = effective_rows
    # 若存在带 "::suffix" 分段键（如 WaterNode::Part1），按基表名合并后再实例化，防止 getattr(model, "WaterNode") 丢失分段行
    if any("::" in str(k) for k in filtered_rows):
        merged_rows: Dict[str, Dict[str, Any]] = {}
        for raw_k, tbl in filtered_rows.items():
            base_k = _base_table_name(raw_k)
            if base_k not in merged_rows:
                merged_rows[base_k] = {
                    "header_list": list(tbl.get("header_list", ())),
                    "rows": list(tbl.get("rows", ())),
                    **(({"lv": tbl["lv"]}) if "lv" in tbl else {}),
                }
            else:
                ex = merged_rows[base_k]
                ex_h = ex["header_list"]
                nw_h = list(tbl.get("header_list", ()))
                nw_r = list(tbl.get("rows", ()))
                if not ex_h and nw_h:
                    ex["header_list"] = nw_h
                    ex["rows"].extend(nw_r)
                elif nw_h and ex_h != nw_h:
                    uni_h = list(ex_h)
                    seen_u = set(uni_h)
                    for c in nw_h:
                        if c not in seen_u:
                            uni_h.append(c)
                            seen_u.add(c)
                    p_old = {c: i for i, c in enumerate(ex_h)}
                    p_new = {c: i for i, c in enumerate(nw_h)}
                    ex["rows"] = [
                        [r[p_old[c]] if c in p_old and p_old[c] < len(r) else "" for c in uni_h]
                        for r in ex["rows"]
                    ] + [
                        [r[p_new[c]] if c in p_new and p_new[c] < len(r) else "" for c in uni_h]
                        for r in nw_r
                    ]
                    ex["header_list"] = uni_h
                else:
                    ex["rows"].extend(nw_r)
                if "lv" in tbl:
                    ex["lv"] = max(int(ex.get("lv", 0)), int(tbl["lv"]))
        filtered_rows = merged_rows
    context = build_multi_energy_context_from_model(
        efile_factory_from_rows(filtered_rows),
        source=source,
    )
    context.warnings.extend(
        f"{item['dev_type']}:{item['dev_name']} disabled by "
        f"{item['ancestor_type']}:{item['ancestor_name']}"
        for item in overrides
        if str(item.get("dev_type", "")).startswith(FLUID_SYSTEM_TABLE_PREFIXES)
    )
    return context


def load_multi_energy_context_from_e_file(file_name) -> MultiEnergyContext:
    return build_multi_energy_context_from_rows(
        _read_efile_rows(file_name),
        source=file_name,
    )


def attach_multi_energy_context(network, context: MultiEnergyContext):
    network.multi_energy = context
    network.fluid_networks = context.fluid_networks
    network.energy_couplings = context.couplings
    return network
