"""Primary frequency response calculation for power deficit disturbances."""

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class SystemFrequencyModel:
    f_nom_hz: float = 50.0
    s_base_mw: float = 10.0
    inertia_s: float = 4.0
    damping_mw_per_hz: float = 0.0


@dataclass(frozen=True)
class DieselGovernor:
    reserve_mw: float
    droop_mw_per_hz: float
    time_constant_s: float
    ramp_mw_per_s: float
    deadband_hz: float = 0.03
    name: str = ""


@dataclass(frozen=True)
class GridFormingStorage:
    discharge_limit_mw: float
    charge_limit_mw: float
    droop_mw_per_hz: float
    inertia_mw_s_per_hz: float = 0.0
    response_time_s: float = 0.1
    energy_mwh: float = 1.0
    initial_soc: float = 0.5
    min_soc: float = 0.1
    max_soc: float = 0.9
    deadband_hz: float = 0.01
    name: str = ""


@dataclass(frozen=True)
class Disturbance:
    start_s: float
    deficit_mw: float
    end_s: float | None = None


@dataclass(frozen=True)
class FrequencyResponseResult:
    time_s: list[float]
    frequency_hz: list[float]
    delta_frequency_hz: list[float]
    diesel_power_mw: list[float]
    storage_power_mw: list[float]
    storage_soc: list[float]
    power_deficit_mw: list[float]
    diesel_unit_names: list[str] = field(default_factory=list)
    diesel_units_power_mw: list[list[float]] = field(default_factory=list)
    storage_unit_names: list[str] = field(default_factory=list)
    storage_units_power_mw: list[list[float]] = field(default_factory=list)
    storage_units_soc: list[list[float]] = field(default_factory=list)

    @property
    def nadir_hz(self) -> float:
        finite_vals = [v for v in self.frequency_hz if math.isfinite(v)]
        if finite_vals:
            return min(finite_vals)
        return float("nan") if self.frequency_hz else float("nan")

    @property
    def nadir_time_s(self) -> float:
        if not self.frequency_hz or not self.time_s:
            return float("nan")
        best_idx = -1
        best_val = math.inf
        for i, v in enumerate(self.frequency_hz):
            if math.isfinite(v) and v < best_val:
                best_val = v
                best_idx = i
        if best_idx < 0:
            return float("nan")
        return self.time_s[best_idx]

    @property
    def final_frequency_hz(self) -> float:
        return self.frequency_hz[-1]

    @property
    def final_delta_frequency_hz(self) -> float:
        return self.delta_frequency_hz[-1]

    @property
    def max_diesel_power_mw(self) -> float:
        return max(self.diesel_power_mw)

    @property
    def max_storage_power_mw(self) -> float:
        return max(self.storage_power_mw)


def simulate_primary_frequency_response(
    *,
    system: SystemFrequencyModel,
    disturbance: Disturbance,
    duration_s: float,
    dt_s: float,
    diesel: DieselGovernor | None = None,
    storage: GridFormingStorage | None = None,
    diesels: list[DieselGovernor] | None = None,
    storages: list[GridFormingStorage] | None = None,
) -> FrequencyResponseResult:
    """Simulate primary frequency response after a power deficit disturbance."""

    diesel_units, storage_units = _normalize_units(diesel, storage, diesels, storages)
    _validate_inputs(system, diesel_units, storage_units, disturbance, duration_s, dt_s)
    steps = 0 if duration_s <= 0.0 else max(1, int(math.ceil(duration_s / dt_s - 1.0e-12)))
    n_points = steps + 1
    f_nom = system.f_nom_hz
    f_hz = f_nom
    damping = system.damping_mw_per_hz
    m_sys = 2.0 * system.inertia_s * system.s_base_mw / f_nom
    dist_start = disturbance.start_s
    dist_end = disturbance.end_s
    dist_deficit = disturbance.deficit_mw

    n_diesel = len(diesel_units)
    n_storage = len(storage_units)
    diesel_powers = [0.0] * n_diesel
    storage_powers = [0.0] * n_storage
    storage_socs = [unit.initial_soc for unit in storage_units]
    diesel_names = _unit_names(diesel_units, "diesel")
    storage_names = _unit_names(storage_units, "bess")

    time_s: list[float] = [0.0] * n_points
    frequency_hz: list[float] = [0.0] * n_points
    delta_frequency_hz: list[float] = [0.0] * n_points
    diesel_power_mw: list[float] = [0.0] * n_points
    storage_power_mw: list[float] = [0.0] * n_points
    storage_soc_values: list[float] = [0.0] * n_points
    power_deficit_mw: list[float] = [0.0] * n_points
    diesel_units_power_mw: list[list[float]] = [[0.0] * n_points for _ in range(n_diesel)]
    storage_units_power_mw: list[list[float]] = [[0.0] * n_points for _ in range(n_storage)]
    storage_units_soc: list[list[float]] = [[0.0] * n_points for _ in range(n_storage)]

    total_storage_energy = sum(unit.energy_mwh for unit in storage_units)
    inv_total_storage_energy = (1.0 / total_storage_energy) if total_storage_energy > 0.0 else 0.0

    diesel_total = 0.0
    storage_total = 0.0
    weighted_storage_soc = (
        sum(soc * unit.energy_mwh for soc, unit in zip(storage_socs, storage_units)) * inv_total_storage_energy
        if n_storage
        else 0.0
    )

    t_s = 0.0
    for idx in range(n_points):
        t_rec = round(t_s, 12)
        if t_rec < dist_start or (dist_end is not None and t_rec >= dist_end):
            deficit = 0.0
        else:
            deficit = dist_deficit

        delta_f = f_hz - f_nom
        time_s[idx] = t_rec
        frequency_hz[idx] = f_hz
        delta_frequency_hz[idx] = delta_f
        diesel_power_mw[idx] = diesel_total
        storage_power_mw[idx] = storage_total
        storage_soc_values[idx] = weighted_storage_soc
        power_deficit_mw[idx] = deficit

        for u_idx in range(n_diesel):
            diesel_units_power_mw[u_idx][idx] = diesel_powers[u_idx]
        for u_idx in range(n_storage):
            storage_units_power_mw[u_idx][idx] = storage_powers[u_idx]
            storage_units_soc[u_idx][idx] = storage_socs[u_idx]

        if idx == steps:
            break

        dt_step = min(dt_s, duration_s - t_s) if (idx == steps - 1 and duration_s > t_s) else dt_s
        if dt_step <= 0.0:
            dt_step = dt_s
        dt_h_step = dt_step / 3600.0
        abs_df = -delta_f if delta_f < 0.0 else delta_f

        new_diesel_total = 0.0
        for u_idx, unit in enumerate(diesel_units):
            deadband = unit.deadband_hz
            if abs_df <= deadband:
                eff_df = 0.0
            elif delta_f > 0.0:
                eff_df = delta_f - deadband
            else:
                eff_df = delta_f + deadband
            ref = -unit.droop_mw_per_hz * eff_df
            if ref < 0.0:
                ref = 0.0
            elif ref > unit.reserve_mw:
                ref = unit.reserve_mw
            cur_p = diesel_powers[u_idx]
            # 钳位一阶滞后比例系数 <= 1.0，防止 dt_step > tau 时显式欧拉过冲发散
            alpha_d = 1.0 if dt_step >= unit.time_constant_s else (dt_step / unit.time_constant_s)
            step_p = (ref - cur_p) * alpha_d
            max_step = unit.ramp_mw_per_s * dt_step
            if step_p < -max_step:
                step_p = -max_step
            elif step_p > max_step:
                step_p = max_step
            new_p = cur_p + step_p
            if new_p < 0.0:
                new_p = 0.0
            elif new_p > unit.reserve_mw:
                new_p = unit.reserve_mw
            diesel_powers[u_idx] = new_p
            new_diesel_total += new_p
        diesel_total = new_diesel_total

        # 构网储能虚拟惯量与摇摆方程隐式联立求解：
        # M_sys * dfdt = diesel_total + sum_i P_i(dfdt) - deficit - damping * delta_f
        # 因每台储能 P_i(dfdt) 为分段线性非增函数，该方程存在全局唯一根，彻底消除显式滞后特征根 |lambda|>=1 发散。
        st_params = []
        base_num = diesel_total - deficit - damping * delta_f
        m_lin = m_sys
        for u_idx, unit in enumerate(storage_units):
            deadband = unit.deadband_hz
            if abs_df <= deadband:
                eff_df = 0.0
            elif delta_f > 0.0:
                eff_df = delta_f - deadband
            else:
                eff_df = delta_f + deadband
            alpha = 1.0 if dt_step >= unit.response_time_s else (dt_step / unit.response_time_s)
            cur_p = storage_powers[u_idx]
            soc = storage_socs[u_idx]
            p_base_i = cur_p + (-unit.droop_mw_per_hz * eff_df - cur_p) * alpha
            slope_i = alpha * unit.inertia_mw_s_per_hz
            max_dis = max(0.0, (soc - unit.min_soc) * unit.energy_mwh / dt_h_step)
            max_chg = max(0.0, (unit.max_soc - soc) * unit.energy_mwh / dt_h_step)
            p_hi = min(unit.discharge_limit_mw, max_dis)
            p_lo = max(-unit.charge_limit_mw, -max_chg)
            if p_lo > p_hi:
                p_lo = p_hi = 0.0
            st_params.append((u_idx, unit, p_base_i, slope_i, p_lo, p_hi))
            base_num += p_base_i
            m_lin += slope_i

        # 构网储能虚拟惯量与摇摆方程隐式联立精确解析求解（O(N log N) 分段断点扫描）：
        # 求解 g(x) = m_sys * x - (base_c + sum_i clip(p_base_i - slope_i * x, p_lo_i, p_hi_i)) = 0
        # 因 m_sys > 0 且每项 -clip(...) 连续非减，g(x) 严格单调递增且存在全局唯一精确根，彻底杜绝多机 Active-Set 2-周期震荡。
        base_c = diesel_total - deficit - damping * delta_f
        if n_storage == 0:
            dfdt_cur = base_c / m_sys
        else:
            # 从 x = -inf 开始：所有 slope_i > 0 的储能均处于上饱和 p_hi_i，slope_i == 0 的储能恒为 clip(p_base_i, p_lo_i, p_hi_i)
            num_cur = base_c
            den_cur = m_sys
            events: list[tuple[float, float, float]] = []
            for _u_idx, _unit, p_base_i, slope_i, p_lo, p_hi in st_params:
                if slope_i <= 0.0:
                    p_const = p_lo if p_base_i < p_lo else (p_hi if p_base_i > p_hi else p_base_i)
                    num_cur += p_const
                elif p_hi <= p_lo:
                    num_cur += p_lo
                else:
                    num_cur += p_hi
                    x_hi = (p_base_i - p_hi) / slope_i
                    x_lo = (p_base_i - p_lo) / slope_i
                    # 跨过 x_hi：退出上饱和 (num += p_base_i - p_hi, den += slope_i)
                    events.append((x_hi, p_base_i - p_hi, slope_i))
                    # 跨过 x_lo：进入下饱和 (num += p_lo - p_base_i, den -= slope_i)
                    events.append((x_lo, p_lo - p_base_i, -slope_i))
            if not events:
                dfdt_cur = num_cur / den_cur
            else:
                events.sort(key=lambda item: item[0])
                dfdt_cur = None
                n_ev = len(events)
                ev_i = 0
                while ev_i < n_ev:
                    x_bp = events[ev_i][0]
                    # 检查根是否位于当前断点左侧（含端点）：den_cur * x_bp >= num_cur
                    if den_cur * x_bp >= num_cur:
                        dfdt_cur = num_cur / den_cur
                        break
                    # 合并同一坐标 x_bp 处的全部重合断点事件
                    while ev_i < n_ev and events[ev_i][0] == x_bp:
                        num_cur += events[ev_i][1]
                        den_cur += events[ev_i][2]
                        ev_i += 1
                if dfdt_cur is None:
                    dfdt_cur = num_cur / den_cur

        new_storage_total = 0.0
        weighted_soc_num = 0.0
        for u_idx, unit, p_base_i, slope_i, p_lo, p_hi in st_params:
            p = p_base_i - slope_i * dfdt_cur
            if p < p_lo:
                p = p_lo
            elif p > p_hi:
                p = p_hi
            storage_powers[u_idx] = p
            soc = storage_socs[u_idx] - p * (dt_h_step / unit.energy_mwh)
            if soc < unit.min_soc:
                soc = unit.min_soc
            elif soc > unit.max_soc:
                soc = unit.max_soc
            storage_socs[u_idx] = soc
            new_storage_total += p
            weighted_soc_num += soc * unit.energy_mwh
        storage_total = new_storage_total
        weighted_storage_soc = weighted_soc_num * inv_total_storage_energy

        power_balance = diesel_total + storage_total - deficit - damping * delta_f
        current_dfdt = power_balance / m_sys
        f_hz = max(0.0, f_hz + current_dfdt * dt_step)
        t_s += dt_step

    return FrequencyResponseResult(
        time_s=time_s,
        frequency_hz=frequency_hz,
        delta_frequency_hz=delta_frequency_hz,
        diesel_power_mw=diesel_power_mw,
        storage_power_mw=storage_power_mw,
        storage_soc=storage_soc_values,
        power_deficit_mw=power_deficit_mw,
        diesel_unit_names=diesel_names,
        diesel_units_power_mw=diesel_units_power_mw,
        storage_unit_names=storage_names,
        storage_units_power_mw=storage_units_power_mw,
        storage_units_soc=storage_units_soc,
    )


def _disturbance_power(disturbance: Disturbance, t_s: float) -> float:
    if t_s < disturbance.start_s:
        return 0.0
    if disturbance.end_s is not None and t_s >= disturbance.end_s:
        return 0.0
    return disturbance.deficit_mw


def _require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_inputs(
    system: SystemFrequencyModel,
    diesels: list[DieselGovernor],
    storages: list[GridFormingStorage],
    disturbance: Disturbance,
    duration_s: float,
    dt_s: float,
) -> None:
    _require_finite(dt_s, "dt_s")
    _require_finite(duration_s, "duration_s")
    _require_finite(system.f_nom_hz, "system.f_nom_hz")
    _require_finite(system.s_base_mw, "system.s_base_mw")
    _require_finite(system.inertia_s, "system.inertia_s")
    _require_finite(system.damping_mw_per_hz, "system.damping_mw_per_hz")
    _require_finite(disturbance.start_s, "disturbance.start_s")
    _require_finite(disturbance.deficit_mw, "disturbance.deficit_mw")
    if disturbance.end_s is not None:
        _require_finite(disturbance.end_s, "disturbance.end_s")
    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    if duration_s < 0.0:
        raise ValueError("duration_s must be non-negative")
    if system.f_nom_hz <= 0.0:
        raise ValueError("system.f_nom_hz must be positive")
    if system.s_base_mw <= 0.0:
        raise ValueError("system.s_base_mw must be positive")
    if system.inertia_s <= 0.0:
        raise ValueError("system.inertia_s must be positive")
    if system.damping_mw_per_hz < 0.0:
        raise ValueError("system.damping_mw_per_hz must be non-negative")
    for idx, diesel in enumerate(diesels, start=1):
        prefix = f"diesels[{idx}]"
        _require_finite(diesel.reserve_mw, f"{prefix}.reserve_mw")
        _require_finite(diesel.droop_mw_per_hz, f"{prefix}.droop_mw_per_hz")
        _require_finite(diesel.time_constant_s, f"{prefix}.time_constant_s")
        _require_finite(diesel.ramp_mw_per_s, f"{prefix}.ramp_mw_per_s")
        _require_finite(diesel.deadband_hz, f"{prefix}.deadband_hz")
        if diesel.reserve_mw < 0.0:
            raise ValueError(f"{prefix}.reserve_mw must be non-negative")
        if diesel.droop_mw_per_hz < 0.0:
            raise ValueError(f"{prefix}.droop_mw_per_hz must be non-negative")
        if diesel.time_constant_s <= 0.0:
            raise ValueError(f"{prefix}.time_constant_s must be positive")
        if diesel.ramp_mw_per_s < 0.0:
            raise ValueError(f"{prefix}.ramp_mw_per_s must be non-negative")
        if diesel.deadband_hz < 0.0:
            raise ValueError(f"{prefix}.deadband_hz must be non-negative")
    for idx, storage in enumerate(storages, start=1):
        prefix = f"storages[{idx}]"
        _require_finite(storage.discharge_limit_mw, f"{prefix}.discharge_limit_mw")
        _require_finite(storage.charge_limit_mw, f"{prefix}.charge_limit_mw")
        _require_finite(storage.droop_mw_per_hz, f"{prefix}.droop_mw_per_hz")
        _require_finite(storage.inertia_mw_s_per_hz, f"{prefix}.inertia_mw_s_per_hz")
        _require_finite(storage.response_time_s, f"{prefix}.response_time_s")
        _require_finite(storage.energy_mwh, f"{prefix}.energy_mwh")
        _require_finite(storage.min_soc, f"{prefix}.min_soc")
        _require_finite(storage.initial_soc, f"{prefix}.initial_soc")
        _require_finite(storage.max_soc, f"{prefix}.max_soc")
        _require_finite(storage.deadband_hz, f"{prefix}.deadband_hz")
        if storage.discharge_limit_mw < 0.0:
            raise ValueError(f"{prefix}.discharge_limit_mw must be non-negative")
        if storage.charge_limit_mw < 0.0:
            raise ValueError(f"{prefix}.charge_limit_mw must be non-negative")
        if storage.droop_mw_per_hz < 0.0:
            raise ValueError(f"{prefix}.droop_mw_per_hz must be non-negative")
        if storage.inertia_mw_s_per_hz < 0.0:
            raise ValueError(f"{prefix}.inertia_mw_s_per_hz must be non-negative")
        if storage.response_time_s <= 0.0:
            raise ValueError(f"{prefix}.response_time_s must be positive")
        if storage.energy_mwh <= 0.0:
            raise ValueError(f"{prefix}.energy_mwh must be positive")
        if not 0.0 <= storage.min_soc <= storage.initial_soc <= storage.max_soc <= 1.0:
            raise ValueError(f"{prefix} SOC values must satisfy 0 <= min_soc <= initial_soc <= max_soc <= 1")
        if storage.deadband_hz < 0.0:
            raise ValueError(f"{prefix}.deadband_hz must be non-negative")
    if disturbance.start_s < 0.0:
        raise ValueError("disturbance.start_s must be non-negative")
    if disturbance.end_s is not None and disturbance.end_s < disturbance.start_s:
        raise ValueError("disturbance.end_s must be greater than or equal to start_s")


def _normalize_units(
    diesel: DieselGovernor | None,
    storage: GridFormingStorage | None,
    diesels: list[DieselGovernor] | None,
    storages: list[GridFormingStorage] | None,
) -> tuple[list[DieselGovernor], list[GridFormingStorage]]:
    if diesel is not None and diesels is not None:
        raise ValueError("Use either diesel or diesels, not both")
    if storage is not None and storages is not None:
        raise ValueError("Use either storage or storages, not both")
    diesel_units = list(diesels) if diesels is not None else ([diesel] if diesel is not None else [])
    storage_units = list(storages) if storages is not None else ([storage] if storage is not None else [])
    return diesel_units, storage_units


def _unit_names(units: list[DieselGovernor] | list[GridFormingStorage], prefix: str) -> list[str]:
    names: list[str] = []
    used: set[str] = set()
    counts: dict[str, int] = {}
    for idx, unit in enumerate(units, start=1):
        stripped_name = unit.name.strip() if unit.name else ""
        base_name = stripped_name or f"{prefix}_{idx}"
        count = counts.get(base_name, 0) + 1
        cand = base_name if count == 1 else f"{base_name}_{count}"
        while cand in used:
            count += 1
            cand = f"{base_name}_{count}"
        counts[base_name] = count
        used.add(cand)
        names.append(cand)
    return names


def _weighted_storage_soc(socs: list[float], storages: list[GridFormingStorage]) -> float:
    if not socs:
        return 0.0
    total_energy = sum(storage.energy_mwh for storage in storages)
    if total_energy <= 0.0:
        return 0.0
    return sum(soc * storage.energy_mwh for soc, storage in zip(socs, storages)) / total_energy


def _apply_storage_energy_limits(
    power_mw: float,
    soc: float,
    storage: GridFormingStorage,
    dt_s: float,
) -> float:
    dt_h = dt_s / 3600.0
    if power_mw > 0.0:
        max_discharge_mw = max(0.0, (soc - storage.min_soc) * storage.energy_mwh / dt_h)
        return min(power_mw, max_discharge_mw)
    if power_mw < 0.0:
        max_charge_mw = max(0.0, (storage.max_soc - soc) * storage.energy_mwh / dt_h)
        return max(power_mw, -max_charge_mw)
    return power_mw


def _apply_deadband(delta_f_hz: float, deadband_hz: float) -> float:
    if abs(delta_f_hz) <= deadband_hz:
        return 0.0
    if delta_f_hz > 0.0:
        return delta_f_hz - deadband_hz
    return delta_f_hz + deadband_hz


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
