"""Primary frequency response calculation for power deficit disturbances."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import chain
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
class _EventSample:
    time_s: float
    frequency_hz: float
    diesel_power_mw: float
    storage_power_mw: float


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

    # Keep off-grid extrema without changing the regular time series.
    _event_samples: tuple[_EventSample, ...] = field(default=(), repr=False)

    def _nadir(self) -> tuple[float, float]:
        samples = zip(self.frequency_hz, self.time_s)
        events = ((e.frequency_hz, e.time_s) for e in self._event_samples)
        return min(
            ((f, t) for f, t in chain(samples, events) if math.isfinite(f)),
            default=(math.nan, math.nan),
        )

    @property
    def nadir_hz(self) -> float:
        return self._nadir()[0]

    @property
    def nadir_time_s(self) -> float:
        return self._nadir()[1]

    @property
    def final_frequency_hz(self) -> float:
        return self.frequency_hz[-1]

    @property
    def final_delta_frequency_hz(self) -> float:
        return self.delta_frequency_hz[-1]

    @property
    def max_diesel_power_mw(self) -> float:
        return max(chain(self.diesel_power_mw, (e.diesel_power_mw for e in self._event_samples)))

    @property
    def max_storage_power_mw(self) -> float:
        return max(chain(self.storage_power_mw, (e.storage_power_mw for e in self._event_samples)))


def _sample_times(duration_s: float, dt_s: float) -> list[float]:
    """Build the requested grid without accumulating drift or rounding away short steps."""
    steps = math.ceil(duration_s / dt_s)
    times = []
    for i in range(steps):
        t = i * dt_s
        # Snap binary rounding noise such as 3 * 0.1 to a decimal event boundary.
        rounded = round(t, 12)
        if abs(t - rounded) <= math.ulp(t):
            t = rounded
        if t >= duration_s:
            break
        times.append(t)
    times.append(duration_s)
    return times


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
    include_event_points: bool = False,
) -> FrequencyResponseResult:
    """Integrate at disturbance boundaries and report extrema over all integration points.

    The default series follows the requested grid. Set include_event_points to
    include off-grid start/end times in the returned series as well.
    """

    diesel_units, storage_units = _normalize_units(diesel, storage, diesels, storages)
    _validate_inputs(system, diesel_units, storage_units, disturbance, duration_s, dt_s)
    time_s = _sample_times(duration_s, dt_s)
    integration_times = time_s
    if disturbance.deficit_mw and disturbance.start_s != disturbance.end_s:
        for event in (disturbance.start_s, disturbance.end_s):
            if event is None or not 0.0 < event < duration_s:
                continue
            pos = bisect_left(integration_times, event)
            if integration_times[pos] != event:
                if integration_times is time_s:
                    integration_times = time_s.copy()
                integration_times.insert(pos, event)
    if include_event_points:
        time_s = integration_times
    n_points = len(time_s)
    event_samples = []
    f_nom = system.f_nom_hz
    f_hz = f_nom
    damping = system.damping_mw_per_hz
    m_sys = 2.0 * system.inertia_s * system.s_base_mw / f_nom

    n_diesel = len(diesel_units)
    n_storage = len(storage_units)
    diesel_powers = [0.0] * n_diesel
    storage_powers = [0.0] * n_storage
    storage_socs = [unit.initial_soc for unit in storage_units]
    diesel_names = _unit_names(diesel_units, "diesel")
    storage_names = _unit_names(storage_units, "bess")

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

    idx = 0
    for step, t_s in enumerate(integration_times):
        deficit = _disturbance_power(disturbance, t_s)
        delta_f = f_hz - f_nom
        if t_s == time_s[idx]:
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
            idx += 1
        else:
            event_samples.append(_EventSample(t_s, f_hz, diesel_total, storage_total))

        if step == len(integration_times) - 1:
            break
        dt_step = integration_times[step + 1] - t_s
        dt_h_step = dt_step / 3600.0
        abs_df = -delta_f if delta_f < 0.0 else delta_f

        # 全隐式向后欧拉分段线性联立求解（无条件 A-稳定）：
        # 令 x = df/dt，隐式下一步频差 df_next(x) = delta_f + dt_step * x。
        # 摇摆方程：g(x) = (m_sys + damping * dt_step) * x + damping * delta_f + deficit
        #                 - sum_j P_diesel_j(x) - sum_i P_storage_i(x) = 0。
        # 因每台柴发与构网储能功率函数关于 x 均为连续非增分段线性函数，故 g(x) 严格单调递增
        # （斜率 >= m_sys + damping * dt_step > 0）且存在全局唯一精确根，彻底消除大步长/高下垂数值振荡。
        diesel_params = []
        for u_idx, unit in enumerate(diesel_units):
            cur_p = diesel_powers[u_idx]
            # 与隐式摇摆方程一致的向后欧拉一阶惯性系数 dt / (T + dt)，杜绝 dt >= T 时退化为无惯性纯阶跃
            alpha_d = dt_step / (unit.time_constant_s + dt_step) if unit.time_constant_s > 0.0 else 1.0
            max_step = unit.ramp_mw_per_s * dt_step
            p_lo_d = max(0.0, cur_p - max_step)
            p_hi_d = min(unit.reserve_mw, cur_p + max_step)
            if p_lo_d > p_hi_d:
                p_lo_d = p_hi_d = min(max(cur_p, 0.0), unit.reserve_mw)
            diesel_params.append((u_idx, unit, cur_p, alpha_d, p_lo_d, p_hi_d))

        st_params = []
        for u_idx, unit in enumerate(storage_units):
            alpha = dt_step / (unit.response_time_s + dt_step) if unit.response_time_s > 0.0 else 1.0
            cur_p = storage_powers[u_idx]
            soc = storage_socs[u_idx]
            max_dis = max(0.0, (soc - unit.min_soc) * unit.energy_mwh / dt_h_step)
            max_chg = max(0.0, (unit.max_soc - soc) * unit.energy_mwh / dt_h_step)
            p_hi = min(unit.discharge_limit_mw, max_dis)
            p_lo = max(-unit.charge_limit_mw, -max_chg)
            if p_lo > p_hi:
                p_lo = p_hi = 0.0
            st_params.append((u_idx, unit, cur_p, alpha, p_lo, p_hi))

        def _eval_diesel_p(x_val: float, cur_p: float, alpha_d: float, p_lo_d: float, p_hi_d: float, unit) -> float:
            df_n = delta_f + dt_step * x_val
            db = unit.deadband_hz
            if df_n > db:
                eff_df = df_n - db
            elif df_n < -db:
                eff_df = df_n + db
            else:
                eff_df = 0.0
            ref = -unit.droop_mw_per_hz * eff_df
            if ref < 0.0:
                ref = 0.0
            elif ref > unit.reserve_mw:
                ref = unit.reserve_mw
            new_p = cur_p + (ref - cur_p) * alpha_d
            if new_p < p_lo_d:
                return p_lo_d
            if new_p > p_hi_d:
                return p_hi_d
            return new_p

        def _eval_storage_p(x_val: float, cur_p: float, alpha: float, p_lo: float, p_hi: float, unit) -> float:
            df_n = delta_f + dt_step * x_val
            db = unit.deadband_hz
            if df_n > db:
                eff_df = df_n - db
            elif df_n < -db:
                eff_df = df_n + db
            else:
                eff_df = 0.0
            p_raw = cur_p + (-unit.droop_mw_per_hz * eff_df - unit.inertia_mw_s_per_hz * x_val - cur_p) * alpha
            if p_raw < p_lo:
                return p_lo
            if p_raw > p_hi:
                return p_hi
            return p_raw

        def _eval_swing_g(x_val: float) -> float:
            total_gen = 0.0
            for _u_idx, unit, cur_p, alpha_d, p_lo_d, p_hi_d in diesel_params:
                total_gen += _eval_diesel_p(x_val, cur_p, alpha_d, p_lo_d, p_hi_d, unit)
            for _u_idx, unit, cur_p, alpha, p_lo, p_hi in st_params:
                total_gen += _eval_storage_p(x_val, cur_p, alpha, p_lo, p_hi, unit)
            return (m_sys + damping * dt_step) * x_val + damping * delta_f + deficit - total_gen

        # 收集全部可能的精确分段线性折点（死区、饱和、限幅边界）
        breakpoints: list[float] = [0.0]
        for _u_idx, unit, cur_p, alpha_d, p_lo_d, p_hi_d in diesel_params:
            db = unit.deadband_hz
            breakpoints.append((db - delta_f) / dt_step)
            breakpoints.append((-db - delta_f) / dt_step)
            if unit.droop_mw_per_hz > 0.0:
                breakpoints.append((-db - unit.reserve_mw / unit.droop_mw_per_hz - delta_f) / dt_step)
                if alpha_d > 0.0:
                    for bnd in (p_lo_d, p_hi_d):
                        ref_t = cur_p + (bnd - cur_p) / alpha_d
                        if 0.0 < ref_t < unit.reserve_mw:
                            breakpoints.append((-db - ref_t / unit.droop_mw_per_hz - delta_f) / dt_step)
        for _u_idx, unit, cur_p, alpha, p_lo, p_hi in st_params:
            db = unit.deadband_hz
            breakpoints.append((db - delta_f) / dt_step)
            breakpoints.append((-db - delta_f) / dt_step)
            if alpha > 0.0:
                # 3 个死区线性段各自解 p_raw(x) = p_lo / p_hi
                for sign_db, k_eff in ((0.0, 0.0), (1.0, unit.droop_mw_per_hz), (-1.0, unit.droop_mw_per_hz)):
                    slope_s = alpha * (unit.inertia_mw_s_per_hz + k_eff * dt_step)
                    if slope_s > 0.0:
                        c_s = (1.0 - alpha) * cur_p - alpha * k_eff * (delta_f - sign_db * db)
                        breakpoints.append((c_s - p_lo) / slope_s)
                        breakpoints.append((c_s - p_hi) / slope_s)

        # 先滤除非有限折点再排序去重，杜绝极小步长溢出产生的 -inf 排入首位污染 _eval_swing_g
        finite_bp = [bp for bp in breakpoints if math.isfinite(bp)]
        if not finite_bp:
            finite_bp = [0.0]
        finite_bp.sort()
        uniq_bp = [finite_bp[0]]
        for bp in finite_bp[1:]:
            if bp - uniq_bp[-1] > 1e-13:
                uniq_bp.append(bp)

        g_first = _eval_swing_g(uniq_bp[0])
        g_last = _eval_swing_g(uniq_bp[-1])
        if g_first >= 0.0:
            # 根位于最左折点左侧（该半直线无其他折点，g 严格线性）
            x_left = uniq_bp[0] - max(1.0, abs(g_first) / (m_sys + damping * dt_step) * 2.0)
            g_left = _eval_swing_g(x_left)
            denom = g_first - g_left
            dfdt_cur = uniq_bp[0] if abs(denom) <= 1e-15 else (x_left - g_left * (uniq_bp[0] - x_left) / denom)
        elif g_last <= 0.0:
            # 根位于最右折点右侧（该半直线无其他折点，g 严格线性）
            x_right = uniq_bp[-1] + max(1.0, abs(g_last) / (m_sys + damping * dt_step) * 2.0)
            g_right = _eval_swing_g(x_right)
            denom = g_right - g_last
            dfdt_cur = uniq_bp[-1] if abs(denom) <= 1e-15 else (uniq_bp[-1] - g_last * (x_right - uniq_bp[-1]) / denom)
        else:
            # 二分定位唯一相邻折点区间 [x_lo_i, x_hi_i] 满足 g(x_lo_i) <= 0 <= g(x_hi_i)，区间内一步线性插值即得精确根
            lo_i = 0
            hi_i = len(uniq_bp) - 1
            g_lo = g_first
            g_hi = g_last
            while hi_i - lo_i > 1:
                mid_i = (lo_i + hi_i) // 2
                g_mid = _eval_swing_g(uniq_bp[mid_i])
                if g_mid <= 0.0:
                    lo_i = mid_i
                    g_lo = g_mid
                else:
                    hi_i = mid_i
                    g_hi = g_mid
            x_l = uniq_bp[lo_i]
            x_r = uniq_bp[hi_i]
            denom = g_hi - g_lo
            dfdt_cur = x_l if abs(denom) <= 1e-15 else (x_l - g_lo * (x_r - x_l) / denom)

        new_diesel_total = 0.0
        for u_idx, unit, cur_p, alpha_d, p_lo_d, p_hi_d in diesel_params:
            new_p = _eval_diesel_p(dfdt_cur, cur_p, alpha_d, p_lo_d, p_hi_d, unit)
            diesel_powers[u_idx] = new_p
            new_diesel_total += new_p
        diesel_total = new_diesel_total

        new_storage_total = 0.0
        weighted_soc_num = 0.0
        for u_idx, unit, cur_p, alpha, p_lo, p_hi in st_params:
            p = _eval_storage_p(dfdt_cur, cur_p, alpha, p_lo, p_hi, unit)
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

        current_dfdt = dfdt_cur
        f_hz = max(0.0, f_hz + current_dfdt * dt_step)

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
        _event_samples=tuple(event_samples),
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
