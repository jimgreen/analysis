import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from efile_read import EBook
from paths import LF_PARAMETER_DIR, PROJECT_ROOT, SE_PARAMETER_DIR, resolve_project_file


ROOT_DIR = PROJECT_ROOT
DEFAULT_LF_PARAMETER_FILE = LF_PARAMETER_DIR / "lf.para"
DEFAULT_SE_PARAMETER_FILE = SE_PARAMETER_DIR / "se.para"

DEFAULT_MAX_BAD_DATA_TOTAL_RATIO = 0.01
DEFAULT_MAX_BAD_DATA_ROUND_SHARE = 0.20
# 向后兼容别名：默认单轮等效占比（总比例 * 单轮占比 = 0.002）
DEFAULT_MAX_BAD_DATA_PER_ROUND_RATIO = DEFAULT_MAX_BAD_DATA_TOTAL_RATIO * DEFAULT_MAX_BAD_DATA_ROUND_SHARE
# 交/直流小阻抗支路归零阈值（标幺值）：交流支路 |r| 与 |x| 均小于该值、直流支路 |r| 小于该值时按零阻抗支路处理
DEFAULT_ZERO_IMPEDANCE_THRESHOLD = 5e-4

_UNSET = object()


def _validate_bad_data_ratio(value: Optional[float], default: float, name: str) -> float:
    """校验坏数据比例系数：必须为 (0, 1] 内的有限实数（拒绝布尔值）。"""
    if value is None:
        return float(default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为 (0, 1] 内的有限数，收到 {value!r}")
    fval = float(value)
    if not (math.isfinite(fval) and 0.0 < fval <= 1.0):
        raise ValueError(f"{name} 必须为 (0, 1] 内的有限数，收到 {value!r}")
    return fval


def resolve_bad_data_limits(
    measurement_count: int,
    max_remove: Optional[int] = None,
    max_remove_per_round: Optional[int] = None,
    *,
    param_max_remove: Optional[int] = None,
    param_max_remove_per_round: Optional[int] = None,
    total_ratio: Optional[float] = None,
    per_round_ratio: Optional[float] = None,
) -> Tuple[int, int]:
    """根据有效量测数与比例系数/用户覆盖参数，推导坏数据排除总上限与单轮上限。

    默认比例规则（未显式指定正整数上限时生效，无固定硬封顶、随规模线性伸缩）：
    - 总最大排除数量：``max(1, int(N * total_ratio))``（默认 ``total_ratio=0.01``，``N == 0`` 时为 ``0``）；
    - 单轮最大排除数量：``max(1, int(eff_total * per_round_ratio))``（默认 ``per_round_ratio=0.20``，即总上限的 20%）。
    显式传入 ``max_remove=0`` 表示禁止排除坏数据；传入负值表示恢复自动比例推导。
    """
    eff_total_ratio = _validate_bad_data_ratio(total_ratio, DEFAULT_MAX_BAD_DATA_TOTAL_RATIO, "total_ratio")
    eff_round_share = _validate_bad_data_ratio(per_round_ratio, DEFAULT_MAX_BAD_DATA_ROUND_SHARE, "per_round_ratio")
    n_meas = max(0, int(measurement_count))
    default_total = max(1, int(n_meas * eff_total_ratio)) if n_meas > 0 else 0

    if max_remove is not None:
        raw_total = int(max_remove)
        eff_total = 0 if raw_total == 0 else (raw_total if raw_total > 0 else default_total)
    elif param_max_remove is not None:
        raw_total = int(param_max_remove)
        eff_total = 0 if raw_total == 0 else (raw_total if raw_total > 0 else default_total)
    else:
        eff_total = default_total

    if eff_total <= 0:
        return 0, 0

    default_per_round = max(1, int(eff_total * eff_round_share))

    if max_remove_per_round is not None:
        raw_round = int(max_remove_per_round)
        eff_per_round = raw_round if raw_round > 0 else default_per_round
    elif param_max_remove_per_round is not None and int(param_max_remove_per_round) > 0:
        eff_per_round = int(param_max_remove_per_round)
    else:
        eff_per_round = default_per_round

    return eff_total, min(eff_per_round, eff_total)


def _has_explicit_cap(override: Optional[int], param_val: Optional[int], *, allow_zero: bool) -> bool:
    """只要调用方显式传入覆盖值，即以调用方语义为准（负值表示恢复自动弹性），屏蔽参数文件值。"""
    if override is not None:
        return int(override) >= 0 if allow_zero else int(override) > 0
    if param_val is not None:
        return int(param_val) >= 0 if allow_zero else int(param_val) > 0
    return False


def resolve_auto_extreme_bad_data_caps(
    measurement_count: int,
    max_remove: Optional[int] = None,
    max_remove_per_round: Optional[int] = None,
    *,
    param_max_remove: Optional[int] = None,
    param_max_remove_per_round: Optional[int] = None,
    total_ratio: Optional[float] = None,
    per_round_ratio: Optional[float] = None,
) -> Tuple[int, int]:
    """在未显式指定剔除上限的全自动模式下，为高显著性极端粗差（|r_N| >= max(15, 4*thr)）推导纯比例弹性保护上限。

    若调用者或参数文件显式指定了 ``max_remove`` 或 ``max_remove_per_round``，则严格服从显式配置不予突破。
    """
    eff_round_share = _validate_bad_data_ratio(per_round_ratio, DEFAULT_MAX_BAD_DATA_ROUND_SHARE, "per_round_ratio")
    base_total, base_round = resolve_bad_data_limits(
        measurement_count,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        param_max_remove=param_max_remove,
        param_max_remove_per_round=param_max_remove_per_round,
        total_ratio=total_ratio,
        per_round_ratio=eff_round_share,
    )
    if base_total <= 0:
        return 0, 0
    n_meas = max(0, int(measurement_count))
    explicit_total = _has_explicit_cap(max_remove, param_max_remove, allow_zero=True)
    explicit_round = _has_explicit_cap(max_remove_per_round, param_max_remove_per_round, allow_zero=False)
    ext_total = base_total if explicit_total else max(base_total, int(n_meas * 0.035))
    ext_round = (
        base_round
        if explicit_round
        else max(base_round, max(1, int(max(ext_total, int(n_meas * 0.035)) * eff_round_share)))
    )
    return ext_total, min(ext_round, ext_total)


def resolve_adaptive_bad_data_caps(
    measurement_count: int,
    max_remove: Optional[int] = None,
    max_remove_per_round: Optional[int] = None,
    *,
    param_max_remove: Optional[int] = None,
    param_max_remove_per_round: Optional[int] = None,
    total_ratio: Optional[float] = None,
    per_round_ratio: Optional[float] = None,
) -> Tuple[int, int]:
    """在未显式指定剔除上限的全自动模式下，为经鲁棒 MAD 检出的高置信度粗差推导自适应弹性配额上限。

    常规基线严格服从 ``resolve_bad_data_limits`` 的纯比例设定，高置信度坏数据风暴按有效量测规模平滑上浮
    且不设固定硬封顶；显式配置 ``max_remove`` 或 ``max_remove_per_round`` 始终优先不予突破。
    """
    base_total, base_round = resolve_bad_data_limits(
        measurement_count,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        param_max_remove=param_max_remove,
        param_max_remove_per_round=param_max_remove_per_round,
        total_ratio=total_ratio,
        per_round_ratio=per_round_ratio,
    )
    if base_total <= 0:
        return 0, 0
    n_meas = max(0, int(measurement_count))
    explicit_total = _has_explicit_cap(max_remove, param_max_remove, allow_zero=True)
    explicit_round = _has_explicit_cap(max_remove_per_round, param_max_remove_per_round, allow_zero=False)
    if explicit_total:
        adapt_total = base_total
    elif n_meas <= 4000:
        adapt_total = max(base_total, max(3, int(math.ceil(n_meas * 0.12))))
    else:
        adapt_total = max(base_total, max(500, int(math.ceil(n_meas * 0.22))))
    if explicit_round:
        adapt_round = base_round
    elif n_meas <= 3300:
        adapt_round = max(base_round, max(2, int(math.ceil(n_meas * 0.015))))
    else:
        adapt_round = max(base_round, max(50, int(math.ceil(n_meas * 0.04))))
    return adapt_total, min(adapt_round, adapt_total)


def resolve_severe_bad_data_burst_caps(
    measurement_count: int,
    max_remove: Optional[int] = None,
    max_remove_per_round: Optional[int] = None,
    *,
    param_max_remove: Optional[int] = None,
    param_max_remove_per_round: Optional[int] = None,
    total_ratio: Optional[float] = None,
    per_round_ratio: Optional[float] = None,
) -> Tuple[int, int]:
    """当鲁棒 MAD 检出超高置信度残余大粗差时，平滑覆盖至 24%/5% 突发清扫配额（无固定硬封顶）。

    显式配置 ``max_remove`` 或 ``max_remove_per_round`` 时严格服从用户设置不予突破。
    """
    adapt_total, adapt_round = resolve_adaptive_bad_data_caps(
        measurement_count,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        param_max_remove=param_max_remove,
        param_max_remove_per_round=param_max_remove_per_round,
        total_ratio=total_ratio,
        per_round_ratio=per_round_ratio,
    )
    if adapt_total <= 0:
        return 0, 0
    n_meas = max(0, int(measurement_count))
    explicit_total = _has_explicit_cap(max_remove, param_max_remove, allow_zero=True)
    explicit_round = _has_explicit_cap(max_remove_per_round, param_max_remove_per_round, allow_zero=False)
    burst_total = adapt_total if explicit_total else max(adapt_total, max(4, int(math.ceil(n_meas * 0.24))))
    burst_round = adapt_round if explicit_round else max(adapt_round, max(8, int(math.ceil(n_meas * 0.05))))
    return burst_total, min(burst_round, burst_total)


def resolve_effective_pseudo_cap(
    param_max: int,
    state_count: int,
    *,
    explicit_override: bool = False,
) -> int:
    """推导自动可观测性修复的靶向伪量测上限：显式覆盖或 0 禁用严格保留，默认小常数随状态维数自适应扩容。"""
    raw = max(0, int(param_max))
    if raw == 0 or explicit_override:
        return raw
    n_st = max(0, int(state_count))
    if n_st <= raw:
        return raw
    return max(raw, int(math.ceil(n_st * 1.5)))


def _to_bool(value: Any) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean parameter value: {value}")


def _strip_paired_quotes(text: str) -> str:
    s = str(text).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def _load_key_value_block(path: Path, block_name: str) -> Dict[str, str]:
    data = EBook(path).to_dict()
    if block_name not in data:
        raise RuntimeError(f"{path} does not contain a <{block_name}> block")
    values = {}
    for row in data[block_name]["data"]:
        values[_strip_paired_quotes(str(row["name"]))] = _strip_paired_quotes(str(row["value"]))
    return values


def _require(values: Dict[str, str], key: str) -> str:
    if key not in values:
        raise RuntimeError(f"Missing required algorithm parameter: {key}")
    return values[key]


def _override_value(current, value):
    return current if value is None else value


def _to_non_bool_float(value, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 不允许传入布尔值 {value!r}")
    return float(value)


def _to_non_bool_int(value, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 不允许传入布尔值 {value!r}")
    return int(value)


@dataclass(frozen=True)
class PowerFlowParameters:
    tol: float
    max_iter: int
    min_voltage: float
    divergence_threshold: float
    zero_impedance_threshold: float = DEFAULT_ZERO_IMPEDANCE_THRESHOLD

    def __post_init__(self) -> None:
        if not (isinstance(self.tol, (int, float)) and not isinstance(self.tol, bool) and math.isfinite(self.tol) and self.tol > 0.0):
            raise ValueError(f"PowerFlowParameters.tol 必须为有限正数，收到 {self.tol!r}")
        if not (isinstance(self.max_iter, int) and not isinstance(self.max_iter, bool) and self.max_iter >= 1):
            raise ValueError(f"PowerFlowParameters.max_iter 必须为 >= 1 的整数，收到 {self.max_iter!r}")
        if not (
            isinstance(self.min_voltage, (int, float))
            and not isinstance(self.min_voltage, bool)
            and math.isfinite(self.min_voltage)
            and self.min_voltage > 0.0
        ):
            raise ValueError(f"PowerFlowParameters.min_voltage 必须为有限正数，收到 {self.min_voltage!r}")
        if not (
            isinstance(self.divergence_threshold, (int, float))
            and not isinstance(self.divergence_threshold, bool)
            and math.isfinite(self.divergence_threshold)
            and self.divergence_threshold > 0.0
        ):
            raise ValueError(
                f"PowerFlowParameters.divergence_threshold 必须为有限正数，收到 {self.divergence_threshold!r}"
            )
        if not (
            isinstance(self.zero_impedance_threshold, (int, float))
            and not isinstance(self.zero_impedance_threshold, bool)
            and math.isfinite(self.zero_impedance_threshold)
            and self.zero_impedance_threshold >= 0.0
        ):
            raise ValueError(
                f"PowerFlowParameters.zero_impedance_threshold 必须为有限非负数，收到 {self.zero_impedance_threshold!r}"
            )

    def with_overrides(
        self,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        min_voltage: Optional[float] = None,
        divergence_threshold: Optional[float] = None,
        zero_impedance_threshold: Optional[float] = None,
    ) -> "PowerFlowParameters":
        return replace(
            self,
            tol=_to_non_bool_float(_override_value(self.tol, tol), "PowerFlowParameters.tol"),
            max_iter=_to_non_bool_int(_override_value(self.max_iter, max_iter), "PowerFlowParameters.max_iter"),
            min_voltage=_to_non_bool_float(_override_value(self.min_voltage, min_voltage), "PowerFlowParameters.min_voltage"),
            divergence_threshold=_to_non_bool_float(
                _override_value(self.divergence_threshold, divergence_threshold),
                "PowerFlowParameters.divergence_threshold",
            ),
            zero_impedance_threshold=_to_non_bool_float(
                _override_value(self.zero_impedance_threshold, zero_impedance_threshold),
                "PowerFlowParameters.zero_impedance_threshold",
            ),
        )


@dataclass(frozen=True)
class StateEstimationParameters:
    tol: float
    max_iter: int
    diff_step: float
    flat_start: bool
    bad_threshold: float
    max_remove: Optional[int]
    targeted_pseudo_measurement_max: int
    targeted_pseudo_measurement_redundancy_ratio: float
    targeted_pseudo_measurement_step: int
    voltage_floor: float
    min_current_voltage: float
    power_flow_tol: float
    power_flow_max_iter: int
    power_flow_min_voltage: float
    pseudo_measurement_weight_v: float = 0.1
    pseudo_measurement_weight_pq: float = 0.01
    voltage_min: float = 0.1
    voltage_max: float = 1.9
    angle_min_deg: float = -270.0
    angle_max_deg: float = 270.0
    max_remove_per_round: Optional[int] = None
    max_remove_ratio: float = DEFAULT_MAX_BAD_DATA_TOTAL_RATIO
    max_remove_per_round_ratio: float = DEFAULT_MAX_BAD_DATA_ROUND_SHARE
    # 量测预过滤配置：所有上下限与容差均作为可配置输入参数，不在求解流程中写死
    enable_measurement_prefilter: bool = True
    enable_device_limit_prefilter: bool = True
    prefilter_device_limit_factor: Optional[float] = 2.0
    prefilter_dead_island_zero_tol: float = 1e-3
    prefilter_voltage_min_pu: Optional[float] = 0.1
    prefilter_voltage_max_pu: Optional[float] = 1.9
    prefilter_power_min_pu: Optional[float] = -1e4
    prefilter_power_max_pu: Optional[float] = 1e4
    prefilter_ac_current_min_pu: Optional[float] = 0.0
    prefilter_dc_current_min_pu: Optional[float] = -1e4
    prefilter_current_max_pu: Optional[float] = 1e4
    prefilter_pressure_min: Optional[float] = 0.0
    prefilter_pressure_max: Optional[float] = 1e4
    prefilter_flow_min: Optional[float] = -1e6
    prefilter_flow_max: Optional[float] = 1e6
    prefilter_temperature_min: Optional[float] = -50.0
    prefilter_temperature_max: Optional[float] = 1000.0
    prefilter_enthalpy_min: Optional[float] = 0.0
    prefilter_enthalpy_max: Optional[float] = 6000.0
    prefilter_heat_min: Optional[float] = -1e7
    prefilter_heat_max: Optional[float] = 1e7
    # 跨测点轻量物理一致性预过滤（可配置增强开关，默认关闭以兼容合法区间内坏表交由 BDR 统计的既有契约）
    enable_cross_measurement_prefilter: bool = False
    prefilter_voltage_conflict_pu: Optional[float] = 0.35
    prefilter_dc_pvi_rel_tol: Optional[float] = 0.60
    prefilter_dc_pvi_abs_tol: Optional[float] = 0.25
    prefilter_heat_ts_tr_margin: Optional[float] = 5.0
    prefilter_coupling_conflict_ratio: Optional[float] = 4.0
    zero_impedance_threshold: float = DEFAULT_ZERO_IMPEDANCE_THRESHOLD
    _explicit_pseudo_max: bool = False

    def __post_init__(self) -> None:
        for name in (
            "tol",
            "diff_step",
            "bad_threshold",
            "voltage_floor",
            "min_current_voltage",
            "power_flow_tol",
            "power_flow_min_voltage",
            "pseudo_measurement_weight_v",
            "pseudo_measurement_weight_pq",
        ):
            val = getattr(self, name)
            if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0):
                raise ValueError(f"StateEstimationParameters.{name} 必须为有限正数，收到 {val!r}")
        for name in ("max_iter", "targeted_pseudo_measurement_step", "power_flow_max_iter"):
            val = getattr(self, name)
            if not (isinstance(val, int) and not isinstance(val, bool) and val >= 1):
                raise ValueError(f"StateEstimationParameters.{name} 必须为 >= 1 的整数，收到 {val!r}")
        if self.max_remove is not None and not (
            isinstance(self.max_remove, int) and not isinstance(self.max_remove, bool) and self.max_remove >= 0
        ):
            raise ValueError(
                f"StateEstimationParameters.max_remove 必须为 None 或非负整数，收到 {self.max_remove!r}"
            )
        if self.max_remove_per_round is not None and not (
            isinstance(self.max_remove_per_round, int)
            and not isinstance(self.max_remove_per_round, bool)
            and self.max_remove_per_round >= 1
        ):
            raise ValueError(
                f"StateEstimationParameters.max_remove_per_round 必须为 None 或 >= 1 的整数，收到 {self.max_remove_per_round!r}"
            )
        for name in ("max_remove_ratio", "max_remove_per_round_ratio"):
            _validate_bad_data_ratio(getattr(self, name), DEFAULT_MAX_BAD_DATA_TOTAL_RATIO, f"StateEstimationParameters.{name}")
        if not (
            isinstance(self.targeted_pseudo_measurement_max, int)
            and not isinstance(self.targeted_pseudo_measurement_max, bool)
            and self.targeted_pseudo_measurement_max >= 0
        ):
            raise ValueError(
                f"StateEstimationParameters.targeted_pseudo_measurement_max 必须为非负整数，收到 {self.targeted_pseudo_measurement_max!r}"
            )
        for name in ("targeted_pseudo_measurement_redundancy_ratio", "zero_impedance_threshold"):
            val = getattr(self, name)
            if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0):
                raise ValueError(f"StateEstimationParameters.{name} 必须为有限非负数，收到 {val!r}")
        if not (
            isinstance(self.voltage_min, (int, float))
            and not isinstance(self.voltage_min, bool)
            and isinstance(self.voltage_max, (int, float))
            and not isinstance(self.voltage_max, bool)
            and math.isfinite(self.voltage_min)
            and math.isfinite(self.voltage_max)
            and self.voltage_min < self.voltage_max
        ):
            raise ValueError(
                f"StateEstimationParameters 要求 voltage_min < voltage_max 且均为有限数，收到 ({self.voltage_min!r}, {self.voltage_max!r})"
            )
        if not (
            isinstance(self.angle_min_deg, (int, float))
            and not isinstance(self.angle_min_deg, bool)
            and isinstance(self.angle_max_deg, (int, float))
            and not isinstance(self.angle_max_deg, bool)
            and math.isfinite(self.angle_min_deg)
            and math.isfinite(self.angle_max_deg)
            and self.angle_min_deg < self.angle_max_deg
        ):
            raise ValueError(
                f"StateEstimationParameters 要求 angle_min_deg < angle_max_deg 且均为有限数，收到 ({self.angle_min_deg!r}, {self.angle_max_deg!r})"
            )
        # 校验预过滤阈值有限性、非负性及上下界有序性
        if not (
            isinstance(self.prefilter_dead_island_zero_tol, (int, float))
            and not isinstance(self.prefilter_dead_island_zero_tol, bool)
            and math.isfinite(self.prefilter_dead_island_zero_tol)
            and self.prefilter_dead_island_zero_tol >= 0.0
        ):
            raise ValueError(
                f"StateEstimationParameters.prefilter_dead_island_zero_tol 必须为有限非负数，收到 {self.prefilter_dead_island_zero_tol!r}"
            )
        for name in (
            "prefilter_device_limit_factor",
            "prefilter_voltage_conflict_pu",
            "prefilter_dc_pvi_rel_tol",
            "prefilter_dc_pvi_abs_tol",
            "prefilter_heat_ts_tr_margin",
            "prefilter_coupling_conflict_ratio",
        ):
            val = getattr(self, name)
            if val is not None and not (
                isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0
            ):
                raise ValueError(f"StateEstimationParameters.{name} 必须为 None 或有限非负数，收到 {val!r}")
        for name in (
            "prefilter_voltage_min_pu",
            "prefilter_voltage_max_pu",
            "prefilter_power_min_pu",
            "prefilter_power_max_pu",
            "prefilter_ac_current_min_pu",
            "prefilter_dc_current_min_pu",
            "prefilter_current_max_pu",
            "prefilter_pressure_min",
            "prefilter_pressure_max",
            "prefilter_flow_min",
            "prefilter_flow_max",
            "prefilter_temperature_min",
            "prefilter_temperature_max",
            "prefilter_enthalpy_min",
            "prefilter_enthalpy_max",
            "prefilter_heat_min",
            "prefilter_heat_max",
        ):
            val = getattr(self, name)
            if val is not None and not (
                isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)
            ):
                raise ValueError(f"StateEstimationParameters.{name} 必须为 None 或有限数，收到 {val!r}")
        for lo_name, hi_name in (
            ("prefilter_voltage_min_pu", "prefilter_voltage_max_pu"),
            ("prefilter_power_min_pu", "prefilter_power_max_pu"),
            ("prefilter_ac_current_min_pu", "prefilter_current_max_pu"),
            ("prefilter_dc_current_min_pu", "prefilter_current_max_pu"),
            ("prefilter_pressure_min", "prefilter_pressure_max"),
            ("prefilter_flow_min", "prefilter_flow_max"),
            ("prefilter_temperature_min", "prefilter_temperature_max"),
            ("prefilter_enthalpy_min", "prefilter_enthalpy_max"),
            ("prefilter_heat_min", "prefilter_heat_max"),
        ):
            lo_val = getattr(self, lo_name)
            hi_val = getattr(self, hi_name)
            if lo_val is not None and hi_val is not None and lo_val > hi_val:
                raise ValueError(
                    f"StateEstimationParameters 要求 {lo_name} <= {hi_name}，收到 ({lo_val!r}, {hi_val!r})"
                )

    @property
    def pseudo_measurement_weight(self) -> float:
        """向后兼容只读属性，默认返回有功/无功伪量测权重。"""
        return self.pseudo_measurement_weight_pq

    def with_overrides(
        self,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        diff_step: Optional[float] = None,
        flat_start: Optional[bool] = None,
        bad_threshold: Optional[float] = None,
        max_remove: Any = _UNSET,
        targeted_pseudo_measurement_max: Optional[int] = None,
        targeted_pseudo_measurement_redundancy_ratio: Optional[float] = None,
        targeted_pseudo_measurement_step: Optional[int] = None,
        voltage_floor: Optional[float] = None,
        min_current_voltage: Optional[float] = None,
        power_flow_tol: Optional[float] = None,
        power_flow_max_iter: Optional[int] = None,
        power_flow_min_voltage: Optional[float] = None,
        pseudo_measurement_weight_v: Optional[float] = None,
        pseudo_measurement_weight_pq: Optional[float] = None,
        voltage_min: Optional[float] = None,
        voltage_max: Optional[float] = None,
        angle_min_deg: Optional[float] = None,
        angle_max_deg: Optional[float] = None,
        max_remove_per_round: Any = _UNSET,
        max_remove_ratio: Optional[float] = None,
        max_remove_per_round_ratio: Optional[float] = None,
        enable_measurement_prefilter: Optional[bool] = None,
        enable_device_limit_prefilter: Optional[bool] = None,
        prefilter_device_limit_factor: Any = _UNSET,
        prefilter_dead_island_zero_tol: Optional[float] = None,
        prefilter_voltage_min_pu: Any = _UNSET,
        prefilter_voltage_max_pu: Any = _UNSET,
        prefilter_power_min_pu: Any = _UNSET,
        prefilter_power_max_pu: Any = _UNSET,
        prefilter_ac_current_min_pu: Any = _UNSET,
        prefilter_dc_current_min_pu: Any = _UNSET,
        prefilter_current_max_pu: Any = _UNSET,
        prefilter_pressure_min: Any = _UNSET,
        prefilter_pressure_max: Any = _UNSET,
        prefilter_flow_min: Any = _UNSET,
        prefilter_flow_max: Any = _UNSET,
        prefilter_temperature_min: Any = _UNSET,
        prefilter_temperature_max: Any = _UNSET,
        prefilter_enthalpy_min: Any = _UNSET,
        prefilter_enthalpy_max: Any = _UNSET,
        prefilter_heat_min: Any = _UNSET,
        prefilter_heat_max: Any = _UNSET,
        enable_cross_measurement_prefilter: Optional[bool] = None,
        prefilter_voltage_conflict_pu: Any = _UNSET,
        prefilter_dc_pvi_rel_tol: Any = _UNSET,
        prefilter_dc_pvi_abs_tol: Any = _UNSET,
        prefilter_heat_ts_tr_margin: Any = _UNSET,
        prefilter_coupling_conflict_ratio: Any = _UNSET,
        zero_impedance_threshold: Optional[float] = None,
    ) -> "StateEstimationParameters":
        def _opt_float(current: Optional[float], override: Any, name: str = "StateEstimationParameters") -> Optional[float]:
            if override is _UNSET:
                return current
            return None if override is None else _to_non_bool_float(override, name)

        resolved_max_remove = (
            self.max_remove
            if max_remove is _UNSET
            else (None if max_remove is None else _to_non_bool_int(max_remove, "StateEstimationParameters.max_remove"))
        )
        resolved_per_round = (
            self.max_remove_per_round
            if max_remove_per_round is _UNSET
            else (
                None
                if max_remove_per_round is None
                else _to_non_bool_int(max_remove_per_round, "StateEstimationParameters.max_remove_per_round")
            )
        )
        def _opt_bool(current: bool, override: Any) -> bool:
            if override is None:
                return current
            if isinstance(override, bool):
                return override
            return _to_bool(override)

        return replace(
            self,
            tol=_to_non_bool_float(_override_value(self.tol, tol), "StateEstimationParameters.tol"),
            max_iter=_to_non_bool_int(_override_value(self.max_iter, max_iter), "StateEstimationParameters.max_iter"),
            diff_step=_to_non_bool_float(_override_value(self.diff_step, diff_step), "StateEstimationParameters.diff_step"),
            flat_start=_opt_bool(self.flat_start, flat_start),
            bad_threshold=_to_non_bool_float(_override_value(self.bad_threshold, bad_threshold), "StateEstimationParameters.bad_threshold"),
            max_remove=resolved_max_remove,
            targeted_pseudo_measurement_max=_to_non_bool_int(
                _override_value(self.targeted_pseudo_measurement_max, targeted_pseudo_measurement_max),
                "StateEstimationParameters.targeted_pseudo_measurement_max",
            ),
            targeted_pseudo_measurement_redundancy_ratio=_to_non_bool_float(
                _override_value(
                    self.targeted_pseudo_measurement_redundancy_ratio,
                    targeted_pseudo_measurement_redundancy_ratio,
                ),
                "StateEstimationParameters.targeted_pseudo_measurement_redundancy_ratio",
            ),
            targeted_pseudo_measurement_step=_to_non_bool_int(
                _override_value(self.targeted_pseudo_measurement_step, targeted_pseudo_measurement_step),
                "StateEstimationParameters.targeted_pseudo_measurement_step",
            ),
            voltage_floor=_to_non_bool_float(
                _override_value(self.voltage_floor, voltage_floor),
                "StateEstimationParameters.voltage_floor",
            ),
            min_current_voltage=_to_non_bool_float(
                _override_value(self.min_current_voltage, min_current_voltage),
                "StateEstimationParameters.min_current_voltage",
            ),
            power_flow_tol=_to_non_bool_float(
                _override_value(self.power_flow_tol, power_flow_tol),
                "StateEstimationParameters.power_flow_tol",
            ),
            power_flow_max_iter=_to_non_bool_int(
                _override_value(self.power_flow_max_iter, power_flow_max_iter),
                "StateEstimationParameters.power_flow_max_iter",
            ),
            power_flow_min_voltage=_to_non_bool_float(
                _override_value(self.power_flow_min_voltage, power_flow_min_voltage),
                "StateEstimationParameters.power_flow_min_voltage",
            ),
            pseudo_measurement_weight_v=_to_non_bool_float(
                _override_value(self.pseudo_measurement_weight_v, pseudo_measurement_weight_v),
                "StateEstimationParameters.pseudo_measurement_weight_v",
            ),
            pseudo_measurement_weight_pq=_to_non_bool_float(
                _override_value(self.pseudo_measurement_weight_pq, pseudo_measurement_weight_pq),
                "StateEstimationParameters.pseudo_measurement_weight_pq",
            ),
            voltage_min=_to_non_bool_float(_override_value(self.voltage_min, voltage_min), "StateEstimationParameters.voltage_min"),
            voltage_max=_to_non_bool_float(_override_value(self.voltage_max, voltage_max), "StateEstimationParameters.voltage_max"),
            angle_min_deg=_to_non_bool_float(_override_value(self.angle_min_deg, angle_min_deg), "StateEstimationParameters.angle_min_deg"),
            angle_max_deg=_to_non_bool_float(_override_value(self.angle_max_deg, angle_max_deg), "StateEstimationParameters.angle_max_deg"),
            max_remove_per_round=resolved_per_round,
            max_remove_ratio=_to_non_bool_float(
                _override_value(self.max_remove_ratio, max_remove_ratio),
                "StateEstimationParameters.max_remove_ratio",
            ),
            max_remove_per_round_ratio=_to_non_bool_float(
                _override_value(self.max_remove_per_round_ratio, max_remove_per_round_ratio),
                "StateEstimationParameters.max_remove_per_round_ratio",
            ),
            enable_measurement_prefilter=_opt_bool(
                self.enable_measurement_prefilter, enable_measurement_prefilter
            ),
            enable_device_limit_prefilter=_opt_bool(
                self.enable_device_limit_prefilter, enable_device_limit_prefilter
            ),
            prefilter_device_limit_factor=_opt_float(
                self.prefilter_device_limit_factor, prefilter_device_limit_factor, "StateEstimationParameters.prefilter_device_limit_factor"
            ),
            prefilter_dead_island_zero_tol=_to_non_bool_float(
                _override_value(self.prefilter_dead_island_zero_tol, prefilter_dead_island_zero_tol),
                "StateEstimationParameters.prefilter_dead_island_zero_tol",
            ),
            prefilter_voltage_min_pu=_opt_float(self.prefilter_voltage_min_pu, prefilter_voltage_min_pu, "StateEstimationParameters.prefilter_voltage_min_pu"),
            prefilter_voltage_max_pu=_opt_float(self.prefilter_voltage_max_pu, prefilter_voltage_max_pu, "StateEstimationParameters.prefilter_voltage_max_pu"),
            prefilter_power_min_pu=_opt_float(self.prefilter_power_min_pu, prefilter_power_min_pu, "StateEstimationParameters.prefilter_power_min_pu"),
            prefilter_power_max_pu=_opt_float(self.prefilter_power_max_pu, prefilter_power_max_pu, "StateEstimationParameters.prefilter_power_max_pu"),
            prefilter_ac_current_min_pu=_opt_float(self.prefilter_ac_current_min_pu, prefilter_ac_current_min_pu, "StateEstimationParameters.prefilter_ac_current_min_pu"),
            prefilter_dc_current_min_pu=_opt_float(self.prefilter_dc_current_min_pu, prefilter_dc_current_min_pu, "StateEstimationParameters.prefilter_dc_current_min_pu"),
            prefilter_current_max_pu=_opt_float(self.prefilter_current_max_pu, prefilter_current_max_pu, "StateEstimationParameters.prefilter_current_max_pu"),
            prefilter_pressure_min=_opt_float(self.prefilter_pressure_min, prefilter_pressure_min, "StateEstimationParameters.prefilter_pressure_min"),
            prefilter_pressure_max=_opt_float(self.prefilter_pressure_max, prefilter_pressure_max, "StateEstimationParameters.prefilter_pressure_max"),
            prefilter_flow_min=_opt_float(self.prefilter_flow_min, prefilter_flow_min, "StateEstimationParameters.prefilter_flow_min"),
            prefilter_flow_max=_opt_float(self.prefilter_flow_max, prefilter_flow_max, "StateEstimationParameters.prefilter_flow_max"),
            prefilter_temperature_min=_opt_float(self.prefilter_temperature_min, prefilter_temperature_min, "StateEstimationParameters.prefilter_temperature_min"),
            prefilter_temperature_max=_opt_float(self.prefilter_temperature_max, prefilter_temperature_max, "StateEstimationParameters.prefilter_temperature_max"),
            prefilter_enthalpy_min=_opt_float(self.prefilter_enthalpy_min, prefilter_enthalpy_min, "StateEstimationParameters.prefilter_enthalpy_min"),
            prefilter_enthalpy_max=_opt_float(self.prefilter_enthalpy_max, prefilter_enthalpy_max, "StateEstimationParameters.prefilter_enthalpy_max"),
            prefilter_heat_min=_opt_float(self.prefilter_heat_min, prefilter_heat_min, "StateEstimationParameters.prefilter_heat_min"),
            prefilter_heat_max=_opt_float(self.prefilter_heat_max, prefilter_heat_max, "StateEstimationParameters.prefilter_heat_max"),
            enable_cross_measurement_prefilter=_opt_bool(
                self.enable_cross_measurement_prefilter, enable_cross_measurement_prefilter
            ),
            prefilter_voltage_conflict_pu=_opt_float(
                self.prefilter_voltage_conflict_pu, prefilter_voltage_conflict_pu, "StateEstimationParameters.prefilter_voltage_conflict_pu"
            ),
            prefilter_dc_pvi_rel_tol=_opt_float(
                self.prefilter_dc_pvi_rel_tol, prefilter_dc_pvi_rel_tol, "StateEstimationParameters.prefilter_dc_pvi_rel_tol"
            ),
            prefilter_dc_pvi_abs_tol=_opt_float(
                self.prefilter_dc_pvi_abs_tol, prefilter_dc_pvi_abs_tol, "StateEstimationParameters.prefilter_dc_pvi_abs_tol"
            ),
            prefilter_heat_ts_tr_margin=_opt_float(
                self.prefilter_heat_ts_tr_margin, prefilter_heat_ts_tr_margin, "StateEstimationParameters.prefilter_heat_ts_tr_margin"
            ),
            prefilter_coupling_conflict_ratio=_opt_float(
                self.prefilter_coupling_conflict_ratio, prefilter_coupling_conflict_ratio, "StateEstimationParameters.prefilter_coupling_conflict_ratio"
            ),
            zero_impedance_threshold=_to_non_bool_float(
                _override_value(self.zero_impedance_threshold, zero_impedance_threshold),
                "StateEstimationParameters.zero_impedance_threshold",
            ),
            _explicit_pseudo_max=bool(self._explicit_pseudo_max or (targeted_pseudo_measurement_max is not None)),
        )


def load_lf_parameters(path: Optional[Path] = None) -> PowerFlowParameters:
    parameter_file = resolve_project_file(path) if path is not None else DEFAULT_LF_PARAMETER_FILE
    values = _load_key_value_block(parameter_file, "PowerFlowParameter")
    return PowerFlowParameters(
        tol=float(_require(values, "tol")),
        max_iter=int(_require(values, "max_iter")),
        min_voltage=float(_require(values, "min_voltage")),
        divergence_threshold=float(_require(values, "divergence_threshold")),
        zero_impedance_threshold=float(
            values.get("zero_impedance_threshold", str(DEFAULT_ZERO_IMPEDANCE_THRESHOLD))
        ),
    )


def load_se_parameters(path: Optional[Path] = None) -> StateEstimationParameters:
    parameter_file = resolve_project_file(path) if path is not None else DEFAULT_SE_PARAMETER_FILE
    values = _load_key_value_block(parameter_file, "StateEstimationParameter")
    def _parse_opt_int(key: str, *, min_valid: int) -> Optional[int]:
        raw = values.get(key)
        if raw is None:
            return None
        text = str(raw).strip()
        if not text or text.lower() in {"none", "null", "off", "auto", "-"}:
            return None
        val = int(text)
        if val < min_valid:
            raise ValueError(f"StateEstimationParameter.{key} 必须 >= {min_valid}（或设为 none/auto），收到 {raw!r}")
        return val

    parsed_max_remove = _parse_opt_int("max_remove", min_valid=0)
    parsed_max_remove_per_round = _parse_opt_int("max_remove_per_round", min_valid=1)
    def _parse_opt_float(key: str, default: Optional[float]) -> Optional[float]:
        raw = values.get(key)
        if raw is None:
            return default
        text = str(raw).strip()
        if not text or text.lower() in {"none", "null", "off", "-"}:
            return None
        return float(text)

    power_max = _parse_opt_float("prefilter_power_max_pu", 1e4)
    current_max = _parse_opt_float("prefilter_current_max_pu", 1e4)
    flow_max = _parse_opt_float("prefilter_flow_max", 1e6)
    heat_max = _parse_opt_float("prefilter_heat_max", 1e7)

    return StateEstimationParameters(
        tol=float(_require(values, "tol")),
        max_iter=int(values.get("max_iter", "200")),
        diff_step=float(_require(values, "diff_step")),
        flat_start=_to_bool(_require(values, "flat_start")),
        bad_threshold=float(_require(values, "bad_threshold")),
        max_remove=parsed_max_remove,
        targeted_pseudo_measurement_max=int(_require(values, "targeted_pseudo_measurement_max")),
        targeted_pseudo_measurement_redundancy_ratio=float(
            values.get("targeted_pseudo_measurement_redundancy_ratio", "0")
        ),
        targeted_pseudo_measurement_step=int(values.get("targeted_pseudo_measurement_step", "10")),
        voltage_floor=float(_require(values, "voltage_floor")),
        min_current_voltage=float(_require(values, "min_current_voltage")),
        power_flow_tol=float(_require(values, "power_flow_tol")),
        power_flow_max_iter=int(_require(values, "power_flow_max_iter")),
        power_flow_min_voltage=float(_require(values, "power_flow_min_voltage")),
        pseudo_measurement_weight_v=float(values.get("pseudo_measurement_weight_v", "0.1")),
        pseudo_measurement_weight_pq=float(
            values.get("pseudo_measurement_weight_pq", values.get("pseudo_measurement_weight", "0.01"))
        ),
        voltage_min=float(values.get("voltage_min", "0.1")),
        voltage_max=float(values.get("voltage_max", "1.9")),
        angle_min_deg=float(values.get("angle_min_deg", "-270.0")),
        angle_max_deg=float(values.get("angle_max_deg", "270.0")),
        max_remove_per_round=parsed_max_remove_per_round,
        max_remove_ratio=float(values.get("max_remove_ratio", str(DEFAULT_MAX_BAD_DATA_TOTAL_RATIO))),
        max_remove_per_round_ratio=float(
            values.get("max_remove_per_round_ratio", str(DEFAULT_MAX_BAD_DATA_ROUND_SHARE))
        ),
        enable_measurement_prefilter=_to_bool(values.get("enable_measurement_prefilter", "true")),
        enable_device_limit_prefilter=_to_bool(values.get("enable_device_limit_prefilter", "true")),
        prefilter_device_limit_factor=_parse_opt_float("prefilter_device_limit_factor", 2.0),
        prefilter_dead_island_zero_tol=float(values.get("prefilter_dead_island_zero_tol", "1e-3")),
        prefilter_voltage_min_pu=_parse_opt_float(
            "prefilter_voltage_min_pu", float(values.get("voltage_min", "0.1"))
        ),
        prefilter_voltage_max_pu=_parse_opt_float(
            "prefilter_voltage_max_pu", float(values.get("voltage_max", "1.9"))
        ),
        prefilter_power_min_pu=_parse_opt_float(
            "prefilter_power_min_pu", None if power_max is None else -abs(power_max)
        ),
        prefilter_power_max_pu=power_max,
        prefilter_ac_current_min_pu=_parse_opt_float("prefilter_ac_current_min_pu", 0.0),
        prefilter_dc_current_min_pu=_parse_opt_float(
            "prefilter_dc_current_min_pu", None if current_max is None else -abs(current_max)
        ),
        prefilter_current_max_pu=current_max,
        prefilter_pressure_min=_parse_opt_float("prefilter_pressure_min", 0.0),
        prefilter_pressure_max=_parse_opt_float("prefilter_pressure_max", 1e4),
        prefilter_flow_min=_parse_opt_float(
            "prefilter_flow_min", None if flow_max is None else -abs(flow_max)
        ),
        prefilter_flow_max=flow_max,
        prefilter_temperature_min=_parse_opt_float("prefilter_temperature_min", -50.0),
        prefilter_temperature_max=_parse_opt_float("prefilter_temperature_max", 1000.0),
        prefilter_enthalpy_min=_parse_opt_float("prefilter_enthalpy_min", 0.0),
        prefilter_enthalpy_max=_parse_opt_float("prefilter_enthalpy_max", 6000.0),
        prefilter_heat_min=_parse_opt_float(
            "prefilter_heat_min", None if heat_max is None else -abs(heat_max)
        ),
        prefilter_heat_max=heat_max,
        enable_cross_measurement_prefilter=_to_bool(
            values.get("enable_cross_measurement_prefilter", "false")
        ),
        prefilter_voltage_conflict_pu=_parse_opt_float("prefilter_voltage_conflict_pu", 0.35),
        prefilter_dc_pvi_rel_tol=_parse_opt_float("prefilter_dc_pvi_rel_tol", 0.60),
        prefilter_dc_pvi_abs_tol=_parse_opt_float("prefilter_dc_pvi_abs_tol", 0.25),
        prefilter_heat_ts_tr_margin=_parse_opt_float("prefilter_heat_ts_tr_margin", 5.0),
        prefilter_coupling_conflict_ratio=_parse_opt_float("prefilter_coupling_conflict_ratio", 4.0),
        zero_impedance_threshold=float(
            values.get("zero_impedance_threshold", str(DEFAULT_ZERO_IMPEDANCE_THRESHOLD))
        ),
    )
