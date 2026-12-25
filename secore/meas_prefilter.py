"""状态估计量测预过滤核心引擎。

在正式状态估计（可观测性分析、伪量测补全及 WLS 迭代）之前，统一对原始量测执行向量化预过滤：
1. 原始量测状态异常（status != 0）一律置为不可用，不参与估计；
2. 死岛/停运设备量测（特别是电压/功率/电流/流量明显不为 0）置为不可用并精准标记原因；
3. 状态正常但数值非有限（NaN/Inf）或明显越过用户可配置物理上下限的极端异常量测置为不可用。

所有数值上下限与零容差均直接从 ``StateEstimationParameters`` 输入参数动态读取，不在本模块写死阈值。
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from model.meas_model import (
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    MeasurementTable,
    measurement_table_status_code,
)
from model.meas_type import (
    AC_ANGLE_MEAS_TYPE_NAMES,
    DEVICE_TYPE_ACACConverter,
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_ACSwitch,
    DEVICE_TYPE_ACThreeWindingTransformer,
    DEVICE_TYPE_ACTransformer,
    DEVICE_TYPE_ACZeroBranch,
    DEVICE_TYPE_DCACConverter,
    DEVICE_TYPE_DCBranch,
    DEVICE_TYPE_DCBreak,
    DEVICE_TYPE_DCBreakConstraint,
    DEVICE_TYPE_DCDCConverter,
    DEVICE_TYPE_DCGenerator,
    DEVICE_TYPE_DCLoad,
    DEVICE_TYPE_DCNode,
    DEVICE_TYPE_DCSwitch,
    DEVICE_TYPE_DCSwitchConstraint,
    DEVICE_TYPE_DCZeroBranch,
    DEVICE_TYPE_DCZeroBranchConstraint,
    MEAS_TYPE_AC_ANGLE_IGNORED,
    MEAS_TYPE_CODES,
    MEAS_TYPE_ENTHALPY,
    MEAS_TYPE_FLOW,
    MEAS_TYPE_FLOW_FROM,
    MEAS_TYPE_FLOW_TO,
    MEAS_TYPE_H_FROM,
    MEAS_TYPE_H_TO,
    MEAS_TYPE_HEAT,
    MEAS_TYPE_I_AC,
    MEAS_TYPE_I_DC,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_THIRD,
    MEAS_TYPE_I_TO,
    MEAS_TYPE_P_AC,
    MEAS_TYPE_P_DC,
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_P_IN,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_P_OUT,
    MEAS_TYPE_P_THIRD,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_PRESSURE,
    MEAS_TYPE_PRESSURE_FROM,
    MEAS_TYPE_PRESSURE_TO,
    MEAS_TYPE_Q_AC,
    MEAS_TYPE_Q_FROM,
    MEAS_TYPE_Q_GEN,
    MEAS_TYPE_Q_LOAD,
    MEAS_TYPE_Q_THIRD,
    MEAS_TYPE_Q_TO,
    MEAS_TYPE_T_FROM,
    MEAS_TYPE_T_RETURN,
    MEAS_TYPE_T_SUPPLY,
    MEAS_TYPE_T_TO,
    MEAS_TYPE_TEMPERATURE,
    MEAS_TYPE_TR_FROM,
    MEAS_TYPE_TR_TO,
    MEAS_TYPE_TS_FROM,
    MEAS_TYPE_TS_TO,
    MEAS_TYPE_V,
    MEAS_TYPE_V_AC,
    MEAS_TYPE_V_DC,
    MEAS_TYPE_V_FROM,
    MEAS_TYPE_V_GEN,
    MEAS_TYPE_V_LOAD,
    MEAS_TYPE_V_THIRD,
    MEAS_TYPE_V_TO,
)


# 预过滤标准原因常量
REASON_ABNORMAL_STATUS = "abnormal_status"
REASON_NONFINITE_VALUE = "nonfinite_value"
REASON_ZERO_WEIGHT = "zero weight"
REASON_INVALID = "invalid"
REASON_DEAD_ISLAND_NONZERO = "dead_island_nonzero"
REASON_DEAD_ISLAND = "dead_island"
REASON_VOLTAGE_OUT_OF_RANGE = "voltage_out_of_range"
REASON_POWER_OUT_OF_RANGE = "power_out_of_range"
REASON_CURRENT_OUT_OF_RANGE = "current_out_of_range"
REASON_PRESSURE_OUT_OF_RANGE = "pressure_out_of_range"
REASON_FLOW_OUT_OF_RANGE = "flow_out_of_range"
REASON_TEMPERATURE_OUT_OF_RANGE = "temperature_out_of_range"
REASON_ENTHALPY_OUT_OF_RANGE = "enthalpy_out_of_range"
REASON_HEAT_OUT_OF_RANGE = "heat_out_of_range"
REASON_DEVICE_LIMIT_EXCEEDED = "device_limit_exceeded"
REASON_UNSUPPORTED_ANGLE = "unsupported_angle"
REASON_CROSS_SENSOR_CONFLICT = "cross_sensor_conflict"
REASON_DC_PVI_INCONSISTENT = "dc_pvi_inconsistent"
REASON_HEAT_TEMP_INVERSION = "heat_temp_inversion"
REASON_COUPLING_CONFLICT = "coupling_conflict"

_AC_ANGLE_MEAS_NAMES_SET = frozenset(AC_ANGLE_MEAS_TYPE_NAMES)


_ELECTRIC_VOLTAGE_CODES = np.asarray(
    (
        MEAS_TYPE_V,
        MEAS_TYPE_V_FROM,
        MEAS_TYPE_V_TO,
        MEAS_TYPE_V_THIRD,
        MEAS_TYPE_V_GEN,
        MEAS_TYPE_V_LOAD,
        MEAS_TYPE_V_AC,
        MEAS_TYPE_V_DC,
    ),
    dtype=np.int16,
)

_ELECTRIC_POWER_CODES = np.asarray(
    (
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_P_TO,
        MEAS_TYPE_Q_TO,
        MEAS_TYPE_P_THIRD,
        MEAS_TYPE_Q_THIRD,
        MEAS_TYPE_P_GEN,
        MEAS_TYPE_Q_GEN,
        MEAS_TYPE_P_LOAD,
        MEAS_TYPE_Q_LOAD,
        MEAS_TYPE_P_AC,
        MEAS_TYPE_Q_AC,
        MEAS_TYPE_P_DC,
        MEAS_TYPE_P_IN,
        MEAS_TYPE_P_OUT,
    ),
    dtype=np.int16,
)

_ELECTRIC_CURRENT_CODES = np.asarray(
    (
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_I_TO,
        MEAS_TYPE_I_THIRD,
        MEAS_TYPE_I_GEN,
        MEAS_TYPE_I_LOAD,
        MEAS_TYPE_I_AC,
        MEAS_TYPE_I_DC,
    ),
    dtype=np.int16,
)

_DC_DEVICE_CODES = np.asarray(
    (
        DEVICE_TYPE_DCNode,
        DEVICE_TYPE_DCBranch,
        DEVICE_TYPE_DCBreak,
        DEVICE_TYPE_DCZeroBranch,
        DEVICE_TYPE_DCSwitch,
        DEVICE_TYPE_DCGenerator,
        DEVICE_TYPE_DCLoad,
        DEVICE_TYPE_DCDCConverter,
        DEVICE_TYPE_DCZeroBranchConstraint,
        DEVICE_TYPE_DCBreakConstraint,
        DEVICE_TYPE_DCSwitchConstraint,
    ),
    dtype=np.int16,
)

_FLUID_PRESSURE_NAMES = frozenset(("PRESSURE", "PRESSURE_FROM", "PRESSURE_TO", "P_FROM", "P_TO"))
_FLUID_FLOW_NAMES = frozenset(("FLOW", "FLOW_FROM", "FLOW_TO"))
_FLUID_TEMP_NAMES = frozenset(
    (
        "TEMPERATURE",
        "T_SUPPLY",
        "T_RETURN",
        "T_FROM",
        "T_TO",
        "TS_FROM",
        "TS_TO",
        "TR_FROM",
        "TR_TO",
        "TEMP_SUPPLY",
        "TEMP_RETURN",
        "TEMP_FROM",
        "TEMP_TO",
    )
)
_FLUID_ENTHALPY_NAMES = frozenset(("ENTHALPY", "H_FROM", "H_TO"))
_FLUID_HEAT_NAMES = frozenset(("HEAT",))


def _codes_for_names(names: Iterable[str]) -> np.ndarray:
    codes = [int(MEAS_TYPE_CODES[nm]) for nm in names if nm in MEAS_TYPE_CODES]
    return np.asarray(sorted(set(codes)), dtype=np.int16)


_FLUID_PRESSURE_CODES = _codes_for_names(_FLUID_PRESSURE_NAMES)
_FLUID_FLOW_CODES = _codes_for_names(_FLUID_FLOW_NAMES)
_FLUID_TEMP_CODES = _codes_for_names(_FLUID_TEMP_NAMES)
_FLUID_ENTHALPY_CODES = _codes_for_names(_FLUID_ENTHALPY_NAMES)
_FLUID_HEAT_CODES = _codes_for_names(_FLUID_HEAT_NAMES)


def _opt_finite_limit(params: object, attr: str) -> Optional[float]:
    """从参数对象读取可选数值上下限；未设置、为 None 或非有限值时返回 None（表示不限）。"""
    if params is None:
        return None
    raw = getattr(params, attr, None)
    if raw is None:
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    return val


def _check_bounds_violation(
    values: np.ndarray,
    lower: Optional[float],
    upper: Optional[float],
) -> np.ndarray:
    """检查数值是否越过用户配置的闭区间上下限 [lower, upper]；任一侧启用时同步拦截 NaN/Inf。"""
    violated = np.zeros(values.shape, dtype=bool)
    if lower is None and upper is None:
        return violated
    violated |= ~np.isfinite(values)
    if lower is not None:
        violated |= values < lower
    if upper is not None:
        violated |= values > upper
    return violated


def resolve_device_limit_factor(params: object) -> Optional[float]:
    """解析设备状态限值预过滤系数；开关关闭或配置为 None / <=0 时返回 None（表示关闭）。"""
    if params is None:
        return 2.0
    if not bool(getattr(params, "enable_measurement_prefilter", True)):
        return None
    if not bool(getattr(params, "enable_device_limit_prefilter", True)):
        return None
    raw = getattr(params, "prefilter_device_limit_factor", 2.0)
    if raw is None:
        return None
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return max(val, 1.0)


def check_device_bounds_violation(
    values: np.ndarray,
    lower: Optional[np.ndarray],
    upper: Optional[np.ndarray],
    factor: float,
    *,
    symmetric_upper: bool = False,
) -> np.ndarray:
    """向量化判定量测值是否大幅超出设备对应状态限值区间 [lower, upper]。

    规则（``k = max(factor, 1.0)``）：
    1. 双侧均有限且 ``lo <= hi``（跳过 ``lo == hi == 0`` 占位）：
       ``span = hi - lo``（若 ``span <= 1e-12`` 取 ``max(|lo|, |hi|)``），
       允许闭区间 ``[lo - (k - 1) * span, hi + (k - 1) * span]``；
    2. 仅上限有限且 ``|hi| > 1e-12``：
       - 若 ``symmetric_upper=True`` 且 ``hi > 0``（双向功率/直流电流/双向流量额定上限），
         允许 ``[-k * hi, k * hi]``；
       - 否则仅检查上界 ``val > (k * hi if hi > 0 else hi + (k - 1) * |hi|)``；
    3. 仅下限有限且 ``|lo| > 1e-12``：
       仅检查下界 ``val < (k * lo if lo < 0 else lo / k)``。
    """
    vals = np.asarray(values, dtype=np.float64)
    n = int(vals.size)
    violated = np.zeros(n, dtype=bool)
    if n == 0 or (lower is None and upper is None):
        return violated
    f_val = float(factor)
    k = max(f_val, 1.0) if math.isfinite(f_val) else 1.0
    lo = np.full(n, np.nan, dtype=np.float64) if lower is None else np.asarray(lower, dtype=np.float64)
    hi = np.full(n, np.nan, dtype=np.float64) if upper is None else np.asarray(upper, dtype=np.float64)
    has_lo = np.isfinite(lo)
    has_hi = np.isfinite(hi)
    # 凡具备任一有效边界定义的行，非有限量测值（NaN/Inf）一律立即拦截，防止占位 (0, 0) 或单边 0 界漏放 NaN
    has_any_bound = has_lo | has_hi
    if np.any(has_any_bound):
        nonfin_bound = has_any_bound & (~np.isfinite(vals))
        if np.any(nonfin_bound):
            violated[nonfin_bound] = True

    both = has_lo & has_hi & (lo <= hi + 1e-12)
    # 若存在倒置限值 (lo > hi)，仅拦截非有限量测值，不误入单边限值分支
    inverted_limits = has_lo & has_hi & (lo > hi + 1e-12)
    if np.any(inverted_limits):
        inv_vals = vals[inverted_limits]
        bad_inv = ~np.isfinite(inv_vals)
        if np.any(bad_inv):
            violated[np.flatnonzero(inverted_limits)[bad_inv]] = True
    if np.any(both):
        lo_b = lo[both]
        hi_b = hi[both]
        val_b = vals[both]
        non_placeholder = (np.abs(lo_b) > 1e-12) | (np.abs(hi_b) > 1e-12)
        if np.any(non_placeholder):
            span = hi_b - lo_b
            degenerate = span <= 1e-12
            if np.any(degenerate):
                span = np.where(degenerate, np.maximum(np.abs(lo_b), np.abs(hi_b)), span)
            margin = (k - 1.0) * span
            hi_eff = hi_b + margin
            zero_lo_mask = (np.abs(lo_b) <= 1e-12) & (hi_b > 0.0)
            if symmetric_upper:
                # 双向对称量测（如支路潮流/电流）遇到下界 0 占位时，对称放宽下界至 -k*hi，严禁锁死在 -1e-9 误杀反向潮流
                lo_zero_eff = -k * hi_b
            else:
                # 非负单向物理量允许 0 附近极小负测量噪声，避免正常零点高斯微扰被误判
                lo_zero_eff = -np.maximum(1e-6, 1e-3 * hi_b)
            lo_eff = np.where(zero_lo_mask, lo_zero_eff, lo_b - margin)
            bad_b = non_placeholder & ((~np.isfinite(val_b)) | (val_b < lo_eff) | (val_b > hi_eff))
            if np.any(bad_b):
                violated[np.flatnonzero(both)[bad_b]] = True

    only_hi = (~has_lo) & has_hi & (np.abs(hi) > 1e-12)
    if np.any(only_hi):
        hi_o = hi[only_hi]
        val_o = vals[only_hi]
        hi_eff = np.where(hi_o > 0.0, k * hi_o, hi_o + (k - 1.0) * np.abs(hi_o))
        if symmetric_upper:
            pos_hi = hi_o > 0.0
            bad_o = (~np.isfinite(val_o)) | np.where(pos_hi, (val_o < -k * hi_o) | (val_o > hi_eff), val_o > hi_eff)
        else:
            bad_o = (~np.isfinite(val_o)) | (val_o > hi_eff)
        if np.any(bad_o):
            violated[np.flatnonzero(only_hi)[bad_o]] = True

    # 仅下界检查：非零下界按比例放宽；明确零下界（lo == 0 且非双向对称量测）禁止明显负值与 NaN
    only_lo_nz = has_lo & (~has_hi) & (np.abs(lo) > 1e-12)
    if np.any(only_lo_nz):
        lo_o = lo[only_lo_nz]
        val_o = vals[only_lo_nz]
        lo_eff = np.where(lo_o < 0.0, k * lo_o, lo_o / k)
        bad_o = (~np.isfinite(val_o)) | (val_o < lo_eff)
        if np.any(bad_o):
            violated[np.flatnonzero(only_lo_nz)[bad_o]] = True
    only_lo_zero = has_lo & (~has_hi) & (np.abs(lo) <= 1e-12)
    if np.any(only_lo_zero) and not symmetric_upper:
        val_z = vals[only_lo_zero]
        # 仅零下界的非负物理量允许 0 附近正常微小负测量噪声（如 -1e-3），仅拦截明显负值粗差与非有限值
        bad_z = (~np.isfinite(val_z)) | (val_z < -1e-2)
        if np.any(bad_z):
            violated[np.flatnonzero(only_lo_zero)[bad_z]] = True

    return violated


def _apply_device_limits_lookup(
    *,
    values: np.ndarray,
    processable: np.ndarray,
    dt_code: np.ndarray,
    mt_code: np.ndarray,
    device_pos: Optional[np.ndarray],
    device_limits_lookup: Optional[Mapping[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]],
    factor: Optional[float],
) -> np.ndarray:
    """按 (device_type_code, meas_type_code) 查找表批量执行设备状态限值越限检查，返回越限布尔掩码。"""
    n_rows = int(values.size)
    exceeded = np.zeros(n_rows, dtype=bool)
    if (
        n_rows == 0
        or factor is None
        or not device_limits_lookup
        or device_pos is None
        or not np.any(processable)
    ):
        return exceeded
    dpos = np.asarray(device_pos, dtype=np.int64)
    if int(dpos.size) != n_rows:
        return exceeded
    base_mask = processable & (dpos >= 0)
    if not np.any(base_mask):
        return exceeded

    for (dt_k, mt_k), (lo_vec, hi_vec, sym_upper) in device_limits_lookup.items():
        if lo_vec is None and hi_vec is None:
            continue
        sel = base_mask & (dt_code == int(dt_k)) & (mt_code == int(mt_k))
        if not np.any(sel):
            continue
        rows = np.flatnonzero(sel)
        pos_sel = dpos[rows]
        lo_vals = None
        hi_vals = None
        if lo_vec is not None:
            lo_arr = np.asarray(lo_vec, dtype=np.float64)
            lo_vals = np.full(rows.size, np.nan, dtype=np.float64)
            ok_lo = pos_sel < int(lo_arr.size)
            if np.any(ok_lo):
                lo_vals[ok_lo] = lo_arr[pos_sel[ok_lo].astype(np.intp, copy=False)]
        if hi_vec is not None:
            hi_arr = np.asarray(hi_vec, dtype=np.float64)
            hi_vals = np.full(rows.size, np.nan, dtype=np.float64)
            ok_hi = pos_sel < int(hi_arr.size)
            if np.any(ok_hi):
                hi_vals[ok_hi] = hi_arr[pos_sel[ok_hi].astype(np.intp, copy=False)]
        bad = check_device_bounds_violation(
            values[rows],
            lo_vals,
            hi_vals,
            factor,
            symmetric_upper=bool(sym_upper),
        )
        if np.any(bad):
            exceeded[rows[bad]] = True
    return exceeded


def ensure_prefilter_reason_array(table: MeasurementTable) -> np.ndarray:
    """获取或初始化与 MeasurementTable 等长的逐行预过滤原因数组。"""
    n_rows = int(np.asarray(table.idx).size)
    existing = getattr(table, "prefilter_reason", None)
    if isinstance(existing, np.ndarray) and int(existing.size) == n_rows:
        return existing
    reasons = np.full(n_rows, "", dtype=object)
    setattr(table, "prefilter_reason", reasons)
    return reasons


def set_prefilter_reasons(
    reasons: np.ndarray,
    mask: np.ndarray,
    reason_text: str,
    *,
    overwrite: bool = False,
) -> None:
    """将指定掩码对应的预过滤原因写入原因数组（默认保留已有先触发原因）。"""
    if mask is None or not np.any(mask):
        return
    if overwrite:
        target = mask
    else:
        target = mask & (reasons == "")
    if np.any(target):
        reasons[target] = str(reason_text)


def resolve_table_device_names_for_rows(table: MeasurementTable, rows: np.ndarray) -> Sequence[str]:
    """按需解析 MeasurementTable 指定行的设备名称，兼容压缩词典列与对象字符串列，严防负索引回绕。"""
    rows = np.asarray(rows, dtype=np.intp)
    if rows.size == 0:
        return ()
    dev_name_arr = getattr(table, "device_name", None)
    if dev_name_arr is not None:
        dn_arr = np.asarray(dev_name_arr)
        n_dn = int(dn_arr.size)
        if n_dn > 0:
            return [str(dn_arr[r]) if 0 <= int(r) < n_dn else "" for r in rows.tolist()]
    dn_id = getattr(table, "device_name_id", None)
    dn_vocab = getattr(table, "device_names", None)
    if dn_id is not None and dn_vocab is not None and int(np.asarray(dn_vocab).size) > 0:
        vocab = [str(x) for x in np.asarray(dn_vocab, dtype=object).tolist()]
        n_vocab = len(vocab)
        id_arr = np.asarray(dn_id, dtype=np.int64)
        n_id = int(id_arr.size)
        out: List[str] = []
        for r in rows.tolist():
            ri = int(r)
            if 0 <= ri < n_id:
                vid = int(id_arr[ri])
                out.append(vocab[vid] if 0 <= vid < n_vocab else "")
            else:
                out.append("")
        return out
    return [""] * int(rows.size)


def match_dead_island_rows(
    table: MeasurementTable,
    candidate_rows: np.ndarray,
    device_type_code: np.ndarray,
    dead_device_names_by_type: Optional[Mapping[int, Set[str]]],
    dead_device_scales_by_type: Optional[Mapping[int, Mapping[str, object]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """针对候选不可用行按需匹配死岛/停运设备集合，返回匹配掩码与对应设备标幺基准尺度。"""
    rows = np.asarray(candidate_rows, dtype=np.int64)
    n_cand = int(rows.size)
    matched = np.zeros(n_cand, dtype=bool)
    scales = np.ones(n_cand, dtype=np.float64)
    if n_cand == 0 or not dead_device_names_by_type:
        return matched, scales
    names = resolve_table_device_names_for_rows(table, rows)
    rows_p = rows.astype(np.intp, copy=False)
    dt_arr = np.asarray(device_type_code, dtype=np.int16)
    n_dt = int(dt_arr.size)
    codes = [int(dt_arr[r]) if 0 <= int(r) < n_dt else 0 for r in rows_p.tolist()]
    raw_mt = getattr(table, "meas_type_code", None)
    if raw_mt is not None:
        mt_arr = np.asarray(raw_mt, dtype=np.int16)
        n_mt = int(mt_arr.size)
        mtypes = [int(mt_arr[r]) if 0 <= int(r) < n_mt else 0 for r in rows_p.tolist()]
    else:
        mtypes = [0] * n_cand
    for pos, (code, name, mt) in enumerate(zip(codes, names, mtypes)):
        if not name:
            continue
        dead_set = dead_device_names_by_type.get(int(code))
        if dead_set and name in dead_set:
            matched[pos] = True
            if dead_device_scales_by_type:
                scale_map = dead_device_scales_by_type.get(int(code))
                if scale_map:
                    sc = scale_map.get(name)
                    if isinstance(sc, (tuple, list)) and len(sc) >= 2:
                        if mt in (MEAS_TYPE_V_THIRD, MEAS_TYPE_I_THIRD) and len(sc) >= 3:
                            sc_sel = sc[2]
                        elif mt in (MEAS_TYPE_V_TO, MEAS_TYPE_I_TO, MEAS_TYPE_V_DC, MEAS_TYPE_I_DC):
                            sc_sel = sc[1]
                        else:
                            sc_sel = sc[0]
                        if sc_sel is None or not (math.isfinite(float(sc_sel)) and abs(float(sc_sel)) > 1e-12):
                            sc_sel = next(
                                (float(v) for v in sc if v is not None and math.isfinite(float(v)) and abs(float(v)) > 1e-12),
                                None,
                            )
                        sc = sc_sel
                    if sc is not None and math.isfinite(float(sc)) and abs(float(sc)) > 1e-12:
                        scales[pos] = abs(float(sc))
    return matched, scales


def _resolve_dead_current_unit_factors(dead_current_unit_factor) -> Tuple[float, float]:
    """解析死岛电流单位换算系数，支持统一标量或 (ac_factor, dc_factor) 二元组。"""
    if isinstance(dead_current_unit_factor, (tuple, list)) and len(dead_current_unit_factor) >= 2:
        ac_f = float(dead_current_unit_factor[0])
        dc_f = float(dead_current_unit_factor[1])
    else:
        ac_f = float(dead_current_unit_factor)
        dc_f = ac_f
    if not (math.isfinite(ac_f) and ac_f > 0.0):
        ac_f = 1.0e-3
    if not (math.isfinite(dc_f) and dc_f > 0.0):
        dc_f = ac_f
    return ac_f, dc_f


def prefilter_electric_measurements(
    table: MeasurementTable,
    params: object,
    *,
    available_mask: Optional[np.ndarray] = None,
    raw_values: Optional[np.ndarray] = None,
    dead_device_names_by_type: Optional[Mapping[int, Set[str]]] = None,
    dead_device_scales_by_type: Optional[Mapping[int, Mapping[str, float]]] = None,
    dead_row_mask: Optional[np.ndarray] = None,
    dead_power_scale: float = 1.0,
    dead_current_unit_factor: float = 1.0e-3,
    side: str = "ac",
    row_subset_mask: Optional[np.ndarray] = None,
    reasons: Optional[np.ndarray] = None,
    device_limits_lookup: Optional[Mapping[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]] = None,
    values_already_pu: Optional[bool] = None,
    allow_pseudo: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """对电侧（AC / DC / Hybrid）标幺化后量测表执行统一预过滤。

    返回 ``(invalidated_mask, reasons)``：
    - ``invalidated_mask`` 为本次预过滤新置为不可用的布尔掩码；
    - ``reasons`` 为整张表对应的逐行预过滤原因字符串数组，并挂接至 ``table.prefilter_reason``。
    """
    value = np.asarray(table.value, dtype=np.float64)
    if not (isinstance(table.valid, np.ndarray) and table.valid.dtype == np.bool_):
        table.valid = np.asarray(table.valid, dtype=bool)
    valid = table.valid
    weight = np.asarray(table.weight, dtype=np.float64)
    status = measurement_table_status_code(table)
    n_rows = int(value.size)

    if reasons is None:
        reasons = ensure_prefilter_reason_array(table)
    else:
        setattr(table, "prefilter_reason", reasons)

    invalidated = np.zeros(n_rows, dtype=bool)
    if n_rows == 0:
        return invalidated, reasons

    scope = np.ones(n_rows, dtype=bool) if row_subset_mask is None else np.asarray(row_subset_mask, dtype=bool)
    raw_dt = getattr(table, "device_type_code", None)
    dt_code = np.zeros(n_rows, dtype=np.int16) if raw_dt is None else np.asarray(raw_dt, dtype=np.int16)
    raw_mt = getattr(table, "meas_type_code", None)
    mt_code = np.zeros(n_rows, dtype=np.int16) if raw_mt is None else np.asarray(raw_mt, dtype=np.int16)
    raw_val_arr = value if raw_values is None else np.asarray(raw_values, dtype=np.float64)

    # 0. 硬规则：交流电力系统所有相角量测一律不参与状态估计（始终生效，不受预过滤开关控制）
    ang_arr = getattr(table, "angle_mask", None)
    ac_angle_hit = scope & (mt_code == MEAS_TYPE_AC_ANGLE_IGNORED)
    if ang_arr is not None and int(np.asarray(ang_arr).size) == n_rows:
        ac_angle_hit = ac_angle_hit | (scope & np.asarray(ang_arr, dtype=bool))
    mt_names_col = getattr(table, "meas_type", None)
    if mt_names_col is not None and int(np.asarray(mt_names_col).size) == n_rows:
        unresolved_ang = scope & (~ac_angle_hit) & (mt_code <= 0)
        if np.any(unresolved_ang):
            u_rows = np.flatnonzero(unresolved_ang)
            mt_obj = np.asarray(mt_names_col, dtype=object)
            hit_u = np.fromiter(
                (
                    (mt_obj[int(r)] is not None)
                    and (str(mt_obj[int(r)]).strip().upper() in _AC_ANGLE_MEAS_NAMES_SET)
                    for r in u_rows
                ),
                dtype=bool,
                count=u_rows.size,
            )
            if np.any(hit_u):
                ac_angle_hit[u_rows[hit_u]] = True
    if np.any(ac_angle_hit):
        was_valid_ang = ac_angle_hit & valid
        if np.any(was_valid_ang):
            valid[was_valid_ang] = False
            invalidated[was_valid_ang] = True
        status[ac_angle_hit] = MEAS_STATUS_INVALID
        set_prefilter_reasons(reasons, ac_angle_hit, REASON_UNSUPPORTED_ANGLE)

    # 1. 规则一：原始量测状态本身不正常（status != 0）一律不参与估计（allow_pseudo=True 时豁免内部伪量测）
    if allow_pseudo:
        non_normal_status = scope & (status != MEAS_STATUS_NORMAL) & (status != MEAS_STATUS_PSEUDO)
    else:
        non_normal_status = scope & (status != MEAS_STATUS_NORMAL)
    # 明确异常状态（status != 0 且（原 valid=True 或状态码不是默认 1/INVALID））记录为 abnormal_status
    explicit_abnormal = non_normal_status & (valid | (status != MEAS_STATUS_INVALID))
    if np.any(explicit_abnormal):
        set_prefilter_reasons(reasons, explicit_abnormal, REASON_ABNORMAL_STATUS)
    still_valid_abnormal = non_normal_status & valid
    if np.any(still_valid_abnormal):
        valid[still_valid_abnormal] = False
        invalidated[still_valid_abnormal] = True

    # 原始 valid=False 且未标注原因的量测保持 invalid，并同步 status_code=INVALID 消除 valid=False/status=0 矛盾态
    raw_invalid_no_reason = scope & (~valid) & (reasons == "")
    if np.any(raw_invalid_no_reason):
        raw_norm_inv = raw_invalid_no_reason & (status == MEAS_STATUS_NORMAL)
        if np.any(raw_norm_inv):
            status[raw_norm_inv] = MEAS_STATUS_INVALID
        set_prefilter_reasons(reasons, raw_invalid_no_reason, REASON_INVALID)

    # 2. 权重非有限或 <= 0
    bad_weight_nonfinite = scope & valid & (~np.isfinite(weight))
    if np.any(bad_weight_nonfinite):
        valid[bad_weight_nonfinite] = False
        status[bad_weight_nonfinite] = MEAS_STATUS_INVALID
        invalidated[bad_weight_nonfinite] = True
        set_prefilter_reasons(reasons, bad_weight_nonfinite, REASON_NONFINITE_VALUE)

    zero_weight = scope & valid & np.isfinite(weight) & (weight <= 0.0)
    if np.any(zero_weight):
        valid[zero_weight] = False
        status[zero_weight] = MEAS_STATUS_INVALID
        invalidated[zero_weight] = True
        set_prefilter_reasons(reasons, zero_weight, REASON_ZERO_WEIGHT)

    enable_pf = bool(getattr(params, "enable_measurement_prefilter", True)) if params is not None else True
    dead_tol = float(getattr(params, "prefilter_dead_island_zero_tol", 1e-3)) if params is not None else 1e-3
    if not math.isfinite(dead_tol) or dead_tol < 0.0:
        dead_tol = 0.0

    # 3. 规则三：死岛 / 停运设备检查（仅针对当前状态正常且有正权重的不可用行）
    active_candidate = scope & valid & (weight > 0.0)
    if available_mask is not None:
        avail = np.asarray(available_mask, dtype=bool)
        unavail_cand = active_candidate & (~avail)
    else:
        unavail_cand = np.zeros(n_rows, dtype=bool)

    if dead_row_mask is not None:
        unavail_cand = unavail_cand | (active_candidate & np.asarray(dead_row_mask, dtype=bool))

    if np.any(unavail_cand):
        cand_rows = np.flatnonzero(unavail_cand)
        dead_hit = np.zeros(cand_rows.size, dtype=bool)
        dead_scales = np.ones(cand_rows.size, dtype=np.float64)
        if dead_row_mask is not None:
            dead_hit |= np.asarray(dead_row_mask, dtype=bool)[cand_rows]
        if dead_device_names_by_type:
            name_hit, name_scales = match_dead_island_rows(
                table,
                cand_rows,
                dt_code,
                dead_device_names_by_type,
                dead_device_scales_by_type,
            )
            dead_hit |= name_hit
            dead_scales = np.where(name_hit, name_scales, dead_scales)

        if np.any(dead_hit):
            d_rows = cand_rows[dead_hit]
            d_mtypes = mt_code[d_rows]
            d_raw = raw_val_arr[d_rows]
            # 对死岛/停运设备：若值已标幺化则不再重复除以基准；否则电压按 V_base、功率按 S_base、电流按 I_base 归一
            already_pu = (
                bool(values_already_pu)
                if values_already_pu is not None
                else ((raw_values is None) and bool(getattr(table, "normalized", False)))
            )
            d_scales = np.ones(d_rows.size, dtype=np.float64)
            if not already_pu:
                v_base_dead = dead_scales[dead_hit]
                is_v = np.isin(d_mtypes, _ELECTRIC_VOLTAGE_CODES)
                if np.any(is_v):
                    d_scales[is_v] = v_base_dead[is_v]
                p_scale_ok = math.isfinite(float(dead_power_scale)) and abs(float(dead_power_scale)) > 1e-12
                is_p = np.isin(d_mtypes, _ELECTRIC_POWER_CODES)
                if np.any(is_p) and p_scale_ok:
                    d_scales[is_p] = abs(float(dead_power_scale))
                is_i = np.isin(d_mtypes, _ELECTRIC_CURRENT_CODES)
                if np.any(is_i) and p_scale_ok:
                    vb_i = np.abs(v_base_dead[is_i])
                    is_dc_dev = np.isin(dt_code[d_rows[is_i]], _DC_DEVICE_CODES) | (
                        d_mtypes[is_i] == MEAS_TYPE_I_DC
                    )
                    ac_i_fac, dc_i_fac = _resolve_dead_current_unit_factors(dead_current_unit_factor)
                    i_fac = np.where(is_dc_dev, dc_i_fac, ac_i_fac)
                    denom_i = np.where(is_dc_dev, vb_i, math.sqrt(3.0) * vb_i)
                    i_base = np.where(denom_i > 1e-12, (abs(float(dead_power_scale)) * i_fac) / np.where(denom_i > 1e-12, denom_i, 1.0), 1.0)
                    d_scales[is_i] = i_base
            d_norm = np.divide(d_raw, d_scales, out=d_raw.copy(), where=np.abs(d_scales) > 1e-12)
            # 电压/功率/电流若明显不为 0（或非有限）则标 dead_island_nonzero，否则标 dead_island
            nonzero_dead = (~np.isfinite(d_norm)) | (np.abs(d_norm) > dead_tol)
            if enable_pf and np.any(nonzero_dead):
                nz_mask = np.zeros(n_rows, dtype=bool)
                nz_mask[d_rows[nonzero_dead]] = True
                set_prefilter_reasons(reasons, nz_mask, REASON_DEAD_ISLAND_NONZERO)
            zero_dead_rows = d_rows[~nonzero_dead] if enable_pf else d_rows
            if zero_dead_rows.size:
                zd_mask = np.zeros(n_rows, dtype=bool)
                zd_mask[zero_dead_rows] = True
                set_prefilter_reasons(reasons, zd_mask, REASON_DEAD_ISLAND)

        valid[cand_rows] = False
        status[cand_rows] = MEAS_STATUS_INVALID
        invalidated[cand_rows] = True
        set_prefilter_reasons(reasons, unavail_cand, REASON_INVALID)

    # 4. 非有限量测值检查（始终生效，杜绝 NaN/Inf 污染求解矩阵）
    processable = scope & valid & (weight > 0.0)
    if not np.any(processable):
        return invalidated, reasons

    nonfinite = processable & (~np.isfinite(value))
    if np.any(nonfinite):
        valid[nonfinite] = False
        status[nonfinite] = MEAS_STATUS_INVALID
        invalidated[nonfinite] = True
        set_prefilter_reasons(reasons, nonfinite, REASON_NONFINITE_VALUE)
        processable = processable & (~nonfinite)

    if not enable_pf or not np.any(processable):
        return invalidated, reasons

    # 5. 规则二：物理上下限检查（全部限值从 params 动态读取，无硬编码）
    v_min = _opt_finite_limit(params, "prefilter_voltage_min_pu")
    v_max = _opt_finite_limit(params, "prefilter_voltage_max_pu")
    if v_min is not None or v_max is not None:
        v_mask = processable & np.isin(mt_code, _ELECTRIC_VOLTAGE_CODES)
        if np.any(v_mask):
            v_rows = np.flatnonzero(v_mask)
            v_bad = _check_bounds_violation(value[v_rows], v_min, v_max)
            if np.any(v_bad):
                bad_rows = v_rows[v_bad]
                valid[bad_rows] = False
                status[bad_rows] = MEAS_STATUS_INVALID
                invalidated[bad_rows] = True
                bad_mask = np.zeros(n_rows, dtype=bool)
                bad_mask[bad_rows] = True
                set_prefilter_reasons(reasons, bad_mask, REASON_VOLTAGE_OUT_OF_RANGE)
                processable[bad_rows] = False

    p_min = _opt_finite_limit(params, "prefilter_power_min_pu")
    p_max = _opt_finite_limit(params, "prefilter_power_max_pu")
    if p_min is not None or p_max is not None:
        p_mask = processable & np.isin(mt_code, _ELECTRIC_POWER_CODES)
        if np.any(p_mask):
            p_rows = np.flatnonzero(p_mask)
            p_bad = _check_bounds_violation(value[p_rows], p_min, p_max)
            if np.any(p_bad):
                bad_rows = p_rows[p_bad]
                valid[bad_rows] = False
                status[bad_rows] = MEAS_STATUS_INVALID
                invalidated[bad_rows] = True
                bad_mask = np.zeros(n_rows, dtype=bool)
                bad_mask[bad_rows] = True
                set_prefilter_reasons(reasons, bad_mask, REASON_POWER_OUT_OF_RANGE)
                processable[bad_rows] = False

    i_ac_min = _opt_finite_limit(params, "prefilter_ac_current_min_pu")
    i_dc_min = _opt_finite_limit(params, "prefilter_dc_current_min_pu")
    i_max = _opt_finite_limit(params, "prefilter_current_max_pu")
    if i_ac_min is not None or i_dc_min is not None or i_max is not None:
        i_mask = processable & np.isin(mt_code, _ELECTRIC_CURRENT_CODES)
        if np.any(i_mask):
            if side == "dc":
                dc_curr = i_mask
                ac_curr = np.zeros(n_rows, dtype=bool)
            elif side == "ac":
                ac_curr = i_mask
                dc_curr = np.zeros(n_rows, dtype=bool)
            else:
                is_dc_curr = (mt_code == MEAS_TYPE_I_DC) | (
                    np.isin(dt_code, _DC_DEVICE_CODES) & (mt_code != MEAS_TYPE_I_AC)
                )
                dc_curr = i_mask & is_dc_curr
                ac_curr = i_mask & (~is_dc_curr)

            if np.any(ac_curr) and (i_ac_min is not None or i_max is not None):
                rows_ac = np.flatnonzero(ac_curr)
                vals_ac = value[rows_ac]
                # 轻载交流馈线电流幅值接近 0 时，正常零点加性高斯噪声会产生微弱负读数（如 -0.002 p.u.）。
                # 当使用默认非负下界 (i_ac_min == 0.0) 且表内交流电流整体处于轻载零点分布
                # （中位幅值 <= 0.05 p.u. 且至少 20% 存在 [0, 0.02] p.u. 正常极轻载电流）时，
                # 对 [-0.02, 0.0) 内的微弱零点负噪声原位钳位至 0.0 保留参与 WLS，仅拦截 < -0.02 p.u. 负电流粗差；
                # 对重载高压网的孤立负电流仍严格按 < 0.0 拦截。
                eff_i_ac_min = i_ac_min
                if i_ac_min is not None and i_ac_min == 0.0:
                    fin_ac = vals_ac[np.isfinite(vals_ac)]
                    if (
                        fin_ac.size > 0
                        and float(np.median(np.abs(fin_ac))) <= 0.05
                        and int(np.count_nonzero((fin_ac >= 0.0) & (fin_ac <= 0.02))) >= max(1, int(0.20 * fin_ac.size))
                    ):
                        eff_i_ac_min = -0.02
                        tiny_neg = np.isfinite(vals_ac) & (vals_ac < 0.0) & (vals_ac >= eff_i_ac_min)
                        if np.any(tiny_neg):
                            tiny_rows = rows_ac[tiny_neg]
                            if value.flags.writeable:
                                value[tiny_rows] = 0.0
                            else:
                                table.value = np.array(value, dtype=np.float64, copy=True)
                                value = table.value
                                value[tiny_rows] = 0.0
                            vals_ac = value[rows_ac]
                bad_ac = _check_bounds_violation(vals_ac, eff_i_ac_min, i_max)
                if np.any(bad_ac):
                    bad_rows = rows_ac[bad_ac]
                    valid[bad_rows] = False
                    status[bad_rows] = MEAS_STATUS_INVALID
                    invalidated[bad_rows] = True
                    bad_mask = np.zeros(n_rows, dtype=bool)
                    bad_mask[bad_rows] = True
                    set_prefilter_reasons(reasons, bad_mask, REASON_CURRENT_OUT_OF_RANGE)
                    processable[bad_rows] = False

            if np.any(dc_curr) and (i_dc_min is not None or i_max is not None):
                rows_dc = np.flatnonzero(dc_curr)
                bad_dc = _check_bounds_violation(value[rows_dc], i_dc_min, i_max)
                if np.any(bad_dc):
                    bad_rows = rows_dc[bad_dc]
                    valid[bad_rows] = False
                    status[bad_rows] = MEAS_STATUS_INVALID
                    invalidated[bad_rows] = True
                    bad_mask = np.zeros(n_rows, dtype=bool)
                    bad_mask[bad_rows] = True
                    set_prefilter_reasons(reasons, bad_mask, REASON_CURRENT_OUT_OF_RANGE)
                    processable[bad_rows] = False

    # 6. 规则六：设备状态限值超倍预过滤（超过设备对应上下限区间系数则置为设备越限排除）
    dev_limit_factor = resolve_device_limit_factor(params)
    if dev_limit_factor is not None and device_limits_lookup and np.any(processable):
        dev_exceeded = _apply_device_limits_lookup(
            values=value,
            processable=processable,
            dt_code=dt_code,
            mt_code=mt_code,
            device_pos=getattr(table, "device_pos", None),
            device_limits_lookup=device_limits_lookup,
            factor=dev_limit_factor,
        )
        if np.any(dev_exceeded):
            valid[dev_exceeded] = False
            status[dev_exceeded] = MEAS_STATUS_INVALID
            invalidated[dev_exceeded] = True
            set_prefilter_reasons(reasons, dev_exceeded, REASON_DEVICE_LIMIT_EXCEEDED)
            processable[dev_exceeded] = False

    # 7. 规则七：跨测点轻量物理一致性预过滤（同母线多表电压极端冲突 & DC 端口 |P - V*I| 极端矛盾）
    if bool(getattr(params, "enable_cross_measurement_prefilter", False)) and np.any(processable):
        apply_electric_cross_measurement_prefilter(
            table=table,
            params=params,
            side=side,
            processable=processable,
            invalidated=invalidated,
            reasons=reasons,
        )

    return invalidated, reasons


def apply_electric_cross_measurement_prefilter(
    *,
    table: MeasurementTable,
    params: object,
    side: str,
    processable: np.ndarray,
    invalidated: np.ndarray,
    reasons: np.ndarray,
) -> Tuple[int, int]:
    """电侧跨测点轻量物理预过滤（就地更新 table.valid / status / processable / invalidated / reasons）。

    仅在满足严格多表多数派或极端标称矛盾条件时精准剔除离群坏表，避免误杀高噪声健康量测或破坏可观测性：
    1. 同母线多传感器电压极端打架（|V - V_med| > tol，或双表极端冲突且一方在常规 [0.75, 1.25] 区间内）；
    2. DC 端口同设备同时存在 (P, V, I) 实测且 |P - V*I| 远超相对/绝对双重容差时的极端离群表拦截。

    返回 ``(n_voltage_conflict, n_dc_pvi_inconsistent)``。
    """
    n_rows = int(table.idx.size)
    if n_rows == 0 or not np.any(processable):
        return 0, 0
    raw_dt_c = getattr(table, "device_type_code", None)
    raw_mt_c = getattr(table, "meas_type_code", None)
    if raw_dt_c is None or raw_mt_c is None:
        return 0, 0
    dt_code = np.asarray(raw_dt_c, dtype=np.int16)
    mt_code = np.asarray(raw_mt_c, dtype=np.int16)
    value = np.asarray(table.value, dtype=np.float64)
    weight = np.asarray(table.weight, dtype=np.float64)
    valid = table.valid
    status = measurement_table_status_code(table)
    dev_pos = getattr(table, "device_pos", None)
    if dev_pos is None or int(np.asarray(dev_pos).size) != n_rows:
        return 0, 0
    dp_arr = np.asarray(dev_pos, dtype=np.int64)
    # 仅针对常规实测行（排除高权物理等式约束与非正常状态）
    real_ok = processable & (status == MEAS_STATUS_NORMAL) & (dp_arr >= 0) & np.isfinite(value) & (weight <= 1.0e5)
    if not np.any(real_ok):
        return 0, 0

    n_v_drop = 0
    n_pvi_drop = 0

    # 7a. 同母线多传感器电压极端打架
    v_tol = _opt_finite_limit(params, "prefilter_voltage_conflict_pu")
    if v_tol is not None and v_tol > 0.0:
        node_v_mask = real_ok & (mt_code == MEAS_TYPE_V) & (
            (dt_code == DEVICE_TYPE_ACNode) | (dt_code == DEVICE_TYPE_DCNode)
        )
        v_rows = np.flatnonzero(node_v_mask)
        if v_rows.size >= 2:
            keys = dt_code[v_rows].astype(np.int64) * 10_000_000 + dp_arr[v_rows]
            order = np.argsort(keys, kind="mergesort")
            s_keys = keys[order]
            s_rows = v_rows[order]
            # 仅遍历重复键分组（每组 >= 2 台独立电压表）
            if np.any(s_keys[1:] == s_keys[:-1]):
                split_idx = np.flatnonzero(s_keys[1:] != s_keys[:-1]) + 1
                starts = np.concatenate(([0], split_idx))
                ends = np.concatenate((split_idx, [s_keys.size]))
                bad_v_rows = []
                for a, b in zip(starts.tolist(), ends.tolist()):
                    k = b - a
                    if k < 2:
                        continue
                    g_rows = s_rows[a:b]
                    g_vals = value[g_rows]
                    if k >= 3:
                        v_med = float(np.median(g_vals))
                        dev = np.abs(g_vals - v_med)
                        outliers = np.flatnonzero(dev > v_tol)
                        # 仅当存在明确多数派（离群数 < k/2）时剔除离群表；
                        # 同时增加标称健康带守卫：若中位数本身落出 [0.75, 1.25]，严禁反杀落在健康带内的孤立正常表
                        if 0 < outliers.size < (k / 2.0):
                            med_healthy = 0.75 <= v_med <= 1.25
                            for oi in outliers.tolist():
                                if med_healthy or not (0.75 <= float(g_vals[oi]) <= 1.25):
                                    bad_v_rows.append(int(g_rows[oi]))
                    else:
                        # k == 2：仅当差值超 tol，且其中 1 台处于健康标称带 [0.75, 1.25]、另 1 台偏离 1.0 超过 max(0.45, tol) 时剔除后者
                        v0, v1 = float(g_vals[0]), float(g_vals[1])
                        if abs(v0 - v1) > v_tol:
                            ok0 = 0.75 <= v0 <= 1.25
                            ok1 = 0.75 <= v1 <= 1.25
                            far_thr = max(0.45, float(v_tol))
                            if ok0 and (not ok1) and abs(v1 - 1.0) > far_thr:
                                bad_v_rows.append(int(g_rows[1]))
                            elif ok1 and (not ok0) and abs(v0 - 1.0) > far_thr:
                                bad_v_rows.append(int(g_rows[0]))
                if bad_v_rows:
                    b_arr = np.asarray(bad_v_rows, dtype=np.intp)
                    valid[b_arr] = False
                    status[b_arr] = MEAS_STATUS_INVALID
                    invalidated[b_arr] = True
                    b_mask = np.zeros(n_rows, dtype=bool)
                    b_mask[b_arr] = True
                    set_prefilter_reasons(reasons, b_mask, REASON_CROSS_SENSOR_CONFLICT)
                    processable[b_arr] = False
                    real_ok[b_arr] = False
                    n_v_drop = int(b_arr.size)

    # 7b. DC 端口 |P - V * I| 极端矛盾预检（仅针对含直流端口的网络）
    pvi_rel = _opt_finite_limit(params, "prefilter_dc_pvi_rel_tol")
    pvi_abs = _opt_finite_limit(params, "prefilter_dc_pvi_abs_tol")
    v_min_pu = _opt_finite_limit(params, "prefilter_voltage_min_pu")
    v_max_pu = _opt_finite_limit(params, "prefilter_voltage_max_pu")
    if side != "ac" and pvi_rel is not None and pvi_abs is not None and pvi_rel > 0.0 and pvi_abs > 0.0:
        # (device_type_code, P_code, V_codes, I_code) —— 覆盖直流支路、零阻支路、断路器、DCDC、电源、负荷与 VSC 直流端
        dc_port_specs = (
            (DEVICE_TYPE_DCBranch, MEAS_TYPE_P_FROM, (MEAS_TYPE_V_FROM,), MEAS_TYPE_I_FROM),
            (DEVICE_TYPE_DCBranch, MEAS_TYPE_P_TO, (MEAS_TYPE_V_TO,), MEAS_TYPE_I_TO),
            (DEVICE_TYPE_DCZeroBranch, MEAS_TYPE_P_FROM, (MEAS_TYPE_V_FROM,), MEAS_TYPE_I_FROM),
            (DEVICE_TYPE_DCZeroBranch, MEAS_TYPE_P_TO, (MEAS_TYPE_V_TO,), MEAS_TYPE_I_TO),
            (DEVICE_TYPE_DCBreak, MEAS_TYPE_P_FROM, (MEAS_TYPE_V_FROM,), MEAS_TYPE_I_FROM),
            (DEVICE_TYPE_DCBreak, MEAS_TYPE_P_TO, (MEAS_TYPE_V_TO,), MEAS_TYPE_I_TO),
            (DEVICE_TYPE_DCSwitch, MEAS_TYPE_P_FROM, (MEAS_TYPE_V_FROM,), MEAS_TYPE_I_FROM),
            (DEVICE_TYPE_DCSwitch, MEAS_TYPE_P_TO, (MEAS_TYPE_V_TO,), MEAS_TYPE_I_TO),
            (DEVICE_TYPE_DCDCConverter, MEAS_TYPE_P_FROM, (MEAS_TYPE_V_FROM,), MEAS_TYPE_I_FROM),
            (DEVICE_TYPE_DCDCConverter, MEAS_TYPE_P_TO, (MEAS_TYPE_V_TO,), MEAS_TYPE_I_TO),
            (DEVICE_TYPE_DCGenerator, MEAS_TYPE_P_GEN, (MEAS_TYPE_V_GEN,), MEAS_TYPE_I_GEN),
            (DEVICE_TYPE_DCLoad, MEAS_TYPE_P_LOAD, (MEAS_TYPE_V_LOAD,), MEAS_TYPE_I_LOAD),
            (DEVICE_TYPE_DCACConverter, MEAS_TYPE_P_DC, (MEAS_TYPE_V_DC,), MEAS_TYPE_I_DC),
        )
        bad_pvi_rows: List[int] = []
        for dt_c, p_mt, v_mts, i_mt in dc_port_specs:
            m_dt = real_ok & (dt_code == dt_c)
            if not np.any(m_dt):
                continue
            p_rows = np.flatnonzero(m_dt & (mt_code == p_mt))
            i_rows = np.flatnonzero(m_dt & (mt_code == i_mt))
            if p_rows.size == 0 or i_rows.size == 0:
                continue
            v_m = np.zeros(n_rows, dtype=bool)
            for vm_c in v_mts:
                v_m |= m_dt & (mt_code == vm_c)
            v_rows = np.flatnonzero(v_m)
            if v_rows.size == 0:
                continue
            # 按 device_pos 分组列表（保留同端口全部冗余表，中位数锚定杜绝末行坏表覆盖误杀）
            p_by_dev: Dict[int, List[int]] = {}
            for r in p_rows.tolist():
                p_by_dev.setdefault(int(dp_arr[r]), []).append(int(r))
            v_by_dev: Dict[int, List[int]] = {}
            for r in v_rows.tolist():
                v_by_dev.setdefault(int(dp_arr[r]), []).append(int(r))
            i_by_dev: Dict[int, List[int]] = {}
            for r in i_rows.tolist():
                i_by_dev.setdefault(int(dp_arr[r]), []).append(int(r))

            for d_id, i_list in i_by_dev.items():
                p_list = p_by_dev.get(d_id)
                v_list = v_by_dev.get(d_id)
                if not p_list or not v_list:
                    continue
                p_med = float(np.median(value[p_list]))
                v_med = float(np.median(value[v_list]))
                i_med = float(np.median(value[i_list]))
                vi_med = v_med * i_med
                err = abs(p_med - vi_med)
                scale = max(abs(p_med), abs(vi_med))
                tol = max(float(pvi_rel) * scale, float(pvi_abs))
                if err <= tol:
                    continue
                # 1) 电压明确超出合理内窗（取配置界与 [0.55, 1.45] 的交集防配置界过宽使检查失效；防止把坏电压引发的 P != V*I 归咎于健康功率表）
                v_lo_chk = max(0.55, float(v_min_pu)) if v_min_pu is not None else 0.55
                v_hi_chk = min(1.45, float(v_max_pu)) if v_max_pu is not None else 1.45
                if v_lo_chk >= v_hi_chk:
                    v_lo_chk, v_hi_chk = 0.55, 1.45
                v_bad = [r_v for r_v in v_list if (float(value[r_v]) < v_lo_chk or float(value[r_v]) > v_hi_chk)]
                if v_bad:
                    bad_pvi_rows.extend(v_bad)
                    continue
                # 2) 若某端归零（<= abs_tol）而另一端非零，数学上无法仅靠单端口区分究竟是 P 坏还是 I 坏，
                #    禁止反杀健康的非零端，交由全网 BDR 结合拓扑潮流辨识
                if min(abs(p_med), abs(vi_med)) <= float(pvi_abs):
                    continue
                # 3) 两端均显著非零且存在极端倍率（>5x）：仅剔除幅值更极端的尖峰端；
                #    若仅是幅值相近的异号冲突（如功率或电流表反接），单端口不可辨识，交由下游全网 BDR 利用网络冗余精判
                if abs(p_med) > 5.0 * abs(vi_med):
                    bad_pvi_rows.extend([r_p for r_p in p_list if abs(float(value[r_p])) > 5.0 * abs(vi_med)])
                elif abs(vi_med) > 5.0 * abs(p_med):
                    bad_pvi_rows.extend([r_i for r_i in i_list if abs(v_med * float(value[r_i])) > 5.0 * abs(p_med)])
        if bad_pvi_rows:
            b_arr = np.asarray(sorted(set(bad_pvi_rows)), dtype=np.intp)
            valid[b_arr] = False
            status[b_arr] = MEAS_STATUS_INVALID
            invalidated[b_arr] = True
            b_mask = np.zeros(n_rows, dtype=bool)
            b_mask[b_arr] = True
            set_prefilter_reasons(reasons, b_mask, REASON_DC_PVI_INCONSISTENT)
            processable[b_arr] = False
            n_pvi_drop = int(b_arr.size)

    return n_v_drop, n_pvi_drop


def evaluate_fluid_measurement_prefilter(
    *,
    values: np.ndarray,
    weights: np.ndarray,
    raw_valid: np.ndarray,
    raw_status: np.ndarray,
    meas_type_code: np.ndarray,
    params: object,
    is_dead_or_inactive: Optional[np.ndarray] = None,
    device_type_code: Optional[np.ndarray] = None,
    device_pos: Optional[np.ndarray] = None,
    device_limits_lookup: Optional[Mapping[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]] = None,
    allow_pseudo: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """对流体域（Gas/Hydro/Heat/Steam）量测数组执行向量化预过滤。

    返回 ``(keep_mask, reasons)``，其中 ``keep_mask`` 仅表示通过状态、死岛、非有限值及物理上下限检查的掩码，
    调用方应与网络归属、设备匹配、支持类型掩码相与。
    """
    vals = np.asarray(values, dtype=np.float64)
    wgts = np.asarray(weights, dtype=np.float64)
    vld = np.asarray(raw_valid, dtype=bool)
    st = np.asarray(raw_status, dtype=np.int16)
    mt = np.asarray(meas_type_code, dtype=np.int16)
    n_rows = int(vals.size)
    reasons = np.full(n_rows, "", dtype=object)
    keep = np.ones(n_rows, dtype=bool)
    if n_rows == 0:
        return keep, reasons

    enable_pf = bool(getattr(params, "enable_measurement_prefilter", True)) if params is not None else True
    dead_tol = float(getattr(params, "prefilter_dead_island_zero_tol", 1e-3)) if params is not None else 1e-3
    if not math.isfinite(dead_tol) or dead_tol < 0.0:
        dead_tol = 0.0

    # 1. 状态非 0 检查（当 allow_pseudo=True 时放行伪量测状态码）
    if bool(allow_pseudo):
        abnormal = (st != MEAS_STATUS_NORMAL) & (st != MEAS_STATUS_PSEUDO)
    else:
        abnormal = st != MEAS_STATUS_NORMAL
    if np.any(abnormal):
        keep[abnormal] = False
        explicit_abn = abnormal & (vld | (st != MEAS_STATUS_INVALID))
        set_prefilter_reasons(reasons, explicit_abn, REASON_ABNORMAL_STATUS)
        set_prefilter_reasons(reasons, abnormal, REASON_INVALID)

    inv_mask = keep & (~vld)
    if np.any(inv_mask):
        keep[inv_mask] = False
        set_prefilter_reasons(reasons, inv_mask, REASON_INVALID)

    # 2. 权重检查
    nf_w = keep & (~np.isfinite(wgts))
    if np.any(nf_w):
        keep[nf_w] = False
        set_prefilter_reasons(reasons, nf_w, REASON_NONFINITE_VALUE)

    zw = keep & (wgts <= 0.0)
    if np.any(zw):
        keep[zw] = False
        set_prefilter_reasons(reasons, zw, REASON_ZERO_WEIGHT)

    # 3. 死岛 / 停运流体设备检查
    if is_dead_or_inactive is not None:
        dead_m = keep & np.asarray(is_dead_or_inactive, dtype=bool)
        if np.any(dead_m):
            keep[dead_m] = False
            if enable_pf:
                nz = dead_m & ((~np.isfinite(vals)) | (np.abs(vals) > dead_tol))
                set_prefilter_reasons(reasons, nz, REASON_DEAD_ISLAND_NONZERO)
            set_prefilter_reasons(reasons, dead_m, REASON_DEAD_ISLAND)

    # 4. 非有限量测值检查
    nf_v = keep & (~np.isfinite(vals))
    if np.any(nf_v):
        keep[nf_v] = False
        set_prefilter_reasons(reasons, nf_v, REASON_NONFINITE_VALUE)

    if not enable_pf or not np.any(keep):
        return keep, reasons

    # 5. 流体物理上下限检查（全部从 params 动态读取，统一按闭区间 [min, max] 判定）
    checks = (
        (_FLUID_PRESSURE_CODES, "prefilter_pressure_min", "prefilter_pressure_max", REASON_PRESSURE_OUT_OF_RANGE),
        (_FLUID_FLOW_CODES, "prefilter_flow_min", "prefilter_flow_max", REASON_FLOW_OUT_OF_RANGE),
        (_FLUID_TEMP_CODES, "prefilter_temperature_min", "prefilter_temperature_max", REASON_TEMPERATURE_OUT_OF_RANGE),
        (_FLUID_ENTHALPY_CODES, "prefilter_enthalpy_min", "prefilter_enthalpy_max", REASON_ENTHALPY_OUT_OF_RANGE),
        (_FLUID_HEAT_CODES, "prefilter_heat_min", "prefilter_heat_max", REASON_HEAT_OUT_OF_RANGE),
    )
    for code_set, min_attr, max_attr, reason_tag in checks:
        if code_set.size == 0:
            continue
        lo = _opt_finite_limit(params, min_attr)
        hi = _opt_finite_limit(params, max_attr)
        if lo is None and hi is None:
            continue
        group_mask = keep & np.isin(mt, code_set)
        if not np.any(group_mask):
            continue
        rows = np.flatnonzero(group_mask)
        bad = _check_bounds_violation(vals[rows], lo, hi)
        if np.any(bad):
            bad_rows = rows[bad]
            keep[bad_rows] = False
            bad_mask = np.zeros(n_rows, dtype=bool)
            bad_mask[bad_rows] = True
            set_prefilter_reasons(reasons, bad_mask, reason_tag)

    # 6. 流体设备状态限值超倍预过滤
    dev_limit_factor = resolve_device_limit_factor(params)
    if dev_limit_factor is not None and device_limits_lookup and device_type_code is not None and np.any(keep):
        dev_exceeded = _apply_device_limits_lookup(
            values=vals,
            processable=keep,
            dt_code=np.asarray(device_type_code, dtype=np.int16),
            mt_code=mt,
            device_pos=device_pos,
            device_limits_lookup=device_limits_lookup,
            factor=dev_limit_factor,
        )
        if np.any(dev_exceeded):
            keep[dev_exceeded] = False
            set_prefilter_reasons(reasons, dev_exceeded, REASON_DEVICE_LIMIT_EXCEEDED)

    # 7. 流体跨测点物理一致性预过滤（热网同节点供/回水温度严重倒挂 T_s < T_r - margin）
    if (
        bool(getattr(params, "enable_cross_measurement_prefilter", False))
        and device_type_code is not None
        and device_pos is not None
        and np.any(keep)
    ):
        apply_fluid_cross_measurement_prefilter(
            vals=vals,
            mt_code=mt,
            dt_code=np.asarray(device_type_code, dtype=np.int16),
            device_pos=np.asarray(device_pos, dtype=np.int64),
            keep=keep,
            reasons=reasons,
            params=params,
            raw_status=st,
            weights=wgts,
        )

    return keep, reasons


def apply_fluid_cross_measurement_prefilter(
    *,
    vals: np.ndarray,
    mt_code: np.ndarray,
    dt_code: np.ndarray,
    device_pos: np.ndarray,
    keep: np.ndarray,
    reasons: np.ndarray,
    params: object,
    raw_status: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
) -> int:
    """流体跨测点轻量物理预过滤：拦截热网同节点/同设备供水温度严重低于回水温度（T_s < T_r - margin）的倒挂坏表。

    利用全网有效供/回水通道中位数锚定，仅剔除偏离所属通道中位数更远的离群表（仅当双侧同时严重越过对侧中位数时才双剔），
    避免误删健康温度读数。返回剔除条数。
    """
    margin = _opt_finite_limit(params, "prefilter_heat_ts_tr_margin")
    if margin is None or margin < 0.0:
        return 0
    eff_margin = max(float(margin), 0.5)
    n_rows = int(vals.size)
    if n_rows < 2 or dt_code.size != n_rows or device_pos.size != n_rows:
        return 0
    # 对齐电侧与耦合侧守卫：仅对真实常规状态（MEAS_STATUS_NORMAL）且非高权物理约束（0 < w <= 1e5）测点做跨测点锚定与预删
    real_norm_mask = np.ones(n_rows, dtype=bool)
    if raw_status is not None and int(np.asarray(raw_status).size) == n_rows:
        real_norm_mask &= np.asarray(raw_status, dtype=np.int16) == MEAS_STATUS_NORMAL
    if weights is not None and int(np.asarray(weights).size) == n_rows:
        w_f = np.asarray(weights, dtype=np.float64)
        real_norm_mask &= np.isfinite(w_f) & (w_f > 0.0) & (w_f <= 1.0e5)
    ts_rows = np.flatnonzero(keep & real_norm_mask & (mt_code == MEAS_TYPE_T_SUPPLY) & (device_pos >= 0) & np.isfinite(vals))
    tr_rows = np.flatnonzero(keep & real_norm_mask & (mt_code == MEAS_TYPE_T_RETURN) & (device_pos >= 0) & np.isfinite(vals))
    if ts_rows.size == 0 or tr_rows.size == 0:
        return 0

    ts_med = float(np.median(vals[ts_rows]))
    tr_med = float(np.median(vals[tr_rows]))
    has_net_anchor = (ts_rows.size >= 2) and (tr_rows.size >= 2) and (ts_med > tr_med + eff_margin)
    # 建 O(k) 映射对齐同一 (dt_code, device_pos) 的供/回水温度
    tr_map: Dict[Tuple[int, int], List[int]] = {}
    for r_r in tr_rows.tolist():
        k = (int(dt_code[r_r]), int(device_pos[r_r]))
        tr_map.setdefault(k, []).append(r_r)

    bad_rows: List[int] = []
    for r_s in ts_rows.tolist():
        k = (int(dt_code[r_s]), int(device_pos[r_s]))
        r_r_list = tr_map.get(k)
        if not r_r_list:
            continue
        t_s = float(vals[r_s])
        for r_r in r_r_list:
            t_r = float(vals[r_r])
            if t_s < t_r - eff_margin:
                if has_net_anchor:
                    # 按与全网供/回水中位数的偏差精准识别离群通道
                    err_s = abs(t_s - ts_med)
                    err_r = abs(t_r - tr_med)
                    s_extreme = t_s < tr_med - eff_margin
                    r_extreme = t_r > ts_med + eff_margin
                    if s_extreme and r_extreme:
                        bad_rows.append(r_s)
                        bad_rows.append(r_r)
                    elif s_extreme and not r_extreme:
                        bad_rows.append(r_s)
                    elif r_extreme and not s_extreme:
                        bad_rows.append(r_r)
                    elif err_s > 2.5 * err_r and t_s < ts_med - max(15.0, eff_margin):
                        bad_rows.append(r_s)
                    elif err_r > 2.5 * err_s and t_r > tr_med + max(15.0, eff_margin):
                        bad_rows.append(r_r)
                else:
                    # 无全网供/回水中位数锚定时，优先依据参数配置的物理温区判断；
                    # 若未显式配置温限，先尝试用同网其他温度量测中位数推断温标（开尔文上限 1000 K 覆盖过热蒸汽），
                    # 若仍无外部锚定且处于摄氏/开尔文歧义区（0~220 vs 273.15~1000），跳过预筛交下游 BDR 辨识，避免反杀健康供水表。
                    t_cfg_lo = _opt_finite_limit(params, "prefilter_temperature_min")
                    t_cfg_hi = _opt_finite_limit(params, "prefilter_temperature_max")
                    if t_cfg_lo is None and t_cfg_hi is None:
                        other_t_mask = (
                            keep
                            & real_norm_mask
                            & np.isin(mt_code, (MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN))
                            & np.isfinite(vals)
                        )
                        other_t_mask[r_s] = False
                        other_t_mask[r_r] = False
                        if int(np.count_nonzero(other_t_mask)) >= 1:
                            t_scale_med = float(np.median(vals[other_t_mask]))
                            if 273.15 <= t_scale_med <= 1000.0:
                                lo_lim, hi_lim = 273.15, 1000.0
                            else:
                                lo_lim, hi_lim = 0.0, 220.0
                        else:
                            if (0.0 <= t_s <= 220.0) and (273.15 <= t_r <= 1000.0):
                                continue
                            if (273.15 <= t_s <= 1000.0) and (273.15 <= t_r <= 1000.0):
                                lo_lim, hi_lim = 273.15, 1000.0
                            else:
                                lo_lim, hi_lim = 0.0, 220.0
                    else:
                        lo_lim = float(t_cfg_lo) if t_cfg_lo is not None else -np.inf
                        hi_lim = float(t_cfg_hi) if t_cfg_hi is not None else np.inf
                    s_oob = (t_s < lo_lim) or (t_s > hi_lim)
                    r_oob = (t_r < lo_lim) or (t_r > hi_lim)
                    if s_oob and not r_oob:
                        bad_rows.append(r_s)
                    elif r_oob and not s_oob:
                        bad_rows.append(r_r)
    if not bad_rows:
        return 0
    b_arr = np.asarray(sorted(set(bad_rows)), dtype=np.intp)
    keep[b_arr] = False
    b_mask = np.zeros(n_rows, dtype=bool)
    b_mask[b_arr] = True
    set_prefilter_reasons(reasons, b_mask, REASON_HEAT_TEMP_INVERSION)
    return int(b_arr.size)


def prefilter_multi_energy_coupling_measurements(
    coupling_plans: Sequence[object],
    z_vec: np.ndarray,
    w_vec: np.ndarray,
    valid_vec: np.ndarray,
    status_vec: np.ndarray,
    params: object,
) -> Tuple[int, List[Tuple[int, str]]]:
    """多能耦合设备双端量测前置轻量物理预过滤（就地将极端冲突行置为 invalid 且 weight=0）。

    仅当开启 ``enable_measurement_prefilter`` 与 ``enable_cross_measurement_prefilter`` 时执行：
    1. 耦合受控端/从属端关联实测若含非有限值（NaN/Inf）立即拦截；
    2. 对线性功率/流量能量守恒耦合设备，若双端均存在常规有效实测且折算功率存在极端倍率冲突
       （``max(p1, p2) / min(p1, p2) > conflict_ratio``，默认 4.0）或大幅值异号冲突，
       参考设定值精准剔除离群一端，标记 ``REASON_COUPLING_CONFLICT``。
    """
    if (
        not coupling_plans
        or not bool(getattr(params, "enable_measurement_prefilter", True))
        or not bool(getattr(params, "enable_cross_measurement_prefilter", False))
    ):
        return 0, []
    ratio_thr = _opt_finite_limit(params, "prefilter_coupling_conflict_ratio")
    if ratio_thr is None or ratio_thr <= 1.0:
        return 0, []

    n_rows = int(z_vec.size)
    dropped: List[Tuple[int, str]] = []
    seen: Set[int] = set()

    def _drop_row(r_idx: int, reason: str) -> None:
        if r_idx in seen or r_idx < 0 or r_idx >= n_rows:
            return
        seen.add(r_idx)
        valid_vec[r_idx] = False
        status_vec[r_idx] = MEAS_STATUS_INVALID
        w_vec[r_idx] = 0.0
        dropped.append((r_idx, reason))

    def _valid_real_rows(rows_seq: Sequence[int]) -> List[int]:
        out: List[int] = []
        for r in rows_seq:
            ri = int(r)
            if 0 <= ri < n_rows and bool(valid_vec[ri]) and int(status_vec[ri]) == MEAS_STATUS_NORMAL:
                wi = float(w_vec[ri])
                if np.isfinite(wi) and 0.0 < wi <= 1.0e5:
                    if not np.isfinite(float(z_vec[ri])):
                        _drop_row(ri, REASON_NONFINITE_VALUE)
                    else:
                        out.append(ri)
        return out

    for plan in coupling_plans:
        c_rows = _valid_real_rows(getattr(plan, "controlled_measurement_rows", ()) or ())
        d_rows = _valid_real_rows(getattr(plan, "dependent_measurement_rows", ()) or ())
        if not c_rows or not d_rows:
            continue
        is_direct = (
            bool(getattr(plan, "electric_heat", False))
            or bool(getattr(plan, "gas_heat", False))
            or bool(getattr(plan, "hydrogen_electric", False))
            or bool(getattr(plan, "gas_electric", False))
            or bool(getattr(plan, "steam_electric", False))
            or bool(getattr(plan, "water_electric", False))
        )
        if is_direct:
            # 6 类直控耦合：仅当 plan 携带真实物理 coupling 参数时按真实换算方程校验一致性；
            # 若缺少物理系数（如极简桩对象）则安全跳过，杜绝错量纲比值误杀健康表
            cpl_obj = getattr(plan, "coupling", None)
            if cpl_obj is None:
                continue
            p_scale = float(getattr(plan, "power_scale", 0.0) or 0.0)
            ctrl_type = str(getattr(cpl_obj, "control_type", "") or "").upper()
            zc_vals = z_vec[c_rows]
            zd_vals = z_vec[d_rows]
            zc_med = float(np.median(zc_vals))
            zd_med = float(np.median(zd_vals))
            d_exp_from_c: Optional[float] = None
            sp_c = getattr(plan, "controlled_setpoint", None)
            has_sp_c = sp_c is not None and np.isfinite(float(sp_c)) and abs(float(sp_c)) > 1.0e-6
            d_exp_from_sp: Optional[float] = None
            if bool(getattr(plan, "hydrogen_electric", False)) or bool(getattr(plan, "gas_electric", False)) or bool(getattr(plan, "water_electric", False)):
                if bool(getattr(plan, "hydrogen_electric", False)):
                    coeff_d = getattr(cpl_obj, "hydrogen_electric_coeff", None)
                    dir_d = str(getattr(cpl_obj, "hydrogen_electric_direction", "") or "E2H").strip().upper() or "E2H"
                    e2f_tag = "E2H"
                elif bool(getattr(plan, "gas_electric", False)):
                    coeff_d = getattr(cpl_obj, "gas_electric_coeff", None)
                    dir_d = str(getattr(cpl_obj, "gas_electric_direction", "") or "E2G").strip().upper() or "E2G"
                    e2f_tag = "E2G"
                else:
                    coeff_d = getattr(cpl_obj, "water_electric_coeff", None)
                    dir_d = str(getattr(cpl_obj, "water_electric_direction", "") or "E2W").strip().upper() or "E2W"
                    e2f_tag = "E2W"
                if coeff_d is None or not np.isfinite(float(coeff_d)) or float(coeff_d) <= 0.0 or not np.isfinite(p_scale) or p_scale <= 0.0:
                    continue
                c_val_f = float(coeff_d)
                if ctrl_type == "P":
                    conv_gain = (p_scale * c_val_f) if dir_d == e2f_tag else (p_scale / c_val_f)
                elif ctrl_type == "FLOW":
                    conv_gain = (1.0 / (c_val_f * p_scale)) if dir_d == e2f_tag else (c_val_f / p_scale)
                else:
                    continue
                d_exp_from_c = abs(zc_med) * conv_gain
                if has_sp_c:
                    d_exp_from_sp = abs(float(sp_c)) * conv_gain
            elif bool(getattr(plan, "steam_electric", False)):
                coeff_s = getattr(cpl_obj, "steam_electric_coeff", None)
                dir_s = str(getattr(cpl_obj, "steam_electric_direction", "") or "E2S").strip().upper() or "E2S"
                if coeff_s is None or not np.isfinite(float(coeff_s)) or float(coeff_s) <= 0.0 or not np.isfinite(p_scale) or p_scale <= 0.0:
                    continue
                # 采用典型汽-凝结水比焓差或 plan 设定值参考（仅做大倍率极端冲突初筛）
                dh_kw_ref = max(2500.0 - float(getattr(plan, "condensate_enthalpy", 419.0) or 419.0), 500.0) / 3.6
                c_val_s = float(coeff_s)
                if ctrl_type == "P":
                    conv_gain = (p_scale * c_val_s / dh_kw_ref) if dir_s == "E2S" else (p_scale / (dh_kw_ref * c_val_s))
                elif ctrl_type == "FLOW":
                    conv_gain = (dh_kw_ref / (c_val_s * p_scale)) if dir_s == "E2S" else (dh_kw_ref * c_val_s / p_scale)
                else:
                    continue
                d_exp_from_c = abs(zc_med) * conv_gain
                if has_sp_c:
                    d_exp_from_sp = abs(float(sp_c)) * conv_gain
            else:
                # electric_heat / gas_heat 依赖实时热网流量与回温，前置仅拦截极端符号/明显越界异常
                continue
            if d_exp_from_c is None or not np.isfinite(d_exp_from_c):
                continue
            d_meas_abs = abs(zd_med)
            v_hi = max(d_exp_from_c, d_meas_abs)
            v_lo = min(d_exp_from_c, d_meas_abs)
            # 对直控物理换算采用更宽松的 1.5x 安全缓冲避免热焓/工况漂移误杀
            eff_dir_thr = max(float(ratio_thr), 4.0) * (1.5 if bool(getattr(plan, "steam_electric", False)) else 1.0)
            if v_hi <= 1.0e-2 or v_lo <= 1.0e-4 or (v_hi / v_lo) <= eff_dir_thr:
                continue
            if d_exp_from_sp is not None and np.isfinite(d_exp_from_sp) and d_exp_from_sp > 1.0e-4:
                err_c = abs(d_exp_from_c - d_exp_from_sp)
                err_d = abs(d_meas_abs - d_exp_from_sp)
                if err_c >= err_d:
                    # 仅剔除偏离参考设定值的异常表，避免多表冗余时连坐同端健康表
                    sp_ref = abs(float(sp_c))
                    bad_c = [
                        r_i for r_i in c_rows
                        if not np.isfinite(float(z_vec[r_i]))
                        or max(abs(float(z_vec[r_i])), sp_ref) / max(min(abs(float(z_vec[r_i])), sp_ref), 1.0e-6) > eff_dir_thr
                    ]
                    if bad_c:
                        for r_bad in bad_c:
                            _drop_row(r_bad, REASON_COUPLING_CONFLICT)
                else:
                    bad_d = [
                        r_i for r_i in d_rows
                        if not np.isfinite(float(z_vec[r_i]))
                        or max(abs(float(z_vec[r_i])), d_exp_from_sp) / max(min(abs(float(z_vec[r_i])), d_exp_from_sp), 1.0e-6) > eff_dir_thr
                    ]
                    if bad_d:
                        for r_bad in bad_d:
                            _drop_row(r_bad, REASON_COUPLING_CONFLICT)
            continue
        s1 = abs(float(getattr(plan, "t1_scale", 0.0) or 0.0))
        s2 = abs(float(getattr(plan, "t2_scale", 0.0) or 0.0))
        if not (np.isfinite(s1) and np.isfinite(s2) and s1 > 1.0e-12 and s2 > 1.0e-12):
            continue
        cpl_obj = getattr(plan, "coupling", None)
        raw_eta = getattr(cpl_obj, "efficiency", None) if cpl_obj is not None else None
        if raw_eta is None:
            eta = 1.0
        else:
            eta = abs(float(raw_eta))
            if not (np.isfinite(eta) and eta > 1.0e-6):
                continue
        # 精确对齐受控端与从属端对应的物理缩放与效率：|t2|*s2 == eta * |t1|*s1
        ctrl_is_t1 = (getattr(plan, "controlled", None) is getattr(plan, "t1", None)) or (
            getattr(plan, "controlled", None) is None
        )
        s_c = (s1 * eta) if ctrl_is_t1 else s2
        s_d = s2 if ctrl_is_t1 else (s1 * eta)
        # 多表按中位数聚合并优先比对设定值定位离群端（保留符号检出异号冲突，且多表冗余时仅删偏离参考值的异常表）
        zc_vals = z_vec[c_rows]
        zd_vals = z_vec[d_rows]
        p_c = float(np.median(np.abs(zc_vals))) * s_c
        p_d = float(np.median(np.abs(zd_vals))) * s_d
        p_hi = max(p_c, p_d)
        p_lo = min(p_c, p_d)
        if p_hi <= 1.0e-2:
            continue
        sp = getattr(plan, "controlled_setpoint", None)
        has_sp = sp is not None and np.isfinite(float(sp)) and abs(float(sp)) > 1.0e-6
        # 仅当双端幅值守恒(p_hi/p_lo<=1.5)且受控端与从属端方向符号自洽时，才认定为真实反向运行工况；
        # 若受控端相对设定值异号但从属端保持同向（如单端 CT/流量计极性反接），不得被幅值比自洽短路屏蔽！
        med_c_signed = float(np.median(zc_vals))
        med_d_signed = float(np.median(zd_vals))
        # 优先采用设备物理端口方向约定的 t1_dir_sign * t2_dir_sign 计算双端同异号基准；
        # 其次兼容显式 sign_relation；最后在无方向约定时退化由双端设定值推导
        t1_ds = getattr(plan, "t1_dir_sign", None)
        t2_ds = getattr(plan, "t2_dir_sign", None)
        if (
            t1_ds is not None
            and t2_ds is not None
            and np.isfinite(float(t1_ds))
            and np.isfinite(float(t2_ds))
            and float(t1_ds) != 0.0
            and float(t2_ds) != 0.0
        ):
            expected_sign_rel = 1.0 if (float(t1_ds) * float(t2_ds) >= 0.0) else -1.0
        else:
            raw_sign_rel = getattr(plan, "sign_relation", None)
            if raw_sign_rel is not None and np.isfinite(float(raw_sign_rel)) and float(raw_sign_rel) != 0.0:
                expected_sign_rel = 1.0 if float(raw_sign_rel) >= 0.0 else -1.0
            else:
                dep_sp = getattr(plan, "dependent_setpoint", None)
                has_dep_sp = dep_sp is not None and np.isfinite(float(dep_sp)) and abs(float(dep_sp)) > 1.0e-6
                if has_sp and has_dep_sp:
                    expected_sign_rel = 1.0 if (float(sp) * float(dep_sp) >= 0.0) else -1.0
                else:
                    expected_sign_rel = 1.0
        signs_consistent = (med_c_signed * med_d_signed * expected_sign_rel) > 0.0
        # 仅当双端测量符号本身违背设备端口方向约定时，才判定为单端极性反接；
        # 若双端符号一致（真实反向运行工况），即使因损耗导致幅值比略超 1.5 也不得误杀健康受控端！
        sign_conflict_ctrl = False
        sign_conflict_dep = False
        if has_sp and p_lo > 1.0e-2 and (not signs_consistent):
            sp_f = float(sp)
            expected_dep_sign_chk = (1.0 if sp_f > 0.0 else -1.0) * expected_sign_rel
            if med_c_signed * sp_f < 0.0 and abs(med_c_signed) * s_c > 0.1 * abs(sp_f) * s_c:
                sign_conflict_ctrl = True
            elif (
                med_c_signed == 0.0
                and (med_d_signed * expected_dep_sign_chk > 0.0)
                and bool(np.any((zc_vals * sp_f) < 0.0))
            ):
                # 受控端多表异号对冲归零且从属端与设定值同向时，精准识别受控端反极性坏表
                sign_conflict_ctrl = True
            elif med_c_signed * sp_f > 0.0:
                sign_conflict_dep = True
        if sign_conflict_ctrl and has_sp:
            sp_f = float(sp)
            for r_bad in c_rows:
                if float(z_vec[r_bad]) * sp_f < 0.0:
                    _drop_row(r_bad, REASON_COUPLING_CONFLICT)
        elif sign_conflict_dep and has_sp:
            expected_dep_sign = (1.0 if float(sp) > 0.0 else -1.0) * expected_sign_rel
            for r_bad in d_rows:
                if float(z_vec[r_bad]) * expected_dep_sign < 0.0:
                    _drop_row(r_bad, REASON_COUPLING_CONFLICT)
        elif p_lo > 1.0e-4 and (p_hi / p_lo) > float(ratio_thr) and has_sp:
            p_ref = abs(float(sp)) * s_c
            if abs(p_c - p_ref) >= abs(p_d - p_ref):
                target_rows, target_scale = c_rows, s_c
            else:
                target_rows, target_scale = d_rows, s_d
            dropped_any = False
            for r_bad in target_rows:
                v_i = abs(float(z_vec[r_bad])) * target_scale
                if max(v_i, p_ref) / max(min(v_i, p_ref), 1.0e-6) > float(ratio_thr) * 0.5:
                    _drop_row(r_bad, REASON_COUPLING_CONFLICT)
                    dropped_any = True
            if not dropped_any:
                if len(target_rows) <= 1:
                    for r_bad in target_rows:
                        _drop_row(r_bad, REASON_COUPLING_CONFLICT)
                else:
                    # 多表冗余兜底：仅剔除显著偏离设定值的异常表，严禁连坐与设定值吻合的健康传感器
                    scored_rows = [
                        (
                            max(abs(float(z_vec[r_b])) * target_scale, p_ref)
                            / max(min(abs(float(z_vec[r_b])) * target_scale, p_ref), 1.0e-6),
                            r_b,
                        )
                        for r_b in target_rows
                    ]
                    outliers = [r_b for ratio_i, r_b in scored_rows if ratio_i > 1.25]
                    if outliers:
                        for r_bad in outliers:
                            _drop_row(r_bad, REASON_COUPLING_CONFLICT)
                    else:
                        _, worst_r = max(scored_rows, key=lambda pair: pair[0])
                        _drop_row(worst_r, REASON_COUPLING_CONFLICT)

    return len(dropped), dropped


def check_single_fluid_measurement_prefilter(
    *,
    value: float,
    weight: float,
    valid: bool,
    status: int,
    meas_type: str,
    params: object,
    is_dead_or_inactive: bool = False,
    device_limit_lo: Optional[float] = None,
    device_limit_hi: Optional[float] = None,
    symmetric_upper: bool = False,
    allow_pseudo: bool = False,
) -> str:
    """对象回退路径下的单条流体量测预过滤判定，返回空串表示通过，否则返回具体原因。"""
    st = int(status)
    if st != MEAS_STATUS_NORMAL and not (allow_pseudo and st == MEAS_STATUS_PSEUDO):
        if bool(valid) or st != MEAS_STATUS_INVALID:
            return REASON_ABNORMAL_STATUS
        return REASON_INVALID
    if not bool(valid):
        return REASON_INVALID
    w = float(weight)
    if not math.isfinite(w):
        return REASON_NONFINITE_VALUE
    if w <= 0.0:
        return REASON_ZERO_WEIGHT

    enable_pf = bool(getattr(params, "enable_measurement_prefilter", True)) if params is not None else True
    dead_tol = float(getattr(params, "prefilter_dead_island_zero_tol", 1e-3)) if params is not None else 1e-3
    if not math.isfinite(dead_tol) or dead_tol < 0.0:
        dead_tol = 0.0

    val = float(value)
    if is_dead_or_inactive:
        if enable_pf and ((not math.isfinite(val)) or abs(val) > dead_tol):
            return REASON_DEAD_ISLAND_NONZERO
        return REASON_DEAD_ISLAND
    if not math.isfinite(val):
        return REASON_NONFINITE_VALUE
    if not enable_pf:
        return ""

    mt = str(meas_type).strip().upper()
    if mt in _FLUID_PRESSURE_NAMES:
        lo = _opt_finite_limit(params, "prefilter_pressure_min")
        hi = _opt_finite_limit(params, "prefilter_pressure_max")
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            return REASON_PRESSURE_OUT_OF_RANGE
    elif mt in _FLUID_FLOW_NAMES:
        lo = _opt_finite_limit(params, "prefilter_flow_min")
        hi = _opt_finite_limit(params, "prefilter_flow_max")
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            return REASON_FLOW_OUT_OF_RANGE
    elif mt in _FLUID_TEMP_NAMES:
        lo = _opt_finite_limit(params, "prefilter_temperature_min")
        hi = _opt_finite_limit(params, "prefilter_temperature_max")
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            return REASON_TEMPERATURE_OUT_OF_RANGE
    elif mt in _FLUID_ENTHALPY_NAMES:
        lo = _opt_finite_limit(params, "prefilter_enthalpy_min")
        hi = _opt_finite_limit(params, "prefilter_enthalpy_max")
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            return REASON_ENTHALPY_OUT_OF_RANGE
    elif mt in _FLUID_HEAT_NAMES:
        lo = _opt_finite_limit(params, "prefilter_heat_min")
        hi = _opt_finite_limit(params, "prefilter_heat_max")
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            return REASON_HEAT_OUT_OF_RANGE

    dev_limit_factor = resolve_device_limit_factor(params)
    if dev_limit_factor is not None and (device_limit_lo is not None or device_limit_hi is not None):
        lo_arr = np.asarray([np.nan if device_limit_lo is None else float(device_limit_lo)], dtype=np.float64)
        hi_arr = np.asarray([np.nan if device_limit_hi is None else float(device_limit_hi)], dtype=np.float64)
        if bool(
            check_device_bounds_violation(
                np.asarray([val], dtype=np.float64),
                lo_arr,
                hi_arr,
                dev_limit_factor,
                symmetric_upper=bool(symmetric_upper),
            )[0]
        ):
            return REASON_DEVICE_LIMIT_EXCEEDED
    return ""


def tag_dead_island_unavailable_rows(
    table: MeasurementTable,
    unavailable_rows: np.ndarray,
    params: object,
    *,
    dead_device_names_by_type: Optional[Mapping[int, Set[str]]],
    dead_device_scales_by_type: Optional[Mapping[int, Mapping[str, float]]] = None,
    dead_power_scale: float = 1.0,
    dead_current_unit_factor: float = 1.0e-3,
) -> np.ndarray:
    """对即将置为不可用的设备行按需识别死岛/停运设备，并标注 dead_island_nonzero / dead_island。"""
    reasons = ensure_prefilter_reason_array(table)
    rows = np.asarray(unavailable_rows, dtype=np.int64)
    if rows.size == 0 or not dead_device_names_by_type:
        return reasons
    n_rows = int(np.asarray(table.idx).size)
    rows = rows[(rows >= 0) & (rows < n_rows)]
    if rows.size == 0:
        return reasons
    raw_dt = getattr(table, "device_type_code", None)
    dt_code = np.zeros(n_rows, dtype=np.int16) if raw_dt is None else np.asarray(raw_dt, dtype=np.int16)
    raw_mt = getattr(table, "meas_type_code", None)
    mt_code = np.zeros(n_rows, dtype=np.int16) if raw_mt is None else np.asarray(raw_mt, dtype=np.int16)
    status = measurement_table_status_code(table)
    valid = np.asarray(table.valid, dtype=bool)
    raw_vals = np.asarray(table.value, dtype=np.float64)

    # 仅对当前状态正常且原本有效的不可用行做死岛/停运异常归类
    normal_sel = valid[rows] & (status[rows] == MEAS_STATUS_NORMAL)
    if not np.any(normal_sel):
        return reasons
    cand_rows = rows[normal_sel]
    dead_hit, dead_scales = match_dead_island_rows(
        table,
        cand_rows,
        dt_code,
        dead_device_names_by_type,
        dead_device_scales_by_type,
    )
    if not np.any(dead_hit):
        return reasons

    enable_pf = bool(getattr(params, "enable_measurement_prefilter", True)) if params is not None else True
    dead_tol = float(getattr(params, "prefilter_dead_island_zero_tol", 1e-3)) if params is not None else 1e-3
    if not math.isfinite(dead_tol) or dead_tol < 0.0:
        dead_tol = 0.0

    d_rows = cand_rows[dead_hit]
    d_mtypes = mt_code[d_rows]
    d_raw = raw_vals[d_rows]
    already_pu_r = bool(getattr(table, "normalized", False))
    d_scales = np.ones(d_rows.size, dtype=np.float64)
    if not already_pu_r:
        v_base_dead = dead_scales[dead_hit]
        is_v = np.isin(d_mtypes, _ELECTRIC_VOLTAGE_CODES)
        if np.any(is_v):
            d_scales[is_v] = v_base_dead[is_v]
        p_scale_ok = math.isfinite(float(dead_power_scale)) and abs(float(dead_power_scale)) > 1e-12
        is_p = np.isin(d_mtypes, _ELECTRIC_POWER_CODES)
        if np.any(is_p) and p_scale_ok:
            d_scales[is_p] = abs(float(dead_power_scale))
        is_i = np.isin(d_mtypes, _ELECTRIC_CURRENT_CODES)
        if np.any(is_i) and p_scale_ok:
            vb_i = np.abs(v_base_dead[is_i])
            is_dc_dev = np.isin(dt_code[d_rows[is_i]], _DC_DEVICE_CODES) | (
                d_mtypes[is_i] == MEAS_TYPE_I_DC
            )
            ac_i_fac, dc_i_fac = _resolve_dead_current_unit_factors(dead_current_unit_factor)
            i_fac = np.where(is_dc_dev, dc_i_fac, ac_i_fac)
            denom_i = np.where(is_dc_dev, vb_i, math.sqrt(3.0) * vb_i)
            i_base = np.where(denom_i > 1e-12, (abs(float(dead_power_scale)) * i_fac) / np.where(denom_i > 1e-12, denom_i, 1.0), 1.0)
            d_scales[is_i] = i_base
    d_norm = np.divide(d_raw, d_scales, out=d_raw.copy(), where=np.abs(d_scales) > 1e-12)
    nonzero_dead = (~np.isfinite(d_norm)) | (np.abs(d_norm) > dead_tol)

    if enable_pf and np.any(nonzero_dead):
        nz_mask = np.zeros(n_rows, dtype=bool)
        nz_mask[d_rows[nonzero_dead]] = True
        set_prefilter_reasons(reasons, nz_mask, REASON_DEAD_ISLAND_NONZERO)
    zero_dead_rows = d_rows[~nonzero_dead] if enable_pf else d_rows
    if zero_dead_rows.size:
        zd_mask = np.zeros(n_rows, dtype=bool)
        zd_mask[zero_dead_rows] = True
        set_prefilter_reasons(reasons, zd_mask, REASON_DEAD_ISLAND)
    return reasons


def _slice_limit_vec(
    lim_dict: Optional[Mapping[str, np.ndarray]],
    key: str,
    rows: np.ndarray,
) -> Optional[np.ndarray]:
    if not lim_dict or key not in lim_dict or rows.size == 0:
        return None
    src = np.asarray(lim_dict[key], dtype=np.float64)
    if src.size == 0:
        return None
    out = np.full(rows.size, np.nan, dtype=np.float64)
    ok = (rows >= 0) & (rows < src.size)
    if np.any(ok):
        out[ok] = src[rows[ok].astype(np.intp, copy=False)]
    return out if np.any(np.isfinite(out)) else None


def _coalesce_limit_vecs(*vecs: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """按优先级合并多个同长限值数组（前者非有限位置由后者回退补齐）。"""
    out: Optional[np.ndarray] = None
    for v in vecs:
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float64).reshape(-1)
        if out is None:
            out = arr.copy()
        else:
            if arr.size != out.size:
                n_min = min(arr.size, out.size)
                if n_min > 0:
                    fill = (~np.isfinite(out[:n_min])) & np.isfinite(arr[:n_min])
                    if np.any(fill):
                        out[:n_min][fill] = arr[:n_min][fill]
                continue
            fill = (~np.isfinite(out)) & np.isfinite(arr)
            if np.any(fill):
                out[fill] = arr[fill]
    if out is not None and np.any(np.isfinite(out)):
        return out
    return None


def _node_limit_by_node_ids(
    bus_table: Optional[np.ndarray],
    bus_limits: Optional[Mapping[str, np.ndarray]],
    key: str,
    query_node_ids: np.ndarray,
) -> Optional[np.ndarray]:
    if bus_table is None or not bus_limits or key not in bus_limits or query_node_ids.size == 0:
        return None
    bus = np.asarray(bus_table, dtype=np.float64)
    src = np.asarray(bus_limits[key], dtype=np.float64)
    if bus.ndim != 2 or bus.shape[0] == 0 or src.size == 0 or not np.any(np.isfinite(src)):
        return None
    n_bus = min(bus.shape[0], src.size)
    raw_ids = bus[:n_bus, 0]
    fin_ids = np.isfinite(raw_ids)
    if not np.any(fin_ids):
        return None
    valid_pos = np.flatnonzero(fin_ids)
    ids = np.rint(raw_ids[valid_pos]).astype(np.int64, copy=False)
    src_valid = src[valid_pos]
    order = np.argsort(ids)
    sorted_ids = ids[order]
    q = np.asarray(query_node_ids, dtype=np.int64)
    loc = np.searchsorted(sorted_ids, q)
    ok = (loc >= 0) & (loc < sorted_ids.size)
    out = np.full(q.size, np.nan, dtype=np.float64)
    if np.any(ok):
        ok_idx = np.flatnonzero(ok)
        matched = sorted_ids[loc[ok_idx]] == q[ok_idx]
        if np.any(matched):
            m_idx = ok_idx[matched]
            out[m_idx] = src_valid[order[loc[m_idx]]]
    return out if np.any(np.isfinite(out)) else None


def _ppc_device_node_v_limits(
    ppc: Mapping,
    bus_table,
    bus_lim,
    table_key: str,
    rows: np.ndarray,
    node_col: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """按设备表 ``table_key`` 第 ``node_col`` 列的所接节点号，查取设备行对应的节点电压上下限（AC/DC 共用）。"""
    if not bus_lim or rows.size == 0:
        return None, None
    arr = ppc.get(table_key)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] <= int(node_col):
        return None, None
    ok = (rows >= 0) & (rows < arr.shape[0])
    if not np.any(ok):
        return None, None
    nids = np.full(rows.size, np.iinfo(np.int64).min, dtype=np.int64)
    raw_nids = np.asarray(arr[rows[ok].astype(np.intp, copy=False), node_col], dtype=np.float64)
    fin_nids = np.isfinite(raw_nids)
    if np.any(fin_nids):
        ok_pos = np.flatnonzero(ok)
        nids[ok_pos[fin_nids]] = np.rint(raw_nids[fin_nids]).astype(np.int64, copy=False)
    return (
        _node_limit_by_node_ids(bus_table, bus_lim, "v_min", nids),
        _node_limit_by_node_ids(bus_table, bus_lim, "v_max", nids),
    )


def _register_lookup(
    lookup: Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]],
    dt_code: int,
    mt_codes: Sequence[int],
    lo: Optional[np.ndarray],
    hi: Optional[np.ndarray],
    *,
    symmetric_upper: bool = False,
) -> None:
    if lo is None and hi is None:
        return
    for mt in mt_codes:
        lookup[(int(dt_code), int(mt))] = (lo, hi, bool(symmetric_upper))


def build_ac_device_limits_lookup(
    ppc: Optional[Mapping[str, object]],
    plan_rows_by_type_code: Optional[Mapping[int, np.ndarray]],
) -> Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]:
    """根据 AC PPC 与活网设备映射构建 (device_type_code, meas_type_code) -> (lo, hi, symmetric_upper) 查找表。"""
    if not isinstance(ppc, Mapping) or not plan_rows_by_type_code:
        return {}
    dev_limits = ppc.get("_device_limits")
    if not isinstance(dev_limits, Mapping) or not dev_limits:
        return {}
    lookup: Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]] = {}
    bus_table = ppc.get("bus")
    bus_lim = dev_limits.get("bus")

    node_rows = np.asarray(plan_rows_by_type_code.get(DEVICE_TYPE_ACNode, ()), dtype=np.int64)
    if node_rows.size and bus_lim:
        _register_lookup(
            lookup,
            DEVICE_TYPE_ACNode,
            (MEAS_TYPE_V,),
            _slice_limit_vec(bus_lim, "v_min", node_rows),
            _slice_limit_vec(bus_lim, "v_max", node_rows),
        )

    def _node_v_limits(table_key: str, rows: np.ndarray, node_col: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return _ppc_device_node_v_limits(ppc, bus_table, bus_lim, table_key, rows, node_col)

    # 双端元件：支路 / 变压器 / 零阻 / 开关 / 断路器 / ACAC 换流器
    two_term_specs = (
        (DEVICE_TYPE_ACBranch, "branch", 1, 2),
        (DEVICE_TYPE_ACTransformer, "transformer", 1, 2),
        (DEVICE_TYPE_ACZeroBranch, "zero_branch", 1, 2),
        (DEVICE_TYPE_ACSwitch, "switch", 1, 2),
        (DEVICE_TYPE_ACBreak, "break", 1, 2),
        (DEVICE_TYPE_ACACConverter, "acac", 1, 2),
    )
    for dt_code, tbl_key, i_col, j_col in two_term_specs:
        rows = np.asarray(plan_rows_by_type_code.get(dt_code, ()), dtype=np.int64)
        if rows.size == 0:
            continue
        lim = dev_limits.get(tbl_key)
        s_max = _slice_limit_vec(lim, "s_max", rows)
        p_lo = _slice_limit_vec(lim, "p_min", rows)
        p_hi = _coalesce_limit_vecs(_slice_limit_vec(lim, "p_max", rows), s_max)
        q_lo = _slice_limit_vec(lim, "q_min", rows)
        q_hi = _coalesce_limit_vecs(_slice_limit_vec(lim, "q_max", rows), s_max)
        i_lo = _slice_limit_vec(lim, "i_min", rows)
        i_hi = _slice_limit_vec(lim, "i_max", rows)
        _register_lookup(lookup, dt_code, (MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO), p_lo, p_hi, symmetric_upper=True)
        _register_lookup(lookup, dt_code, (MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_TO), q_lo, q_hi, symmetric_upper=True)
        _register_lookup(lookup, dt_code, (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO), i_lo, i_hi, symmetric_upper=False)
        dev_v_lo = _slice_limit_vec(lim, "v_min", rows)
        dev_v_hi = _slice_limit_vec(lim, "v_max", rows)
        ni_lo, ni_hi = _node_v_limits(tbl_key, rows, i_col)
        nj_lo, nj_hi = _node_v_limits(tbl_key, rows, j_col)
        _register_lookup(lookup, dt_code, (MEAS_TYPE_V_FROM,), _coalesce_limit_vecs(dev_v_lo, ni_lo), _coalesce_limit_vecs(dev_v_hi, ni_hi))
        _register_lookup(lookup, dt_code, (MEAS_TYPE_V_TO,), _coalesce_limit_vecs(dev_v_lo, nj_lo), _coalesce_limit_vecs(dev_v_hi, nj_hi))

    # 三绕组变压器
    rows3 = np.asarray(plan_rows_by_type_code.get(DEVICE_TYPE_ACThreeWindingTransformer, ()), dtype=np.int64)
    if rows3.size:
        lim3 = dev_limits.get("three_winding_transformer")
        s3 = _slice_limit_vec(lim3, "s_max", rows3)
        _register_lookup(
            lookup,
            DEVICE_TYPE_ACThreeWindingTransformer,
            (MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_P_THIRD),
            _slice_limit_vec(lim3, "p_min", rows3),
            _coalesce_limit_vecs(_slice_limit_vec(lim3, "p_max", rows3), s3),
            symmetric_upper=True,
        )
        _register_lookup(
            lookup,
            DEVICE_TYPE_ACThreeWindingTransformer,
            (MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_TO, MEAS_TYPE_Q_THIRD),
            _slice_limit_vec(lim3, "q_min", rows3),
            _coalesce_limit_vecs(_slice_limit_vec(lim3, "q_max", rows3), s3),
            symmetric_upper=True,
        )
        _register_lookup(
            lookup,
            DEVICE_TYPE_ACThreeWindingTransformer,
            (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO, MEAS_TYPE_I_THIRD),
            _slice_limit_vec(lim3, "i_min", rows3),
            _slice_limit_vec(lim3, "i_max", rows3),
            symmetric_upper=False,
        )
        dv3_lo = _slice_limit_vec(lim3, "v_min", rows3)
        dv3_hi = _slice_limit_vec(lim3, "v_max", rows3)
        for mt_v, ncol in ((MEAS_TYPE_V_FROM, 1), (MEAS_TYPE_V_TO, 2), (MEAS_TYPE_V_THIRD, 3)):
            nv_lo, nv_hi = _node_v_limits("three_winding_transformer", rows3, ncol)
            _register_lookup(
                lookup,
                DEVICE_TYPE_ACThreeWindingTransformer,
                (mt_v,),
                _coalesce_limit_vecs(dv3_lo, nv_lo),
                _coalesce_limit_vecs(dv3_hi, nv_hi),
            )

    # 发电机与负荷（发电机 p_min=0 占位需允许厂用电/可逆电源微负，避免在 0 与 1e-11 处不连续误杀）
    for dt_code, tbl_key, p_mt, q_mt, v_mt, i_mt, sym_p in (
        (DEVICE_TYPE_ACGenerator, "gen", MEAS_TYPE_P_GEN, MEAS_TYPE_Q_GEN, MEAS_TYPE_V_GEN, MEAS_TYPE_I_GEN, True),
        (DEVICE_TYPE_ACLoad, "load", MEAS_TYPE_P_LOAD, MEAS_TYPE_Q_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD, True),
    ):
        rows = np.asarray(plan_rows_by_type_code.get(dt_code, ()), dtype=np.int64)
        if rows.size == 0:
            continue
        lim = dev_limits.get(tbl_key)
        s_max = _slice_limit_vec(lim, "s_max", rows)
        _register_lookup(
            lookup,
            dt_code,
            (p_mt,),
            _slice_limit_vec(lim, "p_min", rows),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "p_max", rows), s_max),
            symmetric_upper=sym_p,
        )
        _register_lookup(
            lookup,
            dt_code,
            (q_mt,),
            _slice_limit_vec(lim, "q_min", rows),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "q_max", rows), s_max),
            symmetric_upper=True,
        )
        _register_lookup(
            lookup,
            dt_code,
            (i_mt,),
            _slice_limit_vec(lim, "i_min", rows),
            _slice_limit_vec(lim, "i_max", rows),
            symmetric_upper=False,
        )
        nv_lo, nv_hi = _node_v_limits(tbl_key, rows, 1)
        _register_lookup(
            lookup,
            dt_code,
            (v_mt,),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "v_min", rows), nv_lo),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "v_max", rows), nv_hi),
        )

    return lookup


def build_dc_device_limits_lookup(
    ppc: Optional[Mapping[str, object]],
    plan_rows_by_type_code: Optional[Mapping[int, np.ndarray]],
) -> Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]:
    """根据 DC PPC 与活网设备映射构建设备状态限值查找表。"""
    if not isinstance(ppc, Mapping) or not plan_rows_by_type_code:
        return {}
    dev_limits = ppc.get("_device_limits")
    if not isinstance(dev_limits, Mapping) or not dev_limits:
        return {}
    lookup: Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]] = {}
    bus_table = ppc.get("bus")
    bus_lim = dev_limits.get("bus")

    node_rows = np.asarray(plan_rows_by_type_code.get(DEVICE_TYPE_DCNode, ()), dtype=np.int64)
    if node_rows.size and bus_lim:
        _register_lookup(
            lookup,
            DEVICE_TYPE_DCNode,
            (MEAS_TYPE_V,),
            _slice_limit_vec(bus_lim, "v_min", node_rows),
            _slice_limit_vec(bus_lim, "v_max", node_rows),
        )

    def _node_v_limits(table_key: str, rows: np.ndarray, node_col: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return _ppc_device_node_v_limits(ppc, bus_table, bus_lim, table_key, rows, node_col)

    for dt_code, tbl_key in (
        (DEVICE_TYPE_DCBranch, "branch"),
        (DEVICE_TYPE_DCZeroBranch, "zero_branch"),
        (DEVICE_TYPE_DCSwitch, "switch"),
        (DEVICE_TYPE_DCBreak, "break"),
        (DEVICE_TYPE_DCDCConverter, "dcdc"),
    ):
        rows = np.asarray(plan_rows_by_type_code.get(dt_code, ()), dtype=np.int64)
        if rows.size == 0:
            continue
        lim = dev_limits.get(tbl_key)
        s_max = _slice_limit_vec(lim, "s_max", rows)
        _register_lookup(
            lookup,
            dt_code,
            (MEAS_TYPE_P_FROM, MEAS_TYPE_P_TO, MEAS_TYPE_P_IN, MEAS_TYPE_P_OUT),
            _slice_limit_vec(lim, "p_min", rows),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "p_max", rows), s_max),
            symmetric_upper=True,
        )
        _register_lookup(
            lookup,
            dt_code,
            (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO),
            _slice_limit_vec(lim, "i_min", rows),
            _slice_limit_vec(lim, "i_max", rows),
            symmetric_upper=True,
        )
        dv_lo = _slice_limit_vec(lim, "v_min", rows)
        dv_hi = _slice_limit_vec(lim, "v_max", rows)
        ni_lo, ni_hi = _node_v_limits(tbl_key, rows, 1)
        nj_lo, nj_hi = _node_v_limits(tbl_key, rows, 2)
        _register_lookup(lookup, dt_code, (MEAS_TYPE_V_FROM,), _coalesce_limit_vecs(dv_lo, ni_lo), _coalesce_limit_vecs(dv_hi, ni_hi))
        _register_lookup(lookup, dt_code, (MEAS_TYPE_V_TO,), _coalesce_limit_vecs(dv_lo, nj_lo), _coalesce_limit_vecs(dv_hi, nj_hi))

    for dt_code, tbl_key, p_mt, v_mt, i_mt, sym_p in (
        (DEVICE_TYPE_DCGenerator, "gen", MEAS_TYPE_P_GEN, MEAS_TYPE_V_GEN, MEAS_TYPE_I_GEN, True),
        (DEVICE_TYPE_DCLoad, "load", MEAS_TYPE_P_LOAD, MEAS_TYPE_V_LOAD, MEAS_TYPE_I_LOAD, True),
    ):
        rows = np.asarray(plan_rows_by_type_code.get(dt_code, ()), dtype=np.int64)
        if rows.size == 0:
            continue
        lim = dev_limits.get(tbl_key)
        s_max = _slice_limit_vec(lim, "s_max", rows)
        _register_lookup(
            lookup,
            dt_code,
            (p_mt,),
            _slice_limit_vec(lim, "p_min", rows),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "p_max", rows), s_max),
            symmetric_upper=sym_p,
        )
        _register_lookup(
            lookup,
            dt_code,
            (i_mt,),
            _slice_limit_vec(lim, "i_min", rows),
            _slice_limit_vec(lim, "i_max", rows),
            symmetric_upper=True,
        )
        nv_lo, nv_hi = _node_v_limits(tbl_key, rows, 1)
        _register_lookup(
            lookup,
            dt_code,
            (v_mt,),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "v_min", rows), nv_lo),
            _coalesce_limit_vecs(_slice_limit_vec(lim, "v_max", rows), nv_hi),
        )

    return lookup


def build_hybrid_dcac_device_limits_lookup(
    hybrid_ppc: Optional[Mapping[str, object]],
    ac_ppc: Optional[Mapping[str, object]],
    dc_ppc: Optional[Mapping[str, object]],
    dcac_converters: Sequence[object],
) -> Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]:
    """根据交直流混合 PPC 构建 DCACConverter 设备状态限值查找表（支持端口电压回退 AC/DC 节点限值）。"""
    if not dcac_converters:
        return {}
    h_dev_lim = (hybrid_ppc.get("_device_limits") if isinstance(hybrid_ppc, Mapping) else None) or {}
    dcac_lim = h_dev_lim.get("dcac") if isinstance(h_dev_lim, Mapping) else None
    ac_bus_lim = ((ac_ppc.get("_device_limits") if isinstance(ac_ppc, Mapping) else None) or {}).get("bus")
    dc_bus_lim = ((dc_ppc.get("_device_limits") if isinstance(dc_ppc, Mapping) else None) or {}).get("bus")
    if not dcac_lim and not ac_bus_lim and not dc_bus_lim:
        return {}

    n_conv = len(dcac_converters)
    rows = np.full(n_conv, -1, dtype=np.int64)
    dcac_arr = hybrid_ppc.get("dcac") if isinstance(hybrid_ppc, Mapping) else None
    if isinstance(dcac_arr, np.ndarray) and dcac_arr.ndim == 2 and dcac_arr.shape[0] > 0:
        idx_to_row = {
            int(round(float(dcac_arr[r, 0]))): r
            for r in range(dcac_arr.shape[0])
            if np.isfinite(dcac_arr[r, 0])
        }
        for pos, conv in enumerate(dcac_converters):
            rows[pos] = idx_to_row.get(int(getattr(conv, "idx", -1)), -1)

    ac_nodes = np.asarray([int(getattr(conv, "ac_node", -1)) for conv in dcac_converters], dtype=np.int64)
    dc_nodes = np.asarray([int(getattr(conv, "dc_node", -1)) for conv in dcac_converters], dtype=np.int64)

    lookup: Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]] = {}
    s_max = _slice_limit_vec(dcac_lim, "s_max", rows)
    p_lo = _slice_limit_vec(dcac_lim, "p_min", rows)
    p_hi = _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "p_max", rows), s_max)
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_P_AC,),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "p_ac_min", rows), p_lo),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "p_ac_max", rows), p_hi),
        symmetric_upper=True,
    )
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_P_DC,),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "p_dc_min", rows), p_lo),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "p_dc_max", rows), p_hi),
        symmetric_upper=True,
    )
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_Q_AC,),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "q_ac_min", rows), _slice_limit_vec(dcac_lim, "q_min", rows)),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "q_ac_max", rows), _slice_limit_vec(dcac_lim, "q_max", rows), s_max),
        symmetric_upper=True,
    )
    ac_bus_tbl = ac_ppc.get("bus") if isinstance(ac_ppc, Mapping) else None
    dc_bus_tbl = dc_ppc.get("bus") if isinstance(dc_ppc, Mapping) else None
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_V_AC,),
        _coalesce_limit_vecs(
            _slice_limit_vec(dcac_lim, "v_ac_min", rows),
            _slice_limit_vec(dcac_lim, "v_min", rows),
            _node_limit_by_node_ids(ac_bus_tbl, ac_bus_lim, "v_min", ac_nodes),
        ),
        _coalesce_limit_vecs(
            _slice_limit_vec(dcac_lim, "v_ac_max", rows),
            _slice_limit_vec(dcac_lim, "v_max", rows),
            _node_limit_by_node_ids(ac_bus_tbl, ac_bus_lim, "v_max", ac_nodes),
        ),
    )
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_V_DC,),
        _coalesce_limit_vecs(
            _slice_limit_vec(dcac_lim, "v_dc_min", rows),
            _node_limit_by_node_ids(dc_bus_tbl, dc_bus_lim, "v_min", dc_nodes),
        ),
        _coalesce_limit_vecs(
            _slice_limit_vec(dcac_lim, "v_dc_max", rows),
            _node_limit_by_node_ids(dc_bus_tbl, dc_bus_lim, "v_max", dc_nodes),
        ),
    )
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_I_AC,),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "i_ac_min", rows), _slice_limit_vec(dcac_lim, "i_min", rows)),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "i_ac_max", rows), _slice_limit_vec(dcac_lim, "i_max", rows)),
        symmetric_upper=False,
    )
    _register_lookup(
        lookup,
        DEVICE_TYPE_DCACConverter,
        (MEAS_TYPE_I_DC,),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "i_dc_min", rows), _slice_limit_vec(dcac_lim, "i_min", rows)),
        _coalesce_limit_vecs(_slice_limit_vec(dcac_lim, "i_dc_max", rows), _slice_limit_vec(dcac_lim, "i_max", rows)),
        symmetric_upper=True,
    )
    return lookup


def build_fluid_device_limits_lookup(
    network: object,
    *,
    node_dt: int,
    pipe_dt: int,
    valve_dt: int,
    ctrl_dt: int,
    src_dt: int,
    sto_dt: int,
    load_dt: int,
    exch_dt: int = -1,
    pressure_meas_upper_hint: Optional[float] = None,
) -> Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]]:
    """根据 FluidNetwork 构建流体域 (device_type_code, meas_type_code) 设备状态限值查找表。"""
    raw_dev_limits = getattr(network, "device_limits", None)
    dev_limits: Mapping[str, object] = raw_dev_limits if isinstance(raw_dev_limits, Mapping) else {}
    lookup: Dict[Tuple[int, int], Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]] = {}
    node_lim = dev_limits.get("node") or {}
    src_lim = dev_limits.get("source") or {}
    load_lim = dev_limits.get("load") or {}
    edge_lim = dev_limits.get("edge") or {}
    exch_lim = dev_limits.get("exchanger") or {}

    def _by_pos(lim_map: Mapping[str, np.ndarray], key: str, pos_arr: np.ndarray) -> Optional[np.ndarray]:
        if key not in lim_map or pos_arr.size == 0:
            return None
        src = np.asarray(lim_map[key], dtype=np.float64)
        out = np.full(pos_arr.size, np.nan, dtype=np.float64)
        ok = (pos_arr >= 0) & (pos_arr < src.size)
        if np.any(ok):
            out[ok] = src[pos_arr[ok].astype(np.intp, copy=False)]
        return out if np.any(np.isfinite(out)) else None

    # 1. 节点限值
    if node_dt >= 0 and node_lim:
        _register_lookup(lookup, node_dt, (MEAS_TYPE_PRESSURE,), node_lim.get("pressure_min"), node_lim.get("pressure_max"))
        _register_lookup(lookup, node_dt, (MEAS_TYPE_TEMPERATURE,), node_lim.get("temperature_min"), node_lim.get("temperature_max"))
        _register_lookup(
            lookup,
            node_dt,
            (MEAS_TYPE_T_SUPPLY,),
            _coalesce_limit_vecs(node_lim.get("supply_temperature_min"), node_lim.get("temperature_min")),
            _coalesce_limit_vecs(node_lim.get("supply_temperature_max"), node_lim.get("temperature_max")),
        )
        _register_lookup(
            lookup,
            node_dt,
            (MEAS_TYPE_T_RETURN,),
            _coalesce_limit_vecs(node_lim.get("return_temperature_min"), node_lim.get("temperature_min")),
            _coalesce_limit_vecs(node_lim.get("return_temperature_max"), node_lim.get("temperature_max")),
        )
        _register_lookup(lookup, node_dt, (MEAS_TYPE_ENTHALPY,), node_lim.get("enthalpy_min"), node_lim.get("enthalpy_max"))

    def _opt_arr(attr_name: str, default_val, dtype) -> np.ndarray:
        raw_v = getattr(network, attr_name, None)
        return np.asarray(default_val if raw_v is None else raw_v, dtype=dtype)

    # 2. 边限值（Pipe / Valve / Pump / Compressor / PressureReducer 共享 edge_pos）
    edge_i = _opt_arr("edge_i", (), np.int64)
    edge_j = _opt_arr("edge_j", (), np.int64)
    edge_dts = tuple(c for c in (pipe_dt, valve_dt, ctrl_dt) if c >= 0)
    if edge_dts and edge_i.size:
        ef_lo, ef_hi = edge_lim.get("flow_min"), edge_lim.get("flow_max")
        # 无源管段物理容量上限：基于全网物理可达最大势差 π_max 与管段导纳 c_e 推导理论极限流量 c_e * sqrt(π_max)
        passive_pos = _opt_arr("passive_edge_pos", (), np.int64)
        edge_cond = _opt_arr("edge_conductance", (), np.float64)
        if passive_pos.size and edge_cond.size == edge_i.size:
            p_ref_max = 2.0
            for p_cand in (
                getattr(network, "node_pressure", None),
                getattr(network, "source_pressure_set", None),
                node_lim.get("pressure_max"),
            ):
                if p_cand is not None:
                    pa = np.asarray(p_cand, dtype=np.float64)
                    pa = pa[np.isfinite(pa) & (pa > 0.0)]
                    if pa.size:
                        p_ref_max = max(p_ref_max, float(np.max(pa)))
            if pressure_meas_upper_hint is not None and math.isfinite(float(pressure_meas_upper_hint)) and float(pressure_meas_upper_hint) > 0.0:
                # 不硬钳位 1e4，兼容 Pa 单位制高压气/水网（1e5~1e7 Pa），以 1e9 Pa 防御非物理巨值溢出
                p_ref_max = max(p_ref_max, min(float(pressure_meas_upper_hint), 1.0e9))
            pot_pw = max(int(getattr(network, "potential_power", 1) or 1), 1)
            p_phys_hi = max(3.5 * p_ref_max, p_ref_max + 20.0)
            try:
                pot_phys_hi = p_phys_hi ** pot_pw
            except OverflowError:
                pot_phys_hi = float("inf")
            if math.isfinite(pot_phys_hi) and pot_phys_hi > 0.0:
                phys_flow_hi = np.full(edge_i.size, np.nan, dtype=np.float64)
                valid_p = (passive_pos >= 0) & (passive_pos < edge_i.size)
                p_idx = passive_pos[valid_p]
                if p_idx.size:
                    c_p = np.abs(edge_cond[p_idx])
                    pos_c = np.isfinite(c_p) & (c_p > 1.0e-9)
                    if np.any(pos_c):
                        phys_flow_hi[p_idx[pos_c]] = np.maximum(c_p[pos_c] * math.sqrt(pot_phys_hi), 10.0)
                ef_hi = _coalesce_limit_vecs(ef_hi, phys_flow_hi)
        ep_lo, ep_hi = edge_lim.get("pressure_min"), edge_lim.get("pressure_max")
        et_lo, et_hi = edge_lim.get("temperature_min"), edge_lim.get("temperature_max")
        eh_lo, eh_hi = edge_lim.get("enthalpy_min"), edge_lim.get("enthalpy_max")
        eq_lo, eq_hi = edge_lim.get("heat_min"), edge_lim.get("heat_max")

        p_from_lo = _coalesce_limit_vecs(ep_lo, _by_pos(node_lim, "pressure_min", edge_i))
        p_from_hi = _coalesce_limit_vecs(ep_hi, _by_pos(node_lim, "pressure_max", edge_i))
        p_to_lo = _coalesce_limit_vecs(ep_lo, _by_pos(node_lim, "pressure_min", edge_j))
        p_to_hi = _coalesce_limit_vecs(ep_hi, _by_pos(node_lim, "pressure_max", edge_j))

        t_from_lo = _coalesce_limit_vecs(et_lo, _by_pos(node_lim, "temperature_min", edge_i))
        t_from_hi = _coalesce_limit_vecs(et_hi, _by_pos(node_lim, "temperature_max", edge_i))
        t_to_lo = _coalesce_limit_vecs(et_lo, _by_pos(node_lim, "temperature_min", edge_j))
        t_to_hi = _coalesce_limit_vecs(et_hi, _by_pos(node_lim, "temperature_max", edge_j))

        ts_from_lo = _coalesce_limit_vecs(et_lo, _by_pos(node_lim, "supply_temperature_min", edge_i), _by_pos(node_lim, "temperature_min", edge_i))
        ts_from_hi = _coalesce_limit_vecs(et_hi, _by_pos(node_lim, "supply_temperature_max", edge_i), _by_pos(node_lim, "temperature_max", edge_i))
        ts_to_lo = _coalesce_limit_vecs(et_lo, _by_pos(node_lim, "supply_temperature_min", edge_j), _by_pos(node_lim, "temperature_min", edge_j))
        ts_to_hi = _coalesce_limit_vecs(et_hi, _by_pos(node_lim, "supply_temperature_max", edge_j), _by_pos(node_lim, "temperature_max", edge_j))

        tr_from_lo = _coalesce_limit_vecs(et_lo, _by_pos(node_lim, "return_temperature_min", edge_i), _by_pos(node_lim, "temperature_min", edge_i))
        tr_from_hi = _coalesce_limit_vecs(et_hi, _by_pos(node_lim, "return_temperature_max", edge_i), _by_pos(node_lim, "temperature_max", edge_i))
        tr_to_lo = _coalesce_limit_vecs(et_lo, _by_pos(node_lim, "return_temperature_min", edge_j), _by_pos(node_lim, "temperature_min", edge_j))
        tr_to_hi = _coalesce_limit_vecs(et_hi, _by_pos(node_lim, "return_temperature_max", edge_j), _by_pos(node_lim, "temperature_max", edge_j))

        h_from_lo = _coalesce_limit_vecs(eh_lo, _by_pos(node_lim, "enthalpy_min", edge_i))
        h_from_hi = _coalesce_limit_vecs(eh_hi, _by_pos(node_lim, "enthalpy_max", edge_i))
        h_to_lo = _coalesce_limit_vecs(eh_lo, _by_pos(node_lim, "enthalpy_min", edge_j))
        h_to_hi = _coalesce_limit_vecs(eh_hi, _by_pos(node_lim, "enthalpy_max", edge_j))

        for edt in edge_dts:
            _register_lookup(lookup, edt, (MEAS_TYPE_FLOW, MEAS_TYPE_FLOW_FROM, MEAS_TYPE_FLOW_TO), ef_lo, ef_hi, symmetric_upper=True)
            _register_lookup(lookup, edt, (MEAS_TYPE_PRESSURE_FROM, MEAS_TYPE_P_FROM), p_from_lo, p_from_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_PRESSURE_TO, MEAS_TYPE_P_TO), p_to_lo, p_to_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_T_FROM,), t_from_lo, t_from_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_T_TO,), t_to_lo, t_to_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_TS_FROM,), ts_from_lo, ts_from_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_TS_TO,), ts_to_lo, ts_to_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_TR_FROM,), tr_from_lo, tr_from_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_TR_TO,), tr_to_lo, tr_to_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_H_FROM,), h_from_lo, h_from_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_H_TO,), h_to_lo, h_to_hi)
            _register_lookup(lookup, edt, (MEAS_TYPE_HEAT,), eq_lo, eq_hi, symmetric_upper=True)

    # 3. 源与储（Source / Storage 共享 source_pos）
    src_nodes = _opt_arr("source_node_pos", (), np.int64)
    src_dts = tuple(c for c in (src_dt, sto_dt) if c >= 0)
    if src_dts and src_nodes.size:
        sp_lo = _coalesce_limit_vecs(src_lim.get("pressure_min"), _by_pos(node_lim, "pressure_min", src_nodes))
        sp_hi = _coalesce_limit_vecs(src_lim.get("pressure_max"), _by_pos(node_lim, "pressure_max", src_nodes))
        st_lo = _coalesce_limit_vecs(src_lim.get("temperature_min"), _by_pos(node_lim, "temperature_min", src_nodes))
        st_hi = _coalesce_limit_vecs(src_lim.get("temperature_max"), _by_pos(node_lim, "temperature_max", src_nodes))
        sts_lo = _coalesce_limit_vecs(src_lim.get("supply_temperature_min"), src_lim.get("temperature_min"), _by_pos(node_lim, "supply_temperature_min", src_nodes), _by_pos(node_lim, "temperature_min", src_nodes))
        sts_hi = _coalesce_limit_vecs(src_lim.get("supply_temperature_max"), src_lim.get("temperature_max"), _by_pos(node_lim, "supply_temperature_max", src_nodes), _by_pos(node_lim, "temperature_max", src_nodes))
        str_lo = _coalesce_limit_vecs(src_lim.get("return_temperature_min"), src_lim.get("temperature_min"), _by_pos(node_lim, "return_temperature_min", src_nodes), _by_pos(node_lim, "temperature_min", src_nodes))
        str_hi = _coalesce_limit_vecs(src_lim.get("return_temperature_max"), src_lim.get("temperature_max"), _by_pos(node_lim, "return_temperature_max", src_nodes), _by_pos(node_lim, "temperature_max", src_nodes))
        sh_lo = _coalesce_limit_vecs(src_lim.get("enthalpy_min"), _by_pos(node_lim, "enthalpy_min", src_nodes))
        sh_hi = _coalesce_limit_vecs(src_lim.get("enthalpy_max"), _by_pos(node_lim, "enthalpy_max", src_nodes))
        for sdt in src_dts:
            # 储能设备（Storage）天然支持双向充/放能流量，必须 symmetric_upper=True 防止合法负充能流量被误杀
            _is_storage_dt = (sto_dt >= 0 and sdt == sto_dt)
            _register_lookup(lookup, sdt, (MEAS_TYPE_FLOW,), src_lim.get("flow_min"), src_lim.get("flow_max"), symmetric_upper=_is_storage_dt)
            _register_lookup(lookup, sdt, (MEAS_TYPE_PRESSURE,), sp_lo, sp_hi)
            _register_lookup(lookup, sdt, (MEAS_TYPE_TEMPERATURE,), st_lo, st_hi)
            _register_lookup(lookup, sdt, (MEAS_TYPE_T_SUPPLY,), sts_lo, sts_hi)
            _register_lookup(lookup, sdt, (MEAS_TYPE_T_RETURN,), str_lo, str_hi)
            _register_lookup(lookup, sdt, (MEAS_TYPE_ENTHALPY,), sh_lo, sh_hi)
            _register_lookup(lookup, sdt, (MEAS_TYPE_HEAT,), src_lim.get("heat_min"), src_lim.get("heat_max"), symmetric_upper=True)

    # 4. 负荷
    load_nodes = _opt_arr("load_node_pos", (), np.int64)
    if load_dt >= 0 and load_nodes.size:
        _register_lookup(lookup, load_dt, (MEAS_TYPE_FLOW,), load_lim.get("flow_min"), load_lim.get("flow_max"), symmetric_upper=False)
        _register_lookup(
            lookup,
            load_dt,
            (MEAS_TYPE_PRESSURE,),
            _coalesce_limit_vecs(load_lim.get("pressure_min"), _by_pos(node_lim, "pressure_min", load_nodes)),
            _coalesce_limit_vecs(load_lim.get("pressure_max"), _by_pos(node_lim, "pressure_max", load_nodes)),
        )
        _register_lookup(
            lookup,
            load_dt,
            (MEAS_TYPE_TEMPERATURE,),
            _coalesce_limit_vecs(load_lim.get("temperature_min"), _by_pos(node_lim, "temperature_min", load_nodes)),
            _coalesce_limit_vecs(load_lim.get("temperature_max"), _by_pos(node_lim, "temperature_max", load_nodes)),
        )
        _register_lookup(
            lookup,
            load_dt,
            (MEAS_TYPE_T_SUPPLY,),
            _coalesce_limit_vecs(load_lim.get("supply_temperature_min"), load_lim.get("temperature_min"), _by_pos(node_lim, "supply_temperature_min", load_nodes), _by_pos(node_lim, "temperature_min", load_nodes)),
            _coalesce_limit_vecs(load_lim.get("supply_temperature_max"), load_lim.get("temperature_max"), _by_pos(node_lim, "supply_temperature_max", load_nodes), _by_pos(node_lim, "temperature_max", load_nodes)),
        )
        _register_lookup(
            lookup,
            load_dt,
            (MEAS_TYPE_T_RETURN,),
            _coalesce_limit_vecs(load_lim.get("return_temperature_min"), load_lim.get("temperature_min"), _by_pos(node_lim, "return_temperature_min", load_nodes), _by_pos(node_lim, "temperature_min", load_nodes)),
            _coalesce_limit_vecs(load_lim.get("return_temperature_max"), load_lim.get("temperature_max"), _by_pos(node_lim, "return_temperature_max", load_nodes), _by_pos(node_lim, "temperature_max", load_nodes)),
        )
        _register_lookup(
            lookup,
            load_dt,
            (MEAS_TYPE_ENTHALPY,),
            _coalesce_limit_vecs(load_lim.get("enthalpy_min"), _by_pos(node_lim, "enthalpy_min", load_nodes)),
            _coalesce_limit_vecs(load_lim.get("enthalpy_max"), _by_pos(node_lim, "enthalpy_max", load_nodes)),
        )
        _register_lookup(lookup, load_dt, (MEAS_TYPE_HEAT,), load_lim.get("heat_min"), load_lim.get("heat_max"), symmetric_upper=True)

    # 5. 换热器（含 P_FROM/P_TO 别名及端节点压力/温度限值回退）
    exch_i = _opt_arr("exchanger_i", (), np.int64)
    exch_j = _opt_arr("exchanger_j", (), np.int64)
    exch_ps = _opt_arr("exchanger_primary_supply", exch_i, np.int64)
    exch_pr = _opt_arr("exchanger_primary_return", exch_i, np.int64)
    exch_ss = _opt_arr("exchanger_secondary_supply", exch_j, np.int64)
    exch_sr = _opt_arr("exchanger_secondary_return", exch_j, np.int64)
    if exch_dt >= 0 and (exch_lim or exch_i.size > 0):
        _register_lookup(lookup, exch_dt, (MEAS_TYPE_FLOW, MEAS_TYPE_FLOW_FROM, MEAS_TYPE_FLOW_TO), exch_lim.get("flow_min"), exch_lim.get("flow_max"), symmetric_upper=True)
        _register_lookup(lookup, exch_dt, (MEAS_TYPE_HEAT,), exch_lim.get("heat_min"), exch_lim.get("heat_max"), symmetric_upper=True)
        _register_lookup(
            lookup,
            exch_dt,
            (MEAS_TYPE_PRESSURE_FROM, MEAS_TYPE_P_FROM),
            _coalesce_limit_vecs(exch_lim.get("pressure_min"), _by_pos(node_lim, "pressure_min", exch_i)),
            _coalesce_limit_vecs(exch_lim.get("pressure_max"), _by_pos(node_lim, "pressure_max", exch_i)),
        )
        _register_lookup(
            lookup,
            exch_dt,
            (MEAS_TYPE_PRESSURE_TO, MEAS_TYPE_P_TO),
            _coalesce_limit_vecs(exch_lim.get("pressure_min"), _by_pos(node_lim, "pressure_min", exch_j)),
            _coalesce_limit_vecs(exch_lim.get("pressure_max"), _by_pos(node_lim, "pressure_max", exch_j)),
        )
        _register_lookup(
            lookup,
            exch_dt,
            (MEAS_TYPE_TEMPERATURE, MEAS_TYPE_T_FROM, MEAS_TYPE_TS_FROM),
            _coalesce_limit_vecs(exch_lim.get("supply_temperature_min"), exch_lim.get("temperature_min"), _by_pos(node_lim, "supply_temperature_min", exch_ps), _by_pos(node_lim, "temperature_min", exch_ps)),
            _coalesce_limit_vecs(exch_lim.get("supply_temperature_max"), exch_lim.get("temperature_max"), _by_pos(node_lim, "supply_temperature_max", exch_ps), _by_pos(node_lim, "temperature_max", exch_ps)),
        )
        _register_lookup(
            lookup,
            exch_dt,
            (MEAS_TYPE_T_TO, MEAS_TYPE_TS_TO),
            _coalesce_limit_vecs(exch_lim.get("supply_temperature_min"), exch_lim.get("temperature_min"), _by_pos(node_lim, "supply_temperature_min", exch_ss), _by_pos(node_lim, "temperature_min", exch_ss)),
            _coalesce_limit_vecs(exch_lim.get("supply_temperature_max"), exch_lim.get("temperature_max"), _by_pos(node_lim, "supply_temperature_max", exch_ss), _by_pos(node_lim, "temperature_max", exch_ss)),
        )
        _register_lookup(
            lookup,
            exch_dt,
            (MEAS_TYPE_TR_FROM,),
            _coalesce_limit_vecs(exch_lim.get("return_temperature_min"), exch_lim.get("temperature_min"), _by_pos(node_lim, "return_temperature_min", exch_pr), _by_pos(node_lim, "temperature_min", exch_pr)),
            _coalesce_limit_vecs(exch_lim.get("return_temperature_max"), exch_lim.get("temperature_max"), _by_pos(node_lim, "return_temperature_max", exch_pr), _by_pos(node_lim, "temperature_max", exch_pr)),
        )
        _register_lookup(
            lookup,
            exch_dt,
            (MEAS_TYPE_TR_TO,),
            _coalesce_limit_vecs(exch_lim.get("return_temperature_min"), exch_lim.get("temperature_min"), _by_pos(node_lim, "return_temperature_min", exch_sr), _by_pos(node_lim, "temperature_min", exch_sr)),
            _coalesce_limit_vecs(exch_lim.get("return_temperature_max"), exch_lim.get("temperature_max"), _by_pos(node_lim, "return_temperature_max", exch_sr), _by_pos(node_lim, "temperature_max", exch_sr)),
        )

    return lookup
