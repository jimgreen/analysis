import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from efile_read import _read_efile_rows, efile_factory_from_file, efile_factory_from_rows
from paths import resolve_project_file
from unit_system import dc_current_base_ka

MODEL_DIR = Path(__file__).resolve().parent
ROOT_DIR = MODEL_DIR.parent
for path in (MODEL_DIR, ROOT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from topology import build_dc_topology_input_ppc
from model.effective_state import propagate_composite_run_states
from model.setpoint_validation import (
    append_setpoint_corrections,
    sanitize_fixed_setpoints,
)
from model.switching_status import switching_status_columns
from model.array_common import (
    _assign_current_if_present,
    _assign_power_if_present,
    _base_from_rows,
    _build_node_float_lookup,
    _cell,
    _code_column,
    _code_value,
    _current_scale_by_node,
    _empty,
    _extract_device_limits_from_objects,
    _extract_device_limits_from_rows,
    _float_cell,
    _float_column,
    _float_value,
    _has_value,
    _int_cell,
    _int_column,
    _int_value,
    _name_array,
    _preload_numeric_columns,
    _names_from_rows,
    _optional_ppc_vector,
    _raw_vbase_by_node,
    _rows_for,
    _scale_by_node,
    _value,
    _voltage_set_column,
    file_cache_key as _file_cache_key,
)


CTRL_P = 0
CTRL_V = 1
CTRL_I = 2
CTRL_SLACK = 3
CTRL_NONE = CTRL_SLACK
CTRL_CODE = {
    "P": CTRL_P,
    "CTRL_P": CTRL_P,
    "V": CTRL_V,
    "CTRL_V": CTRL_V,
    "I": CTRL_I,
    "CTRL_I": CTRL_I,
    "SLACK": CTRL_SLACK,
    "CTRL_SLACK": CTRL_SLACK,
}
DCDC_SIDE_CONTROL_CODE = {
    "P": CTRL_P,
    "V": CTRL_V,
    "I": CTRL_I,
    "NONE": CTRL_NONE,
}
DCDC_SIDE_CONTROL_LABEL = {value: key for key, value in DCDC_SIDE_CONTROL_CODE.items()}
DCDC_SIDE_CONTROL_PARSE_CODE = {
    **DCDC_SIDE_CONTROL_CODE,
    "CTRL_P": CTRL_P,
    "CTRL_V": CTRL_V,
    "CTRL_I": CTRL_I,
    "SLACK": CTRL_NONE,
    "CTRL_SLACK": CTRL_NONE,
}
DCDC_LEGACY_CONTROL_CODE = {"P": CTRL_P, "V": CTRL_V, "I": CTRL_I}
DCDC_LEGACY_CONTROL_LABEL = {value: key for key, value in DCDC_LEGACY_CONTROL_CODE.items()}
DCDC_LEGACY_CONTROL_PARSE_CODE = {
    **DCDC_LEGACY_CONTROL_CODE,
    "CTRL_P": CTRL_P,
    "CTRL_V": CTRL_V,
    "CTRL_I": CTRL_I,
}
DCDC_LEGACY_TO_PAIR = {
    "P": ("P", "NONE"),
    "CTRL_P": ("P", "NONE"),
    "V": ("V", "NONE"),
    "CTRL_V": ("V", "NONE"),
    "I": ("I", "NONE"),
    "CTRL_I": ("I", "NONE"),
}


def dcdc_control_pair_from_legacy(control_type) -> Tuple[str, str]:
    label = str(control_type or "P").upper()
    pair = DCDC_LEGACY_TO_PAIR.get(label)
    if pair is None:
        raise ValueError(f"未知 DCDCConverter 兼容控制模式: {control_type}")
    return pair


def dcdc_legacy_control_label(i_control_type, j_control_type) -> str:
    i_code = DCDC_SIDE_CONTROL_PARSE_CODE.get(str(i_control_type or "P").upper())
    j_code = DCDC_SIDE_CONTROL_PARSE_CODE.get(str(j_control_type or "NONE").upper())
    if i_code is None or j_code is None:
        raise ValueError(
            f"未知 DCDCConverter 端控制组合: ({i_control_type}, {j_control_type})"
        )
    i_active = i_code != CTRL_NONE
    j_active = j_code != CTRL_NONE
    if i_active == j_active:
        raise ValueError(
            "DCDCConverter 控制类型必须且只能一端为 P/V/I，"
            f"另一端为 NONE: ({i_control_type}, {j_control_type})"
        )
    return DCDC_LEGACY_CONTROL_LABEL[i_code if i_active else j_code]


def dcdc_legacy_control_code(i_control_type, j_control_type) -> int:
    return DCDC_LEGACY_CONTROL_CODE[dcdc_legacy_control_label(i_control_type, j_control_type)]

BUS_COLS = {
    "idx": 0,
    "vbase": 1,
    "voltage": 2,
    "isl": 3,
    "run_stat": 4,
}
BRANCH_COLS = {
    "idx": 0,
    "i_node": 1,
    "j_node": 2,
    "r": 3,
    "run_stat": 4,
    "i_p": 5,
    "j_p": 6,
    "current": 7,
}
LOAD_COLS = {
    "idx": 0,
    "node": 1,
    "pbase": 2,
    "pv0": 3,
    "pv1": 4,
    "pv2": 5,
    "run_stat": 6,
    "p": 7,
    "current": 8,
}
GEN_COLS = {
    "idx": 0,
    "node": 1,
    "control_type": 2,
    "p_set": 3,
    "v_set": 4,
    "i_set": 5,
    "run_stat": 6,
    "p": 7,
    "current": 8,
}

DC_GEN_LIMIT_KEYS = ("_gen_p_min", "_gen_p_max", "_gen_alpha")
ZERO_BRANCH_COLS = {
    "idx": 0,
    "i_node": 1,
    "j_node": 2,
    "run_stat": 3,
    "p": 4,
    "current": 5,
}
SWITCH_COLS = {
    "idx": 0,
    "i_node": 1,
    "j_node": 2,
    "status": 3,
    "run_stat": 4,
    "p": 5,
    "current": 6,
    "closed_status_set": 7,
    "closed_status": 8,
}
BREAK_COLS = SWITCH_COLS
DCDC_COLS = {
    "idx": 0,
    "i_node": 1,
    "j_node": 2,
    "r1": 3,
    "r2": 4,
    "i_control_type": 5,
    "j_control_type": 6,
    "p_set": 7,
    "i_set": 8,
    "v_set": 9,
    "run_stat": 10,
    "i_p": 11,
    "j_p": 12,
    "i_c": 13,
    "j_c": 14,
}


def sanitize_dc_voltage_setpoints(ppc: Dict) -> list[dict]:
    """Normalize every active DC voltage-control setpoint in place."""

    corrections = []
    gen = np.asarray(ppc.get("gen", _empty(len(GEN_COLS))), dtype=np.float64)
    if gen.size:
        voltage_control = (
            (gen[:, GEN_COLS["run_stat"]] == 1)
            & (gen[:, GEN_COLS["control_type"]].astype(np.int8, copy=False) == CTRL_V)
        )
        gen[:, GEN_COLS["v_set"]], items = sanitize_fixed_setpoints(
            gen[:, GEN_COLS["v_set"]],
            voltage_control,
            device_type="DCGenerator",
            field="v_set",
            indices=gen[:, GEN_COLS["idx"]],
        )
        corrections.extend(items)

    dcdc = np.asarray(ppc.get("dcdc", _empty(len(DCDC_COLS))), dtype=np.float64)
    if dcdc.size:
        active = dcdc[:, DCDC_COLS["run_stat"]] == 1
        i_voltage = (
            dcdc[:, DCDC_COLS["i_control_type"]].astype(np.int8, copy=False) == CTRL_V
        )
        j_voltage = (
            dcdc[:, DCDC_COLS["j_control_type"]].astype(np.int8, copy=False) == CTRL_V
        )
        voltage_control = active & (i_voltage | j_voltage)
        dcdc[:, DCDC_COLS["v_set"]], items = sanitize_fixed_setpoints(
            dcdc[:, DCDC_COLS["v_set"]],
            voltage_control,
            device_type="DCDCConverter",
            field="v_set",
            indices=dcdc[:, DCDC_COLS["idx"]],
        )
        for item in items:
            row = item["row"]
            item["side"] = "i" if i_voltage[row] else "j"
        corrections.extend(items)

    append_setpoint_corrections(ppc, corrections)
    return corrections

def _build_switch_like_from_rows(
    table_rows,
    columns,
    current_scale_by_node: Dict[int, float],
    *,
    prefix: str,
    scale_optional_power: bool = True,
    p_base: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(table_rows), len(SWITCH_COLS)), dtype=np.float64)
    if not table_rows:
        return out, np.asarray([], dtype=object)
    out[:, SWITCH_COLS["idx"]] = _int_column(table_rows, columns, "idx")
    out[:, SWITCH_COLS["i_node"]] = _int_column(table_rows, columns, "i_node")
    out[:, SWITCH_COLS["j_node"]] = _int_column(table_rows, columns, "j_node")
    status, closed_status_set, closed_status = switching_status_columns(table_rows, columns)
    out[:, SWITCH_COLS["status"]] = status
    out[:, SWITCH_COLS["closed_status_set"]] = closed_status_set
    out[:, SWITCH_COLS["closed_status"]] = closed_status
    out[:, SWITCH_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
    if scale_optional_power:
        _assign_power_if_present(out, SWITCH_COLS["p"], table_rows, columns, "p", p_base)
        _assign_current_if_present(
            out,
            SWITCH_COLS["current"],
            table_rows,
            columns,
            "current",
            out[:, SWITCH_COLS["i_node"]],
            current_scale_by_node,
        )
    else:
        if "p" in columns:
            out[:, SWITCH_COLS["p"]] = _float_column(table_rows, columns, "p")
        if "current" in columns:
            out[:, SWITCH_COLS["current"]] = _float_column(table_rows, columns, "current")
    return out, _names_from_rows(table_rows, columns, prefix, out[:, SWITCH_COLS["idx"]])


def _validate_dcdc_dual_control(i_control: np.ndarray, j_control: np.ndarray) -> None:
    valid_codes = np.asarray([CTRL_P, CTRL_V, CTRL_I, CTRL_NONE], dtype=np.int64)
    bad = ~np.isin(i_control, valid_codes) | ~np.isin(j_control, valid_codes)
    i_active = i_control != CTRL_NONE
    j_active = j_control != CTRL_NONE
    bad |= i_active == j_active
    if np.any(bad):
        pos = int(np.flatnonzero(bad)[0])
        raise ValueError(
            "DCDCConverter 控制类型必须且只能一端为 P/V/I，另一端为 NONE；"
            f"第 {pos + 1} 行为 i_control_type={int(i_control[pos])}, j_control_type={int(j_control[pos])}"
        )


def _dcdc_control_columns_from_rows(table_rows, columns) -> Tuple[np.ndarray, np.ndarray]:
    has_i_control = "i_control_type" in columns
    has_j_control = "j_control_type" in columns
    if has_i_control and has_j_control:
        i_control = _code_column(
            table_rows,
            columns,
            "i_control_type",
            DCDC_SIDE_CONTROL_PARSE_CODE,
            "P",
        ).astype(np.int64, copy=False)
        j_control = _code_column(
            table_rows,
            columns,
            "j_control_type",
            DCDC_SIDE_CONTROL_PARSE_CODE,
            "NONE",
        ).astype(np.int64, copy=False)
    elif has_i_control:
        i_control = _code_column(
            table_rows,
            columns,
            "i_control_type",
            DCDC_SIDE_CONTROL_PARSE_CODE,
            "P",
        ).astype(np.int64, copy=False)
        j_control = np.full(len(table_rows), CTRL_NONE, dtype=np.int64)
    elif has_j_control:
        i_control = np.full(len(table_rows), CTRL_NONE, dtype=np.int64)
        j_control = _code_column(
            table_rows,
            columns,
            "j_control_type",
            DCDC_SIDE_CONTROL_PARSE_CODE,
            "P",
        ).astype(np.int64, copy=False)
    else:
        i_control = _code_column(
            table_rows,
            columns,
            "control_type",
            DCDC_LEGACY_CONTROL_PARSE_CODE,
            "P",
        ).astype(np.int64, copy=False)
        j_control = np.full(len(table_rows), CTRL_NONE, dtype=np.int64)
    _validate_dcdc_dual_control(i_control, j_control)
    return i_control.astype(np.float64, copy=False), j_control.astype(np.float64, copy=False)


def _build_dc_ppc_from_rows_dict(rows: Dict, source) -> Dict:
    p_base, u_scale, p_scale, i_scale, p_base_kW = _base_from_rows(rows)

    columns, table_rows = _rows_for(rows, "DCNode")
    bus = np.zeros((len(table_rows), len(BUS_COLS)), dtype=np.float64, order="F")
    if table_rows:
        _preload_numeric_columns(table_rows, columns, ("idx", "vbase", "voltage", "isl", "run_stat"))
        raw_vbase = _float_column(table_rows, columns, "vbase")
        bus[:, BUS_COLS["idx"]] = _int_column(table_rows, columns, "idx")
        bus[:, BUS_COLS["vbase"]] = raw_vbase / u_scale
        if "voltage" in columns:
            raw_voltage = _float_column(table_rows, columns, "voltage", np.nan)
            missing_voltage = ~np.isfinite(raw_voltage)
            if np.any(missing_voltage):
                raw_voltage = raw_voltage.copy()
                raw_voltage[missing_voltage] = raw_vbase[missing_voltage]
            bus[:, BUS_COLS["voltage"]] = np.divide(
                raw_voltage,
                raw_vbase,
                out=np.ones_like(raw_voltage),
                where=np.abs(raw_vbase) > 1e-12,
            )
        else:
            # 节点表未提供 voltage 列时，默认按标幺 1.0 p.u.（物理电压等于基准电压）初始化
            bus[:, BUS_COLS["voltage"]] = 1.0
        bus[:, BUS_COLS["isl"]] = _float_column(table_rows, columns, "isl", 0.0)
        bus[:, BUS_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
    bus_names = _names_from_rows(table_rows, columns, "bus", bus[:, BUS_COLS["idx"]])
    raw_vbase_by_idx = _build_node_float_lookup(
        bus[:, BUS_COLS["idx"]],
        raw_vbase if table_rows else np.empty(0, dtype=np.float64),
        0.0,
    )
    current_scale_by_node = None

    def get_current_scale_by_node():
        nonlocal current_scale_by_node
        if current_scale_by_node is None:
            current_scale_by_node = _current_scale_by_node(
                bus[:, BUS_COLS["idx"]], bus[:, BUS_COLS["vbase"]], p_base_kW, i_scale,
            )
        return current_scale_by_node

    columns, table_rows = _rows_for(rows, "DCBranch")
    branch = np.zeros((len(table_rows), len(BRANCH_COLS)), dtype=np.float64, order="F")
    if table_rows:
        _preload_numeric_columns(table_rows, columns, ("idx", "i_node", "j_node", "r", "run_stat", "i_p", "j_p", "current"))
        branch[:, BRANCH_COLS["idx"]] = _int_column(table_rows, columns, "idx")
        branch[:, BRANCH_COLS["i_node"]] = _int_column(table_rows, columns, "i_node")
        branch[:, BRANCH_COLS["j_node"]] = _int_column(table_rows, columns, "j_node")
        branch[:, BRANCH_COLS["r"]] = _float_column(table_rows, columns, "r")
        branch[:, BRANCH_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
        _assign_power_if_present(branch, BRANCH_COLS["i_p"], table_rows, columns, "i_p", p_base)
        _assign_power_if_present(branch, BRANCH_COLS["j_p"], table_rows, columns, "j_p", p_base)
        _assign_current_if_present(branch, BRANCH_COLS["current"], table_rows, columns, "current", branch[:, BRANCH_COLS["i_node"]], get_current_scale_by_node)
    branch_names = _names_from_rows(table_rows, columns, "branch", branch[:, BRANCH_COLS["idx"]])

    columns, table_rows = _rows_for(rows, "DCLoad")
    load = np.zeros((len(table_rows), len(LOAD_COLS)), dtype=np.float64, order="F")
    if table_rows:
        _preload_numeric_columns(
            table_rows, columns, ("idx", "node", "p_set", "pbase", "pv0", "pv1", "pv2", "run_stat", "p", "current")
        )
        load[:, LOAD_COLS["idx"]] = _int_column(table_rows, columns, "idx")
        load[:, LOAD_COLS["node"]] = _int_column(table_rows, columns, "node")
        p_set_column = "p_set" if "p_set" in columns else "pbase"
        load[:, LOAD_COLS["pbase"]] = _float_column(
            table_rows,
            columns,
            p_set_column,
            1.0,
        ) / p_base
        load[:, LOAD_COLS["pv0"]] = _float_column(table_rows, columns, "pv0")
        load[:, LOAD_COLS["pv1"]] = _float_column(table_rows, columns, "pv1")
        load[:, LOAD_COLS["pv2"]] = _float_column(table_rows, columns, "pv2")
        load[:, LOAD_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
        _assign_power_if_present(load, LOAD_COLS["p"], table_rows, columns, "p", p_base)
        _assign_current_if_present(load, LOAD_COLS["current"], table_rows, columns, "current", load[:, LOAD_COLS["node"]], get_current_scale_by_node)
    load_names = _names_from_rows(table_rows, columns, "load", load[:, LOAD_COLS["idx"]])

    columns, table_rows = _rows_for(rows, "DCGenerator")
    gen = np.zeros((len(table_rows), len(GEN_COLS)), dtype=np.float64, order="F")
    if table_rows:
        _preload_numeric_columns(
            table_rows, columns, ("idx", "node", "p_set", "v_set", "i_set", "run_stat", "p", "current", "p_min", "p_max", "rated_capacity", "alpha")
        )
        gen[:, GEN_COLS["idx"]] = _int_column(table_rows, columns, "idx")
        gen[:, GEN_COLS["node"]] = _int_column(table_rows, columns, "node")
        gen[:, GEN_COLS["control_type"]] = _code_column(table_rows, columns, "control_type", CTRL_CODE, "P")
        gen[:, GEN_COLS["p_set"]] = _float_column(table_rows, columns, "p_set") / p_base
        gen[:, GEN_COLS["v_set"]] = _voltage_set_column(table_rows, columns, "v_set", gen[:, GEN_COLS["node"]], raw_vbase_by_idx)
        _assign_current_if_present(gen, GEN_COLS["i_set"], table_rows, columns, "i_set", gen[:, GEN_COLS["node"]], get_current_scale_by_node)
        gen[:, GEN_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
        _assign_power_if_present(gen, GEN_COLS["p"], table_rows, columns, "p", p_base)
        _assign_current_if_present(gen, GEN_COLS["current"], table_rows, columns, "current", gen[:, GEN_COLS["node"]], get_current_scale_by_node)
    gen_names = _names_from_rows(table_rows, columns, "gen", gen[:, GEN_COLS["idx"]])
    gen_p_min = _float_column(table_rows, columns, "p_min", np.nan) / p_base
    gen_p_max = _float_column(table_rows, columns, "p_max", np.nan) / p_base
    rated_capacity = _float_column(table_rows, columns, "rated_capacity", np.nan) / p_base
    p_max_placeholder = (
        np.isfinite(gen_p_max)
        & (np.abs(gen_p_max) <= 1e-12)
        & np.isfinite(rated_capacity)
        & (rated_capacity > 0.0)
    )
    if np.any(p_max_placeholder):
        gen_p_max = gen_p_max.copy()
        gen_p_max[p_max_placeholder] = rated_capacity[p_max_placeholder]
    gen_alpha = _float_column(table_rows, columns, "alpha", 1.0)

    columns, table_rows = _rows_for(rows, "DCZeroBranch")
    zero_branch = np.zeros((len(table_rows), len(ZERO_BRANCH_COLS)), dtype=np.float64, order="F")
    if table_rows:
        _preload_numeric_columns(table_rows, columns, ("idx", "i_node", "j_node", "run_stat", "p", "current"))
        zero_branch[:, ZERO_BRANCH_COLS["idx"]] = _int_column(table_rows, columns, "idx")
        zero_branch[:, ZERO_BRANCH_COLS["i_node"]] = _int_column(table_rows, columns, "i_node")
        zero_branch[:, ZERO_BRANCH_COLS["j_node"]] = _int_column(table_rows, columns, "j_node")
        zero_branch[:, ZERO_BRANCH_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
        _assign_power_if_present(zero_branch, ZERO_BRANCH_COLS["p"], table_rows, columns, "p", p_base)
        _assign_current_if_present(zero_branch, ZERO_BRANCH_COLS["current"], table_rows, columns, "current", zero_branch[:, ZERO_BRANCH_COLS["i_node"]], get_current_scale_by_node)
    zero_branch_names = _names_from_rows(table_rows, columns, "zero_branch", zero_branch[:, ZERO_BRANCH_COLS["idx"]])

    sw_columns, sw_rows = _rows_for(rows, "DCSwitch")
    switch, switch_names = _build_switch_like_from_rows(sw_rows, sw_columns, get_current_scale_by_node, prefix="switch", p_base=p_base)
    br_columns, br_rows = _rows_for(rows, "DCBreak")
    breaker, breaker_names = _build_switch_like_from_rows(
        br_rows,
        br_columns,
        get_current_scale_by_node,
        prefix="break",
        scale_optional_power=True,
        p_base=p_base,
    )

    columns, table_rows = _rows_for(rows, "DCDCConverter")
    dcdc = np.zeros((len(table_rows), len(DCDC_COLS)), dtype=np.float64, order="F")
    if table_rows:
        _preload_numeric_columns(
            table_rows, columns, ("idx", "i_node", "j_node", "r1", "r2", "p_set", "i_set", "v_set", "run_stat", "i_p", "j_p", "i_c", "j_c")
        )
        dcdc[:, DCDC_COLS["idx"]] = _int_column(table_rows, columns, "idx")
        dcdc[:, DCDC_COLS["i_node"]] = _int_column(table_rows, columns, "i_node")
        dcdc[:, DCDC_COLS["j_node"]] = _int_column(table_rows, columns, "j_node")
        dcdc[:, DCDC_COLS["r1"]] = _float_column(table_rows, columns, "r1")
        dcdc[:, DCDC_COLS["r2"]] = _float_column(table_rows, columns, "r2")
        i_control, j_control = _dcdc_control_columns_from_rows(table_rows, columns)
        dcdc[:, DCDC_COLS["i_control_type"]] = i_control
        dcdc[:, DCDC_COLS["j_control_type"]] = j_control
        dcdc[:, DCDC_COLS["p_set"]] = _float_column(table_rows, columns, "p_set") / p_base
        # j 侧定电流控制（j_control == CTRL_I）时，i_set 必须按 j_node 电流基准标幺化
        i_control_nodes = np.where(
            j_control.astype(np.int64, copy=False) == CTRL_I,
            dcdc[:, DCDC_COLS["j_node"]],
            dcdc[:, DCDC_COLS["i_node"]],
        )
        _assign_current_if_present(dcdc, DCDC_COLS["i_set"], table_rows, columns, "i_set", i_control_nodes, get_current_scale_by_node)
        v_control_nodes = np.where(
            j_control.astype(np.int64, copy=False) == CTRL_V,
            dcdc[:, DCDC_COLS["j_node"]],
            dcdc[:, DCDC_COLS["i_node"]],
        )
        dcdc[:, DCDC_COLS["v_set"]] = _voltage_set_column(table_rows, columns, "v_set", v_control_nodes, raw_vbase_by_idx)
        dcdc[:, DCDC_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
        _assign_power_if_present(dcdc, DCDC_COLS["i_p"], table_rows, columns, "i_p", p_base)
        _assign_power_if_present(dcdc, DCDC_COLS["j_p"], table_rows, columns, "j_p", p_base)
        _assign_current_if_present(dcdc, DCDC_COLS["i_c"], table_rows, columns, "i_c", dcdc[:, DCDC_COLS["i_node"]], get_current_scale_by_node)
        _assign_current_if_present(dcdc, DCDC_COLS["j_c"], table_rows, columns, "j_c", dcdc[:, DCDC_COLS["j_node"]], get_current_scale_by_node)
    dcdc_names = _names_from_rows(table_rows, columns, "dcdc", dcdc[:, DCDC_COLS["idx"]])

    device_limits: Dict[str, Dict[str, np.ndarray]] = {}
    if bus.shape[0]:
        c_b, r_b = _rows_for(rows, "DCNode")
        bus_lim = _extract_device_limits_from_rows(
            r_b,
            c_b,
            p_base=p_base,
            v_node_values=bus[:, BUS_COLS["idx"]],
            raw_vbase_by_idx=raw_vbase_by_idx,
        )
        if bus_lim:
            device_limits["bus"] = bus_lim
    for dev_key, tbl_name, arr, cols_map, v_col, i_col in (
        ("branch", "DCBranch", branch, BRANCH_COLS, "i_node", "i_node"),
        ("load", "DCLoad", load, LOAD_COLS, "node", "node"),
        ("zero_branch", "DCZeroBranch", zero_branch, ZERO_BRANCH_COLS, "i_node", "i_node"),
        ("switch", "DCSwitch", switch, SWITCH_COLS, "i_node", "i_node"),
        ("break", "DCBreak", breaker, BREAK_COLS, "i_node", "i_node"),
    ):
        if arr.shape[0]:
            c_m, r_m = _rows_for(rows, tbl_name)
            lim = _extract_device_limits_from_rows(
                r_m,
                c_m,
                p_base=p_base,
                v_node_values=arr[:, cols_map[v_col]],
                raw_vbase_by_idx=raw_vbase_by_idx,
                i_node_values=arr[:, cols_map[i_col]],
                current_scale_by_node=get_current_scale_by_node,
            )
            if lim:
                device_limits[dev_key] = lim
    if dcdc.shape[0]:
        c_m, r_m = _rows_for(rows, "DCDCConverter")
        # DCDCConverter 在 j 侧控制时，v_min/v_max 与 i_min/i_max 按 j_node 基准缩放，与 unit_system.py 保持一致
        dcdc_j_ctrl = dcdc[:, DCDC_COLS["j_control_type"]].astype(np.int64, copy=False)
        dcdc_i_ctrl = dcdc[:, DCDC_COLS["i_control_type"]].astype(np.int64, copy=False)
        dcdc_v_nodes = np.where(
            (dcdc_j_ctrl == CTRL_V) & (dcdc_i_ctrl == CTRL_NONE),
            dcdc[:, DCDC_COLS["j_node"]],
            dcdc[:, DCDC_COLS["i_node"]],
        )
        dcdc_i_nodes = np.where(
            (dcdc_j_ctrl == CTRL_I) & (dcdc_i_ctrl == CTRL_NONE),
            dcdc[:, DCDC_COLS["j_node"]],
            dcdc[:, DCDC_COLS["i_node"]],
        )
        lim_dcdc = _extract_device_limits_from_rows(
            r_m,
            c_m,
            p_base=p_base,
            v_node_values=dcdc_v_nodes,
            raw_vbase_by_idx=raw_vbase_by_idx,
            i_node_values=dcdc_i_nodes,
            current_scale_by_node=get_current_scale_by_node,
        )
        if lim_dcdc:
            device_limits["dcdc"] = lim_dcdc
    if gen.shape[0]:
        c_g, r_g = _rows_for(rows, "DCGenerator")
        gen_lim = _extract_device_limits_from_rows(
            r_g,
            c_g,
            p_base=p_base,
            v_node_values=gen[:, GEN_COLS["node"]],
            raw_vbase_by_idx=raw_vbase_by_idx,
            i_node_values=gen[:, GEN_COLS["node"]],
            current_scale_by_node=get_current_scale_by_node,
        )
        if np.any(np.isfinite(gen_p_min)):
            gen_lim["p_min"] = gen_p_min
        if np.any(np.isfinite(gen_p_max)):
            gen_lim["p_max"] = gen_p_max
        if gen_lim:
            device_limits["gen"] = gen_lim

    ppc = {
        "format": "dc_ppc_v1",
        "source": str(source),
        "base": {
            "p_base": float(p_base),
            "u_scale": float(u_scale),
            "p_scale": float(p_scale),
            "i_scale": float(i_scale),
            "p_base_kW": float(p_base_kW),
        },
        "bus": bus,
        "branch": branch,
        "load": load,
        "gen": gen,
        "_gen_p_min": gen_p_min,
        "_gen_p_max": gen_p_max,
        "_gen_alpha": gen_alpha,
        "_device_limits": device_limits,
        "zero_branch": zero_branch,
        "switch": switch,
        "break": breaker,
        "dcdc": dcdc,
        "bus_cols": BUS_COLS,
        "branch_cols": BRANCH_COLS,
        "load_cols": LOAD_COLS,
        "gen_cols": GEN_COLS,
        "zero_branch_cols": ZERO_BRANCH_COLS,
        "switch_cols": SWITCH_COLS,
        "break_cols": BREAK_COLS,
        "dcdc_cols": DCDC_COLS,
        "ctrl": {"P": CTRL_P, "V": CTRL_V, "I": CTRL_I, "SLACK": CTRL_SLACK, "NONE": CTRL_NONE},
        "bus_name": bus_names,
        "branch_name": branch_names,
        "load_name": load_names,
        "gen_name": gen_names,
        "zero_branch_name": zero_branch_names,
        "switch_name": switch_names,
        "break_name": breaker_names,
        "dcdc_name": dcdc_names,
    }
    sanitize_dc_voltage_setpoints(ppc)
    ppc["_setpoints_preverified"] = True
    ppc["_topology_input"] = build_dc_topology_input_ppc(ppc)
    return ppc


def build_dc_ppc_from_e_file(file_path) -> Dict:
    """Build a DC ppc from an E file through the shared model factory."""
    source = resolve_project_file(file_path).resolve()
    return build_dc_ppc_from_efile_rows(source, _read_efile_rows(source))


def build_dc_ppc_from_efile_rows(file_path, rows, *, run_states_propagated: bool = False) -> Dict:
    """Build DC ppc from E rows that are already loaded in memory."""
    source = resolve_project_file(file_path).resolve()
    effective_rows, overrides = (rows, []) if run_states_propagated else propagate_composite_run_states(rows)
    ppc = _build_dc_ppc_from_rows_dict(effective_rows, source)
    ppc["source"] = str(source)
    ppc["_effective_run_state_overrides"] = overrides
    return ppc


_VALUE_FLOAT = 0
_VALUE_INT = 1
_VALUE_CTRL = 2


def _device_array(devices, width: int, specs, optional_specs=()) -> np.ndarray:
    out = np.zeros((len(devices), width), dtype=np.float64)
    for row, dev in enumerate(devices):
        values = getattr(dev, "__dict__", {})
        for col, attr, default, kind in specs:
            value = values[attr] if attr in values else getattr(dev, attr, default)
            if value is None or value == "":
                value = default
            if kind == _VALUE_INT:
                out[row, col] = int(float(value))
            elif kind == _VALUE_CTRL:
                out[row, col] = _code_value(value, CTRL_CODE, default)
            else:
                out[row, col] = float(value)
    for col, attr, default, kind in optional_specs:
        if not _has_value(devices, attr):
            continue
        for row, dev in enumerate(devices):
            values = getattr(dev, "__dict__", {})
            value = values[attr] if attr in values else getattr(dev, attr, default)
            if value is None or value == "":
                value = default
            if kind == _VALUE_INT:
                out[row, col] = int(float(value))
            elif kind == _VALUE_CTRL:
                out[row, col] = _code_value(value, CTRL_CODE, default)
            else:
                out[row, col] = float(value)
    return out


def build_dc_ppc_from_network(network) -> Dict:
    """Build a DC ppc dictionary from an already loaded DCPowerNetwork."""
    nodes = list(getattr(network, "nodes", []))
    branches = list(getattr(network, "branches", []))
    loads = list(getattr(network, "loads", []))
    generators = list(getattr(network, "generators", []))
    zero_branches = list(getattr(network, "zero_branches", []))
    switches = list(getattr(network, "switches", []))
    breakers = list(getattr(network, "breakers", []))
    dcdcs = list(getattr(network, "dcdc_converters", []))

    p_base = float(getattr(network, "p_base", 1.0))
    u_scale = float(getattr(network, "u_scale", 1.0))
    p_scale = float(getattr(network, "p_scale", 1.0))
    i_scale = float(getattr(network, "i_scale", 1.0))
    p_base_kw = float(getattr(network, "p_base_kW", p_base / p_scale))

    bus = _device_array(
        nodes,
        len(BUS_COLS),
        (
            (BUS_COLS["idx"], "idx", 0, _VALUE_INT),
            (BUS_COLS["vbase"], "vbase", 0.0, _VALUE_FLOAT),
            (BUS_COLS["voltage"], "voltage", 1.0, _VALUE_FLOAT),
            (BUS_COLS["isl"], "isl", 0.0, _VALUE_FLOAT),
            (BUS_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
        ),
    )

    branch = _device_array(
        branches,
        len(BRANCH_COLS),
        (
            (BRANCH_COLS["idx"], "idx", 0, _VALUE_INT),
            (BRANCH_COLS["i_node"], "i_node", 0, _VALUE_INT),
            (BRANCH_COLS["j_node"], "j_node", 0, _VALUE_INT),
            (BRANCH_COLS["r"], "r", 0.0, _VALUE_FLOAT),
            (BRANCH_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
        ),
        (
            (BRANCH_COLS["i_p"], "i_p", 0.0, _VALUE_FLOAT),
            (BRANCH_COLS["j_p"], "j_p", 0.0, _VALUE_FLOAT),
            (BRANCH_COLS["current"], "current", 0.0, _VALUE_FLOAT),
        ),
    )

    load = _device_array(
        loads,
        len(LOAD_COLS),
        (
            (LOAD_COLS["idx"], "idx", 0, _VALUE_INT),
            (LOAD_COLS["node"], "node", 0, _VALUE_INT),
            (LOAD_COLS["pbase"], "pbase", 1.0, _VALUE_FLOAT),
            (LOAD_COLS["pv0"], "pv0", 0.0, _VALUE_FLOAT),
            (LOAD_COLS["pv1"], "pv1", 0.0, _VALUE_FLOAT),
            (LOAD_COLS["pv2"], "pv2", 0.0, _VALUE_FLOAT),
            (LOAD_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
        ),
        (
            (LOAD_COLS["p"], "p", 0.0, _VALUE_FLOAT),
            (LOAD_COLS["current"], "current", 0.0, _VALUE_FLOAT),
        ),
    )
    # 若 DCLoad 对象携带显式 p_set，优先与 E-file 解析路径对齐使用 p_set 覆盖 pbase
    for row_l, dev_l in enumerate(loads):
        p_set_val = getattr(dev_l, "p_set", None)
        if p_set_val not in (None, ""):
            try:
                p_set_f = float(p_set_val)
                if np.isfinite(p_set_f):
                    load[row_l, LOAD_COLS["pbase"]] = p_set_f
            except (TypeError, ValueError):
                pass

    gen = _device_array(
        generators,
        len(GEN_COLS),
        (
            (GEN_COLS["idx"], "idx", 0, _VALUE_INT),
            (GEN_COLS["node"], "node", 0, _VALUE_INT),
            (GEN_COLS["control_type"], "control_type", "P", _VALUE_CTRL),
            (GEN_COLS["p_set"], "p_set", 0.0, _VALUE_FLOAT),
            (GEN_COLS["v_set"], "v_set", 1.0, _VALUE_FLOAT),
            (GEN_COLS["i_set"], "i_set", 0.0, _VALUE_FLOAT),
            (GEN_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
        ),
        (
            (GEN_COLS["p"], "p", 0.0, _VALUE_FLOAT),
            (GEN_COLS["current"], "current", 0.0, _VALUE_FLOAT),
        ),
    )
    gen_p_min = np.asarray([_float_value(dev, "p_min", np.nan) for dev in generators], dtype=np.float64)
    gen_p_max = np.asarray([_float_value(dev, "p_max", np.nan) for dev in generators], dtype=np.float64)
    gen_rated_capacity = np.asarray(
        [_float_value(dev, "rated_capacity", np.nan) for dev in generators],
        dtype=np.float64,
    )
    p_max_placeholder = (
        np.isfinite(gen_p_max)
        & (np.abs(gen_p_max) <= 1e-12)
        & np.isfinite(gen_rated_capacity)
        & (gen_rated_capacity > 0.0)
    )
    if np.any(p_max_placeholder):
        gen_p_max = gen_p_max.copy()
        gen_p_max[p_max_placeholder] = gen_rated_capacity[p_max_placeholder]
    gen_alpha = np.asarray([_float_value(dev, "alpha", 1.0) for dev in generators], dtype=np.float64)

    zero_branch = _device_array(
        zero_branches,
        len(ZERO_BRANCH_COLS),
        (
            (ZERO_BRANCH_COLS["idx"], "idx", 0, _VALUE_INT),
            (ZERO_BRANCH_COLS["i_node"], "i_node", 0, _VALUE_INT),
            (ZERO_BRANCH_COLS["j_node"], "j_node", 0, _VALUE_INT),
            (ZERO_BRANCH_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
        ),
        (
            (ZERO_BRANCH_COLS["p"], "p", 0.0, _VALUE_FLOAT),
            (ZERO_BRANCH_COLS["current"], "current", 0.0, _VALUE_FLOAT),
        ),
    )

    def build_switch_like(devices):
        out = _device_array(
            devices,
            len(SWITCH_COLS),
            (
                (SWITCH_COLS["idx"], "idx", 0, _VALUE_INT),
                (SWITCH_COLS["i_node"], "i_node", 0, _VALUE_INT),
                (SWITCH_COLS["j_node"], "j_node", 0, _VALUE_INT),
                (SWITCH_COLS["status"], "status", 1.0, _VALUE_FLOAT),
                (SWITCH_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
            ),
            (
                (SWITCH_COLS["p"], "p", 0.0, _VALUE_FLOAT),
                (SWITCH_COLS["current"], "current", 0.0, _VALUE_FLOAT),
            ),
        )
        from types import SimpleNamespace as _SNS
        from model.switching_status import normalize_switching_device_fields as _norm_sw
        for row, dev in enumerate(devices):
            _sw_tmp = _SNS()
            _norm_sw(_sw_tmp, dev)
            out[row, SWITCH_COLS["status"]] = float(_sw_tmp.status)
            out[row, SWITCH_COLS["closed_status_set"]] = float(_sw_tmp.closed_status_set)
            out[row, SWITCH_COLS["closed_status"]] = float(_sw_tmp.closed_status)
        return out

    dcdc = _device_array(
        dcdcs,
        len(DCDC_COLS),
        (
            (DCDC_COLS["idx"], "idx", 0, _VALUE_INT),
            (DCDC_COLS["i_node"], "i_node", 0, _VALUE_INT),
            (DCDC_COLS["j_node"], "j_node", 0, _VALUE_INT),
            (DCDC_COLS["r1"], "r1", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["r2"], "r2", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["p_set"], "p_set", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["i_set"], "i_set", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["v_set"], "v_set", 1.0, _VALUE_FLOAT),
            (DCDC_COLS["run_stat"], "run_stat", 1.0, _VALUE_FLOAT),
        ),
        (
            (DCDC_COLS["i_p"], "i_p", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["j_p"], "j_p", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["i_c"], "i_c", 0.0, _VALUE_FLOAT),
            (DCDC_COLS["j_c"], "j_c", 0.0, _VALUE_FLOAT),
        ),
    )
    for row, conv in enumerate(dcdcs):
        i_control = _value(conv, "i_control_type", None)
        j_control = _value(conv, "j_control_type", None)
        if i_control in (None, "") and j_control in (None, ""):
            i_control, j_control = dcdc_control_pair_from_legacy(_value(conv, "control_type", "P"))
        elif i_control in (None, ""):
            i_control = "NONE"
        elif j_control in (None, ""):
            j_control = "NONE"
        dcdc[row, DCDC_COLS["i_control_type"]] = _code_value(
            i_control,
            DCDC_SIDE_CONTROL_PARSE_CODE,
            "P",
        )
        dcdc[row, DCDC_COLS["j_control_type"]] = _code_value(
            j_control,
            DCDC_SIDE_CONTROL_PARSE_CODE,
            "NONE",
        )
    if dcdc.size:
        _validate_dcdc_dual_control(
            dcdc[:, DCDC_COLS["i_control_type"]].astype(np.int64, copy=False),
            dcdc[:, DCDC_COLS["j_control_type"]].astype(np.int64, copy=False),
        )

    device_limits: Dict[str, Dict[str, np.ndarray]] = {}
    for dev_key, dev_list in (
        ("bus", nodes),
        ("branch", branches),
        ("load", loads),
        ("zero_branch", zero_branches),
        ("switch", switches),
        ("break", breakers),
        ("dcdc", dcdcs),
    ):
        lim = _extract_device_limits_from_objects(dev_list)
        if lim:
            device_limits[dev_key] = lim
    gen_lim = _extract_device_limits_from_objects(generators)
    if np.any(np.isfinite(gen_p_min)):
        gen_lim["p_min"] = gen_p_min
    if np.any(np.isfinite(gen_p_max)):
        gen_lim["p_max"] = gen_p_max
    if gen_lim:
        device_limits["gen"] = gen_lim

    ppc = {
        "format": "dc_ppc_v1",
        "source": str(getattr(network, "source", getattr(network, "file_name", "<network>"))),
        "base": {
            "p_base": float(p_base),
            "u_scale": float(u_scale),
            "p_scale": float(p_scale),
            "i_scale": float(i_scale),
            "p_base_kW": float(p_base_kw),
        },
        "bus": bus,
        "branch": branch,
        "load": load,
        "gen": gen,
        "_gen_p_min": gen_p_min,
        "_gen_p_max": gen_p_max,
        "_gen_alpha": gen_alpha,
        "_device_limits": device_limits,
        "zero_branch": zero_branch,
        "switch": build_switch_like(switches),
        "break": build_switch_like(breakers),
        "dcdc": dcdc,
        "bus_cols": BUS_COLS,
        "branch_cols": BRANCH_COLS,
        "load_cols": LOAD_COLS,
        "gen_cols": GEN_COLS,
        "zero_branch_cols": ZERO_BRANCH_COLS,
        "switch_cols": SWITCH_COLS,
        "break_cols": BREAK_COLS,
        "dcdc_cols": DCDC_COLS,
        "ctrl": {"P": CTRL_P, "V": CTRL_V, "I": CTRL_I, "SLACK": CTRL_SLACK, "NONE": CTRL_NONE},
    }
    ppc.update(
        bus_name=_name_array(nodes, "bus"),
        branch_name=_name_array(branches, "branch"),
        load_name=_name_array(loads, "load"),
        gen_name=_name_array(generators, "gen"),
        zero_branch_name=_name_array(zero_branches, "zero_branch"),
        switch_name=_name_array(switches, "switch"),
        break_name=_name_array(breakers, "break"),
        dcdc_name=_name_array(dcdcs, "dcdc"),
    )
    sanitize_dc_voltage_setpoints(ppc)
    ppc["_setpoints_preverified"] = True
    ppc["_topology_input"] = build_dc_topology_input_ppc(ppc)
    return ppc


def _build_dc_ppc_from_model(model, *, units_already_normalized: bool = False):
    from dc_model import DCPowerNetwork as ObjectDCPowerNetwork

    network = ObjectDCPowerNetwork()
    network.model = model
    network._load_from_model(units_already_normalized=units_already_normalized)
    ppc = build_dc_ppc_from_network(network)
    network.ppc = ppc
    return network, ppc


def build_dc_ppc_from_model(model):
    return _build_dc_ppc_from_model(model)


def build_dc_network_from_ppc(ppc: Dict):
    from dc_model import (
        DCBreak,
        DCBranch,
        DCDCConverter,
        DCGenerator,
        DCLoad,
        DCNode,
        DCPowerNetwork,
        DCSwitch,
        DCZeroBranch,
    )

    def names(key: str, prefix: str, count: int):
        values = ppc.get(key)
        if values is None:
            return [f"{prefix}_{idx}" for idx in range(count)]
        return [str(value) for value in values]

    ctrl_name = {CTRL_P: "P", CTRL_V: "V", CTRL_I: "I", CTRL_SLACK: "SLACK"}
    bus_names = names("bus_name", "bus", ppc["bus"].shape[0])
    branch_names = names("branch_name", "branch", ppc["branch"].shape[0])
    load_names = names("load_name", "load", ppc["load"].shape[0])
    gen_names = names("gen_name", "gen", ppc["gen"].shape[0])
    gen_p_min = _optional_ppc_vector(ppc, "_gen_p_min", len(gen_names))
    gen_p_max = _optional_ppc_vector(ppc, "_gen_p_max", len(gen_names))
    gen_alpha = _optional_ppc_vector(ppc, "_gen_alpha", len(gen_names), default=1.0)
    zero_branch_names = names("zero_branch_name", "zero_branch", ppc["zero_branch"].shape[0])
    switch_names = names("switch_name", "switch", ppc["switch"].shape[0])
    break_names = names("break_name", "break", ppc.get("break", _empty(len(BREAK_COLS))).shape[0])
    dcdc_names = names("dcdc_name", "dcdc", ppc["dcdc"].shape[0])

    network = DCPowerNetwork()
    base = ppc["base"]
    network.ppc = ppc
    network.p_base = float(base["p_base"])
    network.u_scale = float(base["u_scale"])
    network.p_scale = float(base["p_scale"])
    network.i_scale = float(base["i_scale"])
    network.p_base_kW = float(base["p_base_kW"])
    network.nodes = [
        DCNode(
            int(row[BUS_COLS["idx"]]),
            float(row[BUS_COLS["vbase"]]),
            float(row[BUS_COLS["voltage"]]),
            int(row[BUS_COLS["run_stat"]]),
        )
        for row in ppc["bus"]
    ]
    for node in network.nodes:
        node.isl = None
        node.isl_obj = None
        node.v_set = 1.0
        node.v_gens = []
        node.v_dcdcs = []
        node.is_slack = False
        node.bus = None
        node.bus_obj = None
        node.generators = []
        node.loads = []
        node.branches = []
        node.switches = []
        node.breakers = []
        node.dcdc_converters = []
        node.zero_branches = []

    network.branches = [
        DCBranch(
            int(row[BRANCH_COLS["idx"]]),
            int(row[BRANCH_COLS["i_node"]]),
            int(row[BRANCH_COLS["j_node"]]),
            float(row[BRANCH_COLS["r"]]),
            int(row[BRANCH_COLS["run_stat"]]),
        )
        for row in ppc["branch"]
    ]

    network.loads = [
        DCLoad(
            int(row[LOAD_COLS["idx"]]),
            int(row[LOAD_COLS["node"]]),
            float(row[LOAD_COLS["pbase"]]),
            float(row[LOAD_COLS["pv0"]]),
            float(row[LOAD_COLS["pv1"]]),
            float(row[LOAD_COLS["pv2"]]),
            int(row[LOAD_COLS["run_stat"]]),
        )
        for row in ppc["load"]
    ]

    network.generators = [
        DCGenerator(
            int(row[GEN_COLS["idx"]]),
            int(row[GEN_COLS["node"]]),
            ctrl_name.get(int(row[GEN_COLS["control_type"]]), "P"),
            float(row[GEN_COLS["p_set"]]),
            float(row[GEN_COLS["v_set"]]),
            float(row[GEN_COLS["i_set"]]),
            int(row[GEN_COLS["run_stat"]]),
            float(gen_p_min[pos]) if np.isfinite(gen_p_min[pos]) else None,
            float(gen_p_max[pos]) if np.isfinite(gen_p_max[pos]) else None,
            float(gen_alpha[pos]) if np.isfinite(gen_alpha[pos]) else 1.0,
        )
        for pos, row in enumerate(ppc["gen"])
    ]

    network.zero_branches = [
        DCZeroBranch(
            int(row[ZERO_BRANCH_COLS["idx"]]),
            int(row[ZERO_BRANCH_COLS["i_node"]]),
            int(row[ZERO_BRANCH_COLS["j_node"]]),
            int(row[ZERO_BRANCH_COLS["run_stat"]]),
        )
        for row in ppc["zero_branch"]
    ]

    network.switches = [
        DCSwitch(
            int(row[SWITCH_COLS["idx"]]),
            int(row[SWITCH_COLS["i_node"]]),
            int(row[SWITCH_COLS["j_node"]]),
            int(row[SWITCH_COLS["status"]]),
            int(row[SWITCH_COLS["run_stat"]]),
            closed_status_set=int(row[SWITCH_COLS["closed_status_set"]]),
            closed_status=int(row[SWITCH_COLS["closed_status"]]),
        )
        for row in ppc["switch"]
    ]

    network.breakers = [
        DCBreak(
            int(row[BREAK_COLS["idx"]]),
            int(row[BREAK_COLS["i_node"]]),
            int(row[BREAK_COLS["j_node"]]),
            int(row[BREAK_COLS["status"]]),
            int(row[BREAK_COLS["run_stat"]]),
            closed_status_set=int(row[BREAK_COLS["closed_status_set"]]),
            closed_status=int(row[BREAK_COLS["closed_status"]]),
        )
        for row in ppc.get("break", _empty(len(BREAK_COLS)))
    ]

    network.dcdc_converters = [
        DCDCConverter(
            int(row[DCDC_COLS["idx"]]),
            int(row[DCDC_COLS["i_node"]]),
            int(row[DCDC_COLS["j_node"]]),
            float(row[DCDC_COLS["r1"]]),
            float(row[DCDC_COLS["r2"]]),
            DCDC_SIDE_CONTROL_LABEL.get(int(row[DCDC_COLS["i_control_type"]]), "P"),
            DCDC_SIDE_CONTROL_LABEL.get(int(row[DCDC_COLS["j_control_type"]]), "NONE"),
            float(row[DCDC_COLS["p_set"]]),
            float(row[DCDC_COLS["i_set"]]),
            float(row[DCDC_COLS["v_set"]]),
            int(row[DCDC_COLS["run_stat"]]),
        )
        for row in ppc["dcdc"]
    ]

    network.node_dict = {}
    network.switch_dict = {}
    network.break_dict = {}
    network.load_dict = {}
    network.generator_dict = {}
    network.zero_branch_dict = {}
    network.branch_dict = {}
    network.zero_branche_dict = network.zero_branch_dict
    network.branche_dict = network.branch_dict
    network.dcdc_converter_dict = {}
    network.islands = []

    for obj, name in zip(network.nodes, bus_names):
        obj.name = name
        obj.is_alive = False
    for obj, row, name in zip(network.branches, ppc["branch"], branch_names):
        obj.name = name
        obj.i_p = float(row[BRANCH_COLS["i_p"]])
        obj.j_p = float(row[BRANCH_COLS["j_p"]])
        obj.current = float(row[BRANCH_COLS["current"]])
        obj.is_alive = False
    for obj, row, name in zip(network.loads, ppc["load"], load_names):
        obj.name = name
        obj.p = float(row[LOAD_COLS["p"]])
        obj.current = float(row[LOAD_COLS["current"]])
        obj.is_alive = False
    for obj, row, name in zip(network.generators, ppc["gen"], gen_names):
        obj.name = name
        obj.p = float(row[GEN_COLS["p"]])
        obj.current = float(row[GEN_COLS["current"]])
        obj.is_alive = False
    for obj, row, name in zip(network.zero_branches, ppc["zero_branch"], zero_branch_names):
        obj.name = name
        obj.p = float(row[ZERO_BRANCH_COLS["p"]])
        obj.current = float(row[ZERO_BRANCH_COLS["current"]])
        obj.is_alive = False
    for obj, row, name in zip(network.switches, ppc["switch"], switch_names):
        obj.name = name
        obj.p = float(row[SWITCH_COLS["p"]])
        obj.current = float(row[SWITCH_COLS["current"]])
        obj.is_alive = False
    for obj, row, name in zip(network.breakers, ppc.get("break", _empty(len(BREAK_COLS))), break_names):
        obj.name = name
        obj.p = float(row[BREAK_COLS["p"]])
        obj.current = float(row[BREAK_COLS["current"]])
        obj.is_alive = False
    for obj, row, name in zip(network.dcdc_converters, ppc["dcdc"], dcdc_names):
        obj.name = name
        obj.i_p = float(row[DCDC_COLS["i_p"]])
        obj.j_p = float(row[DCDC_COLS["j_p"]])
        obj.i_c = float(row[DCDC_COLS["i_c"]])
        obj.j_c = float(row[DCDC_COLS["j_c"]])
        obj.is_alive = False
    return network
