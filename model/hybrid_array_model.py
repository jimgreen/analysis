import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
ROOT_DIR = MODEL_DIR.parent
for path in (MODEL_DIR, ROOT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ac_array_model import (
    ACAC_COLS,
    ACAC_SIDE_CONTROL_LABEL,
    BUS_COLS as AC_BUS_COLS,
    _build_ac_ppc_from_model,
    build_ac_network_from_ppc as _build_ac_network_from_ppc,
    build_ac_ppc_from_efile_rows,
)
from dc_array_model import (
    BUS_COLS as DC_BUS_COLS,
    _build_dc_ppc_from_model,
    build_dc_network_from_ppc as _build_dc_network_from_ppc,
    build_dc_ppc_from_efile_rows,
)
from efile_read import _read_efile_rows, efile_factory_from_file, efile_factory_from_rows
from model.effective_state import propagate_composite_run_states
from model.array_common import (
    _build_node_float_lookup,
    _cell,
    _code_column,
    _current_scale_by_node,
    _empty,
    _extract_device_limits_from_objects,
    _extract_device_limits_from_rows,
    _float_cell,
    _float_column,
    _int_cell,
    _int_column,
    _names_from_rows,
    _preload_numeric_columns,
    _raw_vbase_by_node,
    _rows_for,
    _scale_by_node,
)
from model.setpoint_validation import (
    append_setpoint_corrections,
    sanitize_fixed_setpoints,
)
from unit_system import normalize_model_named_units
from unit_system import ac_current_base_ka, dc_current_base_ka


DCAC_AC_CONTROL_CODE = {"NONE": 0, "PQ": 1, "PV": 2, "PH": 3}
DCAC_DC_CONTROL_CODE = {"NONE": 0, "P": 1, "V": 2, "I": 3}
DCAC_AC_CONTROL_LABEL = {value: key for key, value in DCAC_AC_CONTROL_CODE.items()}
DCAC_DC_CONTROL_LABEL = {value: key for key, value in DCAC_DC_CONTROL_CODE.items()}
DCAC_AC_CONTROL_PARSE_CODE = {
    **DCAC_AC_CONTROL_CODE,
    "UNSPEC": DCAC_AC_CONTROL_CODE["NONE"],
    "UNDEFINED": DCAC_AC_CONTROL_CODE["NONE"],
    "NA": DCAC_AC_CONTROL_CODE["NONE"],
    "不定": DCAC_AC_CONTROL_CODE["NONE"],
}
DCAC_DC_CONTROL_PARSE_CODE = {
    **DCAC_DC_CONTROL_CODE,
    "UNSPEC": DCAC_DC_CONTROL_CODE["NONE"],
    "UNDEFINED": DCAC_DC_CONTROL_CODE["NONE"],
    "NA": DCAC_DC_CONTROL_CODE["NONE"],
    "不定": DCAC_DC_CONTROL_CODE["NONE"],
}
DCAC_DEVICE_TYPE_CODE = {
    "DCACConverter": 1,
    "ACDCConverter": 2,
}
DCAC_DEVICE_TYPE_LABEL = {value: key for key, value in DCAC_DEVICE_TYPE_CODE.items()}
_DCAC_DEVICE_TYPE_BY_TOKEN = {
    "DCAC": "DCACConverter",
    "DCACCONVERTER": "DCACConverter",
    "ACDC": "ACDCConverter",
    "ACDCCONVERTER": "ACDCConverter",
}
DCAC_SUPPORTED_CONTROL_PAIRS = frozenset(
    {
        ("PQ", "V"),
        ("PH", "NONE"),
        ("PQ", "NONE"),
        ("NONE", "P"),
    }
)


def normalize_dcac_ac_control_type(value) -> str:
    token = str(value or "NONE").upper()
    code = DCAC_AC_CONTROL_PARSE_CODE.get(token)
    if code is None:
        raise ValueError(f"未知 DCACConverter AC 控制模式: {value}")
    return DCAC_AC_CONTROL_LABEL[code]


def normalize_dcac_dc_control_type(value) -> str:
    token = str(value or "NONE").upper()
    code = DCAC_DC_CONTROL_PARSE_CODE.get(token)
    if code is None:
        raise ValueError(f"未知 DCACConverter DC 控制模式: {value}")
    return DCAC_DC_CONTROL_LABEL[code]


def validate_dcac_control_types(ac_control_type, dc_control_type) -> Tuple[str, str]:
    ac_label = normalize_dcac_ac_control_type(ac_control_type)
    dc_label = normalize_dcac_dc_control_type(dc_control_type)
    if (ac_label, dc_label) not in DCAC_SUPPORTED_CONTROL_PAIRS:
        raise ValueError(f"不支持的 DCACConverter 控制组合: ({ac_label}, {dc_label})")
    return ac_label, dc_label


def normalize_dcac_device_type(dev_type) -> str:
    """Return compatibility metadata without using it for calculation.

    Every row in the ``DCACConverter`` table has the same terminal-oriented
    power convention.  Model-specific values such as ``wind-acdc-converter``
    describe equipment ownership and must not block or alter the solver.
    """
    token = "".join(
        char
        for char in str(dev_type or "DCACConverter").upper()
        if char.isalnum()
    )
    return _DCAC_DEVICE_TYPE_BY_TOKEN.get(token, "DCACConverter")


DCAC_COLS = {
    "idx": 0,
    "ac_node": 1,
    "dc_node": 2,
    "r1": 3,
    "r2": 4,
    "ac_control_type": 5,
    "dc_control_type": 6,
    "p_ac_set": 7,
    "q_ac_set": 8,
    "v_ac_set": 9,
    "v_dc_set": 10,
    "run_stat": 11,
    "dc_p": 12,
    "ac_p": 13,
    "ac_q": 14,
    "dc_i": 15,
    "ac_i": 16,
    "dev_type": 17,
    "p_dc_set": 18,
}


def sanitize_dcac_voltage_setpoints(ppc: Dict) -> list[dict]:
    """Normalize active DCAC voltage-control setpoints in place."""

    dcac = np.asarray(ppc.get("dcac", _empty(len(DCAC_COLS))), dtype=np.float64)
    if not dcac.size:
        return []
    active = dcac[:, DCAC_COLS["run_stat"]] == 1
    corrections = []
    controls = (
        (
            "ac",
            "v_ac_set",
            active
            & np.isin(
                dcac[:, DCAC_COLS["ac_control_type"]].astype(np.int8, copy=False),
                (DCAC_AC_CONTROL_CODE["PV"], DCAC_AC_CONTROL_CODE["PH"]),
            ),
        ),
        (
            "dc",
            "v_dc_set",
            active
            & (
                dcac[:, DCAC_COLS["dc_control_type"]].astype(np.int8, copy=False)
                == DCAC_DC_CONTROL_CODE["V"]
            ),
        ),
    )
    for side, field, mask in controls:
        dcac[:, DCAC_COLS[field]], items = sanitize_fixed_setpoints(
            dcac[:, DCAC_COLS[field]],
            mask,
            device_type="DCACConverter",
            field=field,
            indices=dcac[:, DCAC_COLS["idx"]],
            side=side,
        )
        corrections.extend(items)
    ppc["dcac"] = dcac
    append_setpoint_corrections(ppc, corrections)
    objects = list(ppc.get("dcac_objects") or ())
    if len(objects) == dcac.shape[0]:
        for pos, obj in enumerate(objects):
            obj.v_ac_set = float(dcac[pos, DCAC_COLS["v_ac_set"]])
            obj.v_dc_set = float(dcac[pos, DCAC_COLS["v_dc_set"]])
    return corrections


def _attr(obj, attr: str, default=""):
    value = getattr(obj, attr, default)
    return default if value in (None, "") else value


def _float_attr(obj, attr: str, default: float = 0.0) -> float:
    value = _attr(obj, attr, default)
    return default if value in (None, "") else float(value)


def _int_attr(obj, attr: str, default: int = 0) -> int:
    value = _attr(obj, attr, default)
    return default if value in (None, "") else int(float(value))


def _raw_vbase_maps(ac_ppc: Dict, dc_ppc: Dict):
    """构建交直流节点电压基准向量化查找表；电流基准表按需懒构造。"""
    ac_base = ac_ppc["base"]
    p_base_kW = float(ac_base["p_base_kW"])
    ac_u_scale = float(ac_base["u_scale"])
    ac_i_scale = float(ac_base["i_scale"])
    dc_base = dc_ppc["base"]
    dc_u_scale = float(dc_base["u_scale"])
    dc_i_scale = float(dc_base["i_scale"])
    ac_ids = ac_ppc["bus"][:, AC_BUS_COLS["idx"]]
    dc_ids = dc_ppc["bus"][:, DC_BUS_COLS["idx"]]
    ac_vbase = ac_ppc["bus"][:, AC_BUS_COLS["vbase"]]
    dc_vbase = dc_ppc["bus"][:, DC_BUS_COLS["vbase"]]
    ac_raw_vbase = _build_node_float_lookup(ac_ids, ac_vbase * ac_u_scale, 0.0)
    dc_raw_vbase = _build_node_float_lookup(dc_ids, dc_vbase * dc_u_scale, 0.0)
    ac_current_cache = [None]
    dc_current_cache = [None]

    def get_ac_current():
        if ac_current_cache[0] is None:
            ac_current_cache[0] = _current_scale_by_node(ac_ids, ac_vbase, p_base_kW, ac_i_scale, ac=True)
        return ac_current_cache[0]

    def get_dc_current():
        if dc_current_cache[0] is None:
            dc_current_cache[0] = _current_scale_by_node(dc_ids, dc_vbase, p_base_kW, dc_i_scale)
        return dc_current_cache[0]

    return ac_raw_vbase, dc_raw_vbase, get_ac_current, get_dc_current


def _ppc_bus_value_by_node(ppc: Dict, node_values: np.ndarray, col: int, default: float = 0.0) -> np.ndarray:
    bus = np.asarray(ppc.get("bus", np.zeros((0, 0))), dtype=np.float64)
    if bus.size == 0:
        return np.full(node_values.shape, default, dtype=np.float64)
    lookup = _build_node_float_lookup(bus[:, 0], bus[:, col], default)
    if hasattr(lookup, "lookup_array"):
        return lookup.lookup_array(node_values, default)
    getter = lookup.get
    nodes = np.asarray(node_values, dtype=np.int64).reshape(-1)
    return np.fromiter((getter(node, default) for node in nodes.tolist()), dtype=np.float64, count=nodes.size).reshape(
        node_values.shape
    )


def _voltage_set_column(
    table_rows,
    columns,
    attr: str,
    node_values: np.ndarray,
    raw_vbase_by_idx,
    *,
    default: float = 1.0,
) -> np.ndarray:
    if attr not in columns:
        return np.full(len(table_rows), default, dtype=np.float64)
    # 缺失值先读作 NaN 并直接回填标幺 default（与 array_common._voltage_set_column 对齐），
    # 防止缺失设定值按 1.0 kV 除以 raw_vbase 产生 1/raw_vbase 的错误标幺电压目标
    raw = _float_column(table_rows, columns, attr, np.nan)
    raw_vbase = _raw_vbase_by_node(node_values.astype(np.int64, copy=False), raw_vbase_by_idx)
    valid = np.isfinite(raw) & (np.abs(raw_vbase) > 1e-12)
    return np.divide(raw, raw_vbase, out=np.full_like(raw, default, dtype=np.float64), where=valid)


def _power_column(table_rows, columns, attr: str, p_base: float) -> np.ndarray:
    return _float_column(table_rows, columns, attr) / p_base


def _current_column(
    table_rows,
    columns,
    attr: str,
    node_values: np.ndarray,
    current_scale_by_node,
) -> np.ndarray:
    if callable(current_scale_by_node):
        current_scale_by_node = current_scale_by_node()
    raw = _float_column(table_rows, columns, attr)
    scales = _scale_by_node(node_values.astype(np.int64, copy=False), current_scale_by_node)
    return np.divide(raw, scales, out=np.zeros_like(raw), where=np.abs(scales) > 1e-12)


def _names(devices, count: int, fallback_prefix: str) -> np.ndarray:
    return np.asarray(
        [
            str(_attr(dev, "name", f"{fallback_prefix}_{idx}") or f"{fallback_prefix}_{idx}")
            for idx, dev in enumerate(devices[:count])
        ],
        dtype=object,
    )


def _build_dcac(model) -> Tuple[np.ndarray, np.ndarray]:
    converters = list(getattr(model, "DCACConverter", []))
    if not converters:
        return _empty(len(DCAC_COLS)), np.asarray([], dtype=object)
    out = np.zeros((len(converters), len(DCAC_COLS)), dtype=np.float64)
    names = _names(converters, len(converters), "dcac")
    for pos, conv in enumerate(converters):
        out[pos, DCAC_COLS["idx"]] = _int_attr(conv, "idx", pos)
        out[pos, DCAC_COLS["ac_node"]] = _int_attr(conv, "ac_node")
        out[pos, DCAC_COLS["dc_node"]] = _int_attr(conv, "dc_node")
        out[pos, DCAC_COLS["r1"]] = _float_attr(conv, "r1")
        out[pos, DCAC_COLS["r2"]] = _float_attr(conv, "r2")
        ac_ctrl, dc_ctrl = validate_dcac_control_types(
            _attr(conv, "ac_control_type", ""),
            _attr(conv, "dc_control_type", ""),
        )
        out[pos, DCAC_COLS["ac_control_type"]] = DCAC_AC_CONTROL_CODE[ac_ctrl]
        out[pos, DCAC_COLS["dc_control_type"]] = DCAC_DC_CONTROL_CODE[dc_ctrl]
        out[pos, DCAC_COLS["p_ac_set"]] = _float_attr(conv, "p_ac_set")
        out[pos, DCAC_COLS["p_dc_set"]] = _float_attr(conv, "p_dc_set")
        out[pos, DCAC_COLS["q_ac_set"]] = _float_attr(conv, "q_ac_set")
        out[pos, DCAC_COLS["v_ac_set"]] = _float_attr(conv, "v_ac_set")
        out[pos, DCAC_COLS["v_dc_set"]] = _float_attr(conv, "v_dc_set")
        out[pos, DCAC_COLS["run_stat"]] = _float_attr(conv, "run_stat", 1.0)
        out[pos, DCAC_COLS["dc_p"]] = _float_attr(conv, "dc_p")
        out[pos, DCAC_COLS["ac_p"]] = _float_attr(conv, "ac_p")
        out[pos, DCAC_COLS["ac_q"]] = _float_attr(conv, "ac_q")
        out[pos, DCAC_COLS["dc_i"]] = _float_attr(conv, "dc_i")
        out[pos, DCAC_COLS["ac_i"]] = _float_attr(conv, "ac_i")
        dev_type = normalize_dcac_device_type(_attr(conv, "dev_type", "DCACConverter"))
        out[pos, DCAC_COLS["dev_type"]] = DCAC_DEVICE_TYPE_CODE[dev_type]
    return out, names


def _converter_classes():
    if __package__ == "model":
        from model.ac_model import ACACConverter
        from model.hybrid_model import DCACConverter
    else:
        from ac_model import ACACConverter
        from hybrid_model import DCACConverter

    return DCACConverter, ACACConverter


def _build_dcac_with_objects(model) -> Tuple[np.ndarray, np.ndarray, list]:
    converters = list(getattr(model, "DCACConverter", []))
    if not converters:
        return _empty(len(DCAC_COLS)), np.asarray([], dtype=object), []
    DCACConverter, _ACACConverter = _converter_classes()
    out = np.zeros((len(converters), len(DCAC_COLS)), dtype=np.float64)
    names = _names(converters, len(converters), "dcac")
    objects = []
    for pos, conv in enumerate(converters):
        idx = _int_attr(conv, "idx", pos)
        ac_node = _int_attr(conv, "ac_node")
        dc_node = _int_attr(conv, "dc_node")
        r1 = _float_attr(conv, "r1")
        r2 = _float_attr(conv, "r2")
        ac_control_type, dc_control_type = validate_dcac_control_types(
            _attr(conv, "ac_control_type", ""),
            _attr(conv, "dc_control_type", ""),
        )
        ac_control_code = DCAC_AC_CONTROL_CODE[ac_control_type]
        dc_control_code = DCAC_DC_CONTROL_CODE[dc_control_type]
        p_ac_set = _float_attr(conv, "p_ac_set")
        p_dc_set = _float_attr(conv, "p_dc_set")
        q_ac_set = _float_attr(conv, "q_ac_set")
        v_ac_set = _float_attr(conv, "v_ac_set")
        v_dc_set = _float_attr(conv, "v_dc_set")
        run_stat = _int_attr(conv, "run_stat", 1)
        dc_p = _float_attr(conv, "dc_p")
        ac_p = _float_attr(conv, "ac_p")
        ac_q = _float_attr(conv, "ac_q")
        dc_i = _float_attr(conv, "dc_i")
        ac_i = _float_attr(conv, "ac_i")
        dev_type = normalize_dcac_device_type(_attr(conv, "dev_type", "DCACConverter"))
        out[pos, DCAC_COLS["idx"]] = idx
        out[pos, DCAC_COLS["ac_node"]] = ac_node
        out[pos, DCAC_COLS["dc_node"]] = dc_node
        out[pos, DCAC_COLS["r1"]] = r1
        out[pos, DCAC_COLS["r2"]] = r2
        out[pos, DCAC_COLS["ac_control_type"]] = ac_control_code
        out[pos, DCAC_COLS["dc_control_type"]] = dc_control_code
        out[pos, DCAC_COLS["p_ac_set"]] = p_ac_set
        out[pos, DCAC_COLS["p_dc_set"]] = p_dc_set
        out[pos, DCAC_COLS["q_ac_set"]] = q_ac_set
        out[pos, DCAC_COLS["v_ac_set"]] = v_ac_set
        out[pos, DCAC_COLS["v_dc_set"]] = v_dc_set
        out[pos, DCAC_COLS["run_stat"]] = run_stat
        out[pos, DCAC_COLS["dc_p"]] = dc_p
        out[pos, DCAC_COLS["ac_p"]] = ac_p
        out[pos, DCAC_COLS["ac_q"]] = ac_q
        out[pos, DCAC_COLS["dc_i"]] = dc_i
        out[pos, DCAC_COLS["ac_i"]] = ac_i
        out[pos, DCAC_COLS["dev_type"]] = DCAC_DEVICE_TYPE_CODE[dev_type]
        obj = DCACConverter(
            idx,
            ac_node,
            dc_node,
            r1,
            r2,
            DCAC_AC_CONTROL_LABEL.get(ac_control_code, "NONE"),
            DCAC_DC_CONTROL_LABEL.get(dc_control_code, "NONE"),
            p_ac_set,
            q_ac_set,
            v_ac_set,
            v_dc_set,
            run_stat,
            dev_type=dev_type,
            p_dc_set=p_dc_set,
        )
        obj.name = str(names[pos])
        obj.dc_p = dc_p
        obj.ac_p = ac_p
        obj.ac_q = ac_q
        obj.dc_i = dc_i
        obj.ac_i = ac_i
        obj.is_alive = False
        objects.append(obj)
    return out, names, objects


def _build_dcac_from_rows(
    rows: Dict,
    ac_ppc: Dict,
    dc_ppc: Dict,
    *,
    build_objects: bool = True,
    vbase_maps: Optional[Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, list]:
    columns, table_rows = _rows_for(rows, "DCACConverter")
    if not table_rows:
        return _empty(len(DCAC_COLS)), np.asarray([], dtype=object), []
    if "control_type" in columns:
        raise ValueError("DCACConverter 已取消 control_type，请使用 ac_control_type 和 dc_control_type")
    required_columns = {"ac_control_type", "dc_control_type", "p_ac_set", "p_dc_set"}
    missing_columns = sorted(required_columns - set(columns))
    if missing_columns:
        raise ValueError(f"DCACConverter 缺少必需字段: {', '.join(missing_columns)}")
    p_base = float(ac_ppc["base"]["p_base"])
    ac_raw_vbase, dc_raw_vbase, ac_current, dc_current = (
        _raw_vbase_maps(ac_ppc, dc_ppc) if vbase_maps is None else vbase_maps
    )
    _preload_numeric_columns(
        table_rows,
        columns,
        ("idx", "ac_node", "dc_node", "r1", "r2", "p_ac_set", "p_dc_set", "q_ac_set", "v_ac_set", "v_dc_set", "run_stat", "dc_p", "ac_p", "ac_q", "dc_i", "ac_i"),
    )
    out = np.zeros((len(table_rows), len(DCAC_COLS)), dtype=np.float64, order="F")
    out[:, DCAC_COLS["idx"]] = _int_column(table_rows, columns, "idx")
    out[:, DCAC_COLS["ac_node"]] = _int_column(table_rows, columns, "ac_node")
    out[:, DCAC_COLS["dc_node"]] = _int_column(table_rows, columns, "dc_node")
    out[:, DCAC_COLS["r1"]] = _float_column(table_rows, columns, "r1")
    out[:, DCAC_COLS["r2"]] = _float_column(table_rows, columns, "r2")
    n_conv = len(table_rows)
    ac_ctrl_toks = table_rows.flat_str_column(columns["ac_control_type"]) if hasattr(table_rows, "flat_str_column") else None
    dc_ctrl_toks = table_rows.flat_str_column(columns["dc_control_type"]) if hasattr(table_rows, "flat_str_column") else None
    if ac_ctrl_toks is not None and dc_ctrl_toks is not None:
        # 仅对唯一控制模式组合做一次合法性校验，避免逐行物化扁平表
        pair_cache = {}
        ac_codes = np.empty(n_conv, dtype=np.float64)
        dc_codes = np.empty(n_conv, dtype=np.float64)
        for pos, pair in enumerate(zip(ac_ctrl_toks, dc_ctrl_toks)):
            coded = pair_cache.get(pair)
            if coded is None:
                ac_c, dc_c = validate_dcac_control_types(pair[0], pair[1])
                coded = (float(DCAC_AC_CONTROL_CODE[ac_c]), float(DCAC_DC_CONTROL_CODE[dc_c]))
                pair_cache[pair] = coded
            ac_codes[pos] = coded[0]
            dc_codes[pos] = coded[1]
        out[:, DCAC_COLS["ac_control_type"]] = ac_codes
        out[:, DCAC_COLS["dc_control_type"]] = dc_codes
    else:
        control_pairs = [
            validate_dcac_control_types(
                _cell(row, columns["ac_control_type"], "NONE"),
                _cell(row, columns["dc_control_type"], "NONE"),
            )
            for row in table_rows
        ]
        out[:, DCAC_COLS["ac_control_type"]] = np.asarray(
            [DCAC_AC_CONTROL_CODE[ac_control] for ac_control, _dc_control in control_pairs],
            dtype=np.float64,
        )
        out[:, DCAC_COLS["dc_control_type"]] = np.asarray(
            [DCAC_DC_CONTROL_CODE[dc_control] for _ac_control, dc_control in control_pairs],
            dtype=np.float64,
        )
    out[:, DCAC_COLS["p_ac_set"]] = _power_column(table_rows, columns, "p_ac_set", p_base)
    out[:, DCAC_COLS["p_dc_set"]] = _power_column(table_rows, columns, "p_dc_set", p_base)
    out[:, DCAC_COLS["q_ac_set"]] = _power_column(table_rows, columns, "q_ac_set", p_base)
    out[:, DCAC_COLS["v_ac_set"]] = _voltage_set_column(
        table_rows,
        columns,
        "v_ac_set",
        out[:, DCAC_COLS["ac_node"]],
        ac_raw_vbase,
        default=0.0,
    )
    out[:, DCAC_COLS["v_dc_set"]] = _voltage_set_column(
        table_rows,
        columns,
        "v_dc_set",
        out[:, DCAC_COLS["dc_node"]],
        dc_raw_vbase,
        default=0.0,
    )
    ac_ctrl = out[:, DCAC_COLS["ac_control_type"]].astype(np.int64, copy=False)
    dc_ctrl = out[:, DCAC_COLS["dc_control_type"]].astype(np.int64, copy=False)
    ac_voltage_ctrl = ac_ctrl == DCAC_AC_CONTROL_CODE["PH"]
    if np.any(ac_voltage_ctrl):
        fallback = _ppc_bus_value_by_node(ac_ppc, out[:, DCAC_COLS["ac_node"]], 2, default=1.0)
        missing = ac_voltage_ctrl & (np.abs(out[:, DCAC_COLS["v_ac_set"]]) <= 1e-12)
        out[missing, DCAC_COLS["v_ac_set"]] = fallback[missing]
    dc_voltage_ctrl = dc_ctrl == DCAC_DC_CONTROL_CODE["V"]
    if np.any(dc_voltage_ctrl):
        fallback = _ppc_bus_value_by_node(dc_ppc, out[:, DCAC_COLS["dc_node"]], 2, default=1.0)
        missing = dc_voltage_ctrl & (np.abs(out[:, DCAC_COLS["v_dc_set"]]) <= 1e-12)
        out[missing, DCAC_COLS["v_dc_set"]] = fallback[missing]
    out[:, DCAC_COLS["run_stat"]] = _float_column(table_rows, columns, "run_stat", 1.0)
    if "dc_p" in columns:
        out[:, DCAC_COLS["dc_p"]] = _power_column(table_rows, columns, "dc_p", p_base)
    if "ac_p" in columns:
        out[:, DCAC_COLS["ac_p"]] = _power_column(table_rows, columns, "ac_p", p_base)
    if "ac_q" in columns:
        out[:, DCAC_COLS["ac_q"]] = _power_column(table_rows, columns, "ac_q", p_base)
    if "dc_i" in columns:
        out[:, DCAC_COLS["dc_i"]] = _current_column(table_rows, columns, "dc_i", out[:, DCAC_COLS["dc_node"]], dc_current)
    if "ac_i" in columns:
        out[:, DCAC_COLS["ac_i"]] = _current_column(table_rows, columns, "ac_i", out[:, DCAC_COLS["ac_node"]], ac_current)
    dev_type_col = columns.get("dev_type")
    if dev_type_col is None:
        dev_type_labels = ["DCACConverter"] * n_conv
        out[:, DCAC_COLS["dev_type"]] = float(DCAC_DEVICE_TYPE_CODE["DCACConverter"])
    else:
        dev_toks = table_rows.flat_str_column(dev_type_col) if hasattr(table_rows, "flat_str_column") else None
        if dev_toks is not None:
            norm_map = {tok: normalize_dcac_device_type(tok) for tok in dict.fromkeys(dev_toks)}
            code_map = {tok: float(DCAC_DEVICE_TYPE_CODE[label]) for tok, label in norm_map.items()}
            out[:, DCAC_COLS["dev_type"]] = np.fromiter(map(code_map.__getitem__, dev_toks), dtype=np.float64, count=n_conv)
            dev_type_labels = [norm_map[tok] for tok in dev_toks] if build_objects else []
        else:
            dev_type_labels = [
                normalize_dcac_device_type(_cell(row, dev_type_col, "DCACConverter"))
                for row in table_rows
            ]
            out[:, DCAC_COLS["dev_type"]] = np.asarray(
                [DCAC_DEVICE_TYPE_CODE[label] for label in dev_type_labels],
                dtype=np.float64,
            )

    names = _names_from_rows(table_rows, columns, "dcac", out[:, DCAC_COLS["idx"]])
    if not build_objects:
        return out, names, []
    DCACConverter, _ACACConverter = _converter_classes()
    objects = []
    for pos, row in enumerate(out):
        ac_control_code = int(row[DCAC_COLS["ac_control_type"]])
        dc_control_code = int(row[DCAC_COLS["dc_control_type"]])
        obj = DCACConverter(
            int(row[DCAC_COLS["idx"]]),
            int(row[DCAC_COLS["ac_node"]]),
            int(row[DCAC_COLS["dc_node"]]),
            float(row[DCAC_COLS["r1"]]),
            float(row[DCAC_COLS["r2"]]),
            DCAC_AC_CONTROL_LABEL.get(ac_control_code, "NONE"),
            DCAC_DC_CONTROL_LABEL.get(dc_control_code, "NONE"),
            float(row[DCAC_COLS["p_ac_set"]]),
            float(row[DCAC_COLS["q_ac_set"]]),
            float(row[DCAC_COLS["v_ac_set"]]),
            float(row[DCAC_COLS["v_dc_set"]]),
            int(row[DCAC_COLS["run_stat"]]),
            dev_type=dev_type_labels[pos],
            p_dc_set=float(row[DCAC_COLS["p_dc_set"]]),
        )
        obj.name = str(names[pos])
        obj.dc_p = float(row[DCAC_COLS["dc_p"]])
        obj.ac_p = float(row[DCAC_COLS["ac_p"]])
        obj.ac_q = float(row[DCAC_COLS["ac_q"]])
        obj.dc_i = float(row[DCAC_COLS["dc_i"]])
        obj.ac_i = float(row[DCAC_COLS["ac_i"]])
        obj.is_alive = False
        objects.append(obj)
    return out, names, objects


def _extract_dcac_limits_from_rows(
    rows: Dict,
    dcac: np.ndarray,
    ac_ppc: Dict,
    dc_ppc: Dict,
    vbase_maps=None,
) -> Dict[str, np.ndarray]:
    if dcac.shape[0] == 0:
        return {}
    columns, table_rows = _rows_for(rows, "DCACConverter")
    if not table_rows:
        return {}
    p_base = float(ac_ppc["base"]["p_base"])
    ac_raw_vbase, dc_raw_vbase, ac_current, dc_current = (
        _raw_vbase_maps(ac_ppc, dc_ppc) if vbase_maps is None else vbase_maps
    )
    ac_nodes = dcac[:, DCAC_COLS["ac_node"]]
    dc_nodes = dcac[:, DCAC_COLS["dc_node"]]
    extra_specs = (
        ("p_ac_min", ("p_ac_min",), "p", None, None),
        ("p_ac_max", ("p_ac_max",), "p", None, None),
        ("p_dc_min", ("p_dc_min",), "p", None, None),
        ("p_dc_max", ("p_dc_max",), "p", None, None),
        ("q_ac_min", ("q_ac_min",), "p", None, None),
        ("q_ac_max", ("q_ac_max",), "p", None, None),
        ("v_ac_min", ("v_ac_min",), "v", ac_nodes, ac_raw_vbase),
        ("v_ac_max", ("v_ac_max",), "v", ac_nodes, ac_raw_vbase),
        ("v_dc_min", ("v_dc_min",), "v", dc_nodes, dc_raw_vbase),
        ("v_dc_max", ("v_dc_max",), "v", dc_nodes, dc_raw_vbase),
        ("i_ac_min", ("i_ac_min",), "i", ac_nodes, ac_current),
        ("i_ac_max", ("i_ac_max",), "i", ac_nodes, ac_current),
        ("i_dc_min", ("i_dc_min",), "i", dc_nodes, dc_current),
        ("i_dc_max", ("i_dc_max",), "i", dc_nodes, dc_current),
    )
    return _extract_device_limits_from_rows(
        table_rows,
        columns,
        p_base=p_base,
        v_node_values=ac_nodes,
        raw_vbase_by_idx=ac_raw_vbase,
        i_node_values=ac_nodes,
        current_scale_by_node=ac_current,
        extra_specs=extra_specs,
    )


def build_hybrid_ppc_from_e_file(file_path):
    rows = _read_efile_rows(file_path)
    return build_hybrid_ppc_from_efile_rows(file_path, rows)


def build_hybrid_ppc_only_from_efile_rows(file_path, rows):
    effective_rows, overrides = propagate_composite_run_states(rows)
    ac_ppc = build_ac_ppc_from_efile_rows(file_path, effective_rows, run_states_propagated=True)
    dc_ppc = build_dc_ppc_from_efile_rows(file_path, effective_rows, run_states_propagated=True)
    ac_ppc["source"] = str(file_path)
    dc_ppc["source"] = str(file_path)
    vbase_maps = _raw_vbase_maps(ac_ppc, dc_ppc)
    dcac, dcac_name, _dcac_objects = _build_dcac_from_rows(
        effective_rows, ac_ppc, dc_ppc, build_objects=False, vbase_maps=vbase_maps
    )
    dcac_limits = _extract_dcac_limits_from_rows(effective_rows, dcac, ac_ppc, dc_ppc, vbase_maps=vbase_maps)
    acac = ac_ppc.get("acac", _empty(len(ACAC_COLS)))
    acac_name = ac_ppc.get("acac_name", np.asarray([], dtype=object))
    ppc = {
        "format": "hybrid_ppc_v1",
        "source": str(file_path),
        "base": ac_ppc["base"],
        "ac": ac_ppc,
        "dc": dc_ppc,
        "dcac": dcac,
        "acac": acac,
        "dcac_name": dcac_name,
        "acac_name": acac_name,
        "dcac_cols": DCAC_COLS,
        "acac_cols": ACAC_COLS,
        "_device_limits": {"dcac": dcac_limits} if dcac_limits else {},
    }
    sanitize_dcac_voltage_setpoints(ppc)
    ppc["_setpoints_preverified"] = True
    ppc["_effective_run_state_overrides"] = overrides
    ac_ppc["_effective_run_state_overrides"] = overrides
    dc_ppc["_effective_run_state_overrides"] = overrides
    return ppc


def build_hybrid_ppc_from_efile_rows(file_path, rows):
    effective_rows, overrides = propagate_composite_run_states(rows)
    ac_ppc = build_ac_ppc_from_efile_rows(file_path, effective_rows, run_states_propagated=True)
    dc_ppc = build_dc_ppc_from_efile_rows(file_path, effective_rows, run_states_propagated=True)
    ac_network = _build_ac_network_from_ppc(ac_ppc)
    dc_network = _build_dc_network_from_ppc(dc_ppc)
    ac_ppc["source"] = str(file_path)
    dc_ppc["source"] = str(file_path)
    ac_network.ppc = ac_ppc
    dc_network.ppc = dc_ppc
    vbase_maps = _raw_vbase_maps(ac_ppc, dc_ppc)
    dcac, dcac_name, dcac_objects = _build_dcac_from_rows(
        effective_rows,
        ac_ppc,
        dc_ppc,
        vbase_maps=vbase_maps,
    )
    dcac_limits = _extract_dcac_limits_from_rows(effective_rows, dcac, ac_ppc, dc_ppc, vbase_maps=vbase_maps)
    acac = ac_ppc.get("acac", _empty(len(ACAC_COLS)))
    acac_name = ac_ppc.get("acac_name", np.asarray([], dtype=object))
    acac_objects = list(getattr(ac_network, "acac_converters", []))
    ppc = {
        "format": "hybrid_ppc_v1",
        "source": str(file_path),
        "base": ac_ppc["base"],
        "ac": ac_ppc,
        "dc": dc_ppc,
        "ac_network": ac_network,
        "dc_network": dc_network,
        "dcac": dcac,
        "acac": acac,
        "dcac_name": dcac_name,
        "acac_name": acac_name,
        "dcac_objects": dcac_objects,
        "acac_objects": acac_objects,
        "dcac_cols": DCAC_COLS,
        "acac_cols": ACAC_COLS,
        "_device_limits": {"dcac": dcac_limits} if dcac_limits else {},
        "_effective_run_state_overrides": overrides,
    }
    sanitize_dcac_voltage_setpoints(ppc)
    ppc["_setpoints_preverified"] = True
    ac_ppc["_effective_run_state_overrides"] = overrides
    dc_ppc["_effective_run_state_overrides"] = overrides
    network = build_hybrid_model_from_ppc(ppc)
    return network, ppc


def build_hybrid_ppc_from_model(file_path, model):
    normalize_model_named_units(model)
    ac_network, ac_ppc = _build_ac_ppc_from_model(model, units_already_normalized=True)
    ac_ppc["source"] = str(file_path)
    ac_network.ppc = ac_ppc
    dc_network, dc_ppc = _build_dc_ppc_from_model(model, units_already_normalized=True)
    dc_network.ppc = dc_ppc
    dcac, dcac_name, dcac_objects = _build_dcac_with_objects(model)
    dcac_raw_objs = list(getattr(model, "DCACConverter", []))
    dcac_limits = _extract_device_limits_from_objects(
        dcac_raw_objs,
        extra_alias_map=(
            ("p_ac_min", ("p_ac_min",)),
            ("p_ac_max", ("p_ac_max",)),
            ("p_dc_min", ("p_dc_min",)),
            ("p_dc_max", ("p_dc_max",)),
            ("q_ac_min", ("q_ac_min",)),
            ("q_ac_max", ("q_ac_max",)),
            ("v_ac_min", ("v_ac_min",)),
            ("v_ac_max", ("v_ac_max",)),
            ("v_dc_min", ("v_dc_min",)),
            ("v_dc_max", ("v_dc_max",)),
            ("i_ac_min", ("i_ac_min",)),
            ("i_ac_max", ("i_ac_max",)),
            ("i_dc_min", ("i_dc_min",)),
            ("i_dc_max", ("i_dc_max",)),
        ),
    )
    acac = ac_ppc.get("acac", _empty(len(ACAC_COLS)))
    acac_name = ac_ppc.get("acac_name", np.asarray([], dtype=object))
    acac_objects = list(getattr(ac_network, "acac_converters", []))
    ppc = {
        "format": "hybrid_ppc_v1",
        "source": str(file_path),
        "base": ac_ppc["base"],
        "ac": ac_ppc,
        "dc": dc_ppc,
        "ac_network": ac_network,
        "dc_network": dc_network,
        "dcac": dcac,
        "acac": acac,
        "dcac_name": dcac_name,
        "acac_name": acac_name,
        "dcac_objects": dcac_objects,
        "acac_objects": acac_objects,
        "dcac_cols": DCAC_COLS,
        "acac_cols": ACAC_COLS,
        "_device_limits": {"dcac": dcac_limits} if dcac_limits else {},
    }
    sanitize_dcac_voltage_setpoints(ppc)
    ppc["_setpoints_preverified"] = True
    network = build_hybrid_model_from_ppc(ppc)
    return network, ppc



def build_hybrid_model_from_ppc(ppc: Dict):
    if __package__ == "model":
        from model.ac_model import ACACConverter
        from model.hybrid_model import DCACConverter, HybridPowerNetwork
    else:
        from ac_model import ACACConverter
        from hybrid_model import DCACConverter, HybridPowerNetwork

    ac_network = ppc.get("ac_network")
    if ac_network is None:
        ac_network = _build_ac_network_from_ppc(ppc["ac"])
        ac_network.ppc = ppc["ac"]
    dc_network = ppc.get("dc_network")
    if dc_network is None:
        dc_network = _build_dc_network_from_ppc(ppc["dc"])
        dc_network.ppc = ppc["dc"]
    dcac = list(ppc.get("dcac_objects") or ())
    if not dcac:
        dcac = [
            DCACConverter(
                int(row[DCAC_COLS["idx"]]),
                int(row[DCAC_COLS["ac_node"]]),
                int(row[DCAC_COLS["dc_node"]]),
                float(row[DCAC_COLS["r1"]]),
                float(row[DCAC_COLS["r2"]]),
                DCAC_AC_CONTROL_LABEL.get(int(row[DCAC_COLS["ac_control_type"]]), "NONE"),
                DCAC_DC_CONTROL_LABEL.get(int(row[DCAC_COLS["dc_control_type"]]), "NONE"),
                float(row[DCAC_COLS["p_ac_set"]]),
                float(row[DCAC_COLS["q_ac_set"]]),
                float(row[DCAC_COLS["v_ac_set"]]),
                float(row[DCAC_COLS["v_dc_set"]]),
                int(row[DCAC_COLS["run_stat"]]),
                dev_type=DCAC_DEVICE_TYPE_LABEL.get(
                    int(row[DCAC_COLS["dev_type"]]),
                    "DCACConverter",
                ),
                p_dc_set=float(row[DCAC_COLS["p_dc_set"]]),
            )
            for pos, row in enumerate(ppc["dcac"])
        ]
        for pos, conv in enumerate(dcac):
            conv.name = str(ppc["dcac_name"][pos])
            row = ppc["dcac"][pos]
            conv.dc_p = float(row[DCAC_COLS["dc_p"]])
            conv.ac_p = float(row[DCAC_COLS["ac_p"]])
            conv.ac_q = float(row[DCAC_COLS["ac_q"]])
            conv.dc_i = float(row[DCAC_COLS["dc_i"]])
            conv.ac_i = float(row[DCAC_COLS["ac_i"]])
            conv.is_alive = False
    acac = list(ppc.get("acac_objects") or ())
    if not acac:
        acac = [
            ACACConverter(
                int(row[ACAC_COLS["idx"]]),
                int(row[ACAC_COLS["i_node"]]),
                int(row[ACAC_COLS["j_node"]]),
                float(row[ACAC_COLS["r1"]]),
                float(row[ACAC_COLS["r2"]]),
                ACAC_SIDE_CONTROL_LABEL.get(int(row[ACAC_COLS["i_control_type"]]), "PQ"),
                ACAC_SIDE_CONTROL_LABEL.get(int(row[ACAC_COLS["j_control_type"]]), "PQ"),
                float(row[ACAC_COLS["p_set"]]),
                float(row[ACAC_COLS["i_q_set"]]),
                float(row[ACAC_COLS["j_q_set"]]),
                float(row[ACAC_COLS["i_v_set"]]),
                float(row[ACAC_COLS["j_v_set"]]),
                int(row[ACAC_COLS["run_stat"]]),
            )
            for pos, row in enumerate(ppc["acac"])
        ]
        for pos, conv in enumerate(acac):
            conv.name = str(ppc["acac_name"][pos])
            row = ppc["acac"][pos]
            conv.i_p = float(row[ACAC_COLS["i_p"]])
            conv.i_q = float(row[ACAC_COLS["i_q"]])
            conv.j_p = float(row[ACAC_COLS["j_p"]])
            conv.j_q = float(row[ACAC_COLS["j_q"]])
            conv.i_i = float(row[ACAC_COLS["i_i"]])
            conv.j_i = float(row[ACAC_COLS["j_i"]])
            conv.is_alive = False

    ac_network.acac_converters = acac
    model = HybridPowerNetwork(ac=ac_network, dc=dc_network, dcac_converters=dcac, acac_converters=acac)
    base = ppc["base"]
    model.p_base = float(base["p_base"])
    model.u_scale = float(base["u_scale"])
    model.p_scale = float(base["p_scale"])
    model.i_scale = float(base["i_scale"])
    model.p_base_kW = float(base["p_base_kW"])
    model.ac.ppc = ppc["ac"]
    model.dc.ppc = ppc["dc"]
    model.ppc = ppc
    model._ac_ppc = ppc["ac"]
    model._dc_ppc = ppc["dc"]
    model.ACNode = ac_network.nodes
    model.ACBranch = ac_network.branches
    model.ACLoad = ac_network.loads
    model.ACGenerator = ac_network.generators
    model.ACZeroBranch = ac_network.zero_branches
    model.ACSwitch = ac_network.switches
    model.ACBreak = getattr(ac_network, "breakers", [])
    model.ACTransformer = ac_network.transformers
    model.ACThreeWindingTransformer = getattr(ac_network, "three_winding_transformers", [])
    model.ACShuntCompensator = ac_network.shunt_compensators
    model.DCNode = dc_network.nodes
    model.DCBranch = dc_network.branches
    model.DCLoad = dc_network.loads
    model.DCGenerator = dc_network.generators
    model.DCZeroBranch = dc_network.zero_branches
    model.DCSwitch = dc_network.switches
    model.DCBreak = getattr(dc_network, "breakers", [])
    model.DCDCConverter = dc_network.dcdc_converters
    model.DCShuntCompensator = []
    model.DCACConverter = dcac
    model.ACACConverter = acac
    return model
