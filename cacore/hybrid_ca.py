import argparse
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
LFCORE_DIR = ROOT_DIR / "lfcore"
for path in (ROOT_DIR, LFCORE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from algorithm_parameters import PowerFlowParameters, load_lf_parameters
from efile_read import EBook, _read_efile_rows
from model.effective_state import propagate_composite_run_states
from lfcore.hybrid_lf import (
    HybridPowerFlowCalc,
    _read_lf_network_from_efile_rows,
    _read_lf_network_from_file,
)
from paths import DATA_DIR, model_file


DEFAULT_MODEL_FILE = model_file("hybrid", "qinling.e")
DEFAULT_LIMIT_FILE = DATA_DIR / "ca" / "qinling.calmt"
DEFAULT_N0_RESULT_FILE = ROOT_DIR / "data" / "ca" / "qinling.ca.n0rslt"
DEFAULT_N1_RESULT_FILE = ROOT_DIR / "data" / "ca" / "qinling.ca.n1rslt"
DEFAULT_CALC_INFO_FILE = ROOT_DIR / "data" / "ca" / "ca_calc_info.e"


@dataclass
class CARisk:
    risk_source: str
    risk_dist: str
    risk_type: str
    risk_value: float | str
    risk_info: str


def _as_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_idx(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid device idx: {value!r}") from exc


def _fmt(value) -> str:
    if isinstance(value, str):
        return value
    value = float(value)
    if abs(value) < 1e-12:
        value = 0.0
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _cell(value) -> str:
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    if not text:
        return "''"
    if any(ch.isspace() for ch in text) or ("'" in text) or ('"' in text) or text.startswith("#") or text.startswith("//"):
        return "'" + text.replace("'", "_") + "'"
    return text


def _format_efile_block(table_name: str, header: list[str], rows: list[dict[str, str]]) -> str:
    rendered_rows = [[_cell(row[col]) for col in header] for row in rows]
    widths = [
        max(len(header[pos]), *(len(row[pos]) for row in rendered_rows)) if rendered_rows else len(header[pos])
        for pos in range(len(header))
    ]

    def render(prefix: str, values: list[str]) -> str:
        return prefix + " ".join(value.ljust(widths[pos]) for pos, value in enumerate(values)).rstrip() + "\n"

    parts = [f"<{table_name}>\n", render("@ ", header)]
    for row in rendered_rows:
        parts.append(render("# ", row))
    parts.append(f"</{table_name}>\n")
    return "".join(parts)


def _try_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text in {"-", "--", "None", "null", "NULL", "nan", "NaN", "inf", "-inf", "Inf", "-Inf"}:
            return None
        value = text
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


_CONSTRAINT_TABLE_ALIASES: dict[str, str] = {
    "ACGenerator": "ACUnit",
    "DCGenerator": "DCUnit",
    "ACBreak": "ACBreaker",
    "DCBreak": "DCBreaker",
    "AC3WTransformer": "ACThreeWindingTransformer",
    "DCDCConverter": "DCDCConver",
    "DCACConverter": "DCACConver",
    "ACACConverter": "ACACConver",
}


def _normalize_constraint_table_name(table_name: str) -> str:
    return _CONSTRAINT_TABLE_ALIASES.get(table_name, table_name)


def _normalize_constraints_map(
    constraints: dict[str, dict[int, dict[str, float]]],
) -> dict[str, dict[int, dict[str, float]]]:
    if not constraints:
        return constraints
    if not any(k in _CONSTRAINT_TABLE_ALIASES for k in constraints):
        return constraints
    merged: dict[str, dict[int, dict[str, float]]] = {}
    for raw_k, rows_map in constraints.items():
        canon_k = _normalize_constraint_table_name(str(raw_k))
        dst = merged.setdefault(canon_k, {})
        for dev_idx, lim in rows_map.items():
            if dev_idx in dst:
                merged_lim = dict(dst[dev_idx])
                merged_lim.update(lim)
                dst[dev_idx] = merged_lim
            else:
                dst[dev_idx] = dict(lim)
    return merged


def read_constraints(limit_file: str | Path) -> dict[str, dict[int, dict[str, float]]]:
    book = EBook(limit_file)
    constraints: dict[str, dict[int, dict[str, float]]] = {}
    for raw_table_name, block in book.data.items():
        base_name = (
            str(raw_table_name).split("::", 1)[0].split()[0].strip()
            if str(raw_table_name).strip()
            else str(raw_table_name)
        )
        table_name = _normalize_constraint_table_name(base_name)
        table = constraints.setdefault(table_name, {})
        for row in block.data:
            if "idx" not in row:
                raise ValueError(f"constraint row missing idx: {table_name}")
            idx = _as_idx(row["idx"])
            if idx in table:
                raise ValueError(f"duplicate constraint idx: {table_name}.{idx}")
            parsed_row: dict[str, float] = {}
            for key, value in row.items():
                if key in {"idx", "name"}:
                    continue
                val = _try_float(value)
                if val is not None:
                    parsed_row[key] = val
            table[idx] = parsed_row
    return constraints


def _add_risk(
    risks: list[CARisk],
    source: str,
    dist: str,
    risk_type: str,
    value: float | str,
    info: str,
) -> None:
    risks.append(CARisk(source, dist, risk_type, value, info))


def _check_range(
    risks: list[CARisk],
    constraints: dict[str, dict[int, dict[str, float]]],
    table: str,
    idx: int,
    display_name: str,
    field: str,
    value: float,
    source: str,
) -> None:
    limit = constraints.get(table, {}).get(idx)
    if not limit:
        return
    max_key = f"{field}_max"
    min_key = f"{field}_min"
    if not math.isfinite(float(value)):
        _add_risk(
            risks,
            source,
            f"{table}.{display_name}.{field}",
            "非有限值",
            value,
            f"{field}={value}",
        )
        return
    if max_key in limit and value > limit[max_key]:
        _add_risk(
            risks,
            source,
            f"{table}.{display_name}.{field}",
            "越限",
            value,
            f"{field}={_fmt(value)}>{max_key}={_fmt(limit[max_key])}",
        )
    if min_key in limit and value < limit[min_key]:
        _add_risk(
            risks,
            source,
            f"{table}.{display_name}.{field}",
            "越限",
            value,
            f"{field}={_fmt(value)}<{min_key}={_fmt(limit[min_key])}",
        )


def _device_name(device) -> str:
    return str(getattr(device, "name", getattr(device, "idx", "")))


def _device_idx(device) -> int:
    return _as_idx(getattr(device, "idx", None))


def _check_device_range(
    risks: list[CARisk],
    constraints: dict[str, dict[int, dict[str, float]]],
    table: str,
    device,
    field: str,
    value: float,
    source: str,
) -> None:
    _check_range(
        risks,
        constraints,
        table,
        _device_idx(device),
        _device_name(device),
        field,
        value,
        source,
    )


def _node_voltage(network, side: str, node_idx, node_map=None) -> float:
    node = _terminal_node(network, side, node_idx, node_map=node_map)
    return _physical_voltage(network, node)


def _physical_power(network, value: float) -> float:
    p_base = _try_float(getattr(network, "p_base", None))
    if p_base is not None and p_base > 0.0:
        return _as_float(value) * p_base
    p_base_kw = _as_float(getattr(network, "p_base_kW", 1.0), 1.0)
    p_scale = _as_float(getattr(network, "p_scale", 1.0), 1.0)
    return _as_float(value) * p_base_kw * p_scale


def _physical_voltage(network, node) -> float:
    if node is None:
        return 0.0
    return (
        _as_float(getattr(node, "voltage", 0.0))
        * _as_float(getattr(node, "vbase", 1.0), 1.0)
        * _as_float(getattr(network, "u_scale", 1.0), 1.0)
    )


def _physical_current(network, value: float, node=None, *, ac: bool = False) -> float:
    i_scale = _as_float(getattr(network, "i_scale", 1.0), 1.0)
    if node is not None:
        vbase = _as_float(getattr(node, "vbase", 0.0))
        if vbase > 0.0:
            raw_p_kw = getattr(network, "p_base_kW", None)
            if raw_p_kw is not None:
                p_base_kw = _as_float(raw_p_kw, 1.0)
            else:
                p_base = _as_float(getattr(network, "p_base", 1.0), 1.0)
                p_scale = _as_float(getattr(network, "p_scale", 1.0), 1.0)
                # 全仓基准功率换算统一为 p_base_kW = p_base / p_scale（例如 MW 制 p_base=100, p_scale=1e-3 -> 1e5 kW）
                p_base_kw = (p_base / p_scale) if p_scale > 0.0 else p_base
            phase_factor = 1000.0 * math.sqrt(3.0) if ac else 1000.0
            return _as_float(value) * (p_base_kw / (phase_factor * vbase)) * i_scale
    return _as_float(value) * i_scale


def _terminal_node(network, side: str, node_idx, node_map=None):
    key = int(node_idx)
    if node_map is not None:
        hit = node_map.get(key)
        if hit is not None:
            return hit
    grid = network.ac if side == "ac" else network.dc
    return getattr(grid, "node_dict", {}).get(key)


def _is_device_in_service(device) -> bool:
    return int(_as_float(getattr(device, "run_stat", 1), 1.0)) == 1 and bool(getattr(device, "is_alive", True))


def _normalize_load_name(idx: int, raw_name) -> str:
    """统一负荷缺省/占位名规范：剥离成对引号后缺失或空白名均映射为 ``load_{idx}``，与 N-1 扫描及轻量化对象保持一致。"""
    text = "" if raw_name is None else str(raw_name).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return text if text else f"load_{int(idx)}"


def _active_load_map(result) -> dict[tuple[str, int, str], float]:
    loads_map: dict[tuple[str, int, str], float] = {}
    for side, net_obj in (("ac", result.ac_network), ("dc", result.dc_network)):
        for load in getattr(net_obj, "loads", []):
            if _is_device_in_service(load):
                l_idx = int(getattr(load, "idx", -1))
                l_name = _normalize_load_name(l_idx, getattr(load, "name", ""))
                key = (side, l_idx, l_name)
                # 同名同 idx 重名负荷按功率累加，防止后项静默覆写前项负荷量
                loads_map[key] = loads_map.get(key, 0.0) + abs(_physical_power(result.network, getattr(load, "p", 0.0)))
    return loads_map


def _active_load_power(result) -> float:
    return sum(_active_load_map(result).values())


def _lost_load_power(
    base_loads: dict[tuple[str, int, str], float],
    post_result,
    *,
    excluded_load: tuple[str, int] | tuple[str, int, str] | None = None,
) -> float:
    """按负荷 (能域, idx, name) 精确对齐，统计基准在线、故障后失电或有功跌零（非自身开断目标）的基准有功损失。"""
    post_loads = _active_load_map(post_result)
    # 统计 (domain, idx) 在基准中的出现频次：当无同名重复 idx 时允许按 (domain, idx) 兜底对齐排除项
    base_idx_counts: dict[tuple[str, int], int] = {}
    for k_b in base_loads:
        pair_b = (k_b[0], k_b[1])
        base_idx_counts[pair_b] = base_idx_counts.get(pair_b, 0) + 1
    excl_exact_hit = False
    if excluded_load is not None and len(excluded_load) >= 3:
        excl_norm = (
            excluded_load[0],
            int(excluded_load[1]),
            _normalize_load_name(int(excluded_load[1]), excluded_load[2]),
        )
        excl_exact_hit = (
            (excluded_load[0], int(excluded_load[1]), str(excluded_load[2])) in base_loads
            or excl_norm in base_loads
        )
    loss = 0.0
    for key, base_p in base_loads.items():
        if excluded_load is not None:
            ex_pair = (excluded_load[0], int(excluded_load[1]))
            if len(excluded_load) >= 3:
                ex_name_raw = str(excluded_load[2])
                ex_name_norm = _normalize_load_name(int(excluded_load[1]), excluded_load[2])
                if key == (ex_pair[0], ex_pair[1], ex_name_raw) or key == (ex_pair[0], ex_pair[1], ex_name_norm):
                    continue
                if (not excl_exact_hit) and (key[0], key[1]) == ex_pair and base_idx_counts.get(ex_pair, 0) == 1:
                    continue
            elif (key[0], key[1]) == ex_pair:
                continue
        post_p = post_loads.get(key)
        if post_p is None or (base_p > 1.0e-9 and post_p <= 1.0e-9):
            loss += base_p
    return loss


def _check_two_terminal_voltage(risks, constraints, table_key: str, device, vi: float, vj: float, source: str) -> None:
    """双端开关/断路器电压校核：分别保留最高端过压与最低端欠压，并避免双端同向越限或 ±inf 重复告警。"""
    if math.isnan(vi) or math.isnan(vj):
        _check_device_range(risks, constraints, table_key, device, "v", float("nan"), source)
        return
    v_hi = max(vi, vj)
    v_lo = min(vi, vj)
    before_hi = len(risks)
    _check_device_range(risks, constraints, table_key, device, "v", v_hi, source)
    hi_added = risks[before_hi:]
    if v_lo != v_hi:
        before_lo = len(risks)
        _check_device_range(risks, constraints, table_key, device, "v", v_lo, source)
        lo_added = risks[before_lo:]
        if hi_added and lo_added:
            # 同一设备已有同向越限（均为过压、均为欠压或均为非有限）时去重，仅保留最严重一端
            hi_item = hi_added[-1]
            lo_item = lo_added[-1]
            hi_info = str(hi_item.risk_info)
            lo_info = str(lo_item.risk_info)
            if (">" in hi_info and ">" in lo_info) or (
                hi_item.risk_type == "非有限值" and lo_item.risk_type == "非有限值"
            ):
                del risks[before_lo:]
            elif "<" in hi_info and "<" in lo_info:
                del risks[before_hi:before_lo]


def collect_limit_risks(result, constraints, source: str) -> list[CARisk]:
    risks: list[CARisk] = []
    if not constraints:
        return risks
    constraints = _normalize_constraints_map(constraints)
    network = result.network
    # 轻量化网络对象未填充 network.*.node_dict，统一从潮流结果节点列表构建查表映射
    ac_nodes_map = {
        int(getattr(node, "idx", -1)): node
        for node in getattr(result.ac_network, "nodes", [])
    }
    dc_nodes_map = {
        int(getattr(node, "idx", -1)): node
        for node in getattr(result.dc_network, "nodes", [])
    }

    if constraints.get("ACNode"):
        for node in getattr(result.ac_network, "nodes", []):
            if not _is_device_in_service(node):
                continue
            _check_device_range(risks, constraints, "ACNode", node, "v", _physical_voltage(network, node), source)
    if constraints.get("DCNode"):
        for node in getattr(result.dc_network, "nodes", []):
            if not _is_device_in_service(node):
                continue
            _check_device_range(risks, constraints, "DCNode", node, "v", _physical_voltage(network, node), source)

    if constraints.get("ACUnit"):
        for gen in getattr(result.ac_network, "generators", []):
            if not _is_device_in_service(gen):
                continue
            g_node = _terminal_node(network, "ac", gen.node, ac_nodes_map)
            _check_device_range(risks, constraints, "ACUnit", gen, "p", _physical_power(network, getattr(gen, "p", 0.0)), source)
            _check_device_range(risks, constraints, "ACUnit", gen, "q", _physical_power(network, getattr(gen, "q", 0.0)), source)
            _check_device_range(risks, constraints, "ACUnit", gen, "i", abs(_physical_current(network, getattr(gen, "current", 0.0), g_node, ac=True)), source)
            _check_device_range(risks, constraints, "ACUnit", gen, "v", _physical_voltage(network, g_node), source)
    if constraints.get("DCUnit"):
        for gen in getattr(result.dc_network, "generators", []):
            if not _is_device_in_service(gen):
                continue
            g_node = _terminal_node(network, "dc", gen.node, dc_nodes_map)
            _check_device_range(risks, constraints, "DCUnit", gen, "p", _physical_power(network, getattr(gen, "p", 0.0)), source)
            _check_device_range(risks, constraints, "DCUnit", gen, "i", abs(_physical_current(network, getattr(gen, "current", 0.0), g_node, ac=False)), source)
            _check_device_range(risks, constraints, "DCUnit", gen, "v", _physical_voltage(network, g_node), source)

    if constraints.get("ACLoad"):
        for load in getattr(result.ac_network, "loads", []):
            if not _is_device_in_service(load):
                continue
            _check_device_range(risks, constraints, "ACLoad", load, "p", abs(_physical_power(network, getattr(load, "p", 0.0))), source)
            _check_device_range(risks, constraints, "ACLoad", load, "v", _node_voltage(network, "ac", load.node, ac_nodes_map), source)
    if constraints.get("DCLoad"):
        for load in getattr(result.dc_network, "loads", []):
            if not _is_device_in_service(load):
                continue
            _check_device_range(risks, constraints, "DCLoad", load, "p", abs(_physical_power(network, getattr(load, "p", 0.0))), source)
            _check_device_range(risks, constraints, "DCLoad", load, "v", _node_voltage(network, "dc", load.node, dc_nodes_map), source)

    if constraints.get("ACBranch"):
        for branch in getattr(result.ac_network, "branches", []):
            if not _is_device_in_service(branch):
                continue
            i_node = _terminal_node(network, "ac", branch.i_node, ac_nodes_map)
            j_node = _terminal_node(network, "ac", branch.j_node, ac_nodes_map)
            current = _max_propagate_nan(
                abs(_physical_current(network, getattr(branch, "i_c", 0.0), i_node, ac=True)),
                abs(_physical_current(network, getattr(branch, "j_c", 0.0), j_node, ac=True)),
            )
            active_power = _max_propagate_nan(
                abs(_physical_power(network, getattr(branch, "i_p", 0.0))),
                abs(_physical_power(network, getattr(branch, "j_p", 0.0))),
            )
            apparent_power = _max_propagate_nan(
                _physical_power(network, math.hypot(_as_float(getattr(branch, "i_p", 0.0)), _as_float(getattr(branch, "i_q", 0.0)))),
                _physical_power(network, math.hypot(_as_float(getattr(branch, "j_p", 0.0)), _as_float(getattr(branch, "j_q", 0.0)))),
            )
            _check_device_range(risks, constraints, "ACBranch", branch, "i", current, source)
            _check_device_range(risks, constraints, "ACBranch", branch, "p", active_power, source)
            _check_device_range(risks, constraints, "ACBranch", branch, "s", apparent_power, source)
    if constraints.get("ACTransformer"):
        for tr in getattr(result.ac_network, "transformers", []):
            if not _is_device_in_service(tr):
                continue
            i_node = _terminal_node(network, "ac", tr.i_node, ac_nodes_map)
            j_node = _terminal_node(network, "ac", tr.j_node, ac_nodes_map)
            i_cur_phys = abs(_physical_current(network, getattr(tr, "i_c", 0.0), i_node, ac=True))
            j_cur_phys = abs(_physical_current(network, getattr(tr, "j_c", 0.0), j_node, ac=True))
            # 单一 i_max 约束按绕组标幺电流取大后折算至参考端 (i_node) 物理电流，避免变比放大低压侧电流触发假越限；
            # 若约束表提供了分端限值 (i_c / j_c)，同时独立校核各绕组物理电流。
            max_i_pu = _max_propagate_nan(
                abs(_as_float(getattr(tr, "i_c", 0.0))),
                abs(_as_float(getattr(tr, "j_c", 0.0))),
            )
            ref_node = i_node if i_node is not None else j_node
            current = abs(_physical_current(network, max_i_pu, ref_node, ac=True))
            active_power = _max_propagate_nan(
                abs(_physical_power(network, getattr(tr, "i_p", 0.0))),
                abs(_physical_power(network, getattr(tr, "j_p", 0.0))),
            )
            apparent_power = _max_propagate_nan(
                _physical_power(network, math.hypot(_as_float(getattr(tr, "i_p", 0.0)), _as_float(getattr(tr, "i_q", 0.0)))),
                _physical_power(network, math.hypot(_as_float(getattr(tr, "j_p", 0.0)), _as_float(getattr(tr, "j_q", 0.0)))),
            )
            _check_device_range(risks, constraints, "ACTransformer", tr, "i", current, source)
            _check_device_range(risks, constraints, "ACTransformer", tr, "i_c", i_cur_phys, source)
            _check_device_range(risks, constraints, "ACTransformer", tr, "j_c", j_cur_phys, source)
            _check_device_range(risks, constraints, "ACTransformer", tr, "p", active_power, source)
            _check_device_range(risks, constraints, "ACTransformer", tr, "s", apparent_power, source)
    if constraints.get("ACThreeWindingTransformer"):
        for tr3 in getattr(result.ac_network, "three_winding_transformers", []):
            if not _is_device_in_service(tr3):
                continue
            i_node = _terminal_node(network, "ac", tr3.i_node, ac_nodes_map)
            j_node = _terminal_node(network, "ac", tr3.j_node, ac_nodes_map)
            k_node = _terminal_node(network, "ac", tr3.k_node, ac_nodes_map)
            i_cur_phys = abs(_physical_current(network, getattr(tr3, "i_c", 0.0), i_node, ac=True))
            j_cur_phys = abs(_physical_current(network, getattr(tr3, "j_c", 0.0), j_node, ac=True))
            k_cur_phys = abs(_physical_current(network, getattr(tr3, "k_c", 0.0), k_node, ac=True))
            max_i_pu = _max_propagate_nan(
                abs(_as_float(getattr(tr3, "i_c", 0.0))),
                abs(_as_float(getattr(tr3, "j_c", 0.0))),
                abs(_as_float(getattr(tr3, "k_c", 0.0))),
            )
            ref_node = i_node if i_node is not None else (j_node if j_node is not None else k_node)
            current = abs(_physical_current(network, max_i_pu, ref_node, ac=True))
            active_power = _max_propagate_nan(
                abs(_physical_power(network, getattr(tr3, "i_p", 0.0))),
                abs(_physical_power(network, getattr(tr3, "j_p", 0.0))),
                abs(_physical_power(network, getattr(tr3, "k_p", 0.0))),
            )
            apparent_power = _max_propagate_nan(
                _physical_power(network, math.hypot(_as_float(getattr(tr3, "i_p", 0.0)), _as_float(getattr(tr3, "i_q", 0.0)))),
                _physical_power(network, math.hypot(_as_float(getattr(tr3, "j_p", 0.0)), _as_float(getattr(tr3, "j_q", 0.0)))),
                _physical_power(network, math.hypot(_as_float(getattr(tr3, "k_p", 0.0)), _as_float(getattr(tr3, "k_q", 0.0)))),
            )
            _check_device_range(risks, constraints, "ACThreeWindingTransformer", tr3, "i", current, source)
            _check_device_range(risks, constraints, "ACThreeWindingTransformer", tr3, "i_c", i_cur_phys, source)
            _check_device_range(risks, constraints, "ACThreeWindingTransformer", tr3, "j_c", j_cur_phys, source)
            _check_device_range(risks, constraints, "ACThreeWindingTransformer", tr3, "k_c", k_cur_phys, source)
            _check_device_range(risks, constraints, "ACThreeWindingTransformer", tr3, "p", active_power, source)
            _check_device_range(risks, constraints, "ACThreeWindingTransformer", tr3, "s", apparent_power, source)
    if constraints.get("DCBranch"):
        for branch in getattr(result.dc_network, "branches", []):
            if not _is_device_in_service(branch):
                continue
            i_node = _terminal_node(network, "dc", branch.i_node, dc_nodes_map)
            current = abs(_physical_current(network, getattr(branch, "current", 0.0), i_node, ac=False))
            power = _max_propagate_nan(abs(_physical_power(network, getattr(branch, "i_p", 0.0))), abs(_physical_power(network, getattr(branch, "j_p", 0.0))))
            _check_device_range(risks, constraints, "DCBranch", branch, "i", current, source)
            _check_device_range(risks, constraints, "DCBranch", branch, "p", power, source)

    if constraints.get("ACBreaker"):
        for brk in getattr(result.ac_network, "breakers", []):
            if not _is_device_in_service(brk) or int(_as_float(getattr(brk, "closed_status", 1), 1.0)) != 1:
                continue
            _check_device_range(risks, constraints, "ACBreaker", brk, "i", abs(_physical_current(network, getattr(brk, "current", 0.0), _terminal_node(network, "ac", brk.i_node, ac_nodes_map), ac=True)), source)
            vi = _node_voltage(network, "ac", brk.i_node, ac_nodes_map)
            vj = _node_voltage(network, "ac", brk.j_node, ac_nodes_map)
            _check_two_terminal_voltage(risks, constraints, "ACBreaker", brk, vi, vj, source)
    if constraints.get("DCBreaker"):
        for brk in getattr(result.dc_network, "breakers", []):
            if not _is_device_in_service(brk) or int(_as_float(getattr(brk, "closed_status", 1), 1.0)) != 1:
                continue
            _check_device_range(risks, constraints, "DCBreaker", brk, "i", abs(_physical_current(network, getattr(brk, "current", 0.0), _terminal_node(network, "dc", brk.i_node, dc_nodes_map), ac=False)), source)
            vi = _node_voltage(network, "dc", brk.i_node, dc_nodes_map)
            vj = _node_voltage(network, "dc", brk.j_node, dc_nodes_map)
            _check_two_terminal_voltage(risks, constraints, "DCBreaker", brk, vi, vj, source)
    if constraints.get("ACSwitch"):
        for sw in getattr(result.ac_network, "switches", []):
            if not _is_device_in_service(sw) or int(_as_float(getattr(sw, "closed_status", 1), 1.0)) != 1:
                continue
            _check_device_range(risks, constraints, "ACSwitch", sw, "i", abs(_physical_current(network, getattr(sw, "current", 0.0), _terminal_node(network, "ac", sw.i_node, ac_nodes_map), ac=True)), source)
            vi = _node_voltage(network, "ac", sw.i_node, ac_nodes_map)
            vj = _node_voltage(network, "ac", sw.j_node, ac_nodes_map)
            _check_two_terminal_voltage(risks, constraints, "ACSwitch", sw, vi, vj, source)
    if constraints.get("DCSwitch"):
        for sw in getattr(result.dc_network, "switches", []):
            if not _is_device_in_service(sw) or int(_as_float(getattr(sw, "closed_status", 1), 1.0)) != 1:
                continue
            _check_device_range(risks, constraints, "DCSwitch", sw, "i", abs(_physical_current(network, getattr(sw, "current", 0.0), _terminal_node(network, "dc", sw.i_node, dc_nodes_map), ac=False)), source)
            vi = _node_voltage(network, "dc", sw.i_node, dc_nodes_map)
            vj = _node_voltage(network, "dc", sw.j_node, dc_nodes_map)
            _check_two_terminal_voltage(risks, constraints, "DCSwitch", sw, vi, vj, source)

    if constraints.get("DCDCConver"):
        for conv in getattr(result.dc_network, "dcdc_converters", []):
            if not _is_device_in_service(conv):
                continue
            _check_device_range(risks, constraints, "DCDCConver", conv, "i_c", abs(_physical_current(network, getattr(conv, "i_c", 0.0), _terminal_node(network, "dc", conv.i_node, dc_nodes_map), ac=False)), source)
            _check_device_range(risks, constraints, "DCDCConver", conv, "j_c", abs(_physical_current(network, getattr(conv, "j_c", 0.0), _terminal_node(network, "dc", conv.j_node, dc_nodes_map), ac=False)), source)
            _check_device_range(risks, constraints, "DCDCConver", conv, "i_v", _node_voltage(network, "dc", conv.i_node, dc_nodes_map), source)
            _check_device_range(risks, constraints, "DCDCConver", conv, "j_v", _node_voltage(network, "dc", conv.j_node, dc_nodes_map), source)
    if constraints.get("DCACConver"):
        for conv in getattr(network, "dcac_converters", []):
            if not _is_device_in_service(conv):
                continue
            _check_device_range(risks, constraints, "DCACConver", conv, "i_c", abs(_physical_current(network, getattr(conv, "dc_i", 0.0), _terminal_node(network, "dc", conv.dc_node, dc_nodes_map), ac=False)), source)
            _check_device_range(risks, constraints, "DCACConver", conv, "j_c", abs(_physical_current(network, getattr(conv, "ac_i", 0.0), _terminal_node(network, "ac", conv.ac_node, ac_nodes_map), ac=True)), source)
            _check_device_range(risks, constraints, "DCACConver", conv, "i_v", _node_voltage(network, "dc", conv.dc_node, dc_nodes_map), source)
            _check_device_range(risks, constraints, "DCACConver", conv, "j_v", _node_voltage(network, "ac", conv.ac_node, ac_nodes_map), source)
    if constraints.get("ACACConver"):
        for conv in getattr(network, "acac_converters", []):
            if not _is_device_in_service(conv):
                continue
            _check_device_range(risks, constraints, "ACACConver", conv, "i_c", abs(_physical_current(network, getattr(conv, "i_i", 0.0), _terminal_node(network, "ac", conv.i_node, ac_nodes_map), ac=True)), source)
            _check_device_range(risks, constraints, "ACACConver", conv, "j_c", abs(_physical_current(network, getattr(conv, "j_i", 0.0), _terminal_node(network, "ac", conv.j_node, ac_nodes_map), ac=True)), source)
            _check_device_range(risks, constraints, "ACACConver", conv, "i_v", _node_voltage(network, "ac", conv.i_node, ac_nodes_map), source)
            _check_device_range(risks, constraints, "ACACConver", conv, "j_v", _node_voltage(network, "ac", conv.j_node, ac_nodes_map), source)

    return risks


_CONTINGENCY_TABLES = (
    ("ACGenerator", "ACUnit"),
    ("ACLoad", "ACLoad"),
    ("ACBranch", "ACBranch"),
    ("ACSwitch", "ACSwitch"),
    ("ACBreak", "ACBreaker"),
    ("ACShuntCompensator", "ACShunt"),
    ("ACShunt", "ACShunt"),
    ("ACTransformer", "ACTransformer"),
    ("ACThreeWindingTransformer", "ACThreeWindingTransformer"),
    ("AC3WTransformer", "ACThreeWindingTransformer"),
    ("DCGenerator", "DCUnit"),
    ("DCLoad", "DCLoad"),
    ("DCBranch", "DCBranch"),
    ("DCSwitch", "DCSwitch"),
    ("DCBreak", "DCBreaker"),
    ("DCDCConverter", "DCDCConver"),
    ("DCACConverter", "DCACConver"),
    ("ACACConverter", "ACACConver"),
)


def _active_node_map(result) -> dict[tuple[str, int], str]:
    """提取潮流结果中当前在运且带电的 AC/DC 节点映射 {(table, idx): display_name}。"""
    nodes_map: dict[tuple[str, int], str] = {}
    for table, net_obj in (("ACNode", result.ac_network), ("DCNode", result.dc_network)):
        for node in getattr(net_obj, "nodes", []):
            if _is_device_in_service(node):
                nodes_map[(table, _device_idx(node))] = _device_name(node)
    return nodes_map


def _collect_deenergized_node_risks(
    base_nodes: dict[tuple[str, int], str],
    post_result,
    source: str,
) -> list[CARisk]:
    """检出基准带电、故障后解列失压的 AC/DC 节点并生成失压风险记录。"""
    post_nodes = _active_node_map(post_result)
    risks: list[CARisk] = []
    for (table, idx), display_name in base_nodes.items():
        if (table, idx) not in post_nodes:
            _add_risk(
                risks,
                source,
                f"{table}.{display_name}.v",
                "节点失压",
                0.0,
                "deenergized_after_contingency",
            )
    return risks


def _run_case(model_file: str | Path, *, parameters=None):
    try:
        network = _read_lf_network_from_file(model_file)
        calc = HybridPowerFlowCalc(network, parameters=parameters, verbose=False, result_mode="full")
        calc.run()
        result = calc.lf_result
        return result, None
    except Exception as exc:  # pragma: no cover - exercised by real divergent cases.
        return None, exc


def _run_case_from_rows(model_file: str | Path, efile_rows: dict, *, parameters=None):
    try:
        network = _read_lf_network_from_efile_rows(model_file, efile_rows)
        calc = HybridPowerFlowCalc(network, parameters=parameters, verbose=False, result_mode="full")
        calc.run()
        return calc.lf_result, None
    except Exception as exc:  # pragma: no cover - exercised by real divergent cases.
        return None, exc


def _max_propagate_nan(*vals: float) -> float:
    """多端越限取大（严禁静默吞没 NaN）：若任意一端出现 NaN/非有限值则直接传播非有限值。"""
    best = float("-inf")
    for v in vals:
        fv = float(v)
        if not math.isfinite(fv):
            return fv
        if fv > best:
            best = fv
    return best


def _is_switch_closed_row(table: str, header: list[str], row: list) -> bool:
    """校验开关/断路器行是否处于合闸态（常开开关不纳入 N-1 预想故障扫描，跳过 '-'/'--'/'None' 占位符）。"""
    if table not in {"ACSwitch", "ACBreak", "DCSwitch", "DCBreak"}:
        return True
    for col in ("closed_status_set", "status_set", "closed_status", "status"):
        if col in header:
            c_idx = header.index(col)
            if c_idx < len(row):
                val = _try_float(row[c_idx])
                if val is not None:
                    return int(val) != 0
    return True


def _contingency_rows(model_file: str | Path) -> Iterable[tuple[str, str, int, str]]:
    book = EBook(model_file)
    blocks_by_base: dict[str, list] = {}
    for raw_name, blk in book.data.items():
        base_name = (
            str(raw_name).split("::", 1)[0].split()[0].strip()
            if str(raw_name).strip()
            else str(raw_name)
        )
        blocks_by_base.setdefault(base_name, []).append(blk)
    for table, source_table in _CONTINGENCY_TABLES:
        blocks = blocks_by_base.get(table)
        if not blocks:
            continue
        is_sw = table in {"ACSwitch", "ACBreak", "DCSwitch", "DCBreak"}
        for block in blocks:
            for row in block.data:
                if int(_as_float(row.get("run_stat", 1), 1)) == 1:
                    if is_sw:
                        closed_ok = True
                        for col in ("closed_status_set", "status_set", "closed_status", "status"):
                            if col in row:
                                val = _try_float(row[col])
                                if val is not None:
                                    closed_ok = int(val) != 0
                                    break
                        if not closed_ok:
                            continue
                    idx = _as_idx(row.get("idx"))
                    raw_nm = row.get("name")
                    disp_nm = (
                        _normalize_load_name(idx, raw_nm)
                        if table in {"ACLoad", "DCLoad"}
                        else (str(raw_nm).strip() if raw_nm is not None and str(raw_nm).strip() else str(idx))
                    )
                    yield table, source_table, idx, disp_nm


def _contingency_entries_from_rows(efile_rows: dict):
    # 先执行组合父设备到子设备的级联停运传播，跳过已被父设备级联退运的子设备，杜绝伪 N-1 扫描
    eff_rows_res = propagate_composite_run_states(efile_rows) if efile_rows else {}
    eff_rows = eff_rows_res[0] if isinstance(eff_rows_res, tuple) else eff_rows_res
    # 支持带后缀/空白的基表名归一化匹配（如 "ACBranch::1" / " ACBranch "）
    norm_blocks: dict[str, list[dict]] = {}
    eff_blocks: dict[str, list[dict]] = {}
    for raw_key, blk in (efile_rows or {}).items():
        base_key = str(raw_key).split("::", 1)[0].split()[0].strip() if str(raw_key).strip() else str(raw_key)
        norm_blocks.setdefault(base_key, []).append(blk)
        eff_blocks.setdefault(base_key, []).append(eff_rows.get(raw_key, blk))
    for table, source_table in _CONTINGENCY_TABLES:
        blocks = norm_blocks.get(table)
        e_blocks = eff_blocks.get(table) or []
        if not blocks:
            continue
        for blk_pos, block in enumerate(blocks):
            if not block:
                continue
            eff_blk = e_blocks[blk_pos] if blk_pos < len(e_blocks) else block
            eff_hdr = list(eff_blk.get("header_list") or ()) if eff_blk else []
            eff_rs_col = eff_hdr.index("run_stat") if "run_stat" in eff_hdr else None
            eff_rlist = eff_blk.get("rows") or [] if eff_blk else []
            raw_header = block.get("header_list")
            if not raw_header:
                continue
            # 显式物化 header 与 rows 为纯可变列表（兼容 _FlatTableRows），避免省略 run_stat 列时就地改行报错
            header = list(raw_header)
            block["header_list"] = header
            rows = [row if isinstance(row, list) else list(row) for row in (block.get("rows") or [])]
            block["rows"] = rows
            if "run_stat" not in header:
                # 省略 run_stat 列按全模型默认在运(1)处理，并在副本表头与行尾先按表头长度补齐再追加该列，防止缺尾列行错位
                orig_hdr_len = len(header)
                header.append("run_stat")
                for row in rows:
                    if len(row) < orig_hdr_len:
                        row.extend([""] * (orig_hdr_len - len(row)))
                    row.append("1")
            run_stat_col = header.index("run_stat")
            idx_col = header.index("idx") if "idx" in header else None
            name_col = header.index("name") if "name" in header else None
            for r_i, row in enumerate(rows):
                if len(row) <= run_stat_col:
                    # 已有 run_stat 表头但该数据行缺少尾部列：补齐至 run_stat_col 并默认置为在运 "1"，防 N-1 赋值 IndexError
                    row.extend([""] * (run_stat_col - len(row)))
                    row.append("1")
                raw_stat = row[run_stat_col]
                if eff_rs_col is not None and r_i < len(eff_rlist) and eff_rs_col < len(eff_rlist[r_i]):
                    if int(_as_float(eff_rlist[r_i][eff_rs_col], 1)) != 1:
                        continue
                if int(_as_float(raw_stat, 1)) == 1 and _is_switch_closed_row(table, header, row):
                    raw_idx = row[idx_col] if (idx_col is not None and idx_col < len(row)) else None
                    idx = _as_idx(raw_idx)
                    raw_name = row[name_col] if (name_col is not None and name_col < len(row)) else None
                    disp_name = (
                        _normalize_load_name(idx, raw_name)
                        if table in {"ACLoad", "DCLoad"}
                        else (str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else str(idx))
                    )
                    yield table, source_table, idx, disp_name, row, run_stat_col


def _write_outage_case(src_file: str | Path, dst_file: str | Path, table: str, idx: int) -> None:
    book = EBook(src_file)
    matched_blocks = [
        blk
        for raw_name, blk in book.data.items()
        if (
            str(raw_name).split("::", 1)[0].split()[0].strip()
            if str(raw_name).strip()
            else str(raw_name)
        )
        == table
    ]
    if not matched_blocks:
        raise ValueError(f"contingency table not found: {table}")
    found = False
    # 扫描全部同名分段块中匹配 idx 的设备，避免多段分块漏停运
    for block in matched_blocks:
        for row in block.data:
            if _as_idx(row.get("idx")) == idx:
                if "run_stat" not in block.header_list:
                    block.header_list.append("run_stat")
                    for r_init in block.data:
                        r_init.setdefault("run_stat", 1)
                row["run_stat"] = 0
                found = True
    if not found:
        raise ValueError(f"contingency device not found: {table}.{idx}")
    book.apply_to_file(dst_file)


def write_risk_result(risks: list[CARisk], result_file: str | Path) -> None:
    result_path = Path(result_file)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["risk_source", "risk_dist", "risk_type", "risk_value", "risk_info"]
    rows = [
        {
            "risk_source": risk.risk_source,
            "risk_dist": risk.risk_dist,
            "risk_type": risk.risk_type,
            "risk_value": _fmt(risk.risk_value),
            "risk_info": risk.risk_info,
        }
        for risk in risks
    ]
    result_path.write_text(_format_efile_block("ca_risk_result", header, rows), encoding="utf8")


def _risk_level(n0_risks: list[CARisk], n1_risks: list[CARisk]) -> str:
    all_risks = [*n0_risks, *n1_risks]
    if any(risk.risk_type in {"潮流发散", "负荷损失", "节点失压", "非有限值"} for risk in all_risks):
        return "高"
    if all_risks:
        return "中"
    return "无"


def append_calc_info(
    info_file: str | Path,
    *,
    calc_start_time: str,
    calc_elapsed_seconds: float,
    n0_risk_count: int,
    n1_scan_count: int,
    n1_risk_count: int,
    risk_level: str,
    allow_backup: bool = True,
) -> None:
    info_path = Path(info_file)
    info_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "calc_start_time",
        "calc_elapsed_seconds",
        "n0_risk_count",
        "n1_scan_count",
        "n1_risk_count",
        "risk_level",
    ]
    rows = []
    if info_path.exists() and info_path.stat().st_size > 0:
        try:
            block = EBook(info_path).data.get("ca_calc_info")
            if block is not None and block.header_list == header:
                rows.extend(block.data)
        except Exception as exc:
            import warnings as _warnings
            bak_path = info_path.with_suffix(info_path.suffix + ".bak")
            bak_note = ""
            # 禁止跟随符号链接覆盖写入白名单外文件，并支持受控入口禁用 .bak 旁路写入
            if allow_backup and not bak_path.is_symlink():
                try:
                    bak_path.write_bytes(info_path.read_bytes())
                    bak_note = f"，已备份至 {bak_path}"
                except Exception:
                    pass
            _warnings.warn(f"读取历史 ca_calc_info 失败{bak_note}: {exc}", RuntimeWarning, stacklevel=2)
            rows = []
    rows.append(
        {
            "calc_start_time": calc_start_time,
            "calc_elapsed_seconds": _fmt(calc_elapsed_seconds),
            "n0_risk_count": str(int(n0_risk_count)),
            "n1_scan_count": str(int(n1_scan_count)),
            "n1_risk_count": str(int(n1_risk_count)),
            "risk_level": risk_level,
        }
    )
    info_path.write_text(_format_efile_block("ca_calc_info", header, rows), encoding="utf8")


def run_hybrid_ca(
    model_file: str | Path = DEFAULT_MODEL_FILE,
    limit_file: str | Path = DEFAULT_LIMIT_FILE,
    n0_result_file: str | Path = DEFAULT_N0_RESULT_FILE,
    n1_result_file: str | Path = DEFAULT_N1_RESULT_FILE,
    calc_info_file: str | Path = DEFAULT_CALC_INFO_FILE,
    *,
    scan_n1: bool = True,
    allow_info_backup: bool = True,
    parameter_file: str | Path | None = None,
    parameters=None,
) -> tuple[list[CARisk], list[CARisk]]:
    start_clock = time.perf_counter()
    calc_start_time = datetime.now().isoformat(timespec="seconds")
    constraints = read_constraints(limit_file)
    n0_risks: list[CARisk] = []
    n1_risks: list[CARisk] = []
    n1_scan_count = 0

    if parameters is not None:
        lf_params = parameters
    elif parameter_file is not None:
        # 显式传入潮流参数文件时直接加载并保留真实异常（如文件不存在或格式损坏），严禁静默降级忽略
        lf_params = load_lf_parameters(parameter_file)
    else:
        try:
            lf_params = load_lf_parameters()
        except Exception as exc:
            import warnings as _warnings
            _warnings.warn(f"加载潮流参数失败，回退默认参数: {exc}", RuntimeWarning, stacklevel=2)
            lf_params = PowerFlowParameters(
                tol=1e-6,
                max_iter=50,
                min_voltage=1e-6,
                divergence_threshold=1e8,
            )

    model_path = Path(model_file)
    use_in_memory_rows = model_path.suffix.lower() not in {".m", ".mat"}
    efile_rows = _read_efile_rows(model_file) if use_in_memory_rows else None

    if use_in_memory_rows:
        base_result, base_error = _run_case_from_rows(model_file, efile_rows, parameters=lf_params)
    else:
        base_result, base_error = _run_case(model_file, parameters=lf_params)
    if base_error is not None or base_result is None or not base_result.converged:
        detail = str(base_error) if base_error is not None else "hybrid_power_flow_not_converged"
        _add_risk(n0_risks, "BASE", "HybridPowerFlow", "潮流发散", 1, detail.replace(" ", "_"))
        write_risk_result(n0_risks, n0_result_file)
        write_risk_result(n1_risks, n1_result_file)
        append_calc_info(
            calc_info_file,
            calc_start_time=calc_start_time,
            calc_elapsed_seconds=time.perf_counter() - start_clock,
            n0_risk_count=len(n0_risks),
            n1_scan_count=n1_scan_count,
            n1_risk_count=len(n1_risks),
            risk_level=_risk_level(n0_risks, n1_risks),
            allow_backup=allow_info_backup,
        )
        return n0_risks, n1_risks

    n0_risks.extend(collect_limit_risks(base_result, constraints, "BASE"))
    base_loads_map = _active_load_map(base_result)
    base_nodes_map = _active_node_map(base_result)
    base_load = sum(base_loads_map.values())

    if scan_n1:
        if use_in_memory_rows:
            for _table, source_table, _idx, display_name, row, run_stat_col in _contingency_entries_from_rows(
                efile_rows
            ):
                n1_scan_count += 1
                source = f"N-1:{source_table}.{display_name}"
                old_stat = row[run_stat_col]
                row[run_stat_col] = "0"
                try:
                    result, error = _run_case_from_rows(model_file, efile_rows, parameters=lf_params)
                finally:
                    row[run_stat_col] = old_stat
                if error is not None or result is None or not result.converged:
                    detail = str(error) if error is not None else "hybrid_power_flow_not_converged"
                    _add_risk(n1_risks, source, "HybridPowerFlow", "潮流发散", 1, detail.replace(" ", "_"))
                    continue
                n1_risks.extend(collect_limit_risks(result, constraints, source))
                n1_risks.extend(_collect_deenergized_node_risks(base_nodes_map, result, source))
                excl_ld = (
                    ("ac", int(_idx), str(display_name))
                    if _table == "ACLoad"
                    else (("dc", int(_idx), str(display_name)) if _table == "DCLoad" else None)
                )
                load_loss = _lost_load_power(base_loads_map, result, excluded_load=excl_ld)
                if load_loss > 1e-6:
                    _add_risk(
                        n1_risks,
                        source,
                        "Load",
                        "负荷损失",
                        load_loss,
                        f"loss={_fmt(load_loss)};base_load={_fmt(base_load)}",
                    )
        else:
            # 非 E 文件（如 MATPOWER .m/.mat）直接在内存 PPC 字典副本上按支路/变压器/发电机逐一停运扫描
            from copy import deepcopy as _deepcopy
            from model.ppc_topology import ensure_ac_ppc_topology as _ensure_ac_topo
            from lfcore.hybrid_lf import _build_lf_network_from_single_ac_ppc as _build_single_ac_net

            base_ppc = getattr(base_result.network, "ppc", None)
            if isinstance(base_ppc, dict) and isinstance(base_ppc.get("ac"), dict):
                ac_ppc = base_ppc["ac"]
                # 提取基准网络存活设备掩码，N-1 扫描自动跳过基准态本就处于死岛的设备
                _base_topo = ac_ppc.get("_topology_arrays")
                _base_alive_nodes: set[int] = set()
                if _base_topo is not None and getattr(_base_topo, "node_alive_mask", None) is not None:
                    _bus_arr_b = ac_ppc.get("bus")
                    _bus_cols_b = ac_ppc.get("bus_cols", {})
                    _bus_idx_c = _bus_cols_b.get("idx", 0)
                    _alive_m = np.asarray(_base_topo.node_alive_mask, dtype=bool)
                    if _bus_arr_b is not None and _bus_arr_b.ndim == 2 and _bus_arr_b.shape[0] == _alive_m.size:
                        _base_alive_nodes = {int(v) for v in _bus_arr_b[_alive_m, _bus_idx_c].tolist()}
                for key_arr, src_tbl in (
                    ("branch", "ACBranch"),
                    ("transformer", "ACTransformer"),
                    ("three_winding_transformer", "ACThreeWindingTransformer"),
                    ("gen", "ACUnit"),
                ):
                    arr = ac_ppc.get(key_arr)
                    cols_map = ac_ppc.get(f"{key_arr}_cols", {})
                    st_c = cols_map.get("run_stat", cols_map.get("status"))
                    if arr is None or st_c is None or arr.ndim != 2 or arr.shape[0] == 0:
                        continue
                    names_arr = ac_ppc.get(f"{key_arr}_name")
                    _term_cols = [
                        cols_map[c_k]
                        for c_k in ("node", "i_node", "j_node", "k_node")
                        if c_k in cols_map
                    ]
                    for r_i in range(int(arr.shape[0])):
                        if float(arr[r_i, st_c]) <= 0.0:
                            continue
                        if _base_alive_nodes and _term_cols:
                            if not all(int(arr[r_i, tc]) in _base_alive_nodes for tc in _term_cols):
                                continue
                        n1_scan_count += 1
                        dev_disp = (
                            str(names_arr[r_i])
                            if (names_arr is not None and r_i < len(names_arr) and str(names_arr[r_i]).strip())
                            else f"{src_tbl}_{r_i + 1}"
                        )
                        source = f"N-1:{src_tbl}.{dev_disp}"
                        trial_ac_ppc = _deepcopy(ac_ppc)
                        trial_ac_ppc[key_arr][r_i, st_c] = 0.0
                        # MATPOWER 变压器开断时同步停运拆出的 j 端附加充电电纳行，消除残留幽灵无功补偿
                        if key_arr == "transformer":
                            xf_shunt_map = trial_ac_ppc.get("_xfmr_shunt_rows")
                            sh_arr = trial_ac_ppc.get("shunt")
                            sh_cols = trial_ac_ppc.get("shunt_cols", {})
                            sh_st = sh_cols.get("run_stat", sh_cols.get("status"))
                            if isinstance(xf_shunt_map, dict) and sh_arr is not None and sh_st is not None:
                                sh_row = xf_shunt_map.get(r_i)
                                if sh_row is not None and 0 <= int(sh_row) < int(sh_arr.shape[0]):
                                    sh_arr[int(sh_row), sh_st] = 0.0
                        trial_ac_ppc.pop("_topology_arrays", None)
                        trial_ac_ppc.pop("_topology_signature", None)
                        trial_ac_ppc.pop("_ac_topology_signature", None)
                        trial_ac_ppc.pop("_topology_input", None)
                        trial_ac_ppc.pop("_topology_preverified", None)
                        trial_ac_ppc.pop("_setpoints_preverified", None)
                        trial_ac_ppc.pop("_setpoint_corrections", None)
                        try:
                            trial_net = _build_single_ac_net(model_file, _ensure_ac_topo(trial_ac_ppc))
                            calc_n1 = HybridPowerFlowCalc(trial_net, parameters=lf_params, verbose=False, result_mode="full")
                            calc_n1.run()
                            result, error = calc_n1.lf_result, None
                        except Exception as exc:
                            result, error = None, exc
                        if error is not None or result is None or not result.converged:
                            detail = str(error) if error is not None else "hybrid_power_flow_not_converged"
                            _add_risk(n1_risks, source, "HybridPowerFlow", "潮流发散", 1, detail.replace(" ", "_"))
                            continue
                        n1_risks.extend(collect_limit_risks(result, constraints, source))
                        n1_risks.extend(_collect_deenergized_node_risks(base_nodes_map, result, source))
                        load_loss = _lost_load_power(base_loads_map, result)
                        if load_loss > 1e-6:
                            _add_risk(
                                n1_risks,
                                source,
                                "Load",
                                "负荷损失",
                                load_loss,
                                f"loss={_fmt(load_loss)};base_load={_fmt(base_load)}",
                            )
            elif model_path.suffix.lower() not in {".m", ".mat"}:
                with tempfile.TemporaryDirectory(prefix="hybrid_ca_") as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    for table, source_table, idx, display_name in _contingency_rows(model_file):
                        n1_scan_count += 1
                        source = f"N-1:{source_table}.{display_name}"
                        outage_file = tmp_path / f"{table}_{idx}.e"
                        _write_outage_case(model_file, outage_file, table, idx)
                        result, error = _run_case(outage_file, parameters=lf_params)
                        if error is not None or result is None or not result.converged:
                            detail = str(error) if error is not None else "hybrid_power_flow_not_converged"
                            _add_risk(n1_risks, source, "HybridPowerFlow", "潮流发散", 1, detail.replace(" ", "_"))
                            continue
                        n1_risks.extend(collect_limit_risks(result, constraints, source))
                        n1_risks.extend(_collect_deenergized_node_risks(base_nodes_map, result, source))
                        excl_ld = (
                            ("ac", int(idx), str(display_name))
                            if table == "ACLoad"
                            else (("dc", int(idx), str(display_name)) if table == "DCLoad" else None)
                        )
                        load_loss = _lost_load_power(base_loads_map, result, excluded_load=excl_ld)
                        if load_loss > 1e-6:
                            _add_risk(
                                n1_risks,
                                source,
                                "Load",
                                "负荷损失",
                                load_loss,
                                f"loss={_fmt(load_loss)};base_load={_fmt(base_load)}",
                            )

    write_risk_result(n0_risks, n0_result_file)
    write_risk_result(n1_risks, n1_result_file)
    append_calc_info(
        calc_info_file,
        calc_start_time=calc_start_time,
        calc_elapsed_seconds=time.perf_counter() - start_clock,
        n0_risk_count=len(n0_risks),
        n1_scan_count=n1_scan_count,
        n1_risk_count=len(n1_risks),
        risk_level=_risk_level(n0_risks, n1_risks),
        allow_backup=allow_info_backup,
    )
    return n0_risks, n1_risks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid AC/DC N-1 contingency analysis")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_FILE), help="Hybrid network E file.")
    parser.add_argument("--limit", default=str(DEFAULT_LIMIT_FILE), help="Security constraint E file.")
    parser.add_argument("--n0-output", default=str(DEFAULT_N0_RESULT_FILE), help="Base-case risk result E file.")
    parser.add_argument("--n1-output", default=str(DEFAULT_N1_RESULT_FILE), help="N-1 risk result E file.")
    parser.add_argument("--info-output", default=str(DEFAULT_CALC_INFO_FILE), help="CA calculation info E file.")
    parser.add_argument("--no-n1", action="store_true", help="Only evaluate the base case.")
    args = parser.parse_args(argv)

    n0_risks, n1_risks = run_hybrid_ca(
        args.model,
        args.limit,
        args.n0_output,
        args.n1_output,
        args.info_output,
        scan_n1=not args.no_n1,
    )
    print(f"CA base risks: {len(n0_risks)}")
    print(f"CA N-1 risks: {len(n1_risks)}")
    print(f"Base result: {Path(args.n0_output).resolve()}")
    print(f"N-1 result: {Path(args.n1_output).resolve()}")
    print(f"Calc info: {Path(args.info_output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
