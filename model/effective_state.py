"""Resolve composite-device run state before building load-flow inputs."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, Hashable, Mapping, Optional, Tuple


_TERMINAL_SUFFIX = re.compile(r"_t\d+$", re.IGNORECASE)
_KNOWN_REFERENCE_ALIASES = {
    "acunit": ("ACUnit", "ACGenerator"),
    "dcunit": ("DCUnit", "DCGenerator"),
    "h2unit": ("H2Unit", "HydroSource"),
    "hydrounit": ("HydroUnit", "HydroSource"),
    "h2source": ("H2Source", "HydroSource"),
    "h2load": ("H2Load", "HydroLoad"),
    "h2storage": ("H2Storage", "HydroStorage"),
    "hydrosource": ("HydroSource",),
    "hydroload": ("HydroLoad",),
    "hydrostorage": ("HydroStorage",),
    "heatunit": ("HeatUnit", "HeatSource", "HeatSource2"),
    "heatsource": ("HeatSource", "HeatSource2"),
    "heatsource2": ("HeatSource2", "HeatSource"),
    "heatload": ("HeatLoad", "HeatLoad2"),
    "heatload2": ("HeatLoad2", "HeatLoad"),
    "heatstorage": ("HeatStorage", "HeatStorage2"),
    "heatstorage2": ("HeatStorage2", "HeatStorage"),
    "gasunit": ("GasUnit", "GasSource"),
    "gassource": ("GasSource",),
    "gasload": ("GasLoad",),
    "gasstorage": ("GasStorage",),
    "steamunit": ("SteamUnit", "SteamSource"),
    "steamsource": ("SteamSource",),
    "steamload": ("SteamLoad",),
    "steamstorage": ("SteamStorage",),
    "waterunit": ("WaterUnit", "WaterSource"),
    "watersource": ("WaterSource",),
    "waterload": ("WaterLoad",),
    "waterstorage": ("WaterStorage",),
}


@dataclass(frozen=True)
class _RowNode:
    table: str
    row_pos: int
    index: Hashable
    name: str
    own_online: bool
    run_stat_col: Optional[int]


def _normalized_name(value: Any) -> str:
    return "".join(char.lower() for char in str(value) if char.isalnum())


def _canonical_index(value: Any) -> Optional[Hashable]:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if math.isfinite(number) and number.is_integer():
        return int(number)
    return text


_MISSING_CELL_TOKENS = frozenset({"", "-", "--", "n/a", "na", "none", "null", "nan"})


def _is_missing_cell(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_CELL_TOKENS
    return False


def _online(value: Any) -> bool:
    if _is_missing_cell(value):
        return True
    try:
        num = float(value)
    except (TypeError, ValueError):
        text = str(value).strip()
        if text.lower() in _MISSING_CELL_TOKENS:
            return True
        return text.lower() in {"true", "on", "online", "running"}
    if not math.isfinite(num):
        return False
    return int(num) == 1


def _column_positions(header) -> Dict[str, int]:
    return {str(name).strip().lower(): pos for pos, name in enumerate(header)}


def _reference_targets(column_name: str, aliases: Mapping[str, Tuple[str, ...]]) -> Tuple[str, ...]:
    name = str(column_name).strip().lower()
    if not name.startswith("idx_"):
        return ()
    reference_name = _TERMINAL_SUFFIX.sub("", name[4:])
    return aliases.get(_normalized_name(reference_name), ())


def _table_alias_groups(rows: Mapping[str, Mapping[str, Any]]) -> Dict[str, Tuple[str, ...]]:
    grouped: Dict[str, list[str]] = {}
    for table_name in rows:
        t_str = str(table_name)
        norm_full = _normalized_name(t_str)
        lst_full = grouped.setdefault(norm_full, [])
        if t_str not in lst_full:
            lst_full.append(t_str)
        if "::" in t_str:
            base_t = t_str.split("::", 1)[0].strip()
            if base_t:
                norm_base = _normalized_name(base_t)
                lst_base = grouped.setdefault(norm_base, [])
                if t_str not in lst_base:
                    lst_base.append(t_str)
    for alias, candidates in _KNOWN_REFERENCE_ALIASES.items():
        if alias in grouped:
            continue
        for candidate in candidates:
            target_tables = grouped.get(_normalized_name(candidate))
            if target_tables:
                grouped[alias] = list(target_tables)
                break
    return {k: tuple(v) for k, v in grouped.items()}


def _table_aliases(rows: Mapping[str, Mapping[str, Any]]) -> Dict[str, str]:
    """兼容旧单值接口：返回每个规范表别名映射的首段表名。"""
    return {k: v[0] for k, v in _table_alias_groups(rows).items() if v}


def propagate_composite_run_states(rows):
    """Return copy-on-write E rows with offline composite ancestors applied.

    A relationship column uses the model convention ``idx_<child-table>_tN``
    (or ``idx_<child-table>``). The source mapping and its row objects are never
    changed. Only rows whose effective ``run_stat`` differs are copied.
    """

    if not isinstance(rows, Mapping):
        return rows, []

    # 快速检查：若所有表头均不包含 idx_* 复合外键列，则无需构建别名表与关系图
    has_idx_ref = False
    for table in rows.values():
        if not isinstance(table, Mapping):
            continue
        for column_name in table.get("header_list", ()):
            name_str = str(column_name).strip()
            if len(name_str) > 4 and name_str[:4].lower() == "idx_":
                has_idx_ref = True
                break
        if has_idx_ref:
            break
    if not has_idx_ref:
        return rows, []

    aliases = _table_alias_groups(rows)
    relation_columns: Dict[str, Tuple[Tuple[int, str], ...]] = {}
    relevant_tables = set()
    for raw_table_name, table in rows.items():
        if not isinstance(table, Mapping):
            continue
        table_name = str(raw_table_name)
        refs = []
        for pos, column_name in enumerate(table.get("header_list", ())):
            target_tables = _reference_targets(column_name, aliases)
            for target_table in target_tables:
                refs.append((pos, target_table))
                relevant_tables.add(target_table)
        if refs:
            relation_columns[table_name] = tuple(refs)
            relevant_tables.add(table_name)
    if not relation_columns:
        return rows, []

    nodes: Dict[Tuple[str, Hashable], _RowNode] = {}
    row_positions_by_key: Dict[Tuple[str, Hashable], list[int]] = {}

    for raw_table_name, table in rows.items():
        if not isinstance(table, Mapping):
            continue
        table_name = str(raw_table_name)
        if table_name not in relevant_tables:
            continue
        header = list(table.get("header_list", ()))
        table_rows = list(table.get("rows", ()))
        columns = _column_positions(header)
        index_col = columns.get("idx", columns.get("id"))
        if index_col is None:
            continue
        run_stat_col = columns.get("run_stat")
        name_col = columns.get("name")
        for row_pos, row in enumerate(table_rows):
            if index_col >= len(row):
                continue
            index = _canonical_index(row[index_col])
            if index is None:
                continue
            name = (
                str(row[name_col])
                if name_col is not None and name_col < len(row) and row[name_col] not in (None, "")
                else f"{table_name}[{index}]"
            )
            own_online = _online(row[run_stat_col]) if run_stat_col is not None and run_stat_col < len(row) else True
            key = (table_name, index)
            row_positions_by_key.setdefault(key, []).append(row_pos)
            existing = nodes.get(key)
            if existing is None:
                nodes[key] = _RowNode(
                    table=table_name,
                    row_pos=row_pos,
                    index=index,
                    name=name,
                    own_online=own_online,
                    run_stat_col=run_stat_col,
                )
            elif not own_online and existing.own_online:
                nodes[key] = _RowNode(
                    table=existing.table,
                    row_pos=existing.row_pos,
                    index=existing.index,
                    name=existing.name,
                    own_online=False,
                    run_stat_col=existing.run_stat_col,
                )

    parents_by_child: Dict[Tuple[str, Hashable], list[Tuple[str, Hashable]]] = {}
    for table_name, table in rows.items():
        rel_cols = relation_columns.get(table_name)
        if not rel_cols:
            continue
        header_t = list(table.get("header_list") or ())
        cols_t = _column_positions(header_t)
        idx_col_t = cols_t.get("idx")
        if idx_col_t is None:
            idx_col_t = cols_t.get("id")
        if idx_col_t is None:
            continue
        for row in table.get("rows", ()):
            if idx_col_t >= len(row):
                continue
            p_idx = _canonical_index(row[idx_col_t])
            if p_idx is None:
                continue
            parent_key = (table_name, p_idx)
            if parent_key not in nodes:
                continue
            for column_pos, child_table in rel_cols:
                if column_pos >= len(row):
                    continue
                child_index = _canonical_index(row[column_pos])
                if child_index is None:
                    continue
                child_key = (child_table, child_index)
                if child_key in nodes:
                    p_list = parents_by_child.setdefault(child_key, [])
                    if parent_key not in p_list:
                        p_list.append(parent_key)

    state_cache: Dict[Tuple[str, Hashable], Tuple[bool, Optional[Tuple[str, Hashable]]]] = {}

    def effective_state(key, visiting):
        cached = state_cache.get(key)
        if cached is not None:
            return cached
        node = nodes[key]
        if not node.own_online:
            result = (False, key)
            state_cache[key] = result
            return result
        if key in visiting:
            # 环回边仅返回临时结果，绝不写入 state_cache，避免外层节点在未遍历全部父节点前将环内节点永久错缓存为在线
            return True, None, True
        visiting.add(key)
        saw_cycle = False
        try:
            for parent_key in parents_by_child.get(key, ()):
                parent_res = effective_state(parent_key, visiting)
                if len(parent_res) == 3:
                    parent_online, blocker, child_cycle = parent_res
                    saw_cycle = saw_cycle or child_cycle
                else:
                    parent_online, blocker = parent_res
                if not parent_online:
                    result = (False, blocker or parent_key)
                    state_cache[key] = result
                    return result
        finally:
            visiting.discard(key)
        result = (True, None)
        if not saw_cycle:
            state_cache[key] = result
            return result
        return True, None, True

    changes = []
    for key, node in nodes.items():
        res_k = effective_state(key, set())
        online, blocker_key = res_k[0], res_k[1]
        if online or not node.own_online or blocker_key is None:
            continue
        blocker = nodes[blocker_key]
        changes.append((node, blocker))

    if not changes:
        return rows, []

    effective_rows = dict(rows)
    copied_table_rows: Dict[str, list] = {}
    effective_run_stat_col: Dict[str, int] = {}
    overrides = []
    for node, blocker in changes:
        table_rows = copied_table_rows.get(node.table)
        if table_rows is None:
            source_table = rows[node.table]
            table_copy = dict(source_table)
            header_copy = list(source_table.get("header_list", ()))
            table_rows = list(source_table.get("rows", ()))
            rs_col = node.run_stat_col
            if rs_col is None:
                rs_col = len(header_copy)
                header_copy.append("run_stat")
                table_copy["header_list"] = header_copy
                table_rows = [
                    [*list(r), *([None] * max(0, rs_col - len(r))), 1]
                    for r in table_rows
                ]
            table_copy["rows"] = table_rows
            effective_rows[node.table] = table_copy
            copied_table_rows[node.table] = table_rows
            effective_run_stat_col[node.table] = rs_col
        rs_col = effective_run_stat_col[node.table]
        for target_row_pos in row_positions_by_key.get((node.table, node.index), [node.row_pos]):
            row_copy = list(table_rows[target_row_pos])
            if rs_col >= len(row_copy):
                row_copy.extend([None] * (rs_col - len(row_copy) + 1))
            row_copy[rs_col] = 0
            table_rows[target_row_pos] = row_copy
        overrides.append(
            {
                "dev_type": node.table,
                "dev_idx": node.index,
                "dev_name": node.name,
                "source_run_stat": 1,
                "effective_run_stat": 0,
                "reason": "上级组合设备退运",
                "ancestor_type": blocker.table,
                "ancestor_idx": blocker.index,
                "ancestor_name": blocker.name,
            }
        )

    return effective_rows, overrides
