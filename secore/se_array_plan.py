import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from model.meas_model import (
    Measurement,
    MeasurementList,
    MeasurementTable,
    MeasurementTableView,
    TableBackedMeasurementList,
    MeasurementView,
    _concat_optional_int_field as _model_concat_optional_int_field,
    _concat_optional_object_field as _model_concat_optional_object_field,
    measurement_table_from_measurements,
    measurement_table_status_code,
)


@dataclass(frozen=True)
class ActiveMeasurementView:
    source_table: MeasurementTable
    measurements: object
    table: MeasurementTable
    source_rows: np.ndarray
    z: np.ndarray
    weight: np.ndarray
    angle_mask: np.ndarray
    all_active: bool
    rows_by_device_type_code: Dict[int, np.ndarray]


@dataclass(frozen=True)
class MeasurementPartitions:
    measurements: Dict[str, MeasurementList]
    rows: Dict[str, np.ndarray]


@dataclass(frozen=True)
class MeasurementPlanTable:
    table: MeasurementTable
    row: np.ndarray
    device_type_code: np.ndarray
    meas_kind: np.ndarray
    device_pos: np.ndarray
    handled: np.ndarray


def _merge_device_names_vocab(
    head: MeasurementTable,
    tail: MeasurementTable,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, int]]]:
    """合并两张量测表的 device_names 词典并重映射 tail 的 device_name_id 偏移，杜绝词典截断或串号。

    支持：
    - 单侧空表零重映射直通；
    - 两侧共享同一词典对象 O(1) 拼接；
    - 复用 head 上缓存的词典反向索引表，实现连续拼接的 O(|tail_vocab|) 增量合并。
    """
    h_vocab = getattr(head, "device_names", None)
    t_vocab = getattr(tail, "device_names", None)
    h_id = getattr(head, "device_name_id", None)
    t_id = getattr(tail, "device_name_id", None)
    if h_vocab is None and t_vocab is None:
        return None, _concat_optional_int_field(head, tail, "device_name_id"), None

    n_h = int(head.idx.size)
    n_t = int(tail.idx.size)

    # 快速路径 1：同词典对象直接拼接（无需重建词典映射）
    if (
        h_vocab is not None
        and h_vocab is t_vocab
        and h_id is not None
        and t_id is not None
    ):
        h_ids = np.asarray(h_id, dtype=np.int64)
        t_ids = np.asarray(t_id, dtype=np.int64)
        if h_ids.size == n_h and t_ids.size == n_t:
            v_arr = np.asarray(h_vocab, dtype=object)
            cached_map = getattr(head, "_device_names_vocab_map", None)
            if not isinstance(cached_map, dict) or len(cached_map) != int(v_arr.size):
                cached_map = None
            return v_arr, np.concatenate((h_ids, t_ids)), cached_map

    # 快速路径 2：一侧为空且另一侧已有合法词典与 id，直接透传
    if n_h == 0 and t_vocab is not None and t_id is not None:
        t_ids = np.asarray(t_id, dtype=np.int64)
        t_v = np.asarray(t_vocab, dtype=object)
        if t_ids.size == n_t and t_v.size > 0:
            t_map = getattr(tail, "_device_names_vocab_map", None)
            if isinstance(t_map, dict) and len(t_map) == int(t_v.size):
                return t_v, t_ids.copy(), dict(t_map)
    if n_t == 0 and h_vocab is not None and h_id is not None:
        h_ids = np.asarray(h_id, dtype=np.int64)
        h_v = np.asarray(h_vocab, dtype=object)
        if h_ids.size == n_h and h_v.size > 0:
            h_map = getattr(head, "_device_names_vocab_map", None)
            if isinstance(h_map, dict) and len(h_map) == int(h_v.size):
                return h_v, h_ids.copy(), dict(h_map)

    vocab_list: list = []
    vocab_map: Dict[str, int] = {}

    def _intern(name_str: str) -> int:
        idx_v = vocab_map.get(name_str)
        if idx_v is None:
            idx_v = len(vocab_list)
            vocab_map[name_str] = idx_v
            vocab_list.append(name_str)
        return idx_v

    def _remap_side(tbl: MeasurementTable, vocab_arr, id_arr, *, allow_prefix_reuse: bool = False) -> np.ndarray:
        n_s = int(tbl.idx.size)
        if n_s == 0:
            return np.empty(0, dtype=np.int64)
        if vocab_arr is not None and id_arr is not None:
            ids = np.asarray(id_arr, dtype=np.int64)
            v_arr = np.asarray(vocab_arr, dtype=object)
            n_v = int(v_arr.size)
            if ids.size == n_s and n_v > 0:
                # 若 head 词典已有唯一映射缓存，直接作为前缀复用，跳过全表 _intern 与重映射
                if allow_prefix_reuse and not vocab_list:
                    h_cached = getattr(tbl, "_device_names_vocab_map", None)
                    if isinstance(h_cached, dict) and len(h_cached) == n_v:
                        vocab_list.extend(v_arr.tolist())
                        vocab_map.update(h_cached)
                        out = np.where((ids >= 0) & (ids < n_v), ids, -1)
                        return out
                v_raw = v_arr.tolist()
                remap = np.empty(n_v, dtype=np.int64)
                for i_v, raw_s in enumerate(v_raw):
                    s = raw_s if type(raw_s) is str else str(raw_s)
                    idx_v = vocab_map.get(s)
                    if idx_v is None:
                        idx_v = len(vocab_list)
                        vocab_map[s] = idx_v
                        vocab_list.append(s)
                    remap[i_v] = idx_v
                # 若恒等映射（0..n_v-1）且无需重排，省去一次大表 gather
                if allow_prefix_reuse and len(vocab_list) == n_v:
                    return np.where((ids >= 0) & (ids < n_v), ids, -1)
                out = np.full(n_s, -1, dtype=np.int64)
                ok = (ids >= 0) & (ids < n_v)
                if np.any(ok):
                    out[ok] = remap[ids[ok]]
                return out
        out = np.full(n_s, -1, dtype=np.int64)
        dn_obj = np.asarray(getattr(tbl, "device_name", ()), dtype=object)
        if dn_obj.size == n_s:
            for k_i, val in enumerate(dn_obj.tolist()):
                if val is not None:
                    s = val if type(val) is str else str(val)
                    if s != "":
                        out[k_i] = _intern(s)
        return out

    h_out = _remap_side(head, h_vocab, h_id, allow_prefix_reuse=True)
    t_out = _remap_side(tail, t_vocab, t_id, allow_prefix_reuse=False)
    return np.asarray(vocab_list, dtype=object), np.concatenate((h_out, t_out)), vocab_map


def _concat_prefilter_reason(head: MeasurementTable, tail: MeasurementTable) -> Optional[np.ndarray]:
    h_r = getattr(head, "prefilter_reason", None)
    t_r = getattr(tail, "prefilter_reason", None)
    if h_r is None and t_r is None:
        return None
    h_arr = np.asarray(h_r, dtype=object) if h_r is not None else np.full(int(head.idx.size), "", dtype=object)
    t_arr = np.asarray(t_r, dtype=object) if t_r is not None else np.full(int(tail.idx.size), "", dtype=object)
    if h_arr.size != int(head.idx.size):
        h_arr = np.full(int(head.idx.size), "", dtype=object)
    if t_arr.size != int(tail.idx.size):
        t_arr = np.full(int(tail.idx.size), "", dtype=object)
    return np.concatenate((h_arr, t_arr))


def _concat_normalized_row_mask(head: MeasurementTable, tail: MeasurementTable) -> Optional[np.ndarray]:
    h_m = getattr(head, "_normalized_row_mask", None)
    t_m = getattr(tail, "_normalized_row_mask", None)
    if h_m is None and t_m is None:
        return None
    n_h = int(head.idx.size)
    n_t = int(tail.idx.size)
    if h_m is not None:
        h_arr = np.asarray(h_m, dtype=bool)
        if h_arr.size != n_h:
            h_arr = np.full(n_h, bool(getattr(head, "normalized", False)), dtype=bool)
    else:
        h_arr = np.full(n_h, bool(getattr(head, "normalized", False)), dtype=bool)
    if t_m is not None:
        t_arr = np.asarray(t_m, dtype=bool)
        if t_arr.size != n_t:
            t_arr = np.full(n_t, bool(getattr(tail, "normalized", False)), dtype=bool)
    else:
        t_arr = np.full(n_t, bool(getattr(tail, "normalized", False)), dtype=bool)
    return np.concatenate((h_arr, t_arr))


def concat_measurement_tables(head: MeasurementTable, tail: MeasurementTable) -> MeasurementTable:
    merged_vocab, merged_dn_id, merged_vocab_map = _merge_device_names_vocab(head, tail)
    h_dp = getattr(head, "device_pos", None)
    t_dp = getattr(tail, "device_pos", None)
    if h_dp is not None and t_dp is not None:
        merged_dp = _concat_optional_int_field(head, tail, "device_pos")
    elif int(head.idx.size) == 0 and t_dp is not None:
        merged_dp = np.asarray(t_dp, dtype=np.int64).copy()
    elif int(tail.idx.size) == 0 and h_dp is not None:
        merged_dp = np.asarray(h_dp, dtype=np.int64).copy()
    else:
        merged_dp = None
    out = MeasurementTable(
        idx=np.concatenate((head.idx, tail.idx)),
        name=_concat_optional_object_field(head, tail, "name"),
        device_type=_concat_optional_object_field(head, tail, "device_type"),
        device_name=_concat_optional_object_field(head, tail, "device_name"),
        meas_type=_concat_optional_object_field(head, tail, "meas_type"),
        weight=np.concatenate((head.weight, tail.weight)),
        valid=np.concatenate((head.valid, tail.valid)),
        value=np.concatenate((head.value, tail.value)),
        device_type_code=np.concatenate((head.device_type_code, tail.device_type_code)),
        angle_mask=np.concatenate((head.angle_mask, tail.angle_mask)),
        status_code=np.concatenate((measurement_table_status_code(head), measurement_table_status_code(tail))),
        rows_by_device_type_code=None,
        device_name_id=merged_dn_id,
        meas_type_code=_concat_optional_int_field(head, tail, "meas_type_code"),
        device_pos=merged_dp,
        device_names=merged_vocab,
    )
    if merged_vocab_map is not None:
        setattr(out, "_device_names_vocab_map", merged_vocab_map)
    merged_reason = _concat_prefilter_reason(head, tail)
    if merged_reason is not None:
        setattr(out, "prefilter_reason", merged_reason)
    merged_norm_mask = _concat_normalized_row_mask(head, tail)
    if merged_norm_mask is not None:
        setattr(out, "_normalized_row_mask", merged_norm_mask)
    return out


def concat_many_measurement_tables(tables: Sequence[MeasurementTable]) -> MeasurementTable:
    """一次性批量拼接多张量测表，消除循环两两拼接带来的 O(K^2) 词典重建与数组重复拷贝。"""
    non_empty = [t for t in tables if t is not None and int(t.idx.size) > 0]
    if not non_empty:
        return measurement_table_from_measurements(MeasurementList())
    if len(non_empty) == 1:
        # 保持与 concat_measurement_tables(empty, t) 一致的独立副本语义
        return concat_measurement_tables(measurement_table_from_measurements(MeasurementList()), non_empty[0])

    # 1) 一次性合并 device_names 词典与 device_name_id
    any_vocab = any(getattr(t, "device_names", None) is not None for t in non_empty)
    merged_vocab: Optional[np.ndarray] = None
    merged_vocab_map: Optional[Dict[str, int]] = None
    if any_vocab:
        vocab_list: list = []
        vocab_map: Dict[str, int] = {}
        dn_id_chunks = []
        for tbl in non_empty:
            n_s = int(tbl.idx.size)
            v_arr = getattr(tbl, "device_names", None)
            id_arr = getattr(tbl, "device_name_id", None)
            if v_arr is not None and id_arr is not None:
                ids = np.asarray(id_arr, dtype=np.int64)
                v_obj = np.asarray(v_arr, dtype=object)
                n_v = int(v_obj.size)
                if ids.size == n_s and n_v > 0:
                    if not vocab_list:
                        h_cached = getattr(tbl, "_device_names_vocab_map", None)
                        if isinstance(h_cached, dict) and len(h_cached) == n_v:
                            vocab_list.extend(v_obj.tolist())
                            vocab_map.update(h_cached)
                            dn_id_chunks.append(np.where((ids >= 0) & (ids < n_v), ids, -1))
                            continue
                    remap = np.empty(n_v, dtype=np.int64)
                    for i_v, raw_s in enumerate(v_obj.tolist()):
                        s = raw_s if type(raw_s) is str else str(raw_s)
                        idx_v = vocab_map.get(s)
                        if idx_v is None:
                            idx_v = len(vocab_list)
                            vocab_map[s] = idx_v
                            vocab_list.append(s)
                        remap[i_v] = idx_v
                    out_ids = np.full(n_s, -1, dtype=np.int64)
                    ok = (ids >= 0) & (ids < n_v)
                    if np.any(ok):
                        out_ids[ok] = remap[ids[ok]]
                    dn_id_chunks.append(out_ids)
                    continue
            out_ids = np.full(n_s, -1, dtype=np.int64)
            dn_obj = np.asarray(getattr(tbl, "device_name", ()), dtype=object)
            if dn_obj.size == n_s:
                for k_i, val in enumerate(dn_obj.tolist()):
                    if val is not None:
                        s = val if type(val) is str else str(val)
                        if s != "":
                            idx_v = vocab_map.get(s)
                            if idx_v is None:
                                idx_v = len(vocab_list)
                                vocab_map[s] = idx_v
                                vocab_list.append(s)
                            out_ids[k_i] = idx_v
            dn_id_chunks.append(out_ids)
        merged_vocab = np.asarray(vocab_list, dtype=object)
        merged_dn_id = np.concatenate(dn_id_chunks)
        merged_vocab_map = vocab_map
    else:
        if all(
            getattr(t, "device_name_id", None) is not None
            and int(np.asarray(getattr(t, "device_name_id")).size) == int(t.idx.size)
            for t in non_empty
        ):
            merged_dn_id = np.concatenate([np.asarray(t.device_name_id, dtype=np.int64) for t in non_empty])
        else:
            merged_dn_id = None

    def _concat_many_opt_obj(field_name: str) -> np.ndarray:
        from model.meas_model import _materialize_optional_object_field
        arrs = [np.asarray(getattr(t, field_name), dtype=object) for t in non_empty]
        if all(a.size == 0 for a in arrs):
            return np.asarray([], dtype=object)
        filled = [
            a if a.size == int(t.idx.size) else _materialize_optional_object_field(t, field_name)
            for t, a in zip(non_empty, arrs)
        ]
        return np.concatenate(filled)

    def _concat_many_opt_int(field_name: str):
        vals = [getattr(t, field_name, None) for t in non_empty]
        if all(v is None for v in vals):
            return None
        if field_name == "device_pos":
            # 与 concat_measurement_tables 一致：全部非空表都具备 device_pos 时才拼接，否则返回 None
            if not all(v is not None for v in vals):
                return None
            return np.concatenate([np.asarray(v, dtype=np.int64) for v in vals])
        fill_val = 0 if field_name == "meas_type_code" else -1
        out_dtype = np.int16 if field_name == "meas_type_code" else np.int64
        filled = [
            np.full(int(t.idx.size), fill_val, dtype=out_dtype) if v is None else np.asarray(v, dtype=out_dtype)
            for t, v in zip(non_empty, vals)
        ]
        return np.concatenate(filled)

    out = MeasurementTable(
        idx=np.concatenate([t.idx for t in non_empty]),
        name=_concat_many_opt_obj("name"),
        device_type=_concat_many_opt_obj("device_type"),
        device_name=_concat_many_opt_obj("device_name"),
        meas_type=_concat_many_opt_obj("meas_type"),
        weight=np.concatenate([t.weight for t in non_empty]),
        valid=np.concatenate([t.valid for t in non_empty]),
        value=np.concatenate([t.value for t in non_empty]),
        device_type_code=np.concatenate([t.device_type_code for t in non_empty]),
        angle_mask=np.concatenate([t.angle_mask for t in non_empty]),
        status_code=np.concatenate([measurement_table_status_code(t) for t in non_empty]),
        rows_by_device_type_code=None,
        device_name_id=merged_dn_id,
        meas_type_code=_concat_many_opt_int("meas_type_code"),
        device_pos=_concat_many_opt_int("device_pos"),
        device_names=merged_vocab,
    )
    if merged_vocab_map is not None:
        setattr(out, "_device_names_vocab_map", merged_vocab_map)
    if any(getattr(t, "prefilter_reason", None) is not None for t in non_empty):
        r_chunks = []
        for t in non_empty:
            r_raw = getattr(t, "prefilter_reason", None)
            r_arr = np.asarray(r_raw, dtype=object) if r_raw is not None else np.full(int(t.idx.size), "", dtype=object)
            if r_arr.size != int(t.idx.size):
                r_arr = np.full(int(t.idx.size), "", dtype=object)
            r_chunks.append(r_arr)
        setattr(out, "prefilter_reason", np.concatenate(r_chunks))
    if any(getattr(t, "_normalized_row_mask", None) is not None for t in non_empty):
        m_chunks = []
        for t in non_empty:
            m_raw = getattr(t, "_normalized_row_mask", None)
            if m_raw is not None:
                m_arr = np.asarray(m_raw, dtype=bool)
                if m_arr.size != int(t.idx.size):
                    m_arr = np.full(int(t.idx.size), bool(getattr(t, "normalized", False)), dtype=bool)
            else:
                m_arr = np.full(int(t.idx.size), bool(getattr(t, "normalized", False)), dtype=bool)
            m_chunks.append(m_arr)
        setattr(out, "_normalized_row_mask", np.concatenate(m_chunks))
    return out


def _concat_optional_object_field(head: MeasurementTable, tail: MeasurementTable, field_name: str) -> np.ndarray:
    return _model_concat_optional_object_field(head, tail, field_name)


def _concat_optional_int_field(head: MeasurementTable, tail: MeasurementTable, field_name: str):
    return _model_concat_optional_int_field(head, tail, field_name)


def _take_optional_int_field(table: MeasurementTable, row_idx: np.ndarray, field_name: str):
    values = getattr(table, field_name, None)
    if values is None:
        return None
    values = np.asarray(values)
    if values.size != table.idx.size:
        return None
    return values[row_idx]


def _take_optional_object_field(table: MeasurementTable, row_idx: np.ndarray, field_name: str) -> np.ndarray:
    values = np.asarray(getattr(table, field_name), dtype=object)
    if values.size != table.idx.size:
        return np.asarray([], dtype=object)
    return values[row_idx]


def _slice_cached_rows_by_device_type_code(
    cached_rows: Optional[Mapping[int, Sequence[int]]],
    row_idx: np.ndarray,
) -> Optional[Dict[int, np.ndarray]]:
    if cached_rows is None:
        return None
    row_idx = np.asarray(row_idx, dtype=np.int64)
    if row_idx.size == 0:
        return {}
    max_row = int(np.max(row_idx))
    if max_row <= max(1024, row_idx.size * 4):
        row_to_pos = np.full(max_row + 1, -1, dtype=np.int64)
        row_to_pos[row_idx] = np.arange(row_idx.size, dtype=np.int64)
        result: Dict[int, np.ndarray] = {}
        for code, source_rows in cached_rows.items():
            source = np.asarray(source_rows, dtype=np.int64)
            if source.size == 0:
                continue
            source = source[(source >= 0) & (source <= max_row)]
            if source.size == 0:
                continue
            positions = row_to_pos[source]
            positions = positions[positions >= 0]
            if positions.size:
                positions.sort()
                result[int(code)] = positions
        return result
    row_to_pos = {int(row): pos for pos, row in enumerate(row_idx)}
    result = {}
    for code, source_rows in cached_rows.items():
        positions = [row_to_pos[int(row)] for row in source_rows if int(row) in row_to_pos]
        if positions:
            positions.sort()
            result[int(code)] = np.asarray(positions, dtype=np.int64)
    return result


def measurement_table_take(
    table: MeasurementTable,
    rows: Sequence[int],
    rows_by_device_type_code: Optional[Mapping[int, Sequence[int]]] = None,
) -> MeasurementTable:
    row_idx = np.asarray(rows, dtype=np.int64)
    code_rows = (
        {int(code): np.asarray(values, dtype=np.int64) for code, values in rows_by_device_type_code.items()}
        if rows_by_device_type_code is not None
        else _slice_cached_rows_by_device_type_code(
            getattr(table, "rows_by_device_type_code", None),
            row_idx,
        )
    )
    out = MeasurementTable(
        idx=table.idx[row_idx],
        name=_take_optional_object_field(table, row_idx, "name"),
        device_type=_take_optional_object_field(table, row_idx, "device_type"),
        device_name=_take_optional_object_field(table, row_idx, "device_name"),
        meas_type=_take_optional_object_field(table, row_idx, "meas_type"),
        weight=table.weight[row_idx],
        valid=table.valid[row_idx],
        value=table.value[row_idx],
        device_type_code=table.device_type_code[row_idx],
        angle_mask=table.angle_mask[row_idx],
        status_code=measurement_table_status_code(table)[row_idx],
        rows_by_device_type_code=code_rows,
        device_name_id=_take_optional_int_field(table, row_idx, "device_name_id"),
        meas_type_code=_take_optional_int_field(table, row_idx, "meas_type_code"),
        device_pos=_take_optional_int_field(table, row_idx, "device_pos"),
        device_names=getattr(table, "device_names", None),
    )
    pref_reason = getattr(table, "prefilter_reason", None)
    if pref_reason is not None:
        pr_arr = np.asarray(pref_reason, dtype=object)
        if pr_arr.size == int(table.idx.size):
            setattr(out, "prefilter_reason", pr_arr[row_idx])
    norm_mask = getattr(table, "_normalized_row_mask", None)
    if norm_mask is not None:
        nm_arr = np.asarray(norm_mask, dtype=bool)
        if nm_arr.size == int(table.idx.size):
            setattr(out, "_normalized_row_mask", nm_arr[row_idx])
    return out


def measurement_table_for(
    measurements: Sequence[Measurement],
    table_builder: Optional[Callable[[Sequence[Measurement]], MeasurementTable]] = None,
) -> MeasurementTable:
    if table_builder is not None:
        return table_builder(measurements)
    return measurement_table_from_measurements(measurements)


def copy_measurement_view(measurements: Sequence[Measurement]) -> MeasurementList:
    table = getattr(measurements, "table", None)
    normalized = getattr(measurements, "normalized", False)
    if table is not None and len(table.idx) == len(measurements):
        return TableBackedMeasurementList(table, normalized=normalized)
    return MeasurementList(list(measurements), normalized=normalized)


def take_measurement_view(
    measurements: Sequence[Measurement],
    rows: Sequence[int],
    rows_by_device_type_code: Optional[Mapping[int, Sequence[int]]] = None,
) -> MeasurementList:
    table = measurement_table_for(measurements)
    row_array = np.asarray(rows, dtype=np.int64)
    if isinstance(measurements, MeasurementView):
        source = measurements.source
        source_rows = measurements.rows[row_array]
    else:
        source = measurements
        source_rows = row_array
    return MeasurementView(
        source,
        source_rows,
        measurement_table_take(table, row_array, rows_by_device_type_code=rows_by_device_type_code),
        normalized=getattr(measurements, "normalized", False),
    )


def rows_by_device_type_code(table: MeasurementTable) -> Dict[int, np.ndarray]:
    cached = getattr(table, "rows_by_device_type_code", None)
    if cached is not None:
        return cached
    codes = np.asarray(table.device_type_code, dtype=np.int16)
    result: Dict[int, np.ndarray] = {}
    for code in np.unique(codes):
        result[int(code)] = np.flatnonzero(codes == code)
    table.rows_by_device_type_code = result
    return result


def build_measurement_plan_table(
    measurements: Sequence[Measurement],
    *,
    device_pos_by_type_code: Mapping[int, Mapping[str, int]],
    meas_kind_by_type_code: Mapping[int, Mapping[str, int]],
    device_pos_by_type_code_id: Optional[Mapping[int, np.ndarray]] = None,
    meas_kind_code_by_type_code: Optional[Mapping[int, np.ndarray]] = None,
    require_index_arrays: bool = False,
    table_builder: Optional[Callable[[Sequence[Measurement]], MeasurementTable]] = None,
) -> MeasurementPlanTable:
    table = measurement_table_for(measurements, table_builder)
    try:
        measurements.table = table
    except AttributeError:
        pass
    row = np.arange(len(table.idx), dtype=np.int64)
    device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
    meas_kind = _cached_measurement_kind(
        table,
        meas_kind_by_type_code,
        meas_kind_code_by_type_code=meas_kind_code_by_type_code,
        require_index_arrays=require_index_arrays,
    )
    device_pos = _cached_measurement_device_pos(
        table,
        device_pos_by_type_code,
        device_pos_by_type_code_id=device_pos_by_type_code_id,
        require_index_arrays=require_index_arrays,
    )

    return MeasurementPlanTable(
        table=table,
        row=row,
        device_type_code=device_type_code,
        meas_kind=meas_kind,
        device_pos=device_pos,
        handled=(meas_kind >= 0) & (device_pos >= 0),
    )


def _mapping_identity_key(mapping: Mapping[int, Mapping[str, int]]) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted((int(code), id(values)) for code, values in mapping.items()))


def _mapping_value_refs(mapping: Optional[Mapping[int, object]]) -> Tuple[Tuple[int, object], ...]:
    if not mapping:
        return ()
    return tuple(sorted(((int(code), values) for code, values in mapping.items()), key=lambda kv: kv[0]))


def _refs_identity_match(
    cached_refs: Tuple[Tuple[int, object], ...],
    cur_refs: Tuple[Tuple[int, object], ...],
) -> bool:
    if len(cached_refs) != len(cur_refs):
        return False
    return all(a[0] == b[0] and a[1] is b[1] for a, b in zip(cached_refs, cur_refs))


def _cached_measurement_device_pos(
    table: MeasurementTable,
    device_pos_by_type_code: Mapping[int, Mapping[str, int]],
    *,
    device_pos_by_type_code_id: Optional[Mapping[int, np.ndarray]] = None,
    require_index_arrays: bool = False,
) -> np.ndarray:
    id_key = (
        ()
        if device_pos_by_type_code_id is None
        else tuple(sorted((int(code), id(values)) for code, values in device_pos_by_type_code_id.items()))
    )
    key = (_mapping_identity_key(device_pos_by_type_code), id_key, bool(require_index_arrays))
    map_refs = _mapping_value_refs(device_pos_by_type_code)
    id_refs = _mapping_value_refs(device_pos_by_type_code_id)
    precomputed = getattr(table, "device_pos", None)
    if precomputed is not None:
        precomputed = np.asarray(precomputed, dtype=np.int64)
        if precomputed.size == table.idx.size:
            return precomputed
    cache = getattr(table, "_device_pos_plan_cache", None)
    if cache is not None:
        entry = cache.get(key)
        if (
            isinstance(entry, tuple)
            and len(entry) == 3
            and entry[0].size == table.idx.size
            and _refs_identity_match(entry[1], map_refs)
            and _refs_identity_match(entry[2], id_refs)
        ):
            return entry[0]
    device_pos = np.empty(table.idx.size, dtype=np.int64)
    device_pos.fill(-1)
    device_name_id = getattr(table, "device_name_id", None)
    if device_name_id is not None:
        device_name_id = np.asarray(device_name_id, dtype=np.int64)
        if device_name_id.size != table.idx.size:
            device_name_id = None
    if require_index_arrays:
        if device_name_id is None or not device_pos_by_type_code_id:
            warnings.warn(
                "Measurement device position lookup requires device_name_id and indexed device maps; "
                "string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            for code_int, code_rows in rows_by_device_type_code(table).items():
                rows = np.asarray(code_rows, dtype=np.int64)
                if rows.size == 0:
                    continue
                lookup = device_pos_by_type_code_id.get(int(code_int))
                if lookup is None or lookup.size == 0:
                    continue
                ids = device_name_id[rows]
                values = np.empty(rows.size, dtype=np.int64)
                values.fill(-1)
                in_range = (ids >= 0) & (ids < lookup.size)
                if np.any(in_range):
                    values[in_range] = lookup[ids[in_range].astype(np.intp, copy=False)]
                device_pos[rows] = values
        if cache is None:
            cache = {}
            setattr(table, "_device_pos_plan_cache", cache)
        if len(cache) > 16:
            cache.clear()
        cache[key] = (device_pos, map_refs, id_refs)
        return device_pos
    for code_int, code_rows in rows_by_device_type_code(table).items():
        rows = np.asarray(code_rows, dtype=np.int64)
        if rows.size == 0:
            continue
        pos_map = device_pos_by_type_code.get(code_int)
        if pos_map:
            # `np.fromiter` with a generator was the dominant cost here for
            # large measurement files. `tolist()` + list comprehension +
            # `np.array(..., dtype=...)` is markedly faster because it avoids
            # per-element Python <-> numpy boxing.
            names = table.device_name[rows].tolist()
            pos_get = pos_map.get
            device_pos[rows] = np.array(
                [pos_get(name, -1) for name in names],
                dtype=np.int64,
            )
    if cache is None:
        cache = {}
        setattr(table, "_device_pos_plan_cache", cache)
    if len(cache) > 16:
        cache.clear()
    cache[key] = (device_pos, map_refs, id_refs)
    return device_pos


def _cached_measurement_kind(
    table: MeasurementTable,
    meas_kind_by_type_code: Mapping[int, Mapping[str, int]],
    *,
    meas_kind_code_by_type_code: Optional[Mapping[int, np.ndarray]] = None,
    require_index_arrays: bool = False,
) -> np.ndarray:
    code_key = (
        ()
        if meas_kind_code_by_type_code is None
        else tuple(sorted((int(code), id(values)) for code, values in meas_kind_code_by_type_code.items()))
    )
    key = (_mapping_identity_key(meas_kind_by_type_code), code_key, bool(require_index_arrays))
    map_refs = _mapping_value_refs(meas_kind_by_type_code)
    code_refs = _mapping_value_refs(meas_kind_code_by_type_code)
    cache = getattr(table, "_meas_kind_plan_cache", None)
    if cache is not None:
        entry = cache.get(key)
        if (
            isinstance(entry, tuple)
            and len(entry) == 3
            and entry[0].size == table.idx.size
            and _refs_identity_match(entry[1], map_refs)
            and _refs_identity_match(entry[2], code_refs)
        ):
            return entry[0]
    meas_kind = np.empty(table.idx.size, dtype=np.int16)
    meas_kind.fill(-1)
    meas_type_code = getattr(table, "meas_type_code", None)
    if meas_type_code is not None:
        meas_type_code = np.asarray(meas_type_code, dtype=np.int16)
        if meas_type_code.size != table.idx.size:
            meas_type_code = None
    if require_index_arrays:
        if meas_type_code is None or not meas_kind_code_by_type_code:
            warnings.warn(
                "Measurement kind lookup requires meas_type_code and indexed kind maps; string fallback is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            for code_int, code_rows in rows_by_device_type_code(table).items():
                rows = np.asarray(code_rows, dtype=np.int64)
                if rows.size == 0:
                    continue
                lookup = meas_kind_code_by_type_code.get(int(code_int))
                if lookup is None or lookup.size == 0:
                    continue
                codes = meas_type_code[rows].astype(np.int64, copy=False)
                values = np.empty(rows.size, dtype=np.int16)
                values.fill(-1)
                in_range = (codes >= 0) & (codes < lookup.size)
                if np.any(in_range):
                    values[in_range] = lookup[codes[in_range].astype(np.intp, copy=False)]
                meas_kind[rows] = values
        if cache is None:
            cache = {}
            setattr(table, "_meas_kind_plan_cache", cache)
        if len(cache) > 16:
            cache.clear()
        cache[key] = (meas_kind, map_refs, code_refs)
        return meas_kind
    for code_int, code_rows in rows_by_device_type_code(table).items():
        rows = np.asarray(code_rows, dtype=np.int64)
        if rows.size == 0:
            continue
        kind_map = meas_kind_by_type_code.get(code_int)
        if kind_map:
            names = table.meas_type[rows].tolist()
            kind_get = kind_map.get
            meas_kind[rows] = np.array(
                [kind_get(name, -1) for name in names],
                dtype=np.int16,
            )
    if cache is None:
        cache = {}
        setattr(table, "_meas_kind_plan_cache", cache)
    if len(cache) > 16:
        cache.clear()
    cache[key] = (meas_kind, map_refs, code_refs)
    return meas_kind


def build_active_measurement_view(
    measurements: Sequence[Measurement],
    table_builder: Optional[Callable[[Sequence[Measurement]], MeasurementTable]] = None,
    *,
    materialize_measurements: bool = True,
) -> ActiveMeasurementView:
    table = measurement_table_for(measurements, table_builder)
    try:
        measurements.table = table
    except AttributeError:
        pass
    w_arr = np.asarray(table.weight, dtype=np.float64)
    active_mask = np.asarray(table.valid, dtype=bool) & np.isfinite(w_arr) & (w_arr > 0.0)
    all_active = bool(active_mask.size == len(measurements) and np.all(active_mask))
    if all_active:
        source_rows = np.arange(active_mask.size, dtype=np.int64)
        active_table = table
        if not materialize_measurements:
            active_measurements = MeasurementTableView(
                active_table,
                normalized=getattr(measurements, "normalized", False),
            )
        elif isinstance(measurements, MeasurementList):
            active_measurements = measurements
            active_measurements.table = active_table
        else:
            source_table = getattr(measurements, "table", None)
            if source_table is not None and len(source_table.idx) == len(measurements):
                active_measurements = TableBackedMeasurementList(
                    active_table,
                    normalized=getattr(measurements, "normalized", False),
                )
            else:
                active_measurements = MeasurementList(
                    list(measurements),
                    active_table,
                    normalized=getattr(measurements, "normalized", False),
                )
    else:
        source_rows = np.flatnonzero(active_mask)
        if materialize_measurements:
            active_measurements = take_measurement_view(measurements, source_rows)
            active_table = active_measurements.table
        else:
            rows_by_code = _slice_cached_rows_by_device_type_code(
                getattr(table, "rows_by_device_type_code", None),
                source_rows,
            )
            active_table = measurement_table_take(table, source_rows, rows_by_device_type_code=rows_by_code)
            active_measurements = MeasurementTableView(
                active_table,
                normalized=getattr(measurements, "normalized", False),
            )
    return ActiveMeasurementView(
        source_table=table,
        measurements=active_measurements,
        table=active_table,
        source_rows=np.asarray(source_rows, dtype=np.int64),
        z=np.asarray(active_table.value, dtype=np.float64),
        weight=np.asarray(active_table.weight, dtype=np.float64),
        angle_mask=np.asarray(active_table.angle_mask, dtype=bool),
        all_active=all_active,
        rows_by_device_type_code=rows_by_device_type_code(active_table),
    )


def append_active_measurement_view(
    view: ActiveMeasurementView,
    additions: Sequence[Measurement],
    *,
    source_row_start: Optional[int] = None,
    base_source_rows: Optional[Sequence[int]] = None,
    table_builder: Optional[Callable[[Sequence[Measurement]], MeasurementTable]] = None,
    materialize_measurements: bool = True,
) -> ActiveMeasurementView:
    if not additions:
        return view
    additions_table = measurement_table_for(additions, table_builder)
    try:
        additions.table = additions_table
    except AttributeError:
        pass
    source_start = int(len(view.source_table.idx) if source_row_start is None else source_row_start)
    head_source_rows = (
        np.asarray(base_source_rows, dtype=np.int64)
        if (base_source_rows is not None and np.asarray(base_source_rows).size == int(view.table.idx.size))
        else np.asarray(view.source_rows, dtype=np.int64)
    )
    w_add = np.asarray(additions_table.weight, dtype=np.float64)
    active_mask = np.asarray(additions_table.valid, dtype=bool) & np.isfinite(w_add) & (w_add > 0.0)
    active_rows_in_additions = np.flatnonzero(active_mask)
    source_table = concat_measurement_tables(view.source_table, additions_table)
    if active_rows_in_additions.size == 0:
        if materialize_measurements:
            measurements = TableBackedMeasurementList(
                view.table,
                normalized=getattr(view.measurements, "normalized", False),
            )
        else:
            measurements = MeasurementTableView(
                view.table,
                normalized=getattr(view.measurements, "normalized", False),
            )
        return ActiveMeasurementView(
            source_table=source_table,
            measurements=measurements,
            table=view.table,
            source_rows=head_source_rows,
            z=view.z,
            weight=view.weight,
            angle_mask=view.angle_mask,
            all_active=False,
            rows_by_device_type_code=view.rows_by_device_type_code,
        )
    active_additions_table = measurement_table_take(additions_table, active_rows_in_additions)
    active_table = concat_measurement_tables(view.table, active_additions_table)
    if materialize_measurements:
        measurements = TableBackedMeasurementList(
            active_table,
            normalized=getattr(view.measurements, "normalized", False),
        )
    else:
        measurements = MeasurementTableView(
            active_table,
            normalized=getattr(view.measurements, "normalized", False),
        )
    source_rows = np.concatenate((head_source_rows, source_start + active_rows_in_additions.astype(np.int64, copy=False)))
    total_source_count = max(int(source_table.idx.size), source_start + int(additions_table.idx.size))
    return ActiveMeasurementView(
        source_table=source_table,
        measurements=measurements,
        table=active_table,
        source_rows=source_rows.astype(np.int64, copy=False),
        z=np.asarray(active_table.value, dtype=np.float64),
        weight=np.asarray(active_table.weight, dtype=np.float64),
        angle_mask=np.asarray(active_table.angle_mask, dtype=bool),
        all_active=bool(
            source_rows.size == total_source_count
            and np.array_equal(source_rows, np.arange(source_rows.size, dtype=np.int64))
        ),
        rows_by_device_type_code=rows_by_device_type_code(active_table),
    )


def partition_measurements_by_code(
    measurements: Sequence[Measurement],
    side_by_device_type_code: Mapping[int, str],
    *,
    side_by_device_type: Optional[Mapping[str, str]] = None,
    table_builder: Optional[Callable[[Sequence[Measurement]], MeasurementTable]] = None,
    rows_by_device_type_code: Optional[Mapping[int, Sequence[int]]] = None,
    as_view: bool = False,
    sides: Tuple[str, ...],
) -> MeasurementPartitions:
    table = measurement_table_for(measurements, table_builder)
    try:
        measurements.table = table
    except AttributeError:
        pass
    row_chunks: Dict[str, list] = {side: [] for side in sides}
    code_row_chunks: Dict[str, Dict[int, list]] = {side: {} for side in sides}
    fallback = side_by_device_type or {}
    code_rows = (
        rows_by_device_type_code
        if rows_by_device_type_code is not None
        else globals()["rows_by_device_type_code"](table)
    )
    for code, code_row_values in code_rows.items():
        code_row_array = np.asarray(code_row_values, dtype=np.int64)
        if code_row_array.size == 0:
            continue
        side = side_by_device_type_code.get(int(code))
        if side in row_chunks:
            row_chunks[side].append(code_row_array)
            code_row_chunks[side].setdefault(int(code), []).append(code_row_array)
            continue
        if not fallback or int(table.device_type.size) != int(table.idx.size):
            continue
        device_types = np.asarray(table.device_type, dtype=object)[code_row_array]
        for device_type in np.unique(device_types):
            fallback_side = fallback.get(str(device_type))
            if fallback_side in row_chunks:
                fallback_rows = code_row_array[device_types == device_type]
                row_chunks[fallback_side].append(fallback_rows)
                code_row_chunks[fallback_side].setdefault(int(code), []).append(fallback_rows)
    normalized = getattr(measurements, "normalized", False)
    measurement_views: Dict[str, MeasurementList] = {}
    row_arrays: Dict[str, np.ndarray] = {}
    for side in sides:
        if row_chunks[side]:
            row_array = np.concatenate(row_chunks[side]).astype(np.int64, copy=False)
            row_array.sort()
        else:
            row_array = np.array([], dtype=np.int64)
        row_arrays[side] = row_array
        local_rows_by_code: Dict[int, np.ndarray] = {}
        row_to_pos = None
        if row_array.size:
            max_row = int(row_array[-1])
            if max_row <= 10_000_000:
                row_to_pos = np.full(max_row + 1, -1, dtype=np.int64)
                row_to_pos[row_array.astype(np.intp, copy=False)] = np.arange(row_array.size, dtype=np.int64)
        if row_array.size:
            for code, chunks in code_row_chunks[side].items():
                if not chunks:
                    continue
                source_rows = (
                    np.concatenate(chunks).astype(np.int64, copy=False)
                    if len(chunks) > 1
                    else np.asarray(chunks[0], dtype=np.int64)
                )
                if source_rows.size == 0:
                    continue
                if row_to_pos is not None:
                    source_rows = source_rows[(source_rows >= 0) & (source_rows < row_to_pos.size)]
                    if source_rows.size == 0:
                        continue
                    local_pos = row_to_pos[source_rows.astype(np.intp, copy=False)]
                    local_pos = local_pos[local_pos >= 0].astype(np.int64, copy=False)
                else:
                    local_pos = np.searchsorted(row_array, source_rows)
                    in_range = local_pos < row_array.size
                    valid = np.zeros(local_pos.shape, dtype=bool)
                    if np.any(in_range):
                        valid[in_range] = row_array[local_pos[in_range]] == source_rows[in_range]
                    local_pos = local_pos[valid].astype(np.int64, copy=False)
                if local_pos.size:
                    local_pos.sort()
                    local_rows_by_code[int(code)] = local_pos
        if as_view:
            measurement_views[side] = take_measurement_view(
                measurements,
                row_array,
                rows_by_device_type_code=local_rows_by_code,
            )
        else:
            measurement_views[side] = TableBackedMeasurementList(
                measurement_table_take(table, row_array, rows_by_device_type_code=local_rows_by_code),
                normalized=normalized,
            )
    return MeasurementPartitions(measurements=measurement_views, rows=row_arrays)


def extend_measurement_partitions(
    partitions: MeasurementPartitions,
    additions: Sequence[Measurement],
    side_by_device_type_code: Mapping[int, str],
    *,
    row_offset: Optional[int] = None,
    side_by_device_type: Optional[Mapping[str, str]] = None,
    table_builder: Optional[Callable[[Sequence[Measurement]], MeasurementTable]] = None,
    sides: Tuple[str, ...],
) -> MeasurementPartitions:
    if not additions:
        return partitions
    additions_table = measurement_table_for(additions, table_builder)
    try:
        additions.table = additions_table
    except AttributeError:
        pass
    rows: Dict[str, list] = {side: list(np.asarray(partitions.rows[side], dtype=np.int64).tolist()) for side in sides}
    if row_offset is None:
        existing_sizes = [max(row_values) + 1 for row_values in rows.values() if row_values]
        offset = int(max(existing_sizes) if existing_sizes else 0)
    else:
        offset = int(row_offset)
    fallback = side_by_device_type or {}
    side_local_rows: Dict[str, list] = {side: [] for side in sides}
    for local_row, code in enumerate(np.asarray(additions_table.device_type_code, dtype=np.int16)):
        side = side_by_device_type_code.get(int(code))
        if side is None and fallback and int(additions_table.device_type.size) > local_row:
            side = fallback.get(str(additions_table.device_type[local_row]))
        if side in rows:
            rows[side].append(offset + local_row)
            side_local_rows[side].append(local_row)
    normalized = getattr(additions, "normalized", False)
    measurement_views: Dict[str, MeasurementList] = {}
    row_arrays: Dict[str, np.ndarray] = {}
    for side in sides:
        row_arrays[side] = np.asarray(rows[side], dtype=np.int64)
        current = partitions.measurements[side]
        if side_local_rows[side]:
            addition_table = measurement_table_take(additions_table, side_local_rows[side])
            measurement_views[side] = TableBackedMeasurementList(
                concat_measurement_tables(current.table, addition_table),
                normalized=getattr(current, "normalized", normalized),
            )
        else:
            measurement_views[side] = TableBackedMeasurementList(
                current.table,
                normalized=getattr(current, "normalized", normalized),
            )
    return MeasurementPartitions(measurements=measurement_views, rows=row_arrays)
