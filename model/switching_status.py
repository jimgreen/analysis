"""Shared switching-device boundary and result field handling."""

from collections.abc import Mapping

import numpy as np


_MISSING = (None, "", "-", "--")
_MISSING_TEXT = frozenset({"", "-", "--", "—", "none", "null", "nan", "n/a", "na"})


def _present(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in _MISSING_TEXT
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    return value not in _MISSING


def _value(source, name, default=None):
    if isinstance(source, Mapping):
        value = source.get(name, default)
    else:
        value = getattr(source, name, default)
    return value if _present(value) else default


def normalize_switching_device_fields(device, source=None) -> None:
    """Populate canonical setpoint/result fields while retaining legacy status."""
    source = device if source is None else source
    status = _value(source, "status", None)
    closed_status = _value(source, "closed_status", status)
    closed_status_set = _value(source, "closed_status_set", None)
    if closed_status_set is None:
        closed_status_set = _value(source, "status_set", None)
    if closed_status_set is None:
        closed_status_set = status if status is not None else closed_status
    if closed_status is None:
        closed_status = closed_status_set
    if status is None:
        status = closed_status

    def _to_status_int(val) -> int:
        if val is None or not _present(val):
            return 1
        fv = float(val)
        return 1 if not np.isfinite(fv) else int(fv)

    device.status = _to_status_int(status)
    device.closed_status_set = _to_status_int(closed_status_set)
    device.closed_status = _to_status_int(closed_status)


def switching_status_columns(table_rows, columns):
    """Return legacy, boundary, and result status vectors for one E table."""
    count = len(table_rows)
    legacy = np.ones(count, dtype=np.float64)

    def overlay(base, names):
        values = np.asarray(base, dtype=np.float64).copy()
        for name in reversed(tuple(names)):
            col = columns.get(name)
            if col is None:
                continue
            if hasattr(table_rows, "raw_column"):
                raw = np.asarray(table_rows.raw_column(col, None), dtype=object)
            else:
                raw = np.asarray(
                    [row[col] if col < len(row) else None for row in table_rows],
                    dtype=object,
                )
            present = np.asarray([_present(value) for value in raw], dtype=bool)
            if np.any(present):
                parsed = np.full(int(np.count_nonzero(present)), np.nan, dtype=np.float64)
                for p_i, raw_v in enumerate(raw[present].tolist()):
                    try:
                        fv = float(raw_v)
                        if np.isfinite(fv):
                            parsed[p_i] = fv
                    except (TypeError, ValueError):
                        pass
                fin_p = np.isfinite(parsed)
                if np.any(fin_p):
                    p_idx = np.flatnonzero(present)[fin_p]
                    values[p_idx] = parsed[fin_p]
        return values

    legacy = overlay(legacy, ("status",))
    closed_status = overlay(legacy, ("closed_status",))
    # 当未提供 closed_status_set/status_set 但提供了 closed_status=0 时，必须以 closed_status 为默认基准，
    # 避免 apply_lf_closed_status_boundaries 将断开开关静默强制合闸
    closed_status_set = overlay(closed_status, ("closed_status_set", "status_set"))
    return legacy, closed_status_set, closed_status


def ensure_switching_status_array(rows, columns):
    """Upgrade an older PPC switching table to the canonical column width."""
    array = np.asarray(rows, dtype=np.float64)
    if array.ndim != 2:
        array = np.zeros((0, max(columns.values()) + 1), dtype=np.float64)
    required_width = max(columns.values()) + 1
    original_width = array.shape[1]
    if original_width >= required_width:
        return array

    upgraded = np.zeros((array.shape[0], required_width), dtype=np.float64)
    upgraded[:, :original_width] = array
    legacy = (
        upgraded[:, columns["status"]]
        if columns["status"] < original_width
        else np.ones(array.shape[0], dtype=np.float64)
    )
    for field in ("closed_status_set", "closed_status"):
        if columns[field] >= original_width:
            upgraded[:, columns[field]] = legacy
    return upgraded


def apply_lf_closed_status_boundaries(ppc, columns, table_keys=("switch", "break")) -> None:
    """Project switching setpoints onto the LF topology and result boundary."""
    changed = False
    for key in table_keys:
        rows = ensure_switching_status_array(
            ppc.get(key, np.zeros((0, max(columns.values()) + 1), dtype=np.float64)),
            columns,
        ).copy()
        if rows.size:
            commanded = rows[:, columns["closed_status_set"]]
            if not np.array_equal(rows[:, columns["closed_status"]], commanded):
                changed = True
            rows[:, columns["closed_status"]] = commanded
        ppc[key] = rows
    if changed:
        ppc.pop("_topology_preverified", None)
        ppc.pop("_topology_input", None)


def finalize_lf_closed_status_results(rows, columns) -> np.ndarray:
    """Write the topology state used by LF to the canonical result column."""
    result = ensure_switching_status_array(rows, columns)
    return result
