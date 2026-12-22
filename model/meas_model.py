from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from model.meas_type import (
    AC_ANGLE_MEAS_TYPE_NAMES,
    DEVICE_TYPE_ACBreakConstraint,
    DEVICE_TYPE_ACPowerBalance,
    DEVICE_TYPE_ACSwitchConstraint,
    DEVICE_TYPE_ACZeroBranchConstraint,
    DEVICE_TYPE_CODES,
    DEVICE_TYPE_DCBreakConstraint,
    DEVICE_TYPE_DCPowerBalance,
    DEVICE_TYPE_DCSwitchConstraint,
    DEVICE_TYPE_DCZeroBranchConstraint,
    DEVICE_TYPE_NAMES,
    MEAS_TYPE_AC_ANGLE_IGNORED,
    MEAS_TYPE_CODES,
    MEAS_TYPE_FLOW_BALANCE,
    MEAS_TYPE_H_BALANCE,
    MEAS_TYPE_PIPE_LAW,
    MEAS_TYPE_REG_LAW,
    MEAS_TYPE_NAMES,
    MEAS_TYPE_P_AC,
    MEAS_TYPE_P_BALANCE,
    MEAS_TYPE_P_DC,
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_P_IN,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_P_LOSS_BALANCE,
    MEAS_TYPE_P_OUT,
    MEAS_TYPE_P_THIRD,
    lookup_device_type_code,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_Q_AC,
    MEAS_TYPE_Q_BALANCE,
    MEAS_TYPE_Q_FROM,
    MEAS_TYPE_Q_GEN,
    MEAS_TYPE_Q_LOAD,
    MEAS_TYPE_Q_THIRD,
    MEAS_TYPE_Q_TO,
    MEAS_TYPE_TR_BALANCE,
    MEAS_TYPE_TS_BALANCE,
    MEAS_TYPE_V,
    MEAS_TYPE_V_AC,
    MEAS_TYPE_V_DC,
    MEAS_TYPE_V_FROM,
    MEAS_TYPE_V_GEN,
    MEAS_TYPE_V_LOAD,
    MEAS_TYPE_V_THIRD,
    MEAS_TYPE_V_TO,
)

VOLTAGE_PSEUDO_MEAS_TYPE_CODES = (
    MEAS_TYPE_V,
    MEAS_TYPE_V_FROM,
    MEAS_TYPE_V_TO,
    MEAS_TYPE_V_THIRD,
    MEAS_TYPE_V_LOAD,
    MEAS_TYPE_V_GEN,
    MEAS_TYPE_V_DC,
    MEAS_TYPE_V_AC,
)
POWER_PSEUDO_MEAS_TYPE_CODES = (
    MEAS_TYPE_P_FROM,
    MEAS_TYPE_Q_FROM,
    MEAS_TYPE_P_TO,
    MEAS_TYPE_Q_TO,
    MEAS_TYPE_P_THIRD,
    MEAS_TYPE_Q_THIRD,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_Q_LOAD,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_Q_GEN,
    MEAS_TYPE_P_DC,
    MEAS_TYPE_P_AC,
    MEAS_TYPE_Q_AC,
    MEAS_TYPE_P_IN,
    MEAS_TYPE_P_OUT,
)
_VOLTAGE_PSEUDO_CODE_SET = frozenset(VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
_POWER_PSEUDO_CODE_SET = frozenset(POWER_PSEUDO_MEAS_TYPE_CODES)
_AC_ANGLE_MEAS_NAME_SET = frozenset(AC_ANGLE_MEAS_TYPE_NAMES)


def is_ac_angle_measurement_type(meas_type: object = None, meas_type_code: int = 0) -> bool:
    """判断是否为交流相角类量测（交流系统所有相角量测均不参与估计与伪量测生成）。"""
    if int(meas_type_code or 0) == MEAS_TYPE_AC_ANGLE_IGNORED:
        return True
    if meas_type is None:
        return False
    text = str(meas_type).strip().upper()
    return bool(text) and text in _AC_ANGLE_MEAS_NAME_SET

MEAS_STATUS_NORMAL = 0
MEAS_STATUS_INVALID = 1
MEAS_STATUS_PSEUDO = 2
MEAS_STATUS_REMOVED = 3
MEAS_STATUS_INACTIVE = frozenset((MEAS_STATUS_INVALID, MEAS_STATUS_REMOVED))
MEAS_STATUS_BY_NAME = {
    "NORMAL": MEAS_STATUS_NORMAL,
    "REAL": MEAS_STATUS_NORMAL,
    "VALID": MEAS_STATUS_NORMAL,
    "INVALID": MEAS_STATUS_INVALID,
    "DISABLED": MEAS_STATUS_INVALID,
    "PSEUDO": MEAS_STATUS_PSEUDO,
    "BAD": MEAS_STATUS_REMOVED,
    "REMOVED": MEAS_STATUS_REMOVED,
}

def measurement_status_from_valid(valid: bool) -> int:
    return MEAS_STATUS_NORMAL if bool(valid) else MEAS_STATUS_INVALID


def normalize_measurement_status(status=None, *, valid: bool = True) -> int:
    if status is None:
        return measurement_status_from_valid(valid)
    if isinstance(status, str):
        text = status.strip().upper()
        if not text:
            return measurement_status_from_valid(valid)
        if text in MEAS_STATUS_BY_NAME:
            return MEAS_STATUS_BY_NAME[text]
        return int(text)
    return int(status)


def measurement_status_is_active(status: int) -> bool:
    """判断运行期量测状态是否允许参与估计（仅正常量测与内部伪量测有效，其余非 0 状态一律失效）。"""
    code = int(status)
    return code == MEAS_STATUS_NORMAL or code == MEAS_STATUS_PSEUDO


def measurement_raw_status_is_normal(status: int) -> bool:
    """判断外部原始量测状态是否正常（严格要求 status == 0）。"""
    return int(status) == MEAS_STATUS_NORMAL


def is_pseudo_measurement(measurement) -> bool:
    status = getattr(measurement, "status", measurement_status_from_valid(getattr(measurement, "valid", True)))
    return int(status) == MEAS_STATUS_PSEUDO


def mark_measurement_invalid(measurement) -> None:
    measurement.valid = False
    measurement.status = MEAS_STATUS_INVALID


def mark_measurement_pseudo(measurement) -> None:
    measurement.valid = True
    measurement.status = MEAS_STATUS_PSEUDO


@dataclass(init=False, slots=True)
class Measurement:
    idx: int
    name: str
    device_type: str
    device_name: str
    meas_type: str
    weight: float
    valid: bool
    value: float
    status: int
    device_type_code: int
    meas_type_code: int
    device_pos: int

    def __init__(
        self,
        idx: int,
        name: str,
        device_type: str,
        device_name: str,
        meas_type: str,
        weight: float,
        valid: bool,
        value: float,
        status=None,
        *,
        device_type_code: int = 0,
        meas_type_code: int = 0,
        device_pos: int = -1,
    ) -> None:
        self.idx = idx
        self.name = name
        self.device_type = device_type
        self.device_name = device_name
        self.meas_type = meas_type
        self.weight = weight
        self.valid = bool(valid)
        self.value = value
        # 当调用方显式传入 valid=False 时，状态不得为任何活跃状态（含 NORMAL 与 PSEUDO），防止 valid/status 自相矛盾
        if (not self.valid) and (
            status is None or measurement_status_is_active(normalize_measurement_status(status, valid=True))
        ):
            self.status = MEAS_STATUS_INVALID
        else:
            self.status = normalize_measurement_status(status, valid=self.valid)
        self.device_type_code = int(device_type_code)
        self.meas_type_code = int(meas_type_code)
        self.device_pos = int(device_pos)
        if not measurement_status_is_active(self.status):
            self.valid = False

    @property
    def device(self) -> str:
        return f"{self.device_type}:{self.device_name}"

    @classmethod
    def read_from_file(cls, file_name: Path, scale_context=None):
        if scale_context is not None:
            raise ValueError("scale_context normalization is handled by the SE estimator load path")
        from model.meas_array_model import build_meas_ppc_from_e_file, copy_meas_ppc, measurement_list_from_meas_ppc

        return measurement_list_from_meas_ppc(copy_meas_ppc(build_meas_ppc_from_e_file(file_name)))


@dataclass
class MeasurementTable:
    idx: np.ndarray
    name: np.ndarray
    device_type: np.ndarray
    device_name: np.ndarray
    meas_type: np.ndarray
    weight: np.ndarray
    valid: np.ndarray
    value: np.ndarray
    device_type_code: np.ndarray
    angle_mask: np.ndarray
    status_code: Optional[np.ndarray] = None
    rows_by_device_type_code: Optional[Dict[int, np.ndarray]] = None
    device_name_id: Optional[np.ndarray] = None
    meas_type_code: Optional[np.ndarray] = None
    device_pos: Optional[np.ndarray] = None
    # Compact parser-owned device-name dictionary.  Array-only tables omit
    # per-row object/string columns but can still materialize a row without
    # rereading the measurement file.
    device_names: Optional[np.ndarray] = None
    prefilter_reason: Optional[np.ndarray] = None


class MeasurementList(list):
    __slots__ = ("table", "normalized")

    def __init__(self, measurements=(), table: Optional[MeasurementTable] = None, normalized: bool = False):
        super().__init__(measurements)
        self.table = table
        self.normalized = bool(normalized)


class MeasurementTableView:
    """Array-only measurement handle backed solely by a MeasurementTable."""

    __slots__ = ("table", "normalized")

    def __init__(self, table: MeasurementTable, normalized: bool = False):
        self.table = table
        self.normalized = bool(normalized)

    def __len__(self) -> int:
        table = self.table
        return 0 if table is None else int(table.idx.size)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self):
        raise RuntimeError("MeasurementTableView is array-only; Measurement object iteration is disabled")

    def __getitem__(self, _index):
        raise RuntimeError("MeasurementTableView is array-only; Measurement object indexing is disabled")

    def append(self, _measurement) -> None:
        raise RuntimeError("MeasurementTableView is array-only; Measurement object append is disabled")


def measurement_from_table_row(table: MeasurementTable, row: int) -> Measurement:
    pos = int(row)
    status_code = measurement_table_status_code(table)
    name = str(table.name[pos]) if int(table.name.size) > pos else f"m{int(table.idx[pos])}"
    if int(table.device_type.size) > pos:
        device_type = str(table.device_type[pos])
    else:
        device_type = DEVICE_TYPE_NAMES.get(int(table.device_type_code[pos]), "")
    if int(table.device_name.size) > pos:
        device_name = str(table.device_name[pos])
    else:
        device_name_id = getattr(table, "device_name_id", None)
        device_names = getattr(table, "device_names", None)
        if (
            device_name_id is not None
            and device_names is not None
            and int(np.asarray(device_name_id).size) > pos
            and 0 <= int(device_name_id[pos]) < int(np.asarray(device_names).size)
        ):
            device_name = str(np.asarray(device_names, dtype=object)[int(device_name_id[pos])])
        else:
            device_pos = getattr(table, "device_pos", None)
            device_name = (
                f"pos:{int(device_pos[pos])}"
                if device_pos is not None and int(np.asarray(device_pos).size) > pos and int(device_pos[pos]) >= 0
                else ""
            )
    if int(table.meas_type.size) > pos:
        meas_type = str(table.meas_type[pos])
    else:
        meas_type_code = getattr(table, "meas_type_code", None)
        meas_type = (
            MEAS_TYPE_NAMES.get(int(meas_type_code[pos]), "")
            if meas_type_code is not None and int(np.asarray(meas_type_code).size) > pos
            else ""
        )
    measurement = Measurement.__new__(Measurement)
    measurement.idx = int(table.idx[pos])
    measurement.name = name
    measurement.device_type = device_type
    measurement.device_name = device_name
    measurement.meas_type = meas_type
    measurement.weight = float(table.weight[pos])
    measurement.valid = bool(table.valid[pos])
    measurement.value = float(table.value[pos])
    measurement.status = int(status_code[pos])
    measurement.device_type_code = int(table.device_type_code[pos])
    meas_type_code = getattr(table, "meas_type_code", None)
    measurement.meas_type_code = (
        int(meas_type_code[pos])
        if meas_type_code is not None and int(np.asarray(meas_type_code).size) > pos
        else 0
    )
    device_pos = getattr(table, "device_pos", None)
    measurement.device_pos = (
        int(device_pos[pos])
        if device_pos is not None and int(np.asarray(device_pos).size) > pos
        else -1
    )
    return measurement


def populate_bad_data_device_names(items, device_names_fn) -> None:
    """按需将极速数组模式下生成的 'pos:k' 占位设备名称回填为模型真实设备名称。"""
    if not items or device_names_fn is None:
        return
    needed_codes = set()
    pending = []
    for item in items:
        meas = getattr(item, "measurement", item)
        dn = str(getattr(meas, "device_name", "") or "")
        dpos = int(getattr(meas, "device_pos", -1))
        dtc = int(getattr(meas, "device_type_code", 0))
        if (not dn or dn.startswith("pos:")) and dpos >= 0 and dtc > 0:
            needed_codes.add(dtc)
            pending.append((meas, dtc, dpos))
    if not pending:
        return
    try:
        names_by_code = device_names_fn(needed_codes)
    except Exception as exc:
        import warnings as _warnings
        _warnings.warn(f"populate_bad_data_device_names 回调异常: {type(exc).__name__}: {exc}", RuntimeWarning, stacklevel=2)
        return
    if not names_by_code:
        return
    for meas, dtc, dpos in pending:
        arr = names_by_code.get(dtc)
        if arr is not None and 0 <= dpos < len(arr):
            real_name = str(arr[dpos])
            if real_name:
                meas.device_name = real_name


class TableBackedMeasurementList(MeasurementList):
    """Measurement sequence backed by MeasurementTable, with lazy row objects."""

    __slots__ = ("_table_prefix_size",)

    def __init__(self, table: MeasurementTable, normalized: bool = False):
        list.__init__(self)
        self.table = table
        self.normalized = bool(normalized)
        self._table_prefix_size = int(table.idx.size)

    def _table_size(self) -> int:
        table = self.table
        return 0 if table is None else int(table.idx.size)

    def _incorporated_tail_size(self) -> int:
        return max(0, min(list.__len__(self), self._table_size() - self._table_prefix_size))

    def __len__(self) -> int:
        incorporated = self._incorporated_tail_size()
        return self._table_size() + list.__len__(self) - incorporated

    def __iter__(self):
        table = self.table
        table_size = self._table_size()
        for row in range(table_size):
            yield measurement_from_table_row(table, row)
        incorporated = self._incorporated_tail_size()
        for pos in range(incorporated, list.__len__(self)):
            yield list.__getitem__(self, pos)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[pos] for pos in range(start, stop, step)]
        pos = int(index)
        size = len(self)
        if pos < 0:
            pos += size
        if pos < 0 or pos >= size:
            raise IndexError("measurement index out of range")
        table_size = self._table_size()
        if pos < table_size:
            return measurement_from_table_row(self.table, pos)
        incorporated = self._incorporated_tail_size()
        return list.__getitem__(self, incorporated + pos - table_size)

    def __reversed__(self):
        for pos in range(len(self) - 1, -1, -1):
            yield self[pos]

    def __contains__(self, item) -> bool:
        return any(measurement is item or measurement == item for measurement in self)

    def index(self, item, start=0, stop=None) -> int:
        size = len(self)
        s = int(start)
        if s < 0:
            s = max(0, size + s)
        else:
            s = min(size, s)
        if stop is None:
            e = size
        else:
            e = int(stop)
            if e < 0:
                e = max(0, size + e)
            else:
                e = min(size, e)
        for pos in range(s, e):
            measurement = self[pos]
            if measurement is item or measurement == item:
                return pos
        raise ValueError(f"{item!r} is not in measurement table")

    def _materialize_to_list(self) -> None:
        """遇到破坏性写操作（clear/pop/remove/insert/__setitem__/__delitem__）时物化全量元素并失效旧表，防止尾指针错位与新元素消失。"""
        items = list(self)
        list.clear(self)
        list.extend(self, items)
        self.table = None
        self._table_prefix_size = 0

    def clear(self) -> None:
        list.clear(self)
        self.table = None
        self._table_prefix_size = 0

    def pop(self, index: int = -1):
        self._materialize_to_list()
        return list.pop(self, index)

    def remove(self, value) -> None:
        self._materialize_to_list()
        list.remove(self, value)

    def insert(self, index: int, value) -> None:
        self._materialize_to_list()
        list.insert(self, index, value)

    def __setitem__(self, index, value) -> None:
        self._materialize_to_list()
        list.__setitem__(self, index, value)

    def __delitem__(self, index) -> None:
        self._materialize_to_list()
        list.__delitem__(self, index)

    def _sync_incorporated_tail_for(self, incoming_items) -> None:
        """区分内部‘先扩表再 extend 同步’与外部独立扩表后的纯新增 append，兼顾去重与防吞没。"""
        table = self.table
        table_size = self._table_size()
        if table is None or table_size <= self._table_prefix_size:
            return
        cur_list_len = list.__len__(self)
        next_slot = self._table_prefix_size + cur_list_len
        if next_slot < table_size and incoming_items:
            first_item = incoming_items[0]
            first_idx = getattr(first_item, "idx", None)
            if first_idx is not None and int(table.idx[next_slot]) == int(first_idx):
                # 严禁仅凭 idx 去重：必须校验量测类型/设备标识或数值同样匹配才认定已先写入底层表
                same_item = True
                tbl_mtc = getattr(table, "meas_type_code", None)
                item_mtc = getattr(first_item, "meas_type_code", 0)
                if tbl_mtc is not None and next_slot < int(np.asarray(tbl_mtc).size) and item_mtc:
                    if int(tbl_mtc[next_slot]) != int(item_mtc):
                        same_item = False
                tbl_mt = getattr(table, "meas_type", None)
                item_mt = getattr(first_item, "meas_type", None)
                if same_item and tbl_mt is not None and next_slot < int(np.asarray(tbl_mt).size) and item_mt:
                    if str(tbl_mt[next_slot]).strip().upper() != str(item_mt).strip().upper():
                        same_item = False
                tbl_dt = getattr(table, "device_type", None)
                item_dt = getattr(first_item, "device_type", None)
                if same_item and tbl_dt is not None and next_slot < int(np.asarray(tbl_dt).size) and item_dt:
                    if str(tbl_dt[next_slot]).strip() != str(item_dt).strip():
                        same_item = False
                tbl_nm = getattr(table, "name", None)
                item_nm = getattr(first_item, "name", None)
                if same_item and tbl_nm is not None and next_slot < int(np.asarray(tbl_nm).size) and item_nm:
                    if str(tbl_nm[next_slot]).strip() != str(item_nm).strip():
                        same_item = False
                if same_item:
                    # 该批次元素已先写入底层 table[next_slot:]，保留原 _table_prefix_size 以便去重
                    return
        incorporated = min(cur_list_len, table_size - self._table_prefix_size)
        if incorporated > 0:
            list.__delitem__(self, slice(None, incorporated))
        self._table_prefix_size = table_size

    def append(self, item) -> None:
        self._sync_incorporated_tail_for((item,))
        list.append(self, item)

    def extend(self, iterable) -> None:
        items = list(iterable)
        if not items:
            return
        self._sync_incorporated_tail_for(items)
        list.extend(self, items)

    def copy(self) -> list:
        return list(self)

    def __eq__(self, other) -> bool:
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) == other_list

    def __ne__(self, other) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else (not eq)

    def __lt__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) < other_list

    def __le__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) <= other_list

    def __gt__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) > other_list

    def __ge__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) >= other_list

    def __add__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) + other_list

    def __radd__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return other_list + list(self)

    def __iadd__(self, other):
        self.extend(other)
        return self

    def __mul__(self, n: int):
        return list(self) * n

    def __rmul__(self, n: int):
        return n * list(self)

    def __imul__(self, n: int):
        self._materialize_to_list()
        return list.__imul__(self, n)

    def count(self, item) -> int:
        return sum(1 for measurement in self if measurement is item or measurement == item)

    def sort(self, *, key=None, reverse: bool = False) -> None:
        self._materialize_to_list()
        list.sort(self, key=key, reverse=reverse)

    def reverse(self) -> None:
        self._materialize_to_list()
        list.reverse(self)

    def __repr__(self) -> str:
        return repr(list(self))

    def __reduce_ex__(self, protocol):
        # 序列化为完整物化的 Measurement 列表，避免直接按空底层 list 存储导致表元素丢失
        return (list, (list(self),))


class MeasurementView(MeasurementList):
    """A table-backed row view over an existing measurement sequence."""

    __slots__ = ("source", "rows")

    def __init__(
        self,
        source: Sequence[Measurement],
        rows: Sequence[int],
        table: Optional[MeasurementTable] = None,
        normalized: bool = False,
    ):
        list.__init__(self)
        self.source = source
        self.rows = np.asarray(rows, dtype=np.int64)
        self.table = table
        self.normalized = bool(normalized)

    def __len__(self) -> int:
        return int(self.rows.size)

    def __iter__(self):
        source = self.source
        for row in self.rows:
            yield source[int(row)]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.source[int(row)] for row in self.rows[index]]
        pos = int(index)
        size = int(self.rows.size)
        if pos < 0:
            pos += size
        if pos < 0 or pos >= size:
            raise IndexError("measurement view index out of range")
        return self.source[int(self.rows[pos])]

    def __reversed__(self):
        source = self.source
        for row in self.rows[::-1]:
            yield source[int(row)]

    def __contains__(self, item) -> bool:
        return any(measurement is item or measurement == item for measurement in self)

    def index(self, item, start=0, stop=None) -> int:
        size = len(self)
        s = int(start)
        if s < 0:
            s = max(0, size + s)
        else:
            s = min(size, s)
        if stop is None:
            e = size
        else:
            e = int(stop)
            if e < 0:
                e = max(0, size + e)
            else:
                e = min(size, e)
        for pos in range(s, e):
            measurement = self[pos]
            if measurement is item or measurement == item:
                return pos
        raise ValueError(f"{item!r} is not in measurement view")

    def _readonly_error(self, *_args, **_kwargs):
        raise TypeError("MeasurementView is read-only; mutate the underlying sequence or convert to list")

    append = extend = insert = pop = remove = clear = __setitem__ = __delitem__ = __iadd__ = __imul__ = sort = reverse = _readonly_error

    def copy(self) -> list:
        return list(self)

    def __eq__(self, other) -> bool:
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) == other_list

    def __ne__(self, other) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else (not eq)

    def __lt__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) < other_list

    def __le__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) <= other_list

    def __gt__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) > other_list

    def __ge__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) >= other_list

    def __add__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return list(self) + other_list

    def __radd__(self, other):
        if not isinstance(other, list):
            return NotImplemented
        other_list = list(other) if isinstance(other, (TableBackedMeasurementList, MeasurementView)) else other
        return other_list + list(self)

    def __mul__(self, n: int):
        return list(self) * n

    def __rmul__(self, n: int):
        return n * list(self)

    def count(self, item) -> int:
        return sum(1 for measurement in self if measurement is item or measurement == item)

    def __repr__(self) -> str:
        return repr(list(self))

    def __reduce_ex__(self, protocol):
        return (list, (list(self),))


def measurement_status_from_measurement(measurement: Measurement) -> int:
    return normalize_measurement_status(getattr(measurement, "status", None), valid=getattr(measurement, "valid", True))


def measurement_table_status_code(table: MeasurementTable) -> np.ndarray:
    if table.status_code is None:
        table.status_code = np.where(np.asarray(table.valid, dtype=bool), MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID).astype(
            np.int16,
            copy=False,
        )
    return table.status_code


_PROT_MT_STR_SET = frozenset(
    {
        "P_BALANCE",
        "Q_BALANCE",
        "FLOW_BALANCE",
        "P_LOSS_BALANCE",
        "TS_BALANCE",
        "TR_BALANCE",
        "H_BALANCE",
        "PIPE_LAW",
        "REG_LAW",
        "ENERGY_BALANCE",
        "T1_CONTROL",
        "COUPLING_STATE_PRIOR",
    }
)
_PROT_DT_STR_SET = frozenset(
    {
        "ACPowerBalance",
        "DCPowerBalance",
        "ACZeroBranchConstraint",
        "ACSwitchConstraint",
        "ACBreakConstraint",
        "DCZeroBranchConstraint",
        "DCSwitchConstraint",
        "DCBreakConstraint",
    }
)
_PROT_DT_CODE_TUPLE = (
    int(DEVICE_TYPE_ACPowerBalance),
    int(DEVICE_TYPE_DCPowerBalance),
    int(DEVICE_TYPE_ACZeroBranchConstraint),
    int(DEVICE_TYPE_ACSwitchConstraint),
    int(DEVICE_TYPE_ACBreakConstraint),
    int(DEVICE_TYPE_DCZeroBranchConstraint),
    int(DEVICE_TYPE_DCSwitchConstraint),
    int(DEVICE_TYPE_DCBreakConstraint),
)
_PROT_MT_CODE_TUPLE = tuple(
    [
        int(MEAS_TYPE_P_BALANCE),
        int(MEAS_TYPE_Q_BALANCE),
        int(MEAS_TYPE_FLOW_BALANCE),
        int(MEAS_TYPE_P_LOSS_BALANCE),
        int(MEAS_TYPE_TS_BALANCE),
        int(MEAS_TYPE_TR_BALANCE),
        int(MEAS_TYPE_H_BALANCE),
        int(MEAS_TYPE_PIPE_LAW),
        int(MEAS_TYPE_REG_LAW),
    ]
    + [
        int(MEAS_TYPE_CODES[n])
        for n in ("ENERGY_BALANCE", "T1_CONTROL", "COUPLING_STATE_PRIOR")
        if MEAS_TYPE_CODES.get(n) is not None
    ]
)


def measurement_table_bad_data_protected_mask(table: MeasurementTable) -> np.ndarray:
    """返回坏数据辨识与剔除阶段不可删除的硬物理约束掩码（零注入/功率平衡量测及内部开关/零阻等式约束）。

    伪量测（``MEAS_STATUS_PSEUDO``）不再被全局屏蔽，允许参与坏数据辨识与剔除；
    若某伪量测属于唯一补盲的临界量测，将由相对冗余度保护与可观测性奇异检查自动拦护。
    """
    n_rows = int(np.asarray(table.idx).size)
    protected = np.zeros(n_rows, dtype=bool)
    if n_rows == 0:
        return protected

    dt_code = getattr(table, "device_type_code", None)
    dt_arr = None
    if dt_code is not None and int(np.asarray(dt_code).size) == n_rows:
        dt_arr = np.asarray(dt_code, dtype=np.int16)
        constraint_mask = (
            (dt_arr == DEVICE_TYPE_ACPowerBalance)
            | (dt_arr == DEVICE_TYPE_DCPowerBalance)
            | (dt_arr == DEVICE_TYPE_ACZeroBranchConstraint)
            | (dt_arr == DEVICE_TYPE_ACSwitchConstraint)
            | (dt_arr == DEVICE_TYPE_ACBreakConstraint)
            | (dt_arr == DEVICE_TYPE_DCZeroBranchConstraint)
            | (dt_arr == DEVICE_TYPE_DCSwitchConstraint)
            | (dt_arr == DEVICE_TYPE_DCBreakConstraint)
        )
        if np.any(constraint_mask):
            protected |= constraint_mask

    mt_code = getattr(table, "meas_type_code", None)
    mt_arr = None
    if mt_code is not None and int(np.asarray(mt_code).size) == n_rows:
        mt_arr = np.asarray(mt_code, dtype=np.int16)
        balance_mt_mask = np.zeros(n_rows, dtype=bool)
        for _mc in _PROT_MT_CODE_TUPLE:
            balance_mt_mask |= (mt_arr == _mc)
        if np.any(balance_mt_mask):
            protected |= balance_mt_mask

    # 仅在缺少整数编码或存在未知编码（code == 0）的未保护行时才扫描字符串列，
    # 彻底消除多能 BDR 阶段每轮数十万次纯 Python 字符串生成器扫描
    mt_names = getattr(table, "meas_type", None)
    if mt_names is not None and int(np.asarray(mt_names).size) == n_rows:
        if mt_arr is None:
            mt_obj = np.asarray(mt_names, dtype=object)
            cpl_mt_str_mask = np.fromiter(
                (str(x).strip().upper() in _PROT_MT_STR_SET for x in mt_obj.tolist()),
                dtype=bool,
                count=n_rows,
            )
            if np.any(cpl_mt_str_mask):
                protected |= cpl_mt_str_mask
        else:
            unk_mt = np.flatnonzero((mt_arr == 0) & (~protected))
            if unk_mt.size:
                mt_obj = np.asarray(mt_names, dtype=object)
                for idx_u in unk_mt.tolist():
                    v = mt_obj[idx_u]
                    if v is not None and str(v).strip().upper() in _PROT_MT_STR_SET:
                        protected[idx_u] = True

    dt_names = getattr(table, "device_type", None)
    if dt_names is not None and int(np.asarray(dt_names).size) == n_rows:
        if dt_arr is None:
            dt_obj = np.asarray(dt_names, dtype=object)
            dc_balance_mask = np.fromiter(
                (str(x).strip() in _PROT_DT_STR_SET for x in dt_obj.tolist()),
                dtype=bool,
                count=n_rows,
            )
            if np.any(dc_balance_mask):
                protected |= dc_balance_mask
        else:
            unk_dt = np.flatnonzero((dt_arr == 0) & (~protected))
            if unk_dt.size:
                dt_obj = np.asarray(dt_names, dtype=object)
                for idx_u in unk_dt.tolist():
                    v = dt_obj[idx_u]
                    if v is not None and str(v).strip() in _PROT_DT_STR_SET:
                        protected[idx_u] = True
    return protected


def measurement_table_from_measurements(
    measurements: Sequence[Measurement],
    *,
    device_type_codes=DEVICE_TYPE_CODES,
) -> MeasurementTable:
    table = getattr(measurements, "table", None)
    if table is not None:
        table_size = int(table.idx.size)
        measurement_count = len(measurements)
        # 对非 TableBackedMeasurementList 且非 MeasurementTableView/MeasurementView 的普通 list（如 MeasurementList），
        # 若调用方直接修改/替换了元素，不盲信旧 table；
        # 对 MeasurementView 若其 table 直接指向 source.table，必须严格校验 rows 为恒等排列 0..N-1，防重排视图静默复用错序原表。
        if isinstance(measurements, MeasurementView):
            src_tbl = getattr(measurements.source, "table", None)
            if table is src_tbl:
                can_reuse_table = (
                    table_size == measurement_count
                    and bool(np.array_equal(measurements.rows, np.arange(table_size, dtype=np.int64)))
                )
            else:
                can_reuse_table = table_size == measurement_count
        else:
            can_reuse_table = isinstance(measurements, (TableBackedMeasurementList, MeasurementTableView))
        if measurement_count == table_size and can_reuse_table:
            measurement_table_status_code(table)
            return table
        if table_size < measurement_count and isinstance(measurements, TableBackedMeasurementList):
            if isinstance(measurements, TableBackedMeasurementList):
                incorporated = measurements._incorporated_tail_size()
                tail_measurements = list.__getitem__(
                    measurements,
                    slice(incorporated, list.__len__(measurements)),
                )
            else:
                tail_measurements = tuple(measurements[table_size:])
            tail_table = measurement_table_from_measurements(
                tail_measurements,
                device_type_codes=device_type_codes,
            )
            merged_dn_dict = getattr(table, "device_names", None)
            merged_dn_id = None
            if merged_dn_dict is not None and getattr(table, "device_name_id", None) is not None:
                dn_list = [str(x) for x in np.asarray(merged_dn_dict, dtype=object).tolist()]
                dn_map = {nm: idx_n for idx_n, nm in enumerate(dn_list)}
                tail_dnames = np.asarray(tail_table.device_name, dtype=object)
                tail_ids = np.full(int(tail_table.idx.size), -1, dtype=np.int64)
                for k_i in range(int(tail_table.idx.size)):
                    if k_i < tail_dnames.size and tail_dnames[k_i] is not None:
                        nm_s = str(tail_dnames[k_i])
                        if nm_s not in dn_map:
                            dn_map[nm_s] = len(dn_list)
                            dn_list.append(nm_s)
                        tail_ids[k_i] = dn_map[nm_s]
                merged_dn_dict = np.asarray(dn_list, dtype=object)
                merged_dn_id = np.concatenate((np.asarray(table.device_name_id, dtype=np.int64), tail_ids))
            else:
                merged_dn_id = _concat_optional_int_field(table, tail_table, "device_name_id")
            old_pf_m = getattr(table, "prefilter_reason", None)
            tail_pf_m = getattr(tail_table, "prefilter_reason", None)
            merged_pf_m = None
            if old_pf_m is not None or tail_pf_m is not None:
                p1 = (
                    np.asarray(old_pf_m, dtype=object)
                    if old_pf_m is not None
                    else np.full(int(table.idx.size), "", dtype=object)
                )
                p2 = (
                    np.asarray(tail_pf_m, dtype=object)
                    if tail_pf_m is not None
                    else np.full(int(tail_table.idx.size), "", dtype=object)
                )
                merged_pf_m = np.concatenate((p1, p2))
            table = MeasurementTable(
                idx=np.concatenate((table.idx, tail_table.idx)),
                name=_concat_optional_object_field(table, tail_table, "name"),
                device_type=_concat_optional_object_field(table, tail_table, "device_type"),
                device_name=_concat_optional_object_field(table, tail_table, "device_name"),
                meas_type=_concat_optional_object_field(table, tail_table, "meas_type"),
                weight=np.concatenate((table.weight, tail_table.weight)),
                valid=np.concatenate((table.valid, tail_table.valid)),
                value=np.concatenate((table.value, tail_table.value)),
                device_type_code=np.concatenate((table.device_type_code, tail_table.device_type_code)),
                angle_mask=np.concatenate((table.angle_mask, tail_table.angle_mask)),
                status_code=np.concatenate((measurement_table_status_code(table), measurement_table_status_code(tail_table))),
                rows_by_device_type_code=None,
                device_name_id=merged_dn_id,
                meas_type_code=_concat_optional_int_field(table, tail_table, "meas_type_code"),
                device_pos=_concat_optional_int_field(table, tail_table, "device_pos"),
                device_names=merged_dn_dict,
                prefilter_reason=merged_pf_m,
            )
            try:
                measurements.table = table
            except AttributeError:
                pass
            return table

    count = len(measurements)
    # Accumulate to Python lists first, then convert once via `np.asarray(list, dtype=...)`.
    # Per-row writes into pre-allocated ndarrays were a measurable cost
    # because each scalar assignment crosses the C/Python boundary.
    idx_list = [0] * count
    name_list: List[object] = [None] * count
    device_type_list: List[object] = [None] * count
    device_name_list: List[object] = [None] * count
    meas_type_list: List[object] = [None] * count
    weight_list = [0.0] * count
    valid_list = [False] * count
    value_list = [0.0] * count
    device_type_code_list = [0] * count
    status_list = [0] * count
    meas_type_code_values = [0] * count
    device_pos_values = [-1] * count
    angle_mask_list = [False] * count
    has_meas_type_code = False
    has_device_pos = False
    device_type_codes_get = device_type_codes.get
    meas_type_codes_get = MEAS_TYPE_CODES.get
    for pos, meas in enumerate(measurements):
        idx_list[pos] = int(meas.idx)
        name_list[pos] = meas.name
        device_type_list[pos] = meas.device_type
        device_name_list[pos] = meas.device_name
        meas_type_list[pos] = meas.meas_type
        weight_list[pos] = float(meas.weight)
        valid_list[pos] = bool(meas.valid)
        value_list[pos] = float(meas.value)
        dev_code = int(getattr(meas, "device_type_code", 0) or 0)
        if dev_code <= 0 and meas.device_type is not None:
            dev_code = int(device_type_codes_get(meas.device_type, 0))
            if dev_code <= 0:
                dev_code = lookup_device_type_code(meas.device_type, 0)
        device_type_code_list[pos] = dev_code
        status_list[pos] = measurement_status_from_measurement(meas)
        meas_code = int(getattr(meas, "meas_type_code", 0) or 0)
        if meas_code <= 0 and meas.meas_type is not None:
            meas_code = int(meas_type_codes_get(str(meas.meas_type).strip().upper(), 0))
        is_ang = is_ac_angle_measurement_type(meas.meas_type, meas_code)
        angle_mask_list[pos] = is_ang
        dev_pos = int(getattr(meas, "device_pos", -1))
        meas_type_code_values[pos] = meas_code
        device_pos_values[pos] = dev_pos
        has_meas_type_code = has_meas_type_code or meas_code > 0
        has_device_pos = has_device_pos or dev_pos >= 0
    rebuilt = MeasurementTable(
        idx=np.asarray(idx_list, dtype=np.int64),
        name=np.asarray(name_list, dtype=object),
        device_type=np.asarray(device_type_list, dtype=object),
        device_name=np.asarray(device_name_list, dtype=object),
        meas_type=np.asarray(meas_type_list, dtype=object),
        weight=np.asarray(weight_list, dtype=np.float64),
        valid=np.asarray(valid_list, dtype=bool),
        value=np.asarray(value_list, dtype=np.float64),
        device_type_code=np.asarray(device_type_code_list, dtype=np.int16),
        angle_mask=np.asarray(angle_mask_list, dtype=bool),
        status_code=np.asarray(status_list, dtype=np.int16),
        meas_type_code=np.asarray(meas_type_code_values, dtype=np.int16) if has_meas_type_code else None,
        device_pos=np.asarray(device_pos_values, dtype=np.int64) if has_device_pos else None,
    )
    if isinstance(measurements, MeasurementList) and not isinstance(measurements, (TableBackedMeasurementList, MeasurementView)):
        try:
            measurements.table = rebuilt
        except AttributeError:
            pass
    return rebuilt


def _materialize_optional_object_field(table: MeasurementTable, field_name: str) -> np.ndarray:
    """当紧凑表未物化某字符串列但拼接另一侧存在该列时，按编码表准确还原字符串而非填 None。"""
    n = int(table.idx.size)
    arr = np.asarray(getattr(table, field_name), dtype=object)
    if arr.size == n:
        return arr
    if n == 0:
        return np.asarray([], dtype=object)
    if field_name == "name":
        return np.asarray([f"m{int(v)}" for v in table.idx], dtype=object)
    if field_name == "device_type":
        dt_codes = np.asarray(table.device_type_code, dtype=np.int64)
        return np.asarray([DEVICE_TYPE_NAMES.get(int(c), "") for c in dt_codes], dtype=object)
    if field_name == "device_name":
        dn_id = getattr(table, "device_name_id", None)
        dn_dict = getattr(table, "device_names", None)
        if dn_id is not None and dn_dict is not None:
            id_arr = np.asarray(dn_id, dtype=np.int64)
            dict_arr = np.asarray(dn_dict, dtype=object)
            if id_arr.size == n and dict_arr.size > 0:
                valid_id = (id_arr >= 0) & (id_arr < dict_arr.size)
                out = np.full(n, "", dtype=object)
                if np.any(valid_id):
                    out[valid_id] = dict_arr[id_arr[valid_id]]
                return out
        dpos = getattr(table, "device_pos", None)
        if dpos is not None:
            dpos_arr = np.asarray(dpos, dtype=np.int64)
            if dpos_arr.size == n:
                return np.asarray([f"pos:{int(p)}" if int(p) >= 0 else "" for p in dpos_arr], dtype=object)
        return np.full(n, "", dtype=object)
    if field_name == "meas_type":
        mt_codes = getattr(table, "meas_type_code", None)
        if mt_codes is not None:
            mt_arr = np.asarray(mt_codes, dtype=np.int64)
            if mt_arr.size == n:
                return np.asarray([MEAS_TYPE_NAMES.get(int(c), "") for c in mt_arr], dtype=object)
        return np.full(n, "", dtype=object)
    return np.full(n, None, dtype=object)


def _concat_optional_object_field(head: MeasurementTable, tail: MeasurementTable, field_name: str) -> np.ndarray:
    head_values = np.asarray(getattr(head, field_name), dtype=object)
    tail_values = np.asarray(getattr(tail, field_name), dtype=object)
    if head_values.size == 0 and tail_values.size == 0:
        return np.asarray([], dtype=object)
    if head_values.size != head.idx.size:
        head_values = _materialize_optional_object_field(head, field_name)
    if tail_values.size != tail.idx.size:
        tail_values = _materialize_optional_object_field(tail, field_name)
    return np.concatenate((head_values, tail_values))


def _concat_optional_int_field(head: MeasurementTable, tail: MeasurementTable, field_name: str):
    head_values = getattr(head, field_name, None)
    tail_values = getattr(tail, field_name, None)
    if head_values is None and tail_values is None:
        return None
    fill_val = 0 if field_name == "meas_type_code" else -1
    out_dtype = np.int16 if field_name == "meas_type_code" else np.int64
    if head_values is None:
        head_array = np.full(head.idx.size, fill_val, dtype=out_dtype)
    else:
        head_array = np.asarray(head_values, dtype=out_dtype)
    if tail_values is None:
        tail_array = np.full(tail.idx.size, fill_val, dtype=out_dtype)
    else:
        tail_array = np.asarray(tail_values, dtype=out_dtype)
    return np.concatenate((head_array, tail_array))


@dataclass
class ObservabilityResult:
    observable: bool
    rank: int
    state_count: int
    measurement_count: int
    deficiency: int
    singular_values: np.ndarray
    weak_states: List[Tuple[int, float]]
    real_observable_state_count: Optional[int] = None
    pseudo_filled_state_count: int = 0
    redundancy_ratio: Optional[float] = None
    real_redundancy_ratio: Optional[float] = None
    numeric_deficiency: int = 0
    structural_certified: bool = False
    pseudo_quota_exceeded: bool = False


def enrich_observability_transparency(
    obs: ObservabilityResult,
    *,
    measurement_table: Optional[MeasurementTable] = None,
    pseudo_count: Optional[int] = None,
    real_measurement_count: Optional[int] = None,
    pseudo_quota_max: Optional[int] = None,
) -> ObservabilityResult:
    """为 ObservabilityResult 补充真实可观子空间、伪量测拼补盲区及冗余度透明指标（就地更新并返回）。"""
    n_state = max(0, int(obs.state_count))
    n_meas = max(0, int(obs.measurement_count))
    obs.redundancy_ratio = (float(n_meas) / float(n_state)) if n_state > 0 else 0.0

    n_pseudo_tbl: Optional[int] = None
    n_real_tbl: Optional[int] = None
    if measurement_table is not None:
        v_arr = np.asarray(measurement_table.valid, dtype=bool)
        w_arr = np.asarray(measurement_table.weight, dtype=np.float64)
        st_arr = measurement_table_status_code(measurement_table)
        act = v_arr & np.isfinite(w_arr) & (w_arr > 0.0)
        if act.size > 0:
            is_ps = act & (st_arr == MEAS_STATUS_PSEUDO)
            # 物理守恒与本构等式（如 PIPE_LAW/REG_LAW/FLOW_BALANCE/ENERGY_BALANCE 等）与耦合保秩先验不属于补盲伪量测
            mt_c_t = getattr(measurement_table, "meas_type_code", None)
            if mt_c_t is not None and int(np.asarray(mt_c_t).size) == act.size:
                mt_a_t = np.asarray(mt_c_t, dtype=np.int16)
                is_eq_t = (
                    (mt_a_t == MEAS_TYPE_P_BALANCE)
                    | (mt_a_t == MEAS_TYPE_Q_BALANCE)
                    | (mt_a_t == MEAS_TYPE_FLOW_BALANCE)
                    | (mt_a_t == MEAS_TYPE_P_LOSS_BALANCE)
                    | (mt_a_t == MEAS_TYPE_TS_BALANCE)
                    | (mt_a_t == MEAS_TYPE_TR_BALANCE)
                    | (mt_a_t == MEAS_TYPE_H_BALANCE)
                    | (mt_a_t == MEAS_TYPE_PIPE_LAW)
                    | (mt_a_t == MEAS_TYPE_REG_LAW)
                )
                for _cpl_mt_name_o in ("ENERGY_BALANCE", "T1_CONTROL", "COUPLING_STATE_PRIOR"):
                    _cpl_mt_code_o = MEAS_TYPE_CODES.get(_cpl_mt_name_o)
                    if _cpl_mt_code_o is not None:
                        is_eq_t = is_eq_t | (mt_a_t == int(_cpl_mt_code_o))
                is_ps = is_ps & (~is_eq_t)
            mt_n_t = getattr(measurement_table, "meas_type", None)
            if mt_n_t is not None and int(np.asarray(mt_n_t).size) == act.size and bool(np.any(is_ps)):
                _non_blind_names = {
                    "P_BALANCE",
                    "Q_BALANCE",
                    "FLOW_BALANCE",
                    "P_LOSS_BALANCE",
                    "TS_BALANCE",
                    "TR_BALANCE",
                    "H_BALANCE",
                    "PIPE_LAW",
                    "REG_LAW",
                    "ENERGY_BALANCE",
                    "T1_CONTROL",
                    "COUPLING_STATE_PRIOR",
                }
                ps_idx = np.flatnonzero(is_ps)
                mt_o_t = np.asarray(mt_n_t, dtype=object)
                is_non_blind_ps = np.fromiter(
                    (str(x).strip().upper() in _non_blind_names for x in mt_o_t[ps_idx].tolist()),
                    dtype=bool,
                    count=ps_idx.size,
                )
                if bool(np.any(is_non_blind_ps)):
                    is_ps = is_ps.copy()
                    is_ps[ps_idx[is_non_blind_ps]] = False
            n_pseudo_tbl = int(np.count_nonzero(is_ps))
            n_real_tbl = int(np.count_nonzero(act & (~is_ps)))

    if real_measurement_count is not None:
        n_real = max(0, int(real_measurement_count))
    elif n_real_tbl is not None:
        n_real = n_real_tbl
    elif pseudo_count is not None:
        n_real = max(0, n_meas - max(0, int(pseudo_count)))
    else:
        n_real = n_meas

    if pseudo_count is not None and n_pseudo_tbl is not None:
        # 绝不允许未覆盖必补伪量测的 targeted 局部计数 0 覆写量测表中真实存在的 MEAS_STATUS_PSEUDO 行数
        eff_pseudo = max(max(0, int(pseudo_count)), int(n_pseudo_tbl))
    elif pseudo_count is not None:
        eff_pseudo = max(0, int(pseudo_count))
    elif n_pseudo_tbl is not None:
        eff_pseudo = int(n_pseudo_tbl)
    else:
        eff_pseudo = max(0, n_meas - n_real)

    if real_measurement_count is None and n_real_tbl is not None and eff_pseudo > int(n_pseudo_tbl or 0):
        n_real = min(n_real, max(0, n_meas - eff_pseudo))

    obs.real_redundancy_ratio = (float(n_real) / float(n_state)) if n_state > 0 else 0.0
    if pseudo_quota_max is not None and int(pseudo_quota_max) > 0:
        obs.pseudo_quota_exceeded = bool(getattr(obs, "pseudo_quota_exceeded", False)) or bool(
            eff_pseudo > int(pseudo_quota_max)
        )
    rank_i = max(0, int(obs.rank))
    filled = min(rank_i, eff_pseudo)
    obs.pseudo_filled_state_count = int(filled)
    obs.real_observable_state_count = int(max(0, rank_i - filled))
    return obs


CONVERGENCE_MODE_STRICT = "strict"
CONVERGENCE_MODE_STATIONARY = "stationary"
CONVERGENCE_MODE_NONE = "none"
_CONVERGENCE_MODE_RANK = {CONVERGENCE_MODE_STRICT: 0, CONVERGENCE_MODE_STATIONARY: 1, CONVERGENCE_MODE_NONE: 2}


def classify_convergence_mode(converged: bool, final_step_rel: float, tol: float) -> str:
    """收敛质量分级：

    - ``strict``：已收敛，且最后一次计算的（按状态尺度归一的）Gauss-Newton 修正量 ``<= tol``；
    - ``stationary``：已收敛，但末步修正量仍大于 ``tol``（由 KKT/统计驻点证书、目标函数停滞、
      非光滑边界或阻尼停滞等驻点判据接受）；
    - ``none``：未收敛；
    - ``""``：估计器未提供末步修正量信息，无法分级。
    """
    if not bool(converged):
        return CONVERGENCE_MODE_NONE
    try:
        step = float(final_step_rel)
        tol_f = float(tol)
    except (TypeError, ValueError):
        return ""
    if not (np.isfinite(tol_f) and tol_f > 0.0) or np.isnan(step):
        return ""
    return CONVERGENCE_MODE_STRICT if step <= tol_f * (1.0 + 1e-9) else CONVERGENCE_MODE_STATIONARY


def worst_convergence_mode(modes) -> str:
    """多个子估计器收敛分级的最差者（none > stationary > strict），忽略未分级的空值。"""
    worst = ""
    for m in modes:
        if m in _CONVERGENCE_MODE_RANK and (not worst or _CONVERGENCE_MODE_RANK[m] > _CONVERGENCE_MODE_RANK[worst]):
            worst = m
    return worst


@dataclass
class EstimateResult:
    converged: bool
    iterations: int
    objective: float
    max_correction: float
    residual_inf: float
    x: np.ndarray
    z_est: np.ndarray
    residual: np.ndarray
    H: Optional[np.ndarray]
    gain: Optional[np.ndarray]
    measurements: List[Measurement]
    observability: ObservabilityResult
    measurement_plan_tables: Optional[object] = None
    measurement_table: Optional[MeasurementTable] = None
    total_iterations: int = 0
    bdr_rounds: int = 0
    projection_max_correction: float = 0.0
    projection_eq_error: Optional[float] = None
    projection_eq_tolerance: Optional[float] = None
    projection_free_relative_drop: float = 0.0
    # 末次计算的（按状态尺度归一）Gauss-Newton 修正量及收敛容差，用于收敛质量分级（不受驻点判据改写 max_correction 影响）
    final_step_rel: float = float("nan")
    convergence_tol: float = float("nan")
    # 收敛判据分类：False=严格判据（修正量 / 统计驻点证书）接受；True=KKT/切向驻点、目标停滞、非光滑或阻尼停滞判据接受；None=未标注
    stall_accepted: Optional[bool] = None

    @property
    def convergence_mode(self) -> str:
        """收敛质量分级（``strict`` / ``stationary`` / ``none``），始终与当前 ``converged`` 标志一致。

        优先依据接受判据标签 ``stall_accepted``；未标注时按末步修正量与容差判定。
        """
        if not bool(self.converged):
            return CONVERGENCE_MODE_NONE
        if self.stall_accepted is True:
            return CONVERGENCE_MODE_STATIONARY
        if self.stall_accepted is False:
            return CONVERGENCE_MODE_STRICT
        return classify_convergence_mode(self.converged, self.final_step_rel, self.convergence_tol)

    def __post_init__(self) -> None:
        if int(self.total_iterations) <= 0:
            self.total_iterations = int(self.iterations)
        if int(self.bdr_rounds) <= 0:
            self.bdr_rounds = 1 if (int(self.iterations) > 0 or bool(self.converged)) else 0
        if self.observability is not None and self.observability.real_observable_state_count is None:
            tbl = self.measurement_table
            if tbl is None and self.measurements is not None:
                tbl = getattr(self.measurements, "table", None)
            enrich_observability_transparency(self.observability, measurement_table=tbl)


@dataclass
class BadDataItem:
    measurement: Measurement
    residual: float
    normalized_residual: float
    estimated_value: float
    measured_value: float
    row_pos: int = -1


def normalize_pseudo_measurement_arrays(
    meas_type_code: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    *,
    weight_v: float,
    weight_pq: float,
    preserve_explicit_pq_weight: bool = False,
    preserve_valid_v_prior: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """统一规范不可观测区域伪量测的值与权重：
    - 电压类伪量测：默认统一为 1.0；当 preserve_valid_v_prior=True 时保留处于合理物理窗 [0.50, 1.50] 的拓扑传播先验，越界/非有限回退 1.0；权重统一为 weight_v（默认 0.1）；
    - 有功/无功类伪量测：值统一为 0.0，权重默认使用 weight_pq（默认 0.01）。
    """
    codes = np.asarray(meas_type_code, dtype=np.int16)
    out_values = np.array(values, dtype=np.float64, copy=True)
    out_weights = np.array(weights, dtype=np.float64, copy=True)
    if codes.size == 0:
        return out_values, out_weights
    v_mask = np.isin(codes, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
    if np.any(v_mask):
        if preserve_valid_v_prior:
            v_cur = out_values[v_mask]
            bad_v = (~np.isfinite(v_cur)) | (v_cur < 0.50) | (v_cur > 1.50)
            if np.any(bad_v):
                v_cur = v_cur.copy()
                v_cur[bad_v] = 1.0
                out_values[v_mask] = v_cur
        else:
            out_values[v_mask] = 1.0
        out_weights[v_mask] = float(weight_v)
    pq_mask = np.isin(codes, POWER_PSEUDO_MEAS_TYPE_CODES)
    if np.any(pq_mask):
        out_values[pq_mask] = 0.0
        if not preserve_explicit_pq_weight:
            out_weights[pq_mask] = float(weight_pq)
    return out_values, out_weights


def normalize_pseudo_measurement_object(
    measurement: Measurement,
    *,
    weight_v: float,
    weight_pq: float,
) -> Measurement:
    """统一规范单条伪量测对象的值与权重（meas_type_code 缺失/为 0 时回退解析 meas_type 字符串）。"""
    code = int(getattr(measurement, "meas_type_code", 0) or 0)
    if code <= 0:
        mt_str = str(getattr(measurement, "meas_type", "") or "").strip().upper()
        code = int(MEAS_TYPE_CODES.get(mt_str, 0))
    if code in _VOLTAGE_PSEUDO_CODE_SET:
        measurement.value = 1.0
        measurement.weight = float(weight_v)
    elif code in _POWER_PSEUDO_CODE_SET:
        measurement.value = 0.0
        measurement.weight = float(weight_pq)
    return measurement


def print_iteration_header() -> None:
    print("Iteration process:")
    print("  iter objective      max_dx      norm_res    step   status")


def print_iteration(
    iteration: int,
    objective: float,
    residual_inf: float,
    max_correction: float,
    step_scale: Optional[float],
    converged: bool,
) -> None:
    step = "-" if step_scale is None else f"{step_scale:.3f}"
    status = "converged" if converged else ""
    print(
        f"  {iteration:4d} "
        f"{objective:12.6e} "
        f"{max_correction:10.3e} "
        f"{residual_inf:10.3e} "
        f"{step:>6s} "
        f"{status}"
    )
