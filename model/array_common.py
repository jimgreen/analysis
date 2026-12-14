from pathlib import Path
import math
import operator
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from paths import resolve_project_file

_P_UNIT_TO_SCALE = {"W": 1000.0, "kW": 1.0, "MW": 0.001}
_U_UNIT_TO_SCALE = {"mV": 1_000_000.0, "V": 1000.0, "kV": 1.0}
_I_UNIT_TO_SCALE = {"mA": 1_000_000.0, "A": 1000.0, "kA": 1.0}
_MISSING_CELL_TOKENS = frozenset({"", "-", "--", "—", "none", "null", "n/a", "na"})
_MISSING_CELL_BYTES_TOKENS = frozenset(t.encode("utf8") for t in _MISSING_CELL_TOKENS)


def _is_missing_cell_token(val) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return val.strip().lower() in _MISSING_CELL_TOKENS
    return False


def file_cache_key(file_path) -> Tuple[Path, int, int]:
    path = resolve_project_file(file_path).resolve()
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


def _empty(width: int) -> np.ndarray:
    return np.zeros((0, width), dtype=np.float64)


def _optional_ppc_vector(ppc, key: str, size: int, default=np.nan) -> np.ndarray:
    """Return an optional PPC vector padded to the requested device count."""
    values = np.asarray((ppc or {}).get(key, ()), dtype=np.float64).reshape(-1)
    result = np.full(int(size), float(default), dtype=np.float64)
    if values.size:
        result[: min(result.size, values.size)] = values[: result.size]
    return result


class EFileTableRows:
    """List-compatible E table rows with cached column access."""

    __slots__ = ("rows", "columns", "_matrix", "_raw_cache", "_num_cache")

    def __init__(self, rows, columns):
        self.rows = rows
        self.columns = columns
        self._matrix = None
        self._raw_cache = {}
        self._num_cache = {}

    def __len__(self):
        return len(self.rows)

    def __bool__(self):
        return bool(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, item):
        return self.rows[item]

    def _as_matrix(self):
        if self._matrix is not None:
            return self._matrix
        if not self.rows:
            self._matrix = np.empty((0, 0), dtype=object)
            return self._matrix
        matrix = np.asarray(self.rows, dtype=object)
        self._matrix = matrix if matrix.ndim == 2 else False
        return self._matrix

    def preload_numeric_columns(self, col_indices) -> None:
        """一次性通过 NumPy C 解析器预加载本表全部数值列，避免逐列 Python 浮点转换。"""
        if not col_indices or not self.rows:
            return
        loader = getattr(self.rows, "load_numeric_columns", None)
        if loader is None:
            return
        pending = []
        seen = set()
        for col in col_indices:
            if col is None:
                continue
            col_idx = int(col)
            if col_idx not in self._num_cache and col_idx not in seen:
                seen.add(col_idx)
                pending.append(col_idx)
        if not pending:
            return
        arr = loader(pending)
        if arr is None:
            return
        for pos, col_idx in enumerate(pending):
            col_arr = arr[:, pos]
            # 若列中存在 >= 2^53 的超大数值，float64 会损失低位整数精度，跳过缓存以便 int_column/int64_column 精确解析
            if np.any(np.isfinite(col_arr) & (np.abs(col_arr) >= 9007199254740992.0)):
                continue
            self._num_cache[col_idx] = col_arr

    def float_column(self, col: int, default: float = 0.0) -> np.ndarray:
        n = len(self.rows)
        if col is None or n == 0:
            return np.full(n, float(default), dtype=np.float64) if n else np.empty(0, dtype=np.float64)
        col_idx = int(col)
        cached = self._num_cache.get(col_idx)
        if cached is not None:
            return cached.copy()
        col_bytes = self.rows.column_bytes_tokens(col_idx) if hasattr(self.rows, "column_bytes_tokens") else None
        col_tokens = col_bytes if col_bytes is not None else (
            self.rows.column_tokens(col_idx) if hasattr(self.rows, "column_tokens") else None
        )
        try:
            if col_tokens is not None:
                first = col_tokens[0]
                if col_tokens.count(first) == n:
                    return np.full(n, float(first), dtype=np.float64)
                return np.fromiter(map(float, col_tokens), dtype=np.float64, count=n)
            return np.fromiter(
                map(float, map(operator.itemgetter(col_idx), self.rows)),
                dtype=np.float64,
                count=n,
            )
        except (IndexError, TypeError, ValueError):
            return self.raw_column(col, default).astype(np.float64, copy=False)

    def int64_column(self, col: int, default: int = 0) -> np.ndarray:
        """精确解析 64 位整数列，严禁经 float64 中转导致 > 2^53 的大整数 ID 截断碰撞。"""
        n = len(self.rows)
        if col is None or n == 0:
            return np.full(n, int(default), dtype=np.int64) if n else np.empty(0, dtype=np.int64)
        col_idx = int(col)
        col_bytes = self.rows.column_bytes_tokens(col_idx) if hasattr(self.rows, "column_bytes_tokens") else None
        col_tokens = col_bytes if col_bytes is not None else (
            self.rows.column_tokens(col_idx) if hasattr(self.rows, "column_tokens") else None
        )
        try:
            if col_tokens is not None:
                first = col_tokens[0]
                if col_tokens.count(first) == n:
                    return np.full(n, int(first), dtype=np.int64)
                return np.fromiter(map(int, col_tokens), dtype=np.int64, count=n)
            return np.fromiter(
                map(int, map(operator.itemgetter(col_idx), self.rows)),
                dtype=np.int64,
                count=n,
            )
        except (IndexError, TypeError, ValueError, OverflowError):
            out = np.full(n, int(default), dtype=np.int64)
            raw_col = self.raw_column(col, default)
            for i_r, v_r in enumerate(raw_col.tolist()):
                if _is_missing_cell_token(v_r):
                    continue
                try:
                    out[i_r] = int(v_r)
                except (TypeError, ValueError):
                    try:
                        fv = float(v_r)
                        if math.isfinite(fv):
                            out[i_r] = int(fv)
                    except (TypeError, ValueError, OverflowError):
                        pass
            return out

    def int_column(self, col: int, default: int = 0) -> np.ndarray:
        n = len(self.rows)
        if col is None or n == 0:
            return np.full(n, float(default), dtype=np.float64) if n else np.empty(0, dtype=np.float64)
        col_idx = int(col)
        cached = self._num_cache.get(col_idx)
        if cached is not None:
            bad_c = ~np.isfinite(cached)
            if np.any(bad_c):
                fvals = cached.astype(np.float64, copy=True)
                fvals[bad_c] = float(default)
                return np.trunc(fvals)
            return np.trunc(cached)
        col_bytes = self.rows.column_bytes_tokens(col_idx) if hasattr(self.rows, "column_bytes_tokens") else None
        col_tokens = col_bytes if col_bytes is not None else (
            self.rows.column_tokens(col_idx) if hasattr(self.rows, "column_tokens") else None
        )
        try:
            if col_tokens is not None:
                first = col_tokens[0]
                if col_tokens.count(first) == n:
                    val0 = int(first)
                    if abs(val0) >= 9007199254740992:
                        return np.full(n, val0, dtype=np.int64)
                    return np.full(n, float(val0), dtype=np.float64)
                arr_i64 = np.fromiter(map(int, col_tokens), dtype=np.int64, count=n)
            else:
                arr_i64 = np.fromiter(
                    map(int, map(operator.itemgetter(col_idx), self.rows)),
                    dtype=np.int64,
                    count=n,
                )
            if np.any(np.abs(arr_i64) >= 9007199254740992):
                return arr_i64
            return arr_i64.astype(np.float64)
        except (IndexError, TypeError, ValueError, OverflowError):
            fvals = self.raw_column(col, default).astype(np.float64, copy=True)
            bad_f = ~np.isfinite(fvals)
            if np.any(bad_f):
                fvals[bad_f] = float(default)
            return np.trunc(fvals)

    def flat_bytes_column(self, col):
        """当底层为二进制批量块视图时，直接返回未解码的 bytes token 列表。"""
        n = len(self.rows)
        if col is None or n == 0:
            return None
        if hasattr(self.rows, "column_bytes_tokens"):
            return self.rows.column_bytes_tokens(int(col))
        return None

    def flat_str_column(self, col):
        """当底层为批量扁平 token 视图时，直接返回非空字符串列 list，避免对象数组拷贝。"""
        n = len(self.rows)
        if col is None or n == 0:
            return None
        if hasattr(self.rows, "column_tokens"):
            return self.rows.column_tokens(int(col))
        return None

    def lazy_name_loaders(self, col):
        """对未切分的二进制块返回零开销惰性名称提取器，避免 LF array 模式切分名称列。"""
        n = len(self.rows)
        if col is None or n == 0:
            return None
        raw_bytes = getattr(self.rows, "_raw_bytes", None)
        if raw_bytes is None or getattr(self.rows, "_rows", None) is not None:
            return None
        col_idx = int(col)
        stride = int(getattr(self.rows, "_stride", 0))
        nrows = int(getattr(self.rows, "_nrows", 0))
        if col_idx < 0 or col_idx + 1 >= stride or nrows != n:
            return None
        rows_ref = self.rows

        def load_bytes():
            if getattr(rows_ref, "_raw_bytes", None) is raw_bytes and getattr(rows_ref, "_rows", None) is None:
                col_b = rows_ref.column_bytes_tokens(col_idx)
                if col_b is not None:
                    return col_b
            btoks = raw_bytes.split()
            if len(btoks) == nrows * stride:
                return btoks[col_idx + 1 :: stride]
            return None

        def load_strs():
            col_b = load_bytes()
            if col_b is not None:
                if not col_b:
                    return []
                return b"\n".join(col_b).decode("utf8").split("\n")
            # 字节快路径列宽异常时回退物化行逐行提取真实名称，严禁返回 None 伪造假名
            mat_rows = rows_ref._materialize() if hasattr(rows_ref, "_materialize") else list(rows_ref)
            return [str(r[col_idx]) if col_idx < len(r) else "" for r in mat_rows]

        return load_strs, load_bytes

    def raw_column(self, col, default="") -> np.ndarray:
        n = len(self.rows)
        if col is None or n == 0:
            return np.full(n, default, dtype=object) if n else np.empty(0, dtype=object)
        key = (int(col), default)
        cached = self._raw_cache.get(key)
        if cached is not None:
            return cached.copy()

        col_idx = int(col)
        col_tokens = self.rows.column_tokens(col_idx) if hasattr(self.rows, "column_tokens") else None
        if col_tokens is not None:
            values = np.array(col_tokens, dtype=object)
            missing = np.fromiter((_is_missing_cell_token(v) for v in values), dtype=bool, count=n)
            if np.any(missing):
                values[missing] = default
            self._raw_cache[key] = values
            return values.copy()
        try:
            values = np.array(list(map(operator.itemgetter(col_idx), self.rows)), dtype=object)
            missing = np.fromiter((_is_missing_cell_token(v) for v in values), dtype=bool, count=n)
            if np.any(missing):
                values[missing] = default
        except IndexError:
            values = np.empty(n, dtype=object)
            for i, row in enumerate(self.rows):
                if col_idx >= len(row):
                    values[i] = default
                else:
                    value = row[col_idx]
                    values[i] = default if _is_missing_cell_token(value) else value
        self._raw_cache[key] = values
        return values.copy()


class LazyNameArray:
    """按需物化的序列兼容名称数组，支持扁平字符串列与二进制字节列零拷贝快速路径。"""

    __slots__ = (
        "_raw_names",
        "_raw_list",
        "_raw_bytes_list",
        "_raw_list_clean",
        "_raw_bytes_clean",
        "_lazy_str_loader",
        "_lazy_bytes_loader",
        "_idx_values",
        "_prefix",
        "_array",
    )

    def __init__(
        self,
        raw_names,
        idx_values: np.ndarray,
        prefix: str,
        *,
        verified_str_list: bool = False,
        lazy_str_loader=None,
        lazy_bytes_loader=None,
    ):
        self._raw_bytes_list = None
        self._raw_list_clean = None
        self._raw_bytes_clean = None
        self._lazy_str_loader = lazy_str_loader
        self._lazy_bytes_loader = lazy_bytes_loader
        if lazy_str_loader is not None:
            self._raw_list = None
            self._raw_names = None
        elif verified_str_list and isinstance(raw_names, list):
            self._raw_list = raw_names
            self._raw_names = None
        else:
            self._raw_list = None
            self._raw_names = None if raw_names is None else np.asarray(raw_names, dtype=object).copy()
        self._idx_values = np.asarray(idx_values)
        self._prefix = str(prefix)
        self._array = None

    def _ensure_lazy_strs(self):
        if self._raw_list is None and self._lazy_str_loader is not None:
            loaded = self._lazy_str_loader()
            self._lazy_str_loader = None
            if loaded is not None:
                self._raw_list = loaded

    def __len__(self):
        return int(self._idx_values.shape[0])

    def _materialize(self) -> np.ndarray:
        if self._array is not None:
            return self._array
        self._ensure_lazy_strs()
        prefix = self._prefix
        if self._raw_list is not None:
            names = np.asarray(
                [
                    f"{prefix}_{int(idx)}" if _is_missing_cell_token(v) else str(v)
                    for v, idx in zip(self._raw_list, self._idx_values.tolist())
                ],
                dtype=object,
            )
        elif self._raw_names is None:
            names = np.asarray([f"{prefix}_{int(idx)}" for idx in self._idx_values.tolist()], dtype=object)
        else:
            raw = self._raw_names
            names = np.asarray(
                [
                    f"{prefix}_{int(idx)}" if _is_missing_cell_token(v) else str(v)
                    for v, idx in zip(raw.tolist(), self._idx_values.tolist())
                ],
                dtype=object,
            )
        self._array = names
        return names

    def __getitem__(self, item):
        return self._materialize()[item]

    def __iter__(self):
        return iter(self._materialize())

    def __array__(self, dtype=None, copy=None):
        array = self._materialize()
        if dtype is not None:
            return array.astype(dtype, copy=bool(copy) if copy is not None else False)
        return array.copy() if copy else array

    @property
    def shape(self):
        return (len(self),)

    @property
    def dtype(self):
        return np.dtype(object)

    def astype(self, dtype, copy=True):
        return self._materialize().astype(dtype, copy=copy)

    def _raw_list_is_clean(self) -> bool:
        """检查底层字符串列表是否不含缺失占位符，含占位符时必须走归一化物化路径防前后不一致与键碰撞。"""
        if self._raw_list is None:
            return False
        if self._raw_list_clean is None:
            self._raw_list_clean = not any(_is_missing_cell_token(v) for v in self._raw_list)
        return self._raw_list_clean

    def _raw_bytes_is_clean(self) -> bool:
        """检查底层字节名称列表是否不含缺失占位符。"""
        if self._raw_bytes_list is None:
            return False
        if self._raw_bytes_clean is None:
            self._raw_bytes_clean = not any(
                (v is None) or (v.strip().lower() in _MISSING_CELL_BYTES_TOKENS)
                for v in self._raw_bytes_list
            )
        return self._raw_bytes_clean

    def tolist(self):
        self._ensure_lazy_strs()
        if self._raw_list is not None and self._array is None and self._raw_list_is_clean():
            return list(self._raw_list)
        if self._raw_names is None and self._raw_list is None and self._array is None:
            prefix = self._prefix
            if self._idx_values.dtype.kind in "iu":
                return [f"{prefix}_{idx}" for idx in self._idx_values.tolist()]
            return [f"{prefix}_{int(idx)}" for idx in self._idx_values.tolist()]
        return self._materialize().tolist()

    def raw_str_list(self):
        """返回底层字符串列表浅拷贝（仅在无缺失占位符且未物化时直通），防止外部原地修改破坏干净态缓存。"""
        self._ensure_lazy_strs()
        if self._raw_list is not None and self._array is None and self._raw_list_is_clean():
            return list(self._raw_list)
        return None

    def raw_bytes_list(self):
        """返回底层 UTF-8 字节名称列表浅拷贝（仅在无缺失占位符且未物化时直通），防止外部篡改缓存。"""
        if self._array is not None:
            return None
        if self._raw_bytes_list is None and self._lazy_bytes_loader is not None:
            loaded = self._lazy_bytes_loader()
            self._lazy_bytes_loader = None
            if loaded is not None:
                self._raw_bytes_list = loaded
                self._raw_bytes_clean = None
        if self._raw_bytes_list is not None and self._raw_bytes_is_clean():
            return list(self._raw_bytes_list)
        return None

    def __copy__(self):
        return LazyNameArray(
            self.tolist(),
            self._idx_values.copy(),
            self._prefix,
            verified_str_list=True,
        )

    def __deepcopy__(self, memo):
        return self.__copy__()

    def __reduce_ex__(self, protocol):
        # 序列化前按标准名称列表物化，避免携带不可 pickle 的延迟加载闭包
        return (LazyNameArray, (self.tolist(), self._idx_values.copy(), self._prefix))


def _rows_for(data: Dict, table_name: str):
    table = data.get(table_name)
    seg_prefix = f"{table_name}::"
    seg_tables = [tbl for k, tbl in data.items() if isinstance(k, str) and k.startswith(seg_prefix) and tbl]
    if not table and not seg_tables:
        return {}, []
    if not seg_tables:
        columns = {str(name): pos for pos, name in enumerate(table.get("header_list", []))}
        return columns, EFileTableRows(table.get("rows", []), columns)
    all_tables = ([table] if table else []) + seg_tables
    merged_hdr: List[str] = []
    hdr_set = set()
    for tbl in all_tables:
        for col in tbl.get("header_list", []):
            cs = str(col)
            if cs not in hdr_set:
                hdr_set.add(cs)
                merged_hdr.append(cs)
    columns = {name: pos for pos, name in enumerate(merged_hdr)}
    merged_rows: List[List[Any]] = []
    for tbl in all_tables:
        t_hdr = [str(c) for c in tbl.get("header_list", [])]
        t_rows = tbl.get("rows", [])
        if t_hdr == merged_hdr:
            merged_rows.extend(list(r) for r in t_rows)
        else:
            pos_map = [t_hdr.index(c) if c in t_hdr else -1 for c in merged_hdr]
            for r in t_rows:
                merged_rows.append([r[p] if 0 <= p < len(r) else "" for p in pos_map])
    return columns, EFileTableRows(merged_rows, columns)


def _cell(row, col, default=""):
    if col is None or col >= len(row):
        return default
    value = row[col]
    return default if value in (None, "") else value


def _float_cell(row, col, default: float = 0.0) -> float:
    return float(_cell(row, col, default))


def _int_cell(row, col, default: int = 0) -> int:
    return int(float(_cell(row, col, default)))


def _float_column(table_rows, columns, attr: str, default: float = 0.0) -> np.ndarray:
    col = columns.get(attr)
    n = len(table_rows)
    if col is None or n == 0:
        return np.full(n, float(default), dtype=np.float64) if n else np.empty(0, dtype=np.float64)
    if hasattr(table_rows, "float_column"):
        return table_rows.float_column(col, default)
    if hasattr(table_rows, "raw_column"):
        return table_rows.raw_column(col, default).astype(np.float64, copy=False)
    values = [None] * n
    _miss_t = ("", "-", "--", "n/a", "na", "none", "null", "nan")
    for i in range(n):
        row = table_rows[i]
        if col >= len(row):
            values[i] = default
        else:
            v = row[col]
            if v is None or (isinstance(v, str) and v.strip().lower() in _miss_t):
                values[i] = default
            else:
                values[i] = float(v)
    return np.asarray(values, dtype=np.float64)


def _int_column(table_rows, columns, attr: str, default: int = 0) -> np.ndarray:
    col = columns.get(attr)
    n = len(table_rows)
    if col is None or n == 0:
        return np.full(n, float(default), dtype=np.float64) if n else np.empty(0, dtype=np.float64)
    if hasattr(table_rows, "int_column"):
        return table_rows.int_column(col, default)
    if hasattr(table_rows, "raw_column"):
        return (
            table_rows.raw_column(col, default)
            .astype(np.float64, copy=False)
            .astype(np.int64, copy=False)
            .astype(np.float64)
        )
    values = [None] * n
    _miss_t = ("", "-", "--", "n/a", "na", "none", "null", "nan")
    for i in range(n):
        row = table_rows[i]
        if col >= len(row):
            values[i] = default
        else:
            v = row[col]
            if v is None or (isinstance(v, str) and v.strip().lower() in _miss_t):
                values[i] = default
            else:
                values[i] = int(float(v))
    return np.asarray(values, dtype=np.float64)


def _code_value(value, mapping: Dict[str, int], default_label: str) -> int:
    if value in (None, ""):
        return mapping[default_label]
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    text = str(value).strip()
    hit = mapping.get(text.upper())
    if hit is not None:
        return hit
    # 兼容 E 文件数组快路径中以数字字符串（如 "2" / "3" / "2.0"）表示的合法枚举编码
    try:
        num = float(text)
    except ValueError:
        return mapping[default_label]
    if math.isfinite(num) and num.is_integer():
        code_int = int(num)
        if code_int in mapping.values():
            return code_int
    return mapping[default_label]


def _preload_numeric_columns(table_rows, columns, attrs) -> None:
    """批量预加载表内存在的数值列（底层为二进制块时单次 C 解析）。"""
    if not table_rows or not hasattr(table_rows, "preload_numeric_columns"):
        return
    col_indices = [columns[attr] for attr in attrs if attr in columns]
    if col_indices:
        table_rows.preload_numeric_columns(col_indices)


def _code_column(table_rows, columns, attr: str, mapping: Dict[str, int], default_label: str) -> np.ndarray:
    col = columns.get(attr)
    n = len(table_rows)
    default = mapping[default_label]
    if col is None or n == 0:
        return np.full(n, float(default), dtype=np.float64) if n else np.empty(0, dtype=np.float64)
    if hasattr(table_rows, "flat_bytes_column"):
        flat_bytes = table_rows.flat_bytes_column(col)
        if flat_bytes is not None:
            first = flat_bytes[0]
            if flat_bytes.count(first) == n:
                return np.full(
                    n,
                    float(_code_value(first.decode("utf8"), mapping, default_label)),
                    dtype=np.float64,
                )
            val_map = {
                tok: float(_code_value(tok.decode("utf8"), mapping, default_label))
                for tok in dict.fromkeys(flat_bytes)
            }
            return np.fromiter(map(val_map.__getitem__, flat_bytes), dtype=np.float64, count=n)
    if hasattr(table_rows, "flat_str_column"):
        flat_tokens = table_rows.flat_str_column(col)
        if flat_tokens is not None:
            # 仅对列中极少数唯一字符串做一次归一化映射，避免数万次重复 .upper() 与类型判断
            val_map = {tok: float(_code_value(tok, mapping, default_label)) for tok in dict.fromkeys(flat_tokens)}
            return np.fromiter(map(val_map.__getitem__, flat_tokens), dtype=np.float64, count=n)
    if hasattr(table_rows, "raw_column"):
        raw = table_rows.raw_column(col, default_label)
        raw_list = raw.tolist()
        val_map = {tok: float(_code_value(tok, mapping, default_label)) for tok in dict.fromkeys(raw_list)}
        return np.fromiter(map(val_map.__getitem__, raw_list), dtype=np.float64, count=n)
    return np.asarray(
        [_code_value(_cell(row, col, default_label), mapping, default_label) for row in table_rows],
        dtype=np.float64,
    )


def _names_from_rows(table_rows, columns, prefix: str, idx_values: np.ndarray) -> np.ndarray:
    name_col = columns.get("name")
    if name_col is None:
        if hasattr(table_rows, "raw_column"):
            return LazyNameArray(None, idx_values, prefix)
        return np.asarray([f"{prefix}_{int(idx)}" for idx in idx_values], dtype=object)
    if hasattr(table_rows, "lazy_name_loaders"):
        loaders = table_rows.lazy_name_loaders(name_col)
        if loaders is not None:
            str_loader, bytes_loader = loaders
            return LazyNameArray(
                None,
                idx_values,
                prefix,
                lazy_str_loader=str_loader,
                lazy_bytes_loader=bytes_loader,
            )
    if hasattr(table_rows, "flat_str_column"):
        flat_names = table_rows.flat_str_column(name_col)
        if flat_names is not None:
            return LazyNameArray(flat_names, idx_values, prefix, verified_str_list=True)
    if hasattr(table_rows, "raw_column"):
        raw = table_rows.raw_column(name_col, "")
        return LazyNameArray(raw, idx_values, prefix)
    return np.asarray(
        [
            str(_cell(row, name_col, "") or f"{prefix}_{int(idx_values[pos])}")
            for pos, row in enumerate(table_rows)
        ],
        dtype=object,
    )


def _base_from_rows(data: Dict) -> Tuple[float, float, float, float, float]:
    block_name = "Model"
    columns, table_rows = _rows_for(data, block_name)
    if not table_rows:
        block_name = "PowerBase"
        columns, table_rows = _rows_for(data, block_name)
    if not table_rows:
        raise RuntimeError("E file must define <Model> with p_base, u_unit, p_unit, and i_unit")
    row = table_rows[0]
    if "p_base" not in columns:
        raise RuntimeError(f"E file <{block_name}> must define p_base")
    p_base = float(_cell(row, columns["p_base"], 0.0))
    if not math.isfinite(p_base) or p_base <= 0.0:
        raise RuntimeError(f"Invalid p_base in <{block_name}>: {p_base}")

    def unit_or_legacy_scale(unit_attr: str, scale_attr: str, mapping, default_unit: str) -> float:
        if unit_attr in columns:
            unit = str(_cell(row, columns[unit_attr], default_unit)).strip()
            if unit not in mapping:
                allowed = "/".join(mapping.keys())
                raise RuntimeError(f"Invalid {unit_attr} in <{block_name}>: {unit!r}; expected one of {allowed}")
            return float(mapping[unit])
        if scale_attr not in columns:
            raise RuntimeError(f"E file <{block_name}> must define p_base, u_unit, p_unit, and i_unit")
        value = float(_cell(row, columns[scale_attr], 0.0))
        if not math.isfinite(value) or value <= 0.0:
            raise RuntimeError(f"Invalid {scale_attr} in <{block_name}>: {value}")
        return value

    u_scale = unit_or_legacy_scale("u_unit", "u_scale", _U_UNIT_TO_SCALE, "kV")
    p_scale = unit_or_legacy_scale("p_unit", "p_scale", _P_UNIT_TO_SCALE, "kW")
    i_scale = unit_or_legacy_scale("i_unit", "i_scale", _I_UNIT_TO_SCALE, "kA")
    return p_base, u_scale, p_scale, i_scale, p_base / p_scale


def _scale_by_node(node_values: np.ndarray, scales_by_idx: Dict[int, float]) -> np.ndarray:
    nodes = np.asarray(node_values, dtype=np.int64)
    n = int(nodes.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    getter = scales_by_idx.get
    return np.fromiter((getter(node, 1.0) for node in nodes.tolist()), dtype=np.float64, count=n)


def _current_scale_by_node(node_ids, voltage_bases, power_base_kW, i_scale, *, ac=False):
    """Compute unit bases by column, preserving scalar operation order.

    The dictionary is local to input conversion, including last-row-wins for
    duplicate IDs. No network or result is retained across calls.
    """
    voltage = np.abs(np.asarray(voltage_bases, dtype=np.float64))
    factor = 1000.0 * math.sqrt(3.0) if ac else 1000.0
    valid_v = np.isfinite(voltage) & (voltage > 1e-12)
    current = np.divide(
        power_base_kW, factor * voltage, out=np.zeros_like(voltage),
        where=valid_v,
    )
    current *= i_scale
    return dict(zip(map(int, np.asarray(node_ids).tolist()), current.tolist()))


class _DenseNodeFloatLookup:
    """稠密节点 ID 到浮点值的向量化查表结构，兼容字典 .get() 接口。"""

    __slots__ = ("_values", "_present", "_default")

    def __init__(self, values: np.ndarray, present: np.ndarray, default: float = 0.0):
        self._values = values
        self._present = present
        self._default = float(default)

    def get(self, node_id, default=None):
        try:
            idx = int(node_id)
        except (TypeError, ValueError):
            return default
        if 0 <= idx < self._values.size and self._present[idx]:
            return float(self._values[idx])
        return default

    def lookup_array(self, node_values: np.ndarray, default: float = 0.0) -> np.ndarray:
        nodes = np.asarray(node_values, dtype=np.int64)
        n = int(nodes.size)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        out = np.full(n, float(default), dtype=np.float64)
        in_range = (nodes >= 0) & (nodes < self._values.size)
        if np.any(in_range):
            valid_nodes = nodes[in_range]
            present = self._present[valid_nodes]
            if np.all(present):
                out[in_range] = self._values[valid_nodes]
            elif np.any(present):
                hit_pos = np.flatnonzero(in_range)[present]
                out[hit_pos] = self._values[valid_nodes[present]]
        return out


def _build_node_float_lookup(node_ids: np.ndarray, values: np.ndarray, default: float = 0.0):
    """构建节点 ID 到浮点基准值的快速查找表（保留重复 ID 后行覆盖语义）。"""
    ids = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(ids.size)
    if n == 0:
        return _DenseNodeFloatLookup(np.empty(0, dtype=np.float64), np.empty(0, dtype=bool), default)
    min_id = int(ids.min())
    max_id = int(ids.max())
    if min_id >= 0 and max_id <= max(4 * n, 65536):
        dense = np.full(max_id + 1, float(default), dtype=np.float64)
        present = np.zeros(max_id + 1, dtype=bool)
        dense[ids] = vals
        present[ids] = True
        return _DenseNodeFloatLookup(dense, present, default)
    return dict(zip(ids.tolist(), vals.tolist()))


def _raw_vbase_by_node(node_values: np.ndarray, raw_vbase_by_idx) -> np.ndarray:
    if isinstance(raw_vbase_by_idx, _DenseNodeFloatLookup):
        return raw_vbase_by_idx.lookup_array(node_values, 0.0)
    nodes = np.asarray(node_values, dtype=np.int64)
    n = int(nodes.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    getter = raw_vbase_by_idx.get
    return np.fromiter((getter(node, 0.0) for node in nodes.tolist()), dtype=np.float64, count=n)


def _assign_power_if_present(out: np.ndarray, col: int, table_rows, columns, attr: str, p_base: float) -> None:
    if attr in columns:
        out[:, col] = _float_column(table_rows, columns, attr) / p_base


def _assign_current_if_present(
    out: np.ndarray,
    col: int,
    table_rows,
    columns,
    attr: str,
    node_values: np.ndarray,
    current_scale_by_node: Dict[int, float],
) -> None:
    if attr not in columns:
        return
    if callable(current_scale_by_node):
        current_scale_by_node = current_scale_by_node()
    scales = _scale_by_node(node_values.astype(np.int64, copy=False), current_scale_by_node)
    raw = _float_column(table_rows, columns, attr)
    out[:, col] = np.divide(raw, scales, out=np.zeros_like(raw), where=np.abs(scales) > 1e-12)


def _voltage_set_column(table_rows, columns, attr: str, node_values: np.ndarray, raw_vbase_by_idx: Dict[int, float]) -> np.ndarray:
    if attr not in columns:
        return np.ones(len(table_rows), dtype=np.float64)
    # 缺失值读作 NaN 并直接回填标幺 1.0，避免按 1.0 kV 除以 vbase 产生 1/vbase 的错误标幺电压
    raw = _float_column(table_rows, columns, attr, np.nan)
    raw_vbase = _raw_vbase_by_node(node_values.astype(np.int64, copy=False), raw_vbase_by_idx)
    valid = np.isfinite(raw) & (np.abs(raw_vbase) > 1e-12)
    return np.divide(raw, raw_vbase, out=np.ones_like(raw, dtype=np.float64), where=valid)


def _value(obj, attr: str, default=0.0):
    value = getattr(obj, attr, default)
    return default if value in (None, "") else value


def _float_value(obj, attr: str, default: float = 0.0) -> float:
    return float(_value(obj, attr, default))


def _int_value(obj, attr: str, default: int = 0) -> int:
    return int(float(_value(obj, attr, default)))


def _has_value(devices, attr: str) -> bool:
    return any(getattr(dev, attr, None) not in (None, "") for dev in devices)


def _fill_float_column_if_present(out: np.ndarray, devices, col: int, attr: str) -> None:
    if not _has_value(devices, attr):
        return
    for row, dev in enumerate(devices):
        out[row, col] = _float_value(dev, attr)


def _name_array(devices, prefix: str) -> np.ndarray:
    return np.asarray(
        [str(getattr(dev, "name", "") or f"{prefix}_{_int_value(dev, 'idx', pos)}") for pos, dev in enumerate(devices)],
        dtype=object,
    )


def _first_present_float_column(table_rows, columns, aliases, default: float = np.nan) -> Optional[np.ndarray]:
    """按别名优先顺序提取第一个存在于 E 文件表头的数值列；全部不存在时返回 None。"""
    for attr in aliases:
        if attr in columns:
            return _float_column(table_rows, columns, attr, default)
    return None


def _extract_device_limits_from_rows(
    table_rows,
    columns,
    *,
    p_base: float,
    v_node_values: Optional[np.ndarray] = None,
    raw_vbase_by_idx=None,
    i_node_values: Optional[np.ndarray] = None,
    current_scale_by_node=None,
    extra_specs=(),
) -> Dict[str, np.ndarray]:
    """从 E 文件设备表提取可选的状态限值列并统一转换到标幺值（未配置任何限值列时返回空字典）。"""
    if not table_rows or not columns:
        return {}
    limits: Dict[str, np.ndarray] = {}

    # 功率类限值（按 p_base 标幺化）
    power_specs = (
        ("p_min", ("p_min", "pmin")),
        ("p_max", ("p_max", "pmax")),
        ("q_min", ("q_min", "qmin")),
        ("q_max", ("q_max", "qmax")),
        ("s_max", ("s_max", "smax", "rate_a", "rated_capacity")),
    )
    for key, aliases in power_specs:
        raw = _first_present_float_column(table_rows, columns, aliases, np.nan)
        if raw is not None and np.any(np.isfinite(raw)):
            limits[key] = raw / float(p_base)

    # 电压类限值（按关联节点 raw_vbase 标幺化）
    if v_node_values is not None and raw_vbase_by_idx is not None:
        v_scales = None
        for key, aliases in (("v_min", ("v_min", "vmin")), ("v_max", ("v_max", "vmax"))):
            raw = _first_present_float_column(table_rows, columns, aliases, np.nan)
            if raw is not None and np.any(np.isfinite(raw)):
                if v_scales is None:
                    v_scales = _raw_vbase_by_node(np.asarray(v_node_values, dtype=np.int64), raw_vbase_by_idx)
                scaled = np.full_like(raw, np.nan)
                ok = np.isfinite(raw) & (np.abs(v_scales) > 1e-12)
                if np.any(ok):
                    scaled[ok] = raw[ok] / v_scales[ok]
                limits[key] = scaled

    # 电流类限值（按关联节点电流基准标幺化）
    if i_node_values is not None and current_scale_by_node is not None:
        i_scales = None
        for key, aliases in (("i_min", ("i_min", "imin")), ("i_max", ("i_max", "imax", "rated_current"))):
            raw = _first_present_float_column(table_rows, columns, aliases, np.nan)
            if raw is not None and np.any(np.isfinite(raw)):
                if i_scales is None:
                    scale_map = current_scale_by_node() if callable(current_scale_by_node) else current_scale_by_node
                    i_scales = _scale_by_node(np.asarray(i_node_values, dtype=np.int64), scale_map)
                scaled = np.full_like(raw, np.nan)
                ok = np.isfinite(raw) & (np.abs(i_scales) > 1e-12)
                if np.any(ok):
                    scaled[ok] = raw[ok] / i_scales[ok]
                limits[key] = scaled

    # 扩展专用列（如 DCAC 分侧限值）
    for spec in extra_specs:
        key, aliases, kind, node_vals, ref_lookup = spec
        raw = _first_present_float_column(table_rows, columns, aliases, np.nan)
        if raw is None or not np.any(np.isfinite(raw)):
            continue
        if kind == "p":
            limits[key] = raw / float(p_base)
        elif kind == "v" and node_vals is not None and ref_lookup is not None:
            v_scales = _raw_vbase_by_node(np.asarray(node_vals, dtype=np.int64), ref_lookup)
            scaled = np.full_like(raw, np.nan)
            ok = np.isfinite(raw) & (np.abs(v_scales) > 1e-12)
            if np.any(ok):
                scaled[ok] = raw[ok] / v_scales[ok]
            limits[key] = scaled
        elif kind == "i" and node_vals is not None and ref_lookup is not None:
            scale_map = ref_lookup() if callable(ref_lookup) else ref_lookup
            i_scales = _scale_by_node(np.asarray(node_vals, dtype=np.int64), scale_map)
            scaled = np.full_like(raw, np.nan)
            ok = np.isfinite(raw) & (np.abs(i_scales) > 1e-12)
            if np.any(ok):
                scaled[ok] = raw[ok] / i_scales[ok]
            limits[key] = scaled
    return limits


def _extract_device_limits_from_objects(
    devices,
    *,
    extra_alias_map=(),
) -> Dict[str, np.ndarray]:
    """从已标幺化的内存设备对象列表提取可选的状态限值字典。"""
    if not devices:
        return {}
    specs = (
        ("v_min", ("v_min", "vmin")),
        ("v_max", ("v_max", "vmax")),
        ("p_min", ("p_min", "pmin")),
        ("p_max", ("p_max", "pmax")),
        ("q_min", ("q_min", "qmin")),
        ("q_max", ("q_max", "qmax")),
        ("s_max", ("s_max", "smax", "rate_a", "rated_capacity")),
        ("i_min", ("i_min", "imin")),
        ("i_max", ("i_max", "imax", "rated_current")),
        *extra_alias_map,
    )
    limits: Dict[str, np.ndarray] = {}
    for key, aliases in specs:
        found = False
        for attr in aliases:
            if _has_value(devices, attr):
                arr = np.asarray([_float_value(dev, attr, np.nan) for dev in devices], dtype=np.float64)
                if np.any(np.isfinite(arr)):
                    limits[key] = arr
                    found = True
                    break
        if found:
            continue
    return limits
