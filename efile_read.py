import io
import re
import threading
import weakref
from pathlib import Path

import numpy as np

from paths import resolve_project_file


_QUOTED_SPLIT_RE = re.compile(r"\s+(?=(?:[^']*'[^']*')*[^']*$)")
_LV_BLOCK_TAG_RE = re.compile(r"^(.*?)\s+lv\s*=\s*(\d+)\s*$")
_LV_BLOCK_TAG_RE_B = re.compile(rb"^(.*?)\s+lv\s*=\s*(\d+)\s*$")


def _normalize_efile_table_tag(raw_tag: str):
    """剥离块标签中的 `lv=N` 与 `::suffix` 分段后缀，返回 `(base_table_name, lv)`。"""
    s = str(raw_tag).strip()
    lv = 0
    m_lv = _LV_BLOCK_TAG_RE.match(s)
    if m_lv:
        s = m_lv.group(1).strip()
        try:
            lv = int(m_lv.group(2))
        except ValueError:
            lv = 0
    if "::" in s:
        s = s.split("::", 1)[0].strip()
    return s, lv


def _normalize_efile_table_tag_bytes(raw_tag: bytes):
    """字节版块标签归并：剥离 `lv=N` 与 `::suffix` 分段后缀，返回 `(base_table_bytes, lv)`。"""
    s = raw_tag.strip()
    lv = 0
    m_lv = _LV_BLOCK_TAG_RE_B.match(s)
    if m_lv:
        s = m_lv.group(1).strip()
        lv = int(m_lv.group(2))
    if b"::" in s:
        s = s.split(b"::", 1)[0].strip()
    return s, lv


_MISSING_CELL_TOKENS = frozenset({"", "-", "--", "—", "none", "null", "n/a", "na"})
_SPECIAL_FLOAT_TOKENS = frozenset({"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})


_STRICT_INT_RE = re.compile(r"^[+-]?\d+$")
_STRICT_FLOAT_RE = re.compile(r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")
_STRING_NAME_COLS = frozenset(
    {
        "name",
        "device_name",
        "dev_name",
        "bus_name",
        "t1_name",
        "t2_name",
        "parent_name",
        "parent_type",
        "dev_type",
        "station",
        "station_name",
        "substation",
        "area_name",
        "zone_name",
    }
)


def _looks_numeric_cell(value):
    if not isinstance(value, str) or not value:
        return False
    s = value.strip()
    if not s:
        return False
    if _STRICT_INT_RE.match(s) or _STRICT_FLOAT_RE.match(s):
        return True
    return s.lower() in _SPECIAL_FLOAT_TOKENS


def _numeric_cell_kind(value):
    if not isinstance(value, str) or not value:
        return None
    s = value.strip()
    if not s:
        return None
    if _STRICT_INT_RE.match(s):
        return int
    if _STRICT_FLOAT_RE.match(s) or s.lower() in _SPECIAL_FLOAT_TOKENS:
        return float
    return None


def _safe_int_cell(value):
    if isinstance(value, str):
        if "_" in value:
            return value
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value
    return value


def _safe_float_cell(value):
    if isinstance(value, str):
        if "_" in value:
            return value
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _identity_cell(value):
    return value


def _split_data_row(text):
    """Split one E-file data row, preserving spaces inside paired single or double quotes.

    仅在 token 起始处遇到引号、且闭合引号后紧邻空白或行尾时将其识别为带引号字段，
    避免名称中的撇号（如 O'Brien / Bus'1）破坏列边界或吞并后续字段。
    """
    if "'" not in text and '"' not in text:
        return text.split()
    stripped = text.strip()
    if not stripped:
        return []
    tokens = []
    n_len = len(stripped)
    i = 0
    while i < n_len:
        while i < n_len and stripped[i].isspace():
            i += 1
        if i >= n_len:
            break
        ch = stripped[i]
        if ch in ("'", '"'):
            # 向后查找最近的“闭合引号后紧邻空白或行尾”位置
            q = ch
            j = i + 1
            closed_pos = -1
            while j < n_len:
                if stripped[j] == q and (j + 1 == n_len or stripped[j + 1].isspace()):
                    closed_pos = j
                    break
                j += 1
            if closed_pos >= 0:
                tokens.append(stripped[i : closed_pos + 1])
                i = closed_pos + 1
                continue
            # 未找到合法成对闭合引号，退化为常规空白切分当前 token
        start = i
        while i < n_len and not stripped[i].isspace():
            i += 1
        tokens.append(stripped[start:i])
    return tokens


def _convert_cell(value):
    """Convert E-file scalar text to int/float only when it is numeric-like."""
    if not isinstance(value, str):
        return value
    if not value or "_" in value:
        return value
    first = value[0]
    if first not in "+-.0123456789":
        if value.strip().lower() in _SPECIAL_FLOAT_TOKENS:
            try:
                return float(value)
            except ValueError:
                return value
        return value
    if "." in value or "e" in value or "E" in value:
        try:
            return float(value)
        except ValueError:
            return value
    try:
        return int(value)
    except ValueError:
        if value.strip().lower() in _SPECIAL_FLOAT_TOKENS:
            try:
                return float(value)
            except ValueError:
                return value
        return value


class SingletonType(type):
    _instance_lock = threading.Lock()
    _instance_ref = weakref.WeakValueDictionary()

    def __call__(cls, *args, **kwargs):
        instance = cls._instance_ref.get(cls)
        if instance is None:
            with SingletonType._instance_lock:
                instance = cls._instance_ref.get(cls)
                if instance is None:
                    instance = super(SingletonType, cls).__call__(*args, **kwargs)
                    cls._instance_ref[cls] = instance
        return instance

class EBlock(object):
    """Represents a block."""
    __slots__ = ("name", "header_list", "data")

    def __init__(self, name):
        """Constructor
        :type name: str
        """
        self.name = name
        self.header_list = []
        self.data = []

    def AddRow(self, attr_list):
        """
        :type attr_list: ['attr1','attr2',...]
        """
        header = self.header_list
        n_attr = len(attr_list)
        n_hdr = len(header)
        if n_attr > n_hdr:
            raise TypeError(f'attr_list length {n_attr} {attr_list} exceeds header_list {header} length {n_hdr}')
        if n_attr < n_hdr:
            # 与 _read_efile_rows 对齐：尾部缺省列自动补空串而非直接崩抛
            padded = list(attr_list) + [""] * (n_hdr - n_attr)
            self.data.append(dict(zip(header, padded)))
        else:
            self.data.append(dict(zip(header, attr_list)))
    
    def to_dict(self):
        return {'table_name':self.name,'header_list':self.header_list,'data':self.data}

cond_operators = {
    'eq': lambda a,b: a == b,
    'gt': lambda a,b: a > b,
    'lt': lambda a,b: a < b,
    'gte': lambda a,b: a >= b,
    'lte': lambda a,b: a <= b,
    'neq': lambda a,b: a != b
}

class EBook():
    """Represents a book."""

    # _write_lock = threading.Lock()
    def __init__(self, input):
        """Constructor
        :type name: str
        """
        self.data = {}
        if isinstance(input,str) or isinstance(input,Path):
            self.file_path = input
            self._read_file_(self.file_path)
        else:
            self._read_dict_(input)

        
    def _read_file_(self, file_path):
        file_path = resolve_project_file(file_path)
        data = self.data
        block_read = None
        split_data_row = _split_data_row
        def _commit_block(blk: EBlock) -> None:
            existing = data.get(blk.name)
            if existing is None:
                data[blk.name] = blk
                return
            # 与 _read_efile_rows 保持同名块合并语义一致，禁止静默覆盖前面同名块数据；
            # 若后续块新增列，同步给旧行补齐默认空值防止写出/读取触发 KeyError。
            added_cols = [col for col in blk.header_list if col not in existing.header_list]
            if added_cols:
                existing.header_list.extend(added_cols)
                for old_r in existing.data:
                    for c_new in added_cols:
                        old_r.setdefault(c_new, "")
            if existing.header_list:
                for new_r in blk.data:
                    for c_ex in existing.header_list:
                        new_r.setdefault(c_ex, "")
            existing.data.extend(blk.data)

        # efile 解析：绝大多数文件没有带空格的引号字段，优先走 str.split 快路径；自动剥离 UTF-8 BOM 并跳过 // 注释。
        with open(file_path, mode='rt', encoding='utf-8-sig') as fp:
            for idx, line in enumerate(fp):
                line = line.strip()
                if not line or line.startswith('//'):  # empty or comment line
                    continue
                first = line[0]
                if first == '<':
                    if line.startswith('</'):  # block end
                        if block_read is None:
                            raise SyntaxError(f"Unexpected closing tag at line {idx + 1} {line} in {file_path}")
                        close_name = line[2:-1].strip() if line.endswith('>') else line[2:].strip()
                        close_base = close_name.split("::", 1)[0].split()[0] if close_name else ""
                        block_base = (
                            block_read.name.split("::", 1)[0].split()[0]
                            if block_read.name.strip()
                            else block_read.name
                        )
                        if not close_base or close_base == block_base:
                            _commit_block(block_read)
                            block_read = None
                        continue
                    if not line.endswith('>'):
                        raise SyntaxError(f"Unclosed block tag at line {idx + 1} {line} in {file_path}")
                    if block_read is not None:
                        _commit_block(block_read)
                    block_read = EBlock(line[1:-1])
                elif first == '@':  # header
                    if block_read is None:
                        raise SyntaxError(f"Header outside block at line {idx + 1} in {file_path}")
                    # 同块已有数据行后再次遇到 @ 新表头时，先提交旧分段并开启同名新分段，防止列错位
                    if block_read.data:
                        cur_name = block_read.name
                        _commit_block(block_read)
                        block_read = EBlock(cur_name)
                    block_read.header_list = line[1:].split()
                elif first == '#':
                    if block_read is None:
                        raise SyntaxError(f"Data row outside block at line {idx + 1} in {file_path}")
                    block_read.AddRow(split_data_row(line[1:]))
                else:
                    raise SyntaxError(f"Invalid row at line {idx + 1} {line} in {file_path}")
        if block_read is not None:
            _commit_block(block_read)
    
    def _tab_name_check(self, tab_name):
        if not self.data.get(tab_name, None):
            raise ValueError(f"Not found table {tab_name}")
        
    def to_dict(self):
        data_dict = {}
        for key, block in self.data.items():
            base_key, lv_val = _normalize_efile_table_tag(str(key))
            raw_blk = block.to_dict()
            blk_dict = {
                'table_name': base_key,
                'header_list': list(raw_blk.get('header_list', [])),
                'data': [dict(r) for r in raw_blk.get('data', [])],
                'lv': lv_val,
            }
            existing = data_dict.get(base_key)
            if existing is None:
                data_dict[base_key] = blk_dict
            else:
                # 合并同名电压等级分块，避免后块静默覆盖前块数据
                ex_hdr = list(existing.get('header_list', []))
                new_hdr = list(blk_dict.get('header_list', []))
                added_cols = [c for c in new_hdr if c not in ex_hdr]
                if added_cols:
                    ex_hdr.extend(added_cols)
                    for old_r in existing.get('data', []):
                        for c_new in added_cols:
                            old_r.setdefault(c_new, "")
                existing['header_list'] = ex_hdr
                merged_new_rows = []
                for new_r in blk_dict.get('data', []):
                    row_copy = dict(new_r)
                    for c_ex in ex_hdr:
                        row_copy.setdefault(c_ex, "")
                    merged_new_rows.append(row_copy)
                existing.setdefault('data', []).extend(merged_new_rows)
                existing['lv'] = max(int(existing.get('lv', 0)), int(lv_val))
        return data_dict

    def _read_dict_(self, data_dict):
        for key, v in data_dict.items():
            self.data[key] = EBlock(key)
            # 取全部行字典键的保序并集，防止首行缺失的可选列在后续行中被静默丢弃
            header = []
            seen = set()
            for d in v:
                for col in d.keys():
                    if col not in seen:
                        seen.add(col)
                        header.append(col)
            self.data[key].header_list = header
            for d in v:
                self.data[key].AddRow([d.get(col, "") for col in header])

    @staticmethod
    def _format_efile_cell(val) -> str:
        if val is None:
            return "-"
        # 剥离单元格内的换行符，避免单条 E-file 记录被截断成多行导致回读 SyntaxError
        text = str(val).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
        if text == "":
            return "-"
        if len(text) >= 2 and text[0] == "'" and text[-1] == "'" and "'" not in text[1:-1]:
            return text
        if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and '"' not in text[1:-1] and "'" not in text[1:-1]:
            # 已成对双引号包裹的字段规范化为单引号，避免往返重复嵌套外层引号
            return "'" + text[1:-1] + "'"
        if any(ch.isspace() for ch in text) or "'" in text or '"' in text or text.startswith("#") or text.startswith("//"):
            return "'" + text.replace("'", "_") + "'"
        return text

    def apply_to_file(self, file_path=None, *, encoding: str = 'utf-8'):
        """将当前内容写入文件（默认统一使用 UTF-8，与读取路径编码一致；空值写 '-'、含空白加单引号转义）。"""
        if file_path:
            write_file_path = file_path
        else:
            write_file_path = self.file_path
        with open(write_file_path, mode='w', encoding=encoding) as fp:
            parts = []
            for e in self.data.values():
                parts.append('<' + e.name + '>\n')
                parts.append('@ ' + '\t'.join(e.header_list) + '\n')
                for row in e.data:
                    parts.append('# ' + '\t'.join(self._format_efile_cell(row.get(col, "")) for col in e.header_list) + '\n')
                close_tag = e.name.split()[0] if str(e.name).strip() else str(e.name)
                parts.append('</' + close_tag + '>\n')
            fp.write(''.join(parts))


class _FlatTableRows:
    """Lazy row view backed by flat tokens or raw UTF-8 bytes from bulk block parsing.

    Column readers (EFileTableRows) either load all numeric columns in one C++
    ``np.loadtxt`` pass from ``_raw_bytes`` or slice ``tokens[col + 1 :: stride]``
    directly without constructing per-row Python lists. Any row-level iteration
    or indexing materializes standard mutable Python row lists once and releases
    the backing buffers so in-place callers (e.g. contingency mutation) stay exact.
    """

    __slots__ = ("_tokens", "_raw_bytes", "_bytes_tokens", "_stride", "_nrows", "_rows")

    def __init__(self, tokens, stride: int, nrows: int, *, raw_bytes=None):
        self._tokens = tokens
        self._raw_bytes = raw_bytes
        self._bytes_tokens = None
        self._stride = int(stride)
        self._nrows = int(nrows)
        self._rows = None

    def _ensure_bytes_tokens(self):
        if self._rows is not None:
            return None
        btoks = self._bytes_tokens
        if btoks is not None:
            return btoks
        if self._raw_bytes is None:
            return None
        btoks = self._raw_bytes.split()
        stride = self._stride
        nrows = self._nrows
        if len(btoks) != nrows * stride or btoks[0::stride].count(b"#") != nrows:
            self._materialize()
            return None
        self._bytes_tokens = btoks
        return btoks

    def _materialize(self):
        rows = self._rows
        if rows is None:
            tokens = self._tokens
            stride = self._stride
            if tokens is not None:
                rows = [tokens[i + 1 : i + stride] for i in range(0, self._nrows * stride, stride)]
            elif self._raw_bytes is not None:
                text = self._raw_bytes.decode("utf8")
                raw_tokens = text.split()
                if len(raw_tokens) == self._nrows * stride and raw_tokens[0::stride].count("#") == self._nrows:
                    rows = [raw_tokens[i + 1 : i + stride] for i in range(0, self._nrows * stride, stride)]
                else:
                    rows = []
                    for raw_line in text.splitlines():
                        line = raw_line.strip()
                        if not line or line[0] != "#":
                            continue
                        rows.append(line[1:].split())
            else:
                rows = []
            self._rows = rows
            self._tokens = None
            self._raw_bytes = None
            self._bytes_tokens = None
        return rows

    def load_numeric_columns(self, col_indices):
        """对二进制原始块一次性批量调用 NumPy C 解析器读取多个数值列。"""
        if self._rows is not None or self._raw_bytes is None or self._nrows < 64 or not col_indices:
            return None
        usecols = tuple(int(c) + 1 for c in col_indices)
        if any(u <= 0 or u >= self._stride for u in usecols):
            return None
        try:
            arr = np.loadtxt(
                io.BytesIO(self._raw_bytes),
                comments=None,
                usecols=usecols,
                dtype=np.float64,
                ndmin=2,
            )
        except ValueError:
            return None
        if arr.shape != (self._nrows, len(usecols)):
            return None
        return arr

    def column_bytes_tokens(self, col: int):
        """按需返回单列原始 bytes token 列表（不解码 UTF-8）。"""
        if self._rows is not None:
            return None
        col_idx = int(col)
        if col_idx < 0 or col_idx + 1 >= self._stride:
            return None
        btoks = self._ensure_bytes_tokens()
        if btoks is None:
            return None
        return btoks[col_idx + 1 :: self._stride]

    def column_tokens(self, col: int):
        if self._rows is not None:
            return None
        col_idx = int(col)
        if col_idx < 0 or col_idx + 1 >= self._stride:
            return None
        if self._tokens is not None:
            return self._tokens[col_idx + 1 :: self._stride]
        col_b = self.column_bytes_tokens(col_idx)
        if col_b is None:
            return None
        if not col_b:
            return []
        return b"\n".join(col_b).decode("utf8").split("\n")

    def __len__(self) -> int:
        return len(self._rows) if self._rows is not None else self._nrows

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self):
        return iter(self._materialize())

    def __getitem__(self, item):
        return self._materialize()[item]

    def __setitem__(self, item, value):
        rows = self._materialize()
        rows[item] = value

    def __eq__(self, other):
        if isinstance(other, _FlatTableRows):
            return self._materialize() == other._materialize()
        return self._materialize() == other


def _merge_efile_block(data: dict, table_name: str, header: list, rows, lv: int) -> None:
    """将同名 E-file 数据块合并而非静默覆盖；表头一致时直接拼接行数据。"""
    existing = data.get(table_name)
    if existing is None:
        data[table_name] = {
            "table_name": table_name,
            "header_list": header,
            "rows": rows,
            "lv": lv,
        }
        return
    prev_header = existing["header_list"]
    if not prev_header and header:
        existing["header_list"] = header
        prev_header = header
    if not rows:
        existing["lv"] = max(int(existing.get("lv", 0)), int(lv))
        return
    if not existing["rows"]:
        if header:
            existing["header_list"] = list(header)
        existing["rows"] = rows
        existing["lv"] = max(int(existing.get("lv", 0)), int(lv))
        return
    prev_list = list(existing["rows"])
    new_list = list(rows)
    if header and prev_header and header != prev_header:
        # 两个同名块表头不同时取保序并集，保留新增列并对齐旧行与新行
        merged_header = list(prev_header)
        seen_cols = set(merged_header)
        for col in header:
            if col not in seen_cols:
                merged_header.append(col)
                seen_cols.add(col)
        prev_pos = {col: idx for idx, col in enumerate(prev_header)}
        new_pos = {col: idx for idx, col in enumerate(header)}
        aligned_prev = [
            [r[prev_pos[c]] if c in prev_pos and prev_pos[c] < len(r) else "" for c in merged_header]
            for r in prev_list
        ]
        aligned_new = [
            [r[new_pos[c]] if c in new_pos and new_pos[c] < len(r) else "" for c in merged_header]
            for r in new_list
        ]
        existing["header_list"] = merged_header
        existing["rows"] = aligned_prev + aligned_new
        existing["lv"] = max(int(existing.get("lv", 0)), int(lv))
        return
    prev_list.extend(new_list)
    existing["rows"] = prev_list
    existing["lv"] = max(int(existing.get("lv", 0)), int(lv))


def _try_read_efile_rows_bulk_bytes(raw: bytes):
    """二进制零切分块解析器：仅切出标准无引号无注释 E 文件的表体原始字节，延迟到列读取阶段按需解析。"""
    if raw.startswith(b"\xef\xbb\xbf") or b"'" in raw or b'"' in raw or b"//" in raw:
        return None
    data = {}
    pos = 0
    n = len(raw)
    while pos < n:
        lt = raw.find(b"<", pos)
        if lt < 0:
            if raw[pos:].strip():
                return None
            break
        if raw[pos:lt].strip():
            return None
        gt = raw.find(b">", lt + 1)
        if gt < 0:
            return None
        block_name_b = raw[lt + 1 : gt]
        if not block_name_b or block_name_b.startswith(b"/"):
            return None
        try:
            table_name_b, lv = _normalize_efile_table_tag_bytes(block_name_b)
        except ValueError:
            return None
        # 兼容 </Table::Part> 与 </Table> 两种闭合标签写法：同时查找两者并取最早出现的有效闭合位置，
        # 防止前块短闭合 </Table> + 后块长闭合 </Table::Part> 跨块吞并中间整段表
        raw_head_b = block_name_b.strip()
        m_lv_raw = _LV_BLOCK_TAG_RE_B.match(raw_head_b)
        if m_lv_raw:
            raw_head_b = m_lv_raw.group(1).strip()
        end_tag_raw = b"</" + raw_head_b + b">"
        end_pos_raw = raw.find(end_tag_raw, gt + 1)
        end_tag = end_tag_raw
        end_pos = end_pos_raw
        if raw_head_b != table_name_b:
            end_tag_short = b"</" + table_name_b + b">"
            end_pos_short = raw.find(end_tag_short, gt + 1)
            if end_pos_short >= 0 and (end_pos < 0 or end_pos_short < end_pos):
                end_pos = end_pos_short
                end_tag = end_tag_short
        if end_pos < 0:
            return None
        body = raw[gt + 1 : end_pos]
        at = body.find(b"@")
        if at < 0:
            header = []
            data_part = body.strip()
        else:
            if body[:at].strip():
                return None
            nl = body.find(b"\n", at)
            if nl < 0:
                header = body[at + 1 :].decode("utf8").split()
                data_part = b""
            else:
                header = body[at + 1 : nl].decode("utf8").split()
                data_part = body[nl + 1 :].strip()
        if not data_part:
            rows = []
        else:
            if b"\n\n" in data_part or b"\r\n\r\n" in data_part:
                return None
            stride = len(header) + 1
            if stride <= 1:
                return None
            nrows = data_part.count(b"\n") + 1
            # 校验每行均以 '#' 加空白符（空格或制表符）开头，杜绝 '#2 ...' 缺空格行导致 np.loadtxt 静默列左移
            has_sep_first = data_part.startswith(b"# ") or data_part.startswith(b"#\t")
            sep_rest = data_part.count(b"\n# ") + data_part.count(b"\n#\t")
            if (not has_sep_first) or sep_rest != nrows - 1:
                return None
            first_nl = data_part.find(b"\n")
            first_line = data_part if first_nl < 0 else data_part[:first_nl]
            first_toks = first_line.split()
            if len(first_toks) != stride or first_toks[0] != b"#":
                return None
            if nrows > 1:
                last_nl = data_part.rfind(b"\n")
                last_toks = data_part[last_nl + 1 :].split()
                if len(last_toks) != stride or last_toks[0] != b"#":
                    return None
                # 校验全表总 token 数、每行首 token 为 '#' 且行内不含空白分隔 '#'，杜绝中间行缺列/多列或行内 '#' 造成错位
                all_toks = data_part.split()
                if (
                    len(all_toks) != nrows * stride
                    or all_toks[0::stride].count(b"#") != nrows
                    or all_toks.count(b"#") != nrows
                ):
                    return None
            else:
                if first_toks.count(b"#") != 1:
                    return None
            rows = _FlatTableRows(None, stride, nrows, raw_bytes=data_part)
        table_name = table_name_b.decode("utf8")
        _merge_efile_block(data, table_name, header, rows, lv)
        pos = end_pos + len(end_tag)
    return data


def _try_read_efile_rows_bulk(text: str):
    """Fast bulk-token parser for standard unquoted, comment-free E-files."""
    if "'" in text or '"' in text or "//" in text:
        return None
    data = {}
    pos = 0
    n = len(text)
    while pos < n:
        lt = text.find("<", pos)
        if lt < 0:
            if text[pos:].strip():
                return None
            break
        if text[pos:lt].strip():
            return None
        gt = text.find(">", lt + 1)
        if gt < 0:
            return None
        block_name = text[lt + 1 : gt]
        if not block_name or block_name.startswith("/"):
            return None
        table_name, lv = _normalize_efile_table_tag(block_name)
        raw_head_s = block_name.strip()
        m_lv_raw_s = _LV_BLOCK_TAG_RE.match(raw_head_s)
        if m_lv_raw_s:
            raw_head_s = m_lv_raw_s.group(1).strip()
        end_tag_raw_s = f"</{raw_head_s}>"
        end_pos_raw_s = text.find(end_tag_raw_s, gt + 1)
        end_tag = end_tag_raw_s
        end_pos = end_pos_raw_s
        if raw_head_s != table_name:
            end_tag_short_s = f"</{table_name}>"
            end_pos_short_s = text.find(end_tag_short_s, gt + 1)
            if end_pos_short_s >= 0 and (end_pos < 0 or end_pos_short_s < end_pos):
                end_pos = end_pos_short_s
                end_tag = end_tag_short_s
        if end_pos < 0:
            return None
        body = text[gt + 1 : end_pos]
        at = body.find("@")
        if at < 0:
            header = []
            data_part = body.strip()
        else:
            if body[:at].strip():
                return None
            nl = body.find("\n", at)
            if nl < 0:
                header = body[at + 1 :].split()
                data_part = ""
            else:
                header = body[at + 1 : nl].split()
                data_part = body[nl + 1 :].strip()
        if not data_part:
            rows = []
        else:
            if "\n\n" in data_part or "\r\n\r\n" in data_part:
                return None
            nrows = data_part.count("\n") + 1
            tokens = data_part.split()
            stride = len(header) + 1
            if stride <= 1 or len(tokens) != nrows * stride:
                return None
            # 校验首列 '#' 个数且行内不含额外空白分隔 '#'
            if tokens[0::stride].count("#") != nrows or tokens.count("#") != nrows:
                return None
            rows = _FlatTableRows(tokens, stride, nrows)
        _merge_efile_block(data, table_name, header, rows, lv)
        pos = end_pos + len(end_tag)
    return data


def _read_efile_rows(file_path):
    file_path = resolve_project_file(file_path)
    raw = Path(file_path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    bulk_bytes = _try_read_efile_rows_bulk_bytes(raw)
    if bulk_bytes is not None:
        return bulk_bytes

    text = raw.decode("utf-8-sig")
    bulk = _try_read_efile_rows_bulk(text)
    if bulk is not None:
        return bulk

    data = {}
    block_name = None
    header = None
    rows = None
    rows_append = None
    split_data_row = _split_data_row

    def finish_block():
        if block_name is None:
            return
        table_name, lv = _normalize_efile_table_tag(block_name)
        _merge_efile_block(data, table_name, header or [], rows or [], lv)

    has_quotes = ("'" in text) or ('"' in text)
    for idx, raw_line in enumerate(text.splitlines()):
        if not raw_line:
            continue
        first = raw_line[0]
        if first == "#":
            if block_name is None:
                raise SyntaxError(f"Data row outside block at line {idx + 1} in {file_path}")
            if not has_quotes:
                if len(raw_line) > 1 and raw_line[1] <= " ":
                    rows_append(raw_line.split()[1:])
                else:
                    rows_append(raw_line[1:].split())
            else:
                body = raw_line[1:]
                rows_append(body.split() if ("'" not in body and '"' not in body) else split_data_row(body))
            continue
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        first = line[0]
        if first == "<":
            if line.startswith("</"):
                if block_name is None:
                    raise SyntaxError(f"Unexpected closing tag at line {idx + 1} {line} in {file_path}")
                close_name = line[2:-1].strip() if line.endswith(">") else line[2:].strip()
                close_tok = close_name.split("::", 1)[0].split()[0] if close_name else ""
                open_tok = block_name.split("::", 1)[0].split()[0] if block_name.strip() else block_name
                if not close_tok or close_tok == open_tok:
                    finish_block()
                    block_name = header = rows = rows_append = None
                continue
            if not line.endswith(">"):
                raise SyntaxError(f"Unclosed block tag at line {idx + 1} {line} in {file_path}")
            if block_name is not None:
                finish_block()
            block_name = line[1:-1]
            header = []
            rows = []
            rows_append = rows.append
        elif first == "@":
            if block_name is None:
                raise SyntaxError(f"Header outside block at line {idx + 1} in {file_path}")
            if rows:
                finish_block()
                rows = []
                rows_append = rows.append
            header = line[1:].split()
        elif first == "#":
            if block_name is None:
                raise SyntaxError(f"Data row outside block at line {idx + 1} in {file_path}")
            body = line[1:]
            rows_append(
                body.split()
                if (not has_quotes or ("'" not in body and '"' not in body))
                else split_data_row(body)
            )
        else:
            raise SyntaxError(f"Invalid row at line {idx + 1} {line} in {file_path}")
    if block_name is not None:
        finish_block()
    return data


class _Base:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, _convert_cell(value))

    def __repr__(self):
        return f"{self.__class__.__name__}({self.__dict__})"


def _class_factory(class_name, attrs, converters=None):
    if not class_name:
        raise ValueError("JSON data must contain a 'data' key")
    if converters is None:
        converters = tuple(_convert_cell for _ in attrs)
    else:
        converters = tuple(converters)
    attr_names = tuple(attrs)

    init_globals = {}
    init_lines = [
        "def __init__(self, row=None, **kwargs):",
        "    source = kwargs if row is None else row",
        "    values = self.__dict__",
    ]
    for idx, (attr, convert) in enumerate(zip(attr_names, converters)):
        source_expr = f"source[{attr!r}]"
        if convert is _identity_cell:
            init_lines.append(f"    values[{attr!r}] = {source_expr}")
        elif convert is _safe_int_cell:
            value_name = f"_value_{idx}"
            init_lines.extend(
                [
                    f"    {value_name} = {source_expr}",
                    f"    if isinstance({value_name}, str) and '_' not in {value_name}:",
                    "        try:",
                    f"            values[{attr!r}] = int({value_name})",
                    "        except ValueError:",
                    "            try:",
                    f"                values[{attr!r}] = float({value_name})",
                    "            except ValueError:",
                    f"                values[{attr!r}] = {value_name}",
                    "    else:",
                    f"        values[{attr!r}] = {value_name}",
                ]
            )
        elif convert is _safe_float_cell:
            value_name = f"_value_{idx}"
            init_lines.extend(
                [
                    f"    {value_name} = {source_expr}",
                    f"    if isinstance({value_name}, str) and '_' not in {value_name}:",
                    "        try:",
                    f"            values[{attr!r}] = float({value_name})",
                    "        except ValueError:",
                    f"            values[{attr!r}] = {value_name}",
                    "    else:",
                    f"        values[{attr!r}] = {value_name}",
                ]
            )
        else:
            converter_name = f"_converter_{idx}"
            init_globals[converter_name] = convert
            init_lines.append(f"    values[{attr!r}] = {converter_name}({source_expr})")
    exec("\n".join(init_lines), init_globals)
    __init__ = init_globals["__init__"]

    attributes = {attr: None for attr in attrs}
    attributes["__init__"] = __init__
    return type(class_name, (_Base,), attributes)


def _row_class_factory(class_name, attrs, converters=None):
    if not class_name:
        raise ValueError("Row data must contain a table name")
    if converters is None:
        converters = tuple(_convert_cell for _ in attrs)
    else:
        converters = tuple(converters)

    init_globals = {}
    init_lines = [
        "def __init__(self, row):",
        "    values = self.__dict__",
    ]
    for idx, (attr, convert) in enumerate(zip(attrs, converters)):
        source_expr = f"(row[{idx}] if {idx} < len(row) else '')"
        if convert is _identity_cell:
            init_lines.append(f"    values[{attr!r}] = {source_expr}")
        elif convert is _safe_int_cell:
            value_name = f"_value_{idx}"
            init_lines.extend(
                [
                    f"    {value_name} = {source_expr}",
                    f"    if isinstance({value_name}, str) and '_' not in {value_name}:",
                    "        try:",
                    f"            values[{attr!r}] = int({value_name})",
                    "        except ValueError:",
                    "            try:",
                    f"                values[{attr!r}] = float({value_name})",
                    "            except ValueError:",
                    f"                values[{attr!r}] = {value_name}",
                    "    else:",
                    f"        values[{attr!r}] = {value_name}",
                ]
            )
        elif convert is _safe_float_cell:
            value_name = f"_value_{idx}"
            init_lines.extend(
                [
                    f"    {value_name} = {source_expr}",
                    f"    if isinstance({value_name}, str) and '_' not in {value_name}:",
                    "        try:",
                    f"            values[{attr!r}] = float({value_name})",
                    "        except ValueError:",
                    f"            values[{attr!r}] = {value_name}",
                    "    else:",
                    f"        values[{attr!r}] = {value_name}",
                ]
            )
        else:
            converter_name = f"_converter_{idx}"
            init_globals[converter_name] = convert
            init_lines.append(f"    values[{attr!r}] = {converter_name}({source_expr})")
    exec("\n".join(init_lines), init_globals)
    attributes = {attr: None for attr in attrs}
    attributes["__init__"] = init_globals["__init__"]
    return type(class_name, (_Base,), attributes)


def _infer_row_converters(header, rows):
    n_cols = len(header)
    if n_cols == 0:
        return []
    # 抽样前若干非缺失行综合推断列类型（施加 256 行扫描上限防全空列 O(N) 扫描）
    col_seen_int = [False] * n_cols
    col_seen_float = [False] * n_cols
    col_seen_special_float = [False] * n_cols
    col_seen_str = [False] * n_cols
    col_samples = [0] * n_cols
    max_samples_per_col = 8
    max_scan_rows = 256
    unresolved = n_cols
    for row_i, row in enumerate(rows):
        if row_i >= max_scan_rows:
            break
        for idx, sample in enumerate(row[:n_cols]):
            if col_samples[idx] >= max_samples_per_col:
                continue
            if isinstance(sample, str) and sample.strip().lower() in _MISSING_CELL_TOKENS:
                continue
            kind = _numeric_cell_kind(sample)
            if kind is float:
                if isinstance(sample, str) and sample.strip().lower() in _SPECIAL_FLOAT_TOKENS:
                    col_seen_special_float[idx] = True
                else:
                    col_seen_float[idx] = True
            elif kind is int:
                col_seen_int[idx] = True
            else:
                col_seen_str[idx] = True
            col_samples[idx] += 1
            if col_samples[idx] >= max_samples_per_col:
                unresolved -= 1
        if unresolved == 0:
            break
    converters = []
    for idx in range(n_cols):
        col_name = str(header[idx]).strip().lower()
        if col_name in _STRING_NAME_COLS:
            converters.append(_identity_cell)
        elif col_seen_float[idx]:
            converters.append(_safe_float_cell)
        elif col_seen_special_float[idx] and col_seen_int[idx]:
            # 混合 nan/inf 与整型列保留逐单元解析，避免合法整型单元被整列强转为 float
            converters.append(_convert_cell)
        elif col_seen_special_float[idx]:
            converters.append(_safe_float_cell)
        elif col_seen_int[idx]:
            converters.append(_safe_int_cell)
        elif col_seen_str[idx]:
            # 首几行皆为字符串时仍保留按单元安全识别，防止后文出现的数值行被永久锁死为字符串
            converters.append(_convert_cell)
        else:
            converters.append(_convert_cell)
    return converters


def efile_factory_from_rows(data):
    """Build model objects from raw row tokens, bypassing EBook row dictionaries."""
    new_cls_dict = _Base()
    for key, value in data.items():
        header = value["header_list"]
        rows = value["rows"]
        converters = _infer_row_converters(header, rows)
        Class_Def = _row_class_factory(key, header, converters)
        setattr(new_cls_dict, key, [Class_Def(item) for item in rows])
        if "lv" in value:
            setattr(new_cls_dict, f"{key}_lv", value["lv"])
    return new_cls_dict


def efile_factory_from_file(file_path):
    return efile_factory_from_rows(_read_efile_rows(file_path))


def efile_factory(data):
    new_cls_dict = _Base()
    for key, value in data.items():
        header = value['header_list']
        rows = value["data"]
        # 复用与 _infer_row_converters 一致的多行抽样类型推断，避免首行占位符将整列锁死为 str
        row_tuples = [[item.get(attr, "") for attr in header] for item in rows]
        converters = _infer_row_converters(header, row_tuples)
        Class_Def = _class_factory(key, header, converters)
        setattr(new_cls_dict, key, [Class_Def(item) for item in rows])

    return new_cls_dict
