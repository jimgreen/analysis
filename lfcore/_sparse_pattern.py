import numpy as np


def build_compressed_pattern_from_raw_coords(raw_major, raw_minor, n_major: int):
    """Build a compressed sparse pattern and raw-entry-to-slot map.

    ``raw_major`` is row for CSR and column for CSC. Duplicate coordinates are
    collapsed in the returned pattern; ``raw_to_pos`` maps each raw entry to the
    collapsed slot so runtime values can be reduced without rebuilding sparsity.
    """
    raw_major = np.asarray(raw_major, dtype=np.int32)
    raw_minor = np.asarray(raw_minor, dtype=np.int32)
    n_major_i = int(n_major)
    if n_major_i < 0:
        raise ValueError(f"n_major must be non-negative, got {n_major_i}")
    if raw_major.size != raw_minor.size:
        raise ValueError("raw_major and raw_minor must have the same length")
    raw_count = int(raw_major.size)
    if raw_count == 0:
        return (
            np.array([], dtype=np.int32),
            np.zeros(n_major_i + 1, dtype=np.int32),
            np.array([], dtype=np.intp),
        )
    if int(raw_major.min()) < 0 or int(raw_minor.min()) < 0:
        raise ValueError("raw_major and raw_minor must be non-negative sparse coordinates")
    if int(raw_major.max()) >= n_major_i:
        raise ValueError(f"raw_major contains out-of-range index >= n_major ({n_major_i})")

    keys = (raw_major.astype(np.int64) << 32) | raw_minor.astype(np.int64)
    order = np.argsort(keys, kind="quicksort")
    sorted_keys = keys[order]

    is_new = np.empty(raw_count, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    sorted_group = np.cumsum(is_new, dtype=np.intp) - 1
    raw_to_pos = np.empty(raw_count, dtype=np.intp)
    raw_to_pos[order] = sorted_group

    unique_keys = sorted_keys[is_new]
    indices = (unique_keys & np.int64(0xFFFFFFFF)).astype(np.int32)
    unique_major = (unique_keys >> 32).astype(np.intp)
    major_counts = np.bincount(unique_major, minlength=n_major_i)
    indptr = np.empty(n_major_i + 1, dtype=np.int32)
    indptr[0] = 0
    indptr[1:] = np.cumsum(major_counts, dtype=np.int64)
    return indices, indptr, raw_to_pos


def build_raw_sum_plan(raw_to_pos, n_pos: int):
    """Precompute direct-copy and duplicate-reduction slots for raw values."""
    raw_to_pos = np.asarray(raw_to_pos, dtype=np.intp)
    empty = np.array([], dtype=np.intp)
    if raw_to_pos.size == 0 or int(n_pos) == 0:
        return empty, empty, empty, empty, empty

    counts = np.bincount(raw_to_pos, minlength=int(n_pos))
    source_by_pos = np.empty(int(n_pos), dtype=np.intp)
    source_by_pos[raw_to_pos] = np.arange(raw_to_pos.size, dtype=np.intp)

    direct_pos = np.flatnonzero(counts == 1).astype(np.intp, copy=False)
    direct_raw = source_by_pos[direct_pos].astype(np.intp, copy=False)

    duplicate_raw = np.flatnonzero(counts[raw_to_pos] > 1).astype(np.intp, copy=False)
    if duplicate_raw.size == 0:
        return direct_pos, direct_raw, empty, empty, empty

    order = np.argsort(raw_to_pos[duplicate_raw], kind="stable")
    duplicate_raw = duplicate_raw[order].astype(np.intp, copy=False)
    duplicate_pos_sorted = raw_to_pos[duplicate_raw]
    diff_idx = np.flatnonzero(duplicate_pos_sorted[1:] != duplicate_pos_sorted[:-1])
    duplicate_starts = np.empty(diff_idx.size + 1, dtype=np.intp)
    duplicate_starts[0] = 0
    if diff_idx.size:
        duplicate_starts[1:] = diff_idx + 1
    duplicate_pos = duplicate_pos_sorted[duplicate_starts].astype(np.intp, copy=False)
    return direct_pos, direct_raw, duplicate_pos, duplicate_raw, duplicate_starts


def apply_raw_sum_plan(out, raw, plan):
    """Refresh compressed data from raw values using a precomputed sum plan."""
    direct_pos, direct_raw, duplicate_pos, duplicate_raw, duplicate_starts = plan
    # 防止 out 与 raw 共享底层内存时写入破坏未读取的源数据
    src = raw.copy() if np.shares_memory(out, raw) else raw
    # 清零全部槽位，防止复用 out 缓冲时未映射槽位（counts == 0）残留上轮脏值
    out.fill(0)
    if direct_pos.size:
        out[direct_pos] = src[direct_raw]
    if duplicate_pos.size:
        out[duplicate_pos] = np.add.reduceat(src[duplicate_raw], duplicate_starts)
    return out
