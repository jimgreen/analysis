"""电侧状态估计器公共生命周期基类与辅助工具。

承载 AC / DC / Hybrid 交直流状态估计器共享的生命周期方法（`build_se_result`、`write_back`、`run`）
以及可观测性/坏数据终端打印、量测类型编码映射与表提取辅助，消除电侧三路复制粘贴漂移。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import time
import warnings

import numpy as np

from model.meas_array_model import copy_meas_ppc
from model.meas_model import (
    DEVICE_TYPE_CODES,
    DEVICE_TYPE_NAMES,
    MEAS_STATUS_PSEUDO,
    MEAS_TYPE_NAMES,
    MEAS_TYPE_V,
    POWER_PSEUDO_MEAS_TYPE_CODES,
    BadDataItem,
    EstimateResult,
    Measurement,
    MeasurementList,
    MeasurementTable,
    MeasurementTableView,
    TableBackedMeasurementList,
    ObservabilityResult,
    measurement_from_table_row,
    measurement_table_bad_data_protected_mask,
    measurement_table_from_measurements,
    measurement_table_status_code,
    normalize_pseudo_measurement_arrays,
    populate_bad_data_device_names,
)
from secore.se_array_plan import (
    MeasurementPlanTable,
    concat_measurement_tables,
    measurement_table_take,
    rows_by_device_type_code,
)
from secore.se_bdr_engine import run_electric_identify_bad_data
from secore.se_math import (
    LowerNormalEquationCscPlan,
    SparseJacobianBuilder,
    new_bdr_scale_memory,
    cholmod_lower_csc_available,
    full_normal_equation_from_lower,
    is_aat_normal_solver_available,
    is_sparse_matrix,
    make_weakref_or_none,
    match_weakref_or_obj,
    obj_id_key,
    observability_weak_direction,
)
from secore.se_result import (
    SEResult,
    build_seresult_full_from_table,
    build_seresult_summary_from_table,
    normalize_seresult_result_mode,
)
from secore.state_metadata import StateMeta, state_labels_from_metadata

_AAT_NORMAL_SOLVER_MIN_STATE = 16
_ACTIVE_DEVICE_KEY_POS_BITS = 40
_ACTIVE_MEASUREMENT_KEY_MEAS_BITS = 16


def print_observability(result: ObservabilityResult, *, weak_limit: Optional[int] = None) -> None:
    """打印可观测性分析摘要与弱可观测状态列表。"""
    print(
        "Observability: "
        f"observable={result.observable}, "
        f"rank={result.rank}/{result.state_count}, "
        f"measurements={result.measurement_count}, "
        f"deficiency={result.deficiency}"
    )
    if result.weak_states:
        print("Weak/unobservable state candidates:")
        items = result.weak_states[:weak_limit] if weak_limit is not None else result.weak_states
        for label, score in items:
            print(f"  {label}: {score:.3e}")


def print_bad_data(items: Sequence[BadDataItem], normalized: np.ndarray, threshold: float, top: int = 10) -> None:
    """打印归一化残差坏数据检测摘要。"""
    max_norm = float(np.max(normalized)) if normalized.size else 0.0
    print(f"Bad data: threshold={threshold:.3f}, max_normalized_residual={max_norm:.3e}, count={len(items)}")
    for item in list(items)[:top]:
        meas = item.measurement
        print(
            f"  idx={meas.idx} name={meas.name} type={meas.meas_type} device={meas.device} "
            f"z={item.measured_value:.9g} h={item.estimated_value:.9g} "
            f"res={item.residual:.3e} rn={item.normalized_residual:.3e}"
        )


class _PackedMeasurementKeyCache:
    """基于 int64 打包键数组的集合兼容缓存（供 AC / DC 电侧估计器共用），避免过早物化 Python int 集合。"""

    __slots__ = ("estimator", "_keys")

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator
        self._keys = None

    def _key_array(self) -> np.ndarray:
        return np.asarray(getattr(self.estimator, "_active_measurement_key_array_cache", ()), dtype=np.int64).reshape(-1)

    def _materialize(self) -> set:
        keys = self._keys
        if keys is None:
            keys = set(self._key_array().astype(object, copy=False))
            self._keys = keys
        return keys

    def _update_materialized(self, key_array: np.ndarray) -> None:
        if self._keys is not None:
            self._keys.update(np.asarray(key_array, dtype=np.int64).astype(object, copy=False))

    def extend_array(self, keys) -> None:
        self.estimator._append_active_measurement_key_array_cache(keys)

    def __contains__(self, key) -> bool:
        keys = self._keys
        if keys is not None:
            return int(key) in keys
        return int(key) in self.estimator._active_measurement_key_set_ref()

    def __bool__(self) -> bool:
        keys = self._keys
        return bool(keys) if keys is not None else bool(self._key_array().size)

    def __len__(self) -> int:
        return len(self._materialize())

    def __iter__(self):
        return iter(self._materialize())

    def __eq__(self, other) -> bool:
        return self._materialize() == other

    def add(self, key) -> None:
        self.extend_array(np.asarray([int(key)], dtype=np.int64))

    def update(self, keys) -> None:
        self.extend_array(keys)


class BaseElectricStateEstimator:
    """AC / DC / Hybrid 电侧状态估计器公共生命周期基类。"""
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _ac_sub_estimator = None
    _active_lower_normal_plan = None
    _active_measurement_code_pos_cache = None
    _active_measurement_key_set_cache = None
    _active_measurement_key_sorted_array_cache = None
    _active_measurement_plan_tables_cache = None
    _array_only_estimate_result = False
    _array_only_runtime = False
    _bad_data_fast_final_verify = False
    _bdr_bucket_scale_memory = None
    _bdr_iter_accum = None
    _bdr_update_scale_memory = False
    _dc_sub_estimator = None
    _dual_tie_voltage_src_pos = ()
    _effective_pseudo_pq_weight_cache = None
    _excluded_reference_idx = None
    _last_bad_data_cache = None
    _last_estimate_aat_runtime = None
    _observability_matrix_cache = None
    _prepared = False
    _raw_input_max_idx = 0
    _real_voltage_observation_pos_mask_cache = None
    _real_voltage_observed_solver_pos_mask_cache = None
    _skip_post_bdr_factor_refresh = False
    _state_meta_arrays = None
    _weak_direction_candidate_jacobian_cache = None
    active_measurement_rows = None
    params = None
    pseudo_measurement_weight_pq = 0.01
    voltage_floor = 0.0

    _bdr_enable_scale_memory: bool = True
    _estimator_label: str = "Electric SE"

    def _state_meta_arrays_ref(self) -> Dict[str, np.ndarray]:
        arrays = self._state_meta_arrays
        if arrays is None:
            arrays = self._build_state_meta_arrays()
            self._state_meta_arrays = arrays
        return arrays

    def _build_state_meta(self) -> List[StateMeta]:
        arrays = self._state_meta_arrays_ref()
        row_count = int(np.asarray(arrays["kind"], dtype=object).size)
        state_meta = [None] * row_count
        for idx in range(row_count):
            state_meta[idx] = StateMeta(
                str(arrays["side"][idx]),
                str(arrays["kind"][idx]),
                str(arrays["device_type"][idx]),
                str(arrays["device_name"][idx]),
                terminal=str(arrays["terminal"][idx]),
                component=str(arrays["component"][idx]),
                legacy_label=str(arrays["legacy_label"][idx]),
                device_pos=int(arrays["device_pos"][idx]),
                device_type_code=int(arrays["device_type_code"][idx]),
                meas_type_code=int(arrays["meas_type_code"][idx]),
            )
        return state_meta

    @property
    def state_meta(self) -> List[StateMeta]:
        cache = getattr(self, "_state_meta_cache", None)
        if cache is None:
            cache = self._build_state_meta()
            self._state_meta_cache = cache
        return cache

    @state_meta.setter
    def state_meta(self, value) -> None:
        self._state_meta_cache = value
        self._state_labels_cache = None

    @property
    def state_labels(self) -> List[str]:
        cache = getattr(self, "_state_labels_cache", None)
        if cache is None:
            meta_cache = getattr(self, "_state_meta_cache", None)
            if meta_cache is None:
                labels = [str(label) for label in np.asarray(self._state_meta_arrays_ref()["legacy_label"], dtype=object)]
                cache = labels if all(labels) else state_labels_from_metadata(self.state_meta)
            else:
                labels = [meta.legacy_label for meta in meta_cache]
                cache = labels if all(labels) else state_labels_from_metadata(meta_cache)
            self._state_labels_cache = cache
        return cache

    @state_labels.setter
    def state_labels(self, value) -> None:
        self._state_labels_cache = value

    def _warn_missing_required_active_measurements(self, context: str) -> None:
        warnings.warn(
            f"{self._estimator_label} requires initialized active_measurements during {context}; "
            "implicit rebuild from self.measurements is disabled.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _active_measurement_table_ref(self) -> MeasurementTable:
        table = getattr(self, "active_measurement_table", None)
        if table is None:
            active = getattr(self, "active_measurements", None)
            table = getattr(active, "table", None)
        if table is None:
            self._warn_missing_required_active_measurements("active measurement table access")
            raise RuntimeError(f"{self._estimator_label} requires active_measurement_table for active array execution")
        return table

    def _active_measurement_count(self) -> int:
        return int(self._active_measurement_table_ref().idx.size)

    def _measurement_count(self, measurements_or_plan_tables=None) -> int:
        if measurements_or_plan_tables is None:
            return self._active_measurement_count()
        if isinstance(measurements_or_plan_tables, (dict, MeasurementPlanTable)):
            return int(self._common_measurement_plan_table(measurements_or_plan_tables).row.size)
        return len(measurements_or_plan_tables)

    def _active_measurement_plan_table(self, plan_name: str) -> MeasurementPlanTable:
        return self._active_measurement_plan_tables_ref()[plan_name]

    def _active_measurement_plan_tables_ref(self) -> Dict[str, MeasurementPlanTable]:
        plan_tables = self._active_measurement_plan_tables_cache
        if plan_tables is None:
            plan_tables = self._active_measurement_plan_tables(self._active_measurement_table_ref())
            self._active_measurement_plan_tables_cache = plan_tables
        return plan_tables

    def _measurement_plan_tables_are_active(self, plan_tables: Dict[str, MeasurementPlanTable]) -> bool:
        return plan_tables is self._active_measurement_plan_tables_cache

    @classmethod
    def _common_measurement_plan_table(cls, plan_tables) -> MeasurementPlanTable:
        if isinstance(plan_tables, MeasurementPlanTable):
            return plan_tables
        if not isinstance(plan_tables, dict) or not plan_tables:
            raise TypeError(f"{cls._estimator_label} measurement runtime requires MeasurementPlanTable objects")
        table = plan_tables.get("simple")
        if table is not None:
            return table
        return next(iter(plan_tables.values()))

    def _measurement_plan_tables_for(self, measurements_or_plan_tables=None) -> Dict[str, MeasurementPlanTable]:
        if isinstance(measurements_or_plan_tables, dict):
            return measurements_or_plan_tables
        if isinstance(measurements_or_plan_tables, MeasurementPlanTable):
            return {"simple": measurements_or_plan_tables}
        if measurements_or_plan_tables is None:
            return self._active_measurement_plan_tables_ref()
        if measurements_or_plan_tables is getattr(self, "active_measurements", None):
            # 委托/子估计器常被上层直接传入与自身共享的 active_measurements 对象，
            # 复用已缓存的活跃量测计划，避免每次求值/雅可比都重建全部向量化计划
            return self._active_measurement_plan_tables_ref()
        measurements = self._normalize_measurements(measurements_or_plan_tables)
        if measurements is None:
            return self._active_measurement_plan_tables_ref()
        table = self._measurement_table_for_indexed_plan(measurements)
        return self._active_measurement_plan_tables(table)

    def _slice_measurement_plan_tables(
        self,
        plan_tables: Dict[str, MeasurementPlanTable],
        keep_rows: np.ndarray,
    ) -> Dict[str, MeasurementPlanTable]:
        """按保留行索引一次性切片量测计划表（供零权重掩码坏数据剔除收尾使用）。"""
        base_plan = self._common_measurement_plan_table(plan_tables)
        keep_idx = np.asarray(keep_rows, dtype=np.int64)
        shrunk_table = measurement_table_take(base_plan.table, keep_idx)
        row = np.arange(keep_idx.size, dtype=np.int64)
        shrunk: Dict[str, MeasurementPlanTable] = {}
        for name, plan in plan_tables.items():
            shrunk[name] = MeasurementPlanTable(
                table=shrunk_table,
                row=row,
                device_type_code=np.asarray(plan.device_type_code, dtype=np.int16)[keep_idx],
                meas_kind=np.asarray(plan.meas_kind, dtype=np.int16)[keep_idx],
                device_pos=np.asarray(plan.device_pos, dtype=np.int64)[keep_idx],
                handled=np.asarray(plan.handled, dtype=bool)[keep_idx],
            )
        return shrunk

    def _observability_cache_allowed(self) -> bool:
        return "jacobian_sparse" not in getattr(self, "__dict__", {})

    def _aat_normal_solver_enabled(self) -> bool:
        if not is_aat_normal_solver_available():
            return False
        if self.matrix_dump_dir is not None:
            return False
        if int(getattr(self, "n_state", 0)) < _AAT_NORMAL_SOLVER_MIN_STATE:
            return False
        return bool(
            self._array_only_runtime
            or self._array_only_estimate_result
        )

    def _observability_matrix_cache_for(
        self,
        result: Optional[ObservabilityResult],
        measurements: Sequence[Measurement],
        x: np.ndarray,
    ):
        cache = self._observability_matrix_cache
        if cache is None or cache.get("result") is not result:
            return None
        if cache.get("measurements") is not measurements:
            return None
        cached_x = cache.get("x")
        x_array = np.asarray(x, dtype=np.float64)
        if cached_x is None or cached_x.shape != x_array.shape or not np.array_equal(cached_x, x_array):
            return None
        return cache

    def _restore_active_lower_normal_plan_from_observability_cache(
        self,
        result: Optional[ObservabilityResult],
    ) -> None:
        cache = self._observability_matrix_cache
        if cache is None or cache.get("result") is not result:
            return
        lower_normal_plan = cache.get("lower_normal_plan")
        if lower_normal_plan is not None:
            self._active_lower_normal_plan = lower_normal_plan

    @staticmethod
    def _uniform_weight(weight: np.ndarray) -> Optional[float]:
        if weight.size == 0:
            return None
        first_weight = float(weight[0])
        return first_weight if bool(np.all(weight == first_weight)) else None

    def _measurement_residual(
        self,
        z: np.ndarray,
        z_est: np.ndarray,
        measurements: Sequence[Measurement],
        *,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if out is None:
            return np.subtract(z, z_est, dtype=np.float64)
        np.subtract(z, z_est, out=out)
        return out

    @staticmethod
    def _weighted_objective(weight: np.ndarray, residual: np.ndarray) -> float:
        val = 0.5 * float(np.einsum("i,i,i->", weight, residual, residual, optimize=False))
        if np.isfinite(val):
            return val
        # 零权重掩码行含极大粗差 (|r|>1e154) 或非有限残差时，0.0 * inf = nan 会污染全局目标，回退至正有限权切片计算
        w_arr = np.asarray(weight, dtype=np.float64)
        r_arr = np.asarray(residual, dtype=np.float64)
        act = np.isfinite(w_arr) & (w_arr > 0.0)
        if not bool(np.any(act)):
            return 0.0
        w_act = w_arr[act]
        r_act = r_arr[act]
        return 0.5 * float(np.einsum("i,i,i->", w_act, r_act, r_act, optimize=False))

    def jacobian_sparse(self, x: np.ndarray, measurements: Optional[object] = None):
        """返回独立的 CSR 快照。调用方可保留或修改数值和索引，不影响下一次求值。"""
        return self._jacobian_sparse_work(x, measurements).copy()

    def _jacobian_sparse_work(self, x: np.ndarray, measurements: Optional[object] = None):
        """迭代内部借用工作矩阵，仅在下一次组装前有效。"""
        return self._assemble_jacobian(x, measurements, sparse=True)

    def jacobian(self, x: np.ndarray, measurements: Optional[Sequence[Measurement]] = None) -> np.ndarray:
        sparse_h = self.jacobian_sparse(x, measurements)
        return sparse_h.toarray() if is_sparse_matrix(sparse_h) else np.asarray(sparse_h, dtype=np.float64)

    @staticmethod
    def _measurement_key_array_from_cache(measurement_keys) -> np.ndarray:
        if isinstance(measurement_keys, np.ndarray):
            keys = np.asarray(measurement_keys, dtype=np.int64).reshape(-1)
        elif isinstance(measurement_keys, _PackedMeasurementKeyCache):
            return measurement_keys._key_array()
        elif not measurement_keys:
            return np.empty(0, dtype=np.int64)
        else:
            keys = np.fromiter(
                (int(key) for key in measurement_keys),
                dtype=np.int64,
                count=len(measurement_keys),
            )
        return keys.astype(np.int64, copy=False)

    def _set_active_key_caches(self, measurement_keys: set) -> None:
        key_array = self._measurement_key_array_from_cache(measurement_keys)
        key_set = measurement_keys if isinstance(measurement_keys, set) else set(key_array.astype(object, copy=False))
        self._set_active_key_caches_from_array(key_array, key_set)

    def _set_active_key_caches_from_array(self, key_array: np.ndarray, key_set: Optional[set] = None) -> None:
        key_array = np.asarray(key_array, dtype=np.int64).reshape(-1)
        if key_set is None:
            key_set = _PackedMeasurementKeyCache(self)
        self._active_measurement_keys = key_set
        self._active_measurement_code_pos_cache = key_set
        self._active_measurement_key_array_cache = key_array
        self._active_measurement_key_sorted_array_cache = None
        self._active_measurement_key_set_cache = None

    def _append_active_measurement_key_array_cache(self, measurement_keys) -> None:
        key_array = np.asarray(measurement_keys, dtype=np.int64).reshape(-1)
        if key_array.size == 0:
            return
        key_array = key_array.astype(np.int64, copy=False)
        current = getattr(self, "_active_measurement_key_array_cache", None)
        if current is None or np.asarray(current).size == 0:
            self._active_measurement_key_array_cache = key_array.copy()
        else:
            self._active_measurement_key_array_cache = np.concatenate(
                (np.asarray(current, dtype=np.int64), key_array)
            )
        self._active_measurement_key_sorted_array_cache = None
        self._active_measurement_key_set_cache = None
        seen_cache_ids = set()
        for attr in ("_active_measurement_keys", "_active_measurement_code_pos_cache"):
            cache = getattr(self, attr, None)
            cache_id = id(cache)
            if cache is None or cache_id in seen_cache_ids:
                continue
            seen_cache_ids.add(cache_id)
            if isinstance(cache, _PackedMeasurementKeyCache):
                cache._update_materialized(key_array)
            elif isinstance(cache, set):
                cache.update(key_array.astype(object, copy=False))

    @staticmethod
    def _active_measurement_key(device_type_code: int, device_pos: int, meas_type_code: int) -> int:
        if int(device_pos) < 0:
            return -1
        return (
            (int(device_type_code) << (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS))
            | (int(device_pos) << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)
            | int(meas_type_code)
        )

    @staticmethod
    def _active_measurement_key_array(
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
    ) -> np.ndarray:
        type_values = np.asarray(device_type_code, dtype=np.int64)
        pos_values = np.asarray(device_pos, dtype=np.int64)
        meas_values = np.asarray(meas_type_code, dtype=np.int64)
        return (
            (type_values << (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS))
            | (pos_values << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)
            | meas_values
        )

    @staticmethod
    def _active_measurement_key_array_for_type(
        device_type_code: int,
        device_pos: np.ndarray,
        meas_type_code: int,
    ) -> np.ndarray:
        pos_values = np.asarray(device_pos, dtype=np.int64)
        return (
            (np.int64(int(device_type_code)) << (_ACTIVE_DEVICE_KEY_POS_BITS + _ACTIVE_MEASUREMENT_KEY_MEAS_BITS))
            | (pos_values << _ACTIVE_MEASUREMENT_KEY_MEAS_BITS)
            | np.int64(int(meas_type_code))
        )

    @classmethod
    def _active_key_array_from_arrays(
        cls,
        device_type_code: np.ndarray,
        device_pos: np.ndarray,
        meas_type_code: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        active_values = np.asarray(active_mask, dtype=bool)
        pos_all = np.asarray(device_pos, dtype=np.int64)
        if active_values.size == pos_all.size and active_values.size and bool(np.all(active_values)):
            valid_pos = pos_all >= 0
            if bool(np.all(valid_pos)):
                return cls._active_measurement_key_array(
                    device_type_code,
                    pos_all,
                    meas_type_code,
                ).astype(np.int64, copy=False)
        rows = np.flatnonzero(active_values).astype(np.int64, copy=False)
        if rows.size == 0:
            return np.empty(0, dtype=np.int64)
        pos_values = pos_all[rows]
        valid_pos = pos_values >= 0
        if not np.any(valid_pos):
            return np.empty(0, dtype=np.int64)
        return cls._active_measurement_key_array(
            np.asarray(device_type_code, dtype=np.int16)[rows][valid_pos],
            pos_values[valid_pos],
            np.asarray(meas_type_code, dtype=np.int16)[rows][valid_pos],
        ).astype(np.int64, copy=False)

    def _invalidate_active_key_caches(self) -> None:
        """统一清空活跃量测键的集合与数组缓存，防止索引刷新后残留旧键或触发 hasattr 判空陷阱。"""
        self._active_measurement_code_pos_cache = None
        self._active_measurement_keys = None
        self._active_measurement_key_cache = None
        self._active_measurement_key_array_cache = None
        self._active_measurement_key_sorted_array_cache = None
        self._active_measurement_key_set_cache = None

    def _active_measurement_key_array_ref(self) -> np.ndarray:
        """Return active measurement keys as an int64 array for vectorized membership checks."""
        code_cache = self._active_measurement_code_pos_cache
        if code_cache is not None and code_cache is not getattr(self, "_active_measurement_keys", None):
            key_array = self._measurement_key_array_from_cache(code_cache)
            self._active_measurement_key_array_cache = key_array
            self._active_measurement_key_sorted_array_cache = None
            self._active_measurement_key_set_cache = None
            return key_array
        key_array = getattr(self, "_active_measurement_key_array_cache", None)
        if key_array is not None:
            return np.asarray(key_array, dtype=np.int64)
        keys = self._active_measurement_keys_ref()
        key_array = self._measurement_key_array_from_cache(keys)
        self._active_measurement_key_array_cache = key_array
        self._active_measurement_key_sorted_array_cache = None
        self._active_measurement_key_set_cache = None
        return key_array

    def _active_measurement_key_sorted_array_ref(self) -> np.ndarray:
        """Return active measurement keys sorted once for repeated vector membership probes."""
        key_array = self._active_measurement_key_array_ref()
        sorted_cache = self._active_measurement_key_sorted_array_cache
        if (
            isinstance(sorted_cache, tuple)
            and len(sorted_cache) == 2
            and sorted_cache[0] is key_array
        ):
            return sorted_cache[1]
        keys = np.asarray(key_array, dtype=np.int64).reshape(-1)
        sorted_keys = np.sort(keys) if keys.size else np.empty(0, dtype=np.int64)
        self._active_measurement_key_sorted_array_cache = (key_array, sorted_keys)
        return sorted_keys

    def _active_measurement_key_set_ref(self) -> set:
        """Return active measurement keys as a Python set for O(1) single-key membership probes."""
        key_array = self._active_measurement_key_array_ref()
        cached = self._active_measurement_key_set_cache
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] is key_array:
            return cached[1]
        keys = np.asarray(key_array, dtype=np.int64).reshape(-1)
        key_set = set(keys.tolist())
        self._active_measurement_key_set_cache = (key_array, key_set)
        return key_set

    def _active_measurement_key_membership(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized membership against packed active measurement keys without np.isin uniquing."""
        probe = np.asarray(keys, dtype=np.int64).reshape(-1)
        if probe.size == 0:
            return np.zeros(0, dtype=bool)
        sorted_keys = self._active_measurement_key_sorted_array_ref()
        if sorted_keys.size == 0:
            return np.zeros(probe.size, dtype=bool)
        pos = np.searchsorted(sorted_keys, probe)
        in_range = pos < sorted_keys.size
        out = np.zeros(probe.size, dtype=bool)
        if np.any(in_range):
            idx = np.flatnonzero(in_range)
            out[idx] = sorted_keys[pos[idx].astype(np.intp, copy=False)] == probe[idx]
        return out

    def _next_measurement_idx(self) -> int:
        if not hasattr(self, "_max_measurement_idx"):
            self._refresh_measurement_summary_cache()
        return int(self._max_measurement_idx) + 1

    def _record_profile_time(self, name: str, elapsed: float) -> None:
        if self.profile_enabled:
            self.profile_times[name] = self.profile_times.get(name, 0.0) + float(elapsed)

    @staticmethod
    def _write_sparse_triplet_file(
        path: Path,
        rows: np.ndarray,
        cols: np.ndarray,
        values: np.ndarray,
        shape: Tuple[int, int],
        label: str,
    ) -> None:
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("# sparse_triplet row col value\n")
            handle.write(f"# shape {int(shape[0])} {int(shape[1])} nnz {int(values.size)}\n")
            handle.write(f"# matrix {label}\n")
            if values.size == 0:
                return
            rows = rows + 1
            cols = cols + 1
            chunk_size = 200_000
            for start in range(0, int(values.size), chunk_size):
                end = min(start + chunk_size, int(values.size))
                block = np.column_stack((rows[start:end], cols[start:end], values[start:end]))
                np.savetxt(handle, block, fmt=("%d", "%d", "%.17e"))

    @staticmethod
    def _sparse_triplets_from_matrix(matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
        if is_sparse_matrix(matrix):
            coo = matrix.tocoo(copy=False)
            return coo.row, coo.col, coo.data, tuple(int(item) for item in matrix.shape)
        arr = np.asarray(matrix, dtype=np.float64)
        rows, cols = np.nonzero(arr)
        return rows, cols, arr[rows, cols], tuple(int(item) for item in arr.shape)

    @staticmethod
    def _sparse_matrix_stores_lower_triangle(matrix) -> bool:
        if not is_sparse_matrix(matrix) or matrix.shape[0] != matrix.shape[1]:
            return False
        csc = matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()
        counts = np.diff(csc.indptr).astype(np.int64, copy=False)
        cols = np.repeat(np.arange(int(csc.shape[1]), dtype=np.int64), counts)
        return bool(cols.size == 0 or np.all(csc.indices.astype(np.int64, copy=False) >= cols))

    def _dump_iteration_matrices(self, iteration: int, H, weight: np.ndarray, gain) -> None:
        dump_dir = self.matrix_dump_dir
        if dump_dir is None:
            return
        dump_dir = Path(dump_dir)
        rows, cols, values, shape = self._sparse_triplets_from_matrix(H)
        self._write_sparse_triplet_file(dump_dir / f"j{int(iteration)}.txt", rows, cols, values, shape, "jacobian")

        weight = np.asarray(weight, dtype=np.float64)
        diag = np.arange(int(weight.size), dtype=np.int64)
        self._write_sparse_triplet_file(
            dump_dir / f"d{int(iteration)}.txt",
            diag,
            diag,
            weight,
            (int(weight.size), int(weight.size)),
            "weight_diagonal",
        )

        info_matrix = full_normal_equation_from_lower(gain) if self._sparse_matrix_stores_lower_triangle(gain) else gain
        rows, cols, values, shape = self._sparse_triplets_from_matrix(info_matrix)
        self._write_sparse_triplet_file(
            dump_dir / f"h{int(iteration)}.txt",
            rows,
            cols,
            values,
            shape,
            "information_matrix",
        )

    def _materialize_positions_and_names(
        self,
        table: MeasurementTable,
        codes: np.ndarray,
    ) -> Tuple[np.ndarray, dict]:
        """子类钩子：返回物化所需的设备位置数组与按类型码分组的设备名映射。"""
        return self._measurement_device_pos_array(table), self._measurement_name_arrays_by_type_code()

    def materialize_measurements(
        self,
        measurements: Optional[object] = None,
    ) -> MeasurementList:
        """将数组型量测视图物化为 MeasurementList（电侧三路统一实现，循环外预转换名称数组消除重复包装）。"""
        source = self.active_measurements if measurements is None else measurements
        table = getattr(source, "table", None)
        if table is None or int(table.idx.size) != len(source):
            return MeasurementList(list(source), normalized=getattr(source, "normalized", False))
        codes = np.asarray(table.device_type_code, dtype=np.int16)
        positions, raw_name_arrays = self._materialize_positions_and_names(table, codes)
        meas_codes = np.asarray(
            getattr(table, "meas_type_code", np.zeros(table.idx.size, dtype=np.int16)),
            dtype=np.int16,
        )
        name_arrays = {
            int(k): np.asarray(v, dtype=object)
            for k, v in raw_name_arrays.items()
        }
        empty_names = np.empty(0, dtype=object)
        status = measurement_table_status_code(table)
        n_rows = int(table.idx.size)
        has_meas_codes = meas_codes.size == n_rows
        has_positions = positions.size == n_rows
        rows = []
        for row in range(n_rows):
            measurement = measurement_from_table_row(table, row)
            type_code = int(codes[row])
            meas_code = int(meas_codes[row]) if has_meas_codes else 0
            device_pos = int(positions[row]) if has_positions else -1
            measurement.device_type = DEVICE_TYPE_NAMES.get(type_code, measurement.device_type)
            measurement.meas_type = MEAS_TYPE_NAMES.get(meas_code, measurement.meas_type)
            names = name_arrays.get(type_code, empty_names)
            if 0 <= device_pos < names.size:
                measurement.device_name = str(names[device_pos])
            if not measurement.name or (
                len(measurement.name) >= 2
                and measurement.name[0] == "m"
                and measurement.name[1:].isdigit()
            ):
                prefix = "pseudo" if int(status[row]) == MEAS_STATUS_PSEUDO else "measurement"
                measurement.name = f"{prefix}_{measurement.meas_type.lower()}_{measurement.device_name}"
            rows.append(measurement)
        return MeasurementList(rows, table=table, normalized=getattr(source, "normalized", False))

    def _weak_direction_active_measurements(self) -> Any:
        """弱方向伪量测选点时查找可观测雅可比缓存所使用的活跃量测句柄。"""
        return None

    def _cache_observability_matrix(
        self,
        result: ObservabilityResult,
        x: np.ndarray,
        measurements: Any,
        H,
        *,
        cache_lower_normal_plan: bool = True,
    ) -> None:
        lower_normal_plan = None
        if (
            cache_lower_normal_plan
            and self._measurement_plan_tables_are_active(measurements)
            and is_sparse_matrix(H)
            and cholmod_lower_csc_available()
            and not self._aat_normal_solver_enabled()
        ):
            lower_normal_plan = self._active_lower_normal_plan
            if lower_normal_plan is not None and not lower_normal_plan.matches(H):
                lower_normal_plan = None
            if lower_normal_plan is None:
                start = time.perf_counter() if self.profile_enabled else None
                lower_normal_plan = LowerNormalEquationCscPlan.from_jacobian(H)
                if start is not None:
                    profile_key = (
                        "solve.lower_normal_plan_build"
                        if bool(self._prepared)
                        else "init.lower_normal_plan_build"
                    )
                    self._record_profile_time(profile_key, time.perf_counter() - start)
            active_weight = getattr(self, "active_weight", None)
            if active_weight is not None and np.asarray(active_weight).size == int(H.shape[0]):
                lower_normal_plan.prepare_fixed_weights(np.asarray(active_weight, dtype=np.float64))
            self._active_lower_normal_plan = lower_normal_plan
        self._observability_matrix_cache = {
            "result": result,
            "measurements": measurements,
            "x": np.asarray(x, dtype=np.float64).copy(),
            "H": H,
            "normal_pattern": None,
            "normal_assembly_plan": None,
            "lower_normal_plan": lower_normal_plan,
        }

    def _add_weak_direction_observability_pseudo_measurements(
        self,
        observability: ObservabilityResult,
        max_add: int,
        refresh: bool = True,
    ) -> int:
        """Add the candidate pseudo rows that best observe the current weak direction."""
        if max_add <= 0:
            return 0
        candidates = self._observability_pseudo_candidate_measurements()
        if not candidates:
            return 0
        selected_rows = self._select_weak_direction_pseudo_candidates(observability, candidates, max_add)
        if selected_rows.size == 0:
            return 0
        next_idx = self._next_measurement_idx()
        base_table_before = getattr(self.measurements, "table", None)
        if base_table_before is None:
            return 0
        measurement_count_before = int(base_table_before.idx.size)
        candidate_table = getattr(candidates, "table", None)
        if candidate_table is None:
            return 0
        selected_table = measurement_table_take(candidate_table, selected_rows)
        selected_count = int(selected_table.idx.size)
        selected_table.idx = np.arange(next_idx, next_idx + selected_count, dtype=np.int64)
        self._append_pseudo_measurement_table(selected_table)
        if refresh:
            refreshed = self._incremental_update_active_measurement_indexes(
                MeasurementTableView(selected_table, normalized=True),
                source_row_start=measurement_count_before,
                master_table=base_table_before,
            )
            if not refreshed:
                self._refresh_active_measurement_indexes()
        return selected_count

    def _select_weak_direction_pseudo_candidates(
        self,
        observability: ObservabilityResult,
        candidates: Any,
        max_add: int,
    ) -> np.ndarray:
        if max_add <= 0 or not candidates:
            return np.asarray([], dtype=np.int64)
        candidate_count = int(len(candidates))
        x = self.initial_state()
        active_meas = self._weak_direction_active_measurements()
        cache = self._observability_matrix_cache_for(observability, active_meas, x)
        H = cache["H"] if (cache is not None and cache.get("H") is not None) else self.jacobian_sparse(x, active_meas)
        direction = observability_weak_direction(H, self.n_state, observability.weak_states)
        if direction.size != self.n_state or not np.any(direction):
            return np.arange(min(int(max_add), candidate_count), dtype=np.int64)
        cache = self._weak_direction_candidate_jacobian_cache
        table = getattr(candidates, "table", None)
        cache_key = (id(candidates), id(table), len(candidates), self.n_state)
        candidate_h = None
        if cache is not None and cache.get("key") == cache_key and cache.get("candidates") is candidates:
            candidate_h = cache["H"]
        # 跨轮稳定内容键缓存复用：多轮弱方向补盲中初始状态 x 不变，且后续每轮新生成的 candidates
        # 均为首轮候选池删去已采纳行后的严格子集；按 (device_type_code, meas_type_code, device_pos)
        # 打包 64 位整数键做向量化 searchsorted 行切片，消除重复重建稀疏雅可比导致 0% 命中的性能退化。
        cand_packed_keys = None
        if (
            candidate_h is None
            and table is not None
            and getattr(table, "device_type_code", None) is not None
            and getattr(table, "meas_type_code", None) is not None
            and getattr(table, "device_pos", None) is not None
            and int(len(candidates)) > 0
        ):
            dt_c = np.asarray(table.device_type_code, dtype=np.int64).reshape(-1)
            mt_c = np.asarray(table.meas_type_code, dtype=np.int64).reshape(-1)
            dp_c = np.asarray(table.device_pos, dtype=np.int64).reshape(-1)
            if dt_c.size == candidate_count and mt_c.size == candidate_count and dp_c.size == candidate_count:
                cand_packed_keys = ((dt_c & 0xFFFF) << 44) | ((mt_c & 0xFFFF) << 28) | (dp_c & 0x0FFFFFFF)
                if (
                    cache is not None
                    and cache.get("n_state") == self.n_state
                    and cache.get("pool_sorted_keys") is not None
                    and cache.get("pool_H") is not None
                    and cache.get("x_snap") is not None
                    and np.array_equal(x, cache["x_snap"])
                ):
                    pool_sk = cache["pool_sorted_keys"]
                    pool_ord = cache["pool_order"]
                    if pool_sk.size >= candidate_count:
                        pos_hit = np.searchsorted(pool_sk, cand_packed_keys)
                        in_b = pos_hit < pool_sk.size
                        if bool(np.all(in_b)) and bool(np.array_equal(pool_sk[pos_hit], cand_packed_keys)):
                            matched_rows = pool_ord[pos_hit]
                            pool_h = cache["pool_H"]
                            candidate_h = pool_h[matched_rows]
                            self._weak_direction_candidate_jacobian_cache = {
                                **cache,
                                "key": cache_key,
                                "candidates": candidates,
                                "H": candidate_h,
                            }
        if candidate_h is None:
            start = time.perf_counter() if self.profile_enabled else None
            candidate_h = self.jacobian_sparse(x, candidates)
            if start is not None:
                self._record_profile_time("init.weak_direction_candidate_jacobian", time.perf_counter() - start)
            new_cache: Dict[str, Any] = {
                "key": cache_key,
                "candidates": candidates,
                "H": candidate_h,
                "n_state": self.n_state,
            }
            if cand_packed_keys is not None and getattr(candidate_h, "format", None) == "csr":
                order_p = np.argsort(cand_packed_keys, kind="mergesort")
                sorted_k = cand_packed_keys[order_p]
                # 仅在候选键无重复时启用精确键->行号映射，确保零歧义
                if sorted_k.size <= 1 or bool(np.all(sorted_k[1:] > sorted_k[:-1])):
                    new_cache["pool_sorted_keys"] = sorted_k
                    new_cache["pool_order"] = order_p
                    new_cache["pool_H"] = candidate_h
                    new_cache["x_snap"] = np.asarray(x, dtype=np.float64).copy()
            self._weak_direction_candidate_jacobian_cache = new_cache
        start = time.perf_counter() if self.profile_enabled else None
        scores = np.abs(candidate_h @ direction)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if start is not None:
            self._record_profile_time("init.weak_direction_candidate_scores", time.perf_counter() - start)
        if scores.size != len(candidates) or not np.any(scores > 0.0):
            return np.arange(min(int(max_add), candidate_count), dtype=np.int64)
        positive = np.flatnonzero(scores > 0.0)
        if positive.size > max_add:
            top = positive[np.argpartition(-scores[positive], max_add - 1)[:max_add]]
            order = top[np.argsort(-scores[top], kind="stable")]
        else:
            order = positive[np.argsort(-scores[positive], kind="stable")]
        selected = np.asarray(order[:max_add], dtype=np.int64)
        if selected.size:
            return selected
        return np.arange(min(int(max_add), candidate_count), dtype=np.int64)

    def _reference_sample_mask(self, table: MeasurementTable, valid: np.ndarray) -> np.ndarray:
        """只排除参考选择的样本，保留原始量测和预筛统计。"""
        excluded = self._excluded_reference_idx
        if excluded is None:
            return valid
        return valid & ~np.isin(table.idx, excluded)

    def _restore_reference_inputs(self) -> bool:
        # 上一次剔除后的状态布局供结果回代使用。新一轮求解从原始输入开始。
        if self._excluded_reference_idx is None:
            return False
        self.prepare(network=self.network, measurements=copy_meas_ppc(self.meas_ppc))
        return True

    def _fixed_voltage_references(self):
        return tuple(
            getattr(side, "ref_voltages", {})
            for side in (self, self._ac_sub_estimator, self._dc_sub_estimator)
        )

    def _refit_after_reference_removal(self, result, removed, verbose):
        """参考变化时重建状态列、量测计划和因子，并以最终保留的行重新估计。"""
        if result is None or not removed:
            return result
        voltage_types = {"V", "V_GEN", "V_LOAD", "V_FROM", "V_TO", "V_THIRD", "V_AC", "V_DC"}
        excluded = [item.measurement.idx for item in removed if item.measurement.meas_type in voltage_types]
        if not excluded or not any(self._fixed_voltage_references()):
            return result

        # 从已归一化的内存输入重建，避免重读文件，不能沿用旧状态列或旧可观测性。
        replacement = type(self)(
            e_file=self.e_file, meas_file=self.meas_file, parameters=self.params,
            profile=self.profile_enabled, matrix_dump_dir=self.matrix_dump_dir,
            power_flow_linear_solver=self.power_flow_linear_solver, auto_prepare=False,
            network=self.network, measurements=copy_meas_ppc(self.meas_ppc),
        )
        replacement._excluded_reference_idx = np.asarray(excluded, dtype=np.int64)
        replacement.prepare()
        if replacement._fixed_voltage_references() == self._fixed_voltage_references():
            return result
        replacement._array_only_estimate_result = self._array_only_estimate_result
        retained = TableBackedMeasurementList(result.measurement_table, normalized=True)
        refit = replacement.estimate(measurements=retained, verbose=verbose)
        if (
            not bool(getattr(refit, "converged", False))
            and refit.x is not None
            and np.all(np.isfinite(refit.x))
        ):
            # 若平启动单轮精算偶发未达收敛，以当前最佳解为初值再做一次全步收口
            refit_warm = replacement.estimate(measurements=retained, x0=refit.x.copy(), verbose=verbose)
            if refit_warm is not None and (
                bool(refit_warm.converged)
                or (
                    np.isfinite(float(refit_warm.objective))
                    and (not np.isfinite(float(refit.objective)) or float(refit_warm.objective) < float(refit.objective))
                )
            ):
                refit_warm.iterations = int(refit.iterations) + int(refit_warm.iterations)
                refit = refit_warm
        # 防御性兜底：若原解满秩但参考电压量测全部被剔导致某个参考节点丢失并引发终局亏秩，
        # 按与标称 1.0 p.u. 偏离度逐条恢复最健康电压表计并重建参考基准直至恢复满秩。
        orig_obs = getattr(result, "observability", None)
        refit_obs = getattr(refit, "observability", None)
        if (
            orig_obs is not None
            and bool(getattr(orig_obs, "observable", False))
            and refit_obs is not None
            and (not bool(getattr(refit_obs, "observable", True)))
            and int(getattr(refit_obs, "deficiency", 0) or 0) > 0
        ):
            orig_ref_keys = [set(d.keys()) for d in self._fixed_voltage_references()]
            new_ref_keys = [set(d.keys()) for d in replacement._fixed_voltage_references()]
            if any(o_k - n_k for o_k, n_k in zip(orig_ref_keys, new_ref_keys)):
                v_rem_cands = [
                    (
                        abs(float(item.measurement.value) - 1.0)
                        if np.isfinite(float(item.measurement.value))
                        else float("inf"),
                        pos_i,
                    )
                    for pos_i, item in enumerate(removed)
                    if item.measurement.meas_type in voltage_types
                ]
                v_rem_cands.sort(key=lambda t: t[0])
                restored_idx_set: set[int] = set()
                cur_excluded = list(excluded)
                for _, rem_pos_i in v_rem_cands[:16]:
                    cand_idx = int(removed[rem_pos_i].measurement.idx)
                    if cand_idx not in cur_excluded:
                        continue
                    trial_excluded = [ix for ix in cur_excluded if ix != cand_idx]
                    trial_rep = type(self)(
                        e_file=self.e_file, meas_file=self.meas_file, parameters=self.params,
                        profile=self.profile_enabled, matrix_dump_dir=self.matrix_dump_dir,
                        power_flow_linear_solver=self.power_flow_linear_solver, auto_prepare=False,
                        network=self.network, measurements=copy_meas_ppc(self.meas_ppc),
                    )
                    trial_rep._excluded_reference_idx = np.asarray(trial_excluded, dtype=np.int64) if trial_excluded else None
                    trial_rep.prepare()
                    trial_ref_keys = [set(d.keys()) for d in trial_rep._fixed_voltage_references()]
                    prev_lost_cnt = sum(len(o_k - n_k) for o_k, n_k in zip(orig_ref_keys, new_ref_keys))
                    trial_lost_cnt = sum(len(o_k - t_k) for o_k, t_k in zip(orig_ref_keys, trial_ref_keys))
                    if trial_lost_cnt >= prev_lost_cnt:
                        continue
                    cur_excluded = trial_excluded
                    restored_idx_set.add(cand_idx)
                    replacement = trial_rep
                    new_ref_keys = trial_ref_keys
                    if trial_lost_cnt == 0:
                        break
                if restored_idx_set:
                    kept_idx = set(np.asarray(result.measurement_table.idx, dtype=np.int64).tolist()) | restored_idx_set
                    all_tbl = getattr(replacement.measurements, "table", None)
                    if all_tbl is not None and hasattr(all_tbl, "idx"):
                        keep_rows_rb = np.flatnonzero(np.isin(np.asarray(all_tbl.idx, dtype=np.int64), list(kept_idx)))
                        retained_rb = TableBackedMeasurementList(all_tbl.take(keep_rows_rb), normalized=True)
                    else:
                        retained_rb = retained
                    replacement._array_only_estimate_result = self._array_only_estimate_result
                    refit_rb = replacement.estimate(measurements=retained_rb, verbose=verbose)
                    if refit_rb is not None and bool(getattr(getattr(refit_rb, "observability", None), "observable", False)):
                        refit = refit_rb
                        # 原地同步剔除列表，确保调用方拿到的 removed 与保留量测集完全一致
                        removed[:] = [it for it in removed if int(it.measurement.idx) not in restored_idx_set]
        refit.total_iterations = result.total_iterations + refit.iterations
        refit.bdr_rounds = result.bdr_rounds
        self.__dict__.clear()
        self.__dict__.update(replacement.__dict__)
        return refit

    def estimate_with_bad_data_removal(
        self,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: bool = False,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        self._restore_reference_inputs()
        prev_acc = self._bdr_iter_accum
        prev_mem = self._bdr_bucket_scale_memory
        prev_upd = self._bdr_update_scale_memory
        acc = [0, 0]
        self._bdr_iter_accum = acc
        self._bdr_bucket_scale_memory = new_bdr_scale_memory()
        # 尊重调用方/默认策略：仅收敛轮才写 scale_memory，严禁硬编码 True 导致未收敛轮畸变残差污染记忆
        self._bdr_update_scale_memory = bool(prev_upd)
        try:
            res_out, rem_out = self._estimate_with_bad_data_removal_impl(
                threshold=threshold,
                max_remove=max_remove,
                max_remove_per_round=max_remove_per_round,
                verbose=verbose,
            )
            if res_out is not None:
                res_out.total_iterations = max(int(res_out.iterations), int(acc[0]))
                res_out.bdr_rounds = max(1, int(acc[1]))
        finally:
            self._bdr_iter_accum = prev_acc
            self._bdr_bucket_scale_memory = prev_mem
            self._bdr_update_scale_memory = prev_upd
        return self._refit_after_reference_removal(res_out, rem_out, verbose), rem_out

    def _bad_data_protected_mask(
        self,
        table: MeasurementTable,
        *,
        is_multi_energy: bool = False,
    ) -> np.ndarray:
        """返回硬物理约束及估计器内部自动合成伪量测的不可删保护掩码（保留外部输入伪量测的可辨识性）。"""
        del is_multi_energy
        prot = measurement_table_bad_data_protected_mask(table)
        max_raw = int(self._raw_input_max_idx)
        idx_arr = np.asarray(table.idx, dtype=np.int64)
        if idx_arr.size == prot.size:
            st_arr = measurement_table_status_code(table)
            if st_arr.size == prot.size:
                w_arr_p = np.asarray(table.weight, dtype=np.float64)
                demoted_mask = (st_arr == MEAS_STATUS_PSEUDO) & (w_arr_p > 0.0) & (w_arr_p <= 1.01e-4)
                prot = prot | ((st_arr == MEAS_STATUS_PSEUDO) & (idx_arr > max_raw)) | demoted_mask
        return prot

    def build_se_result(
        self,
        result: EstimateResult,
        bad_items: Optional[Sequence[BadDataItem]] = None,
        normalized_residual: Optional[Sequence[float]] = None,
        threshold: Optional[float] = None,
        result_mode: str = "full",
    ) -> Optional[SEResult]:
        """Build the structured state-estimation result snapshot after WLS."""
        mode = normalize_seresult_result_mode(result_mode)
        if mode in ("none", "array"):
            self.se_result = None
            return None
        if bad_items is None or normalized_residual is None:
            computed_bad_items, computed_normalized = self.identify_bad_data(result, threshold)
            if bad_items is None:
                bad_items = computed_bad_items
            if normalized_residual is None:
                normalized_residual = computed_normalized
        all_table = getattr(self.measurements, "table", None)
        prefilter_reasons = getattr(all_table, "prefilter_reason", getattr(self, "_prefilter_reasons", None))
        if mode == "summary":
            self.se_result = build_seresult_summary_from_table(
                result,
                bad_items=bad_items,
                all_measurement_table=all_table,
                active_source_rows=self.active_measurement_rows,
                prefilter_reasons=prefilter_reasons,
            )
            return self.se_result
        self.se_result = build_seresult_full_from_table(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            all_measurement_table=all_table,
            active_source_rows=self.active_measurement_rows,
            prefilter_reasons=prefilter_reasons,
        )
        return self.se_result

    def write_back(
        self,
        result: EstimateResult,
        *,
        bad_items: Optional[Sequence[BadDataItem]] = None,
        normalized_residual: Optional[Sequence[float]] = None,
        threshold: Optional[float] = None,
        result_mode: str = "full",
    ) -> Optional[SEResult]:
        """Store estimate_result / bad-data / se_result after run()."""
        self.estimate_result = result
        self.converged = bool(result.converged)
        self.iterations = int(result.iterations)
        if getattr(result, "observability", None) is not None:
            self.observability_result = result.observability
        if bad_items is None or normalized_residual is None:
            computed_bad_items, computed_normalized = self.identify_bad_data(result, threshold)
            if bad_items is None:
                bad_items = computed_bad_items
            if normalized_residual is None:
                normalized_residual = computed_normalized
        self.bad_items = list(bad_items)
        self.normalized_residual = np.asarray(normalized_residual, dtype=np.float64)
        return self.build_se_result(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            threshold=threshold,
            result_mode=result_mode,
        )

    def _run_electric_lifecycle(
        self,
        *,
        mode: str,
        threshold: float,
        remove_bad_data: bool,
        max_remove: Optional[int],
        max_remove_per_round: Optional[int],
        skip_bad_data: bool,
        verbose: bool,
        final_diagnostics: bool,
        observability: Optional[ObservabilityResult],
        array_only_estimate_result: bool,
        keep_array_only_runtime: bool = False,
    ) -> Optional[SEResult]:
        """执行电侧估计统一主流程（可观测性分析 -> WLS/BDR -> 坏数据复用 -> 写回结果）。"""
        if self._restore_reference_inputs():
            observability = None
        needs_bad_data = not skip_bad_data
        if observability is None:
            observability = self.observability_analysis()
        self.observability_result = observability
        removed: List[BadDataItem] = []
        previous_array_only = bool(self._array_only_estimate_result)
        previous_fast_verify = bool(self._bad_data_fast_final_verify)
        previous_skip_post_refresh = bool(self._skip_post_bdr_factor_refresh)
        self._array_only_estimate_result = bool(array_only_estimate_result)
        self._bad_data_fast_final_verify = mode in ("array", "none")
        self._skip_post_bdr_factor_refresh = bool(skip_bad_data)
        try:
            if remove_bad_data:
                result, removed = self.estimate_with_bad_data_removal(
                    threshold=threshold,
                    max_remove=max_remove,
                    max_remove_per_round=max_remove_per_round,
                    verbose=verbose,
                )
            else:
                result = self.estimate(
                    verbose=verbose,
                    final_diagnostics=final_diagnostics and needs_bad_data,
                    observability=observability,
                )
        finally:
            self._array_only_estimate_result = previous_array_only
            self._bad_data_fast_final_verify = previous_fast_verify
            self._skip_post_bdr_factor_refresh = previous_skip_post_refresh
            if keep_array_only_runtime:
                self._array_only_runtime = True
        populate_bad_data_device_names(removed, self.measurement_device_names)
        self.removed_bad_data = removed
        if skip_bad_data:
            bad_items: List[BadDataItem] = []
            normalized = np.array([], dtype=np.float64)
        else:
            cached_bad = self._last_bad_data_cache
            if (
                isinstance(cached_bad, tuple)
                and len(cached_bad) >= 4
                and cached_bad[0] == id(result)
                and (len(cached_bad) < 5 or match_weakref_or_obj(cached_bad[4], result))
                and float(cached_bad[1]) == float(threshold)
            ):
                bad_items, normalized = list(cached_bad[2]), cached_bad[3]
            else:
                bad_items, normalized = self.identify_bad_data(result, threshold)
        return self.write_back(
            result,
            bad_items=bad_items,
            normalized_residual=normalized,
            threshold=threshold,
            result_mode=mode,
        )

    def _voltage_reference_samples(
        self, component_by_pos: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """合并本域、换流器与跨母线联络设备的定压样本，保持位置、值和权重同序。"""
        parts = []
        for prefix in ("_real_voltage_sample", "_extra_voltage_sample"):
            pos = np.asarray(getattr(self, prefix + "_pos", ()), dtype=np.int64)
            if pos.size:
                parts.append((pos, getattr(self, prefix + "_val"), getattr(self, prefix + "_weight")))

        # 同一拓扑母线只计一次，跨母线时对端沿用原量测权重。
        src = np.asarray(self._dual_tie_voltage_src_pos, dtype=np.int64)
        if src.size:
            other = self._dual_tie_voltage_oth_pos
            comp = np.asarray(component_by_pos, dtype=np.int64)
            valid = np.flatnonzero((src >= 0) & (src < comp.size) & (other >= 0) & (other < comp.size))
            rows = valid[comp[src[valid]] != comp[other[valid]]]
            if rows.size:
                parts.append((other[rows], self._dual_tie_voltage_val[rows], self._dual_tie_voltage_weight[rows]))
        if not parts:
            return np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)
        if len(parts) == 1:
            return parts[0]
        positions, values, weights = zip(*parts)
        return np.concatenate(positions), np.concatenate(values), np.concatenate(weights)

    def _effective_voltage_min(self) -> float:
        """统一有效电压盒下界（取 voltage_floor 与 voltage_min 的较大者，防止活跃集、KKT 与 ALM 口径分裂）。"""
        v_floor = float(self.voltage_floor or 0.0)
        v_min = float(getattr(self, "voltage_min", v_floor) or v_floor)
        return max(v_floor, v_min)

    def _effective_pseudo_quota_max(self) -> Optional[int]:
        """统一读取估计器的伪量测配额上限（优先尊重实例覆写，其次 params 配置；<=0 返回 None）。"""
        params = self.params
        p_val = getattr(params, "targeted_pseudo_measurement_max", None) if params is not None else None
        inst_val = getattr(self, "targeted_pseudo_measurement_max", None)
        raw = inst_val if inst_val is not None else p_val
        if raw is None:
            return None
        val = int(raw)
        return val if val > 0 else None

    def _invalidate_estimate_factor_caches(self) -> None:
        """清空估计器挂接的 CHOLMOD/线性因子、杠杆及全部 BDR 诊断缓存（用于热启动原地覆盖 result 后防止复用脏因子或撞键）。"""
        self._last_estimate_cholmod_factor = None
        self._last_estimate_linear_factor = None
        self._last_factor_snapshot = None
        self._last_leverage_cache = None
        self._last_adaptive_bad_threshold = None
        self._last_bad_data_cache = None
        self._last_unmasked_pseudo_rows = set()
        rt = self._last_estimate_aat_runtime
        if isinstance(rt, tuple) and len(rt) >= 1 and rt[0] is not None and hasattr(rt[0], "invalidate_cached_factor"):
            rt[0].invalidate_cached_factor()

    _node_id_lookup_attr_pair: Tuple[str, str] = ("_node_idx_lookup_ids", "_node_idx_lookup_pos")
    _rank_restoring_node_device_type: int = -1
    _rank_restoring_ignored_meas_type: Optional[int] = None

    def _real_voltage_observed_solver_pos_mask(self) -> np.ndarray:
        """返回被真实电压量测直接或经零阻抗连通分量覆盖的求解器节点位置掩码（AC / DC 共享）。"""
        observed_pos_mask = self._real_voltage_observation_pos_mask_cache
        n_nodes = int(getattr(self, "n_nodes", 0))
        comp_by_pos_ref = getattr(self, "zero_tie_component_by_pos", None)
        comp_offsets_ref = getattr(self, "zero_tie_component_offsets", None)
        can_cache = isinstance(observed_pos_mask, np.ndarray) and int(observed_pos_mask.size) == n_nodes
        if can_cache:
            cache = self._real_voltage_observed_solver_pos_mask_cache
            if (
                isinstance(cache, tuple)
                and len(cache) == 5
                and cache[0] is observed_pos_mask
                and cache[1] == n_nodes
                and cache[2] is comp_by_pos_ref
                and cache[3] is comp_offsets_ref
            ):
                return cache[4].copy()
        if can_cache:
            covered_voltage_pos = np.asarray(observed_pos_mask, dtype=bool).copy()
        else:
            observed_voltage = self._real_voltage_observation_nodes()
            covered_voltage_pos = np.zeros(n_nodes, dtype=bool)
            if observed_voltage:
                observed_node_idx = np.fromiter(
                    (int(node_idx) for node_idx in observed_voltage.keys()),
                    dtype=np.int64,
                    count=len(observed_voltage),
                )
                ids_attr, pos_attr = self._node_id_lookup_attr_pair
                lookup_ids = np.asarray(getattr(self, ids_attr, ()), dtype=np.int64)
                lookup_pos = np.asarray(getattr(self, pos_attr, ()), dtype=np.int64)
                if lookup_ids.size and lookup_pos.size:
                    pos = np.searchsorted(lookup_ids, observed_node_idx)
                    in_range = pos < lookup_ids.size
                    if np.any(in_range):
                        idx = np.flatnonzero(in_range)
                        matched = lookup_ids[pos[idx].astype(np.intp, copy=False)] == observed_node_idx[idx]
                        if np.any(matched):
                            solver_pos = lookup_pos[pos[idx[matched]].astype(np.intp, copy=False)]
                            valid_solver = (solver_pos >= 0) & (solver_pos < covered_voltage_pos.size)
                            if np.any(valid_solver):
                                covered_voltage_pos[solver_pos[valid_solver].astype(np.intp, copy=False)] = True
        if not np.any(covered_voltage_pos):
            if can_cache:
                self._real_voltage_observed_solver_pos_mask_cache = (
                    observed_pos_mask,
                    n_nodes,
                    comp_by_pos_ref,
                    comp_offsets_ref,
                    covered_voltage_pos.copy(),
                )
            return covered_voltage_pos
        component_by_pos = comp_by_pos_ref
        component_offsets = comp_offsets_ref
        if component_by_pos is not None and component_offsets is not None and covered_voltage_pos.size:
            component_by_pos = np.asarray(component_by_pos, dtype=np.int64)
            component_count = max(0, int(np.asarray(component_offsets, dtype=np.int64).size) - 1)
            valid_component = (
                component_count > 0
                and component_by_pos.size == covered_voltage_pos.size
                and np.all((component_by_pos >= 0) & (component_by_pos < component_count))
            )
            if valid_component:
                component_observed = np.zeros(component_count, dtype=bool)
                observed_pos = np.flatnonzero(covered_voltage_pos).astype(np.int64, copy=False)
                if observed_pos.size:
                    component_observed[component_by_pos[observed_pos.astype(np.intp, copy=False)].astype(np.intp, copy=False)] = True
                    covered_voltage_pos = component_observed[component_by_pos.astype(np.intp, copy=False)]
        if can_cache:
            self._real_voltage_observed_solver_pos_mask_cache = (
                observed_pos_mask,
                n_nodes,
                comp_by_pos_ref,
                comp_offsets_ref,
                covered_voltage_pos.copy(),
            )
        return covered_voltage_pos

    def _rank_restoring_candidate_measurements(self) -> MeasurementTableView:
        """从无效真实设备量测中构造低权重补秩候选伪量测（排除节点电压与忽略相角，AC / DC 共享）。"""
        table = getattr(self.measurements, "table", None)
        if table is None or int(table.idx.size) != len(self.measurements):
            table = measurement_table_from_measurements(self.measurements, device_type_codes=DEVICE_TYPE_CODES)
        device_type_code = np.asarray(table.device_type_code, dtype=np.int16)
        ensure_mt = getattr(self, "_ensure_table_meas_type_codes", None)
        if callable(ensure_mt):
            meas_type_code = ensure_mt(table)
        else:
            meas_type_code = getattr(table, "meas_type_code", None)
            if meas_type_code is None or np.asarray(meas_type_code).size != int(table.idx.size):
                warnings.warn(
                    f"{self._estimator_label} rank-restoring candidates require meas_type_code; string fallback is disabled.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                meas_type_code = np.zeros(int(table.idx.size), dtype=np.int16)
                table.meas_type_code = meas_type_code
            else:
                meas_type_code = np.asarray(meas_type_code, dtype=np.int16)

        def _empty_view() -> MeasurementTableView:
            empty_tbl = self._pseudo_measurement_table((), (), (), (), (), self.pseudo_measurement_weight_pq)
            return MeasurementTableView(empty_tbl, normalized=True)

        device_pos = getattr(table, "device_pos", None)
        if device_pos is None or np.asarray(device_pos).size != int(table.idx.size):
            warnings.warn(
                f"{self._estimator_label} rank-restoring candidates require measurement device_pos; "
                "name-based index rebuild is disabled.",
                RuntimeWarning,
                stacklevel=2,
            )
            return _empty_view()
        device_pos = np.asarray(device_pos, dtype=np.int64)
        existing_key_array = self._active_measurement_key_array_ref()
        next_idx = self._next_measurement_idx()
        w_arr = np.asarray(table.weight, dtype=np.float64)
        v_arr = np.asarray(table.value, dtype=np.float64)
        invalid_mask = (
            (~np.asarray(table.valid, dtype=bool))
            & np.isfinite(w_arr)
            & (w_arr > 0.0)
            & np.isfinite(v_arr)
        )
        # 排除已被预过滤拦截的物理异常/超限/非有限/死岛行，禁止将其当作健康历史量测拉回补秩；
        # 但放行仅标记原始失活的 REASON_INVALID ("invalid")，保持历史失活量测补秩机制可用。
        pf_reasons = getattr(table, "prefilter_reason", None)
        if pf_reasons is None or len(pf_reasons) != v_arr.size:
            pf_reasons = getattr(self, "_prefilter_reasons", None)
        if pf_reasons is not None and len(pf_reasons) > 0:
            from secore.meas_prefilter import REASON_INVALID as _PF_REASON_INVALID

            pf_arr = np.asarray(pf_reasons, dtype=object)
            n_pf = min(int(pf_arr.size), int(v_arr.size))
            if n_pf > 0:
                pf_sub = pf_arr[:n_pf]
                has_pf_reason = (pf_sub != None) & (pf_sub != "") & (pf_sub != _PF_REASON_INVALID)  # noqa: E711
                invalid_mask[:n_pf] &= ~has_pf_reason
        invalid_rows = np.flatnonzero(invalid_mask)
        if invalid_rows.size == 0:
            return _empty_view()
        available, scale, _from_pos, _to_pos = self._measurement_scale_for_codes(
            device_type_code[invalid_rows],
            device_pos[invalid_rows],
            meas_type_code[invalid_rows],
        )
        candidate_mask = (device_pos[invalid_rows] >= 0) & np.asarray(available, dtype=bool)
        if self._rank_restoring_ignored_meas_type is not None:
            candidate_mask &= meas_type_code[invalid_rows] != int(self._rank_restoring_ignored_meas_type)
        if self._rank_restoring_node_device_type >= 0:
            candidate_mask &= ~(
                (device_type_code[invalid_rows] == int(self._rank_restoring_node_device_type))
                & (meas_type_code[invalid_rows] == MEAS_TYPE_V)
            )
        candidate_rows = invalid_rows[candidate_mask]
        if candidate_rows.size == 0:
            return _empty_view()
        keys = self._active_measurement_key_array(
            device_type_code[candidate_rows].astype(np.int64, copy=False),
            device_pos[candidate_rows].astype(np.int64, copy=False),
            meas_type_code[candidate_rows].astype(np.int64, copy=False),
        )
        keep = np.ones(candidate_rows.size, dtype=bool)
        if existing_key_array.size:
            keep &= ~self._active_measurement_key_membership(keys)
        if keys.size:
            _unique_keys, first_pos = np.unique(keys, return_index=True)
            first_mask = np.zeros(keys.size, dtype=bool)
            first_mask[first_pos.astype(np.intp, copy=False)] = True
            keep &= first_mask
        rows = candidate_rows[keep].astype(np.int64, copy=False)
        if rows.size == 0:
            return _empty_view()
        scale_rows = scale[candidate_mask][keep]
        raw_vals = np.asarray(table.value, dtype=np.float64)[rows]
        norm_row_mask = getattr(table, "_normalized_row_mask", None)
        if norm_row_mask is not None and len(norm_row_mask) > 0:
            # 优先核验逐行标幺化掩码：容器 normalized=True 仅表示在线有效行已完成标幺化，
            # 历史失活（valid=False）行仍可能是原始有名值，必须逐行按 _normalized_row_mask 区分缩放
            nm_arr = np.asarray(norm_row_mask, dtype=bool)
            already_norm = np.zeros(rows.size, dtype=bool)
            in_nm = rows < int(nm_arr.size)
            if np.any(in_nm):
                already_norm[in_nm] = nm_arr[rows[in_nm]]
            scaled_vals = np.divide(
                raw_vals,
                scale_rows,
                out=np.zeros(rows.size, dtype=np.float64),
                where=np.abs(scale_rows) > 1e-12,
            )
            values = np.where(already_norm, raw_vals, scaled_vals)
        elif bool(getattr(table, "normalized", False) or getattr(self.measurements, "normalized", False)):
            values = raw_vals.copy()
        else:
            values = np.divide(
                raw_vals,
                scale_rows,
                out=np.zeros(rows.size, dtype=np.float64),
                where=np.abs(scale_rows) > 1e-12,
            )
        empty_obj = np.asarray([], dtype=object)
        candidate_table = self._pseudo_measurement_table(
            empty_obj,
            empty_obj,
            empty_obj,
            empty_obj,
            values,
            self.pseudo_measurement_weight_pq,
            idx_start=next_idx,
            device_type_codes=device_type_code[rows],
            meas_type_codes=meas_type_code[rows],
            device_positions=device_pos[rows],
        )
        return MeasurementTableView(candidate_table, normalized=True)

    # ------------------------------------------------------------------
    # 伪量测表构造与追加（AC / DC 公共实现，差异通过类属性与钩子方法表达）
    # ------------------------------------------------------------------
    #: 伪量测表是否显式填充 device_name_id=-1 及缺省 device_pos=-1（DC 为 True，AC 保留 None 语义）
    _pseudo_table_fill_device_ids: bool = True
    #: 禁止生成伪量测的量测类型码及其报错信息（AC 禁止相角伪量测）
    _pseudo_forbidden_meas_type_codes: Tuple[int, ...] = ()
    _pseudo_forbidden_meas_type_message: str = "pseudo measurement meas_type_code is prohibited"

    def _measurement_table_snapshot(self) -> MeasurementTable:
        """返回当前全量量测对应的 MeasurementTable（子类按自身量测容器实现）。"""
        raise NotImplementedError

    def _pseudo_append_base_table(self) -> Optional[MeasurementTable]:
        """返回追加伪量测时作为基底的量测表；返回 None 表示跳过追加。"""
        return self._measurement_table_snapshot()

    def _after_pseudo_table_append(self) -> None:
        """伪量测追加完成后的缓存失效钩子（默认无操作）。"""

    def _effective_pseudo_pq_weight(self) -> float:
        """按当前实测有效功率量级计算无量纲归零功率伪量测安全弱权重，防止重载系统中 z=0 伪量测产生 >10σ 假拉力。"""
        base_w = float(self.pseudo_measurement_weight_pq)
        if not np.isfinite(base_w) or base_w <= 1.0e-6:
            return base_w
        base_table = None
        try:
            base_table = self._pseudo_append_base_table()
        except Exception:
            base_table = None
        if base_table is None:
            act_m = getattr(self, "active_measurements", None)
            base_table = getattr(act_m, "table", None) if act_m is not None else None
        if base_table is None or getattr(base_table, "idx", None) is None or int(base_table.idx.size) == 0:
            return base_w
        cache_key = (obj_id_key(base_table), int(base_table.idx.size), base_w)
        cached = self._effective_pseudo_pq_weight_cache
        if (
            isinstance(cached, tuple)
            and len(cached) == 3
            and cached[0] == cache_key
            and match_weakref_or_obj(cached[2], base_table)
        ):
            return float(cached[1])
        eff_w = base_w
        mt_arr = getattr(base_table, "meas_type_code", None)
        w_arr = getattr(base_table, "weight", None)
        z_arr = getattr(base_table, "value", None)
        v_arr = getattr(base_table, "valid", None)
        if mt_arr is not None and w_arr is not None and z_arr is not None and v_arr is not None:
            mt_i = np.asarray(mt_arr, dtype=np.int16)
            w_f = np.asarray(w_arr, dtype=np.float64)
            z_f = np.asarray(z_arr, dtype=np.float64)
            v_b = np.asarray(v_arr, dtype=bool)
            if mt_i.size == w_f.size == z_f.size == v_b.size and mt_i.size > 0:
                st_arr = measurement_table_status_code(base_table)
                non_pseudo = (
                    (np.asarray(st_arr, dtype=np.int16) != MEAS_STATUS_PSEUDO)
                    if (st_arr is not None and np.asarray(st_arr).size == mt_i.size)
                    else np.ones(mt_i.size, dtype=bool)
                )
                pq_real = (
                    v_b
                    & non_pseudo
                    & np.isfinite(w_f)
                    & (w_f > 0.0)
                    & (w_f < 1.0e5)
                    & np.isfinite(z_f)
                    & np.isin(mt_i, POWER_PSEUDO_MEAS_TYPE_CODES)
                )
                if int(np.count_nonzero(pq_real)) >= 4:
                    abs_z = np.abs(z_f[pq_real])
                    p90 = float(np.percentile(abs_z, 90.0))
                    p98 = float(np.percentile(abs_z, 98.0))
                    p99 = float(np.percentile(abs_z, 99.0))
                    # 用 30×P90 封顶防止极少数单点粗差抬爆尺度；仅在真正重载系统（P98 > 12 且 √w·S_eff > 1.5σ）触发缩放，
                    # 常规标幺网与一般高负荷多能稀疏网保持原 pseudo_measurement_weight_pq 恒等不变
                    s_eff = min(p99, 30.0 * max(p90, 1.0))
                    if (
                        np.isfinite(p98)
                        and np.isfinite(s_eff)
                        and p98 > 12.0
                        and (np.sqrt(base_w) * s_eff) > 1.5
                    ):
                        eff_w = max(1.0e-6, min(base_w, (0.50 / s_eff) ** 2))
        self._effective_pseudo_pq_weight_cache = (cache_key, float(eff_w), make_weakref_or_none(base_table))
        return float(eff_w)

    def _pseudo_measurement_table(
        self,
        names: Sequence[str],
        device_types: Sequence[str],
        device_names: Sequence[str],
        meas_types: Sequence[str],
        values: Sequence[float],
        weight: float,
        *,
        idx_start: int = 0,
        device_type_codes: Optional[Sequence[int]] = None,
        meas_type_codes: Optional[Sequence[int]] = None,
        device_positions: Optional[Sequence[int]] = None,
    ) -> MeasurementTable:
        """由类型码数组构造伪量测 MeasurementTable（严禁字符串回退）。"""
        fill_ids = bool(self._pseudo_table_fill_device_ids)
        row_count = max(
            len(values),
            len(names),
            0 if device_type_codes is None else len(device_type_codes),
            0 if meas_type_codes is None else len(meas_type_codes),
            0 if device_positions is None else len(device_positions),
        )
        if row_count == 0:
            empty_i64 = np.asarray([], dtype=np.int64)
            empty_obj = np.asarray([], dtype=object)
            empty_f = np.asarray([], dtype=np.float64)
            empty_b = np.asarray([], dtype=bool)
            empty_i16 = np.asarray([], dtype=np.int16)
            extra = {"device_name_id": empty_i64} if fill_ids else {}
            return MeasurementTable(
                idx=empty_i64,
                name=empty_obj,
                device_type=empty_obj,
                device_name=empty_obj,
                meas_type=empty_obj,
                weight=empty_f,
                valid=empty_b,
                value=empty_f,
                device_type_code=empty_i16,
                angle_mask=empty_b,
                status_code=empty_i16,
                rows_by_device_type_code={},
                meas_type_code=empty_i16,
                device_pos=empty_i64,
                **extra,
            )

        def object_array_or_empty(values_array, field_name: str) -> np.ndarray:
            array = np.asarray(values_array, dtype=object)
            if array.size == row_count:
                return array
            if array.size == 0:
                return np.asarray([], dtype=object)
            raise ValueError(f"pseudo measurement {field_name} array size does not match row count")

        name_array = object_array_or_empty(names, "name")
        device_type_array = object_array_or_empty(device_types, "device_type")
        device_name_array = object_array_or_empty(device_names, "device_name")
        meas_type_array = object_array_or_empty(meas_types, "meas_type")
        if device_type_codes is None:
            raise ValueError("pseudo measurement device_type_code array is required; string fallback is disabled")
        device_type_code = np.asarray(device_type_codes, dtype=np.int16)
        if device_type_code.size != row_count:
            raise ValueError("pseudo measurement device_type_code array size does not match row count")
        if meas_type_codes is None:
            raise ValueError("pseudo measurement meas_type_code array is required; string fallback is disabled")
        meas_type_code = np.asarray(meas_type_codes, dtype=np.int16)
        if meas_type_code.size != row_count:
            raise ValueError("pseudo measurement meas_type_code array size does not match row count")
        if self._pseudo_forbidden_meas_type_codes and np.any(
            np.isin(meas_type_code, np.asarray(self._pseudo_forbidden_meas_type_codes, dtype=np.int16))
        ):
            raise ValueError(self._pseudo_forbidden_meas_type_message)
        if device_positions is None:
            device_pos = np.full(row_count, -1, dtype=np.int64) if fill_ids else None
        else:
            device_pos = np.asarray(device_positions, dtype=np.int64)
            if device_pos.size != row_count:
                raise ValueError("pseudo measurement device_pos array size does not match row count")
        explicit_weight_array = not np.isscalar(weight)
        weight_array = (
            np.full(row_count, float(weight), dtype=np.float64)
            if not explicit_weight_array
            else np.asarray(weight, dtype=np.float64)
        )
        if weight_array.size != row_count:
            raise ValueError("pseudo measurement weight array size does not match row count")
        eff_weight_pq = (
            float(self.pseudo_measurement_weight_pq)
            if explicit_weight_array
            else self._effective_pseudo_pq_weight()
        )
        value_array, weight_array = normalize_pseudo_measurement_arrays(
            meas_type_code,
            np.asarray(values, dtype=np.float64),
            weight_array,
            weight_v=self.pseudo_measurement_weight_v,
            weight_pq=eff_weight_pq,
            preserve_explicit_pq_weight=explicit_weight_array,
            preserve_valid_v_prior=True,
        )
        extra = {"device_name_id": np.full(row_count, -1, dtype=np.int64)} if fill_ids else {}
        return MeasurementTable(
            idx=np.arange(int(idx_start), int(idx_start) + row_count, dtype=np.int64),
            name=name_array,
            device_type=device_type_array,
            device_name=device_name_array,
            meas_type=meas_type_array,
            weight=weight_array,
            valid=np.ones(row_count, dtype=bool),
            value=value_array,
            device_type_code=device_type_code,
            angle_mask=np.zeros(row_count, dtype=bool),
            status_code=np.full(row_count, MEAS_STATUS_PSEUDO, dtype=np.int16),
            rows_by_device_type_code={
                int(code): np.flatnonzero(device_type_code == code).astype(np.int64, copy=False)
                for code in np.unique(device_type_code)
            },
            meas_type_code=meas_type_code,
            device_pos=device_pos,
            **extra,
        )

    def _append_pseudo_measurement_rows(
        self,
        next_idx: int,
        names: Sequence[str],
        device_types: Sequence[str],
        device_names: Sequence[str],
        meas_types: Sequence[str],
        values: Sequence[float],
        *,
        weights=None,
        record_summary: bool = True,
        device_type_codes: Optional[Sequence[int]] = None,
        meas_type_codes: Optional[Sequence[int]] = None,
        device_positions: Optional[Sequence[int]] = None,
    ) -> int:
        """构造并追加一批伪量测行，返回下一个可用量测序号。"""
        row_count = max(
            len(values),
            len(names),
            0 if device_type_codes is None else len(device_type_codes),
            0 if meas_type_codes is None else len(meas_type_codes),
            0 if device_positions is None else len(device_positions),
        )
        if row_count == 0:
            return int(next_idx)
        appended_table = self._pseudo_measurement_table(
            names,
            device_types,
            device_names,
            meas_types,
            values,
            self.pseudo_measurement_weight_pq if weights is None else weights,
            idx_start=int(next_idx),
            device_type_codes=device_type_codes,
            meas_type_codes=meas_type_codes,
            device_positions=device_positions,
        )
        self._append_pseudo_measurement_table(appended_table, record_summary=record_summary)
        return int(next_idx) + row_count

    def _append_pseudo_measurement_table(
        self,
        appended_table: MeasurementTable,
        *,
        record_summary: bool = True,
    ) -> MeasurementTable:
        """将伪量测表拼接到全量量测之后并同步设备分组、device_pos 与活跃量测键缓存，返回拼接前的基底表。"""
        row_count = int(appended_table.idx.size)
        if row_count == 0:
            return self._measurement_table_snapshot()
        base_table = self._pseudo_append_base_table()
        if base_table is None:
            return self._measurement_table_snapshot()
        base_count = int(base_table.idx.size)
        total_count = base_count + row_count
        base_device_pos = getattr(base_table, "device_pos", None)
        if base_device_pos is not None:
            base_device_pos = np.asarray(base_device_pos, dtype=np.int64)
        appended_device_pos = getattr(appended_table, "device_pos", None)
        if appended_device_pos is not None:
            appended_device_pos = np.asarray(appended_device_pos, dtype=np.int64)
        combined_table = concat_measurement_tables(base_table, appended_table)
        rows_by_code = {
            int(code): np.asarray(rows, dtype=np.int64).copy()
            for code, rows in rows_by_device_type_code(base_table).items()
        }
        for code, rows in rows_by_device_type_code(appended_table).items():
            tail_rows = np.asarray(rows, dtype=np.int64) + base_count
            if int(code) in rows_by_code:
                rows_by_code[int(code)] = np.concatenate((rows_by_code[int(code)], tail_rows))
            else:
                rows_by_code[int(code)] = tail_rows
        combined_table.rows_by_device_type_code = rows_by_code
        combined_device_pos = getattr(combined_table, "device_pos", None)
        if combined_device_pos is None or np.asarray(combined_device_pos).size != total_count:
            combined_device_pos = np.empty(total_count, dtype=np.int64)
            combined_device_pos.fill(-1)
            if base_device_pos is not None and base_device_pos.size == base_count:
                combined_device_pos[:base_count] = base_device_pos
            if appended_device_pos is not None and appended_device_pos.size == row_count:
                combined_device_pos[base_count:total_count] = appended_device_pos
        else:
            combined_device_pos = np.asarray(combined_device_pos, dtype=np.int64)
        combined_table.device_pos = combined_device_pos
        invalid_device_pos_count = 0
        if base_count and (base_device_pos is None or base_device_pos.size != base_count):
            invalid_device_pos_count += base_count
        if appended_device_pos is None or appended_device_pos.size != row_count:
            invalid_device_pos_count += row_count
        else:
            invalid_device_pos_count += int(np.count_nonzero(appended_device_pos < 0))
        if invalid_device_pos_count:
            warnings.warn(
                (
                    f"{self._estimator_label} pseudo measurement append found "
                    f"{invalid_device_pos_count} rows without valid device_pos; "
                    "name-based device lookup is disabled."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
        self.measurements = self._measurement_sequence_from_table(
            combined_table,
            normalized=getattr(self.measurements, "normalized", False),
        )
        self.measurement_table = combined_table
        base_max_idx = int(np.max(base_table.idx)) if int(base_table.idx.size) > 0 else 0
        app_max_idx = int(np.max(appended_table.idx)) if int(appended_table.idx.size) > 0 else 0
        self._max_measurement_idx = max(
            int(getattr(self, "_max_measurement_idx", 0) or 0),
            base_max_idx,
            app_max_idx,
        )
        self._after_pseudo_table_append()
        if record_summary:
            tail_type = np.asarray(appended_table.device_type_code, dtype=np.int16)
            tail_meas = np.asarray(appended_table.meas_type_code, dtype=np.int16)
            tail_pos = (
                appended_device_pos
                if appended_device_pos is not None and appended_device_pos.size == row_count
                else np.full(row_count, -1, dtype=np.int64)
            )
            valid_tail = tail_pos >= 0
            if np.any(valid_tail):
                measurement_keys = self._active_measurement_key_array(
                    tail_type[valid_tail].astype(np.int64, copy=False),
                    tail_pos[valid_tail].astype(np.int64, copy=False),
                    tail_meas[valid_tail].astype(np.int64, copy=False),
                )
                self._append_active_measurement_key_array_cache(measurement_keys)
        return base_table

    def _add_structural_rank_restoring_pseudo_measurements(self, max_add: int) -> int:
        """仅追加能提升结构可观测性的无效真实量测候选（作为低权伪量测）。"""
        candidates = self._rank_restoring_candidate_measurements()
        selected_indices = self._rank_restoring_candidate_indices(candidates, max_add)
        if selected_indices.size == 0:
            return 0
        next_idx = self._next_measurement_idx()
        base_table_before = self._measurement_table_snapshot()
        measurement_count_before = int(base_table_before.idx.size)
        candidate_table = getattr(candidates, "table", None)
        if candidate_table is None:
            return 0
        selected_rows = np.asarray(selected_indices, dtype=np.int64)
        selected_table = measurement_table_take(candidate_table, selected_rows)
        selected_count = int(selected_table.idx.size)
        selected_table.idx = np.arange(next_idx, next_idx + selected_count, dtype=np.int64)
        self._append_pseudo_measurement_table(selected_table)
        refreshed = self._incremental_update_active_measurement_indexes(
            MeasurementTableView(selected_table, normalized=True),
            source_row_start=measurement_count_before,
            master_table=base_table_before,
        )
        if not refreshed:
            self._refresh_active_measurement_indexes()
        return selected_count

    _power_flow_seed_device_meas_rules: Tuple[Tuple[int, Tuple[int, ...]], ...] = ()

    def _reset_subclass_measurement_plan_caches(self) -> None:
        """清空子类专属的向量化量测计划缓存槽位（由 AC / DC 子类按需覆盖）。"""

    def install_measurement_runtime(self, measurements) -> Dict[str, MeasurementPlanTable]:
        """安装电侧委托量测块为当前活跃数组运行时（AC / DC 共享基类实现）。"""
        plan_tables = self._measurement_plan_tables_for(measurements)
        common_table = self._common_measurement_plan_table(plan_tables).table
        self._jacobian_builder = SparseJacobianBuilder((len(measurements), self.n_state))
        self._jacobian_builder._assume_fixed_pattern = True
        self._active_measurement_plan_tables_cache = plan_tables
        self.active_measurements = measurements
        self.active_measurement_table = common_table
        self.active_measurement_rows = np.empty(0, dtype=np.int64)
        self.active_z = np.asarray(common_table.value, dtype=np.float64)
        self.active_weight = np.asarray(common_table.weight, dtype=np.float64)
        self.active_uniform_weight = self._uniform_weight(self.active_weight)
        self.active_weights_are_uniform = self.active_uniform_weight is not None
        self._allow_nonflat_fast_observability_certificate = True
        self._reset_subclass_measurement_plan_caches()
        self._active_normal_pattern = None
        self._active_normal_assembly_plan = None
        self._active_lower_normal_plan = None
        self._initial_observability_cache = None
        self._observability_matrix_cache = None
        self._weak_direction_candidate_jacobian_cache = None
        self._last_estimate_cholmod_factor = None
        self._last_estimate_linear_factor = None
        self._last_factor_snapshot = None
        self._last_bad_data_cache = None
        self._last_leverage_cache = None
        self._last_adaptive_bad_threshold = None
        self._last_estimate_aat_runtime = None
        self._last_unmasked_pseudo_rows = set()
        self._effective_pseudo_pq_weight_cache = None
        self._real_voltage_observed_solver_pos_mask_cache = None
        self._real_voltage_observation_pos_mask_cache = None
        if hasattr(self, "_invalidate_active_key_caches"):
            self._invalidate_active_key_caches()
        vector_plans = self._vector_plans_for_measurement_plan_tables(plan_tables)
        handled = np.zeros(len(measurements), dtype=bool)
        handled_valid = True
        for plan in vector_plans.values():
            plan_handled = np.asarray(plan.get("handled_mask", ()), dtype=bool)
            if plan_handled.size != handled.size:
                handled_valid = False
                break
            handled |= plan_handled
        self.active_measurements_are_vectorized = bool(handled_valid and np.all(handled))
        return plan_tables

    def _power_flow_seed_rows_from_arrays(
        self,
        table: MeasurementTable,
        processable_mask: np.ndarray,
        device_type_code: np.ndarray,
        meas_type_code: np.ndarray,
        device_pos: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """按子类声明的设备-量测类型规则提取非平启动潮流初值种子行（AC / DC 共享）。"""
        def empty_seed() -> Dict[str, np.ndarray]:
            return {
                "measurement_key": np.empty(0, dtype=np.int64),
                "ppc_row": np.empty(0, dtype=np.int64),
                "value": np.empty(0, dtype=np.float64),
            }

        rules = self._power_flow_seed_device_meas_rules
        if getattr(self, "flat_start", True) or not rules:
            return empty_seed()
        seed_rows_mask = np.zeros(device_type_code.shape, dtype=bool)
        for dev_code, meas_codes in rules:
            if len(meas_codes) == 1:
                seed_rows_mask |= (device_type_code == dev_code) & (meas_type_code == meas_codes[0])
            else:
                seed_rows_mask |= (device_type_code == dev_code) & np.isin(meas_type_code, meas_codes)
        rows = np.flatnonzero(processable_mask & seed_rows_mask & (device_pos >= 0)).astype(np.int64, copy=False)
        if rows.size == 0:
            return empty_seed()
        ppc_rows = self._measurement_ppc_rows_for_device_positions(device_type_code[rows], device_pos[rows])
        valid = ppc_rows >= 0
        if not np.any(valid):
            return empty_seed()
        rows = rows[valid]
        return {
            "measurement_key": self._active_measurement_key_array(
                device_type_code[rows],
                device_pos[rows],
                meas_type_code[rows],
            ).astype(np.int64, copy=False),
            "ppc_row": ppc_rows[valid].astype(np.int64, copy=False),
            "value": np.asarray(table.value, dtype=np.float64)[rows].astype(np.float64, copy=False),
        }

    def identify_bad_data(self, result: EstimateResult, threshold: Optional[float] = None) -> Tuple[List[BadDataItem], np.ndarray]:
        """基于测量杠杆率与势-流跨通道噪声包络辨识超阈值坏数据（AC / DC 共享基类实现）。"""

        def _apply_elec_env(
            per_row_thr,
            eff_threshold,
            measurement_table,
            *,
            result,
            normalized,
            weights,
            z_values,
            z_est_thr,
            leverage,
            protected_mask,
            critical_mask,
            update_scale_memory,
        ):
            ac_env_fn = getattr(self, "_apply_ac_potential_to_flow_envelope", None)
            if ac_env_fn is not None:
                z_est_thr_ac = z_est_thr
                return ac_env_fn(
                    per_row_thr,
                    eff_threshold,
                    measurement_table,
                    H=result.H,
                    residual=result.residual,
                    normalized=normalized,
                    weights=weights,
                    z_values=z_values,
                    z_est=z_est_thr_ac,
                    leverage=leverage,
                    protected_mask=protected_mask,
                    critical_mask=critical_mask,
                    update_scale_memory=update_scale_memory,
                )
            z_est_thr_dc = z_est_thr
            return self._apply_dc_potential_to_flow_envelope(
                per_row_thr,
                eff_threshold,
                measurement_table,
                state_x=result.x,
                residual=result.residual,
                normalized=normalized,
                weights=weights,
                z_values=z_values,
                z_est=z_est_thr_dc,
                leverage=leverage,
                protected_mask=protected_mask,
                critical_mask=critical_mask,
                update_scale_memory=update_scale_memory,
            )

        return run_electric_identify_bad_data(self, result, threshold, apply_envelope_fn=_apply_elec_env)

    def run(
        self,
        *,
        result_mode: str = "full",
        remove_bad_data: bool = False,
        bad_threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        skip_bad_data: bool = False,
        verbose: bool = False,
        final_diagnostics: bool = True,
        observability: Optional[ObservabilityResult] = None,
    ) -> Optional[SEResult]:
        mode = normalize_seresult_result_mode(result_mode)
        self._array_only_runtime = True
        if not self._prepared:
            self.prepare()
        threshold = self.params.bad_threshold if bad_threshold is None else bad_threshold
        return self._run_electric_lifecycle(
            mode=mode,
            threshold=threshold,
            remove_bad_data=remove_bad_data,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            skip_bad_data=skip_bad_data,
            verbose=verbose,
            final_diagnostics=final_diagnostics,
            observability=observability,
            array_only_estimate_result=True,
            keep_array_only_runtime=True,
        )
