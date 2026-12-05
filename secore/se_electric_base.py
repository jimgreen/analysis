"""电侧状态估计器公共生命周期基类与辅助工具。

承载 AC / DC / Hybrid 交直流状态估计器共享的生命周期方法（`build_se_result`、`write_back`、`run`）
以及可观测性/坏数据终端打印、量测类型编码映射与表提取辅助，消除电侧三路复制粘贴漂移。
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple
import time

import numpy as np

from model.meas_model import (
    MEAS_STATUS_PSEUDO,
    BadDataItem,
    EstimateResult,
    MeasurementTable,
    MeasurementTableView,
    ObservabilityResult,
    measurement_table_bad_data_protected_mask,
    measurement_table_status_code,
    populate_bad_data_device_names,
)
from secore.se_array_plan import measurement_table_take
from secore.se_math import (
    LowerNormalEquationCscPlan,
    cholmod_lower_csc_available,
    is_sparse_matrix,
    observability_weak_direction,
)
from secore.se_result import (
    SEResult,
    build_seresult_full_from_table,
    build_seresult_summary_from_table,
    normalize_seresult_result_mode,
)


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


class BaseElectricStateEstimator:
    """AC / DC / Hybrid 电侧状态估计器公共生命周期基类。"""

    _bdr_enable_scale_memory: bool = True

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
            lower_normal_plan = getattr(self, "_active_lower_normal_plan", None)
            if lower_normal_plan is not None and not lower_normal_plan.matches(H):
                lower_normal_plan = None
            if lower_normal_plan is None:
                start = time.perf_counter() if self.profile_enabled else None
                lower_normal_plan = LowerNormalEquationCscPlan.from_jacobian(H)
                if start is not None:
                    profile_key = (
                        "solve.lower_normal_plan_build"
                        if bool(getattr(self, "_prepared", False))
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
        H = cache.get("H") if cache is not None else self.jacobian_sparse(x, active_meas)
        direction = observability_weak_direction(H, self.n_state, observability.weak_states)
        if direction.size != self.n_state or not np.any(direction):
            return np.arange(min(int(max_add), candidate_count), dtype=np.int64)
        cache = getattr(self, "_weak_direction_candidate_jacobian_cache", None)
        table = getattr(candidates, "table", None)
        cache_key = (id(candidates), id(table), len(candidates), self.n_state)
        if cache is not None and cache.get("key") == cache_key and cache.get("candidates") is candidates:
            candidate_h = cache["H"]
        else:
            start = time.perf_counter() if self.profile_enabled else None
            candidate_h = self.jacobian_sparse(x, candidates)
            if start is not None:
                self._record_profile_time("init.weak_direction_candidate_jacobian", time.perf_counter() - start)
            self._weak_direction_candidate_jacobian_cache = {
                "key": cache_key,
                "candidates": candidates,
                "H": candidate_h,
            }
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

    def estimate_with_bad_data_removal(
        self,
        threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        verbose: bool = False,
    ) -> Tuple[EstimateResult, List[BadDataItem]]:
        prev_acc = getattr(self, "_bdr_iter_accum", None)
        prev_mem = getattr(self, "_bdr_bucket_scale_memory", None)
        prev_upd = getattr(self, "_bdr_update_scale_memory", False)
        acc = [0, 0]
        self._bdr_iter_accum = acc
        self._bdr_bucket_scale_memory = {}
        self._bdr_update_scale_memory = bool(self._bdr_enable_scale_memory)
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
            return res_out, rem_out
        finally:
            self._bdr_iter_accum = prev_acc
            self._bdr_bucket_scale_memory = prev_mem
            self._bdr_update_scale_memory = prev_upd

    def _bad_data_protected_mask(self, table: MeasurementTable) -> np.ndarray:
        """返回硬物理约束及估计器内部自动合成伪量测的不可删保护掩码（保留外部输入伪量测的可辨识性）。"""
        prot = measurement_table_bad_data_protected_mask(table)
        max_raw = int(getattr(self, "_raw_input_max_idx", 0))
        idx_arr = np.asarray(table.idx, dtype=np.int64)
        if idx_arr.size == prot.size:
            st_arr = measurement_table_status_code(table)
            if st_arr.size == prot.size:
                prot = prot | ((st_arr == MEAS_STATUS_PSEUDO) & (idx_arr > max_raw))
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
                active_source_rows=getattr(self, "active_measurement_rows", None),
                prefilter_reasons=prefilter_reasons,
            )
            return self.se_result
        self.se_result = build_seresult_full_from_table(
            result,
            bad_items=bad_items,
            normalized_residual=normalized_residual,
            all_measurement_table=all_table,
            active_source_rows=getattr(self, "active_measurement_rows", None),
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
        needs_bad_data = not skip_bad_data
        if observability is None:
            observability = self.observability_analysis()
        self.observability_result = observability
        removed: List[BadDataItem] = []
        previous_array_only = bool(getattr(self, "_array_only_estimate_result", False))
        previous_fast_verify = bool(getattr(self, "_bad_data_fast_final_verify", False))
        self._array_only_estimate_result = bool(array_only_estimate_result)
        self._bad_data_fast_final_verify = mode in ("array", "none")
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
            if keep_array_only_runtime:
                self._array_only_runtime = True
        populate_bad_data_device_names(removed, self.measurement_device_names)
        self.removed_bad_data = removed
        if skip_bad_data:
            bad_items: List[BadDataItem] = []
            normalized = np.array([], dtype=np.float64)
        else:
            cached_bad = getattr(self, "_last_bad_data_cache", None)
            if (
                isinstance(cached_bad, tuple)
                and len(cached_bad) == 4
                and cached_bad[0] == id(result)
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
