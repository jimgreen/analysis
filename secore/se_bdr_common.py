"""向后兼容别名层：统一重导出 secore.se_bdr_engine 中的公共 BDR 策略与编排引擎接口。"""

from __future__ import annotations

from secore.se_bdr_engine import (
    collect_kkt_boundary_certificate_candidates,
    compute_electric_fast_row_thresholds,
    compute_fast_clean_normalized_lower_bound,
    detect_converged_residual_anomaly,
    ensure_usable_aat_solver,
    extract_bound_factor,
    run_initial_robust_warmup_stage,
    run_post_bdr_re_inclusion_stage,
    run_scaled_fast_bdr_screen,
    run_terminal_huber_fallback_stage,
    run_transactional_post_bdr_re_inclusion,
    select_post_bdr_re_inclusion_candidates,
    try_scaled_woodbury_tail_warm_start,
    validate_post_bdr_re_inclusion,
)

__all__ = [
    "collect_kkt_boundary_certificate_candidates",
    "compute_electric_fast_row_thresholds",
    "compute_fast_clean_normalized_lower_bound",
    "detect_converged_residual_anomaly",
    "ensure_usable_aat_solver",
    "extract_bound_factor",
    "run_initial_robust_warmup_stage",
    "run_post_bdr_re_inclusion_stage",
    "run_scaled_fast_bdr_screen",
    "run_terminal_huber_fallback_stage",
    "run_transactional_post_bdr_re_inclusion",
    "select_post_bdr_re_inclusion_candidates",
    "try_scaled_woodbury_tail_warm_start",
    "validate_post_bdr_re_inclusion",
]
