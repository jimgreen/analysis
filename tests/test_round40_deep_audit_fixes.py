"""第 40 轮全仓深水漏洞审计（37 项 P0/P1/P2 修复）专项回归单元测试。"""

from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags

from algorithm_parameters import PowerFlowParameters
from cacore.hybrid_ca import (
    _is_switch_closed_row,
    append_calc_info,
    collect_limit_risks,
    read_constraints,
)
from efile_read import EBook, _read_efile_rows
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.ac_array_model import (
    BUS_COLS as AC_BUS_COLS,
    build_ac_ppc_from_e_file,
    build_ac_ppc_from_efile_rows,
)
from model.topology import (
    build_ac_topology_input_ppc,
    build_lf_control_bus_groups,
    prepare_ac_topology_ppc,
    prepare_dc_topology_ppc,
)
from secore.dc_se import DCStateEstimator
from secore.mkl_pardiso import build_upper_csr_from_aat
from secore.se_math import (
    _alm_beta_ladder_search,
    compute_adaptive_bad_threshold,
    observability_rank_details,
    run_equilibrated_alm_manifold_projection,
    unanchored_potential_island_state_indices,
)


class TestRound40DeepAuditFixes(unittest.TestCase):
    """第 40 轮深水审计修复回归测试集。"""

    # ------------------------------------------------------------------
    # P0-1: observability_rank_details PARDISO 签名 + 奇异短路防落入 DPOTRF
    # ------------------------------------------------------------------
    def test_p0_1_observability_rank_details_pardiso_and_singular_sparse(self):
        n = 40
        rng = np.random.default_rng(4001)
        # 1) 稀疏满秩三对角矩阵，低 dense_svd_limit 强迫命中稀疏 PARDISO / 稀疏分解分支
        main_diag = np.full(n, 4.0)
        off_diag = np.full(n - 1, -1.0)
        H_full = diags([off_diag, main_diag, off_diag], [-1, 0, 1], format="csc")
        rank, deficiency, _, weak = observability_rank_details(
            H_full, n, dense_svd_limit=8
        )
        self.assertEqual(rank, n)
        self.assertEqual(deficiency, 0)
        self.assertEqual(len(weak), 0)

        # 2) 稀疏线性相关（前两列完全相同，二分图满匹配但代数缺 1 秩）：
        # PARDISO 标定 sparse_certified_singular=True 后严禁落入稠密 DPOTRF 引发 TypeError/ValueError
        rows = []
        cols = []
        vals = []
        for i in range(n):
            if i == 0:
                rows.extend([0, 0])
                cols.extend([0, 1])
                vals.extend([1.0, 1.0])
            elif i == 1:
                rows.extend([1, 1])
                cols.extend([0, 1])
                vals.extend([2.0, 2.0])
            else:
                rows.append(i)
                cols.append(i)
                vals.append(1.0 + 0.1 * rng.random())
        H_sing = csc_matrix((vals, (rows, cols)), shape=(n, n))
        rank_s, def_s, _, weak_s = observability_rank_details(
            H_sing, n, dense_svd_limit=8
        )
        self.assertGreaterEqual(def_s, 1)
        self.assertEqual(rank_s + def_s, n)
        weak_cols = {int(item[0]) if isinstance(item, tuple) else int(item) for item in weak_s}
        self.assertTrue(bool(weak_cols & {0, 1}), f"Expected weak cols in {{0, 1}}, got {weak_s}")

    # ------------------------------------------------------------------
    # P0-2: DC/AC _refresh_active_measurement_indexes 缓存同步失效 & hasattr 陷阱
    # ------------------------------------------------------------------
    def test_p0_2_electric_active_key_cache_invalidation_and_hasattr(self):
        est = DCStateEstimator.__new__(DCStateEstimator)
        est._active_measurement_code_pos_cache = {"stale": 1}
        est._active_measurement_keys = {"stale": 2}
        est._active_measurement_key_cache = {"stale": 3}
        est._active_measurement_key_array_cache = np.array([1], dtype=np.int64)
        est._active_measurement_key_sorted_array_cache = np.array([1], dtype=np.int64)
        est._active_measurement_key_set_cache = {1}
        est._last_bad_data_cache = {"stale": True}
        est._last_estimate_aat_runtime = {"stale": True}
        est._last_estimate_cholmod_factor = {"stale": True}
        est._last_estimate_linear_factor = {"stale": True}
        est._last_factor_snapshot = {"stale": True}
        est._last_leverage_cache = {"stale": True}
        est._last_adaptive_bad_threshold = 9.9
        from secore.se_array_plan import MeasurementTable

        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_bool = np.empty(0, dtype=bool)
        empty_str = np.empty(0, dtype=object)
        empty_tbl = MeasurementTable(
            idx=empty_i64,
            name=empty_str,
            device_type=empty_str,
            device_name=empty_str,
            meas_type=empty_str,
            weight=empty_f64,
            valid=empty_bool,
            value=empty_f64,
            device_type_code=empty_i64,
            angle_mask=empty_bool,
            meas_type_code=empty_i64,
            device_pos=empty_i64,
        )
        class _DummyMeasView:
            def __init__(self, tbl):
                self._measurement_table = tbl
                self.table = tbl

            def __len__(self):
                return int(self._measurement_table.idx.size)

            def to_table(self):
                return self._measurement_table

        dummy_view = _DummyMeasView(empty_tbl)
        est.n_state = 0
        est._measurement_plan = lambda tables: {}
        est.measurements = dummy_view
        est.active_measurements = dummy_view
        est._refresh_active_measurement_indexes()
        self.assertIsNone(est._active_measurement_code_pos_cache)
        self.assertIsNone(est._active_measurement_keys)
        self.assertIsNone(est._active_measurement_key_cache)
        self.assertIsNone(est._active_measurement_key_array_cache)
        self.assertIsNone(est._active_measurement_key_sorted_array_cache)
        self.assertIsNone(est._active_measurement_key_set_cache)
        self.assertIsNone(est._last_bad_data_cache)
        self.assertIsNone(est._last_estimate_aat_runtime)
        self.assertIsNone(est._last_estimate_cholmod_factor)
        self.assertIsNone(est._last_estimate_linear_factor)
        self.assertIsNone(est._last_factor_snapshot)
        self.assertIsNone(est._last_leverage_cache)

    # ------------------------------------------------------------------
    # P0-3 & P2-9: 64 位大母线 ID 不截断 + 重复在运节点告警
    # ------------------------------------------------------------------
    def test_p0_3_and_p2_9_int64_node_ids_and_duplicate_warning(self):
        from model.ac_array_model import (
            BRANCH_COLS as AC_BR,
            GEN_COLS as AC_GEN,
            LOAD_COLS as AC_LOAD,
            SHUNT_COLS as AC_SHUNT,
            SWITCH_COLS as AC_SW,
            TRANSFORMER_COLS as AC_TF,
            ZERO_BRANCH_COLS as AC_ZB,
            _empty as ac_empty,
        )
        from model.dc_array_model import (
            BRANCH_COLS as DC_BR,
            BUS_COLS as DC_BUS,
            CTRL_V as DC_CTRL_V,
            DCDC_COLS as DC_DCDC,
            GEN_COLS as DC_GEN,
            LOAD_COLS as DC_LOAD,
            SWITCH_COLS as DC_SW,
            ZERO_BRANCH_COLS as DC_ZB,
            _empty as dc_empty,
        )

        big_id_1 = 3_000_000_001
        big_id_2 = 3_000_000_002

        ac_bus = np.zeros((2, len(AC_BUS_COLS)), dtype=np.float64)
        ac_bus[0, AC_BUS_COLS["idx"]] = big_id_1
        ac_bus[0, AC_BUS_COLS["run_stat"]] = 1
        ac_bus[1, AC_BUS_COLS["idx"]] = big_id_2
        ac_bus[1, AC_BUS_COLS["run_stat"]] = 1
        ac_br = np.zeros((1, len(AC_BR)), dtype=np.float64)
        ac_br[0, AC_BR["i_node"]] = big_id_1
        ac_br[0, AC_BR["j_node"]] = big_id_2
        ac_br[0, AC_BR["run_stat"]] = 1
        ac_gen = np.zeros((1, len(AC_GEN)), dtype=np.float64)
        ac_gen[0, AC_GEN["node"]] = big_id_1
        ac_gen[0, AC_GEN["run_stat"]] = 1
        ac_gen[0, AC_GEN["control_type"]] = 3
        ac_load = np.zeros((1, len(AC_LOAD)), dtype=np.float64)
        ac_load[0, AC_LOAD["node"]] = big_id_2
        ac_load[0, AC_LOAD["run_stat"]] = 1
        ac_ppc = {
            "bus": ac_bus,
            "branch": ac_br,
            "transformer": ac_empty(len(AC_TF)),
            "gen": ac_gen,
            "load": ac_load,
            "shunt": ac_empty(len(AC_SHUNT)),
            "zero_branch": ac_empty(len(AC_ZB)),
            "switch": ac_empty(len(AC_SW)),
        }
        topo_ac = prepare_ac_topology_ppc(ac_ppc)
        self.assertEqual(topo_ac.node_ids.dtype, np.int64)
        self.assertEqual(topo_ac.bus_ids.dtype, np.int64)
        self.assertEqual(topo_ac.bus_ids.tolist(), [big_id_1, big_id_2])
        self.assertTrue(bool(np.all(topo_ac.bus_alive_mask)))
        ctrl_grp = build_lf_control_bus_groups(topo_ac, [0, 1], ("zero_branch",))
        self.assertEqual(ctrl_grp.group_ids.dtype, np.int64)
        self.assertEqual(ctrl_grp.group_ids.tolist(), [big_id_1, big_id_2])

        # DC 侧 64 位 ID 同样存活无溢出
        dc_bus = np.zeros((2, len(DC_BUS)), dtype=np.float64)
        dc_bus[0, DC_BUS["idx"]] = big_id_1
        dc_bus[0, DC_BUS["run_stat"]] = 1
        dc_bus[1, DC_BUS["idx"]] = big_id_2
        dc_bus[1, DC_BUS["run_stat"]] = 1
        dc_br = np.zeros((1, len(DC_BR)), dtype=np.float64)
        dc_br[0, DC_BR["i_node"]] = big_id_1
        dc_br[0, DC_BR["j_node"]] = big_id_2
        dc_br[0, DC_BR["run_stat"]] = 1
        dc_gen = np.zeros((1, len(DC_GEN)), dtype=np.float64)
        dc_gen[0, DC_GEN["node"]] = big_id_1
        dc_gen[0, DC_GEN["run_stat"]] = 1
        dc_gen[0, DC_GEN["control_type"]] = DC_CTRL_V
        dc_load = np.zeros((1, len(DC_LOAD)), dtype=np.float64)
        dc_load[0, DC_LOAD["node"]] = big_id_2
        dc_load[0, DC_LOAD["run_stat"]] = 1
        dc_ppc = {
            "bus": dc_bus,
            "branch": dc_br,
            "gen": dc_gen,
            "load": dc_load,
            "zero_branch": dc_empty(len(DC_ZB)),
            "switch": dc_empty(len(DC_SW)),
            "dcdc": dc_empty(len(DC_DCDC)),
        }
        topo_dc = prepare_dc_topology_ppc(dc_ppc)
        self.assertEqual(topo_dc.bus_ids.dtype, np.int64)
        self.assertEqual(topo_dc.bus_ids.tolist(), [big_id_1, big_id_2])
        self.assertTrue(bool(np.all(topo_dc.bus_alive_mask)))

        # P2-9: 重复在运节点 idx 发出明确 RuntimeWarning（不再静默吞掉）
        ac_bus_dup = np.vstack([ac_bus, ac_bus[0:1]])
        ac_ppc_dup = dict(ac_ppc, bus=ac_bus_dup)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_ac_topology_input_ppc(ac_ppc_dup)
        self.assertTrue(
            any("Duplicate running node idx" in str(w.message) for w in caught),
            f"Expected duplicate node warning, got: {[str(w.message) for w in caught]}",
        )

    # ------------------------------------------------------------------
    # P0-4 & P1-23: HybridPowerFlowCalc 省略 ZIP 系数与 multi_energy_se 对齐
    # ------------------------------------------------------------------
    def test_p0_4_and_p1_23_hybrid_lf_zip_setpoint_alignment(self):
        hlf = HybridPowerFlowCalc.__new__(HybridPowerFlowCalc)
        ep_zero_zip = SimpleNamespace(
            domain="ac",
            kind="load",
            row=0,
            table=np.array([[12.5, 0.0, 0.0, 0.0]], dtype=np.float64),
            columns={"pbase": 0, "pv0": 1, "pv1": 2, "pv2": 3},
        )
        self.assertAlmostEqual(hlf._energy_endpoint_setpoint(ep_zero_zip), 12.5, places=12)
        ep_scaled_zip = SimpleNamespace(
            domain="ac",
            kind="load",
            row=0,
            table=np.array([[12.5, 0.4, 0.4, 0.2]], dtype=np.float64),
            columns={"pbase": 0, "pv0": 1, "pv1": 2, "pv2": 3},
        )
        self.assertAlmostEqual(hlf._energy_endpoint_setpoint(ep_scaled_zip), 12.5, places=12)

    # ------------------------------------------------------------------
    # P0-5: 定压蒸汽源节点上 Steam2AcE 耦合解析雅可比与能量/比焓闭合
    # ------------------------------------------------------------------
    def test_p0_5_steam_electric_pressure_source_node_enthalpy_and_jacobian(self):
        e_text = """
<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 ac1 10.0 10.0 0.0 1 1
# 2 ac2 10.0 10.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 br1 1 2 0.01 0.05 0.0 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 g_slack 1 SLACK 0.0 0.0 10.0 1.0 1
# 2 g_steam 2 PQ 10.0 0.0 10.0 1.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase qbase pv0 pv1 pv2 qv0 qv1 qv2 run_stat
# 1 ld1 2 20.0 5.0 1.0 0.0 0.0 1.0 0.0 0.0 1
</ACLoad>
<SteamMedium>
@ name value
# cp 2.0
</SteamMedium>
<SteamNode>
@ idx name pressure enthalpy run_stat
# 1 sn1 1.0 2900.0 1
# 2 sn2 0.95 2800.0 1
</SteamNode>
<SteamSource>
@ idx name node control_type pressure_set flow_set enthalpy_set run_stat
# 1 ss1 1 PRESSURE 1.0 0.0 2900.0 1
</SteamSource>
<SteamPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 sp1 1 2 10.0 0.02 1
</SteamPipe>
<SteamLoad>
@ idx name node flow_set condensate_enthalpy run_stat
# 1 sl_cpl 1 2.0 420.0 1
# 2 sl2 2 1.0 420.0 1
</SteamLoad>
<Steam2AcE>
@ idx name idx_SteamLoad_t1 idx_ACGenerator_t2 control_type s2e_coeff run_stat
# 1 stg1 1 2 P 2.0 1
</Steam2AcE>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ac_steam_psrc.e"
            p.write_text(e_text.strip() + "\n", encoding="utf-8")
            hlf = HybridPowerFlowCalc.from_file_fast(
                str(p),
                parameters=PowerFlowParameters(
                    tol=1e-8, max_iter=30, min_voltage=0.1, divergence_threshold=1e6
                ),
            )
            ok = hlf.run()
            self.assertEqual(ok, 0)
            self.assertTrue(hlf.converged)
            steam_calc = hlf.fluid_calcs["steam"]
            self.assertTrue(np.all(np.isfinite(steam_calc.x)))
            # 定压源节点 sn1 抽汽耦合流量 = P_gen(10 MW) / (s2e_coeff(2.0) * (2900 - 420) / 3600) = 7.2580645 t/h，
            # 叠加下游负荷 sl2(1.0 t/h)，蒸汽源 ss1 总出力应精确等于 8.2580645 t/h（既同步提交又无重复叠加）
            expected_src_flow = 1.0 + 10.0 / (2.0 * (2900.0 - 420.0) / 3600.0)
            self.assertAlmostEqual(float(steam_calc.source_flow[0]), expected_src_flow, places=4)

    # ------------------------------------------------------------------
    # P1-1: Q75 亚 3σ 防线在传入 group_ids 时不被下游稀疏组绕过
    # ------------------------------------------------------------------
    def test_p1_1_q75_sub3sigma_guard_not_bypassed_by_group_ids(self):
        # 构造 40 条率通道量测（rate_group_ids 含 2，统一权重 w=100）：
        # 轻度欠标定分布（最大残差 < 2.2 < tau_base=3.0，Q75 接近 max/1.4，无孤峰尖刺）
        # 额外附加 4 条低权同组行以触发下游稀疏组循环 uncal_u，检验 blocked_under_mask 严格拦截
        norm_r = np.concatenate([np.linspace(0.05, 0.25, 32), np.linspace(1.1, 2.0, 8), np.array([1.2, 1.4, 1.6, 1.8])])
        w = np.concatenate([np.full(40, 100.0), np.full(4, 10.0)])
        grp = np.full(norm_r.size, 2, dtype=np.int64)
        lev = np.full(norm_r.size, 0.15, dtype=np.float64)

        tau_scalar, per_row = compute_adaptive_bad_threshold(
            3.0,
            norm_r.size,
            normalized=norm_r,
            weights=w,
            group_ids=grp,
            leverage=lev,
        )
        eff_thr = per_row if per_row is not None else np.full(norm_r.size, tau_scalar)
        # Q75 亚 3σ 防线拦截后，主桶 40 条行绝不应被下游 uncal_u 绕过压缩至误杀 2.0
        self.assertTrue(
            bool(np.all(eff_thr[:40] >= 2.05)),
            f"Q75 sub-3sigma guard bypassed! min_tau={float(np.min(eff_thr[:40])):.4f}",
        )

    # ------------------------------------------------------------------
    # P1-2: 小样本势场 Q25 证伪在 15*tau_scale 处单调无反转死区
    # ------------------------------------------------------------------
    def test_p1_2_small_sample_potential_q25_monotonic_across_15x(self):
        # 10 条同组高权势场量测（group=1） + 1 条大粗差，对比 peak=44 (< 15*3=45) 与 peak=46 (> 45)
        base_bg = np.array([0.05, 0.08, 0.12, 0.15, 0.18, 0.22, 0.25, 0.28, 0.30, 0.32])
        w = np.full(11, 100.0)
        grp = np.full(11, 1, dtype=np.int64)
        lev = np.full(11, 0.2)
        s44, p44 = compute_adaptive_bad_threshold(
            3.0, 11, normalized=np.append(base_bg, 44.0), weights=w, group_ids=grp, leverage=lev
        )
        s46, p46 = compute_adaptive_bad_threshold(
            3.0, 11, normalized=np.append(base_bg, 46.0), weights=w, group_ids=grp, leverage=lev
        )
        eff44 = p44 if p44 is not None else np.full(11, s44)
        eff46 = p46 if p46 is not None else np.full(11, s46)
        self.assertLessEqual(float(np.max(eff46)), float(np.max(eff44)) + 1.0e-9)

    # ------------------------------------------------------------------
    # P1-4: unanchored_potential_island_state_indices 跨子块 multi_row 桥接尺度重置反例
    # ------------------------------------------------------------------
    def test_p1_4_unanchored_potential_island_supernode_bridge(self):
        H = csr_matrix(
            np.array(
                [
                    [1.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, -1.0],
                    [1.0, 1.0, -1.0, -1.0],
                ],
                dtype=np.float64,
            )
        )
        unanchored = unanchored_potential_island_state_indices(H, n_potential=4)
        self.assertEqual(len(unanchored), 1)
        self.assertIn(unanchored[0], {0, 1, 2, 3})

        H_anchored = csr_matrix(
            np.array(
                [
                    [1.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, -1.0],
                    [1.0, 1.0, -1.0, -1.0],
                    [1.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
        )
        self.assertEqual(unanchored_potential_island_state_indices(H_anchored, n_potential=4), [])

    # ------------------------------------------------------------------
    # P1-18 & P1-19 & P2-8: hybrid_ca 表名别名归一化、常开开关占位符与禁写 .bak
    # ------------------------------------------------------------------
    def test_p1_18_p1_19_p2_8_hybrid_ca_aliases_switch_placeholder_and_backup(self):
        limit_text = """
<ACGenerator>
@ idx p_max p_min
# 1 50.0 0.0
</ACGenerator>
<DCGenerator>
@ idx p_max p_min
# 2 40.0 0.0
</DCGenerator>
<DCDCConverter>
@ idx p_max
# 3 30.0
</DCDCConverter>
<ACBreak>
@ idx i_max
# 4 1.5
</ACBreak>
"""
        with tempfile.TemporaryDirectory() as td:
            lim_path = Path(td) / "limit.e"
            lim_path.write_text(limit_text.strip() + "\n", encoding="utf-8")
            constraints = read_constraints(lim_path)
            self.assertIn("ACUnit", constraints)
            self.assertIn("DCUnit", constraints)
            self.assertIn("DCDCConver", constraints)
            self.assertIn("ACBreaker", constraints)
            self.assertAlmostEqual(constraints["ACUnit"][1]["p_max"], 50.0)

            # collect_limit_risks 对直接传入未归一化别名 dict 同样生效
            fake_node = SimpleNamespace(idx=1, name="n1", run_stat=1, vbase=110.0, voltage=1.0, angle=0.0)
            fake_gen = SimpleNamespace(idx=1, name="g1", node=1, run_stat=1, p=75.0, q=0.0)
            fake_ac_net = SimpleNamespace(
                nodes=[fake_node],
                branches=[],
                transformers=[],
                three_winding_transformers=[],
                generators=[fake_gen],
                breakers=[],
                switches=[],
            )
            fake_res = SimpleNamespace(
                network=SimpleNamespace(p_base=100.0, u_scale=1.0, p_scale=1.0, i_scale=1.0),
                ac_network=fake_ac_net,
                dc_network=SimpleNamespace(nodes=[], branches=[], generators=[], breakers=[], switches=[]),
                fluid_networks={},
                dcdc_converters=[],
                dcac_converters=[],
                acac_converters=[],
            )
            raw_constraints = {"ACGenerator": {1: {"p_max": 50.0, "p_min": 0.0}}}
            risks = collect_limit_risks(fake_res, raw_constraints, source="N-0")
            self.assertGreaterEqual(len(risks), 1)

            # P1-19: 常开开关字段为 "-" / "--" / "None" 占位符时不抛 ValueError，继续降级读后续有效列
            self.assertFalse(_is_switch_closed_row("ACSwitch", ["idx", "closed_status_set", "status"], ["1", "-", "0"]))
            self.assertFalse(_is_switch_closed_row("ACSwitch", ["idx", "closed_status_set", "status"], ["1", "--", "0"]))
            self.assertFalse(_is_switch_closed_row("ACSwitch", ["idx", "closed_status_set", "status"], ["1", "None", "0"]))
            self.assertTrue(_is_switch_closed_row("ACSwitch", ["idx", "closed_status_set", "status"], ["1", "-", "1"]))
            self.assertTrue(_is_switch_closed_row("ACSwitch", ["idx", "status"], ["1", "-"]))

            # P2-8: allow_backup=False 时禁止创建 .bak 文件
            info_e = Path(td) / "calc.info.e"
            info_e.write_text("<Header>\n@ k\n# 1\n</Header>\n", encoding="utf-8")
            append_calc_info(
                info_e,
                calc_start_time="2026-01-01 00:00:00",
                calc_elapsed_seconds=0.1,
                n0_risk_count=0,
                n1_scan_count=1,
                n1_risk_count=0,
                risk_level="LOW",
                allow_backup=False,
            )
            self.assertFalse(info_e.with_suffix(".e.bak").exists())

    # ------------------------------------------------------------------
    # P1-20: ACThreeWindingTransformer 与 AC3WTransformer 共存合并
    # ------------------------------------------------------------------
    def test_p1_20_ac_three_winding_transformer_alias_merge(self):
        rows = {
            "Model": {
                "header_list": ["p_base", "u_unit", "p_unit", "i_unit"],
                "rows": [["100.0", "kV", "MW", "kA"]],
                "lv": 0,
            },
            "ACNode": {
                "header_list": ["idx", "name", "vbase", "voltage", "angle", "run_stat"],
                "rows": [
                    ["1", "n1", "220", "220.0", "0.0", "1"],
                    ["2", "n2", "110", "110.0", "0.0", "1"],
                    ["3", "n3", "10", "10.0", "0.0", "1"],
                ],
                "lv": 0,
            },
            "ACThreeWindingTransformer": {
                "header_list": ["idx", "name", "i_node", "j_node", "k_node", "run_stat"],
                "rows": [["1", "t3w_a", "1", "2", "3", "1"]],
                "lv": 0,
            },
            "AC3WTransformer": {
                "header_list": ["idx", "name", "i_node", "j_node", "k_node", "run_stat"],
                "rows": [["2", "t3w_b", "1", "2", "3", "1"]],
                "lv": 0,
            },
        }
        ppc = build_ac_ppc_from_efile_rows("synthetic_3w.e", rows)
        self.assertEqual(ppc["three_winding_transformer"].shape[0], 2)
        names = list(ppc["three_winding_transformer_name"])
        self.assertEqual(names, ["t3w_a", "t3w_b"])

    # ------------------------------------------------------------------
    # P1-21: efile_read 无空格 lv=1 解析与 EBook.to_dict() 多分块合并
    # ------------------------------------------------------------------
    def test_p1_21_efile_lv_no_space_and_ebook_to_dict_merge(self):
        e_text = """
<ACNode lv=1>
@ idx name
# 1 n1
</ACNode>
<ACNode lv=2>
@ idx name extra
# 2 n2 v2
</ACNode>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi_lv.e"
            p.write_text(e_text.strip() + "\n", encoding="utf-8")
            rows = _read_efile_rows(p)
            self.assertIn("ACNode", rows)
            self.assertEqual(len(rows["ACNode"]["rows"]), 2)

            ebook = EBook(str(p))
            d = ebook.to_dict()
            self.assertIn("ACNode", d)
            self.assertEqual(len(d["ACNode"]["data"]), 2)
            self.assertEqual(d["ACNode"]["header_list"], ["idx", "name", "extra"])
            self.assertEqual(d["ACNode"]["data"][0]["extra"], "")
            self.assertEqual(d["ACNode"]["data"][1]["extra"], "v2")

    # ------------------------------------------------------------------
    # P1-22: ac_lf.py SHUNT_Q 注入控制并联支路消耗为正口径一致
    # ------------------------------------------------------------------
    def test_p1_22_ac_lf_shunt_q_active_power_sign_convention(self):
        e_text = """
<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 b1 110.0 110.0 0.0 1 1
# 2 b2 110.0 110.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 l1 1 2 0.01 0.05 0.0 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase qbase pv0 pv1 pv2 qv0 qv1 qv2 run_stat
# 1 ld1 2 10.0 2.0 1.0 0.0 0.0 1.0 0.0 0.0 1
</ACLoad>
<ACShuntCompensator>
@ idx name node control_type g_set b_set q_set v_set run_stat
# 1 sh1 2 Q 0.05 0.0 0.0 110.0 1
</ACShuntCompensator>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shunt_q.e"
            p.write_text(e_text.strip() + "\n", encoding="utf-8")
            ac_ppc = build_ac_ppc_from_e_file(str(p))
            lf = ACPowerFlowCalc(
                ac_ppc,
                parameters=PowerFlowParameters(
                    tol=1e-10, max_iter=30, min_voltage=0.1, divergence_threshold=1e6
                ),
            )
            ok = lf.run(result_mode="full")
            self.assertEqual(ok, 0)
            self.assertTrue(lf.converged)
            shunt_arr = lf.lf_result.arrays["shunt"]
            shunt_p = shunt_arr[:, lf.ppc["shunt_cols"]["p"]]
            self.assertGreater(float(shunt_p[0]), 0.0)

    # ------------------------------------------------------------------
    # P2-1, P2-2, P2-3, P2-4: 阶梯向下补扫、错配残差安全切片、0*Inf 免疫、CSR 切片
    # ------------------------------------------------------------------
    def test_p2_1_to_p2_4_math_and_pardiso_hygiene(self):
        # P2-1: start=2 及以上超界时自动向下补扫 idx=0 命中合法解
        ladder = [1e-6, 1e-4, 1e-2, 1.0]
        mem = {"k": 2}

        def _trial(beta: float):
            return np.array([0.05 if beta <= 1e-5 else 5.0])

        du_ok, _, _ = _alm_beta_ladder_search(ladder, _trial, trust_radius=0.5, memory=mem, key="k")
        self.assertIsNotNone(du_ok)
        self.assertEqual(mem["k"], 0)

        # P2-2: residual 长度与 normalized 不匹配时不越界崩溃
        norm_arr = np.array([0.1, 0.2, 0.3, 12.0])
        tau_s, tau_v = compute_adaptive_bad_threshold(
            3.0,
            4,
            normalized=norm_arr,
            residual=np.array([0.1, 0.2]),
        )
        self.assertTrue(np.isfinite(tau_s))
        if tau_v is not None:
            self.assertEqual(tau_v.size, 4)
            self.assertTrue(bool(np.all(np.isfinite(tau_v))))

        # P2-3: ALM 流形投影在 w=0 行残差为 Inf 时不触发 0.0 * Inf = NaN 毒化
        x0 = np.array([1.2, 0.0], dtype=np.float64)

        def _eval_alm(xv):
            ze = np.array([xv[0] - 1.0, xv[1], np.inf], dtype=np.float64)
            r = np.array([-(xv[0] - 1.0), -xv[1], np.inf], dtype=np.float64)
            return ze, r

        def _jac_alm(xv):
            return csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64))

        ze0, r0 = _eval_alm(x0)
        x_p, _, _, did_p, fin_err = run_equilibrated_alm_manifold_projection(
            x0,
            ze0,
            r0,
            np.array([1.0, 1.0, 0.0], dtype=np.float64),
            np.array([0], dtype=np.intp),
            evaluate_fn=_eval_alm,
            jacobian_fn=_jac_alm,
            tol_eq=1.0e-6,
        )
        self.assertTrue(did_p)
        self.assertLess(fin_err, 1.0e-6)
        self.assertTrue(bool(np.all(np.isfinite(x_p))))

        # P2-4: build_upper_csr_from_aat 输出 CSR 索引与数值数组长度严格等于 nnz
        A = csc_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]], dtype=np.float64))
        ia, ja, a, _ = build_upper_csr_from_aat(A, damping=1e-6)
        nnz = int(ia[-1])
        self.assertEqual(ja.size, nnz)
        self.assertEqual(a.size, nnz)


if __name__ == "__main__":
    unittest.main()
