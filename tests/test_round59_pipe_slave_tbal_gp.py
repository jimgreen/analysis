"""第 59 轮专项回归测试：混合列式纯从属无源管道 Schur 补等效回拉、双向二次割线覆写与微流热平衡 GP 排雷。"""
import unittest
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import StateEstimationParameters
from secore.fluid_se import FluidStateEstimator
from secore.hybrid_se import HybridStateEstimator

BENCH_BASE = Path(r"D:\codex\se_benchmarks")


class _DummyFluidNetwork:
    """用于单元测试的最小混合列式无源管网桩。"""

    def __init__(self):
        self.nodes = [0, 1, 2]
        self.edges = [0, 1]
        self.passive_edge_pos = np.array([0, 1], dtype=np.int64)
        self.regulated_edge_pos = np.empty(0, dtype=np.int64)
        self.edge_i = np.array([0, 1], dtype=np.int64)
        self.edge_j = np.array([1, 2], dtype=np.int64)
        self.edge_conductance = np.array([10.0, 20.0], dtype=np.float64)
        self.node_pressure = np.array([10.0, 9.0, 8.0], dtype=np.float64)
        self.source_flow_set = np.array([10.0], dtype=np.float64)
        self.demand = np.array([5.0, 5.0], dtype=np.float64)
        self.potential_power = 2
        self.thermal = False


def _make_dummy_estimator() -> FluidStateEstimator:
    """构造仅暴露混合列式管道方法的轻量 FluidStateEstimator 实例。"""
    est = object.__new__(FluidStateEstimator)
    est.network = _DummyFluidNetwork()
    est._mixed_formulation_enabled = True
    est.n_potential = 3
    est.n_regulated = 0
    est.base_regulated_flow = 3
    est.end_regulated_flow = 3
    est.base_passive_flow = 3
    est.n_passive_flow = 2
    est.base_supply_temperature = 5
    est.state_count = 5
    est.passive_state_by_edge = np.array([3, 4], dtype=np.int64)
    est._pipe_law_params = (100.0, 1.0e-5)
    est._pipe_law_scale = np.array([1.0e-4, 1.0e-4], dtype=np.float64)
    est._dead_end_zero_injection_ties = lambda: (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    est._mixed_active = lambda: True
    return est


class TestRound59PipeSlaveSecantAndGP(unittest.TestCase):
    """验证纯从属管道列识别、局部回拉零干扰、双向割线覆写与极端多能/热网断面收敛。"""

    def test_find_slave_passive_flow_mask_and_masked_retract_preserves_flow_balance(self):
        """纯从属管道 (仅 PIPE_LAW 行) 应被精准识别并仅回拉该列，不扰动带 FLOW_BALANCE 的管道流量。"""
        est = _make_dummy_estimator()
        # 3 行 x 5 列：
        # row 0: PIPE_LAW for pipe 0 (col 3)
        # row 1: PIPE_LAW for pipe 1 (col 4)
        # row 2: FLOW_BALANCE touching pipe 0 (col 3), NOT pipe 1 (col 4)
        H = csr_matrix(
            np.array(
                [
                    [1.0, -1.0, 0.0, -0.5, 0.0],
                    [0.0, 1.0, -1.0, 0.0, -0.01],
                    [0.0, 0.0, 0.0, 1.0, 0.0],
                ],
                dtype=np.float64,
            )
        )
        law_mask = np.array([True, True, False], dtype=bool)
        slave_mask = est._find_slave_passive_flow_mask(H, col_offset=0, pipe_law_row_mask=law_mask)
        np.testing.assert_array_equal(slave_mask, np.array([False, True], dtype=bool))

        # 构造测试状态：pipe 0 故意带软本构偏差，pipe 1 为零流切线爆冲值
        x = np.array([100.0, 96.0, 95.0, 15.0, -300000.0], dtype=np.float64)
        x_ret = est._retract_masked_pipe_flows_exact(x, slave_mask)
        # pipe 0 必须纹丝不动（保护 FLOW_BALANCE）
        self.assertEqual(float(x_ret[3]), 15.0)
        # pipe 1 必须精确回拉到 c_1 * sqrt(96 - 95) = 20.0 * 1.0 = 20.0
        self.assertAlmostEqual(float(x_ret[4]), 20.0, places=5)

    def test_pipe_law_bidirectional_secant_override_jump_and_reversal(self):
        """双向割线覆写必须同时覆盖近零流起跳 (sec > tan) 与跨零反转 (sec < tan)，且正常管段保持精确导数。"""
        est = _make_dummy_estimator()
        # pipe 0: 近零流起跳 (q=0.01, dq=+5.0 -> sec > tan)
        # pipe 1: 跨零反转 (q=-6.0, dq=+6.5 -> q1=+0.5, sec ≈ (36+0.25)/6.5 = 5.58 < tan=12.0)
        x = np.array([100.0, 99.0, 99.0, 0.01, -6.0], dtype=np.float64)
        dx = np.array([0.0, 0.0, 0.0, 5.0, 6.5], dtype=np.float64)
        sc_q = np.array([10.0, 10.0], dtype=np.float64)
        ov = est._compute_pipe_law_secant_override(x, dx, sc_q)
        self.assertIsNotNone(ov)
        assert ov is not None
        # 两条管道均应触发双向割线覆写
        self.assertGreater(float(ov[0]), 2.0)  # 起跳: sec > tan (~0.02)
        self.assertGreater(float(ov[1]), 0.0)
        self.assertLess(float(ov[1]), 8.0)     # 反转: sec (~5.58) < tan (12.0)

        # 验证 _pipe_law_jacobian_parts 确实采用覆写值而非仅取 max(tan, sec)
        est._pipe_law_secant_q = ov
        try:
            _, _, vals = est._pipe_law_jacobian_parts(x, np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64))
            dq_jac = vals[2]
            c = est.network.edge_conductance
            s_e = est._pipe_law_scale
            # pipe 1 的导数绝对值必须严格小于原切线导数 12/c^2 * s_e
            tan_dq1 = 12.0 / (c[1] ** 2) * s_e[1]
            self.assertLess(abs(float(dq_jac[1])), 0.7 * tan_dq1)
        finally:
            est._pipe_law_secant_q = None

    @staticmethod
    def _qinling_params(max_iter: int = 200) -> StateEstimationParameters:
        return StateEstimationParameters(
            tol=1e-8,
            max_iter=max_iter,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=0,
            max_remove_per_round=None,
            pseudo_measurement_weight_v=1e-4,
            pseudo_measurement_weight_pq=1e-4,
            targeted_pseudo_measurement_max=2000,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.1,
            min_current_voltage=1e-3,
            power_flow_tol=1e-8,
            power_flow_max_iter=60,
            power_flow_min_voltage=0.1,
            enable_measurement_prefilter=True,
        )

    def test_egh500_sc2_ext_meas_3_converges_cleanly(self):
        """验证 egh_e500 [sc2_light_reverse/ext_meas_3] 在严苛平启动下稳定收敛且留足迭代余量。"""
        sc = BENCH_BASE / "ies_egh/egh_e500_g582_h931_2013/scenarios/sc2_light_reverse"
        if not (sc / "model.e").exists() or not (sc / "model.meas_3").exists():
            self.skipTest("Benchmark ies_egh/egh_e500_g582_h931_2013 not available")
        est = HybridStateEstimator(str(sc / "model.e"), str(sc / "model.meas_3"), parameters=self._qinling_params())
        est.run(remove_bad_data=False)
        er = est.multi_energy_estimate_result
        self.assertIsNotNone(er)
        self.assertTrue(bool(er.converged))
        self.assertLessEqual(int(er.iterations), 160)

    def test_dhn4g_sc2_and_ies5_e300_sc3_fast_convergence(self):
        """验证热网微流隐形地雷代表 dhn_4g_mm_223 与多能 ies5_e300 均快速稳定收敛。"""
        sc_h = BENCH_BASE / "heat_net/dhn_4g_mm_223/scenarios/sc2_light_reverse"
        sc_m = BENCH_BASE / "ies_eh_ehh/ies5_e300_g135_h225_h2_134_w272/scenarios/sc3_n1_contingency"
        if not (sc_h / "model.e").exists() or not (sc_m / "model.e").exists():
            self.skipTest("Benchmarks dhn_4g_mm_223 / ies5_e300 not available")
        est_h = HybridStateEstimator(str(sc_h / "model.e"), str(sc_h / "model.meas_3"), parameters=self._qinling_params())
        est_h.run(remove_bad_data=False)
        fe_h = next(iter(est_h.fluid_estimators.values()))
        res_h = fe_h.result
        self.assertTrue(bool(res_h.converged))
        self.assertLessEqual(int(res_h.iterations), 190)

        est_m = HybridStateEstimator(str(sc_m / "model.e"), str(sc_m / "model.meas_3"), parameters=self._qinling_params())
        est_m.run(remove_bad_data=False)
        er_m = est_m.multi_energy_estimate_result
        self.assertTrue(bool(er_m.converged))
        # 第 69 轮加入非注入零迎风流出闭合后，该工况收敛至更优物理稳态（J/dof 0.620 -> 0.470），稳定收敛在 100 步内
        self.assertLessEqual(int(er_m.iterations), 100)

    def test_thermal_coupled_pipe_not_classified_as_slave(self):
        """热/汽网迎风平衡节点相连管段即使在零流/因果截断下雅可比耦合元暂为0，也绝不可误判为纯从属列。"""
        est = _make_dummy_estimator()
        est.network.thermal = True
        est.network.steam = False
        est.active_measurements = ()
        # 使用生产环境真实编译计划键 tbal_plan["he_passive_idx"]（管0、管1均参与节点1热平衡混合）
        est._get_compiled_meas_plan = lambda active: {
            "tbal_plan": {"he_passive_idx": np.array([0, 1], dtype=np.int64)},
            "adv_passive_idx": np.array([], dtype=np.int64),
        }
        # 仅在 PIPE_LAW 行有非零元的模拟雅可比（模拟热网因果截断后 TS_BALANCE 对 q 偏导置0）
        H = csr_matrix(
            (
                np.array([1.0, 1.0], dtype=np.float64),
                (np.array([0, 1]), np.array([3, 4])),
            ),
            shape=(2, 5),
        )
        pipe_law_mask = np.array([True, True], dtype=bool)
        sm = est._find_slave_passive_flow_mask(H, col_offset=0, pipe_law_row_mask=pipe_law_mask)
        self.assertFalse(bool(np.any(sm)))


if __name__ == "__main__":
    unittest.main()
