"""第 90 轮流体弯曲流形 Fletcher SOC、早退修复与多能有效电压下界统一回归单元测试。

覆盖三大共性数学与工程机制：
1. 多能状态裁剪、越界守卫、积极集盒下界与终端 ALM 投影统一接入 ``_effective_voltage_min()``，
   在 ``voltage_floor < voltage_min`` 与 ``voltage_floor > voltage_min`` 双向配置下口径完全一致；
2. 独立流体与多能联合求解器对跨轮传入的 ``_hint_lm_damping`` 安全封顶至 ``<= 1.0``，
   防止上一轮触顶死锁阻尼（100.0 / 1e4）传入新一轮致 ``it=1`` 提前 ``break``；
3. 流体主循环无阻尼脱困驻点判据与 ``far_from_stationarity_es`` 重试正确清零脱困标志、解除 ``iteration < 55``
   硬编码早退，并配备混合列式弯曲流形 Fletcher 二阶校正步（SOC）；若本机存在基准库则同步验收原 6 例未收敛样本。
"""
from __future__ import annotations

import inspect
from pathlib import Path
import tempfile
import unittest
import numpy as np

from algorithm_parameters import load_se_parameters
from secore import fluid_se
from secore.hybrid_se import HybridStateEstimator
from tests.test_se_consistency import SE_PARAMS as CONSISTENCY_SE_PARAMS, _generate_hybrid_case


SE_PARAMS_BASE = CONSISTENCY_SE_PARAMS.with_overrides(
    max_iter=100,
    tol=1e-6,
    bad_threshold=3.0,
    voltage_floor=0.05,
    voltage_min=0.10,
    voltage_max=1.90,
)

BENCH_ROOT = Path(r"D:\qinling\se_benchmarks")
SE_PARA_DISK = Path(r"D:\qinling\workspace\realtime\qinling\data\analysis\se\se.para")


def _build_mini_electric_gas_case(tmp_dir: Path) -> tuple[Path, Path]:
    hyb_e, hyb_m = _generate_hybrid_case(6, 4, tmp_dir)
    gas_blocks = "\n".join(
        [
            "<GasMedium>",
            "@ density compressibility molar_mass temperature flow_factor",
            "# 0.8 1.0 0.018 288.15 1.0",
            "</GasMedium>",
            "<GasNode>",
            "@ idx name pressure run_stat",
            "# 1 gn_1 10.0 1",
            "# 2 gn_2 9.6 1",
            "# 3 gn_3 9.2 1",
            "</GasNode>",
            "<GasSource>",
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
            "# 1 gs_1 1 PRESSURE 10.0 0.0 1.0 0.0 10.0 1",
            "</GasSource>",
            "<GasLoad>",
            "@ idx name node flow_set run_stat",
            "# 1 gld_2 2 0.05 1",
            "# 2 gld_3 3 0.15 1",
            "</GasLoad>",
            "<GasPipe>",
            "@ idx name i_node j_node conductance run_stat",
            "# 1 gp_1_2 1 2 1.0 1",
            "# 2 gp_2_3 2 3 1.0 1",
            "# 3 gp_1_3 1 3 1.0 1",
            "</GasPipe>",
        ]
    )
    e_path = tmp_dir / "r90_me_case.e"
    e_path.write_text(hyb_e.read_text(encoding="utf-8") + "\n" + gas_blocks + "\n", encoding="utf-8")

    base_m = [ln for ln in hyb_m.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    max_idx = max(int(ln.split()[1]) for ln in base_m if ln.startswith("#"))
    for k, (dt, dn, mt, val) in enumerate(
        [
            ("GasNode", "gn_1", "PRESSURE", 10.0),
            ("GasNode", "gn_2", "PRESSURE", 9.6),
            ("GasNode", "gn_3", "PRESSURE", 9.2),
            ("GasPipe", "gp_1_2", "FLOW_FROM", 0.5),
            ("GasPipe", "gp_2_3", "FLOW_FROM", 0.3),
            ("GasPipe", "gp_1_3", "FLOW_FROM", 0.4),
        ],
        start=1,
    ):
        base_m.append(f"# {max_idx + k} gm_{k} {dt} {dn} {mt} 100.0 1 {val}")
    base_m.append("</Measurement>")
    m_path = tmp_dir / "r90_me_case.meas"
    m_path.write_text("\n".join(base_m) + "\n", encoding="utf-8")
    return e_path, m_path


class TestRound90FluidSocAndMeBounds(unittest.TestCase):
    """第 90 轮共性消缺机制专项单测。"""

    def test_multi_energy_effective_voltage_min_unified_both_directions(self) -> None:
        """voltage_floor < voltage_min 与 voltage_floor > voltage_min 双向配置下，贴墙温启均不于 it=1 误判越界且收敛。"""
        with tempfile.TemporaryDirectory() as tmpd:
            e_path, m_path = _build_mini_electric_gas_case(Path(tmpd))
            for v_floor, v_min in ((0.05, 0.10), (0.25, 0.10)):
                params = SE_PARAMS_BASE.with_overrides(voltage_floor=v_floor, voltage_min=v_min)
                est = HybridStateEstimator(
                    str(e_path),
                    str(m_path),
                    parameters=params,
                    flat_start=True,
                    auto_prepare=False,
                )
                est.prepare()
                eff_lo = float(est._effective_voltage_min())
                self.assertAlmostEqual(eff_lo, max(v_floor, v_min))
                x_wall = est._multi_energy_initial_state()
                v_cols = est._multi_energy_voltage_cols
                self.assertGreater(v_cols.size, 0)
                # 故意写入低于有效下界的贴墙初值，验证入口 _apply_multi_energy_state_bounds 与越界守卫口径一致
                x_wall[v_cols[-1]] = v_floor
                res = est._estimate_multi_energy(x0=x_wall)
                self.assertTrue(res.converged, f"Failed for floor={v_floor}, min={v_min}")
                self.assertTrue(np.isfinite(res.max_correction))
                self.assertGreaterEqual(float(res.x[v_cols].min()), eff_lo - 1e-9)

    def test_hint_lm_damping_capped_prevents_iter1_abort(self) -> None:
        """外部传入触顶死锁阻尼（1e4 / 100.0）应被自动封顶至 <=1.0，不触发 it=1 提前退出。"""
        with tempfile.TemporaryDirectory() as tmpd:
            e_path, m_path = _build_mini_electric_gas_case(Path(tmpd))
            est = HybridStateEstimator(
                str(e_path),
                str(m_path),
                parameters=SE_PARAMS_BASE,
                flat_start=True,
                auto_prepare=False,
            )
            est.prepare()
            x0 = est._multi_energy_initial_state()
            res_me = est._estimate_multi_energy(x0=x0, _hint_lm_damping=1.0e4)
            self.assertTrue(res_me.converged)
            self.assertTrue(np.isfinite(res_me.max_correction))

            fe = next(iter(est.fluid_estimators.values()))
            obs_f = fe.analyze_observability(add_pseudo=True)
            res_f = fe.estimate(observability=obs_f, _hint_lm_damping=100.0)
            self.assertTrue(res_f.converged)
            self.assertTrue(np.isfinite(res_f.max_correction))

    def test_source_contracts_for_soc_and_unified_voltage_bounds(self) -> None:
        """源码契约护栏：确保多能下界统一调用 _effective_voltage_min 且流体重试清零脱困标志、无 iteration < 55 硬编码。"""
        me_bounds_src = inspect.getsource(HybridStateEstimator._apply_multi_energy_state_bounds)
        self.assertIn("_effective_voltage_min()", me_bounds_src)
        self.assertNotIn("self.voltage_floor", me_bounds_src)

        me_est_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
        self.assertIn("me_v_min = float(self._effective_voltage_min())", me_est_src)
        self.assertIn("force_lm_damping = min(1.0, max(0.0, float(_hint_lm_damping)))", me_est_src)

        fe_est_src = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
        self.assertIn("lm_damping = min(1.0, max(0.0, float(_hint_lm_damping)))", fe_est_src)
        self.assertIn("Fletcher 二阶校正步", fe_est_src)
        self.assertNotIn("and iteration < 55", fe_est_src)
        self.assertIn("_far_es_retries = _es_retries + 1", fe_est_src)

    def test_benchmark_six_previously_unconverged_cases(self) -> None:
        """若本机存在全库基准目录，验收原 v20 的 6 例未收敛样本全部收敛且目标与电压健康。"""
        if not (BENCH_ROOT.exists() and SE_PARA_DISK.exists()):
            self.skipTest("Benchmark directory not present on this host")
        base_p = load_se_parameters(SE_PARA_DISK).with_overrides(
            tol=1e-6, flat_start=True, max_iter=500, max_remove=1000
        )
        targets = [
            ("heat_net", "seu_hs2_51", "sc2_light_reverse", "model.meas_3", False),
            ("heat_net", "seu_hs2_51", "sc4_boundary_shift", "model.meas_3", False),
            ("heat_net", "sw_heat_488", "sc2_light_reverse", "model.meas_3", False),
            ("steam_net", "steam_dhn_931", "sc3_n1_contingency", "model.meas_2", False),
            ("steam_net", "steam_gaslib135_135", "base", "model.meas_3", False),
            ("ies_eh_ehh", "iehgh_e300_g135_h2_134_h225_794", "sc2_light_reverse", "model.meas_4", True),
        ]
        for cat, cid, sc, mf, do_bdr in targets:
            cdir = BENCH_ROOT / cat / cid
            sdir = cdir if sc == "base" else (cdir / "scenarios" / sc)
            if not (sdir / "model.e").exists():
                continue
            se = HybridStateEstimator(e_file=sdir / "model.e", meas_file=sdir / mf, parameters=base_p)
            se.run(remove_bad_data=do_bdr, verbose=False)
            self.assertTrue(se.converged, f"Case {cat}/{cid} [{sc}/{mf}] did not converge")
            self.assertTrue(np.isfinite(se.estimate_result.max_correction))
            if cid == "iehgh_e300_g135_h2_134_h225_794":
                self.assertLess(float(se.estimate_result.objective), 100.0)
                v_cols = se._multi_energy_voltage_cols
                self.assertGreater(float(se.estimate_result.x[v_cols].min()), 0.5)


if __name__ == "__main__":
    unittest.main()
