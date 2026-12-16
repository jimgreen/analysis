"""第 16 轮：交直流混合网 BDR 兜底初值限步截断防空转守卫单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import secore.hybrid_electric_se as hy  # noqa: E402


def test_fallback_cap_guard_env_parsing(monkeypatch):
    """环境变量 SE_HYBRID_FALLBACK_CAP_GUARD 缺省开启，支持显式开关解析。"""
    monkeypatch.delenv("SE_HYBRID_FALLBACK_CAP_GUARD", raising=False)
    assert hy._hybrid_fallback_cap_guard_enabled() is True

    for off_val in ("0", "false", "False", "off", "NO", " 0 "):
        monkeypatch.setenv("SE_HYBRID_FALLBACK_CAP_GUARD", off_val)
        assert hy._hybrid_fallback_cap_guard_enabled() is False

    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("SE_HYBRID_FALLBACK_CAP_GUARD", on_val)
        assert hy._hybrid_fallback_cap_guard_enabled() is True


def test_hybrid_fallback_cap_guard_wired_in_batch_and_single():
    """验证交直流 BDR 批删与单删回滚路径均已接入兜底初值限步截断防空转守卫。"""
    src = Path(hy.__file__).read_text(encoding="utf-8")
    assert src.count("_hybrid_fallback_cap_guard_enabled()") >= 2
    assert "fallback_cap_hopeless" in src
    assert "if not fallback_cap_hopeless:" in src
    assert "cur_obj > prev_obj * 1.05" in src


def test_hybrid_bdr_consistent_with_guard_on_and_off(monkeypatch, tmp_path: Path):
    """交直流混合网带坏数据算例在守卫开启与关闭下均正常收敛、检出一致且残差一致。"""
    from lfcore.hybrid_lf import HybridPowerFlowCalc
    from model.dc_array_model import BRANCH_COLS as DC_BRANCH_COLS
    from model.hybrid_array_model import build_hybrid_ppc_from_e_file
    from secore.hybrid_se import HybridStateEstimator
    from tests.test_ac_current_measurements import (
        LF_PARAMS,
        SE_PARAMS,
        _build_5dev_ac_network_text,
        _build_ac_meas_rows_from_lf,
        _write_meas_file,
    )

    hybrid_text = _build_5dev_ac_network_text() + """
<DCNode>
@ idx name vbase voltage isl run_stat
# 101 dn1 10.0 10.0 1 1
# 102 dn2 10.0 10.0 1 1
</DCNode>

<DCBranch>
@ idx name i_node j_node r run_stat
# 1 dbr1 101 102 0.02 1
</DCBranch>

<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 dg1 101 V 0.0 10.1 0.0 1
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dld1 102 5.0 1.0 0.0 0.0 1
</DCLoad>

<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
# 1 conv1 5 101 0.005 0.005 PQ NONE 5.0 0.0 1.0 0.0 0.0 1
</DCACConverter>
"""
    e_path = tmp_path / "hyb_guard.e"
    e_path.write_text(hybrid_text, encoding="utf-8")
    hnet, _hppc = build_hybrid_ppc_from_e_file(str(e_path))
    hlf = HybridPowerFlowCalc(hnet, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    hlf.prepare()
    assert hlf.run(result_mode="array") == 0

    ac_ppc = hlf.ac_calc.ppc
    ac_res = hlf.ac_calc.result if isinstance(getattr(hlf.ac_calc, "result", None), dict) and hlf.ac_calc.result else ac_ppc
    dc_ppc = hlf.dc_calc.ppc
    dc_res = hlf.dc_calc.result if isinstance(getattr(hlf.dc_calc, "result", None), dict) and hlf.dc_calc.result else dc_ppc

    rows = _build_ac_meas_rows_from_lf(ac_ppc, ac_res, start_id=1)
    mid = len(rows) + 1
    p_base = float(ac_ppc["base"]["p_base"])
    dc_bus = dc_res["bus"]
    for r in range(dc_bus.shape[0]):
        v_kv = float(dc_bus[r, 2]) * abs(float(dc_bus[r, 1]))
        rows.append(f"# {mid} m{mid} DCNode {dc_ppc['bus_name'][r]} V 100.0 1 {v_kv:.12g} 0")
        mid += 1
    dc_br = dc_res["branch"]
    for r in range(dc_br.shape[0]):
        # 注入 1 条明显坏数据
        bad_p = float(dc_br[r, DC_BRANCH_COLS['i_p']]) * p_base + 50.0
        rows.append(f"# {mid} m{mid} DCBranch {dc_ppc['branch_name'][r]} P_FROM 100.0 1 {bad_p:.12g} 0")
        mid += 1
        rows.append(f"# {mid} m{mid} DCBranch {dc_ppc['branch_name'][r]} P_TO 100.0 1 {float(dc_br[r, DC_BRANCH_COLS['j_p']]) * p_base:.12g} 0")
        mid += 1
    m_path = _write_meas_file(tmp_path / "hyb_guard.meas", rows)

    monkeypatch.setenv("SE_HYBRID_FALLBACK_CAP_GUARD", "0")
    est_off = HybridStateEstimator(str(e_path), str(m_path), parameters=SE_PARAMS, flat_start=True)
    res_off, rem_off = est_off.estimate_with_bad_data_removal()

    monkeypatch.setenv("SE_HYBRID_FALLBACK_CAP_GUARD", "1")
    est_on = HybridStateEstimator(str(e_path), str(m_path), parameters=SE_PARAMS, flat_start=True)
    res_on, rem_on = est_on.estimate_with_bad_data_removal()

    assert res_off.converged and res_on.converged
    assert len(rem_off) == len(rem_on) >= 1
    assert abs(float(res_off.objective) - float(res_on.objective)) <= 1e-8
