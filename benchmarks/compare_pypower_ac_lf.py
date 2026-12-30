"""Reproducible PYPOWER (not native MATPOWER) versus ac_lf comparison.

Run from the repository root. Each invocation below loads the same MAT file
again and creates a new model/solver; no cross-run network or solution reuse.
The optional legacy cases are exported snapshots, not standard IEEE cases.
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import html
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import pstats
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

# Set before importing numerical libraries; only affects this process.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from scipy.io import savemat
from scipy.sparse.linalg import use_solver
from threadpoolctl import threadpool_info, threadpool_limits
from pypower.api import ppoption
from pypower.loadcase import loadcase
from pypower.ext2int import ext2int
from pypower.makeYbus import makeYbus
from pypower.makeSbus import makeSbus
from pypower.bustypes import bustypes
from pypower.idx_bus import BUS_I, BUS_TYPE, VM, VA, PD, QD, GS, BS
from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG, VG
from pypower.idx_brch import F_BUS, T_BUS, TAP, SHIFT, BR_B, BR_STATUS, PF, QF, PT, QT
from algorithm_parameters import PowerFlowParameters
from lfcore.ac_lf import ACPowerFlowCalc, load_ac_ppc_from_e_file
from lfcore import solver_common
from model.ac_array_model import (
    BUS_COLS, GEN_COLS, BRANCH_COLS, TRANSFORMER_COLS,
    _load_matpower_case_from_m_file,
)

RUNPF = importlib.import_module("pypower.runpf")
METHODS = ("pypower_scipy", "ac_array_pyklu", "ac_full_pyklu", "ac_array_scipy")
LABELS = {"pypower_scipy": "PYPOWER / SciPy", "ac_array_pyklu": "ac_lf array / PyKLU",
          "ac_full_pyklu": "ac_lf full 全部读取 / PyKLU", "ac_array_scipy": "ac_lf array / SciPy"}
STANDARD = ("case9", "case14", "case24_ieee_rts", "case30", "case39", "case57", "case118", "case300")


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flat_case(case):
    """Use identical flat starts; controlled bus magnitudes are set to VG."""
    case = {k: np.array(case[k], dtype=float, copy=True) for k in ("bus", "gen", "branch")} | {
        "baseMVA": float(np.asarray(case["baseMVA"]).item()), "version": "2"}
    case["bus"][:, VM] = 1.0
    case["bus"][:, VA] = 0.0
    ids = {int(row[BUS_I]): i for i, row in enumerate(case["bus"])}
    setpoints = {}
    for row in case["gen"]:
        pos = ids[int(row[GEN_BUS])]
        if row[GEN_STATUS] > 0 and case["bus"][pos, BUS_TYPE] in (2, 3):
            values = setpoints.setdefault(pos, [])
            values.append(row[VG])
    for pos, values in setpoints.items():
        if np.ptp(values) > 1e-12:
            raise ValueError("Conflicting VG values require a separate model semantics comparison")
        case["bus"][pos, VM] = values[0]
    return case


def prepare_cases(outdir, legacy_repo, names, *, compressed=False):
    case_dir = outdir / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for name in names:
        if name.startswith("ieee"):
            if legacy_repo is None:
                raise ValueError("--legacy-repo is required for ieee3k/ieee1w snapshots")
            relative = f"data/mat/{name}.m"
            source = subprocess.check_output(["git", "-C", str(legacy_repo), "show", f"HEAD:{relative}"])
            source_path = case_dir / f"{name}_source.m"
            source_path.write_bytes(source)
            case = _load_matpower_case_from_m_file(source_path)
            origin = {"kind": "legacy synthetic exported case", "repository": str(legacy_repo),
                      "commit": git("rev-parse", "HEAD", cwd=legacy_repo), "path": relative,
                      "source_sha256": sha256(source_path),
                      "limits": "Original export collapses zero-impedance ties and evaluates ZIP loads at V=1."}
        else:
            base_name = "case14" if name.startswith("case14_") else name
            module = importlib.import_module(f"pypower.{base_name}")
            case = getattr(module, base_name)()
            origin = {"kind": "PYPOWER bundled case", "module": module.__name__,
                      "source_sha256": sha256(module.__file__)}
            if name == "case14_load120":
                case["bus"][:, [PD, QD]] *= 1.2
                origin["variation"] = "All constant P/Q demands multiplied by 1.2."
            elif name == "case14_phase":
                pos = np.flatnonzero(case["branch"][:, TAP] != 0)[0]
                case["branch"][pos, SHIFT] = 5.0
                case["branch"][pos, BR_B] = 0.04
                origin["variation"] = "First tapped transformer: shift=5 degrees, charging B=0.04 pu."
            elif name == "case14_outage":
                case["branch"][0, BR_STATUS] = 0
                origin["variation"] = "First branch offline; network remains connected."
        case = flat_case(case)
        path = case_dir / f"{name}_flat.mat"
        savemat(path, {"mpc": case}, do_compression=compressed)
        cases.append({"name": name, "file": str(path), "sha256": sha256(path), "source": origin,
                      "mat_compressed":bool(compressed),
                      "buses": len(case["bus"]), "branches": len(case["branch"]),
                      "generators": len(case["gen"]), "base_mva": case["baseMVA"]})
    return cases


def load_reference(path):
    case = loadcase(str(path))
    if not isinstance(case, dict):
        raise ValueError(f"PYPOWER loadcase failed: {case}")
    case["baseMVA"] = float(np.asarray(case["baseMVA"]).item())
    case["version"] = "2"
    return case


def run_once(path, method, tol):
    """Measure actual public solve calls; wrappers only time stage boundaries."""
    if method == "pypower_scipy":
        nr = RUNPF.newtonpf
        info = {}

        def timed_nr(*args, **kwargs):
            start = time.perf_counter_ns()
            ret = nr(*args, **kwargs)
            info["nr_ms"] = (time.perf_counter_ns() - start) / 1e6
            info["newton_steps"] = int(ret[2])
            return ret

        options = ppoption(PF_ALG=1, PF_TOL=tol, PF_MAX_IT=50, ENFORCE_Q_LIMS=False,
                           PF_LIN_SOLVER_NR="", VERBOSE=0, OUT_ALL=0)
        RUNPF.newtonpf = timed_nr
        try:
            t0 = time.perf_counter_ns()
            data = load_reference(path)
            t1 = time.perf_counter_ns()
            result, success = RUNPF.runpf(data, options)
            t2 = time.perf_counter_ns()
        finally:
            RUNPF.newtonpf = nr
        if not success:
            raise RuntimeError(f"PYPOWER did not converge: {path}")
        info.update(e2e_ms=(t2-t0)/1e6, load_ms=(t1-t0)/1e6, api_ms=(t2-t1)/1e6,
                    backend="scipy.sparse.linalg.spsolve/SuperLU", converged=True)
        return result, info

    mode, backend = method.split("_")[1:]
    parameters = PowerFlowParameters(tol, 50, 0.01, 1e6)
    info = {}
    t0 = time.perf_counter_ns()
    ppc = load_ac_ppc_from_e_file(path)
    t1 = time.perf_counter_ns()
    calc = ACPowerFlowCalc(ppc, parameters=parameters, linear_solver=backend, result_mode=mode)
    t2 = time.perf_counter_ns()
    calc.prepare()
    t3 = time.perf_counter_ns()
    original_write = calc._write_back

    def timed_write():
        start = time.perf_counter_ns()
        original_write()
        info["postprocess_ms"] = (time.perf_counter_ns()-start)/1e6

    calc._write_back = timed_write
    start_run = time.perf_counter_ns()
    rc = calc.run()
    run_end = time.perf_counter_ns()
    # Remove the temporary instance override. Assigning a bound method here
    # would create a self-cycle and defer destruction to cyclic GC.
    del calc._write_back
    if rc != 0 or not calc.converged:
        raise RuntimeError(f"ac_lf did not converge: {path}: {calc.normF}")
    immediate_post_ms = info["postprocess_ms"]
    materialize_start = time.perf_counter_ns()
    materialized_entries = 0
    if mode == "full":
        # Normal consumer access forces lazy device dictionaries to generate
        # their values. Include that cost rather than timing only the wrapper.
        for name in calc.lf_result.__dataclass_fields__:
            value = getattr(calc.lf_result, name)
            if name != "arrays" and isinstance(value, dict):
                materialized_entries += sum(1 for _ in value.values())
    t4 = time.perf_counter_ns()
    materialize_ms = (t4-materialize_start)/1e6 if mode == "full" else 0.0
    info["postprocess_ms"] = immediate_post_ms + materialize_ms
    info.update(e2e_ms=(t4-t0)/1e6, load_ms=(t1-t0)/1e6, init_ms=(t2-t1)/1e6,
                prepare_ms=(t3-t2)/1e6, api_ms=(t4-start_run)/1e6,
                nr_ms=(run_end-start_run)/1e6-immediate_post_ms,
                e2e_return_ms=(run_end-t0)/1e6, materialize_ms=materialize_ms,
                materialized_entries=materialized_entries,
                newton_steps=calc.iterations-1, residual_checks=calc.iterations,
                norm_f=calc.normF, backend=calc._linear_solver_resolved, converged=True)
    return calc, info


def maxabs(value):
    return float(np.max(np.abs(value), initial=0.0))


def accuracy(path, reference, calc, tol):
    """Align identifiers and physical boundaries, also retaining raw differences."""
    case = load_reference(path)
    internal = ext2int(case)
    bus_ids = internal["order"]["bus"]["i2e"].astype(int)
    output_ids = calc.result["bus"][:, BUS_COLS["idx"]].astype(int)
    lookup = {v: i for i, v in enumerate(output_ids)}
    rows = np.array([lookup[i] for i in bus_ids])
    state = calc.result["bus"][rows]
    v = state[:, BUS_COLS["voltage"]] * np.exp(1j * state[:, BUS_COLS["angle"]])
    ref_lookup = {int(row[BUS_I]): i for i, row in enumerate(reference["bus"])}
    ref_bus = reference["bus"][[ref_lookup[i] for i in bus_ids]]
    vr = ref_bus[:, VM] * np.exp(1j*np.deg2rad(ref_bus[:, VA]))
    base = case["baseMVA"]
    y, yf, yt = makeYbus(base, internal["bus"], internal["branch"])
    target = makeSbus(base, internal["bus"], internal["gen"])
    ref, pv, pq = bustypes(internal["bus"], internal["gen"])

    def mismatch(voltage):
        mis = voltage * np.conj(y @ voltage) - target
        return maxabs(np.r_[mis[np.r_[pv,pq]].real, mis[pq].imag])

    # Compare the independently assembled admittance matrices in common bus order.
    own_pos = {int(v): i for i, v in enumerate(calc.ppc_node_idx)}
    perm = np.array([own_pos[i] for i in bus_ids])
    yd = calc.Y[perm][:,perm] - y
    errors = {"voltage_pu": maxabs(abs(v)-abs(vr)),
              "angle_degree": maxabs(np.rad2deg(np.angle(v/vr))),
              "ybus_pu": maxabs(yd.data),
              "ac_balance_pu": mismatch(v), "pypower_balance_pu": mismatch(vr)}

    # Original input row order also preserves parallel circuits unambiguously.
    raw_flow = np.zeros((len(case["branch"]),4))
    branch_i = transformer_i = 0
    voltage_by_id = dict(zip(bus_ids, abs(v)))
    for i, row in enumerate(case["branch"]):
        tap = row[TAP] if abs(row[TAP]) > 1e-12 else 1.0
        transformer = abs(tap-1) > 1e-12 or abs(row[SHIFT]) > 1e-12
        if transformer:
            data = calc.result["transformer"][transformer_i]
            transformer_i += 1
            cols = TRANSFORMER_COLS
        else:
            data = calc.result["branch"][branch_i]
            branch_i += 1
            cols = BRANCH_COLS
        raw_flow[i] = data[[cols[k] for k in ("i_p","i_q","j_p","j_q")]] * base
    flow = raw_flow.copy()
    # ac_lf imports the transformer receiving-end B/2 as a separate bus shunt.
    # Recombine that shunt to match MATPOWER's terminal-flow reporting boundary.
    for i, row in enumerate(case["branch"]):
        tap = row[TAP] if abs(row[TAP]) > 1e-12 else 1.0
        if row[BR_STATUS] > 0 and (abs(tap-1) > 1e-12 or abs(row[SHIFT]) > 1e-12):
            flow[i,3] -= 0.5*row[BR_B]*voltage_by_id[int(row[T_BUS])]**2 * base
    ref_flow = reference["branch"][:,[PF,QF,PT,QT]]
    errors.update(branch_p_mw=maxabs(flow[:,[0,2]]-ref_flow[:,[0,2]]),
                  branch_q_mvar=maxabs(flow[:,[1,3]]-ref_flow[:,[1,3]]),
                  raw_branch_q_mvar=maxabs(raw_flow[:,[1,3]]-ref_flow[:,[1,3]]),
                  total_p_loss_mw=abs(float(flow[:,[0,2]].sum()-ref_flow[:,[0,2]].sum())))
    # Independent branch reconstruction from returned voltage detects output errors.
    f = internal["branch"][:,F_BUS].astype(int)
    t = internal["branch"][:,T_BUS].astype(int)
    sf, st = base*v[f]*np.conj(yf@v), base*v[t]*np.conj(yt@v)
    reference_from_voltage = np.c_[sf.real,sf.imag,st.real,st.imag]
    on = internal["order"]["branch"]["status"]["on"]
    errors["output_flow_consistency_mva"] = maxabs(flow[on]-reference_from_voltage)
    own_gen = calc.result["gen"]
    ours = own_gen[:,[GEN_COLS["p"],GEN_COLS["q"]]]*base
    theirs = reference["gen"][:,[PG,QG]]
    gen_ids = case["gen"][:,GEN_BUS].astype(int)
    own_sum = np.zeros((len(bus_ids),2))
    ref_sum = own_sum.copy()
    ext_pos = {v: i for i, v in enumerate(bus_ids)}
    for i, bus_id in enumerate(gen_ids):
        if case["gen"][i,GEN_STATUS] > 0 and bus_id in ext_pos:
            own_sum[ext_pos[bus_id]] += ours[i]
            ref_sum[ext_pos[bus_id]] += theirs[i]
    errors.update(generator_bus_p_mw=maxabs(own_sum[:,0]-ref_sum[:,0]),
                  generator_bus_q_mvar=maxabs(own_sum[:,1]-ref_sum[:,1]),
                  individual_generator_p_mw=maxabs(ours[:,0]-theirs[:,0]),
                  individual_generator_q_mvar=maxabs(ours[:,1]-theirs[:,1]))
    expected_gen = v*np.conj(y@v)*base + internal["bus"][:,PD] + 1j*internal["bus"][:,QD]
    errors["output_generation_consistency_mva"] = maxabs(own_sum[:,0]+1j*own_sum[:,1]-expected_gen)
    # Engineering equivalence gates, deliberately distinguished from solver tolerance.
    gates = {"voltage_pu":1e-7, "angle_degree":1e-5, "ybus_pu":1e-9,
             "branch_p_mw":1e-4, "branch_q_mvar":1e-4, "generator_bus_p_mw":1e-4,
             "generator_bus_q_mvar":1e-4, "output_flow_consistency_mva":1e-4,
             "output_generation_consistency_mva":1e-4,
             "ac_balance_pu":max(1.1*tol,1e-10), "pypower_balance_pu":max(1.1*tol,1e-10)}
    if calc.lf_result is not None:
        object_error = 0.0
        specifications = (
            ("nodes", "bus", "bus_name", BUS_COLS, {"volt":"voltage", "angle":"angle"}),
            ("branches", "branch", "branch_name", BRANCH_COLS,
             {k:k for k in ("i_p","i_q","j_p","j_q")}),
            ("transformers", "transformer", "transformer_name", TRANSFORMER_COLS,
             {k:k for k in ("i_p","i_q","j_p","j_q")}),
            ("generators", "gen", "gen_name", GEN_COLS, {"i_p":"p", "i_q":"q"}),
        )
        for attr, array_key, name_key, cols, fields in specifications:
            objects = getattr(calc.lf_result, attr)
            rows = calc.result[array_key]
            assert len(objects) == len(rows), attr
            names = calc.ppc[name_key]
            for field, col in fields.items():
                values = np.asarray([getattr(objects[str(name)], field) for name in names])
                object_error = max(object_error, maxabs(values-rows[:,cols[col]]))
        errors["full_objects_vs_arrays"] = object_error
        gates["full_objects_vs_arrays"] = 1e-12
    return {"errors":errors, "thresholds":gates,
            "passed":all(errors[k] <= bound for k,bound in gates.items())}


def summarize(runs):
    keys = [k for k in runs[0] if k.endswith("_ms")]
    stats = {}
    for key in keys:
        values = np.array([r[key] for r in runs])
        stats[key] = {"median":float(np.median(values)), "q25":float(np.quantile(values,.25)),
                      "q75":float(np.quantile(values,.75)), "min":float(values.min()), "max":float(values.max())}
    stats["newton_steps"] = sorted(set(r["newton_steps"] for r in runs))
    stats["backends"] = sorted(set(r["backend"] for r in runs))
    return stats


def iteration_diagnostics(path, tol):
    """Count factorization/reuse in a separate untimed call, never in timing samples."""
    profiler = cProfile.Profile()
    calc, info = profiler.runcall(run_once, path, "ac_array_pyklu", tol)
    counts = {}
    for (_file, _line, function), values in pstats.Stats(profiler).stats.items():
        if function in ("factor_jacobian", "solve_reused"):
            counts[function] = counts.get(function, 0) + values[1]
    return {"timing_included": False, "iteration_updates": info["newton_steps"],
            "fresh_factorizations": counts.get("factor_jacobian", 0),
            "reused_factor_solves": counts.get("solve_reused", 0), "final_residual_pu": calc.normF}


def report_html(data, path):
    esc = html.escape
    perf_rows, err_rows, detail_rows = [], [], []
    for case in data["cases"]:
        s = case["stats"]
        pp = s["pypower_scipy"]["e2e_ms"]["median"]
        a = s["ac_array_pyklu"]["e2e_ms"]["median"]
        full = s["ac_full_pyklu"]["e2e_ms"]["median"]
        full_return = s["ac_full_pyklu"].get("e2e_return_ms", s["ac_full_pyklu"]["e2e_ms"])["median"]
        common = s["ac_array_scipy"]["e2e_ms"]["median"]
        nr_ratio = s["pypower_scipy"]["nr_ms"]["median"]/s["ac_array_pyklu"]["nr_ms"]["median"]
        perf_rows.append(f'<tr><td>{esc(case["name"])}</td><td>{case["buses"]}</td><td>{pp:.3f}</td><td>{a:.3f}</td><td>{full_return:.3f}</td><td>{full:.3f}</td><td>{common:.3f}</td><td>{pp/a:.2f}×</td><td>{pp/full:.2f}×</td><td>{nr_ratio:.2f}×</td></tr>')
        e = case["accuracy"]["ac_array_pyklu"]["errors"]
        passed = all(v["passed"] for v in case["accuracy"].values())
        err_rows.append(f'<tr><td>{esc(case["name"])}</td>'+''.join(f'<td>{e[k]:.3e}</td>' for k in ("voltage_pu","angle_degree","branch_p_mw","branch_q_mvar","generator_bus_p_mw","generator_bus_q_mvar","ac_balance_pu"))+f'<td>{"通过" if passed else "需检查"}</td></tr>')
        for method in METHODS:
            row = s[method]
            timing = row["e2e_ms"]
            detail_rows.append(f'<tr><td>{esc(case["name"])}</td><td>{esc(LABELS[method])}</td><td>{timing["median"]:.3f}</td><td>{timing["q25"]:.3f}–{timing["q75"]:.3f}</td><td>{row["load_ms"]["median"]:.3f}</td><td>{row.get("prepare_ms",{}).get("median",float("nan")):.3f}</td><td>{row["nr_ms"]["median"]:.3f}</td><td>{row.get("postprocess_ms",{}).get("median",float("nan")):.3f}</td><td>{row["newton_steps"]}</td></tr>')
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in headers)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    all_pass = all(a["passed"] for c in data["cases"] for a in c["accuracy"].values())
    multi = next((c for c in data["cases"] if c["name"] == "case24_ieee_rts"), None)
    sharing_note = ""
    if multi:
        me = multi["accuracy"]["ac_array_pyklu"]["errors"]
        sharing_note = (f'<p><b>设备级结果不是逐项相同：</b>IEEE 24 节点案例同母线多机分摊的单机最大有功差 '
                        f'{me["individual_generator_p_mw"]:.3f} MW、无功差 '
                        f'{me["individual_generator_q_mvar"]:.3f} Mvar；母线总发电差仅 '
                        f'{me["generator_bus_p_mw"]:.3e} MW / {me["generator_bus_q_mvar"]:.3e} Mvar。'
                        '因此可确认潮流状态一致，不能宣称单机调度分配一致。合成大算例的多机差异亦单独保留于 JSON。</p>')
    max_errors = {key:max(c["accuracy"]["ac_array_pyklu"]["errors"][key] for c in data["cases"]) for key in ("voltage_pu","angle_degree","branch_p_mw","branch_q_mvar")}
    largest = max(data["cases"], key=lambda case: case["buses"])
    a_runs = largest["runs"]["ac_array_pyklu"]
    f_runs = largest["runs"]["ac_full_pyklu"]
    load_share = 100*sum(r["load_ms"] for r in a_runs)/sum(r["e2e_ms"] for r in a_runs)
    phase_shares = {
        label:100*sum(r[key] for r in a_runs)/sum(r["e2e_ms"] for r in a_runs)
        for label,key in (("读取与模型转换","load_ms"),("预处理","prepare_ms"),
                          ("牛顿迭代","nr_ms"),("结果生成","postprocess_ms"))
    }
    dominant_phase = max(phase_shares, key=phase_shares.get)
    output_share = 100*sum(r["postprocess_ms"] for r in f_runs)/sum(r["e2e_ms"] for r in f_runs)
    paired = largest["speedup"]["ac_full_pyklu"]
    ptime = largest["stats"]["pypower_scipy"]["e2e_ms"]["median"]
    scipy_time = largest["stats"]["ac_array_scipy"]["e2e_ms"]["median"]
    conclusions = (f'<p>最大案例 {largest["buses"]:,} 节点：读取及模型转换占 ac_lf array 总耗时 '
                   f'{load_share:.1f}%；full 结果生成占其总耗时 {output_share:.1f}%。'
                   f'本轮 array 占时最高的阶段是{dominant_phase}（{phase_shares[dominant_phase]:.1f}%），'
                   '后续优化应按当前阶段占比排序；同时保留完整结果读取成本，无需引入网络缓存。</p>'
                   f'<p>该案例 full 模式的配对倍率中位数 {paired["median"]:.2f}×，四分位区间 '
                   f'{paired["q25"]:.2f}–{paired["q75"]:.2f}×。'
                   + ('区间跨过 1，不能认定 full 模式有稳定的整轮性能优势。' if paired["q25"] <= 1 <= paired["q75"] else '')
                   + f'同为 SciPy/SuperLU 后端时，ac_lf array 整轮倍率为 {ptime/scipy_time:.2f}×，'
                   '应将矩阵组装优化与 PyKLU 后端的贡献分开解读。</p>'
                   '<p>计时来自正在使用的工作站，未停止其他任务。表格给出实测中位数，JSON 保留配对数据与波动，避免用单次最好成绩作结论。</p>')
    text = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PYPOWER 与 ac_lf 精度及效率对比</title><link rel="icon" href="data:,">
<style>body{{font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#183047;background:#f2f5f8;margin:0}}main{{max-width:1400px;margin:auto;padding:28px}}h1{{font-size:28px}}h2{{margin-top:30px}}.notice{{background:#fff5d9;border-left:5px solid #c68c17;padding:14px}}.card{{background:white;padding:20px;margin:18px 0;border-radius:9px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px}}th,td{{padding:8px 11px;border-bottom:1px solid #dae3eb;text-align:right}}th{{background:#eaf1f7}}th:first-child,td:first-child{{text-align:left}}code{{overflow-wrap:anywhere}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#1763a8}}.sub{{color:#546b80}}</style>
<main><h1>PYPOWER 与 ac_lf：计算精度与效率</h1><p class="sub">{esc(data["created_at"])} · 计算源码 {esc(data["environment"]["git_commit"][:12])} {esc(data["environment"].get("source_state_label", ""))}</p>
<div class="notice"><b>本次没有运行原生 MATPOWER。</b>按用户选择，以 PYPOWER {esc(data["environment"]["packages"]["pypower"])} 为对照。PYPOWER 是 MATPOWER 的 Python 移植；以下耗时不能外推到 MATLAB/Octave、MATPOWER 8.1 或其他稀疏求解后端。</div>
<div class="card"><h2>结果概览</h2><p>{len(data["cases"])} 个案例；全部模式的物理一致性检查：<b>{"通过" if all_pass else "存在未通过项目，请查看 JSON"}</b>。PyKLU/array 最大电压差 {max_errors["voltage_pu"]:.3e} pu，最大相角差 {max_errors["angle_degree"]:.3e}°，最大支路有功/无功差 {max_errors["branch_p_mw"]:.3e} MW / {max_errors["branch_q_mvar"]:.3e} Mvar。</p><p>这是两种实现的一致性验证，不是对真实电网误差或解析真值的证明。</p></div>
<div class="card"><h2>完整调用耗时（中位数，ms）</h2><p>包括每次文件读取、格式转换、拓扑分析、导纳与 Jacobian 准备、牛顿求解和结果生成。倍率 = PYPOWER / ac_lf；大于 1 表示 ac_lf 更快。array 输出与 PYPOWER 的数组结果更接近；full 为当前构造器默认模式。本表分别列出调用返回时间、完整读取设备字典后的时间；full 倍率采用完整读取口径，包含延迟生成结果的成本。</p>{table(["案例","节点","PYPOWER","ac array/KLU","full 返回/KLU","full 全读/KLU","ac array/SciPy","array 倍率","full 倍率","纯迭代倍率"],perf_rows)}</div>
<div class="card"><h2>计算结果一致性</h2><p>下表为 ac_lf PyKLU/array。其他模式、单设备发电差异、未归一化支路差异、Ybus 差异与验收阈值均保存于 JSON。发电功率按母线汇总，以免同一母线多机分摊策略混入潮流解误差。</p>{table(["案例","|ΔV| pu","|Δθ| °","|ΔP支路| MW","|ΔQ支路| Mvar","|ΔP发电| MW","|ΔQ发电| Mvar","AC 残差 pu","检查"],err_rows)}{sharing_note}<p>带充电电纳的变压器：ac_lf 导入时将末端 B/2 计入独立母线并联设备，比较时将其无功并回原支路末端。原始差异仍保留；这不是修改计算解。</p></div>
<div class="card"><h2>阶段耗时与波动</h2><p>IQR 为第 25–75 百分位。纯迭代不含准备及输出。PYPOWER 的准备和后处理保留在 runpf 中，未单独拆出（NaN）。各阶段分别取中位数，不能直接相加。迭代更新数扣除了 ac_lf 的最终残差检查，包含复用 LU 的修正牛顿更新；并不等于重新分解次数。每案另做一次不计时的剖析，JSON 保存新分解与复用次数。</p>{table(["案例","实现","总计 ms","IQR ms","读取/转换","prepare","牛顿迭代","结果生成","迭代更新数"],detail_rows)}</div>
<div class="card"><h2>性能判断与优化方向</h2>{conclusions}</div>
<div class="card"><h2>复现口径</h2><ul><li>输入格式：{"压缩" if data["settings"].get("mat_compressed", False) else "未压缩"} MATLAB Level-5 MAT 文件；性能结论限于所测格式。</li><li>同一未求解 MAT 文件；PQ 节点 V=1、所有角度=0，PV/Slack 电压取发电机设定值。恒 P/Q 负荷，禁用无功越限切换。</li><li>收敛阈值 {data["settings"]["tolerance"]:g} pu，最多 50 步；每种实现预热 {data["settings"]["warmups"]} 次，再测 {data["settings"]["repeats"]} 次；四种实现轮换并反向执行，保存每轮配对倍率。</li><li>{esc(data["settings"].get("algorithm_note", ""))}</li><li>每轮重新读盘、新建模型和求解器、重新建拓扑与矩阵。无跨次网络缓存、无热启动；解释器和模块已加载，操作系统文件缓存未清空，因此不是进程冷启动/冷磁盘测试。</li><li>Python 数值库限制 1 线程。PyKLU 与 SciPy/SuperLU 均实测；当前完整调用中 MAT→内部设备表转换时间已计入。</li><li>ieee3k/ieee1w/ieee3w 为旧仓库导出的合成扩展案例，节点数以表内实际值为准；不是标准 IEEE 3000/10000/30000 节点案例，也不代表原 E 文件的全部 ZIP/开关语义。</li><li>本次对比没有修改求解器。工作区已有修改已纳入源码快照；实际状态以 SHA256 为准。原始模型、SHA256、逐轮耗时、后端版本、独立功率平衡检查均见配套 JSON。</li></ul><p><a href="comparison.json">完整 JSON</a> · <a href="https://github.com/rwl/PYPOWER">PYPOWER 官方项目</a> · <a href="https://matpower.org/download/">MATPOWER 官方下载与版本</a></p><pre>{esc(json.dumps(data["environment"],ensure_ascii=False,indent=2))}</pre></div></main></html>'''
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"output"/"pypower_ac_lf_20261121")
    parser.add_argument("--legacy-repo", type=Path)
    parser.add_argument("--cases", nargs="+", default=[*STANDARD,"case14_load120","case14_phase","case14_outage"])
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--compressed", action="store_true", help="Use compressed MATLAB Level-5 fixtures for both solvers.")
    args = parser.parse_args()
    if args.repeats < 2 or args.warmups < 0:
        parser.error("Need at least two repeats and non-negative warmups")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    fixtures = prepare_cases(args.output,args.legacy_repo,args.cases,compressed=args.compressed)
    use_solver(useUmfpack=False)
    snapshot_path = args.output / "benchmark_executed.py"
    snapshot_path.write_bytes(Path(__file__).read_bytes())
    source_manifest_path = ROOT / "source_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8")) if source_manifest_path.exists() else {}
    adaptive = hasattr(solver_common, "AdaptiveNewtonFactor")
    algorithm_note = ("PYPOWER：标准牛顿法；ac_lf：自适应修正牛顿法，在同一次求解内按残差收缩条件复用 LU。"
                      if adaptive else "PYPOWER 与 ac_lf 均使用标准牛顿法。")
    with threadpool_limits(limits=1):
        data = {"created_at":datetime.now(ZoneInfo("Pacific/Auckland")).isoformat(),
                "comparison":"PYPOWER versus ac_lf; native MATPOWER NOT executed",
                "settings":{"tolerance":args.tol,"repeats":args.repeats,"warmups":args.warmups,
                            "mat_compressed":args.compressed,
                            "max_iterations":50,"flat_start":True,"enforce_q_limits":False,
                            "algorithm_note":algorithm_note,"within_solve_lu_reuse":adaptive,
                            "full_results_materialized":True,
                            "reuse_network":False,"process_startup_included":False},
                "environment":{"python":sys.version,"executable":sys.executable,
                    "platform":platform.platform(),"processor":platform.processor(),
                    "git_commit":source_manifest.get("git_commit") or git("rev-parse","HEAD"),
                    "git_status":source_manifest.get("git_status") or git("status","--short"),
                    "source_snapshot":str(ROOT) if source_manifest else None,
                    "source_state_label":source_manifest.get("state_label", ""),
                    "packages":{p:importlib.metadata.version(p) for p in ("numpy","scipy","pypower","PyKLU","threadpoolctl")},
                    "threadpools":threadpool_info(),"script_sha256":sha256(__file__),
                    "executed_script_snapshot":str(snapshot_path),
                    "solver_sha256":{p:sha256(ROOT/p) for p in (
                        "lfcore/ac_lf.py", "lfcore/common.py", "lfcore/solver_common.py",
                        "model/ac_array_model.py", "model/array_common.py", "efile_read.py",
                        "model/ppc_topology.py", "model/topology.py")}},"cases":[]}
        for fixture in fixtures:
            path = Path(fixture["file"])
            reference, _ = run_once(path,"pypower_scipy",args.tol)
            checks = {}
            for method in METHODS[1:]:
                calc, _ = run_once(path,method,args.tol)
                checks[method] = accuracy(path,reference,calc,args.tol)
                del calc
            for _ in range(args.warmups):
                for method in METHODS:
                    result, _info = run_once(path,method,args.tol)
                    del result
            runs = {method:[] for method in METHODS}
            orders = []
            for repeat in range(args.repeats):
                offset = repeat % len(METHODS)
                order = list(METHODS[offset:]+METHODS[:offset])
                if (repeat//len(METHODS))%2:
                    order.reverse()
                orders.append(order)
                for method in order:
                    result, timing = run_once(path,method,args.tol)
                    runs[method].append(timing)
                    del result
            stats = {method:summarize(times) for method,times in runs.items()}
            ratios = {}
            for method in METHODS[1:]:
                paired = [p["e2e_ms"]/a["e2e_ms"] for p,a in zip(runs[METHODS[0]],runs[method])]
                ratios[method] = {"paired_e2e_ratios":paired,"median":float(np.median(paired)),
                                  "q25":float(np.quantile(paired,.25)),"q75":float(np.quantile(paired,.75))}
            row = fixture | {"accuracy":checks,"stats":stats,"runs":runs,"orders":orders,"speedup":ratios,
                             "iteration_diagnostics":iteration_diagnostics(path,args.tol)}
            data["cases"].append(row)
            (args.output/"comparison.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
            report_html(data,args.output/"comparison.html")
            print(json.dumps({"case":fixture["name"],"buses":fixture["buses"],
                "pass":all(v["passed"] for v in checks.values()),
                "e2e_ms":{m:round(stats[m]["e2e_ms"]["median"],3) for m in METHODS},
                "nr_ms":{m:round(stats[m]["nr_ms"]["median"],3) for m in METHODS},
                "errors":checks["ac_array_pyklu"]["errors"]},ensure_ascii=False),flush=True)
    print(f"Report: {args.output/'comparison.html'}",flush=True)
    return 0 if all(v["passed"] for c in data["cases"] for v in c["accuracy"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
