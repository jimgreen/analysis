"""Read-only electrical model checks. Run at repository root with PYTHONPATH including '.'."""
from pathlib import Path
import sys
import time
import json
import warnings

import numpy as np
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters
from secore.hybrid_se import HybridStateEstimator


ROOT = Path(__file__).resolve().parents[3] / "se_benchmarks"
DOMAINS = ("ac_grid", "dc_grid", "acdc_grid")


def maxabs(v):
    return float(np.max(np.abs(v), initial=0.0))


def power_errors(c, key):
    side = getattr(c, key + "_calc")
    if side is None:
        return {}
    tables = c.result[key]
    ids = tables["bus"][:, 0].astype(np.int64)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    balance = np.zeros((2, len(ids)))
    def add(nodes, p, q=0):
        where = order[np.searchsorted(sorted_ids, nodes)]
        assert np.all(ids[where] == nodes)
        np.add.at(balance[0], where, p)
        if key == "ac":
            np.add.at(balance[1], where, q)

    for device, a in tables.items():
        if not isinstance(a, np.ndarray) or not a.size or device == "bus":
            continue
        cols = side.ppc[device + "_cols"]
        def col(name):
            return a[:, cols[name]] if name in cols else 0
        if device in ("gen", "load", "shunt"):
            sign = 1 if device == "gen" else -1
            add(col("node"), sign * col("p"), sign * col("q"))
        elif device in ("branch", "transformer", "acac", "dcdc"):
            for end in ("i_", "j_"):
                add(col(end + "node"), -col(end + "p"), -col(end + "q"))
        elif device in ("zero_branch", "switch", "break"):
            add(col("i_node"), -col("p"), -col("q"))
            add(col("j_node"), col("p"), col("q"))
        else:
            raise ValueError(device)

    if c.N_dcac:
        conv = c.network.ppc["dcac"][c.dcac_row_pos]
        ports = c.result["dcac"]
        if len(ports) != len(conv):
            ports = ports[c.dcac_row_pos]
        assert len(ports) == c.N_dcac
        j = c.network.ppc["dcac_cols"][key+"_node"]
        if key == "ac":
            add(conv[:, j], -ports[:, 1], -ports[:, 2])
        else:
            add(conv[:, j], -ports[:, 0])
    assert np.isfinite(balance).all()
    worst = np.argmax(np.max(np.abs(balance), axis=0))
    v = tables["bus"][:, 2]
    return {key+"_n": len(ids), key+"_p": maxabs(balance[0]), key+"_q": maxabs(balance[1]),
            key+"_worst": int(ids[worst]), key+"_vmin": float(np.min(v)), key+"_vmax": float(np.max(v))}


def lf(path):
    calc = HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=_default_lf_parameters(),
                               verbose=False, result_mode="array")
    code = calc.run()
    result = {"code": code, "converged": bool(calc.converged), "iter": int(calc.iterations),
              "norm": float(calc.normF), "n": int(calc.x.size)}
    if not code:
        result["back"] = maxabs(calc.get_f(calc.x.copy()))
        result.update(power_errors(calc, "ac"))
        result.update(power_errors(calc, "dc"))
    else:
        result["reason"] = calc.failure_reason
    return result


def scenarios():
    for domain in DOMAINS:
        for folder in sorted((ROOT / domain).iterdir()):
            if not (folder / "model.e").is_file():
                continue
            yield folder
            yield from sorted(p.parent for p in folder.glob("scenarios/*/model.e"))


def record(folder, fn, *args):
    start = time.perf_counter()
    row = {"case": str(folder.relative_to(ROOT).as_posix())}
    with warnings.catch_warnings(record=True) as caught:
        try:
            row.update(fn(folder / "model.e", *args))
        except Exception as exc:
            row["error"] = type(exc).__name__ + " " + str(exc)[:300]
        if caught:
            row["warnings"] = len(caught)
    row["seconds"] = round(time.perf_counter() - start, 3)
    print(json.dumps(row, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    for folder in scenarios():
        case = folder.relative_to(ROOT).as_posix()
        if case == "ac_grid/case13659_pegase/scenarios/sc1_heavy_load" and "--include-slow" not in sys.argv:
            print(json.dumps({"case":case, "status":"skipped_slow"}), flush=True)
            continue
        record(folder, lf)
