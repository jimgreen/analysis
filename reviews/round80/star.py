"""Independent AC feeder limits with shared reference and analytic event locations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from lfcore.continuation import trace_ac_continuation
from lfcore.common import isolated_lf_ppc, lf_input_signature
from mcpcore.service import _default_lf_parameters
from model.ac_array_model import build_ac_ppc_from_e_file, GEN_COLS, LOAD_COLS, BUS_COLS


def model(root, count):
    text = ["<Model>", "@ p_base u_unit p_unit i_unit", "# 100 kV MW kA", "</Model>"]
    def section(name, header, rows):
        text.extend([f"<{name}>", "@ idx name " + header, *rows, f"</{name}>"])
    section("ACNode", "vbase voltage angle isl run_stat",
            [f"# {j} b{j} 100 100 0 1 1" for j in range(1, count+2)])
    section("ACBranch", "i_node j_node r x b run_stat",
            [f"# {i} br{i} 1 {i+1} 0 .5 0 1" for i in range(1, count+1)])
    section("ACGenerator", "node control_type p_set q_set v_set alpha run_stat",
            ["# 1 g1 1 SLACK 0 0 100 1 1"] +
            [f"# {i} g{i} {i} PV 0 0 100 1 1" for i in range(2, count+2)])
    section("ACLoad", "node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
            [f"# {i} l{i} {i+1} 20 1 0 0 0 1 0 0 1" for i in range(1, count+1)])
    path = root / "star.e"
    path.write_text("\n".join(text)+"\n", encoding="utf8")
    return build_ac_ppc_from_e_file(path)


def check(count=1024):
    with TemporaryDirectory() as tmp:
        base = model(Path(tmp), count)
    q = np.resize([.08, .1, .12, .14], count)
    base["_gen_q_max"] = np.r_[np.nan, q]
    base["_gen_q_min"] = np.r_[np.nan, np.full(count, -.2)]
    target = isolated_lf_ppc(base)
    target["load"][:, LOAD_COLS["pbase"]] = .9
    params = _default_lf_parameters().with_overrides(tol=1e-9)
    for first, end, direction in [(base, target, "up"), (target, base, "down")]:
        before = list(map(lf_input_signature, (first, end)))
        start = time.perf_counter()
        r = trace_ac_continuation(first, end, parameters=params, enforce_q_limits=True)
        elapsed = time.perf_counter() - start
        events = [(e.action, e.fraction, len(e.rows)) for e in r.events]
        print(json.dumps(dict(direction=direction, status=r.status, seconds=elapsed, events=events)))
        assert r.status == "target" and list(map(lf_input_signature, (first, end))) == before
        forward = direction == "up"
        action = "limit" if forward else "release"
        switches = [e for e in r.events if e.action == action]
        assert len(switches) == 4
        expected = (np.sqrt(4*q-q*q)-.2)/.7
        if not forward:
            expected = 1.-expected
        for e in switches:
            assert len(e.rows) == count//4
            np.testing.assert_allclose(e.fraction, expected[np.asarray(e.rows)-1], atol=1e-7, rtol=0.)
        vm = r.solution.result["bus"][1:, BUS_COLS["voltage"]]
        expected_v = np.sqrt((1+q+np.sqrt(1+2*q-.9**2))/2) if forward else np.ones(count)
        out_q = r.solution.result["gen"][1:, GEN_COLS["q"]]
        np.testing.assert_allclose(out_q, q if forward else 2-np.sqrt(4-.2**2), atol=1e-8, rtol=0.)
        np.testing.assert_allclose(vm, expected_v, atol=1e-8, rtol=0.)
        assert max(abs(r.solution.get_f(r.solution.x))) < params.tol


if __name__ == "__main__":
    check()
