"""Time-bounded integration check. Run explicitly from the repository root."""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest


def test_heavy_pegase_finishes_with_a_verified_outcome():
    root = Path(__file__).resolve().parents[2]
    path = root.parent / "se_benchmarks/ac_grid/case13659_pegase/scenarios/sc1_heavy_load/model.e"
    if not path.exists():
        pytest.skip("Requires local PEGASE 13659 heavy-load case")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    source = """
import sys,time,json
sys.path.insert(0, 'reviews/round76')
from scan import _default_lf_parameters, _read_lf_network_from_file, HybridPowerFlowCalc, maxabs, power_errors
start=time.perf_counter()
p=_default_lf_parameters()
c=HybridPowerFlowCalc(_read_lf_network_from_file(sys.argv[1]),parameters=p,verbose=False,result_mode='array')
rc=c.run()
elapsed=time.perf_counter()-start
back=maxabs(c.get_f(c.x.copy()))
r=dict(code=rc,seconds=elapsed,converged=bool(c.converged),norm=float(c.normF),iterations=int(c.iterations),
       back=back,reason=c.failure_reason,tol=p.tol)
if not rc:
    r.update(power_errors(c,'ac'))
print(json.dumps(r,ensure_ascii=True))
"""
    try:
        proc = subprocess.run([sys.executable, "-c", source, str(path)], cwd=root, env=env,
                              text=True, capture_output=True, timeout=90, check=True)
    except subprocess.TimeoutExpired:
        pytest.fail("PEGASE heavy load exceeded the 90-second review budget")
    result = json.loads(proc.stdout.splitlines()[-1])
    print(json.dumps(result, ensure_ascii=False))
    assert result["norm"] == pytest.approx(result["back"], abs=1e-10)
    if result["code"] == 0:
        assert result["converged"] and max(result[k] for k in ("back","ac_p","ac_q")) < result["tol"]
    else:
        assert not result["converged"] and result["reason"]
        assert result["tol"] <= result["back"] < 0.1
        assert format(result["back"], ".2e") in result["reason"]
