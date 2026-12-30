"""Flat-start verification. Run from the analysis checkout with run.py replay.jsonl."""
import concurrent.futures as cf
import json
import os
import sys
import time
import traceback
from pathlib import Path
from criteria import MAX_ITER, TOL

for k in ('OMP', 'OPENBLAS', 'MKL', 'NUMEXPR'):
    os.environ[k + '_NUM_THREADS'] = '1'
out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root))
from algorithm_parameters import load_se_parameters
from secore.se_strict import run_strict_files
import numpy as np

base = root.parent / 'se_benchmarks'
params = load_se_parameters(root.parent / 'workspace/qinling/realtime/data/analysis/se/se.para')


def deviations(se, m):
    truth = {}
    for line in m.with_name('model.lf').open(encoding='utf8'):
        if line.startswith('<'):
            tag = line.strip()[9:-1]
        elif tag.endswith('Node') and line.startswith('#'):
            a = line.split()
            truth[tag, a[2]] = a[3:]
    errors = {}
    def add(key, value):
        errors[key] = max(abs(value), errors.get(key, 0.0))
    for domain in ('ac', 'dc'):
        labels = getattr(se, domain + '_state_labels', ())
        if not len(labels):
            continue
        vals = se.estimate_result.x[getattr(se, domain + '_state_slice')]
        offsets = {}
        if domain == 'ac':
            ac = se._ac_sub_estimator
            nodes = ac._ac_node_names
            islands = ac._ac_node_island_pos
            refs = {islands[i]: float(truth['ACNode', nodes[i]][2])
                    for i in ac.reference_pos if ('ACNode', nodes[i]) in truth}
            offsets = {node: refs[island] for node, island in zip(nodes, islands) if island in refs}
        for name, v in zip(labels, vals):
            kind, _, node = name.partition(':')
            kind = {'AC_THETA': 'theta', 'AC_V': 'V', 'DC_V': 'V'}.get(kind, kind)
            a = truth.get((domain.upper() + 'Node', node))
            if a and kind == 'V':
                add(domain + '_V', v - float(a[0]))
            if a and kind == 'theta' and node in offsets:
                add('deg', (np.degrees(v) + offsets[node] - float(a[2]) + 180) % 360 - 180)
    for key, est in se.fluid_estimators.items():
        for name, v in zip(est.state_labels, est.result.x):
            dt, _, tail = name.partition(':')
            node, _, kind = tail.rpartition(':')
            a = truth.get((dt, node))
            col = {'PRESSURE': 0, 'T_SUPPLY': 1, 'T_RETURN': 2, 'ENTHALPY': 1}.get(kind)
            if a and col is not None and col < len(a) and a[col] != '-':
                if kind == 'PRESSURE':
                    v = max(v, 1e-12) ** (1. / est.network.potential_power)
                add(key + '_' + kind, v - float(a[col]))
    return errors


def run(job):
    path, n = job
    m = base / path
    limit = 30 if n >= 5000 else 100
    bdr = int(m.name[-1]) >= (4 if 'scenarios' in m.parts else 5)
    d = dict(path=path, n=n, bdr=bdr, limit=limit)
    try:
        p = params.with_overrides(strict_terminal=True, flat_start=True, max_iter=MAX_ITER, tol=TOL,
                                  max_remove=limit, enable_measurement_prefilter=True)
        t = time.perf_counter()
        se, res, attempts = run_strict_files(m.with_name('model.e'), m, p, remove_bad_data=bdr)
        d.update(tol=p.tol, max_iter=p.max_iter, attempts=attempts)
        agg = se.multi_energy_result
        if agg.errors:
            d['domain_errors'] = agg.errors
        if res is None:
            only, = se.fluid_estimators.values()
            res = only.se_result
        r = res.statistics
        raw = se.multi_energy_estimate_result or se.estimate_result
        obs = raw.observability
        d.update(seconds=time.perf_counter()-t, ok=bool(raw.converged and agg.converged),
                 it=sum(a['it'] for a in attempts), total=sum(a['total'] for a in attempts), J=float(raw.objective),
                 dx=float(raw.max_correction), obs=bool(obs.observable and agg.observable),
                 states=int(obs.state_count), count=int(obs.measurement_count),
                 deficiency=int(obs.deficiency), numeric=int(obs.numeric_deficiency or 0),
                 prefilter=r.prefiltered_measurement_count, rounds=raw.bdr_rounds,
                 pseudo=r.pseudo_measurement_count, filled=obs.pseudo_filled_state_count,
                 finite=bool(all(np.isfinite(a).all() for a in (raw.x, raw.z_est, raw.residual))),
                 removed=[int(x.measurement.idx) for x in se.removed_bad_data])
        d.update(reason=raw.strict_reason, pred=raw.strict_step, eq=raw.strict_eq, before=raw.pre_strict_dx, oldJ=raw.pre_strict_objective)
        d['certificate_tol'] = getattr(raw,'strict_tolerance',None)
        d['last'] = attempts[-1]['last']
        peak = attempts[-1]['peak']
        d['peak_column'] = peak
        d['peak_state'] = ''
        if peak >= 0:
            for key, est in se.fluid_estimators.items():
                sl = se.fluid_state_slices[key]
                if sl.start <= peak < sl.stop:
                    d['peak_state'] = str(est.state_labels[peak-sl.start])
            for domain in ('ac','dc'):
                sl = getattr(se, domain+'_state_slice', None)
                labels = getattr(se, domain+'_state_labels', ())
                if sl is not None and len(labels) and (sl.start or 0) <= peak < (sl.stop or 0):
                    d['peak_state'] = str(labels[peak-(sl.start or 0)])
        d['largest_cost_id'] = int(raw.measurement_table.idx[np.argmax(
            raw.measurement_table.weight * np.square(raw.residual))]) if raw.residual.size else None
        d['max_error'] = deviations(se, m)
    except Exception:
        d['error'] = traceback.format_exc()
    return d


if __name__ == '__main__':
    jobs = [(f.relative_to(base).as_posix(), x['total_nodes'])
            for x in json.loads((base/'index.json').read_text('utf8'))['cases']
            for f in (base/x['rel_dir']).rglob('model.meas_*')]
    if len(sys.argv) > 2:
        targets = set((out/sys.argv[2]).read_text('utf8').splitlines())
        jobs = [j for j in jobs if j[0] in targets]
    with cf.ProcessPoolExecutor(int(os.getenv('SE_WORKERS', '6'))) as pool, (out/sys.argv[1]).open('x', encoding='utf8') as fp:
        for fut in cf.as_completed([pool.submit(run, j) for j in sorted(jobs, key=lambda j: -j[1])]):
            print(json.dumps(fut.result(), default=float), file=fp, flush=True)

