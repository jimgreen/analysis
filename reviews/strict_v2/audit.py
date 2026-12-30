"""Join old and strict results without treating absent/failed cases as passes."""
import csv
import collections
import math
import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
original = out.parent/'se_full'
with (original/'audit.csv').open(encoding='utf-8-sig') as f:
    baseline = {x['path']: x for x in csv.DictReader(f)}
results = {}
initial = {r['path']:r for r in map(json.loads,(out.parent/'strict_se'/'final.jsonl').read_text(encoding='utf8').splitlines())}
parts = ['electric_final', 'fluid', 'thermal_final', 'numeric']
hydraulic_paths = set((out/'hydraulic.txt').read_text(encoding='utf8').splitlines())
if len(sys.argv)>1:
    replay = out / sys.argv[1]
    paths = [json.loads(line)['path'] for line in replay.read_text(encoding='utf-8').splitlines()]
    if set(paths)!=set(baseline) or len(paths)!=len(baseline):
        raise ValueError("Incomplete replay or duplicate paths")
    parts = [replay.stem]
for part in parts:
    file = out / (part+'.jsonl')
    if file.exists():
        for line in file.read_text(encoding='utf-8').splitlines():
            d = json.loads(line)
            if part == 'fluid' and d['path'] not in hydraulic_paths:
                continue
            if d['path'] not in baseline:
                raise ValueError(d['path'])
            d['batch'] = part
            if part == 'numeric':
                if results[d['path']]['reason'] != 'nonfinite step':
                    raise ValueError("Unexpected numeric replay")
                results.pop(d['path'])
            if d['path'] in results:
                raise ValueError('duplicate path ' + d['path'])
            results[d['path']] = d

labels = {i['folder']:i for i in map(json.loads,(original/'labels.jsonl').read_text().splitlines())}
base = out.parents[2] / 'se_benchmarks'
samples = {p.relative_to(base).as_posix() for p in base.rglob('model.meas_*')}
if samples != set(baseline) or set(results) != samples or set(initial) != samples:
    raise ValueError('Benchmark inventory changed or replay is incomplete')
with (out/'final.jsonl').open('w', encoding='utf-8') as fp:
    for path in sorted(results):
        record = dict(results[path])
        for k,v in list(record.items()):
            if isinstance(v,float) and not math.isfinite(v):
                record[k] = None
                record.setdefault('nonfinite_fields',[]).append(k)
        print(json.dumps(record, allow_nan=False), file=fp)
limits = {'ac_V':.25, 'dc_V':.25, 'deg':30, 'heat_T_SUPPLY':30, 'gas_PRESSURE':5,
          'steam_PRESSURE':5, 'hydro_PRESSURE':5, 'water_PRESSURE':20}
rows = []
for path, old in baseline.items():
    d = results.get(path, {})
    over = float(old['dx']) > 1e-8
    old_flags = old['flags']
    row = dict(path=path, old_flags=old_flags, old_dx=old['dx'], old_over=over,
               old_J=old['J'], old_it=old['it'], old_seconds=old['seconds'])
    row['old_flags_no_quota'] = ','.join(k for k in old_flags.split(',') if k!='pseudo')
    first = initial.get(path,{})
    row.update(first_reason=first.get('reason'), first_pred=first.get('pred'),
               first_it=first.get('it'), first_eq=first.get('eq'))
    flags, detail = [], []
    strict = False
    if not d or 'error' in d:
        row['reason'] = 'pending' if not d else d['error']
        flags.append('pending' if not d else 'error')
    else:
        row.update({k: v for k,v in d.items() if k not in ('max_error','removed')})
        row.update(d['max_error'])
        row['reported_total'] = d['total']
        row['total'] = max(d['total'], d['it'])
        finite = d['finite'] and all(math.isfinite(d[k]) for k in ('J','dx','seconds','pred','eq'))
        strict = (d['reason']=='strict' and d['ok'] and finite and d['obs'] and not d['numeric']
                  and not d['deficiency'] and d['it']<=200 and max(abs(d['pred']), abs(d['eq']), abs(d['dx']))<=1e-8)
        if not strict:
            flags.append('NC')
            detail.append(d['reason'])
        if not d['obs'] or d['deficiency'] or d['numeric']:
            flags.append('rank')
        if not d['finite'] or not all(math.isfinite(d[k]) for k in ('J','dx','seconds')):
            flags.append('nonfinite')
        if d['seconds'] >= (3 if d['n']<100 else 10 if d['n']<1000 else 20):
            flags.append('slow')
        if d['it'] >= 100:
            flags.append('iterations')
        if row['total'] >= 400:
            flags.append('total')
        # User requested no quota. Keep the original flags, counts and filled
        # state counts for traceability; implicit fill still triggers a warning.
        row['pseudo_over_2000'] = d['pseudo'] > 2000
        if d['filled'] and not d['pseudo']:
            flags.append('implicit')
        removed=set(d['removed'])
        injected=set(labels[path.rsplit('/',1)[0]][path[-1]]) if d['bdr'] else set()
        row.update(rm=len(removed), injected=len(injected), tp=len(removed&injected),
                   fp=len(removed-injected), fn=len(injected-removed))
        row['dof']=max(1,d['count']-len(removed)-d['states'])
        row['ratio']=d['J']/row['dof']
        row['fp_ids']=' '.join(map(str,sorted(removed-injected)))
        row['fn_ids']=' '.join(map(str,sorted(injected-removed)))
        if row['ratio'] > (5 if path.endswith('meas_3') and 'scenarios' in path else 2):
            flags.append('J')
        if row['fn'] and row['ratio'] > 2:
            flags.append('miss')
        if row['fp']>=15 or (removed and not row['tp']):
            flags.append('FP')
        if len(removed)>=d['limit']:
            flags.append('cap')
        drift=[k for k,v in limits.items() if row.get(k,0)>v]
        if drift:
            detail.extend(drift)
            flags.append('drift')
        if path.startswith('dc_grid/dc_cigre_b4_full/'):
            detail.append('LF DC island zero voltage')
        if 'J' in flags and path.startswith('steam_net/'):
            detail.append('check enthalpy balance')
        if not strict and math.isfinite(d['pred']) and math.isfinite(d['eq']):
            if d['pred']>1e-8:
                detail.append('undamped step > tol')
            if d['eq']>1e-8:
                detail.append('balance residual > tol')
    row.update(strict=strict, flags=','.join(flags), detail=' | '.join(detail),
               passed=strict and not flags)
    row['regression'] = first.get('ok') is True and not strict
    row['recovered'] = first.get('ok') is False and strict
    rows.append(row)
cols=list(dict.fromkeys(k for row in rows for k in row))
for name, subset in [('audit',rows),('previous_flags',[r for r in rows if r['old_flags']]),
                     ('unconverged',[r for r in rows if not r['strict']]),
                     ('previous_nc',[r for r in rows if r['first_reason']!='strict']),
                     ('regressions',[r for r in rows if r['regression']]),
                     ('recovered',[r for r in rows if r['recovered']]),
                     ('previous_no_quota',[r for r in rows if r['old_flags_no_quota']]),
                     ('previous_dx',[r for r in rows if r['old_over']]),
                     ('remaining',[r for r in rows if not r['passed']])]:
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,cols)
        writer.writeheader()
        writer.writerows(subset)
print(len(results),collections.Counter(r['reason'][:50] for r in rows))
print('strict',sum(r['strict'] for r in rows),'all criteria',sum(r['passed'] for r in rows))
print('recovered',sum(r['recovered'] for r in rows),'regressions',sum(r['regression'] for r in rows))
print(collections.Counter(k for row in rows for k in row['flags'].split(',') if k))
for key, subset in [('original warnings',[r for r in rows if r['old_flags']]),
                    ('without quota',[r for r in rows if r['old_flags_no_quota']]),
                    ('old dx',[r for r in rows if r['old_over']]),
                    ('old clean',[r for r in rows if not r['old_over'] and not r['old_flags']])]:
    print(key,len(subset),sum(r['strict'] for r in subset),sum(r['passed'] for r in subset))
for key in sorted({r['path'].split('/')[0] for r in rows}):
    subset=[r for r in rows if r['path'].startswith(key+'/')]
    print(key,len(subset),sum(r['strict'] for r in subset),sum(r['passed'] for r in subset))
