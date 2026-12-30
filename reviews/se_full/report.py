"""Join the four historical lists with live per-file verification, without counting reruns twice."""
import collections
import csv
import json
import math
from pathlib import Path
import re

out = Path(__file__).resolve().parent
base = out.parents[2] / 'se_benchmarks'
paths = sorted(f.relative_to(base).as_posix() for f in base.rglob('model.meas_*'))
mapping = {}
for path in paths:
    a = path.split('/')
    mapping[('/'.join(a[:2]), a[3][:3] if len(a) > 3 else 'base', a[-1][-1])] = path

history = collections.defaultdict(lambda: collections.defaultdict(set))
for v in range(16, 20):
    report = Path.home()/'Desktop'/f'SE_FLAT_START_STAGE2_V{v}_FULL_ANOMALY_REPORT.md'
    section = ''
    missing = []
    for line in report.read_text('utf-8-sig').splitlines():
        if line.startswith('###'):
            section = line.split('：')[0].split(' ')[1].rstrip('.')
            if section == '附表':
                section = line.split()[2].split('：')[0]
        if not re.match(r'^\|\s*\d+\s*\|', line):
            continue
        case = re.search(r'`([a-z_]+/[^\x60]+)`', line)
        if not case:
            continue
        matches = re.findall(r'(base|sc[1-4])(?:_\w+)?/(?:[be]m|ext_meas_|base_meas_)([1-6])', line)
        if not matches:
            missing.append(line[:100])
        for sc, i in matches:
            key = case[1], sc, i
            if key in mapping:
                history[mapping[key]][v].add(section)
            else:
                missing.append(key)
    print(v, sum(v in item for item in history.values()), 'unmapped', len(missing), missing[:2])


def read(name):
    f = out / (name + '.jsonl')
    if f.exists():
        for line in f.read_text('utf8').splitlines():
            yield json.loads(line)


labels = {r['folder']: r for r in read('labels')}
results = {}
for name in ('all',):
    for r in read(name):
        results[r['path']] = dict(r, run=name)
all_rows = []
for path in paths:
    d = results.get(path, {'path': path})
    row = {k: val for k, val in d.items() if k not in ('removed', 'max_error')}
    row['historical'] = path in history
    for v in range(16, 20):
        row[f'V{v}'] = ','.join(sorted(history.get(path, {}).get(v, ())))
    flags = []
    if 'error' in d:
        flags.append('error')
    elif 'ok' not in d:
        flags.append('pending')
    else:
        if not d['ok']:
            flags.append('NC')
        if not d['obs'] or d['deficiency'] or d.get('numeric'):
            flags.append('rank')
        if not d.get('finite', True) or not all(math.isfinite(d[k]) for k in ('J','dx','seconds')):
            flags.append('nonfinite')
        if d['seconds'] >= (3 if d['n'] < 100 else 10 if d['n'] < 1000 else 20):
            flags.append('slow')
        if d['it'] >= 100:
            flags.append('iterations')
        if d['total'] >= 400:
            flags.append('total')
        if d['pseudo'] > 2000:
            flags.append('pseudo')
        if d.get('filled') and not d['pseudo']:
            flags.append('implicit')
        removed = set(d['removed'])
        source = labels[path.rsplit('/',1)[0]]
        injected = set(source[path[-1]]) if d['bdr'] else set()
        row.update(rm=len(removed), injected=len(injected), tp=len(removed & injected),
                   fp=len(removed-injected), fn=len(injected-removed))
        row['dof'] = max(1, d['count'] - len(removed) - d['states'])
        row['ratio'] = d['J']/row['dof']
        row['active_ratio'] = d['J']/max(1, d['count'] - d['states'])
        if row['ratio'] > (5 if path.endswith('meas_3') and 'scenarios' in path else 2):
            flags.append('J')
        if row['fn'] and row['ratio'] > 2:
            flags.append('miss')
        if row['fp'] >= 15 or (removed and row['tp'] == 0):
            flags.append('FP')
        if len(removed) >= d['limit']:
            flags.append('cap')
        row.update(d.get('max_error', {}))
        if any(row.get(k,0) > lim for k,lim in [('ac_V',.25),('dc_V',.25),('deg',30),('heat_T_SUPPLY',30),('gas_PRESSURE',5),('steam_PRESSURE',5),('hydro_PRESSURE',5),('water_PRESSURE',20)]):
            flags.append('drift')
    row['flags'] = ','.join(flags)
    all_rows.append(row)

keys = list(dict.fromkeys(k for r in all_rows for k in r))
for file, rows in [('audit', all_rows), ('historical', [r for r in all_rows if r['historical']]),
                   ('flagged', [r for r in all_rows if r['flags']])]:
    with (out/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)
print('unique', len(results), 'historical', sum(bool(x) for x in history.values()))
print(collections.Counter(k for row in all_rows for k in row['flags'].split(',') if k))
print(collections.Counter(r.get('error','').splitlines()[-1] for r in all_rows if r.get('error')).most_common(5))
print({k:sum(r.get(k,0) for r in all_rows) for k in ('ok','tp','fp','fn')})
for row in all_rows:
    if 'NC' in row['flags'] or 'rank' in row['flags']:
        print(row['path'], row['flags'])
