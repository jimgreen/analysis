"""Join old and strict results without treating absent/failed cases as passes."""
import csv
import collections
import math
import json
import sys
from pathlib import Path
from criteria import MAX_ITER, TOL

out = Path(__file__).resolve().parent
original = out.parent/'se_full'
with (original/'audit.csv').open(encoding='utf-8-sig') as f:
    baseline = {x['path']: x for x in csv.DictReader(f)}
results = {}
initial = {r['path']:r for r in map(json.loads,(out.parent/'strict_v3'/'final.jsonl').read_text(encoding='utf8').splitlines())}
earlier = {r['path']:r for r in map(json.loads,(out.parent/'strict_v2'/'final.jsonl').read_text(encoding='utf8').splitlines())}
parts = ['electric', 'ac_final', 'dc', 'fluid']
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
            if part == 'electric' and not d['path'].startswith('acdc_grid/'):
                continue
            if 'error' not in d and (d.get('tol') != TOL or d.get('max_iter') != MAX_ITER):
                raise ValueError('Unexpected solver parameters ' + d['path'])
            if d['path'] not in baseline:
                raise ValueError(d['path'])
            d['batch'] = part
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
    over = float(old['dx']) > 1e-8  # original 3,399 cases, historical comparison only
    old_flags = old['flags']
    row = dict(path=path, old_flags=old_flags, old_dx=old['dx'], old_over=over,
               old_J=old['J'], old_it=old['it'], old_seconds=old['seconds'])
    row['old_flags_no_quota'] = ','.join(k for k in old_flags.split(',') if k!='pseudo')
    first = initial.get(path,{})
    prior = earlier[path]
    row.update(was_regression=prior['ok'] and not first['ok'],
               upstream_changed=first['before']!=prior['before'] or first['oldJ']!=prior['oldJ'],
               removed_changed=set(first['removed'])!=set(prior['removed']),
               prior_it=prior['it'],prior_pred=prior['pred'],prior_eq=prior['eq'])
    row.update(first_reason=first.get('reason'), first_pred=first.get('pred'),
               first_it=first.get('it'), first_eq=first.get('eq'))
    flags, detail = [], []
    strict = False
    if not d or 'error' in d:
        row['reason'] = 'pending' if not d else d['error']
        flags.append('pending' if not d else 'error')
    else:
        row.update({k: v for k,v in d.items() if k not in ('max_error','removed','attempts')})
        attempts=d['attempts']
        if sum(a['it'] for a in attempts)!=d['it'] or d['it']>MAX_ITER or any(
                not 0<=a['it']<=a['max_iter']<=MAX_ITER-sum(v['it'] for v in attempts[:i])
                or not 0<a['work_tol']<=TOL for i,a in enumerate(attempts)):
            raise ValueError(path)
        row.update(attempt_count=len(attempts),seed_reason=attempts[0]['reason'],
                   seed_it=attempts[0]['it'],seed_pred=attempts[0]['pred'],
                   seed_last=attempts[0]['last'],seed_eq=attempts[0]['eq'],
                   final_it=attempts[-1]['it'],removed_delta=len(set(d['removed'])^set(first['removed'])))
        row.update(seed_J=attempts[0]['J'],seed_dx=attempts[0]['before'],
                   seed_peak=attempts[0]['peak'],transferred=attempts[0].get('transferred',0))
        row['last_step_ratio']=abs(d['pred'])/TOL
        row['balance_ratio']=abs(d['eq'])/TOL
        row['previous_step_ratio']=None if first['pred'] is None else abs(first['pred'])/TOL
        row['previous_budget_shortfall']=max(0, first['it']-attempts[-1]['max_iter'])
        row.update(d['max_error'])
        row['reported_total'] = d['total']
        row['total'] = max(d['total'], d['it'])
        finite = d['finite'] and all(math.isfinite(d[k]) for k in ('J','dx','seconds','pred','eq'))
        strict = (d['reason']=='strict' and d['ok'] and finite and d['obs'] and not d['numeric']
                  and d['certificate_tol']==TOL and d['last'] is not None and abs(d['last'])<=TOL
                  and not d['deficiency'] and d['it']<=MAX_ITER and max(abs(d['pred']), abs(d['eq']), abs(d['dx']))<=TOL)
        if not strict:
            flags.append('NC')
            detail.append(d['reason'])
            if d['last'] is not None and d['last']>TOL:
                detail.append('actual update > tol')
            if d.get('peak_state'):
                detail.append(d['peak_state'])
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
            if d['pred']>TOL:
                detail.append('undamped step > tol')
            if d['eq']>TOL:
                detail.append('balance residual > tol')
    row.update(strict=strict, flags=','.join(flags), detail=' | '.join(detail),
               passed=strict and not flags)
    row['regression'] = first.get('ok') is True and not strict
    row['recovered'] = first.get('ok') is False and strict
    if 'attempts' in d:
        if row['regression']:
            row['outcome']='新增未收敛'
        elif row['recovered']:
            row['outcome']='恢复收敛'
        else:
            row['outcome']='持续收敛' if strict else '仍未收敛'
        row['step_trace']=' / '.join(
            f"{a['it']}步，复算 {a['pred']:.6g}" if a['pred'] is not None
            else f"{a['it']}步，未取得有限复算值" for a in attempts)
        kind=d['peak_state'].split(':')[0]
        if strict:
            focus='已满足收敛判据，另查告警列' if flags else '通过本轮检查'
        elif d['reason']=='upstream failure':
            focus='终检前未收敛或不可观测，查预估计及分域错误'
        elif not math.isfinite(d['pred']):
            focus='终检无剩余步数' if d['reason']=='budget' else '查分解失败或边界循环，未取得有效修正量'
        elif kind.endswith('Pipe'):
            focus='核对峰值管段的压差、流向、本构导数和相邻平衡行'
        elif kind.endswith('Node'):
            focus='核对峰值节点的量测覆盖、边界和输运平衡'
        elif kind:
            focus='核对峰值状态的电气量测、潮流约束和弱可观测方向'
        else:
            focus='按峰值列号检查最终量测表和雅可比矩阵'
        row['review_focus']=focus
    row['within_total_budget']=row['total'] <= 300
    row['accepted_300']=row['passed'] and row['within_total_budget']
    rows.append(row)
cols=list(dict.fromkeys(k for row in rows for k in row))
for name, subset in [('audit',rows),('previous_flags',[r for r in rows if r['old_flags']]),
                     ('over_total_300',[r for r in rows if not r['within_total_budget']]),
                     ('remaining_300',[r for r in rows if not r['accepted_300']]),
                     ('previous_46',[r for r in rows if r['was_regression']]),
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
