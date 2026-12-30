"""Replay only the benchmark sampling, never supply labels to the estimator."""
from check import base,out,sys,json
sys.path.insert(0,str(base))
import _core as core
import _extreme_scenarios as ext
from unittest.mock import patch

def replay(folder):
    nodes,loads,slacks={},{},set()
    for line in (folder/'model.e').open(encoding='utf-8-sig'):
        if line.startswith('<'):
            tag=line.strip()[1:-1]
        elif line.startswith('@'):
            keys=line.split()[1:]
        elif line.startswith('#') and tag in ('ACNode','DCNode','ACGenerator','DCGenerator','ACLoad','DCLoad'):
            row=dict(zip(keys,line.split()[1:]))
            if tag.endswith('Node'):
                nodes[tag[:2],row['idx']]=row['name']
            elif tag.endswith('Load'):
                loads[tag,row['name']]=nodes[tag[:2],row['node']]
            elif row['control_type'].upper()=='V':
                slacks.add((tag[:2]+'Node',nodes[tag[:2],row['node']]))
    entries=[]
    for line in (folder/'model.meas_1').open(encoding='utf8'):
        if not line.startswith('#'): continue
        _,idx,name,dt,dev,mt,w,valid,val=line.split()
        if dt.endswith('Node'): group='node'
        elif dt.endswith(('Generator','Source')): group='source'
        elif dt.endswith('Converter'): group='converter'
        elif dt.endswith('Load'): group='load'
        elif mt.endswith('_TO'): group='branch_to'
        else: group='branch_from'
        crit=group in ('source','converter') or (dt,dev) in slacks or dt.endswith(('Compressor','Pump','PressureReducer'))
        entries.append(core.MeasEntry(name,dt,dev,mt,float(val),1.,float(w),group,loads.get((dt,dev),dev),crit))
    standard=folder.parent.name!='scenarios'
    def verify(path,rows):
        if int(path.name[-1]) < (5 if standard else 4): return
        with path.open(encoding='utf8') as f:
            actual=[l.split() for l in f if l.startswith('#')]
        if len(actual)!=len(rows): raise ValueError((path.name,len(actual),len(rows)))
        for a,b in zip(actual,rows):
            if a[2]!=b[1] or int(a[7])!=b[6] or (standard and abs(float(a[6])-b[5])>1e-6):
                raise ValueError((path.name,a[1:3],b[:2]))
    with patch.object(core,'_write_meas_e',verify), patch.object(ext,'_write_meas_e',verify):
        if standard:
            r=core.generate_six_meas_configs(folder,folder.name,entries)
        else:
            r=ext.generate_four_diff_meas_configs(folder,folder.parents[1].name+'::'+folder.name,entries)
    return {str(i):[x['idx'] for x in r[f'bad_data_{i}']] for i in ([5,6] if standard else [4])}

if __name__=='__main__':
    with (out/'labels.jsonl').open('w') as f:
        for m in sorted(base.rglob('model.meas_1')):
            try: data=replay(m.parent)
            except Exception as exc: data={'error':repr(exc)}
            print(json.dumps(dict(folder=m.parent.relative_to(base).as_posix(),**data)),file=f,flush=True)
