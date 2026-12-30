from run import *
from secore import se_strict
code=Path(se_strict.__file__).read_text('utf-8-sig').replace('first, nonlinear=multi','first, nonlinear=True')
exec(compile(code,'thermal_retraction_trial','exec'),se_strict.__dict__)
if __name__=='__main__':
    lookup={x['path']:x['n'] for x in map(json.loads,open(out/'electric.jsonl')) if x['n']<=3000 and not x['ok']}
    lookup=dict(list(lookup.items())[-20:])
    with cf.ProcessPoolExecutor(5) as pool, open(out/'electrial.jsonl','w') as fp:
        for r in pool.map(run,lookup.items()):
            print(json.dumps(r,default=float),file=fp,flush=True)


