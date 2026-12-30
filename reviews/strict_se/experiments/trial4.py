from run import *
from secore import se_strict
code=Path(se_strict.__file__).read_text('utf-8-sig').replace('correction < 1e-3','correction < 1e-7')
exec(compile(code,'thermal_retraction_trial','exec'),se_strict.__dict__)
if __name__=='__main__':
    lookup={x['path']:x['n'] for x in map(json.loads,open(out/'thermtest.jsonl'))}
    with cf.ProcessPoolExecutor(2) as pool, open(out/'therm4.jsonl','w') as fp:
        for r in pool.map(run,lookup.items()):
            print(json.dumps(r,default=float),file=fp,flush=True)


