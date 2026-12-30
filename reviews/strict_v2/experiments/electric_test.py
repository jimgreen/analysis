from diag import *
from run import run
import concurrent.futures as cf, json
version=sys.argv[1]
src=Path(st.__file__).read_text('utf-8-sig').replace('k <= 16','k <= 45').replace('restart=15','restart=32').replace('tol, first, nonlinear=True, newton=True','tol, first, nonlinear=True, newton=True, curved=True')
exec(compile(src,'study', 'exec'),st.__dict__)
if __name__=='__main__':
    jobs=[(r['path'],r['n']) for r in map(json.loads,open('electric.jsonl')) if not r['ok'] and r['n']<700][-24:]
    with cf.ProcessPoolExecutor(6) as pool,open(out/(version+'.jsonl'),'w') as f:
        for fut in cf.as_completed([pool.submit(run,j) for j in jobs]):
            print(json.dumps(fut.result(),default=float),file=f,flush=True)
