from diag import *
from run import run
import concurrent.futures as cf, json
original=st.solve_terminal
def trial(*args,**kw):
    kw.update(newton=True,curved=True)
    return original(*args,**kw)
st.solve_terminal=trial
if __name__=="__main__":
    groups=collections.defaultdict(list)
    for r in sorted(a,key=lambda r:int(r['states'])):
        typ=r['path'].split('/')[0]
        if 'grid' in typ or int(r['states'])>1600:continue
        groups[typ,r['strict']].append((r['path'],int(r['n'])))
    jobs=[j for (key,s),g in groups.items() for j in g[::max(1,len(g)//(6 if s=='False' else 2))][:(6 if s=='False' else 2)]]
    with cf.ProcessPoolExecutor(6) as pool,open(out/'trial.jsonl','w') as f:
        for fut in cf.as_completed([pool.submit(run,j) for j in jobs]):
            print(json.dumps(fut.result(),default=float),file=f,flush=True)
