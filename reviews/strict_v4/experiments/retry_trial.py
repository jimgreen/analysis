from baseline import *
import original
import inspect
original.MAX_ITER=100
src=inspect.getsource(st.certify_terminal)
src=src.replace('curved=curved or retract is not None, retract=retract,','curved=True, retract=retract, newton=True,')
exec(src,st.__dict__)
if __name__=='__main__':
 a=list(map(json.loads,open('fluid.jsonl')))
 jobs=[(x['path'],x['n']) for x in a if len(x['attempts'])==2 and (x['ok'] or records[x['path']]['ok'])]
 with cf.ProcessPoolExecutor(4) as pool,open(out/'retry_trial.jsonl','x') as f:
    for fut in cf.as_completed([pool.submit(original.run,j) for j in jobs]):
        print(json.dumps(fut.result(),default=float),file=f,flush=True)
