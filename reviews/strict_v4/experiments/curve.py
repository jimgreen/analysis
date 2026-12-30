from baseline import *
import inspect, collections
# Try an adaptive tangent correction against the nonlinear Taylor remainder.
src=inspect.getsource(st.solve_terminal)
src=src.replace('if curved and correction > tol and j < 6:', 'if curved and correction > tol and j < 8:').replace('adjustment = reuse[0](error)', '''try:
                        adjustment, _ = _step(jacobian(trial).tocsr(),error,weight,hard,trial,lo,hi,damping)
                    except (ArithmeticError, RuntimeError):
                        break''').replace('0.5 * np.max(abs(trial - x))','1.2 * np.max(abs(trial - x))')
src=src.replace('if (correction > 100 and retract is None) or damping:', 'if correction > 100 or damping:').replace('if j >= 4:', 'if j >= 2:')
exec(src,st.__dict__)
import original
original.MAX_ITER=100
if __name__=='__main__':
 groups=collections.defaultdict(list)
 for p,r in records.items():
    if not r['ok'] and not old[p]['ok'] and r['states']<500 and 'grid/' not in p:
        groups[p.split('/')[0]].append((p,r['n']))
 jobs=[j for g in groups.values() for j in g[::max(1,len(g)//5)][:5]]
 original.MAX_ITER=100
 with cf.ProcessPoolExecutor(2) as pool, open(out/'curve.jsonl','x') as f:
    for fut in cf.as_completed([pool.submit(original.run,j) for j in jobs]):
        print(json.dumps(fut.result(),default=float),file=f,flush=True)

