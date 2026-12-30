from baseline import *
import inspect
import run as runner
# Compare internal work tolerances with the same outer acceptance rule.
src=inspect.getsource(st.solve_terminal).replace('tol','work_tol').replace('hi, work_tol, budget','hi, tol, budget').replace('    x = x.copy()', '    work_tol = min(1e-8, tol)\n    x = x.copy()').replace('if correction <= work_tol and eq <= work_tol and last <= work_tol:', 'if correction <= tol and eq <= tol and last <= tol:')
exec(src,st.__dict__)
runner.TOL=1e-8
cert=st.certify_terminal
def wrapper(est, result, **kw):
    est.tol=1e-5
    return cert(est,result,**kw)
st.certify_terminal=wrapper
if __name__=='__main__':
 paths=(out/'lost.txt').read_text().splitlines()+(out/'gain.txt').read_text().splitlines()
 with cf.ProcessPoolExecutor(8) as pool,open(out/'pilot.jsonl','x') as f:
    for fut in cf.as_completed([pool.submit(run,(p,records[p]['n'])) for p in paths]):
        print(json.dumps(fut.result(),default=float),file=f,flush=True)
