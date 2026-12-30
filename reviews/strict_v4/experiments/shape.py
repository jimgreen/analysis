from baseline import *
import collections
original=st.solve_terminal
samples=[]
def watch(*args,**kw):
    path=[]
    samples.append(path)
    def trace(frame,event,arg):
        if frame.f_code.co_name!='solve_terminal':return None
        if event=='line' and frame.f_lineno==line:
            s=frame.f_locals
            path.append((float(s['correction']),float(s['cost']),float(s['eq'])))
        return trace
    sys.settrace(trace)
    try:return original(*args,**kw)
    finally:sys.settrace(None)
line=next(i for i,s in enumerate(open(st.__file__,encoding='utf-8-sig'),1) if 'if monitor_progress:' in s)
st.solve_terminal=watch
def probe(path):
    samples.clear()
    x=run((path,records[path]['n']))
    return dict(path=path,samples=samples,attempts=x['attempts'])
if __name__=='__main__':
 jobs=[x['path'] for x in map(json.loads,open('fluid.jsonl')) if (x['ok'] and x['it']>95 and len(x['attempts'])==1) or (not x['ok'] and records[x['path']]['ok'])]
 with cf.ProcessPoolExecutor(4) as pool,open(out/'shape.log','w') as f:
    for fut in cf.as_completed([pool.submit(probe,p) for p in jobs]):
        print(json.dumps(fut.result(),default=float),file=f,flush=True)
