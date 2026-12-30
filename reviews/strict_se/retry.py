"""Replay every case affected by the augmented-solve fallback."""
from run import *
def read(key):
    file = out/(key+'.jsonl')
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text(encoding='utf8').splitlines() if line.endswith('}')]
if __name__ == '__main__':
    done = {r['path'] for r in read('repeat')}
    with cf.ProcessPoolExecutor(2) as pool, (out/'repeat.jsonl').open('a', encoding='utf8') as fp:
        while True:
            records = [r for key in ['electric','hydraulic','thermal'] for r in read(key)]
            pending = [(r['path'],r['n']) for r in records if 'singular' in r.get('reason','') and r['path'] not in done]
            for future in cf.as_completed([pool.submit(run, j) for j in pending]):
                r=future.result()
                done.add(r['path'])
                print(json.dumps(r,default=float),file=fp,flush=True)
            if len(records)==4000:
                break
            time.sleep(90)
