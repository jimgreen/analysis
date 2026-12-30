from run import *
import secore.se_strict as st
import csv
records={r['path']:r for r in map(json.loads,open(out.parent/'strict_v3'/'final.jsonl'))}
old={r['path']:r for r in map(json.loads,open(out.parent/'strict_v2'/'final.jsonl'))}
if __name__=='__main__':
 for name, select in [('lost',lambda p:old[p]['ok'] and not records[p]['ok']),('gain',lambda p:records[p]['ok'] and not old[p]['ok']),('nc',lambda p:not records[p]['ok'])]:
    (out/(name+'.txt')).write_text(''.join(p+'\n' for p in records if select(p)))
