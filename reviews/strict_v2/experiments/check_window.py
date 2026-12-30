import numpy as np, json, collections
b={x['path']:x for x in map(json.loads,open('../strict_se/final.jsonl'))}
samples=collections.defaultdict(list)
for x in map(json.loads,open('window.log')):
 a=np.array(x['vals'])
 if x['reason']!='restart':print(x['reason'],b[x['path']]['ok']); continue
 d,e,c=a.T
 dec=(c[-16]-c[-1])/max(1,c[-16])
 dr=np.median(d[-8:])/np.median(d[-16:-8])
 samples[b[x['path']]['ok']].append((dec,dr,d[-1],e[-1],d[0]))
for k,v in samples.items():
 print('old passed',k)
 for z in sorted(v):
    print(' '.join('%.1g'%a for a in z))
