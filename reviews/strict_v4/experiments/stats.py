import numpy as np,json
for x in map(json.loads,open('shape.log')):
 r=x['attempts'][0]
 if len(x['samples'])<1:continue
 a=x['samples'][0]; off=r['it']-sum(map(len,x['samples'][:1]))
 if not a:continue
 cutoff=min(len(a),55)
 d,c,e=np.array(a[:cutoff]).T
 if len(x['attempts'])==1 and r['it']<=135:continue
 print(int(len(x['attempts'])==1), x['path'].split('/')[1][:12],r['it'],[len(s) for s in x['samples']], '%.1g %.1g %.1g %.1g'%(d[0],d[-1],np.median(d[-6:])/max(1e-30,np.median(d[:6])),(c[-min(12,len(a))]-c[-1])/max(c[0],1)))
