from diag import *
for path in sys.argv[1:]:
 se,r=model(path)
 f,j,z,w,e,l,u=st._problem(se,r,True)
 x=r.x.copy();b=z-f(x);h=j(x).toarray()
 print(x,l,u,sep='\n')
 for i,row in enumerate(h):
    print(i,r.measurement_table.meas_type[i],w[i],round(b[i],7),[(k,round(float(v),7)) for k,v in enumerate(row) if v])
 print(np.linalg.svd(h*np.sqrt(w[:,None]),compute_uv=False))
