import sys, numpy as np, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; from readcmp import *
res={}
for name in sys.argv[1:]:
    Z=np.load(f'{WORK}/{name}.npz'); ids=list(Z['ids']); I=dict(zip(ids,Z['I']))
    for f in ['F1','F2']:
        d=load_set(f); im=images_of(d); T=Z[f+'_T']   # rows: crit, neutral, pos1,neg1,...
        R={}
        for i in im:
            s=T@I[i]
            subs=[s[2+2*k]-s[3+2*k] for k in range(5)]
            R[i]=np.array([s[0]-s[1]]+subs)
        r=variants(d,R,im,0,list(range(1,6)))
        r['image cos (no condition)']=evaluate(d, lambda q,c: float(I[q]@I[c]))
        show(f'{name} {f}',r); res[f'{name}|{f}']=r
json.dump(res,open(WORK+'/res_'+'_'.join(sys.argv[1:])+'.json','w'),indent=1)
