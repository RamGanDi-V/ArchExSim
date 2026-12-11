import sys, numpy as np, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; from impl import *; from qs import CRIT
from collections import Counter
print('n pos',len(POS), 'attr dist', [Counter(A[i][k] for i in POS) for k in range(3)])
res={}
E={m:np.load(f'{FC}/pool/{m}.npy') for m in ['sscd','dinov2','clipB32']}
for m,X in E.items():
    res[m]={k:concord(lambda q,c: float(X[q]@X[c]),attr=a) for k,a in [('all3',None),('base',0),('upper',1),('overhang',2)]}
for name in ['clipL','siglip2']:
    Z=np.load(f'{WORK}/{name}.npz'); I=dict(zip(list(Z['ids']),Z['I']))
    res[name]={k:concord(lambda q,c: float(I[q]@I[c]),attr=a) for k,a in [('all3',None),('base',0),('upper',1),('overhang',2)]}
for m,r in res.items(): print(m, {k:(v['conc'],v['ci']) for k,v in r.items()})
json.dump(res,open(WORK+'/res_impl_emb.json','w'),indent=1)
