import sys, numpy as np, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; from impl import *; from readcmp import z_in_set
d=load_set('F1'); im=images_of(d)
X=np.load(f'{FC}/pool/dinov2.npy')
rows=[json.loads(l) for l in open(WORK+'/qwen_yes.jsonl')]
S={r['img']:np.array(r['s']) for r in rows if r['f']=='F1'}
Z=z_in_set({i:S[i][0:6] for i in im},im)
cos=lambda a,b: float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
dv=lambda q,c: float(X[q]@X[c]); qv=lambda q,c: cos(Z[q],Z[c])
# put both on comparable scales: rank-normalise within all positive pairs
P=[(q,c) for q in POS for c in POS if q!=c]
def rk(f):
    v=np.array([f(q,c) for q,c in P]); r=v.argsort().argsort()/len(v); return dict(zip(P,r))
Rd,Rq=rk(dv),rk(qv)
for w in [0,0.25,0.5,0.75,1]:
    r={k:concord(lambda q,c: (1-w)*Rd[(q,c)]+w*Rq[(q,c)],attr=a) for k,a in [('all3',None),('base',0),('upper',1),('overhang',2)]}
    print('w_qwen',w,{k:(v['conc'],v['ci']) for k,v in r.items()})
