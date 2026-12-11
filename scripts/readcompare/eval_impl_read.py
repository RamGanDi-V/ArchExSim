import sys, numpy as np, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; from impl import *; from readcmp import z_in_set
d=load_set('F1'); im=images_of(d)
def report(name,R,dims):
    Z=z_in_set(R,im); cos=lambda a,b: float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
    out={}
    for lab,sf in [('vec cos',lambda q,c: cos(Z[q][dims],Z[c][dims])),('vec -L2',lambda q,c: -float(np.linalg.norm(Z[q][dims]-Z[c][dims])))]:
        out[lab]={k:concord(sf,attr=a) for k,a in [('all3',None),('base',0),('upper',1),('overhang',2)]}
        print(f'{name:10s} {lab:8s}', {k:(v['conc'],v['ci']) for k,v in out[lab].items()})
    return out
if __name__=='__main__':
    res={}
    for name in ['clipL','siglip2']:
        Z=np.load(f'{WORK}/{name}.npz'); I=dict(zip(list(Z['ids']),Z['I'])); T=Z['F1_T']
        R={i:np.array([ (T@I[i])[2+2*k]-(T@I[i])[3+2*k] for k in range(5)]) for i in im}
        res[name]=report(name,R,list(range(5)))
    json.dump(res,open(WORK+'/res_impl_read_clip.json','w'),indent=1)
