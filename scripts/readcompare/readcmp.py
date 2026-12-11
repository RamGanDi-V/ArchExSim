"""Turn per-image readouts into pair scores; all variants share this."""
import numpy as np
from common import evaluate
def z_in_set(R, ids):
    X=np.array([R[i] for i in ids],float); mu=X.mean(0); sd=X.std(0)+1e-9
    return {i:(np.asarray(R[i],float)-mu)/sd for i in ids}
def variants(d, R, ids, scalar_idx=0, vec_idx=None, cand_z=False):
    """R: img -> readout vector. scalar_idx: which dim is the 'whole criterion' presence. vec_idx: dims for the vector."""
    Z=z_in_set(R, ids)  # standardise over all images of this feature set (removes per-question yes-bias)
    out={}
    s=lambda i: Z[i][scalar_idx]
    out['presence(c) only']=evaluate(d, lambda q,c: s(c))
    out['-|r(q)-r(c)|']=evaluate(d, lambda q,c: -abs(s(q)-s(c)))
    out['min(r(q),r(c))']=evaluate(d, lambda q,c: min(s(q),s(c)))
    if vec_idx:
        v=lambda i: Z[i][vec_idx]
        cos=lambda a,b: float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
        out['vec cos']=evaluate(d, lambda q,c: cos(v(q),v(c)))
        out['vec -L2']=evaluate(d, lambda q,c: -float(np.linalg.norm(v(q)-v(c))))
        out['mean sub presence(c)']=evaluate(d, lambda q,c: float(v(c).mean()))
    return out
def show(name,res):
    for k,r in res.items(): print(f'{name:28s} {k:24s} {r["auc"]:.3f} [{r["ci"][0]:.2f}, {r["ci"][1]:.2f}]')
