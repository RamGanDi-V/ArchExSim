"""Among buildings that all HAVE F1: does a method rank the ones whose implementation is closer higher?"""
import numpy as np
import os
A={}
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'f1_impl_labels.txt')):
    if l.startswith('#') or not l.strip(): continue
    i,*a=l.split()
    if '?' not in a: A[int(i)]=a
POS=sorted(A)
def agree(a,b): return sum(x==y for x,y in zip(A[a],A[b]))
def concord(simfn, B=5000, seed=0, attr=None):
    per=[]
    for q in POS:
        c=[i for i in POS if i!=q]
        g=np.array([agree(q,i) if attr is None else float(A[q][attr]==A[i][attr]) for i in c])
        s=np.array([simfn(q,i) for i in c])
        num=den=0
        for x in range(len(c)):
            m=g[x]>g; den+=m.sum(); num+=((s[x]>s[m]).sum()+0.5*(s[x]==s[m]).sum())
        if den: per.append(num/den)
    a=np.array(per); rng=np.random.default_rng(seed)
    bs=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(B)]
    return {'conc':round(float(a.mean()),3),'ci':[round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)],'n_q':len(a)}
