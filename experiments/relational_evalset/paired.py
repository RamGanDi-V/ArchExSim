import json, numpy as np, sys
exec(open('/home/user/rfscripts/stage2_eval.py').read().split('rng=np.random')[0])
rng=np.random.default_rng(1); out={}
pairs=[('mllm','read'),('read','dinov2'),('read','dior'),('dior','dior0'),('dior','dinov2'),('dior','clipB32')]+[(a,b) for a in ['crop','mllm'] for b in ['dinov2','dior0']]
for f in FN:
    out[f]={}
    for a,b in pairs:
        if a not in S or b not in S: continue
        d=[]
        for q in C['queries'][f]:
            c=[i for i in C['cand'][f'{f}:{q}'] if lab[f].get(i,'?') in '01']; y=np.array([lab[f][i]=='1' for i in c])
            if y.all() or (~y).all(): continue
            sa=[S[a](f,q,i) for i in c]; sb=[S[b](f,q,i) for i in c]
            if None in sa or None in sb: continue
            sa=np.array(sa); sb=np.array(sb); d.append(auc(sa[y],sa[~y])-auc(sb[y],sb[~y]))
        if not d: continue
        d=np.array(d); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(5000)]
        out[f][f'{a}-{b}']={'diff':round(float(d.mean()),3),'ci':[round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)],'nq':len(d)}
    print(f,out[f])
json.dump(out,open('/tmp/w/paired.json','w'),indent=1)
