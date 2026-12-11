import numpy as np, json, os, sys
P='/mnt/project-files/figures/feature_check/pool/'
ids=[int(x) for x in open(P+'sample400.txt').read().split()]
L=[l.split()[1] for l in open('/tmp/w/lab/s400_labels.txt')]
FN=['R1','R2','R3','R4','R5','L1']
C=json.load(open('/tmp/w/stage2_cands.json'))
lab={}
for fi,f in enumerate(FN):
    d={ids[k]:L[k][fi] for k in range(400)}
    s=dict(l.split() for l in open(f'/tmp/w/lab/s2_{f}.txt'))
    for k,i in enumerate(C['tolabel'][f]): d[i]=s[str(k)]
    s3=dict(l.split() for l in open(f'/tmp/w/lab/s3_{f}.txt'))
    for k,i in enumerate(C['tolabel2'][f]): d[i]=s3[str(k)]
    lab[f]=d
json.dump({f:{str(k):v for k,v in d.items()} for f,d in lab.items()},open('/tmp/w/labels_all.json','w'))
E={m:np.load(P+f'{m}.npy') for m in ['sscd','dinov2','clipB32']}
S={}
for m in E: S[m]=lambda f,q,c,X=E[m]: float(X[c]@X[q])
for w in ['dior','dior0','crop','mllm','read']:
    p=f'/tmp/w/scores_{w}.json'
    if os.path.exists(p):
        R=json.load(open(p)); S[w]=(lambda f,q,c,R=R: R.get(f'{f}:{q}',{}).get(str(c)))
def auc(p,n):
    p=np.asarray(p)[:,None]; n=np.asarray(n)[None]; return float((p>n).mean()+0.5*(p==n).mean())
rng=np.random.default_rng(0); res={}
for f in FN:
    r={}; nq=0; tot=0; pos=0
    for m,fn in S.items():
        a=[]
        for q in C['queries'][f]:
            c=[i for i in C['cand'][f'{f}:{q}'] if lab[f].get(i,'?') in '01']
            y=np.array([lab[f][i]=='1' for i in c])
            if m=='sscd': tot+=len(c); pos+=int(y.sum())
            s=[fn(f,q,i) for i in c]
            if any(v is None for v in s) or y.all() or (~y).all(): continue
            s=np.array(s); a.append(auc(s[y],s[~y]))
        if not a: continue
        a=np.array(a); bs=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(3000)]
        r[m]={'auc':round(float(a.mean()),3),'ci':[round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)],'nq':len(a)}
    r['labelled_cands']=tot; r['share_rate']=round(pos/max(tot,1),3)
    res[f]=r; print(f, 'share',r['share_rate'],'n',tot, {m:(v['auc'],v['ci'],v['nq']) for m,v in r.items() if isinstance(v,dict)})
json.dump(res,open('/tmp/w/stage2_result.json','w'),indent=1)
