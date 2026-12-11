import numpy as np, json
P='/mnt/project-files/figures/feature_check/pool/'
ids=[int(x) for x in open(P+'sample400.txt').read().split()]
L=[l.split()[1] for l in open('/tmp/w/lab/s400_labels.txt')]
FN=['R1 offset volumes','R2 bilateral symmetry','R3 uniform window grid','R4 vertical proportion','R5 solid-void contrast','L1 arched openings']
E={m:np.load(P+f'{m}.npy')[ids] for m in ['sscd','dinov2','clipB32']}
rng=np.random.default_rng(0)
def auc(p,n):
    p=np.asarray(p)[:,None]; n=np.asarray(n)[None]; return float((p>n).mean()+0.5*(p==n).mean())
res={}
for f,name in enumerate(FN):
    lab=np.array([c[f] for c in L]); keep=np.where(lab!='?')[0]; y=(lab[keep]=='1')
    P_=keep[y]; r={'n_pos':int(y.sum()),'n_neg':int((~y).sum())}
    for m,X in E.items():
        S=X@X.T; a=[];p10=[]
        for q in P_:
            o=keep[keep!=q]; yo=lab[o]=='1'; s=S[q,o]; a.append(auc(s[yo],s[~yo])); p10.append(yo[np.argsort(-s)[:10]].mean())
        a=np.array(a); bs=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(2000)]
        r[m]={'auc':round(a.mean(),3),'ci':[round(np.percentile(bs,2.5),3),round(np.percentile(bs,97.5),3)],'P@10':round(float(np.mean(p10)),3),'prev':round(float(y.mean()),3)}
    res[name]=r; print(name,r)
json.dump(res,open('/tmp/w/stage1.json','w'),indent=1)
