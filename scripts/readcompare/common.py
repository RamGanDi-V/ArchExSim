import json, numpy as np, glob, os
FC=os.environ.get('RC_SETS','/mnt/project-files/figures/feature_check')  # set_F*.json + pool/*.npy
WORK=os.environ.get('RC_WORK','/tmp/rtc')        # outputs (jsonl, npz, results)
POOL=os.environ.get('RC_POOL','/tmp/pool/ext512') # untarred pool/exterior2563_512px.tar
FILES={int(os.path.basename(p)[:4]):p for p in glob.glob(POOL+'/*.jpg')}
def load_set(f):
    d=json.load(open(f'{FC}/set_{f}.json'))
    return d
def images_of(d):
    s=set(int(q) for q in d['queries'])
    for q in d['queries']: s|=set(d['cand'][str(q)])
    return sorted(s)
def auc(p,n):
    p=np.asarray(p,float)[:,None]; n=np.asarray(n,float)[None]
    return float((p>n).mean()+0.5*(p==n).mean())
def evaluate(d, simfn, B=5000, seed=0):
    """simfn(q,c)->float. per-query AUC among labeled candidates, mean + bootstrap CI over queries."""
    lab=d['labels']; per=[]
    for q in d['queries']:
        c=[i for i in d['cand'][str(q)] if lab.get(str(i)) in ('0','1') and i!=q]
        y=np.array([lab[str(i)]=='1' for i in c])
        if 0<y.sum()<len(y):
            s=np.array([simfn(q,i) for i in c]); per.append(auc(s[y],s[~y]))
    a=np.array(per); rng=np.random.default_rng(seed)
    bs=[a[rng.integers(0,len(a),len(a))].mean() for _ in range(B)]
    return {'auc':round(float(a.mean()),3),'ci':[round(float(np.percentile(bs,2.5)),3),round(float(np.percentile(bs,97.5)),3)],'n_q':len(a),'per_q':[round(x,3) for x in per]}
