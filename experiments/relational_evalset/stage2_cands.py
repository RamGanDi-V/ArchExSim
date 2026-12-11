import numpy as np, json, random
P='/mnt/project-files/figures/feature_check/pool/'
ids=[int(x) for x in open(P+'sample400.txt').read().split()]
ext=[int(x) for x in open(P+'exterior_ids.txt').read().split()]
L=[l.split()[1] for l in open('/tmp/w/lab/s400_labels.txt')]
FN=['R1','R2','R3','R4','R5','L1']
E={m:np.load(P+f'{m}.npy') for m in ['dinov2','clipB32']}
rng=np.random.default_rng(7); out={'queries':{},'cand':{},'reuse':{}}
known={f:{ids[k]:L[k][fi] for k in range(400)} for fi,f in enumerate(FN)}
ext=np.array(ext); newlab={}
for fi,f in enumerate(FN):
    pos=[ids[k] for k in range(400) if L[k][fi]=='1']
    q=sorted(rng.choice(pos,min(8,len(pos)),replace=False).tolist()); out['queries'][f]=q
    for qi in q:
        c=set()
        for m,X in E.items():
            s=X[ext]@X[qi]; o=ext[np.argsort(-s)]; o=[i for i in o if i!=qi][:8]; c|=set(int(i) for i in o)
        out['cand'][f'{f}:{qi}']=sorted(c)
        for i in c:
            if i not in known[f] or known[f][i]=='?': newlab.setdefault(f,set()).add(i)
tolab={f:sorted(v) for f,v in newlab.items()}
for f in FN: print(f,'queries',len(out['queries'][f]),'cands',sum(len(out['cand'][k]) for k in out['cand'] if k.startswith(f+':')),'to label',len(tolab.get(f,[])))
# shuffle per feature for blind labelling, numbered
sheet={}
for f in FN:
    l=tolab.get(f,[]); random.Random(f).shuffle(l); sheet[f]=l
out['tolabel']=sheet
json.dump(out,open('/tmp/w/stage2_cands.json','w'))
