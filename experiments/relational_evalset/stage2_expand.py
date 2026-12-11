import numpy as np, json, random
P='/mnt/project-files/figures/feature_check/pool/'
ids=[int(x) for x in open(P+'sample400.txt').read().split()]
ext=np.array([int(x) for x in open(P+'exterior_ids.txt').read().split()])
L=[l.split()[1] for l in open('/tmp/w/lab/s400_labels.txt')]
FN=['R1','R2','R3','R4','R5','L1']
E={m:np.load(P+f'{m}.npy') for m in ['dinov2','clipB32']}
C=json.load(open('/tmp/w/stage2_cands.json')); lab=json.load(open('/tmp/w/labels_all.json'))
rng=np.random.default_rng(8); C['tolabel2']={}
for fi,f in enumerate(FN):
    pos=[ids[k] for k in range(400) if L[k][fi]=='1' and ids[k] not in C['queries'][f]]
    add=sorted(rng.choice(pos,min(8,len(pos)),replace=False).tolist()); C['queries'][f]+=add
    new=set()
    for qi in add:
        c=set()
        for m,X in E.items():
            s=X[ext]@X[qi]; o=[int(i) for i in ext[np.argsort(-s)] if i!=qi][:8]; c|=set(o)
        C['cand'][f'{f}:{qi}']=sorted(c)
        new|={i for i in c if lab[f].get(str(i),'?')=='?' and i not in C['tolabel'][f]}
    l=sorted(new); random.Random(f+'2').shuffle(l); C['tolabel2'][f]=l
    print(f,'queries',len(C['queries'][f]),'new to label',len(l))
json.dump(C,open('/tmp/w/stage2_cands.json','w'))
