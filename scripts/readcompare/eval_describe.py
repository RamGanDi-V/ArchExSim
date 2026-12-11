import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sentence_transformers import SentenceTransformer
m=SentenceTransformer('Qwen/Qwen3-Embedding-0.6B', device='cpu')
res={}
for f in sys.argv[1:]:
    d=load_set(f); T={json.loads(l)['img']:json.loads(l)['text'] for l in open(f'{WORK}/describe_{f}.jsonl')}
    ids=[i for i in images_of(d) if i in T]
    E=dict(zip(ids, m.encode([T[i] for i in ids], normalize_embeddings=True, batch_size=16)))
    r=evaluate(d, lambda q,c: float(E[q]@E[c]) if q in E and c in E else 0.0)
    print(f, len(ids), r['auc'], r['ci']); res[f]=r
    if f=='F1':
        from impl import concord
        rr={k:concord(lambda q,c: float(E[q]@E[c]),attr=a) for k,a in [('all3',None),('base',0),('upper',1),('overhang',2)]}
        print(' impl', {k:(v['conc'],v['ci']) for k,v in rr.items()}); res['F1_impl']=rr
json.dump(res,open(f'{WORK}/res_describe_{"_".join(sys.argv[1:])}.json','w'),indent=1)
