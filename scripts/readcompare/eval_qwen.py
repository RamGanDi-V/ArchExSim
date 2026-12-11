import sys, numpy as np, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; from readcmp import *
rows=[json.loads(l) for l in open(WORK+'/qwen_yes.jsonl')]
S={(r['f'],r['img']):np.array(r['s']) for r in rows}
res={}
for f in sys.argv[1:] or ['F1','F2']:
    d=load_set(f); im=[i for i in images_of(d) if (f,i) in S]
    gray=S[(f,-1)]
    # labelled-image reader quality (pooled, no queries): presence AUC over all labelled images of the set
    lab=d['labels']; y=np.array([lab[str(i)]=='1' for i in im])
    raw={i:S[(f,i)] for i in im}
    print(f, 'n img',len(im),'yes-rate crit (logit>0)',round(float(np.mean([raw[i][0]>0 for i in im])),2),
          'gray logits',np.round(gray,1).tolist())
    for k,nm in enumerate(['crit']+[f'sub{j}' for j in range(1,6)]+['neutral']):
        s=np.array([raw[i][k] for i in im]); print(f'  pooled reader AUC {nm}: {auc(s[y],s[~y]):.3f}')
    cal={
      'raw':raw,
      'minus gray (contextual calib.)':{i:raw[i]-gray for i in im},
      'minus neutral-q (per-image bias)':{i:np.concatenate([raw[i][:6]-raw[i][6],[0]]) for i in im},
    }
    for cn,R in cal.items():
        r=variants(d,R,im,0,list(range(1,6))); show(f'qwen {f} {cn[:22]}',r); res[f'{f}|{cn}']=r
    # combined: criterion + mean of sub-questions
    R={i:np.array([raw[i][0]+raw[i][1:6].mean()]) for i in im}
    r=variants(d,R,im,0); show(f'qwen {f} crit+meansub',r); res[f'{f}|crit+meansub']=r
json.dump(res,open(WORK+'/res_qwen.json','w'),indent=1)
