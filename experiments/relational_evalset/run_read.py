"""Read-then-compare (PR 4 ReadYesQwen, Qwen3-VL-2B yes/no logit, grey-image calibrated) on the relational set."""
import sys, json, os, time, torch
sys.path.insert(0,'/home/user/rfscripts'); torch.set_num_threads(4)
from PIL import Image
from readthen_pr4 import ReadYesQwen
FEAT={'R1':"two or more box-like volumes that are visibly offset, staggered or projecting relative to each other",
 'R2':"a main facade that is mirror-symmetric about a central vertical axis",
 'R3':"same-size windows repeated in a regular grid of rows and columns across the facade",
 'R4':"a main building mass that is clearly taller than it is wide",
 'R5':"a large windowless wall area directly next to a large glazed area on the same facade",
 'L1':"arched (round or pointed) windows, doors or arcades"}
D='/tmp/w/img/ext512'; F={int(f[:4]):f'{D}/{f}' for f in os.listdir(D)}
C=json.load(open('/tmp/w/stage2_cands.json'))
out='/tmp/w/read_p.json'; P=json.load(open(out)) if os.path.exists(out) else {}
m=ReadYesQwen(); t0=time.time()
for f,c in FEAT.items():
    ims=sorted({i for q in C['queries'][f] for i in [q]+C['cand'][f'{f}:{q}']})
    for n,i in enumerate(ims):
        k=f'{f}:{i}'
        if k in P: continue
        m.set_inputs({str(i):Image.open(F[i]).convert('RGB')},{f:c}); m.prepare({(str(i),f)})
        P[k]=m.p[(str(i),c)]
        if n%25==0: json.dump(P,open(out,'w')); print(f,n,len(ims),round(time.time()-t0),flush=True)
    json.dump(P,open(out,'w'))
R={}
for f in FEAT:
    for q in C['queries'][f]:
        R[f'{f}:{q}']={str(i):min(P[f'{f}:{q}'],P[f'{f}:{i}']) for i in C['cand'][f'{f}:{q}']}
json.dump(R,open('/tmp/w/scores_read.json','w')); print('done')
