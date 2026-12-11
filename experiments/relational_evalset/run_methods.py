"""Score look-alike candidates with criterion-conditioned methods (PR 2 plugins). Usage: run_methods.py METHOD"""
import sys, json, os, time, torch, numpy as np
from PIL import Image
torch.set_num_threads(4)
from archexsim.poc.embedders import Dior
from archexsim.lab.methods import CropDino, MllmScore
CRIT={'R1':"how the building's volumes are offset, stacked or projecting relative to each other",
      'R2':"the left-right symmetry of the facade",
      'R3':"the repetition pattern of the windows across the facade",
      'R4':"the height-to-width proportion of the building",
      'R5':"the contrast between blank solid wall and large glazed areas",
      'L1':"the shape of the window and door heads (arched or straight)"}
D='/tmp/w/img/ext512'; F={int(f[:4]):f'{D}/{f}' for f in os.listdir(D)}
C=json.load(open('/tmp/w/stage2_cands.json'))
which=sys.argv[1]; feats=sys.argv[2].split(',') if len(sys.argv)>2 else list(CRIT)
out=f'/tmp/w/scores_{which}.json'; R=json.load(open(out)) if os.path.exists(out) else {}
if which=='dior': m=Dior(model_id='Qwen/Qwen3-VL-2B-Instruct',long_side=512,batch=4,name='dior-q3-2b')
elif which=='dior0': m=Dior(model_id='Qwen/Qwen3-VL-2B-Instruct',long_side=512,batch=4,name='dior-q3-2b-nocond')
elif which=='crop': m=CropDino()
elif which=='mllm': m=MllmScore()
for f in feats:
    for q in C['queries'][f][:int(os.environ.get('MAXQ','99'))]:
        key=f'{f}:{q}'
        if key in R: continue
        cands=C['cand'][key]; t=time.time()
        imgs={str(i):Image.open(F[i]).convert('RGB') for i in [q]+cands}
        if which=='mllm':
            for k in imgs: imgs[k]=imgs[k].resize((max(1,imgs[k].width*448//max(imgs[k].size)),max(1,imgs[k].height*448//max(imgs[k].size))))
        cid='all' if which=='dior0' else f
        m.set_inputs(imgs,{cid:('the whole building' if which=='dior0' else CRIT[f])})
        m.prepare({(str(i),cid) for i in [q]+cands})
        R[key]={str(i):m.sim(str(q),str(i),cid) for i in cands}
        if hasattr(m,'boxes'): R[key+':boxes']={k[0]:v for k,v in m.boxes.items() if k[0] in imgs}
        json.dump(R,open(out,'w')); print(which,key,len(cands),round(time.time()-t),'s',flush=True)
print('done',which)
