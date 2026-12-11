import sys, json, os, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_yes as Q
from PIL import Image
from common import *; from qs import *
OUT=WORK+'/qwen_yes.jsonl'
done=set()
if os.path.exists(OUT):
    for l in open(OUT): r=json.loads(l); done.add((r['f'],r['img']))
def qlist(f):
    return [f"Does this building have the following feature: {CRIT[f]}?"]+[q for q,_,_ in SUB[f]]+[NEUTRAL_Q]
jobs=[]
for f in ['F1','F2']:
    d=load_set(f)
    jobs+=[(f,-1)]+[(f,i) for i in images_of(d)]
t0=time.time()
with open(OUT,'a') as fo:
    for n,(f,i) in enumerate(jobs):
        if (f,i) in done: continue
        im=Image.new('RGB',(448,448),(128,128,128)) if i<0 else Q.shrink(Image.open(FILES[i]).convert('RGB'))
        s=Q.many(im,qlist(f))
        fo.write(json.dumps({'f':f,'img':i,'s':s})+'\n'); fo.flush()
        if n%20==0: print(n,len(jobs),round(time.time()-t0),flush=True)
