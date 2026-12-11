"""(c) local teacher-ask: Qwen3-VL-2B describes only the element the criterion points at; text embedded later."""
import sys, json, os, time, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from common import *
torch.set_num_threads(4)
RID='Qwen/Qwen3-VL-2B-Instruct'
model=AutoModelForImageTextToText.from_pretrained(RID, dtype=torch.float32).eval(); proc=AutoProcessor.from_pretrained(RID)
PROMPT=("Look only at {locate} of the building in this photo. In one or two short sentences, describe {aspect}: "
        "concrete visual facts only (what projects or sits on what, what the lower part is made of, how big the step is). "
        "Do not describe anything else.")
F=sys.argv[1]; d=load_set(F); OUT=f'{WORK}/describe_{F}.jsonl'
done={json.loads(l)['img'] for l in open(OUT)} if os.path.exists(OUT) else set()
def shrink(im, side=448):
    w,h=im.size; s=side/max(w,h); return im.resize((max(28,int(w*s)),max(28,int(h*s))))
t0=time.time()
with open(OUT,'a') as fo:
    for n,i in enumerate(images_of(d)):
        if i in done: continue
        msgs=[{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT.format(locate=d['locate'],aspect=d['aspect'])}]}]
        text=proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x=proc(text=[text], images=[shrink(Image.open(FILES[i]).convert('RGB'))], return_tensors='pt')
        with torch.no_grad(): o=model.generate(**x, max_new_tokens=48, do_sample=False)
        t=proc.batch_decode(o[:,x['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
        fo.write(json.dumps({'img':i,'text':t})+'\n'); fo.flush()
        if n%10==0: print(n, round(time.time()-t0), t[:100], flush=True)
