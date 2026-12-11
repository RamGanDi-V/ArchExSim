"""Qwen3-VL-2B 'yes' logit per (image, question), with the image prefix encoded once and re-used."""
import sys, json, copy, time, torch, numpy as np
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
torch.set_num_threads(4)
RID='Qwen/Qwen3-VL-2B-Instruct'
model=AutoModelForImageTextToText.from_pretrained(RID, dtype=torch.float32).eval()
proc=AutoProcessor.from_pretrained(RID)
tok=proc.tokenizer
YES=[tok.convert_tokens_to_ids(t) for t in ['Yes','yes']]; NO=[tok.convert_tokens_to_ids(t) for t in ['No','no']]
SEP='@@Q@@'
def shrink(im, side=448):
    w,h=im.size; s=side/max(w,h); return im.resize((max(28,int(w*s)),max(28,int(h*s))))
def build(im, q):
    msgs=[{"role":"user","content":[{"type":"image"},{"type":"text","text":q+" Answer yes or no."}]}]
    text=proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return proc(text=[text], images=[im], return_tensors='pt')
def full(im,q):
    x=build(im,q)
    with torch.no_grad(): lg=model(**x).logits[0,-1]
    return lg
def score(lg):
    return float(torch.logsumexp(lg[YES],0)-torch.logsumexp(lg[NO],0))
def many(im, qs):
    """prefix = everything up to the end of the image tokens; suffix per question."""
    x=build(im, SEP)
    ids=x['input_ids'][0]
    sep_ids=tok(SEP, add_special_tokens=False)['input_ids']
    # locate SEP tokens
    L=len(ids); k=None
    for s in range(L-len(sep_ids)+1):
        if ids[s:s+len(sep_ids)].tolist()==sep_ids: k=s; break
    pre={kk:(v[:,:k] if (v.dim()==2 and v.shape[1]==L and kk!='image_grid_thw') else v) for kk,v in x.items()}
    with torch.no_grad(): o=model(**pre, use_cache=True)
    out=[]
    for q in qs:
        fx=build(im,q); full_ids=fx['input_ids'][0]
        assert full_ids[:k].tolist()==ids[:k].tolist()
        pos,_=model.model.get_rope_index(fx['input_ids'], mm_token_type_ids=fx['mm_token_type_ids'],
                                         image_grid_thw=fx['image_grid_thw'], attention_mask=fx['attention_mask'])
        n=len(full_ids)
        p4=torch.cat([torch.arange(k,n).view(1,1,-1), pos[:,:,k:]],0)
        cache=copy.deepcopy(o.past_key_values)
        with torch.no_grad():
            lg=model(input_ids=full_ids[None,k:], cache=cache, position_ids=p4,
                     attention_mask=torch.ones(1,n,dtype=torch.long)).logits[0,-1]
        out.append(score(lg))
    return out
_img=None
def build_text_ids(q):
    return build(_img,q)['input_ids'][0]
if __name__=='__main__':
    import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import FILES
    _img=shrink(Image.open(FILES[130]).convert('RGB'))
    qs=["Is there a building in this image?","Is the ground floor recessed?"]
    t=time.time(); a=[score(full(_img,q)) for q in qs]; t1=time.time()-t
    t=time.time(); b=many(_img,qs); t2=time.time()-t
    print(a,b,t1,t2)
