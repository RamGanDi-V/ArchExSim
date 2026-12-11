import sys, torch, numpy as np, json, open_clip
from PIL import Image
from common import *; from qs import *
torch.set_num_threads(4)
imgs=sorted(set(images_of(load_set('F1')))|set(images_of(load_set('F2'))))
out={}
def run(name, enc_img, enc_txt):
    I=[]
    for k in range(0,len(imgs),16):
        I.append(enc_img([Image.open(FILES[i]).convert('RGB') for i in imgs[k:k+16]]))
    I=np.concatenate(I)
    txt={}
    for f in ['F1','F2']:
        caps=[CRIT[f],'a photo of a building']+[c for _,p,n in SUB[f] for c in (p,n)]
        txt[f]=(caps, enc_txt(caps))
    np.savez(f'{WORK}/{name}.npz', ids=np.array(imgs), I=I, **{f+'_T':txt[f][1] for f in txt})
    print(name,'done',I.shape)
which=sys.argv[1]
if which=='clipL':
    m,_,pre=open_clip.create_model_and_transforms('ViT-L-14-quickgelu',pretrained='openai'); tok=open_clip.get_tokenizer('ViT-L-14-quickgelu'); m.eval()
    def ei(L):
        with torch.no_grad(): e=m.encode_image(torch.stack([pre(x) for x in L])).float()
        return torch.nn.functional.normalize(e,dim=-1).numpy()
    def et(L):
        with torch.no_grad(): e=m.encode_text(tok(L)).float()
        return torch.nn.functional.normalize(e,dim=-1).numpy()
    run('clipL',ei,et)
else:
    from transformers import AutoModel, AutoProcessor
    rid='google/siglip2-so400m-patch14-384'; m=AutoModel.from_pretrained(rid).eval(); p=AutoProcessor.from_pretrained(rid)
    def ei(L):
        with torch.no_grad(): e=m.get_image_features(**p(images=L,return_tensors='pt'))
        e=getattr(e,'pooler_output',e)
        return torch.nn.functional.normalize(e.float(),dim=-1).numpy()
    def et(L):
        with torch.no_grad(): e=m.get_text_features(**p(text=L,padding='max_length',max_length=64,truncation=True,return_tensors='pt'))
        e=getattr(e,'pooler_output',e)
        return torch.nn.functional.normalize(e.float(),dim=-1).numpy()
    run('siglip2',ei,et)
