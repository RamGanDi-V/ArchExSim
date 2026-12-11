import sys, os, glob
from PIL import Image, ImageDraw, ImageFont
D='/tmp/w/img/ext512'; F={int(f[:4]):f'{D}/{f}' for f in os.listdir(D)}
def sheets(ids, out, cols=4, rows=5, tw=330, th=250, tag=''):
    os.makedirs(os.path.dirname(out),exist_ok=True); n=cols*rows; paths=[]
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
    except: font=ImageFont.load_default()
    for s in range(0,len(ids),n):
        S=Image.new('RGB',(cols*tw,rows*th),'white'); d=ImageDraw.Draw(S)
        for k,(lab,i) in enumerate(ids[s:s+n]):
            im=Image.open(F[i]).convert('RGB'); im.thumbnail((tw-6,th-6)); x=(k%cols)*tw; y=(k//cols)*th
            S.paste(im,(x+3,y+3)); d.rectangle([x+3,y+3,x+70,y+30],fill='yellow'); d.text((x+6,y+4),str(lab),fill='black',font=font)
        p=out.replace('.jpg',f'_{s//n+1:02d}.jpg'); S.save(p,quality=85); paths.append(p)
    return paths
if __name__=='__main__':
    ids=[int(x) for x in open('/mnt/project-files/figures/feature_check/pool/sample400.txt').read().split()]
    print(sheets([(k,i) for k,i in enumerate(ids)],'/tmp/w/sheets/s400.jpg'))
