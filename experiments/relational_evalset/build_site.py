import json, os, numpy as np
from PIL import Image
P='/mnt/project-files/figures/feature_check/pool/'
D='/tmp/w/img/ext512'; F={int(f[:4]):f'{D}/{f}' for f in os.listdir(D)}
man={}
for l in open('/mnt/project-files/figures/feature_check/pool_manifest.csv').read().splitlines()[1:]:
    a=l.split(','); man[int(a[0])]=a[1]
C=json.load(open('/tmp/w/stage2_cands.json')); lab=json.load(open('/tmp/w/labels_all.json'))
E={m:np.load(P+f'{m}.npy') for m in ['sscd','dinov2','clipB32']}
SC={}
for w in ['dior','dior0','crop','mllm','read']:
    p=f'/tmp/w/scores_{w}.json'
    if os.path.exists(p): SC[w]=json.load(open(p))
META={'R1':('매스 어긋남·돌출','관계',"how the building's volumes are offset, stacked or projecting relative to each other",'두 개 이상의 덩어리(박스)가 서로 어긋나거나 돌출되어 읽힘'),
 'R2':('좌우 대칭','구성','the left-right symmetry of the facade','주 입면이 가운데 세로축을 기준으로 거의 거울 대칭'),
 'R3':('창의 격자 반복','구성','the repetition pattern of the windows across the facade','같은 크기 창이 3×3 이상 규칙적인 격자로 입면 대부분에 반복'),
 'R4':('세로 비례','관계','the height-to-width proportion of the building','주 매스가 폭보다 확실히 높음(약 1.5배 이상)'),
 'R5':('솔리드·보이드 대비','관계','the contrast between blank solid wall and large glazed areas','큰 무창 벽면과 큰 유리면이 한 입면에서 맞붙어 대비가 주된 구성'),
 'L1':('아치 개구부','국소 (대조)','the shape of the window and door heads (arched or straight)','반원·첨두 아치 창, 문 또는 아케이드가 보임')}
used=set(); feats=[]
for f,(ko,kind,crit,defn) in META.items():
    qs=[]
    for q in C['queries'][f]:
        cands=C['cand'][f'{f}:{q}']; rows=[]
        for i in cands:
            s={m:round(float(E[m][i]@E[m][q]),4) for m in E}
            for w,R in SC.items():
                v=R.get(f'{f}:{q}',{}).get(str(i))
                if v is not None: s[w]=round(v,5)
            rows.append({'i':i,'l':lab[f].get(str(i),'?'),'s':s}); used.add(i)
        used.add(q); qs.append({'q':q,'c':rows})
    feats.append({'f':f,'ko':ko,'kind':kind,'crit':crit,'def':defn,'qs':qs})
for i in used:
    p=f'/tmp/w/site/img/{i}.jpg'
    if not os.path.exists(p):
        im=Image.open(F[i]).convert('RGB'); im.thumbnail((260,260)); im.save(p,quality=72)
res=json.load(open('/tmp/w/stage2_result.json')); s1=json.load(open('/tmp/w/stage1.json'))
json.dump({'feats':feats,'stage2':res,'stage1':s1,'pd12m':{str(i):man.get(i,'') for i in used}},open('/tmp/w/site/data.json','w'),separators=(',',':'))
print(len(used),'images', os.path.getsize('/tmp/w/site/data.json')//1024,'KB')
