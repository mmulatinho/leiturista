import json, os
from pathlib import Path
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT","1")
import numpy as np, torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"data/medidorseparados"
from leiturista.scene import build_model, _eval_tf

def load_cls(path):
    ck=torch.load(path,map_location='cpu')
    m=build_model(pretrained=False); m.load_state_dict(ck['state_dict']); m.eval()
    return m,float(ck['threshold'])

@torch.no_grad()
def score(model, fotos):
    out=[]
    for i in range(0,len(fotos),32):
        xs=[]
        for p in fotos[i:i+32]:
            try: xs.append(_eval_tf(Image.open(p).convert('RGB')))
            except Exception: xs.append(torch.zeros(3,224,224))
        x=torch.stack(xs)
        out.append(torch.sigmoid(model(x).squeeze(1)).cpu().numpy())
    return np.concatenate(out)

m,thr0=load_cls(ROOT/'models/scene_legivel.pt')
pos=score(m, sorted((BASE/'medidor').glob('*')))
neg=score(m, sorted((BASE/'medidoruim').glob('*')))
y=np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
p=np.concatenate([pos,neg])
rows=[]
for thr in [0.1,0.2,0.3,0.4,0.5,0.577,0.6,0.7,0.8,0.9,0.95,0.99]:
    pred=p>=thr
    tp=int(((pred==1)&(y==1)).sum()); tn=int(((pred==0)&(y==0)).sum())
    fp=int(((pred==1)&(y==0)).sum()); fn=int(((pred==0)&(y==1)).sum())
    acc=(tp+tn)/len(y); prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1); f1=2*prec*rec/max(prec+rec,1e-9)
    rows.append({'thr':thr,'acc':acc,'prec':prec,'rec':rec,'f1':f1,'tp':tp,'tn':tn,'fp':fp,'fn':fn})
rows.sort(key=lambda r:r['f1'], reverse=True)
print('thr0',thr0)
for r in rows:
    print(f"thr={r['thr']:<5} acc={r['acc']:.3%} prec={r['prec']:.3%} rec={r['rec']:.3%} f1={r['f1']:.3%} tp={r['tp']} tn={r['tn']} fp={r['fp']} fn={r['fn']}")
Path(ROOT/'logs/sweep_scene_legivel_medidorseparados.json').write_text(json.dumps({'thr0':thr0,'rows':rows,'n_pos':len(pos),'n_neg':len(neg)},ensure_ascii=False,indent=2),encoding='utf-8')
