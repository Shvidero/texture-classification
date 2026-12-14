# Сводка метрик. Для исследования подбора допустимы только Train и Val.
import argparse
from pathlib import Path
import csv
import json
import torch
from src.core import metrics, labels, save_json


def review():
    results = []
    for path in sorted(Path('study').glob('*.json')):
        obj = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(obj,dict) or 'rules' not in obj:
            continue
        for tag,item in obj['rules'].items():
            o, v = item['oof'], item['val']
            results.append(dict(experiment=obj['name'], rule=tag, inputs=item['specs'],
                                oof_correct=o['correct'], oof_acc=o['accuracy'], oof_f1=o['macro_f1'],
                                oof_ce=o['loss'], val_correct=v['correct'], val_acc=v['accuracy'],
                                val_f1=v['macro_f1'], val_ce=v['loss']))
    with open('study/summary.csv','w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(len(results),'comparisons')
    def score(r):
        return r["oof_f1"]*.8 + r['val_f1']*.2
    for r in sorted(results, key=score,reverse=True)[:12]:
        print('%s %s %.4f %.4f %d %.4f %.4f %.3f %.3f' %
              tuple(r[k] for k in ('experiment','rule','oof_acc','oof_f1','val_correct','val_acc','val_f1','oof_ce','val_ce')))


def explore(name,specs):
    obj = torch.load('study/'+name+'.pt',weights_only=True,map_location='cpu')
    logs = {}
    for split in ['train','val']:
        y = labels(split)
        z = torch.stack([obj['logits'][split][s].mean(1) for s in specs],dim=1)
        z -= z.mean(2,keepdim=True)
        methods = {'plain':z.mean(1)}
        for exponent in [-1, .5, 1]:
            norm = z.std(2,keepdim=True).clamp(min=1e-5)
            methods['norm'+str(exponent)] = (z*(norm.mean(1,keepdim=True)/norm)**exponent).mean(1)
        for t in (1,2,4,8):
            methods['prob'+str(t)] = (z/t).softmax(-1).mean(1).clamp_min(1e-30).log()*t
        for key,pred in methods.items():
            logs.setdefault(key,{})['oof' if split=='train' else 'val']=metrics(pred,y)
    for k,obj in logs.items():
        print(name,k,obj['oof']['correct'],obj['val']['correct'],
              round(obj['oof']['loss'],4),round(obj['val']['loss'],4))
    save_json('study/pool_'+name+'.json',{'inputs':specs,'results':logs})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pool',nargs='*')
    p.add_argument('--specs',nargs='+',default='c192 c256 c384 f384 c512 f512 f256'.split())
    args=p.parse_args()
    for name in args.pool or []:
        explore(name,args.specs)
    review()
