"""Проверка калибровки по прогнозам взаимного контроля Train. Подбор не использует Test."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from src.compare import RULES, EXTRA, folds
from src.core import labels, metrics, save_json


def configure(z,y,method):
    # Базовый вариант оставляет все масштабы равноправными
    n = z.size(1)
    ws = torch.zeros(n,requires_grad=True)
    ct = torch.zeros(47,requires_grad=True)
    bias = torch.zeros(47,requires_grad=True)
    t = torch.zeros(1,requires_grad=True)
    opt = torch.optim.LBFGS([ws,ct,bias,t],max_iter=60,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        out = (z * ws.softmax(0)[None,:,None]).sum(1) if 'weights' in method else z.mean(1)
        if 'scale' in method:
            out = out*ct.exp()
        if 'bias' in method:
            out = out+bias
        loss = F.cross_entropy(out*t.exp(),y,reduction='sum') + (
              ws.square().sum()*1.5 + ct.square().sum()*50 + bias.square().sum()*5)
        loss.backward()
        return loss
    opt.step(closure)
    return dict(view_weights=ws.detach().softmax(0),temp_inverse=t.detach().exp(),
                scale=ct.detach().exp(),bias=bias.detach())


def apply(z,cal):
    return ((z*cal['view_weights'][None,:,None]).sum(1)*cal['scale'] + cal['bias'])*cal['temp_inverse']


def study(name,tag):
    obj = torch.load('study/'+name+'.pt',weights_only=True,map_location='cpu')
    specs = (RULES|EXTRA)[tag].split()
    def input_for(split):
        return torch.stack([obj['logits'][split][s].mean(1) for s in specs],dim=1)
    x,v = input_for('train'),input_for('val')
    y,t = labels('train'),labels('val')
    g = folds()
    out = {'run':name,'inputs':specs,'rules_calibration':{}}
    for method in ('plain','weights','bias','bias_scale','weights_bias_scale'):
        z = torch.zeros(len(x),47)
        for i in range(5):
            cal = configure(x[g!=i],y[g!=i],method)
            z[g==i] = apply(x[g==i],cal)
        cal = configure(x,y,method)
        val = metrics(apply(v,cal),t)
        cv = metrics(z,y)
        out['rules_calibration'][method] = dict(train_diagnostic=cv,val=val,params={k:v.tolist() for k,v in cal.items()})
        print(name,tag,method,cv['correct'],val['correct'],round(cv['loss'],4),round(val['loss'],4))
    save_json('study/cal_'+name+'_'+tag+'.json',out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('pairs',nargs='+')
    a = p.parse_args()
    for pair in a.pairs:
        study(*pair.split(','))
