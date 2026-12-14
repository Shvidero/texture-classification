"""Пять сгруппированных фолдов только Train. Отдельная проверка на Val."""
import argparse
import time
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import torch
import torch.nn.functional as F
from src.core import ROWS, labels, metrics, save_json, DEVICE, SPLIT
from src.probe import features

P = 'c192 c256 c384 f384'
L = P + ' c512 f512'
T = L + ' f256'
PRESETS = {
    'p': P, 'large': L, 'all': T, 'square': 'c256 c384 f256 f384',
    'reg': T + ' r256 r384', 'div': P + ' r256 r384',
    'crop': 'r256 r384', 'basecrop': 'c256 f384 c512 r256 r384',
    'wide':T + ' f192 f320 f640 r256 r384',
    'wider':T + ' f192 f320 f640 r256 r384 r512',
    'compact':'c256 f256 c512 f512 r256 r384',
    'var':T + ' r256 r384 r512',
    'compact3':'c256 f256 c512 f512 r256 r384 r512',
    'balanced':'c192 f192 c256 f256 c384 f384 c512 f512 r256 r384',
    'balance3':'c192 f192 c256 f256 c384 f384 c512 f512 r256 r384 r512',
    'range':'f160 f192 c256 f256 c384 f384 c512 f512 f640 r256 r384',
    'range3':'f160 f192 c256 f256 c384 f384 c512 f512 f640 r256 r384 r512',
    'far':'f128 f160 f192 c256 f256 c384 f384 c512 f512 f640 f768:1 r256 r384',
    'far3':'f128 f160 f192 c256 f256 c384 f384 c512 f512 f640 f768:1 r256 r384 r512',
}
RULES = {
    'old':'c256:1 c512:1', 'mirror':'c256 c512',
    'small':'c256 f256', 'mid':'c384 f384', 'big':'c512 f512',
    'full':'f256 f512', 'all4':'c256 f256 c512 f512',
    'all6':'c256 f256 c384 f384 c512 f512',
    'all7':T, 'center':'c256 c384 c512', 'frame':'f256 f384 f512',
    'mix':'c256 f384 c512','high':'c384 f384 c512 f512',
    'low':'c192 c256 f256 c384 f384','no_flip':'c256:1 f256:1 c512:1 f512:1',
    'four':'c256:4 f256:4 c384:4 f384:4 c512 f512',
}
EXTRA = {
    'wide':'f192 c256 f256 f320 c384 f384 c512 f512 f640',
    'edges':'c192 f192 c256 f256 c512 f512 f640',
    'four_sizes':'c192 f192 c256 f256 c384 f384 c512 f512',
    'two_plus':'c256 f256 c512 f512 f640',
    'three':'c256 f256 f640',
    'low_high':'c192 f192 f320 c512 f512',
    'full_wide':'f192 f256 f320 f384 f512 f640',
    'plus_small':'f192 c256 f256 c512 f512',
    'plus_center':'c192 c256 f256 c512 f512',
    'plus_both':'c192 f192 c256 f256 c512 f512',
    'mixed':'c256 f320 c512 f640',
}
ZOOM = {
    'ends':'f192 c256 c384 c512 f640',
    'even':'f192 c256 f384 f640',
    'three_steps':'f192 c384 f640',
    'four_steps':'f192 c256 c512 f640',
    'four_single':'f192:1 c256:1 c512:1 f640:1',
    'expanded':'f160 c256 c384 c512 f640',
    'expanded2':'f160 c256 f384 f640',
    'smallest':'f128 c256 c384 c512 f640',
    'compact_end':'f160 f256 f384 f640',
    'span':'f160 f192 c256 f256 c384 c512 f640 f640',
}
FAR = {
    'large_frame':'f192 c256 c384 c512 f768:1 f768:1',
    'far':'f160 c256 c384 c512 f768:1 f768:1',
    'far4':'f160 c256 f384 f768:1 f768:1',
    'far4_single':'f160:1 c256:1 f384:1 f768:1',
    'bounds':'f128 c256 c512 f768:1 f768:1',
    'span6':'f160 f192 c256 c384 f640 f768:1 f768:1',
    'span5':'f160 c256 c384 f640 f768:1 f768:1',
}


XL = {
    'xl_frame':'f192 c256 c384 c512 f960:1 f960:1',
    'xl_span':'f160 c256 c384 f640 f960:1 f960:1',
    'xl_pair':'f192 c256 c384 c512 f768:1 f960:1',
    'xl_low':'f160 c256 c384 c512 f768:1 f960:1',
    'xl_single':'f192:1 c256:1 c384:1 c512:1 f960:1',
    'xl_full':'f160 c256 c384 f640 f768:1 f960:1',
    'xl_six':'f192:1 c256:1 c384:1 c512:1 f768:1 f960:1',
    'xl_five':'f160:1 c256:1 c384:1 f640:1 f960:1',
    'xl_three':'f192:1 c384:1 f960:1',
    'five_plain':'f192:1 c256:1 c384:1 c512:1 f768:1',
    'five_lo':'f160:1 c256:1 c384:1 f640:1 f768:1',
}


def folds(seed=42):
    gen = random.Random(seed)
    buckets = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(ROWS["train"]):
        buckets[row['file'].split('/')[0]][row['rgb_sha256']].append(i)
    ix = torch.empty(len(ROWS['train']), dtype=torch.long)
    for cls in sorted(buckets):
        g = list(buckets[cls].values())
        gen.shuffle(g)
        bins = [0]*5
        for items in sorted(g, key=len, reverse=True):
            f = min(range(5), key=bins.__getitem__)
            ix[items] = f
            bins[f] += len(items)
    for f in range(5):
        h = [set(),set()]
        for i,r in enumerate(ROWS["train"]):
            h[int(ix[i]==f)].add(r["rgb_sha256"])
        assert h[0].isdisjoint(h[1])
    return ix


@lru_cache(None)
def data(split, name):
    assert split in ('train','val')
    spec, _, n = name.partition(':')
    return features(split, [spec], int(n or (4 if spec.startswith('r') else 2)))


def matrix(split, recipe):
    return torch.cat([data(split, name) for name in recipe.split()],1)


def solve(x, y, c=30., kind='ce', steps=8, monitor=None):
    k = x.shape[1]
    if kind == 'mean':
        x = x.mean(1,keepdim=True)
    if kind == 'pair':
        x = x.view(len(y),-1,2,1280).mean(2)
    if kind == 'blend':
        x = .5 * (x + x.mean(1, keepdim=True))
    k = x.shape[1]
    x = x.flatten(0,1)
    target = y.repeat_interleave(k)
    mu = x.mean(0)
    x = x - mu
    scale = x.norm(dim=1).mean()
    transform = None
    if kind.startswith('std') or kind.startswith('sub') or kind.startswith('whi') or kind.startswith('aug'):
        power = float(kind[3:] or .5)
        scale = x.std(0).clamp_min(.01)**(.5 if kind.startswith(('whi','aug')) else power)
        if kind.startswith(('whi','aug')):
            v = x / scale
            if kind.startswith('aug'):
                u = v.view(-1,k,1280)
                v = (u - u.mean(1,keepdim=True)).flatten(0,1)
            cov = (v.T @ v) / len(v)
            cov = cov / cov.diag().mean()
            chol = torch.linalg.cholesky(torch.eye(1280,device=x.device)+power*cov)
            transform = torch.linalg.inv(chol) / scale
            x = x @ transform.T
            scale = x.norm(dim=1).mean()
        else:
            scale = scale * (x / scale).norm(dim=1).mean()
    x = F.normalize(x / scale) if kind == 'unit' or kind.startswith('sub') else x / scale
    weight = torch.zeros(47, 1280, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([weight], max_iter=5, history_size=12, line_search_fn='strong_wolfe')
    ar = torch.arange(len(target),device=x.device)
    def closure():
        opt.zero_grad()
        z = F.linear(x, weight)
        if kind == 'hinge':
            v = (1 + z - z[ar,target,None]).scatter(1,target[:,None],0)
            loss = v.relu().square().sum() / k
        elif kind == 'joint':
            loss = (F.cross_entropy(z, target, reduction='sum') / k +
                    F.cross_entropy(z.view(-1,k,47).mean(1),y,reduction='sum')) * .5
        elif kind == 'margin':
            loss = F.cross_entropy(z - F.one_hot(target,47).float()*1.5,target,reduction='sum') / k
        else:
            loss = F.cross_entropy(z,target,reduction='sum') / k
        loss = loss + weight.square().sum() / (2*c)
        loss.backward()
        return loss
    for step in range(1, steps+1):
        opt.step(closure)
        w = weight.detach() / scale
        if transform is not None:
            w = w @ transform
        b = -w @ mu
        if monitor:
            monitor(step, w, b, opt.state[weight]['n_iter'])
    assert torch.isfinite(w).all()
    return w,b


def trial(name, recipe, kind='ce', c=30., steps=8, rules=None, out='study', dump=False, reuse=False,seed=42):
    start = time.time()
    rules = rules or RULES
    path = Path(out)
    path.mkdir(exist_ok=True,parents=True)
    fold = folds(seed)
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    if reuse:
        prev = torch.load(path / (name+'.pt'),weights_only=True,map_location='cpu')
        weights,biases = prev['weights'],prev['biases']
        del prev
    else:
        t = matrix('train', recipe)
        y = labels('train')
        heads = []
        for i in range(6):
            fit_idx = fold != i
            heads.append(solve(t[fit_idx].to(DEVICE), y[fit_idx].to(DEVICE), c, kind, steps))
        del t
        weights = torch.stack([w.cpu() for w,b in heads])
        biases = torch.stack([b.cpu() for w,b in heads])
    def logits(split,s):
        x = data(split,s)
        if split=='val':
            return F.linear(x, weights[5], biases[5])
        z = torch.empty(len(x),x.shape[1],47)
        for i in range(5):
            z[fold==i] = F.linear(x[fold==i],weights[i],biases[i])
        return z
    out_dict = dict(name=name, train=recipe, loss=kind, C=c, steps=steps, split_sha256=SPLIT,
                    fold_counts=fold.bincount().tolist(), seed=seed, rules={})
    stack = {split:{s:logits(split,s) for s in sorted(set(' '.join(rules.values()).split()))}
             for split in ['train','val']}
    if dump:
        torch.save(dict(weights=weights,biases=biases,logits=stack),path / (name+'.pt'))
    for tag,specs in rules.items():
        row = dict(specs=specs)
        for s in ['train','val']:
            z = torch.cat([stack[s][p] for p in specs.split()],1).mean(1)
            row['oof' if s=='train' else 'val'] = metrics(z,labels(s))
        out_dict['rules'][tag] = row
    save_json(path / (name+'.json'), out_dict)
    ranking = sorted(out_dict['rules'].items(),key=lambda z:z[1]['oof']['loss'])
    def fmt(item):
        tag,d = item
        return f"{tag} {d['oof']['correct']}/{d['val']['correct']} {d['oof']['loss']:.3f}/{d['val']['loss']:.3f}"
    print(name, round(time.time()-start,1),fmt(('old',out_dict['rules']['old'])),fmt(ranking[0]),
          fmt(max(ranking,key=lambda z:z[1]['oof']['macro_f1'])),flush=True)
    return out_dict


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trials',nargs='+',help='preset,kind,C,steps')
    p.add_argument('--dump',action='store_true')
    p.add_argument('--extra',action='store_true')
    p.add_argument('--zoom',action='store_true')
    p.add_argument('--far',action='store_true')
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--xl',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    out = Path('study') if a.seed==42 else Path('study')/str(a.seed)
    out.mkdir(exist_ok=True,parents=True)
    save_json(out/'folds.json',folds(a.seed).tolist())
    for spec in a.trials:
        key,kind,c,it = spec.split(',')
        rules = RULES | (EXTRA if a.extra else {}) | (ZOOM if a.zoom else {}) | (FAR if a.far else {})
        if a.xl:
            rules.update(XL)
        trial(spec.replace(',','_'),PRESETS[key],kind,float(c),int(it),rules=rules,dump=a.dump,
              reuse=a.reuse,seed=a.seed,out=out)
