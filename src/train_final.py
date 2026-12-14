import argparse
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
import torchvision
import PIL
from src.core import BASE, CLASSES, DEVICE, SPLIT, build, labels, metrics, save_json
from src.cache import extract
from src.augment import extract_random
from src.compare import solve, matrix
from src.evaluate import evaluate
from src.track import register
from src.protocol import TRAIN, METHOD, C, STEPS, SIZES, MIRROR, DESCRIPTION, EXPERIMENT

BASE_SHA = '819a4d4daa0edaff2bb9bb85ed07d55a8efa9d4cbe6f5ea548fe9c00306e3b16'


def cache_data(model):
    Path("cache").mkdir(exist_ok=True)
    for name in TRAIN.split():
        spec, _, count = name.partition(':')
        if spec.startswith('r'):
            extract_random(model, int(spec[1:]), views=4)
        else:
            extract(model, "train", [spec], int(count or 2), 8 if int(spec[1:])>=512 else 16)
    for spec in SIZES:
        extract(model, 'val', [spec], 2 if spec in MIRROR else 1, 5 if int(spec[1:])>=768 else 8)


def train(run, cached=False, online=False):
    if not run.isalnum():
        raise ValueError("Используйте буквы и цифры в имени запуска")
    folder, dest = Path('runs') / run, Path('weights') / (run + '.pt')
    if folder.exists() or dest.exists():
        raise FileExistsError("Запуск уже существует. Выберите новое имя через --run")
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError('Неверные исходные веса RA4')
    model, base = build(BASE)
    model.requires_grad_(False)
    if not cached:
        cache_data(model)
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    x = matrix('train', TRAIN)
    y = labels('train')
    xt = x.mean(1)
    xv = torch.stack([matrix('val', spec if spec in MIRROR else spec+':1').mean(1)
                      for spec in SIZES]).mean(0)
    yv = labels('val')
    folder.mkdir(exist_ok=False, parents=True)
    history = []
    def report(step, w, b, iterations):
        wc, bc = w.cpu(), b.cpu()
        row = dict(epoch=step, optimizer_iterations=iterations,
                   train=metrics(F.linear(xt,wc,bc),y), val=metrics(F.linear(xv,wc,bc),yv))
        history.append(row)
        save_json(folder/'history.json',history)
        print(step, row['val'], flush=True)

    w, b = solve(x.to(DEVICE), y.to(DEVICE), C, METHOD, STEPS, report)
    head = dict(weight=w.cpu(),bias=b.cpu())
    torch.save(head,folder/'head.pt')
    model.classifier[1].load_state_dict(head,strict=True)
    # Дополнительная проверка заморозки, включая скользящие статистики BatchNorm.
    current = {k:v.cpu() for k,v in model.state_dict().items()}
    reference, _ = build(BASE)
    different = [k for k,v in reference.state_dict().items() if not torch.equal(v.cpu(),current[k])]
    assert set(different)=={'classifier.1.weight','classifier.1.bias'}
    cfg = dict(run=run, architecture='EfficientNet-B0', classes=len(CLASSES),
               pretrained='efficientnet_b0.ra4_e3600_r224_in1k', base_task=base['task_id'],
               base_sha256=BASE_SHA, split_sha256=SPLIT, dataset='DTD partition 1, 3187/564/1880',
               train_recipe=TRAIN, train_views_per_image=x.shape[1], val_specs=SIZES, mirror=MIRROR,
               inference=DESCRIPTION, input='RGB, bicubic, mean=std=0.5', seed=42, dtype='FP32',
               changed_keys=different, model_params=sum(p.numel() for p in model.parameters()),
               method=METHOD, C=C, epochs=STEPS, iterations_per_epoch=5,
               optimizer='L-BFGS, strong_wolfe, history_size=12', loss='cross entropy + L2',
               training='one linear layer, bias computed from train mean', experiment=EXPERIMENT,
               batch_size=x.shape[0]*x.shape[1], selection='fixed last step from Train CV and Val',
               device=DEVICE, torch=str(torch.__version__), torchvision=str(torchvision.__version__),
               pillow=PIL.__version__, peak_training_MiB=round(torch.cuda.max_memory_allocated()/2**20,2)
               if DEVICE=='cuda' else None)
    save_json(folder/'config.json',cfg)
    save_json(folder/'best.json',history[-1])
    val = history[-1]['val']
    torch.save(dict(model_state_dict=current,classes=CLASSES,config=cfg,epoch=STEPS,
                    val_accuracy=val['accuracy'],val_macro_f1=val['macro_f1'],source_task_id=base['task_id']),dest)
    register(folder,online,dest)
    direct = evaluate(dest,Path('checks')/run)
    if direct['metrics']['correct']!=val['correct'] or abs(direct['metrics']['macro_f1']-val['macro_f1'])>1e-8:
        raise RuntimeError('Проверить расхождение между кэшем и прямой оценкой')
    print("Saved",dest,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--run',default='repeat1')
    p.add_argument('--cached',action='store_true',help='Только при наличии проверенного кэша текущей базы и разбиения')
    p.add_argument('--online',action='store_true',help='Использовать настроенный ClearML Server')
    args = p.parse_args()
    train(args.run,args.cached,args.online)
