# Обучение только Linear. Кэш train и val создаёт src.cache.
import argparse
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from src.core import SPLIT, labels, metrics, save_json, DEVICE


def features(split, specs, views):
    groups = []
    for spec in specs:
        choice = next((Path(f"cache/{split}_{spec}_{n}.pt") for n in (1, 2, 4, 8)
                       if n >= views and Path(f"cache/{split}_{spec}_{n}.pt").is_file()), None)
        if not choice:
            raise FileNotFoundError(f"Run src.cache --specs {spec} --views {views} first")
        groups.append(torch.load(choice, weights_only=True)[:, :views])
    return torch.cat(groups, dim=1)


def fit(run, specs, views, c=30., unit=True, aug=False, val_specs=None, val_views=None, fixed=False):
    val_specs, val_views = val_specs or specs, val_views or views
    folder = Path("runs") / run
    folder.mkdir(parents=True, exist_ok=False)
    start = time.time()
    xt = features("train", specs, views)
    xv = features("val", val_specs, val_views).mean(1)
    yt, yv = labels("train"), labels("val")
    train_avg = xt.mean(1)
    x = xt.flatten(0, 1) if aug else train_avg
    count = len(x) // len(yt)
    target = yt.repeat_interleave(count)
    # Центр и масштаб вычисляются только на train и входят в веса и bias Linear.
    mu = x.mean(0)
    x = x - mu
    scale = x.norm(dim=1).mean()
    x = F.normalize(x) if unit else x / scale
    cfg = dict(run=run, architecture="EfficientNet-B0", classes=47,
               pretrained="efficientnet_b0.ra4_e3600_r224_in1k", base_task="c518c7fafd604e91afd2008e03430766",
               split_sha256=SPLIT, dataset="DTD r1.0.1, partition 1 cleaned 3187/564/1880",
               seed=42, train_specs=specs, train_views=views, val_specs=val_specs, val_views=val_views,
               unit_train=unit, individual_augmentations=aug, C=c, optimizer="LBFGS",
               loss="CrossEntropyLoss + L2", trainable="linear weights only, bias from train mean",
               iterations_per_epoch=5, epochs=8, batch_size=len(x), dtype="FP32",
               device="cpu", feature_device=DEVICE, torch=str(torch.__version__),
               selection="fixed epoch 8, recipe selected on val" if fixed else "max val accuracy, then lower val CE",
               inference="mean logits")
    save_json(folder / "config.json", cfg)
    weight = torch.zeros(47, 1280, requires_grad=True)
    opt = torch.optim.LBFGS([weight], max_iter=5, history_size=12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(F.linear(x, weight), target, reduction="sum") / count
        loss = loss + weight.square().sum() / (2 * c)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        loss.backward()
        return loss

    history, best = [], (-1, float("-inf"))
    for epoch in range(1, cfg["epochs"]+1):
        opt.step(closure)
        with torch.no_grad():
            w = weight / scale
            b = -w @ mu
            train = metrics(F.linear(train_avg, w, b), yt)
            val = metrics(F.linear(xv, w, b), yv)
            item = dict(epoch=epoch, train=train, val=val,
                        optimizer_iterations=opt.state[weight]["n_iter"])
            history.append(item)
            key = (val["correct"], -val["loss"])
            if fixed or key > best:
                best = key
                best_row = item
                torch.save({"weight": w, "bias": b, "epoch": epoch}, folder / "head.pt")
        save_json(folder / "history.json", history)
    save_json(folder / "best.json", best_row)
    print(run, [h["val"]["correct"] for h in history], best_row["val"], round(time.time()-start,1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("specs", nargs="+")
    p.add_argument("--views", type=int, default=4, choices=[1, 2, 4, 8])
    p.add_argument("--c", type=float, default=30)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--aug", action="store_true")
    p.add_argument("--val-specs", nargs="+")
    p.add_argument("--val-views", type=int, choices=[1, 2, 4, 8])
    a = p.parse_args()
    fit(a.run, a.specs, a.views, a.c, not a.raw, a.aug, a.val_specs, a.val_views)

