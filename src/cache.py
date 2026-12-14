"""Кэш только для подбора по train и val."""
import argparse
import time
from pathlib import Path
import torch
from src.core import BASE, build, batches, labels, metrics, save_json, DEVICE


@torch.no_grad()
def extract(model, split, specs, views, batch):
    start = time.time()
    feats = {spec: [] for spec in specs}
    for xs in batches(split, specs, batch):
        for spec, x in zip(specs, xs):
            out = []
            for v in range(views):
                t = x.transpose(-2, -1) if v >= 4 else x
                if v % 2:
                    t = t.flip(-1)
                if v % 4 >= 2:
                    t = t.flip(-2)
                out.append(model.avgpool(model.features(t)).flatten(1))
            feats[spec].append(torch.stack(out, dim=1).cpu())
    y = labels(split)
    for spec in specs:
        f = torch.cat(feats[spec])
        if not torch.isfinite(f).all():
            raise FloatingPointError(spec)
        path = Path("cache") / f"{split}_{spec}_{views}.pt"
        torch.save(f, path)
        z = model.classifier(f.to(DEVICE)).cpu()
        res = {str(n): metrics(z[:, :n].mean(1), y) for n in (1, 2, 4, 8) if n <= views}
        print(path, res, "elapsed", round(time.time()-start,1), flush=True)
        save_json(path.with_suffix(".json"), res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--specs", nargs="+", default=["c256", "f256"])
    p.add_argument("--views", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--splits", nargs="+", default=["val", "train"], choices=["train", "val"])
    args = p.parse_args()
    Path("cache").mkdir(exist_ok=True)
    model, _ = build(BASE)
    print(DEVICE, flush=True)
    for s in args.splits:
        extract(model, s, args.specs, args.views, args.batch)

