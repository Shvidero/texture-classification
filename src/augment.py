# Детерминированные дополнительные виды только обучающих снимков.
import argparse
import hashlib
import random
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageEnhance
import torch
from src.core import BASE, DEVICE, ROWS, build, load_rgb, TF, save_json


def sample(img, size, seed):
    rng = random.Random(seed)
    w, h = img.size
    area = w * h * rng.uniform(.38, 1.)
    ratio = math.exp(rng.uniform(math.log(.75), math.log(4/3)))
    cw = min(w, round(math.sqrt(area * ratio)))
    ch = min(h, round(math.sqrt(area / ratio)))
    x = rng.randint(0, w - cw)
    y = rng.randint(0, h - ch)
    img = img.crop((x, y, x + cw, y + ch)).resize((size, size), Image.Resampling.BICUBIC)
    if rng.random() < .5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < .5:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    for op, strength in [(ImageEnhance.Contrast, .20), (ImageEnhance.Color, .25),
                         (ImageEnhance.Brightness, .14)]:
        img = op(img).enhance(1 + rng.uniform(-strength, strength))
    return TF.pil_to_tensor(img)


@torch.no_grad()
def extract_random(model, size, views=4, batch=6):
    start = time.time()
    def prepare(row):
        img = load_rgb(row)
        key = '42:' + row['file'] + ':' + str(size)
        return torch.stack([sample(img, size, key + ':' + str(j)) for j in range(views)])
    out = []
    with ThreadPoolExecutor(5) as pool:
        rows = ROWS["train"]
        for i in range(0, len(rows), batch):
            xs = list(pool.map(prepare, rows[i:i+batch]))
            t = torch.cat(xs).to(DEVICE).float().div_(255).sub_(.5).div_(.5)
            out.append(model.avgpool(model.features(t)).reshape(len(xs), views, 1280).cpu())
    features = torch.cat(out)
    assert torch.isfinite(features).all()
    path = Path("cache") / f"train_r{size}_{views}.pt"
    torch.save(features, path)
    info = dict(seconds=round(time.time()-start,2), shape=list(features.shape),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(path, info, flush=True)
    save_json(path.with_suffix(".json"), info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=int, default=[256,384])
    args = p.parse_args()
    Path("cache").mkdir(exist_ok=True)
    model, _ = build(BASE)
    for size in args.sizes:
        extract_random(model, size)
