# DTD, partition 1. Стандартная EfficientNet-B0 из torchvision с весами RA4.
import hashlib
import json
import os
from itertools import islice
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(os.environ.get("DTD_IMAGES", "data/dtd/dtd/images"))
BASE = Path(os.environ.get("DTD_BASE", "weights/base.pt"))
SPLIT = "fc1cd80aeb21bec51cc11d6aaf576265ecef49db4e802bf05e8998552d7dbd4a"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(3)
torch.manual_seed(42)


def manifest():
    data = Path("split.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != SPLIT:
        raise ValueError("Разбиение изменилось")
    audit = json.loads(data)
    rows = {s: audit[s]["files"] for s in ("train", "val", "test")}
    classes = sorted({r["file"].split("/")[0] for r in rows["train"]})
    assert len(classes) == 47
    for s, n in zip(rows, (3187, 564, 1880)):
        assert len(rows[s]) == len({r["file"] for r in rows[s]}) == n
        count = Counter(r["file"].split("/")[0] for r in rows[s])
        assert sorted(count) == classes
        if s != "train":
            assert set(count.values()) == {n // 47}
        for other in rows:
            if other != s:
                for key in ("file", "rgb_sha256"):
                    assert not {r[key] for r in rows[s]} & {r[key] for r in rows[other]}
    return rows, classes


ROWS, CLASSES = manifest()


def build(path):
    model = torchvision.models.efficientnet_b0(weights=None, num_classes=47,
                                               stochastic_depth_prob=0, dropout=0)
    cp = torch.load(path, weights_only=True, map_location="cpu")
    assert cp["classes"] == CLASSES
    sd = cp["model_state_dict"]
    if "conv_stem.weight" in sd:
        # В timm RA4 и torchvision порядок операций совпадает. Проверяем каждую пару.
        assert cp["config"]["pretrained_weights"] == "efficientnet_b0.ra4_e3600_r224_in1k"
        pairs = list(zip(model.state_dict().items(), sd.items(), strict=True))
        for (dst, a), (src, b) in pairs:
            assert dst.split(".")[-1] == src.split(".")[-1] and a.shape == b.shape, (dst, src)
        sd = {dst: b for (dst, _), (_, b) in pairs}
    model.load_state_dict(sd, strict=True)
    return model.eval().to(DEVICE), cp


def labels(split):
    return torch.tensor([CLASSES.index(r["file"].split("/")[0]) for r in ROWS[split]])


def load_rgb(row):
    with Image.open(ROOT / row["file"]) as image:
        rgb = image.convert("RGB")
    key = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
    if key != row["rgb_sha256"]:
        raise ValueError("RGB SHA-256 изменился " + row["file"])
    return rgb


def resize(img, spec):
    size = int(spec[1:])
    if spec[0] == "c":
        img = TF.center_crop(TF.resize(img, size, InterpolationMode.BICUBIC), [size, size])
    elif spec[0] == "f":
        img = TF.resize(img, [size, size], InterpolationMode.BICUBIC)
    else:
        raise ValueError(spec)
    return TF.pil_to_tensor(img)


def batches(split, specs, batch=16):
    def prepare(row):
        img = load_rgb(row)
        return [resize(img, spec) for spec in specs]
    with ThreadPoolExecutor(5) as pool:
        it = iter(ROWS[split])
        def submit():
            return [pool.submit(prepare, row) for row in islice(it, batch)]
        pending = submit()
        while pending:
            current, pending = pending, submit()
            buf = [job.result() for job in current]
            yield [torch.stack(xs).to(DEVICE).float().div_(255).sub_(0.5).div_(0.5)
                   for xs in zip(*buf)]


def metrics(logits, y):
    logits, y = logits.detach().cpu().float(), y.cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("NaN / Inf")
    pred = logits.argmax(1)
    cm = torch.bincount(y * 47 + pred, minlength=47**2).view(47, 47)
    f1 = (2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean()
    return dict(correct=int(cm.trace()), total=len(y), accuracy=int(cm.trace()) / len(y),
                macro_f1=f1.item(), loss=F.cross_entropy(logits, y).item())


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

