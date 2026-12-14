# Прямой проход по фотографиям. Обычный запуск проверяет только val.

import argparse
import csv
import hashlib
from pathlib import Path
import torch
from src.core import ROWS, CLASSES, DEVICE, SPLIT, batches, build, labels, metrics, save_json

from src.protocol import SIZES, MIRROR, DESCRIPTION


@torch.inference_mode()
def predict(model, tensors):
    # Каждый снимок классифицируется независимо, одной и той же B0.
    scores = []
    for spec, x in zip(SIZES, tensors, strict=True):
        z = model(x)
        if spec in MIRROR:
            z = (z + model(x.flip(-1))) / 2
        scores.append(z)
    return torch.stack(scores).mean(0)


@torch.inference_mode()
def evaluate(path, output, split="val", batch=8):
    model, cp = build(path)
    if (cp["config"]["val_specs"] != SIZES or cp["config"]["split_sha256"] != SPLIT
            or cp["config"]["mirror"] != MIRROR):
        raise ValueError("Неверный протокол")
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logits = torch.cat([predict(model, xs).cpu() for xs in batches(split, SIZES, batch)])
    target = labels(split)
    scores = metrics(logits, target)
    pred = logits.argmax(1)
    probs = logits.softmax(1)
    cm = torch.bincount(target * 47 + pred, minlength=47 ** 2).reshape(47, 47)
    report = dict(split=split, metrics=scores, image_count=len(target), batch=batch,
                  model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  task_id=cp.get("task_id"), run=cp["config"]["run"], device=DEVICE,
                  peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 2)
                  if DEVICE == "cuda" else None,
                  input_sizes=SIZES, mirror=MIRROR, method=DESCRIPTION)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / f"{split}.json", report)
    with (output / f"{split}_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "target", "prediction", "probability", "correct"])
        for row, y, p, q in zip(ROWS[split], target.tolist(), pred.tolist(), probs.amax(1).tolist()):
            writer.writerow([row["file"], CLASSES[y], CLASSES[p], q, int(y == p)])
    with (output / f"{split}_confusion.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true / predicted"] + CLASSES)
        writer.writerows([[c] + row for c, row in zip(CLASSES, cm.tolist())])
    print(report, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("weights/texture.pt"))
    p.add_argument("--output", type=Path, default=Path("checks/repeat"))
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    evaluate(a.weights, a.output, "val", a.batch)

